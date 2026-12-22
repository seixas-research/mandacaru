//! The PAW terms of the nuclear gradient of a general fixed density: a one-body density `P`, an
//! energy-weighted density `W` (the overlap derivative `-tr[W dS]`) and a two-body density
//! written as Coulomb forms `1/2 lambda_k B(X_k, X_k)` of symmetric atomic-orbital matrices
//! `X_k = Phi x_k Phi^T`, all in the raw (non-orthogonal) basis and in the Hartree-Fock model.
//! `B` is the Coulomb bilinear form of the model's two-body integrals: the grid Hartree term,
//! the compensation moments `q.w + 1/2 q U q` and the one-center factors. Its exchange lives in
//! the two-body density, so no exchange term exists here. A Hartree-Fock determinant is the
//! special case `P = D`, `W = sum f e a a^T`, forms of `D (x) D - exchange`
//! (`tests/variational_forces.rs`).
//!
//! The derivative is linear in every density, so each term is one contraction over all forms:
//! the projection matrices `Gamma = 2 sum_k lambda_k X_k C M_k`, the electrostatic weights
//! `sum_k lambda_k q_k q_k^T / 2` and the compensation-center weights `sum_k lambda_k q_k rho_k`.
//! The forms are streamed: [`FormTerms`] holds the form-independent part and the sums, and takes
//! one form (its charges and its density on the grid) at a time, so no array of `forms x grid`
//! ever exists. The grid parts (the basis functions under the Hartree and compensation
//! potentials) are contracted by the caller, which asks for each form's compensation potential.
//!
//! Most of the arithmetic of a force does not depend on the densities at all: the derivative
//! samples of the projections, the pair integrals of the local-potential spheres, the quadrature
//! sums of the electrostatic and ionic forces and the gradient of every compensation field against
//! the basis pair density are fixed by the model and the geometry, and the densities only weight
//! them. [`PreparedTerms`] holds them (each built the first time a density needs it, at most
//! `O(atoms m^2)` and `O(multipoles m^2)` numbers, never an array on the grid) so that a route that
//! contracts many densities of one model at one geometry, the device force, forms them once.
//!
//! The setup's tables and their quadratures (the projections, the coupling, the electrostatic and
//! ionic pair sums) are float64 and are rounded once into the calculation's scalar `R`, in which
//! the densities, the forms and every contraction with them are carried.
use super::{
    compensation::{self, Channel},
    projections, spheres, Contribution, Occupied,
};
use crate::paw::Setup;
use crate::{real::MolecularReal, MolecularIntegrals};
use mandacaru_math::{product, Buffer, Result};
use mandacaru_models::grid_xc::chunked_sum;
use nalgebra::{DMatrix, DVector};
use std::sync::OnceLock;

/// The symmetric part of a table matrix of the setup (float64).
fn sym(m: &DMatrix<f64>) -> DMatrix<f64> {
    (m + m.transpose()) * 0.5
}

/// What a [`PreparedTerms`] was built from: the geometry, the grid and the setup's reach. A prepared
/// object applied to another model or geometry is refused ([`PreparedTerms::check`]).
#[derive(PartialEq)]
struct Identity {
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    shape: [usize; 3],
    functions: usize,
    projectors: Vec<usize>,
    /// The sum of the external potential on the grid: it carries the species and the geometry.
    external: f64,
}

/// The parts of the form-independent PAW terms that depend on the model and the geometry alone
/// ([`Setup::prepare_terms`]); see the module documentation. `FormTerms::finish` asks for the
/// parts its densities need, and a part is built once, the first time it is asked for.
pub struct PreparedTerms<R: MolecularReal = f64> {
    identity: Identity,
    /// `C` of every atom: the projections of the basis on the projectors.
    matrices: Vec<DMatrix<R>>,
    /// The symmetrized Coulomb coupling of the multipoles and their ionic potentials.
    usym: DMatrix<R>,
    ionic: Vec<R>,
    samples: OnceLock<Vec<[DMatrix<R>; 3]>>,
    local: OnceLock<Vec<spheres::LocalPairs<R>>>,
    ionic_pairs: OnceLock<Vec<R>>,
    electrostatic: OnceLock<Vec<R>>,
    field: OnceLock<Vec<[Vec<R>; 3]>>,
}

fn once<T>(cell: &OnceLock<T>, build: impl FnOnce() -> Result<T>) -> Result<&T> {
    if let Some(value) = cell.get() {
        return Ok(value);
    }
    let value = build()?;
    Ok(cell.get_or_init(|| value))
}

impl Identity {
    fn of<R: MolecularReal>(setup: &Setup, integrals: &MolecularIntegrals<R>) -> Result<Self> {
        let corrections = integrals.corrections.as_ref().ok_or_else(|| {
            mandacaru_math::Error::Invalid(
                "the analytic variational force needs the PAW corrections".into(),
            )
        })?;
        Ok(Self {
            numbers: integrals.geometry.numbers().to_vec(),
            positions: integrals.geometry.positions().to_vec(),
            shape: integrals.grid.index.shape(),
            functions: integrals.m(),
            projectors: setup
                .atoms
                .iter()
                .map(|&s| setup.species_terms[s].projectors.len())
                .collect(),
            external: corrections.external.as_slice().iter().sum(),
        })
    }
}

impl Setup {
    /// The model- and geometry-dependent part of the fixed-density gradient of `integrals`: the
    /// projections, the multipole coupling and the empty slots of the pair integrals that
    /// [`PreparedTerms`] fills when a density asks for them.
    pub fn prepare_terms<R: MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
    ) -> Result<PreparedTerms<R>> {
        let channels = compensation::channels::<R>(self);
        let cached = integrals
            .corrections
            .as_ref()
            .and_then(|c| Some((c.electrostatic.as_ref()?, c.ionic.as_deref()?)));
        let (u, ionic) = compensation::coupling(self, integrals, &channels, cached)?;
        let (matrices, _) = projections::project(self, integrals, &[])?;
        Ok(PreparedTerms {
            identity: Identity::of(self, integrals)?,
            matrices: matrices.iter().map(|c| c.map(R::constant)).collect(),
            usym: (&u + u.transpose()) * R::constant(0.5),
            ionic,
            samples: OnceLock::new(),
            local: OnceLock::new(),
            ionic_pairs: OnceLock::new(),
            electrostatic: OnceLock::new(),
            field: OnceLock::new(),
        })
    }
}

impl<R: MolecularReal> PreparedTerms<R> {
    /// Refuses a prepared object applied to another model, geometry or grid.
    pub fn check(&self, setup: &Setup, integrals: &MolecularIntegrals<R>) -> Result<()> {
        if self.identity != Identity::of(setup, integrals)? {
            return Err(mandacaru_math::Error::Invalid(
                "a prepared fixed-density gradient belongs to another model or geometry: prepare it \
                 again for this one"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The bytes the prepared object holds now (the parts built so far).
    pub fn bytes(&self) -> usize {
        let word = std::mem::size_of::<R>();
        let matrix = |m: &DMatrix<R>| word * m.len();
        let trio = |t: &[DMatrix<R>; 3]| t.iter().map(matrix).sum::<usize>();
        self.matrices.iter().map(matrix).sum::<usize>()
            + matrix(&self.usym)
            + word * self.ionic.len()
            + self
                .samples
                .get()
                .map_or(0, |s| s.iter().map(trio).sum::<usize>())
            + self
                .local
                .get()
                .map_or(0, |l| l.iter().map(|p| p.bytes()).sum::<usize>())
            + self.ionic_pairs.get().map_or(0, |p| word * p.len())
            + self.electrostatic.get().map_or(0, |p| word * p.len())
            + self.field.get().map_or(0, |f| {
                f.iter().flatten().map(|p| word * p.len()).sum::<usize>()
            })
    }
}

/// One Coulomb form in the atomic-orbital basis: `X = Phi sym(U V^T) Phi^T` with its
/// compensation charges `q[A]`.
pub struct Prepared<R: MolecularReal = f64> {
    pub ao: DMatrix<R>,
    pub q: Vec<R>,
}

/// What one form adds to the sums of [`FormTerms`]: its part of the per-atom projection actions
/// and of the multipole weights, and the form's atomic-orbital matrix with the scale of each
/// channel's compensation-center density (`lambda q[A]`; [`FormTerms::absorb`] forms the
/// matrices, so no `channels x basis^2` array is held per form).
pub struct Increment<R: MolecularReal = f64> {
    coulomb: Vec<DMatrix<R>>,
    weights: DMatrix<R>,
    ao: DMatrix<R>,
    scales: Vec<R>,
}

/// The accumulation of the form-dependent PAW terms: built once from the one-body density and the
/// setup ([`Setup::form_terms`]), fed one form at a time ([`FormTerms::increment`] and
/// [`FormTerms::absorb`], in the order of the forms) and closed by [`FormTerms::finish`].
pub struct FormTerms<'a, R: MolecularReal = f64> {
    setup: &'a Setup,
    integrals: &'a MolecularIntegrals<R>,
    frame: &'a DMatrix<R>,
    prepared: &'a PreparedTerms<R>,
    channels: Vec<Channel<'a, R>>,
    fields: Buffer<R>,
    q_one: Vec<R>,
    one_matrix: DMatrix<R>,
    weighted: &'a DMatrix<R>,
    // The sums over the forms: the per-atom projection actions `sum 2 lambda X C M`, the
    // electrostatic weights and the compensation-center density, held as one basis pair matrix
    // `sum_k lambda_k q_k[A] X_k` per channel (the density of a form is `X_k` on the basis samples).
    coulomb: Vec<DMatrix<R>>,
    weights: DMatrix<R>,
    center: Vec<DMatrix<R>>,
    added: usize,
    rho_one: &'a [R],
    one: &'a [Occupied<R>],
}

impl Setup {
    /// The form-independent PAW part of the fixed-density gradient. `one` are the pseudo-orbitals
    /// of `P` (`weight` their occupations) and `rho_one` its grid density; `weighted` is `W`;
    /// `frame` (`m x r`, raw-AO coefficients) is the orbital frame the forms are written in.
    /// `prepared` ([`Setup::prepare_terms`]) is the part of the terms the densities do not change;
    /// it is refused when it was built for another model or geometry.
    pub fn form_terms<'a, R: MolecularReal>(
        &'a self,
        integrals: &'a MolecularIntegrals<R>,
        prepared: &'a PreparedTerms<R>,
        one: &'a [Occupied<R>],
        rho_one: &'a [R],
        weighted: &'a DMatrix<R>,
        frame: &'a DMatrix<R>,
    ) -> Result<FormTerms<'a, R>> {
        prepared.check(self, integrals)?;
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        let m = integrals.m();
        if rho_one.len() != n
            || frame.nrows() != m
            || weighted.shape() != (m, m)
            || one.iter().any(|o| o.ao.len() != m)
        {
            return Err(mandacaru_math::Error::Invalid(
                "the fixed densities must match the basis, the grid and the form frame".into(),
            ));
        }
        let channels: Vec<Channel<'_, R>> = compensation::channels(self);
        let nch = channels.len();
        let one_matrix = one.iter().fold(DMatrix::<R>::zeros(m, m), |acc, o| {
            let a = DVector::from_column_slice(&o.ao);
            acc + &a * a.transpose() * o.weight
        });
        // The compensation fields (nch x n).
        let mut fields = ctx.allocate::<R>(product(&[nch.max(1), n])?)?;
        for (a, channel) in channels.iter().enumerate() {
            compensation::grid_field(
                integrals,
                channel,
                &mut fields.as_mut_slice()[a * n..(a + 1) * n],
            );
        }
        let center = (0..nch).map(|_| DMatrix::zeros(m, m)).collect();
        let coulomb = prepared
            .matrices
            .iter()
            .map(|c| DMatrix::zeros(m, c.ncols()))
            .collect();
        let mut out = FormTerms {
            setup: self,
            integrals,
            frame,
            prepared,
            channels,
            fields,
            q_one: Vec::new(),
            one_matrix,
            weighted,
            coulomb,
            weights: DMatrix::zeros(nch, nch),
            center,
            added: 0,
            rho_one,
            one,
        };
        out.q_one = (0..nch).map(|a| out.charge(&out.one_matrix, a)).collect();
        Ok(out)
    }
}

impl<R: MolecularReal> FormTerms<'_, R> {
    fn charge(&self, x: &DMatrix<R>, a: usize) -> R {
        let c = &self.prepared.matrices[self.channels[a].atom];
        (sym(self.channels[a].block).map(R::constant))
            .component_mul(&(c.transpose() * x * c))
            .sum()
    }

    /// The atomic-orbital matrix and compensation charges of the form `sym(U V^T)` over the frame.
    pub fn prepare(&self, u: &DMatrix<R>, v: &DMatrix<R>) -> Prepared<R> {
        let fu = self.frame * u;
        let fv = self.frame * v;
        let product = &fu * fv.transpose();
        let ao = (&product + product.transpose()) * R::constant(0.5);
        let q = (0..self.channels.len())
            .map(|a| self.charge(&ao, a))
            .collect();
        Prepared { ao, q }
    }

    /// The compensation potential of a form, `sum_A q[A] phi_A` on the grid, into `out`: the
    /// caller adds it to the Hartree potential of the form's density.
    pub fn compensation_into(&self, prepared: &Prepared<R>, out: &mut [R]) {
        let n = self.integrals.grid.index.points();
        out.iter_mut().for_each(|o| *o = R::ZERO);
        for (a, &scale) in prepared.q.iter().enumerate() {
            for (o, f) in out
                .iter_mut()
                .zip(&self.fields.as_slice()[a * n..(a + 1) * n])
            {
                *o += scale * *f;
            }
        }
    }

    /// What the form `lambda/2 (rho|rho)` with density `rho` on the grid adds to the sums
    /// ([`FormTerms::absorb`] adds it). It reads the terms and changes none, so the forms of a
    /// window are formed side by side and absorbed in their order: the sums are the serial
    /// loop's, bit for bit.
    pub fn increment(&self, lambda: R, prepared: &Prepared<R>, rho: &[R]) -> Increment<R> {
        let n = self.integrals.grid.index.points();
        let dv = R::constant(self.integrals.grid.index.dv());
        let nch = self.channels.len();
        let q = &prepared.q;
        let w: Vec<R> = (0..nch)
            .map(|a| {
                dv * chunked_sum(
                    rho.iter()
                        .zip(&self.fields.as_slice()[a * n..(a + 1) * n])
                        .map(|(x, y)| *x * *y),
                )
            })
            .collect();
        let usym = &self.prepared.usym;
        let m = self.integrals.m();
        let mut coulomb = Vec::with_capacity(self.coulomb.len());
        for (atom, gamma) in self.coulomb.iter().enumerate() {
            let s = self.setup.atoms[atom];
            let terms = &self.setup.species_terms[s];
            let c = &self.prepared.matrices[atom];
            let own: Vec<usize> = (0..nch)
                .filter(|&a| self.channels[a].atom == atom)
                .collect();
            let projected = c.transpose() * &prepared.ao * c;
            let mut coupling = DMatrix::<R>::zeros(c.ncols(), c.ncols());
            for &a in &own {
                let coefficient = w[a] + chunked_sum((0..nch).map(|b| usym[(a, b)] * q[b]));
                coupling += sym(self.channels[a].block).map(R::constant) * coefficient;
            }
            for (f, &weight) in terms.factors.iter().zip(&terms.weights) {
                let moment: R = f.map(R::constant).component_mul(&projected).sum();
                coupling += sym(f).map(R::constant) * (R::constant(weight) * moment);
            }
            debug_assert_eq!(gamma.shape(), (m, c.ncols()));
            coulomb.push(&prepared.ao * c * coupling * (R::constant(2.) * lambda));
        }
        let half = R::constant(0.5);
        let mut weights = DMatrix::zeros(nch, nch);
        for a in 0..nch {
            for b in 0..nch {
                weights[(a, b)] = half * lambda * q[a] * q[b];
            }
        }
        Increment {
            coulomb,
            weights,
            ao: prepared.ao.clone(),
            scales: (0..nch).map(|a| lambda * q[a]).collect(),
        }
    }

    /// The bytes of one [`Increment`] of the terms.
    pub fn increment_bytes(&self) -> usize {
        let m = self.integrals.m();
        let words = self.coulomb.iter().map(|x| x.len()).sum::<usize>()
            + self.weights.len()
            + m * m
            + self.channels.len();
        words.saturating_mul(std::mem::size_of::<R>())
    }

    /// Adds what [`FormTerms::increment`] formed to the sums.
    pub fn absorb(&mut self, increment: Increment<R>) {
        for (gamma, part) in self.coulomb.iter_mut().zip(&increment.coulomb) {
            *gamma += part;
        }
        self.weights += &increment.weights;
        for (center, scale) in self.center.iter_mut().zip(&increment.scales) {
            *center += &increment.ao * *scale;
        }
        self.added += 1;
    }

    /// The PAW contributions of the one-body part and of every form added. A term whose density is
    /// zero is zero, and its prepared pair integrals are not built.
    pub fn finish(self) -> Result<Vec<Contribution<R>>> {
        let integrals = self.integrals;
        let setup = self.setup;
        let prepared = self.prepared;
        let m = integrals.m();
        let atoms = integrals.geometry.numbers().len();
        let nch = self.channels.len();
        let ionic = &prepared.ionic;
        let has_one = !self.one.is_empty();
        let has_weighted = self.weighted.iter().any(|v| *v != R::ZERO);
        let formed = self.added > 0;
        let zeros = || vec![R::ZERO; 3 * atoms];
        let samples = if has_one || has_weighted || formed {
            Some(once(&prepared.samples, || {
                projections::derivative_samples(setup, integrals)
            })?)
        } else {
            None
        };
        let unit: Vec<Occupied<R>> = (0..m)
            .map(|i| Occupied {
                spin: 0,
                weight: R::ONE,
                energy: R::ZERO,
                w_weight: R::ZERO,
                ao: (0..m)
                    .map(|j| if i == j { R::ONE } else { R::ZERO })
                    .collect(),
            })
            .collect();
        let rows = |gamma: &[DMatrix<R>]| -> Vec<Vec<DVector<R>>> {
            gamma
                .iter()
                .map(|g| (0..m).map(|i| g.row(i).transpose()).collect())
                .collect()
        };
        let (mut potential, mut overlap) = (Vec::new(), Vec::new());
        for (atom, &s) in setup.atoms.iter().enumerate() {
            let terms = &setup.species_terms[s];
            let c = &prepared.matrices[atom];
            let own: Vec<usize> = (0..nch)
                .filter(|&a| self.channels[a].atom == atom)
                .collect();
            let mut hp: DMatrix<R> = sym(&terms.coupling).map(R::constant);
            for &a in &own {
                hp += sym(self.channels[a].block).map(R::constant) * ionic[a];
            }
            potential.push(&self.one_matrix * c * hp * R::constant(2.));
            overlap
                .push(self.weighted * c * sym(&terms.overlap).map(R::constant) * R::constant(-2.));
        }
        let projection = |gamma: &[DMatrix<R>]| -> Vec<R> {
            samples.map_or_else(zeros, |s| {
                projections::force(integrals, &unit, s, &rows(gamma))
            })
        };
        let local = if has_one {
            let pairs = once(&prepared.local, || spheres::local_pairs(setup, integrals))?;
            spheres::local_apply(integrals, pairs, &self.one_matrix)
        } else {
            zeros()
        };
        let ionic_force = if self.q_one.iter().any(|q| *q != R::ZERO) {
            let pairs = once(&prepared.ionic_pairs, || {
                compensation::ionic_pairs(setup, integrals, &self.channels)
            })?;
            compensation::ionic_apply(&self.channels, pairs, &self.q_one, atoms)
        } else {
            zeros()
        };
        let mut out = vec![
            Contribution {
                name: "projector_potential/projection",
                gradient: projection(&potential),
            },
            Contribution {
                name: "pulay_projector/projection",
                gradient: projection(&overlap),
            },
            Contribution {
                name: "two_body/projection",
                gradient: projection(&self.coulomb),
            },
            Contribution {
                name: "projector_potential/local_sphere",
                gradient: local,
            },
            Contribution {
                name: "projector_potential/ionic",
                gradient: ionic_force,
            },
            Contribution {
                name: "external/center",
                gradient: spheres::external_force(setup, integrals, self.rho_one),
            },
        ];
        let (electrostatic, center) = if formed {
            let pairs = once(&prepared.electrostatic, || {
                compensation::electrostatic_pairs(setup, integrals, &self.channels)
            })?;
            let field = once(&prepared.field, || {
                compensation::field_pairs(integrals, &self.channels)
            })?;
            (
                compensation::electrostatic_apply(&self.channels, pairs, &self.weights, atoms),
                compensation::field_apply(integrals, &self.channels, field, &self.center),
            )
        } else {
            (zeros(), zeros())
        };
        out.push(Contribution {
            name: "two_body/electrostatic",
            gradient: electrostatic,
        });
        out.push(Contribution {
            name: "two_body/compensation_center",
            gradient: center,
        });
        debug_assert!(out.iter().all(|c| c.gradient.len() == 3 * atoms));
        Ok(out)
    }
}
