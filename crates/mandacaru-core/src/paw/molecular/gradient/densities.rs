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
use super::{
    compensation::{self, Channel, Moments},
    projections, spheres, Contribution, Occupied,
};
use crate::paw::molecular::Setup;
use crate::{molecular::MolecularIntegrals, product, Buffer, Result};
use nalgebra::{DMatrix, DVector};

fn sym(m: &DMatrix<f64>) -> DMatrix<f64> {
    (m + m.transpose()) * 0.5
}

/// One Coulomb form in the atomic-orbital basis: `X = Phi sym(U V^T) Phi^T` with its
/// compensation charges `q[A]`.
pub struct Prepared {
    pub ao: DMatrix<f64>,
    pub q: Vec<f64>,
}

/// The accumulation of the form-dependent PAW terms: built once from the one-body density and the
/// setup ([`Setup::form_terms`]), fed one form at a time ([`FormTerms::add`]) and closed by
/// [`FormTerms::finish`].
pub struct FormTerms<'a> {
    setup: &'a Setup,
    integrals: &'a MolecularIntegrals,
    frame: &'a DMatrix<f64>,
    channels: Vec<Channel<'a>>,
    matrices: Vec<DMatrix<f64>>,
    fields: Buffer<f64>,
    electrostatics: Moments,
    q_one: Vec<f64>,
    one_matrix: DMatrix<f64>,
    weighted: &'a DMatrix<f64>,
    // The sums over the forms: the per-atom projection actions `sum 2 lambda X C M`, the
    // electrostatic weights and the compensation-center density.
    coulomb: Vec<DMatrix<f64>>,
    weights: DMatrix<f64>,
    center: Buffer<f64>,
    rho_one: &'a [f64],
    one: &'a [Occupied],
}

impl Setup {
    /// The form-independent PAW part of the fixed-density gradient. `one` are the pseudo-orbitals
    /// of `P` (`weight` their occupations) and `rho_one` its grid density; `weighted` is `W`;
    /// `frame` (`m x r`, raw-AO coefficients) is the orbital frame the forms are written in.
    pub fn form_terms<'a>(
        &'a self,
        integrals: &'a MolecularIntegrals,
        one: &'a [Occupied],
        rho_one: &'a [f64],
        weighted: &'a DMatrix<f64>,
        frame: &'a DMatrix<f64>,
    ) -> Result<FormTerms<'a>> {
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        let m = integrals.m();
        if rho_one.len() != n
            || frame.nrows() != m
            || weighted.shape() != (m, m)
            || one.iter().any(|o| o.ao.len() != m)
        {
            return Err(crate::Error::Invalid(
                "the fixed densities must match the basis, the grid and the form frame".into(),
            ));
        }
        let channels: Vec<Channel<'_>> = compensation::channels(self);
        let nch = channels.len();
        let _memory = ctx.reserve(product(&[nch.max(1), nch.max(1), 8, 4])?)?;
        let one_matrix = one.iter().fold(DMatrix::<f64>::zeros(m, m), |acc, o| {
            let a = DVector::from_column_slice(&o.ao);
            acc + &a * a.transpose() * o.weight
        });
        let (matrices, _) = projections::project(self, integrals, &[])?;
        // The compensation fields (nch x n).
        let mut fields = ctx.allocate::<f64>(product(&[nch.max(1), n])?)?;
        for (a, channel) in channels.iter().enumerate() {
            compensation::grid_field(
                integrals,
                channel,
                &mut fields.as_mut_slice()[a * n..(a + 1) * n],
            );
        }
        let cached = integrals
            .corrections
            .as_ref()
            .and_then(|c| Some((c.electrostatic.as_ref()?, c.ionic.as_deref()?)));
        let electrostatics = compensation::moments(
            self,
            integrals,
            &channels,
            cached,
            &[],
            &[],
            &[],
            rho_one,
            false,
        )?;
        let center = ctx.allocate::<f64>(product(&[nch.max(1), n])?)?;
        let coulomb = matrices
            .iter()
            .map(|c| DMatrix::zeros(m, c.ncols()))
            .collect();
        let mut out = FormTerms {
            setup: self,
            integrals,
            frame,
            channels,
            matrices,
            fields,
            electrostatics,
            q_one: Vec::new(),
            one_matrix,
            weighted,
            coulomb,
            weights: DMatrix::zeros(nch, nch),
            center,
            rho_one,
            one,
        };
        out.q_one = (0..nch).map(|a| out.charge(&out.one_matrix, a)).collect();
        Ok(out)
    }
}

impl FormTerms<'_> {
    fn charge(&self, x: &DMatrix<f64>, a: usize) -> f64 {
        let c = &self.matrices[self.channels[a].atom];
        (sym(self.channels[a].block).component_mul(&(c.transpose() * x * c))).sum()
    }

    /// The atomic-orbital matrix and compensation charges of the form `sym(U V^T)` over the frame.
    pub fn prepare(&self, u: &DMatrix<f64>, v: &DMatrix<f64>) -> Prepared {
        let fu = self.frame * u;
        let fv = self.frame * v;
        let product = &fu * fv.transpose();
        let ao = (&product + product.transpose()) * 0.5;
        let q = (0..self.channels.len())
            .map(|a| self.charge(&ao, a))
            .collect();
        Prepared { ao, q }
    }

    /// The compensation potential of a form, `sum_A q[A] phi_A` on the grid, into `out`: the
    /// caller adds it to the Hartree potential of the form's density.
    pub fn compensation_into(&self, prepared: &Prepared, out: &mut [f64]) {
        let n = self.integrals.grid.index.points();
        out.iter_mut().for_each(|o| *o = 0.);
        for (a, &scale) in prepared.q.iter().enumerate() {
            for (o, f) in out
                .iter_mut()
                .zip(&self.fields.as_slice()[a * n..(a + 1) * n])
            {
                *o += scale * f;
            }
        }
    }

    /// Adds the form `lambda/2 (rho|rho)` with density `rho` on the grid.
    pub fn add(&mut self, lambda: f64, prepared: &Prepared, rho: &[f64]) {
        let n = self.integrals.grid.index.points();
        let dv = self.integrals.grid.index.dv();
        let nch = self.channels.len();
        let q = &prepared.q;
        let w: Vec<f64> = (0..nch)
            .map(|a| {
                dv * rho
                    .iter()
                    .zip(&self.fields.as_slice()[a * n..(a + 1) * n])
                    .map(|(x, y)| x * y)
                    .sum::<f64>()
            })
            .collect();
        let usym = &self.electrostatics.usym;
        let m = self.integrals.m();
        for (atom, gamma) in self.coulomb.iter_mut().enumerate() {
            let s = self.setup.atoms[atom];
            let terms = &self.setup.species_terms[s];
            let c = &self.matrices[atom];
            let own: Vec<usize> = (0..nch)
                .filter(|&a| self.channels[a].atom == atom)
                .collect();
            let projected = c.transpose() * &prepared.ao * c;
            let mut coupling = DMatrix::<f64>::zeros(c.ncols(), c.ncols());
            for &a in &own {
                let coefficient = w[a] + (0..nch).map(|b| usym[(a, b)] * q[b]).sum::<f64>();
                coupling += sym(self.channels[a].block) * coefficient;
            }
            for (f, &weight) in terms.factors.iter().zip(&terms.weights) {
                let moment = (f.component_mul(&projected)).sum();
                coupling += sym(f) * (weight * moment);
            }
            debug_assert_eq!(gamma.shape(), (m, c.ncols()));
            *gamma += &prepared.ao * c * coupling * (2. * lambda);
        }
        for a in 0..nch {
            for b in 0..nch {
                self.weights[(a, b)] += 0.5 * lambda * q[a] * q[b];
            }
            let scale = lambda * q[a];
            for (o, x) in self.center.as_mut_slice()[a * n..(a + 1) * n]
                .iter_mut()
                .zip(rho)
            {
                *o += scale * x;
            }
        }
    }

    /// The PAW contributions of the one-body part and of every form added.
    pub fn finish(self) -> Result<Vec<Contribution>> {
        let integrals = self.integrals;
        let setup = self.setup;
        let n = integrals.grid.index.points();
        let m = integrals.m();
        let atoms = integrals.geometry.numbers().len();
        let nch = self.channels.len();
        let ionic = &self.electrostatics.ionic;
        let samples = projections::derivative_samples(setup, integrals)?;
        let unit: Vec<Occupied> = (0..m)
            .map(|i| Occupied {
                spin: 0,
                weight: 1.,
                energy: 0.,
                w_weight: 0.,
                ao: (0..m).map(|j| if i == j { 1. } else { 0. }).collect(),
            })
            .collect();
        let rows = |gamma: &[DMatrix<f64>]| -> Vec<Vec<DVector<f64>>> {
            gamma
                .iter()
                .map(|g| (0..m).map(|i| g.row(i).transpose()).collect())
                .collect()
        };
        let (mut potential, mut overlap) = (Vec::new(), Vec::new());
        for (atom, &s) in setup.atoms.iter().enumerate() {
            let terms = &setup.species_terms[s];
            let c = &self.matrices[atom];
            let own: Vec<usize> = (0..nch)
                .filter(|&a| self.channels[a].atom == atom)
                .collect();
            let mut hp = sym(&terms.coupling);
            for &a in &own {
                hp += sym(self.channels[a].block) * ionic[a];
            }
            potential.push(&self.one_matrix * c * hp * 2.);
            overlap.push(self.weighted * c * sym(&terms.overlap) * -2.);
        }
        let mut out = vec![
            Contribution {
                name: "projector_potential/projection",
                gradient: projections::force(integrals, &unit, &samples, &rows(&potential)),
            },
            Contribution {
                name: "pulay_projector/projection",
                gradient: projections::force(integrals, &unit, &samples, &rows(&overlap)),
            },
            Contribution {
                name: "two_body/projection",
                gradient: projections::force(integrals, &unit, &samples, &rows(&self.coulomb)),
            },
            Contribution {
                name: "projector_potential/local_sphere",
                gradient: spheres::local_force(setup, integrals, self.one)?,
            },
            Contribution {
                name: "projector_potential/ionic",
                gradient: compensation::ionic_force(setup, integrals, &self.channels, &self.q_one)?,
            },
            Contribution {
                name: "external/center",
                gradient: spheres::external_force(setup, integrals, self.rho_one),
            },
        ];
        out.push(Contribution {
            name: "two_body/electrostatic",
            gradient: compensation::electrostatic_force(
                setup,
                integrals,
                &self.channels,
                &self.weights,
            )?,
        });
        let center_slice = self.center.as_slice();
        out.push(Contribution {
            name: "two_body/compensation_center",
            gradient: compensation::field_force(integrals, &self.channels, |a, k| {
                center_slice[a * n + k]
            })?,
        });
        debug_assert!(out.iter().all(|c| c.gradient.len() == 3 * atoms));
        Ok(out)
    }
}
