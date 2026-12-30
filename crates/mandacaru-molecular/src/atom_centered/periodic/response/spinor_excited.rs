//! Analytic forces and stress of one excited state of a spinor (noncollinear, spin-orbit)
//! crystal: the spinor version of [`super::gradient`], whose stationary functional, Z-vector,
//! energy-weighted density and passes these are, with one `2m x 2m` block per k-point, one
//! electron per band, the four-component density `(n, m_x, m_y, m_z)` and the point derivatives of
//! the noncollinear functional.
use super::gradient::{Blocks, Forces, NonlocalGround, Request, DEGENERATE};
use super::{Kept, Kernel, Matrix, Request as Response, Solid};
use crate::atom_centered::periodic::{
    gradient::Part, nonlocal, solid::SpinorState, spinor_gradient as force,
};
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{linalg::eigen, Result};
use mandacaru_models::noncollinear_meta::{self, MetaFields, MetaPartials, R2scanRelativistic};
use mandacaru_models::{noncollinear_gga, Semilocal};
use num_complex::Complex;
use rayon::prelude::*;

/// The point fields a density matrix makes: `[channel]` of `(n, m_x, m_y, m_z)`.
struct Density<R> {
    n: Vec<Vec<R>>,
    grad: Vec<[Vec<R>; 3]>,
    tau: Vec<Vec<R>>,
}

/// Point fields of the potential kind: `dE/d rho_c`, `dE/d grad rho_c` and `dE/d tau_c`.
#[derive(Clone)]
struct Potential<R> {
    s: Vec<Vec<R>>,
    v: Vec<[Vec<R>; 3]>,
    t: Vec<Vec<R>>,
}

impl<R: MolecularReal> Potential<R> {
    fn zero(n: usize) -> Self {
        Self {
            s: vec![vec![R::ZERO; n]; 4],
            v: (0..4)
                .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
                .collect(),
            t: vec![vec![R::ZERO; n]; 4],
        }
    }
    fn add(&mut self, factor: R, other: &Self) {
        let run = |a: &mut Vec<R>, b: &Vec<R>| {
            for (a, b) in a.iter_mut().zip(b) {
                *a += factor * *b;
            }
        };
        for c in 0..4 {
            run(&mut self.s[c], &other.s[c]);
            run(&mut self.t[c], &other.t[c]);
            for a in 0..3 {
                run(&mut self.v[c][a], &other.v[c][a]);
            }
        }
    }
    fn set(&mut self, g: usize, p: &MetaPartials<R>) {
        self.s[0][g] = p.n;
        self.t[0][g] = p.tau;
        for a in 0..3 {
            self.s[a + 1][g] = p.m[a];
            self.t[a + 1][g] = p.t[a];
        }
        for i in 0..3 {
            self.v[0][i][g] = p.flux_n[i];
            for a in 0..3 {
                self.v[a + 1][i][g] = p.flux_m[i][a];
            }
        }
    }
}

/// Hermitian matrices as bands: orbitals and occupations per k-point.
type Parts<R> = (Vec<Matrix<R>>, Vec<Vec<R>>);

/// The natural orbitals of the Hermitian matrices `t` given in the orbital basis `c` (as
/// orthonormal as `c`) with their eigenvalues, of either sign, as occupations: exact-exchange
/// terms of them run under `Solid::signed_weights`.
fn natural_bands<R: MolecularReal>(t: &[Matrix<R>], c: &[Matrix<R>]) -> Result<Parts<R>> {
    let mut out = Parts::<R>::default();
    for (t, c) in t.iter().zip(c) {
        let (values, vectors) = eigen(super::gradient::hermitian(t))?;
        let largest = values.iter().fold(R::ZERO, |m, v| m.larger(v.mag()));
        let floor = largest * R::constant(1e-12);
        let kept = values
            .iter()
            .map(|&v| if v.mag() > floor { v } else { R::ZERO })
            .collect();
        out.0.push(c * vectors);
        out.1.push(kept);
    }
    Ok(out)
}

fn add_curve<R: MolecularReal>(p: &mut Potential<R>, curve: &nonlocal::Curve<R>) {
    for (a, b) in p.s[0].iter_mut().zip(&curve.scalar) {
        *a += *b;
    }
    for (x, y) in p.v[0].iter_mut().zip(&curve.vector) {
        for (a, b) in x.iter_mut().zip(y) {
            *a += *b;
        }
    }
}

/// The exchange-correlation energy of the ground density along a change `delta`: the `lambda`
/// coefficient of the potentials and the `lambda^2` coefficients of the energy and potentials.
struct Series<R> {
    energy: Vec<R>,
    first: Potential<R>,
    second: Potential<R>,
}

/// The point derivatives of the noncollinear functional at the ground density.
enum Points<R: MolecularReal> {
    Gradient {
        point: noncollinear_gga::Semilocal,
        gradient: bool,
        table: Vec<Option<(noncollinear_gga::Fields<R>, Vec<R>)>>,
    },
    Meta(
        Vec<
            Option<(
                MetaFields<R>,
                [[R; noncollinear_meta::K]; noncollinear_meta::K],
            )>,
        >,
    ),
}

fn gga_fields<R: MolecularReal>(
    d: &Density<R>,
    gradient: bool,
    g: usize,
) -> noncollinear_gga::Fields<R> {
    let mut fields = noncollinear_gga::Fields {
        n: d.n[0][g],
        m: [d.n[1][g], d.n[2][g], d.n[3][g]],
        grad_n: [R::ZERO; 3],
        grad_m: [[R::ZERO; 3]; 3],
    };
    if gradient {
        for i in 0..3 {
            fields.grad_n[i] = d.grad[0][i][g];
            for a in 0..3 {
                fields.grad_m[i][a] = d.grad[a + 1][i][g];
            }
        }
    }
    fields
}

fn meta_fields<R: MolecularReal>(d: &Density<R>, g: usize) -> MetaFields<R> {
    let mut fields = MetaFields {
        n: d.n[0][g],
        m: [d.n[1][g], d.n[2][g], d.n[3][g]],
        tau: d.tau[0][g],
        t: [d.tau[1][g], d.tau[2][g], d.tau[3][g]],
        ..MetaFields::default()
    };
    for i in 0..3 {
        fields.grad_n[i] = d.grad[0][i][g];
        for a in 0..3 {
            fields.grad_m[i][a] = d.grad[a + 1][i][g];
        }
    }
    fields
}

fn partials<R: MolecularReal>(p: noncollinear_gga::Partials<R>) -> MetaPartials<R> {
    MetaPartials {
        energy: p.energy,
        n: p.n,
        m: p.m,
        flux_n: p.flux_n,
        flux_m: p.flux_m,
        tau: R::ZERO,
        t: [R::ZERO; 3],
    }
}

impl<R: MolecularReal> Points<R> {
    fn new(functional: &str, kind: Semilocal, base: &Density<R>) -> Result<Self> {
        let n = base.n[0].len();
        if kind.meta() {
            let f = R2scanRelativistic(false);
            let table = (0..n)
                .into_par_iter()
                .map(|g| {
                    if base.n[0][g] <= R::WEIGHT_CUTOFF {
                        return Ok(None);
                    }
                    let fields = meta_fields(base, g);
                    let h = noncollinear_meta::hessian(&f, &fields)?;
                    Ok(Some((fields, h)))
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Self::Meta(table));
        }
        let gradient = kind.gradient();
        let point = noncollinear_gga::Semilocal::new(functional, false)?;
        let table = (0..n)
            .into_par_iter()
            .map(|g| {
                if base.n[0][g] <= R::WEIGHT_CUTOFF {
                    return Ok(None);
                }
                let fields = gga_fields(base, gradient, g);
                let tape = R::noncollinear_record(&point, &fields)?;
                Ok(Some((fields, tape)))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::Gradient {
            point,
            gradient,
            table,
        })
    }

    /// The series along `delta`; the second-order potentials (the third derivatives of the
    /// functional, its costliest part) are formed only when `third` asks for them and are zero
    /// otherwise.
    fn series(&self, delta: &Density<R>, third: bool) -> Result<Series<R>> {
        let n = delta.n[0].len();
        let half = R::constant(0.5);
        let dot = |a: &[R], b: &[R]| -> R { a.iter().zip(b).map(|(a, b)| *a * *b).sum() };
        type Entry<R> = Option<(R, MetaPartials<R>, Option<MetaPartials<R>>)>;
        let entries: Vec<Entry<R>> = match self {
            Self::Gradient {
                point,
                gradient,
                table,
            } => (0..n)
                .into_par_iter()
                .map(|g| {
                    let Some((fields, tape)) = &table[g] else {
                        return Ok(None);
                    };
                    let d = gga_fields(delta, *gradient, g);
                    let first = R::noncollinear_slope(point, tape, fields, &d)?;
                    let second = third
                        .then(|| R::noncollinear_second(point, fields, &d))
                        .transpose()?;
                    let energy = half * dot(&first.to_array(), &d.to_array());
                    Ok(Some((energy, partials(first), second.map(partials))))
                })
                .collect::<Result<Vec<_>>>()?,
            Self::Meta(table) => (0..n)
                .into_par_iter()
                .map(|g| {
                    let Some((fields, hessian)) = &table[g] else {
                        return Ok(None);
                    };
                    let f = R2scanRelativistic(false);
                    let d = meta_fields(delta, g);
                    let change = d.to_array();
                    let acted: [R; noncollinear_meta::K] =
                        std::array::from_fn(|i| dot(&hessian[i], &change));
                    let energy = half * dot(&acted, &change);
                    let p = MetaFields::from_array(acted);
                    let first = MetaPartials {
                        energy: R::ZERO,
                        n: p.n,
                        m: p.m,
                        flux_n: p.grad_n,
                        flux_m: p.grad_m,
                        tau: p.tau,
                        t: p.t,
                    };
                    let second = third
                        .then(|| noncollinear_meta::second_change(&f, fields, &d, [R::ZERO; 4]))
                        .transpose()?;
                    Ok(Some((energy, first, second)))
                })
                .collect::<Result<Vec<_>>>()?,
        };
        let mut out = Series {
            energy: vec![R::ZERO; n],
            first: Potential::zero(n),
            second: Potential::zero(n),
        };
        for (g, entry) in entries.into_iter().enumerate() {
            if let Some((energy, first, second)) = entry {
                out.energy[g] = energy;
                out.first.set(g, &first);
                if let Some(second) = second {
                    out.second.set(g, &second);
                }
            }
        }
        Ok(out)
    }
}

impl<R: MolecularReal> Solid<R> {
    /// The pseudo-state whose density matrices are `x` (one `2m x 2m` block per k-point), with no
    /// fields.
    fn spinor_pseudo(&self, x: &[Matrix<R>]) -> Result<SpinorState<R>> {
        let n = self.grid.len();
        let mut coefficients = vec![];
        let mut occupations = vec![];
        for block in x {
            let (values, vectors) = eigen(super::gradient::hermitian(block))?;
            coefficients.push(vectors);
            occupations.push(values.to_vec());
        }
        Ok(SpinorState {
            eigenvalues: occupations.iter().map(|o| vec![R::ZERO; o.len()]).collect(),
            coefficients,
            occupations,
            hartree: vec![R::ZERO; n],
            potential: vec![vec![R::ZERO; n]; 4],
            flux: vec![],
            energy_density: vec![R::ZERO; n],
            adjoint_density: vec![R::ZERO; n],
            tau: vec![],
            magnetic: true,
            exchange_fraction: 0.,
            exchange_omega: 0.,
            nonlocal_b: None,
            nonlocal_reach: 0.,
            total_gradient: vec![],
            solvation: None,
        })
    }

    /// The exact-exchange operator of the Hermitian density change `t` (orbital basis) at the
    /// state's fraction, in the orbital basis.
    fn spinor_exchange_fock(
        &self,
        state: &SpinorState<R>,
        t: &[Matrix<R>],
    ) -> Result<Vec<Matrix<R>>> {
        let c = &state.coefficients;
        let part = natural_bands(t, c)?;
        let k = self
            .signed_weights(|| {
                self.spinor_exchange_matrices(
                    &part.0,
                    &part.1,
                    (state.exchange_fraction, state.exchange_omega),
                )
            })?
            .0;
        Ok(k.iter().zip(c).map(|(k, c)| c.adjoint() * k * c).collect())
    }

    /// The pseudo-state of the bands `part` with `factor` times the state's exact exchange.
    fn spinor_exchange_state(
        &self,
        state: &SpinorState<R>,
        part: Parts<R>,
        factor: f64,
    ) -> Result<SpinorState<R>> {
        let n = self.grid.len();
        let mut s = self.spinor_pseudo(&[])?;
        s.eigenvalues = part.1.iter().map(|o| vec![R::ZERO; o.len()]).collect();
        s.coefficients = part.0;
        s.occupations = part.1;
        s.hartree = vec![R::ZERO; n];
        s.exchange_fraction = factor * state.exchange_fraction;
        s.exchange_omega = state.exchange_omega;
        Ok(s)
    }

    /// The analytic forces (and stress) of one excited state of the spinor crystal whose converged
    /// state is `state`, on the whole k mesh without a space group.
    pub fn excited_forces_spinor(
        &self,
        basis: &Basis,
        state: &SpinorState<R>,
        functional: &str,
        request: &Request,
        group: Option<&Solid<R>>,
    ) -> Result<Forces> {
        let definition = mandacaru_models::functional(functional)?;
        let kind = definition.semilocal;
        if self.sym.is_some() || self.flip.is_some() || self.time_reversal {
            return Err(invalid(
                "the excited-state force is formed on the whole mesh, without a space group",
            ));
        }
        let (nk, n, m2) = (self.kpoints.len(), self.grid.len(), 2 * self.m());
        let total = request.mesh_points.max(1);
        if nk != total {
            return Err(invalid(
                "the excited-state force needs every point of the mesh",
            ));
        }
        let (gradient, meta) = (kind.gradient() || kind.meta(), kind.meta());
        // The points the response rows were formed on.
        let response_kpoints = std::cell::Cell::new(nk);
        let solve = |tda: bool, bands: usize| -> Result<Kept<R>> {
            let asked = Response {
                tda,
                kernel: Kernel::Adiabatic,
                triplet: false,
                roots: 1,
                bands,
                mesh_points: total,
            };
            if let Some(sub) = group {
                if let Some(kept) = self.response_spinor_on_group(sub, state, functional, &asked)? {
                    response_kpoints.set(sub.kpoints.len());
                    return Ok(kept);
                }
            }
            let mut kept = None;
            self.response_spinor_keeping(state, functional, &asked, Some(&mut kept))?;
            kept.ok_or_else(|| invalid("the response kept no solution"))
        };
        let excitation = solve(request.tda, request.bands)?;
        let dimension = excitation.energies.len();
        if request.root >= dimension {
            return Err(invalid(format!(
                "root {} requested but the response has {dimension} roots",
                request.root
            )));
        }
        let root = request.root;
        let omega = excitation.energies[root];
        let gap = excitation
            .energies
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != root)
            .map(|(_, e)| (*e - omega).mag().report())
            .fold(f64::INFINITY, f64::min);
        if !request.derivatives {
            return Ok(Forces {
                omega: omega.report(),
                forces: vec![],
                ground_forces: vec![],
                stress: None,
                ground_stress: None,
                transitions: dimension,
                gap,
                asymmetry: (0., 0.),
                operations: 1,
                swept_kpoints: nk,
                response_kpoints: response_kpoints.get(),
            });
        }
        if gap < DEGENERATE {
            return Err(invalid(format!(
                "the root {root} of the crystal is degenerate (gap {gap:e} Ha): a multiplet has no single gradient"
            )));
        }
        // For a Casida root over every band the excitation's own matrices are the orbital
        // Hessian of the ground state.
        let hessian = if !request.tda && request.bands == 0 {
            None
        } else {
            Some(solve(false, 0)?)
        };
        let ground = hessian.as_ref().unwrap_or(&excitation);
        let occupied: Vec<usize> = (0..nk)
            .map(|b| {
                state.occupations[b]
                    .iter()
                    .filter(|f| **f > R::constant(0.5))
                    .count()
            })
            .collect();
        let c = &state.coefficients;
        let real = |v: R| Complex::new(v, R::ZERO);
        let number = R::constant(total as f64);
        // The amplitudes as orbital matrices and the change of the orbital occupation.
        let mut kmat = vec![Matrix::<R>::zeros(m2, m2); nk];
        let mut q = vec![Matrix::<R>::zeros(m2, m2); nk];
        for b in 0..nk {
            let o = occupied[b];
            let mut xb = Matrix::<R>::zeros(o, m2 - o);
            let mut yb = Matrix::<R>::zeros(o, m2 - o);
            for (e, el) in excitation.elements.iter().enumerate() {
                if el.block == b {
                    xb[(el.i, el.a - o)] = excitation.x[(e, root)];
                    yb[(el.i, el.a - o)] = excitation.y[(e, root)];
                }
            }
            let qvv = (xb.adjoint() * &xb).transpose() + yb.adjoint() * &yb;
            let qoo = (&xb * xb.adjoint()).transpose() + &yb * yb.adjoint();
            let scale = number.root();
            for i in 0..o {
                for a in o..m2 {
                    kmat[b][(a, i)] = xb[(i, a - o)] * real(scale);
                    kmat[b][(i, a)] = yb[(i, a - o)] * real(scale);
                }
                for j in 0..o {
                    q[b][(i, j)] = -qoo[(i, j)] * real(number);
                }
            }
            for a in 0..m2 - o {
                for bb in 0..m2 - o {
                    q[b][(o + a, o + bb)] = qvv[(a, bb)] * real(number);
                }
            }
        }
        let back = |x: &[Matrix<R>]| -> Blocks<R> {
            (0..nk).map(|b| &c[b] * &x[b] * c[b].adjoint()).collect()
        };
        let delta = back(&q);
        let transition = back(&kmat);
        let imaginary = Complex::new(R::ZERO, R::ONE);
        let hermitian = super::gradient::hermitian::<R>;
        let parts: [Blocks<R>; 2] = [
            transition.iter().map(hermitian).collect(),
            transition
                .iter()
                .map(|t| hermitian(&(t * (-imaginary))))
                .collect(),
        ];
        let ground_density: Blocks<R> = (0..nk)
            .map(|b| {
                let mut x = c[b].clone();
                for (j, mut column) in x.column_iter_mut().enumerate() {
                    column *= real(state.occupations[b][j]);
                }
                x * c[b].adjoint()
            })
            .collect();
        let density = |x: &[Matrix<R>]| -> Result<Density<R>> {
            let s = self.spinor_pseudo(x)?;
            let (n, grad, tau) =
                self.spinor_density(&s.coefficients, &s.occupations, gradient, meta);
            Ok(Density { n, grad, tau })
        };
        let mut base = density(&ground_density)?;
        if !state.magnetic {
            // A non-magnetic ground state has no magnetization.
            for c in 1..4 {
                base.n[c].iter_mut().for_each(|v| *v = R::ZERO);
                base.tau[c].iter_mut().for_each(|v| *v = R::ZERO);
                for a in 0..3 {
                    base.grad[c][a].iter_mut().for_each(|v| *v = R::ZERO);
                }
            }
        }
        let points = Points::new(functional, kind, &base)?;
        let nonlocal = definition.nonlocal_b.map(|b| {
            NonlocalGround::total(
                self,
                b,
                state.nonlocal_reach,
                base.n[0].clone(),
                base.grad[0].clone(),
            )
        });
        // The curves whose explicit pair derivatives belong to the excited state.
        let mut nonlocal_pairs = vec![];
        let exact = state.exchange_fraction;
        // The kernel along the two Hermitian parts of the transition density.
        let two = R::constant(2.);
        let mut tau_potential = vec![];
        let mut third = Potential::<R>::zero(n);
        let mut kernel_energy = vec![vec![R::ZERO; n]; 2];
        let mut tau_total = vec![];
        for (part, matrices) in parts.iter().enumerate() {
            let delta_t = density(matrices)?;
            let s = points.series(&delta_t, true)?;
            for g in 0..n {
                kernel_energy[part][g] = two * s.energy[g];
            }
            third.add(two, &s.second);
            let mut potential = s.first;
            if let Some(nl) = &nonlocal {
                let [first, second] = nl.along_total(&delta_t.n[0], &delta_t.grad[0]);
                for g in 0..n {
                    kernel_energy[part][g] += second.energy[g];
                }
                add_curve(&mut potential, &first);
                add_curve(&mut third, &second);
                nonlocal_pairs.push(second);
            }
            let v = self.gradient_hartree(&delta_t.n[0])?;
            for g in 0..n {
                potential.s[0][g] += v[g];
            }
            tau_total.push(delta_t.n[0].clone());
            tau_potential.push(potential);
        }
        // The `2m x 2m` matrices of a potential between the Bloch sums, in the orbital basis.
        let matrices_of = |p: &Potential<R>| -> Vec<Matrix<R>> {
            (0..nk)
                .map(|k| {
                    let channels: [Matrix<R>; 4] = std::array::from_fn(|ch| {
                        self.potential_matrix(k, &p.s[ch], &p.v[ch], &p.t[ch])
                    });
                    c[k].adjoint()
                        * crate::atom_centered::periodic::solid::assemble(&channels)
                        * &c[k]
                })
                .collect()
        };
        let first_part = matrices_of(&tau_potential[0]);
        let second_part = matrices_of(&tau_potential[1]);
        let mut g_mo: Vec<Matrix<R>> = first_part
            .into_iter()
            .zip(second_part)
            .map(|(a, b)| a + b * imaginary)
            .collect();
        // The two Hermitian parts of the transition density in the orbital basis, and their exact
        // exchange in `G`.
        let parts_mo: [Vec<Matrix<R>>; 2] = [
            kmat.iter().map(hermitian).collect(),
            kmat.iter()
                .map(|k| hermitian(&(k * (-imaginary))))
                .collect(),
        ];
        if exact != 0. {
            for (part, t) in parts_mo.iter().enumerate() {
                for (g, f) in g_mo.iter_mut().zip(self.spinor_exchange_fock(state, t)?) {
                    *g += if part == 0 { f } else { f * imaginary };
                }
            }
        }
        // The `+U` shells: a quadratic energy of the shell occupations, so the potential change
        // of an occupation change is linear and each term moves with the overlap alone. The
        // ground state's potential and those of the transition density's parts.
        let shells = |x: &[Matrix<R>]| -> Result<_> {
            let s = self.spinor_pseudo(x)?;
            let n = self.hubbard_spinor_occupations(&s.coefficients, &s.occupations, exact, true);
            let (_, v) = self.hubbard_spinor_potentials(&n, &[])?;
            let zero: Vec<[Matrix<R>; 4]> = n
                .iter()
                .map(|b| std::array::from_fn(|i| Matrix::zeros(b[i].nrows(), b[i].ncols())))
                .collect();
            let (_, origin) = self.hubbard_spinor_potentials(&zero, &[])?;
            Ok(v.iter()
                .zip(&origin)
                .map(|(v, o)| std::array::from_fn(|i| &v[i] - &o[i]))
                .collect::<Vec<[Matrix<R>; 4]>>())
        };
        let hubbard = if self.has_hubbard() {
            let ground_n =
                self.hubbard_spinor_occupations(c, &state.occupations, exact, state.magnetic);
            let v0 = self.hubbard_spinor_potentials(&ground_n, &[])?.1;
            Some((v0, [shells(&parts[0])?, shells(&parts[1])?]))
        } else {
            None
        };
        // Add the `+U` Fock of the potentials `v`, times `factor`, to the orbital matrices `f`.
        let add_shells = |f: &mut [Matrix<R>], v: &Vec<[Matrix<R>; 4]>, factor: Complex<R>| {
            for (b, f) in f.iter_mut().enumerate() {
                *f += c[b].adjoint() * self.hubbard_spinor_fock(b, v) * &c[b] * factor;
            }
        };
        if let Some((_, transition)) = &hubbard {
            add_shells(&mut g_mo, &transition[0], real(R::ONE));
            add_shells(&mut g_mo, &transition[1], imaginary);
        }
        // The first-order Fock of a density change `P`.
        let fock1 = |x: &[Matrix<R>]| -> Result<Potential<R>> {
            let delta = density(x)?;
            let mut out = points.series(&delta, false)?.first;
            let v = self.gradient_hartree(&delta.n[0])?;
            for g in 0..n {
                out.s[0][g] += v[g];
            }
            if let Some(nl) = &nonlocal {
                let [first, _] = nl.along_total(&delta.n[0], &delta.grad[0]);
                add_curve(&mut out, &first);
            }
            Ok(out)
        };
        let third_mo = matrices_of(&third);
        let gamma3: Vec<Matrix<R>> = (0..nk)
            .map(|b| &g_mo[b] * kmat[b].adjoint() + g_mo[b].adjoint() * &kmat[b])
            .collect();
        // The virtual bands outside a window stay canonical by their own multipliers.
        let mut outside = vec![Matrix::<R>::zeros(m2, m2); nk];
        for b in 0..nk {
            let o = occupied[b];
            let top = if request.bands == 0 {
                m2
            } else {
                (o + request.bands).min(m2)
            };
            let e = &state.eigenvalues[b];
            for out in top..m2 {
                for inside in o..top {
                    let gap = e[out] - e[inside];
                    if gap.mag() < R::constant(DEGENERATE) {
                        return Err(invalid(
                            "the band window of the response cuts a degenerate level",
                        ));
                    }
                    let value = -gamma3[b][(out, inside)] / real(gap);
                    outside[b][(out, inside)] = value;
                    outside[b][(inside, out)] = value.conj();
                }
            }
        }
        let gamma_of = |y: &[Matrix<R>], fock: &[Matrix<R>]| -> Vec<Matrix<R>> {
            (0..nk)
                .map(|b| {
                    let o = occupied[b];
                    let mut g = gamma3[b].clone();
                    for p in 0..m2 {
                        let e = real(state.eigenvalues[b][p]);
                        for r in 0..m2 {
                            g[(p, r)] += e * (q[b][(p, r)] + y[b][(p, r)]);
                        }
                        for r in 0..o {
                            g[(p, r)] += fock[b][(p, r)] + third_mo[b][(p, r)];
                        }
                    }
                    g
                })
                .collect()
        };
        // The right-hand side of the Z-vector.
        let mut with_delta = delta.clone();
        for b in 0..nk {
            with_delta[b] += &c[b] * &outside[b] * c[b].adjoint();
        }
        let mut f_delta = matrices_of(&fock1(&with_delta)?);
        // The same densities in the orbital basis, for the exact exchange of the first-order Fock.
        let add_exchange = |f: &mut [Matrix<R>], y: &[Matrix<R>]| -> Result<()> {
            if exact != 0. {
                let t: Vec<Matrix<R>> = q.iter().zip(y).map(|(a, b)| a + b).collect();
                for (f, x) in f.iter_mut().zip(self.spinor_exchange_fock(state, &t)?) {
                    *f += x;
                }
            }
            Ok(())
        };
        add_exchange(&mut f_delta, &outside)?;
        if hubbard.is_some() {
            add_shells(&mut f_delta, &shells(&with_delta)?, real(R::ONE));
        }
        // A solvated reference: the reaction field moves with the density (see [`super::solvent`]).
        let solvated = state.solvation.clone();
        if solvated.is_some() {
            let change = self.solvent_change(&ground_density, &with_delta)?;
            self.add_solvent_fock(&mut f_delta, c, &change)?;
        }
        let gamma0 = gamma_of(&outside, &f_delta);
        let nu = ground.elements.len();
        let mut rhs = Matrix::<R>::zeros(2 * nu, 1);
        for (e, el) in ground.elements.iter().enumerate() {
            let g = gamma0[el.block][(el.a, el.i)] - gamma0[el.block][(el.i, el.a)].conj();
            rhs[(e, 0)] = -g;
            rhs[(nu + e, 0)] = -g.conj();
        }
        let mut big = Matrix::<R>::zeros(2 * nu, 2 * nu);
        for i in 0..nu {
            for j in 0..nu {
                big[(i, j)] = ground.a[(i, j)];
                big[(i, nu + j)] = ground.b[(i, j)];
                big[(nu + i, j)] = ground.b[(i, j)].conj();
                big[(nu + i, nu + j)] = ground.a[(i, j)].conj();
            }
        }
        let hessian = big.clone();
        let factor = big.cholesky().ok_or_else(|| {
            invalid("the orbital Hessian of the ground state is not positive definite (the Z-vector has no solution)")
        })?;
        let z = if solvated.is_some() {
            super::solvent::coupled_solve(&hessian, &factor, &rhs, |z| {
                let mut y: Vec<_> = outside.iter().map(|o| o.clone() * real(R::ZERO)).collect();
                for (e, el) in ground.elements.iter().enumerate() {
                    y[el.block][(el.a, el.i)] = z[(e, 0)];
                    y[el.block][(el.i, el.a)] = z[(e, 0)].conj();
                }
                let change = self.solvent_change(&ground_density, &back(&y))?;
                let mut f: Vec<_> = y.iter().map(|y| y.clone() * real(R::ZERO)).collect();
                self.add_solvent_fock(&mut f, c, &change)?;
                let mut out = z.clone() * real(R::ZERO);
                for (e, el) in ground.elements.iter().enumerate() {
                    let v = f[el.block][(el.a, el.i)] * real(R::ONE);
                    out[(e, 0)] = v;
                    out[(nu + e, 0)] = v.conj();
                }
                Ok(out)
            })?
        } else {
            factor.solve(&rhs)
        };
        let mut y = outside.clone();
        for (e, el) in ground.elements.iter().enumerate() {
            y[el.block][(el.a, el.i)] = z[(e, 0)];
            y[el.block][(el.i, el.a)] = z[(e, 0)].conj();
        }
        // The relaxed density and the energy-weighted density.
        let y_ao = back(&y);
        let relaxed: Blocks<R> = delta.iter().zip(&y_ao).map(|(a, b)| a + b).collect();
        let p_potential = fock1(&relaxed)?;
        let mut f_relaxed = matrices_of(&p_potential);
        add_exchange(&mut f_relaxed, &y)?;
        let shells_relaxed = if hubbard.is_some() {
            let v = shells(&relaxed)?;
            add_shells(&mut f_relaxed, &v, real(R::ONE));
            Some(v)
        } else {
            None
        };
        let reaction = match &solvated {
            Some(own) => {
                let change = self.solvent_change(&ground_density, &relaxed)?;
                self.add_solvent_fock(&mut f_relaxed, c, &change)?;
                // The potential of the ground field is that of the state's own scalar field.
                let mut own = own.clone();
                own.v_solv_atom.iter_mut().for_each(|v| *v = 0.);
                Some((own, change))
            }
            None => None,
        };
        let gamma = gamma_of(&y, &f_relaxed);
        let half = R::constant(0.5);
        let (mut same, mut mixed) = (0f64, 0f64);
        for b in 0..nk {
            let o = occupied[b];
            for p in 0..m2 {
                for r in 0..p {
                    let d = (gamma[b][(p, r)] - gamma[b][(r, p)].conj()) * real(half);
                    let size = d.re.mag().larger(d.im.mag()).report();
                    if (p < o) == (r < o) {
                        same = same.max(size);
                    } else {
                        mixed = mixed.max(size);
                    }
                }
            }
        }
        let mut weighted: Blocks<R> = (0..nk)
            .map(|b| &c[b] * hermitian(&gamma[b]) * c[b].adjoint())
            .collect();
        // The overlap derivative of the `+U` terms joins the energy-weighted density with the
        // opposite sign: `tr[V(ground) n(P)]`, `tr[V(P) n(ground)]` and `Omega_U` of the
        // transition density. The overlap acts on both spin components alike.
        if let (Some((v0, transition)), Some(v_p)) = (&hubbard, &shells_relaxed) {
            for (b, w) in weighted.iter_mut().enumerate() {
                let mut z = self.hubbard_spinor_overlap_response(b, &relaxed[b], v0);
                z += self.hubbard_spinor_overlap_response(b, &ground_density[b], v_p);
                for (matrices, v) in parts.iter().zip(transition) {
                    z += self.hubbard_spinor_overlap_response(b, &matrices[b], v)
                        * real(R::constant(2.));
                }
                let m = self.m();
                // `z` already sums both spins, and the sweep sums both diagonal blocks.
                let z = z * real(R::constant(0.5));
                for s in 0..2 {
                    let mut block = w.view_mut((s * m, s * m), (m, m));
                    block -= &z;
                }
            }
        }
        // The passes.
        let mut states: Vec<(SpinorState<R>, Part)> =
            vec![(self.spinor_pseudo(&relaxed)?, Part::OneBody)];
        // Coulomb forms `lambda/2 (rho|rho)`, and what the stress needs of them.
        let mut explicit = [[R::ZERO; 3]; 3];
        let no_charges = vec![0.; self.charges.len()];
        let add_virial = |explicit: &mut [[R; 3]; 3], rho: &[R], charges: &[f64], scale: R| {
            let v = self.es.virial_at(&self.grid, rho, charges, None);
            for i in 0..3 {
                for j in 0..3 {
                    explicit[i][j] += scale * v[i][j];
                }
            }
        };
        let charge = |x: &[Matrix<R>]| -> Result<Vec<R>> { Ok(density(x)?.n.swap_remove(0)) };
        let form =
            |x: &[Matrix<R>], lambda: R, explicit: &mut [[R; 3]; 3]| -> Result<SpinorState<R>> {
                let mut s = self.spinor_pseudo(x)?;
                let rho = charge(x)?;
                let v = self.gradient_hartree(&rho)?;
                s.hartree = v.iter().map(|v| *v * lambda).collect();
                s.adjoint_density = rho.iter().map(|r| *r * lambda).collect();
                if request.stress {
                    add_virial(explicit, &rho, &no_charges, lambda);
                }
                Ok(s)
            };
        let plus: Blocks<R> = ground_density
            .iter()
            .zip(&relaxed)
            .map(|(a, b)| a + b)
            .collect();
        states.push((form(&plus, R::ONE, &mut explicit)?, Part::Hartree));
        states.push((
            form(&ground_density, -R::ONE, &mut explicit)?,
            Part::Hartree,
        ));
        states.push((form(&relaxed, -R::ONE, &mut explicit)?, Part::Hartree));
        for matrices in &parts {
            states.push((form(matrices, two, &mut explicit)?, Part::Hartree));
        }
        if request.stress {
            let rho = charge(&relaxed)?;
            add_virial(&mut explicit, &rho, &self.charges, R::ONE);
            add_virial(&mut explicit, &rho, &no_charges, -R::ONE);
        }
        let field = |x: &[Matrix<R>], p: &Potential<R>, energy: Vec<R>| -> Result<SpinorState<R>> {
            let mut s = self.spinor_pseudo(x)?;
            s.potential = p.s.clone();
            if gradient {
                s.flux = p.v.clone();
            }
            if meta {
                s.tau = p.t.clone();
            }
            s.energy_density = energy;
            Ok(s)
        };
        // The exchange-correlation potential of the ground state along `P` ...
        let mut own = Potential::<R>::zero(n);
        for ch in 0..4 {
            own.s[ch] = state.potential[ch].clone();
            if state.flux.first().is_some_and(|f| f[0].len() == n) {
                own.v[ch] = state.flux[ch].clone();
            }
            if !state.tau.is_empty() {
                own.t[ch] = state.tau[ch].clone();
            }
        }
        let p_density = density(&relaxed)?;
        let mut energy_p = vec![R::ZERO; n];
        for ch in 0..4 {
            for g in 0..n {
                energy_p[g] += own.s[ch][g] * p_density.n[ch][g];
                if gradient {
                    for a in 0..3 {
                        energy_p[g] += own.v[ch][a][g] * p_density.grad[ch][a][g];
                    }
                }
                if meta {
                    energy_p[g] += own.t[ch][g] * p_density.tau[ch][g];
                }
            }
        }
        if let Some(nl) = &nonlocal {
            // The weight derivative of the pair sum is not the potential against the density.
            let [first, _] = nl.along_total(&p_density.n[0], &p_density.grad[0]);
            for g in 0..n {
                let mut potential = nl.potential.0[g] * p_density.n[0][g];
                for a in 0..3 {
                    potential += nl.potential.1[a][g] * p_density.grad[0][a][g];
                }
                energy_p[g] += first.energy[g] - potential;
            }
            nonlocal_pairs.push(first);
        }
        let mut along = field(&relaxed, &own, energy_p)?;
        along.solvation = reaction.as_ref().map(|(own, _)| own.clone());
        states.push((along, Part::Field));
        // ... the kernel along `P` and the third derivative along `tau` on the ground density,
        // whose Hartree parts are in the forms above ...
        let mut on_ground = points.series(&p_density, false)?.first;
        if nonlocal.is_some() {
            if let Some(first) = nonlocal_pairs.last() {
                add_curve(&mut on_ground, first);
            }
        }
        on_ground.add(R::ONE, &third);
        if let Some((_, change)) = &reaction {
            for scalar in on_ground.s.iter_mut().take(1) {
                for (s, v) in scalar.iter_mut().zip(&change.v_solv_atom) {
                    *s += R::constant(*v);
                }
            }
        }
        let mut ground_field = field(&ground_density, &on_ground, vec![R::ZERO; n])?;
        ground_field.solvation = reaction.as_ref().map(|(_, change)| change.clone());
        states.push((ground_field, Part::Field));
        // ... and the kernel itself along the transition densities: `Omega_K = tr[G tau]`, whose
        // derivative at fixed ground density is twice `G` on them (the Hartree part is in the
        // forms).
        for (part, matrices) in parts.iter().enumerate() {
            let mut xc = tau_potential[part].clone();
            let v = self.gradient_hartree(&tau_total[part])?;
            for g in 0..n {
                xc.s[0][g] -= v[g];
            }
            let mut scaled = Potential::<R>::zero(n);
            scaled.add(two, &xc);
            states.push((
                field(matrices, &scaled, kernel_energy[part].clone())?,
                Part::Field,
            ));
        }
        let mut overlap = self.spinor_pseudo(&weighted)?;
        overlap.eigenvalues = overlap.occupations.clone();
        for occupations in &mut overlap.occupations {
            occupations.iter_mut().for_each(|v| *v = R::ONE);
        }
        states.push((overlap, Part::Overlap));
        // The exact exchange: the cross term of the ground and relaxed densities,
        // `(E_x(D + P) - E_x(D - P)) / 2`, and `Omega_x = 2 E_x` of each Hermitian part of the
        // transition density, each from its natural orbitals with signed weights.
        if exact != 0. {
            let p_mo: Vec<Matrix<R>> = q.iter().zip(&y).map(|(a, b)| a + b).collect();
            let mut exchange = vec![];
            for sign in [1., -1.] {
                let sum: Vec<Matrix<R>> = p_mo
                    .iter()
                    .enumerate()
                    .map(|(b, p)| {
                        let mut t = p * real(R::constant(sign));
                        for i in 0..m2 {
                            t[(i, i)] += real(state.occupations[b][i]);
                        }
                        t
                    })
                    .collect();
                let total = natural_bands(&sum, c)?;
                exchange.push(self.spinor_exchange_state(state, total, 0.5 * sign)?);
            }
            for t in &parts_mo {
                let bands = natural_bands(t, c)?;
                exchange.push(self.spinor_exchange_state(state, bands, 2.)?);
            }
            // Their strain derivatives come from the sweep's own exchange terms.
            states.extend(exchange.into_iter().map(|s| (s, Part::Field)));
        }
        if request.stress {
            for curve in &nonlocal_pairs {
                for i in 0..3 {
                    for j in 0..3 {
                        explicit[i][j] += curve.virial[i][j];
                    }
                }
            }
        }
        if request.stress {
            if let Some((_, change)) = &reaction {
                for i in 0..3 {
                    for j in 0..3 {
                        explicit[i][j] += R::constant(change.continuum_virial[i][j]);
                    }
                }
            }
        }
        let passes: Vec<(&SpinorState<R>, Part)> = states.iter().map(|(s, p)| (s, *p)).collect();
        // The exact exchange of these passes reads band weights of either sign.
        let (excited, excited_sigma) = self.signed_weights(|| {
            force::derivatives_passes(
                self,
                &passes,
                basis,
                request.stress,
                request
                    .stress
                    .then(|| explicit.map(|row| row.map(|v| v.report()))),
                false,
            )
        })?;
        let (ground_forces, ground_stress) = force::derivatives_passes(
            self,
            &[(state, Part::All)],
            basis,
            request.stress,
            None,
            false,
        )?;
        let forces = ground_forces
            .iter()
            .zip(&excited)
            .enumerate()
            .map(|(atom, (g, e))| {
                std::array::from_fn(|k| {
                    let pairs: R = nonlocal_pairs.iter().map(|c| c.force[3 * atom + k]).sum();
                    let solvent = reaction
                        .as_ref()
                        .map_or(0., |(_, change)| change.nuclear_forces[atom][k]);
                    g[k] + e[k] - pairs.report() + solvent
                })
            })
            .collect();
        let stress = ground_stress
            .zip(excited_sigma)
            .map(|(g, e)| std::array::from_fn(|i| std::array::from_fn(|j| g[i][j] + e[i][j])));
        Ok(Forces {
            omega: omega.report(),
            forces,
            ground_forces,
            stress,
            ground_stress,
            transitions: dimension,
            gap,
            asymmetry: (same, mixed),
            operations: 1,
            swept_kpoints: nk,
            response_kpoints: response_kpoints.get(),
        })
    }
}
