//! The analytic gradient of one excited state of a spinor Kohn-Sham reference on the atom-centered
//! engine of an all-electron molecule (`NAO`; adiabatic LDA or PBE, a Kramers-unpolarized or a
//! magnetized reference, with or without the ZORA spin-orbit term), Tamm-Dancoff or Casida.
//!
//! The Lagrangian is that of [`super::gradient`] (`omega = tr(F Delta) + [E''[T_p] + E''[T_q]] / 4`,
//! the Z-vector from the occupied-empty block of `A`, the energy-weighted density `A` Hermitian
//! part), with the engine's own kernels: the first-order Fock is [`Spinor::first_order_fock`] on
//! the engine's points, its third-order part the half second change of the noncollinear
//! reduction at the engine's points ([`SpinorXcKernel::second_fields`]), and the explicit
//! derivative the engine's spinor force contraction ([`spinor_terms`]) at the fixed density with
//! the exchange-correlation fields of the curve: `[G(D + P) - G(D - P)] / 2` with the fields
//! `v_0 +- dv[P]`, and `G(D + T) + G(D - T) - 2 G(D)` with `v_0 +- dv[T] + d^2 v[T, T] / 2` (the
//! energy per volume that weighs the motion of the points follows the same curve).
use super::gradient::{check_meta_spin_flip, Diagnostics, SpinorGradient};
use super::{invalid, per_type, project, real_column, spin_turn, Matrix, Spinor};
use crate::atom_centered::{
    gradient as engine_gradient,
    kernel::XcFieldSet,
    nonlocal_curve::nonlocal_curve,
    ri_gradient::fitted_spinor_exchange_gradient,
    spinor::XcFields,
    spinor_exchange::spinor_exchange_gradient,
    spinor_gradient::{spinor_terms, SpinorDensities},
};
use crate::real::MolecularReal;
use crate::{
    excitations::gradient::z_vector, excitations::Approximation, excitations::Excitations,
    MeanField, MolecularIntegrals,
};
use mandacaru_math::{raised_tolerance, Result};
use mandacaru_models::noncollinear;
use nalgebra::{DMatrix, RealField};
use num_complex::Complex;

fn unsupported(what: &str) -> mandacaru_math::Error {
    mandacaru_math::Error::Unsupported(what.into())
}

/// The relative size of `(A + B) N` above which [`Spinor::turn_projection`] acts.
const BROKEN_TURN: f64 = 1e-9;

/// A root's amplitudes as the solve's projected problem holds them, and the multipliers of the
/// spin turns: see [`Spinor::turn_projection`].
struct Turned<R: MolecularReal> {
    p: DMatrix<Complex<R>>,
    q: DMatrix<Complex<R>>,
    /// The Hermitian operators `i/2 sum_a c_a i sigma_a` of the multipliers of `p` and `q`.
    multipliers: [Matrix<R>; 2],
}

/// The sum `sum_k c_k fields_k` of exchange-correlation field sets.
fn combine<R: MolecularReal>(terms: &[(R, &XcFields<R>)]) -> XcFields<R> {
    let first = terms[0].1;
    let mut out = XcFields {
        energy: R::ZERO,
        density: vec![R::ZERO; first.density.len()],
        potential: first
            .potential
            .iter()
            .map(|p| vec![R::ZERO; p.len()])
            .collect(),
        flux: first
            .flux
            .iter()
            .map(|f| std::array::from_fn(|i| vec![R::ZERO; f[i].len()]))
            .collect(),
        tau: first.tau.iter().map(|t| vec![R::ZERO; t.len()]).collect(),
    };
    for &(c, term) in terms {
        for (dst, src) in out.density.iter_mut().zip(&term.density) {
            *dst += c * *src;
        }
        for (d, s) in out.potential.iter_mut().zip(&term.potential) {
            for (dst, src) in d.iter_mut().zip(s) {
                *dst += c * *src;
            }
        }
        for (d, s) in out.tau.iter_mut().zip(&term.tau) {
            for (dst, src) in d.iter_mut().zip(s) {
                *dst += c * *src;
            }
        }
        for (d, s) in out.flux.iter_mut().zip(&term.flux) {
            for i in 0..3 {
                for (dst, src) in d[i].iter_mut().zip(&s[i]) {
                    *dst += c * *src;
                }
            }
        }
    }
    out
}

impl<R: MolecularReal> Spinor<'_, R> {
    /// The Casida solves (and Tamm-Dancoff where `i` closes the turns) hold `A + B` (and then
    /// `A - B`) on the complement of the spin turns `N`, with `P = 1 - N N^T`. Where `(A + B) N`
    /// vanishes on the excitation operator that is the operator itself. r2SCAN's transitions are
    /// on a finer rule than the ground state, whose turns are then only approximately null
    /// (`2e-5 Ha`), and `omega = (p P (A + B) P p + q (A - B) q) / 2` depends on the reference
    /// through `N` as well. With `M` the three turns `(C_v^+ i sigma_a C_o)`, that dependence is
    /// `-[b . dM^T p' + c . dM^T q']`, `b = M^+ (A + B) p'`, `c = M^+ (A - B) q'`, `p' = P p`
    /// (`q' = q` where only `A + B` is projected). `None` where nothing is projected or `N` is
    /// null to [`BROKEN_TURN`].
    fn turn_projection(
        &self,
        x_op: &Self,
        approximation: Approximation,
        p: &DMatrix<Complex<R>>,
        q: &DMatrix<Complex<R>>,
    ) -> Result<Option<Turned<R>>> {
        let casida = approximation == Approximation::Casida;
        if self.rotations.is_empty() || !(casida || self.closed) {
            return Ok(None);
        }
        let columns = |x: &[R]| DMatrix::from_column_slice(x.len(), 1, x);
        let mut broken = R::ZERO;
        for n in &self.rotations {
            broken = RealField::max(broken, x_op.bare(&columns(n), true, false)?.norm());
        }
        if !(broken > per_type::<R>(BROKEN_TURN, 1e-3)) {
            return Ok(None);
        }
        let (m, o, v) = (self.m, self.o, self.v);
        let (co, cv) = (self.orbitals.columns(0, o), self.orbitals.columns(o, v));
        let turns: Vec<Matrix<R>> = (0..3).map(|a| spin_turn::<R>(m, a)).collect();
        let raw: Vec<Vec<R>> = turns
            .iter()
            .map(|k| real_column(&(cv.adjoint() * k * co).transpose()))
            .collect();
        let modes = DMatrix::from_fn(raw[0].len(), 3, |r, a| raw[a][r]);
        // The pseudo-inverse keeps the directions `spin_rotations` keeps.
        let floor = per_type::<R>(1e-12, 1e-6);
        let inverse = (modes.transpose() * &modes)
            .pseudo_inverse(floor)
            .map_err(|_| invalid("the spin turns have no pseudo-inverse"))?;
        let solve = |x: &DMatrix<R>| &inverse * (modes.transpose() * x);
        let projected = |x: &DMatrix<Complex<R>>| {
            let column = columns(&real_column(x));
            let rest = &column - &modes * solve(&column);
            self.amplitudes(rest.as_slice())
        };
        let p = projected(p);
        let q = if self.closed { projected(q) } else { q.clone() };
        let multiplier = |x: &DMatrix<Complex<R>>, plus: bool| -> Result<Matrix<R>> {
            let c = solve(&x_op.bare(&columns(&real_column(x)), plus, !plus)?);
            let mut sum = Matrix::<R>::zeros(2 * m, 2 * m);
            for (a, k) in turns.iter().enumerate() {
                sum += k * Complex::new(R::ZERO, R::constant(0.5) * c[a]);
            }
            Ok(sum)
        };
        let multipliers = [multiplier(&p, true)?, multiplier(&q, false)?];
        Ok(Some(Turned { p, q, multipliers }))
    }

    /// The AO-frame Pauli channel matrices (real, symmetric) of a Hermitian `2m x 2m` change in
    /// the orthonormal frame.
    fn atomic_channels(&self, x: &Matrix<R>) -> Vec<DMatrix<R>> {
        let (m, l) = (self.m, &self.integrals.lowdin);
        (0..4)
            .map(|a| {
                let c = noncollinear::component(x, m, a).map(|z| z.re);
                l * ((&c + c.transpose()) * R::constant(0.5)) * l.transpose()
            })
            .collect()
    }

    /// The exchange-correlation fields of the reference itself, at the engine's points.
    fn atomic_ground(&self) -> Result<XcFields<R>> {
        let engine = self.atomic_engine()?;
        match (&self.engine_kernel, &self.engine_meta) {
            (Some(kernel), _) => kernel.ground_fields(engine),
            (None, Some(meta)) => meta.ground_fields(engine),
            (None, None) => Err(invalid("the spinor response has no atom-centered kernel")),
        }
    }

    fn atomic_engine(&self) -> Result<&crate::atom_centered::Engine<R>> {
        self.fine
            .as_deref()
            .or(self.integrals.atomic.as_deref())
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))
    }

    /// The first-order exchange-correlation fields along the Hermitian change `x`.
    fn atomic_first(&self, x: &Matrix<R>) -> Result<XcFields<R>> {
        let (engine, change) = (self.atomic_engine()?, self.atomic_channels(x));
        match (&self.engine_kernel, &self.engine_meta) {
            (Some(kernel), _) => kernel.first_fields(engine, &change),
            (None, Some(meta)) => meta.first_fields(engine, &change),
            (None, None) => Err(invalid("the spinor response has no atom-centered kernel")),
        }
    }

    /// Half the second-order Fock `F2[t, t] / 2` of the exchange-correlation along the Hermitian
    /// direction `t` (`2m x 2m`, orthonormal frame) and the `t^2` coefficient of its fields.
    fn atomic_second(&self, t: &Matrix<R>) -> Result<(Matrix<R>, XcFields<R>)> {
        let (engine, change) = (self.atomic_engine()?, self.atomic_channels(t));
        let (fields, mut channels) = match (&self.engine_kernel, &self.engine_meta) {
            (Some(kernel), _) => {
                let fields = kernel.second_fields(engine, &change)?;
                let channels = kernel.channel_matrices(engine, &fields);
                (fields, channels)
            }
            (None, Some(meta)) => {
                let fields = meta.second_fields(engine, &change)?;
                let channels = meta.channel_matrices(engine, &fields);
                (fields, channels)
            }
            (None, None) => {
                return Err(invalid("the spinor response has no atom-centered kernel"));
            }
        };
        // The rVV10 correlation: half its second change (`d^2 / dt^2` over two) in the charge
        // channel, on the coarse rule it is summed on.
        if let Some((b, _)) = &self.engine_nonlocal {
            let coarse = crate::atom_centered::kohn_sham::nonlocal_engine(self.integrals)?;
            let curve = nonlocal_curve(
                &coarse,
                *b,
                &[self.ground_charge() * R::constant(0.5)],
                &change[0],
            );
            channels[0] += coarse.matrices_of_fields(&curve.second)[0].clone() * R::constant(0.5);
        }
        let l = &self.integrals.lowdin;
        let matrices: Vec<Matrix<R>> = channels
            .iter()
            .map(|f| (l.transpose() * f * l).map(|y| Complex::new(y, R::ZERO)))
            .collect();
        let mut fock = DMatrix::zeros(2 * self.m, 2 * self.m);
        noncollinear::assemble_into(&mut fock, &matrices, self.m);
        Ok((fock, fields))
    }

    /// The charge density matrix of the reference (AO frame).
    fn ground_charge(&self) -> DMatrix<R> {
        let co = self.orbitals.columns(0, self.o);
        self.atomic_channels(&(co * co.adjoint())).swap_remove(0)
    }

    /// One pass of the rVV10 fields `fields` against the total charge change `density` (AO
    /// frame; each spin carries half), accumulated into `out` (`3 * atoms`) with `factor`.
    fn nonlocal_pass(
        &self,
        coarse: &crate::atom_centered::Engine<R>,
        fields: &XcFieldSet<R>,
        density: &DMatrix<R>,
        weight_energy: Option<&[R]>,
        factor: R,
        out: &mut [R],
    ) -> Result<()> {
        let half = density * R::constant(0.5);
        let zeros = DMatrix::<R>::zeros(half.nrows(), half.ncols());
        let none = vec![R::ZERO; coarse.grid.len()];
        for s in 0..2 {
            let spins = if s == 0 {
                [half.clone(), zeros.clone()]
            } else {
                [zeros.clone(), half.clone()]
            };
            let eps = match (s, weight_energy) {
                (0, Some(e)) => e,
                _ => none.as_slice(),
            };
            let (pulay, grid) = engine_gradient::field_gradient(
                coarse,
                &self.integrals.basis,
                &spins,
                &fields.scalar[s],
                &fields.vector[s],
                &fields.kinetic[s],
                eps,
            )?;
            for k in 0..out.len() {
                out[k] += factor * (pulay[k] + grid[k]);
            }
        }
        Ok(())
    }

    /// The rVV10 terms of the excited-state gradient: along the relaxed difference density the
    /// first derivative (`E'[P]`, with the pair-distance force), along each transition direction a
    /// half of the first change against the direction and a quarter of the second against the
    /// ground density. Returns `(relaxed, transition)`; the ground state's own is in the
    /// reference's gradient.
    fn nonlocal_terms(
        &self,
        relaxed: &Matrix<R>,
        directions: &[Matrix<R>],
    ) -> Result<(Vec<R>, Vec<R>)> {
        let Some((b, _)) = &self.engine_nonlocal else {
            let size = 3 * self.atomic_engine()?.grid.centers.len();
            return Ok((vec![R::ZERO; size], vec![R::ZERO; size]));
        };
        let coarse = crate::atom_centered::kohn_sham::nonlocal_engine(self.integrals)?;
        let size = 3 * coarse.grid.centers.len();
        let (one, half, quarter) = (R::ONE, R::constant(0.5), R::constant(0.25));
        let charge = self.ground_charge();
        let ground = [&charge * half];
        let p = self.atomic_channels(relaxed).swap_remove(0);
        let curve = nonlocal_curve(&coarse, *b, &ground, &p);
        let mut first = vec![R::ZERO; size];
        self.nonlocal_pass(
            &coarse,
            &curve.ground,
            &p,
            Some(&curve.first.energy),
            one,
            &mut first,
        )?;
        self.nonlocal_pass(&coarse, &curve.first, &charge, None, one, &mut first)?;
        for k in 0..size {
            first[k] += curve.force_first[k];
        }
        let mut second = vec![R::ZERO; size];
        for t in directions {
            let x = self.atomic_channels(t).swap_remove(0);
            let curve = nonlocal_curve(&coarse, *b, &ground, &x);
            self.nonlocal_pass(&coarse, &curve.first, &x, None, half, &mut second)?;
            self.nonlocal_pass(
                &coarse,
                &curve.second,
                &charge,
                Some(&curve.second.energy),
                quarter,
                &mut second,
            )?;
            for k in 0..size {
                second[k] += quarter * curve.force_second[k];
            }
        }
        Ok((first, second))
    }

    /// The gradient of the rVV10 energy of the reference at fixed spinors (its seam check).
    fn nonlocal_ground(&self) -> Result<Vec<R>> {
        let Some((b, _)) = &self.engine_nonlocal else {
            return Ok(vec![R::ZERO; 3 * self.atomic_engine()?.grid.centers.len()]);
        };
        let coarse = crate::atom_centered::kohn_sham::nonlocal_engine(self.integrals)?;
        let (pulay, grid) = engine_gradient::nonlocal_gradient(
            &*coarse,
            &self.integrals.basis,
            *b,
            &[self.ground_charge() * R::constant(0.5)],
        )?;
        Ok((0..pulay.len()).map(|k| pulay[k] + grid[k]).collect())
    }

    /// The spinor force contraction at the fixed Hermitian density `x` (`2m x 2m`, orthonormal
    /// frame, unfloored), with the energy-weighted density `w` in the overlap term and the
    /// exchange-correlation fields `fields` (Hartree per Bohr, three per atom, without the nuclear
    /// repulsion: every use takes differences of it).
    fn atomic_fixed(
        &self,
        name: &str,
        x: &Matrix<R>,
        w: Option<&Matrix<R>>,
        fields: &XcFields<R>,
    ) -> Result<Vec<R>> {
        let (m, l) = (self.m, &self.integrals.lowdin);
        let half = R::constant(0.5);
        let symmetric = |a: &DMatrix<R>| (a + a.transpose()) * half;
        let pauli: Vec<DMatrix<R>> = self.atomic_channels(x);
        let imaginary: Vec<DMatrix<R>> = (1..4)
            .map(|c| {
                let part = noncollinear::component(x, m, c).map(|v| v.im);
                l * ((&part - part.transpose()) * half) * l.transpose()
            })
            .collect();
        let weighted = match w {
            Some(w) => {
                let charge = noncollinear::component(w, m, 0).map(|v| v.re);
                l * symmetric(&charge) * l.transpose()
            }
            None => DMatrix::zeros(l.nrows(), l.nrows()),
        };
        let densities = SpinorDensities {
            pauli,
            imaginary,
            weighted,
        };
        let (hf, pulay, grid) = spinor_terms(
            self.atomic_engine()?,
            &self.integrals.basis,
            name,
            &densities,
            Some(fields),
        )?;
        Ok((0..hf.len()).map(|k| hf[k] + pulay[k] + grid[k]).collect())
    }
}

/// The four real component blocks (real up, real down, imaginary up, imaginary down; atomic
/// basis) of a set of spinors, the layout the exchange gradient reads.
type Components<R> = [DMatrix<R>; 4];

fn join<R: MolecularReal>(a: &Components<R>, b: &Components<R>) -> Components<R> {
    std::array::from_fn(|c| {
        let mut out = DMatrix::zeros(a[c].nrows(), a[c].ncols() + b[c].ncols());
        out.columns_mut(0, a[c].ncols()).copy_from(&a[c]);
        out.columns_mut(a[c].ncols(), b[c].ncols()).copy_from(&b[c]);
        out
    })
}

/// The exact-exchange part of the gradient: `(range, fraction)` of the functional.
type Screening = (f64, f64);

impl<R: MolecularReal> Spinor<'_, R> {
    /// The atomic-basis component blocks of the columns of `x` (`2m x k`, orthonormal frame).
    fn components(&self, x: &Matrix<R>) -> Components<R> {
        let (m, l) = (self.m, &self.integrals.lowdin);
        let block = |s: usize, part: fn(Complex<R>) -> R| {
            l * DMatrix::<R>::from_fn(m, x.ncols(), |a, k| part(x[(s * m + a, k)]))
        };
        [
            block(0, |c| c.re),
            block(1, |c| c.re),
            block(0, |c| c.im),
            block(1, |c| c.im),
        ]
    }

    /// The positive and the negative part of a Hermitian change as spinor sets: the eigenvectors
    /// scaled by the square roots of the eigenvalues' magnitudes, `x = P P^+ - N N^+`.
    fn signed_sets(&self, x: &Matrix<R>) -> Result<(Components<R>, Components<R>)> {
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let (values, vectors) = mandacaru_math::linalg::eigen((x + x.adjoint()) * half)?;
        let largest = values.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
        let cutoff = raised_tolerance::<R>(1e-14, 16) * largest;
        let pick = |positive: bool| -> Components<R> {
            let chosen: Vec<usize> = (0..values.len())
                .filter(|&k| values[k].mag() > cutoff && (values[k] > R::ZERO) == positive)
                .collect();
            let scaled = Matrix::<R>::from_fn(2 * self.m, chosen.len(), |a, c| {
                vectors[(a, chosen[c])] * Complex::new(values[chosen[c]].mag().sqrt(), R::ZERO)
            });
            self.components(&scaled)
        };
        Ok((pick(true), pick(false)))
    }

    /// The nuclear derivative of the exact exchange energy of the density `sets sets^+` at fixed
    /// spinors (orbital-motion plus grid terms), `3 * atoms` values.
    fn exchange_of(&self, sets: &Components<R>, f: Screening) -> Result<Vec<R>> {
        self.exchange_pairs(sets, f, 0)
    }

    /// The exchange gradient of the pairs of `sets` (all of them, or with `split > 0` those with
    /// one spinor among the first `split` and one among the rest).
    fn exchange_pairs(&self, sets: &Components<R>, f: Screening, split: usize) -> Result<Vec<R>> {
        let engine = self.atomic_engine()?;
        let basis = &self.integrals.basis;
        let sum = |(pulay, grid): (Vec<R>, Vec<R>)| -> Vec<R> {
            pulay.iter().zip(&grid).map(|(&a, &b)| a + b).collect()
        };
        if !self.integrals.fitted() {
            return Ok(sum(spinor_exchange_gradient(
                engine, basis, sets, f.1, f.0, None, split,
            )?));
        }
        // The fitted exchange is a quadratic form of the density, so the cross term of the sets
        // joined as columns is the joint set's less the two alone.
        let fitted = |sets: &Components<R>| -> Result<Vec<R>> {
            if sets[0].ncols() == 0 {
                return Ok(vec![R::ZERO; 3 * engine.grid.centers.len()]);
            }
            let ctx = &self.integrals.context;
            Ok(sum(fitted_spinor_exchange_gradient(
                ctx, engine, basis, sets, f.1, f.0,
            )?))
        };
        let mut out = fitted(sets)?;
        if split > 0 {
            let columns = |from: usize, count: usize| -> Components<R> {
                std::array::from_fn(|c| sets[c].columns(from, count).into_owned())
            };
            let rest = sets[0].ncols() - split;
            for part in [columns(0, split), columns(split, rest)] {
                for (a, b) in out.iter_mut().zip(fitted(&part)?) {
                    *a -= b;
                }
            }
        }
        Ok(out)
    }

    /// The derivative of the cross term `2 Q(a, b) = E_x[a b] - E_x[a] - E_x[b]` of two sets
    /// (the pairs with one spinor of each).
    fn exchange_cross(&self, a: &Components<R>, b: &Components<R>, f: Screening) -> Result<Vec<R>> {
        if a[0].ncols() == 0 || b[0].ncols() == 0 {
            let atoms = self.atomic_engine()?.grid.centers.len();
            return Ok(vec![R::ZERO; 3 * atoms]);
        }
        self.exchange_pairs(&join(a, b), f, a[0].ncols())
    }

    /// The derivative of the exchange energy of a Hermitian change `x` (a quadratic form,
    /// `E_x[x] = E[P] + E[N] - 2 Q(P, N)` for `x = P P^+ - N N^+`).
    fn exchange_of_change(&self, x: &Matrix<R>, f: Screening) -> Result<Vec<R>> {
        let (p, n) = self.signed_sets(x)?;
        let (ep, en, cross) = (
            self.exchange_of(&p, f)?,
            self.exchange_of(&n, f)?,
            self.exchange_cross(&p, &n, f)?,
        );
        Ok((0..ep.len()).map(|k| ep[k] + en[k] - cross[k]).collect())
    }

    /// The exchange terms of the excited-state gradient: the occupied spinors' own (ground),
    /// `2 Q(D, P)` along the relaxed difference `P` (the first-derivative term) and `1/2 E_x[T]`
    /// along each transition direction (a quarter of the second derivative).
    fn exchange_terms(
        &self,
        f: Screening,
        relaxed: &Matrix<R>,
        transitions: &[Matrix<R>],
    ) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
        let occupied = self.components(&self.orbitals.columns(0, self.o).into_owned());
        let ground = self.exchange_of(&occupied, f)?;
        let (p, n) = self.signed_sets(relaxed)?;
        let (cp, cn) = (
            self.exchange_cross(&occupied, &p, f)?,
            self.exchange_cross(&occupied, &n, f)?,
        );
        let first: Vec<R> = (0..ground.len()).map(|k| cp[k] - cn[k]).collect();
        let mut second = vec![R::ZERO; ground.len()];
        for t in transitions {
            let e = self.exchange_of_change(t, f)?;
            for k in 0..second.len() {
                second[k] += R::constant(0.5) * e[k];
            }
        }
        Ok((ground, first, second))
    }
}

/// Why the engine's spinor excited-state gradient does not take `reference`, if it does not.
pub(in crate::excitations) fn check<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
) -> Result<()> {
    if integrals.corrections.is_some() {
        return Err(unsupported(
            "excited-state forces are not implemented for PAW-NAO yet",
        ));
    }
    let Some(name) = reference.functional.as_deref() else {
        return Err(unsupported(
            "excited-state forces of a Hartree-Fock spinor reference are not implemented on the all-electron NAO basis",
        ));
    };
    let definition = mandacaru_models::functional(name)?;
    if !matches!(
        definition.semilocal,
        mandacaru_models::Semilocal::Lda
            | mandacaru_models::Semilocal::Pbe
            | mandacaru_models::Semilocal::RegPbe
            | mandacaru_models::Semilocal::R2scan
            | mandacaru_models::Semilocal::Pbe0
            | mandacaru_models::Semilocal::Hse06
    ) {
        return Err(unsupported(
            "excited-state forces of a spinor reference on the all-electron NAO basis are implemented for xc='lda', xc='pbe', xc='r2scan', xc='pbe0' and xc='hse06' (with or without the rVV10 nonlocal correlation)",
        ));
    }
    Ok(())
}

/// The gradient of state `state` of `found` (the spinor excitations of `reference`), with the
/// identities a gate reads. Degeneracy is the caller's: a degenerate state's gradient is that of
/// the member given.
pub(in crate::excitations) fn state_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    found: &Excitations<R>,
    state: usize,
) -> Result<(SpinorGradient<R>, Diagnostics<R>)> {
    let spinors = found
        .spinor
        .as_ref()
        .ok_or_else(|| invalid("a spinor excited-state gradient needs the spinor excitations"))?;
    check(integrals, reference)?;
    let name = reference
        .functional
        .as_deref()
        .ok_or_else(|| invalid("a spinor excited-state gradient needs a functional"))?;
    if state >= spinors.plus.len() {
        return Err(invalid(format!(
            "state {state} is beyond the {} spinor states solved",
            spinors.plus.len()
        )));
    }
    integrals.context.run(|| {
        let op = Spinor::new(integrals, reference)?;
        let (m, o, v) = (op.m, op.o, op.v);
        let mut lowdin = Matrix::<R>::zeros(2 * m, 2 * m);
        noncollinear::assemble_into(
            &mut lowdin,
            &[integrals.lowdin.map(|x| Complex::new(x, R::ZERO))],
            m,
        );
        let gap = (lowdin * &op.orbitals - &spinors.atomic_orbitals)
            .iter()
            .fold(R::ZERO, |a, z| RealField::max(a, z.re.hyp(z.im)));
        if gap > raised_tolerance::<R>(1e-10, 64) {
            return Err(invalid(
                "the excitation and the gradient see different spinors",
            ));
        }
        // The transition directions' terms on the operator of the eigenvalue problem (a
        // meta-GGA's finer rule); the ground state, the relaxed density and the Z-vector stay on
        // the SCF's.
        let x_op = Spinor::transition(integrals, reference)?;
        let turned = op.turn_projection(
            &x_op,
            found.approximation,
            &spinors.plus[state],
            &spinors.minus[state],
        )?;
        let (p, q) = match &turned {
            Some(t) => (&t.p, &t.q),
            None => (&spinors.plus[state], &spinors.minus[state]),
        };
        let (co, cv) = (op.orbitals.columns(0, o), op.orbitals.columns(o, v));
        let d = co * co.adjoint();
        let energies = Matrix::from_diagonal(&nalgebra::DVector::from_iterator(
            2 * m,
            op.energies.iter().map(|&e| Complex::new(e, R::ZERO)),
        ));
        let fock = &op.orbitals * energies * op.orbitals.adjoint();
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let directions = [op.change(p), op.change(&(q * Complex::<R>::i()))];
        check_meta_spin_flip(name, &co.clone_owned(), m, &directions)?;
        let delta = (cv
            * (p.transpose() * p.conjugate() + q.transpose() * q.conjugate())
            * cv.adjoint()
            - co * (p.conjugate() * p.transpose() + q.conjugate() * q.transpose()) * co.adjoint())
            * half;
        // The reaction field of a solvated reference: the excitation kernel holds it frozen,
        // the spinors respond through it.
        let reaction = integrals.reaction_about(op.ground_charge());
        let field = |x: &Matrix<R>| -> Result<Matrix<R>> {
            let mut full = Matrix::<R>::zeros(2 * m, 2 * m);
            if let Some(reaction) = &reaction {
                let charge = op.atomic_channels(x).swap_remove(0);
                let v = reaction.response(&integrals.context, op.atomic_engine()?, &charge)?;
                let v = integrals.lowdin.tr_mul(&v) * &integrals.lowdin;
                noncollinear::assemble_into(&mut full, &[v.map(|x| Complex::new(x, R::ZERO))], m);
            }
            Ok(full)
        };
        let (mut f_delta, _) = op.first_order_fock(&delta)?;
        f_delta += field(&delta)?;
        let mut firsts = vec![];
        let mut seconds = vec![];
        let mut g_d = f_delta;
        let mut a0 = &delta * &fock;
        let mut omega = (&fock * &delta).trace().re;
        for t in &directions {
            let (f, _) = x_op.first_order_fock(t)?;
            omega += R::constant(0.25) * (&f * t).trace().re;
            a0 += t * &f * half;
            let (f2_half, second) = x_op.atomic_second(t)?;
            // `F2 = d^2 F / dt^2` is twice the half second change's Fock.
            g_d += f2_half * half;
            firsts.push(x_op.atomic_first(t)?);
            seconds.push(second);
        }
        a0 += &d * &g_d;
        // The turns are matrix elements of a spin operator alone: in the orthonormal frame they
        // carry no overlap, so their term enters the orbital gradient and not the energy-weighted
        // density.
        let turn_term = turned.as_ref().map(|t| {
            let mut sum = Matrix::<R>::zeros(2 * m, 2 * m);
            for (x, multiplier) in [p, q].into_iter().zip(&t.multipliers) {
                sum += op.change(&(x * Complex::<R>::i())) * multiplier;
            }
            sum
        });
        if let Some(t) = &turn_term {
            a0 -= t;
        }
        let r = (cv.adjoint() * (&a0 - a0.adjoint()) * co).transpose();
        let mut rhs = op.column(&r);
        let size = rhs.iter().map(|&x| x * x).sum::<R>().sqrt();
        let (mut mode_share, mut mode_action) = (R::ZERO, R::ZERO);
        for n in &op.rotations {
            let c: R = n.iter().zip(&rhs).map(|(&a, &b)| a * b).sum();
            mode_share = RealField::max(
                mode_share,
                c.mag()
                    / RealField::max(
                        size,
                        per_type(f64::MIN_POSITIVE, f64::from(f32::MIN_POSITIVE)),
                    ),
            );
            let action = op.bare(&DMatrix::from_column_slice(n.len(), 1, n), true, false)?;
            mode_action = RealField::max(mode_action, action.norm());
        }
        project(&op.rotations, &mut rhs);
        let tolerance = crate::excitations::gradient::z_tolerance::<R>();
        let (column, z_residual, z_iterations) = match &reaction {
            None => z_vector(&op, &rhs, tolerance, 500)?,
            Some(_) => {
                let extra = |x: &nalgebra::DVector<R>| -> Result<nalgebra::DVector<R>> {
                    let v = field(&op.change(&op.amplitudes(x.as_slice())))?;
                    let mut out = op.column(&(cv.adjoint() * v * co).transpose());
                    project(&op.rotations, &mut out);
                    Ok(nalgebra::DVector::from_vec(out))
                };
                let reacting = crate::excitations::gradient::Reacting {
                    hessian: &op,
                    extra: &extra,
                };
                // The field's derivative comes from continuum solves of their own residual.
                z_vector(&reacting, &rhs, tolerance.larger(R::constant(1e-7)), 500)?
            }
        };
        let z = op.change(&op.amplitudes(&column));
        let (mut f_z, _) = op.first_order_fock(&z)?;
        f_z += field(&z)?;
        let a = a0 + &d * f_z + &z * &fock;
        let asymmetry = (&a - a.adjoint()).norm() / a.norm();
        let mut w = (&a + a.adjoint()) * half;
        if let Some(t) = &turn_term {
            w += (t + t.adjoint()) * half;
        }
        let relaxed = &delta + &z;
        let real = |c: usize| noncollinear::component(&relaxed, m, c).map(|z| z.re).norm();
        let odd = (1..4).map(real).fold(R::ZERO, RealField::max) / real(0);
        // The explicit derivative along the curves of the density.
        let shifted = |x: &Matrix<R>, sign: f64| &d + x * Complex::new(R::constant(sign), R::ZERO);
        let ground_fields = op.atomic_ground()?;
        let along_relaxed = op.atomic_first(&relaxed)?;
        let one = R::ONE;
        let plus = op.atomic_fixed(
            name,
            &shifted(&relaxed, 1.),
            None,
            &combine(&[(one, &ground_fields), (one, &along_relaxed)]),
        )?;
        let minus = op.atomic_fixed(
            name,
            &shifted(&relaxed, -1.),
            None,
            &combine(&[(one, &ground_fields), (-one, &along_relaxed)]),
        )?;
        let middle = op.atomic_fixed(name, &d, None, &ground_fields)?;
        let size = middle.len();
        let x_ground = x_op.atomic_ground()?;
        let x_middle = x_op.atomic_fixed(name, &d, None, &x_ground)?;
        let mut transition = vec![R::ZERO; size];
        for (j, t) in directions.iter().enumerate() {
            let up = x_op.atomic_fixed(
                name,
                &shifted(t, 1.),
                None,
                &combine(&[(one, &x_ground), (one, &firsts[j]), (one, &seconds[j])]),
            )?;
            let down = x_op.atomic_fixed(
                name,
                &shifted(t, -1.),
                None,
                &combine(&[(one, &x_ground), (-one, &firsts[j]), (one, &seconds[j])]),
            )?;
            for k in 0..size {
                transition[k] +=
                    R::constant(0.25) * (up[k] + down[k] - R::constant(2.) * x_middle[k]);
            }
        }
        let weighted = op.atomic_fixed(name, &d, Some(&w), &ground_fields)?;
        let ground_w = &d * &fock * &d;
        let mut seam_total = op.atomic_fixed(name, &d, Some(&ground_w), &ground_fields)?;
        integrals.add_nuclear_repulsion_gradient(seam_total.as_mut_slice());
        // The exact exchange is quadratic in the density: its explicit terms are the ground
        // state's, `2 Q(D, P)` and `1/2 E_x[T]` per transition direction.
        let (mut relaxed_exchange, mut transition_exchange) =
            (vec![R::ZERO; size], vec![R::ZERO; size]);
        if let Some(screening) = mandacaru_models::functional(name)?
            .screened_exchange
            .filter(|s| s.1 != 0.)
        {
            let (ground_x, first_x, second_x) =
                op.exchange_terms(screening, &relaxed, &directions)?;
            for k in 0..size {
                seam_total[k] += ground_x[k];
            }
            relaxed_exchange = first_x;
            transition_exchange = second_x;
        }
        // The rVV10 nonlocal correlation of the charge density on its coarse rule.
        let (first_n, second_n) = op.nonlocal_terms(&relaxed, &directions)?;
        let ground_n = op.nonlocal_ground()?;
        for k in 0..size {
            seam_total[k] += ground_n[k];
            relaxed_exchange[k] += first_n[k];
            transition_exchange[k] += second_n[k];
        }
        // The ground state's gradient holds the solvent at the reference density; the relaxed
        // density adds the derivative of that along it.
        if let Some(reaction) = &reaction {
            let charge = op.atomic_channels(&relaxed).swap_remove(0);
            let along = reaction.explicit_along(integrals, op.atomic_engine()?, &charge)?;
            for k in 0..size {
                relaxed_exchange[k] += along[k];
            }
        }
        let mut gradient = integrals.gradient(reference)?;
        let ground = gradient.total.as_slice().to_vec();
        let seam = seam_total
            .iter()
            .zip(&ground)
            .map(|(&a, &b)| (a - b).mag())
            .fold(R::ZERO, RealField::max);
        let parts: Vec<(&'static str, Vec<R>)> = vec![
            ("ground", ground),
            (
                "relaxed",
                (0..size)
                    .map(|k| R::constant(0.5) * (plus[k] - minus[k]) + relaxed_exchange[k])
                    .collect(),
            ),
            (
                "transition",
                (0..size)
                    .map(|k| transition[k] + transition_exchange[k])
                    .collect(),
            ),
            (
                "overlap",
                (0..size).map(|k| weighted[k] - middle[k]).collect(),
            ),
        ];
        let total: Vec<R> = (0..size)
            .map(|k| parts.iter().map(|(_, x)| x[k]).sum())
            .collect();
        if total.iter().any(|x| !x.is_finite_value()) {
            return Err(invalid("nonfinite excited-state gradient"));
        }
        gradient.total.as_mut_slice().copy_from_slice(&total);
        gradient.terms.clear();
        let charge = |x: &Matrix<R>| noncollinear::component(x, m, 0).map(|z| z.re);
        Ok((
            SpinorGradient {
                gradient,
                parts,
                relaxed: charge(&relaxed),
                transition: [charge(&directions[0]), charge(&directions[1])],
                energy_weighted: charge(&w),
                z_residual,
                z_iterations,
            },
            Diagnostics {
                omega,
                asymmetry,
                odd,
                ground: seam,
                modes: op.rotations.len(),
                mode_action,
                mode_share,
            },
        ))
    })
}
