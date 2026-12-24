//! The analytic gradient of one excited state of a spinor Kohn-Sham reference,
//! `E = E_0 + omega`, for a Kramers-unpolarized reference (a
//! closed shell, with or without spin-orbit coupling; adiabatic LDA or PBE, with or without +U)
//! or a magnetized one
//! without spin-orbit coupling (an odd electron count or initial moments; LDA, or PBE with a
//! minority spin), Tamm-Dancoff or Casida. A fully polarized reference (no minority spin) with a
//! gradient functional refuses by name (its `phi(zeta)` is not differentiable there); a
//! magnetized reference with spin-orbit coupling runs (SOC-10b, 2026-11-27).
//!
//! In the real embedding of [`Spinor`] a state `(X, Y)` has `p = X + Y` and `q = X - Y`
//! (`Re <p, q> = 1`), and
//!
//! ```text
//! omega = [<p, (A + B) p> + <q, (A - B) q>] / 2 = tr(F Delta) + [E''[T_p] + E''[T_q]] / 4,
//! ```
//!
//! with the Hermitian directions `T_p = dD(p)` and `T_q = dD(i q)` (each an ordinary change of
//! the density, its imaginary part included) and the unrelaxed difference density
//! `Delta = [C_v (p^T conj p + q^T conj q) C_v^+ - C_o (conj p p^T + conj q q^T) C_o^+] / 2`.
//! Every matrix is a `2m x 2m` one of the orthonormal frame. A unitary rotation `e^K` of the
//! spinors moves every matrix `X` built on them by `[K, X]`, so the Lagrangian
//! `L = E[D] + omega + tr(F dD(z))` is stationary in the spinors when `A - A^+ = 0` for
//!
//! ```text
//! A = D (F + F1[P] + sum_j F2[T_j, T_j] / 4) + P F + sum_j T_j F1[T_j] / 2,   P = Delta + dD(z),
//! ```
//!
//! (`F1` the first-order Fock of [`Spinor`], `F2` the second order one of the noncollinear
//! kernel's [`NoncollinearKernel::second_change`]). Its occupied-empty block is the Z-vector
//! equation `(A + B) z = r` (`r` the block of the part without `z`), solved by conjugate
//! gradients on the real embedding; its occupied and empty diagonal blocks vanish because the
//! amplitudes are a root. The Hermitian `A` is the energy-weighted density of the orthonormality
//! constraint. Without spin-orbit coupling the energy does not depend on the spin axis, so the
//! global spin rotations `i sigma_a` of a magnetized reference are zero modes of `A + B`; the
//! right-hand side has no share along them (the invariance of `omega`, up to the root's
//! convergence), and the Z-vector is solved on their complement (`Spinor`'s deflated `A + B`).
//!
//! The explicit part is the spinor force contraction at a fixed density (the charge through the
//! shared PAW contraction, the magnetization channels and the spin-orbit term) along `P` once and
//! along each `T_j` twice (with DFT+U, the +U projections too: quadratic in the shell occupations,
//! and the imaginary part of each direction is in its spin blocks, so the collinear route's
//! separate imaginary +U term has no spinor counterpart), taken exactly as the collinear gradient takes its directions
//! (`super::super::gradient`): `[G(D + P) - G(D - P)] / 2` with the potentials `v_0 +- dv[P]`,
//! and `G(D + T) + G(D - T) - 2 G(D)` with `v_0 +- dv[T] + d^2 v[T, T] / 2`.
//!
//! [`NoncollinearKernel::second_change`]: mandacaru_models::xc_kernel::NoncollinearKernel::second_change
//!
//! Atomic units: Hartree and Hartree per Bohr.
use super::{combine_channels, density, invalid, project, SphereChannels, Spinor, Spinors};
use crate::real::MolecularReal;
use crate::{
    excitations::gradient::frozen_contraction, excitations::gradient::z_vector,
    excitations::Excitations, variational_gradient::cphf::Hessian,
};
use crate::{forces::Gradient, spinor_dft, MeanField, MolecularIntegrals};
use mandacaru_math::{raised_tolerance, Result};
use mandacaru_models::noncollinear;
use nalgebra::{DMatrix, RealField};
use num_complex::Complex;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// The spinor reference's `A + B` (the one [`Hessian`] of the molecule's responses).
impl<R: MolecularReal> Hessian<R> for Spinor<'_, R> {
    fn dimension(&self) -> usize {
        self.delta.len()
    }
    fn apply(&self, z: &nalgebra::DVector<R>) -> Result<nalgebra::DVector<R>> {
        let block = DMatrix::from_column_slice(z.len(), 1, z.as_slice());
        Ok(self.paired(&block, true, false)?.column(0).into_owned())
    }
    fn energy_gaps(&self) -> nalgebra::DVector<R> {
        nalgebra::DVector::from_column_slice(&self.delta)
    }
}

/// The gradient of one spinor state and the pieces the excited state reports.
pub(in crate::excitations) struct SpinorGradient<R: MolecularReal = f64> {
    pub gradient: Gradient<R>,
    pub parts: Vec<(&'static str, Vec<R>)>,
    /// The charge (spin-traced, real) parts of `P`, `T_p`, `T_q` and the excitation's `A`
    /// (orthonormal frame).
    pub relaxed: DMatrix<R>,
    pub transition: [DMatrix<R>; 2],
    pub energy_weighted: DMatrix<R>,
    pub z_residual: R,
    pub z_iterations: usize,
}

/// The identities of the engine's own numbers a gate reads: `omega` rebuilt from the
/// Lagrangian's pieces, the relative anti-Hermitian part of `A` (all blocks), the largest
/// magnetization `P` puts on the grid relative to its charge (the real parts of the channel
/// matrices; zero for a state of a Kramers-unpolarized reference that is not a member of a
/// degenerate pair), and the largest miss of the fixed-density
/// contraction at the reference against the ground-state gradient (Hartree per Bohr); and, without
/// spin-orbit coupling, the count of spin-rotation zero modes projected out of the Z-vector, the
/// largest `|(A + B) n|` of those unit modes and the share `|N^T r| / |r|` of the right-hand side
/// along them (both zero up to the reference's and the root's convergence).
#[derive(Clone, Copy, Debug)]
pub struct Diagnostics<R = f64> {
    pub omega: R,
    pub asymmetry: R,
    pub odd: R,
    pub ground: R,
    pub modes: usize,
    pub mode_action: R,
    pub mode_share: R,
}

/// `[Re tau, Im tau]` of the half transition density `tau = C_v p^T C_o^+` of state `j` over the
/// raw atomic basis (`2m x 2m`): what a scan follows ([`transition_overlap`]).
pub(in crate::excitations) fn followed_transition<R: MolecularReal>(
    spinors: &Spinors<R>,
    o: usize,
    j: usize,
) -> Vec<DMatrix<R>> {
    let a = &spinors.atomic_orbitals;
    let v = a.ncols() - o;
    let tau = a.columns(o, v) * spinors.plus[j].transpose() * a.columns(0, o).adjoint();
    vec![tau.map(|z| z.re), tau.map(|z| z.im)]
}

/// `|<tau_a, tau_b>| / (|tau_a| |tau_b|)` with `<x, y> = tr(x^+ S y S)` (`S` the overlap of each
/// spin block): invariant under the phase of either state.
pub(in crate::excitations) fn transition_overlap<R: MolecularReal>(
    s: &DMatrix<R>,
    a: &[DMatrix<R>],
    b: &[DMatrix<R>],
) -> R {
    let m = s.nrows();
    let mut metric = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
    noncollinear::assemble_into(&mut metric, &[s.map(|x| Complex::new(x, R::ZERO))], m);
    let complex = |x: &[DMatrix<R>]| x[0].zip_map(&x[1], Complex::new);
    let (a, b) = (complex(a), complex(b));
    let inner = |x: &DMatrix<Complex<R>>, y: &DMatrix<Complex<R>>| {
        (x.adjoint() * &metric * y * &metric).trace()
    };
    let norm = (inner(&a, &a).re * inner(&b, &b).re).sqrt();
    if norm > R::ZERO {
        let z = inner(&a, &b);
        z.re.hyp(z.im) / norm
    } else {
        R::ZERO
    }
}

/// Whether the determinant of the occupied spinors `occupied` (`2m x o`, orthonormal frame) has
/// no minority spin anywhere: its total moment `|tr D_sigma|` equals its electron count `tr D_0`
/// (every occupied spinor along one direction, so `zeta = 1` at every point).
pub(crate) fn fully_polarized<R: MolecularReal>(occupied: &Matrix<R>, m: usize) -> bool {
    let d = occupied * occupied.adjoint();
    let electrons = noncollinear::component(&d, m, 0).trace().re;
    let moment = (1..4)
        .map(|a| noncollinear::component(&d, m, a).trace().re.powi(2))
        .sum::<R>()
        .sqrt();
    // The full polarization is resolved to `1e-8` at float64 and to the rounding of the
    // occupied spinors at float32.
    let margin = raised_tolerance::<R>(1e-8, 64);
    electrons > R::ZERO && moment > electrons * (R::ONE - margin)
}

/// The real symmetric half charge `Re(x_0) / 2` of a Hermitian `2m x 2m` matrix: each spin's
/// share in the collinear contraction.
fn half_charge<R: MolecularReal>(x: &Matrix<R>, m: usize) -> DMatrix<R> {
    let c = noncollinear::component(x, m, 0).map(|z| z.re);
    (&c + c.transpose()) * R::constant(0.25)
}

/// The exact-exchange nuclear gradient of a GHF excited state:
/// `-K(D_0, P) - (1/4) K(T_0, T_0) - (1/4) K(T_1, T_1)` (or `-1/2 K(D_0, D_0)` when `excited` is
/// `None`, for the ground-state seam check).
fn coupled_exchange_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    m: usize,
    occupied: &nalgebra::DMatrixView<Complex<R>>,
    excited: Option<(&Matrix<R>, &[Matrix<R>])>,
    omega: f64,
    fraction: f64,
) -> Result<Vec<R>> {
    let setup = integrals
        .paw_setup
        .as_ref()
        .ok_or_else(|| invalid("excited-state forces need a PAW setup"))?;
    let li = integrals.lowdin.map(|y| Complex::new(y, R::ZERO));
    let to_raw = |v: nalgebra::DVectorView<Complex<R>>| -> [Vec<Complex<R>>; 2] {
        [
            (&li * v.rows(0, m)).iter().copied().collect(),
            (&li * v.rows(m, m)).iter().copied().collect(),
        ]
    };
    let mut spinors: Vec<[Vec<Complex<R>>; 2]> = Vec::new();
    let mut tags: Vec<(usize, R)> = Vec::new();
    for i in 0..occupied.ncols() {
        spinors.push(to_raw(occupied.column(i)));
        tags.push((0, R::ONE));
    }
    // The eigenvalues below the matrix's rounding are noise.
    let floor = R::constant(1e-14).larger(R::EPS);
    if let Some((relaxed, directions)) = excited {
        let mut pairs: Vec<(usize, &Matrix<R>)> = vec![(1, relaxed)];
        for (idx, dir) in directions.iter().enumerate() {
            pairs.push((2 + idx, dir));
        }
        for (kind, mat) in pairs {
            let (values, vectors) = mandacaru_math::linalg::eigen(
                (mat + mat.adjoint()) * Complex::new(R::constant(0.5), R::ZERO),
            )?;
            let largest = values
                .iter()
                .fold(R::ZERO, |a, v| RealField::max(a, v.mag()));
            for (j, &value) in values.iter().enumerate() {
                if value.mag() > floor * largest {
                    spinors.push(to_raw(vectors.column(j)));
                    tags.push((kind, value));
                }
            }
        }
    }
    let couplings = DMatrix::from_fn(spinors.len(), spinors.len(), |k, l| {
        let ((dk, wk), (dl, wl)) = (tags[k], tags[l]);
        if excited.is_none() {
            R::ONE
        } else {
            match (dk, dl) {
                (0, 1) => wl,
                (1, 0) => wk,
                (2, 2) | (3, 3) => R::constant(0.5) * wk * wl,
                _ => R::ZERO,
            }
        }
    });
    integrals.spinor_coupled_exchange_gradient(setup, &spinors, &couplings, omega, fraction)
}

/// The spinor force contraction at the fixed Hermitian density `x` (`2m x 2m`, orthonormal
/// frame, unfloored), with the energy-weighted density `w` in the overlap term and the
/// Pauli-channel XC potentials `potentials` (`None` for Hartree-Fock): the charge through the
/// shared contraction (half to each spin, channel 0 in both), the magnetization channels (when
/// `potentials` is `Some`) and the spin-orbit term.
fn fixed<R: MolecularReal>(
    op: &Spinor<R>,
    x: &Matrix<R>,
    w: Option<&Matrix<R>>,
    potentials: Option<&spinor_dft::ChannelPotentials<R>>,
    sphere: Option<&SphereChannels<R>>,
) -> Result<Vec<R>> {
    let integrals = op.integrals;
    let ctx = &integrals.context;
    let (m, n) = (op.m, integrals.grid.index.points());
    let setup = integrals
        .paw_setup
        .as_ref()
        .ok_or_else(|| invalid("excited-state forces need a PAW setup"))?;
    let charge = half_charge(x, m);
    let mut valence = ctx.allocate::<R>(2 * n)?;
    density(
        op.samples.as_slice(),
        n,
        m,
        &charge,
        &mut valence.as_mut_slice()[..n],
    )?;
    let copy = valence.as_slice()[..n].to_vec();
    valence.as_mut_slice()[n..].copy_from_slice(&copy);
    let l = &integrals.lowdin;
    let weighted = w.map(|w| half_charge(w, m));
    let mut matrices = vec![(&charge, l, 0, false), (&charge, l, 1, false)];
    if let Some(w) = &weighted {
        matrices.push((w, l, 0, true));
        matrices.push((w, l, 1, true));
    }
    let packed = potentials.map(|potentials| {
        let v0 = &potentials.v.as_slice()[..n];
        match &potentials.meta {
            Some((kinetic, flux)) => {
                let k0 = &kinetic.as_slice()[..n];
                let f0 = &flux.as_slice()[..3 * n];
                [v0, v0, k0, k0, f0, f0].concat()
            }
            None => [v0, v0].concat(),
        }
    });
    let mut out = frozen_contraction(
        integrals,
        setup,
        valence,
        &matrices,
        packed.as_deref(),
        false,
    )?
    .total
    .as_slice()
    .to_vec();
    if let Some(potentials) = potentials {
        let magnetization = spinor_dft::magnetization_gradient(integrals, x, potentials)?;
        for (t, &g) in out.iter_mut().zip(&magnetization) {
            *t += g;
        }
    }
    let hubbard = integrals
        .corrections
        .as_ref()
        .is_some_and(|c| c.hubbard.is_some());
    let spheres = op.has_spheres();
    if op.spin_orbit || hubbard || spheres {
        let ao = l.nrows();
        let li = l.map(|y| Complex::new(y, R::ZERO));
        let mut lift = Matrix::<R>::zeros(2 * ao, 2 * m);
        lift.view_mut((0, 0), (ao, m)).copy_from(&li);
        lift.view_mut((ao, m), (ao, m)).copy_from(&li);
        let x_ao = &lift * x * lift.transpose();
        if op.spin_orbit {
            let so = setup.spin_orbit_gradient(ctx, integrals.geometry.positions(), &x_ao)?;
            for (t, &g) in out.iter_mut().zip(so.iter().flatten()) {
                *t += g;
            }
        }
        // The spheres' remainders at the fixed raw-AO density with their operators: those of `x`
        // itself, or the shifted density's the caller gives (`x` is then a direction of it).
        if spheres {
            let own;
            let operators = match sphere {
                Some(operators) => operators,
                None => {
                    own = op
                        .sphere_operators_at(x)?
                        .ok_or_else(|| invalid("missing sphere operators"))?;
                    &own
                }
            };
            let force = crate::paw::gradient::sphere_spinor_operator_force(
                setup, integrals, &x_ao, operators,
            )?;
            for (t, &g) in out.iter_mut().zip(&force) {
                *t += g;
            }
        }
        // The +U projections at the fixed raw-AO density: quadratic in the shell occupations
        // (Dudarev and Liechtenstein), so the central differences along `P` and `T_j` are exact,
        // and `x` is the full Hermitian density, so the imaginary part the collinear route
        // takes separately (`hubbard_imaginary_force`) is in its four spin blocks.
        if let Some(u) = crate::paw::gradient::hubbard_spinor_force(setup, integrals, &x_ao)? {
            for (t, &g) in out.iter_mut().zip(&u) {
                *t += g;
            }
        }
    }
    Ok(out)
}

/// The explicit nuclear gradient `tr(relaxed F_KS^{(x)}[D_0])` of the Hermitian orbital-response
/// matrix `relaxed` (`2m x 2m`, orthonormal frame) on a spinor Kohn-Sham reference.
fn ao_spin_blocks<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    mat: &Matrix<R>,
) -> [DMatrix<R>; 2] {
    let m = integrals.m();
    let l = &integrals.lowdin;
    [0, m].map(|off| {
        let block = DMatrix::from_fn(m, m, |p, q| mat[(off + p, off + q)].re);
        let sym = (&block + block.transpose()) * R::constant(0.5);
        l * sym * l.transpose()
    })
}

pub(crate) fn ks_orbital_gradient<R: MolecularReal>(
    op: &Spinor<R>,
    name: &str,
    d0: &Matrix<R>,
    relaxed: &Matrix<R>,
) -> Result<Vec<R>> {
    let integrals = op.integrals;
    let ctx = &integrals.context;
    let (_, dv) = op.first_order_fock(relaxed)?;
    let spin_orbit = spinor_dft::spin_orbit_term(integrals)?;
    let shared = spinor_dft::Shared::new(integrals, name)?;
    let (_, _, potentials) =
        spinor_dft::spinor_parts(integrals, d0, name, spin_orbit.as_ref(), &shared)?;
    let combine = |sign: R| -> Result<spinor_dft::ChannelPotentials<R>> {
        let mut v = ctx.copy_slice(potentials.v.as_slice())?;
        for (dst, &src) in v.as_mut_slice().iter_mut().zip(dv.v.as_slice()) {
            *dst += sign * src;
        }
        let meta = match &potentials.meta {
            Some((k0, f0)) => {
                let mut k = ctx.copy_slice(k0.as_slice())?;
                let mut f = ctx.copy_slice(f0.as_slice())?;
                if let Some((tk, tf)) = &dv.meta {
                    for (dst, &src) in k.as_mut_slice().iter_mut().zip(tk.as_slice()) {
                        *dst += sign * src;
                    }
                    for (dst, &src) in f.as_mut_slice().iter_mut().zip(tf.as_slice()) {
                        *dst += sign * src;
                    }
                }
                Some((k, f))
            }
            None => None,
        };
        Ok(spinor_dft::ChannelPotentials { v, meta })
    };
    let ops = match (op.sphere_value()?, op.sphere_direction(relaxed, false)?) {
        (Some(o0), Some((first, _))) => {
            Some([R::ONE, -R::ONE].map(|sign| combine_channels(&[(R::ONE, &o0), (sign, &first)])))
        }
        _ => None,
    };
    let plus = fixed(
        op,
        &(d0 + relaxed),
        None,
        Some(&combine(R::ONE)?),
        ops.as_ref().map(|o| &o[0]),
    )?;
    let minus = fixed(
        op,
        &(d0 - relaxed),
        None,
        Some(&combine(-R::ONE)?),
        ops.as_ref().map(|o| &o[1]),
    )?;
    let mut total: Vec<R> = plus
        .iter()
        .zip(&minus)
        .map(|(&p, &m)| R::constant(0.5) * (p - m))
        .collect();
    if let Some((omega, fraction)) = mandacaru_models::functional(name)?.screened_exchange {
        let m = integrals.m();
        let co = op.orbitals().columns(0, op.occupied());
        let x =
            coupled_exchange_gradient(integrals, m, &co, Some((relaxed, &[])), omega, fraction)?;
        for (dst, &src) in total.iter_mut().zip(&x) {
            *dst += src;
        }
        if let Some(setup) = integrals.paw_setup.as_ref() {
            let d0_ao = ao_spin_blocks(integrals, d0);
            let p_ao = ao_spin_blocks(integrals, relaxed);
            let zero = DMatrix::zeros(m, m);
            let spheres = setup.hybrid_sphere_derivative(
                integrals,
                omega,
                fraction,
                [&d0_ao[0], &d0_ao[1]],
                [&p_ao[0], &p_ao[1]],
                [&zero, &zero],
            )?;
            for (dst, &src) in total.iter_mut().zip(&spheres) {
                *dst += src;
            }
        }
    }
    Ok(total)
}

/// The gradient of state `state` of `found` (the spinor excitations of `reference`), with the
/// identities a gate reads. Degeneracy is not checked here (the caller's [`super::super::pick`]
/// averages a degenerate group over its members); a degenerate state's gradient is that of the
/// member given.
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
    let functional = reference.functional.as_deref();
    if state >= spinors.plus.len() {
        return Err(invalid(format!(
            "state {state} is beyond the {} spinor states solved",
            spinors.plus.len()
        )));
    }
    if let Some(name) = functional {
        integrals
            .require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::Excitation)?;
    } else {
        integrals.require_hartree_fock_core()?;
    }
    integrals.context.run(|| {
        let op = Spinor::new(integrals, reference)?;
        let unpolarized = op.unpolarized()?;
        if let Some(name) = functional {
            let semilocal = mandacaru_models::functional(name)?.semilocal;
            if semilocal.gradient()
                && !semilocal.smooth_polarization()
                && !unpolarized
                && fully_polarized(&op.orbitals.columns(0, op.o).into_owned(), op.m)
            {
            // The third derivative of the reduction layer is exact (its second change is the
            // derivative of its kernel). The bent H3 (two up, one down) follows reconverged
            // energies to 4e-10 Ha/Bohr and its first-order Fock the builder to 5e-7 of its scale;
            // H2 with three electrons, since the noncollinear GGA layer's regime fix, its Fock to
            // 5e-11 (3.6e-12 of 8.0e-2, 2026-11-29). A fully polarized
            // reference (no minority spin anywhere, `zeta = 1` everywhere) is refused: the
            // spin-flip gradient of H2+ misses reconverged energies by 4e-2 to 1.2e-1 Ha/Bohr,
            // because PBE's correlation scales with `phi(zeta)`, whose derivatives diverge at
            // `zeta = 1` (the edge of the functional's domain, not of the layer).
            return Err(mandacaru_math::Error::Unsupported(
                "excited-state forces of a fully polarized spinor reference (no minority spin) \
                 with a gradient functional are not implemented: PBE's phi(zeta) is not \
                 differentiable at full polarization (H2+ misses reconverged energies by 4e-2 to \
                 1.2e-1 Ha/Bohr); use xc='lda', or xc='reg-pbe', the functional with its spin scaling smoothed at |zeta| = 1"
                    .into(),
            ));
            }
        }
        let ctx = &integrals.context;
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
        let (p, q) = (&spinors.plus[state], &spinors.minus[state]);
        let (co, cv) = (op.orbitals.columns(0, o), op.orbitals.columns(o, v));
        let d = co * co.adjoint();
        let energies = Matrix::from_diagonal(&nalgebra::DVector::from_iterator(
            2 * m,
            op.energies.iter().map(|&e| Complex::new(e, R::ZERO)),
        ));
        let fock = &op.orbitals * energies * op.orbitals.adjoint();
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let directions = [op.change(p), op.change(&(q * Complex::<R>::i()))];
        let delta = (cv
            * (p.transpose() * p.conjugate() + q.transpose() * q.conjugate())
            * cv.adjoint()
            - co * (p.conjugate() * p.transpose() + q.conjugate() * q.transpose()) * co.adjoint())
            * half;
        let (f_delta, dv_delta) = op.first_order_fock(&delta)?;
        let mut first = vec![];
        let mut second = vec![];
        let mut g_d = f_delta;
        let mut a0 = &delta * &fock;
        let mut omega = (&fock * &delta).trace().re;
        for t in &directions {
            let (f, dv) = op.first_order_fock(t)?;
            omega += R::constant(0.25) * (&f * t).trace().re;
            a0 += t * &f * half;
            if functional.is_some() {
                let (f2_half, sec) = op.second_order_fock(t)?;
                // `F2 = d^2 F / dt^2`, twice the second change's matrices.
                g_d += f2_half * half;
                first.push(dv);
                second.push(sec);
            }
        }
        a0 += &d * &g_d;
        let r = (cv.adjoint() * (&a0 - a0.adjoint()) * co).transpose();
        let mut rhs = op.column(&r);
        let size = rhs.iter().map(|&x| x * x).sum::<R>().sqrt();
        let (mut mode_share, mut mode_action) = (R::ZERO, R::ZERO);
        for n in &op.rotations {
            let c: R = n.iter().zip(&rhs).map(|(&a, &b)| a * b).sum();
            mode_share = RealField::max(mode_share, c.mag() / RealField::max(
                    size,
                    super::per_type(f64::MIN_POSITIVE, f64::from(f32::MIN_POSITIVE)),
                ));
            let action = op.bare(&DMatrix::from_column_slice(n.len(), 1, n), true, false)?;
            mode_action = RealField::max(mode_action, action.norm());
        }
        project(&op.rotations, &mut rhs);
        let (column, z_residual, z_iterations) =
            z_vector(&op, &rhs, super::super::gradient::z_tolerance::<R>(), 500)?;
        let z = op.change(&op.amplitudes(&column));
        let (f_z, dv_z) = op.first_order_fock(&z)?;
        let a = a0 + &d * f_z + &z * &fock;
        let asymmetry = (&a - a.adjoint()).norm() / a.norm();
        let w = (&a + a.adjoint()) * half;
        let relaxed = &delta + &z;
        // The magnetization `P` puts on the grid (the real parts of its spin channels; their
        // imaginary parts are time-even spin currents, which spin-orbit coupling makes).
        let real = |c: usize| noncollinear::component(&relaxed, m, c).map(|z| z.re).norm();
        let odd = (1..4).map(real).fold(R::ZERO, RealField::max) / real(0);
        // The reference's Pauli-channel XC potentials (None for Hartree-Fock).
        let shifted = |x: &Matrix<R>, sign: f64| &d + x * Complex::new(R::constant(sign), R::ZERO);
        let (plus, minus, middle, transition, weighted, seam_total, extra_part) =
            if let Some(name) = functional {
                let spin_orbit = spinor_dft::spin_orbit_term(integrals)?;
                let shared = spinor_dft::Shared::new(integrals, name)?;
                let (evaluation, _, potentials) =
                    spinor_dft::spinor_parts(integrals, &d, name, spin_orbit.as_ref(), &shared)?;
                let combine = |terms: &[(f64, &spinor_dft::ChannelPotentials<R>)]|
                 -> Result<spinor_dft::ChannelPotentials<R>> {
                    let mut v = ctx.copy_slice(potentials.v.as_slice())?;
                    for &(c, term) in terms {
                        for (dst, &src) in v.as_mut_slice().iter_mut().zip(term.v.as_slice()) {
                            *dst += R::constant(c) * src;
                        }
                    }
                    let meta = match &potentials.meta {
                        Some((k0, f0)) => {
                            let mut k = ctx.copy_slice(k0.as_slice())?;
                            let mut f = ctx.copy_slice(f0.as_slice())?;
                            for &(c, term) in terms {
                                if let Some((tk, tf)) = &term.meta {
                                    for (dst, &src) in k.as_mut_slice().iter_mut().zip(tk.as_slice()) {
                                        *dst += R::constant(c) * src;
                                    }
                                    for (dst, &src) in f.as_mut_slice().iter_mut().zip(tf.as_slice()) {
                                        *dst += R::constant(c) * src;
                                    }
                                }
                            }
                            Some((k, f))
                        }
                        None => None,
                    };
                    Ok(spinor_dft::ChannelPotentials { v, meta })
                };
                let o0 = op.sphere_value()?;
                let along = op.sphere_direction(&relaxed, false)?;
                let shifted_ops = |first: Option<&SphereChannels<R>>,
                                   sign: R,
                                   second: Option<&SphereChannels<R>>| {
                    match (&o0, first) {
                        (Some(o0), Some(first)) => {
                            let mut terms = vec![(R::ONE, o0), (sign, first)];
                            terms.extend(second.map(|s| (R::ONE, s)));
                            Some(combine_channels(&terms))
                        }
                        _ => None,
                    }
                };
                let (o_plus, o_minus) = (
                    shifted_ops(along.as_ref().map(|a| &a.0), R::ONE, None),
                    shifted_ops(along.as_ref().map(|a| &a.0), -R::ONE, None),
                );
                let plus = fixed(
                    &op,
                    &shifted(&relaxed, 1.),
                    None,
                    Some(&combine(&[(1., &dv_delta), (1., &dv_z)])?),
                    o_plus.as_ref(),
                )?;
                let minus = fixed(
                    &op,
                    &shifted(&relaxed, -1.),
                    None,
                    Some(&combine(&[(-1., &dv_delta), (-1., &dv_z)])?),
                    o_minus.as_ref(),
                )?;
                let middle = fixed(&op, &d, None, Some(&potentials), o0.as_ref())?;
                let size = middle.len();
                let mut transition = vec![R::ZERO; size];
                for (j, t) in directions.iter().enumerate() {
                    let across = op.sphere_direction(t, true)?;
                    let (o_up, o_down) = (
                        shifted_ops(
                            across.as_ref().map(|a| &a.0),
                            R::ONE,
                            across.as_ref().map(|a| &a.1),
                        ),
                        shifted_ops(
                            across.as_ref().map(|a| &a.0),
                            -R::ONE,
                            across.as_ref().map(|a| &a.1),
                        ),
                    );
                    let up = fixed(
                        &op,
                        &shifted(t, 1.),
                        None,
                        Some(&combine(&[(1., &first[j]), (1., &second[j])])?),
                        o_up.as_ref(),
                    )?;
                    let down = fixed(
                        &op,
                        &shifted(t, -1.),
                        None,
                        Some(&combine(&[(-1., &first[j]), (1., &second[j])])?),
                        o_down.as_ref(),
                    )?;
                    for k in 0..size {
                        transition[k] += R::constant(0.25)
                            * (up[k] + down[k] - R::constant(2.) * middle[k]);
                    }
                    if let Some(current) = op.current_force(t)? {
                        for k in 0..size {
                            transition[k] += current[k];
                        }
                    }
                }
                let weighted = fixed(&op, &d, Some(&w), Some(&potentials), o0.as_ref())?;
                let ground_w = &d * (&evaluation.fock + evaluation.fock.adjoint()) * &d * half;
                let seam_total = fixed(&op, &d, Some(&ground_w), Some(&potentials), o0.as_ref())?;
                let extra = if let Some((omega, fraction)) =
                    mandacaru_models::functional(name)?.screened_exchange
                {
                    let mut x = coupled_exchange_gradient(
                        integrals,
                        m,
                        &co,
                        Some((&relaxed, &directions)),
                        omega,
                        fraction,
                    )?;
                    if let Some(setup) = integrals.paw_setup.as_ref() {
                        let d0_ao = ao_spin_blocks(integrals, &d);
                        let p_ao = ao_spin_blocks(integrals, &relaxed);
                        let t_ao = ao_spin_blocks(integrals, &directions[0]);
                        let spheres = setup.hybrid_sphere_derivative(
                            integrals,
                            omega,
                            fraction,
                            [&d0_ao[0], &d0_ao[1]],
                            [&p_ao[0], &p_ao[1]],
                            [&t_ao[0], &t_ao[1]],
                        )?;
                        for (dst, &src) in x.iter_mut().zip(&spheres) {
                            *dst += src;
                        }
                    }
                    Some(("exchange", x))
                } else {
                    None
                };
                (plus, minus, middle, transition, weighted, seam_total, extra)
            } else {
                let plus = fixed(&op, &shifted(&relaxed, 1.), None, None, None)?;
                let minus = fixed(&op, &shifted(&relaxed, -1.), None, None, None)?;
                let middle = fixed(&op, &d, None, None, None)?;
                let size = middle.len();
                let mut transition = vec![R::ZERO; size];
                for t in &directions {
                    let up = fixed(&op, &shifted(t, 1.), None, None, None)?;
                    let down = fixed(&op, &shifted(t, -1.), None, None, None)?;
                    for k in 0..size {
                        transition[k] += R::constant(0.25)
                            * (up[k] + down[k] - R::constant(2.) * middle[k]);
                    }
                }
                let weighted = fixed(&op, &d, Some(&w), None, None)?;
                let ground_w = &d * &fock * &d;
                let mut seam_total = fixed(&op, &d, Some(&ground_w), None, None)?;
                let ground_x = coupled_exchange_gradient(integrals, m, &co, None, 0., 1.)?;
                for (t, &g) in seam_total.iter_mut().zip(&ground_x) {
                    *t += g;
                }
                let exchange = coupled_exchange_gradient(
                    integrals,
                    m,
                    &co,
                    Some((&relaxed, &directions)),
                    0.,
                    1.,
                )?;
                (
                    plus,
                    minus,
                    middle,
                    transition,
                    weighted,
                    seam_total,
                    Some(("exchange", exchange)),
                )
            };
        let size = middle.len();
        let mut gradient = integrals.gradient(reference)?;
        let ground = gradient.total.as_slice().to_vec();
        let seam = seam_total
            .iter()
            .zip(&ground)
            .map(|(&a, &b)| (a - b).mag())
            .fold(R::ZERO, RealField::max);
        let mut parts: Vec<(&'static str, Vec<R>)> = vec![
            ("ground", ground),
            (
                "relaxed",
                (0..size)
                    .map(|k| R::constant(0.5) * (plus[k] - minus[k]))
                    .collect(),
            ),
            ("transition", transition),
            (
                "overlap",
                (0..size).map(|k| weighted[k] - middle[k]).collect(),
            ),
        ];
        if let Some(extra) = extra_part {
            parts.push(extra);
        }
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
