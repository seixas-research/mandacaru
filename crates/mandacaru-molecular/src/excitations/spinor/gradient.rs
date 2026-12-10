//! The analytic gradient of one excited state of a spinor Kohn-Sham reference,
//! `E = E_0 + omega`, for a Kramers-unpolarized reference (a
//! closed shell, with or without spin-orbit coupling; adiabatic LDA or PBE, with or without +U)
//! or a magnetized one
//! without spin-orbit coupling (an odd electron count or initial moments; LDA, or PBE with a
//! minority spin), Tamm-Dancoff or Casida. A magnetized reference with spin-orbit coupling refuses
//! by name (a Kramers doublet's moment direction is nearly free, and the ones measured are saddles
//! of it), as does a fully polarized one with PBE (its `phi(zeta)` is not differentiable there).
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
use super::{density, invalid, project, Spinor, Spinors};
use crate::{
    excitations::gradient::frozen_contraction, excitations::gradient::z_vector,
    excitations::Excitations, variational_gradient::cphf::Hessian,
};
use crate::{forces::Gradient, spinor_dft, MeanField, MolecularIntegrals};
use mandacaru_math::{Result, C64};
use mandacaru_models::noncollinear;
use nalgebra::DMatrix;

type Matrix = DMatrix<C64>;

/// The spinor reference's `A + B` (the one [`Hessian`] of the molecule's responses).
impl Hessian for Spinor<'_> {
    fn dimension(&self) -> usize {
        self.delta.len()
    }
    fn apply(&self, z: &nalgebra::DVector<f64>) -> Result<nalgebra::DVector<f64>> {
        let block = DMatrix::from_column_slice(z.len(), 1, z.as_slice());
        Ok(self.paired(&block, true, false)?.column(0).into_owned())
    }
    fn energy_gaps(&self) -> nalgebra::DVector<f64> {
        nalgebra::DVector::from_column_slice(&self.delta)
    }
}

/// The gradient of one spinor state and the pieces the excited state reports.
pub(in crate::excitations) struct SpinorGradient {
    pub gradient: Gradient,
    pub parts: Vec<(&'static str, Vec<f64>)>,
    /// The charge (spin-traced, real) parts of `P`, `T_p`, `T_q` and the excitation's `A`
    /// (orthonormal frame).
    pub relaxed: DMatrix<f64>,
    pub transition: [DMatrix<f64>; 2],
    pub energy_weighted: DMatrix<f64>,
    pub z_residual: f64,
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
pub struct Diagnostics {
    pub omega: f64,
    pub asymmetry: f64,
    pub odd: f64,
    pub ground: f64,
    pub modes: usize,
    pub mode_action: f64,
    pub mode_share: f64,
}

/// `[Re tau, Im tau]` of the half transition density `tau = C_v p^T C_o^+` of state `j` over the
/// raw atomic basis (`2m x 2m`): what a scan follows ([`transition_overlap`]).
pub(in crate::excitations) fn followed_transition(
    spinors: &Spinors,
    o: usize,
    j: usize,
) -> Vec<DMatrix<f64>> {
    let a = &spinors.atomic_orbitals;
    let v = a.ncols() - o;
    let tau = a.columns(o, v) * spinors.plus[j].transpose() * a.columns(0, o).adjoint();
    vec![tau.map(|z| z.re), tau.map(|z| z.im)]
}

/// `|<tau_a, tau_b>| / (|tau_a| |tau_b|)` with `<x, y> = tr(x^+ S y S)` (`S` the overlap of each
/// spin block): invariant under the phase of either state.
pub(in crate::excitations) fn transition_overlap(
    s: &DMatrix<f64>,
    a: &[DMatrix<f64>],
    b: &[DMatrix<f64>],
) -> f64 {
    let m = s.nrows();
    let mut metric = Matrix::zeros(2 * m, 2 * m);
    noncollinear::assemble_into(&mut metric, &[s.map(|x| C64::new(x, 0.))], m);
    let complex = |x: &[DMatrix<f64>]| x[0].zip_map(&x[1], C64::new);
    let (a, b) = (complex(a), complex(b));
    let inner = |x: &Matrix, y: &Matrix| (x.adjoint() * &metric * y * &metric).trace();
    let norm = (inner(&a, &a).re * inner(&b, &b).re).sqrt();
    if norm > 0. {
        inner(&a, &b).norm() / norm
    } else {
        0.
    }
}

/// Whether the determinant of the occupied spinors `occupied` (`2m x o`, orthonormal frame) has
/// no minority spin anywhere: its total moment `|tr D_sigma|` equals its electron count `tr D_0`
/// (every occupied spinor along one direction, so `zeta = 1` at every point).
pub(crate) fn fully_polarized(occupied: &Matrix, m: usize) -> bool {
    let d = occupied * occupied.adjoint();
    let electrons = noncollinear::component(&d, m, 0).trace().re;
    let moment = (1..4)
        .map(|a| noncollinear::component(&d, m, a).trace().re.powi(2))
        .sum::<f64>()
        .sqrt();
    electrons > 0. && moment > electrons * (1. - 1e-8)
}

/// The real symmetric half charge `Re(x_0) / 2` of a Hermitian `2m x 2m` matrix: each spin's
/// share in the collinear contraction.
fn half_charge(x: &Matrix, m: usize) -> DMatrix<f64> {
    let c = noncollinear::component(x, m, 0).map(|z| z.re);
    (&c + c.transpose()) * 0.25
}

/// The exact-exchange nuclear gradient of a GHF excited state:
/// `-K(D_0, P) - (1/4) K(T_0, T_0) - (1/4) K(T_1, T_1)` (or `-1/2 K(D_0, D_0)` when `excited` is
/// `None`, for the ground-state seam check).
fn coupled_exchange_gradient(
    integrals: &MolecularIntegrals,
    m: usize,
    occupied: &nalgebra::DMatrixView<C64>,
    excited: Option<(&Matrix, &[Matrix])>,
    omega: f64,
    fraction: f64,
) -> Result<Vec<f64>> {
    let setup = integrals
        .paw_setup
        .as_ref()
        .ok_or_else(|| invalid("excited-state forces need a PAW setup"))?;
    let li = integrals.lowdin.map(|y| C64::new(y, 0.));
    let to_raw = |v: nalgebra::DVectorView<C64>| -> [Vec<C64>; 2] {
        [
            (&li * v.rows(0, m)).iter().copied().collect(),
            (&li * v.rows(m, m)).iter().copied().collect(),
        ]
    };
    let mut spinors: Vec<[Vec<C64>; 2]> = Vec::new();
    let mut tags: Vec<(usize, f64)> = Vec::new();
    for i in 0..occupied.ncols() {
        spinors.push(to_raw(occupied.column(i)));
        tags.push((0, 1.));
    }
    if let Some((relaxed, directions)) = excited {
        let mut pairs: Vec<(usize, &Matrix)> = vec![(1, relaxed)];
        for (idx, dir) in directions.iter().enumerate() {
            pairs.push((2 + idx, dir));
        }
        for (kind, mat) in pairs {
            let (values, vectors) =
                mandacaru_math::linalg::eigen((mat + mat.adjoint()) * C64::new(0.5, 0.))?;
            let largest = values.iter().fold(0f64, |a, v| a.max(v.abs()));
            for (j, &value) in values.iter().enumerate() {
                if value.abs() > 1e-14 * largest {
                    spinors.push(to_raw(vectors.column(j)));
                    tags.push((kind, value));
                }
            }
        }
    }
    let couplings = DMatrix::from_fn(spinors.len(), spinors.len(), |k, l| {
        let ((dk, wk), (dl, wl)) = (tags[k], tags[l]);
        if excited.is_none() {
            1.
        } else {
            match (dk, dl) {
                (0, 1) => wl,
                (1, 0) => wk,
                (2, 2) | (3, 3) => 0.5 * wk * wl,
                _ => 0.,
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
fn fixed(
    op: &Spinor,
    x: &Matrix,
    w: Option<&Matrix>,
    potentials: Option<&spinor_dft::ChannelPotentials>,
) -> Result<Vec<f64>> {
    let integrals = op.integrals;
    let ctx = &integrals.context;
    let (m, n) = (op.m, integrals.grid.index.points());
    let setup = integrals
        .paw_setup
        .as_ref()
        .ok_or_else(|| invalid("excited-state forces need a PAW setup"))?;
    let charge = half_charge(x, m);
    let mut valence = ctx.allocate::<f64>(2 * n)?;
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
        for (t, g) in out.iter_mut().zip(&magnetization) {
            *t += g;
        }
    }
    let hubbard = integrals
        .corrections
        .as_ref()
        .is_some_and(|c| c.hubbard.is_some());
    if op.spin_orbit || hubbard {
        let ao = l.nrows();
        let li = l.map(|y| C64::new(y, 0.));
        let mut lift = Matrix::zeros(2 * ao, 2 * m);
        lift.view_mut((0, 0), (ao, m)).copy_from(&li);
        lift.view_mut((ao, m), (ao, m)).copy_from(&li);
        let x_ao = &lift * x * lift.transpose();
        if op.spin_orbit {
            let so = setup.spin_orbit_gradient(ctx, integrals.geometry.positions(), &x_ao)?;
            for (t, g) in out.iter_mut().zip(so.iter().flatten()) {
                *t += g;
            }
        }
        // The +U projections at the fixed raw-AO density: quadratic in the shell occupations
        // (Dudarev and Liechtenstein), so the central differences along `P` and `T_j` are exact,
        // and `x` is the full Hermitian density, so the imaginary part the collinear route
        // takes separately (`hubbard_imaginary_force`) is in its four spin blocks.
        if let Some(u) = crate::paw::gradient::hubbard_spinor_force(setup, integrals, &x_ao)? {
            for (t, g) in out.iter_mut().zip(&u) {
                *t += g;
            }
        }
    }
    Ok(out)
}

/// The explicit nuclear gradient `tr(relaxed F_KS^{(x)}[D_0])` of the Hermitian orbital-response
/// matrix `relaxed` (`2m x 2m`, orthonormal frame) on a spinor Kohn-Sham reference.
fn ao_spin_blocks(integrals: &MolecularIntegrals, mat: &Matrix) -> [DMatrix<f64>; 2] {
    let m = integrals.m();
    let l = &integrals.lowdin;
    [0, m].map(|off| {
        let block = DMatrix::from_fn(m, m, |p, q| mat[(off + p, off + q)].re);
        let sym = (&block + block.transpose()) * 0.5;
        l * sym * l.transpose()
    })
}

pub(crate) fn ks_orbital_gradient(
    op: &Spinor,
    name: &str,
    d0: &Matrix,
    relaxed: &Matrix,
) -> Result<Vec<f64>> {
    let integrals = op.integrals;
    let ctx = &integrals.context;
    let (_, dv) = op.first_order_fock(relaxed)?;
    let spin_orbit = spinor_dft::spin_orbit_term(integrals)?;
    let shared = spinor_dft::Shared::new(integrals, name)?;
    let (_, _, potentials) =
        spinor_dft::spinor_parts(integrals, d0, name, spin_orbit.as_ref(), &shared)?;
    let combine = |sign: f64| -> Result<spinor_dft::ChannelPotentials> {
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
    let plus = fixed(op, &(d0 + relaxed), None, Some(&combine(1.)?))?;
    let minus = fixed(op, &(d0 - relaxed), None, Some(&combine(-1.)?))?;
    let mut total: Vec<f64> = plus
        .iter()
        .zip(&minus)
        .map(|(p, m)| 0.5 * (p - m))
        .collect();
    if let Some((omega, fraction)) = mandacaru_models::functional(name)?.screened_exchange {
        let m = integrals.m();
        let co = op.orbitals().columns(0, op.occupied());
        let x =
            coupled_exchange_gradient(integrals, m, &co, Some((relaxed, &[])), omega, fraction)?;
        for (dst, src) in total.iter_mut().zip(&x) {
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
            for (dst, src) in total.iter_mut().zip(&spheres) {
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
pub(in crate::excitations) fn state_gradient(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    found: &Excitations,
    state: usize,
) -> Result<(SpinorGradient, Diagnostics)> {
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
                 1.2e-1 Ha/Bohr); use xc='lda'"
                    .into(),
            ));
            }
        }
        let ctx = &integrals.context;
        let (m, o, v) = (op.m, op.o, op.v);
        let mut lowdin = Matrix::zeros(2 * m, 2 * m);
        noncollinear::assemble_into(&mut lowdin, &[integrals.lowdin.map(|x| C64::new(x, 0.))], m);
        let gap = (lowdin * &op.orbitals - &spinors.atomic_orbitals)
            .iter()
            .fold(0f64, |a, z| a.max(z.norm()));
        if gap > 1e-10 {
            return Err(invalid(
                "the excitation and the gradient see different spinors",
            ));
        }
        let (p, q) = (&spinors.plus[state], &spinors.minus[state]);
        let (co, cv) = (op.orbitals.columns(0, o), op.orbitals.columns(o, v));
        let d = co * co.adjoint();
        let energies = Matrix::from_diagonal(&nalgebra::DVector::from_iterator(
            2 * m,
            op.energies.iter().map(|&e| C64::new(e, 0.)),
        ));
        let fock = &op.orbitals * energies * op.orbitals.adjoint();
        let half = C64::new(0.5, 0.);
        let directions = [op.change(p), op.change(&(q * C64::i()))];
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
            omega += 0.25 * (&f * t).trace().re;
            a0 += t * &f * half;
            if functional.is_some() {
                let (f2_half, sec) = op.second_order_fock(t)?;
                // `F2 = d^2 F / dt^2`, twice the second change's matrices.
                g_d += f2_half * C64::new(0.5, 0.);
                first.push(dv);
                second.push(sec);
            }
        }
        a0 += &d * &g_d;
        let r = (cv.adjoint() * (&a0 - a0.adjoint()) * co).transpose();
        let mut rhs = op.column(&r);
        let size = rhs.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (mut mode_share, mut mode_action) = (0f64, 0f64);
        for n in &op.rotations {
            let c: f64 = n.iter().zip(&rhs).map(|(a, b)| a * b).sum();
            mode_share = mode_share.max(c.abs() / size.max(f64::MIN_POSITIVE));
            let action = op.bare(&DMatrix::from_column_slice(n.len(), 1, n), true, false)?;
            mode_action = mode_action.max(action.norm());
        }
        project(&op.rotations, &mut rhs);
        let (column, z_residual, z_iterations) = z_vector(&op, &rhs, 1e-11, 500)?;
        let z = op.change(&op.amplitudes(&column));
        let (f_z, dv_z) = op.first_order_fock(&z)?;
        let a = a0 + &d * f_z + &z * &fock;
        let asymmetry = (&a - a.adjoint()).norm() / a.norm();
        let w = (&a + a.adjoint()) * half;
        let relaxed = &delta + &z;
        // The magnetization `P` puts on the grid (the real parts of its spin channels; their
        // imaginary parts are time-even spin currents, which spin-orbit coupling makes).
        let real = |c: usize| noncollinear::component(&relaxed, m, c).map(|z| z.re).norm();
        let odd = (1..4).map(real).fold(0f64, f64::max) / real(0);
        // The reference's Pauli-channel XC potentials (None for Hartree-Fock).
        let shifted = |x: &Matrix, sign: f64| &d + x * C64::new(sign, 0.);
        let (plus, minus, middle, transition, weighted, seam_total, extra_part) =
            if let Some(name) = functional {
                let spin_orbit = spinor_dft::spin_orbit_term(integrals)?;
                let shared = spinor_dft::Shared::new(integrals, name)?;
                let (evaluation, _, potentials) =
                    spinor_dft::spinor_parts(integrals, &d, name, spin_orbit.as_ref(), &shared)?;
                let combine = |terms: &[(f64, &spinor_dft::ChannelPotentials)]|
                 -> Result<spinor_dft::ChannelPotentials> {
                    let mut v = ctx.copy_slice(potentials.v.as_slice())?;
                    for &(c, term) in terms {
                        for (dst, &src) in v.as_mut_slice().iter_mut().zip(term.v.as_slice()) {
                            *dst += c * src;
                        }
                    }
                    let meta = match &potentials.meta {
                        Some((k0, f0)) => {
                            let mut k = ctx.copy_slice(k0.as_slice())?;
                            let mut f = ctx.copy_slice(f0.as_slice())?;
                            for &(c, term) in terms {
                                if let Some((tk, tf)) = &term.meta {
                                    for (dst, &src) in k.as_mut_slice().iter_mut().zip(tk.as_slice()) {
                                        *dst += c * src;
                                    }
                                    for (dst, &src) in f.as_mut_slice().iter_mut().zip(tf.as_slice()) {
                                        *dst += c * src;
                                    }
                                }
                            }
                            Some((k, f))
                        }
                        None => None,
                    };
                    Ok(spinor_dft::ChannelPotentials { v, meta })
                };
                let plus = fixed(
                    &op,
                    &shifted(&relaxed, 1.),
                    None,
                    Some(&combine(&[(1., &dv_delta), (1., &dv_z)])?),
                )?;
                let minus = fixed(
                    &op,
                    &shifted(&relaxed, -1.),
                    None,
                    Some(&combine(&[(-1., &dv_delta), (-1., &dv_z)])?),
                )?;
                let middle = fixed(&op, &d, None, Some(&potentials))?;
                let size = middle.len();
                let mut transition = vec![0.; size];
                for (j, t) in directions.iter().enumerate() {
                    let up = fixed(
                        &op,
                        &shifted(t, 1.),
                        None,
                        Some(&combine(&[(1., &first[j]), (1., &second[j])])?),
                    )?;
                    let down = fixed(
                        &op,
                        &shifted(t, -1.),
                        None,
                        Some(&combine(&[(-1., &first[j]), (1., &second[j])])?),
                    )?;
                    for k in 0..size {
                        transition[k] += 0.25 * (up[k] + down[k] - 2. * middle[k]);
                    }
                    if let Some(current) = op.current_force(t)? {
                        for k in 0..size {
                            transition[k] += current[k];
                        }
                    }
                }
                let weighted = fixed(&op, &d, Some(&w), Some(&potentials))?;
                let ground_w = &d * (&evaluation.fock + evaluation.fock.adjoint()) * &d * half;
                let seam_total = fixed(&op, &d, Some(&ground_w), Some(&potentials))?;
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
                        for (dst, src) in x.iter_mut().zip(&spheres) {
                            *dst += src;
                        }
                    }
                    Some(("exchange", x))
                } else {
                    None
                };
                (plus, minus, middle, transition, weighted, seam_total, extra)
            } else {
                let plus = fixed(&op, &shifted(&relaxed, 1.), None, None)?;
                let minus = fixed(&op, &shifted(&relaxed, -1.), None, None)?;
                let middle = fixed(&op, &d, None, None)?;
                let size = middle.len();
                let mut transition = vec![0.; size];
                for t in &directions {
                    let up = fixed(&op, &shifted(t, 1.), None, None)?;
                    let down = fixed(&op, &shifted(t, -1.), None, None)?;
                    for k in 0..size {
                        transition[k] += 0.25 * (up[k] + down[k] - 2. * middle[k]);
                    }
                }
                let weighted = fixed(&op, &d, Some(&w), None)?;
                let ground_w = &d * &fock * &d;
                let mut seam_total = fixed(&op, &d, Some(&ground_w), None)?;
                let ground_x = coupled_exchange_gradient(integrals, m, &co, None, 0., 1.)?;
                for (t, g) in seam_total.iter_mut().zip(&ground_x) {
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
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        let mut parts: Vec<(&'static str, Vec<f64>)> = vec![
            ("ground", ground),
            (
                "relaxed",
                (0..size).map(|k| 0.5 * (plus[k] - minus[k])).collect(),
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
        let total: Vec<f64> = (0..size)
            .map(|k| parts.iter().map(|(_, x)| x[k]).sum())
            .collect();
        if total.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite excited-state gradient"));
        }
        gradient.total.as_mut_slice().copy_from_slice(&total);
        gradient.terms.clear();
        let charge = |x: &Matrix| noncollinear::component(x, m, 0).map(|z| z.re);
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
