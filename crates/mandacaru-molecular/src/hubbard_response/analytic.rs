//! The analytic linear response of the Hubbard shell shifts: the coupled-perturbed response of a
//! closed-shell Kohn-Sham reference, in place of the difference of two shifted SCFs.
//!
//! A shell shift `alpha_J |q_J><q_J|` added to the Fock matrix rotates each occupied orbital
//! `i` towards the empty `a`: the amplitudes `x_J` (index `i * v + a`) solve
//! `(A + B) x_J = -V_J` with `V_J[ia] = <i|q_J><q_J|a>` and `A + B` the singlet Casida operator of
//! [`Response`] (the orbital-energy gaps plus the Hartree, exchange-correlation, exact-exchange,
//! PAW one-center and `+U` kernels: the exact second derivative of the reference's energy, so the
//! operator re-converges every potential the shifted SCF does). The occupation of shell `I` is
//! `2 * Tr(q_I q_I^T D)`, so
//!
//! ```text
//! chi_IJ  = dN_I/dalpha_J = 2 g V_I . x_J        g = 2 (the spin degeneracy of a closed shell)
//! chi0_IJ = -2 g sum_ia V_I[ia] V_J[ia] / (e_a - e_i)      (the potentials held at the ground state)
//! ```
//!
//! `chi` is formed from the residual-corrected quadratic form, `-2 g (b_I . x_J + x_I . r_J)`
//! with `b = -V` and `r = b - (A + B) x` the true residual of the solve: it differs from the
//! exact response by the square of the residual, so the conjugate-gradient tolerance (the
//! rounding of the scalar at float32) enters only at second order. Nothing here is a finite
//! difference: the rounding of the shell occupations is divided by no shift.
//!
//! The model's finite-difference kernel ([`mandacaru_models::hubbard_response::measure`]) sees the
//! response through [`Linearized`], a probe whose shell occupations are exactly linear in the
//! shift, `N(alpha) = N0 + chi alpha`: the symmetric difference of a linear function is the
//! response itself, and every limit and diagnostic of the kernel applies as it does to a
//! computed one.
//!
//! An all-electron atom-centered reference (LDA or GGA, closed shell or unrestricted) runs the same
//! solve on the operator of [`super::atomic`], whose Hartree and exchange-correlation kernels are
//! the exact derivatives of the matrices of the atom-centered SCF.
//!
//! An unrestricted reference runs the same solve on the two spins' transitions together
//! ([`Unrestricted`]), one right-hand side per shell and spin (a shift on one spin only), and the
//! spin degeneracy is 1.
//!
//! The analytic route covers an isolated reference, restricted closed-shell or unrestricted,
//! with integer occupations (the smearing's own width resolves nothing a gap does not already),
//! with or without `+U`; any other reference (a spinor, fractional occupations) is refused by
//! [`refusal`] and keeps the finite difference.
use super::atomic::Atomic;
use super::{extract_shell_occupations, response_layout};
use crate::excitations::{Response, Spin, Unrestricted};
use crate::hubbard::MolecularHubbard;
use crate::integrals::MolecularIntegrals;
use crate::invalid;
use crate::real::{ordered_sum, MolecularReal};
use crate::scf::MeanField;
use mandacaru_math::{gemm::running_sum, raised_tolerance, Result};
use mandacaru_models::hubbard_response::Probe;
use mandacaru_models::realtime::Kernel;
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;

/// The smallest `f (1 - f)` of an occupation `f` that is not integer.
const FRACTIONAL: f64 = 1e-12;

/// The relative residual of the conjugate-gradient solve, as entered (float64) and the multiple
/// of the rounding unit it is never under at float32.
const RESIDUAL: f64 = 1e-7;
const RESIDUAL_UNITS: u32 = 64;

/// The residual the solve may end above its tolerance, by the rounding of the operator's last
/// application, as a multiple of it.
const DRIFT: u32 = 16;

/// The most iterations of the solve: the dimension of the space of the transitions bounds the
/// exact arithmetic's, this bounds the rounded one's.
const ITERATIONS: usize = 400;

/// A probe whose shell occupations are linear in the shift: `N0 + chi alpha` with the frozen
/// `chi0` or the self-consistent `chi`.
pub(super) struct Linearized<R: MolecularReal> {
    shells: usize,
    channels: usize,
    occupations: Vec<R>,
    chi0: DMatrix<R>,
    chi: DMatrix<R>,
}

impl<R: MolecularReal> Linearized<R> {
    fn occupations_under(&self, chi: &DMatrix<R>, shifts: &[R]) -> Result<Vec<R>> {
        if shifts.len() != self.occupations.len() {
            return Err(invalid(
                "a shift is needed for every shell and spin channel",
            ));
        }
        // The kernel reads only the difference of the `+alpha` and `-alpha` occupations, in which
        // the constant `N0` cancels. A float32 sum `N0 + chi alpha` rounds `chi alpha` (1e-3 of
        // `N0`) to 6e-4 of itself before the difference is taken, so a float32 probe reports the
        // shift-dependent part alone; float64 keeps the occupations as it always did.
        let constant =
            <R as mandacaru_math::Real>::PRECISION == mandacaru_math::storage::Precision::Float64;
        Ok((0..shifts.len())
            .map(|k| {
                let moved = running_sum((0..shifts.len()).map(|l| chi[(k, l)] * shifts[l]));
                if constant {
                    self.occupations[k] + moved
                } else {
                    moved
                }
            })
            .collect())
    }
}

impl<R: MolecularReal> Probe<R> for Linearized<R> {
    fn shells(&self) -> usize {
        self.shells
    }
    fn channels(&self) -> usize {
        self.channels
    }
    fn frozen(&mut self, shifts: &[R]) -> Result<Vec<R>> {
        self.occupations_under(&self.chi0, shifts)
    }
    fn scf(&mut self, shifts: &[R]) -> Result<Vec<R>> {
        self.occupations_under(&self.chi, shifts)
    }
}

/// Why the analytic route does not cover this reference, or `None` when it does.
pub(super) fn refusal<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    ground_state: &MeanField<R>,
    functional: &str,
) -> Option<&'static str> {
    if ground_state.method == SpinRep::Spinor {
        return Some("a spinor reference has no analytic response yet");
    }
    let restricted = ground_state.method == SpinRep::Restricted;
    if restricted && ground_state.particles[0] != ground_state.particles[1] {
        return Some("an open-shell restricted reference has no analytic response");
    }
    if integrals.has_spin_orbit() {
        return Some("a spin-orbit reference has no analytic response");
    }
    if integrals.atomic.is_some() {
        // The atom-centered kernel covers the pure LDA and GGA functionals.
        let covered = mandacaru_models::functional(functional).is_ok_and(|definition| {
            definition.screened_exchange.is_none()
                && definition.nonlocal_b.is_none()
                && !definition.requires_tau
        });
        if !covered {
            return Some("an all-electron reference has an analytic response for LDA and GGA only");
        }
    }
    if integrals.grid.periodic || integrals.supercell.is_some() {
        return Some("a periodic supercell has no analytic response");
    }
    if ground_state.functional.as_deref() != Some(functional) {
        return Some("the analytic response needs a Kohn-Sham reference of the functional");
    }
    let m = integrals.m();
    let spins = if restricted { 1 } else { 2 };
    if ground_state.particles[..spins]
        .iter()
        .any(|&o| o == 0 || o >= m)
    {
        return Some("the analytic response needs an occupied and an empty orbital of each spin");
    }
    let fractional = ground_state.occupations.len() < spins
        || ground_state.occupations[..spins].iter().any(|occupations| {
            occupations
                .iter()
                .any(|&f| (f * (R::ONE - f)).report() > FRACTIONAL)
        });
    if fractional {
        return Some("fractional occupations have no analytic response");
    }
    if integrals
        .require_hubbard_scope(
            functional,
            mandacaru_models::hubbard_request::Use::Excitation,
        )
        .is_err()
    {
        return Some("the functional is outside the scope of the linear response");
    }
    None
}

/// The dot product of two columns, summed in order.
fn dot<R: MolecularReal>(a: &DMatrix<R>, ca: usize, b: &DMatrix<R>, cb: usize) -> R {
    ordered_sum(
        a.column(ca)
            .iter()
            .zip(b.column(cb).iter())
            .map(|(&x, &y)| x * y),
    )
}

/// Solves `operator x = rhs` column by column by preconditioned conjugate gradient (the
/// preconditioner is `1 / delta`), the columns applied together. Returns `x` and the true
/// residual `rhs - operator x`. A solve that does not reach its tolerance is an error.
fn solve<R: MolecularReal>(
    operator: &dyn Fn(&DMatrix<R>) -> Result<DMatrix<R>>,
    delta: &[R],
    rhs: &DMatrix<R>,
    tolerance: R,
) -> Result<(DMatrix<R>, DMatrix<R>)> {
    let (n, count) = rhs.shape();
    let norms: Vec<R> = (0..count).map(|c| dot(rhs, c, rhs, c).root()).collect();
    let mut x = DMatrix::<R>::zeros(n, count);
    let mut r = rhs.clone();
    let precondition =
        |r: &DMatrix<R>, c: usize| -> Vec<R> { (0..n).map(|k| r[(k, c)] / delta[k]).collect() };
    let mut p = DMatrix::<R>::zeros(n, count);
    let mut rz = vec![R::ZERO; count];
    for c in 0..count {
        let z = precondition(&r, c);
        for (k, v) in z.iter().enumerate() {
            p[(k, c)] = *v;
        }
        rz[c] = ordered_sum((0..n).map(|k| r[(k, c)] * z[k]));
    }
    let open = |r: &DMatrix<R>, c: usize| dot(r, c, r, c).root() > tolerance * norms[c];
    for _ in 0..ITERATIONS {
        let active: Vec<usize> = (0..count).filter(|&c| open(&r, c)).collect();
        if active.is_empty() {
            break;
        }
        let block = DMatrix::from_fn(n, active.len(), |k, j| p[(k, active[j])]);
        let applied = operator(&block)?;
        for (j, &c) in active.iter().enumerate() {
            let curvature = dot(&block, j, &applied, j);
            let step = rz[c] / curvature;
            for k in 0..n {
                x[(k, c)] += step * p[(k, c)];
                r[(k, c)] -= step * applied[(k, j)];
            }
            let z = precondition(&r, c);
            let next = ordered_sum((0..n).map(|k| r[(k, c)] * z[k]));
            let beta = next / rz[c];
            for k in 0..n {
                p[(k, c)] = z[k] + beta * p[(k, c)];
            }
            rz[c] = next;
        }
    }
    let applied = operator(&x)?;
    let residual = rhs - applied;
    for c in 0..count {
        let reached = dot(&residual, c, &residual, c).root();
        if !(reached <= R::constant(f64::from(DRIFT)) * tolerance * norms[c]) {
            return Err(invalid(format!(
                "the coupled-perturbed response of Hubbard shell {c} did not converge: relative \
                 residual {:.2e} after {ITERATIONS} iterations",
                (reached / norms[c]).report()
            )));
        }
    }
    Ok((x, residual))
}

/// The right-hand sides `-V` of every shell shift, one column per shell and spin channel (index
/// `shell * channels + channel`, the probe's): `V[ia] = <i|q><q|a>` over the channel's own
/// transitions, zero over the other channel's.
fn shift_columns<R: MolecularReal>(
    hub: &MolecularHubbard,
    spaces: &[(DMatrix<R>, usize, usize)],
) -> DMatrix<R> {
    let sizes: Vec<usize> = spaces.iter().map(|(_, o, v)| o * v).collect();
    let mut rhs = DMatrix::<R>::zeros(sizes.iter().sum(), hub.shells.len() * spaces.len());
    for (j, shell) in hub.shells.iter().enumerate() {
        let q = shell.q.map(R::constant);
        let mut offset = 0;
        for (s, (orbitals, o, v)) in spaces.iter().enumerate() {
            let (to, tv) = (
                orbitals.columns(0, *o).transpose() * &q,
                orbitals.columns(*o, *v).transpose() * &q,
            );
            for i in 0..*o {
                for a in 0..*v {
                    rhs[(offset + i * v + a, j * spaces.len() + s)] =
                        -ordered_sum((0..q.ncols()).map(|k| to[(i, k)] * tv[(a, k)]));
                }
            }
            offset += sizes[s];
        }
    }
    rhs
}

/// The linearized probe of a covered reference, from [`Response`] (closed shell) or
/// [`Unrestricted`]; call [`refusal`] first.
pub(super) fn linearize<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    ground_state: &MeanField<R>,
) -> Result<Linearized<R>> {
    let hub = integrals
        .hubbard()
        .ok_or_else(|| invalid("the analytic Hubbard response needs hubbard_u shells"))?;
    let m = integrals.m();
    let (_, channels, degeneracy, axes) = response_layout(hub, ground_state, m);
    let shells = hub.shells.len();
    let tolerance = raised_tolerance::<R>(RESIDUAL, RESIDUAL_UNITS);
    // The space of the transitions: the spin channels' orbitals (columns, occupied first) and
    // their counts, one block of `o * v` amplitudes (index `i * v + a`) per channel, in order.
    let (spaces, delta, x_and_rhs) = if integrals.atomic.is_some() {
        let functional = ground_state
            .functional
            .as_deref()
            .ok_or_else(|| invalid("the analytic response needs a Kohn-Sham reference"))?;
        let operator = Atomic::new(integrals, ground_state, functional)?;
        let spaces = operator.spaces();
        let delta = operator.delta().to_vec();
        let rhs = shift_columns(hub, &spaces);
        let solved = solve(&|block| operator.sum(block), &delta, &rhs, tolerance)?;
        (spaces, delta, (solved, rhs))
    } else if ground_state.method == SpinRep::Unrestricted {
        let operator = Unrestricted::new(integrals, ground_state, Kernel::Adiabatic)?;
        let spaces: Vec<(DMatrix<R>, usize, usize)> = (0..2)
            .map(|s| {
                let (o, v) = operator.channel(s);
                (operator.orbitals(s).clone(), o, v)
            })
            .collect();
        let delta = operator.delta().to_vec();
        let rhs = shift_columns(hub, &spaces);
        let solved = solve(&|block| operator.sum(block), &delta, &rhs, tolerance)?;
        (spaces, delta, (solved, rhs))
    } else {
        let operator = Response::new(integrals, ground_state, Spin::Singlet, Kernel::Adiabatic)?;
        let spaces = vec![(
            operator.orbitals().clone(),
            operator.occupied(),
            operator.virtual_orbitals(),
        )];
        let delta = operator.delta().to_vec();
        let rhs = shift_columns(hub, &spaces);
        let solved = solve(&|block| operator.sum(block), &delta, &rhs, tolerance)?;
        (spaces, delta, (solved, rhs))
    };
    let ((x, residual), rhs) = x_and_rhs;
    let size = delta.len();
    let g = R::constant(degeneracy);
    let two = R::constant(2.);
    let count = shells * spaces.len();
    let response = DMatrix::from_fn(count, count, |i, j| {
        -two * g * (dot(&rhs, i, &x, j) + dot(&x, i, &residual, j))
    });
    let frozen = DMatrix::from_fn(count, count, |i, j| {
        -two * g * ordered_sum((0..size).map(|k| rhs[(k, i)] * rhs[(k, j)] / delta[k]))
    });
    Ok(Linearized {
        shells,
        channels,
        occupations: extract_shell_occupations(
            hub,
            &ground_state.densities,
            m,
            false,
            channels,
            degeneracy,
            &axes,
        ),
        chi0: frozen,
        chi: response,
    })
}

/// What a request for the analytic route says when the reference is not covered.
pub(super) fn refused(reason: &str) -> mandacaru_math::Error {
    invalid(format!(
        "the analytic Hubbard response does not cover this reference: {reason}"
    ))
}
