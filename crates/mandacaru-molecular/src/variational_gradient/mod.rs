//! The analytic nuclear gradient of a variational state on a PAW-LCAO reference.
//!
//! With the state's reduced density matrices held fixed, the energy is
//! `E(R) = sum gamma_pq h_pq + 1/2 sum Gamma_pqrs <pq|rs> + E_nn` in the model orbitals; the frozen
//! orbitals enter as an idempotent part of the density matrices over `T = frozen + active`, so
//! one formalism with the bare one-body operator holds. The two-body density is written as
//! Coulomb forms ([`forms`]): `Gamma_{(pr),(qs)} = Gamma_pqrs`, symmetrized over `p <-> r`,
//! `q <-> s` and the two pairs (the symmetries of `(pr|qs)` with real orbitals), is
//! `sum_k lambda_k vec(x_k) vec(x_k)^T` and `1/2 sum Gamma <pq|rs> = 1/2 sum_k lambda_k (rho_k |
//! rho_k)` with `rho_k = sum x_k,pr phi_p phi_r`. [`MolecularIntegrals::fixed_density_gradient`]
//! differentiates that at fixed raw-AO coefficients.
//!
//! The relaxation never forms an `m^4` object: the integrals are contracted through the Coulomb
//! factors of the energy calculation ([`kernels`]), the density is a list of structured forms, and
//! the orbital response is solved through blocks of the factors or matrix-free ([`cphf`]).
//!
//! * [`closed_shell`]: the closed-shell reference, MP2 natural-orbital active spaces included.
//! * `open_shell`: the unrestricted reference.
pub mod closed_shell;
pub mod cphf;
mod extended;
pub mod forms;
pub mod kernels;
mod open_shell;
mod spinor;
pub(crate) use spinor::{
    embed_active_state, orbital_response, pair_density_forms, pair_frame_source, Response, Tensors,
};

pub use forms::{two_body_forms, Form};
pub use spinor::{relaxed_spinor_densities, relaxed_spinor_densities_with_bloch_truncation};

use super::{frame::degeneracy_tolerance, invalid, real::MolecularReal};
use mandacaru_math::Result;
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;

/// A one-body density `one` (`P`), an energy-weighted density `weighted` (`W`, the weight of
/// `-tr[W dS]`) and a two-body density as Coulomb forms (`lambda_k`, `U_k`, `V_k`) over the
/// orbitals `frame` (`m x r`), every matrix in the raw (non-orthogonal) atomic-orbital basis.
pub struct FixedDensities<R: MolecularReal = f64> {
    pub one: DMatrix<R>,
    pub weighted: DMatrix<R>,
    pub frame: DMatrix<R>,
    pub two: Vec<Form<R>>,
    /// The explicit derivative (three per atom) of the deterministic frame of exactly degenerate
    /// clusters a model cuts: the motion of its lab-frame operators (`frame::frame_response`).
    pub cluster_frame: Option<super::frame::ClusterFrame<R>>,
}

/// The spin-summed density matrices over `T = frozen + active` (the `frozen` doubly occupied
/// orbitals first): `gamma_ii = 2`, `Gamma_ijkl = 4 d_ik d_jl - 2 d_il d_jk` on the frozen block,
/// the Coulomb (`2 gamma`) and exchange (`-gamma`) blocks between a frozen orbital and the active
/// density, and the active `gamma`, `Gamma` (`na x na`, `na^4`, row-major) unchanged.
pub fn extended_rdms<R: MolecularReal>(
    frozen: usize,
    active_one: &[R],
    active_two: &[R],
) -> Result<(Vec<R>, Vec<R>)> {
    let na = (active_one.len() as f64).sqrt().round() as usize;
    if na * na != active_one.len() || active_two.len() != na.pow(4) {
        return Err(invalid("active density matrices must be na x na and na^4"));
    }
    let t = frozen + na;
    let mut one = vec![R::ZERO; t * t];
    let mut two = vec![R::ZERO; t.pow(4)];
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * t + q) * t + r) * t + s;
    for i in 0..frozen {
        one[i * t + i] = R::constant(2.);
        for j in 0..frozen {
            two[at(i, j, i, j)] += R::constant(4.);
            two[at(i, j, j, i)] -= R::constant(2.);
        }
    }
    for q in 0..na {
        for s in 0..na {
            let g = active_one[q * na + s];
            one[(frozen + q) * t + frozen + s] = g;
            for i in 0..frozen {
                let (q, s) = (frozen + q, frozen + s);
                two[at(i, q, i, s)] += R::constant(2.) * g;
                two[at(q, i, s, i)] += R::constant(2.) * g;
                two[at(i, q, s, i)] -= g;
                two[at(q, i, i, s)] -= g;
            }
            for r in 0..na {
                for u in 0..na {
                    two[at(frozen + q, frozen + s, frozen + r, frozen + u)] =
                        active_two[((q * na + s) * na + r) * na + u];
                }
            }
        }
    }
    Ok((one, two))
}

/// The part of the off-diagonal of `rotated = R^T D R` (a block of a density in the
/// natural-orbital frame `R`, the natural occupations `labels` of its orbitals) that the
/// eigenvector adjoint cannot absorb.
///
/// Between two orbitals whose occupations differ by at least [`super::frame::DEGENERACY_TOLERANCE`] the frame
/// must diagonalize the density: every such element counts. Inside a cluster (occupations within
/// the tolerance) the eigenvectors are not unique, the selector puts them in the deterministic
/// gauge of `frame::fix_cluster_gauge`, which is not an eigenbasis: its off-diagonal is that
/// gauge (half the gap of a pair, at most the cluster's width), not an error, and only the part
/// above the tolerance counts.
pub(super) fn eigenframe_residual<R: MolecularReal>(rotated: &DMatrix<R>, labels: &[R]) -> R {
    let tolerance = degeneracy_tolerance::<R>();
    let mut worst = R::ZERO;
    for i in 0..rotated.nrows() {
        for j in 0..rotated.ncols() {
            if i == j {
                continue;
            }
            let element = rotated[(i, j)].mag();
            let allowed = if (labels[i] - labels[j]).mag() < tolerance {
                tolerance
            } else {
                R::ZERO
            };
            worst = worst.larger(element - allowed);
        }
    }
    worst
}

/// The occupation gap below which an active space may not cut between two natural orbitals of
/// an MP2 selection (above [`super::frame::DEGENERACY_TOLERANCE`], where the cut is the deterministic frame's).
///
/// Measured on diffuse H2 (`tests/paw_forces_diffuse.rs`, `mp2_cut_scan` with
/// `MP2_CUT_SCAN_RECONVERGED` set, the energy re-solved at displaced geometries): across a cut of 1.7e-6 or 9.5e-8 the Richardson
/// difference of that energy misses the force by 14 to 30 eV/A along the bond, doubling as the
/// step halves (an energy that jumps), and 6e-5 to 2e-3 eV/A across it; across 1.4e-5, 2.5e-3 and
/// 6.7e-3 it agrees to 2.8e-7 eV/A. The threshold sits between 1.7e-6 and 1.4e-5. The rule reads
/// the gap, not its rate of change under a displacement, which is what decides whether a pair
/// crosses: a cut across 2.5e-8 (a pair that does not move apart) also agrees to 2.8e-7 eV/A and
/// is refused all the same.
pub const CUT_GAP: f64 = 1e-5;

/// Refuse a local selection whose PNO truncation cuts between a kept and a dropped PNO
/// eigenvalue that are nearly degenerate (relative gap below `1e-8`).
pub(super) fn require_resolved_pno<R: MolecularReal>(pno_gap: R) -> Result<()> {
    const PNO_CROSSING_GAP: f64 = 1e-8;
    if pno_gap < R::constant(PNO_CROSSING_GAP) {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "the analytic variational force is refused: a kept PNO eigenvalue and a dropped one \
             coincide to a relative gap of {pno_gap:.2e} (below {PNO_CROSSING_GAP:.0e}), so the \
             truncated PNO subspace is not a smooth function of the geometry"
        )));
    }
    Ok(())
}

/// Refuse a selection whose cut falls inside a near-degenerate block: two natural orbitals of one
/// occupation `domains` entry, one active and one deleted (frozen orbitals are not natural
/// orbitals of the selector), whose occupations differ by at least
/// [`super::frame::DEGENERACY_TOLERANCE`] and by
/// less than [`CUT_GAP`]. The orbitals of a nearer pair are put in a deterministic frame
/// (`frame::fix_cluster_gauge`) whose response is the parallel-transport gauge; across a wider gap
/// the eigenvector response is regular. In between, the selected space is whichever of the pair a
/// displacement leaves active, and the energy can jump within a finite-difference step.
pub(super) fn require_resolved_cut<R: MolecularReal>(
    occupations: &[R],
    domains: &[std::ops::Range<usize>],
    frozen: &[usize],
    active: &[usize],
) -> Result<()> {
    let (lower, upper) = (degeneracy_tolerance::<R>(), R::constant(CUT_GAP));
    let mut nearest: Option<(R, usize, usize)> = None;
    for domain in domains {
        for i in domain.clone() {
            for j in (i + 1)..domain.end {
                if frozen.contains(&i)
                    || frozen.contains(&j)
                    || active.contains(&i) == active.contains(&j)
                {
                    continue;
                }
                let gap = (occupations[i] - occupations[j]).mag();
                if (lower..upper).contains(&gap) && nearest.is_none_or(|(best, _, _)| gap < best) {
                    nearest = Some((gap, i, j));
                }
            }
        }
    }
    let Some((gap, i, j)) = nearest else {
        return Ok(());
    };
    let (kept, dropped) = if active.contains(&i) { (i, j) } else { (j, i) };
    Err(mandacaru_math::Error::Unsupported(format!(
        "the analytic variational force is refused: the active space keeps natural orbital {kept} (MP2 \
         occupation {:.9e}) and drops {dropped} ({:.9e}), a gap of {gap:.2e} between the exactly \
         degenerate pairs (below {lower:.0e}) and the resolved ones (above \
         {CUT_GAP:.0e}); a displacement far below a finite-difference or optimizer step can change \
         which of the two stays active, so the energy may jump and the force at the point does not \
         carry over to the next one; choose an active space that keeps both orbitals or neither",
        occupations[kept], occupations[dropped]
    )))
}

/// A tolerance entered in float64, met at the resolution of the scalar where its rounding
/// allows (the entered value at float64).
pub(super) fn floor<R: MolecularReal>(tolerance: f64) -> R {
    R::constant(tolerance).larger(R::constant(10.) * R::SCF_RESIDUAL_FLOOR)
}

pub(super) fn sym<R: MolecularReal>(x: &DMatrix<R>) -> DMatrix<R> {
    (x + x.transpose()) * R::constant(0.5)
}

pub(super) struct BoysResponse<R: MolecularReal = f64> {
    pub g_mo: DMatrix<R>,
    pub ao_gradient: Vec<R>,
}

/// Adjoint of Boys localization (`dU_boys / dR` via the `P x P` Boys Hessian, `P = n(n-1)/2`):
/// given `g_kappa[(i, j)] = dL / d(kappa_{ij})` for `i < j`, returns the MO orbital-response
/// contribution `g_mo` (an orbital gradient like any other: the orbitals' orthonormality under
/// the overlap derivative acts on it too) and the explicit AO dipole-matrix derivative
/// `ao_gradient`.
pub(super) fn boys_response<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    c_frame: &DMatrix<R>,
    centers: &[DMatrix<R>],
    rotation: &DMatrix<R>,
    position: &[DMatrix<R>; 3],
    correlated: &[usize],
    g_kappa: &DMatrix<R>,
) -> Result<BoysResponse<R>> {
    let (two, four) = (R::constant(2.), R::constant(4.));
    let m = position[0].nrows();
    let atoms = integrals.geometry.numbers().len();
    let n = correlated.len();
    if n <= 1 {
        return Ok(BoysResponse {
            g_mo: DMatrix::zeros(m, m),
            ao_gradient: vec![R::ZERO; 3 * atoms],
        });
    }
    let np = n * (n - 1) / 2;
    let mut pairs = Vec::with_capacity(np);
    let mut rhs = nalgebra::DVector::<R>::zeros(np);
    for i in 0..n {
        for j in (i + 1)..n {
            rhs[pairs.len()] = g_kappa[(i, j)];
            pairs.push((i, j));
        }
    }
    if rhs.amax() == R::ZERO {
        return Ok(BoysResponse {
            g_mo: DMatrix::zeros(m, m),
            ao_gradient: vec![R::ZERO; 3 * atoms],
        });
    }
    let mut hess = DMatrix::<R>::zeros(np, np);
    for (col, &(k, l)) in pairs.iter().enumerate() {
        let mut ek = DMatrix::<R>::zeros(n, n);
        ek[(k, l)] = R::ONE;
        ek[(l, k)] = -R::ONE;
        let dl: Vec<DMatrix<R>> = centers.iter().map(|la| la * &ek - &ek * la).collect();
        for (row, &(i, j)) in pairs.iter().enumerate() {
            let mut val = R::ZERO;
            for (la, dla) in centers.iter().zip(&dl) {
                val -= four
                    * (dla[(i, j)] * (la[(j, j)] - la[(i, i)])
                        + la[(i, j)] * (dla[(j, j)] - dla[(i, i)]));
            }
            hess[(row, col)] = val;
        }
    }
    let z = hess
        .lu()
        .solve(&rhs)
        .ok_or_else(|| invalid("Boys localization Hessian is singular"))?;
    let mut g_mo = DMatrix::<R>::zeros(m, m);
    let mut b_raw: [DMatrix<R>; 3] = std::array::from_fn(|_| DMatrix::zeros(m, m));
    let a_corr = &integrals.lowdin * DMatrix::from_fn(m, n, |p, i| c_frame[(p, correlated[i])]);
    for axis in 0..3 {
        let la = &centers[axis];
        let mut m_a = DMatrix::<R>::zeros(n, n);
        for (p, &(i, j)) in pairs.iter().enumerate() {
            let zp = z[p];
            let off = two * zp * (la[(j, j)] - la[(i, i)]);
            m_a[(i, j)] += off;
            m_a[(j, i)] += off;
            let diag = four * zp * la[(i, j)];
            m_a[(j, j)] += diag;
            m_a[(i, i)] -= diag;
        }
        let b_a = rotation * m_a * rotation.transpose();
        b_raw[axis] = &a_corr * &b_a * a_corr.transpose();
        for (ii, &ci) in correlated.iter().enumerate() {
            for (jj, &cj) in correlated.iter().enumerate() {
                let b = b_a[(ii, jj)];
                if b != R::ZERO {
                    for p in 0..m {
                        g_mo[(p, ci)] += two * position[axis][(p, cj)] * b;
                    }
                }
            }
        }
    }
    // Explicit AO basis derivative: -2 sum_{mu in A, nu} sum_a B_{a,raw}[mu,nu] sum_g r_a (grad_dir chi_mu) chi_nu dv.
    // The basis functions and the grid points are float64 geometry tables, rounded once to `R`.
    let mut ao_gradient = vec![R::ZERO; 3 * atoms];
    let g_pts = integrals.quadrature_points();
    let dv = integrals.quadrature_measure();
    // The engine's own orbitals and gradients for an all-electron basis, the basis functions
    // evaluated at the grid points otherwise.
    let engine = integrals.atomic.as_deref();
    for start in (0..g_pts).step_by(4096) {
        let size = (g_pts - start).min(4096);
        let (chi, dphi_chunk) = match engine {
            Some(e) => {
                let pts: Vec<usize> = (start..start + size).collect();
                let (phi, dphi) = e.eval_dense_chunk(&pts, true);
                (phi.transpose(), dphi)
            }
            None => {
                let mut chi = DMatrix::<R>::zeros(size, m);
                for k in 0..size {
                    let pt = integrals.quadrature_point(start + k);
                    for mu in 0..m {
                        chi[(k, mu)] = R::constant(integrals.basis.orbitals[mu].evaluate(pt));
                    }
                }
                (chi, None)
            }
        };
        let r_chi_b: [DMatrix<R>; 3] = std::array::from_fn(|axis| {
            let mut weighted = DMatrix::<R>::zeros(size, m);
            for k in 0..size {
                let ra = R::constant(integrals.quadrature_point(start + k)[axis]);
                let dv = dv * integrals.quadrature_weight(start + k);
                for nu in 0..m {
                    weighted[(k, nu)] = chi[(k, nu)] * ra * dv;
                }
            }
            weighted * &b_raw[axis]
        });
        for k in 0..size {
            let pt = integrals.quadrature_point(start + k);
            for mu in 0..m {
                let atom = integrals.basis.orbitals[mu].atom;
                let grad: [R; 3] = match dphi_chunk.as_ref() {
                    Some(dphi) => std::array::from_fn(|a| dphi[a][(mu, k)]),
                    None => integrals.basis.orbitals[mu].gradient(pt).map(R::constant),
                };
                let mut weight_r = R::ZERO;
                for axis in 0..3 {
                    weight_r += r_chi_b[axis][(k, mu)];
                }
                for dir in 0..3 {
                    ao_gradient[atom * 3 + dir] -= two * grad[dir] * weight_r;
                }
            }
        }
    }
    Ok(BoysResponse { g_mo, ao_gradient })
}

/// The density matrices, frames and labels the analytic gradient consumes.
pub struct VariationalDensities<R: MolecularReal = f64> {
    /// The densities of the explicit derivative at fixed raw-AO coefficients.
    pub densities: FixedDensities<R>,
    /// `sum gamma h + 1/2 sum Gamma <pq|rs> + E_nn` of the state, rebuilt from the integrals.
    pub energy: R,
    /// The largest `|f_ai|` of the reference (its stationarity) and the CPHF residual.
    pub stationarity: R,
    pub cphf_residual: R,
    /// The pivot-side differential of a truncated double-factorized model's derivative over its
    /// active orbitals (`cholesky_force`), to contract with the grid
    /// ([`super::MolecularIntegrals::pair_action_gradient`]) and add to the explicit derivative of
    /// `densities`; `None` for a dense two-body tensor.
    pub factorized: Option<super::cholesky_force::PairAction<'static, R>>,
    /// The complex `2m x 2m` raw-AO density operator of a spinor reference, for the derivative of
    /// its spin-orbit term (the charge channel of `densities` holds the real spin-traced part);
    /// `None` for a collinear reference.
    pub spin_orbit: Option<DMatrix<num_complex::Complex<R>>>,
    /// The largest element of the orbital-response density operator of a spinor reference (zero
    /// for a state invariant under orbital rotations, whose force has no response); `None` for a
    /// collinear reference.
    pub orbital_response: Option<R>,
    /// Explicit AO-basis derivative of the Boys localization dipole matrices (`3 * atoms`), when
    /// a DLPNO-MP2 active space has at least two correlated occupied orbitals of one spin.
    pub boys_gradient: Option<Vec<R>>,
    /// Explicit nuclear gradient (`3 * atoms`) from a Kohn-Sham reference's orbital response
    /// (`tr(L F_KS^{(x)}[D_0])`), added to the fixed-density gradient.
    pub kohn_sham_gradient: Option<Vec<R>>,
}

/// The truncated leaves of `model` whose derivative the relaxation adds to the dense one: its
/// double-factorized representation when it drops pairs (a truncation above zero, or a replayed
/// kept set that cuts) and the active two-body density is not exactly zero. The correction is
/// linear and homogeneous in the density, so a zero density has none and its force is the dense
/// route's (the baseline of a device force's error propagation asks for exactly that).
fn truncated_leaves<'a, R: MolecularReal>(
    model: &'a super::transform::Model<R>,
    active_two: &[R],
) -> Option<&'a super::double_factorized::DoubleFactorized<R>> {
    model
        .factorized
        .as_deref()
        .filter(|f| f.truncation > 0. || f.cut)
        .filter(|_| active_two.iter().any(|v| *v != R::ZERO))
}

/// The relaxed densities of a variational state on a Hartree-Fock reference: the state's `gamma`,
/// `Gamma` (active, spin-summed) in the model orbitals, the response of the natural-orbital
/// rotation of an MP2 active space (eigenvector adjoint, zero inside an exactly degenerate
/// cluster: the parallel-transport gauge of the displaced frames), the MP2 amplitudes'
/// Lagrangian, the canonical occupied-occupied and virtual-virtual rotations and one CPHF solve
/// for the occupied-virtual ones, all folded into fixed raw-AO densities. A truncated
/// double-factorized model adds the derivative of its truncated leaves
/// ([`VariationalDensities::factorized`]), for a closed-shell and an unrestricted reference alike.
pub fn relaxed_densities<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    reference: &super::MeanField<R>,
    model: &super::transform::Model<R>,
    active_one: &[R],
    active_two: &[R],
) -> Result<VariationalDensities<R>> {
    relaxed_in(
        integrals, reference, model, active_one, active_two, None, true,
    )
}

/// [`relaxed_densities`] with an optional precomputed double-factorized truncation response over
/// Bloch orbitals `(truncation, u_act)` where `u_act = C_ref^T c_act`.
pub fn relaxed_densities_with_bloch_truncation<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    reference: &super::MeanField<R>,
    model: &super::transform::Model<R>,
    active_one: &[R],
    active_two: &[R],
    bloch_truncation: Option<(super::cholesky_force::Truncation<R>, DMatrix<R>)>,
) -> Result<VariationalDensities<R>> {
    relaxed_in(
        integrals,
        reference,
        model,
        active_one,
        active_two,
        bloch_truncation,
        false,
    )
}

/// [`relaxed_densities`] of a state whose densities were lifted into the reference's canonical
/// orbitals from another basis (a crystal's Bloch orbitals): the state is defined in that basis, so
/// the canonical frame is only its representation and its motion adds nothing.
pub fn relaxed_densities_lifted<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    reference: &super::MeanField<R>,
    model: &super::transform::Model<R>,
    active_one: &[R],
    active_two: &[R],
) -> Result<VariationalDensities<R>> {
    relaxed_in(
        integrals, reference, model, active_one, active_two, None, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn relaxed_in<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    reference: &super::MeanField<R>,
    model: &super::transform::Model<R>,
    active_one: &[R],
    active_two: &[R],
    bloch_truncation: Option<(super::cholesky_force::Truncation<R>, DMatrix<R>)>,
    own_frame: bool,
) -> Result<VariationalDensities<R>> {
    if reference.functional.is_some()
        && integrals.kind() == super::periodic::paw::HamiltonianKind::PawSupercell
    {
        return Err(mandacaru_math::Error::Unsupported(
            "the analytic variational force on a Kohn-Sham PAW-LCAO supercell reference is not \
             implemented yet"
                .into(),
        ));
    }
    let truncated = truncated_leaves(model, active_two);
    if reference.method == SpinRep::Unrestricted {
        if reference.functional.is_none() {
            integrals.require_hartree_fock_core()?;
        }
        open_shell::relax(
            integrals, reference, model, active_one, active_two, truncated, own_frame,
        )
    } else {
        closed(
            integrals,
            reference,
            model,
            active_one,
            active_two,
            truncated,
            bloch_truncation,
            own_frame,
        )
    }
}

fn closed<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    reference: &super::MeanField<R>,
    model: &super::transform::Model<R>,
    active_one: &[R],
    active_two: &[R],
    truncated: Option<&super::double_factorized::DoubleFactorized<R>>,
    bloch_truncation: Option<(super::cholesky_force::Truncation<R>, DMatrix<R>)>,
    own_frame: bool,
) -> Result<VariationalDensities<R>> {
    let unsupported = |what: &str| {
        mandacaru_math::Error::Unsupported(format!(
            "the analytic variational force does not support {what} yet"
        ))
    };
    if reference.functional.is_none() {
        integrals.require_hartree_fock_core()?;
    }
    if reference.method != SpinRep::Restricted {
        return Err(unsupported(
            "a reference other than collinear RHF/UHF or Kohn-Sham (use relaxed_spinor_densities \
             for spinor)",
        ));
    }
    reference.require_determinant("the analytic variational force")?;
    if !reference.converged || model.spinor || reference.particles[0] != reference.particles[1] {
        return Err(invalid(
            "the analytic variational force needs a converged closed-shell collinear reference",
        ));
    }
    let m = integrals.m();
    let o = reference.particles[0];
    let c = reference.model_orbitals.map(|v| v.re);
    if reference
        .model_orbitals
        .iter()
        .any(|v| v.im.mag() > floor::<R>(1e-10))
        || c.shape() != (m, m)
    {
        return Err(invalid(
            "the analytic variational force needs real reference orbitals",
        ));
    }
    let r_full = model
        .orbital_rotation
        .as_ref()
        .map(|r| r.matrix.map(|v| v.re));
    if model.frozen_indices.iter().any(|&i| i >= o)
        || model
            .frozen_indices
            .iter()
            .chain(&model.orbital_indices)
            .any(|&i| i >= m)
    {
        return Err(invalid(
            "frozen orbitals must be occupied and every model orbital in the basis",
        ));
    }
    let eri = R::whole_eri(integrals)?;
    let one = DMatrix::from_row_slice(m, m, integrals.one.as_slice());
    // A solvated Hartree-Fock reference: the solvent's response between canonical orbitals.
    let canonical_reaction = |x: &DMatrix<R>| -> Result<DMatrix<R>> {
        let ortho = &c * x * c.transpose();
        Ok(c.tr_mul(&integrals.reaction_response(&ortho)?) * &c)
    };
    let reaction: Option<cphf::Reaction<'_, R>> = match &integrals.reaction {
        Some(_) => Some(&canonical_reaction),
        None => None,
    };
    let mut relaxed = closed_shell::relax_with_ks_and_columns(
        &integrals.context,
        &closed_shell::ClosedShell {
            eri: &eri,
            one: &one,
            nuclear: integrals.nuclear_for(reference.particles[0] + reference.particles[1]),
            orbitals: &c,
            energies: &reference.energies[0],
            occupied: o,
            frozen: &model.frozen_indices,
            active: &model.orbital_indices,
            rotation: model.orbital_rotation.as_ref().zip(r_full.as_ref()).map(
                |(rotation, matrix)| closed_shell::Rotation {
                    matrix,
                    occupations: &rotation.occupations,
                    correlation: rotation.correlation_energy,
                },
            ),
            active_one,
            active_two,
            matrix_free_above: cphf::MATRIX_FREE_ABOVE,
            reaction,
        },
        truncated,
        model
            .orbital_rotation
            .as_ref()
            .and_then(|rotation| rotation.local.as_ref())
            .map(|local| (integrals, local)),
        reference
            .functional
            .is_some()
            .then_some((integrals, reference)),
        integrals.paw_supercell.as_ref().map(|s| s.columns.as_ref()),
        bloch_truncation,
        integrals.fitted(),
        // The deterministic frame of a supercell's degenerate clusters moves with the geometry
        // (a molecule's closed-shell clusters keep the parallel-transport response).
        (own_frame && integrals.paw_supercell.is_some()).then_some((integrals, reference)),
    )?;
    // The explicit densities at fixed raw-AO coefficients A = lowdin C.
    let a = &integrals.lowdin * &c;
    let factorized = relaxed.truncation.take().map(|truncation| {
        let frame = &integrals.lowdin * &truncation.orbitals;
        truncation.into_action(frame)
    });
    let boys_gradient = relaxed.boys_gradient.take();
    let kohn_sham_gradient = relaxed.kohn_sham_gradient.take();
    let mut sigma_ao =
        &a * sym(&relaxed.sigma) * a.transpose() + lowdin_gauge(integrals, &c, &relaxed.cluster)?;
    if let Some(response) = &relaxed.frame {
        // The added off-cluster rotations are orthonormal-frame ones: their Lowdin part.
        sigma_ao -= lowdin_gauge(integrals, &c, &response.antisymmetric)?;
        sigma_ao += &response.overlap;
    }
    let densities = FixedDensities {
        one: &a * sym(&relaxed.gamma) * a.transpose(),
        weighted: -sigma_ao,
        frame: a,
        two: relaxed.forms,
        cluster_frame: relaxed.frame.map(|response| response.explicit),
    };
    Ok(VariationalDensities {
        densities,
        energy: relaxed.energy,
        stationarity: relaxed.stationarity,
        cphf_residual: relaxed.cphf_residual,
        factorized,
        spin_orbit: None,
        orbital_response: None,
        boys_gradient,
        kohn_sham_gradient,
    })
}

/// `sum over clusters` of the Lowdin connection: inside an exactly degenerate cluster of a frame
/// with orthonormal-frame coefficients `v`, the displaced frame is aligned in those coefficients
/// (the parallel-transport gauge of the displaced frames), so the cluster's physical rotation is
/// the antisymmetric part of `S^{1/2} dS^{-1/2}`, a function of the overlap derivative alone.
/// `gradient` holds `G_pq - G_qp` on the cluster pairs (zero elsewhere); the result is the matrix
/// `M` (raw atomic-orbital basis) of the contribution `sum M_mn dS_mn`.
pub(crate) fn lowdin_gauge<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    v: &DMatrix<R>,
    gradient: &DMatrix<R>,
) -> Result<DMatrix<R>> {
    let m = integrals.m();
    let s = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
    let (values, u) = mandacaru_math::linalg::real_eigen((&s + s.transpose()) * R::constant(0.5))?;
    // Sum_pq G_pq (V^T omega V)_pq = sum_ij B_ij omega_ij, B = V G V^T, in the eigenbasis of S.
    let b = u.transpose() * (v * gradient * v.transpose()) * &u;
    let root: Vec<R> = values.iter().map(|x| x.root()).collect();
    let mut prime = DMatrix::<R>::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            if i != j {
                prime[(i, j)] = R::constant(0.25) * b[(i, j)] * (root[j] - root[i])
                    / (root[i] * root[j] * (root[i] + root[j]));
            }
        }
    }
    Ok(&u * sym(&prime) * u.transpose())
}
