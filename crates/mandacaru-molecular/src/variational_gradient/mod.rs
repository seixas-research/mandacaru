//! The analytic nuclear gradient of a variational state on a PAW-LCAO reference (MG-ZA).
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

pub use forms::{two_body_forms, Form};
pub use spinor::{relaxed_spinor_densities, relaxed_spinor_densities_with_bloch_truncation};

use super::{frame::DEGENERACY_TOLERANCE, invalid};
use mandacaru_math::Result;
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;

/// A one-body density `one` (`P`), an energy-weighted density `weighted` (`W`, the weight of
/// `-tr[W dS]`) and a two-body density as Coulomb forms (`lambda_k`, `U_k`, `V_k`) over the
/// orbitals `frame` (`m x r`), every matrix in the raw (non-orthogonal) atomic-orbital basis.
pub struct FixedDensities {
    pub one: DMatrix<f64>,
    pub weighted: DMatrix<f64>,
    pub frame: DMatrix<f64>,
    pub two: Vec<Form>,
    /// The explicit derivative (three per atom) of the deterministic frame of exactly degenerate
    /// clusters a model cuts: the motion of its lab-frame operators (`frame::frame_response`).
    pub cluster_frame: Option<Vec<f64>>,
}

/// The spin-summed density matrices over `T = frozen + active` (the `frozen` doubly occupied
/// orbitals first): `gamma_ii = 2`, `Gamma_ijkl = 4 d_ik d_jl - 2 d_il d_jk` on the frozen block,
/// the Coulomb (`2 gamma`) and exchange (`-gamma`) blocks between a frozen orbital and the active
/// density, and the active `gamma`, `Gamma` (`na x na`, `na^4`, row-major) unchanged.
pub fn extended_rdms(
    frozen: usize,
    active_one: &[f64],
    active_two: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let na = (active_one.len() as f64).sqrt().round() as usize;
    if na * na != active_one.len() || active_two.len() != na.pow(4) {
        return Err(invalid("active density matrices must be na x na and na^4"));
    }
    let t = frozen + na;
    let mut one = vec![0.; t * t];
    let mut two = vec![0.; t.pow(4)];
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * t + q) * t + r) * t + s;
    for i in 0..frozen {
        one[i * t + i] = 2.;
        for j in 0..frozen {
            two[at(i, j, i, j)] += 4.;
            two[at(i, j, j, i)] -= 2.;
        }
    }
    for q in 0..na {
        for s in 0..na {
            let g = active_one[q * na + s];
            one[(frozen + q) * t + frozen + s] = g;
            for i in 0..frozen {
                let (q, s) = (frozen + q, frozen + s);
                two[at(i, q, i, s)] += 2. * g;
                two[at(q, i, s, i)] += 2. * g;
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
/// Between two orbitals whose occupations differ by at least [`DEGENERACY_TOLERANCE`] the frame
/// must diagonalize the density: every such element counts. Inside a cluster (occupations within
/// the tolerance) the eigenvectors are not unique, the selector puts them in the deterministic
/// gauge of `frame::fix_cluster_gauge`, which is not an eigenbasis: its off-diagonal is that
/// gauge (half the gap of a pair, at most the cluster's width), not an error, and only the part
/// above the tolerance counts.
pub(super) fn eigenframe_residual(rotated: &DMatrix<f64>, labels: &[f64]) -> f64 {
    let mut worst = 0f64;
    for i in 0..rotated.nrows() {
        for j in 0..rotated.ncols() {
            if i == j {
                continue;
            }
            let element = rotated[(i, j)].abs();
            let allowed = if (labels[i] - labels[j]).abs() < DEGENERACY_TOLERANCE {
                DEGENERACY_TOLERANCE
            } else {
                0.
            };
            worst = worst.max(element - allowed);
        }
    }
    worst
}

/// The occupation gap below which an active space may not cut between two natural orbitals of
/// an MP2 selection (above [`DEGENERACY_TOLERANCE`], where the cut is the deterministic frame's).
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
pub(super) fn require_resolved_pno(pno_gap: f64) -> Result<()> {
    const PNO_CROSSING_GAP: f64 = 1e-8;
    if pno_gap < PNO_CROSSING_GAP {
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
/// orbitals of the selector), whose occupations differ by at least [`DEGENERACY_TOLERANCE`] and by
/// less than [`CUT_GAP`]. The orbitals of a nearer pair are put in a deterministic frame
/// (`frame::fix_cluster_gauge`) whose response is the parallel-transport gauge; across a wider gap
/// the eigenvector response is regular. In between, the selected space is whichever of the pair a
/// displacement leaves active, and the energy can jump within a finite-difference step.
pub(super) fn require_resolved_cut(
    occupations: &[f64],
    domains: &[std::ops::Range<usize>],
    frozen: &[usize],
    active: &[usize],
) -> Result<()> {
    let mut nearest: Option<(f64, usize, usize)> = None;
    for domain in domains {
        for i in domain.clone() {
            for j in (i + 1)..domain.end {
                if frozen.contains(&i)
                    || frozen.contains(&j)
                    || active.contains(&i) == active.contains(&j)
                {
                    continue;
                }
                let gap = (occupations[i] - occupations[j]).abs();
                if (DEGENERACY_TOLERANCE..CUT_GAP).contains(&gap)
                    && nearest.is_none_or(|(best, _, _)| gap < best)
                {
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
         degenerate pairs (below {DEGENERACY_TOLERANCE:.0e}) and the resolved ones (above \
         {CUT_GAP:.0e}); a displacement far below a finite-difference or optimizer step can change \
         which of the two stays active, so the energy may jump and the force at the point does not \
         carry over to the next one; choose an active space that keeps both orbitals or neither",
        occupations[kept], occupations[dropped]
    )))
}

pub(super) fn sym(x: &DMatrix<f64>) -> DMatrix<f64> {
    (x + x.transpose()) * 0.5
}

pub(super) struct BoysResponse {
    pub g_mo: DMatrix<f64>,
    pub pulay: DMatrix<f64>,
    pub ao_gradient: Vec<f64>,
}

/// Adjoint of Boys localization (`dU_boys / dR` via the `P x P` Boys Hessian, `P = n(n-1)/2`):
/// given `g_kappa[(i, j)] = dL / d(kappa_{ij})` for `i < j`, returns the MO orbital-response
/// contribution `g_mo`, the Lowdin `S^{-1/2}` overlap Pulay matrix `pulay` (added to
/// `densities.weighted`), and the explicit AO dipole-matrix derivative `ao_gradient`.
pub(super) fn boys_response(
    integrals: &super::MolecularIntegrals,
    c_frame: &DMatrix<f64>,
    centers: &[DMatrix<f64>],
    rotation: &DMatrix<f64>,
    position: &[DMatrix<f64>; 3],
    correlated: &[usize],
    g_kappa: &DMatrix<f64>,
) -> Result<BoysResponse> {
    let m = position[0].nrows();
    let atoms = integrals.geometry.numbers().len();
    let n = correlated.len();
    if n <= 1 {
        return Ok(BoysResponse {
            g_mo: DMatrix::zeros(m, m),
            pulay: DMatrix::zeros(m, m),
            ao_gradient: vec![0.; 3 * atoms],
        });
    }
    let np = n * (n - 1) / 2;
    let mut pairs = Vec::with_capacity(np);
    let mut rhs = nalgebra::DVector::<f64>::zeros(np);
    for i in 0..n {
        for j in (i + 1)..n {
            rhs[pairs.len()] = g_kappa[(i, j)];
            pairs.push((i, j));
        }
    }
    if rhs.amax() == 0. {
        return Ok(BoysResponse {
            g_mo: DMatrix::zeros(m, m),
            pulay: DMatrix::zeros(m, m),
            ao_gradient: vec![0.; 3 * atoms],
        });
    }
    let mut hess = DMatrix::<f64>::zeros(np, np);
    for (col, &(k, l)) in pairs.iter().enumerate() {
        let mut ek = DMatrix::<f64>::zeros(n, n);
        ek[(k, l)] = 1.;
        ek[(l, k)] = -1.;
        let dl: Vec<DMatrix<f64>> = centers.iter().map(|la| la * &ek - &ek * la).collect();
        for (row, &(i, j)) in pairs.iter().enumerate() {
            let mut val = 0.;
            for (la, dla) in centers.iter().zip(&dl) {
                val -= 4.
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
    let mut g_mo = DMatrix::<f64>::zeros(m, m);
    let mut b_ortho: [DMatrix<f64>; 3] = std::array::from_fn(|_| DMatrix::zeros(m, m));
    let mut b_raw: [DMatrix<f64>; 3] = std::array::from_fn(|_| DMatrix::zeros(m, m));
    let a_corr = &integrals.lowdin * DMatrix::from_fn(m, n, |p, i| c_frame[(p, correlated[i])]);
    let c_corr = DMatrix::from_fn(m, n, |p, i| c_frame[(p, correlated[i])]);
    let mut r_ortho: [DMatrix<f64>; 3] = std::array::from_fn(|_| DMatrix::zeros(m, m));
    for axis in 0..3 {
        r_ortho[axis] = c_frame * &position[axis] * c_frame.transpose();
        let la = &centers[axis];
        let mut m_a = DMatrix::<f64>::zeros(n, n);
        for (p, &(i, j)) in pairs.iter().enumerate() {
            let zp = z[p];
            let off = 2. * zp * (la[(j, j)] - la[(i, i)]);
            m_a[(i, j)] += off;
            m_a[(j, i)] += off;
            let diag = 4. * zp * la[(i, j)];
            m_a[(j, j)] += diag;
            m_a[(i, i)] -= diag;
        }
        let b_a = rotation * m_a * rotation.transpose();
        b_ortho[axis] = &c_corr * &b_a * c_corr.transpose();
        b_raw[axis] = &a_corr * &b_a * a_corr.transpose();
        for (ii, &ci) in correlated.iter().enumerate() {
            for (jj, &cj) in correlated.iter().enumerate() {
                let b = b_a[(ii, jj)];
                if b != 0. {
                    for p in 0..m {
                        g_mo[(p, ci)] += 2. * position[axis][(p, cj)] * b;
                    }
                }
            }
        }
    }
    // Lowdin S^{-1/2} derivative: 2 sum_a tr((S^{1/2} R_{a,ortho} B_{a,ortho}) d(S^{-1/2})).
    let s = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
    let (values, u) = mandacaru_math::linalg::real_eigen((&s + s.transpose()) * 0.5)?;
    let root: Vec<f64> = values.iter().map(|x| x.sqrt()).collect();
    let mut w_mat = DMatrix::<f64>::zeros(m, m);
    for axis in 0..3 {
        w_mat += u.transpose() * (&r_ortho[axis] * &b_ortho[axis]) * &u;
    }
    let prime = DMatrix::from_fn(m, m, |i, j| {
        -(root[i] * w_mat[(i, j)] + root[j] * w_mat[(j, i)])
            / (root[i] * root[j] * (root[i] + root[j]))
    });
    let pulay = &u * prime * u.transpose();
    // Explicit AO basis derivative: -2 sum_{mu in A, nu} sum_a B_{a,raw}[mu,nu] sum_g r_a (grad_dir chi_mu) chi_nu dv.
    let mut ao_gradient = vec![0.; 3 * atoms];
    let g_pts = integrals.grid.index.points();
    let dv = integrals.grid.index.dv();
    for start in (0..g_pts).step_by(4096) {
        let size = (g_pts - start).min(4096);
        let mut chi = DMatrix::<f64>::zeros(size, m);
        for k in 0..size {
            let pt = integrals.grid.point(start + k);
            for mu in 0..m {
                chi[(k, mu)] = integrals.basis.orbitals[mu].evaluate(pt);
            }
        }
        let mut r_chi_b: [DMatrix<f64>; 3] = std::array::from_fn(|axis| {
            let mut weighted = DMatrix::<f64>::zeros(size, m);
            for k in 0..size {
                let ra = integrals.grid.point(start + k)[axis];
                for nu in 0..m {
                    weighted[(k, nu)] = chi[(k, nu)] * ra * dv;
                }
            }
            weighted * &b_raw[axis]
        });
        for k in 0..size {
            let pt = integrals.grid.point(start + k);
            for mu in 0..m {
                let atom = integrals.basis.orbitals[mu].atom;
                let grad = integrals.basis.orbitals[mu].gradient(pt);
                let mut weight_r = 0.;
                for axis in 0..3 {
                    weight_r += r_chi_b[axis][(k, mu)];
                }
                for dir in 0..3 {
                    ao_gradient[atom * 3 + dir] -= 2. * grad[dir] * weight_r;
                }
            }
        }
        let _ = &mut r_chi_b;
    }
    Ok(BoysResponse {
        g_mo,
        pulay,
        ao_gradient,
    })
}

/// The density matrices, frames and labels the analytic gradient consumes.
pub struct VariationalDensities {
    /// The densities of the explicit derivative at fixed raw-AO coefficients.
    pub densities: FixedDensities,
    /// `sum gamma h + 1/2 sum Gamma <pq|rs> + E_nn` of the state, rebuilt from the integrals.
    pub energy: f64,
    /// The largest `|f_ai|` of the reference (its stationarity) and the CPHF residual.
    pub stationarity: f64,
    pub cphf_residual: f64,
    /// The pivot-side differential of a truncated double-factorized model's derivative over its
    /// active orbitals (`cholesky_force`), to contract with the grid
    /// ([`super::MolecularIntegrals::pair_action_gradient`]) and add to the explicit derivative of
    /// `densities`; `None` for a dense two-body tensor.
    pub factorized: Option<super::cholesky_force::PairAction<'static>>,
    /// The complex `2m x 2m` raw-AO density operator of a spinor reference, for the derivative of
    /// its spin-orbit term (the charge channel of `densities` holds the real spin-traced part);
    /// `None` for a collinear reference.
    pub spin_orbit: Option<DMatrix<mandacaru_math::C64>>,
    /// The largest element of the orbital-response density operator of a spinor reference (zero
    /// for a state invariant under orbital rotations, whose force has no response); `None` for a
    /// collinear reference.
    pub orbital_response: Option<f64>,
    /// Explicit AO-basis derivative of the Boys localization dipole matrices (`3 * atoms`), when
    /// a DLPNO-MP2 active space has at least two correlated occupied orbitals of one spin.
    pub boys_gradient: Option<Vec<f64>>,
    /// Explicit nuclear gradient (`3 * atoms`) from a Kohn-Sham reference's orbital response
    /// (`tr(L F_KS^{(x)}[D_0])`), added to the fixed-density gradient.
    pub kohn_sham_gradient: Option<Vec<f64>>,
}

/// The truncated leaves of `model` whose derivative the relaxation adds to the dense one: its
/// double-factorized representation when it drops pairs (a truncation above zero, or a replayed
/// kept set that cuts) and the active two-body density is not exactly zero. The correction is
/// linear and homogeneous in the density, so a zero density has none and its force is the dense
/// route's (the baseline of a device force's error propagation asks for exactly that).
fn truncated_leaves<'a>(
    model: &'a super::transform::Model,
    active_two: &[f64],
) -> Option<&'a super::double_factorized::DoubleFactorized> {
    model
        .factorized
        .as_deref()
        .filter(|f| f.truncation > 0. || f.cut)
        .filter(|_| active_two.iter().any(|v| *v != 0.))
}

/// The relaxed densities of a variational state on a Hartree-Fock reference: the state's `gamma`,
/// `Gamma` (active, spin-summed) in the model orbitals, the response of the natural-orbital
/// rotation of an MP2 active space (eigenvector adjoint, zero inside an exactly degenerate
/// cluster: the parallel-transport gauge of the displaced frames), the MP2 amplitudes'
/// Lagrangian, the canonical occupied-occupied and virtual-virtual rotations and one CPHF solve
/// for the occupied-virtual ones, all folded into fixed raw-AO densities. A truncated
/// double-factorized model adds the derivative of its truncated leaves
/// ([`VariationalDensities::factorized`]), for a closed-shell and an unrestricted reference alike.
pub fn relaxed_densities(
    integrals: &super::MolecularIntegrals,
    reference: &super::MeanField,
    model: &super::transform::Model,
    active_one: &[f64],
    active_two: &[f64],
) -> Result<VariationalDensities> {
    relaxed_densities_with_bloch_truncation(
        integrals, reference, model, active_one, active_two, None,
    )
}

/// [`relaxed_densities`] with an optional precomputed double-factorized truncation response over
/// Bloch orbitals `(truncation, u_act)` where `u_act = C_ref^T c_act`.
pub fn relaxed_densities_with_bloch_truncation(
    integrals: &super::MolecularIntegrals,
    reference: &super::MeanField,
    model: &super::transform::Model,
    active_one: &[f64],
    active_two: &[f64],
    bloch_truncation: Option<(super::cholesky_force::Truncation, DMatrix<f64>)>,
) -> Result<VariationalDensities> {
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
            integrals, reference, model, active_one, active_two, truncated,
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
        )
    }
}

fn closed(
    integrals: &super::MolecularIntegrals,
    reference: &super::MeanField,
    model: &super::transform::Model,
    active_one: &[f64],
    active_two: &[f64],
    truncated: Option<&super::double_factorized::DoubleFactorized>,
    bloch_truncation: Option<(super::cholesky_force::Truncation, DMatrix<f64>)>,
) -> Result<VariationalDensities> {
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
    if reference.model_orbitals.iter().any(|v| v.im.abs() > 1e-10) || c.shape() != (m, m) {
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
    let eri = integrals.eri()?;
    let one = DMatrix::from_row_slice(m, m, integrals.one.as_slice());
    let mut relaxed = closed_shell::relax_with_ks_and_columns(
        &integrals.context,
        &closed_shell::ClosedShell {
            eri: &eri,
            one: &one,
            nuclear: integrals.nuclear,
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
    )?;
    // The explicit densities at fixed raw-AO coefficients A = lowdin C.
    let a = &integrals.lowdin * &c;
    let factorized = relaxed.truncation.take().map(|truncation| {
        let frame = &integrals.lowdin * &truncation.orbitals;
        truncation.into_action(frame)
    });
    let boys_pulay = relaxed.boys_pulay.take();
    let boys_gradient = relaxed.boys_gradient.take();
    let kohn_sham_gradient = relaxed.kohn_sham_gradient.take();
    let mut weighted = -(&a * sym(&relaxed.sigma) * a.transpose()
        + lowdin_gauge(integrals, &c, &relaxed.cluster)?);
    if let Some(pulay) = boys_pulay {
        weighted += pulay;
    }
    let densities = FixedDensities {
        one: &a * sym(&relaxed.gamma) * a.transpose(),
        weighted,
        frame: a,
        two: relaxed.forms,
        cluster_frame: None,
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
pub(super) fn lowdin_gauge(
    integrals: &super::MolecularIntegrals,
    v: &DMatrix<f64>,
    gradient: &DMatrix<f64>,
) -> Result<DMatrix<f64>> {
    let m = integrals.m();
    let s = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
    let (values, u) = mandacaru_math::linalg::real_eigen((&s + s.transpose()) * 0.5)?;
    // Sum_pq G_pq (V^T omega V)_pq = sum_ij B_ij omega_ij, B = V G V^T, in the eigenbasis of S.
    let b = u.transpose() * (v * gradient * v.transpose()) * &u;
    let root: Vec<f64> = values.iter().map(|x| x.sqrt()).collect();
    let mut prime = DMatrix::<f64>::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            if i != j {
                prime[(i, j)] = 0.25 * b[(i, j)] * (root[j] - root[i])
                    / (root[i] * root[j] * (root[i] + root[j]));
            }
        }
    }
    Ok(&u * sym(&prime) * u.transpose())
}
