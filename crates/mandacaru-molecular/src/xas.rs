//! All-electron `NAO-AE` X-ray Absorption Spectroscopy (XAS / XANES) for isolated molecules,
//! plus shared core-shell AO identification and Löwdin core-subspace localization helpers used by
//! both molecular and periodic `NAO-AE` XAS.
//!
//! Supports ground-state (`gs`, `gs1s`, `gs2p`, ...), half-core-hole Slater transition potential
//! (`hch1s`, `hch2p`, ...), full-core-hole (`fch1s`, ...), and excited core-hole (`xch1s`, ...)
//! configurations via MOM-constrained core-hole SCF, length-gauge dipole transitions centered on
//! the absorbing atom, scaled-ZORA relativistic core eigenvalues, and spinor spin-orbit coupling
//! ($L_{2,3}$-edge splitting).
use crate::multipoles::position_integrals;
use crate::real::MolecularReal;
use crate::{invalid, MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_basis::Basis;
use mandacaru_math::{linalg::eigen, Error, Result};
use mandacaru_models::spin::SpinRep;
use mandacaru_periodic::optics::xas::{
    assemble_xas_result, XasRequest, XasResult, XasTransition,
};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Standard IUPAC element symbol for atomic number `z` (1..=118).
pub fn element_symbol(z: u8) -> &'static str {
    const SYMBOLS: [&str; 119] = [
        "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P",
        "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
        "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re",
        "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db",
        "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    ];
    SYMBOLS.get(z as usize).copied().unwrap_or("X")
}

/// Minimum atomic number `Z` that holds an occupied `(n, l)` subshell in its neutral ground state.
fn min_z_for_subshell(subshell: (usize, usize)) -> usize {
    match subshell {
        (1, 0) => 1,
        (2, 0) => 3,
        (2, 1) => 5,
        (3, 0) => 11,
        (3, 1) => 13,
        _ => usize::MAX,
    }
}

/// Identify the exact AO indices of core subshell `(n_c, l_c)` on `absorbing_atom` in a `NAO-AE`
/// basis. In `nao_ae::build_species`, minimal atomic shells are ordered first by ascending `n`
/// for each `l`, with `2*l + 1` consecutive orbitals per shell.
pub fn core_shell_ao_indices(
    basis: &Basis,
    numbers: &[u8],
    absorbing_atom: usize,
    subshell: (usize, usize),
) -> Result<Vec<usize>> {
    if absorbing_atom >= numbers.len() {
        return Err(invalid(format!(
            "absorbing_atom {absorbing_atom} is out of range for {} atoms",
            numbers.len()
        )));
    }
    let z = numbers[absorbing_atom] as usize;
    if z < min_z_for_subshell(subshell) {
        return Err(invalid(format!(
            "atom {absorbing_atom} ({}) has no occupied {:?} core subshell",
            element_symbol(numbers[absorbing_atom]),
            subshell
        )));
    }
    let (n_c, l_c) = subshell;
    if n_c <= l_c {
        return Err(invalid(format!("invalid core subshell ({n_c}, {l_c})")));
    }
    let matching: Vec<usize> = basis
        .orbitals
        .iter()
        .enumerate()
        .filter(|(_, o)| o.atom == absorbing_atom && o.l == l_c)
        .map(|(idx, _)| idx)
        .collect();
    let deg = 2 * l_c + 1;
    let shell_idx = n_c - l_c - 1;
    let start = shell_idx * deg;
    if start + deg > matching.len() {
        return Err(invalid(format!(
            "basis on atom {absorbing_atom} ({}) does not contain core shell ({n_c}, {l_c})",
            element_symbol(numbers[absorbing_atom])
        )));
    }
    Ok(matching[start..start + deg].to_vec())
}

/// Localize the core orbitals residing on `absorbing_atom` out of a (possibly symmetry-delocalized
/// across equivalent atoms, e.g. N2 or bulk Si) core manifold.
///
/// * `u_all`: `((n_spin * m) x n_states)` eigenvectors in an orthonormal frame (`C` in molecular
///   Löwdin frame, or `S^{1/2}(k) C(k)` in periodic Bloch frame).
/// * `energies`: eigenvalues (Hartree) corresponding to columns of `u_all`.
/// * `core_ao`: spatial AO indices of the target core subshell on `absorbing_atom`.
/// * `spinor`: `true` if `u_all` has `2 * m` rows (alpha + beta blocks).
///
/// Returns `(manifold_indices, localized_u_cols, localized_energies, localized_weights)`.
/// Each column of `localized_u_cols` is a normalized core state centered on `absorbing_atom`
/// (`localized_weights[c] ~ 1.0`), and `manifold_indices` are the columns of `u_all` that
/// participated in the localized core shell (for exclusion from final-state transitions).
#[allow(clippy::type_complexity)]
pub fn localize_core_orbitals(
    u_all: &DMatrix<Complex<f64>>,
    energies: &[f64],
    core_ao: &[usize],
    m_spatial: usize,
    spinor: bool,
) -> Result<(Vec<usize>, DMatrix<Complex<f64>>, Vec<f64>, Vec<f64>)> {
    let n_states = u_all.ncols();
    let d_core = if spinor {
        2 * core_ao.len()
    } else {
        core_ao.len()
    };
    if d_core == 0 || d_core > n_states {
        return Err(invalid("core shell dimension exceeds number of orbitals"));
    }
    let proj_weight = |col: usize| -> f64 {
        let mut w = 0.0;
        for &mu in core_ao {
            w += u_all[(mu, col)].norm_sqr();
            if spinor {
                w += u_all[(m_spatial + mu, col)].norm_sqr();
            }
        }
        w
    };
    let mut ranked: Vec<(usize, f64)> = (0..n_states).map(|i| (i, proj_weight(i))).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Collect the core manifold: top d_core states plus any states with non-negligible weight
    // (> 0.05) and energy within 1.5 Ha of the strongest core state (handles symmetric homonuclear
    // dimers/crystals and SOC-split 2p_{1/2}/2p_{3/2} manifolds cleanly).
    let anchor_e = energies[ranked[0].0];
    let mut manifold: Vec<usize> = ranked
        .iter()
        .filter(|&&(idx, w)| w > 0.05 && (energies[idx] - anchor_e).abs() < 1.5)
        .map(|&(idx, _)| idx)
        .collect();
    if manifold.len() < d_core {
        manifold = ranked.iter().take(d_core).map(|&(idx, _)| idx).collect();
    }
    manifold.sort_unstable();
    let k = manifold.len();

    // Build projection matrix M_{pq} = sum_{mu in core_ao} U_{mu, p}^* U_{mu, q}
    let mut proj = DMatrix::<Complex<f64>>::zeros(k, k);
    for p in 0..k {
        let cp = manifold[p];
        for q in 0..k {
            let cq = manifold[q];
            let mut sum = Complex::default();
            for &mu in core_ao {
                sum += u_all[(mu, cp)].conj() * u_all[(mu, cq)];
                if spinor {
                    sum += u_all[(m_spatial + mu, cp)].conj() * u_all[(m_spatial + mu, cq)];
                }
            }
            proj[(p, q)] = sum;
        }
    }
    let proj_h = (&proj + proj.adjoint()) * Complex::new(0.5, 0.0);
    let (vals, vecs) = eigen(proj_h)?;
    // Take the top d_core eigenvectors (largest projection weight onto absorbing_atom)
    let start = k - d_core;
    let rot_raw = vecs.columns(start, d_core).into_owned();
    let weights: Vec<f64> = vals[start..k].to_vec();

    // Sub-diagonalize the Hamiltonian H_core = rot^H diag(energies) rot inside the localized core
    // subspace so 2p_{1/2} and 2p_{3/2} (or crystal-field split states) have exact energies!
    let mut h_sub = DMatrix::<Complex<f64>>::zeros(d_core, d_core);
    for a in 0..d_core {
        for b in 0..d_core {
            let mut sum = Complex::default();
            for p in 0..k {
                sum += rot_raw[(p, a)].conj()
                    * Complex::new(energies[manifold[p]], 0.0)
                    * rot_raw[(p, b)];
            }
            h_sub[(a, b)] = sum;
        }
    }
    let h_sub_h = (&h_sub + h_sub.adjoint()) * Complex::new(0.5, 0.0);
    let (core_energies, h_vecs) = eigen(h_sub_h)?;
    let rot = &rot_raw * h_vecs;

    let rows = u_all.nrows();
    let mut u_loc = DMatrix::<Complex<f64>>::zeros(rows, d_core);
    for c in 0..d_core {
        for p in 0..k {
            let coeff = rot[(p, c)];
            let col_idx = manifold[p];
            for r in 0..rows {
                u_loc[(r, c)] += u_all[(r, col_idx)] * coeff;
            }
        }
    }

    // Indices of canonical states that are predominantly this localized core shell (for exclusion
    // from final unoccupied states — always exclude any occupied/core state with weight > 0.25 and
    // energy <= max(core_energies) + 0.5 Ha, or the top d_core states).
    let max_core_e = core_energies
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut excluded: Vec<usize> = manifold
        .iter()
        .copied()
        .filter(|&i| energies[i] <= max_core_e + 0.5)
        .collect();
    if excluded.len() < d_core {
        excluded = ranked.iter().take(d_core).map(|&(i, _)| i).collect();
    }
    Ok((excluded, u_loc, core_energies, weights))
}

/// Normalize an optional polarization vector `[ex, ey, ez]`.
pub fn normalize_polarization(pol: Option<[f64; 3]>) -> Result<Option<[f64; 3]>> {
    match pol {
        None => Ok(None),
        Some(v) => {
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if !(norm.is_finite() && norm > 1e-12) {
                return Err(invalid("polarization vector must be nonzero and finite"));
            }
            Ok(Some([v[0] / norm, v[1] / norm, v[2] / norm]))
        }
    }
}

/// Scaled-ZORA factor `1 / (1 + S_p)` for orthonormal-frame orbitals `c_ortho` (`m x ncols`)
/// of a molecular `NAO-AE` engine (returns `1.0` for all orbitals when nonrelativistic).
fn scaled_zora_factors<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    c_ortho: &DMatrix<Complex<f64>>,
    spinor: bool,
) -> Vec<f64> {
    let ncols = c_ortho.ncols();
    let Some(engine) = integrals.atomic.as_ref() else {
        return vec![1.0; ncols];
    };
    if engine.kernel.is_empty() {
        return vec![1.0; ncols];
    }
    let m = integrals.m();
    let l_f64 = DMatrix::<f64>::from_fn(m, m, |i, j| integrals.lowdin[(i, j)].report());
    let n = engine.grid.len();
    let factor_g: Vec<f64> = (0..n)
        .map(|g| {
            let k = engine.kernel[g].report();
            engine.grid.weight[g].report() * k * k / (2.0 * mandacaru_basis::TWO_C2)
        })
        .collect();

    // Build AO gradient metric matrix G_zora = sum_a dphi_a * diag(factor_g) * dphi_a^T
    let mut g_ao = DMatrix::<f64>::zeros(m, m);
    for ax in 0..3 {
        let mut scaled = DMatrix::<f64>::from_fn(m, n, |i, g| engine.dphi[ax][(i, g)].report() * factor_g[g]);
        let dphi_t = DMatrix::<f64>::from_fn(n, m, |g, i| engine.dphi[ax][(i, g)].report());
        g_ao += &scaled * dphi_t;
        scaled.fill(0.0);
    }
    let g_ortho = l_f64.transpose() * g_ao * &l_f64;

    let mut out = Vec::with_capacity(ncols);
    for col in 0..ncols {
        let mut s_val = 0.0;
        let blocks = if spinor { 2 } else { 1 };
        for blk in 0..blocks {
            let off = blk * m;
            for a in 0..m {
                let ca = c_ortho[(off + a, col)];
                if ca.norm_sqr() < 1e-28 {
                    continue;
                }
                let mut row_acc = Complex::default();
                for b in 0..m {
                    row_acc += Complex::new(g_ortho[(a, b)], 0.0) * c_ortho[(off + b, col)];
                }
                s_val += (ca.conj() * row_acc).re;
            }
        }
        out.push(1.0 / (1.0 + s_val.max(0.0)));
    }
    out
}

/// Pulay DIIS extrapolation over a small history of Hermitian Fock matrices (one per channel).
fn diis_channels(history: &[(Vec<DMatrix<Complex<f64>>>, Vec<DMatrix<Complex<f64>>>)]) -> Vec<DMatrix<Complex<f64>>> {
    let n = history.len();
    let ch = history[0].0.len();
    let dot = |a: &[DMatrix<Complex<f64>>], b: &[DMatrix<Complex<f64>>]| -> f64 {
        let mut s = 0.0;
        for (x, y) in a.iter().zip(b) {
            for (u, v) in x.iter().zip(y.iter()) {
                s += (u.conj() * v).re;
            }
        }
        s
    };
    let mut b = DMatrix::<f64>::zeros(n + 1, n + 1);
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] = dot(&history[i].1, &history[j].1);
        }
        b[(i, n)] = -1.0;
        b[(n, i)] = -1.0;
    }
    let mut rhs = nalgebra::DVector::<f64>::zeros(n + 1);
    rhs[n] = -1.0;
    let weights = match b.lu().solve(&rhs) {
        Some(w) if w.iter().all(|v| v.is_finite()) => w,
        _ => {
            let mut w = nalgebra::DVector::<f64>::zeros(n + 1);
            w[n - 1] = 1.0;
            w
        }
    };
    let mut out: Vec<DMatrix<Complex<f64>>> = (0..ch)
        .map(|c| DMatrix::zeros(history[0].0[c].nrows(), history[0].0[c].ncols()))
        .collect();
    for (i, (focks, _)) in history.iter().enumerate() {
        for c in 0..ch {
            out[c] += &focks[c] * Complex::new(weights[i], 0.0);
        }
    }
    out
}

/// RAII guard that temporarily disables point-group symmetrization on an atom-centered `Engine`
/// during core-hole SCF so homonuclear atoms (e.g. N2) break symmetry cleanly.
struct SymmetryPause<'a, R: MolecularReal> {
    engine: &'a crate::atom_centered::Engine<R>,
    was_on: bool,
}

impl<'a, R: MolecularReal> SymmetryPause<'a, R> {
    fn new(engine: &'a crate::atom_centered::Engine<R>) -> Self {
        let was_on = engine.group_enabled();
        engine.set_group_enabled(false);
        Self { engine, was_on }
    }
}

impl<R: MolecularReal> Drop for SymmetryPause<'_, R> {
    fn drop(&mut self) {
        self.engine.set_group_enabled(self.was_on);
    }
}

/// Run a MOM-constrained core-hole SCF for a collinear molecular `NAO-AE` state, returning
/// `(coefficients, eigenvalues, occupations)` per spin channel (all in `f64`, orthonormal frame).
#[allow(clippy::type_complexity)]
fn run_collinear_core_hole_scf<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &MeanField<R>,
    core_ao: &[usize],
    hole: f64,
    xch: bool,
    scf: &ScfOptions,
) -> Result<(Vec<DMatrix<Complex<f64>>>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let m = integrals.m();
    let channels = state.coefficients.len();
    let restricted = channels == 1;
    let d_core = core_ao.len();
    let xc = state.functional.as_deref();
    let eri = if xc.is_none() {
        Some(integrals.grid_eri()?)
    } else {
        None
    };
    let h_core = integrals.kohn_sham_core();
    let mut coeffs: Vec<DMatrix<Complex<f64>>> = state
        .coefficients
        .iter()
        .map(|c| c.map(|z| Complex::new(z.re.report(), z.im.report())))
        .collect();
    let mut energies: Vec<Vec<f64>> = state
        .energies
        .iter()
        .map(|e| e.iter().map(|v| v.report()).collect())
        .collect();
    let n_elec_ch: Vec<f64> = state
        .occupations
        .iter()
        .map(|o| o.iter().map(|v| v.report()).sum())
        .collect();

    // Hole per spin channel: split evenly across both spins for restricted Slater TP-DFT, or put
    // entirely in channel 0 (alpha) for unrestricted.
    let hole_ch: Vec<f64> = if restricted {
        vec![hole * 0.5]
    } else {
        vec![hole, 0.0]
    };

    // Helper: assign MOM occupations given current (coeffs, energies) for channel `s`
    let build_channel_density = |c_s: &DMatrix<Complex<f64>>,
                                 e_s: &[f64],
                                 n_target: f64,
                                 h_s: f64|
     -> Result<(DMatrix<Complex<f64>>, Vec<f64>)> {
        let mut occ = vec![0.0f64; m];
        if h_s <= 0.0 {
            let mut rem = n_target;
            for i in 0..m {
                let take = rem.min(1.0);
                occ[i] = take;
                rem -= take;
                if rem <= 1e-12 {
                    break;
                }
            }
            let mut d = DMatrix::<Complex<f64>>::zeros(m, m);
            for i in 0..m {
                if occ[i] > 1e-14 {
                    let col = c_s.column(i);
                    d += (col * col.adjoint()) * Complex::new(occ[i], 0.0);
                }
            }
            return Ok((d, occ));
        }
        // Localize the core orbitals on absorbing_atom to handle homonuclear symmetry breaking!
        let (excluded, u_loc, _, _) = localize_core_orbitals(c_s, e_s, core_ao, m, false)?;
        let core_occ = (1.0 - h_s / d_core as f64).max(0.0);
        // Remaining electrons go into the lowest non-core orbitals.
        let mut rem = if xch {
            n_target - core_occ * d_core as f64
        } else {
            (n_target - h_s) - core_occ * d_core as f64
        };
        let mut d = DMatrix::<Complex<f64>>::zeros(m, m);
        // Add localized core density on absorbing_atom
        for c in 0..d_core {
            let col = u_loc.column(c);
            d += (col * col.adjoint()) * Complex::new(core_occ, 0.0);
        }
        // For spectator core orbitals in `excluded` (e.g. the other N atom in N2), compute the
        // orthogonal complement of u_loc inside the manifold!
        let k_man = excluded.len();
        if k_man > d_core {
            // Project out u_loc from the manifold columns
            let mut u_man = DMatrix::<Complex<f64>>::zeros(m, k_man);
            for (j, &idx) in excluded.iter().enumerate() {
                u_man.set_column(j, &c_s.column(idx));
            }
            let p_loc = &u_loc * u_loc.adjoint();
            let p_man = &u_man * u_man.adjoint();
            let p_spec = p_man - p_loc;
            d += p_spec;
            rem -= (k_man - d_core) as f64;
        }
        // Fill non-excluded orbitals in ascending energy order
        for i in 0..m {
            if excluded.contains(&i) {
                occ[i] = core_occ;
                continue;
            }
            if rem <= 1e-12 {
                break;
            }
            let take = rem.min(1.0);
            occ[i] = take;
            rem -= take;
            let col = c_s.column(i);
            d += (col * col.adjoint()) * Complex::new(take, 0.0);
        }
        Ok((d, occ))
    };

    let tol = scf.tolerance.max(1e-7);
    let max_iter = scf.max_iterations.clamp(40, 120);
    let mut history: Vec<(Vec<DMatrix<Complex<f64>>>, Vec<DMatrix<Complex<f64>>>)> = Vec::new();
    let mut prev_e = f64::MAX;
    let mut final_occs = vec![vec![0.0; m]; channels];

    for iter in 0..max_iter {
        integrals.context.check_cancelled()?;
        let mut d_f64 = Vec::with_capacity(channels);
        let mut d_r = Vec::with_capacity(channels);
        for s in 0..channels {
            let (ds, occs) = build_channel_density(&coeffs[s], &energies[s], n_elec_ch[s], hole_ch[s])?;
            final_occs[s] = occs;
            d_r.push(ds.map(|z| Complex::new(R::constant(z.re), R::constant(z.im))));
            d_f64.push(ds);
        }
        let (f_r, e_tot_r) = if let Some(name) = xc {
            integrals.kohn_sham_fock(name, &d_r)?
        } else {
            let eri_ref = eri.as_ref().unwrap();
            let mut focks = Vec::with_capacity(channels);
            let mut e_sum = R::ZERO;
            let spin_w = if restricted { R::constant(2.0) } else { R::ONE };
            let mut d_tot = d_r[0].clone();
            if restricted {
                d_tot *= Complex::new(R::constant(2.0), R::ZERO);
            } else {
                d_tot += &d_r[1];
            }
            let (j_mat, _) = crate::scf::jk(eri_ref, m, &d_tot);
            for s in 0..channels {
                let (_, k_mat) = crate::scf::jk(eri_ref, m, &d_r[s]);
                let f = &h_core + &j_mat - &k_mat;
                for a in 0..m {
                    for b in 0..m {
                        e_sum += spin_w
                            * R::constant(0.5)
                            * (d_r[s][(a, b)] * (h_core[(b, a)] + f[(b, a)])).re;
                    }
                }
                focks.push(f);
            }
            (focks, e_sum)
        };
        let f_f64: Vec<DMatrix<Complex<f64>>> = f_r
            .iter()
            .map(|f| {
                let raw = f.map(|z| Complex::new(z.re.report(), z.im.report()));
                (&raw + raw.adjoint()) * Complex::new(0.5, 0.0)
            })
            .collect();
        let e_tot = e_tot_r.report();

        let mut errs = Vec::with_capacity(channels);
        let mut max_res = 0.0f64;
        for s in 0..channels {
            let err = &f_f64[s] * &d_f64[s] - &d_f64[s] * &f_f64[s];
            for z in err.iter() {
                max_res = max_res.max(z.norm());
            }
            errs.push(err);
        }
        if iter > 2 && max_res < tol && (e_tot - prev_e).abs() < tol {
            break;
        }
        prev_e = e_tot;

        let next_f = if iter == 0 {
            f_f64
        } else {
            history.push((f_f64, errs));
            if history.len() > 8 {
                history.remove(0);
            }
            diis_channels(&history)
        };
        for s in 0..channels {
            let fh = (&next_f[s] + next_f[s].adjoint()) * Complex::new(0.5, 0.0);
            let (vals, vecs) = eigen(fh)?;
            energies[s] = vals;
            coeffs[s] = vecs;
        }
    }
    Ok((coeffs, energies, final_occs))
}

/// Compute all-electron molecular `NAO-AE` XAS / XANES spectrum (length gauge, with optional
/// MOM core-hole SCF, scaled-ZORA core energies, and spin-orbit $L_{2,3}$-edge splitting).
pub fn molecular_xas<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &MeanField<R>,
    request: &XasRequest,
) -> Result<XasResult> {
    let Some(engine) = integrals.atomic.as_ref() else {
        return Err(Error::Unsupported(
            "molecular XAS / XANES requires the all-electron NAO-AE basis (or a periodic PAW-LCAO box)".into(),
        ));
    };
    let numbers = integrals.geometry.numbers();
    let core_ao = core_shell_ao_indices(
        &integrals.basis,
        numbers,
        request.absorbing_atom,
        request.core_hole.subshell,
    )?;
    let pol = normalize_polarization(request.polarization)?;
    let atom_center = integrals.geometry.positions()[request.absorbing_atom];
    let pos_mats = position_integrals(integrals, atom_center)?;
    let r_mats: [DMatrix<Complex<f64>>; 3] = std::array::from_fn(|a| {
        pos_mats[a].map(|v| Complex::new(v.report(), 0.0))
    });

    let m = integrals.m();
    let spinor = state.method == SpinRep::Spinor;
    let element = element_symbol(numbers[request.absorbing_atom]).to_string();

    let (coeffs, energies, occs) = if request.core_hole.hole > 0.0 {
        if spinor {
            return Err(Error::Unsupported(
                "molecular NAO-AE spinor XAS currently supports ground-state ('gs'/'gs2p') SOC spectra; use collinear DFT for core-hole MOM SCF".into(),
            ));
        }
        let _pause = SymmetryPause::new(engine);
        run_collinear_core_hole_scf(
            integrals,
            state,
            &core_ao,
            request.core_hole.hole,
            request.core_hole.xch,
            &ScfOptions::default(),
        )?
    } else {
        let c: Vec<DMatrix<Complex<f64>>> = state
            .coefficients
            .iter()
            .map(|mat| mat.map(|z| Complex::new(z.re.report(), z.im.report())))
            .collect();
        let e: Vec<Vec<f64>> = state
            .energies
            .iter()
            .map(|row| row.iter().map(|v| v.report()).collect())
            .collect();
        let o: Vec<Vec<f64>> = state
            .occupations
            .iter()
            .map(|row| row.iter().map(|v| v.report()).collect())
            .collect();
        (c, e, o)
    };

    let channels = coeffs.len();
    let degeneracy = if !spinor && channels == 1 { 2.0 } else { 1.0 };
    let mut transitions = Vec::new();
    let mut core_energy_sum = 0.0;
    let mut core_energy_count = 0usize;
    let mut lumo_ha = f64::INFINITY;

    for s in 0..channels {
        let (excluded, u_core, core_e_raw, _) =
            localize_core_orbitals(&coeffs[s], &energies[s], &core_ao, m, spinor)?;
        let zora_core = scaled_zora_factors(integrals, &u_core, spinor);
        let zora_all = scaled_zora_factors(integrals, &coeffs[s], spinor);
        let core_e: Vec<f64> = core_e_raw
            .iter()
            .zip(&zora_core)
            .map(|(&e, &f)| e * f)
            .collect();
        for &ce in &core_e {
            core_energy_sum += ce;
            core_energy_count += 1;
        }

        // Precompute dipole matrix elements D_alpha[f, c] = <psi_f | r_alpha - R_a | phi_c>
        let n_states = coeffs[s].ncols();
        let d_core = u_core.ncols();
        let mut dip_fc: [DMatrix<Complex<f64>>; 3] =
            std::array::from_fn(|_| DMatrix::zeros(n_states, d_core));
        let blocks = if spinor { 2 } else { 1 };
        for ax in 0..3 {
            for blk in 0..blocks {
                let off = blk * m;
                let cf = coeffs[s].view((off, 0), (m, n_states));
                let cc = u_core.view((off, 0), (m, d_core));
                dip_fc[ax] += cf.adjoint() * &r_mats[ax] * cc;
            }
        }

        for f in 0..n_states {
            if excluded.contains(&f) {
                continue;
            }
            let unocc = (1.0 - occs[s][f]).max(0.0);
            if unocc < 1e-6 {
                continue;
            }
            let ef = energies[s][f] * zora_all[f];
            if ef < lumo_ha {
                lumo_ha = ef;
            }
            // Group core sublevels that are degenerate within 1e-3 Ha (keeps 2p_{1/2} and 2p_{3/2}
            // separate under SOC so both L2 and L3 edges appear cleanly!).
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for c in 0..d_core {
                if let Some(g) = groups
                    .iter_mut()
                    .find(|g| (core_e[g[0]] - core_e[c]).abs() < 1e-3)
                {
                    g.push(c);
                } else {
                    groups.push(vec![c]);
                }
            }
            for grp in groups {
                let ec = grp.iter().map(|&c| core_e[c]).sum::<f64>() / grp.len() as f64;
                let de = ef - ec;
                if de <= 0.0 {
                    continue;
                }
                let mut osc = [0.0; 3];
                let mut osc_pol = 0.0;
                for &c in &grp {
                    let amp = [dip_fc[0][(f, c)], dip_fc[1][(f, c)], dip_fc[2][(f, c)]];
                    for a in 0..3 {
                        osc[a] += amp[a].norm_sqr();
                    }
                    if let Some(e_vec) = pol {
                        let proj = amp[0] * e_vec[0] + amp[1] * e_vec[1] + amp[2] * e_vec[2];
                        osc_pol += proj.norm_sqr();
                    }
                }
                let pref = degeneracy * unocc;
                let ox = pref * osc[0];
                let oy = pref * osc[1];
                let oz = pref * osc[2];
                transitions.push(XasTransition {
                    spin: s,
                    k_index: 0,
                    band: f,
                    energy_ha: de,
                    unoccupied_weight: unocc,
                    osc_x: ox,
                    osc_y: oy,
                    osc_z: oz,
                    osc_iso: (ox + oy + oz) / 3.0,
                    osc_pol: pref * osc_pol,
                });
            }
        }
    }

    let core_energy_ha = if core_energy_count > 0 {
        core_energy_sum / core_energy_count as f64
    } else {
        0.0
    };
    Ok(assemble_xas_result(
        request,
        element,
        core_energy_ha,
        lumo_ha,
        transitions,
        Vec::new(),
        <R as mandacaru_math::Real>::PRECISION,
    ))
}
