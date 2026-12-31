//! Unified-Hamiltonian SCF solver for Perdew–Zunger SIC (PZ-SIC) on `NAO` (RKS and UKS).
//!
//! At each outer SCF iteration:
//! 1. Build the standard Kohn–Sham Hamiltonian `h_KS^s` and DFT energy `E_DFT` from the current
//!    spin density matrices `D_s = C_loc^s (C_loc^s)^T`.
//! 2. Optimize the unitary rotation within each occupied subspace (Pederson localization equations)
//!    to obtain localized orbitals `C_loc^s` and orbital-dependent SIC potentials `V_{i,s}^{SIC}`.
//! 3. Construct the Hermitian Unified SIC Hamiltonian `F_eff^s`:
//!    `F_eff^s = P_s (H_oo^s) P_s + (Q_s R^s + (R^s)^T Q_s) + Q_s h_KS^s Q_s`
//!    where `R^s = sum_i (h_KS^s + V_{i,s}^{SIC}) |phi_{i,s}><phi_{i,s}|` enforces exact
//!    occupied–virtual stationarity (`Q_s F_eff^s P_s = 0`), and
//!    `(H_oo^s)_{ij} = 1/2 (lambda_{ij}^s + lambda_{ji}^s)` with Lagrange multiplier matrix
//!    `lambda_{ij}^s = <phi_{i,s} | h_KS^s + V_{j,s}^{SIC} | phi_{j,s}>` yields canonical SIC
//!    occupied eigenvalues (Koopmans-like IPs).
//! 4. Extrapolate `F_eff^s` via Pulay DIIS using the exact commutator error `[F_eff^s, P_s]`,
//!    diagonalize to update the occupied subspace, and polar-align the previous localized orbitals
//!    onto the new subspace for smooth inner-loop warm starts.
use super::{
    flosic::{optimize_fods, seed_fods},
    orbital::{evaluate_spin_sic, iso_orbital_indicator, pederson_residual, SpinSicEval},
    pederson::{initial_localize, optimize_pederson, reorthonormalize},
    LsicMode, SicMethod, SicOptions, SicReport,
};
use crate::{
    atom_centered::{kohn_sham, Engine},
    scf::{Diis, Iteration, MeanField, ScfOptions},
    MolecularIntegrals,
};
use mandacaru_math::{linalg::real_eigen, Result};
use mandacaru_models::{spin::SpinRep, term::EnergySlot};
use nalgebra::DMatrix;
use num_complex::Complex;

type CMatrix = DMatrix<Complex<f64>>;

/// Polar-align `c_prev` (`m x n_occ`) onto the new occupied subspace `c_new` (`m x n_occ`) by
/// computing `U = U_s V_s^T` from the SVD of `M = c_new^T c_prev` and returning `c_new U`.
/// This preserves localized orbital identity smoothly across outer SCF steps.
fn polar_align(c_new: &DMatrix<f64>, c_prev: &DMatrix<f64>) -> DMatrix<f64> {
    let n = c_new.ncols();
    if n <= 1 {
        if n == 1 && c_new.column(0).dot(&c_prev.column(0)) < 0.0 {
            return -c_new;
        }
        return c_new.clone();
    }
    let overlap = c_new.transpose() * c_prev;
    let svd = overlap.svd(true, true);
    if let (Some(u), Some(v_t)) = (svd.u, svd.v_t) {
        c_new * (u * v_t)
    } else {
        c_new.clone()
    }
}

/// Build the Hermitian Unified SIC Hamiltonian `F_eff` (`m x m`), the symmetrized Lagrange
/// multiplier matrix `lambda_sym` (`n_occ x n_occ`), and the exact occupied–virtual residual
/// `||Q F_eff P||_max` for one spin channel.
fn build_unified_fock(
    h_ks: &DMatrix<f64>,
    c_loc: &DMatrix<f64>,
    sic_eval: &SpinSicEval,
) -> (DMatrix<f64>, DMatrix<f64>, f64) {
    let m = h_ks.nrows();
    let n_occ = c_loc.ncols();
    if n_occ == 0 {
        return (h_ks.clone(), DMatrix::zeros(0, 0), 0.0);
    }
    let p = c_loc * c_loc.transpose();
    let q = DMatrix::<f64>::identity(m, m) - &p;

    // `h_phi[:, i] = (h_KS + V_i^{SIC}) |phi_i>` (`m x n_occ`).
    let mut h_phi = DMatrix::<f64>::zeros(m, n_occ);
    for i in 0..n_occ {
        let col = (h_ks + &sic_eval.potentials[i]) * c_loc.column(i);
        h_phi.set_column(i, &col);
    }

    // Lagrange multiplier matrix `lambda_{ij} = <phi_i | h_KS + V_j^{SIC} | phi_j>`
    // = `(c_loc^T * h_phi)_{ij}`.
    let lambda = c_loc.transpose() * &h_phi;
    let lambda_sym = DMatrix::from_fn(n_occ, n_occ, |i, j| 0.5 * (lambda[(i, j)] + lambda[(j, i)]));

    // Occupied–occupied block `P F_eff P = C_loc lambda_sym C_loc^T`.
    let f_oo = c_loc * &lambda_sym * c_loc.transpose();

    // Occupied–virtual block `Q F_eff P = Q h_phi C_loc^T`.
    let q_h_phi = &q * &h_phi;
    let f_vo = &q_h_phi * c_loc.transpose();
    let ov_residual = f_vo.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    // Virtual–virtual block `Q h_KS Q`.
    let f_vv = &q * h_ks * &q;

    let f_raw = f_oo + &f_vo + f_vo.transpose() + f_vv;
    let f_eff = DMatrix::from_fn(m, m, |a, b| 0.5 * (f_raw[(a, b)] + f_raw[(b, a)]));
    (f_eff, lambda_sym, ov_residual)
}

/// Real symmetric eigendecomposition returning `(eigenvalues, eigenvectors)` sorted ascending.
fn symmetric_eigh(mat: &DMatrix<f64>) -> Result<(Vec<f64>, DMatrix<f64>)> {
    let m = mat.nrows();
    let sym = DMatrix::from_fn(m, m, |a, b| 0.5 * (mat[(a, b)] + mat[(b, a)]));
    real_eigen(sym)
}

/// Solve self-consistent Perdew–Zunger SIC (PZ-SIC) on an `NAO` molecular system (RKS or UKS),
/// starting from a converged Kohn–Sham `MeanField<f64>` reference.
pub fn solve_pz_sic(
    integrals: &MolecularIntegrals<f64>,
    functional: &str,
    ks_state: MeanField<f64>,
    options: &SicOptions,
    scf_options: &ScfOptions,
) -> Result<MeanField<f64>> {
    let engine: &Engine<f64> = integrals.atomic.as_ref().ok_or_else(|| {
        mandacaru_math::Error::Unsupported(
            "Self-Interaction Correction (SIC) is implemented for the all-electron NAO basis only"
                .into(),
        )
    })?;
    let def = mandacaru_models::functional(functional)?;
    if def.screened_exchange.is_some() || def.nonlocal_b.is_some() {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "SIC is supported for semilocal functionals (LDA, GGA, meta-GGA); '{functional}' has exact exchange or nonlocal correlation"
        )));
    }
    if ks_state.method == SpinRep::Spinor {
        return Err(mandacaru_math::Error::Unsupported(
            "SIC is implemented for collinear RKS and UKS states (not spinor GHF)".into(),
        ));
    }

    // Disable point-group grid wedge during orbital-dependent SIC because localized orbitals
    // generically break molecular point-group symmetry.
    let prev_group = engine.group_enabled();
    engine.set_group_enabled(false);
    let result = solve_pz_sic_inner(
        integrals,
        engine,
        functional,
        ks_state,
        options,
        scf_options,
    );
    engine.set_group_enabled(prev_group);
    result
}

fn solve_pz_sic_inner(
    integrals: &MolecularIntegrals<f64>,
    engine: &Engine<f64>,
    functional: &str,
    mut state: MeanField<f64>,
    options: &SicOptions,
    scf_options: &ScfOptions,
) -> Result<MeanField<f64>> {
    let m = integrals.m();
    let restricted = state.method == SpinRep::Restricted;
    let channels = if restricted { 1 } else { 2 };
    let spin_weight = if restricted { 2.0 } else { 1.0 };
    let n_occ: Vec<usize> = if restricted {
        vec![state.particles[0]]
    } else {
        vec![state.particles[0], state.particles[1]]
    };

    let h_core = integrals.kohn_sham_core();
    let l = &integrals.lowdin;

    // Extract initial occupied canonical orbitals and initialize either localized orbitals (PZ)
    // or Fermi Orbital Descriptors + FLOs (FLO-SIC).
    let is_flo = options.method == SicMethod::Flo;
    let use_fire_only = options.fod_optimizer == "fire";
    let mut c_occ_subspace: Vec<DMatrix<f64>> = Vec::with_capacity(channels);
    let mut c_loc: Vec<DMatrix<f64>> = Vec::with_capacity(channels);
    let mut fods: Vec<Vec<[f64; 3]>> = Vec::with_capacity(channels);
    for s in 0..channels {
        let n = n_occ[s];
        let c_occ = DMatrix::from_fn(m, n, |a, i| state.coefficients[s][(a, i)].re);
        if is_flo {
            let spin_fods = match &options.fods {
                Some(provided) if s < provided.len() => provided[s].clone(),
                Some(provided) if provided.len() == 1 => provided[0].clone(),
                _ => seed_fods(integrals, engine, &c_occ)?,
            };
            let flo0 = super::flosic::build_flos(&integrals.basis, l, &c_occ, &spin_fods)?;
            c_loc.push(flo0.c_flo);
            fods.push(spin_fods);
        } else {
            let loc = initial_localize(integrals, engine, &c_occ, &options.localization)?;
            c_loc.push(loc);
        }
        c_occ_subspace.push(c_occ);
    }

    let max_outer = options.max_scf_iterations.max(1);
    let scf_tol = options.scf_tolerance.min(scf_options.tolerance.max(1e-10));
    let mut diis = Diis::<f64>::new();
    let mut prev_fock: Option<Vec<DMatrix<f64>>> = None;
    let mut prev_energy: Option<f64> = None;
    let mut history: Vec<Iteration<f64>> = Vec::with_capacity(max_outer);
    let mut total_inner_iters = 0usize;

    let mut last_e_dft = 0.0_f64;
    let mut last_e_sic = 0.0_f64;
    let mut last_e_hartree = 0.0_f64;
    let mut last_e_xc = 0.0_f64;
    let mut last_pederson_res = 0.0_f64;
    let mut last_fod_grad = 0.0_f64;
    let mut last_ov_res = 0.0_f64;
    let mut last_lsic_mean_z: Option<f64> = None;
    let mut last_ks_focks: Vec<DMatrix<f64>> = vec![];
    let mut last_evals: Vec<SpinSicEval> = vec![];
    let mut last_f_eff: Vec<DMatrix<f64>> = vec![];
    let mut converged = false;
    let lsic_in_scf = options.lsic && options.lsic_mode == LsicMode::Scf;

    for iter in 1..=max_outer {
        integrals.context.check_cancelled()?;

        // 1. Build current spin densities `D_s = C_loc^s (C_loc^s)^T` (complex form for kohn_sham).
        let densities: Vec<CMatrix> = c_loc
            .iter()
            .map(|c| {
                let d_re = c * c.transpose();
                d_re.map(|v| Complex::new(v, 0.0))
            })
            .collect();

        // 2. Evaluate standard KS Fock matrices and DFT electronic energy.
        let (ks_focks_c, energies) =
            kohn_sham::evaluate(integrals, &h_core, &densities, functional, None)?;
        let e_one = energies.get(EnergySlot::OneBody).unwrap_or(0.0);
        let e_h = energies.get(EnergySlot::Hartree).unwrap_or(0.0);
        let e_xc = energies.get(EnergySlot::Xc).unwrap_or(0.0);
        let e_dft = e_one + e_h + e_xc;

        // 3. Optimize localized orbitals (Pederson unitary rotations for PZ-SIC, or FOD positions
        //    for FLO-SIC) inside the current occupied subspace.
        let z_scf: Option<Vec<Vec<f64>>> = if lsic_in_scf {
            let mut z_all = Vec::with_capacity(channels);
            let mut mean_sum = 0.0_f64;
            let mut elec_sum = 0.0_f64;
            for s in 0..channels {
                let (zg, mz) = iso_orbital_indicator(engine, l, &c_loc[s], options.lsic_power);
                let n_s = n_occ[s] as f64;
                mean_sum += n_s * mz;
                elec_sum += n_s;
                z_all.push(zg);
            }
            last_lsic_mean_z = Some(if elec_sum > 0.0 {
                mean_sum / elec_sum
            } else {
                1.0
            });
            Some(z_all)
        } else {
            None
        };
        let mut evals = Vec::with_capacity(channels);
        let mut ped_res = 0.0_f64;
        let mut fod_res = 0.0_f64;
        if is_flo {
            let inner_fod_tol = if iter == 1 {
                options.fod_tolerance
            } else {
                options.fod_tolerance.max((last_ov_res * 0.2).min(5e-3))
            };
            for s in 0..channels {
                let z_ref = z_scf.as_ref().map(|z| z[s].as_slice());
                let opt = optimize_fods(
                    &integrals.basis,
                    engine,
                    l,
                    functional,
                    &c_occ_subspace[s],
                    &fods[s],
                    options.scale,
                    z_ref,
                    inner_fod_tol,
                    options.max_inner_iterations,
                    use_fire_only,
                )?;
                fods[s] = opt.fods;
                c_loc[s] = opt.c_flo;
                total_inner_iters += opt.iterations;
                ped_res = ped_res.max(opt.pederson_residual);
                fod_res = fod_res.max(opt.max_fod_grad);
                evals.push(opt.eval);
            }
        } else {
            let inner_tol = if iter == 1 {
                options.pederson_tolerance
            } else {
                // Tighten inner tolerance progressively as outer SCF converges.
                (options.pederson_tolerance).max((last_ov_res * 0.1).min(1e-4))
            };
            for s in 0..channels {
                let z_ref = z_scf.as_ref().map(|z| z[s].as_slice());
                let ped = optimize_pederson(
                    engine,
                    l,
                    functional,
                    &c_loc[s],
                    options.scale,
                    z_ref,
                    inner_tol,
                    options.max_inner_iterations,
                )?;
                c_loc[s] = ped.c_loc;
                total_inner_iters += ped.iterations;
                ped_res = ped_res.max(ped.residual);
                evals.push(ped.eval);
            }
        }

        let e_sic: f64 = spin_weight * evals.iter().map(|ev| ev.total_sic_energy).sum::<f64>();
        let e_tot = e_dft + e_sic;

        // 4. Assemble Unified SIC Fock matrices and compute exact occupied–virtual residual.
        let mut f_effs = Vec::with_capacity(channels);
        let mut ks_real = Vec::with_capacity(channels);
        let mut errs_c = Vec::with_capacity(channels);
        let mut ov_res = 0.0_f64;
        for s in 0..channels {
            let h_ks = ks_focks_c[s].map(|c| c.re);
            let (f_eff, _lambda_sym, ov_r) = build_unified_fock(&h_ks, &c_loc[s], &evals[s]);
            ov_res = ov_res.max(ov_r);
            // Exact commutator error `[F_eff, P]` for Pulay DIIS.
            let p = &c_loc[s] * c_loc[s].transpose();
            let comm = &f_eff * &p - &p * &f_eff;
            errs_c.push(comm.map(|v| Complex::new(v, 0.0)));
            ks_real.push(h_ks);
            f_effs.push(f_eff);
        }

        let inner_metric = if is_flo { fod_res } else { ped_res };
        let inner_target = if is_flo {
            options.fod_tolerance
        } else {
            options.pederson_tolerance
        };
        let delta_e = prev_energy.map(|e_old| e_tot - e_old);
        history.push(Iteration {
            iteration: iter,
            energy: e_tot,
            delta: delta_e,
            residual: ov_res.max(inner_metric),
        });

        last_e_dft = e_dft;
        last_e_sic = e_sic;
        last_e_hartree = e_h;
        last_e_xc = e_xc;
        last_pederson_res = ped_res;
        last_fod_grad = fod_res;
        last_ov_res = ov_res;
        last_ks_focks = ks_real;
        last_evals = evals;
        last_f_eff = f_effs.clone();

        // Check outer + inner convergence.
        let energy_ok = delta_e.is_some_and(|de| de.abs() < scf_tol);
        if ov_res <= scf_tol.max(1e-7)
            && inner_metric <= inner_target
            && (energy_ok || iter == 1 && ov_res < 1e-10)
        {
            converged = true;
            break;
        }
        // Final polish if outer occ-virt is converged but inner step used adaptive tolerance.
        if ov_res <= scf_tol.max(1e-7) && inner_metric > inner_target {
            let mut ped_max = 0.0_f64;
            let mut fod_max = 0.0_f64;
            for s in 0..channels {
                let z_ref = z_scf.as_ref().map(|z| z[s].as_slice());
                if is_flo {
                    let opt = optimize_fods(
                        &integrals.basis,
                        engine,
                        l,
                        functional,
                        &c_occ_subspace[s],
                        &fods[s],
                        options.scale,
                        z_ref,
                        options.fod_tolerance,
                        options.max_inner_iterations,
                        use_fire_only,
                    )?;
                    fods[s] = opt.fods;
                    c_loc[s] = opt.c_flo;
                    total_inner_iters += opt.iterations;
                    ped_max = ped_max.max(opt.pederson_residual);
                    fod_max = fod_max.max(opt.max_fod_grad);
                    last_evals[s] = opt.eval;
                } else {
                    let ped = optimize_pederson(
                        engine,
                        l,
                        functional,
                        &c_loc[s],
                        options.scale,
                        z_ref,
                        options.pederson_tolerance,
                        options.max_inner_iterations,
                    )?;
                    c_loc[s] = ped.c_loc;
                    total_inner_iters += ped.iterations;
                    ped_max = ped_max.max(ped.residual);
                    last_evals[s] = ped.eval;
                }
            }
            last_e_sic = spin_weight * last_evals.iter().map(|ev| ev.total_sic_energy).sum::<f64>();
            last_pederson_res = ped_max;
            last_fod_grad = fod_max;
            let mut ov_check = 0.0_f64;
            for s in 0..channels {
                let h_ks = ks_focks_c[s].map(|c| c.re);
                let (f_eff, _, ov_r) = build_unified_fock(&h_ks, &c_loc[s], &last_evals[s]);
                ov_check = ov_check.max(ov_r);
                last_f_eff[s] = f_eff;
            }
            last_ov_res = ov_check;
            let polished_metric = if is_flo { fod_max } else { ped_max };
            if ov_check <= scf_tol.max(1e-7) && polished_metric <= inner_target {
                converged = true;
                if let Some(last) = history.last_mut() {
                    last.energy = last_e_dft + last_e_sic;
                    last.residual = ov_check.max(polished_metric);
                }
                break;
            }
        }

        // 5. Extrapolate Unified Fock matrix (DIIS when enabled, with gentle damping fallback if
        //    energy jumps upward).
        let energy_rose = delta_e.is_some_and(|de| de > 1e-4);
        let f_step: Vec<DMatrix<f64>> = if options.diis && !energy_rose {
            let f_c: Vec<CMatrix> = f_effs
                .iter()
                .map(|f| f.map(|v| Complex::new(v, 0.0)))
                .collect();
            let extrap = diis.mix(&f_c, errs_c);
            extrap.into_iter().map(|f| f.map(|c| c.re)).collect()
        } else {
            if energy_rose {
                diis = Diis::new();
            }
            match &prev_fock {
                Some(old) => f_effs
                    .iter()
                    .zip(old)
                    .map(|(f_new, f_old)| f_new * 0.5 + f_old * 0.5)
                    .collect(),
                None => f_effs.clone(),
            }
        };
        prev_fock = Some(f_effs);
        prev_energy = Some(e_tot);

        // 6. Diagonalize Unified Fock matrix and update the occupied subspace (rebuilding FLOs
        //    directly from the FODs for FLO-SIC, or polar-aligning for PZ-SIC).
        for s in 0..channels {
            let n = n_occ[s];
            if n == 0 {
                continue;
            }
            let (_eigs, vecs) = symmetric_eigh(&f_step[s])?;
            let c_occ_new = vecs.columns(0, n).into_owned();
            c_occ_subspace[s] = c_occ_new.clone();
            if is_flo {
                if let Ok(flo_new) =
                    super::flosic::build_flos(&integrals.basis, l, &c_occ_new, &fods[s])
                {
                    c_loc[s] = flo_new.c_flo;
                } else {
                    fods[s] = seed_fods(integrals, engine, &c_occ_new)?;
                    c_loc[s] =
                        super::flosic::build_flos(&integrals.basis, l, &c_occ_new, &fods[s])?.c_flo;
                }
            } else {
                c_loc[s] = reorthonormalize(&polar_align(&c_occ_new, &c_loc[s]))?;
            }
        }
    }

    // Post-SCF Local SIC (LSIC, Zope et al. 2019): evaluate pointwise iso-orbital scaling
    // `z_sigma(r)^power = (tau_W / tau)^power` on the converged FLO-SIC / PZ-SIC density and
    // localized orbitals, updating both the LSIC energy and the canonical LSIC eigenvalues.
    if options.lsic && options.lsic_mode == LsicMode::PostScf {
        let mut mean_sum = 0.0_f64;
        let mut elec_sum = 0.0_f64;
        for s in 0..channels {
            let (z_grid, mz) = iso_orbital_indicator(engine, l, &c_loc[s], options.lsic_power);
            let n_s = n_occ[s] as f64;
            mean_sum += n_s * mz;
            elec_sum += n_s;
            let lsic_eval = evaluate_spin_sic(
                engine,
                l,
                functional,
                &c_loc[s],
                options.scale,
                Some(&z_grid),
            )?;
            let (f_eff, _, _) = build_unified_fock(&last_ks_focks[s], &c_loc[s], &lsic_eval);
            last_evals[s] = lsic_eval;
            last_f_eff[s] = f_eff;
        }
        last_e_sic = spin_weight * last_evals.iter().map(|ev| ev.total_sic_energy).sum::<f64>();
        last_lsic_mean_z = Some(if elec_sum > 0.0 {
            mean_sum / elec_sum
        } else {
            1.0
        });
    }

    // Final canonicalization: diagonalize converged Unified Fock matrices so `state.energies`
    // carries exact canonical SIC occupied eigenvalues (eigenvalues of symmetrized Lagrange
    // multiplier matrix `lambda`) and KS virtual eigenvalues!
    let mut final_energies: Vec<Vec<f64>> = Vec::with_capacity(channels);
    let mut final_coeffs: Vec<CMatrix> = Vec::with_capacity(channels);
    let mut final_densities: Vec<CMatrix> = Vec::with_capacity(channels);
    let mut homo_ha = f64::NEG_INFINITY;
    let mut lumo_ha = f64::INFINITY;

    for s in 0..channels {
        let n = n_occ[s];
        let (eigs, vecs) = symmetric_eigh(&last_f_eff[s])?;
        if n > 0 {
            homo_ha = homo_ha.max(eigs[n - 1]);
        }
        if n < m {
            lumo_ha = lumo_ha.min(eigs[n]);
        }
        let d_re = &c_loc[s] * c_loc[s].transpose();
        final_energies.push(eigs);
        final_coeffs.push(vecs.map(|v| Complex::new(v, 0.0)));
        final_densities.push(d_re.map(|v| Complex::new(v, 0.0)));
    }

    // Final verification of Pederson residual directly from final `last_evals`.
    let final_ped = last_evals
        .iter()
        .map(|ev| pederson_residual(&ev.sic_overlap_matrix))
        .fold(0.0_f64, f64::max);
    let orbital_sic_ha: Vec<Vec<f64>> = last_evals
        .iter()
        .map(|ev| ev.orbital_sic_energies.clone())
        .collect();

    let total_electronic = last_e_dft + last_e_sic;
    state.electronic_energy = total_electronic;
    state.reference_energy = total_electronic;
    state.converged = converged;
    state.iterations = history;
    state.energies = final_energies;
    state.coefficients = final_coeffs;
    state.densities = final_densities;
    state.hartree_energy = last_e_hartree;
    state.xc_energy = last_e_xc;
    state.grid_wedge = None;
    state.sic = Some(SicReport {
        method: options.method.name().to_string(),
        scale: options.scale,
        lsic: options.lsic,
        lsic_mode: if options.lsic {
            options.lsic_mode.name().to_string()
        } else {
            "off".to_string()
        },
        lsic_power: options.lsic_power,
        lsic_mean_z: last_lsic_mean_z,
        dft_energy_ha: last_e_dft,
        sic_energy_ha: last_e_sic,
        total_electronic_energy_ha: total_electronic,
        pederson_residual: final_ped.max(last_pederson_res),
        fod_gradient_norm: is_flo.then_some(last_fod_grad),
        fods_bohr: is_flo.then_some(fods),
        ov_residual: last_ov_res,
        scf_iterations: state.iterations.len(),
        inner_iterations: total_inner_iters,
        converged,
        orbital_sic_energies_ha: orbital_sic_ha,
        homo_ha: if homo_ha.is_finite() {
            Some(homo_ha)
        } else {
            None
        },
        lumo_ha: if lumo_ha.is_finite() {
            Some(lumo_ha)
        } else {
            None
        },
    });

    // Keep consistent model orbitals for downstream consumers.
    if let Some(c0) = state.coefficients.first() {
        state.model_orbitals = c0.clone();
    }
    Ok(state)
}
