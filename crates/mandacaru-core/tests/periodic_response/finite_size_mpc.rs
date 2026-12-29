//! Tests for Model Periodic Coulomb (MPC) finite-size correction (`periodic/finite_size/mpc.rs`).
//!
//! Validates:
//! - T3: The correction is the hole-energy difference plus the $v_M/2$ double-counting shift.
//! - T5: Hole trace relation $\sum_q (\Gamma_{pqrq} - D_{pr} D_{qq}) = -D_{pr}$.
//! - Input validation on non-finite, degenerate, or negative inputs.
//!
//! The Richardson gate of the $N = 1$ Gaussian (the raw sampled kernel fails the 1% gate of
//! $2\pi s^2 / \Omega$, the extrapolation meets it) is
//! `wigner_seitz::the_n1_gaussian_gate_is_met_by_richardson_and_failed_by_the_raw_kernel`.

use mandacaru_periodic::{finite_size::mpc_from_hole_energies, finite_size::verify_hole_trace};

#[test]
fn mpc_from_hole_energies_is_the_hole_difference_plus_the_madelung_shift() {
    // (hole_model, hole_periodic, vM, N_e, volume), in Hartree and Bohr^3.
    for (hole_model, hole_periodic, v_m, n_electrons, volume) in [
        (-0.3125_f64, -0.1875_f64, -0.28_f64, 1.0_f64, 1000.0_f64),
        (0.04, -0.015, -0.0875, 1.0, 2744.0),
        (-1.25, -0.5, -0.1, 8.0, 5832.0),
    ] {
        let res =
            mpc_from_hole_energies(hole_model, hole_periodic, v_m, n_electrons, 1, volume).unwrap();
        // The old correction keeps the double counting; the corrected one removes N_e v_M / 2.
        assert_eq!(res.raw_correction, hole_model - hole_periodic);
        assert_eq!(res.madelung_shift, -0.5 * n_electrons * v_m);
        assert!(
            (res.correction - (hole_model - hole_periodic - 0.5 * n_electrons * v_m)).abs() < 1e-14
        );
        assert_eq!(res.correction_per_cell(), res.correction);
        assert_eq!(res.corrected_energy_per_cell(-1.0), -1.0 + res.correction);
    }
    // Per primitive cell, the supercell total is divided by the number of cells.
    let supercell = mpc_from_hole_energies(-0.3_f64, -0.1, -0.28, 4.0, 4, 1000.0).unwrap();
    assert!((supercell.correction_per_cell() - supercell.correction / 4.).abs() < 1e-15);
}

#[test]
fn hole_trace_identity_t5() {
    // For an idempotent 1-RDM (D^2 = D) and HF 2-RDM Gamma_{pqrs} = D_{pr} D_{qs} - D_{ps} D_{qr}:
    // sum_q (Gamma_{pqrq} - D_{pr} D_{qq}) = - sum_q D_{pq} D_{qr} = -(D^2)_{pr} = -D_{pr}.
    let m = 2;
    let mut d = vec![0.0; m * m];
    d[0] = 1.0;
    d[m + 1] = 1.0;

    let mut gamma = vec![0.0; m * m * m * m];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let idx = ((p * m + q) * m + r) * m + s;
                    gamma[idx] = d[p * m + r] * d[q * m + s] - d[p * m + s] * d[q * m + r];
                }
            }
        }
    }

    let residual = verify_hole_trace(&gamma, &d, m).unwrap();
    assert!(
        residual < 1e-14,
        "hole trace identity residual: {residual:e} must be < 1e-14"
    );

    // If we perturb Gamma, trace identity fails
    gamma[0] += 0.01;
    let bad_residual = verify_hole_trace(&gamma, &d, m).unwrap();
    assert!(bad_residual > 1e-3);
}

#[test]
fn input_validation_and_errors() {
    assert!(mpc_from_hole_energies(f64::NAN, 0.0, -0.28, 1.0, 1, 1000.0).is_err());
    assert!(mpc_from_hole_energies(0.0, 0.0, f64::INFINITY, 1.0, 1, 1000.0).is_err());
    assert!(mpc_from_hole_energies(0.0, 0.0, -0.28, -1.0, 1, 1000.0).is_err());
    assert!(mpc_from_hole_energies(0.0, 0.0, -0.28, 1.0, 0, 1000.0).is_err());
    assert!(mpc_from_hole_energies(0.0, 0.0, -0.28, 1.0, 1, -10.0).is_err());
}
