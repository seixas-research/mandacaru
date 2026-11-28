//! Molecular DFT+U linear-response U/J tests (`MP-6`, `MP-7`, and spinor smearing `U3`).
use crate::paw_molecular_support;

use mandacaru_math::Context;
use mandacaru_models::{hubbard::Form, hubbard_response::Kernel, hubbard_response::Probe};
use mandacaru_molecular::{
    hubbard_response::hubbard_response, hubbard_response::sum_over_states_chi0,
    hubbard_response::MolecularProbe, occupation::DEFAULT_WIDTH, paw::Arrays, MolecularIntegrals,
    ScfOptions,
};
use paw_molecular_support::{analytic_shells, dataset, molecule_with};
use serde_json::json;

const HARTREE_EV: f64 = 27.211_386_245_988;

fn cuh_with_hubbard(library: &str) -> (Context, MolecularIntegrals) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let cu_ds = dataset::read(&ctx, library, "Cu");
    let h_ds = dataset::read(&ctx, library, "H");
    let mut arrays = Arrays::new();
    let cu_sp = dataset::species(&ctx, &mut arrays, &cu_ds);
    let h_sp = dataset::species(&ctx, &mut arrays, &h_ds);
    let shells = analytic_shells(&[0, 1, 2]);
    let spec_str = json!({"Cu": {"l": "d", "U": 0.0}}).to_string();
    let extra = if library.ends_with("-fr") {
        vec![("hubbard", json!(spec_str)), ("spin_orbit", json!(true))]
    } else {
        vec![("hubbard", json!(spec_str))]
    };
    let integrals = molecule_with(
        &ctx,
        &[29, 1],
        &[[0.0, 0.0, -1.4], [0.0, 0.0, 1.4]],
        14.0,
        0.5,
        (vec![cu_sp, h_sp], vec![0, 1], arrays),
        "raw",
        &shells,
        &extra,
    );
    (ctx, integrals)
}

#[test]
fn closed_shell_and_unrestricted_molecular_hubbard_response_match_sos() {
    let (_ctx, integrals) = cuh_with_hubbard("lda-sr");
    let opts = ScfOptions::default();

    let ne = integrals.neutral_electrons();
    let n_pair = ne / 2;
    let rhf = integrals
        .kohn_sham("lda", [n_pair, n_pair], false, &opts)
        .unwrap();
    assert!(rhf.converged);
    let res = hubbard_response(&integrals, &rhf, "lda", &[0.05 / HARTREE_EV]).unwrap();
    assert_eq!(res.response.channels, 1);
    assert!(res.u_matrix[(0, 0)] > 0.0);
    let sos = sum_over_states_chi0(&integrals, &rhf, DEFAULT_WIDTH).unwrap();
    assert!(
        (sos[(0, 0)] - res.chi0[(0, 0)]).abs() < 1e-3,
        "molecular restricted chi0 SOS {} vs FD {}",
        sos[(0, 0)],
        res.chi0[(0, 0)]
    );
    let grouped = res
        .hubbard_u(Form::Dudarev, Kernel::SpinSummed, None, 0.1 / HARTREE_EV)
        .unwrap();
    assert_eq!(grouped[0].0.key, "Cu");

    // Open-shell CuH+ (unrestricted: 2 channels, j_response and u_cross present).
    let uhf = integrals
        .kohn_sham("lda", [n_pair, n_pair - 1], true, &opts)
        .unwrap();
    assert!(uhf.converged);
    let probe = MolecularProbe::new(&integrals, &uhf, "lda").unwrap();
    assert_eq!(probe.channels(), 2);
    let res_u = hubbard_response(&integrals, &uhf, "lda", &[0.05 / HARTREE_EV]).unwrap();
    assert_eq!(res_u.response.channels, 2);
    assert!(res_u.j_response.is_some());
    assert!(res_u.u_cross().is_some());
    assert!(res_u.u_charge[(0, 0)] > 0.0);
}

#[test]
fn spinor_molecular_smearing_and_hubbard_response_work_end_to_end() {
    let (_ctx, integrals) = cuh_with_hubbard("lda-fr");
    let opts = ScfOptions::default();
    let ne = integrals.neutral_electrons();
    let mf = integrals
        .spinor_kohn_sham_smeared("lda", ne, 0.01, &opts)
        .unwrap();
    assert!(mf.converged);
    assert_eq!(mf.smearing_width, Some(0.01));
    assert_eq!(mf.occupations.len(), 1);
    let res = hubbard_response(&integrals, &mf, "lda", &[0.05 / HARTREE_EV]).unwrap();
    assert_eq!(res.response.channels, 1);
    assert!(res.u_matrix[(0, 0)] > 0.0);
    let sos = sum_over_states_chi0(&integrals, &mf, 0.01).unwrap();
    assert!(
        (sos[(0, 0)] - res.chi0[(0, 0)]).abs() < 2e-3,
        "spinor molecular chi0 SOS {} vs FD {}",
        sos[(0, 0)],
        res.chi0[(0, 0)]
    );
}

/// A magnetic spinor molecule (CuH+ on the spin-orbit set, from a noncollinear start): two spin
/// channels per shell along the shell's own axis. The analytic chi0 of the reference
/// is the sum over its states, and the whole kernel is checked against an independent central
/// difference of the shell occupations, at another step than the response's, assembled here:
/// `F = chi0^-1 - chi^-1` and `J = (F_ud + F_du)/2 - (F_uu + F_dd)/2`, the sign and the size of
/// `j_response`.
#[test]
fn a_magnetic_spinor_molecule_has_its_chi0_and_j_response_from_finite_differences() {
    let (_ctx, integrals) = cuh_with_hubbard("lda-fr");
    let opts = ScfOptions::default();
    // A Fermi-Dirac filling is time-reversal symmetric (a half-filled Kramers pair has no moment), so
    // the magnetic state comes from the noncollinear start (integer occupations, the response
    // re-smears it at the default width), tilted off every axis so the spin-flip blocks of the shifts matter.
    let mf = integrals
        .spinor_kohn_sham_noncollinear("lda", 1, &[[0.36, 0.48, 0.8], [0.; 3]], None, &opts)
        .unwrap();
    assert!(mf.converged);
    let mut probe = MolecularProbe::new(&integrals, &mf, "lda").unwrap();
    assert_eq!(probe.channels(), 2, "the reference must be magnetic");
    let res = hubbard_response(&integrals, &mf, "lda", &[0.05 / HARTREE_EV]).unwrap();
    assert_eq!(res.response.channels, 2);
    let j = res.j_response.as_ref().expect("two channels give a J")[0];

    let sos = sum_over_states_chi0(&integrals, &mf, DEFAULT_WIDTH).unwrap();
    let miss = (&sos - &res.chi0).iter().fold(0f64, |m, v| m.max(v.abs()));
    eprintln!(
        "magnetic spinor chi0: SOS {sos:.6} vs FD {:.6}, miss {miss:.2e}",
        res.chi0
    );
    assert!(
        miss < 2e-3,
        "chi0 sum over states against the difference: {miss:e}"
    );

    let n = probe.shells() * probe.channels();
    let step = 0.02 / HARTREE_EV;
    let mut chi0 = nalgebra::DMatrix::<f64>::zeros(n, n);
    let mut chi = nalgebra::DMatrix::<f64>::zeros(n, n);
    for column in 0..n {
        let mut shifts = vec![0.; n];
        shifts[column] = step;
        let (frozen_up, scf_up) = (probe.frozen(&shifts).unwrap(), probe.scf(&shifts).unwrap());
        shifts[column] = -step;
        let (frozen_down, scf_down) = (probe.frozen(&shifts).unwrap(), probe.scf(&shifts).unwrap());
        for row in 0..n {
            chi0[(row, column)] = (frozen_up[row] - frozen_down[row]) / (2. * step);
            chi[(row, column)] = (scf_up[row] - scf_down[row]) / (2. * step);
        }
    }
    let kernel = chi0.clone().try_inverse().unwrap() - chi.clone().try_inverse().unwrap();
    let j_fd = 0.5 * (kernel[(0, 1)] + kernel[(1, 0)]) - 0.5 * (kernel[(0, 0)] + kernel[(1, 1)]);
    eprintln!(
        "magnetic spinor molecule: j_response {j:.6e} Ha, finite difference {j_fd:.6e} Ha (step {step:.3e})"
    );
    assert!(j.abs() > 1e-4, "J is too small to be tested: {j:e}");
    assert_eq!(j.signum(), j_fd.signum(), "the sign of J");
    assert!(
        (j - j_fd).abs() < 0.05 * j.abs(),
        "the size of J: {j:e} against {j_fd:e}"
    );
}
