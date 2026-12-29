//! Fractional-occupation (ensemble) references:
//! * Ground-state forces (RKS, UKS, spinor KS) vs central FD of Mermin free energy `F = E - T S`;
//! * Real-time propagation conserving norm and energy;
//! * Active-space energy selection vs MP2 refusal;
//! * Linear-response excitations (RKS TDA/Casida, UKS, spinor KS);
//! * Time-dependent Hartree-Fock of the ensemble route at integer occupations (grid basis).
use crate::{basis_specs, paw_molecular_support};
use mandacaru_math::{Context, Error, Geometry, LengthUnit, SpatialGrid};
use mandacaru_models::realtime::{Gauge, Kernel, Kick, Request as RtRequest};
use mandacaru_molecular::{
    double_factorized::Representation,
    excitations::{excitations, Approximation, Request as ExRequest, Spin},
    paw::Arrays,
    realtime::propagate,
    MolecularIntegrals, ScfOptions,
};
use paw_molecular_support::{analytic_shells, molecule, species};

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}

fn h2_at(ctx: &Context, half_bond: f64) -> MolecularIntegrals {
    let mut arrays = Arrays::new();
    let sp = species(ctx, &mut arrays);
    molecule(
        ctx,
        &[1, 1],
        &[[0., 0., -half_bond], [0., 0., half_bond]],
        10.0,
        0.5,
        (vec![sp], vec![0, 0], arrays),
        "dual",
        &analytic_shells(&[0, 1]),
    )
}

fn fd_free_energy_force<F>(ctx: &Context, half_bond: f64, eval: F) -> f64
where
    F: Fn(&MolecularIntegrals) -> f64,
{
    let h = 1e-4;
    let plus = h2_at(ctx, half_bond + h);
    let minus = h2_at(ctx, half_bond - h);
    (eval(&plus) - eval(&minus)) / (4. * h)
}

/// The forces of a smeared (ensemble) reference. **The one finite-difference check of the
/// ensemble force family** is the restricted `pbe` case; the unrestricted and spinor cases are
/// sanity checks (finite, nonzero, summing to zero over the atoms, and the unrestricted one equal
/// to the restricted).
#[test]
fn ensemble_forces_match_mermin_free_energy_fd() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let half_bond = 1.2;
    let base = h2_at(&ctx, half_bond);
    let opts = options();
    let width = 0.08;

    // 1. Restricted KS (PBE, Fermi-Dirac smearing)
    let rks = base
        .kohn_sham_smeared("pbe", [1, 1], false, &opts, "fermi-dirac", width)
        .unwrap();
    assert!(rks.converged && rks.is_ensemble());
    let g_rks = base.gradient(&rks).unwrap();
    let fd_rks = fd_free_energy_force(&ctx, half_bond, |mol| {
        let s = mol
            .kohn_sham_smeared("pbe", [1, 1], false, &opts, "fermi-dirac", width)
            .unwrap();
        s.total_free_energy(mol)
    });
    let err_rks = (g_rks.total.as_slice()[5] - fd_rks).abs();
    assert!(
        err_rks < 1e-6,
        "RKS ensemble force mismatch: analytic={} fd={} err={err_rks:.3e}",
        g_rks.total.as_slice()[5],
        fd_rks
    );

    // 2. Unrestricted KS (PBE, Fermi-Dirac smearing)
    let uks = base
        .kohn_sham_smeared("pbe", [1, 1], true, &opts, "fermi-dirac", width)
        .unwrap();
    assert!(uks.converged && uks.is_ensemble());
    // A sanity check, not a finite difference (the ensemble family's is the RKS case above): the
    // closed-shell unrestricted state is the restricted one, and its force on the hydrogen is
    // finite, not zero and equal and opposite to the other atom's.
    let g_uks = base.gradient(&uks).unwrap();
    let u = g_uks.total.as_slice();
    assert!(u.iter().all(|v| v.is_finite()) && u[5].abs() > 1e-3);
    assert!((u[2] + u[5]).abs() < 1e-4, "net force {:e}", u[2] + u[5]);
    let parity = (u[5] - g_rks.total.as_slice()[5]).abs();
    assert!(parity < 1e-7, "UKS against RKS ensemble force: {parity:e}");

    // 3. Spinor KS (LDA, Fermi-Dirac smearing)
    let spinor = base
        .spinor_kohn_sham_smeared("lda", 2, width, &opts)
        .unwrap();
    assert!(spinor.converged && spinor.is_ensemble());
    // A sanity check, not a finite difference (see the unrestricted case above).
    let g_sp = base.gradient(&spinor).unwrap();
    let s = g_sp.total.as_slice();
    assert!(s.iter().all(|v| v.is_finite()) && s[5].abs() > 1e-3);
    assert!((s[2] + s[5]).abs() < 1e-4, "net force {:e}", s[2] + s[5]);
}

#[test]
fn ensemble_realtime_conserves_norm_and_energy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = h2_at(&ctx, 1.2);
    let opts = options();
    let width = 0.08;

    let mut req = RtRequest::new([0., 0., 1.], 1e-3, 0.05, 10);
    req.kick = Kick::Density;
    req.gauge = Gauge::Length;
    req.kernel = Kernel::Adiabatic;

    let rks = base
        .kohn_sham_smeared("pbe", [1, 1], false, &opts, "fermi-dirac", width)
        .unwrap();
    assert!(rks.is_ensemble());
    let rt_rks = propagate(&base, &rks, &req).unwrap();
    assert!(
        rt_rks.worst_norm_error < 1e-10,
        "RKS norm error: {:.3e}",
        rt_rks.worst_norm_error
    );
    assert!(
        rt_rks.energy_drift < 1e-5,
        "RKS energy drift: {:.3e}",
        rt_rks.energy_drift
    );

    let spinor = base
        .spinor_kohn_sham_smeared("lda", 2, width, &opts)
        .unwrap();
    assert!(spinor.is_ensemble());
    let rt_sp = propagate(&base, &spinor, &req).unwrap();
    assert!(
        rt_sp.worst_norm_error < 1e-10,
        "Spinor norm error: {:.3e}",
        rt_sp.worst_norm_error
    );
    assert!(
        rt_sp.energy_drift < 1e-5,
        "Spinor energy drift: {:.3e}",
        rt_sp.energy_drift
    );
}

#[test]
fn ensemble_active_space_allows_energy_and_refuses_mp2() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = h2_at(&ctx, 1.2);
    let opts = options();
    let width = 0.08;

    let rks = base
        .kohn_sham_smeared("pbe", [1, 1], false, &opts, "fermi-dirac", width)
        .unwrap();
    assert!(rks.is_ensemble());
    let model = rks
        .active_model_with(&base, r#"{"method": "energy"}"#, Representation::Dense)
        .unwrap();
    assert_eq!(model.m, base.m());
    assert!(matches!(
        rks.active_model_with(&base, r#"{"method": "mp2"}"#, Representation::Dense),
        Err(Error::Unsupported(_))
    ));

    let spinor = base
        .spinor_kohn_sham_smeared("lda", 2, width, &opts)
        .unwrap();
    assert!(spinor.is_ensemble());
    let sp_model = spinor
        .active_model_with(&base, r#"{"method": "energy"}"#, Representation::Dense)
        .unwrap();
    assert_eq!(sp_model.m, base.m());
    assert!(matches!(
        spinor.active_model_with(&base, r#"{"method": "mp2"}"#, Representation::Dense),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn ensemble_linear_response_runs_across_references() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = h2_at(&ctx, 1.2);
    let opts = options();

    // 1. Fractional RKS (TDA and Casida)
    let rks = base
        .kohn_sham_smeared("pbe", [1, 1], false, &opts, "fermi-dirac", 0.08)
        .unwrap();
    assert!(rks.is_ensemble());
    let mut tda_req = ExRequest::new(1);
    tda_req.approximation = Approximation::TammDancoff;
    tda_req.spin = Some(Spin::Singlet);
    let tda = excitations(&base, &rks, &tda_req).unwrap();
    assert!(tda.energies[0] > 0. && tda.oscillator_strengths[0].is_finite());

    let mut cas_req = ExRequest::new(1);
    cas_req.approximation = Approximation::Casida;
    cas_req.spin = Some(Spin::Singlet);
    let cas = excitations(&base, &rks, &cas_req).unwrap();
    assert!(cas.energies[0] > 0. && cas.oscillator_strengths[0].is_finite());

    // 2. Fractional UKS
    let uks = base
        .kohn_sham_smeared("pbe", [1, 1], true, &opts, "fermi-dirac", 0.08)
        .unwrap();
    let uks_req = ExRequest::new(1);
    let uks_ex = excitations(&base, &uks, &uks_req).unwrap();
    assert!(uks_ex.energies[0] > 0.);

    // 3. Fractional Spinor KS
    let spinor = base
        .spinor_kohn_sham_smeared("lda", 2, 0.08, &opts)
        .unwrap();
    let sp_ex = excitations(&base, &spinor, &ExRequest::new(1)).unwrap();
    assert!(sp_ex.energies[0] > 0.);
}

/// An occupation of 0.999999 sends a reference down the ensemble route while its density (and
/// so the response) stays the integer one: Hartree-Fock on a grid basis must then give the
/// ordinary TD-HF roots, with the Coulomb term counted once.
#[test]
fn ensemble_hartree_fock_at_integer_occupations_is_ordinary_td_hf() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
        [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.35 / 0.529177210903; 3], false, false).unwrap();
    let base = MolecularIntegrals::new(
        &ctx,
        geometry,
        grid,
        basis_specs::GTO_MINIMAL,
        "spectral",
        None,
    )
    .unwrap();
    let mut state = base.mean_field("rhf", [1, 1], &options()).unwrap();
    assert!(state.converged && !state.is_ensemble());
    let ev = 27.211386245988;
    let mut ordinary = vec![];
    for spin in [Spin::Singlet, Spin::Triplet] {
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let mut request = ExRequest::new(1);
            request.spin = Some(spin);
            request.approximation = approximation;
            request.tolerance = 1e-9;
            let energy = excitations(&base, &state, &request).unwrap().energies[0];
            ordinary.push((request, energy));
        }
    }
    state.occupations[0][0] = 0.999999;
    assert!(state.is_ensemble());
    let mut worst: f64 = 0.;
    for (request, energy) in ordinary {
        let ensemble = excitations(&base, &state, &request).unwrap().energies[0];
        let difference = (ensemble - energy) * ev;
        println!(
            "{:?} {:?}: ordinary {:.8} eV, ensemble {:.8} eV, difference {difference:+.3e} eV",
            request.spin,
            request.approximation,
            energy * ev,
            ensemble * ev
        );
        worst = worst.max(difference.abs());
    }
    assert!(worst < 1e-8, "{worst:e} eV");
}
