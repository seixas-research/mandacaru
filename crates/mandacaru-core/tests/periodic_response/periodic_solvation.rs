//! Implicit solvation (SCCS) verification tests:
//! 1. H2O hydration energy (Delta G_solv) in implicit water vs. SCCS/experimental literature (~-6.3 kcal/mol)
//!    and force/stress guardrail verification.
//! 2. Optical solvatochromic shift and SHG hyperpolarizability enhancement in vacuum vs. water
//!    (`gs_only` vs `nonequilibrium`).
//! 3. Bulk solvent electrostatic potential plateau and HOMO/LUMO eigenvalue alignment.

use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::generate::core_hole::{generate_core_hole, CoreHole};
use mandacaru_periodic::{
    bloch_mesh::{MeshIndex, Sampler},
    electrochemistry::{solve_constant_potential, ElectrochemistryConfig, PotentialReference},
    gradient::scf::output_fields,
    optics::{
        dielectric::{dielectric, Kernel, Request as DielectricRequest},
        nlo::{shg, NloRequest},
    },
    setup::parse::{create_setup, AtomSpec, SetupInput},
    solvation::{ElectrolyteConfig, PbMode, SolventModel, SolventOpticalMode},
    solver::Options,
};
use nalgebra::Matrix3;
use std::sync::Arc;

const HA_TO_EV: f64 = 27.211_386_245_988;
const HA_TO_KCAL_MOL: f64 = 627.509_474_063_1;

fn h2o_setup_and_solve(
    ctx: &Context,
    solvent: Option<SolventModel>,
) -> (
    Arc<mandacaru_periodic::setup::PeriodicSetup>,
    Arc<mandacaru_periodic::Crystal>,
    Arc<mandacaru_periodic::PeriodicResult>,
) {
    let l = 12.0; // cubic box (Bohr)
    let lattice = Matrix3::new(l, 0.0, 0.0, 0.0, l, 0.0, 0.0, 0.0, l);
    let grid_shape = [20, 20, 20];

    // H2O geometry (O-H = 0.96 A = 1.814 Bohr, H-O-H = 104.5 deg)
    let r_oh = 1.814 / l;
    let half_angle = (104.5_f64 * 0.5).to_radians();
    let dx = r_oh * half_angle.sin();
    let dz = r_oh * half_angle.cos();

    let atoms = vec![
        AtomSpec {
            species: 0,
            symbol: "O".into(),
            fractional: [0.5, 0.5, 0.5],
            moment: 0.0,
        },
        AtomSpec {
            species: 1,
            symbol: "H".into(),
            fractional: [0.5 + dx, 0.5, 0.5 + dz],
            moment: 0.0,
        },
        AtomSpec {
            species: 1,
            symbol: "H".into(),
            fractional: [0.5 - dx, 0.5, 0.5 + dz],
            moment: 0.0,
        },
    ];

    let o_ds = Arc::new(
        generate_core_hole(
            ctx,
            "O",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("gs").unwrap(),
        )
        .unwrap()
        .dataset,
    );
    let h_ds = Arc::new(
        generate_core_hole(
            ctx,
            "H",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("gs").unwrap(),
        )
        .unwrap()
        .dataset,
    );

    let input = SetupInput {
        lattice,
        grid_shape,
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some(([1, 1, 1], true)),
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "DZP".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: None,
        hubbard_u: None,
        charge: None,
        recipes: None,
        projector_basis: "raw".into(),
    };
    let is_solvated = solvent.is_some();
    let setup = Arc::new(
        create_setup(ctx, input, vec![o_ds, h_ds])
            .unwrap()
            .with_solvent(solvent),
    );
    let crystal = Arc::new(setup.build(ctx).unwrap());
    let result = Arc::new(
        crystal
            .solve(&Options {
                tolerance: 1e-5,
                density_tolerance: 5e-3,
                width: 1e-4,
                max_iterations: 100,
                ..Options::default()
            })
            .unwrap(),
    );
    assert!(
        result.converged,
        "H2O SCF did not converge (solvated={is_solvated}, iters={}, last={:?})",
        result.history.len(),
        result
            .history
            .last()
            .map(|i| (i.free_energy, i.delta, i.residual))
    );
    (setup, crystal, result)
}

#[test]
fn h2o_hydration_energy_sccs_water() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, _, vac) = h2o_setup_and_solve(&ctx, None);
    let water = SolventModel::preset("water").unwrap();
    let (_, water_crystal, sol) = h2o_setup_and_solve(&ctx, Some(water));

    let solv_state = sol.solvation.as_ref().expect("solvation state missing");
    let txt = sol
        .solvation_txt(&water_crystal)
        .expect("solvation txt missing");
    assert!(txt.contains("[IMPLICIT SOLVATION]"));
    assert!(txt.contains("water"));

    let delta_g_ha = sol.energy - vac.energy;
    let delta_g_kcal = delta_g_ha * HA_TO_KCAL_MOL;
    let delta_g_ev = delta_g_ha * HA_TO_EV;

    println!(
        "H2O SCCS water: E_el={:.3} kcal/mol, E_cav={:.3} kcal/mol, DeltaG_solv={:.3} kcal/mol ({:.4} eV), S={:.2} bohr^2, PCG_iters={}",
        solv_state.e_electrostatic * HA_TO_KCAL_MOL,
        solv_state.e_cavitation * HA_TO_KCAL_MOL,
        delta_g_kcal,
        delta_g_ev,
        solv_state.surface_area,
        solv_state.gpe_iterations,
    );

    assert!(
        solv_state.e_electrostatic < 0.0,
        "electrostatic polarization energy must be stabilizing (< 0)"
    );
    assert!(
        solv_state.e_cavitation > 0.0,
        "cavitation energy must be positive (> 0)"
    );
    assert!(
        delta_g_kcal < -1.0 && delta_g_kcal > -30.0,
        "H2O hydration energy {delta_g_kcal:.3} kcal/mol outside physical SCCS range"
    );

    // Guardrail: analytical forces/stress must return Unsupported when solvent is active.
    let err = output_fields(&water_crystal, &sol.matrices, sol.moments.as_slice())
        .err()
        .expect("solvated forces/stress should be guarded");
    assert!(
        err.to_string().contains("implicit solvation"),
        "unexpected guardrail error message: {err}"
    );
}

#[test]
fn h2o_optical_solvatochromic_shift_and_shg_modes() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (vac_setup, vac_crystal, vac) = h2o_setup_and_solve(&ctx, None);
    let water = SolventModel::preset("water").unwrap();
    let (sol_setup, sol_crystal, sol) = h2o_setup_and_solve(&ctx, Some(water));

    let mesh = MeshIndex::new([1, 1, 1], [0.0; 3]).unwrap();
    let freqs: Vec<f64> = (1..=10).map(|i| (i as f64) * 0.05).collect();

    let vac_sampler = Sampler::new(&vac_crystal, &vac, &vac_setup).unwrap();
    let sol_sampler = Sampler::new(&sol_crystal, &sol, &sol_setup).unwrap();

    let eps_vac = dielectric(
        &vac_sampler,
        &mesh,
        &DielectricRequest::new(freqs.clone(), 0.01, Kernel::Independent),
    )
    .unwrap();

    let mut req_gs = DielectricRequest::new(freqs.clone(), 0.01, Kernel::Independent);
    req_gs.solvent_optical_mode = Some(SolventOpticalMode::GsOnly);
    let eps_gs = dielectric(&sol_sampler, &mesh, &req_gs).unwrap();

    let mut req_noneq = DielectricRequest::new(freqs, 0.01, Kernel::Independent);
    req_noneq.solvent_optical_mode = Some(SolventOpticalMode::Nonequilibrium);
    let eps_noneq = dielectric(&sol_sampler, &mesh, &req_noneq).unwrap();

    let iso_static = |t: [[f64; 3]; 3]| (t[0][0] + t[1][1] + t[2][2]) / 3.0;
    let eps0_vac = iso_static(eps_vac.static_tensor);
    let eps0_gs = iso_static(eps_gs.static_tensor);
    let eps0_noneq = iso_static(eps_noneq.static_tensor);

    // Static SHG chi^(2) along dipole axis z (zzz component)
    let mut shg_req_vac = NloRequest::new(vec![0.02], 0.005);
    shg_req_vac.reduce = false;
    let shg_vac = shg(&vac_sampler, &mesh, &shg_req_vac).unwrap();

    let mut shg_req_gs = NloRequest::new(vec![0.02], 0.005);
    shg_req_gs.reduce = false;
    shg_req_gs.solvent_optical_mode = Some(SolventOpticalMode::GsOnly);
    let shg_gs = shg(&sol_sampler, &mesh, &shg_req_gs).unwrap();

    let mut shg_req_noneq = NloRequest::new(vec![0.02], 0.005);
    shg_req_noneq.reduce = false;
    shg_req_noneq.solvent_optical_mode = Some(SolventOpticalMode::Nonequilibrium);
    let shg_noneq = shg(&sol_sampler, &mesh, &shg_req_noneq).unwrap();

    let zzz_vac = shg_vac.static_tensor_pm_per_v[2][2][2].abs();
    let zzz_gs = shg_gs.static_tensor_pm_per_v[2][2][2].abs();
    let zzz_noneq = shg_noneq.static_tensor_pm_per_v[2][2][2].abs();

    println!(
        "Optical static eps_iso: vac={eps0_vac:.5}, water(gs_only)={eps0_gs:.5}, water(noneq)={eps0_noneq:.5}"
    );
    println!(
        "SHG |chi^(2)_zzz(0)| (pm/V): vac={zzz_vac:.4}, water(gs_only)={zzz_gs:.4}, water(noneq)={zzz_noneq:.4}"
    );

    assert!(
        eps0_noneq > eps0_gs,
        "nonequilibrium Onsager local-field factor must enhance optical polarizability over gs_only"
    );
    assert!(
        zzz_noneq > zzz_gs,
        "nonequilibrium local-field factor f_cav^3 must enhance SHG chi^(2) over gs_only"
    );
    assert!(
        (zzz_gs - zzz_vac).abs() > 1e-4,
        "ground-state solvation must modify molecular SHG response"
    );
}

#[test]
fn bulk_solvent_potential_plateau_and_homo_lumo_alignment() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, _, vac) = h2o_setup_and_solve(&ctx, None);
    let water = SolventModel::preset("water").unwrap();
    let (_, _, sol) = h2o_setup_and_solve(&ctx, Some(water));

    let solv_state = sol.solvation.as_ref().unwrap();
    assert!(
        solv_state.bulk_potential_plateau.is_finite(),
        "bulk solvent electrostatic potential plateau must be finite"
    );

    // H2O has 8 valence electrons (4 occupied spatial orbitals in PAW O:2s2p + 2xH:1s).
    let homo_vac = vac.eigenvalues[0][3] * HA_TO_EV;
    let lumo_vac = vac.eigenvalues[0][4] * HA_TO_EV;
    let homo_sol = sol.eigenvalues[0][3] * HA_TO_EV;
    let lumo_sol = sol.eigenvalues[0][4] * HA_TO_EV;
    let gap_vac = lumo_vac - homo_vac;
    let gap_sol = lumo_sol - homo_sol;

    println!(
        "Bulk plateau={:.4} eV | HOMO vac={homo_vac:.3} eV -> water={homo_sol:.3} eV | gap vac={gap_vac:.3} eV -> water={gap_sol:.3} eV",
        solv_state.bulk_potential_plateau * HA_TO_EV
    );

    assert!(gap_vac > 2.0 && gap_sol > 2.0);
    assert!(
        (homo_sol - homo_vac).abs() > 1e-3,
        "implicit water must shift molecular orbital eigenvalues"
    );
}

#[test]
fn h2o_electrolyte_linear_vs_nonlinear_pb() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let el_lin = ElectrolyteConfig {
        concentration_m: 1.0,
        valence: 1.0,
        temperature_k: 298.15,
        pb_mode: PbMode::Linear,
        ion_exclusion_scale: 0.25,
    };
    let el_nl = ElectrolyteConfig {
        pb_mode: PbMode::Nonlinear,
        ..el_lin.clone()
    };
    let water_lin = SolventModel::preset("water")
        .unwrap()
        .with_electrolyte(el_lin);
    let water_nl = SolventModel::preset("water")
        .unwrap()
        .with_electrolyte(el_nl);

    let (_, c_lin, r_lin) = h2o_setup_and_solve(&ctx, Some(water_lin));
    let (_, c_nl, r_nl) = h2o_setup_and_solve(&ctx, Some(water_nl));

    let s_lin = r_lin.solvation.as_ref().unwrap();
    let s_nl = r_nl.solvation.as_ref().unwrap();
    let txt = r_nl.solvation_txt(&c_nl).unwrap();
    assert!(txt.contains("pb_mode=nonlinear"));
    assert!(txt.contains("lambda_D="));

    println!(
        "1.0 M PB H2O: LPB bulk={:.4e} eV, E_ion={:.4} kcal/mol | NLPB bulk={:.4e} eV, E_ion={:.4} kcal/mol",
        s_lin.bulk_potential_plateau * HA_TO_EV,
        s_lin.e_ionic * HA_TO_KCAL_MOL,
        s_nl.bulk_potential_plateau * HA_TO_EV,
        s_nl.e_ionic * HA_TO_KCAL_MOL,
    );
    assert!(s_lin.bulk_potential_plateau.abs() < 0.05);
    assert!(s_nl.bulk_potential_plateau.abs() < 0.05);
    assert!(s_lin.diffuse_ionic_charge.abs() < 0.05);
    let _ = c_lin;
}

#[test]
fn au111_slab_constant_potential_lpb_and_capacitance() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // 2-layer Au(111) 1x1 slab (a = 2.88 A = 5.442 Bohr, interlayer d = 2.35 A = 4.44 Bohr)
    // in c = 18.0 Bohr cell with 1.0 M aqueous 1:1 electrolyte.
    let a = 5.442;
    let c = 18.0;
    let lattice = Matrix3::new(
        a,
        0.5 * a,
        0.0,
        0.0,
        0.5 * 3.0_f64.sqrt() * a,
        0.0,
        0.0,
        0.0,
        c,
    );
    let dz = 4.44 / c;
    let atoms = vec![
        AtomSpec {
            species: 0,
            symbol: "Au".into(),
            fractional: [0.0, 0.0, 0.5 - 0.5 * dz],
            moment: 0.0,
        },
        AtomSpec {
            species: 0,
            symbol: "Au".into(),
            fractional: [1.0 / 3.0, 1.0 / 3.0, 0.5 + 0.5 * dz],
            moment: 0.0,
        },
    ];
    // The library's Au (generating the all-electron Au atom here costs more than the test).
    let au_ds = Arc::new(crate::setup_shells_support::dataset(&ctx, "pbe-sr", "Au"));
    let water_1m = SolventModel::preset("water")
        .unwrap()
        .with_electrolyte(ElectrolyteConfig::new(1.0));
    let input = SetupInput {
        lattice,
        grid_shape: [10, 10, 24],
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some(([2, 2, 1], true)),
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: None,
        hubbard_u: None,
        charge: None,
        recipes: None,
        projector_basis: "raw".into(),
    };
    let setup = Arc::new(
        create_setup(&ctx, input, vec![au_ds])
            .unwrap()
            .with_solvent(Some(water_1m)),
    );
    let crystal = Arc::new(setup.build(&ctx).unwrap());
    let opts = Options {
        tolerance: 1e-6,
        density_tolerance: 5e-4,
        width: 0.1 / HA_TO_EV,
        max_iterations: 80,
        ..Options::default()
    };

    // Neutral reference -> PZC
    let neutral = crystal.solve(&opts).unwrap();
    assert!(neutral.converged, "neutral Au(111) slab did not converge");
    let bulk0 = neutral.solvation.as_ref().unwrap().bulk_potential_plateau;
    let wf0_ev = (bulk0 - neutral.fermi) * HA_TO_EV;
    let pzc_she_v = wf0_ev - 4.44;
    println!("Au(111) 2-layer slab neutral: WF={wf0_ev:.3} eV, U_PZC={pzc_she_v:.3} V vs SHE");

    let cfg = ElectrochemistryConfig {
        potential_ref: PotentialReference::She,
        she_reference: 4.44,
        potential_tol: 0.02,
        max_outer_steps: 12,
        ..ElectrochemistryConfig::default()
    };
    let potentials = [pzc_she_v - 0.5, pzc_she_v, pzc_she_v + 0.5];
    // The neutral slab above is the reference of every constant-potential solve (the sweep
    // helper would solve it again).
    let gc_results: Vec<_> = potentials
        .iter()
        .map(|&u| {
            let cfg = ElectrochemistryConfig {
                target_potential: u,
                ..cfg.clone()
            };
            solve_constant_potential(&crystal, &opts, &cfg, Some(&neutral)).unwrap()
        })
        .collect();
    // Differential capacitance by central (one-sided at the ends) differences of the charge.
    let cd: Vec<f64> = (0..3usize)
        .map(|i| {
            let (i0, i1) = (i.saturating_sub(1), (i + 1).min(2));
            (gc_results[i1].surface_charge_uc_cm2 - gc_results[i0].surface_charge_uc_cm2)
                / (potentials[i1] - potentials[i0])
        })
        .collect();

    for (i, gc) in gc_results.iter().enumerate() {
        let q_ion = gc.result.solvation.as_ref().unwrap().diffuse_ionic_charge;
        let net_cell_charge = gc.excess_charge_e + q_ion;
        println!(
            "  U={:.3} V (conv={:.3} V): N_e={:.4}, q={:+.4} e ({:+.2} uC/cm^2), Q_ion={:+.4} e, net={:+.2e}, Omega={:.6} Ha, C_d={:.2} uF/cm^2",
            potentials[i],
            gc.potential_she_v,
            gc.converged_electrons,
            gc.excess_charge_e,
            gc.surface_charge_uc_cm2,
            q_ion,
            net_cell_charge,
            gc.grand_potential_ha,
            cd[i],
        );
        assert!(
            gc.converged,
            "GC-DFT did not converge at U={:.3} V",
            potentials[i]
        );
        assert!(
            (gc.potential_she_v - potentials[i]).abs() <= 0.025,
            "potential mismatch: got {:.4} vs target {:.4}",
            gc.potential_she_v,
            potentials[i]
        );
        assert!(
            net_cell_charge.abs() < 0.05,
            "electrode + PB electrolyte charge neutrality violated: net={net_cell_charge:.4}"
        );
    }

    // Verify concave-down Grand Potential parabola peaking at PZC and correct charge sign
    assert!(
        gc_results[0].excess_charge_e < -0.01,
        "U < U_PZC must accumulate electrons (q < 0)"
    );
    assert!(
        gc_results[2].excess_charge_e > 0.01,
        "U > U_PZC must deplete electrons (q > 0)"
    );
    // Verify concave-down curvature of Grand potential Omega(U) and correct charge sign
    let d2_omega = gc_results[0].grand_potential_ha + gc_results[2].grand_potential_ha
        - 2.0 * gc_results[1].grand_potential_ha;
    assert!(
        d2_omega < 0.0,
        "Grand potential Omega(U) must be concave-down (d2_omega={d2_omega:.6} Ha)"
    );
    assert!(
        cd[1] > 1.0 && cd[1] < 200.0,
        "differential capacitance C_d={:.2} uF/cm^2 outside physical EDL range",
        cd[1]
    );
}
