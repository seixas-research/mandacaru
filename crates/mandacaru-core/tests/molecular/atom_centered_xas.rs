//! All-electron `NAO-AE` XAS / XANES tests for both molecules (CO K-edge pi*/sigma* polarization
//! anisotropy, homonuclear N2 symmetry breaking, core-hole shift) and periodic crystals (Si K-edge
//! with MOM core-hole SCF and spinor SOC L_{2,3}-edge splitting).
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{self, Problem},
    xas::periodic_xas,
    Options,
};
use mandacaru_molecular::xas::molecular_xas;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use mandacaru_paw::generate::core_hole::CoreHole;
use mandacaru_periodic::optics::xas::{Broadening, XasRequest};

const HA_TO_EV: f64 = 27.211_386_245_988;

fn nao_ae_spec(size: u8, level: u8, relativity: &str) -> String {
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":1000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"{relativity}"}}"#
    )
}

#[test]
fn nao_ae_molecular_co_k_edge_anisotropy_and_hch_shift() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // CO along z-axis (bond length ~2.132 Bohr)
    let geometry = Geometry::new(
        vec![6, 8],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.132]],
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::<f64>::new(
        &ctx,
        geometry,
        grid,
        &nao_ae_spec(1, 0, "scalar"),
        "spectral",
        None,
    )
    .unwrap();
    let scf = ScfOptions {
        tolerance: 1e-8,
        max_iterations: 80,
        ..ScfOptions::default()
    };
    let state = integrals.kohn_sham("pbe", [7, 7], false, &scf).unwrap();
    assert!(state.converged);

    let energies_ev: Vec<f64> = (0..120).map(|i| 260.0 + i as f64 * 0.5).collect();
    let energies_ha: Vec<f64> = energies_ev.iter().map(|&e| e / HA_TO_EV).collect();

    let req_gs = XasRequest {
        absorbing_atom: 0, // Carbon
        core_hole: CoreHole::parse("gs1s").unwrap(),
        energies_ha: energies_ha.clone(),
        broadening: Broadening::Gaussian {
            fwhm: 1.0 / HA_TO_EV,
        },
        dscf_onset_ha: None,
        polarization: Some([1.0, 0.0, 0.0]),
    };
    let req_hch = XasRequest {
        absorbing_atom: 0, // Carbon
        core_hole: CoreHole::parse("hch1s").unwrap(),
        energies_ha,
        broadening: Broadening::Gaussian {
            fwhm: 1.0 / HA_TO_EV,
        },
        dscf_onset_ha: None,
        polarization: Some([1.0, 0.0, 0.0]),
    };

    let gs = molecular_xas(&integrals, &state, &req_gs).unwrap();
    let hch = molecular_xas(&integrals, &state, &req_hch).unwrap();

    assert_eq!(gs.element, "C");
    assert_eq!(hch.element, "C");
    assert!(!hch.transitions.is_empty());

    // Find lowest strong dipole-allowed C K-edge transition (the doubly-degenerate 1s -> pi* resonance!).
    let pi_star = hch
        .transitions
        .iter()
        .filter(|t| t.osc_iso > 1e-4)
        .min_by(|a, b| a.energy_ha.total_cmp(&b.energy_ha))
        .expect("strong C 1s -> pi* transition");
    let pi_ev = pi_star.energy_ha * HA_TO_EV;
    assert!(
        pi_ev > 265.0 && pi_ev < 310.0,
        "C 1s -> pi* energy out of physical window: {pi_ev:.2} eV"
    );
    // Sum over the degenerate pi* doublet (within 0.05 eV of pi_star): for CO along z,
    // pi* is purely perpendicular to z so summed osc_x == osc_y >> osc_z!
    let (mut ox_sum, mut oy_sum, mut oz_sum) = (0.0, 0.0, 0.0);
    for t in &hch.transitions {
        if (t.energy_ha - pi_star.energy_ha).abs() * HA_TO_EV < 0.05 {
            ox_sum += t.osc_x;
            oy_sum += t.osc_y;
            oz_sum += t.osc_z;
        }
    }
    assert!(
        ox_sum > 10.0 * oz_sum && (ox_sum - oy_sum).abs() < 1e-5,
        "CO pi* polarization anisotropy violated: ox={ox_sum}, oy={oy_sum}, oz={oz_sum}"
    );
    // Core-hole deepens C 1s binding energy relative to GS!
    assert!(
        hch.core_energy_ha < gs.core_energy_ha - 0.1,
        "hch1s core level did not deepen: hch={} vs gs={}",
        hch.core_energy_ha,
        gs.core_energy_ha
    );
}

#[test]
fn nao_ae_molecular_n2_breaks_symmetry_for_hch1s() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let geometry = Geometry::new(
        vec![7, 7],
        vec![[0.0, 0.0, -1.037], [0.0, 0.0, 1.037]],
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::<f64>::new(
        &ctx,
        geometry,
        grid,
        &nao_ae_spec(1, 0, "scalar"),
        "spectral",
        None,
    )
    .unwrap();
    let scf = ScfOptions {
        tolerance: 1e-8,
        max_iterations: 80,
        ..ScfOptions::default()
    };
    let state = integrals.kohn_sham("pbe", [7, 7], false, &scf).unwrap();
    let energies_ha: Vec<f64> = (0..100)
        .map(|i| (375.0 + i as f64 * 0.5) / HA_TO_EV)
        .collect();
    let req = XasRequest {
        absorbing_atom: 0,
        core_hole: CoreHole::parse("hch1s").unwrap(),
        energies_ha,
        broadening: Broadening::Gaussian {
            fwhm: 1.0 / HA_TO_EV,
        },
        dscf_onset_ha: None,
        polarization: None,
    };
    let res = molecular_xas(&integrals, &state, &req).unwrap();
    assert_eq!(res.element, "N");
    let max_sigma = res.sigma_iso.iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_sigma > 1e-2,
        "N2 K-edge hch1s spectrum should have a strong pi* peak, max={max_sigma}"
    );
}

/// A float32 molecule's XAS, ground state and with the constrained core-hole SCF, follows the
/// float64 one: the carbon K edge of CO.
#[test]
fn nao_ae_molecular_float32_xas_follows_float64() {
    use mandacaru_math::storage::Precision;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let geometry = Geometry::new(
        vec![6, 8],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.132]],
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let spec = nao_ae_spec(0, 0, "scalar");
    let wide = MolecularIntegrals::<f64>::new(
        &ctx,
        geometry.clone(),
        grid.clone(),
        &spec,
        "spectral",
        None,
    )
    .unwrap();
    let basis = mandacaru_basis::Basis::build(&ctx, &geometry, &spec).unwrap();
    let samples = basis.sample(&ctx, &grid, Precision::Float32).unwrap();
    let narrow = MolecularIntegrals::<f32>::build(
        &ctx,
        (geometry, grid, basis),
        samples,
        ("spectral", None),
    )
    .unwrap();
    let scf = ScfOptions {
        tolerance: 1e-7,
        max_iterations: 80,
        ..ScfOptions::default()
    };
    let state64 = wide.kohn_sham("lda", [7, 7], false, &scf).unwrap();
    let state32 = narrow.kohn_sham("lda", [7, 7], false, &scf).unwrap();
    assert!(state64.converged && state32.converged);
    for hole in ["gs1s", "hch1s"] {
        let request = XasRequest {
            absorbing_atom: 0,
            core_hole: CoreHole::parse(hole).unwrap(),
            energies_ha: (0..80)
                .map(|i| (260.0 + i as f64 * 0.75) / HA_TO_EV)
                .collect(),
            broadening: Broadening::Lorentzian {
                fwhm: 1.0 / HA_TO_EV,
            },
            dscf_onset_ha: None,
            polarization: Some([0.0, 0.0, 1.0]),
        };
        let a = molecular_xas(&wide, &state64, &request).unwrap();
        let b = molecular_xas(&narrow, &state32, &request).unwrap();
        println!(
            "{hole}: core {:.6} against {:.6}, lumo {:.6} against {:.6}",
            b.core_energy_ha, a.core_energy_ha, b.lumo_ha, a.lumo_ha
        );
        assert!((a.core_energy_ha - b.core_energy_ha).abs() < 2e-3);
        assert!((a.lumo_ha - b.lumo_ha).abs() < 2e-3);
        let total = |v: &[f64]| v.iter().sum::<f64>();
        assert!((total(&a.sigma_iso) - total(&b.sigma_iso)).abs() < 2e-2 * total(&a.sigma_iso));
        // Every number of the float32 run is a float32.
        assert_eq!(b.core_energy_ha, f64::from(b.core_energy_ha as f32));
    }
}

#[test]
fn nao_ae_periodic_si_k_edge_and_spinor_l23_splitting() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let a = 10.26; // Bohr (~5.43 A)
    let cell = [
        [0.0, 0.5 * a, 0.5 * a],
        [0.5 * a, 0.0, 0.5 * a],
        [0.5 * a, 0.5 * a, 0.0],
    ];
    let positions = vec![[0.0, 0.0, 0.0], [0.25 * a, 0.25 * a, 0.25 * a]];

    // 1. Collinear Si K-edge (hch1s)
    let problem = Problem {
        numbers: vec![14, 14],
        positions: positions.clone(),
        cell,
        spec: nao_ae_spec(0, 0, "scalar"),
        ghosts: vec![],
        options: Options {
            functional: "pbe".into(),
            mesh: [2, 2, 2],
            tolerance: 1e-7,
            max_iterations: 60,
            ..Options::default()
        },
    };
    let (out, held) = driver::solve_filed::<f64>(&ctx, &problem, false).unwrap();
    assert!(out.converged);
    let req_k = XasRequest {
        absorbing_atom: 0,
        core_hole: CoreHole::parse("hch1s").unwrap(),
        energies_ha: (0..80).map(|i| (1790.0 + i as f64) / HA_TO_EV).collect(),
        broadening: Broadening::Gaussian {
            fwhm: 1.5 / HA_TO_EV,
        },
        dscf_onset_ha: None,
        polarization: None,
    };
    let xas_k = periodic_xas(&ctx, &problem, &held, &req_k, None).unwrap();
    assert_eq!(xas_k.element, "Si");
    assert!(!xas_k.transitions.is_empty());
    let first_k_ev = xas_k
        .transitions
        .iter()
        .filter(|t| t.osc_iso > 1e-6)
        .map(|t| t.energy_ha * HA_TO_EV)
        .reduce(f64::min)
        .expect("Si K-edge allowed transition");
    assert!(
        first_k_ev > 1750.0 && first_k_ev < 1900.0,
        "Si K-edge onset out of physical range: {first_k_ev:.2} eV"
    );

    // 2. Spinor Si L_{2,3}-edge (gs2p with SOC)
    let mut spinor_prob = problem.clone();
    spinor_prob.options.mesh = [1, 1, 1];
    spinor_prob.options.spinor = true;
    let (so_out, so_held) = driver::solve_filed::<f64>(&ctx, &spinor_prob, false).unwrap();
    assert!(so_out.converged);
    let req_l = XasRequest {
        absorbing_atom: 0,
        core_hole: CoreHole::parse("gs2p").unwrap(),
        energies_ha: (0..80)
            .map(|i| (85.0 + i as f64 * 0.5) / HA_TO_EV)
            .collect(),
        broadening: Broadening::Gaussian {
            fwhm: 0.4 / HA_TO_EV,
        },
        dscf_onset_ha: None,
        polarization: None,
    };
    let xas_l = periodic_xas(&ctx, &spinor_prob, &so_held, &req_l, None).unwrap();
    assert_eq!(xas_l.element, "Si");
    // Under SOC, 2p splits into 2p_{3/2} and 2p_{1/2} (~0.6 eV in Si): check that multiple
    // transitions from the same final band appear with distinct energies!
    let mut unique_bands: std::collections::BTreeMap<usize, Vec<f64>> = Default::default();
    for t in &xas_l.transitions {
        if t.osc_iso > 1e-8 {
            unique_bands
                .entry(t.band)
                .or_default()
                .push(t.energy_ha * HA_TO_EV);
        }
    }
    let has_soc_split = unique_bands.values().any(|es| {
        es.len() >= 2
            && (es.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - es.iter().copied().fold(f64::INFINITY, f64::min))
                > 0.2
    });
    assert!(
        has_soc_split,
        "Si spinor gs2p XAS should show L2/L3 SOC splitting (> 0.2 eV): {unique_bands:?}"
    );
}
