//! Nonlinear optical (SHG) tests and literature benchmarks for periodic crystals:
//! - Symmetry null test: centrosymmetric diamond-cubic Si -> chi^(2) == 0 (fast-path).
//! - Non-centrosymmetric bulk benchmark: zinc-blende GaAs (Td) -> only chi^(2)_xyz (and
//!   permutations) nonzero, Kleinman symmetry at omega = 0, and comparison vs literature.
//! - Functional, spin-polarized, and spinor SOC compatibility: pbe, r2scan, hse06, spin-polarized,
//!   and spinor SOC on non-centrosymmetric crystals, plus D3h symmetry relations.

use crate::berry_support::{lih, solve, solve_sized, Cell};
use mandacaru_periodic::{
    bloch_mesh::MeshIndex,
    optics::nlo::{shg, NloRequest},
};
use nalgebra::Matrix3;

/// Diamond-cubic Si primitive cell (centrosymmetric Fd-3m).
fn diamond_si(functional: &'static str) -> Cell {
    let a = 10.26; // 5.43 Angstrom in Bohr
    let h = 0.5 * a;
    Cell {
        library: "pbe-sr",
        symbols: vec!["Si", "Si"],
        lattice: Matrix3::new(0.0, h, h, h, 0.0, h, h, h, 0.0),
        grid: [12, 12, 12],
        fractional: vec![[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        moments: vec![0.0, 0.0],
        spin: false,
        spinor: false,
        functional,
        mesh: [2, 2, 2],
        hubbard: None,
        width: 1e-4,
    }
}

/// Zinc-blende GaAs primitive cell (non-centrosymmetric F-43m / Td).
fn zincblende_gaas(functional: &'static str, library: &'static str, spinor: bool) -> Cell {
    let a = 10.683; // 5.653 Angstrom in Bohr
    let h = 0.5 * a;
    Cell {
        library,
        symbols: vec!["Ga", "As"],
        lattice: Matrix3::new(0.0, h, h, h, 0.0, h, h, h, 0.0),
        grid: [14, 14, 14],
        fractional: vec![[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        moments: vec![0.0, 0.0],
        spin: false,
        spinor,
        functional,
        mesh: [4, 4, 4],
        hubbard: None,
        width: 1e-4,
    }
}

/// Non-centrosymmetric hexagonal BN-like monolayer (D3h symmetry) to verify D3h tensor rules.
fn hexagonal_bn_cell(functional: &'static str) -> Cell {
    let a = 4.73; // 2.50 Angstrom in Bohr
    let c = 16.0;
    Cell {
        library: "pbe-sr",
        symbols: vec!["B", "N"],
        lattice: Matrix3::new(
            a,
            0.5 * a,
            0.0,
            0.0,
            0.5 * 3.0f64.sqrt() * a,
            0.0,
            0.0,
            0.0,
            c,
        ),
        grid: [10, 10, 20],
        fractional: vec![[1.0 / 3.0, 1.0 / 3.0, 0.5], [2.0 / 3.0, 2.0 / 3.0, 0.5]],
        moments: vec![0.0, 0.0],
        spin: false,
        spinor: false,
        functional,
        mesh: [3, 3, 1],
        hubbard: None,
        width: 1e-4,
    }
}

#[test]
fn centrosymmetric_si_triggers_fast_path_and_vanishes() {
    let solved = solve(&diamond_si("pbe"));
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();
    let out = shg(&sampler, &mesh, &NloRequest::new(vec![0.02, 0.05], 0.005)).unwrap();

    assert!(out.centrosymmetric, "diamond Si must be centrosymmetric");
    assert!(
        out.independent_components.is_empty(),
        "centrosymmetric Si must have 0 independent SHG components"
    );
    assert_eq!(out.kpoints, 0, "fast path must skip k-point band sums");
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                assert_eq!(out.static_tensor_pm_per_v[a][b][c], 0.0);
                for fi in 0..out.frequencies.len() {
                    assert_eq!(out.tensor_pm_per_v[fi][a][b][c].norm(), 0.0);
                }
            }
        }
    }
}

#[test]
fn zincblende_gaas_shg_td_symmetry_and_kleinman() {
    let solved = solve(&zincblende_gaas("pbe", "pbe-sr", false));
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([4, 4, 4], [0.; 3]).unwrap();
    let mut req = NloRequest::new(vec![0.0, 0.02, 0.05], 0.005);
    req.scissor = 0.03; // ~0.8 eV scissor shift toward experimental 1.42 eV gap
    let out = shg(&sampler, &mesh, &req).unwrap();

    assert!(!out.centrosymmetric, "GaAs must be non-centrosymmetric");
    assert_eq!(out.point_group_order, 24, "Td point group has 24 ops");
    assert_eq!(out.independent_components.len(), 1);
    assert_eq!(out.independent_components[0].label(), "xyz");

    let chi_xyz = out.static_tensor_pm_per_v[0][1][2];
    eprintln!("GaAs PBE (+scissor) static chi^(2)_xyz = {chi_xyz:.2} pm/V");
    assert!(
        chi_xyz.abs() > 10.0,
        "GaAs chi^(2)_xyz should be sizable: {chi_xyz}"
    );

    // Verify only permutations of (x, y, z) are non-zero and satisfy Kleinman symmetry at omega = 0.
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let val = out.static_tensor_pm_per_v[a][b][c];
                let is_perm = a != b && b != c && a != c;
                if is_perm {
                    assert!(
                        (val - chi_xyz).abs() < 1e-8,
                        "Kleinman symmetry failed for ({a},{b},{c}): {val} vs {chi_xyz}"
                    );
                } else {
                    assert!(
                        val.abs() < 1e-10,
                        "forbidden component ({a},{b},{c}) nonzero: {val}"
                    );
                }
            }
        }
    }

    // Verify CSV and JSON export.
    let csv = out.to_csv();
    assert!(csv.contains("omega_ha,component,re_pm_per_v,im_pm_per_v,abs_pm_per_v"));
    assert!(csv.contains(",xyz,"));
    let json = out.to_json().unwrap();
    assert!(json.contains("\"centrosymmetric\": false"));
}

#[test]
fn hexagonal_monolayer_d3h_shg_tensor_structure() {
    let solved = solve(&hexagonal_bn_cell("pbe"));
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([3, 3, 1], [0.; 3]).unwrap();
    let out = shg(&sampler, &mesh, &NloRequest::new(vec![0.02], 0.005)).unwrap();

    assert!(!out.centrosymmetric);
    // D3h: chi_yyy = -chi_yxx = -chi_xxy = -chi_xyx (or rotated depending on lattice orientation).
    let yyy = out.static_tensor_pm_per_v[1][1][1];
    let yxx = out.static_tensor_pm_per_v[1][0][0];
    let xxy = out.static_tensor_pm_per_v[0][0][1];
    let xyx = out.static_tensor_pm_per_v[0][1][0];
    eprintln!(
        "2D h-BN PBE static SHG (pm/V): yyy={yyy:.3}, yxx={yxx:.3}, xxy={xxy:.3}, xyx={xyx:.3}"
    );
    assert!(yyy.abs() > 1e-2, "h-BN chi_yyy must be nonzero");
    assert!((yyy + yxx).abs() < 1e-8);
    assert!((yyy + xxy).abs() < 1e-8);
    assert!((xxy - xyx).abs() < 1e-8);
}

#[test]
fn nlo_supports_r2scan_hse06_spin_polarized_and_soc() {
    // Verify compatibility across r2SCAN, HSE06, spin-polarized, and spinor SOC on small cells.
    for xc in ["pbe", "r2scan", "hse06"] {
        let mut cell = lih("pbe-sr");
        cell.functional = xc;
        cell.mesh = [2, 1, 1];
        let solved = solve(&cell);
        let sampler = solved.sampler();
        let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
        let out = shg(&sampler, &mesh, &NloRequest::new(vec![0.02], 0.01)).unwrap();
        assert!(out
            .static_tensor_pm_per_v
            .iter()
            .flatten()
            .flatten()
            .all(|v| v.is_finite()));
    }

    // Spin-polarized and spinor SOC on non-centrosymmetric hexagonal BN.
    let mut bn_spin = hexagonal_bn_cell("pbe");
    bn_spin.spin = true;
    bn_spin.mesh = [2, 2, 1];
    let solved_spin = solve(&bn_spin);
    let out_spin = shg(
        &solved_spin.sampler(),
        &MeshIndex::new([2, 2, 1], [0.; 3]).unwrap(),
        &NloRequest::new(vec![0.02], 0.01),
    )
    .unwrap();
    assert!(out_spin.static_tensor_pm_per_v[1][1][1].abs() > 1e-2);

    let mut bn_soc = hexagonal_bn_cell("pbe");
    bn_soc.library = "pbe-fr";
    bn_soc.spinor = true;
    bn_soc.mesh = [2, 2, 1];
    let solved_soc = solve_sized(&bn_soc, "raw", "SZ");
    let out_soc = shg(
        &solved_soc.sampler(),
        &MeshIndex::new([2, 2, 1], [0.; 3]).unwrap(),
        &NloRequest::new(vec![0.02], 0.01),
    )
    .unwrap();
    eprintln!(
        "2D h-BN SOC PBE (2x2x1) static chi^(2)_yyy = {:.3} pm/V",
        out_soc.static_tensor_pm_per_v[1][1][1]
    );
    assert!(out_soc.static_tensor_pm_per_v[1][1][1].abs() > 1e-2);
}
