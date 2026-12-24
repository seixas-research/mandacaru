//! Diffuse shells of the `NAO-AE` basis (`diffuse`): each has a wall of its own far out, so the
//! tail of an anion is not cut at the default wall (3 + 1 A). Anions lose the electron in the local
//! density and gradient approximations (the highest level of F- is above zero), so the energy
//! converges with the diffuse shells but the electron affinity is above the measured one by the
//! self-interaction error of the functional. Reference values: NIST Chemistry WebBook (ion energetics
//! pages, downloaded 2026-12-22): electron affinity of chlorine 3.6127 eV, of fluorine 3.401191 eV.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

const HARTREE_EV: f64 = 27.211386245988;

/// Total energy (Hartree) of the free atom `z` with `electrons` per spin, `diffuse` shells, in the
/// default `DZP` basis (the default wall and `valence_tail`), local density approximation.
fn energy(ctx: &Context, z: u8, electrons: [usize; 2], diffuse: u8) -> f64 {
    let c = 12.0;
    let geometry = Geometry::new(
        vec![z],
        vec![[c, c, c]],
        [[2. * c, 0., 0.], [0., 2. * c, 0.], [0., 0., 2. * c]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let (onset, width, end) = mandacaru_basis::nao_ae::wall_radii(3.0, 1.0);
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"diffuse":{diffuse},"onset":{onset},"width":{width},"wall_radius":{end},"scale":1.0,"points":4000,"r_max":25.0,"linear_dependence_tol":0.0001,"tail_norm":0.0001,"integration_level":1,"relativity":"none","extra":null,"valence_tail":0.01}}"#
    );
    let integrals = MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-8,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham("lda", electrons, electrons[0] != electrons[1], &options)
        .unwrap();
    assert!(state.converged);
    state.electronic_energy + integrals.nuclear
}

#[test]
fn diffuse_shells_lower_the_fluoride_ion_and_leave_neon_alone() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let anion: Vec<f64> = (0..=2).map(|d| energy(&ctx, 9, [5, 5], d)).collect();
    // The first shell lowers the anion by tens of mHa (measured 30.5 mHa), the second by less
    // than one: the energy converges with the shells.
    assert!(anion[1] < anion[0] - 0.02, "{anion:?}");
    assert!(anion[2] <= anion[1] + 1e-6, "{anion:?}");
    assert!(anion[1] - anion[2] < 0.003, "{anion:?}");
    // A neutral closed-shell atom barely moves (measured 7e-6 Ha).
    let neon: Vec<f64> = [0, 2].map(|d| energy(&ctx, 10, [5, 5], d)).to_vec();
    assert!((neon[1] - neon[0]).abs() < 1e-4, "{neon:?}");
}

#[test]
fn the_electron_affinity_of_chlorine_converges_with_the_diffuse_shells() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let affinity: Vec<f64> = (0..=2)
        .map(|d| (energy(&ctx, 17, [9, 8], d) - energy(&ctx, 17, [9, 9], d)) * HARTREE_EV)
        .collect();
    // Each shell raises the affinity by less than the one before (measured 3.13, 3.89, 3.91 eV).
    let steps = [affinity[1] - affinity[0], affinity[2] - affinity[1]];
    assert!(
        steps[0] > 0.5 && steps[1] >= 0. && steps[1] < 0.1 * steps[0],
        "{affinity:?}"
    );
    // The local density approximation overbinds the extra electron: above the measured 3.6127 eV
    // of the NIST WebBook, within a volt.
    assert!(
        affinity[2] > 3.6127 && affinity[2] < 3.6127 + 1.0,
        "{affinity:?}"
    );
}

/// Gamma-point energy of lithium hydride (the hydride ion in one cubic cell of 7 Bohr) with
/// `diffuse` shells, `SZ`, integration level 0: the key goes through the crystal route as it goes
/// through the molecular one.
fn hydride_crystal(ctx: &Context, diffuse: u8) -> f64 {
    use mandacaru_molecular::atom_centered::periodic::{
        driver::{solve, Problem},
        Options,
    };
    let a = 7.0;
    let problem = Problem {
        numbers: vec![3, 1],
        ghosts: vec![],
        positions: vec![[0., 0., 0.], [0.5 * a, 0.5 * a, 0.5 * a]],
        cell: [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
        spec: format!(
            r#"{{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"diffuse":{diffuse},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}}"#
        ),
        options: Options {
            functional: "lda".into(),
            ..Default::default()
        },
    };
    solve::<f64>(ctx, &problem).unwrap().energy
}

#[test]
fn a_crystal_takes_the_diffuse_shells_of_its_anions() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let plain = hydride_crystal(&ctx, 0);
    let diffuse = hydride_crystal(&ctx, 1);
    // The hydride of the lattice has the shell's variational freedom: its energy is lower.
    assert!(diffuse < plain - 1e-4, "{plain} {diffuse}");
}
