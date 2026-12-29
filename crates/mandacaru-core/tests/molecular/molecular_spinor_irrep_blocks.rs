//! The spinor response applied by double-group irrep: the roots and strengths are those of the
//! whole operator (`Blocking::Off`), with fewer applications.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::excitations::{
    excitations, Approximation, Blocking, Excitations, Request,
};
use mandacaru_molecular::{real::MolecularReal, MolecularIntegrals, ScfOptions};
use std::time::Instant;

fn molecule<R: MolecularReal>(
    ctx: &Context,
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    (zeta, pol): (u8, u8),
) -> MolecularIntegrals<R> {
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions,
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"scalar"}}"#
    );
    MolecularIntegrals::<R>::new_in(ctx, geometry, grid, &spec, "spectral", None).unwrap()
}

fn compare(
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    size: (u8, u8),
    electrons: usize,
    approximation: Approximation,
    states: usize,
) {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let integrals = molecule::<f64>(&ctx, numbers, positions, size);
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    };
    let state = integrals
        .spinor_kohn_sham("lda", electrons, &options)
        .unwrap();
    assert!(state.converged);
    let run = |blocking: Blocking| -> (Excitations<f64>, f64) {
        let mut request = Request::new(states);
        request.approximation = approximation;
        request.tolerance = 1e-9;
        request.max_iterations = 400;
        request.irrep_blocks = blocking;
        let start = Instant::now();
        let found = excitations(&integrals, &state, &request).unwrap();
        (found, start.elapsed().as_secs_f64())
    };
    let (whole, t0) = run(Blocking::Off);
    let (blocked, t1) = run(Blocking::Auto);
    assert!(!whole.symmetry.blocked, "{}", whole.symmetry.summary());
    assert!(blocked.symmetry.blocked, "{}", blocked.symmetry.summary());
    assert_eq!(whole.energies.len(), blocked.energies.len());
    let (mut energy, mut strength) = (0f64, 0f64);
    for j in 0..whole.energies.len() {
        energy = energy.max((whole.energies[j] - blocked.energies[j]).abs());
    }
    // Strengths of a degenerate multiplet are summed (its frame is free).
    let grouped = |e: &Excitations<f64>| -> Vec<f64> {
        let mut out = vec![e.oscillator_strengths[0]];
        for j in 1..e.energies.len() {
            if e.energies[j] - e.energies[j - 1] < 1e-7 {
                *out.last_mut().unwrap() += e.oscillator_strengths[j];
            } else {
                out.push(e.oscillator_strengths[j]);
            }
        }
        out
    };
    for (a, b) in grouped(&whole).iter().zip(grouped(&blocked)) {
        strength = strength.max((a - b).abs());
    }
    println!(
        "{:?} {approximation:?}: {}; dE {energy:.1e}, df {strength:.1e}, applications {} -> {}, \
         {t0:.1} s -> {t1:.1} s",
        numbers,
        blocked.symmetry.summary(),
        whole.applications,
        blocked.applications
    );
    assert!(energy < 1e-8, "{energy:e}");
    assert!(strength < 1e-6, "{strength:e}");
}

/// In float32 arithmetic the blocks are applied too, and the roots are those of the whole operator
/// to the rounding of the type (both solves run on one reference).
#[test]
fn float32_spinor_roots_by_irrep_are_those_of_the_whole_operator() {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let integrals = molecule::<f32>(&ctx, &[3, 1], vec![[7., 7., 7.], [7., 7., 10.]], (1, 1));
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    };
    let state = integrals.spinor_kohn_sham("lda", 4, &options).unwrap();
    let run = |blocking: Blocking| {
        let mut request = Request::new(4);
        request.approximation = Approximation::Casida;
        request.tolerance = 1e-9;
        request.max_iterations = 400;
        request.irrep_blocks = blocking;
        excitations(&integrals, &state, &request).unwrap()
    };
    let (whole, blocked) = (run(Blocking::Off), run(Blocking::Auto));
    assert!(blocked.symmetry.blocked, "{}", blocked.symmetry.summary());
    let miss = whole
        .energies
        .iter()
        .zip(&blocked.energies)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("float32 LiH: {}; dE {miss:.1e}", blocked.symmetry.summary());
    assert!(miss < 1e-4, "{miss:e}");
}

/// Argon with the spin-orbit term: multiplets of up to five partners spread over the irreps. A
/// search by irrep must start in every irrep, or partners are skipped.
#[test]
fn a_spin_orbit_atom_keeps_every_partner_of_its_multiplets_by_irrep() {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let geometry = Geometry::new(
        vec![18],
        vec![[7., 7., 7.]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"scalar","spin_orbit":true}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    };
    let state = integrals.spinor_kohn_sham("lda", 18, &options).unwrap();
    let run = |blocking: Blocking| {
        let mut request = Request::new(4);
        request.tolerance = 1e-9;
        request.max_iterations = 400;
        request.irrep_blocks = blocking;
        excitations(&integrals, &state, &request).unwrap()
    };
    let (whole, blocked) = (run(Blocking::Off), run(Blocking::Auto));
    println!("Ar {:?}\n   {:?}", whole.energies, blocked.energies);
    assert_eq!(whole.energies.len(), blocked.energies.len());
    let miss = whole
        .energies
        .iter()
        .zip(&blocked.energies)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    println!("Ar: {}; dE {miss:.1e}", blocked.symmetry.summary());
    assert!(miss < 1e-7, "{miss:e}");
}

/// A fractional-occupation reference (H2, smeared): the turn inside each level of one
/// occupation blocks the pairs, and every root is labeled.
#[test]
fn the_ensemble_spinor_roots_by_irrep_are_those_of_the_whole_operator() {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let integrals = molecule::<f64>(&ctx, &[1, 1], vec![[7., 7., 7.], [7., 7., 8.4]], (2, 1));
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    };
    let state = integrals
        .spinor_kohn_sham_smeared("lda", 2, 0.08, &options)
        .unwrap();
    assert!(state.converged && state.is_ensemble());
    for approximation in [Approximation::TammDancoff, Approximation::Casida] {
        let run = |blocking: Blocking| {
            let mut request = Request::new(4);
            request.approximation = approximation;
            request.tolerance = 1e-9;
            request.max_iterations = 400;
            request.irrep_blocks = blocking;
            excitations(&integrals, &state, &request).unwrap()
        };
        let (whole, blocked) = (run(Blocking::Off), run(Blocking::Auto));
        assert!(blocked.symmetry.blocked, "{}", blocked.symmetry.summary());
        assert_eq!(blocked.symmetry.labels.len(), blocked.energies.len());
        assert_eq!(whole.energies.len(), blocked.energies.len());
        let miss = whole
            .energies
            .iter()
            .zip(&blocked.energies)
            .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
        println!("ensemble H2: {}; dE {miss:.1e}", blocked.symmetry.summary());
        assert!(miss < 1e-7, "{miss:e}");
    }
}

/// H2, Tamm-Dancoff, iterative: the double group of `C2h` blocks the transitions.
#[test]
fn the_spinor_roots_of_h2_by_irrep_are_those_of_the_whole_operator() {
    compare(
        &[1, 1],
        vec![[7., 7., 7.], [7., 7., 8.4]],
        (2, 1),
        2,
        Approximation::TammDancoff,
        6,
    );
}

/// LiH, the full Casida problem.
#[test]
fn the_spinor_casida_roots_of_lih_by_irrep_are_those_of_the_whole_operator() {
    compare(
        &[3, 1],
        vec![[7., 7., 7.], [7., 7., 10.]],
        (1, 1),
        4,
        Approximation::Casida,
        4,
    );
}
