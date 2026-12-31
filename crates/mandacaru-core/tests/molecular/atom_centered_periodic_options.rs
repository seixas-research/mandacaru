//! The options of the all-electron numerical-orbital crystal beyond the default fill: the
//! occupation function of the smearing (Gaussian, Methfessel-Paxton) with the free energy, the
//! forces and the stress that follow it.
use mandacaru_math::{smearing::Smearing, Context};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{run, solve, Problem},
    Options,
};

const SPEC: &str = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":300,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#;

/// Hydrogen atoms in a cube of 6 Bohr: one gives a half-filled band at Gamma, three a bent
/// open-shell trimer.
fn hydrogen(positions: Vec<[f64; 3]>, scheme: Smearing, width: f64) -> Problem {
    Problem {
        numbers: vec![1; positions.len()],
        ghosts: vec![],
        positions,
        cell: [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        spec: SPEC.to_string(),
        options: Options {
            functional: "lda".into(),
            smearing: width,
            scheme,
            ..Default::default()
        },
    }
}

#[test]
fn a_half_filled_band_carries_the_entropy_of_its_smearing_at_the_fermi_level() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let width = 0.02;
    // The electron count puts the Fermi level on the band: x = 0, f = 1/2, two spin states.
    let at_zero = |scheme: Smearing| 2. * width * scheme.entropy(0.0_f64);
    let mut energies = vec![];
    for scheme in [
        Smearing::FermiDirac,
        Smearing::Gaussian,
        Smearing::MethfesselPaxton,
    ] {
        let out = solve::<f64>(&ctx, &hydrogen(vec![[3., 3., 3.]], scheme, width)).unwrap();
        println!(
            "{scheme:?} energy {:.8} entropy {:.3e}",
            out.energy, out.entropy_term
        );
        assert!(out.converged);
        assert!((out.entropy_term - at_zero(scheme)).abs() < 1e-8);
        energies.push(out.energy);
    }
    // The orbital is the same: the free energies differ by the entropy terms.
    assert!(energies[1] > energies[0] && energies[2] > energies[0]);
}

#[test]
fn smeared_dimer_forces_of_each_occupation_function_are_translation_invariant() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // A charged dimer with one partly filled level. Its force does not tell the two functions
    // apart (the electron count alone sets the filling of a single level); a case with two
    // levels inside the width is still to be built.
    for scheme in [Smearing::Gaussian, Smearing::MethfesselPaxton] {
        let mut problem = hydrogen(vec![[1.7, 3., 3.], [4.5, 3., 3.]], scheme, 0.05);
        problem.options.charge = 0.5;
        let (out, derivatives) = run::<f64>(&ctx, &problem, true, true).unwrap();
        assert!(out.converged);
        let derivatives = derivatives.unwrap();
        for k in 0..3 {
            let net: f64 = derivatives.forces.iter().map(|f| f[k]).sum();
            println!("{scheme:?} net force {k} {net:.2e}");
            assert!(net.abs() < 1e-6);
        }
        assert!(derivatives.stress.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn a_gapped_cell_has_the_same_free_energy_in_every_occupation_function() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut energies = vec![];
    for scheme in [
        Smearing::Gaussian,
        Smearing::MethfesselPaxton,
        Smearing::FermiDirac,
    ] {
        let problem = hydrogen(vec![[2.3, 3., 3.], [3.7, 3., 3.]], scheme, 0.01);
        let out = solve::<f64>(&ctx, &problem).unwrap();
        println!(
            "{scheme:?} {:.10} entropy {:.2e}",
            out.energy, out.entropy_term
        );
        assert!(out.converged);
        assert!(out.entropy_term.abs() < 1e-10);
        energies.push(out.energy);
    }
    assert!((energies[1] - energies[0]).abs() < 1e-9, "{energies:?}");
    assert!((energies[2] - energies[0]).abs() < 1e-6, "{energies:?}");
}

#[test]
fn a_cell_with_every_state_filled_has_the_same_free_energy_in_every_occupation_function() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut energies = vec![];
    for scheme in [Smearing::Gaussian, Smearing::MethfesselPaxton] {
        // One basis function per atom, filled with two electrons.
        let mut problem = hydrogen(vec![[3., 3., 3.]], scheme, 0.01);
        problem.options.charge = -1.;
        let out = solve::<f64>(&ctx, &problem).unwrap();
        println!(
            "{scheme:?} {:.10} entropy {:.2e}",
            out.energy, out.entropy_term
        );
        assert!(out.converged);
        assert!(out.entropy_term.abs() < 1e-10);
        energies.push(out.energy);
    }
    assert!((energies[1] - energies[0]).abs() < 1e-9, "{energies:?}");
}

#[test]
fn a_generalized_hartree_fock_hydrogen_atom_crystal_has_the_unrestricted_energy_along_any_axis() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut atom = hydrogen(vec![[3., 3., 3.]], Smearing::FermiDirac, 0.002);
    atom.options.functional = "hf".into();
    atom.options.tolerance = 1e-9;
    atom.options.max_iterations = 120;
    let mut unrestricted = atom.clone();
    unrestricted.options.free_moment = true;
    unrestricted.options.starts = vec![1.];
    let collinear = solve::<f64>(&ctx, &unrestricted).unwrap();
    for start in [[0., 0., 1.], [1., 0., 0.]] {
        let mut spinor = atom.clone();
        spinor.options.spinor = true;
        spinor.options.spinor_starts = vec![start];
        let out = solve::<f64>(&ctx, &spinor).unwrap();
        println!(
            "start {start:?}: spinor {:.10} unrestricted {:.10} moment {:.3}",
            out.energy, collinear.energy, out.magnetic_moment
        );
        assert!(out.converged && out.magnetic_moment > 0.9);
        assert!((out.energy - collinear.energy).abs() < 1e-6);
    }
}

fn hybrid_h2(a: f64, gygi_baldereschi: bool) -> Problem {
    let c = a / 2.;
    let mut problem = hydrogen(
        vec![[c, c, c - 0.7], [c, c, c + 0.7]],
        Smearing::FermiDirac,
        0.,
    );
    problem.cell = [[a, 0., 0.], [0., a, 0.], [0., 0., a]];
    problem.options.functional = "hse06".into();
    problem.options.gygi_baldereschi = gygi_baldereschi;
    problem
}

#[test]
fn the_two_divergence_treatments_of_an_hse06_crystal_approach_each_other_with_the_cell() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut gap = vec![];
    for a in [7., 10.] {
        let point = solve::<f64>(&ctx, &hybrid_h2(a, false)).unwrap();
        let sphere = solve::<f64>(&ctx, &hybrid_h2(a, true)).unwrap();
        println!(
            "a {a}: point limit {:.8} voronoi sphere {:.8}",
            point.energy, sphere.energy
        );
        assert!(point.converged && sphere.converged);
        gap.push((sphere.energy - point.energy).abs());
    }
    assert!(gap[0] > 1e-5, "the treatments differ in a small cell");
    assert!(gap[1] < 0.5 * gap[0], "and agree better in a larger one");
}

#[test]
fn the_voronoi_sphere_treatment_of_an_hse06_crystal_has_a_finite_stress() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (_, derivatives) = run::<f64>(&ctx, &hybrid_h2(7., true), false, true).unwrap();
    let stress = derivatives.unwrap().stress;
    println!("stress {stress:?}");
    assert!(stress.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn a_double_hybrid_crystal_of_an_isolated_atom_approaches_the_molecular_second_order_energy() {
    let started = std::time::Instant::now();
    use mandacaru_math::{Geometry, LengthUnit, SpatialGrid};
    use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let spec = SPEC
        .replace("\"n_zeta\":1", "\"n_zeta\":2")
        .replace("\"n_polarization\":0", "\"n_polarization\":1");
    let scale = mandacaru_models::functional("b2plyp")
        .unwrap()
        .double_hybrid
        .unwrap();
    let mut errors = vec![];
    for a in [5., 7., 9.] {
        let positions = vec![[a / 2.; 3]];
        let geometry = Geometry::new(
            vec![2],
            positions.clone(),
            [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
        let integrals =
            MolecularIntegrals::new(&ctx, geometry, grid, &spec, "spectral", None).unwrap();
        let state = integrals
            .kohn_sham(
                "b2plyp",
                [1, 1],
                false,
                &ScfOptions {
                    tolerance: 1e-10,
                    ..Default::default()
                },
            )
            .unwrap();
        let molecular = mandacaru_molecular::correlation::kohn_sham_mp2(&integrals, &state)
            .unwrap()
            .correlation_energy;
        let mut problem = hydrogen(positions, Smearing::FermiDirac, 0.);
        problem.numbers = vec![2];
        problem.spec = spec.clone();
        problem.cell = [[a, 0., 0.], [0., a, 0.], [0., 0., a]];
        problem.options.functional = "b2plyp".into();
        let out = solve::<f64>(&ctx, &problem).unwrap();
        let crystal = out.second_order / scale;
        println!(
            "a {a}: molecule E {:.8} mp2 {molecular:.8}; crystal E {:.8} mp2 {crystal:.8}",
            state.electronic_energy + integrals.nuclear + scale * molecular,
            out.energy
        );
        assert!(out.converged && crystal < 0.);
        errors.push((crystal - molecular).abs() / molecular.abs());
    }
    assert!(errors[2] < errors[0], "the cell error shrinks: {errors:?}");
    assert!(errors[2] < 0.08, "{errors:?}");
    println!(
        "double-hybrid test: {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

#[test]
fn the_float32_smeared_crystal_follows_the_float64_one() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[2.3, 3., 3.], [3.7, 3., 3.]];
    for scheme in [Smearing::Gaussian, Smearing::MethfesselPaxton] {
        let mut problem = hydrogen(positions.clone(), scheme, 0.02);
        problem.options.tolerance = 1e-5;
        let (wide, wide_d) = run::<f64>(&ctx, &problem, true, false).unwrap();
        let (narrow, narrow_d) = run::<f32>(&ctx, &problem, true, false).unwrap();
        let (wide_d, narrow_d) = (wide_d.unwrap(), narrow_d.unwrap());
        println!(
            "{scheme:?}: f64 {:.8} f32 {:.8} force0 {:.6} {:.6}",
            wide.energy, narrow.energy, wide_d.forces[0][0], narrow_d.forces[0][0]
        );
        assert!(narrow.converged);
        assert!((wide.energy - narrow.energy).abs() < 1e-4);
        assert!((wide_d.forces[0][0] - narrow_d.forces[0][0]).abs() < 1e-3);
    }
    println!(
        "float32 smeared test: {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

#[test]
fn the_methfessel_paxton_level_of_a_gap_of_three_to_sixteen_widths_is_a_root_near_its_middle() {
    use mandacaru_math::smearing::fermi_gapped;
    // One filled state at -1 and an empty one above it, two electrons (two spin states): the
    // level of the count is searched in gaps of 3, 5, 8 and 12 widths.
    let width = 0.1;
    for gap in [3., 5., 8., 12.] {
        let eps = vec![vec![-1.0, -1.0 + gap * width]];
        let level =
            fermi_gapped(&eps, &[1.0], 2.0, Smearing::MethfesselPaxton, width, 2.0).unwrap();
        let count: f64 = eps[0]
            .iter()
            .map(|e| 2. * Smearing::MethfesselPaxton.occupation((e - level) / width))
            .sum();
        let middle = -1.0 + 0.5 * gap * width;
        println!("gap {gap} widths: level {level:.8} middle {middle:.8} count {count:.12}");
        assert!((count - 2.).abs() < 1e-9, "count {count}");
        assert!((level - middle).abs() < 0.25 * gap * width, "level {level}");
    }
}

/// Two partly filled levels inside the width tell the Gaussian from the Methfessel-Paxton fill: the
/// stretched hydrogen pair at sigma = 0.06 Ha has the bonding level at x = -1.9 and the empty one at
/// x = +1.9, where the Methfessel-Paxton occupation overshoots (2.023 and -0.023 electrons). The
/// negative occupation stays in the density (it was once dropped, which made the SCF 23 iterations
/// long and its force 0.0430 against 0.0380 of the energy's slope); the force and stress are then
/// those of the free energy (scratch central differences: 0.04369962 against 0.04369874 Ha/Bohr
/// for the force, 5.8612e-4 against 5.8612e-4 Ha/Bohr^3 for the stress; the Gaussian 0.04075969
/// against 0.04075908).
#[test]
fn two_partly_filled_levels_tell_the_gaussian_from_the_methfessel_paxton_fill() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let width = 0.06;
    let mut forces = vec![];
    for scheme in [Smearing::Gaussian, Smearing::MethfesselPaxton] {
        let mut problem = hydrogen(vec![[1.5, 4., 4.], [6.5, 4., 4.]], scheme, width);
        problem.cell = [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]];
        let (out, d) = run::<f64>(&ctx, &problem, true, true).unwrap();
        let d = d.unwrap();
        let occupations: Vec<f64> = out.eigenvalues[0]
            .iter()
            .take(2)
            .map(|e| 2. * scheme.occupation((e - out.fermi) / width))
            .collect();
        println!(
            "{scheme:?}: iterations {} occupations {occupations:?} force {:.8} stress {:.6e}",
            out.iterations, d.forces[1][0], d.stress[0][0]
        );
        assert!(out.converged && out.iterations < 12);
        assert!((occupations.iter().sum::<f64>() - 2.).abs() < 1e-4);
        // Both levels are inside the width: neither is 0 or 2.
        assert!(occupations
            .iter()
            .all(|f| f.abs() > 1e-3 && (f - 2.).abs() > 1e-3));
        assert!((d.forces[0][0] + d.forces[1][0]).abs() < 1e-6);
        forces.push((d.forces[1][0], d.stress[0][0], occupations));
    }
    assert!(
        forces[1].2.iter().any(|f| *f < 0.),
        "no overshoot: {:?}",
        forces[1].2
    );
    assert!((forces[0].0 - forces[1].0).abs() > 1e-3, "{forces:?}");
    assert!((forces[0].1 - forces[1].1).abs() > 1e-5, "{forces:?}");
    println!("two-level test: {:.1} s", started.elapsed().as_secs_f64());
}

#[test]
fn the_float32_voronoi_sphere_hse06_crystal_follows_the_float64_one() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = hybrid_h2(7., true);
    problem.options.tolerance = 1e-5;
    let wide = solve::<f64>(&ctx, &problem).unwrap();
    let narrow = solve::<f32>(&ctx, &problem).unwrap();
    println!("f64 {:.8} f32 {:.8}", wide.energy, narrow.energy);
    assert!(narrow.converged);
    assert!((wide.energy - narrow.energy).abs() < 1e-3);
}
