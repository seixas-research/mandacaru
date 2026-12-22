use crate::setup_support;

use mandacaru_math::{Context, C64};
use mandacaru_periodic::{analysis, ewald::Ewald, spectrum, spectrum::Smearing, Crystal, Options};

#[test]
fn archived_periodic_state_preserves_energy_and_projected_dos_weight() {
    use mandacaru_math::{
        storage::ComplexSamples, storage::MatrixSource, storage::Precision, storage::StoredMatrix,
    };
    let ctx = Context::new(Some(1), 128 << 20).unwrap();
    {
        let mut crystal = setup_support::silicon().crystal(&ctx);
        let reference = crystal.solve(&Options::default()).unwrap();
        for point in &mut crystal.points {
            let archived = ComplexSamples::archived_copy(
                &ctx,
                &point.psi.read(&ctx).unwrap(),
                Precision::Float64,
            )
            .unwrap();
            point.psi = archived;
        }
        crystal.hats = ComplexSamples::archived_copy(
            &ctx,
            &crystal.hats.read(&ctx).unwrap(),
            Precision::Float64,
        )
        .unwrap();
        let mut state = crystal.solve(&Options::default()).unwrap();
        assert!(state.converged);
        assert!((state.free_energy - reference.free_energy).abs() < 1e-12);
        let axis: Vec<_> = (0..1601).map(|i| -1. + i as f64 / 400.).collect();
        let original = analysis::density_of_states(&crystal, &state, &axis, 0.04, true).unwrap();
        for matrix in state.coefficients.iter_mut().chain(&mut state.matrices) {
            let archived =
                StoredMatrix::new(&ctx, matrix.matrix(&ctx).unwrap().clone(), true).unwrap();
            *matrix = archived;
        }
        let archived = analysis::density_of_states(&crystal, &state, &axis, 0.04, true).unwrap();
        assert_eq!(original.as_slice(), archived.as_slice());
        let weights: Vec<_> = crystal.points.iter().map(|p| p.weight).collect();
        let total = spectrum::broaden(
            &ctx,
            &axis,
            &state.eigenvalues,
            &weights,
            0.04,
            crystal.degeneracy(),
            None,
        )
        .unwrap();
        for (partial, total) in archived
            .as_slice()
            .chunks(crystal.bands())
            .zip(total.as_slice())
        {
            assert!((partial.iter().sum::<f64>() - total).abs() < 2e-11);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn periodic_float32_sample_storage_preserves_float64_band_matrices() {
    use mandacaru_math::storage::Precision;
    let ctx = Context::new(Some(1), 128 << 20).unwrap();
    {
        let mut value = setup_support::snapshot_json(&setup_support::silicon().crystal(&ctx));
        let float64 = Crystal::from_json(&ctx, &value.to_string()).unwrap();
        value["precision"] = serde_json::json!("float32");
        let float32 = Crystal::from_json(&ctx, &value.to_string()).unwrap();
        assert_eq!(float32.precision, Precision::Float32);
        for (a, b) in float64.points.iter().zip(&float32.points) {
            assert_eq!(b.psi.precision(), Precision::Float32);
            assert_eq!(a.fixed, b.fixed);
            assert_eq!(a.overlap, b.overlap);
        }
        let a = float64.solve(&Options::default()).unwrap();
        // A float32 file loads in the float64 container and is rounded once into `Crystal<f32>`,
        // which solves in float32 arithmetic.
        let b = float32
            .converted::<f32>()
            .unwrap()
            .solve(&Options::default())
            .unwrap();
        assert!(a.converged && b.converged);
        // The float32 crystal runs its SCF in float32 arithmetic: the energy agrees to what a sum
        // of the cell's terms resolves there, 16 float32 epsilons per Hartree of its magnitude
        // (measured 1.2, 1.145e-6 Ha; the plain float32 Hartree sum gave 6.0, 5.5e-6 Ha).
        let difference = (a.extrapolated_energy - f64::from(b.extrapolated_energy)).abs();
        let bound = 16.0 * f64::from(f32::EPSILON) * a.extrapolated_energy.abs().max(1.0);
        println!(
            "float32 silicon |dE| = {difference:.3e} Ha ({:.1} float32 epsilons per Ha of |E|; bound {bound:.3e} Ha)",
            difference / (f64::from(f32::EPSILON) * a.extrapolated_energy.abs().max(1.0))
        );
        assert!(difference < bound);
    }
    assert_eq!(ctx.memory_used(), 0);
}
#[test]
fn silicon_crystal_solves_without_python_and_releases_owned_storage() {
    let ctx = Context::new(Some(1), 128 * 1024 * 1024).unwrap();
    let crystal = setup_support::silicon().crystal(&ctx);
    let state = crystal
        .solve(&Options {
            width: 0.01 / 27.211386245988,
            ..Default::default()
        })
        .unwrap();
    assert!(state.converged);
    assert!(state.extrapolated_energy.is_finite() && state.extrapolated_energy < 0.);
    let count = state
        .occupations
        .iter()
        .zip(&crystal.points)
        .map(|(f, k)| k.weight * f.iter().sum::<f64>())
        .sum::<f64>();
    assert!((count - 8.).abs() < 1e-10);
    drop(state);
    drop(crystal);
    assert_eq!(ctx.memory_used(), 0);
}
#[test]
fn a_hybrid_crystal_refuses_the_entry_points_that_would_drop_its_exchange() {
    use mandacaru_periodic::{solver, spinor};
    let ctx = Context::new(Some(1), 128 * 1024 * 1024).unwrap();
    let mut crystal = setup_support::silicon().crystal(&ctx);
    let potential = vec![0.; crystal.grid.index.points()];
    let moments = vec![C64::default(); crystal.channels];
    // The same inputs on a plain functional are accepted: the refusal is the hybrid's alone.
    assert!(solver::diagonalize(&crystal, &crystal.points[0], &potential, &moments, None).is_ok());
    crystal.functional = "hse06".into();
    let point = &crystal.points[0];
    for (name, outcome) in [
        (
            "diagonalize",
            solver::diagonalize(&crystal, point, &potential, &moments, None).map(|_| ()),
        ),
        (
            "diagonalize_with",
            solver::diagonalize_with(&crystal, point, &potential, &moments, None, None).map(|_| ()),
        ),
        (
            "spinor::diagonalize",
            spinor::diagonalize(&crystal, point, &potential, &moments).map(|_| ()),
        ),
    ] {
        let message = outcome
            .err()
            .unwrap_or_else(|| panic!("{name} must raise"))
            .to_string();
        assert!(message.contains("exact exchange"), "{name}: {message}");
        assert!(
            message.contains("diagonalize_with_exchange"),
            "{name}: {message}"
        );
    }
}
#[test]
fn ewald_madelung_and_derivatives_follow_the_same_lattice_energy() {
    let ctx = Context::new(Some(1), 32 * 1024 * 1024).unwrap();
    let cell = [6., 0.3, 0.1, 0.2, 7., 0.4, 0.1, 0.2, 8.];
    let positions = [[0.7, 1., 1.2], [2.1, 3., 3.1]];
    let charges = [1., -2.];
    let energy = |r: &[[f64; 3]]| {
        Ewald::new(&ctx, r, &charges, cell, 1e-12, None)
            .unwrap()
            .evaluate(&ctx)
            .unwrap()
            .energy
    };
    let state = Ewald::new(&ctx, &positions, &charges, cell, 1e-12, None)
        .unwrap()
        .evaluate(&ctx)
        .unwrap();
    let mut plus = positions;
    let mut minus = positions;
    let eps = 1e-5;
    plus[0][1] += eps;
    minus[0][1] -= eps;
    assert!(
        (state.forces.as_slice()[1] + (energy(&plus) - energy(&minus)) / (2. * eps)).abs() < 1e-9
    );
    let unit = Ewald::new(
        &ctx,
        &[[0.; 3]],
        &[1.],
        [5., 0., 0., 0., 5., 0., 0., 0., 5.],
        1e-12,
        None,
    )
    .unwrap()
    .evaluate(&ctx)
    .unwrap();
    assert!((2. * unit.energy * 5. + 2.83729747948062).abs() < 1e-10);
}
#[test]
fn metal_smearing_conserves_particle_number_for_every_scheme() {
    let eps = vec![vec![-0.3, -0.01, 0.12, 0.4], vec![-0.2, 0.03, 0.17, 0.5]];
    let weights = [0.25, 0.75];
    for scheme in [
        Smearing::FermiDirac,
        Smearing::Gaussian,
        Smearing::MethfesselPaxton,
    ] {
        let mu = spectrum::fermi(&eps, &weights, 3.4, scheme, 0.06, 2.).unwrap();
        let count = eps
            .iter()
            .zip(weights)
            .map(|(e, w)| {
                2. * w
                    * e.iter()
                        .map(|e| scheme.occupation((e - mu) / 0.06))
                        .sum::<f64>()
            })
            .sum::<f64>();
        assert!((count - 3.4).abs() < 1e-10);
        assert!((scheme.occupation(1.7_f64) + scheme.occupation(-1.7_f64) - 1.).abs() < 1e-14);
    }
}
#[test]
fn reciprocal_mesh_reduction_preserves_orbit_weights() {
    let ctx = Context::new(Some(1), 1024 * 1024).unwrap();
    let rotation = [0, 1, 0, 1, 0, 0, 0, 0, 1];
    let mesh = spectrum::mesh(&ctx, [3, 3, 1], true, &[rotation], true).unwrap();
    assert_eq!(mesh.full.len(), 9);
    assert!(mesh.points.len() < 9);
    assert!((mesh.weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
    assert!(spectrum::mesh(&ctx, [2, 3, 1], false, &[rotation], true).is_err());
}
