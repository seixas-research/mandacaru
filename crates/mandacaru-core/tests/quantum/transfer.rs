use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_molecular::MolecularIntegrals;
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{properties, transfer, transfer::Frame, SolveOptions};
use nalgebra::DMatrix;

#[test]
fn molecular_transfer_tracks_orbital_signs_and_preserves_the_physical_density() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1, 1],
            vec![[4., 4., 3.3], [4., 4., 4.7]],
            [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
        let integrals = MolecularIntegrals::new(
            &context,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            Default::default(),
        )
        .unwrap();
        let old = integrals
            .mean_field("rhf", [1, 1], &Default::default())
            .unwrap();
        let mut new = integrals
            .mean_field("rhf", [1, 1], &Default::default())
            .unwrap();
        new.model_orbitals.column_mut(1).scale_mut(-1.);
        let old_model = old.model(&integrals).unwrap();
        let new_model = new.model(&integrals).unwrap();
        let old_problem = old_model
            .problem(&context, "jordan_wigner", true, false, true)
            .unwrap();
        let new_problem = new_model
            .problem(&context, "jordan_wigner", true, false, true)
            .unwrap();
        let index = old_problem
            .pool
            .iter()
            .position(|g| g.label == "S(0->1)")
            .unwrap();
        let parameters = [0.17];
        let indices = [index];
        let captured = transfer::capture(
            Frame {
                integrals: &integrals,
                reference: &old,
                model: &old_model,
                problem: &old_problem,
            },
            &indices,
            &parameters,
        )
        .unwrap();
        let seed = transfer::carry(
            &captured,
            Frame {
                integrals: &integrals,
                reference: &new,
                model: &new_model,
                problem: &new_problem,
            },
            0.9,
        )
        .unwrap();
        assert!(seed.accepted);
        assert!((seed.confidence - 1.).abs() < 1e-12);
        assert!((seed.parameters[0] + parameters[0]).abs() < 1e-14);
        let first = old_problem
            .prepare_state(&indices, &parameters, true)
            .unwrap();
        let second = new_problem
            .prepare_state(&seed.indices, &seed.parameters, true)
            .unwrap();
        let first = properties::spatial_rdms(
            &context,
            &old_problem.encoding,
            old_problem.register("test").unwrap(),
            first.as_slice(),
        )
        .unwrap();
        let second = properties::spatial_rdms(
            &context,
            &new_problem.encoding,
            new_problem.register("test").unwrap(),
            second.as_slice(),
        )
        .unwrap();
        let density = |reference: &DMatrix<C64>, one: &[C64]| {
            reference * DMatrix::from_row_slice(2, 2, one).transpose() * reference.adjoint()
        };
        assert!(
            (density(&old.model_orbitals, first.one.as_slice())
                - density(&new.model_orbitals, second.one.as_slice()))
            .norm()
                < 1e-12
        );
        let options = SolveOptions {
            adapt: true,
            ..Default::default()
        };
        let solved = new_problem
            .solve_sequence(&options, Some(&seed.parameters), Some(&seed.indices))
            .unwrap();
        assert!(solved.seed.as_ref().unwrap().success);
        assert!(solved.success);
        let independent = new_problem.solve(&options, None).unwrap();
        assert!((solved.energy - independent.energy).abs() < 1e-10);
    }
    assert_eq!(context.memory_used(), 0);
}

/// The handover of a float32 problem holds its angles and Hessian in float32 and carries them
/// under an orbital sign flip: the carried angle is the negated one exactly (a weight of one
/// times the angle), and the carried Hessian is the captured one under the same signs.
#[test]
fn a_float32_handover_carries_float32_angles_and_hessian_through_a_sign_flip() {
    use mandacaru_quantum::solver::Space;
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1, 1],
            vec![[4., 4., 3.3], [4., 4., 4.7]],
            [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
        let integrals = MolecularIntegrals::new(
            &context,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            Default::default(),
        )
        .unwrap();
        let old = integrals
            .mean_field("rhf", [1, 1], &Default::default())
            .unwrap();
        let mut new = integrals
            .mean_field("rhf", [1, 1], &Default::default())
            .unwrap();
        new.model_orbitals.column_mut(1).scale_mut(-1.);
        let old_model = old.model(&integrals).unwrap();
        let new_model = new.model(&integrals).unwrap();
        let old_problem = old_model
            .problem_in_as::<f32>(&context, "jordan_wigner", Space::Sector, false, true)
            .unwrap();
        let new_problem = new_model
            .problem_in_as::<f32>(&context, "jordan_wigner", Space::Sector, false, true)
            .unwrap();
        let index = old_problem
            .pool
            .iter()
            .position(|g| g.label == "S(0->1)")
            .unwrap();
        let parameters = [0.17f32];
        let captured = transfer::capture(
            Frame {
                integrals: &integrals,
                reference: &old,
                model: &old_model,
                problem: &old_problem,
            },
            &[index],
            &parameters,
        )
        .unwrap()
        .with_hessian(vec![2.5f32])
        .unwrap();
        let seed = transfer::carry(
            &captured,
            Frame {
                integrals: &integrals,
                reference: &new,
                model: &new_model,
                problem: &new_problem,
            },
            0.9,
        )
        .unwrap();
        assert!(seed.accepted);
        let angle: f32 = seed.parameters[0];
        let hessian: f32 = seed.hessian.as_ref().unwrap()[0];
        let weight_error = (f64::from(angle) + f64::from(parameters[0])).abs();
        let hessian_error = (f64::from(hessian) - 2.5).abs();
        let bound = 16. * f64::from(f32::EPSILON);
        println!("float32 handover: angle {weight_error:.3e}, Hessian {hessian_error:.3e} (bound {bound:.3e} per unit)");
        assert!(weight_error < bound * 0.17 && hessian_error < bound * 2.5);
        // The orbital overlaps are formed in float32 (sampled on the grid, normalized, matched):
        // the confidence of a pure sign flip is one to a few float32 roundings of the sampled sums.
        let confidence_error = (seed.confidence - 1.).abs();
        let confidence_bound = 256. * f64::from(f32::EPSILON);
        println!(
            "float32 handover: confidence {confidence_error:.3e} (bound {confidence_bound:.3e})"
        );
        assert!(confidence_error < confidence_bound);
        // A float64 donor seeds a float32 frame: each number is rounded once into float32.
        let wide_problem = old_model
            .problem_in_as::<f64>(&context, "jordan_wigner", Space::Sector, false, true)
            .unwrap();
        let wide = transfer::capture(
            Frame {
                integrals: &integrals,
                reference: &old,
                model: &old_model,
                problem: &wide_problem,
            },
            &[index],
            &[0.17f64],
        )
        .unwrap()
        .with_hessian(vec![2.5f64])
        .unwrap();
        let across = transfer::carry(
            &wide,
            Frame {
                integrals: &integrals,
                reference: &new,
                model: &new_model,
                problem: &new_problem,
            },
            0.9,
        )
        .unwrap();
        assert!(across.accepted);
        assert_eq!(across.parameters[0], -0.17f64 as f32);
        assert_eq!(across.hessian.as_ref().unwrap()[0], 2.5f32);
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn a_coupled_exchange_ansatz_follows_orbital_sign_flips() {
    // The default ADAPT pool is `ceo`: its handover must survive the arbitrary signs of the
    // displaced geometry's orbitals (2026-11-10: every H2O relaxation step refused it).
    let context = Context::new(Some(1), 256 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1, 1, 1, 1],
            vec![[6., 6., 3.6], [6., 6., 5.0], [6., 6., 6.4], [6., 6., 7.8]],
            [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
        let integrals = MolecularIntegrals::new(
            &context,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            Default::default(),
        )
        .unwrap();
        let old = integrals
            .mean_field("rhf", [2, 2], &Default::default())
            .unwrap();
        let mut new = integrals
            .mean_field("rhf", [2, 2], &Default::default())
            .unwrap();
        new.model_orbitals.column_mut(1).scale_mut(-1.);
        new.model_orbitals.column_mut(2).scale_mut(-1.);
        let old_model = old.model(&integrals).unwrap();
        let new_model = new.model(&integrals).unwrap();
        let mut old_problem = old_model
            .problem(&context, "jordan_wigner", true, false, true)
            .unwrap();
        let mut new_problem = new_model
            .problem(&context, "jordan_wigner", true, false, true)
            .unwrap();
        old_problem.use_pool("ceo", true).unwrap();
        new_problem.use_pool("ceo", true).unwrap();
        let labels: Vec<&str> = old_problem.pool.iter().map(|g| g.label.as_str()).collect();
        let pick = |pattern: &str, nth: usize| {
            labels
                .iter()
                .enumerate()
                .filter(|(_, l)| l.starts_with("CEO[") && l.contains(pattern))
                .nth(nth)
                .unwrap()
                .0
        };
        let indices = [
            pick("{S(", 1),
            pick(")+D(", 0),
            pick(")-D(", 3),
            pick("{S(", 4),
            pick(")+D(", 7),
        ];
        let parameters = [0.21, -0.13, 0.08, 0.05, -0.11];
        let frame = |reference, model, problem| Frame {
            integrals: &integrals,
            reference,
            model,
            problem,
        };
        // A previous Hessian approximation travels with the ansatz, conjugated by the sign each
        // angle took: the new problem is the old one in flipped orbitals, so its gradient is the
        // old one times those signs and its Hessian `S H S`.
        let hessian: Vec<f64> = (0..25)
            .map(|k| 1. + (k / 5 + k % 5) as f64 * 0.1 + if k % 6 == 0 { 2. } else { 0. })
            .collect();
        let captured =
            transfer::capture(frame(&old, &old_model, &old_problem), &indices, &parameters)
                .unwrap()
                .with_hessian(hessian.clone())
                .unwrap();
        let seed = transfer::carry(&captured, frame(&new, &new_model, &new_problem), 0.9).unwrap();
        assert!(seed.accepted, "{}", seed.reason);
        assert_eq!(seed.indices, indices);
        assert!(seed
            .parameters
            .iter()
            .zip(&parameters)
            .any(|(a, b)| (a + b).abs() < 1e-14));
        let signs: Vec<f64> = seed
            .parameters
            .iter()
            .zip(&parameters)
            .map(|(a, b)| (a / b).round())
            .collect();
        assert!(signs.iter().all(|s| s.abs() == 1.) && signs.iter().any(|&s| s < 0.));
        let carried = seed
            .hessian
            .as_ref()
            .expect("the previous Hessian is carried");
        for i in 0..5 {
            for j in 0..5 {
                assert_eq!(carried[i * 5 + j], hessian[i * 5 + j] * signs[i] * signs[j]);
            }
        }
        let (g_old, g_new) = (
            old_problem
                .evaluate(&indices, &parameters, true)
                .unwrap()
                .gradient,
            new_problem
                .evaluate(&seed.indices, &seed.parameters, true)
                .unwrap()
                .gradient,
        );
        for i in 0..5 {
            assert!(
                (g_new[i] - signs[i] * g_old[i]).abs() < 1e-10,
                "{i}: {} vs {}",
                g_new[i],
                signs[i] * g_old[i]
            );
        }
        assert!(
            transfer::capture(frame(&old, &old_model, &old_problem), &indices, &parameters)
                .unwrap()
                .with_hessian(vec![0.; 24])
                .is_err()
        );
        let first = old_problem.evaluate(&indices, &parameters, false).unwrap();
        let second = new_problem
            .evaluate(&seed.indices, &seed.parameters, false)
            .unwrap();
        assert!(
            (first.energy - second.energy).abs() < 1e-11,
            "{} vs {}",
            first.energy,
            second.energy
        );
        let rdm = |problem: &mandacaru_quantum::QuantumProblem,
                   state: &mandacaru_algebra::State| {
            properties::spatial_rdms(
                &context,
                &problem.encoding,
                problem.register("test").unwrap(),
                state.as_slice(),
            )
            .unwrap()
        };
        let (a, b) = (
            rdm(&old_problem, &first.state),
            rdm(&new_problem, &second.state),
        );
        let density = |reference: &DMatrix<C64>, one: &[C64]| {
            reference * DMatrix::from_row_slice(4, 4, one).transpose() * reference.adjoint()
        };
        assert!(
            (density(&old.model_orbitals, a.one.as_slice())
                - density(&new.model_orbitals, b.one.as_slice()))
            .norm()
                < 1e-11
        );
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn captured_handover_releases_the_previous_frame_before_the_next_budgeted_build() {
    use mandacaru_math::{Error, Result};
    use mandacaru_molecular::{transform::Model, MeanField};
    use mandacaru_quantum::QuantumProblem;
    use std::sync::Arc;
    struct Calculation {
        integrals: MolecularIntegrals,
        reference: MeanField,
        model: Arc<Model>,
        problem: QuantumProblem,
    }
    fn build(ctx: &Context) -> Result<Calculation> {
        let geometry = Geometry::new(
            vec![1, 1],
            vec![[4., 4., 3.3], [4., 4., 4.7]],
            [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
            [false; 3],
            LengthUnit::Bohr,
        )?;
        let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false)?;
        let integrals = MolecularIntegrals::new(
            ctx,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            Default::default(),
        )?;
        let reference = integrals.mean_field("rhf", [1, 1], &Default::default())?;
        let model = reference.model(&integrals)?;
        let problem = model.problem(ctx, "jordan_wigner", true, false, true)?;
        Ok(Calculation {
            integrals,
            reference,
            model,
            problem,
        })
    }
    fn frame(calculation: &Calculation) -> Frame<'_> {
        Frame {
            integrals: &calculation.integrals,
            reference: &calculation.reference,
            model: &calculation.model,
            problem: &calculation.problem,
        }
    }
    let measure = Context::new(Some(1), 64 << 20).unwrap();
    let previous = build(&measure).unwrap();
    let retained = measure.memory_used();
    let handover = transfer::capture(frame(&previous), &[0], &[0.1]).unwrap();
    let peak = measure.memory_peak();
    drop(previous);
    let small = measure.memory_used();
    assert!(
        small * 4 < retained,
        "handover {small}, complete frame {retained}"
    );
    drop(handover);
    assert_eq!(measure.memory_used(), 0);
    let ctx = Context::new(Some(1), peak + small + 1024).unwrap();
    {
        let previous = build(&ctx).unwrap();
        let handover = transfer::capture(frame(&previous), &[0], &[0.1]).unwrap();
        let before = ctx.memory_used();
        assert!(matches!(build(&ctx), Err(Error::Budget { .. })));
        assert_eq!(ctx.memory_used(), before);
        drop(previous);
        let current = build(&ctx).unwrap();
        let seed = transfer::carry(&handover, frame(&current), 0.9).unwrap();
        assert!(seed.accepted);
        assert!((seed.confidence - 1.).abs() < 1e-12);
        assert_eq!(seed.indices, [0]);
        assert_eq!(seed.parameters, [0.1]);
        assert!(!seed.incompatible);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn an_incompatible_system_is_told_apart_from_a_geometry_whose_overlaps_are_refused() {
    use mandacaru_molecular::{transform::Model, MeanField};
    use mandacaru_quantum::QuantumProblem;
    use std::sync::Arc;
    struct Calculation {
        integrals: MolecularIntegrals,
        reference: MeanField,
        model: Arc<Model>,
        problem: QuantumProblem,
    }
    fn build(ctx: &Context, positions: &[[f64; 3]]) -> Calculation {
        let geometry = Geometry::new(
            vec![1; positions.len()],
            positions.to_vec(),
            [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
        let integrals = MolecularIntegrals::new(
            ctx,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            Default::default(),
        )
        .unwrap();
        // H2 and H3+ both hold two electrons.
        let reference = integrals
            .mean_field("rhf", [1, 1], &Default::default())
            .unwrap();
        let model = reference.model(&integrals).unwrap();
        let problem = model
            .problem(ctx, "jordan_wigner", true, false, true)
            .unwrap();
        Calculation {
            integrals,
            reference,
            model,
            problem,
        }
    }
    fn frame(calculation: &Calculation) -> Frame<'_> {
        Frame {
            integrals: &calculation.integrals,
            reference: &calculation.reference,
            model: &calculation.model,
            problem: &calculation.problem,
        }
    }
    let context = Context::new(Some(1), 256 << 20).unwrap();
    {
        let bond = [[4., 4., 3.3], [4., 4., 4.7]];
        let donor = build(&context, &bond);
        let handover = transfer::capture(frame(&donor), &[0], &[0.1]).unwrap();
        // Another atomic composition: the two systems cannot exchange an ansatz.
        let triangle = build(&context, &[[4., 4., 2.6], [4., 4., 4.], [4., 4., 5.4]]);
        let seed = transfer::carry(&handover, frame(&triangle), 0.9).unwrap();
        assert!(!seed.accepted && seed.incompatible);
        assert!(seed.indices.is_empty() && seed.parameters.is_empty());
        assert!(
            seed.reason.contains("atomic composition"),
            "{}",
            seed.reason
        );
        // The same atoms at a stretched bond, with a threshold the matched overlap cannot reach:
        // refused, but a refusal of this geometry, not of the system.
        let stretched = build(&context, &[[4., 4., 2.6], [4., 4., 5.4]]);
        let seed = transfer::carry(&handover, frame(&stretched), 1.).unwrap();
        assert!(!seed.accepted && !seed.incompatible);
        assert!(seed.confidence > 0. && seed.confidence < 1.);
        // The matching geometry is accepted and compatible.
        let same = build(&context, &bond);
        let seed = transfer::carry(&handover, frame(&same), 0.9).unwrap();
        assert!(seed.accepted && !seed.incompatible);
    }
    assert_eq!(context.memory_used(), 0);
}
