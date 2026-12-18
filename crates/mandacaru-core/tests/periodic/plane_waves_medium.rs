//! The medium of a crystal without an orbital basis (`create_medium_setup`, `medium_in`): the
//! density-level tables the orbital crystal of the same request holds, bit for bit, and the k
//! points as labels and weights, with no matrix.

use crate::setup_support;
use mandacaru_math::{storage::Precision, Context};
use mandacaru_periodic::setup::parse::{create_medium_setup, create_setup};

#[test]
fn the_medium_of_silicon_holds_the_constants_and_tables_of_the_orbital_crystal() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    {
        let (input, datasets) = setup_support::silicon().input(&ctx);
        let orbital = create_setup(&ctx, input.clone(), datasets.clone())
            .unwrap()
            .build(&ctx)
            .unwrap();
        let setup = create_medium_setup(&ctx, input, datasets).unwrap();
        assert!(!setup.has_orbitals());
        let medium = setup.medium_in::<f64>(&ctx).unwrap();
        assert!(orbital.m > 0);
        assert_eq!(medium.m, 0);
        assert_eq!((medium.p, medium.channels), (orbital.p, orbital.channels));
        for (name, a, b) in [
            ("eion", medium.eion, orbital.eion),
            ("ion_constant", medium.ion_constant, orbital.ion_constant),
            ("constant", medium.constant, orbital.constant),
            ("reference", medium.reference, orbital.reference),
            ("electrons", medium.electrons, orbital.electrons),
        ] {
            assert_eq!(a.to_bits(), b.to_bits(), "{name}: {a:?} against {b:?}");
        }
        assert!(medium.electrons == 8.);
        assert_eq!(medium.kernel.as_slice(), orbital.kernel.as_slice());
        assert_eq!(medium.ion.as_slice(), orbital.ion.as_slice());
        assert_eq!(medium.core.as_slice(), orbital.core.as_slice());
        assert_eq!(medium.initial.as_slice(), orbital.initial.as_slice());
        assert_eq!(medium.initial_q.as_slice(), orbital.initial_q.as_slice());
        assert_eq!(medium.u.as_slice(), orbital.u.as_slice());
        assert_eq!(medium.uion.as_slice(), orbital.uion.as_slice());
        assert_eq!(medium.linear.as_slice(), orbital.linear.as_slice());
        assert_eq!(medium.blocks.as_slice(), orbital.blocks.as_slice());
        assert_eq!(medium.qsym.as_slice(), orbital.qsym.as_slice());
        assert_eq!(medium.permutations.len(), orbital.permutations.len());
        // The k points are the same labels with the same weights and no matrix.
        assert_eq!(medium.points.len(), orbital.points.len());
        for (a, b) in medium.points.iter().zip(&orbital.points) {
            assert_eq!((a.k, a.fractional, a.weight), (b.k, b.fractional, b.weight));
            assert_eq!(a.overlap.nrows(), 0);
            assert_eq!(a.fixed.nrows(), 0);
            assert_eq!(a.projections.nrows(), 0);
        }
        let weights: f64 = medium.points.iter().map(|k| k.weight).sum();
        assert!((weights - 1.).abs() < 1e-12);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_electrostatic_energy_of_the_superposed_atoms_is_finite_negative_and_the_same() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    {
        let (input, datasets) = setup_support::silicon().input(&ctx);
        let orbital = create_setup(&ctx, input.clone(), datasets.clone())
            .unwrap()
            .build(&ctx)
            .unwrap();
        let medium = create_medium_setup(&ctx, input, datasets)
            .unwrap()
            .medium_in::<f64>(&ctx)
            .unwrap();
        let energy = medium.atomic_electrostatic_energy().unwrap();
        println!("silicon electrostatic energy of the superposed atoms {energy:?} Ha");
        assert!(energy.is_finite() && energy < 0.);
        assert_eq!(
            energy.to_bits(),
            orbital.atomic_electrostatic_energy().unwrap().to_bits()
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_float32_medium_is_float32_throughout_and_agrees_to_its_rounding() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    {
        let (input, datasets) = setup_support::silicon().input(&ctx);
        let setup = create_medium_setup(&ctx, input, datasets).unwrap();
        let wide = setup.medium_in::<f64>(&ctx).unwrap();
        // The type is the evidence that no table is float64: `Crystal<f32>` stores `f32` buffers
        // and the constants are `f32`; the values are the float64 ones rounded once.
        let narrow: mandacaru_periodic::Crystal<f32> = setup.medium_in::<f32>(&ctx).unwrap();
        assert_eq!(narrow.precision, Precision::Float32);
        assert_eq!(narrow.m, 0);
        assert_eq!(narrow.eion, wide.eion as f32);
        assert_eq!(narrow.constant, wide.constant as f32);
        assert_eq!(narrow.kernel.as_slice().len(), wide.kernel.as_slice().len());
        for (a, b) in narrow.kernel.as_slice().iter().zip(wide.kernel.as_slice()) {
            assert_eq!(*a, *b as f32);
        }
        let a = narrow.atomic_electrostatic_energy().unwrap();
        let b = wide.atomic_electrostatic_energy().unwrap();
        let bound = 16. * f64::from(f32::EPSILON) * b.abs().max(1.);
        println!("float32 electrostatic energy {a:?} against {b:?}: bound {bound:.3e}");
        assert!((f64::from(a) - b).abs() < bound);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_medium_and_the_orbital_crystal_refuse_each_others_builds_and_what_is_not_built() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let (input, datasets) = setup_support::silicon().input(&ctx);
    let orbital = create_setup(&ctx, input.clone(), datasets.clone()).unwrap();
    assert!(orbital.has_orbitals());
    let refused = orbital.medium_in::<f64>(&ctx).err().unwrap().to_string();
    assert!(refused.contains("create_medium_setup"), "{refused}");
    let setup = create_medium_setup(&ctx, input.clone(), datasets.clone()).unwrap();
    let refused = setup.build(&ctx).err().unwrap().to_string();
    assert!(refused.contains("medium_in"), "{refused}");
    let mut spinor = input.clone();
    spinor.spinor = true;
    let refused = create_medium_setup(&ctx, spinor, datasets.clone())
        .err()
        .unwrap()
        .to_string();
    assert!(refused.contains("spinor"), "{refused}");
    let mut hybrid = input;
    hybrid.functional = "hse06".into();
    let refused = create_medium_setup(&ctx, hybrid, datasets)
        .err()
        .unwrap()
        .to_string();
    assert!(refused.contains("hybrid"), "{refused}");
}
