//! The SCF density projected onto the molecule's point group (`ScfOptions::symmetrize`,
//! `molecular::scf::symmetrize`), on the aligned HAO water: the projection keeps the SCF in C2v
//! where the unprojected state breaks both mirrors, leaves a state that is already symmetric
//! unchanged, records the group it projected onto, and refuses by name a molecule or a route it
//! cannot serve.
use crate::point_group_support::{
    aligned_water, defect, grid_operation, hao_molecule, irreps_of, real, sizes, tilted_water,
    CENTER, WATER_OPERATIONS,
};

use mandacaru_math::Context;
use mandacaru_molecular::{MeanField, MolecularIntegrals, ProjectionGroup, ScfOptions};
use nalgebra::DMatrix;

/// The closed-shell water SCF at the tight tolerance of the SD-10 runs, projected or not.
fn water_scf(base: &MolecularIntegrals, symmetrize: bool) -> MeanField {
    base.mean_field(
        "rhf",
        [5, 5],
        &ScfOptions {
            tolerance: 1e-12,
            symmetrize,
            ..Default::default()
        },
    )
    .unwrap()
}

/// `max |U M U^T - M|` of the Fock matrix (rebuilt from the orbitals and their levels, as the SD-10
/// run does) and of the density under each operation of the water's C2v, by the grid itself:
/// independent of the sampled representations the projection uses.
fn water_violations(base: &MolecularIntegrals, state: &MeanField) -> Vec<(&'static str, f64, f64)> {
    let coefficients = real(&state.coefficients[0]);
    let fock = &coefficients
        * DMatrix::from_diagonal(&nalgebra::DVector::from_vec(state.energies[0].clone()))
        * coefficients.transpose();
    let density = real(&state.densities[0]);
    WATER_OPERATIONS
        .iter()
        .map(|&(name, flips)| {
            let u = grid_operation(base, flips);
            let (moved_fock, _) = defect(&u, &fock);
            let moved_density = (&u * &density * u.transpose() - &density).amax();
            (name, moved_fock, moved_density)
        })
        .collect()
}

#[test]
fn symmetrization_keeps_the_coarse_water_scf_in_c2v() {
    // SD-10: at 0.35 Angstrom the unprojected closed-shell state breaks both mirrors (Fock moved by
    // 0.62) although every one-body operator keeps them. With the density projected onto the
    // point group the converged Fock matrix keeps all three operations and every orbital has an
    // irrep. Both energies and the stability of both states are printed, not asserted: the
    // projected state is a stationary point of the symmetric subspace, which need not be the
    // lower one.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.35);
        let off = water_scf(&base, false);
        let on = water_scf(&base, true);
        println!(
            "off: converged {} iterations {} E {:.12} Ha; stability {:?}",
            off.converged,
            off.iterations.len(),
            off.electronic_energy,
            base.stability(&off)
        );
        println!(
            "on:  converged {} iterations {} E {:.12} Ha; stability {:?}",
            on.converged,
            on.iterations.len(),
            on.electronic_energy,
            base.stability(&on)
        );
        println!(
            "on minus off: {:.6e} Ha; orbital energies on {:?}; occupation {}; last iteration {:?}",
            on.electronic_energy - off.electronic_energy,
            on.energies[0],
            on.occupation_label(),
            on.iterations.last()
        );
        for (name, fock, density) in water_violations(&base, &off) {
            println!("off {name}: Fock moved {fock:.3e}, density moved {density:.3e}");
        }
        let violations = water_violations(&base, &on);
        for (name, fock, density) in &violations {
            println!("on  {name}: Fock moved {fock:.3e}, density moved {density:.3e}");
        }
        assert!(on.converged, "the projected SCF did not converge");
        for (name, fock, density) in &violations {
            assert!(*fock < 1e-8, "{name}: the Fock moved by {fock:.3e}");
            assert!(
                *density < 1e-8,
                "{name}: the density moved by {density:.3e}"
            );
        }
        let (sym, irreps) = irreps_of(&base, &on);
        println!(
            "on: multiplets {:?}, labels {:?}, violation {:.3e}",
            sizes(&sym),
            irreps.labels,
            irreps.violation
        );
        assert!(
            (0..7).all(|p| irreps.orbital[p].is_some()),
            "every orbital has a signature: {:?}",
            irreps.labels
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn symmetrization_leaves_an_already_symmetric_state_unchanged() {
    // At 0.20 Angstrom the unprojected state is already C2v (SD-10), so the projection removes
    // nothing: the two SCFs reach the same energy. The state records the group it projected onto
    // (the run log reads it); an unprojected state records none.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.20);
        let off = water_scf(&base, false);
        let on = water_scf(&base, true);
        let gap = (on.electronic_energy - off.electronic_energy).abs();
        println!(
            "off E {:.12} Ha ({} iterations), on E {:.12} Ha ({} iterations), |difference| {gap:.3e}",
            off.electronic_energy,
            off.iterations.len(),
            on.electronic_energy,
            on.iterations.len()
        );
        assert!(off.converged && on.converged);
        assert!(gap < 1e-10, "the projected energy moved by {gap:.3e} Ha");
        assert_eq!(off.projection, None);
        let group = on.projection.as_ref().expect("the projection is recorded");
        assert_eq!(
            *group,
            ProjectionGroup {
                label: "C2v".into(),
                order: 4,
                continuous: false,
            }
        );
        assert_eq!(group.describe(), "C2v, order 4");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The text of the refusal of `result`, which must be an `Unsupported` error.
fn refusal(result: mandacaru_math::Result<MeanField>) -> String {
    match result {
        Err(mandacaru_math::Error::Unsupported(text)) => text,
        Err(other) => panic!("not the refusal by name: {other}"),
        Ok(_) => panic!("the request was not refused"),
    }
}

#[test]
fn symmetrization_refuses_a_molecule_the_grid_does_not_keep_symmetric() {
    // A water turned off the grid's axes keeps its C2v (the operations are found from the atoms),
    // but the grid's overlap does not keep the operations: the sampled representation of a mirror
    // is not orthogonal (measured once: 8.7e-4 on operation 3 of 4 at 0.35 Angstrom), so the
    // projection would use a matrix the operators do not obey. The SCF refuses by name, at the
    // orthogonality gate, before building any integral.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = tilted_water(&ctx, 0.35, 0.4);
        let text = refusal(base.mean_field(
            "rhf",
            [5, 5],
            &ScfOptions {
                symmetrize: true,
                ..Default::default()
            },
        ));
        println!("tilted water: {text}");
        assert!(text.contains("symmetrize=True"), "{text}");
        assert!(text.contains("not a real orthogonal matrix"), "{text}");
        assert!(text.contains("of the point group C2v"), "{text}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn symmetrization_refuses_a_molecule_with_no_point_group_to_project_onto() {
    // Four atoms off every plane and every axis have only the identity: the projection would
    // average over one operation and change nothing, so the request is refused by name instead
    // of running as a silent no-op.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = hao_molecule(
            &ctx,
            vec![8, 1, 1, 1],
            vec![
                [CENTER, CENTER, CENTER],
                [CENTER - 0.7569, CENTER, CENTER + 0.5859],
                [CENTER + 0.8569, CENTER + 0.2, CENTER + 0.5859],
                [CENTER + 0.1, CENTER + 0.9, CENTER - 0.5],
            ],
            0.35,
        );
        let text = refusal(base.mean_field(
            "rhf",
            [5, 5],
            &ScfOptions {
                symmetrize: true,
                ..Default::default()
            },
        ));
        println!("no symmetry: {text}");
        assert!(text.contains("symmetrize=True"), "{text}");
        assert!(
            text.contains("no point group to project onto") && text.contains("only the identity"),
            "{text}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn symmetrization_refuses_the_routes_it_does_not_project() {
    // Only restricted Hartree-Fock is projected: the others raise by name, never ignore the flag.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.35);
        let options = ScfOptions {
            symmetrize: true,
            ..Default::default()
        };
        for method in ["uhf", "ghf"] {
            let text = refusal(base.mean_field(method, [5, 5], &options));
            assert!(
                text.contains("restricted Hartree-Fock (rhf) only"),
                "{method}: {text}"
            );
        }
        let text = refusal(base.kohn_sham("lda", [5, 5], false, &options));
        assert!(text.contains("Kohn-Sham does not project"), "{text}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
