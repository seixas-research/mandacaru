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

/// The closed-shell water SCF at a tight tolerance, projected or not.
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

/// `max |U M U^T - M|` of the Fock matrix (rebuilt from the orbitals and their levels) and of the density under each operation of the water's C2v, by the grid itself:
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
    // At 0.35 Angstrom the unprojected closed-shell state breaks both mirrors (Fock moved by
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
    // At 0.20 Angstrom the unprojected state is already C2v, so the projection removes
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
            (group.label.as_str(), group.order, group.continuous),
            ("C2v", 4, false)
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
    // The collinear densities are projected (restricted and unrestricted, Hartree-Fock and
    // Kohn-Sham); the generalized and spinor states, the noncollinear route and a hybrid
    // functional raise by name, never ignore the flag.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.35);
        let options = ScfOptions {
            symmetrize: true,
            ..Default::default()
        };
        let text = refusal(base.mean_field("ghf", [5, 5], &options));
        assert!(text.contains("generalized or spinor state"), "{text}");
        let text = refusal(base.spinor_kohn_sham("lda", 10, &options));
        assert!(text.contains("spinor Kohn-Sham does not project"), "{text}");
        let text = refusal(base.spinor_kohn_sham_noncollinear(
            "lda",
            0,
            &[[0., 0., 1.], [0., 0., 0.], [0., 0., 0.]],
            None,
            &options,
        ));
        assert!(
            text.contains("noncollinear spinor Kohn-Sham does not project"),
            "{text}"
        );
        let text = refusal(base.kohn_sham("hse06", [5, 5], false, &options));
        assert!(text.contains("hse06 takes exact exchange"), "{text}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The largest `max |U rho_s U^T - rho_s|` of the spin densities of `state` under the operations
/// `flips` of the grid, independent of the sampled representations the projection uses.
fn density_violation(base: &MolecularIntegrals, state: &MeanField, flips: [bool; 3]) -> f64 {
    let u = grid_operation(base, flips);
    state
        .densities
        .iter()
        .map(|d| {
            let d = real(d);
            (&u * &d * u.transpose() - &d).amax()
        })
        .fold(0f64, f64::max)
}

/// Kohn-Sham `functional` of `base` with the projection off and on, for a state that already
/// keeps its group: the energies agree to 1e-8 Ha, the projected density commutes with every one
/// of `operations` by the grid's own operators to 1e-10, and only the projected state records the
/// group (`group`).
fn assert_kohn_sham_keeps_group(
    base: &MolecularIntegrals,
    functional: &str,
    particles: [usize; 2],
    operations: &[(&str, [bool; 3])],
    group: &str,
) {
    let run = |symmetrize: bool| {
        base.kohn_sham(
            functional,
            particles,
            false,
            &ScfOptions {
                symmetrize,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let (off, on) = (run(false), run(true));
    let gap = (on.electronic_energy - off.electronic_energy).abs();
    println!(
        "{functional} off E {:.12} Ha ({} iterations), on E {:.12} Ha ({} iterations), |difference| {gap:.3e}",
        off.electronic_energy,
        off.iterations.len(),
        on.electronic_energy,
        on.iterations.len()
    );
    assert!(off.converged && on.converged);
    assert!(
        gap < 1e-8,
        "{functional}: the projected energy moved by {gap:.3e} Ha"
    );
    for (name, flips) in operations {
        let moved = density_violation(base, &on, *flips);
        println!("{functional} on {name}: density moved {moved:.3e}");
        assert!(
            moved < 1e-10,
            "{functional} {name}: the density moved by {moved:.3e}"
        );
    }
    assert_eq!(off.projection, None);
    assert_eq!(
        on.projection.as_ref().map(ProjectionGroup::describe),
        Some(group.to_string())
    );
}

#[test]
fn symmetrization_leaves_a_symmetric_kohn_sham_state_unchanged() {
    // At 0.20 Angstrom the unprojected LDA water already keeps C2v, and a PBE hydrogen molecule
    // keeps its D2h subgroup, so the projection removes nothing: the energies agree and the
    // densities commute with every operation of the group. (PBE on the water anneals its
    // occupations on this grid and takes over a minute with or without the projection, so the
    // GGA runs on the small molecule.)
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let water = aligned_water(&ctx, 0.20);
        assert_kohn_sham_keeps_group(&water, "lda", [5, 5], &WATER_OPERATIONS, "C2v, order 4");
        let hydrogen = hao_molecule(
            &ctx,
            vec![1, 1],
            vec![
                [CENTER - 0.37, CENTER, CENTER],
                [CENTER + 0.37, CENTER, CENTER],
            ],
            0.20,
        );
        assert_kohn_sham_keeps_group(
            &hydrogen,
            "pbe",
            [1, 1],
            &[("sigma_yz (x to -x)", [true, false, false])],
            "D*h, order 8 (its exact finite subgroup)",
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn symmetrization_leaves_the_unrestricted_water_cation_unchanged_in_c2v() {
    // The doublet water cation (2B1, no degenerate shell) keeps C2v at 0.20 Angstrom: both spin
    // densities, which differ, are projected by the same operations and the energy is the
    // unprojected one.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.20);
        let run = |symmetrize: bool| {
            base.mean_field(
                "uhf",
                [5, 4],
                &ScfOptions {
                    tolerance: 1e-10,
                    symmetrize,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let (off, on) = (run(false), run(true));
        let gap = (on.electronic_energy - off.electronic_energy).abs();
        println!(
            "UHF off E {:.12} Ha ({} iterations), on E {:.12} Ha ({} iterations), |difference| {gap:.3e}",
            off.electronic_energy,
            off.iterations.len(),
            on.electronic_energy,
            on.iterations.len()
        );
        for (name, flips) in WATER_OPERATIONS {
            println!(
                "{name}: off density moved {:.3e}, on {:.3e}",
                density_violation(&base, &off, flips),
                density_violation(&base, &on, flips)
            );
        }
        assert!(off.converged && on.converged);
        assert!(gap < 1e-8, "the projected UHF energy moved by {gap:.3e} Ha");
        for (name, flips) in WATER_OPERATIONS {
            let moved = density_violation(&base, &on, flips);
            assert!(moved < 1e-10, "{name}: a spin density moved by {moved:.3e}");
        }
        // The two spins do differ (it is a doublet): the projection did not merge them.
        let spin = (&on.densities[0] - &on.densities[1]).norm();
        assert!(spin > 1e-2, "the spin densities coincide: {spin:.3e}");
        assert_eq!(
            on.projection.as_ref().map(ProjectionGroup::describe),
            Some("C2v, order 4".to_string())
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn symmetrization_of_a_spin_broken_unrestricted_pair_returns_the_symmetric_state() {
    // The case that decides whether an unrestricted state is projected or refused: stretched H2
    // (2.0 Angstrom, along x) has a broken-symmetry UHF state whose spin densities each break the
    // inversion (alpha on one atom, beta on the other) while their sum keeps it. Projecting each
    // spin by the same operations does not refuse; it carries the SCF to the symmetric, spin
    // unpolarized state, which is higher in energy: the option is a constraint, and the
    // unconstrained state stays reachable with it off.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = hao_molecule(
            &ctx,
            vec![1, 1],
            vec![
                [CENTER - 1.0, CENTER, CENTER],
                [CENTER + 1.0, CENTER, CENTER],
            ],
            0.20,
        );
        let run = |symmetrize: bool| {
            base.mean_field(
                "uhf",
                [1, 1],
                &ScfOptions {
                    tolerance: 1e-10,
                    symmetrize,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let (off, on) = (run(false), run(true));
        let flips = [true, false, false];
        let total = |state: &MeanField| {
            let u = grid_operation(&base, flips);
            let d = real(&(&state.densities[0] + &state.densities[1]));
            (&u * &d * u.transpose() - &d).amax()
        };
        let spin_density = |state: &MeanField| (&state.densities[0] - &state.densities[1]).norm();
        println!(
            "off: converged {} E {:.12} Ha, spin density {:.3e}, per-spin inversion defect {:.3e}, total {:.3e}",
            off.converged,
            off.electronic_energy,
            spin_density(&off),
            density_violation(&base, &off, flips),
            total(&off)
        );
        println!(
            "on:  converged {} E {:.12} Ha, spin density {:.3e}, per-spin inversion defect {:.3e}, total {:.3e}; {} iterations",
            on.converged,
            on.electronic_energy,
            spin_density(&on),
            density_violation(&base, &on, flips),
            total(&on),
            on.iterations.len()
        );
        assert!(off.converged && on.converged);
        assert!(
            density_violation(&base, &off, flips) > 1e-2,
            "the unconstrained state is not spin broken"
        );
        assert!(
            total(&off) < 1e-6,
            "the unconstrained total density breaks the group"
        );
        assert!(density_violation(&base, &on, flips) < 1e-10);
        assert!(
            spin_density(&on) < 1e-6,
            "the projected state is spin polarized"
        );
        assert!(on.electronic_energy > off.electronic_energy + 1e-3);
    }
    assert_eq!(ctx.memory_used(), 0);
}
