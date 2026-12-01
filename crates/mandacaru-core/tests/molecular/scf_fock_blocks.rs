//! The Fock matrix of a symmetrized SCF diagonalized irrep by irrep (`ScfOptions::symmetrize`,
//! `molecular::scf::symmetrize`), on the aligned HAO water and the hydrogen molecule: the block
//! dimensions the state records are the irrep counts the orbitals are measured to have, the orbital
//! irreps and the energies are those of the plain SCF at a grid where it already keeps the group,
//! and the blocked orbitals are exactly adapted. The blocked-against-whole comparison on the same
//! operations is a unit test (`scf/symmetrize/tests.rs`), which can reach the unblocked path.
use crate::point_group_support::{
    aligned_water, defect, grid_operation, hao_molecule, irreps_of, real, CENTER, WATER_OPERATIONS,
};

use mandacaru_math::Context;
use mandacaru_molecular::{FockBlocking, MeanField, MolecularIntegrals, ScfOptions};
use nalgebra::{DMatrix, DVector};

/// The block dimensions of `state` and its record's own cost line, printed: the number of basis
/// functions of each irrep of the subgroup (by the signature bits), with `sum n^3` against `n^3`.
fn dimensions_of(label: &str, base: &MolecularIntegrals, state: &MeanField) -> Vec<usize> {
    let group = state.projection.as_ref().expect("a projected state");
    let FockBlocking::Blocked { order, dimensions } = &group.blocking else {
        panic!(
            "{label}: the Fock matrix was not blocked: {:?}",
            group.blocking
        );
    };
    let cubes: usize = dimensions.iter().map(|d| d.pow(3)).sum();
    let whole = base.m().pow(3);
    assert_eq!(dimensions.iter().sum::<usize>(), base.m(), "{label}");
    println!(
        "{label}: {} order {} subgroup {order}, {} functions in blocks {dimensions:?} (signature \
         bits); sum n^3 = {cubes} against n^3 = {whole}",
        group.label,
        group.order,
        base.m()
    );
    dimensions.clone()
}

/// The number of orbitals of each irrep of the subgroup the orbitals of `state` are measured to
/// have, by the signature bits, with the printed names: `A1:3 A2:0 B1:1 B2:3`.
fn measured_counts(base: &MolecularIntegrals, state: &MeanField, label: &str) -> Vec<usize> {
    let (_, irreps) = irreps_of(base, state);
    let mut counts = vec![0; irreps.irrep_names.len()];
    for signature in &irreps.orbital {
        counts[signature
            .as_ref()
            .expect("every orbital has a signature")
            .bits()] += 1;
    }
    let text: Vec<String> = irreps
        .irrep_names
        .iter()
        .zip(&counts)
        .map(|(name, count)| format!("{name}:{count}"))
        .collect();
    println!(
        "{label}: orbitals by irrep {}; labels {:?}; violation {:.3e}",
        text.join(" "),
        irreps.labels,
        irreps.violation
    );
    counts
}

/// The orbital irreps (the label of each orbital) of `state`.
fn labels_of(base: &MolecularIntegrals, state: &MeanField) -> Vec<String> {
    irreps_of(base, state).1.labels
}

/// The largest `max |U^T F U - F|` over the three operations of the water's C2v, of the Fock
/// matrix rebuilt from the orbitals and levels of channel `channel` of `state` by the grid itself.
fn fock_violation(base: &MolecularIntegrals, state: &MeanField, channel: usize) -> f64 {
    let c = real(&state.coefficients[channel]);
    let fock = &c
        * DMatrix::from_diagonal(&DVector::from_vec(state.energies[channel].clone()))
        * c.transpose();
    WATER_OPERATIONS
        .iter()
        .map(|&(_, flips)| defect(&grid_operation(base, flips), &fock).0)
        .fold(0f64, f64::max)
}

#[test]
fn the_restricted_water_fock_is_blocked_by_the_irreps_the_orbitals_have() {
    // At 0.20 Angstrom the unprojected water already keeps C2v, so the plain SCF is the
    // reference of the blocked, projected one: the same energy to 1e-10 Ha and the same irrep for
    // every orbital. The blocks hold as many functions per irrep as the orbitals have.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.20);
        let run = |symmetrize: bool| {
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
        };
        let (off, on) = (run(false), run(true));
        assert!(off.converged && on.converged);
        let gap = (on.electronic_energy - off.electronic_energy).abs();
        println!(
            "RHF off E {:.12} Ha ({} iterations), blocked on E {:.12} Ha ({} iterations), \
             |difference| {gap:.3e}; Fock moved by the group: off {:.3e}, on {:.3e}",
            off.electronic_energy,
            off.iterations.len(),
            on.electronic_energy,
            on.iterations.len(),
            fock_violation(&base, &off, 0),
            fock_violation(&base, &on, 0)
        );
        assert!(gap < 1e-10, "the blocked energy moved by {gap:.3e} Ha");
        assert!(fock_violation(&base, &on, 0) < 1e-10);
        let dimensions = dimensions_of("RHF", &base, &on);
        assert_eq!(dimensions, measured_counts(&base, &on, "RHF on"));
        assert_eq!(dimensions, measured_counts(&base, &off, "RHF off"));
        assert_eq!(labels_of(&base, &on), labels_of(&base, &off));
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_unrestricted_water_cation_fock_is_blocked_per_spin() {
    // The doublet cation (2B1): both spins diagonalize their own Fock matrix in the same blocks,
    // and the state is the plain one.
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
        assert!(off.converged && on.converged);
        let gap = (on.electronic_energy - off.electronic_energy).abs();
        println!(
            "UHF off E {:.12} Ha ({} iterations), blocked on E {:.12} Ha ({} iterations), \
             |difference| {gap:.3e}; Fock moved by the group, alpha/beta: off {:.3e}/{:.3e}, on \
             {:.3e}/{:.3e}",
            off.electronic_energy,
            off.iterations.len(),
            on.electronic_energy,
            on.iterations.len(),
            fock_violation(&base, &off, 0),
            fock_violation(&base, &off, 1),
            fock_violation(&base, &on, 0),
            fock_violation(&base, &on, 1)
        );
        assert!(gap < 1e-10, "the blocked energy moved by {gap:.3e} Ha");
        for spin in 0..2 {
            assert!(fock_violation(&base, &on, spin) < 1e-10);
        }
        let dimensions = dimensions_of("UHF", &base, &on);
        // The natural orbitals of the total density fill the blocks as the orbitals do.
        assert_eq!(dimensions, measured_counts(&base, &on, "UHF on"));
        assert_eq!(labels_of(&base, &on), labels_of(&base, &off));
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_kohn_sham_fock_is_blocked_in_c2v_and_in_the_d2h_of_a_linear_molecule() {
    // LDA water (C2v, four irreps) and LDA hydrogen (D*h, its exact subgroup D2h: eight irreps,
    // two of them occupied by a function): the blocked projected state is the plain one.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let water = aligned_water(&ctx, 0.20);
        let hydrogen = hao_molecule(
            &ctx,
            vec![1, 1],
            vec![
                [CENTER - 0.37, CENTER, CENTER],
                [CENTER + 0.37, CENTER, CENTER],
            ],
            0.20,
        );
        for (name, base, particles, order) in [
            ("water", &water, [5, 5], 4),
            ("hydrogen", &hydrogen, [1, 1], 8),
        ] {
            let run = |symmetrize: bool| {
                base.kohn_sham(
                    "lda",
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
            assert!(off.converged && on.converged);
            let gap = (on.electronic_energy - off.electronic_energy).abs();
            println!(
                "LDA {name} off E {:.12} Ha ({} iterations), blocked on E {:.12} Ha ({} \
                 iterations), |difference| {gap:.3e}",
                off.electronic_energy,
                off.iterations.len(),
                on.electronic_energy,
                on.iterations.len()
            );
            assert!(
                gap < 1e-10,
                "{name}: the blocked energy moved by {gap:.3e} Ha"
            );
            let dimensions = dimensions_of(&format!("LDA {name}"), base, &on);
            assert_eq!(dimensions.len(), order);
            assert_eq!(
                dimensions,
                measured_counts(base, &on, &format!("LDA {name} on"))
            );
            assert_eq!(labels_of(base, &on), labels_of(base, &off));
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn an_octahedron_is_blocked_in_the_subgroup_its_doublet_is_resolved_by() {
    // Oh has two Abelian subgroups of order 8 that no operation of the group exchanges (D2h about
    // the axes through the atoms, and D2h about the diagonals); the eg doublet of six hydrogens
    // is two functions of one irrep in the first and of two irreps in the second. The orbital
    // irreps choose the second, and the blocks choose with the same rule, so the block
    // dimensions are the irrep counts of the orbitals, signature bit by signature bit.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let arm = 1.0;
        let positions: Vec<[f64; 3]> = [
            [arm, 0., 0.],
            [-arm, 0., 0.],
            [0., arm, 0.],
            [0., -arm, 0.],
            [0., 0., arm],
            [0., 0., -arm],
        ]
        .iter()
        .map(|p| [CENTER + p[0], CENTER + p[1], CENTER + p[2]])
        .collect();
        let base = hao_molecule(&ctx, vec![1; 6], positions, 0.20);
        let state = base
            .mean_field(
                "rhf",
                [4, 4],
                &ScfOptions {
                    tolerance: 1e-10,
                    symmetrize: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(state.converged);
        let dimensions = dimensions_of("octahedron", &base, &state);
        let (sym, irreps) = irreps_of(&base, &state);
        // The degenerate orbitals of a state are rotated into a frame of their own, so the
        // orbitals of a multiplet are not eigenvectors of the subgroup's generators; the
        // decomposition of each multiplet by its traces does not depend on that frame.
        let mut counts = vec![0; irreps.irrep_names.len()];
        for multiplet in &irreps.decomposition {
            for (signature, count) in multiplet {
                counts[signature.bits()] += count;
            }
        }
        println!(
            "octahedron: multiplets {:?}, the {} subgroup {:?} holds {counts:?} functions of its \
             irreps {:?}",
            sym.sets.iter().map(Vec::len).collect::<Vec<_>>(),
            irreps.subgroup,
            irreps.generators,
            irreps.irrep_names
        );
        assert_eq!(irreps.group, "Oh");
        let group = state.projection.as_ref().unwrap();
        assert_eq!(group.label, "Oh");
        let FockBlocking::Blocked { order, .. } = &group.blocking else {
            unreachable!("dimensions_of checked the blocking");
        };
        assert_eq!(*order, irreps.order);
        assert_eq!(dimensions, counts);
        // The doublet is resolved: the axes' D2h would hold three functions in its totally
        // symmetric irrep (the first function and both of the doublet), the other D2h two.
        assert!(dimensions.iter().all(|&d| d < 3), "{dimensions:?}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
