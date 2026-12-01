//! The periodic setup's symmetry of the Si, Al and Mg cells: the operations kept (the space group
//! of the cell compatible with the grid), the atom maps and node permutations as a group, the
//! harmonic rotations (unitary, the inversion is `(-1)^L`), the mesh wedges (orbits by brute
//! force, weights, the generic-k meshes whose points are not their own negatives) and the
//! multipole average.
use crate::setup_symmetry_support;

use mandacaru_math::Context;
use nalgebra::Matrix3;
use num_complex::Complex64;
use setup_symmetry_support::*;

#[test]
fn the_kept_operations_atom_maps_and_permutations_form_a_group() {
    for (name, cell, kept) in [("al", aluminum(), 48), ("si", silicon(10), 24)] {
        let sym = cell.symmetry();
        println!(
            "{name}: {} of {} operations kept",
            sym.len(),
            sym.n_space_group
        );
        assert_eq!(sym.n_space_group, 48, "{name}");
        assert_eq!(sym.len(), kept, "{name}");
        let n_atoms = cell.fractional.len();
        let mut map = vec![0; n_atoms];
        for k in 0..sym.len() {
            sym.atom_map(k, &mut map);
            let mut seen = map.clone();
            seen.sort_unstable();
            assert_eq!(
                seen,
                (0..n_atoms).collect::<Vec<_>>(),
                "{name} atom map {k}"
            );
        }
        // The first operation is the identity, and the permutations close under composition.
        assert_eq!(*sym.rotation(0), Matrix3::<i32>::identity(), "{name}");
        let nodes: usize = cell.grid.iter().product();
        let map = sym.node_map(0).unwrap();
        let identity: Vec<usize> = (0..nodes).map(|flat| map.image_flat(flat)).collect();
        assert_eq!(identity, (0..nodes).collect::<Vec<_>>(), "{name}");
        closed_under_composition(&sym, nodes);
    }
}

#[test]
fn the_harmonic_rotations_are_unitary_and_the_inversion_is_the_parity_of_l() {
    for (name, cell) in [("al", aluminum()), ("si", silicon(10))] {
        let sym = cell.symmetry();
        let inversion = (0..sym.len()).find(|&k| *sym.rotation(k) == -Matrix3::<i32>::identity());
        let mut worst = 0f64;
        for l in 0..=4usize {
            let size = 2 * l + 1;
            for k in 0..sym.len() {
                let d = sym.harmonic(k, l);
                assert_eq!((d.nrows(), d.ncols()), (size, size));
                let defect = (d * d.adjoint()
                    - nalgebra::DMatrix::<Complex64>::identity(size, size))
                .iter()
                .map(|v| v.norm())
                .fold(0., f64::max);
                worst = worst.max(defect);
            }
        }
        println!("{name}: largest unitarity defect of T^L, L <= 4: {worst:.2e}");
        assert!(worst < 1e-12, "{name}");
        // Only the Al cell keeps the inversion about an atom; its table is (-1)^L.
        if name == "al" {
            let k = inversion.expect("fcc Al keeps the inversion");
            for l in 0..=4usize {
                let size = 2 * l + 1;
                let sign = if l % 2 == 0 { 1. } else { -1. };
                for i in 0..size {
                    for j in 0..size {
                        let want = if i == j { sign } else { 0. };
                        assert!(
                            (sym.harmonic(k, l)[(i, j)] - Complex64::new(want, 0.)).norm() < 1e-12
                        );
                    }
                }
            }
        }
    }
}

/// Cartesian operation of kept operation `k`.
fn wedge_cell(name: &str) -> Cell {
    if name.starts_with("si") {
        silicon(10)
    } else {
        aluminum()
    }
}

/// Orbit labels of a mesh under `k -> s k W` for the `signs` `s` (`[1, -1]`: with time reversal),
/// by brute force.
fn orbits(mesh: &[f64], rotations: &[[i32; 9]], signs: &[f64]) -> Vec<usize> {
    let n = mesh.len() / 3;
    let mut label = vec![usize::MAX; n];
    for i in 0..n {
        if label[i] != usize::MAX {
            continue;
        }
        label[i] = i;
        let mut stack = vec![i];
        while let Some(j) = stack.pop() {
            let k = [mesh[3 * j], mesh[3 * j + 1], mesh[3 * j + 2]];
            for w in rotations {
                for &sign in signs {
                    let image: [f64; 3] = std::array::from_fn(|a| {
                        sign * (0..3).map(|b| k[b] * f64::from(w[3 * b + a])).sum::<f64>()
                    });
                    for t in 0..n {
                        let same = (0..3).all(|a| {
                            let d = mesh[3 * t + a] - image[a];
                            (d - d.round()).abs() < 1e-8
                        });
                        if same && label[t] == usize::MAX {
                            label[t] = i;
                            stack.push(t);
                        }
                    }
                }
            }
        }
    }
    label
}

#[test]
fn the_mesh_wedges_are_the_orbits_of_the_full_mesh() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    for (name, size, gamma) in [
        ("si_3x3x3", [3, 3, 3], true),
        ("si_shifted_2x2x2", [2, 2, 2], false),
        ("si_2x1x1", [2, 1, 1], true),
        ("al_2x2x2", [2, 2, 2], true),
        ("al_shifted_4x4x4", [4, 4, 4], false),
    ] {
        let sym = wedge_cell(name)
            .symmetry()
            .keeping_mesh(size, gamma)
            .unwrap();
        let wedge = sym.mesh(&ctx, size, gamma).unwrap();
        // Orbit sizes by brute force, weight x N_k = orbit size.
        let label = orbits(
            &points_of(&wedge.full),
            &sym.distinct_rotations(),
            &[1., -1.],
        );
        let mut sizes: Vec<usize> = (0..label.len())
            .filter(|&i| label[i] == i)
            .map(|i| label.iter().filter(|&&l| l == i).count())
            .collect();
        let mut got: Vec<usize> = wedge
            .weights
            .iter()
            .map(|w| (w * label.len() as f64).round() as usize)
            .collect();
        sizes.sort();
        got.sort();
        assert_eq!(sizes, got, "{name} orbits");
        assert_eq!(wedge.full.len(), size.iter().product::<usize>(), "{name}");
        assert!((wedge.weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
        // Every point of the full mesh maps to a representative.
        assert_eq!(wedge.mapping.len(), wedge.full.len(), "{name}");
        assert!(wedge.mapping.iter().all(|&m| m < wedge.points.len()));
        // Time reversal alone never reduces below the wedge.
        let alone = mandacaru_periodic::spectrum::mesh(&ctx, size, gamma, &[], true).unwrap();
        assert!(alone.points.len() >= wedge.points.len(), "{name}");
        assert!((alone.weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
        let generic = wedge
            .points
            .iter()
            .filter(|k| k.iter().any(|x| (2. * x - (2. * x).round()).abs() > 1e-9))
            .count();
        println!(
            "{name}: {} operations, {} k of {}, {generic} with k != -k",
            sym.len(),
            wedge.points.len(),
            wedge.full.len()
        );
        if ["si_3x3x3", "si_shifted_2x2x2", "al_shifted_4x4x4"].contains(&name) {
            assert!(generic > 0, "{name} must exercise k != -k");
        }
    }
}
fn points_of(full: &[[f64; 3]]) -> Vec<f64> {
    full.iter().flatten().copied().collect()
}

#[test]
fn the_little_group_of_a_field_is_the_stabilizer_of_its_direction() {
    // A kick along `e` keeps the unitary operations with `R e = e`: C4v (8) for a cubic axis,
    // C3v (6) for a body diagonal, C2v (4) for a face diagonal, one mirror (2) for a direction
    // in a mirror plane and the identity for a generic one; Al and Si (nonsymmorphic, with
    // translations of 1/4) alike. The mesh is reduced by those operations without time reversal.
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    for (name, cell) in [("al", aluminum()), ("si", silicon(12))] {
        let whole = cell.symmetry();
        assert_eq!(whole.len(), 48, "{name}");
        let inverse = cell.lattice.try_inverse().unwrap();
        for (axis, order) in [
            ([0., 0., 1.], 8),
            ([1., 1., 1.], 6),
            ([1., 1., 0.], 4),
            ([1., 0.3, 0.], 2),
            ([1., 0.37, 0.11], 1),
        ] {
            let little = whole.clone().keeping_field(axis).unwrap();
            assert_eq!(little.len(), order, "{name} {axis:?}");
            let e = nalgebra::Vector3::from(axis).normalize();
            for k in 0..little.len() {
                let rotation = cell.lattice * little.rotation(k).map(f64::from) * inverse;
                assert!((rotation * e - e).norm() < 1e-8, "{name} {axis:?} {k}");
            }
            for (size, gamma) in [([4, 4, 4], true), ([3, 3, 3], true)] {
                let kept = little.clone().keeping_mesh(size, gamma).unwrap();
                let wedge = kept.mesh(&ctx, size, gamma).unwrap();
                // The orbits of the little group alone, without `k -> -k`.
                let label = orbits(&points_of(&wedge.full), &kept.distinct_rotations(), &[1.]);
                let mut sizes: Vec<usize> = (0..label.len())
                    .filter(|&i| label[i] == i)
                    .map(|i| label.iter().filter(|&&l| l == i).count())
                    .collect();
                let mut got: Vec<usize> = wedge
                    .weights
                    .iter()
                    .map(|w| (w * label.len() as f64).round() as usize)
                    .collect();
                sizes.sort();
                got.sort();
                assert_eq!(sizes, got, "{name} {axis:?} {size:?}");
                let all = whole.clone().keeping_mesh(size, gamma).unwrap();
                let full = all.mesh(&ctx, size, gamma).unwrap();
                println!(
                    "{name} e = {axis:?} on {size:?}: {} operations, {} k-points (the whole \
                     group with time reversal: {} of {})",
                    little.len(),
                    wedge.points.len(),
                    full.points.len(),
                    wedge.full.len()
                );
                if order == 1 {
                    // No time-reversal pairing: a generic field keeps the whole mesh.
                    assert_eq!(wedge.points.len(), wedge.full.len(), "{name} {size:?}");
                } else {
                    assert!(wedge.points.len() < wedge.full.len(), "{name} {size:?}");
                }
                assert!(wedge.points.len() >= full.points.len(), "{name} {size:?}");
            }
        }
    }
}

#[test]
fn the_multipole_average_is_a_projector() {
    // The compensation channels of two Si atoms: l <= 2, m = -l..l.
    let channels: Vec<(usize, usize, i32)> = (0..2)
        .flat_map(|atom| {
            (0..=2usize).flat_map(move |l| (-(l as i32)..=l as i32).map(move |m| (atom, l, m)))
        })
        .collect();
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let sym = silicon(10)
        .symmetry()
        .keeping_mesh([2, 2, 2], true)
        .unwrap();
    assert_eq!(sym.len(), 24);
    let q = sym.qsym(&ctx, &channels).unwrap();
    let n = channels.len();
    assert_eq!(n, 18);
    let m = nalgebra::DMatrix::from_row_slice(n, n, q.as_slice());
    let idempotent = (&m * &m - &m).iter().map(|v| v.norm()).fold(0., f64::max);
    println!("qsym 18 x 18: projector defect {idempotent:.1e}");
    assert!(idempotent < 1e-12);
    // The projector is Hermitian and not the identity (the group is not trivial).
    assert!((&m - m.adjoint()).iter().all(|v| v.norm() < 1e-12));
    assert!((&m - nalgebra::DMatrix::identity(n, n))
        .iter()
        .any(|v| v.norm() > 0.1));
    // A trivial group is the identity and takes no rotation table.
    let single = Cell::new(
        [[5., 0., 0.], [0., 5.7, 0.], [0., 0., 6.1]],
        &[[0.1, 0.2, 0.3]],
        1,
        [4; 3],
    );
    let sym = single.symmetry();
    let id = sym.qsym(&ctx, &[(0, 0, 0), (0, 1, -1), (0, 1, 0)]).unwrap();
    assert!(!sym.is_empty());
    let trace: Complex64 = (0..3).map(|i| id.as_slice()[4 * i]).sum();
    assert!((trace.re - 3.).abs() < 1e-12);
}
