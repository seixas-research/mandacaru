//! The symmetry operations of a labeled point arrangement (`mandacaru_math::symmetry`): the orders
//! of the groups, their closure and the sampling of the axial group. The point-group label of a
//! molecule and its orbital group are tested in `molecular/molecular_symmetry.rs`.
use mandacaru_math::symmetry::{axial_fold, operations};
use mandacaru_models::atom::MAX_L;
use nalgebra::{Matrix3, Vector3};

/// The angular momentum the linear cases below sample their axial group for.
const SHELL_L: usize = 4;

#[test]
fn generated_point_groups_have_expected_orders_and_are_closed_under_composition() {
    // A linear case holds `2 n` operations (`4 n` with the inversion) for the odd `n = 2 l + 1`.
    let fold = axial_fold(SHELL_L);
    assert_eq!(fold, 9);
    let cases = vec![
        (vec![[0., 0., 0.]], vec![2], 120),
        (vec![[0., 0., -1.], [0., 0., 1.]], vec![1, 1], 4 * fold),
        (vec![[0., 0., -1.], [0., 0., 1.]], vec![3, 1], 2 * fold),
        (
            vec![[0., 0., 0.], [0., 0.8, 0.6], [0., -0.8, 0.6]],
            vec![8, 1, 1],
            4,
        ),
        (
            vec![
                [0., 0., 0.],
                [1., 1., 1.],
                [1., -1., -1.],
                [-1., 1., -1.],
                [-1., -1., 1.],
            ],
            vec![6, 1, 1, 1, 1],
            24,
        ),
    ];
    for (points, labels, expected) in cases {
        let (center, group) = operations(&points, &labels, 1e-6, SHELL_L).unwrap();
        assert_eq!(group.len(), expected);
        for a in &group {
            assert!((a.transpose() * a - Matrix3::identity()).norm() < 1e-10);
            for b in &group {
                assert!(group.iter().any(|c| (a * b - c).norm() < 1e-8));
            }
        }
        let q = nalgebra::Rotation3::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(1., 2., 3.)),
            0.7,
        )
        .into_inner();
        let shift = Vector3::new(3., -2., 1.);
        let moved: Vec<[f64; 3]> = points
            .iter()
            .map(|p| (q * Vector3::from(*p) + shift).into())
            .collect();
        let (new_center, rotated) = operations(&moved, &labels, 1e-6, SHELL_L).unwrap();
        assert!((new_center - q * center - shift).norm() < 1e-10);
        // Atomic spherical representatives may choose a different orientation.
        if points.len() > 2 {
            assert_eq!(rotated.len(), group.len());
            for r in &rotated {
                assert!(group
                    .iter()
                    .any(|g| (r - q * g * q.transpose()).norm() < 1e-8));
            }
        }
    }
}

#[test]
fn the_axial_rotations_of_a_linear_molecule_resolve_every_shell_the_basis_holds() {
    // The pair `(cos m phi, sin m phi)` is one degenerate set only if some operation turns it into
    // its partner: a sampled rotation with `|sin(m theta)|` above the 0.3 the orbital symmetry
    // takes for a nonzero matrix element. Eight rotations never did that for `|m| = 4`.
    assert!(axial_fold(MAX_L) > 2 * MAX_L);
    let points = [[0., 0., -1.], [0., 0., 1.]];
    for max_l in 0..=MAX_L {
        let (_, group) = operations(&points, &[1, 1], 1e-4, max_l).unwrap();
        assert_eq!(group.len(), 4 * axial_fold(max_l));
        let angles: Vec<f64> = group
            .iter()
            .filter(|r| r.determinant() > 0. && (r[(2, 2)] - 1.).abs() < 1e-9)
            .map(|r| r[(1, 0)].atan2(r[(0, 0)]))
            .collect();
        assert_eq!(angles.len(), axial_fold(max_l));
        for m in 1..=max_l {
            let best = angles
                .iter()
                .map(|theta| (m as f64 * theta).sin().abs())
                .fold(0., f64::max);
            assert!(best > 0.3, "|m| = {m} of l <= {max_l}: best |sin| {best}");
        }
    }
    // The old sampling: eight rotations, blind to the g shell.
    let old = (0..8).map(|k| (4. * 2. * std::f64::consts::PI * k as f64 / 8.).sin().abs());
    assert!(old.fold(0., f64::max) < 1e-12);
}
