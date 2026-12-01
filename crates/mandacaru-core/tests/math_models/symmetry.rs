//! The symmetry operations of a labeled point arrangement (`mandacaru_math::symmetry`): the orders
//! of the groups, their closure and the sampling of the axial group. The point-group label of a
//! molecule and its orbital group are tested in `molecular/molecular_symmetry.rs`.
use mandacaru_math::symmetry::{axial_fold, operations, product_table};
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
        let found = operations(&points, &labels, 1e-6, SHELL_L).unwrap();
        let (center, group) = (found.center, found.operations);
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
        let turned = operations(&moved, &labels, 1e-6, SHELL_L).unwrap();
        let (new_center, rotated) = (turned.center, turned.operations);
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
fn the_operations_of_a_needle_carrying_noise_inside_the_tolerance_are_a_group_to_rounding() {
    // A planar rhombus whose short diagonal is 20 times the tolerance (the lever of its frame):
    // two off-axis atoms displaced by 0.1 of the tolerance out of the plane, differently. The frame
    // pair fixes the turn about the long axis only to `noise / lever` = 5e-3, and an operation that
    // moves the frame pair carries its own tilt, so the operations as found close only to that
    // (5e-3, five times the 1e-3 the label reads them with). They are returned closed.
    let tolerance = 1e-4;
    let lever = 20. * tolerance;
    let shift = 0.1 * tolerance;
    let points = [
        [-3., 0., 0.],
        [3., 0., 0.],
        [0., lever, shift],
        [0., -lever, -0.5 * shift],
    ];
    let labels = [6, 6, 1, 1];
    let found = operations(&points, &labels, tolerance, SHELL_L).unwrap();
    assert!(found.resolved);
    let group = found.operations;
    assert_eq!(group.len(), 8);
    // The table is a group, to rounding, not to the margin of a reader...
    let table = product_table(&group, 1e-12).expect("the operations close to rounding");
    for row in &table {
        let mut seen = row.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(
            seen.len(),
            group.len(),
            "a row of the table repeats an operation"
        );
    }
    // ...while the group is not the exact `D2h` of the plane (the tilt is real: the closure acts on
    // a geometry whose operations are off by more than rounding, not on one that was exact).
    let exact: Vec<Matrix3<f64>> = (0..8)
        .map(|k| {
            Matrix3::from_diagonal(&Vector3::new(
                if k & 1 == 0 { 1. } else { -1. },
                if k & 2 == 0 { 1. } else { -1. },
                if k & 4 == 0 { 1. } else { -1. },
            ))
        })
        .collect();
    let off = group
        .iter()
        .map(|r| {
            exact
                .iter()
                .map(|e| (r - e).amax())
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0., f64::max);
    assert!(off > 1e-4 && off < 1e-1, "tilt of the operations {off:.2e}");
}

#[test]
fn the_product_table_names_the_first_pair_whose_product_is_no_operation() {
    let turn =
        nalgebra::Rotation3::from_axis_angle(&Vector3::z_axis(), 2. * std::f64::consts::PI / 3.)
            .into_inner();
    let cyclic = [Matrix3::identity(), turn, turn * turn];
    let table = product_table(&cyclic, 1e-12).unwrap();
    assert_eq!(table, vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]]);
    // A lone third turn is no group: its square matches none of the two.
    assert_eq!(product_table(&cyclic[..2], 1e-12), Err((1, 1)));
}

#[test]
fn the_axial_rotations_of_a_linear_molecule_resolve_every_shell_the_basis_holds() {
    // The pair `(cos m phi, sin m phi)` is one degenerate set only if some operation turns it into
    // its partner: a sampled rotation with `|sin(m theta)|` above the 0.3 the orbital symmetry
    // takes for a nonzero matrix element. Eight rotations never did that for `|m| = 4`.
    assert!(axial_fold(MAX_L) > 2 * MAX_L);
    let points = [[0., 0., -1.], [0., 0., 1.]];
    for max_l in 0..=MAX_L {
        let group = operations(&points, &[1, 1], 1e-4, max_l)
            .unwrap()
            .operations;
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
