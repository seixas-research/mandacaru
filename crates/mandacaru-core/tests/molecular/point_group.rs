//! The exact point group of a molecule and its Abelian subgroups of exponent two
//! (`molecular::point_group`), on geometries alone: no SCF. The group of every case is built from
//! coordinates, its table, inverses and classes are checked as a group, and the subgroup the
//! orbitals will be labeled in is chosen by the rule the orbitals use.
use mandacaru_math::Error;
use mandacaru_molecular::point_group::{best_subgroup, AbelianSubgroup, PointGroup};
use mandacaru_molecular::symmetry::ATOM_MATCH_TOLERANCE;
use nalgebra::{Matrix3, Rotation3, Unit, Vector3};

const TOLERANCE: f64 = 1e-4;

fn group(points: &[[f64; 3]], numbers: &[u8]) -> PointGroup {
    PointGroup::of(points, numbers, TOLERANCE, 1).unwrap()
}

/// The group axioms on the table: the identity first, an inverse of every operation,
/// associativity, and classes that partition the group.
fn assert_a_group(group: &PointGroup) {
    let n = group.operations.len();
    assert!((group.operations[0] - Matrix3::identity()).amax() < 1e-9);
    for a in 0..n {
        assert_eq!(group.table[0][a], a);
        assert_eq!(group.table[a][0], a);
        assert_eq!(group.table[a][group.inverse[a]], 0);
        for b in 0..n {
            for c in 0..n {
                assert_eq!(
                    group.table[group.table[a][b]][c],
                    group.table[a][group.table[b][c]]
                );
            }
        }
    }
    let mut count = vec![0; n];
    for class in &group.classes {
        for &a in class {
            count[a] += 1;
        }
        assert_eq!(n % class.len(), 0, "a class size divides the order");
    }
    assert!(
        count.iter().all(|&c| c == 1),
        "the classes partition the group"
    );
}

/// The axes of a subgroup are orthonormal and right-handed, and every element is a diagonal
/// matrix of signs in them.
fn assert_diagonal_in_the_axes(group: &PointGroup, subgroup: &AbelianSubgroup) {
    let axes = subgroup.axes;
    assert!((axes.transpose() * axes - Matrix3::identity()).amax() < 1e-9);
    assert!(axes.determinant() > 0.);
    for &e in &subgroup.elements {
        let d = axes.transpose() * group.operations[e] * axes;
        for r in 0..3 {
            for c in 0..3 {
                let expected = if r == c { d[(r, r)].signum() } else { 0. };
                assert!((d[(r, c)] - expected).abs() < 1e-9, "{d}");
            }
        }
    }
}

/// How many atoms each operation leaves where they are (the permutation character).
fn fixed_atoms(group: &PointGroup, points: &[[f64; 3]]) -> Vec<f64> {
    group
        .operations
        .iter()
        .map(|r| {
            points
                .iter()
                .filter(|p| {
                    let v = Vector3::from(**p);
                    (group.center + r * (v - group.center) - v).norm() < 1e-6
                })
                .count() as f64
        })
        .collect()
}

/// The one-dimensional characters of an Abelian subgroup are orthonormal.
fn assert_orthonormal_characters(subgroup: &AbelianSubgroup) {
    let order = subgroup.order();
    for a in 0..order {
        for b in 0..order {
            let inner: f64 = (0..order)
                .map(|p| f64::from(subgroup.sign(p, a) * subgroup.sign(p, b)))
                .sum::<f64>()
                / order as f64;
            let expected = if a == b { 1. } else { 0. };
            assert!((inner - expected).abs() < 1e-12, "{a} {b} {inner}");
        }
    }
}

fn assert_integers(multiplicities: &[f64]) {
    assert!(
        multiplicities
            .iter()
            .all(|x| (x - x.round()).abs() < 1e-9 && x.round() >= 0.),
        "{multiplicities:?}"
    );
}

#[test]
fn water_is_c2v_with_four_classes_and_orthonormal_characters() {
    let points = [[0., 0., 0.], [1.43, 0., -1.1], [-1.43, 0., -1.1]];
    let g = group(&points, &[8, 1, 1]);
    assert_eq!(g.label, "C2v");
    assert_eq!(g.operations.len(), 4);
    assert_eq!(g.classes.len(), 4);
    assert!(!g.continuous);
    assert_a_group(&g);
    let subgroups = g.abelian_subgroups();
    assert_eq!(subgroups.len(), 1);
    let whole = &subgroups[0];
    assert_eq!(whole.order(), 4);
    assert_orthonormal_characters(whole);
    assert_diagonal_in_the_axes(&g, whole);
    // The permutation representation of the three atoms: 2 A1 + B, whose total is its dimension.
    let multiplicities = whole.multiplicities(&fixed_atoms(&g, &points));
    assert_integers(&multiplicities);
    assert!((multiplicities.iter().sum::<f64>() - 3.).abs() < 1e-12);
    assert!((multiplicities.iter().map(|x| x * x).sum::<f64>() - 5.).abs() < 1e-12);
}

#[test]
fn ammonia_is_c3v_with_three_classes_and_subgroups_of_order_two() {
    let (r, h) = (1.9, 0.8);
    let mut points = vec![[0., 0., 0.]];
    for k in 0..3 {
        let angle = 2. * std::f64::consts::PI * f64::from(k) / 3.;
        points.push([r * angle.cos(), r * angle.sin(), -h]);
    }
    let g = group(&points, &[7, 1, 1, 1]);
    assert_eq!(g.label, "C3v");
    assert_eq!(g.operations.len(), 6);
    assert_eq!(g.classes.len(), 3);
    assert_a_group(&g);
    // One subgroup of order two for each of the three mirrors.
    let subgroups = g.abelian_subgroups();
    assert_eq!(subgroups.len(), 3);
    for subgroup in &subgroups {
        assert_eq!(subgroup.order(), 2);
        assert_orthonormal_characters(subgroup);
        assert_diagonal_in_the_axes(&g, subgroup);
        assert_integers(&subgroup.multiplicities(&fixed_atoms(&g, &points)));
    }
}

/// The class of an operation of `Td`: `E`, `C3`, `C2`, `S4`, `sigma_d`.
fn td_class(r: &Matrix3<f64>) -> usize {
    match (r.determinant() > 0., r.trace().round() as i32) {
        (true, 3) => 0,
        (true, 0) => 1,
        (true, -1) => 2,
        (false, -1) => 3,
        (false, 1) => 4,
        other => panic!("not an operation of Td: {other:?}"),
    }
}

#[test]
fn methane_is_td_and_a_c2v_subgroup_separates_a1_e_and_t2() {
    let a = 1.2;
    let points = [
        [0., 0., 0.],
        [a, a, a],
        [a, -a, -a],
        [-a, a, -a],
        [-a, -a, a],
    ];
    let g = group(&points, &[6, 1, 1, 1, 1]);
    assert_eq!(g.label, "Td");
    assert_eq!(g.operations.len(), 24);
    assert_eq!(g.classes.len(), 5);
    assert_a_group(&g);
    // The irreps of Td as functions of the class, over the operations.
    let character = |by_class: [f64; 5]| -> Vec<f64> {
        g.operations.iter().map(|r| by_class[td_class(r)]).collect()
    };
    let multiplets = vec![
        character([1., 1., 1., 1., 1.]),
        character([2., -1., 2., 0., 0.]),
        character([3., 0., -1., -1., 1.]),
    ];
    // Three C2v subgroups (one per C2 axis) and the D2 of the three axes.
    let subgroups = g.abelian_subgroups();
    assert_eq!(subgroups.len(), 4);
    assert!(subgroups.iter().all(|s| s.order() == 4));
    let improper = |s: &AbelianSubgroup| {
        s.elements
            .iter()
            .filter(|&&e| g.operations[e].determinant() < 0.)
            .count()
    };
    let d2: Vec<_> = subgroups.iter().filter(|s| improper(s) == 0).collect();
    assert_eq!(d2.len(), 1);
    // D2 leaves the E pair as two copies of the totally symmetric representation.
    assert_eq!(d2[0].resolution_cost(&multiplets), (0, 1));
    // The rule picks a C2v, which gives A1, E and T2 distinct signatures.
    let best = &subgroups[best_subgroup(&subgroups, &multiplets).unwrap()];
    assert_eq!(improper(best), 2);
    assert_eq!(best.resolution_cost(&multiplets), (0, 0));
    assert_diagonal_in_the_axes(&g, best);
    let sorted = |chi: &Vec<f64>| {
        let mut m: Vec<i64> = best
            .multiplicities(chi)
            .iter()
            .map(|x| x.round() as i64)
            .collect();
        m.sort_unstable();
        m
    };
    assert_eq!(sorted(&multiplets[0]), [0, 0, 0, 1]);
    assert_eq!(sorted(&multiplets[1]), [0, 0, 1, 1]);
    assert_eq!(sorted(&multiplets[2]), [0, 1, 1, 1]);
}

#[test]
fn the_hydrogen_ring_is_d6h_with_a_d2h_subgroup_of_order_eight() {
    let points: Vec<[f64; 3]> = (0..6)
        .map(|k| {
            let angle = std::f64::consts::PI * f64::from(k) / 3.;
            [2. * angle.cos(), 2. * angle.sin(), 0.]
        })
        .collect();
    let g = group(&points, &[1; 6]);
    assert_eq!(g.label, "D6h");
    assert_eq!(g.operations.len(), 24);
    assert_eq!(g.classes.len(), 12);
    assert_a_group(&g);
    let subgroups = g.abelian_subgroups();
    assert_eq!(subgroups[0].order(), 8);
    assert_orthonormal_characters(&subgroups[0]);
    assert_diagonal_in_the_axes(&g, &subgroups[0]);
}

#[test]
fn a_linear_molecule_has_its_exact_d2h_subgroup_whatever_the_basis() {
    let points = [[0., 0., -1.04], [0., 0., 1.04]];
    let numbers = [7, 7];
    let low = PointGroup::of(&points, &numbers, TOLERANCE, 0).unwrap();
    let high = PointGroup::of(&points, &numbers, TOLERANCE, 4).unwrap();
    assert_eq!(low.label, "D*h");
    assert!(low.continuous);
    assert_eq!(low.operations.len(), 8);
    assert_eq!(low.classes.len(), 8);
    assert_a_group(&low);
    for (a, b) in low.operations.iter().zip(&high.operations) {
        assert!((a - b).amax() < 1e-12);
    }
    let subgroups = low.abelian_subgroups();
    assert_eq!(subgroups.len(), 1);
    assert_eq!(subgroups[0].order(), 8);
    assert_diagonal_in_the_axes(&low, &subgroups[0]);
    // Along z the axes are the lab axes.
    assert!((subgroups[0].axes - Matrix3::identity()).amax() < 1e-12);
    // The half turn about the axis and the inversion are elements.
    let has = |m: Matrix3<f64>| low.operations.iter().any(|r| (r - m).amax() < 1e-12);
    assert!(has(Matrix3::from_diagonal(&Vector3::new(-1., -1., 1.))));
    assert!(has(-Matrix3::identity()));

    // Tilted, the same eight elements about the tilted axis.
    let turn = Rotation3::from_axis_angle(&Unit::new_normalize(Vector3::new(1., 1., 1.)), 0.8);
    let tilted: Vec<[f64; 3]> = points
        .iter()
        .map(|p| (turn * Vector3::from(*p)).into())
        .collect();
    let g = PointGroup::of(&tilted, &numbers, TOLERANCE, 1).unwrap();
    assert_eq!((g.label.as_str(), g.operations.len()), ("D*h", 8));
    assert_a_group(&g);
    let axis = Vector3::from(tilted[1]).normalize();
    let half_turn = 2. * axis * axis.transpose() - Matrix3::identity();
    assert!(g.operations.iter().any(|r| (r - half_turn).amax() < 1e-9));
    let subgroups = g.abelian_subgroups();
    assert_diagonal_in_the_axes(&g, &subgroups[0]);

    // A heteronuclear molecule has no inversion: C*v, the four elements of C2v.
    let co = PointGroup::of(&points, &[6, 8], TOLERANCE, 1).unwrap();
    assert_eq!((co.label.as_str(), co.operations.len()), ("C*v", 4));
    assert_a_group(&co);

    // An atom is `K_h`: the exact `D2h` in the lab axes, with the inversion.
    let atom = PointGroup::of(&[[0.3, -0.2, 0.1]], &[8], TOLERANCE, 1).unwrap();
    assert_eq!((atom.label.as_str(), atom.operations.len()), ("K_h", 8));
    assert!(atom.continuous);
    assert_a_group(&atom);
}

#[test]
fn the_cube_of_hydrogens_is_oh_with_a_d2h_subgroup_along_the_axes() {
    let a = 1.1;
    let mut points = Vec::new();
    for x in [-a, a] {
        for y in [-a, a] {
            for z in [-a, a] {
                points.push([x, y, z]);
            }
        }
    }
    let g = group(&points, &[1; 8]);
    assert_eq!(g.label, "Oh");
    assert_eq!(g.operations.len(), 48);
    assert_eq!(g.classes.len(), 10);
    assert_a_group(&g);
    let subgroups = g.abelian_subgroups();
    assert_eq!(subgroups[0].order(), 8);
    assert_diagonal_in_the_axes(&g, &subgroups[0]);
    // The first of the equal candidates is the one along the fourfold axes: the lab axes.
    assert!((subgroups[0].axes - Matrix3::identity()).amax() < 1e-9);
}

/// The sorted multiplicities of the permutation and the Cartesian representations of the atoms
/// in the subgroup the orbitals' rule chooses.
fn signature_multiplicities(points: &[[f64; 3]], numbers: &[u8]) -> Vec<Vec<i64>> {
    let g = group(points, numbers);
    let permutation = fixed_atoms(&g, points);
    let cartesian: Vec<f64> = g
        .operations
        .iter()
        .zip(&permutation)
        .map(|(r, fixed)| r.trace() * fixed)
        .collect();
    let multiplets = vec![permutation, cartesian];
    let subgroups = g.abelian_subgroups();
    let chosen = &subgroups[best_subgroup(&subgroups, &multiplets).unwrap()];
    let mut out: Vec<Vec<i64>> = multiplets
        .iter()
        .map(|chi| {
            let mut m: Vec<i64> = chosen
                .multiplicities(chi)
                .iter()
                .map(|x| x.round() as i64)
                .collect();
            m.sort_unstable_by_key(|x| std::cmp::Reverse(*x));
            m
        })
        .collect();
    out.push(vec![chosen.order() as i64]);
    out
}

#[test]
fn the_signature_multiplicities_survive_a_rotation_and_a_permutation_of_the_atoms() {
    let a = 1.2;
    let (r, h) = (1.9, 0.8);
    let third = 2. * std::f64::consts::PI / 3.;
    let molecules: Vec<(Vec<[f64; 3]>, Vec<u8>)> = vec![
        (
            vec![[0., 0., 0.], [1.43, 0., -1.1], [-1.43, 0., -1.1]],
            vec![8, 1, 1],
        ),
        (
            vec![
                [0., 0., 0.],
                [r, 0., -h],
                [r * third.cos(), r * third.sin(), -h],
                [r * third.cos(), -r * third.sin(), -h],
            ],
            vec![7, 1, 1, 1],
        ),
        (
            vec![
                [0., 0., 0.],
                [a, a, a],
                [a, -a, -a],
                [-a, a, -a],
                [-a, -a, a],
            ],
            vec![6, 1, 1, 1, 1],
        ),
    ];
    let turn = Rotation3::from_axis_angle(&Unit::new_normalize(Vector3::new(1., 2., 3.)), 0.9);
    let shift = Vector3::new(3., -2., 5.);
    for (points, numbers) in molecules {
        let before = signature_multiplicities(&points, &numbers);
        let moved: Vec<[f64; 3]> = points
            .iter()
            .rev()
            .map(|p| (turn * Vector3::from(*p) + shift).into())
            .collect();
        let moved_numbers: Vec<u8> = numbers.iter().rev().copied().collect();
        assert_eq!(
            signature_multiplicities(&moved, &moved_numbers),
            before,
            "{numbers:?}"
        );
    }
}

/// The text of the `Unsupported` refusal of `PointGroup::from_operations` on a synthetic list
/// (a tolerance of 1e-4 bohr on a molecule reaching 2 bohr: a margin of 1e-3 on the entries).
fn refusal(operations: Vec<Matrix3<f64>>) -> String {
    match PointGroup::from_operations(
        Vector3::zeros(),
        operations,
        "synthetic".into(),
        false,
        TOLERANCE,
        2.,
    ) {
        Err(Error::Unsupported(text)) => text,
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    }
}

#[test]
fn operations_that_are_not_closed_are_refused_naming_the_pair() {
    let turn = |angle: f64| Rotation3::from_axis_angle(&Vector3::z_axis(), angle).into_inner();
    let third = 2. * std::f64::consts::PI / 3.;
    // The identity and one third-turn: the square of the turn is in neither place.
    let text = refusal(vec![Matrix3::identity(), turn(third)]);
    assert!(
        text.contains("are not a group")
            && text.contains("the product of operation 1 and operation 1 (of 2) matches none"),
        "{text}"
    );
    // The same turn with its square is the group C3, so the refusal is the list's, not the code's.
    let c3 = PointGroup::from_operations(
        Vector3::zeros(),
        vec![Matrix3::identity(), turn(third), turn(2. * third)],
        "C3".into(),
        false,
        TOLERANCE,
        2.,
    )
    .unwrap();
    assert_eq!((c3.operations.len(), c3.classes.len()), (3, 3));
    assert_a_group(&c3);
}

#[test]
fn operations_without_the_identity_are_refused_by_name() {
    let half_turn = Matrix3::from_diagonal(&Vector3::new(-1., -1., 1.));
    let mirror = Matrix3::from_diagonal(&Vector3::new(-1., 1., 1.));
    let text = refusal(vec![half_turn, mirror]);
    assert!(
        text.contains("hold no identity") && text.contains("not a group"),
        "{text}"
    );
    // An empty list holds no identity either.
    assert!(refusal(Vec::new()).contains("hold no identity"));
}

#[test]
fn an_operation_that_is_not_orthogonal_is_refused_by_name() {
    // The identity and a stretch along z: the refusal is the stretch's (index 1, as given; it
    // would sort first), not the table's.
    let stretch = Matrix3::from_diagonal(&Vector3::new(1., 1., 1.5));
    let text = refusal(vec![Matrix3::identity(), stretch]);
    assert!(
        text.contains("not orthogonal") && text.contains("operation 1 (of 2, in the order given)"),
        "{text}"
    );
    // A turn is orthogonal to rounding, so a unit-length list passes the check.
    let turn = Rotation3::from_axis_angle(&Vector3::z_axis(), std::f64::consts::PI).into_inner();
    let c2 = PointGroup::from_operations(
        Vector3::zeros(),
        vec![Matrix3::identity(), turn],
        "C2".into(),
        false,
        TOLERANCE,
        2.,
    )
    .unwrap();
    assert_eq!(c2.operations.len(), 2);
}

/// Ammonia: the nitrogen on the axis and three hydrogens on a ring below it.
fn ammonia() -> (Vec<[f64; 3]>, [u8; 4]) {
    let mut points = vec![[0., 0., 0.]];
    for k in 0..3 {
        let angle = 2. * std::f64::consts::PI * f64::from(k) / 3.;
        points.push([1.9 * angle.cos(), 1.9 * angle.sin(), -0.8]);
    }
    (points, [7, 1, 1, 1])
}

#[test]
fn a_perturbed_force_projects_onto_the_symmetric_subspace_and_the_projector_is_idempotent() {
    let (points, numbers) = ammonia();
    let projector = group(&points, &numbers)
        .projector(&points, &numbers)
        .unwrap();
    assert_eq!(projector.len(), 6);
    // A force that is not symmetric at all: every atom, every component, a different number.
    let raw: Vec<[f64; 3]> = (0..4)
        .map(|a| {
            let a = f64::from(a);
            [0.31 + 0.17 * a, -0.22 + 0.05 * a * a, 0.58 - 0.4 * a]
        })
        .collect();
    let mut projected = raw.clone();
    projector.vectors(&mut projected);
    assert!(
        raw.iter()
            .zip(&projected)
            .any(|(x, y)| (0..3).any(|c| (x[c] - y[c]).abs() > 1e-3)),
        "the perturbed force must not already be symmetric"
    );
    // Covariance, checked from the operations alone and not through the projector's own
    // formula: the force on the atom an operation sends A to is the operation applied to the
    // force on A. The ring is turned by C3, whose inverse is not itself, so a map applied in the
    // wrong direction fails here.
    let mut worst: f64 = 0.;
    for (r, map) in projector.rotations().iter().zip(projector.atom_maps()) {
        for a in 0..4 {
            let moved = r * Vector3::from(projected[a]);
            worst = worst.max((moved - Vector3::from(projected[map[a]])).amax());
        }
    }
    println!("covariance of the projected force over the six operations: {worst:.3e}");
    assert!(worst < 1e-14, "{worst:.3e}");
    // Idempotent: a second projection moves nothing.
    let mut twice = projected.clone();
    projector.vectors(&mut twice);
    let drift = projected
        .iter()
        .zip(&twice)
        .map(|(x, y)| (0..3).map(|c| (x[c] - y[c]).abs()).fold(0., f64::max))
        .fold(0., f64::max);
    println!("idempotence, largest change on a second projection: {drift:.3e}");
    // A few units of the last place: the found rotation matrices are orthogonal to about 1e-16.
    assert!(drift < 1e-14, "{drift:.3e}");
    // The symmetric subspace of the Cartesian displacements of C3v ammonia has dimension 3 (the
    // two A1 vibrations and the translation along the axis), and the trace of a projector is
    // the dimension of what it projects onto: summed here from the projection of the twelve
    // unit displacements, and read from the group by `dimension`.
    let mut trace = 0.;
    for a in 0..4 {
        for c in 0..3 {
            let mut unit = vec![[0.; 3]; 4];
            unit[a][c] = 1.;
            projector.vectors(&mut unit);
            trace += unit[a][c];
        }
    }
    assert!((trace - 3.).abs() < 1e-13, "{trace}");
    assert_eq!(projector.dimension(), 3);
}

#[test]
fn a_step_projects_onto_the_displacements_that_keep_the_group() {
    let (points, numbers) = ammonia();
    let projector = group(&points, &numbers)
        .projector(&points, &numbers)
        .unwrap();
    // A step that lengthens every N-H bond by the same amount and lowers the nitrogen: the
    // symmetric part of any step is kept whole.
    let mut kept = points.clone();
    kept[0][2] += 0.03;
    for h in &mut kept[1..] {
        h[0] *= 1.02;
        h[1] *= 1.02;
    }
    let mut step = kept.clone();
    projector.step(&points, &mut step).unwrap();
    for (a, b) in kept.iter().zip(&step) {
        assert!((0..3).all(|c| (a[c] - b[c]).abs() < 1e-14), "{a:?} {b:?}");
    }
    // A step of one hydrogen alone breaks the group; what is left is the symmetric average, and
    // the geometry it gives still holds the group.
    let mut lone = points.clone();
    lone[1][0] += 0.1;
    projector.step(&points, &mut lone).unwrap();
    projector
        .check_geometry(&lone, None, ATOM_MATCH_TOLERANCE)
        .unwrap();
    assert!((lone[1][0] - points[1][0] - (lone[2][0] - points[2][0])).abs() > 1e-3);
}

#[test]
fn a_molecule_with_no_symmetry_has_no_projector_by_name() {
    let points = [
        [0., 0., 0.],
        [1.3, 0.2, 0.1],
        [-0.4, 1.5, 0.3],
        [0.2, -0.5, 1.7],
    ];
    let numbers = [6, 9, 17, 35];
    let g = group(&points, &numbers);
    assert_eq!(g.operations.len(), 1);
    match g.projector(&points, &numbers) {
        Err(Error::Unsupported(text)) => assert!(text.contains("no symmetry to keep"), "{text}"),
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    }
}

#[test]
fn a_geometry_that_left_the_group_is_refused_naming_the_operation_and_the_miss() {
    let points = [[0., 0., 0.], [1.43, 0., -1.1], [-1.43, 0., -1.1]];
    let projector = group(&points, &[8, 1, 1])
        .projector(&points, &[8, 1, 1])
        .unwrap();
    assert_eq!(projector.len(), 4);
    projector
        .check_geometry(&points, None, ATOM_MATCH_TOLERANCE)
        .unwrap();
    // One hydrogen moved by 0.05 bohr along its bond: far beyond the matching tolerance.
    let mut bent = points;
    bent[1][0] += 0.05;
    match projector.check_geometry(&bent, None, ATOM_MATCH_TOLERANCE) {
        Err(Error::Unsupported(text)) => assert!(
            text.contains("no longer holds the symmetry") && text.contains("operation"),
            "{text}"
        ),
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    }
    // A rigid shift along the axis the group leaves alone is not a miss.
    let mut lifted = points;
    for p in &mut lifted {
        p[2] += 0.7;
    }
    projector
        .check_geometry(&lifted, None, ATOM_MATCH_TOLERANCE)
        .unwrap();
    // Too few atoms is refused, not read past the end.
    assert!(matches!(
        projector.check_geometry(&points[..2], None, ATOM_MATCH_TOLERANCE),
        Err(Error::Invalid(_))
    ));
}
