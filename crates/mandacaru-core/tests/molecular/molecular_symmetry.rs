//! The point-group label of a molecule and the orbital group of its `[SYMMETRY]` block.
//!
//! The label is the group of the geometry at `MOLECULE_TOLERANCE` (1e-4 bohr), the precision of
//! its coordinates; `orbital_symmetry_group` is the group of the same geometry at
//! `ORBITAL_TOLERANCE` (0.02 bohr), the looser one that keeps a degenerate multiplet whole in a
//! symmetry-selected active space (both in `mandacaru-molecular/src/symmetry.rs`). The tests below
//! name the tolerance they mean through those constants. The operations themselves (their
//! orders, closure and axial sampling) are tested at the math level in `quantum/symmetry.rs`.
use mandacaru_math::symmetry::{axial_fold, operations};
use mandacaru_math::units::ANGSTROM_TO_BOHR;
use mandacaru_molecular::symmetry::{
    molecular_symmetry_fields, MOLECULE_TOLERANCE, ORBITAL_TOLERANCE,
};
use nalgebra::{Matrix3, Vector3};
use std::collections::BTreeMap;

/// The angular momentum the linear cases below sample their axial group for.
const SHELL_L: usize = 4;

type Operation = Matrix3<f64>;

fn fields_of(
    points: &[[f64; 3]],
    labels: &[u8],
    moments: Option<&[[f64; 3]]>,
    magnetic: bool,
    spin_orbit: bool,
) -> BTreeMap<String, String> {
    molecular_symmetry_fields(points, labels, moments, magnetic, spin_orbit)
        .unwrap()
        .into_iter()
        .collect()
}

/// A triatomic bent by `offset` angstrom: ends on the z axis, the middle atom moved off it.
fn triatomic(ends: [f64; 2], middle_z: f64, offset: f64) -> Vec<[f64; 3]> {
    [[0., 0., ends[0]], [offset, 0., middle_z], [0., 0., ends[1]]]
        .iter()
        .map(|p| p.map(|v| v * ANGSTROM_TO_BOHR))
        .collect()
}

/// The label and the operation count at the label's tolerance.
fn group_of(points: &[[f64; 3]], labels: &[u8]) -> (String, usize) {
    let fields = fields_of(points, labels, None, false, false);
    let (_, group) = operations(points, labels, MOLECULE_TOLERANCE, SHELL_L).unwrap();
    (fields["point_group"].clone(), group.len())
}

#[test]
fn near_linear_triatomics_get_a_group_between_the_linear_and_the_bent_tolerance() {
    // Bending angles from about 10 degrees down to well below 1 degree: every geometry whose
    // off-axis distance exceeds the linear tolerance has a second independent point vector.
    // The last offset lies between the linear tolerance of the operations (`MOLECULE_TOLERANCE`)
    // and the 1e-3 bohr the label once used for "linear".
    for offset in [0.05, 0.01, 0.001, 0.0003] {
        let symmetric = triatomic([-1.7, 1.7], 0., offset);
        assert_eq!(
            group_of(&symmetric, &[1, 1, 1]),
            ("C2v".into(), 4),
            "{offset}"
        );
        let asymmetric = triatomic([2., 6.], 3.3361, offset);
        assert_eq!(
            group_of(&asymmetric, &[1, 1, 1]),
            ("Cs".into(), 2),
            "{offset}"
        );
        let unlike = triatomic([-1.7, 1.7], 0., offset);
        assert_eq!(group_of(&unlike, &[1, 2, 3]), ("Cs".into(), 2), "{offset}");
    }
}

#[test]
fn linear_triatomics_keep_their_continuous_groups() {
    let symmetric = triatomic([-1.7, 1.7], 0., 0.);
    assert_eq!(group_of(&symmetric, &[1, 1, 1]).0, "D*h");
    let asymmetric = triatomic([2., 6.], 3.3361, 0.);
    assert_eq!(group_of(&asymmetric, &[1, 1, 1]).0, "C*v");
    // A bend below the linear tolerance is linear for the operations and the label alike.
    let tiny = triatomic([-1.7, 1.7], 0., 1e-5);
    assert_eq!(
        group_of(&tiny, &[1, 1, 1]),
        ("D*h".into(), 4 * axial_fold(SHELL_L))
    );
    let tiny = triatomic([2., 6.], 3.3361, 1e-5);
    assert_eq!(group_of(&tiny, &[1, 1, 1]).0, "C*v");
    // The orbital tolerance (`ORBITAL_TOLERANCE`) bends nothing below it into a finite group.
    let (_, group) = operations(
        &triatomic([-1.7, 1.7], 0., 0.001),
        &[1, 1, 1],
        ORBITAL_TOLERANCE,
        SHELL_L,
    )
    .unwrap();
    assert_eq!(group.len(), 4 * axial_fold(SHELL_L));
    let (_, group) = operations(
        &triatomic([-1.7, 1.7], 0., 0.05),
        &[1, 1, 1],
        ORBITAL_TOLERANCE,
        SHELL_L,
    )
    .unwrap();
    assert_eq!(group.len(), 4);
}

fn rotation(axis: [f64; 3], angle: f64) -> Operation {
    nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(Vector3::from(axis)), angle)
        .into_inner()
}

/// A rotation of `2 pi / fold` about `z`.
fn turn(fold: usize) -> Operation {
    rotation([0., 0., 1.], 2. * std::f64::consts::PI / fold as f64)
}

fn mirror(normal: [f64; 3]) -> Operation {
    let n = Vector3::from(normal).normalize();
    Matrix3::identity() - 2. * n * n.transpose()
}

/// The group the generators make: every product, until no new matrix appears.
fn closure(generators: &[Operation]) -> Vec<Operation> {
    let mut group = vec![Matrix3::identity()];
    loop {
        let size = group.len();
        for a in group.clone() {
            for g in generators {
                let product = g * a;
                if !group.iter().any(|x| (x - product).amax() < 1e-9) {
                    group.push(product);
                }
            }
        }
        assert!(group.len() <= 120, "the generators do not close");
        if group.len() == size {
            return group;
        }
    }
}

/// One generating set and the order of the group for each finite point group, by name.
fn point_groups() -> Vec<(&'static str, Vec<Operation>, usize)> {
    let horizontal = mirror([0., 0., 1.]);
    let vertical = mirror([0., 1., 0.]);
    let diagonal = mirror([1., -1., 0.]);
    let flip = rotation([1., 0., 0.], std::f64::consts::PI);
    let inversion = -Matrix3::identity();
    let three = rotation([1., 1., 1.], 2. * std::f64::consts::PI / 3.);
    let phi = 0.5 * (1. + 5_f64.sqrt());
    let five = rotation([0., 1., phi], 2. * std::f64::consts::PI / 5.);
    // The rotoreflection `S_n`: a turn of `2 pi / n` followed by the horizontal mirror.
    let improper = |n: usize| horizontal * turn(n);
    vec![
        ("C1", vec![], 1),
        ("Cs", vec![horizontal], 2),
        ("Ci", vec![inversion], 2),
        ("C2", vec![turn(2)], 2),
        ("C3", vec![turn(3)], 3),
        ("C2v", vec![turn(2), vertical], 4),
        ("C3v", vec![turn(3), vertical], 6),
        ("C4v", vec![turn(4), vertical], 8),
        ("C2h", vec![turn(2), horizontal], 4),
        ("C3h", vec![turn(3), horizontal], 6),
        ("C4h", vec![turn(4), horizontal], 8),
        ("C6h", vec![turn(6), horizontal], 12),
        ("D2", vec![turn(2), flip], 4),
        ("D3", vec![turn(3), flip], 6),
        ("D12", vec![turn(12), flip], 24),
        ("D2h", vec![turn(2), flip, horizontal], 8),
        ("D3h", vec![turn(3), flip, horizontal], 12),
        ("D4h", vec![turn(4), flip, horizontal], 16),
        ("D5h", vec![turn(5), flip, horizontal], 20),
        ("D6h", vec![turn(6), flip, horizontal], 24),
        ("D2d", vec![improper(4), flip], 8),
        ("D3d", vec![improper(6), flip], 12),
        ("D4d", vec![improper(8), flip], 16),
        ("D5d", vec![improper(10), flip], 20),
        ("D6d", vec![improper(12), flip], 24),
        ("S4", vec![improper(4)], 4),
        ("S6", vec![improper(6)], 6),
        ("S8", vec![improper(8)], 8),
        ("T", vec![turn(2), three], 12),
        ("Td", vec![turn(2), three, diagonal], 24),
        ("Th", vec![turn(2), three, inversion], 24),
        ("O", vec![turn(4), three], 24),
        ("Oh", vec![turn(4), three, inversion], 48),
        ("I", vec![turn(2), three, five], 60),
        ("Ih", vec![turn(2), three, five, inversion], 120),
    ]
}

/// Four generic points of different labels and their images under `group`: a molecule whose
/// symmetry is exactly `group` (one orbit alone is an `n`-gon, with more symmetry, and three
/// points with the center are coplanar, a mirror plane).
fn molecule(group: &[Operation]) -> (Vec<[f64; 3]>, Vec<u8>) {
    let seeds = [
        ([1.1, 0.37, 0.83], 1_u8),
        ([-0.52, 0.91, -0.29], 2),
        ([0.43, -0.77, 1.31], 3),
        ([-0.88, -0.21, -0.64], 4),
    ];
    let mut points = vec![];
    let mut labels = vec![];
    for (seed, label) in seeds {
        for g in group {
            points.push((g * Vector3::from(seed)).into());
            labels.push(label);
        }
    }
    (points, labels)
}

/// A rotation and a translation from a seed (splitmix64), the same on every run.
fn frame(seed: u64) -> (Operation, Vector3<f64>) {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut uniform = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    };
    let axis = [uniform() - 0.5, uniform() - 0.5, uniform() - 0.5];
    let angle = 2. * std::f64::consts::PI * uniform();
    let shift = Vector3::new(uniform(), uniform(), uniform()) * 10. - Vector3::repeat(5.);
    (rotation(axis, angle), shift)
}

fn label_and_order(points: &[[f64; 3]], labels: &[u8]) -> (String, String, usize) {
    let fields = fields_of(points, labels, None, false, false);
    let (_, group) = operations(points, labels, MOLECULE_TOLERANCE, SHELL_L).unwrap();
    (
        fields["point_group"].clone(),
        fields["point_group_operations"].clone(),
        group.len(),
    )
}

#[test]
fn every_finite_point_group_gets_its_own_label_and_order_in_any_orientation() {
    let mut wrong = vec![];
    for (index, (name, generators, order)) in point_groups().into_iter().enumerate() {
        let group = closure(&generators);
        assert_eq!(group.len(), order, "{name}: the generators make this order");
        let (points, labels) = molecule(&group);
        let (q, shift) = frame(index as u64 + 1);
        let moved: Vec<[f64; 3]> = points
            .iter()
            .map(|p| (q * Vector3::from(*p) + shift).into())
            .collect();
        for (view, points) in [("built", &points), ("rotated and translated", &moved)] {
            let (label, text, count) = label_and_order(points, &labels);
            if label != name || text != order.to_string() || count != order {
                wrong.push(format!(
                    "{name} ({view}): label {label}, reported order {text}, {count} operations, \
                     expected order {order}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn linear_molecules_keep_their_axial_labels_in_any_orientation() {
    let fold = axial_fold(SHELL_L);
    let cases = [
        (
            "C*v",
            vec![[0., 0., -1.3], [0., 0., 0.2], [0., 0., 1.9]],
            vec![1, 6, 7],
            2 * fold,
        ),
        (
            "D*h",
            vec![[0., 0., -1.7], [0., 0., 0.], [0., 0., 1.7]],
            vec![1, 6, 1],
            4 * fold,
        ),
    ];
    for (index, (name, points, labels, count)) in cases.into_iter().enumerate() {
        let (q, shift) = frame(100 + index as u64);
        let moved: Vec<[f64; 3]> = points
            .iter()
            .map(|p| (q * Vector3::from(*p) + shift).into())
            .collect();
        for points in [&points, &moved] {
            let (label, _, operations) = label_and_order(points, &labels);
            assert_eq!((label.as_str(), operations), (name, count));
        }
    }
}

#[test]
fn a_relaxed_geometry_keeps_its_multiplet_group_at_the_orbital_tolerance() {
    // NH3-like (C3v), one hydrogen moved by 2.5e-3 bohr inside its mirror plane: about what a
    // relaxation to 1e-3 Ha/bohr leaves. The label (`MOLECULE_TOLERANCE`) is Cs with two
    // operations. The `e` pair of the orbitals is still a near-degenerate multiplet, and only the
    // operations found at `ORBITAL_TOLERANCE` still mix it.
    let hydrogen = |k: f64| {
        let angle = 2. * std::f64::consts::PI * k / 3.;
        [1.9 * angle.cos(), 1.9 * angle.sin(), -0.55]
    };
    let mut points = vec![[0., 0., 0.3], hydrogen(0.), hydrogen(1.), hydrogen(2.)];
    let labels = [7, 1, 1, 1];
    assert_eq!(group_of(&points, &labels), ("C3v".into(), 6));
    points[1][0] += 0.002;
    points[1][2] -= 0.0015;
    assert_eq!(group_of(&points, &labels), ("Cs".into(), 2));
    let (_, strict) = operations(&points, &labels, MOLECULE_TOLERANCE, SHELL_L).unwrap();
    let (_, orbital) = operations(&points, &labels, ORBITAL_TOLERANCE, SHELL_L).unwrap();
    assert_eq!((strict.len(), orbital.len()), (2, 6));
    let fields = fields_of(&points, &labels, None, false, false);
    assert_eq!(fields["point_group"], "Cs");
    assert!(
        fields["orbital_symmetry_group"].starts_with("C3v (operations within 0.02 bohr"),
        "{fields:?}"
    );
}

/// The label of `orbital_symmetry_group` (the text before the parenthesis) and of `point_group`.
fn orbital_and_label(points: &[[f64; 3]], labels: &[u8]) -> (String, String) {
    let fields = fields_of(points, labels, None, false, false);
    let orbital = fields["orbital_symmetry_group"].clone();
    (
        orbital.split(" (").next().unwrap().to_string(),
        fields["point_group"].clone(),
    )
}

#[test]
fn the_orbital_group_is_labeled_through_the_distortions_its_tolerance_admits() {
    // The operations found at `ORBITAL_TOLERANCE` are off by about the distortion over the
    // molecule's extent, so the label reads them with margins that follow the tolerance: an
    // inversion of a geometry moved by 5e-3 bohr is `-1` only to 5e-3, and the `C3` and `C3^2`
    // axes of an ammonia moved by 0.008 bohr are two estimates of one axis.
    let hydrogen = |k: f64| {
        let angle = 2. * std::f64::consts::PI * k / 3.;
        [1.9 * angle.cos(), 1.9 * angle.sin(), -0.55]
    };
    let mut ammonia = vec![[0., 0., 0.3], hydrogen(0.), hydrogen(1.), hydrogen(2.)];
    // An operation moves the displaced atom twice (it is the image of one and the preimage of
    // another), so 0.008 bohr is about the largest displacement that still keeps `C3v` at 0.02.
    ammonia[1][0] += 0.0064;
    ammonia[1][2] -= 0.0048;
    assert_eq!(
        orbital_and_label(&ammonia, &[7, 1, 1, 1]),
        ("C3v".into(), "Cs".into())
    );
    let groups = point_groups();
    for name in ["Ci", "C2h", "D3d", "D4h", "Th", "Oh", "Ih"] {
        let (_, generators, _) = groups.iter().find(|g| g.0 == name).unwrap();
        let (mut points, labels) = molecule(&closure(generators));
        points[0][0] += 4e-3;
        points[0][1] -= 3e-3;
        let (orbital, label) = orbital_and_label(&points, &labels);
        assert_eq!(orbital, name, "the orbital group of the moved {name}");
        assert_ne!(label, name, "the label (1e-4 bohr) sees the displacement");
    }
}

#[test]
fn a_near_linear_bent_molecule_keeps_its_label_through_coordinate_noise_inside_the_tolerance() {
    // Bent by 1e-3 rad: the middle atom is 1.6e-3 bohr off the axis of the two ends, 16 times the
    // tolerance of the label. The frame the operations are enumerated from takes that atom as its
    // second vector, so a displacement of `MOLECULE_TOLERANCE / 3` of any atom tilts the frame
    // (and every matrix) by about `tolerance / 1.6e-3`, 2 percent, a hundred times the floor of
    // the margins. The label must still read the group the exact molecule has.
    let end = 3.2;
    let bend = 1e-3;
    let off = 0.5 * bend * end;
    let noise = MOLECULE_TOLERANCE / 3.;
    let exact = [[0., 0., -end], [off, 0., 0.], [0., 0., end]];
    let moved = [
        [0.6 * noise, -0.5 * noise, 0.3 * noise],
        [0.3 * noise, -0.6 * noise, 0.45 * noise],
        [-0.3 * noise, 0.75 * noise, -0.6 * noise],
    ];
    let points: Vec<[f64; 3]> = (0..3)
        .map(|i| std::array::from_fn(|k| exact[i][k] + moved[i][k]))
        .collect();
    let cases: [(&[u8], &str, usize); 2] = [(&[1, 6, 1], "C2v", 4), (&[1, 6, 7], "Cs", 2)];
    for (labels, name, order) in cases {
        let (q, shift) = frame(300 + order as u64);
        let turned: Vec<[f64; 3]> = points
            .iter()
            .map(|p| (q * Vector3::from(*p) + shift).into())
            .collect();
        for (view, points) in [("built", &points), ("rotated and translated", &turned)] {
            let (_, group) = operations(points, labels, MOLECULE_TOLERANCE, SHELL_L).unwrap();
            assert_eq!(group.len(), order, "{name} ({view}): the operations found");
            let fields = fields_of(points, labels, None, false, false);
            assert_eq!(fields["point_group"], name, "{name} ({view}): {fields:?}");
        }
    }
}

#[test]
fn a_magnetic_linear_molecule_reports_its_continuous_group_not_the_sample() {
    // The axial group is sampled with `2 l + 1` rotations of the largest `l` a basis can hold, so
    // a count of the sampled operations that keep the moments says how many rotations were
    // drawn, not what the group is. The log prints the group, as `point_group_operations` does.
    let cases = [
        (
            [[0., 0., -1.7], [0., 0., 0.], [0., 0., 1.7]],
            [1, 6, 1],
            "D*h",
        ),
        (
            [[0., 0., -1.3], [0., 0., 0.2], [0., 0., 1.9]],
            [1, 6, 7],
            "C*v",
        ),
    ];
    for (points, labels, name) in cases {
        // Moments along the axis (a ferromagnetic chain). An axial moment is kept by the
        // rotations about the axis, the inversion and the horizontal mirror, and reversed by the
        // vertical mirrors and the perpendicular half turns: the unitary subgroup of `D*h` is
        // `C*h`, that of `C*v` is `C*`.
        let moments = [[0., 0., 1.], [0., 0., 0.5], [0., 0., 1.]];
        let fields = fields_of(&points, &labels, Some(&moments), true, true);
        assert_eq!(fields["point_group"], name);
        let unitary = if name == "D*h" { "C*h" } else { "C*" };
        assert_eq!(fields["magnetic_point_group"], unitary, "{fields:?}");
        assert!(
            fields["double_group_order"].ends_with(&format!("(unitary subgroup {unitary})")),
            "{fields:?}"
        );
        assert!(
            fields["magnetic_symmetry_discussion"]
                .contains(&format!("unitary subgroup {unitary},")),
            "{fields:?}"
        );
        assert_eq!(
            fields["magnetic_operations"],
            "continuous axial unitary, continuous axial anti-unitary",
            "{fields:?}"
        );
        let double = &fields["double_group_order"];
        assert!(
            double.starts_with("continuous axial magnetic double cover (unitary subgroup "),
            "{double}"
        );
        for key in [
            "magnetic_operations",
            "double_group_order",
            "magnetic_symmetry_discussion",
        ] {
            let text = &fields[key];
            assert!(
                !text.chars().any(|c| c.is_ascii_digit()),
                "{key} carries a sampled count: {text}"
            );
        }
        assert!(
            fields["double_group_discussion"].contains("continuous axial magnetic double cover"),
            "{fields:?}"
        );
    }
    // A bent molecule has a finite group and keeps its true counts.
    let bent = [[0., 0., 0.], [0., 1.43, 1.11], [0., -1.43, 1.11]];
    let fields = fields_of(&bent, &[8, 1, 1], Some(&[[0., 0., 1.]; 3]), true, true);
    assert!(fields["magnetic_operations"].starts_with(|c: char| c.is_ascii_digit()));
}

#[test]
fn a_linear_molecule_with_a_moment_across_its_axis_has_one_finite_group_whatever_the_direction() {
    // A moment across the axis leaves only the operations that fix its direction: for `D*h` the
    // identity, the inversion, the mirror whose normal is the moment and the half turn about it
    // (`C2h`), for `C*v` the identity and that mirror (`Cs`); the rest of the group reverses it
    // (anti-unitary, as many again). The group does not depend on which transverse direction the
    // moment points along, nor on the orientation of the molecule, nor on the angles the
    // continuous group is sampled at.
    let cases = [
        (
            [[0., 0., -1.7], [0., 0., 0.], [0., 0., 1.7]],
            [1, 6, 1],
            ("C2h", "4 unitary, 4 anti-unitary"),
        ),
        (
            [[0., 0., -1.3], [0., 0., 0.2], [0., 0., 1.9]],
            [1, 6, 7],
            ("Cs", "2 unitary, 2 anti-unitary"),
        ),
    ];
    let keys = [
        "magnetic_point_group",
        "magnetic_operations",
        "magnetic_group_type",
        "double_group_order",
    ];
    for (index, (points, labels, (group, operations))) in cases.into_iter().enumerate() {
        let mut seen: Vec<Vec<String>> = vec![];
        for (view, direction) in [
            ("x", [1., 0., 0.]),
            ("y", [0., 1., 0.]),
            ("oblique", [0.6, 0.8, 0.]),
        ] {
            let moments = [direction; 3];
            let fields = fields_of(&points, &labels, Some(&moments), true, true);
            assert_eq!(fields["magnetic_point_group"], group, "{view}: {fields:?}");
            assert_eq!(fields["magnetic_operations"], operations, "{view}");
            seen.push(keys.iter().map(|k| fields[*k].clone()).collect());
            // The same molecule and moments in another orientation.
            let (q, shift) = frame(400 + index as u64);
            let moved: Vec<[f64; 3]> = points
                .iter()
                .map(|p| (q * Vector3::from(*p) + shift).into())
                .collect();
            let turned: Vec<[f64; 3]> = moments
                .iter()
                .map(|m| (q * Vector3::from(*m)).into())
                .collect();
            let fields = fields_of(&moved, &labels, Some(&turned), true, true);
            assert_eq!(fields["magnetic_point_group"], group, "{view} turned");
            assert_eq!(fields["magnetic_operations"], operations, "{view} turned");
            let again: Vec<String> = keys.iter().map(|k| fields[*k].clone()).collect();
            assert_eq!(again, *seen.last().unwrap(), "{view} turned: {fields:?}");
        }
        assert!(seen.windows(2).all(|w| w[0] == w[1]), "{seen:?}");
    }
}
