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
use mandacaru_molecular::point_group::PointGroup;
use mandacaru_molecular::symmetry::{
    molecular_symmetry_fields, ATOM_MATCH_TOLERANCE, MOLECULE_TOLERANCE, ORBITAL_TOLERANCE,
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
    let group = operations(points, labels, MOLECULE_TOLERANCE, SHELL_L)
        .unwrap()
        .operations;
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
    let group = operations(
        &triatomic([-1.7, 1.7], 0., 0.001),
        &[1, 1, 1],
        ORBITAL_TOLERANCE,
        SHELL_L,
    )
    .unwrap()
    .operations;
    assert_eq!(group.len(), 4 * axial_fold(SHELL_L));
    let group = operations(
        &triatomic([-1.7, 1.7], 0., 0.05),
        &[1, 1, 1],
        ORBITAL_TOLERANCE,
        SHELL_L,
    )
    .unwrap()
    .operations;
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

/// A seeded permutation of `0..n` (Fisher-Yates), the same on every run, never the identity for
/// `n > 1`.
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut draws = Draws(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ 0x5851_f42d_4c95_7f2d);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = ((draws.uniform() * (i + 1) as f64) as usize).min(i);
        order.swap(i, j);
    }
    if n > 1 && order.iter().enumerate().all(|(i, &j)| i == j) {
        order.rotate_left(1);
    }
    order
}

/// A molecule seen six ways that change no physics: as built, turned about the origin, moved by
/// an offset of a few bohr, moved by one of hundreds of bohr, with its atoms in another order
/// (the labels follow their atoms), and all three at once. Each view is `(name, points, labels)`.
fn views(
    points: &[[f64; 3]],
    labels: &[u8],
    seed: u64,
) -> Vec<(&'static str, Vec<[f64; 3]>, Vec<u8>)> {
    let (q, shift) = frame(seed);
    let far = Vector3::new(412.7, -873.1, 265.3);
    let order = shuffled(points.len(), seed);
    let place = |points: &[[f64; 3]], rotate: bool, by: Vector3<f64>| -> Vec<[f64; 3]> {
        points
            .iter()
            .map(|p| {
                let v = Vector3::from(*p);
                let v = if rotate { q * v } else { v };
                (v + by).into()
            })
            .collect()
    };
    let permuted: Vec<[f64; 3]> = order.iter().map(|&i| points[i]).collect();
    let relabeled: Vec<u8> = order.iter().map(|&i| labels[i]).collect();
    vec![
        ("built", points.to_vec(), labels.to_vec()),
        (
            "rotated",
            place(points, true, Vector3::zeros()),
            labels.to_vec(),
        ),
        (
            "translated by a few bohr",
            place(points, false, shift),
            labels.to_vec(),
        ),
        (
            "translated by hundreds of bohr",
            place(points, false, far),
            labels.to_vec(),
        ),
        ("permuted", permuted.clone(), relabeled.clone()),
        (
            "rotated, translated far and permuted",
            place(&permuted, true, far),
            relabeled,
        ),
    ]
}

/// What the label, the operations and the group of `PointGroup::of` (the one the SCF projects
/// onto) say of one geometry: only facts that do not depend on the orientation of the frame.
#[derive(Debug, PartialEq)]
struct Facts {
    label: String,
    reported_order: String,
    found: usize,
    group_label: String,
    group_order: usize,
    classes: usize,
    continuous: bool,
}

fn facts(points: &[[f64; 3]], labels: &[u8]) -> Result<Facts, String> {
    let fields = fields_of(points, labels, None, false, false);
    let found = operations(points, labels, MOLECULE_TOLERANCE, SHELL_L)
        .map_err(|e| format!("operations: {e}"))?
        .operations;
    let group = PointGroup::of(points, labels, MOLECULE_TOLERANCE, SHELL_L)
        .map_err(|e| format!("PointGroup::of: {e}"))?;
    Ok(Facts {
        label: fields["point_group"].clone(),
        reported_order: fields["point_group_operations"].clone(),
        found: found.len(),
        group_label: group.label.clone(),
        group_order: group.operations.len(),
        classes: group.classes.len(),
        continuous: group.continuous,
    })
}

/// Every view of a geometry reads the facts of the built one, which are `expected`: the label and
/// the operation count of a group are properties of the molecule, not of where it sits, how it is
/// turned or in which order its atoms are listed. Returns what differs, by view.
fn invariance_failures(
    name: &str,
    points: &[[f64; 3]],
    labels: &[u8],
    seed: u64,
    expected: impl Fn(&Facts) -> Vec<String>,
) -> Vec<String> {
    let mut wrong = vec![];
    let mut built: Option<Facts> = None;
    for (view, points, labels) in views(points, labels, seed) {
        match facts(&points, &labels) {
            Err(message) => wrong.push(format!("{name} ({view}): {message}")),
            Ok(read) => match &built {
                None => {
                    wrong.extend(
                        expected(&read)
                            .into_iter()
                            .map(|e| format!("{name} ({view}): {e}")),
                    );
                    built = Some(read);
                }
                Some(first) if *first != read => {
                    wrong.push(format!("{name} ({view}): {read:?}, built {first:?}"));
                }
                Some(_) => {}
            },
        }
    }
    wrong
}

#[test]
fn every_finite_point_group_gets_its_own_label_and_order_in_any_orientation() {
    let mut wrong = vec![];
    for (index, (name, generators, order)) in point_groups().into_iter().enumerate() {
        let group = closure(&generators);
        assert_eq!(group.len(), order, "{name}: the generators make this order");
        let (points, labels) = molecule(&group);
        wrong.extend(invariance_failures(
            name,
            &points,
            &labels,
            index as u64 + 1,
            |read| {
                let mut missing = vec![];
                if read.label != name
                    || read.reported_order != order.to_string()
                    || read.found != order
                    || read.group_label != name
                    || read.group_order != order
                    || read.continuous
                    || read.classes == 0
                    || read.classes > order
                {
                    missing.push(format!("{read:?}, expected {name} of order {order}"));
                }
                missing
            },
        ));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn linear_molecules_and_atoms_keep_their_axial_labels_in_any_orientation() {
    let fold = axial_fold(SHELL_L);
    // The label, the operations sampled for the basis, and the finite subgroup of the continuous
    // group that `PointGroup::of` builds (the four elements of `C2v`, the eight of `D2h`).
    let cases = [
        (
            "C*v",
            vec![[0., 0., -1.3], [0., 0., 0.2], [0., 0., 1.9]],
            vec![1, 6, 7],
            2 * fold,
            4,
        ),
        (
            "D*h",
            vec![[0., 0., -1.7], [0., 0., 0.], [0., 0., 1.7]],
            vec![1, 6, 1],
            4 * fold,
            8,
        ),
        (
            "C*v",
            vec![[0., 0., -3.4], [0., 0., -1.1], [0., 0., 1.2], [0., 0., 3.1]],
            vec![1, 6, 6, 9],
            2 * fold,
            4,
        ),
        (
            "D*h",
            vec![[0., 0., -3.4], [0., 0., -1.1], [0., 0., 1.1], [0., 0., 3.4]],
            vec![1, 6, 6, 1],
            4 * fold,
            8,
        ),
        ("K_h", vec![[0.3, -0.2, 0.1]], vec![8], 120, 8),
    ];
    let mut wrong = vec![];
    for (index, (name, points, labels, count, group_order)) in cases.into_iter().enumerate() {
        wrong.extend(invariance_failures(
            name,
            &points,
            &labels,
            100 + index as u64,
            |read| {
                if read.label.starts_with(name)
                    && read.found == count
                    && read.group_label == name
                    && read.group_order == group_order
                    && read.continuous
                {
                    vec![]
                } else {
                    vec![format!(
                        "{read:?}, expected {name} with {count} operations and a group of \
                         {group_order}"
                    )]
                }
            },
        ));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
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
    let strict = operations(&points, &labels, MOLECULE_TOLERANCE, SHELL_L)
        .unwrap()
        .operations;
    let orbital = operations(&points, &labels, ORBITAL_TOLERANCE, SHELL_L)
        .unwrap()
        .operations;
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
            let group = operations(points, labels, MOLECULE_TOLERANCE, SHELL_L)
                .unwrap()
                .operations;
            assert_eq!(group.len(), order, "{name} ({view}): the operations found");
            let fields = fields_of(points, labels, None, false, false);
            assert_eq!(fields["point_group"], name, "{name} ({view}): {fields:?}");
        }
    }
}

/// Splitmix64, the same on every run.
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn direction(&mut self) -> Vector3<f64> {
        let v = Vector3::new(
            self.uniform() - 0.5,
            self.uniform() - 0.5,
            self.uniform() - 0.5,
        );
        if v.norm() < 1e-6 {
            Vector3::z()
        } else {
            v.normalize()
        }
    }
}

type Built = (Vec<[f64; 3]>, Vec<u8>);

/// A near-linear molecule with one length `s` (bohr) that sets how far its atoms leave the axis
/// through the atom farthest from the center.
struct Needle {
    name: &'static str,
    label: &'static str,
    order: usize,
    build: fn(f64) -> Built,
}

/// The lever arm of the second frame vector as the operations see it: the largest distance of an
/// atom from the axis through the farthest atom, about the charge-weighted center. Linear below
/// the tolerance, so a lever of `r` tolerances is `r` times the linear bound.
fn lever(points: &[[f64; 3]], labels: &[u8]) -> f64 {
    let total: f64 = labels.iter().map(|&z| f64::from(z)).sum();
    let center = points
        .iter()
        .zip(labels)
        .fold(Vector3::zeros(), |sum, (p, &z)| {
            sum + Vector3::from(*p) * (f64::from(z) / total)
        });
    let centered: Vec<Vector3<f64>> = points.iter().map(|p| Vector3::from(*p) - center).collect();
    let outer = centered
        .iter()
        .copied()
        .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
        .unwrap();
    centered
        .iter()
        .map(|p| outer.cross(p).norm() / outer.norm())
        .fold(0., f64::max)
}

/// The molecule whose lever is `target` bohr: its length is rescaled until it is (the lever is
/// proportional to the length up to the shift of the center).
fn at_lever(build: fn(f64) -> Built, target: f64) -> Built {
    let mut s = target;
    for _ in 0..4 {
        let (points, labels) = build(s);
        s *= target / lever(&points, &labels);
    }
    build(s)
}

fn bent_triatomic(s: f64) -> Built {
    (
        vec![[0., 0., -3.2], [s, 0., 0.], [0., 0., 3.2]],
        vec![1, 8, 1],
    )
}

fn bent_unlike_triatomic(s: f64) -> Built {
    (
        vec![[0., 0., -2.5], [s, 0., 0.7], [0., 0., 4.]],
        vec![1, 6, 7],
    )
}

fn trans_bent_chain(s: f64) -> Built {
    (
        vec![
            [s, 0., -3.13],
            [0., 0., -1.13],
            [0., 0., 1.13],
            [-s, 0., 3.13],
        ],
        vec![1, 6, 6, 1],
    )
}

fn cis_bent_chain(s: f64) -> Built {
    (
        vec![
            [s, 0., -3.13],
            [0., 0., -1.13],
            [0., 0., 1.13],
            [s, 0., 3.13],
        ],
        vec![1, 6, 6, 1],
    )
}

fn twisted_chain(s: f64) -> Built {
    (
        vec![
            [s, 0., -3.13],
            [0., 0., -1.13],
            [0., 0., 1.13],
            [0., s, 3.13],
        ],
        vec![1, 6, 6, 1],
    )
}

fn needle_rhombus(s: f64) -> Built {
    (
        vec![[-3., 0., 0.], [3., 0., 0.], [0., s, 0.], [0., -s, 0.]],
        vec![6, 6, 1, 1],
    )
}

fn ring(s: f64) -> Vec<[f64; 3]> {
    (0..3)
        .map(|k| {
            let angle = 2. * std::f64::consts::PI * f64::from(k) / 3.;
            [s * angle.cos(), s * angle.sin(), 0.]
        })
        .collect()
}

fn needle_pyramid(s: f64) -> Built {
    let mut points = vec![[0., 0., 4.]];
    points.extend(ring(s));
    (points, vec![1, 1, 1, 1])
}

fn needle_bipyramid(s: f64) -> Built {
    let mut points = vec![[0., 0., 3.], [0., 0., -3.]];
    points.extend(ring(s));
    (points, vec![6, 6, 1, 1, 1])
}

/// Whether the force projector can tell the atoms of one element apart: it matches an image to an
/// atom within `ATOM_MATCH_TOLERANCE`, so two atoms of one element closer than twice that are one
/// atom to it (the ring of a pyramid 5e-4 bohr from its axis is a geometry of that kind: its
/// atoms are 8.7e-4 bohr apart, and the projector refuses the exact `C3v` of it, noise-free).
fn projector_resolves(points: &[[f64; 3]], labels: &[u8]) -> bool {
    points.iter().enumerate().all(|(i, p)| {
        points.iter().enumerate().all(|(j, q)| {
            i == j
                || labels[i] != labels[j]
                || (Vector3::from(*p) - Vector3::from(*q)).norm() > 2. * ATOM_MATCH_TOLERANCE
        })
    })
}

/// What the three consumers of the operations make of one geometry: the number of operations
/// found, the point-group label, and whether `PointGroup::of` (the group the SCF projects onto)
/// builds. The category is `ok` when all three read the group of the exact molecule. The last
/// element says whether the label and the group agree on whether the operations are a group
/// (`unresolved` exactly when the group is refused).
fn judge(needle: &Needle, points: &[[f64; 3]], labels: &[u8]) -> (&'static str, String, f64, bool) {
    let fields = match molecular_symmetry_fields(points, labels, None, false, false) {
        Ok(fields) => fields.into_iter().collect::<BTreeMap<_, _>>(),
        Err(e) => return ("raised", format!("label: {e}"), 0., false),
    };
    let label = fields["point_group"].clone();
    let list = match operations(points, labels, MOLECULE_TOLERANCE, SHELL_L) {
        Ok(found) => found.operations,
        Err(e) => return ("raised", format!("operations: {e}"), 0., false),
    };
    let found = list.len();
    // How far the products of the operations are from the operations: the largest entry
    // difference between a product and the nearest operation. The table of `PointGroup` closes
    // within 1e-3 here (its floor; `2 tolerance / extent` is smaller than that for these).
    let defect = list
        .iter()
        .flat_map(|a| list.iter().map(move |b| a * b))
        .map(|product| {
            list.iter()
                .map(|c| (product - c).amax())
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0., f64::max);
    let kinds: Vec<(i32, i32)> = list
        .iter()
        .map(|r| {
            (
                r.determinant().round() as i32,
                (100. * r.trace()).round() as i32,
            )
        })
        .collect();
    let group = PointGroup::of(points, labels, MOLECULE_TOLERANCE, SHELL_L);
    let built = match &group {
        Ok(g) => format!("built {}", g.operations.len()),
        Err(e) => format!("raised: {e}"),
    };
    let detail =
        format!("label {label}, {found} operations (det, 100 trace) {kinds:?}, group {built}");
    let category = if label.starts_with("D*") || label.starts_with("C*") {
        "linear"
    } else if label == "unresolved" {
        "unresolved"
    } else if found < needle.order {
        "lost"
    } else if found > needle.order {
        "gained"
    } else if label != needle.label {
        "label"
    } else if !group
        .as_ref()
        .is_ok_and(|g| g.operations.len() == needle.order)
    {
        "group"
    } else if projector_resolves(points, labels)
        && group
            .as_ref()
            .is_ok_and(|g| g.projector(points, labels).is_err())
    {
        // The group builds but the force projector (the atoms matched at 1e-3 bohr) refuses it.
        "projector"
    } else {
        "ok"
    };
    let agrees = category == "linear" || (label == "unresolved") == group.is_err();
    (category, detail, defect, agrees)
}

#[test]
fn needle_molecules_keep_their_group_through_noise_across_the_lever_arm() {
    // The lever arm of the frame the operations are enumerated from, `d`, runs from 1.5 times the
    // linear bound to 1000 times it. The noise moves every atom by `amplitude` tolerances in a
    // random direction, out of the molecular plane as often as in it, in the built orientation
    // and two rotated ones. Run with `--nocapture` for the map (the outcome of each cell and the
    // largest closure defect of its operations).
    //
    // A matrix found from a pair of atoms is tilted about the long axis by about `c noise / d`
    // (measured `c` from 1 to 6) where its image pair differs from the frame pair, so a needle
    // whose operations move the frame pair (a four-atom chain with an inversion, a rhombus, a ring
    // of three atoms) had products that closed only to that tilt, while the label and `PointGroup`
    // read them to 1e-3: the label was wrong (`S4` for `C2h`, `D2d` for `D2h`) or the group was
    // refused, up to a lever of several hundred tolerances. The
    // operations are now closed to a group (`mandacaru_math::symmetry`), and this test pins:
    // - every needle read exactly, noise-free, from a lever of 3 tolerances (the twist of a
    //   90-degree chain is not resolved below that: it is read as `C2v`);
    // - every needle through noise of a tenth of the tolerance per atom (1e-5 bohr) from the lever
    //   of 1.5 tolerances (3 for the twisted chain, whose twist is a distance of a few
    //   tolerances), with the closure defect of the operations at rounding;
    // - the triatomics, the cis chain, the twisted chain and the pyramid through noise of a third
    //   of the tolerance from the lever in `through_a_third`; the other needles lose operations
    //   there (the frame matrix of an operation is the tilt away from where it maps the atoms
    //   within the tolerance), which is the finder's acceptance and is not pinned;
    // - on the whole grid, at any noise: never a wrong label with the right count (`label`) or a
    //   label whose group is refused (`group`), and the label is `unresolved` exactly when
    //   `PointGroup::of` refuses the operations.
    let needles = [
        Needle {
            name: "bent X-Y-X (C2v)",
            label: "C2v",
            order: 4,
            build: bent_triatomic,
        },
        Needle {
            name: "bent X-Y-Z, off-center (Cs)",
            label: "Cs",
            order: 2,
            build: bent_unlike_triatomic,
        },
        Needle {
            name: "trans-bent HCCH (C2h)",
            label: "C2h",
            order: 4,
            build: trans_bent_chain,
        },
        Needle {
            name: "cis-bent HCCH (C2v)",
            label: "C2v",
            order: 4,
            build: cis_bent_chain,
        },
        Needle {
            name: "twisted HCCH (C2)",
            label: "C2",
            order: 2,
            build: twisted_chain,
        },
        Needle {
            name: "rhombus A2B2 (D2h)",
            label: "D2h",
            order: 8,
            build: needle_rhombus,
        },
        Needle {
            name: "pyramid AB3 (C3v)",
            label: "C3v",
            order: 6,
            build: needle_pyramid,
        },
        Needle {
            name: "bipyramid A2B3 (D3h)",
            label: "D3h",
            order: 12,
            build: needle_bipyramid,
        },
    ];
    // The lever from which each needle must keep its group through noise of a tenth of the
    // tolerance per atom (1e-5 bohr, ten times what a coordinate written to six decimals carries).
    let through_a_tenth = [1.5, 1.5, 1.5, 1.5, 3., 1.5, 1.5, 1.5];
    // The lever from which each needle must keep its group through noise of a third of the
    // tolerance (never, for the three that lose operations there).
    let through_a_third = [
        2.,
        1.5,
        f64::INFINITY,
        2.,
        5.,
        f64::INFINITY,
        1.5,
        f64::INFINITY,
    ];
    let levers = [1.5, 2., 3., 5., 8., 12., 20., 50., 100., 200., 500., 1000.];
    let amplitudes = [0., 1. / 3., 0.1, 0.03, 0.01];
    let draws = 6;
    let mut unexpected = vec![];
    let mut loose = vec![];
    let mut misread = vec![];
    let mut disagree = vec![];
    let mut unresolved = 0;
    for (n, needle) in needles.iter().enumerate() {
        for (r, ratio) in levers.iter().enumerate() {
            let (exact, labels) = at_lever(needle.build, ratio * MOLECULE_TOLERANCE);
            let measured = lever(&exact, &labels) / MOLECULE_TOLERANCE;
            assert!(
                (measured - ratio).abs() < 1e-6 * ratio,
                "{measured} {ratio}"
            );
            let views: Vec<Vec<[f64; 3]>> = (0..3)
                .map(|v| {
                    if v == 0 {
                        return exact.clone();
                    }
                    let (q, shift) = frame(700 + 10 * n as u64 + v);
                    exact
                        .iter()
                        .map(|p| (q * Vector3::from(*p) + shift).into())
                        .collect()
                })
                .collect();
            for (a, amplitude) in amplitudes.iter().enumerate() {
                let mut counts = BTreeMap::<&str, usize>::new();
                let mut worst = vec![];
                let mut defect = 0_f64;
                for draw in 0..if *amplitude == 0. { 1 } else { draws } {
                    for (v, view) in views.iter().enumerate() {
                        let seed = (((n * levers.len() + r) * amplitudes.len() + a) * draws + draw)
                            * 3
                            + v;
                        let mut noise = Draws((seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                        let noisy: Vec<[f64; 3]> = view
                            .iter()
                            .map(|p| {
                                let shift = noise.direction() * (amplitude * MOLECULE_TOLERANCE);
                                [p[0] + shift.x, p[1] + shift.y, p[2] + shift.z]
                            })
                            .collect();
                        let (category, detail, closure, agrees) = judge(needle, &noisy, &labels);
                        *counts.entry(category).or_default() += 1;
                        if category != "linear" {
                            defect = defect.max(closure);
                        }
                        unresolved += usize::from(category == "unresolved");
                        if category == "unresolved" {
                            // The run-log block names what it cannot say: no representation
                            // text, no operation counts of a group that is not one.
                            let fields = fields_of(&noisy, &labels, None, true, true);
                            let text: String = fields.values().cloned().collect();
                            if fields["point_group"] != "unresolved"
                                || text.contains("irreducible representations")
                                || text.contains("double cover of")
                                || fields["magnetic_symmetry"] != fields["spin_orbit_double_group"]
                            {
                                disagree.push(format!(
                                    "{} d = {ratio} tol, noise {amplitude} tol: the block of an \
                                     unresolved group: {fields:?}",
                                    needle.name
                                ));
                            }
                        }
                        if matches!(category, "label" | "group") {
                            misread.push(format!(
                                "{} d = {ratio} tol, noise {amplitude} tol, draw {draw} view {v}: \
                                 {detail}",
                                needle.name
                            ));
                        }
                        if !agrees {
                            disagree.push(format!(
                                "{} d = {ratio} tol, noise {amplitude} tol, draw {draw} view {v}: \
                                 {detail}",
                                needle.name
                            ));
                        }
                        let held = (*amplitude == 0. && *ratio >= 3.)
                            || (*amplitude <= 0.1 && *ratio >= through_a_tenth[n])
                            || *ratio >= through_a_third[n];
                        // Noise moves the lever by up to about four times its amplitude: a
                        // geometry that close to the linear bound can be made linear.
                        let made_linear = category == "linear" && *ratio < 1. + 4. * amplitude;
                        if held && category != "ok" && !made_linear {
                            unexpected.push(format!(
                                "{} d = {ratio} tol, noise {amplitude} tol, draw {draw} view {v}: \
                                 {detail}",
                                needle.name
                            ));
                        }
                        // A group read as the exact molecule's closes to rounding, however much
                        // noise the atoms carry: the products of its operations are operations.
                        if category == "ok" && closure > 1e-9 {
                            worst.push(format!(
                                "{} d = {ratio} tol, noise {amplitude} tol: closure {closure:.2e} \
                                 above 1e-9",
                                needle.name
                            ));
                        }
                    }
                }
                println!(
                    "{:<30} d = {:>6} tol  noise {:.2} tol  closure {:.1e} ({:.1} noise/d)  {counts:?}",
                    needle.name,
                    ratio,
                    amplitude,
                    defect,
                    if *amplitude > 0. {
                        defect * ratio / amplitude
                    } else {
                        0.
                    }
                );
                loose.extend(worst);
            }
        }
    }
    assert!(
        unexpected.is_empty(),
        "a needle that must keep its group lost it: {unexpected:#?}"
    );
    assert!(
        loose.is_empty(),
        "the operations of a group read right close worse than rounding: {loose:#?}"
    );
    assert!(
        misread.is_empty(),
        "a wrong label or a refused group with the right count: {misread:#?}"
    );
    assert!(
        disagree.is_empty(),
        "the label and `PointGroup::of` disagree on whether the operations are a group: \
         {disagree:#?}"
    );
    assert!(
        unresolved > 0,
        "the grid reaches no geometry whose operations do not close"
    );
}

/// The three-atom ring of a pyramid with its apex 4 bohr above, one ring atom moved by `shift`
/// along y, all of one element: the smallest input whose operations close only to the tilt the
/// noise gives them, and whose group the label and `PointGroup::of` must still read exactly.
fn pyramid_with_a_moved_ring_atom(radius: f64, shift: f64) -> Vec<[f64; 3]> {
    let mut points = vec![[0., 0., 4.]];
    points.extend(ring(radius));
    points[1][1] += shift;
    points
}

#[test]
fn a_pyramid_with_one_ring_atom_moved_inside_the_tolerance_keeps_its_group() {
    // The ring radius is the lever of the frame: 5 to 1000 tolerances. The atom moves by 0.01 to
    // 0.1 tolerance (1e-6 to 1e-5 bohr, the rounding of a six-decimal coordinate and ten times
    // it). The label and the group the SCF projects onto must both be the exact `C3v`'s.
    let labels = [1_u8; 4];
    for radius in [5., 20., 100., 1000.] {
        for shift in [0.01, 0.03, 0.1] {
            let points = pyramid_with_a_moved_ring_atom(
                radius * MOLECULE_TOLERANCE,
                shift * MOLECULE_TOLERANCE,
            );
            let case = format!("ring radius {radius} tol, atom moved {shift} tol");
            let fields = fields_of(&points, &labels, None, false, false);
            assert_eq!(fields["point_group"], "C3v", "{case}");
            let group = PointGroup::of(&points, &labels, MOLECULE_TOLERANCE, SHELL_L)
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            assert_eq!((group.label.as_str(), group.operations.len()), ("C3v", 6));
            // The operations as closed still permute the atoms (the force projector's matching at
            // 1e-3 bohr, 10 tolerances): the group is usable, not only built.
            if projector_resolves(&points, &labels) {
                group
                    .projector(&points, &labels)
                    .unwrap_or_else(|e| panic!("{case}: {e}"));
            }
            // Its table is a group: the operations are closed products of one another, to
            // rounding and not to the 1e-3 the group is read with.
            for (a, b) in group
                .operations
                .iter()
                .flat_map(|a| group.operations.iter().map(move |b| (a, b)))
            {
                let product = a * b;
                let nearest = group
                    .operations
                    .iter()
                    .map(|c| (product - c).amax())
                    .fold(f64::INFINITY, f64::min);
                assert!(nearest < 1e-9, "{case}: product defect {nearest:.2e}");
            }
        }
    }
}

/// Whether `operation`, acting about `center`, sends every atom onto an atom of its element within
/// `tolerance`: the claim the search makes of every operation it returns.
fn maps_every_atom(
    points: &[[f64; 3]],
    labels: &[u8],
    center: &Vector3<f64>,
    operation: &Operation,
    tolerance: f64,
) -> bool {
    points.iter().zip(labels).all(|(p, z)| {
        let image = operation * (Vector3::from(*p) - center);
        points.iter().zip(labels).any(|(q, w)| {
            w == z && (image - (Vector3::from(*q) - center)).norm() <= tolerance * (1. + 1e-12)
        })
    })
}

#[test]
fn operations_closed_to_a_group_still_map_every_atom_or_the_molecule_is_unresolved() {
    // The operations of a needle that carry noise of a third of the tolerance or more are tilted,
    // and averaging them onto a group (`mandacaru_math::symmetry`) moves the image of an atom by
    // the tilt times its distance from the center, several tolerances where the tilt is large. The
    // search must then keep the operations it found and say `resolved == false`: never return a
    // closed set that does not map the molecule onto itself. Checked at the tolerance of the label
    // and at the one the orbitals are represented with (`ORBITAL_TOLERANCE`), on every needle,
    // across the lever arm, for noise from a fifth of the tolerance to most of it (the draws that
    // trip the check are rare, 12 and 18 of about 47000 at the two tolerances, from 0.4 of the
    // tolerance up, in the rhombus, the pyramid and the bipyramid; run with `--nocapture` to list
    // them):
    // - every operation returned maps every atom onto an atom of its element within the tolerance
    //   (a linear draw has the sampled axial group and is not checked);
    // - an unresolved draw is `unresolved` in the label (`point_group` at the label's tolerance,
    //   `orbital_symmetry_group` at the orbital one), and `PointGroup::of` refuses it;
    // - at least one draw at each tolerance is unresolved, so the check is exercised.
    let builds: [fn(f64) -> Built; 8] = [
        bent_triatomic,
        bent_unlike_triatomic,
        trans_bent_chain,
        cis_bent_chain,
        twisted_chain,
        needle_rhombus,
        needle_pyramid,
        needle_bipyramid,
    ];
    let levers = [1.5, 2., 3., 5., 12., 50., 200.];
    let amplitudes = [0.2, 0.25, 0.3, 1. / 3., 0.4, 0.5, 0.7];
    let draws = 60;
    let mut failures = vec![];
    for tolerance in [MOLECULE_TOLERANCE, ORBITAL_TOLERANCE] {
        let (mut unresolved, mut closed, mut total) = (0, 0, 0);
        let mut by_needle = [0_usize; 8];
        for (n, build) in builds.iter().enumerate() {
            for (r, ratio) in levers.iter().enumerate() {
                let (exact, labels) = at_lever(*build, ratio * tolerance);
                for (a, amplitude) in amplitudes.iter().enumerate() {
                    for draw in 0..draws {
                        for v in 0..2 {
                            let seed = ((((n * levers.len() + r) * amplitudes.len() + a) * draws
                                + draw)
                                * 2
                                + v) as u64;
                            let mut noise = Draws(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
                            let (q, shift) = frame(900 + seed % 7);
                            let noisy: Vec<[f64; 3]> = exact
                                .iter()
                                .map(|p| {
                                    let moved = if v == 0 {
                                        Vector3::from(*p)
                                    } else {
                                        q * Vector3::from(*p) + shift
                                    };
                                    (moved + noise.direction() * (amplitude * tolerance)).into()
                                })
                                .collect();
                            let found = operations(&noisy, &labels, tolerance, SHELL_L).unwrap();
                            let centered: Vec<Vector3<f64>> = noisy
                                .iter()
                                .map(|p| Vector3::from(*p) - found.center)
                                .collect();
                            if mandacaru_math::symmetry::is_linear(&centered, tolerance) {
                                continue;
                            }
                            total += 1;
                            let case = format!(
                                "tolerance {tolerance}, build {n}, lever {ratio} tol, noise \
                                 {amplitude} tol, draw {draw} view {v}"
                            );
                            if let Some(i) = found.operations.iter().position(|op| {
                                !maps_every_atom(&noisy, &labels, &found.center, op, tolerance)
                            }) {
                                failures.push(format!(
                                    "{case}: operation {i} of {} (resolved {}) maps an atom \
                                     off every atom of its element",
                                    found.operations.len(),
                                    found.resolved
                                ));
                            }
                            if found.resolved {
                                closed += 1;
                                continue;
                            }
                            unresolved += 1;
                            by_needle[n] += 1;
                            println!("{case}: {} operations found", found.operations.len());
                            let fields = fields_of(&noisy, &labels, None, false, false);
                            let label = if tolerance == MOLECULE_TOLERANCE {
                                fields["point_group"].clone()
                            } else {
                                fields["orbital_symmetry_group"]
                                    .split(" (")
                                    .next()
                                    .unwrap()
                                    .to_string()
                            };
                            let group = PointGroup::of(&noisy, &labels, tolerance, SHELL_L);
                            if label != "unresolved" || group.is_ok() {
                                failures.push(format!(
                                    "{case}: unresolved operations read as {label}, group \
                                     built {}",
                                    group.is_ok()
                                ));
                            }
                        }
                    }
                }
            }
        }
        println!(
            "tolerance {tolerance}: {total} finite draws, {unresolved} unresolved, {closed} \
             resolved; unresolved by needle {by_needle:?}"
        );
        if unresolved == 0 {
            failures.push(format!(
                "tolerance {tolerance}: no draw closes to a group that takes an atom off its image"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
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
