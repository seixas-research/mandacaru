//! CF-6, the symmetrizer on its own (no SCF): the group average of a per-atom vector and of a
//! rank-2 tensor over the operations a reduced k mesh was built with, and the checks that refuse
//! operations which do not reproduce the snapshot's node permutations, atoms or lattice.
use mandacaru_math::Context;
use mandacaru_periodic::node_map::NodeMap;
use mandacaru_periodic::point_group::PointGroup;
use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};
use nalgebra::{Matrix3, Vector3};
use serde_json::{json, Value};

const N: usize = 4;

fn cubic() -> Matrix3<f64> {
    Matrix3::identity() * 5.0
}

/// A body-centred pair in a cubic cell.
fn centers() -> Vec<[f64; 3]> {
    vec![[0., 0., 0.], [2.5, 2.5, 2.5]]
}

/// The node map of `x -> W x` on an `N^3` grid (as the SCF carries it).
fn permutation(w: [[i64; 3]; 3]) -> NodeMap {
    NodeMap::new([N; 3], w, [0; 3]).unwrap()
}

const IDENTITY: [[i64; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
/// A half turn about z (with the identity a closed group, so the average is a projector).
const C2: [[i64; 3]; 3] = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];

fn flat(w: [[i64; 3]; 3]) -> Vec<i64> {
    w.iter().flatten().copied().collect()
}

fn operations() -> Value {
    json!({
        "rotations": [flat(IDENTITY), flat(C2)],
        "translations": [[0., 0., 0.], [0., 0., 0.]],
        "atom_maps": [[0, 1], [0, 1]],
    })
}

fn parse(operations: &Value) -> mandacaru_math::Result<PointGroup> {
    PointGroup::parse(
        &Context::new(Some(1), 1 << 20).unwrap(),
        operations,
        &cubic(),
        &centers(),
        [N; 3],
        &[permutation(IDENTITY), permutation(C2)],
    )
}

#[test]
fn the_average_of_a_vector_is_invariant_and_idempotent() {
    let group = parse(&operations()).unwrap();
    assert_eq!(group.len(), 2);
    let mut f = [[1.0, 0.4, 0.3], [-0.4, 0.7, -0.3]];
    group.vectors(&mut f);
    // The half turn flips x and y: only the component along the axis survives on an atom it maps to itself.
    assert_eq!(f, [[0.0, 0.0, 0.3], [0.0, 0.0, -0.3]]);
    let once = f;
    group.vectors(&mut f);
    assert_eq!(f, once, "the average is a projector");
    // The result is covariant: F[s(A)] = R_s F[A].
    for (r, map) in group.rotations().iter().zip(group.atom_maps()) {
        for a in 0..2 {
            let rotated: [f64; 3] = (r * Vector3::from(once[a])).into();
            for i in 0..3 {
                assert!((once[map[a]][i] - rotated[i]).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn the_average_of_a_tensor_is_the_group_average() {
    let group = parse(&operations()).unwrap();
    let mut g = [[1., 0.2, 0.7], [0.5, 3., 0.1], [0.4, 0.3, 7.]];
    group.tensor(&mut g);
    // The half turn about z keeps the xx, yy, zz and the xy block and flips every entry that has one z index.
    assert_eq!(g, [[1., 0.2, 0.], [0.5, 3., 0.], [0., 0., 7.]]);
    let before = g;
    group.tensor(&mut g);
    assert_eq!(g, before);
}

#[test]
fn a_wrong_atom_map_changes_the_average() {
    let group = parse(&operations()).unwrap();
    let swapped = PointGroup::from_parts(group.rotations().to_vec(), vec![vec![1, 0]; 2]);
    let mut right = [[0., 0., 1.], [0., 0., 0.]];
    let mut wrong = right;
    group.vectors(&mut right);
    swapped.vectors(&mut wrong);
    assert_eq!(right, [[0., 0., 1.], [0., 0., 0.]]);
    assert_eq!(wrong, [[0., 0., 0.], [0., 0., 1.]]);
}

#[test]
fn operations_that_do_not_belong_to_the_snapshot_are_refused() {
    let refused = |edit: &dyn Fn(&mut Value)| {
        let mut ops = operations();
        edit(&mut ops);
        parse(&ops).is_err()
    };
    // A fractional rotation, a rotation that is not orthogonal in the cell, an atom map that is
    // not a permutation, one that sends an atom where it does not go, a translation the grid
    // cannot carry, and the wrong count.
    assert!(refused(&|o| o["rotations"][1][0] = json!(0.5)));
    assert!(refused(
        &|o| o["rotations"][1] = json!([1, 1, 0, 0, 1, 0, 0, 0, 1])
    ));
    assert!(refused(&|o| o["atom_maps"][1] = json!([0, 0])));
    assert!(refused(&|o| o["atom_maps"][1] = json!([1, 0])));
    assert!(refused(&|o| o["translations"][1] = json!([0.3, 0., 0.])));
    assert!(refused(&|o| {
        o["rotations"].as_array_mut().unwrap().pop();
    }));
    // A node map that is not the one the operation generates (the half turn's rows swapped).
    let wrong = permutation([[0, -1, 0], [-1, 0, 0], [0, 0, 1]]);
    assert!(PointGroup::parse(
        &Context::new(Some(1), 1 << 20).unwrap(),
        &operations(),
        &cubic(),
        &centers(),
        [N; 3],
        &[permutation(IDENTITY), wrong]
    )
    .is_err());
    // The unedited block parses.
    assert!(parse(&operations()).is_ok());
}

/// A tetragonal cell (5 x 5 x 6.5 bohr) with a cation at the origin and two anions at
/// `(1/2, 1/2, 0.3)` and `(1/2, 1/2, 0.7)`: the mirror `z -> -z` swaps the two anions, so the
/// space group has 16 operations and a force on an anion may point along z, opposite on its image.
const TETRAGONAL: [[f64; 3]; 3] = [[0., 0., 0.], [0.5, 0.5, 0.3], [0.5, 0.5, 0.7]];
const SPECIES: [u32; 3] = [55, 17, 17];

fn lattice() -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(5., 5., 6.5))
}

fn cartesian(fractional: &[[f64; 3]]) -> Vec<[f64; 3]> {
    fractional
        .iter()
        .map(|f| (lattice() * Vector3::from(*f)).into())
        .collect()
}

/// The group a detection keeps for `TETRAGONAL` with the anion moments `moments` (none when
/// empty).
fn detected(moments: &[f64]) -> mandacaru_math::Result<PointGroup> {
    let structure = Structure::from_columns(lattice(), &TETRAGONAL, &SPECIES);
    let magnetism = if moments.is_empty() {
        Magnetism::None
    } else {
        Magnetism::Collinear(moments.to_vec())
    };
    let ctx = Context::new(Some(1), 1 << 24).unwrap();
    let detection = detect(&ctx, &structure, &magnetism, Tolerances::DEFAULT)?;
    PointGroup::of_detection(&detection, structure.lattice(), 3)
}

#[test]
fn a_crystals_detected_group_projects_a_perturbed_force_onto_the_symmetric_subspace() {
    let group = detected(&[]).unwrap();
    assert_eq!(group.len(), 16);
    // Nothing is symmetric about this force: a different vector on every atom.
    let raw = [[0.4, -0.3, 0.2], [0.1, 0.5, 0.9], [-0.2, 0.25, 0.3]];
    let mut f = raw;
    group.vectors(&mut f);
    // The cation sits on the full site symmetry of the cell, so no force survives on it; an anion
    // keeps only the part along the axis, antisymmetric between the two anions.
    let expected = [[0., 0., 0.], [0., 0., 0.3], [0., 0., -0.3]];
    for a in 0..3 {
        for c in 0..3 {
            assert!((f[a][c] - expected[a][c]).abs() < 1e-14, "{f:?}");
        }
    }
    // Covariance from the operations alone, and idempotence.
    let mut worst: f64 = 0.;
    for (r, map) in group.rotations().iter().zip(group.atom_maps()) {
        for a in 0..3 {
            let moved = r * Vector3::from(f[a]);
            worst = worst.max((moved - Vector3::from(f[map[a]])).amax());
        }
    }
    let mut again = f;
    group.vectors(&mut again);
    let drift = (0..3)
        .flat_map(|a| (0..3).map(move |c| (a, c)))
        .map(|(a, c)| (again[a][c] - f[a][c]).abs())
        .fold(0., f64::max);
    println!("crystal covariance {worst:.3e}, idempotence {drift:.3e}");
    assert!(worst < 1e-14 && drift < 1e-14);
    // Only the opposite displacement of the two anions along z is symmetric.
    assert_eq!(group.dimension(), 1);
    // The geometry holds the group, also with an anion moved by a lattice vector and with every
    // atom shifted along z (the operations' translations move with it).
    let lattice = lattice();
    let mut positions = cartesian(&TETRAGONAL);
    group
        .check_geometry(&positions, Some(&lattice), 1e-3)
        .unwrap();
    positions[2][0] += 5.;
    group
        .check_geometry(&positions, Some(&lattice), 1e-3)
        .unwrap();
    for p in &mut positions {
        p[2] += 0.4;
    }
    group
        .check_geometry(&positions, Some(&lattice), 1e-3)
        .unwrap();
    // One anion moved off its axis leaves the group, and the refusal says where.
    positions[1][0] += 0.05;
    match group.check_geometry(&positions, Some(&lattice), 1e-3) {
        Err(mandacaru_math::Error::Unsupported(text)) => {
            assert!(
                text.contains("no longer holds the symmetry") && text.contains("operation"),
                "{text}"
            )
        }
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    }
}

/// The projection reports the largest per-atom norm of what it discards, and the moment and cell
/// checks a constraint runs are the group type's own (the binding only calls them).
#[test]
fn the_projection_reports_what_it_discards_and_the_constraint_checks_are_the_groups() {
    let group = detected(&[]).unwrap();
    // A symmetric force (the opposite z force of the two anions) loses nothing.
    let mut symmetric = [[0., 0., 0.], [0., 0., 0.3], [0., 0., -0.3]];
    assert!(group.project(&mut symmetric) < 1e-14);
    // The cation keeps nothing (norm sqrt(0.29)) and each anion keeps only its z part, the
    // opposite average: anion 1 loses (0.1, 0.5, 0.6), the largest discarded norm.
    let mut force = [[0.4, -0.3, 0.2], [0.1, 0.5, 0.9], [-0.2, 0.25, 0.3]];
    let discarded = group.project(&mut force);
    let expected = (0.1f64 * 0.1 + 0.5 * 0.5 + 0.6 * 0.6).sqrt();
    println!("discarded {discarded:.6e}, expected {expected:.6e}");
    assert!((discarded - expected).abs() < 1e-14);
    // The moments a constraint reads: none, below the threshold, and above it.
    assert!(!PointGroup::moments_given(None, 1e-3));
    assert!(!PointGroup::moments_given(Some(&[[0., 0., 1e-6]]), 1e-3));
    assert!(PointGroup::moments_given(
        Some(&[[0., 0., 0.], [0., -0.5, 0.]]),
        1e-3
    ));
    // The cell the group was found for, as ASE hands it (Angstrom, vectors as rows).
    let lattice = lattice();
    let per_angstrom = mandacaru_math::LengthUnit::Angstrom.to_bohr(1.);
    let mut cell: Vec<f64> = (0..9)
        .map(|k| lattice[(k % 3, k / 3)] / per_angstrom)
        .collect();
    PointGroup::check_cell(&lattice, &cell, 1e-6).unwrap();
    cell[0] += 0.01;
    match PointGroup::check_cell(&lattice, &cell, 1e-6) {
        Err(mandacaru_math::Error::Unsupported(text)) => {
            assert!(text.contains("keeps the cell it was built for"), "{text}")
        }
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    }
    assert!(PointGroup::check_cell(&lattice, &cell[..8], 1e-6).is_err());
}

#[test]
fn opposite_anion_moments_keep_the_magnetic_group_the_force_path_keeps() {
    // The moments are opposite on the two anions: the mirror that swaps them would flip a spin,
    // and a collinear detection does not keep spin flips, so half the operations go and the two
    // anions are no longer tied (nor is the cation's z force forced to zero). The same detection
    // the setup runs, so the same group.
    let magnetic = detected(&[0., 1., -1.]).unwrap();
    assert_eq!(magnetic.len(), 8);
    // The three z displacements are independent now.
    assert_eq!(magnetic.dimension(), 3);
    let mut f = [[0.4, -0.3, 0.2], [0.1, 0.5, 0.9], [-0.2, 0.25, 0.3]];
    magnetic.vectors(&mut f);
    let expected = [[0., 0., 0.2], [0., 0., 0.9], [0., 0., 0.3]];
    for a in 0..3 {
        for c in 0..3 {
            assert!((f[a][c] - expected[a][c]).abs() < 1e-14, "{f:?}");
        }
    }
}

#[test]
fn a_crystal_with_no_symmetry_has_no_group_to_keep_by_name() {
    // Two atoms of different species whose coordinates differ by 0.45, 0.43 and -0.15: no half
    // cell, so no mirror, half turn or inversion maps either atom onto itself.
    let fractional = [[0.1, 0.2, 0.3], [0.55, 0.63, 0.15]];
    let structure = Structure::from_columns(
        Matrix3::from_diagonal(&Vector3::new(5., 6., 7.)),
        &fractional,
        &[1, 2],
    );
    let ctx = Context::new(Some(1), 1 << 24).unwrap();
    let detection = detect(&ctx, &structure, &Magnetism::None, Tolerances::DEFAULT).unwrap();
    match PointGroup::of_detection(&detection, structure.lattice(), 2) {
        Err(mandacaru_math::Error::Unsupported(text)) => {
            assert!(text.contains("no symmetry to keep"), "{text}")
        }
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    }
}
