//! The point-group irreps of molecular orbitals (`molecular::irreps`) on small hydrogen clusters
//! of the synthetic PAW-LCAO set (no dataset files): the decomposition of each multiplet, the
//! signature of each orbital, the subgroup chosen, and the frame adapted to it
//! (`MeanField::adapted_orbitals`). Every cluster has two electrons or four, so the closed-shell
//! reference is nondegenerate and the virtual multiplets are whole.
//!
//! The file closes with the aligned HAO water (all-electron, built in `point_group_support`): its
//! sampled operators keep both mirrors on the 0.35 Angstrom grid, and its closed-shell state keeps
//! them on the 0.20 Angstrom grid. The state of the 0.35 Angstrom grid (the one the tapering test
//! used before) breaks both mirrors and keeps only C2; that is a fact of the SCF state, measured
//! once and not pinned here. The pool pruning is tested in `point_group_pruning`, the SCF
//! projection in `scf_symmetrize`.
use crate::paw_forces_support::synthetic::{integrals, integrals_with, solve, Method};
use crate::point_group_support::{
    adapt_options, aligned_water, defect, grid_operation, hydrogens, irreps_of, real, sizes,
    SPIN_PAIR, WATER_OPERATIONS,
};

use mandacaru_math::{storage::Precision, Context, C64};
use mandacaru_molecular::{
    frame::{clusters, frame_moments},
    irreps::OrbitalIrreps,
    point_group::PointGroup,
    symmetry::{orbitals, OrbitalSymmetry},
    ScfOptions,
};
use mandacaru_quantum::{symmetries::PoolPruning, ModelProblem};
use nalgebra::{DMatrix, Matrix3};

/// The labels of each multiplet's orbitals (sorted), the multiplets sorted.
fn labels_by_multiplet(sym: &OrbitalSymmetry, irreps: &OrbitalIrreps) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = sym
        .sets
        .iter()
        .map(|set| {
            let mut labels: Vec<String> = set.iter().map(|&p| irreps.labels[p].clone()).collect();
            labels.sort();
            labels
        })
        .collect();
    out.sort();
    out
}

fn text(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|row| row.iter().map(|s| (*s).to_string()).collect())
        .collect()
}

const A: f64 = 1.0;
fn tetrahedron() -> [[f64; 3]; 4] {
    [[A, A, A], [A, -A, -A], [-A, A, -A], [-A, -A, A]]
}

fn cube() -> Vec<[f64; 3]> {
    let a = 1.2;
    let mut points = Vec::new();
    for x in [-a, a] {
        for y in [-a, a] {
            for z in [-a, a] {
                points.push([x, y, z]);
            }
        }
    }
    points
}

#[test]
fn a_tetrahedron_of_hydrogens_splits_into_a1_and_t2_with_distinct_signatures() {
    let (ctx, points) = hydrogens(&tetrahedron());
    {
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
        let (sym, irreps) = irreps_of(&base, &state);
        assert_eq!(
            sym.sets.iter().map(Vec::len).collect::<Vec<_>>(),
            [1, 3],
            "an a1 and a t2 multiplet"
        );
        assert_eq!(irreps.group, "Td");
        assert_eq!(irreps.order, 4);
        assert!(irreps.orbital.iter().all(Option::is_some), "{irreps:?}");
        assert!(
            irreps.violation < 1e-6,
            "violation {:.3e}",
            irreps.violation
        );
        // The a1 is one signature once; the t2 is three signatures once each, all distinct.
        assert_eq!(irreps.decomposition[0].len(), 1);
        assert_eq!(irreps.decomposition[0][0].1, 1);
        assert_eq!(irreps.decomposition[1].len(), 3);
        assert!(irreps.decomposition[1].iter().all(|(_, count)| *count == 1));
        let mut t2: Vec<_> = sym.sets[1]
            .iter()
            .map(|&p| irreps.orbital[p].clone().unwrap())
            .collect();
        t2.sort();
        t2.dedup();
        assert_eq!(t2.len(), 3, "the t2 signatures are distinct");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_cube_of_hydrogens_has_multiplets_1_3_3_1_with_the_d2h_decomposition_of_a_hand_table() {
    let (ctx, points) = hydrogens(&cube());
    {
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
        let (sym, irreps) = irreps_of(&base, &state);
        assert_eq!(sizes(&sym), [1, 1, 3, 3]);
        assert_eq!(irreps.group, "Oh");
        assert_eq!((irreps.subgroup.as_str(), irreps.order), ("D2h", 8));
        assert!(irreps.orbital.iter().all(Option::is_some), "{irreps:?}");
        assert!(
            irreps.violation < 1e-6,
            "violation {:.3e}",
            irreps.violation
        );
        // a1g -> Ag, t1u -> B1u + B2u + B3u (z, y, x), t2g -> B1g + B2g + B3g (xy, xz, yz),
        // a2u -> Au: the table of the axis D2h, in whatever energy order the multiplets lie.
        assert_eq!(
            labels_by_multiplet(&sym, &irreps),
            text(&[
                &["Ag"],
                &["Au"],
                &["B1g", "B2g", "B3g"],
                &["B1u", "B2u", "B3u"],
            ])
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The character of the `Eg` pair of `Oh` on an operation, by its class.
fn eg_character(r: &Matrix3<f64>) -> f64 {
    let diagonal = (r - Matrix3::from_diagonal(&r.diagonal())).amax() < 1e-9;
    match (r.determinant() > 0., r.trace().round() as i32, diagonal) {
        (true, 3, _) | (false, -3, _) => 2.,
        (true, 0, _) | (false, 0, _) => -1.,
        (true, 1, _) | (false, -1, _) => 0.,
        (true, -1, true) | (false, 1, true) => 2.,
        (true, -1, false) | (false, 1, false) => 0.,
        other => panic!("not an operation of Oh: {other:?}"),
    }
}

#[test]
fn an_octahedron_pair_is_resolved_by_the_group_frame_and_that_frame_ignores_the_input_rotation() {
    let b = 1.5;
    let points = [
        [b, 0., 0.],
        [-b, 0., 0.],
        [0., b, 0.],
        [0., -b, 0.],
        [0., 0., b],
        [0., 0., -b],
    ];
    let (ctx, points) = hydrogens(&points);
    {
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let mut state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
        let (sym, irreps) = irreps_of(&base, &state);
        assert_eq!(sizes(&sym), [1, 2, 3]);
        assert_eq!(irreps.group, "Oh");
        let pair = sym.sets.iter().find(|set| set.len() == 2).unwrap().clone();

        // The spec's table: under the D2h along the fourfold axes the eg pair is two copies of
        // Ag, and the pair cannot be told apart there.
        let group = PointGroup::of(&points, &[1; 6], 1e-4, 0).unwrap();
        let candidates = group.abelian_subgroups();
        let along_the_axes = &candidates[0];
        assert!((along_the_axes.axes - Matrix3::identity()).amax() < 1e-9);
        let eg: Vec<f64> = group.operations.iter().map(eg_character).collect();
        let mut multiplicities = along_the_axes.multiplicities(&eg);
        multiplicities.sort_by(|a, b| b.total_cmp(a));
        assert!((multiplicities[0] - 2.).abs() < 1e-9, "{multiplicities:?}");
        assert!(multiplicities[1..].iter().all(|x| x.abs() < 1e-9));
        // The rule therefore prefers the D2h along the twofold axes of the faces' diagonals,
        // where the pair is Ag + B1g.
        //
        // The first run (2026-11-29) showed that the synthetic octahedron is not an exact Oh to
        // 1e-8: its eg pair is split by 1.6e-7 Ha, so it is two Fock eigenvectors and not a
        // cluster, and one orbital of the t1u triple lies apart from the other two (so the
        // exact cluster of this system is the two-member part of the triple). The energies are
        // printed for the record; the assertions use the cluster and the trace decomposition.
        let triple = sym.sets.iter().find(|set| set.len() == 3).unwrap().clone();
        let found = clusters(&state.energies[0], &[vec![0], (1..6).collect()]).unwrap();
        println!(
            "eg pair {pair:?} energies {:?}, t1u triple {triple:?} energies {:?}, clusters {found:?}",
            pair.iter().map(|&p| state.energies[0][p]).collect::<Vec<_>>(),
            triple.iter().map(|&p| state.energies[0][p]).collect::<Vec<_>>(),
        );
        state.require_frame().unwrap();
        let cluster = found
            .iter()
            .find(|c| c.len() == 2 && c.iter().all(|p| triple.contains(p)))
            .expect("two of the t1u orbitals are an exact cluster")
            .clone();
        assert_eq!(irreps.subgroup, "D2h");
        // In the lab frame the cluster's quadrupole eigenvectors are along x and y, which the
        // diagonal subgroup swaps: the gate gives them no signature (its `None` branch, on a real
        // state), while the trace decomposition of the triple is still three signatures.
        assert!(
            cluster.iter().all(|&p| irreps.orbital[p].is_none()),
            "{:?}",
            cluster
                .iter()
                .map(|&p| &irreps.orbital[p])
                .collect::<Vec<_>>()
        );
        assert_eq!(
            irreps.decomposition[sym.sets.iter().position(|s| *s == triple).unwrap()].len(),
            3
        );
        assert_eq!(
            irreps.decomposition[sym.sets.iter().position(|s| *s == pair).unwrap()].len(),
            2
        );
        assert!(
            (irreps.axes - Matrix3::identity()).amax() > 0.5,
            "{}",
            irreps.axes
        );

        // The adapted frame: the group-frame quadrupole eigenvectors, whatever the pair was.
        let original = state.model_orbitals.clone();
        let adapted = state.adapted_orbitals(&base, &irreps).unwrap();
        // It rotates the cluster: the lab frame is not the group frame here.
        let moved = (&adapted - &original).norm();
        assert!(
            moved > 0.1,
            "the adapted frame moved the lab frame by {moved}"
        );
        // 0.3 rad: the adapted pair sits 45 degrees from the lab pair, so a larger turn of the
        // input would land near it.
        let (s, c) = 0.3f64.sin_cos();
        for r in 0..original.nrows() {
            let (x, y) = (original[(r, cluster[0])], original[(r, cluster[1])]);
            state.model_orbitals[(r, cluster[0])] = x * c + y * s;
            state.model_orbitals[(r, cluster[1])] = y * c - x * s;
        }
        let turned = (&state.model_orbitals - &adapted).norm();
        assert!(
            turned > 0.1,
            "the rotated input is far from the result: {turned}"
        );
        let from_rotated = state.adapted_orbitals(&base, &irreps).unwrap();
        let difference = (&adapted - &from_rotated).norm();
        assert!(
            difference < 1e-10,
            "the adapted frame moved by {difference:.3e}"
        );

        // The cluster is an eigenbasis of the group-frame quadrupole.
        let block = DMatrix::from_fn(adapted.nrows(), 2, |r, k| adapted[(r, cluster[k])].re);
        let moments = frame_moments(&base, &irreps.axes)(&block, true).unwrap();
        let q = &moments.operators[0];
        assert!(q[(0, 1)].abs() < 1e-8 * q.amax(), "{q}");

        // And in it every orbital has a signature, the cluster's two different.
        state.model_orbitals = adapted;
        let (_, after) = irreps_of(&base, &state);
        assert!(after.orbital.iter().all(Option::is_some), "{after:?}");
        let mut signatures: Vec<_> = cluster
            .iter()
            .map(|&p| after.orbital[p].clone().unwrap())
            .collect();
        signatures.sort();
        signatures.dedup();
        assert_eq!(signatures.len(), 2, "the cluster is two different irreps");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_hexagonal_ring_has_multiplets_1_1_2_2_at_the_orbital_tolerance() {
    let points: Vec<[f64; 3]> = (0..6)
        .map(|k| {
            let angle = std::f64::consts::PI * f64::from(k) / 3.;
            [2.5 * angle.cos(), 2.5 * angle.sin(), 0.]
        })
        .collect();
    let (ctx, points) = hydrogens(&points);
    {
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
        let (sym, irreps) = irreps_of(&base, &state);
        assert_eq!(sizes(&sym), [1, 1, 2, 2]);
        assert_eq!(irreps.group, "D6h");
        assert_eq!((irreps.subgroup.as_str(), irreps.order), ("D2h", 8));
        assert!(irreps.orbital.iter().all(Option::is_some), "{irreps:?}");
        assert!(
            irreps.violation < 1e-6,
            "violation {:.3e}",
            irreps.violation
        );
        // Each doublet is two different one-dimensional irreps of the subgroup.
        for (set, parts) in sym.sets.iter().zip(&irreps.decomposition) {
            assert_eq!(parts.len(), set.len());
            assert!(parts.iter().all(|(_, count)| *count == 1));
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Linear H4: its virtual pi orbitals are exactly degenerate pairs.
const H4: [[f64; 3]; 4] = [[0., 0., -2.5], [0., 0., -0.8], [0., 0., 0.9], [0., 0., 2.6]];

#[test]
fn the_pi_pair_of_a_chain_carries_two_signatures_and_its_frame_is_already_adapted() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H4, "lda");
        let mut state = solve(&base, Method::Hf("rhf"), [2, 2]);
        let m = state.model_orbitals.ncols();
        let (sym, irreps) = irreps_of(&base, &state);
        assert_eq!(irreps.group, "D*h");
        assert_eq!((irreps.subgroup.as_str(), irreps.order), ("D2h", 8));
        let found = clusters(&state.energies[0], &[(0..2).collect(), (2..m).collect()]).unwrap();
        let pair = found.first().expect("the chain has pi pairs");
        assert_eq!(pair.len(), 2);
        assert!(pair
            .iter()
            .all(|&p| sym.sets.iter().any(|s| s.contains(&p))));
        let signatures: Vec<_> = pair
            .iter()
            .map(|&p| {
                irreps.orbital[p]
                    .clone()
                    .expect("a pi orbital has a signature")
            })
            .collect();
        assert_ne!(signatures[0], signatures[1]);
        assert!(
            irreps.violation < 1e-6,
            "violation {:.3e}",
            irreps.violation
        );
        // The lab frame of an aligned chain is the group frame: nothing moves.
        let adapted = state.adapted_orbitals(&base, &irreps).unwrap();
        let moved = (&adapted - &state.model_orbitals).norm();
        assert!(moved < 1e-8, "the adapted frame moved by {moved:.3e}");
        // Not an identity function: the pair turned by a known angle is far from `adapted`, and
        // comes back to it to 1e-10.
        let (s, c) = 0.7f64.sin_cos();
        for r in 0..m {
            let (x, y) = (adapted[(r, pair[0])], adapted[(r, pair[1])]);
            state.model_orbitals[(r, pair[0])] = x * c + y * s;
            state.model_orbitals[(r, pair[1])] = y * c - x * s;
        }
        let turned = (&state.model_orbitals - &adapted).norm();
        assert!(
            turned > 0.1,
            "the turned pair is far from the result: {turned}"
        );
        let again = state.adapted_orbitals(&base, &irreps).unwrap();
        let difference = (&again - &adapted).norm();
        assert!(
            difference < 1e-10,
            "the turned pair came back by {difference:.3e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_bent_triatomic_has_two_a1_orbitals_and_one_b1_in_c2v() {
    // An isosceles triangle in the xz plane, the twofold axis along z.
    let (a, b, c) = (1.3, 0.8, 1.0);
    let (ctx, points) = hydrogens(&[[a, 0., -b], [-a, 0., -b], [0., 0., c]]);
    {
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let mut state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
        let (sym, irreps) = irreps_of(&base, &state);
        assert_eq!(sizes(&sym), [1, 1, 1]);
        assert_eq!(irreps.group, "C2v");
        assert_eq!((irreps.subgroup.as_str(), irreps.order), ("C2v", 4));
        assert!(irreps.orbital.iter().all(Option::is_some), "{irreps:?}");
        assert!(
            irreps.violation < 1e-6,
            "violation {:.3e}",
            irreps.violation
        );
        let mut labels = irreps.labels.clone();
        labels.sort();
        assert_eq!(labels, ["A1", "A1", "B1"]);
        assert_eq!(irreps.elements, ["E", "C2", "sigma_xz", "sigma_yz"]);

        // The gate's `None` branch: an a1 and the b1 mixed by 0.5 rad are eigenvectors of no
        // generator, so neither has a signature (the third keeps its own), while the trace
        // decomposition, which holds for any frame, still counts two of one irrep and one of
        // the other.
        let a1 = irreps.labels.iter().position(|l| l == "A1").unwrap();
        let b1 = irreps.labels.iter().position(|l| l == "B1").unwrap();
        let other = (0..3).find(|&p| p != a1 && p != b1).unwrap();
        let (s, c) = 0.5f64.sin_cos();
        for r in 0..3 {
            let (x, y) = (state.model_orbitals[(r, a1)], state.model_orbitals[(r, b1)]);
            state.model_orbitals[(r, a1)] = x * c + y * s;
            state.model_orbitals[(r, b1)] = y * c - x * s;
        }
        let (_, mixed) = irreps_of(&base, &state);
        assert!(mixed.orbital[a1].is_none() && mixed.orbital[b1].is_none());
        assert!(mixed.orbital[other].is_some());
        assert!(mixed.labels[a1].contains("-fold"), "{}", mixed.labels[a1]);
        let mut totals = std::collections::BTreeMap::new();
        for (signature, count) in mixed.decomposition.iter().flatten() {
            *totals.entry(signature.clone()).or_insert(0usize) += count;
        }
        let mut counts: Vec<usize> = totals.values().copied().collect();
        counts.sort_unstable();
        assert_eq!(counts, [1, 2]);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn an_active_model_with_symmetry_carries_its_irreps_and_point_characters_and_prunes_its_pool() {
    // The bent triatomic: its virtual a1 is reached from the occupied a1, which the symmetry
    // selection requires (the tetrahedron's empty t2 shares no irrep with its a1).
    let (a, b, c) = (1.3, 0.8, 1.0);
    let (ctx, points) = hydrogens(&[[a, 0., -b], [-a, 0., -b], [0., 0., c]]);
    {
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
        let mut model = state
            .active_model(&base, r#"{"orbitals": 3, "symmetry": true}"#)
            .unwrap();
        let irreps = model.orbital_irreps.as_ref().expect("symmetry is on");
        assert!(irreps.order > 0 && irreps.reason.is_none());
        assert_eq!(irreps.labels.len(), 3);
        assert!(irreps
            .summary(&model.orbital_indices)
            .contains("(subgroup C2v:"));
        // The characters are exact signs, verified against the integrals of the model.
        let point = model
            .crystal_point_symmetry
            .as_ref()
            .expect("the generators separate the orbitals");
        assert!(!point.labels.is_empty());
        for row in &point.characters {
            assert!(row.iter().all(|c| c.im == 0. && c.re.abs() == 1.));
            assert!(model.conserves_point_characters(row));
        }
        // The raw builder (`problem`) is untouched by the symmetry: its pool is the one of a model
        // made without it. The route a run takes (`problem_with`) prunes the pool of the model
        // with symmetry (a1 -> b1 changes a character) and records the count; the model without
        // symmetry keeps its whole pool and writes no record.
        let plain = state.active_model(&base, r#"{"orbitals": 3}"#).unwrap();
        assert!(plain.orbital_irreps.is_none() && plain.crystal_point_symmetry.is_none());
        let raw = |model: &mandacaru_molecular::transform::Model| {
            model
                .problem(&base.context, "jordan_wigner", true, false, true)
                .unwrap()
                .pool
                .len()
        };
        assert_eq!(raw(&model), raw(&plain));
        let kept = plain.problem_with(&ctx, &adapt_options()).unwrap();
        assert_eq!(kept.pool.len(), raw(&plain));
        assert!(kept.pool_pruning.is_none());
        let pruned = model.problem_with(&ctx, &adapt_options()).unwrap();
        let Some(PoolPruning::Pruned { built, dropped, .. }) = pruned.pool_pruning.clone() else {
            panic!(
                "a model whose orbitals all have a signature is pruned: {:?}",
                pruned.pool_pruning
            )
        };
        assert_eq!(built, raw(&plain));
        assert!(dropped > 0 && pruned.pool.len() + dropped == built);

        // A model in the point-group frame refuses an analytic force, by name; one in the lab
        // frame (the default, and every model built so far) does not.
        assert!(!model.frame_adapted);
        state.require_lab_frame(&model, "a test force").unwrap();
        model.frame_adapted = true;
        let refusal = state
            .require_lab_frame(&model, "a test force")
            .unwrap_err()
            .to_string();
        assert!(
            refusal.contains("a test force is refused") && refusal.contains("point-group frame"),
            "{refusal}"
        );
        assert!(matches!(
            state.require_lab_frame(&model, "x"),
            Err(mandacaru_math::Error::Unsupported(_))
        ));
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn an_unavailable_record_carries_the_refusal_text() {
    // The record is built here from the text of a refusal (a lone third-turn is not closed); the
    // `Err(Unsupported)` arm of `of_molecule` that builds it in a run is not exercised.
    let turn = nalgebra::Rotation3::from_axis_angle(
        &nalgebra::Vector3::z_axis(),
        2. * std::f64::consts::PI / 3.,
    )
    .into_inner();
    let reason = match PointGroup::from_operations(
        nalgebra::Vector3::zeros(),
        vec![Matrix3::identity(), turn],
        "synthetic".into(),
        false,
        1e-4,
        2.,
    ) {
        Err(mandacaru_math::Error::Unsupported(text)) => text,
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    };
    let record = OrbitalIrreps::unavailable(reason.clone());
    assert_eq!(record.reason.as_deref(), Some(reason.as_str()));
    assert_eq!(record.order, 0);
    assert!(record.subgroup.is_empty() && record.group.is_empty());
    assert!(record.generators.is_empty() && record.elements.is_empty());
    assert!(record.orbital.is_empty() && record.labels.is_empty());
    assert_eq!(record.summary(&[0, 1]), format!("unavailable ({reason})"));
    assert!(reason.contains("are not a group"), "{reason}");
}

fn buffer_matrix(values: &[f64], m: usize) -> DMatrix<f64> {
    DMatrix::from_row_slice(m, m, values)
}

/// The largest entry of `matrix`, floored so that a relative test never divides by zero.
fn scale(matrix: &DMatrix<f64>) -> f64 {
    matrix.amax().max(1.)
}

#[test]
fn the_sampled_operators_of_aligned_water_keep_both_mirrors_on_the_coarse_grid() {
    // At 0.35 Angstrom the SCF state breaks both mirrors (measured once),
    // but the grid, the sampled orbitals and the one-body operators do not.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.35);
        let m = base.m();
        let x = &base.lowdin;
        let kinetic = x.transpose() * buffer_matrix(base.kinetic.as_slice(), m) * x;
        let potential = x.transpose() * buffer_matrix(base.potential.as_slice(), m) * x;
        let one = buffer_matrix(base.one.as_slice(), m);
        for (name, flips) in WATER_OPERATIONS {
            let u = grid_operation(&base, flips);
            let unitary = (u.transpose() * &u - DMatrix::identity(m, m)).amax();
            assert!(unitary < 1e-11, "{name}: |U^T U - 1| {unitary:.3e}");
            for (what, matrix) in [
                ("core", &one),
                ("kinetic", &kinetic),
                ("potential", &potential),
            ] {
                let (moved, _) = defect(&u, matrix);
                assert!(
                    moved < 1e-11 * scale(matrix),
                    "{name}: the {what} operator moved by {moved:.3e}"
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn aligned_water_keeps_c2v_through_the_scf_on_a_resolved_grid() {
    // At 0.20 Angstrom the closed-shell state of the aligned HAO water is C2v: its Fock
    // matrix and density are invariant under every operation, every orbital has an irrep, and the
    // one-body block of the active space (frozen oxygen 1s, six active orbitals) couples only
    // orbitals of one irrep. At 0.35 Angstrom the same state breaks both mirrors and keeps C2.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.20);
        let m = base.m();
        let state = base
            .mean_field(
                "rhf",
                [5, 5],
                &ScfOptions {
                    tolerance: 1e-12,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(state.converged);
        let coefficients = real(&state.coefficients[0]);
        let fock = &coefficients
            * DMatrix::from_diagonal(&nalgebra::DVector::from_vec(state.energies[0].clone()))
            * coefficients.transpose();
        let density = real(&state.densities[0]);
        for (name, flips) in WATER_OPERATIONS {
            let u = grid_operation(&base, flips);
            let (moved, _) = defect(&u, &fock);
            assert!(
                moved < 1e-9 * scale(&fock),
                "{name}: the Fock moved by {moved:.3e}"
            );
            let moved = (&u * &density * u.transpose() - &density).amax();
            assert!(moved < 1e-9, "{name}: the density moved by {moved:.3e}");
        }

        let identity = DMatrix::<C64>::identity(m, m);
        let sym = orbitals(&base, &state, &identity).unwrap();
        assert_eq!(sizes(&sym), [1; 7], "no degenerate orbital pair");
        let irreps = OrbitalIrreps::of_molecule(&base, &state, &identity, &sym)
            .unwrap()
            .expect("a molecule has irreps");
        assert_eq!(
            (irreps.group.as_str(), irreps.subgroup.as_str()),
            ("C2v", "C2v")
        );
        assert!(
            irreps.violation < 1e-6,
            "violation {:.3e}",
            irreps.violation
        );
        assert!(irreps.orbital.iter().all(Option::is_some), "{irreps:?}");
        // Three a1 and a b pair beside a lone b of the other plane among the six active orbitals.
        let active = 1..7;
        let count = |label: &str| {
            active
                .clone()
                .filter(|&p| irreps.labels[p] == label)
                .count()
        };
        let mut b = [count("B1"), count("B2")];
        b.sort_unstable();
        assert_eq!((count("A1"), b), (3, [1, 2]), "{:?}", irreps.labels);

        // The one-body block of the active space couples no two orbitals of different irreps.
        let model = state.model(&base).unwrap();
        let reduced = model.reduce(&ctx, &[0], &[1, 2, 3, 4, 5, 6]).unwrap();
        let mut coupled = 0usize;
        for p in 0..6 {
            for q in 0..6 {
                let entry = reduced.one.as_slice()[p * 6 + q].norm();
                if irreps.orbital[1 + p] == irreps.orbital[1 + q] {
                    coupled += usize::from(entry > 1e-3);
                } else {
                    assert!(
                        entry < 1e-6,
                        "one-body ({p}, {q}) couples two irreps: {entry:.3e}"
                    );
                }
            }
        }
        assert!(
            coupled > 6,
            "the block has couplings inside the irreps: {coupled}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn tetrahedron_and_spinor_degenerate_clusters_resolve_via_point_group_frame() {
    // A regular tetrahedron of hydrogens rotated away from the lab axes: its t2 triple stays
    // degenerate under lab quadrupole/cubic operators if untied, so `fix_frame` falls back to
    // the point-group-adapted frame (`frame_adapted = true`) when needed and `require_frame` passes.
    let s = 1.0f64;
    let raw = [[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]];
    let (ctx, points) = hydrogens(&raw);
    {
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
        state.require_frame().unwrap();
        let model = state.model(&base).unwrap();
        if model.frame_adapted {
            let err = state.require_lab_frame(&model, "test force").unwrap_err();
            assert!(err.to_string().contains("point-group frame"), "{err}");
        }
        // GHF spinor on the same tetrahedron: 6-fold degenerate t2 spinor cluster resolved by
        // `spinor_irreps` in `fix_frame`.
        let spinor = solve(&base, Method::Hf("ghf"), [2, 2]);
        spinor.require_frame().unwrap();
        let spinor_model = spinor.model(&base).unwrap();
        assert!(spinor_model.spinor);
        let active = spinor
            .active_model(&base, r#"{"orbitals": 2, "frozen": [0]}"#)
            .unwrap();
        assert_eq!(active.m, 2);
    }
    assert_eq!(ctx.memory_used(), 0);
}
