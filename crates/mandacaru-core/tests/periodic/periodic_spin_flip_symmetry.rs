//! The operations of a collinear magnet that exchange the two spin channels, on four hydrogen
//! atoms of a plaquette: up at `(+-u, 0, 0)`, down at `(0, +-u, 0)` in a cubic cell. A quarter
//! turn about `z` maps each atom onto one of the opposite moment, so it is a symmetry once the up
//! and down channels are exchanged, and it is a proper rotation outside `+-` the group of the
//! operations that keep every moment (D2h): the cell sees the rule `psi_up(k) -> psi_down(R k)`
//! of the mesh reduction, which a pair whose flip is a translation or an inversion cannot.
//!
//! * Detection and setup: the operations double (8 to 16) and the mesh shrinks beyond what the
//!   unflipped group does; a ferromagnet keeps its group and its mesh.
//! * The flips are kept only where they pay: an antiferromagnet whose flip is a translation (the
//!   H pair) and a list of explicit points keep the operations that preserve each moment, and the
//!   setup says why.
//! * The reduced mesh with the flips is the whole mesh listed point by point: free energy, forces,
//!   stress, the staggering `integral |rho_up - rho_down|` and the cell moment (zero).
//! * The bite: the same mesh with the channels not exchanged when the density is averaged misses
//!   by far more than the gates.
//! * A snapshot keeps the flags, also when its `setup` block is set aside, refuses flags that do
//!   not fit its operations, its moments or its functional, and a crystal built by hand with
//!   flags of the wrong length is an error, not a panic.
//! * Per-spin readouts of a crystal that exchanges the channels are refused by name.
//!
//! `symmetry="time_reversal"` is in `periodic_time_reversal_mesh.rs`. Needs
//! `MANDACARU_PAW_PATH`.
use crate::periodic_reduced_mesh_support;

use mandacaru_periodic::{
    node_map::NodeMap,
    setup::parse::{SPIN_FLIP_NO_MESH, SPIN_FLIP_NO_REDUCTION},
    Crystal,
};
use nalgebra::{Matrix3, Vector3};
use periodic_reduced_mesh_support::{
    build, build_with_setup, context, derivatives, miss, plaquette, solve, staggering, tight, Cell,
    Points, ANTIFERROMAGNET, DERIVATIVE_GATE, ENERGY_GATE, FERROMAGNET, MOMENT_GATE,
};
use std::time::Instant;

/// A control must miss by this many gates.
const BITE: f64 = 100.;

/// `cell` in a model that cannot average with the exchange of the spin channels (PBE with the
/// rVV10 nonlocal term), so the setup keeps the operations that preserve each moment and says why:
/// the same magnet, counted by the moments alone, through the route a user's request takes.
fn moments_alone(cell: &Cell) -> Cell {
    Cell {
        library: "pbe-sr",
        functional: "pbe+rvv10",
        ..cell.clone()
    }
}

/// What a setup kept: its crystal, the number of operations and how many exchange the channels.
struct Kept {
    crystal: Crystal,
    operations: usize,
    flipped: usize,
}

/// The setup of `cell` on `points` (its mesh reduced with the space group, or listed), what it
/// kept and why it declined the flips, if it did.
fn kept_on(cell: &Cell, points: Points) -> (Kept, Option<&'static str>) {
    let ctx = context();
    let (setup, crystal) = build_with_setup(&ctx, &cell.lattice, cell, points);
    let description = crystal.description.as_ref().expect("a description");
    let operations = description
        .operations
        .as_ref()
        .map_or(0, |o| o.rotations.len());
    let flipped = crystal
        .spin_flip
        .as_ref()
        .map_or(0, |f| f.iter().filter(|&&flag| flag).count());
    let declined = setup
        .kmesh_report(&ctx)
        .unwrap()
        .expect("a setup built from a request reports its mesh")
        .spin_flip_declined;
    assert_eq!(declined, setup.spin_flip_declined);
    assert_eq!(flipped, crystal.flipped_operations());
    (
        Kept {
            crystal,
            operations,
            flipped,
        },
        declined,
    )
}

fn kept(cell: &Cell) -> (Kept, Option<&'static str>) {
    kept_on(cell, Points::Reduced { symmetry: true })
}

/// The rotations (as integer matrices) of the operations that do and do not exchange the channels.
fn rotations(c: &Crystal) -> (Vec<[i32; 9]>, Vec<[i32; 9]>) {
    let description = c.description.as_ref().unwrap();
    let operations = description.operations.as_ref().unwrap();
    let flips = c.spin_flip.as_ref().unwrap();
    let (mut kept, mut flipped) = (vec![], vec![]);
    for (rotation, &flip) in operations.rotations.iter().zip(flips) {
        if flip { &mut flipped } else { &mut kept }.push(*rotation);
    }
    (kept, flipped)
}

#[test]
fn the_flip_coset_doubles_the_operations_and_shrinks_the_mesh_of_an_antiferromagnet() {
    let cell = plaquette(ANTIFERROMAGNET);
    let (plain, plain_report) = kept(&moments_alone(&cell));
    let (flipping, flipping_report) = kept(&cell);
    println!(
        "antiferromagnet: {} operations and {} points without the flips; {} operations ({} \
         exchanging the channels) and {} points with them",
        plain.operations,
        plain.crystal.points.len(),
        flipping.operations,
        flipping.flipped,
        flipping.crystal.points.len()
    );
    assert_eq!(plain.flipped, 0);
    assert!(plain.crystal.spin_flip.is_none());
    assert!(
        plain_report.is_some_and(|why| why.contains("rVV10")),
        "{plain_report:?}"
    );
    assert_eq!(flipping.operations, 2 * plain.operations);
    assert_eq!(flipping.flipped, plain.operations);
    assert_eq!(flipping_report, None);
    // The per-spin readouts follow the stars of the exchanging crystal only.
    plain.crystal.require_spin_summed("a test").unwrap();
    let refusal = flipping
        .crystal
        .require_spin_summed("get_eigenvalues")
        .expect_err("per-spin data of a flipped star is refused")
        .to_string();
    assert!(
        refusal.contains("get_eigenvalues") && refusal.contains("spin-summed"),
        "{refusal}"
    );
    // The mesh is reduced further, so the cell sees the mapping `psi_up(k) -> psi_down(R k)`.
    assert!(flipping.crystal.points.len() < plain.crystal.points.len());
    // A flipped rotation outside `+-` the unflipped group: neither it nor its inversion image is
    // a rotation of an operation that keeps every moment, so the extra k-points are the ones the
    // exchange of the channels reduces and no time reversal or inversion could.
    let (unflipped, flipped) = rotations(&flipping.crystal);
    let negated = |r: &[i32; 9]| r.map(|v| -v);
    assert!(
        flipped
            .iter()
            .any(|r| !unflipped.contains(r) && !unflipped.contains(&negated(r))),
        "no flipped rotation lies outside the unflipped group and its inversion image"
    );
}

#[test]
fn a_ferromagnet_keeps_its_operations_and_its_mesh() {
    let cell = plaquette(FERROMAGNET);
    let (plain, _) = kept(&moments_alone(&cell));
    let (flipping, report) = kept(&cell);
    println!(
        "ferromagnet: {} operations, {} points; with the flips {} operations, {} points",
        plain.operations,
        plain.crystal.points.len(),
        flipping.operations,
        flipping.crystal.points.len()
    );
    assert_eq!(flipping.operations, plain.operations);
    assert_eq!(flipping.flipped, 0);
    assert!(flipping.crystal.spin_flip.is_none());
    assert_eq!(flipping.crystal.points.len(), plain.crystal.points.len());
    // No opposite moments: nothing can exchange the channels, so there is nothing to decline.
    assert_eq!(report, None);
    for (a, b) in plain.crystal.points.iter().zip(&flipping.crystal.points) {
        assert_eq!(a.fractional, b.fractional);
        assert_eq!(a.weight.to_bits(), b.weight.to_bits());
    }
}

/// The plaquette in PBE (the default for the semilocal functionals that carry the exchange).
fn pbe(mut cell: Cell) -> Cell {
    cell.library = "pbe-sr";
    cell.functional = "pbe";
    cell
}

#[test]
fn the_reduced_mesh_with_the_flips_is_the_whole_mesh() {
    gate_against_the_whole_mesh(plaquette(ANTIFERROMAGNET), true);
}

#[test]
fn the_reduced_mesh_with_the_flips_is_the_whole_mesh_in_pbe() {
    gate_against_the_whole_mesh(pbe(plaquette(ANTIFERROMAGNET)), false);
}

/// The reduced mesh with the flips against the whole mesh listed point by point; with
/// `with_bite`, also the reduction whose density is averaged channel by channel.
fn gate_against_the_whole_mesh(cell: Cell, with_bite: bool) {
    let started = Instant::now();
    let ctx = context();
    let build = |points| build(&ctx, &cell.lattice, &cell, points);
    let whole = build(Points::Whole);
    let reduced = build(Points::Reduced { symmetry: true });
    println!(
        "{} points whole, {} reduced; built {:.1} s",
        whole.points.len(),
        reduced.points.len(),
        started.elapsed().as_secs_f64()
    );
    assert!(reduced.points.len() < whole.points.len());
    let (rw, rr) = (solve(&whole, &tight()), solve(&reduced, &tight()));
    println!(
        "iterations whole {}, reduced {}; SCF done {:.1} s",
        rw.history.len(),
        rr.history.len(),
        started.elapsed().as_secs_f64()
    );
    let energy = (rw.free_energy - rr.free_energy).abs();
    let (aw, ar) = (staggering(&whole, &rw), staggering(&reduced, &rr));
    println!(
        "|dE| {energy:.3e} Ha; staggering whole {aw:.6} reduced {ar:.6}; cell moment whole \
         {:.2e} reduced {:.2e}",
        rw.magnetization, rr.magnetization
    );
    let ((fw, sw), (fr, sr)) = (derivatives(&whole, &rw), derivatives(&reduced, &rr));
    let force_miss = miss(&fw, &fr);
    let stress_miss = miss(&sw, &sr);
    let peak = |a: &[[f64; 3]]| a.iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
    println!(
        "forces miss {force_miss:.3e} (peak {:.3e}); stress miss {stress_miss:.3e} (peak {:.3e}); \
         {:.1} s",
        peak(&fw),
        peak(&sw),
        started.elapsed().as_secs_f64()
    );
    assert!(energy < ENERGY_GATE, "free energy {energy:e}");
    assert!(force_miss < DERIVATIVE_GATE, "force {force_miss:e}");
    assert!(stress_miss < DERIVATIVE_GATE, "stress {stress_miss:e}");
    assert!(
        peak(&fw) > 1e-3 && peak(&sw) > 1e-3,
        "the derivatives are no signal"
    );
    assert!(aw > 0.3, "the state must be antiferromagnetic ({aw:e})");
    assert!((aw - ar).abs() < MOMENT_GATE, "staggering {:e}", aw - ar);
    assert!(rw.magnetization.abs() < MOMENT_GATE);
    assert!(rr.magnetization.abs() < MOMENT_GATE);
    if !with_bite {
        return;
    }

    // The bite: the same operations, the same mesh, but the density averaged channel by channel.
    let mut bitten = build(Points::Reduced { symmetry: true });
    bitten.spin_flip = None;
    let rb = bitten
        .solve(&tight())
        .expect("the SCF without the exchange");
    let bite = (rw.free_energy - rb.free_energy).abs();
    println!(
        "without the exchange of the channels: |dE| {bite:.3e} Ha (converged {}), staggering {:.6}",
        rb.converged,
        staggering(&bitten, &rb)
    );
    assert!(
        bite > BITE * ENERGY_GATE,
        "the reduction without the exchange must miss the whole mesh: {bite:e}"
    );
}

/// A snapshot keeps the exchange of the channels. A crystal that lost the flags would average
/// the density channel by channel and converge to a nonmagnetic state (the bite above), so the
/// flags are written, read back equal, the crystal read back solves to the one that was saved,
/// flags that do not fit the operations are refused by name, and a snapshot whose `setup` block is
/// unusable (set aside for the derivative engines) still holds them.
#[test]
fn a_snapshot_keeps_the_spin_flips_and_refuses_flags_that_do_not_fit() {
    let ctx = context();
    let cell = plaquette(ANTIFERROMAGNET);
    let crystal = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let flags = crystal.spin_flip.clone();
    assert!(flags.is_some());
    let path =
        std::env::temp_dir().join(format!("mandacaru-spin-flip-{}.json", std::process::id()));
    let path_text = path.to_str().unwrap();
    crystal.save(path_text).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let mut loaded = Crystal::load(&ctx, path_text).unwrap();
    assert_eq!(loaded.spin_flip, flags);
    // The loaded crystal owns the fact the run log reports: its exchanging operations, counted
    // alike, with no setup behind it.
    assert_eq!(loaded.flipped_operations(), crystal.flipped_operations());
    assert!(loaded.flipped_operations() > 0);
    let (saved, read) = (solve(&crystal, &tight()), solve(&loaded, &tight()));
    println!(
        "saved {:.15e}, read back {:.15e}; staggering {:.6} {:.6}",
        saved.free_energy,
        read.free_energy,
        staggering(&crystal, &saved),
        staggering(&loaded, &read)
    );
    assert!((saved.free_energy - read.free_energy).abs() < 1e-11);
    assert!(staggering(&loaded, &read) > 0.3);

    let operations = crystal.permutations.len();
    let edited = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
        edit(&mut value);
        std::fs::write(&path, value.to_string()).unwrap();
        Crystal::load(&ctx, path_text)
    };
    // Flags that do not fit are an error, not a crystal that solves to another state.
    let wrong_length = edited(&|v| v["spin_flip"] = serde_json::json!([true]));
    let not_booleans = edited(&|v| v["spin_flip"] = serde_json::json!(vec![1; operations]));
    // Flags the stored data contradict: the identity cannot exchange the channels, an operation
    // that keeps the moments cannot be marked as exchanging them (and the other way round), and a
    // functional the setup does not average with the exchange cannot carry the flags.
    let list = flags.clone().unwrap();
    let identity = NodeMap::identity(crystal.grid.index.shape()).unwrap();
    let at_identity = crystal.permutations.iter().position(|m| *m == identity);
    let (identity_index, kept_index) = (
        at_identity.expect("the identity is among the operations"),
        list.iter()
            .zip(&crystal.permutations)
            .position(|(&flip, map)| !flip && *map != identity)
            .expect("an operation that keeps the moments"),
    );
    let flipped_index = list.iter().position(|&flip| flip).unwrap();
    let with = |index: usize, flag: bool| {
        let mut changed = list.clone();
        changed[index] = flag;
        serde_json::json!(changed)
    };
    let on_identity = edited(&|v| v["spin_flip"] = with(identity_index, true));
    let kept_marked = edited(&|v| v["spin_flip"] = with(kept_index, true));
    let flipped_unmarked = edited(&|v| v["spin_flip"] = with(flipped_index, false));
    // A snapshot without the entry says that no operation exchanges the channels, so the same
    // check holds every operation to keep the moments: the flagged operations here do not.
    let no_entry = edited(&|v| {
        v.as_object_mut().unwrap().remove("spin_flip");
    });
    let meta_gga = edited(&|v| v["functional"] = serde_json::json!("r2scan"));
    let nonlocal = edited(&|v| v["functional"] = serde_json::json!("pbe+rvv10"));
    // The `setup` block serves the derivative engines and is set aside when it is unusable; the
    // flags are not in it, so a crystal whose block is refused keeps them and solves alike.
    let blockless = edited(&|v| v["setup"]["operations"]["rotations"] = serde_json::json!([]))
        .expect("an unusable setup block leaves the energy path intact");
    // The control: a crystal whose operations all keep the moments writes no entry and loads.
    let (moment_preserving, _) = kept(&moments_alone(&cell));
    assert!(moment_preserving.operations > 1 && moment_preserving.crystal.spin_flip.is_none());
    moment_preserving.crystal.save(path_text).unwrap();
    let plain = Crystal::load(&ctx, path_text).expect("operations that keep every moment load");
    assert!(plain.spin_flip.is_none());
    std::fs::remove_file(&path).unwrap();
    for refused in [wrong_length, not_booleans] {
        let message = refused.err().expect("flags that do not fit").to_string();
        assert!(message.contains("spin_flip"), "{message}");
    }
    for (refused, mentions) in [
        (on_identity, "identity"),
        (kept_marked, "initial magnetization"),
        (flipped_unmarked, "initial magnetization"),
        (no_entry, "no spin_flip entry"),
        (meta_gga, "meta-GGA"),
        (nonlocal, "rVV10"),
    ] {
        let message = refused.err().expect("flags that contradict").to_string();
        assert!(
            message.contains("spin_flip") && message.contains(mentions),
            "{mentions}: {message}"
        );
    }
    // The flags of the wrong length, built by hand rather than read: the SCF says so.
    loaded.spin_flip = Some(vec![true]);
    let message = loaded.solve(&tight()).err().expect("an error, not a panic");
    assert!(message.to_string().contains("spin-flip flags"), "{message}");
    assert!(blockless.description.is_none() && blockless.description_unavailable.is_some());
    assert_eq!(blockless.spin_flip, flags);
    let kept = solve(&blockless, &tight());
    println!(
        "without its setup block: {:.15e}, staggering {:.6}",
        kept.free_energy,
        staggering(&blockless, &kept)
    );
    // A crystal without its setup block has no spheres to evaluate: it runs the datasets'
    // linearized one-center terms and says so; the saved state's exact remainders are what the
    // two energies differ by (1.7e-4 Ha measured on this pair).
    assert!(kept.sphere_linearization.is_some());
    assert!((kept.free_energy - saved.free_energy).abs() < 1e-3);
    assert!(staggering(&blockless, &kept) > 0.3);
}

/// Two H atoms of opposite moment on the body diagonal of a cubic cell of 6.5 Bohr (the pair of
/// `periodic_scalar_reduced_mesh.rs`): the translation that swaps them is the only flip.
fn hydrogen_pair() -> Cell {
    Cell {
        fractional: vec![[0.; 3], [0.5, 0.5, 0.5]],
        symbols: vec!["H"; 2],
        lattice: Matrix3::from_diagonal(&Vector3::new(6.5, 6.5, 6.5)),
        moments: Some(vec![0.8, -0.8]),
        ..plaquette(ANTIFERROMAGNET)
    }
}

/// The flips are kept only where they reduce the mesh. The flip of the H pair is a translation:
/// its rotation is the identity, so it lists no point fewer (4 of 27) and costs an exchange in
/// every average and a constraint on the state, so the setup keeps the 48 operations that preserve
/// each moment and says why. A list of explicit points has no mesh to reduce at all.
#[test]
fn flips_that_save_no_k_point_are_not_kept_and_the_setup_says_why() {
    let pair = hydrogen_pair();
    let (flipping, declined) = kept(&pair);
    let (plain, _) = kept(&moments_alone(&pair));
    println!(
        "H pair: {} operations, {} points; the moments alone: {} and {}",
        flipping.operations,
        flipping.crystal.points.len(),
        plain.operations,
        plain.crystal.points.len()
    );
    assert_eq!((flipping.operations, flipping.flipped), (48, 0));
    assert!(flipping.crystal.spin_flip.is_none());
    assert_eq!(flipping.crystal.points.len(), 4);
    assert_eq!(declined, Some(SPIN_FLIP_NO_REDUCTION));
    // The group is the one the moments keep, point for point.
    assert_eq!(flipping.operations, plain.operations);
    for (a, b) in plain.crystal.points.iter().zip(&flipping.crystal.points) {
        assert_eq!(a.fractional, b.fractional);
        assert_eq!(a.weight.to_bits(), b.weight.to_bits());
    }
    // The plaquette's flip does reduce its mesh: it is kept (the first test), with no reason.
    let (_, kept_reason) = kept(&plaquette(ANTIFERROMAGNET));
    assert_eq!(kept_reason, None);
    // A whole mesh listed point by point, with the space group on: nothing to reduce.
    let (listed, why) = kept_on(&plaquette(ANTIFERROMAGNET), Points::Listed);
    assert_eq!((listed.operations, listed.flipped), (8, 0));
    assert_eq!(listed.crystal.points.len(), 27);
    assert_eq!(why, Some(SPIN_FLIP_NO_MESH));
}
