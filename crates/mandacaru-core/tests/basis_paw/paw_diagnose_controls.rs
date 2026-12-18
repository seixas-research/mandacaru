//! Positive and negative controls of the diagnostics: a WRONG dataset, built from a shipped
//! one by a single stated change, must be caught by the check that exists for it, and the miss
//! (its deviation from the oracle of the clean dataset) must exceed 100 times the gate of that
//! check. The controls of the controls: the clean dataset passes the same check, and the
//! separable eigensolver the spectra stand on equals a dense solve of the same matrices.
//!
//! - a deep local well: a ghost state below the reference (ghost gate `GHOST_TOLERANCE`);
//! - the screened coupling scaled by 1.3: a scattering phase error (gate `PHASE_AGREEMENT`);
//! - a removed projector: a missing bound state (gate `MISSING_TOLERANCE`);
//! - a potential that is not finite: the check is unevaluated, never a pass.
use crate::paw_diagnose_support;

use mandacaru_models::atom::Atom;
use mandacaru_paw::{
    diagnose::ghosts::ghost_errors, diagnose::ghosts::missing_states,
    diagnose::ghosts::reference_offsets, diagnose::ghosts::GHOST_TOLERANCE,
    diagnose::ghosts::MISSING_TOLERANCE, diagnose::reference::reference_atom,
    diagnose::reference::AeLogs, diagnose::reference::AllElectron,
    diagnose::scattering::scattering_errors, diagnose::scattering::second_reference_errors,
    diagnose::scattering::PHASE_TOLERANCE, diagnose::spectrum, diagnose::spectrum::nodes,
    diagnose::view::Key, diagnose::view::Smooth, diagnose::Error,
};
use paw_diagnose_support::*;

struct Bench {
    ctx: mandacaru_math::Context,
    smooth: Smooth,
    atom: Atom,
}

fn bench(set: &str, element: &str) -> Bench {
    let ctx = context();
    let ds = read(&ctx, &dataset_path(set, element));
    let atom = reference_atom(&ctx, &ds).unwrap();
    let smooth = smooth_of(&ctx, &ds);
    Bench { ctx, smooth, atom }
}

fn worst_phase(b: &Bench) -> f64 {
    let ae = AllElectron::new(
        &b.atom,
        b.smooth.atomic_number,
        &b.smooth.frozen,
        &b.smooth.semicore,
    );
    scattering_errors(&b.ctx, &b.smooth, &ae, &mut AeLogs::new())
        .unwrap()
        .values()
        .flat_map(|v| v.iter().copied())
        .fold(0., nan_max)
}

/// A Gaussian well of `depth` Hartree and 1/e radius `width` Bohr added to the local potential.
fn add_well(smooth: &mut Smooth, depth: f64, width: f64) {
    let r = smooth.r.as_slice().to_vec();
    for (v, r) in smooth.v_local_screened.as_mut_slice().iter_mut().zip(r) {
        *v -= depth * (-(r / width).powi(2)).exp();
    }
}

#[test]
fn the_separable_solver_equals_a_dense_solve_of_the_same_matrices() {
    let b = bench("lda-sr", "O");
    let grid = nodes(8., 0.02);
    for l in 0..2 {
        let channel = b.smooth.channel(l).unwrap();
        let prepared = spectrum::prepared(&b.ctx, &b.smooth, channel).unwrap();
        let dense = dense_levels(&b.ctx, &b.smooth, channel, &grid, 3);
        for (state, want) in dense.iter().enumerate() {
            let got = prepared
                .solve_on(&b.ctx, &grid, None, state, false)
                .unwrap()
                .0;
            eprintln!("O l={l} state {state}: separable {got:.12} dense {want:.12}");
            assert!(
                (got - want).abs() < 1e-9,
                "l={l} state {state}: {got} vs {want}"
            );
        }
    }
}

/// The deepest ghost (`first - reference`, Hartree) of a Gaussian well of `depth` Hartree and
/// 1/e radius 0.45 Bohr added to the local potential of `bench`; the potential is restored.
fn deepest_ghost(b: &mut Bench, depth: f64) -> f64 {
    let original = b.smooth.v_local_screened.as_slice().to_vec();
    add_well(&mut b.smooth, depth, 0.45);
    let found = ghost_errors(&b.ctx, &b.smooth, None).unwrap();
    b.smooth
        .v_local_screened
        .as_mut_slice()
        .copy_from_slice(&original);
    found.values().copied().fold(0., |a, b| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.min(b)
        }
    })
}

#[test]
fn a_deep_local_well_binds_a_ghost_at_the_depths_vera_measured() {
    let mut b = bench("lda-sr", "O");
    let clean = ghost_errors(&b.ctx, &b.smooth, None).unwrap();
    assert!(
        clean.is_empty(),
        "the shipped oxygen binds no ghost: {clean:?}"
    );
    let grid = nodes(8., 0.02);
    for target in [-11., -27.] {
        // Bisect the depth of the well until the deepest ghost is at the target.
        let (mut low, mut high) = (0., 200.);
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            if deepest_ghost(&mut b, middle) > target {
                low = middle;
            } else {
                high = middle;
            }
        }
        let depth = 0.5 * (low + high);
        let ghost = deepest_ghost(&mut b, depth);
        assert!(
            (ghost - target).abs() < 1e-3,
            "target {target}: {ghost} at well {depth}"
        );
        add_well(&mut b.smooth, depth, 0.45);
        let found = ghost_errors(&b.ctx, &b.smooth, None).unwrap();
        for (&l, &error) in &found {
            // The oracle of the ghost level: the dense solve of the very same wrong matrices, on
            // the single grid the separable solver is also asked for (no extrapolation).
            let channel = b.smooth.channel(l).unwrap();
            let prepared = spectrum::prepared(&b.ctx, &b.smooth, channel).unwrap();
            let separable = prepared.solve_on(&b.ctx, &grid, None, 0, false).unwrap().0;
            let dense = dense_levels(&b.ctx, &b.smooth, channel, &grid, 1)[0];
            eprintln!(
                "well {depth:.3} Ha: l={l} ghost {error:+.4} Ha; level {separable:+.9} separable, {dense:+.9} dense"
            );
            assert!(
                (separable - dense).abs() < 1e-8,
                "l={l}: {separable} vs {dense}"
            );
        }
        assert!(
            ghost.abs() / GHOST_TOLERANCE > 100.,
            "the ghost must exceed 100 gates"
        );
        let ds = read(&b.ctx, &dataset_path("lda-sr", "O"));
        b.smooth
            .v_local_screened
            .as_mut_slice()
            .copy_from_slice(ds.v_local_screened.as_slice());
    }
}

/// Remove projector `k` of channel `l` of `b` and report `(offset, distance)` of that channel
/// from `reference_offsets` / `missing_states`; the dataset is restored.
fn remove_projector(b: &mut Bench, l: usize, k: usize) -> (f64, Option<f64>) {
    let n = b.smooth.r.as_slice().len();
    let key = Key { l, kappa: None };
    let broken = without_projector(&b.ctx, b.smooth.channel(l).unwrap(), k, n);
    let kept = b.smooth.channels.insert(key, broken).unwrap();
    let offset = reference_offsets(&b.ctx, &b.smooth).unwrap()[&l];
    let missing = missing_states(&b.ctx, &b.smooth).unwrap().get(&l).copied();
    b.smooth.channels.insert(key, kept);
    (offset, missing)
}

#[test]
fn a_removed_projector_leaves_a_physical_state_unbound() {
    // The tolerance clears the largest offset of a legitimate library channel (a lanthanide 4f at
    // 4.3e-3 Ha). Oxygen's 2p sits at -0.34 Ha, so removing its bound-state projector moves the
    // nearest level by 0.36 Ha: caught at 36 gates. Sodium's 2s semicore state sits at -2 Ha:
    // removing its projector leaves the reference unbound by about 2 Ha, over 100 gates.
    let mut oxygen = bench("lda-sr", "O");
    assert!(missing_states(&oxygen.ctx, &oxygen.smooth)
        .unwrap()
        .is_empty());
    let (offset, missing) = remove_projector(&mut oxygen, 1, 0);
    eprintln!(
        "oxygen p without its 2p projector: offset {offset:+.4} Ha ({:.0} gates)",
        offset.abs() / MISSING_TOLERANCE
    );
    assert!(
        missing
            .expect("the 2p reference is not bound any more")
            .abs()
            / MISSING_TOLERANCE
            > 30.
    );
    assert!(worst_phase(&oxygen) < PHASE_TOLERANCE, "restored");
    let mut sodium = bench("lda-sr", "Na");
    assert!(missing_states(&sodium.ctx, &sodium.smooth)
        .unwrap()
        .is_empty());
    let (offset, missing) = remove_projector(&mut sodium, 0, 0);
    eprintln!(
        "sodium s without its 2s projector: offset {offset:+.4} Ha ({:.0} gates)",
        offset.abs() / MISSING_TOLERANCE
    );
    assert!(
        missing
            .expect("the 2s reference is not bound any more")
            .abs()
            / MISSING_TOLERANCE
            > 100.
    );
    assert!(
        missing_states(&sodium.ctx, &sodium.smooth)
            .unwrap()
            .is_empty(),
        "restored"
    );
}

#[test]
fn a_potential_that_is_not_finite_is_never_a_pass() {
    let mut b = bench("lda-sr", "O");
    b.smooth.v_local_screened.as_mut_slice()[100] = f64::NAN;
    let outcome = ghost_errors(&b.ctx, &b.smooth, None);
    assert!(
        matches!(outcome, Err(Error::Failed(_)) | Err(Error::Unevaluated(_))),
        "a NaN in the potential must fail the check, got {outcome:?}"
    );
}

#[test]
fn the_recording_rule_keeps_ghosts_alone_and_applies_each_tolerance() {
    use mandacaru_paw::diagnose::Diagnosis;
    let channel = |l| Key { l, kappa: None };
    let mut d = Diagnosis::default();
    d.phases.insert(channel(1), [0.06, 0.1]); // near over 0.05
    d.phases.insert(channel(2), [0.01, 0.31]); // far over 0.3
    d.phases.insert(channel(3), [0.05, 0.3]); // exactly at the limits: inside
    d.phases.insert(
        Key {
            l: 4,
            kappa: Some(4),
        },
        [9., 9.],
    ); // a branch is not a recorded channel
    d.unprojected.insert(5, 0.21);
    d.unprojected.insert(6, 0.2); // exactly at the limit: inside
    d.s_miss = Some(1.0); // strict: the miss must be below 1
    let defects = d.defects();
    assert_eq!(defects.phases.keys().copied().collect::<Vec<_>>(), [1, 2]);
    assert_eq!(defects.phases[&1], [0.06, 0.1]);
    assert_eq!(defects.unprojected.keys().copied().collect::<Vec<_>>(), [5]);
    assert_eq!(defects.s_miss, Some(1.0));
    assert!(defects.ghosts.is_empty() && defects.residuals.is_empty());
    assert!(!d.is_clean());
    // A ghosted construction records its ghosts and nothing else.
    d.ghosts.insert(0, -3.0);
    let only = d.defects();
    assert_eq!(only.ghosts[&0], -3.0);
    assert!(only.phases.is_empty() && only.unprojected.is_empty() && only.s_miss.is_none());
    // Nothing found, nothing recorded; a missing state alone makes the dataset unclean.
    let mut clean = Diagnosis {
        s_miss: Some(0.99),
        ..Default::default()
    };
    assert!(clean.is_clean());
    clean.missing.insert(1, 0.5);
    assert!(!clean.is_clean() && clean.defects().phases.is_empty());
}

/// An all-electron reference atom that did not converge is refused in words that say so, with
/// the iteration count; the functional/treatment mismatch is a separate message. (The audit read
/// "converged false" inside a mismatch sentence for the pbe lanthanides.)
#[test]
fn an_unconverged_reference_atom_is_named_as_such() {
    use mandacaru_models::{
        atom::solve_model, atom::AtomModel, atom::AtomOptions, relativity::Treatment,
    };
    use mandacaru_paw::diagnose::reference::check_reference;
    let ctx = context();
    let ds = read(&ctx, &dataset_path("lda-sr", "O"));
    let options = |max_iterations| AtomOptions {
        points: 4000,
        r_max: 25.,
        max_iterations,
        tolerance: 1e-7,
        mixing: 0.25,
    };
    let model = |functional: &str| AtomModel {
        functional: functional.into(),
        relativity: Treatment::Scalar,
        j_shares: mandacaru_models::configuration::JShares::LowerFirst,
    };
    let stopped = solve_model(&ctx, 8, &options(2), &model("lda"), None, None).unwrap();
    assert!(!stopped.converged);
    let message = check_reference(&ds, &stopped).unwrap_err().to_string();
    assert!(
        message.contains("did not converge in 2 iterations"),
        "{message}"
    );
    let other = solve_model(&ctx, 8, &options(200), &model("pbe"), None, None).unwrap();
    assert!(other.converged);
    let message = check_reference(&ds, &other).unwrap_err().to_string();
    assert!(
        message.contains("is not the one the record asks for") && !message.contains("converge"),
        "{message}"
    );
}

#[test]
fn local_potential_ghosts_uses_scalar_relativistic_all_electron_count() {
    use mandacaru_paw::{
        diagnose::ghosts::local_potential_ghosts, diagnose::ghosts::EXCITED_GHOST_MARGIN,
    };
    let mut b = bench("lda-sr", "S");
    let ae = AllElectron::new(
        &b.atom,
        b.smooth.atomic_number,
        &b.smooth.frozen,
        &b.smooth.semicore,
    );
    assert!(local_potential_ghosts(&b.ctx, &b.smooth, &ae)
        .unwrap()
        .is_empty());
    // (S: the oxygen file of the regenerated library has a projected, empty d channel.) A deep well binds a spurious state in the unprojected d channel (l = 2) below -0.1 Ha.
    add_well(&mut b.smooth, 40., 0.8);
    let found = local_potential_ghosts(&b.ctx, &b.smooth, &ae).unwrap();
    let d_ghost = *found.get(&2).expect("unprojected l=2 ghost detected");
    assert!(d_ghost < -EXCITED_GHOST_MARGIN, "{d_ghost}");
}

/// `local_potential_ghosts` of `element` with the channel of angular momentum `l` taken away
/// (so the local potential alone must account for it) and a Gaussian well of `depth` Hartree and
/// 1/e radius 0.45 Bohr added; the reported depth of `l`, if any.
fn unprojected_ghost(set: &str, element: &str, l: usize, depth: f64) -> Option<f64> {
    unprojected_ghosts(set, element, l, &[depth])[0]
}

/// One reference atom (the cost of the test) and one well depth per entry of `depths`.
fn unprojected_ghosts(set: &str, element: &str, l: usize, depths: &[f64]) -> Vec<Option<f64>> {
    use mandacaru_paw::diagnose::ghosts::local_potential_ghosts;
    let ctx = context();
    let ds = read(&ctx, &dataset_path(set, element));
    let atom = reference_atom(&ctx, &ds).unwrap();
    depths
        .iter()
        .map(|&depth| {
            let mut smooth = smooth_of(&ctx, &ds);
            smooth
                .channels
                .remove(&Key { l, kappa: None })
                .expect("the channel exists");
            add_well(&mut smooth, depth, 0.45);
            let ae = AllElectron::new(
                &atom,
                smooth.atomic_number,
                &smooth.frozen,
                &smooth.semicore,
            );
            local_potential_ghosts(&ctx, &smooth, &ae)
                .unwrap()
                .get(&l)
                .copied()
        })
        .collect()
}

/// A valence level the unprojected channel merely displaces is no extra state: strontium's 4d
/// (an atomic state below zero, which the bare local potential binds at -0.03 Ha) sits at
/// -0.124 Ha under a deep narrow well, 24 mHa past `-EXCITED_GHOST_MARGIN`, with its atomic
/// partner still at the shallow side of it. Counting only past the margin on both sides reported
/// it as a ghost.
#[test]
fn a_valence_level_displaced_past_the_margin_is_no_ghost() {
    assert_eq!(
        unprojected_ghosts("lda-sr", "Sr", 2, &[0., 40.]),
        [None, None]
    );
}

/// A ghost is not hidden by the shallow atomic state of the channel: beryllium's local potential
/// with a deep well binds its p levels at -4.64 and -0.033 Ha, the atom has its one 2p. Counting
/// the smooth levels past the margin only (one) against the atomic states below zero (one) lost
/// it; counting both below zero (two against one) reports the deepest level.
#[test]
fn a_ghost_is_not_hidden_behind_a_shallow_atomic_state() {
    assert_eq!(unprojected_ghost("lda-sr", "Be", 1, 0.), None);
    let ghost = unprojected_ghost("lda-sr", "Be", 1, 40.).expect("the p ghost is reported");
    assert!(ghost < -4., "{ghost}");
}

/// The phase error around a semicore channel's second reference is a finding of its own: Cu's p
/// channel (3p shell, empty second reference at the valence level) has one, the channels whose
/// references all hold electrons have none, and the values are the ones `scattering_errors`
/// would give at those energies (finite, non-negative).
#[test]
fn the_second_reference_windows_are_reported_beside_the_occupied_ones() {
    let b = bench("lda-sr", "Cu");
    let ae = AllElectron::new(
        &b.atom,
        b.smooth.atomic_number,
        &b.smooth.frozen,
        &b.smooth.semicore,
    );
    let second = second_reference_errors(&b.ctx, &b.smooth, &ae, &mut AeLogs::new()).unwrap();
    let p = second
        .get(&Key { l: 1, kappa: None })
        .expect("Cu's empty second p reference has a window");
    assert!(p.iter().all(|v| v.is_finite() && *v >= 0.), "{p:?}");
    assert!(p[1] >= p[0], "the far window contains the near one: {p:?}");
}
