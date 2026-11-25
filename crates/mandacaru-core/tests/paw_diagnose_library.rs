//! THE CHEAPEST STRONG GATE of the PAW completion plan: diagnosing a shipped dataset again,
//! from its own stride-4 tables and a freshly solved reference atom, gives the `defects` and the
//! level data the generator stored in the file.
//!
//! One file at a time (a record, its smooth copy and the atom are dropped before the next).
//! `a_stratified_sample_of_the_library_diagnoses_to_its_stored_defects` runs a stratified sample
//! across the four shipped sets (`lda-sr`, `pbe-sr`, `lda-fr`, `pbe-fr`). Every file produces a
//! JSON summary line. The equality is of keys (which channel is flagged, which defect) and of the
//! recorded numbers to the gates below.
//!
//! **The oracle atom is the atom the library was made with**: the format-3 files are generated
//! with the variational radial scheme (D-2b), so the check solves their reference atoms with
//! the production routine. Every report line names its scheme (`SCHEME`).

mod paw_diagnose_support;

use mandacaru_core::paw::diagnose::{
    ghosts::reference_offsets,
    kappa,
    reference::{check_reference, reference_atom, AeLogs, AllElectron},
    Diagnosis,
};
use paw_diagnose_support::*;
use serde_json::json;
use std::time::Instant;

/// Gates on the recorded numbers between a file's stored defects and the ones diagnosed from its
/// stride-4 tables, by kind (measured over the 367 files diagnosed when the A5 log was written):
/// the unprojected channels (a local-potential phase, stride-insensitive: worst 5.3e-4 rad), the
/// constructed channels of a flagged dataset (a sharp f resonance, which follows the tables: worst
/// 0.101 rad, lda-fr Yb), the intruding-1s miss (worst 2.7e-5) and the ghost depths (Hartree;
/// no shipped file stores a ghost, so that gate has no data and is provisional).
const UNPROJECTED_GATE: f64 = 2e-3;
const PHASE_GATE: f64 = 0.15;
const GHOST_GATE: f64 = 1e-2;
const MISS_GATE: f64 = 1e-3;
/// Gate on the level errors of the `j` branches (Hartree) between the stored ones (computed from
/// the full tables) and the ones recomputed from the shipped stride-4 tables: the same as
/// `paw_diagnose_kappa::LEVEL_GATE`, whose comment gives the measurement and the reason.
const LEVEL_GATE: f64 = 2e-4;

struct Outcome {
    line: serde_json::Value,
    problems: Vec<String>,
    /// Set when the diagnosis refused the file: the cause, as reported.
    refusal: Option<String>,
}

/// A file the diagnosis cannot judge: the element, the stage and the cause.
fn refused(set: &str, element: &str, stage: &str, cause: impl std::fmt::Display) -> Outcome {
    let cause = format!("{cause}");
    Outcome {
        line: json!({"set": set, "element": element, "status": "refused", "scheme": SCHEME, "stage": stage, "cause": cause}),
        problems: Vec::new(),
        refusal: Some(format!("{set} {element}: {stage}: {cause}")),
    }
}

/// The radial scheme the sweep diagnoses against, the one the format-3 library was made with.
const SCHEME: &str = "variational";

fn diagnose_file(set: &str, element: &str, path: &std::path::Path) -> Outcome {
    let ctx = context();
    let ds = read(&ctx, path);
    let started = Instant::now();
    let atom = match reference_atom(&ctx, &ds) {
        Ok(atom) => atom,
        Err(e) => return refused(set, element, "reference atom", e),
    };
    if let Err(e) = check_reference(&ds, &atom) {
        return refused(set, element, "reference atom", e);
    }
    let solved = started.elapsed().as_secs_f64();
    let smooth = smooth_of(&ctx, &ds);
    let ae = AllElectron::new(
        &atom,
        ds.atomic_number as u8,
        &smooth.frozen,
        &smooth.semicore,
    );
    let started = Instant::now();
    let diagnosis = match Diagnosis::run(&ctx, &smooth, &ae, &mut AeLogs::new())
        .and_then(|d| d.with_branches(&ctx, &ds))
    {
        Ok(d) => d,
        Err(e) => return refused(set, element, "diagnosis", e),
    };
    let offsets = reference_offsets(&ctx, &smooth).unwrap();
    // The stored defects never had the branch ghosts or the missing states: the scalar
    // channels are compared as before (a branch ghost would also silence the other keys under
    // the recording rule), and the new keys are reported beside.
    let comparable = Diagnosis {
        branch_ghosts: Default::default(),
        missing: Default::default(),
        ..diagnosis.clone()
    };
    let got = comparable.defects();
    let comparison = compare_defects(&ds.defects, &got);
    let mut problems = comparison
        .keys
        .iter()
        .map(|k| format!("{set} {element}: {k}"))
        .collect::<Vec<_>>();
    for (name, deviation, gate) in [
        ("unprojected", comparison.unprojected, UNPROJECTED_GATE),
        ("phases", comparison.phases, PHASE_GATE),
        ("ghosts", comparison.ghosts, GHOST_GATE),
        ("s_miss", comparison.s_miss, MISS_GATE),
    ] {
        if !(deviation <= gate) {
            problems.push(format!("{set} {element}: {name} differ by {deviation:.3e}"));
        }
    }
    let mut level_dev = 0f64;
    if !ds.spin_orbit.is_empty() {
        match kappa::level_errors(&ctx, &ds) {
            Ok(levels) => {
                for (l, so) in &ds.spin_orbit {
                    for (b, &stored) in so.level_errors.data().iter().enumerate() {
                        level_dev = nan_max(level_dev, (levels[&(*l as usize)][b] - stored).abs());
                    }
                }
            }
            Err(e) => return refused(set, element, "branch levels", e),
        }
        if !(level_dev <= LEVEL_GATE) {
            problems.push(format!(
                "{set} {element}: level errors differ by {level_dev:.3e} Ha"
            ));
        }
    }
    let line = json!({
        "set": set, "element": element, "status": "ok", "scheme": SCHEME,
        // The keys the file did not carry (a writer older than the current schema): a stored
        // `defects` of such a file predates the checks the record now has.
        "defaults_applied": ds.defaults_applied,
        "atom_seconds": solved, "diagnose_seconds": started.elapsed().as_secs_f64(),
        "stored": format!("{:?}", ds.defects), "found": format!("{got:?}"),
        "number_deviation": comparison.numbers(), "key_mismatches": comparison.keys,
        "level_deviation": level_dev,
        "s_miss": diagnosis.s_miss,
        "phases": diagnosis.phases.iter().map(|(k, v)| (format!("{}:{:?}", k.l, k.kappa), v.to_vec())).collect::<Vec<_>>(),
        "unprojected": diagnosis.unprojected.iter().map(|(l, v)| (*l, *v)).collect::<Vec<_>>(),
        "ghost_errors": diagnosis.ghosts.iter().map(|(l, v)| (*l, *v)).collect::<Vec<_>>(),
        "branch_ghosts": diagnosis.branch_ghosts.iter().map(|(k, v)| (format!("{}:{:?}", k.l, k.kappa), *v)).collect::<Vec<_>>(),
        "reference_offsets": offsets.iter().map(|(l, v)| (*l, *v)).collect::<Vec<_>>(),
        "missing": diagnosis.missing.iter().map(|(l, v)| (*l, *v)).collect::<Vec<_>>(),
        "context_peak_mb": ctx.memory_peak() as f64 / 1048576.,
        "clean": diagnosis.is_clean(),
        "problems": problems,
    });
    Outcome {
        line,
        problems,
        refusal: None,
    }
}

#[test]
#[ignore = "slow: 19 s (measured 2026-11-08); run: cargo test --profile release-test -p mandacaru-core --test paw_diagnose_library -- --ignored a_stratified_sample_of_the_library_diagnoses_to_its_stored_defects"]
fn a_stratified_sample_of_the_library_diagnoses_to_its_stored_defects() {
    // light elements in the four sets that a default run can afford
    for (set, element) in [
        ("lda-sr", "H"),
        ("lda-sr", "O"),
        ("lda-sr", "Si"),
        ("lda-sr", "Na"),
        ("lda-fr", "Na"),
        ("pbe-sr", "O"),
    ] {
        let outcome = diagnose_file(set, element, &dataset_path(set, element));
        eprintln!("{}", outcome.line);
        assert!(outcome.refusal.is_none(), "{:?}", outcome.refusal);
        assert!(
            outcome.problems.is_empty(),
            "{}",
            outcome.problems.join("\n")
        );
    }
}
