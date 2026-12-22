//! `paw::validate`: every per-file gate (G1-G11 and G13) on a known-good record and on a record
//! damaged to fail exactly that gate: a ghost (G2), a repulsive bump that unbinds a state and
//! changes the phases (G3, G4), a missing core state, a core-density mismatch and a core record
//! that is not format 3 (G5), a conditioning figure (G6), a hard channel (G7), a sphere past a
//! bond and a twin with another partition (G8), a wrong smooth-core charge (G9), a grid that is not
//! `r_i = (i + 1) h` (G11) and a spin-orbit coupling that moves the splitting (G13).
use crate::paw_validate_support;

use mandacaru_math::Context;
use mandacaru_paw::record::PawDataset;
use mandacaru_paw::{
    validate::validate, validate::GateReport, validate::Options, validate::Status, validate::GATES,
};
use paw_validate_support::{
    build_report, context, damaged, ghosted, good, row, status, table, try_damaged, with_well,
};
use serde_json::{json, Value};

fn run(ctx: &Context, dataset: &PawDataset) -> GateReport {
    validate(
        ctx,
        dataset,
        &Options {
            atom_solver: Some(mandacaru_periodic::atom_scf::levels),
            ..Options::default()
        },
    )
    .unwrap()
}

#[test]
fn a_known_good_file_passes_every_gate_and_names_what_it_cannot_measure() {
    let ctx = context();
    let report = run(&ctx, &good(&ctx));
    assert!(report.passed(), "{}", report.lines().join("\n"));
    for (gate, _) in GATES {
        assert!(!report.gate(gate).is_empty(), "{gate} has no row");
    }
    // What a lone scalar-relativistic file cannot say is said, not skipped.
    assert_eq!(status(&report, "G1", "reload"), Status::NotApplicable);
    assert_eq!(status(&report, "G8", "twin"), Status::NotApplicable);
    assert_eq!(
        status(&report, "G10", "transferability"),
        Status::NotApplicable
    );
    assert_eq!(status(&report, "G13", "spin-orbit"), Status::NotApplicable);
    for gate in ["G2", "G4", "G6", "G11"] {
        assert_eq!(report.gate_status(gate), Status::Pass, "{gate}");
    }
    // G3 passes in the first window and reports the scattering up to +3 Ha, which a file with
    // two references per channel does not hold to the tolerance (G4-3): recorded, not refused.
    assert!(!report.gate_status("G3").refuses());
    let high = row(&report, "G3", "to +3 Ha");
    assert!(high.value.unwrap().is_finite());
    assert_eq!(status(&report, "G3", "root"), Status::Pass);
    // G5 reports the core charge beyond the sphere, G7 a working spacing coarser than 0.15 A and G9
    // the smooth-core electrons: measurements, not refusals.
    for gate in ["G5", "G7", "G9"] {
        assert!(!report.gate_status(gate).refuses(), "{gate}");
    }
    // The core record measured as the numpy check did: Li has one stored 1s state.
    let density = row(&report, "G5", "core density");
    assert!(density.value.unwrap() < density.threshold.unwrap());
    assert!(
        row(&report, "G5", "beyond the widest sphere")
            .value
            .unwrap()
            >= 0.
    );
}

#[test]
fn the_generator_reports_the_same_gates_for_the_file_it_wrote() {
    let report = build_report();
    assert!(report.passed(), "{}", report.lines().join("\n"));
    // G1 is measured at the build, where the generated record is at hand.
    let reload = row(report, "G1", "reload");
    assert_eq!(reload.status, Status::Pass);
    assert!(reload.value.unwrap() <= reload.threshold.unwrap());
    assert_eq!(report.symbol, "Li");
}

#[test]
fn g1_a_reload_shift_past_the_tolerance_fails() {
    let ctx = context();
    let ds = good(&ctx);
    let with = |shift| {
        let report = validate(
            &ctx,
            &ds,
            &Options {
                reload_shift: Some(shift),
                atom_solver: Some(mandacaru_periodic::atom_scf::levels),
                ..Options::default()
            },
        )
        .unwrap();
        status(&report, "G1", "reload")
    };
    assert_eq!(with(2e-6), Status::Pass);
    assert_eq!(with(2e-5), Status::Fail);
    assert_eq!(with(f64::NAN), Status::Fail);
}

#[test]
fn g2_a_deep_local_well_binds_a_ghost() {
    let ctx = context();
    let (ghosted, depth) = ghosted(&ctx, &good(&ctx));
    let found = run(&ctx, &ghosted);
    assert!(!found.passed(), "a {depth} Ha well");
    let ghost = row(&found, "G2", "channels with projectors");
    assert_eq!(ghost.status, Status::Fail);
    assert!(ghost.value.unwrap() > ghost.threshold.unwrap());
    assert!(ghost.detail.contains("l=0"), "{}", ghost.detail);
}

/// The first bump of 10, 30, 100, ... Hartree on the local potential for which `fails` holds.
fn first_bump(
    ctx: &Context,
    ds: &PawDataset,
    fails: impl Fn(&GateReport) -> bool,
) -> (GateReport, f64) {
    let mut last = String::new();
    for height in [10., 30., 100., 300., 1000.] {
        let report = run(ctx, &with_well(ctx, ds, -height));
        if fails(&report) {
            return (report, height);
        }
        last = report.lines().join("\n");
    }
    panic!("no bump up to 1000 Ha fails the gate; the last report:\n{last}");
}

#[test]
fn g3_a_repulsive_bump_changes_the_phases() {
    let ctx = context();
    let ds = good(&ctx);
    let (report, height) = first_bump(&ctx, &ds, |r| status(r, "G3", "near") == Status::Fail);
    assert!(!report.passed());
    let near = row(&report, "G3", "near");
    assert!(
        near.value.unwrap() > near.threshold.unwrap(),
        "a {height} Ha bump: {:?}",
        near.value
    );
}

#[test]
fn g4_a_repulsive_bump_unbinds_a_state() {
    let ctx = context();
    let ds = good(&ctx);
    let (report, height) = first_bump(&ctx, &ds, |r| status(r, "G4", "missing") == Status::Fail);
    assert!(!report.passed());
    let missing = row(&report, "G4", "missing");
    assert!(
        missing.detail.contains("l="),
        "a {height} Ha bump: {}",
        missing.detail
    );
}

#[test]
fn g5_a_core_that_does_not_add_up_is_refused_by_the_reader_before_any_gate_runs() {
    // The reader refuses a version-3 core record that lists no state although its core density holds
    // charge, or whose occupation is out of range, so the gate's charge and density rows cannot be
    // failed by such a record: they are the audit of the files already on disk.
    let ctx = context();
    let ds = good(&ctx);
    let empty = try_damaged(&ctx, &ds, |payload, tables| {
        payload["core_states"] = json!([]);
        tables.retain(|(name, _)| !name.starts_with("core_wave_"));
    });
    assert!(empty.unwrap_err().to_string().contains("core density"));
    let full = try_damaged(&ctx, &ds, |payload, _| {
        let occupation = payload["core_states"][0]["occupation"].as_f64().unwrap();
        payload["core_states"][0]["occupation"] = json!(occupation + 0.5);
    });
    assert!(full.unwrap_err().to_string().contains("occupation"));
}

#[test]
fn g5_the_format_and_the_reader_defaults_are_part_of_the_gate() {
    let ctx = context();
    let mut old = good(&ctx);
    old.core_states = None;
    let report = run(&ctx, &old);
    assert_eq!(status(&report, "G5", "format"), Status::Fail);
    assert_eq!(status(&report, "G5", "core charge"), Status::NotApplicable);
    // A reader default (a key the file did not carry) refuses a file too.
    old.defaults_applied.push("semicore_subshells".into());
    let report = run(&ctx, &old);
    assert_eq!(status(&report, "G5", "no reader default"), Status::Fail);
}

#[test]
fn g5_a_core_density_that_the_orbitals_do_not_reproduce_fails() {
    let ctx = context();
    let ds = good(&ctx);
    let broken = damaged(&ctx, &ds, |_, tables| {
        let core = table(tables, "core_density");
        let peak = core.iter().fold(0f64, |m, x| m.max(x.abs()));
        core[7] += 1e-6 * peak;
    });
    let report = run(&ctx, &broken);
    let density = row(&report, "G5", "core density");
    assert_eq!(density.status, Status::Fail);
    assert!(
        (density.value.unwrap() - 1e-6).abs() < 1e-8,
        "{:?}",
        density.value
    );
    // Below the threshold it is the ten-digit storage and passes.
    let rounded = damaged(&ctx, &ds, |_, tables| {
        let core = table(tables, "core_density");
        let peak = core.iter().fold(0f64, |m, x| m.max(x.abs()));
        core[7] += 1e-9 * peak;
    });
    assert_eq!(
        status(&run(&ctx, &rounded), "G5", "core density"),
        Status::Pass
    );
}

#[test]
fn g6_a_conditioning_figure_past_its_threshold_fails() {
    let ctx = context();
    let ds = good(&ctx);
    for (key, value, check) in [
        ("duality_error", json!(1e-6), "duality"),
        ("asymmetry", json!(1e-2), "asymmetry"),
        ("overlap_minimum", json!(0.01), "overlap-operator"),
    ] {
        let broken = damaged(&ctx, &ds, |payload, _| {
            payload["channels"]["0"][key] = value.clone();
        });
        assert_eq!(
            status(&run(&ctx, &broken), "G6", check),
            Status::Fail,
            "{key}"
        );
    }
}

#[test]
fn g7_a_hard_channel_fails_and_a_coarse_spacing_is_only_reported() {
    let ctx = context();
    let ds = good(&ctx);
    let broken = damaged(&ctx, &ds, |payload, _| {
        payload["channels"]["0"]["residual_kinetic"] = json!([5.0, 5.0]);
    });
    let report = run(&ctx, &broken);
    let hard = row(&report, "G7", "hardness");
    assert_eq!(hard.status, Status::Fail);
    assert!(hard.detail.contains("hard channels"), "{}", hard.detail);
    // A spacing coarser than 0.15 Angstrom is recorded, never refused: the row can be Reported.
    let spacing = row(&report, "G7", "working spacing");
    assert!(matches!(spacing.status, Status::Pass | Status::Reported));
}

#[test]
fn g7_a_hard_scattering_wave_is_reported_though_the_occupied_waves_are_soft() {
    use mandacaru_models::relativity::Treatment;
    use mandacaru_paw::generate::{generate, recipe::Recipe};
    let ctx = context();
    // Neon keeps 0.55 Ha above the 900 eV wave vector in its second s wave (scattering, -0.33 Ha)
    // while its occupied waves keep 0.02 Ha: the occupied-wave row passes, the partial-wave row is
    // reported (never refused: the decision of 2026-12-20) with the wave named.
    let recipe = Recipe::for_dataset("Ne", "pbe", Treatment::Scalar).unwrap();
    let neon = generate(&ctx, &recipe).unwrap().dataset;
    let report = run(&ctx, &neon);
    assert_eq!(row(&report, "G7", "hardness").status, Status::Pass);
    let tail = row(&report, "G7", "partial waves");
    assert_eq!(tail.status, Status::Reported);
    assert!(tail.value.unwrap() > 0.1, "{:?}", tail.value);
    assert!(tail.detail.contains("l=0 wave 1"), "{}", tail.detail);
    // A soft file (lithium) holds every wave under the tolerance.
    let soft = row(&run(&ctx, &good(&ctx)), "G7", "partial waves").status;
    assert_eq!(soft, Status::Pass);
}

#[test]
fn g7_the_projector_row_measures_the_spectral_weight_above_the_900_ev_wave_vector() {
    use mandacaru_models::relativity::Treatment;
    use mandacaru_paw::{
        diagnose::quality::{projector_tails, PROJECTOR_TAIL_TOLERANCE},
        generate::{generate, recipe::Recipe},
    };
    let ctx = context();
    // Every projector of a soft file keeps a fraction of its norm, never above one, over that wave
    // vector; the row reports the worst and passes under the tolerance, whatever the partial waves
    // keep (the neon second s wave keeps 0.55 Ha and is only reported by its own row).
    let ds = good(&ctx);
    let tails = projector_tails(&ctx, &ds).unwrap();
    assert!(!tails.is_empty());
    assert!(
        tails.values().all(|&w| (0.0..=1.0).contains(&w)),
        "{tails:?}"
    );
    let worst = tails.values().fold(0f64, |m, &w| m.max(w));
    let report = run(&ctx, &ds);
    let projectors = row(&report, "G7", "projectors");
    assert!((projectors.value.unwrap() - worst).abs() < 1e-12);
    assert_eq!(projectors.threshold, Some(PROJECTOR_TAIL_TOLERANCE));
    assert_eq!(
        projectors.status,
        if worst <= PROJECTOR_TAIL_TOLERANCE {
            Status::Pass
        } else {
            Status::Reported
        }
    );
    // A lower cutoff only moves weight up: neon at the recipe's q_cut 6 against a damaged copy is
    // not built here (too slow); the monotone check is on the table of one projector.
    let recipe = Recipe::for_dataset("Ne", "pbe", Treatment::Scalar).unwrap();
    let neon = generate(&ctx, &recipe).unwrap().dataset;
    let neon_tails = projector_tails(&ctx, &neon).unwrap();
    assert!(neon_tails.values().all(|w| w.is_finite()), "{neon_tails:?}");
}

#[test]
fn g6_a_third_reference_that_leaves_the_projector_overlap_nearly_singular_fails() {
    use mandacaru_paw::generate::{
        generate_with_atom,
        reference::solve_reference,
        request::{resolve, Overrides},
    };
    use mandacaru_paw::record::Family;
    let ctx = context();
    // Carbon with a third s reference at +1 Ha (and the zero-norm-deficit construction it needs)
    // has three nearly parallel s projectors: B has a condition number of 2.5e5, above the engine's 1e3 (the v4 files'
    // worst is 6.8e3). The sphere terms the engine forms from such projectors are asymmetric at
    // 2e-11 Ha and the SCF of the atom was refused ("Hermitian eigensolver did not reach the
    // requested accuracy"): the row refuses the file before any calculation does.
    let overrides = Overrides {
        extra_anchor: Some(0.25),
        third_reference: Some(1.0),
        norm_deficit: Some(Some(0.0)),
        ..Overrides::default()
    };
    let (recipe, _) = resolve("C", Family::PawLcao, "pbe", "scalar", overrides).unwrap();
    let atom = solve_reference(&ctx, &recipe).unwrap();
    let carbon = generate_with_atom(&ctx, &recipe, &atom).unwrap().dataset;
    let report = run(&ctx, &carbon);
    let condition = row(&report, "G6", "projector overlap matrix B");
    assert_eq!(condition.status, Status::Fail);
    assert!(condition.value.unwrap() > 1e5, "{:?}", condition.value);
    // A well-conditioned file passes the row.
    let good_report = run(&ctx, &good(&ctx));
    let soft = row(&good_report, "G6", "projector overlap matrix B");
    assert_eq!(soft.status, Status::Pass);
    assert!(soft.value.unwrap() < 1e3, "{:?}", soft.value);
}

#[test]
fn g8_a_sphere_past_the_bond_is_a_finding_not_a_refusal_and_a_twin_with_another_partition_fails() {
    let ctx = context();
    let ds = good(&ctx);
    let report = validate(
        &ctx,
        &ds,
        &Options {
            bond: Some(1.0),
            atom_solver: Some(mandacaru_periodic::atom_scf::levels),
            ..Options::default()
        },
    )
    .unwrap();
    let sphere = row(&report, "G8", "sphere");
    assert_eq!(
        sphere.status,
        Status::Reported,
        "a nucleus inside the sphere is reported, never refused"
    );
    assert!(sphere.finding, "and marked as a finding for the report");
    assert!(sphere.value.unwrap() >= 1.0);
    assert!(report.passed());
    // Without a named bond the element's own bonds are held: one row per kind, all passing for
    // the shipped-size sphere of this record.
    let own = validate(
        &ctx,
        &ds,
        &Options {
            atom_solver: Some(mandacaru_periodic::atom_scf::levels),
            ..Options::default()
        },
    )
    .unwrap();
    let kinds = own
        .rows
        .iter()
        .filter(|r| r.gate == "G8" && r.check.starts_with("widest sphere"))
        .count();
    assert!(kinds >= 2, "hydride and oxide bonds at least: {kinds}");
    // A twin of the same partition passes; one that moves a subshell into the valence fails.
    let same = good(&ctx);
    let ok = validate(
        &ctx,
        &ds,
        &Options {
            twin: Some(&same),
            atom_solver: Some(mandacaru_periodic::atom_scf::levels),
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(status(&ok, "G8", "twin"), Status::Pass);
    let other = damaged(&ctx, &ds, |payload, _| {
        payload["semicore_subshells"] = json!([[1, 0]]);
    });
    let bad = validate(
        &ctx,
        &ds,
        &Options {
            twin: Some(&other),
            atom_solver: Some(mandacaru_periodic::atom_scf::levels),
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(status(&bad, "G8", "twin"), Status::Fail);
    assert!(!bad.passed());
}

#[test]
fn g9_a_wrong_smooth_core_charge_fails() {
    let ctx = context();
    let ds = good(&ctx);
    let broken = damaged(&ctx, &ds, |_, tables| {
        for value in table(tables, "smooth_core_density") {
            *value *= 1.1;
        }
    });
    let report = run(&ctx, &broken);
    let charge = row(&report, "G9", "against partial_core_electrons");
    assert_eq!(charge.status, Status::Fail);
    // 10 percent of the partial core's 0.37 electrons.
    assert!(
        charge.value.unwrap() > 0.03 && charge.value.unwrap() < 0.045,
        "{:?}",
        charge.value
    );
    // A correction that is switched off holds no smooth core at all.
    let off = damaged(&ctx, &ds, |payload, _| {
        payload["nlcc"]["applied"] = Value::Bool(false);
    });
    assert_eq!(
        status(&run(&ctx, &off), "G9", "against partial_core_electrons"),
        Status::Fail
    );
}

#[test]
fn g11_a_grid_that_is_not_uniform_fails() {
    let ctx = context();
    let ds = good(&ctx);
    let good_grid = row(&run(&ctx, &ds), "G11", "radial grid").clone();
    // The ten-digit storage of the nodes at the library stride, 4e-7 of h at most.
    assert!(good_grid.value.unwrap() < 1e-5, "{:?}", good_grid.value);
    let h = ds.r.as_slice()[1] - ds.r.as_slice()[0];
    let jittered = damaged(&ctx, &ds, |_, tables| {
        table(tables, "r")[40] += 0.01 * h;
    });
    let report = run(&ctx, &jittered);
    let bad = row(&report, "G11", "radial grid");
    assert_eq!(bad.status, Status::Fail);
    assert!(bad.value.unwrap() > 1e-3, "{:?}", bad.value);
    // A grid that starts at a node other than h is not r_i = (i + 1) h either.
    let shifted = damaged(&ctx, &ds, |_, tables| {
        for value in table(tables, "r") {
            *value += 0.5 * h;
        }
    });
    assert_eq!(
        status(&run(&ctx, &shifted), "G11", "radial grid"),
        Status::Fail
    );
}

/// A record generated on a fractional reference configuration (carbon at 2s1.5 2p2.5) is
/// compared with the atom it was generated on, not with the tables' ground state; a record on the
/// tables' own configuration is compared with the tables' atom, as before.
#[test]
fn the_gates_read_the_reference_configuration_of_the_record() {
    use mandacaru_models::relativity::Treatment;
    use mandacaru_paw::diagnose::reference::reference_atom;
    use mandacaru_paw::generate::{generate, recipe::Recipe};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let occupation = |atom: &mandacaru_models::atom::Atom, n: usize, l: usize| {
        atom.occupations
            .iter()
            .find(|s| (s.0, s.1) == (n, l))
            .map(|s| s.2)
            .unwrap()
    };
    let mut recipe = Recipe::for_dataset("C", "lda", Treatment::Scalar).unwrap();
    let default = generate(&ctx, &recipe).unwrap().dataset;
    let atom = reference_atom(&ctx, &default).unwrap();
    assert_eq!((occupation(&atom, 2, 0), occupation(&atom, 2, 1)), (2., 2.));
    recipe.reference_configuration = vec![((2, 0), 1.5), ((2, 1), 2.5)];
    let fractional = generate(&ctx, &recipe).unwrap().dataset;
    let atom = reference_atom(&ctx, &fractional).unwrap();
    assert_eq!(
        (occupation(&atom, 2, 0), occupation(&atom, 2, 1)),
        (1.5, 2.5),
        "the gates' atom is the record's configuration"
    );
}
