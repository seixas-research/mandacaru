//! The snapshot route of the crystal force and stress, `periodic::response::{forces, stress}`, on
//! a screened hybrid with DFT+U (`E = E_HSE06[D] + E_U[n(D)]`). The route differentiates a crystal
//! rebuilt from its snapshot: the `hubbard` table, the `sites` block the hybrid's PAW spheres and
//! projectors are formed from, and the `setup` block. The crystal is the skew CuH cell on
//! `pbe-sr` with a Cu 3d shell of `periodic_hubbard_hybrid_forces_and_stress.rs` (whose in-memory
//! numbers, gated against reconverged differences, are the reference here).
//!
//! * a crystal that is saved and reloaded gives, from its own SCF, the in-memory crystal's force
//!   and nine stress entries to the last bit, for the Dudarev and the Liechtenstein form on one
//!   Gamma point and for the time-reversal half of a mesh. The summation order is the same
//!   (a reloaded crystal holds the same arrays, in the same order, as the one it was saved from),
//!   so the tolerance is zero, not 1e-12;
//! * the reloaded crystal with the ORIGINAL result gives the same bits: the route needs nothing
//!   the snapshot lacks;
//! * a result that carries a DFT+U report and a crystal that has no table (the snapshot saved
//!   without it, the plain functional on reload) are refused by name, and so is the converse; a
//!   snapshot without its `setup` block is refused naming the block;
//! * the scope of the in-memory engine holds on the route: two spin channels, a spinor and a mesh
//!   the space group reduces beyond time reversal are each refused by name by `forces` and by
//!   `stress`.
//!
//! Needs `MANDACARU_PAW_PATH`. Each test is run alone: `MANDACARU_PAW_PATH=... cargo test
//! --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_response -- --ignored
//! --exact NAME`.
mod periodic_hubbard_hybrid_support;

use mandacaru_core::{
    models::hubbard::Form,
    periodic::{
        response::{forces, stress, stress_all_entries},
        Crystal, PeriodicResult,
    },
    Context, Error,
};
use periodic_hubbard_hybrid_support::{
    axial_cuh, build, build_on, context, skew_cuh, solve, tight, Mesh, CU_D,
};
use serde_json::Value;

/// Cu 3d, Liechtenstein, `U = 4 eV`, `J = 0.5 eV` (the form with a nonzero exchange).
const CU_L: &str = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "liechtenstein"}}"#;

/// The snapshot of `c` as JSON, to edit or to reload.
fn snapshot(c: &Crystal, tag: &str) -> Value {
    let path = std::env::temp_dir().join(format!(
        "mandacaru-hybrid-u-response-{}-{tag}.json",
        std::process::id()
    ));
    c.save(path.to_str().unwrap()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn reload(ctx: &Context, value: &Value) -> Crystal {
    Crystal::from_json(ctx, &value.to_string()).unwrap()
}

fn bits(forces: &[[f64; 3]]) -> Vec<u64> {
    forces.iter().flatten().map(|f| f.to_bits()).collect()
}

fn tensor_bits(t: &[[f64; 3]; 3]) -> Vec<u64> {
    t.iter().flatten().map(|f| f.to_bits()).collect()
}

fn level_bits(r: &PeriodicResult) -> Vec<u64> {
    r.eigenvalues
        .iter()
        .flatten()
        .map(|e| e.to_bits())
        .collect()
}

/// The largest entrywise gap of two forces (Ha/Bohr) and of two stress gradients (Ha).
fn gap(x: &[[f64; 3]], y: &[[f64; 3]]) -> f64 {
    x.iter()
        .flatten()
        .zip(y.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

fn message(error: Error) -> String {
    match error {
        Error::Unsupported(m) | Error::Invalid(m) => m,
        other => panic!("expected a named refusal, got {other:?}"),
    }
}

/// The force and the stress of `c` and `r` through the snapshot route: the production force, the
/// production stress and the nine unsymmetrized entries the finite-difference gates read.
struct Route {
    forces: Vec<[f64; 3]>,
    stress: mandacaru_core::periodic::stress_terms::Stress,
    entries: mandacaru_core::periodic::stress_terms::Stress,
}

fn route(c: &Crystal, r: &PeriodicResult) -> Route {
    Route {
        forces: forces(c, r).unwrap(),
        stress: stress(c, r).unwrap(),
        entries: stress_all_entries(c, r).unwrap(),
    }
}

/// The two routes agree to the last bit; prints the gap that the bits close.
fn same(label: &str, memory: &Route, snapshot: &Route) {
    let force_gap = gap(&memory.forces, &snapshot.forces);
    let entry_gap = gap(&memory.entries.gradient, &snapshot.entries.gradient);
    let stress_gap = gap(&memory.stress.gradient, &snapshot.stress.gradient);
    println!(
        "{label}: force gap {force_gap:.2e} Ha/Bohr, nine entries gap {entry_gap:.2e} Ha, \
         production stress gap {stress_gap:.2e} Ha; force {:?}",
        memory.forces
    );
    assert_eq!(
        bits(&memory.forces),
        bits(&snapshot.forces),
        "{label} force"
    );
    assert_eq!(
        tensor_bits(&memory.entries.gradient),
        tensor_bits(&snapshot.entries.gradient),
        "{label} nine entries"
    );
    assert_eq!(
        (
            tensor_bits(&memory.stress.gradient),
            tensor_bits(&memory.stress.sigma),
            memory.stress.volume.to_bits()
        ),
        (
            tensor_bits(&snapshot.stress.gradient),
            tensor_bits(&snapshot.stress.sigma),
            snapshot.stress.volume.to_bits()
        ),
        "{label} production stress"
    );
    assert_eq!(
        format!("{:?}", memory.entries.breakdown),
        format!("{:?}", snapshot.entries.breakdown),
        "{label} stress terms"
    );
}

/// Saves the converged crystal of `request` on `mesh`, reloads it, solves it again and compares
/// the force and the stress of both crystals; then the reloaded crystal with the first result.
fn the_snapshot_route_gives_the_in_memory_force_and_stress(
    request: &str,
    form: Form,
    mesh: Mesh,
    points: usize,
) {
    let ctx = context();
    let options = tight();
    let (_, c) = build(&ctx, &skew_cuh(mesh), Some(request));
    assert_eq!(c.points.len(), points);
    let r = solve(&c, &options);
    let memory = route(&c, &r);
    assert!(
        memory.forces.iter().flatten().any(|f| f.abs() > 1e-3),
        "the force must carry a signal"
    );

    let again = reload(&ctx, &snapshot(&c, "gate"));
    // The table, with the form and the seed, and the scope the snapshot route differentiates.
    assert_eq!(again.hubbard, c.hubbard);
    let table = again.hubbard.as_ref().unwrap();
    assert!(table.is_active() && table.form == form);
    assert_eq!(
        (again.points.len(), again.spins, again.spinor),
        (points, 1, false)
    );
    assert!(again.screened_exchange().unwrap().is_some() && again.description.is_some());
    let reloaded = solve(&again, &options);
    println!(
        "{} and {} iterations, free energy xor {:#x}, E_U {:.9} Ha",
        r.history.len(),
        reloaded.history.len(),
        r.free_energy.to_bits() ^ reloaded.free_energy.to_bits(),
        r.hubbard_energy.unwrap()
    );
    assert_eq!(r.history.len(), reloaded.history.len());
    assert_eq!(r.free_energy.to_bits(), reloaded.free_energy.to_bits());
    assert_eq!(level_bits(&r), level_bits(&reloaded));
    same(
        "reloaded crystal and its own SCF",
        &memory,
        &route(&again, &reloaded),
    );
    // The route alone: the reloaded crystal and the result of the crystal it was saved from.
    same(
        "reloaded crystal, original result",
        &memory,
        &route(&again, &r),
    );
}

#[test]
#[ignore = "slow: 160 s (measured 2026-11-22, loaded machine); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_response -- --ignored --exact a_reloaded_dudarev_crystal_gives_the_in_memory_force_and_stress_to_the_bit"]
fn a_reloaded_dudarev_crystal_gives_the_in_memory_force_and_stress_to_the_bit() {
    the_snapshot_route_gives_the_in_memory_force_and_stress(CU_D, Form::Dudarev, Mesh::Gamma, 1);
}

#[test]
#[ignore = "slow: 166 s (measured 2026-11-22, loaded machine); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_response -- --ignored --exact a_reloaded_liechtenstein_crystal_gives_the_in_memory_force_and_stress_to_the_bit"]
fn a_reloaded_liechtenstein_crystal_gives_the_in_memory_force_and_stress_to_the_bit() {
    the_snapshot_route_gives_the_in_memory_force_and_stress(
        CU_L,
        Form::Liechtenstein,
        Mesh::Gamma,
        1,
    );
}

#[test]
#[ignore = "slow: 214 s (measured 2026-11-22, loaded machine); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_response -- --ignored --exact a_reloaded_time_reversal_half_gives_the_in_memory_force_and_stress_to_the_bit"]
fn a_reloaded_time_reversal_half_gives_the_in_memory_force_and_stress_to_the_bit() {
    the_snapshot_route_gives_the_in_memory_force_and_stress(CU_D, Form::Dudarev, Mesh::Reduced, 2);
}

#[test]
#[ignore = "slow: 80 s (measured 2026-11-22, loaded machine); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_response -- --ignored --exact a_snapshot_without_its_table_or_its_setup_block_is_refused_by_name"]
fn a_snapshot_without_its_table_or_its_setup_block_is_refused_by_name() {
    let ctx = context();
    let options = tight();
    let (_, c) = build(&ctx, &skew_cuh(Mesh::Gamma), Some(CU_D));
    let r = solve(&c, &options);
    assert!(r.hubbard.is_some() && r.hubbard_energy.is_some());
    let value = snapshot(&c, "refusals");

    // The table dropped from the snapshot: it reloads as the plain hybrid (the setup's own scope
    // for a crystal without a request), and the +U density of the result does not belong to it.
    let mut edited = value.clone();
    edited["hubbard"] = Value::Null;
    let stripped = reload(&ctx, &edited);
    assert!(stripped.hubbard.is_none() && stripped.hubbard_hook().is_none());
    for cause in [
        message(forces(&stripped, &r).expect_err("the force must be refused")),
        message(stress(&stripped, &r).expect_err("the stress must be refused")),
        message(stress_all_entries(&stripped, &r).expect_err("the entries must be refused")),
    ] {
        assert!(
            cause.contains("DFT+U") && cause.contains("no +U table") && cause.contains("snapshot"),
            "{cause}"
        );
    }

    // The converse: a plain hybrid result handed to a crystal that carries the table.
    let (_, mut plain) = build(&ctx, &skew_cuh(Mesh::Gamma), None);
    let plain_result = solve(&plain, &options);
    assert!(plain_result.hubbard.is_none() && plain_result.hubbard_energy.is_none());
    plain.hubbard = c.hubbard.clone();
    for cause in [
        message(forces(&plain, &plain_result).expect_err("the force must be refused")),
        message(stress(&plain, &plain_result).expect_err("the stress must be refused")),
    ] {
        assert!(
            cause.contains("no DFT+U report") && cause.contains("+U table"),
            "{cause}"
        );
    }

    // The setup block dropped: the energy side loads (the table is there), the route names the
    // block.
    let mut edited = value.clone();
    edited.as_object_mut().unwrap().remove("setup").unwrap();
    let old = reload(&ctx, &edited);
    assert!(old.hubbard.as_ref().is_some_and(|h| h.is_active()) && old.description.is_none());
    for cause in [
        message(forces(&old, &r).expect_err("the force must be refused")),
        message(stress(&old, &r).expect_err("the stress must be refused")),
    ] {
        assert!(cause.contains("'setup' block"), "{cause}");
    }

    // The scope of the in-memory engine, edited onto the reloaded crystal and asked of the route.
    let mut again = reload(&ctx, &value);
    let named = |again: &Crystal, cause: &str| {
        for m in [
            message(forces(again, &r).expect_err("the force must be refused")),
            message(stress(again, &r).expect_err("the stress must be refused")),
        ] {
            assert!(
                m.contains("hubbard_u")
                    && m.contains("hybrid functional 'hse06'")
                    && m.contains(cause),
                "{m}"
            );
        }
    };
    again.spins = 2;
    named(&again, "two spin channels");
    again.spins = 1;
    again.spinor = true;
    named(&again, "spinor");
    // A mesh the space group reduces beyond time reversal: the axial cell on PBE + U keeps C4v on
    // a 2 x 2 x 1 mesh and its snapshot loads; with its functional edited to the hybrid it is
    // refused by name.
    let (_, axial) = build_on(&ctx, &axial_cuh(), "pbe", Some(CU_D), [2, 2, 1]);
    let mut reduced = reload(&ctx, &snapshot(&axial, "axial"));
    assert!(reduced.permutations.len() > 1 && reduced.points.len() > 1);
    reduced.functional = "hse06".into();
    named(&reduced, "beyond time reversal");
}
