//! The PAW-LCAO basis of an element (`basis_recipe::species`) on the context's workers: the
//! shells and the report of the confined orbitals are bitwise the same on any number of threads
//! and under a memory limit that leaves room for one task at a time. The states, the reference
//! orbital of the Gaussian polarization shell and the filters are separate tasks; the shells are
//! assembled in the order of the states.
//!
//! Reads the shipped library: `MANDACARU_PAW_PATH`; a missing one fails the test.
use mandacaru_math::Context;
use mandacaru_paw::{basis_recipe, basis_recipe::Recipe, record::PawDataset};
use serde_json::json;
use std::path::PathBuf;

fn read(ctx: &Context, set: &str, symbol: &str) -> PawDataset {
    let root = std::env::var_os("MANDACARU_PAW_PATH")
        .filter(|v| !v.is_empty())
        .expect("MANDACARU_PAW_PATH is unset");
    let path = PathBuf::from(root).join(format!("{set}/{symbol}.parquet"));
    PawDataset::read(ctx, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn recipe(energy_shift: serde_json::Value, polarization: &str, cutoff: f64) -> Recipe {
    Recipe::from_json(
        &json!({"zetas": 2, "polarizations": 1, "cutoff": cutoff, "energy_shift": energy_shift,
                "wall": [12.0, 0.6], "split_norm": 0.15, "tail_norms": [0.15, 0.31, 0.54],
                "polarization": polarization, "diffuse": null}),
        None,
    )
    .unwrap()
}

/// A memory limit below the one from which finished bases are served from the store: a context
/// held to it always builds, so these tests compare builds.
const BUILDS: usize = 200 << 20;

/// Every shell and the report of the basis of `symbol`, as the text that prints every bit, and
/// the most the context held.
fn basis(
    threads: usize,
    limit: usize,
    set: &str,
    symbol: &str,
    recipe: &Recipe,
) -> (String, usize) {
    let ctx = Context::new(Some(threads), limit).unwrap();
    let data = read(&ctx, set, symbol);
    let held = ctx.memory_used();
    let (shells, report) = basis_recipe::species(&ctx, &data, recipe).unwrap();
    assert_eq!(
        ctx.memory_used(),
        held,
        "{symbol}: the basis leaks a reservation"
    );
    if threads > 1 {
        assert!(
            ctx.workers_total() > 0,
            "{symbol}: no region ran on {threads} threads"
        );
    }
    (format!("{shells:?}\n{report:?}"), ctx.memory_peak())
}

#[test]
fn a_basis_is_bitwise_the_same_on_every_number_of_threads_and_under_a_tight_limit() {
    // Al has an empty d channel (its bound level is a task of the states); O is confined and
    // polarized by the Gaussian shell sized from the reference orbital; the unconfined recipe
    // takes the stored waves and the shells `r^k R_outer`.
    let cases = [
        ("pbe-sr", "Al", recipe(json!(0.1), "gaussian", 6.)),
        ("lda-sr", "O", recipe(json!(0.1), "gaussian", 6.)),
        ("lda-sr", "O", recipe(json!(null), "orbital", 6.)),
    ];
    for (set, symbol, recipe) in &cases {
        let (reference, peak) = basis(1, BUILDS, set, symbol, recipe);
        // The one-thread run's peak and a little more: the budget has room for the tasks of one
        // lane, not for the lanes of four threads.
        let tight = peak + (1 << 20);
        for (threads, limit) in [(2, BUILDS), (4, BUILDS), (4, tight)] {
            assert_eq!(
                basis(threads, limit, set, symbol, recipe).0,
                reference,
                "{symbol} on {threads} threads in {limit} bytes"
            );
        }
    }
}

/// The float32 recipe (confinement, zetas, polarization, filter) forms the float64 shells to
/// what float32 resolves, and the store keeps the two apart.
#[test]
fn a_float32_basis_follows_the_float64_one() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cases = [
        ("pbe-sr", "Al", recipe(json!(0.1), "gaussian", 6.)),
        ("lda-sr", "O", recipe(json!(0.1), "gaussian", 6.)),
        ("lda-sr", "O", recipe(json!(null), "orbital", 6.)),
    ];
    for (set, symbol, recipe) in &cases {
        let data = read(&ctx, set, symbol);
        let (wide, told) = basis_recipe::species(&ctx, &data, recipe).unwrap();
        let (narrow, told32) = basis_recipe::species_in::<f32>(&ctx, &data, recipe).unwrap();
        assert_eq!(wide.len(), narrow.len(), "{symbol}");
        for (a, b) in told.confined.iter().zip(&told32.confined) {
            let (a, b) = (&a.orbital, &b.orbital);
            eprintln!(
                "{symbol}: r_c {} {} energy {} {} free {} {}",
                a.r_c, b.r_c, a.energy, b.energy, a.free_energy, b.free_energy
            );
            assert!((a.r_c - b.r_c).abs() < 0.05, "{symbol}: r_c");
            assert!((a.energy - b.energy).abs() < 2e-4, "{symbol}: level");
        }
        for (a, b) in wide.iter().zip(&narrow) {
            let peak = a.values.iter().fold(0f64, |m, v| m.max(v.abs()));
            let gap = a
                .values
                .iter()
                .zip(&b.values)
                .fold(0f64, |m, (x, y)| m.max((x - y).abs()));
            eprintln!("{symbol} l {} zeta {}: gap {:e}", a.l, a.zeta, gap / peak);
            assert!(
                b.values.iter().all(|&v| v == v as f32 as f64),
                "{symbol}: not float32"
            );
            assert!(gap < 2e-2 * peak, "{symbol} l {} zeta {}", a.l, a.zeta);
        }
        assert_ne!(format!("{wide:?}"), format!("{narrow:?}"), "{symbol}");
    }
}

/// The seconds the context has spent in the stage `name`.
fn seconds_in(ctx: &Context, name: &str) -> f64 {
    ctx.stage_seconds()
        .iter()
        .find(|(stage, _)| *stage == name)
        .map_or(0., |(_, seconds)| *seconds)
}

#[test]
fn a_basis_asked_for_twice_is_built_once_and_a_limited_context_always_builds() {
    // A cutoff no other test uses, so that the first call is a build whatever ran before.
    let asked = recipe(json!(0.1), "gaussian", 5.37);
    let next = recipe(json!(0.1), "gaussian", 5.38);
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let data = read(&ctx, "lda-sr", "O");
    let first = basis_recipe::species(&ctx, &data, &asked).unwrap();
    let built = seconds_in(&ctx, "basis filters");
    assert!(built > 0., "the first call builds");
    let again = Context::new(Some(2), 1 << 30).unwrap();
    let second = basis_recipe::species(&again, &read(&again, "lda-sr", "O"), &asked).unwrap();
    assert_eq!(
        seconds_in(&again, "basis filters"),
        0.,
        "the second call builds nothing"
    );
    assert_eq!(
        format!("{first:?}"),
        format!("{second:?}"),
        "the stored basis is the built one"
    );
    // A context held to a small budget builds, so that its refusals do not depend on what ran.
    let limited = Context::new(Some(2), BUILDS).unwrap();
    let third = basis_recipe::species(&limited, &read(&limited, "lda-sr", "O"), &asked).unwrap();
    assert!(seconds_in(&limited, "basis filters") > 0.);
    assert_eq!(format!("{first:?}"), format!("{third:?}"));
    // Another cutoff is another basis.
    let other = basis_recipe::species(&again, &read(&again, "lda-sr", "O"), &next).unwrap();
    assert_ne!(format!("{first:?}"), format!("{other:?}"));
}

/// The polarization shells `(l, zeta)` of the basis of `symbol` under the `polarization` option,
/// and whether the report says the orbital zeta is in.
fn polarization_shells(symbol: &str, polarization: &str) -> (Vec<(usize, usize)>, bool) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let data = read(&ctx, "pbe-sr", symbol);
    let (shells, report) =
        basis_recipe::species(&ctx, &data, &recipe(json!(0.1), polarization, 6.)).unwrap();
    let shells = shells
        .iter()
        .filter(|shell| shell.polarization)
        .map(|shell| (shell.l, shell.zeta))
        .collect();
    (shells, report.polarization.unwrap().orbital_zeta)
}

#[test]
fn the_default_polarization_adds_the_orbital_zeta_for_an_s_only_valence_of_moderate_radius() {
    // Mg: the occupied valence is s, and its confined 3s is 9.3 Bohr: the zeta is in. Ca has an
    // empty bound d level that does not count. K (13.05 Bohr) is diffuse enough to keep the
    // Gaussian shell alone, and Al has an occupied p channel.
    for (symbol, zeta) in [("Mg", true), ("Ca", true), ("K", false), ("Al", false)] {
        let (auto, auto_zeta) = polarization_shells(symbol, "auto");
        let (gaussian, gaussian_zeta) = polarization_shells(symbol, "gaussian");
        let (both, both_zeta) = polarization_shells(symbol, "gaussian_and_orbital");
        assert!(!gaussian_zeta && both_zeta, "{symbol}: explicit options");
        assert_eq!(auto_zeta, zeta, "{symbol}: the default");
        assert_eq!(
            auto,
            if zeta { both.clone() } else { gaussian.clone() },
            "{symbol}: the default shells"
        );
        assert_eq!(both.len(), gaussian.len() + 1, "{symbol}: one more zeta");
    }
}

/// The report of the polarization shell of `symbol` with the extra recipe keys `extra`.
fn polarization_with(symbol: &str, extra: serde_json::Value) -> (usize, usize, f64) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let data = read(&ctx, "pbe-sr", symbol);
    let mut asked = json!({"zetas": 2, "polarizations": 1, "cutoff": 6., "energy_shift": 0.1,
        "wall": [12.0, 0.6], "split_norm": 0.15, "tail_norms": [0.15, 0.31, 0.54],
        "polarization": "gaussian", "diffuse": null});
    for (key, value) in extra.as_object().unwrap() {
        asked[key] = value.clone();
    }
    let (_, report) =
        basis_recipe::species(&ctx, &data, &Recipe::from_json(&asked, None).unwrap()).unwrap();
    let shell = report.polarization.unwrap();
    (shell.l, shell.base_l, shell.r_char)
}

#[test]
fn the_outer_polarization_channel_gives_germanium_a_d_shell_on_its_4p() {
    // Ge is [Ar] 3d10 4s2 4p2: the orbital to polarize is the outermost 4p, so the default
    // shell is the d above it, not the f above the filled compact 3d (which the "valence"
    // channel, the lowest l with no state, still gives). Si, with no d state, is the same
    // either way. The character fraction scales the Gaussian's radius.
    let (l, base, _) = polarization_with("Ge", json!({}));
    assert_eq!((l, base), (2, 1), "Ge default: d on the 4p");
    let (l, base, _) = polarization_with("Ge", json!({"polarization_channel": "valence"}));
    assert_eq!((l, base), (3, 2), "Ge valence: f on the 3d");
    let (_, _, r_char) = polarization_with("Ge", json!({"polarization_character": 0.25}));
    let (l, base, _) = polarization_with("Ge", json!({"polarization_channel": "outer"}));
    assert_eq!((l, base), (2, 1), "Ge outer: d on the 4p");
    let (si, _, _) = polarization_with("Si", json!({}));
    let (si_outer, _, _) = polarization_with("Si", json!({"polarization_channel": "outer"}));
    assert_eq!((si, si_outer), (2, 2));
    let (_, _, wide) = polarization_with("Ge", json!({"polarization_character": 0.5}));
    assert!(
        (wide / r_char - 2.).abs() < 1e-12,
        "{wide} against {r_char}"
    );
}

#[test]
fn the_narrow_polarization_character_is_a_table_of_the_sp_elements_of_groups_13_and_14() {
    // B, C, Al, Si, Ge and Sn take 0.18 of the reference radius, every other element 0.25.
    for (symbol, narrow) in [
        ("Si", true),
        ("Al", true),
        ("C", true),
        ("Sn", true),
        ("Ga", false),
        ("Pb", false),
        ("Cu", false),
        ("O", false),
    ] {
        let (_, _, default) = polarization_with(symbol, json!({}));
        let (_, _, general) = polarization_with(symbol, json!({"polarization_character": 0.25}));
        let ratio = default / general;
        let want = if narrow { 0.18 / 0.25 } else { 1. };
        assert!((ratio - want).abs() < 1e-12, "{symbol}: {ratio}");
    }
}

/// The `l` of the polarization shells of `symbol` at `energy_shift`, the default shell kind.
fn polarization_l(symbol: &str, energy_shift: serde_json::Value) -> Vec<usize> {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let data = read(&ctx, "pbe-sr", symbol);
    let (shells, _) =
        basis_recipe::species(&ctx, &data, &recipe(energy_shift, "auto", 6.)).unwrap();
    shells
        .iter()
        .filter(|shell| shell.polarization)
        .map(|shell| shell.l)
        .collect()
}

#[test]
fn an_unconfined_basis_polarizes_the_same_channel_as_a_confined_one() {
    // Cu has no valence p state: the first empty channel is p, confined or not (the unconfined
    // shell used to go to the f above the 3d). Si has no empty channel below its p, so the d
    // above it is the shell either way.
    assert_eq!(polarization_l("Cu", json!(0.1)), vec![1]);
    assert_eq!(polarization_l("Cu", json!(null)), vec![1]);
    assert_eq!(polarization_l("Si", json!(0.1)), vec![2]);
    assert_eq!(polarization_l("Si", json!(null)), vec![2]);
}

#[test]
fn a_second_semicore_zeta_adds_one_shell_to_each_semicore_state_and_the_default_is_two() {
    // Cu keeps its 3s and 3p as semicore states, two zetas each by default; `semicore_zetas: 1` asks for one.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let data = read(&ctx, "pbe-sr", "Cu");
    let build = |extra: serde_json::Value| {
        let mut asked = json!({"zetas": 2, "polarizations": 1, "cutoff": 6., "energy_shift": 0.1,
            "wall": [12.0, 0.6], "split_norm": 0.15, "tail_norms": [0.15, 0.31, 0.54],
            "polarization": "auto", "diffuse": null});
        for (key, value) in extra.as_object().unwrap() {
            asked[key] = value.clone();
        }
        basis_recipe::species(&ctx, &data, &Recipe::from_json(&asked, None).unwrap())
            .unwrap()
            .0
    };
    let default = build(json!({}));
    assert_eq!(
        format!("{default:?}"),
        format!("{:?}", build(json!({"semicore_zetas": 2})))
    );
    let one = build(json!({"semicore_zetas": 1}));
    assert_eq!(default.len(), one.len() + 2, "3s and 3p each lose a zeta");
    let mut asked = json!({"zetas": 2, "polarizations": 1, "cutoff": 6., "energy_shift": 0.1,
        "semicore_zetas": 0});
    asked["diffuse"] = json!(null);
    assert!(Recipe::from_json(&asked, None).is_err());
}
