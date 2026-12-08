//! The `setup` block of a crystal snapshot is reserved from the `Context` before it is allocated:
//! a counting allocator measures the heap `Description::parse` and `PointGroup::parse` really take
//! on a reduced-mesh snapshot that carries a block and compares it with the reservation, and a
//! `Context` too small for the block refuses it having allocated next to nothing (the control: a
//! parse that allocated first and reserved after would have taken the tables before it failed).
//! One test only: the counters are per thread, and a second test would make the baseline depend
//! on the harness. Needs `MANDACARU_PAW_PATH` for the snapshot's dataset paths only through the
//! support module.
use crate::alloc_harness;
use crate::periodic_response_support;

use mandacaru_math::{Context, Error};
use mandacaru_periodic::{description::Description, point_group::PointGroup, Crystal};
use nalgebra::Matrix3;
use periodic_response_support::Pair;

/// Runs `work`, returning its value, the peak heap it added and the heap it left alive.
fn measured<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    let (out, peak, _, left) = alloc_harness::measured_thread(work);
    (out, peak, left)
}

#[test]
fn the_setup_block_is_reserved_before_it_is_allocated_and_the_reservation_covers_it() {
    let _gate = alloc_harness::gate();
    let root = Pair::reduced("si110");
    let loader = Context::new(Some(1), 1 << 30).unwrap();
    let crystal = Crystal::from_json(&loader, &root.to_string()).unwrap();
    assert!(
        crystal.description.is_some(),
        "the snapshot carries a block"
    );
    let shape = crystal.grid.index.shape();
    let cell = Matrix3::from_fn(|i, j| shape[j] as f64 * crystal.grid.step[(i, j)]);
    let parse = |ctx: &Context| {
        Description::parse(
            ctx,
            &root,
            crystal.m,
            crystal.p,
            &cell,
            shape,
            &crystal.permutations,
        )
    };

    // The description of a block with its operations, against its reservation.
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (description, peak, left) = measured(|| parse(&ctx).unwrap());
    let (reserved, held) = (ctx.memory_peak(), ctx.memory_used());
    println!(
        "setup description: {peak} bytes at the peak, {left} left; reserved {reserved} at the peak, {held} held"
    );
    assert!(
        description.point_group.is_some() && description.point_group.as_ref().unwrap().len() >= 2
    );
    assert!(
        peak <= reserved,
        "the parse took {peak}, {reserved} were reserved"
    );
    assert!(
        left <= held,
        "the description keeps {left}, {held} are held"
    );
    // The reservation is a bound, not a tight fit, and not vacuous either.
    assert!(
        3 * peak >= reserved,
        "{peak} of {reserved} reserved bytes were used"
    );
    assert!(3 * left >= held, "{left} of {held} held bytes are alive");
    drop(description);
    assert_eq!(ctx.memory_used(), 0);

    // The control: a Context that cannot hold the block refuses it before allocating any of it.
    let small = Context::new(Some(1), held / 2).unwrap();
    let (refused, early, _) = measured(|| parse(&small));
    assert!(
        matches!(refused, Err(Error::Budget { .. })),
        "a too small budget must be a budget error, not {:?}",
        refused.as_ref().err()
    );
    println!(
        "refused by a budget of {} bytes after {early} bytes of heap",
        held / 2
    );
    assert_eq!(
        early, 0,
        "the refused parse allocated {early} bytes, the description is {left}"
    );

    // The recipe the setup was made from (the basis size, the moments, the element recipes) is
    // held by the description too, and reserved with it: the same block with element recipes
    // holds more, and what it holds more is inside what it reserves more.
    assert!(
        root["setup"]["recipe"].is_object(),
        "the snapshot carries a recipe"
    );
    let mut with = root.clone();
    with["setup"]["recipe"]["recipes"] = serde_json::json!({
        "Si": {
            "zetas": 2,
            "polarizations": 1,
            "cutoff": "auto",
            "note": "x".repeat(300),
            "list": [1, 2, 3, [4, 5], {"a": "b"}],
        },
        "Ge": {"zetas": 1},
    });
    let parse_with = |ctx: &Context| {
        Description::parse(
            ctx,
            &with,
            crystal.m,
            crystal.p,
            &cell,
            shape,
            &crystal.permutations,
        )
    };
    let ctx_with = Context::new(Some(1), 512 << 20).unwrap();
    let (described, peak_with, left_with) = measured(|| parse_with(&ctx_with).unwrap());
    let (reserved_with, held_with) = (ctx_with.memory_peak(), ctx_with.memory_used());
    println!(
        "with element recipes: {peak_with} bytes at the peak, {left_with} left; reserved \
         {reserved_with} at the peak, {held_with} held"
    );
    assert!(described.recipe.as_ref().unwrap().recipes.is_some());
    assert!(held_with > held && left_with > left);
    assert!(
        peak_with <= reserved_with,
        "the parse took {peak_with}, {reserved_with} were reserved"
    );
    assert!(
        left_with - left <= held_with - held,
        "the recipes keep {}, {} more are held",
        left_with - left,
        held_with - held
    );
    drop(described);
    let small = Context::new(Some(1), held_with / 2).unwrap();
    let (refused, early, _) = measured(|| parse_with(&small));
    assert!(
        matches!(refused, Err(Error::Budget { .. })),
        "{:?}",
        refused.err()
    );
    assert_eq!(early, 0, "{early} bytes allocated before the refusal");
    // More element recipes than atoms is no setup's: refused by name before anything is copied.
    let atoms = root["sites"]["centers"].as_array().unwrap().len();
    let many: serde_json::Map<String, serde_json::Value> = (0..=atoms)
        .map(|i| (format!("E{i}"), serde_json::json!({"zetas": 1})))
        .collect();
    let mut crowded = root.clone();
    crowded["setup"]["recipe"]["recipes"] = serde_json::Value::Object(many);
    let refused = Description::parse(
        &ctx_with,
        &crowded,
        crystal.m,
        crystal.p,
        &cell,
        shape,
        &crystal.permutations,
    );
    assert!(
        matches!(&refused, Err(Error::Invalid(message)) if message.contains("recipe lists")),
        "{:?}",
        refused.err()
    );
    assert_eq!(ctx_with.memory_used(), 0);

    // The same for the operations alone.
    let operations = &root["setup"]["operations"];
    let centers = &description_centers(&root);
    let group = |ctx: &Context| {
        PointGroup::parse(
            ctx,
            operations,
            &cell,
            centers,
            shape,
            &crystal.permutations,
        )
    };
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (g, peak, _) = measured(|| group(&ctx).unwrap());
    let reserved = ctx.memory_peak();
    println!("point group: {peak} bytes at the peak, {reserved} reserved");
    assert!(
        peak <= reserved,
        "the group took {peak}, {reserved} were reserved"
    );
    assert!(3 * peak >= reserved);
    let small = Context::new(Some(1), reserved / 2).unwrap();
    let (refused, early, _) = measured(|| group(&small));
    assert!(
        matches!(refused, Err(Error::Budget { .. })),
        "{:?}",
        refused.err()
    );
    assert_eq!(
        early, 0,
        "{early} bytes allocated before the refusal (the group is {peak})"
    );
    drop(g);
}

fn description_centers(root: &serde_json::Value) -> Vec<[f64; 3]> {
    root["sites"]["centers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let c = c.as_array().unwrap();
            [
                c[0].as_f64().unwrap(),
                c[1].as_f64().unwrap(),
                c[2].as_f64().unwrap(),
            ]
        })
        .collect()
}
