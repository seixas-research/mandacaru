//! A dataset of the shipped library as the species JSON of the molecular PAW
//! input: the same fields the Python adapter (`integrations/paw_molecular.py`)
//! collects, read here through `paw::record`.
use super::table;
use mandacaru_math::Context;
use mandacaru_molecular::paw::Arrays;
use mandacaru_paw::record::PawDataset;
use serde_json::{json, Value};
use std::path::Path;

/// The library file `<MANDACARU_PAW_PATH>/<set>/<element>.parquet`; a missing
/// library or file FAILS the test, it never skips (the `paw_record*` rule).
pub fn read(ctx: &Context, set: &str, element: &str) -> PawDataset {
    let root = std::env::var("MANDACARU_PAW_PATH")
        .ok()
        .filter(|path| !path.trim().is_empty())
        .expect("MANDACARU_PAW_PATH is not set: point it at the mandacaru-paw checkout");
    let path = Path::new(&root)
        .join(set)
        .join(format!("{element}.parquet"));
    PawDataset::read(ctx, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The particles `[alpha, beta]` of the neutral closed-shell molecule of `symbols`: the valence
/// charge of every atom, summed from the dataset records of `set`. `particles` counts VALENCE
/// electrons per spin on the PAW route, not the nuclear charge (neutral water is `[4, 4]`, O
/// keeping 6 and H 1). The sum is checked against the `expected` literal, so that a changed
/// dataset valence or a mistyped formula fails by name.
pub fn neutral(ctx: &Context, set: &str, symbols: &[&str], expected: [usize; 2]) -> [usize; 2] {
    let valence: f64 = symbols
        .iter()
        .map(|symbol| read(ctx, set, symbol).valence_charge)
        .sum();
    let electrons = valence.round() as usize;
    assert!(
        (valence - electrons as f64).abs() < 1e-9 && electrons % 2 == 0,
        "valence charge {valence} is not a closed-shell electron count"
    );
    let particles = [electrons / 2; 2];
    assert_eq!(particles, expected, "{symbols:?} on {set}");
    particles
}

/// The species JSON of `dataset`; its tables are inserted into `arrays`.
pub fn species(ctx: &Context, arrays: &mut Arrays, dataset: &PawDataset) -> Value {
    let flat = |rows: &[mandacaru_math::Buffer<f64>]| -> Vec<f64> {
        rows.iter()
            .flat_map(|row| row.as_slice().iter().copied())
            .collect()
    };
    let channels: Vec<Value> = dataset
        .channels
        .iter()
        .map(|(l, channel)| {
            let wavevectors: Vec<Value> = channel
                .wavevectors
                .iter()
                .map(|q| table(ctx, arrays, q.data()))
                .collect();
            let coefficients: Vec<Value> = channel
                .wave_coefficients
                .iter()
                .map(|c| table(ctx, arrays, c.data()))
                .collect();
            json!({
                "l": l,
                "principal_n": channel.n,
                "radius": channel.r_cut,
                "occupations": channel.occupations.data(),
                "ae": table(ctx, arrays, &flat(&channel.ae_waves)),
                "projectors": table(ctx, arrays, &flat(&channel.projectors)),
                "raw_projectors": table(ctx, arrays, &flat(&channel.raw_projectors)),
                "coupling": table(ctx, arrays, channel.coupling.data()),
                "overlap": table(ctx, arrays, channel.overlap_correction.data()),
                "vanderbilt": table(ctx, arrays, channel.vanderbilt.data()),
                "wavevectors": wavevectors,
                "wave_coefficients": coefficients,
            })
        })
        .collect();
    let n = dataset.r.as_slice().len();
    let xc_core = if dataset.nlcc.applied {
        dataset.smooth_core_density.as_slice().to_vec()
    } else {
        vec![0.; n]
    };
    // The record's core states (`u = r R` of every closed core subshell), as the Python adapter
    // hands them over inside the record.
    let core_states: Option<Vec<Value>> = dataset.core_states.as_ref().map(|states| {
        states
            .iter()
            .map(|s| {
                json!({
                    "n": s.n,
                    "l": s.l,
                    "occupation": s.occupation,
                    "orbital": table(ctx, arrays, s.orbital.as_slice()),
                })
            })
            .collect()
    });
    let mut species = json!({
        "atomic_number": dataset.atomic_number,
        "spin_orbit": false,
        "frozen_subshells": dataset.frozen_subshells,
        "semicore_subshells": dataset.semicore_subshells,
        "r": table(ctx, arrays, dataset.r.as_slice()),
        "ionic": table(ctx, arrays, dataset.v_local.as_slice()),
        "core": table(ctx, arrays, dataset.core_density.as_slice()),
        "valence": table(ctx, arrays, dataset.valence_density.as_slice()),
        "xc_core": table(ctx, arrays, &xc_core),
        "charge": dataset.valence_charge,
        "local_radius": dataset.r_cut_local,
        "compensation_radius": dataset.compensation_radius,
        "functional": dataset.xc,
        "one_center_energy": dataset.one_center_energy,
        "relativistic_exchange": dataset.relativistic_exchange,
        "channels": channels,
    });
    if let Some(states) = core_states {
        species["core_states"] = Value::Array(states);
    }
    species
}

/// The species of `dataset` as its record, the form the Python adapter sends (`{"record",
/// "tables"}`): the payload text, and its radial tables among `arrays` under `prefix`. Unlike
/// [`species`] it carries the whole record, so the engine can derive from it what a calculation's
/// functional needs of the spheres (`mandacaru_paw::meta_sphere`).
pub fn record_species(
    ctx: &Context,
    arrays: &mut Arrays,
    dataset: &PawDataset,
    prefix: &str,
) -> Value {
    let parts = dataset.parts(ctx).unwrap();
    for (name, values) in &parts.tables {
        arrays.insert(format!("{prefix}{name}"), ctx.copy_slice(values).unwrap());
    }
    json!({"record": parts.text, "tables": prefix})
}
