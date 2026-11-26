//! The real `d`-shell molecules of the `pbe-sr` library that the hybrid + DFT+U tests share
//! (`molecular_hubbard_hybrid.rs`, `paw_forces_hubbard_hybrid.rs`): the bent H-Cu-H anion
//! (closed shell) and the neutral NiH (unrestricted). The library is `$MANDACARU_PAW_PATH`; a
//! missing one FAILS the test. Needs `paw_molecular_support` declared at the root of the test.
#![allow(dead_code)]
use mandacaru_math::Context;
use mandacaru_molecular::MolecularIntegrals;

/// The `hubbard_u` request text of one `d` shell of `symbol`.
pub fn shell_request(symbol: &str, form: &str, u: f64, j: f64) -> String {
    format!(r#"{{"{symbol}": {{"l": "d", "U": {u}, "J": {j}, "form": "{form}"}}}}"#)
}

/// A real `d` shell of the `pbe-sr` library: the molecule of `numbers` at `positions` (Bohr) with
/// the `hubbard_u` request text and its occupied count per spin: the neutral valence electrons
/// and `extra` more, an odd total putting the unpaired one in the first channel.
pub fn real_molecule(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    extra: usize,
    request: &str,
) -> (MolecularIntegrals, [usize; 2]) {
    use crate::paw_molecular_support::{analytic_shells, dataset, molecule_with};
    let mut arrays = mandacaru_molecular::paw::Arrays::new();
    let mut elements: Vec<u8> = Vec::new();
    for &z in numbers {
        if !elements.contains(&z) {
            elements.push(z);
        }
    }
    let symbol = |z: u8| match z {
        1 => "H",
        28 => "Ni",
        29 => "Cu",
        other => panic!("no fixture symbol for Z = {other}"),
    };
    let mut electrons = 0usize;
    let species: Vec<_> = elements
        .iter()
        .map(|&z| {
            let record = dataset::read(ctx, "pbe-sr", symbol(z));
            electrons += numbers.iter().filter(|&&n| n == z).count()
                * record.valence_charge.round() as usize;
            dataset::species(ctx, &mut arrays, &record)
        })
        .collect();
    let atoms: Vec<usize> = numbers
        .iter()
        .map(|z| elements.iter().position(|e| e == z).unwrap())
        .collect();
    let integrals = molecule_with(
        ctx,
        numbers,
        positions,
        17.,
        0.5,
        (species, atoms, arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
        &[("hubbard", serde_json::Value::String(request.to_string()))],
    );
    let total = electrons + extra;
    (integrals, [total.div_ceil(2), total / 2])
}

/// The bent H-Cu-H anion of `molecular_excited_forces.rs` (closed shell, `[11, 11]`).
pub fn copper_dihydride(ctx: &Context, request: &str) -> (MolecularIntegrals, [usize; 2]) {
    real_molecule(
        ctx,
        &[29, 1, 1],
        &[[8.5, 8.5, 7.6], [8.5, 8.5, 10.4], [10.9, 8.6, 6.3]],
        1,
        request,
    )
}

/// The neutral NiH of the 2026-11-22 probe (`[10, 9]`, unrestricted), Ni-H 2.70 Bohr.
pub fn nickel_hydride(ctx: &Context, request: &str) -> (MolecularIntegrals, [usize; 2]) {
    real_molecule(
        ctx,
        &[28, 1],
        &[[8.5, 8.5, 7.15], [8.5, 8.5, 9.85]],
        0,
        request,
    )
}
