//! G15: the engine check of a PAW-LCAO file. The file is read the way a calculation reads it: the
//! DZP basis of the record, Fourier-filtered at the Nyquist wave vector of the grid, and the
//! molecular Kohn-Sham engine of the file's functional. Three checks, none of them an atom-level
//! gate:
//!
//! * the neutral atom (spin-polarized where its ground state is, by Hund's rule over the open
//!   subshells of the reference configuration) converges at 0.25, 0.20 and 0.15 Angstrom;
//! * the energy drift of that atom between the spacings (0.25 to 0.15 and 0.20 to 0.15) is no larger
//!   than the drift of a reference file's atom (the v4 file), within [`DRIFT_FLOOR_EV`];
//! * the hydride (the dimer for hydrogen), at the element's shortest hydrogen bond, converges at 0.20.
//!
//! Evidence (2026-12-17, carbon and nitrogen of the hardening campaign): the files whose third
//! projector made the projector overlap matrix nearly singular were refused by the SCF of the atom
//! at every spacing ("Hermitian eigensolver did not reach the requested accuracy") though every
//! atom-level gate passed them; the files made with a zero norm deficit drifted two to three times
//! more than v4's on the grid; a neon file cured at 900 eV drifted 7.95 eV between 0.25 and 0.15
//! against 2.96 eV for v4.
use mandacaru_basis::filter::NYQUIST_FRACTION;
use mandacaru_math::{
    derived::nyquist_wavevector, storage::Precision, Context, Geometry, LengthUnit, SpatialGrid,
};
use mandacaru_molecular::{paw::build, paw::Arrays, MolecularIntegrals, ScfOptions};
use mandacaru_paw::{
    basis_recipe::{species, Recipe},
    diagnose::quality::bonds,
    record::PawDataset,
    validate::report::{Row, Status},
};
use serde_json::{json, Value};

/// The grid spacings (Angstrom) the atom is run at, coarsest first.
pub const SPACINGS: [f64; 3] = [0.25, 0.20, 0.15];
/// The spacing (Angstrom) of the hydride.
pub const HYDRIDE_SPACING: f64 = 0.20;
/// A drift smaller than this (eV) is the engine's resolution, not a finding: the drift of a file
/// may reach it whatever the reference file's.
pub const DRIFT_FLOOR_EV: f64 = 0.05;
/// The slack on the reference file's drift: a drift within 5 percent of it is the same drift (the
/// manganese `pbe` file drifted 0.3527 eV against v4's 0.3518 eV between 0.20 and 0.15 Angstrom).
pub const DRIFT_SLACK: f64 = 1.05;
const BOHR_PER_ANGSTROM: f64 = 1. / 0.529_177_210_903;
const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const CELL: f64 = 16.0;

/// The unpaired electrons of the neutral reference atom by Hund's rule, over the open subshells of
/// the record's configuration (an occupation strictly between empty and full).
pub fn unpaired(dataset: &PawDataset) -> usize {
    let mut total = 0.;
    for (&l, channel) in &dataset.channels {
        let capacity = 2. * (2. * l as f64 + 1.);
        let held: f64 = channel.occupations.data().iter().sum();
        if held > 1e-6 && held < capacity - 1e-6 {
            total += held.min(capacity - held);
        }
    }
    total.round() as usize
}

/// The molecule of `species` (one dataset per entry, `atoms` mapping each atom to one) at
/// `positions` (Bohr), on a grid of `spacing` Angstrom, with the DZP basis of each dataset.
fn molecule(
    ctx: &Context,
    datasets: &[&PawDataset],
    atoms: &[usize],
    numbers: &[u8],
    positions: &[[f64; 3]],
    spacing: f64,
) -> mandacaru_math::Result<MolecularIntegrals> {
    let step = spacing * BOHR_PER_ANGSTROM;
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions.to_vec(),
        [[CELL, 0., 0.], [0., CELL, 0.], [0., 0., CELL]],
        [false; 3],
        LengthUnit::Bohr,
    )?;
    let grid = SpatialGrid::from_geometry(&geometry, [step; 3], false, false)?;
    let cutoff = nyquist_wavevector(NYQUIST_FRACTION, step)?;
    let mut arrays = Arrays::new();
    let mut species_json = Vec::new();
    let mut basis_of = Vec::new();
    for (index, dataset) in datasets.iter().enumerate() {
        let parts = dataset.parts(ctx)?;
        let prefix = format!("s{index}.");
        for (name, values) in &parts.tables {
            arrays.insert(format!("{prefix}{name}"), ctx.copy_slice(values)?);
        }
        species_json.push(json!({"record": parts.text, "tables": prefix}));
        let (shells, _) = species(ctx, dataset, &Recipe::new(2, 1, Some(cutoff)))?;
        let mut tables = Vec::new();
        for (k, shell) in shells.iter().enumerate() {
            let (rk, vk) = (format!("b{index}.{k}.r"), format!("b{index}.{k}.v"));
            arrays.insert(rk.clone(), ctx.copy_slice(&shell.r)?);
            arrays.insert(vk.clone(), ctx.copy_slice(&shell.values)?);
            tables.push((shell.l, rk, vk));
        }
        basis_of.push(tables);
    }
    let mut basis = Vec::new();
    for (atom, &s) in atoms.iter().enumerate() {
        for (l, r, v) in &basis_of[s] {
            for m in -(*l as i32)..=*l as i32 {
                basis.push(json!({"atom": atom, "l": l, "m": m, "r": Value::String(r.clone()), "values": Value::String(v.clone())}));
            }
        }
    }
    let metadata = json!({
        "format": "molecular-paw-input", "version": 1, "length_unit": "bohr", "energy_unit": "Ha",
        "projector_basis": "raw", "atoms": atoms, "species": species_json, "basis": basis,
    });
    build(
        ctx,
        geometry,
        grid,
        &metadata.to_string(),
        arrays,
        "spectral",
        1e-12,
        Precision::Float64,
    )
}

/// The Kohn-Sham energy (Ha) of `integrals` with `electrons` valence electrons, the unpaired ones
/// polarized, in the functional of the file; an error if the SCF fails or does not converge.
fn kohn_sham(
    integrals: &MolecularIntegrals,
    functional: &str,
    electrons: usize,
    unpaired: usize,
) -> Result<f64, String> {
    let alpha = (electrons + unpaired) / 2;
    let particles = [alpha, electrons - alpha];
    let options = ScfOptions {
        tolerance: 1e-9,
        max_iterations: 200,
        ..Default::default()
    };
    match integrals.kohn_sham(
        functional,
        particles,
        particles[0] != particles[1],
        &options,
    ) {
        Ok(state) if state.converged => Ok(state.electronic_energy),
        Ok(_) => Err("the SCF did not converge".into()),
        Err(error) => Err(error.to_string()),
    }
}

/// The energies (Ha) of the neutral atom of `dataset` at each of [`SPACINGS`]: `Err(message)` at a
/// spacing where the engine fails.
pub fn atom_energies(
    ctx: &Context,
    dataset: &PawDataset,
    functional: &str,
) -> Vec<Result<f64, String>> {
    let z = dataset.atomic_number as u8;
    let electrons = dataset.valence_charge.round() as usize;
    let polarized = unpaired(dataset).min(electrons);
    let polarized = if (electrons + polarized) % 2 == 0 {
        polarized
    } else {
        polarized + 1
    };
    SPACINGS
        .iter()
        .map(|&h| {
            let c = CELL / 2.;
            let m = molecule(ctx, &[dataset], &[0], &[z], &[[c, c, c]], h)
                .map_err(|e| e.to_string())?;
            kohn_sham(&m, functional, electrons, polarized)
        })
        .collect()
}

/// The hydride of `dataset` (the dimer of hydrogen, `hydrogen` being the same file) at the shortest
/// hydrogen bond of the element, at [`HYDRIDE_SPACING`].
pub fn hydride_energy(
    ctx: &Context,
    dataset: &PawDataset,
    hydrogen: &PawDataset,
    functional: &str,
) -> Result<f64, String> {
    let z = dataset.atomic_number as u32;
    let bond = bonds(z)
        .first()
        .map(|b| b.1)
        .ok_or("no hydrogen bond is known for this element")?;
    let bond = if z == 1 {
        0.741 * BOHR_PER_ANGSTROM
    } else {
        bond
    };
    let electrons =
        dataset.valence_charge.round() as usize + hydrogen.valence_charge.round() as usize;
    let polarized = electrons % 2;
    let c = CELL / 2.;
    let positions = [[c, c, c - 0.5 * bond], [c, c, c + 0.5 * bond]];
    let m = molecule(
        ctx,
        &[dataset, hydrogen],
        &[0, 1],
        &[z as u8, 1],
        &positions,
        HYDRIDE_SPACING,
    )
    .map_err(|e| e.to_string())?;
    kohn_sham(&m, functional, electrons, polarized)
}

fn drift(energies: &[Result<f64, String>], from: usize, to: usize) -> Option<f64> {
    match (&energies[from], &energies[to]) {
        (Ok(a), Ok(b)) => Some((a - b) * HARTREE_TO_EV),
        _ => None,
    }
}

/// The row of one drift: `own` and `reference` are energy differences (eV) of the atom between two
/// spacings. Gated against the reference's (at most its modulus times [`DRIFT_SLACK`], never below [`DRIFT_FLOOR_EV`])
/// when there is a reference, else reported; unevaluated when the atom did not converge.
pub fn drift_row(label: &str, own: Option<f64>, reference: Option<f64>) -> Row {
    let check = format!("engine: |atom energy drift {label}| (eV)");
    let Some(own) = own else {
        return Row::unevaluated("G15", check, "the atom did not converge at both spacings");
    };
    match reference {
        Some(theirs) => {
            let limit = (DRIFT_SLACK * theirs.abs()).max(DRIFT_FLOOR_EV);
            Row::at_most("G15", check, own.abs(), limit).with_detail(format!(
                "reference file {:.3} eV, slack {DRIFT_SLACK}, floor {DRIFT_FLOOR_EV} eV",
                theirs.abs()
            ))
        }
        None => Row::measured("G15", check, own.abs(), "no reference file; reported"),
    }
}

/// The G15 rows of `dataset` in the functional `functional` (`"pbe"`, `"lda"`), against `reference`
/// (the v4 file of the same element, when there is one: the drift rows are then gated, else only
/// reported) and the hydrogen file of the same set for the hydride.
pub fn engine_rows(
    ctx: &Context,
    dataset: &PawDataset,
    reference: Option<&PawDataset>,
    hydrogen: &PawDataset,
    functional: &str,
) -> Vec<Row> {
    let mut rows = Vec::new();
    let energies = atom_energies(ctx, dataset, functional);
    let failures: Vec<String> = energies
        .iter()
        .zip(SPACINGS)
        .filter_map(|(e, h)| e.as_ref().err().map(|m| format!("{h} A: {m}")))
        .collect();
    let mut converge = Row::at_most(
        "G15",
        "engine: the neutral atom converges at 0.25, 0.20 and 0.15 A (spacings failed)",
        failures.len() as f64,
        0.,
    );
    if !failures.is_empty() {
        converge.status = Status::Fail;
        converge.detail = failures.join("; ");
    }
    rows.push(converge);
    let reference_energies = reference.map(|r| atom_energies(ctx, r, functional));
    for (label, from) in [("0.25 to 0.15 A", 0), ("0.20 to 0.15 A", 1)] {
        let theirs = reference_energies.as_ref().and_then(|e| drift(e, from, 2));
        rows.push(drift_row(label, drift(&energies, from, 2), theirs));
    }
    let hydride = hydride_energy(ctx, dataset, hydrogen, functional);
    let mut row = Row::at_most(
        "G15",
        "engine: the hydride (hydrogen dimer) converges at 0.20 A (failures)",
        hydride.is_err() as usize as f64,
        0.,
    );
    if let Err(message) = hydride {
        row.status = Status::Fail;
        row.detail = message;
    }
    rows.push(row);
    rows
}
