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
use mandacaru_math::{derived::nyquist_wavevector, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{
    occupation::DEFAULT_WIDTH, paw::build, paw::Arrays, MeanField, MolecularIntegrals, ScfOptions,
};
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
/// The Fermi-Dirac width (Ha) the atom falls back to when the engine's default width does not settle.
const FALLBACK_WIDTH: f64 = 3.3e-4;
/// The Fermi-Dirac width (Ha) of the collinear stage of an open-shell spinor atom whose default
/// start does not converge. At the default width the stage settles in one real orbital of the open
/// d shell (or stops unconverged in a mixture of them), and the spinor stage then wanders on the
/// flat orientation of the shell against the grid axes without meeting 1e-9 (Fe_fr1 at 0.25 A:
/// 400 iterations, residual 1e-5 to 5e-4). A width that spreads the last electron over the
/// degenerate orbitals starts it from a nearly spherical shell: Fe_fr1 at 0.25 A converges in 32
/// iterations, to a state 0.9 mHa above the wandering one (which is a flat orientation family,
/// not a point). The wide start is not a better start in general (at 0.20 A it does not converge
/// where the default does), so it is a retry, not the first run.
const OPEN_SHELL_START_WIDTH: f64 = 3e-3;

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
    )
}

/// The Fermi-Dirac Kohn-Sham state of `integrals` with `particles` electrons per spin: collinear
/// for scalar datasets; for a spin-orbit dataset (a `-fr` file) the spinor state, started from the
/// moment of the unpaired electrons along z on the first atom (the metal of a hydride).
fn solve(
    integrals: &MolecularIntegrals,
    functional: &str,
    particles: [usize; 2],
    options: &ScfOptions,
    width: f64,
    start_width: f64,
) -> mandacaru_math::Result<MeanField> {
    if !integrals.has_spin_orbit() {
        return integrals.kohn_sham_smeared(
            functional,
            particles,
            particles[0] != particles[1],
            options,
            "fermi-dirac",
            width,
        );
    }
    let electrons = particles[0] + particles[1];
    let polarized = particles[0] - particles[1];
    if polarized == 0 {
        return integrals.spinor_kohn_sham_smeared(functional, electrons, width, options);
    }
    let mut moments = vec![[0.; 3]; integrals.geometry.numbers().len()];
    moments[0][2] = polarized as f64;
    integrals.spinor_kohn_sham_noncollinear_wide_start(
        functional,
        0,
        &moments,
        Some(electrons),
        (mandacaru_math::smearing::Smearing::FermiDirac, width),
        start_width,
        options,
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
    // The default Fermi width first. A neutral atom whose open shell is a near-degenerate d pair at
    // a fractional filling (Ni with 8.4 d electrons) rotates slowly inside that pair and does not
    // settle in 200 iterations at 1e-4 Ha (residual 2e-4 after 194), while the same state,
    // spin included, converges in about 150 at 3.3e-4 Ha with an energy on the curve of the
    // other spacings. Wider widths (1e-3, 3e-3) converge fast but move the energy by 11 and 25 mHa
    // (another ensemble), so the fallback stops at 3.3e-4. The spin is not at fault: the
    // 5-5 and 7-3 states lie 0.06 and 0.14 Ha above the 6-4 state.
    let run = |width: f64, options: &ScfOptions| {
        solve(
            integrals,
            functional,
            particles,
            options,
            width,
            DEFAULT_WIDTH,
        )
    };
    let mut result = run(DEFAULT_WIDTH, &options);
    if unpaired > 0
        && integrals.has_spin_orbit()
        && !matches!(&result, Ok(state) if state.converged)
    {
        // An open-shell spinor atom: the same width, from a nearly spherical start.
        result = solve(
            integrals,
            functional,
            particles,
            &options,
            DEFAULT_WIDTH,
            OPEN_SHELL_START_WIDTH,
        );
    }
    if matches!(&result, Ok(state) if !state.converged) {
        // The slow rotation still needs 150 to 230 iterations at the wider width (Ni, 0.25 A: 226).
        let longer = ScfOptions {
            max_iterations: 2 * options.max_iterations,
            ..options
        };
        result = run(FALLBACK_WIDTH, &longer);
    }
    match result {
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
    SPACINGS
        .iter()
        .map(|&h| atom_energy(ctx, dataset, functional, h))
        .collect()
}

/// The energy (Ha) of the neutral atom of `dataset` at the one grid spacing `spacing` Angstrom:
/// one element of [`atom_energies`], for a caller that stops at the first failure.
pub fn atom_energy(
    ctx: &Context,
    dataset: &PawDataset,
    functional: &str,
    spacing: f64,
) -> Result<f64, String> {
    let electrons = dataset.valence_charge.round() as usize;
    let polarized = unpaired(dataset).min(electrons);
    let polarized = if (electrons + polarized) % 2 == 0 {
        polarized
    } else {
        polarized + 1
    };
    let m = atom_integrals(ctx, dataset, spacing)?;
    kohn_sham(&m, functional, electrons, polarized)
}

/// The integrals of the neutral atom of `dataset` at `spacing` Angstrom (the probe of the atom
/// check: the state and the smearing are chosen by the caller).
pub fn atom_integrals(
    ctx: &Context,
    dataset: &PawDataset,
    spacing: f64,
) -> Result<MolecularIntegrals, String> {
    let c = CELL / 2.;
    molecule(
        ctx,
        &[dataset],
        &[0],
        &[dataset.atomic_number as u8],
        &[[c, c, c]],
        spacing,
    )
    .map_err(|e| e.to_string())
}

/// The hydride of `dataset` (the dimer of hydrogen, `hydrogen` being the same file) at the shortest
/// hydrogen bond of the element, at [`HYDRIDE_SPACING`].
pub fn hydride_energy(
    ctx: &Context,
    dataset: &PawDataset,
    hydrogen: &PawDataset,
    functional: &str,
) -> Result<f64, String> {
    match hydride_state(ctx, dataset, hydrogen, functional, 200)? {
        (state, _) if state.converged => Ok(state.electronic_energy),
        _ => Err("the SCF did not converge".into()),
    }
}

/// The integrals of the hydride of `dataset` (the dimer of hydrogen, `hydrogen` being the same
/// file) at the shortest hydrogen bond of the element, at [`HYDRIDE_SPACING`], and its valence
/// electron count.
pub fn hydride_integrals(
    ctx: &Context,
    dataset: &PawDataset,
    hydrogen: &PawDataset,
) -> Result<(MolecularIntegrals, usize), String> {
    let z = dataset.atomic_number;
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
    Ok((m, electrons))
}

/// The converged or unconverged state of the hydride of `dataset` (the dimer of hydrogen, `hydrogen` being the same file) at the shortest
/// hydrogen bond of the element, at [`HYDRIDE_SPACING`].
pub fn hydride_state(
    ctx: &Context,
    dataset: &PawDataset,
    hydrogen: &PawDataset,
    functional: &str,
    max_iterations: usize,
) -> Result<(MeanField, usize), String> {
    let (m, electrons) = hydride_integrals(ctx, dataset, hydrogen)?;
    let options = ScfOptions {
        tolerance: 1e-9,
        max_iterations,
        ..Default::default()
    };
    let run = |polarized: usize| -> Result<MeanField, String> {
        let alpha = (electrons + polarized) / 2;
        let particles = [alpha, electrons - alpha];
        solve(
            &m,
            functional,
            particles,
            &options,
            DEFAULT_WIDTH,
            DEFAULT_WIDTH,
        )
        .map_err(|e| e.to_string())
    };
    // The lowest spin the electron count allows first (a closed shell, or one unpaired electron).
    let first = run(electrons % 2)?;
    if first.converged {
        return Ok((first, electrons));
    }
    // A hydride whose atom is open-shell (a transition metal) has its ground state with the
    // atom's unpaired electrons parallel to the hydrogen's, not in a closed shell: the closed-shell
    // state of a partly filled degenerate d shell is an ensemble the grid splits by about the
    // Fermi width, which no iteration settles (V-H: 0.087 Ha above the quintet, not converged in
    // 300 iterations, while the quintet converges in 20). The high-spin state is tried next.
    let high = (unpaired(dataset) + unpaired(hydrogen)).min(electrons);
    let high = if (electrons + high) % 2 == 0 {
        high
    } else {
        high + 1
    };
    if high > electrons % 2 {
        let second = run(high)?;
        if second.converged {
            return Ok((second, electrons));
        }
    }
    Ok((first, electrons))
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
    let energies = atom_energies(ctx, dataset, functional);
    let reference_energies = reference.map(|r| atom_energies(ctx, r, functional));
    let hydride = hydride_energy(ctx, dataset, hydrogen, functional);
    engine_rows_from(&energies, reference_energies.as_deref(), &hydride)
}

/// [`engine_rows`] from the energies a caller already has: the atom of the file at the three
/// spacings, the atom of its reference file (when there is one) and the hydride. Nothing is
/// solved here, so a caller that printed the energies does not pay for them twice.
pub fn engine_rows_from(
    energies: &[Result<f64, String>],
    reference_energies: Option<&[Result<f64, String>]>,
    hydride: &Result<f64, String>,
) -> Vec<Row> {
    let mut rows = Vec::new();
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
    for (label, from) in [("0.25 to 0.15 A", 0), ("0.20 to 0.15 A", 1)] {
        let theirs = reference_energies.and_then(|e| drift(e, from, 2));
        rows.push(drift_row(label, drift(energies, from, 2), theirs));
    }
    let mut row = Row::at_most(
        "G15",
        "engine: the hydride (hydrogen dimer) converges at 0.20 A (failures)",
        hydride.is_err() as usize as f64,
        0.,
    );
    if let Err(message) = hydride {
        row.status = Status::Fail;
        row.detail = message.clone();
    }
    rows.push(row);
    rows
}
