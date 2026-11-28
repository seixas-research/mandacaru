//! Analytic PAW-LCAO forces on molecules whose basis carries diffuse shells
//! (DF-1): the production DZP recipe (`paw::basis_recipe`)
//! with the default diffuse recipe of
//! `basis={"name": "PAW-LCAO", "size": "DZP", "diffuse": True}` (the shells present, one per
//! channel, rms 2.5 times the free-atom valence rms, `cutoff_norm` 1e-4).
//!
//! References: the retired fixed-density Richardson difference (`fixed_density_derivative`) and
//! reconverged total energies on the same grid (`at_geometry` keeps the base grid, so the net
//! force is the egg-box ripple of that grid and is reported, not gated). Most cells cut the
//! diffuse tails on purpose (the policy is a warning, DF-3): the force must still be the
//! derivative of the energy of the cut basis. The library is `$MANDACARU_PAW_PATH`; a missing
//! one FAILS the test.
use crate::paw_forces_support;
use crate::paw_molecular_support;

use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{paw::build, paw::Arrays, MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_paw::{basis_recipe, basis_recipe::Recipe};
use mandacaru_quantum::ModelProblem;
use paw_forces_support::moved;
use paw_molecular_support::{dataset, table};
use serde_json::json;

const TO_EV: f64 = 27.211386245988 / 0.529177210903;
const WATER: [[f64; 3]; 3] = [
    [0.11, 0.07, 0.12],
    [1.55, 0.04, -0.93],
    [-1.43, -0.05, -0.97],
];
const H2: [[f64; 3]; 2] = [[0.03, -0.02, -0.70], [0.12, 0.07, 0.71]];

/// The DZP recipe of the calculator, with the default diffuse shells or none (unfiltered).
fn recipe(diffuse: bool) -> Recipe {
    recipe_filtered(diffuse, None)
}

/// [`recipe`] Fourier-filtered at `cutoff` (Bohr^-1), as the production basis is.
fn recipe_filtered(diffuse: bool, cutoff: Option<f64>) -> Recipe {
    let shells = if diffuse {
        json!({"shells": null, "count": 1, "ratio": 3.5f64.sqrt(), "cutoff_norm": 1e-4,
               "rms_ratio": 2.5, "rms_radius": null})
    } else {
        serde_json::Value::Null
    };
    Recipe::from_json(
        &json!({"zetas": 2, "polarizations": 1, "cutoff": cutoff, "energy_shift": 0.1,
                "wall": [12.0, 0.6], "split_norm": 0.15, "tail_norms": [0.15, 0.31, 0.54],
                "polarization": "gaussian", "diffuse": shells}),
        None,
    )
    .unwrap()
}

/// A molecule (positions in Bohr, centered in a cubic `cell` in Bohr) on a grid of `spacing`
/// Bohr, with the DZP basis (+ diffuse); returns the integrals and the number of diffuse
/// functions.
fn molecule(
    ctx: &Context,
    set: &str,
    symbols: &[&str],
    numbers: &[u8],
    positions: &[[f64; 3]],
    cell: f64,
    spacing: f64,
    diffuse: bool,
) -> (MolecularIntegrals, usize) {
    molecule_in(
        ctx,
        set,
        symbols,
        numbers,
        positions,
        [cell; 3],
        spacing,
        &recipe(diffuse),
    )
}

/// [`molecule`] in a box of `cell` Bohr per axis, with the basis of `recipe`.
fn molecule_in(
    ctx: &Context,
    set: &str,
    symbols: &[&str],
    numbers: &[u8],
    positions: &[[f64; 3]],
    cell: [f64; 3],
    spacing: f64,
    recipe: &Recipe,
) -> (MolecularIntegrals, usize) {
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    let mut atoms = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    let mut shells_of = Vec::new();
    for symbol in symbols {
        let index = seen.iter().position(|s| s == symbol).unwrap_or_else(|| {
            let data = dataset::read(ctx, set, symbol);
            species.push(dataset::species(ctx, &mut arrays, &data));
            let (shells, _) = basis_recipe::species(ctx, &data, recipe).unwrap();
            shells_of.push(shells);
            seen.push(symbol);
            seen.len() - 1
        });
        atoms.push(index);
    }
    let mut basis = Vec::new();
    let mut n_diffuse = 0;
    for (atom, &kind) in atoms.iter().enumerate() {
        for shell in &shells_of[kind] {
            let r = table(ctx, &mut arrays, &shell.r);
            let values = table(ctx, &mut arrays, &shell.values);
            for m in -(shell.l as i32)..=shell.l as i32 {
                n_diffuse += usize::from(shell.diffuse);
                basis.push(
                    json!({"atom": atom, "l": shell.l, "m": m, "r": r, "values": values,
                                  "diffuse": shell.diffuse}),
                );
            }
        }
    }
    let centroid: Vec<f64> = (0..3)
        .map(|a| positions.iter().map(|p| p[a]).sum::<f64>() / positions.len() as f64)
        .collect();
    let placed: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| std::array::from_fn(|a| p[a] - centroid[a] + 0.5 * cell[a]))
        .collect();
    let geometry = Geometry::new(
        numbers.to_vec(),
        placed,
        [[cell[0], 0., 0.], [0., cell[1], 0.], [0., 0., cell[2]]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [spacing; 3], false, false).unwrap();
    let metadata = json!({
        "format": "molecular-paw-input", "version": 1, "length_unit": "bohr", "energy_unit": "Ha",
        "projector_basis": "raw", "atoms": atoms, "species": species, "basis": basis,
    });
    let integrals = build(
        ctx,
        geometry,
        grid,
        &metadata.to_string(),
        arrays,
        "spectral",
        1e-12,
        Precision::Float64,
    )
    .unwrap();
    (integrals, n_diffuse)
}

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        max_iterations: 600,
        ..Default::default()
    }
}

fn solve(integrals: &MolecularIntegrals, method: Method, particles: [usize; 2]) -> MeanField {
    let state = match method {
        Method::Hf(kind) => integrals.mean_field(kind, particles, &options()).unwrap(),
        Method::Ks(name) => integrals
            .kohn_sham(name, particles, particles[0] != particles[1], &options())
            .unwrap(),
    };
    assert!(state.converged, "SCF did not converge");
    state
}

// ---------------------------------------------------------------------------------------------
// DF-0 baseline (`dev_plan/ROADMAP_PLAN.md` RD1.1): the analytic force against central
// differences of the reconverged energy, with and without diffuse shells, in a cell that holds
// the tails (15.4 A) and one that cuts them (9.0 A), on a fixed grid of 0.35 A. These are
// measurements, not gates: they print a table (`--nocapture`) and assert only that every run
// converged. The bond of each molecule is tilted, forces are raw (no translation projection).
// ---------------------------------------------------------------------------------------------

const DF0_SPACING: f64 = 0.35 / BOHR_TO_ANGSTROM;
const BOHR_TO_ANGSTROM: f64 = 0.529177210903;

// ---------------------------------------------------------------------------------------------
// DF-2 (RD1.3): the tail of a diffuse shell where a grid node crosses its end.
//
// The energy is a sum over grid nodes of terms in `chi(|x_n - R|)`. A node that crosses the radius
// where a shell stops moves one term through a point where the tabulated `chi` stops, so a step in
// `chi` or `chi'` there would be a step in `E` or in `dE/dz`. The quasi-Gaussian is C^1 at `r_cut`
// (`basis/pao.rs`), and the spline of its table is C^2, so only `d2E/dz2` may move. The scan
// measures it: H2 on a thin box (a few nodes across, so that few nodes lie on the sphere of a
// shell), atom 1 moved along z in 0.2 mA steps on the fixed grid, the geometry chosen by a census
// of every node/sphere crossing so that exactly one diffuse crossing falls in the window and no
// other function ends within a gap of it.
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// DF-4 (RD1.5): the force against the conditioning of the overlap.
//
// H2 with diffuse shells at 0.5-0.9 A, where the shells of the two atoms overlap most. For each
// bond: `s_min` (`MolecularIntegrals::overlap_min`, the smallest eigenvalue of the PAW overlap
// that the Lowdin frame inverts), the analytic force of the state at the default SCF tolerance
// (1e-9) and at 1e-12, and the central difference of the reconverged energy (1e-12). The error
// is in Ha/Bohr: D-DF4 refuses forces below the `s_min` at which it exceeds 1e-6 Ha/Bohr.
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// RD1.6 (DF-5): the analytic force of an H2 ADAPT-VQE state with diffuse shells and an MP2 active
// space, on the DF-0 geometry (tilted bond, grid 0.35 A). The reference is the central difference
// of the RECONVERGED energy (displaced SCF, MP2 selection, ADAPT solved afresh), which is
// invariant under the mixing of near-degenerate orbitals that the finite-difference oracle of
// `variational_forces_support` (RDMs held fixed, orbitals followed by assignment) cannot follow.
// ---------------------------------------------------------------------------------------------

/// The ADAPT-VQE energy of `spec` ("full" is the full space) at the displaced integrals `x`, on
/// the branch of `state`, and whether the displaced SCF stayed on it.
fn reconverged_adapt_energy(
    x: &MolecularIntegrals,
    state: &MeanField,
    spec: &str,
    adapt: &mandacaru_quantum::SolveOptions,
) -> (f64, bool) {
    let moved_state = x.continue_mean_field(state, &options()).unwrap();
    if !moved_state.converged {
        return (f64::NAN, false);
    }
    let model = if spec == "full" {
        moved_state.model(x).unwrap()
    } else {
        std::sync::Arc::new(moved_state.active_model(x, spec).unwrap())
    };
    let problem = model
        .problem(&x.context, "jordan_wigner", true, false, true)
        .unwrap();
    (problem.solve(adapt, None).unwrap().energy, true)
}

/// The size limits of an RD1.6 case: the `Context` budget (MB, a reservation cap, not the resident
/// set; the full space of the measurement needs more than the default) and the finite-difference step.
#[derive(Clone, Copy)]
struct ForceCaseLimits {
    budget_mb: usize,
    /// The coarsest step (A) of the reconverged difference; the finer one is half of it.
    step_a: f64,
}

const DEFAULT_FORCE_CASE_LIMITS: ForceCaseLimits = ForceCaseLimits {
    budget_mb: 1536,
    step_a: 0.0025,
};

/// The analytic force of the ADAPT-VQE state of `spec` on diffuse H2 in a cell of `cell_a` A, or
/// the refusal by name; optionally against the reconverged difference over
/// `reconverged_components`.
fn diffuse_h2_force_case(
    spec: &str,
    cell_a: f64,
    reconverged_components: &[(usize, usize)],
    limits: ForceCaseLimits,
) -> Result<ForceCase, String> {
    use mandacaru_quantum::{lagrangian::Ansatz, response, SolveOptions};
    let ctx = Context::new(Some(3), limits.budget_mb << 20).unwrap();
    let result = {
        let (base, _) = molecule(
            &ctx,
            "lda-sr",
            &["H", "H"],
            &[1, 1],
            &H2,
            cell_a / BOHR_TO_ANGSTROM,
            DF0_SPACING,
            true,
        );
        let state = solve(&base, Method::Hf("rhf"), [1, 1]);
        let adapt = SolveOptions {
            adapt: true,
            gradient_tolerance: Some(1e-9),
            ..Default::default()
        };
        // The model, its problem and the state vector are freed before the reconverged
        // differences, which build the same objects at each displaced geometry.
        let gradient = {
            let model = if spec == "full" {
                state.model(&base).unwrap()
            } else {
                std::sync::Arc::new(
                    state
                        .active_model(&base, spec)
                        .map_err(|error| format!("selection: {error}"))?,
                )
            };
            if let Some(rotation) = &model.orbital_rotation {
                let n = &rotation.occupations;
                let shown: Vec<String> = n
                    .iter()
                    .skip(1)
                    .take(8)
                    .map(|n| format!("{n:.6e}"))
                    .collect();
                let last = *model.orbital_indices.last().unwrap();
                println!(
                    "  occupations 1..9: {}; active {:?}; cut gap {:.3e}",
                    shown.join(" "),
                    model.orbital_indices,
                    n[last] - n[last + 1]
                );
            }
            let problem = model
                .problem(&ctx, "jordan_wigner", true, false, true)
                .unwrap();
            let solved = problem.solve(&adapt, None).unwrap();
            println!(
                "  ADAPT: {} operators, E = {:.10} Ha",
                solved.indices.len(),
                solved.energy
            );
            let prepared = problem
                .prepare_state(&solved.indices, &solved.parameters, true)
                .unwrap();
            let psi = prepared.complex128().unwrap();
            let ansatz = Ansatz {
                indices: &solved.indices,
                parameters: &solved.parameters,
                product_form: true,
            };
            let analytic = response::gradient(
                &base,
                &state,
                &model,
                &problem,
                psi,
                &response::Options {
                    ansatz: Some(ansatz),
                    ..Default::default()
                },
            )
            .map_err(|error| format!("force: {error}"))?;
            println!(
                "  stationarity {:.2e}, CPHF {:.2e}",
                analytic.reference_stationarity, analytic.cphf_residual
            );
            let gradient = analytic.gradient.as_slice().to_vec();
            println!(
                "  x-y asymmetry of the force {:.3e} eV/A",
                (gradient[0] - gradient[1]).abs() * TO_EV
            );
            gradient
        };
        let reconverged = (!reconverged_components.is_empty()).then(|| {
            let h = limits.step_a / BOHR_TO_ANGSTROM;
            let mut worst = 0f64;
            for &(atom, axis) in reconverged_components {
                let k = 3 * atom + axis;
                let at = |delta: f64| {
                    let x = base.at_geometry(moved(&base, atom, axis, delta)).unwrap();
                    let (energy, on_branch) = reconverged_adapt_energy(&x, &state, spec, &adapt);
                    assert!(on_branch, "a displaced SCF left the base branch");
                    energy
                };
                let coarse = (at(h) - at(-h)) / (2. * h);
                let fine = (at(0.5 * h) - at(-0.5 * h)) / h;
                let miss = (gradient[k] - (4. * fine - coarse) / 3.).abs() * TO_EV;
                println!(
                    "  component {k}: analytic {:.10} eV/A, reconverged miss {miss:.3e} (d, d/2) eV/A",
                    gradient[k] * TO_EV
                );
                worst = worst.max(miss);
            }
            println!("  worst Richardson miss against the reconverged energy: {worst:.3e} (d, d/2) eV/A");
            worst
        });
        Ok(ForceCase {
            gradient,
            reconverged,
        })
    };
    drop(ctx);
    result
}

#[test]
fn an_active_space_that_cuts_a_near_degenerate_block_of_diffuse_h2_is_refused_by_name() {
    // Three and four orbitals keep part of the triple of occupations 2.762131e-3, 2.760408e-3 and
    // 2.760312e-3 (gaps 1.7e-6 and 9.5e-8): the energy re-solved at displaced geometries jumps
    // along the bond (it misses the force by 14 to 30 eV/A, doubling as the step halves).
    for count in [3, 4] {
        let spec = format!(r#"{{"orbitals": {count}, "method": "mp2"}}"#);
        let error = match diffuse_h2_force_case(&spec, 9.0, &[], DEFAULT_FORCE_CASE_LIMITS) {
            Ok(_) => panic!("{count} orbitals cut a near-degenerate block and must be refused"),
            Err(error) => error,
        };
        println!("{error}");
        assert!(
            error.contains("the active space keeps natural orbital"),
            "{error}"
        );
    }
}

// =============================================================================================
// RD1.6c: the analytic force of a DLPNO-MP2 selection exists only at force-grade settings
// (`variational_gradient::require_force_grade_domains` and `require_force_grade_truncation`).
// =============================================================================================

/// The settings of `local_correlation::Selection::force_shortfalls`' empty list.
const DLPNO_FORCE_GRADE: &str =
    r#", "pno_cutoff": 0, "full_domains": true, "amplitude_tolerance": 1e-12"#;
const H4: [[f64; 3]; 4] = [
    [0.0, 0.0, -2.6],
    [0.3, 0.1, -0.8],
    [0.0, -0.2, 1.0],
    [0.4, 0.0, 2.7],
];

/// One system of the gate: its atoms and the active orbitals that the selection keeps.
struct DlpnoSystem {
    symbols: &'static [&'static str],
    numbers: &'static [u8],
    positions: &'static [[f64; 3]],
    particles: [usize; 2],
    orbitals: usize,
}

fn dlpno_system(name: &str) -> DlpnoSystem {
    match name {
        "water" => DlpnoSystem {
            symbols: &["O", "H", "H"],
            numbers: &[8, 1, 1],
            positions: &WATER,
            particles: [4, 4],
            orbitals: 5,
        },
        "h4" => DlpnoSystem {
            symbols: &["H", "H", "H", "H"],
            numbers: &[1, 1, 1, 1],
            positions: &H4,
            particles: [2, 2],
            orbitals: 4,
        },
        "h2" => DlpnoSystem {
            symbols: &["H", "H"],
            numbers: &[1, 1],
            positions: &H2,
            particles: [1, 1],
            orbitals: 5,
        },
        other => panic!("unknown system {other}"),
    }
}

fn dlpno_base(ctx: &Context, case: &DlpnoSystem, diffuse: bool) -> (MolecularIntegrals, MeanField) {
    let (base, _) = molecule(
        ctx,
        "lda-sr",
        case.symbols,
        case.numbers,
        case.positions,
        9.0 / BOHR_TO_ANGSTROM,
        DF0_SPACING,
        diffuse,
    );
    let state = solve(&base, Method::Hf("rhf"), case.particles);
    (base, state)
}

/// The specification of the DLPNO-MP2 (`dlpno`) or canonical MP2 selection of `case`, with `tail`
/// (further keys, each after a comma) appended.
fn selection_spec(case: &DlpnoSystem, dlpno: bool, tail: &str) -> String {
    format!(
        r#"{{"orbitals": {}, "method": "{}"{tail}}}"#,
        case.orbitals,
        if dlpno { "dlpno-mp2" } else { "mp2" }
    )
}

/// The analytic force (Ha/Bohr) of the state of the selection `spec`: the ADAPT-VQE state of
/// `adapt`, or the reference determinant without one (enough for a refusal, which falls before the
/// state matters); or the refusal.
fn dlpno_force(
    base: &MolecularIntegrals,
    state: &MeanField,
    spec: &str,
    adapt: Option<&mandacaru_quantum::SolveOptions>,
) -> Result<Vec<f64>, String> {
    use mandacaru_quantum::{lagrangian::Ansatz, response};
    let model = std::sync::Arc::new(
        state
            .active_model(base, spec)
            .map_err(|error| format!("selection: {error}"))?,
    );
    let problem = model
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let (indices, parameters) = match adapt {
        Some(adapt) => {
            let solved = problem.solve(adapt, None).unwrap();
            (solved.indices, solved.parameters)
        }
        None => (vec![], vec![]),
    };
    let prepared = problem.prepare_state(&indices, &parameters, true).unwrap();
    let analytic = response::gradient(
        base,
        state,
        &model,
        &problem,
        prepared.complex128().unwrap(),
        &response::Options {
            ansatz: Some(Ansatz {
                indices: &indices,
                parameters: &parameters,
                product_form: true,
            }),
            ..Default::default()
        },
    )
    .map_err(|error| format!("force: {error}"))?;
    Ok(analytic.gradient.as_slice().to_vec())
}

/// The refusal of the force of `case`'s selection `spec`, at the reference determinant.
fn dlpno_refusal(name: &str, diffuse: bool, tail: &str) -> String {
    let case = dlpno_system(name);
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    let error = {
        let (base, state) = dlpno_base(&ctx, &case, diffuse);
        match dlpno_force(&base, &state, &selection_spec(&case, true, tail), None) {
            Ok(_) => panic!("the force of this dlpno-mp2 selection must be refused"),
            Err(error) => error,
        }
    };
    drop(ctx);
    println!("{error}");
    error
}

#[test]
fn a_loose_dlpno_mp2_selection_has_no_force_and_the_refusal_says_how_far_it_is() {
    // The PNO cutoff drops one of the 17 functions of the single pair: the correlation energy
    // differs from the canonical one by 1.52e-9 Ha, above the 1e-9 relative bound. The bare
    // specification (partial domains too) is the loose one, with the numbers; full domains alone
    // do not change that.
    for (tail, shortfalls) in [
        (
            "",
            "full_domains is false, pno_cutoff is 1e-8, amplitude_tolerance is 1e-8",
        ),
        (
            r#", "full_domains": true"#,
            "pno_cutoff is 1e-8, amplitude_tolerance is 1e-8",
        ),
    ] {
        let error = dlpno_refusal("h2", true, tail);
        for needed in [
            &format!("is loose ({shortfalls})"),
            "Delta E_corr = 1.52",
            "active-deleted off-diagonal of norm",
            "pno_cutoff 0, full_domains true and amplitude_tolerance at most 1e-12",
        ] {
            assert!(error.contains(needed), "{needed}: {error}");
        }
    }
}

#[test]
fn a_default_dlpno_mp2_selection_of_diffuse_water_is_refused_with_its_energy_error() {
    // Ten pairs and 22 coupled iterations at the default settings: the selector's correlation
    // energy is -1.803808534919e-1 Ha against the canonical -1.803834040823e-1 (RD1.6b,
    // `nb_water_loose.log:15-24`), 2.551e-6 Ha. The amplitude stop is now an option whose default
    // is the former 1e-8: the energy must not have moved.
    let error = dlpno_refusal("water", true, "");
    assert!(error.contains("Delta E_corr = 2.551e-6"), "{error}");
}

#[test]
fn a_dlpno_mp2_selection_with_partial_domains_has_no_force() {
    let error = dlpno_refusal(
        "h2",
        true,
        r#", "pno_cutoff": 0, "amplitude_tolerance": 1e-12"#,
    );
    assert!(
        error.contains("partial domains (full_domains is false)"),
        "{error}"
    );
    assert!(error.contains("full_domains true"), "{error}");
}

#[test]
fn a_frozen_core_dlpno_mp2_selection_has_no_force_whatever_the_settings() {
    // Two occupied orbitals (H2 has one): the local MP2 leaves the frozen one out of its
    // correlation, the canonical MP2 does not.
    let error = dlpno_refusal(
        "h4",
        false,
        &format!(r#", "frozen": [0]{DLPNO_FORCE_GRADE}"#),
    );
    assert!(error.contains("a frozen-core MP2"), "{error}");
    assert!(error.contains("no setting"), "{error}");
}

#[derive(Clone, Copy)]
// Its reader was a slow test deleted on 2026-11-25; the record is still filled.
#[allow(dead_code)]
enum Method {
    Hf(&'static str),
    Ks(&'static str),
}

/// What one RD1.6 case reports.
// Its reader was a slow test deleted on 2026-11-25; the record is still filled.
#[allow(dead_code)]
struct ForceCase {
    gradient: Vec<f64>,
    /// The worst miss (eV/A) over `reconverged_components` of the Richardson combination of the
    /// reconverged differences at `(d, d/2)`.
    reconverged: Option<f64>,
}
