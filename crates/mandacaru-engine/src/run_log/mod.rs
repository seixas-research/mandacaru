//! The keyed lines of the run log's blocks: what `[ELECTRONS]`, `[SCF SETUP]`,
//! `[ACTIVE SPACE]`, `[OPTIMIZATION SETUP]` (with a search's controls and a run's lineage), the
//! search summary and the DFT+U lines of `[SCF SUMMARY]` say, as ordered `(key, text)` pairs.
//!
//! Every value comes from a native result or from an option the calculator already validated;
//! the functions here convert units (the conversions the interface's unit bindings make) and
//! write the text the Python interface wrote, character for character (`format`). A line that a
//! run does not have is left out, never written as `None`, unless the block always wrote it.

pub mod live;
pub mod parse;
pub mod render;
pub mod symmetry;

pub use parse::{parse_output_file, parse_output_str, LogMap, LogValue};
pub use render::{
    ascii_table, geometry_rows, magmom_text, pbc_text, render_append_block, render_block,
    render_chain_heading, render_chain_row, render_electrons_block, render_evaluation_heading,
    render_evaluation_row, render_excitations, render_fields_and_tables, render_forces,
    render_iteration_heading, render_iteration_row, render_live_banner, render_live_stop,
    render_nested_otoc, render_optimization_summary, render_optimizer_setup, render_performance,
    render_quantum_echoes, render_real_time, render_scf_heading, render_scf_row, render_summary,
    render_system, signed_zero, ChainStepInput, EchoSample, EchoSpectrumInfo, ExcitationRoot,
    ExcitationsBlock, ForcesBlock, IterationRowInput, Magmoms, NestedOtocBlock, OptStep,
    OptSummaryBlock, OptimizerSetupBlock, OtocSample, OtocSpectrumInfo, PerfValue,
    QuantumEchoesBlock, RealTimeBlock, RealTimePeriodic, SummaryBlock, SystemBlock, BANNER,
    DETAILED_LOG_MAX_QUBITS, EVALUATIONS_SECTION, INDENT, ITERATION_OPERATOR_MAX_CHARS,
    LIVE_SECTION, MARKED, MARKER, STOPPED_SECTION, UNMARKED,
};
pub use symmetry::{symmetry_fields, symmetry_flags, SymmetryFlags, SymmetryLogInput};

use crate::format::{boolean, exponential, fixed, float, g, general};
use mandacaru_math::{
    derived,
    units::{self, EnergyConversion, Quantity},
    Error, Result,
};

/// The keyed lines of one block, in the order the log writes them.
pub type Fields = Vec<(String, String)>;

fn push(fields: &mut Fields, key: impl Into<String>, value: impl Into<String>) {
    fields.push((key.into(), value.into()));
}

/// An energy in Hartree in `unit` (`"eV"` or `"Ha"`), as `energy_from_hartree` converts it.
pub fn from_hartree(value: f64, unit: &str) -> Result<f64> {
    Ok(EnergyConversion::FromHartree(units::energy_factor(unit)?).apply(value))
}

/// An energy from `from` to `to`, as `convert_energy` converts it.
fn between(value: f64, from: &str, to: &str) -> Result<f64> {
    Ok(EnergyConversion::between(from, to)?.apply(value))
}

/// An energy in Hartree in the unit of a result view (`CalculationResult._in_unit`).
fn in_result_unit(value: f64, unit: &str) -> Result<f64> {
    Ok(units::to_user(&[value], Quantity::Energy, atomic(unit)?, 1)?[0])
}

/// Whether `unit` is the atomic energy unit; any unit but `"eV"` and `"Ha"` is refused.
fn atomic(unit: &str) -> Result<bool> {
    match unit {
        "Ha" => Ok(true),
        "eV" => Ok(false),
        _ => Err(Error::Invalid(format!(
            "the run log writes energies in 'eV' or 'Ha', not {unit:?}"
        ))),
    }
}

// ----------------------------------------------------------------------------------------------
// [ELECTRONS]

/// The realized real-space grid: its points per axis, whether its step vectors are orthogonal,
/// and the length of each step vector (Bohr).
#[derive(Clone, Debug)]
pub struct GridShape {
    pub shape: [usize; 3],
    pub orthogonal: bool,
    pub spacings_bohr: [f64; 3],
}

impl From<&mandacaru_math::SpatialGrid> for GridShape {
    fn from(grid: &mandacaru_math::SpatialGrid) -> Self {
        Self {
            shape: grid.index.shape(),
            orthogonal: grid.is_orthogonal(),
            spacings_bohr: grid.spacings(),
        }
    }
}

/// `18 x 18 x 18 (spacing 0.3500 x 0.3500 x 0.3500 Angstrom)`, or the points and
/// `(non-orthogonal step vectors)`: a skewed grid's diagonal is not its spacing.
pub fn grid_text(grid: &GridShape) -> Result<String> {
    let points = grid
        .shape
        .iter()
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join(" x ");
    if !grid.orthogonal {
        return Ok(format!("{points} (non-orthogonal step vectors)"));
    }
    let spacing = units::to_user(&grid.spacings_bohr, Quantity::Length, false, 1)?
        .iter()
        .map(|value| fixed(*value, 4))
        .collect::<Vec<_>>()
        .join(" x ");
    Ok(format!("{points} (spacing {spacing} Angstrom)"))
}

/// `Gamma (1x1x1 Monkhorst-Pack)` or `2x2x1 Monkhorst-Pack`.
pub fn kpoints_text(size: [usize; 3]) -> String {
    let [n1, n2, n3] = size;
    let mesh = format!("{n1}x{n2}x{n3} Monkhorst-Pack");
    if size == [1, 1, 1] {
        format!("Gamma ({mesh})")
    } else {
        mesh
    }
}

/// How a fermion-to-qubit mapping is spelled in `[ELECTRONS]`: the transformation's own name,
/// or the identifier itself for one without a listed name.
pub fn mapping_label(mapping: &str) -> &str {
    match mapping {
        "jordan_wigner" => "Jordan-Wigner",
        "parity" => "parity",
        "parity_reduced" => "reduced parity",
        "bravyi_kitaev" => "Bravyi-Kitaev",
        other => other,
    }
}

/// What Z2 tapering did to a quantum problem, as the problem records it.
#[derive(Clone, Debug)]
pub enum Tapering {
    /// `taper=` was not asked for.
    Off,
    /// Asked for, and no Z2 symmetry beyond the identity was found.
    NoneFound,
    /// `removed` qubits taken off a `qubits_before`-qubit register in the sector of `signs`;
    /// `dropped` pool generators did not commute with the symmetries. The generator search
    /// ignored the Hamiltonian terms below `cut_ha` (Hartree), and `cut_terms` of them, with
    /// 1-norm `cut_norm_ha` (the bound on the energy error), broke a generator and were dropped.
    Removed {
        removed: usize,
        qubits_before: usize,
        signs: Vec<i8>,
        dropped: usize,
        cut_ha: f64,
        cut_terms: usize,
        cut_norm_ha: f64,
    },
}

/// What a Z2 symmetry search ignored and dropped (Hartree): the Hamiltonian terms below `cut_ha`
/// are not read, and `terms` of them, with 1-norm `norm_ha` (the bound on the energy error), break
/// a symmetry found and are removed. The `Z2 tapering` line writes it for a tapered run and the
/// state-vector backend line for an untapered symmetry sector, never both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseCut {
    pub cut_ha: f64,
    pub terms: usize,
    pub norm_ha: f64,
}

/// The cut as a clause of one line, in `unit` like every other energy of the log.
fn cut_text(cut: &NoiseCut, unit: &str) -> Result<String> {
    Ok(format!(
        "symmetry search ignores Hamiltonian terms below {} {unit}; dropped terms: {} \
         symmetry-breaking Hamiltonian term(s), 1-norm {} {unit}",
        exponential(from_hartree(cut.cut_ha, unit)?, 3),
        cut.terms,
        exponential(from_hartree(cut.norm_ha, unit)?, 3)
    ))
}

/// The `Z2 tapering` line. The register width after it is the block's `qubits` line. The cut and
/// the dropped norm are Hamiltonian coefficients, energies: they are written in `unit` like every
/// other energy of the log.
pub fn tapering_text(tapering: &Tapering, unit: &str) -> Result<String> {
    Ok(match tapering {
        Tapering::Off => "none".into(),
        Tapering::NoneFound => "none found (no Z2 symmetry beyond the identity)".into(),
        Tapering::Removed {
            removed,
            qubits_before,
            signs,
            dropped,
            cut_ha,
            cut_terms,
            cut_norm_ha,
        } => {
            let signs = signs
                .iter()
                .map(|&s| if s > 0 { "+" } else { "-" })
                .collect::<Vec<_>>()
                .join(" ");
            let mut line = format!(
                "{removed} qubit(s) removed from a {qubits_before}-qubit register, sector signs \
                 ({signs}); {}",
                cut_text(
                    &NoiseCut {
                        cut_ha: *cut_ha,
                        terms: *cut_terms,
                        norm_ha: *cut_norm_ha,
                    },
                    unit
                )?
            );
            if *dropped > 0 {
                line +=
                    &format!("; dropped generators: {dropped} symmetry-changing pool generator(s)");
            }
            line
        }
    })
}

/// The Cholesky factors of the integrals as their report states them: the tolerance they were
/// factored with (Hartree), their rank and largest residual diagonal (`None` while not built, the
/// residual `None` when not computed) and the number of basis functions.
#[derive(Clone, Debug)]
pub struct Cholesky {
    pub tolerance_ha: f64,
    pub rank: Option<usize>,
    pub residual_ha: Option<f64>,
    pub basis_functions: usize,
    /// The method and auxiliary basis options `(method, threshold, l_max)` of a density-fit
    /// route (`two_body` method `"ri-v"` or `"ri-lvl"`), whose factors stand where the Cholesky
    /// vectors do: `None` for Cholesky.
    pub fit: Option<(&'static str, f64, usize)>,
}

/// What a double-factorized active-space tensor kept: eigenpairs, leaves and stored numbers, the
/// bound on the energy change (Hartree), the smallest relative kept/dropped eigenvalue gap with
/// its leaf, and how far (Bohr) the geometry is from that leaf's crossing.
#[derive(Clone, Debug)]
pub struct Factorized {
    pub kept: usize,
    pub eigenpairs: usize,
    pub leaves: usize,
    pub candidates: usize,
    pub stored_numbers: usize,
    pub error_bound_ha: f64,
    pub gap: Option<(f64, usize)>,
    pub crossing_distance_bohr: Option<f64>,
}

/// The two-body representation a run asked for: `"dense"`, or a double-factorized tensor with
/// its truncation (eV).
#[derive(Clone, Debug)]
pub struct TwoBodyRequest {
    pub representation: String,
    pub truncation_ev: Option<f64>,
}

/// The `two-body integrals` line of a run that asked for `two_body=`: the Cholesky factors and,
/// for a double-factorized representation, its truncation and what the model (`None` while not
/// built) kept.
pub fn two_body_text(
    cholesky: &Cholesky,
    request: &TwoBodyRequest,
    factorized: Option<&Factorized>,
    unit: &str,
) -> Result<String> {
    let atomic = atomic(unit)?;
    let energy = |ha: f64| -> Result<String> { Ok(exponential(from_hartree(ha, unit)?, 3)) };
    if let Some((method, threshold, l_max)) = cholesky.fit {
        let kind = if method == "ri-lvl" {
            "localized density fit in the Coulomb metric"
        } else {
            "density fit in the Coulomb metric"
        };
        let head = format!("{kind} ({method}), auxiliary threshold {threshold:.1e}, l_max {l_max}");
        let text = match cholesky.rank {
            None => format!("{head}, not built"),
            Some(rank) => format!(
                "{head}, {rank} auxiliary functions (basis functions {})",
                cholesky.basis_functions
            ),
        };
        return Ok(text);
    }
    let head = format!(
        "Cholesky factors, tolerance {} {unit}",
        energy(cholesky.tolerance_ha)?
    );
    let mut text = match cholesky.rank {
        None => format!("{head}, not built"),
        Some(rank) => {
            let residual = match cholesky.residual_ha {
                None => "not computed".to_string(),
                Some(r) => format!("{} {unit}", energy(r)?),
            };
            format!(
                "{head}, rank {rank} (basis functions {}), largest residual diagonal {residual}",
                cholesky.basis_functions
            )
        }
    };
    if request.representation == "dense" {
        return Ok(text);
    }
    let truncation_ev = request.truncation_ev.ok_or_else(|| {
        Error::Invalid("a double-factorized representation needs its truncation".into())
    })?;
    text += &format!(
        "; double-factorized active-space tensor, truncation {} {unit}",
        exponential(between(truncation_ev, "eV", unit)?, 3)
    );
    let Some(kept) = factorized else {
        return Ok(format!("{text}, not built"));
    };
    text += &format!(
        ", {} of {} eigenpairs in {} of {} leaves ({} numbers), energy change bound {} {unit}",
        kept.kept,
        kept.eigenpairs,
        kept.leaves,
        kept.candidates,
        kept.stored_numbers,
        energy(kept.error_bound_ha)?
    );
    if let Some((gap, leaf)) = kept.gap {
        text += &format!(
            "; smallest kept/dropped eigenvalue gap {} (leaf {leaf})",
            exponential(gap, 3)
        );
    }
    if let Some(distance) = kept.crossing_distance_bohr {
        let distance = units::to_user(&[distance], Quantity::Length, atomic, 1)?[0];
        let length = if atomic { "Bohr" } else { "Angstrom" };
        text += &format!(
            ", crossing of that leaf {} {length} away",
            exponential(distance, 3)
        );
    }
    Ok(text)
}

/// The double-factorized record of a loaded Hamiltonian file: its representation, the
/// truncation it was built with and the bound it reached (eV).
#[derive(Clone, Debug)]
pub struct LoadedTwoBody {
    pub representation: String,
    pub truncation_ev: f64,
    pub error_bound_ev: f64,
}

/// The `two-body integrals` line of a run from a Hamiltonian file.
pub fn loaded_two_body_text(loaded: &LoadedTwoBody, unit: &str) -> Result<String> {
    Ok(format!(
        "{} active-space tensor (recorded in the loaded Hamiltonian), truncation {} {unit}, \
         energy change bound {} {unit}",
        loaded.representation,
        exponential(between(loaded.truncation_ev, "eV", unit)?, 3),
        exponential(between(loaded.error_bound_ev, "eV", unit)?, 3)
    ))
}

/// How a molecule's problem was discretized: the requested grid step (Angstrom), the realized
/// grid, the kinetic operator (its line left out when unset), the two-body line of a run that
/// asked for one, the k mesh and the charge.
#[derive(Clone, Debug)]
pub struct Discretization {
    pub grid_spacing: f64,
    pub grid: GridShape,
    /// The number of atom-centered integration points of an all-electron basis, which builds no
    /// uniform grid: the requested spacing is then ignored and `grid` is not written.
    pub atomic_points: Option<usize>,
    pub kinetic: Option<String>,
    pub two_body: Option<String>,
    pub kpoints: [usize; 3],
    pub charge: i64,
}

/// The qubit register of a quantum run: its tapering, mapping, Hamiltonian size and width.
#[derive(Clone, Debug)]
pub struct Register {
    pub tapering: Tapering,
    pub mapping: String,
    pub terms: usize,
    pub qubits: usize,
}

/// The `[ELECTRONS]` facts of a molecular (or Hamiltonian) run.
#[derive(Clone, Debug)]
pub struct Electrons {
    /// `None` for a run without a geometry.
    pub discretization: Option<Discretization>,
    /// The two-body line of a Hamiltonian file with a double-factorized record.
    pub loaded_two_body: Option<String>,
    /// `(alpha, beta)` electrons.
    pub particles: [u64; 2],
    pub spatial_orbitals: usize,
    /// `None` for a classical run: it built no register.
    pub register: Option<Register>,
}

/// The `[ELECTRONS]` block of a molecule: the discretization first, then the spin state, the
/// register of a quantum run, the orbitals and electrons. A classical run writes no mapping,
/// reference state, Z2 line, Hamiltonian size or register. `unit` is the log's energy unit
/// (`"eV"` or `"Ha"`), the one the Z2 tapering line writes its cut in.
pub fn electrons(e: &Electrons, unit: &str) -> Result<Fields> {
    let mut fields = Fields::new();
    if let Some(d) = &e.discretization {
        match d.atomic_points {
            Some(points) => {
                push(
                    &mut fields,
                    "grid spacing",
                    "ignored (atom-centered integration)".to_string(),
                );
                push(
                    &mut fields,
                    "grid points",
                    format!("{points} (atom-centered)"),
                );
            }
            None => {
                push(
                    &mut fields,
                    "grid spacing",
                    format!("{} Angstrom (requested)", g(d.grid_spacing)),
                );
                push(&mut fields, "grid points", grid_text(&d.grid)?);
            }
        }
        if let Some(kinetic) = &d.kinetic {
            push(&mut fields, "kinetic operator", kinetic.clone());
        }
        if let Some(line) = &d.two_body {
            push(&mut fields, "two-body integrals", line.clone());
        }
        push(&mut fields, "k-points", kpoints_text(d.kpoints));
        push(&mut fields, "charge", d.charge.to_string());
    } else if let Some(line) = &e.loaded_two_body {
        push(&mut fields, "two-body integrals", line.clone());
    }
    let [alpha, beta] = e.particles;
    let (_moment, multiplicity, polarized) = derived::spin_summary(alpha, beta);
    push(
        &mut fields,
        "spin-polarized",
        format!("{} (multiplicity {multiplicity})", boolean(polarized)),
    );
    if let Some(r) = &e.register {
        push(&mut fields, "reference state", "hartree-fock");
        push(
            &mut fields,
            "Z2 tapering",
            tapering_text(&r.tapering, unit)?,
        );
        push(&mut fields, "mapping", mapping_label(&r.mapping));
        push(
            &mut fields,
            "Hamiltonian",
            format!("{} Pauli terms", r.terms),
        );
    }
    push(
        &mut fields,
        "spatial orbitals",
        e.spatial_orbitals.to_string(),
    );
    push(
        &mut fields,
        "electrons (alpha, beta)",
        format!("({alpha}, {beta})"),
    );
    if let Some(r) = &e.register {
        push(&mut fields, "qubits", r.qubits.to_string());
    }
    Ok(fields)
}

/// The `[ELECTRONS]` facts of a crystal.
#[derive(Clone, Debug)]
pub struct CrystalElectrons {
    pub grid_spacing: f64,
    pub grid: GridShape,
    pub kpoints: [usize; 3],
    /// The k-points the calculation kept after symmetry.
    pub kpoints_used: usize,
    pub charge: i64,
    pub spin_polarized: bool,
    pub spinor: bool,
    pub basis_functions: usize,
    /// Valence electrons per cell.
    pub electrons: f64,
}

/// The `[ELECTRONS]` block of a crystal: its grid, k mesh and electrons per cell. Particle counts
/// per spin are not written: a crystal's occupations are smeared and its moment is the SCF's
/// result, not the posing.
pub fn crystal_electrons(c: &CrystalElectrons) -> Result<Fields> {
    let mut fields = Fields::new();
    push(
        &mut fields,
        "grid spacing",
        format!("{} Angstrom (requested)", g(c.grid_spacing)),
    );
    push(&mut fields, "grid points", grid_text(&c.grid)?);
    push(
        &mut fields,
        "k-points",
        format!(
            "{}, {} in the calculation",
            kpoints_text(c.kpoints),
            c.kpoints_used
        ),
    );
    push(&mut fields, "charge", c.charge.to_string());
    push(&mut fields, "spin-polarized", boolean(c.spin_polarized));
    push(&mut fields, "spin-orbit (spinor)", boolean(c.spinor));
    push(
        &mut fields,
        "basis functions per cell",
        c.basis_functions.to_string(),
    );
    push(&mut fields, "electrons per cell", g(c.electrons));
    Ok(fields)
}

// ----------------------------------------------------------------------------------------------
// [SCF SETUP] and [SCF ITERATIONS]

/// The options of a molecular SCF the user set; the rest are the engine's defaults
/// (`ScfOptions::default`), the ones the native SCF ran with.
#[derive(Clone, Debug, Default)]
pub struct ScfOverrides {
    pub max_iterations: Option<usize>,
    pub tolerance: Option<f64>,
    pub diis: Option<bool>,
    pub initial_guess: Option<String>,
}

/// What the SCF of a molecule did with the point group, each from the state's one record of it.
#[derive(Clone, Copy, Debug)]
pub enum Symmetrization<'a> {
    /// The density was projected onto the group (`ProjectionGroup::describe`).
    Projected(&'a str),
    /// No projection: the grid sweeps ran on the group's wedge (`GroupSummary::describe`).
    Wedge(&'a str),
}

/// The `[SCF SETUP]` block of a molecule: which SCF ran (`functional` for Kohn-Sham, else the
/// Hartree-Fock `method`) and what it stops on. `symmetrization` is `None` when the point group
/// played no part.
pub fn scf_setup(
    functional: Option<&str>,
    method: &str,
    overrides: &ScfOverrides,
    symmetrization: Option<Symmetrization>,
) -> Result<Fields> {
    let label = match functional {
        Some(functional) => format!("Kohn-Sham DFT ({functional})"),
        None => match method {
            "rhf" => "restricted Hartree-Fock (closed shell)".into(),
            "uhf" => "unrestricted Hartree-Fock".into(),
            "ghf" => "generalized (spinor) Hartree-Fock".into(),
            other => {
                return Err(Error::Invalid(format!(
                    "no SCF setup for the mean-field method {other:?}"
                )))
            }
        },
    };
    let defaults = mandacaru_molecular::ScfOptions::default();
    let max_iterations = overrides.max_iterations.unwrap_or(defaults.max_iterations);
    let tolerance = overrides.tolerance.unwrap_or(defaults.tolerance);
    let diis = overrides.diis.unwrap_or(defaults.diis);
    let mut fields = Fields::new();
    push(&mut fields, "scf_method", label);
    push(
        &mut fields,
        "scf_max_iterations",
        max_iterations.to_string(),
    );
    push(
        &mut fields,
        "scf_convergence_Hartree",
        format!("{} (energy change and residual)", g(tolerance)),
    );
    push(
        &mut fields,
        "scf_acceleration",
        if diis { "DIIS" } else { "none" },
    );
    push(&mut fields, "scf_eigensolver", "direct");
    let resolved_guess = match overrides.initial_guess.as_deref() {
        Some(g) if !g.eq_ignore_ascii_case("auto") => g.to_ascii_lowercase(),
        _ => "hcore".to_string(),
    };
    push(&mut fields, "scf_initial_guess", resolved_guess);
    if let Some(symmetrization) = symmetrization {
        push(
            &mut fields,
            "scf_symmetrization",
            match symmetrization {
                Symmetrization::Projected(group) => {
                    format!("density projected at every iteration onto the point group {group}")
                }
                Symmetrization::Wedge(group) => {
                    format!("no projection; grid sweeps on the wedge of the point group {group}")
                }
            },
        );
    }
    push(
        &mut fields,
        "scf_history",
        "iterations of the lowest-energy start",
    );
    Ok(fields)
}

/// The options a crystal's SCF ran with, as its result records them.
#[derive(Clone, Debug)]
pub struct CrystalScf {
    pub functional: String,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub density_tolerance: f64,
    pub algorithm: String,
    pub mixing: f64,
    pub history: usize,
    pub smearing: String,
    pub width_ha: f64,
    pub eigensolver: String,
}

/// The `[SCF SETUP]` block of a crystal.
pub fn crystal_scf_setup(c: &CrystalScf) -> Fields {
    let mut fields = Fields::new();
    push(
        &mut fields,
        "scf_method",
        format!("periodic Kohn-Sham DFT ({}), Bloch states", c.functional),
    );
    push(
        &mut fields,
        "scf_max_iterations",
        c.max_iterations.to_string(),
    );
    push(
        &mut fields,
        "scf_convergence_Hartree",
        format!(
            "{} (free-energy change), density residual {}",
            g(c.tolerance),
            g(c.density_tolerance)
        ),
    );
    push(
        &mut fields,
        "scf_mixing",
        format!(
            "{}, mixing {}, history {}",
            c.algorithm,
            g(c.mixing),
            c.history
        ),
    );
    push(
        &mut fields,
        "scf_smearing",
        format!("{}, width {} Ha", c.smearing, general(c.width_ha, 6)),
    );
    push(&mut fields, "scf_eigensolver", c.eigensolver.clone());
    fields
}

/// One saved SCF iteration in the log's energy unit: the energy, its change (`None` on the
/// first), the residual and, for a spin-polarized crystal, the magnetization per cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScfRow {
    pub iteration: usize,
    pub energy: f64,
    pub delta: Option<f64>,
    pub residual: f64,
    pub moment: Option<f64>,
}

/// One saved iteration as the native SCF records it (Hartree): `iteration`, the energy, its
/// change, the residual and the magnetization (`None` for a molecule's or an unpolarized
/// crystal's table, which has no moment column).
#[derive(Clone, Copy, Debug)]
pub struct ScfRecord {
    pub iteration: usize,
    pub energy_ha: f64,
    pub delta_ha: Option<f64>,
    pub residual: f64,
    pub moment: Option<f64>,
}

/// The saved SCF history as table rows in `unit`.
pub fn scf_rows(history: &[ScfRecord], unit: &str) -> Result<Vec<ScfRow>> {
    history
        .iter()
        .map(|r| {
            Ok(ScfRow {
                iteration: r.iteration,
                energy: from_hartree(r.energy_ha, unit)?,
                delta: r.delta_ha.map(|d| from_hartree(d, unit)).transpose()?,
                residual: r.residual,
                moment: r.moment,
            })
        })
        .collect()
}

/// The DFT+U shell of one atom as the converged result records it (Hartree).
#[derive(Clone, Debug)]
pub struct HubbardShell {
    pub symbol: String,
    /// `"d"` or `"f"`.
    pub l: String,
    pub u_ha: f64,
    pub j_ha: f64,
    pub u_eff_ha: f64,
    /// Where `U` came from (`"user"`, a linear-response measurement), when recorded.
    pub source: Option<String>,
}

/// The exact-exchange line of `[SCF SUMMARY]`: `exact_exchange_energy_<unit>`, the term the total
/// energy of a hybrid carries, as the route that built its factors reports it (left out for a
/// run without exact exchange).
pub fn exact_exchange(energy_ha: Option<f64>, unit: &str) -> Result<Fields> {
    let mut fields = Fields::new();
    if let Some(energy) = energy_ha {
        push(
            &mut fields,
            format!("exact_exchange_energy_{unit}"),
            float(in_result_unit(energy, unit)?),
        );
    }
    Ok(fields)
}

/// Self-Interaction Correction summary lines of `[SCF SUMMARY]`; empty without SIC.
#[derive(Clone, Debug)]
pub struct SicLog<'a> {
    pub method: &'a str,
    pub scale: f64,
    pub lsic: bool,
    pub lsic_mode: &'a str,
    pub lsic_mean_z: Option<f64>,
    pub dft_energy_ha: f64,
    pub sic_energy_ha: f64,
    pub pederson_residual: f64,
    pub fod_gradient_norm: Option<f64>,
    pub homo_ha: Option<f64>,
}

pub fn sic(info: Option<&SicLog<'_>>, unit: &str) -> Result<Fields> {
    let Some(s) = info else {
        return Ok(Fields::new());
    };
    let mut fields = Fields::new();
    let label = if s.lsic {
        format!("{}-lsic ({})", s.method, s.lsic_mode)
    } else {
        s.method.to_string()
    };
    push(&mut fields, "sic_method", label);
    if (s.scale - 1.0).abs() > 1e-12 {
        push(&mut fields, "sic_scale", fixed(s.scale, 4));
    }
    push(
        &mut fields,
        format!("sic_dft_energy_{unit}"),
        float(in_result_unit(s.dft_energy_ha, unit)?),
    );
    push(
        &mut fields,
        format!("sic_energy_{unit}"),
        float(in_result_unit(s.sic_energy_ha, unit)?),
    );
    push(
        &mut fields,
        "sic_pederson_residual_Ha",
        format!("{:.3e}", s.pederson_residual),
    );
    if let Some(fg) = s.fod_gradient_norm {
        push(
            &mut fields,
            "sic_fod_gradient_norm_Ha_Bohr",
            format!("{fg:.3e}"),
        );
    }
    if let Some(mz) = s.lsic_mean_z {
        push(&mut fields, "sic_lsic_mean_z", fixed(mz, 4));
    }
    if let Some(homo) = s.homo_ha {
        push(
            &mut fields,
            format!("sic_homo_{unit}"),
            fixed(in_result_unit(homo, unit)?, 6),
        );
    }
    Ok(fields)
}

/// The DFT+U lines of `[SCF SUMMARY]`: `hubbard_energy_<unit>` (left out when the result has no
/// energy) and, per element and shell, `U`, `J` and `U_eff` as the engine reports them (never
/// recomputed). Empty for a run without the correction (`shells` is `None`).
pub fn hubbard(
    energy_ha: Option<f64>,
    shells: Option<&[HubbardShell]>,
    unit: &str,
) -> Result<Fields> {
    let Some(shells) = shells else {
        return Ok(Fields::new());
    };
    let mut fields = Fields::new();
    if let Some(energy) = energy_ha {
        push(
            &mut fields,
            format!("hubbard_energy_{unit}"),
            float(in_result_unit(energy, unit)?),
        );
    }
    let mut seen = Vec::new();
    for shell in shells {
        let key = format!("hubbard_{}_{}", shell.symbol, shell.l);
        if seen.contains(&key) {
            continue;
        }
        let value = |ha: f64| -> Result<String> { Ok(fixed(in_result_unit(ha, unit)?, 6)) };
        let mut line = format!(
            "U {} {unit}, J {} {unit}, U_eff {} {unit}",
            value(shell.u_ha)?,
            value(shell.j_ha)?,
            value(shell.u_eff_ha)?
        );
        if let Some(source) = &shell.source {
            line += &format!(", source {source}");
        }
        seen.push(key.clone());
        push(&mut fields, key, line);
    }
    Ok(fields)
}

/// The dispersion correction lines of `[SCF SUMMARY]`: `vdw`, `mbd_beta`,
/// `<method>_energy_<unit>`, optional `mbd_remapped_modes`, and 2–6 body
/// expansion terms when requested.
#[derive(Clone, Debug)]
pub struct DispersionLog<'a> {
    pub method: &'a str,
    pub energy_ha: f64,
    pub beta: Option<f64>,
    pub remapped_modes: Option<usize>,
    pub body_energies_ha: &'a [f64],
}

/// Format dispersion summary lines for `[SCF SUMMARY]` in `unit`.
pub fn dispersion(d: Option<&DispersionLog<'_>>, unit: &str) -> Result<Fields> {
    let Some(d) = d else {
        return Ok(Fields::new());
    };
    let mut fields = Fields::new();
    push(&mut fields, "vdw", d.method.to_string());
    if let Some(beta) = d.beta {
        push(&mut fields, "mbd_beta", fixed(beta, 4));
    }
    let energy_key = match d.method {
        "mbd" => format!("mbd_energy_{unit}"),
        "ts" => format!("ts_energy_{unit}"),
        other => format!("{other}_energy_{unit}"),
    };
    push(
        &mut fields,
        energy_key,
        float(in_result_unit(d.energy_ha, unit)?),
    );
    if let Some(remapped) = d.remapped_modes {
        if remapped > 0 {
            push(&mut fields, "mbd_remapped_modes", remapped.to_string());
        }
    }
    for (idx, &e_ha) in d.body_energies_ha.iter().enumerate() {
        push(
            &mut fields,
            format!("mbd_{}_body_{unit}", idx + 2),
            float(in_result_unit(e_ha, unit)?),
        );
    }
    Ok(fields)
}

/// The linear-response Hubbard `U` measurement facts for `[HUBBARD RESPONSE]` (energies in
/// Hartree, scaled by `energy_scale` into `unit`).
#[derive(Clone, Debug)]
pub struct HubbardResponseLog<'a> {
    pub shells: usize,
    pub channels: usize,
    pub self_consistent: bool,
    pub unit: &'a str,
    pub energy_scale: f64,
    pub alphas_ha: &'a [f64],
    pub u_charge_diag_ha: &'a [f64],
    pub nonlinearity: Option<f64>,
    pub asymmetry: f64,
    pub condition: f64,
    pub floor: f64,
    pub j_response_ha: Option<&'a [f64]>,
}

/// The `[HUBBARD RESPONSE]` block's keyed lines.
pub fn hubbard_response(r: &HubbardResponseLog<'_>) -> Fields {
    let mut fields = Fields::new();
    push(&mut fields, "shells", r.shells.to_string());
    push(&mut fields, "channels", r.channels.to_string());
    push(&mut fields, "self_consistent", boolean(r.self_consistent));
    let alphas = r
        .alphas_ha
        .iter()
        .map(|&a| fixed(a * r.energy_scale, 6))
        .collect::<Vec<_>>()
        .join(", ");
    push(&mut fields, format!("alphas_{}", r.unit), alphas);
    let u_diag = r
        .u_charge_diag_ha
        .iter()
        .take(r.shells)
        .map(|&u| fixed(u * r.energy_scale, 6))
        .collect::<Vec<_>>()
        .join(", ");
    push(&mut fields, format!("u_charge_diag_{}", r.unit), u_diag);
    if let Some(nl) = r.nonlinearity {
        push(&mut fields, "nonlinearity", float(nl));
    }
    push(&mut fields, "asymmetry", exponential(r.asymmetry, 3));
    push(&mut fields, "condition", exponential(r.condition, 3));
    push(&mut fields, "floor", exponential(r.floor, 3));
    if let Some(jr) = r.j_response_ha {
        let joined = jr
            .iter()
            .map(|&j| fixed(j * r.energy_scale, 6))
            .collect::<Vec<_>>()
            .join(", ");
        push(&mut fields, format!("j_response_{}", r.unit), joined);
    }
    fields
}

// ----------------------------------------------------------------------------------------------
// [ACTIVE SPACE]

/// One table of a block: its name and its rows, the first holding the column names.
pub type Table = (String, Vec<Vec<String>>);

/// The `[ACTIVE SPACE]` block: the selector, the frozen-orbital count and, when the selection
/// splits exactly degenerate orbital groups (`split`, one description each), the warning that the
/// energy then depends on the eigensolver; the `orbital_irreps` key (`irreps`, the text of the
/// point-group irreps of the active orbitals) when the selection was made with `symmetry` on; the
/// `two_body_blocks` key (`blocks`, the text of what the build did about storing the two-body
/// tensor per irrep) on the same condition; and the table of every source orbital's role.
pub fn active_space(
    method: &str,
    frozen: &[usize],
    active: &[usize],
    orbitals: usize,
    split: &[String],
    irreps: Option<&str>,
    blocks: Option<&str>,
    particles: Option<[usize; 2]>,
    mp2_info: Option<(f64, &[f64])>,
) -> (Fields, Vec<Table>) {
    let mut fields = Fields::new();
    let virtual_deleted = orbitals.saturating_sub(frozen.len() + active.len());
    push(&mut fields, "method", method);
    push(&mut fields, "frozen_orbitals", frozen.len().to_string());
    push(&mut fields, "active_orbitals", active.len().to_string());
    if let Some([na, nb]) = particles {
        push(
            &mut fields,
            "active_electrons",
            format!("{} ({na}a, {nb}b)", na + nb),
        );
    }
    push(&mut fields, "virtual_deleted", virtual_deleted.to_string());
    push(&mut fields, "qubits", (2 * active.len()).to_string());
    if let Some((e_corr, occs)) = mp2_info {
        push(&mut fields, "mp2_correlation_Ha", format!("{e_corr:.8}"));
        let boundary: Vec<f64> = active
            .iter()
            .filter_map(|&i| occs.get(i).copied())
            .collect();
        if let (Some(&first), Some(&last)) = (boundary.first(), boundary.last()) {
            push(
                &mut fields,
                "boundary_occupations",
                format!("{first:.4} .. {last:.4}"),
            );
        }
    }
    if !split.is_empty() {
        push(
            &mut fields,
            "warning",
            format!(
                "the active space splits {} exactly degenerate orbital group{} ({}); orbitals \
                 inside a group are the eigensolver's choice here, so this energy depends on it \
                 and forces are refused; keep each group whole",
                split.len(),
                if split.len() == 1 { "" } else { "s" },
                split.join("; ")
            ),
        );
    }
    if let Some(text) = irreps {
        push(&mut fields, "orbital_irreps", text);
    }
    if let Some(text) = blocks {
        push(&mut fields, "two_body_blocks", text);
    }
    let occs = mp2_info.map(|(_, o)| o);
    let mut rows = vec![if occs.is_some() {
        vec![
            "index".to_string(),
            "role".to_string(),
            "occupation".to_string(),
        ]
    } else {
        vec!["index".to_string(), "role".to_string()]
    }];
    for i in 0..orbitals {
        let role = if frozen.contains(&i) {
            "frozen"
        } else if active.contains(&i) {
            "active"
        } else {
            "deleted"
        };
        if let Some(o) = occs {
            let val = o
                .get(i)
                .map_or_else(|| "-".to_string(), |&v| format!("{v:.6}"));
            rows.push(vec![i.to_string(), role.to_string(), val]);
        } else {
            rows.push(vec![i.to_string(), role.to_string()]);
        }
    }
    (fields, vec![("orbitals".to_string(), rows)])
}

// ----------------------------------------------------------------------------------------------
// [EMBEDDING]

fn json_f64(value: &serde_json::Value) -> Option<f64> {
    value.as_f64()
}

fn json_list(value: &serde_json::Value) -> Vec<serde_json::Value> {
    value.as_array().cloned().unwrap_or_default()
}

/// A comma-separated list of the numbers of `value` with `format` (nothing for a missing list).
fn joined(value: &serde_json::Value, format: impl Fn(f64) -> String) -> Option<String> {
    let list = value.as_array()?;
    let items: Vec<String> = list.iter().filter_map(json_f64).map(&format).collect();
    (!items.is_empty()).then(|| items.join(", "))
}

fn counts(value: &serde_json::Value) -> Option<String> {
    joined(value, |x| format!("{x}"))
}

/// A shell's name as one table word (`doubly occupied` is `doubly-occupied`).
fn word(value: &serde_json::Value) -> String {
    value.as_str().unwrap_or("-").replace(' ', "-")
}

/// The `[EMBEDDING]` block of the projection-based embedding whose diagnostics are `d`
/// (`EmbeddedProblem::diagnostics`, the dictionary `result.embedding` shows too): the partition and
/// its checks as keyed lines, the energy terms of the embedding in `unit`, and the tables of the
/// partition (SPADE's cut and singular values, the localized orbitals, the Wannier functions). The
/// run's `reference_energy` is `[OPTIMIZATION SETUP]`'s and the register's sizes `[ELECTRONS]`'s,
/// so neither is written here; the orbitals' roles are the partition's, not the active space's.
pub fn embedding(d: &serde_json::Value, unit: &str) -> Result<(Fields, Vec<Table>)> {
    let mut fields = Fields::new();
    let text = |key: &str| d[key].as_str().map(str::to_string);
    if let Some(v) = text("functional") {
        push(&mut fields, "functional", v);
    }
    if let Some(v) = text("spin") {
        push(&mut fields, "reference", v);
    }
    if let Some(v) = text("localizer") {
        push(&mut fields, "partition", v);
    }
    if let Some(v) = text("population") {
        push(&mut fields, "population", v);
    }
    if let Some(v) = json_f64(&d["threshold"]) {
        push(&mut fields, "threshold", g(v));
    }
    if let Some(v) = text("projector") {
        push(&mut fields, "projector", v);
    }
    if let Some(v) = json_f64(&d["level_shift"]) {
        push(&mut fields, "level_shift_Ha", exponential(v, 3));
    }
    for (key, name) in [
        ("electrons_active", "electrons_active"),
        ("electrons_environment", "electrons_environment"),
    ] {
        if let Some(v) = counts(&d[key]) {
            push(&mut fields, name, v);
        }
    }
    for key in ["sz_active", "sz_environment"] {
        if let Some(v) = json_f64(&d[key]) {
            push(&mut fields, key, g(v));
        }
    }
    if let Some(v) = d["frozen_orbitals"].as_u64() {
        push(&mut fields, "frozen_orbitals", v.to_string());
    }
    if let Some(v) = text("carrier") {
        push(&mut fields, "carrier", v);
    }
    if let Some(v) = joined(&d["overlap_residual"], |x| exponential(x, 3)) {
        push(&mut fields, "overlap_residual", v);
    }
    for key in [
        "projector_trace_active",
        "projector_residual",
        "projector_hermiticity",
    ] {
        if let Some(v) = json_f64(&d[key]) {
            push(&mut fields, key, exponential(v, 3));
        }
    }
    if let Some(v) = d["ambiguous_orbitals"].as_u64() {
        push(&mut fields, "ambiguous_orbitals", v.to_string());
    }
    for key in ["localization_converged", "embedded_scf_converged"] {
        if let Some(v) = d[key].as_bool() {
            push(&mut fields, key, boolean(v));
        }
    }
    let mut energy = |name: &str, value: Option<f64>| -> Result<()> {
        if let Some(v) = value {
            push(
                &mut fields,
                format!("energy_{name}_{unit}"),
                fixed(from_hartree(v, unit)?, 10),
            );
        }
        Ok(())
    };
    for key in [
        "nuclear",
        "madelung",
        "quadrupole",
        "environment",
        "frozen_core",
        "dft_whole_electronic",
        "dft_active_electronic",
    ] {
        energy(key, json_f64(&d["energy"][key]))?;
    }
    energy("dft_in_dft", json_f64(&d["dft_in_dft_energy"]))?;
    // The Wannier partition's own lines.
    let wannier = &d["mlwf"];
    if wannier.is_object() {
        if let Some(v) = counts(&wannier["mesh"]) {
            push(&mut fields, "mesh", v.replace(", ", "x"));
        }
        if let Some(v) = joined(&wannier["projection_min_singular_value"], |x| fixed(x, 6)) {
            push(&mut fields, "projection_min_singular_value", v);
        }
        for channel in json_list(&wannier["spin_channels"]).iter() {
            let tag = channel["spin"].as_str().unwrap_or("both").to_string();
            let disentangled = &channel["disentanglement"];
            if let Some(history) = disentangled["omega_i"].as_array().filter(|h| !h.is_empty()) {
                let first = history.first().and_then(json_f64).unwrap_or(0.);
                let last = history.last().and_then(json_f64).unwrap_or(0.);
                push(
                    &mut fields,
                    format!("disentanglement_{tag}"),
                    format!(
                        "{} iterations, omega_i {} -> {} Bohr^2, converged {}",
                        history.len(),
                        exponential(first, 6),
                        exponential(last, 6),
                        boolean(disentangled["converged"].as_bool().unwrap_or(false))
                    ),
                );
            } else if let Some(why) = disentangled["skipped"].as_str() {
                push(&mut fields, format!("disentanglement_{tag}"), why);
            }
        }
    }
    let mut tables = Vec::new();
    let selections = json_list(&d["selection"]);
    if !selections.is_empty() {
        let mut rows = vec![["shell", "rule", "active_orbitals", "gap"]
            .map(String::from)
            .to_vec()];
        let mut sigma = vec![["shell", "index", "sigma"].map(String::from).to_vec()];
        for s in &selections {
            let gap = json_f64(&s["gap"]).map_or("-".to_string(), |x| fixed(x, 4));
            rows.push(vec![
                word(&s["shell"]),
                s["rule"].as_str().unwrap_or("-").to_string(),
                s["active_orbitals"].as_u64().unwrap_or(0).to_string(),
                gap,
            ]);
            for (i, v) in json_list(&s["singular_values"]).iter().enumerate() {
                if let Some(x) = json_f64(v) {
                    sigma.push(vec![word(&s["shell"]), i.to_string(), fixed(x, 4)]);
                }
            }
        }
        tables.push(("selection".to_string(), rows));
        tables.push(("singular_values".to_string(), sigma));
    }
    let orbitals = json_list(&d["orbitals"]);
    if !orbitals.is_empty() && wannier.is_null() {
        let mut rows = vec![
            ["shell", "index", "active_weight", "region", "dominant_atom"]
                .map(String::from)
                .to_vec(),
        ];
        for o in &orbitals {
            rows.push(vec![
                word(&o["shell"]),
                o["index"].as_u64().unwrap_or(0).to_string(),
                fixed(json_f64(&o["active_weight"]).unwrap_or(0.), 4),
                if o["active"].as_bool().unwrap_or(false) {
                    "A"
                } else {
                    "B"
                }
                .to_string(),
                o["dominant_atom"]
                    .as_u64()
                    .map_or("-".to_string(), |a| a.to_string()),
            ]);
        }
        tables.push(("orbitals".to_string(), rows));
    }
    if wannier.is_object() {
        let mut rows = vec![[
            "spin",
            "index",
            "x_bohr",
            "y_bohr",
            "z_bohr",
            "spread_bohr2",
            "nearest_atom",
            "distance_bohr",
            "region",
        ]
        .map(String::from)
        .to_vec()];
        for channel in json_list(&wannier["spin_channels"]) {
            let tag = channel["spin"].as_str().unwrap_or("both").to_string();
            for (i, f) in json_list(&channel["functions"]).iter().enumerate() {
                let c: Vec<f64> = json_list(&f["center_bohr"])
                    .iter()
                    .filter_map(json_f64)
                    .collect();
                if c.len() != 3 {
                    continue;
                }
                rows.push(vec![
                    tag.clone(),
                    i.to_string(),
                    fixed(c[0], 4),
                    fixed(c[1], 4),
                    fixed(c[2], 4),
                    fixed(json_f64(&f["spread_bohr2"]).unwrap_or(0.), 4),
                    f["nearest_atom"]
                        .as_u64()
                        .map_or("-".to_string(), |a| a.to_string()),
                    fixed(json_f64(&f["distance_to_atom_bohr"]).unwrap_or(0.), 4),
                    if f["active"].as_bool().unwrap_or(false) {
                        "A"
                    } else {
                        "B"
                    }
                    .to_string(),
                ]);
            }
        }
        tables.push(("wannier".to_string(), rows));
    }
    Ok((fields, tables))
}

// ----------------------------------------------------------------------------------------------
// [OPTIMIZATION SETUP]: lineage, the search's controls, the backend

/// What a resumed run was restored from: the checkpoint path and the state it held.
#[derive(Clone, Debug)]
pub struct Resumed {
    pub path: String,
    pub operators: usize,
    pub parameters: usize,
    pub energy_ha: f64,
}

/// The lineage lines of a resumed run and the restored energy in `unit`, from which its first
/// `dE` is measured. The native resume raises on any mismatch of the Hamiltonian, so
/// `resume_same_hamiltonian` is a checked fact.
pub fn resumed(r: &Resumed, unit: &str) -> Result<(Fields, f64)> {
    let energy = from_hartree(r.energy_ha, unit)?;
    let mut fields = Fields::new();
    push(&mut fields, "resumed_from", r.path.clone());
    push(&mut fields, "restored_operators", r.operators.to_string());
    push(&mut fields, "restored_parameters", r.parameters.to_string());
    push(
        &mut fields,
        format!("restored_energy_{unit}"),
        fixed(energy, 10),
    );
    push(&mut fields, "resume_same_hamiltonian", boolean(true));
    Ok((fields, energy))
}

/// Operator labels a `start_operators` line names before it counts the rest.
pub const START_OPERATORS_SHOWN: usize = 8;

/// What a search with `transfer=True` carried into this geometry: whether the carried ansatz
/// survived its relaxation and why not, the overlap confidence and the carried pool indices
/// (`None` for the placeholder of a first geometry, which made no comparison).
#[derive(Clone, Debug)]
pub struct Transfer {
    pub accepted: bool,
    pub reason: String,
    pub confidence: f64,
    pub indices: Option<Vec<usize>>,
}

/// The `start` lines of a search that asked for `transfer=True`. The confidence is written
/// whenever the native comparison ran; the start energy is the relaxed energy of the carried
/// ansatz (`relaxed_ha`), an empty start's energy being the reference the block already owns.
pub fn transfer_start(
    t: &Transfer,
    relaxed_ha: Option<f64>,
    labels: &[String],
    unit: &str,
) -> Result<Fields> {
    let mut fields = Fields::new();
    let indices = t.indices.as_deref();
    if t.accepted {
        let count = indices.map_or(0, <[usize]>::len);
        push(
            &mut fields,
            "start",
            format!(
                "transferred ansatz ({count} operator{})",
                if count == 1 { "" } else { "s" }
            ),
        );
    } else {
        let reason = t.reason.split_whitespace().collect::<Vec<_>>().join(" ");
        push(&mut fields, "start", format!("empty ({reason})"));
    }
    if indices.is_some() {
        push(&mut fields, "transfer_confidence", fixed(t.confidence, 10));
    }
    if t.accepted {
        if let Some(energy) = relaxed_ha {
            push(
                &mut fields,
                format!("start_energy_{unit}"),
                fixed(from_hartree(energy, unit)?, 10),
            );
        }
        let names = indices
            .unwrap_or_default()
            .iter()
            .map(|&i| {
                labels
                    .get(i)
                    .map(String::as_str)
                    .ok_or(Error::Invalid(format!("no pool operator {i}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let shown = names
            .iter()
            .take(START_OPERATORS_SHOWN)
            .copied()
            .collect::<Vec<_>>()
            .join(" ");
        let more = names.len().saturating_sub(START_OPERATORS_SHOWN);
        push(
            &mut fields,
            "start_operators",
            if more > 0 {
                format!("{shown} (+{more} more)")
            } else {
                shown
            },
        );
    }
    Ok(fields)
}

/// The proposal model of a learned search (`valsqa`, `subspace-valsqa`): whether it was used,
/// why, and what happened to it between geometries.
#[derive(Clone, Debug)]
pub struct ProposalModel {
    pub ready: bool,
    pub reason: Option<String>,
    pub update: Option<String>,
}

/// The controls of a `vasqa` or `valsqa` chain as the native search received them (energies in
/// Hartree; the seed is the one the run drew when none was given).
#[derive(Clone, Debug)]
pub struct SearchSetup {
    pub max_steps: u64,
    pub max_length: u64,
    /// `insert`, `delete` and `replace`.
    pub move_weights: [f64; 3],
    /// Initial and final.
    pub temperatures_ha: [f64; 2],
    /// The curve between them: `geometric` or `logarithmic`.
    pub schedule: String,
    pub length_penalty_ha: f64,
    pub proposal: String,
    pub proposal_temperature: f64,
    pub position_temperature: f64,
    /// `Some` for a learned search only.
    pub proposal_model: Option<ProposalModel>,
    pub warm_start: bool,
    pub replace_start: String,
    pub screen_insertions: u64,
    pub record_directory: Option<String>,
    pub seed: u64,
    pub replicas: u64,
    pub replica_spacing: f64,
    /// `(transfer_threshold, transfer_steps)` of a run that asked for `transfer=True`.
    pub transfer: Option<(f64, Option<u64>)>,
    /// The cooling curve of a kept transferred start (`transfer_temperature`): its initial and
    /// final temperatures and its schedule's name; `None` when the run uses the main curve.
    pub transfer_annealing: Option<([f64; 2], String)>,
}

/// The search lines of `[OPTIMIZATION SETUP]`, energies in `unit`. What the transfer did is the
/// lineage's; only its options are written here.
pub fn search_setup(s: &SearchSetup, unit: &str) -> Result<Fields> {
    let energy = |ha: f64| -> Result<String> { Ok(general(from_hartree(ha, unit)?, 10)) };
    let weights = ["insert", "delete", "replace"]
        .iter()
        .zip(s.move_weights)
        .map(|(name, weight)| format!("{name} {}", g(weight)))
        .collect::<Vec<_>>()
        .join(", ");
    let mut fields = Fields::new();
    push(&mut fields, "max_steps", s.max_steps.to_string());
    push(&mut fields, "max_length", s.max_length.to_string());
    push(&mut fields, "move_weights", weights);
    push(
        &mut fields,
        format!("temperature_initial_{unit}"),
        energy(s.temperatures_ha[0])?,
    );
    push(
        &mut fields,
        format!("temperature_final_{unit}"),
        energy(s.temperatures_ha[1])?,
    );
    push(&mut fields, "temperature_schedule", s.schedule.clone());
    push(
        &mut fields,
        format!("length_penalty_{unit}"),
        energy(s.length_penalty_ha)?,
    );
    push(&mut fields, "proposal", s.proposal.clone());
    push(
        &mut fields,
        "proposal_temperature",
        g(s.proposal_temperature),
    );
    push(
        &mut fields,
        "position_temperature",
        g(s.position_temperature),
    );
    if let Some(model) = &s.proposal_model {
        push(
            &mut fields,
            "proposal_model",
            format!(
                "{} ({})",
                if model.ready { "ready" } else { "not used" },
                model.reason.as_deref().unwrap_or("None")
            ),
        );
        if let Some(update) = &model.update {
            push(&mut fields, "proposal_model_update", update.clone());
        }
    }
    push(&mut fields, "warm_start", boolean(s.warm_start));
    push(&mut fields, "replace_start", s.replace_start.clone());
    push(
        &mut fields,
        "screen_insertions",
        s.screen_insertions.to_string(),
    );
    if let Some(directory) = &s.record_directory {
        push(&mut fields, "record_directory", directory.clone());
    }
    push(&mut fields, "seed", s.seed.to_string());
    if s.replicas > 1 {
        push(&mut fields, "replicas", s.replicas.to_string());
        push(&mut fields, "replica_spacing", g(s.replica_spacing));
    }
    if let Some((threshold, steps)) = s.transfer {
        push(&mut fields, "transfer_threshold", g(threshold));
        if let Some(steps) = steps {
            push(&mut fields, "transfer_steps", steps.to_string());
        }
    }
    if let Some((temperatures, schedule)) = &s.transfer_annealing {
        push(
            &mut fields,
            format!("transfer_temperature_initial_{unit}"),
            energy(temperatures[0])?,
        );
        push(
            &mut fields,
            format!("transfer_temperature_final_{unit}"),
            energy(temperatures[1])?,
        );
        push(
            &mut fields,
            "transfer_temperature_schedule",
            schedule.clone(),
        );
    }
    Ok(fields)
}

/// How the state vector is held, for `state_vector_backend`. `dimension` (the number of states
/// the register holds) is asked for only when a state vector exists: a shot run keeps none.
pub fn backend_text(
    shots: u64,
    sparse: bool,
    sector: StateSector,
    qubits: usize,
    unit: &str,
    dimension: impl FnOnce() -> Result<usize>,
) -> Result<String> {
    if shots > 0 {
        return Ok(
            "none (shots > 0: every expectation value is measured on the device, no state vector)"
                .into(),
        );
    }
    let register = format!("2^{qubits}");
    let kind = if sparse { "sparse " } else { "" };
    let dimension = dimension()?;
    Ok(match sector {
        StateSector::Number => {
            format!("{kind}particle-number sector, {dimension} states of {register}")
        }
        StateSector::Symmetry { number, cut } => {
            let mut line = format!(
                "{kind}symmetry sector, {dimension} states of {register} (the number sector has \
                 {number})"
            );
            if let Some(cut) = cut {
                line += &format!("; {}", cut_text(&cut, unit)?);
            }
            line
        }
        StateSector::Register => {
            format!("{kind}full register, {dimension} amplitudes of {register}")
        }
    })
}

/// Which basis a state vector lives in, for [`backend_text`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StateSector {
    /// The whole `2^n` register.
    Register,
    /// The particle-number sector.
    Number,
    /// The number sector restricted to the reference's symmetry labels; `number` is the size of
    /// the number sector it is a part of and `cut` what its own Z2 search ignored (`None` on a
    /// tapered run, whose `Z2 tapering` line says it).
    Symmetry {
        number: usize,
        cut: Option<NoiseCut>,
    },
}

/// How the ansatz grows between the pool lines and the backend lines.
#[derive(Clone, Debug)]
pub enum Growth {
    /// A `vasqa`/`valsqa` chain: its controls.
    Search(Box<SearchSetup>),
    /// A growing (or fixed) ansatz: whether every parameter is re-optimized after a step,
    /// whether a step adds disjoint-support operators, and whether operators are pruned.
    Adapt {
        reoptimize_all: bool,
        tetris: bool,
        prune: bool,
    },
    /// A fixed ansatz (`vqe`, `subspace-vqe`): it neither grows nor searches, so the block has no
    /// pool or growth lines; its generators and circuit are the `[ANSATZ]` block's
    /// ([`ansatz_setup`]).
    Fixed,
}

/// The driver's lines of `[OPTIMIZATION SETUP]`: the pool, the float32 tolerance, the search or
/// growth lines, the state-vector backend and the device lines.
#[derive(Clone, Debug)]
pub struct OptimizerSetup {
    pub pool: String,
    pub pool_size: usize,
    /// What the point group did to the pool (`QuantumProblem::pool_pruning`), the one owner of the
    /// pruned count; `None` writes no line.
    pub pool_pruning: Option<mandacaru_quantum::symmetries::PoolPruning>,
    pub precision: String,
    /// The optimizer's `tol`, `None` when it has none.
    pub tolerance: Option<f64>,
    pub circuit_execution: bool,
    pub growth: Growth,
    /// `state_vector_backend` (`backend_text`).
    pub backend: String,
    pub device: Option<String>,
    pub provider: Option<String>,
    pub shots: u64,
}

/// The text of the `pool_point_group` line: how many pool generators the point group dropped and
/// by which of its generators, or why it dropped none. `pool_size` already counts what is left.
pub fn pool_pruning_text(pruning: &mandacaru_quantum::symmetries::PoolPruning) -> String {
    use mandacaru_quantum::symmetries::PoolPruning;
    match pruning {
        PoolPruning::Pruned {
            built,
            dropped,
            generators,
        } => format!(
            "{dropped} of {built} operators dropped: they change a character of the point-group \
             generator(s) {}",
            generators.join(", ")
        ),
        PoolPruning::Skipped(reason) => format!("none dropped: {reason}"),
    }
}

/// The `[OPTIMIZATION SETUP]` lines of the driver, energies in `unit`.
pub fn optimizer_setup(o: &OptimizerSetup, unit: &str) -> Result<Fields> {
    let mut fields = Fields::new();
    if !matches!(o.growth, Growth::Fixed) {
        push(&mut fields, "pool", o.pool.clone());
        push(
            &mut fields,
            "pool_class",
            mandacaru_quantum::pools::kind(&o.pool)?,
        );
        push(&mut fields, "pool_size", o.pool_size.to_string());
        if let Some(pruning) = &o.pool_pruning {
            push(&mut fields, "pool_point_group", pool_pruning_text(pruning));
        }
    }
    if o.precision == "float32" && !o.circuit_execution {
        if let Some(tolerance) = o.tolerance {
            push(
                &mut fields,
                "optimizer_tolerance",
                format!("{} Ha", g(tolerance)),
            );
        }
    }
    match &o.growth {
        Growth::Search(search) => fields.extend(search_setup(search, unit)?),
        Growth::Adapt {
            reoptimize_all,
            tetris,
            prune,
        } => {
            push(
                &mut fields,
                "reoptimize_all_parameters",
                boolean(*reoptimize_all),
            );
            push(
                &mut fields,
                "growth",
                if *tetris {
                    "tetris (disjoint-support operators per step)"
                } else {
                    "single (largest gradient)"
                },
            );
            push(&mut fields, "pruning", if *prune { "on" } else { "off" });
        }
        Growth::Fixed => {}
    }
    push(&mut fields, "state_vector_backend", o.backend.clone());
    push(
        &mut fields,
        "device",
        o.device.clone().unwrap_or_else(|| "None".into()),
    );
    push(
        &mut fields,
        "backend_provider",
        o.provider.clone().unwrap_or_else(|| "none".into()),
    );
    push(
        &mut fields,
        "circuit_execution",
        boolean(o.circuit_execution),
    );
    push(
        &mut fields,
        "shots",
        if o.shots > 0 {
            format!("{} (sampled expectation values)", o.shots)
        } else {
            "0 (exact expectation values)".into()
        },
    );
    Ok(fields)
}

/// The Hamiltonian-variational controls of a fixed `hva` ansatz (`ansatz={"name": "hva", ...}`).
#[derive(Clone, Debug)]
pub struct HvaSetup {
    pub layers: usize,
    /// `"exact"` (each group's exponential applied exactly) or `"trotter"`.
    pub evolution: String,
    pub order: usize,
    pub steps: usize,
}

/// The gate cost of the ansatz circuit compiled to `{CNOT, U}`, or why none was compiled.
#[derive(Clone, Debug)]
pub enum CircuitCost {
    Profiled {
        depth: u64,
        one_qubit_gates: u64,
        cnot_gates: u64,
        total_gates: u64,
    },
    NotProfiled(String),
}

/// A fixed ansatz as the run used it: its template, its generators in circuit order, the
/// reference it acts on and the cost of its circuit.
#[derive(Clone, Debug)]
pub struct AnsatzSetup {
    /// `"uccsd"` or `"hva"` (`request::ANSATZ_NAMES`).
    pub name: String,
    /// The operator pool the generators are drawn from.
    pub pool: String,
    pub include_singles: bool,
    pub hva: Option<HvaSetup>,
    /// Whether the state is the ordered product `prod_k exp(theta_k A_k)` (`trotter=True`, every
    /// HVA and every circuit run) or the exact exponential of the sum.
    pub product_form: bool,
    pub pool_pruning: Option<mandacaru_quantum::symmetries::PoolPruning>,
    /// The generator labels, in the order the circuit applies them.
    pub generators: Vec<String>,
    /// The qubits the reference determinant occupies.
    pub reference_qubits: Vec<usize>,
    pub circuit: CircuitCost,
}

/// The most generator labels `[ANSATZ]` lists; a longer ansatz lists these and how many follow.
pub const ANSATZ_LISTED_GENERATORS: usize = 24;

/// The `[ANSATZ]` lines of a fixed-ansatz run: the template, the generators, the reference and the
/// circuit with its depth and gate counts (the one owner of those three numbers).
pub fn ansatz_setup(a: &AnsatzSetup) -> Result<Fields> {
    let mut fields = Fields::new();
    let template = match (a.name.as_str(), &a.hva) {
        ("hva", Some(hva)) => format!(
            "hva (Hamiltonian variational ansatz, {} layer{} of the Hamiltonian's term groups)",
            hva.layers,
            if hva.layers == 1 { "" } else { "s" }
        ),
        ("uccsd", _) if a.include_singles => {
            "uccsd (unitary coupled-cluster singles and doubles)".to_string()
        }
        ("uccsd", _) => {
            "uccsd (unitary coupled-cluster doubles, include_singles=False)".to_string()
        }
        (name, _) => {
            return Err(Error::Invalid(format!(
                "unknown fixed ansatz {name:?}: expected uccsd or hva"
            )))
        }
    };
    push(&mut fields, "ansatz", template);
    if let Some(hva) = &a.hva {
        push(
            &mut fields,
            "hva_evolution",
            if hva.evolution == "trotter" {
                format!(
                    "trotter (order {}, {} step{} per group)",
                    hva.order,
                    hva.steps,
                    if hva.steps == 1 { "" } else { "s" }
                )
            } else {
                "exact (each group's exponential applied exactly)".to_string()
            },
        );
    } else {
        push(
            &mut fields,
            "operator_family",
            mandacaru_quantum::pools::kind(&a.pool)?,
        );
    }
    if let Some(pruning) = &a.pool_pruning {
        push(
            &mut fields,
            "operator_point_group",
            pool_pruning_text(pruning),
        );
    }
    push(
        &mut fields,
        "state_form",
        if a.product_form {
            "product prod_k exp(theta_k A_k), generators in the order listed"
        } else {
            "exp(sum_k theta_k A_k), applied exactly (trotter=True runs the ordered product)"
        },
    );
    let listed = a.generators.len().min(ANSATZ_LISTED_GENERATORS);
    let mut generators = a.generators[..listed].join(", ");
    if a.generators.len() > listed {
        generators.push_str(&format!(", and {} more", a.generators.len() - listed));
    }
    push(&mut fields, "generators", generators);
    push(
        &mut fields,
        "reference_state",
        if a.reference_qubits.is_empty() {
            "Hartree-Fock (no occupied qubit)".to_string()
        } else {
            format!(
                "Hartree-Fock, X on qubit{} {}",
                if a.reference_qubits.len() == 1 {
                    ""
                } else {
                    "s"
                },
                a.reference_qubits
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        },
    );
    push(
        &mut fields,
        "circuit",
        if a.product_form && a.hva.as_ref().is_none_or(|h| h.evolution == "trotter") {
            "reference X gates, then one exp(theta_k A_k) per generator, in {CNOT, U}"
        } else {
            "the product a device runs: reference X gates, one exp(theta_k A_k) per generator"
        },
    );
    match &a.circuit {
        CircuitCost::Profiled {
            depth,
            one_qubit_gates,
            cnot_gates,
            total_gates,
        } => {
            push(&mut fields, "circuit_depth", depth.to_string());
            push(&mut fields, "one_qubit_gates", one_qubit_gates.to_string());
            push(&mut fields, "cnot_gates", cnot_gates.to_string());
            push(&mut fields, "total_gates", total_gates.to_string());
        }
        CircuitCost::NotProfiled(reason) => {
            push(
                &mut fields,
                "circuit_cost",
                format!("not compiled: {reason}"),
            );
        }
    }
    Ok(fields)
}

/// What a search chain did, for the summary: the energy of the state it ended on (already in
/// `unit`), accepted over proposed moves per kind, the architectures it evaluated and, with
/// replicas, the accepted over attempted exchanges.
#[derive(Clone, Debug)]
pub struct SearchSummary {
    pub final_energy: f64,
    /// `(move, accepted, proposed)` in the chain's order.
    pub acceptance: Vec<(String, u64, u64)>,
    pub architectures: u64,
    pub replica_swaps: Option<(u64, u64)>,
    /// Whether the ansatz this geometry returned differs from the one it was handed (the
    /// canonical operator sequences compare unequal, or the transfer was refused or not kept);
    /// `None` for a run without `transfer=True`.
    pub architecture_changed: Option<bool>,
}

/// The lines a search adds to the summary. `final_energy` is not the `optimal_energy` when the
/// best ansatz came earlier (or a length penalty made a shorter one the optimum).
pub fn search_summary(s: &SearchSummary, unit: &str) -> Fields {
    let moves = s
        .acceptance
        .iter()
        .map(|(name, taken, tried)| format!("{name} {taken}/{tried}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut fields = Fields::new();
    push(
        &mut fields,
        format!("final_energy_{unit}"),
        fixed(s.final_energy, 10),
    );
    push(&mut fields, "acceptance_by_move", moves);
    push(
        &mut fields,
        "num_architectures",
        s.architectures.to_string(),
    );
    if let Some(changed) = s.architecture_changed {
        push(&mut fields, "architecture_changed", boolean(changed));
    }
    if let Some((taken, tried)) = s.replica_swaps {
        push(&mut fields, "replica_swaps", format!("{taken}/{tried}"));
    }
    fields
}
