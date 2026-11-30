//! The `[SYMMETRY]` block of a run: deciding the magnetic, spin-orbit and time-reversal flags
//! from the run's spin state and initial moments, then delegating to the periodic or molecular
//! symmetry reporter.

use super::Fields;
use mandacaru_math::{Context, Result};
use mandacaru_periodic::setup::kmesh::KMeshReport;
use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};

/// Threshold above which a magnetization or initial atomic moment is treated as nonzero: the
/// detection's moment tolerance, the one owner.
pub use mandacaru_periodic::space_group::MOMENT_TOLERANCE;

/// Inputs that determine the `[SYMMETRY]` block of a run.
#[derive(Clone, Debug)]
pub struct SymmetryLogInput<'a> {
    /// Unit-cell lattice vectors as rows (Bohr).
    pub lattice_rows: [[f64; 3]; 3],
    /// Atomic Cartesian positions (Bohr).
    pub positions_bohr: &'a [[f64; 3]],
    /// Atomic numbers.
    pub numbers: &'a [u8],
    /// Periodicity flags along the three lattice vectors.
    pub pbc: [bool; 3],
    /// Calculation method name (e.g. `"ghf"`, `"dft"`, `"rhf"`).
    pub method: &'a str,
    /// Number of spin channels (`1` or `2`).
    pub spins: usize,
    /// `(alpha, beta)` electron counts, when known.
    pub num_particles: Option<[usize; 2]>,
    /// Converged total magnetization, when known.
    pub magnetization: Option<f64>,
    /// Initial atomic magnetic moments as 3-vectors (collinear moments placed along `z`).
    pub moments: Option<&'a [[f64; 3]]>,
    /// Whether noncollinear moment vectors were explicitly provided.
    pub has_noncollinear: bool,
    /// Whether the calculation was requested as unrestricted.
    pub unrestricted: bool,
    /// Whether spin-orbit / spinor mode is active.
    pub spin_orbit: bool,
    /// What the crystal's setup did with its k mesh (the counts it holds), `None` when there is no
    /// setup record. The request for symmetry is not an input: the block reports the outcome.
    pub kmesh: Option<KMeshReport>,
}

/// The derived symmetry flags that govern point/space, magnetic and double-group reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymmetryFlags {
    pub magnetic: bool,
    pub spin_orbit: bool,
    pub time_reversal: bool,
}

/// Decide the magnetic, spin-orbit and time-reversal flags for `[SYMMETRY]`. The time reversal
/// here is the run's physical one (the double-group and magnetic lines); what the k mesh did with
/// it is the setup's record (`KMeshReport::time_reversal`), never this request-derived flag.
pub fn symmetry_flags(input: &SymmetryLogInput<'_>) -> SymmetryFlags {
    let moments_nonzero = input
        .moments
        .is_some_and(|vecs| vecs.iter().flatten().any(|v| v.abs() > MOMENT_TOLERANCE));
    let is_ghf = input.method.eq_ignore_ascii_case("ghf");
    let spin_orbit = input.spin_orbit || is_ghf || input.has_noncollinear;
    let magnetic = input.unrestricted
        || input.spins > 1
        || input.num_particles.is_some_and(|[a, b]| a != b)
        || input
            .magnetization
            .is_some_and(|m| m.abs() > MOMENT_TOLERANCE)
        || moments_nonzero;
    let time_reversal = !(magnetic && spin_orbit);
    SymmetryFlags {
        magnetic,
        spin_orbit,
        time_reversal,
    }
}

/// Build the `[SYMMETRY]` block's keyed lines for a periodic or molecular system.
pub fn symmetry_fields(ctx: &Context, input: &SymmetryLogInput<'_>) -> Result<Fields> {
    let flags = symmetry_flags(input);
    let is_periodic = input.pbc.iter().any(|&flag| flag);
    if is_periodic {
        // The setup's own detection (`space_group::detect`: the same function and tolerances), so
        // the block names the group the calculation used.
        let species: Vec<u32> = input.numbers.iter().map(|&z| u32::from(z)).collect();
        let structure =
            Structure::from_positions(input.lattice_rows, input.positions_bohr, &species)?;
        let tolerances = Tolerances::DEFAULT;
        let magnetism = Magnetism::of(flags.spin_orbit, input.moments.unwrap_or(&[]), &tolerances)?;
        let detection = detect(ctx, &structure, &magnetism, tolerances)?;
        return mandacaru_periodic::space_group::report::crystal_symmetry_fields(
            &detection,
            &structure,
            mandacaru_periodic::space_group::report::SymmetryReportFlags {
                magnetic: flags.magnetic,
                spinor: flags.spin_orbit,
                time_reversal: flags.time_reversal,
                kmesh: input.kmesh,
            },
        );
    }
    mandacaru_molecular::symmetry::molecular_symmetry_fields(
        input.positions_bohr,
        input.numbers,
        input.moments,
        flags.magnetic,
        flags.spin_orbit,
    )
}
