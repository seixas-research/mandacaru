//! The `[SYMMETRY]` block of a run: deciding the magnetic, spin-orbit and time-reversal flags
//! from the run's spin state and initial moments, then delegating to the periodic or molecular
//! symmetry reporter.

use super::Fields;
use mandacaru_math::{Context, Result};

/// Threshold above which a magnetization or initial atomic moment is treated as nonzero.
pub const MOMENT_TOLERANCE: f64 = 1e-4;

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
    /// Whether periodic symmetry reduction was requested.
    pub periodic_symmetry: bool,
    /// Number of crystal symmetry operations kept by the setup, if any.
    pub kept_operations: Option<usize>,
}

/// The derived symmetry flags that govern point/space, magnetic and double-group reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymmetryFlags {
    pub magnetic: bool,
    pub spin_orbit: bool,
    pub time_reversal: bool,
    pub kmesh_reduced: bool,
}

/// Decide the magnetic, spin-orbit, time-reversal and k-mesh-reduction flags for `[SYMMETRY]`.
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
    let kmesh_reduced = input.kept_operations.is_some() || input.periodic_symmetry;
    SymmetryFlags {
        magnetic,
        spin_orbit,
        time_reversal,
        kmesh_reduced,
    }
}

/// Build the `[SYMMETRY]` block's keyed lines for a periodic or molecular system.
pub fn symmetry_fields(ctx: &Context, input: &SymmetryLogInput<'_>) -> Result<Fields> {
    let flags = symmetry_flags(input);
    let is_periodic = input.pbc.iter().any(|&flag| flag);
    if is_periodic {
        let labels: Vec<u32> = input.numbers.iter().map(|&z| u32::from(z)).collect();
        return mandacaru_periodic::space_group::report::crystal_symmetry_fields(
            ctx,
            input.lattice_rows,
            input.positions_bohr,
            &labels,
            input.moments,
            mandacaru_periodic::space_group::report::SymmetryReportFlags {
                magnetic: flags.magnetic,
                spinor: flags.spin_orbit,
                time_reversal: flags.time_reversal,
                kmesh_reduced: flags.kmesh_reduced,
                kept_operations: input.kept_operations,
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
