//! The self-consistent Kohn-Sham solution of an all-electron crystal on the atom-centered grid:
//! Bloch sums of the basis at the grid points, Hartree and nuclear potentials by the lattice
//! multipole/Ewald split, semilocal exchange-correlation at the points, and the generalized
//! Hermitian eigenproblem at every k-point.
use super::{
    bloch::{self, Bloch, BlochTable, Cx, CHUNK},
    ewald::Electrostatics,
    flip::Flip,
    grid::PeriodicGrid,
    lattice::{self, Cell, KPoint},
    nonlocal,
    symmetry::{spin_class, Stars},
};
use crate::atom_centered::grid::Level;
use crate::{invalid, real::MolecularReal};
use fock::Pass;
use mandacaru_basis::Basis;
use mandacaru_communications::{Payload, WireRef};
use mandacaru_math::{
    linalg::eigen,
    smearing::{fermi_gapped as fermi, Smearing},
    Context, Result,
};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use rayon::prelude::*;

pub(super) type Matrix<R> = DMatrix<Complex<R>>;

#[derive(Clone, Debug)]
pub struct Options {
    pub functional: String,
    pub mesh: [usize; 3],
    /// The axes along which the crystal is not periodic (a chain or a layer): the Coulomb
    /// interaction is truncated there, the mesh has one point, and the stress is that of the
    /// periodic directions.
    pub isolated: [bool; 3],
    /// Fermi-Dirac width (Hartree); zero fills the lowest bands (an even electron count).
    pub smearing: f64,
    /// The occupation function the width `smearing` belongs to (Fermi-Dirac, Gaussian or
    /// Methfessel-Paxton); the energy is the matching free energy and the forces and stress follow it.
    pub scheme: Smearing,
    /// The divergence treatment of a screened exact exchange: `true` averages the kernel over the
    /// Voronoi sphere of the cell's k-point (Gygi-Baldereschi) where the default takes its point
    /// limit; the two approach the isolated-system limit from either side of it.
    pub gygi_baldereschi: bool,
    /// The caller adds the second-order correlation of a double-hybrid functional
    /// (`Solid::second_order`) to the energy of the converged state; without it a double hybrid
    /// raises, so that no energy leaves without its correlation.
    pub second_order: bool,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub charge: f64,
    /// The total magnetic moment (`N_up - N_down`): a collinear spin-polarized solution with the
    /// two spin populations fixed; `None` is the spin-restricted solution.
    pub moment: Option<f64>,
    /// The reach of the rVV10 pair sum over the lattice images (Bohr; the kernel is switched off
    /// over its last two).
    pub nonlocal_reach: f64,
    /// Use the space group of the crystal: the grid is invariant under it, only the irreducible
    /// k-points are solved, the density is averaged over the operations, the Hartree potential and
    /// its adjoint are evaluated at the irreducible points only, and the forces and stress sweep
    /// them too. The solution is the symmetric one (a spin-polarized state that would break the
    /// group is kept symmetric; the group is the operations that keep the start moments); a
    /// hybrid functional (one k-point) builds its exact exchange and Hartree map on the pair
    /// classes and irreducible points of the group while its occupied space is invariant. The driver reads this option when it
    /// builds the solid (`Solid::with_symmetry`).
    pub symmetry: bool,
    /// The distance (Bohr) within which an operation must map every atom onto an atom.
    pub symmetry_tolerance: f64,
    /// A hybrid functional on a k mesh whose exact exchange is the Coulomb-metric density fit is
    /// sampled on the mesh itself (Bloch auxiliary functions per wave vector `k - k'`). `true`
    /// folds the mesh into its Gamma supercell instead, the route of the pair densities: the two
    /// are the same sum of the same pair densities.
    pub fold_mesh: bool,
    /// The initial magnetic moment of each atom: unequal starts bias the first iterations of the
    /// two spin channels toward them (an antiferromagnetic start); the populations stay those of
    /// `moment`.
    pub starts: Vec<f64>,
    /// A collinear spin-polarized solution whose two spin populations are free: the spin channels
    /// share one Fermi level (needs a smearing width) and the moment is the self-consistent one.
    /// Ignored when `moment` fixes it.
    pub free_moment: bool,
    /// The axes of the mesh shifted by half a spacing (an even Monkhorst-Pack mesh).
    pub shifted: [bool; 3],
    /// The spinor (noncollinear, spin-orbit) solution: two-component bands on every k-point
    /// with the scalar-relativistic spin-orbit operator (`Solid::solve_spinor`). A solid built
    /// with the space group uses the double group (irreducible k-points, the space-group
    /// average of the scalar density) when no moment is started.
    pub spinor: bool,
    /// The starting magnetic moment vector of each atom of a spinor solution (empty: none).
    pub spinor_starts: Vec<[f64; 3]>,
    /// The `hubbard_u` request: the Loewdin shells of the named elements get the `+U` correction
    /// (`Solid::with_hubbard` builds them; the driver applies this field).
    pub hubbard: Option<mandacaru_models::hubbard_request::Request>,
    /// A uniform shift (Hartree) of every shell of an element (the symbol): the perturbation of
    /// the linear response of `U` (`driver::hubbard_response`). Empty: none.
    pub hubbard_shift: Vec<(String, f64)>,
    /// The Fock matrices an SCF starts from, one per block (a previous run's `Output::fock`, the
    /// real and imaginary parts interleaved column-major); empty: the core Hamiltonian.
    pub guess: StateBlocks,
    /// The file the converged state is written to (`driver::solve_with_forces`).
    pub save_state: Option<std::path::PathBuf>,
    /// The file the SCF starts from (the state a run of the same problem saved).
    pub load_state: Option<std::path::PathBuf>,
    /// Optional implicit continuum solvent (SCCS-GPE reaction field).
    pub solvent: Option<mandacaru_periodic::solvation::SolventModel>,
    /// Multi-level `NAO` integration-grid SCF strategy (`Off`, `Cascadic`, or `VCycle`).
    pub multigrid_scf: crate::MultigridScf,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            functional: "lda".into(),
            mesh: [1, 1, 1],
            isolated: [false; 3],
            smearing: 0.,
            scheme: Smearing::FermiDirac,
            gygi_baldereschi: false,
            second_order: false,
            tolerance: 1e-8,
            max_iterations: 60,
            charge: 0.,
            moment: None,
            nonlocal_reach: nonlocal::REACH,
            symmetry: false,
            symmetry_tolerance: 1e-6,
            fold_mesh: false,
            starts: vec![],
            free_moment: false,
            shifted: [false; 3],
            spinor: false,
            spinor_starts: vec![],
            hubbard: None,
            hubbard_shift: vec![],
            guess: StateBlocks::default(),
            save_state: None,
            load_state: None,
            solvent: None,
            multigrid_scf: crate::MultigridScf::Off,
        }
    }
}

impl Options {
    /// The same run in the gas phase.
    pub(crate) fn without_solvent(&self) -> Self {
        Self {
            solvent: None,
            ..self.clone()
        }
    }
}

/// One completed SCF iteration of a periodic all-electron solve (energies in Hartree).
#[derive(Clone, Debug)]
pub struct ScfRow {
    pub iteration: usize,
    pub energy: f64,
    pub delta: Option<f64>,
    pub residual: f64,
    pub moment: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Output {
    /// The total energy (the free energy when smeared).
    pub energy: f64,
    pub kinetic: f64,
    pub electron_nuclear: f64,
    pub hartree: f64,
    pub exchange_correlation: f64,
    pub nuclear_repulsion: f64,
    pub entropy_term: f64,
    /// The scaled second-order correlation of a double-hybrid functional, included in `energy`.
    pub second_order: f64,
    /// The exact-exchange energy of a hybrid functional (Hartree), isolated-hole term included.
    pub exact_exchange: f64,
    /// The `+U` energy (Hartree; zero without a request) and the occupation matrices of its shells.
    pub hubbard_energy: f64,
    pub hubbard: Vec<HubbardOccupation>,
    /// The density integrated on the grid: the electron count the quadrature sees.
    pub grid_electrons: f64,
    /// The partial charge of each atom of the cell: its nuclear charge minus the density integrated
    /// over its cell of Becke's partition with the atomic-size adjustment (`solid/charges.rs`).
    pub atomic_charges: Vec<f64>,
    /// The Mulliken charge of each atom: nuclear charge minus the gross population of its basis
    /// functions, summed over the k-points and spins.
    pub mulliken_charges: Vec<f64>,
    /// The Mulliken spin population (up minus down gross electrons) of each atom (empty unless two spin channels).
    pub mulliken_spin: Vec<f64>,
    /// The total magnetic moment `N_up - N_down` of the occupations (0 for a restricted state).
    pub magnetic_moment: f64,
    pub fermi: f64,
    pub iterations: usize,
    /// The operations of the space group the solution used (1: the full set of points); for a
    /// hybrid, the order of the group of the grid (its exact exchange runs on the pair classes of
    /// the group while the occupied space is invariant, its derivatives sweep the irreducible
    /// points).
    pub symmetry_operations: usize,
    /// The spin-flip operations of the magnetic space group (operations that reverse every moment
    /// and relate the two spin channels) the solution used: 0 when the down channel was solved
    /// by itself.
    pub spin_flip_operations: usize,
    /// The operations combined with time reversal (antiunitary) of the magnetic space group of a
    /// noncollinear state the solution used (`symmetry_operations` counts the unitary ones).
    pub antiunitary_operations: usize,
    /// The spin-orbit energy `sum f <psi| H_so |psi>` of a spinor state (zero otherwise).
    pub spin_orbit: f64,
    /// What an explicit `multigrid_scf` request did.
    pub multigrid: Option<crate::scf::MultigridNote>,
    /// What the spinor eigensolves of a crystal did (blocks of the double group of each k-point,
    /// Kramers pairs, the seconds of the blocked and the whole solves; empty for other routes).
    pub eigensolve: crate::atom_centered::double_group::EigensolveReport,
    /// The Fock matrices of the last iteration, one per block (interleaved real and imaginary
    /// parts, column-major): the state a later run starts from.
    pub fock: StateBlocks,
    pub converged: bool,
    /// The eigenvalues of every k-point of the list the solid was built on (Hartree), channel
    /// major; a point the space group relates to another takes that point's levels.
    pub eigenvalues: Vec<Vec<f64>>,
    /// That k list with its weights.
    pub kpoints: Vec<([f64; 3], f64)>,
    /// The irreducible k-points the orbitals were solved at, with the weight of their stars.
    pub irreducible_kpoints: Vec<([f64; 3], f64)>,
    /// The scaled-ZORA levels and total-energy correction of a scalar-relativistic basis.
    pub scaled_zora: Option<ScaledZora>,
    /// Integration grid point count, orbital count, working Bloch buffer size (MiB) and per-step
    /// SCF history (energies in Hartree) for structured run logging.
    pub grid_points: usize,
    /// The points at which the exact exchange of the solve evaluated pair potentials, summed over
    /// the pairs: the deterministic measure of what a group or a k mesh saves (zero without exact
    /// exchange).
    pub exchange_points: usize,
    /// The grid points swept for the matrix elements of the collinear Fock builds, summed over
    /// the builds, k-points and spin channels: the deterministic measure of what the k-points and
    /// points irreducible under a group save.
    pub collinear_sweep_points: usize,
    pub orbitals: usize,
    pub bloch_memory_mib: f64,
    pub scf_iterations: Vec<ScfRow>,
    /// Implicit continuum solvation summary (present when solved with `options.solvent`).
    pub solvation: Option<mandacaru_periodic::solvation::SolvationState>,
}

/// The scaled-ZORA correction of a converged crystal state (Hartree): the levels
/// `eps / (1 + S)` per k-point block and the first-order energy `-sum w f eps S / (1 + S)`, with
/// `S = int k^2 / (4 c^2) |grad psi|^2`. The forces and the stress follow the unscaled energy.
#[derive(Clone, Debug)]
pub struct ScaledZora {
    pub eigenvalues: Vec<Vec<f64>>,
    pub correction: f64,
}

/// The converged orbitals, occupations and point fields of a solution.
#[derive(Clone)]
pub struct State<R: MolecularReal> {
    pub coefficients: Vec<Matrix<R>>,
    pub occupations: Vec<Vec<R>>,
    pub eigenvalues: Vec<Vec<R>>,
    /// The (symmetrized) Hartree potential at the points.
    pub hartree: Vec<R>,
    pub scalar: Vec<Vec<R>>,
    pub vector: Vec<[Vec<R>; 3]>,
    /// `dE/d tau` per channel at the points (empty unless the functional is a meta-GGA).
    pub tau_slope: Vec<Vec<R>>,
    pub energy_density: Vec<R>,
    pub channels: usize,
    pub adjoint_density: Vec<R>,
    /// The gradient of the total density at the points (empty unless the functional has the
    /// rVV10 pair term) and the parameter of that term.
    pub total_gradient: Vec<Vec<R>>,
    pub nonlocal_b: Option<f64>,
    pub nonlocal_reach: f64,
    /// The exact-exchange fraction of a hybrid functional (zero for a semilocal one).
    pub exchange_fraction: f64,
    /// The range separation of a screened hybrid (zero: the Coulomb kernel).
    pub exchange_omega: f64,
    /// The spin degeneracy of the occupations (2 for one spin-restricted channel, else 1).
    pub degeneracy: f64,
    /// Implicit continuum solvation fields at the converged state (for analytic forces/stress).
    pub solvation: Option<super::solvation::CrystalSolvationEval>,
}

pub struct Solid<R: MolecularReal> {
    pub grid: PeriodicGrid<R>,
    pub numbers: Vec<u8>,
    /// The atom each basis function sits on.
    pub(super) function_atom: Vec<usize>,
    /// The nuclear charge of each atom (zero for a ghost atom).
    pub charges: Vec<f64>,
    /// The k-points the orbitals are solved at: the irreducible ones of the space group, with the
    /// weight of their stars (the whole list when the group is the identity).
    pub kpoints: Vec<KPoint>,
    /// The k list the solid was built on.
    pub full_kpoints: Vec<KPoint>,
    /// For each point of `full_kpoints`, the index into `kpoints` of its star.
    pub star: Vec<usize>,
    pub(super) weight: Vec<R>,
    pub(super) bloch: BlochTable<R>,
    /// The atomic ZORA kernel at the points (empty: nonrelativistic).
    pub(super) kernel: Vec<R>,
    pub(super) es: Electrostatics<R>,
    /// The short-range electrostatics of a range-separated hybrid, built when one is solved.
    pub(super) screened: std::sync::OnceLock<Electrostatics<R>>,
    /// The Hartree-map data of the wave vectors of the exact exchange on a k mesh, per kernel and
    /// wave vector (built at first use, kept for every SCF iteration).
    pub(super) waves: super::exact_k::Waves<R>,
    /// The mesh of the exact exchange on a k mesh (built at first use).
    pub(super) pairs: std::sync::OnceLock<super::exact_k::PairMesh<R>>,
    /// Whether the state has time reversal (`k ~ -k`): every state without a noncollinear
    /// magnetization.
    pub(super) time_reversal: bool,
    overlap: Vec<Matrix<R>>,
    kinetic: Vec<Matrix<R>>,
    nuclear: Vec<Matrix<R>>,
    /// The space group the grid is invariant under, with the images of the points (None: the
    /// plain grid).
    pub(crate) sym: Option<super::grid::Symmetric>,
    /// The operations of the rows of `sym` (the lattice data the double group's Bloch
    /// representation is built from).
    pub(super) operations: Vec<super::symmetry::Operation>,
    /// The shells of the basis by atom (None: no group, or the basis is not laid out in shells):
    /// the layout the orbital lift of an operation is built on.
    pub(super) lift_shells: Option<Vec<Vec<Vec<usize>>>>,
    /// Set while the exact exchange of a pseudo-state with signed band weights runs (the
    /// excited-state gradient, [`Self::signed_weights`]); `used_bands` then keeps the negative
    /// ones.
    pub(super) signed: std::sync::atomic::AtomicBool,
    /// The spin-flip operations of an antiferromagnet (None: the group has none, or the basis is
    /// not laid out in shells).
    pub(super) flip: Option<Flip<R>>,
    /// The context the lazily built atomic sizes of the charge partition are solved in.
    pub(super) ctx: Context,
    /// The density fit of the exact exchange (the `"fit"` entry of the basis): its auxiliary
    /// functions and their tables.
    pub(super) fit: Option<super::ri::Fit<R>>,
    /// The Coulomb term and the two-body tensor are the fit's (a quantum method, see `fitted`);
    /// otherwise the fit is the exact exchange's alone.
    pub(super) fit_coulomb: bool,
    /// The size of each cell atom for the charge partition (built at first use).
    radii: std::sync::OnceLock<Vec<f64>>,
    /// The space group was built for start moment vectors (`with_magnetic_symmetry`): its
    /// unitary operations keep them as axial vectors.
    pub(super) axial: bool,
    /// The operations of the crystal that the start moments break (0 without a space group).
    pub(super) broken_operations: usize,
    /// The `+U` shells of the cell (None: no request).
    hubbard: Option<hubbard::CrystalHubbard<R>>,
    /// The little group of each k-point on the point sweeps (built at first use).
    k_groups: std::sync::OnceLock<Vec<Option<kgroups::KGroup<R>>>>,
    /// The work of the collinear Fock builds (`Output::collinear_sweep_points`).
    collinear_sweep_points: std::sync::atomic::AtomicUsize,
    /// Lazy reaction-field solvation workspace (initialized on first call when `options.solvent` is set).
    pub(super) solvation: std::sync::OnceLock<super::solvation::CrystalSolvation>,
}

mod bands;
mod charges;
mod density_quadrature;
mod embedding;
pub use embedding::EmbeddingReport;
mod embedding_gradient;
pub(crate) use embedding::diis_gamma;
pub(crate) use embedding_gradient::Densities;
pub(crate) use spinor_embedding::{
    pair_population, partition_pairs, quaternion_of, quaternion_units, PairPartition,
};
pub(crate) use spinor_model::kramers_orthonormalize;
pub(crate) use variational::factorized_density;
mod field;
mod finite_size;
mod fitted;
pub use finite_size::FiniteSizeData;
mod fock;
mod hubbard;
mod kgroups;
pub use hubbard::{HubbardOccupation, ShellGroup};
pub(in crate::atom_centered::periodic) use kgroups::KGroup;
pub(in crate::atom_centered::periodic) mod blocks;
mod model;
mod spinor;
mod spinor_embedding;
mod spinor_embedding_gradient;
mod spinor_model;
mod spinor_multigrid;
pub(in crate::atom_centered::periodic) use spinor::assemble;
pub use spinor::SpinorState;
pub mod realtime;
mod variational;

/// The start moments an operation of the space group is tested against.
#[derive(Clone, Copy)]
enum Moments<'a> {
    /// One signed moment per atom (a collinear state).
    Collinear(&'a [f64]),
    /// One moment vector per atom (a noncollinear state).
    Vector(&'a [[f64; 3]]),
}

impl Moments<'_> {
    /// The absolute tolerance of the moment match: relative to the largest start moment, at the
    /// square root of the precision (moments rotated by hand and rounded must still match).
    fn tolerance<R: MolecularReal>(&self) -> f64 {
        let relative = if std::mem::size_of::<R>() == 4 {
            f64::from(f32::EPSILON).sqrt()
        } else {
            f64::EPSILON.sqrt()
        };
        let largest = match self {
            Moments::Collinear(starts) => starts.iter().fold(0., |a: f64, v| a.max(v.abs())),
            Moments::Vector(starts) => starts.iter().flatten().fold(0., |a: f64, v| a.max(v.abs())),
        };
        relative * largest
    }

    /// `Some(false)`: the operation keeps the moments (unitary); `Some(true)`: it reverses them
    /// (a spin flip, or the operation combined with time reversal); `None`: it breaks the state.
    /// `tolerance` is [`Moments::tolerance`].
    fn class(&self, op: &super::symmetry::Operation, tolerance: f64) -> Option<bool> {
        match self {
            Moments::Collinear(starts) => spin_class(op, starts, tolerance),
            Moments::Vector(starts) => {
                if starts.len() != op.partner.len() {
                    return Some(false);
                }
                let s = op.rotation;
                let det = s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1])
                    - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0])
                    + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0]);
                let axial = |m: [f64; 3]| -> [f64; 3] {
                    std::array::from_fn(|i| det * (0..3).map(|j| s[i][j] * m[j]).sum::<f64>())
                };
                let maps = |sign: f64| {
                    op.partner.iter().enumerate().all(|(i, p)| {
                        let r = axial(starts[i]);
                        (0..3).all(|c| (starts[*p][c] - sign * r[c]).abs() <= tolerance)
                    })
                };
                if maps(1.) {
                    Some(false)
                } else {
                    maps(-1.).then_some(true)
                }
            }
        }
    }
}

/// The aufbau filling without smearing of one spin channel, `filled` bands per cell: the fraction
/// (zero to one) of every band of every k-point and the highest filled level. Each k-point fills
/// its lowest `filled` bands, or, with `global`, the mesh fills its levels lowest first whatever
/// their k-point, as its folded supercell does (equal levels in the order of the list; a star of
/// the reduced mesh that does not fit whole takes the fraction left).
fn aufbau<R: MolecularReal>(
    levels: &[Vec<R>],
    weights: &[R],
    filled: usize,
    global: bool,
) -> (Vec<Vec<R>>, R) {
    let mut top = levels[0][0];
    if !global {
        let fractions = levels
            .iter()
            .map(|e| {
                (0..e.len())
                    .map(|i| if i < filled { R::ONE } else { R::ZERO })
                    .collect()
            })
            .collect();
        if filled > 0 {
            for e in levels {
                if e[filled - 1] > top {
                    top = e[filled - 1];
                }
            }
        }
        return (fractions, top);
    }
    let mut order: Vec<(usize, usize)> = levels
        .iter()
        .enumerate()
        .flat_map(|(k, e)| (0..e.len()).map(move |i| (k, i)))
        .collect();
    order.sort_by(|a, b| {
        levels[a.0][a.1]
            .partial_cmp(&levels[b.0][b.1])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut fractions: Vec<Vec<R>> = levels.iter().map(|e| vec![R::ZERO; e.len()]).collect();
    let mut left = R::constant(filled as f64);
    // The weights are multiples of one over the mesh: this is the rounding of their sum.
    let slack = R::constant(1e-3);
    for (k, i) in order {
        let w = weights[k];
        if left <= slack * w {
            break;
        }
        fractions[k][i] = if left >= (R::ONE - slack) * w {
            R::ONE
        } else {
            left / w
        };
        left -= w;
        top = levels[k][i];
    }
    (fractions, top)
}

pub(super) fn hermitian<R: MolecularReal>(a: &Matrix<R>) -> Matrix<R> {
    (a + a.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO))
}

/// Real orbitals at the Gamma point: each band gets the phase that makes its largest component
/// real, so a pair density is real unless a degenerate set mixes complex combinations.
fn real_phase<R: MolecularReal>(orbitals: &mut Matrix<R>) {
    for mut column in orbitals.column_iter_mut() {
        let largest = column
            .iter()
            .copied()
            .fold(Complex::new(R::ZERO, R::ZERO), |a, z| {
                if z.norm_sqr() > a.norm_sqr() * R::constant(1.0001) {
                    z
                } else {
                    a
                }
            });
        let norm = largest.norm_sqr().root();
        if norm > R::ZERO {
            let phase = largest.conj() * Complex::new(R::ONE / norm, R::ZERO);
            for z in column.iter_mut() {
                *z *= phase;
            }
        }
    }
}

/// The Fock blocks of a state, in the scalar type of the solve that made them (a float32 state is
/// held, written and read as float32 numbers, never widened).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum StateBlocks {
    #[default]
    Empty,
    F32(Vec<Vec<f32>>),
    F64(Vec<Vec<f64>>),
}

impl StateBlocks {
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of blocks.
    pub fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::F32(blocks) => blocks.len(),
            Self::F64(blocks) => blocks.len(),
        }
    }

    /// The length of block `index`.
    pub fn block_len(&self, index: usize) -> usize {
        match self {
            Self::Empty => 0,
            Self::F32(blocks) => blocks[index].len(),
            Self::F64(blocks) => blocks[index].len(),
        }
    }
}

fn flatten<R: MolecularReal>(a: &Matrix<R>) -> Vec<R> {
    a.iter().flat_map(|z| [z.re, z.im]).collect()
}

/// The matrices of the blocks of a saved state (`size` x `size` each), or an error when the state
/// belongs to another count of blocks or functions.
pub(super) fn blocks_of<R: MolecularReal>(
    guess: &StateBlocks,
    count: usize,
    size: usize,
) -> Result<Vec<Matrix<R>>> {
    if guess.len() != count || (0..count).any(|b| guess.block_len(b) != 2 * size * size) {
        return Err(invalid(
            "the saved state has another count of blocks or basis functions than this crystal",
        ));
    }
    let numbers = |payload: Payload| {
        R::wire_take(payload).map_err(|_| {
            invalid("the saved state is of another float type than this solve (float32 or float64)")
        })
    };
    let blocks: Vec<Vec<R>> = match guess {
        StateBlocks::Empty => vec![],
        StateBlocks::F32(blocks) => blocks
            .iter()
            .map(|b| numbers(Payload::F32(b.clone())))
            .collect::<Result<_>>()?,
        StateBlocks::F64(blocks) => blocks
            .iter()
            .map(|b| numbers(Payload::F64(b.clone())))
            .collect::<Result<_>>()?,
    };
    Ok(blocks
        .iter()
        .map(|b| {
            Matrix::<R>::from_fn(size, size, |i, j| {
                let p = 2 * (j * size + i);
                Complex::new(b[p], b[p + 1])
            })
        })
        .collect())
}

/// The numbers of the blocks as a state file keeps them.
pub(super) fn numbers_of<R: MolecularReal>(blocks: &[Matrix<R>]) -> StateBlocks {
    let mut single: Vec<Vec<f32>> = vec![];
    let mut double: Vec<Vec<f64>> = vec![];
    for a in blocks {
        let flat = flatten(a);
        match R::wire_ref(&flat) {
            WireRef::F32(values) => single.push(values.to_vec()),
            WireRef::F64(values) => double.push(values.to_vec()),
        }
    }
    if !single.is_empty() {
        StateBlocks::F32(single)
    } else if !double.is_empty() {
        StateBlocks::F64(double)
    } else {
        StateBlocks::Empty
    }
}

impl<R: MolecularReal> Solid<R> {
    pub fn new(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        numbers: &[u8],
        positions: &[[f64; 3]],
        levels: &[Level],
        mesh: [usize; 3],
    ) -> Result<Self> {
        let charges: Vec<f64> = numbers.iter().map(|&z| f64::from(z)).collect();
        Self::with_charges(
            ctx,
            basis,
            cell,
            (numbers, &charges),
            positions,
            levels,
            mesh,
        )
    }

    /// [`Self::new`] with the nuclear charge of each atom given (zero for a ghost atom).
    pub fn with_charges(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        (numbers, charges): (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        mesh: [usize; 3],
    ) -> Result<Self> {
        Self::with_kpoints(
            ctx,
            basis,
            cell,
            (numbers, charges),
            positions,
            levels,
            lattice::mesh(mesh)?,
        )
    }

    /// [`Self::with_charges`] on the k-points given (a shifted mesh, for instance).
    pub fn with_kpoints(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        labels: (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        kpoints: Vec<lattice::KPoint>,
    ) -> Result<Self> {
        Self::with_symmetry(ctx, basis, cell, labels, positions, levels, kpoints, None)
    }

    /// [`Self::with_kpoints`] on the grid invariant under the space group of the crystal when
    /// `symmetry` gives a tolerance (Bohr). The group is the lattice operations that map every atom
    /// onto an atom with the same species, charge, basis and grid level within the tolerance, keep
    /// the k list invariant and map the angular rule onto itself; the identity alone gives the
    /// plain grid (and the same numbers as without the group). The positions of the atoms of an
    /// orbit are replaced by the exact images of the first one (a change below the tolerance).
    /// `symmetry` is the tolerance and the initial magnetic moment of each atom (empty: none): two
    /// atoms with different starts are not equivalent. The k-points the solid holds are then the
    /// irreducible ones of the group, each with the weight of its star (`full_kpoints` keeps the
    /// list given and `star` maps it onto them).
    #[allow(clippy::too_many_arguments)]
    pub fn with_symmetry(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        labels: (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        kpoints: Vec<lattice::KPoint>,
        symmetry: Option<(f64, &[f64])>,
    ) -> Result<Self> {
        Self::with_moments(
            ctx,
            basis,
            cell,
            labels,
            positions,
            levels,
            kpoints,
            symmetry.map(|(t, s)| (t, Moments::Collinear(s))),
            None,
            None,
        )
    }

    /// [`Self::with_symmetry`] for a noncollinear (spinor) state with the start moment vector of
    /// each atom: the magnetic space group. A lattice operation is kept when it carries the
    /// moments onto themselves as an axial vector (`m' = det(S) S m`, a unitary operation) or onto
    /// their reverse (`m' = -det(S) S m`, an antiunitary one: the operation combined with time
    /// reversal). The grid is invariant under both kinds; the k-star, the density average and the
    /// electrostatics use the unitary ones, which `Output::symmetry_operations` counts.
    #[allow(clippy::too_many_arguments)]
    pub fn with_magnetic_symmetry(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        labels: (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        kpoints: Vec<lattice::KPoint>,
        (tolerance, moments): (f64, &[[f64; 3]]),
    ) -> Result<Self> {
        Self::with_moments(
            ctx,
            basis,
            cell,
            labels,
            positions,
            levels,
            kpoints,
            Some((tolerance, Moments::Vector(moments))),
            None,
            None,
        )
    }

    /// The solid of a calculation under a uniform field along `field` (Cartesian): the group is
    /// that of [`Self::with_symmetry`] (`vectors` empty) or [`Self::with_magnetic_symmetry`]
    /// reduced to the unitary operations that leave the field unchanged, and `k` and `-k` are two
    /// points, so the irreducible points are those of the little group of the field.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_field_symmetry(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        labels: (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        kpoints: Vec<lattice::KPoint>,
        (tolerance, starts, vectors): (f64, &[f64], &[[f64; 3]]),
        field: [f64; 3],
    ) -> Result<Self> {
        let moments = if vectors.is_empty() {
            Moments::Collinear(starts)
        } else {
            Moments::Vector(vectors)
        };
        Self::with_moments(
            ctx,
            basis,
            cell,
            labels,
            positions,
            levels,
            kpoints,
            Some((tolerance, moments)),
            Some(field),
            None,
        )
    }

    /// The solid on the subgroup `only` of the space group of a collinear crystal, with `k` and
    /// `-k` as two points: that of a calculation whose densities only these operations keep.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_subgroup(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        labels: (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        kpoints: Vec<lattice::KPoint>,
        (tolerance, starts): (f64, &[f64]),
        only: &[super::symmetry::Operation],
    ) -> Result<Self> {
        Self::with_moments(
            ctx,
            basis,
            cell,
            labels,
            positions,
            levels,
            kpoints,
            Some((tolerance, Moments::Collinear(starts))),
            None,
            Some(only),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_moments(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        (numbers, charges): (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        kpoints: Vec<lattice::KPoint>,
        symmetry: Option<(f64, Moments)>,
        field: Option<[f64; 3]>,
        only: Option<&[super::symmetry::Operation]>,
    ) -> Result<Self> {
        // A chain or a layer: the non-periodic vectors become the truncation box of its atoms and
        // basis, one k-point along them, and no space group (the group of the auxiliary box would
        // not be that of the crystal; the energy does not depend on it).
        let reach = basis
            .orbitals
            .iter()
            .map(bloch::orbital_radius)
            .fold(0., f64::max);
        if cell.is_isolated()
            && kpoints
                .iter()
                .any(|k| (0..3).any(|i| !cell.is_periodic_axis(i) && k.fraction[i].abs() > 1e-12))
        {
            return Err(invalid(
                "a direction that is not periodic has one k-point, at zero: give 1 in kpts there",
            ));
        }
        let symmetry = if cell.is_isolated() { None } else { symmetry };
        let cell = &cell.resolved(positions, reach)?;
        let matching = symmetry.map_or(0., |(_, s)| s.tolerance::<R>());
        // The operations of the crystal that the start moments break, for the run log.
        let mut broken_operations = 0;
        let (grid, sym) = match symmetry {
            None => (PeriodicGrid::new(cell, numbers, positions, levels)?, None),
            Some((tolerance, starts)) => {
                let signature: Vec<Vec<(usize, i32)>> = (0..positions.len())
                    .map(|a| {
                        basis
                            .orbitals
                            .iter()
                            .filter(|o| o.atom == a)
                            .map(|o| (o.l, o.m))
                            .collect()
                    })
                    .collect();
                // Atoms are equivalent by species, charge, basis and grid level; an operation
                // must keep every start moment (a unitary one) or reverse every one (a spin-flip
                // operation of an antiferromagnet, which relates the two spin channels).
                let same = |i: usize, j: usize| {
                    numbers[i] == numbers[j]
                        && charges[i] == charges[j]
                        && levels[i] == levels[j]
                        && signature[i] == signature[j]
                };
                // A field keeps the unitary operations that do not turn it.
                let listed = |o: &super::symmetry::Operation| {
                    only.is_none_or(|list| {
                        list.iter().any(|p| p.same_as(o))
                            && starts.class(o, matching) == Some(false)
                    })
                };
                let admit = |o: &super::symmetry::Operation| {
                    listed(o)
                        && match field {
                            None => starts.class(o, matching).is_some(),
                            Some(e) => {
                                starts.class(o, matching) == Some(false)
                                    && (0..3).all(|i| {
                                        let turned: f64 =
                                            (0..3).map(|j| o.rotation[i][j] * e[j]).sum();
                                        (turned - e[i]).abs() < 1e-8
                                    })
                            }
                        }
                };
                if starts.tolerance::<R>() > 0. {
                    let detect = |keep: &dyn Fn(&super::symmetry::Operation) -> bool| {
                        super::symmetry::SpaceGroup::detect(
                            cell, positions, &same, &kpoints, tolerance, keep,
                        )
                        .len()
                    };
                    broken_operations = detect(&|_| true) - detect(&admit);
                }
                let (grid, sym) = PeriodicGrid::symmetric(
                    cell, numbers, positions, levels, &same, &admit, &kpoints, tolerance,
                )?;
                (grid, sym)
            }
        };
        // The unitary operations (they keep the moments) give the table; the spin-flip ones (a
        // lattice operation with reversed moments) give the down channel from the up channel.
        let starts_given: Option<Moments> = symmetry.map(|(_, s)| s);
        let collinear = matches!(starts_given, None | Some(Moments::Collinear(_)));
        // `operations` are the operations of the table's rows (the Bloch representation of the
        // double group is built from them).
        let (sym, flip_source, operations) = match sym {
            None => (None, None, vec![]),
            Some((table, group)) => {
                let class: Vec<bool> = group
                    .ops
                    .iter()
                    .map(|o| {
                        starts_given
                            .and_then(|s| s.class(o, matching))
                            .unwrap_or(false)
                    })
                    .collect();
                if class.iter().any(|&f| f) && !collinear {
                    // A noncollinear magnetic state: the operations combined with time reversal
                    // stay in the table (the charge fields do not see the reversal; the
                    // magnetization, the k-star and the bands do).
                    let mut full = table;
                    full.reversal = class;
                    (Some(full), None, group.ops.clone())
                } else if class.iter().any(|&f| f) {
                    let unitary: Vec<usize> = (0..class.len()).filter(|&g| !class[g]).collect();
                    let reduced = table.restrict(&unitary);
                    let kept: Vec<_> = unitary.iter().map(|&g| group.ops[g].clone()).collect();
                    (
                        Some(reduced),
                        collinear.then_some((table, group, class)),
                        kept,
                    )
                } else {
                    let all = group.ops.clone();
                    (Some(table), None, all)
                }
            }
        };
        // The k-points of the solid: one of every star of the group (the density of the others
        // follows by the group average of the density at the points).
        let stars = match &sym {
            // Time reversal pairs k and -k unless the state is magnetic and noncollinear: a
            // magnetization breaks it, only the unitary operations then relate k-points.
            Some(table) => Stars::of_group(
                cell,
                &table.rotations,
                &table.reversal,
                field.is_none()
                    && only.is_none()
                    && !matches!(starts_given, Some(Moments::Vector(_))),
                &kpoints,
            ),
            None => Stars::identity(&kpoints),
        };
        let flip = flip_source.and_then(|(table, group, class)| {
            let flips: Vec<(&super::symmetry::Operation, &[u32])> = (0..class.len())
                .filter(|&g| class[g])
                .map(|g| (&group.ops[g], table.perm[g].as_slice()))
                .collect();
            Flip::<R>::build(cell, basis, &stars.points, &flips)
        });
        let sym_present = sym.is_some();
        let bloch = BlochTable::<R>::new(&basis.orbitals, &grid, &stars.points);
        let lmax = crate::atom_centered::grid::multipole_cutoff(levels);
        let es = match &sym {
            Some(table) => Electrostatics::<R>::new_symmetric(&grid, lmax, charges, table)?,
            None => Electrostatics::<R>::new(&grid, lmax, charges)?,
        };
        let weight: Vec<R> = grid.weight.clone();
        let ones = vec![R::ONE; grid.len()];
        let weighted =
            |f: &[R]| -> Vec<R> { f.iter().zip(&weight).map(|(f, w)| *f * *w).collect() };
        let w_one = weighted(&ones);
        let w_nuc = weighted(&es.nuclear);
        let kernel: Vec<R> = bloch::zora_kernel(basis, &grid)
            .into_iter()
            .map(R::constant)
            .collect();
        let w_kin = if kernel.is_empty() {
            w_one.clone()
        } else {
            weighted(&kernel)
        };
        let nk = stars.points.len();
        let m = basis.orbitals.len();
        let n = grid.len();
        let _chunk_mem = ctx.reserve(bloch.working_bytes())?;
        // For small systems whose full Bloch tables fit inside the cache budget (<= 64 MiB),
        // populate the cache once and build one-body matrices directly; larger multi-k solids
        // stream in bounded parallel batches of cache-sized chunks.
        let mut overlap: Vec<Matrix<R>> = (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect();
        let mut kinetic: Vec<Matrix<R>> = (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect();
        let mut nuclear: Vec<Matrix<R>> = (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect();
        if bloch.fast_cache() {
            for ik in 0..nk {
                let b = bloch.full(ctx, &grid, ik);
                overlap[ik] = Cx::cross_in(ctx, &b.value, &b.value, &w_one);
                let mut t = Matrix::<R>::zeros(m, m);
                for c in 0..3 {
                    t += Cx::cross_in(ctx, &b.gradient[c], &b.gradient[c], &w_kin);
                }
                kinetic[ik] = t;
                nuclear[ik] = Cx::cross_in(ctx, &b.value, &b.value, &w_nuc);
            }
        } else {
            let n_chunks = n.div_ceil(CHUNK);
            let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
            type OneBodyChunk<T> = (Vec<Matrix<T>>, Vec<Matrix<T>>, Vec<Matrix<T>>);
            for base in (0..n_chunks).step_by(batch) {
                ctx.check_cancelled()?;
                let stop = (base + batch).min(n_chunks);
                let partials: Vec<OneBodyChunk<R>> = (base..stop)
                    .into_par_iter()
                    .map(|ci| {
                        let first = ci * CHUNK;
                        let end = (first + CHUNK).min(n);
                        let pts: Vec<usize> = (first..end).collect();
                        let real = bloch.eval_real(&grid, &pts, true);
                        let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                        let mut ovl = Vec::with_capacity(nk);
                        let mut kin = Vec::with_capacity(nk);
                        let mut nuc = Vec::with_capacity(nk);
                        let wo = &w_one[first..end];
                        let wk = &w_kin[first..end];
                        let wn = &w_nuc[first..end];
                        for ik in 0..nk {
                            bloch.project_k(&real, ik, &mut buf);
                            ovl.push(Cx::cross(&buf.value, &buf.value, wo));
                            let mut t = Matrix::<R>::zeros(m, m);
                            for c in 0..3 {
                                t += Cx::cross(&buf.gradient[c], &buf.gradient[c], wk);
                            }
                            kin.push(t);
                            nuc.push(Cx::cross(&buf.value, &buf.value, wn));
                        }
                        (ovl, kin, nuc)
                    })
                    .collect();
                for (ovl, kin, nuc) in partials {
                    for ik in 0..nk {
                        overlap[ik] += &ovl[ik];
                        kinetic[ik] += &kin[ik];
                        nuclear[ik] += &nuc[ik];
                    }
                }
            }
        }
        let half = Complex::new(R::constant(0.5), R::ZERO);
        for ik in 0..nk {
            overlap[ik] = hermitian(&overlap[ik]);
            kinetic[ik] = hermitian(&kinetic[ik].map(|z| z * half));
            nuclear[ik] = hermitian(&nuclear[ik]);
        }
        Ok(Self {
            grid,
            numbers: numbers.to_vec(),
            function_atom: basis.orbitals.iter().map(|o| o.atom).collect(),
            charges: charges.to_vec(),
            kpoints: stars.points,
            full_kpoints: kpoints,
            star: stars.of,
            weight,
            bloch,
            kernel,
            es,
            screened: std::sync::OnceLock::new(),
            waves: Default::default(),
            pairs: std::sync::OnceLock::new(),
            time_reversal: field.is_none() && !matches!(starts_given, Some(Moments::Vector(_))),
            overlap,
            kinetic,
            nuclear,
            sym,
            lift_shells: if sym_present {
                super::flip::shells(basis, numbers.len())
            } else {
                None
            },
            signed: Default::default(),
            operations,
            broken_operations,
            flip,
            axial: matches!(starts_given, Some(Moments::Vector(_))),
            ctx: ctx.clone(),
            // On a chain or a layer the fit's potentials and metric take the truncated kernel
            // of the lattice Hartree map, like the pair potentials of the exact route.
            fit: super::ri::Fit::new(ctx, basis, numbers)?,
            fit_coulomb: false,
            radii: std::sync::OnceLock::new(),
            hubbard: None,
            k_groups: std::sync::OnceLock::new(),
            collinear_sweep_points: Default::default(),
            solvation: std::sync::OnceLock::new(),
        })
    }
    /// The operations of the space group the grid is invariant under (1: the plain grid).
    pub fn symmetry_operations(&self) -> usize {
        self.sym.as_ref().map_or(1, |s| s.len())
    }

    /// The AO overlap matrix `S(k)` at k-point `k`.
    pub(crate) fn overlap_matrix(&self, k: usize) -> &Matrix<R> {
        &self.overlap[k]
    }

    /// Crate-visible Fock build helper used by periodic MOM core-hole SCF (`periodic::xas`).
    pub(crate) fn fock_pass_pub(
        &self,
        options: &Options,
        exact_and_omega: (f64, f64),
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        channels_and_deg: (usize, f64),
    ) -> Result<fock::Pass<R>> {
        self.fock_pass(
            options,
            exact_and_omega,
            coefficients,
            occupations,
            channels_and_deg,
            None,
        )
    }

    /// The group a Fock build averages over: the grid's (the solid was built with the group, whose
    /// operations keep the start moments) when the functional is semilocal.
    pub(super) fn active_symmetry(&self, exact: f64) -> Option<&super::grid::Symmetric> {
        // The exact exchange on a k mesh is covariant under the group (its k' points are the
        // images of the irreducible ones), so its density is averaged like a semilocal one.
        self.sym
            .as_ref()
            .filter(|_| exact == 0. || self.exact_on_mesh() || self.fit_on_mesh())
    }

    /// The per-atom sums of the k-points of the star representatives, completed over the group:
    /// the value of atom `partner(a)` under an operation is that of `a` rotated, so the sum over
    /// the whole star is the average over the operations of the sums with the atoms permuted.
    pub(super) fn average_atoms(&self, values: &mut [f64], exact: f64) {
        let Some(sym) = self.active_symmetry(exact) else {
            return;
        };
        let source = values.to_vec();
        values.iter_mut().for_each(|v| *v = 0.);
        let inverse = 1. / sym.len() as f64;
        for partner in &sym.atom {
            for (a, s) in source.iter().enumerate() {
                values[partner[a] as usize] += s * inverse;
            }
        }
    }

    /// A per-block quantity of the irreducible k-points (channel-major) on the full k list: each
    /// point takes the value of its star's representative.
    pub(super) fn unfold_blocks<T: Clone>(&self, blocks: &[T], channels: usize) -> Vec<T> {
        let nk = self.kpoints.len();
        (0..channels)
            .flat_map(|c| self.star.iter().map(move |&s| c * nk + s))
            .map(|b| blocks[b].clone())
            .collect()
    }
    /// The Hartree map of a density at the points and its adjoint (for the self-adjointness test).
    pub fn hartree_pair(&self, rho: &[R]) -> Result<(Vec<R>, Vec<R>)> {
        Ok((
            self.es.hartree(&self.grid, rho)?,
            self.es.hartree_adjoint(&self.grid, rho)?,
        ))
    }
    /// The images of the points under the space group of the grid (None on the plain grid).
    pub fn symmetry_table(&self) -> Option<&super::grid::Symmetric> {
        self.sym.as_ref()
    }
    /// [`Self::hartree_pair`] of a density invariant under the grid's space group, evaluated at
    /// the irreducible points (None on the plain grid).
    pub fn hartree_pair_symmetric(&self, rho: &[R]) -> Result<Option<(Vec<R>, Vec<R>)>> {
        let Some(sym) = &self.sym else {
            return Ok(None);
        };
        Ok(Some((
            self.es.hartree_sym(&self.grid, sym, rho)?,
            self.es.hartree_adjoint_sym(&self.grid, sym, rho)?,
        )))
    }
    /// Materializes a full `m x n` [`Bloch`] for k-point `k` on demand.
    pub(in crate::atom_centered::periodic) fn bloch_k(&self, k: usize) -> std::sync::Arc<Bloch<R>> {
        self.bloch.full(&self.ctx, &self.grid, k)
    }

    pub fn m(&self) -> usize {
        self.overlap[0].nrows()
    }

    pub(super) fn overlap_k(&self, k: usize) -> &Matrix<R> {
        &self.overlap[k]
    }
    /// The overlap, kinetic and nuclear matrices of k-point `ik`.
    pub fn one_body(&self, ik: usize) -> (&Matrix<R>, &Matrix<R>, &Matrix<R>) {
        (&self.overlap[ik], &self.kinetic[ik], &self.nuclear[ik])
    }

    pub(super) fn orthogonalizer(&self, ik: usize) -> Result<Matrix<R>> {
        let (values, vectors) = eigen(self.overlap[ik].clone())?;
        if values[0] <= R::OVERLAP_FLOOR {
            return Err(invalid(format!(
                "the periodic basis is linearly dependent (overlap eigenvalue {:e})",
                values[0].report()
            )));
        }
        let m = values.len();
        let scaled = Matrix::<R>::from_fn(m, m, |i, j| {
            vectors[(i, j)] * Complex::new(R::ONE / values[j].root(), R::ZERO)
        });
        Ok(scaled * vectors.adjoint())
    }

    /// The electron count.
    pub fn electrons(&self, charge: f64) -> f64 {
        self.charges.iter().sum::<f64>() - charge
    }

    pub fn solve(&self, options: &Options) -> Result<Output> {
        Ok(self.solve_state(options)?.0)
    }

    /// The exact-exchange fraction and range of the functional of `options` (`(0, 0)` without
    /// one), with the screened kernel of this solid built when the range needs it.
    fn prepare_exchange(
        &self,
        definition: &mandacaru_models::Functional,
        options: &Options,
    ) -> Result<(f64, f64)> {
        let nk = self.kpoints.len();
        let mut omega = 0.;
        let exact = match definition.screened_exchange {
            // A quantum method fits the Coulomb term and its model too, so a pure functional
            // (the environment of an embedding) still reads the fit.
            None if self.fit.is_some() && !self.fit_coulomb => {
                return Err(invalid(
                    "a density fit (two_body ri-v, ri-lvl) fits the exact exchange, and the functional has none: use a hybrid",
                ))
            }
            None => 0.,
            Some((range, fraction)) => {
                omega = range;
                if omega > 0. && self.screened.get().is_none() {
                    // On a grid with a space group the kernel evaluates the pair potentials at
                    // the irreducible points (the exchange on the pair classes of the group).
                    let mut kernel = match self.sym.as_ref() {
                        Some(sym) => Electrostatics::<R>::screened_symmetric(
                            &self.grid,
                            self.es.lmax,
                            omega,
                            sym,
                        )?,
                        None => Electrostatics::<R>::screened(&self.grid, self.es.lmax, omega)?,
                    };
                    if options.gygi_baldereschi && self.grid.cell.is_isolated() {
                        return Err(invalid(
                            "exxdiv_treatment='gygi-baldereschi' is built for three periodic directions: a chain or a layer takes the point limit of the truncated kernel",
                        ));
                    }
                    kernel.gygi_baldereschi = options.gygi_baldereschi;
                    let _ = self.screened.set(kernel);
                }
                if nk != 1 && !self.fit_on_mesh() && !self.exact_on_mesh() {
                    return Err(invalid(
                        "the periodic NAO engine builds the exact exchange of the whole k mesh (every mesh point kept, no symmetry reduction) or of a mesh by the Coulomb-metric density fit",
                    ));
                }
                fraction
            }
        };
        Ok((exact, omega))
    }

    /// The solution with the state the derivatives need.
    pub fn solve_state(&self, options: &Options) -> Result<(Output, State<R>)> {
        let m = self.m();
        let n = self.grid.len();
        let nk = self.kpoints.len();
        let definition = mandacaru_models::functional(&options.functional)?;
        if definition.double_hybrid.is_some() && !options.second_order {
            return Err(invalid(
                "this route of the periodic NAO engine has no second-order (MP2) correlation: a double-hybrid functional runs the energy of a restricted closed-shell crystal (collinear, on any k mesh)",
            ));
        }
        let nonlocal_b = definition.nonlocal_b;
        let (exact, omega) = self.prepare_exchange(definition, options)?;
        let meta = definition.semilocal.meta();
        let electrons = self.electrons(options.charge);
        let smeared = options.smearing > 0.;
        // The exchange of a mesh is that of its supercell, so without smearing the bands of a
        // hybrid are filled as the supercell fills them: lowest first over all k-points.
        let global_filling = exact != 0. && self.full_kpoints.len() > 1;
        let free = options.free_moment && options.moment.is_none();
        if free && options.smearing <= 0. {
            return Err(invalid("a free magnetic moment needs a smearing width"));
        }
        let channels = if options.moment.is_some() || free {
            2
        } else {
            1
        };
        let degeneracy = if channels == 2 { 1. } else { 2. };
        // The two spin channels of a state with equal populations and a spin-flip operation are
        // images of one another: the down one is derived from the up one.
        let flip = self.flip.as_ref().filter(|_| {
            channels == 2 && !free && exact == 0. && options.moment.is_some_and(|v| v.abs() < 1e-12)
        });
        let populations: Vec<f64> = match options.moment {
            None if free => vec![electrons / 2.; 2],
            None => vec![electrons],
            Some(m) => vec![(electrons + m) / 2., (electrons - m) / 2.],
        };
        if populations.iter().any(|&p| p < -1e-9) {
            return Err(invalid("the magnetic moment exceeds the electron count"));
        }
        if !smeared
            && populations
                .iter()
                .any(|&p| ((p / degeneracy) - (p / degeneracy).round()).abs() > 1e-6)
        {
            return Err(invalid(
                "this electron count needs a smearing width (or a magnetic moment that fills whole bands)",
            ));
        }
        let blocks = channels * nk;
        let x: Vec<Matrix<R>> = (0..nk)
            .map(|k| self.orthogonalizer(k))
            .collect::<Result<_>>()?;
        let nk_of = |b: usize| b % nk;
        let half = R::constant(0.5);
        // A free moment with no (or all-zero) starts is biased toward spin up in the first iterations.
        let starts: Vec<f64> = if free && options.starts.iter().all(|v| v.abs() < 1e-12) {
            vec![1.; self.numbers.len()]
        } else {
            options.starts.clone()
        };
        let biased = channels == 2
            && starts.len() == self.numbers.len()
            && (free || starts.iter().any(|v| (v - starts[0]).abs() > 1e-12))
            && starts.iter().any(|v| v.abs() > 1e-12);
        let w_one = vec![R::ONE; n];
        let _ = w_one;
        let mut coefficients: Vec<Matrix<R>> = vec![];
        let mut occupations: Vec<Vec<R>> = vec![];
        let mut eigenvalues: Vec<Vec<R>> = vec![];
        let mut mu;
        let mut mus = vec![R::ZERO; channels];
        // The core Hamiltonian is the first Fock matrix (or warm-started from a previous step's
        // converged Fock blocks when dimensions match).
        let core_h = || -> Vec<Matrix<R>> {
            (0..blocks)
                .map(|b| hermitian(&(&self.kinetic[nk_of(b)] + &self.nuclear[nk_of(b)])))
                .collect()
        };
        let mut fock: Vec<Matrix<R>> = if options.guess.is_empty() {
            if options.solvent.is_some() {
                // Pre-converge a fast vacuum guess so implicit continuum solvation never sees an
                // unphysical bare-proton HCore initial density.
                let mut pre_opts = options.clone();
                pre_opts.solvent = None;
                pre_opts.tolerance = 1e-2;
                pre_opts.max_iterations = 20;
                if let Ok(pre_out) = self.solve(&pre_opts) {
                    blocks_of::<R>(&pre_out.fock, blocks, m).unwrap_or_else(|_| core_h())
                } else {
                    core_h()
                }
            } else {
                core_h()
            }
        } else if options.load_state.is_none() {
            blocks_of::<R>(&options.guess, blocks, m).unwrap_or_else(|_| core_h())
        } else {
            blocks_of::<R>(&options.guess, blocks, m)?
        };
        let mut captured: Option<State<R>> = None;
        let mut previous: Option<Vec<Matrix<R>>> = None;
        let mut history: Vec<(Vec<R>, Vec<R>)> = vec![];
        let mut energy_old = R::ZERO;
        let mut out = Output {
            energy: 0.,
            kinetic: 0.,
            electron_nuclear: 0.,
            hartree: 0.,
            exchange_correlation: 0.,
            nuclear_repulsion: self.es.nuclear_repulsion,
            entropy_term: 0.,
            second_order: 0.,
            exact_exchange: 0.,
            hubbard_energy: 0.,
            hubbard: vec![],
            grid_electrons: 0.,
            atomic_charges: vec![],
            mulliken_charges: vec![],
            mulliken_spin: vec![],
            magnetic_moment: 0.,
            fermi: 0.,
            iterations: 0,
            symmetry_operations: 1,
            spin_flip_operations: 0,
            antiunitary_operations: 0,
            spin_orbit: 0.,
            eigensolve: Default::default(),
            converged: false,
            eigenvalues: vec![],
            kpoints: self
                .full_kpoints
                .iter()
                .map(|k| (k.fraction, k.weight))
                .collect(),
            irreducible_kpoints: self
                .kpoints
                .iter()
                .map(|k| (k.fraction, k.weight))
                .collect(),
            scaled_zora: None,
            fock: StateBlocks::Empty,
            grid_points: n,
            exchange_points: 0,
            collinear_sweep_points: 0,
            orbitals: m,
            bloch_memory_mib: self.bloch.working_bytes() as f64 / (1024. * 1024.),
            scf_iterations: vec![],
            solvation: None,
            multigrid: None,
        };
        // A hybrid solves the full set of k-points, but its grid is invariant under the group and
        // the exchange derivatives sweep the irreducible points: the group's order is reported.
        out.symmetry_operations = self.symmetry_operations();
        out.spin_flip_operations = flip.map_or(0, |f| f.count);
        let warm_started = !options.guess.is_empty();
        for iteration in 0..options.max_iterations {
            self.ctx.check_cancelled()?;
            // Diagonalize. Skip crude 50/50 damping when warm-started so DIIS activates immediately.
            let damped: Vec<Matrix<R>> = match (&previous, iteration) {
                (Some(p), 1..=2) if !warm_started => fock
                    .iter()
                    .zip(p)
                    .map(|(f, p)| (f + p).map(|z| z * Complex::new(half, R::ZERO)))
                    .collect(),
                _ => fock.clone(),
            };
            let mut damped = damped;
            if biased && !warm_started && iteration < 3 {
                let scale = starts.iter().fold(0., |a: f64, v| a.max(v.abs()));
                for (b, f) in damped.iter_mut().enumerate() {
                    let s = &self.overlap[nk_of(b)];
                    let sign = if b / nk == 0 { -1. } else { 1. };
                    for i in 0..m {
                        for j in 0..m {
                            let weight = 0.5
                                * (starts[self.function_atom[i]] + starts[self.function_atom[j]])
                                / scale;
                            f[(i, j)] += s[(i, j)]
                                * Complex::new(R::constant(sign * 0.05 * weight), R::ZERO);
                        }
                    }
                }
            }
            coefficients.clear();
            eigenvalues.clear();
            // With a spin-flip operation only the up blocks are diagonalized: the down orbitals
            // are the rotated up orbitals of the same state.
            for b in 0..(if flip.is_some() { nk } else { blocks }) {
                let k = nk_of(b);
                let transformed = hermitian(&(x[k].adjoint() * &damped[b] * &x[k]));
                let (values, vectors) = eigen(transformed)?;
                let mut orbitals = &x[k] * vectors;
                if exact > 0. {
                    real_phase(&mut orbitals);
                }
                coefficients.push(orbitals);
                eigenvalues.push(values);
            }
            if let Some(f) = flip {
                let down = f.coefficients(&coefficients);
                let levels: Vec<Vec<R>> =
                    (0..nk).map(|r| eigenvalues[f.source(r)].clone()).collect();
                coefficients.extend(down);
                eigenvalues.extend(levels);
            }
            // Occupations (including the spin degeneracy).
            let weights: Vec<R> = self.kpoints.iter().map(|k| R::constant(k.weight)).collect();
            occupations.clear();
            for c in 0..channels {
                let own = &eigenvalues[c * nk..(c + 1) * nk];
                if smeared {
                    mus[c] = if free {
                        let both: Vec<R> = weights.iter().chain(weights.iter()).copied().collect();
                        fermi(
                            &eigenvalues[..2 * nk],
                            &both,
                            R::constant(electrons),
                            options.scheme,
                            R::constant(options.smearing),
                            R::constant(degeneracy),
                        )?
                    } else {
                        fermi(
                            own,
                            &weights,
                            R::constant(populations[c]),
                            options.scheme,
                            R::constant(options.smearing),
                            R::constant(degeneracy),
                        )?
                    };
                    for e in own {
                        occupations.push(
                            e.iter()
                                .map(|&v| {
                                    R::constant(degeneracy)
                                        * options.scheme.occupation(
                                            (v - mus[c]) / R::constant(options.smearing),
                                        )
                                })
                                .collect(),
                        );
                    }
                } else {
                    let filled = (populations[c] / degeneracy).round() as usize;
                    if filled > m {
                        return Err(invalid("the basis has fewer functions than occupied bands"));
                    }
                    let (fractions, top) = aufbau(own, &weights, filled, global_filling);
                    occupations.extend(
                        fractions
                            .into_iter()
                            .map(|o| o.into_iter().map(|f| R::constant(degeneracy) * f).collect()),
                    );
                    if filled > 0 {
                        mus[c] = top;
                    }
                }
            }
            mu = mus[0];
            let Pass {
                next,
                rho,
                v_h,
                scalar,
                vector,
                tau_slope,
                eps,
                total_gradient,
                e_h,
                e_xc,
                e_exact,
                e_kin,
                e_en,
                e_hubbard,
                hubbard_n,
                grid_electrons,
                e_solvation,
                solvation_eval,
            } = self.fock_pass(
                options,
                (exact, omega),
                &coefficients,
                &occupations,
                (channels, degeneracy),
                flip,
            )?;
            out.grid_electrons = grid_electrons;
            out.magnetic_moment = 0.;
            if channels == 2 {
                for (b, row) in occupations.iter().enumerate() {
                    let sign = if b / nk == 0 { 1. } else { -1. };
                    out.magnetic_moment +=
                        sign * (weights[nk_of(b)] * row.iter().copied().sum::<R>()).report();
                }
            }
            out.mulliken_charges = self.charges.clone();
            out.mulliken_spin = vec![];
            for (b, c) in coefficients.iter().enumerate() {
                let k = nk_of(b);
                let sc = &self.overlap[k] * c;
                for (n, occupation) in occupations[b].iter().enumerate() {
                    let f = *occupation * weights[k];
                    for (mu, atom) in self.function_atom.iter().enumerate() {
                        let gross = (c[(mu, n)].conj() * sc[(mu, n)]).re;
                        out.mulliken_charges[*atom] -= (f * gross).report();
                        if channels == 2 {
                            if out.mulliken_spin.is_empty() {
                                out.mulliken_spin = vec![0.; self.charges.len()];
                            }
                            let sign = if b / nk == 0 { 1. } else { -1. };
                            out.mulliken_spin[*atom] += sign * (f * gross).report();
                        }
                    }
                }
            }
            // The k-points are one of each star: complete the populations over the group.
            if self.active_symmetry(exact).is_some() {
                let mut population: Vec<f64> = self
                    .charges
                    .iter()
                    .zip(&out.mulliken_charges)
                    .map(|(z, q)| z - q)
                    .collect();
                self.average_atoms(&mut population, exact);
                for ((q, z), p) in out
                    .mulliken_charges
                    .iter_mut()
                    .zip(&self.charges)
                    .zip(&population)
                {
                    *q = z - p;
                }
                self.average_atoms(&mut out.mulliken_spin, exact);
            }
            let mut entropy = R::ZERO;
            if smeared {
                for b in 0..blocks {
                    let wk = R::constant(self.kpoints[nk_of(b)].weight);
                    for v in &eigenvalues[b] {
                        let s = options
                            .scheme
                            .entropy((*v - mus[b / nk]) / R::constant(options.smearing));
                        entropy += wk * R::constant(degeneracy) * s;
                    }
                }
                entropy *= R::constant(options.smearing);
            }
            let total = e_kin
                + e_en
                + e_h
                + e_xc
                + e_exact
                + e_hubbard
                + e_solvation
                + R::constant(self.es.nuclear_repulsion)
                - entropy;
            out.energy = total.report();
            out.solvation = solvation_eval.as_ref().map(|s| s.state.clone());
            out.exact_exchange = e_exact.report();
            out.hubbard_energy = e_hubbard.report();
            out.hubbard = self.hubbard_report(&hubbard_n);
            out.kinetic = e_kin.report();
            out.electron_nuclear = e_en.report();
            out.hartree = e_h.report();
            out.exchange_correlation = e_xc.report();
            out.entropy_term = entropy.report();
            out.fermi = mu.report();
            out.iterations = iteration + 1;
            captured = Some(State {
                coefficients: coefficients.clone(),
                occupations: occupations.clone(),
                eigenvalues: eigenvalues.clone(),
                hartree: v_h.clone(),
                scalar: scalar.clone(),
                vector: vector.clone(),
                tau_slope: if meta { tau_slope.clone() } else { vec![] },
                energy_density: eps.clone(),
                channels,
                adjoint_density: rho.clone(),
                total_gradient,
                nonlocal_b,
                nonlocal_reach: options.nonlocal_reach,
                exchange_fraction: exact,
                exchange_omega: omega,
                degeneracy,
                solvation: solvation_eval,
            });
            // Convergence: the commutator error and the energy change.
            let mut error = vec![];
            let mut size = R::ZERO;
            for b in 0..blocks {
                let k = nk_of(b);
                let c = DMatrix::from_fn(m, m, |a, i| coefficients[b][(a, i)]);
                let occupied = DMatrix::from_fn(m, m, |i, j| {
                    if i == j {
                        Complex::new(occupations[b][i], R::ZERO)
                    } else {
                        Complex::new(R::ZERO, R::ZERO)
                    }
                });
                let d = &c * occupied * c.adjoint();
                let commutator =
                    &next[b] * &d * &self.overlap[k] - &self.overlap[k] * &d * &next[b];
                let e = x[k].adjoint() * commutator * &x[k];
                size += e.iter().map(|z| z.re * z.re + z.im * z.im).sum::<R>();
                error.extend(flatten(&e));
            }
            let size = size.root();
            let diff = total - energy_old;
            let change = diff.mag();
            let delta = (iteration > 0).then_some(diff.report());
            energy_old = total;
            out.scf_iterations.push(ScfRow {
                iteration: iteration + 1,
                energy: total.report(),
                delta,
                residual: size.report(),
                moment: (channels == 2).then_some(out.magnetic_moment),
            });
            self.ctx.report(|| {
                let row = mandacaru_math::progress::Progress::new("crystal_scf")
                    .count("iteration", iteration + 1)
                    .energy("energy", total.report())
                    .energy_if("delta", delta)
                    .number("residual", size.report());
                if channels == 2 {
                    row.number("moment", out.magnetic_moment)
                } else {
                    row
                }
            });
            // The energy of a float32 solve is known to a few units of its precision: a tolerance
            // below that is unreachable and is met at the precision the type has (float64 keeps
            // the tolerance it is given).
            let reach = if std::mem::size_of::<R>() == 4 {
                options
                    .tolerance
                    .max(4. * f64::from(f32::EPSILON) * (1. + total.report().abs()))
            } else {
                options.tolerance
            };
            if size.report() < reach.sqrt() * 1e-1 && change.report() < reach {
                out.converged = true;
                out.fock = numbers_of(&next);
                // The orbitals of the state the forces read are the eigenvectors of the Fock matrix
                // of the converged density (the loop's own come from its damped or extrapolated
                // Fock matrix, which the commutator cannot tell apart when every band is filled:
                // the density matrix is then the inverse overlap and commutes with any Fock matrix).
                if let Some(state) = captured.as_mut() {
                    for b in 0..(if flip.is_some() { nk } else { blocks }) {
                        let k = nk_of(b);
                        let transformed = hermitian(&(x[k].adjoint() * &next[b] * &x[k]));
                        let (values, vectors) = eigen(transformed)?;
                        state.coefficients[b] = &x[k] * vectors;
                        if exact > 0. {
                            real_phase(&mut state.coefficients[b]);
                        }
                        state.eigenvalues[b] = values;
                    }
                    if let Some(f) = flip {
                        let down = f.coefficients(&state.coefficients[..nk]);
                        for (r, c) in down.into_iter().enumerate() {
                            state.eigenvalues[nk + r] = state.eigenvalues[f.source(r)].clone();
                            state.coefficients[nk + r] = c;
                        }
                    }
                }
                break;
            }
            // Pulay extrapolation of the Fock matrices.
            previous = Some(fock.clone());
            history.push((next.iter().flat_map(flatten).collect(), error));
            if history.len() > 8 {
                history.remove(0);
            }
            let count = history.len();
            let diis_ready = if warm_started {
                count > 1
            } else {
                count > 1 && iteration >= 2
            };
            let weights = if diis_ready {
                let mut gram = DMatrix::<R>::zeros(count + 1, count + 1);
                for i in 0..count {
                    for j in 0..count {
                        gram[(i, j)] = history[i]
                            .1
                            .iter()
                            .zip(&history[j].1)
                            .map(|(a, b)| *a * *b)
                            .sum();
                    }
                    gram[(i, count)] = -R::ONE;
                    gram[(count, i)] = -R::ONE;
                }
                let mut rhs = DVector::<R>::zeros(count + 1);
                rhs[count] = -R::ONE;
                gram.lu()
                    .solve(&rhs)
                    .map(|s| s.iter().take(count).copied().collect::<Vec<R>>())
            } else {
                None
            };
            fock = match weights {
                Some(w) if w.iter().all(|v| v.is_finite_value()) => {
                    let mut mixed = vec![R::ZERO; history[0].0.len()];
                    for (wi, (f, _)) in w.iter().zip(&history) {
                        for (a, b) in mixed.iter_mut().zip(f) {
                            *a += *wi * *b;
                        }
                    }
                    let mut it = mixed.chunks(2 * m * m);
                    (0..blocks)
                        .map(|_| {
                            let chunk = it.next().unwrap_or(&[]);
                            Matrix::<R>::from_fn(m, m, |i, j| {
                                let p = 2 * (j * m + i);
                                Complex::new(chunk[p], chunk[p + 1])
                            })
                        })
                        .collect()
                }
                _ => next,
            };
        }
        if out.fock.is_empty() {
            out.fock = numbers_of(&fock);
        }
        let state = captured.ok_or_else(|| invalid("the SCF ran no iteration"))?;
        out.atomic_charges = self.becke_charges(&state.adjoint_density)?;
        // The levels of a converged state are those of the Fock matrix of its density (the loop's
        // own come from the extrapolated matrix, whose empty bands are not constrained).
        let levels = if out.converged {
            &state.eigenvalues
        } else {
            &eigenvalues
        };
        let reported: Vec<Vec<f64>> = levels
            .iter()
            .map(|e| e.iter().map(|v| v.report()).collect())
            .collect();
        out.eigenvalues = self.unfold_blocks(&reported, channels);
        out.exchange_points = self.exchange_points();
        out.collinear_sweep_points = self
            .collinear_sweep_points
            .load(std::sync::atomic::Ordering::Relaxed);
        out.scaled_zora = self.scaled_zora(&state).map(|mut z| {
            z.eigenvalues = self.unfold_blocks(&z.eigenvalues, channels);
            z
        });
        Ok((out, state))
    }

    /// Two-level Full Approximation Scheme (FAS) Defect-Correction V-Cycle (`self` fine grid
    /// paired with `coarse` level-0 grid sharing the exact same AO basis, k-mesh, and symmetry).
    ///
    /// 1. Pre-converges an initial Fock guess cheaply on `coarse`.
    /// 2. At each outer V-cycle step, performs **1 exact fine-grid `fock_pass`** on `self` to
    ///    evaluate the exact fine energy, fine commutator residual, and fine `State<R>`.
    /// 3. If not yet converged, evaluates `coarse.fock_pass` at the exact same `(C, occ)` to form
    ///    the exact grid-defect matrix $\Delta F = F_f - F_c$, then runs cheap inner coarse DIIS
    ///    iterations solving $(F_c[D] + \Delta F) C = S_f C E$ using `self`'s exact orthogonalizer
    ///    and overlap matrices before returning to the fine grid.
    ///
    /// Converges to the exact same fine-grid fixed point as [`Self::solve_state`] (within
    /// `options.tolerance`), typically in 2–3 fine-grid evaluations.
    pub fn solve_state_vcycle(
        &self,
        coarse: &Solid<R>,
        options: &Options,
    ) -> Result<(Output, State<R>)> {
        let definition = mandacaru_models::functional(&options.functional)?;
        let (exact, omega) = self.prepare_exchange(definition, options)?;
        coarse.prepare_exchange(definition, options)?;
        // As `solve_state`: a hybrid on a mesh fills its bands as the supercell does.
        let global_filling = exact != 0. && self.full_kpoints.len() > 1;
        let (mut target_builds, mut coarse_builds) = (0, 0);
        let mut stalled = false;
        let m = self.m();
        let n = self.grid.len();
        let nk = self.kpoints.len();
        let spin_polarized = options.moment.is_some() || options.free_moment;
        let channels = if spin_polarized { 2 } else { 1 };
        let degeneracy = if spin_polarized { 1. } else { 2. };
        let blocks = channels * nk;
        let nk_of = |b: usize| b % nk;
        let electrons = self.charges.iter().sum::<f64>() - options.charge;
        let free = spin_polarized && options.free_moment && options.moment.is_none();
        let smeared = options.smearing > 0.;
        let populations: Vec<f64> = if let Some(moment) = options.moment {
            vec![0.5 * (electrons + moment), 0.5 * (electrons - moment)]
        } else if free {
            vec![0.5 * electrons, 0.5 * electrons]
        } else {
            vec![electrons]
        };
        let flip = if spin_polarized {
            self.flip.as_ref()
        } else {
            None
        };
        let nonlocal_b = definition.nonlocal_b;
        let meta = definition.semilocal.meta();
        let x: Vec<Matrix<R>> = (0..nk)
            .map(|k| self.orthogonalizer(k))
            .collect::<Result<_>>()?;
        let weights: Vec<R> = self.kpoints.iter().map(|k| R::constant(k.weight)).collect();

        // Step 0: Cheap coarse-grid initial solve on L0 (silenced so only fine iterations log).
        let mut init_opts = options.clone();
        init_opts.multigrid_scf = crate::MultigridScf::Off;
        init_opts.tolerance = (options.tolerance * 1e4).clamp(1e-5, 1e-4);
        init_opts.max_iterations = options.max_iterations.min(45);
        let (init_out, _) = self
            .ctx
            .without_progress(|| coarse.solve_state(&init_opts))?;
        coarse_builds += init_out.iterations;
        let mut fock = blocks_of::<R>(&init_out.fock, blocks, m)?;

        let diag_and_fill = |fock_mats: &[Matrix<R>]| -> Result<(Vec<Matrix<R>>, Vec<Vec<R>>, Vec<Vec<R>>, Vec<R>)> {
            let mut coefficients = Vec::with_capacity(blocks);
            let mut eigenvalues = Vec::with_capacity(blocks);
            for b in 0..(if flip.is_some() { nk } else { blocks }) {
                let k = nk_of(b);
                let transformed = hermitian(&(x[k].adjoint() * &fock_mats[b] * &x[k]));
                let (values, vectors) = eigen(transformed)?;
                let mut orbitals = &x[k] * vectors;
                if exact > 0. {
                    real_phase(&mut orbitals);
                }
                coefficients.push(orbitals);
                eigenvalues.push(values);
            }
            if let Some(f) = flip {
                let down = f.coefficients(&coefficients);
                let levels: Vec<Vec<R>> =
                    (0..nk).map(|r| eigenvalues[f.source(r)].clone()).collect();
                coefficients.extend(down);
                eigenvalues.extend(levels);
            }
            let mut mus = vec![R::ZERO; channels];
            let mut occupations = Vec::with_capacity(blocks);
            for c in 0..channels {
                let own = &eigenvalues[c * nk..(c + 1) * nk];
                if smeared {
                    mus[c] = if free {
                        let both: Vec<R> = weights.iter().chain(weights.iter()).copied().collect();
                        fermi(
                            &eigenvalues[..2 * nk],
                            &both,
                            R::constant(electrons),
                            options.scheme,
                            R::constant(options.smearing),
                            R::constant(degeneracy),
                        )?
                    } else {
                        fermi(
                            own,
                            &weights,
                            R::constant(populations[c]),
                            options.scheme,
                            R::constant(options.smearing),
                            R::constant(degeneracy),
                        )?
                    };
                    for e in own {
                        occupations.push(
                            e.iter()
                                .map(|&v| {
                                    R::constant(degeneracy)
                                        * options.scheme.occupation(
                                            (v - mus[c]) / R::constant(options.smearing),
                                        )
                                })
                                .collect(),
                        );
                    }
                } else {
                    let filled = (populations[c] / degeneracy).round() as usize;
                    if filled > m {
                        return Err(invalid("the basis has fewer functions than occupied bands"));
                    }
                    let (fractions, top) = aufbau(own, &weights, filled, global_filling);
                    occupations.extend(
                        fractions
                            .into_iter()
                            .map(|o| o.into_iter().map(|f| R::constant(degeneracy) * f).collect()),
                    );
                    if filled > 0 {
                        mus[c] = top;
                    }
                }
            }
            Ok((coefficients, eigenvalues, occupations, mus))
        };

        let commutator_err =
            |f_mats: &[Matrix<R>], coeffs: &[Matrix<R>], occs: &[Vec<R>]| -> (R, Vec<R>) {
                let mut error = Vec::new();
                let mut size = R::ZERO;
                for b in 0..blocks {
                    let k = nk_of(b);
                    let c = &coeffs[b];
                    let occupied = DMatrix::from_fn(m, m, |i, j| {
                        if i == j {
                            Complex::new(occs[b][i], R::ZERO)
                        } else {
                            Complex::new(R::ZERO, R::ZERO)
                        }
                    });
                    let d = c * occupied * c.adjoint();
                    let comm =
                        &f_mats[b] * &d * &self.overlap[k] - &self.overlap[k] * &d * &f_mats[b];
                    let e = x[k].adjoint() * comm * &x[k];
                    size += e.iter().map(|z| z.re * z.re + z.im * z.im).sum::<R>();
                    error.extend(flatten(&e));
                }
                (size.root(), error)
            };

        let mut out = Output {
            energy: 0.,
            kinetic: 0.,
            electron_nuclear: 0.,
            hartree: 0.,
            exchange_correlation: 0.,
            nuclear_repulsion: self.es.nuclear_repulsion,
            entropy_term: 0.,
            second_order: 0.,
            exact_exchange: 0.,
            hubbard_energy: 0.,
            hubbard: vec![],
            grid_electrons: 0.,
            atomic_charges: vec![],
            mulliken_charges: vec![],
            mulliken_spin: vec![],
            magnetic_moment: 0.,
            fermi: 0.,
            iterations: 0,
            symmetry_operations: self.symmetry_operations(),
            spin_flip_operations: flip.map_or(0, |f| f.count),
            antiunitary_operations: 0,
            spin_orbit: 0.,
            eigensolve: Default::default(),
            converged: false,
            eigenvalues: vec![],
            kpoints: self
                .full_kpoints
                .iter()
                .map(|k| (k.fraction, k.weight))
                .collect(),
            irreducible_kpoints: self
                .kpoints
                .iter()
                .map(|k| (k.fraction, k.weight))
                .collect(),
            scaled_zora: None,
            fock: StateBlocks::Empty,
            grid_points: n,
            exchange_points: 0,
            collinear_sweep_points: 0,
            orbitals: m,
            bloch_memory_mib: self.bloch.working_bytes() as f64 / (1024. * 1024.),
            scf_iterations: vec![],
            solvation: None,
            multigrid: None,
        };

        let mut captured: Option<State<R>> = None;
        let mut energy_old = R::ZERO;
        let mut prev_res = f64::INFINITY;
        let mut fallback_needed = false;
        let max_outer = options.max_iterations.clamp(2, 20);

        for outer in 0..max_outer {
            self.ctx.check_cancelled()?;
            let (coefficients, eigenvalues, occupations, mus) = diag_and_fill(&fock)?;
            let Pass {
                next: f_fine,
                rho,
                v_h,
                scalar,
                vector,
                tau_slope,
                eps,
                total_gradient,
                e_h,
                e_xc,
                e_exact,
                e_kin,
                e_en,
                e_hubbard,
                hubbard_n,
                grid_electrons,
                e_solvation,
                solvation_eval,
            } = self.fock_pass(
                options,
                (exact, omega),
                &coefficients,
                &occupations,
                (channels, degeneracy),
                flip,
            )?;
            target_builds += 1;

            out.grid_electrons = grid_electrons;
            out.magnetic_moment = 0.;
            if channels == 2 {
                for (b, row) in occupations.iter().enumerate() {
                    let sign = if b / nk == 0 { 1. } else { -1. };
                    out.magnetic_moment +=
                        sign * (weights[nk_of(b)] * row.iter().copied().sum::<R>()).report();
                }
            }
            out.mulliken_charges = self.charges.clone();
            out.mulliken_spin = vec![];
            for (b, c) in coefficients.iter().enumerate() {
                let k = nk_of(b);
                let sc = &self.overlap[k] * c;
                for (nb, occupation) in occupations[b].iter().enumerate() {
                    let f = *occupation * weights[k];
                    for (mu_i, atom) in self.function_atom.iter().enumerate() {
                        let gross = (c[(mu_i, nb)].conj() * sc[(mu_i, nb)]).re;
                        out.mulliken_charges[*atom] -= (f * gross).report();
                        if channels == 2 {
                            if out.mulliken_spin.is_empty() {
                                out.mulliken_spin = vec![0.; self.charges.len()];
                            }
                            let sign = if b / nk == 0 { 1. } else { -1. };
                            out.mulliken_spin[*atom] += sign * (f * gross).report();
                        }
                    }
                }
            }
            if self.active_symmetry(exact).is_some() {
                let mut population: Vec<f64> = self
                    .charges
                    .iter()
                    .zip(&out.mulliken_charges)
                    .map(|(z, q)| z - q)
                    .collect();
                self.average_atoms(&mut population, exact);
                for ((q, z), p) in out
                    .mulliken_charges
                    .iter_mut()
                    .zip(&self.charges)
                    .zip(&population)
                {
                    *q = z - p;
                }
                self.average_atoms(&mut out.mulliken_spin, exact);
            }
            let mut entropy = R::ZERO;
            if smeared {
                for b in 0..blocks {
                    let wk = weights[nk_of(b)];
                    for v in &eigenvalues[b] {
                        let s = options
                            .scheme
                            .entropy((*v - mus[b / nk]) / R::constant(options.smearing));
                        entropy += wk * R::constant(degeneracy) * s;
                    }
                }
                entropy *= R::constant(options.smearing);
            }
            let total = e_kin
                + e_en
                + e_h
                + e_xc
                + e_exact
                + e_hubbard
                + e_solvation
                + R::constant(self.es.nuclear_repulsion)
                - entropy;
            out.energy = total.report();
            out.solvation = solvation_eval.as_ref().map(|s| s.state.clone());
            out.exact_exchange = e_exact.report();
            out.hubbard_energy = e_hubbard.report();
            out.hubbard = self.hubbard_report(&hubbard_n);
            out.kinetic = e_kin.report();
            out.electron_nuclear = e_en.report();
            out.hartree = e_h.report();
            out.exchange_correlation = e_xc.report();
            out.entropy_term = entropy.report();
            out.fermi = mus[0].report();
            out.iterations = outer + 1;

            captured = Some(State {
                coefficients: coefficients.clone(),
                occupations: occupations.clone(),
                eigenvalues: eigenvalues.clone(),
                hartree: v_h.clone(),
                scalar: scalar.clone(),
                vector: vector.clone(),
                tau_slope: if meta { tau_slope.clone() } else { vec![] },
                energy_density: eps.clone(),
                channels,
                adjoint_density: rho.clone(),
                total_gradient,
                nonlocal_b,
                nonlocal_reach: options.nonlocal_reach,
                exchange_fraction: exact,
                exchange_omega: omega,
                degeneracy,
                solvation: solvation_eval,
            });

            let (size, _) = commutator_err(&f_fine, &coefficients, &occupations);
            let res_f = size.report();
            let diff = total - energy_old;
            let change = diff.mag().report();
            let delta = (outer > 0).then_some(diff.report());
            energy_old = total;

            out.scf_iterations.push(ScfRow {
                iteration: outer + 1,
                energy: total.report(),
                delta,
                residual: res_f,
                moment: (channels == 2).then_some(out.magnetic_moment),
            });
            self.ctx.report(|| {
                let row = mandacaru_math::progress::Progress::new("crystal_scf")
                    .count("iteration", outer + 1)
                    .energy("energy", total.report())
                    .energy_if("delta", delta)
                    .number("residual", res_f);
                if channels == 2 {
                    row.number("moment", out.magnetic_moment)
                } else {
                    row
                }
            });

            let reach = if std::mem::size_of::<R>() == 4 {
                options
                    .tolerance
                    .max(4. * f64::from(f32::EPSILON) * (1. + total.report().abs()))
            } else {
                options.tolerance
            };
            if res_f < reach.sqrt() * 1e-1 && (outer > 0 && change < reach || res_f < reach * 1e-1)
            {
                out.converged = true;
                out.fock = numbers_of(&f_fine);
                if let Some(state) = captured.as_mut() {
                    for b in 0..(if flip.is_some() { nk } else { blocks }) {
                        let k = nk_of(b);
                        let transformed = hermitian(&(x[k].adjoint() * &f_fine[b] * &x[k]));
                        let (values, vectors) = eigen(transformed)?;
                        state.coefficients[b] = &x[k] * vectors;
                        if exact > 0. {
                            real_phase(&mut state.coefficients[b]);
                        }
                        state.eigenvalues[b] = values;
                    }
                    if let Some(f) = flip {
                        let down = f.coefficients(&state.coefficients[..nk]);
                        for (r, c) in down.into_iter().enumerate() {
                            state.eigenvalues[nk + r] = state.eigenvalues[f.source(r)].clone();
                            state.coefficients[nk + r] = c;
                        }
                    }
                }
                break;
            }

            // Safeguard: if V-cycle stops contracting after 2 cycles, finish via fine DIIS.
            if outer >= 2 && res_f > 0.5 * prev_res {
                fallback_needed = true;
                stalled = true;
                fock = f_fine;
                break;
            }
            prev_res = res_f;

            // Coarse defect evaluation: Delta_F = F_fine[C, occ] - F_coarse[C, occ]
            let c_pass = coarse.fock_pass(
                options,
                (exact, omega),
                &coefficients,
                &occupations,
                (channels, degeneracy),
                flip,
            )?;
            coarse_builds += 1;
            let defect: Vec<Matrix<R>> = f_fine
                .iter()
                .zip(&c_pass.next)
                .map(|(ff, fc)| ff - fc)
                .collect();

            // Inner coarse FAS solve: (F_c[D] + Delta_F) C = S_f C E with exact fine S_f & X_f
            let inner_target = (0.05 * res_f).max(0.1 * reach.sqrt() * 1e-1);
            let mut fock_c = f_fine.clone();
            let mut inner_hist: Vec<(Vec<R>, Vec<R>)> = Vec::new();
            for _inner in 0..12 {
                self.ctx.check_cancelled()?;
                let (c_in, _, occ_in, _) = diag_and_fill(&fock_c)?;
                let p_in = coarse.fock_pass(
                    options,
                    (exact, omega),
                    &c_in,
                    &occ_in,
                    (channels, degeneracy),
                    flip,
                )?;
                coarse_builds += 1;
                let f_eff: Vec<Matrix<R>> = p_in
                    .next
                    .iter()
                    .zip(&defect)
                    .map(|(fc, df)| hermitian(&(fc + df)))
                    .collect();
                let (err_in, err_vec) = commutator_err(&f_eff, &c_in, &occ_in);
                if err_in.report() < inner_target {
                    fock_c = f_eff;
                    break;
                }
                inner_hist.push((f_eff.iter().flat_map(flatten).collect(), err_vec));
                if inner_hist.len() > 6 {
                    inner_hist.remove(0);
                }
                let cnt = inner_hist.len();
                let w = if cnt > 1 {
                    let mut gram = DMatrix::<R>::zeros(cnt + 1, cnt + 1);
                    for i in 0..cnt {
                        for j in 0..cnt {
                            gram[(i, j)] = inner_hist[i]
                                .1
                                .iter()
                                .zip(&inner_hist[j].1)
                                .map(|(a, b)| *a * *b)
                                .sum();
                        }
                        gram[(i, cnt)] = -R::ONE;
                        gram[(cnt, i)] = -R::ONE;
                    }
                    let mut rhs = DVector::<R>::zeros(cnt + 1);
                    rhs[cnt] = -R::ONE;
                    gram.lu()
                        .solve(&rhs)
                        .map(|s| s.iter().take(cnt).copied().collect::<Vec<R>>())
                } else {
                    None
                };
                fock_c = match w {
                    Some(wv) if wv.iter().all(|v| v.is_finite_value()) => {
                        let mut mixed = vec![R::ZERO; inner_hist[0].0.len()];
                        for (wi, (fm, _)) in wv.iter().zip(&inner_hist) {
                            for (a, b) in mixed.iter_mut().zip(fm) {
                                *a += *wi * *b;
                            }
                        }
                        let mut it = mixed.chunks(2 * m * m);
                        (0..blocks)
                            .map(|_| {
                                let chunk = it.next().unwrap_or(&[]);
                                Matrix::<R>::from_fn(m, m, |i, j| {
                                    let p = 2 * (j * m + i);
                                    Complex::new(chunk[p], chunk[p + 1])
                                })
                            })
                            .collect()
                    }
                    _ => f_eff,
                };
            }
            fock = fock_c;
        }

        let note = crate::scf::MultigridNote {
            mode: "vcycle",
            target: target_builds,
            coarse: coarse_builds,
            reason: crate::multigrid::reason(stalled, false)
                .or((exact != 0.).then_some(crate::multigrid::CRYSTAL_HYBRID)),
        };
        if fallback_needed || !out.converged {
            let mut fin_opts = options.clone();
            fin_opts.multigrid_scf = crate::MultigridScf::Off;
            fin_opts.guess = numbers_of(&fock);
            let (mut out, state) = self.solve_state(&fin_opts)?;
            out.multigrid = Some(note);
            return Ok((out, state));
        }

        let state = captured.ok_or_else(|| invalid("the V-cycle SCF ran no iteration"))?;
        out.atomic_charges = self.becke_charges(&state.adjoint_density)?;
        let reported: Vec<Vec<f64>> = state
            .eigenvalues
            .iter()
            .map(|e| e.iter().map(|v| v.report()).collect())
            .collect();
        out.eigenvalues = self.unfold_blocks(&reported, channels);
        out.exchange_points = self.exchange_points();
        out.collinear_sweep_points = self
            .collinear_sweep_points
            .load(std::sync::atomic::Ordering::Relaxed);
        out.scaled_zora = self.scaled_zora(&state).map(|mut z| {
            z.eigenvalues = self.unfold_blocks(&z.eigenvalues, channels);
            z
        });
        out.multigrid = Some(note);
        Ok((out, state))
    }

    /// The scaled-ZORA levels and energy correction of a converged state (`None` for a
    /// nonrelativistic basis): the operator `1/2 int k^2/(4 c^2) grad phi_a* . grad phi_b` of
    /// every k-point is built like the kinetic matrix.
    pub fn scaled_zora(&self, state: &State<R>) -> Option<ScaledZora> {
        if self.kernel.is_empty() {
            return None;
        }
        let nk = self.kpoints.len();
        let m = self.m();
        let n = self.grid.len();
        let scale = R::constant(1. / mandacaru_basis::TWO_C2);
        let w_sq: Vec<R> = self
            .kernel
            .iter()
            .zip(&self.weight)
            .map(|(k, w)| *k * *k * scale * *w)
            .collect();
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let n_chunks = n.div_ceil(CHUNK);
        let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
        let mut operator: Vec<Matrix<R>> = (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect();
        for base in (0..n_chunks).step_by(batch) {
            if self.ctx.is_cancelled() {
                return None;
            }
            let stop = (base + batch).min(n_chunks);
            let partials: Vec<Vec<Matrix<R>>> = (base..stop)
                .into_par_iter()
                .map(|ci| {
                    let first = ci * CHUNK;
                    let end = (first + CHUNK).min(n);
                    let pts: Vec<usize> = (first..end).collect();
                    let real = self.bloch.eval_real(&self.grid, &pts, true);
                    let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                    let w = &w_sq[first..end];
                    (0..nk)
                        .map(|ik| {
                            self.bloch.project_k(&real, ik, &mut buf);
                            let mut t = Matrix::<R>::zeros(m, m);
                            for c in 0..3 {
                                t += Cx::cross(&buf.gradient[c], &buf.gradient[c], w);
                            }
                            t
                        })
                        .collect()
                })
                .collect();
            for part in partials {
                for ik in 0..nk {
                    operator[ik] += &part[ik];
                }
            }
        }
        for op in &mut operator {
            *op = hermitian(&op.map(|z| z * half));
        }
        let mut correction = R::ZERO;
        let mut levels = vec![];
        for (b, values) in state.eigenvalues.iter().enumerate() {
            let k = b % nk;
            let weight = R::constant(self.kpoints[k].weight);
            let mut shifted = Vec::with_capacity(values.len());
            for (i, e) in values.iter().enumerate() {
                let c = state.coefficients[b].column(i);
                let x = (c.adjoint() * &operator[k] * c)[(0, 0)].re;
                shifted.push((*e / (R::ONE + x)).report());
                correction -= weight * state.occupations[b][i] * *e * x / (R::ONE + x);
            }
            levels.push(shifted);
        }
        Some(ScaledZora {
            eigenvalues: levels,
            correction: correction.report(),
        })
    }
}
