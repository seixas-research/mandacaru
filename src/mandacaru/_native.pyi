from typing import Any, Callable, Mapping, NotRequired, Sequence, TextIO, TypedDict
import os
import numpy as np
from numpy.typing import NDArray

BOHR_TO_ANGSTROM: float
HARTREE_TO_EV: float
ANGSTROM_TO_BOHR: float
EV_TO_HARTREE: float
DEFAULT_ENERGY_SHIFT: float
DEFAULT_SEMICORE_ZETAS: int
MIN_ENERGY_SHIFT: float
CONFINEMENT_AMPLITUDE: float
CONFINEMENT_INNER_FRACTION: float
FILTER_NYQUIST_FRACTION: float
DEFAULT_FILTER_SPACING_ANGSTROM: float
PAW_FORMAT_VERSION: int
PAW_OLDEST_FORMAT_VERSION: int
DEFAULT_RMS_RATIO: float
DEFAULT_SHELL_RATIO: float
DEFAULT_CUTOFF_NORM: float
MAX_CUTOFF_NORM: float
LINEAR_DEPENDENCE_TOL: float
RELOAD_LEVEL_TOLERANCE: float
FUNCTIONALS: list[str]

HAS_MPI: bool
"""Whether this build has the MPI backend (``MANDACARU_MPI=1`` at install time); the default build links no MPI library."""

class ProcessGroup:
    """The ranks of the launch this process belongs to (``mpiexec``, a batch scheduler); one rank when it is alone."""
    @property
    def rank(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def writes_output(self) -> bool:
        """Only the rank 0 writes files and the run log."""

def process_group(memory_limit_bytes: int, threads: int | None = None) -> ProcessGroup:
    """Join the process group for a calculation with ``memory_limit_bytes`` of node memory and ``threads`` workers per rank (``None``: the automatic count of a rank, ``MANDACARU_NUM_THREADS``, then ``OMP_NUM_THREADS``, then its share of the node's hardware threads). The first call decides the group (a build with MPI starts the library once, on the main thread, and ends it at exit, a launch of one rank included); a later calculation with other resources raises ``ValueError``. A build without MPI launched as one of several ranks raises ``NotImplementedError`` naming the rebuild."""
def finish_group() -> None:
    """End the MPI library; registered at exit by ``process_group``, never called by hand."""
def writes_output() -> bool:
    """Whether this process writes files and the run log (the rank 0 of its group, or a process that is alone)."""
def group_description() -> str:
    """The ``mpi`` line of the ``[PERFORMANCE]`` block."""
def math_backend() -> tuple[str, str]:
    """Active native BLAS / LAPACK backend name and resolved shared-library path (empty for built-in pure Rust)."""
def num_threads() -> int: ...
def method_table() -> list[dict[str, Any]]:
    """Every method and what it can do: ``name``, ``quantum``, ``forces``, ``periodic``, ``default_pool``, ``objective``, ``solver``, ``learned``, ``whole_pool`` (``engine::methods``; ``whole_pool`` is the reason a molecule's point group leaves the method's operator pool whole, ``None`` when it prunes it)."""

class Session:
    """The session of one ``Mandacaru`` calculation (``engine::request``, ``engine::session``): resolves options, validates lifecycle preconditions, and dispatches native calculation entry points."""
    def __init__(self, options: dict[str, Any], defaults: dict[str, Any]) -> None: ...
    @property
    def method(self) -> str: ...
    @property
    def symmetry_verification(self) -> bool:
        """Whether the run post-selects measured bit strings on the Z2 symmetries (``symmetry_verification=True``, validated by ``execution``)."""
    @property
    def capability(self) -> dict[str, Any]: ...
    def execution(self, options: dict[str, Any], normalize: Callable[[object], str]) -> bool: ...
    def ansatz(self, mapping: object, pool: object, ansatz: object, sector: object, project_translation: object) -> tuple[str | None, dict[str, Any] | None]: ...
    def resolve_sector(self, sector: object, pool: str | None, hva: bool, shots: float, transfer: bool, spinor: bool | None) -> tuple[bool, bool]: ...
    def two_body(self, spec: object) -> tuple[str, float | None, float | None, float, float]: ...
    def two_body_fit(self, spec: object) -> str | None:
        """The ``"fit"`` entry (JSON) a ``two_body={"method": "ri-v" | "ri-lvl", ...}`` request adds to the ``NAO`` basis specification, ``None`` for any other request."""
    def optimizer(self, optimizer: object, shots: float, convergence: dict[str, Any]) -> dict[str, Any]: ...
    def exchange_divergence(self, treatment: object, gygi_baldereschi: object, periodic_scf_options: object) -> str: ...
    @staticmethod
    def refuse_divergence_without_hybrid(treatment: str, functional: str, periodic: bool) -> None: ...
    def unavailable_levels(self, kpts: int, bands: int, xc: str | None) -> None: ...
    def refuse_finite_difference_forces(self, supplied: Sequence[str]) -> None: ...
    def validate_supplied_sources(self, has_native_model: bool, has_resources: bool, has_parallelization: bool, has_load_hamiltonian: bool, has_load_crystal: bool, has_hamiltonian: bool, has_hamiltonian_orbitals: bool, has_hamiltonian_particles: bool, has_active_space: bool) -> None: ...
    def implemented_properties(self, kinetic: str) -> list[str]: ...
    def validate_run(self, *, log_expressivity: object, shots: float, symmetry_sector: bool, has_geometry: bool, is_periodic: bool, has_load_crystal: bool, has_supplied_quantum: bool, crystal_orbitals: str, kpts_workers: int, bands_workers: int, exxdiv_treatment: str, xc: str) -> str: ...
    def wedge_scf_options(self, spec_json: str, scf_options: Mapping[str, Any], symmetry: bool) -> dict[str, Any]:
        """``scf_options`` of a molecular Kohn-Sham run with the point-group switch of the ``NAO`` basis: ``symmetrize`` is set when ``symmetry`` (the crystal's switch) or the options ask for the sweeps over the wedge of the grid's point group (the double group and the antiunitary operations of a spin-orbit or noncollinear state included; nothing is projected). An explicit ``symmetrize`` is kept."""
    def molecular_basis_spec(self, spec_json: str, hubbard_u: str | None, scf_options: Mapping[str, Any], symmetry: bool, fit: str | None = None) -> str:
        """The recipe (JSON text) of a molecular ``NAO`` run: the ``hubbard_u`` text attached, the ``fit`` entry of a ``two_body`` density fit, and ``oriented_grid`` set when the wedge of the point group is swept."""
    def resolve_mean_field_route(self, has_moment_vectors: bool, has_molecular_smearing: bool, has_spin_orbit: bool, particles: tuple[int, int], unrestricted: bool, checkpointed: bool) -> tuple[str, str | None]: ...
    def validate_calculate(self, properties: Sequence[str], *, is_periodic: bool, precision: str, kinetic: str, project_translation_false: bool, n_atoms: int, is_paw_basis: bool, xc: str) -> dict[str, bool]: ...
    def requested_derivatives(self) -> dict[str, bool]:
        """``{"forces": ..., "stress": ...}``: whether either was asked of any ``calculate()`` of this session, the flags of a crystal solve that computes them on its own SCF."""
    def validate_periodic_entry(self, has_excited_state: bool, xc: str) -> None: ...
    def validate_periodic_post_load(self, *, requested_xc: str | None, xc: str, precision: str, loaded_crystal_path: str | None, loaded_precision: str | None, crystal_functional: str, exxdiv_treatment: str) -> None: ...
    def validate_finite_size(self, scheme: str, is_periodic: bool, has_spin_orbit: bool) -> str: ...
    @staticmethod
    def hubbard_response_units(alphas: Sequence[float], *, tolerance: float | None = None, spread_tolerance: float | None = None, atomic_units: bool = False) -> tuple[str, float, list[float], float | None, float | None]: ...
    def run_results(self, energy_ha: float, free_energy_ha: float, *, cells: int = 1, periodic_magmom: float | None = None, particles: tuple[int, int] | None = None) -> dict[str, float]: ...
    def checkpoint_method_name(self) -> str: ...
    @staticmethod
    def parse_method(xc: object = None, vdw: object = None) -> tuple[str | None, str | None]: ...
    @staticmethod
    def mbd_options(*, xc: str | None = None, vdw: str | None = None, mbd_beta: object = None, mbd_gradients: object = None, mbd_expansion: object = None, mbd_eigenvalue_remapping: object = None, mbd_kpts: object = None, mbd_r_sr_cut: object = None, mbd_n_freq: object = None, mbd_volume_ratios: object = None, mbd_params: object = None) -> dict[str, Any]: ...
    @staticmethod
    def excited_state_options(value: dict[str, Any] | None) -> dict[str, ExcitedStateTarget]: ...
    @staticmethod
    def molecular_excitations(mean_field: MeanField, *, num_states: int, approximation: str = "tda", spin: str | None = None, kernel: str = "adiabatic", tolerance: float = 1e-5, max_iterations: int = 200) -> MolecularExcitations: ...
    @staticmethod
    def crystal_excitations(result: PeriodicResult, *, num_states: int = 5, approximation: str = "tda", spin: str | None = None, kernel: str | None = None, tolerance: float = 1e-5, max_iterations: int = 200, atomic_units: bool = False, bands: tuple[int, int] | None = None, scissor: float = 0.0, cutoff: float | None = None, symmetry: bool = True, kpts: tuple[int, int, int] | None = None) -> dict[str, Any]: ...
    @staticmethod
    def molecular_real_time(mean_field: MeanField, *, direction: tuple[float, float, float] | list[float] | str, strength: float, time_step: float, duration: float, atomic_units: bool = False, kick: str = "density", gauge: str | None = None, propagator: str = "etrs", corrector_tolerance: float = 1e-6, max_corrector_iterations: int = 8, max_energy_drift: float | None = 0.05, kernel: str = "adiabatic", kpts: tuple[int, int, int] | None = None) -> dict[str, Any]: ...
    @staticmethod
    def crystal_real_time(result: PeriodicResult, *, direction: tuple[float, float, float] | list[float] | str, strength: float, time_step: float, duration: float, atomic_units: bool = False, kick: str = "density", gauge: str | None = None, kernel: str = "adiabatic", propagator: str = "etrs", corrector_tolerance: float = 1e-6, max_corrector_iterations: int = 8, max_energy_drift: float | None = 0.05, kpts: tuple[int, int, int] | None = None, formulation: str = "fixed") -> dict[str, Any]: ...
    @staticmethod
    def crystal_dielectric_function(result: PeriodicResult, *, energies: Sequence[float] | NDArray[np.float64] | None = None, damping: float = 0.1, atomic_units: bool = False, kernel: str = "hartree", bands: tuple[int, int] | None = None, scissor: float = 0.0, cutoff: float | None = None, direction: str | Sequence[float] | None = None, kpts: tuple[int, int, int] | None = None, alpha: float | None = None, solvent_optical_mode: str | None = None, drude_damping: float | None = None) -> dict[str, Any]: ...
    @staticmethod
    def crystal_g0w0(result: PeriodicResult, *, cutoff: float | None = None, exchange_cutoff: float | None = None, bands: tuple[int, int] | None = None, omega_p: float | None = None, damping: float | None = None, self_consistent_omega: bool = False, symmetry: bool = True, atomic_units: bool = False, kpts: tuple[int, int, int] | None = None, solvent_optical_mode: str | None = None) -> dict[str, Any]: ...
    @staticmethod
    def crystal_gw_bands(result: PeriodicResult, qp_eigenvalues: Sequence[Sequence[float]], k_points_frac: Sequence[Sequence[float]], *, kpts: tuple[int, int, int] | None = None, atomic_units: bool = False) -> dict[str, Any]: ...
    @staticmethod
    def crystal_gw_dos(result: PeriodicResult, qp_eigenvalues: Sequence[Sequence[float]], energies: Sequence[float], *, width: float = 0.1, atomic_units: bool = False) -> dict[str, Any]: ...
    @staticmethod
    def molecular_xas(reference: MeanField, *, absorbing_atom: int = 0, core_hole: str = "hch1s", energies: Sequence[float], broadening: str = "gaussian", fwhm: float = 0.5, fwhm_max: float | None = None, e_onset: float | None = None, e_ramp_end: float | None = None, dscf_onset: float | None = None, polarization: tuple[float, float, float] | None = None, atomic_units: bool = False) -> dict[str, Any]: ...
    @staticmethod
    def crystal_xas(result: PeriodicResult, *, absorbing_atom: int = 0, core_hole: str = "hch1s", energies: Sequence[float], broadening: str = "gaussian", fwhm: float = 0.5, fwhm_max: float | None = None, e_onset: float | None = None, e_ramp_end: float | None = None, dscf_onset: float | None = None, polarization: tuple[float, float, float] | None = None, kpts: tuple[int, int, int] | None = None, atomic_units: bool = False) -> dict[str, Any]: ...
    @staticmethod
    def generate_core_hole_paw(symbol: str, *, functional: str = "pbe", relativity: str = "scalar", core_hole: str = "hch1s", output_path: str) -> str: ...
    @staticmethod
    def kpts(kpts: object) -> dict[str, Any]: ...
    @staticmethod
    def supercell_mesh(spec: dict[str, Any], pbc: Sequence[bool]) -> tuple[int, int, int]: ...
    @staticmethod
    def crystal_orbitals(value_: object) -> str: ...
    @staticmethod
    def eigensolver(given: object) -> str | None: ...
    @staticmethod
    def smearing(smearing: object) -> tuple[object, float] | None: ...
    @staticmethod
    def grid_spacing(given: object) -> float: ...
    @staticmethod
    def dos_integration(integration: object, irreducible: bool) -> None: ...
    @staticmethod
    def state_files(save_state: object, load_state: object, checkpoint: object, resume: object) -> None: ...
    @staticmethod
    def charge(given: object) -> int: ...
    @staticmethod
    def checkpoint_every(every: object, checkpoint: object) -> int | None: ...
    @staticmethod
    def scf_checkpoint(quantum: bool, checkpoint: object, every: int | None, resume: object) -> dict[str, str | int]: ...
    @staticmethod
    def state_weights(num_states: object, weights: object) -> NDArray[np.float64]: ...

def capability_table() -> list[tuple[str, str, str, str, str]]: ...
def functional_table() -> list[dict[str, Any]]: ...
def embedding_spec(options: dict[str, Any], quantum: bool) -> dict[str, Any] | None:
    """The ``embedding`` entry of the calculation's ``options`` validated, defaults filled in (``None`` when it is not given); ``ValueError`` for a classical method, a Hamiltonian, active space or particle counts supplied beside it, an unknown key or choice, ``NotImplementedError`` for a localizer not available yet."""
def embedding_citations(embedding: dict[str, Any] | None) -> list[str]:
    """The bibliography keys of a validated ``embedding`` option (a dict); none for ``None``."""
def embedding_select(diagnostics: dict[str, Any], energies: Sequence[float]) -> int:
    """Record the final ``energies`` (Hartree) of the candidates of an embedded open shell in its ``diagnostics`` (``"energy"`` of each of ``"candidates"``) and mark the lowest as ``"selected"``; its position."""
def mbd_rsscs(numbers: Sequence[int], positions_bohr: NDArray[np.float64], *, functional: str = "pbe", volume_ratios: NDArray[np.float64] | None = None, beta: float | None = None, lattice_bohr: NDArray[np.float64] | None = None, kpoints: NDArray[np.float64] | None = None, weights: NDArray[np.float64] | None = None, kpts: tuple[int, int, int] | None = None, gradients: bool = True, expansion: int | None = None, eigenvalue_remapping: bool = True, r_sr_cut_angstrom: float | None = None, n_freq: int = 15, params: dict[str, Any] | None = None) -> dict[str, Any]: ...
def dispersion_total(parts: Sequence[float], total: str, ts_energy_ha: float | None = None, system: str = "molecule") -> float: ...
def grid_blas_threads() -> int: ...
def worker_threads(workers: int) -> int: ...
def farm_layout(tasks: Sequence[tuple[str, int | None, Sequence[int]]], workers: int, threads: int | None = None, node_memory_mb: int | None = None) -> tuple[int, int, int, int, int]:
    """``(workers, threads, memory_mb, cores, node_memory_mb)`` of a task farm: ``tasks`` are ``(label, memory_mb or None, processor counts of its layout)``; the cores are split between ``workers`` concurrent tasks and the node's memory shared, or the layout is refused by name (``farm::farm_layout``)."""
def scan_range(start: float, stop: float, count: int) -> list[float]:
    """``count`` evenly spaced values from ``start`` to ``stop``, both included and exact (``scan::range_points``); refused by name when not finite or ``count`` is outside 2 to 10000."""
def scan_bond(positions: Sequence[Sequence[float]], atoms: tuple[int, int], moving: Sequence[int], distances: Sequence[float]) -> list[list[list[float]]]:
    """One position set per distance: the pair ``atoms`` takes each distance, the ``moving`` atoms (holding the second, not the first) translate together along the bond axis, the rest stays, in the unit of ``positions`` (``scan::bond_scan``)."""
def scan_cell(cell: Sequence[Sequence[float]], positions: Sequence[Sequence[float]], scales: Sequence[float]) -> list[tuple[list[list[float]], list[list[float]]]]:
    """``(cell, positions)`` of every scale, both multiplied by it, so the volume is the scale cubed times the original (``scan::cell_scan``)."""
def scan_displacements(positions: Sequence[Sequence[float]], step: float) -> list[tuple[int, int, int, list[list[float]]]]:
    """The ``6 N`` central-difference displacements as ``(atom, axis, sign, positions)``: each atom moved by plus (``sign`` 1) and minus (-1) ``step`` along x, y, z (``axis`` 0 to 2), in the order atom, axis, sign, in the unit of ``positions`` (``scan::displacement_scan``)."""
def relativity_kappa_of(l: int, j: float) -> int: ...
def relativity_l_of(kappa: int) -> int: ...
def relativity_j_of(kappa: int) -> float: ...
def relativity_degeneracy(kappa: int) -> int: ...
def relativity_kappa_values(l: int) -> list[int]: ...
def relativity_spin_orbit_difference(values: dict[int, float], l: int) -> float: ...

class CrystalGuess:
    """Lightweight warm-start Fock guess extracted from a converged ``CrystalState``."""
    ...

class CrystalState:
    """The converged state of an energy-only ``nao_crystal`` solve (its ``crystal_state`` entry), kept so derivatives, volumetric fields, LDOS/STM, G0W0, BSE, and SHG run directly on that state without another SCF."""
    def warm_start(self) -> CrystalGuess: ...
    def derivatives(self, *, stress: bool = False) -> dict[str, Any]: ...
    def ldos(self, fermi_ha: float, e_min_ha: float, e_max_ha: float, shape: Sequence[int], *, fermi_referenced: bool = True, smearing: str = "step", smearing_width_ha: float = 0.005) -> dict[str, Any]: ...
    def stm(self, fermi_ha: float, bias_v: float, grid_xy: Sequence[int], *, mode: str = "constant_height", z_bohr: float = 3.0, isovalue: float = 1e-4, z_min_bohr: float = 0.5, z_max_bohr: float = 6.0, nz: int = 16, relative_to_top_atom: bool = True, smearing: str = "fermi-dirac", smearing_width_ha: float = 0.005, spin: int | None = None) -> dict[str, Any]: ...
    def volumetric_field(self, quantity: str = "density", shape: Sequence[int] | None = None, *, charge: float = 0.0, grid_spacing: float | None = None) -> dict[str, Any]: ...
    def gw(self, *, functional: str = "lda", bands: tuple[int, int] | None = None, omega_p: float | None = None, damping: float | None = None, self_consistent_omega: bool = False, symmetry: bool = True, atomic_units: bool = False, cutoff: float | None = None, exchange_cutoff: float | None = None) -> dict[str, Any]: ...
    def gw_bands(self, qp_eigenvalues: Sequence[Sequence[float]], k_points_frac: Sequence[Sequence[float]], *, atomic_units: bool = False) -> dict[str, Any]: ...
    def gw_dos(self, qp_eigenvalues: Sequence[Sequence[float]], energies: Sequence[float], *, width: float = 0.1, atomic_units: bool = False) -> dict[str, Any]: ...
    def bse(self, *, num_states: int = 5, approximation: str = "tda", spin: str | None = None, bands: tuple[int, int] | None = None, scissor: float = 0.0, qp_eigenvalues: Sequence[Sequence[float]] | None = None, dielectric: bool = False, energies: Sequence[float] | None = None, damping: float = 0.1, direction: Any = None, energy_scale: float = 1.0, unit: str = "Ha", krylov: int = 300) -> dict[str, Any]: ...
    def shg(self, *, functional: str = "lda", energies: Sequence[float] | None = None, damping: float = 0.1, atomic_units: bool = False, bands: tuple[int, int] | None = None, scissor: float = 0.0, symmetry: bool = True, kpts: Sequence[int] | None = None) -> dict[str, Any]: ...

class ParquetTable(TypedDict):
    num_rows: int
    columns: dict[str, NDArray[np.float64] | list[str]]
    metadata: dict[str, str]

class ParquetFooter(TypedDict):
    num_rows: int
    num_row_groups: int
    created_by: str
    columns: list[tuple[str, str]]
    metadata: dict[str, str]

class Geometry:
    def __init__(self, numbers: Sequence[int], positions: NDArray[np.float64],
                 cell: NDArray[np.float64], pbc: Sequence[bool] = ...,
                 units: str = "angstrom", ghosts: Sequence[int] = ...,
                 initial_charges: Sequence[float] | None = None) -> None: ...
    @property
    def total_initial_charge(self) -> float: ...
    @property
    def numbers(self) -> list[int]: ...
    @property
    def ghosts(self) -> list[int]: ...
    @property
    def pbc(self) -> list[bool]: ...
    @property
    def positions_bohr(self) -> NDArray[np.float64]: ...
    @property
    def cell_bohr(self) -> NDArray[np.float64]: ...

class Grid:
    def __init__(self, shape: Sequence[int], inverse_metric: NDArray[np.float64], dv_bohr3: float) -> None: ...
    @staticmethod
    def orthogonal(shape: Sequence[int], spacing_bohr: Sequence[float]) -> Grid: ...
    @property
    def shape(self) -> list[int]: ...
    @property
    def points(self) -> int: ...
    @property
    def dv_bohr3(self) -> float: ...

class Workspace:
    def to_numpy(self) -> NDArray[np.float64]: ...
    def fill(self, value: float) -> None: ...

class LiveProgress:
    """The context manager of ``Context.live_progress``."""
    def __enter__(self) -> LiveProgress: ...
    def __exit__(self, kind: type[BaseException] | None, value: BaseException | None, traceback: Any) -> bool: ...
    def emitted(self) -> list[str]: ...
    def scf_clock_times(self) -> list[str]: ...

class Context:
    def periodic_paw_matrices(self, projections: NDArray[np.complex128], overlap: NDArray[np.float64] | NDArray[np.complex128], ionic: NDArray[np.float64] | NDArray[np.complex128], grid_overlap: NDArray[np.complex128], kinetic: NDArray[np.complex128], local: NDArray[np.complex128]) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]: ...
    def periodic_overlap(self, orbitals: NDArray[np.complex128], dv: float) -> NDArray[np.complex128]: ...
    def spin_orbit_angular(self, l: int, *, real: bool = False) -> NDArray[np.complex128]: ...
    def spin_orbit_pair(self, left: NDArray[np.complex128], right: NDArray[np.complex128], channels: list[tuple[int, bool, list[int], NDArray[np.complex128]]], *, hermitian: bool = False) -> NDArray[np.complex128]: ...
    def remove_force_translation(self, values: NDArray[np.float64] | NDArray[np.float32]) -> NDArray[np.float64] | NDArray[np.float32]: ...
    def fit_proposal(self, data: str, *, group_by: str = "molecule", fractions: Sequence[float] = ..., seed: int = 0, folds: int | None = None, gnn_epochs: int = 100, mixing: float = .3, temperature: float = 1., kinds: Sequence[str] = ..., precision: str = "float64") -> str:
        """The proposal-model file of a training run in ``precision``: the records are rounded once into it, the networks and rankers are trained in it, and the file holds its numbers (a ``float32`` model's are exactly ``float32`` values)."""
    def fit_edit_proposal(self, data: str, *, group_by: str = "molecule", l2: float = 1e-2, moves: Sequence[str] = ..., precision: str = "float64") -> str: ...
    def active_space_dimension(self, qubits: int, num_particles: Sequence[int] | None = None) -> int: ...
    def expressibility_kl(self, fidelities: NDArray[np.float64], bins: int, dimension: int) -> float: ...
    def basis_size(self, geometry: Geometry, *, basis_spec: str) -> int: ...
    def spin_mixed(self, operator: PauliOperator, n_spatial_orbitals: int, num_particles: Sequence[int], *, mapping: str = "jordan_wigner") -> bool:
        """Whether ``operator`` conserves the electron count but not the alpha and beta counts separately (a spinor Hamiltonian, which ``quantum_problem`` builds as a spinor problem)."""
    def quantum_problem(self, operator: PauliOperator, n_spatial_orbitals: int, num_particles: Sequence[int], *, mapping: str = "jordan_wigner", sector: bool = True, symmetry_sector: bool = False, include_singles: bool = True, sparse: bool = False, pool: str = "fermionic", precision: str = "float64", taper: bool = False, register_free: bool = False) -> QuantumProblem: ...
    def density_of_states(self, levels: NDArray[np.float64], weights: NDArray[np.float64] | None, axis: NDArray[np.float64], *, width_ha: float = .01, spinor: bool = False) -> NDArray[np.float64]:
        """The Gaussian density of states of ``levels`` ``(spins, nk, bands)`` (Hartree) on ``axis`` (Hartree): each level holds two electrons for the one channel of a scalar calculation, one otherwise (``spinor`` or several channels; ``derived::level_degeneracy``)."""
    def dos_energy_axis(self, levels_ha: NDArray[np.float64], npoints: int, width: float, energies: Sequence[float] | None = None) -> NDArray[np.float64]:
        """The axis (eV) of a Gaussian density of states of standard deviation ``width`` eV. The width is checked first, whichever axis is asked for (positive and finite, else the ``ValueError`` of the broadening); then the axis is ``energies`` as given, or an even one over ``levels_ha`` (Hartree) widened by eight widths."""
    def radial_hartree(self, r: NDArray[np.float64], density: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def xc_points(self, functional: str, variables: NDArray[np.float64], *, relativistic: bool = False) -> NDArray[np.float64]: ...
    def hybrid_points(self, variables: NDArray[np.float64], *, omega: float = 0.11, exact_fraction: float = 0.25) -> NDArray[np.float64]: ...
    def nonlocal_correlation(self, grid: SpatialGrid, density: NDArray[np.float64], sigma: NDArray[np.float64], *, b: float = 11.95, c: float = 0.0093, q_min: float = 1e-4, q_cut: float = 0.5, nodes: int = 16, padding: int = 2) -> dict: ...
    def tkatchenko_scheffler(self, geometry: Geometry, functional: str, volume_ratios: NDArray[np.float64] | None = None, s_r: float | None = None, r_max_angstrom: float | None = None, l_decay_angstrom: float | None = None) -> dict[str, Any]: ...
    def mbd(self, geometry: Geometry, functional: str, options: dict[str, Any], *, periodic: PeriodicResult | None = None, reference: MeanField | None = None, crystal: Crystal | None = None) -> dict[str, Any]: ...
    def read_snapshot(self, path: str, kind: str) -> Snapshot: ...
    def read_snapshot_header(self, path: str, kind: str) -> Snapshot: ...
    def parse_snapshot(self, text: str, kind: str) -> Snapshot: ...
    def read_parquet(self, path: str) -> ParquetTable: ...
    def read_parquet_metadata(self, path: str) -> ParquetFooter: ...
    def write_parquet(self, path: str, columns: dict[str, NDArray[np.float64] | list[str]], metadata: dict[str, str], compression: str = "zstd") -> None: ...
    def qwc_groups(self, labels: Sequence[str], weights: Sequence[float] | None = None) -> list[tuple[str, list[int]]]: ...
    def count_expectations(self, labels: Sequence[str], counts: Sequence[tuple[str, float]]) -> list[float]: ...
    def count_statistics(self, labels: Sequence[str], counts: Mapping[str, float], circuit: Sequence[str], angles: Sequence[float], basis: str, verifier: Verifier | None = None) -> tuple[list[float], list[float]]:
        """``(values, standard errors)`` of ``labels`` read off the bit-string ``counts`` of ``basis``, measured after the Pauli rotations ``circuit`` at ``angles``; ``sqrt(max(1 - v^2, 0) / N)`` over the ``N`` counted shots. With a ``verifier`` the counts that violate a symmetry diagonal in that frame are discarded first, and ``N`` is the shots kept; without one the frame is not read (``measurement::count_statistics``, ``verification::Verifier::read``)."""
    def qwc_hamiltonian(self, terms: Sequence[tuple[str, float, float]], drop_identity: bool = True, atol: float = 1e-12) -> tuple[list[tuple[str, list[tuple[str, float, float]]]], float]:
        """``(groups, identity)``: the qubit-wise-commuting groups ``[(basis, [(label, re, im)])]`` of the strings above ``atol`` and the identity coefficient (``execution::qwc_hamiltonian``)."""
    def basis_chunks(self, labels: Sequence[str], max_bases: int | None = None, weights: Sequence[float] | None = None) -> list[list[int]]:
        """Label positions of each submission of whole commuting bases, ``max_bases`` to a submission (``execution::basis_chunks``)."""
    def batch_size(self, requests: Sequence[Sequence[str]]) -> tuple[int, int]:
        """``(strings, bases)`` of a batch of measurement requests, one circuit each (``execution::batch_size``)."""
    def state_expectations(self, labels: Sequence[str], state: NDArray[np.complex64] | NDArray[np.complex128]) -> list[float]:
        """``<psi|P|psi>`` of each string on a whole-register state (``measurement::state_expectations``), computed in the state's precision."""
    def compile_circuit(self, num_qubits: int, occupied: Sequence[int], generators: Sequence[Sequence[tuple[str, float, float]]], parameters: Sequence[float]) -> list[tuple[str, int, int | None, float | None]]: ...
    def measurement_cost(self, bases: int, *, max_bases_per_job: int | None = None, job_per_basis: bool = False, shots: int = 0, noise_factors: int = 1, randomizations: int = 1, shots_per_randomization: int = 0) -> tuple[int, int]:
        """``(jobs, shots)`` one measurement of ``bases`` qubit-wise-commuting bases costs (``execution::measurement_cost``)."""
    def run_ledger(self, *, jobs: int | None = None, total_shots: int | None = None) -> RunLedger: ...
    def write_field(self, path: str, data: NDArray[np.float64], origin: Sequence[float], step: Sequence[Sequence[float]], numbers: Sequence[int], positions: Sequence[Sequence[float]], *, format: str = "cube", charges: Sequence[float] | None = None, cell: Sequence[Sequence[float]] | None = None, periodic: bool = False, comment: str = "") -> None: ...
    def write_bands(self, path: str, energies: NDArray[np.float64], reciprocal_cell: Sequence[Sequence[float]], fermi_level: float, *, comment: str = "Mandacaru band energies") -> None: ...
    def read_bands(self, path: str) -> dict[str, Any]:
        """``{"energies", "reciprocal_cell", "fermi_level"}`` of a ``.bxsf`` file (``volumetric::read_bxsf``): the energies ``(bands, n1, n2, n3)`` on the periodic mesh, the closing planes dropped; the reciprocal vectors as rows, as written."""
    def __init__(self, threads: int | None = None, kpts: int = 1, bands: int = 1, memory_limit_bytes: int = 34359738368, disk_offload_bytes: int | None = None, scratch_dir: str | None = None, auto: bool = False, device: bool = True) -> None: ...
    @property
    def auto(self) -> bool:
        """Whether the processors are spread over the k-point tasks of each region (the ``auto`` layout, a calculation that names none)."""
    @property
    def threads(self) -> int: ...
    @property
    def kpts(self) -> int: ...
    @property
    def bands(self) -> int: ...
    @property
    def workers(self) -> int: ...
    @property
    def parallelization(self) -> dict[str, int]: ...
    @property
    def memory_limit_bytes(self) -> int: ...
    @property
    def disk_offload_bytes(self) -> int: ...
    @property
    def disk_archived_bytes(self) -> int: ...
    def release_freed_memory(self) -> bool: ...
    @property
    def memory_used_bytes(self) -> int: ...
    @property
    def memory_peak_bytes(self) -> int: ...
    @property
    def worker_peak(self) -> int: ...
    @property
    def workers_launched(self) -> int: ...
    def live_progress(self, path: str | None, append: bool, echo: TextIO | None, unit: str = "eV") -> LiveProgress:
        """The rows of the step about to run, written as each iteration completes
        (``with context.live_progress(path, append, echo, unit): ...``): appended to ``path``
        (emptied first unless ``append``) and flushed, and written to ``echo``. A clean exit cuts
        them from ``path`` for the step's record; an exception keeps them, ended by ``[STOPPED]``
        and the reason."""
    def stage_seconds(self, since: Sequence[tuple[str, float]] | None = None) -> list[tuple[str, float]]:
        """The exclusive wall seconds of every native stage the context has timed, in the order the stages first closed (``Context::stage_seconds``); with ``since`` (an earlier answer), what each stage gained after it, the ones that gained nothing left out (``Context::stage_seconds_since``)."""
    def peaks(self) -> dict[str, float | int | str]:
        """``{"context_peak_MiB", "workers_peak", "device"}``: the reservation peak, the most worker threads that ran at once, and the Metal device the float32 kernels ran on with what ran there (or why none did), as ``[PERFORMANCE]`` writes them."""
    def workspace(self, elements: int) -> Workspace: ...
    def pauli_operator(self, num_qubits: int, terms: Sequence[tuple[str, float, float]]) -> PauliOperator: ...
    def propagator(self, num_qubits: int, terms: Sequence[tuple[str, float, float]], *, order: int = 2, precision: str = "float64") -> Propagator: ...
    def mp2(self, one: NDArray[np.complex128], two: NDArray[np.complex128], occupied: int) -> dict: ...
    def mp2_from_block(self, oovv: NDArray[np.float64], energies: NDArray[np.float64], occupied: int, canonical: NDArray[np.float64]) -> dict: ...
    def fermion_operator(self, n_modes: int, num_particles: Sequence[int] | None, terms: Sequence[tuple[Sequence[tuple[int, bool]], float, float]], *, mapping: str = "jordan_wigner") -> PauliOperator:
        """``sum c prod a`` mapped to qubits. ``num_particles`` fixes the spin-blocked sector and is required by ``parity_reduced``; ``None`` takes any mode count and the three plain encodings (``Encoding::plain``)."""
    def fermion_integral_terms(self, one: NDArray[np.float64] | NDArray[np.complex128], two: NDArray[np.float64] | NDArray[np.complex128] | None = None, *, tol: float = 1e-12) -> list[tuple[list[tuple[int, bool]], float, float]]:
        """The terms of ``sum h_pq a+_p a_q + 1/2 sum <pq|rs> a+_p a+_q a_s a_r`` from ``(n, n)`` and ``(n, n, n, n)`` spin-orbital integrals in lexicographic order, entries at or below ``tol`` skipped (``fermion_terms::from_spin_orbital``)."""
    def fermion_spatial_terms(self, one: NDArray[np.float64] | NDArray[np.complex128], two: NDArray[np.float64] | NDArray[np.complex128] | None = None, spin: NDArray[np.float64] | NDArray[np.complex128] | None = None, *, tol: float = 1e-12) -> tuple[int, list[tuple[list[tuple[int, bool]], float, float]]]:
        """``(2M, terms)`` of spatial integrals ``(M, M)``/``(M, M, M, M)``, or spin-resolved ``(2, M, M)``/``(2, 2, M, M, M, M)``, in the spin-orbital order ``P = p + sigma M``, plus an optional ``(2M, 2M)`` one-body term; the spin-orbital tensor is never formed (``fermion_terms::from_spatial``)."""
    def load_hamiltonian(self, path: str, *, sector: bool = True, symmetry_sector: bool = False, dense: bool = False, include_singles: bool = True, sparse: bool = False, precision: str = "float64") -> QuantumProblem: ...
    def periodic_problem(self, metadata_json: str, arrays: dict[str, NDArray], *, consume: bool = False) -> PeriodicProblem: ...
    def periodic_compensation_couplings(self, lattice: Sequence[Sequence[float]], centers: Sequence[Sequence[float]], charges: Sequence[float], radii: Sequence[float], channels: Sequence[tuple[int, int, int]], tables: Sequence[tuple[float, int, NDArray[np.float64], NDArray[np.float64]]] | None = None, sigma: float = ..., cutoff: float = ...) -> tuple[NDArray[np.complex128], NDArray[np.complex128], float]: ...
    def periodic_reciprocal_vectors(self, lattice_columns: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def periodic_problem_from_request(self, request_json: str, dataset_paths: list[str]) -> PeriodicProblem | DistributedProblem: ...
    def _periodic_problem_from_request(self, request_json: str, dataset_paths: list[str]) -> PeriodicProblem | DistributedProblem:
        """The crystal of a request: the whole crystal of one process, or, in a group of more than one rank (``process_group``), this rank's share of the k-points (``DistributedProblem``)."""
    def load_crystal(self, path: str) -> PeriodicProblem: ...
    def kmesh(self, size: Sequence[int], *, gamma: bool = False, rotations: Sequence[Sequence[int]] = (), time_reversal: bool = True) -> dict: ...
    def fermi_distribution(self, eigenvalues: Sequence[Sequence[float]], weights: Sequence[float], electrons: float, *, method: str = "fermi-dirac", width_ha: float = ..., degeneracy: float = 2.) -> dict: ...
    def ewald(self, positions_bohr: NDArray[np.float64], charges: NDArray[np.float64], cell_bohr: NDArray[np.float64], *, accuracy: float = 1e-12, eta: float | None = None, points_bohr: NDArray[np.float64] | None = None, softening_bohr: float = 0.) -> dict: ...
    def wilson_loop(self, links: NDArray[np.complex128], *, tolerance: float = 1e-10) -> tuple[float, float]:
        """``(gamma, smallest)``: the Berry phase ``-sum arg det U`` on (-pi, pi] of a closed string of links ``(n_links, n, n)`` (each polar-unitarized) and their smallest singular value; a link below ``tolerance`` raises ``ValueError`` (``periodic::berry::links::string_phase``)."""
    def sample_basis(self, geometry: Geometry, coordinates: NDArray[np.float64], *, basis_spec: str) -> NDArray[np.float64]: ...
    def molecular_integrals(self, geometry: Geometry, *, basis_spec: str, spacing_bohr: float = ..., grid: SpatialGrid | None = None, kinetic: str = "spectral", cholesky_tolerance: float | None = None, precision: str = "float64") -> MolecularIntegrals: ...
    def molecular_integrals_f32(self, geometry: Geometry, *, basis_spec: str, spacing_bohr: float = ..., grid: SpatialGrid | None = None, kinetic: str = "spectral", cholesky_tolerance: float | None = None) -> MolecularIntegralsF32: ...
    def paw_molecular_integrals(self, geometry: Geometry, grid: SpatialGrid | None, metadata: str, arrays: dict[str, np.ndarray], *, kinetic: str = "spectral", cholesky_tolerance: float = ..., precision: str = "float64", consume: bool = False, integration_level: int | None = None) -> MolecularIntegrals: ...
    def solve_atom(self, atomic_number: int, *, points: int = 4000, r_max: float = 25., max_iterations: int = 200, tolerance: float = 1e-6, mixing: float = .3, configuration: Sequence[tuple[int, int, float]] | None = None, confinement: NDArray[np.float64] | None = None, functional: str = "lda", relativity: str = "none") -> dict: ...
    def relaxed_configuration(self, atomic_number: int, *, functional: str = "lda", relativity: str = "none", r_max: float = 25., points: int | None = None) -> list[tuple[int, int, float]]: ...
    def solve_radial(self, r: NDArray[np.float64], potential: NDArray[np.float64], l: int, n_nodes: int, *, relativity: str = "none", kappa: int | None = None, atomic_number: float = 0., energy_guess: float | None = None) -> tuple[NDArray[np.float64], float]: ...
    def lda_terms(self, density: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def exchange_correlation(self, grid: SpatialGrid, densities: NDArray[np.float64], *, functional: str = "lda", kinetic_densities: NDArray[np.float64] | None = None, gradient_densities: NDArray[np.float64] | None = None, relativistic: bool = False) -> dict: ...
    def poisson(self, grid: SpatialGrid, density: NDArray[np.complex128], *, periodic: bool = False, slab_axis: int | None = None) -> NDArray[np.complex128]: ...
    def laplacian(self, grid: Grid, fields: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def laplacian_f32(self, grid: Grid, fields: NDArray[np.float32]) -> NDArray[np.float32]: ...
    def one_body(self, grid: Grid, orbitals: NDArray[np.complex128], potential: NDArray[np.float64]) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]: ...
    def project(self, dv_bohr3: float, orbitals: NDArray[np.complex128], projectors: NDArray[np.complex128]) -> NDArray[np.complex128]: ...
    def bessel(self, l: int, radii: NDArray[np.float64], wave_numbers: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fourier_bessel(self, l: int, radii: NDArray[np.float64], weighted: NDArray[np.float64], wave_numbers: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def eigenpair(self, diagonal: NDArray[np.float64], off_diagonal: NDArray[np.float64], index: int) -> tuple[float, NDArray[np.float64]]: ...
    def paw_eigenpair(self, radii: NDArray[np.float64], potential: NDArray[np.float64], projectors: NDArray[np.float64], coupling: NDArray[np.float64], overlap: NDArray[np.float64], *, state: int = 0, vectors: bool = True) -> tuple[float, NDArray[np.float64] | None]: ...
    def numerov(self, coefficient: NDArray[np.float64], source: NDArray[np.float64], initial: NDArray[np.float64], step_squared: float, boundary: int, inward: bool = False) -> NDArray[np.float64]: ...
    def real_shell(self, coordinates: NDArray[np.float64], center: Sequence[float], support: float, knots: NDArray[np.float64], coefficients: NDArray[np.float64], cutoff: float, l: int, ms: NDArray[np.int32], derivative: int = -1) -> NDArray[np.float64]: ...

ACTIVE_SPACE_METHODS: list[str]
EMBEDDING_LOCALIZERS: list[str]
PLANE_WAVE_SCF_KEYS: list[str]
OPERATOR_POOLS: list[str]
ANSATZ_NAMES: list[str]
TWO_BODY_METHODS: list[str]
MAPPINGS: list[str]
EXCHANGE_DIVERGENCE: list[str]
#: Smallest energy tolerance (Ha) and ADAPT gradient threshold (Ha/rad) a float32 state resolves.

def optimizer_evaluation_bound(method: str, max_iterations: int, max_evaluations: int, track_best: bool = True) -> int | None: ...
def shot_noise(terms: Sequence[tuple[str, float, float]], shots: int, atol: float = 1e-12) -> float:
    """``sum |c_j| / sqrt(shots)`` over the non-identity strings above ``atol`` (``execution::shot_noise``)."""
def twirled_instances(shots: int, randomizations: int | None = None, shots_per_randomization: int | None = None) -> tuple[int, int]:
    """``(randomizations, shots per randomization)`` of twirled instances sharing ``shots``; ``None`` is the estimator's automatic choice (``execution::twirled_instances``)."""
def budget_refusal(key: str, count: int, limit: int) -> str:
    """The message of a refused ``measurement_budget`` ceiling (``key`` is ``"observables"`` or ``"bases"``), with the option that lifts it (``measurement::budget_refusal``)."""
def pool_refusal(pool: str, size: int, generators: int, strings: int, limit: int) -> str:
    """The message of an ADAPT pool whose gradient step needs more than ``limit`` Pauli observables: the pool size, the commutators the walk had formed (``generators``) and the distinct strings they held (``strings``), with the three ways out (``measurement::pool_refusal``)."""
def budget_check(used: tuple[int, int], per: tuple[int, int], times: int = 1, job_limit: int | None = None, shot_limit: int | None = None) -> tuple[tuple[int, int], list[tuple[str, int, int]]]:
    """``((jobs, total_shots) after, [(name, total, limit)] exceeded)`` of ``times`` submissions of ``per`` after ``used``; nothing is recorded (``execution::budget_check``)."""
def run_cost(jobs: Sequence[tuple[int, int | None]], shots: int = 0, noise_factors: int = 1, randomizations: int = 1, shots_per_randomization: int = 0) -> tuple[int, int]:
    """``(jobs, shots)`` a run of ``[(pubs, bases or None), ...]`` jobs charges the run ledger: each job measures ``bases`` bases (one per PUB without them, at least one), priced as ``measurement_cost`` prices one job; a negative ``shots`` is no shots (``measurement::run_cost``)."""
def pool_gradients_measured(max_growth: int, convergence: dict[str, float | None]) -> bool:
    """Whether a shot-based ADAPT run measures the pool's gradients on the device: ``max_growth > 1``, or the ``"gradient"`` test of ``convergence`` is on (``measurement::pool_gradients_measured``)."""
def estimator_precision(shots: int) -> float:
    """``1 / sqrt(shots)``, zero without shots (``execution::estimator_precision``)."""
def mps_job_gigabytes(bases: int) -> float:
    """GB a matrix-product-state simulator holds for one job of ``bases`` bases (``execution::mps_job_gigabytes``)."""
def pauli_fingerprint(n_qubits: int, terms: Sequence[tuple[str, float, float]], atol: float) -> str:
    """The 32-hex-digit digest of a Pauli sum: its terms above ``atol`` sorted by label and written with the decimal places ``atol`` resolves (``term_lists::pauli_fingerprint``)."""
def pauli_term_sum(terms: Sequence[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """Equal labels added where they first occur, in order (``term_lists::sum``)."""
def pauli_term_scale(terms: Sequence[tuple[str, float, float]], real: float, imaginary: float) -> list[tuple[str, float, float]]:
    """Every coefficient times ``real + i imaginary`` (``term_lists::scale``)."""
def pauli_term_drop(terms: Sequence[tuple[str, float, float]], atol: float) -> list[tuple[str, float, float]]:
    """The terms whose coefficient magnitude exceeds ``atol``, in order (``term_lists::drop_small``)."""
def pauli_term_hermitian(terms: Sequence[tuple[str, float, float]], atol: float = 1e-9, drop: float = 1e-12) -> bool:
    """Every coefficient above ``drop`` has an imaginary part below ``atol`` (``term_lists::hermitian``)."""
def fermion_term_sum(terms: Sequence[tuple[Sequence[tuple[int, bool]], float, float]]) -> list[tuple[list[tuple[int, bool]], float, float]]:
    """Equal ladder products added where they first occur (``term_lists::sum``)."""
def fermion_term_scale(terms: Sequence[tuple[Sequence[tuple[int, bool]], float, float]], real: float, imaginary: float) -> list[tuple[list[tuple[int, bool]], float, float]]:
    """Every coefficient times ``real + i imaginary`` (``term_lists::scale``)."""
def fermion_term_product(left: Sequence[tuple[Sequence[tuple[int, bool]], float, float]], right: Sequence[tuple[Sequence[tuple[int, bool]], float, float]]) -> list[tuple[list[tuple[int, bool]], float, float]]:
    """Each pair of terms concatenated, left outer and right inner, equal products added (``term_lists::fermion_product``)."""
def fermion_term_dagger(terms: Sequence[tuple[Sequence[tuple[int, bool]], float, float]]) -> list[tuple[list[tuple[int, bool]], float, float]]:
    """Each product reversed with creation and annihilation exchanged, coefficients conjugated (``term_lists::fermion_dagger``)."""
def fermion_term_modes(terms: Sequence[tuple[Sequence[tuple[int, bool]], float, float]]) -> int:
    """One more than the largest mode any term acts on (``term_lists::fermion_modes``)."""
def to_user_units(values: float | NDArray[np.float32] | NDArray[np.float64] | NDArray[np.complex64] | NDArray[np.complex128], quantity: str, atomic_units: bool = False, cells: int = 1, total: bool = False, plus: NDArray[np.float32] | NDArray[np.float64] | None = None, voigt: bool = False) -> float | NDArray[np.float32] | NDArray[np.float64] | NDArray[np.complex64] | NDArray[np.complex128]:
    """``values`` (atomic units) in user units: ``quantity`` is ``energy``, ``length``, ``force``, ``force_constant``, ``gradient_to_force``, ``stress``, ``area``, ``inverse_energy``, ``polarization`` (e/Bohr^2 to C/m^2), ``conductivity`` (e^2/(hbar Bohr) to S/cm), ``time`` (to fs), ``volume`` (to Angstrom^3), ``wavenumber`` (1/Bohr to 1/Angstrom) or ``current_density`` (e/(Bohr^2 au) to e/(Angstrom^2 fs)); ``atomic_units`` keeps atomic units; ``cells`` divides a supercell value per primitive cell; ``plus`` (user units) is added after; ``total`` sums first and returns a float; ``voigt`` packs a 3x3 or 6-element stress into ASE Voigt order."""
def project_fatbands(weights: NDArray[np.float64], mask: Sequence[bool]) -> NDArray[np.float64]:
    """Sum fatband orbital weights over a boolean orbital mask along the last axis."""
def filter_cutoff_wavevector(*, energy_ev: float | None = None, spacing_bohr: float | None = None) -> float:
    """Resolve a radial-filter cutoff wavevector in 1/Bohr from either ``energy_ev`` or ``spacing_bohr``."""
def default_filter_cutoff(spacing_bohr: float) -> tuple[float, bool, bool]:
    """``(cutoff, capped, clearly_coarser)`` of the default filter cutoff on a grid whose coarsest step is ``spacing_bohr``: the Nyquist cutoff (1/Bohr) of the default grid capped by the grid in use; ``capped`` when the grid is coarser than the default's, ``clearly_coarser`` when by more than the warning ratio (``filter::default_cutoff``)."""
def filter_resolution(spec: bool | str | float, spacing_bohr: float | None = None) -> tuple[float, float | None, bool, bool]:
    """``(cutoff, request_cutoff, capped, clearly_coarser)`` of a normalized ``filter_cutoff`` that is on: ``True`` (``"auto"``), ``"default"`` or an energy in eV, on a grid whose coarsest step is ``spacing_bohr`` (needed unless an energy). ``request_cutoff`` is ``None`` when the cutoff follows the grid (``filter::resolve``)."""
def free_energy_ev(k: float) -> float:
    """``k^2 / 2`` in eV of a free electron of wavevector ``k`` in 1/Bohr (``derived::free_energy_ev``)."""
def stress_log_fields(stress: Sequence[float]) -> list[tuple[str, str]]:
    """``[FORCES]`` stress lines of an ASE Voigt stress in eV/Angstrom^3: the components, the largest and the pressure in GPa."""
def force_summary(forces: NDArray[np.float64]) -> dict[str, Any]:
    """``{"norms", "max", "rms", "net"}`` of ``(atoms, 3)`` forces (``derived::force_summary``)."""
def energy_from_hartree(values: Any, unit: str) -> Any:
    """An energy in Hartree (float, complex or array) in ``unit``."""
def bibliography_records() -> str:
    """Embedded bibliography database as a JSON array (``mandacaru_engine::bibliography::records_json``)."""
class MolecularExcitations:
    """The solved roots of one linear-response request (``molecular::excitations::Excitations``), atomic units. A ``precision="float32"`` molecule's reference (collinear or spinor) responds in float32 and its arrays are ``float32`` (a spinor's complex ones ``complex64``)."""
    def data(self) -> dict[str, Any]:
        """``energies_ha``, ``wavelengths_nm``, ``oscillator_strengths``, ``transition_dipoles_bohr`` ``(n, 3)``, ``velocity_oscillator_strengths``, ``transition_velocities_bohr_inverse`` ``(n, 3)``, ``plus`` and ``minus`` (per spin channel, ``(n, occupied, virtual)``), ``transitions`` (per root, ``(channel, occupied, virtual, weight)``), ``nto_weights``, ``one_center_hartree_ha`` (``None`` off PAW-LCAO Kohn-Sham), ``one_center_xc_ha`` (the one-center exchange-correlation part, at the spherical reference atom; ``None`` off PAW-LCAO Kohn-Sham with LDA or PBE), ``occupied``, ``virtual``, ``orbital_energies_ha`` (per spin channel: one for a closed shell, alpha and beta otherwise), ``spin_squared`` (an array) and ``reference_spin_squared`` (unrestricted references, else ``None``), ``irreps`` (the irrep of each root in an Abelian subgroup of the point group, ``"mixed"`` for a root in more than one; ``None`` when the orbitals have no irreps), ``irrep_blocking`` (one line: the subgroup, the transitions per irrep, whether the operator was applied by irrep, with the measured leakage of the packed operator, or why not), ``approximation``, ``spin``, ``kernel``, ``functional``, ``requested``, ``added``, ``degenerate_tolerance_ha``, ``residuals``, ``iterations``, ``applications``, ``work`` (a dict of counts: ``pair_products``, ``grid_lanes``, ``grid_passes``, ``poisson_solves``, ``xc_evaluations``). A spinor reference (``spin`` ``"spinor"``) has one channel of spinors: complex ``transition_dipoles_bohr`` and ``transition_velocities_bohr_inverse``, and ``plus`` and ``minus`` one complex ``(n, occupied, virtual)`` array each; its ``one_center_hartree_ha`` and ``one_center_xc_ha`` are ``None``."""
    def natural_transition_orbitals(self, root: int, channel: int = 0) -> tuple[list[float], NDArray[np.float64] | NDArray[np.float32] | NDArray[np.complex128], NDArray[np.float64] | NDArray[np.float32] | NDArray[np.complex128]]:
        """``(weights, occupied, empty)`` of ``root`` in spin channel ``channel``: columns in the nonorthogonal atomic basis, descending weight. A spinor reference (one channel; another ``channel`` raises ``ValueError``) gives complex hole and particle spinors of ``2m`` rows, spin-up block first."""
    def transition_density(self, root: int, channel: int = 0) -> NDArray[np.float64] | NDArray[np.float32] | NDArray[np.complex128]:
        """The symmetrized transition density matrix of ``root`` in spin channel ``channel`` in the nonorthogonal atomic basis. A spinor reference (one channel; another ``channel`` raises ``ValueError``) gives the complex ``2m x 2m`` matrix ``<0| psi+_s' psi_s |n>``, spin-up block first."""
    def transition_field(self, root: int, channel: int | None = None, grid: SpatialGrid | None = None, component: str = "real", grid_spacing: float | None = None) -> dict[str, Any]:
        """The transition density of ``root`` sampled on ``grid`` (default the integration grid; ``Excitations::transition_field``): ``channel=None`` the charge transition density, whose dipole with the PAW one-center part is the root's transition dipole (a closed-shell triplet raises ``ValueError``), a channel index its spatial factor. ``data`` (the grid's shape, e/Bohr^3), ``integral``, ``norm``, ``moment_bohr``, ``augmentation_charge``, ``augmentation_dipole_bohr``, ``grid``, ``numbers``, ``positions``, ``charges``. On a spinor reference (``Excitations::spinor_transition_field``) ``channel`` is the Pauli component (``None`` or 0 the charge, 1 to 3 the magnetization along x, y, z) and ``component`` the ``"real"`` or ``"imag"`` part; a real reference takes ``"real"`` only (``"imag"`` raises ``ValueError``)."""
    def natural_transition_orbital_field(self, root: int, index: int = 0, kind: str = "occupied", channel: int = 0, grid: SpatialGrid | None = None, component: str = "auto", spin_component: int | None = None, grid_spacing: float | None = None) -> dict[str, Any]:
        """Sample an occupied or empty natural transition orbital of `root` on `grid`."""
class ExcitedStateTarget:
    """A parsed ``excited_state=`` request and the state it followed at the previous geometry of a scan (``track="overlap"``)."""
def line_spectrum(context: Context, positions: NDArray[np.float64], strengths: NDArray[np.float64], axis: NDArray[np.float64], *, width: float, shape: str = "gaussian") -> NDArray[np.float64]:
    """``sum_n s_n g(x - x_n)`` on ``axis`` with unit-area ``"gaussian"`` (standard deviation ``width``) or ``"lorentzian"`` (half width ``width``) lines (``models::spectrum::line_spectrum``)."""
def time_spectrum(context: Context, samples: NDArray[np.float64], frequencies: NDArray[np.float64], *, time_step: float, strength: float, damping: float, window: str = "exponential", kind: str = "strength", atomic_units: bool = False, current: bool = False) -> tuple[NDArray[np.float64] | NDArray[np.complex128], float]:
    """The response function of a trace sampled in atomic units at ``n time_step`` after a kick of ``strength`` (atomic units), on ``frequencies`` with ``damping`` in eV (Hartree with ``atomic_units``), in user units (``models::time_spectrum::spectrum_in_user_units``): ``kind`` ``"strength"`` (the real ``S``, 1/eV), ``"polarizability"`` (complex ``alpha``, Angstrom^3) or ``"dielectric"`` (complex ``epsilon = 1 - 4 pi i j / ((omega + i damping) A_0)``, exponential window only); ``window`` ``"exponential"`` or ``"gaussian"``; ``current`` marks a crystal's current trace (only ``"dielectric"`` takes it, and it takes only that). ``samples`` is ``(nt,)`` or ``(nt, ...)`` with time first, each trailing column transformed (a ``(nt, 3, 3)`` current tensor gives ``epsilon_ab`` with ``delta_ab``). Returns ``(values, tail)``, ``tail`` the window's weight on the last sample (the largest over the columns)."""
def energy_to_hartree(values: Any, unit: str) -> Any:
    """An energy in ``unit`` (float, complex or array) in Hartree."""
def convert_energy(values: Any, from_unit: str, to_unit: str) -> Any:
    """An energy from ``from_unit`` to ``to_unit``."""
def length_to_bohr(values: Any, unit: str) -> Any:
    """A length in ``unit`` (float or array) in Bohr."""
def energy_unit_factor(unit: str) -> float:
    """The Hartree-to-``unit`` factor of an accepted energy spelling (``units::energy_factor``)."""
def paw_norm_error(q: NDArray[np.float64]) -> float:
    """``|q[0, 0]|`` (zero when empty) of a channel's overlap-correction matrix."""
def electric_field_vector(direction: Sequence[float], strength: float) -> list[float]:
    """``strength * direction`` for a unit Cartesian ``direction`` (norm one to 1e-8); a non-unit direction or a negative strength raises (``fermion_terms::field_vector``)."""
def dipole_one_body(position_integrals: NDArray[np.complex128], field: Sequence[float], nuclear_dipole: Sequence[float], spatial_orbitals: bool = True) -> tuple[NDArray[np.complex128], float]:
    """``(h, constant)`` of ``V = -E . mu``: ``h_pq = E . <p|r|q>`` (alpha and beta blocks with ``spatial_orbitals``) and ``-E . mu_nuc``; non-Hermitian or non-finite integrals raise (``fermion_terms::dipole_one_body``)."""
def require_normalized_state(state: NDArray[np.complex64] | NDArray[np.complex128]) -> None: ...
def periodic_quantum_finite_difference_forces(context: Context, geometry: Geometry, magnetic_moments: Sequence[float], mesh: Sequence[int], *, method: str, basis_spec: str, spacing_bohr: float, cholesky_tolerance: float | None, precision: str, charge: int, n_electrons: int | None, crystal_orbitals: str, active_space: str | None, representation: str, truncation: float | None, scf_options: dict[str, Any], problem_options: dict[str, Any], hva: dict[str, Any] | None, solve_options: dict[str, Any]) -> dict[str, Any]:
    """The central-difference crystal force of a quantum method on a Gaussian supercell, run by the engine from one request (``engine::session::periodic_quantum``): each primitive atom moves by plus and minus the engine's step along each axis, and each displaced energy per cell is a full calculation (supercell integrals, Hartree-Fock reference, model, problem, ansatz, solve) with the calculator's options; ``scf_options``, ``problem_options``, ``hva`` and ``solve_options`` are the dictionaries the calculator passes to those stages. An architecture search, a shot-based problem, an executor, a resume, a checkpoint, carried parameters and an excited state are refused by name. Returns ``{"energies_plus_ha", "energies_minus_ha"}`` (``(N, 3)``, Hartree per cell), ``"forces_ha_per_bohr"`` (``(N, 3)``), ``"scheme"``, ``"step_bohr"`` and ``"warnings"`` (what the displaced solves reported that a calculation warns about, each naming its displacement)."""
def supercell_integrals(context: Context, primitive: Geometry, mesh: Sequence[int], *, basis_spec: str, spacing_bohr: float, cholesky_tolerance: float | None = None, precision: str = "float64") -> MolecularIntegrals:
    """The Born-von Karman supercell Hamiltonian of the Gamma-centered ``mesh`` of ``primitive``: commensurate periodic grid, image-summed orbitals, Ewald electrostatics, Madelung term."""
def paw_supercell_integrals(context: Context, request_json: str, dataset_paths: Sequence[str], mesh: Sequence[int], *, cholesky_tolerance: float | None = None) -> MolecularIntegrals:
    """The PAW-LCAO supercell Hamiltonian of the Gamma-centered ``mesh`` of the crystal of a setup request (as ``Context.periodic_problem_from_request`` takes it; the crystal is set up at Gamma with one spin channel, no mesh reduction and no charge): the crystal's bare one-body operator with the molecular Hartree-Fock one-center operator, its overlap folded from the per-k blocks, the PAW pair Coulomb integrals of the Lowdin functions with the periodic kernel (pivoted Cholesky, read by columns), the ion-ion energy and the Madelung term."""
class BlochReference:
    """What the unfolded bands and the spectral function read of the supercell solution of a ``NAO`` crystal."""

    def highest_occupied_ev(self) -> float:
        """The highest occupied level of the supercell solution in eV."""

def bloch_check_options(explicit_grid: bool, kinetic: str) -> None:
    """``ValueError`` for an explicit grid or a kinetic operator other than the spectral one on a periodic supercell."""
def nao_three_periodic(request: dict[str, Any], what: str) -> dict[str, Any]:
    """The crystal request without ``pbc``; a chain or a layer raises ``NotImplementedError`` naming ``what``."""
def nao_warm_start_key(request: dict[str, Any]) -> tuple[Any, ...]:
    """The entries of a crystal request that must agree for one run's state to start the next one."""
def nao_gradient_request(request: dict[str, Any], embedding: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The keyword arguments of ``nao_crystal_quantum_gradient`` out of the crystal request; with ``embedding``, its options and the SCF settings too."""
def bloch_supercell(integrals: MolecularIntegrals | BlochReference) -> dict[str, Any]:
    """``{"mesh", "n_cells", "kpoints", "madelung_ha", "n_primitive", "orbital_cell", "primitive_orbital", "primitive_atom", "primitive_l"}``; ``ValueError`` for integrals that are not a supercell."""
def bloch_bands(mean_field: MeanField | BlochReference, kpoints: Sequence[Sequence[float]]) -> dict[str, NDArray[np.float64]]:
    """Unfolded mean-field bands: ``{"eigenvalues": (spins, nk, bands), "weights": (spins, nk, bands, n)}`` (Hartree; weights band-major); ``bands`` is ``n``, or ``2n`` in the one channel of a spinor (spin-orbit) reference, each band's weight summed over its two spin components."""
def bloch_correlated_bands(mean_field: MeanField | BlochReference, model: MolecularModel, problem: QuantumProblem, state: NDArray[np.complex64] | NDArray[np.complex128], kpoints: Sequence[Sequence[float]], *, krylov: int = 200) -> dict[str, Any]:
    """Correlated quasiparticle bands interpolated from the commensurate mesh onto ``kpoints`` via Wigner-Seitz Fourier interpolation of ``E^QP(k_mesh) - eps^MF(k_mesh)`` added to unfolded ``eps^MF(k)`` (Hartree), formed in the precision of the problem (its ``state`` has that precision's complex dtype): ``{"eigenvalues": (spins, nk, bands) (float32 at float32), "chemical_potential_ha", "removal_edge_ha", "addition_edge_ha"}`` (the scalars are Python floats)."""
def bloch_spectral_function(mean_field: MeanField | BlochReference, model: MolecularModel, problem: QuantumProblem, state: NDArray[np.complex64] | NDArray[np.complex128], kpoints: Sequence[Sequence[float]], *, eta_ha: float, axis_ha: NDArray[np.float64] | None = None, points: int = 2001, krylov: int = 200) -> dict[str, Any]:
    """Lehmann poles of ``A(k, omega)`` at mesh points, summed in the precision of the problem (its ``state`` has that precision's complex dtype, a state of the other dtype raises ``TypeError``; the arrays below are ``float32`` at float32, scalars are Python floats): flat ``energies``/``weights``/``k``/``orbital``/``spin``/``addition``; ``dominant_energy``, ``dominant_weight``, ``sum_rule`` ``(nk, n, 2)``; ``axis_ha`` (the given one, or ``points`` spanning the poles) and ``values`` ``(nk, axis)``, the Lorentzian trace in 1/Ha; ``ground_energy_ha``, ``removal_edge_ha``, ``addition_edge_ha``, ``chemical_potential_ha`` (their midpoint), ``gap_ha`` (their difference), ``kpoints``, ``n_primitive``."""
def bloch_path_spectral_function(mean_field: MeanField | BlochReference, model: MolecularModel, problem: QuantumProblem, state: NDArray[np.complex64] | NDArray[np.complex128], cell: NDArray[np.float64], pbc: Sequence[bool], *, eta_ha: float, path: str | None = None, path_points: Sequence[tuple[str, Sequence[float]]] | None = None, irreducible: bool = False, axis_ha: NDArray[np.float64] | None = None, points: int = 2001, krylov: int = 200) -> dict[str, Any]:
    """``bloch_spectral_function`` along a band path: one row per mesh point on the path (``kpoints`` are the path's points), plus ``kpath`` (the ``band_path`` dict) and ``audit`` (``None``, or ``representative``, ``image``, ``star_size``, ``residual``, ``symmetric`` of the irreducible reduction). ``cell`` rows are in the length unit of the returned ``kpath`` distances (inverse)."""
def band_path(context: Context, cell: NDArray[np.float64], pbc: Sequence[bool], size: Sequence[int], *, gamma: bool = False, path: str | None = None, points: Sequence[tuple[str, Sequence[float]]] | None = None) -> dict[str, Any]:
    """The mesh points of the ``size`` mesh on a band path (named labels or explicit points): ``convention``, ``kpoints`` ``(n, 3)`` fractional, ``mesh_index``, ``distances`` ``(n,)`` (inverse of the cell's unit, ``2 pi`` included), ``labels``, ``label_distances``, ``missing`` and ``complete``. Raises ``ValueError`` for a ``size`` with more than one point along an axis ``pbc`` marks not periodic."""
def irreducible_zone(context: Context, geometry: Geometry, size: Sequence[int], *, gamma: bool = False, moments: NDArray[np.float64] | None = None, moment_vectors: NDArray[np.float64] | None = None, spinor: bool = False, functional: str = "lda", hubbard_u: str | None = None, crystal: PeriodicProblem | None = None) -> dict[str, Any]:
    """The space group of the cell and the reduction of the ``size`` mesh by its rotations that preserve the mesh: ``full``, ``points``, ``weights``, ``mapping``, ``rotations`` ``(n, 3, 3)`` integers, ``space_group_operations``, ``distinct_rotations`` and ``time_reversal``, what time reversal did (added on top of the operations for no or collinear moments, carried by the anti-unitary operations of axial moments). A collinear magnet's operations that exchange the two spin channels are in the group when ``functional`` and ``hubbard_u`` (a DFT+U run if given) can average with the exchange and they list fewer points, or as the calculation's ``crystal`` says once it has one. Raises ``ValueError`` for a ``size`` with more than one point along an axis the geometry is not periodic along."""
def tetrahedron_dos(context: Context, shape: Sequence[int], cell: NDArray[np.float64], kpoints: Sequence[Sequence[float]], eigenvalues: NDArray[np.float64], axis: NDArray[np.float64] | None = None, *, npoints: int = 2001, margin_ev: float = 0.5, projections: NDArray[np.float64] | None = None, spinor: bool = False) -> dict[str, NDArray[np.float64]]:
    """Linear-tetrahedron ``{"axis", "dos", "integrated"}`` (and ``"projected"`` ``(axis, channels)``) on the full Gamma-centered mesh of ``eigenvalues`` (Hartree): ``axis`` (eV; given, or ``npoints`` over the bands widened by ``margin_ev``), the densities in states per eV; each level holds two electrons for the one channel of a scalar calculation, one otherwise (``spinor`` or several channels)."""
def read_parquet(context: Context, path: str) -> ParquetTable: ...
def read_parquet_metadata(context: Context, path: str) -> ParquetFooter: ...
def write_parquet(context: Context, path: str, columns: dict[str, NDArray[np.float64] | list[str]], metadata: dict[str, str], compression: str = "zstd") -> None: ...
class PawGenerated(TypedDict, total=False):
    """The outcome of :func:`paw_generate`: the record in the layout of a dataset file
    (``payload``, ``tables``) and what the search noted, or ``kind`` and ``refusal``."""
    payload: str
    tables: dict[str, NDArray[np.float64]]
    index: int
    label: str
    tried: list[str]
    flagged: bool
    built: int
    notes: list[str]
    missing: dict[int, float]
    kind: str
    refusal: str

class PawQuality(TypedDict):
    """The atom-free verification gates of :func:`paw_quality` (Hartree, Bohr, Angstrom)."""
    residual_kinetic: dict[int, float]
    hard: dict[int, float]
    grid_residual: dict[float, dict[int, float]]
    working_spacing: float | None
    sphere: float | None
    partition: str | None

class PawReciprocalEntry(TypedDict, total=False):
    """The hardness of one radial function of a record in reciprocal space: ``cutoffs`` (1/Bohr) and ``cutoff_energies`` (eV) hold, per tolerance, the wave vector above which less than that fraction of the norm is left (``None``: the tolerance is below the Parseval defect ``floor`` of the table). The local entries add the grid they were taken at."""
    l: int
    index: int
    support: float
    floor: float
    cutoffs: list[float | None]
    cutoff_energies: list[float | None]
    spacing: float
    sigma: float
    nyquist: float
    weight_above_nyquist: float
    amplitude_above_nyquist: float

class PawReciprocal(TypedDict):
    """The reciprocal-space hardness of a record (:func:`paw_reciprocal`): its projectors, its spin-orbit projectors and its short-range local potential at each grid spacing."""
    tolerances: list[float]
    projectors: list[PawReciprocalEntry]
    spin_orbit: list[PawReciprocalEntry]
    local: list[PawReciprocalEntry]

class PawDiagnosis(TypedDict, total=False):
    """The checks of :func:`paw_diagnose`; ``unevaluated`` replaces them all when a check cannot be evaluated."""
    ghosts: dict[int, float]
    phases: dict[int, list[float]]
    branch_phases: dict[str, list[float]]
    second_phases: dict[int, list[float]]
    high_phases: dict[int, float]
    unprojected: dict[int, float]
    s_miss: float | None
    missing: dict[int, float]
    branch_ghosts: dict[str, float]
    wrong_phases: dict[int, list[float]]
    unprojected_missing: dict[int, float]
    defects: dict[str, Any]
    levels: dict[int, list[float]]
    level_errors: dict[int, float]
    unevaluated: str

class PawGateRow(TypedDict):
    """One measurement of one per-file gate: ``value`` and ``threshold`` are ``None`` when the row has none, ``relation`` is ``"<="``, ``"<"``, ``">="`` or ``""``, ``status`` is ``"pass"``, ``"FAIL"``, ``"reported"``, ``"waived"``, ``"n/a"`` or ``"UNEVALUATED"``."""
    gate: str
    check: str
    value: float | None
    threshold: float | None
    relation: str
    status: str
    detail: str
    finding: bool

class PawGateSummary(TypedDict):
    """The worst status of one gate and its name."""
    name: str
    status: str

class PawGateReport(TypedDict):
    """Every per-file gate (G1-G11, G13 and G14) of one dataset, from ``paw::validate``; ``passed`` is false while any row is ``"FAIL"`` or ``"UNEVALUATED"``."""
    symbol: str
    xc: str
    relativity: str
    passed: bool
    rows: list[PawGateRow]
    gates: dict[str, PawGateSummary]

def paw_validate(context: Context, payload: str, tables: dict[str, NDArray[np.float64]], *, twin: tuple[str, dict[str, NDArray[np.float64]]] | None = None, bond: float | None = None) -> PawGateReport:
    """Every per-file gate (G1-G11, G13 and G14, ``paw::validate``) of a record against the all-electron atom solved again from it; ``twin`` is the same element's other set (the partition gate), ``bond`` (Bohr) replaces the element's own hydride, homonuclear and oxide bonds in the sphere gate, which reports a finding (never a refusal) for a file whose widest sphere reaches one. G1 is ``"n/a"`` for a record read alone."""
def paw_validate_file(context: Context, path: str, *, twin: str | None = None, bond: float | None = None) -> PawGateReport:
    """:func:`paw_validate` on the dataset file at ``path`` (and the twin file): the tables never cross into Python. The library is validated with ``twin`` the same element and functional at the other relativity (``lda-sr`` with ``lda-fr``, ``pbe-sr`` with ``pbe-fr``): the partition gate G8."""
def paw_build(context: Context, symbol: str, options: dict, path: str, *, format: str = "parquet", stride: int | None = 1, check: bool = False) -> dict:
    """Generate, write to ``path`` (at ``stride``, or with ``stride=None`` at the coarsest library stride, 4, 2 then 1, whose file reads back: ``build_at_library_stride``, the answer's ``"stride"``), read back, refuse a file whose levels moved, check and move into place (``paw::generate::build``; the record never leaves Rust). ``{"payload", "tables"`` (the file read back), ``"path"``, the search's ``"index", "label", "tried", "flagged", "built", "notes", "missing"``, ``"channels"`` (``l, r_cut, reference_energy, lowest, ghost, phase``) ``"unprojected_ghosts"`` ``{l: depth}``, ``"diagnosis"`` (every check of the file read back, a :class:`PawDiagnosis` plus ``"unprojected_missing"``, on the reference atom the search used) and ``"gates"`` (a :class:`PawGateReport`: every per-file gate of the file read back, none refusing it)}``; or ``{"kind": "refused" | "exhausted" | "reload" | "gate", "refusal": text}``, a gate refusal also carrying its report under ``"gates"`` (nothing is written)."""
class PawGeometryReference(TypedDict):
    """The all-electron length of one G15 system: ``kind`` is ``"molecule"`` or ``"crystal"``, ``structure`` the crystal's builder name (empty for a molecule), ``length`` and ``tolerance`` in Angstrom, ``source`` where the number comes from, ``mesh`` and ``smearing`` (eV) the crystal's k mesh and Fermi-Dirac width (0 for a molecule)."""
    system: str
    kind: str
    structure: str
    length: float
    source: str
    mesh: int
    smearing: float
    tolerance: float

class PawGeometryPlan(TypedDict):
    """The scan of the G15 gate: ``scales`` on the reference length (largest cell first), ``pin_ev`` the basis filter pinned for a crystal's whole scan (``None`` for a molecule), ``basis`` the basis the target is held at."""
    scales: list[float]
    pin_ev: float | None
    basis: str

def paw_geometry_reference(system: str) -> PawGeometryReference:
    """The reference of ``system`` (``paw::validate::geometry``); an unknown system raises."""
def paw_geometry_systems() -> list[str]:
    """Every system of the G15 reference table."""
def paw_geometry_plan(system: str, spacing: float) -> PawGeometryPlan:
    """The scan of ``system`` on a grid of ``spacing`` Angstrom."""
def paw_geometry_row(system: str, basis: str, points: list[tuple[float, float]]) -> PawGateRow:
    """The G15 row of ``system`` at ``basis`` from the ``(scale, energy)`` points of its scan: a finding (``status`` ``"reported"``, ``finding`` true) when the fitted length misses its target, a measurement with no threshold at a basis other than the gate's, and never a refusal."""
def paw_confined_atom_limits() -> dict[str, float | str]:
    """The largest basis (``basis``, ``energy_shift`` in eV) and the fine grid (``spacing`` in Angstrom) the G16 reference atoms are computed with."""
def paw_confined_atom_rows(context: Context, path: str, basis: str, spacing: float, atom_ev: float, large_ev: float, fine_ev: float) -> list[PawGateRow]:
    """The three G16 rows of the dataset file at ``path``: the isolated atom's energy ``atom_ev`` (eV) in ``basis`` on a grid of ``spacing`` Angstrom against the record's reference valence (a measurement), the basis part against ``large_ev`` (the largest basis, same grid) and the grid part ``large_ev`` against ``fine_ev`` (the largest basis, fine grid); findings above the reporting levels, never a refusal."""
def paw_record_read(context: Context, path: str) -> tuple[str, dict[str, NDArray[np.float64]]]: ...
def paw_content_sha256(context: Context, path: str) -> str:
    """SHA-256 (lowercase hex) of the dataset's physics content (`PawDataset::content_sha256`): its payload and tables without the format version and the core states."""
def paw_record_write(context: Context, path: str, payload: str, tables: dict[str, NDArray[np.float64]], *, stride: int = 1, format: str = "parquet", codec: str = "zstd") -> None: ...
def paw_local_value(context: Context, r: NDArray[np.float64], v_local: NDArray[np.float64], charge: float, radius: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def paw_generate(context: Context, symbol: str, options: dict[str, Any]) -> PawGenerated: ...
DEFAULT_SPLIT_NORM: float
"""The split norm of ``zeta_split="last_zeta"`` (``paw::basis_recipe::DEFAULT_SPLIT_NORM``)."""
DEFAULT_TAIL_NORMS: tuple[float, float, float]
"""The tail norms of ``zeta_split="first_zeta"`` (``paw::basis_recipe::DEFAULT_TAIL_NORMS``)."""
def paw_basis(context: Context, payload: str, tables: dict[str, NDArray], recipe_json: str, precision: str = "float64") -> dict[str, Any]: ...
def paw_diffuse_box(integrals: MolecularIntegrals, cuts: Sequence[Sequence[float]]) -> dict[str, Any] | None: ...
def paw_basis_states(context: Context, payload: str, tables: dict[str, NDArray], precision: str = "float64") -> list[tuple[int, int, int, bool, bool, float | None]]: ...
def isosurface_triangles(shape: tuple[int, int, int], values: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64], level: float) -> NDArray[np.float64]: ...
def enclosing_level(weights: NDArray[np.float64], fraction: float) -> float: ...
def weighted_cloud(weights: NDArray[np.float64], nodes: NDArray[np.float64], step: NDArray[np.float64], count: int, seed: int) -> tuple[NDArray[np.uint64], NDArray[np.float64]]: ...
def field_weights(values: NDArray[np.float64], power: int) -> NDArray[np.float64]:
    """``|f| ** power`` of a flat field, ``power`` 1 or 2 (``viewer::weights``)."""
def field_isovalue(values: NDArray[np.float64], power: int, fraction: float) -> float:
    """The isovalue enclosing ``fraction`` of the field's weight, ``level ** (1 / power)`` (``viewer::isovalue``)."""
def signed_isosurface(shape: tuple[int, int, int], values: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64], level: float, signed: bool) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """``(triangles (n, 3, 3), signs (n,))`` of the lobes ``f = level`` and, when ``signed``, ``-f = level`` (``viewer::signed_surface``)."""
def cloud_shading(values: NDArray[np.float64], power: int) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """``(brightness, non-negative)`` of a cloud's field values (``viewer::cloud_shading``)."""
def surface_normals(triangles: NDArray[np.float64]) -> NDArray[np.float64]:
    """The ``(n, 3)`` unit normal of every ``(n, 3, 3)`` triangle (``viewer::surface_normals``)."""
def surface_colors(signs: NDArray[np.int64], positive: Sequence[float], negative: Sequence[float]) -> NDArray[np.float64]:
    """The ``(n, 3)`` flat color of every triangle by the sign of its lobe (``viewer::surface_colors``)."""
def surface_rgba(normals: NDArray[np.float64], base: NDArray[np.float64], elevation: float, azimuth: float, alpha: float) -> NDArray[np.float64]:
    """The ``(n, 4)`` face colors of a surface lit by a headlight (``viewer::surface_rgba``)."""
def bonded_pairs(nuclei: NDArray[np.float64], radii: NDArray[np.float64]) -> list[tuple[int, int]]:
    """The nuclei pairs closer than ``1.2 (r_a + r_b)`` (``viewer::bonded_pairs``)."""
def marker_sizes(radii: NDArray[np.float64]) -> NDArray[np.float64]:
    """``60 (r / max r)^2 + 20`` (``viewer::marker_sizes``)."""
def mean_point(points: NDArray[np.float64]) -> list[float]:
    """``points.mean(axis=0)`` of ``(n, 3)`` points (``viewer::mean_point``)."""
def view_extent(nuclei: NDArray[np.float64], center: Sequence[float], shown: NDArray[np.float64], percentile: float) -> float:
    """The half-width of the view at zoom one (``viewer::view_extent``)."""
def view_limits(center: Sequence[float], extent: float, zoom: float) -> list[list[float]]:
    """The ``[[lo, hi]] * 3`` axis limits ``center -+ extent / zoom`` (``viewer::view_limits``)."""
def frame_duration(fps: float) -> int:
    """The delay of one animation frame in milliseconds, ``max(round(1000 / fps), 20)`` with ties to even (``viewer::frame_duration``)."""
def camera_path(poses: NDArray[np.float64], frames: int, zoom: NDArray[np.float64] | None = None, rotate: str | None = None, turns: float = 1.0) -> NDArray[np.float64]:
    """``(frames, 6)`` rows ``(elevation, azimuth, zoom, fx, fy, fz)`` from ``(k, 6)`` keyframes; ``rotate`` is ``"azimuth"``, ``"elevation"`` or ``None`` (``viewer::camera_path``)."""
    """The PAW-LCAO basis of one element (``paw::basis_recipe``, the crystal setup's own recipe): ``shells`` as ``(n, l, zeta, polarization, diffuse, r, values)`` (a diffuse shell on its own, longer grid), ``confined`` (each confined state's ``r_c``, ``energy``, ``free_energy``), ``polarization`` (the Gaussian shell, or ``None``) and ``diffuse`` (every diffuse shell built, accepted or not)."""
def paw_diagnose(context: Context, payload: str, tables: dict[str, NDArray[np.float64]], *, levels: bool = False) -> PawDiagnosis: ...
def paw_reciprocal(context: Context, payload: str, tables: dict[str, NDArray[np.float64]], spacings: Sequence[float], *, raw: bool = True, tolerances: Sequence[float] | None = None, top: float | None = None) -> PawReciprocal:
    """How hard a record is for a plane-wave basis: per projector and per grid spacing (Bohr), the wave vector and kinetic energy above which less than each tolerance of the norm is left."""
def plane_wave_ground_state(context: Context, request_json: str, dataset_paths: Sequence[str], cutoff_hartree: float, *, bands: int | None = None, fit_grid: bool = False, max_iterations: int = 60, tolerance: float = 1e-7, density_tolerance: float = 1e-5, smearing: str = "fermi-dirac", width_ha: float = 0.003674932217565499, mixing: float = 0.25, history: int = 7, algorithm: str = "diis", spin_mixing: float | None = None, switch_tolerance: float = 1e-2, forces: bool = False, stress: bool = False, eigensolver: str = "davidson", path_kpoints: Sequence[Sequence[float]] | None = None, density: bool = False, orbital: tuple[int, int, int] | None = None, save_state: str | None = None, load_state: str | None = None, isolated: bool = False, exxdiv_treatment: str = "none", atomic_units: bool = True) -> dict[str, Any]:
    """The plane-wave PAW ground state of the crystal of a setup request (the request ``Context.periodic_problem_from_request`` takes, whole mesh without symmetry), up to the kinetic energy ``cutoff_hartree``: ``energy_hartree``, ``free_energy_hartree``, ``extrapolated_energy_hartree``, ``fermi_hartree``, ``converged``, ``iterations``, ``magnetic_moment`` (electrons; zero without ``spin``), ``spins``, ``plane_waves`` (per k-point), ``eigenvalues_hartree`` and ``occupations`` (spins x k-points x bands, spin-major, as the orbital crystal's; the occupations hold the level degeneracy, two for a filled level of a run without spin), ``levels`` (a :class:`PlaneWaveLevels`: the same arrays in the readouts of the ASE getters), ``terms_hartree`` (one-body, electrostatic, exchange-correlation, constant), ``hubbard_energy_hartree`` (the DFT+U energy, already in ``energy_hartree``; zero without ``hubbard_u``), ``sphere_linearization`` (``None`` when the PAW spheres' one-center Hartree and exchange-correlation are exact, else the reason one stays at the datasets' linearization: a meta-GGA, a hybrid, nonlocal correlation, or a spinor run), ``history`` (energy and density residual of every iteration), ``worst_residual``, ``weights`` and ``kpoints_fractional``, and with ``forces=True`` ``forces_hartree_bohr`` (atoms x 3, the Hellmann-Feynman force on every atom at the converged state) and with ``stress=True`` ``stress_hartree_bohr3`` (3 x 3, ``sigma = (g + g^T) / (2 Omega)`` with ``g = dF / d eps`` of the free energy at the fixed set of plane waves; the slope of the energy at a fixed cutoff differs from it by the basis-change stress) with ``stress_cutoff_ev``, the cutoff from which that difference is below 0.1 GPa for silicon, and ``stress_below_cutoff`` (the request's cutoff is lower). ``fit_grid`` replaces the request's grid by the smallest that holds the products of the waves of the cutoff. The solve runs at the request's precision; ``spinor`` (whether the levels are spinors), ``grid_step_bohr`` (3 x 3, one step vector per row), ``electrons`` (the valence electrons of the cell) and with ``density=True`` ``density`` (the smooth density of the occupied states summed over the spin channels, flat in grid order with ``x`` slowest, electrons per Bohr^3), ``density_integral``, ``density_norm`` and ``augmentation_charge`` (the electrons the PAW spheres hold: the valence electrons less the integral), with ``orbital=(spin, k-point, band)`` the density of that one state, normalized in the overlap metric, as ``orbital_density`` (a spinor state's is the sum of its two components), ``orbital_integral``, ``orbital_norm`` and ``orbital_augmentation``, with ``save_state`` (a path) the converged state written to it (a spinor's included) and with ``isolated=True`` the cell holds one cluster (a molecule) alone: the Coulomb kernel of the Hartree potential, the Gaussian ions, the compensation terms and the forces is truncated at half the shortest lattice translation (a Gamma-only mesh, no stress, no path; the charge must lie within a quarter of the shortest translation of the cell centre), and with ``load_state`` the self-consistency started from the state in that file (a file of another crystal, cutoff, precision, dataset or option set raises), and with ``path_kpoints`` (fractional points) ``bands_hartree`` (rows spin-major per path point: the non-self-consistent levels of the converged Hamiltonian there, a spinor's from its two-component operator and a meta-GGA's with the kinetic-energy density of the solve), ``band_shells`` (the ``(atom, l)`` channels) and ``band_weights`` (rows x bands x channels: the charge of each state, in electrons, inside the augmentation sphere of each channel: ``sum <psi|p_i> <phi_i|phi_j>_sphere <p_j|psi>`` with the all-electron partial waves; non-negative, and the channels of an atom sum to at most one); ``eigensolver`` is ``"davidson"``, ``"rmm-diis"`` or ``"mixed"`` (the dense ``"direct"`` raises); what is not built raises by name; ``exxdiv_treatment`` (``"none"`` or ``"gygi-baldereschi"``) treats the ``Q = 0`` term of the exchange kernel of a screened hybrid (``hse06``: energies, forces, stress and band path from the whole k mesh, a spinor's included) and is ignored by every other functional."""
def nao_crystal(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, functional: str = "lda", mesh: Sequence[int] = (1, 1, 1), smearing_ha: float = 0.0, tolerance: float = 1e-8, max_iterations: int = 60, charge: float = 0.0, moments: Sequence[float] | None = None, ghosts: Sequence[int] = (), forces: bool = False, stress: bool = False, prepare_derivatives: bool = False, precision: str = "float64", unrestricted: bool = False, gamma: bool = True, project_translation: bool = False, symmetry: bool = False, free_moment: bool = False, path_kpoints: Sequence[Sequence[float]] | None = None, field_shape: Sequence[int] | None = None, spin_orbit: bool = False, moment_vectors: Sequence[Sequence[float]] | None = None, hubbard_u: str | None = None, ghf: bool = False, save_state: str | os.PathLike[str] | None = None, load_state: str | os.PathLike[str] | None = None, guess_state: CrystalState | None = None, solvent_json: str | None = None, multigrid_scf: str = "auto", atomic_units: bool = True, pbc: Sequence[bool] = (True, True, True), excited_state: ExcitedStateTarget | None = None, mixing: float | None = None, spin_mixing: float | None = None, history: int | None = None, algorithm: str | None = None, kerker_q0: float | None = None, eigensolver: str | None = None, level_shift: float | None = None, initial_guess: str | None = None, preconditioner: str | None = None, resta_eps0: float | None = None) -> dict[str, Any]:
    """The all-electron ``NAO`` ground state of a crystal on the atom-centered grid (positions and cell, one lattice vector per row, in Bohr; ``spec_json`` the basis recipe; ``hubbard_u`` the JSON text of the validated ``hubbard_u`` mapping: the Loewdin-orthonormalized first radial function of each named channel is the correlated shell, with ``hubbard_energy_hartree`` (already in ``energy_hartree``) and ``hubbard`` (per shell: ``atom``, ``symbol``, ``l``, ``u_hartree``, ``j_hartree`` and ``occupations``, one row-major real-harmonic matrix per spin channel) in the result):``energy_hartree`` (the free energy when ``smearing_ha`` > 0), its terms, ``converged``, ``n_iterations``, ``grid_electrons``, ``fermi_hartree``, ``eigenvalues_hartree`` (k-points x bands), ``kpoints_fractional`` and ``weights``, and with ``forces=True`` ``forces_hartree_bohr`` (atoms x 3) and with ``stress=True`` ``stress_hartree_bohr3`` (3 x 3, tensile positive); semilocal functionals only; ``moments`` (the initial magnetic moment of every atom) asks, when any is nonzero, for the collinear spin-polarized solution with their total fixed as ``N_up - N_down``; ``None`` or all zero is the restricted one (``unrestricted=True`` asks for the spin-polarized one at zero moment); unequal starts bias the first iterations toward each atom's own spin (an antiferromagnetic start); ``gamma=False`` shifts the axes of an even mesh by half a spacing (Monkhorst-Pack); ``project_translation=True`` removes the mean force; ``symmetry=True`` solves the irreducible k-points of the crystal's space group on a grid invariant under it (the levels are those of the whole list; ``ibz_kpoints_fractional`` and ``ibz_weights`` hold the irreducible points and the weights of their stars); ``free_moment=True`` runs the collinear spin-polarized solution with free spin populations (one Fermi level for both channels, needs ``smearing_ha`` > 0; the nonzero ``moments`` only start it) and ``magnetic_moment`` then holds the self-consistent total; ``mulliken_charges``, ``mulliken_spin`` (per-atom up minus down gross populations; empty without two spin channels) and ``atomic_charges`` (Becke cell partition with the atomic-size adjustment) hold the per-atom charges; ``path_kpoints`` (fractional points, no derivatives) adds ``bands_hartree`` (spins x path points x bands): the non-self-consistent levels of the converged Hamiltonian there (a hybrid functional raises); ``field_shape`` (three grid counts along the cell vectors, no derivatives or path) adds ``field_density`` (the density of the converged state, electrons per Bohr^3, C order over the fractional grid i/n of the cell, spin-summed) and, for a spin-polarized crystal, ``field_spin_density`` (up minus down); ``spin_orbit=True`` (the ZORA spin-orbit term of a ``relativity="scalar"`` basis) or ``moment_vectors`` (one start moment 3-vector per atom) solve the spinor (noncollinear) crystal, semilocal functionals only: the double group of the space group reduces a non-magnetic state to the irreducible k-points, the magnetic space group of the moment vectors a magnetic one (``symmetry=True``), with forces and stress. A converged run without a path or field also returns ``crystal_state`` (a :class:`CrystalState`: the derivatives, volumetric fields and analyses of that state without another SCF), and ``guess_state`` starts the SCF from the Fock matrices of an earlier one (a state of another size starts cold)."""
def nao_crystal_hubbard_response(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, hubbard_u: str, alpha_hartree: float, *, functional: str = "lda", mesh: Sequence[int] = (1, 1, 1), smearing_ha: float | None = None, tolerance: float = 1e-8, max_iterations: int = 60, charge: float = 0.0, moments: Sequence[float] | None = None, unrestricted: bool = False, free_moment: bool = False, spin_orbit: bool = False, moment_vectors: Sequence[Sequence[float]] | None = None, precision: str = "float64", gamma: bool = True, symmetry: bool = False, energy_scale: float = 1.0, unit: str = "Ha", self_consistent: bool = False, pbc: Sequence[bool] = (True, True, True)) -> list[dict[str, Any]]:
    """The linear-response U of the shells of a NAO crystal in the state ``nao_crystal`` solves with the same options: per element symbol, l, shells, chi0, chi (1/Hartree per shell), u_hartree and analytic (chi is the coupled-perturbed response where it covers the state, else the central difference of two runs shifted by ``alpha_hartree``); a smeared state carries the Fermi-surface term of a metal."""

def nao_reference_functional(spec_json: str, xc: str) -> str:
    """The ``NAO`` recipe (JSON text) with ``reference_functional`` filled in from the functional ``xc`` of the calculation wherever it is unset: the gradient-corrected atom for a gradient, meta or hybrid functional without relativity, the local-density one otherwise (a per-element recipe element by element; another basis is returned as is)."""

def nao_crystal_excitations(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, functional: str = "lda", mesh: Sequence[int] = (1, 1, 1), smearing_ha: float | None = None, smearing: str = "fermi-dirac", exxdiv_treatment: str = "none", tolerance: float = 1e-8, max_iterations: int = 60, charge: float = 0.0, moments: Sequence[float] | None = None, ghosts: Sequence[int] = (), precision: str = "float64", unrestricted: bool = False, gamma: bool = True, project_translation: bool = False, symmetry: bool = False, free_moment: bool = False, spin_orbit: bool = False, moment_vectors: Sequence[Sequence[float]] | None = None, hubbard_u: str | None = None, ghf: bool = False, num_states: int = 5, approximation: str = "tda", spin: str | None = None, kernel: str = "adiabatic", bands: int = 0, dielectric: bool = False, energies: Sequence[float] | None = None, damping: float = 0.1, direction: Sequence[float] | None = None, energy_scale: float = 1.0, unit: str = "Ha", pbc: Sequence[bool] = (True, True, True)) -> dict[str, Any]:
    """The q = 0 excitations (and, with ``dielectric``, the dielectric function) of the NAO crystal ``nao_crystal`` solves with the same options: ``{"excitations": ..., "dielectric": ...}``."""
def nao_crystal_real_time(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, direction: str | Sequence[float] | None = None, strength: float = 0.002, time_step: float = 0.005, duration: float = 40.0, atomic_units: bool = False, kernel: str = "adiabatic", functional: str = "lda", mesh: Sequence[int] = (1, 1, 1), smearing_ha: float | None = None, smearing: str = "fermi-dirac", exxdiv_treatment: str = "none", tolerance: float = 1e-8, max_iterations: int = 60, charge: float = 0.0, moments: Sequence[float] | None = None, ghosts: Sequence[int] = (), precision: str = "float64", unrestricted: bool = False, gamma: bool = True, project_translation: bool = False, symmetry: bool = False, free_moment: bool = False, spin_orbit: bool = False, moment_vectors: Sequence[Sequence[float]] | None = None, hubbard_u: str | None = None, ghf: bool = False, kick: str = "density", gauge: str | None = None, propagator: str = "etrs", corrector_tolerance: float = 1e-6, max_energy_drift: float | None = 0.05, kpts: Sequence[int] | None = None, pbc: Sequence[bool] = (True, True, True)) -> dict[str, Any]:
    """The velocity-gauge real-time propagation of a NAO crystal after a vector-potential kick on its whole k mesh (the dictionary of ``RealTime``)."""
def nao_crystal_refusals(options: dict[str, Any], method: str, smearing: str, pbc: Sequence[bool], moments: Sequence[float], noncollinear: bool) -> None:
    """Raise ``NotImplementedError`` naming every option of the constructor (``options``) that a ``NAO`` crystal does not build and that is not at its default."""
def nao_crystal_model(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, mesh: Sequence[int] = (1, 1, 1), tolerance: float = 1e-8, max_iterations: int = 60, charge: float = 0.0, ghosts: Sequence[int] = (), precision: str = "float64", gamma: bool = True, pbc: Sequence[bool] = (True, True, True), spin_orbit: bool = False, factorization: tuple[str | None, float] | None = None, solvent_json: str | None = None) -> tuple[MolecularModel, float, int, BlochReference | None, FiniteSizeData | None]:
    """The second-quantized model of every orbital of the Hartree-Fock solution of a ``NAO`` crystal at Gamma (a k mesh is folded into its supercell; positions and cell in Bohr), for ``native_model=`` of a quantum method, the Hartree-Fock energy of that supercell (Hartree) and the number of primitive cells it holds. The one-body part is the kinetic energy plus the periodic nuclear attraction, the two-body part the periodic Coulomb integrals of the orbital pairs (the zero-average lattice map), the constant the Ewald ion-ion energy plus the isolated-hole term ``v_M N / 2``."""
def nao_crystal_embedded_model(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, embedding: dict[str, Any], *, mesh: Sequence[int] = (1, 1, 1), tolerance: float = 1e-8, max_iterations: int = 60, charge: float = 0.0, ghosts: Sequence[int] = (), precision: str = "float64", gamma: bool = True, pbc: Sequence[bool] = (True, True, True), spin_orbit: bool = False, hubbard_u: str | None = None, solvent_json: str | None = None, factorization: tuple[str | None, float] | None = None) -> tuple[MolecularModel, float, int, dict[str, Any]]:
    """The active subsystem of a projection-based embedding in the Kohn-Sham solution of a ``NAO`` crystal at Gamma (a k mesh is folded into its supercell; positions and cell in Bohr): the model of the ``embedding`` option's ``active_atoms`` of the cell (every copy of them; the environment is Kohn-Sham with its ``xc``; options the route does not build raise ``NotImplementedError`` naming them), the Kohn-Sham energy of that supercell (Hartree), the number of primitive cells and the report of the partition (``active_orbitals``, ``environment_orbitals``, ``energy_total_hartree``, ``energy_active_hartree``, ``constant_hartree``, ``weights``). With ``spin_orbit`` the model is over spinors, the partition over Kramers pairs, and ``factorization`` ``(active_space, truncation)`` double-factorizes it."""
def nao_crystal_quantum_gradient(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, model: MolecularModel, problem: QuantumProblem, state: NDArray[Any], *, mesh: Sequence[int] = (1, 1, 1), tolerance: float = 1e-8, max_iterations: int = 60, charge: float = 0.0, ghosts: Sequence[int] = (), gamma: bool = True, indices: Sequence[int] | None = None, parameters: NDArray[np.float64] | None = None, product_form: bool = False, gradient_floor: float | None = None, stress: bool = False, pbc: Sequence[bool] = (True, True, True), embedding: Mapping[str, Any] | None = None, spin_orbit: bool = False, hubbard_u: str | None = None, solvent_json: str | None = None) -> dict[str, Any]:
    """With ``embedding``, the force of the embedded model of the crystal (its Kohn-Sham environment, localization and canonical orbitals are differentiated too). The analytic force of a variational ``state`` of the Hartree-Fock model of a ``NAO`` crystal at Gamma (positions and cell in Bohr): ``forces_hartree_bohr`` per atom of the cell (the mean over the copies of the folded supercell), ``energy_ha``, ``reference_stationarity``, ``scheme`` and the stationarity keys of the molecular ``quantum_gradient``. The densities of the state are relaxed for the response of the Hartree-Fock orbitals (one coupled-perturbed solve) and differentiated on the atom-centered grid; a model that mixes exactly degenerate orbitals or carries a rotation, a factorization or Bloch orbitals raises."""
def plane_wave_cutoff(cutoff_energy: float) -> float:
    """The cutoff ``cutoff_energy`` (eV) of a plane-wave basis in Hartree; a value that is not a positive finite number of eV (a bool, a string, zero, NaN) raises ``ValueError`` naming ``cutoff_energy``."""
def plane_wave_basis(basis: object, grid_given: bool) -> dict[str, Any] | None:
    """The plane-wave specification (``cutoff_energy``, ``grid_given``, ``family`` as given, ``"PAW-LCAO"`` by default) of a ``basis`` option, ``None`` when it is another basis; a bare name or a basis without ``cutoff_energy`` raises ``ValueError``, a key besides ``cutoff_energy``, ``paw_dataset`` and ``family`` ``TypeError``, an invalid cutoff ``ValueError`` (:func:`plane_wave_cutoff`)."""
def plane_wave_family(canonical: str | None, given: str) -> str:
    """The canonical family name when the plane-wave basis reads its datasets (``paw-lcao``; ``canonical`` is what the family registry resolved the value to, ``None`` for none, ``given`` its repr), else ``ValueError``."""
def plane_wave_refusals(options: dict[str, Any], method: str, xc: str, vdw: str | None, solvent: object, electric_field: object, n_electrons: object, charge: object) -> None:
    """Raise ``NotImplementedError`` naming every option of a plane-wave calculation the route does not build: ``options`` is the constructor's whole option dict, the rest what the calculator resolved from it."""
def plane_wave_cluster(cell: tuple[Sequence[bool], bool] | None) -> bool:
    """Whether a structure is solved as one cluster in its box (``True``) or as a crystal (``False``); ``cell`` is ``None`` without a structure, else ``(pbc, has_extent)``. Any other boundary raises ``NotImplementedError``."""
def paw_sp_roots(context: Context, payload: str, tables: dict[str, NDArray[np.float64]]) -> dict[int, dict[str, Any]]:
    """The node diagnosis of the primary root of every ``s`` and ``p`` channel of a record (``diagnose::sp_roots``), from its smooth waves alone: ``kind`` (``nodeless``, ``nodal``, ``spurious_node``), the node counts, ``inner_peak_ratio``, the tail slope and its mismatch, and ``stable``."""
def paw_quality(context: Context, payload: str, tables: dict[str, NDArray[np.float64]], *, bond: float | None = None, twin: tuple[str, dict[str, NDArray[np.float64]]] | None = None) -> PawQuality: ...
def paw_levels(context: Context, payload: str, tables: dict[str, NDArray[np.float64]], l: int, states: int, *, r_max: float | None = None) -> list[float]: ...
def paw_ghost_levels(context: Context, payload: str, tables: dict[str, NDArray[np.float64]]) -> dict[int, list[float]]: ...
def paw_projector_radii(context: Context, payload: str, tables: dict[str, NDArray[np.float64]]) -> dict[int, float]:
    """The radius beyond which each channel's projectors vanish: its own cutoff or the local potential's, the larger (``diagnose::view::Channel::projector_radius``)."""
def paw_intruding_s_miss(context: Context, payload: str, tables: dict[str, NDArray[np.float64]]) -> float | None: ...
def paw_log_derivatives(context: Context, payload: str, tables: dict[str, NDArray[np.float64]], l: int, energies: Sequence[float], *, r_cut: float | None = None) -> NDArray[np.float64]: ...
def paw_reconstruct(context: Context, payload: str, tables: dict[str, NDArray[np.float64]], l: int, r: NDArray[np.float64], u: NDArray[np.float64]) -> NDArray[np.float64]: ...
def paw_smooth_waves(context: Context, l: int, r: NDArray[np.float64], r_cut: float, ae: NDArray[np.float64], coefficients: NDArray[np.float64], wavevectors: NDArray[np.float64]) -> NDArray[np.float64]: ...
def paw_radial_moments(context: Context, l: int, r: NDArray[np.float64], r_cut1: float, r_cut2: float, ae1: NDArray[np.float64], smooth1: NDArray[np.float64], ae2: NDArray[np.float64], smooth2: NDArray[np.float64]) -> NDArray[np.float64]: ...
def paw_projector_basis_transform(context: Context, vanderbilt: NDArray[np.float64], coupling: NDArray[np.float64], overlap: NDArray[np.float64], basis: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def paw_log_derivatives_ae(context: Context, r: NDArray[np.float64], v: NDArray[np.float64], l: int, energies: Sequence[float], r_cut: float, z_eff: float, treatment: str = "none", kappa: int | None = None) -> NDArray[np.float64]: ...
def radial_table_evaluate(context: Context, r: NDArray[np.float64], values: NDArray[np.float64], l: int, nodes: NDArray[np.float64], slope: bool) -> NDArray[np.float64]: ...
def radial_table_coefficients(context: Context, r: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]: ...
def radial_orbital_sample(context: Context, r: NDArray[np.float64], values: NDArray[np.float64], l: int, m: int, x: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64], center: Sequence[float], real: bool, gradient: bool) -> NDArray[Any]: ...
def radial_zetas(context: Context, r: NDArray[np.float64], values: NDArray[np.float64], l: int, count: int, split_norm: float, tail_norms: NDArray[np.float64] | None = None, fractions: bool = False) -> list[NDArray[np.float64]]: ...
class IntegralsReport(TypedDict):
    representation: str | None
    augmentation_rank: int | None
    cholesky_rank: int | None
    cholesky_residual: float | None
    n_orbitals: int
    overlap_min: float
    atom_of_orbital: list[int]

class SnapshotLineage(TypedDict):
    method: str | None
    energy_ha: float | None
    num_operators: int
    num_parameters: int
    status: str | None

class ScfRow(TypedDict, total=False):
    iter: int
    energy: float
    dE: float | None
    residual: float
    moment: float

# The run log's blocks (``mandacaru_engine::run_log``): each returns the block's keyed lines in
# the order the log writes them, read from the native objects given and the validated options.
def run_log_electrons(
    problem: QuantumProblem | None,
    raw: dict[str, Any],
    periodic: PeriodicResult | DistributedResult | None,
    integrals: MolecularIntegrals | None,
    *,
    model: MolecularModel | None = None,
    unit: str,
    grid_spacing: float | None = None,
    kinetic: str | None = None,
    two_body: tuple[str, float | None] | None = None,
    loaded_two_body: dict[str, Any] | None = None,
    kpts: Sequence[int],
    charge: int | None = None,
    taper: bool,
    mapping: str,
) -> dict[str, str]:
    """The ``[ELECTRONS]`` block: a crystal's (``periodic``, its result) grid, k mesh and electrons
    per cell; otherwise the discretization (``integrals``, ``None`` without a geometry), the spin
    state, the register of a quantum ``problem`` and the orbitals and electrons (``raw`` for a
    classical run). ``two_body`` is the requested ``(representation, truncation_ev)`` of a run that
    asked for ``two_body=``; ``loaded_two_body`` the record of a loaded Hamiltonian file."""
def run_log_scf_setup(snapshot: dict[str, Any], options: dict[str, Any], default_initial_guess: str = "hcore") -> dict[str, str]:
    """``[SCF SETUP]`` of a molecule: the SCF of ``snapshot`` (``functional``, ``method``, and
    ``projection_group``, the point group the density was projected onto or ``None``) and what it
    stops on, from the ``scf_options`` the user set over the engine's defaults."""
def run_log_scf_rows(snapshot: dict[str, Any], unit: str) -> list[ScfRow]:
    """The ``[SCF ITERATIONS]`` rows of ``snapshot["history"]`` in ``unit``."""
def run_log_crystal_scf_setup(periodic: PeriodicResult | DistributedResult) -> dict[str, str]:
    """``[SCF SETUP]`` of a crystal: the options its SCF ran with, read from its result."""
def run_log_crystal_scf_rows(periodic: PeriodicResult | DistributedResult, unit: str) -> list[ScfRow]:
    """A crystal's free-energy history in ``unit``, with the magnetization when spin-polarized."""
def run_log_exact_exchange(reference: object, unit: str) -> dict[str, str]:
    """The exact-exchange energy line of ``[SCF SUMMARY]`` in ``unit``: the energy of the molecular mean-field ``reference`` when it has one; empty for a reference without exact exchange."""
def run_log_hubbard(raw: dict[str, Any], unit: str) -> dict[str, str]:
    """The DFT+U lines of ``[SCF SUMMARY]`` (energy, and ``U``/``J``/``U_eff`` per element and
    shell) from a result's record; empty without the correction."""
def run_log_sic(reference: object, unit: str) -> dict[str, str]:
    """The Self-Interaction Correction lines of ``[SCF SUMMARY]`` in ``unit``; empty without SIC."""
def run_log_dispersion(dispersion: dict[str, Any] | None, unit: str) -> dict[str, str]:
    """The dispersion correction lines of ``[SCF SUMMARY]`` (``vdw``, ``mbd_beta``, energy, and body expansion) in ``unit``."""
def run_log_hubbard_response(resp: HubbardResponse) -> dict[str, str]:
    """The ``[HUBBARD RESPONSE]`` block's keyed lines from a native ``HubbardResponse``."""
def run_log_parse(path: str) -> dict[str, Any]:
    """Parse an ``output.txt`` run log file into the structured dict returned by ``parse_output``."""
class RunLogRenderer:
    """Stateless native renderer for every block and table of Mandacaru's ``output.txt`` protocol."""
    @staticmethod
    def pbc_text(pbc: Any = None) -> str: ...
    @staticmethod
    def magmom_text(magmoms: Any = None) -> str: ...
    @staticmethod
    def system(
        step: int,
        title: str,
        units: str,
        symbols: Sequence[str] | None = None,
        positions: Any = None,
        cell: Any = None,
        pbc: Any = None,
        magmoms: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> list[str]: ...
    @staticmethod
    def fields_and_tables(
        section: str,
        fields: dict[str, Any],
        tables: dict[str, Any] | None = None,
    ) -> list[str]: ...
    @staticmethod
    def electrons(fields: dict[str, Any], n_qubits: int | None, detailed: bool) -> list[str]: ...
    @staticmethod
    def block(section: str, fields: dict[str, Any], framed: bool = False) -> list[str]: ...
    @staticmethod
    def append_block(title: str, fields: dict[str, Any]) -> list[str]: ...
    @staticmethod
    def optimizer_setup(
        optimizer_method: str,
        reference_energy: float,
        energy_unit: str,
        convergence: dict[str, Any] | None = None,
        max_iterations: int | None = None,
        extra: dict[str, Any] | None = None,
        gradient_method: str | None = None,
        gradient_formula: str | None = None,
        gradient_units: str | None = None,
        lineage: dict[str, Any] | None = None,
    ) -> tuple[list[str], float | None, float | None]: ...
    @staticmethod
    def iteration_heading(
        energy_unit: str,
        has_expr: bool,
        has_sigma: bool,
        grad_threshold: float | None,
        de_threshold: float | None,
    ) -> list[str]: ...
    @staticmethod
    def iteration_row(
        iteration: int,
        clock_time: str,
        energy: float,
        previous_energy: float | None,
        selected_gradient_ha: float,
        grad_threshold: float | None,
        de_threshold: float | None,
        energy_unit: str,
        has_expr: bool,
        has_sigma: bool,
        expressivity: float | None,
        energy_error: float | None,
        optimizer_steps: int | None,
        cnot_count: int | None,
        depth: int | None,
        num_1q_gates: int | None,
        operator_label: str,
        detailed: bool,
        fallback_pool_index: int,
        log_pool: bool,
        pool_entries: Sequence[tuple[str, float]],
        selected_index: int,
    ) -> list[str]: ...
    @staticmethod
    def chain_heading(energy_unit: str) -> list[str]: ...
    @staticmethod
    def chain_row(
        step: int,
        clock_time: str,
        length: int,
        energy: float,
        delta_energy: float,
        current_energy: float,
        log_acceptance: float,
        accepted: bool,
        energy_unit: str,
        action: str,
    ) -> list[str]: ...
    @staticmethod
    def summary(
        converged: bool | None,
        optimal_energy: float,
        num_operators: int | None = None,
        energy_unit: str = "eV",
        correlation_energy: float | None = None,
        num_parameters: int | None = None,
        final_max_gradient: float | None = None,
        grad_threshold: float | None = None,
        expressivity: float | None = None,
        num_evaluations: int | None = None,
        optimizer_steps: int | None = None,
        cnot_count: int | None = None,
        circuit_depth: int | None = None,
        one_qubit_gates: int | None = None,
        total_gates: int | None = None,
        extra: dict[str, Any] | None = None,
        energy_error: float | None = None,
        energy_error_reason: str | None = None,
    ) -> list[str]: ...
    @staticmethod
    def scf_heading(
        energy_unit: str, spin: bool, energy_name: str, timed: bool
    ) -> tuple[list[str], list[int]]: ...
    @staticmethod
    def scf_row(
        widths: Sequence[int],
        iteration: int,
        clock_time: str | None,
        energy: float,
        delta: float | None,
        residual: float,
        moment: float | None,
    ) -> list[str]: ...
    @staticmethod
    def forces(
        symbols: Sequence[str],
        forces: Any,
        hellmann_feynman: Any = None,
        pulay: Any = None,
        units: str = "eV/Angstrom",
        extra: dict[str, Any] | None = None,
        unprojected: Any = None,
        step: int | None = None,
        convention: str | None = None,
    ) -> list[str]: ...
    @staticmethod
    def performance(
        stages: dict[str, float] | None = None,
        wall_time_s: float | None = None,
        resources: dict[str, Any] | None = None,
        step: int | None = None,
        extra: dict[str, Any] | None = None,
        native_stages: dict[str, float] | None = None,
    ) -> list[str]: ...
    @staticmethod
    def optimization_summary(
        history: Sequence[dict[str, Any]],
        symbols: Sequence[str] | None = None,
        positions: Any = None,
        cell: Any = None,
        units: str = "Angstrom",
        energy_unit: str = "eV",
        fmax: float | None = None,
        converged: bool | None = None,
        status: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> list[str]: ...
    @staticmethod
    def excitations(
        energy_unit: str,
        approximation: str,
        spin: str,
        kernel: str,
        functional: str | None,
        requested: int,
        added: int,
        tolerance: float,
        iterations: int,
        applications: int,
        work: dict[str, int],
        irreps: Sequence[str] | None,
        irrep_blocking: str,
        reference_spin_squared: float | None,
        has_spin_squared: bool,
        has_one_center_hartree: bool,
        has_one_center_xc: bool,
        roots: Sequence[tuple[float, float, float, float, float, float | None, float | None, float | None, str]],
    ) -> list[str]: ...
    @staticmethod
    def real_time(
        energy_unit: str,
        time_unit: str,
        length_unit: str,
        functional: str | None,
        propagator: str,
        time_step: float,
        steps: int,
        duration: float,
        corrector_tolerance: float | None,
        effective_corrector_tolerance: float | None,
        corrector_iterations: int | None,
        builds: int,
        kick: str,
        gauge: str,
        direction: Sequence[float],
        strength: float,
        width: float | None,
        step_width: float | None,
        step_width_bound: float | None,
        aliased_weight: float | None,
        kick_energy: float | None,
        energy_drift: float | None,
        max_energy_drift: str | None,
        worst_norm_error: float,
        periodic: tuple[str, list[int], int, float, list[float], list[float], str, float | None, str] | None,
        seconds: float,
        warning: str | None = None,
    ) -> list[str]: ...
    @staticmethod
    def quantum_echoes(
        order: int,
        steps: int,
        kick_steps: int,
        max_perturbation: float,
        field: Sequence[float] | None,
        field_direction: Sequence[float] | None,
        orbital_reference: tuple[float, float, float] | None,
        samples: Sequence[tuple[float, float, float, float, float, float, float, float, float]],
        spectrum: tuple[str, str, int, float, float, float, float, float, int | None, list[tuple[float, float, float, float]]] | None,
    ) -> list[str]: ...
    @staticmethod
    def nested_otoc(
        trotter_order: int,
        steps: int,
        butterfly: str,
        measurement: str,
        samples: Sequence[tuple[float, int, float, float, float]],
        spectrum: tuple[str, int, int, float, str, float, float, int | None] | None,
    ) -> list[str]: ...
def run_log_active_space(
    model: MolecularModel, split: list[dict[str, Any]], method: str, orbitals: int
) -> tuple[dict[str, str], dict[str, list[list[str]]]]:
    """``[ACTIVE SPACE]``: its lines (with the warning of the degenerate groups in ``split``) and
    the ``orbitals`` table of every source orbital's role."""
def run_log_embedding(diagnostics: dict[str, Any], unit: str) -> tuple[dict[str, str], dict[str, list[list[str]]]]:
    """``[EMBEDDING]``: its lines and the tables of the partition, from the diagnostics JSON of an
    embedding (what ``result.embedding`` holds), the energies in ``unit``."""
def run_log_lineage(
    resumed: SnapshotLineage | None,
    path: str,
    search: dict[str, Any] | None,
    problem: QuantumProblem | None,
    unit: str,
) -> tuple[dict[str, str], float | None]:
    """``(lineage lines, start energy)``: a resumed run's restore (its first ``dE`` measured from
    the restored energy), or where a search with ``transfer=True`` started (``search``, its record)."""
def run_log_optimizer_setup(
    problem: QuantumProblem,
    raw: dict[str, Any],
    unit: str,
    pool: str,
    optimizer: dict[str, Any],
    search: dict[str, Any] | None,
    *,
    method: str,
    precision: str,
    execute_circuits: bool,
    record: str | os.PathLike[str] | None = None,
    transfer: tuple[float, int | None] | None = None,
    growth: tuple[bool, bool, bool],
    shots: int,
    sparse: bool,
    sector: bool,
    device: str | None = None,
    provider: str | None = None,
) -> dict[str, str]:
    """The driver's ``[OPTIMIZATION SETUP]`` lines: pool, the float32 tolerance, the search controls
    (``search``) or the growth (``growth = (quenching, tetris, prune)``), the state-vector backend
    and the device lines. A fixed-ansatz method (``vqe``, ``subspace-vqe``) has no pool or growth
    lines: its generators are the ``[ANSATZ]`` block's (:func:`run_log_ansatz`)."""
def run_log_ansatz(
    problem: QuantumProblem,
    solver: Any,
    *,
    pool: str,
    include_singles: bool,
    product_form: bool,
    hva: dict[str, Any] | None = None,
    profile: bool | None = None,
) -> dict[str, str]:
    """The ``[ANSATZ]`` lines of a fixed-ansatz run (``solver``, its ``SolverView``): the template
    (``hva`` with its options, or ``uccsd``), the generators in circuit order, the reference and
    the cost of the circuit compiled to ``{CNOT, U}``: the run's own circuit or, for the exact
    exponential that has none, the product of the same generators a device runs. It is not
    compiled with ``profile=False``, above 12 qubits with ``profile=None``, or for a pool with no
    gate circuit; the line then says why."""
def run_log_verification(raw: dict[str, Any]) -> dict[str, str]:
    """The ``symmetry_verification`` line of the summary; empty without verification."""
def run_log_search_summary(raw: dict[str, Any], final_energy: float, unit: str) -> dict[str, str]:
    """The lines a search adds to the summary: its final energy, acceptance per move, architectures
    and replica exchanges."""
def integrals_report(integrals: MolecularIntegrals) -> IntegralsReport:
    """How the two-body integrals are stored, without the matrices of ``snapshot``.

    Never builds the integrals: representation, ranks and residual are ``None``
    until they exist (and the ranks for a representation without them).
    """
def snapshot_two_body(snapshot: Snapshot) -> dict[str, Any] | None:
    """``{"representation", "truncation_ev", "error_bound_ev"}`` that a qubit-Hamiltonian file of a double-factorized model records, ``None`` for a dense one (``persistence::Document::two_body``)."""
def snapshot_lineage(snapshot: Snapshot) -> SnapshotLineage:
    """What a checkpoint was written by; ``status`` is JSON text. Raises for a Hamiltonian snapshot."""
def pool_kind(name: str) -> str:
    """What the ADAPT pool ``name`` generates. Raises for a name the solver does not build."""
def pool_capabilities(name: str) -> dict[str, bool]:
    """What the pool table says about the ADAPT pool ``name``: ``circuits`` (a circuit can run every generator; ``False`` for a pool only the state vector exponentiates), ``excited`` (it reaches excited levels), ``spin_orbit`` and ``conserves_number``. Raises for a name the solver does not build."""
def pool_citations(name: str) -> list[str]:
    """The bibliography keys of the papers that define the ADAPT pool ``name``. Raises for a name the solver does not build."""
def hubbard_validate(spec: str, xc: str, precision: str) -> None:
    """Check the ``hubbard_u`` option, given as the JSON text of the user's mapping (energies in eV).

    Raises ``ValueError`` for a malformed mapping (element, shell letter, ``U``, ``J``, ``form``;
    ``J`` above ``U``; a boolean, string or non-finite number); ``float32`` and ``float64`` both pass.
    A screened hybrid functional ``xc`` passes: the consumers it does not reach refuse it where
    they are built or asked for. Every message names ``hubbard_u``.
    """
def hubbard_check_atoms(context: Context, spec: str, spin_orbit: bool, symbols: list[str], sources: list[str], occupations: list[dict[int, NDArray[np.float64]]]) -> None:
    """Refuse, before any crystal exists, what the elements and their datasets already rule out.

    ``symbols``, ``sources`` (the dataset files) and ``occupations`` (by ``l``, one number per
    partial wave) hold one entry per distinct element of the system. Raises ``ValueError`` for an
    element of the option that the system lacks, a dataset without the requested channel and a
    channel with no occupied reference wave (the message names the element, the shell and the
    dataset set). A spin-orbit dataset (``spin_orbit``) is accepted.
    """
def hubbard_table(context: Context, spec: str, spin_orbit: bool, symbols: list[str], bases: list[str], labels: NDArray[np.int64], species_of_atom: list[int], species: list[tuple[NDArray[np.float64], dict[int, tuple[NDArray[np.float64], NDArray[np.float64], float, NDArray[np.float64]]], str]], moments: NDArray[np.float64]) -> str:
    """The ``hubbard`` object of a crystal snapshot, as JSON text, for the option ``spec``.

    ``labels`` is ``projectors x 4`` (atom, ``l``, ``m``, radial index of each global projector
    position) with ``symbols`` and ``bases`` (``"raw"`` or ``"dual"``) beside it. ``species_of_atom``
    indexes ``species`` for each atom; a species is ``(r, {l: (ae, vanderbilt, r_cut, occupations)},
    source)`` with ``ae`` shaped ``waves x grid``, one occupation per wave and the dataset file. ``moments`` holds each atom's
    initial magnetic moment. Raises ``ValueError`` for an element the system lacks, a dataset
    without the requested channel and incomplete labels, and ``NotImplementedError`` for a
    spin-orbit crystal.
    """
RADIAL_FILTER_METHODS: list[str]
def radial_filter(context: Context, r: NDArray[np.float64], values: NDArray[np.float64], l: int, k_c: float, method: str | None = None, rolloff: float | None = None, oversample: int | None = None, renormalize: bool = True, switch_margin: float | None = None) -> tuple[NDArray[np.float64], tuple[float, float, float, float, bool, float, float, float | None]]: ...
def confinement_potential(r: NDArray[np.float64], r_c: float, amplitude: float, inner_fraction: float) -> NDArray[np.float64]: ...
def confinement_energy(context: Context, r: NDArray[np.float64], local: NDArray[np.float64], projectors: NDArray[np.float64], coupling: NDArray[np.float64], overlap: NDArray[np.float64], wave: NDArray[np.float64], l: int, r_cut: float, r_c: float, amplitude: float, inner_fraction: float, state: int = 0) -> float: ...
def confinement_eigenstate(context: Context, r: NDArray[np.float64], local: NDArray[np.float64], projectors: NDArray[np.float64], coupling: NDArray[np.float64], overlap: NDArray[np.float64], wave: NDArray[np.float64], l: int, r_cut: float, r_c: float, amplitude: float, inner_fraction: float, state: int = 0) -> tuple[NDArray[np.float64], NDArray[np.float64], float]: ...
def confinement_free_energy(context: Context, r: NDArray[np.float64], local: NDArray[np.float64], projectors: NDArray[np.float64], coupling: NDArray[np.float64], overlap: NDArray[np.float64], wave: NDArray[np.float64], l: int, r_cut: float, state: int = 0, precision: str = "float64") -> float: ...
def confinement_radius(context: Context, r: NDArray[np.float64], local: NDArray[np.float64], projectors: NDArray[np.float64], coupling: NDArray[np.float64], overlap: NDArray[np.float64], wave: NDArray[np.float64], l: int, r_cut: float, shift_ev: float, amplitude: float, inner_fraction: float, tightest: bool = False, state: int = 0, free_energy: float | None = None) -> tuple[int, float]: ...
def confinement_orbital(context: Context, r: NDArray[np.float64], local: NDArray[np.float64], projectors: NDArray[np.float64], coupling: NDArray[np.float64], overlap: NDArray[np.float64], wave: NDArray[np.float64], l: int, r_cut: float, shift_ev: float, amplitude: float, inner_fraction: float, state: int = 0, free_energy: float | None = None) -> tuple[int, float, float, float, NDArray[np.float64]]: ...
def pao_quasi_gaussian(r: NDArray[np.float64], alpha: float, r_cut: float) -> NDArray[np.float64]: ...
def diffuse_parameters(l: int, rms: float, cutoff_norm: float) -> tuple[float, float]: ...
def diffuse_radial(r: NDArray[np.float64], l: int, rms: float, cutoff_norm: float) -> tuple[NDArray[np.float64], float, float]: ...

class PauliOperator:
    def qpe(self, state: NDArray[np.complex64] | NDArray[np.complex128], evaluation_qubits: int, window: Sequence[float], *, keep_amplitudes: bool = True, precision: str = "float64") -> dict: ...
    def qpe_window(self, evaluation_qubits: int, window: tuple[float, float] | None = None) -> tuple[float, float]:
        """``window``, or the Gershgorin bound ``c_I -+ sum |c_P|``, widened by ``1 + 2/2^t`` (``dynamics::qpe_window``)."""
    @property
    def num_qubits(self) -> int: ...
    @property
    def terms(self) -> list[tuple[str, float, float]]: ...
    def dagger(self) -> PauliOperator: ...
    def add(self, other: PauliOperator, real: float = 1.0, imaginary: float = 0.0) -> PauliOperator: ...
    def compose(self, other: PauliOperator) -> PauliOperator: ...
    def commutator(self, other: PauliOperator) -> PauliOperator: ...
    def map_to(self, mapping: str, num_particles: Sequence[int]) -> PauliOperator: ...
    def hermitian_part(self) -> PauliOperator:
        """``(A + A^dagger) / 2``: the real parts of the coefficients (``Operator::hermitian_part``)."""
    def matrix(self) -> NDArray[np.complex128]: ...
    def sparse_matrix(self) -> CSRMatrix:
        """The matrix on the whole register in compressed rows with sorted columns (``Operator::csr``)."""
    def apply(self, state: NDArray[np.complex128]) -> NDArray[np.complex128]: ...

class Propagator:
    def schedule(self) -> tuple[float, list[tuple[str, float]]]: ...
    def circuit_plan(self, time: float, steps: int) -> tuple[float, list[tuple[str, float]]]:
        """``(global phase, [(label, angle)])`` of an exported circuit of ``steps`` slices of ``time``: ``-time constant`` and, for one slice, ``time weight / steps`` per ordered rotation (``Propagator::circuit_plan``)."""
    @property
    def precision(self) -> str: ...
    def evolve(self, state: NDArray[np.complex64] | NDArray[np.complex128], time: float, *, steps: int = 1, inverse: bool = False, normalized: bool = True) -> NDArray[np.complex64] | NDArray[np.complex128]: ...
    def apply(self, state: NDArray[np.complex64] | NDArray[np.complex128]) -> NDArray[np.complex64] | NDArray[np.complex128]: ...
    def echo_correlation(self, kick: Propagator, state: NDArray[np.complex64] | NDArray[np.complex128], dt: float, samples: int, steps: int) -> NDArray[np.complex64] | NDArray[np.complex128]:
        """``C(t_i) = <U(t_i) V psi | V U(t_i) psi>`` at ``t_i = i dt``, ``V`` the operator of ``kick`` (``Propagator::echo_correlation``)."""
    def nested_otoc(self, butterfly: Propagator, measurement: Propagator, state: NDArray[np.complex64] | NDArray[np.complex128], time: float, steps: int, order: int, tolerance: float) -> tuple[NDArray[np.complex64] | NDArray[np.complex128], tuple[float, float], float, int | None]:
        """``(U_k psi, C^(2k) as (re, im), <M>, eigenvalue)`` with the one-branch form for an initial M eigenstate (``Propagator::nested_otoc``)."""
    def nested_otoc_series(self, butterfly: Propagator, measurement: Propagator, state: NDArray[np.complex64] | NDArray[np.complex128], dt: float, samples: int, steps: int, order: int, tolerance: float) -> NDArray[np.complex64] | NDArray[np.complex128]:
        """``C^(2k)(j dt)``, ``j < samples``, sample ``j`` sliced into ``max(1, j steps)`` steps per leg (``Propagator::nested_otoc_series``)."""

class Snapshot:
    @property
    def json(self) -> str: ...
    @property
    def spinor(self) -> bool:
        """Whether the snapshot records a spinor model (schema version 2)."""
    def save(self, path: str) -> None: ...
    def save_parquet(self, path: str, compression: str = "zstd") -> None: ...
    def state(self, *, precision: str = "float64") -> NDArray[np.complex64] | NDArray[np.complex128]: ...
    def expectation(self) -> float: ...
    def problem(self, *, sector: bool = True, symmetry_sector: bool = False, dense: bool = False, include_singles: bool = True, sparse: bool = False, pool: str = "fermionic", precision: str = "float64", taper: bool = False, register_free: bool = False) -> QuantumProblem: ...

class RunLedger:
    def reserve(self, jobs: int, shots: int) -> list[int]: ...
    def finish(self, ticket: int, success: bool) -> None: ...
    @property
    def usage(self) -> dict[str, int]: ...

class QuantumEvaluation(TypedDict):
    energy_ha: float
    gradient: NDArray[np.float64]
    state: NDArray[np.complex64] | NDArray[np.complex128]

class QuantumResult(TypedDict):
    energy_ha: float
    reference_ha: float
    parameters: NDArray[np.float64]
    state: NDArray[np.complex64] | NDArray[np.complex128]
    success: bool
    message: str
    budget_stopped: bool
    operators: list[str]
    indices: list[int]
    #: The final ansatz's curvature estimate, ``(len(indices), len(indices))``: SLSQP's Hessian or BFGS's
    #: inverse Hessian approximation, kept by growth that re-optimizes every parameter (the next growth
    #: step, a checkpoint resume and a transfer seed start from it); ``None`` for another optimizer or a
    #: fixed ansatz. It has the dtype of the run: ``float32`` at float32, ``float64`` at float64.
    hessian: NDArray[np.float32] | NDArray[np.float64] | None
    #: What the caller should know about how the run started (a resumed checkpoint without a Hessian).
    notes: list[str]
    history_ha: list[float]
    optimizer_steps: int
    final_max_gradient: float
    elapsed_seconds: float
    iterations: list[tuple[int, float, float, int, int, bool, str, int]]
    #: A sampled (``shots > 0``) run only: the shot-noise standard error of ``energy_ha`` and of
    #: each iteration's energy, Hartree (``quantum::energy_error``); ``None`` where an energy was
    #: not measured on the device.
    energy_error_ha: NotRequired[float | None]
    iteration_energy_errors_ha: NotRequired[list[float | None]]
    #: Why a sampled run's energies carry no error (a basis past the covariance products' limit).
    energy_error_reason: NotRequired[str | None]
    #: A run with ``symmetry_verification=True`` only: what post-selection on the Z2 symmetries
    #: did to the measured bit strings (``quantum::verification``); the run log prints it.
    symmetry_verification: NotRequired[str]

class Verifier:
    """The Z2 symmetries of a measured problem and the tally of what checking them did to the bit strings read through it (``quantum::verification``)."""
    def text(self) -> str:
        """The run log's line: the generators, the shots kept of the shots read, and the bases left untouched with their reason."""

class RdmMeasurement:
    """The Pauli strings of the spatial RDMs and their assembly (``quantum::rdm_measurement``)."""
    @property
    def n_spatial_orbitals(self) -> int: ...
    @property
    def observables(self) -> list[str]: ...
    @property
    def bases(self) -> int: ...
    @property
    def measured(self) -> int:
        """The values ``assemble`` takes: the ``observables``, then the product strings the in-basis covariances need, in the indices ``requests`` gives."""
    def requests(self) -> list[tuple[list[tuple[str, float]], list[tuple[str, int]]]]:
        """One ``(rotations, observables)`` per qubit-wise commuting basis: the ``(label, angle)`` rotations (``exp(i angle P)``) to append after the ansatz, and the ``Z``-only strings read after them with the index in ``observables`` of the string each measures."""
    def assemble(self, values: Sequence[float], errors: Sequence[float] | None = None, shots: int | None = None) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating] | None, NDArray[np.floating] | None]:
        """``(one, two, one_error, two_error)`` from the ``measured`` values in request index order; with ``shots`` the errors include the covariances of strings read in one basis on the same shots. Assembled in the problem's precision (float32 arrays for a float32 problem)."""

class QuantumProblem:
    def search(self, *, max_steps: int = 200, max_length: int = 20, move_weights: Sequence[float] = ..., temperatures: Sequence[float] = ..., schedule: str = "geometric", length_penalty: float = 0., proposal_temperature: float = .1, position_temperature: float = .5, proposal: str = "gradient", warm_start: bool = True, replace_start: str = "zero", screen_insertions: int = 0, record: bool = False, seed: int = 0, optimizer: str = "BFGS", max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float | None = 1e-9, track_best: bool = True, initial_indices: Sequence[int] | None = None, initial_parameters: Sequence[float] | None = None, proposal_model: str | None = None, transfer_steps: int | None = None, replicas: int = 1, replica_spacing: float = 2.0, carry_hessian: bool = False, memoize_warm: bool = False, early_reject: bool = False, strip_zero_operators: bool = False, transfer_annealing: tuple[Sequence[float], str] | None = None, sparse_kernels: bool = True, screen_hamiltonian_terms: int | None = None, executor: object | None = None, shots: int = 0, resume_json: str | None = None) -> QuantumResult: ...
    def search_subspace(self, weights: Sequence[float], *, max_steps: int = 200, max_length: int = 20, move_weights: Sequence[float] = ..., temperatures: Sequence[float] = ..., schedule: str = "geometric", length_penalty: float = 0., proposal_temperature: float = .1, position_temperature: float = .5, proposal: str = "gradient", warm_start: bool = True, replace_start: str = "zero", screen_insertions: int = 0, record: bool = False, seed: int = 0, optimizer: str = "BFGS", max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float | None = 1e-9, track_best: bool = True, initial_indices: Sequence[int] | None = None, initial_parameters: Sequence[float] | None = None, proposal_model: str | None = None, transfer_steps: int | None = None, replicas: int = 1, replica_spacing: float = 2.0, carry_hessian: bool = False, memoize_warm: bool = True, early_reject: bool = False, strip_zero_operators: bool = False, transfer_annealing: tuple[Sequence[float], str] | None = None, sparse_kernels: bool = True, screen_hamiltonian_terms: int | None = None, resume_json: str | None = None) -> dict: ...
    def sample_fidelities(self, indices: Sequence[int], *, pairs: int = 3000, seed: int = 0, product_form: bool = True) -> NDArray[np.float64]: ...
    def hva(self, *, layers: int | None = None, evolution: str | None = None, order: int | None = None, steps: int | None = None, seed_angle: float | None = None) -> QuantumProblem:
        """The Hamiltonian-variational ansatz on this Hamiltonian (``QuantumProblem::with_hva``); an option left out takes the default of ``quantum::hva::HvaOptions`` (2 layers, exact evolution, order 2, 1 step, seed angle 0.1)."""
    @property
    def precision(self) -> str: ...
    @property
    def exact_hva(self) -> bool: ...
    def energy_levels(self, *, num_states: int = 2, restarts: int = 4, beta: float | None = None, seed: int = 0, trotter: bool = False, optimizer: str = "BFGS", max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float = 1e-9) -> dict: ...
    @property
    def reference_qubits(self) -> list[int]: ...
    def expand_state(self, state: NDArray[np.complex64] | NDArray[np.complex128]) -> NDArray[np.complex64] | NDArray[np.complex128]: ...
    def state(self, parameters: Sequence[float], *, trotter: bool = False, indices: Sequence[int] | None = None) -> NDArray[np.complex64] | NDArray[np.complex128]: ...
    def checkpoint(self, indices: Sequence[int], parameters: Sequence[float], *, product_form: bool = True, energy_ha: float, status_json: str = "{}", method: str = "adapt-vqe", hessian: NDArray[np.float32] | NDArray[np.float64] | None = None, hessian_optimizer: str | None = None) -> Snapshot:
        """``hessian`` is the ``(n, n)`` curvature estimate of the ``n`` parameters (``QuantumResult["hessian"]``: SLSQP's Hessian or BFGS's inverse Hessian approximation) and ``hessian_optimizer`` the optimizer that kept it (``"SLSQP"`` or ``"BFGS"``, required with it); the file keeps both in ``status["hessian"]`` (schema version 3), nothing without one."""
    def solve_subspace(self, weights: Sequence[float], *, adapt: bool = False, trotter: bool = False, optimizer: str = "BFGS", max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float | None = 1e-9, track_best: bool = True, max_growth: int = 50, gradient_tolerance: float | None = 1e-7, energy_tolerance: float | None = None, initial_parameters: Sequence[float] | None = None, resume: Snapshot | None = None, sparse_kernels: bool = True, reuse_evaluations: bool = True, executor: Any | None = None) -> dict: ...
    def subspace_checkpoint(self, indices: Sequence[int], parameters: Sequence[float], *, adapt: bool, product_form: bool, weights: Sequence[float], energies_ha: Sequence[float], status_json: str, hessian: NDArray[np.float32] | NDArray[np.float64] | None = None, hessian_optimizer: str | None = None) -> Snapshot:
        """A subspace checkpoint: the shared ansatz, the state weights and the sorted state energies."""
    def with_momentum(self, mesh: Sequence[int], orbital_k: Sequence[Sequence[int]]) -> QuantumProblem:
        """Return a derived problem keeping only generators conserving crystal momentum modulo `mesh`."""
    def with_point_symmetry(self, labels: Sequence[str], characters: Sequence[Sequence[tuple[float, float]]]) -> QuantumProblem:
        """Return a derived problem keeping only generators conserving crystal point-group characters."""
    def with_crystal_symmetry(self, mesh: Sequence[int], orbital_k: Sequence[Sequence[int]], labels: Sequence[str], characters: Sequence[Sequence[tuple[float, float]]]) -> QuantumProblem:
        """Return a derived problem keeping only generators conserving crystal momentum and point-group characters."""
    def with_taper(self) -> QuantumProblem:
        """Return a Z2-tapered copy of this problem."""
    @property
    def num_qubits(self) -> int: ...
    @property
    def taper(self) -> dict | None:
        """What Z2 tapering removed, or ``None``: ``qubits_before``, ``qubits``, ``removed``, ``anchors``, ``signs``, ``generators`` (``I``/``Z`` labels), ``kinds`` (``"alpha parity"``, ``"beta parity"``, ``"total parity"`` or ``"spatial"`` per generator; a label on the reduced row echelon basis of the generators, so a number parity folded into a spatial generator reads ``"spatial"``, and under ``parity_reduced``, whose register fixes both parities, every generator reads ``"spatial"``), ``spatial`` (the number of independent spatial symmetries, which is basis independent), ``cut`` (the noise cut of the generator search: ``tolerance``, the ``dropped`` symmetry-breaking terms below it and their 1-``norm``, all in Hartree) and ``dropped`` (the pool generators dropped as symmetry-changing)."""
    @property
    def symmetry_sector(self) -> dict | None:
        """The symmetry sector the basis is restricted to (``sector="symmetry"``), or ``None``: ``z2`` (the Z2 generators as ``I``/``Z`` labels), ``momentum_mesh`` (the k-mesh of the conserved crystal momentum, or ``None``), ``point`` (the conserved point-symmetry labels), ``dimension`` (the restricted basis), ``number_dimension`` (the number sector it is a part of), ``cut`` (the noise cut of the sector's own generator search, the same ``tolerance``, ``dropped`` and ``norm`` in Hartree as ``taper["cut"]``: the symmetry-breaking Hamiltonian terms below the cut that the sector removed; ``None`` on a tapered problem, whose ``taper["cut"]`` holds it) and ``dropped`` (the pool generators dropped as symmetry-changing)."""
    @property
    def factorized_measurement(self) -> dict | None:
        """``{"bases", "rotations", "truncation_error"}`` of a problem built with ``measurement="double-factorized"``; ``None`` for the qubit-wise commuting groups."""
    @property
    def n_spatial_orbitals(self) -> int: ...
    @property
    def num_particles(self) -> list[int]: ...
    @property
    def spinor(self) -> bool:
        """Whether the electron count is the one conserved number (a spinor model)."""
    @property
    def mapping(self) -> str: ...
    @property
    def momentum(self) -> tuple[list[int], list[list[int]]] | None: ...
    @property
    def point_symmetry(self) -> tuple[list[str], list[list[tuple[float, float]]]] | None: ...
    @property
    def register_free(self) -> bool: ...
    def symmetry_verifier(self, enabled: bool) -> Verifier | None:
        """The reader a sampling device passes its counts through (``enabled``), else ``None``: this problem's Z2 symmetries and the signs of its reference determinant. A tapered register is refused by name (``verification::Verifier::find``)."""
    @property
    def dimension(self) -> int: ...
    @property
    def haar_dimension(self) -> int:
        """The Haar dimension of the expressivity: the number sector's, or the size of the symmetry-restricted or tapered sector."""
    @property
    def basis_indices(self) -> NDArray[np.uint64]: ...
    @property
    def pool_name(self) -> str:
        """The name of the operator pool the problem was built from (``pool_capabilities`` describes it)."""
    @property
    def circuit_unavailable(self) -> str | None:
        """Why no circuit can run the problem's pool (some generators have Pauli terms that do not commute, so only the state vector exponentiates them), or ``None``: a circuit profile is skipped, with this reason."""
    @property
    def pool_labels(self) -> list[str]: ...
    @property
    def pool_terms(self) -> list[list[tuple[str, float, float]]]: ...
    @property
    def pool_observables(self) -> list[list[tuple[str, float, float]]]:
        """Every pool commutator ``[H, A_k]`` as Pauli terms, all at once (for checks of small problems)."""
    def pool_paulis(self, limit: int | None = None) -> dict[str, Any]:
        """``{"pool_size": int, "labels": [...], "measured_operators": int, "over": None, "measurement": {...}}``: ``measurement`` holds the first fields of the run log's gradient-measurement block (``scheme``, ``first_step`` and the counts Rust knows: ``measured_operators`` and ``strings_per_step`` for the commutator route, ``pool_size`` for the shift rule of the leaf-basis energy). The distinct Pauli strings of the pool commutators and how many are not zero, found in bounded batches. With ``limit`` the walk stops once the distinct strings pass it: ``labels`` is then empty and ``over`` is ``{"strings": int, "generators": int}``, the strings of the first ``generators`` commutators (a lower bound of what the whole pool needs)."""
    @property
    def hamiltonian_terms(self) -> list[tuple[str, float, float]]: ...
    def evaluate(self, parameters: Sequence[float], *, trotter: bool = False, indices: Sequence[int] | None = None) -> QuantumEvaluation: ...
    def rdm_measurement(self, limit: int | None = None) -> RdmMeasurement:
        """The plan that measures the spatial RDMs on a circuit device; ``ValueError`` past ``limit`` distinct strings; a tapered problem gives the strings of its tapered register (``quantum::rdm_measurement``)."""
    def circuit(self, indices: Sequence[int], parameters: Sequence[float]) -> tuple[list[str], list[float]]:
        """The (labels, angles) of the ansatz circuit (``quantum::execution::circuit_rotations``)."""
    def device_hessian_plan(self, indices: Sequence[int], parameters: Sequence[float], *, sampled: bool = False) -> tuple[int, int, int]: ...
    def device_hessian(self, indices: Sequence[int], parameters: Sequence[float], executor: Callable[[list], dict], *, gradient_floor: float | None = None) -> dict:
        """The measured energy, gradient, Hessian, ``z`` and ``z_covariance``, the arrays in the problem's precision."""
    def shifted_circuits(self, indices: Sequence[int], parameters: Sequence[float], z: Sequence[float]) -> list[tuple[list[str], list[float], int, float]]: ...
    def rdms(self, state: NDArray[np.complex64] | NDArray[np.complex128], *, two_body: bool = True) -> tuple[NDArray[np.complex64] | NDArray[np.complex128], NDArray[np.complex64] | NDArray[np.complex128] | None]:
        """Spin-orbital density matrices of ``state``, in the problem's precision (complex64 at float32)."""
    def spin_squared(self, state: NDArray[np.complex64] | NDArray[np.complex128]) -> float: ...
    def pool_curvatures(self, state: NDArray[np.complex64] | NDArray[np.complex128]) -> NDArray[np.float64]: ...
    def transition_rdms(self, bra: NDArray[np.complex64] | NDArray[np.complex128], ket: NDArray[np.complex64] | NDArray[np.complex128]) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]: ...
    def solve(self, *, adapt: bool = False, trotter: bool = False, quenching: bool = True, tetris: bool = False, prune: bool = False, max_growth: int = 50, gradient_tolerance: float | None = 1e-7, energy_tolerance: float | None = None, max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float | None = 1e-9, track_best: bool = True, initial_parameters: Sequence[float] | None = None, initial_indices: Sequence[int] | None = None, initial_hessian: NDArray[np.float32] | NDArray[np.float64] | None = None, optimizer: str = "BFGS", resume: Snapshot | None = None, callback: Callable | None = None, executor: Callable[[list[tuple[list[str], list[float], list[str]]]], dict[str, Any]] | None = None, checkpoint_path: str | None = None, checkpoint_every: int = 0) -> QuantumResult:
        """``executor`` takes a batch of ``(rotation_labels, angles, observables, priced)`` circuits (``priced``: how many leading observables a measurement budget counts; the rest are covariance products read on the same shots) and answers ``{"expectations": [[...]]}`` (one list per circuit), ``{"states": [...]}`` (one state vector per circuit) or ``{"stop": message}``. An executor with a ``shots`` attribute above zero reads bit strings and must also carry ``verifier`` (a ``Verifier`` it reads its counts through, or ``None``); one without ``verifier`` is refused by name."""

class SpatialGrid:
    def __init__(self, shape: Sequence[int], origin_bohr: Sequence[float], step_bohr: NDArray[np.float64], *, periodic: bool = False) -> None: ...
    @staticmethod
    def from_geometry(geometry: Geometry, spacing_bohr: Sequence[float], *, periodic: bool = False, skew: bool = False) -> SpatialGrid: ...
    @staticmethod
    def from_specs(center: Any | None, spacing: Any, *, box_size: Any = None, cell: NDArray[np.float64] | None = None, units: str = "angstrom", periodic: bool = False, skew: bool = False, commensurate: Sequence[int] | None = None) -> SpatialGrid: ...
    @property
    def shape(self) -> list[int]: ...
    @property
    def origin_bohr(self) -> list[float]: ...
    @property
    def step_bohr(self) -> NDArray[np.float64]: ...
    @property
    def cell_bohr(self) -> NDArray[np.float64]: ...
    @property
    def dv_bohr3(self) -> float: ...
    @property
    def points(self) -> int: ...
    @property
    def periodic(self) -> bool: ...
    @property
    def spacings(self) -> list[float]: ...
    def is_orthogonal(self) -> bool: ...
    def is_orthorhombic(self) -> bool: ...
    def is_cubic(self) -> bool: ...
    def metric_inverse(self) -> NDArray[np.float64]: ...
    def coordinates(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
    def flat_coordinates(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def sampled_grid(integrals: MolecularIntegrals | None, grid: SpatialGrid | None = None, grid_spacing: float | None = None) -> SpatialGrid | None:
    """The grid of a sampled output: ``grid``, or one of ``grid_spacing`` Angstrom; ``None`` asks for the default."""

class MolecularIntegrals:
    def at_geometry(self, geometry: Geometry) -> MolecularIntegrals: ...
    @property
    def has_eri(self) -> bool: ...
    @property
    def n_orbitals(self) -> int: ...
    @property
    def has_spin_orbit(self) -> bool:
        """Whether the Hamiltonian carries a spin-orbit term (a PAW-LCAO molecule or supercell of a spin-orbit dataset): its mean field is ``"ghf"``, collinear Hartree-Fock raises."""
    @property
    def grid(self) -> SpatialGrid: ...
    @property
    def resolution_ratios(self) -> list[float]: ...
    def snapshot(self, *, include_samples: bool = False, include_hamiltonian: bool = False) -> dict: ...
    def particles(self, *, charge: int = 0, magnetic_moments: Sequence[float] = (), n_electrons: int | None = None) -> list[int]:
        """``[alpha, beta]`` electrons from the charge (or an explicit count) and the initial magnetic moment of each atom, summed in Rust (``MolecularIntegrals::particles_from_moments``)."""
    def mean_field(self, method: str, num_particles: Sequence[int], *, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, symmetrize: bool = False, moment_vectors: Sequence[Sequence[float]] | None = None, charge: int = 0, n_electrons: int | None = None, excited_state: ExcitedStateTarget | None = None, checkpoint: str | None = None, checkpoint_every: int | None = None, resume: str | None = None, multigrid_scf: str = "auto", initial_guess: str | None = None) -> MeanField:
        """Hartree-Fock; ``symmetrize`` projects the density onto the molecule's point group at every iteration (``rhf`` and ``uhf``, each spin density by the same operations; ``ghf``, a supercell, a PAW molecule, or a grid that does not keep the group raises by name); ``moment_vectors`` seeds a ``"ghf"`` noncollinear spinor start; ``excited_state`` makes ``snapshot()`` and ``gradient()`` one CIS or TDHF excited state's."""

    def kohn_sham(self, functional: str, num_particles: Sequence[int], *, spinor: bool = False, unrestricted: bool = False, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, symmetrize: bool = False, smearing: str = "fermi-dirac", width: float = 1e-4, excited_state: ExcitedStateTarget | None = None, multigrid_scf: str = "auto", initial_guess: str | None = None, sic: object = None, fix_frame: bool = True) -> MeanField:
        """Kohn-Sham DFT (``symmetrize=True`` projects the density onto the molecule's point group at every iteration; a hybrid functional, a PAW molecule or a grid that does not keep the group raises by name); ``excited_state`` (``excited_state_options``) makes ``snapshot()`` (``excitation``, ``free_energy``, the ``excited_state`` facts) and ``gradient()`` the excited state's."""
    def kohn_sham_mp2(self, reference: MeanField, *, scale: float = 1.0) -> dict[str, float]: ...
    def spinor_kohn_sham(self, functional: str, electrons: int, *, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, symmetrize: bool = False, smearing: str | None = None, width: float = 1e-4, excited_state: ExcitedStateTarget | None = None, multigrid_scf: str = "auto") -> MeanField:
        """Spinor Kohn-Sham, a spin-orbit dataset's term included; ``smearing="fermi-dirac"`` fills the spinors with Fermi-Dirac occupations of ``width`` Hartree (the reference of ``hubbard_response``), another smearing raises ``NotImplementedError``; with ``excited_state`` the state solves that excited state of the reference (its energy, and its gradient when asked: a closed shell, or a magnetized reference with ``"lda"`` or ``"pbe"`` and no spin-orbit term; a magnetized reference with a spin-orbit term, or a fully polarized one (no minority spin) with ``"pbe"``, raises ``NotImplementedError`` by name)."""
    def spinor_kohn_sham_noncollinear(self, functional: str, moments: Sequence[Sequence[float]], *, charge: int = 0, n_electrons: int | None = None, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, symmetrize: bool = False, smearing: str | None = None, width: float = 1e-4, excited_state: ExcitedStateTarget | None = None, multigrid_scf: str = "auto") -> MeanField:
        """Spinor Kohn-Sham from one initial moment vector per atom (Bohr magneton); ``smearing`` and ``excited_state`` as for ``spinor_kohn_sham``."""

class MolecularHandover:
    """Owned orbital frame and ansatz without a previous calculation workspace."""

class MolecularIntegralsF32:
    """The molecule's integrals in float32 (the generic driver's scalar); reached from ``Context.molecular_integrals_f32``, not yet from ``Mandacaru``."""
    def m(self) -> int: ...
    def nuclear_repulsion(self) -> float: ...
    def mean_field(self, method: str, num_particles: tuple[int, int], *, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, symmetrize: bool = False) -> MeanFieldF32:
        """Hartree-Fock (``"rhf"``, ``"uhf"`` or ``"ghf"``) in float32; on a group of ranks the state of one process, bit for bit (``"ghf"`` and ``symmetrize`` are not run on a group)."""

class MeanFieldF32:
    """The float32 Hartree-Fock state of ``MolecularIntegralsF32.mean_field``: arrays are ``float32`` and ``complex64``."""
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def electronic_energy(self) -> float: ...
    def orbital_energies(self) -> list[NDArray[np.float32]]: ...
    def coefficients(self) -> list[NDArray[np.complex64]]: ...
    def densities(self) -> list[NDArray[np.complex64]]: ...

class MeanField:
    def exact_exchange_energy(self) -> float | None:
        """The exact-exchange energy (Hartree) of a converged hybrid or Hartree-Fock all-electron molecule state, ``None`` without exact exchange."""
    def capture_transfer(self, model: MolecularModel, problem: QuantumProblem, indices: Sequence[int], parameters: Sequence[float], hessian: NDArray[np.float32] | NDArray[np.float64] | None = None) -> MolecularHandover:
        """The angles and the Hessian (entered as ``float64``) are rounded once into the precision of ``problem`` and held in it."""
    def transfer_from(self, previous: MolecularHandover, model: MolecularModel, problem: QuantumProblem, *, threshold: float = .9) -> dict:
        """``{"indices", "parameters" (Python floats), "hessian" (the captured Hessian under the operator renaming, an array of the precision of ``problem`` (``float32`` at float32) like every Hessian, or ``None``), "accepted", "confidence", "reason", "incompatible"}``; the handover may be of the other precision than ``problem`` (each angle and Hessian entry is rounded once into the precision of ``problem``). ``"incompatible"`` is true only when the two systems cannot exchange an ansatz at all (another atomic composition, active register, occupations or mapping); a refusal of the overlaps, the orbital phases or an operator is ``accepted`` false with ``incompatible`` false."""
    def quantum_gradient(self, problem: QuantumProblem, model: MolecularModel, state: NDArray[np.complex128], *, internal: bool = False, indices: Sequence[int] | None = None, parameters: NDArray[np.float64] | None = None, product_form: bool = False, gradient_floor: float | None = None) -> dict:
        """The analytic gradient (Ha/Bohr) of a variational state with its details (``"gradient"``, ``"energy_ha"``, ``"stationarity"``, the Z-vector solve, ...). A state a solver stopped loosely at (``|g|`` of 1e-10 to 1e-6 Ha/rad) is first continued to a force-grade gradient at its operator sequence: ``"polish"`` is ``None`` without an ansatz, else ``{"status": ...}`` (``"polished"``, ``"continued, not improved: ..."``, ``"off"``, ``"not needed: ..."`` or ``"displaced, not polished"``) and, when the polish ran, ``"gradient_before"``, ``"gradient_after"``, ``"max_gradient_after"`` (Ha/rad), ``"energy_change"`` (Ha), ``"ensemble_change"`` (``None``), ``"distance"`` (rad), ``"steps"``, ``"evaluations"``, ``"converged"`` and ``"message"``. The force, ``"energy_ha"`` and the stationarity block belong to the polished state; ``"energy_change"`` is its energy less the given state's; ``"polish_clause"`` (present only when the polish ran) is the one run-log clause saying so. The solver's own energy stays the reported one."""
    def quantum_stress(self, problem: QuantumProblem, model: MolecularModel, state: NDArray[np.complex128], *, indices: Sequence[int] | None = None, parameters: NDArray[np.float64] | None = None, product_form: bool = False, gradient_floor: float | None = None) -> dict:
        """The analytic crystal stress (Voigt 6-vector ``"sigma"`` in Ha/Bohr^3, ``"gradient"`` in Ha, ``"volume_bohr3"``) of a variational state on a PAW-LCAO supercell."""
    def quantum_subspace_gradient(self, problem: QuantumProblem, model: MolecularModel, weights: Sequence[float], eigenstate: NDArray[np.complex128], *, internal: bool = False, indices: Sequence[int] | None = None, parameters: NDArray[np.float64] | None = None, product_form: bool = False, gradient_floor: float | None = None) -> dict:
        """As ``quantum_gradient`` for a Rayleigh-Ritz root of a weighted subspace ensemble. The polish continues the ensemble (``"gradient_*"`` are those of ``sum_j w_j g_j``, ``"ensemble_change"`` is its energy change) and the force is that of the polished root: the eigenstate of the polished span with the largest overlap with ``eigenstate`` (``"energy_change"`` is that root's change, first order in the move and of either sign)."""
    def quantum_subspace_stress(self, problem: QuantumProblem, model: MolecularModel, weights: Sequence[float], eigenstate: NDArray[np.complex128], *, indices: Sequence[int] | None = None, parameters: NDArray[np.float64] | None = None, product_form: bool = False, gradient_floor: float | None = None) -> dict:
        """As ``quantum_stress`` for a Rayleigh-Ritz root of a weighted subspace ensemble on a PAW-LCAO supercell."""
    def device_gradient(self, model: MolecularModel, one: NDArray[np.floating], two: NDArray[np.floating], one_error: NDArray[np.floating] | None = None, two_error: NDArray[np.floating] | None = None, *, z: NDArray[np.floating] | None = None, z_covariance: NDArray[np.floating] | None = None, shifted: Sequence[tuple[int, float, NDArray[np.floating], NDArray[np.floating], NDArray[np.floating] | None, NDArray[np.floating] | None]] = (), internal: bool = False) -> dict:
        """The arrays are float32 or float64, taken in the calculation's scalar."""
    def device_stress(self, model: MolecularModel, one: NDArray[np.floating], two: NDArray[np.floating], one_error: NDArray[np.floating] | None = None, two_error: NDArray[np.floating] | None = None, *, z: NDArray[np.floating] | None = None, z_covariance: NDArray[np.floating] | None = None, shifted: Sequence[tuple[int, float, NDArray[np.floating], NDArray[np.floating], NDArray[np.floating] | None, NDArray[np.floating] | None]] = ()) -> dict: ...
    def observables(self, *, gamma: NDArray[np.complex128] | None = None, active: Sequence[int] | None = None, frozen: Sequence[int] = (), model: MolecularModel | None = None, grid: SpatialGrid | None = None, quantity: str | None = None, index: int = 0, component: str = "auto") -> dict:
        """The natural-orbital analysis and, with ``quantity``, one sampled field on ``grid`` (the integration grid by default). ``"kinetic_energy_density"`` (Hartree per cubic Bohr) and ``"elf"`` are the fields of the mean-field orbitals themselves (``molecular::observables::kinetic``): a ``gamma``, or an ``index``, ``component``, ``active`` or ``frozen`` that selects something, raises ``ValueError``, a two-component reference ``NotImplementedError``; the ELF's ``integral`` is NaN (not a quantity). The dict of a sampled field holds its ``units`` (``"e/Bohr^3"``, ``"Bohr^-3/2"``, ``"Ha/Bohr^3"`` or ``"dimensionless"``)."""
    def partial_charges(self, method: str = "bader", *, gamma: NDArray[np.complex128] | None = None, active: Sequence[int] | None = None, frozen: Sequence[int] = (), model: MolecularModel | None = None, grid: SpatialGrid | None = None, interpolate: bool = True) -> dict[str, Any]: ...
    def hirshfeld_volume_ratios(self, *, gamma: NDArray[np.complex128] | None = None, active: Sequence[int] | None = None, frozen: Sequence[int] = (), model: MolecularModel | None = None, grid: SpatialGrid | None = None) -> NDArray[np.float64]: ...
    def magnetic_moments(self, *, grid: SpatialGrid | None = None) -> NDArray[np.float64]: ...
    def dipole_moment(self, *, atomic_units: bool = False) -> NDArray[np.float64]:
        """The reference's electric dipole moment ``(3,)`` about the origin of the coordinates, e Angstrom (e Bohr with ``atomic_units``): the ions' valence charges at their positions less the electrons through the position integrals with the PAW one-center dipole (``molecular::multipoles::dipole_moment``)."""
    @property
    def n_iterations(self) -> int: ...
    @property
    def num_particles(self) -> list[int]: ...
    @property
    def n_occupied(self) -> int: ...
    @property
    def mo_energies(self) -> NDArray[np.float64] | NDArray[np.float32]: ...  # the precision of the calculation
    @property
    def has_model(self) -> bool: ...
    def gradient(self) -> dict[str, NDArray[np.float64] | str | float]: ...
    def scaled_zora(self) -> dict[str, Any]: ...  # levels and total-energy correction of a scalar-relativistic NAO state (Hartree)
    def stress(self) -> dict[str, NDArray[np.float64] | str | float]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def raised_thresholds(self) -> dict[str, str]:
        """The run-log lines for the thresholds float32 raised above the ones asked for, empty in float64 (``MeanField::raised_labels``)."""
    @property
    def occupation(self) -> str:
        """``"aufbau"``,``"fractional (Fermi-Dirac, width W Ha, -TS X Ha)"`` or ``"not aufbau (inversion X Ha)"`` (``MeanField::occupation_label``)."""
    @property
    def hubbard_energy(self) -> float | None: ...
    @property
    def sphere_linearization(self) -> str | None:
        """What of the PAW spheres' one-center Hartree and exchange-correlation stays at the datasets' linearization in this Kohn-Sham state, and why (a meta-GGA, a hybrid or nonlocal correlation keeps its exchange-correlation linear); ``None`` when both are exact, and for Hartree-Fock, which carries the one-center tensor whole."""
    def split_groups(self, model: MolecularModel) -> list[dict[str, Any]]:
        """The exactly degenerate orbital groups ``model`` splits between frozen, active and deleted orbitals where no deterministic frame fixes them (a periodic grid, a non-aufbau or complex reference; ``MeanField::split_groups``): ``{"label", "value", "frozen", "active", "deleted", "description"}`` each. A covered frame returns ``[]``."""
    def require_unsplit(self, model: MolecularModel, what: str) -> None:
        """Raise ``NotImplementedError`` naming the group when ``model`` splits one (``MeanField::require_unsplit``); ``what`` names the refused result."""
    @property
    def model(self) -> MolecularModel: ...
    def bloch_model(self, spec: str | None = None, *, representation: str = "dense", truncation: float | None = None) -> tuple[MolecularModel, list[int], list[list[int]]]: ...
    def active_model(self, spec: str, *, representation: str = "dense", truncation: float | None = None) -> MolecularModel:
        """The active-space model of ``spec`` with its two-body part ``"dense"`` (the ``n^4`` tensor) or ``"double-factorized"`` (eigenpairs dropped while the bound on the change of any energy stays at or below ``truncation`` Hartree; ``molecular::double_factorized``)."""
    def embedded_model(self, spec: dict[str, Any], *, two_body_truncation: float | None = None, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, symmetrize: bool = False) -> tuple[MolecularModel, list[MolecularModel], dict[str, Any]]:
        """The Hamiltonian of the active subsystem of a projection-based embedding (Manby-Miller, Huzinaga projector) of this converged Kohn-Sham state, the same Hamiltonian with each other determinant of a near-degenerate open shell as its reference, and the diagnostics of the partition, the projector and the energies as a dict (``molecular::embedding``)."""
    def snapshot(self, *, include_hamiltonian: bool = False) -> dict: ...
    def state(self, mapping: str = "jordan_wigner") -> NDArray[np.complex128] | NDArray[np.complex64]: ...
    def rdm(self) -> NDArray[np.complex128] | NDArray[np.complex64]: ...

class MolecularModel:
    @property
    def orbital_symmetry_sets(self) -> list[list[int]]: ...
    @property
    def orbital_irreps(self) -> dict[str, Any] | None:
        """The point-group irreps of the source orbitals of a selection made with ``symmetry`` (``molecular::irreps``), or ``None``: ``group`` (the molecule's point group), ``subgroup`` (the Abelian subgroup the orbitals are labeled in), ``generators``, ``elements`` (the character table's order), ``order``, ``sets`` (the multiplets) with their ``decomposition`` (per multiplet, ``(signature, count)`` pairs from the traces alone; empty when the multiplet is not adapted), per orbital ``signatures`` (the generator signs, ``None`` when the orbital is not an eigenvector of every generator within 1e-6) and ``labels`` (the irrep name, or the dimension and class characters of the multiplet), ``irrep_names`` (by signature bits, bit ``j`` set meaning generator ``j`` has the sign ``-1``), ``violation`` and ``reason`` (a string for a molecule whose symmetry operations are not a group at the orbital tolerance, else ``None``). Data only: no selection or pool reads it."""
    @property
    def crystal_point_symmetry(self) -> tuple[list[str], list[list[tuple[float, float]]]] | None: ...
    @property
    def one_body(self) -> NDArray[np.complex128] | NDArray[np.complex64]: ...
    @property
    def two_body(self) -> NDArray[np.complex128] | NDArray[np.complex64]:
        """The dense ``(n, n, n, n)`` tensor; ``NotImplementedError`` on a double-factorized model."""
    @property
    def two_body_report(self) -> dict[str, Any]:
        """``{"representation"}`` and, double-factorized, ``truncation_ha``, ``leaves``, ``candidates``, ``eigenpairs``, ``kept``, ``stored_numbers``, ``error_bound_ha`` (a bound on the change of any energy); a model that drops a pair with weight adds ``truncation_gap`` (the smallest relative magnitude gap between a kept and a dropped eigenvalue of a Cholesky leaf) and ``truncation_gap_leaf``, and once an analytic force has run on it ``crossing_leaf`` (the leaf of ``truncation_gap``), ``crossing_gap``, ``crossing_rate_per_bohr`` (``|d gap / dx|`` at fixed orbital coefficients) and ``crossing_distance_bohr`` (``gap / rate``, ``inf`` for a rate of zero), a report only; a force refuses a relative gap below ``molecular::cholesky_force::MIN_TRUNCATION_GAP``."""
    @property
    def orbital_rotation(self) -> NDArray[np.complex128] | None: ...
    @property
    def selection_occupations(self) -> NDArray[np.float64] | None: ...
    @property
    def mp2_correlation_energy(self) -> float | None: ...
    def mp2(self) -> dict: ...
    @property
    def context(self) -> Context: ...
    @property
    def orbital_indices(self) -> list[int]: ...
    @property
    def frozen_indices(self) -> list[int]: ...
    @property
    def n_spatial_orbitals(self) -> int: ...
    @property
    def num_particles(self) -> list[int]: ...
    @property
    def constant_energy(self) -> float: ...
    @property
    def spinor(self) -> bool: ...
    @property
    def time_reversal(self) -> bool: ...
    def reduce(self, frozen: Sequence[int], active: Sequence[int]) -> MolecularModel: ...
    @property
    def unframed_levels(self) -> list[tuple[float, int]]:
        """``(energy in Hartree, degeneracy)`` of the levels of a crystal's model whose orbitals keep the eigensolver's frame."""
    def double_factorized(self, truncation: float) -> MolecularModel:
        """The model with its two-body part double factorized at ``truncation`` Hartree, from the Cholesky factors of its own real tensor."""
    def active_space(self, specification: str) -> MolecularModel:
        """The model restricted to the active space (the JSON of the ``active_space`` option) chosen
        among its own orbitals, the frozen core folded in; a selection that needs a reference raises."""
    def fermion_terms(self) -> list[tuple[list[tuple[int, bool]], float, float]]: ...
    def operator(self, mapping: str = "jordan_wigner") -> PauliOperator: ...
    def problem(self, *, mapping: str = "jordan_wigner", sector: bool = True, symmetry_sector: bool = False, dense: bool = False, include_singles: bool = True, sparse: bool = False, pool: str = "fermionic", precision: str = "float64", taper: bool = False, register_free: bool = False, measurement: str = "qwc", bloch_momentum: tuple[Sequence[int], Sequence[Sequence[int]]] | None = None, whole_pool: str | None = None) -> QuantumProblem: ...
    def reference_state(self, mapping: str = "jordan_wigner") -> NDArray[np.complex128]: ...
    def save(self, path: str, *, mapping: str = "jordan_wigner") -> None: ...
    def save_parquet(self, path: str, *, mapping: str = "jordan_wigner", compression: str = "zstd") -> None: ...


class PeriodicSymmetry:
    @property
    def n_operations(self) -> int: ...


class PeriodicProblem:
    @property
    def precision(self) -> str: ...
    @property
    def spinor(self) -> bool: ...
    @property
    def context(self) -> Context: ...
    @property
    def functional(self) -> str: ...
    @property
    def spins(self) -> int: ...
    @property
    def n_orbitals(self) -> int: ...
    @property
    def grid(self) -> SpatialGrid: ...
    @property
    def electrons(self) -> float: ...
    @property
    def atoms(self) -> tuple[list[str], NDArray[np.float64]] | None: ...
    @property
    def kpoints(self) -> list[list[float]] | None: ...
    @property
    def kpoints_fractional(self) -> list[list[float]] | None: ...
    @property
    def discretization(self) -> tuple[float, float] | None:
        """``(filter_cutoff, sigma)`` in Bohr^-1 and Bohr: the pins this setup holds."""
    @property
    def weights(self) -> list[float] | None: ...
    @property
    def symmetry(self) -> PeriodicSymmetry | None: ...
    @property
    def hubbard(self) -> list[tuple[int, str, int, float, float]] | None:
        """The DFT+U shells as ``(atom, symbol, l, U_Ha, J_Ha)``; ``None`` without a ``hubbard`` object."""
    def check_hubbard_u(self, spec: str) -> None:
        """Raise ``ValueError`` unless the ``hubbard_u`` option (JSON text) agrees with the DFT+U shells this crystal carries."""
    def save(self, path: str) -> None: ...
    def solve(self, *, max_iterations: int = 300, tolerance: float = 1e-7, density_tolerance: float = 1e-5, smearing: str = "fermi-dirac", width_ha: float = ..., mixing: float = .25, history: int = 7, exxdiv_treatment: str = "none", algorithm: str = "diis", spin_mixing: float | None = None, eigensolver: str = "davidson", switch_tolerance: float = 1e-2, checkpoint: str | None = None, checkpoint_every: int | None = None, resume: str | None = None, save_state: str | None = None, load_state: str | None = None) -> PeriodicResult:
        """Solves the SCF, or with ``load_state`` reads the converged state a run wrote with ``save_state`` (the SCF is not run); the file is refused by name if it belongs to another crystal, PAW dataset, functional, precision or physical option set, fails its checksum, or is of another format version."""

class HubbardResponse:
    @property
    def u_matrix(self) -> NDArray[np.float64]: ...
    @property
    def u_charge(self) -> NDArray[np.float64]: ...
    @property
    def u_cross(self) -> NDArray[np.float64] | None: ...
    @property
    def j_response(self) -> list[float] | None: ...
    @property
    def chi0(self) -> NDArray[np.float64]: ...
    @property
    def chi(self) -> NDArray[np.float64]: ...
    @property
    def alphas(self) -> list[float]: ...
    @property
    def shells(self) -> int: ...
    @property
    def channels(self) -> int: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def self_consistent(self) -> bool: ...
    @property
    def nonlinearity(self) -> float | None: ...
    @property
    def asymmetry(self) -> float: ...
    @property
    def floor(self) -> float: ...
    @property
    def condition_chi0(self) -> float: ...
    @property
    def condition_chi(self) -> float: ...
    @property
    def condition(self) -> float: ...
    @property
    def energy_unit(self) -> str: ...
    def hubbard_u(self, *, form: str = "dudarev", kernel: str = "spin-summed", j: float | None = None, tolerance: float = 0.5) -> dict[str, dict[str, Any]]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def to_json(self) -> str: ...
    def keys(self) -> list[str]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __contains__(self, key: str) -> bool: ...
    def __getitem__(self, key: str) -> Any: ...

class DistributedProblem:
    """A crystal split over the ranks of a group: this rank's share of the k-points. It offers the self-consistent field, its energies, the forces and the stress; any other name raises ``NotImplementedError``."""
    @property
    def functional(self) -> str: ...
    @property
    def precision(self) -> str: ...
    @property
    def n_orbitals(self) -> int: ...
    @property
    def orbital_groups(self) -> list[tuple[int, int]]: ...
    def solve(self, *, max_iterations: int = 300, tolerance: float = 1e-7, density_tolerance: float = 1e-5, smearing: str = "fermi-dirac", width_ha: float = ..., mixing: float = 0.25, history: int = 7, exxdiv_treatment: str = "none", algorithm: str = "diis", spin_mixing: float | None = None, eigensolver: str = "davidson", switch_tolerance: float = 1e-2, checkpoint: str | None = None, checkpoint_every: int | None = None, resume: str | None = None) -> DistributedResult: ...

class PlaneWaveLevels:
    """The levels of a plane-wave solve as the ASE getters serve them, in the precision of the solve (a float32 solve answers float32 arrays), laid out ``(spins, k-points, bands)`` as an orbital crystal's snapshot. A mesh reduced by operations that exchange the two spin channels refuses the readouts of one channel (``eigenvalues``, ``occupations``, ``spectrum`` with ``per_spin``) with ``NotImplementedError``; an index out of range raises ``IndexError``."""
    def eigenvalues(self, kpt: int = 0, spin: int = 0) -> NDArray[np.floating]:
        """The levels (eV) of ``spin`` at the ``kpt``-th k point, ascending."""
    def occupations(self, kpt: int = 0, spin: int = 0) -> NDArray[np.floating]:
        """The occupations of ``spin`` at the ``kpt``-th k point, the level degeneracy included (two for a filled level of a run without spin, one for a collinear or spinor run)."""
    def fermi_level(self) -> float:
        """The Fermi level (eV)."""
    def ibz_k_points(self) -> NDArray[np.floating]:
        """The k points of the solve (fractional, ``(k-points, 3)``)."""
    def spectrum(self, per_spin: str | None = None) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """``(eigenvalues, weights)``: the levels (Hartree, ``(spins, k-points, bands)``) and the k-point weights (adding up to 1); ``per_spin`` names a readout that follows one spin channel."""

class DistributedResult:
    """The state of a split crystal: the numbers every rank holds alike (equal to one process bit for bit), the forces and the stress."""
    @property
    def electron_counts(self) -> tuple[float, float]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def n_iterations(self) -> int: ...
    @property
    def spin_orbit_energy(self) -> float | None: ...
    @property
    def hubbard_energy(self) -> None: ...
    @property
    def exxdiv_treatment(self) -> str: ...
    def forces(self) -> NDArray[np.float64]: ...
    def stress(self) -> dict[str, Any]: ...
    def snapshot(self, *, include_matrices: bool = True) -> dict[str, Any]:
        """The replicated numbers of the run; ``include_matrices=True`` raises (a rank holds its own share of the matrices)."""

class PeriodicResult:
    def solvation(self, *, atomic_units: bool = False) -> dict[str, Any] | None:
        """The implicit-solvent terms of the SCF in the user's units (eV, Angstrom^2; Hartree and Bohr^2 with ``atomic_units``), or ``None`` for a crystal with no solvent."""
    @property
    def electron_counts(self) -> tuple[float, float]:
        """The electrons of each spin of this crystal from its occupations and k-point weights."""
    def dipole_moment(self, *, atomic_units: bool = False) -> None:
        """Raises ``NotImplementedError``: a crystal has no dipole moment (its polarization is ``get_polarization``)."""
    def observables(self, **options: Any) -> None:
        """Raises ``NotImplementedError``: a crystal has no sampled volumetric field (density, natural orbital, kinetic energy density, ELF); the options are the molecular reference's and are not read."""
    def forces(self) -> NDArray[np.float64] | NDArray[np.float32]:
        """The analytic force ``-dF/dtau`` of the converged crystal, ``(n_atoms, 3)``, Hartree/Bohr, in the crystal's precision. Raises ``NotImplementedError`` naming the cause for a crystal the engine does not differentiate."""
    def stress(self) -> dict[str, Any]:
        """The analytic stress at the crystal's pins: ``sigma`` (Hartree/Bohr^3, ``(g + g^T) / (2 Omega)``), ``gradient`` (``g_ab = dF/d eps_ab``, Hartree, symmetrized and averaged over the point group of the mesh) as ``(3, 3)`` arrays of the crystal's precision and ``volume`` (Bohr^3). Raises ``NotImplementedError`` naming the cause."""
    def hubbard_response(self, *, alphas: Sequence[float] | None = None, self_consistent: bool = False, damping: float = 0.5, max_iterations: int = 10, tolerance_ha: float | None = None, kernel: str = "spin-summed", spread_tolerance_ha: float | None = None, energy_scale: float = 1.0, unit: str = "Ha") -> HubbardResponse: ...
    def wannier(self, request_json: str, *, max_iterations: int = 2000, tolerance: float = 1e-10, step: float = .5) -> WannierResult:
        """Localized Wannier functions of the converged crystal (``periodic::wannier::setup::Wannier::build``). ``request_json`` holds ``size``, ``trials``, ``n_functions``, ``windows`` (Hartree), ``bands``, ``localization`` (``"spread"`` or ``"populations"``), ``populations`` (``"mulliken"`` or ``"lowdin"``) and ``exponent`` (2 or 4); any other key raises ``ValueError`` (the atom centers and PAW channels are the setup's). The minimization stops when the gradient norm is below 1e-6 and the last step changed the objective by less than ``tolerance``; a saddle check (a small rotation and a new descent, up to three successive escapes) must then confirm the point, or ``converged`` is false. ``step`` scales the first trial step of each line search."""
    def berry_phase(self, direction: int, size: Sequence[int], *, bands: tuple[int, int] | None = None) -> dict[str, Any]:
        """Berry phases and Wilson loops of the strings along ``G_direction`` of the Gamma-anchored mesh ``size`` (``periodic::berry::strings``). ``bands`` is ``None`` (an insulator's occupied bands, per spin channel) or a half-open ``(lo, hi)``. Keys: ``direction``, ``size``, ``transverse_axes``, ``bands`` (per channel), ``starts`` ``(n1, n2, 3)`` fractional, ``phases`` ``(channels, n1, n2)`` radians, ``mean`` and ``spread`` per channel, ``centers`` and ``connection`` (one ``(n1, n2, n_bands)`` array per channel: Wannier charge centers, fractional in [0, 1), and the parallel-transport Berry connection, Bohr), ``minimum_singular_value``. Raises ``NotImplementedError`` without a native setup, ``ValueError`` for a metal or a band group that is not isolated."""
    def berry_curvature(self, normal: int, size: Sequence[int], *, offset: float = 0.0, bands: tuple[int, int] | None = None) -> dict[str, Any]:
        """The Berry curvature of the plane normal to ``G_normal`` on the in-plane entries ``(n_a, n_b)`` of the mesh ``size`` ``(n1, n2, n3)`` (``a, b`` the cyclic in-plane directions; the entry along the normal is not used), at the fractional ``offset`` along the normal (``periodic::berry::curvature``). Keys: ``normal``, ``axes``, ``size``, ``offset``, ``orientation`` (unit ``G_a x G_b``), ``flux`` ``(channels, n_a, n_b)`` radians, ``curvature`` (same shape, Bohr^2), ``centers`` ``(n_a, n_b, 3)`` fractional, ``bands``, ``chern`` (per channel), ``chern_total``, ``max_flux``, ``minimum_singular_value``."""
    def wannier_flow(self, normal: int, direction: int, size: Sequence[int], *, offset: float = 0.0, bands: tuple[int, int] | None = None) -> dict[str, Any]:
        """The Wannier-center flow of the plane normal to ``G_normal`` at the fractional ``offset``, with strings of ``size[direction]`` points along ``G_direction`` and ``size[transverse]`` first transverse intervals per period, bisected where a center moves by more than a quarter of the largest gap (``periodic::berry::flow``). A time-reversal-invariant plane (offset 0 or 1/2 of a time-reversal-invariant crystal, occupied bands) is flown over ``k_perp`` in [0, 1/2] and gives its Z2 index; any other plane over the whole period and gives the Chern number as the winding. Keys: ``normal``, ``direction``, ``transverse``, ``offset``, ``length``, ``k_perp`` ``(samples,)``, ``centers`` ``(samples, bands)`` fractional in [0, 1), ``half``, ``winding`` (``None`` for a half flow), ``z2``, ``crossings``, ``lines`` and ``gaps`` ``(samples,)`` (the largest-gap midpoint and size; ``None`` for a whole-period flow), ``spin_degenerate``, ``bands``, ``minimum_singular_value``, ``strings`` (strings computed). Raises ``ValueError`` for a metal, a flow that still moves too far after six halvings, or a plane that is not time-reversal invariant where it has to be, ``NotImplementedError`` for a collinear spin-polarized crystal."""
    def z2_invariant(self, size: Sequence[int], *, method: str = "flow") -> dict[str, Any]:
        """The Z2 indices ``(nu_0; nu_1 nu_2 nu_3)`` of the occupied bands of a time-reversal-invariant insulator. ``method="flow"`` takes the parity of the center crossings on the six planes ``k_c`` in {0, 1/2} (``periodic::berry::flow``; ``nu_0`` must agree for the three ``c``); ``method="parity"`` the Fu-Kane product of the inversion eigenvalues at the eight time-reversal-invariant points (``periodic::berry::parity``; needs an inversion center). Keys: ``size``, ``method``, ``strong``, ``weak`` ``(3,)``, ``planes`` (``{(c, half): z2}``), ``flows`` (the six ``wannier_flow`` records, ``c`` major, empty for ``parity``) and ``parity`` (``None`` for ``flow``; else ``center`` (fractional inversion center), ``spin_degenerate`` and ``trims``: per TRIM ``index``, ``occupied``, ``minus``, ``delta``, ``residual``, ``energies`` (Hartree) and ``parities`` of the occupied and the lowest empty levels). Raises ``ValueError`` for a metal, an unknown method or a crystal without the symmetry, ``NotImplementedError`` for a collinear spin-polarized or a magnetic spinor crystal (neither is time-reversal invariant)."""
    def polarization(self, size: Sequence[int]) -> dict[str, Any]:
        """The Berry-phase polarization of an insulator from strings cut from the mesh ``size`` (``periodic::berry::polarization``), e/Bohr^2. Keys: ``size``, ``degeneracy``, ``quantum`` (``g``), ``phases`` ``(channels, 3)``, ``spread`` ``(3,)``, ``electronic``, ``ionic``, ``raw``, ``fractional`` (coordinates in quanta), ``vector``, ``electronic_vector``, ``ionic_vector`` (Cartesian), ``quanta`` ``(3, 3)`` rows, ``volume`` (Bohr^3), ``minimum_singular_value``, ``warnings`` (a message per direction whose string phases spread by more than ``polarization::SPREAD_WARNING``)."""
    def anomalous_hall(self, size: Sequence[int]) -> dict[str, Any]:
        """The Hall conductivity on the mesh ``size`` (``periodic::berry::hall``). Keys: ``size``, ``chern`` (``[c][channel]``), ``total`` ``(3,)``, ``vector`` (``K``, 1/Bohr), ``sigma`` ``(3, 3)`` in e^2/(hbar Bohr), ``max_flux``, ``minimum_singular_value`` (NaN for a metal), ``metallic``, ``numbers`` (the filling-weighted plane numbers ``nu_c``, electrons per band included), ``layers`` (``[c][channel][layer]``), ``sigma_coarse`` (a metal's value on the stride-2 sub-mesh, or ``None``), ``cap`` (bands linked per point), ``merged`` (plaquettes where a band crossing or an aliased node merged two groups) of ``plaquettes``, ``fermi`` (Hartree: a metal's Fermi level re-solved on the Berry mesh with the converged smearing), ``scf_electron_error`` (electrons the SCF level would put in the cell on the Berry mesh, minus the cell's), ``warnings`` (no stride-2 estimate below an even 8 per direction, a poor estimate, more than 25% merged plaquettes). An insulator gives its quantized conductivity from the Chern numbers, a metal the intrinsic Fermi-sea term of the occupation-weighted lattice field (``periodic::berry::weighted``)."""
    def born_charges(self, size: Sequence[int], displacement: float = 0.01, richardson: bool = False, impose_rule: bool = False, atomic_units: bool = False) -> dict[str, Any]:
        """Born effective charges from central finite differences of the Berry-phase polarization (``periodic::berry::perturbation::born_effective_charges``), e."""
    def piezoelectric(self, size: Sequence[int], strain: float = 0.005, displacement: float = 0.01, richardson: bool = False, impose_rule: bool = False, relaxed_ions: bool = False, atomic_units: bool = False, dispersion_xc: str | None = None) -> dict[str, Any]:
        """Clamped- or relaxed-ion proper piezoelectric tensor (``periodic::berry::perturbation::piezoelectric_tensor``), e/Bohr^2."""
    @property
    def n_iterations(self) -> int: ...
    @property
    def exxdiv_treatment(self) -> str: ...
    @property
    def spin_orbit_energy(self) -> float | None: ...
    @property
    def hubbard_energy(self) -> float | None:
        """``E_U`` in Hartree, already inside the energy; ``None`` without a ``hubbard`` object."""
    @property
    def sphere_linearization(self) -> str | None:
        """What of the PAW spheres' one-center Hartree and exchange-correlation stays at the datasets' linearization at the reference atom, and why (a meta-GGA, a hybrid or nonlocal correlation keeps the linear exchange-correlation; a plane-wave crystal whose dataset has a projector overlap matrix of condition number above 1000, such as bcc iron, keeps both terms linear); ``None`` when both are exact."""
    @property
    def converged(self) -> bool: ...
    def require_spin_summed(self, what: str | None = None) -> None:
        """Raises ``NotImplementedError`` naming ``what`` (a readout that follows one spin channel; ``None`` is a spin-summed readout, always served) when the crystal's operations exchange the two channels: its k points are then representatives whose weights are valid for spin-summed quantities only."""
    def snapshot(self, *, include_matrices: bool = True) -> dict: ...
    def bands(self, metadata_json: str, arrays: dict[str, NDArray]) -> dict: ...
    def bands_at(self, fractional_k: Sequence[Sequence[float]]) -> dict[str, Any]: ...
    def tetrahedron_dos(self, size: Sequence[int], *, gamma: bool = True, axis: NDArray[np.float64] | None = None, npoints: int = 2001, margin_ev: float = 0.5, projected: bool = False, irreducible: bool = False) -> dict[str, Any]:
        """The linear-tetrahedron density of states on the Gamma-centered ``size`` mesh, diagonalized at every point or, with ``irreducible``, at one point of each star of the operations the setup kept and unfolded (a hybrid, spinor or operation-free crystal raises ``NotImplementedError`` by name; the density then differs from the whole mesh by the round-off of the independent diagonalizations):``axis`` (eV; given, or ``npoints`` over the bands widened by ``margin_ev``), ``dos`` (states per eV per cell, spin summed), ``integrated`` (states per cell), ``projected`` ``(axis, shells)`` per eV with ``groups``, the ``(atom, l)`` of each column (with ``projected=True``), ``representatives`` (k-points diagonalized, once per spin), ``points`` (the whole mesh) and ``operations``. A mesh that is not Gamma-centered raises."""
    def band_irreps(self, k_index: int = 0, *, spin: int = 0, degeneracy_tol: float = 1e-5) -> dict[str, Any]: ...
    def band_irreps_at(self, fractional_k: Sequence[float], *, spin: int = 0, degeneracy_tol: float = 1e-5) -> dict[str, Any]: ...
    def band_path_irreps(self, fractional_k: Sequence[Sequence[float]], *, spin: int = 0, degeneracy_tol: float = 1e-5) -> list[dict[str, Any]]: ...
    def dipole_selection(self, k_index: int = 0, *, spin: int = 0, degeneracy_tol: float = 1e-5) -> dict[str, Any]: ...
    def dipole_selection_at(self, fractional_k: Sequence[float], *, spin: int = 0, degeneracy_tol: float = 1e-5) -> dict[str, Any]: ...
    def dos(self, energies_ha: NDArray[np.float64], *, width_ha: float, projected: bool = False) -> NDArray[np.float64]: ...
    def projectability(self, trials: NDArray[np.complex128]) -> dict: ...
    def partial_charges(self, method: str = "bader", *, numbers: Sequence[int] | None = None, positions: Sequence[Sequence[float]] | None = None, valence_charges: Sequence[float] | None = None, interpolate: bool = True) -> dict[str, Any]: ...
    def hirshfeld_volume_ratios(self, *, numbers: Sequence[int] | None = None, positions: Sequence[Sequence[float]] | None = None, valence_charges: Sequence[float] | None = None) -> NDArray[np.float64]: ...
    def magnetic_moments(self, *, numbers: Sequence[int] | None = None, positions: Sequence[Sequence[float]] | None = None, valence_charges: Sequence[float] | None = None) -> NDArray[np.float64]: ...

class WannierResult:
    @property
    def n_spins(self) -> int: ...
    def snapshot(self, *, spin: int = 0) -> dict:
        """One spin channel: ``centers`` (Bohr), ``spreads`` (Bohr^2), the spread components, ``converged``, ``history``, ``unitary``, ``kpoints``, ``lattice_vectors``, ``hamiltonian_R`` (Hartree), ``positions_R`` (Bohr), ``position_asymmetry`` (Bohr), ``cell_bohr``, ``fermi_ha`` (Hartree), ``localization``, ``populations``, ``exponent``, ``labels``, ``trial_weights`` ``(n_functions, n_trials)`` (``|<w_n|g_m>|^2``), ``bands``, ``size``."""
    def downfold(
        self,
        functions: Sequence[tuple[int, tuple[int, int, int]]] | None = None,
        num_particles: tuple[int, int] | None = None,
        *,
        screening: str | None = None,
        screening_cutoff: float | None = None,
        screening_bands: int | None = None,
        coulomb: str = "supercell",
    ) -> Downfolded: ...
    def interpolate(self, fractional_kpoints: NDArray[np.float64], *, spin: int = 0, eigenvectors: bool = False) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.complex128]]: ...
    def anomalous_hall(self, size: Sequence[int], *, refine: bool = True) -> dict[str, Any]: ...

class Downfolded:
    """The many-body problem of a Wannier fragment, Hartree, one block per spin channel."""

    @property
    def functions(self) -> list[tuple[int, tuple[int, int, int]]]: ...
    @property
    def spins(self) -> int: ...
    @property
    def spinor(self) -> bool: ...
    @property
    def n_spatial_orbitals(self) -> int: ...
    @property
    def spatial_orbitals(self) -> int: ...
    @property
    def electrons(self) -> int: ...
    @property
    def num_particles(self) -> tuple[int, int]: ...
    @property
    def dielectric_head(self) -> float | None: ...
    @property
    def screening(self) -> str | None: ...
    @property
    def q_reduction(self) -> dict[str, Any] | None: ...
    @property
    def coulomb(self) -> str: ...
    @property
    def radius(self) -> float: ...
    @property
    def warnings(self) -> list[str]: ...
    @property
    def kohn_sham(self) -> NDArray[np.complex128] | NDArray[np.complex64]: ...
    @property
    def density_matrix(self) -> NDArray[np.complex128] | NDArray[np.complex64]: ...
    @property
    def double_counting(self) -> NDArray[np.complex128] | NDArray[np.complex64]: ...
    @property
    def natural_occupations(self) -> NDArray[np.float64] | NDArray[np.float32]: ...
    @property
    def natural_rotation(self) -> NDArray[np.complex128] | NDArray[np.complex64]: ...
    def one_body(self, basis: str) -> NDArray[np.complex128] | NDArray[np.complex64]: ...
    def two_body(self, basis: str) -> NDArray[np.complex128] | NDArray[np.complex64]: ...

def crystal_symmetry(
    geometry: Geometry,
    *,
    moments: NDArray[np.float64] | None = None,
    moment_vectors: NDArray[np.float64] | None = None,
    spinor: bool = False,
    functional: str = "lda",
    hubbard_u: str | None = None,
    mesh: tuple[Sequence[int], bool] | None = None,
    crystal: PeriodicProblem | None = None,
    context: Context | None = None,
) -> dict[str, Any]:
    """The space group of ``geometry`` and the operations the setup keeps of it: ``number``, ``international``, ``point_group``, ``rotations``, ``translations``, ``n_operations``, ``n_pure_translations``, ``tolerance``, ``moment_tolerance``, ``magnetism``, ``n_unitary`` and ``n_anti_unitary``. A collinear magnet keeps the operations that exchange the two spin channels when ``functional`` (and ``hubbard_u``, a DFT+U run if given) can average with the exchange and they reduce the ``(size, gamma)`` ``mesh``; without a mesh none does. The calculation's ``crystal``, once it has one, says what it averages with and replaces that rule. The real-space grid, unknown before a run, filters nothing. A ``mesh`` with more than one point along an axis the geometry is not periodic along counts as no mesh (the view does not raise)."""

def symmetry_log_fields(
    geometry: Geometry,
    raw: dict[str, Any],
    problem: QuantumProblem | None,
    crystal: PeriodicProblem | DistributedProblem | None,
    *,
    method: str,
    moments: NDArray[np.float64] | None = None,
    moment_vectors: NDArray[np.float64] | None = None,
    unrestricted: bool = False,
    spin_orbit: bool = False,
    context: Context | None = None,
) -> dict[str, str]:
    """``[SYMMETRY]``: the point or space group of ``geometry``, its magnetic group and the
    spin-orbit double group; the spin state is read from the result's record ``raw``, the
    ``problem``'s particle numbers and the initial moments, and the k mesh is reported from what
    the ``crystal``'s setup did (the points it lists against the whole mesh, whether time
    reversal alone halved it, the operations it kept)."""

class SymmetryConstraint:
    """An ASE constraint (duck-typed: ASE only calls its methods) that keeps a structure in its
    symmetry group: the point group of a molecule (no periodic axis) or the detected space group of
    a crystal (the setup's detection, tolerances and moment filter, so a magnetic crystal keeps
    the magnetic group). The group is found once, here, and held. Attach
    it with ``atoms.set_constraint(...)``. The ``adjust_*`` hooks change the ``(n, 3)`` array ASE
    hands them in place (ASE's protocol, the one binding that does): the result is computed as a new
    array and assigned with NumPy's own ``array[:] = new``, never written from Rust, after checking
    that ``atoms.positions`` still hold the group. Positions and cells are in Angstrom; the vectors
    share any one unit.

    It sees the geometry, never the grid. The projection is the orthogonal projector onto the
    symmetric displacements, so a projected force is the exact gradient of the energy restricted
    to them, whatever the grid carries; a Cartesian grid carries only the operations that permute
    and flip its axes, and what it does not carry leaves a symmetry-breaking part in the raw force
    (as does a state that breaks the group), which the constraint discards."""

    def __init__(
        self,
        geometry: Geometry,
        *,
        moments: NDArray[np.float64] | None = None,
        moment_vectors: NDArray[np.float64] | None = None,
        spinor: bool | None = None,
        context: Context | None = None,
    ) -> None:
        """Raises ``NotImplementedError`` when the group is the identity alone ("no symmetry to
        keep"), when a molecule has an initial moment (a molecule's operations are not filtered by
        its moments), when a crystal has an initial moment and ``spinor`` is not given (whether the
        calculation has spin-orbit coupling picks the collinear or the axial magnetic group), and
        when a moment off the z axis needs a spinor calculation."""
    @property
    def order(self) -> int:
        """The number of operations the projection averages over."""
    @property
    def label(self) -> str:
        """The group, named, with its order."""
    @property
    def discarded_force(self) -> float | None:
        """The largest per-atom norm of the force part the last ``adjust_forces`` discarded (the
        force's unit, eV/Angstrom for ASE), or ``None`` before the first one: near zero when the raw
        force already holds the group, the size of the symmetry-breaking part otherwise. A copy of
        the constraint is the constraint itself, so copies share it."""
    def adjust_positions(self, atoms: Any, new: NDArray[np.float64]) -> None:
        """``new`` becomes ``positions + P (new - positions)``, the step that keeps the group.
        Raises ``NotImplementedError`` when ``atoms`` no longer hold the group (naming the
        operation and the miss)."""
    def adjust_forces(self, atoms: Any, forces: NDArray[np.float64]) -> None:
        """``forces`` becomes ``(1/|G|) sum_R R^T F_{g_R(A)}``."""
    def adjust_momenta(self, atoms: Any, momenta: NDArray[np.float64]) -> None:
        """The same projection of the momenta."""
    def adjust_cell(self, atoms: Any, cell: Any) -> None:
        """Raises ``NotImplementedError`` when a crystal's ``cell`` (an ASE ``Cell``) differs from
        the one the group was found for; a molecule has no cell to keep."""
    def get_removed_dof(self, atoms: Any) -> int:
        """``3 n`` less the dimension of the symmetric displacements."""
    def copy(self) -> SymmetryConstraint: ...
    def __deepcopy__(self, memo: Any) -> SymmetryConstraint: ...
    def index_shuffle(self, atoms: Any, indices: Any) -> None:
        """Raises ``ValueError``: a selection of atoms is refused, not silently unconstrained."""
    def repeat(self, m: Any, n: int) -> None:
        """Raises ``NotImplementedError``."""

class FiniteSizeData:
    """What the finite-size corrections of a ``NAO`` crystal read (opaque)."""

def nao_finite_size(context: Context, data: FiniteSizeData, model: MolecularModel, scheme: str, rdm1: NDArray[np.complex64] | NDArray[np.complex128], rdm2: NDArray[np.complex64] | NDArray[np.complex128], n_cells: int, energy_per_cell: float, shells: int | None = None) -> dict[str, Any]:
    """The finite-size correction (``"mpc"``, ``"ccmh"``, ``"kzk"``) of a state of the model of a ``NAO`` crystal, from its spin-orbital density matrices; computed in the precision of the model, energies in Hartree."""
def supercell_finite_size(reference: MeanField, spinor: bool, scheme: str, rdm1: NDArray[np.complex64] | NDArray[np.complex128], rdm2: NDArray[np.complex64] | NDArray[np.complex128], n_cells: int, energy_per_cell: float, shells: int | None = None) -> dict[str, Any]:
    """The same on the integrals of a real-space supercell reference."""


def relativity_potential_derivatives(r: NDArray[np.float64], potential: NDArray[np.float64], atomic_number: float = 0.0) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def relativity_darwin_spin_orbit(r: NDArray[np.float64], potential: NDArray[np.float64], kappa: int, m: NDArray[np.float64], atomic_number: float = 0.0, c: float = ...) -> NDArray[np.float64]: ...
def relativity_hydrogenic_dirac_energy(atomic_number: float, n: int, kappa: int, c: float = ...) -> float: ...
def relativity_spin_orbit_radial(r: NDArray[np.float64], potential: NDArray[np.float64], atomic_number: float = 0.0, c: float = ..., mass_corrected: bool = True, energy: float = 0.0) -> NDArray[np.float64]: ...
def relativity_mass_factor(r: NDArray[np.float64], potential: NDArray[np.float64], energy: float, atomic_number: float = 0.0, c: float = ...) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def relativity_f_evaluate(r: NDArray[np.float64], potential: NDArray[np.float64], l: int, kappa: int, energy: float, atomic_number: float = 0.0, c: float = 137.035999177, treatment: str = "scalar") -> NDArray[np.float64]: ...
def uniform_grid(points: int, r_max: float) -> NDArray[np.float64]: ...
def relativity_j_average(values: dict[int, float], l: int) -> float: ...
def relativity_large_component(w: NDArray[np.float64], m: NDArray[np.float64]) -> NDArray[np.float64]: ...
def relativity_small_component(r: NDArray[np.float64], p: NDArray[np.float64], kappa: int, m: NDArray[np.float64], c: float = 137.035999177) -> NDArray[np.float64]: ...



class CSRMatrix:
    """The compressed-row matrix of an operator (``math::csr::ComplexCsr``)."""
    data: NDArray[np.complex128]
    indices: NDArray[np.int64]
    indptr: NDArray[np.int64]
    shape: tuple[int, int]
    nnz: int
    format: str
    dtype: Any
    T: CSRMatrix
    def conj(self) -> CSRMatrix: ...
    def conjugate(self) -> CSRMatrix: ...
    def transpose(self) -> CSRMatrix: ...
    def toarray(self) -> NDArray[np.complex128]: ...
    def __matmul__(self, other: NDArray[Any]) -> NDArray[np.complex128]: ...



def echo_peaks(energies: NDArray[np.float64], intensities: NDArray[np.float64], relative_threshold: float) -> NDArray[np.int64]:
    """The positive-energy local maxima at least ``relative_threshold`` times the largest positive-side value (``dynamics::echo_peaks``)."""
def qpe_readout(probabilities: NDArray[np.float64], evaluation: int, lo: float, hi: float) -> dict[str, Any]:
    """``{"phases", "energies", "peaks", "resolution"}`` of a QPE register, the peaks ordered as ``np.argsort(p)[::-1]`` (``dynamics::qpe_readout``)."""
def qpe_ground_overlap(exact: NDArray[np.float64], overlaps: NDArray[np.float64], hartree: bool) -> float:
    """The overlap in the ground eigenspace; ``exact`` in Hartree, or eV when ``hartree`` is false (``dynamics::qpe_ground_overlap``)."""
def qpe_collapsed_state(probabilities: NDArray[np.float64], amplitudes: NDArray[np.complex64] | NDArray[np.complex128], index: int | None = None) -> NDArray[np.complex64] | NDArray[np.complex128]:
    """Normalized system-register state for QPE evaluation bin ``index`` (default: argmax)."""
def qpe_exact_comparison(exact_energies: NDArray[np.float64], energy: float) -> tuple[float, float]:
    """``(exact_ground_energy, reading_error)`` from ``exact_energies``."""
def energy_level_differences(energies: Sequence[float], from_unit: str | None = None, to_unit: str | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(excitation_energies, gaps)`` from a sequence of energy levels."""
def search_citations(method: str | None, schedule: str | None = None) -> list[str]:
    """The bibliography keys an architecture-search run cites (``mandacaru_engine::bibliography::search_citations``): for ``method`` one of ``"vasqa"``, ``"valsqa"``, ``"subspace-vasqa"`` or ``"subspace-valsqa"`` the ansatz, operator growth, Metropolis acceptance and annealing papers (the subspace objective and the learned ranker add their own), and ``Geman1984`` and ``Hajek1988`` when ``schedule`` is ``"logarithmic"``. Any other method (or ``None``) gives ``[]``; a ``schedule`` that is not ``"geometric"`` or ``"logarithmic"`` raises ``ValueError``."""
def validate_search(*, max_steps: int, max_length: int, move_weights: Sequence[float], temperatures: Sequence[float], schedule: str, length_penalty: float, proposal_temperature: float, position_temperature: float, proposal: str, warm_start: bool, replace_start: str, screen_insertions: int, record: bool, seed: int, replicas: int, replica_spacing: float, carry_hessian: bool, early_reject: bool, strip_zero_operators: bool, transfer_annealing: tuple[Sequence[float], str] | None, screen_hamiltonian_terms: int | None) -> None:
    """Refuse, at construction, the search controls the search would refuse when it runs (``SearchOptions::validate`` on the options ``QuantumProblem.search`` builds from the same keywords; the optimizer is left at its default): ``ValueError`` for a temperature, ``position_temperature`` (not positive and finite, or small enough for the weights of the first positions of a ``max_length`` sequence to underflow), schedule, proposal, replica or length-penalty value outside what the search accepts, ``TypeError`` for a ``bool`` or a non-number ``position_temperature``."""
def search_temperature(value: float | dict[str, Any] | None, unit: str, name: str) -> tuple[list[float], str]:
    """``(endpoints in Hartree, schedule name)`` of the option ``name`` (``"temperature"`` or ``"transfer_temperature"``) given in ``unit`` (``"eV"`` or ``"Ha"``). A number is a constant geometric temperature; a dict has exactly ``"initial"`` and ``"final"`` and an optional ``"schedule"`` (``"geometric"`` or ``"logarithmic"``). ``None`` is the default of ``temperature``: 0.1 to 0.001 eV, geometric, whatever ``unit`` is. A missing or stray key or an unknown schedule name raises ``ValueError``, a value that is not a number (a ``bool`` included) or a schedule that is not a string ``TypeError``; the range of the numbers is validated by ``validate_search``."""
def adaptive_exploration_step(enabled: bool, edit_distance: int, streak: int, boost: float) -> tuple[int, float]: ...
def scale_exploration_options(temperatures: Sequence[float], proposal_temperature: float, boost: float) -> tuple[list[float], float]: ...
def canonical_architecture(indices: Sequence[int], parameters: Sequence[float]) -> list[int]:
    """The operators of a product ansatz in canonical form, by one stack pass: an operator whose angle is at most 1e-14 in magnitude is skipped, an operator equal to the previous kept one adds its angle into it, and a merged angle that falls to at most 1e-14 removes it (so an identity between equal operators does not separate them) (``search::vasqa::canonical_architecture``). The lists pair one for one, else ``ValueError``."""
def state_norm(state: NDArray[np.complex64] | NDArray[np.complex128]) -> float:
    """``sqrt(<psi|psi>)`` of a stored state, summed in float64."""
def divide_state(state: NDArray[np.complex64] | NDArray[np.complex128], divisor: float) -> NDArray[np.complex64] | NDArray[np.complex128]:
    """``state / divisor`` by NumPy's complex quotient, in the state's own dtype (``numpy_rules::divide_by_real``)."""
def real_pauli_terms(n_qubits: int, terms: Sequence[tuple[str, float, float]]) -> tuple[list[tuple[str, float]], float]:
    """The real terms of a Hermitian Pauli sum and the sum of their magnitudes; raises ``ValueError`` for a bad label, a non-finite or non-Hermitian coefficient (``term_lists::real_pauli_terms``)."""
def qpe_memory_report(system: int, evaluation: int, available: int, dense: bool | None = None, precision: str = "float64") -> dict[str, Any]:
    """The sizes of a QPE simulation against ``available`` bytes (``dynamics::qpe_memory``; ``dense=None`` is ``system <= 12``): ``statevector``, ``working``, ``unitary``, ``dense``, ``total`` (the bytes a run claims), ``qubits`` (``system + evaluation``), ``fraction`` (``total / available``; ``None`` with no available memory) and ``gibibytes`` (the available memory)."""
def difference(a: float, b: float) -> float:
    """``a - b`` (``derived::difference``)."""
def at_most(value: float, limit: float) -> bool:
    """``value <= limit`` (``derived::at_most``)."""
def magnetic_numbers(l: int) -> list[int]:
    """The magnetic quantum numbers ``-l, ..., l`` of a shell (``derived::magnetic_numbers``)."""
def percent(fraction: float) -> float:
    """``100 * fraction`` (``derived::percent``)."""
def round_total(values: Sequence[float], digits: int) -> float:
    """The sum of ``values`` rounded to ``digits`` decimals as Python's ``round`` does (``derived::round_total``)."""
def spin_orbital_count(n_spatial: int) -> int:
    """``2 * n_spatial``: the spin-orbitals of ``n_spatial`` spatial orbitals."""
def register_qubits(mapping: str, modes: int) -> int:
    """The qubits ``modes`` spin-orbitals need under ``mapping``: ``modes``, two fewer for ``parity_reduced``; another name raises (``Encoding::register_qubits``)."""
def nao_wall_radii(onset: float, width: float) -> tuple[float, float, float]:
    """``(onset, width, onset + width)`` in Bohr of a confining wall of ``onset`` and ``width`` in Angstrom (``nao::wall_radii``)."""
def dunning_ladder(zeta: int, core_correlating: bool) -> dict[str, Any]:
    """The shell ladder of ``cc-pVXZ`` (``cc-pCVXZ`` with ``core_correlating``) for ``zeta = X`` in 2..6: ``core`` (the contraction of the core shell, capped at the engine's maximum), ``valence`` (contractions), ``polarization`` and ``polarization_h`` (``(l, count)`` shells on heavy atoms and on hydrogen) and ``tight`` (``basis::ladders::dunning``)."""
def pople_ladder(core: int, valence: Sequence[int], plus: int, stars: int, explicit: str | None = None) -> dict[str, Any]:
    """The shells of a Pople name (``basis::ladders::pople``) with ``core`` primitives in the core, the ``valence`` contractions, ``plus`` diffuse and ``stars`` polarization marks, or the parenthesized polarization ``explicit`` (``"2df,2p"``): ``polarization`` and ``polarization_h`` (``(l, count)``), ``diffuse`` and ``diffuse_h`` (angular momenta) and ``polarization_min_z`` (11 for 3-21G*, 3 otherwise). Raises ``ValueError`` for a spec it cannot read whole, a third group, or marks and parentheses together."""
def karlsruhe_ladder(key: str) -> dict[str, Any]:
    """The shells of ``def2-<key>`` (``key`` upper case; ``basis::ladders::karlsruhe``): ``core``, ``valence``, ``polarization``, ``polarization_h``, ``diffuse_present`` and ``diffuse_l_max``."""
def human_bytes(bytes: int) -> str:
    """``"512 B"``, ``"1.50 GiB"``: a byte count in the largest binary unit below 1024 (``derived::human_bytes``)."""
def device_force_cost(rotations: int, circuits: int, bases: int, shots: int) -> tuple[int, int, int]:
    """``(rdm_circuits, instances, total_shots)`` of a device force: ``1 + 2 rotations`` RDM circuits, ``circuits + rdm_circuits bases`` instances, ``instances shots`` shots (``execution::device_force_cost``)."""
def pack_jobs(loads: Sequence[int], limit: int | None = None) -> list[tuple[list[int], int]]:
    """The jobs of a submission: consecutive requests of ``loads[i]`` bases packed in order into jobs of at most ``limit`` bases (none, or zero, packs all in one), as ``(request indices, bases)`` (``execution::pack_jobs``)."""
def submission_key(n_qubits: int, occupied: Sequence[int], angles: Sequence[float], generators: Sequence[Sequence[tuple[str, float, float]]], labels: Sequence[str], limit: int | None, settings: Sequence[str]) -> str:
    """The identity of a submission to a device, 64 hex digits: its circuit (register, reference, angles rounded to twelve places, each generator's ``(label, real, imaginary)`` terms), Pauli strings, job limit and the device settings as written. The occupied qubits and the terms of a generator count in sorted order; a device keys its completed chunks with it, in memory only (``measurement::submission_key``)."""
def gate_tally(gates: Sequence[tuple[str, int, int]], skipped: Sequence[str], entanglers: Sequence[str] | None = None) -> tuple[int, int, int]:
    """``(entangling, single, total)`` counts of ``(name, qubits, count)`` gates: names in ``skipped`` are neither; with ``entanglers`` the entangling gates are those named, without any unskipped gate on two qubits (``execution::gate_tally``)."""
def reversed_wire(n_qubits: int, k: int) -> int:
    """The wire of qubit ``k`` in an SDK that numbers its wires from the other end, ``n_qubits - 1 - k``; an index past the register raises (``execution::reversed_wire``)."""
def equal_chunks(total: int, parts: int) -> list[tuple[int, int]]:
    """The ``[start, end)`` bounds of ``parts`` consecutive chunks of ``total // parts`` items each; no parts give none (``execution::equal_chunks``)."""
def readout_rotation(basis: str) -> list[tuple[str, int]]:
    """The gate stream ``(gate, qubit)`` that rotates each qubit into the eigenbasis of its letter in ``basis`` (``measurement::readout_rotation``)."""
def budget_overrun(owner: str, used: tuple[int, int], over: Sequence[tuple[str, int, int]]) -> str:
    """The refusal of a submission past the run budget (``measurement::budget_overrun``)."""
def shared_prefix(circuits: Sequence[tuple[Sequence[Any], Any]]) -> int:
    """How many leading generators, with their angles, every circuit ``(generators, angles)`` of a batch shares; zero when sharing saves nothing (``measurement::shared_prefix``)."""
def qpe_unitary(lo: float, hi: float) -> tuple[float, float]:
    """``(shift, time)`` of the QPE unitary of the window ``[lo, hi]``: ``(-lo, -2 pi / (hi - lo))`` (``dynamics::qpe_unitary``)."""
def qpe_layout(evaluation: int, system: int) -> tuple[int, list[int]]:
    """``(width, system wires)`` of a QPE circuit: the evaluation register first, the system register on the wires after it (``dynamics::qpe_layout``)."""
def state_qubits(amplitudes: int) -> int:
    """The qubits of a state vector of ``amplitudes`` entries, ``n`` for ``2^n``; another length raises (``dynamics::state_qubits``)."""
def sign_phase(sign: float, current: float = 0.0) -> float:
    """The global phase of a Pauli string of real sign ``sign``, optionally added to ``current`` (``dynamics::sign_phase``)."""
def fractional_coordinates(cell: NDArray[np.float64], positions: NDArray[np.float64], pbc: Sequence[bool], wrap: bool = True) -> NDArray[np.float64]:
    """The fractional coordinates of ``positions`` in ``cell`` (rows, the same length unit); the periodic ones wrapped into ``[0, 1)`` with ``wrap``. A cell with two zero vectors raises (``geometry::fractional_coordinates``)."""
def repeat_cell(numbers: Sequence[int], positions: NDArray[np.float64], cell: NDArray[np.float64], moments: Sequence[float], repeats: Sequence[int]) -> tuple[list[int], NDArray[np.float64], NDArray[np.float64], list[float]]:
    """``(numbers, positions, cell, moments)`` of the supercell of ``repeats`` cells along the cell vectors, the first repeat slowest (``geometry::repeat_cell``)."""
def ase_band_path(cell: NDArray[np.float64], pbc: Sequence[bool], npoints: int, path: str | None = None, points: Sequence[tuple[str, Sequence[float]]] | None = None) -> dict[str, Any]:
    """The band path (the lattice's default for ``None``) or the explicit ``points`` (``(label, fractional)``; no lattice convention is read) sampled with ``npoints`` fractional points shared by segment length: ``kpoints`` ``(n, 3)``, ``distances``, ``vertex_distances``, ``path`` (the labels joined for explicit points), ``labels``, ``special_points`` (every named point of the lattice, or the labeled explicit ones) and ``convention`` (``kpath::interpolate``). Named points on a lattice without a convention raise."""
def fourier_spectrum(signal: NDArray[np.complex128], dt: float, *, elastic: float = 0.0, window: str = "hann") -> dict[str, Any]:
    """Complete Fourier spectrum view (``energies``, ``amplitudes``, ``intensities``, ``times``, ``resolution``, ``nyquist``), float64 and complex128 for a float64 signal."""

def grid_step_max_norm(step: NDArray[np.float64]) -> float: ...
def crystal_grid_spacing(lattice: NDArray[np.float64], shape: Sequence[int]) -> float:
    """The coarsest grid step (Bohr) of a periodic grid of ``shape`` nodes over the lattice vectors held as the columns of the ``(3, 3)`` ``lattice``."""
def nao_crystal_polarization(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, functional: str = "lda", mesh: Sequence[int] = (2, 2, 2), berry_mesh: Sequence[int] | None = None, **kwargs: Any) -> dict[str, Any]: ...
def nao_crystal_born_charges(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, functional: str = "lda", mesh: Sequence[int] = (2, 2, 2), berry_mesh: Sequence[int] | None = None, displacement: float = 0.01, symmetry_reduce: bool = True, impose_asr: bool = False, **kwargs: Any) -> dict[str, Any]: ...
def nao_crystal_elastic(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, functional: str = "lda", mesh: Sequence[int] = (2, 2, 2), method: str = "stress_strain", convention: str = "lagrangian", strains: Sequence[float] = (0.005,), use_symmetry: bool = True, relax_ions: bool = False, force_tolerance: float = 1e-4, max_relax_steps: int = 30, **kwargs: Any) -> dict[str, Any]: ...
def nao_crystal_ir_raman(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, functional: str = "lda", mesh: Sequence[int] = (2, 2, 2), displacement: float = 0.01, berry_mesh: Sequence[int] | None = None, dielectric_kernel: str = "independent", dielectric_tda: bool = False, compute_raman: bool = True, nac: bool = False, q_direction: Sequence[float] = (0.0, 0.0, 1.0), impose_asr: bool = True, use_translational_invariance: bool = True, masses_amu: Sequence[float] | None = None, **kwargs: Any) -> dict[str, Any]: ...
def nao_crystal_phonon_dispersion(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, supercell: Sequence[int] = (3, 3, 1), supercell_kmesh: Sequence[int] = (1, 1, 1), displacement: float = 0.02, impose_asr: bool = True, q_points: Sequence[Sequence[float]] = (), masses_amu: Sequence[float] | None = None, **kwargs: Any) -> dict[str, Any]: ...
def nao_crystal_double_resonance_raman(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, supercell: Sequence[int] = (3, 3, 1), supercell_kmesh: Sequence[int] = (1, 1, 1), displacement: float = 0.02, coarse_kmesh: Sequence[int] = (6, 6, 1), dense_kmesh: Sequence[int] = (24, 24, 1), q_mesh: Sequence[int] = (12, 12, 1), laser_energies_ev: Sequence[float] = (2.33,), displacement_directions: Sequence[int] | None = None, **kwargs: Any) -> dict[str, Any]: ...
def apply_nac_spectroscopy(force_constants: Sequence[Sequence[float]], masses_amu: Sequence[float], born_charges: Sequence[Sequence[Sequence[float]]], dielectric_inf: Sequence[Sequence[float]], volume_bohr3: float, *, dalpha_dr_au: Sequence[Any] | None = None, q_direction: Sequence[float] | None = None) -> dict[str, Any]: ...
def broaden_vibrational_spectrum(positions_cm1: Sequence[float], intensities: Sequence[float], grid_cm1: Sequence[float], *, width_cm1: float = 15.0, broadening: str = "lorentzian", min_freq_cm1: float = 1.0) -> NDArray[np.float64]: ...
def nao_crystal_dfpt_phonons(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, q_mesh: Sequence[int] = (2, 2, 2), q_path: Sequence[Sequence[float]] = (), dfpt_tolerance: float = 1e-7, dfpt_max_iterations: int = 80, impose_asr: bool = True, masses_amu: Sequence[float] | None = None, compute_vdos: bool = True, vdos_q_mesh: Sequence[int] = (8, 8, 8), vdos_method: str = "gaussian", vdos_width_cm1: float = 10.0, vdos_n_points: int = 400, vdos_f_min_cm1: float = float("nan"), vdos_f_max_cm1: float = float("nan"), temperatures_k: Sequence[float] = (100.0, 300.0), **kwargs: Any) -> dict[str, Any]: ...
def nao_crystal_vdos(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, source: str = "dfpt", q_mesh: Sequence[int] = (2, 2, 2), supercell: Sequence[int] = (2, 2, 2), supercell_kmesh: Sequence[int] = (1, 1, 1), displacement: float = 0.02, vdos_q_mesh: Sequence[int] = (8, 8, 8), method: str = "gaussian", width_cm1: float = 10.0, n_points: int = 400, f_min_cm1: float = float("nan"), f_max_cm1: float = float("nan"), temperatures_k: Sequence[float] = (100.0, 300.0), impose_asr: bool = True, masses_amu: Sequence[float] | None = None, dfpt_tolerance: float = 1e-7, dfpt_max_iterations: int = 80, **kwargs: Any) -> dict[str, Any]: ...
def vdos_from_ifc(force_constants: dict[str, Any], *, q_mesh: Sequence[int] = (8, 8, 8), method: str = "gaussian", width_cm1: float = 10.0, n_points: int = 400, f_min_cm1: float = float("nan"), f_max_cm1: float = float("nan"), temperatures_k: Sequence[float] = (100.0, 300.0)) -> dict[str, Any]: ...
def ifc_dynamical_modes(force_constants: dict[str, Any], q_frac: Sequence[float]) -> dict[str, Any]: ...
def normal_mode_trajectory(periodic: bool, cell_bohr: Sequence[Sequence[float]], numbers: Sequence[int], positions_bohr: Sequence[Sequence[float]], mode_index: int, frequency_cm1: float, eigenvector_re: Sequence[float], *, eigenvector_im: Sequence[float] | None = None, masses_amu: Sequence[float] | None = None, q_frac: Sequence[float] = (0.0, 0.0, 0.0), amplitude_angstrom: float = 0.2, n_frames: int = 24, supercell: Sequence[int] = (1, 1, 1), initial_phase_rad: float = 0.0, precision: str = "float64") -> dict[str, Any]: ...
def normal_mode_static_vectors(periodic: bool, cell_bohr: Sequence[Sequence[float]], numbers: Sequence[int], positions_bohr: Sequence[Sequence[float]], mode_index: int, frequency_cm1: float, eigenvector_re: Sequence[float], *, eigenvector_im: Sequence[float] | None = None, masses_amu: Sequence[float] | None = None, q_frac: Sequence[float] = (0.0, 0.0, 0.0), amplitude_angstrom: float = 0.2, supercell: Sequence[int] = (1, 1, 1), phase_rad: float = 0.0, vector_scale: str = "displacement", precision: str = "float64") -> dict[str, Any]: ...
def nao_crystal_superconductivity(context: Context, numbers: Sequence[int], positions: Sequence[Sequence[float]], cell: Sequence[Sequence[float]], spec_json: str, *, q_mesh: Sequence[int] = (2, 2, 2), q_path: Sequence[Sequence[float]] = (), vdos_q_mesh: Sequence[int] = (8, 8, 8), vdos_method: str = "gaussian", vdos_width_cm1: float = 10.0, dfpt_tolerance: float = 1e-6, dfpt_max_iterations: int = 80, impose_asr: bool = True, masses_amu: Sequence[float] | None = None, elec_smearing_ev: float = 0.25, phonon_smearing_mev: float = 1.5, min_phonon_mev: float = 0.5, n_freq: int = 400, mu_star: float = 0.10, cutoff_factor: float = 10.0, max_matsubara: int = 512, eliashberg_tolerance: float = 1e-6, eliashberg_max_iterations: int = 300, n_temp_points: int = 12, compute_real_axis: bool = True, real_axis_points: int = 200, real_axis_broadening_mev: float = 0.02, fermi_velocity_ang_fs: float | None = None, fermi_bandwidth_ev: float | None = None, **kwargs: Any) -> dict[str, Any]: ...
def solve_eliashberg_a2f(frequencies_mev: Sequence[float], a2f: Sequence[float], *, dos_ef_per_spin_ev: float = 1.0, mu_star: float = 0.10, cutoff_factor: float = 10.0, max_matsubara: int = 512, tolerance: float = 1e-6, max_iterations: int = 300, n_temp_points: int = 12, compute_real_axis: bool = True, real_axis_points: int = 200, real_axis_broadening_mev: float = 0.02, debye_temperature_k: float | None = None, cell_volume_bohr3: float | None = None, fermi_velocity_ang_fs: float | None = None, fermi_bandwidth_ev: float | None = None, precision: str = "float64") -> dict[str, Any]: ...
def approximate_bcs_parameters(dos_ef_per_spin_ev: float, lambda_: float, mu_star: float, debye_temperature_k: float, *, cell_volume_bohr3: float | None = None, fermi_velocity_ang_fs: float | None = None, fermi_bandwidth_ev: float | None = None, precision: str = "float64") -> dict[str, Any]: ...




