from typing import Any, Callable, NotRequired, Sequence, TypedDict
import os
import numpy as np
from numpy.typing import NDArray

BOHR_TO_ANGSTROM: float
HARTREE_TO_EV: float
ANGSTROM_TO_BOHR: float
EV_TO_HARTREE: float
DEFAULT_CHOLESKY_TOLERANCE_EV: float
DEFAULT_ENERGY_SHIFT: float
MIN_ENERGY_SHIFT: float
CONFINEMENT_AMPLITUDE: float
CONFINEMENT_INNER_FRACTION: float
FILTER_NYQUIST_FRACTION: float
DEFAULT_RMS_RATIO: float
DEFAULT_SHELL_RATIO: float
DEFAULT_CUTOFF_NORM: float
MAX_CUTOFF_NORM: float
LINEAR_DEPENDENCE_TOL: float
RELOAD_LEVEL_TOLERANCE: float
FUNCTIONALS: list[str]

def num_threads() -> int: ...
def parse_method(xc: object = None, vdw: object = None) -> tuple[str | None, str | None]: ...
def method_table() -> list[dict[str, Any]]:
    """Every method and what it can do: ``name``, ``quantum``, ``forces``, ``periodic``, ``default_pool``, ``objective``, ``solver``, ``learned`` (``engine::methods``)."""

class Request:
    """The request of one ``Mandacaru`` calculation (``engine::request``): built from the constructor's options and their defaults, it resolves the method and refuses the options the method would ignore; its methods check the rest where the constructor applies them."""
    def __init__(self, options: dict[str, Any], defaults: dict[str, Any]) -> None: ...
    @property
    def method(self) -> str: ...
    @property
    def capability(self) -> dict[str, Any]: ...
    def execution(self, options: dict[str, Any], normalize: Callable[[object], str]) -> bool: ...
    def ansatz(self, mapping: object, pool: object, ansatz: object, sector: object, project_translation: object) -> tuple[str | None, dict[str, Any] | None]: ...
    def two_body(self, spec: object) -> tuple[str, float | None, float | None, float, float]: ...
    def optimizer(self, optimizer: object, precision: str, execute_circuits: bool, shots: float, convergence: dict[str, Any]) -> dict[str, Any]: ...
    def exchange_divergence(self, treatment: object, gygi_baldereschi: object, periodic_scf_options: object) -> str: ...
    @staticmethod
    def refuse_divergence_without_hybrid(treatment: str, functional: str, periodic: bool) -> None: ...
    def unavailable_levels(self, kpts: int, bands: int, xc: str | None) -> None: ...
    def refuse_finite_difference_forces(self, supplied: Sequence[str]) -> None:
        """Raises, before any run, when the crystal force of the HAO supercell (central differences of full calculations) cannot be taken: an architecture search, or a Hamiltonian supplied by an option named in ``supplied`` (``hamiltonian``, ``load_hamiltonian``, ``native_model``), is refused by name (``engine::session::periodic_quantum::refuse_finite_difference``)."""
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
    def charge(given: object) -> int: ...
    @staticmethod
    def checkpoint_every(every: object, checkpoint: object) -> int | None: ...
    @staticmethod
    def state_weights(num_states: object, weights: object) -> NDArray[np.float64]: ...

def capability_table() -> list[tuple[str, str, str, str, str]]: ...
def functional_table() -> list[dict[str, Any]]: ...
def dispersion_total(parts: Sequence[float], total: str, ts_energy_ha: float | None = None, system: str = "molecule") -> float: ...
def grid_blas_threads() -> int: ...
def worker_threads(workers: int) -> int: ...
def quotients(numerators: NDArray[np.float64], denominators: NDArray[np.float64]) -> NDArray[np.float64]: ...
def rounded_total(values: Sequence[float]) -> int: ...
def relativity_kappa_of(l: int, j: float) -> int: ...
def relativity_l_of(kappa: int) -> int: ...
def relativity_j_of(kappa: int) -> float: ...
def relativity_degeneracy(kappa: int) -> int: ...
def relativity_kappa_values(l: int) -> list[int]: ...
def relativity_spin_orbit_difference(values: dict[int, float], l: int) -> float: ...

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
                 units: str = "angstrom") -> None: ...
    @property
    def numbers(self) -> list[int]: ...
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

class Context:
    def periodic_paw_matrices(self, projections: NDArray[np.complex128], overlap: NDArray[np.float64] | NDArray[np.complex128], ionic: NDArray[np.float64] | NDArray[np.complex128], grid_overlap: NDArray[np.complex128], kinetic: NDArray[np.complex128], local: NDArray[np.complex128]) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]: ...
    def periodic_overlap(self, orbitals: NDArray[np.complex128], dv: float) -> NDArray[np.complex128]: ...
    def spin_orbit_angular(self, l: int, *, real: bool = False) -> NDArray[np.complex128]: ...
    def spin_orbit_pair(self, left: NDArray[np.complex128], right: NDArray[np.complex128], channels: list[tuple[int, bool, list[int], NDArray[np.complex128]]], *, hermitian: bool = False) -> NDArray[np.complex128]: ...
    def remove_force_translation(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_proposal(self, data: str, *, group_by: str = "molecule", fractions: Sequence[float] = ..., seed: int = 0, folds: int | None = None, gnn_epochs: int = 100, mixing: float = .3, temperature: float = 1., kinds: Sequence[str] = ...) -> str: ...
    def fit_edit_proposal(self, data: str, *, group_by: str = "molecule", l2: float = 1e-2, moves: Sequence[str] = ...) -> str: ...
    def active_space_dimension(self, qubits: int, num_particles: Sequence[int] | None = None) -> int: ...
    def expressibility_kl(self, fidelities: NDArray[np.float64], bins: int, dimension: int) -> float: ...
    def basis_size(self, geometry: Geometry, *, basis_spec: str = '{"name":"HAO"}') -> int: ...
    def spin_mixed(self, operator: PauliOperator, n_spatial_orbitals: int, num_particles: Sequence[int], *, mapping: str = "jordan_wigner") -> bool:
        """Whether ``operator`` conserves the electron count but not the alpha and beta counts separately (a spinor Hamiltonian, which ``quantum_problem`` builds as a spinor problem)."""
    def quantum_problem(self, operator: PauliOperator, n_spatial_orbitals: int, num_particles: Sequence[int], *, mapping: str = "jordan_wigner", sector: bool = True, include_singles: bool = True, sparse: bool = False, pool: str = "fermionic", precision: str = "float64", taper: bool = False, register_free: bool = False) -> QuantumProblem: ...
    def density_of_states(self, levels: NDArray[np.float64], weights: NDArray[np.float64], axis: NDArray[np.float64], *, width_ha: float = .01, degeneracy: float = 2.) -> NDArray[np.float64]: ...
    def radial_hartree(self, r: NDArray[np.float64], density: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def xc_points(self, functional: str, variables: NDArray[np.float64], *, relativistic: bool = False) -> NDArray[np.float64]: ...
    def hybrid_points(self, variables: NDArray[np.float64], *, omega: float = 0.11, exact_fraction: float = 0.25) -> NDArray[np.float64]: ...
    def nonlocal_correlation(self, grid: SpatialGrid, density: NDArray[np.float64], sigma: NDArray[np.float64], *, b: float = 11.95, c: float = 0.0093, q_min: float = 1e-4, q_cut: float = 0.5, nodes: int = 16, padding: int = 2) -> dict: ...
    def tkatchenko_scheffler(self, geometry: Geometry, functional: str, volume_ratios: NDArray[np.float64] | None = None, s_r: float | None = None, r_max_angstrom: float | None = None, l_decay_angstrom: float | None = None) -> dict[str, Any]: ...
    def read_snapshot(self, path: str, kind: str) -> Snapshot: ...
    def read_snapshot_header(self, path: str, kind: str) -> Snapshot: ...
    def parse_snapshot(self, text: str, kind: str) -> Snapshot: ...
    def read_parquet(self, path: str) -> ParquetTable: ...
    def read_parquet_metadata(self, path: str) -> ParquetFooter: ...
    def write_parquet(self, path: str, columns: dict[str, NDArray[np.float64] | list[str]], metadata: dict[str, str], compression: str = "zstd") -> None: ...
    def qwc_groups(self, labels: Sequence[str], weights: Sequence[float] | None = None) -> list[tuple[str, list[int]]]: ...
    def count_expectations(self, labels: Sequence[str], counts: Sequence[tuple[str, float]]) -> list[float]: ...
    def count_statistics(self, labels: Sequence[str], counts: Sequence[tuple[str, float]]) -> tuple[list[float], list[float]]:
        """``(values, standard errors)`` of ``labels`` read off bit-string counts, ``sqrt(max(1 - v^2, 0) / N)`` over ``N`` counted shots (``execution::count_statistics``)."""
    def qwc_hamiltonian(self, terms: Sequence[tuple[str, float, float]], drop_identity: bool = True, atol: float = 1e-12) -> tuple[list[tuple[str, list[tuple[str, float, float]]]], float]:
        """``(groups, identity)``: the qubit-wise-commuting groups ``[(basis, [(label, re, im)])]`` of the strings above ``atol`` and the identity coefficient (``execution::qwc_hamiltonian``)."""
    def basis_chunks(self, labels: Sequence[str], max_bases: int | None = None, weights: Sequence[float] | None = None) -> list[list[int]]:
        """Label positions of each submission of whole commuting bases, ``max_bases`` to a submission (``execution::basis_chunks``)."""
    def batch_size(self, requests: Sequence[Sequence[str]]) -> tuple[int, int]:
        """``(strings, bases)`` of a batch of measurement requests, one circuit each (``execution::batch_size``)."""
    def state_expectations(self, labels: Sequence[str], state: NDArray[np.complex128]) -> list[float]:
        """``<psi|P|psi>`` of each string on a whole-register state (``execution::state_expectations``)."""
    def compile_circuit(self, num_qubits: int, occupied: Sequence[int], generators: Sequence[Sequence[tuple[str, float, float]]], parameters: Sequence[float]) -> list[tuple[str, int, int | None, float | None]]: ...
    def measurement_cost(self, bases: int, *, max_bases_per_job: int | None = None, job_per_basis: bool = False, shots: int = 0, noise_factors: int = 1, randomizations: int = 1, shots_per_randomization: int = 0) -> tuple[int, int]:
        """``(jobs, shots)`` one measurement of ``bases`` qubit-wise-commuting bases costs (``execution::measurement_cost``)."""
    def run_ledger(self, *, jobs: int | None = None, total_shots: int | None = None) -> RunLedger: ...
    def write_field(self, path: str, data: NDArray[np.float64], origin: Sequence[float], step: Sequence[Sequence[float]], numbers: Sequence[int], positions: Sequence[Sequence[float]], *, format: str = "cube", charges: Sequence[float] | None = None, cell: Sequence[Sequence[float]] | None = None, periodic: bool = False, comment: str = "") -> None: ...
    def write_bands(self, path: str, energies: NDArray[np.float64], reciprocal_cell: Sequence[Sequence[float]], fermi_level: float, *, comment: str = "Mandacaru band energies") -> None: ...
    def read_bands(self, path: str) -> dict[str, Any]:
        """``{"energies", "reciprocal_cell", "fermi_level"}`` of a ``.bxsf`` file (``volumetric::read_bxsf``): the energies ``(bands, n1, n2, n3)`` on the periodic mesh, the closing planes dropped; the reciprocal vectors as rows, as written."""
    def __init__(self, threads: int | None = None, kpts: int = 1, bands: int = 1, memory_limit_bytes: int = 34359738368, disk_offload_bytes: int | None = None, scratch_dir: str | None = None, auto: bool = False) -> None: ...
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
    def load_hamiltonian(self, path: str, *, sector: bool = True, dense: bool = False, include_singles: bool = True, sparse: bool = False, precision: str = "float64") -> QuantumProblem: ...
    def periodic_problem(self, metadata_json: str, arrays: dict[str, NDArray], *, consume: bool = False) -> PeriodicProblem: ...
    def periodic_compensation_couplings(self, lattice: Sequence[Sequence[float]], centers: Sequence[Sequence[float]], charges: Sequence[float], radii: Sequence[float], channels: Sequence[tuple[int, int, int]], tables: Sequence[tuple[float, int, NDArray[np.float64], NDArray[np.float64]]] | None = None, sigma: float = ..., cutoff: float = ...) -> tuple[NDArray[np.complex128], NDArray[np.complex128], float]: ...
    def periodic_reciprocal_vectors(self, lattice_columns: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def _periodic_problem_from_request(self, request_json: str, dataset_paths: list[str]) -> PeriodicProblem: ...
    def load_crystal(self, path: str) -> PeriodicProblem: ...
    def kmesh(self, size: Sequence[int], *, gamma: bool = False, rotations: Sequence[Sequence[int]] = (), time_reversal: bool = True) -> dict: ...
    def fermi_distribution(self, eigenvalues: Sequence[Sequence[float]], weights: Sequence[float], electrons: float, *, method: str = "fermi-dirac", width_ha: float = ..., degeneracy: float = 2.) -> dict: ...
    def ewald(self, positions_bohr: NDArray[np.float64], charges: NDArray[np.float64], cell_bohr: NDArray[np.float64], *, accuracy: float = 1e-12, eta: float | None = None, points_bohr: NDArray[np.float64] | None = None, softening_bohr: float = 0.) -> dict: ...
    def wilson_loop(self, links: NDArray[np.complex128], *, tolerance: float = 1e-10) -> tuple[float, float]:
        """``(gamma, smallest)``: the Berry phase ``-sum arg det U`` on (-pi, pi] of a closed string of links ``(n_links, n, n)`` (each polar-unitarized) and their smallest singular value; a link below ``tolerance`` raises ``ValueError`` (``periodic::berry::links::string_phase``)."""
    def sample_basis(self, geometry: Geometry, coordinates: NDArray[np.float64], *, basis_spec: str = '{"name":"HAO"}') -> NDArray[np.float64]: ...
    def molecular_integrals(self, geometry: Geometry, *, basis_spec: str = '{"name":"HAO"}', spacing_bohr: float = ..., grid: SpatialGrid | None = None, kinetic: str = "spectral", cholesky_tolerance: float | None = None, precision: str = "float64") -> MolecularIntegrals: ...
    def paw_molecular_integrals(self, geometry: Geometry, grid: SpatialGrid, metadata: str, arrays: dict[str, np.ndarray], *, kinetic: str = "spectral", cholesky_tolerance: float = ..., precision: str = "float64", consume: bool = False) -> MolecularIntegrals: ...
    def solve_atom(self, atomic_number: int, *, points: int = 4000, r_max: float = 25., max_iterations: int = 200, tolerance: float = 1e-6, mixing: float = .3, configuration: Sequence[tuple[int, int, float]] | None = None, confinement: NDArray[np.float64] | None = None, functional: str = "lda", relativity: str = "none", polish: int = 12) -> dict: ...
    def relaxed_configuration(self, atomic_number: int, *, functional: str = "lda", relativity: str = "none", r_max: float = 25., points: int | None = None) -> list[tuple[int, int, float]]: ...
    def solve_radial(self, r: NDArray[np.float64], potential: NDArray[np.float64], l: int, n_nodes: int, *, relativity: str = "none", kappa: int | None = None, atomic_number: float = 0., energy_guess: float | None = None) -> tuple[NDArray[np.float64], float]: ...
    def lda_terms(self, density: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def confined_radial(self, n: int, l: int, charge: float, radius_bohr: float, *, intervals: int = 2000) -> dict: ...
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
OPTIMIZERS: tuple[str, ...]
OPERATOR_POOLS: list[str]
ANSATZ_NAMES: list[str]
TWO_BODY_METHODS: list[str]
MAPPINGS: list[str]
EXCHANGE_DIVERGENCE: list[str]
#: Smallest energy tolerance (Ha) and ADAPT gradient threshold (Ha/rad) a float32 state resolves.
FLOAT32_ENERGY_FLOOR_HA: float
FLOAT32_GRADIENT_FLOOR: float

def optimizer_evaluation_bound(method: str, max_iterations: int, max_evaluations: int, track_best: bool = True) -> int | None: ...
def shot_noise(terms: Sequence[tuple[str, float, float]], shots: int, atol: float = 1e-12) -> float:
    """``sum |c_j| / sqrt(shots)`` over the non-identity strings above ``atol`` (``execution::shot_noise``)."""
def twirled_instances(shots: int, randomizations: int | None = None, shots_per_randomization: int | None = None) -> tuple[int, int]:
    """``(randomizations, shots per randomization)`` of twirled instances sharing ``shots``; ``None`` is the estimator's automatic choice (``execution::twirled_instances``)."""
def budget_check(used: tuple[int, int], per: tuple[int, int], times: int = 1, job_limit: int | None = None, shot_limit: int | None = None) -> tuple[tuple[int, int], list[tuple[str, int, int]]]:
    """``((jobs, total_shots) after, [(name, total, limit)] exceeded)`` of ``times`` submissions of ``per`` after ``used``; nothing is recorded (``execution::budget_check``)."""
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
def to_user_units(values: float | NDArray[np.float64], quantity: str, atomic_units: bool = False, cells: int = 1, total: bool = False, plus: NDArray[np.float64] | None = None) -> float | NDArray[np.float64]:
    """``values`` (atomic units) in user units: ``quantity`` is ``energy``, ``length``, ``force``, ``force_constant``, ``gradient_to_force``, ``stress``, ``area``, ``inverse_energy``, ``polarization`` (e/Bohr^2 to C/m^2), ``conductivity`` (e^2/(hbar Bohr) to S/cm), ``time`` (to fs), ``volume`` (to Angstrom^3), ``wavenumber`` (1/Bohr to 1/Angstrom) or ``current_density`` (e/(Bohr^2 au) to e/(Angstrom^2 fs)); ``atomic_units`` keeps atomic units; ``cells`` divides a supercell value per primitive cell; ``plus`` (user units) is added after; ``total`` sums first and returns a float (``units::to_user_values``, ``units::to_user_total``)."""
def free_wavevector(energy_ev: float) -> float:
    """``sqrt(2 E)`` in 1/Bohr of a free electron of kinetic energy ``E`` in eV (``derived::free_wavevector``)."""
def free_energy_ev(k: float) -> float:
    """``k^2 / 2`` in eV of a free electron of wavevector ``k`` in 1/Bohr (``derived::free_energy_ev``)."""
def energy_shift_radius(shift_ev: float) -> float:
    """The confinement radius in Bohr of an energy shift in eV, ``pi / free_wavevector(shift)`` (``derived::energy_shift_radius``)."""
def nyquist_wavevector(fraction: float, spacing_bohr: float) -> float:
    """``fraction * pi / spacing`` in 1/Bohr (``derived::nyquist_wavevector``)."""
def force_summary(forces: NDArray[np.float64]) -> dict[str, Any]:
    """``{"norms", "max", "rms", "net"}`` of ``(atoms, 3)`` forces (``derived::force_summary``)."""
def iteration_values(energy: float, previous: float | None, gradient_ha: float, gradient_threshold: float | None = None, energy_threshold: float | None = None) -> dict[str, Any]:
    """``{"delta", "gradient_ev", "gradient_met", "energy_met"}`` of one ADAPT iteration row (``derived::iteration_values``)."""
def cell_parameters(cell: Sequence[Sequence[float]]) -> list[float]:
    """``(a, b, c, alpha, beta, gamma)`` of a cell given by its row vectors, angles in degrees (``derived::cell_parameters``)."""
def relative_to_first(values: Sequence[float]) -> NDArray[np.float64]:
    """``values - values[0]`` (``derived::relative_to_first``)."""
def difference_to_user(a: float, b: float, quantity: str, atomic_units: bool = False) -> float:
    """``(a - b)`` in user units (``derived::difference_to_user``)."""
def electron_counts(occupations: NDArray[np.float64], weights: Sequence[float]) -> tuple[float, float]:
    """The electrons of each spin of a crystal from ``(spins, kpoints, bands)`` occupations and k-point weights (``derived::electron_counts``)."""
def energy_from_hartree(values: Any, unit: str) -> Any:
    """An energy in Hartree (float, complex or array) in ``unit``."""
def two_body_representation(name: str, truncation: float | None = None) -> str:
    """The canonical two-body representation ``"dense"`` or ``"double-factorized"``; ``ValueError`` for another name, a truncation (Hartree) with ``"dense"``, none or a negative one with ``"double-factorized"`` (``molecular::double_factorized::Representation::parse``)."""
class MolecularExcitations:
    """The solved roots of one linear-response request (``molecular::excitations::Excitations``), atomic units."""
    def data(self) -> dict[str, Any]:
        """``energies_ha``, ``wavelengths_nm``, ``oscillator_strengths``, ``transition_dipoles_bohr`` ``(n, 3)``, ``velocity_oscillator_strengths``, ``transition_velocities_bohr_inverse`` ``(n, 3)``, ``plus`` and ``minus`` (per spin channel, ``(n, occupied, virtual)``), ``transitions`` (per root, ``(channel, occupied, virtual, weight)``), ``nto_weights``, ``one_center_hartree_ha`` (``None`` off PAW-LCAO Kohn-Sham), ``one_center_xc_ha`` (the one-center exchange-correlation part, at the spherical reference atom; ``None`` off PAW-LCAO Kohn-Sham with LDA or PBE), ``occupied``, ``virtual``, ``orbital_energies_ha`` (per spin channel: one for a closed shell, alpha and beta otherwise), ``spin_squared`` and ``reference_spin_squared`` (unrestricted references, else ``None``), ``approximation``, ``spin``, ``kernel``, ``functional``, ``requested``, ``added``, ``degenerate_tolerance_ha``, ``residuals``, ``iterations``, ``applications``. A spinor reference (``spin`` ``"spinor"``) has one channel of spinors: complex ``transition_dipoles_bohr`` and ``transition_velocities_bohr_inverse``, and ``plus`` and ``minus`` one complex ``(n, occupied, virtual)`` array each; its ``one_center_hartree_ha`` and ``one_center_xc_ha`` are ``None``."""
    def natural_transition_orbitals(self, root: int, channel: int = 0) -> tuple[list[float], NDArray[np.float64] | NDArray[np.complex128], NDArray[np.float64] | NDArray[np.complex128]]:
        """``(weights, occupied, empty)`` of ``root`` in spin channel ``channel``: columns in the nonorthogonal atomic basis, descending weight. A spinor reference (one channel; another ``channel`` raises ``ValueError``) gives complex hole and particle spinors of ``2m`` rows, spin-up block first."""
    def transition_density(self, root: int, channel: int = 0) -> NDArray[np.float64] | NDArray[np.complex128]:
        """The symmetrized transition density matrix of ``root`` in spin channel ``channel`` in the nonorthogonal atomic basis. A spinor reference (one channel; another ``channel`` raises ``ValueError``) gives the complex ``2m x 2m`` matrix ``<0| psi+_s' psi_s |n>``, spin-up block first."""
    def transition_field(self, root: int, channel: int | None = None, grid: SpatialGrid | None = None, component: str = "real") -> dict[str, Any]:
        """The transition density of ``root`` sampled on ``grid`` (default the integration grid; ``Excitations::transition_field``): ``channel=None`` the charge transition density, whose dipole with the PAW one-center part is the root's transition dipole (a closed-shell triplet raises ``ValueError``), a channel index its spatial factor. ``data`` (the grid's shape, e/Bohr^3), ``integral``, ``norm``, ``moment_bohr``, ``augmentation_charge``, ``augmentation_dipole_bohr``, ``grid``, ``numbers``, ``positions``, ``charges``. On a spinor reference (``Excitations::spinor_transition_field``) ``channel`` is the Pauli component (``None`` or 0 the charge, 1 to 3 the magnetization along x, y, z) and ``component`` the ``"real"`` or ``"imag"`` part; a real reference takes ``"real"`` only (``"imag"`` raises ``ValueError``)."""
def molecular_excitations(mean_field: MeanField, *, num_states: int, approximation: str = "tda", spin: str | None = None, kernel: str = "adiabatic", tolerance: float = 1e-5, max_iterations: int = 200) -> MolecularExcitations:
    """The lowest ``num_states`` linear-response excitations of a converged molecular reference, completed to whole multiplets (``molecular::excitations::excitations``): spin-adapted for a closed shell (``spin`` ``"singlet"``, the default, or ``"triplet"``), spin-conserving for an unrestricted reference (``spin`` must be ``None``), two-component for a spinor reference (two-component Hartree-Fock, ``method="ghf"`` without a functional, or Kohn-Sham with ``xc="lda"``, ``"pbe"`` or, at a Kramers-unpolarized reference, ``"hse06"``; r2SCAN and the rVV10 pairings raise ``NotImplementedError``) (a spin-orbit dataset or noncollinear moments; ``spin`` must be ``None``, the result's ``spin`` is ``"spinor"``, and ``approximation="casida"`` on a magnetized reference without spin-orbit coupling where both spins flip is solved densely up to 3000 real amplitudes and on a subspace out of the spin turns above (its forces as the other magnetized ones: ``xc="lda"``, or ``"pbe"`` short of full polarization, without spin-orbit coupling)); unsupported references raise ``NotImplementedError`` by name."""
class ExcitedStateTarget:
    """A parsed ``excited_state=`` request and the state it followed at the previous geometry of a scan (``track="overlap"``)."""
def excited_state_options(value: dict[str, Any] | None) -> dict[str, ExcitedStateTarget]:
    """The SCF keywords of the calculator's ``excited_state=`` option: ``{}`` for ``None``, else ``{"excited_state": ExcitedStateTarget}``. Keys ``root`` (0-based among the roots of ``spin``, default 0), ``spin`` (``"singlet"`` or ``"triplet"``; unset, a closed shell's singlets and a spin-polarized reference's spin-conserving roots), ``approximation`` (``"tda"`` or ``"casida"``) and ``track`` (``"index"`` or ``"overlap"``); another key or value raises ``ValueError``, a value that is not a dict ``TypeError``."""
def line_spectrum(context: Context, positions: NDArray[np.float64], strengths: NDArray[np.float64], axis: NDArray[np.float64], *, width: float, shape: str = "gaussian") -> NDArray[np.float64]:
    """``sum_n s_n g(x - x_n)`` on ``axis`` with unit-area ``"gaussian"`` (standard deviation ``width``) or ``"lorentzian"`` (half width ``width``) lines (``models::spectrum::line_spectrum``)."""
def molecular_real_time(mean_field: MeanField, *, direction: tuple[float, float, float] | list[float] | str, strength: float, time_step: float, duration: float, atomic_units: bool = False, kick: str = "density", gauge: str | None = None, propagator: str = "etrs", corrector_tolerance: float = 1e-6, max_corrector_iterations: int = 8, max_energy_drift: float | None = 0.05, kernel: str = "adiabatic", kpts: tuple[int, int, int] | None = None) -> dict[str, Any]:
    """Propagate a converged molecular reference after a delta kick (``molecular::realtime::propagate``): ``strength`` in 1/Angstrom, ``time_step`` and ``duration`` in fs (atomic with ``atomic_units``); ``direction`` ``"x"``, ``"y"``, ``"z"`` or a 3-vector (another name raises ``ValueError``; ``"all"`` raises ``NotImplementedError``, a crystal's option); ``kick`` ``"density"`` or ``"spin"``, ``gauge`` ``"length"`` or ``"velocity"``, ``propagator`` ``"etrs"``, ``"aetrs"`` or ``"midpoint"`` (each held to its ``dt W`` bound); ``kernel`` ``"adiabatic"``, ``"hartree"`` (the exchange-correlation term frozen at the reference: a density-only functional; a meta-GGA, a hybrid, a spinor and Hartree-Fock raise ``NotImplementedError``) or ``"independent"`` (the Fock matrix frozen). A periodic supercell, float32, an unconverged, fractional-occupation or non-aufbau reference and nonlocal correlation are refused; a spinor (``ghf``) reference runs under the same checks, with the density kick and an ``lda``, ``pbe`` or ``hse06`` functional (a spin kick, a meta-GGA and nonlocal correlation are refused for it). Returns the trace in atomic units: ``times_au``, ``dipole_au`` and ``momentum_au`` ``(nt, 3)``, ``along_au`` (the dipole along the kick), ``energy_ha``, ``norm_error``, and the record (``ground_energy_ha``, ``kick_energy_ha``, ``energy_drift``, ``width_ha``, ``largest_width_ha``, ``step_width`` (``dt W``), ``step_width_bound``, ``worst_norm_error``, ``effective_corrector_tolerance`` (the requested one scaled by the kick over the default 0.002 / Angstrom), ``aliased_weight``, ``builds``, ``corrector_iterations``, ``functional``, ``kernel``) with the request."""
def crystal_real_time(result: PeriodicResult, *, direction: tuple[float, float, float] | list[float] | str, strength: float, time_step: float, duration: float, atomic_units: bool = False, kick: str = "density", gauge: str | None = None, kernel: str = "adiabatic", propagator: str = "etrs", corrector_tolerance: float = 1e-6, max_corrector_iterations: int = 8, max_energy_drift: float | None = 0.05, kpts: tuple[int, int, int] | None = None, formulation: str = "fixed") -> dict[str, Any]:
    """Propagate a converged insulating crystal after a vector-potential kick in the velocity gauge (``periodic::optics::realtime::propagate``) on the whole Gamma-anchored mesh ``kpts`` (``None``: the SCF's mesh, rebuilt without symmetry): ``strength`` (``A_0``) in 1/Angstrom, ``time_step`` and ``duration`` in fs (atomic with ``atomic_units``); ``kernel`` ``"adiabatic"``, ``"hartree"`` (the exchange-correlation potential frozen) or ``"independent"`` (the Hamiltonian frozen); ``formulation`` ``"fixed"`` (F1: ``A . P`` in the Hamiltonian at ``k``) or ``"moved"`` (F2: the bands moved into the Bloch basis at ``k + A`` by ``exp(i A . r)``, a kick only; it adds ``formulation``, ``static_current_au`` and ``transfer_defect`` to the record); ``propagator`` as for a molecule. Returns the trace in atomic units: ``times_au``, ``current_au`` ``(nt, 3)`` (the macroscopic current density), ``along_au`` and ``corrected_au`` (along the field; the second without the static deficit ``A (N - N_dia) / Omega``), ``energy_ha``, ``norm_error``, and the record (``ground_energy_ha``, ``kick_energy_ha``, ``energy_drift``, ``width_ha``, ``largest_width_ha``, ``step_width``, ``step_width_bound``, ``worst_norm_error``, ``effective_corrector_tolerance``, ``aliased_weight``, ``builds``, ``corrector_iterations``, ``electrons``, ``diamagnetic`` (``N_dia``, one per run), ``deficit`` (one per run), ``diamagnetic_source`` (``"band sum"``, or ``"static field"`` for DFT+U and meta-GGAs with the adiabatic or Hartree kernel, measured before the run by self-consistency at a static field of ``+-strength``), ``momentum_residual``, ``volume_bohr3``, ``mesh``, ``kpoints``, ``initial_density_change``, ``functional``) with the request. ``direction`` is ``"x"``, ``"y"``, ``"z"``, a 3-vector or ``"all"`` (another name raises ``ValueError``); ``"all"`` runs once along each axis: ``current_au`` and ``corrected_au`` become ``(nt, 3, 3)`` (``[t, a, b]``, the run along ``b``), ``along_au``, ``energy_ha`` and ``norm_error`` ``(nt, 3)``, the checks the worst of the three, ``direction`` the flattened identity. A spinor meta-GGA, hybrid or rVV10 crystal, a meta-GGA (which reads the gauge-invariant ``tau - |j|^2 / (2 n)``) with ``kernel="hartree"`` or ``formulation="moved"``, a metal, a charged cell and a snapshot without a setup raise ``NotImplementedError``. DFT+U is not refused, with any kernel or formulation. A ``"hartree"`` run is the linear response of the functional the SCF minimizes (the on-site remainder of the PAW pair densities absent), which ``get_dielectric_function(kernel="hartree")`` agrees with only without that remainder; a ``"moved"`` run's first moment is about 1.48 times the fixed one in a finite basis, whatever U."""
def crystal_dielectric_function(result: PeriodicResult, *, energies: Sequence[float] | NDArray[np.float64] | None = None, damping: float = 0.1, atomic_units: bool = False, kernel: str = "hartree", bands: tuple[int, int] | None = None, scissor: float = 0.0, cutoff: float | None = None, direction: str | Sequence[float] | None = None, kpts: tuple[int, int, int] | None = None, alpha: float | None = None) -> dict[str, Any]:
    """The macroscopic dielectric function of a converged insulating crystal at ``q -> 0`` (``periodic::optics::dielectric``, T5a) at ``energies + i damping``, every value in user units (eV and 1/Angstrom; Hartree and 1/Bohr with ``atomic_units``): ``energies`` ``None`` gives 0 to 20 eV in 0.05 eV steps; ``kernel`` ``"independent"``, ``"hartree"`` (the RPA with local fields on ``|G| <= cutoff``, default 3 / Bohr) or ``"bse"`` (the Tamm-Dancoff Bethe-Salpeter equation of the singlets on the same window, with the statically screened interaction on ``|q + G| <= cutoff``; ``periodic::optics::bse``) or ``"long-range"`` (the local fields with the model kernel ``-alpha / |q + G|^2``, ``alpha`` given or, with ``None``, fitted as ``4.615 / eps_inf - 0.213`` to the local-field ``eps_inf``; reported as ``alpha``, ``None`` for the other kernels; ``alpha`` with another kernel raises ``ValueError``); ``"adiabatic"`` raises ``NotImplementedError``; ``bands`` ``(valence, conduction)`` per channel next to the gap (``None``: the smallest window holding every transition up to the highest of ``energies``, the scissor included, and leaving out at most ``STATIC_TOLERANCE`` (1e-5) of the independent-particle ``eps(0) - 1``; ``periodic::optics::dielectric::default_window``); ``scissor`` added to every transition energy, the dipoles kept; ``direction`` ``"x"``, ``"y"``, ``"z"`` or a 3-vector (``None``: the isotropic average; ``"all"`` raises ``ValueError``); the whole Gamma-anchored mesh ``kpts`` (``None``: the SCF's). Returns ``energies``, ``tensor`` ``(n, 3, 3)`` complex, ``epsilon`` ``(n,)`` complex along the direction, ``loss`` (``-Im 1 / epsilon``), ``absorption`` (``2 E Im sqrt(epsilon) / (hbar c)``), ``static_tensor`` ``(3, 3)`` (``epsilon(0)`` without damping), ``sum_rule`` ``(3, 3)`` (the first moment ``N_ab``), ``damping``, ``scissor``, ``onset``, ``cutoff`` (``None`` for independent particles), ``kernel``, ``direction``, ``mesh``, ``kpoints``, ``bands``, ``transitions``, ``vectors``, ``electrons``, ``momentum_residual``, ``functional``, ``energy_unit`` and ``record`` (the run-log ``(name, text)`` pairs, the wall time included). A spinor crystal's momentum matrix carries the spin-orbit velocity ``i [h_SO, r]``, and a DFT+U crystal's the velocity ``i [V_U, r]`` of its +U operator (every kernel but ``"independent"`` adds the adiabatic +U kernel; no test gates DFT+U here). Metals, fractional occupations, hybrid and meta-GGA crystals, ``precision="float32"``, a mesh not closed under ``k -> -k``, a window above the memory budget (the message names the largest that fits) and a snapshot without a setup raise."""
def crystal_excitations(result: PeriodicResult, *, num_states: int = 5, approximation: str = "tda", spin: str | None = None, kernel: str | None = None, tolerance: float = 1e-5, max_iterations: int = 200, atomic_units: bool = False, bands: tuple[int, int] | None = None, scissor: float = 0.0, cutoff: float | None = None, kpts: tuple[int, int, int] | None = None) -> dict[str, Any]:
    """The ``num_states`` lowest Bethe-Salpeter excitons of a converged insulating crystal (``periodic::optics::bse``, T5b) in the Tamm-Dancoff approximation (``approximation="tda"``) or the coupling form (``"casida"``: dense, at most 1500 transitions, the resonant and antiresonant blocks coupled; an unstable reference, whose coupled matrix is not positive definite, raises ``NotImplementedError``), on the whole Gamma-anchored mesh ``kpts`` (``None``: the SCF's), every value in user units (eV and 1/Angstrom; Hartree and 1/Bohr with ``atomic_units``): ``kernel`` ``None``/``"bse"`` (exchange and the statically screened direct term, the RPA ``W`` of every band with its ``q = 0`` head averaged over the mesh's mini-zone), ``"hartree"`` (exchange only) or ``"independent"``; ``spin`` ``None``/``"singlet"`` or ``"triplet"`` (no exchange; a spin-polarized or spinor crystal takes ``"singlet"``, its whole spin-conserving or two-component operator, and ``"triplet"`` raises ``ValueError``); ``bands`` ``(valence, conduction)`` next to the gap (``None``: every band); ``scissor`` added to every transition; ``cutoff`` the largest ``|q + G|`` of the exchange and of ``W`` (default 3 / Bohr). Returns ``energies``, ``binding`` (``onset - energies``), ``onset``, ``weights`` ``(n, 3)`` (each line's area in ``Im epsilon`` per axis), ``participation`` (``1 / sum |A|^4`` of the normalized resonant amplitudes), ``kpoint_weights`` ``(n, kpoints)``, ``dominant`` (``(k, valence, conduction, weight)`` per exciton), ``dominant_channels`` (the spin channel of each), ``spin``, ``kernel``, ``approximation``, ``static_tensor`` ``(3, 3)``, ``screened_head`` (Hartree Bohr^3), ``mesh``, ``kpoints``, ``bands``, ``transitions``, ``hermiticity``, ``residuals``, ``converged``, ``solver`` (``"dense"``, ``"davidson"`` or ``"coupling"``), ``scissor``, ``cutoff``, ``functional``, ``energy_unit`` and ``record``. ``kernel="adiabatic"``, metallic, hybrid, DFT+U and meta-GGA crystals, an operator above the memory budget (the message names the largest window that fits) and a snapshot without a setup raise ``NotImplementedError``."""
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
def total(values: Sequence[float]) -> float:
    """The sum of ``values`` as Python's ``sum`` computes it, compensated (``derived::total``)."""
def vector_norm(vector: Sequence[float]) -> float:
    """The Euclidean norm of ``vector`` (``derived::norm``)."""
def distance(a: Sequence[float], b: Sequence[float]) -> float:
    """The distance between two points (``derived::distance``)."""
def gaps(values: Sequence[float]) -> NDArray[np.float64]:
    """``values[i + 1] - values[i]`` (``derived::gaps``)."""
def uniform_weights(n: int) -> NDArray[np.float64]:
    """``n`` weights ``1 / n``: a uniform k-point mesh (``derived::uniform_weights``)."""
def highest_occupied(levels: NDArray[np.float64], particles: Sequence[int]) -> float:
    """The highest occupied level (Hartree) of ``(spins, bands)`` levels; an empty molecule raises (``derived::highest_occupied``)."""
def energy_axis(levels_ha: NDArray[np.float64], npoints: int, margin: float, scale: float = 1.0) -> NDArray[np.float64]:
    """``npoints`` energies (eV) evenly over the levels (Hartree) widened by ``scale * margin`` eV per side (``derived::energy_axis``)."""
def column_groups(values: NDArray[np.float64], labels: Sequence[str]) -> tuple[list[str], list[NDArray[np.float64]]]:
    """``(labels, sums)``: the columns of ``(rows, labels)`` values summed per label, in first-occurrence order (``derived::column_groups``)."""
def ratio(a: float, b: float) -> float:
    """``a / b``; a zero divisor raises (``derived::ratio``)."""
def grid_cell(step: Sequence[Sequence[float]], shape: Sequence[int]) -> tuple[float, NDArray[np.float64], float]:
    """``(voxel volume, cell, cell volume)`` of a grid of ``shape`` points with step matrix ``step``; a degenerate step raises (``derived::grid_cell``)."""
def grid_coordinates(origin: Sequence[float], step: Sequence[Sequence[float]], shape: Sequence[int]) -> NDArray[np.float64]:
    """The points of a grid, ``(3, nx, ny, nz)``: ``origin + step . (i, j, k)`` (``derived::grid_coordinates``)."""
def descending_weights(n: int) -> NDArray[np.float64]:
    """``n, n - 1, ..., 1`` (``derived::descending_weights``)."""
def max_abs(values: NDArray[np.float64]) -> float:
    """``max |v|`` of an array of any shape; zero when empty, NaN when a value is NaN (``derived::max_abs``)."""
def array_minimum(values: NDArray[np.float64]) -> float:
    """``np.min`` of a nonempty array (``numpy_rules::minimum``)."""
def array_argmax(values: NDArray[np.float64]) -> int:
    """``np.argmax`` of a nonempty array (``numpy_rules::argmax``)."""
def sample_times(n: int, dt: float) -> NDArray[np.float64]:
    """``i * dt`` for ``i`` in ``range(n)`` (``derived::sample_times``)."""
def fourier_bin_spacing(samples: int, dt: float) -> float:
    """``2 pi / (samples dt)`` (``derived::fourier_bin_spacing``)."""
def nyquist_frequency(dt: float) -> float:
    """``pi / dt`` (``derived::nyquist_frequency``)."""
def squared(x: float) -> float:
    """``x ** 2`` through the C library's ``pow``, as Python's float power (``derived::squared``)."""
def modulus_squared(re: float, im: float) -> float:
    """``abs(complex(re, im)) ** 2`` (``derived::modulus_squared``)."""
def pulse_bound(tau: float, norm_bound: float) -> float:
    """``abs(tau) * norm_bound`` (``derived::pulse_bound``)."""
def rounded(values: Sequence[float], decimals: int) -> list[float]:
    """``values`` rounded to ``decimals`` places as numpy does, ties to even (``derived::rounded``)."""
def electric_field_vector(direction: Sequence[float], strength: float) -> list[float]:
    """``strength * direction`` for a unit Cartesian ``direction`` (norm one to 1e-8); a non-unit direction or a negative strength raises (``fermion_terms::field_vector``)."""
def dipole_one_body(position_integrals: NDArray[np.complex128], field: Sequence[float], nuclear_dipole: Sequence[float], spatial_orbitals: bool = True) -> tuple[NDArray[np.complex128], float]:
    """``(h, constant)`` of ``V = -E . mu``: ``h_pq = E . <p|r|q>`` (alpha and beta blocks with ``spatial_orbitals``) and ``-E . mu_nuc``; non-Hermitian or non-finite integrals raise (``fermion_terms::dipole_one_body``)."""
def state_inner(a: NDArray[np.complex64] | NDArray[np.complex128], b: NDArray[np.complex64] | NDArray[np.complex128]) -> tuple[float, float]: ...
def require_normalized_state(state: NDArray[np.complex64] | NDArray[np.complex128]) -> None: ...
def periodic_quantum_finite_difference_forces(context: Context, geometry: Geometry, magnetic_moments: Sequence[float], mesh: Sequence[int], *, method: str, basis_spec: str, spacing_bohr: float, cholesky_tolerance: float | None, precision: str, charge: int, n_electrons: int | None, crystal_orbitals: str, active_space: str | None, representation: str, truncation: float | None, scf_options: dict[str, Any], problem_options: dict[str, Any], hva: dict[str, Any] | None, solve_options: dict[str, Any]) -> dict[str, Any]:
    """The central-difference crystal force of a quantum method on the HAO supercell, run by the engine from one request (``engine::session::periodic_quantum``): each primitive atom moves by plus and minus the engine's step along each axis, and each displaced energy per cell is a full calculation (supercell integrals, Hartree-Fock reference, model, problem, ansatz, solve) with the calculator's options; ``scf_options``, ``problem_options``, ``hva`` and ``solve_options`` are the dictionaries the calculator passes to those stages. An architecture search, a shot-based problem, an executor, a resume, a checkpoint, carried parameters and an excited state are refused by name. Returns ``{"energies_plus_ha", "energies_minus_ha"}`` (``(N, 3)``, Hartree per cell), ``"forces_ha_per_bohr"`` (``(N, 3)``), ``"scheme"``, ``"step_bohr"`` and ``"warnings"`` (what the displaced solves reported that a calculation warns about, each naming its displacement)."""
def supercell_integrals(context: Context, primitive: Geometry, mesh: Sequence[int], *, basis_spec: str, spacing_bohr: float, cholesky_tolerance: float | None = None, precision: str = "float64") -> MolecularIntegrals:
    """The Born-von Karman supercell Hamiltonian of the Gamma-centered ``mesh`` of ``primitive``: commensurate periodic grid, image-summed orbitals, Ewald electrostatics, Madelung term."""
def paw_supercell_integrals(context: Context, request_json: str, dataset_paths: Sequence[str], mesh: Sequence[int], *, cholesky_tolerance: float | None = None) -> MolecularIntegrals:
    """The PAW-LCAO supercell Hamiltonian of the Gamma-centered ``mesh`` of the crystal of a setup request (as ``Context.periodic_problem_from_request`` takes it; the crystal is set up at Gamma with one spin channel, no mesh reduction and no charge): the crystal's bare one-body operator with the molecular Hartree-Fock one-center operator, its overlap folded from the per-k blocks, the PAW pair Coulomb integrals of the Lowdin functions with the periodic kernel (pivoted Cholesky, read by columns), the ion-ion energy and the Madelung term."""
def bloch_supercell(integrals: MolecularIntegrals) -> dict[str, Any]:
    """``{"mesh", "n_cells", "kpoints", "madelung_ha", "n_primitive", "orbital_cell", "primitive_orbital", "primitive_atom", "primitive_l"}``; ``ValueError`` for integrals that are not a supercell."""
def bloch_bands(mean_field: MeanField, kpoints: Sequence[Sequence[float]]) -> dict[str, NDArray[np.float64]]:
    """Unfolded mean-field bands: ``{"eigenvalues": (spins, nk, bands), "weights": (spins, nk, bands, n)}`` (Hartree; weights band-major); ``bands`` is ``n``, or ``2n`` in the one channel of a spinor (spin-orbit) reference, each band's weight summed over its two spin components."""
def bloch_spectral_function(mean_field: MeanField, model: MolecularModel, problem: QuantumProblem, state: NDArray[np.complex128], kpoints: Sequence[Sequence[float]], *, eta_ha: float, axis_ha: NDArray[np.float64] | None = None, points: int = 2001, krylov: int = 200) -> dict[str, Any]:
    """Lehmann poles of ``A(k, omega)`` at mesh points: flat ``energies``/``weights``/``k``/``orbital``/``spin``/``addition``; ``dominant_energy``, ``dominant_weight``, ``sum_rule`` ``(nk, n, 2)``; ``axis_ha`` (the given one, or ``points`` spanning the poles) and ``values`` ``(nk, axis)``, the Lorentzian trace in 1/Ha; ``ground_energy_ha``, ``removal_edge_ha``, ``addition_edge_ha``, ``chemical_potential_ha`` (their midpoint), ``gap_ha`` (their difference), ``kpoints``, ``n_primitive``."""
def bloch_path_spectral_function(mean_field: MeanField, model: MolecularModel, problem: QuantumProblem, state: NDArray[np.complex128], cell: NDArray[np.float64], pbc: Sequence[bool], *, eta_ha: float, path: str | None = None, path_points: Sequence[tuple[str, Sequence[float]]] | None = None, irreducible: bool = False, positions: NDArray[np.float64] | None = None, numbers: NDArray[np.int64] | None = None, symprec: float = 1e-5, axis_ha: NDArray[np.float64] | None = None, points: int = 2001, krylov: int = 200) -> dict[str, Any]:
    """``bloch_spectral_function`` along a band path: one row per mesh point on the path (``kpoints`` are the path's points), plus ``kpath`` (the ``band_path`` dict) and ``audit`` (``None``, or ``representative``, ``image``, ``star_size``, ``residual``, ``symmetric`` of the irreducible reduction). ``cell`` rows are in the length unit of the returned ``kpath`` distances (inverse)."""
def band_path(context: Context, cell: NDArray[np.float64], pbc: Sequence[bool], size: Sequence[int], *, gamma: bool = False, path: str | None = None, points: Sequence[tuple[str, Sequence[float]]] | None = None) -> dict[str, Any]:
    """The mesh points of the ``size`` mesh on a band path (named labels or explicit points): ``convention``, ``kpoints`` ``(n, 3)`` fractional, ``mesh_index``, ``distances`` ``(n,)`` (inverse of the cell's unit, ``2 pi`` included), ``labels``, ``label_distances``, ``missing`` and ``complete``."""
def irreducible_zone(context: Context, cell: NDArray[np.float64], positions: NDArray[np.float64], numbers: NDArray[np.int64], size: Sequence[int], *, gamma: bool = False, symprec: float = 1e-5) -> dict[str, Any]:
    """The space group of the cell and the reduction of the ``size`` mesh by its rotations that preserve the mesh, and time reversal: ``full``, ``points``, ``weights``, ``mapping``, ``rotations`` ``(n, 3, 3)`` integers, ``space_group_operations``, ``distinct_rotations``."""
def tetrahedron_dos(context: Context, shape: Sequence[int], cell: NDArray[np.float64], kpoints: Sequence[Sequence[float]], eigenvalues: NDArray[np.float64], axis: NDArray[np.float64], *, projections: NDArray[np.float64] | None = None, degeneracy: float = 1.0) -> dict[str, NDArray[np.float64]]:
    """Linear-tetrahedron ``{"dos", "integrated"}`` (and ``"projected"`` ``(axis, channels)``) on the full Gamma-centered mesh."""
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

class PawDiagnosis(TypedDict, total=False):
    """The checks of :func:`paw_diagnose`; ``unevaluated`` replaces them all when a check cannot be evaluated."""
    ghosts: dict[int, float]
    phases: dict[int, list[float]]
    branch_phases: dict[str, list[float]]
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
    """Every per-file gate (G1-G11, G13 and G14, ``paw::validate``) of a record against the all-electron atom solved again from it; ``twin`` is the same element's other set (the partition gate), ``bond`` (Bohr) replaces the element's own bond to hydrogen in the sphere gate. G1 is ``"n/a"`` for a record read alone."""
def paw_validate_file(context: Context, path: str, *, twin: str | None = None, bond: float | None = None) -> PawGateReport:
    """:func:`paw_validate` on the dataset file at ``path`` (and the twin file): the tables never cross into Python. The library is validated with ``twin`` the same element and functional at the other relativity (``lda-sr`` with ``lda-fr``, ``pbe-sr`` with ``pbe-fr``): the partition gate G8."""
def paw_build(context: Context, symbol: str, options: dict, path: str, *, format: str = "parquet", stride: int | None = 1, check: bool = False) -> dict:
    """Generate, write to ``path`` (at ``stride``, or with ``stride=None`` at the coarsest library stride, 4, 2 then 1, whose file reads back: ``build_at_library_stride``, the answer's ``"stride"``), read back, refuse a file whose levels moved, check and move into place (``paw::generate::build``; the record never leaves Rust). ``{"payload", "tables"`` (the file read back), ``"path"``, the search's ``"index", "label", "tried", "flagged", "built", "notes", "missing"``, ``"channels"`` (``l, r_cut, reference_energy, lowest, ghost, phase``) ``"unprojected_ghosts"`` ``{l: depth}``, ``"diagnosis"`` (every check of the file read back, a :class:`PawDiagnosis` plus ``"unprojected_missing"``, on the reference atom the search used) and ``"gates"`` (a :class:`PawGateReport`: every per-file gate of the file read back, none refusing it)}``; or ``{"kind": "refused" | "exhausted" | "reload" | "gate", "refusal": text}``, a gate refusal also carrying its report under ``"gates"`` (nothing is written)."""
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
def paw_basis(context: Context, payload: str, tables: dict[str, NDArray], recipe_json: str) -> dict[str, Any]: ...
def paw_diffuse_box(integrals: MolecularIntegrals, cuts: Sequence[Sequence[float]]) -> dict[str, Any] | None: ...
def paw_basis_states(context: Context, payload: str, tables: dict[str, NDArray]) -> list[tuple[int, int, int, bool, bool, float | None]]: ...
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
    periodic: PeriodicResult | None,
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
def run_log_scf_setup(snapshot: dict[str, Any], options: dict[str, Any]) -> dict[str, str]:
    """``[SCF SETUP]`` of a molecule: the SCF of ``snapshot`` (``functional``, ``method``) and what it
    stops on, from the ``scf_options`` the user set over the engine's defaults."""
def run_log_scf_rows(snapshot: dict[str, Any], unit: str) -> list[ScfRow]:
    """The ``[SCF ITERATIONS]`` rows of ``snapshot["history"]`` in ``unit``."""
def run_log_crystal_scf_setup(periodic: PeriodicResult) -> dict[str, str]:
    """``[SCF SETUP]`` of a crystal: the options its SCF ran with, read from its result."""
def run_log_crystal_scf_rows(periodic: PeriodicResult, unit: str) -> list[ScfRow]:
    """A crystal's free-energy history in ``unit``, with the magnetization when spin-polarized."""
def run_log_hubbard(raw: dict[str, Any], unit: str) -> dict[str, str]:
    """The DFT+U lines of ``[SCF SUMMARY]`` (energy, and ``U``/``J``/``U_eff`` per element and
    shell) from a result's record; empty without the correction."""
def run_log_active_space(
    model: MolecularModel, split: list[dict[str, Any]], method: str, orbitals: int
) -> tuple[dict[str, str], dict[str, list[list[str]]]]:
    """``[ACTIVE SPACE]``: its lines (with the warning of the degenerate groups in ``split``) and
    the ``orbitals`` table of every source orbital's role."""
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
    and the device lines."""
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
def hubbard_validate(spec: str, xc: str, precision: str) -> None:
    """Check the ``hubbard_u`` option, given as the JSON text of the user's mapping (energies in eV).

    Raises ``ValueError`` for a malformed mapping (element, shell letter, ``U``, ``J``, ``form``;
    ``J`` above ``U``; a boolean, string or non-finite number) and for ``precision != "float64"``.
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
def confinement_free_energy(context: Context, r: NDArray[np.float64], local: NDArray[np.float64], projectors: NDArray[np.float64], coupling: NDArray[np.float64], overlap: NDArray[np.float64], wave: NDArray[np.float64], l: int, r_cut: float, state: int = 0) -> float: ...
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
    def echo_correlation(self, kick: Propagator, state: NDArray[np.complex64] | NDArray[np.complex128], dt: float, samples: int, steps: int) -> NDArray[np.complex128]:
        """``C(t_i) = <U(t_i) V psi | V U(t_i) psi>`` at ``t_i = i dt``, ``V`` the operator of ``kick`` (``Propagator::echo_correlation``)."""
    def nested_otoc(self, butterfly: Propagator, measurement: Propagator, state: NDArray[np.complex64] | NDArray[np.complex128], time: float, steps: int, order: int, tolerance: float) -> tuple[NDArray[np.complex64] | NDArray[np.complex128], tuple[float, float], float, int | None]:
        """``(U_k psi, C^(2k) as (re, im), <M>, eigenvalue)`` with the one-branch form for an initial M eigenstate (``Propagator::nested_otoc``)."""
    def nested_otoc_series(self, butterfly: Propagator, measurement: Propagator, state: NDArray[np.complex64] | NDArray[np.complex128], dt: float, samples: int, steps: int, order: int, tolerance: float) -> NDArray[np.complex128]:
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
    def problem(self, *, sector: bool = True, dense: bool = False, include_singles: bool = True, sparse: bool = False, pool: str = "fermionic", precision: str = "float64", taper: bool = False, register_free: bool = False) -> QuantumProblem: ...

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
    #: fixed ansatz.
    hessian: NDArray[np.float64] | None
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
    def assemble(self, values: Sequence[float], errors: Sequence[float] | None = None, shots: int | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None]:
        """``(one, two, one_error, two_error)`` from the ``measured`` values in request index order; with ``shots`` the errors include the covariances of strings read in one basis on the same shots."""

class QuantumProblem:
    def search(self, *, max_steps: int = 200, max_length: int = 20, move_weights: Sequence[float] = ..., temperatures: Sequence[float] = ..., length_penalty: float = 0., proposal_temperature: float = .1, proposal: str = "gradient", warm_start: bool = True, replace_start: str = "zero", screen_insertions: int = 0, record: bool = False, seed: int = 0, optimizer: str = "BFGS", max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float | None = 1e-9, track_best: bool = True, initial_indices: Sequence[int] | None = None, initial_parameters: Sequence[float] | None = None, proposal_model: str | None = None, transfer_steps: int | None = None, replicas: int = 1, replica_spacing: float = 2.0, carry_hessian: bool = False, memoize_warm: bool = False, early_reject: bool = False, strip_zero_operators: bool = False, seeded_temperatures: Sequence[float] | None = None, sparse_kernels: bool = True, screen_hamiltonian_terms: int | None = None, executor: object | None = None, shots: int = 0, resume_json: str | None = None) -> QuantumResult: ...
    def search_subspace(self, weights: Sequence[float], *, max_steps: int = 200, max_length: int = 20, move_weights: Sequence[float] = ..., temperatures: Sequence[float] = ..., length_penalty: float = 0., proposal_temperature: float = .1, proposal: str = "gradient", warm_start: bool = True, replace_start: str = "zero", screen_insertions: int = 0, record: bool = False, seed: int = 0, optimizer: str = "BFGS", max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float | None = 1e-9, track_best: bool = True, initial_indices: Sequence[int] | None = None, initial_parameters: Sequence[float] | None = None, proposal_model: str | None = None, transfer_steps: int | None = None, replicas: int = 1, replica_spacing: float = 2.0, carry_hessian: bool = False, memoize_warm: bool = True, early_reject: bool = False, strip_zero_operators: bool = False, seeded_temperatures: Sequence[float] | None = None, sparse_kernels: bool = True, screen_hamiltonian_terms: int | None = None, resume_json: str | None = None) -> dict: ...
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
    def checkpoint(self, indices: Sequence[int], parameters: Sequence[float], *, product_form: bool = True, energy_ha: float, status_json: str = "{}", method: str = "adapt-vqe", hessian: NDArray[np.float64] | None = None, hessian_optimizer: str | None = None) -> Snapshot:
        """``hessian`` is the ``(n, n)`` curvature estimate of the ``n`` parameters (``QuantumResult["hessian"]``: SLSQP's Hessian or BFGS's inverse Hessian approximation) and ``hessian_optimizer`` the optimizer that kept it (``"SLSQP"`` or ``"BFGS"``, required with it); the file keeps both in ``status["hessian"]`` (schema version 3), nothing without one."""
    def solve_subspace(self, weights: Sequence[float], *, adapt: bool = False, trotter: bool = False, optimizer: str = "BFGS", max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float | None = 1e-9, track_best: bool = True, max_growth: int = 50, gradient_tolerance: float | None = 1e-7, energy_tolerance: float | None = None, initial_parameters: Sequence[float] | None = None, resume: Snapshot | None = None, sparse_kernels: bool = True, reuse_evaluations: bool = True) -> dict: ...
    def subspace_checkpoint(self, indices: Sequence[int], parameters: Sequence[float], *, adapt: bool, product_form: bool, weights: Sequence[float], energies_ha: Sequence[float], status_json: str, hessian: NDArray[np.float64] | None = None, hessian_optimizer: str | None = None) -> Snapshot:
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
    def taper(self) -> dict | None: ...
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
    @property
    def dimension(self) -> int: ...
    @property
    def basis_indices(self) -> NDArray[np.uint64]: ...
    @property
    def pool_labels(self) -> list[str]: ...
    @property
    def pool_terms(self) -> list[list[tuple[str, float, float]]]: ...
    @property
    def pool_observables(self) -> list[list[tuple[str, float, float]]]:
        """Every pool commutator ``[H, A_k]`` as Pauli terms, all at once (for checks of small problems)."""
    def pool_paulis(self, limit: int | None = None) -> dict[str, Any]:
        """``{"pool_size": int, "labels": [...], "measured_operators": int, "over": None}``: the distinct Pauli strings of the pool commutators and how many are not zero, found in bounded batches. With ``limit`` the walk stops once the distinct strings pass it: ``labels`` is then empty and ``over`` is ``{"strings": int, "generators": int}``, the strings of the first ``generators`` commutators (a lower bound of what the whole pool needs)."""
    @property
    def hamiltonian_terms(self) -> list[tuple[str, float, float]]: ...
    def evaluate(self, parameters: Sequence[float], *, trotter: bool = False, indices: Sequence[int] | None = None) -> QuantumEvaluation: ...
    def rdm_measurement(self, limit: int | None = None) -> RdmMeasurement:
        """The plan that measures the spatial RDMs on a circuit device; ``ValueError`` past ``limit`` distinct strings, ``NotImplementedError`` for a tapered problem (``quantum::rdm_measurement``)."""
    def circuit(self, indices: Sequence[int], parameters: Sequence[float]) -> tuple[list[str], list[float]]:
        """The (labels, angles) of the ansatz circuit (``quantum::execution::circuit_rotations``)."""
    def device_hessian_plan(self, indices: Sequence[int], parameters: Sequence[float], *, sampled: bool = False) -> tuple[int, int, int]: ...
    def device_hessian(self, indices: Sequence[int], parameters: Sequence[float], executor: Callable[[list], dict], *, gradient_floor: float | None = None) -> dict: ...
    def shifted_circuits(self, indices: Sequence[int], parameters: Sequence[float], z: Sequence[float]) -> list[tuple[list[str], list[float], int, float]]: ...
    def rdms(self, state: NDArray[np.complex64] | NDArray[np.complex128], *, two_body: bool = True) -> tuple[NDArray[np.complex128], NDArray[np.complex128] | None]: ...
    def spin_squared(self, state: NDArray[np.complex64] | NDArray[np.complex128]) -> float: ...
    def pool_curvatures(self, state: NDArray[np.complex64] | NDArray[np.complex128]) -> NDArray[np.float64]: ...
    def transition_rdms(self, bra: NDArray[np.complex64] | NDArray[np.complex128], ket: NDArray[np.complex64] | NDArray[np.complex128]) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]: ...
    def solve(self, *, adapt: bool = False, trotter: bool = False, quenching: bool = True, tetris: bool = False, prune: bool = False, max_growth: int = 50, gradient_tolerance: float | None = 1e-7, energy_tolerance: float | None = None, max_iterations: int = 300, max_evaluations: int = 5000, tolerance: float | None = 1e-9, track_best: bool = True, initial_parameters: Sequence[float] | None = None, initial_indices: Sequence[int] | None = None, initial_hessian: NDArray[np.float64] | None = None, optimizer: str = "BFGS", resume: Snapshot | None = None, callback: Callable | None = None, executor: Callable[[list[tuple[list[str], list[float], list[str]]]], dict[str, Any]] | None = None, checkpoint_path: str | None = None, checkpoint_every: int = 0) -> QuantumResult:
        """``executor`` takes a batch of ``(rotation_labels, angles, observables, priced)`` circuits (``priced``: how many leading observables a measurement budget counts; the rest are covariance products read on the same shots) and answers ``{"expectations": [[...]]}`` (one list per circuit), ``{"states": [...]}`` (one state vector per circuit) or ``{"stop": message}``."""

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
    def mean_field(self, method: str, num_particles: Sequence[int], *, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, excited_state: ExcitedStateTarget | None = None) -> MeanField:
        """Hartree-Fock; ``excited_state`` makes ``snapshot()`` and ``gradient()`` one CIS or TDHF excited state's (``"ghf"`` raises ``NotImplementedError``)."""

    def kohn_sham(self, functional: str, num_particles: Sequence[int], *, unrestricted: bool = False, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, smearing: str = "fermi-dirac", width: float = 1e-4, excited_state: ExcitedStateTarget | None = None) -> MeanField:
        """Kohn-Sham DFT; ``excited_state`` (``excited_state_options``) makes ``snapshot()`` (``excitation``, ``free_energy``, the ``excited_state`` facts) and ``gradient()`` the excited state's."""
    def spinor_kohn_sham(self, functional: str, electrons: int, *, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, smearing: str | None = None, width: float = 1e-4, excited_state: ExcitedStateTarget | None = None) -> MeanField:
        """Spinor Kohn-Sham, a spin-orbit dataset's term included; ``smearing="fermi-dirac"`` fills the spinors with Fermi-Dirac occupations of ``width`` Hartree (the reference of ``hubbard_response``), another smearing raises ``NotImplementedError``; with ``excited_state`` the state solves that excited state of the reference (its energy, and its gradient when asked: a closed shell, or a magnetized reference with ``"lda"`` or ``"pbe"`` and no spin-orbit term; a magnetized reference with a spin-orbit term, or a fully polarized one (no minority spin) with ``"pbe"``, raises ``NotImplementedError`` by name)."""
    def spinor_kohn_sham_noncollinear(self, functional: str, moments: Sequence[Sequence[float]], *, charge: int = 0, n_electrons: int | None = None, max_iterations: int = 300, tolerance: float = 1e-9, diis: bool = True, guesses: int = 3, excited_state: ExcitedStateTarget | None = None) -> MeanField:
        """Spinor Kohn-Sham from one initial moment vector per atom (Bohr magneton); ``excited_state`` as for ``spinor_kohn_sham``."""

class MolecularHandover:
    """Owned orbital frame and ansatz without a previous calculation workspace."""

class MeanField:
    def capture_transfer(self, model: MolecularModel, problem: QuantumProblem, indices: Sequence[int], parameters: Sequence[float], hessian: NDArray[np.float64] | None = None) -> MolecularHandover: ...
    def transfer_from(self, previous: MolecularHandover, model: MolecularModel, problem: QuantumProblem, *, threshold: float = .9) -> dict:
        """``{"indices", "parameters", "hessian" (the captured Hessian under the operator renaming, or ``None``), "accepted", "confidence", "reason"}``."""
    def quantum_gradient(self, problem: QuantumProblem, model: MolecularModel, state: NDArray[np.complex128], *, internal: bool = False, indices: Sequence[int] | None = None, parameters: NDArray[np.float64] | None = None, product_form: bool = False, gradient_floor: float | None = None) -> dict:
        """The analytic gradient (Ha/Bohr) of a variational state with its details (``"gradient"``, ``"energy_ha"``, ``"stationarity"``, the Z-vector solve, ...). A state a solver stopped loosely at (``|g|`` of 1e-10 to 1e-6 Ha/rad) is first continued to a force-grade gradient at its operator sequence: ``"polish"`` is ``None`` without an ansatz, else ``{"status": ...}`` (``"polished"``, ``"continued, not improved: ..."``, ``"off"``, ``"not needed: ..."`` or ``"displaced, not polished"``) and, when the polish ran, ``"gradient_before"``, ``"gradient_after"``, ``"max_gradient_after"`` (Ha/rad), ``"energy_change"`` (Ha), ``"ensemble_change"`` (``None``), ``"distance"`` (rad), ``"steps"``, ``"evaluations"``, ``"converged"`` and ``"message"``. The force, ``"energy_ha"`` and the stationarity block belong to the polished state; ``"energy_change"`` is its energy less the given state's; ``"polish_clause"`` (present only when the polish ran) is the one run-log clause saying so. The solver's own energy stays the reported one."""
    def quantum_subspace_gradient(self, problem: QuantumProblem, model: MolecularModel, weights: Sequence[float], eigenstate: NDArray[np.complex128], *, internal: bool = False, indices: Sequence[int] | None = None, parameters: NDArray[np.float64] | None = None, product_form: bool = False, gradient_floor: float | None = None) -> dict:
        """As ``quantum_gradient`` for a Rayleigh-Ritz root of a weighted subspace ensemble. The polish continues the ensemble (``"gradient_*"`` are those of ``sum_j w_j g_j``, ``"ensemble_change"`` is its energy change) and the force is that of the polished root: the eigenstate of the polished span with the largest overlap with ``eigenstate`` (``"energy_change"`` is that root's change, first order in the move and of either sign)."""
    def device_gradient(self, model: MolecularModel, one: NDArray[np.float64], two: NDArray[np.float64], one_error: NDArray[np.float64] | None = None, two_error: NDArray[np.float64] | None = None, *, z: NDArray[np.float64] | None = None, z_covariance: NDArray[np.float64] | None = None, shifted: Sequence[tuple[int, float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None]] = (), internal: bool = False) -> dict: ...
    def observables(self, *, gamma: NDArray[np.complex128] | None = None, active: Sequence[int] | None = None, frozen: Sequence[int] = (), model: MolecularModel | None = None, grid: SpatialGrid | None = None, quantity: str | None = None, index: int = 0, component: str = "auto") -> dict: ...
    def partial_charges(self, method: str = "bader", *, gamma: NDArray[np.complex128] | None = None, active: Sequence[int] | None = None, frozen: Sequence[int] = (), model: MolecularModel | None = None, grid: SpatialGrid | None = None, interpolate: bool = True) -> dict[str, Any]: ...
    def dipole_moment(self, *, atomic_units: bool = False) -> NDArray[np.float64]:
        """The reference's electric dipole moment ``(3,)`` about the origin of the coordinates, e Angstrom (e Bohr with ``atomic_units``): the ions' valence charges at their positions less the electrons through the position integrals with the PAW one-center dipole (``molecular::multipoles::dipole_moment``)."""
    @property
    def n_iterations(self) -> int: ...
    @property
    def num_particles(self) -> list[int]: ...
    @property
    def n_occupied(self) -> int: ...
    @property
    def mo_energies(self) -> NDArray[np.float64]: ...
    @property
    def has_model(self) -> bool: ...
    def gradient(self) -> dict[str, NDArray[np.float64] | str | float]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def occupation(self) -> str:
        """``"aufbau"``, ``"fractional (Fermi-Dirac, width W Ha, -TS X Ha)"`` or ``"not aufbau (inversion X Ha)"`` (``MeanField::occupation_label``)."""
    @property
    def hubbard_energy(self) -> float | None: ...
    def split_groups(self, model: MolecularModel) -> list[dict[str, Any]]:
        """The exactly degenerate orbital groups ``model`` splits between frozen, active and deleted orbitals where no deterministic frame fixes them (a periodic grid, a non-aufbau or complex reference; ``MeanField::split_groups``): ``{"label", "value", "frozen", "active", "deleted", "description"}`` each. A covered frame returns ``[]``."""
    def require_unsplit(self, model: MolecularModel, what: str) -> None:
        """Raise ``NotImplementedError`` naming the group when ``model`` splits one (``MeanField::require_unsplit``); ``what`` names the refused result."""
    @property
    def model(self) -> MolecularModel: ...
    def bloch_model(self, spec: str | None = None, *, representation: str = "dense", truncation: float | None = None) -> tuple[MolecularModel, list[int], list[list[int]]]: ...
    def active_model(self, spec: str, *, representation: str = "dense", truncation: float | None = None) -> MolecularModel:
        """The active-space model of ``spec`` with its two-body part ``"dense"`` (the ``n^4`` tensor) or ``"double-factorized"`` (eigenpairs dropped while the bound on the change of any energy stays at or below ``truncation`` Hartree; ``molecular::double_factorized``)."""
    def snapshot(self, *, include_hamiltonian: bool = False) -> dict: ...
    def state(self, mapping: str = "jordan_wigner") -> NDArray[np.complex128]: ...
    def rdm(self) -> NDArray[np.complex128]: ...

class MolecularModel:
    @property
    def orbital_symmetry_sets(self) -> list[list[int]]: ...
    @property
    def crystal_point_symmetry(self) -> tuple[list[str], list[list[tuple[float, float]]]] | None: ...
    @property
    def one_body(self) -> NDArray[np.complex128]: ...
    @property
    def two_body(self) -> NDArray[np.complex128]:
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
    def fermion_terms(self) -> list[tuple[list[tuple[int, bool]], float, float]]: ...
    def operator(self, mapping: str = "jordan_wigner") -> PauliOperator: ...
    def problem(self, *, mapping: str = "jordan_wigner", sector: bool = True, dense: bool = False, include_singles: bool = True, sparse: bool = False, pool: str = "fermionic", precision: str = "float64", taper: bool = False, register_free: bool = False, measurement: str = "qwc", bloch_momentum: tuple[Sequence[int], Sequence[Sequence[int]]] | None = None) -> QuantumProblem: ...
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
    def weights(self) -> list[float] | None: ...
    @property
    def symmetry(self) -> PeriodicSymmetry | None: ...
    @property
    def hubbard(self) -> list[tuple[int, str, int, float, float]] | None:
        """The DFT+U shells as ``(atom, symbol, l, U_Ha, J_Ha)``; ``None`` without a ``hubbard`` object."""
    def check_hubbard_u(self, spec: str) -> None:
        """Raise ``ValueError`` unless the ``hubbard_u`` option (JSON text) agrees with the DFT+U shells this crystal carries."""
    def save(self, path: str) -> None: ...
    def solve(self, *, max_iterations: int = 300, tolerance: float = 1e-7, density_tolerance: float = 1e-5, smearing: str = "fermi-dirac", width_ha: float = ..., mixing: float = .25, history: int = 7, exxdiv_treatment: str = "none", algorithm: str = "diis", spin_mixing: float | None = None, eigensolver: str = "davidson", switch_tolerance: float = 1e-2) -> PeriodicResult: ...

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

class PeriodicResult:
    def dipole_moment(self, *, atomic_units: bool = False) -> None:
        """Raises ``NotImplementedError``: a crystal has no dipole moment (its polarization is ``get_polarization``)."""
    def forces(self) -> NDArray[np.float64]:
        """The analytic force ``-dF/dtau`` of the converged crystal, ``(n_atoms, 3)``, Hartree/Bohr. Raises ``NotImplementedError`` naming the cause for a crystal the engine does not differentiate."""
    def stress(self) -> dict[str, Any]:
        """The analytic stress at the crystal's pins: ``sigma`` (Hartree/Bohr^3, ``(g + g^T) / (2 Omega)``), ``gradient`` (``g_ab = dF/d eps_ab``, Hartree, symmetrized and averaged over the point group of the mesh) as ``(3, 3)`` arrays and ``volume`` (Bohr^3). Raises ``NotImplementedError`` naming the cause."""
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
    def converged(self) -> bool: ...
    def snapshot(self, *, include_matrices: bool = True) -> dict: ...
    def bands(self, metadata_json: str, arrays: dict[str, NDArray]) -> dict: ...
    def bands_at(self, fractional_k: Sequence[Sequence[float]]) -> dict[str, Any]: ...
    def band_irreps(self, k_index: int = 0, *, spin: int = 0, degeneracy_tol: float = 1e-5) -> dict[str, Any]: ...
    def band_irreps_at(self, fractional_k: Sequence[float], *, spin: int = 0, degeneracy_tol: float = 1e-5) -> dict[str, Any]: ...
    def band_path_irreps(self, fractional_k: Sequence[Sequence[float]], *, spin: int = 0, degeneracy_tol: float = 1e-5) -> list[dict[str, Any]]: ...
    def dipole_selection(self, k_index: int = 0, *, spin: int = 0, degeneracy_tol: float = 1e-5) -> dict[str, Any]: ...
    def dipole_selection_at(self, fractional_k: Sequence[float], *, spin: int = 0, degeneracy_tol: float = 1e-5) -> dict[str, Any]: ...
    def dos(self, energies_ha: NDArray[np.float64], *, width_ha: float, projected: bool = False) -> NDArray[np.float64]: ...
    def projectability(self, trials: NDArray[np.complex128]) -> dict: ...
    def partial_charges(self, method: str = "bader", *, numbers: Sequence[int] | None = None, positions: Sequence[Sequence[float]] | None = None, valence_charges: Sequence[float] | None = None, interpolate: bool = True) -> dict[str, Any]: ...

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
    def coulomb(self) -> str: ...
    @property
    def radius(self) -> float: ...
    @property
    def warnings(self) -> list[str]: ...
    @property
    def kohn_sham(self) -> NDArray[np.complex128]: ...
    @property
    def density_matrix(self) -> NDArray[np.complex128]: ...
    @property
    def double_counting(self) -> NDArray[np.complex128]: ...
    @property
    def natural_occupations(self) -> NDArray[np.float64]: ...
    @property
    def natural_rotation(self) -> NDArray[np.complex128]: ...
    def one_body(self, basis: str) -> NDArray[np.complex128]: ...
    def two_body(self, basis: str) -> NDArray[np.complex128]: ...

def crystal_symmetry(
    cell: NDArray[np.float64],
    positions: NDArray[np.float64],
    numbers: NDArray[np.int64],
    symprec: float = 1e-5,
    context: Context | None = None,
) -> dict[str, Any]: ...

def symmetry_log_fields(
    geometry: Geometry,
    raw: dict[str, Any],
    problem: QuantumProblem | None,
    crystal: PeriodicProblem | None,
    *,
    method: str,
    moments: NDArray[np.float64] | None = None,
    moment_vectors: NDArray[np.float64] | None = None,
    unrestricted: bool = False,
    spin_orbit: bool = False,
    periodic_symmetry: bool = False,
    context: Context | None = None,
) -> dict[str, str]:
    """``[SYMMETRY]``: the point or space group of ``geometry``, its magnetic group and the
    spin-orbit double group; the spin state is read from the result's record ``raw``, the
    ``problem``'s particle numbers and the initial moments, and a ``crystal`` whose setup kept
    symmetry operations (or ``periodic_symmetry``) has a reduced k mesh."""

def kzk_a0() -> float: ...
def kzk_effective_length(volume: float) -> float: ...
def kzk_rs_at(electrons: float, length: float) -> float: ...
def kzk_pz_correlation_rydberg(rs: Any) -> Any: ...
def kzk_g(rs: Any) -> Any: ...
def kzk_dg(rs: Any) -> Any: ...
def kzk_fs_exchange(rs: Any, length: float) -> Any: ...
def kzk_fs_correlation(rs: Any, length: float) -> Any: ...
def kzk_fs_exchange_correlation(rs: Any, length: float) -> Any: ...
def kzk_infinite_exchange_correlation(rs: Any) -> Any: ...
def kzk_intermediate_cubic(length: float) -> tuple[float, float, float, float]: ...
def kzk_leading_term_cancellation(rs: NDArray[np.float64], length: float) -> float: ...

def kzk_correction(
    density: NDArray[np.float64],
    dv: float,
    cell: NDArray[np.float64],
    n_cells: int = 1,
    floor: float = 1e-12,
    max_vacuum_fraction: float | None = None,
) -> dict[str, Any]: ...

def ccmh_extrapolate(
    k_shells: NDArray[np.float64],
    s_shells: NDArray[np.float64],
    volume: float,
    n_cells: int = 1,
    n_electrons: float | None = None,
) -> dict[str, Any]: ...

def ccmh_shells(
    magnitudes: NDArray[np.float64],
    values: NDArray[np.float64],
    count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def ccmh_reciprocal_vectors(
    cell: NDArray[np.float64],
    limit: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...

def compute_structure_factor(
    context: Context,
    psi: NDArray[np.float64],
    shape: Sequence[int],
    dv: float,
    cell: NDArray[np.float64],
    limit: int,
    a_matrix: NDArray[np.complex128],
    d_matrix: NDArray[np.float64],
    gamma_matrix: NDArray[np.float64],
) -> dict[str, Any]: ...

def voxel_self_potential(step: NDArray[np.float64]) -> float: ...

def wigner_seitz_kernel(
    shape: Sequence[int],
    step: NDArray[np.float64],
    shells: int = 2,
    context: Context | None = None,
) -> NDArray[np.float64]: ...

def periodic_poisson_kernel(
    shape: Sequence[int],
    step: NDArray[np.float64],
    dv: float,
) -> NDArray[np.float64]: ...

def truncated_coulomb_kernel(
    real_kernel: NDArray[np.float64],
    shape: Sequence[int],
) -> NDArray[np.float64]: ...

def poisson_solve_stack(
    kernel: NDArray[np.float64],
    shape: Sequence[int],
    rho_stack: NDArray[np.float64],
    dv: float,
) -> NDArray[np.float64]: ...

def wigner_seitz_metrics(
    kernel: NDArray[np.float64],
    dv: float,
) -> tuple[float, float]: ...

def mpc_hole_energies(
    eri_periodic: NDArray[np.float64],
    eri_truncated: NDArray[np.float64],
    d: NDArray[np.float64],
    gamma: NDArray[np.float64],
) -> tuple[float, float, float]: ...

def spatial_rdms(
    gamma: NDArray[np.float64],
    gamma2: NDArray[np.float64] | None,
    n_orbitals: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]: ...

def compute_pair_densities(
    psi: NDArray[np.float64],
) -> NDArray[np.float64]: ...

def orbital_rotation(m: int, x: NDArray[np.float64] | None, v: NDArray[np.complex128] | None) -> NDArray[np.complex128]:
    """``A = X V`` as a complex ``(M, M)`` matrix, either factor absent for the identity (``two_body::orbital_rotation``)."""
def rotated_density(context: Context, psi: NDArray[np.float64], x: NDArray[np.float64] | None, v: NDArray[np.complex128] | None, d: NDArray[np.float64]) -> NDArray[np.float64]:
    """``rho(g) = Re sum_pq D_pq conj(phi_p) phi_q`` with ``phi = (X V)^T psi`` (``two_body::rotated_density``)."""
def pair_two_body(context: Context, rho: NDArray[np.float64], phi: NDArray[np.float64], dv: float, x: NDArray[np.float64] | None, v: NDArray[np.float64] | None, m: int) -> NDArray[np.float64]:
    """The ``(M, M, M, M)`` two-body tensor of a periodic cell (physicists' order) from its pair densities ``rho`` and their potentials ``phi``, both ``(M^2, points)``: their grid product times ``dv``, rotated by ``x`` (Loewdin) and ``v`` (molecular orbitals) when given (``periodic::finite_size::two_body``)."""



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



def spectrum_magnitudes(amplitudes: NDArray[np.complex128]) -> NDArray[np.float64]:
    """``np.abs`` of complex128 amplitudes, by NumPy's own magnitude formula (``derived::magnitudes``)."""
def echo_peaks(energies: NDArray[np.float64], intensities: NDArray[np.float64], relative_threshold: float) -> NDArray[np.int64]:
    """The positive-energy local maxima at least ``relative_threshold`` times the largest positive-side value (``dynamics::echo_peaks``)."""
def qpe_readout(probabilities: NDArray[np.float64], evaluation: int, lo: float, hi: float) -> dict[str, Any]:
    """``{"phases", "energies", "peaks", "resolution"}`` of a QPE register, the peaks ordered as ``np.argsort(p)[::-1]`` (``dynamics::qpe_readout``)."""
def qpe_ground_overlap(exact: NDArray[np.float64], overlaps: NDArray[np.float64], hartree: bool) -> float:
    """The overlap in the ground eigenspace; ``exact`` in Hartree, or eV when ``hartree`` is false (``dynamics::qpe_ground_overlap``)."""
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
def spin_summary(alpha: int, beta: int) -> tuple[float, int, bool]:
    """``(alpha - beta, |alpha - beta| + 1, alpha != beta)``: the moment, the multiplicity and whether the electrons are spin-polarized (``derived::spin_summary``)."""
def spin_orbital_count(n_spatial: int) -> int:
    """``2 * n_spatial``: the spin-orbitals of ``n_spatial`` spatial orbitals."""
def register_qubits(mapping: str, modes: int) -> int:
    """The qubits ``modes`` spin-orbitals need under ``mapping``: ``modes``, two fewer for ``parity_reduced``; another name raises (``Encoding::register_qubits``)."""
def nao_ae_wall_radii(onset: float, width: float) -> tuple[float, float, float]:
    """``(onset, width, onset + width)`` in Bohr of a confining wall of ``onset`` and ``width`` in Angstrom (``nao_ae::wall_radii``)."""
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
def gate_tally(gates: Sequence[tuple[str, int, int]], skipped: Sequence[str], entanglers: Sequence[str] | None = None) -> tuple[int, int, int]:
    """``(entangling, single, total)`` counts of ``(name, qubits, count)`` gates: names in ``skipped`` are neither; with ``entanglers`` the entangling gates are those named, without any unskipped gate on two qubits (``execution::gate_tally``)."""
def reversed_wire(n_qubits: int, k: int) -> int:
    """The wire of qubit ``k`` in an SDK that numbers its wires from the other end, ``n_qubits - 1 - k``; an index past the register raises (``execution::reversed_wire``)."""
def equal_chunks(total: int, parts: int) -> list[tuple[int, int]]:
    """The ``[start, end)`` bounds of ``parts`` consecutive chunks of ``total // parts`` items each; no parts give none (``execution::equal_chunks``)."""
def qpe_unitary(lo: float, hi: float) -> tuple[float, float]:
    """``(shift, time)`` of the QPE unitary of the window ``[lo, hi]``: ``(-lo, -2 pi / (hi - lo))`` (``dynamics::qpe_unitary``)."""
def qpe_layout(evaluation: int, system: int) -> tuple[int, list[int]]:
    """``(width, system wires)`` of a QPE circuit: the evaluation register first, the system register on the wires after it (``dynamics::qpe_layout``)."""
def state_qubits(amplitudes: int) -> int:
    """The qubits of a state vector of ``amplitudes`` entries, ``n`` for ``2^n``; another length raises (``dynamics::state_qubits``)."""
def sign_phase(sign: float) -> float:
    """The global phase of a Pauli string of real sign ``sign``: ``pi`` for a negative one, else zero (``dynamics::sign_phase``)."""
def fractional_coordinates(cell: NDArray[np.float64], positions: NDArray[np.float64], pbc: Sequence[bool], wrap: bool = True) -> NDArray[np.float64]:
    """The fractional coordinates of ``positions`` in ``cell`` (rows, the same length unit); the periodic ones wrapped into ``[0, 1)`` with ``wrap``. A cell with two zero vectors raises (``geometry::fractional_coordinates``)."""
def repeat_cell(numbers: Sequence[int], positions: NDArray[np.float64], cell: NDArray[np.float64], moments: Sequence[float], repeats: Sequence[int]) -> tuple[list[int], NDArray[np.float64], NDArray[np.float64], list[float]]:
    """``(numbers, positions, cell, moments)`` of the supercell of ``repeats`` cells along the cell vectors, the first repeat slowest (``geometry::repeat_cell``)."""
def neighbor_vectors(cell: NDArray[np.float64], pbc: Sequence[bool], positions: NDArray[np.float64], cutoff: float) -> list[NDArray[np.float64]]:
    """For each atom the ``(m, 3)`` vectors to its neighbors closer than ``cutoff``, periodic images included, ordered by neighbor and then lattice shift (``geometry::neighbor_vectors``)."""
def ase_band_path(cell: NDArray[np.float64], pbc: Sequence[bool], npoints: int, path: str | None = None, points: Sequence[tuple[str, Sequence[float]]] | None = None) -> dict[str, Any]:
    """The band path (the lattice's default for ``None``) or the explicit ``points`` (``(label, fractional)``; no lattice convention is read) sampled with ``npoints`` fractional points shared by segment length: ``kpoints`` ``(n, 3)``, ``distances``, ``vertex_distances``, ``path`` (the labels joined for explicit points), ``labels``, ``special_points`` (every named point of the lattice, or the labeled explicit ones) and ``convention`` (``kpath::interpolate``). Named points on a lattice without a convention raise."""
def fourier_spectrum(signal: NDArray[np.complex128], dt: float, *, elastic: float = 0.0, window: str = "hann") -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """``(energies, amplitudes)``: ``dt fftshift(fft(w (C - elastic)))`` at ``2 pi fftshift(fftfreq(N, dt))``, ``w`` the Hann window or ones (``dynamics::fourier_spectrum``)."""

def grid_step_max_norm(step: NDArray[np.float64]) -> float: ...




