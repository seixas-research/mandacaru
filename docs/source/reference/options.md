(options-reference)=
# Calculator options

Every constructor parameter of `Mandacaru` is keyword-only (except `method`) and is listed
below in signature order. See [the API reference](../api.md) for the calculator methods,
[the methods table](#methods-table) for what each method does, and
[the not-yet-available table](#not-yet-available) for what is not implemented.

Attach directly with `atoms.calc = Mandacaru(...)`. `run(Geometry(...))`
also accepts standalone geometry values. Each calculator owns its resources.
This docstring is the options reference: every constructor parameter is
keyword-only (except `method`) and is listed below in signature order.

Lengths given to the calculator are in Angstrom and energies it reports
through ASE are in eV; Hartree and Bohr appear only where an entry says so.
Results report eV unless `atomic_units=True`.

Selecting the method. `method` picks the calculation and, with it, which
options apply. The classical mean-field methods are `"rhf"`, `"uhf"`,
`"ghf"` and `"dft"`. The quantum methods are `"vqe"` (a fixed
ansatz), `"adapt-vqe"` (the default; the ansatz grows from an operator
pool), `"subspace-vqe"` and `"subspace-adapt-vqe"` (several states at
once), and the architecture searches `"vasqa"` and `"valsqa"`. The
quantum methods start from a Hartree-Fock reference on the same geometry
and basis, build the second-quantized Hamiltonian, map it to qubits and
run the variational solver in Rust. On a structure with any periodic axis
(`atoms.pbc`), `"vqe"`, `"adapt-vqe"`, `"vasqa"`, `"valsqa"`,
`"subspace-vasqa"` and `"subspace-valsqa"` solve the Born-von Karman
supercell of the Gamma-centered `kpts` mesh (the Gamma point alone by
default) and report the energy per primitive cell; `"subspace-vqe"` and
`"subspace-adapt-vqe"` refuse a crystal.

The option groups are: geometry and grid (`atoms`, `grid_spacing`,
`grid`, `kinetic`, `precision`, `parallelization`, `resources`); basis and
pseudopotentials (`basis`, `paw_dataset`); the electronic problem
(`xc`, `spin`, `unrestricted`, `charge`, `n_electrons`,
`scf_options`, `two_body`); the qubit problem
(`mapping`, `active_space`, `sector`, `sparse`, `taper`); the ansatz
(`pool`, `ansatz`, `trotter`, `include_singles`); the optimization
(`optimizer`, `convergence`, `max_iterations`, `gradient`); several
states (`num_states`, `weights`); architecture search (`max_steps`,
`min_length`, `max_length`, `move_weights`, `temperature`,
`length_penalty`, `warm_start`, `replace_start`,
`screen_insertions`, `proposal_temperature`, `proposal`,
`proposal_model`, `record`, `seed`, `replicas`,
`replica_spacing`, `early_reject`, `screen_hamiltonian_terms`,
`strip_zero_operators`, `carry_hessian`); handover between geometries
(`transfer`, `transfer_threshold`, `transfer_steps`,
`update_between_geometries`); circuits and hardware
(`execute_circuits`, `backend_provider`, `device`, `shots`,
`backend_options`, `measurement_budget`); cached problems
(`hamiltonian`, `n_spatial_orbitals`, `num_particles`,
`hamiltonian_format`, `load_hamiltonian`, `save_hamiltonian`,
`native_model`, `checkpoint`, `resume`, `load_crystal`,
`save_crystal`); crystals (`kpts`, `smearing`,
`periodic_scf_options`, `symmetry`); forces
(`project_translation`); and reporting (`atomic_units`, `trace`,
`txt`, `profile`).

A bad value, or a combination the calculator cannot honor, raises: most
checks run in the constructor, a few need the geometry or the SCF and run
in `run()`. An option that belongs to a different method is not always
refused: where the entry below says "ignored" the value is accepted and has
no effect. Check the method before relying on such an option.

## Parameters

### `method`

*str, default "adapt-vqe"*

One of `"rhf"`, `"uhf"`, `"ghf"`, `"dft"`, `"vqe"`,
`"adapt-vqe"`, `"subspace-vqe"`, `"subspace-adapt-vqe"`,
`"vasqa"`, `"valsqa"`, `"subspace-vasqa"`,
`"subspace-valsqa"`. Anything else raises `ValueError` naming
the available methods. `"ghf"` forces are analytic on a PAW-LCAO molecule
(`NotImplementedError` on an all-electron basis). `"subspace-*"` give
the forces of one eigenstate (`forces(root=...)`). Forces exist for
the other methods on a molecule, with `kinetic="spectral"`, no
circuit execution, no `taper=True` and no periodic cell. A periodic
geometry runs `"dft"`, and `"vqe"`,
`"adapt-vqe"`, `"vasqa"`, `"valsqa"`, `"subspace-vasqa"` and
`"subspace-valsqa"` on its Born-von Karman
supercell (see below); the other methods refuse it. The
classical methods refuse `shots`, `execute_circuits=True`,
`backend_provider`, `device`, `backend_options` and
`measurement_budget` (`ValueError`, since they have no quantum
state to measure), and they refuse `hamiltonian`, `load_hamiltonian`
and `native_model` (`ValueError`: a mean-field calculation needs a
geometry or a cached crystal).

### `atoms`

*ase.Atoms, optional*

Attach the calculator to this object (`atoms.calc = self`); the same
as assigning `atoms.calc` afterwards. Positions and cell are in
Angstrom. A molecule needs a nonzero cell (for example
`atoms.center(vacuum=3.0)`) to define the real-space box, or an
explicit `grid`; otherwise `run()` raises `ValueError` ("molecular
integration requires a nondegenerate cell or an explicit grid"). If any
direction is periodic the periodic route is taken (see `kpts`). The
sum of the ASE initial magnetic moments sets the number of unpaired
electrons (rounded to an integer); with zero moments an odd electron
count gives one unpaired electron. Moments given as one 3-vector per
atom (`(N, 3)`, a noncollinear start) run spinor Kohn-Sham
(`method="dft"`; another method raises `NotImplementedError`): the
collinear state with the moments' lengths is turned per atom to its
moment's direction. A crystal on a spin-orbit dataset (`lda-fr`,
`pbe-fr`) takes the same vectors as the start of its noncollinear
magnetization (its magnetic group keeps the operations that map the
moment vectors onto themselves); on any other dataset a crystal
raises `NotImplementedError`.

### `hamiltonian`

*Fermion, PauliSum or native PauliOperator, optional*

A Hamiltonian to minimize instead of one built from a geometry, for
the quantum methods, run without a geometry. It needs
`n_spatial_orbitals` and `num_particles` (`ValueError` if either
is missing). A `Fermion` is taken over `2 * n_spatial_orbitals`
spin-orbitals and mapped with `mapping`; a `PauliSum` or a native
`PauliOperator` is used as the qubit operator directly (Hartree).
Mutually exclusive with `load_hamiltonian`, `native_model` and
`load_crystal`. Any other type raises `TypeError` at `run()`.

### `n_spatial_orbitals`

*int, optional*

Number of spatial orbitals of the supplied `hamiltonian` (the register
has `2 * n_spatial_orbitals` qubits, two fewer for
`mapping="parity_reduced"`). Used together with `hamiltonian` (and by
the `n_qubits` property before a run); has no effect on a calculation
that does not supply one.

### `num_particles`

*tuple of int, optional*

`(n_alpha, n_beta)` electron counts of the supplied `hamiltonian`;
they fix the reference determinant and the particle sector. Used together
with `hamiltonian` (and by the `num_particles` property before a
run); has no effect on a calculation that does not supply one.

### `hamiltonian_format`

*{None, "json", "parquet"}, default None*

File format of `save_hamiltonian`. Any other value raises
`ValueError`. For a run from a geometry, `None` writes the native
JSON snapshot unless the path ends in `.parquet` or `.pq`; for a run from a
supplied `hamiltonian` or `load_hamiltonian` alone, `None` follows
the file extension and falls back to Parquet. Reading is by content,
not by name: `load_hamiltonian` recognizes a Parquet file by its magic
bytes.

### `basis`

*str or dict, default "HAO"*

The basis. A name, a dict with a `"name"` key and options, or a
mapping from element (symbol, atomic number or `"*"`) to such a name
or dict, to mix bases per element. Names: `"HAO"` (hydrogenic atomic
orbitals; the only option is `virtual_orbitals`), `"NAO"` (options
`size` with default `"DZP"`, `r_c` in Bohr, `n_grid` with
default 2000, `energy_shift` in eV with default 0.03, which sets the
default `r_c` as pi over the square root of twice the shift in
Hartree, and `zeta_split`), `"NAO-AE"` (all-electron numerical
orbitals; options `tier`, `onset` and `width` in Angstrom,
`scale`, `extra`, `linear_dependence_tol`, `tail_norm`,
`points`, `r_max`), a Gaussian recipe name such as `"STO-3G"` (no
extra options), and the pseudopotential families `"PAW-LCAO"` and
`"UPAW-LCAO"`. An unknown name or option raises `ValueError` or
`TypeError` at construction. The PAW-LCAO and UPAW-LCAO dict options
are: `size` (one of SZ, SZP, DZ, DZP, DZ2P, TZ, TZP, TZ2P, QZ, QZP,
QZ2P, or an `(n_zeta, n_polarization)` pair; default `"SZ"`);
`zeta_split` (`"first_zeta"`, the default, or `"last_zeta"`; a
number or list in (0, 1) sets custom tail norms for `"first_zeta"`);
`paw_dataset` (the dataset folder, see the parameter of the same
name); `filter_cutoff` (default `"auto"`: a Fourier filter at the
Nyquist wave-vector of the grid; `False` or `None` switches it off;
a positive number is a kinetic-energy cutoff in eV); `energy_shift`
(eV, default 0.1, confines each orbital; `None` keeps the free-atom
orbital); `confinement_potential` (a pair: amplitude in Hartree and
inner radius as a fraction of the cutoff radius, default (12.0, 0.6));
`polarization_method` (`"gaussian"` or `"orbital"`);
`projector_basis` (`"raw"`, the default, or `"dual"`); and
`diffuse` (diffuse shells; molecules only, a crystal raises).
PAW-LCAO needs the pseudopotential library (`MANDACARU_PAW_PATH`);
without it the calculation raises `LibraryPathError`. A spin-orbit
dataset (`lda-fr`, `pbe-fr`) runs spinor (noncollinear) Kohn-Sham
with the spin-orbit term, for a molecule and for a crystal, with
`method="dft"`. A molecule also runs `"ghf"` and the quantum
methods (`"vqe"`, `"adapt-vqe"`) on the spinor reference;
`"rhf"` and `"uhf"` raise `NotImplementedError`. A crystal
accepts only PAW-LCAO or UPAW-LCAO (`NotImplementedError` at
`run()`).

### `grid_spacing`

*float, default 0.2*

Real-space grid spacing in Angstrom; must be positive and finite
(`ValueError`). Used when no explicit `grid` is given. For the
crystal route it sets the grid of the cell.

### `precision`

*{"float32", "float64"}, default "float64"*

Storage precision of the large arrays; any other value raises
`ValueError`. `"float64"` stores float64 reals and complex128
complex numbers. `"float32"` stores float32 reals and complex64
complex numbers for: the stored sampled orbitals (with the r2SCAN
orbital gradients), the Bloch orbitals of a crystal and the state
vector of every quantum method. These stay float64 under both
values: the Poisson/FFT workspace, the Cholesky factors and the
two-body model, the one-body, overlap and every other small matrix, the
SCF and DIIS iteration, the Hamiltonian coefficients, and every sum
over many float32 terms.
The Python assembly of the crystal Bloch matrices is float64 and
dominates a crystal's process memory until its port to Rust. Savings
are not stated here: measure the context peak and the process RSS of
your own system. Float32 changes the numbers at the level the
accuracy gates measure, and a setting it cannot resolve raises
`ValueError` naming the floor instead of running: an optimizer
`tol` or an ADAPT `convergence["energy"]` below the energy floor
(`FLOAT32_ENERGY_FLOOR_HA`) and an ADAPT `convergence["gradient"]`
below the gradient floor (`FLOAT32_GRADIENT_FLOOR`) of the Rust
extension; an optimizer `tol` left unset resolves to the energy floor
(it is `1e-12` in float64) and is written in the optimization setup
of the run log. Refused with
`ValueError`: forces of a quantum method (the analytic variational
force, with its orbital response and Z-vector correction, is
implemented and gated in float64 only; the analytic forces of the
classical methods, all-electron and PAW-LCAO, are allowed), the forces and stress of a crystal (the
analytic derivative engines read float64 data only), `load_crystal` with a precision other than
the one stored in the file, and `hamiltonian`,
`load_hamiltonian` or `native_model` on a circuit device
(`shots > 0` or a hardware device), which holds neither orbital
samples nor a state vector. The precision is written once, in the
`[BASIS]` block of the run log.

### `grid`

*mandacaru.integrals.grid.Grid or native SpatialGrid, optional*

An explicit real-space grid that replaces the one built from the cell
and `grid_spacing`. With it the atoms need no cell. The first force
evaluation freezes the grid in use so that displaced geometries share
it.

### `parallelization`

*dict, optional*

The processor layout `{"kpts": k, "bands": b, "threads": t}`: `k`
groups of k-point (and spin channel) tasks of a crystal, each split
into `b` groups of states, each running its kernels on `t`
workers. The processor count is `k * b * t`; a missing key is 1,
and outside the k-point tasks (the setup, the grid fields) every
kernel runs on all of them. Results are the same, bit for bit, on
every layout and every processor count. Omitted, the calculation runs
the `auto` layout on `n` processors, `n` being
`MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, then the
hardware's threads: each k-point region of a crystal takes as many
lanes as it has tasks, up to `n`, with an equal share of the
processors each, and fewer lanes when the memory budget holds fewer
(never an error that one lane would not raise). An unknown key or a
non-integer raises `TypeError`, a value below 1 or above 1024
processors in all `ValueError`. `kpts` or `bands` above 1 with
a method other than `"dft"`, or on a structure with no periodic
axis, raises `ValueError`; `kpts` above the crystal's k-point
tasks (irreducible k-points times spin channels) raises `ValueError`
at `run()`, naming the largest that fits, and tasks that do not fit
in `memory_limit_bytes` raise `MemoryError` naming the largest
`kpts` that does. `bands` groups the occupied states of a crystal's
exact exchange, so above 1 it needs a hybrid (`xc="hse06"`, else
`ValueError`); band groups that do not fit in `memory_limit_bytes`
raise `MemoryError` naming the largest `bands` that does. Not
allowed together with `native_model` (`ValueError`).

### `resources`

*dict, optional*

Per-calculator allocation, with keys `memory_limit_bytes` (default
34359738368, that is 32 GiB), `disk_offload_bytes` (the size from which a periodic
calculation keeps its bulk arrays, such as the Bloch orbital stacks,
in a scratch folder on disk instead of memory: default 8 MiB, `0`
offloads every one) and `scratch_dir` (parent directory for both
Python scratch and native archived arrays). An unknown key raises
`TypeError`; `threads` raises `ValueError`, the processors being
`parallelization`. A calculation that needs more memory than the limit
raises `MemoryError` at `run()`. Not allowed together with
`native_model`, which carries its own context (`ValueError`).

### `xc`

*str, optional*

Exchange-correlation functional, one of `"lda"`, `"pbe"`,
`"r2scan"`, `"hse06"`, `"pbe+rvv10"`, `"r2scan+rvv10"`; anything
else raises `ValueError`. `None` means `"lda"`. Used by
`method="dft"` only; any other method given an `xc` raises
`ValueError` (an `"rhf"` run with `xc="pbe"` is refused). It also
chooses the default PAW-LCAO dataset folder (`pbe-sr` for PBE, HSE06
and r2SCAN, `lda-sr` otherwise); a dataset generated with another
functional triggers a warning. A crystal supports every one of them;
`"hse06"` runs on the k mesh halved by time reversal alone (see
`symmetry`), with or without spin-orbit coupling; its forces and
stress are analytic (Rust).
`"r2scan"` and `"rvv10"` crystals have analytic forces and stress,
unpolarized, spin-polarized and with spin-orbit coupling. With
`load_crystal` a different `xc` raises `ValueError`.

### `vdw`

*str or bool, optional*

Van der Waals dispersion correction, `"rvv10"` or `"ts"`
(Tkatchenko-Scheffler method). For `"rvv10"`, it is
appended to the exchange-correlation functional for supported
functionals (e.g. `xc="r2scan", vdw="rvv10"` becomes
`"r2scan+rvv10"`). Used by `method="dft"` only.

### `spin`

*bool, default False*

Request an unrestricted (spin-polarized) Kohn-Sham calculation. It is
the same switch as `unrestricted` (the two are combined with "or")
and has an effect only for `method="dft"` (molecule and crystal).
The other methods choose open or closed shell from the electron count
and the initial magnetic moments, and ignore it. A non-boolean raises
`TypeError`. A crystal with nonzero initial magnetic moments
automatically calculates with `spin=True` (unrestricted Kohn-Sham)
for `method="dft"`, matching molecular behavior (a spin-orbit dataset
takes its moments as the noncollinear start and needs neither).

### `unrestricted`

*bool, default False*

Same as `spin`; either one set to `True` selects unrestricted
`method="dft"`. A molecule with unequal alpha and beta counts or a
crystal with nonzero initial magnetic moments is unrestricted
regardless. Non-boolean raises `TypeError`.

### `charge`

*int, default 0*

Total charge. The electron count is the sum of the nuclear charges (the
dataset valence charges for PAW-LCAO) minus `charge`. A non-integer
raises `TypeError`. `method="rhf"` with an odd electron count
raises `ValueError` at `run()`; use `"uhf"`.

### `n_electrons`

*int, optional*

Total electron count, overriding the count above; `charge` is not
subtracted when this is given. A count that does not fit the basis, or
has the wrong parity for the initial magnetic moment, raises
`ValueError` at `run()`. The crystal route refuses it
(`ValueError`): its electron count follows the datasets and
`charge`.

### `scf_options`

*dict, optional*

Options of the molecular Hartree-Fock or Kohn-Sham SCF: `max_iterations`
(default 300), `tolerance` (default 1e-9), `diis` (default
`True`) and `guesses` (default 3, how many staged starting guesses
the SCF may try). An unknown key raises `TypeError` at `run()`. A crystal
refuses it (`ValueError`); use `periodic_scf_options`.

### `optimizer`

*str or dict, optional*

The classical optimizer of the quantum methods; the mean-field methods
ignore it. A string is the method name; a dict has the keys `method`,
`maxiter`, `maxfev`, `tol` and `track_best`, and any other key
raises `ValueError`. The method is one of `"SPSA"`, `"COBYLA"`,
`"Nelder-Mead"`, `"SLSQP"`, `"BFGS"`, `"L-BFGS"` and `"CG"`,
and nothing else (`ValueError`). Defaults when a key is absent:
method `"SLSQP"`, `maxiter` 2000, `tol` 1e-12, `maxfev` 5000,
`track_best` `True`. With `shots > 0` the default is instead the
strict two-evaluation SPSA with `maxiter` 100, `tol` `None` and
`track_best` `False`; it costs `2 * maxiter + 1` energy
evaluations, each a job on a processor. On a shot-based energy
`"SLSQP"`, `"BFGS"`, `"L-BFGS"` and `"CG"` are refused
(`ValueError`) because they difference the energy at tiny steps;
use `"SPSA"` or `"COBYLA"`. On a shot-based fixed-ansatz run
whose optimizer could exceed the provider's run budget, `run()` raises
`RunBudgetExceeded` before any job is queued.

### `mapping`

*{"jordan_wigner", "parity", "bravyi_kitaev", "parity_reduced"}, optional*

Fermion-to-qubit mapping of the quantum methods. `None` means
`"jordan_wigner"`. `"parity_reduced"` removes two qubits (the
register has `2 * M - 2` qubits for `M` spatial orbitals) and is
refused by the `"spin-orbit"` pool at `run()`. Anything else raises
`ValueError`. With `load_hamiltonian` a mapping that disagrees with
the cached one raises `ValueError`; a crystal raises `ValueError`
for any explicit mapping. The classical methods ignore it.

### `active_space`

*dict, optional*

Reduce the molecular Hamiltonian to an active space before mapping. A dict with the keys:
`method` (`"energy"`, the default, orders the orbitals by SCF energy; `"mp2"` ranks by
MP2 natural-orbital occupation on a Hartree-Fock reference, closed or open shell;
`"dlpno-mp2"` does the same, closed shell only), `orbitals` (a count of spatial
orbitals, a list of orbital indices, or `{"occupied": n, "virtual": n}`), `frozen` (a
count, a list of doubly occupied orbital indices, or `"auto"` for the element-based frozen
core, which is zero for a PAW-LCAO basis), `threshold` (an occupation threshold in (0, 2),
or `True` for 1e-3; MP2 ranking only), `symmetry` (`True` keeps degenerate orbital
sets whole; closed shell only), `correlating_pairs` (`True` keeps the correlating
partner of every active doubly occupied orbital active; not together with `symmetry`) and,
for `"dlpno-mp2"` only, `pno_cutoff` (>= 0, default 1e-8), `full_domains` (default
`False`) and `amplitude_tolerance` (> 0, default 1e-8). A force on a `"dlpno-mp2"`
space needs `pno_cutoff=0`, `full_domains=True`, `amplitude_tolerance <= 1e-12` and no
`frozen`, and raises `NotImplementedError` otherwise (the energy does not). A bad key or
value raises `ValueError` at `run()`. `None` keeps every orbital. A crystal takes it
(`method="energy"` only under `crystal_orbitals="k-space"`), and the classical methods
ignore it. Occupied orbitals must be frozen or active; the active space must be nonempty.
On a spin-orbit molecule (a spinor reference) the unit is the Kramers pair of consecutive
spinors: `orbitals` and `frozen` count or index pairs, `method="energy"` only, and a
selection that cuts an exactly degenerate group of spinors raises `NotImplementedError`.

### `load_hamiltonian`

*path, optional*

Read a cached qubit Hamiltonian (written by `save_hamiltonian`, JSON
or Parquet) instead of building one; run it without a geometry. The
file fixes the mapping and the particle numbers. Quantum methods only.
Mutually exclusive with `hamiltonian`, `native_model` and
`load_crystal` (`ValueError`).

### `save_hamiltonian`

*path, optional*

Write the molecular Hamiltonian (after the active-space reduction) to
this path when the run starts, in the format of `hamiltonian_format`.
Written by any method that has a geometry, including the classical
ones. A crystal refuses it (`ValueError`); use `save_crystal`.

### `native_model`

*mandacaru._native.MolecularModel, optional*

A molecular model taken from an earlier result (`result.hamiltonian`)
to minimize without a geometry. The calculator reuses the context of
the model, so `resources` and `parallelization` must not be given. The type is not
checked at construction: anything else fails with `AttributeError`.
Quantum methods only; mutually exclusive with `hamiltonian`,
`load_hamiltonian` and `load_crystal`.

### `checkpoint`

*path, optional*

Write the final wavefunction checkpoint (ansatz indices, parameters,
energy and termination status) to this path at the end of a quantum
run, and during it with `checkpoint_every`. A `"subspace-*"`
checkpoint also stores the state weights and energies. The classical
methods ignore it.

### `checkpoint_every`

*int, optional*

Also write `checkpoint` during the run (`vqe` and `adapt-vqe`).
`adapt-vqe` writes it after every `checkpoint_every` accepted growth
steps. `vqe` writes the best point so far after every
`checkpoint_every` cost evaluations. A mid-run checkpoint's status
says `"complete": false`, and `resume=` continues from it.
Each write is atomic, so an interrupted run leaves the last whole
checkpoint. It needs `checkpoint=` and a positive integer
(`ValueError`); `None` (default) writes only the final checkpoint.

### `resume`

*path, optional*

Continue a fixed-ansatz or ADAPT run from a checkpoint file written
by `checkpoint`; a `"subspace-*"` run needs a checkpoint of the
same method and weights (`ValueError`). The architecture searches
raise `NotImplementedError` at `run()`; `transfer=True`
together with `resume` raises `ValueError`.

### `transfer`

*bool, default False*

Carry the optimized ansatz from the previous geometry of this
calculator to the next one (for relaxations and scans), accepted only if
its overlap confidence reaches `transfer_threshold`. Requires
`"adapt-vqe"`, `"vasqa"` or `"valsqa"`, local native execution
(no circuit execution) and a fresh run without `resume`; otherwise
`ValueError`. A non-boolean raises `TypeError`.

### `transfer_threshold`

*float, default 0.9*

Confidence in [0, 1] a carried ansatz must reach to be accepted
(`ValueError` outside the range). Ignored without `transfer`.

### `transfer_steps`

*int, optional*

Number of search steps spent on a carried ansatz. Needs
`transfer=True` and `"vasqa"` or `"valsqa"`; a negative or
non-integer value raises `ValueError`.

### `update_between_geometries`

*bool, default False*

`"valsqa"` only (`ValueError` otherwise): record that the proposal
model is meant to be updated between geometries. The graph model is
carried unchanged; its training is offline.

### `pool`

*{"fermionic", "qubit", "qeb", "ceo", "ceo-ovp", "spin-orbit", "spin-orbit-generalized"}, optional*

The operator pool: fermionic excitations, qubit excitations, qubit
excitation-based operators, coupled exchange operators (`"ceo"` and
its `"ceo-ovp"` variant) or spin-orbit-mixing excitations (of the
reference, `"spin-orbit"`, or of every spinor pair and quadruple,
`"spin-orbit-generalized"`).
Anything else raises `ValueError`. `None` (the default) chooses by
method: `"ceo"` for the growing ADAPT methods (`"adapt-vqe"` and
`"subspace-adapt-vqe"`) and `"fermionic"`
for every other quantum method; an explicit value always wins. The
table is `METHODS[method].default_pool` in `specifications.py`.
The fermionic pool can stop above the exact energy where the `"ceo"`
pool does not (the 4-cell metallic H chain, 0.0196 eV). `"ceo"` is
generalized over every spin-orbital quadruple, so its size grows as the
fourth power of the register: at 50 qubits (one electron) it has 588,300 generators
and a shot-based gradient step needs about 7.8 million Pauli
observables (`measurement_budget` refuses that by default, in
seconds: the planning stops as soon as the distinct strings pass the
ceiling), where `pool="fermionic"` or
`"qeb"` stays within a budget sized for the run. For `"vqe"`
the pool supplies the generators of the fixed ansatz.
`ansatz="hva"` requires `"fermionic"`, which `"vqe"` already
defaults to. The classical methods have no pool and refuse it
(`ValueError`). On a spinor model (a molecule on a spin-orbit
dataset) the default is `"spin-orbit-generalized"` for the growing
ADAPT methods and `"spin-orbit"` for the others: the
spin slots of a spinor are not spins, so the pools that keep the spin
of an excitation (`"fermionic"`, `"qeb"`, `"ceo"`, `"ceo-ovp"`)
raise `NotImplementedError` there, the `"ceo"` pool stopping
5.0e-4 Ha above the exact ground state of HBr. `"qubit"` is allowed.
A subspace method on a spinor model needs `"spin-orbit-generalized"`
(one ansatz grows over several references; the excitations of the
first reference stop 2.7e-3 Ha above the exact excited levels), so
`"subspace-vqe"`, `"subspace-vasqa"` and `"subspace-valsqa"`
raise `NotImplementedError` with their default pool.

### `ansatz`

*str or dict, default "uccsd"*

`"uccsd"` (the pool excitations) or `"hva"` (a Hamiltonian
variational ansatz). Anything else raises `ValueError`. A dict must
carry `"name"`; for `"uccsd"` it may carry nothing else. `"hva"`
accepts `layers`, `evolution` (`"exact"` or `"trotter"`),
`order` (1 or 2), `steps` and `seed_angle`; another key raises
`ValueError`. `"hva"` requires `method="vqe"` and
`pool="fermionic"` (`ValueError`), and turns `sector` off and
`trotter` on by default.

### `trotter`

*bool, default False*

Apply the ansatz as an ordered product of operator exponentials, the
form a circuit implements, instead of the exponential of the sum of the
generators. The calculator turns it on regardless of this value for
`ansatz="hva"`, circuit execution, `"vasqa"` and `"valsqa"`;
an ADAPT ansatz is always recorded (checkpoint, final state) in
product form. A non-boolean raises
`TypeError`.

### `include_singles`

*bool, default True*

Include single excitations in the pool. A non-boolean raises
`TypeError`.

### `sector`

*bool, optional*

Restrict the simulation to the Hilbert-space sector with the target
electron numbers. `None` chooses automatically: on unless the pool
is `"qubit"` or `"spin-orbit"`, or the ansatz is `"hva"`, or
`taper=True`. Any
value other than `True`, `False` or `None` raises `TypeError`.

### `sparse`

*bool, default False*

Apply the Hamiltonian as a sparse matrix in the native solver. A
non-boolean raises `TypeError`.

### `taper`

*bool, default False*

Remove the $Z_2$ symmetries of the qubit Hamiltonian from the
register, one qubit per independent symmetry (`"vqe"`, `"adapt-vqe"`
and the `"subspace-*"` methods; other methods raise `ValueError`). The
symmetries are read off the Hamiltonian as the mapping wrote it, so the
spatial parities of the molecule are found beyond the two particle-number
parities that `mapping="parity_reduced"` removes. The sector is the one
that holds the reference determinant; the energy equals the untapered one
and the density matrices are read from the state lifted back to the
fermionic register. Pool generators that do not commute with the
symmetries are dropped (they cannot act in the reference's sector) and
listed in the run log. A tapered calculation simulates the whole tapered
register, so `sector=True` raises `ValueError` (`None` resolves to
`False`), as do `ansatz="hva"`, `transfer=True` and
`save_hamiltonian`; the `"spin-orbit"` and `"qubit"` pools, which
need the untapered register, raise at `run()`. The excited states of
the `"subspace-*"` methods are the ones in the reference's symmetry
sector. Density matrices need the `2**n` fermionic-register state: they
are refused on a shot-based run. A Hamiltonian with no symmetry beyond the
identity runs untapered, and the run log says so. A non-boolean raises
`TypeError`.

### `convergence`

*dict, optional*

ADAPT stopping criteria, with keys `gradient` (largest pool gradient,
in Hartree units, default 1e-3) and `energy` (energy tolerance of the growth
loop, always in eV even with `atomic_units=True`, default 1e-3); `None` as a value switches that test off. Any other key
raises `ValueError`. Ignored by the fixed-ansatz methods.

### `max_iterations`

*int, default 50*

Maximum number of growth steps of an ADAPT run. A step adds one
operator, or two for a coupled exchange step of the `"ceo"` pool, so
`num_operators` can exceed it. This is the growth limit, not the
optimizer's `maxiter`.

### `quenching`

*bool, default True*

Whether every parameter is re-optimized after each change (`vqe` and
`adapt-vqe`; another method given `False` raises `ValueError`).
`True` is standard ADAPT-VQE and VQE: each growth step optimizes all
parameters jointly, warm-started with the new angles at zero.
`False` optimizes only what changed. ADAPT varies the newly appended
parameters with every earlier one frozen at its optimum. VQE sweeps
its parameters once, one at a time in order. Each step is cheaper, and
the energy is an upper bound to the joint optimization's. Not a
boolean: `TypeError`.

### `tetris`

*bool, default False*

TETRIS-ADAPT-VQE (`adapt-vqe` only). Each growth step appends the
operator of largest gradient, then every further one, in descending
gradient order, whose qubit support is disjoint from those already
taken. The step stays one circuit layer, and the ansatz grows in fewer
steps. `max_iterations` still counts growth steps.

### `prune`

*bool, default False*

Pruned-ADAPT-VQE (`adapt-vqe` only). After each growth step's
optimization, one operator is removed: the one ranked first by
`exp(-10 x) / theta**2` (`x` its relative position, the newest
never), when `|theta|` is below a tenth of the mean amplitude of the
last four. The remaining parameters are not re-optimized.
`result.pruned_operators` lists `(step, label)` of each removal.
Neither option applies to a resumed or transferred ansatz
(`ValueError`); neither is a boolean: `TypeError`.

### `weights`

*sequence of float, optional*

Weights of the states in the subspace methods, one per state, positive
and finite (`ValueError` at construction) and strictly decreasing
(`ValueError` from the solver at `run()`). Default
`num_states, ..., 2, 1`. Validated for every method but used only by
`"subspace-vqe"` and `"subspace-adapt-vqe"`.

### `num_states`

*int, default 2*

Number of states of the subspace methods. A value below 1 or a
non-integer raises `ValueError`. Used only by `"subspace-*"`.

### `atomic_units`

*bool, default False*

Report results in Hartree and Bohr instead of eV and Angstrom. ASE
properties (`get_potential_energy`) remain in eV. Also sets the unit
of the search `temperature` and `length_penalty`. A non-boolean
raises `TypeError`.

### `trace`

*bool, default False*

Print the structured run log to standard output. A non-boolean raises
`TypeError`.

### `txt`

*path, optional*

Write the structured run log to this file. Independent of `trace`.

### `gradient`

*str, default "analytic"*

Vestigial. The native solver supports only the analytic gradient, so the
only accepted value is `"analytic"`; any other value raises
`ValueError`.

### `profile`

*bool, optional*

Whether the per-step ADAPT iteration records include circuit metrics
(CNOT count and depth). `None` computes them for registers of at
most 12 qubits only; `True` always, `False` never. Anything else
raises `TypeError`.

### `execute_circuits`

*bool, optional*

Evaluate energies by building circuits and running them through the
SDK provider instead of the native state-vector solver. `None`
resolves to `True` when `backend_provider` names a non-Qiskit
provider and to `False` otherwise. Circuit execution is on whatever
this says when `shots > 0` or `device` is not `"AER_simulator"`,
so `False` never overrides those. It removes forces; the
`"subspace-*"` methods raise `NotImplementedError` at `run()`,
the architecture searches raise `NotImplementedError` at `run()`,
and `transfer` refuses it. A non-boolean, non-`None` value raises
`TypeError`; `True` on a classical method raises `ValueError`.

### `backend_provider`

*{"qiskit", "braket", "cirq"}, optional*

The quantum SDK that builds and runs the circuits (aliases such as
`"ibm"`, `"aws"` and `"google"` are accepted). `None` uses
the provider of `device`, else `"qiskit"`. An unknown name raises
`ValueError`, as does a provider that disagrees with the device.
The Cirq provider runs exact simulation only: it refuses `shots > 0`
(`ValueError`) and takes no `backend_options`. Classical methods
refuse it.

### `device`

*str, default "AER_simulator"*

Where the circuits run. `"AER_simulator"` is the local ideal
simulator and keeps the native state-vector numerics. Other names
are Braket devices (`"braket-local"`, `"braket-sv1"`,
`"braket-dm1"`, `"braket-tn1"`, `"braket-ionq-aria"`,
`"braket-ionq-forte"`, `"braket-iqm-garnet"`,
`"braket-rigetti-ankaa"`), `"ibm-quantum"` (the least busy IBM
processor), `"fake_<name>"` (a local rehearsal of an IBM processor,
for example `"fake_kingston"`), `"AER_mps"` (Aer's matrix-product-state
simulator for circuits too wide for a state vector; sampled, with an
optional `max_bond_dimension` in `backend_options`) and
`"ibm_<name>"` (a real IBM processor). An unknown name raises
`ValueError`. A fake or real processor and `"AER_mps"` require
`shots > 0` (`ValueError`). On an `ibm_*`
device the optimization itself runs on the hardware, one job per
energy evaluation. Classical methods refuse any device other than the
default.

### `shots`

*int, default 0*

Measurement shots per energy. `0` is the exact local expectation
value; `> 0` is a measured energy through the circuit provider and
every QPU needs it. A non-integer positive value
raises `ValueError`. A negative value is refused (`ValueError`)
only when a circuit provider or device is configured; otherwise it is
accepted silently and behaves as 0. A shot-based run keeps classical memory polynomial in
the qubit count: its problem is built register-free, from Pauli operators only (no
state vector, basis or matrix, up to 50 qubits), so the result has no state and
density matrices, orbitals, forces, `sparse=True` and the subspace methods refuse
it with an error naming the operation. For ADAPT it measures the pool gradients on
the device; a fixed-ansatz run with a derivative-free optimizer reports no final
gradient (NaN). Classical methods refuse it. See `optimizer` for the
default optimizer and the refused ones.

### `backend_options`

*dict, optional*

Keyword options of the provider; `device` and `shots` are supplied
by the constructor and must not be repeated. Qiskit takes `instance`,
`token`, `channel`, `optimization_level` (default 3),
`estimator_options`, `physical_qubits`, `seed`,
`max_bases_per_job`, `enable_fractional_gates` and `run_budget`.
Braket takes `s3_folder`, `poll_timeout_seconds` and
`run_budget`. Cirq takes none. An unknown key raises `TypeError`.
`run_budget` is the run-wide limit on `jobs` and `total_shots`;
it is on by default for processors (`jobs` 250, no shot ceiling) and
`False` switches it off. Giving `backend_options` without a circuit
provider, device or `shots` raises `ValueError`.

### `measurement_budget`

*bool or dict, optional*

The ceilings checked before a shot-based measurement is queued, with the keys
`observables` (default 50000), `bases` (default 10000),
`circuit_instances` (default 2000000) and `total_shots` (default
none). `None` or `True` use the defaults, `False` switches the
checks off, and a dict overrides the keys it names (a value of
`None` disables that one check). An unknown key raises
`ValueError` at construction; exceeding a ceiling raises
`ValueError` at `run()`. Without a circuit provider, device or
`shots` it raises `ValueError`.

### `measurement_scheme`

*{"qwc", "double-factorized"}, default "qwc"*

How a circuit run measures the energy of `method="vqe"` or
`"adapt-vqe"`. `"qwc"` measures the Pauli terms of the qubit
Hamiltonian in qubit-wise commuting groups (`O(M^3)` bases).
`"double-factorized"` measures it in the `L + 1` bases of the
double factorization of the molecular integrals (`O(M)` bases):
after a Givens network of the ansatz register, one computational-basis
measurement answers for a whole squared one-body operator. The energy
equals the commuting-group energy up to the leaf truncation (below
`1e-11` Ha for H2 and LiH in the `HAO` basis; the run reports the
discarded tensor norm in `problem.factorized_measurement`); each basis is its own circuit, so an energy
costs `L + 1` circuits and `(L + 1) x shots` shots, sent as one job by the
Qiskit provider and as one task per basis on Braket, which
`measurement_budget` and `backend_options["run_budget"]` check
before the first job. The pool gradients of `"adapt-vqe"` stay on
the commuting groups. It needs a circuit device (`shots > 0`, a
hardware or fake device, or `execute_circuits=True`) and molecular
integrals: a supplied or loaded Hamiltonian, a mapping other than
Jordan-Wigner, `taper=True`, `ansatz="hva"`, a spinor or complex
model and a crystal raise `ValueError`; for the other methods the
option raises `ValueError`. An unknown name raises `ValueError`.

### `max_steps`

*int, optional*

Length of the architecture-search chain, in edits. `"vasqa"` and
`"valsqa"` only: setting it for any other method raises
`ValueError`. Those two methods default to 200.

### `min_length`

*int, default 0*

Smallest ansatz length. The search starts from the empty sequence, so
only `0` is accepted (`ValueError`) by the search methods; ignored
by the others.

### `max_length`

*int, default 20*

Largest number of operators in a searched ansatz; a positive integer
(`ValueError`). Ignored outside the search methods.

### `move_weights`

*dict, optional*

Relative frequency of the edit moves, with keys from `insert`,
`delete` and `replace`; moves not named get weight 0. `None`
weights all three equally. Another key (`swap` included: there is no
swap move) raises `ValueError`. A deletion or a replacement picks
its position by importance: the operator whose re-insertion gradient
is smallest is the most likely to go. Ignored outside the search
methods.

### `temperature`

*float or dict, optional*

Acceptance temperature of the search in the energy unit of the
results (eV, or Hartree with `atomic_units=True`). A number is
constant; a dict with exactly `initial` and `final` anneals.
`None` anneals from 0.1 eV to 0.001 eV. Ignored outside the search
methods.

### `length_penalty`

*float, default 0.0*

Energy penalty per operator in the search objective, in the energy unit
of the results. Ignored outside the search methods.

### `warm_start`

*bool, default True*

Start each re-optimization from the parameters already found. A
non-boolean raises `TypeError`. Ignored outside the search methods.

### `replace_start`

*{"zero", "inherit"}, default "zero"*

Starting parameter of an operator introduced by a replace move: zero
or the replaced operator's value. Anything else raises `ValueError`.
Ignored outside the search methods.

### `screen_insertions`

*int, default 0*

Number of candidate insertions screened by gradient before one is
tried; 0 disables screening. It records its measurements, so it needs
a `record` directory (`ValueError` without one). Used with the
search methods; for any other method a nonzero value raises
`ValueError`.

### `proposal_temperature`

*float, default 0.1*

Temperature of the gradient-weighted proposal distribution. Ignored
outside the search methods.

### `proposal`

*{"gradient", "uniform"}, default "gradient"*

How edits are proposed; anything else raises `ValueError` for the
search methods. Ignored outside them.

### `proposal_model`

*path or object, optional*

`"valsqa"` only (`ValueError` for any other method, including
`"vasqa"`): a trained proposal model, or its file. `None` looks
for the model file in the `record` directory and, without one, falls
back to gradient proposals; `False` disables the model.

### `record`

*path or bool, optional*

Directory where the search stores its problems and edit chains as
training data. `None` uses the directory in `MANDACARU_PROPOSAL_DATA`
if set; `False` records nothing; `True` is refused (`ValueError`).
Setting it for a method other than `"vasqa"` or `"valsqa"`
raises `ValueError`.

### `seed`

*int, optional*

Seed of the search chain, a nonnegative 64-bit integer (`ValueError`
otherwise); `None` draws a fresh seed. Ignored outside the search
methods.

### `replicas`

*int, default 1*

Number of search chains run side by side at different temperatures
(parallel tempering, replica exchange). Replica `r` runs at
`replica_spacing**r` times the `temperature` schedule, so replica 0
is the single chain of the same `seed`; after every step one adjacent
pair, drawn uniformly, exchanges its states with the replica-exchange
acceptance probability. Each replica relaxes one proposal per step, so
a step costs `replicas` times as much. The result is the lowest-cost
state any replica evaluated; `final_energy` is replica 0's. With
`warm_start=False` and a fixed `temperature` every replica keeps its
own target distribution; otherwise the exchange is a heuristic of the
optimizer. A positive integer (`ValueError`); more than one replica
needs a nonzero temperature and no `screen_insertions`
(`ValueError`). Setting it for any other method raises `ValueError`.

### `replica_spacing`

*float, default 2.0*

Ratio of the temperatures of adjacent replicas, at least 1
(`ValueError`). A value other than the default needs `replicas > 1`
(`ValueError`). Setting it for any other method raises `ValueError`.

### `early_reject`

*bool, default False*

Skip reverse proposal weight/screening evaluation on Metropolis
proposals already rejected against the transition bound, preserving
exact detailed balance on stochastic search methods. Ignored outside
search methods.

### `screen_hamiltonian_terms`

*int, optional*

Optional cap on the largest-magnitude Hamiltonian Pauli terms used when
screening candidate pool gradients for operator proposals (`None`
uses the full Hamiltonian). Exact energies remain in use for
relaxation and acceptance. Ignored outside search methods.

### `strip_zero_operators`

*bool, default False*

Remove near-zero parameters (`|theta| <= 1e-14`) from the final/best
circuits after stochastic search completes. Ignored outside search
methods.

### `carry_hessian`

*bool, default False*

Carry BFGS inverse Hessian curvature across accepted insertion steps in
stochastic search chains rather than restarting from the identity.
Ignored outside search methods.

### `kinetic`

*{"spectral", "fd"}, default "spectral"*

How the kinetic energy is discretized on the grid: the spectral
(FFT) Laplacian or finite differences. Anything else raises
`ValueError` at `run()`. Only `"spectral"` supports forces
(`get_forces` raises) and crystals (`ValueError`). The two
discretizations give different energies at a given spacing; do not mix
them in a comparison.

### `two_body`

*str or dict, optional*

Representation of the two-electron integrals. They are always Cholesky
factors: `"cholesky"` or `{"method": "cholesky", "tolerance": t,
"representation": r, "truncation": tau}`. `t` (eV, default
`1e-8`) stops the pivoted Cholesky factorization once the largest
remaining diagonal integral is at or below it: it bounds each integral,
not the energy. `r` is how the Hamiltonian of the active space holds
its two-electron tensor: `"dense"` (the default, the `n^4` tensor)
or `"double-factorized"` (the Cholesky vectors rotated into the active
orbitals and the eigen decomposition of each, about `L n^2` numbers;
the qubit Hamiltonian is built from them one vector at a time).
`tau` (eV) is required with `"double-factorized"` and refused with
`"dense"`: eigenpairs are dropped, smallest first, while a bound on
the change of the two-body operator stays at or below `tau`, so no
energy of the model moves by more than `tau`, plus the roundoff of
the Pauli coefficients at or below `1e-12` Ha that the operator
drops, as the dense route does (`0` drops only roundoff). It changes energies; the run log states it. A
double-factorized model has no dense tensor: MP2 natural orbitals, `measurement_scheme="double-factorized"`
and the model's `two_body` raise `NotImplementedError`. Its analytic forces are the exact derivative at
a fixed kept set; a kept/dropped leaf eigenvalue gap below `1e-5` (relative) refuses (`NotImplementedError`).
Any other method,
representation or key raises `ValueError`. A crystal builds no
two-body tensor.

### `paw_dataset`

*str, optional*

Name of the PAW-LCAO or UPAW-LCAO dataset folder in the pseudopotential
library, for example `"pbe-sr"`. Without it the folder follows the
functional (see `xc`). Valid only with a PAW-LCAO or UPAW-LCAO basis
(`ValueError` otherwise, and when the basis dict names another
folder).

### `project_translation`

*{"auto", True, False}, default "auto"*

How the forces treat rigid translation. `False` returns the raw
negative energy gradient (the net force is then a measure of the grid
error). `True` and `"auto"` behave identically, and for a
single atom nothing is projected: otherwise the mean force is removed.
For the variational methods with a PAW-LCAO or UPAW-LCAO basis the
gradient is instead evaluated along the internal directions only, removing rotations as
well as translations. Any other value raises `ValueError`.

### `kpts`

*sequence of int or dict, optional*

Brillouin-zone mesh of a crystal (`"dft"`, and `"vqe"`,
`"adapt-vqe"`, `"vasqa"`, `"valsqa"`, `"subspace-vasqa"`,
`"subspace-valsqa"` on a periodic structure). A
sequence of three positive integers is a Monkhorst-Pack mesh; a dict
`{"size": (n1, n2, n3), "gamma": bool}` chooses whether the mesh is
centered on Gamma. The default is the Gamma point alone. Three positive
integers are required (`ValueError`); a non-periodic direction with
more than one k-point raises `ValueError` at `run()`. A quantum
method solves the mesh as its Born-von Karman supercell, which needs a
Gamma-centered mesh (an even bare triple raises `ValueError`).
Ignored for molecules.

### `crystal_orbitals`

*{"k-space", "real-space"}, default "k-space"*

The orbitals a quantum method on a crystal works in: `"real-space"`,
the real supercell orbitals, or `"k-space"`, complex Bloch orbitals
(Bloch spinors on a spin-orbit crystal) with momentum-conserving excitations. Under
`"k-space"` an `active_space` takes `method="energy"` only, and none, nor a factorized
`two_body`, on a spin-orbit crystal (`NotImplementedError`); a `transfer=True` handover
with complex orbital phases is declined. Any other value raises
`ValueError`; a value other than the default on a molecule raises
`ValueError` at `run()`.

### `smearing`

*float, tuple or dict, optional*

Electronic smearing of a periodic calculation. A number is a Fermi-Dirac
width in eV; `(method, width)` and `{"method": ..., "width": ...}`
choose the method, one of `"fermi-dirac"` (also `"fd"`, `"fermi"`),
`"gaussian"` and `"methfessel-paxton"` (`"mp"`), with the width in
eV. A dict defaults to Fermi-Dirac at 0.1 eV; any other dict key
raises `ValueError` and an unknown method raises at `run()`. When
given it overrides the smearing in `periodic_scf_options`; when not,
the default is Fermi-Dirac at 0.1 eV. A molecular Kohn-Sham run takes
Fermi-Dirac only (another method raises `NotImplementedError`), one
Fermi level per spin, default width 1e-4 Ha (2.7 meV): a gapped molecule
is exactly aufbau, and a degenerate frontier shell is shared. A spinor
Kohn-Sham molecule (spin-orbit dataset) given `smearing` raises
`NotImplementedError`; a method other than `dft` refuses it.

### `periodic_scf_options`

*dict, optional*

Options of the periodic SCF: `max_iterations` (default 300),
`tolerance` (default 1e-7), `density_tolerance` (default 1e-5),
`smearing`, `width_ha` (the width in Hartree), `mixing` (default
0.25), `history` (default 7, the mixing history length) and `eigensolver`.
An unknown key raises `TypeError` at `run()`. Ignored for molecules.

### `eigensolver`

*{"davidson", "direct", "rmm-diis", "mixed"}, default "davidson"*

Eigensolver algorithm for periodic Kohn-Sham diagonalization. `"direct"`
performs full dense diagonalization. `"davidson"` uses block Davidson
subspace iteration. `"rmm-diis"` uses residual minimization with DIIS.
`"mixed"` begins SCF iterations using Davidson and switches to RMM-DIIS
once the density residual passes 0.01. Periodic DFT only.

### `symmetry`

*bool, default True*

Reduce the k-mesh with the space-group operations of the cell (time
reversal is always used). A spin-orbit (spinor) calculation is reduced
by the space group when it is nonmagnetic and by its magnetic group
(the operations, alone or with time reversal, that keep the initial
moments) when atoms carry moments; a spin-polarized one without moments
keeps the full mesh. A collinear moment pattern keeps the
operations that map every atom onto an atom of the same element and
the same initial moment (an operation that would send a moment to its
opposite is not kept); with `symmetry=False` nonzero initial
magnetic moments keep the full mesh. A hybrid functional (`xc="hse06"`) is reduced
too, collinear (unpolarized or spin-polarized) or with nonmagnetic spin-orbit
coupling: its exact exchange rotates the occupied states of each
listed k-point to the rest of its star (the energy, the levels and the
analytic forces equal the full mesh's). When the operations reduce the
mesh no further than time reversal does, a hybrid keeps the
time-reversal half. A hybrid's analytic forces and stress on a reduced mesh
equal the full mesh's.
A non-boolean raises `TypeError`. Ignored for molecules.

### `hubbard_u`

*dict, optional*

The on-site DFT+U correction of a
`method="dft"` calculation: `{"Ni": {"l": "d", "U": 6.0, "J": 0.0}}`
names, per element, the correlated shell (`"s"`, `"p"`, `"d"`, or `"f"`) and its
`U` and `J` in eV (`J` defaults to 0; `U_eff = U - J`) and, optionally, the
functional `"form"`: `"dudarev"` (the default, simplified rotationally
invariant form of Dudarev et al. with FLL double counting), `"liechtenstein"`
(separate `U` and `J` through Slater integrals with FLL double counting), or
`"amf"` (same rotationally invariant Slater-Condon interaction with Around Mean
Field double counting of Czyżyk & Sawatzky). Both `"liechtenstein"` and `"amf"`
accept optional `"f4_f2"` and `"f6_f2"` ratios, or explicit Slater integrals
`"F0"`, `"F2"`, `"F4"`, `"F6"` in eV mutually exclusive with
`"U"`/`"J"`/`"f4_f2"`/`"f6_f2"`. Optional `"projector"` selects `"raw"` (the
default sphere-truncated PAW partial-wave projection, where a filled shell has
an occupation below 1, e.g. Ni 3d 0.95, and active shells with
`sphere_fraction < 0.70` emit a `RuntimeWarning`) or `"orthonormal"` (Löwdin
$S^{-1/2}$-orthonormalized shell projectors with $0 \le n \le 1$, filled-shell
$n \to 1$, and exact analytic forces and crystal stress); each shell report
carries `"sphere_fraction"` and `"projector"`. Refused with
`ValueError`: a malformed mapping, an unknown element, a shell other
than `s`, `p`, `d`, or `f`, a negative or non-finite energy, `J` above
`U` for `form="dudarev"` (`J > U >= 0` is admitted for `form="liechtenstein"`
and `form="amf"`),
`precision="float32"`, a molecule with a method other than
`"dft"`, a basis that is not PAW-LCAO or UPAW-LCAO (the shell is a projection on a
PAW partial wave), an element missing from the geometry, and a dataset
without the shell or whose reference atom holds no electron in it
(Ba `d`, Au `f` in `lda-sr`). A k mesh reduced by symmetry is
supported: the occupation matrices are completed over the kept
operations and time reversal, so the reduced mesh gives the whole
mesh's (a magnetic crystal keeps the operations that preserve its
moment pattern, as without `hubbard_u`); `hubbard_response` on such a mesh needs every
`hubbard_u` atom fixed by every kept operation and raises
`ValueError` naming `symmetry=False` otherwise.
`NotImplementedError`, by name: what a screened hybrid (`xc="hse06"`) does not take. A
molecule runs its SCF and forces with it, a collinear crystal (unpolarized, spin-polarized or
antiferromagnetic, on any k mesh the setup builds) its SCF, forces and stress; the rest raises
(spinor molecules and crystals, `hubbard_response`, excited states, real time, Wannier, cRPA).
Other methods raise `ValueError`. The refusals that need the geometry (element, dataset) are
raised by the constructor when `atoms` is given and at the first calculation otherwise, always
before any SCF (a molecule's at the first calculation); collinear and spin-orbit datasets both take `hubbard_u`, forces included. With
`load_crystal` the file owns the correction: leave the option out, or
give the file's own values (a different mapping raises `ValueError`
at the first calculation, when the file is read). The result carries
`hubbard_energy` and the per-shell `hubbard` occupation matrices.

### `load_crystal`

*path, optional*

Load a crystal setup written by `save_crystal` instead of building
it; run it without a geometry (`method="dft"` only, otherwise
`NotImplementedError`). The functional is that of the file (a
different explicit `xc` raises `ValueError`). Mutually exclusive
with `hamiltonian`, `native_model` and `load_hamiltonian`.

### `save_crystal`

*path, optional*

Write the periodic setup (before the SCF) to this path for reuse with
`load_crystal`. Periodic calculations only.

### `exxdiv_treatment`

*str, optional*

Treatment of the divergence of the exact exchange at the zero
momentum transfer of a periodic hybrid (`xc="hse06"`), one of
`"none"` (the default: the finite point limit `pi / omega**2` of
the screened Coulomb kernel) and `"gygi-baldereschi"` (the kernel
is averaged over the Voronoi sphere of the k-point, which speeds the
convergence with the k mesh). These two are the only values; any
other spelling raises `ValueError`. It applies to a periodic hybrid
only: with a non-hybrid functional (`ValueError` at construction,
or at the first calculation with `load_crystal`), a molecule
(`ValueError` at the first calculation) any value but `"none"`
raises, and giving it to a method other than `"dft"` raises
`ValueError` whatever the value. Giving it in
`periodic_scf_options` raises `ValueError`. Used by
`method="dft"` only.

### `gygi_baldereschi`

*bool, optional*

The one shorthand for `exxdiv_treatment="gygi-baldereschi"`:
`True` selects that treatment, `False` selects `"none"`. Giving
it together with an `exxdiv_treatment` that says otherwise raises
`ValueError`, a non-boolean raises `TypeError`, and it is refused
wherever `exxdiv_treatment` is. Used by `method="dft"` only.

### `excited_state`

*dict, optional*

Make the calculation one excited state of a molecule:
`get_potential_energy` returns `E_0 + omega` (the ground state's
energy plus the excitation energy of the root) and `get_forces` its
analytic gradient (the relaxed, Z-vector Lagrangian), so an ASE
optimizer or dynamics runs on the excited-state surface. Keys:
`root` (0-based among the roots of `spin`, the index of
`get_excitations(...).energies`; default 0), `spin` (`"singlet"`,
the default of a closed shell, or `"triplet"`; unset for a
spin-polarized reference, whose roots are spin-conserving), `approximation` (`"tda"`, the
default, or `"casida"`) and `track`: `"index"` (the default)
takes the root of that index at every geometry, `"overlap"` follows
the state into each new geometry of a scan by the largest overlap of
its transition density with the previous geometry's, so the state
keeps its character where two roots cross (its index may then change;
the run log's `[SCF SUMMARY]` states the root and the overlap). The
reference is closed-shell or spin-polarized (collinear) Kohn-Sham
PAW-LCAO with `xc="lda"`, `"pbe"`, `"r2scan"` or `"hse06"`,
with or without `hubbard_u` (`"hse06"` with it raises), Hartree-Fock PAW-LCAO (`method="rhf"` or
`"uhf"`: CIS for `"tda"`, TDHF for `"casida"`), or spinor Kohn-Sham
(a spin-orbit dataset or noncollinear initial moments) with `xc="lda"` or
`"pbe"` (`spin` unset; the forces need a closed shell or a
magnetized reference with no spin-orbit dataset: a magnetized reference
with a spin-orbit dataset, or with `xc="pbe"` at full polarization (no
minority spin, such as H2+), raises `NotImplementedError` by name; `"casida"` where both spins flip, a
reference with electrons of both spins such as H3, has no size limit); other references
raise `NotImplementedError` by name, a crystal included (among them a spinor
`xc="hse06"`, `"r2scan"` or rVV10 reference and two-component Hartree-Fock,
`method="ghf"`, whose excitation energies `get_excitations` gives but whose
excited-state forces do not exist yet), as does a
root within 1e-6 Ha of another (a multiplet has no single gradient),
except on a spinor reference, where such a group takes the mean of its
roots and their gradients (the state-averaged energy and forces).
With `vdw="ts"` the dispersion of the ground state is added
unchanged. `get_excitations` still returns the excitations of the
ground state. Used by `method="dft"`, `"rhf"` and `"uhf"`.

## Notes

A `method="dft"` crystal calculation (any periodic direction, or
`load_crystal`) needs a PAW-LCAO or UPAW-LCAO basis. It refuses
`active_space`, `save_hamiltonian`, `scf_options`, `n_electrons`,
`mapping` and `kinetic="fd"` with `ValueError`.
