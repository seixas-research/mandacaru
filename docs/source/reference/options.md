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
once), and the architecture searches `"vasqa"`, `"valsqa"`,
`"subspace-vasqa"` and `"subspace-valsqa"`. The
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
`screen_insertions`, `proposal_temperature`, `position_temperature`,
`proposal`, `proposal_model`, `record`, `seed`, `replicas`,
`replica_spacing`, `early_reject`, `screen_hamiltonian_terms`,
`strip_zero_operators`, `carry_hessian`); handover between geometries
(`transfer`, `transfer_threshold`, `transfer_steps`, `transfer_temperature`,
`transfer_from`, `update_between_geometries`); circuits and hardware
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
the other methods on a molecule, with `kinetic="spectral"` and no
periodic cell (`vasqa` and `valsqa` have none on a circuit device, `vqe` and `adapt-vqe`
take it on measured density matrices, and `taper=True` keeps it). A periodic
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

*str or dict, default "NAO"*

The basis. A name, a dict with a `"name"` key and options, or a
mapping from element (symbol, atomic number or `"*"`) to such a name
or dict, to mix bases per element. Names: `"NAO"` (all-electron numerical
orbitals; options `size` (`SZ` to `QZ2P`, default `"DZP"`),
`diffuse` (number of diffuse shells for anions, default 0), `onset` and `width` in Angstrom,
`scale`, `extra`, `linear_dependence_tol`, `tail_norm`,
`points`, `r_max`), a Gaussian recipe name such as `"STO-3G"` (no
extra options), and the pseudopotential family `"PAW-LCAO"`. An unknown name or option raises `ValueError` or
`TypeError` at construction. The PAW-LCAO dict options
are: `size` (one of SZ, SZP, DZ, DZP, DZ2P, TZ, TZP, TZ2P, QZ, QZP,
QZ2P, or an `(n_zeta, n_polarization)` pair; default `"DZP"`);
`zeta_split` (`"first_zeta"`, the default, or `"last_zeta"`; a
number or list in (0, 1) sets custom tail norms for `"first_zeta"`);
`paw_dataset` (the dataset folder, see the parameter of the same
name); `filter_cutoff` (default `"auto"`: a Fourier filter at the
Nyquist wave-vector of the grid; `False` or `None` switches it off;
a positive number is a kinetic-energy cutoff in eV); `energy_shift`
(eV, default 0.02, confines each orbital; `None` keeps the free-atom
orbital); `confinement_potential` (a pair: amplitude in Hartree and
inner radius as a fraction of the cutoff radius, default (12.0, 0.6));
`semicore_zetas` (integer, default 2: zetas of each semicore state; per-element mapping allowed);
`polarization_method` (`"gaussian"`, `"orbital"` or `"gaussian_and_orbital"`; unwritten, the Gaussian shell, with the extra `r R_outer` zeta for an element whose occupied valence is `s` only and whose confined `s` orbital is at most 12.6 Bohr);
`projector_basis` (`"raw"`, the default, or `"dual"`); and
`diffuse` (diffuse shells; molecules only, a crystal raises).
`"planewave"` is the plane-wave basis of a periodic structure or a molecule in its box: its dict takes
`cutoff_energy` (eV, required) and `paw_dataset`, and no other key
([the plane-wave guide](../guide/plane_waves.md)). PAW-LCAO needs the pseudopotential library (`MANDACARU_PAW_PATH`);
without it the calculation raises `LibraryPathError`. A spin-orbit
dataset (`lda-fr`, `pbe-fr`) runs spinor (noncollinear) Kohn-Sham
with the spin-orbit term, for a molecule and for a crystal, with
`method="dft"`. A molecule also runs `"ghf"` and the quantum
methods (`"vqe"`, `"adapt-vqe"`) on the spinor reference;
`"rhf"` and `"uhf"` raise `NotImplementedError`. A crystal
accepts only PAW-LCAO (`NotImplementedError` at
`run()`).

### `grid_spacing`

*float, default 0.2*

Real-space grid spacing in Angstrom; must be positive and finite
(`ValueError`). Used when no explicit `grid` is given. For the
crystal route it sets the grid of the cell.

It is **ignored for `NAO`** (accepted, never an error; the run log says
so): the integrals, energies, forces, charges, moments, response and
excited states of that basis live on atom-centered grids. The one uniform
grid of a `NAO` calculation is the box of the implicit solvent (`solvent=`),
which `grid_spacing` does not set: it is built for 0.40 Bohr with at most 64
points per axis, stated in the `[IMPLICIT SOLVATION]` run-log block, with a
`WARNING` line where the cap makes it coarser. Sampled fields are formed on a grid of
their own, chosen by the `grid_spacing=` or `grid=` argument of the output
method (`volumetric_field`, `write_cube`, `get_elf`,
`get_kinetic_energy_density`, `partial_charges`, `get_ldos`, `Viewer3D`, the
transition density and natural transition orbitals), by default 0.2
Angstrom over the cell, or over a box padded by 4 Angstrom around a molecule
without a cell. A `grid=` given to the constructor is that default.

### `precision`

*{"float32", "float64"}, default "float64"*

Storage precision of the large arrays; any other value raises
`ValueError`. `"float64"` stores float64 reals and complex128
complex numbers. `"float32"` stores float32 reals and complex64
complex numbers and runs the arithmetic on them in float32: the sampled
and Bloch orbitals, the Poisson/FFT solves, the Cholesky factors and the
two-body model, the sphere and projection tables, the orbital-on-grid and
Gram products and the quantum state vector. The SCF and DIIS iteration,
the Hamiltonian coefficients, the solvers' sums, the standard error of a
sampled energy, the measured density matrices and the Hessian behind the
forces on a circuit device are float32 too. Savings are not stated here:
measure the context peak and the process RSS of your own system. Float32
changes the numbers by rounding. The forces of quantum methods are
computed under float32 too, and a tolerance float32 cannot reach does not
raise.

Some routes still compute in float64 under `"float32"`: PAW-LCAO
molecules with complex (spin-orbit or noncollinear) orbitals, in the
augmentation terms of their Fock and two-electron matrices; DFT-in-DFT
embedding, in the model handed to the solver; molecular core-level
spectra, in the core-hole SCF; a PAW-LCAO crystal's Wannier functions; and
the stress of a crystal measured on a circuit device. NAO DFPT (phonons,
VDOS and superconductivity) runs at `"float32"` too, with float32 results.

Refused with `ValueError`: `load_crystal` with a precision other than
the one stored in the file. A supplied problem (`hamiltonian`,
`load_hamiltonian` or `native_model`) runs at either precision on any
device. On a circuit device the SDKs work in 64 bits: the angles and
expectation values are Python floats and the Qiskit and Braket state
vectors are `complex128`; at `"float32"` each is rounded once to
float32 where it is read, and Cirq simulates in `complex64`. The
precision is written once, in the `[BASIS]` block of the run log.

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
allowed together with `native_model` (`ValueError`). The layout is
the processors of one process: the ranks of an MPI launch come from the
launcher and are not an option, and under more than one rank `kpts` or
`bands` above 1 raises ([parallel runs](#parallel-runs)).

### `resources`

*dict, optional*

Per-calculator allocation, with keys `memory_limit_bytes` (default
34359738368, that is 32 GiB), `disk_offload_bytes` (the size from which a periodic
calculation keeps its bulk arrays, such as the Bloch orbital stacks,
in a scratch folder on disk instead of memory: default 8 MiB, `0`
offloads every one), `scratch_dir` (parent directory for both
Python scratch and native archived arrays) and `device` (default `True`).
With `True`, a kernel that has a device route (matrix product, Gram tile, 3D
transform, Poisson solve, state-vector rotation and overlap) runs on the GPU when
its size is at or above the break-even, at both precisions: on Linux (CUDA) at
`precision="float32"` and `"float64"`, on Apple silicon (Metal) at `"float32"`
only, because that device has no float64 arithmetic, so float64 runs on the host
there. Without a GPU the host runs the calculation. With `False` every kernel of
both precisions runs on the host and the device is never opened. The break-evens
are:

| Kernel | Linux (CUDA) | macOS (Metal) |
| --- | --- | --- |
| matrix product, flops | 1 | `2^34` |
| Gram tile, flops | 1 | `2^33` |
| transform or Poisson solve, points | `128^3` | `64^3` |
| rotation, amplitudes | 4 | `2^18` |
| overlap, amplitudes | 4 | `2^22` |

The run log's `[PERFORMANCE]` `device` line reports the route: it counts the
kernels run on the device, those kept on the host below the break-even, and,
apart, the work above it that the device could not take (a shape the kernel does
not handle, a memory budget that cannot hold its staging, a failed submission),
which the host runs as the same calculation. float32 results of the two routes
differ by float32 rounding, float64 results by float64 rounding. An unknown key raises
`TypeError`; `threads` raises `ValueError`, the processors being
`parallelization`. A calculation that needs more memory than the limit
raises `MemoryError` at `run()`. Not allowed together with
`native_model`, which carries its own context (`ValueError`).

### `xc`

*str, optional*

Exchange-correlation functional, one of `"lda"`, `"pbe"`,
`"reg-pbe"`, `"rpbe"`, `"pbesol"`, `"r2scan"`, `"hse06"`, `"b3lyp"`,
`"pbe0"`, `"b2plyp"`, `"pbe0-dh"`, `"hse06-dh"`, `"pbe+rvv10"`,
`"r2scan+rvv10"`, `"hse06+rvv10"` (lower case; what each one supports
is in [the functional table](methods.md)); anything
else raises `ValueError`. `None` means `"lda"`. The double hybrids
(`b2plyp`, `pbe0-dh`, `hse06-dh`) have no forces or stress. Used by
`method="dft"` only; any other method given an `xc` raises
`ValueError` (an `"rhf"` run with `xc="pbe"` is refused). It also
chooses the default PAW-LCAO dataset folder (`pbe-sr` for PBE, HSE06
and r2SCAN, `lda-sr` otherwise); a dataset generated with another
functional triggers a warning. A PAW-LCAO crystal takes all of them
except `reg-pbe` and the double hybrids, which raise
`NotImplementedError`; for a `NAO` crystal see
[its guide](../guide/nao.md). There
`"hse06"` runs on the k mesh halved by time reversal alone (see
`symmetry`), with or without spin-orbit coupling; its forces and
stress are analytic (Rust).
`"r2scan"` and `"rvv10"` crystals have analytic forces and stress,
unpolarized, spin-polarized and with spin-orbit coupling. With
`load_crystal` a different `xc` raises `ValueError`.

### `vdw`

*str or bool, optional*

Van der Waals dispersion correction, `"rvv10"`, `"ts"`
(Tkatchenko-Scheffler method), `"mbd"` (Many-Body Dispersion,
`MBD@rsSCS`) or `"mbd-nl"` (many-body dispersion with polarizabilities
from a nonlocal density functional, MBD-NL). The `mbd_*` options apply to
both many-body schemes. For `"rvv10"`, it is appended to the exchange-correlation
functional for supported functionals (e.g. `xc="r2scan", vdw="rvv10"`
becomes `"r2scan+rvv10"`). Used by `method="dft"` only.

### `mbd_beta`

*float, optional*

Range-separation damping parameter $\beta$ for `vdw="mbd"` and
`vdw="mbd-nl"`. Uses the functional's default when parametrized (`"pbe"`:
`0.83` for `"mbd"`, `0.81` for `"mbd-nl"`) and is required when `xc` has
no default for the scheme. Used by `method="dft"` only.

### `mbd_gradients`

*bool, default True*

Compute analytical nuclear forces (and crystal stress when periodic)
for `vdw="mbd"`. Used by `method="dft"` only.

### `mbd_expansion`

*int, optional*

Optional finite-order many-body perturbation truncation order in
`2..=6` for `vdw="mbd"`. `None` (default) uses full coupled-QHO
diagonalization. Used by `method="dft"` only.

### `mbd_eigenvalue_remapping`

*bool, default True*

Apply smooth eigenvalue remapping for negative QHO modes in `vdw="mbd"`.
Used by `method="dft"` only.

### `mbd_kpts`

*tuple[int, int, int], optional*

Optional Brillouin-zone $\mathbf{k}$-mesh `(kx, ky, kz)` for periodic
`vdw="mbd"` calculations; defaults to the crystal's SCF `kpts` mesh.
Used by `method="dft"` only.

### `mbd_r_sr_cut`

*float, optional*

Short-range dipole screening cutoff radius $R_{\text{SR,cut}}$ in
Angstrom for periodic `vdw="mbd"` (defaults to `120.0` Å). Used by
`method="dft"` only.

### `mbd_n_freq`

*int, default 15*

Number of Gauss-Legendre imaginary-frequency quadrature points for
`vdw="mbd"`. Used by `method="dft"` only.

### `mbd_volume_ratios`

*sequence of float, optional*

Optional explicit Hirshfeld volume ratios $V_i^{\text{AIM}} / V_i^{\text{free}}$
override for `vdw="mbd"`. Used by `method="dft"` only.

### `mbd_params`

*dict, optional*

Optional per-atom or custom polarizability parameter overrides for
`vdw="mbd"`. Used by `method="dft"` only.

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

`NAO` defaults to `tier="auto"`, using an embedded pre-optimized per-element
recipe table for H–Rn ($Z = 1\text{–}86$) whenever `size` is `"DZP"` (`"standard"`)
or `"TZ2P"` (`"accurate"`) with default `energy_shift=0.01` eV, `zeta_mode="hydrogenic"`,
and `polarization_mode="hydrogenic"`. Explicit `tier` presets are `"fast"`
(Tier-1 with $0.85\times$ compact solid-state cutoffs), `"standard"` (Tier-1,
`DZP`-class), `"accurate"` (Tier-1 + Tier-2, `TZ2P`-class), and `"off"` (live
on-the-fly heuristic generator). In live mode, `NAO` confinement defaults to per-shell `energy_shift=0.01` eV (raising each
valence shell's reference-atom eigenvalue by `energy_shift` under a smooth
proportional-onset wall while protecting deep core shells at $\le 10^{-4}$ eV,
with optional `confinement_potential=(scale_Ha, inner_fraction)`, default
`(3.0, 0.6)`). Setting `energy_shift=None` (or explicit `onset`/`width`) keeps
the legacy fixed-box wall (`onset=3.0` Å, `width=1.0` Å, `scale=1.0` Ha,
`valence_tail=0.01`). `relativity` defaults to `"auto"`, enabling
scalar-relativistic atomic ZORA uniformly across all atoms whenever the
geometry contains an element with $Z \ge 37$ (Rb–Lr).

### `sic`

*bool, str, or dict, optional, default `None`*

Self-Interaction Correction for molecular all-electron `NAO` Kohn–Sham DFT
(`method="dft"` with semilocal LDA, GGA, or meta-GGA functionals; `float64`
only). Accepts `True` / `"pz"` (Perdew–Zunger SIC with Pederson unitary
optimization), `"flo"` (Fermi–Löwdin Orbital SIC with analytical FOD gradients),
`"lsic"` (FLO-LSIC with post-SCF iso-orbital scaling $z_\sigma = \tau_\sigma^W / \tau_\sigma$),
or a dictionary with keys `method` (`"pz"` | `"flo"`), `scale` ($\alpha_{\text{SIC}} \in [0, 1]$,
default `1.0`), `lsic` (`bool`), `lsic_mode` (`"post-scf"` | `"scf"` | `"off"`),
`lsic_power` (default `1.0`), `localization` (`"pipek-mezey"` | `"boys"`),
`pederson_tolerance` (Ha, default `1e-6`), `fod_tolerance` (Ha/Bohr, default `1e-4`),
`fod_optimizer` (`"lbfgs"` | `"fire"`), `fods` (Å) / `fods_bohr` (Bohr),
`scf_tolerance` (Ha, default `1e-7`), `max_scf_iterations` (default `80`),
`max_inner_iterations` (default `100`), and `diis` (`bool`, default `True`).
Refused on non-DFT methods (`ValueError`) and hybrid/nonlocal functionals (`NotImplementedError`).

### `scf_options`

*dict, optional*

Options of the molecular Hartree-Fock or Kohn-Sham SCF: `max_iterations`
(default 300), `tolerance` (default 1e-9), `diis` (default
`True`), `guesses` (default 3, how many staged starting guesses
the SCF may try), `initial_guess` (`"auto"`, `"sap"` or `"hcore"`;
default `"auto"` selects the superposition of atomic potentials `"sap"`
on `float64` `NAO` runs and `"hcore"` on Gaussian or `float32` runs),
`symmetrize` (default `False`, below) and `multigrid_scf`
(default `"auto"`; the `NAO` integration-grid strategy of a Kohn-Sham run:
`"off"`, `"cascadic"` or `"vcycle"`, with `"auto"` the V-cycle at
`integration_level` 2 and single-level below; see
[the NAO guide](#nao-levels)). A run with nothing to coarsen (Hartree-Fock,
`integration_level` 0, the reference of an excited state) takes `"cascadic"` or
`"vcycle"` too: it runs on the target grid and the run log says why. An unknown key raises
`TypeError` at `run()`. A crystal refuses it (`ValueError`); use
`periodic_scf_options`.

`symmetrize=True` projects the SCF density onto the molecule's point group at every
iteration, $P \leftarrow \frac{1}{|G|}\sum_R U_R P U_R^{\dagger}$, with the exact group
found at 1e-4 bohr (a nearly symmetric geometry can find only a subgroup and be projected
less; the run log names the group and its order). It restricts the state, it does not clean noise: where the symmetric state is a
saddle of the unconstrained problem the projected energy is higher. Where the
plain state is already symmetric (water in the `NAO` `SZ` basis) the energy does not
move. It is off by default
because it changes the state wherever the plain SCF left the group. The projected state
converges when the density, its change and the commutator with the totally symmetric part
of the Fock matrix are small, and its stability test runs on the totally symmetric
rotations only. The Fock matrix is diagonalized one irrep at a time, in the irreps of an
Abelian subgroup of the group (the orbitals come out exactly adapted and the diagonalization
costs the sum of the cubes of the block sizes instead of the cube of the basis size); it
is not an option, and a group whose irreps cannot be built is diagonalized whole. A value other than `True` or `False` raises `ValueError` naming it, in
the constructor. It serves the collinear methods: restricted and unrestricted Hartree-Fock
and Kohn-Sham (an unrestricted state projects each spin density by the same operations, so
a spin-broken state that also breaks the group is carried to the symmetric one, higher in
energy, or reported unconverged when its own orbitals stay asymmetric). `ghf`, a hybrid
functional (`hse06`), the spinor and noncollinear Kohn-Sham methods, a PAW molecule, a
periodic supercell and the crystal force route are refused by name, never ignored. A
molecule whose sampled operations are not orthogonal on the grid (an unaligned, tilted
molecule) is refused too, naming the operation and its deviation from orthogonality
(tolerance 1e-8). A geometry whose only operation is the identity is refused by name
(there is no point group to project onto; a molecule with no symmetry has nothing to
restore), and so is a molecule whose point group the log writes as `unresolved` (its
operations are not a group: [the run log](#run-log-symmetry)). The run log writes a `scf_symmetrization` line, naming the group and its order,
when the SCF uses the group; a `NAO` Kohn-Sham molecule, which sweeps the wedge of its grid
instead of projecting, says so there ([the run log](#run-log-reference)).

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

### `embedding`

*dict, optional*

Projection-based embedding (Manby-Miller and Huzinaga projectors) of an active subsystem, solved by
the quantum method, in its Kohn-Sham environment. Quantum methods only; a classical method raises
`ValueError`. Keys: exactly one of `active_atoms` and `active_basis_functions` (lists of
indices), `xc` (default `"lda"`; double-hybrid functionals are refused), `reference` (`"auto"`, `"rks"`, `"uks"` or `"roks"`),
`projector` (`"huzinaga"`, default, or `"manby-miller"` / `"level-shift"`), `level_shift` (positive
level-shift `mu` in Hartree for `"manby-miller"`, default `1e6`; refused for `"huzinaga"`),
`localization` (`"pipek-mezey"`, `"spade"` or `"mlwf"`; `"foster-boys"` and `"ibo"` raise
`NotImplementedError`), `wannier` (`"mlwf"` only, required: `{"centers": [[x, y, z], ...]}` in Angstrom, one starting s
function per occupied band, or `{"alpha": {"centers": ...}, "beta": {"centers": ...}}` for an
unrestricted or restricted open-shell state; optionally `"windows": {"outer": [lo, hi], "frozen":
[lo, hi]}` in eV, which disentangles a manifold that is not isolated), `population` (`"lowdin"` or `"mulliken"`), `threshold` (in (0, 1), default
0.5; Pipek-Mezey's cut, and the weight a one-orbital SPADE shell needs), `spade_orbitals` (SPADE:
the orbitals of A, one count per shell, or one number) or `spade_electrons` (SPADE: the electrons
of A, in whole orbitals; at most one of the two, both replace the automatic cut at the largest
singular-value gap), `frozen`, `active_orbitals` and `buffer` (a radius in Angstrom: the orbitals of A beyond its
occupied ones are spanned by the basis functions of the atoms within it of A's region). Other keys
raise `ValueError`. It builds the Hamiltonian
itself, so it cannot be combined with `active_space`, `hamiltonian`, `load_hamiltonian`,
`native_model`, `n_spatial_orbitals` or `num_particles`. The diagnostics are
`result.embedding`; a periodic calculation with `kpts` is embedded in the Born-von Karman supercell of
its mesh (`NAO` or `PAW-LCAO`; `"mlwf"` is `PAW-LCAO`, at either precision)
([embedding](../guide/embedding.md)).

### `active_space`

*dict, optional*

Reduce the molecular Hamiltonian to an active space before mapping. A dict with the keys:
`method` (`"energy"`, the default, orders the orbitals by SCF energy; `"mp2"` ranks by
MP2 natural-orbital occupation on a Hartree-Fock reference, closed or open shell;
`"ri-mp2"` computes 3-index RI-V / RI-LVL MP2 natural orbitals on an `NAO` or Cholesky
reference, closed shell (`RI-MP2-NO`) or open shell spin-averaged (`RI-MP2-UNO`), in
`float64` only; `"dlpno-mp2"` does local pair natural orbitals, closed shell only),
`orbitals` (a count of spatial orbitals, a list of orbital indices, or
`{"occupied": n, "virtual": n}`), `frozen` (a count, a list of doubly occupied orbital
indices, or `"auto"` for the element-based frozen core, which is zero for a PAW-LCAO
basis and skips ghost atoms), `threshold` (an occupation threshold in `(0, 2)`, a
`[occ_min, occ_max]` occupation window, or `True` for `1e-3` on `"mp2"` / `[0.02, 1.98]`
on `"ri-mp2"`; MP2 ranking only), `occ_min` and `occ_max` (explicit lower/upper natural
orbital occupation bounds in `[0, 2]`, default `0.02` and `1.98` when either is set),
`max_active_orbitals` or `max_qubits` (qubit-budget mode: selects up to
`max_active_orbitals` = `max_qubits // 2` spatial orbitals ranked by `ranking`, preserving
singly occupied orbitals and electron-number parity), `ranking` (`"occupation"` for
`min(n_p, 2 - n_p)`, the default, or `"entropy"` for single-orbital occupation entropy),
`symmetry` (`True` keeps degenerate orbital
sets whole, found with the point-group operations within 0.02 bohr, which the run log
reports as `orbital_symmetry_group`; closed shell only; the `[ACTIVE SPACE]` block of the
run log then also lists the irreps of the active orbitals in an `orbital_irreps` line,
and `result.hamiltonian.orbital_irreps` holds them for every source orbital; the selection
does not read them, but `adapt-vqe` then drops the pool operators whose irrep product is not
totally symmetric, writes the pruned count in `pool_size` and the reason or generators in a
`pool_point_group` line, and `vqe`, the `subspace-*` methods, `vasqa` and `valsqa` keep the
whole pool and say why on that line; the two-body tensor of the model is also stored per
irrep of an orbital pair when the group holds for the orbitals and the left-out elements
measure below 1e-8 Ha (a `two_body_blocks` line,
[the run log](#run-log-two-body-blocks)); `symmetry=False` reaches every irrep: [the pool
pruning](#active-space-pool-pruning); on a spin-orbit reference `symmetry` selects nothing
and labels the spinors by the Abelian double subgroup (`C2`, `Cs`, `Ci` or `C2h`), which
prunes the `adapt-vqe` pool and refuses the analytic force; a spinor crystal needs a
1 x 1 x 1 mesh and the dense two-body representation, and raises
`NotImplementedError` otherwise: [the spinor labels](#spinor-active-space-symmetry)),
`correlating_pairs` (`True` keeps the correlating
partner of every active doubly occupied orbital active; not together with `symmetry`) and,
for `"dlpno-mp2"` only, `pno_cutoff` / `t_cut_pno` (>= 0, default `1e-8`), `pair_cutoff` /
`t_cut_pairs` (>= 0 Ha, default `0.0`), `doi_cutoff` / `t_cut_do` (>= 0, default `1e-2`),
`localization` (`"boys"`, default, or `"pipek-mezey"`), `semicanonical` (default `False`),
`full_domains` (default `False`), and `amplitude_tolerance` (> 0, default `1e-8`). A force
on a `"dlpno-mp2"` space needs `pno_cutoff=0`, `pair_cutoff=0`, `localization="boys"`,
`semicanonical=False`, `full_domains=True`, `amplitude_tolerance <= 1e-12` and no `frozen`,
and raises `NotImplementedError` otherwise (the energy does not). A bad key or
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

*molecular model (the `hamiltonian` of a result), optional*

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
checkpoint also stores the state weights and energies. For `rhf`,
`uhf` and the crystal `dft` it is the SCF checkpoint instead: the state
after a completed iteration, written every `checkpoint_every`
iterations by rank 0 alone (one file, the same bytes at any rank
count). `resume` continues from it with the bits of the run that was
never stopped, on any number of ranks. A checkpoint of another system,
method, set of PAW datasets or option set raises (`ValueError`); the iteration
limit is not part of the option set, so a run that stopped at `max_iterations`
resumes with a larger one; a checkpoint written before the file had a checksum
(`MNDSCF01`) resumes as it always did, its identity checked and its contents
unchecked (there is no checksum in it); a spin-orbit crystal, DFT+U,
a hybrid or meta-GGA functional, a generalized or symmetrized
molecular SCF and a molecular Kohn-Sham route raise
(`NotImplementedError`).

### `checkpoint_every`

*int, optional*

Also write `checkpoint` during the run (`vqe`, `adapt-vqe`, and the
SCF of `rhf`, `uhf` and `dft`, where it counts SCF iterations).
`adapt-vqe` writes it after every `checkpoint_every` accepted growth
steps. `vqe` writes the best point so far after every
`checkpoint_every` cost evaluations. A mid-run checkpoint's status
says `"complete": false`, and `resume=` continues from it.
Each write is atomic, so an interrupted run leaves the last whole
checkpoint. It needs `checkpoint=` and a positive integer
(`ValueError`); `None` (default) writes only the final checkpoint.

### `resume`

*path, optional*

Continue a fixed-ansatz, ADAPT or architecture-search run from a
checkpoint file written by `checkpoint`; a `"subspace-*"` run needs a
checkpoint of the same method and weights (`ValueError`), and a
`"vasqa"` or `"valsqa"` run needs a file that holds a saved chain state
(`ValueError` otherwise). `transfer=True` together with `resume` raises
`ValueError`. For `rhf`, `uhf` and the crystal `dft` it names an SCF
checkpoint written by `checkpoint` and `checkpoint_every`.

### `transfer`

*bool, default False*

Carry the optimized ansatz from the previous geometry of this
calculator to the next one (for relaxations and scans), accepted only if
its overlap confidence reaches `transfer_threshold`. Requires
`"adapt-vqe"` or an architecture search (`"vasqa"`, `"valsqa"`,
`"subspace-vasqa"` or `"subspace-valsqa"`), local native execution
(no circuit execution) and a fresh run without `resume`; otherwise
`ValueError`. It does not combine with `sector="symmetry"` (a carried ansatz
indexes the pool that the restriction renumbers; `ValueError`). A non-boolean
raises `TypeError`.

### `transfer_threshold`

*float, default 0.9*

Confidence in [0, 1] a carried ansatz must reach to be accepted
(`ValueError` outside the range). Ignored without `transfer`.

### `transfer_steps`

*int, optional*

Number of search steps spent on a carried ansatz. Needs
`transfer=True` and an architecture search (`"vasqa"`, `"valsqa"`,
`"subspace-vasqa"` or `"subspace-valsqa"`); a negative or
non-integer value raises `ValueError`. `0` freezes the architecture: the
carried ansatz keeps its operators, its angles are re-relaxed at the new
geometry, and no edit is proposed (the molecular-dynamics recipe of
[the VASQA tutorial](../tutorial/vasqa.md)). A geometry that refuses the carried
ansatz, or does not keep it after relaxation, runs a full `max_steps` search, so keep
`max_steps` modest. `result.transfer["architecture_changed"]` reports whether the
canonical architecture changed.

### `transfer_temperature`

*float or dict, optional*

Acceptance temperature of the short chain that follows a kept carried ansatz
(`transfer_steps` steps), in the format and unit of `temperature`: a number, or a
dict with `initial`, `final` and an optional `schedule`. `None` uses the
`temperature` schedule. Needs `transfer=True` and an architecture search
(`"vasqa"`, `"valsqa"`, `"subspace-vasqa"` or `"subspace-valsqa"`;
`ValueError` otherwise). It has no effect with `transfer_steps=0`, which proposes
nothing, nor at a geometry whose start is refused or not kept: that chain runs the
`temperature` schedule. A malformed dict (an unknown or missing key, an unknown
schedule) raises `ValueError`, and a value that is not a number `TypeError`; a
negative or non-finite endpoint raises `ValueError`; all at construction. The
run log writes `transfer_temperature_initial_<unit>`,
`transfer_temperature_final_<unit>` and `transfer_temperature_schedule` in its setup
block only when the option is set.

### `transfer_from`

*Mandacaru calculator, optional*

A finished calculator whose last ansatz seeds the first calculation of this one,
matched through the orbitals as `transfer` does, with `transfer_threshold`,
`transfer_steps` and `transfer_temperature`. It is one way for the images of a nudged
elastic band (one calculator per image) to start from a common architecture, the other
being every image from empty with `transfer=True` ([VASQA tutorial](../tutorial/vasqa.md));
after the first calculation this calculator's own `transfer` takes over. The donor needs a
finished calculation and no `transfer=True` of its own; its ansatz is captured when
this calculator is built, so the donor may then be closed or run again. The
architecture searches only (`"vasqa"`, `"valsqa"`, `"subspace-vasqa"` and
`"subspace-valsqa"`). What it raises:

* at construction, `TypeError` for a donor that is not a `Mandacaru` calculator;
  `ValueError` without `transfer=True` (or with `resume=`), for a donor with no result
  (not yet run, closed or reset) or whose result holds no ansatz, and for a donor that
  differs in method, pool, mapping, basis or active space (the message names every
  difference);
* at the first `run()`, `ValueError("transfer_from donor does not match this system:
  ...")` when the atomic composition, charge or spin differs from the donor's;
* never for an overlap below `transfer_threshold`: that refusal is recorded in
  `result.transfer` (`accepted` is `False`, with `confidence` and `reason`) and the
  chain runs in full.

### `update_between_geometries`

*bool, default False*

`"valsqa"` and `"subspace-valsqa"` only (`ValueError` otherwise): record that the proposal
model is meant to be updated between geometries. The graph model is
carried unchanged; its training is offline.

### `pool`

*{"fermionic", "singlet", "qubit", "qeb", "ceo", "ceo-ovp", "spin-orbit", "spin-orbit-generalized"}, optional*

The operator pool: fermionic excitations, singlet-adapted excitations
(`"singlet"`, below), qubit excitations, qubit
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
of an excitation (`"fermionic"`, `"singlet"`, `"qeb"`, `"ceo"`, `"ceo-ovp"`)
raise `NotImplementedError` there, the `"ceo"` pool stopping
5.0e-4 Ha above the exact ground state of HBr. `"qubit"` is allowed.
A subspace method on a spinor model needs `"spin-orbit-generalized"`
(one ansatz grows over several references; the excitations of the
first reference stop 2.7e-3 Ha above the exact excited levels), so
`"subspace-vqe"`, `"subspace-vasqa"` and `"subspace-valsqa"`
raise `NotImplementedError` with their default pool.

`"singlet"` builds its generators from the spin-summed excitation
$E_{ai}=a^\dagger_{a\alpha}a_{i\alpha}+a^\dagger_{a\beta}a_{i\beta}$, so an
alpha excitation and its beta partner share one parameter: a single is
$E_{ai}-E_{ai}^\dagger$ (label `SS(i->a)`), a double
$E_{ai}E_{bj}-\mathrm{h.c.}$ (label `SD(i,j->a,b)`), in spatial orbital
indices. Every generator commutes with the electron number, $S_z$ and $S^2$,
so from a closed-shell reference the state stays a singlet. Its limits all
raise by name:

* an open-shell reference raises `NotImplementedError`, and so does a spinor
  model (above);
* it runs on the state vector only: with `shots > 0`, a device other than the
  default or `execute_circuits=True` it raises `ValueError` at construction
  ("runs on the state vector only"), because some doubles have Pauli terms that
  do not commute and a circuit cannot apply them as one rotation each;
* `"subspace-vqe"`, `"subspace-adapt-vqe"`, `"subspace-vasqa"` and
  `"subspace-valsqa"` raise `ValueError` at construction, and `energy_levels()`
  (deflation) raises `NotImplementedError` at the call: every state of a
  singlet ansatz is a singlet, so a triplet level between the singlets would be
  skipped.

`symmetry=True` of the active space prunes the pool by its labels,
`taper=True` keeps it whole and `sector="symmetry"` accepts it. The run log
writes `pool: singlet` ([the run log](#run-log-reference)).

### `ansatz`

*str or dict, default "uccsd"*

`"uccsd"` (the pool excitations) or `"hva"` (a Hamiltonian
variational ansatz). Anything else raises `ValueError`. A dict must
carry `"name"`; for `"uccsd"` it may carry nothing else. `"hva"`
accepts `layers`, `evolution` (`"exact"` or `"trotter"`),
`order` (1 or 2), `steps` and `seed_angle`; another key raises
`ValueError`. `"hva"` requires `method="vqe"` and
`pool="fermionic"` (`ValueError`), and turns `sector` off and
`trotter` on by default (an explicit `sector=True` raises `ValueError`).

### `trotter`

*bool, default False*

Apply the ansatz as an ordered product of operator exponentials, the
form a circuit implements, instead of the exponential of the sum of the
generators. The calculator turns it on regardless of this value for
`ansatz="hva"`, circuit execution and every architecture search
(`"vasqa"`, `"valsqa"`, `"subspace-vasqa"` and `"subspace-valsqa"`);
an ADAPT ansatz is always recorded (checkpoint, final state) in
product form. A non-boolean raises
`TypeError`.

### `include_singles`

*bool, default True*

Include single excitations in the pool. A non-boolean raises
`TypeError`.

### `sector`

*{True, False, None, "symmetry"}, optional*

The basis the state vector lives in.

* `True` restricts the simulation to the Hilbert-space sector with the target
  electron numbers: the alpha and beta counts of a collinear model, the total
  count of a spinor model. `False` simulates the whole $2^n$ register (the whole
  tapered register of $2^{n-k}$ states with `taper=True`). `True` with the
  Hamiltonian-variational ansatz (`ansatz="hva"`) raises `ValueError`, tapered or
  not: its Trotter stages leave the number sector, so the ansatz is always built
  on the whole register.
* `None` chooses automatically: `True`, except that the whole register is
  simulated when the pool is `"qubit"` (it conserves no particle number) and when
  the ansatz is `"hva"`. A collinear model also leaves the number
  sector with the `"spin-orbit"` and `"spin-orbit-generalized"` pools, which mix
  alpha and beta; a spinor model keeps its total-number sector with them, since
  they conserve it. `None` never selects `"symmetry"`: ask for it by name.
  With `taper=True` it keeps the number sector: the basis of a tapered problem is
  the image of the number sector's determinants in the reference's $Z_2$ sector
  (the tapered number sector), so its state vector has the sector's size, not
  the $2^{n-k}$ of the whole tapered register.
* `"symmetry"` restricts the number sector further, to the determinants that
  carry the same symmetry labels as the reference determinant: the $Z_2$
  parities found in the qubit Hamiltonian, the total crystal momentum and the Abelian
  point-group characters, for a problem that carries the last two. With or without
  `taper=True` the $Z_2$ parities come from the same search, with a noise cut of 1e-8
  Hartree (see below). Without `taper=True` the
  register is not tapered, so the qubit count and the mapping are unchanged, and a
  state of the restricted basis is a state of the number sector; only the number of
  basis states falls. The sector then simulates the Hamiltonian without the
  symmetry-breaking terms below the cut, which the search counted and reported (below);
  a dropped 1-norm above 1e-6 Hartree is refused by name ("Z2 symmetry search
  refused"). With `taper=True` the restriction is attached to the tapered
  register, whose basis is then the image of the restricted sector there, and its
  $Z_2$ labels are the generators the tapering removed (the cut search). When the
  labels remove no determinant, the basis is the plain number
  sector, `calc.problem.symmetry_sector` is `None` and the run log's backend line
  reads `particle-number sector`. Pool generators that change a label cannot act in the reference's
  sector and are dropped (their gradient at the reference is zero, so dropping
  them is exact); `calc.problem.symmetry_sector` reports the Z2 generators, the
  restricted `dimension`, the `number_dimension` it is a part of, the `cut` of its own
  search (`tolerance`, `dropped` and `norm` in Hartree, the same keys as
  `calc.problem.taper["cut"]`; `None` on a tapered problem, whose `taper["cut"]` holds
  it) and the `dropped` generators, and is `None` for any other basis. The run log
  writes `state_vector_backend: symmetry sector, D states of 2^n (the number sector has
  N)`, followed on an untapered sector by the cut clause (`; symmetry search ignores
  Hamiltonian terms below C unit; dropped terms: K symmetry-breaking Hamiltonian
  term(s), 1-norm X unit`, in the log's energy unit); a tapered run writes the cut on
  its `Z2 tapering` line instead, never on both ([the run log](#run-log-reference)).
  The saving is the local state vector
  only: it is not a memory figure (none was measured), and it spends no qubit,
  which `taper=True` does.

Any value other than these four raises `TypeError`. `"symmetry"` raises
`ValueError` naming the combination with `shots > 0` (it is a state-vector basis;
a shot-based run builds none, so use `taper=True` to spend symmetry on qubits),
`ansatz="hva"`, `pool="qubit"`, a `"spin-orbit"` or `"spin-orbit-generalized"` pool on
a collinear model (its generators change the alpha/beta parity, so every one would
leave the sector) and `transfer=True`; `taper=True` is allowed. A spin-orbit pool with
`"symmetry"` is accepted on a spinor model (a spin-orbit dataset), whose generators
conserve the total number. The constructor resolves `sector` before the model exists, so
the spin-orbit pool on a collinear model is refused when the solver is built, after the
mean field has run, not in the constructor. The `"subspace-*"`
methods take their excited states in the reference's labels, and, like `vqe`, they keep the
whole pool under the active space's `symmetry` (the point group prunes only `adapt-vqe`),
so they carry no point characters into the sector.

What `"symmetry"` buys depends on what the Hamiltonian shows. The $Z_2$ parities
are read off the Hamiltonian as the mapping wrote it, by the search `taper=True` uses:
it ignores the roughly 1e-10 integral noise of a grid Hamiltonian (terms below 1e-8
Hartree), drops the noise terms that break a symmetry it found, and reports them in
`symmetry_sector["cut"]` and on the run log's `state_vector_backend` line. Measured on the
`NAO` `SZ` basis, H2 goes from 4 determinants to 2, and water (frozen oxygen 1s, six active
orbitals, four plus four electrons) from 225 to 65, with no term dropped. An
`active_space={"symmetry": True}` run reports the irreps of
a molecule's active orbitals (the `orbital_irreps` line of the run log), and an `adapt-vqe`
run with `sector="symmetry"` takes them as labels, with the characters that prune its pool:
that water's pool goes from 92 generators to 30. A Hamiltonian that leaks across the characters is
refused by name; that refusal was not exercised on a leaking molecule. Tests on
model Hamiltonians whose orbitals carry the C2v classes count 225 states of the
number sector against 65 (six orbitals, four plus four electrons) and 25 against 11
(five orbitals, one plus one), each against an independent enumeration; those are
not real integrals.

The restricted basis holds only states and operators that keep the labels. The
Hamiltonian and every kept pool generator are checked against it when the problem
is built (a restriction that would truncate raises instead), and the one- and
two-body density matrices and $\langle S^2\rangle$ of a state of the sector equal
the number sector's on the tested models. A quantity that applies an operator
connecting the sector to others (the square of such an operator, a variance of it,
a transition out of the sector) was not audited on this basis: compute it with
`sector=True`.

### `sparse`

*bool, default False*

Apply the Hamiltonian as a sparse matrix in the native solver. A
non-boolean raises `TypeError`.

### `taper`

*bool, default False*

Remove the $Z_2$ symmetries of the qubit Hamiltonian from the
register, one qubit per independent symmetry (`"vqe"`, `"adapt-vqe"`
and the `"subspace-*"` methods; other methods raise `ValueError`). The
symmetries are read off the Hamiltonian as the mapping wrote it. In a
Jordan-Wigner register the two particle-number parities are there
(`mapping="parity_reduced"` has already removed them); a spatial
parity is found only when the orbitals carry the point-group symmetry, so what it
removes depends on the molecule, the basis and the grid. The search ignores the
Hamiltonian terms with `|c|` below a noise cut of 1e-8 Hartree: on a grid the
integrals a symmetry forbids are about 1e-10, not zero, and one such term would remove
a spatial generator. The terms below the cut that break a symmetry found are dropped,
and the run says so: the run log's `Z2 tapering` line gives the cut, the number of terms
dropped and their 1-norm, which bounds the energy error, in the log's energy unit
([the run log](#run-log-reference)). `calc.problem.taper` holds the same facts: `kinds`
names each generator (`"alpha parity"`, `"beta parity"`, `"total parity"` or
`"spatial"`; the row reduction can fold a number parity into a spatial generator, which
then reads `"spatial"`), `spatial` counts the independent spatial ones, and `cut` gives
`tolerance`, `dropped` and `norm` in Hartree. A run whose dropped 1-norm exceeds 1e-6
Hartree is refused by name. Measured with the `NAO` `SZ` basis and Jordan-Wigner: H2
(0.74 Angstrom) goes from 4 qubits to 1. Water (frozen oxygen 1s,
six active orbitals) goes from 12 qubits to 8, the two number parities plus two
spatial Z2s (the two mirrors), with no term dropped. A spatial Z2 is found only when the
mean-field orbitals carry the symmetry. The sector is the one that holds
the reference determinant, not necessarily the one of the global ground state. Within the reference's sector the
energy equals the untapered one up to the dropped terms, which shift it by at most their
1-norm, and the density
matrices are read from the state lifted back to the fermionic register.
`sector="symmetry"` without `taper=True` runs the same search with the same cut and
reports it the same way, in `calc.problem.symmetry_sector["cut"]` (see `sector`).
Pool generators that do not commute with the symmetries are dropped (they
cannot act in the reference's sector) and listed in the run log.
A tapered calculation keeps the number sector (`sector=None` or `True`): its
basis is the image of the number sector's determinants in the reference's
$Z_2$ sector, so the state vector has the size of that sector, not the
$2^{n-k}$ of the whole tapered register, which `sector=False` simulates.
`sector="symmetry"` restricts it further. The Hamiltonian-variational ansatz
(`ansatz="hva"`) runs on the whole tapered register (leave `sector` unset or
`False`; `sector=True` raises `ValueError`, tapered or not), with its
Hamiltonian groups tapered the same way. A tapered problem that carries a
crystal momentum or a point symmetry refuses the ansatz by name
(`ValueError`): the groups of a tapered register cannot be checked against
those labels, so `taper=False` keeps the check. The analytic variational force of a
tapered register on the local state vector, whole or subspace roots, is the
untapered register's (the densities are read through the same lift);
`measurement_scheme="double-factorized"`, `transfer=True` and `save_hamiltonian`
raise `ValueError`. `measured_rdms()` and the device force run on a tapered
register (the strings of each RDM element are mapped to the tapered register, and
those that do not commute with a generator, whose expectation in the sector is zero,
are dropped). The `"spin-orbit"` and `"qubit"` pools,
which need the untapered register, raise at `run()`. The excited states of
the `"subspace-*"` methods are the ones in the reference's symmetry
sector. Density matrices need a state: they are refused on a shot-based run,
which builds none. A Hamiltonian with no symmetry beyond the identity runs
untapered, and the run log says so. A non-boolean raises `TypeError`.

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
raises `TypeError`. A pool that no circuit can run (for example `singlet`,
some of whose generators have Pauli terms that do not commute) gets no
circuit profile whatever this says: the gate counts are `None`, the run log
omits them, and `result.metrics.reason` (and each iteration's `metrics.reason`)
says why. This holds for the two-orbital `singlet` pool too, which has only
commuting terms.

### `execute_circuits`

*bool, optional*

Evaluate energies by building circuits and running them through the
SDK provider instead of the native state-vector solver. `None`
resolves to `True` when `backend_provider` names a non-Qiskit
provider and to `False` otherwise. Circuit execution is on whatever
this says when `shots > 0` or `device` is not `"AER_simulator"`,
so `False` never overrides those. Forces then come from measured
density matrices (`vqe` and `adapt-vqe` only; see `shots`); the
`"subspace-*"` methods raise `NotImplementedError` at `run()`,
and `transfer` refuses it (`ValueError`). A non-boolean, non-`None` value raises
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
density matrices, orbitals, `sparse=True` and the subspace methods refuse
it with an error naming the operation. Forces are available for `vqe` and
`adapt-vqe` on a molecule given as `atoms` (`PAW-LCAO` or `NAO`): they are
taken from density matrices measured on the device, with a statistical error in
`force_details` ([how](#forces-variational)). `vasqa` and `valsqa` have no
force on a circuit device, and a supplied Hamiltonian has none anywhere. `sector="symmetry"` is refused too
(`ValueError`): it is a state-vector basis and this run builds none; `taper=True`
is the way to spend symmetry on qubits. For ADAPT it measures the pool gradients on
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
equals the commuting-group energy up to the leaf truncation (the run reports the
discarded tensor norm in `problem.factorized_measurement`); each basis is its own circuit, so an energy
costs `L + 1` circuits and `(L + 1) x shots` shots, sent as one job by the
Qiskit provider and as one task per basis on Braket, which
`measurement_budget` and `backend_options["run_budget"]` check
before the first job. The pool gradients of `"adapt-vqe"` stay on
the commuting groups. It needs a circuit device (`shots > 0`, a
hardware or fake device, or `execute_circuits=True`) and integrals to
factorize: a supplied or loaded Hamiltonian, a mapping other than
Jordan-Wigner, `taper=True` and `ansatz="hva"` raise `ValueError`; for
the other methods the option raises `ValueError`. A spinor model is
measured through complex Givens networks. A crystal (a quantum method
with `kpts`) takes the scheme like a molecule, on the model its
`crystal_orbitals` builds: a `"k-space"` model with `two_body`
double-factorized measures its own leaves, split by crystal momentum,
so the measured operator is the model's own and the crystal momentum
that restricts the pool stays on the problem; a model without a double
factorization is factorized from its dense tensor. A spin-free model
whose integrals are complex (complex Bloch orbitals) raises
`ValueError`, since its basis rotations are real; the spinor route
takes them. An unknown name raises `ValueError`.

### `symmetry_verification`

*bool, default False*

Post-selects the measured bit strings of a shot-based run on the Z2 symmetries of the
reference. The generators come from the same search as `taper=True`, and each has the
sign the reference determinant gives it. A string that has the other sign is a readout or
gate error, and it is discarded before any expectation value is formed; the values and
their standard errors are those of the kept shots. A generator is checked in a basis only
where it is diagonal: it must commute with every Pauli rotation of the circuit that
prepared the measured state and with the measured letters. A basis where no generator
applies is left untouched, and the run log says why. A basis whose every shot is
discarded raises `ValueError` naming the basis.

It is a scoped option of `"vqe"` and `"adapt-vqe"`; any other method given `True`
raises `ValueError`. It needs bit strings, so it is refused at construction when
`shots=0` (`ValueError`: a state-vector run measures nothing), with `taper=True`
(`ValueError`: tapering removed the qubits the symmetries act on), and with a provider
that returns no counts (`NotImplementedError`). Only the Braket provider returns counts;
the Qiskit provider, and so every IBM device, returns expectation values. A value that is
not a bool raises `TypeError`. The run log's `[SUMMARY]` gains a
`symmetry_verification` line with the fraction of shots kept
([the run log](#run-log-symmetry-verification)). What it does to a measured energy
is in [the measurement cost guide](#symmetry-verification).

### `max_steps`

*int, optional*

Length of the architecture-search chain, in edits. The architecture
searches only (`"vasqa"`, `"valsqa"`, `"subspace-vasqa"` and
`"subspace-valsqa"`): setting it for any other method raises
`ValueError`. Those methods default to 200.

### `min_length`

*int, default 0*

Smallest ansatz length. The search starts from the empty sequence, so
only `0` is accepted (`ValueError`) by the search methods; a value
other than the default raises `ValueError` for any other method.

### `max_length`

*int, default 20*

Largest number of operators in a searched ansatz; a positive integer
(`ValueError`). A value other than the default raises `ValueError`
for a method that is not a search method.

### `move_weights`

*dict, optional*

Relative frequency of the edit moves, with keys from `insert`,
`delete` and `replace`; moves not named get weight 0. `None`
weights all three equally. Another key (`swap` included: there is no
swap move) raises `ValueError`. A deletion or a replacement picks
its position by importance, which is the position itself: the later
the operator, the more likely it is to go (see `position_temperature`).
A value other than the default raises `ValueError` for a method that is
not a search method.

### `temperature`

*float or dict, optional*

Acceptance temperature of the search in the energy unit of the
results (eV, or Hartree with `atomic_units=True`). A number is
constant and takes no schedule; a dict with `initial` and `final`
anneals, and may add `schedule`, `"geometric"` (the default) or
`"logarithmic"`: `T_k = T0 (T1/T0)^(k/(N-1))` or
`T_k = T0 / (1 + a ln(1+k))` with `a = (T0/T1 - 1)/ln N`, for step
`k` of `N`. Any other key or schedule name raises `ValueError`, and
so does a negative or non-finite temperature, or a zero one unless
`initial` equals `final`. `None` anneals from 0.1 eV to 0.001 eV.
A value other than `None` raises `ValueError` for a method that is not
a search method.

### `length_penalty`

*float, default 0.0*

Energy penalty per operator in the search objective, in the energy unit
of the results. A value other than the default raises `ValueError` for a
method that is not a search method.

### `warm_start`

*bool, default True*

Start each re-optimization from the parameters already found. A
non-boolean raises `TypeError`. A value other than the default raises
`ValueError` for a method that is not a search method.

### `replace_start`

*{"zero", "inherit"}, default "zero"*

Starting parameter of an operator introduced by a replace move: zero
or the replaced operator's value. Anything else raises `ValueError`,
and so does a value other than the default for a method that is not a
search method.

### `screen_insertions`

*int, default 0*

Number of candidate insertions screened by gradient before one is
tried; 0 disables screening. It records its measurements, so it needs
a `record` directory (`ValueError` without one). Used with the
search methods; for any other method a nonzero value raises
`ValueError`.

### `proposal_temperature`

*float, default 0.1*

Temperature of the gradient-weighted operator draw of an insert or a
replace. It does not touch positions. A value other than the default
raises `ValueError` for a method that is not a search method.

### `position_temperature`

*float, default 0.5*

Temperature `tau_p` of the positional importance that draws the position
of a deletion, a replacement or an insertion slot: position `i` of a
sequence of length `L` has importance `(L - i + 1)/L` and weight
`exp(-I/tau_p)`, normalized; an insertion slot `s` has the weight of
position `s` in the sequence of length `L + 1`. Positive and finite
(`ValueError`; a `bool` or a value that is not a number is a `TypeError`). A value so small that the weights
of the first positions of a sequence of `max_length` operators
underflow also raises `ValueError`: the weight of the first position
relative to the last, `exp(-(1 - 1/L)/tau_p)` for `L = max_length`,
must stay a normal floating-point number (at least about `2.2e-308`),
which refuses `tau_p` below about 0.0013 at `max_length=20` (the
bound scales as `(1 - 1/L)/708`). Both are raised when `Mandacaru(...)`
is built, as are the ranges of `temperature` and `transfer_temperature`,
not when the run starts. A value other than the default
raises `ValueError` for a method that is not a search method.

### `proposal`

*{"gradient", "uniform"}, default "gradient"*

How edits are proposed; anything else raises `ValueError` for the
search methods, and a value other than the default raises `ValueError`
for any other method.

### `proposal_model`

*path or object, optional*

`"valsqa"` and `"subspace-valsqa"` only (`ValueError` for any other method,
including `"vasqa"`): a trained proposal model, or its file. `None` looks
for the model file in the `record` directory and, without one, falls
back to gradient proposals; `False` disables the model.

### `record`

*path or bool, optional*

Directory where the search stores its problems and edit chains as
training data. `None` uses the directory in `MANDACARU_PROPOSAL_DATA`
if set; `False` records nothing; `True` is refused (`ValueError`).
Setting it for a method that is not an architecture search
raises `ValueError`.

### `seed`

*int, optional*

Seed of the search chain, a nonnegative 64-bit integer (`ValueError`
otherwise); `None` draws a fresh seed. Setting it for a method that is
not a search method raises `ValueError`.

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

Skip the reverse pool screening of a delete or replace proposal, and the
reverse learned removal weights of an insertion or a replacement when a ready
VALSQA delete head is active, on Metropolis proposals already rejected against the
transition bound, preserving exact detailed balance on stochastic search
methods. Positional weights cost no measurement to compute, so there is no reverse
weight to skip for an insertion or a replacement under them; the pool screen of a
delete or replace proposal is skipped as above. `True` raises `ValueError` for a method that is not a search
method.

### `screen_hamiltonian_terms`

*int, optional*

Optional cap on the largest-magnitude Hamiltonian Pauli terms used when
screening candidate pool gradients for operator proposals (`None`
uses the full Hamiltonian). Exact energies remain in use for
relaxation and acceptance. Setting it for a method that is not a search
method raises `ValueError`.

### `strip_zero_operators`

*bool, default False*

Remove near-zero parameters (`|theta| <= 1e-14`) from the final/best
circuits after stochastic search completes. `True` raises `ValueError`
for a method that is not a search method.

### `carry_hessian`

*bool, default False*

Carry the optimizer's curvature (the SLSQP Hessian or the BFGS inverse Hessian)
across warm-started insert, delete and replace proposals of a search chain rather
than restarting from the identity. It needs `warm_start=True` and the SLSQP or BFGS
optimizer; without them the option has no effect. `True` raises `ValueError` for a
method that is not a search method.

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
double-factorized model has no dense tensor: MP2 natural orbitals and the model's `two_body` raise
`NotImplementedError`, while `measurement_scheme="double-factorized"` measures the model's own leaves.
Its analytic forces are the exact derivative at
a fixed kept set; a kept/dropped leaf eigenvalue gap below `1e-5` (relative) refuses (`NotImplementedError`).
Any other method,
representation or key raises `ValueError`. A crystal builds no
two-body tensor.

### `paw_dataset`

*str, optional*

Name of the PAW-LCAO dataset folder in the pseudopotential
library, for example `"pbe-sr"`. Without it the folder follows the
functional (see `xc`). Valid only with a PAW-LCAO basis
(`ValueError` otherwise, and when the basis dict names another
folder).

### `project_translation`

*{"auto", True, False}, default "auto"*

How the forces treat rigid translation. `False` returns the raw
negative energy gradient (the net force is then a measure of the grid
error). `True` and `"auto"` behave identically, and for a
single atom nothing is projected: otherwise the mean force is removed.
For the variational methods with a PAW-LCAO basis the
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
is declined (`accepted` is `False`) where the orbital phases are complex, which the
k-space orbitals are, and is verified on molecules only. Any other value raises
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
0.25 on PAW/plane-wave grids; on `NAO` crystals 0.5 for restricted and
0.3 for unrestricted preconditioned runs), `spin_mixing` (default 0.5
on unrestricted preconditioned `NAO` runs), `history` (default 7 on
PAW/plane-wave grids, 8 on `NAO` crystals), `algorithm` (`"diis"` /
`"pulay"`, `"linear"`, `"damped"`), and `eigensolver`.
A `NAO` crystal also takes `initial_guess` (`"auto"`, `"sap"`,
`"hcore"`; default `"auto"` uses `"sap"` at `float64` and `"hcore"` at
`float32`), `preconditioner` (`"auto"`, `"none"`, `"kerker"`,
`"resta"`, `"thomas-fermi"`, `"herbst-levitt"`,
`"herbst-levitt-hybrid"`; default `"auto"` selects `"resta"` with
`kerker_q0=0.68`, `resta_eps0=10.0` on `float64` semilocal `NAO`
crystals and `"none"` on hybrids or `float32`), `kerker_q0`,
`resta_eps0`, `level_shift` (in Hartree), and `multigrid_scf`
(`"auto"`, `"off"`, `"cascadic"`, `"vcycle"`; an explicit mode runs, or
the run log says why it could not; see [the NAO guide](#nao-levels)).
An unknown key raises `TypeError` at `run()`. Ignored for molecules.

### `eigensolver`

*{"auto", "direct", "davidson", "rmm-diis", "mixed", "pexsi"}, default "auto"*

Eigensolver algorithm for periodic Kohn-Sham diagonalization. `"auto"`
selects `"direct"` for `NAO` crystals (automatically promoting to
`"pexsi"` on large sparse Gamma-point semilocal smeared `float64`
supercells with at least 1000 orbitals) and `"davidson"` for
plane-wave and PAW-LCAO crystals. `"direct"` performs full dense
diagonalization. `"davidson"` uses block Davidson subspace iteration.
`"rmm-diis"` uses residual minimization with DIIS. `"mixed"` begins SCF
iterations using Davidson and switches to RMM-DIIS once the density
residual passes 0.01. `"pexsi"` uses pole expansion and selected
inversion on sparse Gamma-point semilocal smeared `float64` `NAO`
supercells. Periodic DFT only. A k-point that the SCF diagonalizes by
irrep of its little group ([the DFT guide](#dft-irrep-blocks)) is
solved with dense diagonalization of each block whatever this option
says; the other points follow it.

### `symmetry`

*bool or `"time_reversal"`, default True*

Reduce the k-mesh with the space-group operations of the cell (time
reversal is always used). A spin-orbit (spinor) calculation is reduced
by the space group when it is nonmagnetic and by its magnetic group
(the operations, alone or with time reversal, that keep the initial
moments) when atoms carry moments; a spin-polarized one without moments
keeps the full mesh. A collinear moment pattern keeps the
operations that map every atom onto an atom of the same element and
the same initial moment, and also those that map it onto an atom of the
opposite moment, each combined with the exchange of the up and down
channels, but only where those operations
list fewer irreducible points of the mesh than the operations that
preserve each moment: a swap that is a translation, an inversion or a
rotation another operation has saves no point (type-II NiO's swap is
a translation of its doubled cell: 4 points of the 2 x 2 x 2 mesh either
way, so it keeps 12 operations, not 24), so it would cost an
exchange in every average and a constraint on the state for nothing,
and the setup keeps the operations that preserve each moment (the
antiferromagnetic H pair keeps its 48, not 96). When it keeps them, the
density, the kinetic-energy density and the
potentials are averaged with that exchange, the rotations of the
exchanging operations reduce the mesh as well, and the cell moment of
such a state is zero. A run that cannot carry the exchange keeps only
the operations that preserve each moment, and the `kmesh_symmetry` line
of the run log says why (and says nothing when the structure has no such
operation): DFT+U (its occupations are not exchanged), a
hybrid functional, a meta-GGA and an rVV10 correlation (only `"lda"` and
`"pbe"` are checked against the whole mesh with the exchange), no mesh
to reduce, or no point saved; a spin-orbit
crystal keeps its anti-unitary operations instead. A state that breaks the exchange
symmetry on its own (a ferrimagnetic instability of an antiferromagnetic
start) is not reached with the operations kept: `symmetry=False` reaches it.
The k points of a crystal that uses the exchange are representatives
of stars whose members may be reached with the two channels swapped, so
their weights serve spin-summed quantities only: `get_eigenvalues()` and
`get_occupation_numbers()` raise `NotImplementedError` for such a crystal
(`symmetry=False` or `"time_reversal"` lists every spin at its own points).
With `symmetry=False` nonzero initial magnetic moments keep the full
mesh. `symmetry="time_reversal"` keeps no operation but pairs `k` with
`-k` on the mesh of a collinear magnet, which halves it (a scalar
collinear Hamiltonian is real in each channel, so the pairing is exact,
also with DFT+U and with a meta-GGA, whose shell occupations and
kinetic-energy density are the same at `k` and `-k`); what cannot be
served raises `NotImplementedError` by name: a spin-orbit crystal with moments or
two spin channels, a hybrid functional with moments, and explicit k points. A
real-time run after such an SCF is not refused: a kick breaks time reversal, so
the propagation lists the whole mesh and its log says why. A hybrid functional (`xc="hse06"`) is reduced
too, collinear (unpolarized or spin-polarized) or with nonmagnetic spin-orbit
coupling: its exact exchange rotates the occupied states of each
listed k-point to the rest of its star (the energy, the levels and the
analytic forces equal the full mesh's). When the operations reduce the
mesh no further than time reversal does, a hybrid keeps the
time-reversal half. A hybrid's analytic forces and stress on a reduced mesh
equal the full mesh's.
The `kmesh_symmetry` line of the `[SYMMETRY]` block of the run log says what the setup did
with the mesh: the whole mesh, time reversal alone, the crystal's operations or the magnetic
group; `symmetry=True` that keeps no operation reads `whole mesh (no operation kept)`
([the run log](#run-log-symmetry)).
The setup finds the operations to within 1e-4 bohr (5.3e-5 Angstrom) for positions and 1e-4
Bohr magneton for moments. The run log's `[SYMMETRY]` block and the calculator's `symmetry()`
and `irreducible_zone()` run that same detection with that same pair and take no tolerance:
they find the operations the setup found, with the exchange of the spin channels kept
exactly where the setup keeps it (the calculator's functional and `hubbard_u`, and the
`kpts` mesh; once the calculation has run or loaded a crystal, that crystal's own
answer), which it then restricts to those the real-space grid
and the mesh also carry ([the crystal guide](#bloch-symmetry)); the grid is unknown before a run,
so a view may count an operation the grid then drops. `symmetry()` returns a `CrystalSymmetry` whose fields include
`tolerance` (bohr), `moment_tolerance`, `magnetism` (`"none"`, `"collinear"` or `"axial"`),
`n_unitary` and `n_anti_unitary` (the unitary count includes the operations that exchange the
spin channels, 16 rather than 8 for four H atoms on a plaquette).
The `[SYMMETRY]` block of a run reads the crystal's own operations, so a crystal loaded from a
snapshot reports the group it averages with.
Any value but `True`, `False` and `"time_reversal"` raises `TypeError`. Ignored for molecules.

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
`"dft"`, a basis that is not PAW-LCAO (the shell is a projection on a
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

### `save_state`

*path, optional*

Write the converged state of the crystal's SCF to this path (`method="dft"`
on a periodic structure; other methods raise `ValueError`): the density and
moments, the potentials of the last diagonalization, the eigenvalues,
occupations and eigenvectors of every spin and k-point, the density matrices,
a meta-GGA's kinetic-energy density, the iteration record, the energies and
the solvation terms, in the repository's sectioned container (a manifest and
a SHA-256 trailer; the numbers are stored as their bits, four bytes each at
`precision="float32"`), and how each k-point was diagonalized in the last iteration.
A crystal with DFT+U or an external electric field raises `NotImplementedError`
before the SCF runs (their shell occupations and field grid are not in the
file), and so does a crystal that holds the points of some ranks only. Read it with
`load_state`.

### `load_state`

*path, optional*

Read a state written by `save_state` instead of running the SCF: the band
structure, the projected density of states, `get_gw` and the other readers
of a converged crystal then work from the file, with the numbers of the run
that wrote it (bit for bit; `test/integrations/test_crystal_state.py`). The
geometry, basis, functional, `precision`, `kpts` and the physical SCF options
(`smearing` and its width, `exxdiv_treatment`) must be the ones of the run that
wrote the file, and so must the PAW datasets, whose SHA-256 digests are in the
file's identity, and the environment of the SCF (an implicit solvent): a file of another calculation, a file whose checksum fails
(an edited or truncated file), a file of another format version and a file of
the first checkpoint format (`MNDSCF01`, which has no checksum) raise
`ValueError` naming the cause. The iteration limit, the mixing and the
tolerances are not part of the identity, since they do not decide which state
the SCF converges to. Mutually exclusive with `save_state`, `checkpoint` and
`resume`.

### `solvent`

*str or dict, optional*

An implicit continuum solvent (the self-consistent continuum model with a
density-dependent cavity), for `method="dft"` and, with `basis="NAO"`, for the
Hartree-Fock and variational methods of a molecule (`"rhf"`, `"uhf"`, `"ghf"`,
`"vqe"`, `"adapt-vqe"`; a variational method on a spinor reference takes no
solvent), `"rhf"`, `"uhf"`, `"vqe"` and `"adapt-vqe"` of a bulk crystal,
and the environment of a crystal embedding. A variational method holds the
reaction field of its Hartree-Fock reference in the Hamiltonian; its forces (and,
for a crystal, stress) include the response of that field. A variational method
of a crystal takes a solvent at `precision="float64"` only and without
spin-orbit coupling. The continuum box of a molecule is placed from the extremes of its
coordinates, and the forces include the motion of the box with the atoms that
set it. A preset name
(`"water"`, `"ethanol"`, `"methanol"`, `"acetonitrile"`, `"dmso"`, `"chloroform"`,
`"toluene"`, or `"vacuum"` for none) or a dict that starts from a preset (`"name"`,
default water) and overrides `eps_static`, `eps_optical`, `surface_tension`,
`rho_min`, `rho_max`, `debye_length` or `optical_mode`. An unknown name raises
`ValueError` when the calculation runs. The solvation terms come back as
`result.solvation` (electrostatic, cavitation, ionic and total energy in eV, the
cavity's surface area, the bulk potential plateau; `None` without a solvent) and as
the `[IMPLICIT SOLVATION]` run-log block; for a variational method of a molecule they
are those of its Hartree-Fock reference, whose reaction field the Hamiltonian holds.
The excited states of a molecule (`excited_state=`) and their forces run in a
solvent too, with `"rhf"`, `"uhf"` and `"dft"`. The solvent is part of the identity of a
state file (`save_state`).

### `solvent_optical_mode`

*str, optional*

How the solvent responds at optical frequencies in `get_dielectric_function`
and `get_gw`: `"equilibrium"`, `"nonequilibrium"` or `"gs_only"` (an unknown one
raises `ValueError` naming them). `get_dielectric_function` and `get_gw` also take it
per call.

### `electrolyte_conc`

*float, optional*

The concentration of a dissolved electrolyte, mol/L; it turns the solvent into
a Poisson-Boltzmann medium. `ionic_valence`, `electrolyte_temperature`, `pb_mode`
and `ion_exclusion_scale` below apply only with it.

### `ionic_valence`

*float, optional*

The valence of the ions of the symmetric electrolyte (default 1, a 1:1 salt).

### `electrolyte_temperature`

*float, optional*

The temperature of the electrolyte in kelvin (default 298.15).

### `pb_mode`

*str, optional*

The Poisson-Boltzmann mode of the electrolyte: `"linear"` (default) or `"nonlinear"`.
Any other value raises `ValueError`.

### `ion_exclusion_scale`

*float, optional*

The Stern-layer scale factor applied to the cavity's density thresholds for the ions
(default 0.25).

### `electric_field`

*sequence of 3 floats, optional*

A static external electric field in V/Angstrom, for `method="dft"`, `"rhf"`,
`"uhf"` and `"ghf"`: a molecule, or a periodic `method="dft"` calculation with
a PAW-LCAO basis. A `NAO` crystal raises `NotImplementedError`, and a quantum
method raises `ValueError`. A periodic calculation with a field cannot be saved
with `save_state`.

### `dipole_correction`

*bool, default False*

The planar dipole correction along the vacuum axis of a slab; it applies
without a field as well.

### `sawtooth_center`

*sequence of 3 floats, optional*

The fractional coordinates, in [0, 1), where the sawtooth of the field jumps;
the vacuum midpoint is found from the density profile when it is not given.

### `charge_analysis`

*str or sequence of str, optional*

Partial-charge partitions (`"bader"`, `"hirshfeld"`, `"voronoi"`) computed after
each calculation and stored in `calc.results["partial_charges"]`; the
[charges guide](../guide/charges.md) shows them, and
`result.partial_charges(method)` computes one on demand.

### `adaptive_exploration`

*bool, default False*

For the architecture searches with `transfer=True` (`"vasqa"`, `"valsqa"` and the
subspace variants): scale the search and proposal temperatures of each calculation by
a factor that starts at 1, is multiplied by 1.5 (up to 4) from the second consecutive
search that returns its starting sequence, and returns to 1 as soon as one changes
it. Without `transfer=True` it raises `ValueError`.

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

Make the calculation one excited state of a molecule or of an `NAO` crystal:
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
reference is a PAW-LCAO molecule (Kohn-Sham, Hartree-Fock with CIS for `"tda"`
and TDHF for `"casida"`, two-component `method="ghf"`, closed shell, open shell
or spinor), an all-electron (`NAO`) molecule, or an `NAO` crystal,
collinear or spinor (energy, forces and stress; `examples/excited_states/07_nao_crystal_excited_forces.py`).
The functionals and combinations each of these takes, and those that raise
`NotImplementedError` by name (a `PAW-LCAO` crystal among them), are listed in
[not yet available](#not-yet-available). A
root within 1e-6 Ha of another raises (a multiplet has no single gradient),
except on a spinor reference, where such a group takes the mean of its
roots and their gradients (the state-averaged energy and forces).
With `vdw="ts"` the dispersion of the ground state is added
unchanged. `get_excitations` still returns the excitations of the
ground state. Used by `method="dft"`, `"rhf"` and `"uhf"`.

## Notes

A `method="dft"` crystal calculation (any periodic direction, or
`load_crystal`) needs a PAW-LCAO basis. It refuses
`active_space`, `save_hamiltonian`, `scf_options`, `n_electrons`,
`mapping` and `kinetic="fd"` with `ValueError`.
