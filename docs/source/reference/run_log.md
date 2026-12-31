(run-log-reference)=
# The run log

A calculation can describe itself in a plain-text log: a fixed set of blocks of
`key: value` lines, readable by eye and by a line scanner. This page lists the
blocks that the calculator writes, with a real excerpt of each, and says which
block owns which fact. Everything below, except the layout excerpts of
`[EXCITED STATES]` and `[REAL TIME]`, was produced by running the calculator on
H2, LiH, a PAW-LCAO H2 and a PAW-LCAO water, with `txt=` and
`trace=True`. [What is still not
written](#run-log-not-written) is listed at the end.

## Turning the log on

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6])
atoms.center()
atoms.calc = Mandacaru(method="adapt-vqe", basis={"name": "NAO", "size": "SZ"},
                       grid_spacing=0.35, txt="adapt.log")
atoms.get_potential_energy()
```

- `txt="path"` writes the log to a file; `trace=True` writes the same blocks to
  standard output; both can be given at once. Without either, nothing is written.
  With `txt=` alone the calculator prints nothing to standard output, which is left to
  whatever an ASE optimizer prints there.
- **The log follows the run as it goes.** While a step runs, each SCF iteration, each
  optimizer evaluation of a fixed ansatz, each ADAPT growth step and each search proposal
  is written to the file (and to standard output with `trace=True`) and flushed the
  moment it completes, under a `[LIVE PROGRESS]` marker (the growth steps of
  `subspace-adapt-vqe` included); a fixed ansatz's evaluations
  come under `[OPTIMIZER EVALUATIONS]` (evaluation, clock time, energy and the lowest
  energy so far). When the step ends, its record replaces those rows in the file, so a
  finished log file holds the blocks below and nothing else; standard output cannot be
  rewritten, so there the record follows the live rows. A step that raises keeps its live rows and
  ends them with `[STOPPED]` and a `reason:` line naming the error; `parse_output`
  reads such a file, its SCF rows included. Only the calculation itself streams: the
  ADAPT inner minimizations, forces, `get_excitations`, `get_real_time` and
  `energy_levels` write their blocks when they end. The `time` column of a table is the
  clock when the row was written.
- Within one Python process, the first write to a path truncates the file and writes
  the start-up banner; later runs append their blocks, each headed with the next
  `step:` number. That is how a geometry relaxation becomes one continuous log with
  one set of blocks per geometry. A file already on disk from an earlier process
  is truncated by the first run of the new process.
- Standard output receives no banner.
- Energies are in eV, or Ha with `atomic_units=True`; the unit is in the key name
  (`reference_energy_eV`, `reference_energy_Ha`).
- Read a log back with `parse_output`, which returns a dictionary of the blocks
  (`system`, `basis`, `electrons`, `setup`, `scf_iterations`, `active_space`,
  `gradient_measurement`, `ansatz`, `iterations`, `markov_chain`, `summary`, `forces`, `excited_states`,
  `real_time`, `performance` and a `steps` list for a multi-step file; a key is present only when
  its block was written). The `scf_`-prefixed keys of `[SCF SETUP]` land in `setup`:

```python
from mandacaru.utils import parse_output

blocks = parse_output("adapt.log")
print(blocks["summary"]["optimal_energy_eV"])
```

A periodic calculation (a crystal) writes `[SYSTEM]` (from a geometry), `[BASIS]`,
`[ELECTRONS]`, `[SCF SETUP]`, `[SCF ITERATIONS]` and a framed `[SCF SUMMARY]`.

## Which blocks a run writes

| Block | Written by | When |
| --- | --- | --- |
| Banner | every run, once per file | Top of a freshly opened file only |
| `[SYSTEM]` | runs from a geometry | Always for them; a run from a Hamiltonian has no geometry and writes none |
| `[BASIS]` | every run | Always (a run from a Hamiltonian states only the precision) |
| `[ELECTRONS]` | every run | Always |
| `[SYMMETRY]` | runs from a geometry | After `[ELECTRONS]`: the point group of a molecule or the space group of a crystal, and how a crystal's k mesh was reduced ([below](#run-log-symmetry)) |
| `[SCF SETUP]`, `[SCF ITERATIONS]` | runs from a geometry | After `[ELECTRONS]`: the mean-field reference of every molecular method, and a crystal's SCF |
| `[ACTIVE SPACE]` | quantum methods | Only when `active_space=` reduced the register |
| `[EMBEDDING]` | quantum methods | Only when `embedding=` is set: the partition, its diagnostics and the energy terms of the embedding ([below](#run-log-embedding)) |
| `[ENERGY MEASUREMENT]` | quantum methods | Only for a shot-based run (`shots > 0`) |
| `[GRADIENT MEASUREMENT]` | quantum methods | Only for a measured-gradient run (`shots > 0` with `adapt-vqe`) |
| `[OPTIMIZATION SETUP]` | quantum methods | Always for them |
| `[ANSATZ]` | `vqe`, `subspace-vqe` | Always for them: the fixed ansatz and its circuit ([below](#run-log-ansatz)) |
| `[ITERATIONS]` | `adapt-vqe` | One row per accepted operator |
| `[MARKOV CHAIN]` | `vasqa`, `valsqa` | One row per proposal |
| `[VARIATIONAL QUANTUM SUMMARY]` | quantum methods | Always for them |
| `[SCF SUMMARY]` | `rhf`, `uhf`, `ghf`, `dft` | Always for them |
| `[FORCES]` | any method | Each time forces are computed |
| `[EXCITED STATES]` | `rhf`, `uhf`, `dft` | Each time `get_excitations()` is called, at the end of the file ([below](#run-log-excited-states)) |
| `[REAL TIME]` | `rhf`, `uhf`, `dft` | Each time `get_real_time()` is called, at the end of the file ([below](#run-log-real-time)) |
| `[G0W0 QUASIPARTICLE ENERGIES]` | `dft` on a crystal | Each time `get_gw()` is called, at the end of the file: the reference functional, whether the symmetry-reduced mesh was used, the Kohn-Sham and quasiparticle direct and indirect gaps and the wall time |
| `[XAS / XANES]` | `dft` on a crystal | Each time `get_xas()` is called, at the end of the file: the reference, the absorbing atom, the core-hole shell, the core eigenvalue, the energy shift and the number of transitions, and a `warning` line when the dataset was not generated with the requested core hole |
| `[PERFORMANCE]` | any method | At the end of every ASE calculation (`get_potential_energy`, `get_forces`), after `[FORCES]`; never from a direct `run()` |
| `[GEOMETRY OPTIMIZATION SUMMARY]`, `[RELAXATION COMPLETE]` | a relaxation | When you call `write_optimization_summary` |

`vqe`, `subspace-vqe` and `subspace-adapt-vqe` write no progress table in the
finished log: a fixed ansatz is one minimization (its evaluations are written live
while it runs, as said above), and the subspace methods report levels through the
result object.

## The banner

The first block of a file is the banner: the wordmark, then one table each for the
program, the machine, Python and the packages the run imported.

```text
-----------------------------------------------------------------
    version:       26.10.43
    developed by:  Leandro Seixas Rocha
    website:       https://mandacaru.seixas.dev
    repository:    https://github.com/seixas-research/mandacaru
    documentation: https://mandacaru.readthedocs.io/
-----------------------------------------------------------------

System:
├── architecture: arm64
├── platform:     Darwin
├── user:         leseixas
├── hostname:     safira
├── cwd:          /path/to/the/run
└── PID:          66983

Python:
├── version:    3.14.7 | packaged by conda-forge | ...
└── executable: /path/to/envs/mandacaru/bin/python

Dependencies:
├── ase version:         3.29.0     [/path/to/site-packages/ase]
├── numpy version:       2.5.3      [/path/to/site-packages/numpy]
...
```

The banner owns the program version, the machine and the package versions. No
other block repeats them.

## `[SYSTEM]`

The geometry of this step, the cell and the periodicity.

```text
[SYSTEM]
    step: 1
    units: angstrom
    n_atoms: 2
    geometry:
        H       3.0000000000     3.0000000000     2.6300000000
        H       3.0000000000     3.0000000000     3.3700000000
    cell_present: True
    cell_vectors:
        a1 = [  6.0000000000   0.0000000000   0.0000000000]
        ...
    cell_lengths: a=6.0000000000 b=6.0000000000 c=6.0000000000
    cell_angles: alpha=90.000000 beta=90.000000 gamma=90.000000
    pbc: a=False b=False c=False (non-periodic)
    initial_magnetic_moments: (not provided)
```

A cell and periodicity are different facts: the cell is the box the grid is cut
from, `pbc` says which axes repeat. `initial_magnetic_moments` lists the moments of
the `Atoms` object, one per atom (`[1.0, -1.0]`; all zeros when none were set). It
records the input: moments that sum to zero do not select a spin state, and the spin
populations that result are in `[ELECTRONS]`.

## `[BASIS]`

The basis that ran, not the options that were typed. For an all-electron basis:

```text
[BASIS]
    name: NAO
    family: all-electron
    options: {diffuse: 0, extra: None, integration_level: 1, linear_dependence_tol: 0.0001, n_polarization: 0, n_zeta: 1, onset: 5.66917837387731, points: 4000, r_max: 25.0, reference_functional: lda, relativity: none, scale: 1.0, spin_orbit: False, tail_norm: 0.0001, valence_tail: 0.01, wall_radius: 7.558904498503081, width: 1.8897261246257702}
    basis_functions: 2
    s_min: 2.138e-01
    precision: float64
    functions:
        symbol  atoms  functions_per_atom
        ---------------------------------
        H       2      1
```

`options` follows `family` when the basis has options (above, the `NAO` `SZ` basis of H$_2$,
lengths in Bohr), as the native engine received them, defaults resolved. `basis_functions` is the number of
basis functions of the whole system, and `functions` counts them per element.
`s_min` is the smallest eigenvalue of the overlap matrix of those functions on the grid (with the
PAW overlap corrections, for a PAW-LCAO basis), the matrix whose inverse square root the
Löwdin frame applies: near 1 for a basis that is well conditioned, small for one whose
functions nearly repeat each other (diffuse shells of atoms that sit close together). The
engine refuses a basis whose `s_min` is 1e-10 or below ("linearly dependent on this grid"), so
a run that reaches this block always states a value above it. `precision` is the one place
the storage precision is stated.

A PAW-LCAO basis resolves what the options left alone: the defaults (confined by
`energy_shift`, Fourier-filtered), the radii an `energy_shift` gives each orbital, and
the dataset files with the digest of their physics content (`content_sha256`).

```text
[BASIS]
    name: PAW-LCAO
    family: PAW-LCAO (projector augmented wave (Bloechl 1994), frozen core, multipole compensation)
    size: DZ
    zeta_split: first_zeta: tail norms 0.15, 0.31, 0.54 (norm of the tail, every zeta split from the first)
    projector_basis: raw
    polarization_method: gaussian (quasi-Gaussian: ...)
    energy_shift: 0.02 eV
    semicore_zetas: 2
    confinement_potential: A exp(-(r_c - r_i)/(r - r_i)) / (r_c - r), A = 12 Ha, r_i = 0.6 r_c
    diffuse: off
    filter_cutoff: 5.5415 Bohr^-1 (417.81 eV), filtered (auto: 1 x Nyquist)
    local_potential: range-separated: long range on the grid, short range on atom-centered quadrature
    dataset_xc: LDA (atomic reference; the exact one-center Coulomb tensor and the frozen core's exchange)
    paw_dataset: lda-sr (/path/to/mandacaru-paw/lda-sr)
    basis_functions: 4
    s_min: 1.123e-02
    precision: float64
    datasets:
        symbol  Z  Z_ion  l_max  r_cut_Bohr  source     content_sha256
        ...
    orbitals:
        symbol  n  l  zetas  polarization  r_c_Bohr    r_c_Angstrom  eps_free_eV  eps_basis_eV  shift_eV
        ...
    functions:
        symbol  atoms  functions_per_atom
        ---------------------------------
        H       2      2
```

A plane-wave basis (`basis={"name": "planewave", ...}`) states its cutoff, the plane waves of every
k-point (the distinct counts), the number of bands and the grid, then the dataset set and the datasets
it read in the lines of a PAW-LCAO crystal. It has no basis functions, orbital radii or `s_min`. A
stress asked below the cutoff that makes it converged adds one `warning` line ([the plane-wave
guide](../guide/plane_waves.md)).

```text
[BASIS]
    name: planewave
    family: PAW (projector augmented waves, the PAW-LCAO datasets) in a basis of plane waves
    cutoff_energy: 300 eV
    plane_waves: 459 / 476 / 468 per k-point
    bands: 8
    grid_nodes: 25 x 25 x 25
    dataset_xc: PBE (atomic reference; the dataset's frozen one-center Hartree and exchange-correlation terms)
    paw_dataset: pbe-sr (/path/to/mandacaru-paw/pbe-sr)
    warning: the stress is formed at the fixed set of plane waves of 300 eV; below 327 eV it differs from the slope of the energy by more than 0.1 GPa for silicon (harder datasets need more)
    precision: float64
    datasets:
        element  Z   valence_e  l_max  r_cut_bohr  file        sha256
        ...
```

A quantum method on a crystal solves the supercell of its `kpts` mesh, which the engine builds from the
crystal's setup request; no basis recipe is resolved in Python, so its `[BASIS]` states only what the
engine holds: `name`, `supercell` (the mesh and the number of primitive cells), `basis_functions` and
`s_min` (of the supercell), `precision` and the `functions` table (per primitive cell). The resolved
options, the datasets and the orbital radii of a PAW-LCAO supercell are not written.

`content_sha256` is the SHA-256 of what a dataset says, not of the bytes of its file: the
scalar record and the radial tables, without the format version and the core states that
every dataset file (format 3 or 4) carries. A dataset file and its re-encoding with
another compression codec therefore share one digest, and any change of a stored number changes
it. It is the digest a saved crystal pins each dataset by ([the DFT guide](../guide/dft.md)).

`datasets` and `orbitals` come first and `functions` last; between them a Gaussian
polarization shell adds `polarization_shells`, and diffuse shells add `diffuse_shells`
and `diffuse_box` ([below](#run-log-basis-diffuse)). `orbitals`
has one row per basis state and no other: a dataset channel that holds no state (the 2p of
hydrogen) is not a basis function and has no row. `zetas` counts the zeta shells of the
state; `polarization` counts the polarization shells the engine built and stands on the row
of the state they are built from, the valence state one `l` below the lowest `l` of those
shells (the `based_on_l` of `polarization_shells`): the 1s of hydrogen, and the 4s of calcium,
whose p shell fills the `l` its valence leaves empty. Every other row reads 0. An orbital reads `unconfined` for its radius, with a
shift of 0, only when the basis asked for it (`energy_shift=None`, or `None` for that
element in a mapping). A mapping that names neither an element nor `"*"` raises, so an element
is never unconfined by omission. With an unconfined basis (`energy_shift=None`) `energy_shift` reads `unconfined` and there is
no `confinement_potential` line. `local_potential` and `dataset_xc` describe how the
native engine integrates the local potential and the one-center terms.

(run-log-basis-diffuse)=
### The diffuse tables

A molecule whose PAW-LCAO basis carries the `diffuse` option writes two more tables,
`diffuse_shells` and then `diffuse_box`, after `orbitals` (and `polarization_shells`)
and before `functions`; the `diffuse` line above them states the recipe. Rows are
elided here, as in the sample above.

```text
    diffuse_shells:
        symbol  l  index  rms_Bohr  rms_Angstrom  reference_l  reference_rms_Bohr  alpha_Bohr^-2  r_cut_Bohr  r_cut_Angstrom  residual  status
        ...
    diffuse_box:
        atom  symbol  r_cut_Bohr  r_cut_Angstrom  face_distance_Bohr  face_distance_Angstrom  grid_norm
        ...
```

`diffuse_shells` has one row per shell the recipe asked for, the rejected ones
included. `rms` is the shell's rms radius, `reference_l` and `reference_rms` the
free-atom valence orbital that scaled it, `alpha` the exponent of its quasi-Gaussian
and `r_cut` its support. `residual` is the squared norm left after the shell is
orthogonalized against its atom's functions of the same `l`, and `status` is `accepted`
or `rejected`; a rejected shell, whose residual fell below the linear-dependence
tolerance, is not in the basis. The table is written whenever the recipe built any row.

`diffuse_box` is written when at least one diffuse function was accepted, with one row
per atom that carries one. `r_cut` is the largest accepted support radius of that atom
and `face_distance` the distance from the atom to the nearest face of the grid box (the
cell). `grid_norm` is the smallest, over the atom's diffuse functions, of the squared
norm sampled on the grid divided by the radial norm: 1 means the grid holds the function.
A value below `1 - 1e-4` is the condition behind the `RuntimeWarning` that begins "the cell
cuts" ([diffuse functions](#paw-lcao-diffuse)).

`[BASIS]` is the only owner of both tables; a run without diffuse shells writes neither,
and a crystal, which refuses `diffuse`, writes no such table.

## `[ELECTRONS]`

How the electronic problem was posed: the discretization first, then the encoding and
the size of what came out. For a quantum method from a geometry, thirteen fields in
this order (`basis` is owned by `[BASIS]`):

```text
[ELECTRONS]
    grid spacing: 0.35 Angstrom (requested)
    grid points: 18 x 18 x 18 (spacing 0.3500 x 0.3500 x 0.3500 Angstrom)
    kinetic operator: spectral
    k-points: Gamma (1x1x1 Monkhorst-Pack)
    charge: 0
    spin-polarized: False (multiplicity 1)
    reference state: hartree-fock
    Z2 tapering: none
    mapping: Jordan-Wigner
    Hamiltonian: 15 Pauli terms
    spatial orbitals: 2
    electrons (alpha, beta): (1, 1)
    qubits: 4
```

`Z2 tapering` is `none` unless `taper=True`. A tapered run states the qubits removed, the
register they were removed from, the sector signs of the symmetry generators, the noise
cut of the search and what the cut dropped:

```text
    Z2 tapering: N qubit(s) removed from a M-qubit register, sector signs (+ ...); symmetry search ignores Hamiltonian terms below 2.721e-07 eV; dropped terms: K symmetry-breaking Hamiltonian term(s), 1-norm X eV
```

`N`, `M`, `K` and `X` stand for the run's numbers, with one sign per generator removed.
The search reads only the Hamiltonian terms with `|c|` of at least 1e-8 Hartree, because a
grid Hamiltonian carries its point group only to the accuracy of its integrals (the
integrals a symmetry forbids are about 1e-10). The cut is written in the log's energy
unit (`2.721e-07 eV` is 1e-8 Ha; `atomic_units=True` writes `1.000e-08 Ha`). `K` counts the
terms below the cut that break a symmetry found, which tapering drops, and `X` is their
1-norm, which bounds the shift of any eigenvalue: the energy error tapering can
introduce. The cut and the count are written on every tapered run, zero included; a run
whose dropped 1-norm exceeds 1e-6 Hartree is refused by name instead. The line adds the
count of pool generators dropped as symmetry-changing (`; dropped generators: G
symmetry-changing pool generator(s)`) only when there are any; "dropped terms" are always
Hamiltonian terms and "dropped generators" always pool generators. For water in the `NAO` `SZ`
basis (frozen oxygen 1s, six active orbitals) the engine finds four generators:
`4 qubit(s) removed from a 12-qubit register`, the two particle-number parities and two
spatial Z2s (the two mirrors), with no term dropped. A
spatial parity is found only when the orbitals carry the symmetry. A Hamiltonian with
no symmetry to remove says `none found`. The `qubits` field is then the tapered width.
`sector="symmetry"` without `taper=True` runs the same search with the same cut, but
removes no qubit: it writes the cut clause on the `state_vector_backend` line instead
(below), never on both ([the `sector` option](#options-reference)).
`grid points` is what the cell turned the requested spacing into. `Hamiltonian` is the
number of Pauli terms the native problem holds. A line
`two-body integrals: Cholesky factors, tolerance ..., rank ..., largest residual
diagonal ...` (it also states the rank against the number of basis functions; the
tolerance and the residual are energies in the log's unit, eV, or Ha with
`atomic_units=True`) follows
`kinetic operator` when you passed `two_body=`; a run that did
not ask for a factorization says nothing about it. With
`"representation": "double-factorized"` the same line goes on: `; double-factorized
active-space tensor, truncation ..., K of E eigenpairs in L of C leaves (N numbers), energy
change bound ...`. It states the truncation you gave, the eigenpairs and leaves the model
kept out of those the factorization produced, the numbers it stores, and the bound reached
on the change of any energy, all energies in the log's unit. The truncation acts on the
Cholesky leaves only: the correction leaves of a PAW molecule are kept whole, apart from
their roundoff pairs. A model that dropped pairs adds `; smallest kept/dropped eigenvalue
gap G (leaf N)`: the smallest relative gap in magnitude between a kept and a dropped
eigenvalue over the Cholesky leaves, a number without unit, and the leaf that holds it. A
model that dropped nothing (truncation 0) has no such pair and writes neither. After the
model has taken an analytic force the line goes on with `, crossing of that leaf D Angstrom
away` (Bohr with `atomic_units=True`): the gap of the leaf of the smallest gap over its
rate of change with the nuclear coordinates at fixed orbital coefficients. It is a
report; the force is refused when the smallest gap itself is below 1e-5
([the force](#forces-crossing)). The step's record is written when the step ends,
before a force of the same request is taken, so the clause appears in a line written after
an earlier force on that model, and the model's `two_body_report` always carries
`crossing_gap`, `crossing_rate_per_bohr` and `crossing_distance_bohr` once a force has
passed. A run whose Hamiltonian was
not built says `not built` after the truncation
([the double-factorized representation](#double-factorized-representation)). A run from a
Hamiltonian file saved by such a model has no grid, yet still writes
`two-body integrals: double-factorized active-space tensor (recorded in the loaded
Hamiltonian), truncation ..., energy change bound ...`, read from the file's
`metadata.two_body` (`representation`, `truncation_ev`, `error_bound_ev`, in eV in the file
whatever the log's unit). A classical run (`rhf`, `uhf`,
`ghf`, `dft`) writes no `reference state`, `Z2 tapering`, `mapping`, `Hamiltonian` or
`qubits`: a line `Jordan-Wigner` would describe a calculation that did not happen. A
calculation from a Hamiltonian has no grid, kinetic operator, k-points or charge.
Above 20 qubits a line `operator_details: omitted (...)` follows and the operator
column of the iteration table reads `(omitted)`.

A crystal writes the cell instead:

```text
[ELECTRONS]
    grid spacing: 0.3 Angstrom (requested)
    grid points: 9 x 9 x 9 (non-orthogonal step vectors)
    k-points: 2x2x2 Monkhorst-Pack, 3 in the calculation
    charge: 0
    spin-polarized: False
    spin-orbit (spinor): False
    basis functions per cell: 2
    electrons per cell: 2
```

`k-points` gives the mesh and the number of points left after symmetry; how the mesh came
to that list (whole, halved by time reversal, reduced by the crystal's operations) is the
`kmesh_symmetry` line of [`[SYMMETRY]`](#run-log-symmetry). A crystal's
`[ELECTRONS]` has no per-spin particle counts and no multiplicity. Its occupations
are smeared, and its moment need not be an integer. The moment is a result of the
SCF, so it is the last column of the iteration table.

(run-log-symmetry)=
## `[SYMMETRY]`

The symmetry of the structure the run started from: the point group of a molecule, the
space group of a crystal, and what the run did with it. A run from a geometry writes it
after `[ELECTRONS]`. A molecule:

```text
[SYMMETRY]
    system_kind: molecule
    point_group: C2v
    point_group_operations: 4
    orbital_symmetry_group: C2v (operations within 0.02 bohr; keeps degenerate orbital multiplets whole in a symmetry-selected active space)
    time_reversal: preserved (Type II nonmagnetic symmetry)
```

* `point_group` is the Schoenflies label of the group the atoms have to within 1e-4 bohr,
  and `point_group_operations` is its order. The label is the true group: a polyhedral
  group (`T`, `Td`, `Th`, `O`, `Oh`, `I`, `Ih`) is read from its axes of fold 3 or more,
  any other from its principal axis, the half turns perpendicular to it, a mirror normal
  to it, the mirrors containing it and its improper rotations, and the inversion is never
  counted as a mirror. A log written before 2026-11-29 names eleven groups wrongly: C2h as
  C2v, C4h as S8, C6h as S12, D3h as D3d, D5h as D5d, D6h as Th, D3d as D3h, D5d as D5h,
  D6d as Td, S6 as C3h and D12 as O; its orders and the other labels are right.
* A molecule whose atoms lie close to a line (a needle: a chain, a ring or a rhombus, from a
  few times the 1e-4 bohr tolerance to about a tenth of a bohr off the axis) has operations
  that the coordinates fix only to the coordinate noise divided by that distance. The
  operations the program finds are therefore closed to a group before the label reads them,
  and the label and the group read exact products: coordinates written to six decimals, or
  noise of a tenth of the tolerance per atom, do not change the label. The closure applies to
  any geometry whose operations close worse than 1e-9, not only a needle, so a number computed
  from the operations of such a geometry (the symmetrized SCF, the orbital irreps, the pool
  pruning, the force projection) can move by the same tilt, about 1e-6 at an atom 1 bohr from
  the axis; exactly symmetric input does not move. Operations that cannot be closed are
  written as `point_group: unresolved` with the number of operations found, never as a
  symbol read off something that is not a group. That happens when the found operations are
  not a group table, as at noise of about a third of the tolerance per atom, where a needle
  can lose an operation, or when averaging them onto a group would take an atom farther from
  its image than the tolerance (seen from noise of 0.4 of the tolerance). The block then
  writes no representation text and no operation count of a group, and its magnetic and
  double-group lines say `unresolved`. A needle at a third of the tolerance can also lose an
  operation and keep a smaller group that does close; that is read as the smaller group, with
  no warning. A run that symmetrizes with an unresolved molecule is refused by name (the
  operations "are not a group"). `orbital_symmetry_group` reads `unresolved` in the same way
  at its own tolerance, and `active_space={"symmetry": True}` then reads the molecule as having
  no point group (the identity alone: every orbital is its own multiplet) and does not raise.
* A linear molecule is `C*v` or, with an inversion center, `D*h`, and its order reads
  `continuous axial (C*v)`; an atom is `K_h (spherical atom)` with `continuous SO(3) x C_i`.
  The continuous group has no finite list, so the operations the program applies
  (the orbital multiplets of `active_space={"symmetry": True}`, and the moment and
  double-group counts below) are a sample of it: `2 (2 l + 1)` operations for `C*v` and
  `4 (2 l + 1)` for `D*h`, rotations about the axis with and without a mirror through it,
  with `l` the largest angular momentum of the functions they act on. A `g` shell
  (`l = 4`) is therefore mixed by the sample, which eight rotations never did. The active
  space takes `l` from the basis in hand (20 operations for N2 in a basis with `l = 2`);
  this block takes the largest `l` any basis can hold, 8, so the sample is 34 operations
  for `C*v` and 68 for `D*h`. These counts do not reach the log, because a count of the
  sample is not a group order. A magnetic linear molecule with its moments along the
  axis has a continuous magnetic group too, and writes `continuous axial` in
  `magnetic_operations` and `double_group_order`, as `point_group_operations` does; its
  unitary subgroup is `C*h` for a `D*h` molecule and `C*` for a `C*v` one (an axial moment
  is kept by the rotations about the axis, the inversion and the horizontal mirror, and
  reversed by the vertical mirrors and the perpendicular half turns). With a moment across
  the axis the group is finite and exact, whatever the direction across: only the
  operations that fix that direction are unitary (`Cs` for `C*v`, `C2h` for `D*h`), and
  `magnetic_operations` counts them (`2 unitary, 2 anti-unitary`, `4 unitary, 4
  anti-unitary`).
* `orbital_symmetry_group` is the group found at 0.02 bohr, the tolerance
  `active_space={"symmetry": True}` builds its orbital multiplets with, and it can be
  larger than `point_group`. The label reports the group at the precision of the
  coordinates, 1e-4 bohr. The orbitals have to keep a multiplet whole that is degenerate
  only to the accuracy of the geometry's relaxation (forces of 1e-3 Ha/Bohr leave atoms
  about 1e-3 bohr off): a relaxed ammonia with one hydrogen 1.3e-3 Angstrom out of place
  is `Cs` by `point_group` and `C3v` by `orbital_symmetry_group`, and its `e` pair stays
  one set. At 1e-4 bohr that pair would be `a'` and `a''`, and a selection could split it.
  Both lines use the same classifier; only the tolerance differs. A hydrogen moved by
  more than 0.02 bohr loses the operations in both.
* A run with spin polarization or initial moments adds `magnetic_symmetry`,
  `magnetic_group_type`, `magnetic_point_group` (the unitary subgroup),
  `magnetic_operations` (`n unitary, n anti-unitary`) and `magnetic_symmetry_discussion`
  before `time_reversal`; without them `time_reversal` is `preserved`. A spin-orbit run
  (`ghf`, a `-fr` dataset, noncollinear moments) adds `spin_orbit_double_group` and
  `double_group_order` (a crystal also `double_group_irreps`) and `double_group_discussion`.

A crystal writes the space group and one line for its k mesh:

```text
[SYMMETRY]
    system_kind: periodic crystal
    space_group: Fd-3m (No. 227)
    ...
    kmesh_symmetry: reduced by crystal symmetry (48 kept operations; time reversal alone would list 8 points)
    ...
```

`space_group_operations` gives the total, the rotational cosets and the pure
translations (a supercell has more than one). `kmesh_symmetry` says how the setup
brought the mesh to the points `[ELECTRONS]` lists, so it reports what happened, not what
`symmetry=` asked for. The number of listed points and the mesh are `[ELECTRONS]`' and are
not repeated. The line begins with one of:

| Wording | What the setup did |
| --- | --- |
| `whole mesh (...)` | Every point of the mesh is listed: a `symmetry=True` that keeps no operation on a crystal whose mesh time reversal does not halve (a magnetic crystal, a spinor crystal with two spin channels) reads `whole mesh (no operation kept)`, as does a 1 x 1 x 1 mesh. On a crystal whose mesh time reversal does halve, no operation kept reads `reduced by time reversal alone (no operation kept)` |
| `reduced by time reversal alone (...)` | Time reversal halves the mesh and no operation reduces it further: `(no operation kept)` or `(n kept operations, none reducing it further)`; `symmetry=False` on a mesh that has points to pair is this |
| `reduced by crystal symmetry (n kept operations; time reversal alone would list T points)` | The kept operations list fewer points than time reversal alone, `T` |
| `reduced by the magnetic group (...)` | A crystal whose setup does not halve a mesh by time reversal (a magnetic crystal, or a spinor crystal with two spin channels) has a mesh below the whole one: its kept operations did it, never time reversal |
| `unexplained reduction (...)` | No operation was kept, and the mesh is not whole: either it is not what time reversal alone leaves, or the setup halves nothing by time reversal (a magnetic crystal) and the mesh is reduced anyway. The setup cannot produce this, so the line marks a defect |
| `explicit k points, no mesh to reduce (...)` | `kpts=` gave the points, so there is no mesh |
| `not recorded (the crystal carries no setup)` | The crystal was loaded from a snapshot, which holds no record of the request |

A collinear magnet that holds a moment and its opposite (an antiferromagnet) may keep operations
that map each atom onto one of the opposite moment, each with the up and down channels
exchanged. When the crystal averages with some, the line ends `; n of the kept operations
exchange the spin channels` (the crystal's own count: a crystal loaded from a snapshot says it too,
after `not recorded`). A magnet that has such operations but does not use them keeps only the
operations that preserve each moment, and the line ends `; the operations that exchange the spin
channels are not used (reason)`: the reason is the run (DFT+U, a hybrid, a meta-GGA, an rVV10
correlation cannot carry the exchange), the mesh (the exchanging operations would list no fewer
irreducible k points, so they would cost an exchange in every average and a constraint on the
state for no saving), or explicit k points (there is no mesh to reduce). A structure with no
such operation, a ferromagnet and a nonmagnetic crystal add nothing.

A crystal's block and its setup use one detection of the operations: the same function with
the same structure, moments and tolerances. The block calls it again when it writes the log, and
the result is the same by construction, so the log names the group the setup works with. The
detection has one tolerance pair: positions to 1e-4 bohr
(5.3e-5 Angstrom) and moments to 1e-4 Bohr magneton. `calc.symmetry()` and
`calc.irreducible_zone()` run the same detection with the same pair and take no tolerance
([the crystal guide](#bloch-symmetry)). `space_group` and `space_group_operations` name the
space group the detection found for the species alone; `n kept operations` of
`kmesh_symmetry` is the subset of those operations that the moments, the real-space grid and
the k mesh also carry, so it can be smaller than `space_group_operations`. Because the
search is the same, a cell distorted by less than the position tolerance reads as the same
group in all of them (diamond silicon with one atom moved 2e-5 bohr is `Fd-3m`, 48
operations, in the block and in the setup), and a distortion above it lowers the group the
block names and the one the setup works with together (one atom moved 3e-4 bohr is `Imma`
with 8 operations found by both). Collinear moments within 1e-4
of each other are one class, whatever rounding boundary lies between them (moments 1.00004
and 1.00006 are one class).

The magnetic lines of a crystal report the operations the moments keep (before the grid and
the mesh filter them), by the kind of moments the run was given:

* A collinear start (moments along `z`, no spin-orbit dataset) keeps the operations that map
  every atom onto an atom of its element and moment class, so no operation reverses a moment:
  `magnetic_group_type` is the Type I unitary magnetic group and `magnetic_operations` reads
  `N unitary, 0 anti-unitary`. A ferromagnetic two-atom bcc iron cell reads `96 unitary, 0
  anti-unitary`. An antiferromagnetic one reads `48 unitary, 0 anti-unitary`: the operations that
  map an atom onto one of the opposite moment (here the translation between the two atoms), with
  the swap of the two spin channels, are not used when they list no k point fewer than these 48,
  nor when the run cannot carry the swap (DFT+U, a hybrid, a meta-GGA, an rVV10 correlation);
  `kmesh_symmetry` says which. When the crystal does average with the swap (the black-white
  Type III/IV group) the line reads `N unitary (F exchanging the spin channels), 0 anti-unitary`:
  four H atoms on a plaquette, whose swap is a quarter turn that reduces the mesh, read `16
  unitary (8 exchanging the spin channels), 0 anti-unitary`. `F` is the crystal's count, the one
  `kmesh_symmetry` prints; the other counts of the line are the detected group's.
* A spinor start (a spin-orbit dataset) treats the moments as axial vectors; its
  `magnetic_operations` counts the unitary operations and the anti-unitary ones (a rotation
  times time reversal) that leave them invariant.
* A magnetic run with no initial moments (every moment within 1e-4 Bohr magneton of zero)
  writes `magnetic_symmetry: no initial moments: the operations above act on the species
  only`, and no group of moments: the log invents none.

## `[SCF SETUP]` and `[SCF ITERATIONS]`

The mean-field calculation every method starts from, in the unit of the log:

```text
[SCF SETUP]
    scf_method: restricted Hartree-Fock (closed shell)
    scf_max_iterations: 300
    scf_convergence_Hartree: 1e-09 (energy change and residual)
    scf_acceleration: DIIS
    scf_eigensolver: direct
    scf_initial_guess: sap
    scf_history: iterations of the lowest-energy start

[SCF ITERATIONS]
     iter    electronic_energy (eV)               dE (eV)        residual
    ---------------------------------------------------------------------
        1            -48.0113440143                     -       6.217e-15
        2            -48.0113440143         +0.0000000000       1.110e-15
```

A `precision="float32"` run of a molecule states, at the end of the block, the thresholds that
float32 put above the ones asked for: `float32_degeneracy_window` (a Kohn-Sham run shares one
occupation among levels closer than 16 rounding units of the deepest one, so that noise does not
hand the hole of an open shell from one member to the other; the smearing width stays the one
asked for) and `float32_scf_residual` (what the residual resolves). A float64 run has neither
line.

```text
    float32_degeneracy_window: requested 1.0e-6 Ha, used 4.8e-4 Ha (float32: levels closer than 16 rounding units of the deepest one share their occupation)
    float32_scf_residual: requested 1.0e-9, used 3.0e-5 (float32 floor: what the SCF residual resolves)
```

A run that uses the point group in its SCF adds one line, `scf_symmetrization`, between
`scf_acceleration` and `scf_history`. A Hartree-Fock run, or a Kohn-Sham run on a Gaussian
basis, projects its density when `scf_options={"symmetrize": True}`:

```text
    scf_symmetrization: density projected at every iteration onto the point group C2v, order 4
```

A `NAO` Kohn-Sham molecule projects nothing: it sweeps the grid on the wedge of the group
([NAO basis](../guide/nao.md)), by default as well as with `symmetrize=True`, and the line
gives the group, its order and the points swept:

```text
    scf_symmetrization: no projection; grid sweeps on the wedge of the point group C2v, order 4 (N of M points)
```

A projection line names the group the SCF found at 1e-4 bohr and the number of operations the
projection averages over, so a nearly symmetric geometry that found only a subgroup is
reported as that subgroup. A linear molecule or an atom has a continuous group; the
projection then uses its exact finite subgroup, and the line says so
(`... onto the point group D*h, order 8 (its exact finite subgroup)`). A molecule whose
group is the identity writes no line: the option refuses it
([the options reference](#options-reference)).

A crystal states its own SCF: the method, the free-energy and density-residual
tolerances, the mixing, the smearing and the eigensolver. Its table holds the free
energy per cell, and for a spin-polarized crystal a `moment (muB)` column:

```text
[SCF SETUP]
    scf_method: periodic Kohn-Sham DFT (lda), Bloch states
    scf_max_iterations: 300
    scf_convergence_Hartree: 1e-07 (free-energy change), density residual 1e-05
    scf_mixing: diis, mixing 0.25, history 7
    scf_smearing: fermi-dirac, width 0.00367493 Ha
    scf_eigensolver: davidson

[SCF ITERATIONS]
     iter        free_energy (eV)               dE (eV)        residual
    -------------------------------------------------------------------
        1          -21.8242240292                     -       9.540e-01
        2          -21.8474413321         -0.0232173029       7.824e-01
```

The setup values are the ones the native method declares, overridden by
`scf_options` (`periodic_scf_options` and `smearing` for a crystal). `electronic_energy` leaves out the nuclear repulsion. The table is the
saved history of the start that won, and it has no `time` column: the native SCF
records no clock, and the log does not invent one. The `scf_` prefix keeps these keys
apart from the keys of `[OPTIMIZATION SETUP]` when a reader parses both.

(run-log-embedding)=
## `[EMBEDDING]`

Written after `[ACTIVE SPACE]` (when the run writes one) and before `[OPTIMIZATION SETUP]`
when `embedding=` is set. It owns the diagnostics of the
projection-based embedding ([Embedding a quantum region in a density
functional](../guide/embedding.md)); `result.embedding` is the same facts as a dictionary. For the
SPADE partition of a water dimer:

```text
[EMBEDDING]
    functional: lda
    reference: rks
    partition: spade
    population: lowdin
    threshold: 0.5
    projector: huzinaga
    electrons_active: 4, 4
    electrons_environment: 4, 4
    sz_active: 0
    sz_environment: 0
    frozen_orbitals: 2
    overlap_residual: 7.1e-14
    projector_trace_active: -2.4e-14
    projector_residual: 3.6e-16
    projector_hermiticity: 0.0e+00
    localization_converged: True
    embedded_scf_converged: True
    energy_nuclear_eV: ...
    energy_madelung_eV: 0.0000000000
    energy_quadrupole_eV: 0.0000000000
    energy_environment_eV: ...
    energy_frozen_core_eV: ...
    energy_dft_whole_electronic_eV: ...
    energy_dft_active_electronic_eV: ...
    energy_dft_in_dft_eV: ...
    selection:
        shell    rule  active_orbitals  gap
        ---------------------------------------
        doubly   gap   4                0.8549
    singular_values:
        shell   index  sigma
        ---------------------
        doubly  0      1.0000
        doubly  1      1.0000
        ...
```

`partition` is the localizer (`pipek-mezey`, `spade` or `mlwf`). `electrons_*` and `sz_*` are
`alpha, beta` counts of the two subsystems. `overlap_residual` is `max |γ_A S γ_B|` of each
spin channel (one number per channel, comma separated); `projector_trace_active` is
`Tr[P_B γ_A]`, `projector_residual` the residual of the Huzinaga operator on the active orbitals
and `projector_hermiticity` `max |P_B - P_B^T|` of the projector the Hamiltonian uses; all four are
zero to rounding for a clean partition. `energy_*` are in the log's energy unit and leave out
`reference_energy`, which `[OPTIMIZATION SETUP]` owns; `energy_dft_in_dft` is the embedded
Kohn-Sham energy of A, which must equal `energy_dft_whole_electronic + energy_nuclear` (plus the
mesh's image terms) to the SCF tolerance.

The tables depend on the partition. `selection` (SPADE) gives per shell the rule that cut it
(`gap`, `threshold` for a shell of one orbital, `orbitals` or `electrons` for an override), the
orbitals of A and the gap, and `singular_values` lists every singular value in descending order.
`orbitals` (Pipek-Mezey and SPADE) gives each localized orbital's weight on A, whether it is in A
and its dominant atom. `wannier` (MLWF) gives each Wannier function of each spin channel: its
center in Bohr, its spread in Bohr², its nearest atom and distance, and whether it is in A; the
`disentanglement_alpha`, `disentanglement_beta` (or `disentanglement_both` for a restricted
reference) lines give the iterations and the first and last Ω_I (Bohr²) of the channel's
disentanglement, or the reason it was skipped (no windows requested, or an outer window that
holds exactly the occupied bands, which is the route without windows); `mesh` is the k mesh and `projection_min_singular_value`
the smallest singular value, per shell, of the overlap of A's Wannier functions with the
occupied space (1 when the functions lie in it).

The residuals of the same facts at each k point are not repeated: the embedding of a k mesh is
the embedding of its Born-von Karman supercell, which these lines report.

## `[ACTIVE SPACE]`

Written between `[ELECTRONS]` and `[OPTIMIZATION SETUP]` when `active_space=` is set.
For LiH with `active_space={"frozen": "auto", "orbitals": 2}`:

```text
[ACTIVE SPACE]
    method: ri-mp2
    frozen_orbitals: 1
    active_orbitals: 6
    active_electrons: 6 (3a, 3b)
    virtual_deleted: 17
    qubits: 12
    mp2_correlation_Ha: -0.20956826
    boundary_occupations: 1.9671 .. 0.0228
    orbitals:
        index  role     occupation
        --------------------------
        0      frozen   2.000000
        1      frozen   1.985612
        2      active   1.967104
```

`method` is the selector (`energy` when none is named, `mp2`, `ri-mp2` or `dlpno-mp2`
for natural orbitals). The block summarizes `frozen_orbitals`, `active_orbitals`,
`active_electrons` (when available), `virtual_deleted`, and `qubits`; MP2-based
selectors also report `mp2_correlation_Ha`, `boundary_occupations`, and an `occupation`
column in the `orbitals` table.

A `warning` line follows `frozen_orbitals` when the selection splits an exactly degenerate
orbital group (labels within 1e-8) on a reference whose orbitals no deterministic frame fixes: a
crystal's supercell, a non-aufbau or complex reference ([Degenerate
orbitals](#degenerate-orbitals)). Orbitals inside such a group are the eigensolver's choice, so the
energy of the run depends on it. The line counts the groups and names each by its label (the orbital
energy for a restricted reference, the natural occupation for an unrestricted one, the MP2
natural occupation for the virtual orbitals of an MP2 selection), its value and the orbitals of
the group that are frozen, active and deleted:

```text
    warning: the active space splits 1 exactly degenerate orbital group (orbital energy <value> Ha: active [6] deleted [7]); orbitals inside a group are the eigensolver's choice here, so this energy depends on it and forces are refused; keep each group whole
```

Without a split the key is absent. `[ACTIVE SPACE]` owns this warning. A molecule on a restricted
or unrestricted aufbau reference keeps the deterministic cut and never writes it.

(run-log-orbital-irreps)=
An `orbital_irreps` line follows `frozen_orbitals` (and the `warning`, when there is one)
when the selection was made with `active_space={"symmetry": True}` on a molecule. It
names the point-group irrep of each active orbital:

```text
    orbital_irreps: <n> x <irrep>, <irrep>, ... (subgroup <type>: <element>, <element>, ...)
```

The irreps are listed in the order they first occur among the active orbitals, each with
the number of active orbitals that carry it (`n x`, left out for one); the frozen and the
deleted orbitals are not counted. They are the irreps of an Abelian subgroup of the
molecule's point group, found at the 0.02 bohr of `orbital_symmetry_group`, because a
degenerate multiplet is not an eigenvector of the non-Abelian elements: the subgroup is a
maximal one of exponent two (`D2h`, `C2v`, `D2`, `C2h`, `Cs`, `Ci`, `C2` or `C1`).
One rule picks it: the one that splits the fewest multiplets into a non-integer number
of irreps, then leaves the fewest orbitals sharing both a multiplet and an irrep, then
the larger one. The parenthesis names the subgroup and its elements in the order of its
character table (`C2v`: `E, C2, sigma_xz, sigma_yz`; `D2h`: `E, C2_z, C2_y, C2_x, i,
sigma_xy, sigma_xz, sigma_yz`), and the irreps are the subgroup's own (`A1`, `A2`, `B1`,
`B2` for `C2v`; `Ag`, `B1g`, ... for `D2h`; `A'` and `A''` for `Cs`), not the names of the
full point group: a degenerate pair of a non-Abelian group shows as the irreps of the
subgroup it splits into. A linear molecule or an atom gets `C2v` or `D2h` from its axis
alone. Three other readings are possible:

* An orbital that is not an eigenvector of every generator of the subgroup within 1e-6
  (an arbitrary rotation inside a degenerate multiplet, a molecule symmetric only to a
  tolerance) has no irrep. Its label is `<d>-fold (<c1>, <c2>, ...)`: the dimension of
  its multiplet and the character of the multiplet on each class of the point group.
* A label that cannot be read (an orbital with no irrep that no multiplet holds) is `?`.
* A molecule whose symmetry operations at 0.02 bohr do not form a group says
  `orbital_irreps: unavailable (<reason>)`.

The key is absent without `symmetry` and for a periodic supercell. A spin-orbit molecule
takes `symmetry` and writes the line with the labels of its double group
([the spinor labels](#spinor-active-space-symmetry)); six active spinors of an HBr molecule
give a line of this form (the irreps in the order they first occur):

```text
    orbital_irreps: 3 x 1E1/2, 3 x 2E1/2 (subgroup C2 double group: E, C2)
```

Its irreps are `1E1/2` and `2E1/2` (`g` or `u` appended when the subgroup holds the
inversion), the subgroup reads `<type> double group` (`C2`, `Cs`, `Ci` or `C2h`: the
Abelian ones, since the lifts of perpendicular half turns anticommute), and a spinor that
is no eigenvector of the generators reads `<d>-fold, no signature`. The selection runs first and does not read the
labels; afterwards the point group prunes the pool of an `adapt-vqe` run by them, and
the `pool_point_group` line of `[OPTIMIZATION SETUP]` says what it dropped
([the pool line](#run-log-pool-point-group)). `result.hamiltonian.orbital_irreps` is
the same record as a dictionary (`group`, `subgroup`, `generators`, `elements`, `order`,
`sets`, `decomposition`, `signatures`, `labels`, `irrep_names`, `violation`, `reason`),
indexed by source orbital like `orbital_symmetry_sets`.

(run-log-two-body-blocks)=
A `two_body_blocks` line follows `orbital_irreps` on a molecule's dense (not double-factorized)
spin-free model built with `symmetry`, and says whether the two-body tensor is stored per
irrep. An element `<pq|rs>` of real orbitals is nonzero only when the irreps of its four
orbitals multiply to the totally symmetric one, so the tensor keeps one packed triangle for
each irrep of an orbital pair and reads every other element as zero:

```text
    two_body_blocks: <stored> of <packed> numbers stored in <k> irrep blocks; the largest of <s> sampled skipped elements is <x> Ha
    two_body_blocks: not used (<reason>)
```

`<stored>` is the numbers the tensor holds, `<packed>` those of the same tensor without the
rule (`N (N + 1) / 2` over the `N = n (n + 1) / 2` orbital pairs), and `<x>` the largest of
the `<s>` skipped elements, computed with the same transformed factors as the stored ones:
every skipped element when there are at most 512 of them (the line then reads "of the `<s>`
skipped elements" and `<x>` is exact), else a sample of 512 of them, the same on every run
(the line reads "sampled skipped elements" and `<x>` is an estimate). Every stored number is
the number of the whole tensor, bit for bit. The tensor is blocked only when the group's
operations are unitary on the orbitals and do not leak between multiplets to 1e-8
(`violation` of the irreps), every active orbital has an irrep, at least two irreps occur,
and the skipped elements measured stay at or below 1e-8 Ha; otherwise the line says
`not used` with the reason (a molecule turned off the grid axes, an orbital with no irrep,
the active orbitals all of one irrep, skipped elements above the bound, integrals that are a
packed table) and the tensor is the whole packed one. An orbital is an eigenvector of a
generator only to the 1e-6 of an irrep's signature, which is why the skipped elements are
measured and not assumed. The key is absent without `symmetry`, for a periodic supercell,
and for a double-factorized or spin-orbit model.

## `[ENERGY MEASUREMENT]`

For a run with `shots > 0`, how one energy is measured on the device: the scheme
(`measurement_scheme`: the merged qubit-wise commuting groups, or the double-factorized
bases), and what one energy evaluation costs. The jobs and shots are the ones the run
budget is checked against.

```text
========================================================================
[ENERGY MEASUREMENT]
    scheme: double-factorized (one basis per leaf, plus the one-body basis)
    bases_per_energy: 7
    jobs_per_energy: 1
    shots_per_energy: 7000
========================================================================
```

## `[GRADIENT MEASUREMENT]`

For `adapt-vqe` with `shots > 0`, the pool gradients are measured on the device as
commutators `[H, A_k]`. The block states what each growth step costs.

```text
========================================================================
[GRADIENT MEASUREMENT]
    scheme: native commutators [H, A_k], merged QWC measurement bases
    first_step: classical (exact at the reference determinant)
    measured_operators: 3
    strings_per_step: 28
    bases_per_step: 13
    jobs_per_step: 1
    shots_per_step: 6500
========================================================================
```

Here `shots=500` and 13 measurement bases give 6,500 shots per growth step.

## `[OPTIMIZATION SETUP]`

The sample below and the iteration table after it are from runs with `pool="fermionic"`. The
default pool of `adapt-vqe` is `ceo`, which prints `pool: ceo`, `pool_class: coupled exchange
operators` and a larger `pool_size` (6 for H2 in the `NAO` `SZ` basis, against 3), and whose
`operator` column holds the coupled-operator label (see the `ceo` rows below).

```text
[OPTIMIZATION SETUP]
    classical_optimizer: SLSQP
    max_iterations: 50
    convergence: gradient and energy (both required)
    convergence_marker: * after a |grad| or dE that meets its threshold
    gradient_method: analytic
    convergence_gradient: 0.001
    gradient_units: Ha/rad
    pool: fermionic
    pool_class: fermionic excitations
    pool_size: 3
    reoptimize_all_parameters: True
    state_vector_backend: particle-number sector, 4 states of 2^4
    device: AER_simulator
    backend_provider: none
    circuit_execution: False
    shots: 0 (exact expectation values)
    energy_unit: eV
    convergence_energy_eV: 0.001
    reference_energy_eV: -28.5523636380
```

- `classical_optimizer` is the `optimizer["method"]` actually used (SPSA by default
  when `shots > 0`).
- `max_iterations` is the growth budget (`max_iterations=`) for the ADAPT methods. A
  fixed-ansatz run (`vqe`, `subspace-vqe`) has no growth loop and writes no `max_iterations`, `pool`,
  `pool_class`, `pool_size`, `pool_point_group`, `growth`, `pruning` or
  `reoptimize_all_parameters`: its ansatz is described by [`[ANSATZ]`](#run-log-ansatz).
  `vasqa` and `valsqa` have no growth loop either and write no `max_iterations`: their
  budget is `max_steps`, in the search lines below.
- `gradient_method` reads `analytic` in every run, including a shot-based one; the
  measured gradient is described by `[GRADIENT MEASUREMENT]`. `gradient_units` is the
  unit of the screening gradient, Ha/rad.
- `convergence` names the criteria that stop the growth (`adapt-vqe` only), with the
  thresholds beside it: `convergence_gradient` in Ha/rad and `convergence_energy_<unit>`
  in the unit of the log. The table below marks a value that meets its threshold with
  `*`, and so does `final_max_gradient` in the summary.
- `pool` and `pool_size` name the operator pool and its size; `pool_class` is what the
  native engine says that pool generates (`pool: singlet` prints `pool_class:
  singlet-adapted excitations, one parameter for both spins`, and its operator labels
  start with `SS(` for a single and `SD(` for a double). `pool_size` counts what is left after the point
  group has pruned the pool ([`pool_point_group`](#run-log-pool-point-group), below).
- `growth`, `pruning` and `reoptimize_all_parameters` describe the ADAPT growth loop, so
  a `vasqa` or `valsqa` run does not write them; it writes the search lines below.
- `growth` is `single (largest gradient)`, or `tetris (disjoint-support operators per step)`
  with `tetris=True`. `pruning` is `on` with `prune=True`, and the summary of such a run
  then counts its `pruned_operators`.
- `reoptimize_all_parameters` is the `quenching` option: `True` (the default)
  re-optimizes every parameter after each growth step. `False` optimizes only the
  newly appended ones (ADAPT-VQE), or sweeps a fixed ansatz once, one parameter at a
  time (VQE).
- `state_vector_backend` says how the state is held, with `D` the number of states of
  the basis and `n` the qubits: `particle-number sector, D states of 2^n`, `full register,
  D amplitudes of 2^n` and, for `sector="symmetry"`, `symmetry sector, D states of 2^n
  (the number sector has N)`, with `N` the size of the number sector the basis is a part
  of. On an untapered symmetry sector the line ends with the cut of the sector's own
  search, `; symmetry search ignores Hamiltonian terms below C unit; dropped terms: K
  symmetry-breaking Hamiltonian term(s), 1-norm X unit`, in the log's energy unit (eV, or
  Ha with `atomic_units=True`); a tapered run writes it on the `Z2 tapering` line and not
  here. A sparse matrix puts `sparse ` in front of each. A shot-based run holds no state
  vector and writes `none (shots > 0: every expectation value is measured on the device,
  no state vector)`. The symmetry-sector line is the only one that names two sizes; `D`
  equals `N` when the labels the Hamiltonian shows remove no determinant.
- `device`, `backend_provider`, `circuit_execution` and `shots` say where the energies
  came from (`backend_provider` is `none` without a provider). `shots` reads
  `0 (exact expectation values)` or `N (sampled expectation values)`.
- `reference_energy_*` is the energy of the starting state (the Hartree-Fock
  determinant), in `energy_unit`; with `shots > 0` it is a sampled value. It is
  written here and nowhere else.
- A run restarted with `resume=` closes the block with its lineage:
  `resumed_from`, `restored_operators`, `restored_parameters`, `restored_energy_<unit>`
  and `resume_same_hamiltonian: True`. The native resume raises when the Hamiltonian
  differs, so `True` is a checked fact. The first `dE` of the table is measured from
  the restored energy.

(run-log-symmetry-verification)=
**`symmetry_verification`.** A run with `symmetry_verification=True` writes one line in
`[SUMMARY]`, after `termination` (the counts exist only once the run has read its bases), and a run
without the option writes none. It counts the shots of every basis the run read:

```text
    symmetry_verification: <G> Z2 generator(s); kept <kept> of <shots> shots (<percent> %) in <V> of <R> bases read; <U> bases left untouched: <reason>
```

`<G>` is the number of Z2 generators the reference fixes, `<kept>` and `<shots>` the shots kept
and read in all bases, and `<V>` of `<R>` the bases where at least one generator was checked.
Each reason a basis was left untouched adds one `; <U> bases left untouched: <reason>` clause:
`no generator is diagonal in the measured frame (the basis letters and the circuit's rotations
anticommute with each)`, or `the Hamiltonian has no Z2 symmetry to check`. A noiseless device
keeps every shot (100.00 %). The line is written only by `[SUMMARY]`; the
[measurement cost guide](#symmetry-verification) says what the post-selection does to the
estimate.

(run-log-pool-point-group)=
**`pool_point_group`.** A run whose problem records what the point group did to its pool
writes one line after `pool_size`, and none otherwise: a run without the active space's
`symmetry`, write no line; a spin-orbit molecule with `symmetry` writes it like a spin-free
one, its generators being those of the double group. It reads one of

```text
    pool_point_group: <dropped> of <built> operators dropped: they change a character of the point-group generator(s) <names>
    pool_point_group: none dropped: <reason>
```

`<built>` is the pool before the pruning and `pool_size` counts what is left. The reasons
are the method's, for `vqe` and the `subspace-*` methods (`the method can look for excited
states, so every irrep must be reachable`), for `vasqa` and `valsqa` (`learned-proposal
method: its trained model reads the whole pool`) and for any method that does not declare
a point-group pool (`the method does not declare a point-group pool`: only `adapt-vqe`
prunes, so a method not named as pruning keeps its pool whole), or the cause that left an
`adapt-vqe` pool whole: an active orbital without an irrep, irreps that are unavailable,
no generator that separates the orbitals, or integrals that break a generator
([active spaces](#active-space-pool-pruning)); for a spinor model also an odd electron
count (the half-filled Kramers pair has no label), a molecule with no half turn, mirror or
inversion, or a double-factorized spinor model
([the spinor labels](#spinor-active-space-symmetry)). A crystal whose
pool its crystal momentum and point symmetry prune writes the same line.

### Search runs (`vasqa`, `valsqa`)

The architecture-search methods replace the ADAPT lines with the controls of their chain,
each read from the options the native search received, in the energy unit of the log (the
search itself runs in Hartree):

```text
[OPTIMIZATION SETUP]
    classical_optimizer: SLSQP
    gradient_method: analytic
    gradient_units: Ha/rad
    pool: qeb
    pool_class: qubit excitations
    pool_size: 3
    max_steps: 6
    max_length: 20
    move_weights: insert 1, delete 1, replace 1
    temperature_initial_eV: 0.1
    temperature_final_eV: 0.001
    temperature_schedule: geometric
    length_penalty_eV: 0
    proposal: gradient
    proposal_temperature: 0.1
    position_temperature: 0.5
    warm_start: True
    replace_start: zero
    screen_insertions: 0
    seed: 7
    transfer_threshold: 0.9
    transfer_steps: 2
    state_vector_backend: particle-number sector, 4 states of 2^4
    device: AER_simulator
    backend_provider: none
    circuit_execution: False
    shots: 0 (exact expectation values)
    energy_unit: eV
    reference_energy_eV: -23.9562119779
    start: transferred ansatz (1 operator)
    transfer_confidence: 0.9999993814
    start_energy_eV: -24.4828813782
    start_operators: QD(0,2->1,3)
```

- `max_steps` is the length of the chain, in proposals (the `[MARKOV CHAIN]` rows), and
  `max_length` the largest ansatz it may hold. After a transferred start that was kept, the
  chain runs `transfer_steps` proposals instead (all `max_steps` when that option is unset).
- `move_weights` is the relative frequency of each move; a move left out of the option has
  weight 0. `temperature_initial_<unit>` and `temperature_final_<unit>` are the acceptance
  temperature at the first and the last proposal (equal for a constant temperature),
  `temperature_schedule` the curve between them (`geometric` or `logarithmic`), and
  `length_penalty_<unit>` is the cost added per operator. A kept transferred start runs
  its `transfer_steps` on `transfer_temperature` when that is given. The temperature
  each proposal used is in the chain record (`result.steps[i].temperature`), not in the
  `[MARKOV CHAIN]` table.
- `proposal` is `gradient` or `uniform`, `proposal_temperature` the temperature of the
  gradient-weighted operator draw (a number, used as given), `position_temperature` the
  temperature of the positional importance that draws the position of an edit (a number,
  used as given), `warm_start` and `replace_start`
  how a re-optimization starts, and `screen_insertions` the number of insertions screened
  before one is tried. `record_directory` appears only for a run that records its proposals.
- `seed` is the seed the chain ran with: the one given, or the one the run drew when
  `seed=None`. Rerun with it to repeat the chain.
- `valsqa` adds `proposal_model`: `ready (<reason>)` when a trained model drove the proposals,
  `not used (<reason>)` when the chain fell back to gradient proposals. With
  `update_between_geometries=True` it adds `proposal_model_update`.
- `transfer_threshold` and `transfer_steps` are written only for a run with `transfer=True`
  (`transfer_steps` only when set). When `transfer_temperature` is set, its curve follows
  as `transfer_temperature_initial_<unit>`, `transfer_temperature_final_<unit>` and
  `transfer_temperature_schedule`, in the unit of the log and with the same meaning as the
  `temperature_*` lines, which they never repeat.
- `replicas` and `replica_spacing` are written only for a run with `replicas > 1`. The summary
  of a run with several replicas adds `replica_swaps`, the accepted over the attempted replica
  exchanges.

The lineage of a search with `transfer=True` says where the chain started, and it is the
only owner of that fact. A start from the previous geometry's ansatz writes the lines above:
`start: transferred ansatz (L operators)`, `transfer_confidence` (the overlap with the
previous state in the new geometry, checked against `transfer_threshold`), `start_energy_<unit>`
(the carried ansatz after its relaxation in the new geometry), and `start_operators`, its
operator labels separated by spaces (the first eight, then `(+N more)`). Whether the chain
then changed the carried architecture is not part of the lineage: it is
`architecture_changed` in `[VARIATIONAL QUANTUM SUMMARY]` ([below](#run-log-summary)). A chain that starts
from the empty sequence writes `start: empty (<reason>)` instead, with the reason the
transfer reports: no previous ansatz (the first geometry), an overlap below the threshold,
or a carried state that did not improve the reference energy after its relaxation. It writes
`transfer_confidence` whenever the overlap was computed, and no `start_energy`, since the
energy of the empty start is the `reference_energy`. A search without `transfer=True` writes
no lineage line. (An ADAPT-VQE run with `transfer=True` writes none either.)

## `[ITERATIONS]`

One row per accepted ADAPT-VQE operator (LiH, active space of two orbitals):

```text
[ITERATIONS]
    iter    time (HH:MM:SS)           energy (eV)            dE (eV)      |grad| (eV)      steps         1q       cnot      depth    operator
    -----------------------------------------------------------------------------------------------------------------------------------------
       1           19:00:13       -102.7806034553      -0.0081417878         1.987758          3         38         48         65    D(0,2->1,3)
       2           19:00:13       -102.7806993799      -0.0000959246         0.114538          6         43         52         71    S(0->1)
       3           19:00:13       -102.7807889875      -0.0000896075         0.110659          8         49         56         73    S(2->3)
```

With `pool="ceo"` (the default) the same table names each coupled exchange operator by its
full label, here for LiH (active space of two orbitals, no circuit profile):

```text
[ITERATIONS]
    iter    time (HH:MM:SS)           energy (eV)            dE (eV)        |grad| (eV)        steps         1q       cnot      depth    operator
    ---------------------------------------------------------------------------------------------------------------------------------------------
       1           04:46:33        -20.1029440053      -0.3064998145           4.108134            4          -          -          -    CEO[o0,o1,o2,o3]{D(0,2->1,3)+D(0,3->1,2)}
       2           04:46:33        -20.1411617359      -0.0382177306           0.868962            6          -          -          -    CEO[o2,o3]{S(2->3)}
```

| Column | Meaning |
| --- | --- |
| `iter` | Growth step. |
| `time` | The clock when the row was written (see above). |
| `energy` | Energy after the whole ansatz was re-optimized. |
| `sigma` | Its shot-noise standard error, in the energy unit (see the summary's `energy_standard_error`). Only on a run with `shots > 0`; a state-vector run has no such column. |
| `expr` | Expressivity of the ansatz (KL divergence from the Haar distribution). Absent unless you call `run(log_expressivity=True)` (`adapt-vqe` without shots): it samples state fidelities at every row. |
| `dE` | Change from the previous row (the first row: from the reference energy, or from the restored energy of a resumed run). |
| `\|grad\|` | Screening gradient of the operator that was chosen, converted to eV. The setup block states the same quantity in Ha/rad. |
| `steps` | Parameter updates the optimizer took at this step. |
| `1q`, `cnot`, `depth` | Gate counts and depth of the ansatz compiled after the step. |
| `operator` | The label of the chosen operator, printed whole: `D(0,2->1,3)` (a double), `S(0->1)` (a single) or `CEO[o0,o1]{S(0->1)}` (a coupled exchange operator). A label over 80 characters (the widest built one is 53) or with control characters prints `pool[index]`, the operator's zero-based index in the pool. |

The screening gradient of operator $A_k$ is $2\,\mathrm{Re}\langle\psi|\hat H A_k|\psi\rangle$,
the quantity the [ADAPT-VQE theory page](../theory/adapt_vqe.md) derives; the table
prints its magnitude for the largest.

## `[MARKOV CHAIN]`

For `vasqa` and `valsqa`, one row per proposal, accepted or not:

```text
[MARKOV CHAIN]
     step      time    L   energy (eV)     dE (eV)  current (eV)     ln(a)  acc  action
    -----------------------------------------------------------------------------------
        1  02:51:17    1    -20.139653   -0.325031    -20.139653    +2.152  yes  insert@0
        2  02:51:17    2    -20.174768   -0.035116    -20.174768    +1.227  yes  insert@0
        3  02:51:17    2    -19.814622   +0.360147    -20.174768    -8.320   no  replace@1
```

A row fits in 100 columns. `time` is the clock (HH:MM:SS) when the row was written,
`L` the length of the proposed ansatz, `energy` its relaxed energy, `dE` the change
from the chain's current state, `current` the chain's energy after the decision,
`ln(a)` the log acceptance ratio, `acc` the decision, and `action` the edit proposed
and where (`insert@0`, `delete@1`, `replace@1`). The temperature of each proposal and
its optimizer outcome are in the chain record (`result.steps`), not in the table.

(run-log-ansatz)=
## `[ANSATZ]`

Written by the fixed-ansatz methods, `vqe` and `subspace-vqe`, after `[OPTIMIZATION SETUP]`:
the ansatz that ran and the cost of its circuit (LiH, `PAW-LCAO` `SZ`, the default `uccsd`):

```text
[ANSATZ]
    ansatz: uccsd (unitary coupled-cluster singles and doubles)
    operator_family: fermionic excitations
    state_form: exp(sum_k theta_k A_k), applied exactly (trotter=True runs the ordered product)
    generators: S(0->1), S(2->3), D(0,2->1,3)
    reference_state: Hartree-Fock, X on qubits 0, 2
    circuit: the product a device runs: reference X gates, one exp(theta_k A_k) per generator
    circuit_depth: 73
    one_qubit_gates: 50
    cnot_gates: 56
    total_gates: 106
```

- `ansatz` names the ansatz (`uccsd`, or `hva` with its layers); an `hva` run writes
  `hva_evolution` (exact or Trotterized, with its order and steps) in place of
  `operator_family`, and a point-group-pruned pool adds `operator_point_group`.
- `state_form` says how the state is built: the exact exponential of the sum, or the
  ordered product of one exponential per generator (`trotter=True`).
- `generators` lists the generators in circuit order; past 24 it lists the first 24
  and counts the rest (`, and N more`).
- `reference_state` names the qubits the reference's X gates flip.
- `circuit_depth`, `one_qubit_gates`, `cnot_gates` and `total_gates` count the circuit
  compiled to {CNOT, U}. The exact exponential has no gate circuit of its own, so the
  counts are those of the ordered product a device runs. The circuit is compiled up to
  12 qubits by default; a larger register, `profile=False`, or a run without Qiskit
  writes `circuit_cost: not compiled: <reason>` instead of the counts.

(run-log-summary)=
## `[VARIATIONAL QUANTUM SUMMARY]`

The converged state of a quantum run.

```text
========================================================================
[VARIATIONAL QUANTUM SUMMARY]
    converged: True
    optimal_energy_eV: -26.0180254756
    correlation_energy_eV: -0.3865302010
    num_operators: 1
    num_parameters: 1
    final_max_gradient: 5.967449e-15 *
    cost_evaluations: 6
    optimizer_steps: 4
    termination: pool gradients converged
========================================================================
```

`converged` is the outer verdict. A finished Markov chain does not certify an
eigenstate, so for `vasqa` and `valsqa` it can read `False` after a complete run
(`result.completed` is the separate fact that the chain ran to its end). `correlation_energy` is
`optimal_energy` minus the `reference_energy` of `[OPTIMIZATION SETUP]`.
`final_max_gradient` is the largest pool gradient after the last step, in Ha/rad, so
it differs in unit from the table's `|grad|` column; `*` marks it when it meets the
threshold. `termination` is the reason the optimizer or the growth loop stopped
(`pool gradients converged`, `growth budget exhausted`, ...), as the native solver
reports it. `cost_evaluations` counts optimizer objective calls, and
`optimizer_steps` the parameter updates summed over the run.

A search (`vasqa`, `valsqa`) adds, before `termination`, what its chain did, which no other
block says: `final_energy_<unit>` is the energy of the state the chain ended on (the
`optimal_energy` is the state with the lowest objective, the energy plus `length_penalty`
per operator, wherever the chain met it), `acceptance_by_move` the accepted over the proposed
count of each move (`insert 2/5, delete 0/3, replace 1/2`), and `num_architectures` the
number of distinct ansatz sequences the chain evaluated. A search with `transfer=True`
also writes `architecture_changed`, right after `num_architectures`: whether the canonical
operator sequence the chain reported differs from the one carried in (one pass over the
sequence: an operator with $|\theta| \le 10^{-14}$ is skipped, and one equal to the operator
kept before it adds its angle to it, the pair vanishing when the sum falls to $|\theta| \le
10^{-14}$), which is not necessarily a change of energy branch. It is `False` at the first geometry, `True` after a refused
transfer or a carried state that was not kept, and for a kept start the comparison of the
returned sequence with the carried one; the frozen-architecture recipe (`transfer_steps=0`)
reads `False` at every kept geometry. Count its `True` lines over a trajectory to count the
branch switches ([the VASQA tutorial](../tutorial/vasqa.md)).
`result.transfer["architecture_changed"]` holds the same fact. An `adapt-vqe` run with
`transfer=True` has the key in `result.transfer` and writes no such line.

A run with `shots > 0` adds `energy_standard_error_<unit>` right after `optimal_energy`, the
one line that states it (`result.energy_error`). It is computed in Rust from the device's
counts: each qubit-wise commuting basis is measured after its rotation to `Z`, together with
the products of its strings, so that the variance of the basis's energy,
`(<H_b^2> - <H_b>^2) / shots`, includes the covariances of the strings read on the same shots,
and the bases add as independent. The products cost no shot and no basis, so no
`measurement_budget` ceiling counts them: a run admitted before the error existed is admitted
now. A basis whose strings need more than 20,000 distinct product strings (a classical limit)
leaves the run without an error estimate: it runs as before, `result.energy_error` is `None`,
and the same line reads `energy_standard_error_<unit>: not reported: ...` with the reason
(`result.energy_error_reason`). A state-vector run writes no such line.

## `[SCF SUMMARY]`

The block that closes a classical run, after `[SCF SETUP]` and `[SCF ITERATIONS]`:

```text
========================================================================
[SCF SUMMARY]
    converged: True
    occupation: aufbau
    energy_eV: -25.87060596308835
========================================================================
```

Whether the SCF converged is the `converged` line; the iterations are in
`[SCF ITERATIONS]` above it. A molecule's `occupation` says how the state fills its
orbitals. There are three values:

- `aufbau`: every occupation is 0 or 1.
- `fractional (Fermi-Dirac, width W Ha, -TS X Ha)`: a Kohn–Sham state whose degenerate
  or nearly degenerate frontier shell holds Fermi-Dirac occupations at width `W`, with
  `X` the entropy term separating `energy_eV` from the free energy
  ([the DFT guide](#dft-degenerate-shell)).
- `not aufbau (inversion X Ha)`: a level holds more electrons than a level `X` below
  it, a state that a level shift can hold.

A crystal writes no `occupation` line.

(run-log-scf-summary-excited-state)=
A run with `excited_state=` ([one excited state as the calculation](#excited-states-surface))
adds five lines after `energy_eV`, and states the followed state nowhere else. `energy_eV`
is then the energy of the excited state, the ground state's plus the excitation. The excerpt
is the first singlet of a PAW-LCAO DZP water with `xc="pbe"` and `excited_state={"root": 0,
"spin": "singlet", "approximation": "tda", "track": "index"}`. The three energies are written
as Hartree and eV together, as the excerpt shows:

```text
========================================================================
[SCF SUMMARY]
    converged: True
    occupation: aufbau
    energy_eV: -459.46265899270327
    excited_state: root 0 of the singlet roots (tda, adiabatic kernel), picked by index (track="index")
    excitation_energy: 0.2894104078 Ha (7.875258 eV)
    ground_state_energy: -17.1743516908 Ha (-467.337917 eV); the energy above is it plus the excitation
    nearest_root_separation: 0.0705872079 Ha (1.920776 eV)
    root_residual: 1.1e-11
========================================================================
```

`root` counts from 0 among the roots of its spin, which reads `singlet`, `triplet`,
`unrestricted` (an open shell) or `spinor`. The picking reads `picked by index
(track="index")`; `picked by index at the first geometry (track="overlap" follows it from the
next)` at the first geometry of a scan with `track="overlap"`; and `followed by
transition-density overlap <number> from root <n> at the previous geometry` at the later ones.
`nearest_root_separation` is the distance to the closest other root, and `root_residual` the
solver's final residual for the followed root. A run without `excited_state=` writes none of
these lines.

A run with `hubbard_u=` adds the on-site DFT+U correction to this block, and
states it nowhere else: `hubbard_energy_eV` (the correction `E_U`, already inside
`energy_eV`) and one `hubbard_<element>_<shell>` line per element with its `U`, `J` and
`U_eff`:

```text
    hubbard_energy_eV: 2.4217827594
    hubbard_Ni_d: U 3.000000 eV, J 0.000000 eV, U_eff 3.000000 eV
```

A run without the correction writes neither line. With `atomic_units=True` the unit is `Ha`.

## `[PERFORMANCE]`

Written at the end of every ASE calculation, after `[FORCES]` when forces were asked
for, so the nuclear gradient (usually the largest stage of a relaxation step) is
inside it. A direct `run()` writes none. Forces requested on a result that already
exists write a second block that holds only the gradient stage.

```text
[PERFORMANCE]
    step: 1
    stages (wall-clock seconds):
        integration: molecular integrals                     0.0009
        mean-field SCF (builds the two-body integrals)       0.0047
        parameter optimization                               0.0000
        nuclear gradient (forces)                            0.0540
        -----------------------------------------------------------
        sum of timed stages                                  0.0596
    untimed_s: 0.4153
    native stages (exclusive wall-clock seconds):
        Cholesky pivots                                      0.0025
        Fock build                                           0.0003
    wall_time_s: 0.4749
    solver_wall_time_s: 0.0000
    integration_backend: Rust
    parallelization: kpts 1 x bands 1 x threads 2 (2 workers)
    cpu_count: 8
    mpi: not used (single process, shared-memory scoped threads)
    peak_memory_MiB: 194.7
    context_peak_MiB: 6.9
    workers_peak: 2
========================================================================
```

The stages are clocks around the native calls. The native integrals are lazy, so the
two-body integrals are built by the first call that needs them and are part of the SCF
stage; `parameter optimization` is the whole solve, pool-gradient screening included.
`untimed_s` is what no stage accounts for (building the Hamiltonian, the mapping, the
circuit metrics, writing the log). `solver_wall_time_s` is the native solver's own
clock, next to `wall_time_s`. `parallelization` is the calculation's processor layout
(`kpts`, `bands` and `threads` levels and the workers they make; [Parallel
layout](#dft-parallel-layout)) and the one place the log writes it, once per block;
`cpu_count` is what the machine offers. `mpi` says whether the run was one process or a
group of MPI ranks: `used (Open MPI, 2 ranks, 4 worker threads per rank)` under
`mpiexec -n 2`, with the worker threads of a rank that the `parallelization` line
states, and the line above otherwise ([parallel runs](#parallel-runs)); rank 0
alone writes the log. `peak_memory_MiB` is the process's peak resident
size. `context_peak_MiB` is the most memory the calculation's context had reserved at once
(the budget `resources={"memory_limit_bytes": ...}` bounds), and `workers_peak` the most
worker threads that ran at once (the driving thread is not one: a one-thread run says 0);
both are high-water marks over the context's whole life, not of the call (the stage tables
are per call), so a second block of the same calculator can only show the same or larger
values. A classical
run has no `solver_wall_time_s`.

The `device` line says where the kernels of the calculation ran, at either precision. With
a GPU (CUDA on Linux, Metal on Apple silicon) it counts, per kernel, the runs on the device (`matrix products`,
`transforms`, `Poisson solves`, `rotations`, `overlaps`), then the runs on the host
*below the device's break-even* (the host is faster there, by the measurements behind each
threshold) and, apart, the runs on the host *above it but not taken by the device* (a shape
the kernel does not handle, a memory budget that cannot hold its staging, a failed
submission): the second count is the work that did not get the device it should have, run on
the host as the same calculation. The line starts with `GPU (name, backend)` when any kernel
ran on the device and `CPU (GPU available: ...)` when none did; it reads `CPU (CUDA not found;
running on CPU)` (Linux) or `CPU (no supported GPU device found; running on CPU)` without a
device and `CPU (GPU disabled for this calculation)` with `resources={"device": False}`. On a
Metal device, which computes float32 only, the line also says that float64 kernels run on the
host.

The `native stages` table breaks the native engine's time down; it does not add to the sum
of the stages above, which hold it (a phase that runs while the calculator keeps no clock,
as the Hamiltonian is built, falls in `untimed_s`, and so does every phase no row names).
Each row is exclusive wall time (a stage opened inside another is subtracted from it, so no
second is counted twice), timed on the thread that drives the calculation: work on the lanes
of a parallel region is part of the stage that opened it. The rows are the ones the
calculation reached since the call began, in the order they first finished; a row is
absent when its phase did not run:

- `Cholesky pivots`: the factorization of the two-electron integrals from the grid
  (diagonal, pivot solves, row update, packing).
- `Fock build`: a Hartree-Fock Fock matrix, a Kohn-Sham one (its Hartree, local and exchange
  terms), or a crystal's Hamiltonian build at each step of a real-time propagation. A
  crystal's SCF Hamiltonian is not in it.
- `exchange-correlation`: the semilocal functional's fields on the grid, a molecule's
  (inside the Fock build) or a crystal's SCF.
- `PAW sphere pieces`: the radial pieces of the PAW spheres (the one-center terms) of an energy
  evaluation. A force's sphere terms have their own rows below.
- `force local sphere pieces`, `force local pair pieces`: the radial pieces of the local-potential
  sphere terms of a molecular PAW force (the pieces of the atoms run on the calculation's
  workers, atom after atom), and the pair integrals of the same spheres.
- `force projections`, `force multipole moments`, `force projection terms`, `force local
  sphere`, `force ionic spheres`, `force electrostatic spheres`, `force compensation centers`,
  `force centered potentials`, `force exchange spheres`: the parts of a molecular PAW force's
  response, less the sphere pieces they contain: the projections of the orbitals, the multipole
  moments, the derivative of the projections and its contractions, and each sphere term. The
  exchange row exists only for a hybrid or Hartree-Fock force.
- `force frozen state`, `force orbitals on grid`, `force grid actions`, `force grid
  contraction`, `force exact exchange`, `force core fields`, `force term claims`: the molecular
  PAW force's own steps: the converged state's densities and potentials, the orbitals on the
  grid, the actions of the potentials on them, their contraction with the basis motion, the
  exact-exchange terms, the partial-core fields and the closing of the named terms.
- `fixed density orbital blocks`, `fixed density PAW terms`, `fixed density forms`, `fixed
  density frame contraction`, `fixed density PAW finish`: the force of a fixed density
  (a variational solver's): the one-body pseudo-orbitals in blocks, the PAW terms of the
  one-body density, the loop over the Coulomb forms (each form's density, Poisson solve and
  potential, and its action on the frame, on the calculation's workers, the forms of a window
  side by side and their sums added in the order of the forms), the contraction of the frame's
  action and the closing of the PAW terms.
- `truncation response`, `pair action crossing`, `pair action orbitals`, `pair action pivots`,
  `pair action exact forms`, `pair action basis motion`, `pair action frame term`: the force of
  a truncated double-factorized model (a spinor model's too): the response of its truncation
  (`truncation response`), the crossing measured for its cut leaf of the smallest gap, then the
  pair-side contraction with the grid. The crossing runs the pair-side contraction once more, and
  that run is counted under the `pair action` rows below: `pair action crossing` holds only the
  rest of the probe. The contraction's steps are: the orbitals on the grid, the loop over the Cholesky
  pivots (one Poisson solve each, the pivots of a window side by side on the calculation's
  workers, their sums added in pivot order), the removal of the exact Hartree action of the
  forms, the motion of the basis functions and the Lowdin-frame term.
- `basis states`: the bound levels of the empty channels of an element, which decide whether a
  channel is a state of its basis (one task per channel; a crystal's setup and a molecule's
  basis recipe both reach it, and `setup basis tables` holds it for a crystal).
- `basis confinement`: the confined orbitals of the basis states and of the reference of the
  Gaussian polarization shell, and the zetas split from each: one task per state on the
  calculation's workers.
- `basis filters`: the Fourier filter of every shell of an element's basis, one shell after
  another (each filter spreads its transforms over the calculation's workers).
- `basis build`: a molecular basis made from its specification, one atom after another (the
  radial functions of a numerical or Gaussian family; a hydrogen-like basis has none to solve; a
  PAW-LCAO molecule's shells come from the three rows above, one element at a time).
- `basis samples`: the basis functions evaluated at the grid points, one function after another,
  rounded into the calculation's precision.
- `one-body external potential`, `one-body overlap and potential`, `one-body kinetic`,
  `one-body orthonormal samples`: the molecular one-body matrices from the samples: the nuclear
  potential on the grid, the overlap and nuclear-potential matrices in blocks of grid points, the
  kinetic matrix (the Laplacian of each function and its contraction with all, one function per
  worker) and the Loewdin-orthonormal functions on the grid.
- `setup basis tables`: a crystal's basis shells (the basis recipe of each species), projectors
  and local potentials, from the datasets, less the three rows above.
- `setup symmetry and mesh`: the space-group detection and the reduction of the k mesh.
- `setup operators`: the state-independent PAW operators of the projectors.
- `spin-orbit matrices`: a spinor crystal's spin-orbit matrices at every k-point.
- `projector projections`: the projections of the basis on the PAW projectors at every k-point.
- `short-range matrices`: the short-range local-potential matrices of the PAW spheres at every
  k-point (a quadrature over each sphere).
- `per-k matrices`: a crystal's overlap, projection and Loewdin matrices at every k-point, less
  the two rows above, which the same call forms first (whether for the SCF mesh or for the points
  of a band structure, a dielectric function or a Wannier interpolation).
- `setup electrostatics`: the Poisson kernel, the ion charge and the hats of the compensation
  charges, less the two rows below.
- `shape tables`: the radial transforms of the compensation shapes, formed once for each
  distinct (radius, L) in a process and kept for the next crystal (a later calculation in the
  same process does not show the row).
- `setup couplings`: the dense reciprocal-lattice sums of the compensation couplings.
- `setup fields`: the core, the starting density and magnetization and the constants.
- `setup symmetry maps`: the operations' action on the compensation moments and on the grid.
- `setup assembly`: the crystal's record from the setup's pieces.
- `irrep blocking`: the irrep projectors of every k-point, before the SCF's iterations.
- `SCF potential`: the local potential of the current density (the exchange-correlation fields
  have their own row), once per iteration.
- `k-point eigensolves`: the per-(spin, k-point) diagonalizations of a crystal's SCF
  iterations, the irrep blocks included; the plane-wave route's too (its `SCF potential`,
  `SCF occupations`, `SCF density`, `SCF energy` and `SCF mixer` rows are the same phases).
- `SCF occupations`: the Fermi level and the occupations of every iteration.
- `SCF density matrices`: the density matrix of every (spin, k-point) of every iteration.
- `SCF density`: the density and compensation moments of the density matrices.
- `SCF energy`: the energy terms of an iteration.
- `SCF mixer`: the packing of the mixed state, the residual and the mixer step.
- `dielectric window`: the pass over the mesh that chooses the band window of a dielectric
  function (the matrices and diagonalizations at each point, less their own rows). It keeps the
  matrices of the points it visits, as far as a quarter of the free memory holds them, for the
  next row.
- `dielectric transitions`: the pass over the mesh that forms the pair densities of the
  transitions (the diagonalizations at each point, and the matrices of the points the window
  pass did not keep, less their own rows). A request that names its band window has no window
  pass, and this row forms all the matrices.
- `bands kept read`: the lookup of a list of k-points among the bands the result has already
  solved (a density of states, the projected one and the same on the irreducible zone each ask for
  the bands of a list). A list asked again is read, not formed: it has this row and no `bands
  matrices` or `bands diagonalization` row.
- `bands matrices`: the matrices of the k-points of a list that is not the crystal's own (the
  setup's call that forms them, less their own rows `projector projections`, `short-range matrices`
  and `per-k matrices`).
- `bands diagonalization`: the diagonalization of the converged potential at every spin and
  k-point of the list, a hybrid's exchange at each point included.
- `bands kept store`: keeping the bands of a list for the next call, within a quarter of the
  free memory of the context ([the density of states](../guide/bloch.md)).
- `dos reduction`: the reduction of the mesh of a density of states by the operations the setup
  kept (the representative of each star and the operation that carries it to each mesh point),
  timed where the call builds it.
- `dos unfolding`: the copy of each star's bands, solved at its representative, to every point of
  the mesh of a tetrahedron density of states.
- `dos shell weights`: the `(atom, l)` weights of a projected density: the sums over the orbitals
  of each shell, their mean over each degenerate set of bands, and their move to the other points
  of a star by the atom map of the operation.
- `dos tetrahedron integration`: the linear tetrahedron integral over the whole mesh, total and
  projected.
- `crystal forces`: the force of a converged crystal, less the rows below (the setup it rebuilds
  from its snapshot, the contraction of the Hellmann-Feynman and symmetrization terms).
- `force state`: the crystal force's output-density state: the channel moments, the potentials
  and the re-diagonalization at every k-point.
- `projection tables`: the image-resolved projections of the basis on the PAW projectors,
  formed once for every k-point and shared by a crystal's force and stress.
- `short-range sphere tables`: the pair integrals of the short-range spheres (image resolved,
  once for every k-point), shared by a crystal's force and stress.
- `force k-point terms`: the matrix terms of the crystal force at every k-point (the kinetic,
  overlap, local-potential and sphere cross matrices and the projection terms).
- `force explicit terms`: the crystal force's terms that do not move a basis function (the
  hats, the ions, the dense lattice sums, the partial core).
- `dense gradients`: the derivative of a crystal's dense electrostatic couplings, in its forces.
- `real-time propagator`: the matrix exponentials of a propagation.
- `real-time state`: a propagation's own work in each step, outside its exponentials and its
  Fock builds (the matrix combinations, the densities of the orbitals, the orthonormality check)
  and the densities its observables read.
- `real-time start`: what a crystal propagation forms after its setup: the momentum matrices,
  the bands of the SCF potential and of the start's own Hamiltonian, and the width the stability
  bound reads.
- `real-time band sum`: the diamagnetic band sum of a crystal propagation (its transitions).
- `real-time densities`, `real-time potentials`, `real-time matrices`, `real-time energy`,
  `real-time momentum`: the parts of a crystal propagation's Fock build: the density from the
  orbitals, the local potentials from it, the Hamiltonian of every k-point, the energy, and the
  paramagnetic momentum the field term and the current read.
- `screened interaction q loop`: the loop over the mesh vectors of a screened interaction
  (the full RPA, and the Wannier downfold's constrained RPA), and over the three axes of its
  long-wavelength head. The vectors run on the processor layout's lanes, one serial computation
  each. The rows `response setup`, `transition densities`, `polarizability sums` and `screened
  Dyson solve` (below) are opened inside a vector's computation and time only where it runs on
  the driving thread (one thread, a single vector, a request for one worker, or a memory budget
  that holds one lane); on lanes their time is inside this row.
- `response setup`, `transition densities`, `polarizability sums`: the parts of one
  polarizability: the plane-wave tables and accumulator, the pair densities of the Kohn-Sham
  transitions (the transforms), and the accumulation of their weighted products.
- `screened Dyson solve`: the Dyson equation of one mesh vector (the dielectric matrix, its
  inverse and the correction to the bare interaction).
- `screening head`: what the long-wavelength head sets up besides its polarizabilities: the
  Kohn-Sham states at the shifted wave vectors of the three axes.
- `screened correction`: the contraction of the screened interaction with the fragment's pair
  densities.
- `pool commutators`: the commutators of the Hamiltonian with the operator pool, formed for a
  measured pool gradient (a shot-based or device run, from its second step; the first step's
  gradients are exact from Pauli terms, in the same row).
- `operator terms`: the fermion terms of a molecular model's Hamiltonian mapped to Pauli
  strings, a window of rows at a time on the calculation's lanes (a row is the terms of one
  orbital pair `(p, q)`; the rows are fixed by the model, not by the lane count). The
  Hamiltonian is mapped twice, once for the operator and its one-body group and once for the
  two-body group, and the row adds to the same stage.
- `operator merge`: the mapped terms added to the sums that become the Hamiltonian and its
  groups, and the sums finished into operators. The sums are kept in 16 shards, a string in
  the one its masks hash to, and the shards take their terms on separate lanes; each string's
  terms still arrive in the order of a serial visit, which is the order of its floating-point
  sum, so the coefficients do not depend on the lane count.
- `pool mapping`: the singles-and-doubles excitation generators `T - T†` of the `fermionic` pool
  and of the `qubit` pool (which takes its strings from them), mapped to Pauli strings one
  generator after another. The row is the whole walk over the excitations, so it includes the
  filter the pool applies to each candidate excitation before it is mapped (the crystal
  momentum and point symmetry the problem carries). The `singlet`, `qeb`, `ceo` and `ceo-ovp`
  pools are not in it.

A request that is not an ASE calculation (a real-time propagation, a dielectric function, a
downfold) writes no block; its native stages stay in the context
(`calc.context.stage_seconds()`, cumulative since the context was made).
On a processor, `qpu_*` lines account for the jobs that ran there. The block is
timing data: the stdout and the file carry the same report up to it.

(run-log-forces)=
## `[FORCES]`

Written each time forces are computed, headed with the geometry `step`. The `scheme`
line names the method that produced them. For an all-electron DFT force:

```text
[FORCES]
    step: 1
    units: eV/Angstrom
    scheme: Analytic-Hellmann-Feynman-Pulay
    forces:
         atom symbol                x                y                z            |F|
        ------------------------------------------------------------------------------
            1 H           -0.00000000       0.00000000      -8.38811595     8.38811595
            2 H            0.00000000      -0.00000000       8.38811595     8.38811595
    max_force: 8.38811595
    rms_force: 8.38811595
    net_force: 0.00000000
```

Other schemes add their own lines after `scheme`:

| `scheme` | Method | Extra lines |
| --- | --- | --- |
| `Analytic-Hellmann-Feynman-Pulay` | all-electron HF and Kohn-Sham | none |
| `analytic` (mean field) | PAW-LCAO RHF, UHF and Kohn-Sham | `stationarity` |
| `analytic excited-state Lagrangian (relaxed Z-vector) gradient of root <n> (<spin>, <approximation>)` | `excited_state=` ([one excited state as the calculation](#excited-states-surface)) | `excitation_ha`, `z_vector_residual`, `z_vector_iterations`, `nearest_root_separation_ha` (the two energies in Hartree, as the key names say) |
| `analytic` (variational) | quantum methods, PAW-LCAO | `energy_ha`, `directions`, `orbital_response` (`CPHF-and-natural-orbital-Lagrangian`), `reference_stationarity`, `cphf_residual`, `coulomb_forms`, `stationarity`, `parameter_gradient_norm` (a variational state) and, for a corrected one, `z_vector_norm` and the Hessian solve (`hessian_parameters`, `hessian_exact`, `hessian_hamiltonian_actions`, `hessian_noise`, `hessian_cutoff`, the curvature extremes, `z_vector_dropped` and what it left out; see [the Z-vector correction](#forces-lagrangian)) and, only when the force polished a loosely stopped state, `polish_clause` ([the polish](#forces-polish)) |

`polish_clause` is one line, written by the native engine: `continued the loose stop:
|g| <before> -> <after> Ha/rad (largest <number>), <n> steps, moved <number> rad, energy
<change> Ha; the force and energy_ha belong to the polished state (the reported energy is
the solver's)`, with `ensemble |g|` and a root and an ensemble energy change for a subspace
state, and `continued without gain, kept the held state` when the continuation did not lower
the gradient. A force that needed no polish writes no such line (its reason is in
`force_details["polish"]`, not in the log).

`net_force` is the sum of the force vectors, which a free molecule should not feel:
it measures the discretization error. For one atom it is left out. The `convention`
line states the sign and the translation projection that were applied.

(run-log-excited-states)=
## `[EXCITED STATES]`

Written each time `calc.get_excitations(...)` returns, to `txt=` and, with `trace=True`,
to standard output. It is appended where the log ends, one block per request, so a
script that asks for singlets and triplets leaves two blocks. It carries no `step:` line. It records the request, the solver's work and one row per root
([Excited states of molecules](../guide/excited_states.md)). The excerpt shows the
layout; `<...>` stands for a value the run determines:

```text
[EXCITED STATES]
    approximation: tda
    spin: singlet
    kernel: adiabatic (lda)
    reference: kohn-sham lda
    roots_requested: 5
    roots_added_for_multiplets: 0
    tolerance: 1.0e-05
    iterations: <n>
    operator_applications: <n>
    operator_work: pair_products <n>; grid lanes <n>, passes <n>, poisson solves <n>, xc evaluations <n>
    irreps: <subgroup> (exact blocks); applied by irrep (leakage <x>); transitions per irrep: <irrep> <n>, ...
    orbitals: 0-based indices of the reference in ascending energy
    one_center_eV: first-order shift of each root from the one-center Hartree kernel the linearized PAW one-center energy omits
    one_center_xc_eV: the same from its one-center exchange-correlation kernel, at the spherical reference atom
    roots:
        root            energy_eV        wavelength_nm  oscillator_strength           f_velocity             residual         one_center_eV      one_center_xc_eV                irrep transitions
           1             <number>             <number>             <number>             <number>             <number>              <number>              <number>              <irrep> <i>-><a>(<weight>),...
========================================================================
```

On an open shell (an unrestricted reference) the block adds a `reference_spin_squared`
key after `orbitals` and a `spin_squared` column between `residual` and `one_center_eV`,
`spin` reads `unrestricted`, and each transition carries its spin:

```text
[EXCITED STATES]
    approximation: tda
    spin: unrestricted
    kernel: adiabatic (lda)
    reference: kohn-sham lda
    ...
    orbitals: 0-based indices of the reference in ascending energy
    reference_spin_squared: <number>
    ...
    roots:
        root            energy_eV        wavelength_nm  oscillator_strength           f_velocity             residual         spin_squared         one_center_eV      one_center_xc_eV                irrep transitions
           1             <number>             <number>             <number>             <number>             <number>              <number>              <number>              <number>              <irrep> <transitions>
========================================================================
```

- `approximation`, `spin` and `kernel` are what was solved. `kernel` reads
  `adiabatic (lda)`, `adiabatic (pbe)` or `adiabatic (hse06)` for the reference's whole
  kernel, and `hartree` or `independent` for the two limits; on `rhf`, `reference` reads
  `hartree-fock` and `kernel` just `adiabatic`.
- `oscillator_strength` is the length-gauge strength and `f_velocity` the velocity-gauge
  one (`velocity_oscillator_strengths` on the view), both dimensionless and zero for a
  triplet. The two agree only in a complete basis ([the gauge limit](#excited-states-limits)).
- `roots_requested` is the `num_states` you asked for and `roots_added_for_multiplets`
  the roots the multiplet rule added to keep a degenerate multiplet whole. The table has
  one row per root returned.
- `tolerance` is the residual bound the solver was given, atomic units. `iterations`
  and `operator_applications` are its work; `residual` in each row is that root's final
  residual.
- `operator_work` counts the rest of the solve, deterministically and not timed:
  `pair_products` are the orbital-pair multiply-adds, and the grid counts are the lanes built
  (each a Poisson solver), the whole-grid passes, and the Hartree solves and
  exchange-correlation evaluations within them, the probe that measures the irrep coupling
  included. The grid counts are zero for Hartree-Fock and a spinor reference counts nothing.
- The `root` column counts from 1; the `Excitations` methods take a root from 0.
  `transitions` lists `occupied->empty(weight)`, comma-separated, with 0-based indices of
  the reference's orbitals in ascending energy; weights below 0.01 are left out. On an
  open shell the spin follows each index: `3a->5a(<weight>)` is the alpha transition from
  orbital 3 to orbital 5 of the alpha channel, and `2b->4b(<weight>)` a beta one; indices
  count in their own spin's orbitals.
- `spin_squared` (open shell only) is `<S^2>` of each root, from the singles combination of
  the reference's determinants with the root's `X` amplitudes, and `reference_spin_squared`
  is that of the reference determinant. Both are contamination diagnostics: 0.75 for a clean
  doublet. They are absent on a closed shell, whose roots are pure singlets or triplets.
  `reference_spin_squared` is written by this block alone and is not repeated in
  `[SCF SUMMARY]`.
- `irreps` is the one line of the point-group labels, written after `operator_work`:
  the Abelian subgroup the orbitals were labeled in, how the operator was applied (`exact
  blocks; applied by irrep (leakage <x>)`: every trial vector taken apart into its irreps, with
  one whole-grid pass carrying one slice of each, [the operator applied by
  irrep](#excited-states-by-irrep), and `<x>` the measured difference of that operator from the
  whole one relative to the whole one's output, at most 1e-11; or
  `labels only; not blocked: <reason>`, with the reason an orbital with no signature, one irrep
  holding every transition, a term that cannot be taken apart (a meta-GGA kernel, +U, a screened
  hybrid) or a measured coupling of the irreps), and the irreps that hold occupied-to-empty
  transitions with their counts. The `irrep` column, before `transitions`, is each root's irrep in that
  subgroup (`A1`, `B2`, ...), or `mixed` for a root with more than 1e-6 of its weight
  outside one irrep. When there are no labels (an orbital with no irrep signature, symmetry
  operations that are not a group at the orbital tolerance, a spinor reference) the line
  reads `unavailable (<reason>)`, and the reason names the cause (for a coarse grid that
  breaks a mirror it begins `3 of the 7 canonical orbitals have no irrep signature`); the
  `irrep` column is left out. `parse_output` returns the line as
  the string `irreps` and each root's label under `irrep`.
- The energy unit is in the key names (`energy_eV`, `one_center_eV`, `one_center_xc_eV`;
  `Ha` with `atomic_units=True`). `wavelength_nm` is always nm. The `one_center_*` key and
  column appear only on a PAW-LCAO Kohn-Sham state; the key line describes the column, and
  the numbers are in the table. For a triplet the `one_center_eV` (Hartree) column is zero.
  The `one_center_xc_*` key and column come after it and appear only with `xc="lda"` or
  `"pbe"` (the excerpts above are `lda`): an `r2scan` or `hse06` block has the Hartree column
  alone. The exchange-correlation column is not zero for a triplet, whose change moves the
  magnetization of the spheres. Both columns are shifts the roots do not carry; they are not
  added to `energy_eV`.

`parse_output` returns the block under `excited_states`: the keys as strings, and `roots`
as a list of rows keyed by their column heading. It keeps only the last block of a step,
so read a log with several requests by splitting it or ask for one request per log.

(run-log-real-time)=
## `[REAL TIME]`

Written each time `calc.get_real_time(...)` returns, to `txt=` and, with `trace=True`, to
standard output. It is appended where the log ends, one block per request, and carries no
`step:` line. It records the request, the propagator's work and the checks of the run
([Real-time TD-DFT of molecules](../guide/real_time.md)). The excerpt shows the layout;
`<...>` stands for a number the run determines, and `<unit>` for the time unit
(`fs`; `au` with `atomic_units=True`):

```text
[REAL TIME]
    propagator: etrs
    time_step_<unit>: <number>
    steps: <n>
    duration_<unit>: <number>
    corrector_tolerance: 1.0e-06
    effective_corrector_tolerance: <number>
    corrector_iterations_max: <n>
    fock_builds: <n>
    kick: density
    gauge: length
    direction: <x> <y> <z>
    strength_per_Angstrom: <number>
    reference: kohn-sham lda
    basis_width_eV: <number>
    step_width: <number>
    step_width_bound: 4
    aliased_weight: <number>
    kick_energy_eV: <number>
    energy_drift: <number>
    max_energy_drift: 0.05
    worst_norm_error: <number>
    wall_time_s: <number>
========================================================================
```

- `propagator`, `kick` and `gauge` are what ran. `reference` reads `kohn-sham <xc>` (the
  functional of the state) or `hartree-fock`.
- `corrector_tolerance` is the ETRS tolerance requested, which applies at the default kick;
  `effective_corrector_tolerance` is the one applied, `corrector_tolerance` times the kick
  strength over the default strength (0.002 per Angstrom). The two are equal at the default
  kick. The applied value is written for every propagator but only ETRS has a corrector.
  `corrector_iterations_max` is the largest iteration count any step used, not the cap,
  which is not an option of `get_real_time`.
- `fock_builds` counts every build of the run, the initial ones included.
- `time_step_*` and `duration_*` carry the time unit in the key. `duration_*` is the last
  sample time, the number of steps times the time step, which can differ from the
  `duration` requested by up to half a step. `direction` is written as given
  (the run normalizes it), and `strength_per_Angstrom` reads `strength_per_Bohr` with
  `atomic_units=True`.
- `basis_width_*` is `W`, the width of the reference Fock matrix (eV; Ha with
  `atomic_units=True`), `step_width` is `dt W` and `step_width_bound` the largest value
  the propagator allows (4 for `etrs`, 1 for `aetrs` and `midpoint`); a run above it never
  writes this block, because it raises first. `aliased_weight` is the fraction of the bare
  Kohn-Sham oscillator weight along the kick above the Nyquist frequency.
- `kick_energy_*` is the energy the kick put in, and `energy_drift` the largest deviation of
  the energy from its value after the kick in kick energies; `max_energy_drift` is its limit
  (`None` when unchecked). `worst_norm_error` is the largest `max abs(C^dagger C - 1)`.
- A crystal's block adds `kernel`, `mesh`, `kpoints` (the points propagated), the electrons and
  the diamagnetic sum, and `symmetry`: what the run used of the space group, `operations: <n>,
  k-points propagated: <k> of <m>` when it kept one point per star of the field's little group,
  or `whole mesh (<reason>)` with the reason it did not (the SCF used no symmetry, or `kpts` is
  not the SCF's mesh).
  With `direction="all"` the line gives one text, or one per axis (`x: ...; y: ...; z: ...`)
  when the axes' little groups differ.
- The block does not repeat the ground-state energy or the orbital energies, which
  `[SCF SUMMARY]` and `[SCF SETUP]` own, and it does not carry the damping or window of a
  spectrum, which belong to the view.

`parse_output` returns the block under `real_time` (at the top level for the last step, and
in each entry of `steps`), the keys as strings and every value as a string. It keeps only
the last block of a step.

## `[GEOMETRY OPTIMIZATION SUMMARY]` and `[RELAXATION COMPLETE]`

A relaxation driven by an ASE optimizer writes one set of blocks per geometry. Close
the log by calling the calculator after the optimizer has finished:

```python
from ase.optimize import BFGS

optimizer = BFGS(atoms, logfile=None)
optimizer.run(fmax=0.05, steps=50)
atoms.calc.write_optimization_summary(atoms, fmax=0.05, optimizer=optimizer)
```

It appends the trajectory as one block, and a footer that says whether the optimizer
converged. A log without the footer was cut off, or never closed.

```text
[GEOMETRY OPTIMIZATION SUMMARY]
    geometry_steps: 2
    units: angstrom
    initial_energy_eV: -26.0560050388
    final_energy_eV: -26.8002051204
    energy_change_eV: -0.7442000816
    initial_max_force: 6.43515587
    final_max_force: 0.80311623
    final_net_force: 0.00000000
    convergence:
         step          energy (eV)        max force        net force
        ------------------------------------------------------------
            1       -26.0560050388       6.43515587       0.00000000
            2       -26.8002051204       0.80311623       0.00000000
    relaxed_geometry:
        H       3.0000000000     3.0000000000     2.5080692019
        H       3.0000000000     3.0000000000     3.4919307981
========================================================================

[RELAXATION COMPLETE]
    status: converged after 2 geometry steps (max force 0.803116, threshold 2.000000 eV/Angstrom)
    converged: true
    geometry_steps: 2
    final_energy_eV: -26.8002051204
    energy_change_eV: -0.7442000816
    final_max_force: 0.80311623
    final_net_force: 0.00000000
========================================================================
```

`converged` is written only when the run knows the verdict (an optimizer, `fmax` or a
status given with it). The step count, final energy, energy change and final forces are
always those of the recorded history.

The method returns `False` and writes nothing when there is no log, fewer than two
steps (unless you pass `force=True`), or the summary was already written.

A script that never calls it still gets a footer, written at interpreter exit, but one
that does not claim a verdict: reaching exit says the process ended, not that the
optimization finished or converged.

```text
[RELAXATION COMPLETE]
    status: completion not signaled: the process exited after 3 geometry step(s), which does not establish that the optimization finished or converged (call write_optimization_summary(optimizer=...) to record the verdict)
```

## One owner per fact

Each fact has one block that owns it. A reader that wants a number takes it from the
owner.

| Fact | Owner |
| --- | --- |
| Program version, machine, Python and package versions | Banner |
| Geometry, cell, periodicity | `[SYSTEM]` |
| The basis that ran, its number of functions, the smallest eigenvalue of its overlap (`s_min`), the storage precision | `[BASIS]` |
| The diffuse shells that were built, and whether the cell holds them | `[BASIS]` (`diffuse_shells`, `diffuse_box`) |
| Grid, mapping, particle numbers, orbitals and qubits of the register | `[ELECTRONS]` |
| The k mesh and the number of points the calculation lists | `[ELECTRONS]` (`k-points`) |
| The point group or space group, the group the orbital multiplets used, how the k mesh was reduced, the magnetic and double-group lines | `[SYMMETRY]` |
| What the mean-field reference stops on, and its iterations | `[SCF SETUP]`, `[SCF ITERATIONS]` |
| Which orbitals were frozen, active or deleted, and a split degenerate group | `[ACTIVE SPACE]` |
| An embedding's partition (localizer, populations, the electrons and spin of A and of B, SPADE's singular values and gap, the Wannier centers and spreads and the disentanglement of an MLWF partition, the localized orbitals' weights), its orthogonality and projector checks (`overlap_residual`, `projector_trace_active`, `projector_residual`, `projector_hermiticity`), its convergence flags and its energy terms (`energy_*`: nuclear, Madelung, quadrupole, environment, frozen core, the DFT energies of the whole system and of A, DFT-in-DFT) | `[EMBEDDING]` |
| Optimizer, thresholds, growth budget, pool, device, shots, reference energy, lineage of a resumed run | `[OPTIMIZATION SETUP]` |
| A search's controls (`max_steps`, moves, temperatures and their schedule, the curve of a kept transferred start, proposals, position temperature, seed) and where its chain started | `[OPTIMIZATION SETUP]` |
| Cost of measuring the pool gradients | `[GRADIENT MEASUREMENT]` |
| Per-step energy, gradient and circuit cost | `[ITERATIONS]` |
| Per-proposal energy and decision | `[MARKOV CHAIN]` |
| A fixed ansatz (`vqe`, `subspace-vqe`), its generators, reference and circuit cost | `[ANSATZ]` |
| Final variational energy, operator and parameter counts, termination reason | `[VARIATIONAL QUANTUM SUMMARY]` |
| A search's final chain energy, acceptance by move, number of architectures, and whether it changed a carried architecture (`architecture_changed`) | `[VARIATIONAL QUANTUM SUMMARY]` |
| Final mean-field energy (the excited state's with `excited_state=`) and convergence | `[SCF SUMMARY]` |
| The DFT+U correction (`hubbard_u=`): its energy, and `U`, `J` and `U_eff` per element | `[SCF SUMMARY]` |
| The state followed by `excited_state=`: its root, how it was picked, excitation energy, ground-state energy, distance to the nearest other root, solver residual | `[SCF SUMMARY]` |
| Force vectors and their convention | `[FORCES]` |
| An excited-state request: approximation, spin, kernel, roots, solver work, energies, strengths in both gauges, dominant transitions (with their spin on an open shell), `<S^2>` of the roots and of the reference on an open shell, the one-center Hartree diagnostic and, for `lda` and `pbe`, its exchange-correlation part | `[EXCITED STATES]` |
| A real-time request: propagator, time step, steps, corrector tolerance requested and applied, Fock builds, kick, reference, basis width and `dt W` with its bound, aliased weight, kick energy, energy drift, worst norm error | `[REAL TIME]` |
| Stage timings, the native engine's phase timings, wall times, process peak memory, the context's reservation peak and its peak workers | `[PERFORMANCE]` |
| Trajectory, relaxed geometry, verdict | `[GEOMETRY OPTIMIZATION SUMMARY]`, `[RELAXATION COMPLETE]` |

`reference_energy_*` is written only in `[OPTIMIZATION SETUP]`, and the orbital count
is said once per meaning: `basis_functions` in `[BASIS]`, the orbitals of the register
in `[ELECTRONS]`, and the fate of each orbital in `[ACTIVE SPACE]`.

(run-log-not-written)=
## Still not written

The older manual described blocks and lines that the calculator does not write. Do
not look for them in a log, and do not parse for them:

- Pool-screening lines in an ADAPT-VQE `[OPTIMIZATION SETUP]`: ADAPT-VQE measures the
  gradient of every pool operator at every step and has no screening option. (The
  `growth` and `pruning` lines are written, as the `[OPTIMIZATION SETUP]` section says.)
- A crystal's `[BASIS]` states only the precision: the resolved recipe, the datasets
  and the orbitals are written for a molecule.
- The `time` column of the recorded `[SCF ITERATIONS]`: the native SCF keeps no clock in
  its record (the live rows a running step writes carry the clock of each iteration).
  Likewise `[PERFORMANCE]` times the native solve as one stage (`parameter optimization`;
  its `native stages` table breaks the engine's phases down, not each SCF iteration).
- `[MEASUREMENT]` and the quantum-echo and nested-OTOC helper blocks. The helper
  functions `append_block`, `append_quantum_echoes` and `append_nested_otoc` are still
  exported from `mandacaru.utils`, but no calculation calls them.

(references-bib)=
### `references.bib`

An earlier version wrote a BibTeX file of the references a run used, beside the log.
That file is no longer written: the calculator has no `references=` option. The
reference table and its BibTeX renderer are still in the package, so a script can
assemble the entries it needs:

```python
from mandacaru.utils import REFERENCES, bibtex

print(len(REFERENCES))
```
