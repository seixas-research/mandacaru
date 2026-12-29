# Crystals with the quantum methods

`method="vqe"`, `"adapt-vqe"`, `"vasqa"` and `"valsqa"` solve a crystal whenever the structure
has a periodic axis (`atoms.pbc`): there is no separate method name for a crystal. This guide
says what they solve, which options they take and refuse, and how to read bands, densities of
states and spectral functions from them.

## What is solved

A Gamma-centered `n1 x n2 x n3` Monkhorst-Pack mesh of a primitive cell is the Gamma point of the
`n1 x n2 x n3` supercell (the Born-von Karman equivalence). The correlated solvers act on that
supercell, and `get_potential_energy()` reports the energy **per primitive cell**:

```python
from ase import Atoms
from mandacaru import Mandacaru

chain = Atoms("H", positions=[[0, 0, 0]], cell=[2.0, 10.0, 10.0], pbc=[True, False, False])
chain.calc = Mandacaru(method="adapt-vqe", crystal_orbitals="real-space",
                       basis="STO-3G", grid_spacing=0.35,
                       kpts={"size": (2, 1, 1), "gamma": True},
                       optimizer={"method": "SLSQP", "maxiter": 1000, "tol": 1e-12})
energy = chain.get_potential_energy()      # -13.3745 eV per cell
```

The default `NAO-AE` basis runs the same calls on a chain, a layer or a bulk crystal: its quantum
methods run on a model of the Hartree-Fock orbitals of the supercell at Gamma, and `bands()`,
`band_weights()` and the spectral function unfold that solution as described below. The Coulomb
interaction of a chain or a layer is truncated across its vacuum
([the NAO-AE guide](nao_ae.md)).

The supercell Hamiltonian is a crystal's, built in Rust from the primitive cell:

- the grid holds one period of the supercell exactly, with a whole number of nodes per primitive
  vector (`round(|a_i| / grid_spacing)` per cell, times `n_i`), so a primitive translation is a
  whole number of grid steps and the Hamiltonian keeps the translation symmetry;
- every basis function is replaced by its Fourier series over the supercell, truncated at
  `|G| < pi / (2 max h)` (half the grid's Nyquist radius, so that every product of two orbitals
  stays on the grid): the series sums all periodic images and samples without aliasing;
- the electron-electron kernel is `4 pi / G^2` with `G = 0` dropped, the potential of the ions is
  the grid's own Fourier series of the same kernel (no softening), the ion-ion energy is an Ewald
  sum against the same uniform background, and the constant
  `1/2 N_e v_M` (the Madelung potential `v_M` of the supercell) restores each electron's
  interaction with its own periodic images;
- the kinetic energy is the spectral operator, periodic on the cell.

A PAW-LCAO supercell (the Gaussian supercell has no per-k blocks) forms the crystal's blocks at each mesh
point: the Bloch samples, the overlap, the projections, the Lowdin matrix and the bare one-body
operator. For a scalar crystal without initial magnetic moments it forms them at one point of each
`{k, -k}` pair and at every point that is its own partner, and takes the partner's blocks as the
conjugate of the first through the signed permutation `m -> -m` of the functions (the crystal's
harmonics are complex, so plain conjugation would be wrong for `m != 0`). This is always on, with no
option. A mesh of `N` points then builds `(N + s) / 2` of them, with `s = 2^(number of even axes)`:
3 to 2 on a `(3, 1, 1)` mesh, 4 to 3 on `(4, 1, 1)`, 9 to 5 on `(3, 3, 1)` and 64 to 36 on
`(4, 4, 4)`; a mesh of extent 2 along each axis has no pair and gains nothing. Against the build at
every point the blocks and the one- and two-body forces agree to 1e-12 and the RHF energy per cell of
an H2 chain to 1e-11 (the tests' gates); the measured misses are 2.7e-15 for the blocks (the Lowdin matrix,
an eigenproblem's rounding), 1.6e-15 Ha for the energy per cell and 8.9e-16 and 5.6e-17 Ha/Bohr for
the one- and two-body forces (the one-body figure depends on the order of the whole-mesh sum). A
spin-orbit crystal, one with initial moments and a hybrid functional keep every point. The
construction of the blocks and the contraction of the explicit one-body force visit one point of
each pair, the pair weighing `2/N` and a self-conjugate point `1/N`; the moments of the
compensation charge are completed with the conjugate partner's block, so the force equals the
contraction over every point (H2 and N2 chains on `(3, 1, 1)`, H2 on `(3, 3, 1)`: the tests gate
1e-12 and the measured misses are 4e-16 or smaller). The two-body force and its pair engine, the
stored Bloch samples and the fold onto the supercell still visit every point. The saving is a
count of points. A one-off measurement on Si DZP, which no test gates, took the one-body force on
one thread 26.1 s over three points against 25.7 s over two, and 28.2 s over nine against 26.8 s
over five (misses 3.9e-16 and 8.9e-16 Ha/Bohr), because a one-time cost on the first point (25 to
30 s) dominates and each further point costs 0.38 s. No memory is saved, since the partners' samples
are still stored.

Because the orbitals and the ion potential are band-limited Fourier series, moving the atoms
changes only phases: the energy is exactly invariant under any rigid translation of the crystal,
not only under whole grid steps. The first native supercell point-sampled the hydrogen 1s cusp
and a softened `-Z/r` on the fixed grid, and a rigid translation of an H2 chain (a = 3.0 A, 2
k-points) changed its energy per cell by:

| `grid_spacing` | 0.001 A | 0.05 A | 0.1 A |
| --- | --- | --- | --- |
| 0.4 A, before | 6 meV | 0.16 eV | 0.09 eV |
| 0.2 A, before | 4 meV | 0.03 eV | -0.65 eV |
| 0.4, 0.3, 0.2 A, now | below 2e-12 eV | below 3e-12 eV | below 3e-12 eV |

The price of the band limit is that an all-electron cusp converges slowly with `grid_spacing`; the
energy now decreases monotonically as the grid is refined. The same H2 chain gives, in eV per
cell:

| `grid_spacing` (A) | 0.4 | 0.3 | 0.25 | 0.2 | 0.15 | 0.125 | 0.1 | 0.075 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| energy | -25.205 | -28.058 | -28.755 | -29.339 | -29.805 | -29.984 | -30.094 | -30.168 |

On a Gaussian basis the kernel is periodic along all three lattice vectors (a `NAO-AE` crystal
truncates it across the vacuum of a chain or a layer). There a chain or a slab is a crystal of
chains or slabs separated by the cell's vacuum, which the cell vectors along the non-periodic
directions set (`cell=[a, 10, 10]` above). Neutral images interact through multipoles only; a
slab with a dipole would need a two-dimensionally truncated kernel, which is not implemented.

Without `kpts` the mesh is the Gamma point alone, as for `dft`: the supercell is the cell itself.
`vasqa` and `valsqa` build the same supercell Hamiltonian and run their architecture search on it
(VALSQA reads its trained proposal model as on a molecule: `proposal_model=`, or
`proposal_model.npz` in the `MANDACARU_PROPOSAL_DATA` store; without a ready model it uses
gradient proposals and says so in `result.proposal_reason`).

**`crystal_orbitals`.** The orbitals the quantum methods work in on a crystal: `"real-space"`,
the real orbitals of the supercell, or `"k-space"`, complex Bloch orbitals with
momentum-conserving excitations (the per-k register). `"k-space"` is the default and runs: the
supercell orbitals are transformed into crystal-momentum Bloch orbitals
(`MeanField.bloch_model`) and the momentum-violating excitations are pruned from the pools
(`QuantumProblem.with_momentum`). Each Bloch orbital keeps the crystal momentum it was computed
at: a degenerate `+k`, `-k` pair is not mixed into standing waves, so the momentum label of every
orbital is true and the pruning of the pools is exact. On a mesh of three or more points the
point-group characters that prune the pools are those of the little group of each `k`. The
Hamiltonian build skips the two-body elements that crystal momentum forbids (`k1 + k2` different
from `k3 + k4`) instead of computing them, and every allowed element is the full transform's; on
the H2 chain the elements computed are `1 / N_k` of the total at 2, 3 and 4 mesh points. The saving
is a count of elements; no wall time was measured. Under `"k-space"` an `active_space` takes `method="energy"` or `method="mp2"` (with optional `threshold=`, preserving crystal momentum per k-block)
(with `orbitals`, `frozen` and `symmetry` for collinear references, or `orbitals` and `frozen`
over Kramers pairs on a spin-orbit crystal), and the `transfer` hand-over is refused where the
orbital phases are complex (the seed is not accepted). Both dense and double-factorized
`two_body` representations run under `"k-space"`, including on a spin-orbit crystal
([the spin-orbit crystal](#bloch-spin-orbit)). The double-factorized model conserves crystal
momentum like the dense one: each kept leaf is split by momentum transfer, so a leaf pairs with
itself only where momentum is conserved, and the leaves, eigenpairs and truncation are those of
the model without the rule. The spin-free double-factorized model takes real Bloch orbitals only,
so it is limited to meshes of at most two points along each lattice vector. The shot-path
measurement (`measurement_scheme="double-factorized"`) of such a model is read from the same
momentum-split parts, one basis per part, so what a device measures is the model's operator and
inherits the momentum selection; it does not factorize the dense tensor again
([the measurement guide](#double-factorized-measurement)).
On a molecule the option is refused.

## Options

| Option | Rule |
| --- | --- |
| `kpts` | Gamma-centered: `{"size": (n1, n2, n3), "gamma": True}`, or an all-odd bare triple; the Gamma point when left out. A shifted mesh is not a supercell and raises. A size above 1 along a non-periodic lattice vector raises. |
| `crystal_orbitals` | `"k-space"` (the default) or `"real-space"`. Any other value raises `ValueError`. |
| `basis` | `"NAO-AE"` (the default; a chain, a layer or a bulk, see above), a Gaussian recipe or `"PAW-LCAO"` (the PAW-LCAO supercell, built from the crystal setup; the dataset follows the molecular rule, `lda-sr` unless `paw_dataset` names another set). On a PAW-LCAO supercell `hubbard_u` and `precision="float32"` raise. A spin-orbit dataset (`paw_dataset="lda-fr"` or `"pbe-fr"`) folds the crystal's spin-orbit term onto the supercell (below). |
| `grid_spacing` | The target spacing; the supercell grid is built from it. An explicit `grid=` raises. |
| `kinetic` | `"spectral"` only. |
| `precision` | `"float64"` only. |
| `charge` | Integer cell charge; uses a uniform neutralizing background (`G = 0` omitted) and `0.5 * N_e * v_M` Madelung correction. |
| `taper` | `True` or `False`: Z2 tapering (`taper=True`) works with both `crystal_orbitals="real-space"` and `crystal_orbitals="k-space"`, recovering the Z2 momentum-parity symmetries on even mesh axes alongside spin and point-group parities while preserving the FCI/VQE energy. |
| `transfer` | `adapt-vqe`, `vasqa` and `valsqa` accept it, `vqe` refuses it. It is verified on molecules only: it is declined (`accepted` is `False` in `result.transfer`, and the chain starts empty) where the matched orbital phases are complex, which covers `crystal_orbitals="k-space"`. |

`bloch-vqe` and `bloch-adapt-vqe` are not method names: passing one raises `ValueError` naming the
plain method. `subspace-vqe` and `subspace-adapt-vqe` raise on a periodic geometry.

**Forces** of a quantum method on a crystal depend on the basis. On a PAW-LCAO supercell the force
is analytic: the gradient of the energy per cell, in Rust, for both state-vector runs and
circuit/shot-based runs under `crystal_orbitals="real-space"` (measured RDMs and shift-rule
Z-vector correction folded back to the primitive cell; circuit runs under
`crystal_orbitals="k-space"` raise `NotImplementedError` naming `real-space`, and with a
double-factorized `two_body` it raises `NotImplementedError` when the model drops pairs, or under
`crystal_orbitals="k-space"` at every truncation: the supercell's factors have
no derivative, [the forces guide](#forces-factorized)). On a Gaussian basis it is a
central finite difference of the energy per cell (a 1e-3 Bohr step; each displaced energy is a
full calculation with the same options, run by the engine), which the rest of this paragraph and the next describe.
A circuit run (shots, a device) raises on
Gaussian bases, because their finite differences need deterministic state-vector energies. Displacing a primitive atom moves all its images, so the
derivative of the energy per cell is the force on that atom. The energy is translation
invariant, so the forces sum to zero, and smooth in the positions. Their error is the grid
convergence of the band-limited basis, so converge `grid_spacing` before using them. The
finite-difference route
refuses `vasqa`, `valsqa` and their subspace forms with `NotImplementedError` (each displaced
energy would be a separate search, so the difference is not a derivative), and a Hamiltonian
supplied by `hamiltonian=`, `load_hamiltonian=` or `native_model=` (no displacement moves it).

**The degenerate orbitals of a supercell have a deterministic frame.** Translation
symmetry makes exactly degenerate orbitals generic on a supercell (the `+-k` pairs of a mesh),
and a truncated ansatz or a cut active space acts on particular ones. With
`crystal_orbitals="real-space"` each degenerate group is put into the frame of fixed
lattice-periodic operators, built in the crystal's own coordinates (fractions of the supercell
vectors, measured from the phase of the nuclear-charge structure factor). The energy and the
forces therefore do not change under a rigid rotation, a lattice translation, a reordering of
the atoms or another thread count, and the analytic force and stress include the motion of the
frame. An active space may then cut a group. This covers Gaussian and PAW-LCAO supercells with
restricted or unrestricted references, and the spinor reference of a PAW-LCAO supercell (groups
of more than one Kramers pair are split by the same operators); a group that no operator
separates stays the eigensolver's. A model in MP2 natural orbitals, or in Bloch orbitals, still
has its force refused when it cuts a group. With the default `crystal_orbitals="k-space"`, where a
selection by orbital energy cuts a level shared by several momenta, its members are taken in
momentum order, so the energy is the same on every run. A force along a displacement that lifts a
point-group degeneracy is not defined for a truncated ansatz (the energy has a kink there); the
`+-k` degeneracy is kept by every displacement of the primitive atoms. A selection by orbital
energy still jumps where two different levels cross.

**A force with an active space that splits a degenerate group the frame does not fix is
refused** (a model in Bloch or MP2 natural orbitals, or a group no operator separates). The
orbitals inside such a group are whatever the round-off of that geometry gives, so an active space
that freezes or keeps some members of a group and deletes the others (the orbitals of a group
within 1e-8 in orbital energy, or in natural occupation for an unrestricted or MP2-ranked
selection) is not differentiated. `get_forces()` raises `NotImplementedError` naming the group (its
label, its
value and which of its orbitals are frozen, active and deleted) and the remedy: choose an active
space that keeps each group whole. The energy run still works and says so in the run log, in a
`warning` line of the `[ACTIVE SPACE]` block ([run log](../reference/run_log.md)). A molecule keeps
its deterministic cut ([Degenerate orbitals](#degenerate-orbitals)).

The guard is structural: it compares the partition of the orbitals with the degenerate groups.
It does not test that a truncated ansatz keeps the group's symmetry, so a group kept whole whose
members an ansatz treats unequally (an operator sequence that picks one member first) is not
caught. An unrestricted reference has one exact zero-occupation cluster of empty natural orbitals,
so an energy-selected active space that truncates its virtual orbitals is refused for forces and
warned for energies; an MP2 selection resolves the virtual orbitals by their MP2 occupations
instead. The tolerance is the absolute 1e-8, so a tail of near-zero MP2 occupations can be flagged
as a group when the selection cuts among them.

**Stress** is analytic on a PAW-LCAO supercell (it differentiates the supercell energy per
primitive cell at the crystal's pins for collinear RHF/UHF, spinor GHF, and variational/device
states, matching `get_stress()` in eV/Å³). The basis filter and the ion width follow the grid
spacing unless they are set, and the stress includes their change with the cell, so it is the
slope of the energy of a new calculation on the strained cell **at fixed grid node counts**. The
node counts are `cell length / grid_spacing` rounded to integers; where one of them changes the
energy jumps (2.9 meV for LiH at `grid_spacing=0.35` when 14 nodes become 15), so compare
energies of an `E(V)` scan with the node counts in view. On a cell whose axes tie for the largest
spacing the energy has a kink there, and the stress shares the term equally between those axes.
On a Gaussian basis, stress raises
`NotImplementedError`: a strain moves the grid's wavevectors against the band limit, so the set of
plane waves kept changes and the energy jumps.

(bloch-spin-orbit)=
**A spin-orbit crystal.** A PAW-LCAO dataset with a spin-orbit term (`paw_dataset="lda-fr"` or
`"pbe-fr"`) gives a spinor supercell. The crystal's spin-orbit matrix at each mesh point is folded
onto the supercell like the overlap (a complex Hermitian `2 N m` matrix of the supercell's real
functions), the reference is generalized Hartree-Fock (the run log's `reference`; `rhf` and `uhf`
cannot carry the term), and the quantum model is a spinor one: only the total electron number is
conserved, so the default pool is `spin-orbit-generalized` for `adapt-vqe` and `spin-orbit` for the
other methods, and the sector is the total-number one, as for a spin-orbit molecule. The two-body integrals are the spin-free Coulomb ones of the scalar supercell.
It has the analytic force (except a model built with the double-group labels below, whose
force raises by name): the generalized Hartree-Fock
force of the reference and the variational force of the quantum state run through the crystal's
spinor force engine at the mesh points, the derivative of the folded spin-orbit term included.
Both values of `crystal_orbitals` run. Under `"k-space"` (the default) the supercell spinors are
transformed into Bloch spinors with one crystal momentum each: spin-orbit coupling conserves the
crystal momentum, not the spin, so the generalized Fock matrix is block-diagonal by momentum and
each block gives `2n` Bloch spinors (`n` primitive orbitals). Both energy-ordered and
k-blocked MP2 (`method="mp2"`, `threshold=`) Kramers-pair
`active_space` selections (`frozen`, `orbitals`) and `two_body` double-factorized
(`SpinorFactorized`) representations run under `"k-space"` as well as `"real-space"`; the
double-factorized spinor model conserves crystal momentum too (each kept leaf is split by momentum
transfer, and its shot-path measurement plan is read from those parts with complex Givens
networks). The crystal
point symmetry is not attached to
the spinor model, except that `active_space={"symmetry": True}` labels the spinors by the
double group of the operations that keep every momentum of the mesh (a subgroup of the little group
of each `k`; any mesh, dense two-body tensor) and prunes the
`adapt-vqe` pool, as for a spinor molecule (every other method keeps the whole pool and the run
log says why; [the labels](#spinor-active-space-symmetry)); the pool of a spin-free crystal is
pruned by its momentum and point symmetry for every method. A labeled model is not in the
reference's frame, so its analytic force and a density of its state in the reference's orbitals
raise. The unfolded bands and the
density of states are those of the generalized Hartree-Fock reference and the spectral function at
the mesh points is that of the correlated spinor state ([below](#bloch-spin-orbit-bands)); `finite_size_correction()` runs (`"mpc"` and `"kzk"` are pinned by a test; it reduces the spinor
density matrices to spin-summed spatial ones, `spinor_spatial_rdms`). `subspace-vasqa` and
`subspace-valsqa` raise on a spinor model with their default pool and need
`pool="spin-orbit-generalized"` ([quantum methods on a spin-orbit dataset](#spinor-quantum-model)),
and the initial moments of the atoms are a start for
`method="dft"` ([noncollinear moments](open_shell.md)): the supercell's generalized Hartree-Fock
does not start from them.

## Validation

| Check | Result |
| --- | --- |
| Rigid sub-grid translation of the crystal (Rust, H2 chain, `grid_spacing` 0.25 and 0.15 A) | energy unchanged to 1e-9 Ha (Python: 3e-12 eV per cell) |
| Grid refinement 0.3, 0.25, 0.2, 0.15 A (Rust) | energy decreases monotonically |
| H chain, a = 2.0 A, (2,1,1) | -13.382786723 eV per cell, the exact ground state; the removed Python engine and the first native supercell gave -12.4222 on the point-sampled Hamiltonian |
| Insulating H2 chain, a = 3.0 A, d = 0.74 A, (1,1,1) and (2,1,1) | -29.101976 and -27.979588 eV per cell (point-sampled: -29.315 and -28.142) |
| VQE against exact diagonalization, H chain (2,1,1), 4 qubits | equal to 1e-8 eV |
| VASQA and VALSQA, seeds 0-4, H chain (2,1,1) and (3,1,1) | every run at the exact ground state (1e-8 eV); (4,1,1), fermionic pool: -12.382599787 eV per cell, spread 1e-15 eV |
| Finite-difference forces, H2 chain, all four methods | sum 1e-10 eV/A; F_x = -6.353022 eV/A on atom 0 for each (to 1e-5) |
| Translation symmetry of the supercell Hamiltonian | sampled orbitals 1e-13, one-body matrix 1e-12, Coulomb integrals 1e-10 |
| Mesh (2,1,1) against the doubled cell at (1,1,1) | RHF energies equal to 1e-9 Ha |
| Spin-orbit supercell force against finite differences of the reconverged energy, HCl chain on `lda-fr`, SZ, Gamma (one-off measurements) | generalized Hartree-Fock 8.6e-11 Ha/Bohr; the exact correlated state of the spinor model, spin-orbit on, 1.0e-10 Ha/Bohr |
| Spin-orbit supercell force, same chain (Rust, `molecular_paw_supercell_spinor.rs`) | with the coupling zeroed, the generalized Hartree-Fock force equals the RHF force of the same chain to 7.5e-14 Ha/Bohr and the exact-state variational force equals the restricted model's to 1.4e-14 Ha/Bohr; with the coupling on, the generalized Hartree-Fock determinant as a state of its model has the mean-field force to 3.0e-15 Ha/Bohr |
| Spin-orbit supercell bands, spectral function and k-space orbitals, same chain (Rust, `molecular_paw_supercell_spinor.rs`) | the unfolded bands at the mesh points equal the supercell's own generalized Hartree-Fock levels to 1.9e-15 Ha, and Kramers pairs agree to 3.8e-15 Ha; with the coupling zeroed the spectral function equals the restricted model's to 1.6e-12 (relative), and with it on the sum rule holds to 3.1e-15 and the two spins at Gamma give the same function to 1.9e-12 (Kramers); the k-space model conserves crystal momentum to 8.3e-16 Ha and gives the real-space exact energy to 2.1e-14 Ha and force to 5.4e-15 Ha/Bohr |
| Madelung constant of the simple cubic lattice | -2.837297479 / L to 1e-8 |

The energy per cell converges slowly with the mesh, and a metal more slowly than an insulator:
the point-sampled H2 chain gave -29.315, -28.142 and -28.176 eV per cell at 1, 2 and 3 k-points. The
finite-size corrections of [the finite-size guide](finite_size.md) estimate the remainder.

## Bands, densities of states and the spectral function

After a run, the calculator resolves the mesh points the supercell realizes:

```python
chain.calc.kpoints                       # (nk, 3) fractional coordinates
```

(bloch-band-structure-correlated)=
**Mean-field and correlated band structures.** `band_structure(path, npoints, correlated=False)`
returns an ASE `BandStructure`. With `correlated=False` (the default), it unfolds the
supercell's Hartree-Fock reference onto the primitive cell (each Fock matrix element assigned to
the nearest supercell image of its pair): at the mesh points this is the supercell spectrum
exactly, between them an interpolation whose error falls as the supercell grows. A `NAO-AE`
crystal interpolates the Fock matrix of the Löwdin-orthonormalized orbitals, so a supercell
shorter than the orbitals reach still has bands at every k-point. With
`correlated=True`, the quasiparticle shift $\Delta\varepsilon_{n\sigma}(\mathbf{k}_{\text{mesh}}) =
E^{\text{QP}}_{n\sigma}(\mathbf{k}_{\text{mesh}}) - \varepsilon^{\text{MF}}_{n\sigma}(\mathbf{k}_{\text{mesh}})$
from `get_spectral_function()` is Fourier-interpolated over the minimum-image Wigner-Seitz
supercell vectors $\mathbf{R}$ and added onto the unfolded mean-field bands $\varepsilon^{\text{MF}}_{n\sigma}(\mathbf{k})$
with no clipping or gap floor (`reference` is set to the correlated chemical potential). The
exactness at the mesh points holds for a reference that keeps the primitive translation (an
insulator, or a metal whose degenerate Fermi-level shell is fully occupied or empty). A restricted
reference of a metal can mix a degenerate pair of k-points to lower its energy, which breaks the
translation: the band at those k-points is then the average of the split pair.

**Density of states.** `dos()` and `pdos()` take `integration="gaussian"` (the default, a Gaussian
of standard deviation `width`) or `integration="tetrahedron"`: the linear tetrahedron method on
the full Gamma-centered mesh `kpts` (the calculation's own mesh by default), with no broadening.
For a Bloch run the levels are the unfolded mean-field bands, so any mesh can be asked for:

```python
energies, dos = chain.calc.dos(kpts=(48, 1, 1), integration="tetrahedron")
energies, pdos = chain.calc.pdos(kpts=(48, 1, 1), integration="tetrahedron")
```

`pdos` returns `{(atom, l): values}`. The projections are the Lowdin weights of each band on the
orbitals, so the channels add up to `dos`. The projected density of a Bloch run is computed with
the tetrahedron method only. The same keyword works for a DFT crystal, whose bands are diagonalized
at every mesh point by default.

`irreducible=True` (the tetrahedron method of a DFT crystal only) diagonalizes one point of each
star of the mesh and unfolds the bands to the whole mesh before the integration:

```python
energies, dos = crystal.calc.dos(kpts=(4, 4, 4), integration="tetrahedron", irreducible=True)
energies, pdos = crystal.calc.pdos(kpts=(4, 4, 4), integration="tetrahedron", irreducible=True)
```

The stars come from the operations the calculation's setup kept, filtered to those that map the
requested mesh onto itself (it need not be the SCF mesh), with time reversal counted as the setup
counts it. The `pdos` shell weights `(atom, l)` of a representative are moved to the other points of
its star by the atom map of the operation. On a 4×4×4 mesh (64 points) silicon takes 8
diagonalizations, three hydrogens on a threefold axis 13, an antiferromagnetic hydrogen pair 10 and a
cell with no symmetry beyond time reversal 36. The option is off by default, which diagonalizes the
whole mesh: the density from the zone equals the whole mesh's to about 1e-12 of its peak on most
cells, but silicon agrees to 1.3e-9 of the peak, because the round-off of independent
diagonalizations of the points of a star is amplified by the tetrahedron formula. A request that the
zone cannot serve raises by name and is never answered from the whole mesh: a hybrid, spinor or
operation-free (`symmetry=False`) crystal and the unfolded bands of a supercell raise
`NotImplementedError`, and Gaussian integration with `irreducible=True` raises `ValueError`.

A crystal keeps the bands it solved for a list of mesh points, so a `pdos` asked after the `dos`
of the same mesh (or a second `dos`) reads them: forming the matrices of every point was nearly the
whole cost of a call, and what comes back is the numbers a first call forms, to the last bit. A list
is the same list only when its points agree to the last bit and come in the same order, for the same
crystal and setup. This holds for every crystal, hybrid and spinor ones included. For a scalar
crystal in double precision (unpolarized or collinear spin-polarized, LDA or GGA) without a hybrid
functional, a meta functional or a Hubbard shell, the irreducible zone of the calculation's own
`kpts` is also the list the SCF already formed, so that first call forms nothing. A hybrid, spinor
or rank-group crystal, a Hubbard or meta-functional or single-precision one, never reads the SCF's
points: its first call forms the list like any other, and only a list asked again is read. A denser
mesh, or the whole mesh of a calculation that ran on its zone, is another list, formed once by its
first call. The kept bands are small, are taken from the calculation's memory budget within a
quarter of what is free, the oldest list first out, and are given back (and formed again) when
another step needs the memory. A call that does not fit a quarter of the free memory keeps nothing
and the next one forms the list again. A list read from the kept bands shows a `bands kept read`
stage and no `bands matrices` or `bands diagonalization` stage in
`calc.context.stage_seconds()` ([the stage rows](../reference/run_log.md)); `dos()` and `pdos()`
are not ASE calculations, so they write no `[PERFORMANCE]` block.

The `pdos` of a DFT crystal with `integration="tetrahedron"` shares the weight of bands that are
degenerate (within 1e-8 Ha) equally among the set, on the whole mesh and on the zone alike: the
weight of one band inside a degenerate set depends on the arbitrary basis the eigensolver picks in
that space, and the mean does not. The tetrahedron projected density at degenerate points is
therefore not the number earlier versions returned, which carried that arbitrary split; the
channels still add up to `dos`. The default Gaussian `pdos` does not average: it keeps the weights
as the eigensolver returns them, so the split inside a degenerate set is arbitrary there (the sums
over the shells of the set are fixed by the symmetry).

**Berry phase and polarization.** The Berry phase, Berry curvature, Chern number, polarization
and anomalous Hall conductivity of a crystal are [a guide of their own](berry.md). They are
computed from the Bloch states of a `method="dft"` crystal: a quantum method on a crystal has
no Bloch bands there and `get_berry_phase` and the other Berry methods raise `NotImplementedError`.

**Spectral function.** `get_spectral_function(energies=None, eta=0.1, kpoints=None, krylov=200)`
returns a `SpectralFunction` (`mandacaru.analysis.bloch`). For every mesh point `k` and primitive
Lowdin orbital `nu` it holds the Lehmann representation of the one-particle Green's function of the
**variational state** of the run:

$$
A_{\nu\nu}(k,\omega) = \sum_n |\langle n,N{+}1|c^\dagger_{k\nu}|\Psi\rangle|^2\,\delta(\omega-(E_n-E_0))
 + \sum_n |\langle n,N{-}1|c_{k\nu}|\Psi\rangle|^2\,\delta(\omega-(E_0-E_n)),
$$

with $c^\dagger_{k\nu} = N^{-1/2}\sum_R e^{2\pi i k\cdot R} c^\dagger_{R\nu}$, $E_0$ the energy of the
VQE or ADAPT-VQE state and $E_n$ the eigenvalues of the same Hamiltonian in the $N\pm1$ sectors.
Each part is resolved by a Lanczos recursion of at most `krylov` vectors, which is the exact sum once
it spans the sector and otherwise reproduces the first `2 krylov` moments; the total weight of every
channel is 1 whatever `krylov` is (the sum rule `{c, c+} = 1`). The approximations are the state
(variational, not exact, whenever the ansatz falls short) and the mesh (the supercell resolves its
commensurate k-points only; another `k` raises).

| Attribute | Meaning |
| --- | --- |
| `values` | `(nk, n_energies)`: the trace over orbitals and spins broadened by a Lorentzian of half-width `eta`, states per eV per cell |
| `energies` | the axis, eV, excitation energies relative to $E_0$ |
| `sum_rule` | `(nk, n_orbitals, 2)`: the total weight of each channel and spin |
| `bands()`, `band_weights()` | `(nk, n_orbitals)`: the strongest pole of each channel and its weight (also `calc.bands()`, `calc.band_weights()`) |
| `removal_edge`, `addition_edge`, `gap`, `chemical_potential` | the highest removal pole, the lowest addition pole, their difference and their midpoint |
| `poles` | every pole: energy (eV), weight, k, orbital, spin, addition or removal |

The spectral function holds sector-sized vectors: it is an analysis of a state-vector run and
raises on a shot-based run, a tapered register or an active space (the Bloch operators expand over
every supercell orbital).

The Lehmann sum is checked against a brute-force diagonalization of a Hubbard ring with the
library's own Jordan-Wigner ladder operators (`crates/mandacaru-core/tests/spectral.rs`); at
`U = 0` every `A(k, omega)` is one pole of weight 1 at the tight-binding band energy. The
tetrahedron density holds one state per band, is half filled at the center of a simple cubic
tight-binding band, converges to the free-electron count at second order in the mesh step and its
projections add up to the total (`crates/mandacaru-core/tests/tetrahedron.rs`).

(bloch-spin-orbit-bands)=
**On a spin-orbit crystal.** The bands and densities of states of a
[spin-orbit crystal](#bloch-spin-orbit) are those of its generalized Hartree-Fock reference and
its spectral function is that of the correlated spinor state. `band_structure()` unfolds
the generalized Hartree-Fock bands onto the primitive cell in one channel of `2n` spinor bands
per k-point (`n` primitive orbitals), in Kramers pairs at the time-reversal invariant points
(where `k` and `-k` coincide, Gamma among them). The weight of a band on a primitive orbital is
summed over its two spin components, and `dos` counts one electron per spinor band. `get_spectral_function` resolves the Lehmann sum of the
correlated spinor state at the mesh points, per orbital and spin component, and the sum rule
holds for every channel.

(bloch-symmetry)=
## Symmetry, the irreducible zone and band paths

All three are computed in Rust (`periodic::space_group`, `periodic::kpath`) and read the structure
and the `kpts` mesh off the calculator; they work before a run and for any method.

```python
calc.symmetry()          # CrystalSymmetry: space group, point group, operations
calc.irreducible_zone()  # IrreducibleZone: irreducible k-points, weights, star of every point
calc.band_path("GXMG")   # KPath: the mesh points on the path
```

**Symmetry.** `symmetry()` is the space group of the structure (number, Hermann-Mauguin
symbol, point group, and the operations `x -> W x + t` in fractional coordinates). A cell with a
non-periodic axis is read as the crystal that repeats along it: one H atom in a 2.6 x 2.6 x 9.0 A cell
is P4/mmm (No. 123) with 16 operations.

`symmetry()` and `irreducible_zone()` take no tolerance: they run the one detection the
calculation's setup runs, with its two tolerances, 1e-4 bohr for positions and 1e-4 Bohr
magneton for moments. The run log's `[SYMMETRY]` block reports the same detection
([the run log](#run-log-symmetry)), so the operations these views find are the ones the
calculation's setup found (the setup then keeps those the real-space grid and the mesh also
carry). The initial magnetic moments of the atoms are read, and so is whether the calculation is a
spinor one (a spin-orbit dataset). `CrystalSymmetry` carries `tolerance` (bohr),
`moment_tolerance`, `magnetism` (`"none"`, `"collinear"` or `"axial"`), `n_unitary` and
`n_anti_unitary` (a collinear magnet's `n_unitary` includes the operations that exchange the two
spin channels where its setup keeps them: plain DFT, and a swap that lists fewer points of the
`kpts` mesh); `n_operations` counts the space group of the species alone, before the moments
keep or drop operations.

**Irreducible zone.** The mesh is reduced by the rotation parts of the space group that map the
mesh onto itself, and by time reversal (the Hamiltonians of a Bloch run are real). A mesh the
lattice does not fit (a 2 x 1 mesh of a square lattice) keeps the subgroup that does. The
operations are those the detection keeps for the initial moments, and time reversal is added
unless the moments are axial vectors of a spinor crystal, where the anti-unitary operations
carry it. `IrreducibleZone.time_reversal` is a required field that says which of the two
happened, and `summary()` prints it after the count of rotations that preserve the mesh. The one difference from the mesh the setup lists for `symmetry=True` is the real-space
grid, unknown before a run, which filters no operation here. The weights
add up to 1. The 2 x 2 x 1 Gamma-centered mesh of the square lattice reduces to Gamma, X and M
with weights 1/4, 1/2 and 1/4; the 4 x 4 x 4 cubic mesh to the 10 points of the standard
reduction. Every star equals the orbit of its representative under the group, which the Rust
tests verify by brute force.

**Band paths.** A path is a string of high-symmetry labels (a comma jumps: `"GXMGRX,MR"`), a list
of fractional points (each optionally a `(label, point)` pair) or `None` for the lattice's default
path. The lattice class is read from the Gram matrix of the periodic cell vectors alone, so the
vacuum axes of a slab or a chain play no part. The labelled points follow Setyawan and Curtarolo
(Comput. Mater. Sci. 49, 299 (2010)) for the cubic, fcc, bcc, tetragonal, orthorhombic and
hexagonal and rhombohedral lattices, in the cell orientations of that paper (a tetragonal cell
lists its two equal lengths first and an orthorhombic cell its lengths in increasing order,
a < b < c; any other order raises, so a label always means the paper's point), and ASE's for one
and two dimensions (fractional coordinates of the periodic axes). `band_structure(path, npoints)`
samples the same path, so its k-points, labels and named points are those of ASE's
`cell.bandpath` on every lattice listed here:

| Lattice | Points | Default path |
| --- | --- | --- |
| chain | G 0, X 1/2 | `GX` |
| square | G, X (0, 1/2), M (1/2, 1/2) | `MGXM` |
| rectangular | G, X (1/2, 0), Y (0, 1/2), S (1/2, 1/2) | `GXSYGS` |
| hexagonal plane, gamma 120 | G, M (1/2, 0), K (1/3, 1/3) | `GMKG` |
| hexagonal plane, gamma 60 | G, M (0, -1/2), K (1/3, -1/3) | `GMKG` |
| cubic | G, X (0, 1/2, 0), M (1/2, 1/2, 0), R (1/2, 1/2, 1/2) | `GXMGRX,MR` |
| fcc, bcc, tetragonal, orthorhombic, hexagonal, rhombohedral | the tables of the paper | `periodic/kpath/convention.rs` |

Any other lattice (oblique, centered rectangular, monoclinic, triclinic, a cell in another
orientation) raises `ValueError` naming its lengths and cosines: give the path as explicit points
(`band_structure` takes them too). Every named point is checked to lie on the boundary of the first Brillouin zone,
and those of the fcc and bcc lattices against their known Cartesian positions
(`crates/mandacaru-core/tests/kpath.rs`).

A Bloch run resolves its commensurate mesh points only, so `band_path(...)` and
`get_spectral_function(path=...)` select the mesh points (and their reciprocal-lattice images,
which carry the same Bloch operator) that lie on a segment, measured in the Cartesian reciprocal
metric. `KPath.distances` are the cumulative distances along the path in 1/A (`2 pi` included),
`labels` and `label_distances` the vertices (a jump is written `"X|M"`). A vertex that is no
mesh point is listed in `missing` and the path is not `complete`: `get_spectral_function` warns
and keeps the points it has (a 3 x 3 x 1 mesh has no X or M; a 2 x 2 x 1 or 4 x 4 x 1 Gamma-centered
mesh has both). A path through no mesh point at all raises.

**Spectral function along a path.** `get_spectral_function(path="GXMG")` returns the same
`SpectralFunction` over the path's points, one row each, with `.kpath`:

```python
spectral = calc.get_spectral_function(energies=np.linspace(-20, 20, 700), eta=0.3, path="GXMG")
plt.pcolormesh(spectral.kpath.distances, spectral.energies, spectral.values.T, shading="nearest")
```

`irreducible=True` resolves the Lehmann sum at the irreducible representative of each star only and
repeats it over the star. That is exact for a state with the symmetry of the crystal and wrong for
one without it, so it is audited: the representative of the largest star and one other member of
it are both resolved, and the relative L1 difference of their spectral functions is
`spectral.audit["residual"]`. Above 1e-6 the state is not symmetric and `get_spectral_function`
warns. A variational state of a degenerate frontier shell can break the point group (a
restricted reference fills one of two degenerate levels); the state of the 2 x 2 x 1 hydrogen
square lattice of `examples/spectral_function/02` does not: its X and Y spectral functions differ
by 8e-10 (relative L1), well below the tolerance. Without `irreducible` every row is an exact Lehmann
spectrum of the state at its own mesh point.

The spectral function is checked against the tight-binding square lattice (a 3 x 3 torus, where
`A(k, omega)` is one pole of weight 1 at `-2t(cos kx + cos ky)`: -4t at Gamma, -t at (1/3, 0), 2t
at (1/3, 1/3)), and for an interacting state against its invariance under the point group and
time reversal, `A(Rk) = A(k)` and `A(-k) = A(k)`
(`crates/mandacaru-core/tests/bloch_path.rs`).

## Not available

- the spectral function between mesh points (`get_spectral_function` is resolved at the mesh
  points only, and another k raises `ValueError`; `band_structure(correlated=True)` runs on any
  path, by interpolation of the quasiparticle shift, [above](#bloch-band-structure-correlated));
- a PAW-LCAO supercell with `hubbard_u` or `precision="float32"`
  (each raises; the PAW-LCAO supercell with the other options runs);
- on the PAW-LCAO supercell of a spin-orbit dataset (`lda-fr`, `pbe-fr`): the crystal point
  symmetry of the spinor model (not attached, but for the double-group labels of the active space,
  [the labels](#spinor-active-space-symmetry)); the energy, the analytic forces, the quantum methods under either
  `crystal_orbitals` (including `active_space` and double-factorized `two_body`),
  the unfolded bands and DOS, the spectral function at the mesh points and
  `finite_size_correction()` run, see
  [the spin-orbit crystal](#bloch-spin-orbit) (`subspace-vasqa` and `subspace-valsqa` raise on a
  spinor model with their default pool and need `pool="spin-orbit-generalized"`);
- stress on a Gaussian basis (`NotImplementedError` due to the band-limit cutoff; PAW-LCAO supercell
  stress is analytic, including circuit/shot-based device stress under
  `crystal_orbitals="real-space"`, but not with a truncated double-factorized `two_body`) and
  analytic forces on a Gaussian basis (its forces are finite differences; PAW-LCAO supercell forces
  are analytic, but not with a double-factorized `two_body` that drops pairs);
- `band_structure(correlated=True)` on a structure that is not a periodic quantum supercell
  (`NotImplementedError`), and the correlated spectral function and bands of a shot-based run
  (`NotImplementedError`: the state vector is needed).

Notice that the default `crystal_orbitals="k-space"` transforms the supercell orbitals into crystal-momentum Bloch orbitals (`MeanField.bloch_model`) and prunes momentum-violating excitations via `QuantumProblem.with_momentum`, while `crystal_orbitals="real-space"` solves the full Born-von Karman supercell directly in real orbitals.

See [the not-yet-available table](#not-yet-available).
