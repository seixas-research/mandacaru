# Embedding a quantum region in a density functional

A variational circuit pays for every orbital twice. `embedding` keeps the circuit for the few
orbitals that need a wavefunction (a bond that breaks, a radical center) and leaves the rest of the
system to Kohn-Sham density functional theory. It is projection-based embedding in the
formulation of Manby and Miller, supporting both the **Huzinaga** projector (default) and the
**Manby-Miller level-shift** projector (`"projector": "manby-miller"` / `"level-shift"`) to enforce
orthogonality between the two subsystems, and the active subsystem is solved by any quantum method
of `Mandacaru` (with `NAO`, `PAW-LCAO`, or Gaussian bases).

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H4", positions=[[x, 0, 0] for x in (0.0, 0.74, 3.0, 3.74)], cell=[8, 6, 6])
atoms.calc = Mandacaru(
    method="adapt-vqe",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    grid_spacing=0.3,
    embedding={"active_atoms": [0, 1]},
)
energy = atoms.get_potential_energy()
print(atoms.calc.result.embedding["electrons_active"])
```

## What one run does

1. A Kohn-Sham calculation of the whole system (`embedding["xc"]`, `"lda"` by default).
2. The occupied orbitals are partitioned into the active subsystem A and the environment B: by
   Pipek-Mezey localization and the population of each orbital on A's atoms (`threshold`, 0.5 by
   default), by SPADE (the subspace of the occupied orbitals that lives on A's atoms, cut at a
   gap), or, for a k mesh, by maximally localized Wannier functions (the section "Choosing the
   partition" below). An unrestricted state partitions the alpha and beta
   orbitals independently; a restricted open-shell state partitions its doubly and singly occupied
   orbitals separately.
3. The embedding potential `v_emb = g[γ_A + γ_B] - g[γ_A]` (the full Kohn-Sham operator, exact
   exchange of a hybrid included) and the Huzinaga projector `P_B = -(F γ_B S + S γ_B F)` are built.
4. The orbitals of A are found in the space orthogonal to B's occupied orbitals, where `P_B`
   vanishes exactly. The Hamiltonian of A (`h + v_emb + P_B` over the chosen active orbitals, the
   two-electron integrals of the same orbitals, every constant energy folded into the model's
   constant) goes to the solver.

The Hamiltonian of A is the one-body operator and the electron repulsion of the same Kohn-Sham
model that describes the environment: the Kohn-Sham one-body operator (the PAW-LCAO constant
included) and the Coulomb integrals of the functional's Hartree term. The wavefunction and the
functional then differ only by exact exchange against the exchange-correlation functional. (The
Hartree-Fock model of a PAW-LCAO set carries one more term, the exact on-site Hartree of each
atom, which the Kohn-Sham model treats as a frozen atomic response; it is 5.2 mHa on a
hydrogen-bonded H2 + H.) The energy of the run is the wavefunction energy of A in B plus the
density functional energy of the environment and of the interaction, minus the double counting.
The embedded Kohn-Sham problem of A reproduces the whole-system Kohn-Sham energy to the SCF
tolerance (DFT-in-DFT, 1e-13 Hartree on a water dimer and on OH in H2O, unrestricted and
restricted open-shell); `result.embedding["dft_in_dft_energy"]` reports that number.

## Reference states

| `reference` | state | A's electrons |
|---|---|---|
| `"auto"` (default) | restricted when alpha and beta are equal and `unrestricted` is off, unrestricted otherwise | |
| `"rks"` | restricted Kohn-Sham | one orbital set for both spins |
| `"uks"` | unrestricted Kohn-Sham | alpha and beta orbitals separately |
| `"roks"` | restricted open-shell (Roothaan effective Fock operator) | doubly occupied and singly occupied orbitals separately |

An unrestricted or open-shell active Hamiltonian is carried in spin-blocked form (the model has
`2n` spin orbitals, alpha first), so the pools available are the spin-orbital ones; a closed-shell
run uses the spin-free model and every pool. A state with fractional occupations (a degenerate
frontier) is refused by name: embedding partitions determinants.

## The option

`embedding` is a dict; any other key raises `ValueError`.

| key | meaning |
|---|---|
| `"active_atoms"` or `"active_basis_functions"` | exactly one of the two: the atoms (or basis-function rows) of A |
| `"xc"` | the functional of the environment and of the Kohn-Sham reference, `"lda"` by default |
| `"reference"` | `"auto"`, `"rks"`, `"uks"` or `"roks"` |
| `"localization"` | `"pipek-mezey"` (default), `"spade"` or `"mlwf"` (a k mesh); `"foster-boys"` and `"ibo"` raise `NotImplementedError` |
| `"spade_orbitals"`, `"spade_electrons"` | SPADE only, at most one: the number of orbitals (one per shell, or one number) or the electrons of A, replacing the automatic cut at the largest gap |
| `"wannier"` | `"mlwf"` only, required: `{"centers": [[x, y, z], ...]}` (or `{"alpha": {"centers": ...}, "beta": {"centers": ...}}` for open-shell) in Angstrom, plus optional `"windows": {"outer": [lo, hi], "frozen": [lo, hi]}` in eV for disentanglement |
| `"projector"` | `"huzinaga"` (default) or `"manby-miller"` (alias `"level-shift"`) |
| `"level_shift"` | Manby-Miller level-shift parameter `μ > 0` in Hartree (default `1e6`; refused when `"projector": "huzinaga"`) |
| `"population"` | `"lowdin"` (default) or `"mulliken"` |
| `"threshold"` | the active weight above which an orbital belongs to A, in (0, 1) |
| `"frozen"` | the number of A's occupied orbitals per spin folded into the constant |
| `"active_orbitals"` | the orbitals per spin on the register after the frozen ones |
| `"active_space"` | optional `{"method": "ri-mp2" | "dlpno-mp2", ...}` natural-orbital compression strictly inside A's space orthogonal to B (`threshold`, `max_qubits`/`max_active_orbitals`, `ranking`, `t_cut_pno`, `t_cut_pairs`, `semicanonical`; `float64` only). Easily built via `ActiveSpaceSelector(...).for_embedding(...)` |
| `"buffer"` | a radius in Angstrom: A's space beyond its occupied orbitals is spanned by the basis functions of the atoms within it of A's region (orthogonal to B); default the whole basis |

Top-level `embedding=` cannot be combined with top-level `active_space=`, `hamiltonian`,
`load_hamiltonian`, `native_model`, `n_spatial_orbitals` or `num_particles`: pass
`"active_space"` inside the `embedding` dictionary (or via
`ActiveSpaceSelector(...).for_embedding(...)`) to compress subsystem A before building the
qubit Hamiltonian.

## What `result.embedding` reports

The electrons and spin of each side, the partition of every localized orbital (its active weight,
its dominant atom, the orbitals within 0.2 of the threshold), the orthogonality residual
`max |γ_A S γ_B|` of each spin, the trace of the projector on A, the residual of the projector
on the active orbitals, and the energies. A residual that is not near zero means the partition
is not clean: raise or lower `threshold`, or choose the atoms along a cleaner cut.

Reading the partition:

- **SPADE** adds `selection`, one record per shell: the singular values in descending order, the
  gap at the cut, the number of orbitals of A and the rule that cut (`"gap"`, `"threshold"` for a
  one-orbital shell, or the override). A clean cut has `σ` near 1 above the gap and near 0 below
  it (0.999 and 0.14 on a water dimer, gap 0.85); a gap below about 0.5 means A's atoms do not
  isolate a subspace, and `spade_orbitals` or a different cut of the atoms is the choice to make.
  The electron counts `(N_A^α, N_A^β, N_B^α, N_B^β)` are `electrons_active` and
  `electrons_environment`.
- **MLWF** adds `mlwf`: per spin channel, for each Wannier function its center (Bohr), spread
  (Bohr²), distance to the nearest atom, that atom and whether it is in A; the electrons of A per
  cell; with `windows`, the `Omega_I` history and whether it converged; and
  `projection_min_singular_value`. A large spread, or a center midway between atoms of A and B,
  says the function does not belong to either side: change the starting centers or the active
  atoms. The orthogonality `‖γ_A S γ_B‖` of the supercell is `overlap_residual`, the same fact
  at every k.
- **The run log** writes the same diagnostics once, in its `[EMBEDDING]` block
  ([run log](../reference/run_log.md)): the partition, SPADE's singular values and gap or the
  Wannier centers and spreads, `overlap_residual`, `projector_hermiticity` and the energy terms.
- **The embedded Kohn-Sham problem** `dft_in_dft_energy` must equal the whole energy
  (`energy.dft_whole_electronic + energy.nuclear`) to the SCF tolerance; that is the test of the
  partition and of the projector together.

## The equations

With `γ_A` and `γ_B` the idempotent density matrices of the two subsystems (per spin channel
`σ`, in the atomic-orbital basis with overlap `S`), `γ_A S γ_B = 0`, and `F[γ]` the Kohn-Sham
operator of the density `γ`, the embedded operator of A is (Manby and Miller)

```
F_A^σ = F^σ[γ_A] + v_emb^σ,     v_emb^σ = F^σ[γ_A + γ_B] - F^σ[γ_A],
```

so that the Coulomb, exchange-correlation and (for a hybrid) exact-exchange response of A to B is
inside `v_emb`. The orthogonality of A to B's occupied space is enforced by either the shifted
Huzinaga projector (default) or the Manby-Miller level-shift projector:

```
P_B^σ (Huzinaga)     = -((F^σ - μ_ref S) γ_B^σ S + S γ_B^σ (F^σ - μ_ref S)),
P_B^σ (Manby-Miller) = μ S γ_B^σ S   (μ > 0, default 10^6 Ha),
```

where `μ_ref = max(ε_HOMO, 0) + 0.5 Ha` ensures B's orbitals lie strictly above A's occupied
levels in the Huzinaga operator, while `μ` shifts B's occupied manifold up by `μ` Hartree in the
Manby-Miller operator. Both operators are Hermitian and vanish identically on the space
`S`-orthogonal to B (`γ_B S C_A = 0`). The embedded Kohn-Sham problem `(F_A + P_B) c = S c e` of A
reproduces the whole system (DFT-in-DFT; exact for Huzinaga and converging as `O(1/μ)` for
Manby-Miller). For WF-in-DFT, the occupied environment subspace is projected out explicitly via
the complement basis (`γ_B S C_A = 0`), so both projectors prevent Pauli-violating excitations into
occupied environment orbitals and yield consistent embedded WF-in-DFT Hamiltonians as `μ → ∞`.

### Using `NAO` with projection-based embedding

Both molecular and periodic (`kpts` folded to Gamma) `NAO` calculations support PBET with
`"pipek-mezey"` (`"lowdin"` or `"mulliken"` populations) and `"spade"` localization, both
`"huzinaga"` and `"manby-miller"` projectors, and `"frozen"` / `"active_orbitals"` selection.

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H4", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 3.5], [0, 0, 4.24]])
atoms.calc = Mandacaru(
    method="vqe",
    basis={"name": "NAO", "size": "DZP", "integration_level": 1},
    embedding={
        "active_atoms": [0, 1],
        "xc": "pbe",
        "localization": "spade",
        "projector": "manby-miller",
        "level_shift": 1e6,
    },
)
energy = atoms.get_potential_energy()
```

**Forces of an embedded molecule.** `atoms.get_forces()` is analytic for a `NAO` molecule at
`float64`, for `vqe` and `adapt-vqe` states on a restricted or an unrestricted
(`"reference": "uks"`) embedding with `"pipek-mezey"` or `"spade"` localization. The energy of
the whole system and of A, the localization and the canonical conditions of the model's orbitals
are differentiated, with one coupled-perturbed solve of the Kohn-Sham response. Refused by name:
a restricted open-shell reference (`"roks"`), a `"buffer"`, `float32`, PAW-LCAO and states
measured on a device.

**Double factorization.** `two_body={"representation": "double-factorized", "truncation": t}` applies
to the model of a restricted embedding, with its force. An unrestricted embedding (alpha and beta
orbitals differ) keeps the dense tensor and warns. The truncated energy jumps wherever the set of
kept eigenpairs changes between geometries (about 1e-5 Ha for a water dimer at `t = 5e-2` eV), and
the force is the slope of the piece the geometry lies on: use a small `t`, or the dense tensor, for
a relaxation or molecular dynamics.

The truncated energy also depends slightly on how the active orbitals are rotated (the dense one
does not). For a restricted model the spread measured on HF with He was 0.3 meV at `t = 1e-3` and
`1e-2` eV and 3.4 meV at `5e-2` eV. A spin-orbit model has no such spread except where the pair
matrix has degenerate eigenvalues (molecules of cubic or three-fold symmetry): on CH4 with four He
it was 0.1 meV at `t = 1e-2` eV, 0.2 meV at `5e-2` eV and 3.6 meV at `5e-1` eV, with a step of
0.5 meV at the symmetric geometry.

**Spin-orbit molecules.** With `basis={"name": "NAO", "relativity": "scalar", "spin_orbit": True}`
a closed-shell molecule without initial moment vectors is embedded over spinors: the occupied space
of the time-reversal symmetric Kohn-Sham state is partitioned in Kramers pairs, by a quaternion
Pipek-Mezey rotation or by SPADE (`spade_electrons` counts electrons, `spade_orbitals` Kramers
pairs), the embedded Kohn-Sham problem and the model are two-component, and `frozen` and
`active_orbitals` count pairs. The energy and the analytic force are available at `float64`; where
there is no spin-orbit strength (s shells) they are those of the collinear embedding. Refused by
name: a magnetized or smeared state, a region that splits an atom, a `"buffer"`, an implicit
solvent and `float32`. A `double-factorized` `two_body` applies to the model of a spin-orbit
molecule too, with its force: its first factorization is the eigendecomposition of the pair
matrix of the spinor densities, and Kramers doublets of a factor are kept or dropped together.

On a k mesh every matrix has a block at each point, `F(k)`, `S(k)`, `γ_A(k)`, `γ_B(k)`, and

```
v_emb^σ(k) = F^σ(k)[γ_A + γ_B] - F^σ(k)[γ_A],
P_B^σ(k)   = -(F(k) γ_B(k) S(k) + S(k) γ_B(k) F(k)),
```

with the densities summed over the mesh with the Brillouin-zone weights `w_k` (the energies and
the double counting carry the same weights). A mesh and its Born-von Karman supercell are one
problem, so the image terms of the exact exchange are the supercell's (next section).

## Choosing the partition

Every route ends in the same object: orthonormal occupied orbitals of A and of B, the densities
`γ_A` and `γ_B` with `γ_A S γ_B = 0`, and `γ_A + γ_B` equal to the Kohn-Sham density, so that
the embedded Kohn-Sham problem of A reproduces the whole system. They differ in how A is chosen.

| `localization` | A is | use it when |
|---|---|---|
| `"pipek-mezey"` | the localized orbitals whose population on A's atoms is at least `threshold` | bonds are well separated and a threshold is natural; the default |
| `"spade"` | the subspace of the occupied orbitals that has weight on A's atoms, cut at the largest singular-value gap | the cut crosses delocalized or pi systems, or no threshold is wanted; A is found without iterations |
| `"mlwf"` | the Wannier functions of a k mesh whose center is nearer to an atom of A | a periodic host with Bloch states; the occupied bands are isolated |

**SPADE** (Claudino and Mayhall). With `C_A` the rows of the occupied orbitals (in the Lowdin
frame, where `S = 1`) on the basis functions of A's atoms, the singular value decomposition
`C_A = U Σ V^T` ranks the rotations of the occupied space by their weight on A: the orbital
`C V_i` has weight `σ_i²` on A, and `σ` falls from near 1 (orbitals of A) to near 0 (orbitals
of B). The cut is placed at the largest gap `σ_i - σ_{i+1}` between interior values, so a
partition is found with no localization sweeps and no population threshold, and it is the same at
float32. Every spin channel has its own shell: the alpha and beta orbitals of an unrestricted
state, the doubly and singly occupied orbitals of a restricted open-shell one, are cut separately.
`spade_orbitals` or `spade_electrons` replaces the gap with a count and refuses a count that cuts
a shell mid-orbital. A shell of one orbital has no gap to cut: it belongs to A when its weight on
A is at least `threshold`.

**Pipek-Mezey** maximizes the sum of squared atomic populations, so each orbital sits on few
atoms; the partition is then the orbitals above the threshold. It needs the sweeps to converge,
and a bond across the cut gives an orbital near `threshold` (`result.embedding` lists the
orbitals within 0.2 of it).

**MLWF** applies to a k mesh (below). The Wannier functions come from the periodic engine
(isolated occupied bands by default, or entangled bands with `"windows"` disentanglement), and a
function belongs to A when its center is nearer to an active atom than to any other atom of the
lattice.

## Periodic systems

A crystal sampled on a k mesh is, for the exchange and the Coulomb kernel, its Born-von Karman
supercell: the `n_1 x n_2 x n_3` Gamma-centered mesh and the supercell of that many cells are
the same Kohn-Sham problem. `Mandacaru(..., kpts=mesh, embedding={...})` runs the embedding
there. The active atoms index the supercell (those of the home cell are the first); the `NAO`
and the PAW-LCAO bases are supported (a `NAO` crystal may be a chain, a layer or a bulk). `crystal_orbitals="real-space"` is the same route and stays
accepted; the embedded Hamiltonian is of one site of the mesh, so it carries no crystal momentum.

```python
atoms.calc = Mandacaru(
    method="adapt-vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.3,
    kpts={"size": (3, 1, 1), "gamma": True},
    embedding={"active_atoms": [0, 1], "active_orbitals": 2, "localization": "mlwf",
               "wannier": {"centers": [[0.37, 0.0, 0.0]]}},
)
```

With `"localization": "mlwf"` the pipeline builds the crystal of the mesh (every point of the mesh,
weight `1/N`), solves it, localizes its occupied bands (`wannier["centers"]` are the starting
functions, in Angstrom), partitions the functions by the center-to-atom distance, and places the
home cell's function of A in the supercell through the inverse of the folding that carries
supercell matrices to the mesh (`a_(R, mu) = (1/N) sum_k exp(2 pi i k.(R - R0)) [U^H C(k) V(k)]_mu`,
made real by one global phase per function). The supercell then embeds that function: the
embedded Kohn-Sham problem of A recovers the whole crystal (`dft_in_dft_energy`). Every other
function stays in B.

- **Spin.** A restricted closed-shell state has one set of functions. An unrestricted or
  restricted open-shell state localizes each spin channel with its own Wannier gauge: give the
  starting centers per channel, `"wannier": {"alpha": {"centers": [...]}, "beta": {"centers":
  [...]}}` (the counts are the occupied bands of each channel, which differ in a doublet). The
  crystal of the mesh is solved spin-polarized, starting from the moments of the supercell's own
  Kohn-Sham state. A restricted open-shell reference has no crystal counterpart, so its doubly and
  singly occupied shells take the functions of the two spin channels projected onto them
  (`projection_min_singular_value` says how well a channel's functions lie in the shell).
- **Disentanglement.** `"windows": {"outer": [lo, hi], "frozen": [lo, hi]}` (eV, on the eigenvalue
  scale) chooses, at each k, the subspace of the outer window that minimizes the gauge-invariant
  spread `Omega_I` (Souza, Marzari and Vanderbilt) before the gauge is localized, so a set of
  occupied bands that touches or crosses other bands is localized instead of refused. The
  localized functions then span a subspace that is close to the occupied one but not equal to it:
  A's functions are projected onto the occupied space and orthonormalized, and B is the rest of
  the occupied space, so the partition stays exact (DFT-in-DFT recovers the crystal). The
  diagnostics give the `Omega_I` history of each channel (it does not rise) and the smallest
  singular value of the projection. When the outer window holds exactly the occupied bands at
  every k, nothing is disentangled and the route is the one without windows, bit for bit.
- **Precision.** At `precision="float32"` the crystal of the mesh, the Wannier minimization and the
  embedding run in float32, with the tolerances of the type. Wannier results are reported in
  float64 by the periodic engine; the embedding narrows them once.

SPADE needs no Wannier functions: it cuts the supercell's own occupied space.

The same partition exists mesh-resolved in `mandacaru_molecular::embedding::bloch` (Rust): the
projector `P_B(k) = -(F(k) γ_B(k) S(k) + S(k) γ_B(k) F(k))` and the embedding potential
`v_emb(k)` at every point `k` of the mesh, the Brillouin-zone weights in the densities, the total
energy and the double counting, a Pulay-mixed embedded iteration, and the checks that `P(k)` is
Hermitian and `γ_A(k) S(k) γ_B(k)` vanishes at every `k`. Its tests recover a 3 x 1 x 1 mesh of
two different H2 molecules (complex Bloch states at `k = ±1/3`) to 4e-14 Ha with periodic SPADE and
1.3e-14 Ha with MLWF at float64, and to a few 1e-7 Ha at float32.

Examples: `examples/embedding/02_pbet_spade_molecular.py` (SPADE on a water dimer, VQE and
ADAPT-VQE) and `examples/embedding/03_pbet_periodic_kpoints_mlwf.py` (a Wannier-partitioned site
of a hydrogen chain, DFT-in-DFT check and ADAPT-VQE).

## The Gamma supercell's exchange

A Gamma supercell drops the `G = 0` term of the Coulomb kernel, and the kernel it keeps is the
periodic one, `1/r + v_M + c_ab r_a r_b + ...` about the origin, where `v_M` is the Madelung
constant of the cell and `c_ab` a tensor of trace `2 pi / Omega` (anisotropic in a chain or slab
cell). The exact exchange of A is therefore off by two image terms that the Hamiltonian restores:

- the monopole, half the electrons of A times `v_M` (0.253 Ha for the two electrons of one H2 in
  a chain of three cells), a constant (`result.embedding["energy"]["madelung"]`);
- the quadrupole, `c_ab Tr[g r_a (1 - g) r_b]` for each spin, the localization tensor of A's
  occupied space `g` about its center (minimum image on the cell). It is built as an operator on
  the frozen and active orbitals, so it also holds for a correlated active state: one-body
  `c_ab M_ab` (the second moments of the full space), two-body `c_ab D_a D_b` (the dipole matrices),
  and the dipole `d` of the reference determinant as the origin of the dipole fluctuation. Its
  value at the reference determinant is `result.embedding["energy"]["quadrupole"]`.

The environment's exchange is the functional's and has no such term. The offset between the
wavefunction and the Kohn-Sham energy of one H2 cell of an H2 chain (PAW-LCAO, 7 Bohr cross
section) is -0.0346, -0.0229, -0.0176 Ha for 2, 3, 4 cells with the monopole alone and -0.0059,
-0.0057, -0.0057 Ha with both. What
remains is exact against LDA exchange of A, and the transverse images of a narrow cross section.
The quadrupole term is a second-order expansion of the kernel: it needs a cell that holds A
with room around it, and a PAW-LCAO supercell leaves out the intra-sphere second moment of the
partial waves (tens of micro-Hartree for hydrogen).

## Open-shell solvers

The two pi orbitals of an embedded hydroxyl radical are split by the environment (0.026 Ha in the
embedded Fock operator) and give two determinants with the hole in either, which belong to different
irreps of the molecule's mirror plane; a symmetry-adapted run cannot leave its determinant's irrep.
When the occupied and the empty orbital at an open shell's Aufbau boundary lie within 0.05 Ha, the
run is made once per determinant and the lowest final energy is kept; `result.embedding["candidates"]`
lists every candidate's reference energy, final energy and which was selected. In the
water-hydroxyl test this lowers the ADAPT-VQE energy by 2.9 mHa, to the exact ground state of the
active Hamiltonian in the calculation's sector (its alpha and beta electron counts): the 56
determinants of the four active orbitals and three electrons split into blocks of six by the
electron counts and the mirror irrep, and the run from the lower determinant ends at the lowest
eigenvalue of its own block, which is the lowest of the sector. The lowest eigenvalue of the whole
basis is 0.8 mHa lower and lies in the spin-flipped sector (one alpha and two beta electrons):
the embedding potentials were built for the other spin polarization, so the flipped sector is not a
state of this calculation.

## float32

`precision="float32"` runs the localization, the partition, the projector, the restricted
open-shell iteration and the Hamiltonian in float32 (SPADE included, on molecules, supercells and
k meshes) and so does `"mlwf"`; the model is widened once, for the solvers.
The recovery of the whole energy is a few float32 units (1e-6 Hartree on H2 in H2).

## References

Manby, Stella, Goodpaster and Miller, J. Chem. Theory Comput. 8, 2564 (2012); Huzinaga and Cantu,
J. Chem. Phys. 55, 5543 (1971); Pipek and Mezey, J. Chem. Phys. 90, 4916 (1989); Roothaan, Rev.
Mod. Phys. 32, 179 (1960); Claudino and Mayhall, J. Chem. Theory Comput. 15, 1053 (2019);
Marzari and Vanderbilt, Phys. Rev. B 56, 12847 (1997).
