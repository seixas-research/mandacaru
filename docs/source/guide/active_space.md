# Fitting a large basis on a small register

A basis set buys accuracy with virtual orbitals, and a qubit register pays for
them at two qubits each. `active_space` is where the two currencies are
exchanged: keep a large basis for the shape of the orbitals, and let only a few
of them reach the register.

## The three places an orbital can go

| | what happens to it | who may be one |
|---|---|---|
| **frozen** | replaced by its mean field: a constant energy plus an effective one-body potential on the rest | doubly occupied only |
| **active** | represented by qubits | anything |
| **deleted** | dropped; nothing is folded in | virtual only |

An orbital that is empty in the reference adds nothing to the constant energy or
to the effective potential, so deleting it costs exactly the correlation it
would have carried. Every occupied orbital must be frozen or active; a request
that deletes one is refused, because it would take its electrons with it.

## One option, its keys, and `dlpno-mp2` controls

`active_space` is a dictionary. The keys are listed below (plus the three
`"dlpno-mp2"` controls); any other key is refused.

| key | meaning |
|---|---|
| `"method"` | how orbitals are ranked: `"energy"` (the default), `"mp2"`, `"ri-mp2"` (3-index `RI-V`/`RI-LVL` natural orbitals, `float64` only) or `"dlpno-mp2"` |
| `"orbitals"` | how many orbitals reach the register, by count, by `{"occupied": n, "virtual": m}`, or by an explicit list of indices |
| `"threshold"` | occupation threshold in `(0, 2)`, an explicit `[occ_min, occ_max]` occupation window, or `True` (`1e-3` on `"mp2"`, `[0.02, 1.98]` on `"ri-mp2"`) |
| `"occ_min"`, `"occ_max"` | explicit lower and upper natural-orbital occupation bounds in `(0, 2)` (default `0.02` and `1.98` when either is set) |
| `"max_active_orbitals"`, `"max_qubits"` | qubit-budget mode: select up to `max_active_orbitals` (`max_qubits // 2`) natural orbitals ranked by `"ranking"`, keeping open-shell SOMOs and particle parity |
| `"ranking"` | qubit-budget ranking metric: `"occupation"` ($\min(n_p, 2 - n_p)$, default) or `"entropy"` (single-orbital occupation entropy) |
| `"frozen"` | the frozen core: `"auto"` (element-based, skipping ghost atoms), a list of orbital indices, or a count |
| `"symmetry"` | keep degenerate orbital sets whole (closed shell only); `adapt-vqe` also drops the pool operators the point group forbids ([below](#active-space-pool-pruning)). On a spin-orbit reference it selects nothing and labels the spinors by the double group ([below](#spinor-active-space-symmetry)) |
| `"correlating_pairs"` | `True` keeps the correlating partner of every active doubly occupied orbital active (not with `"symmetry"`) |

`"symmetry"` finds the sets from the operations of the molecule's point group at a
tolerance of 0.02 bohr, not the 1e-4 bohr of the `point_group` line of the run log. A
geometry relaxed only to the accuracy of its forces keeps its degenerate multiplets whole
(an ammonia with one hydrogen 1.3e-3 Angstrom out of place is `Cs` by the label and `C3v`
here, and its `e` pair stays one set). The run log's `orbital_symmetry_group` line names
the group that was used ([the run log](#run-log-symmetry)). A linear molecule's
continuous group is sampled by `2 (2 l + 1)` operations (`C*v`) or `4 (2 l + 1)` (`D*h`),
`l` being the largest angular momentum of the basis, so a shell up to that `l` is mixed
by the sample.

With `"symmetry"` on, the run log also reports which irrep each active orbital carries,
in an `orbital_irreps` line of the `[ACTIVE SPACE]` block ([the run log](#run-log-orbital-irreps)).
The irreps are those of the best Abelian subgroup of the molecule's point group (one of
`D2h`, `C2v`, `D2`, `C2h`, `Cs`, `Ci`, `C2` or `C1`), because a
degenerate multiplet is not an eigenvector of a non-Abelian group's elements; an orbital
that is not an eigenvector of the subgroup's generators prints as `<d>-fold (...)` with
its multiplet's dimension and characters instead of an irrep, and a molecule whose
operations are not a group at 0.02 bohr prints `unavailable (...)`. The selection runs
first and does not read the labels; the pool pruning below does. Only the active
orbitals are counted in the line.

(active-space-pool-pruning)=
**The point group prunes the pool.** With `"symmetry"` on, a ground-state `adapt-vqe`
run drops every operator of its pool whose irrep product is not totally symmetric. Such
an operator has an exactly zero gradient at a determinant, so the run keeps its path and
its energy and measures fewer gradients. On water in the `NAO` `SZ` basis (frozen
oxygen 1s, six active orbitals, fermionic pool with singles) the pool goes from 92
operators to 30, 62 of them dropped by the point-group generators C2 and sigma_xz.
`pool_size` in the run log counts the pruned pool, and
`[OPTIMIZATION SETUP]` gains a `pool_point_group` line with the count and the generators
([the run log](#run-log-pool-point-group)). There is no option for it: `"symmetry"` is
the request. The `singlet` pool is pruned the same way: a label such as
`SD(i,j->a,b)` lists the spatial orbitals of one excitation, so its irrep product is read
whole.

- **Kept whole, with the reason on the `pool_point_group` line.** A method that looks
  for more than the lowest state keeps the whole pool, because a pruned pool stays in
  the reference's irrep and would report another state in place of a lower one: `vqe`
  (whose `energy_levels()` deflates the problem the run built) and the four `subspace-*`
  methods. So do `vasqa` and `valsqa`, the learned-proposal methods: their trained model
  reads the whole pool, so a pruned pool would hand it inputs it was not built on.
- **Nothing is pruned, and the line says why,** when any active orbital has no irrep
  (an arbitrary rotation inside a degenerate multiplet), when the irreps are
  unavailable, when no generator of the group separates the orbitals, or when the
  integrals break a generator. The pruning is never partial.
- **A spin-orbit (spinor) molecule** is pruned by its double group, under the limits
  of [the spinor section](#spinor-active-space-symmetry): an odd electron count, or any
  spinor without a label, prunes nothing, and the line says why.
- **Unchanged:** a crystal, whose pool is pruned by its crystal momentum and point symmetry
  as before.
- **`"symmetry": False`** selects the orbitals without the point group and reaches
  every irrep.

Additional keys belong to `"method": "dlpno-mp2"` alone; with another method each
raises `ValueError` ("applies to the dlpno-mp2 method only"):

| key | meaning | default |
|---|---|---|
| `"pno_cutoff"` (`"t_cut_pno"`) | pair-natural-orbital occupation cutoff $T_{\text{CutPNO}}$, finite and $\ge 0$ | `1e-8` |
| `"pair_cutoff"` (`"t_cut_pairs"`) | distant-pair energy prescreening cutoff $T_{\text{CutPairs}}$ (Ha), finite and $\ge 0$ | `0.0` |
| `"doi_cutoff"` (`"t_cut_do"`) | differential-overlap PAO domain cutoff $T_{\text{CutDO}}$, finite and $\ge 0$ | `1e-2` |
| `"localization"` | occupied orbital localizer: `"boys"` or `"pipek-mezey"` | `"boys"` |
| `"semicanonical"` | skip coupled $F_{ij}$ sweeps (`SC-DLPNO-MP2`) for fast active-space screening | `False` |
| `"full_domains"` | `True` takes full pair domains instead of partial PAO domains | `False` |
| `"amplitude_tolerance"` | coupled amplitude iteration residual tolerance, finite and $> 0$ | `1e-8` |

On `float64` `NAO` references with `RI-V`/`RI-LVL` (or with `pair_cutoff > 0`,
`semicanonical=True`, or `localization="pipek-mezey"`), `dlpno-mp2` evaluates local
pair exchange integrals directly from 3-index `RI-LVL` / `RI-V` factors in parallel
without constructing a dense four-index tensor. The defaults give the energies this
option always gave, and decide whether a force exists ([below](#active-space-dlpno-force)).

Omitting `active_space` keeps every orbital.

The space is chosen where the Hamiltonian is built, from a geometry, or among the
orbitals of a supplied model: `native_model=` with `active_space={"frozen": ..., "orbitals": ...}`
(counts or index lists, as for a geometry) restricts the model to those of its own orbitals and
folds the frozen core into its one-body part and its constant; the model given is not changed.
A selection that reads a reference (`method="mp2"`, `threshold`, `correlating_pairs`,
`frozen="auto"`) needs a geometry and raises for a model. A cached qubit Hamiltonian
(`load_hamiltonian=`) and a supplied operator (`hamiltonian=`) hold terms, not orbital
integrals, so `active_space` beside either raises `ValueError`: save one cache per space
instead. `calc.set(active_space=...)` applies the new space and resets the results, as
ASE's `set` does, and a refused value leaves the calculator as it was.

```python
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("LiH")
atoms.center(vacuum=3.0)
for spec in (None,
             {"frozen": "auto"},
             {"frozen": "auto", "method": "mp2", "orbitals": 2}):
    atoms.calc = Mandacaru(method="adapt-vqe", basis={"name": "NAO", "size": "SZ"},
                           grid_spacing=0.25, active_space=spec)
    energy = atoms.get_potential_energy()
    print(spec, atoms.calc.n_qubits, "qubits", f"{energy:.6f} eV")
```

`"frozen": "auto"` freezes one orbital per atom from lithium to neon, five from
sodium to argon, and so on. With a PAW-LCAO basis it freezes nothing: a
valence-only basis has no core left to freeze, and the virtual orbitals are what
fits the register.

## Choosing the orbitals

`"orbitals"` and `"threshold"` answer different questions. A count fixes the
width of the register; a threshold fixes the criterion and lets the width
follow. Given both, the threshold decides which virtual orbitals earn a place
and the count caps how many.

* **A count.** `12` keeps the first twelve non-frozen orbitals in the order the
  method gives. `{"occupied": 3, "virtual": 9}` keeps three doubly occupied and
  nine virtual orbitals, freezing the rest of the occupied space. An index list
  names the orbitals exactly and needs `"method": "energy"`.
* **A threshold.** It needs an MP2 ranking, so it is refused with
  `"method": "energy"`. It must lie between 0 and 2. A virtual natural
  occupation is the small charge that correlation promotes into the orbital,
  of order `1e-2` at the very most, so a threshold such as `0.02` can sit above
  the whole spectrum. Choose it from `selection_occupations` (below), not by
  guess. With a threshold, a doubly occupied orbital whose natural occupation
  is within the threshold of 2 is frozen.

The ranking methods differ in what they cost and what they ask:

`"energy"`
: Canonical order, lowest orbital energy first. Free, and valid for open
  shells. Orbital energy is a poor proxy for correlation importance in a basis
  with diffuse or polarization functions. With the `diffuse` option of a
  PAW-LCAO basis ([diffuse functions](#paw-lcao-diffuse)) the diffuse functions
  make the lowest virtual orbitals, so an energy ranking that keeps fewer virtual
  orbitals than the basis has raises `ValueError`: rank by `"mp2"`, or keep
  every virtual orbital.

`"mp2"`
: The frozen natural orbitals: the eigenvectors of the second-order density's
  virtual block, which rotate the virtual space so a few orbitals gather the
  correlation that canonical ordering spreads thinly. It needs a Hartree-Fock
  reference and real orbitals. An open shell (`uhf`) takes open-shell MP2:
  - **Reference:** the determinant the open-shell model is built for, which
    places the alpha and beta electrons in the lowest UHF natural orbitals.
  - **Partition:** each spin has its own Fock operator, made semicanonical in
    its occupied and virtual spaces. Singles survive as well as doubles
    (Knowles, Andrews, Amos, Handy and Pople, Chem. Phys. Lett. 186, 130
    (1991)).
  - **What is ranked:** only the orbitals empty in both spins; the singly
    occupied ones are never deleted.

`"ri-mp2"`
: Three-index `RI-V` / `RI-LVL` MP2 natural orbitals (`float64` only, without
  forming the full four-index tensor), supporting both closed-shell
  (`RI-MP2-NO` on `rhf`/`rks`) and open-shell spin-averaged natural orbitals
  (`RI-MP2-UNO` on `uhf`/`uks`). Supports occupation-window selection
  (`threshold=[occ_min, occ_max]` or `occ_min`/`occ_max`) and qubit-budget
  selection (`max_active_orbitals` / `max_qubits` with `ranking="occupation"`
  or `"entropy"`), feeds directly into `vqe`, `adapt-vqe`, `vasqa`, and
  `valsqa`, and composes inside PBET via `embedding={"active_space": ...}` or
  `ActiveSpaceSelector(...).for_embedding(...)`.

`"dlpno-mp2"`
: The same natural orbitals from local MP2 (Boys localization, projected
  atomic orbital domains, pair natural orbitals), without forming the full
  four-index tensor. Supports both closed-shell (`rhf`, `dft`) and open-shell
  (`uhf`) references. Its three keys above set how closely its natural orbitals
  follow canonical MP2 ([below](#active-space-dlpno-force)).

The frozen orbitals are always the lowest-energy occupied ones; the ranking
method only decides the virtual space (and rotates the active doubly occupied
orbitals among themselves, which leaves the reference determinant and its
energy unchanged).

(active-space-dlpno-force)=
**The force of a `dlpno-mp2` space.** The analytic force of a `dlpno-mp2` active
space works on both closed-shell and unrestricted Hartree-Fock references at
force-grade settings (`"pno_cutoff": 0`, `"full_domains": True`,
`"amplitude_tolerance"` at most `1e-12`) as well as production settings
(`"frozen"` core, partial domains, `"pno_cutoff" > 0`), refusing only when a
PNO truncation cuts inside a nearly degenerate PNO block (relative gap below
`1e-8`) or when an active-space cut falls inside a nearly degenerate
natural-orbital block ([the force guide](#forces-dlpno)).

(correlating-pairs)=
## Correlating pairs

`"correlating_pairs": True` keeps each active doubly occupied orbital together
with the virtual orbital that correlates it. The pairs are the one-to-one
assignment of maximum total weight `|⟨ii|aa⟩| / (F_aa − F_ii)`. This weight is
the first-order amplitude of the pair excitation `i² → a²`: an exchange integral
that is large when the two orbitals share a region with a node between them,
divided by the energy the excitation costs. The behavior depends on how the
orbitals are chosen:

- **A count, or `{"occupied": n, "virtual": m}`:** the partners of the active
  occupied orbitals enter first, then the other virtuals in rank order. The
  partner of an occupied orbital that the count froze stays out. A count too
  small for the required partners raises `ValueError`.
- **An explicit list:** checked, never changed. A list that leaves out a
  partner raises `ValueError`.
- **A threshold alone:** the partners enter with every virtual above the
  threshold.

The requested frozen core is never paired. `"correlating_pairs"` together with
`"symmetry"` raises `NotImplementedError`.

(degenerate-orbitals)=
## Degenerate orbitals

Inside a cluster of exactly degenerate orbitals the SCF fixes nothing: any
orthogonal rotation of the cluster is as good an answer as the one the
eigensolver returned, and which one it returns changes with the round-off of the
matrix. The mean-field energy does not care. A truncated ansatz (a short
operator sequence, an active space that cuts the cluster) does, so its energy
used to jump between nearly identical geometries of a linear or otherwise
symmetric molecule, and a transfer of the ansatz between them could be refused.

For the methods that truncate (`vqe`, `adapt-vqe`, the `subspace-*` methods and
the search methods) on a molecule, the orbitals are now put in a fixed frame
before anything reads them:

* **Clusters.** Orbitals whose labels lie within 1e-8 of the cluster's lowest
  (the orbital energy, in Hartree, for the restricted canonical orbitals; the
  natural occupation for the unrestricted natural orbitals and for the MP2
  natural-orbital rotation) form a cluster. A cluster never crosses the line
  between occupied and empty orbitals (for an unrestricted reference, between
  doubly occupied, singly occupied and empty natural orbitals). Each cluster is
  put in a fixed lab-frame orientation: the orbitals are the eigenvectors of
  fixed lab-frame moments about the nuclear charge centroid (a quadrupole with
  distinct axis weights, then the off-diagonal quadrupole and two cubic moments
  for whatever is still degenerate), ordered by eigenvalue.
* **Signs.** Every orbital has a fixed sign, set by a fixed linear functional of
  the orbital function itself.
* **Where.** The restricted canonical orbitals (`rhf`), the unrestricted natural
  orbitals (`uhf`) and the rotation to the MP2 natural orbitals (the virtual
  ones and the active doubly occupied ones).

The energy of a truncated ansatz is then a function of the geometry, and the
transfer of an ansatz from one geometry to the next is no longer refused because
the orbitals of a cluster came back rotated; a step that keeps the cluster degenerate (an axial step of a linear
molecule) keeps the frame, the energy and the handover continuous. An active
space that cuts a cluster (a count, a list of indices or `"frozen"` that ends
inside it) keeps the same member of it every time: the one the frame puts at that
position. Mean-field energies and forces are unchanged; only the orbitals the
ansatz is built on are fixed.

What stays arbitrary, because the frame does not cover it (on a restricted or
unrestricted reference, an active space that splits an exactly degenerate group of
such orbitals is guarded, below):

* a cluster of more than two spinors of a molecular `ghf` reference (an atom, a cubic
  molecule): a Kramers pair has a deterministic frame
  ([below](#spinor-active-space)), a larger group does not (a PAW-LCAO supercell splits its
  larger groups with lattice-periodic operators, see [crystals](bloch.md));
* a fractional or non-aufbau occupation, which is not a single determinant;
* a cluster that no lab-frame moment resolves, which does not stay arbitrary but
  raises: the Hamiltonian or the active space is refused, since a truncated
  ansatz on it would depend on the eigensolver's round-off. The same holds for
  an orbital to which none of the fixed functionals gives a sign.

**An active space that splits a group the frame does not fix.** On a supercell
of a crystal exactly degenerate orbitals are generic (the `+-k` pairs of a
k-point mesh), and there nothing fixes which members of a group the SCF returned.
Where the frame does not cover a restricted or unrestricted reference, the
partition of the orbitals into frozen, active and deleted is checked against the
exactly degenerate groups (labels within 1e-8), and a partition that splits a
group is guarded:

* the energy run still works, and its run log carries a `warning` line in the
  `[ACTIVE SPACE]` block naming each split group and the orbitals of it that are
  frozen, active and deleted ([the run log](../reference/run_log.md)): the energy
  depends on the eigensolver's choice among the members;
* the force is refused with `NotImplementedError`, because a finite difference
  of such an energy is not a derivative ([crystals](bloch.md)); an analytic
  variational force on a molecule whose reference the frame does not cover is
  refused the same way.

The remedy is an active space that keeps each group whole: choose the counts
or indices so that the cut falls between groups. A molecule on a restricted or unrestricted aufbau reference keeps the
deterministic cut described above and is never refused for an exactly degenerate
group. (A force is refused where the cut of an MP2 selection falls inside a block that is
only nearly degenerate, with occupations $10^{-8}$ to $10^{-5}$ apart:
[the cut](#forces-near-cut).) The check
compares the partition with the groups; it does not test whether a truncated
ansatz keeps a kept-whole group's symmetry.

The analytic force of a truncated ansatz has one known limitation on an
unrestricted reference ([the forces guide](#forces-variational)).

## Reading the selection back

The reduced Hamiltonian is explicit on the result. It carries the selector's
bookkeeping:

```python
model = atoms.calc.result.hamiltonian
model.n_spatial_orbitals          # active spatial orbitals
model.frozen_indices              # the frozen core
model.mp2_correlation_energy      # untruncated, Hartree (None for "energy")
model.selection_occupations       # the spectrum the cut was made on
model.orbital_rotation            # the rotation applied to the canonical orbitals
model.orbital_irreps              # the point-group irreps of the source orbitals (None without "symmetry")
```

The correlation energy is the untruncated one on purpose: it is what the
truncation is measured against. Deleting a virtual orbital removes variational
freedom, so the exact energy of a truncated space lies above the untruncated
one and falls as orbitals return. A truncated ADAPT-VQE run can still come out
a few meV below an untruncated one, when the solver's own residual on the
larger space exceeds the truncation error. Compare truncations by exact
diagonalization, or with a tolerance tight enough that the solver is not the
largest error.

The two-electron tensor of a real-orbital model is stored packed by its permutation
symmetry, about `n^4 / 8` real numbers instead of `n^4` (4 orbitals take 440 bytes
against 4096); complex Bloch orbitals and spinor models keep the dense tensor. The
`two_body` array of the model is still the dense `(n, n, n, n)` array, expanded on
demand, and the Pauli coefficients move only at the transform's round-off (1e-17 Ha);
this is the stored size of the tensor, not a lower peak memory of the run
([the scalability guide](scalability.md)).

With `"symmetry": True` a molecule's tensor is stored once more reduced: an element
`<pq|rs>` of real orbitals is nonzero only when the point-group irreps of its four orbitals
multiply to the totally symmetric one, so the tensor keeps one packed block per irrep of an
orbital pair and reads the other elements as zero (85 of 231 numbers for the six active
orbitals of water in `C2v`, 1444 of 9316 for the 16 orbitals of a linear H4 chain in `D2h`).
Every stored number is the number of the unblocked tensor, bit for bit. It is done only when
the point group's operations are unitary on the orbitals to 1e-8 and the left-out elements,
all of them when there are few and a sample otherwise, are measured below 1e-8 Ha; a molecule
turned off the grid axes, an orbital with no irrep or a packed integral table keep the whole
packed tensor, and the `two_body_blocks` line of the
[run log](#run-log-two-body-blocks) says which and why.

Densities, cube files and natural orbitals work with a truncated space: frozen
occupied orbitals are included, deleted virtual ones are not, and the electron
count is exact. Variational forces of `vqe` and `adapt-vqe` include the response
of the active-space selection.

(spinor-active-space)=
## A spin-orbit (`ghf`) reference: Kramers pairs

A spin-orbit molecule has no spatial orbitals to select: its one-particle states
are spinors. The unit of selection is the pair of consecutive reference spinors
`(2k, 2k + 1)`, a Kramers doublet when the reference is time-reversal
symmetric, and the keys keep their meaning with pairs for orbitals: `frozen` is
a count, a list of pair indices or `"auto"` (the element-based core, counted in
pairs), `orbitals` a count, a list of pair indices or
`{"occupied": n, "virtual": n}`. A frozen pair is fully occupied; the half-filled
pair of an odd electron count is active. The model has `2 x` the active pairs
spinors and the reference determinant keeps its layout, so the spin-orbit pool
and the default settings of a spinor model apply unchanged.

```python
Mandacaru(method="adapt-vqe",
          basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"},
          active_space={"frozen": 1, "orbitals": 4})
```

Kramers-paired `method="mp2"` natural-orbital selection (with `threshold=`, `orbitals=`,
and `frozen=`) and double-factorized kept-set replay (`SpinorFactorized`) are supported
alongside `method="energy"`. `dlpno-mp2` and `correlating_pairs` raise
`NotImplementedError`. `method="mp2"` and `method="dlpno-mp2"` also support closed-shell
Kohn-Sham (`dft`) references. `symmetry` is accepted with `method="energy"` and selects nothing
([below](#spinor-active-space-symmetry)). The double-factorized two-body
representation (`two_body`) is available: the leaves of the Cholesky factors are
projected on the complex spinors (each a complex Hermitian matrix), diagonalized,
and truncated as for a spin-free model, with the eigenvalues of a Kramers doublet
dropped together; the frozen core is folded in from the whole leaves. Its energy
equals the dense model's at a truncation of 0 (to the 1e-12 Hartree cutoff of the
Pauli coefficients, a few 1e-12 Ha on 16 spinors) and stays inside its error bound,
`(1/2) sum_l (S_l^2 - R_l^2)` over the leaves. A force on it is the derivative of its
truncated energy, the derivative of the dropped leaf pairs included (the dense force at a
truncation of 0). `measurement_scheme="double-factorized"`
on a spinor model measures with complex Givens networks: from the tensor's own
factorization when the two-body representation is dense, and from the model's own leaves
(its operator, truncation included) when it is double-factorized; the memory of the
representation is in [the scalability guide](scalability.md).
A partition that cuts an exactly degenerate group of spinors (levels within
1e-8 Ha, more than one pair) raises `NotImplementedError` naming the group:
choose the counts or indices so that the cut falls between groups.

Inside a Kramers pair the frame is deterministic: the SCF puts the two spinors
in the eigenvector of the spin projection on a fixed generic axis with the larger
eigenvalue first (its phase fixed by a fixed vector of the orthonormal basis) and
its time reversal second, whatever the eigensolver returned. A truncated ansatz on a
pair is then a function of the geometry. A pair that the axis does not resolve
(no spin along it) stays as the SCF returned it.

(spinor-active-space-symmetry)=
### The double group labels the spinors

`"symmetry": True` on a spinor reference labels each active spinor with a character of the
molecule's double group, and `adapt-vqe` prunes its pool by those labels as it does for a
spin-free molecule ([the pool pruning](#active-space-pool-pruning)). It selects nothing: the
pairs are still chosen by orbital energy. The labels are read in a rotated frame: each
exactly degenerate cluster of spinors (occupied and empty apart) is turned into eigenvectors
of the subgroup's generators, which leaves the reference determinant and every exact energy
unchanged. Without the key the frame is the reference's own.

Only an Abelian subgroup of the double group labels spinors:

- **Which subgroups.** One half turn or one mirror, with the inversion when the molecule has
  it: `C2`, `Cs`, `Ci` or `C2h`. The lifts of two perpendicular half turns or mirrors
  anticommute, so in `C2v`, `D2` and `D2h` the spinor irreps are two-dimensional and give no
  one-dimensional label; the subgroup takes the first half turn (else mirror) of the point
  group in the canonical order, which for a linear molecule is the bond axis. A molecule with
  none of the three (`C1`) has no labels.
- **Characters.** A spinor carries `+i` or `-i` under a lifted half turn or mirror, `+1` or
  `-1` under the inversion, and `exp(+i pi/4)` or `exp(-i pi/4)` under a quarter turn
  (the fourfold axis of a crystal). The two spinors of a Kramers pair carry opposite
  characters. Only the unitary subgroup is used: time reversal is not a pruning symmetry.
- **The names.** `1E1/2` and `2E1/2` (with `g` or `u` appended when the subgroup holds the
  inversion; `E1/2g` and `E1/2u` for `Ci`), and the subgroup reads `C2 double group`, `Cs
  double group`, and so on ([the run log](#run-log-orbital-irreps)).

On HBr (`pbe-fr`, six active spinors) the six spinors split into three of `1E1/2` and
three of `2E1/2`, and the pool prunes as follows. Every dropped operator has a zero
gradient at the reference, and the energy is unchanged.

| pool | operators built | operators kept |
|---|---|---|
| `spin-orbit` | 28 | 16 |
| `spin-orbit-generalized` (the `adapt-vqe` default) | 120 | 66 |

The pruning is all or nothing, as for a spin-free molecule, and only `adapt-vqe` prunes
(`vqe`, the `subspace-*` methods, `vasqa` and `valsqa` keep the whole pool and say why). An
odd electron count prunes nothing: the half-filled Kramers pair is a cluster of an occupied
and an empty spinor, which is not turned, so its spinors have no label. So does any other
unlabeled spinor, and the `pool_point_group` line gives the reason.

A spinor crystal takes the same key on any mesh. With `crystal_orbitals="k-space"` the labels
need the dense two-body representation; a double-factorized spinor model raises
`NotImplementedError` naming the reason. Every Bloch spinor keeps the crystal momentum it was
taken at: a degenerate cluster is turned one momentum at a time, with the lifted operations that
send every momentum of the mesh to itself (the translations and the point operations that do not
take `k` to `-k`), so the characters are those of that group of operations (a subgroup of the
little group of each `k`) in its double group and the
pool is pruned by the momentum and by those characters. The inversion and the mirrors across the
chain, which swap `+k` and `-k`, carry no label. On an HCl crystal at Gamma (generators C2 and
C4) the `spin-orbit` pool goes from 88 to 32 operators and the `spin-orbit-generalized` pool from
1350 to 340. On a three-cell HCl chain (a `3 x 1 x 1` mesh, eight active spinors) the
`spin-orbit` pool goes from 54 operators to 18 by the momentum and to 10 by the momentum and the
characters, and the pruned pool reaches the energy of the whole pool.

What a model with labels does not offer:

- **No analytic force.** Its spinors sit in a frame that is not the reference's, and the
  spinor force pairs the two, so `get_forces()` of a `vqe` or `adapt-vqe` run built with
  `"symmetry": True` raises `NotImplementedError`. Build the model without `symmetry` for
  forces ([the spinor force](#forces-variational-spinor)).
- **No density in the reference's orbitals.** The density of a state of such a model, lifted
  in the reference's orbitals, raises `NotImplementedError` for the same reason (so does the
  labeled Bloch model of a spinor crystal).
- **No irrep blocking of excited states.** The roots of a spinor reference carry no labels
  yet ([the irreps of the roots](#excited-states-irreps)).
- **Double-factorized spinor models** are not labeled (a molecule skips the labels and keeps
  its whole pool, naming the cause).
