# Memory and scale: what fits, and what a 100-qubit problem can do

A state-vector simulation holds two kinds of objects: the **operators** (the
Hamiltonian and, for ADAPT-VQE, every pool generator) and the **state vectors**.
The operators can be shrunk. The state vectors are exponential in the register,
and no representation removes that. This guide covers both, the classical
preparation that comes before them, and what is left for a register too large to
simulate.

## Operators and the particle-number sector

Two options choose how the operators are held.

* `sector` restricts every operator and state to the particle-number sector, the
  `C(M, n_alpha) C(M, n_beta)` states with the right electron counts, instead of
  all $2^n$. It is `True`, `False`, `None` or `"symmetry"`; `None` (the default) means
  on unless the pool is `"qubit"` (it conserves no particle number), `"spin-orbit"` or
  `"spin-orbit-generalized"` on a collinear model (they conserve the total electron
  count but mix alpha and beta; a spinor model keeps its total-number sector with
  them), or the ansatz is the HVA or `taper=True`.
* `sector="symmetry"` goes one step further and keeps only the determinants of the
  number sector that share the reference's symmetry labels: the $Z_2$ parities of the
  Hamiltonian (found by the same search and noise cut as `taper=True`, which reports
  the terms it drops), the total crystal momentum and the Abelian
  point characters. It shrinks the local state vector and the matrices built on it,
  and spends no qubit. It is refused with `shots > 0`, `ansatz="hva"`,
  `pool="qubit"` and `transfer=True`. What it saves depends on what the Hamiltonian
  shows: measured on the `NAO-AE` `SZ` basis, H2 goes from 4 determinants to 2 and
  water (frozen oxygen 1s) from 225 to 65. No memory
  saving has been measured. [The options reference](#options-reference) has the counts
  and what the restricted basis does not hold.
* `sparse` is `True` or `False` and holds the operators in compressed sparse
  form instead of dense matrices.

`sparse` is a boolean, and `sector` takes the four values above; any other value,
including another string, is refused.

```python
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("LiH")
atoms.center(vacuum=3.0)
atoms.calc = Mandacaru(method="adapt-vqe",
                       basis={"name": "NAO-AE", "size": "SZ"},
                       grid_spacing=0.25,
                       pool="fermionic",
                       sector=True,
                       sparse=True,
                       parallelization={"threads": 2},
                       resources={"memory_limit_bytes": 2 * 1024**3})
atoms.get_potential_energy()
print(f"peak native memory: {atoms.calc.context.memory_peak_bytes / 2**20:.0f} MiB")
```

Two options configure the native context. `parallelization` sets the processors
(here two threads; [Parallel layout](#dft-parallel-layout) for a crystal's `kpts`
level). `resources` sets the memory: `memory_limit_bytes` (32 GiB by default),
`disk_offload_bytes` and `scratch_dir`. The context refuses an allocation that
would exceed the limit, rather than exhausting the machine, and reports its peak
as `calc.context.memory_peak_bytes` and `result.timings["memory_peak_bytes"]`.
Raise the limit for a larger problem. Beyond one process, the k-points of a crystal,
the Cholesky vectors of a molecule and the amplitudes of a state vector can be
split over MPI ranks ([parallel runs](#parallel-runs)).

## The limit no operator form removes

A state vector has $2^n$ complex amplitudes at 16 bytes each, and an adaptive run
holds several at once:

| Qubits | One state vector |
|---|---|
| 28 | 4 GiB |
| 30 | 16 GiB |
| 36 | 1 TiB |
| 100 | $2\times10^{31}$ bytes |

Exact full-register simulation ends near 30 qubits. The particle-number sector
moves the line but does not remove it: 50 spatial orbitals at half filling have
$\binom{50}{25}^2\approx10^{28}$ states.

## What a register that large can do

A register too wide to simulate can still be **optimized on a device**. With
`shots > 0` a run's classical memory is polynomial in the qubit count: no $2^n$
array, no sector-sized vector or matrix, and no local state-vector screening.
VQE measures every energy, and ADAPT-VQE measures its energies and its pool
gradients $\langle\psi|[H, A_k]|\psi\rangle$ from the Pauli strings of those
commutators, grouped into qubit-wise commuting bases
([ADAPT-VQE on a device](#adapt-on-a-device)). The reference energy is the
determinant's, read off the `I`/`Z` strings. The test suite runs a 50-qubit
shot-based ADAPT-VQE and VQE against a device double with every exponential
constructor made to raise.

What it costs on the device is the other question. At 50 qubits the answer is the
measurement wall of [what a hardware measurement costs](measurement_cost.md), not
memory. A smaller active space or a smaller pool shrinks each gradient step.

## The two-electron integrals

The classical preparation has a memory limit of its own, set by the basis size
$M$ rather than by the register. The Coulomb integrals $(ac|bd)$ would need
$M^4$ numbers as a tensor; Mandacaru holds them as **Cholesky factors**,
$(ac|bd)=\sum_r B^r_{ac}B^r_{bd}$. The mean-field
exchange is built from the factors, and the active-space integrals come from them
too, so the full tensor is not formed for a reduced register.

```python
from mandacaru import Mandacaru

calc = Mandacaru(method="adapt-vqe",
                 basis={"name": "PAW-LCAO", "size": "DZP"},
                 active_space={"orbitals": 8, "method": "mp2"},
                 two_body={"method": "cholesky", "tolerance": 1e-6})
```

`two_body={"method": "cholesky", "tolerance": t}` sets the truncation: the
factorization stops once the largest remaining diagonal integral is at or below
`t`, in eV (default `1e-8` eV). The tolerance bounds every integral, not the energy: an energy sums many integrals, so confirm the tolerance on your own
system by tightening it until the energy stops moving. A looser tolerance gives
fewer factors and less memory.

(double-factorized-representation)=
### The double-factorized representation of the active space

By default the Hamiltonian of the active space holds its two-electron tensor over the
$n$ active orbitals (`"representation": "dense"`). A model over real orbitals stores
that tensor packed by its permutation symmetry,
$(pq|rs)=(qp|rs)=(pq|sr)=(rs|pq)=\dots$: about $n^4/8$ real numbers instead of $n^4$
complex ones (440 bytes against 4096 for 4 orbitals, 1848 against 20736 for 6). Complex
Bloch orbitals and spinor models keep all $n^4$ complex numbers. The stored values are
those of the transform, so the Pauli coefficients move only at its round-off (1e-17 Ha)
and the energies agree to 12 digits. The model's `two_body` array is still the dense
`(n, n, n, n)` array, expanded on demand, and Hamiltonian files and checkpoints hold the
Pauli operator, not the tensor. This is the stored size of the tensor, not a lower peak
memory of a run: the Python array, MP2 natural orbitals and the factorized measurement
still expand $n^4$ numbers temporarily. With

```python
two_body={"method": "cholesky", "representation": "double-factorized",
          "truncation": 0.01}
```

it holds instead each Cholesky vector rotated into the $n$ active orbitals and that
vector's eigen decomposition, $L^r = \sum_t \lambda^r_t u^r_t u^{rT}_t$ (at most
$L n^2$ numbers, $L$ the number of vectors), and builds the qubit Hamiltonian from
them one vector at a time, never forming the tensor or the list of its $n^4$ fermion
terms. `truncation` (eV) is required: eigenpairs are dropped, smallest first, while
$2\sum_r \big[(\sum_t|\lambda^r_t|)^2 - (\sum_{t\,\mathrm{kept}}|\lambda^r_t|)^2\big]$
stays at or below it. That quantity bounds the norm of the change of the two-body
operator, so **no energy of the model moves by more than `truncation`**, plus the
roundoff of the Pauli coefficients at or below $10^{-12}$ Ha that the operator drops (as
the dense route drops tensor elements at that level). `0` drops only roundoff, and the Hamiltonian is then the dense one to $10^{-9}$ Ha per Pauli
coefficient. The run log's `two-body integrals` line states the truncation, the
eigenpairs kept and the bound reached, in the log's energy unit.

**Only the Cholesky leaves are truncated.** The sum above runs over the vectors
$r$ of the Cholesky factorization. On a PAW-LCAO molecule the signed one-center
and compensation correction factors are leaves too, but they are kept whole
(apart from the roundoff pairs): the eigenvector basis of those factors depends on
the geometry and is arbitrary inside a degenerate eigenvalue, so a truncation of
their spectra would make the energy of a symmetric molecule depend on the
eigensolver's choice, and its derivative would need the derivative of that
basis, which is singular at the degeneracies. The bound
is unchanged in form (a kept leaf adds nothing to it).

Measured on H₂O (PAW-LCAO DZP, shipped `lda-sr` set, 27 orbitals), the dense
ADAPT-VQE state of 6 active orbitals (MP2 ranked, frozen core automatic) evaluated
under each truncated operator moved from the dense energy by $7\times10^{-5}$,
$1.1\times10^{-3}$ and $1.5\times10^{-3}$ eV at truncations of 0.0027, 0.027 and
0.27 eV, each inside its bound (the state is not re-optimized). Building the qubit
Hamiltonian of 20 of the 27 orbitals (40 qubits) in a fresh process peaked at 86
to 100 MB of maximum resident memory across truncations of 0 to 1 eV (a spread
of about 12 MB is the noise of the machine), against 870 MB for the dense tensor (measured before it was packed). The
number of Pauli terms in that run was 233,001 for the dense route and at every
truncation. A truncation breaks the point-group zeros of a Hamiltonian, so in
general it can raise the number of Pauli terms: the representation lowers memory,
not the measurement count.

At `truncation=0` the two operators agree coefficient by coefficient to
$10^{-12}$ Ha, but the term counts need not be equal. The double factorization
drops two-body strings at or below $10^{-12}$ Ha, while the dense operator keeps
the roundoff strings of the point-group zeros that its integrals leave. Measured
on `NAO-AE` `DZP` (level 0): H$_2$O with 6 active orbitals has 935 (dense) against
779 strings with the Cholesky factors, 1079 against 1071 with `ri-lvl` and 551
against 551 with `ri-v`; LiH with 5 active orbitals has 276 against 276 for all
three. Above 0 the count can rise: at 0.01 eV the same H$_2$O has 1079, 1079 and
1031 strings and LiH 360, 344 and 276.

A double-factorized model has no dense tensor, and what needs one raises
`NotImplementedError` naming the representation: `mp2_natural_orbitals()` and the model's
`two_body`. `measurement_scheme="double-factorized"` needs none: it measures the model's own
leaves ([the measurement guide](#double-factorized-measurement)). Periodic DFT
takes only `"dense"`. The analytic force of a molecule is available on part of
that map, and what is refused is in [the forces guide](#forces-factorized):

- at `truncation=0` the force equals the dense force (at most
  $1.9\times10^{-13}$ Ha/Bohr on H₂, H₄ and water);
- at `truncation > 0` the force is the exact derivative of the truncated operator at
  its fixed kept set, not the force of the dense model at the same state. It matches
  a finite difference that replays the kept set to $1.3\times10^{-7}$ eV/Å on water
  (6 and 8 active orbitals) and $5\times10^{-8}$ eV/Å on H₄, whereas differentiating
  the dense operator at the same state misses by $2.7\times10^{-3}$ to
  $2.5\times10^{-1}$ eV/Å over truncations of 0.0027 to 0.27 eV. These gates ran at
  a Cholesky tolerance of $10^{-12}$ Ha; a looser tolerance leaves an error of the
  order of the tolerance in the force, as it does for the dense route.

**A spinor model.** A molecule on a spin-orbit dataset takes the same representation for its
energy ([quantum methods on a spin-orbit dataset](#spinor-quantum-model)). Each leaf is
projected on the complex spinors, which makes it a complex Hermitian $n \times n$ matrix
($n$ the number of spinors, no spin sum), diagonalized, and truncated the same way; the
bound is a quarter of the spin-free one, $\tfrac12 \sum_l (S_l^2 - R_l^2)$, and the
eigenvalues of a Kramers doublet are dropped together, so the truncated Hamiltonian keeps
time-reversal symmetry. A leaf stores $2n + 1$ real numbers per kept eigenpair against
$2n^4$ for the dense complex tensor. At 16 spinors (HBr, `pbe-fr`) the model has 269 leaves,
239 of them PAW augmentation factors that are kept whole, and holds 120 thousand to 123
thousand real numbers against the dense 131 thousand: **no saving at that size**, and no
peak process memory was measured; the representation is for larger $n$, where $n^4$
outgrows the number of leaves times $n^2$. At a truncation of 0 its ground energy equals the
dense model's to 6e-12 Ha on 16 spinors and 4e-14 Ha with a frozen pair; at truncations of
1e-6 to 1e-2 Ha the change of the exact ground energy (1.8e-11 to 1.5e-5 Ha) stays inside the
bound (4.6e-9 to 9.6e-3 Ha). Its force is the derivative of its truncated energy (the
dense force at a truncation of 0); its `measurement_scheme="double-factorized"`
measures the model's own leaves with complex Givens networks, so the measured operator is the
model's operator, truncation included.

(scalability-force-memory)=
### The force and the four-index tensor

The analytic variational force of a molecule ([forces](#forces-variational)) used
to build the full $M^4$ tensor over the whole basis (`32 M^4` bytes reserved
for its relaxation, so that the 2 GiB run budget was reached near $M = 80$ to
$89$) and to diagonalize an $M^2 \times M^2$ matrix. It no longer does on the
molecular route: it contracts the Cholesky factors, holds its relaxed two-body density as
Coulomb forms and streams them over the grid, so the force adds no stored object
above $O(\mathrm{rank}\,M^2)$. The measured ceiling of the relaxation stage under
a 2 GiB budget moved from $M = 89$ (the old reservation) to $M = 176$, on synthetic
factors filled at 72 percent of the pair count (a worst case, see below), where the
factors alone are 1.3 GB and the relaxation adds 57 MB (the extrapolation is
$M \approx 178$ to $194$). That is the relaxation only: the grid contraction is separate, and it holds no basis or frame
orbital on the grid. For water (27 orbitals, two fresh processes) the peak
memory of an energy run is 36.0 and 36.3 MB and that of an energy-and-force run 44.7
and 44.5 MB, a ratio of 1.24 and 1.23 (it was 3.5 times before the four-index tensor
went, and 1.46 before the grid stage was streamed); with the density-independent terms
prepared once it is 1.26 and 1.25 (the energy half was 34.7 MB then). It meets the 1.3
aimed at: 1.23 to 1.26 across those measurements. What is left on the grid is one array of grid points by basis functions (the action
that the basis-motion term contracts), the compensation fields and the Poisson
solver, none of them an $M^4$ object.

**The factors grow as $M^3$ on real bases.** The 72 percent above is a property of
small bases. On real PAW-LCAO bases (water clusters, ethanol and benzene, up to
$M = 184$) the fraction of the pair count that the factors take falls as $1/M$
(93 percent at $M = 23$, 47 at 69, 28 at 138, 22 at 184 for the default tolerance),
while the rank itself stays between 11 and 20.6 times $M$ from $M = 23$ on (5.3 to
6.0 times $M$ at $10^{-4}$ Ha). The factors therefore cost $M^3$ bytes, not $M^4$.
That rank is a property of the pair space: at equal error the best rank-$R$
approximation needs 0.74 to 1.0 of the Cholesky rank (measured on stand-in shells up
to $M = 54$), so no global auxiliary basis can beat it by more than a few percent at
the default tolerance. An auxiliary basis built from pairs of atoms is a different
scaling that was not measured. The lever is the
tolerance, which stays your option (`two_body={"method": "cholesky", "tolerance": t}`,
default unchanged): a tolerance of $10^{-6}$ Ha (2.72e-5 eV) cuts the factors by 1.8
to 2.1 for $M \geq 46$ at a cost of 0.6 to 2.7 microhartree in the energy and
$1.7\times10^{-5}$ eV/Å in the force of water. Its gain in peak process memory is
smaller than the cut in the factors, because other stages set the peak: none at
$M \leq 69$ (at most 4 percent), 20 to 26 percent at $M = 92$ to 108, none at 138
and 24 percent at 184 (measured through the Python calculator, `grid_spacing` 0.4 Å,
water clusters). A looser tolerance than $10^{-6}$ Ha buys nothing at 184. These were
measured on molecules only; no supercell was measured.

**The PAW augmentation leaves are stored compactly.** A PAW molecule's one-center
and compensation correction factors used to be 51 to 69 dense $M \times M$
matrices per atom, with a second dense copy of the smooth ones for the Kohn–Sham
store. A one-center leaf has rank at most 8 at every $M$ (the atom's projectors), so
it is now an atom frame, shared by all its leaves, plus an $8 \times 8$ core; the smooth leaves are held once.
On a 24-atom water cluster ($M = 184$, analytic shells, Cholesky $10^{-4}$ Ha) the heap
kept after setup fell from 542 to 211 MB and the peak process memory from 947 to 699 MB;
the energies move by at most $3.4\times10^{-13}$ Ha, and the analytic forces of the 13
reference cases by at most $4.9\times10^{-13}$ Ha/Bohr. The Cholesky stage now sets
the peak of the run (460 MB of heap at $M = 184$), and about 135 MB of transient
compensation matrices in the setup remain.

A truncated double-factorized force adds two $\mathrm{rank} \times \mathrm{rank}$
matrices, which at 72 percent rank brings the same budget to about $M = 154$ (computed
from the sizes, not run; real ranks are lower). Double factorization is a memory
saving for the active-space Hamiltonian, not a saving in the $M^4$ cost of the
force.

**The PAW supercell's force** works in blocks of 8 forms in its pair engine, so that
nothing it holds is indexed by the number of forms. That object was about
$68 M^4$ bytes (an estimated ceiling near $M = 76$) and is now 5.4 MB at $M = 75$
whatever the number of forms; the forces agree with the old ones to $1.5\times10^{-16}$
Ha/Bohr and the energies to the bit. The grid stage then holds the frame's grid
functions on the grid a block of grid points at a time from the Bloch samples (they are
never held whole), forms the moving functions a block at a time, and reads the grid
tables and the setup of the energy engine instead of building its own. On a small test
cell (an H₂ chain; the energy half is the integrals built and factored, in a fresh
process, runs interleaved) the supercell force's peak memory is 1.14 times the energy's
at $M = 12$, 1.15 at $M = 16$ and 1.15 at $M = 24$, so the 1.3 of the molecular route is
met at every size run, and the ratio no longer rises with $M$ (it was 1.21, 1.32 and 1.36
before the frame's functions were formed by blocks, 1.44, 1.54 and 1.55 with the force's
own tables, and 1.73 and 1.88 at 12 and 16 before that). Forming the functions again at
every sweep costs time: the force call takes about 6 percent longer on the test cell,
and the part that follows the number of forms 1.14 to 1.20 times as long (a larger
block of forms per pass trades that time for 5 MB of memory). The force still holds the
potentials of 4 forms, one block of the moving functions (about 7 MB at $M = 24$) and the
mesh's crystal (about 4 MB). The process memory of one run varies by up to 10 MB between
fresh processes, so each ratio is a median of several runs. The pair engine's cost
grows about as $M^5$, and nothing was run above $M = 24$.

**The excited-state gradient of Hartree–Fock** (CIS, TDHF; closed shell and `uhf`)
no longer builds an $M^4$ density or an $M^2 \times M^2$ eigenproblem: its relaxed
two-body density is Coulomb forms from eigenproblems of size $M$, about $15 M^3$
bytes (807 MB at $M = 384$ on a synthetic worst case; it was about $18.4 M^4$ bytes,
2 GiB near $M = 104$). Each form costs one Poisson solve in the grid stage, so the
ceiling of that gradient is the number of forms (about 100,000 at $M = 384$), not
bytes. The Kohn–Sham excited-state gradient never built that density. The
force-to-energy peak ratio of an excited-state force, measured in fresh processes on
the gate molecules (the median of nine runs), is 1.15 on H₄ and 1.20 on LiH for
Hartree–Fock and 1.05 and 1.06 for Kohn–Sham (LDA), so the 1.3 aimed at holds on all four;
earlier figures of 1.44 and 1.31 were a sampling artefact of the measurement (the
sampler missed the energy run's short peak), not a property of the code. The remainder
of the Hartree–Fock ratio, 5 to 7 MB, is the grid stage (the compensation fields, the
Poisson solver and one array of grid points by basis functions). The ratio on systems
above $M = 40$ was not measured.

`precision="float32"` stores the sampled orbitals in `float32`; the one-body
matrices, the integral accumulation and the FFT workspaces stay in `float64`.

A reduced register is the usual way to fit a large basis; see
[the active-space guide](active_space.md).
