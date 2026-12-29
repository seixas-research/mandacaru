# VASQA: Searching the Ansatz with a Markov Chain

ADAPT-VQE builds its ansatz greedily: each step appends the pool operator with
the largest energy gradient, and an operator once chosen stays.
`method="vasqa"` (VASQA, the Variational Adaptive Stochastic Quantum
Algorithm) treats the operator *sequence* itself as the thing to search. A
Markov chain proposes changes to the sequence, VQE relaxes the angles of each
proposal, and a Metropolis-Hastings test decides whether the chain moves there.
An early choice can therefore be undone.

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
atoms.center(vacuum=2.5)
atoms.calc = Mandacaru(method="vasqa",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.20,
                       pool="qeb",
                       max_steps=40,
                       max_length=10,
                       temperature={"initial": 0.1, "final": 1e-3},
                       length_penalty=1e-3,
                       seed=1234)
energy = atoms.get_potential_energy()

result = atoms.calc.result
print(result.operators)            # the lowest-cost operator sequence
print(result.acceptance_by_move)   # {"insert": (accepted, proposed), ...}
```

The pool is any of those ADAPT-VQE uses: `"fermionic"`, `"singlet"`, `"qubit"`, `"qeb"`,
`"ceo"`, `"ceo-ovp"`, `"spin-orbit"` or `"spin-orbit-generalized"` (on a spin-orbit dataset `"spin-orbit"` is the default and
`"fermionic"`, `"singlet"`, `"qeb"`, `"ceo"` and `"ceo-ovp"` raise; [quantum methods on a spin-orbit dataset](#spinor-quantum-model)). The problem setup (basis, grid, mapping,
active space, sector, `sparse`) is shared with ADAPT-VQE. The search uses local
state vectors by default and starts from the empty sequence: `min_length` must
be `0`. With `shots > 0` or a non-default `device` the energies and the pool
screens are measured on the device ([what a step costs
there](#vasqa-device-cost)); `transfer=True` and the subspace forms need the
local state vector. A chain resumes from a checkpoint: `checkpoint=` writes the
state of the chain when it ends, and `resume=` continues it ([checkpoints and
resuming](../guide/checkpoints_qpe.md)).

## One step of the chain

An **architecture** is an ordered tuple of pool operators $C=(\mu_1,\dots,\mu_L)$,
with the state
$|\psi(C,\boldsymbol\theta)\rangle=\prod_k e^{\theta_k A_{\mu_k}}|\mathrm{HF}\rangle$.
The first operator acts first. Each operator in the sequence has its own angle,
and the same operator may appear more than once. The chain starts from the empty
architecture, which is the reference itself.

Each step draws one of three moves:

| Move | What changes | Angles of the new sequence |
|---|---|---|
| `insert` | an operator enters at one of the $L+1$ slots | old angles; the new one is $0$ |
| `delete` | one occurrence leaves | old angles minus the deleted one |
| `replace` | one occurrence becomes a different operator | old angles; the replaced one is $0$ (or the replaced angle, with `replace_start="inherit"`) |

A zero-angle insertion leaves the state exactly unchanged, since $e^{0\cdot A}=I$.
`move_weights` is a dictionary over these three names; **a move you do not name
gets weight 0**, and the default (`None`) weights all three equally. The move is
picked among those possible at the current length: no `delete` at length zero and
no `insert` at `max_length`.

### Which position: importance

Every move that touches a position draws it by **importance**, and the
importance of an operator is its position. The first operator acts first on the
reference and is the most important; the last is the least. In a sequence of
length $L$ the operator at position $i = 1, \dots, L$ has

```{math}
I_i(L) = \frac{L - i + 1}{L},
```

which is $1$ at the first position and $1/L$ at the last. A deletion or a
replacement removes the operator at position $i$ with probability

```{math}
r_i(L) = \frac{\exp\!\left(-I_i(L)/\tau_p\right)}
              {\displaystyle\sum_{j=1}^{L} \exp\!\left(-I_j(L)/\tau_p\right)},
```

where $\tau_p$ is `position_temperature` (dimensionless, positive and finite;
default 0.5). A less important operator is therefore more likely to be removed
or replaced, and an early one is kept. A small $\tau_p$ concentrates the draw on
the tail of the sequence and a large one approaches the uniform draw. The ratio
of the last weight to the first is $\exp\!\left[(1 - 1/L)/\tau_p\right]$: at
large $L$ about 7.4 for $\tau_p = 0.5$, 55 for 0.25 and 2.7 for 1.0. Every
weight is strictly positive, so every move has a reverse.

An insertion draws its slot $s = 1, \dots, L+1$ from the same law. The new
operator becomes position $s$ of a sequence of length $L + 1$, so its weight is
that position's removal weight in the longer sequence:

```{math}
a_s(L) = r_s(L + 1).
```

New operators therefore enter preferably near the end of the sequence, and a
slot in front of the first operator is the least likely.

The weights are a function of $(i, L, \tau_p)$ alone, not of the state. An
insertion at slot $s$ and the deletion at position $s$ that undoes it carry the
same factor, $a_s(L) = r_s(L+1)$, so it cancels in the Metropolis-Hastings ratio
below; a replacement uses $r_i(L)$ in both directions and cancels too. Only the
move masses and the operator softmax of the next subsection stay in the ratio,
and the forward and reverse proposal probabilities are exact. When an operator
already sits next to a copy of itself, the slots that give the same sequence are
summed, as the ratio below says.

Nothing is measured to weigh a position. The position weights cost no gradient
evaluation, on a state vector or on a device, and a step needs no circuits for
the importance of the operators already in the sequence. The one measurement that
remains in a proposal is the pool-gradient screen behind the operator softmax
([what it costs on a device](#vasqa-device-cost)).

Two things refine this:

* **VALSQA.** A trained VALSQA model with a delete head (and only a ready one)
  draws the removal position itself, from the state, in place of $r_i(L)$; every
  other VALSQA chain uses the positional weights above ([the VALSQA
  tutorial](valsqa.md)). The reverse of an insertion then needs the learned
  weights of the proposed state, so a chain with a ready delete head evaluates
  them before the acceptance test.
* **`early_reject`.** `early_reject=True` skips the reverse screen of a delete
  or replace proposal, and the reverse learned weights of an insertion or a
  replacement when a ready delete head is active, once the proposal is already rejected against the
  transition bound. For an insertion under positional weights the reverse
  probability is free, so the option changes nothing there.

`screen_insertions` draws its slots from $a_s(L)$ too, so there is one slot law.

### Which operator: a softmax of the gradient

The new operator of an `insert` or a `replace` is drawn from a softmax of the
pool gradients at the current state (`proposal="gradient"`, the default),

```{math}
P(\mu) = \frac{\exp\!\left(\dfrac{|g_\mu|}{\tau\, g_{\max}}\right)}
               {\displaystyle\sum_{\nu=1}^{M}
                \exp\!\left(\dfrac{|g_\nu|}{\tau\, g_{\max}}\right)},
\qquad g_\mu = 2\,\mathrm{Re}\langle H\psi|A_\mu\psi\rangle,
\quad g_{\max} = \max_\nu |g_\nu| ,
```

where $\tau$ is `proposal_temperature` (default 0.1), relative to the largest
gradient. It is the temperature of this operator draw only: positions have their
own, `position_temperature`. A small $\tau$ approaches ADAPT's greedy choice, a
large one the uniform draw, and every operator keeps a positive probability. `proposal="uniform"`
draws every operator with probability $1/M$. Most pool operators have zero
gradient at a given state (at the Hartree-Fock reference every single excitation
does, by Brillouin's theorem), and an operator inserted at zero angle there starts
at a stationary point and occupies the ansatz without lowering the energy; the
uniform draw proposes those most of the time.

The proposed sequence is relaxed with the configured `optimizer`, starting from
those angles, which gives $\widehat E(C')$. Its cost is $F(C) = \widehat E(C) +
\lambda_L L$, with $\lambda_L$ = `length_penalty`. The proposal is accepted with
probability

```{math}
\alpha = \min\left\{1,\;
  e^{-\beta\,[F(C')-F(C)]}\,\frac{q(C\mid C')}{q(C'\mid C)}\right\},
\qquad \beta = 1/T ,
```

where $q(C'\mid C)$ is the probability of proposing $C'$ from $C$, summed over
every move that produces it. Inserting `A` into `(A)` gives `(A, A)` at either
slot, and both count. The ratio of reverse to forward proposals keeps the rule
unbiased when the moves are not symmetric.

## The temperature is not physical

`temperature` is an **architecture** temperature, in eV (Hartree with
`atomic_units=True`). It controls how often the chain accepts a sequence whose
relaxed cost is higher than the current one. It is not the temperature of the
molecule, and nothing thermal is being sampled.

* A number gives a fixed temperature. `0` is the greedy limit. A number cannot
  take a schedule.
* `{"initial": T0, "final": T1}` anneals from `T0` to `T1` over the chain, which
  is simulated annealing (Kirkpatrick *et al.*). Both keys are required, and an
  optional `"schedule"` names the curve: `"geometric"` (the default) or
  `"logarithmic"`. The default temperature is 0.1 eV to 1 meV. Any
  other schedule name, or any other key, raises `ValueError`.

Without a length penalty the chain drifts toward `max_length`: with independent
angles an insertion can never raise the optimal energy. `length_penalty` is the
energy one operator must buy to be kept (in eV, Hartree with `atomic_units=True`).

The chain has $N$ steps (`max_steps`, or `transfer_steps` after a transferred
start that was kept) and step $k = 0, \dots, N-1$ runs at temperature $T_k$.
Both curves start at $T_0$ and end at $T_1$; with $N \le 1$ or
$T_0 = T_1$ the temperature is $T_0$ throughout. `T0` and `T1` must be finite and
nonnegative, and zero only when both are (the greedy limit). The two curves are

```{math}
T_k^{\mathrm{geo}} = T_0 \left(\frac{T_1}{T_0}\right)^{k/(N-1)},
\qquad
T_k^{\mathrm{log}} = \frac{T_0}{1 + a\,\ln(1 + k)},
\quad a = \frac{T_0/T_1 - 1}{\ln N}.
```

The logarithmic curve is the classical inverse-logarithmic form
$c/\ln\!\big(k_0 (1 + k)\big)$ with $c = T_0/a$ and $k_0 = e^{1/a}$, pinned to
both endpoints. For 0.1 eV to 1 meV over 200 steps:

| step $k$ | geometric (meV) | logarithmic (meV) |
|---|---|---|
| 0 | 100 | 100 |
| 10 | 79 | 2.2 |
| 50 | 31 | 1.3 |
| 100 | 9.9 | 1.1 |
| 199 | 1.0 | 1.0 |

The geometric curve cools by the same factor at every step and spends equal
numbers of steps in each decade of temperature. With both ends pinned the
logarithmic curve cools early and then crawls: it is within a factor of two of
`T1` from step 13 on (2.0 meV there, 1.6 meV at $k = 25$), so most of the chain
runs near the final temperature after a short hot start. Geometric is the default
because a comparison at the default budget did not clear the bar set for replacing
it. On seven molecules (eight seeds each, 200 steps, 0.1 eV to 1 meV, the default
`position_temperature`), the logarithmic curve's median energy was lower than the
geometric curve's on five of the seven, and the median of the seven differences
was $-3.78$ meV. The rule fixed before the runs asked for at least five molecules
and a median difference of $-5$ meV or lower, so the second condition failed.
The logarithmic curve costs about the same number of energy evaluations. On three of
the molecules the gain was fewer high outlier chains, not a lower best chain, and
36 of the 56 logarithmic chains reached their best state after step 100, so the
200-step budget was not saturated. Which curve suits a longer chain was not
measured. Replica $r$ of a chain with `replicas > 1` runs at
`replica_spacing`$^r T_k$ under either curve.
`examples/vasqa/02_vasqa_schedules.py` runs both on LiH at equal steps.

The inverse-logarithmic form is the one for which classical results prove
convergence in probability to the global minimum of the cost, provided $c$ is at
least the depth of the deepest non-global local minimum (Geman and Geman; Hajek).
That result is for a chain whose cost is a fixed function of its state; here
every proposal is relaxed locally from warm angles, the chain is finite, and the
curve is a shape, not a guarantee ([below](#vasqa-optimization-not-sampling)).

The bibliography (the table `mandacaru.utils.REFERENCES`, keyed by the names in
parentheses below) registers these under those keys. `citation_keys(method=...)` returns
`Kirkpatrick1983` for every search method (`"vasqa"`, `"valsqa"` and the two
`"subspace-"` forms), whatever the schedule. `Geman1984` and `Hajek1988` are the
literature behind the logarithmic curve: `citation_keys(method=..., schedule="logarithmic")`
adds them for every search method, and the geometric schedule does not.

- Kirkpatrick, Gelatt and Vecchi, *Science* **220**, 671 (1983) (`Kirkpatrick1983`),
  [doi:10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671).
- Geman and Geman, *IEEE Trans. Pattern Anal. Mach. Intell.* **6**, 721 (1984)
  (`Geman1984`), [doi:10.1109/TPAMI.1984.4767596](https://doi.org/10.1109/TPAMI.1984.4767596).
- Hajek, *Math. Oper. Res.* **13**, 311 (1988) (`Hajek1988`),
  [doi:10.1287/moor.13.2.311](https://doi.org/10.1287/moor.13.2.311).

## Several replicas

Replica exchange is opt-in. It changes where the chain looks, not what it
targets, and is accepted by the four architecture searches (`vasqa`, `valsqa`,
`subspace-vasqa` and `subspace-valsqa`) and by no other method.

`replicas=K` runs `K` chains side by side (parallel tempering, also called
replica exchange). Replica $r$ runs at `replica_spacing`$^r$ times the
`temperature` schedule (default spacing 2, a ratio of at least 1 that needs
`replicas > 1`), so replica 0 is the chain that `replicas=1` runs with the same
`seed`. After every step one adjacent pair $(r, r+1)$, drawn uniformly,
exchanges its states with probability

```{math}
\min\left\{1,\; e^{(1/T_r - 1/T_{r+1})\,[F(C_r) - F(C_{r+1})]}\right\},
```

with the replicas' temperatures at that step. It leaves the product of the
replicas' targets invariant. `replicas > 1` needs a nonzero `temperature` and no
`screen_insertions` (`ValueError`). A hot replica
crosses between ansatz families that a cold one cannot leave, and an exchange
hands a lower-cost family down to the cold end. Each replica relaxes one
proposal per step, so a step costs `K` times as much as a single chain's. The
result is the lowest-cost state any replica evaluated; `final_energy` is replica
0's, and `result.replica_swaps` is the pair `(accepted, attempted)` of
exchanges (the run log's `replica_swaps`; `None` with one replica). `result.steps`
holds one record per replica and step, each with its `replica` index when
`replicas > 1`. With `warm_start=False` and a fixed
scalar `temperature`, every replica samples its own
$\pi_r(C)\propto e^{-\widehat F(C)/T_r}$ exactly; with the default annealed,
warm-started chain the exchange is part of the optimizer, not of a sampler.

## Never above ADAPT-VQE

A chain from the empty sequence can end above ADAPT-VQE's ansatz of the same
length when it settles in a worse family of sequences. To have a result that is
never above ADAPT-VQE, run both on the same problem and keep the lower: an
`adapt-vqe` run with `max_iterations=max_length` (and its `convergence` loose
enough to reach that length) and the `vasqa` chain. This costs one ADAPT-VQE run
more than the chain. Starting the chain from ADAPT-VQE's sequence instead gives
the same floor but can keep the chain inside ADAPT-VQE's family, where it may
not find a lower one.

## Several independent chains

When the budget allows several chains, run `K` independent chains, each with its
own `seed`, and keep the lowest energy. The cost is `K` chains; `replicas=K` costs
the same. `proposal_temperature` is the temperature of the operator draw only (the
softmax of the pool gradient above); positions are drawn by `position_temperature`.
A larger `proposal_temperature` draws operators more evenly, which can reach
families of sequences that the default 0.1 rarely enters. What that does to the
spread of single chains, and whether it pays off when the lowest of several chains
is kept, has not been measured under the current kernel. An earlier proposal
kernel, in which `proposal_temperature` also drew the positions, gave a heavier
upper tail at 0.2 and, for the best of four chains, a lower energy than at 0.1 on
five of seven 16-qubit molecules and a tie on the other two (median difference
17 meV); that measurement belongs to the earlier kernel, is not a recommendation
for this one, and has not been repeated. The snippet runs several seeds at the
default `proposal_temperature` and keeps the lowest.

```python
from mandacaru import Mandacaru

best = None
for seed in (1, 2, 3, 4):
    calc = Mandacaru(method="vasqa", seed=seed, max_length=12, pool="fermionic")
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    if best is None or energy < best[0]:
        best = (energy, calc.result.operators)
```

(vasqa-optimization-not-sampling)=
## Optimization, not sampling

With `warm_start=True` (the default), a proposal is relaxed from the angles the
chain arrived with. Its energy then depends on the path, and the chain is a
**stochastic optimizer** (simulated annealing over ansatz structures). It does
not sample a fixed distribution. With `warm_start=False`, every architecture is
relaxed from zero angles and its energy is memoized, so the cost is a fixed
function of the sequence and, at a fixed temperature, the chain leaves
$\pi(C)\propto e^{-\beta \widehat F(C)}$ invariant. A local optimizer does not
certify the global minimum over the angles.

A sampling run (`warm_start=False` with a fixed scalar `temperature`) should set
`proposal_temperature` explicitly, since a sharp operator draw almost never
proposes the operators of low gradient and the chain then mixes slowly. The
default 0.1 suits the default chain, which is an optimizer and not a sampler.
A measurement made with the earlier proposal kernel (where `proposal_temperature`
also drew the positions) on a 73-state H₂ model put the relaxation of the exact
Metropolis-Hastings matrix at about 194 steps for 0.2 and about 68000 for 0.1.
It is a measurement of that kernel, not of the current one, and gives no
threshold to follow.

## Along a trajectory

In an ASE relaxation, scan or dynamics run, every geometry is its own chain, and
by default each starts from the empty ansatz. With `transfer=True` a geometry's
chain starts from the ansatz the previous geometry reported, matched through the
molecular orbitals; `transfer_steps` sets a shorter chain for it, which is where
the saving comes from, and `transfer_threshold` (default 0.9) is the smallest
orbital overlap the matching accepts. The transferred ansatz is relaxed at the new
geometry and kept only if it improves on the reference; otherwise the chain starts
empty. `result.transfer` describes what happened.
In a measured H$_2$O relaxation (PAW-LCAO `"SZ"`, `fmax=0.05`,
`transfer_steps=10`, `max_length=8`), the first BFGS step moved the atoms by up
to 0.12 Å, the orbital overlap at the second geometry was 0.88, below the
default threshold, and its chain started empty and ran all `max_steps`; the next
six geometries kept their transfer (overlaps 0.971 to 1.000) and the relaxation
converged in 7 steps.

Run relaxations and dynamics in the PAW-LCAO basis: its forces are the ones to
trust. Bases integrated on the uniform grid, such as the Gaussian families, leave the compact
core functions unresolved at practical grid spacings.

```python
from ase import Atoms
from ase.optimize import BFGS
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.80]])
atoms.center(vacuum=2.5)
atoms.calc = Mandacaru(method="vasqa",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.25,
                       pool="qeb",
                       max_steps=30,          # the first geometry, from empty
                       transfer=True,
                       transfer_steps=6,      # every later geometry
                       length_penalty=1e-3,
                       seed=1234)
BFGS(atoms).run(fmax=0.05)
print(atoms.calc.result.transfer)
```

Transfer changes where the chain starts, not what it samples. Keep the steps
between geometries small, since a rotation inside a nearly degenerate shell is
not aligned and shows as a low overlap.

A kept transferred start runs its `transfer_steps` proposals on the main
`temperature` schedule. `transfer_temperature` gives that short chain a schedule
of its own, in the same format as `temperature` (a number, or a dict with
`"initial"`, `"final"` and an optional `"schedule"`). The default, `None`, is the
main schedule. A cold one re-searches around the relaxed seed and keeps the
ansatz on one branch between nearby geometries:

```python
atoms.calc = Mandacaru(method="vasqa",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.25,
                       pool="qeb",
                       max_steps=30,
                       transfer=True,
                       transfer_steps=6,
                       transfer_temperature={"initial": 5e-3, "final": 1e-3},
                       seed=1234)
```

It needs `transfer=True` (`ValueError` otherwise). It has no effect with
`transfer_steps=0`, which proposes nothing, and none at a geometry whose start is
refused or not kept: that chain runs the main `temperature` schedule. A malformed
dict (an unknown or missing key, an unknown schedule name, a value that is not a
number) raises `ValueError` or `TypeError` at construction, and so does an endpoint
that is negative or not finite (`ValueError`). The run log's setup
block records the curve in `transfer_temperature_initial_<unit>`,
`transfer_temperature_final_<unit>` and `transfer_temperature_schedule`, which are
written only when the option is set ([the run log](../reference/run_log.md)).

`transfer` is verified on molecules only. It is declined (`accepted` is `False` in
`result.transfer`) where the matched orbital phases are complex, which covers the
k-space Bloch orbitals of a crystal, and the chain then starts empty.

### Molecular dynamics: a frozen architecture

A dynamics run needs one smooth potential energy surface, and a chain that edits
the ansatz at every geometry gives a surface with steps in it wherever the
architecture changes. With `transfer=True` and `transfer_steps=0` a geometry's
chain makes no proposal at all: the ansatz of the previous geometry keeps its
operators, its angles are relaxed at the new geometry, and the energy is a
smooth function of the positions along one branch. This is the recipe for
NVE dynamics: the force is the analytic force of that state, and the total
energy is conserved up to the integrator's own error. One measurement, on a
small system: H$_2$ in PAW-LCAO `"SZ"`, velocity Verlet, 40 steps of 0.5 fs from
a 0.80 Å bond with `transfer=True` and `transfer_steps=0`. The architecture
stayed fixed, every transfer was kept (the smallest orbital overlap was
0.99986), and the total energy oscillated by 5.79 meV between its maximum and
minimum (about 3 percent of the 0.18 eV vibrational energy), returned to within
0.35 meV of its start and showed no jump. That model is a two-orbital problem in
which every architecture containing the double excitation is exact, so it does
not test what happens when branches differ in energy. There are two exceptions:
a geometry that refuses
the carried ansatz because its overlap is below `transfer_threshold`, and a
geometry where the carried state does not improve the reference after its
angles are relaxed. In either case the chain starts empty and a full `max_steps`
search runs at that step, so keep `max_steps` modest in a dynamics run. The run
log says why ([the run log](../reference/run_log.md)).

`result.transfer["architecture_changed"]` is present on every `transfer=True`
run. It says whether the canonical architecture changed. The canonical form is
built in one pass over the sequence: an operator with $|\theta| \le 10^{-14}$ is
skipped; if the operator kept just before has the same index, the two angles are
added into one operator, which is removed when the sum falls to $|\theta| \le 10^{-14}$. A
zero-angle operator therefore never separates two equal ones (`[5, 7, 5]` with the
middle angle zero is the single operator `[5]`), angles that cancel leave nothing
(`5` at $+0.1$ then `5` at $-0.1$ is the empty sequence), and a split angle does not
count. A duplicate separated by an operator with a nonzero angle is a real edit and
does. It is the architecture that is compared, not the energy branch. A companion run
of the same H$_2$ trajectory with `transfer_steps=6` appended zero-angle singles and
adjacent copies of the double at 4 of 40 steps with identical energies. That run
predates `architecture_changed`; counting by index sequence, the analysis found four
switches. The canonical rule above implies that it would count none of them (the appended
singles have angle zero and the copies of the double sum to the frozen run's angle).
That is what the rule implies for that chain, not a measurement: the run was not
repeated with the canonical comparison. The value of `architecture_changed` at
each geometry:

| geometry | `architecture_changed` |
|---|---|
| the first (nothing carried in) | `False` |
| the transfer was refused | `True` |
| accepted but not kept after relaxation | `True` |
| accepted and kept | `True` when the canonical architecture of the returned sequence differs from that of the carried one, else `False` |

A trajectory counts its branch switches by summing it, and a frozen run counts
none. One edge: `strip_zero_operators=True` edits the reported sequence after the
chain ends, so a frozen run with it can report `True`. An `adapt-vqe` run with
`transfer=True` carries the same key in `result.transfer`, but writes no line in the
run log.

```python
from ase import Atoms, units
from ase.md.verlet import VelocityVerlet
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.90]])
atoms.center(vacuum=3.0)
atoms.calc = Mandacaru(method="vasqa",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.25,
                       pool="qeb",
                       max_steps=30,          # the first geometry searches from empty
                       transfer=True,
                       transfer_steps=0,      # every later geometry: angles only
                       seed=1234)

dynamics = VelocityVerlet(atoms, timestep=0.5 * units.fs)
switches = 0
for step in range(20):
    dynamics.run(1)
    switches += atoms.calc.result.transfer["architecture_changed"]
print(f"architecture switches: {switches}")
```

A positive `transfer_steps` lets the chain edit the ansatz at each geometry, so
it can follow the lowest-energy architecture, at the price of an energy that can
jump at the steps where `architecture_changed` is `True`. `examples/vasqa/03_vasqa_molecular_dynamics.py`
runs the frozen recipe on H$_2$ and prints the energy drift and the switch count.

### Nudged elastic band

ASE's nudged elastic band, `ase.mep.NEB`, wants one calculator per image. Give
every interior image its own `Mandacaru(method="vasqa", transfer=True)`: at each
band iteration an image then re-relaxes its own previous ansatz, as in a
relaxation. What is left open is how an image starts its first calculation: from
the empty sequence, or from a finished chain. Chains started independently from
the empty sequence can land in different architectures, whose energies differ (an
earlier development measurement, made with the previous proposal kernel and not
repeated, saw a displacement of 0.002 Å move the energy of one chain by 0.08 eV),
and a band can look jagged. Both starts are shown below, because on the band
measured neither gave a better barrier.

`transfer_from=` takes another `Mandacaru` calculator, the donor, and starts this
calculator's first calculation from the donor's last ansatz, matched through the
orbitals as `transfer` does and judged by `transfer_threshold`, with
`transfer_steps` and `transfer_temperature` setting the short chain around it.
After that first calculation the calculator's own `transfer` takes over, so the
calculator also needs `transfer=True`. The donor needs no `transfer=True` of its
own, only a finished calculation. The handover is captured when the recipient is
built, so the donor may be closed or run again afterwards, and the recipient keeps
no reference to it.

What it refuses:

* **At construction**, `TypeError` for something that is not a `Mandacaru`
  calculator, and `ValueError` without `transfer=True`, with `resume=`, for a donor
  with no result (not yet run, closed or reset), for a donor whose result holds no
  ansatz, and for a donor that differs in method, pool, mapping, basis or active
  space (the message lists every difference).
* **At the first `run()`**, `ValueError("transfer_from donor does not match this
  system: ...")` when the atomic composition, charge or spin of the recipient is not
  the donor's.
* **Not an error:** an orbital overlap below `transfer_threshold`. It is recorded in
  `result.transfer` (`accepted` is `False`, with `confidence` and `reason`) and the
  image runs a full `max_steps` chain.

The donor of an image must therefore hold a result when the image's calculator is
built. Seeding every image from the reactant does not work, because the overlap
between the reactant and an image falls with the distance between them. The two
recipes are:

* **From empty:** every interior image is `Mandacaru(method="vasqa", transfer=True)`
  with a short and cold chain, and its first calculation searches from the empty
  sequence (the transfer record has `accepted` `False` and a `confidence` of 0.0,
  which is not a refusal).
* **Neighbor chain:** compute the reactant, then build and evaluate the interior
  images in order, image $i$ with `transfer_from=` the calculator of image $i-1$.

The system is the collinear proton transfer in
H$_3^+$, [H-H$\cdots$H]$^+$ to [H$\cdots$H-H]$^+$: an 8 Å cell, `charge=1`, the end
protons fixed at $z = 2.0$ and $6.0$ Å and the middle proton moving from $z = 3.1667$
to $4.8333$ Å, PAW-LCAO `"SZ"`, `pool="qeb"` (6 qubits). The end protons are fixed,
4 Å apart, because the collinear chain has a barrier only when they are far enough
apart: with 3.0 Å or less between them the central image is the lowest of the band,
and at 4 Å it is the highest, 0.60 eV above the end images.

The band has five interior images and is built to move. A band evenly spaced on the
line has no force along the path and no spring force, so it is converged at its first
evaluation and never exercises the optimizer or the carried ansatz. Here the middle
protons of the interior images sit 0.20 Å off the line in $x$, at $z = 3.3334$,
$3.5834$, $3.7500$, $4.1667$ and $4.5834$ Å (gaps of 0.1666 to 0.4167 Å), and the
optimizer is ASE's climbing-image NEB with `k=0.1`, BFGS with `maxstep=0.1` and
`fmax=0.1`.

```python
from ase import Atoms
from ase.constraints import FixAtoms
from ase.mep import NEB
from ase.optimize import BFGS
from mandacaru import Mandacaru

# middle proton (x, y, z): reactant, five interior images, product
MIDDLE = [(4.0, 4.0, 3.1667), (4.2, 4.0, 3.3334), (4.2, 4.0, 3.5834), (4.2, 4.0, 3.75),
          (4.2, 4.0, 4.1667), (4.2, 4.0, 4.5834), (4.0, 4.0, 4.8333)]

def proton_chain(middle):
    atoms = Atoms("H3", positions=[[4, 4, 2.0], list(middle), [4, 4, 6.0]], cell=[8, 8, 8])
    atoms.set_constraint(FixAtoms(indices=[0, 2]))      # the end protons
    return atoms

def options(seed):
    return dict(method="vasqa", basis={"name": "PAW-LCAO", "size": "SZ"},
                grid_spacing=0.25, pool="qeb", max_steps=30, charge=1, seed=seed)

recipe = "chain"                                        # or "empty"
images = [proton_chain(middle) for middle in MIDDLE]
images[0].calc = Mandacaru(**options(501))
images[-1].calc = Mandacaru(**options(511))
images[0].get_potential_energy()                        # the first donor
images[-1].get_potential_energy()
for number in range(1, 6):                              # in order: each donor has a result
    donor = {"transfer_from": images[number - 1].calc} if recipe == "chain" else {}
    images[number].calc = Mandacaru(
        **options(520 + number), transfer=True, transfer_steps=6,
        transfer_temperature={"initial": 5e-3, "final": 1e-3}, **donor)
    images[number].get_forces()                         # the first calculation of the image
band = NEB(images, climb=True, k=0.1, method="improvedtangent")
BFGS(band, maxstep=0.1).run(fmax=0.1, steps=40)
```

`examples/vasqa/04_vasqa_neb.py` is the whole calculation, with the full options of the
measurement below. It runs the band with both recipes and prints, for each, the carried
overlap of each image, whether the band converged within its steps, the refused transfers
in the first calculations and in the band iterations, how often the architecture
changed, the band and the forward and reverse barriers. A refusal there is a transfer
record that was not accepted with a confidence above zero (an overlap under the
threshold, an empty carried ansatz, or a carried state not kept after relaxation). Run NEB, like
every trajectory, in the PAW-LCAO basis.

The measurement used four seed sets per recipe (the example runs one):

* **The band moved.** All eight runs took five optimizer steps. The highest image was
  the one nearest the center in every run (the climbing image), and the images did not
  redistribute along the path: the spring force at `k=0.1` is below `fmax`.
* **The barriers are a tie.** They run from 598.67 to 598.74 meV. Comparing, for each
  seed pair, how far each recipe's barrier lies from its own median, no pair differs by
  more than 0.04 meV, inside a 0.1 meV tie band (the spread of the four barriers is
  0.022 meV for the neighbor chain and 0.065 meV for the empty start). Neither recipe
  is preferred, which is why both are shown.
* **No transfer was refused in the band iterations:** 0 of 200 evaluations, with
  orbital overlaps of 0.9945 to 1.0000. `architecture_changed` was `True` in 45 of 100
  evaluations with the neighbor chain and 46 of 100 with the empty start. Those counts were
  measured with an earlier rule for the flag, before the canonical comparison described
  above. One run of the example with the canonical comparison counts 12 of 25 with the
  neighbor chain and 9 of 25 with the empty start.
* **The neighbor chain was refused once per run, at the 0.4167 Å gap into image 4**
  (orbital overlap 0.8618, under the default `transfer_threshold` of 0.9; the other
  0.4167 Å gap passed at 0.9290). Image 4 is the barrier image in all eight runs, so it
  started from the empty sequence in both recipes, and the tie does not measure neighbor
  seeding at the barrier. A neighbor chain on this band needs smaller gaps or a lower
  threshold; neither was measured.
* **`transfer=True` keeps a chain that missed the common optimum.** After the band
  one image stayed 5.8 meV high with the neighbor chain and one 14.3 meV high with the
  empty start (2.8 to 14.4 meV in the first calculations: 1 of 20 images with the
  neighbor chain, 3 of 20 from empty). Neither was the climbing image, so no barrier was
  affected.

Two measurements explain the choices. H$_4$, the automerization from one rectangle
through the square to the other, was not used: the transfer is refused at the square
with an orbital overlap of about $10^{-13}$ (which points to an exchange of orbital
character, not a rotation), and no threshold lets that through. Seeding every image
from the reactant failed on an earlier, evenly spaced band of three interior images on
the line: the reactant-to-image overlaps fell to 0.75 at the center and 0.52 at the
last interior image, where the neighbor-to-neighbor overlaps stayed at 0.8956 or above.

The energy of an image also depends on the path its chain took. On an earlier, evenly
spaced band of five interior images in H$_3^+$ walked with neighbor transfer, an image and its mirror image, which have
equal references, differ by 14 to 18 meV (the images of the moving band above are not
mirror images, and its pairs differ by about 109 meV by construction), a path dependence and not noise (on the
way back, images 5 and 4 reproduce the energies that images 1 and 2 had on the way
forward, so the energy follows the order of the walk and not the geometry), and at the H$_4$ square a freshly searched
chain and a transferred one differ by 76.5 meV. That is the scale to keep in mind when
a seeded band is compared with a band whose images were searched from empty. On the
moving band above the barrier spread between seeds was smaller with the neighbor chain
(0.022 meV against 0.065 meV), but both lie inside the 0.1 meV tie band, and the barrier
image was not seeded there.


## What the result holds

`result.optimal_energy`, `result.operators` and `result.optimal_parameters`
describe the **lowest-cost** architecture evaluated during the run, rejected
proposals included. This is the state the calculator uses for forces, densities
and cube files. The result also has:

* `best_energy`, `best_energy_operators`: the lowest energy seen. It differs from
  the lowest cost when `length_penalty > 0`; `optimal_cost` is the cost.
* `final_energy`, `final_operators`: where the chain stopped.
* `steps`: one record per proposal, with the proposed and current sequences, the
  proposed and source energies and costs, the temperature and the decision
  (`accepted`). A rejected step repeats the current state. A recorded row
  (`record=`) carries `source_removal`, the removal weights of the source
  sequence that the kernel drew from: the positional $r_i(L)$, or a ready
  delete head's.
* `acceptance_by_move`, `num_architectures` (distinct sequences evaluated),
  `num_screenings` (the number of pool screens the chain actually ran: a uniform
  proposal skips the screen unless the run records or a ready learned model is
  present, and one final screen gives `final_max_gradient` when no state screened
  it) and `num_evaluations`.

A completed chain does not certify eigenstate convergence: `result.completed` and
`result.converged` report those distinct facts. Each step is a full VQE
optimization, so `max_steps` proposals cost roughly `max_steps` ADAPT-VQE growth
steps.

A chain whose operator probabilities come from a trained model is VALSQA,
`method="valsqa"` ([the VALSQA tutorial](valsqa.md)); `record="DIR"` makes an
VASQA run collect the edits that model is trained on. `seed` is a nonnegative
64-bit integer; without it the chain draws a fresh seed.
