(excited-states)=
# Excited states of molecules: linear-response TD-DFT

After a converged `method="dft"` run on a molecule (a crystal takes a different route, in
[the limits](#excited-states-limits)), `calc.get_excitations(...)`
returns its lowest electronic excitations from adiabatic linear-response
time-dependent density functional theory (TD-DFT). The same call on a
`method="rhf"` run gives CIS and time-dependent Hartree-Fock. The numbers are
computed in Rust (`molecular::excitations`); the returned
`mandacaru.analysis.excitations.Excitations` view converts units and holds no
arithmetic of its own. Closed-shell and open-shell (spin-unrestricted) molecules are
supported, with the `lda`, `pbe`, `r2scan` and `hse06` functionals and Hartree-Fock,
and with the on-site DFT+U correction (`hubbard_u=`, Dudarev and Liechtenstein forms; not with `hse06`). A
spinor Kohn-Sham reference (a spin-orbit dataset, or noncollinear initial moments) has its
own two-component response with `lda`, `pbe`, `pbe+rvv10`, `r2scan`, and `r2scan+rvv10`, and with `hse06` at a Kramers-unpolarized
reference, and so does two-component Hartree-Fock, `method="ghf"`
([spinor references](#excited-states-spinor)). Any of these states can also be the surface
a calculation runs on: `excited_state=` makes the energy and the forces those of one root
([one excited state as the calculation](#excited-states-surface)).
[What raises](#excited-states-refusals) lists every request that is refused, and
[the not-yet-available table](#not-yet-available) what is planned.

The time-domain route, a delta kick followed by real-time propagation of the orbitals, is
[its own guide](real_time.md); its weak-kick spectrum peaks at the roots of
`approximation="casida"` below.

This is not the route to the excited states of a quantum run. `energy_levels()` and
the `subspace-*` methods give the many-body levels of a qubit Hamiltonian
([the methods table](#methods-table)); the levels here are
single-excitation responses of a mean-field state, with different fields
(oscillator strengths, amplitudes, transition dipoles). The two views never convert
into each other, and `get_excitations` on a calculator with a quantum method raises
`ValueError`. The point group does not confine those quantum levels: with the active
space's `symmetry` on, `vqe` (whose `energy_levels()` deflates the problem the run
built) and the `subspace-*` methods keep the whole operator pool instead of pruning it
by the point group ([the pool pruning](#active-space-pool-pruning)). (`taper=True` and
`sector="symmetry"` still keep a subspace run in the reference's $Z_2$ sector.)

## What is computed

The ground state is the converged Kohn-Sham (or Hartree-Fock) determinant, restricted
for a closed shell and spin-unrestricted for an open one, with `o` occupied and `v`
empty orbitals. Each excitation is a linear combination of
occupied-to-empty transitions `i -> a`. With the adiabatic kernel (frequency
independent, evaluated at the ground-state density) the response equations for a
closed shell, separately for singlets and triplets, are

$$
\begin{pmatrix} A & B \\ B & A \end{pmatrix}
\begin{pmatrix} X \\ Y \end{pmatrix}
= \omega \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}
\begin{pmatrix} X \\ Y \end{pmatrix},
\qquad
A_{ia,jb} = (\epsilon_a - \epsilon_i)\,\delta_{ij}\delta_{ab} + K_{ia,jb},
$$

where `K` is the response kernel: the Hartree kernel and the second derivative of the
exchange-correlation energy for Kohn-Sham, Coulomb and exact exchange for Hartree-Fock.
For `hse06` the kernel also carries the short-range exact exchange, in both `A` and `B`,
and with `hubbard_u` it carries the +U kernel ([r2SCAN and DFT+U](#excited-states-meta-u)).
Beyond the orbital-energy differences, the exchange part and the +U kernel are the
pieces that act in `A - B`.

- `approximation="tda"` (the default) is the Tamm-Dancoff approximation, `B = 0`: the
  Hermitian problem `A X = omega X`. It is robust, and on an `rhf` state it is CIS. If a
  root of `A` is not positive, the reference is unstable in that symmetry: the call raises
  `ValueError` naming the spin and advising a spin-unrestricted reference (a restricted
  state) or another converged state (an unrestricted one), and never
  returns a negative or zero excitation energy.
- `approximation="casida"` solves the full equations, `(A - B)(A + B)(X + Y) =
  omega^2 (X + Y)` (Casida's equations; on an `rhf` or `uhf` state, TDHF). If a root has
  `omega^2 < 0` the reference is unstable in that symmetry: the call raises
  `ValueError` naming the spin and the advice above, and never
  returns an imaginary root or falls back to the other approximation. For a restricted
  state, the advice has a route: run the molecule unrestricted ([open shells](#excited-states-open-shell)).
- `spin=None` (the default) is a singlet on a closed shell. `spin="singlet"` or
  `"triplet"` selects one of the two spin-adapted solves of a closed shell; an open
  shell has no spin adaptation and refuses either name
  ([open shells](#excited-states-open-shell)). A triplet has no transition dipole
  without spin-orbit coupling, so its oscillator strengths are exactly zero.
- `kernel="adiabatic"` (the default, as `kernel=None`) is the reference's whole kernel. `"hartree"`
  keeps the Coulomb kernel only (the random-phase approximation); `"independent"` has
  no kernel, so the roots are the bare orbital-energy differences. The last two are
  reference limits, not alternative physics.

The kernel is the exact second derivative of the energy that the SCF minimizes. The
test suite checks it against finite differences of the Fock matrix, in the
symmetric and the exchange channel, for every piece (Poisson Hartree, PAW compensation
pairs, the exchange-correlation kernel of `lda`, `pbe` and `hse06`, Hartree-Fock exchange, the
short-range exchange of `hse06` and, for its triplets, the spin polarization of the PAW
spheres' short-range semilocal exchange, which a singlet does not see; the unrestricted
kernel is checked the same way, both spin blocks, on NH2 and on a polarized PAW reference).
The `r2scan` kernel is checked against differences of the Fock matrix too (singlets and
triplets of a closed shell, and the unrestricted kernel on NH2), and the +U kernel in the
symmetric channel the same way, for both forms, restricted and unrestricted. The +U
`A - B` channel is checked against the closed form of the Dudarev correction and, for the
Liechtenstein form, against the second difference of an independently built real-harmonic
energy; singlet and triplet `A - B` agree exactly, as they must, because an imaginary change
of the occupations carries no density. The lowest roots
come from a matrix-free block Davidson solver: the Hermitian one for TDA, the paired
(product-form) one for Casida. No dense matrix is built in production, with one exception:
Casida on a magnetized spinor reference where the spin turns of `A + B` and `A - B` differ,
which is solved densely up to 3000 real amplitudes ([spinor references](#excited-states-spinor)). Every
reduction runs in a fixed order, so energies and strengths are bit-identical at
every thread count.

(excited-states-irreps)=
### The irrep of a root

Every root of a molecule carries the irrep of its excitation. The canonical orbitals of the
response operator are labeled in an Abelian subgroup of the molecule's point group (`C2v` for
water), and the irrep of a transition `i -> a` is the product of the irreps of the two
orbitals. A root's label is the irrep its amplitudes live in, read from the weight
(`X^2` in TDA, `X^2 - Y^2` in Casida) of the transitions of each irrep; a root with more than
`1e-6` of its weight outside one irrep reads `"mixed"` (a degenerate multiplet whose frame the
solver chose across irreps). The labels are data: no energy, strength or amplitude changes.
There are no labels, and `irreps` is `None` with the reason in `irrep_blocking`, when an
orbital has no irrep signature (a degenerate multiplet in an arbitrary frame, or a state that
broke a mirror: a coarse grid can give `3 of the 7 canonical orbitals have no irrep
signature`; one unlabeled orbital leaves every root unlabeled), when the molecule's symmetry
operations are not a group at the orbital tolerance and when the memory budget has no room for
the orbital representations; the
roots are the same whether or not the labels could be read.

A spinor reference (`ghf`, noncollinear or spin-orbit Kohn-Sham) is labeled in an Abelian
subgroup of the molecule's double group (`"C2 double group"`, `Cs`, `Ci` or `C2h`). An
excitation is a product of two spinors, so the turn by $2\pi$ cancels and its irreps are the
single-group ones: `A`, `B` (`C2`), `A'`, `A''` (`Cs`), `Ag`, `Au` (`Ci`), `Ag`, `Bg`, `Au`,
`Bu` (`C2h`). A triplet split by spin-orbit coupling shows its components in different irreps
(spatial irrep times those of the rotations).

(excited-states-by-irrep)=
#### The operator applied by irrep

The response operator commutes with the point group, so a trial vector that lies in one irrep
is mapped into the same irrep: the operator is block diagonal in the irrep of the transition.
The search is the same one, and so are its roots, the multiplet rule and the vectors the
excited-state forces read. What changes is each application. Every trial vector is taken apart
into its irreps (the slice of an irrep is its transitions), the orbital-pair passes run over each
irrep's own pairs, and one whole-grid pass (the Hartree solve and the exchange-correlation
kernel, both linear in the density change) carries one slice of every irrep, so a block of trial
vectors takes as many passes as its most crowded irrep has slices, where the whole operator takes
one per vector. The grid solvers are built once per calculation, not once per application. Before
the search the operator is measured against the whole one on a probe vector with weight in
every irrep (`log2` of the number of irreps, rounded up, plus one extra grid passes, paid once);
a request that is small and lies in one irrep saves nothing and pays that probe. The measured
difference is in `irrep_blocking` (`applied by irrep (leakage ...)`), and `work` counts the
pair products, grid passes, Hartree solves and exchange-correlation evaluations the solve made,
the probe included. A coupling
above `1e-11` of the operator's norm, an orbital with no signature, a single irrep holding every
transition, and the terms with no pair-restricted form (a meta-GGA kernel, +U, the spin
polarization and the short-range exchange of a screened hybrid) leave the operator whole, with
the reason in `irrep_blocking`.

## A first calculation

```python
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("H2O")
atoms.center(vacuum=4.0)
atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "DZP"},
                       grid_spacing=0.25, parallelization={"threads": 2})

singlets = atoms.calc.get_excitations(5)                       # TDA, singlets
triplets = atoms.calc.get_excitations(5, spin="triplet")
casida = atoms.calc.get_excitations(5, approximation="casida")

print(singlets.energies)               # eV, ascending
print(singlets.oscillator_strengths)   # dimensionless, length gauge
print(singlets.velocity_oscillator_strengths)   # dimensionless, velocity gauge
atoms.calc.close()
```

If no calculation has run yet, `get_excitations` runs it first. The PAW-LCAO basis needs
the dataset library ([PAW-LCAO bases](pseudopotentials.md)), and a calculation reads
the set of its functional: `pbe-sr` for `xc="pbe"`, `xc="hse06"` and `xc="r2scan"`, `lda-sr` for
`xc="lda"`. Each call solves one spin symmetry (closed shell) and one approximation; ask
again for the other. The
solves reuse the converged state, so a semilocal request costs a fraction of the SCF: the
eight `lda` and `pbe` water requests below took 1.2 to 2.2 s each on two threads, SCF
included. An `hse06` request is not cheap: each one builds the screened exchange once (and
shares it between the Fock matrix and the kernel), and a water request takes about 8 s
after an SCF of about 8.6 s, on two threads.

The lowest roots of this water molecule (PAW-LCAO DZP, grid spacing 0.25 Angstrom, 4
Angstrom of vacuum, residual tolerance `1e-8`) are below. Energies in eV; the length-gauge oscillator
strength of the first singlet root is in parentheses:

| | singlet, TDA | singlet, Casida | triplet, TDA | triplet, Casida |
| --- | --- | --- | --- | --- |
| `lda` | 7.894 (0.0324) | 7.872 (0.0319) | 7.345 | 7.335 |
| `pbe` | 7.875 (0.0330) | 7.856 (0.0326) | 7.220 | 7.198 |
| `hse06` | 8.468 (0.0343) | 8.447 (0.0343) | 7.766 | 7.732 |

To six decimals the `hse06` energies are 8.467565 (singlet, TDA), 8.446936 (singlet,
Casida), 7.765652 (triplet, TDA) and 7.732153 eV (triplet, Casida). The five lowest `lda` TDA
singlets are 7.894, 9.878, 10.016, 12.145 and 14.149 eV, with
oscillator strengths 0.0324, 0 (a dark root, to 1e-24), 0.0836, 0.0462 and 0.2751. Read these numbers as
what this basis, grid and box give, not as benchmarks: see [the limits](#excited-states-limits).

## The `Excitations` view

`get_excitations(num_states=5, *, approximation="tda", spin=None,
kernel=None, tolerance=1e-5, max_iterations=200)` returns the view; `kernel=None` is
`"adiabatic"` on a molecule. `tolerance`
bounds the residual norm of each root, in atomic units; a solve that does not reach it
in `max_iterations` raises `RuntimeError` instead of returning unconverged roots, so the view has no
`converged` flag. The fields:

| Field | Meaning |
| --- | --- |
| `energies` | Excitation energies, ascending, in eV (Ha with `atomic_units=True`) |
| `wavelengths` | The vacuum wavelengths of the same photons, nm |
| `oscillator_strengths` | Dimensionless, `2/3 omega abs(mu)^2` (length gauge); zero for triplets |
| `velocity_oscillator_strengths` | Dimensionless, `2/3 abs(p)^2 / omega` with `p = <0 abs(grad) abs n>` (velocity gauge, from `X - Y`, with the PAW one-center part of the gradient); zero for triplets. Not the same number as the length form in a finite basis: see [the limits](#excited-states-limits) |
| `transition_dipoles` | `(n, 3)` transition moments `<0 abs(r) abs n>` in e Angstrom (e Bohr with `atomic_units=True`); the sign of each root is a convention. Complex on a spinor reference, where the phase of each state is the convention |
| `one_center_hartree` | PAW-LCAO Kohn-Sham only, else `None`: the first-order shift of each root from the one-center Hartree kernel, in the energy unit (see below) |
| `one_center_xc` | PAW-LCAO Kohn-Sham with `lda` or `pbe` only, else `None`: the first-order shift of each root from the one-center exchange-correlation kernel, at the spherical reference atom, in the energy unit (see below) |
| `spin_squared`, `reference_spin_squared` | Open shell only, else `None`: `<S^2>` of each root and of the reference determinant (see [open shells](#excited-states-open-shell)) |
| `irreps`, `irrep_blocking` | `irreps` is the irrep of each root's excitation in an Abelian subgroup of the molecule's point group (`"A1"`, `"B2"`, ...), or `"mixed"` for a root that lies in more than one; `None` when the molecule has no labels. `irrep_blocking` is one line: the subgroup, how many transitions each irrep holds and how the operator was applied (by irrep, or whole with the reason), or why there are no labels (see [the irreps of the roots](#excited-states-irreps) and [the operator applied by irrep](#excited-states-by-irrep)) |
| `approximation`, `spin`, `kernel`, `functional` | What was solved; `spin` reads `"singlet"` or `"triplet"` on a closed shell, `"unrestricted"` on an open one and `"spinor"` on a spinor reference; `functional` is `None` on a Hartree-Fock state |
| `orbital_energies`, `occupied`, `virtual` | Tuples with one entry per spin channel (one for a closed shell; alpha, then beta, for an open one; one channel of spinors for a spinor reference): the reference's orbital energies (ascending) and the numbers of occupied and empty orbitals of that channel |
| `requested`, `added`, `degenerate_tolerance` | The roots asked for, how many the multiplet rule added, and the tolerance (1e-4 Ha) below which roots count as one multiplet |
| `residuals`, `iterations`, `applications` | The solver's final residual per root, its iterations and its operator applications |
| `work` | What the solve did, counted and not timed: a dict with `pair_products` (orbital-pair multiply-adds), `grid_lanes` built, `grid_passes`, `poisson_solves` and `xc_evaluations`; the quantities the operator applied by irrep lowers ([the operator applied by irrep](#excited-states-by-irrep)) |

`len(view)` and `view.num_states` are the number of roots returned. A request that
would cut a degenerate multiplet (roots closer than `degenerate_tolerance`) is
extended to the whole multiplet, so `len(view)` can exceed `num_states`; `added` says by
how much. Within a degenerate multiplet only gauge-invariant quantities are meaningful:
the energies and the strengths summed over the multiplet, not the strength of one member.

The methods take a **0-based** root index:

- `transitions(root)` lists the dominant orbital transitions as `Transition(spin,
  occupied, empty, weight)` records. `spin` is `None` on a closed shell and `"alpha"` or
  `"beta"` on an open one; the orbital indices are the reference's in that spin (0-based,
  ascending energy, so the highest occupied orbital of channel `c` is
  `view.occupied[c] - 1`); the weights are `X^2` (TDA) or
  `X^2 - Y^2` (Casida). Weights below 0.01 are left out, at most ten are listed, and the
  largest is always kept.
- `amplitudes(root, channel=0)` returns `(X + Y, X - Y)` of that spin channel (0 on a
  closed shell; 0 alpha and 1 beta on an open one), each `(occupied, virtual)` of the
  channel. Summed over the channels, `(X + Y) . (X - Y) = 1`. In TDA both are `X`.
- `natural_transition_orbitals(root, channel=0)` returns `(weights, occupied, empty)`: the
  weights of the natural transition orbital pairs of that channel in descending order
  (they sum to 1 within the channel), and the pairs as columns over the atomic basis.
  A weight near 1 for the first pair means the excitation is one orbital to one orbital.
  `nto_weights(root)` gives the weights of the whole root in descending order: the same
  numbers on a closed shell, and on an open shell those of both spin blocks together,
  summing to 1 over the two.
- `transition_density_matrix(root, channel=0)` is the symmetrized transition density
  matrix in the atomic basis, `C_o (X + Y) C_v^T`, of that channel: on an open shell, the
  spatial factor of that spin's first-order density change.
- `transition_density(root, channel=None, grid=None)` samples the transition density on a
  grid, in Rust, and returns it as a volumetric field (`field.write(path)` writes a cube
  or an xsf file by the extension), always in e/Bohr^3 with the cube's coordinates in Bohr,
  whatever `atomic_units` says. `channel=None` is the charge transition density: `sqrt(2) T`
  of a closed-shell singlet and `T_alpha + T_beta` of an open shell, where `T` is the
  symmetrized transition density matrix above. A closed-shell triplet has no charge
  transition density (its two spins change oppositely), so `channel=None` raises
  `ValueError` there; an integer `channel` gives the spatial factor of that spin's change
  instead, the field of `transition_density_matrix(root, channel)`. `grid` is a native
  `SpatialGrid` and defaults to the calculation's own integration grid. The dipole of the
  field, plus the PAW one-center part, is the root's transition dipole (the identity holds in
  e Bohr, as `transition_dipoles` reads with `atomic_units=True`), so the sign of a root is
  a convention here too. On a PAW-LCAO basis the field is the smooth part
  only: the one-center charge it leaves out is its `augmentation_charge`. A spinor
  reference raises `NotImplementedError`.
- `spectrum(energies, width=0.1, shape="gaussian")` broadens the roots into
  `sum_n f_n g(E - E_n)`, with the length-gauge `oscillator_strengths` as `f_n`, on the
  `energies` you give (in the view's energy unit), with
  unit-area `"gaussian"` (standard deviation `width`) or `"lorentzian"` (half width
  `width`) lines, computed in Rust. Any other `shape` raises `ValueError`.

The natural transition orbitals and the transition density matrix are one-particle
quantities of the response, not a wavefunction. They are returned as arrays over the
atomic basis. The transition density is also available on the grid, and the field writes
itself:

```python
field = singlets.transition_density(0)    # the singlets of the first calculation, root 0, e/Bohr^3
field.write("water_root0.cube")           # or "water_root0.xsf"
```

In that example, put these lines before its `atoms.calc.close()`.

The field is signed, so open the file with both signs of an isosurface, as for any other
signed field ([visualizing densities and orbitals](#cube-files)). No `write_cube`
quantity names it, and the natural transition orbitals have no field yet
([not yet available](#not-yet-available)).

(excited-states-open-shell)=
## Open shells: unrestricted references

A radical or any state with unequal alpha and beta populations is solved on its
spin-unrestricted reference: `method="uhf"` (UHF, CIS or TDHF) or a `method="dft"` state
with `xc="lda"`, `"pbe"`, `"r2scan"` or `"hse06"` and an open shell (unequal populations, or
`spin=True` or `unrestricted=True`). `get_excitations` follows the reference it finds, not
a keyword.

```python
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("NH2")                      # a doublet
atoms.center(vacuum=4.0)
atoms.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "DZP"},
                       grid_spacing=0.25, parallelization={"threads": 2})

view = atoms.calc.get_excitations(5)         # spin is left unset
print(view.energies)                         # eV
print(view.spin_squared)                     # <S^2> of each root
print(view.reference_spin_squared)           # <S^2> of the reference determinant
for t in view.transitions(0):                # Transition(spin, occupied, empty, weight)
    print(t.spin, t.occupied, t.empty, t.weight)
atoms.calc.close()
```

What is solved:

- **Spin-conserving excitations of both spins.** The alpha and the beta transitions sit
  in one vector (the alpha block, then the beta block), coupled through the Hartree
  kernel of the total transition density, the spin-resolved exchange-correlation kernel
  at the polarized ground-state density (and, for `hse06`, each spin's short-range exact
  exchange and the kernel of the spheres' spin polarization at the polarized
  reference), or, for Hartree-Fock, each spin's exchange. With `r2scan` the spin-resolved
  meta-GGA kernel acts the same way, and with `hubbard_u` each spin channel carries its
  +U kernel ([r2SCAN and DFT+U](#excited-states-meta-u)). Both the Tamm-Dancoff and the
  Casida forms exist. Spin-flip excitations are not computed.
- **`spin=None` is the default.** A closed shell takes it as a singlet; an open shell has
  no spin adaptation, and `spin="singlet"` or `"triplet"` raises `ValueError` naming that.
  The transition moments are summed over both spins in spin orbitals, so the strengths
  carry no spin-adaptation factor.
- **A closed shell run unrestricted** (`unrestricted=True`) returns the union of its
  singlets and its triplets: the roots match the spin-adapted solves, with `<S^2>` equal to
  0 and 2 exactly. The test suite uses this identity as a gate for LDA, PBE and
  Hartree-Fock and, on an all-electron basis, HSE06.
- **Each spin channel needs a gap** between its highest occupied and lowest empty orbital,
  and an unrestricted reference that is not the lowest of its symmetry raises
  `ValueError` (the message suggests converging another state, for example from other
  initial magnetic moments).

`<S^2>` of each root, `view.spin_squared`, is evaluated from the singles combination of the
reference's determinants with the root's `X` amplitudes. It is an approximation of the
interacting state's value, as the reference determinant is, and it is a **contamination
diagnostic**, not a quantum number. A clean doublet has 0.75. The first roots of NH2
below sit at 0.752 to 0.754, but states built from excitations into singly occupied
orbitals can be strongly contaminated: root 3 of NH2 (counting from 1) has `<S^2>` of 2.59
to 2.70 across the functionals, a state with a large quartet component, which is the known
weakness of unrestricted adiabatic TD-DFT. `view.reference_spin_squared` is the same
number for the reference (0.752 to 0.754 for these runs). Both are `None` on a closed
shell, whose roots are pure singlets or triplets.

The channel-resolved views take `channel=0` (alpha) or `channel=1` (beta): `amplitudes(root,
channel)`, `natural_transition_orbitals(root, channel)` and `transition_density_matrix(root,
channel)`; `transitions(root)` carries the spin in each record. The first root of NH2
(PAW-LCAO DZP, grid spacing 0.25 Angstrom, 4 Angstrom of vacuum, residual tolerance `1e-8`) is, in eV, with its length-gauge
oscillator strength and `<S^2>` in parentheses:

| | TDA | Casida |
| --- | --- | --- |
| `lda` | 1.952860 (0.00224, 0.7521) | 1.885819 (0.00151, 0.7521) |
| `pbe` | 2.281582 (0.00255, 0.7535) | 2.194079 (0.00209, 0.7535) |
| `hse06` | 2.271076 (0.00266, 0.7543) | 2.186724 (0.00226, 0.7543) |

A request takes 2.3 to 3.6 s for `lda` and `pbe` and about 25 s for `hse06`, the SCF
included, on two threads. As for water, read the numbers as what this basis, grid and box
give, not as benchmarks.

**An HSE06 caveat for finite-difference checks.** The exchange hole model of `hse06` has a
kink in its dependence on the reduced density gradient (a slope discontinuity at a reduced
gradient of 1, of about 5e-4), so a finite-difference check of an `hse06` response quantity
(the kernel against a difference of Fock matrices, or a response against a finite-field
energy) needs steps of at most 1e-4: a larger step can cross the kink at some grid points
and give erratic differences (the unrestricted `hse06` check in the test suite uses steps of
1e-5 and 2e-5), and such a check keeps a tolerance of about 1e-4, where the `lda`, `pbe` and
Hartree-Fock checks hold to about 1e-6. The kink is kept as the functional is implemented, so
no `hse06` number depends on it. The analytic response is
the exact derivative of the implemented functional, evaluated one-sidedly there, and
this does not change it; `pbe` shows nothing like it.

(excited-states-meta-u)=
## r2SCAN and DFT+U

**`xc="r2scan"`.** The meta-GGA kernel is the second derivative of the r2SCAN energy the
SCF minimizes, with respect to the density matrix. A trial transition density changes three
grid fields: the density, its gradient (the product-rule gradient of the orbitals, as the
ground state builds it) and the kinetic energy density, which the response takes from the
orbitals' gradients exactly as the ground state does. On a PAW-LCAO basis the smooth core
density and its kinetic density are included, as in the ground state. The kernel acts in
`A` and `B` of a closed shell (singlets and triplets) and, per spin, of an unrestricted
reference. `kernel="hartree"` and `kernel="independent"` drop it, like every
exchange-correlation term. The kernel is tested on molecules without nodes of the
magnetization; r2SCAN is sharp near such nodes, and a response there is not validated.

**`hubbard_u=`.** The +U energy (Dudarev or Liechtenstein form) is quadratic in the shell
occupations `n = Q^T D Q`, so its kernel is exact and constant: a linear map from the change
of the occupations to the change of the +U potential, carried to the occupied-empty blocks
by the projections of the canonical orbitals on the shell. Its structure is
exchange-type, not a function of the density of each transition: between the transitions
`i -> a` and `j -> b` of one spin, its `A` element is a product of the shell overlaps of the
occupied pair `(i, j)` and of the empty pair `(a, b)`, and its `B` element one of `(i, b)`
and `(a, j)` (Dudarev form, up to the factor `U_eff`). So it enters `A - B` as well as
`A + B`, and a state with `hubbard_u` has no density-only kernel. The request follows the limits of the ground state's `hubbard_u`: `method="dft"` on a
PAW-LCAO basis, no screened hybrid
([DFT+U on molecules](#dft-u-molecules)). The test suite exercises the response with
`xc="lda"` on copper hydride and its cation. A spinor +U reference responds
too, and its excited-state force is analytic under the spinor rules
([`excited_state=`](#excited-states-surface)).

The CuH roots below come from `xc="lda"`
with the Dudarev correction on the copper d shell, U = 4 eV, a 1.46 Angstrom bond in a 9
Angstrom cell, PAW-LCAO DZP and grid spacing 0.25 Angstrom:

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[9.0] * 3)
atoms.center()
atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "DZP"},
                       grid_spacing=0.25, hubbard_u={"Cu": {"l": "d", "U": 4.0}},
                       parallelization={"threads": 2})
view = atoms.calc.get_excitations(5, tolerance=1e-8)
atoms.calc.close()
```

The first root, in eV, with the length-gauge oscillator strength of the singlets in
parentheses (the lowest five roots are completed to whole multiplets; a request takes 3.0 to
5.5 s, the SCF included, on two threads):

| | singlet | triplet |
| --- | --- | --- |
| TDA | 3.664 (0.0678) | 2.791 |
| Casida | 3.566 (0.0576) | 2.736 |

As for water, read these as what this basis, grid and box give, not as benchmarks. No
calculation without +U is frozen for this molecule, so the table says nothing about how
large the +U contribution is.

(excited-states-spinor)=
## Spinor references

A molecule whose Kohn-Sham state is a spinor has two-component orbitals that mix the spins:
`method="dft"` on a spin-orbit dataset (`paw_dataset="lda-fr"` or `"pbe-fr"`,
[PAW-LCAO bases](pseudopotentials.md)), or a start from one 3-vector of initial magnetic
moment per atom ([noncollinear moments](#noncollinear-moments)), or `method="ghf"`, two-component
Hartree-Fock. `get_excitations` follows the reference it finds, as for open shells, and solves
the two-component response of that state:

```python
from ase import Atoms
from mandacaru import Mandacaru

h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.06]], cell=[6, 6, 7])
h2.center()
h2.set_initial_magnetic_moments([[0.5, 0, 0], [0.5, 0, 0]])     # noncollinear start
h2.calc = Mandacaru(method="dft", charge=1, grid_spacing=0.4,
                    basis={"name": "PAW-LCAO", "size": "SZ"})
view = h2.calc.get_excitations(1)                               # spin is left unset
print(view.spin)                                                # "spinor"
print(view.energies, view.oscillator_strengths)
h2.calc.close()
```

What is solved:

- **The Tamm-Dancoff and the Casida forms with the adiabatic noncollinear kernel of `lda`,
  `pbe`, `pbe+rvv10`, `r2scan` or `r2scan+rvv10`:** the Hartree kernel of the charge, the PAW
  compensation pairs and the semilocal kernel of the four Pauli channels (charge and
  magnetization), the derivative of the smooth noncollinear functional of
  [the Kohn-Sham guide](#dft-noncollinear); a meta-GGA's kernel acts on the kinetic channels and
  the product-rule gradients of the change, and the rVV10 kernel on the total density. The amplitudes
  are complex: the view has one channel of spinors, `view.spin == "spinor"`, and
  `spin_squared`, `reference_spin_squared`, `one_center_hartree` and `one_center_xc` are
  `None`.
- **A screened hybrid, `xc="hse06"`, at a Kramers-unpolarized reference** (a closed shell, with
  or without spin-orbit coupling): the semilocal part, minus the fraction of the short-range
  exchange of the four spin blocks on the SCF's screened factors, plus the polarization
  kernel of the PAW spheres. A closed shell stays unpolarized under the response, so the
  charge and the three magnetization channels decouple and the three spin directions share
  one sphere kernel; without spin-orbit coupling its roots are the restricted twin's, singlets
  once and triplets three times (to 8e-13 Ha for the six lowest roots of H2). The gates ran
  on a synthetic H2 and H3 molecule without spin-orbit coupling; a spin-orbit dataset has no
  dedicated test of the hybrid response, and none of these two routes has a Python test yet.
- **Two-component Hartree-Fock (`method="ghf"`), TDHF on GHF:** the Coulomb kernel of the
  charge block and the exchange of the four spin blocks, with no grid. Its roots of a
  collinear state are the unrestricted ones to 1e-14 Ha, and those of a closed shell without
  spin-orbit coupling are the restricted singlets once and the triplets three times.
- **Complex transition moments.** `transition_dipoles` is complex, and the phase of each
  state is a convention, so read the strengths and the moduli, not the sign. The
  length-gauge and the velocity-gauge strengths are both computed.
- **Complex transition densities.** `transition_density_matrix(root)` is the `2m x 2m`
  matrix `<0| psi+_s' psi_s |n>` over the atomic basis (spin-up block first), and
  `natural_transition_orbitals(root)` gives the weights and the hole and particle spinors
  as complex columns of `2m` rows. `transition_density(root, channel, component=...)`
  samples one Pauli component (`channel=None` or 0 the charge, 1 to 3 the magnetization
  along x, y, z) as its `"real"` or `"imag"` part; the charge component's dipole with the PAW
  one-center part is the complex `transition_dipoles[root]`, real and imaginary parts alike.
- **Equal roots come as one group.** A request that would cut a group of roots closer than
  `degenerate_tolerance` is extended to the whole group, as for a multiplet, and `added`
  says by how much. Only sums over the group are meaningful, not the moment of one
  member.
- **Spin rotations are not states.** Without spin-orbit coupling a magnetized
  reference has zero-energy rotations of its spin axis. They change the reference, not its
  state. Where the rotations of `A + B` and of `A - B` are the same space (the case in which
  one spin flips) the solver removes them: they are not returned as roots and do not
  count among the transitions that bound `num_states`. Where they are not (both spins
  flip, or the magnetization is noncollinear), Casida removes them in a dense solve
  ([below](#excited-states-spinor-casida)), and the Tamm-Dancoff form solves the whole
  space without deflating them.
- **The channel-resolved methods.** `transitions(root)` lists spinor-to-spinor
  transitions with `spin=None`, in the order of ascending spinor energy; `amplitudes(root)`
  returns the complex `(X + Y, X - Y)` of the one channel, and `nto_weights(root)` the
  weights of the natural transition orbital pairs. `natural_transition_orbitals`,
  `transition_density_matrix` and `transition_density` raise `NotImplementedError`: the
  engine forms the complex two-component transition density, but the Python interface does
  not expose it yet.

The request must leave `spin` unset (a spinor reference mixes the spins) and `kernel` at
`"adiabatic"`; both raise `ValueError` otherwise. `xc="lda"`, `"pbe"`, `"pbe+rvv10"`,
`"r2scan"` and `"r2scan+rvv10"` run: the rVV10 kernel acts on the spinor total density, and the
meta-GGAs take the kernel of their four-branch lift with the paramagnetic spin-current term (the
Python tests pin spinor `pbe+rvv10` and `r2scan` on H2 against the roots of the collinear
singlet and triplet). `xc="hse06"` runs at a Kramers-unpolarized and at a magnetized
reference (on PAW-LCAO the latter takes the second variation of the spheres' vector
polarization of the short-range exchange). A spinor
reference that is not a converged projector of its own Fock matrix raises `ValueError`,
and one that is not the lowest of its symmetry (a root that is not positive) raises
`ValueError` advising to converge the spinor SCF to its lowest state.

(excited-states-spinor-casida)=
**Casida on a magnetized reference.** Without spin-orbit coupling the spin-rotation zero
modes of `A + B` and of `A - B` are the same space only where one spin flips (a
one-electron reference such as H2+), and there the Davidson solver runs on their
complement. Where both spins flip (a reference with electrons of both spins, such as H3)
or the magnetization is noncollinear, `A - B` has zero modes of its own, so the Davidson
solve of the other references does not apply. Each root has `X - Y` in the complement of
the zero modes of `A + B`, which reduces it to a symmetric eigenproblem there; the spin
rotations are not returned as roots. Up to 3000 real amplitudes (twice the occupied times
the empty spinors) `approximation="casida"` solves it densely (`iterations` on the view is
0); above, on a growing subspace kept out of those modes, the same small problem at each
step (it agrees with the dense solve to 1e-14 Ha on the bent H3, at rest and displaced).
Both take `lda`, `pbe`, `pbe+rvv10`, `r2scan` and `r2scan+rvv10` like the rest of the spinor response, and
the other rules above (a reference that is not the lowest of its symmetry raises
`ValueError`) hold. Spin-orbit coupling and a Kramers-unpolarized reference (a closed shell)
are not affected: they keep the Davidson solver.

The first-order Fock of the magnetized PBE kernel is the derivative of its potential: for
H2 with three electrons and for bent H3 it follows the potential to better than 1e-6 of its
size, spin-flip part included, and the spin-conserving roots equal the unrestricted ones to
3e-14 Ha. So a magnetized `pbe` reference without spin-orbit coupling has its forces as
well as its roots ([below](#excited-states-surface)): for H2 with three electrons the
spin-flip states follow reconverged excitation energies to 3e-10 Ha/Bohr, and on bent H3
(two up, one down) the spin-conserving state's force equals the unrestricted PBE one to
9e-11 Ha/Bohr. A fully polarized state (no minority spin: every occupied spinor along one
direction, such as H2+ with one electron) has its forces with GGA and hybrid functionals too,
on PAW-LCAO and on `NAO` ([all-electron NAO](nao.md)).

(excited-states-surface)=
## One excited state as the calculation: `excited_state=`

`get_excitations` leaves the calculation on the ground state. To run on one excited state,
give the calculator `excited_state=`, a dict. Then `get_potential_energy()` returns `E_0 +
omega`, the ground state's total energy plus the excitation energy of the root, and
`get_forces()` returns the analytic gradient of that sum (the relaxed, Z-vector Lagrangian
of the root, with no displaced calculation), so any ASE optimizer or dynamics object runs on
the excited-state surface.

```python
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("H2O")
atoms.center(vacuum=4.0)
atoms.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "DZP"},
                       grid_spacing=0.25, parallelization={"threads": 2},
                       excited_state={"root": 0, "spin": "singlet",
                                      "approximation": "tda", "track": "index"})
energy = atoms.get_potential_energy()     # E_0 + omega, eV
forces = atoms.get_forces()               # eV / angstrom
atoms.calc.close()
```

The keys, all optional:

| Key | Meaning |
| --- | --- |
| `root` | The root, **0-based among the roots of `spin`**: the index into `get_excitations(...).energies`. The default is 0 |
| `spin` | `"singlet"` (the default of a closed shell) or `"triplet"`. Leave it unset for an open-shell (spin-polarized) reference, whose roots are spin-conserving, and for a spinor reference |
| `approximation` | `"tda"` (the default) or `"casida"`: CIS and TDHF on a Hartree-Fock reference |
| `track` | `"index"` (the default) takes the root of that index at every geometry. `"overlap"` follows the state into each new geometry of a scan: of the lowest roots, up to three beyond the root the previous geometry followed, it takes the one whose transition density overlaps most with that state's, so the state keeps its character where two roots cross (its index may then change). The first geometry is picked by index |

Another key raises `ValueError`, and so does a `root` that is not an integer of at least 0 or
that lies beyond the roots of the basis; a value that is not a dict raises `TypeError`. The
kernel is the reference's adiabatic one, and the excitation solve runs at a residual
tolerance of `1e-9`. The run log's `[SCF SUMMARY]` states the root, how it was picked
(with the overlap that picked it, under `track="overlap"`), the excitation energy, the
ground-state energy, the distance to the nearest other root and the solver's residual, in
the lines `excited_state`, `excitation_energy`, `ground_state_energy`,
`nearest_root_separation` and `root_residual`; its `energy_eV` is the excited state's
([the run log](#run-log-scf-summary-excited-state)). With
`vdw="ts"` the dispersion of the ground state is added to the energy unchanged. A calculator
with `excited_state=` still returns the ground state's excitations from `get_excitations`,
and the ground-state reference's moment from `get_dipole_moment()`
([the dipole moment](#charges-dipole)).

An energy alone needs only the excitation solve. The gradient is computed the first
time forces are requested, and costs several times that solve. On a Hartree–Fock
reference (CIS, TDHF) its two-body density is held as Coulomb forms, about
$15 M^3$ bytes for $M$ basis functions (807 MB at $M = 384$ on a synthetic worst case),
and not as an $M^4$ tensor ([memory](#scalability-force-memory)); the Kohn–Sham
gradients never formed it. Measured in fresh processes on H₄ and LiH, the force run
peaks at 1.15 and 1.20 times the energy run's for Hartree–Fock and at 1.05 and 1.06
for Kohn–Sham (LDA); larger systems were not measured.

**The references that have it.** The reference is a molecule on a PAW-LCAO basis:

| Reference | `spin` |
| --- | --- |
| `method="dft"`, closed shell, `xc="lda"`, `"pbe"`, `"r2scan"`, `"pbe+rvv10"`, `"r2scan+rvv10"` or `"hse06"`, with or without `hubbard_u` | `"singlet"` or `"triplet"` |
| the same, open shell (an odd electron count, `spin=True` or `unrestricted=True`) | unset: the spin-conserving roots of both spins |
| `method="rhf"` (CIS with `"tda"`, TDHF with `"casida"`) | `"singlet"` or `"triplet"` |
| `method="uhf"` | unset |
| `method="dft"` spinor Kohn-Sham (a spin-orbit dataset or noncollinear initial moments), `xc="lda"`, `"pbe"`, `"pbe+rvv10"`, `"r2scan"`, `"r2scan+rvv10"`, or `"hse06"` at a Kramers-unpolarized reference, with or without `hubbard_u` (`hse06` without it) | unset |
| `method="ghf"`, two-component Hartree-Fock (CIS with `"tda"`, TDHF with `"casida"`) | unset |

A spinor reference has an extra rule for its forces. A
Kramers-unpolarized Kohn-Sham one (a closed shell, with or without spin-orbit coupling) has them for `lda`, `pbe`, `pbe+rvv10`, `r2scan`, `r2scan+rvv10`, and `hse06`, with `"tda"` or
`"casida"`. A magnetized one (noncollinear initial moments, or an open-shell spinor state,
a spin-orbit dataset included) has them with `xc="lda"`, `"pbe"`, `"pbe+rvv10"`, `"r2scan"`, `"r2scan+rvv10"`, or `"hse06"`. With
`"r2scan"` at a fully polarized reference (no minority spin, such as H2+ with one electron)
`NAO` has them, for a state that keeps the spin and, at `precision="float64"`, for a
spin-flip state (at `"float32"` a spin-flip state raises `ValueError`); any state on
PAW-LCAO raises `NotImplementedError` by name when
they are requested (the energy alone does not need the gradient). Where both spins flip (or the magnetization is
noncollinear), `approximation="casida"` runs as the solve above, for the energy and
the forces as for the other magnetized
references, whatever the size of the basis. Two-component Hartree-Fock (`method="ghf"`) has
them with CIS (`"tda"`) and TDHF (`"casida"`), on a closed shell with or without spin-orbit
coupling and on a magnetized reference from noncollinear initial moments.

A one-electron reference on a spin-orbit dataset (H2+ on `lda-fr`) has an exact zero mode, the
turn of its spinor into its Kramers partner. With `"tda"` a Kohn-Sham reference lists it as a
root at zero (ask for the root above it), and so does two-component Hartree-Fock at
`precision="float32"` (a root within the solve's tolerance of zero is a zero there); at float64
two-component Hartree-Fock refuses it with `ValueError` ("a non-positive root": its rounding,
-2e-16 Ha, falls below zero), and `"casida"` refuses it at either precision ("no real root").

`hubbard_u` (Dudarev or Liechtenstein) does not change these rules: a spinor +U reference has
its excited-state force wherever the same reference without +U has one, and the refusals above
hold for it too. The +U energy is quadratic in the shell occupations, and the spinor response
directions are full complex Hermitian densities, so the imaginary +U term that the collinear
gradient adds separately is already inside their spin blocks. On CuH (Dudarev on the copper 3d
shell) without spin-orbit coupling, the spinor force of a member of the lowest triplet equals
the restricted +U triplet's to 2.7e-12 Ha/Bohr, and the singlet, the Liechtenstein form and
the state-averaged triplet matched to 6e-11 Ha/Bohr or better. With spin-orbit coupling
(Dudarev) the force follows Richardson differences of the reconverged `E_0 + omega` to
1.3e-9 Ha/Bohr, and on magnetized CuH+ without spin-orbit coupling it equals the unrestricted
+U force to 2.1e-11 Ha/Bohr. The 2.7e-12 Ha/Bohr is a test of the suite; the other numbers are
one-off measurements.

**Degenerate roots.** A root within `1e-6` Ha of another has no single gradient: on a
closed-shell or open-shell reference the request raises `NotImplementedError` (a multiplet has
no single gradient). On a spinor reference the group of equal roots is the state: the
energy is the mean of its roots' energies and the forces are the mean of their gradients,
the state-averaged energy and forces.

**What raises.**

- A method other than `"dft"`, `"rhf"` and `"uhf"`: `ValueError` at construction, as for any
  option the method does not use.
- An all-electron basis: `NotImplementedError`; the gradient is the PAW-LCAO force
  contraction.
- A `PAW-LCAO` crystal: `NotImplementedError`; a crystal's excitations are `get_excitations()`.
  An all-electron (`NAO`) crystal, collinear or spinor, has `excited_state=` with forces and
  stress ([the all-electron guide](nao.md)).
- A collinear functional outside `lda`, `pbe`, `r2scan`, the rVV10 pairings (`pbe+rvv10`,
  `r2scan+rvv10`), and `hse06`: `NotImplementedError`. On a spinor reference, `hse06` runs at a Kramers-unpolarized
  reference (`lda`, `pbe`, `pbe+rvv10`, `r2scan`, and `r2scan+rvv10` also at a magnetized one).
- `spin` on an open-shell or spinor reference: `ValueError`.
- Every request that `get_excitations` refuses, since the root comes from the same solve
  ([What raises](#excited-states-refusals)).

## PAW-LCAO: the consistent kernel and what it omits

On a PAW-LCAO basis the kernel is the exact second derivative of the energy the
calculation implements, and that energy is "frozen": the one-center Hartree and
exchange-correlation terms of each atom are linearized at the reference atom. A
linear functional of the density matrix has no second derivative, so the kernel has no
one-center term. The ground state omits the second-order one-center term too, and the
response omits the same physics.
The effect is largest for excitations localized on one atom, such as lone-pair and
semicore transitions. (For `hse06` the exact-exchange part of the kernel does carry the PAW
compensation and one-center pieces of the screened factors, and a triplet's kernel carries
the linearized spin polarization of the spheres' short-range semilocal exchange; what is
omitted is the one-center Hartree and exchange-correlation response described here.)

The view reports the Hartree part of what is missing as `one_center_hartree`: the
first-order shift each root would receive from the one-center Hartree kernel. It is
not added to `energies`; adding it would make the response differ from the second
derivative of the ground-state energy. For singlets it is a small shift whose sign is
not fixed, because the one-center factors are signed: for the five lowest `lda` TDA
singlets of the water above it is positive, 0.04 to 0.10 eV, and for the five lowest
frozen CuH singlets ([r2SCAN and DFT+U](#excited-states-meta-u)) it is positive and larger,
0.1 to 0.7 eV; the sign is not fixed. For
triplets it is exactly zero, because the Coulomb-type kernel cancels between the spins.

With `xc="lda"` or `"pbe"` the view reports the exchange-correlation part next to it, as
`one_center_xc`: the first-order shift each root would receive from the one-center
exchange-correlation kernel that the same linearization omits, evaluated at the spherical
reference atom of each sphere. A singlet moves the charge of the spheres, a triplet their
magnetization and an open-shell root each spin by its own transition density, so unlike the
Hartree part it is not zero by symmetry for a triplet. It is not added to `energies`
either, for the same reason. With `r2scan` and `hse06` the exchange-correlation part is not
computed: `one_center_xc` is `None`, and the diagnostic is the Hartree part alone, a partial
estimate (the run log says which columns it carries). On an all-electron
basis (`NAO`, Gaussian) and on a Hartree-Fock state, the kernel has no PAW pieces and
`one_center_hartree` and `one_center_xc` are `None`.

A semilocal response works for every element the ground state supports. Hartree-Fock
(CIS, TDHF) needs the factored Coulomb integrals, and so it has the same limit as the
Hartree-Fock ground state on a PAW-LCAO basis: a frozen core with a partially filled
subshell is refused by name ([not yet available](#not-yet-available)).

(excited-states-limits)=
## Limits of the method and of the basis

- **Adiabatic semilocal kernels** (`lda`, `pbe`, `r2scan`) place charge-transfer excitations too
  low, and place Rydberg states poorly. The screened hybrid `hse06` does not repair this
  either: its exact exchange is short-range. Double
  excitations are absent from any adiabatic linear response.
- **Spin contamination on open shells.** An unrestricted reference is not a spin
  eigenstate, and the roots built on it inherit that: check `spin_squared` against 0.75
  (a doublet) before reading a root, and distrust the ones far above it
  ([open shells](#excited-states-open-shell)). No adiabatic response here repairs it.
- **A confined basis without diffuse functions** pushes diffuse states up. In plain DZP the
  water LUMO is unbound (+1.03 eV) and the first singlet above (7.87 eV, f = 0.032) lies above
  the ionization threshold (minus the highest occupied orbital energy, 6.57 eV): a basis
  artifact in the Kohn-Sham continuum, whose closeness to the experimental first band near
  7.4 eV is partly an accident. With `basis={"name": "PAW-LCAO", "size": "DZP", "diffuse": True}`
  ([diffuse functions](#paw-lcao-diffuse)) and 8 Å of vacuum, the LUMO is bound (-0.91 eV) and
  the first singlet drops to 6.60 eV with LDA (6.44 eV with PBE), f = 0.047, still the HOMO to
  LUMO transition; a larger box (11 Å) and a finer grid (0.20 Å) move it by under 10 meV. That
  is about 0.8 eV below experiment, the known underbinding of Rydberg-like states by adiabatic
  LDA and PBE. Converge the basis (diffuse shells) and the box before reading Rydberg or
  near-threshold states.
- **The one-center response is omitted** (above); only its first-order shifts are estimated:
  the Hartree part, and with `lda` and `pbe` the exchange-correlation part.
- **The irrep labels** are read in an eigenframe of the Abelian subgroup. A degenerate
  multiplet that the eigensolver leaves in an arbitrary frame either leaves an orbital with no
  signature (no labels at all) or gives a root that reads `"mixed"`. A spinor reference is
  labeled in an Abelian double subgroup only, which is smaller than the spin-free subgroup
  (water: `C2`, not `C2v`; [the irreps of the roots](#excited-states-irreps)).
- **Gauge.** The view carries two oscillator strengths: `oscillator_strengths` in the
  length gauge and `velocity_oscillator_strengths` in the velocity gauge. They agree
  only in a complete basis (and, for the velocity form, only for a local Hamiltonian:
  with exact exchange the nonlocal potential makes them differ too). In a finite basis
  neither is gauge-invariant, and the length form satisfies the sum rule only
  approximately. In plain DZP the two differ a lot for the first water root: the
  `lda` Casida singlet has 0.0319 in the length gauge and 0.1505 in the velocity gauge.
  That root lies in the Kohn-Sham continuum, an artifact of the basis (see above). With
  diffuse shells (8 Å vacuum) the Casida velocity strengths come within 10 to 13 % in
  amplitude, about 25 % in f, of the length ones for the first water roots, with LDA and
  HSE06 alike; a finer grid, more vacuum or a TZP basis do not close the rest, which is
  not yet attributed (the PAW one-center scheme or the angular completeness of the LCAO
  basis). Read the velocity form as good to about 25 % in f here, and judge gauge
  agreement on Casida roots: TDA velocity strengths are further off. With a density-only
  kernel the full Casida length-gauge strengths sum exactly to the bare Kohn-Sham ones
  within the basis, and the TDA strengths do not. A +U kernel is not density-only, so that
  identity does not hold with `hubbard_u`.
- **Crystals** do not run this molecular response. A semilocal adiabatic kernel gives no
  bound excitons in an insulator, so `get_excitations` on a crystal solves the
  Bethe-Salpeter equation on the screened interaction instead, for an
  insulating `lda`, `pbe`, `pbe+rvv10`, `r2scan` or `r2scan+rvv10` crystal, and returns a
  `CrystalExcitations` view. The crystal
  may be closed shell, spin-polarized or a spinor crystal, with or without spin-orbit
  coupling: the momentum matrix that gives the dipoles carries the velocity of the
  spin-orbit term. A spin-polarized crystal's excitons are the spin-conserving ones of both
  channels, coupled by the exchange, and a spinor crystal's mix the spins, so neither has a
  triplet apart: `spin="singlet"` is the whole operator. The view's `dominant` lists each
  exciton's largest transition as `(k, valence, conduction, weight)`, and
  `dominant_channels` gives the spin channel of each (0, or 1 for the second channel of a
  spin-polarized crystal). This guide has no section on it yet: the docstring of
  `Mandacaru.get_excitations` ([the API reference](#options-reference)) lists its keywords
  and what it refuses.
  `approximation="tda"` (the default) is the Tamm-Dancoff form.
  `approximation="casida"` is the coupling form: the resonant transitions couple to the
  antiresonant ones. It solves the dense operator up to 1500 transitions and uses a
  structure-preserving pseudo-Hermitian Davidson solver above 1500 transitions. A reference
  that is unstable against the coupling raises `NotImplementedError`, and the call never falls
  back to Tamm-Dancoff.
  `bands=` left out keeps every band, and the explicit operator of that window can exceed
  the memory budget: the request then raises `NotImplementedError` and the message names the
  largest `bands=(valence, conduction)` that fits (or says that not even `bands=(1, 1)`
  does). A `bands=(valence, conduction)` whose edge falls inside a degenerate multiplet raises
  `ValueError` and names the nearest windows that keep whole multiplets
  ([the rule](#real-time-band-window)). `kernel="adiabatic"` and a hybrid or DFT+U crystal raise
  `NotImplementedError`; a metallic crystal, or one with fractional occupations, raises
  `ValueError`.

(excited-states-refusals)=
## What raises

`get_excitations` refuses what it cannot compute and never substitutes another
calculation. Unknown option values raise `ValueError` and name the accepted ones.

| Request | What happens |
| --- | --- |
| Any quantum method ([the methods table](#methods-table)) | `ValueError`: the response needs a mean-field state |
| `excited_state=` on `method="ghf"` | Runs on PAW-LCAO molecules (TDHF/CIS); `hubbard_u=` with Hartree-Fock raises `NotImplementedError` |
| A spinor reference with `spin="singlet"` or `"triplet"`, or with `kernel="hartree"` or `"independent"` | `ValueError`: a spinor reference mixes the spins (leave `spin` unset); the response follows the adiabatic kernel |
| A spinor reference's `transition_density_matrix` or `natural_transition_orbitals` with `channel` other than 0 | `ValueError`: a spinor reference has one channel of spinors |
| `transition_density(..., component="imag")` of a real (closed-shell or unrestricted) reference | `ValueError`: its transition density is real |
| `transition_density(root)` (`channel=None`) of a closed-shell triplet | `ValueError`: a triplet has no charge transition density; pass `channel=0` for the spatial factor of each spin's change |
| `spin="singlet"` or `"triplet"` on an unrestricted reference (an open shell, `method="uhf"`, `spin=True` or `unrestricted=True`) | `ValueError`: an unrestricted reference has spin-conserving excitations of both spins, and the spin adaptation is that of a closed shell; leave `spin` unset |
| An unrestricted reference with no gap between the highest occupied and lowest empty orbital of one spin | `ValueError` naming the spin channel |
| `hubbard_u=` with `xc="hse06"` (`get_excitations` and `excited_state=`; [DFT+U on a hybrid](#dft-u-hybrid)) | `NotImplementedError` naming the excited states: the hybrid's SCF and forces run, its response does not |
| `hubbard_u=` where the ground state refuses it (a method other than `dft`, a basis without PAW datasets, an element or shell the dataset lacks; [DFT+U on molecules](#dft-u-molecules)) | The ground state's own error, raised when the calculation starts: no response is attempted |
| A fractional-occupation state (a degenerate or nearly degenerate frontier shell, [Occupations](#dft-degenerate-shell)), or a state that is not aufbau | `NotImplementedError` naming the fractional occupations; give the spin state explicitly instead |
| A crystal beyond an insulating semilocal, rVV10 or meta-GGA one (closed shell, spin-polarized, or spinor with or without spin-orbit coupling) solved in the Bethe-Salpeter form (`pbc`, or `load_crystal=`; [Limits](#excited-states-limits)), or `kernel="adiabatic"` on a crystal; a metal or fractional occupations are the next row | `NotImplementedError` |
| A metallic crystal, or a crystal with fractional occupations (a smearing wider than the gap), solved in the Bethe-Salpeter form | `ValueError`: the occupied manifold is defined for an insulator only |
| `approximation="casida"` on a crystal reference that is unstable against the coupling | `NotImplementedError`: the call never falls back to Tamm-Dancoff |
| A crystal's band window (every band when `bands=` is left out) whose operator does not fit the memory budget | `NotImplementedError` naming the largest `bands=(valence, conduction)` that fits, or that not even `bands=(1, 1)` does |
| A crystal's `bands=(valence, conduction)` whose edge falls inside a degenerate multiplet (levels within 2.7e-5 eV) at any k-point | `ValueError` naming the edge bands, the k-point, the splitting and the nearest windows that keep whole multiplets ([the rule](#real-time-band-window)) |
| `spin="triplet"` on a spin-polarized or a spinor crystal | `ValueError`: its excitons have no triplet apart; its operator is `spin="singlet"` |
| An unconverged SCF, or no gap between the highest occupied and lowest empty orbital | `ValueError` |
| `num_states` below 1 or above the number of occupied-to-empty transitions | `ValueError` |
| An unstable restricted reference: a Tamm-Dancoff root that is not positive | `ValueError` naming the spin and a spin-unrestricted reference (a stretched H2 triplet is an example) |
| An unstable restricted reference: a Casida root with `omega^2 < 0` | `ValueError` naming the spin and a spin-unrestricted reference; the call never returns an imaginary root or switches to `approximation="tda"` |
| An unrestricted reference that is not the lowest of its symmetry (a non-positive Tamm-Dancoff root or an imaginary Casida root) | `ValueError` advising to converge another state, for example from other initial magnetic moments |
| A solve that does not reach `tolerance` in `max_iterations` | `RuntimeError` |
| `excited_state=` where the reference has none: a `PAW-LCAO` crystal (a `NAO` crystal, collinear or spinor, `rVV10` included, has it, following its root by index), a collinear functional beyond `lda`, `pbe`, `r2scan`, the rVV10 pairings, and `hse06` (or `hse06` at a magnetized spinor reference), a root with a degenerate partner (not a spinor reference), the `r2scan` forces of a fully polarized spinor reference (no minority spin) on PAW-LCAO, or for a spin-flip state at `precision="float32"` (`ValueError`) | `NotImplementedError`, and `ValueError` for a method other than `dft`, `rhf`, `uhf` and `ghf` ([`excited_state=`](#excited-states-surface)) |

## The run log

Each call appends one `[EXCITED STATES]` block to the log (`txt=` or `trace=True`): the
request, the solver's record and one row per root; on a PAW-LCAO Kohn-Sham state it adds a
`one_center_<unit>` column (the Hartree diagnostic) and, with `lda` or `pbe`, a
`one_center_xc_<unit>` column next to it; on an open shell it adds the
reference's `<S^2>` and a `spin_squared` column, and each transition carries its spin,
as in `3a->5a` (alpha) or `2b->4b` (beta). An `operator_work:` line after
`operator_applications` counts the pair products and grid work of the solve, and an `irreps:`
line after it names the subgroup, the transitions each irrep holds and how the operator was applied, or why there are
no labels, and when there are labels an `irrep` column before `transitions` gives each
root's irrep ([the irreps of the roots](#excited-states-irreps)). It does not repeat the ground-state
energy or the orbital energies, which `[SCF SUMMARY]` and `[SCF SETUP]` own
([the run log](#run-log-excited-states)).

## Scientific references

The bibliography registers these records (`mandacaru.utils.bibliography`); each is marked
unverified there, so check one against the journal before relying on it in a manuscript.

- Runge and Gross, *Physical Review Letters* **52**, 997 (1984),
  [doi:10.1103/PhysRevLett.52.997](https://doi.org/10.1103/PhysRevLett.52.997)
  (`RungeGross1984`): the foundation of time-dependent DFT.
- Casida, in *Recent Advances in Density Functional Methods, Part I*, World Scientific
  (1995), pp. 155-192 (`Casida1995`): the response equations of `approximation="casida"`.
- Hirata and Head-Gordon, *Chemical Physics Letters* **314**, 291 (1999),
  [doi:10.1016/S0009-2614(99)01149-5](https://doi.org/10.1016/S0009-2614(99)01149-5)
  (`HirataHeadGordon1999`): the Tamm-Dancoff approximation.
- Stratmann, Scuseria and Frisch, *Journal of Chemical Physics* **109**, 8218 (1998),
  [doi:10.1063/1.477483](https://doi.org/10.1063/1.477483)
  (`StratmannScuseriaFrisch1998`): the paired Davidson solver of the Casida equations.
- Martin, *Journal of Chemical Physics* **118**, 4775 (2003),
  [doi:10.1063/1.1558471](https://doi.org/10.1063/1.1558471) (`Martin2003`): natural
  transition orbitals.
