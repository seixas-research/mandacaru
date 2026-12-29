(nao-ae)=
# All-electron numerical atomic orbitals (NAO-AE)

`basis="NAO-AE"`, the default basis of `Mandacaru`, selects an **all-electron numerical atomic orbital** basis:
every function is a numerically tabulated radial part times a spherical harmonic,
generated for each element by solving one-dimensional radial problems. Like every
other family it carries no tabulated basis-set data.

```python
from mandacaru import Mandacaru

Mandacaru(method="rhf", basis={"name": "NAO-AE", "size": "DZP", "onset": 3.0})
```

The dictionary accepts `size`, `diffuse`, `onset`, `width`, `scale`, `extra`,
`linear_dependence_tol`, `tail_norm`, `valence_tail`, `reference_functional`, `points`, `r_max`,
`integration_level` and `relativity`, and nothing else. `onset` and `width` are in ångström; `points` and
`r_max` set the radial grid of the reference atom (a heavy element gets more
points automatically, so that the 1s core, of width $1/Z$, spans several steps: $Z h \le 0.05$,
which leaves oxygen and lighter atoms at 4000 points; at $Z h \le 0.1$ the energy of zinc in the
basis moved by 5 mHa when the table doubled). The nonrelativistic reference atom is
solved on a mapped grid with a point nucleus, so its total energy is converged (the free-atom
local-density energies of hydrogen to krypton agree with the NIST atomic reference tables, which
use Vosko-Wilk-Nusair correlation, to 0.13 mHa), and so are its PBE and r2SCAN energies
(`atom::solve_converged` evaluates every functional on the mapped nodes: neon and zinc agree to
0.2 mHa between 2000 and 16000 points, where the uniform grid was 59 mHa (PBE) and 78 mHa (r2SCAN)
off for zinc at 4000). The table of an $s$ function takes its value at the
nucleus from the cubic through the first four nodes. With these the all-electron total energy of
the free atoms in the basis (closed shells, local density, DZP) is within 1 mHa of the radial
solver at integration level 1 and 0.3 mHa at level 2 (level 1, in mHa above the radial value: Ne 0.37,
Ar 0.08, Ca 0.17, Zn 0.45, Kr 0.66). Neither the angular degree nor the multipole order matters
for a spherical atom: what limits the energy is the radial rule, which has $45 + 12p + 40(p-2)$
shells at level 1 ($p$ the period; $p \le 2$ keeps $45 + 12p$), $70 + 18p + 45(p-2)$ at level 2.
With this grid and the table step above, the PBE equilibrium bond lengths from the analytic force
(DZP, level 1, `onset` 3 Å, `valence_tail` 0.01) are 2.384 Å for NaCl, 2.332 Å for Br$_2$
(scalar-relativistic) and 2.134 Å for Cu$_2$ (scalar-relativistic) with the local-density reference atom the
bond example uses; through `Mandacaru` with ASE
(`fmax` 0.01 eV/Å, `grid_spacing` 0.3) they are 2.383 Å (NaCl), 2.343 Å (Br$_2$) and 2.141 Å (Cu$_2$), and with
`TZ2P` 2.370, 2.292 and 2.129 Å. The two scalar-relativistic values moved up by 0.010 and 0.007 Å (`DZP`)
and 0.016 and 0.011 Å (`TZ2P`) when the reference atom of a PBE calculation became the scalar-relativistic
PBE atom instead of the local-density one (2.332, 2.134, 2.276 and 2.118 Å before); NaCl, which is not
relativistic, did not move.
`relativity="scalar"` is a scalar-relativistic calculation. The shells of the reference atom come
from its scalar-relativistic radial equation, and the kinetic operator of the molecule or crystal
is the atomic ZORA operator $T = \tfrac12\,\mathbf p\cdot k(\mathbf r)\,\mathbf p$ with
$k = 1/(1 - V_\mathrm{at}/2c^2)$, where $V_\mathrm{at}$ is the superposition of the free atoms'
effective potentials (their lattice images in a crystal), so there is no gauge problem of the full
potential. The matrix is formed on the atom-centered grid; forces and stress differentiate the
kernel through the atom positions analytically, in `float64` and `float32`. The kinetic energy
density of a meta-GGA stays the plain one. The default `"none"` is the Schrödinger atom and is
unchanged. Unscaled ZORA overbinds the core (zinc: the relativistic lowering of the total energy is 25 Ha
against 17 Ha from the radial equation); the excess is a constant of the atom, so use differences
(bond lengths, binding energies) between runs of one setting, not absolute total energies.

The **scaled ZORA** correction removes most of that overbinding with no fitted constant. From the
converged orbitals, $S_i = \int \frac{k^2}{4c^2}\,|\nabla\psi_i|^2$, the scaled levels are
$\varepsilon_i/(1+S_i)$ and the total energy gains $-\sum_i f_i\,\varepsilon_i S_i/(1+S_i)$.
`result.scaled_zora()` returns them (Hartree). Zinc, LDA, `SZ`: the relativistic lowering of the
total energy is $-25.16$ Ha unscaled, $-16.36$ Ha scaled, $-17.36$ Ha from the radial scalar
equation, which the scaled value was not fitted to. The forces and stress follow the unscaled ZORA
energy, not the scaled one, and the SCF is the unscaled one; the scaled energy is a post-SCF
property. The `float64` and `float32` runs both provide it, for restricted and collinear spin
states of molecules, and on a crystal (`result.scaled_zora()` holds the scaled levels of every
k-point and the correction; zinc in a 12 Bohr cell: 8.79 Ha against 8.80 Ha of the isolated atom).

(nao-ae-integration)=
## How the integrals are formed

The basis is **not** integrated on the uniform Cartesian grid that `grid_spacing`
sets: no uniform grid resolves the nuclear cusp of a second-row atom, and the
total energy would not converge. The overlap, kinetic, nuclear-attraction,
Hartree and exchange-correlation matrices and the two-electron integrals are
formed on an **atom-centered grid**: for every atom a radial Gauss-Chebyshev rule
in a mapped coordinate times an angular Lebedev rule, weighted by smooth cell
functions that partition space among the atoms. The nuclear attraction is
integrated against the exact $-Z/r$. The Hartree potential is a **partitioned
multipole** expansion: the density is split by the cell functions, each part is
expanded in real spherical harmonics about its atom, the radial Poisson equation
of every $(l, m)$ is solved on that atom's radial nodes, and the potential at any
point sums the interpolated radial functions. `integration_level` (0 coarse, 1
default, 2 fine) sets the radial and angular sizes and the highest multipole.
`Mandacaru(grid_spacing=...)` is ignored for this basis: no uniform grid is built
for the calculation, and no energy, force, charge, moment or excitation depends on
it (the run log says so). A uniform grid exists only for sampled output
(densities, orbitals, the kinetic energy density, the ELF, transition fields,
the LDOS, Bader basins), and each of those methods takes its own `grid_spacing=`
(Angstrom) or `grid=`. The default is 0.2 Angstrom over the cell, or over a box
padded by 4 Angstrom around a molecule without a cell; a `grid=` given to the
constructor replaces that default.

The scheme follows Delley, J. Chem. Phys. 92, 508 (1990), Becke, J. Chem. Phys. 88,
2547 (1988), Stratmann, Scuseria and Frisch, Chem. Phys. Lett. 257, 213 (1996),
Treutler and Ahlrichs, J. Chem. Phys. 102, 346 (1995) and Havu et al., J. Comput.
Phys. 228, 8367 (2009).

(nao-ae-levels)=
### Integration levels and multigrid

The three levels set, for an atom of period $p$ (all radial counts are Treutler and
Ahlrichs `M4` Gauss-Chebyshev nodes, the same Becke-Stratmann partition at every
level):

| level | radial nodes | Lebedev degree (points) | highest multipole $l$ |
| --- | --- | --- | --- |
| 0 | $30+8p$ | 23 (194) | 8 |
| 1 (default) | $45+12p+45\max(p-2,0)$ | 29 (302) | 10 |
| 2 | $70+18p+45\max(p-2,0)$ | molecules 47 (770); crystals 71 (2592) | 14 up to neon, 16 beyond |

A crystal at level 2 uses the product rule of degree 71 (Gauss-Legendre in $\cos\theta$,
36 nodes, times 72 azimuths), not Lebedev 47. The walls of the confined functions of an
atom's many neighbors cross its spheres with a width of only `width` (1 Å), and the
second derivative of the energy, which a frozen phonon or a force-based relaxation of a
soft mode needs, converges slowly there. Errors against a dense product rule (SZ, PBE;
largest force error in Ha/Bohr, frozen-phonon frequency error):

| Be chain (two-atom cell) | level 1 | Lebedev 47 | product 71 (level 2) |
| --- | --- | --- | --- |
| longitudinal | 9e-3, -56 % | 7e-4, -14 % | 7e-5, -0.1 % |
| transverse | 7e-3, +26 % | 1e-3, +8 % | 4e-5, -0.3 % |

Molecules converge already (H$_2$O, N$_2$, HBr: forces within 6e-5 Ha/Bohr, frequencies
within 0.2 % at level 2 with Lebedev 47) and keep it. A crystal whose space group has
3-fold rotations that the product rule does not map onto itself (a cubic crystal) is
reduced by the 16 operations it keeps, not by all 48. Level 1 (the default) is not
converged for such derivatives: use level 2 for phonons and soft-mode searches of a
crystal. The cell function is not the cause (its sharpness does not change the angular
error), nor is the multipole cutoff; softer walls (`onset=4`, `width=3`) converge at
degree 47.

The count of level 0 has no heavy-atom shells ($40(p-2)$ extra at level 1). One
multipole cutoff serves a whole system, the largest of its atoms. In
`precision="float32"` level 2 keeps the cutoff at 12: with 14 or 16 the SCF of a
scalar HBr does not converge, and its float32 energies are 0.1 to 0.2 eV from the
float64 ones at any of these cutoffs.

**Accuracy.** Error against a finer reference grid (radial twice level 2, degree 47,
$l_\text{max}=20$), DZP, PBE, float64, energy per atom in eV and the largest force
component error in eV/Å (CPU seconds, two threads):

| system | level 0 | level 1 | level 2 |
| --- | --- | --- | --- |
| H$_2$O | 9e-3, 0.20 (4) | 5e-3, 0.027 (12) | 2e-4, 0.005 (90) |
| N$_2$ | 3e-2, 0.096 (2) | 1e-2, 0.008 (4) | 5e-4, 0.004 (22) |
| HBr | 0.18, 0.60 (5) | 4e-2, 0.058 (10) | 4e-3, 0.006 (70) |
| LiH | 5e-3, 0.031 (2) | 5e-4, 0.010 (5) | 3e-4, 0.0002 (28) |

The level-2 multipole cutoff is what keeps its forces below those of level 1. The
largest force error of level 2 against the cutoff, in eV/Å:

| system | $l_\text{max}=12$ | 14 | 16 |
| --- | --- | --- | --- |
| H$_2$O | 0.0079 | 0.0046 | 0.0034 |
| N$_2$ | 0.0113 | 0.0036 | 0.0007 |
| HBr | 0.088 | 0.034 | 0.0055 |

It is set by the cells of the atoms next to a dense core: a lower cutoff on the H
atoms alone is as wrong as a lower cutoff everywhere or worse (HBr 0.19 eV/Å). The
cutoff is not a user option.

For crystals, level 2 against a product rule of degree 119: LiH 2e-5 eV per cell and
1e-6 Ha/Bohr, an H$_2$ cube 7e-5 eV and 4e-6 Ha/Bohr (with Lebedev 47 the two were
2.4e-4 and 2e-3 eV). It costs 3 to 4 times the CPU time of the Lebedev 47 rule. Levels
0 and 1 below were measured against the radial-doubled level 2 with $l_\text{max}=16$:
LiH (PBE, SZ, $\Gamma$) 2e-2, 0.18 / 3e-3, 0.058 / 1e-4, 8e-4 eV per atom and
eV/Å (stress 1e-3, 5e-4, 1e-4 eV/Å$^3$); an H chain (LDA, DZP, 4 k) is within 2e-4 eV
per atom at every level, forces 9e-3, 8e-4, 2e-4. A rigid translation of a molecule
changes neither energy nor force (below $10^{-10}$), since the grid moves with the
atoms: there is no egg box. The reference itself is uncertain by about 3e-4 eV per
atom (N$_2$, H$_2$O) and 6e-3 (HBr), from its radial and angular convergence.

**Rigid rotation.** The angular rules stay in the lab frame (a molecule with a point
group turns them into its own frame), so turning the atoms (and the cell) does change
the result. Turned by 30° about (1, 2, 3), with the forces turned back, the changes
per atom (eV) and in the largest force component (eV/Å) are the following; they do not
depend on the multigrid mode.

| system | level 0 | level 1 | level 2 |
| --- | --- | --- | --- |
| H$_2$O, bent and distorted (PBE, DZP) | 2e-4, 0.16 | 2e-4, 0.009 | 2e-5, 0.004 |
| H chain (LDA, DZP) | 2e-5, 2e-3 | 1e-5, 3e-4 | 9e-6, 1e-4 |
| H$_2$ layer (LDA, DZP, 2 x 2 k) | 2e-3, 6e-3 | 7e-4, 3e-3 | 1e-5, 1e-4 |

The level-2 rows of the chain and the layer were measured with Lebedev 47. With the
degree-71 rule of level-2 crystals, an H chain and an H$_2$ layer (DZP) change by at
most 1e-6 eV per atom and 5e-5 eV/Å on the same turn.

For H$_2$O and the chain this is below the error of the level itself. For the layer it
is about the size of that error (levels 0 and 1 differ from level 2 by 2e-3 and 5e-4
eV per atom): use level 2 to compare differently oriented cells of a sparse system.
(The DZP layer at level 2 was rotated with $l_\text{max}=12$; in SZ the cutoffs 12
and 14 give the same rotation change, 3e-5 eV per atom and 1e-4 eV/Å.)

**Multigrid.** `scf_options={"multigrid_scf": ...}` for a molecule and
`periodic_scf_options={"multigrid_scf": ...}` for a crystal choose how the SCF
reaches the target grid; the level-0 grid shares the basis, so the Fock matrices of
both grids live in the same orbital space and nothing is interpolated between them.
Every mode converges to the single-level answer (differences in this table's tests:
below $10^{-9}$ eV and $10^{-7}$ eV/Å for molecules, $3\times10^{-5}$ eV/Å for a
crystal at its default tolerance).

- `"off"`: single level.
- `"cascadic"`: converge on level 0, finish on the target grid.
- `"vcycle"`: each cycle makes one Fock build on the target grid and solves
  $F_0[D] + (F - F_0)$ self-consistently on level 0; its fixed point is that of the
  target grid. A cycle that stops contracting finishes with target-grid DIIS.
- `"auto"` (default): the V-cycle at level 2, single level below (spinor runs stay
  single level under `"auto"`).

CPU seconds (two threads, one run each on a loaded machine: compare within a row),
with the number of Fock builds on the target grid in parentheses:

| system, level 2 | off | cascadic | vcycle |
| --- | --- | --- | --- |
| H$_2$O (DZP) | 110 (15) | 89 (9) | 57 (3) |
| N$_2$ | 33 (11) | 30 (7) | 27 (3) |
| HBr | 92 (15) | 76 (10) | 61 (4) |
| O$_2$ (triplet) | 42 (24) | 31 (8) | 28 (3) |
| H chain (LDA, 4 k) | 56 (6) | 38 (3) | 32 (2) |
| fcc Al (PBE, SZ, 3 k mesh, smeared) | 90 (6) | 67 (3) | 70 (3) |

At level 1 (H$_2$O) the gain is small: 12.8, 11.4 and 11.1 s.

An explicit mode also runs with a hybrid functional, a solvent, `+U`, a warm start, a
density restart and spinors, on molecules and crystals, and reaches the single-level
answer. CPU seconds off, cascadic, V-cycle at level 2: solvent H$_2$O 176, 179, 93;
`+U` H$_2$O 92, 70, 48; spin-orbit HBr 34, 29, 18; spin-orbit H chain 34, 28, 30;
`+U` crystal 54, 34, 28; solvated crystal 761, 362, 369. Hybrids gain nothing at
level 1: H$_2$O PBE0 55, 58, 58 s (the exact-exchange pair matrix of the target grid
serves both grids) and LiH PBE0 crystal 68, 58, 68 s (exact exchange is rebuilt in
every Fock build of both grids). The run log names such a reason. A run with nothing
to coarsen (Hartree-Fock, `integration_level` 0, the reference of an excited state)
stays on the target grid and the run log says why.

**Nested grids.** A coarse radial rule whose nodes are every other node of the fine
one ($n_\text{fine}=2n_\text{coarse}+1$) was measured with the same systems: the
number of target-grid builds does not drop (one more in two crystal cases) and the
CPU time is not lower, because no grid quantity is transferred between the levels and
the coarse grid is larger. The Lebedev rules are not subsets of one another. Levels
0, 1 and 2 are kept.

## What "all-electron" means here

The **minimal basis is the atom itself**. A spherical, self-consistent LDA atom
provides the effective potential $v_\text{free}(r)$, and *every* occupied shell
$(n, l)$, core shells included, is re-solved as a bound state of the
basis-defining potential. A lanthanide or an actinide also takes one empty 5d or 6d
function: its atom fills $f$ by the aufbau rule, and the solid's $d$ shell would otherwise be
missing (on La the function lowers the LDA energy by 2.3 eV in `SZ`). The
basis-defining potential is

```{math}
v_\text{basis}(r) = v_\text{free}(r) + v_\text{cut}(r).
```

Oxygen therefore brings its own 1s, 2s and 2p; nothing is pseudized and nothing
is frozen at the basis level.

## Localization by a smooth wall

NAO-AE localizes orbitals with an
*exponential wall* that is exactly zero up to an **onset** $r_0$, rises
smoothly, and diverges at $r_0 + w$:

```{math}
v_\text{cut}(r) = s\,\frac{\exp\!\big[-w/(r - r_0)\big]}{(r_0 + w - r)^2},
\qquad r_0 < r < r_0 + w .
```

All derivatives vanish at the onset, so an orbital is untouched inside $r_0$ and
its tail is bent to zero over the width $w$ without a kink. Every function is
**strictly zero** beyond $r_0 + w$, and its radial interpolant arrives there with zero slope, so
the energy stays continuous as a grid point crosses the wall and the forces are its derivatives,
for tight walls too (an H$_2$ chain with walls at 2.5 to 6 Bohr: force and central difference
agree to 5e-7 Ha/Bohr). The defaults are `onset=3.0` and `width=1.0`
Å; the cell must reach at least `onset + width` beyond every atom, or the
functions are truncated by the box rather than by the wall. `valence_tail=0.01` (the
default; 0 or `None` switches it off) moves the onset out, for an element whose outermost
free-atom shell is so diffuse that the onset would squeeze it, to the radius beyond which
that shell holds less than 1 % of its charge. This keeps the level shift of every valence
shell under 5 mHa; at 3.0 Å the 2s of lithium is lifted by 29 mHa and the bond of Li$_2$
is 0.07 Å too short. An element whose shells already fit inside the onset keeps it, so its
basis does not change.

`reference_functional` (default `None`) names the functional of the reference atom the radial
functions come from. Unset, a calculation takes the atom of its own functional: `lda` for a
local-density calculation, `pbe` for a PBE, r2SCAN or hybrid one (a meta-GGA atom has no wall)
whether the basis is scalar-relativistic or not (the scalar-relativistic gradient atom is solved
on the mapped grid with its finite nucleus: the potential of the gradient functional is smoothed
over about three nodes where the finite nucleus makes it ripple; carbon, copper and gold converge
in 15 to 20 iterations). The orbitals of a
local-density atom leave a PBE free atom 2.9 mHa (neon) and 6.0 mHa (zinc) above the radial PBE
atom; the orbitals of the PBE atom bring that to 0.4 and 0.8 mHa (DZP, level 1).

The total energy of the scalar-relativistic PBE free atom (radial solver, 4000, 8000 and 16000
points, hartree) converges as the square of the step, as the local-density one does: silicon
-289.7045, -289.6984, -289.6968 (limit -289.6963; the recipe grid it replaces gave -289.7112,
-289.6999, -289.6971) and copper -1653.318, -1653.268, -1653.256 (recipe grid -1653.376, -1653.284,
-1653.260), so at the default 4000 points the error is about half of what it was. The relativistic
shift of the carbon total energy is -9.0 mHa for the local-density atom (NIST table: -8.4 mHa)
and -8.6 mHa for PBE.

## Basis sizes: hydrogen-like functions sized from the atom

Radial and angular flexibility come from **hydrogen-like functions**, bound
states of $-z/r + v_\text{cut}(r)$ whose effective charge $z$ sets their size.
The value is derived from the atom rather than tabulated: a hydrogen-like
$(n, l)$ state has mean radius

```{math}
\langle r \rangle = \frac{3n^2 - l(l+1)}{2z},
```

so $z$ is chosen to give the function a prescribed extent relative to the
valence shell's own $\langle r \rangle$. The size is named as in the `NAO` family:
`size` is one of `SZ`, `SZP`, `DZ`, `DZP`, `DZ2P`, `TZ`, `TZP`, `TZ2P`, `QZ`, `QZP`, `QZ2P`
(case-insensitive; default `"DZP"`) or an `(n_zeta, n_polarization)` pair. The letters give the
number of radial functions per valence channel (single, double, triple, quadruple zeta) and the
number of polarization shells (`P`: one, `2P`: two):

| Part | Functions added |
| :--- | :--- |
| `SZ` (first zeta) | nothing beyond the all-electron minimal basis, the occupied shells of the confined atom |
| second zeta | one function per valence channel with one more node than the valence shell, at twice its extent |
| third zeta | one **contracted** function per valence channel at 0.6 of the valence extent |
| fourth zeta | one function per valence channel at 1.4 of the valence extent |
| first `P` | one nodeless polarization shell at $l_\max + 1$, as compact as the valence shell |
| second `P` | one more polarization shell, at $l_\max + 2$, at the valence extent |

The radii of the third and fourth zeta and of the second polarization shell were chosen by
measurement, among the alternatives tried (fourth zeta at 0.4, 1.4, 3 and 4 times the extent;
second polarization shell at $l_\max + 2$ and at $l_\max + 1$ with 0.6, 0.8 and 1.5 times the
extent), by the total energy of N$_2$ and NaCl (LDA, integration level 1). The sizes are nested:
every added zeta or polarization shell lowers the energy (N$_2$ at its own LDA bond length, in
hartree: SZ -108.4616, SZP -108.5476, DZ -108.6209, DZP -108.6760, DZ2P -108.6802,
TZ -108.6316, TZP -108.6859, TZ2P -108.6889, QZ -108.6331, QZP -108.6870, QZ2P -108.6901) and
the bond length converges (N$_2$ 1.291, 1.180, 1.136, 1.111, 1.106, 1.119, 1.099, 1.097, 1.119,
1.099, 1.097 Å in that order).

NaCl (PBE, integration level 1, `onset` 3 Å, `valence_tail` 0.01, equilibrium from the analytic
force to better than 2e-5 Ha/Bohr; total energy in hartree at the own bond length, bond length
in Å) follows the same order, the energy falling monotonically with every added shell:

| Size | SZ | SZP | DZ | DZP | DZ2P | TZ | TZP | TZ2P | QZ | QZP | QZ2P |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $E$ (Ha) | -622.2470 | -622.2697 | -622.2580 | -622.2742 | -622.2809 | -622.2693 | -622.2817 | -622.2856 | -622.2761 | -622.2869 | -622.2900 |
| $r_e$ (Å) | 2.473 | 2.366 | 2.464 | 2.384 | 2.360 | 2.438 | 2.382 | 2.370 | 2.438 | 2.387 | 2.378 |

The first polarization shell shortens the bond by 0.05 to 0.11 Å, the second by 0.01 to 0.02 Å;
a further zeta changes it by 0.006 Å (one polarization shell) to 0.01 Å (two), and the bond does
not converge monotonically (2.360, 2.370, 2.378 Å at `DZ2P`, `TZ2P`, `QZ2P`). With the scalar-relativistic treatment
the bond is 0.010 Å shorter (`DZP` 2.374 Å, `TZ2P` 2.360 Å; energies -624.8474 and -624.8594 Ha).

When an inner shell of higher angular momentum is valence (the 3d shell of a transition metal or
of a post-transition element), the first `P` also adds the polarization function of the **outermost**
shell: a p function (at the radius of the outer s shell) for Sc to Zn, Y to Cd and the elements
from lanthanum to mercury, a d function for Ga to Kr, In to Xe and Tl to Rn. Without it Br₂ was
0.09 Å too long at the PBE level (2.426 Å against 2.338 Å) and these metals had no valence p
function. Elements up to calcium, rubidium, strontium, cesium and barium are unchanged.

(nao-ae-diffuse)=
## Anions: diffuse shells

The default wall (onset 3 Å, width 1 Å) cuts the tail of an anion, whose extra electron sits far
from the nucleus. `diffuse` (0, 1 or 2; default 0) adds that many **diffuse shells**: nodeless
hydrogen-like $s$, $p$ and $l_\max$ functions (for hydrogen, $s$ and $p$) sized at 3 and 5.4 times
the outermost valence radius, each in a wall of its own that starts at five times its radius, as far
out as the radial grid `r_max` allows, so that the tail is not cut. The extra functions are
orthonormalized with the others, so every shell lowers the energy and a neutral atom whose density
does not reach them is not changed. The reference atom stays the neutral one: the shells are
variational, so the anion's own tail is found by the SCF, and the energy of F⁻, Cl⁻ and H⁻ is
converged to within 1 mHa by two shells (a charged reference atom was not needed). A crystal takes
the same key (the cell functions of a diffuse shell are summed over the lattice images with the
longer range).

`diffuse=3` is refused: the local and gradient approximations leave an anion unbound (the highest
level of F⁻ is above zero: +0.043 Ha with LDA and +0.049 Ha with PBE at two shells), and a third
shell only describes free-electron states, for which the SCF does not converge.

Measured with `DZP`, integration level 1, the default `valence_tail`, atoms in a 24 Bohr box
(total energy of the anion in hartree; the electron affinity is the energy of the neutral
atom minus that of the anion):

| Ion | `diffuse=0` | `diffuse=1` | `diffuse=2` | affinity at 0, 1, 2 (eV) | highest level at 2 (Ha) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| F⁻ (LDA) | -99.22982 | -99.26035 | -99.26113 | 3.31, 4.14, 4.16 | +0.043 |
| Cl⁻ (LDA) | -458.77756 | -458.80565 | -458.80661 | 3.13, 3.89, 3.91 | +0.003 |
| H⁻ (LDA) | -0.48120 | -0.51423 | -0.51502 | 0.07, 0.97, 0.99 | +0.038 |
| F⁻ (PBE) | -99.77572 | -99.80785 | -99.80871 | 3.07, 3.94, 3.96 | +0.049 |
| Cl⁻ (PBE) | -460.07085 | -460.10289 | -460.10412 | 2.87, 3.72, 3.75 | +0.008 |
| O⁻ (PBE) | -75.03997 | -75.06900 | not converged | 1.14, 1.92, - | |

Neon (`diffuse=2`) lies 7e-6 Ha below its energy without the shells. The affinities of the
semilocal functionals are above the measured ones, which are (NIST Chemistry WebBook, ion energetics
pages, downloaded 2026-12-22) 3.401191 eV for fluorine, 3.6127 eV for chlorine, 1.439157 eV for
oxygen, 1.82767 eV for the hydroxyl radical and 0.75497 eV for hydrogen: the self-interaction error of
LDA and PBE is the cause, not the basis, since the energy no longer moves with the shells. O⁻ at the
second shell of `DZP` does not converge (its down-spin 2p shell is degenerate and aufbau oscillates; use
`diffuse=1` or a smeared occupation); with `TZ2P` it does (affinity 1.47, 2.17, 2.22 eV at 0, 1, 2 shells,
LDA; F⁻ 3.37, 4.16, 4.17 eV; Cl⁻ 3.49, 3.90, 3.92 eV).

### Electron affinities of O and OH against the measured values

The affinities below are adiabatic: the energy of the neutral minus that of the anion, each at its
own equilibrium bond length (OH and OH⁻ from the analytic force, integration level 1, `onset` 3 Å,
`valence_tail` 0.01, the free atoms in a 24 Bohr box), in eV, for 0, 1 and 2 diffuse shells. The
measured values are the NIST Chemistry WebBook ones (ion energetics pages, downloaded 2026-12-22):
1.439157 eV for O and 1.82767 eV for OH.

| Species | functional, size | `diffuse=0` | `diffuse=1` | `diffuse=2` | measured |
| :--- | :--- | :--- | :--- | :--- | :--- |
| OH | LDA, `DZP` | 1.567 | 2.431 | no SCF for OH⁻ | 1.82767 |
| OH | LDA, `TZ2P` | 1.649 | 2.454 | no SCF for OH⁻ | 1.82767 |
| OH | PBE, `DZP` | 1.336 | 2.210 | no SCF for OH⁻ | 1.82767 |
| OH | PBE, `TZ2P` | 1.376 | 2.215 | no SCF for OH⁻ | 1.82767 |
| O | LDA, `TZ2P` | 1.473 | 2.173 | 2.215 | 1.439157 |
| O | PBE, `TZ2P` | 1.158 | 1.915 | no SCF for O⁻ | 1.439157 |

The first diffuse shell is what makes the anion: without it the wall cuts the extra electron and
the affinity is 0.7 to 0.9 eV low (OH⁻ at `DZP`, LDA: the anion falls by 0.0325 Ha, the neutral by
0.0007 Ha). The second shell changes O⁻ by 0.04 eV where it converges. The affinities that
the basis converges to (one shell) are above the measured ones by 0.6 eV (OH, LDA) and 0.4 eV (OH,
PBE), 0.7 eV (O, LDA) and 0.5 eV (O, PBE): the semilocal functionals bind the extra electron too
strongly, as for F⁻ and Cl⁻ above, which is the functional, not the basis (the energy no longer
moves with the shells, and `TZ2P` over `DZP` changes OH at one shell by 0.02 eV).
With two shells the SCF of OH⁻ and of O⁻ (PBE) does not converge: the highest level of the anion
is above zero and the second shell only adds free-electron states, as for `diffuse=3` above.

`extra=[(n, l, z), ...]` adds explicit hydrogen-like functions for full control.
Within each $l$ channel the functions are **Gram–Schmidt orthonormalized**
(minimal first, then the most compact added functions), and a candidate whose norm
after projection falls below `linear_dependence_tol` (default `1e-4`) is dropped.
Added functions are also shortened until at most `tail_norm` (default `1e-4`) of
their norm lies beyond the onset, so compact functions stay compact.

## What to expect

- `SZ` is the smallest, cheapest basis (one radial function per occupied
  subshell of the atom); `DZP` is the sensible default.
- Hartree-Fock, LDA, GGA, meta-GGA, the global hybrids (`pbe0`, `b3lyp`) and the
  range-separated hybrid `hse06` run on the atom-centered grid, restricted and
  unrestricted, at both precisions. The exact exchange is formed from the pair
  densities of the grid; the short-range part of `hse06` uses the error-function
  kernel of the multipole expansion. Real-time propagation and a uniform vector
  potential run for the density functionals and the hybrids (the complex density
  enters the density functionals through its real part and the exact exchange
  with its imaginary part; a meta-GGA sees the gauge-invariant kinetic density of the
  current of the imaginary part, which a uniform vector potential leaves unchanged).
  The Hartree-kernel real time freezes the exchange-correlation matrices of the
  reference. The rVV10 pairings (`pbe+rvv10`, `r2scan+rvv10`,
  `hse06+rvv10`) run as an energy and with analytic forces: the correlation is summed over every pair of
  atom-centered points of the coarsest rule (`integration_level` 0, whatever the level of
  the rest; its kernel is at least 1.4 bohr wide, and H₂ at level 1 agrees with the
  level-0 sum to the printed digits), and equals the uniform-grid evaluation of
  the same functional to $2\times10^{-5}$ of its value on a smooth density. Its force
  adds the orbital-motion term of the potentials, the partition-weight and
  point-motion terms of the coarse rule and the distance derivative of the pair kernel
  (H₂ and LiH agree with a central difference to $3\times10^{-6}$ Ha/Bohr).
- Excitations and response take the Fock matrices and the energies of the atom-centered
  SCF, so the reference is stationary. The Hartree and the semilocal exchange-correlation
  kernels of an LDA, GGA or hybrid reference (restricted or unrestricted) are the exact
  second derivative of that energy: the multipole Hartree map and the point kernel of the
  atom-centered grid, so the poles do not depend on `grid_spacing`; so do those of a meta-GGA
  (the kinetic-density term of its point Hessian), the rVV10 nonlocal correlation of a closed-shell
  or unrestricted reference (the exact second derivative of its pair-sum energy on the coarse rule
  the SCF sums it on: the LiH pole of `pbe+rvv10` no longer moves between `grid_spacing` 0.6 and
  0.4 by more than $10^{-3}$ eV, where the uniform-grid kernel moved it 0.15 eV between 0.45 and
  0.30) and, for a spinor reference with a gradient functional, the noncollinear kernel. No
  kernel or observable reads a uniform grid: partial charges, moments, Hirshfeld volumes,
  local-correlation matrices and the gauge of degenerate orbitals are integrated on the
  atom-centered points, and a sampled field (or a Bader basin) on the output grid.
  `Mandacaru(excited_state=...)` runs on a closed-shell or unrestricted molecule with `xc="lda"`,
  `"pbe"`, `"pbe0"`, `"hse06"`, `"r2scan"` or Hartree-Fock (CIS/TDHF, `xc="rhf"`), with or
  without `hubbard_u` (singlet or triplet root, Tamm-Dancoff or Casida): the Lagrangian of the
  root is built from the engine's own first- and third-order kernels (the kinetic-density fields
  of a meta-GGA included) and, for the exact exchange, its quadratic form (the exchange gradient of
  the relaxed and transition densities and of the antisymmetric amplitude part of Casida, with the
  short-range kernel for `hse06` in every one of those passes) and, for `+U`, the overlap
  derivative of the Loewdin shell occupations along the same densities, so the force is the
  analytic derivative of
  $E_0+\omega$. Richardson-extrapolated central differences of the reconverged energies (steps
  0.02, 0.01 and 0.005 Bohr, SCF $10^{-13}$) agree to better than $4\times10^{-6}$ Ha/Bohr: H₂ PBE
  Casida $9\times10^{-7}$, LiH LDA Casida $5\times10^{-7}$, H₂ Hartree-Fock TDA $9\times10^{-7}$,
  H₂ PBE0 triplet $9\times10^{-7}$, LiH PBE0 Casida $4\times10^{-6}$, LiH Hartree-Fock Casida
  $1.2\times10^{-6}$, H₂ `hse06` triplet $9\times10^{-7}$ (the antisymmetric amplitude term had
  taken its pair Coulomb energies from the unscreened Hartree gradient: $-6.4\times10^{-3}$
  before), H₂ `r2scan` triplet $8.5\times10^{-7}$ and singlet Casida $7.9\times10^{-7}$, H₂ `+U`
  triplet $9\times10^{-7}$, LiH LDA `+U` singlet Casida $5\times10^{-7}$ (a raw central
  difference at 0.01 Bohr is off by $2.5\times10^{-5}$ from truncation alone). The rVV10 pairings (`pbe+rvv10`,
  `r2scan+rvv10`) run too: the nonlocal pair sum is expanded to second order along the transition
  and the relaxed difference densities (its pair-distance force included), H₂ `pbe+rvv10` singlet
  Casida $9\times10^{-7}$. A spinor reference (`xc="lda"`, `"pbe"`, `"r2scan"`; the
  moments and spin-orbit coupling of the reference as they are) has its excited-state force on the
  engine too, the state-averaged force of a degenerate group: the Lagrangian takes the engine's
  noncollinear kernels (the Pauli channels, their gradients and the four kinetic densities of the
  meta-GGA) and its third derivative, and the spinor force contraction at the shifted densities;
  H₂ LDA Tamm-Dancoff $9\times10^{-7}$, H₂ PBE Casida $1\times10^{-6}$, HBr with the scalar ZORA
  spin-orbit term (LDA, Tamm-Dancoff) $9\times10^{-7}$ after Richardson extrapolation, and the
  spinor triplet of H₂ is the restricted triplet's force to $2\times10^{-13}$ Ha/Bohr. A spinor
  hybrid (`pbe0` and `hse06`: the exact exchange of the occupied spinors, of the relaxed difference
  and of the transition directions, each cut into positive and negative spinor sets, so that the
  quadratic form needs only the Coulomb energies of spinor pair densities) and a spinor `rvv10`
  pairing (the pair sum of the charge density on its coarse rule, in the SCF, the ground force,
  the response and the excited-state force) have the same Lagrangian: H₂ `pbe0` Tamm-Dancoff
  $2\times10^{-7}$, `hse06` Tamm-Dancoff (root 3 of H₂, the repulsive singlet) $1\times10^{-6}$ and `pbe+rvv10` Casida $1\times10^{-7}$ Ha/Bohr (Richardson, second order); the `hse06` singlet is the restricted singlet's force to $7\times10^{-15}$ Ha/Bohr. The screened hole's
  third and fourth derivatives along a curve come from the Taylor tensor of the hole of each
  spin channel at the point (formed once in the arithmetic of the run, `f32` for
  `precision="float32"`, and applied as a polynomial to every direction of the Lagrangian) in
  place of the quadrature carried through the tangent arithmetic node by node: the H₂ minimal-basis
  force takes about a minute instead of more than nine. A
  spinor reference whose occupied spinors are all fully polarized (no minority spin, the
  cation of H₂) has its excited-state force with a GGA or hybrid functional: the diverging
  slopes of the correlation's spin scaling in the empty spin channel are dropped from the
  kernel series, as `precision="float32"` already did (H₂⁺, `pbe`, Casida and
  Tamm-Dancoff $3\times10^{-8}$, `pbe0` $9\times10^{-9}$ Ha/Bohr against central differences).
  With `r2scan` a state that keeps the spin has its force (H₂⁺: the unrestricted route's, to
  $10^{-6}$ Ha/Bohr), and a spin-flip state raises by name (the kernel's derivative across the
  moment is not available at full polarization). `lda` runs, and so does
  `reg-pbe`, the same functional with the spin scaling of the correlation smoothed at
  $|\zeta| = 1$ (it is a different functional: $3.4\times10^{-4}$ Ha above `pbe` for H₂⁺ at 1.4 Bohr), whose
  noncollinear kernel and third derivative are regular there: the first root of H₂⁺ follows the
  central differences of its reconverged energy to $1.5\times10^{-6}$ Ha/Bohr (Richardson,
  fourth order). A PAW
  dataset raises by name. The spinor `r2scan` kernel is
  the engine's own too (its points and weights, the four kinetic densities of the SCF with its
  paramagnetic current neglected as the SCF neglects it), so the poles of a spinor `r2scan`
  reference do not depend on `grid_spacing`, and its force (H₂, Tamm-Dancoff) agrees with
  central differences to $9\times10^{-7}$ Ha/Bohr. The roots of a spinor reference are labeled
  in the Abelian double subgroup of the molecule by its single-group irreps (`A`, `B` for `C2`,
  `A'`, `A''` for `Cs`, `Ag`, `Au`, ... with the inversion: an excitation is a product of two
  spinors): each group of degenerate roots is turned into eigenvectors of the subgroup's generators (the
  oscillator strengths of a group keep their sum), and the label is read from the character of the
  generator's lift on the amplitudes. A minimal basis (one transition) can ask for its
  root. The pole of LiH carries a quadrature
  wiggle against the bond length (period 0.04 Bohr; hybrids $5\times10^{-6}$ Ha in the root,
  `pbe`, the orbital gap and Hartree-Fock CIS are smooth). The analytic force is the exact
  derivative of that wiggly curve, and the force of the ground state is smooth, so a finite
  difference of the root with the usual steps of 0.005 to 0.02 Bohr reads the wiggle's slope
  instead: `hse06` differs by $-5\times10^{-3}$, $-2\times10^{-3}$, $-5\times10^{-4}$ at 0.02,
  0.01, 0.005 Bohr (Richardson $1.3\times10^{-5}$), `pbe0` Casida $4\times10^{-6}$. A hybrid's
  wiggle lives in the quadrature points of density $3\times10^{-6}$ to $3\times10^{-5}$, not in
  the interpolation of the functional and not in the SCF, the response or the Cholesky tolerances,
  and it falls with the integration level ($7$, $5$, $2\times10^{-6}$ Ha at levels 0, 1, 2), so
  confirm a hybrid force of a heteronuclear molecule at a higher `integration_level`.
  A meta-GGA's kernel is sharper, so below `integration_level` 2 the Hartree and
  exchange-correlation terms of its transition densities are integrated one level finer than the
  SCF (eigenvalue problem and force alike; the ground state, the Z-vector, every other functional
  and real time keep the SCF's rule). On LiH at level 1 the largest fourth difference of the
  `r2scan` root over nine points 0.01 Bohr apart falls from $2.3\times10^{-3}$ to
  $1.6\times10^{-4}$ Ha, and the force matches the central difference at 0.002 Bohr to
  $1.4\times10^{-5}$ Ha/Bohr. The root moves with the rule (about $4\times10^{-4}$ Ha), so below
  level 2 a meta-GGA linear-response pole and the real-time peak of the same run differ by that
  much. A gradient functional's pole of a one-electron cation whose virtual orbital is far
  more diffuse than its density (the 18 eV root of compressed H₂⁺) carries a quadrature scatter
  of a few meV at `integration_level` 0 (it lives in the points with a density between
  $10^{-6}$ and $3\times10^{-6}$ of the diffuse tail, where the second derivative of the
  functional multiplies a density change many times the density itself): the local-density
  kernel is smooth, and the scatter shrinks with the integration level. In float32 the excited-state
  force of H₂ follows float64 to $4\times10^{-4}$ eV/Å ($10^{-5}$ Ha/Bohr: `pbe0` triplet 14.68388
  against 14.68426 eV/Å, LDA singlet 9.19562 against 9.19534 eV/Å), the tolerance the tests use per
  type; the `r2scan` triplet is off by $1.1\times10^{-3}$ eV/Å ($2.1\times10^{-5}$ Ha/Bohr: the
  third derivative of the kinetic-density kernel amplifies the float32 rounding), so its float32
  tolerance is $5\times10^{-3}$ eV/Å. A hybrid's exact exchange
  in the response is the engine's own (the global hybrids and the short-range
  hybrid `hse06`). The first singlet of H₂ (LDA) is within 0.1 eV of the PAW-LCAO
  DZP value. The degenerate multiplets of the reference orbitals are turned into the frame of the
  point group's Abelian subgroup before the roots are labeled, so a linear molecule has irreps
  too: the dipole-allowed roots of H₂ are ungerade and the dark ones gerade. The step of a
  real-time run is held to the width of the occupied spin channels only: the empty channel of a
  cation has spurious levels of 140 Hartree under a gradient functional (its potential at zero
  density), which are never occupied. The width of an all-electron basis is set by its deepest core level (Ne 33.7 Hartree, water about
  22), so the default step of 0.005 fs is above the stability bound; the run is then propagated in
  equal sub-steps with $dt\,W$ at most 0.9 of the bound and read at the requested steps.
- Molecular forces are analytic ([Forces](#nao-ae-forces)). A crystal runs on the same basis
  ([Crystals](#nao-ae-crystals)); its forces and stress are analytic.

(nao-ae-forces)=
## Forces

`atoms.get_forces()` returns the analytic gradient of the total energy: the
Hellmann-Feynman force of the density on the bare nuclei, the Pulay terms of the
orbitals that move with their atoms (the one-body, Hartree, exchange and
exchange-correlation matrices differentiated through the orbitals, and the
overlap through the energy-weighted density), and the grid terms: the points
move with their atom, the cell weights of the partition depend on every
position, and the multipole field of the Hartree potential changes with the
centers. The Hartree matrix is the exact derivative of the discrete Hartree
energy, so the SCF is stationary with respect to it. The exact exchange of
Hartree-Fock and of the hybrids is a sum of Hartree energies of the pair
densities of the occupied orbitals, and its gradient is the same three terms
for each pair density (the short-range kernel for `hse06`).

Each term is checked against a central difference of the energy in the test
suite (`atom_centered_forces.rs`, below $10^{-5}$ Ha/Bohr at `integration_level`
1 and above; the coarsest level 0 has quadrature noise of that size).

The radial tables are faded smoothly to zero over the outer half of the
confinement width and the radial interpolation of the multipole potentials is
continuous in value and slope, so the discrete energy is smooth in the atomic
positions and the analytic force agrees with its finite difference to a few
$10^{-6}$ Ha/Bohr (H₂, H₂O, CO and LiH, LDA through HSE06, restricted and
unrestricted).

`method="vqe"` and `"adapt-vqe"` have analytic forces on a molecule too (float64 and float32). The
one- and two-body density matrices of the variational state are relaxed for the response of the
Hartree-Fock orbitals (one coupled-perturbed solve, the Lagrangian correction of a residual parameter
gradient) into a one-body density, an energy-weighted density and a set of Coulomb forms, and the
same atom-centered terms differentiate them: the one-body part through the orbitals, the Hartree
pass of each form, the overlap through the energy-weighted density and the nuclear repulsion. The
unrestricted (open-shell) reference runs through the same code. The force of a stretched LiH bond and
of a compressed H2 and H2+ agree with central differences of the variational energy (H2+: analytic
-0.2895846, central difference -0.2895857 Ha/Bohr; one-off checks, not in the suite).

## Relaxed geometries

`Mandacaru(method="rhf"/"dft", xc="pbe", basis={"name": "NAO-AE", ...},
integration_level=1)` with an ASE BFGS relaxation (`fmax` 0.01 eV/Å) gives
the geometries below. The reference column is the PBE basis-set-limit
all-electron geometry as recalled from the literature (for example Paier et
al., J. Chem. Phys. 122, 234102 (2005)); these numbers were recalled, not
re-read, and carry about 0.002 Å of uncertainty.

| Molecule | `DZP` | `TZ2P` | PBE reference (recalled) |
|---|---|---|---|
| H₂ | 0.7641 Å | 0.7500 Å | 0.7504 Å |
| H₂O | 0.9744 Å, 103.4° | 0.9692 Å, 104.0° | 0.969 Å, 104.2° |
| CO | 1.1475 Å | 1.1373 Å | 1.136 Å |
| NH₃ | 1.0294 Å, 104.8° | 1.0211 Å, 106.2° | 1.022 Å, about 106° |
| CH₄ | 1.1053 Å | 1.0961 Å | 1.094 Å |

`DZP` bonds are 0.005 to 0.015 Å long; the `TZ2P` bonds (re-measured with the sizes, PBE, integration level 1, `valence_tail=0.01`) are within 0.003 Å of the recalled values. The `TZ2P` numbers of H₂O, NH₃ and CH₄ come from the Rust engine (analytic force, quasi-Newton on the Cartesian coordinates to a largest force component of 2e-4 Ha/Bohr, example `nao_ae_molecule`; its `DZP` water, 0.9741 Å and 103.5°, reproduces the ASE relaxation above; through `Mandacaru` with ASE the `TZ2P` rows are 0.9692 Å and 104.0°, 1.0211 Å and 106.2°, 1.0960 Å).

`examples/basis_nao/02_nao_ae_sizes_h2.py` runs H₂ over the sizes.

(nao-ae-density-fit)=
## Exact exchange by a density fit (`two_body="ri-v"` and `"ri-lvl"`)

A hybrid functional (`pbe0`, `hse06`) or Hartree-Fock on an all-electron molecule needs the
exchange matrix. The default builds it from the pivoted Cholesky factors of the pair matrix
(`two_body={"method": "cholesky"}`), whose rank grows with the square of the basis size. The
density fit replaces the pair density by an expansion in an **auxiliary basis** generated from the
atom's own radial functions, fitted in the Coulomb metric (the resolution of the identity of
Whitten, J. Chem. Phys. 58, 4496 (1973) and Vahtras, Almlof and Feyereisen, Chem. Phys. Lett. 213,
514 (1993); with numeric atom-centered orbitals, Ren et al., New J. Phys. 14, 053020 (2012), and in
its localized form Ihrig et al., New J. Phys. 17, 093020 (2015)). Two fits share the auxiliary basis:

- `"ri-v"` fits every pair density by **every** auxiliary function of the molecule,
  $(ij|kl) \approx \sum_{PQ} (ij|P)\,V^{-1}_{PQ}\,(Q|kl)$ with $V_{PQ} = (P|Q)$.
- `"ri-lvl"` fits the pair density of orbitals on the atoms $A$ and $B$ by the auxiliary functions on
  $A$ and $B$ only, $C_{ij} = (ij|P)_{P \in AB}\,(V_{AB}^{-1})$, and keeps the full metric in the
  middle, $(ij|kl) \approx \sum_{PQ} C^P_{ij}\,V_{PQ}\,C^Q_{kl}$. The three-center integrals of a pair of
  atoms are quadratures over the grid points inside the orbital walls of both atoms: a pair of atoms
  farther apart than their walls has no block, the others only the points where both orbitals live. This
  drops no point where the pair density is nonzero, so the only approximation is the locality of the
  fit. Two atoms beyond each other's walls interact through no fit at all.

```python
calc = Mandacaru(method="dft", xc="pbe0", basis={"name": "NAO-AE", "n_zeta": 2, "n_polarization": 1},
                 two_body={"method": "ri-lvl"})
```

The auxiliary functions of an element are the products $R_a(r) R_b(r)$ of its own radial basis
functions, one set per angular momentum $L$ with $|l_a - l_b| \le L \le l_a + l_b$ and
$l_a + l_b + L$ even. They are orthonormalized in the Coulomb metric and the directions whose
eigenvalue falls below `threshold` are dropped. Each kept function carries its one-center radial
Poisson potential (tabulated with the function), so the metric $V_{PQ}$ and the three-center
integrals $(ij|P)$ are quadratures on the same atom-centered grid as every other integral. The
factors $B_{ij} = C_{ij} V^{1/2}$ replace the Cholesky vectors, so the restricted and
unrestricted exchange, the screened `hse06` kernel (the auxiliary potentials are those of the
screened Coulomb interaction, and the local solve uses that metric) and the float32 route use the
existing code. The analytic force is the derivative of the fitted energy: orbital motion,
auxiliary-function motion (both on the atom that carries the function and on the atom that owns the
grid point) and the grid-weight term; for `"ri-lvl"` it includes the derivative of the local solve.
The excited-state force (`excited_state=`) of a fitted molecule is the same derivative: the response
and the Z-vector use the fitted exchange (and, for Hartree-Fock, the fitted Coulomb term), and every
exchange and screened Coulomb term of the gradient is the fit's. Against central differences of the
root's energy (H₂O and CO, `rhf` and `pbe0`, level 0) the force is within a few $10^{-6}$ Ha/Bohr.
`xc="pbe"` has no exact exchange, so it takes no fit (the ground state refuses it).

Options (`two_body` keys next to `method`; refused with another method): `threshold`
(Coulomb-metric eigenvalue cut, default 1e-4 for `"ri-v"` and 1e-6 for `"ri-lvl"`, whose pairs need the tight
combinations that 1e-4 drops: with it, N2 in SZ is 298 meV above the Cholesky route in Hartree-Fock), `l_max` (highest $L$, default 8; on-site products of
$s, p, d, f$ functions reach $L = 4$, so this only caps), `extra` (a list of `[L, zeta]` extra
hydrogen-like auxiliary functions). When `extra` is absent an element whose radial set has no
polarization shell, that is no function above the valence `l` of the element (`s` for H and He, `p`
for Li to Ar: an SZ-type set, whose on-site products are too few), takes the fifteen functions
$L = 0$ to 4 at $\zeta$ = 1, 2, 4; any other element takes none, and `extra=[]` takes none for every
element. The localized fit asks more of the auxiliary basis, since a pair sees only the functions of
its two atoms: with `"ri-lvl"` every element whose set stops at `p` takes the fifteen functions,
hydrogen with a polarization `p` included. The fit needs the `NAO-AE` basis and a functional with
exact exchange (a hybrid, or Hartree-Fock, or a quantum solver); any other combination (another
basis, a pure functional such as `pbe` or `r2scan`, a Cholesky `tolerance`) raises. A `NAO-AE` crystal takes
the fits too ([below](nao-ae-density-fit-crystal)).

The run log reports the fit, its auxiliary count and settings in the two-body line, and every molecular
Kohn-Sham or Hartree-Fock `NAO-AE` result (fit or Cholesky) reports the
`exact_exchange_energy` in the SCF summary and its construction in the native stage timers. A
quantum solver (`method="vqe"`, ...) reads the fitted integrals as its two-body tensor like any other
route.

Measured against the Cholesky route (PBE0, `integration_level` 1, 3 threads, default options, on a
shared machine at load average 10 to 15, so every time is an upper bound; SCF seconds, the
difference is of total energies in meV, `RI - Cholesky`):

| molecule, basis | functions | Cholesky vectors / auxiliary functions (RI-V, RI-LVL) | RI-V minus Cholesky | RI-LVL minus Cholesky | SCF s: Cholesky, RI-V, RI-LVL |
|---|---|---|---|---|---|
| H2O, DZP | 24 | 258 / 101, 261 | +1.21 | +0.99 | 16.0, 2.3, 2.7 |
| N2, DZP | 28 | 298 / 146, 166 | +1.86 | +1.56 | 10.2, 1.7, 1.6 |
| CH4, DZP | 34 | 475 / 129, 439 | +0.70 | +0.80 | 26.7, 3.9, 11.8 |
| H2O, TZ2P | 47 | 629 / 249, 313 | +0.88 | +0.98 | 59.9, 5.3, 5.9 |
| N2, TZ2P | 50 | 625 / 318, 396 | +1.40 | +1.28 | 36.9, 3.2, 5.6 |
| C2H6, SZ | 16 | 134 / 626, 636 | +0.70 | +0.8 | 101, 17.5, 14.0 |
| C3H8, SZ | 23 | 253 / 864, 878 | +1.2 | +2.1 | 359, 28.0, 25.6 |
| C2H6, DZP | 58 | over 590 s / 230, 656 | not measured | not measured | over 590, 43.1, 52.5 |
| C3H8, DZP | 82 | not run / 331, 899 | not measured | not measured | not run, 109, 123 |

The fit is 2.5 to 16 times faster than the Cholesky route (5.9 times for H2O DZP, 15.8 times for
H2O TZ2P, 9.9 times for CH4 DZP, 2.5 and 3.8 times for ethane and propane in SZ): the larger the
basis relative to the molecule, the larger the gain. The error is 0.7 to 3.2 meV per molecule (0.1 to
0.9 meV per atom).

The energy path of both fits holds no array of the size `naux x points`: one pass over chunks of the
grid evaluates every auxiliary function once and accumulates the metric (and, for RI-LVL, the
three-center integrals of each block of a pair of atoms, over that block's own points) at the same
time; the metric is factored by Cholesky (the eigenvectors above the floor when it has a near-null
direction); and the RI-LVL factors are rotated to the orthonormal orbitals a chunk at a time from the
per-block products. This lowered the peak memory (resident set, fresh process, PBE0, SZ, level 1) of
propane from 4.5 GB (RI-V) and about 6 GB (RI-LVL) to 0.38 GB and 0.45 GB, and put butane, which was
refused at 6 GB, at 0.73 GB (RI-V) and 0.74 GB (RI-LVL); the energies are unchanged to ten digits.
The analytic force of both fits streams the grid the same way (the pair sums are accumulated first and the
fields of the sweep are formed and consumed a chunk of points at a time): propane in SZ takes 98 s (RI-V) and
75 s (RI-LVL) at 0.47 and 0.52 GB, butane 142 s and 157 s at 0.83 GB for both, and before it held six arrays of
the size `naux x points`. Along the
alkane ladder (SZ, level 1, PBE0, 4 threads, load average 9 to 16 so every time is an upper bound; the
factor stage is the time of the two-body factors alone, measured at load 9):

| molecule | atoms | functions | auxiliary (RI-V, RI-LVL) | factor stage s (RI-V, RI-LVL) | SCF s (RI-V, RI-LVL) | peak GB (RI-V, RI-LVL) | RI-LVL minus RI-V, meV |
|---|---|---|---|---|---|---|---|
| CH4, DZP | 5 | 34 | 129, 413 | 1.1, 2.3 | 11.1, 12.3 | 0.30, 0.30 | +0.1 |
| C2H6 | 8 | 16 | 626, 626 | 8.0, 6.8 | 26.2, 26.2 | 0.21, 0.24 | +0.8 |
| C3H8 | 11 | 23 | 864, 864 | 22.2, 19.5 | 64.4, 58.3 | 0.38, 0.45 | +2.0 |
| C4H10 | 14 | 30 | 1102, 1102 | 43.7, 35.9 | 136.7, 143.1 | 0.73, 0.74 | +4.6 |
| C5H12 | 17 | 37 | 1340, 1340 | not run | 236.0, 197.9 | 1.10, 1.29 | +7.5 |
| C6H14 | 20 | 44 | 1578, 1578 | 115.3, 94.8 | 320.2, 274.8 | 1.63, 1.78 | +10.5 |

The RI-LVL columns of this ladder were measured with a `threshold` of 1e-4, its default at the time. With the
present default of 1e-6 ethane has 636 auxiliary functions and +0.1 meV in the last column, propane 878 and
+0.9 meV.

RI-LVL pays where it has atoms to be local over: it is slower than RI-V at five atoms (CH4 DZP: its
richer default auxiliary basis, 413 functions against 129, costs more than its blocks save), even at
eight atoms and 13 to 18 percent faster in the factor stage from eleven atoms on (SCF seconds are
dominated by the semilocal part, identical for the two fits, so they differ less and, at this load,
by noise of several percent). The faster of the two is not a large factor at these sizes: no
molecule here is longer than twice the wall of its orbitals, so almost every pair of atoms is a
block and almost every grid point is in almost every block. The price of the locality is an error that
grows with the size, 1.5 to 2.3 meV per CH2 group in this minimal-basis ladder (the last column).

The remainder is the quadrature of the fit on the finite grid, not the auxiliary basis: tightening
`threshold` to 1e-8 or adding extra functions moves the water energy by about 1 meV or less, and
the difference falls with the integration level (neon atom, DZP: +8.6, +1.8, +0.4 meV at levels 0,
1, 2; H2O DZP at level 2: +0.52 meV, 0.29 meV with `threshold` 1e-6 and 0.17 meV with ten extra
functions). The smallest basis is the weak case: an SZ basis has no polarization shell, its
on-site products give only 30 auxiliary functions for N2, and PBE0 differs from the
Cholesky route by +34 meV (RI-V, level 0, no extra function). The default extras above close it to
+6.6 meV (RI-V) and +6.4 meV (RI-LVL) at level 0 for N2 SZ; at level 1 the SZ molecules in the table
are within 0.7 to 3.2 meV.
The extras are needed more by RI-LVL than by RI-V: with no extra on hydrogen, RI-LVL is 3.4 meV
above the Cholesky route for H2O DZP, 9.3 meV for CH4 DZP and 23 meV above RI-V for C3H8 DZP, where
RI-V and RI-LVL with the extras agree to 4.5 meV. Hence the default of RI-LVL takes the extras for every element whose set
stops at `p`, hydrogen in DZP included.

The locality floor of RI-LVL: its error does not fall to the RI-V one as the auxiliary basis grows,
because the pair density of two atoms is not in the span of the functions centered on those two atoms
alone. H2O, DZP, level 0 (Cholesky route -2078.45164 eV; RI minus Cholesky in meV):

| auxiliary basis | functions | RI-V | RI-LVL |
|---|---|---|---|
| default (RI-V, RI-LVL) | 101, 261 | +4.17 | +3.92 |
| `threshold` 1e-4, extras $L = 0$ to 4 at $\zeta$ = 1, 2, 4 | 305, 305 | -1.07 | +4.08 |
| `threshold` 1e-6, extras $L = 0$ to 4 at $\zeta$ = 1, 2, 4, 8 | 397, 397 | -5.36 | +3.60 |

RI-V passes below the Cholesky value (its fit is exact only in the limit of the grid, and extra functions
fit quadrature noise of the level-0 grid, which is not variational), while RI-LVL stays 3.6 to 4.2 meV
above it. So "the error falls as the auxiliary basis grows" holds for RI-V and, along the threshold,
down to the floor for RI-LVL; the floor falls with the integration level (+1.2 meV at level 1 for this
molecule, the table above) and rises with the size of the molecule (the last column of the ladder).
Ethane DZP at level 0 (Cholesky route -2170.01199 eV, 277 s, 1011 vectors): RI-V +3.85 meV, RI-LVL +5.15
meV; propane DZP at level 0 is out of reach of the Cholesky route inside the time limit, and RI-LVL is
+3.5 meV above RI-V there.

The analytic force of both fits reproduces the force of the fitted energy: the exchange part of a
central difference of the PBE0 minus the PBE energy of N2 (SZ, level 0) is within 8e-8 Ha/Bohr of
the analytic exchange force for RI-V and 6e-8 Ha/Bohr for RI-LVL. Against the pair route the force
differs by 2.6e-5 (RI-V) and 7e-5 Ha/Bohr (RI-LVL) for N2 SZ, and by 1.9e-5 and 6.1e-5 Ha/Bohr for
the HSE06 hybrid.

Where the localized fit is exact: a pair of atoms whose walls do not overlap has no block, so two
atoms beyond each other's walls interact through no fit (He2 at 13 bohr: the exact-exchange energy of the
pair is the sum of the two atoms to 1e-5 Ha).

The quantum solvers (`vqe`, `adapt-vqe`, `vasqa`, `valsqa`) take their Hamiltonian from the same
factors, and `two_body` combines a fit with the double-factorized representation
(`two_body={"method": "ri-v", "representation": "double-factorized", "truncation": 1e-2}`; the truncation
is an energy in eV): the leaves of the representation are the fitted factors $B^P$ rotated to the
active orbitals, where the Cholesky route has its Cholesky vectors. The model of a fit at truncation 0
has the energy of the same fit's dense model (the test file checks 1e-5 eV on H2), the fit energies
of the four solvers agree with the Cholesky route (H2 in a minimal basis: ADAPT-VQE, VASQA and VALSQA
-30.110952 eV with RI-V and -30.110981 eV with Cholesky), and the operator sequence of ADAPT-VQE does
not change with the route (H2 DZP: 21 operators out of a pool of 11970 for Cholesky, RI-V and RI-LVL;
water with 6 active orbitals: 32, 32 and 30 out of 1200), since the pool is built from the orbitals
and not from the integrals. What the route changes is the size of the two-body operator. DZP, level 0,
truncation 1e-2 eV (leaves; kept eigenpairs; stored numbers; Pauli terms of the qubit operator of the
truncated model; energy of the dense model minus the Cholesky one, meV):

| system (qubits) | route | leaves | kept | stored | Pauli terms | energy shift, meV |
|---|---|---|---|---|---|---|
| H2 (20) | Cholesky | 51 | 319 | 3509 | 4103 | 0 |
| | RI-V | 30 | 203 | 2233 | 3723 | -2.6 |
| | RI-LVL | 139 | 769 | 8459 | 4375 | +1.5 |
| LiH, 5 active orbitals (10) | Cholesky | 57 | 170 | 1020 | 360 | 0 |
| | RI-V | 71 | 210 | 1260 | 360 | +2.2 |
| | RI-LVL | 92 | 232 | 1392 | 492 | -6.1 |
| H2O, 6 active orbitals (12) | Cholesky | 171 | 656 | 4592 | 1079 | 0 |
| | RI-V | 102 | 423 | 2961 | 1031 | -11.5 |
| | RI-LVL | 241 | 826 | 5782 | 1079 | -16.9 |
| H2CO, 6 active orbitals (12) | Cholesky | 324 | 1319 | 9233 | 1755 | 0 |
| | RI-V | 170 | 807 | 5649 | 923 | -21.1 |
| | RI-LVL | 322 | 1326 | 9282 | 923 | -13.7 |
| N2, 6 active orbitals (12) | Cholesky | 231 | 1158 | 8106 | 1819 | 0 |
| | RI-V | 146 | 831 | 5817 | 1819 | -17.7 |
| | RI-LVL | 146 | 829 | 5803 | 1819 | -39.0 |

The double-factorized measurement (`measurement_scheme="double-factorized"`; the default `"qwc"`
measures qubit-wise commuting groups of the Pauli expansion instead) takes the leaves plus one bases,
so RI-V cuts the bases of one energy by 37 to 47 % for water and formaldehyde (171 against 325 bases
for H2CO, 103 against 172 for H2O), for N2 (147 against 232) and for H2 (31 against 52), and raises
them for LiH (72 against 58), whose Cholesky vectors are already few.

The benchmark of the search methods, measured against an independent exact reference: each active
space has 12 qubits (six orbitals) so that the dense diagonalization of the route's own qubit
Hamiltonian in the sector of the reference determinant is exact (Rust, through the phase-estimation
workflow's `exact_energies`), and only spaces whose correlation exceeds 1.6 mHa are used: H2 (2.17
mHa), LiH at 2.4 angstrom with the 1s frozen (18.4 mHa), water with two frozen orbitals (3.09 mHa)
and N2 off the axes with four frozen (62.7 mHa). The cost is the number of energy evaluations (and
of pool-gradient screens) up to the first energy within 1.6 mHa of that exact value, times the bases
per energy of the route (DZP, level 0, truncation 1e-2 eV, pool `qeb`, mean of three seeds for the
chains; `max_length` 12, and 50 with 300 steps for N2). Rounds do not depend on the route when the
path does not (the pool is built from the orbitals), so the route enters through the bases per energy
and through the path its Hamiltonian induces. Energy bases to chemical accuracy, Cholesky / RI-V /
RI-LVL:

| system | ADAPT-VQE | VASQA | VALSQA |
|---|---|---|---|
| H2 | 540 / 186 / 1596 | 162 / 93 / 399 | = VASQA (no model ready) |
| LiH, 2.4 A | 2352 / 3192 / 4788 | 7616 / 10361 / 15276 | = VASQA (no model ready) |
| H2O | 4980 / 3120 / 7440 | 18205 / 11336 / 27115 | = VASQA; RI-V model ready, not reached (2.59 mHa) |
| N2 | 35728 / 14406 / 22638 | 231072 / 86828 / 143227 | = VASQA; RI-V model ready, stuck 45 mHa |

The table counts energy bases only: the pool-gradient screens of ADAPT-VQE are not included, so
the ADAPT-VQE against VASQA comparison omits them. ADAPT-VQE needs 3.2 to 6.5 times fewer energy
evaluations than VASQA at equal pool for LiH, H2O and N2 (H2O 30 against 110, LiH 42 against 136,
N2 154 against 996 for Cholesky); for H2 it is the other way (ADAPT-VQE 10, VASQA 3, so VASQA is 3.3
times cheaper; H2 and H2O have only 0.6 and 1.5 mHa above the 1.6 mHa target to recover, so those
rows are close to trivial). The N2 row rests on one ADAPT-VQE run and three VASQA seeds, and RI-V
ends at 0.36 mHa where Cholesky and RI-LVL end at 1.34 mHa, so part of its advantage is a different
final state. The route changes the path: RI-V reached
N2 in 98 evaluations against 154 (ADAPT-VQE) and 591 against 996 (VASQA). Against Cholesky RI-V saves
66 % (H2), 37 % (H2O) and 60 % (N2) of the energy bases of ADAPT-VQE and 43, 38 and 62 % of VASQA, and
costs 36 % more for LiH; RI-LVL costs more than Cholesky in every row but N2. VALSQA is VASQA on the
Cholesky and RI-LVL Hamiltonians: with a graph model trained on the recorded chains of the other three
molecules (25 steps, two seeds each, `warm_start=False`, `screen_insertions=2`) the readiness check
fails in all eight held-out cases (Spearman 0.56 to 0.80 against the gradient's 0.67 to 0.87), so the
chain is the same draw as VASQA's, number for number. On RI-V it passed twice (water: 0.769 against
0.504, 3 of 3 groups; N2: 0.865 against 0.660, 2 of 3), and in both the ready model did worse than the
gradient it replaces on the held-out molecule: water stopped 2.59 mHa above the exact value in 30
steps (VASQA reaches it in 110 evaluations) and N2 stayed 45.2 mHa above it for 300 steps, all three
seeds identical. A model of three molecules does not transfer.

The measured cost of a whole run in shots, not bases (local noiseless shot simulator `AER_simulator`,
2000 shots per basis, COBYLA of 60 iterations, ADAPT-VQE of 4 growth steps, level 2 so that the fit
shift is not quadrature-limited; stretched H2 at 1.2 angstrom, whose correlation is 8.7 mHa in 3 orbitals
(6 qubits, mean of two runs) and 9.0 mHa in 4 orbitals (8 qubits, one run)): total shots of the run, the
standard error of the final energy, and the shots a run would need for a standard error of 1.6 mHa
(total shots times the square of the ratio of the reported error to 1.6 mHa):

| run | scheme | total shots, Cholesky / RI-V / RI-LVL (millions) | standard error, mHa | shots for 1.6 mHa (millions) |
|---|---|---|---|---|
| VQE, 6 qubits | qwc | 3.6 / 2.1 / 3.6 | 2.6 / 2.3 / 2.4 | 9.4 / 4.6 / 8.5 |
| VQE, 6 qubits | double-factorized | 5.3 / 4.1 / 11.2 | 6.7 / 5.2 / 6.0 | 94 / 44 / 166 |
| ADAPT-VQE, 6 qubits | qwc | 11.5 / 6.7 / 11.6 | 2.1 / 1.8 / 2.2 | 19 / 8.7 / 23 |
| ADAPT-VQE, 6 qubits | double-factorized | 17.2 / 12.3 / 33.7 | 7.5 / 4.7 / 4.7 | 374 / 107 / 295 |
| VQE, 8 qubits | qwc | 6.4 / 5.0 / 6.4 | 2.8 / 2.1 / 2.4 | 20 / 8.8 / 15 |
| VQE, 8 qubits | double-factorized | 8.8 / 5.6 / 21.0 | 7.7 / 5.5 / 6.4 | 205 / 66 / 337 |
| ADAPT-VQE, 8 qubits | qwc | 22.1 / 17.1 / 22.1 | 1.7 / 2.7 / 1.9 | 24 / 48 / 31 |
| ADAPT-VQE, 8 qubits | double-factorized | 29.2 / 18.5 / 61.1 | 8.1 / 5.8 / 7.1 | 757 / 241 / 1190 |

RI-V spends fewer shots and carries a smaller variance than Cholesky in seven of the eight rows (a factor
2.0 to 3.5 in the projected shots; the 8-qubit qwc ADAPT-VQE row, a single run, goes the other way);
RI-LVL has no consistent effect (0.75 to 1.8 times the Cholesky projection). The double-factorized
scheme costs more shots than the qubit-wise commuting groups at these sizes (5 to 32 times in the
projected shots): its L + 1 leaf bases are more circuits than the 12 to 35 commuting groups of 6 to 8
qubits and each leaf basis reads a large squared one-body operator with a larger variance per shot.
It is the scheme that stays polynomial at large size (next paragraph). No run reached a standard error
of 1.6 mHa at 2000 shots per basis (1.7 to 8.1 mHa), and the final energies are 0.05 to 23 mHa from
the exact value. Two of 26 shot runs died with a segmentation fault when several simulators ran at
once and passed unchanged when rerun alone.

Whole runs on molecules, run to a 1.6 mHa standard error (local noiseless shot simulator, COBYLA
VQE with the `fermionic` pool, DZP, level 0, truncation 1e-2 eV, no state vector; each run under 600 s
and under 0.7 GB of resident memory). The rung is 250 shots per basis; the shots per basis then scale by
the square of the reported error over 1.6 mHa, a real rerun each time, and two further seeds run at the
rung that reached the target (three runs per cell; the table is their mean). LiH is 2.4 angstrom with the
1s frozen and 4 orbitals (8 qubits, 1.45 mHa of correlation), water is two frozen orbitals and 4
orbitals (8 qubits, 0.19 mHa); both are small enough that the ansatz error is at the standard error, so
this is evidence about shots and not about accuracy. Total shots of one run at the standard error
reached (millions), Cholesky / RI-V / RI-LVL, with the shots per basis of the rung in brackets:

| system | scheme | total shots (millions) | standard error, mHa |
|---|---|---|---|
| LiH (8 qubits) | qwc | 1.5 (1022) / 1.46 (996) / 1.46 (991) | 1.48 / 1.50 / 1.50 |
| LiH (8 qubits) | double-factorized | 114 (52 361) / 78 (25 023) / 99 (23 996), overshoot: about 30 / 15 / 19 scaled to 1.6 mHa | 0.82 / 0.69 / 0.70 |
| water (8 qubits) | qwc | 7.7 (2202) / 4.1 (2416) / 7.5 (2160) | 1.50 / 1.49 / 1.51 |
| water (8 qubits) | double-factorized | not reached: 151 / 103 / 88 mHa at 250 shots per basis | |

The `double-factorized` scheme of water did not reach the target inside the run budget: its leaf
bases (154, 102 and 203) read squared one-body operators of large variance, so the 250-shot rung has a
standard error of 88 to 151 mHa. An earlier projection of 5 to 17 thousand million shots to 1.6 mHa is
withdrawn: it used `sigma ~ 1/sqrt(shots)` from the 250-shot rung. At a fixed state the law holds (LiH,
leaf scheme, 20 seeds per rung: `sigma * sqrt(shots)` = 0.190, 0.190, 0.192 and 0.179 Ha at 250, 1000,
4000 and 16 000 shots per basis, and the reported standard error matches the scatter), but the prefactor
depends strongly on the state: for the LiH leaf bases of RI-V it is 0.13 Ha at the optimum, 0.21 Ha with
every angle moved by about 0.05 and 0.39 Ha by about 0.2 (`qwc`: 0.054, 0.12, 0.23). Each rung of the
ladder is a separate optimization that ends at its own state, and a 250-shot optimization ends far from
the optimum, so its rung (0.24 Ha) does not predict the converged one (0.11 Ha): 14.9 mHa at 250 shots
per basis and 0.69 mHa at 25 023 are two states, not a law. Project shots from a standard error measured
at (or near) the optimized state. The LiH leaf rows overshot the target: the 114 / 78 / 99
million shots reached 0.82 / 0.69 / 0.70 mHa, not 1.6 mHa. Scaled to 1.6 mHa by the reached error
(shots times (sigma / 1.6)^2) they are about 30 / 15 / 19 million, an estimate and not a run, so the leaf
scheme costs roughly 10 to 20 times the shots of the qubit-wise commuting groups (not the 53 to 76 times of the
raw totals). The leaf-scheme final energies sit 0.6 to 2.7 mHa from exact at a standard error of about 0.7 mHa
(up to 4 sigma), a final-point bias on top of the statistical error.
RI-V is the cheapest route of the three for water in `qwc` (4.1 against 7.7 and 7.5 million shots, every
run within 3.6 mHa of the exact energy) and for LiH in the leaf scheme (78 against 114 and 99 million),
and equal in `qwc` for LiH. The twelve-qubit molecules (LiH with 6 active orbitals,
water with 6, N2 off the axes with 6) were not run to the target: one whole COBYLA run on them is more than
600 s on the local simulator (a leaf-scheme run of LiH at 250 shots per basis was stopped after 13
minutes without a result; N2 in 5 active orbitals, 10 qubits, 214 Cholesky leaves, `qwc`, 64 shots per basis, 57
evaluations of 28 s each took 1612 s, standard error 17.7 mHa, 2.6 GB), because the ansatz of the
`fermionic` pool has 55 parameters and COBYLA needs at least 57 energies, each of them simulating the
whole 220-rotation circuit once per measurement basis. That cost is the cause of the 12-qubit verification
run of water that looked like a hang: it was not stuck, an energy took 19 to 31 s (103 bases of the 12-qubit
circuit, 0.14 s each in Aer). Every basis is its own circuit, simulated whole: no state of the common
rotations is kept and loaded back, because a shot run holds no `2^n` array.

Memory and the 50-qubit shot path: a shot run measures the Pauli expansion by default, and that is where
the memory goes: methane in DZP with four frozen orbitals and 24 qubits (12 active orbitals, 133 RI-V
leaves) reaches 5.9 GB of resident memory with the qubit-wise commuting groups, where the leaf bases
take 0.34 GB at 28 qubits. With `measurement_scheme="double-factorized"` the same methane in 25 active orbitals (50 qubits,
one electron of each spin, 134 circuits per energy) runs in 21 s with a native peak of 2.1 GB (83 MB at
18 qubits, 215 MB at 28, 800 MB at 40: a power of the orbital count, not the register) and a growth of
about 1 GB of resident memory
(`test_a_fifty_qubit_shot_run_of_fit_leaves_measures_one_basis_per_leaf_in_polynomial_memory`); the pool
gradients of ADAPT-VQE on a leaf-basis Hamiltonian are measured on the commutators `[H, A_k]` while their
Pauli strings fit the observable budget, and by the shift rule of the leaf-basis energy when they do not
(two energies per Pauli rotation of each generator, `leaves + 1` bases each, no commutator expansion in
memory): at 50 qubits the run plans that rule instead of refusing
(`test_the_pool_gradients_of_a_fifty_qubit_fit_run_ride_on_the_shift_rule_of_the_leaf_energy`, 10 s,
0.28 GB) and a measured step on six active orbitals takes it end to end
(`test_a_measured_adapt_step_on_fit_leaves_takes_the_shift_rule_gradients_one_basis_per_leaf`, 22 s);
its values equal the commutator gradients to 1e-8 Ha on H2 through the leaf bases of a state-vector
device (`the_shift_rule_pool_gradients_equal_the_commutator_gradients_through_the_leaf_bases`). The price
is in circuits: about 4 700 Pauli rotations in the 624 generators of the 50-qubit methane pool, so about
9 400 energies of 134 circuits per growth step, which is a device cost far past a small quota, though
the memory stays polynomial; and the first growth step of a register-free problem reads the exact
gradients at the reference determinant off the Pauli terms of the Hamiltonian
(`Operator::commutator_expectation_at`): it sums only the strings of the commutator that the reference
determinant can read (those without an X or Y factor), pair by pair in the order the full commutator
sums them, and so returns the same bits as forming `[H, A_k]` and reading it (a unit test on four
operator shapes at float64 and float32; the first-step gradients of three molecules are equal to the
last digit before and after). It replaces about 70 s at 50 qubits: the two 50-qubit ADAPT-VQE cases of
`test_a_fifty_qubit_shot_run_builds_no_exponential_object` went from 21 s and 7.5 s to 1.8 s and 0.9 s.
The `qwc` scheme of that methane still builds the 571 692-term Pauli expansion first, and its
refusal by the 500 000-observable budget (25 commutators already hold 506 812 strings) takes 7 minutes 13
seconds at 2 threads; the leaf scheme reaches its first device call in 5 s. The localized fit of 25
active orbitals (RI-LVL, 50 qubits) builds its problem in 57 s at 2 threads and 33 s at 4 (81.6 s
before; 2.4 GB of resident memory either way, the same 571 456 Pauli terms to the bit): the time was in the
single-threaded accumulation of the squared leaves into the Hamiltonian (the fit stage itself is 3.1 s),
which now splits the strings among the workers while every worker walks the leaves in order, so each
string is summed in the sequential order whatever the thread count. It is still too large for a test. The native allocation of a
quantum run on the small molecules is 16 to 49 MB at every route (RI-V +2 to +15 MB, the auxiliary tables)
and a shot run builds no state vector
(`test_a_shot_run_of_the_ri_double_factorized_hamiltonian_builds_no_state_vector_and_little_memory`).
An N2 along a coordinate axis is refused by name on every route (its degenerate pi pair has no
lab-frame sign: the frame rule of the degenerate orbitals), so the N2 rows are an N2 rotated off the axes. The
leaf count of RI-LVL is 1 to 2.7 times the Cholesky one: its factors are the rotated metric roots of
a fit that has no rigorous bound, and a double factorization of them has no reason to be shorter.
The energy shifts (2 to 21 meV for RI-V and up to 39 meV for RI-LVL on N2, all below chemical accuracy, 43 meV) are the level-0 quadrature of the
fit, not the truncation: the truncation moves the energy of a fit by at most its stated bound (3.7e-4
Ha at 1e-2 eV) and by 0.06 meV at 1e-1 eV on H2, and the shift falls with the integration level as
in the hybrid-DFT table (RHF of H2O DZP, RI-V minus Cholesky: -10.9, -9.1 and -0.6 meV at levels 0, 1
and 2; the level-0 value is quadrature-limited, not auxiliary-limited). Most of the water and N2
shifts of the table are this reference-energy shift (H2O -11 meV, N2 -20 meV); the correlation
energies of the two routes agree to about 3 meV. A run that needs the shift below a few meV uses
`integration_level` 2. The decision for the quantum solvers is therefore: the default stays
the Cholesky route; `"ri-v"` is the option to try when `two_body_report` of the model shows fewer
leaves than the Cholesky route (the H2, water, formaldehyde and N2 rows) and an energy shift below the accuracy
wanted. The evidence is limited and is stated as such: against the exact active-space energy,
ADAPT-VQE and VASQA spend 37 to 66 % fewer energy bases with RI-V (H2, water, N2; LiH 36 % more),
counting energy bases only and with the `"double-factorized"` measurement scheme, which at 6 to 8
qubits costs 5 to 32 times more shots than the default `"qwc"`; the shot evidence is stretched H2
only (3 orbitals, two runs per cell; 4 orbitals, one run), where RI-V projects 2.0 to 3.5 times
fewer shots to a 1.6 mHa standard error in seven of eight rows (the 8-qubit `qwc` ADAPT-VQE row
goes the other way). The stretched-H2 runs did not reach a 1.6 mHa standard error (final energies
were 1 to 23 mHa from exact with a standard error of 1.8 to 8 mHa; the projections extrapolate the
standard error of final states that differ between routes). The 8-qubit LiH and water runs above did
reach it, three runs per cell: with `qwc` RI-V is no worse than Cholesky for LiH and 1.9 times cheaper
for water (4.1 against 7.7 million shots), with the leaf scheme 1.5 times cheaper for LiH on the raw totals (78 against
114 million; about 15 against 30 million scaled to the target) and out of the run budget for water; the 10- and 12-qubit molecules were not run
(a whole run is over the 600 s limit). The opt-in is therefore a recommendation to try, with whole-run
evidence for two 8-qubit molecules and no more. VASQA follows its
bases. VALSQA gains only when a model is ready, and none was: with the recorded chains of 19
systems (H2 at five bond lengths, NH3 and CH4 at two geometries each, and HF, BeH2, CO, HCl, C2H2,
H2CO, LiF, BH3, HCN and F2; 35 chains, Cholesky route, up to 25 steps, two seeds each) the
held-out assessment (four folds, 11 groups that held enough steps) gives a within-state Spearman correlation of 0.776 for the gradient, 0.675 for the graph
model (better by the required 0.05 in 1 of 11 groups; 38 minutes on one thread) and 0.796 for the
pairwise ranker (also 1 of 11 groups), so the model is never ready and VALSQA is VASQA on a held-out
molecule; `"ri-lvl"` is not recommended for a Hamiltonian, because it has no bound, no shorter
factorization and no consistent saving in shots. The analytic variational force of this basis
reads a double-factorized model, truncated or not (the derivative of the dropped leaf pairs on
the atom-centered grid). With `"ri-v"` or `"ri-lvl"` the two-electron integrals of the model are
those of the fit, so the force differentiates the fit: the three-center integrals and the metric,
on closed-shell, unrestricted and spin-orbit references, and, for a truncated double-factorized
model, whose leaves are the fit factors, the root of the metric too. A Hartree-Fock mean-field
force of a fitted molecule takes the fit's Coulomb derivative in the same way, `rhf`, `uhf` and
`ghf` alike (a Kohn-Sham one keeps the Coulomb derivative of the grid, its Coulomb energy being the
grid's). A fitted spinor force (`ghf`, or a spinor hybrid) takes the fit's exchange derivative.
These fits reach the quantum solvers on molecules and on crystals. A quantum method on a crystal with
`two_body="ri-v"` or `"ri-lvl"` takes the fit everywhere: the Hartree-Fock reference of the supercell
(Coulomb and exchange), the model's two-body integrals, and the force and stress, which differentiate
the fit. A fitted crystal model is also held double factorized
(`two_body={"method": "ri-v", "representation": "double-factorized", "truncation": 1e-3}`), its leaves taken
from the Cholesky factors of the model's own tensor, and `embedding` takes both fits.

With `basis={"name": "NAO-AE", "spin_orbit": True}` a quantum method on a crystal runs on the spinor
model of the supercell's time-reversal symmetric two-component Hartree-Fock orbitals at Gamma:
complex integrals, two model slots per Kramers pair, `active_space` counting pairs, the degenerate
levels in a fixed frame. `method="vqe"` and `"adapt-vqe"` give the energy, forces and stress, and the
`"ri-v"` and `"ri-lvl"` fits apply to it, and `finite_size_correction` (MPC, CCMH, KZK) reads the
spinor state with its spin traced out. It is also held double factorized, with or without a fit:
the leaves are taken from the integrals of the cell's Loewdin functions, and the analytic force and
stress of a truncated model differentiate them. On a lithium hydride cell without a fit at a
truncation of 0.2 Ha, where the truncation changes the force by 1.2e-3 Ha/Bohr, the analytic force
agrees with a central difference of the energy to 8e-8 Ha/Bohr, and the zz stress component to
4e-8 Ha/Bohr^3 (of which the truncation is 1.4e-5). Not built for it: `embedding` and
initial magnetic moment vectors (those are a `method="dft"` start). On a
two-cell H chain, `truncation=0` gives the dense fitted energy and force to 1e-13 eV; at 0.3 eV the analytic
force of the truncated model agrees with a central difference of its energy to 8e-7 Ha/Bohr (`"ri-v"`) and
6e-8 (`"ri-lvl"`). On the same chain `float32` differs from `float64` by 9e-6 eV or less in the energy and
2e-5 eV/A or less in the force for both fits.

Float32: the fit runs in the scalar of the run (the metric, the three-center integrals, the local
solves, the Cholesky factor of the metric, the factors, the screened-kernel tables and the force).
Three pieces of float64 remain by name, all of them tabulated geometry or basis data and not
accumulators of the route: the generation of the auxiliary radial tables in `mandacaru-basis`
(`auxiliary.rs`: the radial Poisson solves, the Coulomb overlap of the products and its eigensolver,
run once at setup in float64 at every precision, like the generation of the NAO-AE radial functions
themselves; the tables are float64 basis tables that the run reads rounded once), the knots and
values of the finished screened potential tables (`ri.rs`, `short_range_table`: stored in float64
like every basis table, each value widened once by the storage widening of its scalar; the sums that
build them run in the scalar of the run), and the partition slopes of the weight derivatives
(positions and distances of the grid, which the Hartree and exchange sweeps of the force keep in
float64 too).

### Choosing a `two_body` method

| `two_body["method"]` | what it builds | error against the pair route (PBE0, 24 to 82 functions) | cost | use it when |
|---|---|---|---|---|
| `"cholesky"` (default) | exact exchange from pivoted Cholesky vectors of the pair matrix, one multipole Poisson solve per pair | none beyond the Cholesky tolerance (6e-9 eV at the default 1e-8 eV) | the wall time grows as the 3.3 to 3.7 power of the number of functions (minimal-basis alkanes, 9 to 30 functions); it is the slowest of the three from 16 functions up | a reference number, a force or a Hamiltonian that must not change with a fit, or a molecule of two or three light atoms in a small basis |
| `"ri-v"` | every pair density fitted by every auxiliary function in the Coulomb metric | +0.7 to +1.9 meV per molecule at level 1; +3.9 meV (ethane DZP) at level 0 | 2.3 to 25 times faster than Cholesky at 4 threads (from 16 functions up), the wall time grows as the 2.2 to 2.5 power (9 to 44 functions); peak memory 0.2 to 0.8 GB up to twenty atoms | a hybrid functional on a molecule with more than about 20 basis functions; the first choice of the fits |
| `"ri-lvl"` | the same fit, local: the pair of atoms $A$, $B$ uses the auxiliary functions of $A$ and $B$ | the RI-V error plus a locality floor, -0.01 to +0.14 meV above RI-V at level 1 for 24 to 50 functions, and growing with the molecule | the same as RI-V up to 20 atoms; faster only above about ten atoms (by 13 to 18 percent in the factor stage) | molecules of ten atoms or more at level 1 or 2; not for a Hamiltonian of a quantum solver |

Measured at 4 threads, PBE0, one fresh process per run, runs of one molecule back to back (machine load
8 to 18 during the runs, so every time is an upper bound; wall seconds, error in meV against the Cholesky
route, `RI-V` / `RI-LVL`):

| molecule, basis, level | functions | Cholesky s | RI-V s | RI-LVL s | RI-V, RI-LVL error, meV |
|---|---|---|---|---|---|
| H2O, DZP, 1 | 24 | 25.9, 29.8 | 5.0, 5.5 | 5.3, 6.1 | +1.21, +1.20 |
| N2, DZP, 1 | 28 | 21.0, 20.7 | 3.7, 3.5 | 3.8, 3.5 | +1.86, +1.89 |
| CH4, DZP, 1 | 34 | 128.8 | 11.4 | 12.9 | +0.70, +0.84 |
| H2O, TZ2P, 1 | 47 | 120.0 | 8.4 | 8.0 | +0.88, +0.98 |
| N2, TZ2P, 1 | 50 | 82.8 | 5.3 | 6.2 | +1.40, +1.51 |
| C2H6, DZP, 0 | 58 | 281.6 | 11.5 | 11.8 | +3.85, +5.15 |
| C2H6, SZ, 0 | 16 | 19.9 | 8.6 | 8.3 | +1.96, +4.71 |
| C3H8, SZ, 0 | 23 | 79.2 | 23.0 | 20.8 | -3.68, +7.51 |
| C4H10, SZ, 0 | 30 | 207.4 | 42.0 | 39.6 | -13.49, +9.72 |

At level 0 the minimal-basis alkanes show the limit of both fits: the quadrature of the fit on the coarse
grid is not variational, so RI-V passes below the Cholesky value (-13.5 meV for butane), and RI-LVL goes
above RI-V by 23, 53 and 126 meV for butane, pentane and hexane (level 0, SZ), against 4.6, 7.5 and 10.5
meV at level 1 in the ladder above. For a molecule of more than about eight atoms use `integration_level`
1 or 2 with a fit, and check the energy against the pair route on a small member of the series.

(nao-ae-density-fit-crystal)=
### The fits on a crystal

A `NAO-AE` crystal (a bulk, a layer or a chain) takes `two_body={"method": "ri-v"}` and
`"ri-lvl"` for `method="dft"` with a hybrid (`pbe0`, `hse06`) and for `rhf` and `uhf`. On a k mesh, Gamma-centered
or shifted, collinear or spinor, both fits sample the mesh itself with Bloch auxiliary functions per wave vector
$q = k - k'$ for the energy, the forces and the stress (see below); with `symmetry=True` they solve the irreducible
points of the space or magnetic group only. The auxiliary functions are
those of the molecule, summed over the lattice images like the orbitals; their potentials come from the same
lattice Hartree map (screened for `hse06`), the metric $V_{PQ}$ is built from them, and the exchange operator is
$-f \sum_j n_j \sum_P \bar B^P_{ja} B^P_{jb}$ with $B = V^{-1/2}\,(P|ja)$; the isolated-hole (Madelung) term of the
exchange is unchanged. `"ri-lvl"` fits the pair $\mu\nu$ on atoms $A$, $B$ by the functions of $A$ and $B$ (with their
images) only, with exact three-center integrals in the second pair. Energy, analytic forces and analytic stress
follow the fitted energy (the fit is variational in `"ri-v"`; for `"ri-lvl"` the derivative carries the local
solve of the dual coefficients), collinear and spinor (both fits), in `float64` and `float32`. The metric blocks of
`"ri-lvl"` are inverted with the same relative eigenvalue floor ($10^{-4}$) as the metric of the molecule's fit, so a
nearly dependent set of local functions cannot flip the sign of a mode. A cell small enough that $A \cup B$ holds every atom makes `"ri-lvl"` equal
`"ri-v"` for the unlike pairs.

Measured on a compressed H2 crystal (5 Bohr cube, bond 1.8 Bohr, `NAO-AE` SZ, level 0, PBE0, a few extra auxiliary
functions; Ha, the pair-density route is the reference): 26 auxiliary functions `"ri-v"`: energy +1.1e-7,
force 1.7e-7 Ha/Bohr, stress 3.4e-9 (xx) and 5.0e-9 (zz) Ha/Bohr^3 away; two functions (`[[0, 1.5], [1, 1.5]]`): energy
+4.5e-6, force 3.5e-6; `"ri-lvl"` at the same two functions: energy +7.9e-6, force 1.6e-6, stress 2.4e-6 (xx),
4.7e-6 (zz) from `"ri-v"` (the locality floor, matched by the finite difference of the energy with the cell
scale: 3.5e-5 against 3.5e-5 Ha per unit scale). A central finite difference of the energy over the position
reproduces the analytic force to 3e-7 Ha/Bohr (`"ri-v"` and `"ri-lvl"`), and the analytic stress differs from the
finite difference of the strain by the same constant (2e-4 Ha per unit scale, the grid) as the pair route. `hse06`:
with three functions the energy is 6.3e-6 Ha from the pair route, with one function 2.8e-3 (the screened kernel
wants more `s` functions; add them through `extra`). `float32` follows `float64` to 2.9e-6 Ha. Spinor and
collinear fitted energies and forces are the same to 1e-7.

Measured on LiH (rocksalt, $a=3.85$ Angstrom, atom 1 displaced by 0.3 Bohr, SZ, level 0, PBE0, one extra `s`
function): `"ri-v"` and `"ri-lvl"` forces agree with a central difference of their own energy to 1.1e-6 and 6e-7
Ha/Bohr (pair route 2.7e-7), the spinor solve to the same 1.1e-6 (`"ri-v"`) and 6e-7 (`"ri-lvl"`); the stress
trace differs from the difference over the cell scale by 4.0e-5 (`"ri-v"`), 4.1e-5 (`"ri-lvl"`) and 4.3e-5 (pair
route): the same grid constant, so the fit is 3e-6 or less from the pair route's own error. `hse06`: the fitted force
and the pair route have the same difference from the energy slope (5.4e-5 at level 0): it is the grid of the
screened kernel, not the fit. The pair route at integration level 1 (same cell and displacement) has analytic
0.0101209 and central difference 0.0101223 Ha/Bohr, a gap of 1.4e-6; the level-0 gap of 5.4e-5 closes by a factor
of 40 on the finer grid. `hse06` stress, fit against pair route (LiH SZ, level 0): xx 0.0104831 against 0.0104813
Ha/Bohr^3 (1.8e-6); the spinor `pbe0` stress equals the collinear one to 1.2e-9, and both are 1.3e-7 from the pair
route. A
2x1x1 mesh of the H2 crystal with four auxiliary functions: energy 3.0e-4 Ha, force 3.7e-5 Ha/Bohr and stress 7e-6
Ha/Bohr^3 from the pair route.

The cost is not that of a molecule: every auxiliary function costs a lattice Hartree solve and its adjoint, and the
force and the stress each need the fields of all of them. The solves of a batch of 24 auxiliary functions share the
geometry-only work (harmonics, radial placement, plane-wave tables, the transposed radial operators) and run as matrix
products, which is 3 to 4 times faster than one solve per function: with the default auxiliary basis (150 functions
for the two H atoms) the H2 cell's energy takes 17 s (52 to 82 s one function at a time; 3 s for the pair route),
and LiH with force and stress takes 27 s against 45 s for the pair route. The resident set stays below 190 MB. The
fit beats the pair route where $n_{occ}\,m\,n_{iter} \gg n_{aux}$; give `extra` a short list for a small crystal.
In a small cell the 150 default functions are 150 lattice solves against about two pair solves of the pair route, so
the pair route stays faster there; the near-atom sums of the solves (the batch width is sized to the plane budget, and
the plane-wave products run on eight partial sums) were cut: H2 at 150 functions with force and stress 93.8 s to
47.1 s, bit-equal (E, force and stress unchanged).
The space-group wedge is used by the grid sums of the fit when `symmetry` is on: the field contractions, the strain
sums and the forward lattice map run on the irreducible points with the orbit weights, and the group average of the
force and the stress completes them (H2 with 26 functions, force and stress: 23.4 s to 6.9 s; fields 5.95 s to
0.42 s, strain 5.02 s to 0.94 s, forward map 2.06 s to 0.83 s; energy, force and stress equal to 3e-16 and 2e-17).
The adjoint solves (2.7 s) still run on every point: the fitted density of an auxiliary function is not invariant, so
its adjoint needs all points (unfolding the auxiliary set over the orbits of the atoms would save at most the number
of equivalent atoms and is not built).
Measured crossover (Si primitive cell, SZ, level 0, PBE0, energy and force, default auxiliary basis, 2 threads, machine
load about 10): `"ri-v"` 333 s; the pair route had not finished after 1500 s and was stopped. Molecular memory (DZP,
level 1, zigzag alkanes, fresh process): hexane `"ri-v"` completes, 3.71 GB, 199 s (6 threads); butane `"ri-lvl"`
1.90 GB, 85 s (4 threads), the same as `"ri-v"` (1.89 GB).

**The fit on a k mesh without folding.** A hybrid on an $n_1\times n_2\times n_3$ mesh samples the mesh itself (every
mesh point, weights $1/N$; with `symmetry=True` the irreducible points against the whole mesh, the operator averaged
over the little group of each point): the exchange of the block at $k$ from the
occupied bands at $k'$ fits the pair density $\overline{\psi_{k'}}\,\phi_k$, which has the Bloch phase
$q = k - k'$, by auxiliary functions summed over the lattice images with that phase, $\chi^q_P = \sum_T e^{iq\cdot T}\chi_P(r-T)$,
in the complex metric $V^q_{PQ} = (\chi^q_P|K_q\chi^q_Q)$ of the kernel at that wave vector (its reciprocal sum runs over
$K = G+q$, the image phases enter the real-space remainder, and no mean is removed for $q \neq 0$). One table per $q$ of the
mesh differences (a vector $q$ and its images modulo the reciprocal lattice are one table; $q=0$ is the Gamma
table); the isolated-hole constant is the Madelung constant of the mesh's supercell. The result is the same sum as the
folded supercell fit: for the H2 crystal with four auxiliary functions a 3x1x1 mesh (complex phases) differs from the
folded fit by 3.2e-6 Ha in the energy and 2.7e-7 in the exchange energy (the 2x1x1 mesh by 3.2e-6), the pair route differs from both by
2.9e-4 (the fit's own error); the exchange tables take 5.5 s against 19.1 s for the folded run (3x1x1, 8.9 s against 19.1 s in total;
2x1x1, 6.7 s against 10.4 s). The forces and the stress are analytic on the mesh itself (below) for both fits; the
folded supercell (`fold_mesh`, a diagnostic) is a comparison. For `"ri-lvl"` the two differ by the locality of the fit
(9e-4 eV, H2 2x1x1), since the pairs of a supercell are not those of the mesh. On a 3x1x1 mesh of the H2 crystal the
fit on the irreducible points and on all of them agree to 1e-13 Ha (forces and stress included), and the force and the
xx stress of both fits follow central differences of their energy to 5e-7 Ha/Bohr and 1e-7 Ha/Bohr$^3$. The speed-ups above are measured at 2 threads at a
machine load of 10 to 12 and move with it: the Si wedge (energy and force, default set) took 48.9 s against 64.6 s
(1.3x) in the independent run, 62.3 s against 109.5 s in the run of the author; the pair route stays about 7x faster
in a cell as small as H2 with the default set (5.7 s against 39 s). The force of the fit and of the pair route on LiH
(SZ, `pbe0`, atom 1 moved by +0.3 Bohr) differ by 7e-5, 1.6e-5 and 1.1e-6 Ha/Bohr at grid levels 0, 1 and 2 (default
set; both routes share the grid error, which moves the force itself from 0.0074 to 0.0102 to 0.0109). Forces and stress on the mesh (true-k): the gradient of
the variational fit energy is assembled per wave vector $q$ from the complex wave map: the density term, the field term
(the weight of the image-phased remainder and the sum over $K = G+q$ contracted in both orders), the direct term of the
auxiliary functions $\nabla\chi^q_P$ and, for the stress, the cross virial of the wave map plus the image virial with
the image phase; the pairs at $q = 0$ go through the Gamma terms with the k weights and the mesh's isolated-hole
constant, so one fit serves the energy, the forces and the stress. The spinor solve (two parts per pair, the action
on the doubled bands) and a mesh shifted by half a step (no Gamma point; the wave vectors $k-k'$ are the Gamma-centered
ones) take the same route. Measured (H2 SZ `pbe0`, 3x1x1, default set): the force on atom 1 is 0.07186966 against
0.07187068 from a central difference of the energy at $\pm0.002$ Bohr (1.0e-6); LiH (2x1x1, atom 1 displaced 0.3 Bohr)
0.005746033 against 0.0057466 (6e-7); a shifted 3x1x1 mesh 0.07125573 against 0.07125608 (3.5e-7); the small set agrees with the
folded supercell to 2.6e-7 in the force and 5e-7 in the stress; the stress follows the strain derivative of the energy to the
grid baseline of the Gamma point (1e-4 relative); the spinor solve of a closed shell equals the collinear one to 1e-15.
The energy of a shifted mesh follows the pair route to 2.5e-6 Ha (2x1x1) and 3e-7 (4x1x1). Time (H2 3x1x1, default set,
forces and stress): 203 s, 609 MB. The pair route's force on a shifted mesh is not that of the pair energy (-0.1038 against
a central difference +0.0743 of the pair energy), so forces and stress of a shifted mesh are taken from this route; the
pair route keeps its energy.
For diamond carbon (SZ, `pbe0`, atom 1 displaced by 0.3 Bohr, 2 atoms)
the pair route needs 330 s for energy and force against 71 s for `"ri-v"` (energy -74.9363937 against -74.9362931 Ha, force 0.377414
against 0.377401 Ha/Bohr), the smallest crystal with $p$ electrons whose pair energy and force fit the 590 s limit.

(nao-ae-ghosts)=
## Ghost atoms and the counterpoise correction

A ghost atom carries its element's basis functions and its atom-centered grid but no nucleus, no
electrons and no relativistic potential, so a fragment can borrow its partner's functions without
its charge. Mark ghosts on the ASE structure with the per-atom array `"ghost"`:

```python
atoms.set_array("ghost", np.array([False, True]))
```

(or `Geometry(..., ghosts=(1,))` for the standalone geometry). The electron count follows the real
atoms; the nuclear repulsion, the Hellmann-Feynman force and the ZORA kernel skip the ghosts; the
force on a ghost is the Pulay force of its functions and the forces of the system still sum to
zero. The counterpoise correction of a dimer AB is
$E_\mathrm{CP}(A) = E(A \text{ with ghost } B) - E(A)$ at the geometry of the dimer. Ghosts
work on molecules and on crystals (`kpts=...`), in `float64` and `float32`; the other bases and the
plane-wave and PAW routes raise by name when a geometry has a ghost.

(nao-ae-crystals)=
## DFT+U on a molecule

`hubbard_u={"Ni": {"l": "d", "U": 6.0}}` with `method="dft"` and a molecule on `NAO-AE` adds the
on-site correction (every form of the guide: `dudarev`, `liechtenstein`, `amf`). The shell of an
atom is the Loewdin-orthonormalized valence radial function of the channel `l` on that atom
([which shell is projected](#dft-u-shell); its `2l+1` components), so the occupation matrix is the block of $S^{1/2} D S^{1/2}$ of those functions; the
projector `"raw"` and `"orthonormal"` coincide there. The correction enters the Fock matrix and
the energy of the atom-centered SCF at float64 and float32. The nuclear gradient of a `+U` run is
analytic (the overlap response of the Loewdin projector is the Frechet derivative of $S^{1/2}$),
closed shell or unrestricted, float64 and float32; a crystal takes it too ([DFT+U on a crystal](#nao-ae-crystal-hubbard)).
`calc.hubbard_response()` gives the linear-response $U$ of the shells of a molecule (the analytic
coupled-perturbed response of the Loewdin shells, closed shell or unrestricted, `float64` and
`float32`: the shell shifts solve the singlet Casida operator including the `+U` kernel, no
finite difference of shifted SCFs; a reference the route does not cover, as a spinor or fractional
occupations, keeps the finite difference). Tests:
`atom_centered_hubbard.rs` (the on-site energy is positive and the `+U` minimum is not below the
plain one; the gradient of H2 and of the unrestricted H2+ follows its energy, the float32 gradient is
the float64 one; the response $U$ of water is positive and equal for its two hydrogens, and the unrestricted
response of closed-shell water is the restricted one).

## Spinor (noncollinear) Kohn-Sham and spin-orbit on a molecule

`Mandacaru(method="dft", basis="NAO-AE", xc="lda"|"pbe"|"r2scan"|"pbe0"|"b3lyp"|"hse06")` or `method="ghf"` on a molecule with one moment vector per
atom (`atoms.set_initial_magnetic_moments` with 3-vectors) solves the noncollinear Kohn-Sham problem
on the atom-centered grid. The state is one $2m \times 2m$ density; its charge $n$ and
magnetization $\mathbf m$ at the grid points come from the Pauli components of the Loewdin-frame
density, the Hartree potential of the charge is the multipole solver of the scalar engine, and
the exchange-correlation is the noncollinear gradient reduction at each point (exact for a
collinear state, smooth where $\mathbf m$ vanishes, no spin frame). It gives a scalar and three
vector potentials, whose matrices the engine's quadrature forms. A collinear moment reproduces the
unrestricted energy, and rotating the global spin axis leaves the energy unchanged
(`atom_centered_spinor.rs`).

The spinor state also runs:

- **r2SCAN**: the four-branch reduction of the noncollinear meta-GGA on the Pauli kinetic densities
  $\tau_c = \tfrac12\sum_{ab} \mathrm{Re}(D_c)_{ab}\nabla\phi_a\cdot\nabla\phi_b$; the paramagnetic
  current of the spinors is not folded into $\tau$ (the usual noncollinear meta-GGA);
- **exact exchange**: `pbe0`, `b3lyp`, `hse06` and Hartree-Fock (`method="ghf"`):
  $E_x = -\tfrac f2\,\mathrm{tr}[DK]$ with the full $2m \times 2m$ density, the four spin blocks of
  $K$ built from the Cholesky factors of the pair matrix (the screened kernel of `hse06` the
  short-range one of the collinear route);
- **DFT+U** (`hubbard_u`): the Loewdin shells with the spinor occupation matrix
  ([DFT+U](dft_u.md)), `dudarev` and `liechtenstein`.

The rVV10 nonlocal correlation (`pbe+rvv10`, `r2scan+rvv10`) runs on a spinor molecule: it sees the
charge density alone, summed on the coarse rule of the collinear route. The grid fields of a
spinor state raise by name (the `+U` linear response of a spinor crystal runs: see the DFT+U crystal section).

The linear response of a spinor molecule (`get_excitations()`) runs with the engine's kernels
and does not move with `grid_spacing`. A request that cuts a spin-orbit
multiplet returns one state per level: argon (`spin_orbit=True`, LDA) has the dark $J=0$ state of the
$3p\to4s$ group at 19.9287 eV and the degenerate $J=1$ level three roots 29.6 meV above it, with the
oscillator strength of the triplet borrowed through the spin-orbit term. Real-time propagation of a
spinor state (`get_real_time()`) runs for the density functionals and the hybrids, with the kick in
the length gauge, `kernel="adiabatic"` or `"independent"`, and the spin-orbit term in the one-body
operator; a tilted moment propagates like its collinear state (the dipole agrees to $10^{-4}$) and the
H$_2^+$ strength function peaks at its spinor linear-response pole (12.25 and 12.24 eV). The
velocity gauge with the spin-orbit term, the Hartree-only kernel and the meta-GGA (its current of
the complex spinor density) raise by name.

The analytic forces of a spinor state (`get_forces()`) are the Hellmann-Feynman and orbital-motion
terms of the collinear gradient generalized from the two spins to the four Pauli channels: the
charge channel carries the kinetic, nuclear and Hartree terms, all four the exchange-correlation
potentials and fluxes, and the overlap term uses the spin-traced $W = \tfrac12(DF + FD)$ of the full
Fock matrix (the exact exchange of a hybrid or of `ghf` is differentiated through the real pair
densities of the occupied spinors, $R_{ij}=\sum_c\chi^c_i\chi^c_j$ and the antisymmetric
$I_{ij}$ of the imaginary parts, each a Hartree energy of the multipole map; the meta-GGA adds the
kinetic-density potential to the kernel of the orbital-motion term; the overlap response of the
`+U` shells is the Frechet derivative of $S^{1/2}$ of the collinear route on the spin blocks). The spin-orbit energy is differentiated through the orbitals (first and second
derivatives), the moving points and weights, and $\nabla K$ itself, which follows each atom's
free-atom potential through its Hessian. A collinear moment gives the unrestricted force, and the
spin-orbit part of the HBr force agrees with the difference of the energies to $10^{-8}$ Ha/Bohr
(`atom_centered_spinor.rs`); the remaining difference from the energy differences, $3\times10^{-5}$
Ha/Bohr on that Br molecule at the coarsest integration level 0, is the collinear route's own grid
error: for HBr at R = 2.75 Bohr (LDA, step 0.005 Bohr) the spinor and the collinear force differ from the central
difference of the energies by the same $1.5\times10^{-5}$ Ha/Bohr at level 1 (the Python default; the spin-orbit increment is
$-2.12542\times10^{-4}$ analytic against $-2.12551\times10^{-4}$ from the energies) and $8.8\times10^{-6}$ at level 2. The
difference is the truncation of the central difference: it falls to $3.1\times10^{-6}$ at level 1 when the step is
halved to 0.0025 Bohr, so the force meets $10^{-5}$ against a converged finite difference. The start moments of a
hybrid or Hartree-Fock noncollinear run decide the SCF branch: moments of length 1/3 per atom can land on different states at
displaced geometries, moments of length 1 give consistent branches.

An open-shell heavy atom (the 4p$^5$ bromine atom: the hole sits among the near-degenerate
spin-orbit sublevels of the p shell, a flat orientation mode) leaves the integer-occupation
iteration creeping for hundreds of steps. When that iteration has not converged, the spinor
Kohn-Sham solve runs a Fermi-Dirac ensemble of width 2 mHa from the same start, which converges in
a few steps, and refines the integer-occupation state from its density (37 iterations for Br at
the lowest level; a state that converges at once is unchanged).

`basis={"name": "NAO-AE", "relativity": "scalar", "spin_orbit": True}` adds the spin-orbit term of
the same ZORA Hamiltonian that gives the scalar kinetic operator: with $K = 1/(2 - V/c^2)$,
$(\sigma\cdot p)K(\sigma\cdot p) = p\cdot Kp + \sigma\cdot(\nabla K \times p)$, and the second part
(built by quadrature from the gradient of the superposed free-atom potential, $\nabla K =
k^2\nabla V/4c^2$) is a fixed one-body operator $\sum_c \sigma_c \otimes (-iA_c)$. Without
`spin_orbit` a noncollinear run on a scalar-relativistic basis carries the term as well, because
the spinor Hamiltonian is the ZORA one; a `relativity="none"` basis has none. `spin_orbit=True`
without `relativity="scalar"` raises `ValueError`. The sign and size are checked on the closed p
shells of Ar and Kr: the $j=3/2$ levels lie above the $j=1/2$ pair by the order of the measured
$^2P_{1/2}-{}^2P_{3/2}$ splitting of the ion (NIST Atomic Spectra Database: Ar II 1431.6 cm$^{-1}$,
Kr II 5370.1 cm$^{-1}$); the numbers are in the test log of `atom_centered_spinor.rs`.

(nao-ae-crystal-hubbard)=
## DFT+U on a crystal

`hubbard_u={"Ni": {"l": "d", "U": 6.0}}` with `method="dft"` and `kpts=...` on `NAO-AE` adds the
same on-site correction to the Bloch Kohn-Sham problem. The shell of an atom is the
Loewdin-orthonormalized valence radial function of the channel on that atom
([which shell is projected](#dft-u-shell)); its occupation matrix
is the sum over the k-points of the shell block of $S_k^{1/2} D_k S_k^{1/2}$ ($S_k$ the overlap of
the Bloch sums; the orthonormalization of the whole lattice is the block diagonal of those),
`dudarev`, `liechtenstein` and `amf`, restricted, collinear spin-polarized (antiferromagnetic
starts included) and spinor (`spin_orbit=True`, moment vectors; the spin blocks of the occupation
matrix). With the space group (`symmetry=True`) only the irreducible k-points are solved: the
occupation matrices are completed over the operations by rotating the real harmonics of each
shell with the Wigner matrix of the operation and permuting the atoms (a spinor shell also takes
the SU(2) matrix of the rotation, and the time-reversed image for an antiunitary operation or the
star of a state without moments); the energy equals the whole mesh's to $10^{-9}$ Ha. The forces
and the stress are analytic: at fixed band coefficients the energy depends on the overlap through
the Loewdin occupations only, its response $Z_k$ (the eigenbasis derivative of $S_k^{1/2}$ against
the density and the shell potential) joins the energy-weighted density of the Pulay term with the
opposite sign, so the same sweep of the grid carries the displacement of the atoms and the strain
(the stress of a compressed chain is negative, a stretched one positive). `float32` runs with no
`float64` arithmetic.

`calc.hubbard_response()` on a crystal is the linear-response $U$ of Cococcioni: every shell of an
element is shifted by $\alpha$ at once (the cell is the periodic image of the perturbation, so
the space group is kept; use a supercell to isolate it), the bare response $\chi_0$ is the sum
over the Kohn-Sham states at the converged potentials
($\sum_k w_k\sum_{i\ne a}(f_i-f_a)/(\epsilon_i-\epsilon_a)\,|\langle i|P|a\rangle|^2$), the screened
$\chi$ the central difference of two self-consistent runs at $\pm\alpha$, and
$U=\chi_0^{-1}-\chi^{-1}$ per element. The screened response is the coupled-perturbed one for a
restricted or collinear (antiferromagnets included) state, with the space
group: the first-order density matrix of every k-block in the band basis,
$\delta D_{pq}=(f_p-f_q)/(\epsilon_p-\epsilon_q)\,F^{(1)}_{pq}$, closed by the exact second
derivative of the energy (the Hartree map and the exchange-correlation point kernel applied to the
change of the density, of its gradient and, for a meta-GGA, of the kinetic energy density on the
points of the SCF; the exchange operator of the density change for a hybrid at Gamma, applied
through the eigenvectors of the change, since the exchange is linear in the density matrix; and
the Loewdin shell kernel of the `+U` model), solved by conjugate gradient in the k-weighted inner
product. A spinor state without magnetization (spin-orbit, no start moment) takes the same solve
on its spinor bands: the scalar shift keeps the magnetization at zero, so the kernel is the
scalar one and the shell kernel the spinor `+U` model. A magnetized spinor state (a start moment
vector) takes the noncollinear kernel: the four Pauli density changes (charge, and the
magnetization vector) and their gradients go through the second derivative of the noncollinear
point functional (the directional derivative of its potentials and fluxes), the Hartree map acts
on the charge change only, and the spin-orbit-free collinear limit is the collinear coupled value
along any axis. A magnetized meta-GGA (r2SCAN) adds the kinetic density of each Pauli component
($\tau_0$ and the spin kinetic density $\mathbf T$): the point kernel is the twenty-by-twenty Hessian of
the noncollinear meta-GGA on the change of the twenty fields, and the first-order Fock matrix gains
$\frac12 \sum_a \nabla_a\phi^\dagger\,\partial^2 f/\partial \tau_c\,\nabla_a\phi$ in each Pauli block. A spinor hybrid applies the exchange operator to the spinor density change
(through its eigenvectors, one electron per band), and the rVV10 pair term is linearized exactly
(the second derivative of the pair-sum energy: the sums of the kernel and of its first and second
derivatives in the two saturated variables, once for the ground state and once per solve
iteration, with the second derivatives of the local quantities). It divides no
rounding by a shift, so `float32` follows `float64` (the crystal $U$ of a hydrogen molecule in a
cell is 1.2954 Ha at both precisions, and 1.29536 against 1.29536 for the spinor crystal; the
difference of two `float32` runs was 1.03) and the result
is returned with `analytic=True`; `float32` runs the unperturbed state at a tolerance of 1e-5
(1e-8 is below what the type reaches). Every semilocal, meta-GGA, hybrid and rVV10 state has the solve (`analytic=True`); the
difference of two runs at $\pm\alpha$ is the independent check of the tests. A hybrid on a k mesh is solved in its Gamma supercell (uniform shift of every
shell of the supercell, the response per shell is the crystal's; `shells` counts those of the supercell). A smeared state (a metal) carries
the Fermi-surface term, $-\partial f/\partial\epsilon$ on the diagonal and on nearly degenerate
pairs, and the shift of the chemical potential that keeps the particle number (one per spin
channel, or one for both when the moment is free), in the bare and in the coupled response. The
spinor crystal has the sum over spinor states as its bare response (without spin-orbit it is
the restricted one). Shells that span the
whole basis (`size="SZ"`: one function per atom) have no response to a uniform shift and raise; use
`DZP` or larger. The response accumulates in the run's precision (`float32` has no `float64`
accumulator). The shell of a crystal is always the Loewdin one, so the `projector` key changes nothing
(as for a molecule). A hybrid with `hubbard_u` on a crystal runs at Gamma (checked by finite differences
on forces and stress); on a k mesh it folds into the Gamma supercell (the `+U` energy is reported per
cell, with the shells of the first copy; the charge of the problem is per cell, the supercell
holds one per copy). The screened hybrid `hse06` with `hubbard_u` on the spinor (noncollinear,
spin-orbit) crystal runs with forces and stress (checked without spin-orbit coupling and magnetism,
where the spinor crystal must be the restricted one; a heavy-element spin-orbit hybrid with `+U` has
not been compared with central differences, one spinor solve of it takes minutes): for a nonmagnetic helium hydride cation (`U = 4 eV` on the
hydrogen shell) the spinor crystal has the restricted one's energy to 1e-9 Ha, `+U` energy to 5e-8,
forces to 7e-8 Ha/Bohr and stress to 4e-9 Ha/Bohr^3, and the correction moves the force of the bond
(0.1539 to 0.1574 Ha/Bohr); central differences of the spinor energy give a force within 1.9e-5 Ha/Bohr
(h = 0.01 Bohr) and a stress within 1.7e-5 Ha/Bohr^3, which is the level of the hybrid without `+U`
in that small cell (the neutral hydrogen molecule on the same grid: 1.1e-5 to 1.3e-5; the restricted
helium hydride with and without `+U`: 1.7e-5 and 1.6e-5), so it belongs to the grid of the hybrid, not to
the correction or the spinor route (`atom_centered_periodic_spinor_hybrid_hubbard.rs`).
Tests: `atom_centered_periodic_hubbard.rs` (the `+U` energy opens the gap
of an antiferromagnetic hydrogen chain; the group-completed occupations give the energy of the
whole mesh; a compressed H2 bond is pushed apart; the stress sign of a chain; the float32 run, its
forces and its stress; the spinor crystal with and without its group is the restricted one in
energy, forces and stress; a spin-orbit HCl crystal with a `+U` 3p shell lowers its energy and
pushes its compressed bond apart; the crystal response of H2 in a cell is the molecular one, the
coupled-perturbed one equals the difference of two shifted runs (also for a metallic chain and an
antiferromagnetic chain), its float32 run follows float64, the spinor response is the restricted
one (coupled against the difference of two spinor runs, and in `float32`), and it raises for SZ
shells; the coupled-perturbed response of a meta-GGA and of a hybrid (HeH+ in a cell) equals the
difference of two shifted runs, and a hybrid on a 2x1x1 mesh answers in its supercell; the
spin-orbit `+U` force increment at a strong $U$ is the scalar one to the size of the spin-orbit
term; the coupled response of a magnetized spinor hydrogen crystal equals the collinear one with
the moment along z and along x and the difference of two shifted runs (also in `float32`), and so
does a magnetized spinor hybrid (the exchange operator of the Pauli density change); a spinor
hybrid and a spinor meta-GGA follow the restricted response in `float32`; the rVV10 pair term of
the response equals the difference of two shifted runs and follows `float64` in `float32`;
the coupled response of a magnetized spinor r2SCAN crystal equals the collinear one, the
difference of two shifted runs and follows `float64` in `float32`; a nitrogen atom in a 7 Bohr
cell with r2SCAN (seven electrons, three unpaired, a kinetic-density kernel that moves the
response by 18 % between the bare and the screened value: chi0 -0.04279582, chi -0.03524837,
U 5.0033 eV) has the same coupled response with the spinor moment along z and tilted (to 1e-6, the
moment stays 3.000), equals the difference of two shifted runs to 1e-5 and follows `float64` in
`float32` to 1e-4;
a hybrid `+U` crystal on a 2x1x1 mesh; a Cu2 cell with
Liechtenstein `d` shells has the energy of the whole mesh with the space group).

## Crystals

`Mandacaru(method="dft", basis="NAO-AE", kpts=(n, n, n))` on a periodic structure solves the
Kohn-Sham problem of the cell on the atom-centered grid. The atoms of one cell carry radial times
angular rules and the cell function of each atom is taken among the atoms of every lattice image,
so the cell functions of all images sum to one and a periodic function integrates over one cell
as the sum of the atoms' integrals over all space. The images listed reach far enough beyond the
atoms' grids that the shares of the partition no longer change with a longer list (cells of 2.8 to
16 Bohr): a small cell, a k mesh and its supercell, and symmetry-equivalent directions integrate
alike. An elongated chain or layer cell with a wide vacuum lists a shorter, ellipsoidal set of
images (far fewer of them); it can differ in the shares of points far out in the vacuum. The basis enters as Bloch sums of the numerical
orbitals; the Hartree potential is the lattice sum of the atoms' multipole fields (a Gaussian model
of the low moments summed in reciprocal space, the remainder by radial Poisson solutions over the
images), the nuclei are point charges split by erfc/erf. Local and gradient-corrected
functionals, any Monkhorst-Pack mesh, Fermi-Dirac smearing, collinear spin (the total moment of
the initial magnetic moments is fixed), meta-GGA functionals and both precisions run. A global
hybrid (`pbe0`, `b3lyp`, Hartree-Fock) runs at one k-point (the 1x1x1 mesh) with analytic forces and
stress: the pair densities `conj(psi_j) psi_i` of one k-point are periodic, the lattice Hartree map gives
their potentials, and the missing average of the potential of a unit pair density (an isolated hole)
is restored with the Madelung constant of the lattice (`-2.8373/L` for a cube). The rVV10 pairings
(`pbe+rvv10`, `r2scan+rvv10`, and `hse06+rvv10` with the exact exchange of one k-point) run on a crystal: the pair sum of the molecular route runs over the
points of the cell and the sources of every lattice image within a reach (8 Bohr by default,
`nonlocal_reach` of the crystal options), the kernel switched off smoothly over the last 2 Bohr, so
the energy is that of the switched kernel and its potentials, forces and stress are exact
derivatives of it (H2/He cells, central differences: force 8e-7 Ha/Bohr, stress 1e-4 relative).
The cost grows with the square of the points times the images in reach (a hydrogen atom in a 6 Bohr cell
has ten images in reach, in a 10 Bohr cell two: the cell of a test is chosen with that in mind); every pair sum
runs over the sources in the order of a cell list, as contiguous arrays (the SCF sums keep the order of
the earlier list, so their numbers are unchanged), and the kernel of the response uses bins of half the
reach and one division a pair. Float32 of the pair sum: the cell list (bin origin, bin side,
lattice translations, the bins of a target) and the pair distances run in the scalar of the run
(`Real::floor_index` takes a bin in that scalar, with no step through `float64`). Two inputs enter
as `float64` by name, because the objects that carry them store them so, and are rounded once at
the entry of `periodic/nonlocal.rs` (`evaluate`, `pair_derivatives`, `Kernel::new`): the positions
of the integration points (`SpatialGrid`) and the lattice vectors with their reciprocal vectors
(`Cell`), plus the atom positions the virial reads. No `float64` value is summed. With exact exchange it
raises by name. The range-separated hybrid `hse06` runs with the
short-range kernel `erfc(omega r) / r` in the same lattice map (the Gaussian model carries
`1 - exp(-G^2 / 4 omega^2)`, the remainders the radial erf kernel of the molecular route, and the
`G = 0` term `pi Q / (omega^2 V)` stays because the kernel is integrable); it needs no isolated-hole
term, but its images matter while `omega L` is small (`omega = 0.11`): H2 in a 8 and 12 bohr cell
is 93 and 11 mHa from the molecule. A hybrid on a k mesh loops over
the irreducible k-points against the whole mesh (below), also with `hubbard_u`, on a chain or a layer,
and for double hybrids, excitations and real time. With a density fit, the cases the fit on the mesh
does not cover (and any run with `fold_mesh`) fold the mesh into the `n1 x n2 x n3` supercell at Gamma
instead (the pair densities at the mesh wave vectors are those of the supercell): the energy is the
supercell energy per cell, the forces are those of the first copy of each atom, and the cost grows with
the cell count.

Checks: the cell functions integrate the cell volume with an error that falls with
`integration_level` (9.5e-3, 2.8e-3, 2.2e-6 at levels 0, 1, 2); H2 alone in a 14 Bohr cell has the
energy of the molecule to 3e-5 Ha (LDA) and a hydrogen atom the atomic energy to 4e-5 Ha (spin
polarized); the energy scan of silicon (level 0, 2x2x2 k-points) has its minimum at 10.64 Bohr with
`DZP` (experiment 10.26 Bohr; larger sizes are not measured for the crystal yet). The forces of a crystal are analytic: the basis images moving (value, gradient and Hessian of each
Bloch image with its phase), the grid points carried by their atoms, the nuclear and Hartree fields
of every atom over the lattice images and the reciprocal model, the partition weights among the
images, and the Ewald repulsion; they agree with central differences of the energy to 3e-7
Hartree/Bohr (LDA, PBE, a k-mesh). The Hartree potential of the crystal is the mean of the
multipole map and its adjoint, as on molecules, so the SCF is stationary. The stress is analytic too: the pair virial
of the same image terms (each force term times the separation of the image from the owner of the
point), the strain of the Ewald sums (real-space virial, reciprocal vectors and volume, the
Hartree model and the nuclear constant) and the partition term; it agrees with central differences
of the energy under strain (xx and yz components of a compressed H2 cell) to better than 1e-6 Ha/Bohr^3.

`method="vqe"` and `"adapt-vqe"` run on a crystal too: the integrals are those of the
Hartree-Fock orbitals of the cell at Gamma (a k mesh is folded into its supercell, with the
Madelung energy of the isolated hole in the constant), written as a second-quantized model, so
`active_space` selects orbitals as for a molecule. The determinant of the model reproduces the
Hartree-Fock energy of the cell.

`embedding={"active_atoms": [...], "xc": ..., "projector": "huzinaga" | "manby-miller", ...}` with
a quantum method embeds the active atoms (every copy of them in the folded supercell) in the
Kohn-Sham crystal at Gamma: the occupied orbitals of the restricted closed-shell solution are
partitioned with Pipek-Mezey (`"lowdin"` or `"mulliken"` populations) or SPADE (`"spade"`), the
embedding potential `v_emb = F[gamma_A + gamma_B] - F[gamma_A]` and the chosen projector (shifted
Huzinaga or Manby-Miller level-shift `mu S gamma_B S`) are built from the self-consistent Fock
operator, the embedded Kohn-Sham problem is solved to verify DFT-in-DFT, and the occupied
environment subspace is explicitly projected out (`gamma_B S C_A = 0`) before building the active
second-quantized model (supporting `"frozen"` and `"active_orbitals"`). With every atom active the
model is that of the Kohn-Sham orbitals; with the Hartree-Fock functional as environment the
determinant of the embedded model reproduces the Hartree-Fock energy of the whole crystal.
Spin-polarized references, Wannier localization (`"mlwf"`), and `"buffer"` raise by name.

An embedded crystal has analytic forces and stress, `float64` and `float32`, with and without a fit and a
double-factorized model. The environment is part of the energy: the canonical orbitals of the model, the
localization (Pipek-Mezey or SPADE) and the Kohn-Sham orbitals are each made stationary by their own
multipliers, the last by a coupled-perturbed solve with the functional's kernel, before the derivative at
fixed coefficients. The rVV10 pair term of the environment is part of the derivatives; an implicit solvent
raises for them by name. `hubbard_u` is refused by `Mandacaru` for a quantum method, embedded or not.

The degenerate levels of the model of a crystal (and of an embedded one) are turned into a frame fixed by
periodic functions of the fractional coordinates, so an active space that cuts such a level does not depend on
the eigensolver. A level that none of them resolves keeps the eigensolver's frame: the run warns and writes a
`[DEGENERATE FRAME]` block with its energy and degeneracy. The frame turns with the cell, but the
atom-centered angular grid does not: under a rotation that is not a symmetry of that grid, a degeneracy that
is only a point-group one splits (the empty p triplet of a He atom in a 2 A cube by 2e-2 Ha at level 0 and
1e-3 Ha at level 2), and the energies of rotated and unrotated crystals differ by the quadrature error
(3e-4 eV for a three-cell H chain with 100 points). The degeneracy of the wave-vector pairs `+k`, `-k` of a
folded mesh comes from translation and survives any rotation.

`save_state=path` writes the converged state of a crystal (the Fock matrices of the last iteration,
one per k-point and spin block, real and imaginary parts, in one column of a Parquet table written
through `mandacaru-parquet`, with the digest of the problem in the file's metadata: the geometry bit
by bit, the basis recipe, the functional and every physical option, the float type); `load_state=path`
starts the SCF of a run of the same problem from it, which converges in two iterations to the same
energy (a H2 cell with `DZP`: seven iterations from the core Hamiltonian, two from the file). The
numbers are of the precision of the solve (a float32 solve keeps and writes a PLAIN float32 column, a
float64 solve a float64 one; nothing is widened), so a round trip is bit-identical. A file of another geometry, basis, functional, option set
or float type is refused by name ("belongs to another problem"), and the reader checks the footer
before it reserves the column from the memory budget (a counting-allocator test keeps the heap inside
the reservation). A hybrid on a k mesh saves the state of its k mesh (a file of the folded supercell
written by an earlier version is still read, and the run then folds); the spinor crystal saves its
two-component blocks.

What a crystal does not build raises `NotImplementedError` naming the option, and no option is
ignored: `vdw` other than `"ts"`, `solvent`, `electric_field`, `n_electrons`,
`save_crystal`/`load_crystal`, `save_hamiltonian`/`load_hamiltonian`, `checkpoint`/`resume`, an
`eigensolver` or `kinetic` other than the defaults, a `periodic_scf_options` key besides
`tolerance`, `max_iterations`, `smearing`, `width_ha` and `multigrid_scf`
([the levels](#nao-ae-levels)), `smearing="tetrahedron"`,
`active_space` with `method="dft"` and initial moments on a quantum method.

A crystal periodic along one or two axes (`pbc` with one or two `False`: a chain or a layer) runs
with the Coulomb interaction truncated across its vacuum: the images exist only along the
periodic axes, the long-range kernel is the cylinder or slab cutoff (every `G = 0` term dropped,
which cancels in a neutral cell; the energy of a charged chain or layer depends on the truncation
radius), and the energy does not depend on the length given to a non-periodic cell vector. A
direction that is not periodic takes one k-point. Energies, forces, the stress of the periodic
directions (the other components are zero; the volume is that of the given cell), collinear and
spinor states, both precisions, the hybrids and the quantum methods run. Refused on a chain or a
layer, because they are built with the three-dimensional kernel: `two_body` density fits,
`exxdiv_treatment="gygi-baldereschi"`, `solvent`, the linear response and excited states, real
time, Berry phases, XAS, phonons and electron-phonon coupling, IR and Raman, elastic constants and
`GW`/BSE/SHG. No space-group reduction is used there. The default
smearing is Fermi-Dirac at 0.1 eV, as for the other crystals (a hybrid fills whole bands unless a
width is given). `smearing={"method": "gaussian", "width": ...}` and `"methfessel-paxton"` fill with
those occupation functions: the energy is the matching free energy `E - sigma S`, and the analytic
forces and stress follow it (the Hellmann-Feynman terms use the occupations, the Pulay terms the
energy-weighted density matrix of the same occupations); the `hubbard_response` of a smeared crystal
needs Fermi-Dirac. The Methfessel-Paxton occupation overshoots (a level one and a half widths below the
Fermi level holds more than its two electrons, one above it a negative number: 2.0234 and -0.0233 for
the stretched hydrogen pair at a width of 0.06 Ha), and the negative occupation stays in the density,
the Hubbard shells and the forces; checked against central differences of the free energy with two
levels inside the width: force 0.04369962 against 0.04369874 Ha/Bohr, stress 5.8612e-4 against
5.8612e-4 Ha/Bohr^3 (the Gaussian fill of the same cell: 0.04075969 against 0.04075908, and its force
differs from the Methfessel-Paxton one by 2.9e-3, so the case tells them apart). In a gap of three to
sixteen widths with the electrons filling the states below it, the Methfessel-Paxton level is the
root of the electron count nearest the middle of the gap (the occupation is not monotone, so the count
has several roots); beyond sixteen widths it is the middle of the gap. `exxdiv_treatment="gygi-baldereschi"` (or `gygi_baldereschi=True`) of an `hse06`
crystal replaces the point limit `pi / omega^2` of the screened kernel at `G = 0` by its average over
the Voronoi sphere of the cell's one k-point (radius `(6 pi^2 / V)^(1/3)`, the supercell of a folded
mesh), with its volume derivative in the stress; the two treatments approach the isolated-molecule
limit from either side as the cell grows (`pbe0`, `b3lyp` and Hartree-Fock keep their isolated-hole
Madelung term and raise for it). A double hybrid (`b2plyp`, `pbe0-dh`, `hse06-dh`) of a restricted closed-shell crystal at Gamma (a k mesh folds into its supercell) adds its scaled second-order correlation `c (os + ss)` of the Kohn-Sham orbitals over the whole virtual space, from the lattice-summed pair integrals of the quantum model, with the isolated-hole constant `f v_M` removed from the occupied levels; the energy is in `result._raw["second_order_hartree"]` and the free energy. Its forces and stress need the analytic second-order gradient and raise `NotImplementedError`; the spinor and the spin-polarized crystal raise. For a helium atom in a cube the second-order energy approaches the molecular one as the cell grows (11.6 %, 7.3 %, 5.5 % off at 6, 8, 11 Bohr, tested). `method="ghf"` is the Hartree-Fock spinor crystal (the Hartree-Fock
functional on the spinor route; `magmoms` or vector moments start the noncollinear solution; its energy
along any axis of a start equals the unrestricted one for a hydrogen atom, tested). `vdw="ts"` adds the
Tkatchenko-Scheffler correction of the geometry and the functional (energy, forces and stress; `vdw="mbd"`
needs the Hirshfeld volumes of the state and raises). `kpts` follows the Monkhorst-Pack rule (`gamma=False`, the default, shifts an even
axis by half a spacing; a quantum method needs `gamma=True`, which folds into the supercell, and so
does a hybrid with a density fit that folds). A quantum method on a mesh reports the energy per cell. `method="rhf"` and `"uhf"` run on
a crystal as the exact-exchange functional `hf`. An antiferromagnetic start (initial moments of both
signs) biases the first iterations of the two spin channels toward each atom's own spin; the total
moment stays the sum of the starts. `project_translation=True` removes the mean force. The forces of `vqe` and `adapt-vqe` on a crystal are analytic (the folded supercell's force, averaged
over its copies): the densities of the state are relaxed for the response of the Hartree-Fock orbitals and
differentiated with the periodic atom-centered terms (the one-body part, the Hartree pass of every Coulomb
form, the overlap term and the Ewald repulsion); the relaxed densities of the Hartree-Fock determinant give
the force of the Hartree-Fock crystal to 1e-15 Ha/Bohr (tested). A state that mixes exactly degenerate
orbitals is refused by name. The stress of `vqe` and `adapt-vqe` on a crystal is analytic too: the sweeps of the one-body, overlap and Hartree passes plus the strain derivative of the Ewald structure terms of the nuclear attraction and of the Coulomb forms, of the nuclear repulsion and of the Madelung constant of the reference energy (`E_nn + v_M N / 2`); the relaxed Hartree-Fock determinant of a hydrogen cell has the stress of the Hartree-Fock crystal to 1e-15 Ha/Bohr^3 (tested).
`get_eigenvalues`, `get_k_point_weights`, `get_ibz_k_points`, `get_fermi_level`, `get_number_of_bands` and `get_number_of_spins` read the Kohn-Sham levels at the k-points of the SCF (so the ASE density of states works); `result.partial_charges()` (the default, which ASE `get_charges()` reads) returns Mulliken charges (nuclear charge minus the gross populations of the atom's basis functions, summed over k-points and spins) and `partial_charges("becke")` the electrons in each atom's cell of Becke's partition with its atomic-size adjustment (each atom's size is the radius at which its free local-density atom's density falls to 0.03 electrons per cubic Bohr, solved natively, so the boundary of a polar bond moves toward the smaller atom: HF has H positive and F negative under both methods); other charge methods are not built. `atoms.get_magnetic_moments()` returns the Mulliken spin populations (up minus down gross electrons of each atom's basis functions, summing to the total moment); volumetric fields of a crystal are not built. `periodic_scf_options={"free_moment": True}` runs the collinear spin-polarized solution with free spin populations (one Fermi level for both spin channels; nonzero initial moments only bias the start; needs a smearing width) and `magnetic_moment` reports the self-consistent total. `calc.band_structure(path=...)` runs one non-self-consistent pass at the path points over the converged Hartree and exchange-correlation fields (`nao_ae_crystal(..., path_kpoints=...)` returns `bands_hartree`), so a path through the SCF k-points reproduces the SCF levels; a hybrid functional raises (its exact exchange has no point field). The levels of a converged state are those of the Fock matrix of its density.
`atoms.calc.result.volumetric_field("density")` and `("spin_density")` sample the density of a `NAO-AE` crystal on a regular grid of its cell (`grid=(n1, n2, n3)`, default a step of about 0.2 Bohr) by summing the Bloch orbitals of the converged state over the lattice images at the grid points; the field's `integral` is the electron count (the moment for the spin density), and `write("rho.cube")` takes the existing cube and xsf writers (tested: 2.000 electrons to 2e-3 on a 28^3 grid, and the moment of a triplet cell). `get_magnetic_moments()` returns the Mulliken spin populations per atom (up minus down gross populations, summed over the k-points; they add up to the total moment), and `calc.band_structure(path=..., npoints=...)` solves the levels along a path in one non-self-consistent pass over the converged potential (a hybrid functional raises by name).

`calc.symmetry_constraint()` works on a `NAO-AE` structure, whose forces are analytic: a relaxation keeps
the point group of its start.

A molecule on the Kohn-Sham route takes the point group into the sweeps of the grid with the one
switch of the crystal route, `Mandacaru(symmetry=True)` (the default; `symmetry=False` runs the whole
grid, and every number of that run is unchanged; an explicit `scf_options={"symmetrize": ...}` is
honored). On this basis the switch projects nothing: a state that breaks the group, a hybrid
functional with a range-separated shift and a shifted restart sweep the whole grid. The group is the point group of the geometry, cut down to the operations the grid keeps:
an operation stays only if it permutes the atoms of one element, charge and integration level, maps
each atom's Lebedev set and radial nodes onto those of its image, keeps the partition weights, and
turns the orbitals at a point into the orbitals at its image through the real-harmonic rotation of
each shell and the permutation of the atoms (all checked on the grid; a molecule off the Cartesian
axes keeps a subgroup, never a wrong group). The grid points fall into orbits and a wedge holds one
point of each: the density, its gradient and kinetic density, the exchange-correlation point
functional and the matrices of the Hartree and exchange-correlation potentials are evaluated on the
wedge (water, `C2v`: 15111 of 55266 points) and completed by the group sum
`V = sum_g D(g) V_wedge D(g)^T` with the wedge weights divided by each point's stabilizer order. A
density matrix that is not invariant under the group is swept over the whole grid, so a run is never
less exact than without the group. For an antiferromagnetic pair (`D d_up D^T = d_down`, a stretched
homonuclear dimer with opposite start moments) the operations that exchange the atoms are spin
flips: the channels are exchanged through them and the wedge of the whole group serves both (H2
stretched, `D2h`: 2166 of 14744 points, matrices equal to the whole-grid ones to 1e-14). The Hartree
multipole solve (its adjoint too: the moments of the wedge are completed by the Wigner rotation of the
real harmonics) runs on the wedge, and so does the exact exchange of a hybrid: its pair matrix is the group sum of the pair matrix of the wedge (pair classes: `P_g M_w P_g^T` with the orbital representation `V_g` on the pair index; water `PBE0`, `DZP`: 9.3 s to 3.4 s for the pair matrix, equal to 3e-15). The group
matrices act block-wise (one `(2l+1)^2` block per shell mapped to the image atom's shell), and the
forces of a collinear state sweep the wedge too (the Hellmann-Feynman term stays a full sum). A
molecule off the Cartesian axes keeps its whole group when the grid's angular rules are turned into
the frame of that group (`atom_centered::frame::symmetric_frame`, the `oriented_grid` key that
`symmetry=True` sets): water turned about an arbitrary axis then has the wedge of order 4 and the
energy of the aligned molecule. The classification of
the operations of a magnetic molecule is
`atom_centered::groups::magnetic_operations`: unitary when `det(S) S m_a` is the moment of the image
atom, antiunitary (time reversal times the operation) when it is minus that moment, spin flip for a
collinear state without spin-orbit that reverses every moment; a ferromagnetic dimer along `z` with
spin-orbit is the magnetic group `D_inf h` with four unitary and four antiunitary operations, and
the spinor lift `su2` squares a half turn to `-1` (the double group).

The spinor (spin-orbit and noncollinear) molecule uses them too, with `scf_options={"symmetrize":
True}`: the four Pauli channels `n, m_x, m_y, m_z` of the state are checked against every operation
of the grid's group (the magnetization is an axial vector, `m -> s det(S) S m`, with `s = +1` for a
unitary operation and `s = -1` for an antiunitary one, time reversal times the operation), and the
exchange-correlation sweep runs on the wedge with `V_c = sum_g sum_c' A_g[c][c'] D(g) W_c' D(g)^T`.
A nonmagnetic spin-orbit molecule has every operation unitary (time reversal is the extra element of
the Kramers pairing); a noncollinear moment keeps the operations that fit it, the others being
antiunitary or broken, and a state that fits no sign sweeps the whole grid. The analytic forces sweep
the wedge too (orbit weights) and are averaged over the group; the gradient gate also checks the
imaginary parts the spin-orbit term reads. HBr and Br2 with the spin-orbit term (`DZP`, PBE,
level 1, 2 threads, a loaded machine): the SCF takes 13.7 s to 4.1 s (HBr) and 25.5 s to 4.6 s
(Br2), the energies agree to 1e-10 Hartree and the forces to 1e-8. The eigensolve of the `2m x 2m`
Fock matrix is 1 % of an iteration at these sizes (the grid sweeps were the lever), and it is block
diagonalized all the same: the unitary operations of the group act on the orthonormal spinor orbitals
as `su2 (x) D`, up to three commuting ones are diagonalized together and split the matrix into the
blocks of the double-group irreps (Br2: four blocks of 39), and where time reversal holds one block of
each Kramers pair is solved and its partner is its time-reversed image (equal levels). The blocks are
checked against the Fock matrix (residual 1e-9) and the whole solve is the fallback. Br2 `DZP`
energies agree to 1e-10 Hartree; a krypton crystal (`2x2x2`, scalar spin-orbit) splits into blocks of
8 to 11 with four Kramers partners and the same energy. A magnetized molecule keeps the
operations of its magnetic group, so the energy depends on the moment direction through the spin-orbit
term only (HBr+, moment along the bond against across it) and the grouped run equals the plain one.

A crystal run uses the space group of the structure (`Mandacaru(symmetry=True)`, the default; the
Rust engine's `Options::symmetry`). The group is the set of lattice operations (rotation and
translation, non-symmorphic ones included) that map every atom onto an atom of the same species,
charge, basis and grid level to within a tolerance
(`Options::symmetry_tolerance`, 1e-6 Bohr), keep the k list invariant (a point goes to a point of the list or to its time-reversed
partner, with its weight) and map the angular rule onto itself (the Lebedev sets are symmetric under
the cubic group in the crystal axes, so a threefold axis off the cube diagonal or a hexagonal cell
keeps a subgroup, which is still exact). The integration grid is then built invariant: the radial
times angular rule of the lowest atom of each orbit is made invariant under its site symmetry and
the other atoms of the orbit carry its images (their positions are replaced by the exact images, a
change below the tolerance), so every operation permutes the points and keeps their weights. The
density and its gradient are averaged over the operations by that permutation, and the Hartree
potential and its adjoint are evaluated at one point of each orbit and copied along it (the adjoint
sums over the irreducible points and unfolds exactly over the group with the real-harmonic rotation
and the translation phase), which cuts the electrostatics of an iteration by about the number of
operations. A spin-polarized state is the symmetric one (the group of the operations that keep the
start moments, so the group of an antiferromagnetic start is the subgroup that keeps them, and
`symmetry=False` gives the broken-symmetry state). The operations that reverse every start moment
(the magnetic space group of a collinear antiferromagnet: the half-cell translation of a chain, the
exchange of the two atoms of a stretched dimer) make the grid invariant and relate the two spin
channels of a fixed zero moment: only the up blocks are diagonalized and their Fock matrices
built, and the down coefficients, Fock matrices and densities follow from the up ones by the
unitary of the operation (the Wigner matrix of its rotation and the Bloch phase of the lattice
vector that carries each atom to its partner; time reversal where the image of $k$ is $-k$). The
energy, forces and levels equal the plain run's (an antiferromagnetic hydrogen chain, 1x1x4 mesh:
energy equal to $10^{-14}$ Ha, forces to $10^{-13}$, 1.2 s against 5.9 s for the plain run; the
`spin_flip_operations` field of the output counts them).

The spinor (spin-orbit and noncollinear) crystal is built in Rust (`Solid::solve_spinor`,
`periodic/solid/spinor.rs`; reached by `periodic::Options::spinor`) and through `Mandacaru`:
`method="dft"` with `basis={"name": "NAO-AE", "relativity": "scalar", "spin_orbit": True}` or with
one moment vector per atom (`atoms.set_initial_magnetic_moments` with an `(n, 3)` array) on a periodic
cell. Its analytic forces and stress (`periodic/spinor_gradient.rs`) differentiate the spinor
functional at fixed coefficients: the $2\times2$ potential $v_0+\sum_c v_c\sigma_c$ and flux of the
four-component functional per band, the kinetic term with the scalar-relativistic kernel, the
spin-orbit density $\sum_c\mathrm{Im}[\psi^\dagger\sigma_c(\mathbf G\times\nabla\psi)_c]$ with
$\mathbf G=\nabla K=k^2\nabla V/4c^2$ differentiated through the orbitals (value, gradient and
Hessian of every lattice image), the motion of the points and weights, and $\mathbf G$ and $k$ themselves
(gradient and Hessian of each free-atom potential image), then the group average. Without spin-orbit
the forces and stress equal the restricted crystal's (to $10^{-7}$; LDA at Gamma, PBE on a 2x1x1 mesh,
r2SCAN at Gamma); a finite-difference diagnostic of the HBr cell (LDA, Gamma, step 0.01 Bohr) is in
the lane log. It solves the $2m\times2m$ Bloch Fock matrix at every k-point, one electron per spinor band,
with the four-component density $(n, m_x, m_y, m_z)$ and its gradients at the points, the
noncollinear LDA/GGA point functional, the charge-only lattice Hartree potential, and the ZORA
spin-orbit operator $\sum_c\sigma_c\otimes(-iA_c(\mathbf k))$ with $A_c(\mathbf k)_{ab}=\int
\chi^*_a(\nabla K\times\nabla\chi_b)_c$ over the Bloch sums and the free-atom potential of every
lattice image. Checked: without spin-orbit and moment it is the restricted crystal to $10^{-10}$ Ha
(LDA at Gamma, PBE on a 2x1x1 mesh); a hydrogen atom in a cell with the moment started along $z$,
along $x$ and tilted converges to one energy equal to the collinear free-moment one; the
spin-orbit lowering of an HBr cell is $-3.091$ mHa against $-3.103$ mHa for the molecule.
The double group: a crystal built with the space group and no start moment (`symmetry=True`) solves
only the irreducible k-points, averages the scalar density over the operations (time reversal
makes the magnetization zero) and evaluates the Hartree potential on the irreducible points; the
spin rotation of each operation (the lift to $SU(2)$, squaring a half turn to $-1$) acts through
the invariant Fock matrix, so the spinor levels at $\Gamma$ of a cubic krypton crystal come out as
the doubly degenerate $j=\tfrac12$ and the fourfold $j=\tfrac32$ levels of the double group of the
cube (splitting 22.9 mHa), the energy equals the plain one to $10^{-10}$ Ha, and the 48 operations
cut the SCF from 25.1 s to 5.45 s (2 threads, `DZP`, PBE, 2x2x2 mesh, load about 8). A magnetic
state (`Solid::with_magnetic_symmetry`, start moment vectors) keeps the lattice operations that
carry the moments onto themselves as axial vectors ($\mathbf m'=\det(S)\,S\,\mathbf m$, unitary) or
onto their reverse (antiunitary, the operation times time reversal); the grid is invariant under
both, the k-stars use all of them (an antiunitary one maps k to -S k), the scalar density and the electrostatics average over them, and the magnetization
and its gradient tensor are averaged with the axial rotation (a ferromagnetic hydrogen chain along
$[110]$ and an antiferromagnetic one along $y$: eight unitary operations, energy equal to the plain
run to $6\times10^{-8}$ Ha, 4.3 s against 1.8 s). An antiunitary operation (an operation times time reversal that carries the moments onto their
reverse) maps $k$ to $-S k$, so the k-stars of a magnetic crystal merge more points with it: the
antiferromagnetic hydrogen chain on a 1x1x3 mesh keeps 8 unitary and 8 antiunitary operations, the
energy equals the plain run to $4\times10^{-8}$ Ha, 8.7 s against 4.9 s. A magnetized spinor state keeps the whole
mesh (time reversal pairs $k$ and $-k$ only without a noncollinear magnetization, and with spin-orbit coupling
$E(k)\neq E(-k)$ there): the plain run has three k-points on that chain, the group two, and the float32 run keeps the
same two. LDA, GGA and meta-GGA (r2SCAN, on the four Pauli
kinetic densities), the hybrids (`pbe0`, `hse06`, one k-point: the exact exchange of spinor bands
with the spin-summed pair densities) and the nonlocal rVV10 term run on the spinor crystal with
analytic forces and stress equal to the restricted ones. Embedding and the quantum models run on the
plain grid with every point, as before. The energy
differs from the plain grid's by the grid's own symmetry error, which the same molecule turned by a
quarter turn measures
(`a_symmetric_h2_crystal_has_the_energy_of_the_full_mesh_to_the_grid_floor`).

The k mesh is reduced the same way: the points of the list that the operations (and time reversal)
map onto each other form a star, only one point of each star is solved (its Bloch sums are built
at the grid points for those alone, which is also what holds the memory of a dense mesh), and its
weight is that of the whole star. The density of the other points is not summed: the average of
the density over the group by the point permutation completes it. The levels the run reports
(`get_eigenvalues`, `get_k_point_weights`, `kpoints_fractional`, `weights`) are those of the whole
list, each point of a star carrying its representative's levels (degenerate levels of the copies
are in the gauge of the representative; sums over a degenerate set agree with a full-mesh run);
`ibz_kpoints_fractional` and `ibz_weights` hold the irreducible points and the weights of their
stars. The Mulliken charges and spin populations of the representatives are completed by the
permutation of the atoms. The forces and the stress are summed over the irreducible points and
completed by the group: the force on the image of an atom is the rotated force on the atom and
the stress tensor is averaged as `sum_g S_g sigma S_g^T / |G|`. When every k-point is its own star
(Gamma, or points the group fixes) and no degenerate level is filled in part, the derivative sweep
visits only one point of each orbit of grid points, weighted by the size of the orbit (the
electrostatic fields, the virial and the sweep over the basis images alike); otherwise it visits
every grid point with the irreducible k-points. The rVV10 pair sum keeps every point. The run is
covered by `the_irreducible_k_zone_unfolds_to_the_full_mesh_levels`,
`the_forces_and_stress_of_a_symmetric_k_mesh_crystal_are_those_of_the_full_mesh` and
`the_stress_of_diamond_silicon_is_isotropic_and_its_forces_vanish`.

A hybrid crystal (`pbe0`, `hse06`) uses the
space group in the solve too, collinear or spinor. The following is its form at one k-point (a k mesh is
described below). The exact exchange is built on the pair classes of the
group: the pair densities of the occupied bands with the atomic functions, and their Hartree potentials, are
formed at the irreducible points of the grid only, and the operator is completed over the group,
$K=\sum_g U_g K_w U_g^\dagger$ with $U_g$ the lift of the operation on the Bloch sums (an operation of a
magnetic group that carries time reversal enters as $U_g(i\sigma_y)\mathcal K$ with the conjugated wedge sum).
The density, its fields and the Hartree map then run on the group as in a semilocal run. A block whose
occupied space does not keep the group (a partly filled degenerate shell that breaks it) takes the whole grid,
so a run is never less exact than without the group. Measured with two threads on an H$_2$ crystal in a cubic
cell (16 operations, `DZP`, `pbe0`): the solve 25.3 s to 1.9 s, equal to $4\times10^{-14}$ Ha; the
forces and stress, where the pair-density virial of the exchange stress is summed over the irreducible points
as well, 7.9 s to 0.8 s; a magnetized H$_2^+$ crystal (8 unitary and 8 antiunitary operations) with forces and
stress 17.6 s to 1.6 s with $3\times10^{-16}$ Ha and $3.5\times10^{-15}$ Ha/Bohr between the runs. The spinor
forces and stress of a magnetic group sweep the irreducible points with the antiunitary operations too (HBr$^+$
with spin-orbit, LDA: 19.1 s to 6.7 s). A finite difference of the energy in the strain of a tilted dimer
(two operations) gives the stress of the group run to $2\times10^{-7}$ Ha/Bohr$^3$ (`pbe0`) and
$6\times10^{-6}$ Ha/Bohr$^3$ (`hse06`). The semilocal sweeps of a Gamma-point solve (band values,
density, gradient and kinetic densities, the exchange-correlation fields and the matrix products of the Fock build)
run on the irreducible points too, for a state that keeps the group (the same invariance check as the exchange): the
matrices are completed as $\sum_g U_g F_w U_g^\dagger$ and the fields are carried to the orbits of the points by the
operations. On the 16-operation H$_2$ crystal the `pbe` solve takes 2.3 s plain and 0.5 s on the group (equal to
$10^{-13}$ Ha; `r2scan` and a spin-polarized state to $10^{-14}$ Ha). A state that breaks the group, a spin flip, a `+U`
shell or a nonlocal functional sweeps the whole grid. A k mesh and a spinor crystal sweep on the little group of each
k-point: the operations that keep the point (modulo a reciprocal vector: $S k = k + G$, and for the antiunitary operations of a magnetic
group, time reversal times the operation, $-S k = k + G$ at Gamma and at the zone boundary alike) leave that block's density matrix invariant when the state keeps the group, so the bands, density, gradient and
kinetic densities of the block run on the points irreducible under its little group, are carried to the orbits (a scalar
copied, the gradient rotated, the magnetization and its gradient rotated as axial vectors, reversed by time reversal), and its
matrix is completed as $\sum_g U_g F_w U_g^\dagger$ with the lift of the operation on the Bloch sums at that k-point
(spinors: the spin rotation times the orbital lift, the conjugate for an antiunitary operation). A k-point in general
position has the identity as little group and sweeps the whole grid; a block whose density matrix does not keep the
little group sweeps the whole grid too. The averaged density, its Hartree potential and the fields stay on the group as
before. Measured with two threads: `pbe` `DZP` on the H$_2$ crystal on a $2\times2\times2$ mesh (16 operations) 3.1 s to
0.8 s, equal to $4\times10^{-16}$ Ha (`r2scan` and a spin-polarized state $2\times10^{-15}$, $4\times10^{-15}$ Ha; forces
and stress of the mesh run $2\times10^{-15}$ Ha/Bohr and $10^{-16}$ Ha/Bohr$^3$ from the plain ones); an HBr crystal
by the spinor solution with spin-orbit on a $2\times2\times1$ mesh (8 operations) 27.9 s to 13.2 s, equal to
$2\times10^{-10}$ Ha at the default tolerance; an HBr$^+$ crystal magnetized along $z$ (4 unitary and 4 antiunitary
operations at Gamma) 11.5 s to 5.4 s, equal to $2\times10^{-10}$ Ha. The float32 routes of both follow the float32 plain
run (a float32 value is set per type: the operation tables, the Wigner and spin-rotation matrices and the k-point phases of
the lifts are built from the 64-bit geometry input and rounded to float32 once; no float64 enters a float32 product or sum).
The antiunitary operations of a magnetic group keep a k-point away from Gamma too when $-S k = k + G$ (the
zone boundary): the block is invariant under the operation times time reversal, whose lift on the coefficients is the
spin rotation times the conjugated orbital lift (the Bloch phase of $S k$ conjugated by the reversal) times $i\sigma_y$.
An H$_2^+$ crystal with spin-orbit and a moment along $z$ on a $2\times1\times1$ mesh (4 unitary and 4 antiunitary operations
at both k-points) gives the plain energy, forces and stress to $8\times10^{-16}$ Ha, $5\times10^{-14}$ Ha/Bohr and
$10^{-15}$ Ha/Bohr$^3$ in 1.4 to 2.5 s against 8.7 s. On a k mesh the exchange-correlation fields are evaluated at the
irreducible points of the space group (the averaged density is invariant) and carried to the orbits. The forces and stress
of a mesh run (collinear and spinor) sweep the grid in groups of blocks: the whole-density terms (the explicit nuclear and
Hartree fields, the energy density, the partition weights of the density) on the irreducible points of the space group with
the density of the bands, and the terms of the bands of each little group (blocks with equal little groups share a sweep, so
the basis-function derivatives at a point are computed once) on the points irreducible under it with their own orbit weights;
a block without an active little group sweeps the whole grid, and the group average completes every sum. Measured with two
threads (SZ H$_2$ crystal, $2\times2\times2$ mesh, 16 operations, forces and stress): 5.4 to 6.8 s plain, 4.6 to 4.95 s with the
solve on the little groups only, 1.9 to 2.2 s now, $10^{-15}$ Ha/Bohr and $10^{-16}$ Ha/Bohr$^3$ from the plain ones. A float32
$3\times2\times1$ mesh (8 operations, all four irreducible k-points keep their little group) takes 1.85 s plain and 0.66 s on the
groups for the solve, $5\times10^{-6}$ Ha apart. A spin-orbit hybrid on the magnetic group (LiH$^+$, `pbe0`, a moment along
$z$, 4 unitary and 4 antiunitary operations) takes 21 s for energy, forces and stress where the plain run takes 73 s: the plain
run exceeds the test limit, so the test checks the physics of the group run (the compressed bond is pushed apart with equal and
opposite forces, no force across the bond, the tetragonal stress) and the force of the hydrogen along the bond agrees with
the finite difference of the energy (0.06392499 against 0.06392549 Ha/Bohr, central difference of 0.01 Bohr).
For a spin-orbit molecule that holds its occupations by maximum
overlap (the blocked open-shell run), a start from the density of an excited hole reaches the plain run's state
(`the_maximum_overlap_hold_of_the_blocked_run_does_not_lock_an_excited_hole`, HBr$^+$, HCl$^+$ and the 3d metal hydride cation CuH$^+$).

**Hybrids on a k mesh: the exchange summed over the mesh.** A hybrid crystal on an $n_1\times n_2\times n_3$ mesh
is solved on the mesh itself, with no supercell, for the energy, the forces and the stress, collinear and spinor
(spin-orbit and magnetic states included), shifted meshes included (`atom_centered/periodic/exact_k.rs`). The
orbitals are solved at the irreducible points of the space, double or magnetic group; the exchange operator of each
such $k$ is a sum over every point $k'$ of the whole mesh, whose orbitals are the images of the irreducible ones
under the group (unitary, or antiunitary with the conjugation), and the little group of $k$ (time reversal included)
reduces that sum to one representative of each of its orbits of $k'$. The pair density
$\overline{\psi_{k'}}\varphi_k$ carries the Bloch phase of $q=k-k'$, its potential comes from the Bloch-wave Ewald
solver, and the isolated-hole constant is that of the mesh's Born-von Karman supercell. The densities of one $q$
have their maps, fields and strain derivative formed together. The mesh run reports the moment, the charges and the
Mulliken spins of one cell, and keeps its converged state (`crystal_state`), so the forces or stress asked after the
energy are one gradient sweep, not another SCF.

It equals the run without a group to roundoff and the folded supercell to the difference of the two integration
grids (one cell against the supercell). SZ H$_2$, `pbe0`, $2\times1\times1$ mesh, integration level 0, two threads,
machine loaded (`atom_centered_periodic_kpairs.rs`): against the run without a group $10^{-14}$ Ha,
$4\times10^{-16}$ Ha/Bohr and $4\times10^{-16}$ Ha/Bohr$^3$; against the folded supercell $2.4\times10^{-6}$ Ha,
$1.9\times10^{-6}$ Ha/Bohr and $8\times10^{-8}$ Ha/Bohr$^3$; float32 against float64 $4\times10^{-6}$ Ha,
$10^{-7}$ Ha/Bohr and $4\times10^{-7}$ Ha/Bohr$^3$. Energy times, mesh against folded: closed shell 4.5 s against
10.1 s, spin-polarized 4.5 s against 19.3 s, spinor 5.9 s against 40.5 s, `hse06` 7.0 s against 14.7 s;
$3\times1\times1$ closed shell 6.7 s against 31.1 s (energy) and 22.7 s against 90 s (forces and stress).
The group itself saves little on these meshes, where few points of the mesh are equivalent.

Without smearing the bands of a hybrid mesh are filled lowest first over all its k-points, as the supercell
at Gamma fills them (a semilocal mesh fills the lowest bands of each k-point, which differs for a metal). A
half-filled hydrogen cell on $2\times1\times1$ is the folded supercell to $10^{-12}$ Ha.

The same loop serves a hybrid with `hubbard_u` (against the run without a group $0$ Ha, $3\times10^{-16}$
Ha/Bohr; finite differences of the energy $1.5\times10^{-6}$ Ha/Bohr, stress below $10^{-8}$ Ha/Bohr$^3$; against
the folded supercell $2.4\times10^{-6}$ Ha), a double hybrid (its second-order correlation summed over the
momentum-conserving pairs: $9\times10^{-15}$ Ha against the run without a group, $2.4\times10^{-6}$ Ha against the
folded supercell), a chain or a layer (the truncated kernel; a truncated cell has no group, and the mesh equals
the folded supercell to $3\times10^{-13}$ Ha on a chain and $8\times10^{-14}$ Ha on a layer of helium) and the real
time (the current is the folded supercell's to $10^{-12}$ of the atomic unit, a spinor's the collinear one to
$10^{-18}$).

The excitations of a hybrid on a Gamma-centered mesh have the roots of every momentum of the mesh: the SCF runs
on the mesh, and its orbitals, written as the Gamma orbitals of the supercell the mesh folds into, go to the
response of that supercell, which needs no SCF of its own (helium on $3\times1\times1$: 12 s against 47 s for the
folded route, under load, roots equal to $10^{-6}$ Ha). A shifted mesh folds into the supercell at its
zone-boundary point and has the roots of every momentum too.

A map of a wave vector with $q = -q$ (every wave vector of a mesh direction of two points) is real and runs over
half of the reciprocal vectors, and the forces and the strain derivative of the exchange come from one pass over
the images. On a chain (H$_2$, `pbe0`, $1\times1\times2$, four threads) the mesh takes 24.6 s against 32.9 s folded
for the energy and 72 s against 83 s for the forces and stress; on a layer (hydrogen dimers, energy) 25 s against
54 s (all under load).

With a density fit, the cases the fit on the mesh does not cover still fold the mesh into its supercell, as does an
explicit request (`fold_mesh` of the engine). The pair densities of the folded run are those of the mesh, and the
space group of the supercell holds the lattice translations of the cell as operations. A folded run needs a
Gamma-centered mesh.

A spin-orbit hybrid with a heavy nucleus and antiunitary operations
(`the_heavy_atom_spin_orbit_hybrid_forces_and_stress_on_the_magnetic_group_are_the_plain_ones`, a chlorine
nucleus stripped to its two 1s electrons in a 3.2 Bohr cube, `pbe0`, scalar-relativistic spin-orbit term, moment
along $z$, 8 unitary and 8 antiunitary operations) runs the plain comparison in the time limit: energy, forces and
stress 38.5 s plain, 3.7 s on the magnetic group, $10^{-13}$ Ha, $4\times10^{-16}$ Ha/Bohr and $2\times10^{-14}$ Ha/Bohr$^3$
apart. It is the scaled-down form of the bromine cation case (plain 520 s, group 64 s, $3\times10^{-11}$ Ha); a lone
nucleus feels no force, so the force of the group run is checked to vanish there and the LiH$^+$ finite difference
above stands for a nonzero force. A 2s$^2$2p hole (Cl$^{12+}$, five electrons,
`a_2p_ion_with_spin_orbit_solves_its_hybrid_on_the_magnetic_group_and_differs_from_the_spin_free_run`) puts a p
electron, which has a spin-orbit splitting that the 1s$^2$ ion lacks, on the magnetic group (8 unitary and 8
antiunitary operations, energy only, 31.7 s; its plain run is far over the limit). Its relativistic energy differs
from the spin-free one by 2.35 Ha, which is mostly the scalar relativistic terms of the core: the test shows that the
spin-orbit route runs on a p shell with the group, not an isolated spin-orbit energy.

**Forces under the groups with three-component moments.** A start moment may have all three components
nonzero: the magnetic group keeps each operation that carries every moment vector onto itself as an axial vector
(unitary) or onto its reverse (antiunitary), and the k mesh is reduced by those operations. The tests of
`atom_centered_symmetry_forces` compare energy, forces and stress on the group and without it (2 threads, float64,
machine loaded):

| System | Group | k-points | Plain, grouped | Differences (Ha, Ha/Bohr, Ha/Bohr$^3$) |
|---|---|---|---|---|
| hydrogen iodide, spin-orbit, LDA | double group | - | 2.3 s, 1.1 s (SCF and forces) | $6\times10^{-11}$, $10^{-11}$, - |
| H$_2$ crystal, spin-orbit, PBE, 3x3x1 | 16 operations | 3 of 5 | 5.2 s, 2.1 s | $5\times10^{-14}$, $4\times10^{-14}$, $3\times10^{-15}$ |
| H$_2^+$, moment along [111], 2x2x2 | 6 unitary, 6 antiunitary | 4 of 8 | 5.5 s, 2.1 s | $3\times10^{-15}$, $3\times10^{-15}$, $4\times10^{-17}$ |
| H$_2^+$, moment along (1,1,2), 2x2x1 | 2 unitary, 2 antiunitary | 3 of 4 | 15 s, 4.3 s | $6\times10^{-16}$, $2\times10^{-15}$, $8\times10^{-17}$ |

A central difference of the energy (step 0.005 Bohr) agreed with the analytic forces to $7.9\times10^{-6}$
(hydrogen iodide), $1.4\times10^{-6}$, $3\times10^{-7}$ and $1.6\times10^{-6}$ Ha/Bohr. The spinor crystal SCF
accepts a converged density only when its band energy is that of the filling of its own Fock matrix (within
$10^{-3}$ Ha): an extrapolated Fock matrix could otherwise leave an electron in a higher band, 0.47 Ha above the
ground state for the (1,1,2) start without the group.

The crystal route of the calculator solves the derivatives with the energy: once forces or stress were asked of a
calculator (an optimizer or a molecular dynamics step asks forces first), each solve of it carries them, so the
energy, the forces and the stress come from one SCF per geometry, not one SCF for the energy and one more for each
derivative (an H$_2$ crystal on a $2\times2\times2$ mesh, `DZP`: forces then energy 3.9 s to 3.0 s, a moved geometry
energy then forces 4.7 s to 3.0 s; the SCF of a call is about 1 s of it, the derivatives the rest).

### Optical response of a crystal (`get_excitations`, `get_dielectric_function`, `get_real_time`)

An insulating `NAO-AE` crystal answers the three response requests at `q = 0`, on the same
state the energy came from (the request re-solves it with the options of the run).

- `get_excitations(num_states, approximation="tda" | "casida", spin="singlet" | "triplet",
  kernel="adiabatic" | "hartree" | "independent")` solves the vertical transitions `(k, i -> a)` of
  the whole k mesh. The matrices are built on the engine's own grid: the Hartree kernel is the
  Ewald-mapped pair density with its macroscopic `G = 0` term dropped (the transverse response),
  the exchange-correlation kernel is the point Hessian of the functional (LDA, GGA and
  meta-GGA, with the pair gradient and kinetic-density fields), and `pbe0`, `b3lyp`,
  Hartree-Fock and `hse06` add the exact-exchange pair terms (on a k mesh with a hybrid the
  response is that of the Gamma supercell the mesh folds into, from the orbitals of the mesh SCF,
  with the roots of every momentum of the mesh). A k point merged with its
  time-reversed partner counts twice. Roots carry the transition moment, the oscillator
  strength, the participation and the dominant `(k, i, a)`.
- `get_dielectric_function(energies, damping)` is the Lorentzian-broadened sum over the roots of the
  full (`casida`) response, `eps(w) = 1 + (8 pi / V) sum |T|^2 / (w0 (w0^2 - w^2))`, with the static
  tensor and the oscillator-strength sum `sum 2 |T|^2 / w0`.
- `get_real_time(duration, time_step, direction, strength)` propagates the Bloch orbitals of the
  whole (unreduced) k mesh after a step of the vector potential in the velocity gauge
  (`H(k) + A e.p + A^2 S / 2`), with the enforced time-reversal-symmetric propagator on the
  engine's own Fock build (the exact exchange of a hybrid is the Gamma pair operator, free of cost
  in the step). The current is `j = -(1/V) sum w f <p + A>`; `corrected_au` removes the static
  deficit `A (N - N_dia) / V` of the finite basis. `kernel`, `kick`, `gauge` and `propagator`
  other than the defaults raise by name.

With `symmetry=True` (the default) the response is solved on the irreducible k-points of the space, double or
magnetic group of the run, collinear and spinor. A point of the whole mesh is `k' = (-1)^tau S_g k` with `k` irreducible
(`tau`: time reversal, or the antiunitary operation of a magnetic group), and its bands are the images of those at `k`, so
the pair densities, the momentum elements and, above all, the Hartree and exchange-correlation responses of the columns
are permutations of the grid points (with the rotation of the gradient and magnetization components): only the
irreducible transitions are solved. The matrices are diagonalized in the irreducible representations of the whole group
of unitary operations, non-Abelian ones included (the transitions carry a linear representation of the point group at
`q = 0`, the phases of the little groups cancel between the two bands of a pair), forming only the rows of one point of
each orbit; one row of a representation of dimension `d` gives its `d`-fold roots (a conjugate pair of complex
representations is solved as one block); the `+U` and exact-exchange terms are included. Excitation energies agree with the whole-mesh
route to about 1e-10 Ha and the dielectric function to 1e-10 relative (`atom_centered_periodic_response_symmetry.rs`; the
states are converged to 1e-12, since a root follows the SCF residual to first order). Measured with a helium atom in a
tetragonal cell on a 3x3x3 mesh (81 transitions, Hartree kernel, 14 blocks against 6): 18.6 s against 3.8 s. When a
degenerate level is cut by `bands`, the group is dropped to the identity (every row is formed). Two limits of comparing such
runs: a free magnetized atom has a rotation root of zero energy whose oscillator strength over its energy cubed is
round-off, and the gradient-functional kernel of a fully polarized atom scatters by up to 5e-5 Ha between two SCF states.
`get_real_time` propagates the irreducible points of the little group of the field (the unitary operations that keep
its direction), averaging the density and the current over it; it equals the whole mesh to roundoff. A spinor molecule,
with a fractional-occupation reference too, applies the response operator by double-group irrep
(`irrep_blocking` says so); for LiH (Casida) this takes 2.8 s against 5.9 s. The search starts in every irrep, so no
partner of a multiplet is skipped; if it fails inside the blocks, the whole operator is solved and the reason reported.

What a user gets (H2 along z in a 6 Bohr cell, LDA, `basis={"size": "DZP"}`): the Casida singlet roots
are 16.53 eV and 20.20 eV (16.36 and 19.64 eV with `onset=4`); `integration_level` 0 against 1 moves
them by 8 to 18 meV, and the cell is basis-limited (the first root moves 1.7 eV between the two
confinements). The cell converges to the molecule: in a 14 Bohr cell the roots lie 9, 24 and 53 meV
from the molecule route (13.05, 18.09 and 26.18 eV against 13.06, 18.11 and 26.23 eV).

What the regression tests measure (the test basis, which the Python options do not reach: DZP with a
6 Bohr confinement wall, `onset=4`, `valence_tail` and `tail_norm` off; H2 along z in a 6 Bohr cell,
LDA): the Casida singlet roots are
18.11 eV (dark) and 20.23 eV (bright, f = 0.325); the Tamm-Dancoff pair is 18.38 and 20.46 eV; the
adiabatic triplet is 13.81 eV with zero strength; the Hartree kernel moves the singlet from
15.33 to 20.77 eV and leaves the triplet at the orbital gap; the oscillator-strength sum of the
full response equals that of the independent particles to 1e-15 for every kernel (the
transverse/longitudinal bookkeeping of the sum rule; a DZP basis holds 59 % of the electron count,
the bound-state fraction, and TZ2P the same). In a 14 Bohr cell the sum along the axis is
2.0058 of 2 electrons. The roots of the same cell without periodic images (the molecule route)
agree to 2.5 mHa. The real-time spectrum peaks at 20.14 eV against the Casida 20.23 eV (300 steps
of 0.1, 30 atomic units; the norm error stays below 1e-13). A chain on a 3 point mesh has its
roots among those of the 3-cell supercell at Gamma. `precision="float32"` follows `float64` to
6e-6 Ha in the roots (a float32 propagation holds the norm to 2e-5).

The result views (`Root`, `Response`, `RealTime`, and the tensor, f-sum and `epsilon` built from
them) hold 64-bit numbers also under `precision="float32"`: they are the Python float and NumPy
interface, filled from the float32 solve at the boundary; the roots, moments and current are
computed in float32.

A `hubbard_u` crystal has its shells in the kernel of `get_excitations` and `get_dielectric_function` (`kernel="adiabatic"`;
the Hartree and independent kernels carry only the shifted orbital energies of the ground state). The energy is quadratic
in the Loewdin shell occupations, so the kernel is the constant linear map of the occupation change of each shell to its
potential change (the same map as the molecule's): a transition `(k, i -> a)` changes the real occupation matrix of a
shell by `X Sigma + X* conj(Sigma)` with `Sigma = sym(g_a g_i^+)`, `g` the shell projection `Q^T S_k^(1/2) C` of the
bands, and `A`, `B` gain `(1/N) <conj(Sigma_e)| L Sigma_f>` and `(1/N) <conj(Sigma_e)| L conj(Sigma_f)>`. The restricted
singlet and triplet roots with `+U` are the spin-conserving roots of the unrestricted response with `+U` to 1e-6 Ha
(`a_hubbard_shell_enters_the_kernel_the_same_way_in_both_spin_treatments`, 12.6 s), and `U = 4 eV` on the H 1s of the
H2 cell moves the adiabatic triplet root from 0.6285 to 0.5550 Ha. Against the molecule route (H2, `size="SZP"`, LDA,
`U = 4 eV` on the H 1s, Tamm-Dancoff, eV): the triplet roots are 11.887 and 21.535 for the molecule and 11.890 and 21.537
for the 14 Bohr cell (2.7 and 1.7 meV), the singlet roots 16.810 and 26.005 against 16.718 and 25.929 (the bright
roots carry the finite-size macroscopic field, 92 and 76 meV at this cell, as without `+U`). `get_real_time` of a `+U`
crystal propagates with the shell potential in the step (below).

A spinor crystal (`spin_orbit=True` in the basis, `ghf`, or moment vectors) answers `get_excitations`,
`get_dielectric_function` and `get_real_time` on its two-component bands (one electron per spinor band, no `spin=`
class: `spin='singlet'` or `'triplet'` raises `ValueError`). The transitions `(k, i -> a)` are those of the spinor
bands; the pair density of a transition is the four Pauli components `P_c = psi_i^+ sigma_c psi_a` (charge and the three
components of the magnetization, each with its gradient for a gradient functional). The Hartree change is that of the
charge component; the semilocal change is the exact derivative of the noncollinear potential and fluxes of the SCF, the
`16 x 16` Jacobian of the point function's partials formed once per grid point from its Hessians (`kernel="adiabatic"`:
LDA, gradient functionals and meta-GGA, whose kinetic densities make it `20 x 20`; the rVV10 pair term responds on the
charge density and its gradient, and a `+U` crystal's shells on the Hermitian parts of each transition's occupation
change); the exact exchange of `pbe0`, `b3lyp`, Hartree-Fock and `hse06` at
Gamma is the same pair-potential contraction as the collinear one with the spin-summed spinor pair densities
`psi_p^+ psi_q`. The spin-orbit operator enters through the reference bands and levels only (the kernel does not
depend on it). A k point merged with its time-reversed partner counts twice, the partner carrying the pair fields
`s_c conj(P_c)` with `s = (+, -, -, -)` (the charge is even, the magnetization odd) and the momentum element
`-conj(p_ia)`; a magnetized state keeps the whole mesh. The optical matrix elements are those of the momentum
`-i grad` (the velocity of the spin-orbit term is not added), and so is the current of the real-time step, where the
vector potential enters every spin block alike. Regression tests (H2 in a 6 Bohr cell, `relativity="none"`, Casida):
the spinor roots are the collinear singlet root and the triplet root three times to 1e-6 Ha for LDA and PBE (the
gradient functional goes through the flux fields of the sixteen-field kernel), for `hse06`, and for a 3-point chain
with merged partners and with the whole mesh; the independent transitions of a spin-orbit crystal come in Kramers pairs
to 1e-7 Ha; the real-time current of a spinor crystal without spin-orbit equals the collinear one to 1e-6 of its
size, and with spin-orbit its spectrum peaks at the pole of the linear response (0.03 Ha window); `precision="float32"`
follows `float64` to 2e-4 Ha. The image tables of the Hartree map in real time (`ewald/images.rs`) now form the image
distances, directions and radial placement in the run's own precision (a `float32` run holds no `float64` geometry
there; `float64` arithmetic is unchanged).

The hybrid crystal response against the molecule (H2, `basis={"size": "SZP"}`, Tamm-Dancoff, first two distinct roots in
eV; the molecule route has no periodic images and the cell converges to it as the isolated-hole term of the exact
exchange and the images fade): `pbe0` molecule 17.739 and 26.743; crystal L = 8 Bohr 15.356 and 20.101, L = 12 17.638 and
26.653, L = 16 17.684 and 26.700 (the differences from the molecule, 102 and 90 meV at 12 Bohr and 56 and 43 meV at 16
Bohr, fall as 1/L^2). `hse06` molecule 17.751 and 26.762; crystal at 12 Bohr 17.642 and 26.667 (109 and 95 meV, the pbe0
finite-size difference again).

Real time costs two Fock builds per step (the predictor and the corrected matrix); a profile of the H2 cell (6 Bohr,
two threads) puts 0.56 s of each 0.58 s build in the Hartree map and its adjoint (the lattice sum over the images of every
atom inside the radial range at each grid point); the exponential of the step shares one eigenproblem between the predictor
and the first half step (two instead of three per block and step, bit-identical). The real-time step applies the Hartree map
through a cache of its geometry-only tables (`ewald/images.rs`): of the 33 images per grid point (403738 over the 12330
points of that cell) most lie inside the first radial node or beyond the last, and collapse to one number per point, atom
and `(l, m)` (their sum of `Y_lm` times the power of the distance ratio); an image between nodes keeps its harmonics and six
interpolation weights; the plane-wave tables of every point are kept too (the tables are built only if they fit 768 MB, else the
uncached map runs). The map and its adjoint read the tables instead of recomputing the harmonics, the radial placement and the
trigonometric factors; the self-consistent field never turns the cache on, so its arithmetic and every float64 SCF number
are untouched, and the step's results differ from the uncached map by the rounding of a changed summation order (the
currents of `the_real_time_spectrum_peaks_at_the_linear_response_pole` at steps 10 and 20 agree to all 16 printed digits,
-7.171864342207411e-6 and -5.286439027092549e-6). Measured on that test (H2, 6 Bohr, SZ, 20 steps, two threads, the same
machine load): 26.5 s without the cache, 9.95 s with it (41 Fock builds, 0.40 s saved on each of the 0.55 s the profile
gave); the vanishing-kick test (10 steps, 21 builds) 14.0 s to 4.8 s (0.44 s saved per build).

Two bookkeeping facts of the crystal response, derived here from the definitions (not from the code).

*The `k` / `-k` doubling.* The SCF keeps one point of each time-reversed pair `{k, -k}` with weight 2 (the Hamiltonian
is real in the atomic basis at `-k`: `H(-k) = conj(H(k))`, `S(-k) = conj(S(k))`), so the eigenvectors are
`C(-k) = conj(C(k))` with equal levels. The response space is the transitions of the whole mesh, so the point stands for
two blocks. A transition `(-k, i -> a)` has the pair density `conj(psi^-k_i) psi^-k_a = conj(conj(psi^k_i) psi^k_a)`,
the complex conjugate of the one at `k` (the code's `flip`, the sign of the imaginary part of the pair fields), and the
momentum matrix element `<i| -i grad |a>` of conjugated orbitals is `-conj(p_ia)` (the operator is imaginary, so
conjugating the orbitals conjugates it and flips its sign). The pair kernels are real functionals of the density, so the
coupling of a transition at `k` to one at `-k` is the `A` / `B` element with one conjugated factor; the energies are
equal, so every root of the half mesh appears together with its partner and the matrices are built on the
doubled space, which is why a mesh whose points are all merged reproduces the roots of the Gamma supercell it folds
into (`a_k_mesh_of_a_chain_has_its_roots_among_those_of_the_supercell_at_gamma`).

*The diamagnetic deficit.* The velocity-gauge current of the kicked cell is `j = -(1/V) (sum_k w f <p> + A N)`: the
second term is the exact `A^2 S / 2` term of the Hamiltonian (`dH/dA = p + A`). Gauge invariance requires that a
uniform static `A` produces no current in an insulator, that is
`N = sum_{k,i,a} 2 f w |p_ia|^2 / (e_a - e_i)`, the Thomas-Reiche-Kuhn sum rule, which follows from
`[x, [H, x]] = 1` and the completeness of the states. A finite basis is not complete, so the
paramagnetic sum `N_dia` falls below `N`, and the propagated current keeps the spurious static response
`-A (N - N_dia) / V`. `N_dia` is the same sum over the Kohn-Sham transitions of the ground state; it is also the
independent-particle `f_sum` of the response (`2 |T|^2 / w` summed, 59 % of `N` for DZP, 2.0058 of 2 in the 14 Bohr
cell), which the kernels redistribute among the roots without changing (the sum is invariant under the Hartree and
exchange-correlation kernels, to 1e-15 in the tests). `corrected_au` subtracts the deficit; `epsilon` is built from the
corrected current.

The real-time step with `+U` forms the shell occupations of the propagated bands, `n = sum_k w f g g^+` per spin with
`g` the Loewdin shell projection, complex Hermitian: the real part is what the SCF's Fock pass applies to every step,
and the imaginary (antisymmetric) part, the current through the shell, adds the potential difference `V(n) - V(Re n)`
of the same Dudarev or Liechtenstein evaluator (the real-harmonics bridge of the molecule's real time) to the
step's matrix. A shell of one function (`l = 0`) has no imaginary part. The spectrum of a cell with `U = 8 eV` on the
H 1s peaks at the pole of the `+U` response, and that pole is away from the plain one
(`the_real_time_spectrum_of_a_hubbard_cell_peaks_at_its_response_pole`).

`Mandacaru(excited_state={"root": 0, "spin": "singlet", "approximation": "tda"})` on a collinear crystal makes the
energy `E_0 + omega` and `get_forces()` and `get_stress()` those of that root (analytic: a periodic Z-vector with the
third-order kernel; Tamm-Dancoff or Casida, k meshes, spin-polarized states, LDA, GGA, meta-GGA, hybrids and `+U`).
The root is followed by index (`track="overlap"` raises), and a degenerate root raises. The run solves the state again
on every point of the mesh. With `symmetry=True` the rows of the response are formed on the irreducible k-points and
the matrices are carried to the whole mesh, and the derivative sweeps run on the operations that keep the densities of
the excited state; where the group reduces no point, the run is that of the whole mesh. An energy-only request forms the root alone; the gradient is formed when `get_forces()` or `get_stress()` asks for it. A collinear `rVV10` crystal has these forces and stress too.

A spinor crystal (`basis={"name": "NAO-AE", "relativity": "scalar", "spin_orbit": True}`, or noncollinear starting
moments) has them as well, in both forms and both precisions, with LDA, GGA, meta-GGA, rVV10, `+U` and the hybrids.
Its roots are counted over the two-component bands, so without coupling of note the collinear singlet comes after
the three triplets (`"root": 3`). The `spin` entry of the request is not used.

### Double-resonance Raman (`get_double_resonance_raman`)

`get_double_resonance_raman(laser_energies_ev, supercell, q_mesh, ...)` builds the phonons and the
electron-phonon coupling of a collinear `NAO-AE` crystal by central differences of the supercell, two SCF
runs for every atom of the cell and every Cartesian direction, and sums the first-order, defect and
two-phonon amplitudes over the dense mesh.

`displacement_directions` lists the Cartesian directions (`0`, `1`, `2`) the atoms are displaced along.
The default, `None`, is all three. With a list, the force constants and the coupling are built for motions
along those directions only: the modes of the other directions are not computed (they appear at zero
frequency and do not scatter), and the number of SCF runs falls in proportion. Use it when the modes of
interest move the atoms along known axes, such as the stretch of a chain.

```python
result = atoms.calc.get_double_resonance_raman(displacement_directions=[0])
```
