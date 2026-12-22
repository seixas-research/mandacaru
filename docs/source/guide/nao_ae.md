(nao-ae)=
# All-electron numerical atomic orbitals (NAO-AE)

`basis="NAO-AE"` selects an **all-electron numerical atomic orbital** basis:
every function is a numerically tabulated radial part times a spherical harmonic,
generated for each element by solving one-dimensional radial problems. Like every
other family it carries no tabulated basis-set data.

```python
from mandacaru import Mandacaru

Mandacaru(method="rhf", basis={"name": "NAO-AE", "tier": 1, "onset": 3.0})
```

The dictionary accepts `tier`, `onset`, `width`, `scale`, `extra`,
`linear_dependence_tol`, `tail_norm`, `valence_tail`, `points`, `r_max`, `integration_level` and
`relativity`, and nothing else. `onset` and `width` are in ångström; `points` and
`r_max` set the radial grid of the reference atom (a heavy element gets more
points automatically, so that the 1s core, of width $1/Z$, spans several steps).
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
`result.scaled_zora()` returns them (Hartree). Zinc, LDA, tier 0: the relativistic lowering of the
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
`grid_spacing` only sets the uniform grid on which orbitals and densities are
sampled for volumetric output.

The scheme follows Delley, J. Chem. Phys. 92, 508 (1990), Becke, J. Chem. Phys. 88,
2547 (1988), Stratmann, Scuseria and Frisch, Chem. Phys. Lett. 257, 213 (1996),
Treutler and Ahlrichs, J. Chem. Phys. 102, 346 (1995) and Havu et al., J. Comput.
Phys. 228, 8367 (2009).

## What "all-electron" means here

The **minimal basis is the atom itself**. A spherical, self-consistent LDA atom
provides the effective potential $v_\text{free}(r)$, and *every* occupied shell
$(n, l)$, core shells included, is re-solved as a bound state of the
basis-defining potential

```{math}
v_\text{basis}(r) = v_\text{free}(r) + v_\text{cut}(r).
```

Oxygen therefore brings its own 1s, 2s and 2p; nothing is pseudized and nothing
is frozen at the basis level.

## Localization by a smooth wall

Where the `NAO` family confines orbitals in a hard sphere, NAO-AE uses an
*exponential wall* that is exactly zero up to an **onset** $r_0$, rises
smoothly, and diverges at $r_0 + w$:

```{math}
v_\text{cut}(r) = s\,\frac{\exp\!\big[-w/(r - r_0)\big]}{(r_0 + w - r)^2},
\qquad r_0 < r < r_0 + w .
```

All derivatives vanish at the onset, so an orbital is untouched inside $r_0$ and
its tail is bent to zero over the width $w$ without a kink. Every function is
**strictly zero** beyond $r_0 + w$. The defaults are `onset=3.0` and `width=1.0`
Å; the cell must reach at least `onset + width` beyond every atom, or the
functions are truncated by the box rather than by the wall. `valence_tail=0.01` (the
default; 0 or `None` switches it off) moves the onset out, for an element whose outermost
free-atom shell is so diffuse that the onset would squeeze it, to the radius beyond which
that shell holds less than 1 % of its charge. This keeps the level shift of every valence
shell under 5 mHa; at 3.0 Å the 2s of lithium is lifted by 29 mHa and the bond of Li$_2$
is 0.07 Å too short. An element whose shells already fit inside the onset keeps it, so its
basis does not change.

## Tiers: hydrogen-like functions sized from the atom

Radial and angular flexibility come from **hydrogen-like functions**, bound
states of $-z/r + v_\text{cut}(r)$ whose effective charge $z$ sets their size.
The value is derived from the atom rather than tabulated: a hydrogen-like
$(n, l)$ state has mean radius

```{math}
\langle r \rangle = \frac{3n^2 - l(l+1)}{2z},
```

so $z$ is chosen to give the function a prescribed extent relative to the
valence shell's own $\langle r \rangle$. The functions are organized in tiers:

| `tier` | Added on top of the previous one |
| :--- | :--- |
| `0` | nothing: the all-electron minimal basis |
| `1` (default) | one **polarization** shell at $l_\max + 1$ (nodeless, as compact as the valence shell) and one **diffuse** function per valence channel (one more node than the valence shell, twice its extent) |
| `2` | a second polarization channel at $l_\max + 2$, a noded polarization function at $l_\max + 1$, and one **contracted** function per valence channel (0.6 of the valence extent) |

When an inner shell of higher angular momentum is valence (the 3d shell of a transition metal or
of a post-transition element), tier 1 also adds the polarization function of the **outermost**
shell: a p function (at the radius of the outer s shell) for Sc to Zn, Y to Cd and the elements
from lanthanum to mercury, a d function for Ga to Kr, In to Xe and Tl to Rn. Without it Br₂ was
0.09 Å too long at the PBE level (2.426 Å against 2.338 Å) and these metals had no valence p
function. Elements up to calcium, rubidium, strontium, cesium and barium are unchanged.

`extra=[(n, l, z), ...]` adds explicit hydrogen-like functions for full control.
Within each $l$ channel the functions are **Gram–Schmidt orthonormalized**
(minimal first, then the most compact tier functions), and a candidate whose norm
after projection falls below `linear_dependence_tol` (default `1e-4`) is dropped.
Tier functions are also shortened until at most `tail_norm` (default `1e-4`) of
their norm lies beyond the onset, so compact functions stay compact.

## What to expect

- The tier-0 functions are LDA atomic orbitals, which need not coincide with the
  analytic `HAO` minimal basis; tier 1 is the sensible default.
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
- Excitations, response and the observables that read grid fields (partial charges,
  volumetric fields) take the Fock matrices and the energies of the atom-centered
  SCF, so the reference is stationary, and read the density kernels on the uniform
  grid (`grid_spacing`) from the converged valence density. A hybrid's exact exchange
  in the response is the engine's own (the global hybrids and the short-range
  hybrid `hse06`). The first singlet of H₂ (LDA) is within 0.1 eV of the PAW-LCAO
  DZP value.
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

| Molecule | Tier 1 | Tier 2 | PBE reference (recalled) |
|---|---|---|---|
| H₂ | 0.7641 Å | 0.7502 Å | 0.7504 Å |
| H₂O | 0.9744 Å, 103.4° | 0.9696 Å, 103.9° | 0.969 Å, 104.2° |
| CO | 1.1475 Å | 1.1372 Å | 1.136 Å |
| NH₃ | 1.0294 Å, 104.8° | 1.021 Å, 106.1° | 1.022 Å, about 106° |
| CH₄ | 1.1053 Å | 1.0956 Å | 1.094 Å |

Tier 1 bonds are 0.005 to 0.015 Å long; tier 2 is within about 0.002 Å.

`examples/basis_nao/02_nao_ae_tiers_h2.py` runs H₂ over the tiers.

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
atom is the Loewdin-orthonormalized first radial function of the channel `l` on that atom (its `2l+1`
components), so the occupation matrix is the block of $S^{1/2} D S^{1/2}$ of those functions; the
projector `"raw"` and `"orthonormal"` coincide there. The correction enters the Fock matrix and
the energy of the atom-centered SCF at float64 and float32. The nuclear gradient of a `+U` run is
analytic (the overlap response of the Loewdin projector is the Frechet derivative of $S^{1/2}$),
closed shell or unrestricted, float64 and float32; a crystal raises at construction.
`calc.hubbard_response()` gives the linear-response $U$ of the shells of a molecule (shifts of the
shell potential, the finite difference of shifted SCFs, `float64` and `float32`; the analytic
coupled-perturbed route is not built for the all-electron shells and is not selected). Tests:
`atom_centered_hubbard.rs` (the on-site energy is positive and the `+U` minimum is not below the
plain one; the gradient of H2 and of the unrestricted H2+ follows its energy, the float32 gradient is
the float64 one; the response $U$ of water is positive and equal for its two hydrogens).

## Spinor (noncollinear) Kohn-Sham and spin-orbit on a molecule

`Mandacaru(method="dft", basis="NAO-AE", xc="lda"|"pbe")` on a molecule with one moment vector per
atom (`atoms.set_initial_magnetic_moments` with 3-vectors) solves the noncollinear Kohn-Sham problem
on the atom-centered grid. The state is one $2m \times 2m$ density; its charge $n$ and
magnetization $\mathbf m$ at the grid points come from the Pauli components of the Loewdin-frame
density, the Hartree potential of the charge is the multipole solver of the scalar engine, and
the exchange-correlation is the noncollinear gradient reduction at each point (exact for a
collinear state, smooth where $\mathbf m$ vanishes, no spin frame). It gives a scalar and three
vector potentials, whose matrices the engine's quadrature forms. A collinear moment reproduces the
unrestricted energy, and rotating the global spin axis leaves the energy unchanged
(`atom_centered_spinor.rs`). A meta-GGA, the nonlocal correlation and a hybrid raise by name; so do
the response and the grid fields of a spinor state.

The analytic forces of a spinor state (`get_forces()`) are the Hellmann-Feynman and orbital-motion
terms of the collinear gradient generalized from the two spins to the four Pauli channels: the
charge channel carries the kinetic, nuclear and Hartree terms, all four the exchange-correlation
potentials and fluxes, and the overlap term uses the spin-traced $W = \tfrac12(DF + FD)$ of the full
Fock matrix. The spin-orbit energy is differentiated through the orbitals (first and second
derivatives), the moving points and weights, and $\nabla K$ itself, which follows each atom's
free-atom potential through its Hessian. A collinear moment gives the unrestricted force, and the
spin-orbit part of the HBr force agrees with the difference of the energies to $10^{-8}$ Ha/Bohr
(`atom_centered_spinor.rs`); the remaining difference from the energy differences, $3\times10^{-5}$
Ha/Bohr on that Br molecule at the coarsest integration level, is the collinear route's own grid
error.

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

## Crystals

`Mandacaru(method="dft", basis="NAO-AE", kpts=(n, n, n))` on a periodic structure solves the
Kohn-Sham problem of the cell on the atom-centered grid. The atoms of one cell carry radial times
angular rules and the cell function of each atom is taken among the atoms of every lattice image,
so the cell functions of all images sum to one and a periodic function integrates over one cell
as the sum of the atoms' integrals over all space. The basis enters as Bloch sums of the numerical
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
The cost grows with the square of the points times the images in reach; with exact exchange it
raises by name. The range-separated hybrid `hse06` runs with the
short-range kernel `erfc(omega r) / r` in the same lattice map (the Gaussian model carries
`1 - exp(-G^2 / 4 omega^2)`, the remainders the radial erf kernel of the molecular route, and the
`G = 0` term `pi Q / (omega^2 V)` stays because the kernel is integrable); it needs no isolated-hole
term, but its images matter while `omega L` is small (`omega = 0.11`): H2 in a 8 and 12 bohr cell
is 93 and 11 mHa from the molecule. A hybrid on a k mesh is
folded into the `n1 x n2 x n3` supercell at Gamma (the pair densities at the mesh wave vectors are
those of the supercell): the energy is the supercell energy per cell, the forces are those of the first
copy of each atom, and the cost grows with the cell count.

Checks: the cell functions integrate the cell volume with an error that falls with
`integration_level` (9.5e-3, 2.8e-3, 2.2e-6 at levels 0, 1, 2); H2 alone in a 14 Bohr cell has the
energy of the molecule to 3e-5 Ha (LDA) and a hydrogen atom the atomic energy to 4e-5 Ha (spin
polarized); the energy scan of silicon (level 0, 2x2x2 k-points) has its minimum at 10.64 Bohr with
tier 1 and 10.55 Bohr with tier 2 (experiment 10.26 Bohr); at tier 2 (the largest), integration level 1 and 3x3x3 k-points it is 10.33 Bohr. The forces of a crystal are analytic: the basis images moving (value, gradient and Hessian of each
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

`embedding={"active_atoms": [...], "xc": ..., "threshold": ...}` with a quantum method embeds the
active atoms (every copy of them in the folded supercell) in the Kohn-Sham crystal at Gamma: the
occupied orbitals of the restricted closed-shell solution are localized (Pipek-Mezey, Lowdin
populations), those with the threshold weight on the active atoms form the active density, the
Huzinaga projector and the embedding potential `F[gamma_A + gamma_B] - F[gamma_A]` come from the Fock
matrices of the self-consistent loop, and the model of `h + v_emb + P_B` with the lattice-summed
two-body integrals goes to the solver. With every atom active the model is that of the Kohn-Sham
orbitals; with the Hartree-Fock functional as environment the determinant of the embedded model has
the Hartree-Fock energy of the whole crystal (an exact identity, tested). Spin-polarized references,
SPADE, Wannier localization, `frozen`, `active_orbitals` and `buffer` raise by name.

What a crystal does not build raises `NotImplementedError` naming the option, and no option is
ignored: `vdw`, `exxdiv_treatment` (the isolated-hole term of a hybrid is the Madelung constant, fixed),
`hubbard_u` (a molecule takes it), `solvent`, `electric_field`, `n_electrons`, `save_state`/`load_state`,
`save_crystal`/`load_crystal`, `save_hamiltonian`/`load_hamiltonian`, `checkpoint`/`resume`, an
`eigensolver` or `kinetic` other than the defaults, a `periodic_scf_options` key besides
`tolerance`, `max_iterations`, `smearing` and `width_ha`, a smearing other than Fermi-Dirac,
`active_space` with `method="dft"`, `ghf`, initial moments on a quantum method, and a boundary
periodic along some axes only (a slab or chain needs the 1D/2D Coulomb truncation). The default
smearing is Fermi-Dirac at 0.1 eV, as for the other crystals (a hybrid fills whole bands unless a
width is given). `kpts` follows the Monkhorst-Pack rule (`gamma=False`, the default, shifts an even
axis by half a spacing; a hybrid or a quantum method needs `gamma=True`, which folds into the
supercell). A quantum method on a mesh reports the energy per cell. `method="rhf"` and `"uhf"` run on
a crystal as the exact-exchange functional `hf`. An antiferromagnetic start (initial moments of both
signs) biases the first iterations of the two spin channels toward each atom's own spin; the total
moment stays the sum of the starts. `project_translation=True` removes the mean force. The forces of `vqe` and `adapt-vqe` on a crystal are analytic (the folded supercell's force, averaged
over its copies): the densities of the state are relaxed for the response of the Hartree-Fock orbitals and
differentiated with the periodic atom-centered terms (the one-body part, the Hartree pass of every Coulomb
form, the overlap term and the Ewald repulsion); the relaxed densities of the Hartree-Fock determinant give
the force of the Hartree-Fock crystal to 1e-15 Ha/Bohr (tested). A state that mixes exactly degenerate
orbitals is refused by name. The stress of a quantum method on a crystal needs the strain derivative of the variational energy and raises by name.
`get_eigenvalues`, `get_k_point_weights`, `get_ibz_k_points`, `get_fermi_level`, `get_number_of_bands` and `get_number_of_spins` read the Kohn-Sham levels at the k-points of the SCF (so the ASE density of states works); `result.partial_charges()` (the default, which ASE `get_charges()` reads) returns Mulliken charges (nuclear charge minus the gross populations of the atom's basis functions, summed over k-points and spins) and `partial_charges("becke")` the electrons in each atom's cell of Becke's partition with its atomic-size adjustment (each atom's size is the radius at which its free local-density atom's density falls to 0.03 electrons per cubic Bohr, solved natively, so the boundary of a polar bond moves toward the smaller atom: HF has H positive and F negative under both methods); other charge methods are not built. `atoms.get_magnetic_moments()` returns the Mulliken spin populations (up minus down gross electrons of each atom's basis functions, summing to the total moment); volumetric fields of a crystal are not built. `periodic_scf_options={"free_moment": True}` runs the collinear spin-polarized solution with free spin populations (one Fermi level for both spin channels; nonzero initial moments only bias the start; needs a smearing width) and `magnetic_moment` reports the self-consistent total. `calc.band_structure(path=...)` runs one non-self-consistent pass at the path points over the converged Hartree and exchange-correlation fields (`nao_ae_crystal(..., path_kpoints=...)` returns `bands_hartree`), so a path through the SCF k-points reproduces the SCF levels; a hybrid functional raises (its exact exchange has no point field). The levels of a converged state are those of the Fock matrix of its density.
`atoms.calc.result.volumetric_field("density")` and `("spin_density")` sample the density of a `NAO-AE` crystal on a regular grid of its cell (`grid=(n1, n2, n3)`, default a step of about 0.2 Bohr) by summing the Bloch orbitals of the converged state over the lattice images at the grid points; the field's `integral` is the electron count (the moment for the spin density), and `write("rho.cube")` takes the existing cube and xsf writers (tested: 2.000 electrons to 2e-3 on a 28^3 grid, and the moment of a triplet cell). `get_magnetic_moments()` returns the Mulliken spin populations per atom (up minus down gross populations, summed over the k-points; they add up to the total moment), and `calc.band_structure(path=..., npoints=...)` solves the levels along a path in one non-self-consistent pass over the converged potential (a hybrid functional raises by name).

`calc.symmetry_constraint()` works on a `NAO-AE` structure, whose forces are analytic: a relaxation keeps
the point group of its start.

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
start moments; start moments that differ inside an orbit run on the full set of points and
`symmetry=False` gives the broken-symmetry state). Hybrid functionals, embedding and the quantum
models run on the plain grid with every point, as before. The energy differs from the plain grid's
by the grid's own symmetry error, which the same molecule turned by a quarter turn measures
(`a_symmetric_h2_crystal_has_the_energy_of_the_full_mesh_to_the_grid_floor`).
The sum over the k mesh and the forces and stress still run over every k point
and every grid point (the irreducible k zone and the irreducible-point derivative sweep are not
built).
