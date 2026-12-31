(dft)=
# Kohn–Sham density functional theory

The Rust molecular solver computes spin densities, the Hartree convolution, the
exchange–correlation energy and potentials, and the generalized Kohn–Sham matrix.
Python supplies geometry values, the ASE interface and unit conversion. Select it
with `method="dft"` and a functional `xc`; scripts are in `examples/dft/`.

## Molecular calculation

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, .74]], cell=[5, 5, 5])
atoms.center()
atoms.calc = Mandacaru(method="dft", xc="r2scan", basis="NAO", grid_spacing=.35,
                       parallelization={"threads": 2},
                       resources={"memory_limit_bytes": 512 * 1024**2})
energy = atoms.get_potential_energy()   # eV, including nuclear repulsion
atoms.calc.close()
```

The functional is chosen by `xc` and defaults to `"lda"`. The calculation is
restricted unless the electron counts differ or you pass `spin=True`
(`unrestricted=True`); the spin state follows the initial magnetic moments, as in
[Open-shell systems](open_shell.md). Converge both the basis and the grid before
interpreting energy differences: a generated basis of one size is not a claim of
basis-set completeness. `scf_options` passes `max_iterations` (300),
`tolerance` (`1e-9`), `diis` (`True`) and `guesses` (3) to the SCF. A
molecule needs a nonzero cell (or an explicit `grid`) on every basis: a zero cell
raises `ValueError` ("molecular integration requires a nondegenerate cell or an
explicit grid").

(dft-degenerate-shell)=
### Occupations: Fermi-Dirac with one Fermi level per spin

A molecular Kohn–Sham run fills each spin channel with Fermi-Dirac occupations,
one Fermi level per spin. The width is set by `smearing=`, which a molecule takes
in Fermi-Dirac form only (another scheme raises `NotImplementedError`). The
default is 1e-4 Ha (2.7 meV). A gapped molecule is unaffected: with a gap above
about 80 widths (0.008 Ha), every occupation is exactly 0 or 1.

The occupations matter when the frontier shell is degenerate or nearly so. There
are two cases:

- **An exactly degenerate shell** is shared equally among its members, whatever the
  width. Spin-restricted O2 is the standard case: its π* pair holds one electron of
  each spin in each member, which keeps the axial symmetry of the bond. The OH
  radical on its axis is another: its single β π electron is split half and half.
- **A nearly degenerate shell**, for example OH with its hydrogen off the bond axis
  or an O2 bond tilted by 0.02 Angstrom, has no integer state that is aufbau. The
  doubly occupied member rises above the empty one. Its Fermi-Dirac occupations
  instead bring the two levels together, near one electron each for tilted O2.

```python
from ase.build import molecule
o2 = molecule("O2"); o2.center(vacuum=2.5)
o2.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3,
                    basis={"name": "PAW-LCAO", "size": "SZ"})
o2.get_potential_energy()             # the spin-restricted ensemble
o2.calc.get_occupation_numbers()      # [2, 2, 2, 2, 2, 1, 1, 0]
o2.get_potential_energy(force_consistent=True)   # the Mermin free energy
```

With PAW-LCAO SZ and LDA, this state lies 0.778 eV above Hund's triplet. The
crystal route finds the same 0.778 eV independently. Filling one π* member
instead breaks the symmetry and lands at least 0.52 eV higher.

**Energies.** `get_potential_energy()` is the Kohn–Sham energy of the fractional
state. For discrete levels this is its zero-temperature estimate: it is
second-order in the width, because the energy is stationary in the occupations
there. Tilted O2 gives the same energy, to 1e-6 eV, at widths of 3e-3, 1e-3 and
1e-4 Ha. `get_potential_energy(force_consistent=True)` is the Mermin free energy
`E - width S`.

**Forces.** The analytic forces are the derivative of the free energy, each
orbital weighted by its occupation, the screened-hybrid exchange included.

**Convergence.** A narrow width can stall the SCF, because the occupations of a
stiff frontier respond to its splitting as one over the width. The SCF then
starts at 3e-3 Ha and narrows the width in steps of three, each step started from
the last (Rabuck and Scuseria, J. Chem. Phys. 110, 695 (1999)).

**What raises.** An active space needs integer occupations, and so does the
all-electron analytic force. On a fractional state both raise
`NotImplementedError`; set the spin state explicitly with initial magnetic moments
or `unrestricted=True`. A spin-orbit (spinor) molecule has integer occupations unless `smearing=` asks for
Fermi-Dirac ones (the only smearing a spinor molecule takes, and not from a noncollinear start:
both others raise `NotImplementedError`); a method other than `dft` refuses the option. The run log's `[SCF SUMMARY]` says how
the state is occupied ([run log](../reference/run_log.md)).

With a PAW-LCAO basis the molecular Kohn–Sham solver runs `lda`, `pbe`, `r2scan`
and the screened hybrid `hse06` ([Screened hybrid](#dft-screened-hybrid)) and reads
the dataset set of its functional ([PAW-LCAO bases](pseudopotentials.md)). Gradient-dependent molecular
functionals currently require an orthorhombic isolated grid. Nonlocal field
convolution itself supports skew periodic cells, but that does not enable the
complete advanced-functional SCF path.

(dft-functionals)=
## Canonical functionals

Only the exact names below are accepted; alternative spellings and aliases are
rejected.

| Name | Native molecular contribution |
| --- | --- |
| `lda` | Slater exchange and continuous Perdew–Zunger correlation |
| `pbe` | PBE exchange and correlation, with the Perdew–Wang uniform-gas reference |
| `rpbe` | Revised PBE (Hammer–Hansen–Nørskov) exchange with PBE correlation |
| `pbesol` | PBEsol solid-state exchange and correlation |
| `r2scan` | Spin-resolved r²SCAN exchange and correlation with kinetic-density response |
| `pbe0` | Global hybrid (25% exact exchange, 75% PBE exchange, PBE correlation) |
| `hse06` | Exchange-hole semilocal contribution and 25% screened exact exchange, with screening 0.11 Bohr⁻¹ |
| `b3lyp` | Three-parameter hybrid (20% exact exchange, Becke88, VWN/LYP correlation) |
| `b2plyp`, `pbe0-dh`, `hse06-dh` | Double-hybrid functionals combining hybrid SCF with PT2 correlation |
| `pbe+rvv10` | PBE plus native rVV10 nonlocal correlation, with b = 6.3 |
| `r2scan+rvv10` | r²SCAN plus native rVV10 nonlocal correlation, with b = 11.95 |

Dispersion corrections are also available via `vdw="ts"`, `"mbd"`, and `"mbd-nl"`. On `float64`
`NAO` runs, SCF defaults to the superposition-of-atomic-potentials initial guess
(`initial_guess="sap"`), Resta preconditioning (`preconditioner="resta"`, alongside `"kerker"`,
`"thomas-fermi"`, `"herbst-levitt"`, and `"herbst-levitt-hybrid"`) on semilocal crystals,
Gygi–Baldereschi exact-exchange divergence treatment (`exxdiv_treatment="gygi-baldereschi"`) on
3D periodic hybrids, and automatic promotion from direct diagonalization to sparse `"pexsi"` on
large $\Gamma$-point smeared supercells ($m \ge 1000$).

The point kernels compute an energy per volume and its seven partials with
respect to the two spin densities, three density-gradient contractions and two
kinetic-energy densities. The molecular solver forms these fields from its
current density matrices on every SCF evaluation.

(dft-noncollinear)=
### Noncollinear exchange-correlation of a spinor molecule

A spinor Kohn–Sham state (a spin-orbit dataset or noncollinear initial moments,
[open shells](open_shell.md)) carries the charge and three magnetization components, and
the functional above is a function of two spin densities. For a molecule, `lda`, `pbe`,
`pbe+rvv10` and `hse06` (its semilocal short-range part on the grid and in the PAW
spheres) take the collinear point function through one smooth completion: it is built
from polynomial invariants of the charge, the magnetization and their gradients,
evaluated as a two-branch mixture of the collinear function, a smoothed form of the variables of Scalmani and Frisch (*J. Chem. Theory
Comput.* **8**, 2193 (2012),
[doi:10.1021/ct300441z](https://doi.org/10.1021/ct300441z)). It contains no
$|m|$, magnetization direction or sign, so a node of the magnetization is a regular
point, and it chooses no global spin axis: fragments with different moment directions are
each described correctly, and a global spin rotation changes the energy by roundoff
(about 1e-15 Ha). It is exact in the collinear limit: a collinear state embedded in the
spinor model has the unrestricted energy to 1.4e-13 Ha (HSE06) and 5.7e-14 Ha (PBE) and
the unrestricted force to 1.2e-13 Ha/Bohr. The same function serves the grid, the spheres
and the response kernel, so the kernel is the derivative of the potential it follows.
The gold-beryllium dimer with spin-orbit coupling has an analytic HSE06 force within
2.8e-7 eV/Å of its fixed-density finite difference.

The price is time: the closed-shell HSE06 spinor SCF of a small molecule takes about 5 to 6
times as long as it did before this formulation, and the spin-orbit gold-beryllium cell about
the same time.
A magnetic spinor crystal takes the same formulation for LDA, PBE, PBE+rVV10 and HSE06, on
the grid and in the hybrid's spheres; a collinear crystal state has the spin-polarized energy
and potentials to round-off. `r2scan` (and `r2scan+rvv10`), molecular and crystal, takes its
extension to the kinetic densities: the spin kinetic density pairs with the magnetization and
the gradient split through the same smooth mixture, so it too has no spin frame or axis, and a
collinear state has the unrestricted energy and potentials to round-off. The spinor response
(excitations) of `r2scan` is not available.

### Meta-GGA response

For each spin channel,

$$
\tau_\sigma(\mathbf r)=\frac12\sum_{ab}D^\sigma_{ab}
\nabla\phi_a(\mathbf r)\cdot\nabla\phi_b(\mathbf r),
$$

and the matrix includes the corresponding kinetic-density potential

$$
V^\tau_{ab}=\frac12\int v_\tau(\mathbf r)
\nabla\phi_a(\mathbf r)\cdot\nabla\phi_b(\mathbf r)\,d\mathbf r.
$$

A fixed or guessed tau would define a different calculation. Native r²SCAN uses
differentiated orbital samples consistently in its energy, matrix and stationary
gradient. The discretized iso-orbital indicator has a smooth floor below zero to
keep noisy density tails bounded, and points below the grid density threshold are
excluded from the meta-GGA contribution.

The density gradient differs between the two routes, but the one-orbital identity
holds on both:

- **Molecular route.** The gradient comes from the orbitals by the product rule,
  with the same derivatives as τ. A one-orbital density then has τ_W = τ exactly,
  and the iso-orbital indicator is zero.
- **Crystal route.** The gradient is the spectral derivative of the sampled
  density. This keeps the identity to 1e-5 of τ for H₂ in a box at a 0.4 Bohr
  grid. The r²SCAN energy then lies 8e-6 Ha from that of the same orbitals on a
  twice finer grid, and 2e-7 Ha at 0.29 Bohr.

For water at the default crystal grid, the two gradients give energies 3e-4 Ha
apart. Neither is consistently closer to the finer-grid value of the same state,
and the difference shrinks with the grid. The crystal's analytic r²SCAN forces
and stress are those of its own energy.

(dft-screened-hybrid)=
### Screened hybrid

HSE06 needs two matching pieces: the semilocal short-range exchange subtraction
and the screened exact-exchange operator. The Rust implementation integrates the
exchange hole with erfc screening and differentiates that quadrature. The
molecular solver builds screened Cholesky factors, contracts them into the
exchange matrix, and includes the same operator in the stationary gradient.
Evaluating a semilocal point alone is not a hybrid SCF calculation. With a
PAW-LCAO basis, the hybrid carries the PAW terms of the exchange: the screened
pair densities include the compensation charges, and each atom's sphere adds its
one-center screened exchange, the frozen short-range semilocal term that the exact
exchange replaces, and the constant of that term (once per atom). The grid evaluates the
short-range functional on the smooth valence density plus the smooth core of the
dataset's nonlinear core correction, so each sphere takes that whole smooth side off and
restores the all-electron valence density: grid and spheres together subtract the
short-range exchange of the valence electrons only, the part the exact exchange replaces,
and no per-atom energy offset from the smooth core is left. In an open-shell
molecule the spheres' semilocal short-range exchange follows the two spin densities
rather than their sum; closed-shell results are unchanged by that term. A periodic
crystal carries the same terms in the self-consistent iterations, the bands and the
Wannier frames, plus the same spin-scaling remainder when it is unrestricted; a
hybrid crystal without its spheres raises at construction (see
[Periodic calculations](#dft-periodic)).

The hybrid energies are not yet validated against the all-electron reference, and
the open items are measured, not closed. For H₂O the PAW HSE06 minus PBE energy is
+13.5 mHa (9 Å box, DZP, grid spacing 0.3 Å), against +20.98 mHa for the
all-electron valence-only value. The deficit grows with the number of $p$ states of
the heavy atom, and it has parts that are known: the grid resolution of the hard
smooth $p$ pair densities, the one-center correction of the hole-model exchange
(which the spheres do not carry), and the first-order linearization of the frozen
term. A crystal HSE06 energy and gap are reported by the code but not pinned
against a literature value: the exact exchange over the listed $k$-points (below) limits
a hybrid crystal to small $k$ meshes, and on them the two divergence treatments differ by more than
1 eV in the total energy of a two-atom silicon cell. A molecule in a periodic box at
the $\Gamma$ point reproduces the molecular HSE06 for H and H₂ once the box is large
enough, but not for water, which stays about 1 mHa apart; that difference is not yet
explained ([open items](#not-yet-available)).

### Nonlocal correlation

rVV10 uses logarithmic interpolation in a local inverse-length variable, cardinal
cubic splines and FFT convolution; the reciprocal-space kernel is analytic and
tabulated on a uniform wave-number mesh. The energy and the density and gradient
partials use the same kernel, so the potential differentiates the discrete
energy. An isolated calculation zero-pads each dimension before convolution;
a periodic one convolves on the cell, with reciprocal aliases averaged over the
grid's lattice operations.

## Forces

All-electron molecular gradients are analytic and stationary: nuclear and
external-potential terms, basis response, overlap response and the functional's
generalized Kohn–Sham action, with no displaced SCF. They are checked against
finite differences of fixed-grid total energies for the four advanced
functionals (`r2scan`, `hse06` and the two rVV10 pairings), including the hybrid
exchange and nonlocal terms. Their use, the PAW-LCAO force
scheme and the grid requirements are in [Forces](forces_relaxation.md), which
owns them; for geometry work use a PAW-LCAO basis.

## Excited states

After a converged molecular `dft` run with `xc="lda"`, `"pbe"`, `"r2scan"` or `"hse06"`, with or
without `hubbard_u`,
`calc.get_excitations(num_states, approximation="tda"|"casida", spin=None|"singlet"|"triplet")`
solves the adiabatic linear-response (TD-DFT) equations for the lowest excitations, with
oscillator strengths, transition dipoles and natural transition orbitals. An open shell
(unrestricted Kohn-Sham) gives the spin-conserving excitations of both spins, with `<S^2>`
of each root, and leaves `spin` unset. A spinor reference (a spin-orbit dataset or
noncollinear initial moments) has its own two-component response with `lda` and `pbe`, and
with `hse06` at a Kramers-unpolarized reference (a closed shell); `method="ghf"` gives the
two-component Hartree–Fock roots. The
rVV10 pairings raise, and so does a spinor reference with `r2scan`, or with `hse06` at a
magnetized reference. An insulating
`lda` or `pbe` crystal, closed shell, spin-polarized or spinor (with or without spin-orbit
coupling), solves the Bethe-Salpeter equation instead, in the Tamm-Dancoff form or, with
`approximation="casida"`, in the coupling form. `excited_state=` makes the
energy and the forces of the calculation those of one root, and `calc.get_real_time(...)` propagates
the orbitals in time after a kick ([Real-time TD-DFT of molecules](real_time.md)). The guide
[Excited states of molecules](excited_states.md) owns the method, the limits of an adiabatic
kernel in a confined basis and the refusals.

(dft-periodic)=
## Periodic calculations

A periodic structure (`pbc=True` on the atoms) runs the periodic engine: `lda`,
`pbe`, `r2scan`, `pbe+rvv10`, `r2scan+rvv10`, and `hse06`, collinear spin, `kpts` meshes,
`smearing` for metals, and spectral observables (`band_structure()`, `dos()`,
`pdos()`, `get_fermi_level()` on the calculator; `dos` and `pdos` take
`integration="tetrahedron"` for the linear tetrahedron method on a full Gamma-centered mesh,
which diagonalizes the whole mesh unless `irreducible=True` asks for one point per star of the
operations the setup kept (a crystal that is neither a hybrid nor a spinor, with `symmetry=True`);
on the tetrahedron routes the shell weights of degenerate bands are shared equally, and the
default Gaussian `pdos` keeps them as the eigensolver returns them; see [the crystal guide](bloch.md)). Screened hybrid calculations
(`xc="hse06"`) evaluate the non-singular reciprocal screened exchange operator across the
Brillouin zone in Rust (self-consistent crystal SCF, band structures, DOS/PDOS, and
two-component spinor calculations with spin-orbit coupling). The exact exchange sums over
the listed $k$-points and rotates the states of each listed point to the rest of its star, so
the setup reduces a hybrid crystal's mesh by the space-group operations that keep it only when
they reduce it beyond time reversal. Otherwise a crystal without initial magnetic moments has
its mesh halved by time reversal alone, with or without spin-orbit coupling: each listed point
stands for itself and $-k$, whose states the exchange builds from those at $k$ (their complex
conjugates, or the Kramers partners of a spinor). With `symmetry=False` the mesh of a crystal
with initial magnetic moments is never halved by time reversal (`symmetry="time_reversal"` halves
a collinear one anyway: it keeps no operation but pairs `k` with `-k`, which is exact for a scalar
collinear Hamiltonian); with `symmetry=True` a collinear
crystal's mesh is reduced by the operations that keep every atom's moment together with time
reversal, and by the operations that map each atom onto one of the opposite moment with the up
and down channels exchanged (an antiferromagnet keeps twice the operations where they list fewer
points of the mesh; DFT+U, a meta-GGA, an rVV10 correlation and a hybrid keep the first set only
and the run log says so), and a spinor crystal's by its
magnetic group (next sentence). A spinor crystal with initial magnetic moments (a
magnetic, non-time-reversal crystal) runs, with a semilocal functional or a hybrid, on the
whole mesh or on the mesh reduced by its magnetic group: the space-group operations that keep
every atom's moment and the anti-unitary ones (an operation times time reversal) that reverse
it; with `symmetry=False` it keeps the whole mesh. The `kmesh_symmetry` line of the run log's
`[SYMMETRY]` block says which of these the setup did, as an outcome and not as the request
([the run log](#run-log-symmetry)). The crystal
setup (PAW geometry and dataset assembly) is built in Rust. Forces and stress of crystals are computed via `atoms.get_forces()` and
`atoms.get_stress()` as analytic Rust gradients of the converged Kohn–Sham state: forces for LDA,
PBE, r2SCAN, rVV10 and HSE06, unpolarized, spin-polarized and with spin-orbit coupling, and stress
for the same functionals (for a hybrid the analytic force and stress carry the one-center
screened and compensation terms; the rVV10 stress adds the strain derivative of the nonlocal
kernel's wave numbers to the semilocal terms). The forces and stress of a DFT+U crystal are analytic too,
with a spin-orbit dataset, or with an `hse06` hybrid that is collinear (unpolarized, spin-polarized or antiferromagnetic) on the
whole mesh, its time-reversal half or a mesh the space group reduces ([DFT+U on a hybrid crystal](#dft-u-hybrid-crystals));
a spinor hybrid crystal with `hubbard_u` raises `NotImplementedError` naming the cause.

(dft-irrep-blocks)=
**Diagonalization by irrep.** A crystal that kept symmetry operations (`symmetry=True`)
diagonalizes its Bloch Hamiltonian, at every k-point whose little group is larger than the
identity, one irrep of that little group at a time. The little group holds the operations that
keep that point up to a reciprocal vector and keep every atom's moment, so the operations that
exchange the two spin channels never enter a channel's blocks. A scalar crystal does this by
default and there is no option; a spin-orbit crystal already did, with the irreps of its double
group. Each block holds the states of one irrep, so the eigenproblem of size $n$ becomes several
smaller ones, and the saving is the count of block sizes: $\sum_i n_i^3$ against $n^3$ (no wall
time was measured, and the transformation into the blocks costs about $n^3$ again). Silicon with
LDA on a $2\times2\times2$ Gamma mesh has 56, 32 and 80 of 512 at $\Gamma$, L and X; hcp neon has
438 of 3072 summed over its six points; a spin-orbit silicon cell has 160 of 4096 at $\Gamma$ and
a single block of 16 at X (nothing saved there). Against the whole diagonalization (both with the
direct eigensolver) the free energy agrees to $9\times10^{-16}$ Ha for LDA and PBE silicon, to
$1.8\times10^{-15}$ Ha for a distorted silicon cell (whose forces and stress are equal to the last
bit), exactly for neon and to $3.5\times10^{-13}$ Ha for an antiferromagnetic hydrogen plaquette.

A point is diagonalized whole when:

- the crystal kept no operation (`symmetry=False`), or the little group of the point is the
  identity, as at a general k-point;
- the little group has more than 96 operations (a non-primitive cell lists its pure
  translations among them);
- the crystal is a hybrid (`xc="hse06"`), whose points are always solved whole;
- the operations do not map the Bloch basis onto itself, or an irrep projector fails its checks
  (both to $10^{-8}$);
- the Hamiltonian at the point couples the blocks by more than $10^{-11}$ Ha at that solve, which
  is checked every iteration: an operator that does not carry the group (DFT+U, a meta-GGA
  potential) is caught by this check. LDA, PBE and the antiferromagnet with the exchange of the
  spin channels were shown blocked; DFT+U, meta-GGA and rVV10 crystals are protected by the
  check and were not shown blocked.

The run log does not say which points were blocked or why one was not. A blocked point is
diagonalized densely whatever `eigensolver` says ([the options reference](#options-reference)).
Time reversal, which pairs irreps of $k$ and $-k$ and does not block, is not used here.

The converged Bloch states of an insulating crystal also give its Berry phase, Berry curvature,
Chern number, electric polarization and anomalous Hall conductivity, for every functional above,
spin-polarized or with spin-orbit coupling: `get_berry_phase`, `get_berry_curvature`,
`get_chern_number`, `get_polarization` and `get_anomalous_hall_conductivity`; the last also
gives a metal's intrinsic anomalous Hall conductivity, with `get_anomalous_hall`
([Berry phase, curvature and polarization](berry.md)).

The stress is the strain derivative of the energy at the discretization of the
unstrained cell: the grid node counts, the ion width (1.4 times the coarsest grid
step) and the basis stay fixed. A variable-cell relaxation re-meshes each strained
cell from `grid_spacing`, so the energy surface it follows differs from the one the
stress differentiates by that re-meshing: 5e-6 eV/Å³ measured on Si with HSE06 and
2.8e-5 eV/Å³ on a skew AlH cell. Converge `grid_spacing` until that is small next to
the stress you want to resolve.

The automatic Fourier-filter cutoff of the basis (`"filter_cutoff": "auto"`) is the Nyquist
wave-vector of the grid, so it is part of that discretization: a scan of strained cells on one
calculator holds the cutoff and ion width of its first cell at each grid count, and the stress
agrees with the derivative of that energy surface (fcc Cu at 3.62 Å, 20 points per cell edge,
3 x 3 x 3 mesh: ratio 1.000 to 1e-3 with the cutoff held). Independent calculations at strained
cells each resolve their own cutoff, a different basis for every cell, and their
finite-difference energy is not the surface the stress differentiates (the same Cu cell: 2.5
times off at 0.2 % strain). Compare them by giving every cell the same `filter_cutoff` in eV.

A hybrid crystal is built from its PAW spheres. The setup records the atom centers,
the projector basis and, per atom, the dataset file with the SHA-256 digest of the
dataset's physics content (`content_sha256`, the digest the `[BASIS]` run-log table
shows; it does not change when the file is re-encoded with another compression codec, and
it changes with any stored number); Rust reads each file again when it builds the crystal.
A saved crystal (`load_crystal=`) therefore needs its dataset files at load time, and a
file whose content digest differs from the recorded one raises. A hybrid setup without
that record, such as one written before the one-center terms existed, raises as well.

A crystal saved before snapshots pinned datasets by content recorded the SHA-256 of the
file's bytes instead. A semilocal crystal of that kind still loads and gives its energy,
which needs no dataset file; its forces and its stress refuse it. A hybrid crystal builds
its spheres from the dataset files when the snapshot loads, so an old hybrid snapshot is
refused outright, energy included. Each refusal gives the remedy: build the crystal again
from its structure and save it again. There is no second accepted form: a snapshot pins
its datasets one way.

The exact exchange enters the self-consistent mixing with the density. The
`tolerance` of `periodic_scf_options` (default `1e-7` Ha) therefore bounds the change
of the hybrid exchange operator between iterations as well as the energy change: the
SCF bands are then within `tolerance` of the bands of the converged density. The
snapshot of a hybrid run carries `exchange_residuals`, one value per iteration, in
Hartree. The first iteration diagonalizes without the exchange operator.

The processors of a calculation are its `parallelization` ([Parallel layout](#dft-parallel-layout)),
which bounds the Bloch projection kernels too: the crystal setup runs them in Rust under the
calculator's own context, so they take the calculator's layout and not the environment's.

For HSE06 crystal calculations, the exact exchange divergence treatment can be
selected via `exxdiv_treatment="gygi-baldereschi"` (`gygi_baldereschi=True` is the one
shorthand for it). Any other spelling raises `ValueError`, and so does a divergence
treatment given with a functional that is not a hybrid or for a molecule. The Gygi–Baldereschi scheme integrates the
screened kernel over the equivalent $k$-point Voronoi sphere of radius
$q_c = (6\pi^2 w_q / \Omega_{\text{cell}})^{1/3}$. It averages a smooth kernel over the
$k$-cell, so it shares the isolated-system limit of the default but approaches it from
the other side. For H₂ at the $\Gamma$ point of a periodic box the two treatments
differ from the molecular HSE06 by 0.9 mHa (`none`, 9 Å box) and 2.5 mHa
(Gygi–Baldereschi); at 13 Å the default is within 0.02 mHa, while Gygi–Baldereschi is
still not converged at box sizes of 9 to 13 Å. Which treatment is better on a real crystal mesh has not
been decided. The default is `exxdiv_treatment="none"`, using the point limit $\pi/\omega^2$.
The on-site Hubbard correction of a `d` or `f` shell (`hubbard_u`, DFT+U) is an
option of this periodic path and has [its own guide](dft_u.md).

(dft-parallel-layout)=
### Parallel layout

`parallelization={"kpts": k, "bands": b, "threads": t}` sets the processors of a
calculation: the count is `k * b * t`, and a missing key is 1. Omitted, the calculation
runs on `{"threads": n}`, with `n` from `MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`,
then the hardware. The three levels nest:

- `kpts` is the number of groups that solve the crystal's **k-point tasks** at once. A
  task is one k-point of one spin channel (the k-points the setup keeps times the spin
  channels), so a spin-polarized crystal on 4 k-points has 8 tasks. This
  `kpts` is a processor count and not the `kpts` mesh of the calculator: it never changes
  which k-points are sampled.
- `bands` splits the occupied states of the exact exchange of a hybrid (`xc="hse06"`) into
  groups: each exchange target's occupied states are spread over `b` groups, and the
  targets themselves over the `kpts` groups. Without a hybrid functional there is no exact
  exchange to split, and `bands` above 1 raises.
- `threads` is the number of workers each group runs its kernels on: a kernel running
  inside a `kpts` or `bands` group uses only that group's share of the processors. Outside
  the k-point tasks and the exchange (the setup, the grid fields) every kernel runs on all
  `k * b * t` processors.

```python
atoms.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "SZ"},
                       kpts={"size": (4, 4, 4), "gamma": True},
                       parallelization={"kpts": 4, "threads": 2})   # 8 processors

atoms.calc = Mandacaru(method="dft", xc="hse06", basis={"name": "PAW-LCAO", "size": "SZ"},
                       kpts={"size": (2, 2, 2), "gamma": True},
                       parallelization={"kpts": 2, "bands": 2, "threads": 2})   # 8 processors
```

The layout changes how long a crystal takes and not what it computes: the energy, the
eigenvalues and the iteration count are bitwise identical on every layout and at every
processor count, because every reduction runs in a fixed order. Each k-point task holds
its own Hamiltonian and state blocks, so memory grows with `kpts`; a layout that does not
fit `memory_limit_bytes` raises `MemoryError`, naming the largest `kpts` that does.

Each `bands` group of the hybrid exchange holds the weighted pair densities of one state
against the target basis, about `n_basis * grid points * 16` bytes, plus one FFT of its
share of the workers. A layout whose band groups do not fit in `memory_limit_bytes`
raises `MemoryError` naming the largest `bands` that does (the `kpts` groups of the
exchange are checked next, with the same naming). In the exchange, a spin-polarized crystal
uses at most `nk` k-point groups, `nk` being the k-points the setup keeps, even when the SCF
itself uses up to `2 * nk`; the extra `kpts` groups sit idle there.

A layout the calculation cannot use raises instead of running another one:

| Request | What happens |
| --- | --- |
| An unknown key or a value that is not an integer; a value that is not a `dict` | `TypeError` |
| A value below 1, or more than 1024 processors | `ValueError` |
| `kpts` or `bands` above 1 with a method other than `"dft"` | `ValueError` at construction |
| `kpts` or `bands` above 1 on a structure with no periodic axis | `ValueError` at `run()` |
| `kpts` above the number of k-point tasks | `ValueError` at `run()`, naming the largest that fits |
| `bands` above 1 without `xc="hse06"` | `ValueError` |
| `bands` groups that do not fit in `memory_limit_bytes` | `MemoryError`, naming the largest `bands` that fits |
| `parallelization` together with `native_model` | `ValueError` |

The processors of one process are these three levels. To spread one crystal over several
processes, or nodes, launch it under `mpiexec` ([parallel runs](#parallel-runs)); the
ranks are not an option of the calculator.

The k-point tasks of the SCF (the eigensolve and the density matrices of each task) run on
the `kpts` level, and the hybrid exchange of the SCF runs on the `kpts` and `bands` levels.
The forces and stress, the setup's k-point loop and the post-processing still run on all
the processors as one task, whatever `kpts` and `bands` say.

## Self-Interaction Correction (PZ-SIC, FLO-SIC, and LSIC)

For molecular Kohn–Sham calculations (`method="dft"`) with the all-electron `NAO` basis and
semilocal functionals (LDA, GGA, and meta-GGA), `sic=` removes one-electron self-interaction
error orbital by orbital for both restricted (RKS) and spin-polarized (UKS) states:

$$E_{\text{DFT-SIC}} = E_{\text{DFT}}[\rho^\alpha, \rho^\beta] - \alpha_{\text{SIC}} \sum_{i,\sigma} \left( E_H[\rho_{i\sigma}] + E_{\text{xc}}[\rho_{i\sigma}, 0] \right)$$

Three selectable formulations are provided:

- **Perdew–Zunger SIC (`sic=True` or `sic="pz"`):** Initializes localized orbitals via
  Pipek–Mezey (`"pipek-mezey"`) or Foster–Boys (`"boys"`), then minimizes $E_{\text{DFT-SIC}}$
  over occupied-subspace unitary rotations using Cayley-transform Riemannian L-BFGS until the
  Pederson condition $\langle \phi_{i\sigma} | V_{i\sigma}^{\text{SIC}} - V_{j\sigma}^{\text{SIC}} | \phi_{j\sigma} \rangle = 0$
  vanishes, coupled to an outer Unified-Hamiltonian SCF loop with Pulay DIIS. Canonical SIC
  eigenvalues are obtained by diagonalizing the symmetrized Lagrange multiplier matrix
  $\lambda_{ij}^\sigma = \langle \phi_{i\sigma} | \hat{h}_{\text{KS}}^\sigma + V_{j\sigma}^{\text{SIC}} | \phi_{j\sigma} \rangle$,
  dramatically improving HOMO ionization potentials.
- **Fermi–Löwdin Orbital SIC (`sic="flo"`):** Parameterizes unitarily invariant, size-extensive
  localized orbitals via Fermi Orbital Descriptors (FODs) $\{\mathbf{a}_{i\sigma}\}$ followed by
  symmetric Löwdin orthogonalization ($S^{-1/2}$). FODs are seeded automatically from Boys
  centroids (or provided via `fods` in Å / `fods_bohr` in Bohr) and optimized with closed-form
  analytical FOD gradients using L-BFGS with FIRE fallback (`fod_optimizer="lbfgs"` or `"fire"`).
- **Local SIC (`sic="lsic"` or `sic={"lsic": True, ...}`):** Weights orbital self-interaction
  energies and exact fixed-$z$ adjoint Hartree + XC potentials pointwise by the iso-orbital
  indicator $z_\sigma(\mathbf{r})^p = (\tau_\sigma^W(\mathbf{r}) / \tau_\sigma(\mathbf{r}))^p$
  (in `"post-scf"` default mode or quasi-self-consistent `"scf"` mode), preserving exact
  one-electron cancellation ($z_\sigma \equiv 1$ for H and $\text{H}_2^+$) while mitigating
  PZ-SIC over-correction in multi-electron bonding regions.

```python
from ase.build import molecule
from mandacaru import Mandacaru

water = molecule("H2O")
water.calc = Mandacaru(method="dft", xc="pbe", basis="NAO", sic="flo")
energy = water.get_potential_energy()
info = water.calc.native_reference.sic_info()
```

## Dispersion correction

`vdw="ts"` adds the Tkatchenko-Scheffler pairwise dispersion correction, with
analytic forces and, for a crystal, its strain derivative in the stress. Its C6
coefficients are the free-atom ones, so both are the derivatives of the energy it adds.
`vdw="mbd"` adds the range-separated self-consistent screening Many-Body Dispersion
(`MBD@rsSCS`) correction using Hirshfeld atom-in-molecule volume ratios from the
converged electron density, with analytical nuclear forces and crystal stress tensors
(over the crystal's IBZ $\mathbf{k}$-mesh or `mbd_kpts`). Related options are
`mbd_beta` (required for functionals without a parametrized default such as `lda` or
`r2scan`; `pbe` defaults to `0.83`), `mbd_gradients`, `mbd_expansion` (2–6 body
perturbation truncation), `mbd_eigenvalue_remapping`, `mbd_kpts`, `mbd_r_sr_cut`,
`mbd_n_freq`, `mbd_volume_ratios`, and `mbd_params`.
`vdw="rvv10"` is not a correction added afterwards: it selects
the rVV10 nonlocal correlation functional described above (`pbe+rvv10` or
`r2scan+rvv10`). Any other `vdw` value raises `ValueError`.

## Scientific references

- Perdew and Zunger, *Physical Review B* **23**, 5048 (1981),
  [doi:10.1103/PhysRevB.23.5048](https://doi.org/10.1103/PhysRevB.23.5048).
- Perdew and Wang, *Physical Review B* **45**, 13244 (1992),
  [doi:10.1103/PhysRevB.45.13244](https://doi.org/10.1103/PhysRevB.45.13244).
- Perdew, Burke and Ernzerhof, *Physical Review Letters* **77**, 3865 (1996),
  [doi:10.1103/PhysRevLett.77.3865](https://doi.org/10.1103/PhysRevLett.77.3865).
- Furness and colleagues, *Journal of Physical Chemistry Letters* **11**, 8208
  (2020), [arXiv:2008.03374](https://arxiv.org/abs/2008.03374).
- Heyd, Scuseria and Ernzerhof, *Journal of Chemical Physics* **118**, 8207
  (2003), [doi:10.1063/1.1564060](https://doi.org/10.1063/1.1564060).
- Gygi and Baldereschi, *Physical Review B* **34**, 4405 (1986),
  [doi:10.1103/PhysRevB.34.4405](https://doi.org/10.1103/PhysRevB.34.4405).
- Ernzerhof and Perdew, *Journal of Chemical Physics* **109**, 3313 (1998),
  [doi:10.1063/1.476928](https://doi.org/10.1063/1.476928).
- Vydrov and Van Voorhis, *Journal of Chemical Physics* **133**, 244103 (2010),
  [arXiv:1009.1421](https://arxiv.org/abs/1009.1421).
- Sabatini, Gorni and de Gironcoli, *Physical Review B* **87**, 041108 (2013),
  [doi:10.1103/PhysRevB.87.041108](https://doi.org/10.1103/PhysRevB.87.041108).
- Román-Pérez and Soler, *Physical Review Letters* **103**, 096102 (2009),
  [doi:10.1103/PhysRevLett.103.096102](https://doi.org/10.1103/PhysRevLett.103.096102).
- Scalmani and Frisch, *Journal of Chemical Theory and Computation* **8**, 2193 (2012),
  [doi:10.1021/ct300441z](https://doi.org/10.1021/ct300441z).
- Tkatchenko, DiStasio, Car and Scheffler, *Physical Review Letters* **108**, 236402 (2012),
  [doi:10.1103/PhysRevLett.108.236402](https://doi.org/10.1103/PhysRevLett.108.236402).
- Ambrosetti, Reilly, DiStasio and Tkatchenko, *Journal of Chemical Physics* **140**, 18A508 (2014),
  [doi:10.1063/1.4865104](https://doi.org/10.1063/1.4865104).
- Bučko, Lebègue, Gould and Ángyán, *Journal of Physics: Condensed Matter* **28**, 045201 (2016),
  [doi:10.1088/0953-8984/28/4/045201](https://doi.org/10.1088/0953-8984/28/4/045201).
- Gould, Lebègue, Ángyán and Bučko, *Journal of Chemical Theory and Computation* **12**, 5920 (2016),
  [doi:10.1021/acs.jctc.6b00925](https://doi.org/10.1021/acs.jctc.6b00925).
- Pederson, Ruzsinszky and Perdew, *Journal of Chemical Physics* **140**, 121103 (2014),
  [doi:10.1063/1.4869581](https://doi.org/10.1063/1.4869581).
- Pederson, *Journal of Chemical Physics* **142**, 064112 (2015),
  [doi:10.1063/1.4907592](https://doi.org/10.1063/1.4907592).
- Zope, Yamamoto, Diaz, Baruah, Peralta, Jackson, Santra and Perdew, *Journal of Chemical Physics* **151**, 214108 (2019),
  [doi:10.1063/1.5129533](https://doi.org/10.1063/1.5129533).
