(forces-relaxation)=
# Forces, geometry optimization and molecular dynamics

`atoms.get_forces()` returns the negative gradient of the total energy in
eV/Å (ASE's sign and units; inside the engine derivatives are per Bohr). Any
ASE optimizer or dynamics object can drive a `Mandacaru` calculator through
that call. This page owns every statement about forces; the other guides link
here.

(forces-model)=
## Which model to use for geometry work

The grid is uniform and does not follow the atoms. An all-electron basis
on that grid (the named Gaussian families) must resolve the nuclear 1s
cusp, and it cannot: the energy is not converged with respect to the grid
spacing near a core, and neither are its forces. Do not use them for geometry
optimization or dynamics.

**`NAO-AE` is the exception among the all-electron bases.** It is integrated on
atom-centered grids that follow the atoms, and its forces are the analytic
derivative of that discretized energy ([NAO-AE forces](#nao-ae-forces)): they
relax a molecule to the geometry of the all-electron functional, within the
basis size's error (about 0.005 to 0.015 Å in a bond at `size="DZP"`, shrinking
with the size).

**PAW-LCAO is the model for forces.** Its smooth valence orbitals and
compensation charges are resolved on the grid, so the forces are the exact
derivative of the discretized energy ([PAW-LCAO bases](pseudopotentials.md)).
Check that the energy actually binds with a scan of the bond length before you
relax: a converged optimizer is not evidence that the model has a minimum.

(forces-available)=
## What returns forces

| Calculation | Forces |
| --- | --- |
| `rhf`, `uhf`, `dft` with a Gaussian basis | analytic stationary gradient (converged, real, collinear state; `kinetic="spectral"`) |
| `rhf`, `uhf`, `dft` (`lda`, `pbe`, `r2scan`, `pbe0`, `b3lyp`, `hse06`; restricted or unrestricted, `float64` or `float32`) with `basis="NAO-AE"` on a molecule | [analytic stationary gradient](#nao-ae-forces) on the atom-centered grid, with the exact-exchange terms of Hartree-Fock and the hybrids; no stress (isolated molecules only); `rvv10` raises `NotImplementedError` |
| `rhf`, `uhf`, `dft` with a PAW-LCAO basis | [analytic stationary gradient](#forces-paw-lcao) (real, collinear state; fractional occupations and `hubbard_u` included) |
| `vqe`, `adapt-vqe`, `vasqa`, `valsqa` on the local state-vector simulator, PAW-LCAO basis | [analytic, with the orbital response and the Z-vector correction](#forces-variational); a [double-factorized](#forces-factorized) `two_body`, a [`dlpno-mp2`](#forces-dlpno) active space and [diffuse shells](#forces-diffuse) have their own conditions; a Z2-tapered register (`taper=True`, `vqe` and `adapt-vqe`) has the same force, its densities read through the lift to the fermionic register |
| `vqe`, `adapt-vqe` on a spin-orbit PAW-LCAO dataset (a spinor reference), local state-vector simulator | [analytic, on the spinor model](#forces-variational-spinor), a frozen core and an active space of Kramers pairs included; a double-factorized spinor model has the force of its truncated energy (the dense force at `truncation` 0); `subspace-*`, the device force and `transfer=True` raise `NotImplementedError` |
| `subspace-vqe`, `subspace-adapt-vqe`, `subspace-vasqa`, `subspace-valsqa` on the local state-vector simulator, PAW-LCAO basis | the same analytic force, of one eigenstate of the subspace: `result.forces(root=k)`; `get_forces()` returns root 0 |
| `dft` with a spin-orbit PAW-LCAO dataset (`lda-fr`, `pbe-fr`) on a molecule | analytic spinor gradient in Rust for `lda`, `pbe`, `pbe+rvv10`, `r2scan` and `hse06`; stress raises `PropertyNotImplementedError` |
| `dft` (`lda`, `pbe`, `r2scan`, `pbe0`, `b3lyp`, `hse06`, with or without `hubbard_u`) and `ghf` with noncollinear moments on `basis="NAO-AE"` (`spin_orbit=True` included) on a molecule | analytic spinor gradient in Rust: the collinear terms on the four Pauli channels (the kinetic-density potential of a meta-GGA, the exact exchange of the occupied spinors, the overlap response of the `+U` shells) and the derivative of the spin-orbit operator through the orbitals, the points and the free-atom potential's Hessian; `float64` and `float32`; stress raises |
| `rhf`, `uhf`, `ghf`, `dft` (`lda`, `pbe`, `r2scan`, the rVV10 pairings, `hse06`, with or without `hubbard_u`; a spinor reference with `lda`, `pbe`, `r2scan`, the rVV10 pairings or, Kramers-unpolarized, `hse06`; `hubbard_u` included but with `hse06`) of a molecule with a PAW-LCAO basis and `excited_state=` | analytic gradient of one excited state, `E_0 + omega`; the references, the spinor limits and what raises are in [One excited state as the calculation](#excited-states-surface) |
| `ghf` with a PAW-LCAO basis (a spin-orbit dataset or not) | analytic spinor Hartree-Fock gradient in Rust (the charge channel and the frozen-core exchange of the Hartree-Fock model, the spin-orbit projection term, and the exact exchange of the occupied spinors in the four spin blocks; a state of fractional occupation raises); an all-electron `NAO-AE` basis has it too (above); stress raises `PropertyNotImplementedError` |
| `vqe`, `adapt-vqe` with `shots > 0` or `execute_circuits=True` | [analytic, on the density matrices measured on the device](#forces-variational), with a propagated statistical error |
| `vasqa`, `valsqa` on a circuit device | not available |
| the quantum methods on a crystal (the Bloch supercell, [crystals](bloch.md)), PAW-LCAO basis | analytic, the gradient of the energy per cell in Rust, the supercell of a spin-orbit dataset included (its generalized Hartree-Fock reference and the quantum state, through the crystal's spinor force engine with the derivative of the folded spin-orbit term; [the spin-orbit crystal](#bloch-spin-orbit)); a circuit run (shots, a device) raises |
| the quantum methods on a crystal (the Bloch supercell, [crystals](bloch.md)), Gaussian basis | central finite differences of the energy per cell; refused when the active space splits an exactly degenerate orbital group ([below](#forces-split-group)) |
| `dft` on periodic structures (crystals) | analytic Rust gradient for LDA, PBE, r2SCAN, rVV10 and HSE06, unpolarized, spin-polarized and with spin-orbit coupling; stress tensor via `get_stress()` for the same functionals; a DFT+U crystal takes them too, with a spin-orbit dataset, or with an `hse06` hybrid that is collinear (unpolarized, spin-polarized or antiferromagnetic) on the whole mesh, its time-reversal half or a mesh the space group reduces ([hybrid crystals](#dft-u-hybrid-crystals)); a spinor hybrid crystal with `hubbard_u` raises `NotImplementedError` |

**Memory of a force.** The variational force of a molecule holds no four-index
tensor: its peak is 1.23 to 1.26 times the energy calculation's on water, and the
limits of the factors, the PAW leaves and the grid stage are in
[the scalability guide](#scalability-force-memory). The force of a PAW-LCAO supercell
contracts its forms 8 at a time, so its memory does not grow with their number; it
forms the frame's grid functions a block of points at a time, forms the moving ones in
blocks and reads the energy engine's grid tables, so its peak is 1.14 to 1.15 times the
energy run's on a small test cell at $M = 12$, 16 and 24: the 1.3 of the molecular route is
met at every size run, at about 6 percent more time.
The
excited-state gradient of Hartree–Fock (CIS, TDHF) holds its density as Coulomb forms,
about $15 M^3$ bytes, and not as an $M^4$ tensor, and an excited-state force peaks at
1.05 to 1.20 times the energy run's on the small gate molecules (H₄ and LiH, Hartree–Fock
and Kohn–Sham)
([One excited state](#excited-states-surface)).

Forces require the default `kinetic="spectral"`. Asking for forces where they are not available raises ASE's
`PropertyNotImplementedError` or `NotImplementedError`. An SCF that does not
converge raises `RuntimeError` before any force is requested. The methods are
listed in the [methods table](#methods-table).

(forces-paw-lcao)=
## PAW-LCAO forces for Hartree–Fock and Kohn–Sham states

For `method="rhf"`, `"uhf"` or `"dft"` (LDA, PBE, r²SCAN, HSE06 and the rVV10
pairings) on a PAW-LCAO basis the force is the analytic gradient of the
converged state, in Rust, with no displaced SCF:

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]], cell=[6, 6, 6])
atoms.center()
atoms.calc = Mandacaru(method="rhf",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.25)
forces = atoms.get_forces()                  # eV / angstrom
details = atoms.calc.result.force_details    # scheme, stationarity
```

At a converged state the gradient is the partial derivative of the energy at
fixed atomic-orbital densities minus the Pulay term `-tr[W dS]`, with `W` the
energy-weighted density of the occupied orbitals. It is a sum of named terms,
each the derivative of one energy term of the model:

- the terms that act on the grid orbitals (kinetic, long-range ionic potential,
  Hartree, exchange–correlation with its gradient and kinetic-density parts,
  compensation potential, exact exchange, overlap) are contracted with the
  derivative of the basis functions;
- the terms on the atoms' spheres (projections, short-range local potential,
  compensation charges, ionic potentials) and the potentials centered on an
  atom (long-range ionic, partial core) are differentiated with the setup's
  own quadrature;
- the ion–ion repulsion is added analytically.

rVV10 needs no term of its own: its kernel depends on the positions only
through the density. A state with Fermi-Dirac occupations
([Occupations](#dft-degenerate-shell)) is differentiated at fixed occupations,
which is the derivative of the free energy `E - width S` that the SCF
minimizes. A molecule with `hubbard_u` adds the derivative of the +U energy
through the shell projections of the moving atom ([DFT+U](dft_u.md)).

Before contracting, the force checks the state: its density must be built from
its own occupations, and the largest element of `(1 - D) F D` (the
`stationarity` in `force_details`) must stay below `1e-6` (`1e-5` with
`precision="float32"`). `force_details` holds `scheme` (`"analytic"`) and
`stationarity`; they are also written to the run log ([run-log
reference](#run-log-reference)).

(forces-diffuse)=
### Forces with diffuse shells

A molecule whose PAW-LCAO basis has `diffuse` shells ([diffuse
functions](#paw-lcao-diffuse)) takes the same analytic force: the shells are
tabulated radial functions like the others, and their basis-motion term is
contracted on the same grid. Against the central difference of the energy
reconverged at each displaced geometry on the frozen grid, the force misses by at most
$1.0\times10^{-7}$ eV/Å in the mean-field Rust gates, run on the unfiltered diffuse
basis (water with RHF, PBE, r²SCAN and HSE06, OH⁻, the OH radical with UHF and PBE, H₂ in
a large box; $7.9\times10^{-8}$ for OH⁻ with RHF), and by $3.8\times10^{-8}$ eV/Å
through the calculator on the default filtered basis (OH⁻ with PBE). For a variational force, an ADAPT-VQE state of H₂ on an MP2 active
space of 2, 5 or 6 orbitals misses by $2.8\times10^{-7}$ eV/Å, whose limit is the finite
difference rather than the force. The energy has no derivative jump above $10^{-6}$ eV/Å where
a grid node crosses the edge of a diffuse tail (the scan resolves about
$10^{-7}$ eV/Å). The overlap's smallest eigenvalue, `s_min`, is in the `[BASIS]` block of
the run log; it is between $1.1\times10^{-4}$ and $3.2\times10^{-4}$ for H₂ with diffuse shells at 0.5 to 0.9 Å, and
the force error there is $10^{-10}$ to $4\times10^{-10}$ Ha/Bohr whatever its value, so no
refusal is built on it (a build whose overlap has an eigenvalue at or below $10^{-10}$
already raises). The net force is the egg-box ripple of the grid
([the egg-box](#forces-eggbox)) and nothing else.

Keep the cell large enough for the tails. A function that the box cuts keeps the
force consistent with the energy of the cut box, but that energy depends on the cell, so a
relaxation in such a box follows a quantity that changes with the vacuum. A force
request warns like the energy does (`RuntimeWarning: the cell cuts ...`): the first
force request that builds the basis warns, and so does a force asked at the same
geometry after the energy, from the basis the energy built. The same cell can cut
a function at one grid spacing and not at another (15.4 Å cut two functions at
0.35 Å and none at 0.2 Å), so check at the spacing you use. A
variational force with diffuse shells is subject to the same limits as without them
([an MP2 active space that cuts a nearly degenerate block](#forces-near-cut) is
refused, which diffuse shells make common; an energy-ranked active space that keeps
fewer virtual orbitals than the basis has raises `ValueError`). `examples/diffuse/02_hydroxide_relaxation.py`
relaxes OH⁻ with PBE and these forces and checks the length against an energy scan.

(forces-variational)=
## Forces of a VQE or ADAPT-VQE state

For `vqe`, `adapt-vqe`, `vasqa` and `valsqa` the force is analytic, on a
PAW-LCAO basis only (an all-electron basis raises `NotImplementedError`). With
the state's reduced density matrices held fixed, the energy depends on the
geometry through the integrals and through the orbitals the Hamiltonian was
built in. Their response is solved, not displaced: the natural-orbital rotation
of an MP2 active space by its eigenvector adjoint (zero inside an exactly
degenerate pair), the MP2 amplitudes by their Lagrangian, the canonical
occupied-occupied and virtual-virtual rotations from the canonical condition,
and the occupied-virtual ones by one CPHF solve (or CPKS with the XC kernel on a
Kohn-Sham reference: `lda`, `pbe`, `reg-pbe`, `r2scan`, `pbe+rvv10`,
`r2scan+rvv10`, and collinear `hse06`). On an unrestricted reference the
model orbitals are the natural orbitals of the total density; their eigenvector
response and one CPHF solve over both spins take that place. An unrestricted MP2
active space adds the response of its open-shell MP2 natural orbitals (the
virtual ones and the active doubly occupied ones, each by its eigenvector
adjoint): the open-shell MP2 is a function of the integrals in those total-density
natural orbitals alone, so its amplitude Lagrangian (singles, same-spin and
opposite-spin pairs, the per-spin Fock blocks) becomes a pair of effective
densities there. Everything folds into relaxed
one- and two-body densities and an energy-weighted density, contracted once with
the derivative integrals of the PAW-LCAO model; the two-body density enters as
Coulomb forms, built piece by piece (the model block, the Fock-type responses of
the reference and the MP2 amplitude block) and contracted from the Cholesky
factors, so that no four-index tensor over the basis is formed
([memory](#scalability-force-memory)). The ansatz is not
re-optimized and no SCF is repeated. `force_details` reports `scheme`
(`"analytic"`), `orbital_response`, `cphf_residual`,
`reference_stationarity` (the largest occupied-virtual Fock element of the
reference) and `coulomb_forms`:

```python
atoms.get_potential_energy()
result = atoms.calc.result
force = result.forces()            # eV / angstrom
result.force_details["cphf_residual"]
```

The analytic force reproduces the finite-difference route it replaced (displaced
SCF, selection and Hamiltonian, Richardson steps), which is kept as a test
oracle, to below `1e-7` eV/angstrom on every component, with the one exception
below. The orbitals the Hamiltonian is built in sit in a deterministic frame
inside every exactly degenerate cluster ([Degenerate
orbitals](#degenerate-orbitals)), so the production energy is a function of the
geometry that the force differentiates.

(forces-split-group)=
**An active space that splits a degenerate group is refused where no frame fixes
it.** On a crystal's supercell in Bloch or MP2 natural orbitals, and on a molecular reference
the frame does not cover (a non-aufbau or complex one), the orbitals inside an exactly degenerate group
are the eigensolver's choice. A force of a model that freezes or keeps some members
of a group and deletes the others raises `NotImplementedError`, naming the group
and the remedy (an active space that keeps each group whole): the zero in-group
response of the analytic force is not justified, and the finite differences of a
crystal are not a derivative. A crystal's check runs before any displaced
calculation. On every molecule the deterministic frame covers, a cut inside an exactly degenerate cluster stays the deterministic one and
is not refused (a cut inside a block that is only nearly degenerate is, [below](#forces-near-cut)).
An energy run warns in the `[ACTIVE SPACE]` block of the run log ([Degenerate
orbitals](#degenerate-orbitals)).

(forces-near-cut)=
**An MP2 active space that cuts a nearly degenerate block is refused.** On a
closed-shell reference with an `"mp2"` or `"dlpno-mp2"` active space, two natural orbitals
whose occupations differ by at least $10^{-8}$ (the exact-degeneracy tolerance) but by
less than $10^{-5}$ are not put in the deterministic frame, and which of the two
stays active can change under a displacement far below a finite-difference or
optimizer step. If the cut falls between such a pair, one kept and one deleted, the
force raises `NotImplementedError`, naming the two orbitals, their
occupations and the gap, and asking for an active space that keeps both or
neither. The reason is measured: on H₂ with diffuse shells a cut across a gap of
$1.7\times10^{-6}$ and $9.5\times10^{-8}$ gives an energy that jumps along the bond,
and the central difference of the reconverged energy then misses the analytic force by
14 to 30 eV/Å, while cuts across $1.4\times10^{-5}$ and wider gaps agree with it to
$3\times10^{-7}$ eV/Å. The rule reads the gap, not its rate of change under a
displacement, so it also refuses a pair that does not move apart.

**Known limitation (unrestricted references).** The analytic force of a truncated
`uhf` ansatz whose active space cuts the exact zero-occupation cluster of
natural orbitals differs from the derivative of the energy: on linear H3 it is
20.1 meV/angstrom off a force of 15.4 eV/angstrom (0.13 percent), while a central
difference of the production energy and the finite-difference oracle agree with
each other to `1e-3` meV/angstrom. A pair of orbitals degenerate by symmetry is
exact. The cause is open; it is not the deterministic frame. Read from the
maintainers' measurement, not requested on this build.

On a circuit device (`shots > 0` or `execute_circuits=True`, `vqe` and
`adapt-vqe`) the force is the same analytic one on the density matrices measured
on the device (`measured_rdms()`). The parameter gradient and Hessian are
measured with the shift rule of the circuit's Pauli rotations (`+-pi/4`, exact):
`1 + 2 R^2` energy evaluations for `R` rotations, in one batch. `H z = g` is
solved by the same truncated solve, a negative curvature beyond its cutoff
raises by name, and the Z-vector correction is applied in full through the
measured RDMs of the `2 R` shifted circuits (one more batch, with the state's
own). Every circuit is counted before the first job and checked against
`measurement_budget["circuit_instances"]` and the run budget; a refusal names the
count. The statistical error is propagated exactly from the measured RDM errors
(`Var F = J Sigma J^T`, one force per unique measured element, at most 256)
and, on a shot run, from the standard errors of the Hessian job's energies:
every element of `g` and `H` is linear in those independent energies, so
`Cov(z)` follows to first order, and the force adds `G Cov(z) G^T` with
`G = dF/dz` from the shifted circuits' densities (the two jobs are
independent). When the Hessian energies have standard errors, a Hessian
eigenvalue within five of its own standard errors of zero raises by name with
both numbers: the correction along it would be set by shot noise (at five sigma
the propagation's neglected bias is under 4 percent). Left out, and stated in
`error_excludes`: the covariance between different RDM elements of one circuit,
and the second-order terms. When a measurement basis needs more covariance
products than the classical limit (see `energy_error`), the energies have no
standard error: the force is still measured and returned,
`gradient_error_ha_per_bohr` is `None` with `gradient_error_reason`, and the
run log states once (`hessian_curvature_check`) that the five-sigma check was
skipped (written only when a Z vector was solved). `force_details` reports
`gradient_error_ha_per_bohr`, `hessian_rule`, `hessian_rotations`,
`hessian_energy_evaluations`, `hessian_circuits`, `rdm_circuits` and
`device_circuits`, and, when the errors are available, `z_vector_error_ha_per_bohr`
(the Z-vector part alone), `error_elements` and `error_excludes`, with
`hessian_lowest_curvature_error` and `hessian_curvature_significance` (the
smallest `|lambda| / sigma(lambda)`) when a Z vector was solved on a shot run.
No state vector is formed on a shot run.
`examples/relaxation/02_lih_relaxation.py` relaxes LiH with ADAPT-VQE forces.

(forces-factorized)=
### The force of a double-factorized model

`two_body={"representation": "double-factorized", ...}` ([the
representation](#double-factorized-representation)) keeps the Hamiltonian of the
active space as truncated eigen decompositions of the Cholesky vectors, and the
force differentiates the model that the energy reports. On a molecule:

- **`truncation=0`:** the model drops only roundoff and the force equals the dense
  force, to at most $1.9\times10^{-13}$ Ha/Bohr (H₄ $1.9\times10^{-13}$, water
  $1.2\times10^{-13}$, H₂ $6\times10^{-15}$).
- **`truncation > 0`:** the force is the exact derivative of the truncated
  operator at its fixed kept set, on a molecule, for the state-vector, device and
  `subspace-*` (ground and excited roots) routes, closed shell and unrestricted
  (checked on MP2 active spaces and on the whole orbital space). It
  adds, to the dense route's derivative, the derivative of the truncation through
  the Cholesky pivots and the kept eigenspaces, and it changes the orbital response
  through the truncated operator. Against a finite difference of the energy that
  replays the kept set and the Cholesky pivots at each displaced geometry it agrees
  to $1.3\times10^{-7}$ eV/Å on water (6 and 8 active orbitals; $5\times10^{-8}$ on
  H₄, 24 cases, none above $1.4\times10^{-7}$), at truncations of 0.0027, 0.027 and
  0.27 eV. The device, subspace and unrestricted routes match the same oracle to
  between $4.4\times10^{-9}$ and $5.0\times10^{-8}$ eV/Å (H₂, H₃ doublet and bent
  H₄), and at `truncation=0` each equals its dense force. Differentiating the untruncated (dense) operator at the same state, as if the
  truncation were not there, misses that reference by $2.7\times10^{-3}$ to
  $2.5\times10^{-1}$ eV/Å, which is why it is not what the force does: a bound on
  the energy of the truncation is no bound on its force. Only the Cholesky leaves
  are truncated ([the representation](#double-factorized-representation)); a PAW
  molecule's correction leaves are kept whole and keep the dense derivative.
- **The residual that stays:** the derivative of the Cholesky factors themselves is
  the dense route's, taken at the exact Coulomb operator, so a Cholesky `tolerance`
  above the gates' $10^{-12}$ Ha leaves an error of the order of that tolerance
  in the force of a truncated model too ($3.7\times10^{-3}$ eV/Å at $10^{-4}$ Ha on
  bent H₄, the dense route's own miss there). At the default tolerance the residual is
  at the floor of the comparison, $5\times10^{-8}$ to $10^{-7}$ eV/Å.

(forces-truncated-jumps)=
**The truncated energy is piecewise smooth.** The dropped pairs are chosen by one error bound
over all leaves, so along a path the number of kept pairs changes and the energy steps by the
contribution of the pair that switches (bent water on `NAO-AE` `SZ` at 0.1 eV: 68 kept pairs
become 67 between two geometries 0.001 angstrom apart, a step of about $2\times10^{-5}$ eV).
The force is the derivative on the side of the geometry it is computed at; a finite difference
taken across a switch is not. An optimizer or a molecular dynamics run that needs a smooth
surface uses `truncation` 0 or the dense representation.

(forces-crossing)=
**A kept set with a degenerate pair is refused.** For each Cholesky leaf that drops
eigenpairs, the force takes the smallest relative gap in magnitude between a kept
and a dropped eigenvalue, $\big||\lambda_t|-|\lambda_s|\big|/|\lambda_t|$. Below
$10^{-5}$ the two are degenerate to the tolerance, which of them the model keeps is
not defined, and the truncated energy can jump within a displacement as small as
the gap; the force then raises `NotImplementedError`, naming the leaf, the gap and the
tolerance, on a model whose energy runs. Choose another truncation or move the
geometry. At or above $10^{-5}$ the force is taken. No gap at which the force
fails was reached: on cuts of one water leaf it matches the replay oracle to
$10^{-6}$ eV/Å down to a gap of $1.75\times10^{-6}$ (the oracle cannot resolve
a force below that, because its step must stay inside the gap), so $10^{-5}$ is a
margin of about six over the smallest gap verified and not a failing point. The rows of
the force gates have gaps of 0.05 to 0.3. An exactly coincident pair raises as singular.

The model also reports the crossing of the leaf of its smallest gap: that gap, the
rate at which it changes with the nuclear coordinates (largest component over the
atoms and directions, per Bohr, at fixed orbital coefficients) and their ratio in
Bohr, the displacement over which the pair could swap. It is a report and not a
refusal. It is the distance of that one leaf at the explicit rate, which omits the
response of the active orbitals (on four cut leaves of water it agrees with a
finite-difference rate in sign, and in size to a factor of 0.4 to 1.4 on three, but is
67 times short on a leaf of very small eigenvalues), and it does not decide
accuracy: a leaf 1.2e-3 Bohr from a crossing matched the oracle to $5\times10^{-9}$ eV/Å.
It is written after a force into the model's `two_body_report` (`crossing_gap`,
`crossing_rate_per_bohr`, `crossing_distance_bohr`) and the [run
log](../reference/run_log.md).

**Cost on a device.** A truncated double-factorized force on the device route
measures the crossing report once per model and geometry; the later calls of the same
force (the error propagation makes one per measured element and per ansatz parameter)
cost less than the first, and the terms of the fixed-density gradient that depend
only on the model and the geometry (projection derivatives, local-potential spheres,
ionic, electrostatic and compensation pair integrals) are prepared once as well: a later
call spends about 0.5 s on that stage instead of 1.6 s. On bent H₄ (6 active orbitals,
100 pivots) a single truncated device force takes about 2.5 s (it took 4.65 s before
either was prepared), and one with an error element about 3.4 s. The force
is unchanged: prepared and one-shot forces are bitwise equal, and the state-vector and
subspace routes, which take one call, are not slower.

A supercell and what else is refused:

- a PAW-LCAO supercell at `truncation=0` has the force (the dense one, to 0
  Ha/Bohr on an H₂ chain, on the state-vector and device routes);
- a PAW-LCAO supercell model that drops pairs raises `NotImplementedError` (its
  Cholesky factors are stored per translation orbit, `Eri::Translated`, with no
  derivative), and so does a model over complex Bloch orbitals
  (`crystal_orbitals="k-space"`) at every truncation, a packed Coulomb table and a
  spinor reference (a Z2-tapered register has the force: H2, state-vector and subspace
  routes, equal to the untapered one);
- `mp2_natural_orbitals()` raises on this model whatever the force does
  (`measurement_scheme="double-factorized"` does not: it measures the model's own leaves).

(forces-variational-spinor)=
### On a spinor reference

A `vqe` or `adapt-vqe` state on a molecule with a spin-orbit dataset (`lda-fr`,
`pbe-fr`) has the same analytic force. The reference is the spinor
Hartree-Fock state, the model orbitals are its `2m` complex canonical spinors,
and the state's density matrices run over spinors. The response is the one of the
unrestricted case written for complex rotations: one coupled-perturbed solve for
the real and imaginary parts of the occupied-virtual rotations, the canonical
occupied-occupied and virtual-virtual rotations, and the overlap term in one
energy-weighted density. The charge channel (the real, spin-traced part of the
densities) goes through the same grid and PAW contraction as every other force,
and the spin-orbit term adds the derivative of its projections.

The conditions, each a `NotImplementedError` naming it:

- a double-factorized spinor model has the force of its own truncated energy: the dense
  part of the leaves plus the derivative of the pairs they drop. At `truncation` 0 only
  round-off pairs are dropped and the force is the dense one; a truncation that cuts two
  nearly degenerate pair eigenvalues is refused by name (the dropped set is then not
  differentiable). A frozen core and an active space of Kramers pairs
  ([the active space](active_space.md)) have the force of the state embedded in the whole
  spinor space (the response uses the full tensors);
- an `NAO-AE` molecule with spin-orbit coupling (`relativity` and `spin_orbit` in the basis
  dict) has the same force, the derivative of its spin-orbit projections on the atom-centered
  grid;
- a model built with `active_space={"symmetry": True}` is refused (a spinor crystal's labeled
  Bloch model too, whose orbitals are turned the same way): its spinors are turned
  inside the degenerate clusters of the reference into eigenvectors of the double
  group's generators ([the labels](#spinor-active-space-symmetry)), a frame the spinor
  force does not pair with the reference's. Build the model without `symmetry` to get
  the force;
- the two spinors of a Kramers pair are in a deterministic frame (the spin
  projection on a fixed axis is diagonal inside the pair), and the force follows
  its rotation with the geometry, so a state that is not invariant under the
  rotation of the pair has a force. A cluster of more than two degenerate
  spinors, and a pair the axis does not resolve, keep the refusal: a
  generalized-Fock element above 1e-5 Ha between two such spinors raises, and
  the message reports the element and the level;
- the force is the gradient along the internal directions of the molecule
  ([`project_translation`](#forces-translation)), as for every variational force on a PAW-LCAO
  basis, so check it against the central difference of the reconverged energy along a bond
  stretch with the centroid and the grid fixed, not against a Cartesian displacement of a
  tilted molecule: that one keeps the torque of the anisotropic grid and differs from the
  shipped force by a few 1e-4 eV/angstrom at `grid_spacing` 0.35 (HBr, `SZ`), for a collinear
  `vqe` on `pbe-sr` as much as for a spinor one on `pbe-fr`. On the bond stretch (steps of
  0.004, 0.002 and 0.001 angstrom, Richardson) `vqe` and `adapt-vqe` on `pbe-fr` agree with
  the force to 1.6e-9 and 1.5e-9 eV/angstrom;
- the force of a `subspace-*` method and a measured device force are refused on a
  spinor model, and `transfer=True` raises at the second geometry (the handover follows
  the signs of real orbitals, and a spinor changes by a phase).

The Hartree-Fock determinant of the reference gives the spinor Hartree-Fock force
to 2e-13 Ha/Bohr, and the exact state of the model matches the central difference of the
reconverged exact energy to 1.4e-7 eV/A (HBr on `pbe-fr`).

(forces-dlpno)=
### The force of a `dlpno-mp2` active space

The analytic variational force of a `dlpno-mp2` active space ([active spaces](active_space.md))
is implemented for both closed-shell (`rhf`) and unrestricted (`uhf`) Hartree-Fock
references at force-grade and production settings: `frozen` core, partial domains
(`full_domains=False`), and `pno_cutoff > 0`. The Lagrangian differentiates the
coupled PNO-domain amplitude equations, the PNO-truncation eigenvector subspace
response, the occupied-density response, and the Boys localization rotation
(Hessian and AO dipole-matrix derivatives).

```python
from mandacaru import Mandacaru

calc = Mandacaru(method="adapt-vqe",
                 basis={"name": "PAW-LCAO", "size": "DZP"},
                 active_space={"method": "dlpno-mp2", "orbitals": 5,
                               "frozen": [0], "pno_cutoff": 1e-6})
```

At force-grade settings (`pno_cutoff=0`, `full_domains=True`,
`amplitude_tolerance <= 1e-12`, no `frozen` orbitals) the force equals the
canonical MP2 selection's force within $10^{-5}$ eV/Å (H₄ and an H₅ doublet).
With a frozen core or truncated pair natural orbitals it matches central
differences of the energy: $3\times10^{-6}$ eV/Å on water (NAO-AE `SZ`, frozen
core), $1.2\times10^{-6}$ eV/Å on water (`DZ`, `pno_cutoff=1e-4`), and below
$10^{-5}$ eV/Å on an H₃ doublet (`DZ`, `pno_cutoff=1e-4`, differences
extrapolated to zero step). The force cannot be better than the Hartree-Fock
force under it, which on NAO-AE has a grid floor ($9\times10^{-4}$ eV/Å on N$_2$
at integration level 1, the same with canonical MP2). The force refuses with `NotImplementedError` only
when a PNO truncation cuts between a kept and a dropped PNO eigenvalue with
relative gap below $10^{-8}$ (symmetric and open-shell systems often have such
coinciding pairs at some cutoffs; change `pno_cutoff`), or when the
active-space cut itself falls inside a nearly degenerate natural-orbital block.
The PAW-LCAO unrestricted Hartree-Fock force has a separate open error: on an
H₅ doublet it differs from finite differences by about $2\times10^{-2}$ eV/Å
with or without an active space.

(forces-polish)=
### A loose stop is continued before the force

Before the force of a variational state (`adapt-vqe` and the other methods that carry
an ansatz, and the weighted ensemble of the `subspace-*` methods), the force looks at the
norm of the parameter gradient `g`. A state the solver stopped loosely, with $|g|$
above the floor of the correction ($10^{-10}$) and at most $10^{-6}$, is continued with
the solver's own BFGS at the same operator sequence until the largest component of `g`
is at most $10^{-11}$ (at most 3000 steps), and the force, its energy and the Z-vector
correction belong to that state. This matters because a loose stop sits on a sloppy
surface: its Hessian can show a small negative curvature that belongs to where the
optimizer stopped and not to the minimum, and the continued state removes it. A state
with $|g|$ above $10^{-6}$ is taken to be displaced on purpose (a checkpoint, a shifted
ansatz, a noisy optimizer) and is not continued: it keeps the Z-vector correction
below. A state that is a saddle point or a maximum of the parameter surface is
refused by name, and the message says to re-optimize it (another optimizer, start or
operator sequence) or to continue the optimization to a force-grade gradient.

The reported energy is the solver's, whatever the force does: a polish changes the
energy of a single state by at most a few $10^{-12}$ Ha (second order in the move), so
`get_potential_energy()` does not depend on whether a force was asked. The result's
`force_details["polish"]` says what happened: when the polish ran, `gradient_before`,
`gradient_after`, `max_gradient_after`, `energy_change`, `distance` (rad), `steps`,
`evaluations`, `converged` and the optimizer's `message`; otherwise a `status` that gives
the reason (the gradient is within its floor, it is already force-grade, the state is
displaced, or the polish is off, or the continuation did not improve the held state). The
run log's `[FORCES]` block carries a `polish_clause` line only when a polish ran
([run log](../reference/run_log.md)). For a subspace root the energy change is that
root's, first order in the move and of either sign, and the ensemble's change, the
quantity the polish lowers, is reported beside it.

(forces-lagrangian)=
### The residual-gradient (Z-vector) correction

Contracting the state's density matrices with the displaced Hamiltonian is the
force of the optimized energy surface only when the parameter gradient
`g = dE/dtheta` of the state is zero. A loosely converged optimization leaves a
residual `g`, and the bare contraction then misses the force by a term first
order in `|g|`. The force is therefore the geometry derivative of the
Lagrangian `E - z . g`, where `z` solves `H z = g` with `H` the parameter
Hessian at fixed geometry. This needs no displaced re-optimization. For a
product-form ansatz (every ADAPT-VQE, VASQA, VALSQA and Trotterized state) `H`
is exact: one forward sweep keeps every partial state, one reverse sweep every
adjoint, each derivative state is carried once to the end collecting the second
derivatives, and one Hamiltonian action per generator gives the rest. The
summed UCC exponential of `vqe` builds `H` column by column from central
differences of its analytic gradients (`2 n` gradient evaluations for `n`
parameters). More than 1500 parameters raise. The error of `H` is measured, not
assumed: for the exact Hessian `H - H^T = 0`, so the norm of the antisymmetric
part is the size of the truncation and roundoff error (roundoff alone when `H`
is exact). The exact tangent `psi' = sum_k z_k d psi / d theta_k` then gives
`z . g = 2 Re <psi'| H |psi>` exactly (the states `psi +- s psi'`, a quadratic
form), so the correction is a change of the density matrices,
`gamma - (gamma_+ - gamma_-) / (2 s)`, relaxed and contracted with the state's
own in one analytic contraction. The
corrected force of a loose run differs from a tightly converged run's by a term
of order `|g|^2`; the bare one by `|g|`.

(forces-lagrangian-rule)=
**The rule for flat directions.** The `ceo` and fermionic pools give Hessians
whose smallest eigenvalues are many orders below the largest (a spread of
`1e5` to `1e7` in water with 6 to 10 active orbitals), and a redundant parameter gives an exact zero. The
solve is the pseudo-inverse of the symmetrized `H`: every eigen-direction with
`|lambda| <= cutoff` is dropped, where `cutoff` is the larger of ten times the
measured noise and `1e-10` of the largest eigenvalue. A dropped direction
carries no correction; this is the minimum-norm `z`. An eigenvalue below
`-cutoff` is a real negative curvature (the state is not near a minimum of its
parameters) and raises, as does a Hessian with every direction under the cutoff.
What the truncation left out is reported: the number of dropped directions, the
norm of `g` along them and `z_vector_neglected_scale` (that norm over the
cutoff, a floor on the `|z|` they would add).

The correction is always applied to `vqe`, `adapt-vqe`, `vasqa` and `valsqa`
and is skipped when `|g|` is below `1e-10`. `result.force_details` reports it:

| key | meaning |
| --- | --- |
| `stationarity` | `"lagrangian"` (corrected), `"stationary"` (the norm of `g` under the floor, nothing added) or `"assumed"` (a state with no ansatz, an exact eigenvector) |
| `parameter_gradient_norm` | the norm of `g`, Ha per parameter unit |
| `z_vector_norm` | the norm of `z`, the Newton step to the optimum |
| `hessian_parameters`, `z_vector_gradient_evaluations` | the size of `H` and the gradient evaluations that built it (none when exact) |
| `hessian_exact`, `hessian_hamiltonian_actions` | whether `H` is exact (a product-form ansatz) or differenced (the summed exponential), and the Hamiltonian actions it cost |
| `hessian_noise`, `hessian_cutoff` | the measured error of `H` and the curvature below which a direction is dropped |
| `hessian_lowest_curvature`, `hessian_highest_curvature`, `hessian_smallest_kept_curvature` | the spectrum of `H` |
| `z_vector_dropped`, `z_vector_dropped_gradient_norm`, `z_vector_neglected_scale` | what the truncation dropped and left out |

A negative curvature beyond the cutoff raises, and so does a Hessian with no
direction above it ([the rule](#forces-lagrangian-rule)); a redundant or flat
direction does not. The force of a subspace method
is that of one eigenstate of the subspace, `result.forces(root=k)`, differentiated with the same
response and correction.

The correction is the z-vector of Handy and Schaefer, in the Lagrangian form of
Helgaker and Jørgensen, applied to the parameters of a variational quantum
state as in the derivative theory of Mitarai, Nakagawa and Mizukami.
Mandacaru's own choices are to apply it to an optimization that stopped short of
stationarity, to form `z . g` from the exact tangent of the state, and to build
the Hessian of a product-form state exactly from its adjoint sweeps:

- Handy, N. C. and Schaefer III, H. F.,
  *On the evaluation of analytic energy derivatives for correlated wave functions*,
  *J. Chem. Phys.* **81**, 5031–5033 (1984),
  [doi:10.1063/1.447489](https://doi.org/10.1063/1.447489).
- Helgaker, T. and Jørgensen, P.,
  *Configuration-interaction energy derivatives in a fully variational formulation*,
  *Theor. Chim. Acta* **75**, 111–127 (1989).
- Mitarai, K., Nakagawa, Y. O., and Mizukami, W.,
  *Theory of analytical energy derivatives for the variational quantum eigensolver*,
  *Phys. Rev. Research* **2**, 013129 (2020),
  [doi:10.1103/PhysRevResearch.2.013129](https://doi.org/10.1103/PhysRevResearch.2.013129).

(forces-translation)=
## `project_translation`

`project_translation` accepts `"auto"` (the default), `True` or `False`. For a
molecule with more than one atom, `"auto"` and `True` subtract the mean force,
so a free molecule cannot drift; `False` returns the raw derivative. For a
variational method on a PAW-LCAO basis the projection is onto internal
molecular directions instead, and the convention in the run log says so. A free
molecule's exact forces sum to zero, so the projection enforces a symmetry; it
removes only the translational part of the grid error, and it does not replace a
grid fine enough to trust ([the egg-box](#forces-eggbox)).

(forces-grid)=
## The grid

The first force request freezes the integration grid; later geometries of the
same atoms in the same cell reuse it, which is what makes a relaxation smooth.
`calc.reset()` forgets it. Start from a cell that holds the molecule through the
whole optimization. Do not compare forces from calculations on different grids.

Because the grid does not move with the atoms, the force is the exact
derivative of the discretized energy, egg-box term included. The net force on a
free molecule therefore measures the error of the discretization: the grid, and
also a cell too small for the basis. Reduce `grid_spacing` until it is small next
to the residual forces you want to resolve, and check the cell as well. A cell
that cuts the tails of the basis functions gives a net force that a finer grid
does not remove. Measured on a PAW-LCAO H5 doublet chain with uneven bonds, the
net force was 0.078, 0.121 and 0.153 eV/Å at grid steps of 0.3, 0.2 and 0.15 Å in
an 8 Å cell, and 0.0014 and 0.0013 eV/Å in 11 and 14 Å cells at 0.3 Å.

(forces-eggbox)=
### How large the egg-box is on a PAW-LCAO basis

The egg-box is in the energy itself: the grid makes the total energy of a
molecule ripple by a small amount as it moves through one grid period, and the
analytic force is the exact derivative of that rippled energy. Nothing in the
force contraction adds to it. On a PAW-LCAO basis the radial functions are
Fourier-filtered by default (`filter_cutoff="default"`: the Nyquist cutoff of the
default 0.2 Å grid, 940 eV, capped by the Nyquist cutoff of a coarser grid,
[PAW-LCAO options](#paw-lcao-options)), and that filter is what keeps the ripple
small.

Measured for neutral water with PBE (`pbe-sr`) and the `DZP` basis, in a 16 Bohr
cubic cell, O-H bonds of 1.0 Å at 90 degrees (not the equilibrium geometry): the
molecule is shifted rigidly in eight steps of one eighth of the grid step along
(1, 1, 1), and the table gives the largest component of the net force (the sum
of the forces on the atoms, which is zero without a grid), with the default
filter and with the automatic one (`filter_cutoff="auto"`, the Nyquist cutoff of
the grid in use).

| `grid_spacing` | default (fixed 940 eV) | automatic (Nyquist of the grid) |
| --- | --- | --- |
| 0.2 Å (0.378 Bohr, the default) | 0.0063 eV/Å | 0.0063 eV/Å (same basis) |
| 0.159 Å (0.30 Bohr) | 0.0009 eV/Å | 0.0014 eV/Å |
| 0.132 Å (0.25 Bohr) | 0.0017 eV/Å | 0.0017 eV/Å |

These replace the values this guide gave before the default became a fixed
cutoff (0.0149, 0.0076 and 0.0035 eV/Å, measured on a different geometry that
this guide did not record, which the present drivers could not reproduce); at
0.2 Å the default and the automatic filter are the same basis, so the 0.2 Å row
is the old default's too.

What to use:

- **A force tolerance of 0.05 eV/Å** (the `fmax` of the [relaxation example](#forces-relaxation-run) below): the
  default `grid_spacing=0.2` is enough; the egg-box is 0.0063 eV/Å there.
- **A force tolerance of 0.01 eV/Å**: the default grid meets it for this
  molecule, with a margin of 1.6. A harder molecule can need a finer
  grid; check by the rigid-shift measurement at the end of this section.

In the force, the ripple sits in the exchange-correlation term: 0.0211 eV/Å at
0.2 Å, against at most 0.0056 eV/Å for any other term. Inside it, the part from
the valence density on the grid carries all of it, and the part from the partial
core density, which water barely has, is 0.00003 eV/Å. Filtering the partial core
would therefore not lower the ripple of water.

**Keep the basis filter on for forces, relaxations and dynamics.** With
`basis={"name": "PAW-LCAO", "filter_cutoff": False}` the water of the earlier
measurement (a geometry this guide did not record) had a net force egg-box of
1.75 eV/Å at a grid step of 0.38 Bohr, the neighbor of the default grid, over 100
times the filtered 0.0149 eV/Å it was measured against, and 0.70 eV/Å against
0.0076 eV/Å, 93 times, at 0.159 Å (0.30 Bohr). The unfiltered basis was not
re-measured on the geometry of the table above. That is far above any force
tolerance. The unfiltered basis carries wave-vectors the grid cannot represent,
and they alias; the filtered one does not. Filtering changes the basis, so it
changes the energies too; for forces that is the price of a usable surface.

[`project_translation`](#forces-translation) does not remove what is left. The
default subtracts the mean force, which removes the net force, but the ripple of
one atom relative to the others has the same size as the net one (in the earlier
measurement the per-atom components varied by 0.0148, 0.0090 and 0.0028 eV/Å
peak to peak against net forces of 0.0149, 0.0076 and 0.0035 eV/Å). Only a finer
grid reduces it.

**What the measurement does not cover.** It is one molecule, water, with one
functional, one basis size and a geometry that is not the equilibrium one, and
each number is the largest of eight points on a single line through the grid
cell, so the true amplitude can be somewhat higher. Elements harder than oxygen
and any second molecule were not measured, and no number is given for them here;
they may need a finer grid than water does. To check a new system, shift it
rigidly by fractions of the grid step with `project_translation=False` and read
the net force: it is the egg-box of that system on that grid.

(forces-unsupported)=
## What raises

Molecular forces raise for:

- generalized Hartree–Fock (`ghf`) on an all-electron basis, and any complex or
  noncollinear state other than the spinor states of a PAW-LCAO molecule (the
  spinor Kohn–Sham and Hartree–Fock states have their own gradients, above);
- a state that does not reproduce its own energy on the rebuilt integrals;
- the force of a double-factorized `two_body` model: a PAW supercell model that
  drops pairs, a model over complex Bloch orbitals, and a kept set with a
  kept and a dropped eigenvalue less than $10^{-5}$ apart in relative magnitude
  ([above](#forces-crossing));
- the force of a `dlpno-mp2` active space whose PNO truncation cuts inside a
  nearly degenerate block ([above](#forces-dlpno)), and of an MP2 active space whose
  cut falls inside a nearly degenerate block ([above](#forces-near-cut));
- a variational state whose parameters and operator sequence do not prepare the
  state they accompany, a parameter Hessian with a negative curvature beyond its
  noise (or with none above it), and more than 1500 parameters
  ([the Z-vector correction](#forces-lagrangian)).

The force contraction accepts a frozen core of several shells. The limit of
Hartree–Fock frozen-core exchange to cores of closed subshells with stored core
states belongs to the energy and is listed with the other
[open items](#not-yet-available). Nothing falls back to a
different calculation.

(forces-relaxation-run)=
## Relaxation and dynamics

```python
from ase.optimize import BFGS

atoms.calc = Mandacaru(method="rhf",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.25, txt="relax.log")
optimizer = BFGS(atoms, logfile=None)
optimizer.run(fmax=0.05, steps=30)
atoms.calc.write_optimization_summary(atoms, fmax=0.05, optimizer=optimizer)
```

With `txt=` (or `trace=True`) every force evaluation appends its forces, the
force convention and the scheme details to the run log, and
`write_optimization_summary` closes it with the history of energy, maximum force
and net force and ASE's verdict. Scripts for relaxation and dynamics with the
supported methods are in `examples/relaxation/` and
`examples/molecular_dynamics/`.

(forces-symmetry-constraint)=
### Keeping the symmetry

A relaxation that starts in a point group (a molecule) or a space group (a crystal)
can drift out of it through round-off in the forces. `calc.symmetry_constraint()`
returns an ASE constraint that keeps the group. It is opt-in: a calculator that is
never given the constraint returns the same forces as before. Attach it to the atoms
the calculator is attached to, after the calculator (the constraint reads the
structure off it):

```python
from ase.build import molecule
from ase.optimize import BFGS

atoms = molecule("NH3")
atoms.center(vacuum=3.0)
atoms.calc = Mandacaru(method="rhf",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.25)
constraint = atoms.calc.symmetry_constraint()
print(constraint)                      # the group found, with its order
atoms.set_constraint(constraint)
BFGS(atoms, logfile=None).run(fmax=0.05, steps=30)
```

The group is found once, when the constraint is built, with the detection tolerances
of [the symmetry view](#bloch-symmetry) (1e-4 bohr for a molecule's and a crystal's
positions), and held for the whole run. It is never found again, so a step cannot
leave the group for a subgroup unnoticed. The starting positions are not refined: a
structure that is symmetric only to the tolerance keeps the subgroup it has, and
`print(constraint)` (or `constraint.label`) says which group that is. ASE hands the
constraint every force, optimizer step and, in dynamics, every set of momenta, and
the constraint projects each onto the displacements that keep the group. For a force
the projection is

$$
F_A \;\to\; \frac{1}{|G|} \sum_{R \in G} R^{\mathsf T} F_{g_R(A)},
$$

where $g_R(A)$ is the atom that the operation $R$ sends atom $A$ to; a step is
`current + P (new - current)` with the same projection $P$. Exercised so far: BFGS
steps, forces and momenta; a molecular dynamics run and a nudged elastic band are
not. A crystal with a k-reduced mesh already symmetrizes its forces in the
calculation, and that is unchanged.

**What a Cartesian grid carries.** The constraint sees the geometry and never the
grid. The projection is the orthogonal projector onto a linear subspace of the
positions, so a projected force is the exact gradient of the grid's energy restricted
to the symmetric geometries. A real-space grid, though, carries only the operations
that map the grid onto itself: mirrors and 90-degree rotations through grid planes,
and not, for example, a threefold axis. For a group the grid does not carry, the raw
force has a symmetry-breaking part, and the projection discards it. The relaxation
then ends at the stationary point of the grid energy restricted to symmetric
geometries, which is not a stationary point of the raw force. Measured on one case, a
molecule with a synthetic PAW-LCAO dataset on a coarse 0.5 bohr grid: for an
equilateral H$_3^+$ (D3h) the projection discarded 4.18 eV/Å of a raw force of
5.92 eV/Å, while for H$_2$ and for a C2v H$_3^+$ with every atom on a grid node it
discarded round-off (about 1e-13 eV/Å). The ammonia above has a threefold axis, which the
grid does not carry, so expect that discarded part there. No magnitude is claimed for the shipped datasets, a finer
grid or a crystal. A state that breaks the symmetry (a degenerate
ground state with unsymmetric forces) leaves such a part too.

`constraint.discarded_force` tells you how much the projection threw away. It is the
largest per-atom norm of the force part that the last force adjustment removed, in
eV/Å, and `None` before the first force. It is near zero when the raw force already
holds the group, and it is the size of the symmetry-breaking part when it does not, so
a value that is not small says that the grid (or the state) does not carry the group
and that the relaxation is following the restricted energy. A copy of the constraint
shares the value: it reports the last force that any copy adjusted.

**What it refuses.** Nothing is dropped silently. These raise `NotImplementedError`:
a structure whose group is the identity alone ("there is no symmetry to keep"); a
step or a call on positions that no longer hold the group, naming the operation and
the miss; a change of a crystal's cell (a cell filter cannot move the cell); a repeat
into a supercell; a molecule with initial magnetic moments (the group of its nuclei is
not what a moment pattern keeps); and a moment off the z axis without a spin-orbit
calculation. These raise `ValueError`: a basis that is not PAW-LCAO
(geometry optimization trusts only those forces), and a selection or reordering of the
atoms. A magnetic crystal keeps the magnetic group that the calculation's own setup
keeps for its initial moments, collinear or axial according to whether the
calculation has a spin-orbit dataset.

**What it does not do.**

- The run log and `write_optimization_summary` record the calculator's raw forces,
  while ASE converges on the projected ones, so the maximum force in the log can be
  larger than the force ASE tests against `fmax`.
- The constraint has no `todict`, so a trajectory written with `trajectory=` holds the
  frames without it, and a restart attaches the constraint again.
- `atoms.get_number_of_degrees_of_freedom()` counts only the symmetric displacements:
  the constraint removes the others (`3 n` less the dimension of the symmetric
  displacements).

(forces-vasqa-trajectories)=
### VASQA along a trajectory

`vasqa` and `valsqa` search an ansatz at every geometry, so each geometry is its
own chain, and a chain that edits the ansatz can switch architecture between two
neighboring geometries. Three recipes cover a trajectory (all in the PAW-LCAO
basis, whose forces are the ones to trust; each is written out, with its options,
in [the VASQA tutorial](../tutorial/vasqa.md)):

- **Relaxation:** `transfer=True` with a short `transfer_steps` starts each
  geometry from the previous ansatz, optionally on a cold `transfer_temperature`.
  A positive `transfer_steps` lets the chain edit the ansatz, so the architecture
  can still switch between geometries.
- **Molecular dynamics:** `transfer=True` with `transfer_steps=0` freezes the
  architecture and re-relaxes only its angles, so the energy is one smooth branch
  and the NVE energy is conserved up to the integrator's error (H$_2$, 40
  steps of 0.5 fs: a bounded oscillation of 5.79 meV, no jump; a small
  two-orbital system, see the tutorial); `result.transfer["architecture_changed"]`
  counts the switches. A geometry that refuses the carried ansatz runs a full
  `max_steps` search, so keep `max_steps` modest.
- **Nudged elastic band:** one calculator per image with `transfer=True`, each
  interior image starting either from the empty sequence or, built and evaluated in
  order from the reactant, seeded with `transfer_from=` the calculator of the image
  before it (a seed from the reactant alone loses overlap with the distance). On the
  measured band the two starts gave the same barrier to within 0.1 meV, so neither is
  preferred; but neighbor seeding never reached the barrier image there (the step into
  image 4 was refused at an overlap of 0.8618 and the image started empty), so the tie
  does not measure it at the barrier. The tutorial runs both on the collinear proton
  transfer in H$_3^+$ and gives the measurement.

`transfer` is verified on molecules only; on a crystal it is declined where the
matched orbital phases are complex (k-space Bloch orbitals).

`examples/vasqa/03_vasqa_molecular_dynamics.py` and
`examples/vasqa/04_vasqa_neb.py` run the last two.
