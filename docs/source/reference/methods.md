# Methods and capabilities

(methods-table)=
## The methods table

`Mandacaru(method=...)` builds exactly the twelve methods below. Any other name raises
`ValueError` and lists them. The default is `adapt-vqe`. The "quantum", "forces"
and "periodic" columns are the three capability flags in
`mandacaru.specifications.METHODS`; the notes give the run-time conditions the flags
do not carry.

| Method | What it is | Quantum | Forces | Periodic | Notes |
| --- | --- | --- | --- | --- | --- |
| `rhf` | Restricted Hartree-Fock on the real-space grid | no | yes | no | Needs equal alpha and beta populations; an open-shell system raises `ValueError`. `scf_options={"symmetrize": True}` projects its density onto the point group (a constraint; [below](#methods-scf-symmetrize)). |
| `uhf` | Unrestricted Hartree-Fock | no | yes | no | Spin populations come from the electron count and the initial magnetic moments. |
| `ghf` | Generalized (complex spinor) Hartree-Fock | no | yes | no | Analytic forces on a PAW-LCAO molecule, with or without a spin-orbit dataset; an all-electron basis raises `NotImplementedError` at `get_forces()`. |
| `dft` | Kohn-Sham density functional theory | no | yes | yes | Functionals are `lda`, `pbe`, `r2scan`, `hse06`, `pbe+rvv10` and `r2scan+rvv10`. A geometry with a periodic axis runs the crystal solver (see below); `spin=True` or `unrestricted=True` separates the spin channels at equal populations. `hubbard_u=` adds the on-site DFT+U correction to a crystal or to a molecule on a PAW-LCAO basis, energy and analytic forces ([DFT+U](../guide/dft_u.md); [molecules](#dft-u-molecules)). |
| `vqe` | Variational quantum eigensolver with a fixed ansatz | yes | yes | yes | UCCSD by default, or `ansatz={"name": "hva", ...}`. The only method with `energy_levels()`, which deflates the problem the run built; so it keeps the whole operator pool under an active space's `symmetry`. On a crystal, see "Periodic" below. |
| `adapt-vqe` | ADAPT-VQE: the ansatz grows from an operator pool | yes | yes | yes | The default method. Pools are `fermionic`, `singlet` (one parameter for an alpha excitation and its beta partner; closed-shell reference, state vector only), `qubit`, `qeb`, `ceo` (the default), `ceo-ovp`, `spin-orbit` and `spin-orbit-generalized`; on a spinor model (a spin-orbit dataset) the default is `spin-orbit-generalized` and `fermionic`, `singlet`, `qeb`, `ceo` and `ceo-ovp` raise. With an active space's `symmetry` on a molecule, the point group prunes its pool (the only method that does; [below](#methods-pool-pruning)). |
| `subspace-vqe` | Shared-unitary VQE for the lowest `num_states` states | yes | no | no | Levels are bare expectations, not Ritz values of the final subspace. Keeps the whole pool under an active space's `symmetry` ([below](#methods-pool-pruning)). |
| `subspace-adapt-vqe` | ADAPT-VQE over the same shared subspace | yes | no | no | The pool gradient is the weighted sum over all references. Keeps the whole pool under an active space's `symmetry`. |
| `vasqa` | VASQA (Variational Adaptive Stochastic Quantum Algorithm): Markov-chain search over ansatz architectures | yes | yes | yes | The search controls are `max_steps` (default 200), `max_length`, `seed`, `temperature` (a number, or `initial`/`final` with a `"geometric"` or `"logarithmic"` `schedule`), `move_weights` and `position_temperature` (positions are drawn by their importance, which falls along the sequence); `replicas` (with `replica_spacing`) is opt-in. Along a trajectory, `transfer`, `transfer_steps`, `transfer_temperature` and `transfer_from` carry the ansatz between geometries or calculators ([the VASQA tutorial](../tutorial/vasqa.md)). Supports local state-vector simulation, circuit execution (`execute_circuits=True`, `shots`), and chain checkpointing/resumption (`checkpoint=`, `resume=`; a chain records its pool and is refused on another one, [checkpoints](../guide/checkpoints_qpe.md)). Keeps the whole pool of a molecule under an active space's `symmetry`. |
| `valsqa` | VALSQA (Variational Adaptive Learnable Stochastic Quantum Algorithm): the same chain with learned proposals (a pairwise ranker or a graph model) | yes | yes | yes | Uses a trained `proposal_model` when one is supplied and ready; otherwise it falls back to gradient proposals and says so (`result.proposal_reason`). Keeps the whole pool of a molecule under an active space's `symmetry`: its trained model reads the whole pool. |
| `subspace-vasqa` | Subspace-VASQA: Markov-chain architecture search over shared weighted subspace states and Rayleigh–Ritz eigenstate diagonalization | yes | no | yes | Returns ground and excited states (`num_states`, `weights`); supports molecules and periodic crystals (`crystal_orbitals="real-space"`). Local state-vector simulation only. Keeps the whole pool of a molecule under an active space's `symmetry`. |
| `subspace-valsqa` | Subspace-VALSQA: Subspace-VASQA with learned proposal models | yes | no | yes | Combines Subspace-VASQA with a trained `proposal_model` and Rayleigh–Ritz diagonalization. Keeps the whole pool of a molecule under an active space's `symmetry`. |

## The functionals

% BEGIN generated: functional registry

The functionals `xc=` accepts, read from the engine's registry. "Noncollinear" is the
spinor point function, "relativistic exchange" the correction of a spin-orbit dataset,
"TS s_R" the Tkatchenko-Scheffler damping range of `vdw="ts"` ("no": refused), and "MBD beta" the range-separation parameter of `vdw="mbd"` ("no": requires `mbd_beta`).

| `xc` | Point function | Gradient | Meta-GGA | Noncollinear | Relativistic exchange | Screened exchange | rVV10 b | TS s_R | MBD beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lda` | lda | no | no | yes | yes | no | no | 1 | no |
| `pbe` | pbe | yes | no | yes | yes | no | no | 0.94 | 0.83 |
| `reg-pbe` | reg-pbe | yes | no | yes | yes | no | no | 0.94 | 0.83 |
| `rpbe` | rpbe | yes | no | yes | yes | no | no | 0.6 | no |
| `pbesol` | pbesol | yes | no | yes | yes | no | no | 0.81 | 0.76 |
| `r2scan` | r2scan | yes | yes | no | yes | no | no | 1 | 1 |
| `hse06` | hse06 | yes | no | yes | yes | yes | no | 0.96 | 0.85 |
| `b3lyp` | b3lyp | yes | no | yes | no | yes | no | 0.84 | 0.72 |
| `pbe0` | pbe0 | yes | no | yes | no | yes | no | 0.96 | 0.85 |
| `b2plyp` | b2plyp | yes | no | no | no | yes | no | no | no |
| `pbe0-dh` | pbe0-dh | yes | no | no | no | yes | no | no | no |
| `hse06-dh` | hse06-dh | yes | no | no | no | yes | no | no | no |
| `pbe+rvv10` | pbe | yes | no | yes | yes | no | 6.3 | no | no |
| `r2scan+rvv10` | r2scan | yes | yes | no | yes | no | 11.95 | no | no |
| `hse06+rvv10` | hse06 | yes | no | yes | yes | yes | 6.3 | no | no |

% END generated: functional registry

## What the flags do not say

**Plane waves.** The functionals the plane-wave basis builds are `lda`, `pbe`, `r2scan`,
`pbe+rvv10`, `r2scan+rvv10` and `hse06` (`hse06+rvv10` is not among them); any other `xc` with
`basis={"name": "planewave", ...}` raises `NotImplementedError` naming it ([plane waves](../guide/plane_waves.md)).

**Forces.** A `yes` in the forces column is necessary, not sufficient.
`get_forces()` needs `kinetic="spectral"` on a molecule and a state the guide lists
as having a force; otherwise it raises `PropertyNotImplementedError` or
`NotImplementedError`. [Forces, geometry optimization and molecular
dynamics](#forces-available) owns the full list; the conditions per family:

- All-electron HF and Kohn-Sham: analytic stationary forces on the frozen grid.
- PAW-LCAO RHF, UHF and Kohn-Sham (`lda`, `pbe`, `r2scan`, `hse06` and the rVV10
  pairings): the analytic gradient of the converged state, in Rust, with no
  displaced SCF ([PAW-LCAO forces](#forces-paw-lcao)). `precision="float32"` is
  accepted. An unconverged state raises. `r2scan` reads the
  PBE sets with r2SCAN one-center terms ([PAW-LCAO bases](../guide/pseudopotentials.md)),
  and the gradient differentiates those terms.
- PAW-LCAO `dft` on a spin-orbit dataset (`paw_dataset="lda-fr"` or `"pbe-fr"`):
  spinor Kohn-Sham with analytic forces in Rust for `lda`, `pbe`, `pbe+rvv10`,
  `r2scan` and `hse06`. A molecule on such a dataset runs `dft`, `ghf` (spinor
  Hartree-Fock, with analytic forces) and the quantum methods, which build
  a complex generalized-orbital model from the spinor reference. `vqe`,
  `adapt-vqe`, `vasqa` and `valsqa` run there, with the `"spin-orbit-generalized"` pool
  by default for `adapt-vqe` and the `"spin-orbit"` pool for the others (the pools that
  keep the spin of an excitation, `fermionic`, `singlet`, `qeb`, `ceo` and `ceo-ovp`, raise
  `NotImplementedError` naming `spin-orbit`, `spin-orbit-generalized` and `qubit`);
  `subspace-adapt-vqe` runs on its default `"spin-orbit-generalized"` pool, and
  `subspace-vqe`, `subspace-vasqa` and `subspace-valsqa` raise `NotImplementedError` with
  their default pool, naming `spin-orbit-generalized`, which they accept. A frozen core and an active space
  select Kramers pairs of spinors ([the spinor active space](#spinor-active-space)),
  a supplied, loaded or Wannier-downfolded Hamiltonian that mixes alpha and beta
  spin orbitals builds the same spinor model, and `vqe` and `adapt-vqe` have an
  analytic force on it ([the spinor force](#forces-variational-spinor)). `ghf` has an
  analytic force on a PAW-LCAO molecule too.
  `rhf` and `uhf` raise `NotImplementedError` ("spin-collinear Hartree-Fock on a
  spin-orbit dataset needs method='ghf', a variational solver, or 'dft'"). The
  stress of a molecule raises `PropertyNotImplementedError`; `hubbard_u` takes
  `dft` on such a dataset, forces included, and a hybrid (`hse06`) with it raises.
- The quantum methods (`vqe`, `adapt-vqe`, `vasqa`, `valsqa`): on a PAW-LCAO
  basis, an analytic force from the relaxed reduced density matrices of the
  variational state, with the orbital response and the Z-vector correction
  ([forces of a VQE or ADAPT-VQE state](#forces-variational)); a
  double-factorized `two_body` ([its force](#forces-factorized)), a `dlpno-mp2`
  active space ([its force](#forces-dlpno)) and a basis with diffuse shells
  ([their forces](#forces-diffuse)) have conditions of their own. On a circuit device
  (`execute_circuits=True`, `shots > 0`) `vqe` and `adapt-vqe` take the same force
  on the density matrices measured on the device, with a propagated statistical
  error; `vasqa` and `valsqa` have no force there. `precision="float32"` raises
  `ValueError`.

**Periodic.** A geometry with a periodic axis (or `load_crystal=`) is solved by
`dft` (`lda`, `pbe`, `r2scan`, `pbe+rvv10`, `r2scan+rvv10` or `hse06`) and by `vqe`,
`adapt-vqe`, `vasqa`, `valsqa`, `subspace-vasqa` and `subspace-valsqa`. A quantum method
solves the Born-von Karman supercell
of the Gamma-centered `kpts` mesh (the Gamma point alone when `kpts` is left out) with
lattice-summed electrostatics and image-summed HAO, Gaussian or PAW-LCAO orbitals, and reports the
energy per primitive cell. `crystal_orbitals` is `"k-space"` by default (complex Bloch
orbitals with momentum-conserving excitations) or `"real-space"` (the real orbitals of the
supercell). On a PAW-LCAO supercell `get_forces()` is analytic; on an HAO or Gaussian basis it
is a central finite difference of the energy per cell (`vasqa` and `valsqa` need `seed=`), and is
refused when the active space splits an exactly degenerate orbital group. A UPAW-LCAO basis, and a
PAW-LCAO supercell with `hubbard_u` or `precision="float32"`, raise. A PAW-LCAO supercell of a
spin-orbit dataset (`paw_dataset="lda-fr"` or `"pbe-fr"`) is a spinor model on a generalized
Hartree-Fock reference with the `spin-orbit-generalized` pool by default for `adapt-vqe` and the
`spin-orbit` pool for the others; its `get_forces()` is analytic, `band_structure()`, `dos()` and
`pdos()` unfold its generalized Hartree-Fock bands (one channel of spinor bands) and
`get_spectral_function()` resolves its spinor state at the mesh points. `crystal_orbitals="k-space"`
(Bloch spinors) takes the full space with a dense two-body only: with an `active_space` or a
factorized `two_body` it raises `NotImplementedError` naming `"real-space"`. Its
`finite_size_correction()` raises, as do `subspace-vasqa` and `subspace-valsqa` with their
default pool. The
`get_stress()` of a quantum method raises `NotImplementedError` for every basis (see
[the crystal guide](../guide/bloch.md)). `subspace-vqe`, `subspace-adapt-vqe`, `rhf`,
`uhf` and `ghf` raise on a crystal. `dft` forces and stress on a crystal are supported
through `atoms.get_forces()` and `atoms.get_stress()`; the Berry phase, Berry curvature, Chern
number, polarization and anomalous Hall conductivity of a `dft` crystal are
[their own guide](../guide/berry.md). A hybrid (`xc="hse06"`) crystal rotates the occupied
states of each listed k point to the rest of its star, so it runs on a mesh reduced by symmetry
or halved by time reversal; a magnetic spinor hybrid runs on the whole mesh or on the mesh
reduced by its magnetic group (see `symmetry` in the `Mandacaru` docstring and
[the DFT guide](../guide/dft.md)).
`hubbard_u` is accepted for a crystal and for a molecule with `method="dft"` on a PAW-LCAO
basis, with energy and analytic forces ([molecules](#dft-u-molecules)), and a crystal also has
analytic stress; `xc="hse06"` takes it for a collinear molecule or crystal (SCF, forces and, for a
crystal, stress: [the hybrid](#dft-u-hybrid-crystals)). A molecule with another method raises
`ValueError`, and a spinor hybrid or `hubbard_response` on a hybrid raises `NotImplementedError`
(`precision="float32"` runs with `hubbard_u`; the full list is in [DFT+U](../guide/dft_u.md)).

**Excited states.** `get_excitations()` is a post-SCF request on a converged `rhf` or
`uhf` state or on a `dft` state with `xc="lda"`, `"pbe"`, `"r2scan"` or `"hse06"`, with or
without `hubbard_u=` where the ground state accepts it (molecules, closed
or open shell; an open shell gives the spin-conserving excitations of both spins with
`<S^2>` of each root, and takes `spin=None`); a spinor Kohn-Sham reference (a spin-orbit
dataset or noncollinear initial moments) gets its two-component response with `lda` or
`pbe`, or with `hse06` at a Kramers-unpolarized reference (a magnetized spinor reference with a
hybrid raises); `method="ghf"` gets two-component Hartree-Fock (TDHF) roots;
and an insulating `lda` or `pbe` crystal (closed shell, spin-polarized, or spinor, with
or without spin-orbit coupling) gets Bethe-Salpeter excitons, Tamm-Dancoff or, with
`approximation="casida"`, in the coupling form (dense, at most 1500 transitions).
Every other method raises, the rVV10 pairings (`pbe+rvv10`, `r2scan+rvv10`) raise because
the nonlocal kernel is not implemented (and r2SCAN on a spinor reference, for the missing
noncollinear meta-GGA kernel), and `energy_levels()` stays the quantum route.
Giving the calculator `excited_state=` (`rhf`, `uhf`, `ghf` or `dft` on a molecule with a PAW-LCAO
basis) makes `get_potential_energy()` and `get_forces()` those of one root
([Excited states of molecules](../guide/excited_states.md)).

**Real time.** `get_real_time()` is a post-SCF request on a converged molecule with `rhf`,
`uhf` or a `dft` state with `xc="lda"`, `"pbe"`, `"r2scan"` or `"hse06"` (with `hubbard_u=`
for the first three; `hse06` with it raises): it kicks the orbitals and propagates them, and the
returned view holds the dipole trace and its spectra. An insulating crystal, collinear or
spinor (`lda`, `pbe`, `pbe+rvv10`, `r2scan` or `r2scan+rvv10`, with or without `hubbard_u`), is
propagated in the velocity gauge on one k-point per star of the field's little group when its
SCF used symmetry (the whole mesh otherwise, or for another `kpts`; the run log gives the
reason), and
`get_dielectric_function()` gives its frequency-domain response (it also takes a spinor
crystal, with or without spin-orbit coupling). A molecule on
a spin-orbit dataset (a spinor reference) propagates with `lda`, `pbe`, `pbe+rvv10`, `r2scan`,
`r2scan+rvv10` or `hse06` and a density kick; a spin kick and plain `method="ghf"` raise for
it. Fractional occupations and `precision="float32"` raise, so do
a metal or a hybrid crystal, and
every quantum method raises `ValueError`
([Real-time TD-DFT of molecules](../guide/real_time.md)).

**Quantum options on classical methods.** `rhf`, `uhf`, `ghf` and `dft` refuse
`shots`, `execute_circuits`, `backend_provider`, `device`, `backend_options` and
`measurement_budget`, because there is no quantum state to measure.

**Method-specific options.** An option that only some methods use raises
`ValueError` ("method=... does not use: ...") when you give it a non-default value
on another method, so nothing is silently ignored:

| Options | Used by |
| --- | --- |
| `xc`, `smearing`, `periodic_scf_options`, `hubbard_u`, `exxdiv_treatment`, `gygi_baldereschi` | `dft` |
| `kpts` | `dft`, `vqe`, `adapt-vqe`, `vasqa`, `valsqa`, `subspace-vasqa` and `subspace-valsqa` |
| `crystal_orbitals` | `vqe`, `adapt-vqe`, `vasqa`, `valsqa`, `subspace-vasqa` and `subspace-valsqa` (a value other than the default on a molecule also raises, at `run()`) |
| `spin`, `unrestricted` | `dft` and `uhf` |
| `pool` | the quantum methods |
| `taper` | `vqe`, `adapt-vqe`, `subspace-vqe` and `subspace-adapt-vqe` |
| `symmetry_verification` | `vqe` and `adapt-vqe` |
| `seed`, `min_length`, `max_length`, `move_weights`, `temperature`, `length_penalty`, `warm_start`, `replace_start`, `proposal_temperature`, `position_temperature`, `proposal`, `replicas`, `replica_spacing`, `early_reject`, `screen_hamiltonian_terms`, `strip_zero_operators`, `carry_hessian` | the architecture searches: `vasqa`, `valsqa`, `subspace-vasqa` and `subspace-valsqa` |
| `transfer_steps`, `transfer_temperature`, `transfer_from` | the architecture searches (with `transfer=True`) |

Of the search options, `early_reject` skips the reverse pool screening of a delete or
replace proposal already rejected against the transition bound,
`screen_hamiltonian_terms` caps the Hamiltonian Pauli terms used to screen pool
gradients, `strip_zero_operators` removes near-zero angles from the reported circuits
after the chain ends, and `carry_hessian` carries the optimizer's Hessian
approximation across warm-started architecture proposals instead of restarting from
the identity.

A few more conditions are checked against the method:

- `ansatz="hva"` is accepted only with `method="vqe"` and `pool="fermionic"`.
- `pool=` left out resolves by method: `"ceo"` for `adapt-vqe` and `subspace-adapt-vqe`,
  `"fermionic"` for `vqe`, `subspace-vqe`, `vasqa` and `valsqa`
  (the fixed ansatz and the search methods are built on the fermionic excitations); on a
  spinor model (a spin-orbit dataset, a spin-mixing supplied, loaded or downfolded
  Hamiltonian) it is `"spin-orbit-generalized"` for `adapt-vqe` and `subspace-adapt-vqe` and
  `"spin-orbit"` for the other quantum methods, written back so the log's
  `pool:` line states the one that ran. An explicit
  `pool=` always wins, except that `fermionic`, `singlet`, `qeb`, `ceo` and `ceo-ovp` raise on a
  spinor model, and `subspace-vqe`, `subspace-vasqa` and `subspace-valsqa` there raise with their default
  `"spin-orbit"` and are accepted with `pool="spin-orbit-generalized"`.
- `pool="singlet"` is refused where it cannot run: a run that would execute circuits raises
  `ValueError` at construction, so do the four `subspace-*` methods, and `energy_levels()` raises
  `NotImplementedError` at the call
  (every state of a singlet ansatz is a singlet, so the levels would skip the triplets); an open-shell
  reference raises `NotImplementedError` ([the `pool` option](#options-reference)).
- `energy_levels()` raises `ValueError` unless the calculator is `vqe`.
- Architecture-search controls (`max_steps`, `record`, `screen_insertions`,
  `proposal_model`, `replicas`, `replica_spacing`) are accepted only by the architecture searches (`vasqa`,
  `valsqa`, `subspace-vasqa` and `subspace-valsqa`); `proposal_model` only by the learned ones, `valsqa`
  and `subspace-valsqa`.
- The `subspace-*` methods refuse circuit execution (`NotImplementedError`); they
  accept `checkpoint=` and `resume=` ([checkpoints](../guide/checkpoints_qpe.md)).
- `symmetry_verification=True` post-selects measured bit strings, so it applies only where a
  provider returns counts: the Braket provider with `shots > 0`. The Qiskit provider
  (every IBM device) returns expectation values and raises `NotImplementedError` at
  construction; `shots=0` and `taper=True` raise `ValueError`
  ([the option](#options-reference), [what it does to the estimate](#symmetry-verification)).

**Z2 tapering.** `taper=True` removes one qubit per independent Z2 symmetry of the
qubit Hamiltonian, found in Rust on the Hamiltonian as the mapping wrote it. The
particle-number parities that `mapping="parity_reduced"` removes are among them. A
spatial symmetry of the molecule comes on top only when the orbitals carry it. A
Hamiltonian built on a grid carries the point group to the accuracy of its integrals:
the integrals a symmetry forbids are about 1e-10, not zero. The search therefore reads
only the Hamiltonian terms with `|c|` of at least 1e-8 Hartree (the noise cut), and it
does not hide what the cut ignores: the terms below it that break a symmetry found are
dropped, counted, and their 1-norm, which bounds the shift of any eigenvalue, is written
on the run log's `Z2 tapering` line and held in `calc.problem.taper["cut"]`. A run whose
dropped 1-norm exceeds 1e-6 Hartree is refused by name. H2 goes from 4 qubits to 1.
Water in the `HAO` basis (frozen oxygen 1s, six active orbitals, aligned with the grid)
depends on the grid. At a `grid_spacing` of 0.20 Angstrom the restricted Hartree-Fock
state keeps the C2v symmetry and the register goes from 12 qubits to 8: the two number
parities plus two spatial Z2s (the two mirrors), with no term dropped. At 0.35 Angstrom
the state breaks both mirrors and keeps only the twofold axis, and the register goes from
12 qubits to 9: the two number parities plus one spatial Z2 (the cut drops 788 of the
1707 Pauli terms, with a 1-norm of 5.63e-9 Hartree). On the 0.35 Angstrom
grid the one-body operators are invariant under both mirrors to 3e-13, while the
converged Fock matrix is broken by 0.62: the self-consistent state broke a symmetry the
one-body operators keep (why that grid lets it happen is not established). A spatial Z2
is found only when the mean-field orbitals carry the symmetry. The sector is the one that holds the reference
determinant, so the tapered energy equals the untapered Hamiltonian's lowest energy
within that sector, up to the dropped terms, which shift it by at most their 1-norm. That
is a property of tapering: the register holds the reference's symmetry sector, not
necessarily the global ground state. On the 0.20 Angstrom water the lowest state of the
whole number sector (-39.9118 Ha) lies outside the reference's sector, and the tapered
register reaches -39.8403 Ha. What changes:

- The default simulation keeps the number sector: its basis is the image of the number
  sector's determinants in the reference's Z2 sector, so the state vector has the
  sector's size and not the $2^{n-k}$ of the whole tapered register (`sector=False`
  simulates that register). `sector="symmetry"` restricts it further: with
  `taper=True` its Z2 labels are the generators the tapering removed (so the noise cut
  above applies), plus the crystal momentum and point characters the problem carries.
  Without `taper=True`, `sector="symmetry"` runs the same search with the same noise cut:
  it finds the same generators (the same masks) as `taper=True` and, like it, drops the
  symmetry-breaking terms below the cut, counts them and refuses a dropped 1-norm above
  1e-6 Hartree by name ("Z2 symmetry search refused"). The sector does not taper, so the
  register keeps its width; it simulates the Hamiltonian without the dropped terms, and
  reports the count and norm in `calc.problem.symmetry_sector["cut"]` and on the run log's
  `state_vector_backend` line. Water on a 0.35 Angstrom grid has three generators on both
  routes, and `sector="symmetry"` keeps 117 of the number sector's 225 determinants (its
  ground state equals the tapered one, -35.116057796849 Ha, and the Hamiltonian goes from
  1707 to 919 terms). The Hamiltonian-variational ansatz runs on the whole tapered register (`sector=True` with
  `ansatz="hva"` raises `ValueError`, tapered or not, and a tapered problem with a crystal
  momentum or a point symmetry refuses the ansatz by name); `transfer=True` and
  `save_hamiltonian` raise `ValueError`.
- A pool generator that does not commute with the symmetries connects different sectors
  and cannot act in the reference's; it is dropped and counted on the run log's
  `Z2 tapering` line. The `spin-orbit`, `spin-orbit-generalized` and `qubit` pools need the
  untapered register and raise at `run()`.
- The `subspace-*` methods taper their reference determinants too: the excited states
  are the ones in the reference's symmetry sector.
- Reduced density matrices (natural orbitals, volumetric fields) are read from the
  tapered state lifted back to the fermionic register: they are state-vector only and
  raise on a shot-based run. The analytic force of a tapered register on the local
  state vector (`vqe`, `adapt-vqe` and the `subspace-*` roots) runs and equals the
  untapered register's, the double-factorized model included. `measured_rdms()` and the
  device force of a tapered register run on the tapered register (a shot-based run holds
  no state): each string of an RDM element is mapped to it with the same signs as the
  Hamiltonian, and a string that does not commute with a generator is dropped, because
  its expectation in the sector is exactly zero (the elements between orbitals of
  different symmetry are read as that zero). The classical memory stays polynomial in the
  qubit count.
- The state the solver holds has one amplitude per determinant of the tapered basis,
  and `calc.n_qubits` is the tapered width. A Hamiltonian with no symmetry beyond the
  identity runs untapered and the run log says `none found`.

**The symmetry sector.** `sector="symmetry"` spends the same symmetries on the local
state vector instead of on qubits. The basis is the particle-number sector restricted to
the determinants that share the reference's labels (the $Z_2$ parities of the Hamiltonian
found by the search `taper=True` uses, with its noise cut, the total crystal momentum and
the Abelian point characters of a problem that carries them). The register keeps its qubits and its mapping; only the
number of basis states falls, and the run log's `state_vector_backend` line gives both
sizes. It is a state-vector option: `shots > 0`, `ansatz="hva"`, `pool="qubit"`, a
spin-orbit pool on a collinear model and `transfer=True` raise `ValueError` naming the
combination (`taper=True` is allowed: the restriction is then attached to the tapered
register). The spin-orbit pool is accepted on a spinor model (a spin-orbit dataset); on a
collinear model it is refused when the solver is built, so the error comes after the mean
field has run and not in the constructor. And the default `sector=None` never selects it. What it saves depends on what the Hamiltonian
shows: in the measured case, H2 goes from 4 determinants to 2 and water (`HAO` basis,
0.35 Angstrom grid) from 225 to 117; the further reduction on larger molecules needs
orbitals that carry the point-group classes. With the active space's `symmetry` an
`adapt-vqe` run takes the point characters of its orbitals as labels (water on a 0.20
Angstrom grid: 225 to 65), and the methods that keep the whole pool do not (below). The
[options reference](#options-reference) has the counts and what the restricted basis does
not hold.

(methods-pool-pruning)=
**The point group and the pool.** An active space built with `"symmetry": True` prunes the
operator pool of a molecule by its point group, with no option of its own: the operators
whose irrep product is not totally symmetric have a zero gradient at a determinant and are
dropped. Only a ground-state method is pruned, `adapt-vqe`. The methods that look for more
than the lowest state keep the whole pool, so that every irrep stays reachable: `vqe`, whose
`energy_levels()` deflates the problem the run built, and the four `subspace-*` methods.
`vasqa` and `valsqa` keep it whole because their trained model reads the whole pool (their
proposal graph has the pool as nodes). The `subspace-*` excited states still sit in the reference's
$Z_2$ sector under `taper=True` or `sector="symmetry"`; that is the taper's and the
sector's restriction, not the pool's. A spin-orbit molecule is pruned by its double group
(the labels of an Abelian subgroup, `1E1/2` and `2E1/2`; an odd electron count or an
unlabeled spinor prunes nothing; [the spinor labels](#spinor-active-space-symmetry)), and a
crystal keeps its own momentum and point-symmetry pruning. The
count and the reason are in the run log's `pool_point_group` line
([the run log](#run-log-pool-point-group); [active spaces](#active-space-pool-pruning)).

(methods-scf-symmetrize)=
**The symmetrized SCF.** `scf_options={"symmetrize": True}` projects the density of a
restricted or unrestricted Hartree-Fock or Kohn-Sham molecule on the real-space grid onto
its point group at every iteration (an unrestricted state projects each spin density by the
same operations). It is a constraint, not a noise filter: the projected state is the best state
inside the group, and where the symmetric state is a saddle of the unconstrained problem it
lies above the plain one. The 0.35 Angstrom `HAO` water breaks both mirrors in the plain SCF
(-44.153501 Ha); the symmetrized one reaches -44.137097 Ha, 16.4 mHa higher. On a 0.20
Angstrom grid, where the plain state is already symmetric, the two agree to 1.4e-14 Ha. A
spin-broken unrestricted state that also breaks the group (stretched H2, alpha on one atom
and beta on the other) is not refused: its projection is the symmetric, spin-unpolarized
state, higher in energy, and the plain run keeps the broken one. With the option on, the
Fock matrix is also diagonalized one irrep at a time, automatically (the irreps of an Abelian
subgroup of the point group; there is no separate option): on the aligned 0.20 Angstrom `HAO`
water the blocks have 4, 2, 0 and 1 orbitals, so the diagonalization costs 73 (the sum of the
cubes) against 343 for the whole matrix, a count and not a measured time, and the orbitals come
out exactly adapted to the group. A group with no half turn, mirror or inversion, or a Fock matrix that
does not decompose by irrep, is diagonalized whole. The option is off by
default and refused by name for `ghf`, a hybrid functional (`hse06`), a restart with
one-body shifts, the spinor Kohn-Sham methods, PAW molecules, supercells, an unaligned
molecule, a geometry with only the identity (there is no point group to project onto) and a
molecule whose point group is `unresolved` ([the options reference](#options-reference);
[the run log](#run-log-symmetry)). The run log names the group and its order
([the run log](#run-log-reference)).

Every option and its default is in [the options reference](#options-reference).
