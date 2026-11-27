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
| `rhf` | Restricted Hartree-Fock on the real-space grid | no | yes | no | Needs equal alpha and beta populations; an open-shell system raises `ValueError`. |
| `uhf` | Unrestricted Hartree-Fock | no | yes | no | Spin populations come from the electron count and the initial magnetic moments. |
| `ghf` | Generalized (complex spinor) Hartree-Fock | no | yes | no | Analytic forces on a PAW-LCAO molecule, with or without a spin-orbit dataset; an all-electron basis raises `NotImplementedError` at `get_forces()`. |
| `dft` | Kohn-Sham density functional theory | no | yes | yes | Functionals are `lda`, `pbe`, `r2scan`, `hse06`, `pbe+rvv10` and `r2scan+rvv10`. A geometry with a periodic axis runs the crystal solver (see below); `spin=True` or `unrestricted=True` separates the spin channels at equal populations. `hubbard_u=` adds the on-site DFT+U correction to a crystal or to a molecule on a PAW-LCAO basis, energy and analytic forces ([DFT+U](../guide/dft_u.md); [molecules](#dft-u-molecules)). |
| `vqe` | Variational quantum eigensolver with a fixed ansatz | yes | yes | yes | UCCSD by default, or `ansatz={"name": "hva", ...}`. The only method with `energy_levels()`. On a crystal, see "Periodic" below. |
| `adapt-vqe` | ADAPT-VQE: the ansatz grows from an operator pool | yes | yes | yes | The default method. Pools are `fermionic`, `qubit`, `qeb`, `ceo` (the default), `ceo-ovp`, `spin-orbit` and `spin-orbit-generalized`; on a spinor model (a spin-orbit dataset) the default is `spin-orbit-generalized` and `fermionic`, `qeb`, `ceo` and `ceo-ovp` raise. |
| `subspace-vqe` | Shared-unitary VQE for the lowest `num_states` states | yes | no | no | Levels are bare expectations, not Ritz values of the final subspace. |
| `subspace-adapt-vqe` | ADAPT-VQE over the same shared subspace | yes | no | no | The pool gradient is the weighted sum over all references. |
| `vasqa` | VASQA (Variational Adaptive Stochastic Quantum Algorithm): Markov-chain search over ansatz architectures | yes | yes | yes | The search controls are `max_steps` (default 200), `max_length`, `seed`, `temperature` and `move_weights`; `replicas` (with `replica_spacing`) is opt-in ([the VASQA tutorial](../tutorial/vasqa.md)). Supports local state-vector simulation, circuit execution (`execute_circuits=True`, `shots`), and chain checkpointing/resumption (`checkpoint=`, `resume=`). |
| `valsqa` | VALSQA (Variational Adaptive Learnable Stochastic Quantum Algorithm): the same chain with learned proposals (a pairwise ranker or a graph model) | yes | yes | yes | Uses a trained `proposal_model` when one is supplied and ready; otherwise it falls back to gradient proposals and says so (`result.proposal_reason`). |
| `subspace-vasqa` | Subspace-VASQA: Markov-chain architecture search over shared weighted subspace states and Rayleigh–Ritz eigenstate diagonalization | yes | no | yes | Returns ground and excited states (`num_states`, `weights`); supports molecules and periodic crystals (`crystal_orbitals="real-space"`). Local state-vector simulation only. |
| `subspace-valsqa` | Subspace-VALSQA: Subspace-VASQA with learned proposal models | yes | no | yes | Combines Subspace-VASQA with a trained `proposal_model` and Rayleigh–Ritz diagonalization. |

## The functionals

% BEGIN generated: functional registry

The functionals `xc=` accepts, read from the engine's registry. "Noncollinear" is the
spinor point function, "relativistic exchange" the correction of a spin-orbit dataset,
"TS s_R" the Tkatchenko-Scheffler damping range of `vdw="ts"` ("no": refused).

| `xc` | Point function | Gradient | Meta-GGA | Noncollinear | Relativistic exchange | Screened exchange | rVV10 b | TS s_R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lda` | lda | no | no | yes | yes | no | no | 1 |
| `pbe` | pbe | yes | no | yes | yes | no | no | 0.94 |
| `r2scan` | r2scan | yes | yes | no | no | no | no | 1 |
| `hse06` | hse06 | yes | no | yes | no | yes | no | no |
| `pbe+rvv10` | pbe | yes | no | yes | yes | no | 6.3 | no |
| `r2scan+rvv10` | r2scan | yes | yes | no | no | no | 11.95 | no |

% END generated: functional registry

## What the flags do not say

**Forces.** A `yes` in the forces column is necessary, not sufficient.
`get_forces()` needs `kinetic="spectral"` on a molecule and a state the guide lists
as having a force; otherwise it raises `PropertyNotImplementedError` or
`NotImplementedError`. [Forces, geometry optimization and molecular
dynamics](#forces-available) owns the full list; the conditions per family:

- All-electron HF and Kohn-Sham: analytic stationary forces on the frozen grid.
- PAW-LCAO RHF, UHF and Kohn-Sham (`lda`, `pbe`, `r2scan`, `hse06` and the rVV10
  pairings): the analytic gradient of the converged state, in Rust, with no
  displaced SCF ([PAW-LCAO forces](#forces-paw-lcao)). `precision="float32"` is
  accepted. An unconverged state raises.
- PAW-LCAO `dft` on a spin-orbit dataset (`paw_dataset="lda-fr"` or `"pbe-fr"`):
  spinor Kohn-Sham with analytic forces in Rust for `lda`, `pbe`, `pbe+rvv10`,
  `r2scan` and `hse06`. A molecule on such a dataset runs `dft`, `ghf` (spinor
  Hartree-Fock, with analytic forces) and the quantum methods, which build
  a complex generalized-orbital model from the spinor reference. `vqe`,
  `adapt-vqe`, `vasqa` and `valsqa` run there, with the `"spin-orbit-generalized"` pool
  by default for `adapt-vqe` and the `"spin-orbit"` pool for the others (the pools that
  keep the spin of an excitation, `fermionic`, `qeb`, `ceo` and `ceo-ovp`, raise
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
`ValueError`, and a spinor hybrid, `hubbard_response` on a hybrid, or `precision="float32"` raises
(`NotImplementedError` for the first two, `ValueError` for the last; the full list is in
[DFT+U](../guide/dft_u.md)).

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
Giving the calculator `excited_state=` (`rhf`, `uhf` or `dft` on a molecule with a PAW-LCAO
basis) makes `get_potential_energy()` and `get_forces()` those of one root
([Excited states of molecules](../guide/excited_states.md)).

**Real time.** `get_real_time()` is a post-SCF request on a converged molecule with `rhf`,
`uhf` or a `dft` state with `xc="lda"`, `"pbe"`, `"r2scan"` or `"hse06"` (with `hubbard_u=`
for the first three; `hse06` with it raises): it kicks the orbitals and propagates them, and the
returned view holds the dipole trace and its spectra. An insulating crystal (`lda`, `pbe` or
`r2scan`, with or without `hubbard_u`) is propagated in the velocity gauge, and
`get_dielectric_function()` gives its frequency-domain response (it also takes a spinor
crystal, with or without spin-orbit coupling, which `get_real_time()` refuses). A molecule on
a spin-orbit dataset (a spinor reference) propagates with `lda`, `pbe` or `hse06` and a density
kick; r2SCAN, a spin kick and plain `method="ghf"` raise for it. The rVV10
pairings, fractional occupations and `precision="float32"` raise, so do
a metal, a hybrid or an rVV10 crystal and (in `get_real_time()` only) a spinor crystal, and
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
| `kpts` | `dft`, `vqe`, `adapt-vqe`, `vasqa` and `valsqa` |
| `crystal_orbitals` | `vqe`, `adapt-vqe`, `vasqa` and `valsqa` (a value other than the default on a molecule also raises, at `run()`) |
| `spin`, `unrestricted` | `dft` and `uhf` |
| `pool` | the quantum methods |
| `taper` | `vqe`, `adapt-vqe`, `subspace-vqe` and `subspace-adapt-vqe` |
| `seed`, `min_length`, `max_length`, `move_weights`, `temperature`, `length_penalty`, `warm_start`, `replace_start`, `proposal_temperature`, `proposal`, `replicas`, `replica_spacing` | `vasqa` and `valsqa` |

A few more conditions are checked against the method:

- `ansatz="hva"` is accepted only with `method="vqe"` and `pool="fermionic"`.
- `pool=` left out resolves by method: `"ceo"` for `adapt-vqe` and `subspace-adapt-vqe`,
  `"fermionic"` for `vqe`, `subspace-vqe`, `vasqa` and `valsqa`
  (the fixed ansatz and the search methods are built on the fermionic excitations); on a
  spinor model (a spin-orbit dataset, a spin-mixing supplied, loaded or downfolded
  Hamiltonian) it is `"spin-orbit-generalized"` for `adapt-vqe` and `subspace-adapt-vqe` and
  `"spin-orbit"` for the other quantum methods, written back so the log's
  `pool:` line states the one that ran. An explicit
  `pool=` always wins, except that `fermionic`, `qeb`, `ceo` and `ceo-ovp` raise on a
  spinor model, and `subspace-vqe`, `subspace-vasqa` and `subspace-valsqa` there raise with their default
  `"spin-orbit"` and are accepted with `pool="spin-orbit-generalized"`.
- `energy_levels()` raises `ValueError` unless the calculator is `vqe`.
- Architecture-search controls (`max_steps`, `record`, `screen_insertions`,
  `proposal_model`, `replicas`, `replica_spacing`) are accepted only by `vasqa` and `valsqa`; `proposal_model`
  only by `valsqa`.
- The `subspace-*` methods refuse circuit execution and `checkpoint=`/`resume=`
  (`NotImplementedError`).

**Z2 tapering.** `taper=True` removes one qubit per independent Z2 symmetry of the
qubit Hamiltonian, found in Rust on the Hamiltonian as the mapping wrote it. The
particle-number parities that `mapping="parity_reduced"` removes are among them; the
spatial symmetries of the molecule come on top (water in a minimal basis goes from 12
qubits to 8). The sector is the one that holds the reference determinant, so the
energy equals the untapered one to the optimizer's tolerance. What changes:

- The simulation is on the whole tapered register, so `sector=True` raises
  `ValueError` (the default `sector=None` resolves to `False`). `ansatz="hva"`,
  `transfer=True` and `save_hamiltonian` raise `ValueError` too.
- A pool generator that does not commute with the symmetries connects different sectors
  and cannot act in the reference's; it is dropped and counted on the run log's
  `Z2 tapering` line. The `spin-orbit`, `spin-orbit-generalized` and `qubit` pools need the
  untapered register and raise at `run()`.
- The `subspace-*` methods taper their reference determinants too: the excited states
  are the ones in the reference's symmetry sector.
- Reduced density matrices (natural orbitals, volumetric fields) are read from the
  tapered state lifted back to the fermionic register, which has `2**n` amplitudes:
  they are state-vector only and raise on a shot-based run. Forces are not available on
  a tapered register (`get_forces()` raises).
- `result.state()` is the state of the tapered register, and `calc.n_qubits` its
  width. A Hamiltonian with no symmetry beyond the identity runs untapered and the run
  log says `none found`.

Every option and its default is in [the options reference](#options-reference).
