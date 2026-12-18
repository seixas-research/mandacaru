(native-calculations)=
# Native calculations

Rust is Mandacaru's only calculation implementation. Python supplies immutable
geometry values, option validation, result views and the ASE interface. There is
no execution selector: a calculation runs in the engine or it raises.

## A calculation without ASE

```python
import numpy as np
from mandacaru import Geometry, Mandacaru

geometry = Geometry(
    numbers=(1, 1),
    positions=np.array([[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]]),
    cell=np.eye(3) * 5,
)
with Mandacaru(
    method="dft", xc="pbe", basis="HAO", grid_spacing=.35,
    parallelization={"threads": 2},
    resources={"memory_limit_bytes": 512 * 1024**2},
) as calculation:
    result = calculation.run(geometry)
    print(result.optimal_energy)  # eV, including nuclear repulsion
    print(result.forces())       # eV / angstrom
```

Positions and cells default to ångströms; `Geometry(..., units="bohr")` accepts
atomic units. Geometry copies its input arrays. `atomic_units=True` on the
calculator selects Hartree for reported energies. Native SCF and optimizer
options use atomic units. Result forces and the ASE protocol always use eV/Å.
For geometry work use a PAW-LCAO basis ([Forces](forces_relaxation.md)).

## With ASE

`Mandacaru` is an ASE calculator, and ASE is a required dependency:

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[2.5,2.5,2.13], [2.5,2.5,2.87]], cell=[5]*3)
atoms.calc = Mandacaru(method="dft", xc="pbe", grid_spacing=.35)
energy = atoms.get_potential_energy()
atoms.calc.close()
```

A standalone `Geometry` can also be passed to `run`. A saved crystal
(`load_crystal=`) already contains the data its Rust solver needs; building a
crystal from atoms sends one request to the Rust setup, which reduces the k mesh,
builds the basis and the PAW spheres, and writes the `setup` block of a saved crystal.

## Hamiltonians are explicit

Ordinary SCF, energy, gradient and snapshot operations do not create a dense
four-index Hamiltonian. Semilocal DFT uses density fields directly. HF exchange
uses pivoted Coulomb Cholesky factors built from selected Poisson columns; HSE06
uses screened factors. `two_body={"method": "cholesky", "tolerance": t}` sets the
largest residual Coulomb diagonal the factorization stops at, in eV (default
`1e-8`). For molecular PAW, signed
one-center and compensation factors remain separate from the smooth Cholesky
factors, and their negative contributions are preserved.

`result.hamiltonian`, `result.save_hamiltonian(path)` and the quantum solvers
request the transformed Hamiltonian explicitly. It is cached in its originating
native state. Low-level snapshots export four-index terms only with
`include_hamiltonian=True`. Dense export can still require O(M⁴) memory.

## Ownership and resource limits

Each calculator owns a resource object, a context, a state and result
references. Its processor layout, `parallelization={"kpts": k, "bands": b,
"threads": t}` ([Parallel layout](#dft-parallel-layout)), never changes a global
worker pool or BLAS setting; the processor count is `k * b * t`, a missing key is
1, and omitted the calculation runs on `{"threads": n}` with `n` from
`MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, then the hardware. The
variational methods use it too, through `threads`: on a large state vector the
Hamiltonian action, the excitation rotations and adjoint gradients of the
product ansatz, and the ADAPT-VQE pool screening split across that many
threads, and every number they return is the same whatever the processor count.
`resources` holds the memory budget, the offload threshold and the scratch
parent only: `resources={"threads": N}` raises `ValueError`, pointing to
`parallelization`. Scratch is created lazily in a unique temporary directory,
optionally beneath `resources={"scratch_dir": ...}`, and closing the calculator
deletes only that directory. There is no automatic `.mandacaru/` workspace.

A result can retain its native state after its calculator is closed; native
memory stays allocated while any owner retains it. The memory limit covers native
buffers and reserved workspaces, not the whole Python process. Exceeding it
raises `MemoryError` and releases temporary allocations.

Scientific configuration is fixed when the calculator is constructed. Create a
new calculator to change the method, basis or functional. A supplied native model
retains its original context, so configure that context at its origin:
`native_model` together with `parallelization` or `resources` raises `ValueError`.

(native-coverage)=
## Coverage

| Calculation | Native support | Limits |
| --- | --- | --- |
| Molecular mean field | RHF, UHF, GHF | Gradients need real collinear orbitals and spectral kinetic energy; GHF has analytic forces on a PAW-LCAO molecule, none on an all-electron basis |
| Molecular PAW | HF, semilocal Kohn–Sham and variational methods, exact valence one-center terms, RHF/UHF/KS forces, smooth fields and augmentation-charge accounting; on a spin-orbit dataset (`lda-fr`, `pbe-fr`), spinor (noncollinear) Kohn–Sham with the PAW spin-orbit projector term for `lda`, `pbe`, `pbe+rvv10`, `r2scan` and `hse06`, with analytic forces; the reference state is a `ghf`-shaped spinor state carrying the functional | Frozen-core exchange for an empty core or closed subshells whose states the dataset stores (a partially filled subshell refuses Hartree–Fock; the screened hybrid takes an empty or single closed-1s core only); a molecule on a spin-orbit dataset runs `dft`, `ghf` and the quantum methods (`rhf` and `uhf` raise `NotImplementedError`) and takes DFT+U with a semilocal functional (`hse06` with `hubbard_u` raises by name); spinor Hartree–Fock forces need unit occupations; no stress for a molecule |
| Molecular DFT | `lda`, `pbe`, `r2scan`, `hse06`, `pbe+rvv10`, `r2scan+rvv10` | Forces: analytic for all-electron and PAW-LCAO bases (HSE06 and the rVV10 pairings included, [Forces](forces_relaxation.md)) |
| Molecular excited states | Linear-response TD-DFT (`lda`, `pbe`, `r2scan`, the rVV10 pairings, `hse06`, with or without DFT+U; `hse06` with `hubbard_u` raises by name) and CIS/TDHF, closed shell and open shell, with the transition density as a volumetric field and, for `lda` and `pbe`, the one-center exchange-correlation diagnostic beside the Hartree one; the two-component response of a spinor reference with `lda`, `pbe`, `r2scan` and the rVV10 pairings, with `hse06` at a Kramers-unpolarized reference, and of two-component Hartree–Fock (TDHF), Casida on a magnetized one included (a dense solve where both spins flip); the energy and analytic forces of one excited state (`excited_state=`) | A spinor reference with a hybrid at a magnetized reference raises; a crystal takes only the insulating Bethe-Salpeter route of `get_excitations` (Tamm-Dancoff, or the coupling form with `approximation="casida"`); `excited_state=` needs a PAW-LCAO basis, and the forces of a magnetized spinor reference need no spin-orbit dataset and, with a gradient functional, a minority spin; a spinor `hse06` state has them at a Kramers-unpolarized reference, and a `ghf` state under the same rules ([Excited states](excited_states.md)) |
| Periodic DFT in plane waves | LDA, PBE, r²SCAN, their rVV10 pairings, HSE06 and HSE06 with rVV10 in a basis of plane waves (`basis={"name": "planewave", "cutoff_energy": ...}`), with the PAW-LCAO datasets: collinear spin, a spin-orbit (`-fr`) dataset as a spinor (energy, forces and stress, r²SCAN and HSE06 included), the reduced k mesh (HSE06 too), DFT+U, bands (HSE06 too) and densities of states, volumetric densities, saved states, k-point lanes, `float32`, analytic forces and stress at the fixed set of plane waves, and a molecule in its box on the truncated Coulomb kernel ([plane waves](plane_waves.md)) | Cell relaxation needs a cutoff at which the stress is converged (the run log warns below it); the forces and stress of a spinor crystal, HSE06 on a spinor crystal or on a group of ranks, and every analysis of an orbital crystal (Wannier, Berry, response, charges) raise by name; `"family": "UPAW-LCAO"` reads the unitary datasets |
| Periodic DFT | LDA, PBE, r²SCAN, HSE06 (on the whole k mesh, its time-reversal half, or the mesh reduced by the space group, or by the magnetic group for a magnetic spinor crystal; [DFT](dft.md)) and rVV10 pairings, occupations, spectra, analytic forces and stress (Rust, rVV10 included); DFT+U on one `d` or `f` shell per element (Dudarev or Liechtenstein, fully localized limit, linear-response U, on a symmetry-reduced k mesh; analytic forces and stress, also on the screened hybrid `hse06` for an unpolarized, spin-polarized or antiferromagnetic crystal, on the whole mesh, its time-reversal half or a reduced mesh; [DFT+U](dft_u.md)) | The crystal is built entirely in Rust; DFT+U with `hse06` is open for a spinor (spin-orbit) crystal and raises by name there, as do `hubbard_response`, excited states, real time and Wannier or cRPA on a hybrid with `hubbard_u`; DFT+U runs at `precision="float32"` too, with the shell matrices kept in `float64` |
| Quantum methods | UCCSD and HVA VQE, fermionic/singlet-adapted/qubit/QEB/CEO/spin-orbit/generalized spin-orbit ADAPT, shared subspace searches, VASQA and VALSQA with their ranker and graph proposal models, Z2 tapering and the double-factorized two-body representation, with analytic forces on a molecule (the dense force at truncation 0, the exact derivative of the truncated operator on every molecular route; [the forces guide](forces_relaxation.md)) | The `singlet` pool needs a closed-shell reference and the state vector (a circuit run raises at construction; an open-shell reference, a subspace method and `energy_levels()` raise by name); a spin-orbit molecule or supercell runs the quantum methods on its spinor (GHF) model, with the `spin-orbit-generalized` pool by default for `adapt-vqe` (and for `subspace-adapt-vqe`, on a molecule) and the `spin-orbit` pool for the others; `subspace-vqe` (on a molecule), `subspace-vasqa` and `subspace-valsqa` raise there with their default pool and need `pool="spin-orbit-generalized"`; other ansätze are not available; the force of a double-factorized model raises on a PAW supercell that drops pairs, over complex Bloch orbitals, and where a kept and a dropped eigenvalue of a Cholesky leaf are less than 1e-5 apart in relative magnitude; the forces of a quantum method on a crystal are analytic on a PAW-LCAO supercell (that of a spin-orbit dataset included) and central finite differences on an HAO or Gaussian basis, and its stress raises; a spin-orbit supercell has its unfolded spinor bands, its spectral function at the mesh points and Bloch spinors under `crystal_orbitals="k-space"`, while its finite-size corrections and its k-space orbitals with an active space or a factorized two-body raise by name |
| Correlation | Closed-shell and open-shell MP2/FNO active spaces, thresholds, frozen cores and correlating-pair constraints | `dlpno-mp2` is closed shell only and takes `pno_cutoff`, `full_domains` and `amplitude_tolerance` ([active spaces](active_space.md)); its force exists at force-grade settings only (`pno_cutoff` 0, `full_domains` true, `amplitude_tolerance` at most 1e-12, no frozen orbitals) and raises otherwise ([the force](forces_relaxation.md)); correlating pairs do not combine with symmetry-preserving selection |
| Persistence | Native JSON and Parquet Hamiltonians, native Parquet pseudopotential datasets, crystals and completed checkpoints; the Parquet container, Snappy and ZSTD decoding and ZSTD encoding are in Rust, with no Python Parquet package ([Parquet files](#native-parquet)) | Parquet files with nulls, nested columns or GZIP, Brotli and LZ4 pages raise; provider job lifecycle integration remains incomplete |

Unsupported combinations raise errors. What is planned but not yet available is
collected in [not yet available](#not-yet-available), and
[the engine page](../development/engine.md) records the contracts and safeguards
behind these calculations. The Python layer is validation, hand-off, result views
and log tables. The finite-difference forces of a quantum method on an HAO or
Gaussian crystal run in the engine from one request. A complete exchange–correlation
catalog is not enabled. A checkpoint
supplies a compatible warm start and, for SLSQP and BFGS, the optimizer's
curvature estimate ([checkpoints](checkpoints_qpe.md)); it does not restore a
partially completed iteration.

(native-parquet)=
## Parquet files

Hamiltonian caches and pseudopotential datasets are Parquet files that
`mandacaru-parquet` reads and writes itself; Mandacaru neither declares nor imports
`fastparquet`, `pandas` or `pyarrow`. The `engine=` and `codec=` keywords of
earlier releases are gone with no alias (they raise `TypeError`); `compression=`
accepts `zstd`, `uncompressed` and `none`.

- **Reads.** Data pages of version 1 and 2, dictionary pages, and UNCOMPRESSED,
  Snappy and ZSTD pages. Anything else raises `ValueError` naming the feature: a
  null (the previous reader returned NaN), a nested column, a GZIP, Brotli or LZ4
  page (re-save with zstd), an encrypted file, sizes that do not match.
- **Writes.** REQUIRED columns, PLAIN encoding, zstd at its fastest level (the only
  one the engine implements), a CRC32 per page. A file can therefore be larger
  than one written with libzstd at level 3. Parquet saves are atomic.
  A NaN in a pseudopotential table is stored as a real NaN, not as a null.
- **Hamiltonian entries.** The footer's key/value text is compact JSON. A missing
  format, version or qubit count raises, as does format version 0; a missing
  mapping is `jordan_wigner`.
- **Library.** The installed pseudopotential library is regenerated in dataset
  format 4 (the reader also takes format 3; [formats and core states](#paw-lcao-format-versions));
  a file of an older format is refused by name.

[Hamiltonian caching](hamiltonian_cache.md) and
[PAW-LCAO bases](pseudopotentials.md) describe the two file kinds.

## Developer entry points

No crate but `mandacaru-python` has a Python dependency. `mandacaru-math` owns grids,
FFTs, reciprocal operators and eigensolvers, and `mandacaru-models` owns the canonical
functional definitions. Molecular, periodic and quantum solvers use those shared
layers. `mandacaru-python` validates arrays and transfers ownership at the PyO3
boundary.

Periodic setup sends small JSON metadata and typed NumPy buffers. Arrays are
copied once into checked Rust allocations before detached work, and returned
snapshots own independent arrays. See [architectural
checks](../development/architecture.md).
