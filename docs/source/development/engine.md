# The native engine: contracts and safeguards

One Rust computational engine owns the numerics. Python supplies the public
interface, array conversion, ASE integration, visualization and the adapters for
external services. Every numerical routine has one implementation, with no Python
fallback and no alternative-backend alias. This page records the contracts that the
engine's code keeps, for contributors; [the architecture](architecture.md) states
the layers and the boundary, [the native calculations guide](../guide/native_engine.md)
states what each calculation supports, and [the not-yet-available
table](../reference/not_yet_available.md) lists what raises.

Scientific behavior is checked against independent reference cases, analytic
limits, derivative checks and the ASE examples. A routine that replaces another
must reproduce the number it replaces, or the change records why the number moved
and what independent check justifies it. An unsupported feature raises; it never
selects an unrelated calculation.

## Functional implementation contract

The exposed XC choices are `lda`, `pbe`, `r2scan`, `hse06`, `pbe+rvv10` and
`r2scan+rvv10`. Point evaluations return the energy density and its derivatives
with respect to the spin densities, the three gradient contractions and the two
kinetic-energy densities. A meta-GGA is never enabled in an SCF by substituting a
fixed kinetic-energy density. A molecular meta-GGA takes its density gradient from
the orbitals (`2 sum D phi grad phi`, the partial core by the grid), the same
gradients that build tau, so that a one-orbital density is exactly iso-orbital; its
Fock matrix and analytic force carry the matching flux term, and the divergence of
the flux is not subtracted from the potential. A screened hybrid also needs its
short-range exact-exchange operator.

Nonlocal correlation uses the same discrete kernel in its energy and potential.
An approximate replacement is never labeled as the requested functional. The XC
kernels are written from the scientific equations; no external implementation
source or parameter table is copied into them, and the scientific references stay
with the code. The rVV10 pairings are not a catalog of nonlocal functionals, and
a different nonlocal functional needs its own kernel definition and validation.

The XC layer is organized as follows.

- The spin point API covers LDA, PBE, r²SCAN and the HSE06 semilocal contribution.
  Rust computes forward analytic partials of its own expressions. HSE06 screening
  uses exact erfc quadrature, and the molecular SCF includes the short-range
  exact-exchange matrix and its gradient action. r²SCAN includes the kinetic
  densities, their matrix terms and their gradient action.
- rVV10 owns its cardinal interpolation, analytic reciprocal kernel,
  symmetry-averaged aliases, convolution energy and variational partials. Both
  molecular pairings take part in the SCF and in stationary gradients.
- The Python spin-XC, exchange-hole and nonlocal-correlation modules are array and
  result adapters over Rust. Canonical XC names are required in the native and
  the Python dispatch.
- Validation uses independent exact quadrature, finite differences of the partials,
  spin interchange, the periodic and isolated nonlocal field response, memory-budget
  failures, and stationary molecular forces against total-energy displacements.

## Variational solvers

- The energy gradient of a product ansatz is a native adjoint sweep through the
  unitary operators, compared in the tests with forward derivatives and finite
  differences for noncommuting generators.
- Energy derivatives use the normalized Rayleigh residual with the identity
  contribution separated before the Hamiltonian action, so that a large constant
  offset in the total energy does not cost gradient accuracy. Near stationarity,
  BFGS and L-BFGS use the approximate-Wolfe step test of
  [Hager and Zhang](https://www.math.lsu.edu/~hozhang/papers/cg_compare.pdf). Step
  acceptance is distinct from successful termination, which still requires the
  requested maximum-gradient tolerance.
- ADAPT keeps the best parameters when an inner optimizer fails and continues
  growth within the requested budget; only its outer convergence criteria decide
  success. Inner failures stay available through `result.optimizer_failures`.
  Checkpoint serialization keeps small Pauli coefficients instead of applying a
  simplification cutoff.
- Sequential deflation includes overlap penalties and reports bare physical
  energies.
- VASQA performs bounded insertion, deletion and replacement edits. The proposal
  mass includes every edit that leads to the same architecture. A completed chain
  does not certify eigenstate convergence: `result.completed` and `result.converged`
  report distinct facts.
- VALSQA graph proposals train and score in Rust: a term/qubit factor graph with two
  message-passing layers, a state-conditioned scoring head and a within-state
  first-choice loss. `analysis.proposals.fit` reads the recorded observations and
  writes the model archive and its held-out assessment. A model is ready only with
  at least three informative held-out groups, a mean within-state Spearman
  improvement of 0.05 over the gradient baseline, and wins in a strict majority of
  those groups; otherwise the saved model is explicitly unready. The search uses
  learned scores only when the model is ready, mixed with a positive gradient share
  to preserve reverse support, and a model stays fixed throughout a chain.
  `result.proposal_ready` and `result.proposal_reason` expose the decision.
- Circuit execution sends the native Pauli-rotation schedule to Qiskit, Braket or
  Cirq. Raw states or Pauli measurements return to Rust for the energy contraction,
  the parameter-shift derivatives, the ADAPT pool screening and the optimization.
  Shot ADAPT measures merged commutator observables; its reference-determinant
  screening is analytic. Aer supplies the noise models of the IBM fake devices. The
  state retained from a shot run is the ideal circuit state, not a measured device
  state.

## Active spaces and MP2

Closed-shell MP2 active-space ranking runs in Rust with rectangular Coulomb-factor
contractions. Energy selection, occupation thresholds and explicit frozen cores
build the reduced model without a full source-MO tensor. Rotations are owned by the
native model and are applied to the density fields of single-state and
shared-subspace results. Local MP2 owns Boys localization, the PAO domains, the PNO
truncation and the coupled amplitude equations, and its full-domain, zero-cutoff
limit reproduces the canonical MP2 energies and densities. Symmetry selection keeps
whole orbital multiplets. Open-shell MP2 ranking on a UHF reference and the
correlating-pair constraints are native too; [the active-space
guide](../guide/active_space.md) lists what is refused.

## Molecular geometry response

Molecular variational forces run in Rust and are analytic (PAW-LCAO and NAO-AE only): the
state's spin-summed reduced density matrices, relaxed for the response of the
canonical Hartree-Fock orbitals (CPHF), the MP2 natural orbitals and the MP2
amplitudes, are contracted once with the derivative integrals. A finite-difference
route (displaced SCF, selection and fixed-pivot Hamiltonian) survives only as a test
oracle, and the analytic force matches it on every component, with one open
exception: a truncated unrestricted ansatz whose active space cuts the exact
zero-occupation cluster of natural orbitals (linear H₃: 20.1 meV/Å of 15.4 eV/Å,
0.13 %; a symmetry-protected pair is exact; the cause is open and it is not the
deterministic orbital frame). The references covered are closed-shell and unrestricted
Hartree-Fock, the latter with its open-shell MP2 natural orbitals, and the spinor
Hartree-Fock reference of a spin-orbit molecule ([the spinor
force](#forces-variational-spinor)). A Kohn-Sham or fractional-occupation reference
raises, and so does a `dlpno-mp2` active space
unless its settings are force grade (`pno_cutoff` 0, full domains,
`amplitude_tolerance` at most 1e-12, no frozen orbitals) and a closed-shell MP2
active space whose cut falls inside a nearly degenerate block of natural orbitals.
A double-factorized two-body model has the derivative of its truncated operator on
the state-vector, device and subspace routes, and the force builds no four-index
tensor on the molecular route ([the forces guide](#forces-factorized),
[Scalability](#scalability-force-memory)). On a circuit device the force contracts
the density matrices measured on the device, measures the parameter Hessian for the
residual-gradient (Z-vector) correction, and reports a first-order statistical error
that includes the noise of the Hessian's energies; a curvature within five of its
standard errors of zero raises by name, and the measurement budget refuses the extra
circuits before any job ([the forces guide](../guide/forces_relaxation.md)). A
retained PAW setup rebuilds its geometry without reloading datasets.

Stationary PAW-LCAO forces (RHF, UHF and Kohn-Sham: LDA, PBE, r²SCAN, HSE06 and the
rVV10 pairings, Fermi-Dirac occupations included) are analytic in Rust, with no
displaced SCF; the terms, the stationarity check and the refusals are in
[the forces guide](../guide/forces_relaxation.md). The force of a molecule with
`hubbard_u` carries the DFT+U term, the derivative of the +U energy through the
shell projections of the moving atom (`hubbard/projection`), and matches a central
difference of the +U energy for the Dudarev and Liechtenstein forms, restricted and
spin-polarized; a Hartree-Fock gradient of such a molecule raises.

The ASE adapter projects a free molecule's forces on its internal directions and
records its force convention in the text output; the unprojected Cartesian response
stays available from the result. Geometry transfer matches the occupied and virtual
orbital domains, carries the generator signs and parameters, and reoptimizes the seed
against the new Hamiltonian before deciding whether to retain it. The seed
relaxation is reported separately from the ansatz growth. A small immutable handover
owns only the source basis, the active orbital coefficients, the operator labels and
the parameters. The previous integral cache and quantum workspace are released before
the next calculation is constructed, unless the caller retains its previous result.

The public optimizer default is SLSQP with 2000 iterations and tolerance `1e-12`.
With `shots > 0` the default is instead the strict two-evaluation form of SPSA
(`track_best=False`, maxiter 100, so `2 * maxiter + 1` energy evaluations, each one
job on a processor), and SLSQP, BFGS, L-BFGS and CG are refused there because they
difference a sampled energy at tiny steps. Default ADAPT stopping criteria are a
maximum gradient of `1e-3` Ha and an energy change of `1e-3` eV; an explicitly
supplied criterion dictionary enables only its specified keys. User-supplied
budgets and tolerances are preserved.

## Two-body storage and precision

The two-electron tensor of a molecular model is one native type, `TwoBody`
(`mandacaru-molecular/src/two_body.rs`), read through one accessor. Real orbitals
store it packed in eight-fold form (about `n^4 / 8` real numbers); complex Bloch
orbitals, spinor models and any supplied tensor stay dense. A reader that needs a
dense slice (the Python `two_body` and `eri_mo` arrays, MP2 natural orbitals, the
factorized measurement) expands it under the memory budget. The packed values are
the transform's own, so a model changes only at round-off (1e-17 Ha in the Pauli
coefficients); the stored tensor is smaller, and no lower peak memory of a run is
claimed. A molecule's active space built with `symmetry` stores the tensor per
point-group irrep (`TwoBody::Blocked`, one packed triangle per irrep of an orbital
pair) when the group holds for the orbitals and the left-out elements are measured
below 1e-8 Ha. The selection rule is the one `BlockRule` of `mandacaru-algebra`,
shared with the crystal momentum of a Bloch model, so the Hamiltonian build has no
loop of its own for either.

Molecular `precision="float32"` keeps the sampled orbitals in native `float32`
buffers. One-body matrices, integral accumulation and FFT workspaces stay in
`float64`. Temporary accumulation views share the calculation budget and release
their reservations on exit, and displaced molecular setups keep the selected storage
precision. The PBE/DZP water energies of the two storage choices differ by less than
one micro-eV. Periodic complex orbital samples also support compact `complex64`
storage; Bloch matrices and SCF accumulation stay in `float64`, and input snapshots
keep the selected storage precision.

## Periodic crystals

The periodic r²SCAN code takes its density gradient as the spectral derivative of
the sampled density, while the molecular code builds it from the orbitals by the
product rule. The spectral gradient keeps a one-orbital density iso-orbital to 1e-5
of tau (H₂ in a box, 8e-6 Ha of r²SCAN energy at a 0.4 Bohr grid). On water the two
gradients differ by 3e-4 Ha at the default grid, a discretization difference that
neither side wins against a finer grid ([the DFT guide](../guide/dft.md)).

Periodic meta-GGA SCF computes the kinetic densities from the occupied complex
Bloch orbitals and includes the matching kinetic-potential matrix. Both the density
and the kinetic density take part in mixing and convergence. Reciprocal symbols
average the lattice-equivalent aliases, which keeps the mean vector distinct from
the mean squared wave number at the grid faces. Native complex projections keep the
imaginary coherence and use bounded real matrix products. The rVV10 energy and
potential use one discrete periodic kernel.

Periodic LDA/PBE spinors carry the charge and three magnetization components. Rust
diagonalizes the two-component generalized Bloch Hamiltonian with the separable
spin-orbit operator and uses unit band degeneracy. Exchange and correlation take the
smooth noncollinear formulation of the molecule on the four Pauli channels, with the
crystal's spectral gradients (no spin frame or axis), and r²SCAN through its
extension to the kinetic densities. A crystal takes one initial moment vector per
atom: the magnetic group keeps the operations that map the moment vectors onto
themselves (an operation times time reversal reverses them), and a start with all
three components nonzero needs `symmetry=False`. A nonmagnetic spinor crystal keeps
its space group and time reversal, and its charge and scalar PAW moments use the
reduced mesh while the magnetization stays zero. Spinor bands keep unit degeneracy
and the complete spin-orbit matrix, and off-mesh bands, DOS and projection weights
keep both spinor blocks. The L.S angular matrices and the radial-projector
contractions run in Rust.

Large periodic sample caches, coefficient matrices, density matrices and mixing
histories can use owned Rust scratch arrays. A read charges its accumulation buffer
to the same calculation budget and releases it after use. Scratch files use
exclusive creation, private permissions and owner-based cleanup, and a damaged
record surfaces an error. Small arrays stay resident. Ordinary ASE energy requests
transfer scalar results, spectra and fields; dense coefficient and density matrices
are copied only when explicitly requested from the native snapshot.

The crystal is built entirely by the Rust setup. Python sends one request (the
lattice, the species and the options), and the setup reduces the k mesh by the space
group, builds the basis and the PAW spheres, and writes the `setup` block that a
saved crystal carries. An option it cannot build raises by name; no other route
builds the crystal. The request carries the lattice as columns, the transpose of the
rows ASE holds; a transposed lattice is wrong for every non-symmetric cell.
Compensation form factors use the scratch storage and are read by channel, which
keeps their cache out of the Bloch projection workspace. The dense compensation and
ion coupling sum runs over bounded reciprocal-vector blocks and never materializes
the full reciprocal lattice or the channel-by-vector intermediates.

## Molecular PAW contractions

Molecular PAW spherical contractions use bounded matrix batches with the same
quadrature nodes and weights. The shared angular mathematics evaluates Cartesian
harmonics without recovering polar angles. Large real-grid projections partition
their tiles among the owning context's workers; the workspace size also limits that
partition, each worker's BLAS call stays single-threaded, and the partial matrices
are reduced in a fixed order, so the result does not depend on the thread count.

## Parquet in Rust

`fastparquet`, `pandas` and `pyarrow` are neither declared nor imported. The
container, the Thrift footer, PLAIN and dictionary decoding, Snappy, the CRC32 and
the writer are hand-written in `mandacaru-parquet`; the one third-party crate,
`ruzstd` (pinned, declared once in the workspace `Cargo.toml`), is used only in
`codec/zstd.rs`. Python makes one native call per file. The behavior:

- `engine=` and `codec=` do not exist (`TypeError`); `compression=` accepts `zstd`,
  `uncompressed` and `none`.
- A null in a Parquet file raises `ValueError`. A NaN in a PAW table is written as a
  real NaN, not as a null.
- Format version 0 and a missing format, version or qubit count raise; a missing
  mapping defaults to `jordan_wigner`. The key/value JSON text is compact.
- Parquet pseudopotential saves are atomic. GZIP, Brotli and LZ4 files raise with a
  hint to re-save with zstd.
- The reader takes v1 and v2 data pages, dictionary pages and UNCOMPRESSED, Snappy
  and ZSTD. New files use REQUIRED columns, PLAIN encoding and zstd at its fastest
  level (the only one ruzstd 0.8.1 implements), so they can be larger than files
  written with libzstd at level 3.
- The installed pseudopotential library is dataset format 4; the reader takes formats 3 and 4, and a
  file of an older format is refused by name.

The user-facing description is in [Hamiltonian caching](../guide/hamiltonian_cache.md)
and [Parquet files](#native-parquet).

## Numerical safeguards and run control

**Eigensolvers.** The tridiagonal QR iteration in `math/linalg.rs` can return an
orthonormal but inaccurate decomposition of a degenerate or clustered spectrum; one
such result had made a PAW energy wrong by 2.2 Ha for H₂ displaced by 1e-3 Bohr. Both
the real symmetric `real_eigen` and the complex Hermitian `eigen` (every SCF Fock
matrix, periodic and spinor Hamiltonians) therefore check the result and fall back
to cyclic Jacobi rotations. Acceptance is relative: the residual divided by the
matrix norm, and the departure from orthogonality, must both lie below
`1e-13 max(n, 10)`.

**Kohn-Sham level shift, as a retry only.** A molecular Kohn-Sham start that does not
converge with plain DIIS is rerun with a 0.5 Ha level shift, engaged at the first
rise in energy. This damps the flip of a degenerate open-shell electron (a diatomic
radical's π electron). The shift is not applied to a start that converges without
it, because an always-on shift can settle into a different stationary point than the
plain iteration.

**Degenerate frontier shells.** A molecular Kohn-Sham run fills each spin channel
with Fermi-Dirac occupations, one Fermi level per spin, at 1e-4 Ha (`smearing=` sets
the width; Fermi-Dirac only), annealed from 3e-3 Ha when the direct solve stalls, and
levels within 1e-6 Ha share one occupation. Without it, restricted closed-shell O₂ on
its exact axis converges to an integer state far above the triplet; with it,
restricted O₂ is 0.778 eV above the triplet, the number the crystal path gives.
`energy` is the energy, `free_energy` the Mermin free energy, and the PAW forces are
the derivative of the latter. Hartree-Fock keeps its integer occupations. The
all-electron analytic force and an active space raise on a fractional state, so the
quantum handover never receives one.

**Degenerate orbitals and `frozen=[...]`.** Which of the equal-occupation orbitals
are frozen would be decided by round-off, so the orbitals of every exactly degenerate
cluster of a molecular RHF or UHF reference sit in a fixed lab-frame orientation and
are ordered by it; a list that splits a cluster freezes the same member every time
([Degenerate orbitals](#degenerate-orbitals)). A reference the frame does not cover
(a cluster of more than two degenerate spinors of a GHF state, spinor Kohn-Sham, a
periodic grid or supercell, fractional occupations) keeps the SCF's own order, with
one guard: where the frame does not cover a restricted or unrestricted reference, an
active space that splits an exactly degenerate orbital group is refused for an
analytic variational force and for the finite-difference force of a crystal quantum
method (`NotImplementedError` naming the group), and an energy run writes a
`warning` in its `[ACTIVE SPACE]` block (`MeanField::split_groups`). The guard is
structural: it checks the partition against the degenerate groups, not the numerical
invariance of the state, so an ansatz that breaks a group's symmetry while the active
space keeps the group whole is not caught.

**Run budget and shot-based runs.** SPSA has a strict form and is the default under
`shots > 0`. A pre-flight refuses an optimization whose evaluation bound cannot fit
the run budget (Nelder-Mead is left to the ledger; COBYLA is bounded by `maxiter`
unless `maxfev` is given). When the budget ends a solve, the executor's stop message
ends it at the best point reached: the result carries `budget_stopped`, the
calculator sets `run_budget_exhausted` and issues a `RuntimeWarning`. A stop before
any energy has been measured raises `RunBudgetExceeded`. `execute_circuits` defaults
to true when a non-Qiskit provider is named.

**Validation of options.** The classical methods (`rhf`, `uhf`, `ghf`, `dft`) refuse
`shots`, `execute_circuits`, `backend_provider`, `device`, `backend_options` and
`measurement_budget`, since there is no quantum state to measure. The molecular PAW
path warns when the dataset was generated for a different functional. After `results`
is cleared, `get_forces()` reruns the calculation instead of serving a cached result.

## Known limits

- **Mean-field energy kink at one hydrogen position.** On linear HCN (PAW-LCAO DZP,
  `grid_spacing` 0.25), moving the hydrogen alone along the axis, the mean-field
  energy has a derivative discontinuity between offsets of +4.0 and +4.2 mÅ (hydrogen
  at z = 2.9978 Å): the hydrogen force jumps by 73 meV/Å. The analytic force is the
  derivative on each side to 0.1 µeV. The kink is tied to the absolute hydrogen
  position, not to a bond length, and the orbital frame does not change it; the cause
  is not found. Finite differences on hydrogen should use a step of 0.0025 Å or less.
- **Sparse-state Hamiltonian action.** The action on a sparse state (under one row in
  eight nonzero) is a serial scatter whatever the thread count, so added threads speed
  up only dense states. A parallel scatter that reproduces the serial sums bit for
  bit is not built; the numbers do not depend on the thread count either way.
- **Unrestricted cut-cluster force.** The analytic variational force on an unrestricted
  reference whose active space cuts the exact zero-occupation cluster of natural
  orbitals is not exact (see the geometry-response section above).
