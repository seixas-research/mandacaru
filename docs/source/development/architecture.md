# Architecture

Mandacaru has two layers with one boundary between them. **Rust owns the numerics**:
arrays, integrals, mean-field iterations and variational optimization. **Python is the
interface**: the ASE calculator, array conversion, visualization and the adapters for
quantum-computing services. There is no fallback to Python and no execution selector,
and an unsupported request raises instead of selecting a different calculation. The
contracts and safeguards of the engine are on [the engine page](engine.md), and what
each calculation supports is in [the native calculations guide](../guide/native_engine.md).

```text
ASE Atoms / Geometry + options + CalculationResources
                       │
          Mandacaru   (Python: validates options, converts units)
                       │
        mandacaru._native   (PyO3 boundary: owned-array copies)
                       │
     Rust solvers: molecular · periodic · quantum · PAW
                       │
          shared math, scientific models, kernels
```

## The crates and their dependency rule

The repository root `Cargo.toml` is a workspace of one crate per layer. Each crate
depends only on the crates below it in this table, so Cargo itself keeps the
dependency graph acyclic (`python scripts/check_architecture.py` checks the order,
`LAYERS`):

| Crate | Owns |
| --- | --- |
| `mandacaru-kernels` | Low-level numerical kernels (one-body and two-center integrals, radial and localized functions). `SAFETY.md` holds the contract of its raw ABI, and every `unsafe` block needs an entry there. |
| `mandacaru-math` | Spatial grids, FFTs, radial quadrature, splines, linear algebra with a verified Jacobi fallback, symmetry, reciprocal geometry, separable generalized eigenproblems; the calculation `Context` and its memory budget, the error type, geometry, units, `sha256`, atomic files and the volumetric writers. It depends on no physical model. |
| `mandacaru-algebra` | The second-quantized algebra: fermion-to-qubit encodings, Pauli operators and terms, determinant bases, state amplitudes, sparse Hamiltonian matrices, crystal symmetry labels. |
| `mandacaru-parquet` | The Parquet container (Thrift footer, PLAIN and dictionary pages, Snappy and ZSTD codecs, writer); its one third-party crate, `ruzstd`, is used only in `codec/zstd.rs`. Python reads and writes Hamiltonian caches and pseudopotential datasets through it ([Parquet files](#native-parquet)). |
| `mandacaru-models` | Atoms, spherical Hartree and exchange-correlation models, the functional registry, nonlocal correlation, dispersion primitives, spin-orbit operators, Hubbard models, the real-time request. |
| `mandacaru-basis` | Native basis generation: radial functions, NAO and NAO-AE, the diffuse shells of a PAW-LCAO basis and the box geometry that checks them. |
| `mandacaru-paw` | PAW dataset storage, generation and validation, the basis recipe shared by molecules and crystals, projector channels, augmentation, one-center terms, pair leaves. |
| `mandacaru-periodic` | Crystal setup, SCF and spinors, forces and stress, Ewald sums, spectra, optics, Wannier functions, cRPA. |
| `mandacaru-molecular` | Molecular integrals, RHF/UHF/GHF and Kohn-Sham, forces and geometry response, excitations and real time, orbital selection and MP2, molecular PAW-LCAO, the second-quantized model (`transform::Model`) and the supercell models built on the crystal engine. |
| `mandacaru-quantum` | Pools, states, evolution, the optimizers, VQE, ADAPT, subspace and deflation solvers, architecture search, measurement planning, the problem of a molecular model (`ModelProblem`) and the variational response gradient. |
| `mandacaru-core` | Hamiltonian and checkpoint snapshots (`persistence`), Slater-type fits, and the consolidated integration test harnesses of the layers below it (8 domain harnesses in `crates/mandacaru-core/tests/`). |
| `mandacaru-engine` | The engine facade above `mandacaru-core`: option and request parsing (`request`), method registry (`methods`), run-log rendering, parsing and symmetry-field decisions (`run_log`, `format`), embedded citation records (`bibliography`), and periodic quantum finite-difference forces (`session::periodic_quantum`), with 2 integration test binaries in `crates/mandacaru-engine/tests/` (10 workspace-wide). |
| `mandacaru-python` | The PyO3 boundary: array transfer, context dispatch, and the molecular, periodic, quantum, PAW and engine bindings. It contains no numerics. |

No crate but `mandacaru-python` depends on Python or NumPy, and each dependency
version is declared once, in the workspace `Cargo.toml`. The default workspace
members are every crate but the Python one, so `cargo test` tests them; the Python
crate is a cdylib built by the installation. `cargo clippy --workspace
--all-targets` is clean at the lint levels of `[workspace.lints.clippy]`.

The functional registry and the physical constants live in Rust and are exported to
Python, so there is one list of exchange-correlation functionals.

## The Python layer

`src/mandacaru/` is the interface layer and holds no numerics: no new numerical
routine is added in Python. A package is clean when none is left in it, and what
remains is option validation, array hand-off, result views, log tables and the SDK
adapters.

`scripts/numerics_budget.py` measures this. For every module of `src/mandacaru` it
counts the Python that still does numerical work: NumPy and SciPy calls outside array
hand-off, `@`, `math` calls, builtin reductions, loops and comprehensions over data,
dynamic access to numerical modules and imports outside the allowlist. It reads the
syntax tree, so docstrings, comments and strings score zero, and an alias, a
from-import or a function-local import is still counted.
`test/architecture/python_numerics_budget.toml` is the allowlist, one row per module
with its measured counts. A row can only be lowered. The zero tier (the
`pseudopotentials`, `basis`, `integrals` and `models` packages and the PAW
integrations, the `integrations/paw*.py` modules) is budgeted at zero hard counters:
its rows name a closed category (hand-off, validation or result view), and a module
without a row there is budgeted at zero. Every other module (the calculator, the
quantum side and the utilities) is ratchet-only: its counts can only fall. The one
row with a counter of its own is `backends/providers.py`, whose only count is the SDK
import probe: `provider_available` imports the SDK on purpose, because the import
proves that it loads. Function-level exceptions waive the exact counts of one
function in a closed category (hand-off, validation or log-table, the last for the
printed tables). `python scripts/check_architecture.py` runs the comparison, and
`python scripts/numerics_budget.py --ratchet` records a port by lowering the row. A
budget row at zero is necessary but not sufficient evidence that a package is clean,
so each package is also reviewed by reading the code.

| Module | Role |
| --- | --- |
| `calculation.py`, `structure.py`, `resources.py`, `results.py`, `specifications.py` | The `Mandacaru` calculator, geometry input, per-calculation resources, native result views and the method and basis specifications. |
| `_native.pyi` | The typed contract with the extension. |
| `integrations/` | ASE conversion, PAW adapters, circuit execution, run reports. |
| `analysis/` | Views of native results. |
| `workflows/` | Quantum phase estimation, time evolution, quantum echoes. |
| `backends/` | Device registry, circuit providers, measurement grouping and budgets. |
| `basis/`, `models/`, `pseudopotentials/` | Basis families and metadata, input recipes and option validation, and the hand-off of PAW-LCAO and UPAW-LCAO datasets and basis recipes to Rust, which generates the datasets, builds the basis shells and checks the files. |
| `circuits/`, `core/`, `integrals/`, `optimizers/` | Circuit cost profiling, fermion and Pauli algebra, integral helpers, the named-optimizer record a calculator accepts. |
| `utils/` | The run-log protocol, profiling, bibliography, cube and XSF writers, `Viewer3D`. |
| `cli.py`, `units.py`, `version.py`, `backend_policy.py` | The `mandacaru` command, unit constants, version, the one parser of `MANDACARU_BACKEND`. |

## The PyO3 boundary

The rules, which `_native.pyi` records and the bindings must satisfy in the same
change:

- Inputs are aligned, C-contiguous NumPy arrays of the declared dtype. The binding
  validates them and copies them into budgeted Rust buffers while it still holds the
  interpreter, then releases it. It is not an end-to-end zero-copy API.
- Returned arrays own independent storage. No borrowed or writable Rust view is
  exposed, so changing or retaining a result cannot invalidate a native workspace.
- A crystal input is small JSON metadata plus a dictionary of typed arrays, connected
  by string keys. JSON files are persistence, not the runtime transport.
- Native objects keep their `Context` and shared immutable state through reference
  counting. Each calculator has its own context, lock and optional scratch directory.
- A `Context` carries a processor layout (`kpts x bands x threads`) and a byte budget. The budget covers native
  buffers and estimated scratch; it is not a limit on the process, and the NumPy
  copies returned to Python are outside it.
- Units inside the boundary are Hartree and Bohr.
- One binding departs from the two rules above because it implements ASE's protocol:
  `SymmetryConstraint` (`calc.symmetry_constraint()`), a duck-typed ASE constraint.
  ASE's protocol is an in-place effect on the `(n, 3)` array it hands to the
  `adjust_positions`, `adjust_forces` and `adjust_momenta` hooks, so these change the
  caller's array through NumPy's own `__setitem__` of an owned array
  (`array[:] = owned`); Rust computes the owned array and never writes caller memory.
  The hooks (and `adjust_cell`) take positions and cells in Angstrom, converting the
  lattice and the tolerances to Bohr inside. Its constructor still takes the native
  geometry in Bohr. It exposes `discarded_force`, the largest per-atom norm of the
  force part the last `adjust_forces` removed.
- When a signature in the bindings changes, `_native.pyi` changes with it.

## One calculation

`Mandacaru` validates its options in the constructor and builds the native problem
on first use. A run takes the geometry, builds the integrals on the grid, runs the
mean-field iteration, and for a quantum method hands the orbitals to the quantum
solver; each step is one call across the boundary that returns an owned object.
Properties are lazy: reading an energy or a force leaves the transformed four-index
Hamiltonian unbuilt, and only an explicit request for it (`result.hamiltonian`, or a
quantum method) allocates it. HF requests Coulomb factors lazily as pivoted Cholesky
columns, never the full pair matrix; semilocal Kohn-Sham allocates no repulsion
factors at all.

Orbital selection (`molecular/active.rs`) builds the active-space Hamiltonian
directly from the Coulomb factors, without a full source-MO tensor, and the selected
model owns its orbital rotation and occupations. Molecular PAW adds the projector,
augmentation and one-center terms in Rust; the Python adapter only validates the
options and hands over the dataset record and the basis recipe, from which Rust builds
the radial tables.

The public configuration is fixed at construction. Closing a calculator releases its
state and scratch, while results you kept continue to own their buffers; closing one
calculator never affects another.

## Adding a method

A method is not finished until all of the steps below are done; the last two are
checked by tests.

1. **Rust.** Implement it in the crate of its layer, with tests in the matching domain
   harness under `crates/mandacaru-core/tests/` (8 harnesses) or
   `crates/mandacaru-engine/tests/` (2 harnesses), including a simple physical
   check. It must reproduce an independent number, or the one it replaces.
2. **Binding.** Expose it in the matching `mandacaru-python` module and update
   `_native.pyi` in the same change. Rebuild the extension (`pip install -e '.[dev]'`);
   a change under `crates/` is invisible to Python until you do.
3. **Specification.** Add a `Capability(quantum, forces, periodic, default_pool)` entry to
   `METHODS` in `specifications.py` (`default_pool` is the operator pool the method uses when
   `pool=` is left out, `None` for a classical method), and the dispatch in `calculation.py`. Reach the method
   only through `Mandacaru(method=...)`.
4. **Refusals.** Every combination of options the method cannot honor must raise in
   the constructor or at the run, with a message that names the option.
5. **Bibliography.** Register the reference in `utils/bibliography.py`; the registry
   sweep in `test/utils/test_bibliography.py` fails without one.
6. **Documentation.** Add the row to [the methods table](../reference/methods.md)
   (`test/test_docs_links.py` compares the table with `METHODS`), write the guide,
   put anything partial in [the not-yet-available table](../reference/not_yet_available.md),
   and update [the engine page](engine.md) when the method changes a contract it states.
7. **Example.** Add a numbered script to the matching `examples/` category and run it
   with `scripts/check_examples.py`.

## Automated checks

| Check | What it covers |
| --- | --- |
| `cargo test` | Numerical limits, scientific references and derivatives in the core and kernels. |
| `python -m pytest` | The Python suite, including `test/architecture` (boundary behavior, lazy Hamiltonians, calculator isolation, array ownership). |
| `python scripts/check_architecture.py` | Crate dependencies, retired selectors, packaging inputs. |
| `python scripts/check_wheel.py` | An installed wheel works outside the checkout with compilers blocked. |
| `python scripts/check_examples.py` | Runs disposable copies of the examples and records failures, convergence and peak native allocation. Heavy examples have no default time limit; outbound connections are blocked so hardware examples cannot submit jobs. |
| `make -C docs html SPHINXOPTS="-W"` and `test/test_docs_links.py` | The manual: warnings are errors, and every link and code sample is checked against the code. |

Passing the native tests does not certify the examples or the full scientific suite;
each check covers only what it names.
