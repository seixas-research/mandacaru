<h1 align="center" style="margin-top:20px; margin-bottom:50px;">

<img src="https://raw.githubusercontent.com/seixas-research/mandacaru/refs/heads/main/logo/logo_light.png#gh-light-mode-only" alt="Mandacaru logo" height="200">
<img src="https://raw.githubusercontent.com/seixas-research/mandacaru/refs/heads/main/logo/logo_dark.png#gh-dark-mode-only" alt="Mandacaru logo" height="200">
</h1>

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)
[![Rust 1.85+](https://img.shields.io/badge/Rust-1.85+-b7410e.svg?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Python 3.14+](https://img.shields.io/badge/Python-3.14+-fcbc2c.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyPI version](https://img.shields.io/pypi/v/mandacaru.svg?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/mandacaru/)
[![GitHub](https://img.shields.io/badge/GitHub-mandacaru-181717?style=for-the-badge&logo=github)](https://github.com/seixas-research/mandacaru)

</div>

# Mandacaru

Mandacaru is a framework for electronic structure and fermionic quantum
simulation with variational quantum algorithms, aimed at NISQ-era hardware
(IBM Quantum through Qiskit, Amazon Braket). One ASE calculator, `Mandacaru`,
runs the whole pipeline: geometry, basis, real-space integrals, a
second-quantized Hamiltonian, the fermion-to-qubit mapping, the *ansatz* and the
variational solver, on an exact state vector, a simulator or a quantum
processor. The same calculator also runs Hartree-Fock and Kohn-Sham density
functional theory for molecules and crystals.

The numerical engine is written in Rust, and Python is the interface: input
validation, the ASE integration, result views, plotting and the quantum SDK
adapters.

## Getting Started

### Requirements

- Python 3.14 or later.
- A Rust toolchain, Rust 1.85 or later, with `cargo` on the `PATH`. The install
  compiles the native extension.
- Native BLAS/LAPACK acceleration is discovered automatically at runtime with
  zero extra setup: Intel MKL (`libmkl_rt`), system OpenBLAS, SciPy's bundled
  OpenBLAS wheel on Linux, Apple Accelerate on macOS, or Mandacaru's built-in
  pure-Rust fallback (override with `MANDACARU_BLAS_LIB`). The active library
  is printed in the startup banner.
- The PAW-LCAO datasets, for calculations with a PAW-LCAO basis (below).

### Install from source

```bash
conda create -n mandacaru python=3.14
conda activate mandacaru
git clone https://github.com/seixas-research/mandacaru.git
cd mandacaru
pip install -e '.[dev]'
```

The editable install runs `cargo build` and copies the extension into
`src/mandacaru/`. A change under `crates/` is not seen by Python until the
extension is rebuilt, so rerun `pip install -e '.[dev]'` after editing Rust
code. A release is also published on PyPI (`pip install mandacaru`); where no
wheel matches your platform, pip builds from the source distribution and needs
the same Rust toolchain.

### PAW-LCAO datasets

No pseudopotential data ships with the package. The datasets live in the
`mandacaru-paw` repository: clone it, then record where it is.

```bash
mandacaru-paw --set /path/to/mandacaru-paw   # writes MANDACARU_PAW_PATH to ~/.zshrc or ~/.bashrc
mandacaru-paw --status                       # draws a table of every dataset set it reaches
```

Open a new terminal for the variable to take effect. A shell that does not read
your profile (a script runner, for instance) needs `MANDACARU_PAW_PATH` on its
command line. A calculation that needs an unset library raises
`LibraryPathError` naming the `mandacaru-paw --set` command.

| Folder | Set | Read by default for |
| --- | --- | --- |
| `lda-sr/` | scalar-relativistic LDA | everything else (the default set) |
| `pbe-sr/` | scalar-relativistic PBE | `method="dft"` with `xc="pbe"`, `"hse06"` or `"r2scan"` |
| `lda-fr/` | LDA with the spin-orbit term | only when named with `paw_dataset="lda-fr"` |
| `pbe-fr/` | PBE with the spin-orbit term | only when named with `paw_dataset="pbe-fr"` |

The `NAO` (the default) and Gaussian bases read no data and need none of this.

### Check the install

```bash
mandacaru --version
python -c "from mandacaru import Mandacaru; print(Mandacaru(method='rhf').method)"
```

## Density functional theory

A Kohn-Sham calculation of water in the default all-electron `NAO` basis, with
its energy and analytic forces. `NAO` uses atom-centered radial and angular
grids with partitioned multipole electrostatics, so it needs no uniform box or
external pseudopotential files. The comments list the other values each option
takes.

```python
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("H2O")

atoms.calc = Mandacaru(
    method="dft",                                # alternatives: "rhf", "uhf", "ghf" (without xc, which only dft uses)
    xc="pbe",                                    # alternatives: "lda" (default), "rpbe", "pbesol", "r2scan", "pbe0", "hse06", "b3lyp", "pbe+rvv10", "r2scan+rvv10", ...
    basis={"name": "NAO", "tier": "standard"},   # tiers: "fast", "standard" (default), "accurate", "off"; sizes: "SZ".."QZ2P"; also "PAW-LCAO", "planewave", "cc-pVDZ", ...
    charge=0,                                    # total charge
    spin=False,                                  # True: unrestricted (spin-polarized) Kohn-Sham
    scf_options={                                # NAO defaults: initial_guess="sap", preconditioner="resta" on crystals
        "max_iterations": 300,
        "tolerance": 1e-9,
        "diis": True,
    },
    precision="float64",                         # or "float32" for the stored orbital samples
    parallelization={"threads": 4},              # processors; a crystal also takes {"kpts": 4, "threads": 2}
    resources={"memory_limit_bytes": 2 * 1024**3},
    txt="h2o_dft.log",                           # run log file; trace=True also prints it
)

energy = atoms.get_potential_energy()            # eV
forces = atoms.get_forces()                      # eV/angstrom, analytic gradient computed in Rust
result = atoms.calc.result

print(f"converged: {result.success}")
print(f"energy: {energy:.6f} eV")
print(f"force scheme: {result.force_details['scheme']}")
print(forces)

atoms.write("h2o.xyz")                           # extended XYZ keeps the cell, for the command line below
atoms.calc.close()
```

A geometry with a periodic axis (`pbc=True`) runs the crystal solver with
`kpts` (use `kpts={"size": (n1, n2, n3), "gamma": True}` on FCC, hexagonal, and
rhombohedral primitive cells to preserve full point-group symmetry), smearing,
band structures and densities of states, analytic forces and stress, DFT+U
through `hubbard_u`, Gygi–Baldereschi exact-exchange divergence treatment for
periodic hybrids (`exxdiv_treatment="gygi-baldereschi"`), and preconditioned
SCF (`"resta"`, `"kerker"`, `"thomas-fermi"`, `"herbst-levitt"`) with direct
(default), Davidson, RMM-DIIS, or explicit sparse PEXSI (`eigensolver="pexsi"`)
solvers. `NAO` supports all-electron analytic forces and crystal stress directly
on its atom-centered grid (**Mura–Knowles Log-3** radial quadrature, 5-zone
adaptive **Lebedev** angular pruning, and **`ssf-radii`** or **`delley-r2`**
partition of unity, configurable via `radial_grid`, `angular_pruning`, and
`partition`), with multipolar Hartree acceleration, pre-optimized H–Rn tiers
`"fast"` / `"standard"` / `"accurate"`, `energy_shift` confinement,
`zeta_mode="split_valence"`, `polarization_mode="perturbative"`, and
`relativity="auto"` (scalar-relativistic ZORA for $Z \ge 37$); `PAW-LCAO` (with
`grid_spacing=`) and `basis={"name": "planewave", "cutoff_energy": 500.0}`
solve molecules and crystals using the `mandacaru-paw` datasets. Both molecules
and crystals share a unified SCF engine and a unified structured run-log format
(`output.txt`).

The `mandacaru` command runs one calculation and prints the result as JSON:

```bash
mandacaru h2o.xyz --method dft --xc pbe --basis NAO --parallelization threads=4 --forces
```

## Variational quantum algorithms

The quantum methods start from a mean-field reference on the same geometry and
basis, build the qubit Hamiltonian (with optional automatic active-space
compression via 3-index `RI-MP2` or `DLPNO-MP2` natural orbitals), and run the
variational solver in Rust. ADAPT-VQE, the default method, grows the ansatz one
growth step at a time from an operator pool, appending the operator with the
largest energy gradient.

```python
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("H2O")

atoms.calc = Mandacaru(
    method="adapt-vqe",                                     # alternatives: "vqe" (UCCSD / HVA), "subspace-vqe", "subspace-adapt-vqe", "vasqa", "valsqa"
    basis={"name": "NAO", "size": "DZP"},                   # or {"name": "PAW-LCAO", "size": "DZP"} with grid_spacing=0.15
    two_body={"method": "ri-v"},                            # 3-index RI-V or RI-LVL density fitting
    active_space={                                          # automatic 3-index RI-MP2 natural-orbital selection
        "method": "ri-mp2",                                 # also "mp2", "dlpno-mp2", "energy"
        "frozen": "auto",                                   # freeze all-electron core shells automatically
        "max_qubits": 12,                                   # or threshold=[0.02, 1.98] for occupation-window selection
    },
    pool="ceo",                                             # the default (on a spin-orbit dataset: "spin-orbit-generalized"); alternatives: "fermionic", "singlet" (closed shell, state vector only), "qubit", "qeb", "ceo-ovp", "spin-orbit", "spin-orbit-generalized"
    mapping="jordan_wigner",                                # alternatives: "parity", "bravyi_kitaev", "parity_reduced" (two fewer qubits)
    optimizer={"method": "SLSQP", "maxiter": 2000, "tol": 1e-12},  # also "BFGS", "L-BFGS", "CG", "COBYLA", "Nelder-Mead", "SPSA"
    convergence={"gradient": 1e-3, "energy": 1e-3},         # stop at a largest pool gradient (Ha) or energy change (eV) below these
    max_iterations=30,                                      # growth limit: at most 30 growth steps
    device="AER_simulator",                                 # the default: exact local state vector
    shots=0,                                                # 0: exact energies; > 0: measured energies
    txt="h2o_adapt.log",                                    # run log file
)

energy = atoms.get_potential_energy()                       # eV
result = atoms.calc.result

print(f"qubits: {atoms.calc.n_qubits}")
print(f"Hartree-Fock: {result.reference_energy:.6f} eV")
print(f"ADAPT-VQE: {energy:.6f} eV")
print(f"correlation: {result.correlation_energy:.6f} eV")
print(f"operators: {result.num_operators}, evaluations: {result.num_evaluations}")
print(f"stopped: {result.timings['termination']}")
for step in result.iterations:                              # one row per growth step
    print(f"{step.operator_label:40s} {step.energy:.6f} eV  max gradient {step.max_gradient:.1e}")
```

`atoms.get_forces()` on the same calculator returns analytic variational forces
on molecules and supercells (state vector), so ASE optimizers can relax a
geometry on the variational state. `subspace-vqe` and `subspace-adapt-vqe`
target the lowest `num_states` states together.

**On a quantum processor.** A fake or real processor requires `shots > 0`,
which measures every energy, and every ADAPT pool gradient, on the device. Use
SPSA or COBYLA there; the gradient optimizers
are refused because they turn shot noise into gradient noise. Rehearse the
identical call on a local fake backend (`device="fake_kingston"`, `"fake_fez"`
or `"fake_marrakesh"`) before any real `ibm_*` submission. On an `ibm_*` device
the whole optimization runs on the hardware, one job per energy evaluation.
Keep `measurement_budget=` on, as it refuses an oversized job before it queues,
and keep the run-wide job budget on, as it holds the run inside the IBM Runtime
quota (ten minutes per month on the open plan). Check `service.usage()` first and
pass `backend_options={"estimator_options": {"max_execution_time": ...}}`. Amazon
Braket devices and Cirq's exact simulator are selected the same way through
`device` and `backend_provider`.

## Source layout

| Location | Responsibility |
| --- | --- |
| `Cargo.toml`, `Cargo.lock` | Native workspace (15 Rust crates) and locked dependencies |
| `crates/mandacaru-kernels`, `mandacaru-math`, `mandacaru-gpu` | Low-level numerical kernels, grids, linear algebra, sparse PEXSI, CUDA/Metal GPU |
| `crates/mandacaru-basis`, `mandacaru-paw`, `mandacaru-models` | Native `NAO` / Gaussian / `PAW-LCAO` basis builders, XC functionals, PAW datasets |
| `crates/mandacaru-molecular`, `mandacaru-periodic` | All-electron & PAW HF/DFT, RI-V/RI-LVL, RI-MP2/DLPNO-MP2 active spaces, GW/BSE, Wannier/cRPA |
| `crates/mandacaru-algebra`, `mandacaru-quantum` | Fermion-to-qubit mappings, operator pools, VQE, ADAPT-VQE, subspace, VASQA/VALSQA |
| `crates/mandacaru-core`, `mandacaru-engine`, `mandacaru-parquet` | Engine facade, run-log formatting, native Parquet cache, integration tests |
| `crates/mandacaru-communications`, `mandacaru-python` | MPI/Rayon coordination and PyO3 bindings (`mandacaru._native`) |
| `src/mandacaru` | Python interface, ASE calculator, result views, CLI and quantum SDK adapters |
| `build_hooks/native.py` | Native extension build hook |
| `examples` | Runnable scripts, one folder per category |
| `scripts` | Local architecture, example and installation checks |
| `docs` | Sphinx manual |

## Local checks

The test suite runs locally; the repository has no hosted workflows.

```bash
python -m pytest                              # Python tests (the slow tier is skipped)
cargo test --profile release-test             # Rust tests (the slow tier is skipped)
python scripts/check_architecture.py          # crate and package boundaries
make -C docs html SPHINXOPTS="-W"             # the manual; warnings are errors
```

## Documentation and license

Mandacaru is released under the [MIT License](LICENSE).
