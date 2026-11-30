# Native ADAPT-VQE for LiH

First generate `lih.json` with the [VQE tutorial](vqe_lih.md). The native ADAPT
solver selects generators from their exact pool gradients, adds an operator, and
reoptimizes the growing circuit. The Hamiltonian is fixed across this comparison.

```python
from mandacaru import Mandacaru

calculator = Mandacaru(
    method="adapt-vqe", load_hamiltonian="lih.json",
    pool="fermionic", gradient="analytic", profile=False,
    optimizer={"method": "L-BFGS", "maxiter": 500},
    convergence={"gradient": 1e-5}, max_iterations=30, trace=False,
)
result = calculator.run()
print("Energy (eV):", result.optimal_energy)
print("Converged:", result.converged)
print("Selected operators:", result.num_operators)
```

The outer gradient criterion (`convergence`) and the inner optimizer describe
different parts of convergence. A small pool gradient does not establish
exactness, grid convergence or basis completeness. Compare the reference energy,
the final energy, the selected operators and both convergence outcomes: the outer
`result.converged`, and `result.optimizer_failures` for the inner minimizations.
`max_iterations` caps the number of growth steps; a step of the default `ceo` pool can
add two operators, so the selected-operator count can exceed it.

## Pools

`pool=` chooses the operator pool: `"ceo"` (the default of `adapt-vqe`), `"fermionic"`,
`"singlet"` (one parameter for an alpha excitation and its beta partner, closed-shell and
state-vector only; [the pool](../theory/adapt_vqe.md)), `"qubit"`, `"qeb"`, `"ceo-ovp"`,
`"spin-orbit"` or `"spin-orbit-generalized"` (a molecule on a
spin-orbit dataset has no spin to keep, so `"spin-orbit-generalized"`, the spinor counterpart of
`"ceo"`, is its default and `"fermionic"`, `"singlet"`, `"qeb"`, `"ceo"` and
`"ceo-ovp"` raise: [quantum methods on a spin-orbit dataset](#spinor-quantum-model)). The pools differ in circuit depth and in
how many gradients each step measures, and they are not alternate spellings of
one another. Because the Hamiltonian is cached, comparing pools costs only the
ADAPT runs:

```python
for pool in ("fermionic", "qubit", "qeb", "ceo"):
    result = Mandacaru(method="adapt-vqe", load_hamiltonian="lih.json",
                       pool=pool, optimizer={"method": "L-BFGS", "maxiter": 500},
                       trace=False).run()
    print(f"{pool:10s} {result.optimal_energy:.6f} eV  "
          f"{result.num_operators} operators")
```

The `"qubit"` pool conserves no particle number and the `"spin-orbit"` and
`"spin-orbit-generalized"` pools conserve the total number of electrons but mix the two
spins, so none of them stays in the sector of fixed alpha and beta counts and all run
without it. Architecture search over the same
pools is [VASQA](vasqa.md), and its learned-proposal variant is
[VALSQA](valsqa.md).

## Checkpoints

`checkpoint=` writes the final operator sequence and parameters when the run ends,
and `resume=` warm-starts a compatible Hamiltonian from it; the stored operators
and parameters are checked before use. A checkpoint does not restore an
interrupted optimizer iteration. See [checkpoints and QPE](../guide/checkpoints_qpe.md).

Continue with a [geometry scan](pes_scan.md) to compare energies at fixed
numerical settings. Changing a geometry requires a new Hamiltonian.
