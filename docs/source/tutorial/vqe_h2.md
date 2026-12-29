# A smaller example: hydrogen with VQE

After completing [the LiH tutorial](vqe_lih.md), you can apply the same workflow
to molecular hydrogen, $\mathrm{H}_2$. Neutral hydrogen has two electrons and
requires no frozen-core approximation.

## Define and solve the molecule

This complete example uses the `NAO-AE` single-zeta basis, one 1s function per
hydrogen atom. The two spatial orbitals give four spin orbitals and four
Jordan–Wigner qubits.

```python
from ase import Atoms
from mandacaru import Mandacaru

bond_length = 0.74  # Å
atoms = Atoms(
    "H2",
    positions=[[0.0, 0.0, -bond_length / 2], [0.0, 0.0, bond_length / 2]],
    cell=[8.0, 8.0, 8.0],
    pbc=False,
)
atoms.center()
atoms.calc = Mandacaru(
    method="vqe",
    basis={"name": "NAO-AE", "size": "SZ"},
    mapping="jordan_wigner",
    optimizer={"method": "L-BFGS", "maxiter": 500, "tol": 1e-12},
    execute_circuits=False)
energy_ev = atoms.get_potential_energy()
print(f"Molecular total energy: {energy_ev:.6f} eV")
print(f"Optimizer succeeded: {atoms.calc.result.success}")
```

The calculator evaluates integrals, constructs Hartree–Fock molecular orbitals,
maps the Hamiltonian and optimizes the UCCSD circuit. As with LiH, the energy
includes nuclear repulsion.

## Compare with LiH

Hydrogen has no lithium 1s core. The result still depends on the basis size;
tight optimizer convergence does not establish convergence of the basis.

The molecular Hamiltonian depends on the bond length $R$, while VQE varies the
circuit parameters at each fixed geometry:

```{math}
E(\boldsymbol{\theta};R)
= \langle\psi(\boldsymbol{\theta})|\hat H(R)|\psi(\boldsymbol{\theta})\rangle.
```

Use the [potential-energy scan](pes_scan.md) for the general procedure for
varying $R$ and plotting the energies, and the [ADAPT tutorial](adapt_vqe_lih.md)
for comparing pools. The hydrogen examples
`examples/excited_states/03_deflation_h2.py`, `examples/excited_states/01_ssvqe_h2.py` and
`examples/excited_states/02_subspace_adapt_vqe_h2.py` explore
excited-state calculations in this smaller system.
