"""Born effective charges (Z*) across molecular DFT, periodic Berry-phase DFT, and VQE.

Demonstrates:
1. Molecular NAO-AE DFT (H2O): dipole-moment derivative Z* and Acoustic Sum Rule (ASR).
2. Periodic NAO-AE DFT (zincblende BN): modern-theory Berry-phase Z* with ASR check.
3. Variational quantum algorithm (VQE on LiH): Z* from the converged 1-RDM.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule

from mandacaru import Mandacaru

# 1. Molecular NAO-AE DFT: H2O
h2o = molecule("H2O")
h2o.center(vacuum=4.0)
h2o.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0},
)
h2o.get_potential_energy()
z_h2o = h2o.calc.get_born_effective_charges(method="dipole_derivative", acoustic_sum_rule="report")
print("1. Molecular NAO-AE DFT (H2O) Born effective charges (e):")
for sym, tensor in zip(h2o.get_chemical_symbols(), z_h2o["charges"]):
    print(f"   {sym}: diag = {np.diag(tensor).round(4)}")
print(f"   ASR residual: {z_h2o['sum_rule']['residual']:.3e} e\n")
h2o.calc.close()

# 2. Periodic NAO-AE DFT: polar zincblende BN (Berry-phase formulation)
bn = bulk("BN", "zincblende", a=3.615)
bn.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
    kpts={"size": (4, 4, 4), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.0},
)
bn.get_potential_energy()
z_bn = bn.calc.get_born_effective_charges(kpts=(4, 4, 4), acoustic_sum_rule="report")
print("2. Periodic NAO-AE DFT (zincblende BN) Berry-phase Z* (e):")
for sym, tensor in zip(bn.get_chemical_symbols(), z_bn["charges"]):
    print(f"   {sym}: Z*_xx = {tensor[0, 0]:+.4f}")
print(f"   ASR residual: {z_bn['sum_rule']['residual']:.3e} e\n")
bn.calc.close()

# 3. Variational Quantum Eigensolver (VQE): LiH
lih = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]])
lih.center(vacuum=3.5)
lih.calc = Mandacaru(
    method="vqe",
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
    active_space={"frozen": "auto", "orbitals": 2},
)
lih.get_potential_energy()
z_lih = lih.calc.get_born_effective_charges(method="dipole_derivative", acoustic_sum_rule="report")
print("3. Molecular VQE (LiH) Born effective charges (e):")
for sym, tensor in zip(lih.get_chemical_symbols(), z_lih["charges"]):
    print(f"   {sym}: Z*_zz = {tensor[2, 2]:+.4f}")
print(f"   ASR residual: {z_lih['sum_rule']['residual']:.3e} e")
lih.calc.close()
