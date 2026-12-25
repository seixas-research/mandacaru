"""Antiferromagnetic NiO downfolded to an active e_g model with cRPA, then solved with ADAPT-VQE.

Demonstrates:
1. Spin-polarized periodic DFT for rocksalt NiO in the AFM-II cell.
2. Spin-resolved Maximally Localized Wannier Functions (MLWFs) with disentanglement.
3. Constrained RPA (cRPA) screening of on-site Coulomb interactions.
4. Downfolding with double-counting subtraction into an effective Hamiltonian.
5. ADAPT-VQE solution of the correlated effective model.
"""

from __future__ import annotations

import numpy as np
from ase.build import bulk, make_supercell

from mandacaru import Mandacaru
from mandacaru.units import HARTREE_TO_EV


def pair_average_u(model, pairs):
    """Gauge-invariant up-down e_g interaction (1/n^2) sum_ab <ab|ab> per Ni site (eV)."""
    g = model.two_body[0, 1].real * HARTREE_TO_EV
    return [float(np.mean([g[a, b, a, b] for a in pair for b in pair])) for pair in pairs]


# 1. Rocksalt NiO in the 4-atom AFM-II supercell (alternating ferromagnetic (111) sheets)
prim = bulk("NiO", "rocksalt", a=4.17)
atoms = make_supercell(prim, np.array([[1, 0, 0], [0, 1, 0], [-1, -1, 2]]))
atoms.set_initial_magnetic_moments([2.0, 0.0, -2.0, 0.0])

# 2. Spin-polarized periodic DFT
calc = Mandacaru(
    method="dft",
    xc="lda",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    grid_spacing=0.35,
    kpts={"size": (2, 2, 1), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.01},
)
atoms.calc = calc
energy = atoms.get_potential_energy()
print(f"DFT Total Energy:      {energy:.4f} eV")
print(f"Total Magnetic Moment: {calc.get_magnetic_moment():.4f} mu_B")

# 3. Spin-resolved Maximally Localized Wannier Functions on Ni 3d
fermi = calc.get_fermi_level()
wannier = calc.wannier(guess={"Ni": "d"}, windows={"outer": (fermi - 5.0, fermi + 5.0)})
print(f"Total spread (up / down): {wannier.up.total_spread:.3f} / {wannier.down.total_spread:.3f} A^2")

# 4. Select the two e_g-character MLWFs on each Ni site, keeping site-grouped order (Ni0, Ni1)
labels = wannier.up.labels
weights = wannier.up.trial_weights + wannier.down.trial_weights
sites = sorted({label.split(":")[0] for label in labels if label.startswith("Ni")})
eg_modes = []
for site in sites:
    eg = [m for m, label in enumerate(labels) if label in (f"{site}:dz2", f"{site}:dx2-y2")]
    site_modes = sorted(int(n) for n in np.argsort(weights[:, eg].sum(axis=1))[-2:])
    eg_modes.extend(site_modes)
print(f"Site-grouped e_g functions (Ni0, Ni1): {eg_modes}")

# 5. Bare and cRPA-screened downfolding into a 4-orbital (2 up, 2 down) effective model
bare_model = wannier.downfold(functions=eg_modes, num_particles=(2, 2), coulomb="isolated")
crpa_model = wannier.downfold(
    functions=eg_modes,
    num_particles=(2, 2),
    screening="crpa",
    screening_cutoff=2.0,
    coulomb="isolated",
)

pairs = [(0, 1), (2, 3)]
bare = pair_average_u(bare_model, pairs)
crpa = pair_average_u(crpa_model, pairs)
print(f"e_g U (Ni0 / Ni1) Bare: {bare[0]:.3f} / {bare[1]:.3f} eV")
print(f"e_g U (Ni0 / Ni1) cRPA: {crpa[0]:.3f} / {crpa[1]:.3f} eV  (ratio {crpa[0] / bare[0]:.3f})")
if crpa_model.dielectric_head is not None:
    print(f"Dielectric head eps^-1(q->0): {crpa_model.dielectric_head:.4f}")

# 6. Solve the downfolded effective many-body model with ADAPT-VQE
solver = Mandacaru(method="adapt-vqe", **crpa_model.as_quantum_problem(), max_iterations=2)
result = solver.run()
print(f"Reference HF Energy:  {result.reference_energy:.4f} eV")
print(f"ADAPT-VQE Energy:     {result.optimal_energy:.4f} eV")
print(f"Correlation Energy:   {result.correlation_energy:.4f} eV")
