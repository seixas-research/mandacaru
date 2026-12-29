"""Copper FCC crystal: ADAPT-VQE spectral function along the Gamma-L line, saved as a PNG.

ADAPT-VQE runs on the Born-von Karman supercell of a 2x1x1 Gamma-centered mesh (2 cells), PAW-LCAO
single-zeta basis with one zeta for the semicore (3s, 3p, 3d and 4s: 10 orbitals per cell,
20 orbitals = 40 qubits; the default second semicore zeta would make 56 qubits), CEO operator
pool and Cholesky two-body factors. There is no active space: `get_spectral_function` expands the
Bloch operators over every supercell orbital. The filled 3s, 3p and 3d shells keep the particle
sector small, so the run stays well under 2 GB (about 0.5 GB of resident memory, 1 minute).

The mesh is as small as a path allows: it holds two points, Gamma and half of the first reciprocal
vector (a point L of the zone). A 4x1x1 mesh would add the point between them but needs 40 orbitals,
beyond the 62-mode register of the quantum methods.

Three panels share the energy axis (zero at the Fermi level or chemical potential):
  * the mean-field band structure along Gamma-X-W-L-Gamma-K (the Hartree-Fock reference of the
    supercell unfolded onto the primitive cell and Fourier-interpolated between the mesh points);
  * the correlated Lehmann spectral function A(k, E) of the ADAPT-VQE state at the mesh points that
    lie on the Gamma-L line (the supercell resolves its commensurate k-points only);
  * the mean-field tetrahedron density of states.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.build import bulk
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

# 1. Copper FCC structure (primitive cell: 1 atom). The 2x1x1 mesh runs along the first
# reciprocal vector b1, whose half is a point L of the Brillouin zone: the mesh holds
# Gamma and b1/2 (= L), the two ends of the Gamma-L line.
cu = bulk("Cu", "fcc", a=3.61)

cu.calc = Mandacaru(
    method="adapt-vqe",
    crystal_orbitals="real-space",
    basis={"name": "PAW-LCAO", "size": "SZ", "semicore_zetas": 1},  # one zeta for 3s and 3p
    two_body="cholesky",
    pool="ceo",
    kpts={"size": (2, 1, 1), "gamma": True},
    max_iterations=5,
)

# 2. Total ground-state energy per cell
energy = cu.get_potential_energy()
print(f"Copper total energy per cell: {energy:.6f} eV")

# 3. Mean-field band structure along the FCC high-symmetry path Gamma -> X -> W -> L -> Gamma -> K
path = "GXWLGK"
bs = cu.calc.band_structure(path=path, npoints=60)
e_fermi = float(bs.reference)
print(f"Band structure along '{path}': {bs.energies.shape[1]} k-points, Fermi level {e_fermi:.3f} eV")

# 4. Correlated spectral function A(k, E) at the mesh points of the Gamma-L line
line = [("G", (0.0, 0.0, 0.0)), ("L", (0.5, 0.0, 0.0))]
spectral = cu.calc.get_spectral_function(eta=0.3, path=line)
print(spectral.kpath.summary())
print(f"Removal edge {spectral.removal_edge:+.3f} eV, addition edge {spectral.addition_edge:+.3f} eV, "
      f"chemical potential {spectral.chemical_potential:+.3f} eV")
print(f"Strongest pole of each orbital channel at the path points (eV):\n{spectral.bands().round(3)}")

# 5. Plot the mean-field bands, the spectral function map and the density of states
window = (-20.0, 10.0)
fig, (ax_bands, ax_spec_map, ax_dos) = plt.subplots(
    1, 3, figsize=(14, 5), sharey=True, gridspec_kw={"width_ratios": [2.2, 2.2, 1.0]}
)

# Panel 1: mean-field bands
bs.subtract_reference().plot(ax=ax_bands, emin=window[0], emax=window[1])
ax_bands.axhline(0.0, color="k", linestyle="--", alpha=0.6)
ax_bands.set_title("Copper FCC: mean-field bands")

# Panel 2: spectral function A(E, k) intensity map along the Gamma-L line
ax_spec_map.pcolormesh(
    spectral.kpath.distances,
    spectral.energies - spectral.chemical_potential,
    spectral.values.T,
    cmap="Blues",
    shading="nearest",
)
ax_spec_map.axhline(0.0, color="k", linestyle="--", alpha=0.6)
ax_spec_map.set_xticks(spectral.kpath.label_distances)
ax_spec_map.set_xticklabels([r"$\Gamma$" if label == "G" else label for label in spectral.kpath.labels])
ax_spec_map.set_ylim(*window)
ax_spec_map.set_title(r"Spectral function $A(E, k)$")
ax_spec_map.set_xlabel("Wavevector")

# Panel 3: density of states by the linear tetrahedron method
e_dos, dos = cu.calc.dos(kpts={"size": (6, 6, 6), "gamma": True}, integration="tetrahedron")
ax_dos.plot(dos, e_dos - e_fermi, color="#1f77b4", lw=1.5, label="Tetrahedron DOS")
ax_dos.axhline(0.0, color="k", linestyle="--", alpha=0.6)
ax_dos.set_xlabel("DOS (states / eV)")
ax_dos.set_title("Density of States")
ax_dos.set_ylim(*window)
ax_dos.grid(True, linestyle="--", alpha=0.5)
ax_dos.legend(loc="upper right")

plt.tight_layout()
png_path = os.path.join(DATA, "cu_bloch_adapt_vqe_bands.png")
fig.savefig(png_path, dpi=150)
print(f"Saved the figure to {png_path}")
