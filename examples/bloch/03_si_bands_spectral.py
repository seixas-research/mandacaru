"""Silicon diamond crystal: ADAPT-VQE spectral function along the Gamma-L line, saved as a PNG.

ADAPT-VQE runs on the Born-von Karman supercell of a 2x1x1 Gamma-centered mesh (2 cells), PAW-LCAO
single-zeta basis (4 orbitals per atom, 16 spatial orbitals = 32 qubits in the supercell), CEO
operator pool and Cholesky two-body factors. There is no active space: `get_spectral_function`
expands the Bloch operators over every supercell orbital, so the register is the whole valence
space.

Does not finish today: a band path needs at least two mesh points, hence two cells, and the 16
electrons then sit in 16 orbitals with no frozen shell, so the particle sector holds
C(16, 8)^2 = 1.7e8 amplitudes (2.7 GB as one complex vector). Measured on the 16 GB development
machine, the run held 1.5 GB of resident memory and had not printed the ground-state energy after
30 minutes. Copper (example 04) fits because its filled 3s, 3p and 3d shells shrink the sector. The
example stays as the acceptance test of a spectral function on a sector this size (an active space or
a compressed sector) and is listed in `PENDING` of `scripts/check_examples.py` until then.

Three panels share the energy axis (zero at the Fermi level or chemical potential):
  * the mean-field band structure along L-Gamma-X-W-K-Gamma (the Hartree-Fock reference of the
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

# 1. Silicon diamond structure (primitive cell: 2 atoms). The 2x1x1 mesh holds Gamma and b1/2,
# half of the first reciprocal vector, which is a point L of the Brillouin zone.
si = bulk("Si", "diamond", a=5.43)

si.calc = Mandacaru(
    method="adapt-vqe",
    crystal_orbitals="real-space",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    two_body="cholesky",
    pool="ceo",
    kpts={"size": (2, 1, 1), "gamma": True},
    max_iterations=2,
)

# 2. Total ground-state energy per cell
energy = si.get_potential_energy()
print(f"Silicon total energy per cell: {energy:.6f} eV")

# 3. Mean-field band structure along the FCC/diamond high-symmetry path L -> Gamma -> X -> W -> K -> Gamma
path = "LGXWKG"
bs = si.calc.band_structure(path=path, npoints=60)
e_fermi = float(bs.reference)
print(f"Band structure along '{path}': {bs.energies.shape[1]} k-points, Fermi level {e_fermi:.3f} eV")

# 4. Correlated spectral function A(k, E) at the mesh points of the Gamma-L line
line = [("G", (0.0, 0.0, 0.0)), ("L", (0.5, 0.0, 0.0))]
spectral = si.calc.get_spectral_function(eta=0.3, path=line)
print(spectral.kpath.summary())
print(f"Removal edge {spectral.removal_edge:+.3f} eV, addition edge {spectral.addition_edge:+.3f} eV, "
      f"gap {spectral.gap:.3f} eV")

# 5. Plot the mean-field bands, the spectral function map and the density of states
window = (-14.0, 8.0)
fig, (ax_bands, ax_spec_map, ax_dos) = plt.subplots(
    1, 3, figsize=(14, 5), sharey=True, gridspec_kw={"width_ratios": [2.2, 2.2, 1.0]}
)

# Panel 1: mean-field bands
bs.subtract_reference().plot(ax=ax_bands, emin=window[0], emax=window[1])
ax_bands.axhline(0.0, color="k", linestyle="--", alpha=0.6)
ax_bands.set_title("Silicon Diamond: mean-field bands")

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
e_dos, dos = si.calc.dos(kpts={"size": (6, 6, 6), "gamma": True}, integration="tetrahedron")
ax_dos.plot(dos, e_dos - e_fermi, color="#d62728", lw=1.5, label="Tetrahedron DOS")
ax_dos.axhline(0.0, color="k", linestyle="--", alpha=0.6)
ax_dos.set_xlabel("DOS (states / eV)")
ax_dos.set_title("Density of States")
ax_dos.set_ylim(*window)
ax_dos.grid(True, linestyle="--", alpha=0.5)
ax_dos.legend(loc="upper right")

plt.tight_layout()
png_path = os.path.join(DATA, "si_bloch_adapt_vqe_bands.png")
fig.savefig(png_path, dpi=150)
print(f"Saved the figure to {png_path}")
