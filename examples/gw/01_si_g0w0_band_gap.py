"""Silicon diamond crystal: one-shot G0W0 quasiparticle band gap with crystal symmetry.

Runs a PBE PAW-LCAO SCF calculation on bulk Si (2x2x2 Gamma-centered mesh),
then evaluates G0W0 quasiparticle energies with and without IBZ crystal symmetry
reduction, comparing the Kohn-Sham and G0W0 direct/indirect gaps and printing
the quasiparticle table.
"""

from ase.build import bulk
from mandacaru import Mandacaru, _native

si = bulk("Si", "diamond", a=5.43)
si.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (2, 2, 2), "gamma": True},
)
energy = si.get_potential_energy()
print(f"Si PBE total energy: {energy:.6f} eV")

periodic = si.calc.result.periodic

# 1. G0W0 with crystal symmetry enabled (IBZ k- and q-point reduction)
gw_sym = _native.Session.crystal_g0w0(
    periodic,
    cutoff=1.8,
    bands=(4, 4),
    symmetry=True,
)
print(
    f"G0W0 (symmetry=True): ibz_k={gw_sym['ibz_kpoints']}/{gw_sym['full_kpoints']}, "
    f"ibz_q={gw_sym['ibz_qpoints']}/{gw_sym['full_kpoints']}, "
    f"wall={gw_sym['wall_time_s']:.3f}s"
)
print(
    f"  KS  direct gap = {gw_sym['ks_direct_gap']:.3f} eV, "
    f"indirect gap = {gw_sym['ks_indirect_gap']:.3f} eV"
)
print(
    f"  QP  direct gap = {gw_sym['qp_direct_gap']:.3f} eV, "
    f"indirect gap = {gw_sym['qp_indirect_gap']:.3f} eV"
)

# 2. G0W0 without symmetry reduction for direct verification
gw_nosym = _native.Session.crystal_g0w0(
    periodic,
    cutoff=1.8,
    bands=(4, 4),
    symmetry=False,
)
print(
    f"G0W0 (symmetry=False): wall={gw_nosym['wall_time_s']:.3f}s, "
    f"QP direct gap = {gw_nosym['qp_direct_gap']:.3f} eV"
)
print("\n" + gw_sym["txt"])
