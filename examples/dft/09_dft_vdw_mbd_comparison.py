"""Compare MBD@rsSCS, Tkatchenko-Scheffler (TS), and rVV10 dispersion in DFT."""
from ase import Atoms
from ase.build import bulk
from ase.units import GPa
from mandacaru import Mandacaru

# 1. Molecular Ar2 dimer near equilibrium (3.8 A) vs separated reference (8.0 A).
dimer = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 3.8]])
dimer.center(vacuum=4.0)

separated = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 8.0]])
separated.center(vacuum=4.0)

methods = (
    ("PBE", "pbe", None),
    ("PBE+TS", "pbe", "ts"),
    ("PBE+MBD", "pbe", "mbd"),
    ("PBE+rVV10", "pbe", "rvv10"),
)

print("=== Ar2 Dimer (d = 3.8 A vs 8.0 A) ===")
for label, xc, vdw in methods:
    kwargs = dict(
        method="dft",
        xc=xc,
        vdw=vdw,
        basis={"name": "PAW-LCAO", "size": "DZP"},
        grid_spacing=0.25,
    )
    dimer.calc = Mandacaru(**kwargs)
    e_dimer = dimer.get_potential_energy()
    fz = dimer.get_forces()[1, 2]

    separated.calc = Mandacaru(**kwargs)
    e_sep = separated.get_potential_energy()

    e_bind_mev = (e_dimer - e_sep) * 1e3
    disp = dimer.calc.result.dispersion
    disp_txt = " (in XC)" if vdw == "rvv10" else f"{(0.0 if disp is None else disp['energy_ev'] * 1e3):+8.2f} meV"
    print(f"{label:10s}  E_bind = {e_bind_mev:+8.2f} meV   E_disp = {disp_txt:>12s}   Fz(Ar2) = {fz:+.4f} eV/A")

# 2. Periodic rocksalt LiH crystal (2x2x2 IBZ k-mesh) with dispersion forces & stress.
crystal = bulk("LiH", "rocksalt", a=4.08)
print("\n=== Periodic LiH Crystal (2x2x2 k-mesh) ===")
for label, xc, vdw in methods:
    crystal.calc = Mandacaru(
        method="dft",
        xc=xc,
        vdw=vdw,
        basis={"name": "PAW-LCAO", "size": "SZ"},
        grid_spacing=0.25,
        kpts=(2, 2, 2),
    )
    energy = crystal.get_potential_energy()
    stress = crystal.get_stress()
    pressure_gpa = -sum(stress[:3]) / 3.0 / GPa
    disp = crystal.calc.result.dispersion
    disp_txt = " (in XC)" if vdw == "rvv10" else f"{(0.0 if disp is None else disp['energy_ev'] * 1e3):+8.2f} meV"
    print(f"{label:10s}  E_tot = {energy:10.4f} eV   E_disp = {disp_txt:>12s}   P = {pressure_gpa:+.3f} GPa")
