"""First-principles NAO-AE DFPT EPC, Migdal-Eliashberg, and BCS superconductivity on fcc Al + Pb benchmark.

Demonstrates:
1. All-electron NAO-AE DFPT electron-phonon coupling on metallic fcc Al -> alpha^2 F(omega),
   Allen linewidths, lambda_{q,nu}, total lambda, omega_log, Debye temperature Theta_D,
   isotropic Migdal-Eliashberg equations, and first-principles BCS parameter approximation.
2. Standalone isotropic Migdal-Eliashberg (Matsubara + Marsiglio-Schlossmann-Carbotte real-axis
   tunneling DOS) vs McMillan / Allen-Dynes vs BCS parameter approximation on a strong-coupling
   Pb-like alpha^2 F(omega) spectrum.
"""

from pathlib import Path

from ase.build import bulk
import numpy as np

from mandacaru import Mandacaru, solve_eliashberg

out_dir = Path("superconductivity_output")
out_dir.mkdir(exist_ok=True)

# 1. First-principles NAO-AE DFPT + EPC + Migdal-Eliashberg + BCS on fcc Al
al = bulk("Al", "fcc", a=4.05)
calc = Mandacaru(
    method="dft",
    xc="lda",
    basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
    kpts={"size": (4, 4, 4), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.4},
    symmetry=False,
    txt=str(out_dir / "al_output.txt"),
)
al.calc = calc
al.get_potential_energy()

sc_al = calc.get_superconductivity(
    q_mesh=(2, 2, 2),
    vdos_q_mesh=(6, 6, 6),
    elec_smearing_ev=0.35,
    phonon_smearing_mev=2.0,
    mu_star=0.10,
    fermi_velocity_ang_fs=20.2,
    fermi_bandwidth_ev=11.7,
)
print("=== First-Principles fcc Al (NAO-AE DFPT, 4x4x4 k / 2x2x2 q) ===")
print(f"  N(E_F) [per spin] = {sc_al.spectrum['dos_ef_per_spin_ev']:.4f} states / eV / cell")
print(f"  lambda            = {sc_al.lambda_ep:.4f}")
print(f"  omega_log         = {sc_al.spectrum['omega_log_k']:.1f} K")
print(f"  Theta_D^(2)       = {sc_al.bcs['debye_temperature_k']:.1f} K")
print(f"  V_eff (BCS)       = {sc_al.bcs['v_eff_ev']:.4f} eV*cell")
print(f"  gamma_n (Somm.)   = {sc_al.bcs['sommerfeld_mj_mol_k2']:.3f} mJ / (mol K^2)")
print(f"  Morel-Anderson u* = {sc_al.bcs['morel_anderson_mu_star']:.3f}")
sc_al.plot_a2f(path=out_dir / "al_a2f.png")
calc.close()

# 2. Strong-coupling Pb-like Eliashberg spectrum: Migdal-Eliashberg vs Allen-Dynes vs BCS
w_mev = np.linspace(0.0, 12.0, 300)
a2f_pb = 1.25 * np.exp(-0.5 * ((w_mev - 4.4) / 0.7) ** 2) + 0.95 * np.exp(-0.5 * ((w_mev - 8.5) / 0.8) ** 2)
a2f_pb[0] = 0.0

sc_pb = solve_eliashberg(
    w_mev,
    a2f_pb,
    dos_ef_per_spin_ev=0.25,
    mu_star=0.10,
    debye_temperature_k=105.0,
    cell_volume_bohr3=205.0,
    fermi_velocity_ang_fs=18.3,
    fermi_bandwidth_ev=9.5,
)
print("\n=== Strong-Coupling Pb-like Benchmark (Migdal-Eliashberg vs Allen-Dynes vs BCS) ===")
print(f"  lambda                  = {sc_pb.lambda_ep:.3f}")
print(f"  omega_log               = {sc_pb.spectrum['omega_log_k']:.1f} K")
print(f"  T_c (Migdal-Eliashberg) = {sc_pb.tc_eliashberg_k:.3f} K")
print(f"  T_c (Allen-Dynes)       = {sc_pb.tc_allen_dynes_k:.3f} K")
print(f"  T_c (McMillan)          = {sc_pb.tc_mcmillan_k:.3f} K")
print(f"  T_c (BCS renormalized)  = {sc_pb.tc_bcs_k:.3f} K")
print(f"  T_c (BCS bare)          = {sc_pb.bcs['tc_bcs_bare_k']:.3f} K")
print(f"  Delta_0 (real-axis)     = {sc_pb.delta_0_mev:.4f} meV")
print(f"  2*Delta_0 / (k_B T_c)   = {sc_pb.eliashberg['gap_ratio_2delta_kbtc']:.3f} (BCS weak limit = 3.528)")
print(f"  B_c(0) (BCS estimate)   = {sc_pb.bcs['critical_field_tesla']:.4f} T")
print(f"  xi_0   (BCS coherence)  = {sc_pb.bcs['coherence_length_nm']:.1f} nm")

sc_pb.plot_a2f(path=out_dir / "pb_a2f.png")
sc_pb.plot_gap(path=out_dir / "pb_gap_and_dos.png")
print(f"\nSaved plots to {out_dir.resolve()}")
