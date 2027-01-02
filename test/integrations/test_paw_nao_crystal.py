"""Periodic PAW-NAO crystals: bulk, 1D chains, forces, stress, supercell folding, and float64 policy."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru

BASIS = {"name": "PAW-NAO", "size": "DZP", "integration_level": 0}


def si_calc(*, kpts=(1, 1, 1), xc="lda", precision="float64", extra=None):
    return Mandacaru(
        method="dft",
        xc=xc,
        basis=BASIS,
        kpts={"size": kpts, "gamma": True},
        precision=precision,
        trace=False,
        **(extra or {}),
    )


def test_float32_is_refused_by_name():
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.calc = si_calc(precision="float32")
    with pytest.raises(ValueError, match="PAW-NAO"):
        atoms.get_potential_energy()


def test_strained_cell_stress_displaced_force_and_grid_spacing_ignored():
    compressed = bulk("Si", "diamond", a=5.05)
    compressed.calc = si_calc(kpts=(2, 2, 2), extra={"grid_spacing": 0.45})
    stress_c = compressed.get_stress(voigt=False)
    assert stress_c[0, 0] < -0.005 and np.allclose(np.diag(stress_c), stress_c[0, 0], atol=1e-4)

    # Identical cell with different grid_spacing gives identical energy (atom-centered grid).
    compressed_alt = bulk("Si", "diamond", a=5.05)
    compressed_alt.calc = si_calc(kpts=(2, 2, 2), extra={"grid_spacing": 0.15})
    assert abs(compressed.get_potential_energy() - compressed_alt.get_potential_energy()) < 1e-8

    expanded = bulk("Si", "diamond", a=5.80)
    expanded.positions[1, 0] += 0.08
    expanded.calc = si_calc(kpts=(2, 2, 2))
    forces = expanded.get_forces()
    stress_e = expanded.get_stress(voigt=False)
    assert stress_e[0, 0] > 0.005
    assert forces[1, 0] < -0.05 and forces[0, 0] > 0.05
    assert np.abs(forces.sum(axis=0)).max() < 1e-6


def test_supercell_2x1x1_matches_primitive_two_kpoints():
    prim = bulk("Si", "diamond", a=5.43)
    prim.calc = si_calc(kpts=(2, 1, 1))
    e_prim_per_atom = prim.get_potential_energy() / len(prim)

    sc = prim.repeat((2, 1, 1))
    sc.calc = si_calc(kpts=(1, 1, 1))
    e_sc_per_atom = sc.get_potential_energy() / len(sc)
    assert abs(e_sc_per_atom - e_prim_per_atom) < 2e-3


def test_one_dimensional_lih_chain_runs_with_zero_transverse_stress():
    a = 3.60
    chain = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [0.46 * a, 0.03, 0.0]], cell=[a, 10.0, 10.0], pbc=[True, False, False])
    chain.calc = si_calc(kpts=(2, 1, 1))
    forces = chain.get_forces()
    stress = chain.get_stress(voigt=False)
    assert np.abs(forces.sum(axis=0)).max() < 1e-6
    assert abs(stress[1, 1]) < 1e-12 and abs(stress[2, 2]) < 1e-12


def test_spin_polarized_bcc_iron_converges_with_nonzero_moment():
    fe = bulk("Fe", "bcc", a=2.87)
    fe.set_initial_magnetic_moments([2.2])
    fe.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis=BASIS,
        kpts={"size": (1, 1, 1), "gamma": True},
        periodic_scf_options={"free_moment": True, "smearing_width": 0.25},
        trace=False,
    )
    energy = fe.get_potential_energy()
    assert np.isfinite(energy)
    assert abs(fe.calc.result._raw["magnetic_moment"]) > 1.0


def test_unbuilt_periodic_features_are_refused_by_name():
    for kwargs in (
        {"method": "vqe"},
        {"method": "dft", "xc": "lda", "solvent": "water"},
        {"method": "dft", "xc": "lda", "electric_field": [0.0, 0.0, 0.01]},
        {"method": "dft", "xc": "lda", "excited_state": {"root": 1}},
        {"method": "vqe", "embedding": {"xc": "lda", "active_atoms": [0]}},
        {"method": "dft", "xc": "lda", "save_state": "si_state.parquet"},
    ):
        si = bulk("Si", "diamond", a=5.43)
        si.calc = Mandacaru(basis=BASIS, kpts={"size": (1, 1, 1), "gamma": True}, trace=False, **kwargs)
        with pytest.raises(NotImplementedError, match="PAW-NAO"):
            si.get_potential_energy()

    si = bulk("Si", "diamond", a=5.43)
    si.calc = si_calc(kpts=(1, 1, 1))
    si.get_potential_energy()
    for call in (
        lambda: si.calc.get_excitations(),
        lambda: si.calc.get_dielectric_function(),
        lambda: si.calc.get_real_time(),
        lambda: si.calc.get_partial_charges(),
        lambda: si.calc.get_magnetic_moments(),
    ):
        with pytest.raises(NotImplementedError, match="PAW-NAO"):
            call()
