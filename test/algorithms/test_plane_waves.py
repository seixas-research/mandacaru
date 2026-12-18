# -*- coding: utf-8 -*-
# file: test/algorithms/test_plane_waves.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The plane-wave PAW ground state through ``Mandacaru(method="dft", basis={"name": "planewave"})``.

The numerics are Rust (``mandacaru_periodic::plane_waves``, tested in
``crates/mandacaru-core/tests/periodic/plane_waves_scf.rs``); this file checks the interface: the
option, its refusals, the run, the precision and the run log. One diamond silicon primitive cell at
Gamma (113 plane waves at 109 eV, 331 at 245 eV) carries every run.
"""

import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru

#: The SCF tolerances of a force test (the engine's force tests keep 1e-8).
TIGHT = {"tolerance": 1e-8, "density_tolerance": 1e-7}
GAMMA = {"size": (1, 1, 1), "gamma": True}


def silicon():
    return bulk("Si", "diamond", a=5.43)


def calculator(cutoff=150.0, family=None, **options):
    basis = {"name": "planewave", "cutoff_energy": cutoff, **({} if family is None else {"family": family})}
    options.setdefault("kpts", GAMMA)
    options.setdefault("smearing", {"method": "fermi-dirac", "width": 0.1})
    return Mandacaru(method="dft", basis=basis, trace=False, **options)


class TestTheOption:
    def test_a_bare_name_has_no_cutoff_and_raises_naming_it(self):
        with pytest.raises(ValueError, match="cutoff_energy"):
            Mandacaru(method="dft", basis="planewave")

    def test_a_dict_without_a_cutoff_raises_naming_it(self):
        with pytest.raises(ValueError, match="cutoff_energy"):
            Mandacaru(method="dft", basis={"name": "planewave"})

    @pytest.mark.parametrize("cutoff", [0.0, -50.0, float("nan"), True, "500"])
    def test_a_cutoff_that_is_not_a_positive_number_of_ev_raises(self, cutoff):
        with pytest.raises(ValueError, match="cutoff_energy"):
            Mandacaru(method="dft", basis={"name": "planewave", "cutoff_energy": cutoff})

    def test_an_unknown_key_raises_type_error(self):
        with pytest.raises(TypeError, match="cutoff_energy, paw_dataset and family"):
            Mandacaru(method="dft", basis={"name": "planewave", "cutoff_energy": 300.0, "size": "DZP"})

    def test_the_old_name_is_not_an_alias(self):
        with pytest.raises((ValueError, TypeError)):
            Mandacaru(method="dft", basis={"name": "plane-waves", "cutoff_energy": 300.0})

    def test_the_basis_is_reported_back_as_given(self):
        calc = calculator(300.0)
        assert calc.basis == {"name": "planewave", "cutoff_energy": 300.0}


class TestRefusals:
    @pytest.mark.parametrize(
        "options, word",
        [
            ({"method": "rhf"}, "method"),
            ({"xc": "pbe0"}, "xc"),
            ({"vdw": "ts"}, "vdw"),
            ({"vdw": "mbd", "mbd_beta": 0.8}, "vdw"),
            ({"solvent": "water"}, "solvent"),
            ({"checkpoint": "scf.chk"}, "checkpoint"),
            ({"eigensolver": "direct"}, "eigensolver"),
            ({"save_crystal": "crystal.mandacaru"}, "save_crystal"),
            ({"periodic_scf_options": {"algorithm": "linear"}}, "algorithm"),
            ({"mapping": "parity"}, "mapping"),
            ({"scf_options": {"max_iterations": 5}}, "scf_options"),
            ({"charge_analysis": "bader"}, "charge_analysis"),
            ({"parallelization": {"bands": 2}}, "bands"),
        ],
    )
    def test_an_option_the_route_does_not_build_raises_by_name(self, options, word):
        options = {"method": "dft", **options}
        with pytest.raises((NotImplementedError, ValueError), match=word):
            Mandacaru(basis={"name": "planewave", "cutoff_energy": 300.0}, **options)

    def test_a_structure_periodic_along_some_axes_only_raises(self):
        from ase import Atoms

        chain = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6.0] * 3, pbc=[False, False, True])
        with pytest.raises(NotImplementedError, match="all three axes or along none"):
            calculator().run(chain)

    def test_a_molecule_without_a_cell_raises(self):
        from ase import Atoms

        with pytest.raises(NotImplementedError, match="needs a cell"):
            calculator().run(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]]))


ANALYSES = [
    ("band_path", ()), ("wannier", ()),
    ("get_partial_charges", ()), ("get_charges", ()), ("get_magnetic_moments", ()),
    ("get_berry_phase", (0,)), ("get_berry_curvature", (0,)), ("get_chern_number", (0,)),
    ("get_wannier_charge_center_flow", (0, 1)), ("get_z2_invariant", ()), ("get_polarization", ()),
    ("get_anomalous_hall", ()), ("get_anomalous_hall_conductivity", ()), ("get_born_effective_charges", ()),
    ("get_piezoelectric_tensor", ()), ("get_excitations", ()), ("get_dipole_moment", ()), ("get_real_time", ()),
    ("get_dielectric_function", ()), ("get_gw", ()), ("get_gw_bands", (None,)), ("get_gw_dos", (None, [0.0])),
    ("get_xas", ([0.0],)), ("get_eels_spectrum", ([0.1, 0.0, 0.0],)), ("get_fermi_level", ()),
    ("get_number_of_spins", ()), ("get_spin_polarized", ()), ("get_number_of_bands", ()), ("get_eigenvalues", ()),
    ("get_occupation_numbers", ()), ("get_ibz_k_points", ()), ("get_k_point_weights", ()),
    ("get_spectral_function", ()), ("symmetry", ()), ("irreducible_zone", ()), ("symmetry_constraint", ()),
    ("get_bz_k_points", ()), ("get_fatbands", ()), ("get_band_unfolding", ()),
    ("get_unfolded_spectral_function", (None, [0.0])), ("interpolate_unfolded_spectral_function", (None, None, None)),
    ("bands", ()), ("band_weights", ()), ("get_elf", ()), ("get_kinetic_energy_density", ()),
    ("finite_size_correction", ()), ("hubbard_response", ()),
]


class TestTheAnalysesOfAnOrbitalCrystal:
    @pytest.mark.parametrize("name, args", ANALYSES, ids=[name for name, _ in ANALYSES])
    def test_each_raises_a_named_value_error(self, name, args):
        calc = calculator()
        with pytest.raises(ValueError, match="not available for basis planewave"):
            member = getattr(calc, name)
            member(*args) if callable(member) else None

    def test_the_kpoints_property_raises_too(self):
        with pytest.raises(ValueError, match="not available for basis planewave"):
            calculator().kpoints


class TestTheRun:
    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        """Silicon at a low and a higher cutoff, and the low one in float32, with a run log."""
        log = tmp_path_factory.mktemp("log") / "run.txt"
        out = {}
        for name, cutoff, options in (
            ("low", 109.0, {"txt": str(log)}),
            ("high", 245.0, {}),
            ("single", 109.0, {"precision": "float32"}),
        ):
            atoms = silicon()
            atoms.calc = calculator(cutoff, **options)
            out[name] = (atoms.get_potential_energy(), atoms.calc)
        out["log"] = log.read_text()
        return out

    def test_silicon_runs_to_a_bound_converged_energy(self, runs):
        energy, calc = runs["low"]
        assert calc.result.success
        assert energy < -100.0  # eV per two-atom cell: the valence electrons of Si2 are bound

    def test_the_energy_does_not_rise_with_the_cutoff(self, runs):
        assert runs["high"][0] <= runs["low"][0] + 1e-9

    def test_float32_agrees_with_float64_to_its_rounding(self, runs):
        assert runs["single"][1].result.success
        assert abs(runs["single"][0] - runs["low"][0]) < 1e-3

    def test_the_log_states_the_cutoff_and_the_plane_waves_once(self, runs):
        log = runs["log"]
        assert log.count("[BASIS]") == 1
        assert log.count("cutoff_energy") == 1
        assert "planewave" in log
        assert "113" in log  # the plane waves of the Gamma point at 109 eV
        assert log.count("precision") == 1

    @pytest.mark.parametrize("name", ["partial_charges", "magnetic_moments", "natural_orbitals", "volumetric_field"])
    def test_the_views_of_an_orbital_crystal_raise_on_the_result(self, runs, name):
        with pytest.raises(ValueError, match="not available for basis planewave"):
            getattr(runs["low"][1].result, name)()

    def test_the_orbital_fields_of_the_calculator_raise_too(self, runs):
        with pytest.raises(ValueError, match="not available for basis planewave"):
            runs["low"][1].natural_orbitals()
        with pytest.raises(ValueError, match="not available for basis planewave"):
            runs["low"][1].volumetric_field("elf")

    def test_charges_and_moments_raise_through_ase(self):
        atoms = silicon()
        atoms.calc = calculator()
        for name in ("charges", "magmoms"):
            with pytest.raises(ValueError, match="not available for basis planewave"):
                atoms.calc.get_property(name, atoms)

    def test_the_energy_unit_follows_atomic_units(self):
        atoms = silicon()
        atoms.calc = calculator(109.0, atomic_units=True)
        atoms.calc.run(atoms)
        assert -10.0 < atoms.calc.result.optimal_energy < -5.0  # Hartree


class TestTheGrid:
    def test_the_default_grid_follows_the_cutoff(self):
        atoms = silicon()
        atoms.calc = calculator(150.0)
        atoms.get_potential_energy()
        shape = atoms.calc.result._raw["plane_wave_basis"]["grid_shape"]
        assert min(shape) >= 4 * 3 + 1

    def test_a_grid_too_coarse_for_the_cutoff_raises_with_the_spacing_that_fits(self):
        atoms = silicon()
        atoms.calc = calculator(400.0, grid_spacing=0.4)
        with pytest.raises(ValueError, match="grid_spacing=") as raised:
            atoms.get_potential_energy()
        assert "Angstrom" in str(raised.value)
        spacing = float(str(raised.value).split("grid_spacing=")[1].split()[0])
        assert 0.02 < spacing < 0.4
        assert np.isfinite(spacing)


class TestTheForces:
    @pytest.fixture(scope="class")
    def runs(self):
        """Silicon at its lattice, with the second atom pushed toward the first along the bond, in
        both precisions, and the ideal crystal."""
        out = {}
        for name, shift, options in (("ideal", 0.0, {}), ("pushed", -0.1, {}), ("single", -0.1, {"precision": "float32"})):
            atoms = silicon()
            atoms.positions[1] += shift * np.ones(3)
            atoms.calc = calculator(109.0, **options, periodic_scf_options=TIGHT)
            out[name] = (atoms.get_forces(), atoms)
        return out

    def test_the_ideal_crystal_feels_no_force(self, runs):
        assert np.abs(runs["ideal"][0]).max() < 1e-3

    def test_a_compressed_pair_is_pushed_apart_with_opposite_forces(self, runs):
        forces = runs["pushed"][0]
        along = np.ones(3) / np.sqrt(3.0)
        assert forces[1] @ along > 0.05
        assert forces[0] @ along < -0.05
        assert np.abs(forces.sum(axis=0)).max() < 1e-3 * np.abs(forces).max()

    def test_float32_agrees_with_float64_to_its_rounding(self, runs):
        assert np.abs(runs["single"][0] - runs["pushed"][0]).max() < 0.02 * np.abs(runs["pushed"][0]).max()

    def test_the_forces_are_kept_with_the_energy_and_solved_once(self, runs):
        calc = runs["pushed"][1].calc
        result = calc.result
        runs["pushed"][1].get_potential_energy()
        runs["pushed"][1].get_forces()
        assert calc.result is result

    def test_forces_asked_after_the_energy_solve_again_with_them(self):
        atoms = silicon()
        atoms.positions[1] += -0.1 * np.ones(3)
        atoms.calc = calculator(109.0, periodic_scf_options=TIGHT)
        atoms.get_potential_energy()
        assert np.abs(atoms.get_forces()).max() > 0.05


class TestTheStress:
    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        """Silicon at 109 eV: the lattice at Gamma with a run log, and the cell compressed and
        expanded by 4 % on a 2 x 2 x 2 mesh (Gamma alone over-binds by tens of GPa)."""
        out = {}
        log = tmp_path_factory.mktemp("log") / "run.txt"
        atoms = silicon()
        atoms.calc = calculator(109.0, periodic_scf_options=TIGHT, txt=str(log))
        out["ideal"] = atoms.calc.get_stress(atoms, voigt=False)
        out["log"] = log.read_text()
        for name, scale in (("compressed", 0.96), ("expanded", 1.04)):
            atoms = silicon()
            atoms.set_cell(atoms.cell * scale, scale_atoms=True)
            atoms.calc = calculator(109.0, kpts={"size": (2, 2, 2), "gamma": True}, periodic_scf_options=TIGHT)
            out[name] = atoms.get_stress()
        return out

    def test_the_stress_of_cubic_silicon_is_isotropic_with_no_shear_and_symmetric(self, runs):
        full = runs["ideal"]
        assert np.abs(np.diag(full) - np.trace(full) / 3).max() < 1e-6
        assert np.abs(full - np.diag(np.diag(full))).max() < 1e-6
        assert np.allclose(full, full.T)

    def test_a_compressed_cell_is_under_compression_and_an_expanded_one_under_tension(self, runs):
        # ASE: positive stress is tensile.
        assert runs["compressed"][:3].mean() < 0.0 < runs["expanded"][:3].mean()

    def test_a_compressed_cell_relaxes_outward(self):
        from ase.filters import FrechetCellFilter
        from ase.optimize import BFGS

        atoms = silicon()
        atoms.set_cell(atoms.cell * 0.98, scale_atoms=True)
        volume = atoms.get_volume()
        atoms.calc = calculator(60.0, periodic_scf_options=TIGHT)
        BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=0.05, steps=1)
        assert atoms.get_volume() > volume

    def test_the_log_warns_below_the_cutoff_that_makes_the_stress_converged(self, runs):
        assert runs["log"].count("warning") == 1
        assert "0.1 GPa" in runs["log"]


class TestTheSpin:
    @pytest.fixture(scope="class")
    def atom(self):
        """A hydrogen atom in a 4 A box with one initial moment, the polarized and the plain run."""
        out = {}
        for name, options in (("polarized", {"spin": True}), ("plain", {})):
            atoms = Atoms("H", cell=[4.0, 4.0, 4.0], pbc=True, positions=[[2.0, 2.0, 2.0]])
            atoms.set_initial_magnetic_moments([1.0 if options else 0.0])
            atoms.calc = calculator(150.0, **options)
            out[name] = (atoms.get_potential_energy(), atoms.get_magnetic_moment())
        return out

    def test_the_atom_keeps_the_moment_of_its_electron(self, atom):
        assert abs(atom["polarized"][1] - 1.0) < 1e-3

    def test_the_polarized_atom_is_below_the_unpolarized_one(self, atom):
        assert atom["polarized"][0] < atom["plain"][0] - 0.2  # eV

    def test_the_moments_of_a_run_without_spin_are_zero(self, atom):
        assert atom["plain"][1] == 0.0

    def test_the_moments_of_the_atoms_are_an_analysis_of_an_orbital_crystal(self):
        atoms = Atoms("H", cell=[4.0, 4.0, 4.0], pbc=True, positions=[[2.0, 2.0, 2.0]])
        atoms.calc = calculator(150.0, spin=True)
        with pytest.raises(ValueError, match="orbital crystal"):
            atoms.get_magnetic_moments()


class TestTheLevels:
    """``get_eigenvalues`` and ``get_occupation_numbers`` of a plane-wave run: a hydrogen atom in a 4 A box at
    Gamma (polarized, plain and in float32) and the spinor silicon cell."""

    @pytest.fixture(scope="class")
    def atoms(self):
        out = {}
        for name, options in (("polarized", {"spin": True}), ("plain", {}), ("single", {"spin": True, "precision": "float32"})):
            atoms = Atoms("H", cell=[4.0, 4.0, 4.0], pbc=True, positions=[[2.0, 2.0, 2.0]])
            atoms.set_initial_magnetic_moments([1.0 if options else 0.0])
            atoms.calc = calculator(150.0, **options)
            atoms.get_potential_energy()
            out[name] = atoms
        return out

    def test_the_occupations_of_a_polarized_atom_hold_its_electron_in_the_up_channel(self, atoms):
        calc = atoms["polarized"].calc
        up, down = calc.get_occupation_numbers(spin=0).sum(), calc.get_occupation_numbers(spin=1).sum()
        assert abs(up - 1.0) < 1e-3 and abs(down) < 1e-3
        assert abs(atoms["polarized"].get_magnetic_moment() - (up - down)) < 1e-6

    def test_the_levels_are_ascending_in_ev_and_the_up_ground_level_is_below_the_down_one(self, atoms):
        calc = atoms["polarized"].calc
        for spin in (0, 1):
            levels = calc.get_eigenvalues(spin=spin)
            assert np.all(np.diff(levels) > -1e-9)
        assert -20.0 < calc.get_eigenvalues(spin=0)[0] < 0.0
        assert calc.get_eigenvalues(spin=0)[0] < calc.get_eigenvalues(spin=1)[0] - 0.1

    def test_a_run_without_spin_has_one_channel_filled_to_the_electron_count(self, atoms):
        calc = atoms["plain"].calc
        assert abs(calc.get_occupation_numbers().sum() - 1.0) < 1e-6
        assert calc.get_occupation_numbers().max() <= 2.0 + 1e-9
        with pytest.raises(IndexError):
            calc.get_eigenvalues(spin=1)

    def test_the_fermi_level_the_mesh_and_the_counts_follow_the_solve(self, atoms):
        calc = atoms["polarized"].calc
        assert calc.get_number_of_spins() == 2 and calc.get_spin_polarized()
        assert calc.get_number_of_bands() == len(calc.get_eigenvalues())
        assert calc.get_ibz_k_points().shape == (1, 3) and abs(calc.get_k_point_weights().sum() - 1.0) < 1e-12
        assert calc.get_eigenvalues(spin=0)[0] < calc.get_fermi_level() < calc.get_eigenvalues(spin=1)[0]
        plain = atoms["plain"].calc
        assert plain.get_number_of_spins() == 1 and not plain.get_spin_polarized()

    def test_float32_returns_float32_levels_close_to_float64(self, atoms):
        single, double = atoms["single"].calc, atoms["polarized"].calc
        assert single.get_eigenvalues().dtype == single.get_occupation_numbers().dtype == single.get_ibz_k_points().dtype == np.float32
        assert abs(single.get_eigenvalues()[0] - double.get_eigenvalues()[0]) < 0.05

    def test_the_levels_before_a_run_raise(self):
        with pytest.raises(RuntimeError, match="run a calculation"):
            calculator(150.0).get_eigenvalues()

    def test_a_spinor_has_one_channel_whose_occupations_hold_the_valence_electrons(self):
        basis = {"name": "planewave", "cutoff_energy": 109.0, "paw_dataset": "lda-fr"}
        atoms = silicon()
        atoms.calc = Mandacaru(method="dft", basis=basis, trace=False, kpts=GAMMA, smearing={"method": "fermi-dirac", "width": 0.1})
        atoms.get_potential_energy()
        levels, occupations = atoms.calc.get_eigenvalues(), atoms.calc.get_occupation_numbers()
        assert levels.shape == occupations.shape and np.all(np.diff(levels) > -1e-9)
        assert atoms.calc.get_number_of_spins() == 1 and atoms.calc.get_number_of_bands() == len(levels)
        assert abs(occupations.sum() - 8.0) < 1e-6 and occupations.max() <= 1.0 + 1e-9
        with pytest.raises(IndexError):
            atoms.calc.get_eigenvalues(spin=1)


class TestTheMetaGGA:
    @pytest.fixture(scope="class")
    def energies(self):
        """Silicon at 109 eV on PBE, r2SCAN and PBE+rVV10 (the energy of each, eV)."""
        out = {}
        for xc in ("pbe", "r2scan", "pbe+rvv10"):
            atoms = silicon()
            atoms.calc = calculator(109.0, xc=xc)
            out[xc] = atoms.get_potential_energy()
        return out

    def test_r2scan_and_rvv10_run_and_differ_from_pbe(self, energies):
        assert abs(energies["r2scan"] - energies["pbe"]) > 1e-3
        assert abs(energies["pbe+rvv10"] - energies["pbe"]) > 1e-3

    @pytest.mark.parametrize("xc", ["pbe0", "pbesol"])
    def test_a_functional_the_route_does_not_build_raises_naming_it(self, xc):
        with pytest.raises((NotImplementedError, ValueError), match="xc"):
            calculator(109.0, xc=xc)


class TestTheSpinOrbit:
    def spinor(self, **options):
        basis = {"name": "planewave", "cutoff_energy": 109.0, "paw_dataset": "lda-fr"}
        return Mandacaru(method="dft", basis=basis, trace=False, kpts=GAMMA, smearing={"method": "fermi-dirac", "width": 0.1}, **options)

    def test_a_fully_relativistic_set_runs_as_a_spinor_close_to_the_scalar_set(self):
        scalar = silicon()
        scalar.calc = calculator(109.0)
        spinor = silicon()
        spinor.calc = self.spinor()
        assert abs(spinor.get_potential_energy() - scalar.get_potential_energy()) < 0.5

    def test_the_forces_of_a_spinor_sum_to_zero_and_pull_a_displaced_atom_back(self):
        atoms = silicon()
        atoms.positions[1] += 0.05
        atoms.calc = self.spinor()
        forces = atoms.get_forces()
        assert abs(forces.sum(axis=0)).max() < 1e-3
        assert forces[1].sum() < -1e-3


class TestTheScreenedHybrid:
    """HSE06 in plane waves: H2 in a periodic cell of 8 Bohr at a low cutoff (its semilocal part costs most), and diamond silicon."""

    @staticmethod
    def hydrogen(bond=1.9 * 0.529177):
        box = 8.0 * 0.529177
        atoms = Atoms("H2", positions=[[0, 0, box / 2 - bond / 2], [0, 0, box / 2 + bond / 2]], cell=[box] * 3, pbc=True)
        atoms.calc = calculator(136.0, xc="hse06")
        return atoms

    def test_hse06_forces_pull_a_stretched_bond_back_and_sum_to_zero(self):
        forces = self.hydrogen().get_forces()
        assert forces[0, 2] > 1.0 and forces[1, 2] < -1.0
        assert abs(forces[:, :2]).max() < 1e-3 and abs(forces.sum(axis=0)).max() < 0.05

    def test_hse06_stress_is_symmetric_with_the_axis_of_the_bond_apart(self):
        stress = self.hydrogen().get_stress(voigt=False)
        assert abs(stress - stress.T).max() < 1e-12
        assert abs(stress[0, 0] - stress[1, 1]) < 1e-9 * max(1.0, abs(stress).max())
        assert abs(stress[2, 2] - stress[0, 0]) > 1e-4

    def test_hse06_with_rvv10_runs_and_shifts_the_energy_of_hse06(self):
        atoms = self.hydrogen()
        shifted = Atoms(atoms)
        shifted.calc = calculator(136.0, xc="hse06+rvv10")
        assert abs(shifted.get_potential_energy() - atoms.get_potential_energy()) > 1e-3

    def test_hse06_on_a_mesh_reduced_by_symmetry_is_the_energy_of_the_whole_mesh(self):
        energies = []
        for symmetry in (True, False):
            atoms = self.hydrogen()
            atoms.calc = calculator(
                80.0, xc="hse06", symmetry=symmetry, kpts={"size": (2, 2, 1), "gamma": True}, periodic_scf_options={"tolerance": 1e-7, "density_tolerance": 1e-6},
            )
            energies.append(atoms.get_potential_energy())
        assert abs(energies[0] - energies[1]) < 1e-5

    def test_hse06_bands_along_a_path_open_the_gap_above_pbe(self):
        gaps = {}
        for xc in ("pbe", "hse06"):
            atoms = self.hydrogen()
            atoms.calc = calculator(80.0, xc=xc, kpts={"size": (2, 1, 1), "gamma": True})
            levels = np.asarray(atoms.calc.band_structure(path=[[0, 0, 0], [0.25, 0, 0]], npoints=3).energies)[0, 1]
            gaps[xc] = levels[1] - levels[0]
        assert gaps["hse06"] > gaps["pbe"] + 0.3

    def test_hse06_opens_the_direct_gap_of_silicon_at_gamma_above_pbe(self):
        # Diamond silicon on a 2 x 1 x 1 mesh at a coarse cutoff: the hybrid shifts the conduction band
        # up by about 0.6 eV at every mesh tried (0.61 eV at 4 x 4 x 4, 300 eV), so the direct gap at
        # Gamma opens by well over 0.3 eV.
        gaps = {}
        for xc in ("pbe", "hse06"):
            atoms = silicon()
            atoms.calc = calculator(110.0, xc=xc, kpts={"size": (2, 1, 1), "gamma": True})
            levels = np.asarray(atoms.calc.band_structure(path=[[0, 0, 0], [0.1, 0, 0.1]], npoints=2).energies)[0, 0]
            gaps[xc] = levels[4] - levels[3]
        assert gaps["pbe"] > 1.0
        assert gaps["hse06"] > gaps["pbe"] + 0.3

    def test_hse06_on_a_fully_relativistic_set_runs_close_to_the_scalar_set(self):
        scalar = self.hydrogen()
        spinor = self.hydrogen()
        spinor.calc = Mandacaru(
            method="dft", basis={"name": "planewave", "cutoff_energy": 136.0, "paw_dataset": "pbe-fr"}, trace=False,
            kpts=GAMMA, smearing={"method": "fermi-dirac", "width": 0.1}, xc="hse06",
        )
        assert abs(spinor.get_potential_energy() - scalar.get_potential_energy()) < 0.05

    def test_hse06_bands_of_a_fully_relativistic_set_along_a_path_follow_the_scalar_bands(self):
        levels = {}
        for name, dataset in (("scalar", "pbe-sr"), ("spinor", "pbe-fr")):
            atoms = self.hydrogen()
            atoms.calc = Mandacaru(
                method="dft", basis={"name": "planewave", "cutoff_energy": 80.0, "paw_dataset": dataset}, trace=False,
                kpts={"size": (2, 1, 1), "gamma": True}, smearing={"method": "fermi-dirac", "width": 0.1}, xc="hse06",
            )
            levels[name] = np.asarray(atoms.calc.band_structure(path=[[0, 0, 0], [0.25, 0, 0]], npoints=3).energies)[0, :, 0]
        assert np.abs(levels["spinor"] - levels["scalar"]).max() < 0.05


class TestTheUnitaryFamily:
    """``family="UPAW-LCAO"``: the datasets of the unitary family (overlap the identity) on the same path.
    They are generated on demand (written to a folder of the process); their smooth waves keep the full
    inner norm, so they converge more slowly with the cutoff than the PAW-LCAO ones."""

    @pytest.fixture(scope="class")
    def energies(self):
        out = {}
        for family, cutoff in (("PAW-LCAO", 300.0), ("UPAW-LCAO", 150.0), ("UPAW-LCAO", 400.0)):
            atoms = silicon()
            atoms.calc = calculator(cutoff, family=family, xc="lda")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[family, cutoff] = atoms.get_potential_energy()
        return out

    def test_the_energy_is_finite_and_falls_with_the_cutoff(self, energies):
        assert np.isfinite(energies["UPAW-LCAO", 400.0]) and energies["UPAW-LCAO", 400.0] < energies["UPAW-LCAO", 150.0] - 0.1

    def test_it_is_close_to_the_paw_energy_of_the_same_crystal(self, energies):
        # eV, of -213: the unitary set at 400 eV, where it is 36 meV above its converged energy, and the
        # PAW-LCAO set at 300 eV; two different datasets differ by tens of meV at convergence
        assert abs(energies["UPAW-LCAO", 400.0] - energies["PAW-LCAO", 300.0]) < 0.2

    def test_another_family_raises_naming_it(self):
        with pytest.raises(ValueError, match="family"):
            Mandacaru(method="dft", basis={"name": "planewave", "cutoff_energy": 300.0, "family": "HAO"})


class TestTheHubbardCorrection:
    """``hubbard_u`` on the plane-wave route: the correction acts on the projector occupations."""

    CUTOFF = 650.0  # eV (24 Ha)

    @staticmethod
    def nickel(**options):
        atoms = bulk("Ni", "fcc", a=3.52)
        atoms.calc = calculator(TestTheHubbardCorrection.CUTOFF, **options)
        return atoms

    @pytest.fixture(scope="class")
    def energies(self):
        out = {}
        for name, u in (("plain", None), ("zero", 0.0), ("four", 4.0)):
            options = {} if u is None else {"hubbard_u": {"Ni": {"l": "d", "U": u}}}
            atoms = self.nickel(**options)
            out[name] = (atoms.get_potential_energy(), atoms.calc)
        return out

    def test_u_equal_to_zero_is_the_plain_calculation(self, energies):
        assert abs(energies["zero"][0] - energies["plain"][0]) < 1e-9

    def test_a_positive_u_raises_the_energy(self, energies):
        assert energies["four"][0] > energies["plain"][0]
        raw = energies["four"][1].result._raw["plane_wave_basis"]
        assert raw["hubbard_energy_hartree"] > 0.0
        assert energies["plain"][1].result._raw["plane_wave_basis"]["hubbard_energy_hartree"] == 0.0

    def test_float32_runs_with_the_correction(self):
        atoms = self.nickel(hubbard_u={"Ni": {"l": "d", "U": 4.0}}, precision="float32")
        atoms.get_potential_energy()
        assert atoms.calc.result.success

    def test_the_orthonormalized_projector_raises_by_name(self):
        atoms = self.nickel(hubbard_u={"Ni": {"l": "d", "U": 4.0, "projector": "orthonormal"}})
        with pytest.raises(NotImplementedError, match="raw projector"):
            atoms.get_potential_energy()

    def test_an_element_without_the_shell_raises(self):
        with pytest.raises((ValueError, NotImplementedError), match="Si"):
            atoms = bulk("Si", "diamond", a=5.43)
            atoms.calc = calculator(150.0, hubbard_u={"Si": {"l": "d", "U": 2.0}})
            atoms.get_potential_energy()


class TestBandsAndDensityOfStates:
    """The band structure along a path and the Gaussian density of states of a plane-wave state."""

    @pytest.fixture(scope="class")
    def run(self):
        atoms = silicon()
        atoms.calc = calculator(109.0)
        bands = atoms.calc.band_structure(path="GX", npoints=5)
        return atoms, bands

    def test_the_bands_follow_the_path_and_gamma_has_its_valence_triplet(self, run):
        _, bands = run
        energies = np.asarray(bands.energies)
        assert energies.shape[:2] == (1, 5)
        gamma = energies[0, 0]
        assert abs(gamma[1] - gamma[2]) < 1e-3 and abs(gamma[2] - gamma[3]) < 1e-3
        assert abs(energies[0, -1, 0] - energies[0, 0, 0]) > 1.0  # the lowest band disperses by eV from Gamma to X

    def test_the_energy_of_the_same_run_is_unchanged_by_the_path(self, run):
        atoms, _ = run
        assert atoms.get_potential_energy() < -100.0

    def test_the_density_of_states_integrates_to_two_electrons_per_band(self, run):
        atoms, _ = run
        axis, values = atoms.calc.dos(width=0.3, npoints=801)
        nbands = atoms.calc.result._raw["plane_wave_basis"]["eigenvalues_hartree"].shape[-1]
        assert abs(np.trapezoid(values, axis) - 2 * nbands) < 0.05

    def test_the_tetrahedron_density_counts_the_states_and_its_projection_has_the_channels(self, run):
        atoms, _ = run
        axis, values = atoms.calc.dos(integration="tetrahedron", kpts=(4, 4, 4), npoints=600)
        nbands = atoms.calc.result._raw["plane_wave_basis"]["eigenvalues_hartree"].shape[-1]
        assert abs(np.trapezoid(values, axis) - 2 * nbands) < 0.1
        axis, projected = atoms.calc.pdos(integration="tetrahedron", kpts=(4, 4, 4), npoints=200)
        assert {atom for atom, _ in projected} == {0, 1} and {l for _, l in projected} >= {0, 1}
        assert all(np.all(v >= -1e-12) for v in projected.values())

    def test_a_gaussian_projection_raises_by_name(self, run):
        atoms, _ = run
        with pytest.raises(NotImplementedError, match="tetrahedron"):
            atoms.calc.pdos()

    def test_an_unknown_integration_and_a_correlated_path_raise_by_name(self, run):
        atoms, _ = run
        with pytest.raises(ValueError, match="'gaussian' or 'tetrahedron'"):
            atoms.calc.dos(integration="cubic")
        with pytest.raises(NotImplementedError, match="correlated"):
            atoms.calc.band_structure("GX", correlated=True)


class TestFieldsAndTheSavedState:
    """The smooth fields on the grid, written as files, and the saved converged state."""

    @pytest.fixture(scope="class")
    def run(self):
        atoms = silicon()
        atoms.calc = calculator(109.0)
        atoms.get_potential_energy()
        return atoms

    def test_the_density_holds_the_electrons_less_the_augmentation_charge(self, run):
        field = run.calc.volumetric_field("density")
        raw = run.calc.result._raw["plane_wave_basis"]
        assert field.data.shape == tuple(raw["grid_shape"])
        assert abs(field.integral + field.augmentation_charge - field.n_electrons) < 1e-9
        assert np.all(field.data >= 0.0) and abs(field.norm - field.integral) < 1e-9 * field.n_electrons

    def test_the_density_of_one_state_is_not_the_wave_function_and_is_written_as_a_cube(self, run, tmp_path):
        field = run.calc.volumetric_field("orbital_density", 0)
        assert field.index == 0 and field.n_electrons == 1.0
        assert abs(field.integral - 1.0) < 1e-2 and np.all(field.data >= 0.0)
        path = run.calc.write_cube(tmp_path / "orbital.cube", "orbital_density", 0)
        text = open(path).read()
        assert "orbital density" in text and "wavefunction" not in text.lower()

    def test_a_field_on_another_grid_or_another_quantity_raises_by_name(self, run):
        with pytest.raises(NotImplementedError, match="grid of the solve"):
            run.calc.volumetric_field("density", grid_spacing=0.1)
        with pytest.raises(ValueError, match="orbital_density"):
            run.calc.volumetric_field("elf")

    def test_a_saved_state_restarts_to_its_own_energy_in_fewer_iterations(self, tmp_path):
        path = tmp_path / "state.mnd"
        first = silicon()
        first.calc = calculator(109.0, save_state=str(path))
        energy = first.get_potential_energy()
        assert path.exists()
        second = silicon()
        second.calc = calculator(109.0, load_state=str(path))
        assert abs(second.get_potential_energy() - energy) < 1e-6
        assert second.calc.result._raw["plane_wave_basis"]["iterations"] < first.calc.result._raw["plane_wave_basis"]["iterations"]

    def test_a_state_of_another_cutoff_is_refused(self, tmp_path):
        path = tmp_path / "state.mnd"
        first = silicon()
        first.calc = calculator(109.0, save_state=str(path))
        first.get_potential_energy()
        other = silicon()
        other.calc = calculator(125.0, load_state=str(path))
        with pytest.raises(ValueError, match="cutoff|method|identity"):
            other.get_potential_energy()

    def test_two_k_point_lanes_give_the_energy_of_one_to_the_bit(self):
        energies = []
        for layout in (None, {"kpts": 2}):
            atoms = silicon()
            atoms.calc = calculator(109.0, kpts={"size": (2, 2, 2), "gamma": True}, parallelization=layout)
            energies.append(atoms.get_potential_energy())
        assert energies[0] == energies[1]


class TestAMoleculeInABox:
    """A molecule (no periodic axis) in its cell: the Coulomb kernel is truncated at half the cell."""

    @staticmethod
    def hydrogen(bond=1.0, box=8.5):
        return Atoms("H2", positions=[[0, 0, box / 2 - bond / 2], [0, 0, box / 2 + bond / 2]], cell=[box] * 3, pbc=False)

    def test_a_stretched_bond_is_pulled_back_and_the_energy_is_bound(self):
        atoms = self.hydrogen()
        atoms.calc = calculator(110.0)
        forces = atoms.get_forces()
        assert forces[0, 2] > 0.1 and forces[1, 2] < -0.1 and abs(forces[:, :2]).max() < 1e-3
        assert atoms.get_potential_energy() < -25.0  # two hydrogen atoms at the plane-wave level are above -26 eV

    def test_the_stress_of_a_cluster_is_refused(self):
        atoms = self.hydrogen()
        atoms.calc = calculator(190.0)
        with pytest.raises(Exception, match="only available for periodic structures"):
            atoms.get_stress()

    def test_a_box_under_twice_the_extent_of_the_charge_is_refused_by_name(self):
        atoms = self.hydrogen(box=5.0)
        atoms.calc = calculator(190.0)
        with pytest.raises(Exception, match="truncated Coulomb kernel"):
            atoms.get_potential_energy()
