# -*- coding: utf-8 -*-
# file: test/algorithms/test_dft.py

# This code is part of Mandacaru.
# MIT License

"""Closed-shell Kohn-Sham DFT behind ``Mandacaru(method="dft")``."""

import os
import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError

from mandacaru import Mandacaru
from mandacaru.units import from_hartree, to_hartree

#: An all-electron basis with two functions per H atom.
NAO_DZ = {"name": "NAO-AE", "size": "DZ"}
#: The unconfined single-zeta PAW-LCAO basis: the first function is the
#: dataset's own bound smooth partial wave, the reference atom's solution.
PAW_SZ_FREE = {"name": "PAW-LCAO", "size": "SZ", "energy_shift": None}


def h2():
    """Small closed-shell molecule on a fixed real-space box."""
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6] * 3)


def _run(atoms, **options):
    atoms.calc = Mandacaru(method="dft", trace=False, **options)
    return atoms.get_potential_energy()


def _gap(scf):
    """HOMO-LUMO gap (Ha) of a spin-restricted Kohn-Sham state."""
    levels, occupied = scf.mo_energies, scf.n_occupied
    return levels[occupied] - levels[occupied - 1]


@pytest.fixture(scope="module",
                params=["lda", "pbe", "rpbe", "pbesol", "r2scan", "hse06",
                        "b3lyp", "pbe0", "pbe+rvv10", "r2scan+rvv10"])
def converged(request):
    """An H2 Kohn-Sham run in a basis with more than one function per atom."""
    atoms = h2()
    energy = _run(atoms, xc=request.param, grid_spacing=0.3, basis=NAO_DZ)
    return request.param, atoms, energy


class TestTheRun:
    def test_it_converges_and_reports_a_total_energy(self, converged):
        xc, atoms, energy = converged
        result = atoms.calc.result
        assert result.success
        assert result.method == "dft"
        assert energy == pytest.approx(result.optimal_energy)
        energies = result.scf.snapshot()
        assert energies["functional"] == xc
        assert energies["xc_energy"] < 0.0 < energies["hartree_energy"]
        assert atoms.calc.solver is None

    def test_the_eigenvalues_are_ordered_and_the_gap_is_positive(self, converged):
        _xc, atoms, _energy = converged
        scf = atoms.calc.result.scf
        assert np.all(np.diff(scf.mo_energies) >= 0)
        assert _gap(scf) > 0.0

    def test_the_kohn_sham_orbitals_export_a_quantum_problem(self, converged):
        """The exported Hamiltonian is written in the Kohn-Sham orbitals.

        Its reference determinant is the Kohn-Sham determinant, whose energy in
        the many-body Hamiltonian is the Hartree-Fock functional of those
        orbitals -- above the RHF minimum of the same basis -- and is what the
        quantum run reports as its ``reference_energy``.
        """
        _xc, atoms, _energy = converged
        result = atoms.calc.result
        state = result.reference_state()
        operator = result.qubit_hamiltonian()
        expectation = from_hartree(
            np.vdot(state, operator.matrix() @ state).real, "eV")
        rhf = h2()
        # The NAO-AE reference atom follows the functional, so RHF takes the run's resolved basis.
        reference = atoms.calc._basis_spec.get("reference_functional")
        rhf.calc = Mandacaru(method="rhf", trace=False, basis={**NAO_DZ, "reference_functional": reference})
        assert expectation >= rhf.get_potential_energy() - 1e-6
        post = Mandacaru(method="adapt-vqe", trace=False,
                         **result.as_quantum_problem())
        assert post.run().reference_energy == pytest.approx(expectation,
                                                            abs=1e-7)

    def test_it_cites_kohn_sham(self, converged):
        from mandacaru.utils.citations import citation_keys
        _xc, atoms, _energy = converged
        keys = citation_keys(method=atoms.calc.method)
        assert {"HohenbergKohn1964", "KohnSham1965"} <= set(keys)
        assert "Paier2005" not in keys          # no augmentation spheres


class TestConvergence:
    def test_stretched_h2_converges_with_every_functional(self):
        """A noise-level energy rise must not switch on the level shift.

        At 4 Angstrom the energy settles to 1e-9 Ha within a few iterations;
        a shift triggered by a 1e-10 Ha rise used to freeze the density change
        just above the tolerance for all 200 iterations.
        """
        for xc in ("lda", "pbe", "r2scan"):
            atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 4.0]],
                          cell=[8, 8, 12])
            atoms.center()
            _run(atoms, xc=xc, grid_spacing=0.25, basis={"name": "PAW-LCAO", "size": "SZ"})
            assert atoms.calc.result.scf.n_iterations < 30

    @pytest.mark.parametrize("basis,atomic_units", [
        ({"name": "NAO-AE", "size": "SZ"}, False),
        ({"name": "PAW-LCAO", "size": "SZ"}, False),
        ({"name": "PAW-LCAO", "size": "SZ"}, True),
    ])
    def test_the_history_holds_every_iteration(self, basis, atomic_units):
        """One record per iteration, ending where the convergence test
        stopped and on the electronic energy the state reports."""
        if basis["name"] == "NAO-AE":
            atoms = h2()
        else:
            from ase.build import molecule
            atoms = molecule("H2O")
            atoms.center(vacuum=2.0)
        atoms.calc = Mandacaru(method="dft", xc="pbe", basis=basis,
                               grid_spacing=0.35, trace=False,
                               atomic_units=atomic_units)
        energy = atoms.get_potential_energy()
        result = atoms.calc.result
        scf = result.scf
        assert result.energy_unit == ("Ha" if atomic_units else "eV")
        assert to_hartree(energy, "eV") == pytest.approx(
            result.energy_hartree, abs=1e-8)       # ASE's energy is in eV
        rows = scf.snapshot()["history"]
        assert [row[0] for row in rows] == list(range(1, scf.n_iterations + 1))
        assert rows[0][2] is None
        # A cold PAW run takes the exact sphere terms (the late switch-on, SPHERE_START_RESIDUAL =
        # 1e-2) at the iteration after the first whose density residual is below 1e-2, and restarts
        # its energy comparison there (the energies before and after describe two Hamiltonians):
        # that row, and only that row after the first, has no change, a dash.
        dashes = [i for i, row in enumerate(rows) if row[2] is None]
        if basis["name"] == "NAO-AE":
            assert dashes == [0]
        else:
            first_small = next(i for i, row in enumerate(rows) if row[3] < 1e-2)
            assert dashes == [0, first_small + 1]
        for before, after in zip(rows, rows[1:]):
            if after[2] is not None:
                assert after[2] == pytest.approx(after[1] - before[1], abs=2e-10)
        assert rows[-1][3] < 1e-8                    # what stopped it
        assert rows[-1][1] == pytest.approx(
            scf.snapshot()["electronic_energy"], abs=1e-9)

    def test_an_r2scan_scf_does_not_stall(self):
        """DIIS restarts: this geometry oscillated at 1e-8 Ha for 200
        iterations with an uninterrupted history (HISTORY.md, 2026-10-02)."""
        from ase.build import molecule
        atoms = molecule("H2O")
        atoms.center(vacuum=3.0)
        atoms.positions[1] += [0.03, -0.02, 0.04]
        atoms.positions[0, 2] -= 0.004
        _run(atoms, xc="r2scan", grid_spacing=0.25, basis={"name": "PAW-LCAO",
                                                "size": "DZP"})
        assert atoms.calc.result.success


class TestFunctionals:
    def test_the_gradient_corrections_lower_the_energy_of_h2(self):
        energies = {xc: _run(h2(), xc=xc, grid_spacing=0.35)
                    for xc in ("lda", "pbe", "r2scan")}
        assert energies["pbe"] < energies["lda"]
        assert energies["r2scan"] < energies["lda"]


class TestPAWLCAO:
    def test_the_reference_atom_recovers_its_valence_energy(self):
        """Be in its own smooth partial wave: the dataset's reference energy.

        With the unconfined single-zeta basis the Kohn-Sham solution *is* the
        reference atom, so the energy -- core correction and frozen one-center
        constant included -- is the dataset's ``reference_valence`` up to the
        grid error (about 1 mHa at grid_spacing = 0.2 Angstrom).
        """
        from mandacaru.pseudopotentials.environment import default_library_folder
        from mandacaru.pseudopotentials.families import lookup_family
        atoms = Atoms("Be", positions=[[4.0] * 3], cell=[8.0] * 3)
        energy = to_hartree(_run(atoms, xc="lda", grid_spacing=0.2, basis=PAW_SZ_FREE),
                            "eV")
        dataset = lookup_family("PAW-LCAO").get("Be", default_library_folder("lda"))
        assert dataset.nlcc.get("applied")
        assert energy == pytest.approx(
            dataset.energies["reference_valence"], abs=3e-3)

    def test_each_functional_on_its_own_set_is_silent(self):
        """By default LDA reads ``lda-sr`` and PBE and r2SCAN read
        ``pbe-sr`` (r2SCAN has no datasets of its own), with no warning."""
        from mandacaru.pseudopotentials.environment import default_library_folder
        from mandacaru.pseudopotentials.families import lookup_family
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for xc in ("lda", "pbe", "r2scan"):
                atoms = h2()
                energy = _run(atoms, xc=xc, grid_spacing=0.3, basis={"name": "PAW-LCAO", "size": "SZ"})
                assert np.isfinite(energy)
                folder = default_library_folder(xc)
                assert folder == ("lda-sr" if xc == "lda" else "pbe-sr")
                dataset = lookup_family("PAW-LCAO").get("H", folder)
                assert dataset.xc == ("lda" if xc == "lda" else "pbe")

    def test_another_set_warns_and_names_the_functional_s_own(self):
        # The warning names the folder of the PBE datasets.
        with pytest.warns(RuntimeWarning, match="different functionals; "
                          r"Mandacaru\(paw_dataset='pbe-sr'\)"):
            _run(h2(), xc="r2scan", grid_spacing=0.3, basis={"name": "PAW-LCAO", "size": "SZ"},
                 paw_dataset="lda-sr")
        with pytest.warns(RuntimeWarning, match="different functionals; "
                          r"Mandacaru\(paw_dataset='lda-sr'\)"):
            _run(h2(), xc="lda", grid_spacing=0.3, basis={"name": "PAW-LCAO", "size": "SZ"},
                 paw_dataset="pbe-sr")

    def test_a_paw_hybrid_converges_with_screened_pair_integrals(self):
        """Screened exact exchange on PAW-LCAO contracts augmented
        short-range pair integrals and converges successfully."""
        atoms = h2()
        energy = _run(atoms, xc="hse06", grid_spacing=0.35,
                      basis={"name": "PAW-LCAO", "size": "SZ"})
        result = atoms.calc.result
        assert result.success
        # Re-pinned from -30.320738 (2026-11-01): that run added the bare
        # one-center exchange to the screened pair integrals and left out the
        # spheres' frozen short-range semilocal exchange (-0.18 eV on H2). Then
        # -30.140551 -> -30.139526 eV with the regenerated hydrogen dataset
        # (H2 has no core, so the core-valence exchange does not enter). Then
        # -30.146537 eV on 2026-12-16, when the spheres took the all-electron side of the
        # grid's hole(0) - PBE_x replacement (-7.0 meV on H2).
        # 2026-12-22: -30.146537 -> -29.924484 eV with the default basis at energy_shift 0.02 eV
        # (was 0.1): a single-zeta orbital confined less is a worse variational basis (the same
        # SZ H2 gains 0.40 eV from confining at all, test_paw_energy_shift), so the minimal-basis
        # energy rises by 0.22 eV; DECISIONS 2026-12-22 08:45 (the larger basis acts through the
        # added zetas, not the SZ shift).
        # 2026-12-22: -29.924484 -> -29.933235 eV (-8.8 meV): a hybrid's spheres now take the PBE
        # exchange-correlation remainder of the exact sphere terms, like the PBE parent, and keep
        # only the short-range exchange linear (HSE06 - PBE no longer carries the PBE remainder).
        assert energy == pytest.approx(-29.933235, abs=1e-3)
        energies = result.scf.snapshot()
        assert energies["functional"] == "hse06"
        assert energies["xc_energy"] < 0.0 < energies["hartree_energy"]

    def test_a_paw_hybrid_on_the_hydrogen_atom_follows_the_spin_scaling(self):
        """HSE06 - PBE of the spin-polarized H atom (PAW-LCAO DZP, h 0.25, 9
        Angstrom box): the spheres' semilocal short-range exchange is evaluated
        with the exact spin-scaling relation, not as the unpolarized
        linearization, which missed 0.42 mHa on this one-electron system.
        The exact UKS value is -1.517 mHa (an all-electron radial SCF); the
        remaining 0.31 mHa is the PAW basis shape (the PAW PBE energy of this
        atom is 3.8 mHa high, and its one-center PBE carries the same
        unpolarized linearization). Before the correction: -2.248 mHa. Then
        -1.995 mHa on 2026-12-16, when the spheres took the all-electron side
        of the grid's hole(0) - PBE_x replacement (frozen, linear in the total
        density: 0.18 mHa from the exact value away, closed shells toward theirs),
        and -1.869 mHa once that term carried its exact spin-scaling remainder,
        the same one the short-range part carries (0.48 -> 0.35 mHa from -1.517;
        every closed shell is bit-identical to before)."""
        energy = {}
        for xc in ("pbe", "hse06"):
            atoms = Atoms("H", positions=[[0, 0, 0]], cell=[9] * 3,
                          magmoms=[1.0])
            atoms.center()
            energy[xc] = _run(atoms, xc=xc, grid_spacing=0.25,
                              basis={"name": "PAW-LCAO", "size": "DZP"})
        difference = to_hartree(energy["hse06"] - energy["pbe"], "eV")
        # 2026-12-22: -1.869 -> -1.665 mHa. A hybrid's spheres took the exact Hartree remainder but
        # kept xc linear on 2026-12-17, which moved HSE06 - PBE by the PBE sphere remainder
        # (+0.026 mHa measured at HEAD); they now take the PBE xc remainder like the parent and
        # keep only the short-range exchange linear. 0.15 mHa from the exact -1.517 (was 0.35).
        assert difference == pytest.approx(-0.001665, abs=0.00005)

    @pytest.mark.parametrize("molecule_, h, shift, homo", [
        ("H2O", 0.3, 0.018403, -1.498), ("H2", 0.25, -0.003956, -1.218)])
    def test_the_paw_hybrid_shift_of_a_closed_shell_is_pinned(
            self, molecule_, h, shift, homo):
        """HSE06 - PBE and the HOMO shift (PAW-LCAO DZP, pbe-sr, 9 Angstrom
        box): water +16.23 mHa and HOMO shift -1.599 eV, hydrogen -3.95 mHa.
        Re-pinned on 2026-12-16 from +17.07 mHa / -1.608 eV and -3.64 mHa: the
        spheres now carry the all-electron side of the grid's hole(0) - PBE_x
        replacement (water -1.04 mHa, hydrogen -0.34 mHa, measured on the v4 set
        against +17.26 and -3.61 mHa before it; the +17.07 pin was already stale on
        the v4 set).
        Re-pinned on 2026-12-22 from +16.23 mHa / -1.599 eV and -3.948 mHa / -1.237 eV to
        +18.40 mHa / -1.498 eV and -3.956 mHa / -1.218 eV: the spheres of a hybrid take the PBE
        exchange-correlation remainder like the PBE parent (only the short-range exchange stays
        linear), so HSE06 - PBE no longer carries the PBE sphere remainder. Water moves toward
        the all-electron valence-only +20.98 mHa, hydrogen's energy shift by 8 micro-Ha.
        Water was +13.49 mHa and -1.616 eV (the Python-era engine, and the
        first native one) before the oxygen 1s core exchanged with the valence
        under the screened kernel; hydrogen has no core and did not move.
        The physics target is higher: the all-electron valence-only value for
        this water is +20.98 mHa (valence-only exact exchange, valence-only
        short-range semilocal exchange, the hole(0) full-range term, no
        core-valence exchange; pyscf, aug-cc-pVTZ), so the PAW number is
        known to sit below it (about 3.9 mHa at h 0.3 on water; the PAW
        development log attributes it: the exact exchange is right,
        the grid converges slowly for hard p shells, and the spheres carry no
        one-center correction of the full-range hole(0) term). Do not tighten
        this pin toward 20.98: it guards against regressions, not accuracy. The water
        case also decides the one-center short-range exchange of the spheres (an SZ water at
        h 0.3 gave +19.6 mHa and was a test of its own until 2026-12-08)."""
        geometry = {
            "H2O": ("OHH", [[0, 0, 0.1173], [0, 0.7572, -0.4692],
                            [0, -0.7572, -0.4692]]),
            "H2": ("HH", [[0, 0, 0], [0, 0, 0.74]]),
        }[molecule_]
        energy, level = {}, {}
        for xc in ("pbe", "hse06"):
            atoms = Atoms(geometry[0], positions=geometry[1], cell=[9] * 3)
            atoms.center()
            energy[xc] = _run(atoms, xc=xc, grid_spacing=h,
                              basis={"name": "PAW-LCAO", "size": "DZP"},
                              paw_dataset="pbe-sr")
            occupied = {"H2O": 4, "H2": 1}[molecule_]
            level[xc] = atoms.calc.get_eigenvalues()[occupied - 1]
        difference = to_hartree(energy["hse06"] - energy["pbe"], "eV")
        assert difference == pytest.approx(shift, abs=5e-5)
        assert level["hse06"] - level["pbe"] == pytest.approx(homo, abs=3e-3)


def lih():
    """LiH off axis: lithium carries a core correction, and every PAW-LCAO
    term (projectors, compensation charges, split local potential) is live."""
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0.1, 0, 1.55]],
                  cell=[8, 8, 9])
    atoms.center()
    return atoms


@pytest.fixture(scope="module")
def lih_forces():
    atoms = lih()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.25,
                           basis={"name": "PAW-LCAO", "size": "DZP"},
                           trace=False)
    forces = atoms.get_forces()
    result = atoms.calc.result
    # The raw (unprojected) Cartesian force: what the energy differentiates.
    return atoms, forces, result.forces(), result


@pytest.mark.parametrize("semilocal", ["pbe", "r2scan"])
def test_the_rvv10_force_repels_a_compressed_bond_in_an_all_electron_basis(semilocal):
    """Molecular PAW forces refuse nonlocal correlation, so the rVV10 force
    runs on the all-electron basis: H2 squeezed to 0.54 Angstrom is pushed
    apart along the bond, with equal and opposite forces, and the nonlocal
    term moves the semilocal force only slightly (it is a small correlation
    correction). The ``r2scan`` case is also the meta-GGA force of a compressed bond: finite,
    equal and opposite and repulsive."""
    force = {}
    for xc in (semilocal, f"{semilocal}+rvv10"):
        atoms = h2()
        atoms.positions[1, 2] = 0.54
        atoms.calc = Mandacaru(method="dft", xc=xc, grid_spacing=0.3,
                               basis=NAO_DZ, trace=False,
                               project_translation=False)
        forces = atoms.get_forces()
        assert atoms.calc.xc == xc
        assert np.all(np.isfinite(forces))
        assert forces[1, 2] == pytest.approx(-forces[0, 2])
        force[xc] = forces[1, 2]
    assert force[semilocal] > 1.0 and force[f"{semilocal}+rvv10"] > 1.0
    assert abs(force[f"{semilocal}+rvv10"] - force[semilocal]) < 0.2 * force[semilocal]



def test_a_float32_rvv10_radical_converges_with_forces():
    """At float32 the rVV10 correlation's local functions stay finite in the vacuum, where the
    density's fourth power underflows float32 (``0 / 0`` there once made the SCF fail): a float32
    NH2 on PAW-LCAO SZ converges to its float64 energy within float32 resolution, with finite
    forces."""
    from ase.build import molecule
    energies = {}
    for precision in ("float64", "float32"):
        atoms = molecule("NH2")
        atoms.center(vacuum=3.5)
        atoms.calc = Mandacaru(method="dft", xc="pbe+rvv10", grid_spacing=0.3,
                               basis={"name": "PAW-LCAO", "size": "SZ"}, precision=precision,
                               trace=False)
        energies[precision] = atoms.get_potential_energy()
        assert np.all(np.isfinite(atoms.get_forces()))
    assert abs(energies["float32"] - energies["float64"]) < 1e-2


class TestTheFunctionalNames:
    """``xc=`` takes the canonical names only; the constructor validates them
    before anything is built."""

    SZ = {"name": "PAW-LCAO", "size": "SZ"}

    @pytest.mark.parametrize("xc", ["lda", "pbe", "rpbe", "pbesol", "r2scan",
                                    "hse06", "b3lyp", "pbe0",
                                    "b2plyp", "pbe0-dh", "hse06-dh",
                                    "pbe+rvv10", "r2scan+rvv10", "hse06+rvv10"])
    def test_a_canonical_name_is_kept(self, xc):
        assert Mandacaru(method="dft", basis=self.SZ, xc=xc).xc == xc

    @pytest.mark.parametrize("xc", ["PBE", "lda+rvv10",
                                    "r2scan-rvv10", "r2scan_rvv10", "b3lyp+rvv10"])
    def test_any_other_spelling_is_refused(self, xc):
        with pytest.raises(ValueError, match="canonical XC name"):
            Mandacaru(method="dft", basis=self.SZ, xc=xc)

    def test_the_retired_dispersion_option_is_refused(self):
        with pytest.raises((TypeError, ValueError)):
            Mandacaru(method="dft", xc="pbe", dispersion="ts",
                      basis=self.SZ)

    @pytest.mark.parametrize("xc", ["pbe+rvv10", "r2scan+rvv10"])
    def test_the_rvv10_forms_read_the_pbe_dataset_set(self, xc):
        from mandacaru.pseudopotentials.environment import default_library_folder
        assert default_library_folder(xc) == "pbe-sr"


class TestForces:
    def test_the_projected_forces_sum_to_zero(self, lih_forces):
        _atoms, forces, raw, result = lih_forces
        assert result.force_details["scheme"] == "analytic"
        assert np.allclose(forces.sum(axis=0), 0.0, atol=1e-10)
        assert np.allclose(forces, raw - raw.mean(axis=0), atol=1e-10)

    def test_a_semilocal_gradient_never_forms_the_two_electron_tensor(
            self, lih_forces):
        """Hartree enters through its potential and the compensation
        charges' scalars: the SCF's Poisson route is all the gradient reads."""
        atoms, _forces, _raw, _result = lih_forces
        assert not atoms.calc.integrals.has_eri

    def test_a_finite_difference_kinetic_operator_has_no_forces(self):
        """Forces differentiate the spectral kinetic operator only."""
        atoms = h2()
        atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3,
                               basis=NAO_DZ, kinetic="fd", trace=False)
        with pytest.raises(PropertyNotImplementedError, match="forces"):
            atoms.get_forces()


class TestTheEnergySurface:
    """The energy of a molecule moved a few thousandths of an Angstrom is a
    smooth function of the displacement (K1)."""

    @staticmethod
    def _roughness(xc):
        """RMS residual (micro-Hartree) of a cubic fit to the energy of
        water with its oxygen moved along z, on a grid that follows the
        molecule: 7 points over +-0.0045 Angstrom, SZ, ``grid_spacing`` 0.3."""
        from ase.build import molecule

        base = molecule("H2O")
        base.center(vacuum=4.0)
        steps = np.arange(-3, 4) * 0.0015
        energies = []
        for step in steps:
            atoms = base.copy()
            atoms.positions[0, 2] += step
            atoms.calc = Mandacaru(method="dft", xc=xc, grid_spacing=0.3,
                                   basis={"name": "PAW-LCAO", "size": "SZ"},
                                   trace=False)
            energies.append(to_hartree(atoms.get_potential_energy(), "eV"))
        energies = np.array(energies) * 1e6
        fit = np.polyval(np.polyfit(steps, energies, 3), steps)
        return float(np.sqrt(np.mean((energies - fit) ** 2)))

    def test_the_r2scan_energy_surface_is_smooth(self):
        """Measured (micro-Hartree rms): r2SCAN 0.0003, PBE 0.0001.  Before
        the density gradient came from the orbitals' product rule (the
        grid's derivative of the sampled density, while tau is the
        orbitals') r2SCAN gave 0.016, and with the spectral density
        gradient of v26.10.16 and earlier 0.49: the bound sits above the
        measured value and below both of those."""
        assert self._roughness("r2scan") < 0.005


class TestForcesAfterTheEnergy:
    """ASE asks for the forces of a geometry whose energy it already has:
    the converged state serves them, a new geometry converges its own."""

    @staticmethod
    def _calculator(calls, **options):
        """A calculator that records every SCF it runs (``run``)."""
        calc = Mandacaru(method="dft", xc=options.pop("xc", "lda"),
                         grid_spacing=0.35, basis=NAO_DZ, trace=False,
                         **options)
        original = calc.run

        def counting(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        calc.run = counting
        return calc

    def test_the_forces_do_not_repeat_the_scf(self):
        calls = []
        atoms = h2()
        atoms.calc = self._calculator(calls)
        energy = atoms.get_potential_energy()
        result = atoms.calc.result
        forces = atoms.get_forces()
        assert len(calls) == 1
        assert atoms.calc.result is result
        assert atoms.get_potential_energy() == energy
        fresh = h2()
        fresh.calc = self._calculator(calls)
        assert np.allclose(forces, fresh.get_forces(), atol=1e-9)
        assert len(calls) == 2                    # the fresh calculator's own

    def test_a_moved_atom_converges_again(self):
        calls = []
        atoms = h2()
        atoms.calc = self._calculator(calls)
        atoms.get_potential_energy()
        before = atoms.get_forces().copy()
        atoms.positions[1, 2] += 0.05
        atoms.get_forces()
        assert len(calls) == 2
        assert not np.allclose(before, atoms.get_forces())
        atoms.get_potential_energy()
        assert len(calls) == 2

    def test_forces_first_then_energy_run_once(self):
        calls = []
        atoms = h2()
        atoms.calc = self._calculator(calls)
        atoms.get_forces()
        atoms.get_potential_energy()
        assert len(calls) == 1

    def test_cleared_results_never_serve_forces(self):
        calls = []
        atoms = h2()
        atoms.calc = self._calculator(calls)
        atoms.get_potential_energy()
        atoms.calc.reset()
        atoms.get_forces()
        assert len(calls) == 2
        atoms.calc.results.clear()
        atoms.get_forces()
        assert len(calls) == 3


class TestOptions:
    def test_the_device_is_ignored(self):
        atoms = h2()
        energy = _run(atoms, grid_spacing=0.35, device="AER_simulator")
        assert np.isfinite(energy)

    def test_an_unknown_functional_is_refused_by_the_constructor(self):
        with pytest.raises(ValueError, match="canonical XC name"):
            Mandacaru(method="dft", xc="tpss")

    def test_a_hydrogen_atom_runs_fully_polarized(self):
        """One electron: an empty spin-down channel everywhere -- the
        full-polarization limit of the spin functionals, end to end."""
        atoms = Atoms("H", positions=[[0, 0, 0]], cell=[6] * 3)
        atoms.calc = Mandacaru(method="dft", grid_spacing=0.35, trace=False)
        energy = atoms.get_potential_energy()
        scf = atoms.calc.result.scf
        assert np.isfinite(energy) and atoms.calc.result.success
        assert list(scf.num_particles) == [1, 0]
        assert atoms.get_magnetic_moment() == pytest.approx(1.0)


def test_a_shot_budget_is_refused_without_a_quantum_state():
    """A Kohn-Sham run has no quantum state to measure: asking for shots
    must raise instead of silently running the classical calculation."""
    with pytest.raises(ValueError, match="quantum"):
        Mandacaru(method="dft", shots=100)


@pytest.fixture(scope="module")
def water_szp():
    """H2O in a small PAW-LCAO basis with polarization: s, p and d shells."""
    from ase.build import molecule
    atoms = molecule("H2O")
    atoms.center(vacuum=2.5)
    _run(atoms, xc="lda", grid_spacing=0.3, basis={"name": "PAW-LCAO", "size": "SZP"})
    return atoms


class TestTheMolecularSpectrum:
    def test_the_dos_holds_every_level_and_the_electrons(self, water_szp):
        calc = water_szp.calc
        energies, dos = calc.dos(width=0.1)
        levels = calc.get_eigenvalues()
        assert np.trapezoid(dos, energies) == pytest.approx(2 * len(levels),
                                                            rel=1e-6)
        mu = calc.get_fermi_level()
        assert levels[3] <= mu < levels[4]                 # 8 valence electrons
        gap_center = 0.5 * (levels[3] + levels[4])
        below = energies < gap_center
        assert np.trapezoid(dos[below], energies[below]) == pytest.approx(
            8.0, abs=1e-6)

    def test_a_molecule_has_no_band_structure_or_k_mesh(self, water_szp):
        calc = water_szp.calc
        with pytest.raises(RuntimeError, match="periodic"):
            calc.band_structure()
        with pytest.raises(RuntimeError, match="periodic"):
            calc.dos(kpts=(2, 2, 2))
        assert calc.get_ibz_k_points().shape == (1, 3)

    def test_the_spectrum_needs_a_run(self):
        calc = Mandacaru(method="dft", trace=False)
        with pytest.raises(RuntimeError, match="run a calculation"):
            calc.dos()


def _oxygen(moments):
    from ase.build import molecule
    atoms = molecule("O2")
    atoms.center(vacuum=2.5)
    atoms.set_initial_magnetic_moments(moments)
    return atoms


@pytest.fixture(scope="module")
def oxygen_triplet():
    atoms = _oxygen([1.0, 1.0])
    _run(atoms, xc="lda", grid_spacing=0.3, basis={"name": "PAW-LCAO", "size": "SZ"})
    return atoms


class TestUnrestricted:
    """Spin-unrestricted Kohn-Sham, selected by n_alpha != n_beta."""

    def test_triplet_oxygen_is_below_the_spin_restricted_ensemble(
            self, oxygen_triplet):
        """Spin-restricted O2 holds one electron of each spin in each of its two
        degenerate pi* orbitals: Fermi-Dirac occupations of an exactly
        degenerate shell, whatever the width, so the energy is the
        zero-temperature ensemble's. Hund's triplet lies 0.945 eV below it (SZ,
        LDA, default basis; 0.943 eV with the earlier 0.1 eV confinement; the
        crystal path found 0.778 eV with the library of the first pin). Filling one member
        instead gave a symmetry-broken determinant 0.52 eV higher, or a
        stationary point tens of eV higher, reported as converged."""
        singlet = _oxygen([0.0, 0.0])
        e_singlet = _run(singlet, xc="lda", grid_spacing=0.3,
                         basis={"name": "PAW-LCAO", "size": "SZ"})
        e_triplet = oxygen_triplet.get_potential_energy()
        # 2026-12-22: -860.0362 -> -860.06079 eV, -0.778 -> -0.94495 eV (STATUS_LOG
        # 2026-12-22 basisdefault; the same run with the earlier 0.1 eV basis gives
        # -860.11345 eV, 0.054 eV lower: a less confined minimal basis is a worse one).
        assert e_triplet - e_singlet == pytest.approx(-0.94495, abs=0.01)
        assert e_singlet == pytest.approx(-860.06079, abs=1e-3)
        # The Mermin free energy is lower by the width times the entropy of
        # four half-filled spin orbitals, 4 ln 2.
        width = 1e-4 * 27.211386245988
        assert singlet.get_potential_energy(force_consistent=True) == pytest.approx(
            e_singlet - width * 4 * np.log(2), abs=1e-6)
        assert singlet.calc.get_number_of_spins() == 1
        scf = singlet.calc.result.scf
        reference = singlet.calc.native_reference
        assert reference.snapshot()["ensemble"]
        assert reference.occupation.startswith("fractional (Fermi-Dirac")
        assert np.allclose(singlet.calc.get_occupation_numbers(),
                           [2, 2, 2, 2, 2, 1, 1, 0])
        assert scf.mo_energies[6] - scf.mo_energies[5] < 1e-6
        # The density is the ensemble's: the pi* pair holds half an
        # electron of each spin in each member, whatever its gauge.
        gamma = scf.rdm()
        occupations = np.linalg.eigvalsh(gamma)
        assert np.allclose(occupations, np.sort([0, 0.5, 0.5, 1, 1, 1, 1, 1] * 2),
                           atol=1e-8)

    def test_a_tilted_oxygen_takes_fractional_occupations(self):
        """With the bond tilted by 0.02 Angstrom the pi* pair is no longer
        exactly degenerate. The integer restricted state there is not aufbau
        (its doubly occupied member lay 0.039 Ha above the empty one, 0.52 eV
        above the axis ensemble); the Fermi-Dirac occupations meet the two
        levels instead, near one electron each. Their Kohn-Sham energy is the
        zero-temperature one: the same to 1e-6 eV at widths of 3e-3 and 1e-3 Ha
        as at the default 1e-4 Ha. The triplet lies 0.776 eV below it."""
        energies = {}
        for label, moments in (("closed", [0.0, 0.0]), ("triplet", [1.0, 1.0])):
            atoms = _oxygen(moments)
            atoms.positions[1, 0] += 0.02
            energies[label] = _run(atoms, xc="lda", grid_spacing=0.3,
                                   basis={"name": "PAW-LCAO", "size": "SZ"})
            assert atoms.calc.result.scf.converged
            snapshot = atoms.calc.native_reference.snapshot()
            assert snapshot["aufbau_inversion"] is None
            assert snapshot["ensemble"] == (label == "closed")
        # -860.038117 eV with the dataset library of the first pin; the
        # regenerated library gives -860.038343 eV (2.3e-4 eV lower).
        # 2026-12-22: -860.038343 -> -860.062656 eV with the default basis.
        assert energies["closed"] == pytest.approx(-860.062656, abs=1e-4)
        assert energies["triplet"] - energies["closed"] == pytest.approx(-0.94505, abs=0.01)

    def test_the_ensemble_force_repels_a_compressed_bond(self):
        """OH on its axis, squeezed to 0.80 Angstrom: the beta electron of the
        pi pair is shared by its two exactly degenerate members (fixed
        occupations, each orbital weighted by its occupation) and the
        hydrogen is pushed away from the oxygen along the axis, which keeps the
        symmetry and so the ensemble."""
        atoms = Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.80]], cell=[6, 6, 7])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, trace=False,
                               project_translation=False,
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        forces = atoms.get_forces()
        snapshot = atoms.calc.native_reference.snapshot()
        assert snapshot["ensemble"] and snapshot["aufbau_inversion"] is None
        assert np.allclose(atoms.calc.get_occupation_numbers(spin=1)[:4], [1, 1, 0.5, 0.5])
        assert forces[1, 2] > 1.0
        assert np.allclose(forces[:, :2], 0.0, atol=1e-3)     # the symmetry holds

    def test_a_fractional_hybrid_force_repels_a_compressed_bond(self):
        """The screened exchange of fractional orbitals pairs them with
        ``f_i f_j``: OH (HSE06) on its axis, whose beta pi electron is shared by
        the two members, squeezed to 0.80 Angstrom, pushes the hydrogen away
        along the axis. (Off the axis by 0.08 Angstrom the exact
        exchange opens the pi gap and the HSE06 state is integer and aufbau.)"""
        atoms = Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.80]], cell=[6, 6, 7])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="hse06", grid_spacing=0.3, trace=False,
                               project_translation=False,
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        forces = atoms.get_forces()
        assert atoms.calc.native_reference.snapshot()["ensemble"]
        assert np.allclose(atoms.calc.get_occupation_numbers(spin=1)[:4], [1, 1, 0.5, 0.5])
        assert forces[1, 2] > 1.0

    def test_an_ensemble_takes_an_energy_active_space_and_refuses_an_mp2_one(self):
        """An active space ranked by the orbital energies needs no determinant:
        it is built on a state with fractional occupations, whose electrons it
        keeps. A selection by MP2 is chosen from a determinant: it raises on
        that state, by name."""
        atoms = Atoms("OH", positions=[[0, 0, 0], [0, 0, 1.02]], cell=[6, 6, 7])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, trace=False,
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        atoms.get_potential_energy()
        reference = atoms.calc.native_reference
        assert reference.snapshot()["ensemble"]
        model = reference.active_model('{"method": "energy"}')
        assert model.n_spatial_orbitals == len(model.orbital_indices) > 0
        assert sum(model.num_particles) == 7
        with pytest.raises(NotImplementedError, match="integer-occupation reference"):
            reference.active_model('{"method": "mp2"}')

    def test_a_molecule_takes_fermi_dirac_gaussian_and_methfessel_paxton_smearing(self):
        """``smearing=`` sets the method and width of a molecular Kohn-Sham run;
        a Hartree-Fock calculation refuses the option."""
        def run(method, smearing):
            atoms = _oxygen([0.0, 0.0])
            atoms.calc = Mandacaru(method=method, xc="lda", grid_spacing=0.3, trace=False,
                                   smearing=smearing,
                                   basis={"name": "PAW-LCAO", "size": "SZ"})
            return atoms
        wide = run("dft", {"method": "fermi-dirac", "width": 1e-3 * 27.211386245988})
        e_fd = wide.get_potential_energy()
        assert e_fd == pytest.approx(-860.06079, abs=1e-3)
        assert "width 1.0e-3 Ha" in wide.calc.native_reference.occupation
        for method in ("gaussian", "methfessel-paxton"):
            smeared = run("dft", (method, 1e-3 * 27.211386245988))
            assert smeared.get_potential_energy() == pytest.approx(e_fd, abs=1e-3)
        with pytest.raises(ValueError, match="does not use: xc .*smearing"):
            run("rhf", 0.01)

    def test_the_moment_and_the_spin_channels(self, oxygen_triplet):
        calc = oxygen_triplet.calc
        scf = calc.result.scf
        assert calc.result.success
        assert list(scf.num_particles) == [7, 5]
        assert calc.get_number_of_spins() == 2
        assert oxygen_triplet.get_magnetic_moment() == pytest.approx(2.0)
        assert len(calc.get_eigenvalues(spin=1)) == len(
            calc.get_eigenvalues(spin=0))
        energies, dos = calc.dos(width=0.1)
        homo = max(calc.get_eigenvalues(spin=0)[6], calc.get_eigenvalues(spin=1)[4])
        lumo = min(calc.get_eigenvalues(spin=0)[7], calc.get_eigenvalues(spin=1)[5])
        below = energies < 0.5 * (homo + lumo)
        assert np.trapezoid(dos[below], energies[below]) == pytest.approx(
            12.0, abs=1e-6)

    def test_the_many_body_problem_is_exported_in_natural_orbitals(
            self, oxygen_triplet):
        result = oxygen_triplet.calc.result
        natural = result.natural_orbitals()
        model = result.scf.snapshot()["model_orbitals"]
        assert np.allclose(model.conj().T @ model, np.eye(len(model)), atol=1e-8)
        # The spin-summed one-body density matrix is diagonal in the exported
        # orbitals, its diagonal the natural occupations.
        gamma = np.asarray(result.scf.rdm())
        count = len(natural.occupations)
        assert np.allclose(gamma[:count, :count] + gamma[count:, count:],
                           np.diag(natural.occupations), atol=1e-7)
        assert result.num_particles == (7, 5)
        problem = result.as_quantum_problem()
        assert problem["num_particles"] == (7, 5)

    @pytest.mark.parametrize("xc", ["lda", "pbe", "r2scan"])
    def test_unrestricted_forces_repel_the_atoms_of_a_triplet_dimer(self, xc):
        """Triplet H2 (both electrons alpha, so unrestricted): the two atoms of
        the triplet repel each other at every distance. The spin-averaged
        gradient plus the magnetization term of LDA, PBE and r2SCAN give equal
        and opposite forces that push the atoms apart along the bond."""
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.9]], cell=[6, 6, 6],
                      magmoms=[1.0, 1.0])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc=xc, grid_spacing=0.35, trace=False,
                               project_translation=False,
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        forces = atoms.get_forces()
        assert atoms.calc.result.num_particles == (2, 0)
        assert forces[1, 2] == pytest.approx(-forces[0, 2], abs=1e-3)
        assert forces[1, 2] > 0.1

    def test_one_diis_for_both_spins_converges_the_hydroxyl_radical(self):
        """K26 for the Kohn-Sham loop: OH (DZP, hydrogen 0.2 Angstrom off the
        axis) did not converge in 300 plain iterations with one DIIS per spin;
        one set of coefficients for both spins takes 54."""
        atoms = Atoms("OH", positions=[[0, 0, 0], [0.2, 0, 1.02]],
                      cell=[6, 6, 7])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3,
                               trace=False, scf_options={"max_iterations": 100},
                               basis={"name": "PAW-LCAO", "size": "DZP"})
        atoms.get_potential_energy()
        scf = atoms.calc.result.scf
        assert scf.converged and scf.n_iterations < 100
        # Fermi-Dirac occupations at the default 1e-4 Ha. The beta pi pair is
        # split by 7.3e-4 Ha, seven widths, so it holds 0.69/0.31 of the
        # electron at this width. Narrowing the width moves the Kohn-Sham energy
        # monotonically toward the integer aufbau state, the pin before
        # (-446.050078 eV): -446.046855, -446.047457, -446.048202 and -446.048597
        # eV at 3e-3, 1e-3, 3e-4 and 1e-4 Ha, measured with the dataset library
        # of that day. With the regenerated library the default width gives
        # -446.048767 eV, the same to 1e-12 eV at a tolerance of 1e-12: the
        # pin moved by 1.7e-4 eV with the data, not with the SCF. 2026-12-22: the
        # default basis (energy_shift 0.02 eV, two semicore zetas) gives -446.504197 eV,
        # 0.455 eV below the pin (the earlier 0.1 eV basis gives -446.180959 eV on today's
        # library: the extra zetas of the default gain 0.32 eV in DZP).
        assert atoms.calc.native_reference.snapshot()["ensemble"]
        assert atoms.get_potential_energy() == pytest.approx(-446.504197,
                                                             abs=1e-4)


@pytest.fixture(scope="module")
def h2_hybrid():
    """H2 with HSE06 in a basis with more than one function per atom."""
    atoms = h2()
    _run(atoms, xc="hse06", grid_spacing=0.3, basis=NAO_DZ)
    return atoms


def _chain(mesh, moments=(0.0, 0.0), bond=0.74, **options):
    """An H2 chain (bond 0.74 Angstrom unless ``bond`` says otherwise, period 3 Angstrom, 5
    Angstrom of vacuum around it) on a Gamma-centered mesh along the chain, one thread, a coarse
    grid: the smallest crystal whose exchange needs a k-point mesh. A bond of 1.5 Angstrom puts
    the two atoms at equal spacing: every site is a center of reflection."""
    atoms = Atoms("H2", positions=[[0.0, 2.5, 2.5], [bond, 2.5, 2.5]], cell=[3.0, 5.0, 5.0],
                  pbc=True)
    atoms.set_initial_magnetic_moments(list(moments))
    settings = dict(
        method="dft", xc="hse06", grid_spacing=0.8, kpts={"size": mesh, "gamma": True},
        basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
        parallelization={"threads": 1}, trace=False)
    settings.update(options)
    atoms.calc = Mandacaru(**settings)
    return atoms


@pytest.fixture(scope="module")
def chain_hybrid():
    """The H2 chain on HSE06 at Gamma, converged once."""
    atoms = _chain((1, 1, 1), symmetry=False, exxdiv_treatment="gygi-baldereschi")
    atoms.get_potential_energy()
    return atoms


class TestHybrid:
    """``xc="hse06"``: generalized Kohn-Sham with short-range exact exchange."""

    def test_the_hybrid_opens_the_gap_and_lowers_the_homo(self, h2_hybrid):
        """The textbook effect: HSE06 - PBE moves the H2 HOMO down by ~1.2
        eV (an independent all-electron aug-cc-pVQZ calculation: -1.219 eV)."""
        assert h2_hybrid.calc.result.scf.snapshot()["functional"] == "hse06"
        pbe = h2()
        _run(pbe, xc="pbe", grid_spacing=0.3, basis=NAO_DZ)
        shift = (h2_hybrid.calc.get_eigenvalues()[0]
                 - pbe.calc.get_eigenvalues()[0])
        assert -1.5 < shift < -0.9
        assert _gap(h2_hybrid.calc.result.scf) > _gap(pbe.calc.result.scf)

    def test_forces_repel_a_compressed_bond(self):
        """The short-range tensor's derivative is the full one's minus the
        long-range one's: H2 squeezed to 0.54 Angstrom and tilted off its axis
        (so both components are nonzero) is pushed apart, with equal and
        opposite forces, and the reported energy is the one the force belongs to."""
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.05, 0, 0.54]],
                      cell=[6] * 3)
        _run(atoms, xc="hse06", grid_spacing=0.3, basis=NAO_DZ,
             project_translation=False)
        forces = atoms.get_forces()
        result = atoms.calc.result
        assert result.energy_hartree == pytest.approx(
            to_hartree(atoms.get_potential_energy(), "eV"), abs=1e-8)
        assert forces[1, 2] > 1.0 and forces[1, 0] > 0.0
        assert forces[1] == pytest.approx(-forces[0])

    def test_paw_hybrid_forces_repel_a_compressed_bond(self):
        """PAW-LCAO HSE06 gradient: H2 squeezed to 0.54 Angstrom is pushed apart."""
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.05, 0, 0.54]],
                      cell=[6] * 3)
        _run(atoms, xc="hse06", grid_spacing=0.35,
             basis={"name": "PAW-LCAO", "size": "SZ"},
             project_translation=False)
        forces = atoms.get_forces()
        assert forces[1, 2] > 1.0
        assert forces[1] == pytest.approx(-forces[0], abs=1e-2)

    def test_periodic_hse06_forces_and_stress_are_cubic_on_a_cubic_crystal(self):
        """The same derivatives on a cubic crystal (body-centred helium: two atoms in the cubic
        cell, Gamma only, SZ, symmetry=False: a hybrid derivative sums the whole mesh): the force
        on a site of the perfect crystal vanishes (1e-4 eV/A, the tolerance of the central
        difference this test used to take) and its stress is the isotropic tensor of the cubic
        cell, the three diagonal entries equal and no shear (2e-4). This is the one Python check
        of the hybrid crystal's derivatives; the chain of equal spacing that stood beside it until
        2026-12-08 is decided by the derivatives gated in Rust,
        ``periodic_hybrid_gradient.rs``. The carrier was diamond silicon (7 s) until 2026-12-09:
        the symmetry argument does not need eight electrons."""
        from ase import Atoms

        atoms = Atoms("He2", cell=[2.8] * 3, pbc=True,
                      scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]])
        atoms.calc = Mandacaru(
            method="dft", xc="hse06", grid_spacing=0.34,
            kpts={"size": (1, 1, 1), "gamma": True},
            smearing={"method": "fermi-dirac", "width": 0.01},
            basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
            symmetry=False, trace=False
        )

        forces = atoms.get_forces()
        assert np.abs(forces).max() < 1e-4
        stress = atoms.get_stress()
        assert abs(stress[:3].mean()) > 1e-3
        assert np.ptp(stress[:3]) < 2e-4 and np.abs(stress[3:]).max() < 2e-4
        assert "forces" in atoms.calc.implemented_properties
        assert "stress" in atoms.calc.implemented_properties

    def test_periodic_hse06_gygi_baldereschi(self, chain_hybrid):
        """HSE06 with Gygi-Baldereschi divergence treatment on a periodic H2 chain.

        The Gamma-only mesh is the whole mesh, so ``symmetry=False`` keeps it, as
        a hybrid crystal needs. The shorthand ``gygi_baldereschi=True`` is the same
        treatment by name (``test_the_shorthand_and_the_name_agree``, which compares the
        options the two spellings hand to the engine)."""
        atoms_gb = chain_hybrid
        e_gb = atoms_gb.get_potential_energy()
        assert atoms_gb.calc.result.exxdiv_treatment == "gygi-baldereschi"
        assert atoms_gb.calc.result.snapshot()["exxdiv_treatment"] == "gygi-baldereschi"

        # Baseline exxdiv_treatment="none"
        atoms_none = _chain((1, 1, 1), symmetry=False, exxdiv_treatment="none")
        e_none = atoms_none.get_potential_energy()
        assert atoms_none.calc.result.exxdiv_treatment == "none"
        assert atoms_none.calc.result.snapshot()["exxdiv_treatment"] == "none"

        # Gygi-Baldereschi integration increases total energy over point-origin overestimation
        assert e_gb > e_none

        # Verify band structure with Gygi-Baldereschi
        bs = atoms_gb.calc.band_structure([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], npoints=3)
        assert bs.energies.shape == (1, 3, 2)

        # An unknown divergence treatment is refused by the constructor, before any run.
        with pytest.raises(ValueError, match="exxdiv_treatment"):
            Mandacaru(
                method="dft", xc="hse06",
                kpts={"size": (2, 2, 2), "gamma": True}, symmetry=False,
                basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
                exxdiv_treatment="invalid_treatment", trace=False,
            )

    def test_a_crystal_is_bitwise_the_same_on_every_processor_layout(self, monkeypatch):
        """``parallelization`` spreads the k-point tasks over groups and the grid over the
        workers, and changes no bit: the same energy and eigenvalues on k-point groups, on
        threads, on one processor, and on a repeat of the first run with no thread
        environment variable (the Bloch projection of the setup used to add its workers'
        partial sums in order of arrival, so the last bits changed from run to run unless
        ``OMP_NUM_THREADS=1`` was exported). More groups than tasks are refused, naming
        the largest."""
        for name in ("OMP_NUM_THREADS", "MANDACARU_NUM_THREADS", "RAYON_NUM_THREADS"):
            monkeypatch.delenv(name, raising=False)

        def run(layout):
            atoms = _chain((2, 1, 1), xc="lda", smearing={"method": "fermi-dirac", "width": 0.01},
                           parallelization=layout)
            energy = atoms.get_potential_energy()
            snapshot = atoms.calc.result.snapshot()
            return energy, snapshot["eigenvalues"], snapshot["n_iterations"]

        reference = run({"threads": 2})
        for layout in ({"kpts": 2}, {"threads": 1}, {"threads": 2}):
            energy, eigenvalues, iterations = run(layout)
            assert energy == reference[0], layout
            assert np.array_equal(eigenvalues, reference[1]) and iterations == reference[2]
        with pytest.raises(ValueError, match="the largest kpts is"):
            run({"kpts": 64})

    def test_a_hybrid_keeps_the_whole_mesh_whatever_symmetry_says(self):
        """The periodic exact exchange sums over the listed k-points, so the setup never
        reduces a hybrid crystal's mesh: with the default symmetry=True a 2x1x1 mesh keeps
        both of its points, with the weights of the whole mesh."""
        atoms = _chain((2, 1, 1))
        assert np.isfinite(atoms.get_potential_energy())
        weights = atoms.calc.periodic_problem.weights
        assert len(weights) == 2 and np.allclose(weights, 0.5)

    def test_a_periodic_hybrid_scf_stops_only_when_its_exchange_operator_has_stopped(
            self, chain_hybrid):
        """The exact exchange that defines the next diagonalization is mixed with the density and
        part of the stopping rule: the last exchange change is below ``tolerance`` (Hartree), so the
        SCF eigenvalues are the bands of the converged density (rebuilt by ``_bands_at``), and the
        run converges in at most 30 iterations (12 and 15 measured; 28 and 82 when the operator
        was a lagging, unmixed copy)."""
        from mandacaru.units import HARTREE_TO_EV

        calc = chain_hybrid.calc
        snapshot = calc.result.snapshot()
        assert snapshot["converged"] and snapshot["n_iterations"] <= 30
        residuals = snapshot["exchange_residuals"]
        assert len(residuals) == snapshot["n_iterations"]
        assert residuals[0] > 1e3 * residuals[-1]
        assert residuals[-1] < 1e-7
        bands = calc._bands_at(np.asarray(snapshot["fractional_kpoints"]))
        mismatch = np.abs(np.asarray(bands) - np.asarray(snapshot["eigenvalues"])).max()
        # By construction (Hoffman-Wielandt) no band is further than the last exchange change.
        assert mismatch <= residuals[-1] + 1e-12
        # Measured 4.9e-8 eV (Gamma) and 6.9e-7 eV (2x2x2); the construction alone allows 2.7e-6 eV.
        assert mismatch * HARTREE_TO_EV <= 1e-6

    def test_a_hybrid_mesh_is_halved_by_time_reversal_unless_magnetic(self):
        """A 3x1x1 mesh is halved by time reversal (its +-1/3 points merge): a nonmagnetic hybrid
        lists Gamma and 1/3 at weights 1/3 and 2/3, its exchange building the states at -1/3 from
        those at 1/3; initial moments leave time reversal out of the mesh, so
        with no space-group operation used (``symmetry=False``) all three points
        stay. With the symmetry on, the operations of the antiferromagnetic
        cell reduce the mesh to two points by themselves."""
        def hybrid(moments, **options):
            atoms = _chain((3, 1, 1), moments, **options)
            assert np.isfinite(atoms.get_potential_energy())
            return atoms.calc.periodic_problem.weights

        assert np.allclose(sorted(hybrid([0.0, 0.0])), [1 / 3, 2 / 3])
        weights = hybrid([0.3, -0.3], symmetry=False)
        assert len(weights) == 3 and np.allclose(weights, 1 / 3)

    @pytest.mark.parametrize("options", [
        dict(xc="pbe", exxdiv_treatment="gygi-baldereschi"),
        dict(xc="lda", gygi_baldereschi=True),
        dict(xc="hse06", gygi_baldereschi=True, exxdiv_treatment="none"),
        dict(xc="hse06", gygi_baldereschi=False, exxdiv_treatment="gygi-baldereschi"),
        dict(xc="hse06", exxdiv_treatment="gb"),
        dict(xc="hse06", exxdiv_treatment="Gygi-Baldereschi"),
        dict(xc="hse06", exxdiv_treatment="off"),
        dict(xc="hse06", exxdiv_treatment=True),
        dict(xc="hse06", periodic_scf_options={"exxdiv_treatment": "none"}),
        dict(xc="hse06", periodic_scf_options={"gygi_baldereschi": True}),
    ])
    def test_a_divergence_treatment_without_a_hybrid_or_with_an_unknown_name_raises(
            self, options):
        with pytest.raises(ValueError, match="exxdiv_treatment|gygi_baldereschi"):
            Mandacaru(method="dft", trace=False, **options)

    def test_a_non_boolean_shorthand_raises(self):
        with pytest.raises(TypeError, match="gygi_baldereschi"):
            Mandacaru(method="dft", xc="hse06", gygi_baldereschi="yes", trace=False)

    def test_the_shorthand_and_the_name_agree(self):
        by_name = Mandacaru(method="dft", xc="hse06",
                            exxdiv_treatment="gygi-baldereschi", trace=False)
        by_flag = Mandacaru(method="dft", xc="hse06", gygi_baldereschi=True, trace=False)
        both = Mandacaru(method="dft", xc="hse06", gygi_baldereschi=True,
                         exxdiv_treatment="gygi-baldereschi", trace=False)
        assert (by_name._periodic_options["exxdiv_treatment"]
                == by_flag._periodic_options["exxdiv_treatment"]
                == both._periodic_options["exxdiv_treatment"]
                == "gygi-baldereschi")

    def test_a_divergence_treatment_on_a_molecule_raises(self):
        atoms = h2()
        atoms.calc = Mandacaru(method="dft", xc="hse06", grid_spacing=0.3,
                               basis=NAO_DZ, exxdiv_treatment="gygi-baldereschi",
                               trace=False)
        with pytest.raises(ValueError, match="molecule"):
            atoms.get_potential_energy()

    def test_a_divergence_treatment_on_another_method_raises(self):
        with pytest.raises(ValueError, match="exxdiv_treatment"):
            Mandacaru(method="rhf", exxdiv_treatment="gygi-baldereschi")



def _oh_radical():
    atoms = Atoms("OH", positions=[[0, 0, 0], [0.08, 0, 1.02]],
                  cell=[6, 6, 7])
    atoms.center()
    return atoms


def _tilted_h2():
    return Atoms("H2", positions=[[0, 0, 0], [0.05, 0, 0.74]], cell=[6] * 3)


#: LiH in a single-zeta basis does not converge its SCF (with either
#: operator); SZP does.
PAW_SZP = {"name": "PAW-LCAO", "size": "SZP"}

#: Every Kohn-Sham route through the spectral Pulay term: the semilocal
#: functionals, the screened hybrid, an unrestricted run
#: and an all-electron basis.
SPECTRAL_FORCE_CASES = {
    "lda/paw-lcao": (lih, dict(xc="lda", grid_spacing=0.3, basis=PAW_SZP)),
    "r2scan/paw-lcao": (lih, dict(xc="r2scan", grid_spacing=0.3,
                                  basis=PAW_SZP)),
    "uks-lda/paw-lcao": (_oh_radical, dict(xc="lda", grid_spacing=0.3,
                                           basis={"name": "PAW-LCAO",
                                                  "size": "SZ"})),
}


class TestSpectralKineticForces:
    """``kinetic="spectral"`` forces (Phase N): the Pulay term contracts the
    moved basis functions against the FFT Laplacian of the unmoved ones.
    Every route squeezes its bond by 0.2 Angstrom, well inside the minimum,
    and the upper atom is pushed away from the lower one. The screened hybrid in an
    all-electron basis is ``TestHybrid::test_forces_repel_a_compressed_bond`` (the same
    squeezed, tilted H2)."""

    @pytest.mark.parametrize("case", sorted(SPECTRAL_FORCE_CASES))
    def test_a_squeezed_bond_is_pushed_apart(self, case):
        build, options = SPECTRAL_FORCE_CASES[case]
        atoms = build()
        atoms.positions[1, 2] -= 0.2
        atoms.calc = Mandacaru(method="dft", kinetic="spectral", trace=False,
                               project_translation=False, **options)
        forces = atoms.get_forces()
        assert np.all(np.isfinite(forces))
        assert forces[1, 2] > 0.5                    # a real, repulsive force


class TestTheSpinOrbitDatasets:
    def test_a_molecule_runs_spinor_kohn_sham_with_the_spin_orbit_term(self):
        """``method="dft"`` on a spin-orbit dataset is the molecular spinor
        Kohn-Sham state (a ``ghf`` reference with the functional), here HF,
        whose F 2p shell carries the spin-orbit term. Its analytic force on the
        spectral grid of ``TestSpectralKineticForces`` pushes the hydrogen of a
        squeezed bond (0.75 Angstrom, the minimum is near 0.92) away from the
        fluorine."""
        atoms = Atoms("HF", positions=[[0, 0, 0], [0.08, 0, 0.75]], cell=[6, 6, 7])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, trace=False,
                               kinetic="spectral", project_translation=False,
                               paw_dataset="lda-fr",
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        forces = atoms.get_forces()
        snapshot = atoms.calc.native_reference.snapshot()
        assert (snapshot["method"], snapshot["functional"]) == ("ghf", "lda")
        assert forces[1, 2] > 0.5

    def test_spin_orbit_datasets_need_kohn_sham(self):
        """Only spinor Kohn-Sham carries the spin-orbit term of a molecule:
        any other method raises rather than dropping it."""
        atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[6, 6, 7])
        atoms.calc = Mandacaru(method="rhf", grid_spacing=0.4, trace=False,
                               paw_dataset="lda-fr",
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        with pytest.raises(NotImplementedError, match="spin-orbit"):
            atoms.get_potential_energy()


class TestTkatchenkoSchefflerDispersion:
    def test_ts_dispersion_energy_and_forces_on_h2(self):
        """Test that Mandacaru(method='dft', vdw='ts') adds the TS dispersion
        correction to total energy and forces, reproducing ASE reference."""
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6] * 3)
        calc_base = Mandacaru(
            method="dft",
            xc="pbe",
            grid_spacing=0.25,
            basis={"name": "PAW-LCAO", "size": "SZ"},
            trace=False,
        )
        e_base = calc_base.calculate(atoms, properties=("energy", "forces"))
        forces_base = calc_base.results["forces"].copy()

        calc_ts = Mandacaru(
            method="dft",
            xc="pbe",
            vdw="ts",
            grid_spacing=0.25,
            basis={"name": "PAW-LCAO", "size": "SZ"},
            trace=False,
        )
        calc_ts.calculate(atoms, properties=("energy", "forces"))
        e_ts = calc_ts.results["energy"]
        forces_ts = calc_ts.results["forces"]

        disp = calc_ts.result.dispersion
        assert disp is not None
        assert "energy_ev" in disp
        assert "forces_ev_angstrom" in disp

        # Expected TS H2 dispersion energy from ASE: -0.0001269 eV
        expected_ts_e = -0.00012690742651563235
        assert disp["energy_ev"] == pytest.approx(expected_ts_e, rel=1e-5)
        assert e_ts == pytest.approx(e_base.in_units("eV") + expected_ts_e, abs=1e-6)

        # Expected TS force addition
        expected_f_disp = disp["forces_ev_angstrom"]
        assert forces_ts == pytest.approx(forces_base + expected_f_disp, abs=1e-6)



class TestHubbardResultView:
    """``hubbard_energy`` and ``hubbard`` of a periodic DFT+U result, in its energy unit.

    The numbers are pinned in the Rust tests of the DFT+U engines
    (``crates/mandacaru-core/tests/``); here only what the result presents.
    """

    @pytest.fixture(scope="class")
    def runs(self):
        def run(**option):
            atoms = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[7.0] * 3, pbc=True)
            atoms.center()
            atoms.calc = Mandacaru(
                method="dft", xc="lda", grid_spacing=0.3, trace=False, symmetry=False,
                basis={"name": "PAW-LCAO", "size": "SZ"},
                smearing={"method": "fermi-dirac", "width": 0.01}, **option,
            )
            atoms.get_potential_energy()
            return atoms.calc.result

        return run(), run(hubbard_u={"Cu": {"l": "d", "U": 4.0, "J": 1.0}})

    def test_a_run_without_the_correction_has_no_view(self, runs):
        plain, _ = runs
        assert plain.hubbard is None and plain.hubbard_energy is None

    def test_the_shell_states_its_definition_and_energy_in_the_result_unit(self, runs):
        from mandacaru.units import HARTREE_TO_EV

        _, corrected = runs
        (shell,) = corrected.hubbard
        assert (shell["symbol"], shell["l"], shell["atom"]) == ("Cu", "d", 0)
        assert shell["U"] == pytest.approx(4.0, abs=1e-12) and shell["J"] == pytest.approx(1.0, abs=1e-12)
        # U_eff is Rust's U - J, presented in the same unit as U and J
        assert shell["U_eff"] == pytest.approx(3.0, abs=1e-12)
        assert shell["energy"] == pytest.approx(corrected.hubbard_energy, abs=1e-12)
        assert corrected.energy_unit == "eV"
        assert corrected.hubbard_energy == pytest.approx(
            corrected._raw["hubbard_energy"] * HARTREE_TO_EV, abs=1e-12
        )

    def test_the_occupation_matrix_is_hermitian_and_its_trace_is_reported_per_spin(self, runs):
        _, corrected = runs
        (shell,) = corrected.hubbard
        n = shell["n"]
        assert n.shape == (1, 5, 5) and np.allclose(n[0], n[0].conj().T, atol=1e-12)
        assert shell["trace"][0] == pytest.approx(np.linalg.eigvalsh(n[0]).sum(), abs=1e-12)
        # the PAW partial-wave projection: a shell never exceeds a full occupation
        assert 0.0 < np.linalg.eigvalsh(n[0]).max() < 1.0 + 1e-9

    def test_the_view_hands_out_copies(self, runs):
        _, corrected = runs
        first = corrected.hubbard[0]["n"]
        first[:] = 0.0
        assert np.abs(corrected.hubbard[0]["n"]).max() > 0.0


class TestPeriodicInitialMomentsAutomaticSpin:
    """A crystal with nonzero initial magnetic moments automatically calculates with spin=True."""

    def test_crystal_with_nonzero_moments_sets_spin_at_construction(self):
        atom = Atoms("H", positions=[[2.0, 2.0, 2.0]], cell=[4.0] * 3, pbc=True)
        atom.set_initial_magnetic_moments([1.0])
        calc = Mandacaru(method="dft", atoms=atom, trace=False, spin=False)
        assert calc.spin is True
        assert calc.unrestricted is True
        assert calc._unrestricted is True

    def test_crystal_with_zero_moments_retains_spin_false(self):
        atom = Atoms("H", positions=[[2.0, 2.0, 2.0]], cell=[4.0] * 3, pbc=True)
        atom.set_initial_magnetic_moments([0.0])
        calc = Mandacaru(
            method="dft", trace=False, grid_spacing=0.7,
            basis={"name": "PAW-LCAO", "size": "SZ"}, spin=False,
        )
        atom.calc = calc
        atom.get_potential_energy()
        assert calc.spin is False
        assert calc.unrestricted is False
        assert calc._unrestricted is False
        assert calc.periodic_problem.spins == 1

    def test_crystal_with_ferromagnetic_moments_runs_unrestricted(self):
        atom = Atoms("H", positions=[[2.0, 2.0, 2.0]], cell=[4.0] * 3, pbc=True)
        atom.set_initial_magnetic_moments([1.0])
        calc = Mandacaru(
            method="dft", trace=False, grid_spacing=0.7,
            basis={"name": "PAW-LCAO", "size": "SZ"}, spin=False,
        )
        atom.calc = calc
        energy = atom.get_potential_energy()
        assert np.isfinite(energy)
        assert calc.spin is True
        assert calc.unrestricted is True
        assert calc._unrestricted is True
        assert calc.periodic_problem.spins == 2

    def test_crystal_with_antiferromagnetic_moments_runs_unrestricted(self):
        atoms = Atoms("H2", positions=[[1.0, 2.0, 2.0], [3.0, 2.0, 2.0]], cell=[4.0] * 3, pbc=True)
        atoms.set_initial_magnetic_moments([1.0, -1.0])
        calc = Mandacaru(
            method="dft", trace=False, grid_spacing=0.7,
            basis={"name": "PAW-LCAO", "size": "SZ"}, spin=False,
        )
        atoms.calc = calc
        energy = atoms.get_potential_energy()
        assert np.isfinite(energy)
        assert calc.spin is True
        assert calc.unrestricted is True
        assert calc._unrestricted is True
        assert calc.periodic_problem.spins == 2

    def test_geometry_with_nonzero_moments_runs_unrestricted(self):
        from mandacaru.structure import Geometry

        geom = Geometry(
            numbers=(1,),
            positions=np.array([[2.0, 2.0, 2.0]]),
            cell=np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]),
            pbc=(True, True, True),
            magnetic_moments=np.array([1.0]),
        )
        calc = Mandacaru(
            method="dft", trace=False, grid_spacing=0.7,
            basis={"name": "PAW-LCAO", "size": "SZ"}, spin=False,
        )
        result = calc.run(geom)
        assert result.success
        assert calc.spin is True
        assert calc.unrestricted is True
        assert calc._unrestricted is True
        assert calc.periodic_problem.spins == 2


class TestB3lyp:
    """B3LYP hybrid functional: closed-shell, open-shell spin-polarized, and PAW-LCAO."""

    @pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"),
                        reason="MANDACARU_PAW_PATH is not set")
    def test_h2o_b3lyp_paw_energy_gap_and_forces(self):
        atoms = Atoms(
            "H2O",
            positions=[[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]],
            cell=[8.0, 8.0, 8.0],
            pbc=False,
        )
        atoms.calc = Mandacaru(
            method="dft",
            xc="b3lyp",
            basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
            grid_spacing=0.35,
            scf_options={"max_iterations": 120, "tolerance": 1e-8},
            trace=False,
        )
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        assert np.isfinite(energy)
        assert forces.shape == (3, 3)
        assert np.all(np.isfinite(forces))
        assert atoms.calc.result.scf.snapshot()["functional"] == "b3lyp"

    @pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"),
                        reason="MANDACARU_PAW_PATH is not set")
    def test_spin_polarized_hydrogen_atom_b3lyp(self):
        h_atom = Atoms(
            "H",
            positions=[[4.0, 4.0, 4.0]],
            cell=[8.0, 8.0, 8.0],
            pbc=False,
            magmoms=[1.0],
        )
        h_atom.calc = Mandacaru(
            method="dft",
            xc="b3lyp",
            spin=True,
            basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
            grid_spacing=0.35,
            scf_options={"max_iterations": 120, "tolerance": 1e-8},
            trace=False,
        )
        energy = h_atom.get_potential_energy()
        assert np.isfinite(energy)
        assert h_atom.calc.result.scf.snapshot()["functional"] == "b3lyp"
        assert h_atom.calc.unrestricted is True


class TestDoubleHybrids:
    """B2PLYP, PBE0-DH, and HSE06-DH: post-SCF MP2 chaining, OS/SS split, txt reporting, and guardrails."""

    @pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"),
                        reason="MANDACARU_PAW_PATH is not set")
    @pytest.mark.parametrize("xc,expected_scale", [
        ("b2plyp", 0.27),
        ("pbe0-dh", 0.125),
        ("hse06-dh", 0.125),
    ])
    def test_h2o_double_hybrid_energy_breakdown_and_txt(self, xc, expected_scale, tmp_path):
        from mandacaru.utils.logging import parse_output

        out = tmp_path / f"h2o_{xc}.txt"
        atoms = Atoms(
            "H2O",
            positions=[[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]],
            cell=[8.0, 8.0, 8.0],
            pbc=False,
        )
        atoms.calc = Mandacaru(
            method="dft",
            xc=xc,
            basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
            grid_spacing=0.35,
            scf_options={"max_iterations": 120, "tolerance": 1e-8},
            txt=str(out),
            trace=False,
        )
        energy = atoms.get_potential_energy()
        dh = atoms.calc.result.double_hybrid
        assert dh is not None
        assert dh["mp2_scale"] == pytest.approx(expected_scale)
        assert dh["mp2_correlation"] < 0.0
        assert dh["mp2_os_correlation"] < 0.0
        assert dh["mp2_ss_correlation"] <= 0.0
        assert dh["mp2_correlation"] == pytest.approx(
            dh["mp2_os_correlation"] + dh["mp2_ss_correlation"], rel=1e-12
        )
        assert dh["mp2_scaled_energy"] == pytest.approx(
            expected_scale * dh["mp2_correlation"], rel=1e-12
        )
        assert energy == pytest.approx(dh["total_energy"], abs=1e-10)
        assert dh["total_energy"] == pytest.approx(
            dh["hybrid_scf_energy"] + dh["mp2_scaled_energy"], abs=1e-10
        )

        summary = parse_output(str(out))["steps"][0]["summary"]
        assert float(summary["hybrid_scf_energy_eV"]) == pytest.approx(dh["hybrid_scf_energy"], rel=1e-6)
        assert float(summary["mp2_correlation_eV"]) == pytest.approx(dh["mp2_correlation"], rel=1e-6)
        assert float(summary["mp2_scaled_energy_eV"]) == pytest.approx(dh["mp2_scaled_energy"], rel=1e-6)
        assert float(summary["mp2_scale"]) == pytest.approx(expected_scale)
        assert float(summary["energy_eV"]) == pytest.approx(energy, rel=1e-6)

    @pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"),
                        reason="MANDACARU_PAW_PATH is not set")
    def test_open_shell_ump2_double_hybrid_triplet_o2(self):
        o2 = Atoms(
            "O2",
            positions=[[4.0, 4.0, 3.4], [4.0, 4.0, 4.6]],
            cell=[8.0, 8.0, 8.0],
            pbc=False,
            magmoms=[1.0, 1.0],
        )
        o2.calc = Mandacaru(
            method="dft",
            xc="pbe0-dh",
            spin=True,
            basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
            grid_spacing=0.35,
            scf_options={"max_iterations": 120, "tolerance": 1e-8},
            trace=False,
        )
        energy = o2.get_potential_energy()
        dh = o2.calc.result.double_hybrid
        assert dh is not None
        assert o2.calc.unrestricted is True
        assert dh["mp2_os_correlation"] < 0.0
        assert dh["mp2_ss_correlation"] < 0.0
        assert energy == pytest.approx(dh["total_energy"], abs=1e-10)

    def test_double_hybrid_guardrails(self):
        # 1. Forces / geometry optimization refused cleanly
        h2 = Atoms("H2", positions=[[3, 3, 2.6], [3, 3, 3.4]], cell=[6.0, 6.0, 6.0], pbc=False)
        h2.calc = Mandacaru(method="dft", xc="b2plyp", basis=NAO_DZ, grid_spacing=0.35, trace=False)
        with pytest.raises(NotImplementedError, match="double-hybrid"):
            h2.get_forces()

        # 2. Periodic cell refused cleanly
        crys = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[4.0, 4.0, 4.0], pbc=True)
        crys.calc = Mandacaru(method="dft", xc="pbe0-dh", basis={"name": "PAW-LCAO", "size": "SZ"},
                              grid_spacing=0.5, kpts={"size": (1, 1, 1), "gamma": True}, trace=False)
        with pytest.raises(NotImplementedError, match="double-hybrid"):
            crys.get_potential_energy()

        # 3. vdW combinations refused cleanly
        for vdw in ("ts", "mbd", "mbd-nl"):
            with pytest.raises(NotImplementedError, match="double-hybrid"):
                Mandacaru(method="dft", xc="b2plyp", vdw=vdw, basis=NAO_DZ)


def test_multigrid_vcycle_default_on_l2_molecule(tmp_path):
    # Molecular L2 default ("auto" -> vcycle) matches explicit "off" to < 1e-6 eV
    from ase.build import molecule

    h2o = molecule("H2O")
    basis = {"name": "NAO-AE", "size": "SZ", "integration_level": 2}
    c_auto = Mandacaru(method="dft", xc="pbe", basis=basis, txt=str(tmp_path / "h2o_l2_auto.txt"))
    c_off = Mandacaru(method="dft", xc="pbe", basis=basis, scf_options={"multigrid_scf": "off"},
                      txt=str(tmp_path / "h2o_l2_off.txt"))
    try:
        h2o.calc = c_auto
        e_auto = h2o.get_potential_energy()
        h2o.calc = c_off
        e_off = h2o.get_potential_energy()
        assert abs(e_auto - e_off) < 1e-6
    finally:
        c_auto.close()
        c_off.close()
