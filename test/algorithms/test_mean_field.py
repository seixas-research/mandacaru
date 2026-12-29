# -*- coding: utf-8 -*-
# file: test/algorithms/test_mean_field.py

# This code is part of Mandacaru.
# MIT License

"""Classical RHF/UHF calculator paths and direct quantum handoff."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.units import from_hartree
from mandacaru.utils.citations import citation_keys

#: The minimal all-electron basis: two orbitals for H2, so its exported problem stays small.
SZ = {"name": "NAO-AE", "size": "SZ"}


def h2():
    """Small closed-shell molecule on a fixed real-space box."""
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6] * 3)


def expectation(operator, state):
    """<state| operator |state> in Hartree for a native Pauli operator."""
    return np.vdot(state, operator.matrix() @ state).real


def test_rhf_is_classical_and_exports_the_same_quantum_reference():
    """The exported Hamiltonian starts ADAPT at the reported RHF energy."""
    atoms = h2()
    atoms.calc = Mandacaru(method="rhf", basis=SZ, trace=False)
    energy_ev = atoms.get_potential_energy()
    result = atoms.calc.result
    assert result.success
    assert energy_ev == pytest.approx(result.optimal_energy)
    assert result.reference_energy == pytest.approx(energy_ev)
    assert result.num_particles == (1, 1)
    assert result.hamiltonian.fermion_terms()
    assert atoms.calc.solver is None
    assert result.optimal_parameters.size == 0
    keys = citation_keys(method=atoms.calc.method)
    assert "Roothaan1951" in keys
    assert "Kraft1988" not in keys

    for mapping in ("jordan_wigner", "parity", "parity_reduced",
                    "bravyi_kitaev"):
        operator = result.qubit_hamiltonian(mapping)
        state = result.reference_state(mapping)
        assert operator.num_qubits == int(np.log2(state.size))
        assert from_hartree(expectation(operator, state), "eV") == pytest.approx(
            energy_ev, abs=1e-6)

    post_hf = Mandacaru(method="adapt-vqe", trace=False,
                        **result.as_quantum_problem())
    assert post_hf.run().reference_energy == pytest.approx(energy_ev, abs=1e-7)


def test_uhf_closed_shell_exports_its_own_natural_orbital_model():
    """An even-shell UHF calculation passes a basis-consistent model on."""
    atoms = h2()
    atoms.calc = Mandacaru(method="uhf", basis=SZ, trace=False)
    energy_ev = atoms.get_potential_energy()
    result = atoms.calc.result
    assert result.success
    assert atoms.calc.solver is None
    assert tuple(result.scf.num_particles) == (1, 1)
    assert "PopleNesbet1954" in citation_keys(method=atoms.calc.method)
    post_hf = Mandacaru(method="adapt-vqe", trace=False,
                        **result.as_quantum_problem())
    assert post_hf.run().reference_energy == pytest.approx(
        result.reference_energy, abs=1e-7)
    assert energy_ev <= result.reference_energy + 1e-7
    operator = result.qubit_hamiltonian("parity_reduced")
    state = result.reference_state("parity_reduced")
    assert from_hartree(expectation(operator, state), "eV") == pytest.approx(
        result.reference_energy, abs=1e-6)


def test_uhf_handles_an_open_shell_that_rhf_rejects():
    """The hydrogen doublet is self-interaction-free and cannot use RHF."""
    atom = Atoms("H", positions=[[0, 0, 0]], cell=[6] * 3)
    atom.calc = Mandacaru(method="uhf", basis=SZ, trace=False)
    energy = atom.get_potential_energy()
    assert np.isfinite(energy)
    assert atom.calc.result.num_particles == (1, 0)
    assert np.linalg.norm(atom.calc.result.scf_state()) == pytest.approx(1.0)
    atom.calc = Mandacaru(method="rhf", basis=SZ, trace=False)
    with pytest.raises(ValueError, match="invalid SCF"):
        atom.get_potential_energy()


def test_even_high_spin_uhf_export_uses_uhf_orbitals():
    """A triplet's exported Hamiltonian matches its natural-orbital state."""
    atoms = h2()
    atoms.set_initial_magnetic_moments([1, 1])
    atoms.calc = Mandacaru(method="uhf", basis=SZ, trace=False)
    atoms.get_potential_energy()
    result = atoms.calc.result
    assert result.num_particles == (2, 0)
    operator = result.qubit_hamiltonian()
    state = result.reference_state()
    assert from_hartree(expectation(operator, state), "eV") == pytest.approx(
        result.reference_energy, abs=1e-6)


def test_stretched_uhf_state_is_the_lower_broken_symmetry_solution():
    """The true spin-broken determinant is exported in each qubit encoding."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[8] * 3)
    atoms.calc = Mandacaru(method="rhf", basis=SZ, trace=False)
    rhf_energy = atoms.get_potential_energy()
    atoms.calc = Mandacaru(method="uhf", basis=SZ, trace=False)
    uhf_energy = atoms.get_potential_energy()
    result = atoms.calc.result
    assert uhf_energy < rhf_energy - 1.0
    for mapping in ("jordan_wigner", "parity", "parity_reduced",
                    "bravyi_kitaev"):
        operator = result.qubit_hamiltonian(mapping)
        state = result.scf_state(mapping)
        assert np.linalg.norm(state) == pytest.approx(1.0, abs=1e-9)
        assert from_hartree(expectation(operator, state), "eV") == pytest.approx(
            uhf_energy, abs=1e-6)
        # The closed-shell determinant of the exported model lies far above.
        closed = result.hamiltonian.reference_state(mapping)
        assert from_hartree(expectation(operator, closed), "eV") > uhf_energy + 1.0


def test_gaussian_ghf_force_is_refused_by_name():
    """The spinor Hartree-Fock gradient needs PAW-LCAO or NAO-AE: a Gaussian basis raises."""
    atoms = h2()
    atoms.calc = Mandacaru(method="ghf", basis="STO-3G", grid_spacing=0.35, trace=False)
    with pytest.raises(NotImplementedError, match="spinor forces need a PAW-LCAO or NAO-AE"):
        atoms.get_forces()


@pytest.mark.parametrize("method", ["rhf", "dft"])
def test_all_electron_analytic_forces_are_allowed_under_float32(method):
    """The refusal is for forces that difference the energy; these do not."""
    forces = {}
    for precision in ("float64", "float32"):
        atoms = h2()
        atoms.calc = Mandacaru(method=method, basis={"name": "NAO-AE", "size": "DZ"},
                               precision=precision, parallelization={"threads": 1})
        forces[precision] = atoms.get_forces()
    scale = max(np.abs(forces["float64"]).max(), 10.0)
    assert np.abs(forces["float32"] - forces["float64"]).max() / scale <= 1e-5


@pytest.mark.parametrize("method", ["rhf", "dft"])
def test_a_molecule_is_bitwise_the_same_on_every_thread_count(method):
    """``parallelization={"threads": N}`` changes no bit of a molecular calculation: the same
    energy and analytic force on one, two and four threads, and the setting reaches the engine
    (no worker runs on one thread, more than one runs at once on more)."""
    def run(threads):
        atoms = h2()
        atoms.calc = Mandacaru(method=method, basis=SZ, trace=False,
                               parallelization={"threads": threads})
        return atoms.get_potential_energy(), atoms.get_forces(), atoms.calc.context.worker_peak

    energy, forces, peak = run(1)
    assert peak == 0
    for threads in (2, 4):
        other_energy, other_forces, peak = run(threads)
        assert peak > 1, threads
        assert other_energy == energy, threads
        assert np.array_equal(other_forces, forces), threads


@pytest.mark.parametrize("option", [
    {"shots": 100}, {"load_hamiltonian": "unused.json"}])
def test_classical_options_cannot_silently_request_quantum_work(option):
    """Quantum-only controls are rejected at calculator construction."""
    with pytest.raises(ValueError, match="classical|mean-field calculations"):
        Mandacaru(method="rhf", trace=False, **option)


@pytest.mark.parametrize("method", ["rhf", "uhf", "ghf", "dft", "vqe", "adapt-vqe"])
@pytest.mark.parametrize("option", [
    {"seed": 3}, {"max_length": 5}, {"min_length": 1}, {"temperature": 0.05},
    {"length_penalty": 0.01}, {"warm_start": False}, {"replace_start": "inherit"},
    {"proposal_temperature": 0.5}, {"position_temperature": 0.25}, {"proposal": "uniform"},
    {"move_weights": {"insert": 1.0}}, {"replicas": 2}, {"replica_spacing": 3.0}])
def test_search_controls_are_refused_outside_the_search_methods(method, option):
    """These steer the architecture search of vasqa and valsqa only."""
    with pytest.raises(ValueError, match="does not use"):
        Mandacaru(method=method, trace=False, **option)


@pytest.mark.parametrize("method, option", [
    ("rhf", {"xc": "pbe"}), ("uhf", {"xc": "pbe"}), ("ghf", {"xc": "lda"}),
    ("vqe", {"xc": "pbe"}), ("adapt-vqe", {"xc": "pbe"}),
    ("rhf", {"spin": True}), ("ghf", {"unrestricted": True}),
    ("adapt-vqe", {"spin": True}),
    ("subspace-vqe", {"kpts": (2, 1, 1)}), ("adapt-vqe", {"smearing": 0.1}),
    ("vqe", {"periodic_scf_options": {"mixing": 0.2}}),
    ("rhf", {"hubbard_u": {"Ni": {"l": "d", "U": 3.0}}}),
    ("adapt-vqe", {"hubbard_u": {"Ni": {"l": "d", "U": 3.0}}}),
    ("rhf", {"pool": "qeb"}), ("dft", {"pool": "ceo"}),
    # a classical method has no pool: even the quantum default is a pool it does not use
    ("rhf", {"pool": "fermionic"}), ("dft", {"pool": "fermionic"})])
def test_options_of_another_method_are_refused(method, option):
    with pytest.raises(ValueError, match="does not use"):
        Mandacaru(method=method, trace=False, **option)


def test_options_a_method_uses_are_accepted():
    """The refusal is by method: each of these is meaningful where it is given."""
    Mandacaru(method="dft", xc="pbe", spin=True, trace=False)
    Mandacaru(method="uhf", spin=True, trace=False)
    Mandacaru(method="dft", kpts=(2, 2, 1), smearing=0.1, trace=False)
    Mandacaru(method="dft", hubbard_u={"Ni": {"l": "d", "U": 3.0}}, trace=False,
              basis={"name": "PAW-LCAO", "size": "SZ"})
    Mandacaru(method="vasqa", seed=3, max_length=8, temperature=0.05, trace=False)
    Mandacaru(method="vqe", pool="qeb", trace=False)
    # a default value is never "given": naming it changes nothing
    Mandacaru(method="rhf", xc=None, spin=False, pool=None, seed=None, trace=False)


def test_scf_symmetrize_is_a_flag_validated_at_construction():
    """scf_options["symmetrize"] is True or False; any other value raises ValueError naming it."""
    Mandacaru(method="rhf", scf_options={"symmetrize": True}, trace=False)
    with pytest.raises(ValueError, match="symmetrize"):
        Mandacaru(method="rhf", scf_options={"symmetrize": "yes"}, trace=False)


def test_a_projected_scf_names_its_point_group_in_the_run_log(tmp_path):
    """The ``scf_symmetrization`` line names the group the density was projected onto and its order;
    a run that did not project writes no such line."""
    from mandacaru.utils.logging import reset_log

    def water():
        return Atoms("OH2", cell=[8.4] * 3,
                     positions=[[4.2, 4.2, 4.2], [4.2 - 0.7569, 4.2, 4.2 + 0.5859], [4.2 + 0.7569, 4.2, 4.2 + 0.5859]])

    texts = {}
    for symmetrize in (True, False):
        path = str(tmp_path / f"water_{symmetrize}.txt")
        atoms = water()
        atoms.calc = Mandacaru(method="rhf", basis=SZ, scf_options={"symmetrize": symmetrize}, txt=path)
        atoms.get_potential_energy()
        reset_log(path)
        with open(path, encoding="utf-8") as fh:
            texts[symmetrize] = fh.read()
    assert "scf_symmetrization: density projected at every iteration onto the point group C2v, order 4" in texts[True]
    assert "scf_symmetrization" not in texts[False]


def test_a_projected_kohn_sham_scf_names_its_point_group_in_the_run_log(tmp_path):
    """A NAO-AE Kohn-Sham run takes the point group into its grid sweeps and projects no
    density: the same line of the log says so and names the group."""
    from mandacaru.utils.logging import reset_log

    atoms = Atoms("OH2", cell=[8.4] * 3,
                  positions=[[4.2, 4.2, 4.2], [4.2 - 0.7569, 4.2, 4.2 + 0.5859], [4.2 + 0.7569, 4.2, 4.2 + 0.5859]])
    path = str(tmp_path / "water_dft.txt")
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=SZ, scf_options={"symmetrize": True}, txt=path)
    atoms.get_potential_energy()
    reset_log(path)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    assert "scf_symmetrization: no projection; grid sweeps on the wedge of the point group C2v, order 4" in text


def test_the_hamiltonian_export_controls_stay_available_to_classical_methods():
    """mapping and active_space shape the quantum problem a classical run exports."""
    Mandacaru(method="rhf", mapping="parity", active_space={"orbitals": 2}, trace=False)


def test_ghf_is_rhf_for_a_closed_shell_and_exports_its_spinor_problem():
    """Without spin-orbit coupling GHF finds the RHF determinant; its export
    is written in the spinors, whose reference is that determinant."""
    energies = {}
    for method in ("rhf", "ghf"):
        atoms = h2()
        atoms.calc = Mandacaru(method=method, basis=SZ, trace=False)
        energies[method] = atoms.get_potential_energy()
    result = atoms.calc.result
    assert energies["ghf"] == pytest.approx(energies["rhf"], abs=1e-7)
    assert result.scf.snapshot()["kramers_pairing"] < 1e-8
    assert "JimenezHoyos2011" in citation_keys(method=atoms.calc.method)
    operator = result.qubit_hamiltonian("jordan_wigner")
    state = result.reference_state("jordan_wigner")
    assert from_hartree(expectation(operator, state), "eV") == pytest.approx(
        energies["ghf"], abs=1e-6)
    with pytest.raises(ValueError, match="alpha parity"):
        result.qubit_hamiltonian("parity_reduced")


@pytest.mark.parametrize("method", ["rhf", "uhf", "ghf"])
def test_scf_writes_the_shared_run_log(method, tmp_path, capsys):
    """``txt=`` holds the shared blocks and a framed ``[SCF SUMMARY]``."""
    from mandacaru.utils.logging import parse_output, reset_log

    path = str(tmp_path / f"{method}.txt")
    atoms = h2()
    atoms.calc = Mandacaru(method=method, basis=SZ, txt=path)
    energy_ev = atoms.get_potential_energy()
    reset_log(path)
    # The file is the whole report: standard output stays quiet.
    assert "[SYSTEM]" not in capsys.readouterr().out
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    for block in ("[SYSTEM]", "[BASIS]", "[ELECTRONS]", "[SCF SUMMARY]"):
        assert block in text
    # Nothing quantum was built, so nothing quantum is reported.
    for block in ("[OPTIMIZATION SETUP]", "[ITERATIONS]",
                  "[VARIATIONAL QUANTUM SUMMARY]"):
        assert block not in text

    parsed = parse_output(path)
    # The [ELECTRONS] block's thirteen-field layout names the counts this way.
    assert parsed["electrons"]["electrons (alpha, beta)"] == "(1, 1)"
    summary = parsed["summary"]
    assert summary["converged"] == "True"
    assert float(summary["energy_eV"]) == pytest.approx(energy_ev, abs=1e-9)


class TestTheDeterminantDensity:
    """Densities of a mean-field run come from its orbitals: no state vector
    is built (DZP water would need 2^46 amplitudes)."""

    @staticmethod
    def _water(method):
        from ase.build import molecule
        atoms = molecule("H2O")
        atoms.center(vacuum=2.5)
        atoms.calc = Mandacaru(method=method, grid_spacing=0.3, trace=False,
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        atoms.get_potential_energy()
        return atoms

    @pytest.mark.parametrize("method", ["rhf", "dft"])
    def test_a_closed_shell_run_has_integer_natural_occupations(self, method):
        calc = self._water(method).calc
        occupations = calc.natural_orbitals().occupations
        assert np.allclose(occupations, np.round(occupations), atol=1e-8)
        assert occupations.sum() == pytest.approx(8.0)

    def test_a_closed_shell_dft_run_has_no_net_moment(self):
        calc = self._water("dft").calc
        assert calc.get_magnetic_moment() == pytest.approx(0.0, abs=1e-10)

    @pytest.mark.parametrize("method", ["rhf", "dft"])
    def test_the_rdm_is_the_determinants(self, method):
        """Idempotent, with the electron count in each spin block."""
        gamma = self._water(method).calc.native_reference.rdm()
        M = gamma.shape[0] // 2
        for block in (gamma[:M, :M], gamma[M:, M:]):
            assert np.allclose(block @ block, block, atol=1e-10)
            assert np.trace(block).real == pytest.approx(4.0)

    def test_an_open_shell_uhf_run_has_its_moment_in_the_spin_blocks(self):
        from ase.build import molecule
        atoms = molecule("O2")
        atoms.center(vacuum=2.5)
        atoms.set_initial_magnetic_moments([1.0, 1.0])
        atoms.calc = Mandacaru(method="uhf", grid_spacing=0.3, trace=False,
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        atoms.get_potential_energy()
        alpha, beta = atoms.calc.result.num_particles
        assert alpha - beta == 2
        # UHF orbitals and the natural-orbital model basis are both in the
        # Loewdin basis: the RDM is idempotent with 7 and 5 electrons.
        gamma = atoms.calc.native_reference.rdm()
        M = gamma.shape[0] // 2
        for block, count in ((gamma[:M, :M], 7.0), (gamma[M:, M:], 5.0)):
            assert np.allclose(block @ block, block, atol=1e-10)
            assert np.trace(block).real == pytest.approx(count)


class TestStabilityFollowing:
    """A Hartree-Fock run never returns a saddle of its own surface as converged
    (``molecular::scf`` stability following, RHF and UHF alike)."""

    @staticmethod
    def _run(symbols, bond, method):
        atoms = Atoms(symbols, positions=[[0, 0, 0], [0, 0, bond]], cell=[6.0] * 3)
        atoms.center()
        atoms.calc = Mandacaru(method=method, grid_spacing=0.3, trace=False,
                               basis={"name": "PAW-LCAO", "size": "SZ"})
        energy = atoms.get_potential_energy()
        return energy, atoms.calc.native_reference.converged

    def test_the_singlet_oxygen_uhf_is_not_above_its_rhf(self):
        """Before UHF was followed, its cold start stopped on the saddle the RHF
        leaves, 9.6e-4 Ha above the RHF (this box and grid)."""
        rhf, rhf_converged = self._run("O2", 1.2065, "rhf")
        uhf, uhf_converged = self._run("O2", 1.2065, "uhf")
        assert rhf_converged and uhf_converged
        assert uhf <= rhf + 1e-6

    def test_a_stretched_nitrogen_rhf_leaves_its_saddle(self):
        """At 1.8 A the cold-start RHF stops on a saddle of the closed-shell
        surface (-515.946 eV here, returned converged before the lowest root
        was searched densely); the followed minimum lies 1.49 eV below."""
        energy, converged = self._run("N2", 1.7992, "rhf")
        assert converged
        assert energy < -515.946 - 1.0


class TestInitialMomentsOfACrystal:
    """A crystal with nonzero initial magnetic moments automatically calculates with spin=True."""

    @staticmethod
    def hydrogen():
        atom = Atoms("H", positions=[[2.0, 2.0, 2.0]], cell=[4.0] * 3, pbc=True)
        atom.set_initial_magnetic_moments([1.0])
        return atom

    @pytest.mark.parametrize("option", [{}, {"spin": False}, {"unrestricted": False}])
    def test_a_crystal_with_nonzero_moments_automatically_runs_unrestricted(self, option):
        atom = self.hydrogen()
        atom.calc = Mandacaru(method="dft", trace=False, grid_spacing=0.7,
                              basis={"name": "PAW-LCAO", "size": "SZ"}, **option)
        energy = atom.get_potential_energy()
        assert np.isfinite(energy)
        assert atom.calc.spin is True
        assert atom.calc.unrestricted is True
        assert atom.calc._unrestricted is True
        assert atom.calc.periodic_problem.spins == 2
        assert atom.calc.results["magmom"] == pytest.approx(1.0, abs=1e-4)

    def test_the_check_passes_when_polarization_is_asked_or_the_dataset_is_spinor(self):
        from mandacaru.structure import initial_moments

        atom = self.hydrogen()
        for spinor, unrestricted in ((False, True), (True, False), (True, True), (False, False)):
            moments = initial_moments(atom, spinor=spinor, unrestricted=unrestricted)
            assert moments.tolist() == [1.0]
        atom.set_initial_magnetic_moments([0.0])
        assert initial_moments(atom, spinor=False, unrestricted=False).tolist() == [0.0]
        atom.set_initial_magnetic_moments([0.5])
        assert initial_moments(atom, spinor=False, unrestricted=False).tolist() == [0.5]

    def test_noncollinear_moments_need_a_spin_orbit_dataset(self):
        from mandacaru.structure import initial_moments

        atom = self.hydrogen()
        atom.set_initial_magnetic_moments(None)  # ASE refuses a new shape beside the old one
        atom.set_initial_magnetic_moments([[0.0, 0.0, 1.0]])
        with pytest.raises(NotImplementedError, match="spin-orbit dataset"):
            initial_moments(atom, spinor=False, unrestricted=True)
        assert initial_moments(atom, spinor=True, unrestricted=False).tolist() == [[0.0, 0.0, 1.0]]


def test_ghf_rdm_is_hermitian_idempotent_and_matches_collinear():
    h2 = Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5.0, 5.0, 5.0])
    h2.calc = Mandacaru(
        method="ghf",
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "lda-sr"},
        grid_spacing=0.4,
        trace=False,
    )
    h2.get_potential_energy()
    rdm = np.asarray(h2.calc.native_reference.rdm())
    n_so = rdm.shape[0]
    assert rdm.shape == (n_so, n_so)
    assert np.isclose(np.trace(rdm).real, 2.0, atol=1e-12)
    assert np.allclose(rdm, rdm.conj().T, atol=1e-12)
    assert np.allclose(rdm @ rdm, rdm, atol=1e-12)

    h2_rhf = Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5.0, 5.0, 5.0])
    h2_rhf.calc = Mandacaru(
        method="rhf",
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "lda-sr"},
        grid_spacing=0.4,
        trace=False,
    )
    h2_rhf.get_potential_energy()
    rdm_rhf = np.asarray(h2_rhf.calc.native_reference.rdm())
    assert np.allclose(np.sort(np.linalg.eigvalsh(rdm)), np.sort(np.linalg.eigvalsh(rdm_rhf)), atol=1e-12)


def test_noncollinear_ghf_and_smeared_ks_starts_and_uhf_invalid():
    v = [0.3, -0.2, 0.33]
    h2_ghf = Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5.0, 5.0, 5.0])
    h2_ghf.set_initial_magnetic_moments([v, v])
    h2_ghf.calc = Mandacaru(
        method="ghf",
        charge=1,
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "lda-sr"},
        grid_spacing=0.4,
        trace=False,
    )
    e_ghf = h2_ghf.get_potential_energy()

    h2_uhf = Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5.0, 5.0, 5.0])
    h2_uhf.set_initial_magnetic_moments([float(np.linalg.norm(v)), float(np.linalg.norm(v))])
    h2_uhf.calc = Mandacaru(
        method="uhf",
        charge=1,
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "lda-sr"},
        grid_spacing=0.4,
        trace=False,
    )
    e_uhf = h2_uhf.get_potential_energy()
    assert e_ghf == pytest.approx(e_uhf, abs=1e-6)

    h2_bad = Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5.0, 5.0, 5.0])
    h2_bad.set_initial_magnetic_moments([v, v])
    h2_bad.calc = Mandacaru(
        method="uhf",
        charge=1,
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "lda-sr"},
        grid_spacing=0.4,
        trace=False,
    )
    with pytest.raises(ValueError, match="spinor method"):
        h2_bad.get_potential_energy()

    h2_smeared = Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5.0, 5.0, 5.0])
    h2_smeared.set_initial_magnetic_moments([v, v])
    h2_smeared.calc = Mandacaru(
        method="dft",
        xc="lda",
        charge=1,
        smearing=("fermi-dirac", 0.01),
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "lda-sr"},
        grid_spacing=0.4,
        trace=False,
    )
    e_smeared = h2_smeared.get_potential_energy()
    assert np.isfinite(e_smeared)


def test_scalar_crystal_accepts_fr_dataset():
    import json
    from mandacaru._native import Context
    from mandacaru.pseudopotentials.paw import get_paw

    ctx = Context()
    ds = get_paw("H", "lda-fr")
    request = {
        "lattice": [6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0],
        "grid_shape": [8, 8, 8],
        "atoms": [{"species": 0, "symbol": "H", "fractional": [0.0, 0.0, 0.0]}],
        "kpoints": [{"fractional": [0.0, 0.0, 0.0], "weight": 1.0}],
        "spinor": False,
    }
    problem = ctx.periodic_problem_from_request(json.dumps(request), [ds.source])
    assert problem.spinor is False
