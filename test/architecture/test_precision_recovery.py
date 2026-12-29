"""Molecular precision controls must select owned native storage."""
from ase import Atoms
from ase.build import bulk, molecule
import numpy as np
import pytest

from mandacaru import Mandacaru
from mandacaru.units import HARTREE_TO_EV


def test_native_precision_changes_sample_storage_and_preserves_total_energy():
    atoms = Atoms("H2", positions=[[2.5, 2.5, 2.1], [2.5, 2.5, 2.9]], cell=[5.] * 3)
    energies = []
    samples = []
    for precision, dtype in (("float64", np.float64), ("float32", np.float32)):
        with Mandacaru(method="rhf", atoms=atoms, basis="STO-3G", precision=precision,
                       grid_spacing=.5, parallelization={"threads": 1}) as calc:
            energies.append(atoms.get_potential_energy())
            snapshot = calc.integrals.snapshot(include_samples=True)
            assert snapshot["precision"] == precision
            assert snapshot["samples"].dtype == dtype
            assert snapshot["orthonormal_samples"].dtype == dtype
            assert snapshot["one_body"].dtype == dtype
            samples.append(snapshot["samples"])
            assert calc.result.success
    assert samples[1].nbytes * 2 == samples[0].nbytes
    # The float32 route accumulates more rounding than 16 epsilons of |E|.
    difference = abs(energies[1] - energies[0])
    print(f"float32 energy differs from float64 by {difference:.3e} eV")
    assert difference < 1e-3
    # The float32 samples are formed in float32, not rounded once from float64: they agree to
    # a few float32 epsilons of the largest sample.
    bound = 16 * np.finfo(np.float32).eps * np.abs(samples[0]).max()
    assert np.abs(samples[1].astype(np.float64) - samples[0]).max() < bound


@pytest.mark.parametrize("name", ["single", "double", "Float32", "FLOAT64", " float64",
                                  "quadruple", "", None])
def test_invalid_precision_is_rejected_before_setup(name):
    with pytest.raises(ValueError, match="precision must be 'float32' or 'float64'"):
        Mandacaru(precision=name)


@pytest.mark.parametrize("name", ["float32", "float64"])
def test_the_two_precision_names_are_accepted(name):
    assert Mandacaru(method="dft", precision=name)._precision == name


def test_the_default_precision_is_float64():
    assert Mandacaru()._precision == "float64"


def test_periodic_float32_precision_and_repeated_ase_cell_updates():
    atoms = bulk("Al", "fcc", a=4.05)
    with Mandacaru(method="dft", xc="lda", atoms=atoms, basis={"name": "PAW-LCAO", "size": "SZ"},
                   grid_spacing=.8, precision="float32",
                   parallelization={"threads": 1}) as calc:
        original = atoms.get_potential_energy()
        assert calc.result.success
        assert calc.periodic_problem.precision == "float32"
        assert calc.result.scf.n_iterations > 0
        assert atoms.get_magnetic_moment() == pytest.approx(0.)
        atoms.set_cell(atoms.cell * 1.01, scale_atoms=True)
        updated = atoms.get_potential_energy()
        assert calc.result.success
        assert updated != pytest.approx(original, abs=1e-5)
        assert not calc.calculation_required(atoms, ["energy"])


@pytest.mark.parametrize("system", ["molecule", "crystal"])
def test_a_float32_paw_dft_energy_follows_the_float64_one(system):
    """The dataset tables (the clipped reference matrix among them) are formed in the run's type."""
    energies = {}
    for precision in ("float64", "float32"):
        if system == "molecule":
            atoms, extra = molecule("H2O"), {}
            atoms.center(vacuum=2.5)
        else:
            atoms = bulk("Mg", "hcp", a=3.21, c=3.21 * 1.6235)
            extra = {"kpts": {"size": (2, 2, 2), "gamma": True},
                     "smearing": {"method": "fermi-dirac", "width": 0.1}}
        with Mandacaru(method="dft", xc="pbe", atoms=atoms, basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.35, precision=precision, parallelization={"threads": 1},
                       **extra) as calc:
            energies[precision] = atoms.get_potential_energy()
            assert calc.result.success
    # The resolution of a float32 total energy: sixteen epsilons per unit of |E|.
    bound = 16 * np.finfo(np.float32).eps * abs(energies["float64"])
    difference = abs(energies["float32"] - energies["float64"])
    print(f"{system}: float32 differs from float64 by {difference:.3e} eV (bound {bound:.3e})")
    assert difference < bound


def _h2():
    return Atoms("H2", positions=[[2.5, 2.5, 2.1], [2.5, 2.5, 2.9]], cell=[5.] * 3)


class TestRouteRefusals:
    """What float32 cannot honor raises before any setup or SCF."""

    @pytest.mark.parametrize("shots", [0, 4096])
    def test_a_saved_hamiltonian_runs_on_a_circuit_device_in_float32(self, h2_hamiltonian, shots):
        energies = {}
        for precision in ("float64", "float32"):
            optimizer = {"method": "BFGS"} if not shots else {"method": "COBYLA", "maxiter": 20}
            with Mandacaru(method="vqe", load_hamiltonian=h2_hamiltonian.path, execute_circuits=True,
                           shots=shots, precision=precision, optimizer=optimizer,
                           parallelization={"threads": 1}) as calc:
                result = calc.run()
                assert calc.provider.amplitude_dtype == getattr(np, "complex128" if precision == "float64" else "complex64")
                energies[precision] = result.optimal_energy
        # Exact: float32 rounding of a total energy. Sampled: a statistical spread of the shots.
        tolerance = 1e-4 if not shots else 0.3
        assert energies["float32"] == pytest.approx(energies["float64"], abs=tolerance)
        assert energies["float32"] == pytest.approx(h2_hamiltonian.energy_ev, abs=tolerance)

    def test_the_circuit_device_is_not_refused_for_a_geometry_run(self):
        """float32 then acts on the orbital samples of the integral build."""
        assert Mandacaru(method="vqe", precision="float32", shots=100)._precision == "float32"

    def test_a_classical_method_accepts_float32_for_the_sample_build(self):
        assert Mandacaru(method="rhf", precision="float32")._precision == "float32"
        assert Mandacaru(method="dft", precision="float32")._precision == "float32"

    def test_float32_forces_of_a_quantum_method_are_not_refused(self, monkeypatch):
        atoms = _h2()
        calc = Mandacaru(method="vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, precision="float32",
                         grid_spacing=.5, parallelization={"threads": 1})
        reached = []

        def stop(*args, **kwargs):
            reached.append(1)
            raise RuntimeError("stop")

        monkeypatch.setattr(calc, "run", stop)
        with pytest.raises(RuntimeError, match="stop"):
            calc.calculate(atoms, properties=("energy", "forces"))
        assert reached

    def test_float32_forces_of_a_mean_field_paw_molecule_are_not_refused(self, monkeypatch):
        calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"}, precision="float32",
                         grid_spacing=.5, parallelization={"threads": 1})
        reached = []

        def stop(*args, **kwargs):
            reached.append(1)
            raise RuntimeError("stop")

        monkeypatch.setattr(calc, "run", stop)
        with pytest.raises(RuntimeError, match="stop"):
            calc.calculate(_h2(), properties=("energy", "forces"))
        assert reached

    def test_float64_forces_pass_the_refusal(self, monkeypatch):
        calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"}, precision="float64",
                         grid_spacing=.5, parallelization={"threads": 1})
        reached = []

        def stop(*args, **kwargs):
            reached.append(1)
            raise RuntimeError("stop")

        monkeypatch.setattr(calc, "run", stop)
        with pytest.raises(RuntimeError, match="stop"):
            calc.calculate(_h2(), properties=("energy", "forces"))
        assert reached


class TestQuantumTolerances:
    """Every setting a float64 run accepts, a float32 run accepts: the tolerance the precision
    cannot reach is raised to that precision's floor where the solver is built, never refused."""

    @pytest.mark.parametrize("method", ["vqe", "adapt-vqe", "subspace-vqe",
                                        "subspace-adapt-vqe"])
    def test_an_optimizer_tolerance_below_the_float32_floor_is_accepted(self, method):
        calc = Mandacaru(method=method, precision="float32",
                         optimizer={"method": "SLSQP", "tol": 1e-12})
        assert calc._optimizer["tol"] == 1e-12

    @pytest.mark.parametrize("method", ["adapt-vqe", "subspace-adapt-vqe"])
    def test_an_adapt_gradient_threshold_below_the_float32_floor_is_accepted(self, method):
        Mandacaru(method=method, precision="float32",
                  convergence={"gradient": 1e-12, "energy": 1e-12})

    def test_a_tolerance_of_none_is_accepted_in_both_precisions(self):
        for precision in ("float32", "float64"):
            Mandacaru(method="vqe", precision=precision,
                      optimizer={"method": "SLSQP", "tol": None})
            Mandacaru(method="vqe", precision=precision,
                      optimizer={"method": "SPSA", "tol": None})

    def test_an_unset_tolerance_is_the_same_in_both_precisions(self):
        assert Mandacaru(method="vqe", precision="float32")._optimizer["tol"] == 1e-12
        assert Mandacaru(method="vqe")._optimizer["tol"] == 1e-12

    def test_a_circuit_device_has_no_state_vector_and_no_floor(self):
        calc = Mandacaru(method="adapt-vqe", precision="float32", shots=100,
                         convergence={"gradient": 1e-7})
        assert calc._optimizer["tol"] is None

    @pytest.mark.parametrize("source", [
        {"load_hamiltonian": "unused.parquet"},
        {"hamiltonian": object(), "n_spatial_orbitals": 2, "num_particles": (1, 1)},
    ])
    def test_cached_problems_are_accepted_on_the_state_vector_device(self, source):
        assert Mandacaru(method="vqe", precision="float32", **source)._precision == "float32"


class TestQuantumStateVector:
    """float32 reaches the solver: a complex64 state, energy within the gate."""

    def test_h2_vqe_state_is_complex64_and_the_energy_is_inside_the_gate(self):
        energies, dtypes = {}, {}
        for precision in ("float64", "float32"):
            atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, .74]], cell=[6.] * 3)
            with Mandacaru(method="vqe", basis={"name": "NAO-AE", "size": "SZ"},
                           precision=precision, parallelization={"threads": 1}) as calc:
                atoms.calc = calc
                energies[precision] = atoms.get_potential_energy() / HARTREE_TO_EV
                assert calc.problem.precision == precision
                dtypes[precision] = calc.result.state().dtype
        assert dtypes == {"float64": np.complex128, "float32": np.complex64}
        assert energies["float32"] == pytest.approx(energies["float64"], abs=5e-4)

    @pytest.mark.parametrize("method", ["vqe", "adapt-vqe"])
    def test_float32_quantum_forces_match_float64_and_finite_differences(self, method):
        forces = {}
        for precision in ("float64", "float32"):
            atoms = Atoms("H2", positions=[[2.5, 2.5, 2.1], [2.5, 2.5, 2.9]], cell=[5.] * 3)
            with Mandacaru(method=method, basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=.4,
                           active_space={"orbitals": 2}, precision=precision,
                           parallelization={"threads": 1}) as calc:
                atoms.calc = calc
                forces[precision] = atoms.get_forces()
                assert calc.problem.precision == precision
                assert calc.result.state().dtype == (
                    np.complex128 if precision == "float64" else np.complex64
                )
        max_diff_ev_ang = np.max(np.abs(forces["float32"] - forces["float64"]))
        assert max_diff_ev_ang < 1e-3, f"{method}: float32 vs float64 diff {max_diff_ev_ang:.3e} eV/A"

        # Central finite-difference check on float32 along z of atom 1.
        h = 1e-3
        e_plus, e_minus = [], []
        for sign, target in ((1.0, e_plus), (-1.0, e_minus)):
            atoms = Atoms("H2", positions=[[2.5, 2.5, 2.1], [2.5, 2.5, 2.9 + sign * h]], cell=[5.] * 3)
            with Mandacaru(method=method, basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=.4,
                           active_space={"orbitals": 2}, precision="float32",
                           parallelization={"threads": 1}) as calc:
                atoms.calc = calc
                target.append(atoms.get_potential_energy())
        fd_fz = -(e_plus[0] - e_minus[0]) / (2.0 * h)
        # The difference quotient of float32 energies carries their resolution (16 float32
        # epsilons per unit of |E|) divided by the step: the bound of the float64 test grows by it.
        noise = 16 * np.finfo(np.float32).eps * abs(e_plus[0]) / (2.0 * h)
        difference = abs(forces["float32"][1, 2] - fd_fz)
        print(f"{method}: float32 force differs from its finite difference by {difference:.3e} "
              f"eV/A (bound {max(5e-3, noise):.3e})")
        assert difference < max(5e-3, noise)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """One Al crystal file per precision."""
    folder = tmp_path_factory.mktemp("crystals")
    paths = {}
    for precision in ("float64", "float32"):
        path = str(folder / f"al_{precision}.json")
        atoms = bulk("Al", "fcc", a=4.05)
        with Mandacaru(method="dft", xc="lda", atoms=atoms, basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=.8, precision=precision, save_crystal=path,
                       parallelization={"threads": 1}):
            atoms.get_potential_energy()
        paths[precision] = path
    return paths


class TestCrystalFilePrecision:
    """A crystal file carries its precision; the constructor must equal it."""

    @pytest.mark.parametrize("stored, asked", [("float32", "float64"),
                                               ("float64", "float32")])
    def test_a_mismatch_raises_naming_both_values(self, files, stored, asked):
        with Mandacaru(method="dft", load_crystal=files[stored], precision=asked,
                       parallelization={"threads": 1}) as calc:
            with pytest.raises(ValueError) as raised:
                calc.run()
            message = str(raised.value)
            assert f"stores {stored}" in message and f"precision={asked!r}" in message
            assert calc.result is None

    @pytest.mark.parametrize("name", ["float64", "float32"])
    def test_the_matching_precision_loads_and_solves(self, files, name):
        with Mandacaru(method="dft", load_crystal=files[name], precision=name,
                       parallelization={"threads": 1}) as calc:
            calc.run()
            assert calc.result.success
            assert calc.periodic_problem.precision == name


class TestMemoryBudget:
    """With 0.7 x the float64 peak, float64 cannot run and float32 can.

    The atom-centered route sizes its grid batches from the budget, so the peak under a large budget
    is above what float64 needs at least (about 0.8 of it); 0.7 is below that and well above the
    least float32 needs (about 0.4).

    One thread: with more, the Cholesky step gives up a lane to fit a smaller
    budget, so float64 would fit too and the comparison would test the lanes.
    """

    @staticmethod
    def _run(precision, limit):
        atoms = molecule("H2O")
        atoms.center(vacuum=4.0)
        with Mandacaru(method="rhf", basis={"name": "NAO-AE", "size": "SZ"}, precision=precision,
                       parallelization={"threads": 1}, resources={"memory_limit_bytes": limit}) as calc:
            atoms.calc = calc
            energy = atoms.get_potential_energy()
            return energy / HARTREE_TO_EV, calc.context.memory_peak_bytes

    def test_float32_fits_a_budget_float64_exceeds(self):
        energy64, peak64 = self._run("float64", 2 * 1024**3)
        limit = int(0.7 * peak64)
        with pytest.raises(MemoryError):
            self._run("float64", limit)
        energy32, peak32 = self._run("float32", limit)
        assert peak32 <= limit
        # The energy float32 arithmetic resolves at this size (16 units of its rounding per unit
        # of |E|); the float64 bound is the one it always was.
        resolved = 16 * np.finfo(np.float32).eps * abs(energy64)
        print(f"float32 energy differs from float64 by {abs(energy32 - energy64):.3e} Ha "
              f"(bound {max(1e-5, resolved):.3e} Ha), peak {peak32} of {limit} bytes")
        assert abs(energy32 - energy64) < max(1e-5, resolved)
