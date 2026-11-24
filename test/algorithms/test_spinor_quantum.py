"""Quantum methods on a spinor (generalized-orbital) model, against exact diagonalization.

A molecule on a spin-orbit dataset (HBr on ``pbe-fr``, SZ) gives a 10-qubit model of 8 electrons in
10 spinors, whose spin slots mix: only the total electron count is conserved. Every method below
reaches it through ``Mandacaru(method=...)`` and is compared with the exact levels of the same
qubit Hamiltonian in the 8-electron sector, in Hartree.
"""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
GROUND = 1e-6
STATES = dict(num_states=3, weights=[0.5, 0.3, 0.2])
# The seeded random search depends on the gauge of the spinors. With the deterministic Kramers-pair
# frame it stops 6.7e-6 Ha above the exact level at 300 x 20 and plateaus 2.0e-6 above it at 600 x 24 and
# at 1000 x 24 (before the frame, the arbitrary gauge of the eigensolver reached it to 1e-14 at 300 x 20).
SEARCH = dict(max_steps=600, max_length=24, seed=1)
SEARCH_GROUND = 3e-6
TIGHT = dict(convergence={"gradient": 1e-7, "energy": 1e-9}, max_iterations=80)


def hydrogen_bromide():
    atoms = Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.41]], cell=[6.0, 6.0, 7.0])
    atoms.center()
    return atoms


def solve(method, **options):
    atoms = hydrogen_bromide()
    atoms.calc = Mandacaru(method=method, basis=BASIS, grid_spacing=0.35, trace=False, **options)
    atoms.get_potential_energy()
    return atoms.calc


@pytest.fixture(scope="module")
def spinor_levels():
    """The exact levels (Ha) of the 8-electron sector of the HBr spinor model."""
    model = solve("ghf").result.hamiltonian
    assert model.spinor
    matrix = model.operator().matrix()
    electrons = sum(model.num_particles)
    rows = [i for i in range(matrix.shape[0]) if bin(i).count("1") == electrons]
    block = matrix[np.ix_(rows, rows)]
    return np.linalg.eigvalsh(0.5 * (block + block.conj().T))


def hartree(calc):
    return calc.result.energy_hartree


def test_the_default_pool_of_every_quantum_method_is_spin_orbit(spinor_levels):
    for method in ("vqe", "adapt-vqe"):
        calc = solve(method, **TIGHT)
        assert calc._pool == "spin-orbit"
        assert hartree(calc) == pytest.approx(spinor_levels[0], abs=GROUND)


@pytest.mark.parametrize("pool", ["fermionic", "qeb", "ceo", "ceo-ovp"])
def test_a_pool_that_keeps_the_spin_of_an_excitation_is_refused_on_a_spinor(pool):
    with pytest.raises(NotImplementedError, match="spin-orbit"):
        solve("adapt-vqe", pool=pool)


@pytest.mark.parametrize("method", ["vasqa", "valsqa"])
def test_architecture_search_reaches_the_spinor_ground_state(method, spinor_levels):
    calc = solve(method, **SEARCH, **TIGHT)
    assert calc._pool == "spin-orbit"
    assert hartree(calc) == pytest.approx(spinor_levels[0], abs=SEARCH_GROUND)


@pytest.mark.parametrize(
    "method", ["subspace-vqe", "subspace-adapt-vqe", "subspace-vasqa", "subspace-valsqa"]
)
def test_a_subspace_method_is_refused_on_a_spinor_model(method):
    """Their excited roots stop at least 2.7e-3 Ha above the exact levels (the refusal's reason)."""
    with pytest.raises(NotImplementedError, match="subspace calculation on a spinor model"):
        solve(method, **STATES, **TIGHT)


def exact_ground(model):
    """The lowest level (Ha) of the sector with the model's electron count."""
    matrix = model.operator().matrix()
    electrons = sum(model.num_particles)
    rows = [i for i in range(matrix.shape[0]) if bin(i).count("1") == electrons]
    block = matrix[np.ix_(rows, rows)]
    return np.linalg.eigvalsh(0.5 * (block + block.conj().T))[0]


def test_a_frozen_kramers_pair_and_an_active_space_reach_their_exact_ground_state():
    """One frozen pair (two spinors) of the four occupied pairs, the other four of the five active:
    a 6-electron model in 8 spinors (8 qubits), solved to the exact level of the same model."""
    calc = solve("adapt-vqe", active_space={"frozen": 1, "orbitals": 4}, **TIGHT)
    model = calc.result.hamiltonian
    assert model.spinor and model.operator().matrix().shape[0] == 2**8 and sum(model.num_particles) == 6
    assert calc._pool == "spin-orbit"
    assert hartree(calc) == pytest.approx(exact_ground(model), abs=GROUND)


FACTORIZED = {"method": "cholesky", "representation": "double-factorized", "truncation": 0.0}


def test_a_double_factorized_spinor_model_has_the_exact_ground_state_of_the_dense_one():
    """Untruncated, the spinor double factorization is the dense model (the Rust gate is the 16-spinor
    model to 6e-12 Ha); here the 10-spinor HBr model, with and without a frozen Kramers pair."""
    for space in (None, {"frozen": 1, "orbitals": 4}):
        dense = solve("ghf", active_space=space).result.hamiltonian
        factorized = solve("ghf", active_space=space, two_body=FACTORIZED).result.hamiltonian
        assert factorized.spinor and factorized.two_body_report["representation"] == "double-factorized"
        assert exact_ground(factorized) == pytest.approx(exact_ground(dense), abs=1e-10)


def test_the_force_of_a_double_factorized_spinor_model_is_refused_by_name():
    with pytest.raises(NotImplementedError, match="double-factorized"):
        atoms = hydrogen_bromide()
        atoms.calc = Mandacaru(method="adapt-vqe", basis=BASIS, grid_spacing=0.35, trace=False,
                               two_body=FACTORIZED, **TIGHT)
        atoms.get_forces()


def test_a_spinor_active_space_refuses_what_a_spatial_one_ranks_by():
    for space in ({"method": "mp2"}, {"threshold": 1e-3}, {"symmetry": True}, {"correlating_pairs": True}):
        with pytest.raises(NotImplementedError, match="spinor"):
            solve("adapt-vqe", active_space=space)


# --------------------------------------------------------------------------- #
# A spinor Hamiltonian that comes from outside the SCF: supplied, saved and loaded.
#
# Four spinors (slots 0, 1 alpha; 2, 3 beta), two electrons, the reference on slots 0 and 2. The
# slot pairs (0, 3) and (2, 1) are each an alpha and a beta slot that the spin-orbit term mixes,
# h = [[e, d], [d, -e]] on a pair (e on its first slot), so the model has the closed-form ground
# energy -(E_a + E_b) with E = hypot(e, d), one electron in each pair. The interacting models'
# exact diagonalization is in the Rust tests ``quantum_spinor_files.rs`` and
# ``quantum_spinor_wannier.rs``.
# --------------------------------------------------------------------------- #

PAIRS = (((0, 3), 0.3, 0.2), ((2, 1), 0.1, 0.25))


def mixed_spinor_hamiltonian():
    from mandacaru.core.mapping import Fermion

    one = np.zeros((4, 4))
    for (first, second), shift, mixing in PAIRS:
        one[first, first], one[second, second] = shift, -shift
        one[first, second] = one[second, first] = mixing
    return Fermion.from_integrals(one)


EXACT = -sum(float(np.hypot(shift, mixing)) for _, shift, mixing in PAIRS)
SUPPLIED = dict(num_particles=(1, 1), n_spatial_orbitals=2, trace=False, max_iterations=40)


def test_a_supplied_spin_mixing_hamiltonian_is_a_spinor_problem():
    calc = Mandacaru(method="adapt-vqe", hamiltonian=mixed_spinor_hamiltonian(), **SUPPLIED)
    result = calc.run()
    assert calc._pool == "spin-orbit"
    assert calc.problem.spinor
    assert result.optimal_energy == pytest.approx(EXACT * 27.211386245988, abs=1e-6)


def test_a_supplied_spin_mixing_hamiltonian_refuses_a_pool_that_keeps_the_spin():
    with pytest.raises(NotImplementedError, match="spin-orbit"):
        Mandacaru(method="adapt-vqe", pool="ceo", hamiltonian=mixed_spinor_hamiltonian(), **SUPPLIED).run()


@pytest.mark.parametrize("suffix", [".json", ".parquet"])
def test_a_saved_spinor_hamiltonian_loads_as_a_spinor_problem(tmp_path, suffix):
    path = str(tmp_path / f"spinor{suffix}")
    saved = Mandacaru(method="vqe", hamiltonian=mixed_spinor_hamiltonian(), save_hamiltonian=path, **SUPPLIED)
    saved.run()
    loaded = Mandacaru(method="adapt-vqe", load_hamiltonian=path, trace=False, max_iterations=40)
    result = loaded.run()
    assert loaded.problem.spinor and loaded._pool == "spin-orbit"
    assert result.optimal_energy == pytest.approx(EXACT * 27.211386245988, abs=1e-6)


def test_a_spinor_file_is_schema_version_two_and_a_collinear_one_stays_one(tmp_path):
    from mandacaru.core.serialization import load_hamiltonian, save_hamiltonian
    from mandacaru.core.mapping import PauliSum

    terms = PauliSum({"ZIII": 0.3, "IIZI": 0.1})
    spinor = save_hamiltonian(tmp_path / "s.json", terms, num_particles=(1, 1), n_spatial_orbitals=2, spinor=True)
    plain = save_hamiltonian(tmp_path / "c.json", terms, num_particles=(1, 1), n_spatial_orbitals=2)
    import json

    assert json.load(open(spinor))["version"] == 2 and load_hamiltonian(spinor).metadata["spinor"] is True
    assert json.load(open(plain))["version"] == 1 and "spinor" not in load_hamiltonian(plain).metadata


def test_a_per_spin_file_with_spin_mixing_terms_is_refused_by_name(tmp_path):
    from mandacaru.core.mapping import PauliSum
    from mandacaru.core.serialization import save_hamiltonian

    mixing = PauliSum({"XIXI": 0.2, "YIYI": 0.2, "ZIII": 0.3})
    path = save_hamiltonian(tmp_path / "old.json", mixing, num_particles=(1, 1), n_spatial_orbitals=2)
    with pytest.raises(NotImplementedError, match="mixes alpha and beta"):
        Mandacaru(method="vqe", load_hamiltonian=path, trace=False).run()
