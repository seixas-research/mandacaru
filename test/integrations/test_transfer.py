"""One ansatz along a trajectory: ``transfer_temperature``, ``architecture_changed`` and ``transfer_from``.

Every trajectory is PAW-LCAO H2 (SZ, two orbitals, four qubits) in an 8 A box, a few hundredths of
an Angstrom apart; the chains are short and seeded. The carried ansatz of a geometry is matched
through the orbitals in Rust (``integrations/transfer.py`` only hands it over), so these tests
check what the calculator reports: what was carried, what ran, and whether the architecture
changed.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru, _native
from mandacaru.integrations.transfer import record
from mandacaru.utils.logging import parse_output

SETTINGS = dict(method="vasqa", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=.4, pool="qeb",
                max_steps=20, seed=7, record=False, profile=False, atomic_units=True,
                parallelization={"threads": 1})


def bond(length):
    """H2 along z, ``length`` Angstrom long, centered in the box."""
    return Atoms("H2", positions=[[4, 4, 4 - length / 2], [4, 4, 4 + length / 2]], cell=[8] * 3)


def stretch(atoms, length):
    atoms.positions[:, 2] = 4 + np.array([-.5, .5]) * length
    atoms.get_potential_energy()


def below_reference(result):
    return result.energy_hartree <= result.reference_energy + 1e-9


@pytest.fixture(scope="module")
def donor():
    """A finished calculator: the chain of H2 at 0.74 A (a non-empty ansatz)."""
    with Mandacaru(atoms=bond(.74), **SETTINGS) as calc:
        calc.run()
        assert calc.result._raw["indices"], "the donor's chain must end on a non-empty ansatz"
        yield calc


# ---------------------------------------------------------------------------------------------
# result.transfer["architecture_changed"]
# ---------------------------------------------------------------------------------------------
def test_a_frozen_architecture_re_relaxes_its_angles_and_never_changes():
    atoms = bond(.74)
    with Mandacaru(atoms=atoms, transfer=True, transfer_steps=0, **SETTINGS) as calc:
        results = []
        for length in (.74, .75, .76):
            stretch(atoms, length)
            results.append(calc.result)
    first, *later = results
    assert first._raw["indices"], "the first chain must end on a non-empty ansatz"
    for result in results:
        assert result.transfer["architecture_changed"] is False
        assert below_reference(result)
    for result in later:
        assert result.transfer["accepted"] and result.transfer["indices"] == first._raw["indices"]
        assert result._raw["indices"] == first._raw["indices"]
        assert len(result.steps) == 0


def test_a_float32_frozen_architecture_carries_its_angles_and_hessian_along_the_trajectory():
    atoms = bond(.74)
    settings = dict(SETTINGS, precision="float32", carry_hessian=True)
    with Mandacaru(atoms=atoms, transfer=True, transfer_steps=0, **settings) as calc:
        results = []
        for length in (.74, .75, .76):
            stretch(atoms, length)
            results.append(calc.result)
    first, *later = results
    assert first._raw["indices"], "the first chain must end on a non-empty ansatz"
    for result in later:
        assert result.transfer["accepted"] and result.transfer["indices"] == first._raw["indices"]
        assert result._raw["indices"] == first._raw["indices"]
        # The float32 per-type slack: sixteen epsilons per unit of the reference energy.
        slack = 16 * np.finfo(np.float32).eps * max(1., abs(result.reference_energy))
        assert result.energy_hartree <= result.reference_energy + slack
        # The Hessian leaves a float32 run as a float32 array, and a float32 seed re-enters it.
        assert result._raw["hessian"] is None or result._raw["hessian"].dtype == np.float32


def test_a_run_that_fails_before_it_starts_leaves_no_stale_seed_for_the_next_geometry():
    atoms = bond(.74)
    with Mandacaru(atoms=atoms, transfer=True, transfer_steps=0, **SETTINGS) as calc:
        stretch(atoms, .74)
        assert calc.result._raw["indices"]
        # The calculator's own seed (the ansatz of 0.74 A) was captured by this run, which fails
        # before it reaches the transfer: its result is gone and so must its seed be.
        with pytest.raises(ValueError, match="log_expressivity samples the state fidelities"):
            calc.run(log_expressivity=True)
        assert calc.result is None
        stretch(atoms, .75)
        assert calc.result.transfer["accepted"] is False
        assert calc.result.transfer["reason"] == "no previous molecular ansatz"


def test_a_refused_transfer_runs_the_full_chain_and_counts_as_a_change():
    atoms = bond(.74)
    with Mandacaru(atoms=atoms, transfer=True, transfer_threshold=1., **SETTINGS) as calc:
        stretch(atoms, .74)
        stretch(atoms, .75)
        result = calc.result
    transfer = result.transfer
    assert transfer["accepted"] is False and transfer["indices"] == [] and transfer["parameters"] == []
    assert 0. < transfer["confidence"] < 1. and "overlap" in transfer["reason"]
    assert transfer["architecture_changed"] is True
    assert len(result.steps) == SETTINGS["max_steps"]
    assert below_reference(result)


def test_the_value_table_of_architecture_changed():
    def changed(info, indices, parameters, kept=True):
        raw = dict(indices=indices, parameters=np.array(parameters), seed_relaxation=dict(kept=kept))
        record(SimpleNamespace(_transfer_info=info), raw)
        return raw["transfer"]["architecture_changed"]

    carried = dict(accepted=True, indices=[5, 7], parameters=[.2, .4])
    # No previous ansatz (the placeholder of a first geometry): nothing to compare with.
    placeholder = dict(accepted=False, confidence=0., reason="no previous molecular ansatz")
    assert changed(placeholder, [5], [.1]) is False
    # A refusal: the chain started from the empty sequence.
    assert changed(dict(accepted=False, indices=[], parameters=[]), [5, 7], [.2, .4]) is True
    # Accepted but not kept after relaxation.
    assert changed(carried, [5, 7], [.2, .4], kept=False) is True
    # Accepted and kept: the canonical architectures agree (the plain equal case included).
    assert changed(carried, [5, 7], [.3, .1]) is False
    # The same index list with one angle relaxed to zero is another architecture.
    assert changed(carried, [5, 7], [.2, 0.]) is True
    assert changed(carried, [5, 7], [0., .4]) is True
    assert changed(carried, [3, 5, 7], [0., .2, .4]) is False
    assert changed(carried, [5, 5, 7], [.1, .1, .4]) is False
    assert changed(carried, [5, 7, 2], [.2, .4, 0.]) is False
    assert changed(dict(carried, indices=[5, 5], parameters=[.1, -.1]), [], []) is False
    # An identity between equal operators does not separate them: the state is e^{(a+b)G}.
    assert changed(dict(carried, indices=[5], parameters=[.2]), [5, 7, 5], [.1, 0., .1]) is False
    assert changed(dict(carried, indices=[], parameters=[]), [5, 7, 5], [.1, 0., -.1]) is False
    assert changed(dict(carried, indices=[5, 7, 5], parameters=[.1, 0., .1]), [5], [.2]) is False
    # The two lists of an ansatz pair one for one.
    with pytest.raises(ValueError, match="pairs one angle with each operator"):
        _native.canonical_architecture([5, 7], [.1])
    with pytest.raises(ValueError, match="pairs one angle with each operator"):
        _native.canonical_architecture([5], [.1, .2])
    # A real edit: another operator, a duplicate separated by another, a different length.
    assert changed(carried, [5, 9], [.2, .4]) is True
    assert changed(carried, [5, 7, 5], [.2, .4, .1]) is True
    assert changed(carried, [5], [.2]) is True


# ---------------------------------------------------------------------------------------------
# transfer_temperature
# ---------------------------------------------------------------------------------------------
MAIN = {"initial": .02, "final": .0005}
SEEDED = {"initial": .004, "final": .001, "schedule": "logarithmic"}


def temperatures(result):
    return [row.temperature for row in result.steps]


def test_a_kept_transferred_start_runs_its_own_cooling_curve(tmp_path):
    atoms = bond(.74)
    with Mandacaru(atoms=atoms, transfer=True, transfer_steps=5, temperature=MAIN,
                   transfer_temperature=SEEDED, txt=tmp_path / "run.txt", **SETTINGS) as calc:
        stretch(atoms, .74)
        first = temperatures(calc.result)
        stretch(atoms, .75)
        second = calc.result
    assert first[0] == MAIN["initial"] and len(first) == SETTINGS["max_steps"]
    assert second.transfer["accepted"]
    cooled = temperatures(second)
    assert len(cooled) == 5 and cooled[0] == SEEDED["initial"]
    assert cooled[-1] == pytest.approx(SEEDED["final"], rel=1e-12)
    assert all(later < earlier for earlier, later in zip(cooled, cooled[1:]))
    steps = parse_output(tmp_path / "run.txt")["steps"]
    setup = steps[1]["setup"]
    assert setup["transfer_temperature_schedule"] == "logarithmic"
    assert float(setup["transfer_temperature_initial_Ha"]) == SEEDED["initial"]
    assert float(setup["transfer_temperature_final_Ha"]) == SEEDED["final"]
    assert setup["temperature_schedule"] == "geometric"
    assert float(setup["temperature_initial_Ha"]) == MAIN["initial"]


def test_a_refused_start_runs_the_main_curve_whatever_the_transfer_temperature_is():
    atoms = bond(.74)
    with Mandacaru(atoms=atoms, transfer=True, transfer_threshold=1., transfer_steps=5, temperature=MAIN,
                   transfer_temperature=SEEDED, **SETTINGS) as calc:
        stretch(atoms, .74)
        stretch(atoms, .75)
        result = calc.result
    assert not result.transfer["accepted"]
    used = temperatures(result)
    assert len(used) == SETTINGS["max_steps"] and used[0] == MAIN["initial"]
    assert used[-1] == pytest.approx(MAIN["final"], rel=1e-12)


@pytest.mark.parametrize("value, error", [
    ({"initial": .004, "final": .001, "schedule": "linear"}, ValueError),
    ({"initial": .004, "final": .001, "schedule": 3}, TypeError),
    ({"initial": .004, "final": .001, "kind": "logarithmic"}, ValueError),
    ({"initial": .004}, ValueError),
    ({"schedule": "logarithmic"}, ValueError),
    ({"initial": .004, "final": True}, TypeError),
    ({"initial": .004, "final": "cold"}, TypeError),
])
def test_a_malformed_transfer_temperature_raises(value, error):
    with pytest.raises(error):
        Mandacaru(atoms=bond(.74), transfer=True, transfer_temperature=value, **SETTINGS)


def test_the_transfer_temperature_needs_a_transfer_and_a_search():
    with pytest.raises(ValueError, match="transfer_temperature requires transfer=True"):
        Mandacaru(atoms=bond(.74), transfer_temperature=SEEDED, **SETTINGS)
    options = dict(atoms=bond(.74), basis={"name": "PAW-LCAO", "size": "SZ"}, transfer=True, grid_spacing=.4,
                   parallelization={"threads": 1})
    with pytest.raises(ValueError, match="does not use: transfer_temperature"):
        Mandacaru(method="adapt-vqe", transfer_temperature=SEEDED, **options)


def test_a_bad_endpoint_raises_when_the_calculator_is_built():
    with pytest.raises(ValueError, match="temperatures"):
        Mandacaru(atoms=bond(.74), transfer=True, transfer_temperature={"initial": -.001, "final": .001}, **SETTINGS)


# ---------------------------------------------------------------------------------------------
# transfer_from
# ---------------------------------------------------------------------------------------------
def test_a_donor_seeds_the_first_geometry_and_the_own_transfer_takes_over_after():
    with Mandacaru(atoms=bond(.74), **SETTINGS) as donor_calc:
        donor_calc.run()
        carried = donor_calc.result._raw["indices"]
        assert carried
        atoms = bond(.75)
        with Mandacaru(atoms=atoms, transfer=True, transfer_from=donor_calc, transfer_steps=0, **SETTINGS) as calc:
            # The handover was captured when the recipient was built: the donor is not needed now.
            donor_calc.close()
            atoms.get_potential_energy()
            first = calc.result
            assert first.transfer["accepted"] and first.transfer["indices"] == carried
            assert first._raw["indices"] == carried and len(first.steps) == 0
            assert first.transfer["architecture_changed"] is False
            assert below_reference(first)
            stretch(atoms, .76)
            second = calc.result
            assert second.transfer["accepted"] and second.transfer["indices"] == first._raw["indices"]
            assert len(second.steps) == 0 and second.transfer["architecture_changed"] is False
            assert below_reference(second)


def test_an_overlap_refusal_of_a_donor_is_recorded_and_the_recipient_runs_a_full_chain(donor):
    atoms = bond(.75)
    with Mandacaru(atoms=atoms, transfer=True, transfer_from=donor, transfer_threshold=1., **SETTINGS) as calc:
        atoms.get_potential_energy()
        result = calc.result
    assert result.transfer["accepted"] is False and 0. <= result.transfer["confidence"] <= 1.
    assert len(result.steps) == SETTINGS["max_steps"] and result.transfer["architecture_changed"] is True


def test_the_donor_is_checked_in_order(donor):
    options = dict(atoms=bond(.75), transfer=True, **SETTINGS)
    with pytest.raises(TypeError, match="transfer_from must be a Mandacaru calculator, not str"):
        Mandacaru(**dict(options, transfer_from="donor"))
    # The type comes first: before the transfer flag and before the basis is built.
    with pytest.raises(TypeError, match="transfer_from must be a Mandacaru calculator, not str"):
        Mandacaru(**dict(options, transfer=False, transfer_from="donor"))
    # The booleans are checked before the donor's flag requirement: 1 is not True.
    with pytest.raises(TypeError, match="transfer and update_between_geometries must be booleans"):
        Mandacaru(**dict(options, transfer=1, transfer_from=donor))
    with pytest.raises(ValueError, match="transfer_from requires transfer=True"):
        Mandacaru(**dict(options, transfer=False, transfer_from=donor))
    with pytest.raises(ValueError, match="molecular transfer requires local native execution and a fresh"):
        Mandacaru(**dict(options, transfer_from=donor, resume="state.json"))
    # A donor with no result yet, or one that was closed or reset.
    fresh = Mandacaru(atoms=bond(.74), **SETTINGS)
    closed = Mandacaru(atoms=bond(.74), **SETTINGS)
    closed.run()
    closed.close()
    reset = Mandacaru(atoms=bond(.74), **SETTINGS)
    reset.run()
    reset.reset()
    try:
        for dead in (fresh, closed, reset):
            with pytest.raises(ValueError, match="needs a donor that has finished a calculation"):
                Mandacaru(**dict(options, transfer_from=dead))
    finally:
        for calc in (fresh, reset):
            calc.close()


@pytest.mark.parametrize("name, change", [
    ("method", dict(method="valsqa")),
    ("pool", dict(pool="fermionic")),
    ("mapping", dict(mapping="parity")),
    ("basis", dict(basis={"name": "PAW-LCAO", "size": "DZ"})),
    ("active_space", dict(active_space={"orbitals": 1})),
])
def test_a_donor_that_differs_in_what_defines_the_ansatz_is_refused_by_name(donor, name, change):
    options = dict(SETTINGS, atoms=bond(.75), transfer=True, transfer_from=donor)
    with pytest.raises(ValueError, match=f"differs in .*{name}"):
        Mandacaru(**dict(options, **change))


def test_every_difference_is_listed(donor):
    options = dict(SETTINGS, atoms=bond(.75), transfer=True, transfer_from=donor,
                   pool="fermionic", mapping="parity")
    with pytest.raises(ValueError, match="differs in pool, mapping"):
        Mandacaru(**options)


def test_a_donor_without_an_ansatz_is_refused():
    context = _native.Context(threads=1)
    operator = context.pauli_operator(4, [("ZIII", .3, 0.), ("XXII", .2, 0.), ("YYII", .2, 0.)])
    with Mandacaru(method="vasqa", hamiltonian=operator, n_spatial_orbitals=2, num_particles=(1, 0), pool="qeb",
                   max_steps=4, max_length=2, seed=7, profile=False, parallelization={"threads": 1}) as bare:
        bare.run()
        with pytest.raises(ValueError, match="holds no variational ansatz"):
            Mandacaru(method="vasqa", atoms=bond(.75), pool="qeb", transfer=True, transfer_from=bare,
                      profile=False, parallelization={"threads": 1})


def test_another_composition_raises_when_the_first_geometry_runs(donor):
    trimer = Atoms("H3", positions=[[4, 4, 2.9], [4, 4, 4], [4, 4, 5.1]], cell=[8] * 3)
    with Mandacaru(atoms=trimer, charge=1, transfer=True, transfer_from=donor, **SETTINGS) as calc:
        with pytest.raises(ValueError, match="does not match this system.*atomic composition"):
            calc.run()


def test_a_retry_after_a_failed_donor_run_says_the_donor_seed_was_spent(donor):
    trimer = Atoms("H3", positions=[[4, 4, 2.9], [4, 4, 4], [4, 4, 5.1]], cell=[8] * 3)
    with Mandacaru(atoms=trimer, charge=1, transfer=True, transfer_from=donor, **SETTINGS) as calc:
        with pytest.raises(ValueError, match="does not match this system"):
            calc.run()
        assert calc.result is None
        calc.run()
        assert calc.result.transfer["accepted"] is False
        assert "donor seed was spent" in calc.result.transfer["reason"]
        # A finished calculation hands over to the calculator's own transfer, which has a reason of its own.
        calc.run()
        assert "donor seed" not in calc.result.transfer.get("reason", "")


def test_the_images_of_a_band_start_each_from_its_neighbor_and_the_band_has_a_barrier():
    """Collinear proton transfer in H3+ (end protons fixed, the middle one moves); one calculator per
    image, each seeded from the previous image's finished chain, then one NEB force evaluation."""
    from ase.mep import NEB

    def chain(z):
        return Atoms("H3", positions=[[4, 4, 2.], [4, 4, z], [4, 4, 6.]], cell=[8] * 3)

    reactant, product = chain(3.1667), chain(4.8333)
    images = [reactant] + [reactant.copy() for _ in range(3)] + [product]
    NEB(images).interpolate()
    options = dict(SETTINGS, charge=1, max_steps=12)
    reactant.calc, product.calc = Mandacaru(**options), Mandacaru(**dict(options, seed=8))
    calcs = [image.calc for image in (reactant, product)]
    try:
        reactant.get_potential_energy()
        product.get_potential_energy()
        assert reactant.calc.result._raw["indices"]
        for number in (1, 2, 3):
            image = images[number]
            image.calc = Mandacaru(**dict(options, seed=10 + number), transfer=True, transfer_threshold=.75,
                                   transfer_from=images[number - 1].calc, transfer_steps=3,
                                   transfer_temperature={"initial": 5e-3, "final": 1e-3})
            calcs.append(image.calc)
            image.get_potential_energy()
            transfer = image.calc.result.transfer
            assert transfer["accepted"] and .75 <= transfer["confidence"] <= 1.
            assert isinstance(transfer["architecture_changed"], bool)
            assert len(image.calc.result.steps) == 3 and below_reference(image.calc.result)
        forces = NEB(images).get_forces()
        assert forces.shape == (3 * 3, 3) and np.isfinite(forces).all()
        energies = [image.get_potential_energy() for image in images]
    finally:
        for calc in calcs:
            calc.close()
    assert min(energies[1:4]) > max(energies[0], energies[4])
    assert energies[2] == max(energies)


def test_a_non_search_method_does_not_take_a_donor(donor):
    with pytest.raises(ValueError, match="does not use: transfer_from"):
        Mandacaru(method="adapt-vqe", atoms=bond(.75), basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=.4,
                  transfer=True, transfer_from=donor, parallelization={"threads": 1})


def test_adaptive_exploration_boosts_temperature_after_zero_edit_streak():
    atoms = bond(.74)
    with pytest.raises(ValueError, match="adaptive_exploration requires transfer=True"):
        Mandacaru(atoms=atoms, adaptive_exploration=True, **SETTINGS)
    with Mandacaru(atoms=atoms, transfer=True, transfer_steps=0, temperature=0.01,
                   adaptive_exploration=True, **SETTINGS) as calc:
        for length in (.74, .75, .76, .77):
            stretch(atoms, length)
            assert calc.result.energy_hartree < 0.0
        # After >=2 zero-edit transfer steps, exploration_boost increases (> 1.0)
        assert calc._exploration_boost > 1.0
