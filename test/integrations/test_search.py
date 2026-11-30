"""The temperature schedule and the position temperature of ``integrations/search.py``.

The option shapes are checked in Python; every number (a temperature, a schedule name, the
position temperature) is validated by the Rust search, which ``Mandacaru(...)`` runs on its
options at construction (``_native.validate_search``); its error surfaces as ``ValueError``.
"""
import pytest

from mandacaru import Mandacaru, _native
from mandacaru.utils.logging import parse_output

HOT, COLD = .02, .0005


def calculator(**options):
    context = _native.Context(threads=1)
    operator = context.pauli_operator(4, [("ZIII", .3, 0.), ("XXII", .2, 0.), ("YYII", .2, 0.)])
    settings = dict(method="vasqa", hamiltonian=operator,
                    n_spatial_orbitals=2, num_particles=(1, 0),
                    max_steps=24, max_length=4, seed=7, atomic_units=True,
                    profile=False, parallelization={"threads": 1})
    settings.update(options)
    return Mandacaru(**settings)


@pytest.mark.parametrize("temperature", [
    {"initial": HOT, "final": COLD, "schedule": "linear"},
    {"initial": HOT, "final": COLD, "schedule": "Geometric"},
    {"initial": HOT, "final": COLD, "schedule": 3},
    {"initial": HOT, "final": COLD, "kind": "logarithmic"},
    {"initial": HOT, "schedule": "logarithmic"},
    {"final": COLD, "schedule": "logarithmic"},
    {"schedule": "logarithmic"},
])
def test_an_unknown_name_a_stray_key_or_a_missing_end_raises(temperature):
    with pytest.raises((TypeError, ValueError)):
        with calculator(temperature=temperature) as calc:
            calc.run()


@pytest.mark.parametrize("value", [0., -.5, float("inf"), float("nan"), 1e-5])
def test_the_position_temperature_is_refused_when_the_calculator_is_built(value):
    # 1e-5 at max_length=4: the weights of the first positions underflow. No run, no `with`.
    with pytest.raises(ValueError, match="position_temperature"):
        calculator(position_temperature=value)


@pytest.mark.parametrize("value", [True, "0.5", None])
def test_a_position_temperature_that_is_not_a_number_is_a_type_error(value):
    with pytest.raises(TypeError, match="position_temperature"):
        calculator(position_temperature=value)


@pytest.mark.parametrize("options", [
    {"temperature": {"initial": HOT, "final": -COLD}},
    {"temperature": {"initial": float("nan"), "final": COLD}},
    {"temperature": {"initial": HOT, "final": 0.}},
    {"temperature": float("inf")},
    {"temperature": -.01},
    {"replicas": 2, "temperature": 0.},
    {"proposal_temperature": 0.},
    {"proposal": "alias"},
    {"replace_start": "alias"},
    {"transfer": True, "transfer_temperature": {"initial": HOT, "final": -COLD}},
    {"transfer": True, "transfer_temperature": float("nan")},
])
def test_a_temperature_outside_the_searchs_range_is_refused_when_the_calculator_is_built(options):
    with pytest.raises(ValueError):
        calculator(**options)


def test_a_transfer_control_is_refused_without_the_transfer_it_belongs_to():
    for options in ({"transfer_temperature": .01}, {"transfer_steps": 3}, {"transfer_from": object()}):
        with pytest.raises((TypeError, ValueError)):
            calculator(**options)


def test_a_valid_transfer_temperature_builds():
    with calculator(transfer=True, transfer_steps=0,
                    transfer_temperature={"initial": COLD, "final": COLD / 2, "schedule": "logarithmic"}):
        pass


@pytest.mark.parametrize("schedule", ["geometric", "logarithmic"])
def test_a_schedule_cools_from_the_initial_to_the_final_temperature(schedule, tmp_path):
    temperature = {"initial": HOT, "final": COLD, "schedule": schedule}
    with calculator(temperature=temperature, txt=tmp_path / "run.txt") as calc:
        result = calc.run()
        assert result.energy_hartree == pytest.approx(-.5, abs=1e-9)
        used = [row["temperature"] for row in result._raw["chain_steps"]]
    assert used[0] == HOT
    assert used[-1] == pytest.approx(COLD, rel=1e-12)
    assert all(later < earlier for earlier, later in zip(used, used[1:]))
    assert parse_output(tmp_path / "run.txt")["setup"]["temperature_schedule"] == schedule


def test_the_default_and_a_named_geometric_schedule_are_the_same_chain():
    with calculator(atomic_units=False) as default, calculator(
            atomic_units=False,
            temperature={"initial": .1, "final": .001, "schedule": "geometric"}) as named:
        assert default.run()._raw["chain_steps"] == named.run()._raw["chain_steps"]


def test_a_scalar_temperature_is_constant_whatever_the_schedule_would_be(tmp_path):
    with calculator(temperature=.01, txt=tmp_path / "run.txt") as calc:
        used = [row["temperature"] for row in calc.run()._raw["chain_steps"]]
    assert used == pytest.approx([.01] * len(used), rel=1e-15)
    assert parse_output(tmp_path / "run.txt")["setup"]["temperature_schedule"] == "geometric"
