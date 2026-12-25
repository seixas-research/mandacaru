"""Where the float32 kernels run: ``resources={"device": ...}`` and the run log's ``device`` line.

The routing itself (the break-even of each kernel, the repacking of a product the device cannot take
as it stands, the batch of a Gram tile) is gated in ``crates/mandacaru-math/tests/float32_device.rs``
and ``crates/mandacaru-algebra/tests/device_state.rs``. Here the calculator hands the switch across
and the run reports what ran where. A machine without a Metal device reports that, and the tests
that need one return early.
"""

import pytest
from ase.build import bulk

from mandacaru import Mandacaru


def silicon(**options):
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.calc = Mandacaru(method="dft", xc="pbe", precision="float32",
                           basis={"name": "PAW-LCAO", "size": "SZ"},
                           kpts={"size": (2, 2, 2), "gamma": True}, grid_spacing=0.25, **options)
    return atoms


def test_a_device_switch_that_is_not_a_boolean_is_refused():
    with pytest.raises(TypeError, match="device"):
        Mandacaru(method="dft", resources={"device": "off"})


def test_the_switched_off_device_is_reported_as_such():
    atoms = silicon(resources={"device": False})
    atoms.get_potential_energy()
    assert atoms.calc.context.peaks()["device"] == "CPU (GPU disabled for this calculation)"


def test_work_below_the_break_even_is_counted_on_the_host():
    atoms = silicon()
    atoms.get_potential_energy()
    line = atoms.calc.context.peaks()["device"]
    if "CUDA not found" in line or "no supported GPU device" in line:
        pytest.skip("no supported GPU device on this machine")
    # The grid of this crystal is below 128**3 points: its transforms ran on CPU, while on CUDA
    # its matrix products ran on GPU by default; both are accounted for in the run log.
    assert "on the host, below the device's break-even" in line, line


def test_the_device_switch_does_not_move_a_float32_energy_beyond_float32_rounding():
    on, off = silicon(), silicon(resources={"device": False})
    assert on.get_potential_energy() == pytest.approx(off.get_potential_energy(), abs=1e-4)
