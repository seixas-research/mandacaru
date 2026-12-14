# -*- coding: utf-8 -*-
# file: test/pseudopotentials/test_geometry_gate.py

# This code is part of Mandacaru.
# MIT License

"""The geometry gate of a library (``paw::validate::geometry``, ``scripts/geometry_gate.py``):
the native table, scan plan and row, and the script that runs the scans with the calculator.
The thresholds are tested in ``crates/mandacaru-core/tests/basis_paw/paw_geometry_gate.rs``; the
calculator here is a stand-in with a parabolic energy, so no SCF runs."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

from mandacaru import _native

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "geometry_gate.py"


def _script():
    spec = importlib.util.spec_from_file_location("geometry_gate_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_table_the_plan_and_the_row_come_from_the_native_gate():
    systems = _native.paw_geometry_systems()
    assert {"N2", "CO", "Si", "Cu"} <= set(systems)
    n2 = _native.paw_geometry_reference("N2")
    assert n2["kind"] == "molecule" and n2["tolerance"] == pytest.approx(0.010)
    cu = _native.paw_geometry_reference("Cu")
    assert cu["kind"] == "crystal" and cu["structure"] == "fcc" and cu["mesh"] == 8
    plan = _native.paw_geometry_plan("Cu", 0.2)
    assert plan["basis"] == "QZ2P" and plan["pin_ev"] > 0
    assert plan["scales"] == sorted(plan["scales"], reverse=True)
    assert _native.paw_geometry_plan("N2", 0.2)["pin_ev"] is None
    with pytest.raises(ValueError, match="no geometry reference"):
        _native.paw_geometry_reference("Unobtainium")


def test_a_miss_is_a_finding_a_hit_passes_and_a_small_basis_is_no_gate():
    n2 = _native.paw_geometry_reference("N2")
    scales = _native.paw_geometry_plan("N2", 0.2)["scales"]

    def row(bond, basis):
        at = bond / n2["length"]
        return _native.paw_geometry_row("N2", basis, [(s, -3.0 + 40.0 * (s - at) ** 2) for s in scales])

    hit = row(n2["length"] + 0.004, "QZ2P")
    assert hit["status"] == "pass" and not hit["finding"]
    miss = row(n2["length"] + 0.021, "QZ2P")
    assert miss["status"] == "reported" and miss["finding"] and miss["gate"] == "G15"
    assert "signed +0.0210" in miss["detail"]
    dzp = row(n2["length"] + 0.05, "DZP")
    assert dzp["status"] == "reported" and not dzp["finding"] and dzp["threshold"] is None


class _Calculator:
    """Records how the script builds each calculator."""

    built = []

    def __init__(self, **options):
        self.options = options
        _Calculator.built.append(options)


def test_the_script_scans_a_crystal_with_one_pin_and_a_grid_that_follows_the_cell(monkeypatch):
    module = _script()
    monkeypatch.setattr(module, "Mandacaru", _Calculator)

    # A stand-in energy: the scan's only job is to hand every point to the native fit.
    seen = {}
    real_row = module._native.paw_geometry_row

    def row(system, basis, points):
        seen[system] = (basis, list(points))
        return real_row(system, basis, [(s, (s - 1.0) ** 2) for s, _ in points])

    monkeypatch.setattr(module._native, "paw_geometry_row", row)
    monkeypatch.setattr(module, "bulk", lambda *a, **k: _FakeAtoms(k["a"]))
    _Calculator.built.clear()
    out = module.scan("Cu", "/library/pbe-sr", size="QZ2P", xc="pbe", spacing=0.2, threads=1)
    assert out["status"] in ("pass", "reported")
    pins = {o["basis"]["filter_cutoff"] for o in _Calculator.built}
    assert len(pins) == 1 and pins.pop() == _native.paw_geometry_plan("Cu", 0.2)["pin_ev"]
    spacings = [o["grid_spacing"] for o in _Calculator.built]
    scales = _native.paw_geometry_plan("Cu", 0.2)["scales"]
    assert spacings == pytest.approx([0.2 * s for s in scales])
    assert all(o["kpts"]["size"] == (8, 8, 8) for o in _Calculator.built)
    assert [s for s, _ in seen["Cu"][1]] == scales


class _FakeAtoms:
    def __init__(self, a):
        self.a = a
        self.calc = None

    @property
    def calc(self):
        return self._calc

    @calc.setter
    def calc(self, value):
        self._calc = value

    def get_potential_energy(self):
        return 0.0
