# -*- coding: utf-8 -*-
# file: test/integrations/test_basis_report.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The ``[BASIS]`` fields and tables, assembled from stand-ins for the native
integrals.  The PAW-LCAO block of a real run is pinned by
``test/utils/test_logging.py::TestBasisBlock``."""

from types import SimpleNamespace

import pytest

from mandacaru import _native
from mandacaru.integrations import basis_report as report
from mandacaru.integrations.basis_report import basis_report

H2 = SimpleNamespace(numbers=(1, 1), pbc=(False, False, False))
LIH = SimpleNamespace(numbers=(3, 1), pbc=(False, False, False))


@pytest.fixture
def native(monkeypatch):
    """The native report of a basis with two functions on atom 0 and one on atom 1."""
    owners = [0, 0, 1]
    monkeypatch.setattr(_native, "integrals_report",
                        lambda _integrals: dict(atom_of_orbital=owners, n_orbitals=len(owners),
                                                overlap_min=2.5e-3))


def driver(basis="HAO", spec=None, **options):
    values = dict(basis=basis, _basis_spec={"name": "HAO"} if spec is None else spec,
                  integrals=object(), _precision="float64", method="rhf",
                  capabilities=SimpleNamespace(quantum=False))
    values.update(options)
    return SimpleNamespace(**values)


class TestAnAllElectronBasis:
    def test_it_names_the_family_and_counts_the_functions_per_element(self, native):
        fields, tables = basis_report(driver(), LIH)
        assert fields["name"] == "HAO" and fields["family"] == "all-electron"
        assert fields["basis_functions"] == 3
        assert tables["functions"] == [("symbol", "atoms", "functions_per_atom"),
                                       ("Li", 1, 2), ("H", 1, 1)]

    def test_the_smallest_overlap_eigenvalue_is_the_engine_s_and_is_stated_once(self, native):
        fields, _tables = basis_report(driver(), LIH)
        assert fields["s_min"] == "2.500e-03"
        assert list(fields).index("s_min") == list(fields).index("basis_functions") + 1

    def test_the_options_are_the_resolved_ones_and_absent_when_there_are_none(self, native):
        plain, _ = basis_report(driver(), LIH)
        assert "options" not in plain
        resolved = {"name": "HAO", "virtual_orbitals": 1}
        fields, _ = basis_report(driver(basis={"name": "HAO", "virtual_orbitals": 1},
                                        spec=resolved), LIH)
        assert fields["options"] == "{virtual_orbitals: 1}"

    def test_a_nested_option_is_written_in_a_fixed_order(self):
        assert report._option_text({"b": 1, "a": {"z": 1, "y": 2}}) == \
            "{a: {y: 2, z: 1}, b: 1}"

    def test_a_per_element_basis_is_named_as_such(self, native):
        spec = {"name": "per_element", "elements": {"Li": {"name": "HAO"}}}
        fields, _ = basis_report(driver(basis={"Li": "HAO"}, spec=spec), LIH)
        assert fields["name"] == "per-element"

    def test_the_precision_is_the_last_scalar_field_and_the_only_one(self, native):
        fields, tables = basis_report(driver(_precision="float32"), LIH)
        assert list(fields)[-1] == "precision" and fields["precision"] == "float32"
        assert list(tables) == ["functions"]


class TestACalculationWithoutAGeometry:
    def test_no_basis_was_built_so_only_the_precision_is_stated(self):
        fields, tables = basis_report(driver(integrals=None, _precision="float32"), None)
        assert fields == {"precision": "float32"} and tables == {}


def _paw(symbol):
    from mandacaru.pseudopotentials import get_paw

    try:
        return get_paw(symbol)
    except (FileNotFoundError, ValueError):
        pytest.skip("MANDACARU_PAW_PATH is not configured")


def _orbital_table(symbol, **options):
    """The ``orbitals`` rows of ``symbol`` under the shells the native engine builds, no SCF."""
    from mandacaru.integrations.basis_recipe import basis_tables
    from mandacaru.pseudopotentials.families import lookup_family
    from mandacaru.pseudopotentials.native_context import context

    pp = _paw(symbol)
    engine = dict(confinement={}, polarization={}, diffuse={})
    basis_tables(context(), lookup_family("PAW-LCAO"), options, {symbol: pp}, None, engine)
    return engine, report._orbital_rows(symbol, pp, engine)


class TestThePawOrbitalRows:
    """``orbitals`` lists basis states only, and the polarization count stands on the state the
    engine's polarization shell is built from."""

    def test_a_channel_without_a_state_has_no_row(self):
        _engine, rows = _orbital_table("H", size="DZP", energy_shift=0.1)
        assert [(row[1], row[2]) for row in rows] == [(1, 0)]       # the 1s; no 2p row
        assert rows[0][6] != "unconfined"

    def test_calcium_polarization_stands_on_the_4s_not_on_the_3d(self):
        engine, rows = _orbital_table("Ca", size="DZP", energy_shift=0.1)
        # The engine's p shell is built from the 4s (the valence leaves l = 1 empty) ...
        assert engine["polarization"]["Ca"].l == 1 and engine["polarization"]["Ca"].base_l == 0
        # ... so the count is on the 4s row and nowhere else, the 3d row included: the Gaussian
        # zeta and, by default for an s-only valence of moderate radius, the orbital zeta (was 1
        # before the per-element default of 2026-12-21).
        count = {(row[1], row[2]): row[4] for row in rows}
        assert count == {(3, 0): 0, (4, 0): 2, (3, 1): 0, (3, 2): 0}
        assert all(row[6] != "unconfined" for row in rows)

    def test_the_default_keeps_the_gaussian_alone_for_a_diffuse_s_orbital(self):
        # Potassium's confined 4s (13.05 Bohr) is past the radius where the orbital zeta helps.
        _engine, rows = _orbital_table("K", size="DZP", energy_shift=0.1)
        assert {(row[1], row[2]): row[4] for row in rows}[(4, 0)] == 1

    def test_an_unconfined_row_appears_only_when_asked_for(self):
        _engine, rows = _orbital_table("H", size="DZP", energy_shift=None)
        assert [row[6] for row in rows] == ["unconfined"]
        assert rows[0][9] == "0.000000"

    @pytest.mark.parametrize("method", ["gaussian", "orbital"])
    def test_oxygen_polarization_stands_on_the_2p_for_either_shell(self, method):
        _engine, rows = _orbital_table("O", size="DZP", energy_shift=0.1,
                                       polarization_method=method)
        count = {(row[1], row[2]): row[4] for row in rows}
        assert count == {(2, 0): 0, (2, 1): 1}

    def test_the_superset_polarization_adds_one_orbital_zeta_to_the_gaussian(self):
        _engine, rows = _orbital_table("O", size="DZP", energy_shift=0.1,
                                       polarization_method="gaussian_and_orbital")
        count = {(row[1], row[2]): row[4] for row in rows}
        assert count == {(2, 0): 0, (2, 1): 2}


class TestTheDatasetFunctional:
    """``dataset_xc`` names whose one-center exchange-correlation ran: the record's own, or a
    meta-GGA's evaluated by the engine on a record generated with another functional."""

    @staticmethod
    def fields(method, xc):
        species = {"H": SimpleNamespace(xc="pbe", source="/library/pbe-sr/H.parquet")}
        out = {}
        report._dataset_fields(SimpleNamespace(method=method, xc=xc), species, out)
        return out

    def test_a_meta_gga_names_its_own_one_center_term_on_a_pbe_record(self):
        text = self.fields("dft", "r2scan")["dataset_xc"]
        assert text.startswith("PBE") and "evaluated for r2scan" in text

    @pytest.mark.parametrize("method, xc", [("dft", "pbe"), ("dft", "hse06"), ("rhf", None)])
    def test_every_other_calculation_reads_the_record_as_stored(self, method, xc):
        text = self.fields(method, xc)["dataset_xc"]
        assert "evaluated for" not in text
