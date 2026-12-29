# -*- coding: utf-8 -*-
# file: test/test_cli.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The ``mandacaru`` console script.

``cli.py`` is a thin adapter over the single entry point: it reads a geometry,
forwards its options to ``Mandacaru(...)`` and prints one JSON report.  The
tests check three things: the options it forwards are the ones given, a real
run agrees with calling ``Mandacaru`` directly, and bad input is refused the
way argparse refuses it.  The PAW library commands live in
``test/pseudopotentials/test_library_cli.py``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import mandacaru
from mandacaru import Geometry, Mandacaru
from mandacaru.cli import main
from mandacaru.version import __version__

H2 = {
    "numbers": [1, 1],
    "positions": [[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
    "cell": [[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]],
}
QUICK = ["--method", "rhf", "--grid-spacing", "0.5", "--parallelization", "threads=1"]


@pytest.fixture
def h2_json(tmp_path):
    path = tmp_path / "h2.json"
    path.write_text(json.dumps(H2))
    return str(path)


class Recorder:
    """Stands in for ``Mandacaru``: records how the CLI builds and calls it."""

    instances = []

    def __init__(self, **options):
        self.options = options
        self.calls = []
        self.results = {"forces": np.zeros((2, 3))}
        Recorder.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _result(self):
        class Result:
            success = True

            @staticmethod
            def in_units(unit):
                return -1.0

        return Result()

    def run(self, geometry=None):
        self.calls.append(("run", geometry))
        return self._result()

    def calculate(self, geometry, properties):
        self.calls.append(("calculate", geometry, tuple(properties)))
        return self._result()


@pytest.fixture
def recorder(monkeypatch):
    Recorder.instances = []
    monkeypatch.setattr(mandacaru, "Mandacaru", Recorder)
    return Recorder


class TestForwardedOptions:
    def test_the_defaults_reach_the_calculator(self, recorder, h2_json):
        assert main([h2_json]) == 0
        options = recorder.instances[0].options
        assert options["method"] == "dft" and options["xc"] == "lda"
        assert options["basis"] == "NAO-AE" and options["grid_spacing"] == 0.2
        assert options["resources"] == {"memory_limit_bytes": 32768 * 1024**2}
        # Absent, the calculator's own default worker count applies.
        assert "parallelization" not in options
        assert options["load_hamiltonian"] is None
        assert options["save_hamiltonian"] is None
        assert options["load_crystal"] is None
        assert options["precision"] == "float64"

    def test_every_option_given_is_forwarded(self, recorder, h2_json):
        assert main([h2_json, "--method", "dft", "--xc", "pbe", "--basis",
                     "STO-3G", "--grid-spacing", "0.3", "--parallelization",
                     "kpts=2,threads=3",
                     "--memory-mb", "64", "--save-hamiltonian", "h.parquet"]) == 0
        options = recorder.instances[0].options
        assert (options["xc"], options["basis"]) == ("pbe", "STO-3G")
        assert options["grid_spacing"] == 0.3
        assert options["parallelization"] == {"kpts": 2, "threads": 3}
        assert options["resources"] == {"memory_limit_bytes": 64 * 1024**2}
        assert options["save_hamiltonian"] == "h.parquet"

    def test_crystal_orbitals_are_forwarded_only_when_given(self, recorder, h2_json):
        """Absent, the calculator's own default (and its refusals) apply."""
        assert main([h2_json]) == 0
        assert "crystal_orbitals" not in recorder.instances[0].options
        assert main([h2_json, "--method", "vqe", "--crystal-orbitals", "real-space"]) == 0
        assert recorder.instances[1].options["crystal_orbitals"] == "real-space"

    def test_the_run_log_is_forwarded_only_when_given(self, recorder, h2_json):
        assert main([h2_json]) == 0
        assert "txt" not in recorder.instances[0].options
        assert main([h2_json, "--txt", "run.log"]) == 0
        assert recorder.instances[1].options["txt"] == "run.log"

    def test_the_precision_is_forwarded(self, recorder, h2_json):
        assert main([h2_json, "--precision", "float32"]) == 0
        assert recorder.instances[0].options["precision"] == "float32"

    def test_a_cached_problem_needs_no_geometry(self, recorder, capsys):
        assert main(["--load-hamiltonian", "h.parquet", "--method", "vqe"]) == 0
        instance = recorder.instances[0]
        assert instance.options["load_hamiltonian"] == "h.parquet"
        assert instance.calls == [("run", None)]

    def test_a_cached_crystal_needs_no_geometry(self, recorder):
        assert main(["--load-crystal", "c.json"]) == 0
        assert recorder.instances[0].options["load_crystal"] == "c.json"

    def test_forces_use_the_calculate_route(self, recorder, h2_json, capsys):
        assert main([h2_json, "--forces"]) == 0
        kind, geometry, properties = recorder.instances[0].calls[0]
        assert kind == "calculate" and properties == ("energy", "forces")
        report = json.loads(capsys.readouterr().out)
        assert report["forces_ev_per_angstrom"] == [[0.0] * 3] * 2

    def test_without_forces_the_report_has_none(self, recorder, h2_json, capsys):
        assert main([h2_json]) == 0
        assert "forces_ev_per_angstrom" not in json.loads(capsys.readouterr().out)


class TestGeometryInput:
    def test_a_json_geometry_is_read_as_geometry_keywords(self, recorder,
                                                          h2_json):
        assert main([h2_json]) == 0
        kind, geometry = recorder.instances[0].calls[0]
        assert isinstance(geometry, Geometry) and geometry.numbers == (1, 1)
        assert np.allclose(geometry.positions, H2["positions"])

    def test_another_format_goes_through_ase(self, recorder, tmp_path):
        ase = pytest.importorskip("ase")
        from ase.io import write

        path = tmp_path / "h2.extxyz"
        write(path, ase.Atoms("H2", positions=H2["positions"], cell=[5] * 3))
        assert main([str(path)]) == 0
        geometry = recorder.instances[0].calls[0][1]
        assert list(geometry.get_chemical_symbols()) == ["H", "H"]

    def test_without_ase_only_json_is_accepted(self, recorder, tmp_path,
                                               monkeypatch, capsys):
        monkeypatch.setitem(__import__("sys").modules, "ase", None)
        monkeypatch.setitem(__import__("sys").modules, "ase.io", None)
        with pytest.raises(SystemExit) as raised:
            main([str(tmp_path / "h2.xyz")])
        assert raised.value.code == 2
        assert "needs the ase extra" in capsys.readouterr().err

    def test_a_json_that_is_not_a_geometry_is_refused(self, recorder, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"numbers": [1]}))
        with pytest.raises(TypeError):
            main([str(path)])


class TestRefusals:
    def test_no_geometry_and_no_cached_problem_is_a_usage_error(self, recorder,
                                                                capsys):
        with pytest.raises(SystemExit) as raised:
            main([])
        assert raised.value.code == 2
        assert "provide geometry or a cached problem" in capsys.readouterr().err

    @pytest.mark.parametrize("argv", [["--method", "ccsd"], ["--xc", "nope"],
                                      ["--parallelization", "threads=many"],
                                      ["--parallelization", "threads"],
                                      ["--parallelization", "kpts=2,kpts=3"],
                                      ["--threads", "2"],
                                      ["--precision", "single"],
                                      ["--precision", "double"],
                                      ["--precision", "Float32"]])
    def test_an_unknown_choice_is_refused_before_any_work(self, recorder, argv,
                                                          h2_json, capsys):
        with pytest.raises(SystemExit) as raised:
            main([h2_json, *argv])
        assert raised.value.code == 2
        assert not recorder.instances

    def test_the_version_is_the_package_version(self, capsys):
        with pytest.raises(SystemExit) as raised:
            main(["--version"])
        assert raised.value.code == 0
        assert __version__ in capsys.readouterr().out


class TestReport:
    def test_the_report_is_json_and_is_written_to_output(self, recorder,
                                                         h2_json, tmp_path,
                                                         capsys):
        out = tmp_path / "report.json"
        assert main([h2_json, "--method", "rhf", "--output", str(out)]) == 0
        printed = json.loads(capsys.readouterr().out)
        assert printed == {"energy_ev": -1.0, "converged": True,
                           "method": "rhf"}
        assert json.loads(out.read_text()) == printed


class TestHelp:
    def test_the_help_states_what_float32_computes_and_what_stays_float64(self, capsys):
        with pytest.raises(SystemExit) as raised:
            main(["--help"])
        assert raised.value.code == 0
        text = " ".join(capsys.readouterr().out.split())
        assert "--precision {float64,float32}" in text
        assert "complex64" in text and "stay float64" in text
        precision_help = text.rsplit("--precision {float64,float32}", 1)[1].split("--parallelization")[0]
        assert "%" not in precision_help
        # The Poisson solves and the Cholesky factors run in float32; the small matrices and
        # the SCF iteration stay float64.
        computed, kept = precision_help.split(";", 1)
        assert "Cholesky" in computed and "Poisson" in computed
        assert "Cholesky" not in kept and "Poisson" not in kept
        assert "small matrices" in kept and "SCF" in kept


def _h2_at(distance):
    half = distance / 2
    return {**H2, "positions": [[2.5, 2.5, 2.5 - half], [2.5, 2.5, 2.5 + half]]}


def _write_farm(folder, geometries, defaults=None, extra=None):
    """A manifest of one task per geometry (a distance, or the text of a file), in ``folder``."""
    tasks = []
    for index, geometry in enumerate(geometries):
        path = folder / f"g{index}.json"
        path.write_text(geometry if isinstance(geometry, str) else json.dumps(_h2_at(geometry)))
        tasks.append({"geometry": path.name, "name": f"d{index}", **(extra or {})})
    manifest = folder / "scan.json"
    manifest.write_text(json.dumps({
        "defaults": {"method": "rhf", "grid_spacing": 0.5, "memory_mb": 1024, **(defaults or {})},
        "tasks": tasks}))
    return manifest


def _cores():
    from mandacaru import _native

    return _native.worker_threads(1)


class TestTaskFarm:
    """``mandacaru farm``: independent calculations, one process and one folder each."""

    def test_a_farm_gathers_its_tasks_in_input_order_with_one_log_each(self, tmp_path, capsys):
        if _cores() < 2:
            pytest.skip("two workers need two cores")
        manifest = _write_farm(tmp_path, [0.9, 0.74, 0.6])
        out = tmp_path / "out"
        assert main(["farm", str(manifest), "--out", str(out), "--workers", "2",
                     "--threads", "1"]) == 0
        table = capsys.readouterr().out
        summary = json.loads((out / "summary.json").read_text())
        tasks = summary["tasks"]
        assert [task["index"] for task in tasks] == [0, 1, 2] and summary["failed"] == 0
        assert [task["name"] for task in tasks] == ["d0", "d1", "d2"]
        assert [table.index(name) for name in ("d0", "d1", "d2")] == sorted(
            table.index(name) for name in ("d0", "d1", "d2"))
        for task in tasks:
            folder = Path(task["folder"])
            assert folder.parent == out and (folder / "run.log").stat().st_size > 0
            assert json.loads((folder / "report.json").read_text())["converged"] is True
            assert json.loads((folder / "status.json").read_text())["exit_code"] == 0
        energies = [task["energy_ev"] for task in tasks]
        assert len(set(energies)) == 3
        # A task's number is the number of the same command run alone.
        main([str(tmp_path / "g1.json"), *QUICK])
        alone = json.loads(capsys.readouterr().out)["energy_ev"]
        assert energies[1] == pytest.approx(alone, abs=1e-8)

    def test_a_failing_task_is_reported_and_the_others_finish(self, tmp_path, capsys):
        if _cores() < 2:
            pytest.skip("two workers need two cores")
        manifest = _write_farm(tmp_path, [0.74, "{ not a geometry", 0.8])
        out = tmp_path / "out"
        assert main(["farm", str(manifest), "--out", str(out), "--workers", "2",
                     "--threads", "1"]) == 1
        tasks = json.loads((out / "summary.json").read_text())["tasks"]
        assert [task["status"] for task in tasks] == ["ok", "failed", "ok"]
        assert tasks[1]["exit_code"] == 1 and tasks[1]["energy_ev"] is None
        assert tasks[0]["energy_ev"] is not None and tasks[2]["energy_ev"] is not None
        assert "Traceback" in Path(tasks[1]["stderr_log"]).read_text()
        text = capsys.readouterr().out
        assert "task 1 (d1) failed with exit code 1" in text
        assert tasks[1]["stderr_log"] in text and "2 of 3 tasks finished" in text

    def test_array_elements_and_the_gather_make_the_same_summary(self, tmp_path, capsys):
        manifest = _write_farm(tmp_path, [0.74, 0.8])
        out = tmp_path / "out"
        common = ["farm", str(manifest), "--out", str(out)]
        assert main([*common, "--task", "1", "--threads", "1"]) == 0
        assert main([*common, "--gather"]) == 1
        text = capsys.readouterr().out
        assert "task 0 (d0) has no result" in text and "1 of 2 tasks finished" in text
        assert main([*common, "--task", "0", "--threads", "1"]) == 0
        assert main([*common, "--gather"]) == 0
        tasks = json.loads((out / "summary.json").read_text())["tasks"]
        assert [(task["index"], task["status"]) for task in tasks] == [(0, "ok"), (1, "ok")]
        with pytest.raises(SystemExit) as raised:
            main([*common, "--task", "2"])
        assert raised.value.code == 2
        assert "outside the 2 tasks" in capsys.readouterr().err

    def test_the_gather_reads_folders_whatever_order_they_finished_in(self, tmp_path):
        from mandacaru import farm, farm_summary

        tasks = farm.load_manifest(_write_farm(tmp_path, [0.7, 0.8, 0.9]))
        out = tmp_path / "out"
        for task in reversed(tasks):
            folder = out / task.folder
            folder.mkdir(parents=True)
            (folder / "status.json").write_text(json.dumps({"exit_code": 0, "seconds": 1.0}))
            (folder / "report.json").write_text(json.dumps(
                {"energy_ev": -float(task.index), "converged": True, "method": "rhf"}))
        text, entries = farm_summary.gather(tasks, out)
        assert [entry["index"] for entry in entries] == [0, 1, 2]
        assert [entry["energy_ev"] for entry in entries] == [-0.0, -1.0, -2.0]
        assert text.index("d0") < text.index("d1") < text.index("d2")

    def test_the_core_split_never_exceeds_the_cores(self, tmp_path):
        from mandacaru import farm

        cores = _cores()
        tasks = farm.load_manifest(_write_farm(tmp_path, [0.74] * 4))
        for workers in range(1, cores + 1):
            layout = farm.plan_layout(tasks, tmp_path, workers, node_memory_mb=1 << 20)
            assert layout.threads >= 1 and layout.workers * layout.threads <= cores
        with pytest.raises(farm.FarmError, match=f"exceeds the {cores} cores"):
            farm.plan_layout(tasks, tmp_path, cores + 1, node_memory_mb=1 << 20)
        if cores >= 2:
            with pytest.raises(farm.FarmError, match="exceed the .* cores"):
                farm.plan_layout(tasks, tmp_path, 2, threads=cores, node_memory_mb=1 << 20)
            wide = farm.load_manifest(_write_farm(tmp_path, [0.74] * cores, extra={
                "parallelization": "threads=2"}))
            with pytest.raises(farm.FarmError, match="asks for 2 processors"):
                farm.plan_layout(wide, tmp_path, cores, node_memory_mb=1 << 20)

    def test_a_task_without_memory_gets_an_equal_share_of_the_node(self, tmp_path):
        from mandacaru import farm

        manifest = _write_farm(tmp_path, [0.74, 0.8])
        document = json.loads(manifest.read_text())
        del document["defaults"]["memory_mb"]
        manifest.write_text(json.dumps(document))
        if _cores() < 2:
            pytest.skip("two workers need two cores")
        layout = farm.plan_layout(farm.load_manifest(manifest), tmp_path, 2, node_memory_mb=4096)
        assert layout.memory_mb == 2048

    def test_workers_whose_memory_does_not_fit_are_refused_before_any_launch(self, tmp_path, capsys):
        if _cores() < 2:
            pytest.skip("two workers need two cores")
        manifest = _write_farm(tmp_path, [0.74, 0.8, 0.9])
        out = tmp_path / "out"
        with pytest.raises(SystemExit) as raised:
            main(["farm", str(manifest), "--out", str(out), "--workers", "2",
                  "--node-memory-mb", "1500"])
        assert raised.value.code == 2
        assert "2 concurrent tasks need up to 2048 MiB" in capsys.readouterr().err
        assert not out.exists()

    @pytest.mark.parametrize("document, message", [
        ({"tasks": [{"geometry": "a.json", "colour": "red"}]}, "unknown key 'colour'"),
        ({"tasks": [{"geometry": "a.json", "method": "ccsd"}]}, "task 0 (a)"),
        ({"tasks": [{"geometry": "a.json", "forces": "yes"}]}, "forces must be true or false"),
        ({"tasks": [{"method": "rhf"}]}, "provide geometry or a cached problem"),
        ({"tasks": []}, "non-empty 'tasks' list"),
        ({"jobs": []}, "'defaults' table and a 'tasks' list"),
    ])
    def test_a_manifest_that_cannot_run_is_refused_by_name(self, tmp_path, capsys, document,
                                                           message):
        manifest = tmp_path / "bad.json"
        manifest.write_text(json.dumps(document))
        with pytest.raises(SystemExit) as raised:
            main(["farm", str(manifest), "--out", str(tmp_path / "out")])
        assert raised.value.code == 2
        assert message in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize("method", ["vasqa", "valsqa", "subspace-vasqa", "subspace-valsqa"])
    @pytest.mark.parametrize("where", ["defaults", "task", "scan"])
    def test_an_architecture_search_is_refused_by_name_before_anything_starts(
            self, tmp_path, capsys, monkeypatch, method, where):
        store = tmp_path / "store"
        monkeypatch.setenv("MANDACARU_PROPOSAL_DATA", str(store))
        if where == "defaults":
            manifest = _write_farm(tmp_path, [0.74, 0.8], defaults={"method": method})
        elif where == "task":
            manifest = _write_farm(tmp_path, [0.74])
            document = json.loads(manifest.read_text())
            document["tasks"].append({"geometry": "g0.json", "name": "chain", "method": method})
            manifest.write_text(json.dumps(document))
        else:
            manifest = _write_scan(tmp_path, {"kind": "bond", "atoms": [0, 1], "values": [0.74]},
                                   defaults={"method": method})
        with pytest.raises(SystemExit) as raised:
            main(["farm", str(manifest), "--out", str(tmp_path / "out")])
        assert raised.value.code == 2
        error = capsys.readouterr().err
        assert f"method {method!r} is an architecture search" in error
        assert ("task 1: " if where == "task" else "defaults: ") in error  # a scan's are defaults
        assert "MANDACARU_PROPOSAL_DATA" in error and "no seed or replica option" in error
        assert not (tmp_path / "out").exists() and not store.exists()

    @pytest.mark.parametrize("mode", [["--task", "0"], ["--gather"]])
    def test_an_architecture_search_is_refused_by_an_array_element_and_the_gather_too(
            self, tmp_path, capsys, mode):
        manifest = _write_farm(tmp_path, [0.74], defaults={"method": "vasqa"})
        with pytest.raises(SystemExit) as raised:
            main(["farm", str(manifest), "--out", str(tmp_path / "out"), *mode])
        assert raised.value.code == 2
        assert "method 'vasqa' is an architecture search" in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    def test_a_toml_manifest_is_read_like_a_json_one(self, tmp_path):
        from mandacaru import farm

        manifest = tmp_path / "scan.toml"
        manifest.write_text(
            '[defaults]\nmethod = "rhf"\ngrid-spacing = 0.5\n\n'
            '[[tasks]]\ngeometry = "a.json"\n\n'
            '[[tasks]]\ngeometry = "b.json"\nname = "far apart"\nforces = true\n')
        tasks = farm.load_manifest(manifest)
        assert [task.name for task in tasks] == ["a", "far apart"]
        assert tasks[1].options == {"method": "rhf", "grid_spacing": 0.5,
                                    "geometry": "b.json", "forces": True}
        assert tasks[1].folder == "0001-far_apart"


WATER = {"numbers": [8, 1, 1],
         "positions": [[5.0, 5.0, 5.1173], [5.0, 5.7572, 4.5308], [5.0, 4.2428, 4.5308]],
         "cell": [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]]}
DIAMOND = {"numbers": [14, 14],
           "positions": [[0.0, 0.0, 0.0], [1.35, 1.35, 1.35]],
           "cell": [[0.0, 2.7, 2.7], [2.7, 0.0, 2.7], [2.7, 2.7, 0.0]],
           "pbc": [True, True, True]}


def _write_scan(folder, scan, base=None, defaults=None, name="scan.json"):
    """A manifest with one ``scan`` table over the geometry ``base`` (default H2 at 0.74)."""
    (folder / "base.json").write_text(json.dumps(base or _h2_at(0.74)))
    manifest = folder / name
    manifest.write_text(json.dumps({
        "defaults": {"method": "rhf", "grid_spacing": 0.5, "memory_mb": 1024, **(defaults or {})},
        "scan": {"geometry": "base.json", **scan}}))
    return manifest


def _bond(positions, i=0, j=1):
    return float(np.linalg.norm(np.array(positions[j]) - np.array(positions[i])))


class TestFarmScan:
    """A ``scan`` table in a farm manifest: one task per point, the geometry made natively."""

    def test_a_bond_scan_is_one_task_per_distance_and_moves_only_the_second_atom(self, tmp_path):
        from mandacaru import farm

        manifest = _write_scan(tmp_path, {"kind": "bond", "atoms": [0, 1],
                                          "values": [0.6, 0.74, 0.9]})
        before = sorted(path.name for path in tmp_path.iterdir())
        tasks = farm.load_manifest(manifest)
        assert sorted(path.name for path in tmp_path.iterdir()) == before  # nothing is written
        assert [task.name for task in tasks] == ["distance_0.6", "distance_0.74", "distance_0.9"]
        assert [task.folder for task in tasks][1] == "0001-distance_0.74"
        for task, distance in zip(tasks, (0.6, 0.74, 0.9)):
            positions = task.point.geometry["positions"]
            assert task.point.value == distance and task.point.quantity == "distance"
            assert _bond(positions) == pytest.approx(distance, abs=1e-12)
            assert positions[0] == _h2_at(0.74)["positions"][0]
            assert task.point.geometry["numbers"] == [1, 1]
            assert task.options["method"] == "rhf" and task.options["geometry"] == "base.json"

    def test_a_range_gives_both_ends_and_a_toml_manifest_reads_the_same(self, tmp_path):
        from mandacaru import farm

        manifest = tmp_path / "scan.toml"
        (tmp_path / "base.json").write_text(json.dumps(_h2_at(0.74)))
        manifest.write_text(
            '[defaults]\nmethod = "rhf"\n\n'
            '[scan]\nkind = "bond"\ngeometry = "base.json"\natoms = [0, 1]\n'
            'start = 0.6\nstop = 1.0\ncount = 5\n')
        tasks = farm.load_manifest(manifest)
        values = [task.point.value for task in tasks]
        assert len(values) == 5 and values[0] == 0.6 and values[-1] == 1.0
        assert values == sorted(values)
        assert [_bond(task.point.geometry["positions"]) for task in tasks] == pytest.approx(
            values, abs=1e-12)

    def test_a_moving_group_translates_with_the_second_atom(self, tmp_path):
        from mandacaru import farm

        manifest = _write_scan(tmp_path, {"kind": "bond", "atoms": [0, 1], "move": [1, 2],
                                          "values": [0.8, 1.4]}, base=WATER)
        for task, distance in zip(farm.load_manifest(manifest), (0.8, 1.4)):
            moved, original = task.point.geometry["positions"], WATER["positions"]
            assert _bond(moved) == pytest.approx(distance, abs=1e-12)
            assert moved[0] == original[0]
            assert _bond(moved, 1, 2) == pytest.approx(_bond(original, 1, 2), abs=1e-12)

    def test_an_equation_of_state_scan_scales_the_cell_and_the_atoms(self, tmp_path):
        from mandacaru import farm

        scales = [0.96, 1.0, 1.04]
        manifest = _write_scan(tmp_path, {"kind": "eos", "values": scales}, base=DIAMOND)
        tasks = farm.load_manifest(manifest)
        volume = abs(np.linalg.det(np.array(DIAMOND["cell"])))
        for task, scale in zip(tasks, scales):
            geometry = task.point.geometry
            assert task.point.quantity == "scale" and task.name == f"scale_{scale:g}"
            assert abs(np.linalg.det(np.array(geometry["cell"]))) == pytest.approx(
                scale**3 * volume, rel=1e-12)
            assert np.array(geometry["positions"]) == pytest.approx(
                scale * np.array(DIAMOND["positions"]), abs=1e-14)
            assert geometry["pbc"] == [True, True, True]
        assert tasks[1].point.geometry["cell"] == DIAMOND["cell"]

    @pytest.mark.parametrize("scan, defaults, message", [
        ({"kind": "bond", "values": [1.0]}, {}, "needs atoms"),
        ({"kind": "bond", "atoms": [0, 5], "values": [1.0]}, {}, "not an atom"),
        ({"kind": "bond", "atoms": [0, 1], "move": [0], "values": [1.0]}, {}, "fixed end"),
        ({"kind": "bond", "atoms": [0, 1], "values": [0.0]}, {}, "positive"),
        ({"kind": "bond", "atoms": [0, 1], "values": []}, {}, "no distance"),
        ({"kind": "bond", "atoms": [0, 1], "values": [1.0], "start": 1.0}, {}, "either values"),
        ({"kind": "bond", "atoms": [0, 1], "start": 1.0, "stop": 2.0}, {}, "missing count"),
        ({"kind": "bond", "atoms": [0, 1], "start": 1.0, "stop": 2.0, "count": 1}, {},
         "between 2 and"),
        ({"kind": "eos", "atoms": [0, 1], "values": [1.0]}, {}, "does not belong to a eos scan"),
        ({"kind": "eos", "values": [-1.0]}, {}, "positive"),
        ({"kind": "eos", "values": "12"}, {}, "values must be a list"),
        ({"kind": "angle", "values": [1.0]}, {}, "kind must be one of"),
        ({"kind": "displacements"}, {}, "needs step"),
        ({"kind": "displacements", "step": "0.01"}, {}, "needs step"),
        ({"kind": "displacements", "step": True}, {}, "needs step"),
        ({"kind": "displacements", "step": 0.0}, {}, "step must be finite and positive"),
        ({"kind": "displacements", "step": -0.01}, {}, "step must be finite and positive"),
        ({"kind": "displacements", "step": 0.01, "values": [0.01]}, {},
         "does not belong to a displacements scan"),
        ({"kind": "displacements", "step": 0.01, "atoms": [0, 1]}, {},
         "does not belong to a displacements scan"),
        ({"kind": "bond", "atoms": [0, 1], "step": 0.01}, {}, "does not belong to a bond scan"),
        ({"kind": "eos", "geometry": "base.xyz", "values": [1.0]}, {}, "a .json geometry"),
        ({"kind": "eos", "geometry": "absent.json", "values": [1.0]}, {}, "cannot read"),
        ({"kind": "eos", "values": [1.0]}, {"geometry": "other.json"}, "makes a geometry"),
        ({"kind": "eos", "values": [1.0]}, {"load_hamiltonian": "h.json"}, "makes a geometry"),
    ])
    def test_a_scan_that_cannot_run_is_refused_by_name_before_anything_starts(
            self, tmp_path, capsys, scan, defaults, message):
        manifest = _write_scan(tmp_path, scan, defaults=defaults)
        with pytest.raises(SystemExit) as raised:
            main(["farm", str(manifest), "--out", str(tmp_path / "out")])
        assert raised.value.code == 2
        assert message in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    def test_tasks_and_a_scan_in_one_manifest_are_refused(self, tmp_path, capsys):
        manifest = _write_scan(tmp_path, {"kind": "eos", "values": [1.0]})
        document = json.loads(manifest.read_text())
        document["tasks"] = [{"geometry": "base.json"}]
        manifest.write_text(json.dumps(document))
        with pytest.raises(SystemExit):
            main(["farm", str(manifest)])
        assert "'tasks' or a 'scan', not both" in capsys.readouterr().err

    def test_the_gather_is_one_table_in_scan_order_and_a_failed_point_is_a_row(self, tmp_path):
        from mandacaru import farm, farm_summary

        manifest = _write_scan(tmp_path, {"kind": "bond", "atoms": [0, 1],
                                          "values": [0.9, 0.6, 0.74, 1.1]})
        tasks = farm.load_manifest(manifest)
        out = tmp_path / "out"
        outcomes = {0: (0, -30.5), 1: (1, None), 3: (0, -29.25)}  # task 2 never ran
        for task in reversed(tasks):
            if task.index not in outcomes:
                continue
            code, energy = outcomes[task.index]
            folder = out / task.folder
            folder.mkdir(parents=True)
            (folder / "status.json").write_text(json.dumps({"exit_code": code, "seconds": 3.0}))
            if energy is not None:
                (folder / "report.json").write_text(json.dumps(
                    {"energy_ev": energy, "converged": True, "method": "rhf"}))
        farm_summary.gather(tasks, out)
        lines = (out / "scan.csv").read_text().splitlines()
        assert lines[0] == "index,distance,energy_ev,converged,status,exit_code,run_log"
        rows = [line.split(",") for line in lines[1:]]
        assert [row[0] for row in rows] == ["0", "1", "2", "3"]
        assert [float(row[1]) for row in rows] == [0.9, 0.6, 0.74, 1.1]  # the scan's order
        assert rows[0][2:6] == ["-30.5", "true", "ok", "0"]
        assert rows[1][2:6] == ["", "", "failed", "1"]  # the exit code stays, the energy is blank
        assert rows[2][2:6] == ["", "", "missing", ""]
        assert rows[3][2:6] == ["-29.25", "true", "ok", "0"]
        assert rows[1][6] == "0001-distance_0.6/run.log"  # relative to the farm's folder

    def test_a_scan_farm_runs_each_point_on_its_geometry_whatever_the_worker_count(
            self, tmp_path, capsys):
        cores = _cores()
        if cores < 3:
            pytest.skip("three workers need three cores")
        distances = [0.74, 1.3, 2.4]
        manifest = _write_scan(tmp_path, {"kind": "bond", "atoms": [0, 1], "values": distances},
                               defaults={"basis": "PAW-LCAO"})
        tables = []
        for workers in (1, 3):
            out = tmp_path / f"out{workers}"
            assert main(["farm", str(manifest), "--out", str(out), "--workers", str(workers)]) == 0
            tables.append((out / "scan.csv").read_bytes())
            capsys.readouterr()
        assert tables[0] == tables[1]  # the same bits, the same order, at 1 and 3 workers
        rows = [line.split(",") for line in tables[0].decode().splitlines()[1:]]
        assert [row[1] for row in rows] == [repr(d) for d in distances]
        energies = [float(row[2]) for row in rows]
        assert energies == sorted(energies) and len(set(energies)) == 3  # a stretched H2 is higher
        out = tmp_path / "out1"
        for task, distance in zip(json.loads((out / "summary.json").read_text())["tasks"],
                                  distances):
            geometry = json.loads((Path(task["folder"]) / "geometry.json").read_text())
            assert _bond(geometry["positions"]) == pytest.approx(distance, abs=1e-12)

    def test_an_equation_of_state_scan_runs_each_scale_on_its_own_cell(self, tmp_path, capsys):
        scales = [0.9, 1.0, 1.1]
        manifest = _write_scan(tmp_path, {"kind": "eos", "values": scales})
        out = tmp_path / "out"
        assert main(["farm", str(manifest), "--out", str(out), "--threads", "1"]) == 0
        capsys.readouterr()
        rows = [line.split(",") for line in (out / "scan.csv").read_text().splitlines()]
        assert rows[0][1] == "scale" and [row[1] for row in rows[1:]] == [repr(s) for s in scales]
        assert [row[4] for row in rows[1:]] == ["ok"] * 3
        tasks = json.loads((out / "summary.json").read_text())["tasks"]
        for task, scale in zip(tasks, scales):
            cell = json.loads((Path(task["folder"]) / "geometry.json").read_text())["cell"]
            assert cell[2][2] == pytest.approx(5.0 * scale, abs=1e-12)

    def test_an_array_element_runs_one_point_and_the_gather_reports_the_others_missing(
            self, tmp_path, capsys):
        manifest = _write_scan(tmp_path, {"kind": "bond", "atoms": [0, 1], "values": [0.74, 1.0]})
        out = tmp_path / "out"
        assert main(["farm", str(manifest), "--out", str(out), "--task", "1", "--threads", "1"]) == 0
        assert main(["farm", str(manifest), "--out", str(out), "--gather"]) == 1
        capsys.readouterr()
        rows = [line.split(",") for line in (out / "scan.csv").read_text().splitlines()[1:]]
        assert [row[4] for row in rows] == ["missing", "ok"] and rows[1][1] == "1.0"

    def test_a_quantum_method_scans_a_dissociation_through_the_task_options(self, tmp_path, capsys):
        manifest = _write_scan(tmp_path, {"kind": "bond", "atoms": [0, 1],
                                          "values": [0.74, 1.0, 2.0]},
                               defaults={"method": "adapt-vqe", "grid_spacing": 0.35,
                                         "basis": "PAW-LCAO"})
        out = tmp_path / "out"
        assert main(["farm", str(manifest), "--out", str(out), "--threads", "1"]) == 0
        capsys.readouterr()
        tasks = json.loads((out / "summary.json").read_text())["tasks"]
        assert [task["method"] for task in tasks] == ["adapt-vqe"] * 3
        assert [task["converged"] for task in tasks] == [True] * 3
        # The curve of this model (PAW-LCAO, default DZP) on this grid: its minimum lies near the
        # equilibrium bond, 0.74 angstrom, so the energy rises as the bond is stretched to 1.0 and
        # to 2.0. (An all-electron basis on a grid this coarse would not do: the nuclear cusp is
        # unresolved and the energy depends on where a nucleus falls on the grid.)
        energies = [task["energy_ev"] for task in tasks]
        assert energies[0] < energies[1] < energies[2]
        rows = [line.split(",") for line in (out / "scan.csv").read_text().splitlines()[1:]]
        assert [row[1] for row in rows] == ["0.74", "1.0", "2.0"]
        assert [row[4] for row in rows] == ["ok"] * 3

    def test_a_displacements_scan_is_six_runs_per_atom_in_a_fixed_order_with_forces(self, tmp_path):
        from mandacaru import farm

        manifest = _write_scan(tmp_path, {"kind": "displacements", "step": 0.05},
                               defaults={"forces": False})
        tasks = farm.load_manifest(manifest)
        assert len(tasks) == 12 and tasks[7].folder == "0007-atom1_x_minus"
        assert [task.name for task in tasks[:6]] == [
            "atom0_x_plus", "atom0_x_minus", "atom0_y_plus", "atom0_y_minus",
            "atom0_z_plus", "atom0_z_minus"]
        for n, task in enumerate(tasks):
            atom, axis, sign = n // 6, n % 6 // 2, 1 if n % 2 == 0 else -1
            expected = [list(row) for row in _h2_at(0.74)["positions"]]
            expected[atom][axis] += sign * 0.05
            assert task.point.geometry["positions"] == expected
            assert task.point.moved == (atom, axis, sign) and task.point.value == 0.05
            assert task.options["forces"] is True  # the scan's runs carry forces whatever the defaults

    def test_a_displacements_farm_tabulates_the_forces_in_the_scan_order(self, tmp_path, capsys):
        # Twelve runs: a minimal Gaussian basis is enough for the signs checked below (a manifest
        # takes the basis by name).
        manifest = _write_scan(tmp_path, {"kind": "displacements", "step": 0.3},
                               defaults={"basis": "STO-3G"})
        out = tmp_path / "out"
        assert main(["farm", str(manifest), "--out", str(out), "--threads", "1"]) == 0
        capsys.readouterr()
        lines = (out / "displacements.csv").read_text().splitlines()
        assert lines[0].split(",") == (
            ["index", "atom", "axis", "sign", "step", "energy_ev", "converged", "status",
             "exit_code", "run_log"] + [f"force_{a}_{x}" for a in (0, 1) for x in "xyz"])
        rows = [line.split(",") for line in lines[1:]]
        assert [row[1:4] for row in rows] == [[str(a), x, s] for a in (0, 1) for x in "xyz"
                                              for s in ("1", "-1")]
        assert {row[7] for row in rows} == {"ok"} and {row[4] for row in rows} == {"0.3"}
        forces = {tuple(row[1:4]): np.array(row[10:], dtype=float).reshape(2, 3) for row in rows}
        # Wherever the minimum is: a bond compressed to 0.44 Angstrom pushes atom 1 out along z,
        # the force along z falls as the bond lengthens, and the sideways force of atom 1 flips
        # with the sign of its x displacement.
        assert forces[("1", "z", "-1")][1][2] > 0
        assert forces[("1", "z", "1")][1][2] < forces[("1", "z", "-1")][1][2]
        assert forces[("1", "x", "1")][1][0] * forces[("1", "x", "-1")][1][0] < 0
        # The table holds the forces of each run's own report, to the last digit.
        tasks = json.loads((out / "summary.json").read_text())["tasks"]
        report = json.loads((Path(tasks[4]["folder"]) / "report.json").read_text())
        assert rows[4][10:] == [repr(v) for row in report["forces_ev_per_angstrom"] for v in row]
        assert tasks[4]["forces_ev_per_angstrom"] == report["forces_ev_per_angstrom"]

    def test_the_displacement_table_leaves_a_failed_or_missing_run_blank(self, tmp_path):
        from mandacaru import farm, farm_summary

        tasks = farm.load_manifest(_write_scan(tmp_path, {"kind": "displacements", "step": 0.05}))
        out = tmp_path / "out"
        forces = [[0.5, -0.25, 1e-17], [-0.5, 0.25, 0.0]]
        for task, code in ((tasks[0], 0), (tasks[1], 1)):  # task 2 and the rest never ran
            folder = out / task.folder
            folder.mkdir(parents=True)
            (folder / "status.json").write_text(json.dumps({"exit_code": code, "seconds": 1.0}))
            if code == 0:
                (folder / "report.json").write_text(json.dumps(
                    {"energy_ev": -30.5, "converged": True, "method": "rhf",
                     "forces_ev_per_angstrom": forces}))
        farm_summary.gather(tasks, out)
        rows = [line.split(",") for line in (out / "displacements.csv").read_text().splitlines()]
        assert len(rows) == 13 and not (out / "scan.csv").exists()
        assert rows[1][:10] == ["0", "0", "x", "1", "0.05", "-30.5", "true", "ok", "0",
                                "0000-atom0_x_plus/run.log"]
        assert rows[1][10:] == ["0.5", "-0.25", "1e-17", "-0.5", "0.25", "0.0"]
        assert rows[2][7:10] == ["failed", "1", "0001-atom0_x_minus/run.log"]
        assert rows[2][10:] == [""] * 6 and rows[3][7] == "missing" and rows[3][10:] == [""] * 6


class TestAgainstTheEntryPoint:
    """No stand-in here: the CLI must report what ``Mandacaru`` computes."""

    def _direct(self, **extra):
        options = dict(method="rhf", grid_spacing=0.5,
                       parallelization={"threads": 1}, **extra)
        return Mandacaru(**options)

    def test_the_energy_is_the_calculators(self, h2_json, capsys):
        assert main([h2_json, *QUICK]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["converged"] is True and report["method"] == "rhf"
        geometry = Geometry(**H2)
        with self._direct() as calc:
            expected = calc.run(geometry).in_units("eV")
        assert report["energy_ev"] == pytest.approx(expected, abs=1e-8)

    def test_the_forces_are_the_calculators_and_balance(self, h2_json, capsys):
        assert main([h2_json, *QUICK, "--forces"]) == 0
        report = json.loads(capsys.readouterr().out)
        forces = np.array(report["forces_ev_per_angstrom"])
        assert forces.shape == (2, 3)
        # Two identical atoms on the z axis: equal and opposite, none sideways.
        assert np.allclose(forces[0], -forces[1], atol=1e-6)
        assert np.allclose(forces[:, :2], 0.0, atol=1e-6)
