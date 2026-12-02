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
        assert options["basis"] == "HAO" and options["grid_spacing"] == 0.2
        assert options["resources"] == {"memory_limit_bytes": 32768 * 1024**2}
        # Absent, the calculator's own default worker count applies.
        assert "parallelization" not in options
        assert options["load_hamiltonian"] is None
        assert options["save_hamiltonian"] is None
        assert options["load_crystal"] is None
        assert options["precision"] == "float64"

    def test_every_option_given_is_forwarded(self, recorder, h2_json):
        assert main([h2_json, "--method", "dft", "--xc", "pbe", "--basis",
                     "NAO", "--grid-spacing", "0.3", "--parallelization",
                     "kpts=2,threads=3",
                     "--memory-mb", "64", "--save-hamiltonian", "h.parquet"]) == 0
        options = recorder.instances[0].options
        assert (options["xc"], options["basis"]) == ("pbe", "NAO")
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
    def test_the_help_states_what_float32_stores_and_what_stays_float64(self, capsys):
        with pytest.raises(SystemExit) as raised:
            main(["--help"])
        assert raised.value.code == 0
        text = " ".join(capsys.readouterr().out.split())
        assert "--precision {float64,float32}" in text
        assert "complex64" in text and "stay float64" in text
        precision_help = text.rsplit("--precision {float64,float32}", 1)[1].split("--parallelization")[0]
        assert "%" not in precision_help
        # Present tense: the Poisson workspace and the Cholesky factors are
        # float64 in this build, so the help lists them on the float64 side.
        stored, kept = precision_help.split(";", 1)
        assert "Cholesky" not in stored and "Poisson" not in stored
        assert "Cholesky" in kept and "Poisson" in kept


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
        from mandacaru import farm

        tasks = farm.load_manifest(_write_farm(tmp_path, [0.7, 0.8, 0.9]))
        out = tmp_path / "out"
        for task in reversed(tasks):
            folder = out / task.folder
            folder.mkdir(parents=True)
            (folder / "status.json").write_text(json.dumps({"exit_code": 0, "seconds": 1.0}))
            (folder / "report.json").write_text(json.dumps(
                {"energy_ev": -float(task.index), "converged": True, "method": "rhf"}))
        text, entries = farm.gather(tasks, out)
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
