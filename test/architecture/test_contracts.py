"""Behavioral checks of the supported calculation boundary and ownership."""

import gc
import inspect
import json
import subprocess
import sys

import numpy as np
import pytest

from mandacaru import Geometry, Mandacaru, _native


def molecule():
    return Geometry(
        (1, 1), np.array([[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]]), np.eye(3) * 5
    )


def calculator(**options):
    return Mandacaru(
        method="dft", xc="pbe", grid_spacing=0.5, parallelization={"threads": 1}, **options
    )


def test_no_execution_selector_or_mutable_scientific_configuration():
    assert "engine" not in inspect.signature(Mandacaru).parameters
    for value in ("python", "rust"):
        with pytest.raises(TypeError):
            Mandacaru(engine=value)
    with pytest.raises(TypeError):
        Mandacaru(engine_options={})
    with calculator() as calc:
        with pytest.raises(AttributeError):
            calc.xc = "lda"
        with pytest.raises(AttributeError):
            calc.vdw = "rvv10"


def test_vdw_transforms_functional():
    assert Mandacaru(method="dft", xc="r2scan", vdw="rvv10").xc == "r2scan+rvv10"
    assert Mandacaru(method="dft", xc="R2SCAN", vdw="rVV10").xc == "r2scan+rvv10"
    assert Mandacaru(method="dft", xc="pbe", vdw="rvv10").xc == "pbe+rvv10"
    assert Mandacaru(method="dft", xc="lda", vdw=None).xc == "lda"
    with pytest.raises(ValueError, match="does not use: vdw"):
        Mandacaru(method="rhf", vdw="rvv10")
    ts_calc = Mandacaru(method="dft", xc="pbe", vdw="ts")
    assert ts_calc.xc == "pbe"
    assert ts_calc.vdw == "ts"
    ts_upper = Mandacaru(method="dft", xc="pbe", vdw="TS")
    assert ts_upper.vdw == "ts"
    with pytest.raises(ValueError, match="cannot combine vdw='ts' with an rvv10 functional"):
        Mandacaru(method="dft", xc="pbe+rvv10", vdw="ts")
    mbd_calc = Mandacaru(method="dft", xc="pbe", vdw="mbd")
    assert mbd_calc.xc == "pbe"
    assert mbd_calc.vdw == "mbd"
    assert Mandacaru(method="dft", xc="pbe", vdw="MBD").vdw == "mbd"
    with pytest.raises(ValueError, match="cannot combine vdw='mbd' with an rvv10 functional"):
        Mandacaru(method="dft", xc="pbe+rvv10", vdw="mbd")
    assert Mandacaru(method="dft", xc="r2scan", vdw="mbd").vdw == "mbd"
    assert Mandacaru(method="dft", xc="r2scan", vdw="mbd", mbd_beta=0.85).vdw == "mbd"
    with pytest.raises(ValueError, match="mbd_expansion must be an integer between 2 and 6"):
        Mandacaru(method="dft", xc="pbe", vdw="mbd", mbd_expansion=7)
    with pytest.raises(ValueError, match="does not use: mbd_beta"):
        Mandacaru(method="rhf", mbd_beta=0.83)


@pytest.mark.parametrize("functional", [f for f in _native.FUNCTIONALS if f not in ("b2plyp", "pbe0-dh", "hse06-dh")])
def test_scf_retains_no_dense_hamiltonian_until_explicit_request(functional):
    # Two orbitals (one per H), so the Coulomb factors have rank at most 3. The atom-centered
    # exact exchange of a full-range hybrid is built from those factors, which the SCF keeps;
    # every other functional ends its SCF with none.
    holds_factors = functional in ("b3lyp", "pbe0")
    with Mandacaru(
        method="dft", xc=functional, basis={"name": "NAO-AE", "size": "SZ"}, parallelization={"threads": 1}
    ) as calc:
        result = calc.run(molecule())
        assert result.success
        assert not result.scf.has_model
        assert calc.integrals.has_eri == holds_factors
        assert "eri_mo" not in result.snapshot()
        assert "two_body" not in calc.integrals.snapshot()
        result.forces()
        assert not result.scf.has_model
        assert calc.integrals.has_eri == holds_factors
        before = calc.context.memory_used_bytes
        model = result.hamiltonian
        assert result.scf.has_model and calc.integrals.has_eri
        assert result.hamiltonian is model
        used = calc.context.memory_used_bytes
        assert used > before
        result.hamiltonian
        assert calc.context.memory_used_bytes == used
        snapshot = calc.integrals.snapshot()
        assert snapshot["cholesky_rank"] <= 3
        assert snapshot["cholesky_residual"] <= 1.1e-10


def test_calculator_resources_and_results_have_independent_lifetimes(tmp_path):
    options = {"method": "rhf", "grid_spacing": 0.5}
    first = Mandacaru(**options, parallelization={"threads": 1}, resources={"scratch_dir": tmp_path})
    second = Mandacaru(**options, parallelization={"threads": 2}, resources={"scratch_dir": tmp_path})
    try:
        one, two = first.resources.scratch, second.resources.scratch
        assert one != two
        result = first.run(molecule())
        energy = result.optimal_energy
        other = second.run(molecule())
        assert other.optimal_energy == pytest.approx(energy, abs=1e-10)
        assert first.context.threads == 1 and second.context.threads == 2
        first.close()
        assert not one.exists() and two.exists()
        assert result.optimal_energy == energy
        assert np.isfinite(result.forces()).all()
        with pytest.raises(RuntimeError, match="closed"):
            first.run(molecule())
        assert second.run(molecule()).success
    finally:
        first.close()
        second.close()
    assert not two.exists()


def test_geometry_and_snapshots_do_not_alias_inputs():
    positions = molecule().positions.copy()
    geometry = Geometry((1, 1), positions, np.eye(3) * 5)
    positions[:] = 0
    assert geometry.positions[0, 0] == 2.5
    with calculator() as calc:
        result = calc.run(geometry)
        snapshot = result.snapshot()
        snapshot["coefficients"][0][:] = 0
        assert np.linalg.norm(result.snapshot()["coefficients"][0]) > 1
        forces = calc.get_forces()
        forces[:] = 0
        assert np.linalg.norm(calc.get_forces()) > 1


@pytest.mark.parametrize(
    "method", ["vqe", "adapt-vqe", "subspace-vqe", "subspace-adapt-vqe"]
)
def test_native_quantum_methods_on_a_saved_hamiltonian(method, h2_hamiltonian):
    with Mandacaru(
        method=method, load_hamiltonian=h2_hamiltonian.path, parallelization={"threads": 1}
    ) as calc:
        result = calc.run()
        assert result.success
        # every method reaches the energy of the run that wrote the file
        assert result.optimal_energy == pytest.approx(h2_hamiltonian.energy_ev, abs=1e-8)
        assert np.linalg.norm(
            result.state()[0] if result.state().ndim == 2 else result.state()
        ) == pytest.approx(1.0)
        with pytest.raises(ValueError, match="mapping"):
            result.qubit_hamiltonian("parity")


def test_checkpoint_resume_uses_owned_native_snapshot(tmp_path, h2_hamiltonian):
    path = tmp_path / "state.json"
    with Mandacaru(
        method="adapt-vqe", load_hamiltonian=h2_hamiltonian.path, checkpoint=path
    ) as calc:
        initial = calc.run().energy_hartree
    assert path.exists()
    with Mandacaru(
        method="adapt-vqe", load_hamiltonian=h2_hamiltonian.path, resume=path
    ) as calc:
        assert calc.run().energy_hartree == pytest.approx(initial, abs=1e-10)


def test_native_calculation_avoids_unrelated_integration_imports_and_scratch(tmp_path):
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'scipy','jax','qiskit','braket','cirq','matplotlib','pandas','pyarrow','fastparquet'}:
            raise AssertionError('optional import: '+fullname)
sys.meta_path.insert(0,Block())
import numpy as np
from mandacaru import Mandacaru, Geometry
g=Geometry((1,1),np.array([[2.5,2.5,2.13],[2.5,2.5,2.87]]),np.eye(3)*5)
for basis in ['NAO-AE','STO-3G']:
    with Mandacaru(method='dft',xc='pbe',basis=basis,grid_spacing=.5,parallelization={'threads':1}) as c:
        r=c.run(g)
        assert r.success and not r.scf.has_model
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert not (tmp_path / ".mandacaru").exists()


def test_parquet_and_json_caches_need_no_python_parquet_package(tmp_path):
    """Hamiltonian files round-trip, and the pseudopotential I/O module
    imports, with ``pandas``, ``pyarrow`` and ``fastparquet`` unimportable."""
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pandas','pyarrow','fastparquet'}:
            raise AssertionError('retired Parquet package: '+fullname)
sys.meta_path.insert(0,Block())
from mandacaru.core import PauliSum
from mandacaru.core.serialization import load_hamiltonian, save_hamiltonian
import mandacaru.pseudopotentials.io
pauli=PauliSum({'IZ':.5,'ZI':-.25,'XX':.125j})
for extension in ('.parquet','.json'):
    path=save_hamiltonian('h'+extension,pauli,num_particles=(1,1),n_spatial_orbitals=1)
    record=load_hamiltonian(path)
    assert record.hamiltonian.terms==pauli.terms and record.num_particles==(1,1)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    with open(tmp_path / "h.parquet", "rb") as source:
        assert source.read(4) == b"PAR1"


def typed_crystal():
    """Uniform gas in two orthonormal orbitals; no PAW setup dependency."""
    n = 64
    indices = np.indices((4, 4, 4))
    psi = np.stack([np.ones(n), np.exp(2j * np.pi * indices[0].ravel() / 4)]) / np.sqrt(
        n
    )
    wave = np.stack(np.meshgrid(*[np.fft.fftfreq(4) * 2 * np.pi] * 3, indexing="ij"))
    g2 = np.sum(wave * wave, axis=0).ravel()
    kernel = np.zeros(n)
    kernel[g2 > 0] = 4 * np.pi / g2[g2 > 0]
    for axis in range(3):
        wave[axis][indices[axis] == 2] = 0
    arrays = dict(
        core=np.zeros(n),
        initial=np.full(n, 2 / n),
        initial_m=np.zeros(n),
        initial_q=np.array([], complex),
        kernel=kernel,
        xc_wave=wave.ravel(),
        phase=np.ones(n, complex),
        kerker=np.ones(n),
        ion=np.zeros(n, complex),
        psi=psi.ravel(),
        overlap=np.eye(2, dtype=complex).ravel(),
        fixed=np.diag([-0.5, 0.3]).astype(complex).ravel(),
        projections=np.array([], complex),
    )
    for key in ("blocks", "hats", "u", "uion", "linear", "qsym"):
        arrays[key] = np.array([], complex)
    metadata = dict(
        schema_version=1,
        representation="periodic-paw-snapshot",
        energy_unit="Ha",
        length_unit="bohr",
        grid=dict(shape=[4] * 3, origin=[0.0] * 3, step=np.eye(3).ravel().tolist()),
        m=2,
        p=0,
        channels=0,
        channel_labels=[],
        kpoints=[
            dict(
                k=[0.0] * 3,
                fractional=[0.0] * 3,
                weight=1.0,
                **{key: key for key in ("psi", "overlap", "fixed", "projections")},
            )
        ],
        **{
            key: key
            for key in arrays
            if key not in ("psi", "overlap", "fixed", "projections")
        },
        eion=0.0,
        ion_constant=0.0,
        constant=0.13,
        reference=0.02,
        electrons=2.0,
        spins=1,
        functional="lda",
        relativistic=False,
        permutations=[],
    )
    return json.dumps(metadata), arrays


def test_periodic_typed_transfer_owns_buffers_and_roundtrips(tmp_path):
    metadata, arrays = typed_crystal()
    ctx = _native.Context(threads=1)
    problem = ctx.periodic_problem(metadata, arrays)
    arrays["fixed"][:] = 0
    arrays["initial"][:] = 0
    solved = problem.solve(width_ha=0.06)
    expected = solved.snapshot()
    assert expected["converged"]
    path = tmp_path / "crystal.json"
    problem.save(str(path))
    loaded = ctx.load_crystal(str(path)).solve(width_ha=0.06)
    assert loaded.snapshot()["energy"] == pytest.approx(expected["energy"], abs=1e-12)
    with Mandacaru(method="dft", xc="lda", load_crystal=path) as calc:
        result = calc.run()
        assert result.periodic is not None and result.n_spatial_orbitals == 2
        assert sum(result.num_particles) == pytest.approx(2.0)
    del problem, solved, loaded
    gc.collect()
    assert ctx.memory_used_bytes == 0


def test_periodic_transfer_can_consume_arrays_and_use_requested_scratch(tmp_path):
    metadata, arrays = typed_crystal()
    scratch = tmp_path / "custom-scratch"
    ctx = _native.Context(threads=1, disk_offload_bytes=0, scratch_dir=str(scratch))
    problem = ctx.periodic_problem(metadata, arrays, consume=True)
    assert not arrays
    assert ctx.disk_archived_bytes > 0
    assert list(scratch.rglob("*"))
    assert problem.solve(width_ha=0.06).snapshot()["converged"]
    del problem, ctx
    gc.collect()
    assert not list(scratch.iterdir())


def test_periodic_compensation_rejects_invalid_tables():
    ctx = _native.Context(threads=1)
    args = (np.eye(3).tolist(), [[0., 0., 0.]], [1.], [1.], [(0, 0, 0)])
    with pytest.raises(ValueError, match="missing compensation shape table"):
        ctx.periodic_compensation_couplings(*args, [], 1., 2.)
    with pytest.raises(ValueError, match="invalid compensation shape table"):
        ctx.periodic_compensation_couplings(*args, [(1., 0, np.array([0., 2., 1.]), np.ones(3))], 1., 2.)
    assert ctx.memory_used_bytes == 0
    limited = _native.Context(threads=1, memory_limit_bytes=16)
    with pytest.raises(MemoryError):
        limited.periodic_compensation_couplings(*args, [(1., 0, np.array([0., 2.]), np.ones(2))], 1., 2.)
    assert limited.memory_used_bytes == 0


@pytest.mark.parametrize(
    "defect", ["dtype", "nan", "size", "missing", "extra", "stride"]
)
def test_periodic_array_validation_releases_all_allocations(defect):
    metadata, arrays = typed_crystal()
    if defect == "dtype":
        arrays["initial"] = arrays["initial"].astype(np.float32)
    if defect == "nan":
        arrays["initial"][0] = np.nan
    if defect == "size":
        arrays["initial"] = arrays["initial"][:-1]
    if defect == "missing":
        del arrays["initial"]
    if defect == "extra":
        arrays["unused"] = np.zeros(4)
    if defect == "stride":
        arrays["initial"] = np.zeros(128)[::2]
    ctx = _native.Context(threads=1)
    with pytest.raises(ValueError):
        ctx.periodic_problem(metadata, arrays)
    assert ctx.memory_used_bytes == 0


def test_periodic_transfer_honors_native_memory_budget():
    metadata, arrays = typed_crystal()
    ctx = _native.Context(memory_limit_bytes=32)
    with pytest.raises(MemoryError):
        ctx.periodic_problem(metadata, arrays)
    assert ctx.memory_used_bytes == 0


class TestParallelization:
    """``parallelization`` is the one home of the processor layout: its validation, the refusal
    of the processor count in ``resources``, and the levels a calculation does not have."""

    def test_the_layout_reaches_the_native_context(self):
        calc = Mandacaru(method="dft", parallelization={"kpts": 2, "threads": 3})
        assert calc.context.parallelization == {"kpts": 2, "bands": 1, "threads": 3}
        assert calc.context.workers == 6
        assert "threads" not in calc.options

    def test_omitted_the_context_takes_the_default_worker_count(self):
        calc = Mandacaru(method="rhf")
        assert calc.context.parallelization == {
            "kpts": 1, "bands": 1, "threads": _native.num_threads()}

    def test_the_processor_count_is_not_a_resource(self):
        with pytest.raises(ValueError, match=r"parallelization=\{"):
            Mandacaru(method="rhf", resources={"threads": 2})
        with pytest.raises(TypeError, match="memory_limit_bytes"):
            Mandacaru(method="rhf", resources={"cores": 2})

    @pytest.mark.parametrize("layout, error", [
        ("4", TypeError), ({"gpus": 2}, TypeError), ({"kpts": 2.0}, TypeError),
        ({"threads": True}, TypeError), ({"kpts": 0}, ValueError), ({"threads": -1}, ValueError),
        ({"kpts": 32, "threads": 64}, ValueError),
    ])
    def test_a_malformed_layout_is_refused(self, layout, error):
        with pytest.raises(error):
            Mandacaru(method="dft", parallelization=layout)

    @pytest.mark.parametrize("method", ["vqe", "adapt-vqe"])
    @pytest.mark.parametrize("level", ["kpts", "bands"])
    def test_a_method_without_k_points_takes_threads_only(self, method, level):
        with pytest.raises(ValueError, match="method='dft'"):
            Mandacaru(method=method, parallelization={level: 2})
        Mandacaru(method=method, parallelization={"threads": 2}).close()

    def test_bands_work_outside_and_inside_hybrid(self):
        for xc in ("pbe", "hse06"):
            calc = Mandacaru(method="dft", xc=xc, parallelization={"bands": 2, "threads": 2})
            assert calc.context.parallelization == {"kpts": 1, "bands": 2, "threads": 2}
            calc.close()

    @pytest.mark.parametrize("layout, xc", [({"kpts": 2}, "lda"), ({"bands": 2}, "hse06")])
    def test_k_point_and_band_groups_on_a_molecule_are_refused(self, layout, xc):
        with Mandacaru(method="dft", xc=xc, grid_spacing=0.5, parallelization=layout) as calc:
            with pytest.raises(ValueError, match="no periodic axis"):
                calc.run(molecule())

    def test_a_supplied_model_keeps_its_layout(self):
        class Model:
            context = _native.Context(threads=1)
        with pytest.raises(ValueError, match="parallelization"):
            Mandacaru(method="vqe", native_model=Model(), parallelization={"threads": 2})
