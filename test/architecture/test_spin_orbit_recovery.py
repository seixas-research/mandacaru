"""SOC retains its angular spectrum, radial mixing and projection derivatives."""
from types import SimpleNamespace

import numpy as np
import pytest

from mandacaru import _native
from mandacaru import Mandacaru
from ase.build import bulk
from mandacaru._native import Context


# The array views of the native spin-orbit kernels (formerly ``core/spin_orbit.py``, whose only
# production caller was the deleted Python crystal setup); the numbers are the Rust engine's.
def ls_matrix(l: int, *, real: bool) -> np.ndarray:
    """Native L.S in real or complex spherical harmonics, ordered by m+l."""
    return Context(threads=1).spin_orbit_angular(l, real=real)


def _channels(projectors, blocks):
    labels = {}
    for position, projector in enumerate(projectors):
        key = (int(projector.atom_index), int(projector.l))
        group = labels.setdefault(key, {})
        label = (int(projector.m), int(projector.index))
        if label in group:
            raise ValueError("duplicate spin-orbit projector label")
        group[label] = position
    channels = []
    for (atom, l), positions in labels.items():
        if (atom, l) not in blocks or l == 0:
            continue
        radial = sorted({i for m, i in positions})
        expected = [(m, i) for m in range(-l, l + 1) for i in radial]
        if set(expected) != positions.keys():
            raise ValueError("spin-orbit channel needs every angular and radial projector")
        indices = [positions[label] for label in expected]
        real = bool(projectors[indices[0]].real)
        if any(bool(projectors[i].real) != real for i in indices):
            raise ValueError("spin-orbit channel uses inconsistent harmonic conventions")
        coupling = np.ascontiguousarray(blocks[atom, l], dtype=complex)
        if coupling.shape != (len(radial), len(radial)):
            raise ValueError("spin-orbit block dimensions must match its radial projectors")
        channels.append((l, real, indices, coupling))
    return channels


def spin_orbit_pair(left, right, projectors, blocks, *, context=None) -> np.ndarray:
    """Native left D_SO (L.S) right^dagger, including unequal bra/ket sets."""
    context = Context(threads=1) if context is None else context
    return context.spin_orbit_pair(
        np.ascontiguousarray(left, dtype=complex),
        np.ascontiguousarray(right, dtype=complex), _channels(projectors, blocks),
    )


def spin_orbit_one_body(projections, projectors, blocks, *, context=None) -> np.ndarray:
    """Native Hermitian SOC matrix in the spin-major Bloch or molecular basis."""
    context = Context(threads=1) if context is None else context
    values = np.ascontiguousarray(projections, dtype=complex)
    return context.spin_orbit_pair(
        values, values, _channels(projectors, blocks), hermitian=True,
    )

@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("l", [0, 1, 2, 3])
def test_native_angular_operator_has_exact_total_angular_momentum_levels(l, real):
    values = np.linalg.eigvalsh(ls_matrix(l, real=real))
    expected = np.sort([l / 2.] * (2 * l + 2) + [-(l + 1) / 2.] * (2 * l))
    assert np.allclose(values, expected, atol=2e-14)


@pytest.mark.parametrize("real", [False, True])
def test_native_soc_radial_spectrum_and_projection_response(real):
    projectors = [SimpleNamespace(atom_index=0, l=1, m=m, index=i, real=real)
                  for m in range(-1, 2) for i in range(2)]
    radial = np.array([[.2, .07], [.07, -.1]], dtype=complex)
    blocks = {(0, 1): radial}
    with_context = _native.Context(threads=1)
    projections = np.eye(6, dtype=complex)
    matrix = spin_orbit_one_body(projections, projectors, blocks, context=with_context)
    angular_levels = np.array([-1., -1., .5, .5, .5, .5])
    expected = np.sort(np.multiply.outer(angular_levels, np.linalg.eigvalsh(radial)).ravel())
    assert np.allclose(np.linalg.eigvalsh(matrix), expected, atol=2e-14)
    rng = np.random.default_rng(7)
    projections = rng.normal(size=(4, 6)) + 1j * rng.normal(size=(4, 6))
    direction = rng.normal(size=(4, 6)) + 1j * rng.normal(size=(4, 6))
    h = 1e-5
    plus = spin_orbit_one_body(projections + h * direction, projectors, blocks, context=with_context)
    minus = spin_orbit_one_body(projections - h * direction, projectors, blocks, context=with_context)
    derivative = spin_orbit_pair(direction, projections, projectors, blocks, context=with_context)
    derivative += spin_orbit_pair(projections, direction, projectors, blocks, context=with_context)
    assert np.allclose((plus - minus) / (2 * h), derivative, atol=2e-10)
    assert with_context.memory_used_bytes == 0


def test_native_soc_rejects_invalid_angular_degree_before_allocation():
    context = _native.Context(threads=1)
    with pytest.raises(ValueError, match="degree"):
        context.spin_orbit_angular(17)
    assert context.memory_used_bytes == 0


def test_periodic_spinor_bands_dos_and_time_reversal_reduction_match_the_full_vector_scf():
    """One reduced and one full-vector spinor SCF share a one-atom silicon cell (fcc, so 8 spinors).

    The time-reversal-reduced run carries the ASE band, DOS and snapshot checks (Kramers pairs,
    unit state degeneracy); the full-vector run only has to reproduce its energy and density.
    """
    atoms = bulk("Si", "fcc", a=5.43)
    values = []
    for unrestricted in (False, True):
        with Mandacaru(method="dft", xc="pbe", paw_dataset="pbe-fr", atoms=atoms,
                       spin=unrestricted, basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=.8,
                       kpts={"size": (2, 1, 1), "gamma": False},
                       parallelization={"threads": 1}) as calc:
            energy = atoms.get_potential_energy()
            assert calc.result.success
            assert calc.periodic_problem.spinor
            assert calc.periodic_problem.time_reversal == (not unrestricted)
            if not unrestricted:
                assert calc.get_number_of_bands() == 8
                levels = calc.get_eigenvalues()
                assert np.max(np.abs(levels[::2] - levels[1::2])) < 1e-8
                assert np.sum(calc.get_occupation_numbers()) == pytest.approx(4., abs=1e-9)
                assert calc.band_structure(path="GX", npoints=2).energies.shape == (1, 2, 8)
                axis, dos = calc.dos(width=.2, npoints=1201)
                assert np.trapezoid(dos, axis) == pytest.approx(8., abs=1e-7)
                axis, partial = calc.pdos(width=.2, npoints=1201, energies=axis)
                assert np.allclose(sum(partial.values()), dos, atol=1e-9)
                assert "density_matrices" not in calc.result.snapshot()
                assert calc.result.scf.snapshot()["density_matrices"].shape[-2:] == (8, 8)
            values.append((energy, calc.result.snapshot(), calc.result.scf.spin_orbit_energy))
    reduced, full = values
    assert reduced[2] < 0.
    assert len(reduced[1]["weights"]) < len(full[1]["weights"])
    assert abs(reduced[0] - full[0]) < 1e-5
    assert np.allclose(reduced[1]["density"][0], full[1]["density"][0], atol=1e-8)
    assert abs(reduced[2] - full[2]) < 1e-9


def test_magnetic_spinor_atomic_moments_sum_to_the_total_moment():
    """A ferromagnetic spinor Ni crystal: the atomic spin moments (projections of the density
    matrix on the spin Pauli matrices) have the sign and size of the total moment."""
    atoms = bulk("Ni", "fcc", a=3.52)
    atoms.set_initial_magnetic_moments([1.0])
    with Mandacaru(method="dft", xc="pbe", paw_dataset="pbe-fr", atoms=atoms,
                   basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=.25,
                   smearing={"method": "fermi-dirac", "width": 0.1},
                   kpts={"size": (3, 3, 3), "gamma": True},
                   parallelization={"threads": 1}) as calc:
        atoms.get_potential_energy()
        total = atoms.get_magnetic_moment()
        atomic = np.asarray(calc.result.magnetic_moments())
    assert total > 0.5
    assert atomic.shape == (1,)
    assert atomic.sum() > 0.
    assert atomic.sum() == pytest.approx(total, abs=0.05 * total)
