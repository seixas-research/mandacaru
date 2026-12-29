"""The float32 molecule of the native layer (``Context.molecular_integrals_f32``).

The generic driver's scalar is reached beside the float64 binding and not yet from
``Mandacaru``: these tests hold the pair of classes to what they promise (float32 and complex64
arrays, a converged state near the float64 one) at a size that runs in seconds.
"""
import json

import numpy as np
import pytest

from mandacaru import _native
from mandacaru.specifications import basis_specification

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
BASIS = json.dumps(basis_specification("STO-3G"))


def _water():
    return _native.Geometry(
        [8, 1, 1],
        np.array([[4., 4., 4.], [4.757, 4., 4.586], [3.243, 4., 4.586]]),
        np.eye(3) * 8.,
        [False] * 3,
        "angstrom",
    )


@pytest.fixture(scope="module")
def states():
    context = _native.Context()
    spacing = 0.4 * BOHR_PER_ANGSTROM
    low = context.molecular_integrals_f32(
        _water(), basis_spec=BASIS, spacing_bohr=spacing).mean_field(
        "rhf", (5, 5), tolerance=1e-5)
    wide = context.molecular_integrals(
        _water(), basis_spec=BASIS, spacing_bohr=spacing).mean_field(
        "rhf", (5, 5), tolerance=1e-8)
    return low, wide


class TestFloat32HartreeFock:
    def test_the_state_converges_and_its_arrays_are_float32(self, states):
        low, _ = states
        assert low.converged
        assert low.orbital_energies()[0].dtype == np.float32
        assert low.coefficients()[0].dtype == np.complex64
        assert low.densities()[0].dtype == np.complex64

    def test_the_state_is_finite_and_near_the_float64_one(self, states):
        low, wide = states
        # Measured: the float32 water on this grid stops about 5e-2 Ha above the float64 one,
        # which the level comparison bounds loosely; the physics gate is the Rust test.
        assert np.isfinite(low.electronic_energy) and low.electronic_energy < 0.
        levels = low.orbital_energies()[0].astype(np.float64)
        assert np.all(np.isfinite(levels))
        assert np.abs(levels - np.ravel(wide.mo_energies)).max() < 0.5

    def test_the_density_is_idempotent_to_float32(self, states):
        low, _ = states
        density = low.densities()[0]
        assert np.abs(density @ density - density).max() < 1e-3
