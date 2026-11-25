# -*- coding: utf-8 -*-
# file: test_multipoles.py

"""The PAW-LCAO compensation multipoles (:mod:`mandacaru.pseudopotentials.multipoles`).

Copper is the witness: its 3d channel is cut at 0.77 Bohr and its 4s at 2.78,
so every s-d moment integrates the d partial waves well past their own cutoff.
Until 2026-09-27 the smooth d wave there was the stored Bessel expansion, which
diverges outside ``r_cut``; the s-d moments came out ~100x too large and the
isolated copper atom collapsed to -16,000 Ha as the grid was refined.
"""

import numpy as np
import pytest

from mandacaru import _native
from mandacaru.pseudopotentials import get_paw
from mandacaru.pseudopotentials import multipoles
from mandacaru.pseudopotentials.multipoles import (_pair, partial_waves,
                                                    radial_moments)
from mandacaru.pseudopotentials.native_context import context

from .multipole_view import multipole_moments


# Array views of the native kernels these tests pin: the shape function, the Gaunt
# coefficients, the radial Fourier-Bessel transform and the augmentation remainder E^(L)_ij(q).
def shape_function(radius, r_g, L):
    radius = np.asarray(radius, dtype=float)
    return _native.paw_shape_function(
        context(), np.ascontiguousarray(radius.ravel()), float(r_g), int(L)).reshape(radius.shape)


def gaunt(L, M, l1, m1, l2, m2, *, real):
    key = np.array([[L, M, l1, m1, l2, m2]], dtype=np.int64)
    value = _native.paw_gaunt(context(), key, bool(real))[0]
    return float(value.real) if real else complex(value)


def radial_transform(r, values, L, q):
    return context().periodic_radial_transform(
        np.ascontiguousarray(r, dtype=float), np.ascontiguousarray(values, dtype=float),
        int(L), np.ascontiguousarray(q, dtype=float))


def radial_remainder(dataset, l1, l2, L, q, shape_transform):
    return _native.paw_radial_remainder(
        context(), int(L), *_pair(dataset, l1, l2), np.ascontiguousarray(q, dtype=float),
        np.ascontiguousarray(multipole_moments(dataset, l1, l2, L, "dual"), dtype=float),
        np.ascontiguousarray(shape_transform, dtype=float))


@pytest.fixture(scope="module")
def copper():
    return get_paw("Cu")


class TestPartialWaves:
    @pytest.mark.parametrize("l", [0, 2])
    def test_the_smooth_wave_is_the_all_electron_one_beyond_its_cutoff(
            self, copper, l):
        r = np.asarray(copper.r)
        outside = r > copper.channels[l].r_cut
        ae, smooth = partial_waves(copper, l)
        for a, s in zip(ae, smooth):
            assert np.array_equal(s[outside], a[outside])

    @pytest.mark.parametrize("l", [0, 2])
    def test_they_join_continuously_at_the_cutoff(self, copper, l):
        r = np.asarray(copper.r)
        k = int(np.searchsorted(r, copper.channels[l].r_cut, side="right"))
        ae, smooth = partial_waves(copper, l)
        for a, s in zip(ae, smooth):
            assert s[k - 1] == pytest.approx(a[k - 1], abs=1e-4)


class TestCrossMoments:
    def test_rectangular_native_transform_and_shape_validation(self):
        from mandacaru import _native
        from mandacaru.pseudopotentials.native_context import context

        b1 = np.array([[2., 1.], [0., 1.]])
        b2 = np.array([[1., 0., 1.], [0., 2., 1.], [0., 0., 3.]])
        delta = np.array([[1., 2., 4.], [8., 16., 32.]])
        raw = _native.paw_multipole_transform(context(), b1, b2, delta)
        np.testing.assert_allclose(b1 @ raw @ b2.T, delta, rtol=1e-12, atol=1e-12)
        with pytest.raises(ValueError, match="shapes"):
            _native.paw_multipole_transform(context(), b1, b2, delta.reshape(3, 2))
        with pytest.raises(ValueError, match="shape"):
            _native.paw_projector_basis_transform(
                context(), b1, np.eye(2).reshape(1, 4), np.eye(2), "raw")

    def test_s_d_quadrupoles_are_of_the_size_of_the_d_moments(self, copper):
        """The divergent expansion put them at 20-40; the correct ones are
        a few tenths, like the d-d moments of the same shell."""
        cross = np.abs(radial_moments(copper, 0, 2, 2)).max()
        own = np.abs(radial_moments(copper, 2, 2, 2)).max()
        assert cross < 1.0
        assert cross < 20.0 * max(own, 1e-2)

    @pytest.mark.parametrize("l1,l2,L", [(0, 1, 1), (1, 0, 1), (0, 0, 0)])
    def test_raw_moments_reconstruct_the_dual_moments(self, l1, l2, L):
        silicon = get_paw("Si")
        b1 = np.asarray(silicon.channels[l1].vanderbilt)
        b2 = np.asarray(silicon.channels[l2].vanderbilt)
        dual = multipole_moments(silicon, l1, l2, L, "dual")
        raw = multipole_moments(silicon, l1, l2, L, "raw")
        np.testing.assert_allclose(b1 @ raw @ b2.T, dual, rtol=1e-11, atol=1e-11)


class TestTheRemainderBeyondTheMultipoles:
    """What the compensation shape leaves of the all-electron minus smooth
    pair density, ``E^(L)_ij(q)``: its transform less the shape that carries
    the moment."""

    @staticmethod
    def _shape(dataset, L, q):
        r_g = float(dataset.compensation_radius)
        r = np.linspace(0.0, r_g, 1201)
        return radial_transform(r, shape_function(r, r_g, L), L, q)

    @pytest.mark.parametrize("L", [0, 2, 4])
    def test_it_has_no_moment(self, copper, L):
        """The shape restores the moment, so the remainder vanishes with
        the wavevector (as ``q^(L+2)``): at 0.05 Bohr^-1 it is below 2e-3
        of the largest transform of the pair.  (1e-3 -> 2e-3, 2026-10-21:
        the semicore copper's compensation radius grew from 1.12 to
        1.50 Bohr, so the L = 0 ratio went from 7.3e-4 to 1.03e-3; L = 2 and
        4 stay at 6e-7 and 3e-10.)"""
        q = np.array([0.0, 0.05, 2.0])
        E = radial_remainder(copper, 2, 2, L, q, self._shape(copper, L, q))
        assert np.abs(E[0]).max() < 1e-6
        assert np.abs(E[1]).max() < 2e-3 * np.abs(E[2]).max()

    def test_it_is_the_transform_less_the_shape(self, copper):
        """At a large wavevector the shape's transform has fallen away and
        the remainder is the pair density's own transform."""
        q = np.array([6.0])
        E = radial_remainder(copper, 2, 2, 2, q, self._shape(copper, 2, q))
        r = np.asarray(copper.r)
        ae, smooth = partial_waves(copper, 2)
        inside = r <= copper.channels[2].r_cut
        from scipy.special import spherical_jn
        density = ((ae[0] * ae[0] - smooth[0] * smooth[0])
                   * r ** 2)[inside]
        direct = np.trapezoid(spherical_jn(2, q[0] * r[inside]) * density,
                              r[inside])
        shape = self._shape(copper, 2, q)[0] * multipole_moments(
            copper, 2, 2, 2, "dual")[0, 0]
        assert E[0, 0, 0] == pytest.approx(direct - shape, abs=1e-6)

    def test_it_vanishes_without_an_augmentation(self, copper, monkeypatch):
        """Smooth waves equal to the all-electron ones leave nothing."""
        monkeypatch.setattr(multipoles, "partial_waves",
                            lambda dataset, l: (lambda a: (a, a))(
                                partial_waves(dataset, l)[0]))
        q = np.array([0.5, 2.0, 4.0])
        E = radial_remainder(copper, 2, 2, 2, q, np.zeros(3))
        assert np.abs(E).max() < 1e-12




class TestRealAngularTables:
    """The real-harmonic Gaunt coefficients and multipole Coulomb matrix of a
    molecule are the complex ones (a crystal's) transformed shell by shell."""

    def test_every_gaunt_coefficient_up_to_d(self):
        real_harmonic_transform = _native.real_harmonic_transform
        U = {l: real_harmonic_transform(l) for l in range(5)}
        for l1 in range(3):
            for l2 in range(3):
                for L in range(abs(l1 - l2), l1 + l2 + 1):
                    for M in range(-L, L + 1):
                        for m1 in range(-l1, l1 + 1):
                            for m2 in range(-l2, l2 + 1):
                                total = 0.0 + 0.0j
                                for K in range(-L, L + 1):
                                    for k1 in range(-l1, l1 + 1):
                                        for k2 in range(-l2, l2 + 1):
                                            total += (
                                                np.conj(U[L][M + L, K + L])
                                                * np.conj(U[l1][m1 + l1,
                                                                k1 + l1])
                                                * U[l2][m2 + l2, k2 + l2]
                                                * gaunt(L, K, l1, k1, l2, k2,
                                                        real=False))
                                value = gaunt(L, M, l1, m1, l2, m2, real=True)
                                assert isinstance(value, float)
                                assert abs(value - total) < 1e-12
