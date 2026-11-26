# -*- coding: utf-8 -*-
# file: test/basis/test_angular.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The angular labels every atom-centered basis function is built on.

The spherical harmonics themselves (phases, orthonormality, the real-from-complex transform,
the Cartesian order and the gradients) are pinned in Rust, in the ``harmonics`` tests of
``mandacaru-math``.
"""

from mandacaru import _native


def test_the_magnetic_numbers_of_a_shell_run_from_minus_l_to_l():
    for l in range(0, 8):
        assert _native.magnetic_numbers(l) == list(range(-l, l + 1))
