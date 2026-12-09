"""Unit conversions keep the precision of the array they convert (the native conversion is
generic over float32/float64 and complex64/complex128)."""
import numpy as np
import pytest

from mandacaru.units import convert_energy, from_hartree, to_angstrom, to_bohr, to_hartree


@pytest.mark.parametrize("convert", [from_hartree, to_hartree, to_bohr, to_angstrom])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_real_array_converts_in_its_own_precision(convert, dtype):
    values = np.array([0.25, -1.5, 3.0], dtype=dtype)
    converted = convert(values)
    assert converted.dtype == dtype
    wide = convert(values.astype(np.float64))
    # One rounding of the product per entry: the float32 result is within one float32 epsilon
    # (relative) of the float64 one.
    difference = np.max(np.abs(converted.astype(np.float64) - wide) / np.abs(wide))
    print(f"{np.dtype(dtype).name} {convert.__name__}: relative difference {difference:.3e}")
    assert difference <= 2 * np.finfo(dtype).eps if dtype == np.float32 else difference == 0.


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_complex_array_converts_in_its_own_precision(dtype):
    values = np.array([0.25 - 1.0j, 3.0 + 0.5j], dtype=dtype)
    converted = convert_energy(values, "Ha", "eV")
    assert converted.dtype == dtype
    wide = convert_energy(values.astype(np.complex128), "Ha", "eV")
    difference = np.max(np.abs(converted.astype(np.complex128) - wide) / np.abs(wide))
    print(f"{np.dtype(dtype).name} convert_energy: relative difference {difference:.3e}")
    assert difference <= (2 * np.finfo(np.float32).eps if dtype == np.complex64 else 0.)


def test_an_integer_array_converts_as_float64():
    assert from_hartree(np.array([1, 2, 3])).dtype == np.float64
