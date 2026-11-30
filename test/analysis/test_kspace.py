"""The views of the symmetry, the irreducible zone and the band path (``analysis/kspace.py``)."""

import numpy as np

from mandacaru.analysis.kspace import CrystalSymmetry, IrreducibleZone, KPath


def _symmetry(n, pure, magnetism="none", unitary=0, anti=0):
    return CrystalSymmetry(
        number=123, international="P4/mmm", point_group="4/mmm", rotations=np.zeros((n, 3, 3)),
        translations=np.zeros((n, 3)), n_operations=n, n_pure_translations=pure, tolerance=1e-4,
        moment_tolerance=1e-4, magnetism=magnetism, n_unitary=unitary, n_anti_unitary=anti)


def test_the_symmetry_summary_names_the_group_and_its_operations():
    text = _symmetry(16, 1).summary()
    assert "P4/mmm" in text and "No. 123" in text and "4/mmm" in text and "16 operations" in text
    assert "pure translations" not in text and "moments" not in text
    assert "4 pure translations" in _symmetry(64, 4).summary()


def test_the_symmetry_dataclass_carries_the_tolerance_and_magnetism_fields():
    symmetry = _symmetry(96, 1, magnetism="collinear", unitary=48, anti=0)
    assert (symmetry.tolerance, symmetry.moment_tolerance) == (1e-4, 1e-4)
    assert (symmetry.magnetism, symmetry.n_unitary, symmetry.n_anti_unitary) == ("collinear", 48, 0)
    assert not hasattr(symmetry, "symprec")
    text = symmetry.summary()
    assert "tolerance 0.0001 bohr" in text
    assert "collinear moments keep 48 unitary and 0 anti-unitary operations" in text


def test_the_zone_summary_lists_every_irreducible_point_with_its_weight():
    zone = IrreducibleZone(
        size=(2, 2, 1), gamma=True, kpoints=np.array([[0, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]]),
        weights=np.array([0.25, 0.5, 0.25]), full=np.zeros((4, 3)), mapping=np.zeros(4, dtype=int),
        rotations=np.zeros((16, 3, 3)), time_reversal="added (k and -k are one point)",
        space_group_operations=16, distinct_rotations=16)
    lines = zone.summary().splitlines()
    assert "2x2x1 Gamma-centered" in lines[0] and "3 of 4 points" in lines[0]
    assert lines[0].endswith("time reversal added (k and -k are one point)")
    assert len(lines) == 4 and "weight 0.500000" in lines[2]


def test_the_zone_summary_states_the_time_reversal_the_reduction_used():
    zone = IrreducibleZone(
        size=(2, 1, 1), gamma=True, kpoints=np.zeros((2, 3)), weights=np.array([0.5, 0.5]),
        full=np.zeros((2, 3)), mapping=np.zeros(2, dtype=int), rotations=np.zeros((1, 3, 3)),
        time_reversal="carried by the anti-unitary operations (not added)")
    first = zone.summary().splitlines()[0]
    assert first.endswith("time reversal carried by the anti-unitary operations (not added)")
    assert "with time reversal" not in first


def test_the_path_summary_reports_what_the_mesh_misses():
    raw = {"convention": "square", "kpoints": np.zeros((4, 3)), "mesh_index": [0, 1, 2, 0],
           "distances": np.arange(4.0), "labels": ["G", "X", "M", "G"],
           "label_distances": np.arange(4.0), "missing": ["X", "M"], "complete": False}
    path = KPath.from_native(raw)
    assert path.labels == ("G", "X", "M", "G") and not path.complete
    text = path.summary()
    assert "G-X-M-G" in text and "square" in text and "not on the mesh: X, M" in text
