"""End-to-end tests for periodic Hartree-Fock (method='rhf', 'uhf', 'ghf' on a crystal)."""

import os
import pytest
from ase import Atoms
from mandacaru import Mandacaru


@pytest.mark.skipif(
    not os.environ.get("MANDACARU_PAW_PATH"),
    reason="requires MANDACARU_PAW_PATH for periodic PAW-LCAO",
)
def test_periodic_rhf_uhf_and_ghf_converge():
    cell = Atoms(
        "Si2",
        scaled_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        cell=[
            [0.0, 2.715, 2.715],
            [2.715, 0.0, 2.715],
            [2.715, 2.715, 0.0],
        ],
        pbc=True,
    )
    common = dict(
        kpts=(1, 1, 1),
        basis={"name": "paw-lcao", "size": "SZ", "paw_dataset": "pbe-sr"},
        grid_spacing=0.35,
        periodic_scf_options={"tolerance": 1e-6, "max_iterations": 80},
    )
    e_rhf = Mandacaru(method="rhf", **common).get_potential_energy(cell)
    e_uhf = Mandacaru(method="uhf", **common).get_potential_energy(cell)
    assert e_rhf == pytest.approx(e_uhf, abs=1e-6)

    ghf_opts = dict(common)
    ghf_opts["basis"] = {"name": "paw-lcao", "size": "SZ", "paw_dataset": "pbe-fr"}
    e_ghf = Mandacaru(method="ghf", **ghf_opts).get_potential_energy(cell)
    assert isinstance(e_ghf, float) and e_ghf < 0.0

    # NI-5.8: `bands` parallel level runs cleanly outside hybrid exchange (`xc="pbe"`).
    e_pbe_1 = Mandacaru(method="dft", xc="pbe", **common).get_potential_energy(cell)
    e_pbe_bands = Mandacaru(
        method="dft", xc="pbe", parallelization={"bands": 2, "threads": 1}, **common
    ).get_potential_energy(cell)
    assert e_pbe_bands == pytest.approx(e_pbe_1, abs=1e-10)
