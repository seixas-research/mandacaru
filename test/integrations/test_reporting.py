"""``mandacaru.integrations.reporting``: what the run log states about an SCF."""

from ase import Atoms

from mandacaru import Mandacaru


def _log_of_neon(tmp_path, precision):
    """The run log of a neon atom (its core level puts both float32 thresholds above the asked values)."""
    atoms = Atoms("Ne")
    atoms.center(vacuum=3.0)
    log = tmp_path / f"{precision}.txt"
    atoms.calc = Mandacaru(
        method="dft", xc="lda",
        basis={"name": "NAO-AE", "size": "SZ"},
        precision=precision, trace=False, txt=str(log),
    )
    atoms.get_potential_energy()
    assert atoms.calc.result.success
    return log.read_text()


def test_the_thresholds_float32_raises_are_stated_in_the_scf_setup(tmp_path):
    text = _log_of_neon(tmp_path, "float32")
    setup = text.split("[SCF SETUP]")[1].split("[SCF ITERATIONS]")[0]
    window = [line for line in setup.splitlines() if "float32_degeneracy_window" in line]
    residual = [line for line in setup.splitlines() if "float32_scf_residual" in line]
    assert len(window) == len(residual) == 1, setup
    assert "requested 1.0e-6 Ha, used" in window[0] and "share their occupation" in window[0]
    assert "requested 1.0e-9, used 3.0e-5" in residual[0] and "float32 floor" in residual[0]


def test_a_float64_log_states_no_raised_threshold(tmp_path):
    text = _log_of_neon(tmp_path, "float64")
    assert "float32_degeneracy_window" not in text
    assert "float32_scf_residual" not in text
