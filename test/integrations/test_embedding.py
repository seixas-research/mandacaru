"""Projection-based embedding (``Mandacaru(embedding=...)``): the active subsystem, solved by the
variational solvers, embedded in its Kohn-Sham environment through the Huzinaga projector."""

import types

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru, _native

PAW = {"name": "PAW-LCAO", "size": "SZ"}


def pair_of_molecules():
    """Two H2 molecules 4 bohr apart on a line (a closed-shell, four-atom system)."""
    bohr = 0.529177210903
    x = np.array([4.0, 5.4, 9.4, 10.8]) * bohr
    atoms = Atoms("H4", positions=[[v, 6 * bohr, 6 * bohr] for v in x], cell=[14 * bohr] * 3)
    return atoms


def embedded(method="vqe", **embedding):
    atoms = pair_of_molecules()
    options = {"active_atoms": [0, 1], "localization": "pipek-mezey", "population": "lowdin", **embedding}
    atoms.calc = Mandacaru(method=method, basis=PAW, grid_spacing=0.3, embedding=options, ansatz="uccsd",
                           optimizer={"method": "BFGS", "maxiter": 60})
    return atoms


def spec(quantum=True, **options):
    """The ``embedding`` option as the engine validates it, beside the other options of a calculation."""
    embedding = options.pop("embedding")
    return _native.embedding_spec({"embedding": embedding, **options}, quantum)


def test_embedding_option_defaults_are_filled_and_unknown_choices_raise():
    filled = spec(embedding={"active_atoms": [2]})
    assert filled["localization"] == "pipek-mezey" and filled["threshold"] == 0.5
    assert _native.embedding_spec({"embedding": None}, False) is None
    for name in ("active_space", "hamiltonian", "load_hamiltonian", "native_model", "n_spatial_orbitals", "num_particles"):
        with pytest.raises(ValueError, match="builds the Hamiltonian"):
            spec(embedding={"active_atoms": [0]}, **{name: 1})
    assert spec(embedding={"active_atoms": [0]}, active_space=None, num_particles=None)["active_atoms"] == [0]
    with pytest.raises(ValueError, match="quantum methods"):
        spec(quantum=False, embedding={"active_atoms": [0]})
    with pytest.raises(ValueError, match="unknown embedding key"):
        spec(embedding={"active_atoms": [0], "shells": 1})
    with pytest.raises(ValueError, match="exactly one of active_atoms"):
        spec(embedding={"active_atoms": [0], "active_basis_functions": [0]})
    with pytest.raises(ValueError, match="threshold"):
        spec(embedding={"active_atoms": [0], "threshold": 1.5})
    assert _native.EMBEDDING_LOCALIZERS == ["pipek-mezey", "spade", "mlwf"]
    for name in ("foster-boys", "ibo"):
        with pytest.raises(NotImplementedError, match="not available yet"):
            spec(embedding={"active_atoms": [0], "localization": name})


def test_spade_options_are_validated_by_name():
    chosen = spec(embedding={"active_atoms": [0], "localization": "spade", "spade_electrons": 2})
    assert chosen["spade_electrons"] == 2 and chosen["spade_orbitals"] is None
    with pytest.raises(ValueError, match="at most one of spade_orbitals and spade_electrons"):
        spec(embedding={"active_atoms": [0], "localization": "spade", "spade_electrons": 2, "spade_orbitals": 1})
    with pytest.raises(ValueError, match="need .*spade"):
        spec(embedding={"active_atoms": [0], "spade_orbitals": 1})


def test_embedding_spade_partitions_by_singular_value_gap_and_logs_it():
    atoms = embedded("vqe", localization="spade")
    atoms.get_potential_energy()
    report = atoms.calc.result.embedding
    assert report["localizer"] == "spade"
    assert report["electrons_active"] == [1, 1] and report["electrons_environment"] == [1, 1]
    (shell,) = report["selection"]
    assert shell["rule"] == "gap" and shell["active_orbitals"] == 1 and shell["gap"] > 0.5
    assert len(shell["singular_values"]) == 2 and shell["singular_values"][0] > shell["singular_values"][1]
    assert max(report["overlap_residual"]) < 1e-10
    whole = report["energy"]["dft_whole_electronic"] + report["energy"]["nuclear"]
    assert abs(report["dft_in_dft_energy"] - whole) < 1e-8


def test_embedding_belongs_to_the_quantum_methods_and_builds_its_own_hamiltonian():
    for method in ("rhf", "dft"):
        with pytest.raises(ValueError, match="embedding"):
            Mandacaru(method=method, embedding={"active_atoms": [0]})
    with pytest.raises(ValueError, match="active_space"):
        Mandacaru(method="vqe", embedding={"active_atoms": [0]}, active_space={"orbitals": 2})


def test_embedding_closed_shell_vqe_is_below_its_reference_and_the_active_space_is_orthogonal():
    atoms = embedded("vqe")
    energy = atoms.get_potential_energy() / 27.211386245988
    report = atoms.calc.result.embedding
    assert report["spin"] == "rks" and report["carrier"] == "spin-free"
    assert report["electrons_active"] == [1, 1] and report["electrons_environment"] == [1, 1]
    assert max(report["overlap_residual"]) < 1e-10
    assert report["projector_residual"] < 1e-9
    reference = report["energy"]["reference"]
    assert energy < reference - 1e-6 < reference
    # The embedded Kohn-Sham problem of A recovers the whole system's DFT energy.
    whole = report["dft_in_dft_energy"]
    assert abs(whole - (report["energy"]["dft_whole_electronic"] + report["energy"]["nuclear"])) < 1e-8
    assert abs(energy - whole) < 0.2


def hydrogen_chain():
    """The H2 dimer chain of a 2.4 Angstrom cell: one primitive cell is the active subsystem."""
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], cell=np.diag([2.4, 5.0, 5.0]),
                 pbc=[True, False, False])


def test_embedding_on_a_gamma_supercell_embeds_one_cell_of_a_chain():
    atoms = hydrogen_chain()
    atoms.calc = Mandacaru(method="vqe", basis="STO-3G", grid_spacing=0.45, crystal_orbitals="real-space",
                           kpts={"size": (3, 1, 1), "gamma": True}, ansatz="uccsd",
                           embedding={"active_atoms": [0, 1], "active_orbitals": 2},
                           optimizer={"method": "BFGS", "maxiter": 60})
    # A periodic run reports the energy per primitive cell; the embedding is of the supercell.
    energy = atoms.get_potential_energy() / 27.211386245988 * atoms.calc.n_supercells
    report = atoms.calc.result.embedding
    assert report["electrons_active"] == [1, 1] and report["electrons_environment"] == [2, 2]
    assert max(report["overlap_residual"]) < 1e-10
    assert report["energy"]["reference"] - 1e-6 > energy
    # The exchange's dropped G = 0 term of the Gamma supercell (0.253 Ha here) is in the model
    # constant (`energy.madelung`), so the wavefunction energy is within a few mHa of the
    # Kohn-Sham one (exact against LDA exchange of A, either sign) instead of 0.25 Ha above it.
    assert report["energy"]["madelung"] < -0.2
    # The second-order image term of the exchange (`energy.quadrupole`): the localization tensor
    # of A against the periodic kernel's quadrupole, positive for an H2 in a chain.
    assert report["energy"]["quadrupole"] > 0.0
    assert abs(energy - report["dft_in_dft_energy"]) < 0.05


def test_embedding_on_a_paw_lcao_supercell_embeds_one_cell_of_a_chain():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], cell=np.diag([2.96, 3.7, 3.7]), pbc=True)
    atoms.calc = Mandacaru(method="vqe", basis=PAW, grid_spacing=0.3, crystal_orbitals="real-space",
                           kpts={"size": (3, 1, 1), "gamma": True}, ansatz="uccsd",
                           embedding={"active_atoms": [0, 1], "active_orbitals": 2},
                           optimizer={"method": "BFGS", "maxiter": 60})
    energy = atoms.get_potential_energy() / 27.211386245988 * atoms.calc.n_supercells
    report = atoms.calc.result.embedding
    assert report["electrons_active"] == [1, 1] and report["electrons_environment"] == [2, 2]
    assert max(report["overlap_residual"]) < 1e-10
    # The embedded Kohn-Sham problem of one cell recovers the whole chain; the wavefunction is
    # within tens of mHa of it (exact against LDA exchange of A, finite-size offset of the cell).
    assert abs(report["dft_in_dft_energy"] - (report["energy"]["dft_whole_electronic"] + report["energy"]["nuclear"])) < 1e-8
    assert report["energy"]["madelung"] < -0.1
    assert report["energy"]["quadrupole"] > 0.0
    assert abs(energy - report["dft_in_dft_energy"]) < 0.1


def test_embedding_on_a_k_mesh_runs_in_the_supercell_of_the_mesh_by_default():
    # The k mesh is the Born-von Karman supercell: without `crystal_orbitals` the embedding runs
    # there, and the embedded model carries no crystal momentum (one site of the supercell).
    atoms = hydrogen_chain()
    atoms.calc = Mandacaru(method="vqe", basis="STO-3G", grid_spacing=0.45, kpts={"size": (3, 1, 1), "gamma": True}, ansatz="uccsd",
                           embedding={"active_atoms": [0, 1], "active_orbitals": 2}, optimizer={"method": "BFGS", "maxiter": 40})
    atoms.get_potential_energy()
    report = atoms.calc.result.embedding
    assert report["electrons_active"] == [1, 1] and max(report["overlap_residual"]) < 1e-10


def test_embedding_mlwf_localizes_the_wannier_functions_of_a_paw_lcao_k_mesh():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], cell=np.diag([2.96, 3.7, 3.7]), pbc=True)
    atoms.calc = Mandacaru(method="vqe", basis=PAW, grid_spacing=0.3, kpts={"size": (3, 1, 1), "gamma": True}, ansatz="uccsd",
                           embedding={"active_atoms": [0, 1], "active_orbitals": 2, "localization": "mlwf",
                                      "wannier": {"centers": [[0.37, 0.0, 0.0]]}},
                           optimizer={"method": "BFGS", "maxiter": 60})
    energy = atoms.get_potential_energy() / 27.211386245988 * atoms.calc.n_supercells
    report = atoms.calc.result.embedding
    assert report["electrons_active"] == [1, 1] and report["electrons_environment"] == [2, 2]
    assert max(report["overlap_residual"]) < 1e-9
    assert abs(report["dft_in_dft_energy"] - (report["energy"]["dft_whole_electronic"] + report["energy"]["nuclear"])) < 1e-8
    # The Wannier functions of the mesh: one per occupied band, centered on the bond, one of them in A.
    wannier = report["mlwf"]["spin_channels"][0]["functions"]
    assert len(wannier) == 1 and wannier[0]["active"] and wannier[0]["spread_bohr2"] > 0.0
    assert abs(energy - report["dft_in_dft_energy"]) < 0.1


def test_embedding_mlwf_options_are_validated_by_name():
    embedding = {"active_atoms": [0, 1], "localization": "mlwf"}
    with pytest.raises(ValueError, match="wannier"):
        Mandacaru(method="vqe", basis=PAW, embedding=embedding)
    with pytest.raises(ValueError, match="localization"):
        Mandacaru(method="vqe", basis=PAW, embedding={"active_atoms": [0, 1], "wannier": {"centers": [[0, 0, 0]]}})
    with pytest.raises(ValueError, match="centers"):
        Mandacaru(method="vqe", basis=PAW, embedding={**embedding, "wannier": {"bands": [0]}})
    # One channel's centers or both channels', never a mixture; windows are ordered pairs.
    with pytest.raises(ValueError, match="alpha"):
        Mandacaru(method="vqe", basis=PAW, embedding={**embedding, "wannier": {"alpha": {"centers": [[0, 0, 0]]}}})
    with pytest.raises(ValueError, match="outer"):
        Mandacaru(method="vqe", basis=PAW, embedding={**embedding, "wannier": {"centers": [[0, 0, 0]], "windows": {"outer": [3.0, -3.0]}}})


def test_embedding_log_block_owns_the_partition_diagnostics_once(tmp_path):
    from mandacaru.utils import parse_output

    atoms = pair_of_molecules()
    log = tmp_path / "embedding.log"
    atoms.calc = Mandacaru(method="vqe", basis=PAW, grid_spacing=0.3, ansatz="uccsd", txt=str(log),
                           embedding={"active_atoms": [0, 1], "localization": "spade"},
                           optimizer={"method": "BFGS", "maxiter": 30})
    atoms.get_potential_energy()
    report = atoms.calc.result.embedding
    text = log.read_text()
    assert text.count("[EMBEDDING]") == 1
    block = parse_output(str(log))["embedding"]
    assert block["partition"] == "spade" and block["reference"] == "rks" and block["population"] == "lowdin"
    assert block["electrons_active"] == "1, 1" and block["electrons_environment"] == "1, 1"
    assert abs(float(block["overlap_residual"]) - max(report["overlap_residual"])) < 1e-12
    assert block["embedded_scf_converged"] == "True"
    hartree = 27.211386245988
    assert abs(float(block["energy_dft_in_dft_eV"]) - report["dft_in_dft_energy"] * hartree) < 1e-8
    sigma = [float(row["sigma"]) for row in block["singular_values"]]
    assert len(sigma) == len(report["selection"][0]["singular_values"])
    assert max(abs(a - b) for a, b in zip(sigma, report["selection"][0]["singular_values"])) < 1e-4
    assert block["selection"][0]["rule"] == report["selection"][0]["rule"]
    # The reference energy is written once, by [OPTIMIZATION SETUP]; the register's sizes by [ELECTRONS].
    embedding_text = text[text.index("[EMBEDDING]"):].split("\n\n")[0]
    assert "reference_energy" not in embedding_text and "active_electrons" not in embedding_text
    assert text.count("reference_energy_eV") == 1


def test_embedding_runs_every_determinant_of_a_near_degenerate_shell_and_keeps_the_lowest():
    class Reference:
        _model = "primary"

    calc = Mandacaru(method="vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, embedding={"active_atoms": [0, 1]})
    calc._embedded = {"candidates": [{"swap": None}, {"swap": {"channel": 1}}, {"swap": {"channel": 0}}]}
    calc._embedded_alternatives = ["second", "third"]
    energies = {"primary": -1.0, "second": -3.0, "third": -2.0}
    ran = []

    def solved(reference, initial_parameters, callback):
        ran.append(reference._model)
        return types.SimpleNamespace(energy_hartree=energies[reference._model], model=reference._model)

    calc._quantum = solved
    reference = Reference()
    result = calc._quantum_over_candidates(reference, None, None)
    # The winner ran in the middle, so it runs again last: the solver state is its own.
    assert ran == ["primary", "second", "third", "second"] and result.model == "second"
    assert [c["energy"] for c in calc._embedded["candidates"]] == [-1.0, -3.0, -2.0]
    assert [c.get("selected", False) for c in calc._embedded["candidates"]] == [False, True, False]
    calc._embedded, ran[:] = None, []
    calc._quantum_over_candidates(Reference(), None, None)
    assert ran == ["primary"]
