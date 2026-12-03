"""The quantum methods on a crystal through ``Mandacaru``: supercell, refusals, k-resolved views.

``vqe``, ``adapt-vqe``, ``vasqa`` and ``valsqa`` on a structure with a periodic axis solve the
Born-von Karman supercell of a Gamma-centered ``kpts`` mesh with the lattice-summed Hamiltonian
built in Rust
(``molecular::periodic``) and report the energy per primitive cell. The unfolded mean-field
bands, the Lehmann spectral function and the tetrahedron density of states are native too
(their numerical gates are in ``crates/mandacaru-core/tests/{molecular_periodic,spectral,
tetrahedron}.rs``); here they are checked through the calculator, on a two-cell hydrogen chain
(4 qubits, well under a second per calculation).
"""

import functools
import json
from functools import reduce

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru, _native
from mandacaru.units import HARTREE_TO_EV
from mandacaru.utils import parse_output

SLSQP = {"method": "SLSQP", "maxiter": 1000, "tol": 1e-12}
GAMMA2 = {"size": (2, 1, 1), "gamma": True}
#: These runs pin the real supercell orbitals; the default is crystal_orbitals="k-space".
REAL = {"crystal_orbitals": "real-space"}
PAULIS = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
          "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}


def chain(a=2.0):
    """One H per primitive cell, 10 Angstrom of vacuum transversely."""
    return Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.diag([a, 10.0, 10.0]),
                 pbc=[True, False, False])


@functools.lru_cache(maxsize=None)
def solved(method="vqe", size=(2, 1, 1), seed=None):
    atoms = chain()
    extra = {} if seed is None else {"seed": seed}
    atoms.calc = Mandacaru(method=method, basis="HAO", grid_spacing=0.35,
                           mapping="jordan_wigner", kpts={"size": size, "gamma": True},
                           optimizer=SLSQP, trace=False, **REAL, **extra)
    atoms.get_potential_energy()
    return atoms


def exact_per_cell(calc, electrons, cells):
    """Exact ground state of the run's qubit Hamiltonian in its electron-number sector."""
    n = calc.problem.num_qubits
    h = sum((re + 1j * im) * reduce(np.kron, [PAULIS[c] for c in label])
            for label, re, im in calc.problem.hamiltonian_terms)
    sector = [i for i in range(2 ** n) if bin(i).count("1") == electrons]
    return np.linalg.eigvalsh(h[np.ix_(sector, sector)])[0] * HARTREE_TO_EV / cells


class TestTheSupercellHamiltonian:
    def test_the_grid_is_periodic_and_commensurate(self):
        calc = solved().calc
        grid = calc.integrals.grid
        assert grid.periodic
        # round(2.0 / 0.35) = 6 nodes per primitive cell, two cells.
        assert grid.shape[0] == 12

    @pytest.mark.parametrize("method", ["vqe", "adapt-vqe"])
    def test_the_two_cell_energy_is_pinned(self, method):
        """Measured 2026-11-10: -13.382786723210 eV per cell for both solvers, the exact
        ground state of the band-limited supercell Hamiltonian. It was -12.422242881249 on
        the point-sampled Hamiltonian, which reproduced the removed periodic engine and depended
        on where the atom sat on the grid.
        """
        energy = solved(method).get_potential_energy()
        assert energy == pytest.approx(-13.382786723210, abs=1e-7)

    def test_the_variational_energy_is_the_exact_ground_state_at_four_qubits(self):
        calc = solved().calc
        assert calc.results["energy"] == pytest.approx(exact_per_cell(calc, 2, 2), abs=1e-8)

    def test_it_is_not_the_isolated_cluster(self):
        """The lattice sums differ from the box: the isolated cluster gave -12.0319 eV per cell."""
        assert abs(solved().get_potential_energy() - -12.031915584357828) > 0.3


class TestTheOptionChecks:
    @pytest.mark.parametrize("name", ["bloch-vqe", "bloch-adapt-vqe", "bloch-vasqa",
                                      "bloch-valsqa"])
    def test_a_bloch_name_is_not_a_method_and_names_the_plain_one(self, name):
        with pytest.raises(ValueError, match=f"use method='{name[6:]}'"):
            Mandacaru(method=name)

    def test_noncollinear_initial_moments_are_refused_by_name_not_dropped(self):
        """The supercell takes one moment per atom; a vector per atom used to be passed on as
        zeros, so the run converged to the nonmagnetic state with no error."""
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=np.diag([2.0, 6, 6]),
                      pbc=[True, False, False])
        atoms.set_initial_magnetic_moments([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        atoms.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.4, trace=False, **REAL)
        with pytest.raises(NotImplementedError, match="noncollinear initial moments"):
            atoms.get_potential_energy()

    @pytest.mark.parametrize("method", ["vqe", "adapt-vqe", "vasqa", "valsqa"])
    def test_a_crystal_without_kpts_runs_at_gamma(self, method):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=np.diag([2.0, 6, 6]),
                      pbc=[True, False, False])
        extra = {"seed": 0} if method in ("vasqa", "valsqa") else {}
        atoms.calc = Mandacaru(method=method, basis="HAO", grid_spacing=0.4, trace=False,
                               **REAL, **extra)
        atoms.get_potential_energy()
        assert np.allclose(atoms.calc.kpoints, [[0, 0, 0]])
        assert atoms.calc.integrals.grid.periodic

    @pytest.mark.parametrize("method", ["vqe", "adapt-vqe", "vasqa", "valsqa"])
    def test_k_space_orbitals_run_and_match_real_space(self, method):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        extra = {"max_steps": 16, "max_length": 4, "seed": 2} if method in ("vasqa", "valsqa") else {}
        calc_k = Mandacaru(method=method, basis="HAO", grid_spacing=0.45, kpts=GAMMA2,
                           optimizer=SLSQP, trace=False, **extra)
        assert calc_k._crystal_orbitals == "k-space"
        atoms.calc = calc_k
        e_k = atoms.get_potential_energy()
        spectral = calc_k.get_spectral_function(eta=0.1)
        assert np.allclose(spectral.sum_rule, 1.0, atol=1e-10)

        atoms_real = atoms.copy()
        atoms_real.calc = Mandacaru(method=method, basis="HAO", grid_spacing=0.45, kpts=GAMMA2,
                                    optimizer=SLSQP, trace=False, **REAL, **extra)
        e_real = atoms_real.get_potential_energy()
        assert len(calc_k.problem.pool_labels) < len(atoms_real.calc.problem.pool_labels)
        tol = 5e-2 if method in ("vasqa", "valsqa") else 1e-6
        assert e_k == pytest.approx(e_real, abs=tol)

    def test_k_space_active_space_and_double_factorized_run(self):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        atoms.calc = Mandacaru(
            method="vasqa",
            basis="HAO",
            grid_spacing=0.45,
            kpts=GAMMA2,
            active_space={"orbitals": 3, "frozen": [0], "symmetry": True},
            two_body={"representation": "double-factorized", "truncation": 1e-8},
            max_steps=8,
            max_length=4,
            seed=1,
            trace=False,
        )
        e = atoms.get_potential_energy()
        assert np.isfinite(e)
        assert atoms.calc.problem.n_spatial_orbitals == 3

    def test_an_unknown_crystal_orbitals_value_raises(self):
        with pytest.raises(ValueError, match="crystal_orbitals"):
            Mandacaru(method="vqe", crystal_orbitals="momentum")

    def test_crystal_orbitals_is_refused_on_a_molecule(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6])
        atoms.calc = Mandacaru(method="vqe", basis="HAO", trace=False, **REAL)
        with pytest.raises(ValueError, match="crystal_orbitals applies to a crystal"):
            atoms.get_potential_energy()

    @pytest.mark.parametrize("method", ["rhf", "dft", "subspace-vqe"])
    def test_crystal_orbitals_is_refused_by_a_method_without_it(self, method):
        with pytest.raises(ValueError, match="does not use"):
            Mandacaru(method=method, **REAL)

    def test_a_shifted_mesh_is_refused(self):
        atoms = chain()
        atoms.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.35, kpts=(2, 1, 1),
                               trace=False, **REAL)
        with pytest.raises(ValueError, match="Gamma"):
            atoms.get_potential_energy()

    def test_an_odd_monkhorst_pack_mesh_contains_gamma(self):
        atoms = chain()
        atoms.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.35, kpts=(3, 1, 1),
                               trace=False, **REAL)
        atoms.get_potential_energy()
        assert len(atoms.calc.kpoints) == 3

    @pytest.mark.parametrize("options, error, match", [
        ({"basis": {"name": "UPAW-LCAO", "size": "SZ"}}, NotImplementedError, "UPAW-LCAO"),
        ({"kinetic": "fd"}, ValueError, "spectral"),
        ({"precision": "float32"}, ValueError, "float64"),
    ])
    def test_unsupported_supercell_options_raise(self, options, error, match):
        atoms = chain()
        atoms.calc = Mandacaru(method="vqe", kpts=GAMMA2, trace=False, **REAL,
                               **{"basis": "HAO", **options})
        with pytest.raises(error, match=match):
            atoms.get_potential_energy()

    def test_a_mesh_along_the_vacuum_is_refused(self):
        atoms = chain()
        atoms.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.35,
                               kpts={"size": (2, 2, 1), "gamma": True}, trace=False, **REAL)
        with pytest.raises(ValueError, match="not periodic"):
            atoms.get_potential_energy()

    def test_a_charged_cell_runs_cleanly(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=np.diag([2.0, 6, 6]),
                      pbc=[True, False, False])
        atoms.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.4, charge=1,
                               trace=False, **REAL)
        energy = atoms.get_potential_energy()
        assert np.isfinite(energy)

    @pytest.mark.parametrize("method", ["subspace-vqe", "subspace-adapt-vqe"])
    def test_a_method_without_a_periodic_form_is_refused_on_a_crystal(self, method):
        atoms = chain()
        atoms.calc = Mandacaru(method=method, basis="HAO", grid_spacing=0.35, trace=False)
        with pytest.raises(ValueError, match="no periodic form"):
            atoms.get_potential_energy()


class TestTheArchitectureSearches:
    """VASQA and VALSQA on the same supercell: the Markov chain over ansatz architectures, and
    the chain with a learned proposal. Measured 2026-11-10 on seeds 0-4: every run of both
    methods reaches the exact ground state of the 2-cell (4 qubits) and the 3-cell (6 qubits)
    chain; at 4 cells (8 qubits, fermionic pool) all ten runs give -11.26294664 eV per cell, a
    spread of 1.8e-15 eV. Re-measured on the band-limited Hamiltonian (2026-11-10): VASQA seeds
    0-4 give -12.382599787021714 eV per cell at 4 cells, spread 1e-15 eV."""

    @pytest.mark.parametrize("method", ["vasqa", "valsqa"])
    @pytest.mark.parametrize("seed", [0, 3])
    def test_the_two_cell_chain_reaches_the_exact_ground_state(self, method, seed):
        calc = solved(method, seed=seed).calc
        assert calc.results["energy"] == pytest.approx(exact_per_cell(calc, 2, 2), abs=1e-8)
        assert calc.results["energy"] == pytest.approx(-13.382786723210, abs=1e-7)

    @pytest.mark.parametrize("method", ["vasqa", "valsqa"])
    def test_the_three_cell_chain_reaches_the_exact_ground_state(self, method):
        calc = solved(method, size=(3, 1, 1), seed=1).calc
        assert calc.results["energy"] == pytest.approx(exact_per_cell(calc, 3, 3), abs=1e-8)

    def test_the_spectral_function_reads_the_searched_state(self):
        spectral = solved("vasqa", seed=3).calc.get_spectral_function()
        assert np.allclose(spectral.sum_rule, 1.0, atol=1e-12)
        assert spectral.gap > 0

    def test_valsqa_without_a_trained_model_says_so(self, monkeypatch):
        monkeypatch.delenv("MANDACARU_PROPOSAL_DATA", raising=False)
        result = solved("valsqa", seed=0).calc.result
        assert not result.proposal_ready
        assert "no trained proposal model" in result.proposal_reason

    def test_valsqa_reads_the_trained_model_of_its_store(self, tmp_path, monkeypatch):
        from mandacaru.analysis.proposals import ProposalModel, fit

        store = tmp_path / "store"
        model = fit(store / "empty", fractions=(1.,), parallelization={"threads": 1})
        value = json.loads(model.native_json)
        value["ready"] = True
        value["mixing"] = .3
        ProposalModel(json.dumps(value)).save(store / "proposal_model.npz")
        monkeypatch.setenv("MANDACARU_PROPOSAL_DATA", str(store))
        atoms = chain()
        atoms.calc = Mandacaru(method="valsqa", basis="HAO", grid_spacing=0.35, seed=2,
                               mapping="jordan_wigner", kpts=GAMMA2, optimizer=SLSQP,
                               record=False, trace=False, **REAL)
        energy = atoms.get_potential_energy()
        assert atoms.calc.result.proposal_ready
        assert energy == pytest.approx(exact_per_cell(atoms.calc, 2, 2), abs=1e-8)

    def test_subspace_vasqa_solves_crystal_and_excited_spectral_function(self):
        atoms = chain()
        atoms.calc = Mandacaru(method="subspace-vasqa", basis="HAO", grid_spacing=0.35,
                               mapping="jordan_wigner", kpts=GAMMA2, num_states=2,
                               weights=[0.7, 0.3], max_steps=12, max_length=4, seed=5,
                               trace=False, **REAL)
        atoms.get_potential_energy()
        result = atoms.calc.result
        assert len(result.energies) == 2 and result.energies[0] <= result.energies[1] + 1e-12
        sf0 = atoms.calc.get_spectral_function(root=0)
        sf1 = atoms.calc.get_spectral_function(root=1)
        assert np.allclose(sf0.sum_rule, 1.0, atol=1e-12)
        assert np.allclose(sf1.sum_rule, 1.0, atol=1e-12)
        assert sf1.values.shape == sf0.values.shape

    def test_vasqa_checkpoint_resumes_identically(self, tmp_path):
        atoms = chain()
        ckpt = tmp_path / "vasqa_ckpt.json"
        common = dict(method="vasqa", basis="HAO", grid_spacing=0.35, mapping="jordan_wigner",
                      kpts=GAMMA2, optimizer=SLSQP, max_length=4, temperature=0.25, seed=7,
                      trace=False, **REAL)
        c_full = Mandacaru(max_steps=6, **common)
        r_full = c_full.run(atoms)
        c1 = Mandacaru(max_steps=3, checkpoint=str(ckpt), **common)
        c1.run(atoms)
        c2 = Mandacaru(max_steps=6, resume=str(ckpt), **common)
        r2 = c2.run(atoms)
        assert r2.energy_hartree == pytest.approx(r_full.energy_hartree, abs=1e-12)
        assert r2.final_energy == pytest.approx(r_full.final_energy, abs=1e-12)
        assert r2.operators == r_full.operators

    def test_native_bloch_model_k_space_matches_real_space_and_prunes_pool(self):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        with Mandacaru(
            method="vasqa",
            basis="HAO",
            grid_spacing=0.45,
            mapping="jordan_wigner",
            kpts=GAMMA2,
            max_steps=16,
            max_length=4,
            seed=1,
            trace=False,
            **REAL,
        ) as calc:
            atoms.calc = calc
            atoms.get_potential_energy()
            real_prob = calc.result._problem
            bloch_model, mesh, orbital_k = calc.native_reference.bloch_model()
            assert tuple(mesh) == (2, 1, 1)
            assert len(orbital_k) == 4
            bloch_full = bloch_model.problem(
                mapping="jordan_wigner", sparse=False, include_singles=True
            )
            bloch_prob = bloch_full.with_momentum(mesh, orbital_k)
            assert len(bloch_prob.pool_labels) < len(real_prob.pool_labels)
            res_bloch = bloch_prob.search(max_steps=16, max_length=4, seed=3)
            assert res_bloch["energy_ha"] == pytest.approx(calc.result.energy_hartree, abs=5e-3)

    def test_native_bloch_model_k_space_mp2_preserves_momentum(self):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        with Mandacaru(
            method="vqe",
            atoms=atoms,
            basis="HAO",
            grid_spacing=0.45,
            kpts=GAMMA2,
            active_space={"method": "mp2", "orbitals": 3},
            trace=False,
        ) as calc:
            atoms.calc = calc
            atoms.get_potential_energy()
            bloch_model = calc.result.hamiltonian
            _, mesh, orbital_k = calc.native_reference.bloch_model(
                json.dumps({"method": "mp2", "orbitals": 3})
            )
            assert tuple(mesh) == (2, 1, 1)
            assert len(orbital_k) == 3
            occs = bloch_model.selection_occupations
            assert occs is not None
            assert np.all((occs >= -1e-12) & (occs <= 2.0 + 1e-12))
            # Check momentum conservation on the two-body tensor (< 1e-12 leak).
            g = bloch_model.two_body
            for p in range(3):
                for q in range(3):
                    for r in range(3):
                        for s in range(3):
                            conserves = all(
                                (orbital_k[p][a] + orbital_k[q][a] - orbital_k[r][a] - orbital_k[s][a]) % mesh[a] == 0
                                for a in range(3)
                            )
                            if not conserves:
                                assert abs(g[p, q, r, s]) < 1e-12


class TestTheUnfoldedMeanField:
    def test_the_mesh_points_are_gamma_and_the_zone_boundary(self):
        k = solved().calc.kpoints
        assert np.allclose(k, [[0, 0, 0], [0.5, 0, 0]])
        assert np.allclose(solved().calc.get_ibz_k_points(), k)

    def test_the_band_at_the_mesh_points_is_the_supercell_spectrum(self):
        """Born-von Karman identity through the calculator."""
        calc = solved().calc
        band = calc.band_structure(path="GX", npoints=5)
        assert band.energies.shape == (1, 5, 1)
        levels = np.sort(calc.native_reference.mo_energies) * HARTREE_TO_EV
        assert band.energies[0, 0, 0] == pytest.approx(levels[0], abs=1e-8)
        assert band.energies[0, -1, 0] == pytest.approx(levels[1], abs=1e-8)
        # One electron per cell: the Fermi level is the k = 0 level.
        assert calc.get_fermi_level() == pytest.approx(levels[0], abs=1e-8)

    def test_the_tetrahedron_density_holds_the_band_and_the_projection_adds_up(self):
        calc = solved().calc
        axis = np.linspace(-15.0, 15.0, 30001)
        energies, dos = calc.dos(energies=axis, kpts=(24, 1, 1), integration="tetrahedron")
        # One band per cell, two spins: the density integrates to 2. The linear interpolation
        # of a 1-D band has steps at the mesh energies, which the trapezoid rule on a 1 meV axis
        # resolves to 7e-4 (measured).
        assert np.trapezoid(dos, energies) == pytest.approx(2.0, abs=2e-3)
        _, pdos = calc.pdos(energies=axis, kpts=(24, 1, 1), integration="tetrahedron")
        assert list(pdos) == [(0, 0)]
        assert np.allclose(sum(pdos.values()), dos, atol=1e-10)

    def test_a_gaussian_pdos_of_unfolded_bands_is_refused(self):
        with pytest.raises(NotImplementedError, match="tetrahedron"):
            solved().calc.pdos()


class TestTheSpectralFunction:
    @pytest.fixture(scope="class")
    def spectral(self):
        return solved().calc.get_spectral_function(eta=0.1)

    def test_the_sum_rule_holds_for_every_channel(self, spectral):
        assert spectral.sum_rule.shape == (2, 1, 2)
        assert np.allclose(spectral.sum_rule, 1.0, atol=1e-12)

    def test_its_ground_energy_is_the_variational_energy(self, spectral):
        calc = solved().calc
        assert spectral.ground_energy == pytest.approx(2 * calc.results["energy"], abs=1e-9)

    def test_the_state_is_gapped_and_the_bands_follow_the_poles(self, spectral):
        assert spectral.gap > 0
        assert spectral.removal_edge < spectral.chemical_potential < spectral.addition_edge
        # the engine's own midpoint and difference, in eV
        assert spectral.chemical_potential == pytest.approx(
            0.5 * (spectral.removal_edge + spectral.addition_edge), abs=1e-12)
        assert spectral.gap == pytest.approx(spectral.addition_edge - spectral.removal_edge, abs=1e-12)
        bands = solved().calc.bands()
        assert bands.shape == (2, 1)
        # k = 0 is occupied (its strongest pole is a removal), k = 1/2 empty.
        assert bands[0, 0] <= spectral.removal_edge + 1e-9
        assert bands[1, 0] >= spectral.addition_edge - 1e-9
        weights = solved().calc.band_weights()
        assert np.all((weights > 0.5) & (weights <= 1 + 1e-12))

    def test_the_broadened_trace_is_a_density(self, spectral):
        assert spectral.values.shape == (2, len(spectral.energies))
        assert np.all(spectral.values >= 0)

    def test_an_off_mesh_point_is_refused(self):
        with pytest.raises(ValueError, match="commensurate"):
            solved().calc.get_spectral_function(kpoints=[[0.25, 0, 0]])

    def test_an_active_space_is_refused(self):
        atoms = chain()
        atoms.calc = Mandacaru(method="vqe", basis={"name": "HAO", "virtual_orbitals": 1},
                               grid_spacing=0.35, kpts=GAMMA2, optimizer=SLSQP,
                               active_space={"orbitals": 2}, trace=False, **REAL)
        atoms.get_potential_energy()
        with pytest.raises(ValueError, match="full orbital space"):
            atoms.calc.get_spectral_function()


def lih_chain(active, **options):
    """LiH chain (a = 3.2 A, H off the axis) on three k-points: its +-k states are exactly
    degenerate pairs (a Li 1s pair and a sigma pair occupied, the lowest virtual pair at orbitals
    6 and 7), and a periodic grid has no deterministic frame for them."""
    atoms = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [1.45, 0.05, 0.0]],
                  cell=np.diag([3.2, 6.0, 6.0]), pbc=[True, False, False])
    atoms.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.3,
                           kpts={"size": (3, 1, 1), "gamma": True}, active_space=active,
                           optimizer=SLSQP, parallelization={"threads": 1}, **REAL, **options)
    return atoms


#: The three occupied sigma orbitals and one member of the degenerate virtual pair.
SPLIT = {"orbitals": 4, "frozen": [0, 1, 2]}
#: The same with the whole pair.
WHOLE = {"orbitals": 5, "frozen": [0, 1, 2]}


class TestADegenerateGroupSplitByTheActiveSpace:
    """The split-group guard (``MeanField::split_groups``; owner 2026-11-12, Q6): a force is
    refused by name, an energy run warns in the ``[ACTIVE SPACE]`` block. Before the guard the
    finite-difference force of ``SPLIT`` was not a derivative: net force (-0.0162, 0.0144,
    0.0018) eV/A, the H y component 0.01503, 0.01094, 0.00380 eV/A at 0.53, 2 and 4 mA, and a
    nonzero z force across the mirror plane z = 0."""

    def test_the_force_is_refused_by_name(self):
        atoms = lih_chain(SPLIT, trace=False)
        with pytest.raises(NotImplementedError,
                           match="splits 1 exactly degenerate orbital group"):
            atoms.get_forces()

    def test_the_energy_run_warns_in_the_active_space_block(self, tmp_path):
        from mandacaru.utils.logging import parse_output

        log = tmp_path / "split.log"
        atoms = lih_chain(SPLIT, trace=False, txt=str(log))
        atoms.get_potential_energy()
        warning = parse_output(str(log))["active_space"]["warning"]
        assert "splits 1 exactly degenerate orbital group" in warning
        # The fourth active orbital is one member of the virtual +-k pair (orbitals 6 and 7).
        assert "orbital energy" in warning and "active [6] deleted [7]" in warning

    def test_a_whole_group_runs_and_its_force_sums_to_zero(self, tmp_path):
        """Measured 2026-11-12 (finite differences, 1 mBohr): H (2.9484749, 0.0067956, 0)
        eV/A, net force 2e-10."""
        from mandacaru.utils.logging import parse_output

        log = tmp_path / "whole.log"
        atoms = lih_chain(WHOLE, trace=False, txt=str(log))
        forces = atoms.get_forces()
        assert np.abs(forces.sum(axis=0)).max() < 1e-7
        assert forces[1, 0] == pytest.approx(2.9484749, abs=5e-5)
        assert abs(forces[1, 2]) < 1e-7
        assert "warning" not in parse_output(str(log))["active_space"]


def paw_h2_chain(method="vqe", size=(2, 1, 1), **options):
    """An H2 chain (bond 0.74 A along the axis, H off it by 0.05 A) of period 3 A on PAW-LCAO:
    SZ, four supercell orbitals on two cells (8 qubits)."""
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.05, 0.0]],
                  cell=np.diag([3.0, 6.0, 6.0]), pbc=[True, False, False])
    atoms.calc = Mandacaru(method=method, basis="PAW-LCAO", grid_spacing=0.2,
                           mapping="jordan_wigner", kpts={"size": size, "gamma": True},
                           optimizer=SLSQP, trace=False, **REAL, **options)
    return atoms


@functools.lru_cache(maxsize=None)
def paw_solved(method="vqe"):
    atoms = paw_h2_chain(method)
    atoms.get_potential_energy()
    return atoms


class TestThePawLcaoSupercell:
    """Stage 4c of the Bloch methods (``BLOCH_VQE_PLAN.md`` 4.7): the PAW-LCAO supercell built from
    the crystal setup (``molecular::periodic::paw``) through the calculator. Its Rust gates (the
    Born-von Karman identity S4-1, the unfolding S4-2, the molecular limit S4-3, the placement
    S4-5) are in ``crates/mandacaru-core/tests/molecular_paw_supercell.rs``."""

    @pytest.mark.parametrize("method, tolerance", [("adapt-vqe", 1e-7), ("vqe", 1e-5)])
    def test_the_variational_energy_is_the_exact_ground_state_at_eight_qubits(self, method,
                                                                               tolerance):
        """S4-7: the solvers reach the exact ground state of the supercell's qubit Hamiltonian
        (eV per cell); ADAPT to the optimizer's tolerance, the fixed UCCSD ansatz of ``vqe`` to its
        own limit at four electrons in eight spin orbitals (2.0e-6 eV above, measured 2026-11-15)."""
        calc = paw_solved(method).calc
        assert calc.problem.num_qubits == 8
        assert calc.results["energy"] == pytest.approx(exact_per_cell(calc, 4, 2),
                                                       abs=tolerance)

    def test_the_spectral_function_keeps_its_sum_rule(self):
        """S4-7: the Lehmann spectral function of the correlated supercell state."""
        spectral = paw_solved().calc.get_spectral_function(eta=0.1)
        assert np.allclose(spectral.sum_rule, 1.0, atol=1e-12)
        assert spectral.ground_energy == pytest.approx(
            2 * paw_solved().calc.results["energy"], abs=1e-9)

    def test_the_analytic_force_sums_to_the_egg_box_and_is_the_energy_derivative(self):
        """S4-6 and Bloch-VQE stage 6b: the calculator's force on the PAW supercell is analytic
        (the Rust gradient of the energy per cell, the Z-vector included). It sums to the slope of
        the grid's egg box (the point-sampled basis moving against the grid: the central
        differences it replaced measured 7.3e-5 eV/A on this cell at grid_spacing 0.2 A, F_x(H 0)
        -5.897530 and F_x(H 1) 5.897603; the plan's 1e-6 eV/A is not reached) and equals the
        Richardson extrapolation of independent central differences of ``get_potential_energy``
        at 2 and 4 mA."""
        atoms = paw_h2_chain()
        forces = atoms.get_forces()
        assert atoms.calc.result.force_details["scheme"] == "analytic"
        for axis in range(3):
            assert forces[0][axis] == pytest.approx(-forces[1][axis], abs=1e-4)
        central = []
        for step in (0.002, 0.004):
            energies = []
            for sign in (1.0, -1.0):
                moved = atoms.copy()
                moved.positions = [[x + (sign * step if (i, a) == (1, 0) else 0.0)
                                    for a, x in enumerate(row)]
                                   for i, row in enumerate(atoms.positions.tolist())]
                moved.calc = paw_h2_chain().calc
                energies.append(moved.get_potential_energy())
            central.append((energies[1] - energies[0]) / (2 * step))
        assert forces[1][0] == pytest.approx((4 * central[0] - central[1]) / 3, abs=2e-5)

    def test_the_run_log_of_a_supercell_quantum_run_has_its_basis_block(self, tmp_path):
        """A PAW-LCAO supercell quantum run writes its run log: the ``[BASIS]`` block comes from
        the supercell the engine built (the molecular route's radial tables do not exist here; a
        run with ``txt=`` once raised in the basis report)."""
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.05, 0.0]],
                      cell=np.diag([3.0, 6.0, 6.0]), pbc=[True, False, False])
        log = tmp_path / "chain.txt"
        atoms.calc = Mandacaru(method="adapt-vqe", basis="PAW-LCAO", grid_spacing=0.2,
                               mapping="jordan_wigner", kpts={"size": (2, 1, 1), "gamma": True},
                               txt=str(log), **REAL)
        atoms.get_potential_energy()
        text = log.read_text()
        basis = text[text.index("[BASIS]"):text.index("[ELECTRONS]")]
        assert "supercell: 2 x 1 x 1" in basis
        assert "basis_functions: 4" in basis

    def test_an_active_space_that_cuts_a_degenerate_pair_is_refused_for_forces(self):
        """S4-7: the split-group guard on a +-k cut of the PAW supercell (LiH, three cells)."""
        atoms = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [1.6, 0.05, 0.0]],
                      cell=np.diag([3.2, 6.0, 6.0]), pbc=[True, False, False])
        atoms.calc = Mandacaru(method="vqe", basis="PAW-LCAO", grid_spacing=0.25,
                               kpts={"size": (3, 1, 1), "gamma": True},
                               active_space={"orbitals": 3, "frozen": [0, 1]},
                               optimizer=SLSQP, trace=False, **REAL)
        with pytest.raises(NotImplementedError, match="exactly degenerate orbital group"):
            atoms.get_forces()

    @pytest.mark.parametrize("case", ["LiH (3,1,1)", "Si 2x1x1 SZ"])
    def test_the_supercell_run_streams_its_pair_densities(self, case):
        """S4-8: every engine allocation is reserved through the calculation's context, and the
        pair densities are streamed per Cholesky column. So the reserved peak of the supercell
        run stays under the plan's 2 GB ceiling and under the crystal's own DFT run at Gamma plus
        what one stored copy of the pair densities (``m^2 P 16`` bytes) would add. Measured
        2026-11-15: 25.0 MB against 28.8 MB (LiH), 26.0 MB against 46.3 MB (Si)."""
        from ase.build import bulk

        if case.startswith("LiH"):
            def cell():
                return Atoms("LiH", positions=[[0.0, 0.0, 0.0], [1.6, 0.0, 0.0]],
                             cell=np.diag([3.2, 6.0, 6.0]), pbc=[True, False, False])
            size, active = (3, 1, 1), {"orbitals": 4, "frozen": [0, 1]}
        else:
            def cell():
                return bulk("Si", "diamond", a=5.43)
            size, active = (2, 1, 1), {"orbitals": 4, "frozen": [0, 1, 2, 3, 4, 5]}
        common = dict(basis="PAW-LCAO", grid_spacing=0.25, trace=False)
        crystal = cell()
        crystal.calc = Mandacaru(method="dft", xc="lda", kpts={"size": (1, 1, 1), "gamma": True},
                                 **common)
        crystal.get_potential_energy()
        supercell = cell()
        supercell.calc = Mandacaru(method="vqe", kpts={"size": size, "gamma": True},
                                   active_space=active, **common, **REAL)
        supercell.get_potential_energy()
        calc = supercell.calc
        m = _native.integrals_report(calc.integrals)["n_orbitals"]
        points = reduce(lambda a, b: a * b, calc.integrals.grid.shape)
        peak = calc.context.memory_peak_bytes
        stored = m * m * points * 16
        print(f"{case}: m {m}, P {points}; reserved peak {peak / 1e6:.1f} MB, crystal DFT "
              f"{crystal.calc.context.memory_peak_bytes / 1e6:.1f} MB, stored pairs "
              f"{stored / 1e6:.1f} MB")
        assert peak < 2 << 30
        assert peak < crystal.calc.context.memory_peak_bytes + stored

    def test_the_hao_supercell_orders_the_bond_force_the_same_way(self):
        """S4-4, a report: PAW-LCAO (``lda-sr``) and HAO differ by dataset and basis, so only the
        sign of the bond force of the H2 chain is gated; the two forces are printed."""
        paw = paw_h2_chain().get_forces()
        atoms = paw_h2_chain()
        atoms.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.2,
                               mapping="jordan_wigner", kpts=GAMMA2, optimizer=SLSQP,
                               trace=False, **REAL)
        hao = atoms.get_forces()
        print(f"H2 chain bond force F_x(H 1): PAW-LCAO {paw[1][0]:+.6f}, HAO {hao[1][0]:+.6f} eV/A")
        assert (paw[1][0] > 0) == (hao[1][0] > 0)

    def test_exact_circuit_device_forces_match_analytic_state_vector(self):
        """Stage 6c: exact (noiseless) circuit execution on a PAW-LCAO supercell computes
        analytic crystal forces folded back to the primitive cell, matching state-vector
        analytic forces to < 1e-6 eV/A and satisfying the translational sum rule."""
        common = dict(
            method="vqe",
            basis="PAW-LCAO",
            grid_spacing=0.25,
            mapping="jordan_wigner",
            kpts=GAMMA2,
            active_space={"orbitals": 2, "frozen": [0]},
            optimizer=SLSQP,
            trace=False,
            **REAL,
        )
        atoms_sv = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.05, 0.0]],
                         cell=np.diag([3.0, 6.0, 6.0]), pbc=[True, False, False])
        atoms_sv.calc = Mandacaru(**common)
        f_sv = atoms_sv.get_forces()

        atoms_dev = atoms_sv.copy()
        atoms_dev.calc = Mandacaru(execute_circuits=True, **common)
        f_dev = atoms_dev.get_forces()

        assert f_dev.shape == (2, 3)
        assert atoms_dev.calc.result.force_details["density_matrices"] == "measured on the device"
        assert np.allclose(f_dev, f_sv, atol=1e-6)
        assert np.abs(f_dev.sum(axis=0)).max() < 1e-3

    def test_finite_shot_device_forces_run_cleanly_on_paw_supercell(self):
        """Stage 6c: finite-shot PAW-LCAO crystal forces on a (2, 1, 1) supercell run without
        raising and return finite primitive-cell forces with device force_details. The
        transverse cell is 8 A: the force costs 22 s in a 4.5 A box and 13 s from 6 A on
        (grid spacing, shots and threads leave it unchanged)."""
        atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]],
                      cell=np.diag([2.2, 8.0, 8.0]), pbc=[True, False, False])
        atoms.calc = Mandacaru(
            method="adapt-vqe",
            pool="qubit",
            max_iterations=1,
            basis="PAW-LCAO",
            grid_spacing=0.35,
            mapping="jordan_wigner",
            kpts=GAMMA2,
            shots=512,
            backend_options={"seed": 7},
            optimizer={"method": "COBYLA", "maxiter": 4},
            measurement_budget={"circuit_instances": 5000},
            parallelization={"threads": 1},
            trace=False,
            **REAL,
        )
        forces = atoms.get_forces()
        assert forces.shape == (1, 3)
        assert np.all(np.isfinite(forces))
        details = atoms.calc.result.force_details
        assert details["scheme"] == "analytic"
        assert details["density_matrices"] == "measured on the device"
        assert details["gradient_error_ha_per_bohr"] is None or (
            np.asarray(details["gradient_error_ha_per_bohr"]).shape == (1, 3)
            and np.all(np.isfinite(details["gradient_error_ha_per_bohr"]))
        )

    def test_circuit_forces_are_still_refused_for_hao_and_kspace_paw(self):
        """HAO circuit forces (finite differences need state vectors) and PAW k-space circuit
        forces (complex Bloch orbitals) remain refused before any work."""
        hao = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                    cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        hao.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.4,
                             execute_circuits=True, trace=False, **REAL)
        with pytest.raises(NotImplementedError, match="HAO or Gaussian"):
            hao.get_forces()

        paw_k = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([3.0, 6.0, 6.0]), pbc=[True, False, False])
        paw_k.calc = Mandacaru(method="vqe", basis="PAW-LCAO", grid_spacing=0.25,
                               execute_circuits=True, crystal_orbitals="k-space", trace=False)
        with pytest.raises(NotImplementedError, match="real-space"):
            paw_k.get_forces()


def spin_orbit_chain(method="adapt-vqe", size=(1, 1, 1), **options):
    """An HCl chain (bond 1.275 A, period 3.7 A) on the fully relativistic LDA set: Cl 3s 3p and
    H 1s per cell, ten spinors per cell (ten qubits at Gamma)."""
    atoms = Atoms("ClH", positions=[[0.0, 0.0, 0.0], [1.275, 0.05, 0.0]],
                  cell=np.diag([3.7, 6.0, 6.0]), pbc=[True, False, False])
    atoms.calc = Mandacaru(
        method=method, grid_spacing=0.25, kpts={"size": size, "gamma": True}, trace=False,
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "lda-fr"},
        **{"crystal_orbitals": "real-space", **options})
    return atoms


class TestTheSpinOrbitPawSupercell:
    """A quantum method on a spin-orbit crystal: the PAW-LCAO supercell folds the crystal's
    spin-orbit term and its reference is generalized Hartree-Fock. Its Rust gates (the fold against
    the crystal's own term at every mesh point, the Born-von Karman identity of the spinor energy,
    ADAPT-VQE against exact diagonalization, the term against the molecule's) are in
    ``crates/mandacaru-core/tests/molecular/molecular_paw_supercell_spinor.rs``."""

    def test_adapt_vqe_reaches_the_exact_level_of_the_spinor_model(self):
        """The default pool of ``adapt-vqe`` is ``spin-orbit-generalized`` and the model is a
        spinor one; the energy (Hartree) is the lowest level of the same operator in the
        total-electron-number sector. The active space is the highest occupied and the lowest
        empty Kramers pair (four qubits, three core pairs frozen): the exact level of the full
        ten-qubit model costs 30 s of dense diagonalization in the test, and the Rust gate
        ``adapt_vqe_on_the_supercells_spinor_model_reaches_the_exact_level`` of
        ``crates/mandacaru-core/tests/molecular/molecular_paw_supercell_spinor.rs`` checks that
        one, for both spin-orbit pools. ADAPT-VQE must also leave the reference determinant."""
        atoms = spin_orbit_chain(
            convergence={"gradient": 1e-7, "energy": 1e-9}, max_iterations=80,
            active_space={"frozen": [0, 1, 2], "orbitals": 2})
        atoms.get_potential_energy()
        calc = atoms.calc
        model = calc.result.hamiltonian
        assert model.spinor and calc._pool == "spin-orbit-generalized"
        assert calc.problem.num_qubits == 4
        exact = exact_per_cell(calc, sum(model.num_particles), 1)
        assert calc.results["energy"] == pytest.approx(exact, abs=1e-6 * HARTREE_TO_EV)
        # The reference determinant is above the exact level: the run moved off it.
        assert calc.result.reference_energy > exact + 1e-6 * HARTREE_TO_EV

    def test_the_k_space_orbitals_give_the_real_space_energy(self):
        """``crystal_orbitals="k-space"`` on a spin-orbit crystal: the Bloch spinors (one crystal
        momentum each; gated in Rust for momentum conservation and the exact state's energy and
        force) span the same space as the real-space orbitals, so ADAPT-VQE reaches the same
        energy."""
        tight = dict(convergence={"gradient": 1e-7, "energy": 1e-9}, max_iterations=80)
        k_space = spin_orbit_chain(crystal_orbitals="k-space", **tight)
        real_space = spin_orbit_chain(**tight)
        energy = k_space.get_potential_energy()
        assert k_space.calc.result.hamiltonian.spinor
        assert energy == pytest.approx(real_space.get_potential_energy(), abs=1e-6 * HARTREE_TO_EV)

    def test_the_force_restores_a_compressed_bond(self):
        """The analytic force of the spinor supercell's ADAPT-VQE state (gated in Rust against
        the generalized Hartree-Fock force, the collinear twins without the coupling and the
        reconverged energy): with the bond compressed to 1.15 A the H atom is pushed away from
        its Cl, and the cell's two forces cancel up to the grid's egg-box term."""
        atoms = spin_orbit_chain()
        atoms.positions[1, 0] = 1.15
        forces = atoms.get_forces()
        assert forces.shape == (2, 3)
        assert forces[1, 0] > 0.1, forces
        assert np.abs(forces.sum(axis=0)).max() < 1e-2, forces

    def test_the_unfolded_bands_are_kramers_pairs_at_gamma(self):
        """The generalized Hartree-Fock bands unfolded onto the primitive cell (gated in Rust
        against the supercell's own levels): one channel of ten spinor bands per k-point, in
        Kramers pairs at Gamma (time-reversal invariant)."""
        atoms = spin_orbit_chain()
        atoms.get_potential_energy()
        energies = atoms.calc.band_structure(path="GX", npoints=3).energies
        assert energies.shape == (1, 3, 10)
        gamma = np.sort(energies[0, 0])
        assert np.abs(gamma[1::2] - gamma[::2]).max() < 1e-6

    def test_the_spectral_function_of_the_spinor_state_keeps_its_sum_rule(self):
        """The Lehmann spectral function of the spinor state at Gamma (gated in Rust against
        the restricted twin without the coupling and the Kramers symmetry of the two spins):
        every orbital and spin carries unit weight."""
        atoms = spin_orbit_chain()
        atoms.get_potential_energy()
        spectral = atoms.calc.get_spectral_function(eta=0.1)
        assert np.allclose(spectral.sum_rule, 1.0, atol=1e-10)

    def test_the_finite_size_corrections_run_on_spin_orbit_crystal(self):
        atoms = spin_orbit_chain()
        atoms.get_potential_energy()
        mpc = atoms.calc.finite_size_correction("mpc")
        kzk = atoms.calc.finite_size_correction("kzk")
        assert np.isfinite(mpc.correction_per_cell)
        assert np.isfinite(kzk.correction_per_cell)

    def test_k_space_spinor_active_space_and_double_factorized_run(self):
        """Spinor ``crystal_orbitals='k-space'`` supports energy-ordered Kramers-pair active
        spaces and double-factorized two-body representations."""
        atoms = spin_orbit_chain(
            method="vqe",
            crystal_orbitals="k-space",
            active_space={"frozen": [0, 1, 2], "orbitals": 2},
            two_body={"representation": "double-factorized", "truncation": 1e-4},
            optimizer=SLSQP,
        )
        e_df = atoms.get_potential_energy()
        assert np.isfinite(e_df)
        assert atoms.calc.result.hamiltonian.spinor
        assert atoms.calc.problem.num_qubits == 4

        atoms_dense = spin_orbit_chain(
            method="vqe",
            crystal_orbitals="k-space",
            active_space={"frozen": [0, 1, 2], "orbitals": 2},
            optimizer=SLSQP,
        )
        e_dense = atoms_dense.get_potential_energy()
        assert e_df == pytest.approx(e_dense, abs=1e-4)


class TestCrystalSymmetryIntegration:
    """Crystal point-/space-group symmetry + CrystalMomentum across VQE, ADAPT-VQE, VASQA, VALSQA,
    HVA, and Z2 tapering."""

    @pytest.mark.parametrize("method", ["vqe", "adapt-vqe", "vasqa", "valsqa"])
    def test_point_symmetry_prunes_below_momentum_alone_and_preserves_energy(self, method):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        extra = {"max_steps": 40, "max_length": 6, "seed": 2} if method in ("vasqa", "valsqa") else {}
        calc = Mandacaru(method=method, basis="HAO", grid_spacing=0.45,
                         kpts=GAMMA2, optimizer=SLSQP, trace=False, **extra)
        atoms.calc = calc
        energy = atoms.get_potential_energy()

        model, mesh, orbital_k = calc.native_reference.bloch_model()
        assert model.crystal_point_symmetry is not None
        labels, _ = model.crystal_point_symmetry
        assert len(labels) >= 1
        assert calc.problem.point_symmetry is not None

        mom_only = model.problem(
            mapping="jordan_wigner", sector=True, include_singles=True, pool=calc._pool
        ).with_momentum(mesh, orbital_k)
        assert len(calc.problem.pool_labels) < len(mom_only.pool_labels)
        assert all("S(" not in lbl for lbl in calc.problem.pool_labels)
        tol = 5e-2 if method in ("vasqa", "valsqa") else 1e-5
        assert energy == pytest.approx(exact_per_cell(calc, 4, 2), abs=tol)

    @pytest.mark.parametrize("method", ["vqe", "adapt-vqe"])
    def test_k_space_crystal_symmetry_composes_with_z2_tapering(self, method):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        calc_tap = Mandacaru(method=method, basis="HAO", grid_spacing=0.45,
                             kpts=GAMMA2, taper=True, optimizer=SLSQP, trace=False)
        atoms.calc = calc_tap
        e_tap = atoms.get_potential_energy()
        assert calc_tap.problem.taper is not None
        assert calc_tap.problem.num_qubits < 8

        atoms_ref = atoms.copy()
        atoms_ref.calc = Mandacaru(method="vqe", basis="HAO", grid_spacing=0.45,
                                   kpts=GAMMA2, optimizer=SLSQP, trace=False)
        e_ref = atoms_ref.get_potential_energy()
        assert e_tap == pytest.approx(e_ref, abs=1e-5)

    def test_hva_runs_with_k_space_crystal_symmetry(self):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        atoms.calc = Mandacaru(method="vqe", ansatz={"name": "hva", "layers": 2},
                               basis="HAO", grid_spacing=0.45, kpts=GAMMA2,
                               optimizer=SLSQP, trace=False)
        e_hva = atoms.get_potential_energy()
        assert np.isfinite(e_hva)
        assert atoms.calc.problem.momentum is not None
        assert atoms.calc.problem.point_symmetry is not None

    def test_native_periodic_double_group_band_irreps_kpath_and_dipole_selection(self):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                      cell=np.diag([3.0, 6.0, 6.0]), pbc=[True, False, False])
        atoms.calc = Mandacaru(method="dft", xc="pbe", basis="PAW-LCAO", grid_spacing=0.25,
                               kpts={"size": (2, 1, 1), "gamma": True}, trace=False)
        e = atoms.get_potential_energy()
        assert np.isfinite(e)
        per = atoms.calc.result.periodic
        gamma_rep = per.band_irreps(0, degeneracy_tol=1e-4)
        assert gamma_rep["overlap_residual"] < 1e-6
        assert gamma_rep["max_unitarity_error"] < 1e-6
        assert len(gamma_rep["clusters"]) >= 1

        off_mesh = per.band_irreps_at([0.5, 0.0, 0.0], degeneracy_tol=1e-4)
        assert off_mesh["overlap_residual"] < 1e-6

        kpath = per.band_path_irreps([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]],
                                     degeneracy_tol=1e-4)
        assert len(kpath) == 3
        assert all(w > 0.7 for _, _, w in kpath[1]["links_from_prev"])

        dip = per.dipole_selection(0, degeneracy_tol=1e-4)
        assert len(dip["allowed"]) == dip["n_valence"] * dip["n_conduction"]
        dip_x = per.dipole_selection_at([0.5, 0.0, 0.0], degeneracy_tol=1e-4)
        assert len(dip_x["allowed_axes"]) == 3


class TestTheBasisBlockOfAPawSupercell:
    """``[BASIS]`` of a PAW-LCAO supercell states what the engine holds (the mesh, the supercell's
    functions and smallest overlap eigenvalue, the functions per primitive atom) and no recipe: the
    supercell is built in Rust from the setup request, so no Python recipe was resolved."""

    @staticmethod
    def h2_chain(**log):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.05, 0.0]],
                      cell=np.diag([3.0, 6.0, 6.0]), pbc=[True, False, False])
        atoms.calc = Mandacaru(method="adapt-vqe", basis="PAW-LCAO", grid_spacing=0.3,
                               kpts=GAMMA2, max_iterations=1, **REAL, **log)
        return atoms

    @staticmethod
    def check(block, atoms, mesh, functions):
        """``functions``: ``(symbol, primitive atoms, functions per atom)`` rows."""
        report = _native.integrals_report(atoms.calc.integrals)
        assert block["name"] == "PAW-LCAO"
        assert block["supercell"].startswith(f"{mesh} (primitive cells: {atoms.calc.n_supercells};")
        assert int(block["basis_functions"]) == report["n_orbitals"]
        assert report["n_orbitals"] == atoms.calc.n_supercells * sum(n * m for _, n, m in functions)
        assert float(block["s_min"]) == pytest.approx(report["overlap_min"], rel=1e-3)
        assert block["functions"] == [dict(symbol=s, atoms=n, functions_per_atom=m) for s, n, m in functions]
        assert block["precision"] == "float64"
        assert not {"family", "size", "zeta_split", "datasets", "orbitals"} & block.keys()

    def test_trace_writes_the_block_of_a_collinear_chain(self, tmp_path, capsys):
        atoms = self.h2_chain(trace=True)
        atoms.get_potential_energy()
        (tmp_path / "trace.log").write_text(capsys.readouterr().out)
        self.check(parse_output(str(tmp_path / "trace.log"))["basis"], atoms, "2 x 1 x 1", [("H", 2, 1)])

    def test_txt_writes_the_block_of_a_collinear_chain(self, tmp_path):
        atoms = self.h2_chain(txt=str(tmp_path / "txt.log"))
        atoms.get_potential_energy()
        self.check(parse_output(str(tmp_path / "txt.log"))["basis"], atoms, "2 x 1 x 1", [("H", 2, 1)])

    def test_txt_writes_the_block_of_the_spin_orbit_supercell(self, tmp_path):
        atoms = spin_orbit_chain(max_iterations=1, txt=str(tmp_path / "so.log"))
        atoms.get_potential_energy()
        self.check(parse_output(str(tmp_path / "so.log"))["basis"], atoms, "1 x 1 x 1",
                   [("Cl", 1, 4), ("H", 1, 1)])


class TestCorrelatedBandStructure:
    """Decision 2: correlated quasiparticle bands between mesh points via Wigner-Seitz
    Fourier interpolation of ``E^QP(k_mesh) - eps^MF(k_mesh)`` added onto unfolded ``eps^MF(k)``."""

    def test_correlated_bands_match_spectral_on_mesh_and_interpolate_periodically(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=[True, False, False])
        atoms.calc = Mandacaru(
            method="adapt-vqe",
            basis={"name": "HAO", "virtual_orbitals": 0},
            grid_spacing=0.45,
            kpts=GAMMA2,
            crystal_orbitals="k-space",
            max_iterations=8,
            trace=False,
        )
        atoms.get_potential_energy()
        calc = atoms.calc
        spec = calc.get_spectral_function(eta=0.1)
        mf_band = calc.band_structure(path="GX", npoints=5)
        qp_band = calc.band_structure(path="GX", npoints=5, correlated=True)
        assert qp_band.energies.shape == mf_band.energies.shape
        assert qp_band.reference == pytest.approx(spec.chemical_potential, abs=1e-12)

        # At the commensurate mesh points (Gamma and X), interpolated bands match SpectralFunction.bands().
        qp_mesh = np.sort(spec.bands(spin=0), axis=-1)
        assert np.allclose(qp_band.energies[0, 0, :], qp_mesh[0, :], atol=1e-10)
        assert np.allclose(qp_band.energies[0, -1, :], qp_mesh[1, :], atol=1e-10)

        # Correlated shift is non-zero (not clipped or equal to mean-field).
        assert np.max(np.abs(qp_band.energies - mf_band.energies)) > 1e-3

        # Periodicity: eps(k + G) == eps(k) to < 1e-12 eV.
        k_base = [("K0", [0.125, 0.0, 0.0]), ("K1", [0.375, 0.0, 0.0])]
        k_shift = [("S0", [1.125, 0.0, 0.0]), ("S1", [1.375, -1.0, 2.0])]
        e_base = calc.band_structure(path=k_base, npoints=2, correlated=True).energies
        e_shift = calc.band_structure(path=k_shift, npoints=2, correlated=True).energies
        assert np.allclose(e_base, e_shift, atol=1e-12)


class TestKSpaceTapering:
    """K3: Z2 momentum-parity tapering on ``crystal_orbitals='k-space'``."""

    def test_k_space_tapering_recovers_z2_parity_and_preserves_energy(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.75, 0, 0]],
                      cell=np.diag([2.4, 5.0, 5.0]), pbc=True)
        for mesh, active in [((2, 1, 1), None), ((4, 1, 1), {"orbitals": 4, "method": "energy"})]:
            c_plain = Mandacaru(
                method="vqe",
                basis={"name": "HAO", "virtual_orbitals": 0},
                grid_spacing=0.35,
                kpts={"size": mesh, "gamma": True},
                crystal_orbitals="k-space",
                active_space=active,
                taper=False,
                trace=False,
            )
            atoms.calc = c_plain
            e_plain = atoms.get_potential_energy()

            c_taper = Mandacaru(
                method="vqe",
                basis={"name": "HAO", "virtual_orbitals": 0},
                grid_spacing=0.35,
                kpts={"size": mesh, "gamma": True},
                crystal_orbitals="k-space",
                active_space=active,
                taper=True,
                trace=False,
            )
            atoms.calc = c_taper
            e_taper = atoms.get_potential_energy()

            assert c_taper.problem.taper is not None
            assert c_taper.problem.num_qubits < c_plain.problem.num_qubits
            assert c_taper.problem.taper["spatial"] >= 1
            assert abs(e_taper - e_plain) < 1e-10 * HARTREE_TO_EV


class TestPawSupercellStress:
    """Stage 6d: analytic crystal stress on PAW-LCAO supercells."""

    @staticmethod
    def _h2_chain(method="adapt-vqe", **extra):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]],
                      cell=[[3.0, 0.15, 0.0], [0.0, 4.0, 0.1], [0.0, 0.0, 4.0]], pbc=True)
        atoms.calc = Mandacaru(
            method=method,
            basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
            grid_spacing=0.25,
            kpts={"size": (2, 1, 1), "gamma": True},
            trace=False,
            **extra,
        )
        return atoms

    def test_paw_supercell_variational_stress_matches_central_fd(self):
        atoms = self._h2_chain(method="adapt-vqe")
        stress_voigt = atoms.get_stress()
        stress_mat = atoms.get_stress(voigt=False)
        assert stress_voigt.shape == (6,)
        assert stress_mat.shape == (3, 3)
        assert atoms.calc.result.stress_details["scheme"] == "analytic"

        # Central FD of energy per primitive cell against Voigt components 0 (xx) and 5 (xy).
        h = 1e-4
        base_cell = atoms.cell.array.copy()
        vol = abs(np.linalg.det(base_cell))
        for (a, b), voigt_idx in [((0, 0), 0), ((0, 1), 5)]:
            energies = []
            for sign in (1.0, -1.0):
                strain = np.eye(3)
                strain[a, b] += sign * h
                if a != b:
                    strain[b, a] += sign * h
                strained = atoms.copy()
                strained.set_cell(base_cell @ strain.T, scale_atoms=True)
                strained.calc = Mandacaru(
                    method="adapt-vqe",
                    basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200},
                    grid_spacing=0.25,
                    kpts={"size": (2, 1, 1), "gamma": True},
                    trace=False,
                )
                energies.append(strained.get_potential_energy())
            factor = 1.0 if a == b else 2.0
            fd_stress = (energies[0] - energies[1]) / (2.0 * h * factor * vol)
            assert abs(stress_voigt[voigt_idx] - fd_stress) < 1e-5

    def test_paw_supercell_device_stress_matches_statevector(self):
        common = dict(
            method="vqe",
            mapping="jordan_wigner",
            active_space={"orbitals": 2, "frozen": [0]},
            optimizer=SLSQP,
            crystal_orbitals="real-space",
        )
        sv_atoms = self._h2_chain(**common)
        sv_stress = sv_atoms.get_stress()

        dev_atoms = self._h2_chain(
            **common,
            execute_circuits=True,
            measurement_budget={"circuit_instances": 10000},
        )
        dev_stress = dev_atoms.get_stress()
        assert dev_atoms.calc.result.stress_details["density_matrices"] == "measured on the device"
        assert np.allclose(dev_stress, sv_stress, atol=1e-6)

    def test_hao_crystal_still_refuses_stress_before_work(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]],
                      cell=np.diag([3.0, 4.0, 4.0]), pbc=True)
        atoms.calc = Mandacaru(
            method="vqe",
            basis={"name": "HAO", "virtual_orbitals": 0},
            grid_spacing=0.35,
            kpts={"size": (2, 1, 1), "gamma": True},
            trace=False,
        )
        with pytest.raises(NotImplementedError, match="band limit"):
            atoms.get_stress()
