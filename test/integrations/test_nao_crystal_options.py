"""The options of a ``NAO`` crystal: each one either works or raises ``NotImplementedError`` naming it;
none is ignored. A k mesh of a quantum method reports the energy per cell, and the mean-field
Hartree-Fock crystal runs."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO", "size": "SZ", "integration_level": 0}
HARTREE = 27.211386245988


def helium(size=4.5, copies=1, pbc=True, **options):
    atoms = Atoms("He" * copies, positions=[[i * size, 0, 0] for i in range(copies)], cell=[size * copies, size, size], pbc=pbc)
    atoms.center()
    method = options.pop("method", "dft")
    atoms.calc = Mandacaru(method=method, grid_spacing=0.3, basis=BASIS, **options)
    return atoms


@pytest.mark.parametrize("name,options,method", [
    ("vdw", {"vdw": "mbd", "xc": "pbe"}, "dft"),
    ("periodic_scf_options", {"periodic_scf_options": {"density_tolerance": 1e-5}}, "dft"),
    ("tetrahedron", {"smearing": "tetrahedron"}, "dft"),
    ("active_space", {"active_space": {"orbitals": 1}}, "dft"),
    ("localization", {"embedding": {"active_atoms": [0], "localization": "mlwf", "wannier": {"centers": [[2.25, 2.25, 2.25]]}}}, "vqe"),
])
def test_an_option_a_crystal_does_not_build_raises_naming_it(name, options, method):
    atoms = helium(kpts=(1, 1, 1), method=method, **options)
    with pytest.raises(NotImplementedError, match=name):
        atoms.get_potential_energy()


def test_a_saved_crystal_state_is_a_parquet_file_that_starts_the_next_run(tmp_path):
    """``save_state`` writes the converged Fock matrices; a run of the same crystal with ``load_state`` converges from them
    in fewer iterations to the same energy; another geometry refuses the file."""
    path = tmp_path / "state.parquet"

    def hydrogen(distance, **options):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]], cell=[4.0] * 3, pbc=True)
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.4, basis={**BASIS, "size": "DZP"}, kpts=(1, 1, 1), trace=False, **options)
        return atoms

    saved = hydrogen(0.74, save_state=path)
    energy = saved.get_potential_energy()
    assert path.read_bytes()[:4] == b"PAR1" and path.read_bytes()[-4:] == b"PAR1"
    loaded = hydrogen(0.74, load_state=path)
    assert abs(loaded.get_potential_energy() - energy) < 1e-8
    assert loaded.calc.result._raw["n_iterations"] < saved.calc.result._raw["n_iterations"]
    assert saved.calc.result.optimizer_failures == []
    with pytest.raises(Exception, match="another problem"):
        hydrogen(0.80, load_state=path).get_potential_energy()


def hydrogen_chain(**options):
    """Two H atoms per 2 A cell, 0.6 A apart: a compressed bond of a chain along x."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.6, 0, 0]], cell=[2.0, 8.0, 8.0], pbc=[True, False, False])
    atoms.calc = Mandacaru(txt=None, **options)
    return atoms


def test_a_default_basis_hydrogen_chain_runs_its_energy_and_forces():
    atoms = hydrogen_chain(method="dft", xc="lda", kpts=(2, 1, 1))
    assert atoms.get_potential_energy() < -25.0
    forces = atoms.get_forces()
    assert forces[0, 0] < -1.0 and forces[1, 0] > 1.0
    assert np.abs(forces.sum(axis=0)).max() < 1e-4 and np.abs(forces[:, 1:]).max() < 1e-4
    with pytest.raises(NotImplementedError, match="chain or a layer"):
        atoms.calc.get_elastic_constants()


def test_a_hydrogen_chain_has_excitations_and_an_excited_state_force():
    """The lowest singlet of a compressed bond is the repulsive one of the chain's bond: its
    excitation is a positive energy, and its force still pushes the atoms apart."""
    atoms = hydrogen_chain(method="dft", xc="lda", basis=BASIS)
    atoms.get_potential_energy()
    excitations = atoms.calc.get_excitations(num_states=1)
    assert excitations.energies[0] > 0
    excited = hydrogen_chain(method="dft", xc="lda", basis=BASIS, excited_state={"root": 0})
    forces = excited.get_forces()
    assert forces[0, 0] < 0 < forces[1, 0]
    assert np.abs(forces[:, 1:]).max() < 1e-4


def test_a_solvated_excited_state_still_pushes_a_compressed_bond_apart():
    """A compressed H2 in water: the excited force pushes the atoms apart and balances to the box's
    ripple, and the solvent changes it."""
    def forces(**options):
        atoms = Atoms("H2", positions=[[1.7, 2, 2], [2.3, 2, 2]], cell=[4.0] * 3, pbc=True)
        atoms.calc = Mandacaru(method="dft", xc="lda", basis=BASIS, excited_state={"root": 0}, txt=None, **options)
        return atoms.get_forces()

    wet, dry = forces(solvent="water"), forces()
    assert wet[0, 0] < -1.0 and wet[1, 0] > 1.0
    assert np.abs(wet.sum(axis=0)).max() < 0.05 and np.abs(wet - dry).max() > 1e-3


def test_a_quantum_method_on_a_chain_has_bands_and_a_spectral_function():
    # One H per 1 A cell; the two-cell supercell is shorter than the orbitals reach.
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[1.0, 8.0, 8.0], pbc=[True, False, False])
    atoms.calc = Mandacaru(method="adapt-vqe", basis=BASIS, kpts={"size": (2, 1, 1), "gamma": True}, txt=None)
    atoms.get_potential_energy()
    calc = atoms.calc
    np.testing.assert_allclose(calc.kpoints, [[0, 0, 0], [0.5, 0, 0]])
    levels = calc.bands()
    assert levels.shape == (2, 1) and levels[0, 0] < levels[1, 0]
    weights = calc.band_weights()  # quasiparticle weights of the correlated state
    assert weights.shape == (2, 1) and np.all(weights > 0.9) and np.all(weights <= 1 + 1e-8)
    spectrum = calc.get_spectral_function()
    np.testing.assert_allclose(spectrum.sum_rule, 1.0, atol=1e-6)
    bands = calc.band_structure(path="GX", npoints=5)
    assert np.all(np.isfinite(bands.energies)) and bands.energies.shape[1] == 5


def test_the_energy_of_a_k_mesh_of_a_quantum_method_is_per_cell():
    """A Gamma-centered 2x1x1 mesh of one helium cell has the energy per cell of the 2-cell supercell at Gamma
    (the exchange of a cell depends on its size, so the one-cell Gamma energy is not the reference)."""
    two = helium(copies=2, kpts=(1, 1, 1), method="rhf")
    mesh = helium(kpts={"size": (2, 1, 1), "gamma": True}, method="rhf")
    assert abs(mesh.get_potential_energy() - two.get_potential_energy() / 2) < 1e-3
    assert list(mesh.calc.result._raw["weights"]) and len(mesh.calc.get_ibz_k_points()) == len(mesh.calc.result._raw["weights"])
    folded = helium(kpts={"size": (2, 1, 1), "gamma": True}, method="vqe", active_space={"orbitals": 2}).get_potential_energy()
    assert -0.5 < folded - mesh.get_potential_energy() <= 1e-6  # correlated below Hartree-Fock, per cell (undivided it is twice as deep)


def test_the_levels_of_a_crystal_are_read_through_the_ase_calls():
    """Eigenvalues at the SCF k-points, their weights and the Fermi level of a hydrogen cell (two bands)."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[4.0] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.4, basis=BASIS, kpts=(1, 1, 1), trace=False)
    atoms.get_potential_energy()
    calc = atoms.calc
    levels = calc.get_eigenvalues(kpt=0, spin=0)
    assert (calc.get_number_of_spins(), calc.get_number_of_bands(), len(calc.get_ibz_k_points())) == (1, 2, 1)
    assert calc.get_k_point_weights().sum() == pytest.approx(1.0)
    assert levels[0] < calc.get_fermi_level() < levels[1]


def test_the_partial_charges_of_a_crystal_are_mulliken_charges_that_sum_to_the_cell_charge():
    atoms = Atoms("HF", positions=[[0, 0, 0], [0, 0, 0.92]], cell=[4.5] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.4, basis=BASIS, kpts=(1, 1, 1), trace=False)
    atoms.get_potential_energy()
    charges = atoms.get_charges()
    assert abs(charges.sum()) < 1e-3 and charges[0] > 0.05 and charges[1] < -0.05
    assert atoms.calc.result.partial_charges("becke")["charges"].sum() == pytest.approx(0.0, abs=1e-3)
    with pytest.raises(NotImplementedError, match="mulliken"):
        atoms.calc.result.partial_charges("hirshfeld")


def test_a_free_moment_crystal_keeps_the_moment_of_its_start():
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[6.0] * 3, pbc=True)
    atoms.set_initial_magnetic_moments([1.0])
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.4, basis=BASIS, kpts=(1, 1, 1), trace=False, periodic_scf_options={"free_moment": True})
    atoms.get_potential_energy()
    assert atoms.calc.result._raw["magnetic_moment"] == pytest.approx(1.0, abs=1e-2)


def test_the_band_structure_along_a_path_through_the_scf_k_points_gives_the_scf_levels():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[3.0, 3.0, 3.0], pbc=True)
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.4, basis={"name": "NAO", "size": "SZ", "integration_level": 0}, kpts=(3, 1, 1), trace=False)
    atoms.get_potential_energy()
    levels = atoms.calc.get_eigenvalues(kpt=0)
    bands = atoms.calc.band_structure(path=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], npoints=2)
    assert np.allclose(np.asarray(bands.energies)[0, 0], levels, atol=1e-4)


def test_the_run_log_of_a_crystal_names_the_requested_basis_size(tmp_path):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[3.0, 3.0, 3.0], pbc=True)
    log = tmp_path / "run.log"
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=BASIS, kpts=(1, 1, 1), txt=str(log))
    atoms.get_potential_energy()
    text = log.read_text()
    block = text[text.index("[BASIS]"):].split("\n[", 1)[0]
    assert "size: SZ" in block and "DZP" not in block


def test_the_per_atom_moments_of_a_spin_polarized_crystal_sum_to_its_moment():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 3.0]], cell=[8.0, 8.0, 8.0], pbc=True)
    atoms.set_initial_magnetic_moments([1.0, 1.0])
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.4, basis=BASIS, kpts=(1, 1, 1), trace=False)
    atoms.get_potential_energy()
    moments = atoms.get_magnetic_moments()
    assert moments.sum() == pytest.approx(2.0, abs=0.2) and (moments > 0.5).all()


@pytest.mark.parametrize("symmetry", (True, False))
def test_the_per_atom_moments_of_a_ferromagnetic_spinor_chain_sum_to_its_moment(symmetry):
    atoms = Atoms("H2", positions=[[0, 0, 0], [3.0, 0, 0]], cell=[6.0, 8.0, 8.0], pbc=[True, False, False])
    atoms.set_initial_magnetic_moments([1.0, 1.0])
    basis = {"name": "NAO", "size": "SZ", "integration_level": 0, "relativity": "scalar", "spin_orbit": True}
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=basis, kpts=(2, 1, 1), symmetry=symmetry, trace=False)
    atoms.get_potential_energy()
    moments = atoms.get_magnetic_moments()
    total = atoms.get_magnetic_moment()
    assert total == pytest.approx(2.0, abs=0.2) and (moments > 0.5).all()
    assert moments.sum() == pytest.approx(total, abs=1e-3)


def test_the_density_of_a_crystal_integrates_to_its_electrons_and_the_spin_density_to_its_moment(tmp_path):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[3.0, 3.0, 3.0], pbc=True)
    atoms.set_initial_magnetic_moments([1.0, 1.0])
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.4, basis=BASIS, kpts=(1, 1, 1), trace=False)
    atoms.get_potential_energy()
    density = atoms.calc.result.volumetric_field("density", grid=(24, 24, 24))
    spin = atoms.calc.result.volumetric_field("spin_density", grid=(24, 24, 24))
    assert density.integral == pytest.approx(2.0, abs=0.02) and spin.integral == pytest.approx(2.0, abs=0.02)
    density.write(str(tmp_path / "rho.cube"))
    assert (tmp_path / "rho.cube").stat().st_size > 1000


def test_gaussian_and_methfessel_paxton_smearing_fill_a_closed_shell_like_fermi_dirac():
    """A gapped cell has no partial occupation: every occupation function gives its Fermi-Dirac energy."""
    energies = []
    for smearing in ("fermi-dirac", {"method": "gaussian", "width": 0.1}, {"method": "methfessel-paxton", "width": 0.1}):
        energies.append(helium(kpts=(1, 1, 1), smearing=smearing).get_potential_energy())
    assert abs(energies[1] - energies[0]) < 1e-5
    assert abs(energies[2] - energies[0]) < 1e-5


def test_a_negative_smearing_width_raises():
    with pytest.raises(ValueError, match="negative"):
        helium(kpts=(1, 1, 1), smearing={"method": "gaussian", "width": -0.1}).get_potential_energy()


def test_a_ghf_crystal_of_a_closed_shell_is_the_restricted_hartree_fock_crystal():
    ghf = helium(kpts=(1, 1, 1), method="ghf").get_potential_energy()
    assert ghf == pytest.approx(helium(kpts=(1, 1, 1), method="rhf").get_potential_energy(), abs=1e-6)


def test_tkatchenko_scheffler_dispersion_of_a_crystal_adds_a_binding_energy_force_and_stress():
    def pair(**options):
        atoms = Atoms("He2", positions=[[0, 0, 0], [2.6, 0.4, 0.2]], cell=[6.0, 4.5, 4.5], pbc=True)
        atoms.calc = Mandacaru(method="dft", xc="pbe", grid_spacing=0.3, basis=BASIS, kpts=(1, 1, 1), trace=False, **options)
        return atoms

    atoms, plain = pair(vdw="ts"), pair()
    shift = atoms.get_potential_energy() - plain.get_potential_energy()
    assert shift < 0
    assert atoms.calc.result.dispersion["energy_ha"] * HARTREE == pytest.approx(shift, abs=1e-6)
    assert np.abs(atoms.get_forces() - plain.get_forces()).max() > 1e-6
    assert np.abs(atoms.get_stress() - plain.get_stress()).max() > 1e-9


def test_an_hse06_crystal_takes_the_voronoi_sphere_divergence_treatment():
    """Hybrid NAO crystals default to Gygi-Baldereschi (Voronoi sphere for HSE06, BvK Ewald-Madelung
    for full-range hybrids such as PBE0), and explicit 'none' switches HSE06 to the point limit."""
    energies = []
    for extra in ({"exxdiv_treatment": "none"}, {"exxdiv_treatment": "gygi-baldereschi"}, {}):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[7.0] * 3, pbc=True)
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="hse06", grid_spacing=0.4, basis=BASIS, kpts=(1, 1, 1), trace=False, **extra)
        energies.append(atoms.get_potential_energy())
    assert energies[1] - energies[0] > 0.1  # eV: the point limit and the sphere average differ at G = 0
    assert abs(energies[2] - energies[1]) < 1e-8  # default matches gygi-baldereschi
    # Full-range PBE0 accepts gygi-baldereschi (BvK Ewald-Madelung) and matches its default
    e_pbe0 = []
    for extra in ({}, {"exxdiv_treatment": "gygi-baldereschi"}):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[7.0] * 3, pbc=True)
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="pbe0", grid_spacing=0.4, basis=BASIS, kpts=(1, 1, 1), trace=False, **extra)
        e_pbe0.append(atoms.get_potential_energy())
    assert abs(e_pbe0[0] - e_pbe0[1]) < 1e-8


def test_a_double_hybrid_crystal_adds_its_second_order_correlation_and_refuses_its_forces():
    atoms = Atoms("He", positions=[[0, 0, 0]], cell=[7.0] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="b2plyp", grid_spacing=0.4, basis={"name": "NAO", "size": "DZP", "integration_level": 0}, kpts=(1, 1, 1), trace=False)
    energy = atoms.get_potential_energy()
    correlation = atoms.calc.result._raw["second_order_hartree"]
    assert -0.1 < correlation < -0.005 and np.isfinite(energy)
    with pytest.raises(NotImplementedError, match="second-order gradient"):
        atoms.calc.result.forces()


def test_a_periodic_nao_quantum_method_takes_the_density_fit_it_is_given():
    """The model of a crystal reads the fit: its energy differs from the exact-integral one by the
    fit error of this cell, about -0.25 meV."""

    def energy(two_body):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]], cell=[3.0, 3.0, 3.0], pbc=True)
        atoms.calc = Mandacaru(method="vqe", basis={**BASIS, "points": 200}, grid_spacing=0.5, two_body=two_body,
                               kpts={"size": (1, 1, 1), "gamma": True}, trace=False)
        return atoms.get_potential_energy()

    difference = energy({"method": "ri-v"}) - energy(None)
    assert -1e-3 < difference < -5e-5


def spaced_chain(vacuum=6.0, **options):
    """H2 (0.74 A, along x) every 3 A of a chain, in a tightly confined basis."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[3.0, 6.0, vacuum], pbc=[True, False, False])
    options.setdefault("txt", None)
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={**BASIS, "onset": 2.5, "width": 1.0}, **options)
    return atoms


def test_the_current_of_a_kicked_chain_oscillates_at_the_linear_response_root():
    """One occupied and one empty function: after the kick the current is that of the one root,
    ``f cos(w t)`` with the oscillator strength of the linear response."""
    atoms = spaced_chain()
    atoms.get_potential_energy()
    roots = atoms.calc.get_excitations(num_states=1, approximation="casida")
    run = atoms.calc.get_real_time(duration=0.024, time_step=0.006, direction="x", strength=1e-3)
    assert abs(run.diamagnetic[0] - roots.f_sum[0]) < 1e-3 * roots.f_sum[0]
    phase = roots.energies[0] * np.asarray(run.times) / 0.6582119569  # eV fs
    assert phase[-1] > 0.7  # the current has turned far enough to fix the frequency
    assert np.allclose(run.corrected / run.corrected[0], np.cos(phase), atol=3e-3)


def test_the_dielectric_function_of_a_chain_is_per_volume_of_the_given_cell():
    """The polarizability of the chain does not see the vacuum, so ``(eps - 1) V`` of the given
    cell does not either."""
    found = []
    for vacuum in (6.0, 8.0):
        atoms = spaced_chain(vacuum)
        atoms.get_potential_energy()
        epsilon = atoms.calc.get_dielectric_function(energies=np.array([5.0]), kernel="adiabatic")
        found.append((epsilon.static_tensor[0, 0] - 1.0) * atoms.get_volume())
    assert found[0] > 0.1
    assert abs(found[1] - found[0]) < 1e-5 * found[0]


@pytest.mark.parametrize("request_name", ["get_real_time", "get_dielectric_function"])
def test_the_optical_response_of_a_chain_needs_float64(request_name):
    atoms = spaced_chain(precision="float32")
    atoms.get_potential_energy()
    with pytest.raises(ValueError, match="chain or layer runs at precision=\"float64\""):
        getattr(atoms.calc, request_name)()


def test_nao_crystal_scf_kerker_level_shift_damped_and_pexsi_match_direct(tmp_path):
    """Default NAO crystal SCF (SAP + Resta + fixed-point Pulay + direct) matches un-preconditioned
    H_core Pulay as well as Kerker, Thomas-Fermi, Herbst-Levitt, virtual level shifting, damped
    mixing, Davidson, RMM-DIIS and PEXSI, reports its resolved setup in the run log, and float32
    runs cleanly with auto defaults while refusing explicit float64-only options."""
    base = dict(kpts=(1, 1, 1), smearing=("fermi-dirac", 0.2), parallelization={"threads": 2})
    log_path = tmp_path / "default_nao.txt"
    e_default = spaced_chain(**base, txt=str(log_path), periodic_scf_options={"tolerance": 1e-8}).get_potential_energy()
    log_text = log_path.read_text()
    assert "scf_eigensolver: direct" in log_text
    assert "scf_initial_guess: sap" in log_text
    assert "scf_preconditioner: resta" in log_text
    for extra in (
        dict(periodic_scf_options={"tolerance": 1e-8, "preconditioner": "none", "initial_guess": "hcore"}),
        dict(periodic_scf_options={"tolerance": 1e-8, "kerker_q0": 0.6, "mixing": 0.5}),
        dict(periodic_scf_options={"tolerance": 1e-8, "preconditioner": "resta", "resta_eps0": 10.0, "mixing": 0.5}),
        dict(periodic_scf_options={"tolerance": 1e-8, "preconditioner": "thomas-fermi", "mixing": 0.5}),
        dict(periodic_scf_options={"tolerance": 1e-8, "preconditioner": "herbst-levitt", "mixing": 0.5}),
        dict(periodic_scf_options={"tolerance": 1e-8, "preconditioner": "herbst-levitt-hybrid", "mixing": 0.5}),
        dict(periodic_scf_options={"tolerance": 1e-8, "initial_guess": "sap"}),
        dict(periodic_scf_options={"tolerance": 1e-8, "level_shift": 0.2, "mixing": 0.5}),
        dict(periodic_scf_options={"tolerance": 1e-8, "algorithm": "damped", "mixing": 0.5}),
        dict(eigensolver="davidson", periodic_scf_options={"tolerance": 1e-8}),
        dict(eigensolver="rmm-diis", periodic_scf_options={"tolerance": 1e-8}),
        dict(eigensolver="pexsi", periodic_scf_options={"tolerance": 1e-8, "kerker_q0": 0.6, "mixing": 0.5}),
    ):
        energy = spaced_chain(**base, **extra).get_potential_energy()
        assert abs(energy - e_default) < 1e-4
    # float32 with auto defaults falls back cleanly to hcore + none + direct
    e_f32 = spaced_chain(precision="float32", **base).get_potential_energy()
    assert abs(e_f32 - e_default) < 1e-2
    for bad in (
        dict(periodic_scf_options={"kerker_q0": 0.6}),
        dict(periodic_scf_options={"preconditioner": "resta"}),
        dict(periodic_scf_options={"preconditioner": "thomas-fermi"}),
        dict(periodic_scf_options={"initial_guess": "sap"}),
        dict(periodic_scf_options={"level_shift": 0.2}),
        dict(eigensolver="davidson"),
        dict(eigensolver="pexsi"),
        dict(eigensolver="rmm-diis"),
    ):
        with pytest.raises((ValueError, NotImplementedError)):
            spaced_chain(precision="float32", **base, **bad).get_potential_energy()
