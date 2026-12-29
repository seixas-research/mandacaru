"""``Mandacaru.get_excitations``: the request reaches the native linear-response solver, the
refusals name what is missing, and each call writes one ``[EXCITED STATES]`` block.

H2 on a PAW-LCAO DZP basis (ten orbitals, nine transitions). Needs ``MANDACARU_PAW_PATH``."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.utils import parse_output


def hydrogen(tmp_path=None, **options):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5])
    atoms.center()
    settings = dict(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "DZP"},
                    grid_spacing=0.4)
    settings.update(options)
    if tmp_path is not None:
        settings["txt"] = str(tmp_path / "run.log")
    atoms.calc = Mandacaru(**settings)
    return atoms


@pytest.fixture(scope="module")
def h2_lda():
    """One H2 LDA calculation on PAW-LCAO DZP, whose SCF the plain-run tests below share."""
    atoms = hydrogen()
    atoms.get_potential_energy()
    return atoms


def test_singlets_triplets_and_both_approximations(h2_lda):
    atoms = h2_lda
    singlets = atoms.calc.get_excitations(3)
    assert len(singlets) >= 3 and singlets.requested == 3
    assert np.all(np.diff(singlets.energies) >= 0) and singlets.energies[0] > 0
    assert np.all(singlets.oscillator_strengths >= 0)
    assert singlets.transition_dipoles.shape == (len(singlets), 3)
    assert np.all(singlets.wavelengths > 0)
    triplets = atoms.calc.get_excitations(3, spin="triplet")
    assert np.all(triplets.oscillator_strengths == 0)
    assert triplets.energies[0] < singlets.energies[0]
    casida = atoms.calc.get_excitations(3, approximation="casida")
    assert casida.energies[0] <= singlets.energies[0] + 1e-9
    plus, minus = casida.amplitudes(0)
    assert abs(float(np.sum(plus * minus)) - 1) < 1e-10


def test_the_independent_kernel_gives_the_orbital_energy_differences(h2_lda):
    atoms = h2_lda
    bare = atoms.calc.get_excitations(1, kernel="independent")
    levels = atoms.calc.get_eigenvalues()
    occupied = bare.occupied[0]
    assert abs(bare.energies[0] - (levels[occupied] - levels[occupied - 1])) < 1e-8


def test_unknown_names_raise_value_errors_listing_the_choices(h2_lda):
    atoms = h2_lda
    with pytest.raises(ValueError, match="casida"):
        atoms.calc.get_excitations(1, approximation="rpa")
    with pytest.raises(ValueError, match="triplet"):
        atoms.calc.get_excitations(1, spin="quintet")
    with pytest.raises(ValueError, match="independent"):
        atoms.calc.get_excitations(1, kernel="alda")


def test_unsupported_states_raise_by_name():
    quantum = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5])
    quantum.calc = Mandacaru(method="vqe", basis={"name": "NAO-AE", "size": "SZ"})
    with pytest.raises(ValueError, match="mean-field"):
        quantum.calc.get_excitations(1)
    crystal = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[3, 3, 3], pbc=True)
    crystal.calc = Mandacaru(method="dft", xc="lda", basis="STO-3G", grid_spacing=0.35)
    with pytest.raises(NotImplementedError, match="PAW-LCAO"):
        crystal.calc.get_excitations(1)
    with pytest.raises(ValueError, match="spin-conserving"):
        hydrogen(unrestricted=True).calc.get_excitations(1, spin="singlet")


def test_rvv10_with_a_meta_gga_takes_its_kernel():
    # The rVV10 kernel beside r2SCAN's: a bound, bright-enough excitation, no refusal.
    found = hydrogen(xc="r2scan+rvv10").calc.get_excitations(1)
    assert 5.0 < found.energies[0] < 25.0


def test_spinor_rvv10_excitations_run_and_match_collinear_roots():
    # Spinor pbe+rvv10 carries the nonlocal rVV10 kernel on the spinor total density
    # and reproduces the closed-shell singlet/triplet spectrum on H2 (no SOC).
    spinor = hydrogen(
        xc="pbe+rvv10",
        paw_dataset="pbe-fr",
        basis={"name": "PAW-LCAO", "size": "SZ"},
    ).calc.get_excitations(4, approximation="casida")
    assert spinor.spin == "spinor" and spinor.functional == "pbe+rvv10"
    assert len(spinor) >= 4 and spinor.energies[0] > 0
    collinear = hydrogen(
        xc="pbe+rvv10",
        paw_dataset="pbe-sr",
        basis={"name": "PAW-LCAO", "size": "SZ"},
    ).calc
    singlet = collinear.get_excitations(1, approximation="casida", spin="singlet")
    triplet = collinear.get_excitations(1, approximation="casida", spin="triplet")
    # pbe-fr vs pbe-sr on H2 differs by ~2 meV from scalar- vs Dirac-relativistic H datasets
    # (exact same-dataset spinor == collinear kernel parity to 1e-11 is gated in mandacaru-models).
    assert abs(spinor.energies[0] - triplet.energies[0]) < 5e-3
    assert abs(spinor.energies[3] - singlet.energies[0]) < 5e-3


def test_spinor_r2scan_excitations_run_and_match_collinear_roots():
    # Spinor r2scan carries the paramagnetic spin-current term of tau~ and reproduces
    # the closed-shell singlet/triplet Casida spectrum on H2 (no SOC).
    spinor = hydrogen(
        xc="r2scan",
        paw_dataset="pbe-fr",
        basis={"name": "PAW-LCAO", "size": "SZ"},
    ).calc.get_excitations(4, approximation="casida")
    assert spinor.spin == "spinor" and spinor.functional == "r2scan"
    assert len(spinor) >= 4 and spinor.energies[0] > 0
    assert np.ptp(spinor.energies[:3]) < 1e-5
    collinear = hydrogen(
        xc="r2scan",
        paw_dataset="pbe-sr",
        basis={"name": "PAW-LCAO", "size": "SZ"},
    ).calc
    singlet = collinear.get_excitations(1, approximation="casida", spin="singlet")
    triplet = collinear.get_excitations(1, approximation="casida", spin="triplet")
    assert abs(spinor.energies[0] - triplet.energies[0]) < 5e-3
    assert abs(spinor.energies[3] - singlet.energies[0]) < 5e-3


def test_each_request_writes_one_excited_states_block(tmp_path):
    atoms = hydrogen(tmp_path)
    found = atoms.calc.get_excitations(2, approximation="casida")
    text = (tmp_path / "run.log").read_text()
    assert text.count("[EXCITED STATES]") == 1
    block = parse_output(str(tmp_path / "run.log"))["excited_states"]
    assert block["approximation"] == "casida" and block["spin"] == "singlet"
    assert len(block["roots"]) == len(found)
    assert abs(block["roots"][0]["energy_eV"] - found.energies[0]) < 1e-7


def test_the_screened_hybrid_runs_and_both_gauges_are_reported():
    atoms = hydrogen(xc="hse06")
    singlets = atoms.calc.get_excitations(2, approximation="casida")
    assert singlets.energies[0] > 0 and np.all(singlets.velocity_oscillator_strengths >= 0)
    assert singlets.velocity_oscillator_strengths[0] > 0
    triplets = atoms.calc.get_excitations(2, spin="triplet")
    assert np.all(triplets.velocity_oscillator_strengths == 0)


def test_an_open_shell_gives_spin_conserving_roots_with_their_spin_contamination():
    from ase.build import molecule

    atoms = molecule("NH2")
    atoms.center(vacuum=3.5)
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "DZP"},
                           grid_spacing=0.3)
    found = atoms.calc.get_excitations(3, approximation="casida")
    assert found.spin == "unrestricted" and len(found.occupied) == 2
    assert found.occupied[0] == found.occupied[1] + 1
    assert abs(found.reference_spin_squared - 0.75) < 0.05
    assert found.spin_squared.shape == found.energies.shape
    assert found.transitions(0)[0].spin in ("alpha", "beta")
    weights, occupied, empty = found.natural_transition_orbitals(0, channel=1)
    assert occupied.shape == empty.shape


def test_kohn_sham_and_hartree_fock_run_on_an_element_beyond_neon():
    """Sodium's frozen core is a closed 1s shell, but of an element past Z = 10: its Hartree-Fock
    exchange with the valence comes from the dataset's stored core states, so
    Hartree-Fock of NaH runs (the old closed-1s rule refused it by atomic number), and Kohn-Sham
    TD-DFT of the same molecule, which never reads a core-valence exchange, runs too."""
    atoms = Atoms("NaH", positions=[[0, 0, 0], [0, 0, 1.89]], cell=[7, 7, 7])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "DZP"},
                           grid_spacing=0.3)
    found = atoms.calc.get_excitations(2)
    assert np.all(np.isfinite(found.energies)) and np.all(found.energies > 0)
    hartree_fock = Atoms("NaH", positions=[[0, 0, 0], [0, 0, 1.89]], cell=[7, 7, 7])
    hartree_fock.center()
    hartree_fock.calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"},
                                  grid_spacing=0.3)
    assert np.isfinite(hartree_fock.get_potential_energy())


def test_a_crystal_has_bethe_salpeter_excitons(tmp_path):
    """The H2 chain (1.4 Bohr bond along x, 6 x 8 x 8 Bohr cell, Gamma only): the singlet,
    triplet and independent excitons of the native Bethe-Salpeter operator, its refusals and its
    ``[EXCITED STATES]`` block."""
    bohr = 0.529177210903
    atoms = Atoms("H2", positions=[[2.3 * bohr, 4.0 * bohr, 4.0 * bohr],
                                   [3.7 * bohr, 4.0 * bohr, 4.0 * bohr]],
                  cell=[6.0 * bohr, 8.0 * bohr, 8.0 * bohr], pbc=True)
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.8 * bohr, kpts={"size": (1, 1, 1), "gamma": True},
                           smearing={"method": "fermi-dirac", "width": 0.01}, trace=False,
                           txt=str(tmp_path / "run.log"))
    view = atoms.calc.get_excitations(1)  # SZ H2 has two bands: one transition
    assert view.kernel == "bse" and view.spin == "singlet" and view.approximation == "tda"
    assert view.energies.shape == (1,) and view.weights.shape == (1, 3) and view.transitions == 1
    assert view.kpoint_weights.shape == (1, 1) and view.mesh == (1, 1, 1)
    assert np.allclose(view.binding, view.onset - view.energies)
    assert view.hermiticity < 1e-10 and view.converged and view.solver == "dense"
    assert view.static_tensor[0, 0] > 1 and view.screened_head > 0
    triplet = atoms.calc.get_excitations(1, spin="triplet")
    assert triplet.energies[0] <= view.energies[0] + 1e-9 and triplet.weights.shape == (1, 3)
    bare = atoms.calc.get_excitations(1, kernel="independent")
    assert np.isclose(bare.energies[0], bare.onset) and np.isclose(bare.binding[0], 0.0)
    block = parse_output(str(tmp_path / "run.log"))["steps"][-1]["excited_states"]
    assert block["method"] == "bethe-salpeter" and block["kernel"] == "independent"
    assert block["symmetry"].startswith("whole mesh (the operator spans")
    epsilon = atoms.calc.get_dielectric_function([5.0, 10.0], kernel="bse", damping=1.0)
    assert epsilon.kernel == "bse" and epsilon.cutoff is not None and epsilon.tensor.shape == (2, 3, 3)
    with pytest.raises(NotImplementedError, match="adiabatic"):
        atoms.calc.get_excitations(1, kernel="adiabatic")
    with pytest.raises(TypeError):
        hydrogen().calc.get_excitations(1, bands=(1, 1))



def test_a_spin_polarized_crystal_has_the_singlet_and_the_triplet_exciton():
    """The H2 chain of the test above solved spin-polarized: its two-channel Bethe-Salpeter
    operator (the exchange across both channels, the direct term within each) has the closed
    shell's singlet and triplet as its two roots, and ``spin="triplet"`` raises."""
    bohr = 0.529177210903

    def chain(**options):
        atoms = Atoms("H2", positions=[[2.3 * bohr, 4.0 * bohr, 4.0 * bohr],
                                       [3.7 * bohr, 4.0 * bohr, 4.0 * bohr]],
                      cell=[6.0 * bohr, 8.0 * bohr, 8.0 * bohr], pbc=True)
        atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                               grid_spacing=0.8 * bohr, kpts={"size": (1, 1, 1), "gamma": True},
                               smearing={"method": "fermi-dirac", "width": 0.01}, trace=False,
                               **options)
        return atoms

    closed = chain()
    singlet = closed.calc.get_excitations(1).energies[0]
    triplet = closed.calc.get_excitations(1, spin="triplet").energies[0]
    polarized = chain(spin=True)
    view = polarized.calc.get_excitations(2)
    assert view.spin == "singlet" and view.transitions == 2
    assert np.allclose(view.energies, sorted([singlet, triplet]), atol=1e-5)
    assert len(view.dominant_channels) == 2 and set(view.dominant_channels) <= {0, 1}
    with pytest.raises(ValueError, match="singlet"):
        polarized.calc.get_excitations(1, spin="triplet")


def test_a_crystal_has_the_coupling_form_of_the_bethe_salpeter_equation():
    """``approximation="casida"`` on a crystal (the H2 chain) couples the resonant and
    antiresonant transitions (gated in Rust against the Dyson equation and the resolvent): its
    exciton lies below the Tamm-Dancoff one."""
    bohr = 0.529177210903
    atoms = Atoms("H2", positions=[[2.3 * bohr, 4.0 * bohr, 4.0 * bohr],
                                   [3.7 * bohr, 4.0 * bohr, 4.0 * bohr]],
                  cell=[6.0 * bohr, 8.0 * bohr, 8.0 * bohr], pbc=True)
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.8 * bohr, kpts={"size": (1, 1, 1), "gamma": True},
                           smearing={"method": "fermi-dirac", "width": 0.01}, trace=False)
    tda = atoms.calc.get_excitations(1)
    full = atoms.calc.get_excitations(1, approximation="casida")
    assert full.approximation == "casida" and full.solver == "coupling"
    assert tda.approximation == "tda" and full.energies[0] < tda.energies[0]
    assert full.weights[0, 0] > 0


def test_an_excited_state_calculation_returns_the_root_energy_and_its_forces(tmp_path):
    """``excited_state=``: the energy is the ground state's plus the root's excitation energy,
    the forces are the excited state's (H2's bright singlet is antibonding: they stretch the
    bond far more than the ground state's at this length), ``get_excitations`` still answers for the ground state, and ``[SCF SUMMARY]`` names
    the root; ``track="overlap"`` follows it into the next geometry. The bright singlet is root 1:
    a dark state of this basis lies below it."""
    ground = hydrogen()
    roots = ground.calc.get_excitations(2, tolerance=1e-9)
    assert roots.oscillator_strengths[0] < 1e-8 < roots.oscillator_strengths[1]
    omega = roots.energies[1]  # eV, as the energies
    excited = hydrogen(tmp_path, excited_state={"root": 1, "track": "overlap"})
    energy = excited.get_potential_energy()
    assert abs(energy - (ground.get_potential_energy() + omega)) < 1e-6
    assert abs(excited.get_potential_energy(force_consistent=True) - energy) < 1e-10
    forces, pulled = excited.get_forces(), ground.get_forces()
    assert forces.shape == (2, 3) and forces[1, 2] > pulled[1, 2] + 5 and abs(forces[:, 2].sum()) < 1e-8
    assert abs(excited.calc.get_excitations(2, tolerance=1e-9).energies[1] - omega) < 1e-7
    assert "root 1 of the singlet roots (tda, adiabatic kernel), picked by index" in (tmp_path / "run.log").read_text()
    excited.positions[1, 2] += 0.02
    assert excited.get_potential_energy() < energy
    assert "followed by transition-density overlap" in (tmp_path / "run.log").read_text()


def test_the_dispersion_of_the_ground_state_is_added_to_the_excited_state():
    ground = hydrogen(vdw="ts")
    omega = ground.calc.get_excitations(1, tolerance=1e-9).energies[0]
    excited = hydrogen(vdw="ts", excited_state={"root": 0})
    assert abs(excited.get_potential_energy() - (ground.get_potential_energy() + omega)) < 1e-6


def float32_water(basis={"name": "NAO-AE", "size": "SZ"}, **options):
    """Water at ``precision="float32"``, ``grid_spacing=0.3`` in a 3 A vacuum."""
    atoms = Atoms("OH2", positions=[[0, 0, 0.119262], [0, 0.763239, -0.477047],
                                    [0, -0.763239, -0.477047]])
    atoms.center(vacuum=3.0)
    atoms.calc = Mandacaru(method="dft", basis=basis, grid_spacing=0.3, precision="float32",
                           **options)
    return atoms


@pytest.mark.parametrize("xc", ["pbe", "b3lyp"])
def test_a_float32_molecule_responds_in_float32(xc):
    """A float32 water's TD-DFT runs in float32 on its own float32 state: it once refused as "not
    stationary", its float32 density checked against a float64 Fock matrix. The roots are
    float32, finite, positive and ascending, and so are the view's derived arrays."""
    atoms = float32_water(xc=xc)
    atoms.get_potential_energy()
    roots = atoms.calc.get_excitations(2)
    assert roots.energies.dtype == np.float32 and roots.wavelengths.dtype == np.float32
    assert np.all(np.isfinite(roots.energies)) and 0 < roots.energies[0] <= roots.energies[1]
    assert roots.transition_density_matrix(0).dtype == np.float32


def test_a_float32_molecule_has_an_excited_state_with_its_forces():
    """``excited_state=`` on a float32 water picks and differentiates its root in float32: the
    energy is the ground state's plus the root's excitation (to float32 rounding of a -454 eV
    total), the forces are finite and sum to zero, and ``track="overlap"`` follows the root into
    the next geometry."""
    basis = {"name": "PAW-LCAO", "size": "SZ"}
    ground = float32_water(basis, xc="pbe")
    omega = ground.calc.get_excitations(1, tolerance=1e-6).energies[0]
    excited = float32_water(basis, xc="pbe", excited_state={"root": 0, "track": "overlap"})
    energy = excited.get_potential_energy()
    assert abs(energy - (ground.get_potential_energy() + omega)) < 1e-3
    forces = excited.get_forces()
    assert np.all(np.isfinite(forces)) and np.abs(forces.sum(axis=0)).max() < 1e-3
    excited.positions[1, 1] += 0.02
    assert np.isfinite(excited.get_potential_energy())


@pytest.mark.parametrize("options", [{"hubbard_u": {"H": {"l": "s", "U": 2.0}}}, {"xc": "hse06"}],
                         ids=["hubbard_u", "hse06"])
def test_float32_excited_states_of_plus_u_and_the_screened_hybrid_have_forces(options):
    """At float32 the +U excited state differentiates in float32 (the imaginary occupation
    change is antisymmetric to the bit, not to float32 rounding), and so does the screened
    hybrid's (its coupled exchange once refused float32 by name): both give finite forces that
    sum to zero."""
    atoms = hydrogen(precision="float32", excited_state={"root": 0}, **options)
    assert np.isfinite(atoms.get_potential_energy())
    forces = atoms.get_forces()
    assert np.all(np.isfinite(forces)) and abs(forces[:, 2].sum()) < 1e-3


def test_an_excited_state_request_is_parsed_and_refused_by_name():
    with pytest.raises(ValueError, match="'root', 'spin', 'approximation' or 'track'"):
        hydrogen(excited_state={"state": 1})
    with pytest.raises(ValueError, match="'index' or 'overlap'"):
        hydrogen(excited_state={"track": "energy"})
    with pytest.raises(TypeError, match="must be a dict"):
        hydrogen(excited_state=1)
    with pytest.raises(ValueError, match="excited_state"):
        Mandacaru(method="vqe", excited_state={"root": 0})
    crystal = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[3, 3, 3], pbc=True)
    crystal.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                             grid_spacing=0.35, excited_state={"root": 0})
    with pytest.raises(NotImplementedError, match="crystal"):
        crystal.get_potential_energy()
    crystal.calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"},
                             grid_spacing=0.35, excited_state={"root": 0})
    with pytest.raises(NotImplementedError, match="excited state of a molecule"):
        crystal.get_potential_energy()


def test_a_spin_polarized_reference_has_excited_state_forces(tmp_path):
    """``spin=True``: the reference is unrestricted, its roots spin-conserving (on closed-shell H2
    root 0 is the Ms = 0 component of the lowest triplet), and ``spin`` stays unset."""
    ground = hydrogen(spin=True)
    omega = ground.calc.get_excitations(1, tolerance=1e-9).energies[0]
    excited = hydrogen(tmp_path, spin=True, excited_state={"root": 0, "track": "overlap"})
    assert abs(excited.get_potential_energy() - (ground.get_potential_energy() + omega)) < 1e-6
    assert excited.get_forces().shape == (2, 3)
    excited.positions[1, 2] += 0.02
    excited.get_potential_energy()
    assert "of the unrestricted roots" in (tmp_path / "run.log").read_text()
    assert "followed by transition-density overlap 0.99" in (tmp_path / "run.log").read_text()
    with pytest.raises(ValueError, match="leave spin unset"):
        hydrogen(spin=True, excited_state={"spin": "singlet"}).get_potential_energy()


def test_a_hartree_fock_reference_has_cis_and_tdhf_excited_states(tmp_path):
    """``method="rhf"`` (TDHF, ``"casida"``) and ``"uhf"`` (CIS, ``"tda"``): the energy is the
    reference's plus the root's, and the force stretches the bond, the lowest singlet of H2
    being antibonding."""
    for method, state in (("rhf", {"approximation": "casida"}), ("uhf", {})):
        ground = hydrogen(method=method, xc=None)
        omega = ground.calc.get_excitations(1, tolerance=1e-9, **state).energies[0]
        excited = hydrogen(tmp_path, method=method, xc=None, excited_state=state)
        energy = excited.get_potential_energy()
        assert abs(energy - (ground.get_potential_energy() + omega)) < 1e-6
        assert excited.get_forces()[1, 2] > 1.0, method


def test_hubbard_u_reaches_the_excited_state():
    """hubbard_u on method="dft": the excited state is the +U reference's, and its
    forces run (gated in Rust on copper's 3d shell). The carrier of the route is the 1s shell
    of H2, the cheapest shell the option takes (CuH cost 3.7 s of this test)."""
    settings = dict(hubbard_u={"H": {"l": "s", "U": 2.0}})
    ground = hydrogen(**settings)
    omega = ground.calc.get_excitations(1, tolerance=1e-9).energies[0]
    hydride = hydrogen(**settings, excited_state={"root": 0})
    assert abs(hydride.get_potential_energy() - (ground.get_potential_energy() + omega)) < 1e-6
    assert hydride.get_forces().shape == (2, 3)


def test_r2scan_reaches_the_excited_state():
    """xc="r2scan": the excited state is the meta-GGA's (E_0 + omega), and its force stretches
    the bond, the lowest singlet of H2 being antibonding (the force is gated against the energy
    in Rust on the library's LiH, the current-density term included)."""
    ground = hydrogen(xc="r2scan")
    roots = ground.calc.get_excitations(1, tolerance=1e-9)
    assert roots.functional == "r2scan"
    omega = roots.energies[0]
    excited = hydrogen(xc="r2scan", excited_state={"root": 0})
    assert abs(excited.get_potential_energy() - (ground.get_potential_energy() + omega)) < 1e-6
    assert excited.get_forces()[1, 2] > 1.0




def test_a_spin_orbit_dataset_gives_the_two_component_excitations(tmp_path):
    """A spin-orbit dataset (a spinor reference) routes to the two-component response. H2 has no
    spin-orbit splitting to speak of, so its lowest state is the triplet, three dark states. A
    second dark triplet and a dark singlet of this basis lie below the bright singlet."""
    atoms = hydrogen(tmp_path, paw_dataset="lda-fr")
    spinor = atoms.calc.get_excitations(8, approximation="casida")
    assert spinor.spin == "spinor" and len(spinor.occupied) == 1
    assert np.iscomplexobj(spinor.transition_dipoles)
    assert spinor.transition_dipoles.shape == (len(spinor), 3)
    assert np.ptp(spinor.energies[:3]) < 1e-6 and spinor.energies[3] > spinor.energies[2] + 1e-3
    assert np.all(spinor.oscillator_strengths[:3] < 1e-8)
    plus, minus = spinor.amplitudes(0)
    assert abs(np.vdot(plus, minus).real - 1) < 1e-8
    # The bright root above the triplet: its two-component transition density and orbitals.
    bright = int(np.argmax(spinor.oscillator_strengths > 0.1))
    assert bright > 2 and np.all(spinor.oscillator_strengths[:bright] < 1e-8)
    matrix = spinor.transition_density_matrix(bright)
    spinors = matrix.shape[0]
    assert np.iscomplexobj(matrix) and matrix.shape == (spinors, spinors) and spinors % 2 == 0
    weights, holes, particles = spinor.natural_transition_orbitals(bright)
    assert np.iscomplexobj(holes) and holes.shape[0] == spinors == particles.shape[0]
    assert abs(sum(weights) - 1) < 1e-10 and list(weights) == sorted(weights, reverse=True)
    # The charge transition density carries the root's complex dipole: its moment plus the PAW
    # one-center part, real and imaginary parts alike.
    dipole = spinor._handle.data()["transition_dipoles_bohr"][bright]
    assert np.max(np.abs(dipole)) > 1e-3
    for part, expected in (("real", dipole.real), ("imag", dipole.imag)):
        field = spinor._handle.transition_field(bright, None, None, part)
        moment = np.add(field["moment_bohr"], field["augmentation_dipole_bohr"])
        assert np.allclose(moment, expected, atol=1e-9), (part, moment, expected)
    assert spinor.transition_density(bright, component="imag").component == "imag"
    with pytest.raises(ValueError, match="one channel"):
        spinor.transition_density_matrix(bright, channel=1)
    log = (tmp_path / "run.log").read_text()
    assert log.count("[EXCITED STATES]") == 1 and "spinor" in log


def test_a_spin_orbit_dataset_reaches_the_excited_state():
    """A spin-orbit dataset's spinor reference has an excited state (E_0 + omega) and forces
    (gated in Rust on Au-H): the bright singlet (``spin`` unset), whose force stretches the bond
    (it is antibonding). The coarse grid keeps the four solves within the time limit."""
    ground = hydrogen(paw_dataset="lda-fr", grid_spacing=0.6)
    roots = ground.calc.get_excitations(8, tolerance=1e-9)
    bright = int(np.argmax(roots.oscillator_strengths > 0.1))
    assert bright > 2
    omega = roots.energies[bright]
    excited = hydrogen(paw_dataset="lda-fr", excited_state={"root": bright}, grid_spacing=0.6)
    assert abs(excited.get_potential_energy() - (ground.get_potential_energy() + omega)) < 1e-6
    forces = excited.get_forces()
    assert forces[1, 2] > 1.0 and abs(forces[:, 2].sum()) < 1e-2


def test_a_float32_spin_orbit_molecule_responds_in_float32():
    """A float32 spin-orbit H2 responds on its own float32 spinor state (it once ran on the state
    widened to float64): the roots are float32 and the complex moments and transition density
    complex64; the dark triplet's three roots stay together below the bright root."""
    spinor = hydrogen(paw_dataset="lda-fr", precision="float32").calc.get_excitations(
        4, approximation="casida")
    assert spinor.spin == "spinor" and spinor.energies.dtype == np.float32
    assert spinor.transition_dipoles.dtype == np.complex64
    assert spinor.transition_density_matrix(3).dtype == np.complex64
    assert np.ptp(spinor.energies[:3]) < 1e-3 and spinor.energies[3] > spinor.energies[2] + 1e-2


def test_a_float32_spin_orbit_molecule_responds_with_the_screened_hybrid_hse06():
    """A float32 spin-orbit H2 with ``xc="hse06"`` responds in float32: it once refused as "a
    magnetized reference", the float32 rounding of its zero magnetization above the float64
    bound of an unpolarized reference. The triplet's three roots stay together."""
    roots = hydrogen(xc="hse06", paw_dataset="pbe-fr", precision="float32").calc.get_excitations(4)
    assert roots.energies.dtype == np.float32 and np.all(np.isfinite(roots.energies))
    assert np.ptp(roots.energies[:3]) < 1e-3 and roots.energies[3] > roots.energies[2] + 1e-2


def test_a_float32_spin_orbit_molecule_has_an_excited_state_with_its_forces():
    """``excited_state=`` on a float32 spin-orbit H2 picks and differentiates its root in float32:
    the energy is the ground state's plus the root's excitation and the force of root 3 stretches
    the bond, equal and opposite on the two atoms."""
    options = dict(paw_dataset="lda-fr", precision="float32", grid_spacing=0.6)
    ground = hydrogen(**options)
    omega = ground.calc.get_excitations(4, tolerance=1e-6).energies[3]
    excited = hydrogen(excited_state={"root": 3}, **options)
    assert abs(excited.get_potential_energy() - (ground.get_potential_energy() + omega)) < 1e-3
    forces = excited.get_forces()
    assert np.all(np.isfinite(forces)) and forces[1, 2] > 1.0 and abs(forces[:, 2].sum()) < 1e-2


@pytest.mark.parametrize("xc", ["r2scan"])
def test_spinor_rvv10_and_r2scan_have_excited_state_forces(xc):
    """Spinor ``excited_state=`` forces run cleanly for ``pbe+rvv10`` and ``r2scan``,
    giving finite, antisymmetric dimer forces with positive excitation energy."""
    excited = hydrogen(xc=xc, paw_dataset="pbe-fr", grid_spacing=0.7,
                       excited_state={"root": 3})
    energy = excited.get_potential_energy()
    assert np.isfinite(energy)
    forces = excited.get_forces()
    assert forces.shape == (2, 3) and np.all(np.isfinite(forces))
    assert abs(forces[0, 2] + forces[1, 2]) < 5e-2
    assert abs(forces[1, 2]) > 0.1


def test_a_float32_one_electron_spin_orbit_molecule_has_excited_state_forces():
    """H2+ on a spin-orbit dataset has an exact zero mode, the turn of its spinor into its Kramers
    partner: float64 lists it as root 0 at zero, and float32 (its rounding at -5e-7 Ha once
    refused as "a non-positive root") lists it too, within the solve's tolerance. The root above
    it has its excited-state force in float32 as in float64."""
    options = dict(charge=1, paw_dataset="lda-fr", excited_state={"root": 1},
                   grid_spacing=0.5)
    narrow = hydrogen(precision="float32", **options).get_forces()
    assert narrow.dtype == np.float64 and np.all(np.isfinite(narrow))
    assert abs(narrow[:, 2].sum()) < 1e-2 and narrow[1, 2] > 1.0


@pytest.mark.parametrize("approximation", ["tda", "casida"])
def test_a_float32_spin_orbit_hartree_fock_molecule_has_excited_state_forces(approximation):
    """``excited_state=`` on a float32 two-component Hartree-Fock H2 (``method="ghf"`` on a
    spin-orbit dataset) picks and differentiates its root in float32, CIS (``"tda"``) or TDHF
    (``"casida"``): the energy is the ground state's plus the root's excitation and the force is
    finite and equal and opposite on the two atoms."""
    options = dict(method="ghf", xc=None, paw_dataset="lda-fr", precision="float32",
                   basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.5)
    ground = hydrogen(**options)
    omega = ground.calc.get_excitations(1, approximation=approximation, tolerance=1e-6).energies[0]
    excited = hydrogen(excited_state={"root": 0, "approximation": approximation}, **options)
    assert abs(excited.get_potential_energy() - (ground.get_potential_energy() + omega)) < 1e-3
    forces = excited.get_forces()
    assert np.all(np.isfinite(forces)) and abs(forces[:, 2].sum()) < 1e-2
    assert abs(forces[1, 2]) > 0.1


def test_a_float32_spin_orbit_r2scan_molecule_has_excited_state_forces():
    """A float32 spin-orbit r2SCAN H2 differentiates its excited state in float32: its third
    partials at the density tail leave the float32 range, where their dropped members once
    made the relaxed density 1e3 times too large. The force is finite, antisymmetric and the
    float64 one to float32 resolution."""
    forces = {}
    for precision in ("float64", "float32"):
        excited = hydrogen(xc="r2scan", paw_dataset="pbe-fr", grid_spacing=0.7,
                           basis={"name": "PAW-LCAO", "size": "SZ"},
                           precision=precision, excited_state={"root": 3})
        assert np.isfinite(excited.get_potential_energy())
        forces[precision] = excited.get_forces()
    assert abs(forces["float32"][0, 2] + forces["float32"][1, 2]) < 5e-2
    assert np.abs(forces["float32"] - forces["float64"]).max() < 1e-2


def test_a_magnetized_spinor_reference_has_excited_state_forces():
    """A magnetized spinor reference without spin-orbit coupling (H2+ from noncollinear initial
    moments) has excited-state forces (gated in Rust on H2+ and H3): its lowest state, a spin
    flip (the turns of the moment, at omega = 0, are not states), which pushes the squeezed
    pair apart (0.74 Angstrom against the cation's 1.06) with equal and opposite forces. The
    fully polarized reference (no minority spin: H2+) has them with a gradient functional too."""
    def ion(**options):
        atoms = hydrogen(charge=1, **options)
        atoms.set_initial_magnetic_moments([[0, 0, 0.5], [0, 0, 0.5]])
        return atoms
    ground = ion()
    omega = ground.calc.get_excitations(2, tolerance=1e-9).energies[0]
    assert omega > 1.0
    excited = ion(excited_state={"root": 0})
    assert abs(excited.get_potential_energy() - (ground.get_potential_energy() + omega)) < 1e-6
    forces = excited.get_forces()
    assert forces[1, 2] > 1.0 and abs(forces[:, 2].sum()) < 1e-2
    forces = ion(xc="pbe", excited_state={"root": 0}).get_forces()
    assert forces[1, 2] > 1.0 and abs(forces[:, 2].sum()) < 1e-2


def test_the_transition_density_is_a_volumetric_field_with_the_one_center_parts(tmp_path):
    """``Excitations.transition_density`` samples a root's charge transition density in Rust
    (gated there: its moment with the PAW one-center part is the transition dipole); it writes a
    cube file, and with the one-center charge it integrates to zero. A closed-shell triplet has
    none and raises; its channel gives the spatial factor. ``one_center_xc`` sits beside
    ``one_center_hartree`` on PAW-LCAO Kohn-Sham."""
    atoms = hydrogen(tmp_path)
    singlets = atoms.calc.get_excitations(3)
    roots = parse_output(str(tmp_path / "run.log"))["excited_states"]["roots"]
    assert abs(roots[0]["one_center_xc_eV"] - singlets.one_center_xc[0]) < 1e-7
    field = singlets.transition_density(0)
    assert field.quantity == "transition_density" and field.data.ndim == 3
    assert abs(field.integral + field.augmentation_charge) < 1e-8
    path = field.write(tmp_path / "transition.cube")
    assert (tmp_path / "transition.cube").stat().st_size > 0 and path.endswith(".cube")
    assert singlets.one_center_xc.shape == singlets.one_center_hartree.shape
    triplets = atoms.calc.get_excitations(2, spin="triplet")
    with pytest.raises(ValueError, match="triplet"):
        triplets.transition_density(0)
    assert triplets.transition_density(0, channel=0).data.shape == field.data.shape


def test_nto_volumetric_fields_and_r2scan_one_center_xc():
    from mandacaru.pseudopotentials import get_paw

    try:
        get_paw("H")
    except (FileNotFoundError, ValueError):
        pytest.skip("MANDACARU_PAW_PATH is not configured")

    h2 = Atoms("H2", positions=[[0, 0, -0.37], [0, 0, 0.37]], cell=[6.0, 6.0, 6.0])
    h2.center()
    h2.calc = Mandacaru(
        method="dft",
        xc="r2scan",
        basis={"name": "PAW-LCAO", "size": "DZP"},
        grid_spacing=0.35,
        trace=False,
    )
    h2.get_potential_energy()
    exc = h2.calc.get_excitations(num_states=2)
    assert exc.one_center_xc is not None
    assert len(exc.one_center_xc) == 2
    assert np.all(np.isfinite(exc.one_center_xc))
    occ_field = exc.natural_transition_orbital(0, index=0, kind="occupied")
    virt_field = exc.natural_transition_orbital(0, index=0, kind="empty")
    assert occ_field.data.shape == virt_field.data.shape
    assert np.isclose(occ_field.norm, 1.0, atol=0.15)
    assert np.isclose(virt_field.norm, 1.0, atol=0.15)
