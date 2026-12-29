"""``sector="symmetry"``: the number sector restricted to the symmetry labels of the reference.

The restriction itself (labels, counting, the basis, the dropped generators, exactness) is Rust and
is pinned in ``crates/mandacaru-core/tests/quantum/sector.rs``. These tests pin what Python owns:
the option table of ``sector=`` (resolved natively, ``request::resolve_sector``, and pinned in
``crates/mandacaru-engine/src/request.rs``) as the calculator reads it, its refusals by name, the
size of the problem's basis on H2 (``problem.dimension``) and the shot-path refusal.
"""
import pytest
from ase import Atoms

from mandacaru import Mandacaru

OPTIONS = {"basis": {"name": "NAO-AE", "size": "SZ"}, "trace": False, "atomic_units": True}


def flags(sector, **options):
    calc = Mandacaru(method="vqe", sector=sector, **OPTIONS, **options)
    return calc._sector, calc._symmetry_sector


class TestOptionTable:
    @pytest.mark.parametrize(
        ("sector", "options", "expected"),
        [
            (None, {}, (True, False)),
            (True, {}, (True, False)),
            (False, {}, (False, False)),
            ("symmetry", {}, (True, True)),
            # The default leaves the number sector where the pool or the ansatz do, not the
            # tapering: a tapered register keeps the number sector (its image), as does the
            # symmetry sector.
            (None, {"pool": "qubit"}, (False, False)),
            (None, {"taper": True}, (True, False)),
            (True, {"taper": True}, (True, False)),
            (False, {"taper": True}, (False, False)),
            ("symmetry", {"taper": True}, (True, True)),
            (None, {"taper": True, "ansatz": "hva"}, (False, False)),
            (True, {"pool": "qubit"}, (True, False)),
        ],
    )
    def test_the_flags_the_native_problem_takes(self, sector, options, expected):
        assert flags(sector, **options) == expected

    @pytest.mark.parametrize(
        ("options", "word"),
        [
            ({"ansatz": "hva"}, "hva"),
            ({"pool": "qubit"}, "qubit"),
        ],
    )
    def test_a_combination_the_sector_cannot_hold_is_refused_by_name(self, options, word):
        with pytest.raises(ValueError, match=word):
            flags("symmetry", **options)

    @pytest.mark.parametrize("options", [{"ansatz": "hva"}, {"taper": True, "ansatz": "hva"}])
    def test_an_explicit_number_sector_with_the_ansatz_is_refused(self, options):
        with pytest.raises(ValueError, match="ansatz='hva'"):
            flags(True, **options)

    def test_an_unknown_name_is_refused(self):
        with pytest.raises(TypeError, match="'symmetry'"):
            flags("full")

    def test_a_spin_orbit_pool_is_not_refused_before_the_model_is_known(self):
        # The constructor has no model, so it cannot tell a spin-orbit dataset (whose model takes
        # this pool with the symmetry sector) from a collinear one: the build resolves the option
        # again with the real answer, and refuses the pool there on a collinear model.
        assert flags("symmetry", pool="spin-orbit") == (True, True)
        assert flags(None, pool="spin-orbit") == (False, False)


def h2(**options):
    atoms = Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.74)], cell=[8.0] * 3)
    atoms.center()
    atoms.calc = Mandacaru(method="vqe", **OPTIONS, **options)
    return atoms


class TestH2:
    @pytest.fixture(scope="class")
    def problems(self):
        out = {}
        for name, sector in (("number", True), ("symmetry", "symmetry")):
            atoms = h2(sector=sector)
            atoms.get_potential_energy()
            out[name] = atoms.calc.problem
        return out

    def test_the_symmetry_sector_is_a_part_of_the_number_sector(self, problems):
        assert problems["number"].dimension == 4
        assert problems["number"].symmetry_sector is None
        sector = problems["symmetry"].symmetry_sector
        assert problems["symmetry"].dimension == sector["dimension"] == 2
        assert sector["number_dimension"] == 4
        assert sector["z2"] and sector["momentum_mesh"] is None and sector["point"] == []
        # The sector's own generator search reports its noise cut, like the tapering's.
        assert sector["cut"]["tolerance"] == 1e-8
        assert sector["cut"]["dropped"] >= 0 and 0 <= sector["cut"]["norm"] <= 1e-6

    def test_the_register_is_not_tapered(self, problems):
        assert problems["symmetry"].num_qubits == problems["number"].num_qubits == 4
        assert problems["symmetry"].taper is None

    def test_a_dropped_generator_is_named(self, problems):
        assert problems["symmetry"].symmetry_sector["dropped"]
        assert len(problems["symmetry"].pool_terms) < len(problems["number"].pool_terms)

    def test_a_shot_based_run_is_refused_by_name(self):
        with pytest.raises(ValueError, match="state-vector basis"):
            h2(sector="symmetry", shots=100)


class TestTaperedH2:
    """The tapered sector: ``taper=True`` keeps the number sector, whose image is the basis."""

    @pytest.fixture(scope="class")
    def runs(self):
        out = {}
        for name, options in (("number", {"sector": True}), ("tapered", {"taper": True}), ("whole", {"taper": True, "sector": False})):
            atoms = h2(**options)
            out[name] = (atoms.get_potential_energy(), atoms.calc.problem)
        return out

    def test_the_tapered_basis_is_the_image_of_the_number_sector(self, runs):
        assert runs["number"][1].dimension == 4
        assert runs["tapered"][1].dimension == 2
        assert runs["tapered"][1].taper is not None
        assert runs["tapered"][1].num_qubits < runs["number"][1].num_qubits
        # What tapering reports: what each generator is, and what the noise cut dropped.
        taper = runs["tapered"][1].taper
        assert len(taper["kinds"]) == taper["removed"]
        assert set(taper["kinds"]) <= {"alpha parity", "beta parity", "total parity", "spatial"}
        assert 0 <= taper["spatial"] <= taper["removed"]
        assert taper["cut"]["tolerance"] == 1e-8
        assert taper["cut"]["dropped"] >= 0 and 0 <= taper["cut"]["norm"] <= 1e-6

    def test_the_whole_tapered_register_is_kept_with_the_sector_off(self, runs):
        problem = runs["whole"][1]
        assert problem.dimension == 2 ** problem.num_qubits

    def test_the_energy_is_the_untapered_one(self, runs):
        assert runs["tapered"][0] == pytest.approx(runs["number"][0], abs=1e-5)
        assert runs["whole"][0] == pytest.approx(runs["number"][0], abs=1e-5)
