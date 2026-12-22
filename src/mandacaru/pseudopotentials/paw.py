# -*- coding: utf-8 -*-
# file: pseudopotentials/paw.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

r"""PAW-LCAO and UPAW-LCAO datasets: the view the basis and the integral engines read, the
libraries, and the family registry.

A dataset is Bloechl's projector-augmented-wave transformation (PRB 50, 17953) with a
frozen core, carried on a *localized* basis -- the bound smooth partial waves and their
multiple-zeta hierarchy -- rather than on plane waves, which is what the **-LCAO** says.
Everything numerical about one is native (``mandacaru-core``):

- generation -- the reference atom, the smooth waves, the projectors, the one-center
  terms, the Dirac spin-orbit chain and the search that repairs a ghost state
  (``paw::generate``), reached through :func:`generate_paw` / :func:`generate_upaw`
  (:mod:`.generation`);
- the file record (``paw::record``), reached through :mod:`.record` and
  :func:`~.io.load_pseudopotential`;
- the checks (``paw::diagnose``): :func:`paw_spectrum`, :func:`log_derivative_paw`,
  :func:`reconstruct_ae` and :func:`report_paw` (:mod:`.diagnostics`).

What stays here is the :class:`PAWDataset` / :class:`PAWChannel` view (arrays by channel, the
local potential through the engine's spline), the library readers and writers
(:func:`get_paw`, :func:`get_upaw`; the libraries are written by ``mandacaru-build``),
and the registration of the two families.

UPAW-LCAO (``basis="UPAW-LCAO"``) is the same construction at ``norm_deficit = 0``
(Ivanov *et al.*, arXiv:2408.03159): the transformation is unitary and the overlap operator
is the identity.  Its library holds no format-3 data, so its datasets are generated on
demand, in the engine, and cached for the process; a format-3 library built with
``mandacaru-build --pp UPAW`` and named by ``MANDACARU_UPAW_PATH`` is read instead.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np

from .. import _native
from .confinement import CONFINEMENT_DEFAULT_OPTIONS, CONFINEMENT_OPTIONS
from .dataset import Channel, PseudoPotential
from .environment import DEFAULT_XC
from .generation import SearchReport, generate_paw, generate_upaw
from .native_context import context

#: Registry name of the family (no aliases).  The **-LCAO** is not decoration:
#: this is Bloechl's projector-augmented-wave transformation carried on a
#: *localized* basis -- the bound smooth partial waves and their multiple-zeta
#: hierarchy -- rather than on plane waves, which is what the name of a basis
#: set has to say.  The method it implements is still PAW-LCAO.
FAMILY = "paw-lcao"

#: Registry name of the **unitary** variant (``basis="UPAW-LCAO"``).
UPAW_FAMILY = "upaw-lcao"

#: Radial points of the compensation charge's atom-centered quadrature.
COMPENSATION_RADIAL_POINTS = 48
#: Projector basis sampled on the molecular grid (:meth:`PAWDataset.projector_set`).
DEFAULT_PROJECTOR_BASIS = "raw"


# --------------------------------------------------------------------------- #
# One channel and one dataset: the view.
# --------------------------------------------------------------------------- #

@dataclass
class PAWChannel(Channel):
    """One PAW-LCAO channel: the shared :class:`Channel` plus the partial-wave sets.

    ``pseudo_radial``/``eigenvalue``/``coefficients`` describe the first
    (bound) smooth partial wave, which is also the first-zeta basis function.
    All matrices are ``(n, n)`` over the radial partial waves of the channel.
    ``occupations`` gives each partial wave's electrons in the reference
    atom: a scattering reference holds none, and a semicore channel has two
    bound, occupied references (sodium's 2s and 3s); ``occupation`` is
    their sum.
    """

    reference_energies: list = field(default_factory=list)   # Hartree
    occupations: list = field(default_factory=list)          # per wave: electrons
    wavevectors: list = field(default_factory=list)          # per wave: q_n
    wave_coefficients: list = field(default_factory=list)    # per wave: c_n
    ae_waves: list = field(default_factory=list)             # per wave: phi(r)
    pseudo_waves: list = field(default_factory=list)         # per wave: phi~(r)
    projectors: list = field(default_factory=list)           # per wave: p~(r), dual
    raw_projectors: list = field(default_factory=list)       # per wave: chi(r)
    overlap_correction: np.ndarray = None                    # q_ij (charge)
    norm_correction: np.ndarray = None                       # q^norm_ij (energy)
    kinetic_difference: np.ndarray = None                    # Delta T_ij
    potential_difference: np.ndarray = None                  # Delta V^scr_ij
    coupling_screened: np.ndarray = None                     # D^scr_ij
    coupling: np.ndarray = None                              # D^ion_ij
    vanderbilt: np.ndarray = None                            # B_ij
    duality_error: float = 0.0                               # max |<p|phi~> - 1|
    overlap_minimum: float = 1.0                             # min eig of S in channel
    asymmetry: float = 0.0                                   # max |D^scr - D^scr^T|
    consistency_error: float = 0.0                           # |D^scr - dT - dV|
    residual_kinetic: list = field(default_factory=list)     # Hartree per wave
    q_cut: float = None

    def __repr__(self) -> str:
        energies = ", ".join(f"{e:+.4f}" for e in self.reference_energies)
        q = ([float(f"{float(self.overlap_correction[i][i]):.4f}")
              for i in range(len(self.overlap_correction))]
             if self.overlap_correction is not None else [])
        return (f"PAWChannel(l={self.l}, n={self.n}, eps=[{energies}] Ha, "
                f"rc={self.r_cut:.3f} Bohr, {len(self.projectors)} projectors, "
                f"q_ii={q})")


def _deficit_label(norm_deficit) -> str:
    """``norm_deficit`` as printed: a zero deficit is a unitary dataset."""
    if norm_deficit is None:
        return "free"
    return f"{float(norm_deficit):g}" + (" (unitary)" if norm_deficit == 0 else "")


@dataclass
class PAWDataset(PseudoPotential):
    r"""A PAW-LCAO dataset: local potential, projectors, one-center matrices.

    Inherits the :class:`~.dataset.PseudoPotential` layout so the valence
    basis (:func:`~.orbitals.pseudo_basis`, first zeta = the bound smooth
    partial wave), the local-potential sampler (:meth:`local_potential`,
    the **ionic** :math:`\tilde v^{ion}`) and the multiple-zeta hierarchy work
    unchanged; every ``channels[l]`` is a :class:`PAWChannel`.  ``projectors``
    maps ``l -> [p~_1(r), p~_2(r)]``, ``coupling`` maps ``l -> D^ion``, and
    ``overlap_correction`` maps ``l -> q`` -- the two block matrices the
    molecular path hands to :class:`~mandacaru.core.hamiltonian.MolecularIntegrals`.
    """

    coupling: dict = field(default_factory=dict)             # l -> D^ion (n, n)
    coupling_screened: dict = field(default_factory=dict)    # l -> D^scr
    overlap_correction: dict = field(default_factory=dict)   # l -> q (charge)
    norm_correction: dict = field(default_factory=dict)      # l -> q^norm
    kinetic_difference: dict = field(default_factory=dict)   # l -> Delta T
    v_local_screened: np.ndarray = None
    core_density: np.ndarray = None                          # n_c(r)
    smooth_core_density: np.ndarray = None                   # n~_c(r)
    #: Format 4: the kinetic-energy density of the model core on ``r`` (``None`` for a format 3
    #: record, whose engine uses the von Weizsaecker form of ``smooth_core_density``) and the
    #: core-hole configuration the atom was generated with (``"gs"``, ``"fch1s"``, ...).
    smooth_core_tau: np.ndarray | None = None
    core_hole: str | None = None
    r_cut_local: float = 0.0
    local_shift: float = 0.0
    compensation_radius: float = 0.0                         # r_g (Bohr)
    compensation_charge: float = 0.0                         # Q of n^ (electrons)
    hartree_screening: float = 0.0                           # int v_H[n~+n^] g
    one_center_energy: float = 0.0                           # frozen constant
    energies: dict = field(default_factory=dict)             # bookkeeping (Ha)
    q_cut: float | None = None
    energy_offset: float | None = None
    norm_deficit: float | None = None
    #: How the reference atom was solved.  Defaults describe the *pre-
    #: relativistic* construction, so a dataset that does not say carries no
    #: false provenance; a generated or a stored record always has the real values.
    xc: str = "lda"
    relativity: str = "none"
    #: Record of the nonlinear core correction, and channels added above the
    #: highest valence l.
    nlcc: dict = field(default_factory=dict)
    extra_l: int = 0
    #: Occupied valence subshells generated into the frozen core instead
    #: (``(n, l)`` pairs); their channel scatters at positive energy.
    frozen_subshells: tuple = ()
    #: Filled core subshells generated into the valence instead (``(n, l)``
    #: pairs): their states are occupied references of their channels.
    semicore_subshells: tuple = ()
    #: ``l -> D_SO``, the one-center spin-orbit difference of the channel.
    #: Empty unless the dataset was generated with ``relativity="dirac"``.
    #: These multiply the dataset's **own** projectors -- there is one set
    #: per l, not one per j -- so the overlap
    #: operator is untouched and stays diagonal in spin.
    spin_orbit: dict = field(default_factory=dict)
    #: What its generator could not remove (``ghosts="flag"``):
    #: ``{"ghosts": {l: eps_0 - eps_ref}, "phases": {l: (near, far)}}``.
    #: Empty for a clean dataset.  Stored in the file; loading a dataset that
    #: has any raises a :class:`~.defects.GhostStateWarning`.
    defects: dict = field(default_factory=dict)
    #: What the search of :func:`generate_paw` noted (:class:`~.generation.SearchReport`);
    #: ``None`` for a dataset read from a file.
    search: SearchReport | None = None
    #: The frozen core's subshells (``n``, ``l``, ``occupation``, ``energy``, ``table`` and the
    #: radial ``orbital``); empty for a species without a core.
    core_states: list = field(default_factory=list)
    #: Generator provenance metadata (``None`` for files written before provenance existed).
    provenance: dict | None = None

    def projector_radius(self, l: int) -> float:
        """Radius beyond which channel ``l``'s projectors vanish and the
        smooth wave obeys the all-electron equation: its own ``r_cut``, or
        the local potential's ``r_cut_local`` when that is larger
        (the engine's channel assembly, ``paw::generate::assemble``)."""
        radii = self.__dict__.get("_projector_radii")
        if radii is None:
            from .record import record_of

            radii = self._projector_radii = _native.paw_projector_radii(context(), *record_of(self))
        return float(radii[int(l)])

    @property
    def has_spin_orbit(self) -> bool:
        """Whether this dataset carries a spin-orbit term."""
        return bool(self.spin_orbit)

    def _local(self, radius):
        """``(v_local, dv_local/dr)`` at ``radius``: the engine's spline of the table
        (``paw::record::values``), flat below the first point, the ionic tail beyond
        the last."""
        radius = np.asarray(radius, dtype=float)
        values, slopes = _native.paw_local_value(
            context(), np.ascontiguousarray(self.r, dtype=np.float64),
            np.ascontiguousarray(self.v_local, dtype=np.float64), float(self.valence_charge),
            np.ascontiguousarray(radius.reshape(-1), dtype=np.float64))
        return values.reshape(radius.shape), slopes.reshape(radius.shape)

    def local_potential(self, radius) -> np.ndarray:
        r"""The ionic local potential at arbitrary radii (Bohr), **C\ :sup:`2`**.

        Interpolated with a cubic spline rather than linearly: the PAW-LCAO force is
        the derivative of the energy, and a piecewise-linear potential puts a
        kink at every table point, which left the analytic and finite-difference
        forces depending on their step at the 1e-2 eV/Angstrom level.  Beyond
        the table the potential is the ionic tail :math:`-Z_{ion}/r`; below its
        first point it is flat.
        """
        return self._local(radius)[0]

    def local_potential_derivative(self, radius) -> np.ndarray:
        """``d/dr`` of :meth:`local_potential`, analytic: the spline's
        derivative inside the table (zero below its first point, where the
        potential is flat), ``Z_ion/r^2`` beyond it."""
        return self._local(radius)[1]

    def reference_energies(self, l: int) -> list:
        return list(self.channels[int(l)].reference_energies)

    def projector_set(self, l: int, basis: str = "dual"):
        r"""``(functions, D, q)`` of channel ``l`` in one of the two
        equivalent projector bases.

        ``"dual"``: the PAW-LCAO projectors :math:`\tilde p_i` with the blocks
        :math:`D^{ion}` and :math:`q` as stored.  ``"raw"``: the smooth
        :math:`\chi_k = (\varepsilon_k - T - \tilde v^{scr})\tilde\varphi_k`
        they were built from, with the transformed blocks
        :math:`B^{-1} D B^{-T}` and :math:`B^{-1} q B^{-T}` -- the same
        operators :math:`\sum|\tilde p\rangle D\langle\tilde p|` and
        :math:`\sum|\tilde p\rangle q\langle\tilde p|` exactly, but the
        functions the grid samples are much softer (the dual projectors mix
        two nearly parallel :math:`\chi` with large coefficients, so their
        smooth parts cancel; on a 0.25-0.30 Angstrom grid their norm ratios
        fall to 0.76 while the raw ones stay within 10 %).
        """
        channel = self.channels[int(l)]
        D, q = _native.paw_projector_basis_transform(
            context(),
            np.ascontiguousarray(channel.vanderbilt, dtype=np.float64),
            np.ascontiguousarray(channel.coupling, dtype=np.float64),
            np.ascontiguousarray(channel.overlap_correction, dtype=np.float64),
            basis,
        )
        functions = list(channel.raw_projectors) if basis == "raw" else list(channel.projectors)
        return functions, D, q

    def __repr__(self) -> str:
        sorted_channels = sorted(self.channels)
        channels = ", ".join(f"l={l}x{len(self.projectors.get(l, []))}"
                             for l in sorted_channels)
        return (f"PAWDataset({self.symbol}, Z_ion={self.valence_charge:g}, "
                f"[{channels}], rg={self.compensation_radius:.2f}, "
                f"Q^={self.compensation_charge:+.4f}, "
                f"E1c={self.one_center_energy:+.4f} Ha, "
                f"deficit={_deficit_label(self.norm_deficit)}"
                f"{', GHOSTED' if (self.defects or {}).get('ghosts') else ''}"
                f"{', SCATTERING OFF' if (self.defects or {}).get('phases') else ''})")


# --------------------------------------------------------------------------- #
# Libraries.
# --------------------------------------------------------------------------- #

def paw_library_path(paw_dataset=None, xc: str = DEFAULT_XC, *,
                     must_exist: bool = True,
                     relativity: str = "scalar") -> str:
    """The PAW-LCAO library folder: ``paw_dataset`` when given, else
    ``$MANDACARU_PAW_PATH/lda-sr`` (``lda-fr`` for ``relativity="dirac"``;
    :func:`.environment.paw_dataset_folder`)."""
    from .environment import paw_dataset_folder
    return paw_dataset_folder(FAMILY, xc, paw_dataset, must_exist=must_exist,
                             relativity=relativity)


_CACHE: dict = {}


def get_paw(symbol: str, paw_dataset=None, xc: str = DEFAULT_XC) -> PAWDataset:
    """Load ``symbol`` from the PAW-LCAO library (cached): ``paw_dataset``, or
    ``$MANDACARU_PAW_PATH/lda-sr``."""
    from .io import load_library_dataset

    return load_library_dataset(
        symbol, paw_library_path(paw_dataset, xc), FAMILY, _CACHE,
        label="PAW-LCAO", noun="dataset")


def upaw_library_path(paw_dataset=None, xc: str = DEFAULT_XC,
                      relativity: str = "scalar") -> str | None:
    """The UPAW-LCAO library folder: ``paw_dataset`` when given, else
    ``$MANDACARU_UPAW_PATH/lda-sr`` (``lda-fr`` for ``relativity="dirac"``), or
    ``None`` when that variable is unset (UPAW-LCAO is then generated on
    demand)."""
    from .environment import upaw_dataset_folder
    return upaw_dataset_folder(xc, paw_dataset, relativity)


def get_upaw(symbol: str, paw_dataset=None, xc: str = DEFAULT_XC) -> PAWDataset:
    """Load ``symbol`` from the UPAW-LCAO library, **or generate it** (cached).

    Unlike PAW-LCAO, the UPAW-LCAO library holds no format-3 data, so its
    datasets are generated on demand: requiring a 92-element build before the
    option can be tried at all would make it unusable.  Generation is a few
    seconds per element (H 0.4 s, O 2.2 s, measured) and the result is cached
    for the process, so a small molecule pays that once.  Build a library with
    ``mandacaru-build --pp UPAW`` to skip it, and it is used whenever it exists.
    """
    from .io import library_file, load_pseudopotential

    folder = upaw_library_path(paw_dataset, xc)
    key = f"{symbol}@{folder}@{xc}@{UPAW_FAMILY}"
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    path = None if folder is None else library_file(symbol, folder)
    if path is not None and os.path.exists(path):
        pp = load_pseudopotential(path)
        family = str(getattr(pp, "family", "")).lower()
        if family != UPAW_FAMILY:
            raise ValueError(f"{path!r} belongs to family {family!r}, not "
                             f"{UPAW_FAMILY!r}")
    else:
        if paw_dataset is not None:
            raise FileNotFoundError(
                f"no UPAW-LCAO dataset for {symbol!r} at {path!r}; build one with "
                f"mandacaru-build --pp UPAW --element {symbol} --output {paw_dataset!r}")
        where = ("MANDACARU_UPAW_PATH is not set" if folder is None
                 else f"no library at {folder!r}")
        warnings.warn(
            f"generating a UPAW-LCAO dataset for {symbol} ({where}); it is "
            f"cached for this process.  Build one once with "
            f"mandacaru-build --pp UPAW --element {symbol} --install to skip "
            f"this.", RuntimeWarning, stacklevel=2)
        pp = _with_file(generate_upaw(symbol, xc=xc), symbol, xc)
    _CACHE[key] = pp
    return pp


_GENERATED: list = []


def _with_file(pp, symbol: str, xc: str):
    """``pp`` written to a folder of this process and carrying its ``source`` and ``content_sha256``.

    A crystal reads its datasets from files (the plane-wave basis and the crystal setup take a path
    per species), so a dataset generated on demand is written once to a temporary folder, removed
    when the process ends.
    """
    import atexit
    import shutil
    import tempfile
    from .io import save_pseudopotential

    if not _GENERATED:
        folder = tempfile.mkdtemp(prefix="mandacaru-upaw-")
        atexit.register(shutil.rmtree, folder, True)
        _GENERATED.append(folder)
    path = save_pseudopotential(pp, os.path.join(_GENERATED[0], f"{symbol}-{xc}.parquet"))
    pp.source = os.path.realpath(path)
    pp.content_sha256 = _native.paw_content_sha256(context(), path)
    return pp


# --------------------------------------------------------------------------- #
# Registration.
# --------------------------------------------------------------------------- #

#: Both PAW-LCAO families filter their basis by default (see
#: :mod:`mandacaru.basis.filtering`).  A PAW-LCAO smooth partial wave is already
#: *built* to be band-limited -- the generator's constrained minimization (``paw::pseudize``)
#: minimizes the kinetic energy beyond ``q_cut`` -- so removing what is left above the
#: grid's Nyquist wave-vector costs little and takes most of the egg-box with
#: it.  ``basis={"name": "PAW-LCAO", "filter_cutoff": False}`` restores
#: the unfiltered basis exactly.
#:
#: ``energy_shift = 0.02`` eV (with ``semicore_zetas = 2``) makes the default PAW-LCAO basis a
#: **confined** one, as for every pseudopotential family
#: (:data:`~.confinement.CONFINEMENT_DEFAULT_OPTIONS`); the polarization shell
#: then defaults to the quasi-Gaussian.
PAW_DEFAULT_OPTIONS = {"filter_cutoff": "default", **CONFINEMENT_DEFAULT_OPTIONS}

#: What a PAW-LCAO / UPAW-LCAO basis dict may say beyond the family-independent
#: options: which projector set is sampled, the confinement options every
#: pseudopotential family shares (:data:`~.confinement.CONFINEMENT_OPTIONS`)
#: and the diffuse shells (:mod:`.diffuse`; off unless written).
PAW_EXTRA_OPTIONS = ("projector_basis",) + CONFINEMENT_OPTIONS + ("diffuse", "ghosts")


def _register(name, description, generate, get, aliases=()):
    """Register the PAW-LCAO family ``name``: the two families share their options and defaults."""
    from .families import COMMON_OPTIONS, PSEUDO_FAMILIES, FamilySpec, register_family

    if name in PSEUDO_FAMILIES:
        return PSEUDO_FAMILIES[name]
    return register_family(FamilySpec(
        name=name, description=description, generate=generate, get=get, norm_conserving=False, aliases=aliases,
        options=COMMON_OPTIONS + PAW_EXTRA_OPTIONS, default_options=dict(PAW_DEFAULT_OPTIONS),
    ))


PAW_FAMILY = _register(
    FAMILY, "projector augmented wave (Bloechl 1994), frozen core, multipole compensation",
    lambda symbol, **options: generate_paw(symbol, **options), get_paw,
)
#: The **unitary** variant (``basis="UPAW-LCAO"``): PAW-LCAO with :math:`q = 0`, so the transformation
#: is unitary and the overlap operator the identity (Ivanov 2024, arXiv:2408.03159). Kept as an option
#: rather than the default: Mandacaru orthogonalizes the augmented overlap anyway, the constraint fixes
#: only the monopole, and the harder waves cost about five times the grid egg-box on oxygen (measured
#: with the generator's smooth waves, ``paw::generate::waves``); the filter, which earns its place for
#: PAW-LCAO, earns it for this family a fortiori.
UPAW_FAMILY_SPEC = _register(
    UPAW_FAMILY, "unitary projector augmented wave (Ivanov 2024, arXiv:2408.03159): PAW-LCAO with q = 0, "
    "so T is unitary and the pseudo states are orthonormal",
    lambda symbol, **options: generate_upaw(symbol, **options), get_upaw, aliases=("unitary-paw-lcao",),
)
