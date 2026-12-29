"""ASE electronic-structure views over a calculator's native state."""

import numpy as np
from .. import _native
from . import bloch as _bloch
from . import kspace as _kspace
from . import nao_ae_bands, nao_ae_spectrum, plane_wave_analysis, plane_waves
from .orbital_fields import OrbitalFields


class ASEProperties(OrbitalFields):
    def set(self, **kwargs):
        """Change constructor options, as ASE ``Calculator.set`` does, and return them.

        The new options are validated exactly as the constructor validates them (an unknown
        name raises ``TypeError``, a bad value the constructor's own error), applied together
        with every option left as it was, and the results are reset, so the next calculation
        uses the new options and never returns the old result. A refused change leaves the
        calculator as it was. Resources the old options held (a scratch folder, the thread
        pool) are released once the new ones are in place.
        """
        if not kwargs:
            return {}
        attached = self._attached_atoms
        merged = {**self._constructor_options, **kwargs}
        before = dict(self.__dict__)
        old_resources = before["resources"]
        with old_resources.lock:
            try:
                self.__dict__.clear()
                type(self).__init__(self, **merged)
            except BaseException:
                new_resources = self.__dict__.get("resources")
                if new_resources is not None and new_resources is not old_resources:
                    new_resources.close()
                self.__dict__.clear()
                self.__dict__.update(before)
                raise
            if "atoms" not in kwargs and attached is not None:
                self._attached_atoms = attached
            # A log-summary hook the old state armed names this object and now reads the new state.
            self._exit_hook_armed = before.get("_exit_hook_armed", False)
        old_resources.close()
        return dict(kwargs)

    def wannier(self, n_functions=None, *, guess="bonds", windows=None,
                bands=None, kpts=None, max_iterations=2000, tolerance=1e-10,
                step=0.5, localization="spread", populations="mulliken",
                exponent=2):
        """Localize periodic Bloch states with the native PAW Wannier solver.

        ``localization`` chooses ``"spread"`` (Marzari-Vanderbilt quadratic
        spread) or ``"populations"`` (periodic Pipek-Mezey atomic charges with
        ``populations="mulliken"`` or ``"lowdin"`` and ``exponent=2`` or ``4``).
        Energy windows use eV on the ASE eigenvalue scale. Centers and
        spreads are returned in Angstrom and Angstrom squared. Raises
        ``ValueError`` for an unconverged SCF, a band group without
        ``windows=`` that is not isolated, or a magnetic spinor subspace with a
        nonzero Chern number.
        """
        from .wannier import calculate

        return calculate(self._calculation_owner(), n_functions, guess=guess, windows=windows, bands=bands, kpts=kpts, max_iterations=max_iterations, tolerance=tolerance, step=step, localization=localization, populations=populations, exponent=exponent)

    def get_partial_charges(self, method="bader", **options):
        """Atomic partial charges (``"mulliken"``, ``"bader"``, ``"hirshfeld"``, or ``"voronoi"``) in e.

        Bader basins are traced on ``grid``, or a grid of ``grid_spacing`` Angstrom (default: the
        calculation's output grid, 0.2 Angstrom for ``NAO-AE``). ``NAO-AE`` integrates the
        density on its atom-centered points, so its ``"hirshfeld"``, ``"voronoi"`` and
        ``"mulliken"`` charges depend on no grid.

        ``options``: ``state``, ``grid``, ``grid_spacing`` and ``interpolate`` of
        :meth:`~mandacaru.results.CalculationResult.partial_charges`.
        """
        return np.asarray(self._calculation_owner().result.partial_charges(
            method, **options)["charges"], dtype=float)

    def get_charges(self, atoms=None):
        """ASE ``get_charges()`` hook mapped to :meth:`get_partial_charges` (in e)."""
        return self._calculation_owner().get_property("charges", atoms)

    def get_magnetic_moments(self, atoms=None):
        """ASE ``get_magnetic_moments()`` hook returning per-atom magnetic moments (in Bohr magnetons)."""
        return self._calculation_owner().get_property("magmoms", atoms)

    def get_berry_phase(self, direction, kpts=None, bands=None):
        """Berry phases of closed k-point strings along ``G_direction``
        (:class:`~mandacaru.analysis.berry.BerryPhase`).

        ``direction`` is the index 0, 1 or 2 of a reciprocal lattice vector. ``kpts`` is the
        Gamma-anchored mesh ``(n1, n2, n3)`` or ``{"size": ...}`` (default: the calculation's
        ``kpts`` size): its entry along ``direction`` is the string length (at least 2), the
        other two the transverse mesh. ``bands`` is ``None`` (the occupied bands of an insulator,
        per spin channel), a band index, or a half-open ``(lo, hi)`` group isolated from its
        neighbors. The view holds the phases, the Wilson-loop Wannier charge centers and the
        Berry connection in the parallel-transport gauge. A DFT crystal only: a molecule raises
        ``ValueError``, a quantum method on a crystal ``NotImplementedError``.
        """
        from .berry import berry_phase

        return berry_phase(self._calculation_owner(), direction, kpts=kpts, bands=bands)

    def get_berry_curvature(self, plane, kpts=None, offset=0.0, bands=None):
        """The Berry curvature and Chern number of a k plane
        (:class:`~mandacaru.analysis.berry.BerryCurvature`).

        ``plane`` is the index 0, 1 or 2 of the reciprocal vector ``G_c`` normal to the plane,
        which the other two span in cyclic order. ``kpts`` is as in :meth:`get_berry_phase`; its
        two in-plane entries (each at least 2) are the plane's mesh. ``offset`` is the plane's
        fractional coordinate along ``G_c``, in [0, 1). ``bands`` is as in
        :meth:`get_berry_phase`: one isolated band gives the band-resolved curvature. The
        curvature and the Chern number are oriented along ``G_a x G_b`` and flip sign when the
        cell is relabeled into the other handedness.
        """
        from .berry import berry_curvature

        return berry_curvature(self._calculation_owner(), plane, kpts=kpts, offset=offset,
                               bands=bands)

    def get_chern_number(self, plane, kpts=None, offset=0.0, bands=None):
        """The Chern number of the k plane normal to ``G_plane``, summed over spin channels
        (:meth:`get_berry_curvature` holds the per-channel numbers). It is oriented along
        ``G_a x G_b`` (``a, b`` the in-plane directions in cyclic order), so it changes sign when
        the cell is relabeled into the other handedness; the Hall conductivity does not."""
        return self.get_berry_curvature(plane, kpts=kpts, offset=offset, bands=bands).chern_number

    def get_wannier_charge_center_flow(self, plane, direction, kpts=None, offset=0.0, bands=None):
        """The flow of the hybrid Wannier charge centers across a k plane
        (:class:`~mandacaru.analysis.berry.WannierChargeCenterFlow`).

        ``plane`` is the index of the reciprocal vector ``G_c`` normal to the plane and
        ``direction`` that of the in-plane ``G_a`` the strings run along (the third vector is
        the flow parameter). ``kpts`` is as in :meth:`get_berry_curvature`: its ``direction``
        entry is the string length (at least 3) and its transverse entry the number of first
        transverse intervals per period, bisected where the centers move too far. A
        time-reversal-invariant plane of a time-reversal-invariant crystal (``offset`` 0 or
        1/2, occupied bands) is flown over half the period and gives its Z2 index; any other
        plane over the whole period and gives the Chern number as the winding. ``bands`` is as
        in :meth:`get_berry_phase`. A metal raises ``ValueError``; a collinear spin-polarized
        crystal ``NotImplementedError``.
        """
        from .berry import wannier_charge_center_flow

        return wannier_charge_center_flow(self._calculation_owner(), plane, direction, kpts=kpts,
                                          offset=offset, bands=bands)

    def get_z2_invariant(self, kpts=None, plane=None, offset=0.0, direction=None, method="flow"):
        """The Z2 topological invariant of a time-reversal-invariant insulator
        (:class:`~mandacaru.analysis.berry.Z2Invariant`).

        Without ``plane``, the indices ``(nu_0; nu_1 nu_2 nu_3)`` of the crystal from its six
        planes ``k_c`` in {0, 1/2} (strings along ``G_{c+1}`` of the mesh ``kpts``, default the
        calculation's ``kpts``); with ``plane`` (and ``offset`` 0 or 1/2) the index of that
        plane, the 2D invariant. ``method="flow"`` counts the crossings of the Wannier-center
        flow of each plane (Soluyanov and Vanderbilt); ``method="parity"`` takes the Fu-Kane
        product of the inversion eigenvalues at the eight time-reversal-invariant points and
        needs an inversion center. Without spin-orbit coupling the occupied manifold is spin
        doubled and every index is zero. A metal or a flow that does not settle raises
        ``ValueError``; a collinear spin-polarized crystal or a magnetic spinor one (neither is
        time-reversal invariant) ``NotImplementedError``.
        """
        from .berry import z2_invariant

        return z2_invariant(self._calculation_owner(), kpts=kpts, plane=plane, offset=offset,
                            direction=direction, method=method)

    def get_polarization(self, kpts=None):
        """The Berry-phase electric polarization of an insulating crystal
        (:class:`~mandacaru.analysis.berry.Polarization`).

        Strings along the three reciprocal vectors are cut from the mesh ``kpts`` (default: the
        calculation's ``kpts`` size; at least 2 points per direction) and diagonalized at the
        converged Hamiltonian. The view holds the vector in C/m^2 on the branch nearest zero,
        its quanta, the raw coordinates for differences along a path, and the electronic and
        ionic parts. A metal or a fractionally occupied state raises ``ValueError``. String phases
        that spread by more than pi / 2 over the transverse mesh return the result with a
        warning; below that, compare two transverse meshes to judge the sampling.
        """
        from .berry import polarization

        return polarization(self._calculation_owner(), kpts=kpts)

    def get_anomalous_hall(self, kpts=None):
        """The intrinsic anomalous Hall conductivity with its provenance
        (:class:`~mandacaru.analysis.berry.AnomalousHall`).

        An insulator gives the quantized conductivity of its Chern numbers; a metal the Fermi-sea
        term of the converged smearing from the occupation-weighted lattice field, with the
        stride-2 sub-mesh value ``sigma_coarse`` as its convergence estimate, at the Fermi level
        re-solved on that mesh. Warnings name a missing or poor estimate and a mesh where most
        plaquettes merge band groups: a metal's value converges slowly with ``kpts``. ``kpts`` is
        the mesh (at least 2 per direction; even and at least 8 for the estimate).
        """
        from .berry import anomalous_hall

        return anomalous_hall(self._calculation_owner(), kpts=kpts, stacklevel=3)

    def get_anomalous_hall_conductivity(self, kpts=None):
        """``(3, 3)``: the anomalous Hall conductivity ``sigma_ab`` in S/cm,
        ``(e^2/h)(1/2 pi) eps_abd K_d`` with ``K = sign(det G) sum_c nu_c G_c``: for an insulator
        ``nu_c`` is the Chern number of the plane family times the electrons per band, for a metal
        the intrinsic Fermi-sea term (:meth:`get_anomalous_hall` holds both, the convergence
        estimate and the per-layer numbers).
        """
        from .berry import anomalous_hall

        return anomalous_hall(self._calculation_owner(), kpts=kpts, stacklevel=3).sigma

    def get_born_effective_charges(self, displacement=0.01, kpts=None, richardson=False,
                                   acoustic_sum_rule="report", **options):
        """Born effective charges :math:`Z^*` of an insulating crystal
        (:class:`~mandacaru.analysis.berry.BornCharges`), a molecule, or a variational quantum state.

        Computed by central finite differences of ``displacement`` (Angstrom, or Bohr when
        ``atomic_units=True``) over perturbed self-consistent crystals using symmetry reduction
        from the ground-state space group. ``kpts`` is the Berry string mesh (default: the
        calculation's ``kpts`` size; at least 2 points per direction). With ``richardson=True``,
        half-step Richardson extrapolation cancels the cubic step error. ``acoustic_sum_rule`` is
        ``"report"`` (warn above 0.05 e) or ``"impose"`` (also populate ``corrected``).
        """
        from .berry import born_effective_charges

        return born_effective_charges(
            self._calculation_owner(), displacement=displacement, kpts=kpts,
            richardson=richardson, acoustic_sum_rule=acoustic_sum_rule, **options)

    def get_piezoelectric_tensor(self, strain=0.005, kpts=None, ions="clamped", richardson=False,
                                 displacement=0.01):
        """Proper piezoelectric tensor :math:`e_{i,v}` (C/m^2, Voigt) of an insulating crystal
        (:class:`~mandacaru.analysis.berry.PiezoelectricTensor`).

        ``ions="clamped"`` computes only the clamped-ion electronic and rigid-ion response to
        Voigt ``strain`` perturbations. ``ions="relaxed"`` adds the internal-strain lattice
        relaxation from analytic forces and symmetry-reduced Born charges / force constants
        (refusing crystals with soft optical modes below 1e-4 Ha/Bohr^2).
        """
        from .berry import piezoelectric_tensor

        return piezoelectric_tensor(
            self._calculation_owner(),
            strain=strain,
            kpts=kpts,
            ions=ions,
            richardson=richardson,
            displacement=displacement,
        )

    def get_excitations(self, num_states=5, *, approximation="tda", spin=None,
                        kernel=None, tolerance=1e-5, max_iterations=200, **crystal):
        """The lowest ``num_states`` linear-response excitations of a converged molecule
        (:class:`~mandacaru.analysis.excitations.Excitations`), or the lowest Bethe-Salpeter
        excitons of a converged insulating crystal
        (:class:`~mandacaru.analysis.excitations.CrystalExcitations`).

        Time-dependent DFT on a ``method="dft"`` state (``xc="lda"``, ``"pbe"``, ``"r2scan"``
        or ``"hse06"``: the adiabatic kernel of the functional, with the kinetic-density
        response of the meta-GGA and the short-range exact exchange of the screened hybrid in
        both A and B; with ``hubbard_u`` its +U kernel) and TDHF/CIS on an ``rhf`` or ``uhf``
        state.
        ``approximation`` is ``"tda"`` (Tamm-Dancoff) or ``"casida"`` (the full equations).
        A closed shell is spin-adapted: ``spin`` is ``"singlet"`` (the default) or
        ``"triplet"``. An unrestricted reference (an open shell, or ``spin=True`` /
        ``unrestricted=True``) gives the spin-conserving excitations of both spins, with each
        root's ``<S^2>``; ``spin`` must be left unset there. ``kernel`` is ``"adiabatic"`` (the
        reference's whole kernel), ``"hartree"`` (the Coulomb kernel only) or
        ``"independent"`` (bare orbital-energy differences). ``tolerance`` bounds each root's
        residual (atomic units). A request that would cut a degenerate multiplet returns the
        whole multiplet. On a PAW-LCAO basis the kernel is the exact second derivative of the
        engine's energy, whose one-center terms are linearized; the view reports, per root,
        the first-order shifts the missing one-center Hartree kernel and (LDA and PBE) the
        missing one-center exchange-correlation kernel would make, and samples each root's
        transition density as a volumetric field (``transition_density``). The view holds
        the length-form strengths and the velocity form (with the PAW one-center part of the
        gradient), which agree only as the basis is completed. A spinor reference (a spin-orbit
        dataset or noncollinear moments; ``xc="lda"``, ``"pbe"``, ``"r2scan"``, an rVV10 pairing or
        ``"hse06"``, ``kernel="adiabatic"``,
        ``spin`` unset) gives the two-component excitations with the noncollinear kernel: one
        channel of spinors, complex transition moments and amplitudes (the phase of each state
        is a convention) and ``spin == "spinor"``; its transition densities and natural
        transition orbitals raise ``NotImplementedError`` and ``one_center_hartree`` and
        ``one_center_xc`` are ``None``. ``xc="hse06"`` (the screened exchange of the four spin
        blocks) needs a Kramers-unpolarized reference (no magnetization) and raises
        ``NotImplementedError`` at a magnetized one; ``method="ghf"`` (two-component
        Hartree-Fock, no functional) gives CIS (``"tda"``) or TDHF (``"casida"``). Fractional
        occupations raise. A ``precision="float32"`` molecule's response, collinear
        or spinor, runs in float32 on its float32 state (the roots' arrays are ``float32``, a
        spinor's complex moments and amplitudes ``complex64``).
        ``kernel=None`` is ``"adiabatic"`` on a molecule.

        On a crystal (``method="dft"``, ``xc="lda"`` or ``"pbe"``; closed shell, spin-polarized or
        spinor, with or without spin-orbit coupling) the Bethe-Salpeter equation, Tamm-Dancoff
        (``approximation="tda"``) or in its coupling form (``"casida"``: dense, at most 1500
        transitions; an unstable reference raises ``NotImplementedError``), runs on the
        Kohn-Sham states of the whole Gamma-anchored mesh ``kpts`` (keyword; default the SCF's): ``kernel=None`` or ``"bse"`` (exchange and the
        statically screened direct term, the RPA ``W`` of every band), ``"hartree"`` (exchange
        only) or ``"independent"``; ``spin`` ``"singlet"`` (default) or ``"triplet"`` (a
        spin-polarized crystal's excitons are the spin-conserving ones of both channels, coupled
        by the exchange, and a spinor crystal's mix the spins, so both take ``"singlet"`` only and
        ``"triplet"`` raises ``ValueError``); the
        keywords ``bands=(valence, conduction)`` (default every band; a window whose edge falls
        inside a degenerate multiplet at any k-point raises ``ValueError`` naming the edge
        bands, the k-point, the splitting and the nearest windows that keep whole multiplets),
        ``scissor`` (eV) and
        ``cutoff`` (1/Angstrom, the largest ``|q + G|``). Each exciton's binding is measured
        against the continuum's onset on the same mesh. ``kernel="adiabatic"`` raises
        ``NotImplementedError``, as does a window above the memory budget (the message names
        the largest that fits). Each
        call appends an ``[EXCITED STATES]`` block to the run log.
        """
        from .excitations import excitations

        return excitations(self._calculation_owner(), num_states, approximation=approximation,
                           spin=spin, kernel=kernel, tolerance=tolerance,
                           max_iterations=max_iterations, **crystal)

    def get_dipole_moment(self, atoms=None):
        """The electric dipole moment ``(3,)`` of a converged molecule's mean-field state
        (``method="dft"``, ``"rhf"`` or ``"uhf"``), about the
        origin of the coordinates, in e Angstrom (an ASE property, also with ``atomic_units=True``).

        It is the ions' charges at their positions (the PAW valence charges on PAW-LCAO) less
        the electrons' position expectation, with the PAW one-center dipole; a neutral
        molecule's moment does not depend on the origin. With ``excited_state=`` it is the
        ground-state reference's. A crystal raises ``NotImplementedError`` (its polarization is
        ``get_polarization``), and a correlated method ``ValueError``.
        """
        from .excitations import dipole_moment

        return dipole_moment(self._calculation_owner(), atoms)

    def get_real_time(self, duration=40.0, time_step=0.005, *, direction="x", strength=0.002,
                      kick="density", gauge=None, propagator="etrs", corrector_tolerance=1e-6,
                      max_energy_drift=0.05, kernel="adiabatic", kpts=None):
        """Propagate a converged molecule or crystal in real time after a kick
        (:class:`~mandacaru.analysis.real_time.RealTime`).

        The occupied orbitals of the ``method="dft"`` (``xc="lda"``, ``"pbe"``, ``"hse06"`` or
        ``"r2scan"``, the last with the gauge-invariant kinetic density of complex orbitals; with
        ``hubbard_u`` its +U on the complex shell occupations), ``rhf`` or ``uhf`` reference
        are propagated under the state's own Fock matrix for ``duration`` in steps of
        ``time_step`` (fs; atomic time units with ``atomic_units=True``) after a kick of
        ``strength`` (1/Angstrom; 1/Bohr) along ``direction`` (``"x"``, ``"y"``, ``"z"`` or a
        vector). ``kick="density"`` multiplies every orbital by ``exp(-i strength r)`` (the length
        gauge; the spectrum's weights are the oscillator strengths of ``get_excitations``);
        ``kick="spin"`` kicks the two spins oppositely and excites the triplets of a closed
        shell. ``gauge="velocity"`` applies a vector-potential step instead. ``propagator`` is
        ``"etrs"`` (the default, enforced time-reversal symmetry with a corrector converged to
        ``corrector_tolerance`` at the default kick, scaled with ``strength``), ``"aetrs"`` or ``"midpoint"``; each refuses a ``time_step``
        whose product with the basis width ``W`` of the Fock matrix exceeds its stability bound
        (4 for ETRS, 1 for the others). The run raises when the energy drifts by more than
        ``max_energy_drift`` kick energies (``None`` checks nothing). The view's
        ``strength_function`` and ``polarizability`` are the spectra.

        ``kernel`` masks the terms of the Fock matrix, for a molecule as for a crystal:
        ``"adiabatic"`` (the default) rebuilds all of them from the propagated density,
        ``"hartree"`` freezes the exchange-correlation potential at the ground state (TD-Hartree:
        a density-only functional; a meta-GGA, a hybrid, a spinor and Hartree-Fock raise
        ``NotImplementedError``) and ``"independent"`` the whole Fock matrix.

        A molecular spinor reference (a spin-orbit dataset or noncollinear moments) propagates
        its complex spinors with ``xc="lda"``, ``"pbe"``, ``"pbe+rvv10"``, ``"r2scan"``,
        ``"r2scan+rvv10"`` or ``"hse06"`` (the screened exchange
        of the four spin blocks, at a Kramers-unpolarized or a magnetized reference) and
        ``kick="density"``; ``kick="spin"`` raises ``ValueError``.

        A crystal (an insulator; ``xc="lda"``, ``"pbe"``, ``"pbe+rvv10"``, ``"r2scan"`` or
        ``"r2scan+rvv10"``, with or without ``hubbard_u``)
        runs in the velocity gauge: a uniform vector potential of ``strength`` (1/Angstrom; 1/Bohr)
        along ``direction`` is switched on at ``t = 0`` and the macroscopic current is recorded on the
        Gamma-anchored mesh ``kpts`` (default: the SCF's), kept to the stars of the field's little group
        when the SCF used symmetry (``hubbard_u`` and r2SCAN included, a spinor crystal too). The
        whole mesh is propagated instead, with the reason in the run log, when the SCF used no
        symmetry or for another ``kpts``.
        ``kernel="hartree"`` freezes the exchange-correlation potential at the ground state
        (TD-Hartree: RPA with local fields) and ``kernel="independent"`` the whole Hamiltonian
        (independent particles). The view's ``dielectric_function`` is the spectrum, from the current without
        the finite basis's static deficit ``N - N_dia`` (both reported). ``gauge="length"`` and
        ``kick="spin"`` raise ``ValueError`` on a crystal.

        For DFT+U and r2SCAN crystals, whose kernels respond to the current, ``N_dia`` is measured first
        by self-consistency at a static field (``diamagnetic_source``; ``kernel="adiabatic"`` or ``"hartree"``).
        r2SCAN with ``kernel="hartree"``, fractional occupations, metals,
        charged cells and hybrid crystals raise; at ``precision="float32"`` the state of a molecule or a crystal propagates in float32 (the returned series are float64 records of those values), and DFT+U with ``kernel="hartree"`` runs, gated by its norm, energy
        and +U Fock derivative (its spectrum differs from the dielectric function's by the on-site remainder, a model difference). Each call appends a ``[REAL TIME]`` block to the run log.
        """
        from .real_time import real_time

        return real_time(self._calculation_owner(), duration, time_step, direction=direction,
                         strength=strength, kick=kick, gauge=gauge, propagator=propagator,
                         corrector_tolerance=corrector_tolerance,
                         max_energy_drift=max_energy_drift, kernel=kernel, kpts=kpts)

    def get_dielectric_function(self, energies=None, damping=0.1, *, kernel="hartree", bands=None,
                                scissor=0.0, cutoff=None, direction=None, kpts=None, alpha=None,
                                drude_damping=None, solvent_optical_mode=None, qp_eigenvalues=None):
        """The macroscopic dielectric function of a converged insulating crystal at ``q -> 0``
        (:class:`~mandacaru.analysis.real_time.DielectricFunction`), in the frequency domain.

        ``epsilon(E + i damping)`` on ``energies`` (eV, Ha with ``atomic_units=True``; default 0
        to 20 eV in 0.05 eV steps) from the Kohn-Sham polarizability of the bands on the whole
        Gamma-anchored mesh ``kpts`` (default: the SCF's mesh), diagonalized at one k-point per
        star of the operations the SCF kept and completed by the group average (the whole mesh,
        with the reason in the run log, for ``kernel="bse"``, a spinor crystal, DFT+U, a meta-GGA,
        or an SCF without symmetry; for a given ``bands`` window the same numbers to 1e-10
        either way). The
        long-wavelength head uses the momentum matrix of the static PAW-LCAO basis, the matrix
        :meth:`get_real_time` reads. ``kernel`` is ``"hartree"`` (the random-phase
        approximation with local fields on the reciprocal vectors ``|G| <= cutoff``,
        1/Angstrom; default 3 / Bohr), ``"adiabatic"`` (local fields and the ALDA/PBE
        exchange-correlation kernel for closed-shell LDA/GGA crystals), ``"independent"``
        (independent particles), ``"bse"``
        (the Tamm-Dancoff Bethe-Salpeter equation of the singlets: local fields and the
        statically screened electron-hole attraction, on the same window; see
        :meth:`get_excitations`) or ``"long-range"`` (local fields and the model kernel
        ``-alpha / |q + G|^2``; ``alpha`` given, or fitted as ``4.615 / eps_inf - 0.213`` to the
        computed local-field ``eps_inf``; exact along the axes of a cubic crystal).
        ``bands=(valence, conduction)`` keeps that many bands of each spin channel on each side
        of the gap (default: the smallest window that holds every transition up to the highest
        of ``energies``, ``scissor`` included, and whose omitted transitions carry at most 1e-5
        of the independent-particle ``eps(0) - 1``, so the static limit is kept, and extended
        outward to whole degenerate multiplets). A window whose edge falls inside a
        degenerate multiplet (levels within 2.7e-5 eV) at any k-point keeps a vector of it
        chosen by rounding and breaks the crystal's symmetry, so it raises ``ValueError`` naming
        the edge bands, the k-point, the splitting and the nearest windows that keep whole
        multiplets;
        ``scissor`` (eV) is added to every transition energy,
        the dipoles kept. ``direction`` (``"x"``, ``"y"``, ``"z"`` or a vector) sets the view's
        ``epsilon``, ``loss`` and ``absorption``; ``None`` takes the isotropic average, and the
        view always holds the whole ``tensor``. Its first moment (``sum_rule``) is the
        diamagnetic band sum of the window's transitions (the basis's whole band sum with every
        band), not the valence count. A window above the memory budget raises
        ``NotImplementedError`` naming the largest that fits.

        A spinor crystal's momentum matrix carries the velocity ``i [h_SO, r]`` of its
        spin-orbit term, and a DFT+U crystal's the velocity ``i [V_U, r]`` of its +U operator
        (every kernel but ``"independent"`` adds the adiabatic +U kernel; no test gates DFT+U here).
        A meta-GGA crystal's momentum matrix carries the exact ``i [V_tau, r]`` velocity of its
        kinetic-density operator. Metals, fractional occupations, hybrid crystals (the velocity of
        their nonlocal exchange is not in the momentum matrix),
        a mesh not closed under ``k -> -k`` and a molecule raise; so do ``kernel="adiabatic"``,
        which is not built. ``solvent_optical_mode`` (``"gs_only"``, ``"equilibrium"`` or
        ``"nonequilibrium"``) overrides, for this call, the optical response of the implicit solvent
        the calculation was built with (``solvent=``): the ground-state cavity, the solvent's
        static dielectric constant, or its optical one with the local-field response of the
        cavity; it raises for a calculation with no solvent. Each call appends a
        ``[DIELECTRIC FUNCTION]`` block to the run log.
        """
        from .real_time import dielectric_function

        extra = {} if qp_eigenvalues is None else {"qp_eigenvalues": qp_eigenvalues}
        return dielectric_function(self._calculation_owner(), energies, damping, kernel=kernel, bands=bands,
                                   scissor=scissor, cutoff=cutoff, direction=direction, kpts=kpts, alpha=alpha,
                                   drude_damping=drude_damping, solvent_optical_mode=solvent_optical_mode, **extra)

    def get_gw(self, *, cutoff=None, exchange_cutoff=None, bands=None, omega_p=None, damping=None,
               self_consistent_omega=False, symmetry=True, kpts=None, solvent_optical_mode=None):
        """One-shot G0W0 quasiparticle energies of a converged insulating crystal
        (:class:`~mandacaru.analysis.quasiparticle.Quasiparticles`), from its Kohn-Sham reference.

        ``cutoff`` is the response's plane-wave cutoff ``|q + G|`` and ``exchange_cutoff`` the
        exchange self-energy's (1/Angstrom, 1/Bohr with ``atomic_units=True``; defaults: 2 per Bohr
        and the largest sphere the density grid resolves). ``bands=(valence, conduction)`` corrects
        that many bands on each side of the gap (default: every band; the others take the
        scissor of the nearest corrected one). ``omega_p`` and ``damping`` (eV; defaults 27.211386
        and 0.136) are the Godby-Needs plasmon-pole frequency and the broadening of the
        correlation self-energy; ``self_consistent_omega=True`` solves the quasiparticle equation
        iteratively instead of linearizing it. ``symmetry`` reduces the k- and q-points with the
        crystal's operations (the energies at Gamma are the same; the rest of the mesh agrees to
        about 0.05 eV, the mini-zone average of the long-wavelength head). ``kpts`` is the Gamma-anchored mesh
        (default: the SCF's). ``solvent_optical_mode`` overrides the optical response of the
        calculation's implicit solvent (see :meth:`get_dielectric_function`). A metal, an
        unconverged SCF and a molecule raise. Each call appends a ``[G0W0 QUASIPARTICLE ENERGIES]`` block to the run log.
        At ``precision="float32"`` the SCF, the screening, the self-energy and the quasiparticle
        solve run in float32; the returned values are float64 records of those numbers.
        """
        from .quasiparticle import gw

        return gw(self._calculation_owner(), cutoff=cutoff, exchange_cutoff=exchange_cutoff,
                  bands=bands, omega_p=omega_p, damping=damping, self_consistent_omega=self_consistent_omega,
                  symmetry=symmetry, kpts=None if kpts is None else tuple(kpts),
                  solvent_optical_mode=solvent_optical_mode)

    def get_gw_bands(self, quasiparticles, path=None, npoints=100, *, kpts=None):
        """The Kohn-Sham and G0W0 bands of ``quasiparticles`` (from :meth:`get_gw`) along a band
        path, Fourier-interpolated from the mesh (:class:`~mandacaru.analysis.quasiparticle.QuasiparticleBands`).
        ``path``, ``npoints`` are those of :meth:`band_structure`; ``kpts`` is the mesh ``get_gw``
        was given, when it was not the SCF's."""
        from .quasiparticle import bands

        return bands(self._calculation_owner(), quasiparticles, path, npoints, kpts)

    def get_gw_dos(self, quasiparticles, energies, width=0.1):
        """The G0W0 density of states and its orbital projection on ``energies`` (eV, Ha with
        ``atomic_units=True``), with Gaussians of standard deviation ``width``
        (:class:`~mandacaru.analysis.quasiparticle.QuasiparticleDos`)."""
        from .quasiparticle import dos

        return dos(self._calculation_owner(), quasiparticles, energies, width)

    def get_xas(self, energies, *, absorbing_atom=0, core_hole="hch1s", broadening="gaussian",
                fwhm=0.5, fwhm_max=None, e_onset=None, e_ramp_end=None, dscf_onset=None,
                polarization=None, kpts=None):
        """The X-ray absorption (XAS / XANES) spectrum of one atom of a converged crystal on
        ``energies`` (eV, Ha with ``atomic_units=True``)
        (:class:`~mandacaru.analysis.xas.XasSpectrum`).

        The crystal must have been built with the PAW-LCAO setup of ``absorbing_atom`` carrying
        the core hole ``core_hole`` (``"hch1s"``, ``"fch1s"``, ``"xch1s"``, ``"hch2p"``, ...;
        ``paw_dataset=`` a folder with the file :meth:`generate_core_hole_paw` wrote for that
        element and the ground-state files of the others): the transition-potential method.
        ``broadening`` is ``"gaussian"`` or ``"lorentzian"`` of full width ``fwhm``, or
        ``"lorentzian_ramp"``, whose width grows from ``fwhm`` at ``e_onset`` to ``fwhm_max``
        (default six times ``fwhm``) at ``e_ramp_end``. ``dscf_onset`` places the spectrum's
        first transition at that energy (the delta-SCF onset); ``polarization`` adds the
        cross-section along that Cartesian direction. A calculation that is not periodic and an
        absorbing atom whose PAW dataset has no core state of the shell raise. A dataset whose core
        state does not hold the electrons ``core_hole`` leaves in it (a ground-state dataset for
        ``"hch1s"``, or a half-core-hole one for ``"fch1s"``) runs as the dataset's own
        calculation and warns (``RuntimeWarning``, and a ``warning`` line in the block). Each
        call appends an
        ``[XAS / XANES]`` block to the run log.
        """
        from .xas import xas

        return xas(self._calculation_owner(), energies, absorbing_atom=absorbing_atom, core_hole=core_hole,
                   broadening=broadening, fwhm=fwhm, fwhm_max=fwhm_max, e_onset=e_onset,
                   e_ramp_end=e_ramp_end, dscf_onset=dscf_onset,
                   polarization=None if polarization is None else tuple(polarization),
                   kpts=None if kpts is None else tuple(kpts))

    @staticmethod
    def generate_core_hole_paw(symbol, *, core_hole, path, xc="pbe", relativity="scalar"):
        """Write the PAW-LCAO dataset of an element with a core hole to the JSON file ``path``
        and return the path. ``core_hole`` is ``"gs"`` (the ground state) or ``"hch"``, ``"fch"`` or
        ``"xch"`` (half, full and full-with-the-electron-in-the-valence core hole) followed by the
        shell (``"1s"``, ``"2s"``, ``"2p"``, ``"3s"`` or ``"3p"``). ``xc`` is the functional of the reference atom and
        ``relativity`` ``"none"``, ``"scalar"`` or ``"dirac"``. A folder of these files named
        ``<symbol>.json`` is a ``paw_dataset=``: put the absorber's core-hole file beside the
        ground-state files of the other elements, then call :meth:`get_xas`."""
        from .xas import generate_core_hole_paw

        return generate_core_hole_paw(symbol, core_hole=core_hole, path=path, xc=xc, relativity=relativity)

    def get_eels_spectrum(self, q_fractional, energies=None, damping=0.5, *, cutoff=3.0,
                          kernel="hartree", local_fields=True, use_symmetry=True, kpts=None,
                          long_range_alpha=0.2):
        """Finite-momentum-transfer (``q != 0``) TD-DFT dielectric function and EELS loss spectrum."""
        from .real_time import eels_spectrum

        return eels_spectrum(self._calculation_owner(), q_fractional, energies, damping, cutoff=cutoff, kernel=kernel, local_fields=local_fields, use_symmetry=use_symmetry, kpts=kpts, long_range_alpha=long_range_alpha)

    def _calculation_owner(self):
        return plane_waves.refuse_analysis(getattr(self, "calculation", self))

    def _periodic_snapshot(self, per_spin=None):
        result = self._calculation_owner().result
        if result is None or result.periodic is None:
            raise RuntimeError("run a periodic calculation first")
        result.periodic.require_spin_summed(per_spin)
        return result.snapshot()

    @plane_wave_analysis.reads("spectrum")
    def _spectrum(self, per_spin=None):
        """``(eigenvalues, k-point weights)``; ``per_spin`` names a readout that follows one spin channel
        (the weights serve spin-summed quantities only on a crystal whose operations exchange them)."""
        calculation = self._calculation_owner()
        if calculation.result is None:
            raise RuntimeError("run a calculation before requesting electronic levels")
        if (found := nao_ae_spectrum.levels(calculation)) is not None: return found
        if _bloch.is_supercell(calculation):
            # The supercell mean field unfolded onto the mesh points, per primitive cell.
            points = _bloch.supercell(calculation)["kpoints"]
            raw = _native.bloch_bands(_bloch.source(calculation), [list(map(float, k)) for k in points])
            return np.asarray(raw["eigenvalues"]), np.asarray(raw["uniform_weights"])
        if calculation.result.periodic is not None:
            state = self._periodic_snapshot(per_spin)
            return np.asarray(state["eigenvalues"]), np.asarray(state["weights"])
        reference = calculation.native_reference
        if reference is None:
            raise RuntimeError("a cached quantum Hamiltonian has no molecular orbital spectrum")
        return np.asarray(reference.snapshot()["energies"])[:, None, :], np.ones(1)

    @plane_wave_analysis.reads("fermi_level")
    def get_fermi_level(self):
        calculation = self._calculation_owner()
        if calculation.result is None:
            raise RuntimeError("run a calculation before requesting electronic levels")
        if (level := nao_ae_spectrum.fermi(calculation)) is not None: return _native.to_user_units(float(level), "energy")
        if calculation.result.periodic is not None:
            return _native.to_user_units(float(self._periodic_snapshot()["fermi_level"]), "energy")
        if (reference := calculation.native_reference or calculation._nao_bloch) is None:
            raise RuntimeError("a cached quantum Hamiltonian has no molecular orbital spectrum")
        return reference.highest_occupied_ev()

    def get_number_of_spins(self):
        return self._spectrum()[0].shape[0]

    def get_spin_polarized(self):
        return self.get_number_of_spins() == 2

    def get_number_of_bands(self):
        return self._spectrum()[0].shape[-1]

    @plane_wave_analysis.reads("eigenvalues")
    def get_eigenvalues(self, kpt=0, spin=0):
        """The eigenvalues (eV) of ``spin`` at the ``kpt``-th k point of the calculation.

        A crystal whose reduced mesh used operations that exchange the two spin channels (an
        antiferromagnet of plain DFT, see :meth:`irreducible_zone`) raises: its k points are
        representatives whose weights are valid for spin-summed quantities only, so a per-spin
        listing would pair eigenvalues with the wrong weights. ``symmetry=False`` or
        ``symmetry="time_reversal"`` lists every spin at its own points.
        """
        return _native.to_user_units(self._spectrum("get_eigenvalues")[0][spin, kpt], "energy")

    @plane_wave_analysis.reads("occupations")
    def get_occupation_numbers(self, kpt=0, spin=0):
        """The occupations of ``spin`` at the ``kpt``-th k point; refused, like :meth:`get_eigenvalues`,
        on a crystal whose operations exchange the spin channels."""
        calculation = self._calculation_owner()
        if _bloch.is_supercell(calculation):
            raise NotImplementedError("the unfolded mean-field bands of a supercell carry no per-k occupations; "
                                      "the correlated occupations are in get_spectral_function()")
        if calculation.result is not None and calculation.result.periodic is not None:
            return self._periodic_snapshot("get_occupation_numbers")["occupations"][spin, kpt].copy()
        self._spectrum()  # a cached quantum Hamiltonian has no orbital spectrum: raises
        # Rust's occupations: aufbau, or the ensemble of a degenerate frontier shell.
        return np.array(calculation.native_reference.snapshot()["occupation_numbers"][spin])

    @plane_wave_analysis.reads("ibz_k_points")
    def get_ibz_k_points(self):
        calculation = self._calculation_owner()
        if _bloch.is_supercell(calculation):
            return np.asarray(_bloch.supercell(calculation)["kpoints"])
        if calculation.result is not None and calculation.result.periodic is not None:
            return self._periodic_snapshot()["fractional_kpoints"]
        return np.asarray((getattr(calculation.result, "_raw", None) or {}).get("kpoints_fractional", np.zeros((1, 3))))

    def get_k_point_weights(self):
        """The k-point weights (adding up to 1): the share of the whole mesh each point stands for, for
        spin-summed quantities. A crystal that exchanges the spin channels refuses the per-spin
        readouts (:meth:`get_eigenvalues`) because these weights do not serve them."""
        return self._spectrum()[1].copy()

    @property
    def kpoints(self):
        """The mesh points a supercell calculation resolves (fractional, ``(nk, 3)``)."""
        return np.asarray(_bloch.supercell(self._calculation_owner())["kpoints"])

    def get_spectral_function(self, energies=None, eta=0.1, kpoints=None, krylov=200, *,
                              path=None, irreducible=False, root=0):
        """The Lehmann spectral function ``A(k, omega)`` of the correlated state.

        Available after a quantum method on a crystal (``vqe``, ``adapt-vqe``, ``vasqa``,
        ``valsqa``, ``subspace-vasqa``, or ``subspace-valsqa`` on a periodic structure),
        without shots, tapering or an active space. ``root`` selects the eigenstate index
        (default ``0``, the ground state; ``root > 0`` requires a subspace crystal run).
        ``energies`` is the axis in eV (by default
        2001 points spanning the poles), ``eta`` the Lorentzian half-width in eV, ``kpoints``
        a subset of the mesh points (fractional; the default is all of them) and ``krylov`` the
        Lanczos vectors per part. See :class:`~mandacaru.analysis.bloch.SpectralFunction`.

        ``path`` resolves it along a band path instead: a string of the lattice's high-symmetry
        labels (``"GXMG"``; a comma jumps; see :meth:`band_path`), a sequence of fractional
        points, or ``None`` with ``kpoints`` for the mesh. The result holds the mesh points on
        the path in path order and ``.kpath``. ``irreducible=True`` resolves only the
        irreducible representative of every star of the path's points and audits the symmetry
        of the state against one more point (``.audit``), warning when it is broken.
        """
        return _bloch.spectral_function(
            self._calculation_owner(), energies=energies, eta=eta, kpoints=kpoints,
            krylov=krylov, path=path, irreducible=irreducible, root=root,
        )

    def symmetry(self):
        """The space group of the structure (:class:`~mandacaru.analysis.kspace.CrystalSymmetry`).

        The group the calculation's setup finds: one detection, with the tolerances it uses (1e-4
        bohr for positions, 1e-4 Bohr magneton for moments), and the initial moments are read.
        A collinear magnet keeps the operations that map each moment onto its opposite, with the
        exchange of the two spin channels (counted in ``n_unitary``), exactly where the setup keeps
        them: a plain DFT run (no DFT+U, hybrid, meta-GGA or rVV10 correlation) in which they list
        fewer irreducible points of the ``kpts`` mesh than the operations that keep every moment,
        and, once the calculation has a crystal, as that crystal does.
        The real-space grid, unknown before a run, filters nothing, so a grid that does not carry
        an operation leaves it out of the calculation but not of this view.
        A cell with a non-periodic axis is read as the crystal that repeats along it.
        """
        return _kspace.symmetry(self._calculation_owner())

    def irreducible_zone(self):
        """The ``kpts`` mesh reduced as the setup reduces it with ``symmetry=True``.

        See :class:`~mandacaru.analysis.kspace.IrreducibleZone`: the irreducible points, their
        weights (adding up to 1) and the star of every mesh point. The group is the subgroup of
        the detected operations that map the mesh onto itself, with time reversal unless the moments
        are axial vectors. The operations that exchange the spin channels of a collinear magnet are
        in it exactly when the setup keeps them (see :meth:`symmetry`).
        The real-space grid, unknown before a run, filters nothing here.
        """
        return _kspace.irreducible_zone(self._calculation_owner())

    def symmetry_constraint(self):
        """An ASE constraint that keeps the structure in the symmetry group it has now.

        Attach it with ``atoms.set_constraint(calc.symmetry_constraint())`` to the atoms the
        calculator is attached to: a molecule's point group or a crystal's (magnetic) space group
        is found once, with the detection tolerances of :meth:`symmetry`, and held. ASE then
        projects the forces, the optimizer's steps and the dynamics' momenta onto the
        displacements that keep it, and every call checks that the positions still hold the group.

        The projection is exact on the symmetric displacements and discards the rest of the
        force: a grid that does not carry the group (a Cartesian grid carries only the
        operations that permute and flip its axes) leaves a symmetry-breaking part in the raw
        force, and so does a state that breaks the symmetry; the relaxation then ends at a
        stationary point of the constrained problem. The constraint's ``discarded_force`` is the
        largest per-atom norm of the force part the last ``adjust_forces`` removed (eV/Angstrom):
        near zero when the raw force holds the group, the symmetry-breaking part otherwise.
        Raises ``NotImplementedError`` for a
        structure with no symmetry, for a molecule with initial magnetic moments, for positions
        that left the group, for a change of a crystal's cell and for a repeat into a supercell;
        ``ValueError`` outside a PAW-LCAO or NAO-AE basis and for a selection of the atoms.
        """
        calculation = self._calculation_owner()
        if calculation._basis_spec is not None and calculation._basis_spec.get("name") != "NAO-AE":
            raise ValueError("a symmetry constraint needs a PAW-LCAO or NAO-AE calculation: relaxation uses no other forces")
        geometry, options = _kspace.detection_arguments(calculation)
        return _native.SymmetryConstraint(geometry, context=calculation.context, **options)

    def band_path(self, path=None):
        """The mesh points of ``kpts`` on a band path (:class:`~mandacaru.analysis.kspace.KPath`).

        ``path`` is a string of high-symmetry labels, a sequence of fractional points (each
        optionally a ``(label, point)`` pair) or ``None`` for the default path of the lattice.
        The points of the named lattices are listed in ``periodic::kpath::convention``; a lattice
        without named points raises and asks for explicit points.
        """
        return _kspace.band_path(self._calculation_owner(), path)

    def bands(self, spin=0, **options):
        """``(nk, n_orbitals)``: the strongest pole of each orbital channel of ``A(k, omega)`` (eV)."""
        return self.get_spectral_function(**options).bands(spin)

    def band_weights(self, spin=0, **options):
        """``(nk, n_orbitals)``: the weight of the pole :meth:`bands` reports."""
        return self.get_spectral_function(**options).band_weights(spin)

    def get_bz_k_points(self):
        calculation = self._calculation_owner()
        if _bloch.is_supercell(calculation):
            return np.asarray(_bloch.supercell(calculation)["kpoints"])
        if calculation._load_crystal is not None:
            raise NotImplementedError("a cached crystal stores its irreducible mesh")
        spec = calculation._kpts_spec
        return calculation.context.kmesh(spec["size"], gamma=spec["gamma"], time_reversal=False)["full"]

    def _bands_at(self, fractional):
        """Eigenvalues (Hartree) at fractional k-points, from the Rust crystal (``bands_at``)."""
        calculation = self._calculation_owner()
        if _bloch.is_supercell(calculation):
            return _bloch.bands_at(calculation, fractional)[0]
        periodic = getattr(getattr(self._calculation_owner(), "result", None), "periodic", None)
        if periodic is None:
            raise RuntimeError("run periodic DFT before asking for bands off its mesh")
        native = periodic.bands_at([list(map(float, k)) for k in fractional])
        return np.asarray(native["eigenvalues"])

    @plane_wave_analysis.routed(plane_wave_analysis.band_structure)
    def band_structure(self, path=None, npoints=100, correlated=False, *, krylov=200, root=0):
        """The mean-field or correlated band structure along a band path (eV), as an ASE ``BandStructure``.

        ``path`` is a string of the lattice's high-symmetry labels (see :meth:`band_path`), a
        sequence of fractional points (each optionally a ``(label, point)`` pair: any lattice) or
        ``None`` for the lattice's default path; the path, its labels and its ``npoints`` k-points
        are computed by the engine and match ASE's ``cell.bandpath`` where ASE names the lattice.

        A DFT crystal is diagonalized at every path point. A quantum method on a crystal
        reports the bands of its supercell mean-field reference unfolded onto the primitive
        cell when ``correlated=False`` (exact at the mesh points, a Fourier interpolation of the
        supercell Fock matrix between them). When ``correlated=True``, the quasiparticle shift
        ``E^QP(k_mesh) - eps^MF(k_mesh)`` from :meth:`get_spectral_function` is
        Fourier-interpolated over the minimum-image Wigner-Seitz supercell vectors and added to
        the unfolded mean-field bands (with ``reference`` set to the correlated chemical potential).
        """
        from ase.spectrum.band_structure import BandStructure

        if (found := nao_ae_bands.band_structure(calculation := self._calculation_owner(), path, npoints, correlated, _kspace.ase_path)) is not None: return found
        is_supercell = _bloch.is_supercell(calculation)
        if correlated and not is_supercell:
            raise NotImplementedError("correlated band structure requires a periodic quantum supercell")
        if not is_supercell:
            self._periodic_snapshot()
        bandpath = _kspace.ase_path(calculation, path, npoints)
        energies_ha, ref_ha = (_bloch.correlated_bands_at(calculation, bandpath.kpts, krylov=krylov, root=root)
                               if correlated else (self._bands_at(bandpath.kpts), None))
        return BandStructure(bandpath,
            energies=_native.to_user_units(np.ascontiguousarray(energies_ha, dtype=float), "energy"),
            reference=self.get_fermi_level() if ref_ha is None else _native.to_user_units(ref_ha, "energy"))

    def get_fatbands(self, path=None, npoints=100):
        """Projected band structure (fatbands) along an ASE ``BandPath``."""
        from ..analysis.unfolding import compute_fatbands

        return compute_fatbands(self._calculation_owner(), path=path, npoints=npoints)

    def get_band_unfolding(self, primitive_atoms=None, path=None, npoints=100, supercell_matrix=None, tol=1e-4):
        """Unfold supercell bands onto a primitive-cell ASE ``BandPath``."""
        from ..analysis.unfolding import compute_band_unfolding

        return compute_band_unfolding(self._calculation_owner(), primitive_atoms=primitive_atoms,
                                      path=path, npoints=npoints, supercell_matrix=supercell_matrix, tol=tol)

    def get_unfolded_spectral_function(self, unfolding, energies, eta=0.1, broadening="gaussian", projection_weights=None):
        """Compute the unfolded spectral function A(k, E) on ``energies`` (eV)."""
        from ..analysis.unfolding import compute_unfolded_spectral_function

        return compute_unfolded_spectral_function(self._calculation_owner(), unfolding, energies, eta=eta,
                                                  broadening=broadening, projection_weights=projection_weights)

    def interpolate_unfolded_spectral_function(self, coarse_k_pc, coarse_spectral, target_bandpath, sigma_k=0.15):
        """Interpolate a coarse unfolded spectral function A(k, E) onto ``target_bandpath``."""
        from ..analysis.unfolding import interpolate_spectral

        return interpolate_spectral(self._calculation_owner(), coarse_k_pc, coarse_spectral, target_bandpath, sigma_k=sigma_k)

    @plane_wave_analysis.routed(plane_wave_analysis.dos)
    def dos(self, width=0.1, npoints=2001, energies=None, kpts=None, integration="gaussian", irreducible=False):
        """Density of states ``(energies, values)`` in eV and states per eV per cell.

        ``integration="gaussian"`` broadens every level by a Gaussian of standard deviation
        ``width``; ``"tetrahedron"`` uses the linear tetrahedron method on the full
        Gamma-centered mesh ``kpts`` (the calculation's mesh by default) and ignores ``width``.
        A DFT crystal is diagonalized at every point of the mesh. With ``irreducible=True`` (the
        tetrahedron method of a crystal only) it is diagonalized at one point of each star of the
        symmetry operations the calculation kept and the bands are unfolded; the density then
        differs from the whole mesh's by the round-off of the independent diagonalizations. A
        spinor or hybrid crystal, or one run with ``symmetry=False``, raises
        ``NotImplementedError``.
        """
        calculation = self._calculation_owner()
        _native.Session.dos_integration(integration, irreducible)
        if integration == "tetrahedron":
            return self._tetrahedron(npoints, energies, kpts, irreducible=irreducible)[:2]
        levels, weights = self._spectrum()
        if kpts is not None:
            if not _bloch.is_supercell(calculation):
                self._periodic_snapshot()
            spec = kpts if isinstance(kpts, dict) else {"size": kpts, "gamma": True}
            mesh = calculation.context.kmesh(spec["size"], gamma=spec.get("gamma", True), time_reversal=False)
            fractional = mesh["full"]
            levels = self._bands_at(fractional)
            weights = None
        axis = calculation.context.dos_energy_axis(
            np.ascontiguousarray(levels, dtype=float), int(npoints), float(width), energies)
        values = calculation.context.density_of_states(
            np.ascontiguousarray(levels, dtype=np.float64),
            None if weights is None else np.ascontiguousarray(weights, dtype=np.float64),
            _native.energy_to_hartree(np.ascontiguousarray(axis, dtype=float), "eV"),
            width_ha=_native.energy_to_hartree(float(width), "eV"),
            spinor=self._spinor(),
        )
        # States per Hartree to states per eV: the same division by the factor.
        return axis, _native.energy_to_hartree(np.ascontiguousarray(values, dtype=float), "eV")

    def _spinor(self):
        """Whether the levels are spinors (a spinor crystal, or a generalized Hartree-Fock reference).

        How many electrons a level holds is the native rule ``derived::level_degeneracy`` of this
        flag and the number of spin channels.
        """
        calculation = self._calculation_owner()
        crystal = calculation.result.periodic is not None and self._periodic_snapshot()["spinor"]
        reference = calculation.native_reference is not None and calculation.native_reference.snapshot()["method"] == "ghf"
        return bool(crystal or reference)

    def _tetrahedron(self, npoints, energies, kpts, projected=False, irreducible=False):
        """Native linear-tetrahedron DOS on a full Gamma-centered mesh (eV, per eV per cell).

        Returns ``(axis, dos, projection, shells)``. A crystal is diagonalized on the whole mesh,
        or on the irreducible zone of the operations its setup kept (``shells``: the ``(atom, l)``
        of each projection column); the bands of an unfolded supercell are diagonalized on the
        whole mesh and projected on its own orbitals (``shells`` is ``None``).
        """
        calculation = self._calculation_owner()
        bloch = _bloch.is_supercell(calculation)
        if bloch and irreducible:
            raise NotImplementedError("the irreducible zone is not available for the bands of a supercell")
        if not bloch and calculation.result.periodic is None:
            raise ValueError("the tetrahedron method needs a crystal: a molecule has no k mesh")
        if isinstance(kpts, dict):
            spec = kpts
        else:
            own = _bloch.supercell(calculation)["mesh"] if bloch else calculation._kpts_spec["size"]
            spec = {"gamma": True, "size": own if kpts is None else kpts}
        size, gamma = tuple(spec["size"]), spec.get("gamma", True)
        if not bloch:
            raw = calculation.result.periodic.tetrahedron_dos(
                list(size), gamma=gamma, axis=None if energies is None else np.ascontiguousarray(energies, dtype=float),
                npoints=int(npoints), projected=projected, irreducible=irreducible)
            return raw["axis"], raw["dos"], raw.get("projected"), raw.get("groups")
        # The mesh as requested: the native method refuses one that is not Gamma-centered.
        fractional = calculation.context.kmesh(list(size), gamma=gamma, time_reversal=False)["full"]
        levels, weights = _bloch.bands_at(calculation, fractional)
        atoms = calculation.atoms if calculation.atoms is not None else self.atoms
        raw = _native.tetrahedron_dos(
            calculation.context,
            list(size),
            np.ascontiguousarray(atoms.cell.array, dtype=float),
            [list(map(float, k)) for k in fractional],
            np.ascontiguousarray(levels, dtype=np.float64),
            None if energies is None else np.ascontiguousarray(energies, dtype=float),
            npoints=int(npoints),
            projections=np.ascontiguousarray(weights, dtype=np.float64) if projected else None,
            spinor=self._spinor(),
        )
        return raw["axis"], raw["dos"], raw.get("projected"), None

    @plane_wave_analysis.routed(plane_wave_analysis.pdos)
    def pdos(self, width=0.1, npoints=2001, energies=None, integration="gaussian", kpts=None, irreducible=False):
        """Projected density of states ``(energies, {(atom, l): values})`` in eV.

        The projections are the Lowdin weights of each band on the atomic orbitals, so the
        channels add up to :meth:`dos`. ``integration`` and ``irreducible`` are as in
        :meth:`dos`; a quantum method on a crystal (unfolded supercell bands) takes
        ``"tetrahedron"`` only. On the tetrahedron routes the weights of bands that are degenerate
        are shared equally; the Gaussian route keeps them as the eigensolver returns them (the
        shell sums of a degenerate set are fixed by the symmetry, the split inside it is not).
        """
        calculation = self._calculation_owner()
        _native.Session.dos_integration(integration, irreducible)
        bloch = _bloch.is_supercell(calculation)
        if bloch:
            labels = _bloch.primitive_shells(calculation)
        elif not hasattr(calculation, "_orbital_groups"):
            raise NotImplementedError("a cached crystal has no atom-to-orbital labels")
        else:
            labels = calculation._orbital_groups
        if integration == "tetrahedron":
            axis, _, values, shells = self._tetrahedron(npoints, energies, kpts, True, irreducible)
            if shells is not None:
                return axis, {tuple(shell): values[:, i] for i, shell in enumerate(shells)}
        else:
            if bloch:
                raise NotImplementedError(
                    "the projected density of a supercell's unfolded bands is computed with "
                    "integration='tetrahedron'"
                )
            if kpts is not None:
                raise ValueError("a Gaussian PDOS uses the calculation's own mesh: omit kpts")
            axis, _ = self.dos(width, npoints, energies)
            values = (
                _native.energy_to_hartree(np.ascontiguousarray(calculation.result.periodic.dos(
                    _native.energy_to_hartree(np.ascontiguousarray(axis, dtype=float), "eV"),
                    width_ha=_native.energy_to_hartree(float(width), "eV"),
                    projected=True,
                ), dtype=float), "eV")
            )
        if values.shape[1] != len(labels):
            raise NotImplementedError(
                "the projection channels do not match the atom-to-orbital labels of this basis"
            )
        names = {repr(shell): shell for shell in labels}
        keys, sums = calculation.context.group_columns(
            np.ascontiguousarray(values, dtype=float), [repr(shell) for shell in labels])
        return axis, {names[key]: total for key, total in zip(keys, sums)}

    def get_elastic_constants(self, **options):
        """Crystal elastic stiffness tensor C_ij (Voigt), VRH moduli, and Born stability."""
        from .properties_ext import elastic_constants

        return elastic_constants(self._calculation_owner(), **options)

    def get_ir_raman_spectrum(self, **options):
        """Vibrational modes, IR intensities, and Raman activities (with NAC option for polar crystals)."""
        from .properties_ext import ir_raman_spectrum

        return ir_raman_spectrum(self._calculation_owner(), **options)

    def get_phonon_dispersion(self, q_points=None, **options):
        """Finite-q supercell phonon dispersion for periodic NAO-AE DFT crystals."""
        from .properties_ext import phonon_dispersion

        return phonon_dispersion(self._calculation_owner(), q_points=q_points, **options)

    def get_dfpt_phonons(self, **options):
        """All-electron NAO-AE DFPT phonons, real-space IFCs, dispersion, VDOS, and mode export."""
        from .properties_ext import dfpt_phonons

        return dfpt_phonons(self._calculation_owner(), **options)

    def get_vdos(self, **options):
        """Vibrational Density of States (VDOS) and harmonic thermodynamics via DFPT or finite differences."""
        from .properties_ext import vdos

        return vdos(self._calculation_owner(), **options)

    def get_superconductivity(self, **options):
        """First-principles NAO-AE DFPT EPC, Migdal-Eliashberg, and BCS superconductivity."""
        from .properties_ext import superconductivity

        return superconductivity(self._calculation_owner(), **options)

    def get_double_resonance_raman(self, **options):
        """4th-order KHD Double-Resonance Raman spectrum (G, D, D', 2D/G' bands) for periodic
        NAO-AE DFT crystals (e.g. graphene)."""
        from .properties_ext import double_resonance_raman

        return double_resonance_raman(self._calculation_owner(), **options)

    def get_ldos(self, e_min, e_max, **options):
        """Energy-windowed 3D real-space Local Density of States (LDOS)."""
        from .properties_ext import ldos

        return ldos(self._calculation_owner(), e_min, e_max, **options)

    def get_stm(self, bias_v, **options):
        """Tersoff-Hamann simulated STM image (constant-height or constant-current)."""
        from .properties_ext import stm

        return stm(self._calculation_owner(), bias_v, **options)

    def get_shg(self, energies=None, damping=0.1, *, bands=None, scissor=0.0, symmetry=True, kpts=None):
        """Second-harmonic generation tensor ``chi^(2)(-2w; w, w)`` of an insulating crystal
        (:class:`~mandacaru.analysis.nlo.ShgSpectrum`), supported for both ``PAW-LCAO`` and ``NAO-AE``."""
        from .nlo import shg

        return shg(
            self._calculation_owner(),
            energies=energies,
            damping=damping,
            bands=bands,
            scissor=scissor,
            symmetry=symmetry,
            kpts=kpts,
        )

    def get_hyperpolarizability(self, *, field_step=0.005, compute_gamma=False,
                                origin=(0.0, 0.0, 0.0), tolerance=1e-10, max_iterations=400):
        """Finite-field static molecular polarizability ``alpha``, first hyperpolarizability ``beta``,
        and optional diagonal second hyperpolarizability ``gamma``
        (:class:`~mandacaru.analysis.nlo.Hyperpolarizability`)."""
        from .nlo import hyperpolarizability

        return hyperpolarizability(
            self._calculation_owner(),
            field_step=field_step,
            compute_gamma=compute_gamma,
            origin=origin,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
