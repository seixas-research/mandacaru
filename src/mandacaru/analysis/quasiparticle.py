"""Views of a crystal's G0W0 quasiparticle calculation (``periodic::gw``): the energies and
gaps, a Fourier-interpolated band structure and the density of states. Every number comes from
Rust in the user's units; the views hold none of their own arithmetic."""


class Quasiparticles:
    """The one-shot G0W0 quasiparticle energies of an insulating crystal.

    Returned by :meth:`Mandacaru.get_gw`.

    Attributes
    ----------
    ks_direct_gap, ks_indirect_gap, qp_direct_gap, qp_indirect_gap : float
        The Kohn-Sham and quasiparticle direct and indirect gaps on the mesh, eV (Ha).
    qp_eigenvalues : ndarray
        ``(spins * k-points, bands)`` the quasiparticle energies of the calculation's mesh
        (the quasiparticle correction inside the requested ``bands`` window, a scissor shift
        outside), eV (Ha). :meth:`Mandacaru.get_gw_bands` and :meth:`Mandacaru.get_gw_dos` read it.
    cutoff, exchange_cutoff : float
        The plane-wave cutoffs of the response and of the exchange self-energy, 1/Angstrom (1/Bohr).
    omega_p, damping : float
        The Godby-Needs plasmon frequency and the broadening of the correlation self-energy,
        eV (Ha).
    symmetry : bool
        Whether the crystal's symmetry reduced the k- and q-points; ``ibz_kpoints``,
        ``ibz_qpoints`` and ``full_kpoints`` count them.
    wall_time_s : float
        The seconds the native run took.
    functional, energy_unit : str
        The Kohn-Sham reference's functional and ``"eV"`` or ``"Ha"``.
    record : list of tuple
        The ``[G0W0 QUASIPARTICLE ENERGIES]`` run-log record, ``(name, text)`` pairs.
    txt, json : str
        The native text table and JSON document of the run.
    """

    def __init__(self, data):
        self.__dict__.update(data)


class QuasiparticleBands:
    """The Kohn-Sham and G0W0 bands along a path, Fourier-interpolated from the mesh.

    Returned by :meth:`Mandacaru.get_gw_bands`.

    Attributes
    ----------
    kpoints : ndarray
        ``(n, 3)`` fractional k-points of the path.
    bandpath : ase.dft.kpoints.BandPath
        The path, with its labels and special points.
    ks_eigenvalues, qp_eigenvalues : ndarray
        ``(spins, n, bands)`` the energies, eV (Ha).
    vbm, cbm, direct_gap, indirect_gap : float
        The quasiparticle band edges and gaps along the path, eV (Ha).
    csv, txt, json : str
        The native tables (CSV energies are in eV relative to the valence-band maximum).
    """

    def __init__(self, data, bandpath):
        self.__dict__.update(data)
        self.bandpath = bandpath


class QuasiparticleDos:
    """The G0W0 total density of states and its orbital projection.

    Returned by :meth:`Mandacaru.get_gw_dos`.

    Attributes
    ----------
    energies : ndarray
        ``(n,)`` the energy grid asked for, eV (Ha).
    total_dos : ndarray
        ``(spins, n)`` states per eV (per Ha) of the cell.
    pdos : ndarray
        ``(n, orbitals)`` the weight of each orthogonalized orbital, states per eV (per Ha).
    vbm : float
        The quasiparticle valence-band maximum on the mesh, eV (Ha).
    spins : int
        The spin channels of ``total_dos``.
    csv, json : str
        The native tables.
    """

    def __init__(self, data):
        self.__dict__.update(data)
