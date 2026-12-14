"""View of a crystal's X-ray absorption spectrum (``periodic::optics::xas``): the broadened
polarization-resolved cross-section of the absorbing atom's core-hole PAW setup. Every number
comes from Rust in the user's units."""


class XasSpectrum:
    """The XAS / XANES spectrum of one absorbing atom.

    Returned by :meth:`Mandacaru.get_xas`.

    Attributes
    ----------
    absorbing_atom : int
        The atom the core electron leaves, its ``element`` and the ``core_hole`` preset it
        carries (``"hch1s"``, ``"fch1s"``, ``"xch1s"``, ...).
    core_energy, energy_shift : float
        The core eigenvalue of the setup and the shift that places the spectrum on the
        total-energy scale (a transition-potential delta-SCF onset when ``dscf_onset`` was
        given), eV (Ha).
    energies : ndarray
        ``(n,)`` the photon energies asked for, eV (Ha).
    sigma_x, sigma_y, sigma_z, sigma_iso : ndarray
        ``(n,)`` the broadened cross-section along each Cartesian axis and its isotropic
        average (arbitrary units); ``sigma_pol`` is the one along ``polarization`` (``None``
        when none was given).
    transitions : int
        The core-to-conduction transitions of the mesh.
    functional, energy_unit : str
        The reference's functional and ``"eV"`` or ``"Ha"``.
    record : list of tuple
        The ``[XAS / XANES]`` run-log record, ``(name, text)`` pairs.
    txt, csv, sticks_csv, json : str
        The native text table (the twenty lowest transitions), the broadened spectrum, the raw
        stick spectrum and the JSON document.
    """

    def __init__(self, data):
        self.__dict__.update(data)
