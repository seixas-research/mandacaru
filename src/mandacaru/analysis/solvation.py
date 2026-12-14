"""View of the implicit-solvent terms of a crystal's SCF (``periodic::solvation``)."""


class Solvation:
    """The solvation free energy of a calculation run with ``solvent=``.

    ``CalculationResult.solvation`` holds it (``None`` without a solvent). Every number is
    Rust's, in the user's units.

    Attributes
    ----------
    solvent : str
        The solvent preset, with its static and optical dielectric constants ``eps_static`` and
        ``eps_optical`` and the ``optical_mode`` its optical response uses.
    total, electrostatic, cavitation, ionic : float
        The solvation free energy and its electrostatic-polarization, cavity-surface and
        diffuse-ion parts, eV (Ha). The total is inside the calculation's energy.
    diffuse_ionic_charge : float
        The net charge of the diffuse electrolyte, e.
    surface_area : float
        The quantum cavity's surface, Angstrom^2 (Bohr^2).
    bulk_potential_plateau : float
        The electrostatic potential of the bulk solvent, eV (Ha).
    gpe_iterations, residual : int, float
        The conjugate-gradient iterations of the last generalized-Poisson solve and its final
        relative residual (the count of the solve of the last self-consistent step, which
        starts from the step before's potential).
    energy_unit : str
        ``"eV"`` or ``"Ha"``.
    txt : str
        The native ``[IMPLICIT SOLVATION]`` summary.
    """

    def __init__(self, data):
        self.__dict__.update(data)
