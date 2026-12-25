"""Views for nonlinear optical (NLO) properties: periodic Second-Harmonic Generation (SHG)
and molecular finite-field hyperpolarizabilities (alpha, beta, gamma). Every number comes from
Rust; these views hold no arithmetic of their own."""


class ShgSpectrum:
    """Second-harmonic generation tensor ``chi^(2)_{abc}(-2w; w, w)`` of a periodic crystal.

    Returned by :meth:`Mandacaru.get_shg`.
    """

    def __init__(self, data):
        self.__dict__.update(data)


class Hyperpolarizability:
    """Static molecular dipole polarizability ``alpha``, first hyperpolarizability ``beta``,
    and optional diagonal second hyperpolarizability ``gamma``.

    Returned by :meth:`Mandacaru.get_hyperpolarizability`.
    """

    def __init__(self, data):
        self.__dict__.update(data)
