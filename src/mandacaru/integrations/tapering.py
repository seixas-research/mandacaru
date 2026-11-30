"""Z2 tapering as an option: its validation.

The symmetries, the Clifford, the sector and the dropped pool generators are
all found and applied in Rust (``QuantumProblem`` built with ``taper=True``),
and the run log's ``Z2 tapering`` line is written there too
(``run_log_electrons``); this module only decides which combinations of options
the calculator accepts.
"""


def validate(taper, *, transfer, save_hamiltonian):
    """Check ``taper=`` against the options it cannot be combined with; return it.

    ``taper`` must be a ``bool`` (``TypeError``). The other refusals are
    ``ValueError`` and name what the tapered register cannot do:

    * ``transfer=True``: a carried ansatz indexes the untapered pool;
    * ``save_hamiltonian``: the file would hold the tapered terms beside the
      untapered mapping, which no reader can load back.

    What ``sector`` and ``ansatz="hva"`` mean on a tapered register is decided
    natively (``Session.resolve_sector``).
    """
    if type(taper) is not bool:
        raise TypeError("taper must be True or False")
    if not taper:
        return False
    if transfer:
        raise ValueError("taper=True does not combine with transfer=True: the carried ansatz is untapered")
    if save_hamiltonian:
        raise ValueError(
            "taper=True does not combine with save_hamiltonian: the tapered terms would be "
            "written beside the untapered mapping and could not be loaded back"
        )
    return True
