"""The pool and sector of a spinor (generalized-orbital) model.

The spin slots of a spinor model are not spins, so the pools that fit it conserve the electron
count and mix the slots: ``"spin-orbit-generalized"`` for the growing ADAPT methods and
``"spin-orbit"`` (the excitations of the reference) for the others, as ``"ceo"`` and
``"fermionic"`` on a collinear model; the native problem refuses an explicit pool that keeps the
spin of an excitation. The sector is the total-number one unless ``pool=`` or ``sector=`` says
otherwise. The resolved pool is written back to the calculator so the run log and the checkpoint
state the pool that ran.
"""


def options(driver, common):
    """``common`` (the problem options of ``driver``) with the pool and sector a spinor model takes."""
    pool, sector = driver._given
    if pool is None:  # the growing ADAPT methods screen the generalized pool, as "ceo" on a collinear model
        driver._pool = "spin-orbit-generalized" if driver._capabilities.solver == "adapt" else "spin-orbit"
    if sector is None:
        driver._sector = driver._pool != "qubit" and driver._hva is None and not driver._taper
    return {**common, "pool": driver._pool, "sector": driver._sector}
