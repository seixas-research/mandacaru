"""The pool and sector of a model, resolved once its spin structure is known.

The calculator's constructor resolves the options before any model exists, so it cannot tell a
spinor (generalized-orbital) model from a collinear one; each build calls ``options`` with the real
answer, and the native ``resolve_sector`` (the one owner of the option, its default and what
``sector="symmetry"`` refuses) is called again with it. A collinear model keeps the pool and the
flags of the constructor, and the native call refuses a spin-orbit pool with
``sector="symmetry"`` there.

The spin slots of a spinor model are not spins, so the pools that fit it conserve the electron
count and mix the slots: ``"spin-orbit-generalized"`` for the growing ADAPT methods and
``"spin-orbit"`` (the excitations of the reference) for the others, as ``"ceo"`` and
``"fermionic"`` on a collinear model; the native problem refuses an explicit pool that keeps the
spin of an excitation. The sector is the total-number one unless ``pool=`` or ``sector=`` says
otherwise. The resolved pool is written back to the calculator so the run log and the checkpoint
state the pool that ran. ``sector="symmetry"`` restricts that total-number sector to the
reference's Z2 parities.
"""


def options(driver, common, spinor):
    """``common`` (the problem options of ``driver``) with the pool and sector of a model that is, or is not, a spinor one."""
    pool, sector = driver._given
    if pool is None and spinor:  # the growing ADAPT methods screen the generalized pool, as "ceo" on a collinear model
        driver._pool = "spin-orbit-generalized" if driver._capabilities.solver == "adapt" else "spin-orbit"
    driver._sector, driver._symmetry_sector = driver._session.resolve_sector(sector, driver._pool, driver._hva is not None, float(driver._shots), bool(driver._transfer), bool(spinor))
    return {**common, "pool": driver._pool, "sector": driver._sector, "symmetry_sector": driver._symmetry_sector}
