"""Controls and result metadata for native molecular ansatz handover."""
import math

from .. import _native


def configure(driver, *, transfer, transfer_threshold, transfer_steps, transfer_from,
              update_between_geometries, resume):
    if type(transfer) is not bool or type(update_between_geometries) is not bool:
        raise TypeError("transfer and update_between_geometries must be booleans")
    if transfer_from is not None:
        from ..calculation import Mandacaru

        if not isinstance(transfer_from, Mandacaru):
            raise TypeError(f"transfer_from must be a Mandacaru calculator, not {type(transfer_from).__name__}")
        if not transfer:
            raise ValueError("transfer_from requires transfer=True: after its first calculation this calculator's own transfer takes over")
    if not math.isfinite(transfer_threshold) or not 0 <= transfer_threshold <= 1:
        raise ValueError("transfer_threshold must be in [0,1]")
    if transfer_steps is not None and (type(transfer_steps) is not int or transfer_steps < 0):
        raise ValueError("transfer_steps must be a nonnegative integer or None")
    solver = driver.capabilities.solver
    if transfer and solver not in ("adapt", "search"):
        raise ValueError("molecular transfer requires ADAPT or an architecture search")
    if transfer and solver == "adapt" and driver.capabilities.objective == "subspace":
        raise NotImplementedError("molecular transfer is not built for subspace-adapt-vqe: use adapt-vqe or subspace-vasqa")
    if transfer and (resume is not None or driver._execute_circuits):
        raise ValueError("molecular transfer requires local native execution and a fresh geometry")
    if transfer_steps is not None and (not transfer or solver != "search"):
        raise ValueError("transfer_steps requires an architecture search with transfer=True")
    if update_between_geometries and not driver.capabilities.learned:
        raise ValueError("update_between_geometries requires valsqa or subspace-valsqa")
    driver._transfer, driver._transfer_threshold, driver._transfer_steps = transfer, transfer_threshold, transfer_steps
    driver._update_between_geometries, driver._transfer_seed, driver._transfer_info = update_between_geometries, None, None


def handover(result):
    """The native handover of the ansatz a result ended on, or ``None`` when it holds none."""
    if result.scf is None or result._model is None or result._problem is None:
        return None
    return result.scf.capture_transfer(
        result._model, result._problem, result._raw["indices"],
        result.optimal_parameters.tolist(), result._raw.get("hessian"))


def adopt(driver, donor):
    """Seed the first calculation of ``driver`` from the ansatz ``donor`` last ended on.

    The handover is captured now, under the donor's lock, so the donor may be closed or run again
    before the first ``run``; matching through the orbitals stays in ``prepare``.
    """
    with donor.resources.lock:
        if donor.result is None or donor.resources.closed:
            raise ValueError("transfer_from needs a donor that has finished a calculation (its result is empty, or it was closed or reset); run the donor first")
        differing = [name for name, mine, theirs in (
            ("method", driver.method, donor.method), ("pool", driver._pool, donor._pool),
            ("mapping", driver._mapping, donor._mapping), ("basis", driver._basis, donor._basis),
            ("active_space", driver._active_spec, donor._active_spec)) if mine != theirs]
        if differing:
            raise ValueError(f"transfer_from donor differs in {', '.join(differing)}")
        seed = handover(donor.result)
    if seed is None:
        raise ValueError("transfer_from donor's result holds no variational ansatz")
    driver._transfer_seed = (seed, True)


def capture(driver):
    previous = driver.result
    # A donor's seed waits for the first calculation that finishes; the calculator's own seed never
    # does (a run that failed before ``prepare`` must not hand a stale one to the next geometry).
    seed = driver._transfer_seed
    seed = seed if previous is None and seed is not None and seed[1] else None
    if driver._transfer and previous is not None and (own := handover(previous)) is not None:
        seed = (own, False)
    driver._transfer_seed = seed


def prepare(driver, reference):
    previous = driver._transfer_seed
    # A donor's seed is spent by the first run that reaches here: ``(None, True)`` stays until a
    # calculation finishes, so a retry after a failure says why it starts without the donor's ansatz.
    driver._transfer_seed = (None, True) if previous is not None and previous[1] else None
    driver._transfer_info = None
    if not driver._transfer:
        return None
    if previous is None or previous[0] is None or reference is None:
        spent = previous is not None and previous[0] is None
        driver._transfer_info = dict(
            accepted=False, confidence=0.,
            reason="the donor seed was spent by a run that did not finish; build a new calculator with transfer_from"
            if spent else "no previous molecular ansatz")
        return None
    seed = driver.native_reference.transfer_from(
        previous[0], reference.hamiltonian, driver.problem,
        threshold=driver._transfer_threshold)
    if previous[1] and seed["incompatible"]:
        raise ValueError(f"transfer_from donor does not match this system: {seed['reason']}")
    driver._transfer_info = seed
    return seed if seed["accepted"] else None


def record(driver, raw):
    if driver._transfer_info is not None:
        details = dict(driver._transfer_info)
        if details["accepted"] and "seed_relaxation" in raw:
            details["accepted"] = raw["seed_relaxation"]["kept"]
            if not details["accepted"]:
                details["reason"] = "the carried state did not improve the reference objective after relaxation"
        # The handed-over and the returned ansatz are one architecture when their canonical forms
        # agree (adjacent duplicates merged, identity angles dropped), never on the lists alone:
        # equal lists with one angle relaxed to zero are two architectures.
        carried, returned = details.get("indices"), raw["indices"]
        same = details["accepted"] and _native.canonical_architecture(
            returned, raw["parameters"].tolist()) == _native.canonical_architecture(carried, details["parameters"])
        details["architecture_changed"] = carried is not None and not same
        raw["transfer"] = details
