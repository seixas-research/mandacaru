"""The G15 geometry gate of a PAW-LCAO library: run the scans, report the findings.

For each system the gate scans the energy along one length with the engine (a molecule's bond,
a crystal's cubic lattice constant), reads the minimum, and compares it with the all-electron
length of `paw::validate::geometry` (the references, the targets, the scan and its basis filter
pin all live in Rust). A length that misses its target is a *finding*, printed and returned, never
a refusal: the library is not changed by this script and nothing is written but what it prints.

    python scripts/geometry_gate.py LIBRARY_FOLDER [--system N2 Si ...] [--size QZ2P]
                                    [--xc pbe] [--spacing 0.2] [--threads 2]
    python scripts/geometry_gate.py LIBRARY_FOLDER --atoms Zn Cd Cu Au Pt [--size DZP]

`--atoms` reports the G16 rows instead: the isolated atom's energy in the default basis of `--size`
at `--spacing` against the same atom in the largest basis (the basis part, a finding above 1 eV) and
the largest basis against the fine grid (the grid part, a finding above 0.5 eV), never a refusal;
the energy against the record's reference valence is printed as a measurement.

`LIBRARY_FOLDER` is the set's folder (`.../pbe-sr`). The targets are held at QZ2P only; at another
size the rows are measurements with no threshold. Run it in a scratch folder: a calculation writes
temporary files into its working directory.
"""

from __future__ import annotations

import argparse
import sys

from ase import Atoms
from ase.build import bulk, molecule

from mandacaru import Mandacaru, _native
from mandacaru.pseudopotentials.native_context import context


def scan(system: str, folder: str, *, size: str, xc: str, spacing: float, threads: int) -> dict:
    """The G15 row of `system` (a `PawGateRow`) from a scan with the calculator."""
    reference = _native.paw_geometry_reference(system)
    plan = _native.paw_geometry_plan(system, spacing)
    crystal = reference["kind"] == "crystal"
    basis = {"name": "PAW-LCAO", "size": size, "paw_dataset": folder}
    if crystal:
        # One pin for the whole scan: the coarsest cell's filter, so the basis does not follow
        # the cell along the curve.
        basis["filter_cutoff"] = plan["pin_ev"]
    else:
        start = molecule(system)
        start.set_positions(start.get_positions() * (reference["length"] / start.get_distance(0, 1)))
    points = []
    for scale in plan["scales"]:
        if crystal:
            atoms = bulk(system, reference["structure"], a=reference["length"] * scale)
            options = {
                "grid_spacing": spacing * scale,
                "kpts": {"size": (reference["mesh"],) * 3, "gamma": True},
                "smearing": {"method": "fermi-dirac", "width": reference["smearing"]},
            }
        else:
            atoms = start.copy()
            atoms.set_positions(start.get_positions() * scale)
            atoms.center(vacuum=4.0)
            options = {"grid_spacing": spacing}
            if system == "O2":
                atoms.set_initial_magnetic_moments([1.0, 1.0])
                options["spin"] = True
        atoms.calc = Mandacaru(method="dft", xc=xc, basis=basis, parallelization={"threads": threads},
                               **options)
        points.append((scale, atoms.get_potential_energy()))
    return _native.paw_geometry_row(system, size, points)


def confined_atom(folder: str, symbol: str, *, size: str, xc: str, spacing: float, threads: int) -> list[dict]:
    """The G16 rows of `symbol`'s file: the isolated atom (spherical, non-spin-polarized, Fermi-Dirac
    occupations, 6 Angstrom of vacuum) in the default basis of `size` at `spacing`, in the largest
    basis at `spacing`, and in the largest basis on the fine grid."""
    path = f"{folder}/{symbol}.parquet"

    def energy(basis_size: str, shift, step: float) -> float:
        atom = Atoms(symbol, positions=[[0.0, 0.0, 0.0]])
        atom.center(vacuum=6.0)
        basis = {"name": "PAW-LCAO", "size": basis_size, "paw_dataset": folder}
        if shift is not None:
            basis["energy_shift"] = shift
        atom.calc = Mandacaru(method="dft", xc=xc, basis=basis, grid_spacing=step,
                              smearing={"method": "fermi-dirac", "width": 0.05},
                              parallelization={"threads": threads})
        return atom.get_potential_energy()

    limits = _native.paw_confined_atom_limits()
    atom_ev = energy(size, None, spacing)
    large_ev = energy(limits["basis"], limits["energy_shift"], spacing)
    fine_ev = energy(limits["basis"], limits["energy_shift"], limits["spacing"])
    return _native.paw_confined_atom_rows(context(), path, size, spacing, atom_ev, large_ev, fine_ev)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", help="the set's folder, e.g. <library>/pbe-sr")
    parser.add_argument("--system", nargs="+", default=None,
                        help="systems of the reference table (default: all)")
    parser.add_argument("--atoms", nargs="+", default=None,
                        help="elements whose G16 confined-atom row is reported instead of the scans")
    parser.add_argument("--size", default=_native.paw_geometry_plan("N2", 0.2)["basis"])
    parser.add_argument("--xc", default="pbe")
    parser.add_argument("--spacing", type=float, default=0.2, help="grid spacing, Angstrom")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    for symbol in args.atoms or ():
        for row in confined_atom(args.folder, symbol, size=args.size, xc=args.xc, spacing=args.spacing,
                                 threads=args.threads):
            label = "FINDING" if row["finding"] else row["status"]
            print(f"{row['gate']} {symbol:>5} {label:>8}  {row['check']}: {row['detail']}", flush=True)
    if args.atoms:
        return 0
    systems = args.system or _native.paw_geometry_systems()
    for system in systems:
        row = scan(system, args.folder, size=args.size, xc=args.xc, spacing=args.spacing,
                   threads=args.threads)
        label = "FINDING" if row["finding"] else row["status"]
        print(f"{row['gate']} {system:>5} {label:>8}  {row['check']}: {row['detail']}", flush=True)
        if row["finding"]:
            print(f"geometry gate: finding: {row['check']}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
