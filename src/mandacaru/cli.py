"""Small command-line adapter for the native calculation API."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path


def _layout(text):
    """``kpts=4,threads=2`` as ``{"kpts": 4, "threads": 2}``; the keys and values are checked by
    ``Mandacaru(parallelization=...)``."""
    layout = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not key or key in layout:
            raise argparse.ArgumentTypeError(
                f"expected KEY=N pairs separated by commas (kpts, bands, threads), got {text!r}"
            )
        try:
            layout[key] = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{key} needs an integer, got {value!r}") from None
    return layout


def build_parser():
    """The parser of one calculation (``mandacaru GEOMETRY ...``); the task farm checks every
    task of a manifest against it."""
    from .version import __version__
    from .specifications import METHODS, FUNCTIONALS

    parser = argparse.ArgumentParser(
        description="Mandacaru native electronic-structure calculations",
        epilog="Many independent calculations: mandacaru farm MANIFEST (mandacaru farm --help).",
    )
    parser.add_argument(
        "geometry",
        nargs="?",
        help="Geometry JSON, or an ASE-supported file with the ase extra",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--method", choices=METHODS, default="dft")
    parser.add_argument("--xc", choices=FUNCTIONALS, default=None,
                        help="exchange-correlation functional of --method dft (default lda)")
    parser.add_argument("--basis", default="NAO-AE")
    parser.add_argument("--grid-spacing", type=float, default=0.2)
    parser.add_argument(
        "--precision", choices=("float64", "float32"), default="float64",
        help="precision (default float64). float32 stores float32 reals and complex64 "
             "complex numbers and runs the arithmetic on them in float32: the sampled "
             "and Bloch orbitals, the Poisson/FFT solves, the Cholesky factors and "
             "two-body model, the sphere and projection tables, the orbital-on-grid "
             "and Gram products and the quantum state vector; the small matrices, the "
             "SCF and DIIS iteration, the Hamiltonian coefficients and every final sum "
             "stay float64. Forces of quantum methods are computed under float32 too, and a "
             "tolerance float32 cannot reach does not raise")
    parser.add_argument(
        "--parallelization", type=_layout, default=None, metavar="kpts=K,bands=B,threads=T",
        help="processor layout (Mandacaru(parallelization=...)): K groups of k-point tasks of a "
             "crystal, B groups of states each, T workers each; a missing key is 1 "
             "(default: threads from MANDACARU_NUM_THREADS, OMP_NUM_THREADS, hardware per rank)")
    parser.add_argument("--memory-mb", type=int, default=32768)
    parser.add_argument("--forces", action="store_true")
    parser.add_argument("--load-hamiltonian")
    parser.add_argument("--save-hamiltonian")
    parser.add_argument("--load-crystal")
    parser.add_argument(
        "--crystal-orbitals", choices=("k-space", "real-space"), default=None,
        help="orbitals of a quantum method on a crystal: k-space (default), complex Bloch orbitals, "
             "or real-space, the real Born-von Karman supercell orbitals")
    parser.add_argument("--output")
    parser.add_argument(
        "--txt", metavar="FILE", default=None,
        help="write the text run log of the calculation to FILE (Mandacaru(txt=...)); "
             "without it the command writes no run log")
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "farm":
        from .farm import main as farm_main

        return farm_main(argv[1:])
    parser = build_parser()
    options = parser.parse_args(argv)
    from . import Mandacaru, _native
    from .structure import Geometry

    geometry = None
    if options.geometry:
        path = Path(options.geometry)
        if path.suffix == ".json":
            geometry = Geometry(**json.loads(path.read_text()))
        else:
            try:
                from ase.io import read
            except ImportError:
                parser.error(
                    "this geometry format needs the ase extra; JSON input needs no ASE")
            geometry = read(path)
    if geometry is None and not (options.load_hamiltonian or options.load_crystal):
        parser.error("provide geometry or a cached problem")
    # Passed only when given, so the calculator's own default and refusals apply.
    extra = ({} if options.crystal_orbitals is None
             else {"crystal_orbitals": options.crystal_orbitals})
    if options.parallelization is not None:
        extra["parallelization"] = options.parallelization
    if options.txt is not None:
        extra["txt"] = options.txt
    with Mandacaru(
        method=options.method,
        xc=options.xc or ("lda" if options.method == "dft" else None),
        basis=options.basis,
        grid_spacing=options.grid_spacing,
        precision=options.precision,
        resources={"memory_limit_bytes": options.memory_mb * 1024**2},
        load_hamiltonian=options.load_hamiltonian,
        save_hamiltonian=options.save_hamiltonian,
        load_crystal=options.load_crystal,
        **extra,
    ) as calculator:
        result = (
            calculator.calculate(geometry, properties=("energy", "forces"))
            if options.forces
            else calculator.run(geometry)
        )
        report = {
            "energy_ev": result.in_units("eV"),
            "converged": result.success,
            "method": options.method,
        }
        if options.forces:
            report["forces_ev_per_angstrom"] = calculator.results["forces"].tolist()
        text = json.dumps(report, indent=2)
        # Under `mpiexec` every rank holds the report; the first writes and prints it.
        if _native.writes_output():
            if options.output:
                Path(options.output).write_text(text + "\n")
            print(text)
    return 0
