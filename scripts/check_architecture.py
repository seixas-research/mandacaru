"""Check architectural boundaries without importing the extension or optional SDKs."""

import ast
from pathlib import Path
import re
import runpy
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/mandacaru"
BOUNDARY = (
    "calculation.py",
    "structure.py",
    "resources.py",
    "results.py",
    "specifications.py",
    "models/basis.py",
)
INTEGRATIONS = {
    "scipy",
    "jax",
    "qiskit",
    "braket",
    "cirq",
    "pandas",
    "pyarrow",
    "fastparquet",
    "matplotlib",
}
# The workspace crates, lowest layer first: a crate may depend only on crates before it.
LAYERS = [
    "mandacaru-kernels",
    "mandacaru-gpu",
    "mandacaru-math",
    "mandacaru-communications",
    "mandacaru-algebra",
    "mandacaru-parquet",
    "mandacaru-models",
    "mandacaru-basis",
    "mandacaru-paw",
    "mandacaru-periodic",
    "mandacaru-molecular",
    "mandacaru-quantum",
    "mandacaru-core",
    "mandacaru-engine",
    "mandacaru-python",
]
# Parquet is read and written by mandacaru-parquet; no Python package may return.
RETIRED_PARQUET_PACKAGES = {"fastparquet", "pandas", "pyarrow"}


# Follow explicit and grouped Rust paths (including `use crate::{math, paw}`).
# Strip comments and strings so explanatory text cannot create dependencies.
def rust_dependencies(source):
    source = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"', "", source, flags=re.S)
    tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|::|[{};,]", source)
    dependencies = set()
    for i in range(len(tokens) - 2):
        if tokens[i : i + 2] != ["crate", "::"]:
            continue
        if tokens[i + 2] != "{":
            dependencies.add(tokens[i + 2])
            continue
        depth = 1
        expect_name = True
        for token in tokens[i + 3 :]:
            if token == "{":
                depth += 1
            elif token == "}":
                depth -= 1
                if depth == 0:
                    break
            elif depth == 1:
                if expect_name and token not in {",", "::", ";"}:
                    dependencies.add(token)
                    expect_name = False
                elif token == ",":
                    expect_name = True
    return dependencies


def cargo_dependencies(manifest):
    sections = [manifest]
    sections.extend(manifest.get("target", {}).values())
    return {
        entry.get("package", name) if isinstance(entry, dict) else name
        for section in sections
        for category in ("dependencies", "build-dependencies", "dev-dependencies")
        for name, entry in section.get(category, {}).items()
    }


def numerics_gate():
    """The numerics gate of ``scripts/numerics_budget.py`` (one source of truth)."""
    return runpy.run_path(str(ROOT / "scripts/numerics_budget.py"))


def check_numerics():
    """Python numerics against ``test/architecture/python_numerics_budget.toml``."""
    gate = numerics_gate()
    return gate["check_budget"](gate["measure_package"](PACKAGE), gate["load_budget"]())


def check_numerics_dates(today=None):
    """Warn 30 days before a budget ``dies`` and fail past it.

    Kept out of ``check()`` so the test suite stays reproducible: only the
    command line (``python scripts/check_architecture.py``) enforces dates.
    """
    gate = numerics_gate()
    warnings, failures = gate["date_findings"](gate["load_budget"](), today)
    for line in warnings:
        print(f"warning: numerics budget: {line}", file=sys.stderr)
    return [f"numerics budget: {line}" for line in failures]


FOREIGN_SOURCE_SUFFIXES = (".c", ".h", ".cpp", ".f90")
LIBRARY_SUFFIXES = (".so", ".dylib", ".dll")
SKIPPED_DIRECTORIES = ("target", "__pycache__")


def foreign_residue(package):
    """C/C++/Fortran sources and shared libraries other than ``_native`` under ``package``.

    The numerical engine is the Rust extension; a foreign source or a second
    library beside it is the old compiled route that the cutover retired.
    ``target`` (cargo output) and ``__pycache__`` are skipped.
    """
    failures = []
    for path in sorted(Path(package).rglob("*")):
        relative = path.relative_to(package)
        if not path.is_file() or set(relative.parts) & set(SKIPPED_DIRECTORIES):
            continue
        name = path.name.lower()
        if name.endswith(FOREIGN_SOURCE_SUFFIXES):
            failures.append(f"{relative}: foreign source under the package")
        elif name.endswith(LIBRARY_SUFFIXES) and not name.startswith("_native"):
            failures.append(f"{relative}: shared library other than the _native extension")
    return failures


# The crystal's operations are detected once, by `space_group::detect` (one pair of tolerances, one
# lattice convention, one moment filter). `find` and `Cell` are the search's primitives: outside
# `space_group/` (and the tests) they would reopen the disagreement between the setup, the log, the
# views and the supercell that `detect` closed.
SEARCH_PRIMITIVES = re.compile(r"\bspace_group\s*::\s*(?:find|Cell)\b")
USE_DECLARATION = re.compile(r"\buse\s+([^;]*);")


def use_leaves(tree):
    """The leaves of a Rust `use` tree as ``(path, alias)``, nested groups expanded.

    ``a::{b as c, d::{e, *}}`` gives ``(("a", "b"), "c")``, ``(("a", "d", "e"), None)`` and
    ``(("a", "d", "*"), None)``: the whole path of a name, so a group, a glob, an `as` alias and a
    nested group are all read the way the compiler reads them.
    """
    tree = " ".join(tree.split())
    brace = tree.find("{")
    if brace < 0:
        path, _, alias = tree.partition(" as ")
        return [(tuple(p.strip() for p in path.split("::") if p.strip()), alias.strip() or None)]
    prefix = tuple(p.strip() for p in tree[:brace].split("::") if p.strip())
    inner, parts, depth, start = tree[brace + 1 : tree.rindex("}")], [], 0, 0
    for index, char in enumerate(inner):
        depth += (char == "{") - (char == "}")
        if char == "," and depth == 0:
            parts.append(inner[start:index])
            start = index + 1
    parts.append(inner[start:])
    return [
        (prefix + path, alias)
        for part in parts
        if part.strip()
        for path, alias in use_leaves(part)
    ]


def search_primitive_imports(source):
    """The `use` leaves of ``source`` that reach the search's primitives outside their module.

    A leaf is one when it names `space_group::find` or `space_group::Cell`, glob-imports
    `space_group::*`, or renames the module itself (`space_group as sg`, `space_group::{self as
    sg}`), which would hide the path from the direct check. Comments and strings are stripped first.
    """
    source = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"', "", source, flags=re.S)
    found = []
    for match in USE_DECLARATION.finditer(source):
        for path, alias in use_leaves(match.group(1)):
            if "space_group" not in path:
                continue
            tail = path[path.index("space_group") + 1 :]
            direct = bool(tail) and tail[0] in ("find", "Cell", "*")
            renamed = alias is not None and tail in ((), ("self",))
            if direct or renamed:
                line = source.count("\n", 0, match.start()) + 1
                found.append((line, "::".join(path) + (f" as {alias}" if alias else "")))
    return found


def check_detection_owner():
    failures = []
    owner = ROOT / "crates/mandacaru-periodic/src/space_group"
    for path in sorted((ROOT / "crates").glob("*/src/**/*.rs")):
        if owner in path.parents:
            continue
        text = path.read_text()
        source = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"', "", text, flags=re.S)
        hits = [
            (source.count("\n", 0, match.start()) + 1, match.group(0))
            for match in SEARCH_PRIMITIVES.finditer(source)
        ]
        for line, name in sorted(hits + search_primitive_imports(text)):
            failures.append(
                f"{path.relative_to(ROOT)}:{line}: `{name}` reaches the search primitives "
                "(`find`, `Cell`) outside space_group/: detect the operations with "
                "`space_group::detect`"
            )
    return failures


def check(dates=False):
    failures = []
    failures.extend(foreign_residue(PACKAGE))
    for filename in BOUNDARY:
        tree = ast.parse((PACKAGE / filename).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imports = [node.module or ""]
            else:
                imports = []
            for name in imports:
                if name.split(".")[0] in INTEGRATIONS:
                    failures.append(
                        f"{filename}:{node.lineno}: integration dependency {name} in calculation boundary"
                    )
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arguments = (
                    node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                )
                for arg in arguments:
                    if arg.arg in {"engine", "engine_options"}:
                        failures.append(
                            f"{filename}:{node.lineno}: retired execution selector {arg.arg}"
                        )
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    required = {
        "numpy",
        "ase",
        "matplotlib",
        "qiskit",
        "qiskit-ibm-runtime",
        "amazon-braket-sdk",
        "cirq",
        "pytest",
    }
    declared = {
        re.split(r"[<>=!~;\[]", item)[0].strip().lower()
        for item in metadata["project"]["dependencies"]
    }
    if missing := required - declared:
        failures.append(f"required Python dependencies are missing: {sorted(missing)}")
    # No Mandacaru module imports SciPy (its numerics are Rust); ASE installs it for itself.
    if "scipy" in declared:
        failures.append("scipy is not a Mandacaru dependency: remove it from pyproject.toml")
    extras = {
        re.split(r"[<>=!~;\[]", item)[0].strip().lower()
        for items in metadata["project"].get("optional-dependencies", {}).values()
        for item in items
    }
    if retired := RETIRED_PARQUET_PACKAGES & (declared | extras):
        failures.append(
            f"Parquet is native; Python packages must not be declared: {sorted(retired)}"
        )
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imports = [node.module or ""]
            else:
                continue
            for name in imports:
                if name.split(".")[0] in RETIRED_PARQUET_PACKAGES:
                    failures.append(
                        f"{path.relative_to(ROOT)}:{node.lineno}: imports retired Parquet package {name}"
                    )
    retired_extras = {
        "ase",
        "periodic",
        "visualization",
        "columnar",
        "qiskit",
        "braket",
        "cirq",
    }
    if retired_extras & metadata["project"].get("optional-dependencies", {}).keys():
        failures.append("runtime scientific and SDK dependencies must be required")
    for filename in (
        "_rust_molecular.py",
        "_rust_quantum.py",
        "hartree_fock.py",
        "dft.py",
        "spinor_dft.py",
        "periodic_dft.py",
        "vqe.py",
        "adapt_vqe.py",
        "base.py",
        "pool_driver.py",
        "subspace.py",
    ):
        if (PACKAGE / "algorithms" / filename).exists():
            failures.append(f"duplicate calculator orchestration: {filename}")
    for name in (
        "engine",
        "direct",
        "cholesky",
        "two_center",
        "localized",
        "fft",
        "buffers",
        "poisson",
    ):
        if (PACKAGE / "integrals" / (name + ".py")).exists():
            failures.append(f"legacy Python integral implementation: {name}")
    if (ROOT / ".github/workflows").exists() and any(
        (ROOT / ".github/workflows").glob("*.y*ml")
    ):
        failures.append("GitHub workflows are prohibited; use local checks")
    if any(PACKAGE.rglob("*.rs")):
        failures.append("Rust sources must live in crates/, outside the Python package")
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
    if set(workspace["members"]) != {f"crates/{name}" for name in LAYERS}:
        failures.append(
            f"the Cargo workspace members must be exactly the layered crates {LAYERS}"
        )
    manifests = {
        name: tomllib.loads((ROOT / "crates" / name / "Cargo.toml").read_text())
        for name in LAYERS
    }
    # Each crate depends only on crates below it in LAYERS, so Cargo itself keeps the
    # dependency graph acyclic and every layer below the physics free of it.
    for index, name in enumerate(LAYERS):
        internal = {d for d in cargo_dependencies(manifests[name]) if d.startswith("mandacaru-")}
        upward = internal - set(LAYERS[:index])
        if upward:
            failures.append(f"{name} depends on {sorted(upward)}, which are not below it")
        if name != "mandacaru-python" and {
            "pyo3", "pyo3-build-config", "numpy"
        } & cargo_dependencies(manifests[name]):
            failures.append(f"{name}: scientific crates cannot depend on Python bindings")
    if "mandacaru-core" not in cargo_dependencies(manifests["mandacaru-python"]):
        failures.append("Python bindings must use the scientific core")
    if (PACKAGE / "algorithms").exists():
        failures.append("the former Python algorithms package must not be restored")
    # ruzstd is the one third-party Parquet dependency: pinned and declared once,
    # in the workspace, and used by mandacaru-parquet only.
    ruzstd = workspace.get("dependencies", {}).get("ruzstd")
    if not isinstance(ruzstd, dict) or not str(ruzstd.get("version", "")).startswith("="):
        failures.append("the workspace must pin ruzstd to an exact version")
    elif ruzstd.get("default-features") is not False:
        failures.append("the workspace must declare ruzstd with default-features = false")
    for name, manifest in manifests.items():
        entry = {
            key: value
            for section in [manifest, *manifest.get("target", {}).values()]
            for category in ("dependencies", "build-dependencies", "dev-dependencies")
            for key, value in section.get(category, {}).items()
        }.get("ruzstd")
        if name == "mandacaru-parquet":
            if entry != {"workspace": True}:
                failures.append("mandacaru-parquet must take ruzstd from the workspace")
        elif entry is not None:
            failures.append(f"{name}: only mandacaru-parquet may depend on ruzstd")
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text())
    if sum(item["name"] == "ruzstd" for item in lock["package"]) != 1:
        failures.append("Cargo.lock must hold exactly one ruzstd package")
    hook = metadata["tool"]["hatch"]["build"]["targets"]["wheel"]["hooks"]["custom"][
        "path"
    ]
    if hook != "build_hooks/native.py" or not (ROOT / hook).is_file():
        failures.append("native packaging must use build_hooks/native.py")
    included = metadata["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    for path in ("crates", "build_hooks", "Cargo.toml", "Cargo.lock"):
        if path not in included:
            failures.append(f"native source distribution omits {path}")
    calculator = (PACKAGE / "calculation.py").read_text()
    for forbidden in ("set_buffer_dir(", "set_dump_buffers(", "subprocess", "ctypes"):
        if forbidden in calculator:
            failures.append(
                f"calculator contains process-global or compiler operation: {forbidden}"
            )
    failures.extend(check_detection_owner())
    failures.extend(check_numerics())
    if dates:
        failures.extend(check_numerics_dates())
    if failures:
        raise SystemExit("\n".join(failures))
    print("Architecture checks passed")


if __name__ == "__main__":
    check(dates=True)
