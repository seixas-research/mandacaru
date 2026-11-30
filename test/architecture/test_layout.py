"""Keep language and scientific dependency boundaries executable locally."""

from pathlib import Path
import runpy

import pytest

CHECKS = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/check_architecture.py")
)


def test_repository_obeys_architectural_boundaries():
    CHECKS["check"]()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("use crate::quantum::C64;", {"quantum"}),
        (
            "use crate::{math::fft::{Fft3, fast_len}, quantum::C64, Context};",
            {"math", "quantum", "Context"},
        ),
        ("crate :: { models, paw::{channel, radial} };", {"models", "paw"}),
        ('// crate::quantum\n/* crate::paw */ let s = "crate::molecular";', set()),
    ],
)
def test_rust_dependency_detection_handles_groups_and_ignores_text(source, expected):
    assert CHECKS["rust_dependencies"](source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("use p::space_group::{detect, Detection, Magnetism, Structure, Tolerances};", []),
        ("use p::space_group::{detect::{detect, Detection}, Operations};", []),
        ("use p::space_group::{detect, Detection}; use q::find;", []),
        ("// use p::space_group::find;\n/* use p::space_group::Cell; */", []),
        ("use p::space_group::find;", ["p::space_group::find"]),
        ("use p::space_group::{detect, find as f};", ["p::space_group::find as f"]),
        ("use p::space_group::{detect, nested::{x, Cell}, Cell};", ["p::space_group::Cell"]),
        ("use p::{q::r, space_group::{self, find}};", ["p::space_group::find"]),
        ("use p::space_group::*;", ["p::space_group::*"]),
        ("use p::{space_group as sg, other};", ["p::space_group as sg"]),
        ("use p::space_group::{self as sg, detect};", ["p::space_group::self as sg"]),
    ],
)
def test_search_primitive_imports_see_groups_globs_aliases_and_nesting(source, expected):
    assert [name for _, name in CHECKS["search_primitive_imports"](source)] == expected


def test_crate_dependency_detection_includes_target_and_build_dependencies():
    manifest = {
        "dependencies": {"array": {"package": "numpy", "version": "0.30"}},
        "build-dependencies": {"pyo3-build-config": "0.30"},
        "target": {"cfg(unix)": {"dependencies": {"mandacaru-core": "0.1"}}},
    }
    assert CHECKS["cargo_dependencies"](manifest) == {
        "numpy",
        "pyo3-build-config",
        "mandacaru-core",
    }


def test_foreign_residue_flags_a_c_source_or_a_second_library(tmp_path):
    package = tmp_path / "mandacaru"
    (package / "integrals" / "csrc").mkdir(parents=True)
    (package / "target" / "release").mkdir(parents=True)
    (package / "_native.cpython-314-darwin.so").write_bytes(b"")
    (package / "target" / "release" / "lib_native.so").write_bytes(b"")
    (package / "integrals" / "grid.py").write_text("")
    assert CHECKS["foreign_residue"](package) == []
    (package / "integrals" / "csrc" / "kernels.C").write_text("")
    (package / "integrals" / "libmandacaru_integrals.dylib").write_bytes(b"")
    (package / "basis.f90").write_text("")
    assert CHECKS["foreign_residue"](package) == [
        "basis.f90: foreign source under the package",
        "integrals/csrc/kernels.C: foreign source under the package",
        "integrals/libmandacaru_integrals.dylib: shared library other than "
        "the _native extension",
    ]
