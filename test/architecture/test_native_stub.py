"""`_native.pyi` is the typed contract of the extension: it parses and names exactly what is exported.

The extension is a compiled module: nothing in it is checked against its stub by a type checker run
on Python alone. Two drifts went unnoticed for days (a stray line that stopped the stub from
parsing, and bindings registered without a stub), so this test compares the two by name.
"""

import ast
from pathlib import Path

import pytest

from mandacaru import _native

STUB = Path(_native.__file__).with_name("_native.pyi")


def exported_names(module):
    """The public names of the extension: functions, classes and constants, no dunders."""
    return {name for name in dir(module) if not (name.startswith("__") and name.endswith("__"))}


def typed_dict_names(tree):
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(isinstance(base, ast.Name) and base.id == "TypedDict" for base in node.bases)
    }


def stub_names(tree):
    """Top-level names the stub defines: ``def``, ``class`` and annotated or plain constants."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def stub_findings(source, exported):
    """Every way the stub ``source`` fails to describe the ``exported`` names, as readable lines.

    A ``TypedDict`` in the stub is a typed return shape of a binding that returns a ``dict``: it
    exists for the type checker only, so the extension does not export it. Nothing else may be in
    the stub without being exported.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"the stub does not parse: line {error.lineno}: {error.msg}"]
    defined = stub_names(tree)
    findings = [f"exported without a stub: {name}" for name in sorted(exported - defined)]
    typing_only = typed_dict_names(tree)
    findings += [
        f"stub without an export: {name}" for name in sorted(defined - exported - typing_only)
    ]
    return findings


def test_the_stub_parses_and_names_exactly_what_the_extension_exports():
    assert stub_findings(STUB.read_text(encoding="utf-8"), exported_names(_native)) == []


def test_the_stub_declares_typed_dicts_only_for_shapes_the_extension_does_not_export():
    tree = ast.parse(STUB.read_text(encoding="utf-8"))
    assert typed_dict_names(tree) & exported_names(_native) == set()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def a() -> int: ...\n) -> int: ...\n", "the stub does not parse: line 2"),
        ("def a() -> int: ...\n", "exported without a stub: b"),
        ("def a() -> int: ...\ndef b() -> int: ...\ndef c() -> int: ...\n", "stub without an export: c"),
    ],
)
def test_the_comparison_reports_each_kind_of_drift(source, expected):
    assert stub_findings(source, {"a", "b"})[0].startswith(expected)
