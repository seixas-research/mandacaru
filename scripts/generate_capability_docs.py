"""Write the generated sections of the reference pages from the native tables.

``docs/source/reference/not_yet_available.md`` lists the capability census
(``mandacaru_models::capability::REFUSALS``) and ``docs/source/reference/methods.md`` the
functional registry (``mandacaru_models::FUNCTIONALS``). Each section sits between a
``% BEGIN generated: <name>`` and a ``% END generated: <name>`` line (MyST comments); the text
between them is rewritten, nothing else. ``test/test_docs_links.py`` fails while a section
differs from what this script writes.

Usage: ``python scripts/generate_capability_docs.py`` (``--check`` only reports).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "source" / "reference"


def _cell(value) -> str:
    if value is None or value is False:
        return "no"
    if value is True:
        return "yes"
    return f"{value:g}" if isinstance(value, float) else str(value)


def census_section() -> str:
    from mandacaru import _native

    lines = [
        "These combinations raise by name, from one table in the engine (the capability",
        "census); each row is the exact message the error carries, with `{xc}` the functional.",
        "",
        "| Feature | System | Property | Raises | Message |",
        "| --- | --- | --- | --- | --- |",
    ]
    for feature, system, prop, error, message in _native.capability_table():
        lines.append(f"| {feature} | {system} | {prop} | `{error}` | {message.replace('|', '/')} |")
    return "\n".join(lines)


def functional_section() -> str:
    from mandacaru import _native

    lines = [
        "The functionals `xc=` accepts, read from the engine's registry. \"Noncollinear\" is the",
        "spinor point function, \"relativistic exchange\" the correction of a spin-orbit dataset,",
        "\"TS s_R\" the Tkatchenko-Scheffler damping range of `vdw=\"ts\"` (\"no\": refused), "
        "and \"MBD beta\" the range-separation parameter of `vdw=\"mbd\"` (\"no\": requires `mbd_beta`).",
        "",
        "| `xc` | Point function | Gradient | Meta-GGA | Noncollinear | Relativistic exchange "
        "| Screened exchange | rVV10 b | TS s_R | MBD beta |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for f in _native.functional_table():
        cells = [f"`{f['name']}`", f["semilocal"]] + [
            _cell(f[key]) for key in (
                "gradient", "meta", "noncollinear", "relativistic_exchange",
                "screened_exchange", "nonlocal_b", "ts_range", "mbd_beta")
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


SECTIONS = {
    "capability census": (REFERENCE / "not_yet_available.md", census_section),
    "functional registry": (REFERENCE / "methods.md", functional_section),
}


def markers(name: str) -> tuple[str, str]:
    return f"% BEGIN generated: {name}", f"% END generated: {name}"


def rewrite(text: str, name: str, body: str) -> str:
    begin, end = markers(name)
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError(f"expected one {begin!r} and one {end!r} line")
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    # A blank line on each side keeps the table a block of its own (MyST ends a table at one).
    return f"{head}{begin}\n\n{body}\n\n{end}{tail}"


def stale() -> list[str]:
    """The names of the sections whose text differs from what the code generates."""
    out = []
    for name, (path, render) in SECTIONS.items():
        text = path.read_text(encoding="utf-8")
        if rewrite(text, name, render()) != text:
            out.append(name)
    return out


def main(argv: list[str]) -> int:
    if "--check" in argv:
        names = stale()
        for name in names:
            print(f"stale generated section: {name}")
        return 1 if names else 0
    for name, (path, render) in SECTIONS.items():
        text = path.read_text(encoding="utf-8")
        path.write_text(rewrite(text, name, render()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
