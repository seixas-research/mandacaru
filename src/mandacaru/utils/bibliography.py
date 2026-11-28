# -*- coding: utf-8 -*-
# file: src/mandacaru/utils/bibliography.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The reference database a run's ``references.bib`` is assembled from.

One :class:`Reference` per method, basis family, mapping, pool, optimizer and
code Mandacaru can use.  The citation records live in
``crates/mandacaru-engine/data/bibliography.json`` (embedded in
``mandacaru-engine``) and are loaded via :func:`mandacaru._native.bibliography_records`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json

from .. import _native


@dataclass(frozen=True)
class Reference:
    """One bibliography entry.

    ``key`` is the BibTeX citation key and the identifier the rest of the code
    uses.  ``entry`` is the rendered BibTeX record, already abbreviated and
    indented.  ``note`` says what in a run pulls the entry in, and is written
    into the file as a comment so a reader can tell why a paper is there.
    ``verified`` is ``False`` when the record was not read from a local PDF.
    """

    key: str
    entry: str
    note: str
    verified: bool = True
    topics: tuple = field(default_factory=tuple)


def _load_categories() -> dict[str, list[Reference]]:
    groups: dict[str, list[Reference]] = {
        "algorithms": [],
        "pools": [],
        "mappings": [],
        "bases": [],
        "optimizers": [],
        "codes": [],
    }
    for raw in json.loads(_native.bibliography_records()):
        groups[raw["category"]].append(
            Reference(
                key=raw["key"],
                entry=raw["entry"],
                note=raw["note"],
                verified=bool(raw["verified"]),
                topics=tuple(raw["topics"]),
            )
        )
    return groups


_CATEGORIES = _load_categories()
_ALGORITHMS = _CATEGORIES["algorithms"]
_POOLS = _CATEGORIES["pools"]
_MAPPINGS = _CATEGORIES["mappings"]
_BASES = _CATEGORIES["bases"]
_OPTIMIZERS = _CATEGORIES["optimizers"]
_CODES = _CATEGORIES["codes"]

#: Every reference, keyed by its BibTeX key.
REFERENCES = {
    r.key: r
    for r in (_ALGORITHMS + _POOLS + _MAPPINGS + _BASES + _OPTIMIZERS + _CODES)
}

#: Entries whose record was not read from a local source; a manuscript should
#: check these against the journal.
UNVERIFIED = tuple(k for k, r in REFERENCES.items() if not r.verified)


def resolve(keys) -> list:
    """The :class:`Reference` objects for ``keys``, in database order.

    Order is the database's, not the caller's, so the same run always produces
    the same file whatever order the keys were collected in.  An unknown key
    raises rather than being dropped -- a silently missing citation is worse
    than a loud one.
    """
    wanted = set(keys)
    unknown = sorted(wanted - set(REFERENCES))
    if unknown:
        raise KeyError(
            f"no bibliography entry for {unknown}; known keys are "
            f"{sorted(REFERENCES)}"
        )
    return [r for key, r in REFERENCES.items() if key in wanted]


def bibtex(keys, header: str | None = None) -> str:
    """Render ``keys`` as a BibTeX file.

    Each entry is preceded by a comment saying what in the run pulled it in,
    and by `` [unverified record]`` when the record was not read from a local source.
    """
    lines = []
    if header:
        lines += [f"% {line}" if line else "%" for line in header.splitlines()]
        lines.append("")
    for reference in resolve(keys):
        lines.append(
            f"% {reference.note}"
            + ("" if reference.verified else "  [unverified record]")
        )
        lines.append(reference.entry)
        lines.append("")
    return "\n".join(lines)
