#!/usr/bin/env python3
"""Census of instrument descriptions, per-note cards, and format strings (bead 3gc12.12.2).

Tracks convergence from per-note cards and shell `case "$note"` scripts toward one
unified `description.tsv` per instrument and the canonical schema formats.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

CARD_EXTENSIONS = (".performance", ".bar", ".material-strings", ".fsk")
AUX_PER_NOTE_EXTENSIONS = (".body", ".assembly")
SHARED_DATA_DIRS = frozenset({"bars", "mallets", "players", "reeds"})
SCHEMA_RE = re.compile(r"\b(frankensim[.-][A-Za-z0-9_.-]+?[.-]v\d+)\b")
SHELL_CASE_RE = re.compile(r'^\s*case\s+"?\$[A-Za-z0-9_]*note[A-Za-z0-9_]*"?\s+in\b', re.M | re.I)


def extract_schemas(path: pathlib.Path) -> set[str]:
    """Return distinct `frankensim-...-vN` / `frankensim.*.vN` schema strings declared in a card."""
    found: set[str] = set()
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return found
    for line in text.splitlines()[:40]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for m in SCHEMA_RE.finditer(stripped):
            found.add(m.group(1))
    return found


def scan_descriptions(root: pathlib.Path) -> dict:
    """Scan `data/instruments/descriptions` (or a test fixture root) and return a census dict."""
    if not root.is_dir():
        raise FileNotFoundError(f"descriptions root not found: {root}")

    families: dict[str, dict] = {}
    shared_dirs: list[str] = []
    schema_counts: collections.Counter[str] = collections.Counter()
    totals_by_ext: collections.Counter[str] = collections.Counter()

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        if entry.name in SHARED_DATA_DIRS:
            shared_dirs.append(entry.name)
            continue

        by_ext: collections.Counter[str] = collections.Counter()
        aux_by_ext: collections.Counter[str] = collections.Counter()
        family_schemas: set[str] = set()
        shell_note_dispatch: list[str] = []

        for fp in sorted(entry.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(entry).as_posix()
            suf = fp.suffix
            if suf in CARD_EXTENSIONS:
                by_ext[suf] += 1
                totals_by_ext[suf] += 1
                for sch in extract_schemas(fp):
                    family_schemas.add(sch)
                    schema_counts[sch] += 1
            elif suf in AUX_PER_NOTE_EXTENSIONS:
                aux_by_ext[suf] += 1
            elif suf == ".sh":
                try:
                    if SHELL_CASE_RE.search(fp.read_text(errors="replace")):
                        shell_note_dispatch.append(rel)
                except OSError:
                    pass

        has_desc = (entry / "description.tsv").is_file()
        per_note_cards = sum(by_ext.values())
        families[entry.name] = {
            "has_unified_description": has_desc,
            "per_note_cards": per_note_cards,
            "cards_by_extension": {ext: by_ext[ext] for ext in CARD_EXTENSIONS if by_ext[ext]},
            "aux_files_by_extension": {
                ext: aux_by_ext[ext] for ext in AUX_PER_NOTE_EXTENSIONS if aux_by_ext[ext]
            },
            "shell_note_dispatch_scripts": shell_note_dispatch,
            "schemas": sorted(family_schemas),
        }

    total_families = len(families)
    unified_families = sum(1 for v in families.values() if v["has_unified_description"])
    total_per_note_cards = sum(v["per_note_cards"] for v in families.values())
    shell_dispatch_count = sum(len(v["shell_note_dispatch_scripts"]) for v in families.values())

    return {
        "schema": "frankensim.instrument-description-census.v1",
        "root": root.as_posix(),
        "summary": {
            "instrument_families": total_families,
            "unified_description_families": unified_families,
            "remaining_without_description": total_families - unified_families,
            "total_per_note_cards": total_per_note_cards,
            "cards_by_extension": {ext: totals_by_ext[ext] for ext in CARD_EXTENSIONS},
            "shell_note_dispatch_scripts": shell_dispatch_count,
            "distinct_card_schemas": len(schema_counts),
        },
        "shared_data_dirs": shared_dirs,
        "schemas": dict(sorted(schema_counts.items())),
        "families": families,
    }


def render_markdown(census: dict) -> str:
    s = census["summary"]
    lines = [
        "# Instrument Description Census (`3gc12.12.2`)",
        "",
        f"- Instrument families: **{s['instrument_families']}** "
        f"(**{s['unified_description_families']}** with unified `description.tsv`, "
        f"**{s['remaining_without_description']}** remaining)",
        f"- Remaining per-note cards: **{s['total_per_note_cards']}** "
        + "("
        + ", ".join(f"`{k}`: {v}" for k, v in s["cards_by_extension"].items())
        + ")",
        f"- Shell scripts with per-note `case` dispatch: **{s['shell_note_dispatch_scripts']}**",
        f"- Distinct card format strings in use: **{s['distinct_card_schemas']}**",
        "",
        "| Family | Unified `description.tsv` | Per-note cards | Shell note dispatch | Schemas |",
        "| --- | :---: | ---: | ---: | --- |",
    ]
    for fam, info in census["families"].items():
        unified = "yes" if info["has_unified_description"] else "no"
        schemas = ", ".join(f"`{x}`" for x in info["schemas"]) or "-"
        lines.append(
            f"| `{fam}` | {unified} | {info['per_note_cards']} | "
            f"{len(info['shell_note_dispatch_scripts'])} | {schemas} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[3] / "data/instruments/descriptions",
        help="Path to data/instruments/descriptions",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--summary", action="store_true", help="Emit Markdown summary table")
    parser.add_argument(
        "--fail-on-per-note",
        action="store_true",
        help="Exit non-zero if any per-note cards or shell note dispatch scripts remain",
    )
    args = parser.parse_args(argv)
    census = scan_descriptions(args.root)
    if args.json:
        print(json.dumps(census, indent=2))
    else:
        print(render_markdown(census), end="")
    if args.fail_on_per_note and (
        census["summary"]["total_per_note_cards"] > 0
        or census["summary"]["shell_note_dispatch_scripts"] > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
