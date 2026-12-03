#!/usr/bin/env python3
"""Lower a brass lip description (frankensim.lip-description.v1) to frankensim-lip-performance-v1 files.

usage:
  python3 -I lower_lip_performance.py DESCRIPTION.tsv OUTDIR [NOTE,...] [--rate HZ] [--duration S]

Each `note.<NAME>` row in DESCRIPTION.tsv supplies seven space-separated fields:
  HEAD_KEY PRE_STRESS ATTACK_PA SUSTAIN_PA LIP_AREA_EXPONENT ATTACK_RISE_S ATTACK_HOLD_S
where HEAD_KEY names a `head_*` path row in DESCRIPTION.tsv and LIP_AREA_EXPONENT is `-` when omitted.
Nothing is defaulted silently: a missing required key, missing head file, or unknown note refuses.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

SCHEMA = "frankensim.lip-description.v1"
INDEX_HEADER = "note\thead_key\thead_path\tpre_stress\tattack_pa\tsustain_pa\tfile"


def refuse(what: str) -> None:
    sys.exit(f"REFUSED: {what}")


def read_description(path: Path) -> tuple[dict[str, str], list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    if not rows or rows[0] != [SCHEMA]:
        refuse(f"{path}: first line must be {SCHEMA}")
    keys: dict[str, str] = {}
    note_order: list[str] = []
    for row in rows[2:]:
        if not row:
            continue
        k, v = row[0], row[1] if len(row) > 1 else ""
        keys[k] = v
        if k.startswith("note."):
            name = k[len("note.") :]
            if name not in note_order:
                note_order.append(name)
    return keys, note_order


def need(desc: dict[str, str], key: str) -> str:
    value = desc.get(key)
    if value is None or value == "":
        refuse(f"description is missing {key}")
    if value == "UNKNOWN":
        refuse(f"description key {key} is UNKNOWN and cannot be lowered")
    return value


def require_finite_float(token: str, what: str) -> float:
    try:
        value = float(token)
    except ValueError:
        refuse(f"{what} is not a number: {token!r}")
    if not math.isfinite(value):
        refuse(f"{what} is not finite: {token!r}")
    return value


def parse_note_row(key: str, raw: str) -> dict[str, str]:
    fields = raw.split()
    if len(fields) != 7:
        refuse(
            f"{key} needs 7 fields "
            "(HEAD_KEY PRE_STRESS ATTACK_PA SUSTAIN_PA LIP_AREA_EXPONENT ATTACK_RISE_S ATTACK_HOLD_S), "
            f"got {len(fields)}"
        )
    if fields[0] in ("", "-", "UNKNOWN"):
        refuse(f"{key} head key is invalid: {fields[0]!r}")
    for idx, label in (
        (1, "pre_stress"),
        (2, "attack_pa"),
        (3, "sustain_pa"),
        (5, "attack_rise_s"),
        (6, "attack_hold_s"),
    ):
        require_finite_float(fields[idx], f"{key} {label}")
    if fields[4] != "-":
        require_finite_float(fields[4], f"{key} lip_area_exponent")
    return {
        "head_key": fields[0],
        "pre_stress": fields[1],
        "attack_pa": fields[2],
        "sustain_pa": fields[3],
        "lip_area_exponent": fields[4],
        "attack_rise_s": fields[5],
        "attack_hold_s": fields[6],
    }


def render_performance(
    desc: dict[str, str],
    root: Path,
    note_spec: dict[str, str],
    rate_hz: int,
    duration_s: float,
) -> tuple[str, str]:
    head_rel = need(desc, note_spec["head_key"])
    head_path = root / head_rel
    if not head_path.is_file():
        refuse(f"missing head file {head_rel} referenced by {note_spec['head_key']}")
    head_text = head_path.read_text(encoding="utf-8")
    if head_text and not head_text.endswith("\n"):
        head_text += "\n"
    if rate_hz <= 0:
        refuse(f"audio.rate_hz must be positive, got {rate_hz}")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        refuse(f"audio.duration_s must be finite and positive, got {duration_s}")
    samples = round(rate_hz * duration_s)
    if samples <= 0:
        refuse(f"audio sample count must be positive, got {samples}")
    control_rate = need(desc, "gesture.control_rate_hz")
    sustain_ramp = need(desc, "gesture.sustain_ramp_s")
    lip_line = (
        f"lip_area_exponent {note_spec['lip_area_exponent']}\n"
        if note_spec["lip_area_exponent"] != "-"
        else ""
    )
    text = (
        "frankensim-lip-performance-v1\n"
        f"audio {rate_hz} {samples}\n"
        f"{head_text}"
        f"{lip_line}"
        "schedule\n"
        "frankensim-gesture-schedule-v1\n"
        f"control_rate_hz\t{control_rate}\n"
        "tracks\t2\n"
        "track\tblow\tblowing-pressure\n"
        "initial\tpressure-pa\t0e0\n"
        "events\t2\n"
        f"event\t0e0\t{note_spec['attack_rise_s']}\tpressure-pa\t{note_spec['attack_pa']}\n"
        f"event\t{note_spec['attack_hold_s']}\t{sustain_ramp}\tpressure-pa\t{note_spec['sustain_pa']}\n"
        "track\tlip\tpre-stress\n"
        f"initial\tmultiplier\t{note_spec['pre_stress']}\n"
        "events\t0\n"
    )
    return text, head_rel


def output_filename(desc: dict[str, str], note: str) -> str:
    pattern = desc.get("output.file_pattern")
    if pattern is not None and pattern != "-":
        if pattern in ("", "UNKNOWN"):
            refuse(f"output.file_pattern is invalid: {pattern!r}")
        try:
            name = pattern.format(
                prefix=desc.get("output.prefix", ""),
                level=desc.get("player.level", ""),
                note=note,
            )
        except (KeyError, ValueError, IndexError) as exc:
            refuse(f"output.file_pattern {pattern!r} failed to format: {exc}")
    else:
        prefix = need(desc, "output.prefix")
        level = need(desc, "player.level")
        name = f"{prefix}.{level}.{note}.performance"
    if not name or "/" in name or "\\" in name or name in (".", "..") or Path(name).name != name:
        refuse(f"output filename must be a plain file name, got {name!r}")
    return name


def lower_lip_description(
    desc_path: Path,
    out_dir: Path,
    wanted: list[str] | None = None,
    root: Path | None = None,
    rate_override: int | None = None,
    duration_override: float | None = None,
) -> list[tuple[str, str]]:
    repo_root = root if root is not None else Path.cwd()
    desc, note_order = read_description(desc_path)
    if not note_order:
        refuse(f"{desc_path}: no note.<NAME> rows to lower")
    rate_hz = rate_override if rate_override is not None else int(need(desc, "audio.rate_hz"))
    duration_s = duration_override if duration_override is not None else float(need(desc, "audio.duration_s"))
    if wanted is None:
        selected = note_order
    else:
        known = set(note_order)
        for name in wanted:
            if name not in known:
                refuse(f"unknown note {name!r}; declared notes: {', '.join(note_order)}")
        selected = wanted
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[tuple[str, str]] = []
    seen_files: set[str] = set()
    index = [INDEX_HEADER]
    for note in selected:
        spec = parse_note_row(f"note.{note}", need(desc, f"note.{note}"))
        perf_text, head_rel = render_performance(desc, repo_root, spec, rate_hz, duration_s)
        fname = output_filename(desc, note)
        if fname in seen_files:
            refuse(f"note {note!r} lowers to {fname!r}, which another note already wrote")
        seen_files.add(fname)
        with (out_dir / fname).open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(perf_text)
        written.append((fname, perf_text))
        index.append(
            f"{note}\t{spec['head_key']}\t{head_rel}\t{spec['pre_stress']}\t"
            f"{spec['attack_pa']}\t{spec['sustain_pa']}\t{fname}"
        )
    with (out_dir / "index.tsv").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(index) + "\n")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("description", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("notes", nargs="?", default=None, help="comma- or space-separated note names")
    ap.add_argument("--rate", type=int, default=None, help="override audio.rate_hz")
    ap.add_argument("--duration", type=float, default=None, help="override audio.duration_s")
    args = ap.parse_args(argv)
    wanted = [tok for tok in args.notes.replace(",", " ").split() if tok] if args.notes else None
    written = lower_lip_description(
        args.description,
        args.out_dir,
        wanted=wanted,
        rate_override=args.rate,
        duration_override=args.duration,
    )
    print(f"wrote {len(written)} performances to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
