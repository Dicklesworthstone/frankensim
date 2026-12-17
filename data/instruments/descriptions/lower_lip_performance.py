#!/usr/bin/env python3
"""Lower a brass lip description (frankensim.lip-description.v1) to frankensim-lip-performance-v1 files.

usage:
  python3 -I lower_lip_performance.py DESCRIPTION.tsv OUTDIR [NOTE,...] [--rate HZ] [--duration S]
      [--expressive-profile steady|tongued|vibrato|lyrical] [--seed N] [--max-events M] [--write-sidecar]
  python3 -I data/instruments/descriptions/lower_lip_performance.py data/instruments/descriptions/horn/description.tsv NEW_DIR hand-F4 --horn-controls

Horn controls apply one unvalved gesture to each side's open and cupped bore at two
receiver angles. The note labels the input gesture. Pitch and speech are outputs.
The breath pack named in these cards is built in. For each open card, use
its paired_file from index.tsv as CUPPED.performance in both commands:
  music_render lip OPEN.performance OPEN.wav --project-bell CUPPED.performance TRACE.tsv
  music_render lip CUPPED.performance CUPPED.wav
The first trace observes one signed modal flow at both effective radii. The
second render lets the cupped load act on the lip. Use --mouthpiece-wav for
an internal pressure diagnostic on each render. Run --impedance
separately once per bore for passive modal impedance (zmm_re, zmm_im). That
scan skips the lip and receiver. Its scalar radiation estimate has no direction.
Changing the equivalent aperture changes the coupled load as well. These cards
alone cannot isolate the acoustic shadow of a three-dimensional hand.

Each `note.<NAME>` row in DESCRIPTION.tsv supplies seven space-separated fields:
  HEAD_KEY PRE_STRESS ATTACK_PA SUSTAIN_PA LIP_AREA_EXPONENT ATTACK_RISE_S ATTACK_HOLD_S
where HEAD_KEY names a `head_*` path row in DESCRIPTION.tsv and LIP_AREA_EXPONENT is `-` when omitted.
Nothing is defaulted silently: a missing required key, missing head file, or unknown note refuses.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

try:
    import brass_phrase as _brass_phrase
except ImportError:  # invoked with python3 -I from another working directory
    _here = str(Path(__file__).resolve().parent)
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import brass_phrase as _brass_phrase

SCHEMA = "frankensim.lip-description.v1"
INDEX_HEADER = "note\thead_key\thead_path\tpre_stress\tattack_pa\tsustain_pa\tfile"
CONSTRICTION_NOISE_MODES = ("steady-oldham", "instantaneous-oldham", "stevens-shadle")
LIP2_TENSION_POLICIES = ("fixed", "matched-ratio", "independent")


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
    if len(fields) not in (7, 8):
        refuse(
            f"{key} needs 7 or 8 fields "
            "(HEAD_KEY PRE_STRESS ATTACK_PA SUSTAIN_PA LIP_AREA_EXPONENT ATTACK_RISE_S ATTACK_HOLD_S [SUSTAIN_RAMP_S]), "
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
    sustain_ramp = fields[7] if len(fields) == 8 else "-"
    if sustain_ramp != "-":
        require_finite_float(sustain_ramp, f"{key} sustain_ramp_s")
    return {
        "head_key": fields[0],
        "pre_stress": fields[1],
        "attack_pa": fields[2],
        "sustain_pa": fields[3],
        "lip_area_exponent": fields[4],
        "attack_rise_s": fields[5],
        "attack_hold_s": fields[6],
        "sustain_ramp_s": sustain_ramp,
    }


def _head_has_record(head_text: str, keyword: str) -> bool:
    for raw in head_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        first = stripped.split(None, 1)[0]
        if first == keyword:
            return True
    return False


def render_performance(
    desc: dict[str, str],
    root: Path,
    note_spec: dict[str, str],
    rate_hz: int,
    duration_s: float,
    *,
    expressive_profile: str = "steady",
    seed: int = 3,
    max_events_per_track: int = 1024,
    constriction_noise_mode: str | None = None,
    lip2_tension_policy: str | None = None,
) -> tuple[str, str]:
    text, head_rel, _ = render_performance_with_sidecar(
        desc,
        root,
        note_spec,
        rate_hz,
        duration_s,
        expressive_profile=expressive_profile,
        seed=seed,
        max_events_per_track=max_events_per_track,
        constriction_noise_mode=constriction_noise_mode,
        lip2_tension_policy=lip2_tension_policy,
    )
    return text, head_rel


def render_performance_with_sidecar(
    desc: dict[str, str],
    root: Path,
    note_spec: dict[str, str],
    rate_hz: int,
    duration_s: float,
    *,
    expressive_profile: str = "steady",
    seed: int = 3,
    max_events_per_track: int = 1024,
    constriction_noise_mode: str | None = None,
    lip2_tension_policy: str | None = None,
) -> tuple[str, str, dict | None]:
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
    note_ramp = note_spec.get("sustain_ramp_s", "-")
    sustain_ramp = note_ramp if note_ramp != "-" else need(desc, "gesture.sustain_ramp_s")
    lip_line = (
        f"lip_area_exponent {note_spec['lip_area_exponent']}\n"
        if note_spec["lip_area_exponent"] != "-"
        else ""
    )
    extra_lines = ""
    if lip2_tension_policy is not None:
        if lip2_tension_policy not in LIP2_TENSION_POLICIES:
            refuse(f"unknown lip2_tension_policy {lip2_tension_policy!r}")
        if lip2_tension_policy != "fixed":
            if not _head_has_record(head_text, "lip_response_mode2"):
                refuse(
                    f"lip_response_mode2_tension {lip2_tension_policy!r} requires a "
                    f"lip_response_mode2 record in {head_rel}"
                )
            extra_lines += f"lip_response_mode2_tension {lip2_tension_policy}\n"
    if constriction_noise_mode is not None:
        if constriction_noise_mode not in CONSTRICTION_NOISE_MODES:
            refuse(f"unknown constriction_noise_mode {constriction_noise_mode!r}")
        if constriction_noise_mode != "steady-oldham":
            if not _head_has_record(head_text, "constriction_noise"):
                refuse(
                    f"constriction_noise_mode {constriction_noise_mode!r} requires a "
                    f"constriction_noise record in {head_rel}"
                )
            extra_lines += f"constriction_noise_mode {constriction_noise_mode}\n"
    if expressive_profile == "steady":
        schedule_block = (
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
        sidecar = None
    else:
        control_rate_f = require_finite_float(control_rate, "gesture.control_rate_hz")
        try:
            compiled = _brass_phrase.compile_single_note_profile(
                profile=expressive_profile,
                head_key=note_spec["head_key"],
                pre_stress=float(note_spec["pre_stress"]),
                attack_pa=float(note_spec["attack_pa"]),
                sustain_pa=float(note_spec["sustain_pa"]),
                attack_rise_s=float(note_spec["attack_rise_s"]),
                duration_s=duration_s,
                control_rate_hz=int(round(control_rate_f)),
                seed=seed,
                max_events_per_track=max_events_per_track,
            )
        except (_brass_phrase.GestureError, ValueError) as exc:
            refuse(str(exc))
        schedule_block = compiled.schedule_text
        sidecar = compiled.sidecar
    text = (
        "frankensim-lip-performance-v1\n"
        f"audio {rate_hz} {samples}\n"
        f"{head_text}"
        f"{lip_line}"
        f"{extra_lines}"
        "schedule\n"
        f"{schedule_block}"
    )
    return text, head_rel, sidecar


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


def _horn_bore(path: Path) -> tuple[list[str], float, float]:
    """Read the specimen's full cone sequence, preserving the source precision."""
    if not path.is_file():
        refuse(f"missing horn bore {path}")
    rows = path.read_text(encoding="utf-8").splitlines()
    if rows[:2] != ["frankensim.brass-bore.v1", "kind\tsegment\tx0_m\tx1_m\tr0_m\tr1_m\tlength_m"]:
        refuse(f"{path}: expected frankensim.brass-bore.v1 stations")
    if not 1 <= len(rows) - 2 <= 512:
        refuse(f"{path}: expected 1..512 bore segments")
    cones = []
    end, radius = 0.0, 0.0
    for i, row in enumerate(rows[2:]):
        fields = row.split("\t")
        if len(fields) != 7 or fields[:2] != ["seg", str(i)]:
            refuse(f"{path}: expected segment {i}")
        a, b, r0, r1, length = (require_finite_float(v, f"{path} segment {i}") for v in fields[2:])
        # Stations are printed to micrometres, lengths carry additional digits.
        if (a != end or b <= a or min(r0, r1, length) <= 0 or abs(b - a - length) > 1e-6
                or (i > 0 and r0 != radius)):
            refuse(f"{path}: inconsistent bore geometry at segment {i}")
        cones.append("cone " + " ".join(fields[4:]))
        end, radius = b, r1
    return cones, end, radius


def _horn_controls(
    desc: dict[str, str], root: Path, note: str, performance: str, rate_hz: int,
) -> dict[str, tuple[str, str]]:
    """Map each control to its performance and the bore/receiver columns for the index."""
    specimen = Path(need(desc, "specimen_dir"))
    receiver = need(desc, "control.receiver").split()
    if len(receiver) != 5 or not all(v.isdecimal() for v in receiver[2:4]):
        refuse("control.receiver needs distance, angle, rings, points and band")
    distance, angle, rings, points, band = (require_finite_float(v, "control.receiver") for v in receiver)
    if not (8000 <= rate_hz <= 192000 and 0 < band <= 0.45 * rate_hz):
        refuse("control.receiver band or audio rate outside the lip renderer limits")
    if not (distance > 0 and 0 < angle < 90 and distance * math.cos(math.radians(angle)) >= 0.05
            and 4 <= rings <= 128 and 32 <= points <= 512 and rings % 4 == points % 4 == 0
            and 2.5 * rings * points <= 16384):
        refuse("control.receiver outside the modal receiver geometry or gas path budget")
    # All five quarter/half/full quadratures share one gas path budget. Off-axis
    # points can have distinct propagation distances even on the same ring.
    header, schedule = performance.split("\nschedule\n", 1)
    common = []
    for line in header.splitlines():
        key = line.split(maxsplit=1)[0] if line.strip() else ""
        if key in ("cone", "cylinder", "bessel", "bore_source", "microphone"):
            continue
        if key == "lip_source":
            line = line.removesuffix(" with cupped hand-in-bell")
        elif key == "modes":
            line = "modes 3 1"  # The larger open bell's retained basis for both apertures.
        elif key == "observer_gas":
            line = "observer_gas stokes-kirchhoff 16384 4000000 500000000"
        common.append(line)
    cards = {}
    bb_length = None
    for side in ("bb", "f"):
        open_path = specimen / need(desc, f"control.bore.{side}.open")
        cupped_path = specimen / need(desc, f"control.bore.{side}.cupped")
        open_cones, length, radius = _horn_bore(root / open_path)
        cupped_cones, cupped_length, cupped_radius = _horn_bore(root / cupped_path)
        if cupped_length != length or cupped_radius >= radius:
            refuse(f"{side}: cupped bore must keep the open length and narrow the exit")
        if bb_length is None:
            bb_length = length
        elif length <= bb_length:
            refuse("the F side must be longer than the B-flat side")
        for state, path, cones in (("open", open_path, open_cones), ("cupped", cupped_path, cupped_cones)):
            source = f"bore_source {path} {side} {state} authored-estimate comparison"
            if state == "cupped":
                source += ", equivalent area fitted to Dell et al. (ISMA 2010), no 3D hand scattering"
            for view, degrees in (("axis", 0.0), ("off-axis", angle)):
                theta = math.radians(degrees)
                x, z = distance * math.sin(theta), distance * math.cos(theta)
                mic = f"microphone {x} 0 {z} {' '.join(receiver[2:])}"
                card = "\n".join(common + cones + [source, mic, "schedule", schedule])
                other = "open" if state == "cupped" else "cupped"
                paired = output_filename(desc, f"{note}-{side}-{other}-{view}")
                cards[f"{note}-{side}-{state}-{view}"] = card, f"\t{path}\t{degrees}\t{paired}"
    return cards


def lower_lip_description(
    desc_path: Path,
    out_dir: Path,
    wanted: list[str] | None = None,
    root: Path | None = None,
    rate_override: int | None = None,
    duration_override: float | None = None,
    *,
    expressive_profile: str = "steady",
    seed: int = 3,
    max_events_per_track: int = 1024,
    write_sidecar: bool = False,
    horn_controls: bool = False,
    constriction_noise_mode: str | None = None,
    lip2_tension_policy: str | None = None,
) -> list[tuple[str, str]]:
    repo_root = root if root is not None else Path.cwd()
    desc, note_order = read_description(desc_path)
    if not note_order:
        refuse(f"{desc_path}: no note.<NAME> rows to lower")
    rate_key = "control.rate_hz" if horn_controls else "audio.rate_hz"
    rate_hz = rate_override if rate_override is not None else int(need(desc, rate_key))
    if horn_controls and rate_override is not None:
        # The pressure band is not the highest frequency of the radiation load.
        # Its reflection line must cover the full clock up to Nyquist.
        open_rate = int(need(desc, "control.rate_hz"))
        if rate_hz > open_rate:
            refuse(f"--horn-controls needs at most {open_rate} Hz for the open bell")
    duration_s = duration_override if duration_override is not None else float(need(desc, "audio.duration_s"))
    if wanted is None:
        selected = note_order
    else:
        known = set(note_order)
        for name in wanted:
            if name not in known:
                refuse(f"unknown note {name!r}; declared notes: {', '.join(note_order)}")
        selected = wanted
    if horn_controls and len(selected) != 1:
        refuse("--horn-controls needs exactly one unvalved input gesture, e.g. hand-F4")
    written: list[tuple[str, str]] = []
    seen_files: set[str] = set()
    if horn_controls:
        index = [
            "note\tlip_template_key\tlip_template_path\tpre_stress\tattack_pa\tsustain_pa\tfile"
            "\tbore_path\treceiver_deg\tpaired_file"
        ]
    else:
        index = [INDEX_HEADER]
        out_dir.mkdir(parents=True, exist_ok=True)
    for note in selected:
        spec = parse_note_row(f"note.{note}", need(desc, f"note.{note}"))
        if horn_controls and spec["head_key"] != "head_bb_hand_open":
            refuse("--horn-controls needs an unvalved horn gesture")
        perf_text, head_rel, sidecar = render_performance_with_sidecar(
            desc,
            repo_root,
            spec,
            rate_hz,
            duration_s,
            expressive_profile=expressive_profile,
            seed=seed,
            max_events_per_track=max_events_per_track,
            constriction_noise_mode=constriction_noise_mode,
            lip2_tension_policy=lip2_tension_policy,
        )
        if horn_controls:
            if out_dir.exists():
                refuse("--horn-controls requires a new output directory")
            cards = _horn_controls(desc, repo_root, note, perf_text, rate_hz)
        else:
            cards = {note: (perf_text, "")}
        filenames = {name: output_filename(desc, name) for name in cards}
        if horn_controls:
            if len(set(filenames.values())) != len(cards):
                refuse("output.file_pattern must distinguish all horn controls")
            out_dir.mkdir(parents=True)
        for name, (card, extra) in cards.items():
            fname = filenames[name]
            if fname in seen_files:
                refuse(f"note {name!r} lowers to {fname!r}, which another note already wrote")
            seen_files.add(fname)
            with (out_dir / fname).open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(card)
            if write_sidecar and sidecar is not None:
                with (out_dir / f"{fname}.gesture.json").open("w", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
            written.append((fname, card))
            index.append(
                f"{name}\t{spec['head_key']}\t{head_rel}\t{spec['pre_stress']}\t"
                f"{spec['attack_pa']}\t{spec['sustain_pa']}\t{fname}{extra}"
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
    ap.add_argument(
        "--horn-controls", action="store_true",
        help="one unvalved gesture on both horn sides, open and cupped, on and off axis (new output directory)",
    )
    ap.add_argument(
        "--expressive-profile",
        choices=_brass_phrase.EXPRESSIVE_PROFILES,
        default="steady",
        help="physical player envelope profile (default: steady, byte-identical legacy ramps)",
    )
    ap.add_argument("--seed", type=int, default=3, help="deterministic seed for expressive micro-drift")
    ap.add_argument(
        "--max-events",
        type=int,
        default=1024,
        help="maximum piecewise-linear events per gesture track (<= 16384)",
    )
    ap.add_argument(
        "--write-sidecar",
        action="store_true",
        help="write .gesture.json sidecar with breath/plunger/decimation stats",
    )
    ap.add_argument(
        "--constriction-noise-mode",
        choices=CONSTRICTION_NOISE_MODES,
        default=None,
        help="opt-in constriction_noise_mode record (omitted when default steady-oldham)",
    )
    ap.add_argument(
        "--lip2-tension-policy",
        choices=LIP2_TENSION_POLICIES,
        default=None,
        help="opt-in lip_response_mode2_tension record (omitted when default fixed)",
    )
    args = ap.parse_args(argv)
    wanted = [tok for tok in args.notes.replace(",", " ").split() if tok] if args.notes else None
    written = lower_lip_description(
        args.description,
        args.out_dir,
        wanted=wanted,
        rate_override=args.rate,
        duration_override=args.duration,
        expressive_profile=args.expressive_profile,
        seed=args.seed,
        max_events_per_track=args.max_events,
        write_sidecar=args.write_sidecar,
        horn_controls=args.horn_controls,
        constriction_noise_mode=args.constriction_noise_mode,
        lip2_tension_policy=args.lip2_tension_policy,
    )
    print(f"wrote {len(written)} performances to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
