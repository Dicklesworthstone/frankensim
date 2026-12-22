#!/usr/bin/env python3
"""Committed instrument grade ledger and held-out note split manager.

Implements bead frankensim-rc-1109-root-3gc12.12.4:
- Schema `frankensim.instrument-grade-ledger.v1` (JSONL, one row per graded render).
- Retain frozen assignments and report shortfalls against the 25% target. A split
  label alone cannot establish that the performance was unseen during selection.
- Full variant audit: records kept, superseded, and dropped variants with scores.
- Pure standard-library Python so it can be imported by both the grader (`decompose.py`)
  and the site builder (`apps/instrument-explorer/tools/build.py`) without third-party
  dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LEDGER_SCHEMA = "frankensim.instrument-grade-ledger.v1"
SPLITS_SCHEMA = "frankensim.instrument-held-out-splits.v1"
MIN_HELD_OUT_FRACTION = 0.25

SPLITS_PATH = Path(__file__).resolve().parents[4] / "data" / "instruments" / "held-out-notes.json"

NOTE_RE = re.compile(r"^([A-G])([#b]?)(-?\d)")

BADGE_LABEL = {
    "none": "No render yet",
    "listening": "Rendered; no recording to grade against",
    "ungraded": "Rendered, not graded",
    "close": "Inside the real spread",
    "mixed": "Partly inside the real spread",
    "off": "Outside the real spread",
}


def note_sort_key(note_id: str) -> tuple[int, str]:
    """Sort key ordering musical note names low-to-high by MIDI pitch, then lex."""
    m = NOTE_RE.match(note_id or "")
    if not m:
        return (999, note_id or "")
    semi = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1)]
    acc = {"#": 1, "b": -1, "": 0}[m.group(2)]
    return (int(m.group(3)) * 12 + semi + acc, note_id)


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def measure_inside(gap: float | None, ruler_values: list[float] | None) -> bool | None:
    """Exact grader rule: inside iff finite gap <= max(ruler_values)."""
    if gap is None or not ruler_values:
        return None
    return bool(gap <= max(ruler_values))


def compute_tally(measures: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute loose and strict inside/outside/no_ruler counts from measure rows."""
    measured = [
        m
        for m in measures
        if m.get("gap") is not None and not m.get("not_applicable")
    ]

    def bucket(key: str) -> dict[str, int]:
        return {
            "inside": sum(1 for m in measured if m.get(key) is True),
            "outside": sum(1 for m in measured if m.get(key) is False),
            "no_ruler": sum(1 for m in measured if m.get(key) is None),
        }

    return {
        "measures": len(measured),
        "loose": bucket("inside_loose"),
        "strict": bucket("inside_strict"),
    }


def badge_from_counts(
    graded: int,
    loose_inside: int,
    loose_outside: int,
    strict_inside: int,
    strict_outside: int,
    strict_missing: int = 0,
) -> str:
    """Canonical Instrument Explorer badge law computed strictly from tallies."""
    if graded <= 0 or (loose_inside + loose_outside) == 0:
        return "ungraded"

    def level(inside: int, outside: int) -> str:
        if outside == 0:
            return "close"
        return "mixed" if inside / (inside + outside) >= 0.5 else "off"

    levels = [level(loose_inside, loose_outside)]
    if strict_inside + strict_outside > 0:
        levels.append(level(strict_inside, strict_outside))
    order = ("off", "mixed", "close")
    badge = min(levels, key=order.index)
    if badge == "close" and (not strict_inside or strict_missing):
        return "ungraded"
    return badge


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pair_audio(pair, directory, *, archived=False):
    """Check the listening WAVs at point of use. An older pair may have no pinned clips."""
    audio = pair.get("audio") or {}
    # Explorer mirrors only pair.json for historical grades. Preserve the
    # recorded digests there. If any audio was copied, check the entire pair.
    metadata_only = archived and not any((directory / name).exists() for name in ("ours.wav", "real.wav"))
    for side in ("ours", "real"):
        expected = audio.get(side + "_sha256")
        if expected is not None:
            name = audio.get(side)
            if (name != side + ".wav" or not re.fullmatch("[0-9a-f]{64}", str(expected))
                    or (not metadata_only and sha256_file(directory / name) != expected)):
                raise ValueError(f"{directory}: {side} listening WAV differs from the graded clip")


def bar_inputs(record):
    """The exact lowered card and the inputs consumed by this strike. No directory lookup."""
    inputs = record.get("inputs_blake3")
    required = {"card", "wood_density", "wood_youngs_longitudinal", "wood_ratios",
                "gas", "mallet_contact", "mallet_properties"}
    if record.get("loss") == "declared scenario from the card":
        required.add("loss")
    elif record.get("loss") != "none (lossless diagnostic)":
        raise ValueError("unknown bar loss source")
    if not isinstance(inputs, dict) or set(inputs) not in (required, required | {"description", "configuration"}):
        raise ValueError("incomplete or unexpected bar inputs")
    for digest in (*inputs.values(), record.get("renderer_blake3")):
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid bar input or executable digest")
    cards = {role: "blake3:" + digest for role, digest in inputs.items()}
    return cards.pop("description", "unrecorded"), cards


def recorded_binary(ours, *, family=None, note=None):
    """Keep an explicit producer record separate from the caller's recipe or commit."""
    record = ours.get("render_record")
    if record is None:
        return None
    if (not isinstance(record, dict) or not ours.get("raw_wav_sha256")
            or record.get("raw_wav_sha256") != ours["raw_wav_sha256"]
            or not re.fullmatch("[0-9a-f]{64}", str(record.get("receipt_sha256")))):
        raise ValueError("render record does not match the raw WAV identity")
    renderer = record.get("renderer_sha256")
    if "renderer_blake3" in record or "inputs_blake3" in record:
        bar_inputs(record)
        obs = ours.get("observation", ours)
        receiver, build = record.get("receiver_m"), record.get("build")
        if (record.get("producer") != "bar-strike" or renderer is not None
                or not isinstance(build, dict) or set(build) != {"debug_assertions", "fs_instruments", "arch", "os"}
                or type(build["debug_assertions"]) is not bool
                or not all(isinstance(build.get(k), str) and build[k] for k in ("fs_instruments", "arch", "os"))
                or record.get("observer") not in ("modal", "broadband")
                or record.get("channels") != 1 or record.get("encoding") not in ("pcm16", "float32")
                or any(type(record.get(k)) is not int or record[k] < 1 for k in ("frames", "sample_rate_hz"))
                or not isinstance(receiver, list) or len(receiver) != 3 or any(finite_float(x) is None for x in receiver)
                or any((finite_float(record.get(k)) or 0) <= 0
                       for k in ("full_scale_pa", "mallet_mass_kg", "mallet_speed_m_s"))
                or finite_float(record.get("strike_x_m")) is None
                or not isinstance(obs, dict) or obs.get("input_channel", 0) != 0
                or obs.get("sample_rate", record["sample_rate_hz"]) != record["sample_rate_hz"]
                or obs.get("full_scale_pa", record["full_scale_pa"]) != record["full_scale_pa"]):
            raise ValueError("bar render conflicts with the executable, build or pressure observation")
        return "blake3:" + record["renderer_blake3"]
    if record.get("producer") == "grand_piano":
        observation = ours.get("observation", ours)
        pitch = note_sort_key(note)[0] if note else 999
        if (family not in (None, "piano") or (pitch != 999 and pitch + 12 != record.get("note_midi"))
                or not isinstance(observation, dict) or observation.get("input_channel") != 0
                or observation.get("sample_rate", 48000) != 48000 or record.get("full_scale_pa") != 2
                or record.get("microphone_m") != [0.2, 0.8, 1.0]
                or observation.get("full_scale_pa", record.get("full_scale_pa")) != record.get("full_scale_pa")):
            raise ValueError("piano render conflicts with the graded note or receiver")
        repeats = record.get("repeats")
        if (not renderer or not re.fullmatch("[0-9a-f]{64}", str(record.get("performance_sha256")))
                or (record.get("variant"), record.get("source_band_hz")) not in (("control", 2400), ("candidate", 8000))
                or (finite_float(record.get("hammer_velocity_m_s")) or 0) <= 0
                or not isinstance(repeats, list) or not repeats or any(type(n) is not int or n < 1 for n in repeats)
                or len(set(repeats)) != len(repeats)
                or record.get("channels") != 2 or record.get("sample_rate_hz") != 48000
                or record.get("bits") != 32 or record.get("format_tag") != 3):
            raise ValueError("invalid matched piano render identity")
    if renderer is not None:
        if record.get("producer") not in ("percussion", "grand_piano") or not re.fullmatch("[0-9a-f]{64}", str(renderer)):
            raise ValueError("invalid renderer identity")
        return f"sha256:{renderer}"
    return "unrecorded"


def hash_family_inputs(repo_root: Path, family: str) -> tuple[str, dict[str, str]]:
    """Compute deterministic SHA-256 of family description directory and card files."""
    desc_dir = repo_root / "data" / "instruments" / "descriptions" / family
    card_hashes: dict[str, str] = {}
    dir_hasher = hashlib.sha256()
    if desc_dir.is_dir():
        files = sorted(p for p in desc_dir.rglob("*") if p.is_file())
        for path in files:
            rel = path.relative_to(repo_root).as_posix()
            digest = sha256_file(path)
            dir_hasher.update(rel.encode("utf-8"))
            dir_hasher.update(b"\0")
            dir_hasher.update(digest.encode("ascii"))
            dir_hasher.update(b"\n")
            if path.suffix in (".tsv", ".json", ".head", ".fsim", ".card", ".toml"):
                card_hashes[rel] = digest
        desc_hash = dir_hasher.hexdigest()
    else:
        desc_hash = hashlib.sha256(f"absent:{family}".encode("utf-8")).hexdigest()

    # Include shared provenance table hash when present.
    prov_table = repo_root / "data" / "instruments" / "provenance-table.json"
    if prov_table.is_file():
        card_hashes["data/instruments/provenance-table.json"] = sha256_file(prov_table)
    return desc_hash, card_hashes


def infer_grader_version(pair_json: dict[str, Any]) -> str:
    dec = pair_json.get("decompose") or {}
    dver = str(dec.get("version") or "decompose-unknown").strip()
    gver = str(dec.get("grader") or "instrgrade-unknown").strip()
    return f"{dver}/{gver}"


def normalize_measures(raw_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract canonical numeric measure & ruler fields and recompute verdicts."""
    out: list[dict[str, Any]] = []
    for m in raw_metrics:
        mid = str(m.get("id") or "").strip()
        if not mid:
            continue
        not_app = m.get("not_applicable")
        gap = None if not_app else finite_float(m.get("gap"))
        loose = [
            v
            for e in (m.get("ruler") or [])
            if (v := finite_float(e.get("value") if isinstance(e, dict) else e)) is not None
        ]
        raw_strict = m.get("ruler_strict")
        strict = (
            None
            if raw_strict is None
            else [
                v
                for e in raw_strict
                if (v := finite_float(e.get("value") if isinstance(e, dict) else e)) is not None
            ]
        )
        ruler_max = max(loose) if loose else None
        ruler_strict_max = max(strict) if strict else None
        in_loose = None if not_app else measure_inside(gap, loose)
        in_strict = (
            None if (not_app or strict is None) else measure_inside(gap, strict)
        )
        entry: dict[str, Any] = {
            "id": mid,
            "unit": str(m.get("gap_unit") or m.get("unit") or ""),
            "gap": gap,
            "ruler_values": loose,
            "ruler_strict_values": strict if strict is not None else [],
            "ruler_max": ruler_max,
            "ruler_strict_max": ruler_strict_max,
            "inside_loose": in_loose,
            "inside_strict": in_strict,
        }
        if not_app:
            entry["not_applicable"] = str(not_app)
        out.append(entry)
    return out


def ledger_row_from_pair(
    family: str,
    note_id: str,
    pair_json: dict[str, Any],
    *,
    split: str,
    variant_status: str,
    variant_id: str,
    graded_utc: str,
    description_hash: str = "unrecorded",
    card_hashes: dict[str, str] | None = None,
    binary_id: str | None = None,
) -> dict[str, Any]:
    """Build one canonical `frankensim.instrument-grade-ledger.v1` row from a `pair.json`."""
    if split not in ("tuned", "held_out"):
        raise ValueError(f"invalid split {split!r}")
    if variant_status not in ("kept", "superseded", "dropped"):
        raise ValueError(f"invalid variant_status {variant_status!r}")
    ours = pair_json.get("ours") or {}
    real = pair_json.get("real") or {}
    audio = pair_json.get("audio") or {}
    recorded = recorded_binary(ours, family=family, note=pair_json.get("note") or note_id)
    if recorded and binary_id and recorded != binary_id:
        raise ValueError("binary_id conflicts with the render record")
    if recorded and recorded.startswith("blake3:"):
        description, cards = bar_inputs(ours["render_record"])
        if description_hash not in ("unrecorded", description) or card_hashes not in (None, cards):
            raise ValueError("bar inputs conflict with the render record")
        description_hash, card_hashes = description, cards
    # Preserve the observation and transforms of this candidate. Older pairs
    # cannot supply these from the current card or an instrument name.
    observation = {}
    if ours.get("raw_wav_sha256"):
        observation = {k: ours[k] for k in ("observer", "sample_rate", "input_channel", "full_scale_pa") if k in ours}
        if pair_json.get("alignment"):
            observation["alignment"] = pair_json["alignment"]
        if "gain_db" in audio:
            observation["listening_gain_db"] = audio["gain_db"]
    if chain := pair_json.get("chain"):
        observation["chain_id"] = chain["chain_id"]
        observation["chain"] = {k: chain[k] for k in (
            "version", "floor_source", "ambient_sha256", "gap_sources", "flags", "low_cutoff_flagged_bands_hz",
            "bits", "fs_hz", "level_match_db", "floor_samples", "floor_capacity_samples") if k in chain}
    commit = str(ours.get("git_sha") or "unknown").strip() or "unknown"
    measures = normalize_measures(pair_json.get("metrics") or [])
    tally = compute_tally(measures)
    return {
        "schema": LEDGER_SCHEMA,
        "row_id": f"{family}/{note_id}/{variant_id}",
        "family": family,
        "note_id": note_id,
        "note": str(pair_json.get("note") or note_id),
        "dynamic": pair_json.get("dynamic"),
        "split": split,
        "variant_status": variant_status,
        "variant_id": variant_id,
        "graded_utc": graded_utc,
        "rendered_utc": ours.get("rendered_utc"),
        "commit": commit,
        "description_hash": description_hash,
        # Only an explicit render-time record can identify the executable and inputs.
        "card_hashes": card_hashes or {},
        "binary_id": recorded or binary_id or "unrecorded",
        **({"render_record": ours["render_record"]} if recorded else {}),
        **({"observation": observation} if observation else {}),
        **({"raw_wav_sha256": ours["raw_wav_sha256"]} if ours.get("raw_wav_sha256") else {}),
        **({"listening_wav_sha256": audio["ours_sha256"]} if audio.get("ours_sha256") else {}),
        **({"excerpt_sha256": audio["real_sha256"]} if audio.get("real_sha256") else {}),
        "grader_version": infer_grader_version(pair_json),
        "reference_id": real.get("reference_id"),
        **{k: real[k] for k in ("segment_s", "analysis_segment_s", "source_sha256", "reference_wav_sha256", "take_id")
           if real.get(k) is not None},
        **({"condition": real["condition"]} if real.get("condition") else {}),
        "measures": measures,
        "tally": tally,
    }


def select_held_out_notes(note_ids: list[str]) -> tuple[list[str], list[str]]:
    """Select prospective notes only, before any of their grades are available."""
    unique_sorted = sorted(set(note_ids), key=note_sort_key)
    n = len(unique_sorted)
    if n <= 1:
        return unique_sorted, []
    k = max(1, math.ceil(n * MIN_HELD_OUT_FRACTION))
    # Stratified evenly across [0, n - 1] so low, middle, and high range are covered.
    picked_indices: set[int] = set()
    for j in range(k):
        idx = int(math.floor((j + 0.5) * n / k))
        idx = max(0, min(n - 1, idx))
        while idx in picked_indices and idx + 1 < n:
            idx += 1
        while idx in picked_indices and idx > 0:
            idx -= 1
        picked_indices.add(idx)
    held_out = [unique_sorted[i] for i in sorted(picked_indices)]
    tuned = [unique_sorted[i] for i in range(n) if i not in picked_indices]
    return tuned, held_out


def extend_frozen_split(note_ids, prior):
    """A new graded ID without a prior assignment is development data."""
    current = set(note_ids)
    tuned = set(prior.get("tuned", []))
    held = set(prior.get("held_out", []))
    future = set(prior.get("predeclared_future_held_out", []))
    if tuned & (held | future) or held & future or len(current) != len(note_ids):
        raise ValueError("conflicting or duplicate frozen note assignments")
    if (tuned | held) - current:
        raise ValueError("incomplete mirror would lose frozen assignments")
    # A selection can be documented before its first exported ledger row.
    held |= (current & future).difference(prior.get("development_history", ()))
    return (sorted(current - held, key=note_sort_key), sorted(held, key=note_sort_key),
            sorted(future - current, key=note_sort_key))


def open_set_aside(family, note, wav, reason=None, *, splits_path=SPLITS_PATH):
    """Refuse to compare a render with a note that is set aside, unless a reason is given; then record it.

    The grade of such a note says something about an instrument only while no tuning has seen it.
    """
    entry = json.loads(Path(splits_path).read_text(encoding="utf-8"))["families"].get(family, {})
    pitch = note_sort_key(note)[0]  # A#5 is Bb5
    if pitch not in {note_sort_key(n)[0] for n in entry.get("predeclared_future_held_out", ())}:
        return
    if not (isinstance(reason, str) and reason.strip()):
        raise ValueError(f"IRPGRADE_SET_ASIDE: {family} {note} is set aside until the instrument is finished, so tuning "
                         "must not see its grade. Tune on another note, or give open_set_aside a reason for a final grading.")
    row = dict(opened_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), family=family, note=note,
               render_sha256=sha256_file(Path(wav)), reason=reason.strip())
    with Path(splits_path).with_name("set-aside-gradings.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(row, separators=(",", ":")) + "\n")


def shared_references(rows, splits=None):
    """Find holdouts linked to development through any recording or variant of a note."""
    development = {(family, note) for family, entry in (splits or {}).items()
                   for field in ("tuned", "development_history") for note in entry.get(field, ())}
    # A later mirror may have only a replacement recording. Keep the frozen
    # note's earlier exposure and propagate it to aliases of the new take.
    prior_shared = {(family, note) for family, entry in (splits or {}).items()
                    for note in entry.get("shared_reference_notes", ())}
    development.update(prior_shared)
    shared = set()
    by_note = defaultdict(set)
    by_recording = defaultdict(set)

    for row in rows:
        identity = (row["family"], row["note_id"])
        if row["split"] == "tuned":
            development.add(identity)
        elif identity in prior_shared:
            shared.add(identity)
        # The listening excerpt can end before the decay used by the grader.
        span = row.get("analysis_segment_s", row.get("segment_s"))
        if not (isinstance(span, (tuple, list)) and len(span) == 2
                and all(finite_float(t) is not None for t in span) and span[0] < span[1]):
            span = None
        # Only bounds in the same source clock can establish disjoint excerpts.
        # The entire excerpt can itself be imported later as a source file.
        for field in ("excerpt_sha256", "source_sha256", "reference_wav_sha256", "reference_id", "take_id"):
            if not row.get(field):
                continue
            key = ("sha256" if field.endswith("_sha256") else field, row[field])
            interval = tuple(span) if span and field in ("source_sha256", "reference_wav_sha256", "reference_id") else None
            by_note[identity].add((key, interval))
            if row["split"] == "held_out":
                by_recording[key].add((identity, interval))

    # A frozen label stays fixed, but exposure through it still reaches aliases
    # of its other takes, including superseded and dropped candidates.
    pending = list(development)
    while pending:
        source = pending.pop()
        for key, a in by_note[source]:
            for other, b in by_recording.get(key, ()):
                if source == other or other in shared:
                    continue
                if a and b and max(a[0], b[0]) >= min(a[1], b[1]):
                    continue
                if other not in development:
                    pending.append(other)
                shared.add(other)
    return shared


def exclude_exposed_additions(rows, prior):
    """Keep historical labels. A newly arriving alias and all its variants stay in development."""
    frozen = {(family, note) for family, entry in prior.items() for note in entry.get("held_out", [])}
    shared = shared_references(rows, prior)
    exposed = shared - frozen
    for row in rows:
        if (row["family"], row["note_id"]) in exposed:
            row["split"] = "tuned"
    return shared & frozen


def reference_notes_for_family(refs_doc: dict[str, Any], family: str) -> list[str]:
    """Collect sorted distinct VALID screened reference note names for a family."""
    notes: set[str] = set()
    for f in refs_doc.get("files") or []:
        clip_lists = [f.get("clips") or []] + [
            m.get("clips") or [] for m in (f.get("members") or [])
        ]
        for clips in clip_lists:
            for c in clips:
                if c.get("status") == "VALID" and c.get("family") == family and c.get("note"):
                    notes.add(str(c["note"]))
    return sorted(notes, key=note_sort_key)


def stamp_utc(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def export_from_mirror(
    repo_root: Path,
    mirror: Path,
    out_ledger: Path,
    out_splits: Path,
    frozen_splits: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Export all graded current + superseded pairs from `mirror` into committed JSONL + splits."""
    refs_path = repo_root / "data" / "instruments" / "references-screened.json"
    refs_doc = json.loads(refs_path.read_text()) if refs_path.is_file() else {}
    prior_path = frozen_splits or (out_splits if out_splits.exists() else refs_path.with_name("held-out-notes.json"))
    prior = {}
    if frozen_splits is not None or prior_path.exists():
        document = json.loads(prior_path.read_text())
        if document.get("schema") != SPLITS_SCHEMA:
            raise ValueError(f"invalid frozen split file {prior_path}")
        prior = document["families"]

    # Discover all (family, note_id, pair_dir) pairs with real graded renders.
    discovered: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    adir = mirror / "analysis"
    if adir.is_dir():
        for fam_dir in sorted(p for p in adir.iterdir() if p.is_dir()):
            for nd in sorted(
                p for p in fam_dir.iterdir() if p.is_dir() and (p / "pair.json").is_file()
            ):
                pj = json.loads((nd / "pair.json").read_text())
                if pj.get("ours") is not None and pj.get("real") is not None and pj.get("metrics"):
                    discovered[fam_dir.name].append((nd.name, nd))
    pdir = mirror / "piano-pairs"
    if pdir.is_dir():
        for out_dir in sorted(pdir.glob("out-*")):
            dyn = out_dir.name.split("-")[-1]
            for nd in sorted((out_dir / "piano").glob("*")):
                if (nd / "pair.json").is_file():
                    pj = json.loads((nd / "pair.json").read_text())
                    if pj.get("ours") is not None and pj.get("real") is not None and pj.get("metrics"):
                        discovered["piano"].append((f"{nd.name}-{dyn}", nd))

    splits_families: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    seen_row_ids: set[str] = set()

    # A family with no graded note yet has only its set-aside notes to keep.
    ungraded = {f: e for f, e in prior.items() if f not in discovered and not (e.get("tuned") or e.get("held_out"))}
    splits_families.update(ungraded)
    if set(prior) - set(discovered) - set(ungraded):
        raise ValueError("incomplete mirror would lose previously declared families")
    for family in sorted(discovered):
        note_dirs = sorted(discovered[family], key=lambda item: note_sort_key(item[0]))
        note_ids = [nid for nid, _ in note_dirs]
        tuned, held_out, predeclared_held_out = extend_frozen_split(note_ids, prior.get(family, {}))
        if len(note_ids) == 1 and family not in prior:
            # Pre-declare held-out notes from screened references before any second note is rendered.
            ref_notes = [n for n in reference_notes_for_family(refs_doc, family) if n not in note_ids]
            if ref_notes:
                _, pre = select_held_out_notes(note_ids + ref_notes)
                predeclared_held_out = [n for n in pre if n not in note_ids]
                if not predeclared_held_out:
                    predeclared_held_out = [ref_notes[len(ref_notes) // 2]]
        splits_families[family] = {
            "graded_note_count": len(note_ids),
            "held_out_fraction": round(len(held_out) / len(note_ids), 4) if note_ids else 0.0,
            "tuned": tuned,
            "held_out": held_out,
            "predeclared_future_held_out": predeclared_held_out,
        }
        held_set = set(held_out)

        for note_id, nd in note_dirs:
            split = "held_out" if note_id in held_set else "tuned"
            # Superseded variants first (oldest to newest), then kept current variant.
            sup_dir = nd / "superseded"
            if sup_dir.is_dir():
                for spj_path in sorted(sup_dir.glob("*/pair.json")):
                    sd = spj_path.parent
                    spj = json.loads(spj_path.read_text())
                    if spj.get("ours") is None or spj.get("real") is None or not spj.get("metrics"):
                        continue
                    check_pair_audio(spj, sd, archived=True)
                    status = "dropped" if sd.name.startswith("dropped-") else "superseded"
                    vid = sd.name if sd.name.startswith(status + "-") else f"{status}-{sd.name}"
                    row = ledger_row_from_pair(
                        family,
                        note_id,
                        spj,
                        split=split,
                        variant_status=status,
                        variant_id=vid,
                        graded_utc=stamp_utc(spj_path),
                    )
                    if row["row_id"] not in seen_row_ids:
                        if "excerpt_sha256" not in row and (sd / "real.wav").is_file():
                            row["excerpt_sha256"] = sha256_file(sd / "real.wav")
                        seen_row_ids.add(row["row_id"])
                        rows.append(row)

            pj_path = nd / "pair.json"
            pj = json.loads(pj_path.read_text())
            check_pair_audio(pj, nd)
            row = ledger_row_from_pair(
                family,
                note_id,
                pj,
                split=split,
                variant_status="kept",
                variant_id="current",
                graded_utc=stamp_utc(pj_path),
            )
            if row["row_id"] not in seen_row_ids:
                if "excerpt_sha256" not in row and (nd / "real.wav").is_file():
                    row["excerpt_sha256"] = sha256_file(nd / "real.wav")
                seen_row_ids.add(row["row_id"])
                rows.append(row)

    # A complete note list can still be missing archived trials, including
    # grades appended separately. Check before replacing either output.
    if out_ledger.is_file():
        with out_ledger.open(encoding="utf-8") as existing:
            for line in existing:
                if line.strip():
                    row_id = json.loads(line)["row_id"]
                    if row_id not in seen_row_ids:
                        raise ValueError(f"incomplete mirror would lose ledger row {row_id}")

    shared = exclude_exposed_additions(rows, prior)
    assigned = {(row["family"], row["note_id"]) for row in rows if row["split"] == "held_out"}
    for family, entry in splits_families.items():
        excluded = [n for n in entry["held_out"] if (family, n) not in assigned]
        if excluded:
            entry["excluded_shared_additions"] = excluded
            entry["tuned"] = sorted(entry["tuned"] + excluded, key=note_sort_key)
            entry["held_out"] = [n for n in entry["held_out"] if n not in excluded]
            entry["held_out_fraction"] = round(len(entry["held_out"]) / entry["graded_note_count"], 4)
        entry["shared_reference_notes"] = [n for n in entry["held_out"] if (family, n) in shared]
        history = prior.get(family, {}).get("development_history")
        if history:
            entry["development_history"] = history
    splits_doc = {
        "schema": SPLITS_SCHEMA,
        "bead": "frankensim-rc-1109-root-3gc12.12.4",
        "min_held_out_fraction": MIN_HELD_OUT_FRACTION,
        "policy": (
            "Keep prior assignments. Only predeclared future notes enter the held-out split. "
            "The 25% minimum is checked separately. Report shared recordings and prior selection "
            "history before interpreting nominal holdouts."
        ),
        "families": splits_families,
    }

    out_ledger.parent.mkdir(parents=True, exist_ok=True)
    with out_ledger.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":"), sort_keys=False))
            fh.write("\n")
    out_splits.parent.mkdir(parents=True, exist_ok=True)
    out_splits.write_text(json.dumps(splits_doc, indent=2) + "\n", encoding="utf-8")
    return rows, splits_doc


def verify_row(row: dict[str, Any]) -> list[str]:
    """Validate one ledger row's schema and exact metric/verdict/tally reproduction."""
    errs: list[str] = []
    if row.get("schema") != LEDGER_SCHEMA:
        errs.append(f"bad schema {row.get('schema')!r}")
    for req in (
        "row_id",
        "family",
        "note_id",
        "note",
        "split",
        "variant_status",
        "variant_id",
        "graded_utc",
        "commit",
        "description_hash",
        "binary_id",
        "grader_version",
    ):
        val = row.get(req)
        if not isinstance(val, str) or not val.strip():
            errs.append(f"missing/empty required string `{req}`")
    if row.get("split") not in ("tuned", "held_out"):
        errs.append(f"invalid split {row.get('split')!r}")
    if row.get("variant_status") not in ("kept", "superseded", "dropped"):
        errs.append(f"invalid variant_status {row.get('variant_status')!r}")
    if not isinstance(row.get("card_hashes"), dict):
        errs.append("card_hashes must be an object")
    for key in ("raw_wav_sha256", "listening_wav_sha256", "excerpt_sha256", "reference_wav_sha256"):
        if key in row and not re.fullmatch("[0-9a-f]{64}", str(row[key])):
            errs.append(f"invalid {key}")
    try:
        recorded = recorded_binary(row, family=row.get("family"), note=row.get("note"))
        if recorded and row.get("binary_id") != recorded:
            errs.append("binary_id conflicts with the render record")
        if recorded and recorded.startswith("blake3:") and bar_inputs(row["render_record"]) != (
                row.get("description_hash"), row.get("card_hashes")):
            errs.append("bar inputs conflict with the render record")
    except ValueError as err:
        errs.append(str(err))

    measures = row.get("measures")
    if not isinstance(measures, list) or not measures:
        errs.append("measures must be a non-empty list")
        return errs

    seen_mids: set[str] = set()
    for m in measures:
        mid = m.get("id")
        if not isinstance(mid, str) or not mid.strip():
            errs.append("measure missing non-empty id")
            continue
        if mid in seen_mids:
            errs.append(f"duplicate measure id `{mid}`")
        seen_mids.add(mid)
        not_app = m.get("not_applicable")
        gap = None if not_app else finite_float(m.get("gap"))
        if gap is not None and gap < 0.0:
            errs.append(f"measure {mid}: negative gap {gap}")
        loose = [finite_float(v) for v in (m.get("ruler_values") or [])]
        loose_clean = [v for v in loose if v is not None]
        if any(v < 0.0 for v in loose_clean):
            errs.append(f"measure {mid}: negative loose ruler value")
        strict = [finite_float(v) for v in (m.get("ruler_strict_values") or [])]
        strict_clean = [v for v in strict if v is not None]
        if any(v < 0.0 for v in strict_clean):
            errs.append(f"measure {mid}: negative strict ruler value")
        exp_max = max(loose_clean) if loose_clean else None
        exp_smax = max(strict_clean) if strict_clean else None
        exp_in = None if not_app else measure_inside(gap, loose_clean)
        exp_sin = None if not_app else measure_inside(gap, strict_clean)
        if m.get("ruler_max") != exp_max:
            errs.append(f"measure {mid}: ruler_max mismatch ({m.get('ruler_max')} != {exp_max})")
        if m.get("ruler_strict_max") != exp_smax:
            errs.append(
                f"measure {mid}: ruler_strict_max mismatch ({m.get('ruler_strict_max')} != {exp_smax})"
            )
        if m.get("inside_loose") != exp_in:
            errs.append(f"measure {mid}: inside_loose mismatch")
        if m.get("inside_strict") != exp_sin:
            errs.append(f"measure {mid}: inside_strict mismatch")

    exp_tally = compute_tally(measures)
    if row.get("tally") != exp_tally:
        errs.append(f"tally mismatch: stored {row.get('tally')} != computed {exp_tally}")
    return errs


def summarize_ledger(rows: list[dict[str, Any]], splits=None) -> dict[str, dict[str, Any]]:
    """Compute per-family badges, separate tuned vs held-out tallies, and variant counts."""
    shared = shared_references(rows, splits)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_fam[row["family"]].append(row)

    out: dict[str, dict[str, Any]] = {}
    for fam, fam_rows in sorted(by_fam.items()):
        kept = [r for r in fam_rows if r["variant_status"] == "kept"]
        superseded = sum(1 for r in fam_rows if r["variant_status"] == "superseded")
        dropped = sum(1 for r in fam_rows if r["variant_status"] == "dropped")

        def aggregate(subset: list[dict[str, Any]]) -> dict[str, Any]:
            li = sum(r["tally"]["loose"]["inside"] for r in subset)
            lo = sum(r["tally"]["loose"]["outside"] for r in subset)
            si = sum(r["tally"]["strict"]["inside"] for r in subset)
            so = sum(r["tally"]["strict"]["outside"] for r in subset)
            missing = sum(r["tally"]["strict"]["no_ruler"] for r in subset)
            badge = badge_from_counts(len(subset), li, lo, si, so, missing)
            return {
                "notes": len(subset),
                "inside": li,
                "outside": lo,
                "strict_inside": si,
                "strict_outside": so,
                "strict_missing": missing,
                "badge": badge,
                "label": BADGE_LABEL[badge],
            }

        tuned_rows = [r for r in kept if r["split"] == "tuned"]
        held_rows = [r for r in kept if r["split"] == "held_out"]
        all_agg = aggregate(kept)
        tuned_agg = aggregate(tuned_rows)
        held_agg = aggregate(held_rows)
        held_agg["shared_reference_notes"] = sorted(
            r["note_id"] for r in held_rows if (fam, r["note_id"]) in shared
        )
        # A different take or dynamic can be independent audio at a familiar
        # pitch. Keep this separate from the recording exclusions above.
        tuned_pitches = defaultdict(set)
        for r in fam_rows:
            if r["split"] == "tuned" and NOTE_RE.match(r["note"]):
                tuned_pitches[note_sort_key(r["note"])[0]].add(r["note_id"])
        held_agg["same_pitch_as_tuned"] = {
            r["note_id"]: sorted(matches)
            for r in held_rows if (matches := tuned_pitches.get(note_sort_key(r["note"])[0]))
        }
        if splits is not None and fam in splits:
            entry = splits[fam]
            history = entry.get("development_history", {})
            held = {r["note_id"] for r in held_rows}
            # At c7214e26e2 the assignments changed before the ledger did.
            # Keep the recorded tallies, but either tuning label rules out independence.
            conflicts = (held.intersection(entry.get("tuned", ())) |
                         {r["note_id"] for r in tuned_rows}.intersection(entry.get("held_out", ())))
            held_agg["split_conflicts"] = sorted(conflicts, key=note_sort_key)
            held_agg["development_history"] = {n: why for n, why in history.items() if n in held}
            # The remainder is only an upper bound. A missing trial record cannot prove independence.
            remaining = held.difference(history, conflicts, held_agg["shared_reference_notes"])
            minimum = math.ceil(len(kept) * MIN_HELD_OUT_FRACTION) if len(kept) > 1 else 0
            held_agg["independent_upper_bound"] = len(remaining)
            held_agg["minimum_shortfall"] = max(0, minimum - len(remaining))
        out[fam] = {
            "family": fam,
            "badge": all_agg["badge"],
            "label": all_agg["label"],
            "all": all_agg,
            "tuned": tuned_agg,
            "held_out": held_agg,
            "variants_kept": len(kept),
            "variants_superseded": superseded,
            "variants_dropped": dropped,
            "held_out_notes": sorted(
                {r["note_id"] for r in held_rows}, key=note_sort_key
            ),
            "tuned_notes": sorted(
                {r["note_id"] for r in tuned_rows}, key=note_sort_key
            ),
        }
    return out


def verify_files(ledger_path: Path, splits_path: Path) -> list[str]:
    """Full cross-file schema, split-coverage, and verdict verification."""
    errors: list[str] = []
    splits_doc = json.loads(splits_path.read_text(encoding="utf-8"))
    if splits_doc.get("schema") != SPLITS_SCHEMA:
        errors.append(f"bad splits schema: {splits_doc.get('schema')!r}")
    families = splits_doc.get("families") or {}

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    kept_by_fam_note: set[tuple[str, str]] = set()
    for lineno, line in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for err in verify_row(row):
            errors.append(f"{ledger_path.name}:{lineno}: {err}")
        rid = row.get("row_id")
        if rid in seen_ids:
            errors.append(f"{ledger_path.name}:{lineno}: duplicate row_id {rid!r}")
        seen_ids.add(rid)
        fam = row.get("family")
        nid = row.get("note_id")
        if fam not in families:
            errors.append(f"{ledger_path.name}:{lineno}: family {fam!r} missing from {splits_path.name}")
        else:
            fentry = families[fam]
            expected_split = "held_out" if nid in fentry.get("held_out", []) else (
                "tuned" if nid in fentry.get("tuned", []) else None
            )
            if expected_split != row.get("split"):
                errors.append(
                    f"{ledger_path.name}:{lineno}: split mismatch for {fam}/{nid}: "
                    f"ledger={row.get('split')!r} vs splits={expected_split!r}"
                )
        if row.get("variant_status") == "kept":
            key = (fam, nid)
            if key in kept_by_fam_note:
                errors.append(f"{ledger_path.name}:{lineno}: duplicate kept row for {fam}/{nid}")
            kept_by_fam_note.add(key)
        rows.append(row)

    for fam, fentry in sorted(families.items()):
        tuned = set(fentry.get("tuned") or [])
        held = set(fentry.get("held_out") or [])
        if tuned & held:
            errors.append(f"splits[{fam}]: overlapping tuned and held_out notes {sorted(tuned & held)}")
        total = len(tuned) + len(held)
        if total >= 2 and len(held) * 4 < total:
            errors.append(
                f"splits[{fam}]: held_out share {len(held)}/{total} < {MIN_HELD_OUT_FRACTION}"
            )
        for nid in sorted(tuned | held):
            if (fam, nid) not in kept_by_fam_note:
                errors.append(f"splits[{fam}]: declared note {nid!r} has no kept row in {ledger_path.name}")
    return errors


def append_or_supersede_row(ledger_path: Path, new_row: dict[str, Any], *, prospective=False, splits=None) -> dict[str, Any]:
    """Atomically append `new_row`, superseding any existing kept row for the same (family, note_id)."""
    errs = verify_row(new_row)
    if errs:
        raise ValueError(f"refusing invalid ledger row: {'; '.join(errs)}")
    existing: list[dict[str, Any]] = []
    if ledger_path.is_file():
        existing = [
            json.loads(line)
            for line in ledger_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    used_ids = {r["row_id"] for r in existing}
    fam, nid = new_row["family"], new_row["note_id"]
    previous = [r for r in existing if r["family"] == fam and r["note_id"] == nid]
    # Only prospective IDs are being assigned for the first time. The caller can
    # also be replaying an already frozen split into a fresh ledger.
    if prospective:
        if previous:
            new_row = dict(new_row, split=previous[0]["split"])
        elif (nid in (splits or {}).get(fam, {}).get("development_history", ())
              or (fam, nid) in shared_references(existing + [new_row], splits)):
            new_row = dict(new_row, split="tuned")
    if any(r["split"] != new_row["split"] for r in previous):
        raise ValueError(f"cannot change the frozen split of {fam}/{nid}")
    if new_row["variant_status"] == "kept":
        for r in existing:
            if r["family"] == fam and r["note_id"] == nid and r["variant_status"] == "kept":
                stamp = str(r.get("graded_utc") or "prior").replace(":", "").replace("-", "")
                base_vid = f"superseded-{stamp}"
                vid = base_vid
                suffix = 1
                while f"{fam}/{nid}/{vid}" in used_ids:
                    suffix += 1
                    vid = f"{base_vid}-{suffix}"
                r["variant_status"] = "superseded"
                r["variant_id"] = vid
                r["row_id"] = f"{fam}/{nid}/{vid}"
                used_ids.add(r["row_id"])
    row_to_write = dict(new_row)
    if row_to_write["row_id"] in used_ids:
        fam, nid, base_vid = row_to_write["family"], row_to_write["note_id"], row_to_write["variant_id"]
        suffix = 2
        while f"{fam}/{nid}/{base_vid}-{suffix}" in used_ids:
            suffix += 1
        row_to_write["variant_id"] = f"{base_vid}-{suffix}"
        row_to_write["row_id"] = f"{fam}/{nid}/{row_to_write['variant_id']}"
    existing.append(row_to_write)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger_path.with_suffix(ledger_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in existing:
            fh.write(json.dumps(r, separators=(",", ":"), sort_keys=False))
            fh.write("\n")
    tmp.replace(ledger_path)
    return row_to_write


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export or verify committed instrument grade ledger.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export", help="Export mirror pair.json trees to committed JSONL + splits.")
    p_exp.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    p_exp.add_argument("--mirror", type=Path, required=True)
    p_exp.add_argument("--out-ledger", type=Path, required=True)
    p_exp.add_argument("--out-splits", type=Path, required=True)
    p_exp.add_argument("--frozen-splits", type=Path, help="Prior assignments for an export to fresh paths")

    p_ver = sub.add_parser("verify", help="Verify committed ledger JSONL and held-out splits.")
    p_ver.add_argument("--ledger", type=Path, required=True)
    p_ver.add_argument("--splits", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "export":
        rows, splits = export_from_mirror(args.repo, args.mirror, args.out_ledger, args.out_splits, args.frozen_splits)
        errs = verify_files(args.out_ledger, args.out_splits)
        if errs:
            for e in errs[:20]:
                print("ERROR:", e, file=sys.stderr)
            return 1
        summary = summarize_ledger(rows, splits["families"])
        kept = sum(s["variants_kept"] for s in summary.values())
        sup = sum(s["variants_superseded"] for s in summary.values())
        held_notes = sum(s["held_out"]["notes"] for s in summary.values())
        tuned_notes = sum(s["tuned"]["notes"] for s in summary.values())
        print(
            f"Exported {len(rows)} rows across {len(summary)} families "
            f"(kept={kept}, superseded={sup}; tuned_notes={tuned_notes}, held_out_notes={held_notes}) "
            f"to {args.out_ledger} and {args.out_splits}"
        )
    elif args.cmd == "verify":
        errs = verify_files(args.ledger, args.splits)
        if errs:
            for e in errs[:20]:
                print("ERROR:", e, file=sys.stderr)
            return 1
        rows = [json.loads(l) for l in args.ledger.read_text(encoding="utf-8").splitlines() if l.strip()]
        summary = summarize_ledger(rows, json.loads(args.splits.read_text())["families"])
        print(f"Verified {len(rows)} rows across {len(summary)} families with 0 errors.")
    else:
        return 2
    for name, family in summary.items():
        held = family["held_out"]
        if held.get("minimum_shortfall"):
            print(f"{name} has at most {held['independent_upper_bound']} potentially independent notes "
                  f"among {held['notes']} nominal holdouts, at least {held['minimum_shortfall']} short of 25%.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
