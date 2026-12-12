"""Admit immutable 48 kHz musical scores for matched piano performance runs.

This is input preflight, not an acoustic or cost acceptance verdict. Preserve
score bytes and same-sample source order; the native renderer owns execution.
"""
import hashlib
import json
import math
from pathlib import Path
import re


FORMAT = "piano-performance-cases-v1"
SR = 48000
MAX_EVENTS = 1_000_000
INTEGER = re.compile(r"\+?[0-9]+\Z")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate performance-manifest key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"nonfinite performance-manifest number: {value}")


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{label}: expected exactly {', '.join(sorted(expected))}")


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def score_events(data, frames):
    """Iterate in source order. Exhaust before use to validate the entire score."""
    # Match grand_piano/performance.rs::Performance::read, not generic quoted CSV.
    # Jack controls are peak force (N); note_on is hammer speed (m/s).
    header, previous, count, strikes = False, 0, 0, 0
    for line, raw in enumerate(data.decode("utf-8").split("\n"), 1):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        if not header:
            if raw != "sample,event,key,value":
                raise ValueError(f"score line {line}: expected sample,event,key,value")
            header = True
            continue
        fields = [part.strip() for part in raw.split(",")]
        if (len(fields) != 4 or not INTEGER.fullmatch(fields[0])
                or not INTEGER.fullmatch(fields[2]) or not NUMBER.fullmatch(fields[3])):
            raise ValueError(f"score line {line}: expected four native control fields")
        sample, event, key, value = int(fields[0]), fields[1], int(fields[2]), float(fields[3])
        if not previous <= sample < frames:
            raise ValueError(f"score line {line}: events must be ordered and strictly inside the render horizon")
        keyed = 21 <= key <= 108  # The benchmark fixes the complete Steinway Model D scale.
        valid = ((event == "note_on" and keyed and 0 < value <= 8)
                 or (event in ("jack_staccato", "jack_legato") and keyed and 0 < value <= 200)
                 or (event in ("silent_key_down", "note_off") and keyed and value == 0)
                 or (event == "sustain" and key == 0 and 0 <= value <= 1)
                 or (event in ("sostenuto", "una_corda") and key == 0 and value in (0, 1)))
        if not math.isfinite(value) or not valid:
            raise ValueError(f"score line {line}: unknown event, missing scale key or invalid physical control")
        previous, count = sample, count + 1
        strikes += event == "note_on"
        if count > MAX_EVENTS:
            raise ValueError("performance event budget exhausted")
        yield sample, event, key, value
    if not header or not strikes:
        raise ValueError("performance requires a header and at least one positive note_on in the render horizon")


def load_manifest(path):
    """Resolve and inspect every declared workload before any native render."""
    path = Path(path).resolve()
    data = path.read_bytes()
    document = json.loads(data, object_pairs_hook=_object, parse_constant=_constant)
    _keys(document, ("format", "cases"), "performance manifest")
    if document["format"] != FORMAT:
        raise ValueError(f"performance manifest format must be {FORMAT}")
    if not isinstance(document["cases"], list) or not document["cases"]:
        raise ValueError("performance manifest needs at least one case")
    cases, identities = [], set()
    for case in document["cases"]:
        _keys(case, ("id", "performance", "sha256", "sample_rate_hz", "duration_seconds",
                     "analysis_duration_seconds", "onset_ms"), "performance case")
        identity = case["id"]
        if (not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", identity)
                or identity in identities):
            raise ValueError("performance case IDs must be safe and unique")
        identities.add(identity)
        if type(case["sample_rate_hz"]) is not int or case["sample_rate_hz"] != SR:
            raise ValueError(f"{identity}: performance sample clock must be 48000 Hz")
        duration, analysis, onset = (case[key] for key in ("duration_seconds", "analysis_duration_seconds", "onset_ms"))
        if not all(_finite(value) and 0.21 <= value <= 120 for value in (duration, analysis)):
            raise ValueError(f"{identity}: render and analysis durations must be finite in [0.21,120] seconds")
        if not _finite(onset) or not 0 <= onset <= duration * 1000:
            raise ValueError(f"{identity}: onset_ms must be finite, nonnegative and inside the render")
        frames, count, start = int(duration * SR + 0.5), round(analysis * SR), round(onset * SR / 1000)
        if start + count > frames:
            raise ValueError(f"{identity}: analysis interval extends beyond the rendered frames")
        if (not isinstance(case["performance"], str) or not case["performance"].strip()
                or not isinstance(case["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", case["sha256"])):
            raise ValueError(f"{identity}: declare a score path and lowercase SHA-256")
        performance = (path.parent / case["performance"]).resolve()
        score = performance.read_bytes()
        if hashlib.sha256(score).hexdigest() != case["sha256"]:
            raise ValueError(f"{identity}: performance hash differs from the declared SHA-256")
        for _ in score_events(score, frames):
            pass  # Preflight without retaining up to a million events.
        cases.append({**case, "performance": performance})
    return {"sha256": hashlib.sha256(data).hexdigest(), "document": document, "cases": cases}
