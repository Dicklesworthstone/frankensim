"""Admit declared matched piano recordings for the existing range comparison.

The manifest pins audio bytes and declares playing/receiver conditions. Neither
file hashes nor this loader prove the instrument, strike speed, pitch, or
independent acquisition. Acoustic acceptance belongs to the measured gate.
"""
import hashlib
import json
import math
from pathlib import Path
import re

import piano_bench as bench


FORMAT = "piano-matched-takes-v1"


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate matched-takes key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"nonfinite matched-takes number: {value}")


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{label}: expected exactly {', '.join(sorted(expected))}")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value)


def load_manifest(path):
    """Resolve native stereo takes without changing the hash-bound JSON document."""
    path = Path(path).resolve()
    data = path.read_bytes()
    document = json.loads(data, object_pairs_hook=_object, parse_constant=_constant)
    _keys(document, ("format", "setup", "cases"), "matched-takes manifest")
    if document["format"] != FORMAT:
        raise ValueError(f"matched-takes format must be {FORMAT}")
    setup = document["setup"]
    _keys(setup, ("instrument", "recording_notes", "pedal", "held_notes", "microphones_m"), "setup")
    if not all(_text(setup[key]) for key in ("instrument", "recording_notes")):
        raise ValueError("setup needs nonempty instrument and recording_notes declarations")
    if setup["pedal"] != "up" or setup["held_notes"] is not True:
        raise ValueError("matched takes require pedal up and held_notes true")
    microphones = setup["microphones_m"]
    expected = [[float(v) for v in bench.COMMON_ARGS[bench.COMMON_ARGS.index(flag) + 1].split(",")]
                for flag in ("--microphone", "--microphone-right")]
    if (not isinstance(microphones, list) or len(microphones) != 2
            or any(not isinstance(mic, list) or len(mic) != 3 or not all(map(_finite, mic)) for mic in microphones)
            or microphones != expected):
        raise ValueError(f"microphones_m must declare the renderer's ordered stereo receivers: {expected}")
    if not isinstance(document["cases"], list) or not document["cases"]:
        raise ValueError("matched-takes manifest needs at least one case")
    cases, case_ids, take_ids, hashes = [], set(), set(), set()
    for case in document["cases"]:
        _keys(case, ("id", "note_midi", "hammer_velocity_m_s", "dynamic", "takes"), "case")
        if not _id(case["id"]) or case["id"] in case_ids:
            raise ValueError("case IDs must be safe and unique")
        case_ids.add(case["id"])
        if type(case["note_midi"]) is not int or not 21 <= case["note_midi"] <= 108:
            raise ValueError(f"{case['id']}: note_midi must be an integer in [21,108]")
        velocity = case["hammer_velocity_m_s"]
        if not _finite(velocity) or not 0 < velocity <= 8 or not _text(case["dynamic"]):
            raise ValueError(f"{case['id']}: declare dynamic and finite hammer velocity in (0,8] m/s")
        if not isinstance(case["takes"], list) or len(case["takes"]) < 2:
            raise ValueError(f"{case['id']}: at least two distinct recorded takes are required")
        takes = []
        for take in case["takes"]:
            _keys(take, ("id", "path", "sha256", "onset_ms"), "take")
            if not _id(take["id"]) or take["id"] in take_ids:
                raise ValueError("take IDs must be safe and globally unique")
            take_ids.add(take["id"])
            sha = take["sha256"]
            if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha) or sha in hashes:
                raise ValueError("take SHA-256 values must be lowercase and globally distinct")
            hashes.add(sha)
            onset = take["onset_ms"]
            if not _text(take["path"]) or not _finite(onset) or onset < 0:
                raise ValueError(f"{take['id']}: declare a path and finite nonnegative onset_ms")
            audio_path = (path.parent / take["path"]).resolve()
            wav = bench.inspect_wav(audio_path)
            if wav["channels"] != 2:
                raise ValueError(f"{take['id']}: matched takes require stereo audio")
            if bench.digest(audio_path) != sha:
                raise ValueError(f"{take['id']}: recording hash differs from the declared SHA-256")
            rate, frames = wav["sample_rate_hz"], wav["frames"]
            if onset > frames * 1000 / rate or (frames - round(onset * rate / 1000)) / rate < 0.21:
                raise ValueError(f"{take['id']}: onset must leave at least 0.21 s of native audio")
            takes.append({**take, "path": audio_path, "wav": wav})
        cases.append({**case, "takes": takes})
    return {"sha256": hashlib.sha256(data).hexdigest(), "document": document, "cases": cases}
