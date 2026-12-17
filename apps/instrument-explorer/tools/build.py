#!/usr/bin/env python3
"""Build the data of the local Instrument Explorer from a mirror of the instrument program's renders and grades.

Usage:
  python3 apps/instrument-explorer/tools/build.py [--mirror DIR] [--out DIR] [--ref origin/main] [--jobs N]

Inputs (nothing is typed by hand except the FAMILIES crosswalk below):
  --mirror  a fresh mirror made by tools/sync.sh (default: the newest ~/.local/share/instrument-explorer/mirror-*):
            analysis/<family>/<note>/{pair.json, ours.wav, real.wav, *.webp, superseded/<UTC>/pair.json}
            (frankensim.instrument-pair.v1, written by the grader decompose.py), piano-pairs/out-*/piano/<note>/ (same
            schema), u4/clips/<family>/<clip id>.wav (screened reference recordings), kit/ (the kit's renders, with the
            commit of each piece in source.json, graded piece by piece by kitgrade.py) and renders/ (extra renders with
            their logs or provenance sidecars).
  the repo  committed files read with `git show <ref>:<path>` (never the shared working tree, which holds other agents'
            unfinished work): data/instruments/descriptions/<family>/status.json, references-screened.json,
            provenance-table.json, grades/, geometry/violin-cannone-guarneri-1743-esrf2026/body-mode-*.tsv,
            instrument-claims.json, data/listening/*. Beads come from .beads/issues.jsonl (the tracker's own export;
            read only) and the history from `git log <ref>`.

Output (--out, default ~/.local/share/instrument-explorer/site): index.json, process.json, provenance.json, family/<id>.json, audio/**
(FLAC, lossless) and img/** (the grader's spectrogram and scalogram images, copied). The audio is never committed: several
reference recordings are licensed for local use only (see each clip's licence).

Verdicts are recomputed from the raw numbers the way the grader states them: a measure is "inside" when its gap is no
larger than the largest real-vs-real distance in its ruler (loose: this and neighbouring notes, other dynamics and
takes; strict: the same note only).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import wave
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "apps/instrument-lab/tools"))
sys.path.insert(0, str(REPO / "apps" / "instrument-lab" / "tools" / "instrgrade"))
import grade_ledger as gl  # noqa: E402
sys.path.insert(0, str(HERE / "phrases"))
from level_motion import END_FRAME, level_sd_db  # noqa: E402
HOME_DATA = Path.home() / ".local" / "share" / "instrument-explorer"
GIT = "/Users/jemanuel/bin/git" if Path("/Users/jemanuel/bin/git").exists() else "git"
PROGRAM_START = "2026-10-15"

# The one hand-typed table: how each family is named in the beads, the claims register and commit subjects.
# id, title, section, bead labels, claim fillings, subject keywords (whole words, case-insensitive)
FAMILIES = [
    ("clarinet", "Clarinet", "Reeds", ["irp-clarinet"], ["wind-reed"], ["clarinet"]),
    ("saxophone", "Alto saxophone", "Reeds", ["irp-saxophone"], ["wind-reed"], ["saxophone"]),
    ("oboe", "Oboe", "Reeds", ["irp-double-reeds"], ["wind-reed"], ["oboe", "double reeds?"]),
    ("bassoon", "Bassoon", "Reeds", ["irp-double-reeds"], ["wind-reed"], ["bassoon", "double reeds?"]),
    ("duduk", "Duduk", "Reeds", ["irp-duduk"], ["wind-reed"], ["duduk"]),
    ("flute", "Flute", "Flutes and pipes", ["irp-flute"], ["flue", "jet"], ["flute"]),
    ("recorder", "Recorder", "Flutes and pipes", ["irp-recorder"], ["flue", "jet"], ["recorder"]),
    ("tin-whistle", "Tin whistle", "Flutes and pipes", ["irp-tin-whistle"], ["flue", "jet"], ["tin[- ]whistle"]),
    ("pan-pipes", "Pan pipes", "Flutes and pipes", ["irp-pan-pipes"], ["flue", "jet"], ["pan[- ]?pipes?"]),
    ("organ", "Organ pipe", "Flutes and pipes", [], ["flue"], ["organ"]),
    ("trumpet", "Trumpet", "Brass", ["irp-brass"], ["brass", "valve"], ["trumpet", "brass"]),
    ("trombone", "Tenor trombone", "Brass", ["irp-brass"], ["brass"], ["trombone", "brass"]),
    ("horn", "French horn", "Brass", ["irp-horn"], ["brass"], ["french horn", "horn"]),
    ("tuba", "Tuba", "Brass", ["irp-tuba"], ["brass"], ["tuba"]),
    ("violin", "Violin", "Bowed strings", ["irp-violin"], ["bowed", "string-plate-cavity"], ["violin", "cannone", "bowed"]),
    ("viola", "Viola", "Bowed strings", ["irp-viola"], ["bowed"], ["viola", "bowed"]),
    ("cello", "Cello", "Bowed strings", ["irp-cello"], ["bowed"], ["cello", "bowed"]),
    ("double-bass", "Double bass", "Bowed strings", ["irp-double-bass"], ["bowed"], ["double[- ]bass", "bowed"]),
    ("guitar", "Classical guitar", "Plucked strings", ["irp-guitar"], ["string", "string-plate-cavity", "plate"], ["guitar", "esteso"]),
    ("guitar-steel", "Steel-string guitar", "Plucked strings", ["irp-steel-guitar"], ["electric-string"], ["steel[- ]string", "electric guitar"]),
    ("piano", "Piano", "Keyboard", [], ["hammer-felt", "piano-lining", "string-plate-nl"], ["piano", "soundboard", "hammer"]),
    ("xylophone", "Xylophone", "Mallets", ["irp-bars"], ["bar", "structural-modal"], ["xylophone", "bars?-s1"]),
    ("marimba", "Marimba", "Mallets", ["irp-bars"], ["bar"], ["marimba"]),
    ("vibraphone", "Vibraphone", "Mallets", ["irp-vibraphone"], ["bar"], ["vibraphone"]),
    ("timpani", "Timpani", "Drums", [], [], ["timpani", "kettle ?drum"]),
    # "tom" is case-sensitive: the capitalised "Tom" in titles is the voice source Tom et al. 1999, not a drum
    ("kit", "Drum kit", "Drums", [], [], ["drum", "kit", "snare", "cymbals?", "kick", "(?-i:toms?)"]),
    ("snare", "Snare drum", "Drums", [], [], ["snare"]),
    ("voice", "Voice", "Voice", ["irp-voice"], ["voice-glottis", "voice-tract"], ["voice", "vowels?", "glott\\w*", "vocal tract"]),
]
SECTIONS = ["Reeds", "Flutes and pipes", "Brass", "Bowed strings", "Plucked strings", "Keyboard", "Mallets", "Drums", "Voice"]

SUSTAINED_FAMILIES = {fid for fid, _, section, *_ in FAMILIES
                      if section in ("Brass", "Bowed strings", "Reeds", "Voice")}

# Committed listening fixtures from the August program (before the 2026-10-21 first-principles pivot), by family.
LISTENING_FIXTURES = {
    "brass-emergent": "trumpet", "guitar-strum": "guitar", "piano-ladder": "piano", "reed-sustained": "clarinet",
    "vowel-ladder": "voice", "xylophone-strike": "xylophone", "electric-clean-vs-driven": "guitar-steel",
}

# Every note each family can play today (sync.sh PLAYABLE), in playing order: (title, file stems).
# An empty stem list means "every hold-t<tension> render, by tension": brass pitch emerges from lip tension.
# The titles say only what is played. How well each note lands is measured at build time from the mirror's pitch.json
# (pitch_summary); a hand-typed verdict here went stale as soon as the renders changed.
PLAYABLE = {
    "tin-whistle": ("D-major fingerings, D5 to D6", ["d5", "e5", "fs5", "g5", "a5", "b5", "cs6", "d6"]),
    "pan-pipes": ("Five tubes, D3 to B4", ["d3", "g3", "d4", "g4", "b4"]),
    "recorder": ("Four first-register fingerings, F4 to B4", ["f1", "a1", "bb1", "b1"]),
    "flute": ("Three fingerings: D4, G4, A5", ["d4", "g4", "a5"]),
    "clarinet": ("Chromatic fingerings, concert D3 to Bb5",
                 ["01-D3", "02-Eb3", "03-F3", "04-G3", "05-Ab3", "06-Bb3", "07-C4", "08-D4", "09-Eb4", "10-F4", "11-Gb4",
                  "12-G4", "13-A4", "14-Bb4", "15-C5", "16-D5", "17-Eb5", "18-F5", "19-G5", "20-A5", "21-Bb5"]),
    "voice": ("Vowel /a/ at six pitches, C3 to F4", ["a-C3", "a-Ds3", "a-A3", "a-C4", "a-D4", "a-F4"]),
    "violin": ("Four open strings, G3 D4 A4 E5", [f"violin-arco-mf-open-{n}" for n in ("G3", "D4", "A4", "E5")]),
    "viola": ("Four open strings, C3 G3 D4 A4", [f"viola-arco-mf-open-{n}" for n in ("C3", "G3", "D4", "A4")]),
    "cello": ("Four open strings, C2 G2 D3 A3", [f"cello-arco-mf-open-{n}" for n in ("C2", "G2", "D3", "A3")]),
    "double-bass": ("Four open strings, E1 A1 D2 G2", [f"double-bass-arco-mf-open-{n}" for n in ("E1", "A1", "D2", "G2")]),
    "trumpet": ("Valves up: four lip tensions aimed at Bb3, F4, Bb4 and D5", []),
    "trombone": ("Slide in first position: the partials the lip finds at six lip tensions (no target pitch)", []),
}

UIOWA_CREDIT = "University of Iowa Electronic Music Studios, Musical Instrument Samples"

BADGE_LABEL = {
    "none": "No render yet",
    "listening": "Rendered; no recording to grade against",
    "ungraded": "Rendered, not graded",
    "close": "Inside the real spread",
    "mixed": "Partly inside the real spread",
    "off": "Outside the real spread",
}


# ------------------------------------------------------------------ small helpers
def log(*a):
    print(*a, file=sys.stderr, flush=True)


def git(*args: str) -> bytes:
    res = subprocess.run([GIT, "-C", str(REPO), *args], capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {res.stderr.decode(errors='replace')[:300]}")
    return res.stdout


def git_show(ref: str, path: str) -> bytes | None:
    try:
        return git("show", f"{ref}:{path}")
    except RuntimeError:
        return None


def git_ls(ref: str, prefix: str) -> list[str]:
    return [p for p in git("ls-tree", "-r", "--name-only", ref, "--", prefix).decode().splitlines() if p]


def r(v, d=4):
    if isinstance(v, (int, float)) and v == v and abs(v) != float("inf"):
        return round(float(v), d)
    return None


def tsv_rows(text: str) -> list[dict]:
    lines = [l for l in text.splitlines() if l.strip()]
    start = 1 if lines and "\t" not in lines[0] else 0  # first line is a schema id
    head = lines[start].split("\t")
    return [dict(zip(head, l.split("\t"))) for l in lines[start + 1:]]


def wav_info(path: Path, *, strike=False, motion=False) -> dict:
    """Read a WAV header and optionally measure a fixed interval of an aligned listening clip."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"RIFF":
                return {}
            f.read(4)
            if f.read(4) != b"WAVE":
                return {}
            ch = rate = bits = None
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    return {}
                cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
                if cid == b"fmt ":
                    fmt = f.read(min(size, 16))
                    if len(fmt) < 16:
                        return {}
                    f.seek(size - 16 + (size & 1), 1)
                    encoding = struct.unpack("<H", fmt[:2])[0]
                    ch, rate = struct.unpack("<HI", fmt[2:8])
                    bits = struct.unpack("<H", fmt[14:16])[0]
                elif cid == b"data":
                    if not (ch and rate and bits):
                        return {}
                    info = {"channels": ch, "rate": rate, "duration_s": round(size / (ch * rate * bits / 8), 3)}
                    # Aligned decompose clips are mono float32 at 48 kHz.
                    if not (motion or strike) or (encoding, ch, bits, rate) != (3, 1, 32, 48000):
                        return info
                    block = 2400 * 4
                    data = f.read(min(size, END_FRAME * 4 if motion else 7 * block))
                    if motion and len(data) == END_FRAME * 4:
                        info["level_sd_db"] = level_sd_db(struct.unpack(f"<{END_FRAME}f", data))
                    # Keep an early extinction visible even when the fitted partial has ended.
                    if strike and len(data) >= 7 * block:
                        power = [sum(x*x for x in struct.unpack_from("<2400f", data, i*block)) for i in range(7)]
                        if all(map(math.isfinite, power)) and max(power) > 0:
                            info["tail_db"] = (round(10 * math.log10(power[-1] / max(power)), 1)
                                               if power[-1] else "silent")
                    return info
                else:
                    f.seek(size + (size & 1), 1)
    except OSError:
        return {}


class Media:
    """Collects (source, destination) pairs and makes them in parallel: WAV to lossless FLAC, images copied.

    The paths handed back carry ?v=<hash of the source's bytes>: a re-render keeps its path, and audio and images are
    served with a day's max-age, so without the version a visitor would hear the old render for up to a day. The hash is
    of the content, not the mtime, because a phrase join rewrites every phrase, and an unchanged one must not be fetched
    again. Hashes are kept in _cache/versions.json against each source's size and mtime, so a build hashes only what
    changed."""

    def __init__(self, out: Path):
        self.out = out
        self.jobs: dict[Path, Path] = {}
        self.versions_path = out / "_cache" / "versions.json"
        try:
            self.versions = json.loads(self.versions_path.read_text())
        except (OSError, ValueError):
            self.versions = {}
        self.used: set[str] = set()

    def versioned(self, src: Path, rel: str) -> str:
        st = src.stat()
        key = f"{src}|{st.st_size}|{st.st_mtime_ns}"
        if key not in self.versions:
            with open(src, "rb") as f:
                self.versions[key] = hashlib.file_digest(f, "sha1").hexdigest()[:10]
        self.used.add(key)
        return f"{rel}?v={self.versions[key]}"

    def save_versions(self) -> None:
        self.versions_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.versions_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: self.versions[k] for k in self.used}, sort_keys=True))
        tmp.replace(self.versions_path)

    def audio(self, src: Path, rel: str) -> str | None:
        if not src.is_file() or src.stat().st_size < 1000:
            return None
        rel = rel if rel.endswith(".flac") else rel + ".flac"
        self.jobs[self.out / rel] = src
        return self.versioned(src, rel)

    def image(self, src: Path, rel: str) -> str | None:
        if not src.is_file():
            return None
        self.jobs[self.out / rel] = src
        return self.versioned(src, rel)

    def run(self, workers: int) -> list[str]:
        failures = []

        def make(item):
            # Each made file takes its source's mtime, and is remade whenever the two differ: a replacement source can be
            # older than the file made from its predecessor (a re-graded directory swapped in), so "newer" is not enough.
            dst, src = item
            st = src.stat()
            if dst.exists() and dst.stat().st_mtime_ns == st.st_mtime_ns:
                return None
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.suffix != ".flac":
                shutil.copy2(src, dst)
                return None
            tmp = dst.with_name(dst.stem + ".tmp.flac")
            res = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-c:a", "flac",
                                  "-sample_fmt", "s32", "-compression_level", "5", str(tmp)], capture_output=True)
            if res.returncode != 0:
                return f"{src}: {res.stderr.decode(errors='replace')[:200]}"
            os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
            tmp.replace(dst)
            return None

        todo = list(self.jobs.items())
        log(f"media: {len(todo)} files ({sum(1 for d, _ in todo if d.suffix == '.flac')} audio)")
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, err in enumerate(ex.map(make, todo)):
                if err:
                    failures.append(err)
                if (i + 1) % 200 == 0:
                    log(f"  media {i + 1}/{len(todo)}")
        return failures


def piano_restart(p, directory, media, board):
    """Reproduce the two archived takes before attaching a cold E4 at their gain."""
    import numpy as np
    from piano_workloads import score_events

    if p.get("native") is not True or "join" in p or not p.get("control_audio"):
        raise ValueError("piano reset needs a continuous performance and its rested control")
    piano = p["piano"]
    at, frames = piano["inspect_at"], round(48000 * p["duration_s"])
    score = (REPO / "data/instruments/phrases/piano-slur.csv").read_bytes()
    if hashlib.sha256(score).hexdigest() != piano["score_sha256"]:
        raise ValueError("piano interval score changed since the gallery render")
    travel = {"piano__pedal-down": 1, "piano__pedal-half": 0.5, "piano__pedal-up": 0}[p["id"]]
    played = [(s, ev, k, travel if ev == "sustain" and v == 1 else v)
              for s, ev, k, v in score_events(score, frames)]
    rested = [row for row in played if row[2] != 57]
    if not any(s == at and ev == "note_on" and k == 64 for s, ev, k, _ in played):
        raise ValueError("piano inspection frame must be the E4 strike")

    def render(rows, restart=None):
        request = dict(events=rows, frames=frames, inspectAt=at, restartAt=restart,
                       boardPath=None if board == "embedded" else board)
        result = subprocess.run(["node", str(HERE / "phrases/piano.mjs")], timeout=180,
                                input=json.dumps(request).encode(), capture_output=True)
        if result.returncode:
            raise ValueError(f"{p['id']}: {result.stderr.decode(errors='replace')}")
        info = json.loads(result.stderr.splitlines()[-1])
        if any(info.get(k) != piano.get(k) for k in ("wasmSha256", "boardSha256")):
            raise ValueError("piano engine or soundboard differs from the gallery")
        x = np.frombuffer(result.stdout, dtype=np.float32).astype(float)
        if len(x) != frames - (restart or 0) or not np.isfinite(x).all() or not x.any():
            raise ValueError("invalid piano interval pressure")
        return x, info["run"]

    a, warm = render(played)
    b, _ = render(rested)
    peak = max(np.max(np.abs(a)), np.max(np.abs(b)))

    def pcm(x):
        return (x / peak * 10 ** (-1 / 20) * 32767).astype("<i2").tobytes()

    for key, samples in (("audio", a), ("control_audio", b)):
        with wave.open(str(directory / p[key]), "rb") as wav:
            if wav.getparams()[:4] != (1, 2, 48000, frames) or wav.readframes(frames) != pcm(samples):
                raise ValueError(f"{p['id']}: {key} does not reproduce at the original gain")
    cold, run = render(played, at)
    if run["before"]["storedJ"] != 0 or np.max(np.abs(cold)) / peak * 10 ** (-1 / 20) >= 1:
        raise ValueError("piano reset requires a fresh engine and the original listening gain")
    # Cut immediately before the strike. The discarded energy is not damper loss.
    samples = pcm(np.concatenate((a[:at], cold)))
    path = media.out / "_cache" / f"{p['id']}-{hashlib.sha256(samples).hexdigest()}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            wav.writeframes(samples)
    piano["restart"] = dict(at=at, discardedJ=warm["before"]["storedJ"], **run)
    p["restart_audio"] = media.audio(path, f"audio/phrases/{p['id']}-restart")
    p["how"] = p["how"].replace("One continuous simulation per clip.", "Takes 1 and 2 each run continuously.")
    p["how"] += (f" Splice fades between the two takes over 80 ms. Restart keeps the opening of take 1 "
                 f"and cuts at {at / 48000:g} s to a fresh piano with the same pedal and hammer speed. "
                 "Both edits are listening controls.")


# ------------------------------------------------------------------ grading pairs
def inside(gap, values):
    if gap is None or not values:
        return None
    return bool(gap <= max(values))


def metric_view(m: dict, has_ours: bool) -> dict:
    gap = r(m.get("gap")) if has_ours and not m.get("not_applicable") else None
    raw = m["gap"] if gap is not None else None  # the verdict compares unrounded values, as the grader does
    loose = [e["value"] for e in (m.get("ruler") or []) if r(e.get("value")) is not None]
    strict = None if m.get("ruler_strict") is None else [e["value"] for e in m["ruler_strict"] if r(e.get("value")) is not None]
    view = {
        "id": m["id"], "label": m.get("label", m["id"]), "unit": m.get("gap_unit") or m.get("unit", ""),
        "gap": gap, "note": m.get("note", ""),
        "ruler": [{"label": e["label"], "value": r(e["value"])} for e in (m.get("ruler") or []) if r(e.get("value")) is not None],
        "ruler_max": r(max(loose)) if loose else None,
        "ruler_strict_max": r(max(strict)) if strict else None,
        "inside": inside(raw, loose),
        "inside_strict": None if strict is None else inside(raw, strict),
    }
    if m.get("not_applicable"):
        view["not_applicable"] = str(m["not_applicable"])
    return view


def tally(views: list[dict]) -> dict:
    g = [v for v in views if v["gap"] is not None and not v.get("not_applicable")]
    t = lambda k: {"inside": sum(v[k] is True for v in g), "outside": sum(v[k] is False for v in g), "no_ruler": sum(v[k] is None for v in g)}  # noqa: E731
    return {"measures": len(g), "loose": t("inside"), "strict": t("inside_strict")}


def pair_kind(pj: dict) -> str:
    if pj.get("ours") is None:
        return "refused" if pj.get("refused") else "reference-only"
    if pj.get("real") is None:
        return "listening"
    # a recording set beside the render that the grader does not hold (so no metrics): compared, not graded
    return "graded" if pj.get("metrics") else "compared"


def stamp_of(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def sounds_text(s: str) -> str:
    """The pitch check's "G3-1c" as "G3 −1¢"."""
    m = re.fullmatch(r"([A-G][#b]?\d)([+-]\d+)c", s)
    if not m:
        return s
    c = int(m[2])
    return f"{m[1]} {'±' if c == 0 else '+' if c > 0 else '−'}{abs(c)}¢"


def pitch_summary(entries: list[dict]) -> str:
    """How a family's notes land, from the pitch check: "all 21 sound their note, median 9¢ off" or "none sounds its note".
    A note sounds its note when its pitch is within 50 cents of the target; notes without a target are not counted."""
    graded = [e for e in entries if e.get("target")]
    if not graded:
        return ""
    hit = [abs(e["cents_off"]) for e in graded if e.get("cents_off") is not None and abs(e["cents_off"]) <= 50]
    if not hit:
        return "none sounds its note" if len(graded) > 1 else "it does not sound its note"
    hit.sort()
    mid = round(hit[len(hit) // 2] if len(hit) % 2 else (hit[len(hit) // 2 - 1] + hit[len(hit) // 2]) / 2)
    if len(hit) == len(graded):
        return f"all {len(hit)} sound their note, median {mid}¢ off" if len(hit) > 1 else f"it sounds its note, {mid}¢ off"
    return f"{len(hit)} of {len(graded)} sound their note, those a median {mid}¢ off"


def violin_rung_label(wav: Path) -> tuple[str, str]:
    """The .358 render bows the 196 Hz string on a synthetic plate (violin_inputs).
    A string can lose the note after the attack. Check the entire two-second render."""
    title = "Assembled violin, G3 requested"
    basis = "Four strings on a synthetic clamped plate with an air cavity. Ungraded."
    unavailable = title + " · pitch unavailable"
    try:
        from pitchlib import f0_samples, read_wav
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        return unavailable, basis + " The pitch check needs NumPy."

    samples, rate = read_wav(wav)
    if rate != 48000 or len(samples) != 96000:
        return unavailable, basis + " The pitch check expects two seconds at 48 kHz."
    windows = [f0_samples(samples[i:i + 24000], rate)[0] for i in range(0, 96000, 24000)]
    middle, _ = f0_samples(samples[24000:72000], rate)
    readings = ", ".join(f"{hz:.1f} Hz" if hz else "unvoiced" for hz in windows)
    detail = f"{basis} Half-second pitch estimates were {readings}."
    if middle:
        detail += f" The middle second measured {middle:.1f} Hz."
    detail += " A previous run at 546225d42 lost G3 after about half a second (frankensim-zehpq)."
    # Use the same 50-cent note boundary as pitch_summary, before display rounding.
    if any(hz and abs(1200 * math.log2(hz / 196)) > 50 for hz in [*windows, middle]):
        return title + " · off pitch", detail
    if not middle or not all(windows):
        return unavailable, detail
    return f"Assembled violin, G3 · {middle:.1f} Hz (2 s)", detail


def join_wavs(wavs: list[Path], dst: Path) -> bool:
    """Join renders end to end, as 48 kHz mono, into one WAV; remade only when a source is newer."""
    if dst.is_file() and all(dst.stat().st_mtime >= w.stat().st_mtime for w in wavs):
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    inputs = [a for w in wavs for a in ("-i", str(w))]
    chain = "".join(f"[{i}:a]aresample=48000,aformat=channel_layouts=mono[a{i}];" for i in range(len(wavs)))
    chain += "".join(f"[a{i}]" for i in range(len(wavs))) + f"concat=n={len(wavs)}:v=0:a=1[joined]"
    res = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *inputs, "-filter_complex", chain,
                          "-map", "[joined]", str(dst)], capture_output=True)
    return res.returncode == 0


def history_of(note_dir: Path, current: dict) -> list[dict]:
    snaps = []
    sup = note_dir / "superseded"
    entries = []
    if sup.is_dir():
        for d in sorted(sup.iterdir()):
            pj = d / "pair.json"
            if pj.is_file():
                # The directory is named for when the grading was replaced; the file keeps the time it was made.
                entries.append((stamp_of(pj), pj, False))
    entries.sort(key=lambda e: e[0])
    entries.append((stamp_of(note_dir / "pair.json"), note_dir / "pair.json", True))
    for when, pj_path, is_current in entries:
        try:
            pj = current if is_current else json.loads(pj_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        kind = pair_kind(pj)
        ours = pj.get("ours") or {}
        evidence = {}
        refused = (pj.get("refused") or {}).get("reason")
        try:
            if not is_current:
                gl.check_pair_audio(pj, pj_path.parent, archived=True)
            if ours.get("render_record"):
                gl.recorded_binary(ours, family=current.get("family"), note=pj.get("note"))
                # Older snapshots may retain only pair.json. Show the identities
                # recorded then, never substitute the current listening clip.
                evidence["ours"] = {k: ours.get(k) for k in
                                    ("git_sha", "render_record", "raw_wav_sha256", "input_channel", "sample_rate")}
                evidence["ours"]["listening_wav_sha256"] = (pj.get("audio") or {}).get("ours_sha256")
        except (OSError, ValueError) as err:
            kind, refused = "refused", str(err)
        views = [metric_view(m, kind == "graded") for m in (pj.get("metrics") or [])] if kind == "graded" else []
        snaps.append({
            "when": when, "current": is_current, "kind": kind,
            "dropped": not is_current and pj_path.parent.name.startswith("dropped-"),
            "grader": gl.infer_grader_version(pj) if kind == "graded" else None,
            "git_sha": (pj.get("ours") or {}).get("git_sha") or (pj.get("refused") or {}).get("render_sha"),
            "refused": refused, **evidence,
            "tally": tally(views) if views else None,
            "gaps": {v["id"]: v["gap"] for v in views},
            "ratios": {v["id"]: (r(v["gap"] / v["ruler_max"], 3) if v["gap"] is not None and v["ruler_max"] else None) for v in views},
        })
    return snaps


def score_history(items: list[tuple[str, dict]]) -> list[dict]:
    """Share of measures inside the real spread after each grading, every note counted at its latest grading so far.
    A refused grading takes its note out until it is graded again."""
    events = sorted(((s["when"], f"{fid}/{p['id']}", s.get("tally")) for fid, p in items for s in p["history"]
                     if not s.get("dropped")),
                    key=lambda e: (e[0], e[1]))
    state: dict[str, tuple[int, int]] = {}
    points = []
    for when, key, t in events:
        if t and t["loose"]["inside"] + t["loose"]["outside"]:
            state[key] = (t["loose"]["inside"], t["loose"]["outside"])
        else:
            state.pop(key, None)
        if state:
            i = sum(a for a, _ in state.values())
            points.append({"when": when, "inside": i, "measured": i + sum(b for _, b in state.values()), "notes": len(state)})
    # One point per hour (its last state): a regrading batch lands many snapshots within minutes.
    by_hour = {p["when"][:13]: p for p in points}
    return list(by_hour.values())


def measure_table(family_docs: dict) -> list[dict]:
    """Every grader measure over every current graded note: how often it is inside, how far off it is (gap over the
    largest real-vs-real distance), and which families miss it. Hardest first."""
    acc: dict[str, dict] = {}
    for doc in family_docs.values():
        for p in doc["pairs"]:
            for m in p["metrics"] if p["kind"] == "graded" and not p.get("shared") else []:
                if m["gap"] is None or m["inside"] is None:
                    continue
                e = acc.setdefault(m["id"], {"id": m["id"], "label": m["label"], "unit": m["unit"], "graded": 0, "inside": 0,
                                             "ratios": [], "missed_by": Counter()})
                e["graded"] += 1
                e["inside"] += m["inside"]
                if m["ruler_max"]:
                    e["ratios"].append(m["gap"] / m["ruler_max"])
                if not m["inside"]:
                    e["missed_by"][doc["title"]] += 1
    rows = []
    for e in acc.values():
        rs = sorted(e.pop("ratios"))
        e["median_ratio"] = r(rs[len(rs) // 2], 3) if rs else None
        e["missed_by"] = dict(e["missed_by"].most_common())
        rows.append(e)
    return sorted(rows, key=lambda e: e["inside"] / e["graded"])


def build_pair(fid: str, note_id: str, note_dir: Path, media: Media, origin: str) -> dict | None:
    pj_path = note_dir / "pair.json"
    try:
        pj = json.loads(pj_path.read_text())
        gl.check_pair_audio(pj, note_dir)
        gl.recorded_binary(pj.get("ours") or {}, family=fid, note=pj.get("note") or note_id)
    except (OSError, ValueError) as e:
        log(f"skip {note_dir}: {e}")
        return None
    kind = pair_kind(pj)
    base = f"{origin}/{fid}/{note_id}"
    audio = {}
    for side in ("ours", "real"):
        name = (pj.get("audio") or {}).get(side)
        if name:
            # Replacing a grade can preserve both file length and mtime. A
            # different pinned clip must never reuse the previous FLAC.
            digest = pj["audio"].get(side + "_sha256")
            clip = f"{side}-{digest}" if digest else side
            audio[side] = media.audio(note_dir / name, f"audio/{base}/{clip}")
    figures = {}
    for kind_name, fig in (pj.get("figures") or {}).items():
        if not isinstance(fig, dict):
            continue
        imgs = {}
        for side in ("real", "ours", "diff"):
            name = fig.get(side)
            if isinstance(name, str):
                imgs[side] = media.image(note_dir / name, f"img/{base}/{name}")
        figures[kind_name] = {"img": imgs, "f_lo_hz": fig.get("f_lo_hz"), "f_hi_hz": fig.get("f_hi_hz"),
                              "span_db": fig.get("span_db"), "diff_range_db": fig.get("diff_range_db")}
    views = [metric_view(m, kind == "graded") for m in (pj.get("metrics") or [])] if kind == "graded" else []
    real = pj.get("real") or None
    ours = pj.get("ours") or None
    src = (real or {}).get("source") or {}
    # The grader's decompose library is the University of Iowa set; its pairs carry no source block.
    library_note = (pj.get("decompose") or {}).get("library_note")
    if real is not None and not src and (str(real.get("reference_id") or "").startswith("uiowa") or library_note):
        src = {"credit": UIOWA_CREDIT, "licence": "UIowa MIS: free for this project's grading use; not redistributed",
               "url": "https://theremin.music.uiowa.edu/MIS.html"}
        if not real.get("file") and library_note:
            real = {**real, "file": library_note.split("@")[0]}
    parts = pj.get("partials") or {}
    f0 = parts.get("f0_hz") if isinstance(parts, dict) else None
    # Only compare the paired, onset-aligned listening clips. Unvoiced rigs
    # have no onset alignment. This diagnostic never enters a grading ruler.
    motion = None
    alignment = pj.get("alignment") or {}
    if (fid in SUSTAINED_FAMILIES and kind == "graded" and audio.get("ours") and audio.get("real")
            and all(r(alignment.get(f"onset_{side}_s")) is not None for side in ("ours", "real"))):
        motion = {side: wav_info(note_dir / pj["audio"][side], motion=True).get("level_sd_db")
                  for side in ("ours", "real")}
    strike = None
    if fid in ("marimba", "xylophone", "vibraphone") and kind == "graded" and real:
        rulers = pj.get("ruler_with") or {}
        same = [name for cat in ("other_take", "other_dynamic") for name in rulers.get(cat, [])]
        condition = real.get("condition") or {}
        tail = next((m for m in pj["metrics"] if m["id"] == "tail_db"), None)
        for view, metric in zip(views, pj["metrics"]):
            context = [{"label": e["label"], "value": r(e["value"])}
                       for e in metric.get("other_instruments_and_articulations") or [] if r(e.get("value")) is not None]
            if context:
                view["context"] = context
        strike = {"legacy": "art" not in condition or not condition.get("mallet")
                            or (fid == "vibraphone" and not condition.get("pedal")),
                  "version": (pj.get("decompose") or {}).get("version"),
                  "rolled": condition.get("art") == "roll" or ".roll." in (real.get("file") or "").lower(),
                  "roll_controls": sum(".roll." in name.lower() for name in same),
                  "controls": len(same), "repeats": len(rulers.get("other_take", [])),
                  "dynamics": len(rulers.get("other_dynamic", [])), "graded_tail": tail is not None}
        if tail is not None:
            # The grader checks the floor on each full cut before shortening the
            # listening clips to a shared duration. Even an absent level is meaningful.
            strike.update(ours=r(tail.get("ours")), real=r(tail.get("real")),
                          tail_reason=tail.get("not_applicable"))
        else:
            for side in ("ours", "real"):
                name = (pj.get("audio") or {}).get(side)
                if name:
                    strike[side] = wav_info(note_dir / name, strike=True).get("tail_db")
    return {
        "id": note_id, "note": pj.get("note", note_id), "dynamic": pj.get("dynamic"), "kind": kind,
        "duration_s": r(pj.get("duration_s"), 3), "origin": origin,
        "audio": audio, "level_match": (pj.get("audio") or {}).get("level_match"),
        "figures": figures,
        "ours": None if ours is None else {"git_sha": ours.get("git_sha"), "observer": ours.get("observer"),
                                            "raw_wav_sha256": ours.get("raw_wav_sha256"),
                                            "listening_wav_sha256": (pj.get("audio") or {}).get("ours_sha256"),
                                            "render_record": ours.get("render_record"),
                                            "input_channel": ours.get("input_channel"),
                                            "chain_id": (pj.get("chain") or {}).get("chain_id"),
                                            "recipe": ours.get("recipe"), "sample_rate": ours.get("sample_rate"),
                                            # when the render was made (UTC, the render host's file time) and the physics it
                                            # switched on that the render before it lacked: the page's "latest render" stamp
                                            "rendered_utc": ours.get("rendered_utc"), "physics": ours.get("physics") or []},
        "real": None if real is None else {"reference_id": real.get("reference_id"), "file": real.get("file"),
                                            "segment_s": real.get("segment_s"), "credit": src.get("credit"),
                                            "condition": real.get("condition"),
                                            "licence": src.get("licence"), "url": src.get("url")},
        "no_reference": (pj.get("no_reference") or {}).get("reason"),
        "refused": pj.get("refused"),
        "no_render": pj.get("no_render"),  # why a recording-only page has no render
        "f0_hz": f0 if isinstance(f0, dict) else None,
        "strike": strike,
        **({"level_sd_db": motion} if motion else {}),
        "metrics": views,
        "tally": tally(views) if views else None,
        "history": history_of(note_dir, pj),
    }


SALAMANDER = {"credit": "Salamander Drumkit by Alexander Holm", "licence": "CC BY-SA 3.0",
              "url": "https://archive.org/details/SalamanderDrumkit"}
# 96ccf8f1b (2026-10-14) adopted the kit edits that graded closer to these Salamander strokes; the card route still uses them
# (ruling 7486 replaces them). Shown with every kit comparison until it lands, because it compares against the same strokes.
KIT_FITTED_CAVEAT = ("Several of this kit's settings were chosen on 2026-10-14 (commit 96ccf8f1b) because they made it sound "
                     "closer to these same Salamander recordings: the head tensions, strike points, the stick's contact loss, "
                     "the kick beater's felt, the snare wires' tension, preload and contact, the ride's shell and the hi-hat's "
                     "rim chatter. That is fitting, which this project does not allow, so closeness here is not evidence. "
                     "They are being replaced with measured values or declared estimates.")
# verisim.py's diverging map (its DIV stops), which differs from the grader's: the key must show the colours drawn
VERISIM_DIFF_KEY = ("linear-gradient(90deg, rgb(58,120,190), rgb(24,40,60) 42%, rgb(14,15,18) 50%, "
                    "rgb(70,34,20) 58%, rgb(232,106,60))")
# The kit pieces with a head whose tension was set so the drum's lowest mode sits at its Salamander stroke's late pitch
TUNED_DRUMS = ("kick", "snare", "snare-off", "tom-12", "tom-14")
# The kit's graded snare strokes (analysis/kit/snare*, graded with the kit's pieces against VCSL) are the snare card's
# grade: the kit page shows them with this line, and no count or total takes them from the kit as well
SHARED_SNARE = "This stroke is counted on the snare drum’s card."


def kit_states(family, pairs, ranges):
    """Keep one-shot calibration, scored pairs and setup comparisons separate.

    Only an exact slot can cover a stroke. A ride recording, for example,
    cannot establish both tip and shoulder contact.
    """
    from percussion_cases import PIECES

    slots = dict.fromkeys((*PIECES, *ranges, "splash", "snare-light", "snare-roll",
                           "hihat-partly-closed", "hihat-choke", "sympathetic"))
    for cymbal in ("ride", "crash", "splash"):
        slots.update(dict.fromkeys((cymbal + "-tip", cymbal + "-shoulder")))
    by_id = {p["id"]: p for p in pairs}
    states = []
    for slot in slots:
        snare = slot.startswith("snare")
        if family == "snare" and not snare:
            continue
        pair = by_id.get(slot)
        comparison = by_id.get("kit9-" + slot)
        strict = (pair.get("tally") or {}).get("strict") if pair else None
        states.append(dict(id=slot, family="snare" if snare else "kit",
                           recordings=ranges.get(slot, {}).get("recordings"),
                           reference_group=ranges.get(slot, {}).get("reference_group"),
                           kind=pair["kind"] if pair else None,
                           strict_measures=strict["inside"] + strict["outside"] if strict else 0,
                           comparison=comparison["id"] if comparison else None))
    return states


def kit_commit(src: dict, pid: str) -> str:
    """The commit a kit piece was rendered at: source.json's "commit", unless "pieces" names a later one for that piece
    (a piece re-rendered after its own physics landed). The groove carries every piece, so it names them all."""
    pieces = src.get("pieces") or {}
    if pid == "groove" and pieces:
        return f"{src['commit']} ({', '.join(f'{p} at {c}' for p, c in pieces.items())})"
    return pieces.get(pid, src["commit"])


def kit_pairs(kit: Path, media: Media) -> list[dict]:
    """The kit grade (kitgrade.py on renders at known commits): each piece beside one Salamander stroke, level-matched,
    with the grader's descriptors and its real-vs-real ruler. Compared, not graded: the kit has no grade gate."""
    try:
        grade = json.loads((kit / "grade" / "data" / "kit.json").read_text())
        src = json.loads((kit / "source.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        log(f"kit grade: {e}")
        return []
    out = []
    for g in grade["pairs"]:
        pid, d, im = g["id"], g["descriptors"], g["images"]
        late = (src.get("latest") or {}).get(pid) or {}  # a piece re-rendered with newer physics: its render time and what went in
        base = f"kit9/{pid}"
        clips = {side: kit / "grade" / Path(g["audio"][side]).with_suffix(".wav") for side in ("ours", "real")}
        pinned = "sha256_wav" in g["ours"] or any(side + "_sha256" in g["audio"] for side in clips)
        identities = {"ours": {}, "real": {}}
        if pinned:
            # An archived mirror may have only the matched excerpts. Never infer a raw digest from those.
            try:
                original = kit / "renders" / f"{pid}.wav"
                if original.is_file() and gl.sha256_file(original) != g["ours"].get("sha256_wav"):
                    raise ValueError("kit render differs from the compared input")
                for side, wav in clips.items():
                    source = g[side]
                    raw = source.get("sha256_wav")
                    digest = g["audio"].get(side + "_sha256")
                    if (not re.fullmatch("[0-9a-f]{64}", str(raw)) or gl.sha256_file(wav) != digest
                            or source["input_channel"] != 0 or source["sample_rate"] != 48000
                            or source["highpass_hz"] != [20, 30] or source["frames"] != int(g["duration_s"] * 48000)
                            or (side == "ours" and source["clip"] != pid)
                            or (side == "real" and g["ruler"]["stroke_sha256"][:1] != [raw])):
                        raise ValueError(f"{side} WAV identity differs from the kit comparison")
                    identities[side] = dict(raw_wav_sha256=raw, listening_wav_sha256=digest,
                                            input_channel=source["input_channel"], sample_rate=source["sample_rate"],
                                            start_frame=source["start_frame"], gain=source["gain"])
            except (KeyError, OSError, TypeError, ValueError) as e:
                log(f"skip kit {pid}: {e}")
                continue
        audio = {side: media.audio(wav, f"audio/{base}/{side}" + ("-" + g["audio"][side + "_sha256"] if pinned else ""))
                 for side, wav in clips.items()}
        imgs = {side: media.image(kit / "grade" / im[side], f"img/{base}/{side}.webp") for side in ("real", "ours", "diff")}
        out.append({
            # "14x6" -> "14×6": Inter's contextual alternates already draw the list's x as a times sign, Fraunces does not
            "id": f"kit9-{pid}", "note": re.sub(r"(\d)x(\d)", "\\1×\\2", g["title"]), "dynamic": None, "kind": "compared",
            "duration_s": g["duration_s"],
            "origin": "kit9", "audio": {k: v for k, v in audio.items() if v}, "level_match": g["audio"]["level_match"],
            "figures": {"spectrogram": {"img": {k: v for k, v in imgs.items() if v}, "f_lo_hz": im["f_lo"], "f_hi_hz": im["f_hi"],
                                        "span_db": im["span_db"], "diff_range_db": im["diff_range_db"], "diff_key": VERISIM_DIFF_KEY}},
            "ours": {"git_sha": kit_commit(src, pid), "observer": g["ours"]["label"], "recipe": late.get("recipe", f"kit {pid} (fs-vkplate)"),
                     "sample_rate": 48000, "rendered_utc": late.get("rendered_utc"), "physics": late.get("physics") or [], **identities["ours"]},
            # each drum's head tension was set from this same stroke (source.json's caveat), so it is no grade (MB 27665 Q1)
            "real": {"reference_id": g["real"]["file"], "segment_s": None, **SALAMANDER, **identities["real"],
                     "file": f"{g['real']['file']}.wav" + (", the recording the head tension was tuned to" if pid in TUNED_DRUMS else "")},
            "no_reference": None, "refused": None,
            "f0_hz": {"ours": d["fundamental_hz"]["ours"], "real": d["fundamental_hz"]["real"]},
            "metrics": [], "tally": None, "history": [],
            "compare": {"decay_ms": d.get("decay_ms") if (d.get("decay_ms") or {}).get("method") else None,
                        "descriptors": {k: {"ours": v["ours"], "real": v["real"], "note": v["note"]} for k, v in d.items()
                                        if k in ("centroid_hz", "above_1k_pct", "above_4k_pct")},
                        "balance_gap_db": d["balance_gap_db"]["rms_gap_db"], "ruler": g["ruler"],
                        "caveat": src.get("caveat", KIT_FITTED_CAVEAT)},
        })
    return out


def kit_decay_evidence(kit: Path) -> list[dict]:
    """Per-octave 20 dB decays of the kit renders against their Salamander strokes (kitdecays.py), drums and cymbals
    apart so each chart keeps one colour per piece."""
    try:
        d = json.loads((kit / "grade" / "data" / "decays.json").read_text())
        src = json.loads((kit / "source.json").read_text())
    except (OSError, json.JSONDecodeError):
        return []
    cymbal = lambda p: p["id"].startswith(("hihat", "crash", "ride"))  # noqa: E731
    how = ("Time for each octave band to fall 20 dB after its peak. Grey dots are two strokes of the real one at the same "
           "dynamic. A triangle means the render was still ringing when the excerpt ended, so its value is a lower bound: "
           "the time from the band's peak to the end of the excerpt. ")
    charts = (
        # a kit whose renders carry a sourced loss term says so in source.json's "drum_loss"
        ("Drum decay per octave band: renders against recordings", lambda p: not cymbal(p),
         how + src.get("drum_loss", "The heads' film and edge loss enter these renders as a stated unknown (zero). No "
                       "measurement of a drumhead's edge, hoop or shell loss has been found, and fitting one to these "
                       "recordings is not allowed, so the drums ring longer than the real ones.")),
        ("Cymbal decay per octave band: renders against recordings", cymbal,
         how + "The cymbals' loss is still each preset's declared decay time at 500 Hz and 10 kHz, an estimate rather than "
               "material data; lane .372 is replacing it with the felt clamp and air loss from data."),
    )
    out = []
    for title, keep, caption in charts:
        pieces = [{"piece": p["id"], "what": f"{p['title']}; recording {p['real']['id']}, excerpt {p['duration_s']} s",
                   "render_decays": p["ours"], "references": [p["real"], p["real_again"]]} for p in d["pieces"] if keep(p)]
        if pieces:
            out.append({"kind": "band-decays", "title": title, "bands_hz": d["bands_hz"], "pieces": pieces, "caption": caption,
                        "source": f"kitdecays.py on renders at commit {kit_commit(src, 'groove')} and the Salamander Drumkit overheads ({d['method']})"})
    return out


def load_committed_grade_ledger(ref: str) -> tuple[dict[str, dict], dict[str, dict]]:
    """Load committed `data/instruments/grade-ledger.jsonl` and `held-out-notes.json`.

    Reads from `ref` via `git show` first, falling back to the repository working tree
    so local verification works before pushing to `origin/main`.
    """
    def read_repo_file(rel: str) -> str | None:
        raw = None if ref == "WORKTREE" else git_show(ref, rel)
        if raw is not None:
            return raw.decode("utf-8")
        p = REPO / rel
        return p.read_text(encoding="utf-8") if p.is_file() else None

    ledger_text = read_repo_file("data/instruments/grade-ledger.jsonl")
    splits_text = read_repo_file("data/instruments/held-out-notes.json")
    if not ledger_text:
        return {}, {}
    rows = [json.loads(line) for line in ledger_text.splitlines() if line.strip()]
    # Mirror the site's snare/kit split so kit/snare* rows count on the snare card,
    # never double-counted in index.json totals.
    site_rows = []
    for row in rows:
        if row.get("family") == "kit" and str(row.get("note_id", "")).startswith("snare"):
            site_rows.append({**row, "family": "snare"})
        else:
            site_rows.append(row)
    splits = json.loads(splits_text).get("families", {}) if splits_text else {}
    if "kit" in splits and "snare" not in splits:
        kit_tuned = [n for n in splits["kit"].get("tuned", []) if not n.startswith("snare")]
        kit_held = [n for n in splits["kit"].get("held_out", []) if not n.startswith("snare")]
        snare_tuned = [n for n in splits["kit"].get("tuned", []) if n.startswith("snare")]
        snare_held = [n for n in splits["kit"].get("held_out", []) if n.startswith("snare")]
        splits = {
            **splits,
            "kit": {**splits["kit"], "tuned": kit_tuned, "held_out": kit_held},
            "snare": {"tuned": snare_tuned, "held_out": snare_held,
                      "development_history": {n: why for n, why in splits["kit"].get("development_history", {}).items()
                                              if n.startswith("snare")}},
        }
    return gl.summarize_ledger(site_rows, splits), splits


def judge(pairs: list[dict], status: dict | None, ledger_summary: dict | None = None) -> dict:
    pairs = [p for p in pairs if not p.get("shared")]  # counted on the card it is shared from
    graded = [p for p in pairs if p["kind"] == "graded"]
    listening = [p for p in pairs if p["kind"] == "listening"]
    refused = [p for p in pairs if p["kind"] == "refused"]
    counts = {"graded": len(graded), "listening": len(listening), "refused": len(refused),
              "compared": sum(p["kind"] == "compared" for p in pairs),
              "reference_only": sum(p["kind"] == "reference-only" for p in pairs)}
    li = sum(p["tally"]["loose"]["inside"] for p in graded)
    lo = sum(p["tally"]["loose"]["outside"] for p in graded)
    si = sum(p["tally"]["strict"]["inside"] for p in graded)
    so = sum(p["tally"]["strict"]["outside"] for p in graded)
    counts.update(inside=li, outside=lo, strict_inside=si, strict_outside=so)
    if ledger_summary is not None and ledger_summary["all"]["notes"] > 0:
        # Bead .12.4: family badges and tuned/held-out counts come from committed ledger rows.
        all_s = ledger_summary["all"]
        counts.update(
            graded=all_s["notes"],
            inside=all_s["inside"],
            outside=all_s["outside"],
            strict_inside=all_s["strict_inside"],
            strict_outside=all_s["strict_outside"],
        )
        badge = ledger_summary["badge"]
        return {
            "badge": badge,
            "label": BADGE_LABEL[badge],
            "counts": counts,
            "blocked": (status or {}).get("blocked"),
            "source": "committed-grade-ledger",
            "ledger": {
                "tuned": ledger_summary["tuned"],
                "held_out": ledger_summary["held_out"],
                "variants_kept": ledger_summary["variants_kept"],
                "variants_superseded": ledger_summary["variants_superseded"],
                "variants_dropped": ledger_summary["variants_dropped"],
                "held_out_notes": ledger_summary["held_out_notes"],
            },
        }
    if not graded:
        if listening:
            badge = "listening"
        elif refused or counts["compared"]:
            badge = "ungraded"
        else:
            badge = "none"
    elif li + lo == 0:
        badge = "ungraded"
    else:
        missing = sum(p["tally"]["strict"]["no_ruler"] for p in graded)
        badge = gl.badge_from_counts(len(graded), li, lo, si, so, missing)
    return {"badge": badge, "label": BADGE_LABEL[badge], "counts": counts, "blocked": (status or {}).get("blocked")}


def derived_summary(counts: dict, n_extras: int, n_fixtures: int, n_refs: int) -> str:
    """A factual stand-in for families the program's status file does not describe: what is on record, nothing more."""
    plural = lambda n, word: f"{n} {word}{'' if n == 1 else 's'}"  # noqa: E731
    facts = []
    if counts["graded"]:
        measured = counts["inside"] + counts["outside"]
        facts.append(f"{plural(counts['graded'], 'note')} graded against a recording ({counts['inside']} of {measured} measures inside the real spread)")
    if counts["listening"]:
        facts.append(f"{plural(counts['listening'], 'listening pair')} not graded")
    if counts["refused"]:
        facts.append(f"{plural(counts['refused'], 'render')} the grader refused")
    if counts.get("compared"):
        facts.append(f"{plural(counts['compared'], 'piece')} compared with a recording, not graded")
    if n_extras:
        facts.append(f"{plural(n_extras, 'other render')} not graded")
    if n_fixtures:
        facts.append(f"{plural(n_fixtures, 'listening fixture')} from before the 2026-10-21 pivot")
    if n_refs:
        facts.append(f"{plural(n_refs, 'screened reference recording')}")
    on_record = "; ".join(facts) if facts else "nothing yet"
    return f"The program's status file does not describe this family yet. On record: {on_record}."


# ------------------------------------------------------------------ references
def build_references(refs: dict, mirror: Path, media: Media) -> dict[str, list[dict]]:
    lic = {l["id"]: l for l in refs.get("licences", [])}
    out: dict[str, list[dict]] = defaultdict(list)
    for f in refs["files"]:
        # Archive members carry no licence or author of their own: every clip is credited from its file `f`.
        for clips in [f.get("clips") or []] + [m.get("clips") or [] for m in f.get("members") or []]:
            for c in clips:
                if c.get("status") != "VALID":
                    continue
                src = mirror / "u4" / "clips" / c["family"] / f"{c['id']}.wav"
                rel = media.audio(src, f"audio/refs/{c['family']}/{c['id']}")
                if rel is None:
                    continue
                L = lic.get(f.get("licence"), {})
                info = wav_info(src)
                out[c["family"]].append({
                    "id": c["id"], "note": c.get("note"), "piece": c.get("piece"), "dynamic": c.get("dynamic"),
                    "kind": c.get("kind"), "audio": rel, "duration_s": info.get("duration_s"),
                    "rate": info.get("rate"), "channels": info.get("channels"),
                    "instrument": f.get("instrument"), "source": f.get("id"),
                    "url": f.get("source_page") or f.get("url"), "author": f.get("author"),
                    "licence": L.get("name", f.get("licence")), "licence_id": f.get("licence"),
                    "licence_url": L.get("url"), "licence_notes": L.get("notes"),
                    "credit": L.get("credit") or (UIOWA_CREDIT if f.get("licence") == "uiowa-mis" else None),
                })
    for fam in out:
        out[fam].sort(key=lambda c: (note_key(c.get("note")), c.get("dynamic") or "", c["id"]))
    return out


NOTE_RE = re.compile(r"^([A-G])([#b]?)(-?\d)")


def note_key(n):
    m = NOTE_RE.match(n or "")
    if not m:
        return (99, n or "")
    semis = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]
    return (int(m.group(3)) * 12 + semis, n)


# ------------------------------------------------------------------ beads and history
def load_all_beads_index() -> dict[str, dict]:
    """Every non-tombstone bead in .beads/issues.jsonl keyed by id (for provenance/tracking links)."""
    path = REPO / ".beads" / "issues.jsonl"
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("status") == "tombstone" or not d.get("id"):
                continue
            out[d["id"]] = d
    return out


def load_beads() -> list[dict]:
    path = REPO / ".beads" / "issues.jsonl"
    beads = []
    with open(path) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "instrument-realism" in d.get("id", "") or "irp" in (d.get("labels") or []):
                if d.get("status") == "tombstone":
                    continue
                beads.append(d)
    return beads


def word_re(words: list[str]) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(words) + r")\b", re.I)


def blockers(beads_by_id: dict, bid: str) -> set[str]:
    """Transitive prerequisites: the beads that block bid, and theirs."""
    seen, stack = set(), [bid]
    while stack:
        b = beads_by_id.get(stack.pop())
        for dep in (b or {}).get("dependencies") or []:
            if dep.get("type") == "blocks" and dep.get("issue_id") == b["id"]:
                x = dep.get("depends_on_id")
                if x and x not in seen and x in beads_by_id:
                    seen.add(x)
                    stack.append(x)
    return seen


MILESTONE_RE = re.compile(r"\bM-([A-Z]+)(?:-(QP\d|Q\d)|(0))\b")
GATE_TEXT = {"QP1": "Passive chain + speaks", "Q2": "Recognisable", "Q3": "Inside the ruler", "Q4": "Blind tests",
             "Q5": "Phrases", "0": "First audible baseline"}


def milestones_for(labels: list[str], beads: list[dict], beads_by_id: dict) -> list[dict]:
    out = []
    for b in beads:
        if not set(labels) & set(b.get("labels") or []):
            continue
        m = MILESTONE_RE.search(b.get("title", ""))
        if not m:
            continue
        gate = m.group(2) or m.group(3)
        pre = blockers(beads_by_id, b["id"])
        st = Counter(beads_by_id[x]["status"] for x in pre)
        out.append({"id": b["id"], "code": f"M-{m.group(1)}-{gate}" if m.group(2) else f"M-{m.group(1)}0", "gate": gate,
                    "gate_text": GATE_TEXT.get(gate, gate),
                    "title": re.sub(r"^\[IRP\]\s*", "", b["title"]), "status": b["status"], "closed_at": b.get("closed_at"),
                    "prereq": {"total": len(pre), "closed": st.get("closed", 0), "in_progress": st.get("in_progress", 0),
                               "open": st.get("open", 0) + st.get("blocked", 0)}})
    order = ["0", "QP1", "Q2", "Q3", "Q4", "Q5"]
    out.sort(key=lambda x: (x["code"].split("-")[1] if x["code"].count("-") > 1 else x["code"], order.index(x["gate"]) if x["gate"] in order else 9))
    return out


def load_commits(ref: str) -> list[dict]:
    # a bare date in --since means that day at the current time of day, so the boundary moved with each build's hour
    raw = git("log", ref, f"--since={PROGRAM_START} 00:00:00 +0000", "--format=%h%x1f%at%x1f%s%x1e").decode(errors="replace")
    out = []
    for rec in raw.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        sha, stamp, subject = (rec.split("\x1f") + ["", ""])[:3]
        when = datetime.fromtimestamp(int(stamp), timezone.utc).strftime("%Y-%m-%d %H:%M")
        tags = re.findall(r"\[(frankensim-[\w.-]+)\]", subject)
        kind = re.match(r"^(\w+)(?:\(([^)]*)\))?!?:", subject)
        out.append({"sha": sha, "when": when, "date": when[:10], "subject": re.sub(r"\s*\[frankensim-[\w.-]+\]", "", subject).strip(),
                    "beads": tags, "type": kind.group(1) if kind else "other", "scope": (kind.group(2) or "") if kind else ""})
    return out


# ------------------------------------------------------------------ qualification evidence (committed tables)
def m30_curves(rows: list[dict]) -> list[dict]:
    """Index by pressure. Keep the 40-reed means separate from the individual flow traces."""
    reeds = ("R02", "R05", "R06", "R07")
    means = {("8.4", "aeraulic_section"): ("area", "mm2"),
             ("8.5", "tip_deflection_left_sensor"): ("left", "mm"),
             ("8.5", "tip_deflection_right_sensor"): ("right", "mm")}
    curves = {1.750 + i / 8: dict(psi_mm=1.750 + i / 8, flows={reed: [None] * 71 for reed in reeds},
                                  means={key: [None] * 71 for key, _ in means.values()}) for i in range(7)}
    for row in rows:
        if row["figure"] not in ("4.12", "8.4", "8.5"):
            continue
        position, reed = float(row["psi_mm"]), row["reed"]
        p, value = float(row["x_value"]), float(row["y_value"])
        if position not in curves or not 0 <= p <= 14 or p != round(p * 5) / 5 or not math.isfinite(value):
            raise ValueError(f"Invalid M30 sample: {row}")
        if row["figure"] == "4.12":
            if row["y_quantity"] != "volume_flow" or reed not in reeds or value < 0:
                raise ValueError(f"Invalid M30 flow: {row}")
            samples, unit, error = curves[position]["flows"][reed], "cm3/s", 0.01
        else:
            metric = row["figure"], row["y_quantity"]
            if reed != "average-40-break-in" or metric not in means:
                raise ValueError(f"Unexpected M30 population: {row}")
            key, unit = means[metric]
            samples, error = curves[position]["means"][key], 0.0001
        if ((row["x_quantity"], row["x_unit"], row["y_unit"]) != ("pressure_drop", "kPa", unit)
                or (float(row["x_read_error"]), float(row["y_read_error"])) != (0.001, error)):
            raise ValueError(f"Unexpected M30 axes or reading bounds: {row}")
        index = round(p * 5)
        if samples[index] is not None:
            raise ValueError(f"Duplicate M30 sample: {row}")
        samples[index] = value
    if any(all(v is None for v in samples) for group in curves.values()
           for kind in ("flows", "means") for samples in group[kind].values()):
        raise ValueError("Missing M30 reed or lip setting")
    return list(curves.values())


def clarinet_machines(ref: str) -> list[dict]:
    out = []
    path = "data/instruments/descriptions/clarinet/validation/taillard2018-exciter-static.tsv"
    raw = git_show(ref, path)
    if raw:
        out.append(dict(kind="reed-flow", title="How much air passes through each reed?", source=path,
                        caption="Four cane reeds on a Vandoren M30. Change the silicone lip position and "
                                "compare the static flow at the same pressure drop across each reed. "
                                "Gaps mark missing readings. These curves cannot predict when a note starts.",
                        curves=m30_curves(tsv_rows(raw.decode()))))
    path = "data/instruments/descriptions/players/reed-lip-force-gaillard-2024.tsv"
    raw = git_show(ref, path)
    if raw:
        rows = tsv_rows(raw.decode())
        stats = []
        for quantity, unit, label in [("section_at_rest_S00", "mm2", "Rest area (mm²)"),
                                      ("linear_reed_closing_force_FM", "N", "Linear force intercept (N)")]:
            values = []
            for table, group, n in [("T1", "one-reed-mounted-10-times", "1"), ("T2", "vandoren-v12-strength-3", "50")]:
                row, = [r for r in rows if r["table"] == table and r["quantity"] == quantity]
                mean, sd = float(row["mean"]), float(row["sd"])
                if ((row["set"], row["n_reeds"], row["unit"]) != (group, n, unit)
                        or not 0 < mean < math.inf or not 0 < sd < math.inf):
                    raise ValueError(f"Unexpected BD4 measurement: {row}")
                values.append([mean, sd])
            stats.append(dict(label=label, values=values))
        out.append(dict(kind="reed-force", title="Remounting one reed or changing reeds?", source=path,
                        caption="A separate Vandoren BD4 rig measured the channel under a silicone lip. "
                                "Compare ten mountings of one reed with 50 Vandoren V12 strength 3 reeds. "
                                "Each value shows the mean ± one standard deviation. The force intercept "
                                "comes from a linear fit and does not measure actual closure.", stats=stats))
    return out


ACOUSTIC_PATH = "data/vv-corpus/acoustic/acoustic-v1.tsv"


def machine_references(ref: str, overlay: bool) -> tuple[dict, dict | None]:
    local = REPO / ACOUSTIC_PATH
    raw = local.read_bytes() if overlay and local.is_file() else git_show(ref, ACOUSTIC_PATH)
    catalog = tsv_rows(raw.decode()) if raw else []
    gaps = {}
    # In absence rows the formula, source and license columns hold what,
    # why and unblocks. X-Rc1 and X-Bw0 feed the corresponding QP1 gates.
    for row in catalog:
        if row["family"] == "absence" and row["status"] == "absent-hunt":
            gate = row["license"]
            if gate in ("X-Rc1", "X-Bw0") or gate.endswith("-QP1"):
                code = {"X-Rc1": "M-RC-QP1", "X-Bw0": "M-VN-QP1"}.get(gate, gate)
                gaps.setdefault(code, []).append(dict(id=row["case_id"], gate=gate,
                                                       what=row["formula"], why=row["source"]))
    rows = [r for r in catalog if r["case_id"].startswith("acoustic-tl5-")]
    if not rows:
        return gaps, None  # Historical refs predate these experiments.
    areas = []
    for reed in ("classic-cane", "jazz-cane", "classic-synthetic", "american-synthetic"):
        row, = [r for r in rows if r["case_id"] == "acoustic-tl5-" + reed]
        fields = (row["family"], row["level"], row["metric"], row["status"])
        key, _, tolerance = row["acceptance"].partition("=")
        area, spread = float(row["reference_value_si"]), float(tolerance)
        if (fields != ("machine-player", "published-experiment", "equivalent-reed-area", "reference-only")
                or key != "rtol" or not 0 < area < math.inf or not 0 < spread < 1):
            raise ValueError(f"Unexpected TL5 measurement: {row}")
        areas.append(dict(reed=reed.replace("-", " ").capitalize(), area_m2=area, spread=spread))
    return gaps, dict(kind="tenor-area", title="Tenor reference · lip force and pressure", source=ACOUSTIC_PATH,
                      areas=areas, caption="This experiment used a Vandoren TL5 tenor mouthpiece with a silicone lip "
                      "3.5 mm from the tip. It provides no grade for the alto here. Each cut has its own equivalent "
                      "area Aᵣ. The lip adds F/Aᵣ to the pressure drop during quasi-static opening.")


def violin_body_modes(ref: str) -> dict | None:
    base = "data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/"
    pre, outc = git_show(ref, base + "body-mode-preregistration.tsv"), git_show(ref, base + "body-mode-outcome.tsv")
    if not pre or not outc:
        return None
    bands = [row for row in tsv_rows(pre.decode()) if row.get("quantity") == "frequency"]
    rows = tsv_rows(outc.decode())
    runs: dict[str, dict] = {}
    for row in rows:
        run = runs.setdefault(row["run"], {"run": row["run"], "modes": {}})
        f = row.get("candidate_f_hz")
        run["modes"][row["id"]] = {"f_hz": r(float(f), 2) if f not in (None, "", "none") else None,
                                   "outcome": row.get("registered_rule_outcome"), "note": row.get("note", "")}
    return {"kind": "body-modes", "title": "il Cannone body modes against the pre-registered bands",
            "source": base + "body-mode-outcome.tsv",
            "caption": "Each run of the assembled shell body (plates, ribs, bass bar, soundpost, enclosed air) is a row; each "
                       "registered mode is placed where the identification rules found it. The shaded bands are the "
                       "pre-registered ranges for finished violins (with neck and strings); runs whose name starts with "
                       "'cracked' used a superseded table.",
            "bands": [{"id": b["id"], "lo": float(b["lo"]), "hi": float(b["hi"])} for b in bands],
            "runs": list(runs.values())}


def monochord_series(ref: str, rows: list[dict]) -> list[dict]:
    """Pair the archived sweep with the matching bowing-machine fits. Never fill gaps between hits."""
    base = "data/instruments/descriptions/violin/schoonderwaldt2008-monochord-"
    limits = tsv_rows(git("show", f"{ref}:{base}limits.tsv").decode())
    sources = tsv_rows(git("show", f"{ref}:{base}sources.tsv").decode())
    # Table VII gives standard errors on the fitted coefficients in mN.
    errors = {}
    for src in sources:
        if src["quantity"] in ("measured_c_lower", "measured_c_upper"):
            error, sep, _ = src["note"].removeprefix("+- ").partition(" mN (standard error)")
            if not sep or src["unit"] != "mN":
                raise ValueError(f"Missing monochord coefficient uncertainty: {src}")
            errors[src["scope"], src["quantity"]] = float(error) / 1000

    names = {"D": "D · wound", "E-ei0": "E · flexible", "E-eisteel": "E · steel stiffness"}
    series = []
    ladder = None
    matched = set()
    for fit in limits:
        variant = fit["card"].removeprefix(Path(base).name)
        beta = float(Fraction(fit["beta"]))
        speed = float(fit["speed_m_s"])
        key = (fit["card"], beta, speed)
        if key in matched:
            raise ValueError(f"Duplicate monochord comparison: {key}")
        matched.add(key)
        # The JSONL writes 1/11 as 0.0909090909. Match before display rounding.
        points = sorted((p for p in rows if p["card"] == fit["card"] and p["speed"] == speed
                         and math.isclose(p["beta"], beta, rel_tol=0, abs_tol=5e-11)),
                        key=lambda p: p["force_n"])
        forces = [p["force_n"] for p in points]
        if ladder is None:
            ladder = forces
        if len(forces) != int(fit["points"]) or len(set(forces)) != len(forces) or forces != ladder:
            raise ValueError(f"Unmatched monochord force ladder for {variant} at {fit['beta']}")
        for p in points:
            p["slip_match"] = (p["cls"] == "playable" and p["slip"] is not None
                               and abs(p["slip"] - p["beta"]) <= 0.25 * p["beta"])
        string = variant.split("-")[0]
        series.append(dict(label=names[variant], beta=fit["beta"], points=points,
                           low=float(fit["measured_f_min_n"]), high=float(fit["measured_f_max_n"]),
                           low_se=errors[string, "measured_c_lower"] / beta**2,
                           high_se=errors[string, "measured_c_upper"] / beta))
    if sum(len(s["points"]) for s in series) != len(rows):
        raise ValueError("Unmatched monochord card or bow position")
    return series


def bowed_sweeps(ref: str, fid: str) -> list[dict]:
    out = []
    for path in git_ls(ref, f"data/instruments/grades/{fid}/"):
        if "bowed-card-sweep" not in path or not path.endswith(".jsonl"):
            continue
        rows = []
        for line in (git_show(ref, path) or b"").decode().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("summary"):
                continue
            rows.append({"card": Path(d["card"]).stem, "beta": d["beta"], "force_n": d["force_n"], "speed": d["speed_m_s"],
                         "slip": d.get("slip_fraction"), "cls": d.get("class"), "peak_hz": r(d.get("peak_hz"), 2),
                         "f1_hz": d.get("f1_hz"), "sweep": d.get("sweep")})
        if rows and Path(path).name == "bowed-card-sweep-monochord-6f2e42ec7.jsonl":
            out.append({"kind": "bowed-sweep", "title": "Bow force on a monochord", "source": path,
                        "caption": "A bowing machine drove one string at a time on a rigid support. Compare the D string "
                                   "and two models of the same E string, one flexible and one with assumed steel bending "
                                   "stiffness. The simulation omits torsion and uses the same damping ratio at every mode.",
                        "series": monochord_series(ref, rows)})
        elif rows:
            out.append({"kind": "bowed-sweep", "title": f"Bow force sweep ({Path(path).stem.replace('bowed-card-sweep', '').strip('-') or 'main'})",
                        "source": path, "caption": "Each point is a simulation at one bow force. Colour shows the detector’s "
                        "classification. A playable result alone does not establish Helmholtz motion.", "rows": rows})
    return out


def bars_before_after(ref: str) -> dict | None:
    rows = []
    for name in ("bar-s1-before", "bar-s1-after"):
        raw = git_show(ref, f"data/instruments/grades/bars/{name}.json")
        if not raw:
            continue
        d = json.loads(raw.decode().replace("NaN", "null"))
        dist = d.get("distance") or {}
        rows.append({"name": name, "label": d.get("label"), "target": d.get("target"),
                     "ours_f0": r(d.get("ours_f0"), 2), "real_f0": r((d.get("real") or {}).get("f0"), 2),
                     "distance": {k: r(v, 3) for k, v in dist.items() if isinstance(v, (int, float))}})
    if not rows:
        return None
    return {"kind": "before-after", "title": "Xylophone bar: before and after the 3-D designed undercut",
            "source": "data/instruments/grades/bars/", "caption": "Grader distances of one bar note (Db5) against the "
            "University of Iowa recording, before and after the bar was modelled as a 3-D designed undercut with material "
            "contact. Smaller is closer.", "rows": rows}


def claims_for(claims: list[dict], fillings: list[str]) -> list[dict]:
    out = []
    for c in claims:
        if c.get("filling") in fillings:
            out.append({"filling": c.get("filling"), "image": c.get("image"), "qoi": c.get("qoi"), "gate": c.get("gate"),
                        "exactness": c.get("exactness"), "live_default": c.get("live_default"),
                        "evidence": [e.get("ref") for e in c.get("evidence") or []][:6]})
    return out


# Mapping from explorer family ids to data/instruments/provenance-table.json keys.
PROVENANCE_ALIASES: dict[str, tuple[set[str], str]] = {
    "piano": ({"grand-piano", "piano"}, "piano"),
    "kit": ({"drum-kit", "kit"}, "drum-kit"),
    "snare": ({"drum-kit", "snare"}, "drum-kit"),
}
NON_MEASURED_PROVENANCE_CLASSES = {"borrowed-from-specimen", "hand-set", "fitted-to-recording"}
# Drum-kit rows that apply solely to cymbals/hi-hat and should not appear on the snare family page.
SNARE_EXCLUDED_KIT_PARAMETERS = {
    "preset_ride_20_thicknesses_t60_and_hihat_rim_waviness_loss",
    "bronze_rim_friction_0.6",
}


def _entry_matches_family(entry: dict, fid: str) -> bool:
    instruments, _ = PROVENANCE_ALIASES.get(fid, ({fid}, fid))
    if entry.get("instrument") not in instruments:
        return False
    if fid == "snare" and entry.get("parameter") in SNARE_EXCLUDED_KIT_PARAMETERS:
        return False
    return True


def load_provenance_table(ref: str, worktree_overlay: bool) -> dict:
    wt = REPO / "data/instruments/provenance-table.json"
    if worktree_overlay and wt.is_file():
        return json.loads(wt.read_text(encoding="utf-8"))
    raw = git_show(ref, "data/instruments/provenance-table.json")
    return json.loads(raw.decode("utf-8")) if raw else {}


def _bead_summary(beads_by_id: dict[str, dict], bead_id: str | None) -> dict | None:
    if not bead_id:
        return None
    b = beads_by_id.get(bead_id)
    if not b:
        return {"id": bead_id, "status": None, "title": None}
    return {"id": bead_id, "status": b.get("status"), "title": re.sub(r"^\[IRP\]\s*", "", b.get("title") or "")}


def provenance_for(table: dict, fid: str, beads_by_id: dict[str, dict]) -> dict:
    _, mismatch_fam = PROVENANCE_ALIASES.get(fid, ({fid}, fid))
    mismatch = next(
        (m for m in table.get("specimen_mismatches") or [] if m.get("family") == mismatch_fam),
        None,
    )
    mismatch_out = None
    if mismatch:
        tb = _bead_summary(beads_by_id, mismatch.get("tracking_bead"))
        mismatch_out = {
            "family": mismatch.get("family"),
            "modelled_specimen": mismatch.get("modelled_specimen"),
            "recorded_specimen": mismatch.get("recorded_specimen"),
            "unknowns_path": mismatch.get("unknowns_path"),
            "tracking_bead": mismatch.get("tracking_bead"),
            "tracking_bead_status": tb["status"] if tb else None,
            "tracking_bead_title": tb["title"] if tb else None,
        }
    entries_out = []
    for e in table.get("entries") or []:
        if not _entry_matches_family(e, fid):
            continue
        rb = _bead_summary(beads_by_id, e.get("replacement_bead"))
        entries_out.append({
            "instrument": e.get("instrument"),
            "parameter": e.get("parameter"),
            "card_path": e.get("card_path"),
            "provenance_class": e.get("provenance_class"),
            "source": e.get("source"),
            "replacement_bead": e.get("replacement_bead"),
            "replacement_bead_status": rb["status"] if rb else None,
            "replacement_bead_title": rb["title"] if rb else None,
        })
    counts = dict(sorted(Counter(e["provenance_class"] for e in entries_out if e.get("provenance_class")).items()))
    return {
        "schema": table.get("schema"),
        "updated_utc": table.get("updated_utc"),
        "specimen_mismatch": mismatch_out,
        "entries": entries_out,
        "counts": counts,
    }


def build_provenance_site_doc(table: dict, beads_by_id: dict[str, dict]) -> dict:
    by_family = {}
    for fid, title, *_ in FAMILIES:
        p = provenance_for(table, fid, beads_by_id)
        if p["entries"] or p["specimen_mismatch"]:
            by_family[fid] = {"title": title, **p}
    entries = []
    for e in table.get("entries") or []:
        rb = _bead_summary(beads_by_id, e.get("replacement_bead"))
        fids = [fid for fid, *_ in FAMILIES if _entry_matches_family(e, fid)]
        entries.append({
            **e,
            "explorer_families": fids,
            "replacement_bead_status": rb["status"] if rb else None,
            "replacement_bead_title": rb["title"] if rb else None,
        })
    mismatches = []
    for m in table.get("specimen_mismatches") or []:
        tb = _bead_summary(beads_by_id, m.get("tracking_bead"))
        fids = [fid for fid, *_ in FAMILIES if m.get("family") == PROVENANCE_ALIASES.get(fid, ({fid}, fid))[1]]
        mismatches.append({
            **m,
            "explorer_families": fids,
            "tracking_bead_status": tb["status"] if tb else None,
            "tracking_bead_title": tb["title"] if tb else None,
        })
    return {
        "schema": table.get("schema"),
        "bead": table.get("bead"),
        "updated_utc": table.get("updated_utc"),
        "provenance_classes": list(table.get("provenance_classes") or []),
        "specimen_mismatches": mismatches,
        "entries": entries,
        "by_family": by_family,
    }


# ------------------------------------------------------------------ main
def newest_mirror() -> Path:
    mirrors = sorted(HOME_DATA.glob("mirror-*"))
    if not mirrors:
        raise SystemExit(f"no mirror in {HOME_DATA}; run tools/sync.sh first")
    return mirrors[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mirror", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HOME_DATA / "site")
    ap.add_argument("--ref", default="origin/main", help="git ref for committed tables and history (default origin/main)")
    ap.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    ap.add_argument("--phrases", type=Path, default=None,
                    help="a phrasekit output (phrases.json + WAV + webp); default the newest phrases-<UTC> next to the mirrors")
    ap.add_argument("--piano-restarts", metavar="embedded|BOARD.bin",
                    help="add fresh E4 controls using the original piano WASM and board (requires Node and NumPy)")
    ap.add_argument("--worktree-overlay", action="store_true",
                    help="prefer local status, provenance, grades, ranges and acoustic catalog over --ref")
    args = ap.parse_args()
    mirror = args.mirror or newest_mirror()
    # Every input below is optional when absent, so a mistyped path would build a site with no grades at all
    if not (mirror / "analysis").is_dir():
        raise SystemExit(f"{mirror} is not a mirror (no analysis/ in it); run tools/sync.sh or pass --mirror")
    if args.phrases is not None and not (args.phrases / "phrases.json").is_file():
        raise SystemExit(f"{args.phrases} has no phrases.json")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    media = Media(out)
    ref_sha = git("rev-parse", "--short=9", args.ref).decode().strip()
    log(f"mirror {mirror}\nrepo {REPO} at {args.ref} ({ref_sha})\nout {out}")

    refs = json.loads((git_show(args.ref, "data/instruments/references-screened.json") or b"{}").decode())
    claims_doc = json.loads((git_show(args.ref, "instrument-claims.json") or b"{}").decode() or "{}")
    claims = claims_doc.get("rows") or []
    provenance_table = load_provenance_table(args.ref, args.worktree_overlay)
    ledger_summaries, held_out_splits = load_committed_grade_ledger("WORKTREE" if args.worktree_overlay else args.ref)
    machine_gaps, tenor = machine_references(args.ref, args.worktree_overlay)
    ranges_path = "data/instruments/percussion-reference-ranges.json"
    ranges = ((REPO / ranges_path).read_bytes() if args.worktree_overlay and (REPO / ranges_path).is_file()
              else git_show(args.ref, ranges_path))
    kit_ranges = json.loads(ranges or b"{}").get("pieces", {})
    baseline_path = mirror / "analysis" / "cross-library-baseline.json"
    baseline = json.loads(baseline_path.read_text()).get("families", {}) if baseline_path.is_file() else {}
    beads = load_beads()
    beads_by_id = {b["id"]: b for b in beads}
    all_beads_by_id = load_all_beads_index()
    commits = load_commits(args.ref)
    references = build_references(refs, mirror, media)
    coverage = refs.get("coverage") or {}

    # Committed listening fixtures (August program), by family.
    fixtures: dict[str, list[dict]] = defaultdict(list)
    for stem, fid in LISTENING_FIXTURES.items():
        wav = git_show(args.ref, f"data/listening/{stem}.wav")
        if not wav:
            continue
        cache = out / "_cache" / f"{stem}.wav"
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists() or cache.read_bytes() != wav:
            cache.write_bytes(wav)
        receipt = (git_show(args.ref, f"data/listening/{stem}.listening-receipt") or b"").decode()
        prov = json.loads((git_show(args.ref, f"data/listening/{stem}.provenance.json") or b"{}").decode() or "{}")
        q = dict(l.split("\t", 1) for l in receipt.splitlines() if "\t" in l)
        last = git("log", "-1", "--format=%as", args.ref, "--", f"data/listening/{stem}.wav").decode().strip()
        fixtures[fid].append({"id": stem, "title": stem.replace("-", " "), "audio": media.audio(cache, f"audio/fixtures/{stem}"),
                              "question": q.get("question"), "verdict": q.get("verdict"), "date": last,
                              "era": "August 2026 listening fixture (before the 2026-10-21 first-principles pivot)",
                              "provenance": {k: prov.get(k) for k in ("fixture", "sample_rate", "git_sha", "command") if k in prov}})

    # Extra renders: ungraded violin, flute and timpani renders, and lanes' listening sets.
    extras: dict[str, list[dict]] = defaultdict(list)
    va = mirror / "renders" / "violin-assembled"
    for wav in sorted(va.glob("*.wav")) if va.is_dir() else []:
        title, era = violin_rung_label(wav)
        extras["violin"].append({"id": wav.stem, "title": title, "audio": media.audio(wav, f"audio/extra/violin/{wav.stem}"),
                                 "date": stamp_of(wav), "era": era})
    fl = mirror / "renders" / "flute-exterior"
    if fl.is_dir():
        for wav in sorted(fl.glob("*/*.wav")):
            extras["flute"].append({"id": wav.stem, "title": wav.stem, "audio": media.audio(wav, f"audio/extra/flute/{wav.stem}"),
                                    "date": stamp_of(wav), "era": f"Ungraded render with the flute's exterior body (commit {wav.parent.name[:9]})"})
    tp = mirror / "renders" / "timpani"
    for wav in sorted(tp.glob("*/*.wav")) if tp.is_dir() else []:
        extras["timpani"].append({"id": wav.stem, "title": "Kettle B, one strike (4 s)", "audio": media.audio(wav, f"audio/extra/timpani/{wav.stem}"),
                                  "date": stamp_of(wav), "era": f"timpani/render.sh at commit {wav.parent.name[:9]}: partial ratios checked "
                                                                "against the model's own coupled modes, not graded against a recording"})
    # A lane's listening set with its own record, renders/extras/<family>/<set>/extras.json:
    # {"era": "...", "items": [{"stem": "...", "title": "..."}]}, played in the record's order and never graded.
    # A/B sets add "group" (the heading they are listed under, first on the family's Listen tab), "before_label" and
    # "after_label", and per item "before" (the stem of the render it is heard against, played in lock-step) and "detail".
    # A set with "lead": true comes first in its family, so it is the one the start page opens (a retrim over the raw
    # all-in, say); the rest keep their path order.
    xd = mirror / "renders" / "extras"
    recs = [(rec, json.loads(rec.read_text())) for rec in sorted(xd.glob("*/*/extras.json"))] if xd.is_dir() else []
    recs.sort(key=lambda rd: (rd[0].parent.parent.name, not rd[1].get("lead")))
    for rec, doc in recs:
        fid = rec.parent.parent.name
        for it in doc["items"]:
            wav = rec.parent / f"{it['stem']}.wav"
            if not wav.is_file():
                sys.exit(f"{rec}: no {wav.name}")
            key = f"{rec.parent.name}-{it['stem']}"
            x = {"id": key, "title": it["title"], "audio": media.audio(wav, f"audio/extra/{fid}/{key}"),
                 "date": stamp_of(wav), "era": doc["era"]}
            if it.get("before"):
                bw = rec.parent / f"{it['before']}.wav"
                if not bw.is_file():
                    sys.exit(f"{rec}: no {bw.name}")
                x["before_audio"] = media.audio(bw, f"audio/extra/{fid}/{rec.parent.name}-{it['before']}")
                x["names"] = [doc.get("before_label", "Before"), doc.get("after_label", "After")]
            if it.get("detail"):
                x["detail"] = it["detail"]
            if doc.get("group"):
                x["group"] = doc["group"]
            extras[fid].append(x)

    # Every note a family can play today, joined into one phrase, then each note on its own.
    playable = mirror / "renders" / "playable"
    pitch_doc = json.loads((playable / "pitch.json").read_text()) if (playable / "pitch.json").is_file() else {}
    pitch = {(n["family"], n["stem"]): n for n in pitch_doc.get("notes") or []}
    pitch_table: dict[str, list[dict]] = {}
    pitch_sha: dict[str, str] = {}
    for fid, (title, stems) in PLAYABLE.items():
        d = playable / fid
        if not d.is_dir():
            continue
        if stems:
            notes = [d / f"{s}.wav" for s in stems if (d / f"{s}.wav").is_file()]
        else:
            notes = sorted(d.glob("hold-t*.wav"), key=lambda w: float(w.stem.removeprefix("hold-t").split("-p")[0]))
        if not notes:
            continue
        # each family's notes may come from a different commit: its own source.json first, then the set's
        src = d / "source.json" if (d / "source.json").is_file() else playable / "source.json"
        source = json.loads(src.read_text()) if src.is_file() else {}
        # identical_at: a later origin binary re-rendered one of these inputs and matched it byte for byte;
        # engine: what rendered them when it is not music_render (the assembled violin is the material_strings example)
        same = source.get("identical_at") or {}
        era = "Listening render, not graded: everything this family can play today" + (
            f" ({source.get('engine', 'music_render')} at commit {source['sha']}" + (
                f"; a note re-rendered at {same['sha']} on {same['date']} came out byte-identical" if same.get("sha") else "")
            + ")" if source.get("sha") else "")
        if source.get("sha"):
            pitch_sha[fid] = source["sha"]
        joined = out / "_cache" / "playable" / f"{fid}.wav"
        if join_wavs(notes, joined):
            missing = f", {len(stems) - len(notes)} not rendered" if stems and len(notes) < len(stems) else ""
            landed = pitch_summary([pitch.get((fid, w.stem)) or {} for w in notes])
            extras[fid].append({"id": "playable", "title": f"{title} ({len(notes)} notes joined{missing}{f'; {landed}' if landed else ''})",
                                "audio": media.audio(joined, f"audio/extra/{fid}/playable"), "date": stamp_of(notes[-1]), "era": era})
        for wav in notes:
            pm = pitch.get((fid, wav.stem)) or {}
            label = pm.get("target") or wav.stem
            heard = f": sounds {sounds_text(pm['sounds'])}" if pm.get("sounds") else ""
            # the two pitch trackers disagree and the reading of record misses the asked note: no single clear pitch. (When the
            # reading of record IS the asked note, the other tracker has taken a harmonic, as on the bowed bass's open strings.)
            alt = pm.get("sounds_alt") if not (pm.get("cents_off") is not None and abs(pm["cents_off"]) <= 50) else None
            if heard and alt:
                heard += f" (a second pitch tracker reads {sounds_text(alt)})"
            extras[fid].append({"id": f"playable-{wav.stem}", "title": f"Note {label}{heard}", "pitch": pm or None,
                                "audio": media.audio(wav, f"audio/extra/{fid}/playable-{wav.stem}"), "date": stamp_of(wav), "era": era})
            if pm:
                pitch_table.setdefault(fid, []).append({"label": label, "sounds_alt": alt,
                                                        **{k: pm.get(k) for k in ("target", "sounds", "f0_hz", "cents_off")}})

    # Phrases: scales, double stops, melodies, grooves and rows of notes, joined by phrasekit with a spectrogram and
    # every note's measured pitch.
    phrase_dir = args.phrases or max(HOME_DATA.glob("phrases-*"), default=None)
    phrases: dict[str, list[dict]] = defaultdict(list)
    if phrase_dir and (phrase_dir / "phrases.json").is_file():
        for p in json.loads((phrase_dir / "phrases.json").read_text())["phrases"]:
            if args.piano_restarts and p["family"] == "piano" and p["kind"] == "pedal":
                piano_restart(p, phrase_dir, media, args.piano_restarts)
            p["audio"] = media.audio(phrase_dir / p["audio"], f"audio/phrases/{p['id']}")
            p["map"] = media.image(phrase_dir / p["map"], f"img/phrases/{p['id']}.webp")
            if not (p["audio"] and p["map"]):
                log(f"phrase {p['id']}: no audio or map in {phrase_dir.name}, left out")
                continue
            control = {"jet-angle": "fixed", "pedal": "control", "sostenuto": "control", "silent-keys": "control",
                       "bow-motion": "control", "breath-motion": "control", "breath-release": "control",
                       "microphone": "control", "jet-drive": "control", "jet-length": "control",
                       "jet-width": "control", "mouth-loss": "control"}.get(p["kind"], "rest")
            p.pop("breath", None)  # The sampled commands live in the analysis.
            for clip in p.get("recorded_notes", []):
                clip["audio"] = media.audio(phrase_dir / clip["audio"], f"audio/phrases/{p['id']}-{clip['note']}")
            if p.get("piano") and p.get("control_audio"):
                control = "control"
            if p.get("bow_motion"):  # The sampled commands are in the analysis, keep the gallery index small.
                p["bow_motion"].pop("sim")
                p["bow_motion"].pop("control")
            key = f"{control}_audio"
            if control != "rest" or p.get(key):
                if p.get(key):
                    p[key] = media.audio(phrase_dir / p[key], f"audio/phrases/{p['id']}-{control}")
                if not p.get(key):
                    log(f"phrase {p['id']}: missing {control} control, left out")
                    continue
            if p.get("real"):
                p["real"]["audio"] = media.audio(phrase_dir / p["real"]["audio"], f"audio/phrases/{p['id']}-real")
                p["real"]["map"] = media.image(phrase_dir / p["real"]["map"], f"img/phrases/{p['id']}-real.webp")
                if not (p["real"]["audio"] and p["real"]["map"]):
                    p.pop("real")
            if p.get("ref"):  # the phrase rebuilt from real single-note recordings (analyze.py)
                p["ref"]["audio"] = media.audio(phrase_dir / p["ref"]["audio"], f"audio/phrases/{p['id']}-ref")
                p["ref"]["map"] = media.image(phrase_dir / p["ref"]["map"], f"img/phrases/{p['id']}-ref.webp")
                if not (p["ref"]["audio"] and p["ref"]["map"]):
                    p.pop("ref")
            an = phrase_dir / (p.pop("analysis", None) or f"{p['id']}.analysis.json")
            if an.is_file():
                (out / "phrase").mkdir(parents=True, exist_ok=True)
                (out / "phrase" / f"{p['id']}.json").write_text(an.read_text())
                p["analysis"] = f"phrase/{p['id']}.json"
            phrases[p["family"]].append(p)
        log(f"phrases {phrase_dir.name}: {sum(map(len, phrases.values()))}")
    if args.piano_restarts and not any(p.get("restart_audio") for p in phrases.get("piano", [])):
        raise SystemExit("--piano-restarts needs phrasekit's paired piano pedal performances")

    # Grading pairs: the analysis tree plus the piano pairs.
    pair_dirs: dict[str, list[tuple[str, Path, str]]] = defaultdict(list)
    adir = mirror / "analysis"
    for fam_dir in sorted(p for p in adir.iterdir() if p.is_dir()) if adir.is_dir() else []:
        for nd in sorted(p for p in fam_dir.iterdir() if p.is_dir() and (p / "pair.json").is_file()):
            pair_dirs[fam_dir.name].append((nd.name, nd, "analysis"))
    for out_dir in sorted((mirror / "piano-pairs").glob("out-*")):
        dyn = out_dir.name.split("-")[-1]
        for nd in sorted((out_dir / "piano").glob("*")):
            if (nd / "pair.json").is_file():
                pair_dirs["piano"].append((f"{nd.name}-{dyn}", nd, "piano-pairs"))

    families_index, family_docs = [], {}
    fam_beads_all: dict[str, set] = {}
    for fid, title, section, labels, fillings, words in FAMILIES:
        wt_status = REPO / f"data/instruments/descriptions/{fid}/status.json"
        if args.worktree_overlay and wt_status.is_file():
            status = json.loads(wt_status.read_text(encoding="utf-8"))
        else:
            status_raw = git_show(args.ref, f"data/instruments/descriptions/{fid}/status.json")
            status = json.loads(status_raw.decode()) if status_raw else None
        draft = HERE.parent / "status-drafts" / f"{fid}.json"  # a card awaiting its commit; it says so on the page
        if draft.is_file():
            status = json.loads(draft.read_text())
            if not status.get("draft"):
                sys.exit(f"{draft}: a status draft must say why it is not the committed card (its 'draft' field)")
        pairs = [p for p in (build_pair(fid, nid, nd, media, origin) for nid, nd, origin in pair_dirs.get(fid, [])) if p]
        if fid == "snare":  # the kit's graded snare strokes, on the kit's media paths
            pairs += [p for p in (build_pair("kit", nid, nd, media, origin) for nid, nd, origin in pair_dirs.get("kit", [])
                                  if nid.startswith("snare")) if p]
        pairs.sort(key=lambda p: ({"graded": 0, "compared": 1, "listening": 2, "refused": 3, "reference-only": 4}[p["kind"]], note_key(p["note"]), p["id"]))
        kit_dir = mirror / "kit" if (mirror / "kit").is_dir() else mirror / "kit9"  # mirrors before 2026-10-26T03:30Z
        if fid == "kit":
            pairs += kit_pairs(kit_dir, media)
            for p in pairs:
                if p["id"].removeprefix("kit9-").startswith("snare"):
                    p["shared"] = SHARED_SNARE
        elif fid == "snare":  # its own status card, with its two strokes from the kit grade; the kit page keeps them too
            pairs += [p for p in kit_pairs(kit_dir, media) if p["id"].startswith("kit9-snare")]
        fam_split = held_out_splits.get(fid) or {}
        fam_held = set(fam_split.get("held_out") or [])
        fam_tuned = set(fam_split.get("tuned") or [])
        for p in pairs:
            if p["id"] in fam_held:
                p["split"] = "held_out"
            elif p["id"] in fam_tuned:
                p["split"] = "tuned"
        verdict = judge(pairs, status, ledger_summaries.get(fid))
        if verdict["badge"] == "none" and (extras.get(fid) or fixtures.get(fid)):
            verdict.update(badge="ungraded", label=BADGE_LABEL["ungraded"])
        rx = word_re(words)
        fam_beads = {b["id"] for b in beads if set(labels) & set(b.get("labels") or []) or rx.search(b.get("title", ""))}
        fam_beads_all[fid] = fam_beads
        timeline = [c for c in commits if fam_beads & set(c["beads"]) or rx.search(c["subject"])]
        closes = [{"id": b["id"], "title": re.sub(r"^\[IRP\]\s*", "", b["title"]), "closed_at": b.get("closed_at"),
                   "reason": (b.get("close_reason") or "")[:400]}
                  for b in beads if b["id"] in fam_beads and b.get("status") == "closed" and b.get("closed_at")]
        closes.sort(key=lambda x: x["closed_at"], reverse=True)
        bead_status = Counter(beads_by_id[x]["status"] for x in fam_beads)
        ms = milestones_for(labels, beads, beads_by_id)
        for milestone in ms:
            if milestone["code"] in machine_gaps:
                milestone["machine_gaps"] = machine_gaps[milestone["code"]]
        evidence = []
        if fid == "clarinet":
            evidence += clarinet_machines(args.ref)
        if fid == "saxophone" and tenor:
            evidence.append(tenor)
        if fid == "violin":
            v = violin_body_modes(args.ref)
            if v:
                evidence.append(v)
        if section == "Bowed strings":
            evidence += bowed_sweeps(args.ref, fid)
        if fid == "xylophone":
            b = bars_before_after(args.ref)
            if b:
                evidence.append(b)
        if fid == "kit":
            evidence += kit_decay_evidence(kit_dir)
        base = baseline.get(fid)
        cov = coverage.get(fid) or {}
        doc = {
            "id": fid, "title": title, "section": section, "status": status, "verdict": verdict,
            "pairs": pairs, "references": references.get(fid, []),
            "reference_coverage": {"rows": cov.get("rows"), "valid": cov.get("valid"), "by_dynamic": cov.get("by_dynamic"),
                                   "failed_checks": cov.get("failed_checks")},
            "baseline": None if not base else {
                "source": (base.get("source") or {}).get("name"), "compared_with": base.get("compared_with"),
                "recordings": base.get("recordings"), "real": (base.get("real_recordings") or {}).get("loose"),
                "real_strict": (base.get("real_recordings") or {}).get("strict"),
                "ours": (base.get("our_renders_same_notes") or {}).get("loose"),
                "ours_strict": (base.get("our_renders_same_notes") or {}).get("strict")},
            "fixtures": fixtures.get(fid, []), "extras": extras.get(fid, []), "phrases": phrases.get(fid, []),
            "milestones": ms, "beads": dict(sorted(bead_status.items())), "closes": closes[:60],
            "timeline": timeline[:400], "timeline_total": len(timeline),
            "claims": claims_for(claims, fillings), "evidence": evidence,
            "provenance": provenance_for(provenance_table, fid, all_beads_by_id),
        }
        if fid in ("kit", "snare"):
            doc["kit_states"] = kit_states(fid, pairs, kit_ranges)
        doc["summary"] = (status or {}).get("summary")
        if not doc["summary"] and fid == "kit":
            # the kit has no status file; its render set describes itself in source.json's "summary"
            try:
                doc["summary"] = json.loads((kit_dir / "source.json").read_text()).get("summary")
            except (OSError, json.JSONDecodeError):
                pass
        doc["summary_derived"] = not doc["summary"]
        if doc["summary_derived"]:
            doc["summary"] = derived_summary(verdict["counts"], len(extras.get(fid, [])), len(fixtures.get(fid, [])),
                                             len(references.get(fid, [])))
        family_docs[fid] = doc
        last = max([c["date"] for c in timeline[:1]] + [p["history"][-1]["when"][:10] for p in pairs if p["history"]] or [None], key=lambda x: x or "")
        families_index.append({
            "id": fid, "title": title, "section": section, "badge": verdict["badge"], "label": verdict["label"],
            "counts": verdict["counts"], "blocked": verdict["blocked"],
            "ledger": verdict.get("ledger"),
            "summary": doc["summary"], "summary_derived": doc["summary_derived"],
            "renders": sum(p["kind"] in ("graded", "listening", "refused", "compared") and not p.get("shared")
                           for p in pairs) + len(extras.get(fid, [])) + len(fixtures.get(fid, [])),
            "references": len(references.get(fid, [])), "phrases": len(phrases.get(fid, [])),
            "milestones": [{"code": m["code"], "gate": m["gate"], "status": m["status"], "closed": m["prereq"]["closed"], "total": m["prereq"]["total"]} for m in ms],
            "commits": len(timeline), "last_activity": last,
            "baseline_real_inside": (doc["baseline"] or {}).get("real", {}).get("inside_fraction") if doc["baseline"] else None,
            "provenance": {
                "entries": len(doc["provenance"]["entries"]),
                "non_measured": sum(doc["provenance"]["counts"].get(c, 0) for c in NON_MEASURED_PROVENANCE_CLASSES),
                "specimen_mismatch": doc["provenance"]["specimen_mismatch"] is not None,
            },
        })

    # Program-wide process view.
    by_day = defaultdict(Counter)
    sec_of = {f[0]: f[2] for f in FAMILIES}
    fam_of_commit = defaultdict(set)
    for fid, doc in family_docs.items():
        for c in doc["timeline"]:
            fam_of_commit[c["sha"]].add(sec_of[fid])
    irp = [c for c in commits if any("instrument-realism" in t or t == "frankensim-o7qbp" for t in c["beads"])]
    for c in commits:
        secs = fam_of_commit.get(c["sha"])
        key = sorted(secs)[0] if secs and len(secs) == 1 else ("Several families" if secs else "Shared physics and tools")
        by_day[c["date"]][key] += 1
    closes_by_day = Counter((b.get("closed_at") or "")[:10] for b in beads if b.get("status") == "closed" and b.get("closed_at"))
    status_all = Counter(b["status"] for b in beads)
    process = {
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "ref": args.ref, "ref_sha": ref_sha,
        "since": PROGRAM_START, "commits_total": len(commits), "commits_irp": len(irp),
        "commits_by_day": [{"date": d, "by": dict(by_day[d])} for d in sorted(by_day)],
        "closes_by_day": [{"date": d, "n": closes_by_day[d]} for d in sorted(closes_by_day) if d >= PROGRAM_START],
        "beads": dict(sorted(status_all.items())), "beads_total": len(beads),
        "labels": dict(Counter(l for b in beads for l in b.get("labels") or [] if l in ("batch-pending", "rework", "owner-decision", "irp-milestone", "irp-data", "irp-experiment"))),
        "feed": [c for c in commits if c["type"] in ("feat", "fix", "data", "test", "perf")][:150],
        "sections": SECTIONS,
        # The grading method page: the score over time, the measures, the rulers' own check, and the pitch of every
        # note each family can play today.
        "program_score": score_history([(fid, p) for fid, doc in family_docs.items() for p in doc["pairs"] if not p.get("shared")]),
        "scores": {fid: pts for fid, doc in family_docs.items()
                   if (pts := score_history([(fid, p) for p in doc["pairs"] if not p.get("shared")]))},
        "titles": {fid: doc["title"] for fid, doc in family_docs.items()},
        "measures": measure_table(family_docs),
        "calibration": [{"id": fid, "title": doc["title"], "source": doc["baseline"]["source"],
                         "recordings": doc["baseline"]["recordings"], "real": doc["baseline"]["real"]["inside_fraction"],
                         "ours": (doc["baseline"]["ours"] or {}).get("inside_fraction")}
                        for fid, doc in family_docs.items() if doc["baseline"] and doc["baseline"].get("real")],
        "pitch": [{"id": fid, "title": family_docs[fid]["title"], "sha": pitch_sha.get(fid), "notes": rows}
                  for fid, rows in pitch_table.items() if fid in family_docs],
        "pitch_method": pitch_doc.get("method"),
    }
    # The decision log: the hand-written record next to this tool, plus the owner-decision beads as the tracker has them.
    log_path = HERE.parent / "decisions.json"
    decisions = json.loads(log_path.read_text()) if log_path.is_file() else {"entries": []}
    decisions["owner_beads"] = sorted(({"id": b["id"], "title": re.sub(r"^\[IRP\]\s*", "", b["title"]), "status": b["status"],
                                        "created": (b.get("created_at") or "")[:10], "closed": (b.get("closed_at") or "")[:10] or None,
                                        "reason": (b.get("close_reason") or "")[:600]}
                                       for b in beads if "owner-decision" in (b.get("labels") or [])),
                                      key=lambda b: (b["status"] == "closed", b["created"]))
    provenance_site = build_provenance_site_doc(provenance_table, all_beads_by_id)
    index = {
        "built_utc": process["built_utc"], "ref": args.ref, "ref_sha": ref_sha, "mirror": mirror.name,
        "sections": SECTIONS, "families": families_index,
        # Every A/B item (a new render heard against the current one), for the start page's "New physics" list.
        "ab": [{"family": fid, "key": f"x-{x['id']}", "title": x["title"], "group": x["group"], "date": x["date"]}
               for fid, *_ in FAMILIES for x in extras.get(fid, []) if x.get("before_audio")],
        # Per family, its newest renders graded against a recording: when, how many notes, and the physics they switched on
        # (in first-seen order), for the start page's "Latest renders" list. Newest family first. The card opens the note
        # whose render is the newest, the one its time names.
        "latest": sorted(({"family": fid, "key": max(new, key=lambda p: p["ours"]["rendered_utc"])["id"], "n": len(new),
                           "when": max(p["ours"]["rendered_utc"] for p in new),
                           "physics": list(dict.fromkeys(x for p in new for x in p["ours"]["physics"]))}
                          for fid, doc in family_docs.items()
                          if (new := [p for p in doc["pairs"] if p["ours"] and p["ours"].get("rendered_utc")])),
                         key=lambda x: x["when"], reverse=True),
        "totals": {
            "families": len(FAMILIES),
            "graded_notes": sum(f["counts"]["graded"] for f in families_index),
            "listening_notes": sum(f["counts"]["listening"] for f in families_index),
            "measures_inside": sum(f["counts"]["inside"] for f in families_index),
            "measures_outside": sum(f["counts"]["outside"] for f in families_index),
            "tuned_notes": sum((f.get("ledger") or {}).get("tuned", {}).get("notes", 0) for f in families_index),
            "tuned_inside": sum((f.get("ledger") or {}).get("tuned", {}).get("inside", 0) for f in families_index),
            "tuned_outside": sum((f.get("ledger") or {}).get("tuned", {}).get("outside", 0) for f in families_index),
            "held_out_notes": sum((f.get("ledger") or {}).get("held_out", {}).get("notes", 0) for f in families_index),
            "held_out_inside": sum((f.get("ledger") or {}).get("held_out", {}).get("inside", 0) for f in families_index),
            "held_out_outside": sum((f.get("ledger") or {}).get("held_out", {}).get("outside", 0) for f in families_index),
            "variants_superseded": sum((f.get("ledger") or {}).get("variants_superseded", 0) for f in families_index),
            "variants_dropped": sum((f.get("ledger") or {}).get("variants_dropped", 0) for f in families_index),
            "references": sum(f["references"] for f in families_index),
            "milestones_total": sum(len(f["milestones"]) for f in families_index),
            "milestones_closed": sum(m["status"] == "closed" for f in families_index for m in f["milestones"]),
            "beads_closed": status_all.get("closed", 0), "beads_total": len(beads),
            "commits": len(commits),
            "provenance_entries": len(provenance_site["entries"]),
            "provenance_bead_linked": sum(1 for e in provenance_site["entries"] if e.get("replacement_bead")),
            "specimen_mismatches": len(provenance_site["specimen_mismatches"]),
        },
    }

    failures = media.run(args.jobs)
    media.save_versions()
    (out / "family").mkdir(exist_ok=True)
    for fid, doc in family_docs.items():
        (out / "family" / f"{fid}.json").write_text(json.dumps(doc, separators=(",", ":")))
    (out / "process.json").write_text(json.dumps(process, separators=(",", ":")))
    (out / "provenance.json").write_text(json.dumps(provenance_site, separators=(",", ":")))
    (out / "decisions.json").write_text(json.dumps(decisions, separators=(",", ":")))
    (out / "phrases.json").write_text(json.dumps({"phrases": [p for fid, *_ in FAMILIES for p in phrases.get(fid, [])],
                                                  "titles": {fid: title for fid, title, *_ in FAMILIES}}, separators=(",", ":")))
    (out / "index.json").write_text(json.dumps(index, indent=1))
    log(f"built {len(family_docs)} families, {index['totals']['graded_notes']} graded notes, "
        f"{index['totals']['references']} reference clips; {len(failures)} media failures")
    for f in failures[:20]:
        log("  FAIL", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
