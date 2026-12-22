#!/usr/bin/env python3
"""Grade single notes exactly as a public instrument page plays them, against recordings of a real instrument.

  export PLAYWRIGHT_MODULE=.../playwright/index.mjs
  uv run --with numpy --with scipy --with matplotlib --with pillow python3 tools/page_grades.py flute oboe --library DIR --work DIR
  python3 tools/page_grades.py --show            the current grades
  python3 tools/page_grades.py --check flute     exit 1 if the page now runs another engine than the one graded

page_note.mjs records the notes from the live page, without sound. instrgrade grades them. One row per note goes into
data/instruments/page-grades.jsonl, in the grade ledger's format, with the SHA-256 of the page's engine and of the audio.
The left channel is graded. DIR of --library holds grade/library.json and real/wav48, as instrgrade/buildlib.py writes them,
and for an instrument with a `set` below SET/library.json, SET/references.json and SET/wav, from instrgrade/build_screened_lib.py.
A note set aside in held-out-notes.json is refused without --open-set-aside REASON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE / "instrgrade"))
import grade_ledger as gl  # noqa: E402

LEDGER = REPO / "data" / "instruments" / "page-grades.jsonl"
SITE = "https://frankensim.org/"
# The notes are ones the grade ledger already used for tuning, so a grade here spends no new note.
PAGES = {
    "violin": dict(url="violin/live/", notes=["G3", "A4", "E5"]),
    "cello": dict(url="cello/play/", notes=["C2", "D3", "A3"]),
    "flute": dict(url="flute/play/", notes=["D4", "G4"]),
    "clarinet": dict(url="clarinet/?play", notes=["D3", "A4", "G5"]),
    "oboe": dict(url="oboe/oboe-live", notes=["D4", "Bb4", "G5"]),
    "guitar": dict(url="classical-guitar/", notes=["E2", "B3", "E4"], options=["--press", "Play by hand", "--rest", "6"]),
    "piano": dict(url="piano/", notes=["A3", "C6"], options=["--press", "Play the piano", "--rest", "6"], set="piano-uiowa"),
    # Struck, the piano and drums page, has a piano of its own.
    "struck": dict(url="music/", family="piano", notes=["A3", "C6"], options=["--press", "Start the live piano", "--rest", "6"],
                   set="piano-uiowa"),
    # The recorded notes are short, so the page plays short ones.
    "tin-whistle": dict(url="tin-whistle/?live", notes=["D5", "A5", "D6"], options=["--hold", "0.35"], set="tin-whistle-waltons",
                        conditions=dict(release="short")),
}
MISSING = {
    "organ": "the usable recordings are three notes set aside for a later check and one rank of 16 foot pipes",
    "duduk": "no recorded note was clean enough to measure",
    "harpsichord": "the reference set has no recording of one",
}
# In words a listener can use. The grader's own labels are in each row's measures.
WORDS = {
    "spec_db": "overall tone colour", "env_db": "tone colour of the partials", "harm_db": "strength of the partials",
    "stft_lsd_db": "spectrum over time", "cwt_lsd_db": "spectrum over time, by octave", "cepstral_env_db": "resonances",
    "partial_traj_db": "how the partials swell and fade", "partial_freq_cents": "tuning of the partials", "f0_cents": "pitch",
    "inharmonicity_B": "stretch of the partials", "odd_even_db": "odd against even partials", "hnr_db": "tone against noise",
    "attack_log2": "speed of the attack", "centroid_st": "brightness", "flux_db": "steadiness",
    "tail_db": "early decay", "decay_db_s": "decay of the partials",
}


def record(name, out, notes=None):
    page = PAGES[name]
    command = ["node", str(HERE / "page_note.mjs"), SITE + page["url"], str(out), *(notes or page["notes"]), *page.get("options", [])]
    subprocess.run(command, check=True, timeout=900)
    return json.loads((out / "notes.json").read_text())


def engine_id(session):
    digests = sorted(session["engines"].values())
    if not digests:
        raise SystemExit(f"{session['page']} loaded no WebAssembly engine")
    return "sha256:" + (digests[0] if len(digests) == 1 else hashlib.sha256("".join(digests).encode()).hexdigest())


def rows_of(ledger):
    return [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []


def current(ledger, name=None):
    return [r for r in rows_of(ledger) if r["variant_status"] == "kept" and (not name or r["page"]["url"] == SITE + PAGES[name]["url"])]


def summary(row):
    """What the public page and --show say of one note: how many measures lie within the spread of real recordings of that note,
    and what lies furthest outside. With one recording of the note there is no such spread, and its neighbours stand in."""
    kind = "strict" if row["tally"]["strict"]["inside"] + row["tally"]["strict"]["outside"] else "loose"
    values, tally = "ruler_strict_values" if kind == "strict" else "ruler_values", row["tally"][kind]
    # A pitch gap is mostly how the recorded instrument was tuned, so it counts in the tally but is not named as a shortfall.
    far = sorted(((m["gap"] / max(m[values]), WORDS.get(m["id"], m["id"])) for m in row["measures"]
                  if m.get(f"inside_{kind}") is False and m["id"] != "f0_cents"), reverse=True)
    return dict(inside=tally["inside"], judged=tally["inside"] + tally["outside"], against="same note" if kind == "strict" else "neighbouring notes",
                recordings=1 + max(len(m.get(values) or []) for m in row["measures"]),  # the one graded against, and the others
                furthest_out=[dict(measure=name, times_the_spread=round(ratio, 1)) for ratio, name in far[:3]])


def show(rows):
    for r in rows:
        s = r["summary"]
        far = ", ".join(f"{m['measure']} ({m['times_the_spread']} times the spread)" for m in s["furthest_out"])
        print(f"{r['page']['url']} {r['note']}: {s['inside']} of {s['judged']} measures within the spread of {s['recordings']} real recordings, {s['against']}"
              + (f"; furthest out: {far}" if far else "") + "; {page:.1f} Hz against {recording:.1f} Hz recorded".format(**r["pitch_hz"]))


def pitches(pair):
    f0 = next(m for m in pair["metrics"] if m["id"] == "f0_cents")
    return dict(page=round(f0["ours"], 3), recording=round(f0["real"], 3))


def grade(name, a):
    import decompose as dc

    family, work = PAGES[name].get("family", name), a.work / name
    session = record(name, work / "page", a.notes)
    engine = engine_id(session)
    own = a.library / PAGES[name].get("set", "")
    library = (own / "library.json", own / "wav", own / "references.json") if own != a.library else (
        own / "grade" / "library.json", own / "real" / "wav48", REPO / "data/instruments/references.json")
    dc._init(*map(str, library))
    rows = []
    for played in session["notes"]:
        if played.get("silent"):
            raise SystemExit(f"{name} {played['note']}: the page does not play this note")
        c = dict(family=family, note=played["note"], dyn="mf", wav=played["file"], git_sha="not stated by the page",
                 observer="the page's output, left channel", recipe=session["page"], open_set_aside=a.open_set_aside,
                 **PAGES[name].get("conditions", {}))
        result = dc._batch_job((c, str(work / "analysis")))
        if not result["ok"]:
            raise SystemExit(f"{name} {played['note']}: {result['error']}")
        pair = json.loads((work / "analysis" / family / played["note"] / "pair.json").read_text())
        if pair["ours"]["raw_wav_sha256"] != played["sha256"]:
            raise SystemExit(f"{name} {played['note']}: the graded audio is not what the page played")
        row = gl.ledger_row_from_pair(family, played["note"] if name == family else f"{name}-{played['note']}", pair, split="tuned", variant_status="kept", variant_id="current",
                                      graded_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), binary_id=engine)
        row["rendered_utc"] = session["recorded_utc"]
        row["page"] = dict(url=session["page"], engines=session["engines"], programs=session["programs"], browser=session["browser"],
                           velocity=played["velocity"], hold_s=played["hold_s"])
        row["pitch_hz"], row["summary"] = pitches(pair), summary(row)
        rows.append(gl.append_or_supersede_row(a.ledger, row))
    return rows


def check(name, a):
    graded = {r["binary_id"] for r in current(a.ledger, name)}
    if not graded:
        print(f"{name}: not graded yet")
        return False
    now = engine_id(record(name, a.work / name / "check", PAGES[name]["notes"][:1]))
    print(f"{name}: " + ("the page runs the graded engine" if graded == {now} else f"the grades are stale; the page now runs {now}"))
    return graded == {now}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("families", nargs="*", choices=[*PAGES, []], metavar="INSTRUMENT", help=", ".join(PAGES))
    ap.add_argument("--library", type=Path)
    ap.add_argument("--work", type=Path, help="where recordings and figures go")
    ap.add_argument("--notes", nargs="+", help="other notes than the usual ones, for one instrument")
    ap.add_argument("--open-set-aside", metavar="REASON")
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if a.show:
        for name in a.families or PAGES:
            show(current(a.ledger, name))
        for name, why in ({} if a.families else MISSING).items():
            print(f"{name}: not graded; {why}")
        return
    if not a.families or not a.work or not (a.check or a.library) or (a.notes and len(a.families) > 1):
        ap.error("name an instrument, --work, and --library unless --check; --notes takes one instrument")
    if a.check:
        raise SystemExit(0 if all([check(n, a) for n in a.families]) else 1)
    for name in a.families:
        show(grade(name, a))


if __name__ == "__main__":
    main()
