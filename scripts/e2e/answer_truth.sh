#!/usr/bin/env bash
# Does the program say what its solver concluded? Uses a built `frankensim` as a stranger would (bead
# frankensim-rc-1109-root-3gc12.29.7) and writes one JSON line per case: command, expected, actual, pass, seconds.
#
#   scripts/e2e/answer_truth.sh --binary PATH --out NEW_FOLDER
#   scripts/e2e/answer_truth.sh --old-outputs      the judges must turn down the wrong answers of 21 December 2026
#
# Exit 0: every case passed. Exit 1: at least one did not. Exit 2: it could not run.
set -euo pipefail
command -v python3 >/dev/null || { echo 'python3 is required' >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec python3 -I - "$ROOT" "$@" <<'PYTHON'
import argparse
import json
import re
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(sys.argv[1])
SHIPPED = ROOT / "examples/assemblies"
CARD = {"pass": "SATISFIED", "fail": "VIOLATED", "indeterminate": "INDETERMINATE"}


# The judges. Each returns (what is right, what the program said, whether the two agree).
def card(stored, text):
    """The short card shows the stored outcome, never a better one."""
    said = re.search(r"\[L0 ([A-Z -]+)\]", text)
    said = said[1] if said else "no card"
    return CARD.get(stored, stored), said, said == CARD.get(stored, stored)


def answer(stored, text):
    """`yes`, `no` or `not decided` after the run agrees with the stored outcome."""
    want = {"pass": "yes", "fail": "no", "indeterminate": "not decided"}[stored]
    said = re.search(r": (yes|no|not decided),", text)
    return want, said[1] if said else "no answer", bool(said) and said[1] == want


def no_answer(text, code):
    """A study stopped by its budget has no verdict, and its exit code says so."""
    said = re.search(r"\[L0 ([A-Z -]+)\]", text)
    said = said[1] if said else "no card"
    return "RUN INCOMPLETE, exit 6", f"{said}, exit {code}", said == "RUN INCOMPLETE" and code == 6


def changed(before, after, code):
    """An edited value changes the numbers, or the file is refused."""
    def numbers(text):
        found = json.loads(text)
        found.pop("wall_seconds", None)
        return re.sub(r'"[^"]*(?:wall|second|elapsed|hash|blake3)[^"]*": ?[^,}]*', "", json.dumps(found, sort_keys=True))
    if code:
        return "another result or a refusal", f"refused, exit {code}", True
    same = numbers(before) == numbers(after)
    return "another result or a refusal", "the same numbers" if same else "another result", not same


def complete(right, text):
    """Only the material that was asked for is a complete match."""
    found = json.loads(text)["candidates"]
    names = sorted(c.get("pack", c.get("pack_id", "?")) for c in found if c["status"].lower() == "complete")
    return [right], names, names == [right]


def claims_nothing(text, code):
    """A model without measurements does not call itself blind, verified, calibrated or passed."""
    plain = re.sub(r"\b(?:not|never|nothing|withdrawn|un)[ -]?(?:\w+ ){0,2}(?:blind|verified|calibrated|validated)", "", text, flags=re.I)
    words = sorted({w.lower() for w in re.findall(
        r'passed"?: ?true|beats_\w+"?: ?true|blind-holdout|verified-inside|[\w-]*-calibrated|\bcalibrated\b|\[L0 (?:COMPLIANT|SATISFIED)\]|\bCOMPLIANT\b|\bunsafe\b', plain)})
    return "none of these words", words or "none of these words", not words


def refused(why, text, code):
    """Parts that do not fit are refused, with the reason."""
    said = next((line for line in text.splitlines() if line.startswith("ERROR")), "no refusal")
    return f"refused: {why}", f"{said[:160]}, exit {code}", code != 0 and re.search(why, said, re.I) is not None


def old_outputs():
    """What the program printed on 21 December (beads .1, .2, .20, .23). Every judge has to turn its line down."""
    board = '{"schema":"x","peak_k":310.5,"wall_seconds":%s}'
    pvc = ('{"candidates":[{"pack":"iplex-pvc-u-pipe-engineering-reference","status":"complete"},'
           '{"pack":"magnesium-espi-reference","status":"complete"}]}')
    for name, verdict in {
        "slab, stored as indeterminate": card("indeterminate", "[L0 COMPLIANT] margin=0.2279 W"),
        "steel bar, stored as indeterminate": card("indeterminate", "[L0 COMPLIANT] margin=4.6643 K"),
        "slab, today's word for a wrong yes": card("indeterminate", "**[L0 SATISFIED]** margin=0.2279 W"),
        "study stopped by its budget": no_answer("[L0 NON-COMPLIANT] margin=-1.0000 SI", 6),
        "edited board": changed(board % 1, board % 2, 0),
        "search for a PVC": complete("iplex-pvc-u-pipe-engineering-reference", pvc),
        "surge benchmark": claims_nothing('{"passed":true,"beats_fldt_stub_v0":true,"partition":"blind-holdout"}', 0),
        "surge receipt": claims_nothing('{"verdict": "verified-inside"}', 0),
        "refusal bands": claims_nothing('{"kind": "refusal-band-calibrated"}', 0),
        "cold pan": claims_nothing("kitchen-ptfe-260c: unsafe", 0),
        "gears that do not mesh": refused("cannot mesh", "mesh_force: 812 N at the end", 0),
    }.items():
        yield name, "an output of 21 December", verdict


def cases(binary, out):
    def run(*args, seconds=180):
        done = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True, timeout=seconds, cwd=out, stdin=subprocess.DEVNULL)
        return done.stdout + done.stderr, done.returncode, done.stdout

    def assembly(name, change=None):
        deck = SHIPPED / f"{name}.fsim"
        label = name
        if change:
            label = f"{name}-{change[2]}"
            text = deck.read_text()
            if text.count(change[0]) != 1:
                raise ValueError(f"{deck.name} no longer holds `{change[0]}` once")
            deck = out / f"{label}.fsim"
            deck.write_text(text.replace(change[0], change[1]))
        results = out / f"{label}.db"
        text, code, _ = run("run", deck, results)
        return deck, results, text, code

    def verdicts(name, change=None):
        deck, results, text, code = assembly(name, change)
        run_id = re.search(r"^run=([0-9a-f]{64})$", text, re.M)
        if not run_id:
            yield f"{results.stem}: runs", f"run {deck.name}", ("a run", text[-200:], False)
            return
        # The stored outcome is read from the results file itself, past every line of display code.
        with sqlite3.connect(f"file:{results}?immutable=1", uri=True) as db:
            kept = [json.loads(b) for (b,) in db.execute("select bytes from artifacts where kind='assembly-qoi-budget' and bytes is not null")]
        outcomes = {q["id"]: q["outcome"] for k in kept for q in k["requirements"]}
        for name_, outcome in sorted(outcomes.items()):
            line = next((l for l in text.splitlines() if l.strip().startswith(name_ + ":")), "")
            yield f"{results.stem}: answer to {name_}", f"run {deck.name}", answer(outcome, line)
        if len(outcomes) == 1:
            shown, _, _ = run("--explain-level", "0", "explain", run_id[1], results)
            yield f"{results.stem}: card", "--explain-level 0 explain", card(*outcomes.values(), shown)

    def study():
        text, code, _ = run("--explain-level", "0", "study", ROOT / "examples/marquee/bracket-2d.fsim", out / "bracket.db", "--budget", "1")
        yield "study stopped by its budget", "study bracket-2d.fsim --budget 1", no_answer(text, code)

    def board():
        scene = out / "board.fsim"
        _, _, before = run("--json", "cooling-cht", ROOT / "examples/cooling-cht/compact-board.json", "--emit-fsim", scene)
        for old, new in ((":k_w_m_k 200 ", ":k_w_m_k 2 "), (":lx 0.01m", ":lx 0.05m")):
            text = scene.read_text()
            if text.count(old) != 1:
                raise ValueError(f"the emitted board no longer holds `{old}` once")
            edited = out / f"board-{new.split()[0].strip(':')}.fsim"
            edited.write_text(text.replace(old, new))
            _, code, after = run("--json", "cooling-cht", edited)
            yield f"board with {new.strip()}", f"cooling-cht {edited.name}", changed(before, after, code)

    def search():
        packs = {}
        for name in ("iplex-pvc-u-pipe-engineering-reference", "magnesium-espi-reference", "covestro-makrolon-2405", "inconel-x750-nasa-cr-71699"):
            packs[name] = out / f"{name}.fsmatpk"
            run("material", "compile", ROOT / "data/matdb/seed-v1" / name, packs[name])
        for request, right in (("iplex-pvc-reference", "iplex-pvc-u-pipe-engineering-reference"), ("makrolon-2405-conductivity", "covestro-makrolon-2405")):
            _, _, text = run("--json", "discover", ROOT / f"examples/material-discovery/{request}.json", *packs.values())
            yield f"search {request}", f"discover {request}.json", complete(right, text)

    def kitchen():
        for args in (("frustum-parity", "tuesday-surge-benchmark", "surge"), ("frustum-parity", "synthetic-self-test", "synthetic"),
                     ("kitchen-wave4", "refusal-bands", "bands"), ("kitchen-wave4", "chef-band", "chef"), ("kitchen-wave4", "pilot-t2", "pilot"),
                     ("system", "barrier-check", "kitchen-ptfe-260c", "--temp-c", "20"), ("system", "barrier-check", "piano-gold-string-uts", "--stress-mpa", "0")):
            text, code, _ = run(*args)
            written = "".join(p.read_text(errors="replace") for p in sorted((out / args[2]).glob("*.json"))) if (out / args[2]).is_dir() else ""
            yield " ".join(args[:3]), " ".join(args), claims_nothing(text + written, code)

    def gears():
        for old, new, wrong in ((":pressure-angle 20deg :bore-radius 0.006m)", ":pressure-angle 25deg :bore-radius 0.006m)", "pressure angle"),
                                (":teeth 40 :module 0.002m", ":teeth 40 :module 0.003m", "module")):
            _, _, text, code = assembly("involute_gear_pair", (old, new, wrong.replace(" ", "-")))
            yield f"gear pair, wrong {wrong}", "run involute_gear_pair.fsim with one value changed", refused("cannot mesh", text, code)

    (out / "packs").symlink_to(SHIPPED / "packs")  # an edited deck finds its cards beside it, like the shipped one
    groups = [lambda n=n: verdicts(n) for n in ("srm1453_slab", "joule_heated_wire", "steel316_heated_bar", "two_body_conduction", "forced_oscillator", "gas_piston", "eddy_current_brake")]
    groups += [lambda: verdicts("srm1453_slab", ("3.35W", "2.35W", "lower-limit")), study, board, search, kitchen, gears]
    with ThreadPoolExecutor(4) as pool:
        yield from pool.map(timed, groups)


def timed(group):
    started = time.monotonic()
    try:
        rows = list(group())
    except Exception as error:  # a case that cannot be judged has not passed
        rows = [("could not be judged", "-", ("a judged case", f"{type(error).__name__}: {error}", False))]
    return rows, round(time.monotonic() - started, 1)


def main():
    parser = argparse.ArgumentParser(prog="scripts/e2e/answer_truth.sh")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--old-outputs", action="store_true")
    asked = parser.parse_args(sys.argv[2:])
    if asked.old_outputs:
        accepted = 0
        for name, command, (want, said, good) in old_outputs():
            accepted += good
            print(json.dumps({"case": name, "command": command, "expected": want, "actual": said, "turned_down": not good}))
        print(f"{accepted} wrong answers were accepted", file=sys.stderr)
        return int(accepted > 0)
    if not asked.binary or not asked.out:
        parser.error("--binary and --out are needed")
    binary, out = asked.binary.resolve(), asked.out.resolve()
    if not binary.is_file():
        parser.error(f"no program at {binary}")
    if out.exists():
        parser.error(f"{out} exists; name a new folder")
    out.mkdir(parents=True)
    bad = total = 0
    with (out / "cases.jsonl").open("w") as kept:
        for rows, seconds in cases(binary, out):
            for name, command, (want, said, good) in rows:
                line = json.dumps({"case": name, "command": command, "expected": want, "actual": said, "pass": good, "group_seconds": seconds})
                kept.write(line + "\n")
                print(line, flush=True)
                total += 1
                bad += not good
    print(f"{total} cases, {bad} failed; kept in {out / 'cases.jsonl'}", file=sys.stderr)
    return int(bad > 0)


sys.exit(main())
PYTHON
