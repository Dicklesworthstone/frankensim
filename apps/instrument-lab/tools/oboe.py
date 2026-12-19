"""Lower the public-domain BWV 1013 to physical gestures for the native voice."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SCORE = ROOT / "data/instruments/phrases/bwv1013.tsv"
RATE = 48_000
# Concert MIDI 62..88 and 93. Alternate fingerings for this authored bore.
# Open holes are bits 0..22 from tip to bell. See bwv1013.md for calibration.
OPEN = [5505024, 7471104, 3473408, 7700480, 7675904, 7725056, 7696384,
        7682048, 7699456, 7696512, 7697792, 7697856, 7697632, 7602180,
        7471108, 7405572, 7438340, 7692292, 7698436, 7693313, 7698441,
        7693441, 7698465, 7698052, 7697441, 7692833, 7696436]
# The high A remains beyond the speaking range found on this model.
# Keep its written pitch and show what the highest stable attempt does.
CHART = dict(enumerate(OPEN, 62)) | {93: 7697164}
# Ob2 ff anchor pressures, cm H2O. Hold the extrapolated high anchor.
FF = [(62, 63), (65, 70), (70, 77), (74, 82), (77, 103),
      (79, 109), (80, 112), (87, 116.25), (93, 116.25)]
DANCES = [("Allemande", 61, 4), ("Corrente", 89, 3),
          ("Sarabande", 54, 3), ("Bourrée Angloise", 95, 2)]


def pressure(midi):
    for (a, p), (b, q) in zip(FF, FF[1:]):
        if a <= midi <= b:
            return 98.0665 * (p + (q-p)*(midi-a)/(b-a))
    raise ValueError(midi)


def schedule():
    with SCORE.open() as data:
        score = list(csv.DictReader((s for s in data if not s.startswith("#")), delimiter="\t"))
    assert len(score) == 2117
    notes, dances = [], []
    cursor = 0.4
    for j, (name, bpm, meter) in enumerate(DANCES, 1):
        rows = [r for r in score if int(r["movement"]) == j and
                not (j == 1 and 72 <= float(r["start"]) < 76)]
        dances.append([name, round((cursor-0.4)*RATE)])
        last_breath = cursor
        for i, row in enumerate(rows):
            midi, bar = int(row["midi"]), int(row["bar"])
            beat = float(row["start"])
            if j == 1 and beat >= 76:
                beat -= 4
            if i == 0:
                cursor += beat * 60/bpm
            # Authored agogics. Hold a little on the Sarabande's second beat.
            weight = math.cos(math.tau*(beat-(j == 3))/meter)
            length = float(row["duration"])*60/bpm*(1 + (0.07 if j == 3 else 0.024)*weight)
            last = i == len(rows)-1
            if last:
                length *= 1.3
            elif len(rows)-i <= 6:
                length *= 1 + (7-len(rows)+i)*0.04
            t = round(cursor*RATE)
            breath = cursor-last_breath > 9 and row["slur"] == "0" and bar != notes[-1][3]
            if breath:
                last_breath = cursor
            joined = i and not breath and (row["slur"] == "1" or
                     (midi != notes[-1][2] and abs(midi-notes[-1][2]) <= 4
                      and beat % (2 if j == 3 else 1) > 0))
            note_end = cursor+length
            notes.append([t, round(note_end*RATE)-t, midi, bar, j, bool(joined)])
            cursor = note_end
            if breath:
                # Make space before this downbeat, with no break in solver time.
                pause = int(0.31*RATE)
                notes[-1][0] += pause
                cursor += pause/RATE
        cursor += 3
    return notes, dances, math.ceil(cursor)


def gestures(notes, seconds):
    result = []
    clock = 0

    def until(t, pads, pa, gap, tongue):
        nonlocal clock
        assert t >= clock
        if t > clock:
            result.append(f"{t-clock} {pads} {round(pa)} {gap*1e-6:.9f} {tongue:.5f} {support}\n")
        clock = t

    for i, (t, duration, midi, bar, dance, joined) in enumerate(notes):
        k = CHART[midi]
        if midi == 71 and i and notes[i-1][2] == 72 and not joined:
            # Alternate B after a tongued descent from C. The ordinary
            # choice tends to sustain the upper branch into the next G.
            k = 7632640
        support = int(midi >= 85)
        gap = 240 if support else 370 if midi in (64, 65, 71, 72) else 350
        if midi == 71 and k == CHART[71]:
            # Relax the lips on the forked B to keep the low branch
            # speaking across a change of fingering.
            gap = 410
        p = pressure(midi)
        # Quiet inhalation, then pressurise behind the tongue. Pad travel,
        # tongue motion and the breath/lip rate limits belong to the solver.
        lead = round(RATE*(0.135 if t-clock > RATE*0.15 else preparation(midi, joined)))
        until(t-lead, k, 0, gap, 0)
        shape = 0.936 + 0.035*math.sin(math.tau*(t/RATE)/8.3)
        if midi in (64, 65, 71, 72):
            # Bench support for the more open embouchure, against this
            # bore only. Keep out of the weak low-pressure branch.
            p = 7200
            shape = 1 + (shape-0.936)*0.35
        if support:
            p = 11400
            shape = 1 + (shape-0.936)*0.25
        if midi == 62:
            p, shape, gap = 6000, 1, 330
        until(t, k, p*shape, gap, 0 if joined else 0.76)
        end = t+duration
        nxt = notes[i+1] if i+1 < len(notes) else None
        breathing = not nxt or nxt[0] > end
        # Slow pressure undulation on sustained notes. This is a command
        # to the player, with no pitch feedback or prescribed sound envelope.
        for f in range(t, end, 600):
            u = (f-t)/duration
            sustain = min(1, max(0, duration/RATE-0.33))
            pulse = math.sin(math.tau*5.2*(f-t)/RATE)*sustain*math.sin(math.pi*u)
            effort = shape + 0.032*math.cos(math.pi*u) + 0.035*pulse
            if breathing:
                effort *= min(1, (end-f)/min(0.24*RATE, duration*0.36))
            stop = end if breathing else end-round(RATE*preparation(nxt[2], nxt[5]))
            # The breath falls at most 30 kPa/s. Begin relaxing before
            # crossing down the register break to avoid overblowing.
            if not breathing and midi >= 76 and nxt[2] <= 73 and end-f < 0.090*RATE:
                effort = min(effort, 7200/p)
            if f >= stop:
                break
            until(min(f+600, stop), k, min(12000, p*effort), gap+5*pulse, 0)
    until(seconds*RATE, k, 0, gap, 0)
    return "".join(result).encode()


def preparation(midi, joined):
    return 0.006 if joined else 0.031 if midi <= 73 or midi >= 85 else 0.016


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=False)
    notes, dances, seconds = schedule()
    controls = gestures(notes, seconds)
    (folder/"gestures").write_bytes(controls)
    (folder/"score.json").write_text(json.dumps(dict(
        notes=notes, dances=dances, seconds=seconds, score=sha256(SCORE.read_bytes()).hexdigest(),
        controls=sha256(controls).hexdigest()), separators=(",", ":")))
    print(len(notes), seconds, dances)
