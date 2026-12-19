"""Offline score player for the moving-port jet experiment. See flute-allemande.md."""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/instruments"
RATE = 48000
PORTS = 16
FS_PA = 2.0


def device(cells, sub, cold):
    # Start at the riser and keep every chimney, including the two trill holes.
    # Terminal sections contain *acoustic* lengths. Use only their radii here,
    # since live_duct owns the inner, series, matching and radiation corrections.
    folder = DATA / "descriptions/flute"
    card = next(folder.glob("flute-c5-pf661*opening-losses.performance"))
    rows = [r.split() for r in card.read_text().splitlines() if r.strip()]
    sections = {int(r[2]): (float(r[3]), float(r[4])) for r in rows if r[0] == "duct_section"}
    length = -next(float(r[1]) for r in rows if r[0] == "mouth_radiation")
    x = [.210, .2274, .244]  # estimated from the first three closed branches
    radii = [sections[i][1] for i in [10, 12, 14]]
    for row in rows:
        if row[0] == "outlet":
            x.append(length + float(row[2]))
            radii.append(sections[int(row[1])][1])
    if len(x) != PORTS or min(np.diff(x)) <= 0 or x[-1] >= length:
        raise ValueError("Unexpected PF-661 vent layout")
    bore = np.interp(np.linspace(0, length, cells + 1),
                     [0, .1135, .1505, .151, .1637, .164, length],
                     [.008467, .0094, .0094, .0099, .0099, .0095, .0095])
    holes = [[pos, radius, .003, .0095] for pos, radius in zip(x, radii)]
    # Uniform column, ideal mixture. Coltman's fractions as on the PF-661 card.
    temperature = 278.15 if cold else 299.30
    molar = .028965 if cold else np.dot([.7546, .1788, .009, .0242, .0334],
                                      [.028013, .031999, .039948, .04401, .018015])
    rho = float(101325 * molar / (8.314462618 * temperature))
    nu = 1.716e-5 * (temperature/273.15)**1.5 * 384.15 / (temperature+111) / rho
    gas = [rho, 1.4*101325, nu]
    stub = sections[2][0]
    spec = [cells, sub, PORTS, length, stub, .00009, .005 + .43*np.sqrt(.00009),
            *gas, *bore, *np.ravel(holes)]
    return dict(length=length, stub=stub, holes=holes, bore=bore.tolist(), gas=gas,
                cells=cells, sub=sub, cold=cold), " ".join(map(str, spec))


def pads(midi):
    low = midi-12 if 74 <= midi <= 85 else midi
    opened = set(range(76-low, 17))
    if low == 66:
        opened.remove(12)
    if midi in (74, 75):
        opened.add(3)
    if midi == 86:
        opened = {3, *range(9, 17)}
    if midi == 88:
        opened = {7, *range(12, 17)}  # split E closes the lower G cup
    if midi == 93:
        opened = {3, 7, 8, *range(11, 17)}
    return [float(i in opened) for i in range(1, 17)]


def measured():
    source = DATA / "descriptions/players/flute-controls-delacuadra-2005-fig3-4-reads.tsv"
    rows = csv.DictReader(source.read_text().splitlines()[1:], delimiter="\t")
    points = [[float(row[k]) for k in ("pm_pa", "w_m", "h_m", "width_sm_over_h_m")] for row in rows]
    # The last anchor is the unmeasured high-register setup on the G6 card.
    points.append([1254., .00433, .00098, .00421])
    return np.array([np.interp(np.arange(128), [62,64,66,67,69,71,73,74,76,78,79,81,91], col)
                     for col in np.array(points).T]).T


def written():
    # An independent way to read the first movement before the shared
    # four-movement TSV is available. Only this absolute-pitch edition.
    if source := os.environ.get("BWV1013_LY"):
        raw = Path(source).read_bytes()
        if hashlib.sha256(raw).hexdigest() != "03dcdeab3ff17cb0ef331e0e96277c2c48450d68f0aad5c603870dfbf512c008":
            raise ValueError("Expected Mutopia 1528, 2017-10-31")
        segment = raw.decode().split("corrente =", 1)[0]
        onset = 0.
        for name, alt, octave, length, dot in re.findall(
                r"\b([a-gr])(is|es)?('*)\??(32|16|8|4|2)(\.?)", segment):
            duration = (6 if dot else 4)/int(length)
            if name != "r":
                midi = 48 + "c d ef g a b".index(name) + 12*len(octave) + {"is":1,"es":-1,"":0}[alt]
                yield onset, duration, midi, int(onset//4)+1
            onset += duration
        return
    lines = (DATA / "phrases/bwv1013.tsv").read_text().splitlines()
    for r in csv.DictReader((s for s in lines if not s.startswith("#")), delimiter="\t"):
        if r["movement"] == "1":
            yield float(r["start"]), float(r["duration"]), int(r["midi"]), int(r["bar"])


def score():
    rows = list(written())
    if len(rows) != 735:
        raise ValueError("Incomplete Allemande")
    notes = []
    for lo, hi, shift in [(0,76,0), (0,72,76), (76,188,72)]:
        for beat, duration, midi, bar in rows:
            if lo <= beat < hi:
                start = beat + shift
                notes.append([start, start+duration, midi, bar])
    if len(notes) != 1022 or notes[-1][1] != 260:
        raise ValueError("Incorrect repeats or endings")
    # Performance plan in musical time. Ease into the cadences, allow a
    # breath on the repeat and broaden the final ascent. No time warping
    # of acoustic output. Every interval gets solved at this duration.
    beats = np.arange(261)
    elapsed = np.cumsum(np.r_[0, np.interp(beats[:-1],
        [0, 4, 32, 60, 70, 74, 75, 76, 85, 108, 140, 148, 151, 152,
         176, 200, 219, 236, 249, 256, 259],
        [875, 811, 785, 820, 864, 936, 1000, 856, 820, 786, 810, 876, 970,
         848, 800, 776, 842, 795, 810, 899, 1170])])
    for note in notes:
        for i in (0, 1):
            beat = note[i]
            note[i] = round(np.interp(beat, beats, elapsed) + 290*(beat>76)
                            - 95*(beat==152 and note[3]==20))
    return notes


def player(notes):
    # Cubic key travel, continuous lip motion. Knot centres are in ms.
    table = measured()
    # Rehearsal objective: peak quadrature of the volume drive. Aim for
    # a quarter-period flight, keeping measured lip geometry where possible.
    # The desired frequency is used only by this player, never by the pipe.
    for key in range(62,94):
        p, w, h, span = table[key]
        freq = 440*2**((key-69)/12)
        # Favour a longer flight over the competing third mode at
        # the foot of the second register. Return to quadrature up high.
        phase = np.interp(key, [73, 74, 78, 81, 83, 86], [.25, .285, .285, .271, .271, .25])
        speed = freq*w/(.4*phase)
        table[key,0] = np.clip(.5*1.18*speed**2,230,1500)
        table[key,1] = max(.0035, min(w, np.sqrt(2*1500/1.18)*.4*phase/freq))
        if key > 88:
            # Bring the lips forward and narrow the slot together on
            # the fourth mode. Preserve jet aspect ratio at shorter reach.
            table[key,1:3] *= 1-(key-88)*.05
    t = np.arange(notes[-1][1]+801)
    start, stop, pitches, bars = np.array(notes).T
    target = np.array([[*table[m], .00029, *pads(m)] for m in pitches])
    # Overblow ascending skips across the break. Get to quadrature before
    # the residual low-register oscillation captures the new fingering.
    for i in range(1, len(notes)):
        if pitches[i-1] <= 73 and 78 <= pitches[i] <= 79:
            target[i,0] = min(1500., target[i,0]*(.285/.25)**2)
    current = np.clip(np.searchsorted(start, t+24, side="right")-1, 0, len(notes)-1)
    previous = np.maximum(0, current-1)
    dt = t - start[current]
    widths = np.array([48]*5 + [12]*PORTS)
    mix = np.clip(.5 + dt[:, None]/widths, 0, 1)
    controls = target[previous] + (target[current]-target[previous])*mix**2*(3-2*mix)
    # Phrase arches, a little breath pulsation and a lifted tongue.
    # All gestures change jet geometry or supply pressure before the solve.
    phase = np.interp(t, start, np.arange(len(start)))
    pulse = np.sin(2*np.pi*(.0051*t + .075*np.sin(.003*t)))
    controls[:,0] *= (.94 + .05*np.sin(2*np.pi*phase/61) + .025*pulse)
    controls[:,4] += .000045*np.sin(2*np.pi*phase/13)
    controls[:start[0],0] = 0
    controls[:,0] *= np.clip((stop[-1]-t)/180, 0, 1)
    group = 0
    for i, begin in enumerate(start):
        if i and bars[i] != bars[i-1]:
            group = 0
        accent = group%4 == 0 or pitches[i] == pitches[i-1]
        breath = i == 0 or begin-stop[i-1] >= 80 or (
            group == 0 and bars[i] in [5,9,13,17,25,29,33,37,41,45])
        if breath or (accent and pitches[i] < 89) or abs(pitches[i]-pitches[i-1]) >= 7:
            length = 105 if breath else 34 if accent else 19
            window = slice(max(0,begin-length),begin+55)
            dt = t[window]-begin
            close = np.clip(np.minimum((dt+length)/(length*.48), (14-dt)/19),0,1)
            controls[window,0] *= 1-(1 if breath or accent else .67)*close**2*(3-2*close)
            controls[window,4] *= 1-.72*np.clip(1-abs(dt-5)/50,0,1)
        group += 1
    return controls.astype("<f4")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def solve(out, binary, notes, cells=128, sub=4, cold=False):
    out.mkdir(parents=True, exist_ok=False)
    geo, spec = device(cells, sub, cold)
    (out/"device.txt").write_text(spec)
    (out/"run.json").write_text(json.dumps(dict(**geo, notes=notes)))
    player(notes).tofile(out/"controls.f32")
    subprocess.run([binary, out, "angle"], check=True, timeout=3000)
    files = ["device.txt","controls.f32","ports.f32","field.f32","rms.f32"]
    (out/"source.json").write_text(json.dumps({name:digest(out/name) for name in [*files,"run.json"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--cells", type=int, default=128)
    parser.add_argument("--sub", type=int, default=4)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--scale", type=int, nargs="+")
    args = parser.parse_args()
    events = ([[100+i*400,500+i*400,m,1] for i,m in enumerate(args.scale)]
              if args.scale else score()[:args.limit])
    solve(args.out,args.binary,events,args.cells,args.sub,args.cold)
