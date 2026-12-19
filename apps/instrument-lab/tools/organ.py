"""Prepare and run BWV 525/I. Only key events go into the pressure schedules.

Run from this directory. See data/instruments/phrases/bwv525.md for origins.
"""
import argparse
import gzip
import hashlib
import json
import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RATE = 48000
SCORE = Path(__file__).resolve().parents[3] / "data/instruments/phrases/bwv525.tsv"
TEMPO = [(0, 80), (226, 75), (227.5, 70), (228.5, 65), (229, 60), (229.5, 55), (229.75, 50)]
# Approximate bar starts from a score-following listen to Alain. The last
# three points are beats inside the cadence. No recorded levels enter.
LANDMARKS = [(0,0), (4,3.27), (8,6.38), (16,12.49), (28,21.56),
             (40,30.66), (48,36.81), (60,45.86), (72,54.89), (84,63.94),
             (88,67.06), (96,73.06), (108,82.21), (120,91.05),
             (132,99.81), (144,108.79), (156,117.63), (168,126.60),
             (180,135.39), (192,144.16), (204,152.88), (216,161.78),
             (224,167.73), (228,170.76), (229,171.64), (230,172.86),
             (231,174.04), (234,177.39)]


def beat_time():
    # Distribute each arc over written time. Slight lengthening into each
    # downbeat, a stronger first semiquaver in each pair. Fix both ends
    # of an arc exactly so no timing error accumulates.
    clock = np.empty(234*384+1, dtype=np.int64)
    for (first, start), (end, stop) in zip(LANDMARKS, LANDMARKS[1:]):
        ticks = (np.arange(first*384, end*384)+.5)/384
        beat = 1+.018*np.cos(np.pi*ticks)+.026*np.sin(2*np.pi*ticks)
        beat *= 1+.035*np.cos(2*np.pi*(ticks-first)/(end-first))
        time = start + (stop-start)*np.r_[0., np.cumsum(beat)]/beat.sum()
        clock[first*384:end*384+1] = np.rint(RATE*time)
    return clock
CLOCK = beat_time()


def frame(tick, articulated=True):
    if articulated and tick < len(CLOCK):
        return int(CLOCK[tick])
    beat = tick/384
    seconds = sum(60/bpm*max(0, min(beat, stop)-start)
                  for (start, bpm), (stop, _) in zip(TEMPO, TEMPO[1:]+[(300, 0)]))
    return round(seconds*RATE)


def score(articulated=True):
    if hashlib.sha256(SCORE.read_bytes()).hexdigest() != "414ccdda32c458fc809b1c4cbb248279107fb909650f8d85d1ba5d5dec82aa36":
        raise ValueError("Check score against BWV 525/I source")
    events = {}
    rows = [tuple(map(int, line.split())) for line in SCORE.read_text().splitlines()[1:]]
    following = {}
    after = {}
    for tick, d, key, _ in reversed(rows):
        after[tick, d] = following.get(d, (tick, key))
        following[d] = tick, key
    for tick, division, key, ticks in rows:
        # Retain graces and the written tie at the cadence.
        on, off = frame(tick, articulated), frame(tick+ticks, articulated)
        if articulated and ticks >= 92 and tick < 230*384:
            # Ordinary touch. Release into a leap, lift a foot sooner
            # than a finger, keep the notes of each ornament together.
            nxt, landing = after[tick, division]
            span = frame(tick+ticks+4)-on
            gap = .22 if division==2 else .15
            if abs(landing-key)>2:
                gap += .09
            if nxt%384==0:
                gap += .065
            if ticks>=380:
                gap *= .68
            # Give the head of the subject a short second note and let
            # the third one ring. The return enters a fifth higher.
            if division!=2 and tick%384==192 and ticks==188 and landing>key+1:
                gap += .14
            if ticks==92 and abs(landing-key)<=2 and nxt%384:
                gap -= .06
            if tick>=228*384:
                gap *= .5
            off = on + round(span*(1-gap))
        elif not articulated and ticks >= 92 and tick < 230*384:
            off = min(off, frame(tick+ticks+4, articulated=False)-round(.0105*RATE))
        events.setdefault(division*128+key, []).extend([on, off])
    if sum(map(len, events.values())) != 3186:
        raise ValueError("Expected 1,593 key strokes")
    for key, strokes in events.items():
        if any(a >= b for a,b in zip(strokes, strokes[1:])):
            raise ValueError(f"Overlapping or reversed key commands for {key}")
    # Draw a double octave on each manual, a 4' on the pedal, and a
    # Larigot on the upper manual. Only the key times are shared.
    held = list(events.items())
    events.update({i+384: e for i,e in held})
    events.update({i+768: e for i,e in held if i < 128})
    return events


def hz(i):
    if i//128==6:
        return 6*hz(i%128)
    if i//128==5:
        return 2*hz(i%128)
    return 440*2**((i%128+(24 if i>=384 else 0)-69)/12)


def blank(i):
    # Principal scale, halving diameter every 16 semitones. Cut-up
    # scales with the oscillation period to retain convective phase.
    division = i//128%3
    high = i//128 in (3,4,6)
    scale = (hz(71)/hz(i))**.75 if i>=640 else 2**((71-i%128-(24 if high else 0))/16)
    radius = .0135*scale*((1.,1.18)[division] if high else (1.35,1.65,1.65)[division])
    width = radius*21/13.5 if high else .021*scale
    reach = (.010 if high else .007)*hz(71)/hz(i)
    slit = max(.00025, reach/(8 if high else 16))
    offset = .00025 if high else .00038*scale
    if i//128==5:
        radius = .0135*scale*1.35
    if i//128==6:
        # A shorter flight and smaller edge offset on the little quint.
        # Keep the original slot height. This includes the top C's pipe.
        width = .021*scale
        offset = .00015
        reach *= .87
    channel, wall = .002*scale, .0005*scale
    area = width*reach
    length = wavelength(i)-(0 if i//128==2 else .6133*radius)-(wall+.85*math.sqrt(area))*math.pi*radius**2/area
    cells = 16 if division==2 or high else 48
    sub = next(s for s in (2,4,8,16) if length*RATE*s*.85>343.24*cells and reach*RATE*s*.82>24*15)
    pressure = 360. if high else 240.
    return [length, radius, width, slit, reach, offset, channel, wall, pressure, 293.15, 1., cells, sub]


def wavelength(i):
    return 343.23/((4 if i//128==2 else 2)*hz(i))


def inspection(strokes):
    # One complete ordinary attack per pipe, with the same key on both
    # manual stops. Keep the history from rest and include the key lift.
    choices = list(zip(strokes[::2], strokes[1::2]))
    a, b = min(choices, key=lambda ab: abs(ab[1]-ab[0]-round(.25*RATE)))
    return [max(0,a-480), min(b+4800,a+RATE*3//4)]


def boundary(i):
    return ('closed ' if i//128==2 else '') + 'spread '


def stock(name):
    """SI sheet data. Freeze the room-temperature constants for both airs."""
    from cello_alloy import properties, yellow_gold
    if name == "gold":
        s = yellow_gold()
        return dict(card="gold-14k-px0314", density=s.density, young=s.young,
                    poisson=s.poisson, loss=s.loss, proof=s.proof)
    if name == "tin":
        # Elemental tin illustration. E and nu from WebElements, assumed
        # equal modal loss to isolate mass and stiffness (see bwv525.md).
        return dict(card="tin-pure-nbs-c447", density=properties("tin-pure-nbs-c447")("density","kg/m3"),
                    young=50e9, poisson=.36, loss=.001)
    if name != "rigid":
        raise ValueError("Unknown pipe stock")
    return None


def sheet_text(sheet):
    return " ".join(str(sheet[key]) for key in ("density", "young", "poisson", "loss"))+"\n"


def run(binary, folder, i, card, count, events, capture=None, sheet=None):
    folder.mkdir()
    row = [i, *card, count, *events]
    if sheet:
        (folder/"sheet.txt").write_text(sheet_text(sheet))
    if capture:
        (folder/"inspect.txt").write_text("%d %d\n"%tuple(capture))
    (folder/"ducts.txt").write_text(boundary(i)+" ".join(map(str, row))+"\n")
    if capture:
        # The port streams are mostly silent. Preserve every native step
        # with bounded buffers while avoiding a bank of huge scratch files.
        with subprocess.Popen([binary, folder, "--stream"], stdout=subprocess.PIPE) as child:
            try:
                with gzip.GzipFile(folder/f"{i}.ports.gz","xb",compresslevel=1,mtime=0) as dst:
                    shutil.copyfileobj(child.stdout,dst,1024*1024)
                if child.wait(timeout=15):
                    raise ValueError(f"Pipe {i} failed")
            finally:
                if child.poll() is None:
                    child.kill()
        return folder/f"{i}.ports.gz"
    subprocess.run([binary, folder], check=True, timeout=180)
    return folder/f"{i}.ports"


def ports(folder, key, card, count):
    """One raw, interleaved mechanical history. No sampling conversion."""
    dest = np.empty((count*card[-1], 3), dtype="<f4")
    view = memoryview(dest).cast("B")
    path = folder/key/(key+".ports.gz")
    with path.open("rb", buffering=2**20) as packed, gzip.GzipFile(fileobj=packed) as source:
        for i in range(0, len(view), 2**20):
            part = view[i:i+2**20]
            if source.readinto(part) != len(part):
                raise ValueError(f"Incomplete aperture trace for {key}")
        if source.read(1):
            raise ValueError(f"Long aperture trace for {key}")
    return dest


def peak(flow, fs):
    """Dominant periodicity in the aperture flux, without a pitch-class prior."""
    # Pad to a whole number of seconds. A fixed one-second transform
    # would silently discard the middle and end of long held notes.
    seconds = max(1, (len(flow)+fs-1)//fs)
    p = abs(np.fft.rfft(flow*np.hanning(len(flow)), n=fs*seconds))
    k = int(np.argmax(p))
    if k == 0 or k == len(p)-1 or not np.isfinite(p[k]) or p[k] < 1e-6:
        raise ValueError("Silent or unresolved mode")
    a, b, c = np.log(np.maximum(p[k-1:k+2], np.finfo(float).tiny))
    return (k + .5*(a-c)/(a-2*b+c))/seconds


def tune(binary, root, i):
    card = blank(i)
    fs = RATE*card[-1]
    # A builder trims the resonator, never the audio. Hold at the
    # service pressure, check mode using volume flow, then freeze.
    duration = 2 if hz(i)<110 else 1
    if i>=640:
        duration = .5
    count = int(RATE*duration)
    for j in range(14 if i//128==6 else 10):
        ports = run(binary, root/f"{i}-{j}", i, card, count, [0, count-1])
        found = peak(np.fromfile(ports, "<f4").reshape(-1, 3)[-fs//(3 if i>=640 else 2):, 0], fs)
        ratio = found/hz(i)
        if abs(1200*math.log2(ratio)) < 1:
            return card, found
        if not .79 < ratio < 1.21:
            break
        card[0] += (.72 if i//128==6 else 1.)*wavelength(i)*(1-1/ratio)
    raise ValueError(f"Unplayable pipe {i}, {found:.2f} Hz for {hz(i):.2f} Hz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tuned", type=Path, help="frozen bank.json to perform")
    parser.add_argument("--kelvin", type=float, choices=[273.15, 293.15], default=293.15)
    parser.add_argument("--seconds", type=int, help="short diagnostics only")
    parser.add_argument("--stock", choices=["rigid","tin","gold"], default="rigid")
    args = parser.parse_args()
    root = args.output
    if args.seconds is not None and not 1 <= args.seconds <= 300:
        parser.error("--seconds must be between 1 and 300")
    root.mkdir()
    binary = args.binary.resolve(strict=True)
    events = score()
    ids = sorted(events)
    sheet = stock(args.stock)
    if args.tuned is None:
        if sheet:
            raise ValueError("Build the reference bank first. Never revoice a material comparison.")
        with ThreadPoolExecutor(5) as pool:
            results = list(pool.map(lambda i: tune(binary, root, i), ids))
        (root/"bank.json").write_text(json.dumps(dict(zip(ids, results)), indent=1))
        print(len(ids), "voiced, max error (cents)",
              max(abs(1200*math.log2(f/hz(i))) for i, (_, f) in zip(ids, results)))
        return
    bank = json.loads(args.tuned.read_text())
    if set(bank) != set(map(str, ids)):
        raise ValueError("The key schedule and the pipe bank differ")
    for i in ids:
        card, f = bank[str(i)]
        if card[1:] != blank(i)[1:] or abs(1200*math.log2(f/hz(i))) >= 1:
            raise ValueError(f"Unverified pipe card {i}")
    count = RATE*(args.seconds or math.ceil(max(e[-1] for e in events.values())/RATE)+4)
    def play(i):
        card = bank[str(i)][0]
        card[9] = args.kelvin
        run(binary, root/str(i), i, card, count, events[i],
            None if args.seconds else inspection(events[i]), sheet)
        print("finished", i, flush=True)
    with ThreadPoolExecutor(4 if sheet else 3) as pool:
        list(pool.map(play, sorted(ids,key=lambda i:-bank[str(i)][0][-1])))
    extra = dict(stock=args.stock,sheet=sheet) if sheet else {}
    (root/"run.json").write_text(json.dumps(dict(count=count, events=events, bank=bank,
        rate=RATE, kelvin=args.kelvin, complete=args.seconds is None, **extra)))


if __name__ == "__main__":
    main()
