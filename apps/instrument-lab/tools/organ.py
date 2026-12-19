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
# Keep the complete room decay and the same playback span in all four takes.
PERFORMANCE_FRAMES = 182 * RATE
SCORE = Path(__file__).resolve().parents[3] / "data/instruments/phrases/bwv525.tsv"
TEMPO = [(0, 80), (226, 75), (227.5, 70), (228.5, 65), (229, 60), (229.5, 55), (229.75, 50)]
# Recording clock in centiseconds. Marie-Claire Alain, 5IEdxxGA8Nk,
# quarter pulses grouped by bar (approximate, especially inside holds).
# See bwv525.md. Last point is the release, located by ear.
PULSES = [
    219, 305, 386, 466,  546, 621, 699, 779,  857, 934, 1010, 1085,  1163, 1236, 1315, 1393,
    1468, 1545, 1621, 1699,  1775, 1853, 1928, 2007,  2076, 2156, 2228, 2303,  2375, 2446, 2526, 2608,
    2681, 2755, 2832, 2906,  2984, 3056, 3127, 3204,  3285, 3365, 3441, 3520,  3593, 3670, 3746, 3824,
    3900, 3979, 4053, 4129,  4202, 4279, 4353, 4429,  4507, 4585, 4658, 4734,  4805, 4882, 4960, 5033,
    5106, 5177, 5252, 5325,  5401, 5478, 5554, 5633,  5708, 5786, 5860, 5935,  6010, 6085, 6158, 6233,
    6309, 6381, 6454, 6529,  6613, 6693, 6773, 6852,  6925, 6999, 7082, 7157,  7228, 7303, 7378, 7451,
    7525, 7601, 7681, 7759,  7841, 7917, 7992, 8065,  8141, 8218, 8292, 8365,  8440, 8512, 8586, 8656,
    8731, 8808, 8878, 8953,  9025, 9100, 9173, 9250,  9324, 9398, 9472, 9542,  9617, 9689, 9762, 9833,
    9905, 9978, 10050, 10123,  10200, 10277, 10351, 10424,  10499, 10573, 10646, 10720,  10799, 10875, 10948, 11023,
    11098, 11172, 11246, 11323,  11397, 11470, 11539, 11615,  11689, 11760, 11834, 11908,  11982, 12058, 12133, 12206,
    12281, 12358, 12435, 12506,  12578, 12653, 12728, 12801,  12879, 12953, 13028, 13098,  13173, 13248, 13321, 13397,
    13471, 13543, 13617, 13690,  13758, 13831, 13903, 13974,  14048, 14123, 14198, 14270,  14344, 14414, 14490, 14562,
    14635, 14707, 14781, 14855,  14924, 14995, 15070, 15141,  15214, 15286, 15359, 15434,  15507, 15582, 15655, 15732,
    15805, 15880, 15954, 16033,  16102, 16182, 16253, 16325,  16397, 16472, 16546, 16622,  16696, 16770, 16846, 16917,
    16992, 17063, 17135, 17213,  17295, 17383, 17505, 17642,  17724, 17806, 17888,
]

# The quarter landmarks follow sustained energy. The attacks get ahead
# of that clock, especially in the opening and the approach to the last
# two chords. Tempo reading in ms at selected beats, shared by all parts.
RUBATO = [
    (0, 0), (1, 0), (2, -15), (3, -35), (4, -85), (5, -90), (6, -50),
    (10, -45), (12, -75), (14, -50), (22, -55), (24, -30), (28, -65),
    (34, -60), (36, -30), (38, -75), (40, -35), (44, -50), (46, -70),
    (48, -40), (52, -75), (58, -60), (64, -85), (68, -65), (70, -50),
    (80, -60), (82, -85), (84, -45), (88, -65), (96, -65), (98, -45),
    (102, -55), (116, -60), (118, -75), (120, -50), (130, -55),
    (132, -40), (138, -70), (142, -50), (152, -65), (156, -70),
    (160, -45), (168, -60), (176, -45), (180, -65), (182, -45),
    (190, -50), (196, -70), (198, -90), (200, -65), (206, -55),
    (212, -35), (216, -55), (220, -50), (224, -60), (228, -80),
    (229, -75), (229.5, -110), (230, 0), (231, 0),
]


def beat_time():
    # Retain downbeats. Let the three intervening pulses lean halfway
    # towards the straight subdivision to reject score-follower jitter.
    # Join with a shared slope at the beat, including the final ritardando.
    t = (np.array(PULSES, dtype=float)-PULSES[0])/100
    # Leave the last approach intact. The long dissonance before the
    # resolution at beat 231 is followed by a much shorter final hold.
    for j in range(0, 228, 4):
        t[j+1:j+4] = .5*(t[j+1:j+4]+np.linspace(t[j], t[j+4], 5)[1:4])
    intervals = np.diff(t)
    slope = np.r_[intervals[0], .5*(intervals[1:]+intervals[:-1]), intervals[-1]]
    x = np.arange(384)/384
    times = np.concatenate([a + v*x + (3*(b-a)-2*v-w)*x*x + (2*(a-b)+v+w)*x**3
                            for a,b,v,w in zip(t,t[1:],slope,slope[1:])])
    times = np.r_[times,t[-1]]
    times += np.interp(np.arange(len(times))/384, *zip(*RUBATO))/1000
    clock = np.rint(RATE*times).astype(np.int64)
    if len(clock)!=234*384+1 or np.any(np.diff(clock)<=0):
        raise ValueError("Non-monotonic performance clock")
    return clock


CLOCK = beat_time()

# First bar, ordinary gap as a fraction of the step in II, I, pedal,
# then the lead in score ticks on the second of two running sixteenths.
# Both keyboards share that subdivision, including at a hand-off.
TOUCH = [
    (1, .11, .16, .31,  0),    # lower subject, walking feet
    (3, .08, .17, .27,  4),    # longer top and independent short answer
    (8, .09, .14, .30,  8),
    (11,.19, .12, .23,  7),    # reverse the weight after the cadence
    (14,.11, .21, .29,  3),    # detached lower chips
    (18,.07, .18, .26, 10),
    (21,.15, .24, .30,  3),    # cadential lift
    (22,.12, .14, .34,  0),    # the high solitary entry
    (24,.08, .10, .28,  8),
    (27,.13, .08, .22,  5),    # let the left hand sing
    (30,.07, .15, .26,  9),
    (33,.09, .18, .23,  5),    # turn and long notes
    (36,.13, .09, .29,  8),
    (39,.07, .20, .28,  9),    # close upper pairs, spring below
    (43,.09, .14, .33,  8),    # descending sequence
    (46,.14, .10, .29, 12),
    (48,.08, .12, .22,  7),    # dark held notes
    (51,.12, .18, .32,  4),    # opening gesture returns
    (53,.06, .16, .26,  7),
    (56,.11, .12, .28,  3),
    (58,.07, .07, .17,  0),
]


def reading(rows):
    """Keep Suzuki's transcription intact. Play Alain's shorter turns."""
    # Bar 8, its exchange between the hands in bar 33 and its return
    # in bar 55. One upper neighbour, then sustain the principal note
    # under the other hand. Preserve the first two thirty-seconds.
    turns = {(beat*384, hand) for beat, hand in
             ((30, 1), (31, 1), (130, 0), (131, 0), (218, 1), (219, 1))}
    for tick, d, key, ticks in rows:
        if (tick - tick%384, d) in turns:
            if tick%384 > 96:
                continue
            if tick%384 == 96:
                ticks = 284
        yield tick, d, key, ticks


def touch(tick):
    return next(row for row in reversed(TOUCH) if row[0] <= 1+tick//1536)


def relief(tick, d, key, ticks, following):
    bar = 1+tick//1536
    nxt, landing = following
    gap = touch(tick)[d+1]
    leap = abs(landing-key)
    # Give the step after a leap its full weight. A descending line
    # under the other hand's figures needs much less lift than a jump.
    if ticks == 188 and d != 2:
        if bar == 58:
            return .44 if not leap else .23
        if bar in (1, 3, 22, 37, 51, 53):
            return .42 if tick % 384 == 0 else .47
        if not leap:
            return .38
        if leap <= 2:
            return gap + .10
        return gap + (.25 if leap >= 5 else .19)
    if ticks == 92 and d == 2:
        # Three quick touches under a held subject. Leave wind for
        # the octave pipe to speak before the foot comes off.
        return .25 if nxt % 384 else .31
    if ticks == 380 and d != 2 and leap:
        return gap + .08
    if ticks == 380 and d == 2 and bar in (1, 22, 37):
        return .12
    if leap>2:
        gap += .075
    if nxt%384==0:
        gap += .045
    if ticks>=380:
        gap *= .60
    if ticks==92 and leap<=2 and nxt%384 and d!=2:
        gap *= .85 if tick%192==0 else 1.0
    if bar in (10,21,32,50) and tick%1536>=1152:
        gap += .09
    return min(gap,.40)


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
    if articulated:
        rows = list(reading(rows))
    runs = {(t, d) for t, d, _, length in rows if length == 92 and d != 2}

    def played(t, d):
        # Keep the start and end of the pair fixed. A lone sixteenth
        # coming out of an ornament has no running partner.
        if t % 192 == 96 and (t, d) in runs and (t-96, d) in runs:
            return frame(t - touch(t)[4])
        return frame(t)

    following = {}
    after = {}
    for tick, d, key, _ in reversed(rows):
        after[tick, d] = following.get(d, (tick, key))
        following[d] = tick, key
    for tick, division, key, ticks in rows:
        # Retain graces and the written tie at the cadence.
        on, off = frame(tick, articulated), frame(tick+ticks, articulated)
        if articulated and ticks >= 92 and tick < 230*384:
            on = played(tick, division)
            span = played(tick+ticks+4, division)-on
            gap = relief(tick, division, key, ticks, after[tick, division])
            off = on + round(span*(1-gap))
        elif articulated and tick+ticks == 234*384-4:
            # Leave the treble suspended as the foot and left hand lift.
            off = frame(234*384 - (0, 48, 72)[division])
        elif not articulated and ticks >= 92 and tick < 230*384:
            off = min(off, frame(tick+ticks+4, articulated=False)-round(.0105*RATE))
        events.setdefault(division*128+key, []).extend([on, off])
    expected = 1569 if articulated else 1593
    if sum(map(len, events.values())) != 2*expected:
        raise ValueError(f"Expected {expected} key strokes")
    for key, strokes in events.items():
        if any(a >= b for a,b in zip(strokes, strokes[1:])):
            raise ValueError(f"Overlapping or reversed key commands for {key}")
    # Draw a double octave on each manual, a 4' on the pedal, and a
    # Larigot on the upper manual. Only the key times are shared.
    held = list(events.items())
    events.update({i+384: e for i,e in held})
    events.update({i+768: e for i,e in held if i < 128})
    if articulated:
        # The registrant sends in the stopped 8' during the lift before
        # the final pedal E-flat. The 4' flute follows the foot throughout.
        bass = 2*128 + 39
        if events[bass][-2] != frame(230*384):
            raise ValueError("Check the final pedal entrance")
        events[bass] = events[bass][:-2]
    return events


def hz(i):
    if i//128==6:
        return 6*hz(i%128)
    if i//128==5:
        return 2*hz(i%128)
    return 440*2**((i%128+(24 if i>=384 else 0)-69)/12)


def span_rms(width, slit, reach):
    """RMS pressure of a span average relative to one local fluctuation."""
    # Hypothesis for these flues: the lateral covariance falls as sech²(s/b)
    # over the jet half-width b at the lip (JetEdgeExciter::new). Integrate
    # 2 (width-s) sech²(s/b) / width² from 0 to width. This scales both
    # stochastic forces before stepping the plug, leaving mean flow alone.
    u = width / (.45*slit + .08748866*reach)
    if u < 1e-4:
        return 1 - u*u/12
    return math.sqrt(2*(u + math.log1p(math.exp(-2*u)) - math.log(2))) / u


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
    return [length, radius, width, slit, reach, offset, channel, wall, pressure, 293.15,
            span_rms(width, slit, reach), cells, sub]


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


def run(binary, folder, i, card, count, events, capture=None, sheet=None, *, stream=False):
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
                if stream:
                    raw = np.empty((count*card[-1],3), dtype="<f4")
                    if child.stdout.readinto(raw) != raw.nbytes or child.stdout.read(1):
                        raise ValueError(f"Wrong aperture trace length for {i}")
                else:
                    with gzip.GzipFile(folder/f"{i}.ports.gz","xb",compresslevel=1,mtime=0) as dst:
                        shutil.copyfileobj(child.stdout,dst,1024*1024)
                if child.wait(timeout=15):
                    raise ValueError(f"Pipe {i} failed")
            finally:
                if child.poll() is None:
                    child.kill()
        return raw if stream else folder/f"{i}.ports.gz"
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


def perform(binary, root, meta, dest):
    """Send native steps directly to the pitch check and then the receivers."""
    from organ_test import check_performance
    from organ_observer import pipe_order
    bank = meta["bank"]
    order = pipe_order(meta)
    def solve(k):
        strokes = meta["events"][k]
        return run(binary, root/k, int(k), bank[k][0], meta["count"], strokes,
                   inspection(strokes), meta.get("sheet"), stream=True)

    # A 768 kHz trace is 1.56 GiB. Keep a fourth producer off the
    # largest banks while the observer differentiates the current trace.
    with ThreadPoolExecutor(4) as pool:
        jobs = {}
        waiting = iter(order)
        def fill():
            while len(jobs) < 4:
                if len(jobs) == 3 and any(bank[k][0][-1] == 16 for k in jobs):
                    break
                other = next(waiting, None)
                if other is None:
                    break
                jobs[other] = pool.submit(solve, other)
        fill()
        def ready(k):
            jobs[k].result()
            if k == order[-1]:
                (root/"run.json").write_text(json.dumps(meta))
        def read(folder, k, card, count):
            trace = jobs.pop(k).result()
            fill()
            return trace
        if max(check_performance(root, meta, dest, (meta, ready), read)) > 50:
            raise ValueError("A performed pitch missed its target by more than half a semitone")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tuned", type=Path, help="frozen bank.json to perform")
    parser.add_argument("--kelvin", type=float, choices=[273.15, 293.15], default=293.15)
    parser.add_argument("--seconds", type=int, help="short diagnostics only")
    parser.add_argument("--listen", type=Path,
                        help="check and export a full performance without saving .ports.gz")
    parser.add_argument("--stock", choices=["rigid","tin","gold"], default="rigid")
    args = parser.parse_args()
    root = args.output
    if args.listen and (not args.tuned or args.seconds is not None or not __debug__):
        parser.error("--listen requires --tuned, the complete movement and enabled assertions")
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
    count = RATE*args.seconds if args.seconds else PERFORMANCE_FRAMES
    for card, _ in bank.values():
        card[9] = args.kelvin
    extra = dict(stock=args.stock,sheet=sheet) if sheet else {}
    meta = dict(count=count, events={str(i): v for i,v in events.items()}, bank=bank,
                rate=RATE, kelvin=args.kelvin, complete=args.seconds is None, **extra)
    if args.listen:
        perform(binary, root, meta, args.listen)
        return
    def play(i):
        card = bank[str(i)][0]
        run(binary, root/str(i), i, card, count, events[i],
            None if args.seconds else inspection(events[i]), sheet)
        print("finished", i, flush=True)
    with ThreadPoolExecutor(4 if sheet else 3) as pool:
        list(pool.map(play, sorted(ids,key=lambda i:-bank[str(i)][0][-1])))
    (root/"run.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
