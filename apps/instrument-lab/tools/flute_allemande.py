"""Offline score player for the moving-port jet experiment. See flute-allemande.md."""
import argparse
import csv
import functools
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from wind_phrase import airway_parameters, free_breath, velocity_head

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
    # Recover the physical height from each closed branch on the D4 card.
    # Remove the matching volume that live_duct will add back. The two
    # G# chimneys share a section there. Use a single equivalent station
    # of normal radius here. Same machining for the three foot vents.
    closed = next(folder.glob("flute-d4-pf661*opening-losses.performance"))
    heights = {int(r[2]):float(r[3]) for line in closed.read_text().splitlines()
               if (r:=line.split()) and r[0]=="duct_section"}
    holes = []
    for j, (pos,radius) in enumerate(zip(x, radii)):
        ratio = radius/.0095
        match = radius*ratio*(1+.207*ratio**3)/8
        holes.append([pos, radius, heights[min(10+2*j,34)]-match, .0095])
    # Uniform column, ideal mixture. Coltman's fractions as on the PF-661 card.
    temperature = 278.15 if cold else 299.30
    molar = .028965 if cold else np.dot([.7546, .1788, .009, .0242, .0334],
                                      [.028013, .031999, .039948, .04401, .018015])
    rho = float(101325 * molar / (8.314462618 * temperature))
    nu = 1.716e-5 * (temperature/273.15)**1.5 * 384.15 / (temperature+111) / rho
    gas = [rho, 1.4*101325, nu]
    stub = sections[2][0]
    # Approximate the family of cups by the largest sealing face.
    # The pictured leather projects 0.82 mm outside the port and the
    # rolled seat is 0.45 mm across. Use the actual radius of each
    # vent in the duct's moving-disk load. Both dimensions are estimates.
    cover = [max(radii)+.00082, .00045]
    spec = [cells, sub, PORTS, length, stub, .00009, .005 + .43*np.sqrt(.00009),
            *gas, *bore, *np.ravel(holes), *cover]
    return dict(length=length, stub=stub, holes=holes, bore=bore.tolist(), gas=gas,
                cells=cells, sub=sub, cold=cold, ventCover=cover), " ".join(map(str, spec))


def pads(midi):
    low = midi-12 if 74 <= midi <= 85 else midi
    opened = set(range(76-low, 17))
    if low == 66:
        opened.remove(12)
    if midi in (74, 75):
        opened.add(3)
    if midi == 86:
        opened = {3, *range(9, 17)}
    # Woodwind Fingering Guide, basic third octave, on this B foot.
    # These are open holes, including linked cups, in bore order.
    if midi == 87:
        opened = {8, *range(13, 17)}
    if midi == 88:
        opened = {7, *range(12, 17)}  # split E closes the lower G cup
    if midi == 89:
        opened = {6, *range(11, 17)}
    if midi == 90:
        opened = {5, 6, 10, 11, *range(13, 17)}
    if midi == 91:
        opened = {4, *range(9, 17)}
    if midi == 92:
        opened = {3, 4, *range(8, 17)}
    if midi == 93:
        opened = {3, 7, 8, *range(11, 17)}
    if midi == 94:
        opened = {2, 3, 6, 7, 8, 11, 12, 14, 15, 16}  # D trill
    if midi == 95:
        opened = {1, 5, 6, 9, 10, 11, 12, 14, 15, 16}  # D sharp trill
    if midi == 96:
        opened = {4, 8, 11, 12, 14, 15}  # gizmo closes just the B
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
    # Optional independent check against the absolute-pitch engraving
    # used to make the shared four-movement TSV.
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
    # A clock for each strain. The written clock marks the audible beat.
    # Move the tongue and keys early enough for the bore to speak.
    clock = DATA / "descriptions/players/flute-allemande-clock.tsv"
    starts, pauses = [], {}
    last_beat = None
    for line in clock.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        bar, after, gap, *times = map(int, line.split())
        idx = len(starts)
        if ([n[3] for n in notes[idx:idx+len(times)]] != [bar]*len(times)
                or not 0 <= after <= len(times)):
            raise ValueError("Performance clock does not follow the engraving")
        if gap:
            pauses[idx+after] = 10*gap
        for t in times:
            # Start moving before the beat. Long columns and the two
            # vented fingerings need a head start, especially low D.
            i = len(starts)
            key = notes[i][2]
            lead = {62: 78, 63: 45, 64: 45, 65: 40, 66: 30, 67: 30, 68: 30,
                    74: 36, 75: 58, 76: 23, 86: 25, 88: 25}.get(key, 15)
            # E5 speaks slowly coming down from the upper line. In
            # the other direction the open F can cut the E short.
            # Give the pair room, especially after a cadential turn.
            if i and key == 76 and notes[i-1][2] >= 78:
                lead += 45 if bar in (19,20) and notes[i-1][2]==78 else 22
            if i and key == 77 and notes[i-1][2] == 76:
                lead -= 30
            if i and key == 77 and notes[i-1][2] == 79 and i+1 in pauses:
                lead += 42
            if i and key == 64 and notes[i-1][2]-key >= 9:
                lead = 10  # the hands already anticipate the leap
            # On the step down to B, the vented D was starting well
            # before the pulse and making the B sound late. Keep that
            # head start on the quicker D in bar 36. Likewise let E
            # ring a little longer going to the B flat in the high calls.
            answer = notes[i][0] >= 76
            if key == 74 and notes[i+1][2] == 71:
                if bar in (12, 34, 38, 45):
                    lead -= 34
                elif bar in (8, 43):
                    lead -= 16
            if key == 82 and (bar in (6, 11) or (bar == 10 and i-idx == 6 and answer)):
                lead -= 22
            if key == 79 and bar == 10 and i-idx == 15 and answer:
                lead += 30
            if i in pauses:
                lead = {67: 35, 69: 48, 75: 60, 79: 40}.get(key, 15)
                if key in (64,65):
                    lead = 0
                if bar in (26,29):
                    lead = 15
            release = 10*t-25
            if not i:
                # Give the first pickup a little air before the E.
                # There is no previous fingering to release here.
                lead = -30
            if key == 72 and i and notes[i-1][2] == 79:
                # The lower C takes longer to speak coming off the G.
                # Leave room for the short G in the first group.
                lead = min(lead+34, release-starts[-1]-114)
            if last_beat is not None:
                gap = pauses.get(i,0)
                if release-last_beat-gap < 80:
                    raise ValueError(f"Short or overlapping beat {i} in bar {bar}")
                lead = min(lead, max(0, release-gap-starts[-1]-90))
            last_beat = release
            starts.append(release-lead)
    if len(starts) != len(notes):
        raise ValueError("Incomplete performance clock")
    starts.append(216205)  # let the last A go
    for i,note in enumerate(notes):
        note[:2] = starts[i], starts[i+1]-pauses.get(i+1,0)
        if note[1]-note[0] < 80:
            raise ValueError(f"Short or overlapping gesture {i} in bar {note[3]}")
    return notes


def voice(notes, t, nominal, supply):
    """A supported attack can use quite different lips from the body
    of a note. Recover the measured playing pressure on the long line
    while preserving W/h and flight phase. All numbers here concern
    how the player blows. No microphone or output levels are read.
    """
    a,_,m,_ = np.array(notes).T
    # Share the logarithmic distance between the launch pressure
    # and the measured mf scale. Leave the high cross-fingerings alone.
    participation = np.interp(m,[62,72,73,74,76,79,84,86],
                              [0,0,1,.2,.2,1,1,0])
    g = (supply / nominal)**(.5*participation)
    factor = np.interp(t,np.column_stack((a-24,a+24)).ravel(),
                       np.column_stack((np.r_[g[0],g[:-1]],g)).ravel())
    for i,(begin,_,key,_) in enumerate(notes):
        # Keep support while the upper mode catches. During a rapid
        # drop out of the third register keep the lips forward until
        # the destination mode has had time to establish itself.
        if key in (74,75,76,82,86,88,93):
            entering = i and m[i-1] < 74 and key==76
            hold = 90 if entering else 36
            span = slice(max(0,begin-40),begin+hold+58)
            u = t[span]-begin
            weight = np.clip(np.maximum((-5-u)/35,(u-hold)/58),0,1)
            factor[span] = 1+(factor[span]-1)*weight
    return factor


def breathing_line(notes, t):
    # One arc between consecutive inhalations. Each row gives the crest
    # as a fraction of time, the attack, the crest and the parting
    # gesture in relative lip travel. The second strain starts at bar
    # 20, across the lighter of the two cadential turns. These are
    # readings of Bach's voices, not levels from the Pahud recording.
    shapes = [
        (.22,1.01,1.07,.93), (.62,.94,1.05,.94), (.82,.93,1.06,1.01),
        (.27,1.04,1.06,.96), (.58,.92,1.05,.93), (.41,.99,1.05,.94),
        (.69,.95,1.06,.93), (.20,1.02,1.06,.96), (.37,1.,1.06,.93),
        # Return. Reserve air at the beginning, lean later.
        (.54,.96,1.03,.90), (.34,1.,1.04,.92), (.82,.92,1.03,.94),
        (.17,1.01,1.04,.93), (.55,.90,.97,.90), (.36,1.,1.06,.95),
        (.57,.92,1.05,.89), (.27,1.,1.06,.94), (.39,.97,1.05,.91),
        # The low reply after the cadence, then the rising sequences.
        (.65,.92,1.02,.90), (.80,.91,1.04,.99), (.33,.98,1.04,.96),
        (.50,.91,1.06,.97), (.23,1.01,1.04,.93), (.67,.96,1.05,1.),
        # Two separate lifts in bar 39, on either side of the low B.
        (.62,1.,1.04,.98), (.52,.94,1.03,.94), (.81,.94,1.03,1.), (.22,1.,1.05,.92),
        (.68,.97,1.05,.95), (.34,1.,1.02,1.),
    ]
    spans = []
    left = notes[0][0]
    for i,(_,right,_,_) in enumerate(notes):
        if i+1==len(notes) or notes[i+1][0]>right:
            spans.append((left,right))
            if i+1<len(notes):
                left=notes[i+1][0]
    x,y=[],[]
    for (left,right),(crest,attack,apex,leave) in zip(spans,shapes):
        x.extend([left,left+crest*(right-left),right])
        y.extend([attack,apex,leave])
    return np.interp(t,x,y)


def ease(x):
    y = np.clip(x,0,1)
    return y*y*(3-2*y)


def glide(x):
    """Blend a gesture over half a measured 43 Hz frame either side."""
    window = np.hanning(25)
    return np.convolve(np.pad(x,12,mode='edge'),window/window.sum(),mode='valid')


@functools.cache
def touch_binary():
    build = subprocess.run(["cargo", "-Zscript", "build", "--release", "--jobs", "2",
                            "--manifest-path", "tools/key_touch.rs", "--message-format=json"],
                           cwd=ROOT, capture_output=True, text=True, timeout=120)
    if build.returncode:
        raise RuntimeError(build.stderr + build.stdout[-2000:])
    return next(r["executable"] for r in map(json.loads, build.stdout.splitlines())
                if r.get("executable") and r["target"]["name"] == "key_touch")


def perform(intent, *, score_timing=False, contacts=False):
    """Resolve key contacts and lip motion on the player's 1 ms clock."""
    rows = np.ascontiguousarray(intent, dtype="<f4")
    if contacts and not score_timing:
        raise ValueError("Contact trace requires the recital clock")
    mode = ["score", "contacts"] if contacts else ["score"] if score_timing else []
    result = subprocess.run([touch_binary(), *mode], input=rows.tobytes(),
                            stdout=subprocess.PIPE, check=True, timeout=45)
    data = np.frombuffer(result.stdout, "<f4")
    if contacts:
        return data[:rows.size].reshape(rows.shape), data[rows.size:].reshape(len(rows), 50)
    return data.reshape(rows.shape).copy()


def syllables(notes):
    """Resolve the two readings into attacks before shaping the breath.

    Each sign belongs to the departing note, including across a bar line.
    A dash carries the jet, d brushes, t separates, s lifts. These are
    playing choices after listening to BQE9_Sb24io, not marks by Bach.
    """
    strokes = {
        # Step off the first E, carry A–G sharp–A, brush C. The second
        # turn starts another pulse on A and separates at the crest.
        1: 't--d--dtt-dt--t',  2: '-d-td---s--sd---',  3: 'ds-st--ds--st---',
        # A short complete seal before the top E, as on its return.
        # A brush leaves enough air for the lower mode of the split
        # fingering to speak first.
        4: '---s-ttd--dsd---', 5: 's--td--sts--d---',  6: '--t--tst---d----',
        7: 's--d-s--t--d--st', 8: '--t--ds--dt--tss',  9: 'st--ttdtdt--st--',
        10:'td--ss--tt--st-d',11:'dt--dtttt------s',  12: 's---d--s---t---d',
        13:'sd--t---st--d---',14: '---ts--d---tt--s', 15: '--dtt--tss-dt---',
        16:'s--tt--td--dt---',17: 'sd-st--tt--dt--d', 18: 's---d--t---ts---',
        # Give the resolution its own onset. The next E speaks on
        # unchanged keys under a second, shorter consonant.
        19:'---sttts',        20: '---stttd---dt--',  21: 'ttttssssts--t--s',
        22:'s--sd---d--s---s',23: '--dsd---s--td---', 24: '---tds-dts-dt---',
        25:'---dt-d-dt-dtd--',26: 's---tsdsd---t--d', 27: 'd---t--td---d--s',
        28:'td-----st--tt---',29: 'ss--tsdtdt--st--', 30: 'ts--st-sdt--t--t',
        # Carry the ascent over the A and through the lower neighbour
        # into bar 34. Breathe after G sharp.
        31:'tt--d--dt---t---',32: 's---d--d----d---', 33: 'st--s--td-------',
        34:'sd----tdt--tt---',35: 'ds-st--d---dt---', 36: 'ss--t--tst--d---',
        # Descending scale and long rising answer before the high calls.
        37:'t--ts---d-------',38: '--tt---td---dsst', 39: 'tt-dst-ss--sss--',
        40:'s---sd--s--td---',41: 's-dt---td--ts---', 42: 'ss-dtt--ds-tt--t',
        43:'t---d--td---d---',44: 'd-s--tt-sdddtttt', 45: 'd--stdtds---ttdt',
        46:'tstst---s--dt--d',47: '-s-tssts-',
    }
    answer = {
        # Tongue the drop from F to G sharp in bar 3. The shorter F on
        # the repeat leaves no time for the first pass's full lift.
        1: 's--td--td----s-',  2: 'dt-tt--dtd-sd--t',  3: '--dtt---t--st---',
        4: 's--sd--d--dsd--d', 5: 's--sd--st--d---d',  6: '-dt--tt---sd---d',
        7: 's---tdt--dt---ss', 8: '-dd--tsd--d--ts-',  9: 'st--tdsst---t-st',
        10:'d---st--td--dtsd',11: 'tt--dtts---d---s', 12: 'ss--d---dt----dt',
        13:'sd--t--td---ts--',14: 'st-std-t---td--s', 15: '--sdt--tss-dt--s',
        16:'t--tt--st--dt--s',17: 'st-tt--tt--dt--d', 18: 's--td---d--sst--',
    }
    repeat = False
    departure = 't'
    for i,(a,_,key,bar) in enumerate(notes):
        # A fingering survey has no place in the Allemande. In particular
        # it can have many more notes than the opening bar's fifteen.
        if bar==0:
            yield i, False, 't'
            continue
        if not i or bar!=notes[i-1][3]:
            j = 0
            repeat |= bool(i and bar==1)
            group = answer[bar] if repeat and bar < 19 else strokes[bar]
        attack, departure = departure, group[j]
        if not i or a>notes[i-1][1] or key==notes[i-1][2]:
            attack = 't'
        else:
            old = notes[i-1][2]
            step = abs(key-old)
            # Free the lower mode on the E6 to B flat descent. Give
            # leaps and the second-register E a fresh launch.
            if old==88 and key==82:
                attack = 't'
            elif step>=9 or (old<=73 and key==76) or (key>=86 and step>4):
                if attack!='s':
                    attack = 't'
            elif step>=7 and attack=='-':
                attack = 'd'
        yield j, repeat, attack
        j += 1


@functools.cache
def pressure_gesture():
    """Vauthrin's measured A5 pressure deviations, one knot per 10 ms."""
    source = DATA/"descriptions/players/flute-a5-vauthrin-fig8-10-pressure.txt"
    pulse = np.fromstring(' '.join(r for r in source.read_text().splitlines()
                                    if not r.startswith('#')), sep=' ')
    # Equivalent sinusoidal amplitude over three developed cycles.
    depth = np.sqrt(2*np.mean(pulse[46:106]**2))
    # Descending zero crossings, interpolated in milliseconds.
    def crossing(i):
        return 10*(i+pulse[i]/(pulse[i]-pulse[i+1]))
    return pulse, depth, crossing(46), crossing(105)


def gestures(notes):
    # These are the desired mouth positions and fingering commands.
    table = measured()
    # Rehearsal objective: peak quadrature of the volume drive. Aim for
    # a quarter-period flight, keeping measured lip geometry where possible.
    # The desired frequency is used only by this player, never by the pipe.
    for key in range(62,94):
        p, w, h, span = table[key]
        freq = 440*2**((key-69)/12)
        # Favour a longer flight over the competing third mode at
        # the foot of the second register. Return to quadrature up high.
        phase = np.interp(key, [62,64,68,73,74,75,76,78,81,83,86],
                         [.251,.269,.25,.25,.285,.254,.285,.285,.271,.271,.25])
        speed = freq*w/(.4*phase)
        table[key,0] = np.clip(.5*1.18*speed**2,230,1500)
        table[key,1] = max(.0035, min(w, np.sqrt(2*1500/1.18)*.4*phase/freq))
        if key > 88:
            # Bring the lips forward and narrow the slot together on
            # the fourth mode. Preserve jet aspect ratio at shorter reach.
            table[key,1:3] *= 1-(key-88)*.05
    # Keep the vents and receiver running through the longest gallery
    # image path after release (50 traversals of the 16.7 m wall).
    t = np.arange(notes[-1][1]+2601)
    start, stop, pitches, _ = np.array(notes).T
    # Advance the lips as the column shortens. Vary jet dimensions
    # together at constant W/h, and pressure as the square of reach
    # to keep flight time and the hydrodynamic Strouhal number.
    shape = np.interp(pitches,[62,69,76,81,84,88,93],[1.19,1.09,1.045,1,.93,.82,1])
    target = np.array([[*table[m], .00029, *pads(m)] for m in pitches])
    target[:,0] *= shape**2
    target[:,1:4] *= shape[:,None]
    target[:,4] *= shape*np.interp(pitches,[62,74,79,87,93],[.48,.75,.83,.68,.70])
    voicing = voice(notes,t,target[:,0],measured()[pitches,0])
    # Attacks across the break need extra support until the upper
    # mode has established itself.
    for i in range(1,len(notes)):
        if pitches[i-1] <= 73 and 76 <= pitches[i] <= 79:
            if pitches[i] >= 77:
                target[i,0] *= (.285/.257)**2
    current = np.clip(np.searchsorted(start,t+24,side="right")-1,0,len(notes)-1)
    previous = np.maximum(0,current-1)
    dt = t-start[current]
    controls = target[current].copy()
    controls[:,:5] = target[previous,:5]+(controls[:,:5]-target[previous,:5])*ease(.5+dt/48)[:,None]
    for i in range(1,len(notes)):
        # Begin muscle recruitment under the departing syllable.
        quick = pitches[i]==76 and pitches[i-1]<=66 and stop[i]-start[i]<=170
        lead = 20 + (5 if quick and start[i]==stop[i-1] else 0)
        a = start[i]
        controls[max(0,a-24):max(0,a-lead),5:] = target[i-1,5:]
        controls[max(0,a-lead):a,5:] = target[i,5:]
    # A long phrase arc and an answering voice on the repeat.
    energy = np.interp(t/1000,
        [0,2,4,6,7,10,14,16,20,26,31,36,39,44,48,55,59,62,63,67,70,77,83,88,
         94,101,110,117,121,125,129,137,141,143,150,154,160,164,168,174,181,187,
         191,194,199,203,207,210,213,216.205],
        [.96,1.05,1.0,1.04,.95,.98,.94,1.04,.96,1.03,1.02,.98,.92,1.04,.97,
         1.06,1.,.85,.92,.99,.94,1.,1.03,.95,1.,.97,1.03,1.04,1.,.90,.94,
         1.06,.97,.93,1.05,.99,1.02,.93,1.04,1.,1.07,.96,1.01,1.05,.95,1.05,
         1.08,.94,1.05,.85])
    # Cross the beat accents with a longer line through the breath.
    # Keep full support at D6 and above, and at the register break.
    sustain = np.interp(t, start, np.interp(pitches,[72,74,76,79,83,86],[1,.25,.2,1,1,0]))
    energy *= 1+sustain*(breathing_line(notes,t)-1)
    # The pressure trace captures the change of depth and rate as
    # a sustained note opens up. Use its Pa deviations on long holds.
    # Fletcher (1975), §V, measured a pressure excursion around a tenth
    # of the mean. Use that fraction on sustained vowels.
    pulse, pulse_depth, cycle_start, cycle_end = pressure_gesture()
    supported = np.zeros_like(t,dtype=float)
    wave = np.zeros_like(t,dtype=float)
    # Carry a single air stream through groups. Read deviations about the
    # median of the *player's* independent D4 pressure trace at its native
    # cadence. Reflect at the ends rather than repeating a sinusoid.
    calibration = next((DATA/"descriptions/flute").glob("flute-d4-pf661*opening-losses.performance"))
    pressure = np.array([float(row[4]) for line in calibration.read_text().splitlines()
                         if (row := line.split()) and row[0]=="event" and row[3]=="pressure-pa"])
    body = pressure[12:-10]
    phase = (t*.043) % (2*(len(body)-1))
    wave[:] = np.interp(np.minimum(phase,2*(len(body)-1)-phase),
                        np.arange(len(body)), body-np.median(body))
    breath = np.ones(len(t))
    breath[:start[0]] = 0
    blade = np.zeros(len(t))
    marks = list(syllables(notes))
    joined = [stroke=='-' for _,_,stroke in marks]
    for i,(a,b,key,bar) in enumerate(notes):
        j, repeat, articulation = marks[i]
        step = abs(key-pitches[i-1]) if i else 0
        new_air = i==0 or a>stop[i-1]
        across = i>0 and pitches[i-1]<=73 and key==76
        quick_leap = across and step>=10 and b-a<=170
        if across:
            # Launch the second mode, then relax before the neighbouring
            # third resonance can take over. No change in fingering.
            controls[a:b,0] *= 1+((.285/.25)**2-1)*ease((a+94-t[a:b])/65)
            if quick_leap or (bar in (6,8) and b-a<=170):
                # Both the C-E-F figure and a short E after a wide leap
                # need a quicker crossing before the next key moves.
                controls[a:b,1] *= 1-.08*ease((a+80-t[a:b])/63)
        falling = i > 0 and key == 82 and pitches[i-1] == 88 and not new_air
        # Time to leave the tongue seated, then to clear the jet.
        if articulation!='-':
            clear = key>=76 and step<7 and b-a>=146
            width = {'d': 29 if clear else 25, 't': 46, 's': 76}[articulation]
            if new_air:
                width = 66
            elif step>=12 or across or (step>=7 and key<=65):
                width = 66
            elif bar in (19,20) and j==6:
                width = 60
            elif bar in (19,20) and j==7:
                # A second E on unchanged keys. Let the tongue separate
                # it from the resolution of the trill on the first pass.
                width = 55 if bar==19 else 37
            elif falling:
                width = 35
            elif repeat and bar==13 and j==4:
                width = 91
            elif repeat and bar==14 and j==4:
                width = 76
            elif i:
                # Never take the whole body of a passing note for
                # the next consonant. Give the low mode time to grow.
                budget = (a-start[i-1]) * (.27 if pitches[i-1]<=65 else .44)
                width = min(width, int(budget))
                if key in (74,75) or pitches[i-1] in (74,75):
                    width = min(width, 26)
                if key in (77,79) and b-a<=155 and step<5:
                    width = min(width, 25)
            if key==62 and i and pitches[i-1]==69 and not new_air:
                # Leave the inner A audible between the vented D and
                # the low reply, even at the quickest return in bar 26.
                width = min(width, int(.30*(a-start[i-1])))
            if across and pitches[i-1]==69 and not new_air:
                # Don't cut the short bass pivot out of G–A–E.
                width = min(width, int(.28*(a-start[i-1])))
            window = slice(max(0,a-width-10),a+54)
            u = t[window]-a
            if bar in (19,20) and j==6:
                # Take the tongue off just before the right hand
                # settles. The new E needs time to build from rest.
                u = u+10
            # Release with the slot already forward at the top. A slow
            # ramp here can let the neighbouring third mode speak first.
            # A brisk release excites the pipe as the jet clears the
            # tongue. Avoid a long ramp through a neighbouring regime.
            lift = ease((19-u)/6) if key>88 else ease((8-u)/7)
            if articulation=='d':
                # Brush across a running stream. Clear more gradually
                # than a separated attack, centred on the same beat.
                lift = ease((11-u)/13)
            if new_air or step>=12 or (key==77 and pitches[i-1]-key>=9):
                lift = ease((11-u)/14)
            if across:
                lift = ease((8-u)/3) if quick_leap else ease((11-u)/6)
            # A light brush approaches the upper teeth without pressing
            # through the ridge. A wider skip needs a full stop.
            stroke = (.965 if clear else .93) if articulation=='d' and step<7 else 1.
            if bar==1 and j==4 and not repeat and articulation=='d':
                stroke = .96
            blade[window] = np.maximum(blade[window], stroke*ease((u+width)/17)*lift)
            controls[window,4] *= 1-.53*ease(1-abs(u-9)/42)
            if key in (74,75):
                controls[window,2] *= 1-.14*ease(1-abs(u-18)/36)
            if key==79 and i and pitches[i-1]<=64:
                # Suppress the low mode on the last E4 to G5 skip.
                controls[window,1] *= 1-.025*ease(1-abs(u-12)/40)
        sl = slice(a,b)
        progress = (t[sl]-a)/(b-a)
        lean = (.055,.012,-.024,-.009)[(j+(bar==1))%4]
        energy[sl] *= 1+lean*np.sin(np.pi*progress)
        if not joined[i]:
            # One breath accent and one roll of the lips per syllable.
            # The fingers and metric accents can move inside this arc.
            end = i
            while end+1<len(notes) and joined[end+1]:
                end += 1
            span = slice(a,stop[end])
            arc = (t[span]-a)/(stop[end]-a)
            if b-a<500:
                depth = .075 if end!=i or articulation=='d' else .11
                energy[span] *= 1+depth*(np.sin(np.pi*arc**.74)-.68)
            controls[span,4] += .000066*np.cos(2*np.pi*(.82*arc+.14))
        if key>88:
            # Advance towards the knife edge to shorten convection and
            # avoid locking to the lower mode. Pull back as the column
            # catches, then roll away on the long diminuendo.
            controls[sl,4] *= .48+.52*ease((progress-.61)/.39)
            onset = slice(a-23,a+390)
            rel = t[onset]-a
            controls[onset,1] *= 1-.21*ease((rel+23)/25)*ease((390-rel)/190)
        # A turn by the right hand in each ending. The G above F sharp
        # opens two pads. Stay on the F sharp air setting throughout.
        if bar in (19,20) and key==78 and b-a>500:
            # The upper neighbour takes time from the preceding C. Hold
            # it, then make successively lighter taps. Settle on F sharp
            # sooner on the return, leaving room for the bass response.
            turns = ([(4,179),(280,75),(449,55),(566,47),(667,33)]
                     if bar==19 else [(4,184),(332,57),(483,40)])
            for delay_ms, dwell in turns:
                # Release and re-press the right ring finger. The spring
                # and shared F sharp bar carry their own state through the turn.
                first = max(0,a+delay_ms-20)
                last = a+delay_ms+dwell-23
                controls[first:last,5+8] = 1
                controls[first:last,5+11] = 1
        answering_a = bar==44 and key==81 and b-a>360
        if b-a>500 or answering_a:
            u = np.arange(b-a)
            # Carry the oscillation through the long fermata without
            # restarting the quiet beginning of the source gesture.
            rate = 1+.12*np.sin(np.pi*progress)-.18*progress**2
            if key==93:
                # Let the fermata settle before opening out the pulse.
                # Hasten into the two swells, broaden on the release.
                rate = np.interp(progress,[0,.11,.26,.39,.54,.69,.82,1],
                                 [.65,.75,1.15,.96,1.12,.91,1.04,.76])
            clock = np.cumsum(rate) + (200 if answering_a else 0)
            # Repeat at a pair of descending zero crossings. Ease back
            # to the stream of the next figure before leaving the hold.
            phase = np.where(clock<cycle_end,clock,cycle_start+(clock-cycle_end)%(cycle_end-cycle_start))
            weight = ease(u/36)*ease((b-a-u)/62)
            wave[sl] += weight*(np.interp(phase,10*np.arange(len(pulse)),pulse)-wave[sl])
            if key==93:
                # Release the abdominal pulse before the pressure
                # falls through the oscillation threshold. Carrying
                # it to the end can sound a second, tiny attack.
                wave[sl] *= ease((u-90)/460)*ease((b-a-u-105)/305)
            energy[sl] *= 1+.045*np.sin(np.pi*progress)-.045*progress**3
            if (len(notes)>1 and key in (64,76,93)) or answering_a:
                supported[sl] = weight*wave[sl]
                roll_depth = .09 if key>88 else .04
            else:
                roll_depth = .14 if key>88 else .07
            controls[sl,1] *= 1-roll_depth*wave[sl]/45.
            if key>88:
                # Change both the opening and the aim during the release.
                controls[sl,2] *= 1+.18*wave[sl]/45.*ease((u-280)/320)*ease((b-a-u)/270)
                # Roll towards the edge on the diaphragm pulse, then
                # release the aim before the tongue cuts off the stream.
                roll = ease((u-290)/430)*ease((b-a+60-u)/220)
                controls[sl,4] -= .23*controls[sl,2]*wave[sl]/45.*roll
                controls[sl,4] = np.clip(controls[sl,4],0,.48*controls[sl,2])
                energy[sl] *= 1-.06*ease((u-220)/600)*ease((b-a+60-u)/220)
                energy[sl] *= 1+.105*progress**3-.035*ease((progress-.73)/.27)
        if i+1==len(notes) or start[i+1]>b:
            breath[b:start[i+1] if i+1<len(notes) else None] = 0
            release = 110 if key>88 else 215
            length = min((b-a)*.32,68 if answering_a else release)
            breath[sl] *= ease((b-t[sl])/length)
    # Roll inward in the running line, outward with the diaphragm on
    # the sustained answers. Ease through neutral between the two.
    # Bound travel by Onogi's player offsets as a fraction of jet height.
    travel = np.minimum(.49*controls[:,2]-controls[:,4], controls[:,4]+.01*controls[:,2])
    controls[:,4] -= travel*np.clip((wave-2*supported)/(.1*controls[:,0]),-1,1)
    # Keep the tongue independent of the slower lip and breath motion.
    controls[:,4] = glide(controls[:,4])
    energy = glide(energy)
    mean = np.minimum(controls[:,0]*energy**2,1500)
    controls[:,0] = breath*(mean*(1+.1*supported/pulse_depth) + wave-supported)
    controls[:,1:4] *= energy[:,None]
    # Pivot farther forward for D6 and E6, keeping the time of flight
    # while reducing the air spent on these short hand-offs.
    for a,b,key,_ in notes:
        if key in (86,88):
            sl=slice(max(0,a-24),b+24)
            u=t[sl]-a
            # The isolated position survey still uses the relaxed reach.
            relief = .045 if len(notes)>1 else .12
            reach=1-relief*ease((np.minimum(u,b-a-u)+24)/48)
            controls[sl,0] *= reach**2
            controls[sl,1:5] *= reach[:,None]
    controls[:,0] *= voicing**2
    controls[:,1:5] *= voicing[:,None]
    # Pass the upper voice lightly after the attack. Scale reach, slot
    # and jet speed together to keep the same convective travel time.
    for a,b,key,_ in notes:
        if 77 <= key <= 85:
            sl = slice(max(0,a-24),b+24)
            u = t[sl]-a
            weight = np.interp(key,[77,81,83],[.2,.8,1.])
            relax = 1-.17*weight*ease((u+5)/60)*ease((b-a+24-u)/48)
            controls[sl,0] *= relax**2
            controls[sl,1:5] *= relax[:,None]
    # The slot cannot retreat past the near side of the oval.
    controls[:,1] = np.minimum(.009874,controls[:,1])
    # A leap down to the bottom D leaves the full length of the bore
    # sounding. Keep the long reach, ease the supply and narrow the
    # aperture together. Advancing the lips here can excite the sixth
    # mode. On a leap to high E, use the same short forward gesture as
    # the second-register E attack.
    for i,(a,b,key,_) in enumerate(notes):
        if not i:
            continue
        if key==62 and pitches[i-1]-key>=9:
            sl = slice(max(0,a-24),b+24)
            u = t[sl]-a
            relax = ease((u+24)/30)*ease((b-a+24-u)/48)
            controls[sl,0] *= (1-.09*relax)**2
            controls[sl,2:5] *= (1-.18*relax)[:,None]
        elif key in (64,74) and pitches[i-1]-key>=9 and a==stop[i-1]:
            # Prepare the lower voice while the tongue is down. Advance
            # the hands and lips together, then let the clock catch up.
            # Keep the return longer than 1.5 times the lead so the
            # smoothstep never reverses the key travel.
            advance = 24 if key==64 else 20
            sl = slice(max(0,a-60),min(b,a+100))
            u = t[sl]-a
            lead = advance*ease((u+60)/15)*ease((u[-1]-u)/48)
            blade[sl] = np.interp(u+lead,u,blade[sl])
            for col in range(controls.shape[1]):
                controls[sl,col] = np.interp(u+lead,u,controls[sl,col])
            sl = slice(max(0,a-24),b+24)
            u = t[sl]-a
            if key==64:
                # Wide, shallow slot and a gentle start on low E.
                settle = ease((u+24)/30)*ease((b-a+24-u)/48)
                controls[sl,0] *= (1-.11*ease((u+24)/21)*ease((75-u)/34))**2
                controls[sl,2] *= 1-.2*settle
                controls[sl,3] *= 1+.22*settle
                controls[sl,4] *= 1-.78*settle
            else:
                # Centre the stream until the vented D speaks.
                controls[sl,4] *= 1-.6*ease((u+24)/25)*ease((110-u)/70)
        elif key==77 and key-pitches[i-1]>=8:
            # A low A or G sharp can carry the lower mode into F5,
            # particularly in cold air. Shorten transit for the attack
            # in both climates, then relax into the lighter upper line.
            sl = slice(max(0,a-24),a+100)
            u = t[sl]-a
            controls[sl,1] *= 1-.11*ease((u+24)/27)*ease((100-u)/62)
        elif key==88 and key-pitches[i-1]>=4:
            sl = slice(max(0,a-24),a+110)
            u = t[sl]-a
            focus = .08 if key-pitches[i-1]==4 else .12
            controls[sl,1] *= 1-focus*ease((u+24)/26)*ease((110-u)/70)
        elif key>88 and b-a>500:
            # Centre the jet as pressure falls. A full roll late in the
            # fermata can lose contact with the edge and re-attack.
            sl = slice(a,b)
            u = t[sl]-a
            steady = ease((u-180)/270)*(.35+.455*ease((u-2450)/670))
            controls[sl,4] += steady*(.15*controls[sl,2]-controls[sl,4])
    # Sing out the lower voice. Let the long tube catch first, then
    # accelerate the jet and open the lips as they come forward. An
    # earlier push or a much shorter transit can jump up an octave.
    for i,(a,b,key,_) in enumerate(notes):
        if key <= 69:
            sl = slice(a,b+15)
            u = t[sl]-a
            weight = np.interp(key,[64,67,69],[1,.65,.28])
            push = weight*ease((u-15)/65)*ease((b-a+15-u)/50)
            controls[sl,0] *= (1+.30*push)**2
            controls[sl,1] *= 1-.04*push
            controls[sl,2] *= 1+.18*push
            if i and key==62 and pitches[i-1]-key>=14:
                # After G5, let the first puff die away as the bore
                # fills. Keep the slot open but aim near the edge.
                # A sustained push can feed the fifth mode instead.
                settle = ease((u-52)/53)*ease((b-a-u-52)/47)
                p, _, h, span, offset = controls[sl,:5].T
                p *= (1-.26*settle)**2
                offset += settle*(.11*h-offset)
                ratio = 1+.08*settle
                h *= ratio
                offset *= ratio
                span /= ratio
    if len(notes)>1:
        phrase(notes, t, controls, joined, wave, blade)
        # Count from the Allemande's opening E. Standalone fingering
        # studies have no place in the score's two readings.
        if tuple(notes[0][2:]) == (76,1):
            counterpoint(notes, controls, blade)
            inflect(notes, t, controls, marks, joined)
        # The timing edits above move the whole gesture. Finish preparing
        # the slower finger attacks relative to that final tongue clock.
        for i in range(1,len(notes)):
            a, key, old = start[i], pitches[i], pitches[i-1]
            if a>stop[i-1] and (key<=65 or key==75):
                # Seat the long column during the intake. On D sharp
                # vent the index and close the right-hand keys together.
                controls[max(stop[i-1],a-60):a,5:] = target[i,5:]
            elif key==75 and old==81 and notes[i][3]==15:
                # Wait for that same exchange under the quick A.
                sl = slice(a-97,a+70)
                u = t[sl]-a
                lag = 11*ease((u+97)/32)*ease((70-u)/45)
                blade[sl] = np.interp(u-lag,u,blade[sl])
            elif key==76 and old==66 and notes[i][3]==28:
                # Vent the long tube with the left index under the
                # tongue, as on the keyboard. The two fingers on the
                # right still land normally. Let the pad spring and
                # fingertip determine how far this vent actually opens.
                controls[a-37:a+10,7] = 1
            elif joined[i] and old==81 and key==76:
                # On A5 down to E5, let the slower left ring finger
                # start closing the G cups before the right hand lands.
                # Otherwise the jet keeps flowing but the sound dies.
                first = max(start[i-1],a-60)
                controls[first:a,11:13] = controls[first+9:a+9,11:13]
            elif joined[i] and ((old in (74,75) and (key<=69 or key>=77))
                                or (key in (74,75) and old>=78) or (old==85 and key==79)):
                # Seat the left index before lifting the right fingers
                # off vented D or E flat. Lead with it too when landing
                # from open C sharp. Into D, wait for the right hand,
                # including the extra G sharp lever on that descent.
                lead = 10
                if key in (74,75):
                    lead = -20 if old==80 else -10
                first = max(start[i-1]+20,a-68)
                controls[first:a,7] = controls[first+lead:a+lead,7]
            elif a==stop[i-1] and ((key==62 and old-key>=12) or (old==62 and key==77)):
                # G5 down to D4 and back up to F5. Place lips and
                # fingers under the tongue on both sides of the bass.
                # Moving the pressure with them excites a high mode.
                lead_ms, before, after = (30,70,96) if key==62 else (18,69,114)
                sl = slice(max(start[i-1],a-before),min(stop[i],a+after))
                u = t[sl]-a
                ramp = 31 if key==62 else 36
                lead = lead_ms*ease((u+before)/ramp)*ease((after-u)/(2*ramp))
                for col in range(1,controls.shape[1]):
                    controls[sl,col] = np.interp(u+lead,u,controls[sl,col])
                if key==62:
                    controls[sl,0] *= (1-.22*ease((u+25)/26)*ease((96-u)/70))**2
            elif a==stop[i-1]:
                # Give the left ring time to land on the low E. Coming
                # from G into vented D the index must lift as the three
                # right fingers come down, before the tongue releases.
                if key==64 and old-key>=9 and i+1<len(notes) and pitches[i+1]==74:
                    # Borrow less of the upper note in the quicker repeat.
                    lead = 8 if a-start[i-1]>=190 else 7
                elif notes[i][3]==44 and (old,key) in ((81,64),(64,79)):
                    # Get ahead of the air on the last wide skips.
                    # Close under the tongue for the bass, then lift
                    # the right fingers before sounding the high G.
                    lead = 18 if key==64 else 10
                elif key==74 and old==67 and (stop[i]-a<200 or notes[i][3]==30):
                    lead = 9 if stop[i]-a<200 else 0
                    # The vented D can fade behind the departing G, even
                    # on the longer bass notes of bar 30. Aim closer to
                    # the edge and move forward as the tongue opens.
                    attack = slice(max(0,a-24),min(stop[i],a+120))
                    u = t[attack]-a
                    focus = ease((u+24)/24)*ease((120-u)/70)
                    controls[attack,1] *= 1-.09*focus
                    controls[attack,4] *= 1-.65*focus
                else:
                    continue
                if lead:
                    first = max(start[i-1],a-86)
                    controls[first:a,5:] = controls[first+lead:a+lead,5:]
            if key==64 and notes[i][3] in (35,44) and old-key>=9 and a==stop[i-1]:
                # Start blowing as the last right finger seats, before
                # the low note loses its place to the upper resonance.
                sl = slice(max(0,a-115),min(stop[i],a+92))
                u = t[sl]-a
                lead = 11*ease((u+115)/32)*ease((92-u)/60)
                blade[sl] = np.interp(u+lead,u,blade[sl])
    # Raise the blade part way before each consonant. Let it fall back
    # between strokes. The muscle command neither mutes nor opens the jet.
    active = blade > 1e-5
    before = np.maximum.accumulate(np.where(active,t,-1000))
    after = np.minimum.accumulate(np.where(active,t,len(t)+1000)[::-1])[::-1]
    ready = .67*ease((50-np.minimum(t-before,after-t))/40)
    blade = ready+(1-ready)*blade
    if len(notes)>1 and tuple(notes[0][2:]) == (76,1):
        # Get the fundamental moving before it has to answer the upper
        # voice. The repeated A–D falls and the F after the breath in
        # the reprise are the only places that use this anticipation.
        for i,(a,b,key,bar) in enumerate(notes):
            if bar==10 and marks[i][:2]==(9,False) and key==79:
                # Give the left hand time to seat the G cups after
                # the second C. Hold back the tongue, keeping the
                # pressure and lip movement under the seal.
                sl = slice(a-18,min(b,a+63))
                x = t[sl]-a
                wait = 8*ease((x+18)/14)*ease((63-x)/38)
                blade[sl] = np.interp(x-wait,x,blade[sl])
            pickup = key==65 and bar==7 and marks[i][1] and a>stop[i-1]
            if not pickup and not (key==62 and bar in (26,27,28) and pitches[i-1]==69):
                continue
            early = 26 if pickup else 29
            sl = slice(a-98,a+186)
            x = t[sl]-a
            move = early*ease((x+98)/50)*ease((186-x)/125)
            for column in range(5):
                controls[sl,column] = np.interp(x+move,x,controls[sl,column])
            if not pickup:
                controls[a-83:a,5:] = controls[a-83+early:a+early,5:]
            sl = slice(a-114,a+115)
            x = t[sl]-a
            move = early*ease((x+114)/50)*ease((115-x)/105)
            blade[sl] = np.interp(x+move,x,blade[sl]) * (
                1-(.08 if pickup else .035)*ease((x+114)/32)*ease((115-x)/68))
            sl = slice(a-37,b)
            x = t[sl]-a
            w = ease((x+37)/45)*ease((b-a-x)/65)
            if pickup:
                controls[sl,1] = np.minimum(.009874,controls[sl,1]*(1+.11*w))
            else:
                controls[sl,0] *= (1+.08*w)**2
            controls[sl,2] *= 1+.086*w
            controls[sl,3] = np.minimum(.0118488,controls[sl,3]*(1+(.30 if pickup else .185)*w))
            controls[sl,4] *= 1-.35*w
        opening(notes, t, controls)
        crossings(notes, t, controls, marks, blade)
    return controls.astype("<f4"), blade


def opening(notes, t, controls):
    """Two answers in one breath, with a lift inside each slurred turn."""
    for i,(a,b,key,_) in enumerate(notes[:16]):
        x = t[a:b]-a
        beat = x/(b-a)
        body = ease((x-13)/49)*ease((b-a-x)/41)
        pressure, distance, h, span, offset = controls[a:b,:5].T
        # A quiet pickup and two different paths back to the bass.
        # The low A must leave room for the second, shorter E.
        if key==76:
            effort = {0:-.138, 6:-.20, 8:-.012, 14:-.095}[i]
            aim = .30 if not i else .258 if i==8 else .375
            aspect = .91 if i in (6,14) else 1.07 if i==8 else 1.
        elif key==69:
            effort = .085 if i==15 else -.04*ease((x-87)/49)
            aim, aspect = .155, 1.13
        elif key==84:
            effort = .15 if i==4 else .20
            aim, aspect = .245, 1.18
        elif key==80:
            effort = np.interp(beat,[0,.33,.53,.86,1],[-.16,-.21,-.04,.04,0])
            aim, aspect = .31+.06*ease(beat/.57), 1.05
        else:  # the upper A leans into the next semiquaver
            effort = np.interp(beat,[0,.26,.39,.64,.82,1],[-.1,-.21,-.15,.24,.18,0])
            if i==9:
                effort = .10
            elif i in (3,5,13):
                effort *= .66
            aim, aspect = .08+.07*ease(beat/.65), 1.12
        speed = 1+effort*body
        shape = 1+(aspect-1)*body
        pressure *= speed**2
        distance[:] = np.minimum(.009874,distance*speed)
        h *= speed*shape
        span[:] = np.minimum(.0118488,span*speed/shape)
        offset *= speed*shape
        offset += body*(aim*h-offset)
        if i in (2,3,10,11):
            # A little articulation from the air alone. The tongue
            # stays down and the bore keeps sounding across the join.
            u = t[a-56:a+62]-a
            lean = 1-.15*ease((u+56)/46)*ease((62-u)/65)
            controls[a-56:a+62,0] *= lean**2
            controls[a-56:a+62,1:5] *= lean[:,None]


def crossings(notes, t, controls, marks, blade):
    """Coordinate the player at exposed entries, before any contact solve."""
    def lips(before, after, *, reach=0., height=0., width=0., aim=0., support=0.):
        sl = slice(a-before,min(b,a+after))
        x = t[sl]-a
        q = ease((x+before)/30)*ease((x[-1]-x)/55)
        p, w, h, span, offset = controls[sl,:5].T
        p *= (1+support*q)**2
        w[:] = np.minimum(.009874,w*(1+reach*q))
        h *= 1+height*q
        span[:] = np.minimum(.0118488,span*(1+width*q))
        offset[:] = np.clip(offset+aim*q*h,-.01*h,.49*h)

    def lead(ms, fingers=0, lip_ms=0):
        # Move the player's targets, never a pad position or the jet.
        if fingers:
            controls[a-75:a,5:] = controls[a-75+fingers:a+fingers,5:]
        if ms:
            sl = slice(a-82,min(b,a+122))
            x = t[sl]-a
            shape = ease((x+82)/45)*ease((x[-1]-x)/75)
            blade[sl] = np.interp(x+ms*shape,x,blade[sl])
            if lip_ms:
                for col in controls[sl,:5].T:
                    col[:] = np.interp(x+lip_ms*shape,x,col)

    for i,(a,b,key,bar) in enumerate(notes):
        if not i or not bar or a<82:
            continue
        old = notes[i-1][2]
        _, repeat, attack = marks[i]
        if bar==7 and key==65 and a>notes[i-1][1]:
            # On both F pickups, part the lips while the jaw is
            # returning. Bring the tongue off just ahead of the jet.
            lead(17, lip_ms=12)
            lips(39,137,height=.24,width=.22,support=.08,aim=-.065)
        elif (old,key)==(79,62):
            # Prepare the long D under the descending G. Give this
            # leap a larger opening than the bass after an intake.
            lead(32, lip_ms=12)
            lips(41,139,height=.36,width=.48,support=.14,reach=.10,aim=-.145)
        elif marks[i][0]==1 and a-notes[i-1][1]>=350 and key in (64,69,74):
            # The bass replies after a long breath need an open vowel
            # before the pitch has settled. Bring the tongue off early.
            lead(15)
            lips(41,139,height=.12,width=.30,support=.095,reach=.10,aim=-.08)
        elif (old,key)==(81,64) and ((bar==3 and not repeat) or bar==44):
            # Seat the bass before releasing the air. The last descent
            # through G needs this head start on the long E tube too.
            lead(0, fingers=12)
            lips(48,121,height=.12,reach=.03,support=-.016,aim=.07)
        elif (old,key)==(78,67) and bar==14 and repeat:
            # A wider, softer stream for the short low answer. Release
            # as the last fingers settle to catch the start of the G.
            lead(6)
            lips(56,115,height=.12,reach=-.02,width=.12,support=-.075,aim=-.065)
        elif key==76:
            if old==72 and bar==6 and not repeat:
                lips(42,112,reach=.072)
            elif old==69 and bar==14 and attack=='s':
                lips(43,115,reach=.022,height=-.13,width=.155)
            elif old==71 and bar==5 and repeat:
                lips(45,109,reach=-.033,height=.095,width=-.06)
        elif key==77 and repeat:
            # The D4 to F5 leap already moves the lips and fingers
            # together in gestures(). Advancing the fingers a second
            # time lets the lower register persist in cold air.
            if (old,bar) in ((68,16),(67,31)):
                # Start closing the vent under the tongue. Keep the
                # slot tall while crossing the shared F fingering.
                lead(0, fingers=6)
                lips(37,110,height=.115,width=-.08,aim=-.02)
            elif old==86 and bar==8:
                lips(35,133,width=.24,aim=-.18,support=.05)
        elif (old,key)==(72,79) and bar==9 and repeat:
            # Anticipate the G that launches the slur to high C.
            lead(12, fingers=12, lip_ms=12)
            lips(44,114,reach=.018,height=.085,width=.12)


def player(notes, *, positions_only=False):
    """Live setup samples the intention. A played note uses the solved slot."""
    if positions_only:
        return gestures(notes)[0]
    return performance(notes)[0]


def phrase(notes, t, controls, joined, wave, blade):
    """Carry gestures across the jumps between Bach's implied voices."""
    start, stop, pitches, _ = np.array(notes).T

    # Give the long column time to respond. Coordinate the hands, lips
    # and tongue on the same moving clock. Do not advance into a breath.
    for i,(a,b,key,_) in enumerate(notes):
        if not i:
            continue
        if a!=stop[i-1]:
            # No ringing column to help the first low note after an
            # intake. Start with a broad, shallow, centred lip opening.
            if key<=65:
                sl = slice(a-18,min(b,a+155))
                u = t[sl]-a
                start_low = ease((u+18)/15)*ease((u[-1]-u)/90)
                controls[sl,2] *= 1-.16*start_low
                controls[sl,3] *= 1+.16*start_low
                controls[sl,4] *= 1-.8*start_low
            elif key==76 and pitches[i-1]==76:
                # The E after the long E at the repeat starts on the
                # same keys. Aim the jet closer to the edge and a little
                # forward so the lower mode does not take the attack.
                sl = slice(a-54,a+135)
                u = t[sl]-a
                focus = ease((u+50)/40)*ease((125-u)/82)
                controls[sl,1] *= 1-.035*focus
                controls[sl,4] *= 1-.4*focus
            elif key==79 and pitches[i-1]==62:
                # Re-form the high G embouchure during the intake.
                sl = slice(a-18,a+85)
                u = t[sl]-a
                focus = ease((u+18)/20)*ease((85-u)/55)
                controls[sl,1] *= 1-.08*focus
                controls[sl,4] *= 1-.48*focus
            continue
        drop = pitches[i-1]-key
        across_break = key==76 and pitches[i-1]==72
        if 76<=key<=84 and (drop<=-5 or across_break):
            # A transient forward, centred jet favours the upper mode
            # before the lower resonance of the same fingering catches.
            sl = slice(a-21,min(a+100,b-20))
            u = t[sl]-a
            focus = ease((u+21)/24)*ease((u[-1]-u)/55)
            # Aim between the competing modes on a fleeting E.
            # A wide climb to F already has its own forward motion.
            extra = .05 if across_break else .12
            if key==81 and drop<=-12:
                extra = .16
            elif key==79 and 69<=pitches[i-1]<=72:
                # On the repeated skips to G, a full advance catches
                # the third resonance while the fingers are opening.
                extra = .07
            elif across_break and notes[i][3]==8:
                # Ease off the C–E in the climb to F. The preceding
                # three-note slur leaves a strong air column here.
                extra = .025
            elif key==76 and b-a<=140 and -9<drop<=-4:
                extra = .065
            elif key==76 and drop==-10 and notes[i][3]==28:
                # With the index vented, draw back slightly. Advancing
                # as on the shorter F sharps can catch the third mode.
                extra = -.03
            elif (key==76 and drop in (-9,-7) and i+1<len(notes)
                  and pitches[i+1] in (72,73)):
                # When E turns straight back to C or C sharp, start
                # rolling out sooner. A full advance can catch mode 3.
                extra = .05 if drop==-9 else .095
            elif key==77 and drop<=-8:
                # The jump from low G already advances the lips. A
                # second advance can catch the third mode in cold air.
                extra = 0 if drop in (-15,-10) or (drop==-9 and notes[i][3]==3) else .035
            controls[sl,1] *= 1-extra*focus
            controls[sl,4] *= 1-.8*focus
        if key==77 and drop>=9 and b-a<180:
            # At the quicker return in bar 8 the high D can ring
            # over the entire front of the F. Prepare the exchange
            # under the tongue while the long D is still dying away.
            advance = 39
        elif key==74 and pitches[i-1]==71 and i+1<len(notes) and pitches[i+1]==76:
            # The thumb and left index exchange as the whole right
            # hand comes down. Give the vented D time to establish.
            advance = 19
        elif key==69 and pitches[i-1]==74:
            # Roll off the vented D into the answering A. Prepare the
            # longer tube earlier on its own than in the descent to D4.
            # Keep the A supported until the next leap up to high G.
            following = pitches[i+1] if i+1<len(notes) else None
            advance = {62:24,79:28}.get(following,36)
        elif (63<=key<=69 and drop>=7) or (key==71 and drop>=12):
            advance = 32
        elif key==82 and drop==6 and b-a>140:
            # Return to B flat under the departing E. Keep the
            # fleeting first B flat of bar 10 on its shorter gesture.
            advance = 25
        elif key==75 and drop>=5:
            advance = 40
        elif key==74 and drop<=-9:
            advance = 25
        elif across_break:
            # In the arpeggios a held C can ring through a fleeting
            # E. Borrow up to another 20 ms from the longer note.
            spare = max(0,a-start[i-1]-2*(b-a))
            advance = 17+min(20,.4*spare)
        elif 74<=key<=79 and abs(drop)>=5:
            # On the upward C–G fifth, save the early opening for a
            # slur. The G must settle before the fingers move again.
            if key==79 and drop==-7 and not (i+1<len(notes) and joined[i+1]):
                continue
            advance = 17
        else:
            continue
        if key==64 and drop>=9:
            sl = slice(a-35,a+94)
            u = t[sl]-a
            flat = ease((u+35)/22)*ease((94-u)/50)
            controls[sl,2] *= 1-.12*flat
            controls[sl,3] *= 1+.18*flat
        sl = slice(max(start[i-1],a-95),min(b-12,a+125))
        u = t[sl]-a
        lead = advance*ease((u-u[0])/40)*ease((u[-1]-u)/92)
        # On the large drops to E the right hand and lips go first.
        # Moving the tongue along with them releases a thin jet while
        # holes are still open. The high note then masks the bass.
        if key!=64:
            blade[sl] = np.interp(u+lead,u,blade[sl])
        for col in range(controls.shape[1]):
            controls[sl,col] = np.interp(u+lead,u,controls[sl,col])
    # Two implied voices. Support the bass under the far upper voice
    # and let the left-hand figures pass more lightly. These relative
    # changes in lip reach are playing choices from the rehearsal.
    for i,(a,b,key,bar) in enumerate(notes):
        sl = slice(max(0,a-20),b+20)
        u = t[sl]-a
        colour = np.interp(key,[65,68,69,71,72,74,76,77,79,82,83,84,86,88,93],
                           [0,.055,.03,-.14,-.14,-.04,-.08,-.12,.02,-.04,.015,-.095,.08,.08,0])
        if i and pitches[i-1]-key>=12:
            colour = 0.
        body = ease((u+20)/40)*ease((b-a+20-u)/40)
        reach = 1+colour*body
        if bar in (46,47) and key<89:
            # Build up through the last two arpeggios, starting on E4.
            reach *= 1+(.18 if key==64 else .09)*body
        # Roll away only once the mode has caught, then make space
        # for the next attack. Stay centred on the break and low D.
        swing = ease((u-15)/65)*ease((b-a+15-u)/64)
        aim = np.interp(key,[62,65,70,74,76,79,84,86,93],[0,.1,.16,.06,0,.09,.12,.06,0])
        controls[sl,4] = np.minimum(.49*controls[sl,2],controls[sl,4]+swing*aim*controls[sl,2])
        # Broaden the low pivot. Round the lips and centre the jet
        # through B and C so the repeated notes don't bark.
        if key in (68,69):
            controls[sl,3] *= 1+.12*body
        if key in (71,72,73):
            controls[sl,4] *= 1-(.62 if key==72 else .22)*body
            if key!=73:
                controls[sl,2] *= 1+.08*body
        if b-a<485 and i+1<len(notes) and b==start[i+1] and not joined[i+1]:
            # Only back away for a consonant. Carry the lip support
            # through a slur, even when the fingers move ahead of it.
            flowing = np.max(blade[b-30:b+5]) < 1
            left = b-t[sl]
            weight = np.interp(key,[64,68,72,74,76,80,84,86,88,93],
                               [.2,.45,1,.16,.32,1,1,.3,.2,0])
            reach *= 1-(.20 if flowing else .116)*weight*ease((75-left)/53)*ease((left+10)/23)
        if i and b-a>110 and a==stop[i-1] and (
                (key==68 and pitches[i-1]-key>=12) or
                (key==76 and pitches[i-1]-key>=7)):
            # Broaden and centre the jet through the falling skips
            # to G sharp and E. With the upper lip still rolled out,
            # the preceding note can cover most of the attack.
            attack = slice(a-21,a+110)
            v = t[attack]-a
            open_lip = ease((v+21)/24)*ease((110-v)/66)
            controls[attack,2] *= 1-.18*open_lip
            controls[attack,3] *= 1+.18*open_lip
            controls[attack,4] *= 1-.70*open_lip
        if bar in (19,20) and key==76 and i and pitches[i-1]==78:
            # The first E resolves the turn. Leave the weight for
            # the rearticulation on unchanged keys.
            reach *= 1-.178*ease(u/61)*ease((b-a-u)/83)
        answer = key==81 and bar==44 and b-a>360
        if answer or (key in (64,76,93) and b-a>600):
            # Four different endings. Keep the launch, then move the
            # slot and aim on the same uneven pulse as the breath. The
            # roll is relative to the slot height. Narrowing the gap at
            # fixed area lets the player change colour without spending
            # another lungful on the fermata.
            phase = u/(b-a)
            beat = np.clip(wave[sl]/45., -1., 1.)
            if answer:
                # Let the G sharp resolve through a little hesitation.
                reach *= 1+.19*ease((u+20)/147)*ease((b-a+20-u)/131)
                reach *= np.interp(u,[0,55,90,155,245,317,354,b-a],
                                    [1,1.16,1.08,.86,1.15,1.30,1.19,1])
                roll = ease((u-12)/65)*ease((1-phase)/.25)
                aim = .38-.20*ease((phase-.44)/.22)+.115*beat
                advance, narrow = .18, 0.
            else:
                swell = {64:.12,76:.20,93:.10}[key]
                reach *= 1+swell*ease((phase-.035)/.43)*ease((1-phase)/.40)-.11*ease((phase-.65)/.35)
                if key==76:  # Open the E out of the first trill.
                    reach *= 1+.115*ease((phase-.055)/.29)*ease((.90-phase)/.44)
                    roll = ease((u-85)/155)*ease((1-phase)/.18)
                    aim, advance, narrow = .21-.13*beat, .04, 0.
                elif key==64:  # Answer an octave down and recede.
                    reach *= 1-.22*ease((phase-.10)/.54)-.07*ease((u-40)/84)
                    roll = ease((u-32)/112)*ease((1-phase)/.14)
                    aim, advance, narrow = .24-.06*beat, 0., .12
                else:  # Save the strongest breath for the last third.
                    roll = ease((u-95)/325)*ease((1-phase)/.12)
                    reach *= np.interp(phase,[0,.073,.16,.27,.37,.52,.66,.76,.87,.93,1],
                                        [1,.87,.97,.8,.87,1,.95,.98,1.07,.90,.67])
                    # Open the corners as the note grows, then let
                    # the breath fall while the lips stay in position.
                    spread = np.interp(phase,[.03,.22,.47,.60,.84,.98],
                                            [0,.155,.11,.055,.34,.15])
                    controls[sl,3] *= 1+spread
                    aim, advance, narrow = .151-.095*beat, .038, .035
            controls[sl,4] += roll*(aim*controls[sl,2]-controls[sl,4])
            controls[sl,1] *= 1-advance*beat*roll
            ratio = 1-narrow*roll
            controls[sl,2] *= ratio
            controls[sl,4] *= ratio
            controls[sl,3] /= ratio
        # Move the lips with jet speed to preserve the flight phase.
        controls[sl,0] *= reach**2
        controls[sl,1:5] *= reach[:,None]


def counterpoint(notes, controls, blade):
    """Follow an implied voice across the intervening sixteenths.

    Rehearsal marks give the change in jet speed (%) at a note, counting
    from zero within the bar. Negative bar numbers mark the repeat.
    These are breath and lip intentions, upstream of the muscle limits.
    """
    marks = {
        # Two calls, then the lighter echo of the descent in bar 3.
        1: [(0,-3),(1,9),(4,11),(6,-2),(7,4),(9,7),(12,5),(14,-4)],
        2: [(0,3),(3,8),(5,2),(9,9),(11,6),(14,-4)],
        3: [(0,-4),(3,1),(7,-9),(10,-3),(11,0),(12,0),(15,-9)],
        4: [(0,0),(4,3),(8,6),(12,7),(15,-3)],
        -1: [(0,-6),(1,6),(4,8),(6,-5),(7,2),(9,11),(12,12),(14,0)],
        -2: [(0,4),(3,10),(7,0),(10,9),(15,-2)],
        -3: [(0,-6),(5,-1),(8,-7),(10,-3),(11,0),(12,0),(14,-8)],
        -4: [(0,-3),(4,0),(8,5),(12,9),(15,0)],
        # First, two calls answered by the upper D and E.
        5: [(1,-4),(4,6),(7,11),(9,8),(13,-3)],
        6: [(0,-2),(3,6),(6,10),(9,1),(13,-5),(15,-9)],
        7: [(1,-8),(4,-1),(6,5),(9,-4),(14,8)],
        8: [(0,0),(6,9),(8,0),(13,10),(15,3)],
        # C at the bottom, E at the top. The echo recedes to the low D.
        9: [(1,5),(5,13),(7,-1),(8,6),(13,12),(15,0)],
        10: [(0,5),(3,0),(5,10),(7,-3),(8,2),(13,7),(15,-5)],
        11: [(0,1),(5,3),(7,-7),(10,-3),(15,-10)],
        12: [(0,-3),(1,-8),(5,-2),(8,-9),(12,1),(15,-6)],
        13: [(0,-5),(5,9),(8,0),(12,12),(15,1)],
        14: [(0,9),(3,1),(4,6),(7,13),(10,2),(12,6),(15,10)],
        15: [(0,4),(4,0),(7,5),(10,-7),(12,-5),(15,-10)],
        16: [(0,-7),(2,-1),(5,-5),(8,1),(10,7),(12,-2),(14,9)],
        17: [(0,0),(1,11),(5,7),(7,-1),(9,6),(12,0),(15,-3)],
        18: [(0,0),(5,5),(8,1),(12,5),(13,11),(15,2)],
        19: [(0,3),(2,0),(4,12),(6,-3),(7,1)],
        20: [(0,4),(2,-2),(4,9),(6,-4),(8,0),(11,-5),(14,-11)],
        # Soft answer, expanding the second time through.
        21: [(0,-6),(3,-13),(5,-6),(7,-11),(8,-2),(13,0),(15,-9)],
        22: [(0,3),(3,-5),(4,5),(7,-8),(11,3),(15,-10)],
        23: [(0,-8),(4,-3),(7,-9),(11,6),(13,11),(15,0)],
        24: [(0,4),(4,13),(7,1),(9,12),(12,0),(15,-4)],
        25: [(0,3),(4,8),(7,-3),(10,-4),(13,3),(15,-6)],
        # D in the bass, answered first on F, then F sharp. The next
        # sequence moves the bass to G under repeated high Bs.
        26: [(0,-6),(1,-14),(4,-9),(5,-3),(6,-10),(8,-5),(10,-9),(13,6),(15,-2)],
        27: [(0,2),(3,-4),(5,13),(6,-4),(8,7),(10,1),(13,17),(14,0)],
        28: [(0,8),(2,14),(6,-3),(8,6),(10,-5),(12,4),(13,12),(15,0)],
        29: [(0,3),(2,2),(3,-6),(5,20),(6,0),(8,9),(11,-5),(13,22),(15,-3)],
        30: [(0,5),(3,-7),(5,15),(6,-4),(8,4),(11,-9),(13,9),(15,-7)],
        31: [(0,4),(2,14),(5,-3),(8,6),(9,14),(12,1),(13,8),(15,-4)],
        32: [(0,-1),(4,-8),(7,-4),(12,3),(14,8)],
        33: [(0,1),(1,9),(4,-3),(7,-7),(9,0),(14,11)],
        34: [(0,3),(1,12),(4,0),(7,-6),(11,10),(13,0),(15,-6)],
        35: [(0,2),(3,5),(4,0),(7,-8),(9,-2),(13,9),(15,-1)],
        36: [(0,-4),(4,9),(6,-3),(8,-7),(9,11),(12,12),(15,-2)],
        37: [(0,0),(4,12),(7,0),(10,-2),(15,-10)],
        38: [(0,-5),(4,-8),(8,0),(12,7),(15,13)],
        # Let the three high calls speak over the returning E.
        39: [(0,0),(1,7),(2,11),(4,-1),(5,9),(6,12),(8,0),(9,10),(10,13),(12,7),(13,10),(15,1)],
        40: [(0,8),(1,-2),(4,12),(5,-4),(8,16),(9,-3),(12,0),(15,-9)],
        41: [(0,-4),(4,7),(7,-3),(9,12),(12,13),(15,3)],
        # Follow the descending upper voice through the four wide leaps.
        42: [(0,-3),(1,17),(2,10),(4,-6),(5,19),(6,12),(8,-8),(9,21),(10,16),
             (12,-5),(13,16),(14,7),(15,-4)],
        43: [(0,0),(1,8),(4,-3),(7,0),(11,6),(15,-7)],
        # Release the extra support by the intake in 44. The very short
        # G5 before low D needs the original break-crossing gesture.
        44: [(0,-7),(2,10),(4,-2),(6,3),(8,4),(9,0),(15,0)],
        45: [(0,0),(1,3),(4,-3),(7,12),(10,-3),(13,13),(15,10)],
        46: [(0,3),(1,13),(2,0),(3,11),(4,-2),(6,12),(9,-2),(12,5),(15,0)],
        47: [(0,7),(1,0),(3,10),(5,6),(7,15),(8,0)],
        # On the return save the strength for the end of the sequence.
        -5: [(1,-7),(4,0),(7,12),(9,14),(13,-1)],
        -6: [(0,0),(3,3),(6,12),(9,5),(13,-5),(15,-8)],
        -9: [(1,0),(5,6),(6,0),(7,0),(8,5),(13,13),(15,1)],
        -10: [(0,9),(3,1),(5,14),(7,-4),(8,1),(13,6),(15,-6)],
        -14: [(0,6),(4,3),(7,11),(10,-1),(12,8),(15,14)],
        -17: [(0,1),(1,8),(5,6),(7,-5),(9,5),(12,-2),(15,0)],
    }
    x, y = [], []
    previous = 0
    repeat = False
    tongue_shifts = []
    for i,(a,b,key,bar) in enumerate(notes):
        if i == 0 or bar != previous:
            repeat |= bar == 1 and previous != 0
            previous, first = bar, i
            reading = dict(marks.get(-bar, marks[bar]) if repeat else marks[bar])
        if i:
            # Set the lip position for the attack independently of
            # the swell. Roll out from A to E to avoid the third mode,
            # forward from C on the quicker return to avoid the first.
            sl = slice(max(0,a-21),min(b,a+100))
            u = np.arange(sl.start,sl.stop)-a
            focus = ease((u+21)/24)*ease((u[-1]-u)/55)
            if key==76 and bar==1 and i-first==8:
                controls[sl,1] *= 1+.072*focus
            elif key==76 and repeat and bar==2 and i-first==2:
                # Roll a little farther out after drawing breath.
                controls[sl,1] *= 1+.016*focus
            elif key==76 and repeat and bar==3 and i-first==9:
                # Let the fingers lead C–E going up to G sharp.
                tongue_shifts.append((a,8))
            elif key==76 and repeat and bar==15 and i-first==3:
                # Into the lower F sharp the short E needs its air
                # sooner, before the first mode can catch in the cold.
                tongue_shifts.append((a,-8))
            elif key==79 and notes[i-1][2]==69:
                # Lift while the right hand opens on the A–G leap.
                # Waiting for the fingers can catch the third mode.
                tongue_shifts.append((a,-6))
            # Re-form the opening during the intake. The G needs
            # a shorter jet, the E after C a longer one.
            elif a>notes[i-1][1]:
                roll = {(9,79):-.04, (12,79):-.065, (13,76):.04}
                controls[sl,1] *= 1+roll.get((bar,key),0)*focus
            elif bar==43 and key==81 and notes[i-1][2]==72:
                controls[sl,1] *= 1-.04*focus
            elif key==75 and notes[i-1][2]==81 and bar in (15,42):
                # Spread and centre the stream on the vented D sharp
                # while the short A is still sounding.
                controls[sl,2] *= 1-.22*focus
                controls[sl,3] *= 1+.22*focus
                controls[sl,4] *= 1-.55*focus
                if bar==15:
                    controls[sl,1] *= 1-.04*focus
        if key == 62 and i and notes[i-1][2] == 69 and a == notes[i-1][1]:
            # Bring the low D in with its beat. Spread the lips while
            # the tongue is down, then open the slot as the bore fills.
            attack = slice(max(0,a-34), min(b,a+140))
            u = np.arange(attack.start,attack.stop)-a
            press = ease((u+34)/32)*ease((u[-1]-u)/79)
            controls[attack,2] *= 1-.20*press
            controls[attack,3] *= 1+.20*press
            controls[attack,4] *= 1-.86*press
        if key==84 and 0<i<len(notes)-1 and notes[i-1][2]==notes[i+1][2]==81:
            # A–C–A is a turn within one voice. Roll out on the crest
            # instead of putting a fresh accent on it.
            sl = slice(a-12,b+12)
            u = np.arange(sl.start,sl.stop)-a
            roll = ease((u+12)/35)*ease((b-a+12-u)/46)
            controls[sl,4] += roll*(.39*controls[sl,2]-controls[sl,4])
        if i-first in reading:
            x.append(a+min(65,(b-a)*.38))
            y.append(.01*reading[i-first])
    if len(x)<2:
        return
    t = np.arange(len(controls))
    x, y = np.asarray(x), np.asarray(y)
    step = np.searchsorted(x,t).clip(1,len(x)-1)
    blend = ease((t-x[step-1])/(x[step]-x[step-1]))
    breath = y[step-1]+blend*(y[step]-y[step-1])
    # During a register crossing keep the launch prepared in phrase().
    # The jet can catch the third mode on the way up to E or G, and
    # the falling A can keep ringing through low E or vented D sharp.
    # Borrow the movement of the lips from the body of the note.
    for i,(a,b,key,_) in enumerate(notes):
        if not i:
            continue
        old = notes[i-1][2]
        if ((key == 79 and old in (62,71,84)) or (key == 76 and old == 69)
                or (old == 81 and key in (64,75))):
            sl = slice(max(0,a-95),min(b,a+155))
            u = t[sl]-a
            breath[sl] *= 1-ease((u+95)/55)*ease((u[-1]-u)/76)
    # Change the jet speed and lip dimensions together so that the
    # line can swell without retiming the jet relative to the pipe.
    # Leave pressure headroom on the short top-register fingerings.
    # There the player can still open the corners of the lips.
    headroom = np.sqrt(1500/np.maximum(1,controls[:,0]))
    reach = np.minimum(1+breath, np.maximum(1,headroom))
    controls[:,0] *= reach**2
    controls[:,1:3] *= reach[:,None]
    controls[:,3] *= 1+breath
    controls[:,4] *= reach
    controls[:,1] = np.minimum(.009874,controls[:,1])
    # Move the consonant relative to the hands and lips. Advancing
    # all three together can seed the third resonance before sealing.
    for at, delay in tongue_shifts:
        sl = slice(at-35,at+100)
        u = t[sl]-at
        wait = delay*ease((u+35)/24)*ease((u[-1]-u)/60)
        blade[sl] = np.interp(u-wait,u,blade[sl])
        controls[sl,0] = np.interp(u-wait,u,controls[sl,0])


def inflect(notes, t, controls, marks, joined):
    """Shape the moving voices within a breath, leaving the tongue clear."""
    support = np.ones(len(t))
    roll = np.zeros(len(t))
    # Preserve the prepared landings. On difficult exchanges give the
    # lips time to settle before the key change as well as after it.
    freedom = np.ones(len(t))
    for (_,end,old,_), (a,_,key,_) in zip(notes, notes[1:]):
        if ((key in (76,77,79) and (old<=73 or old>=84))
                or (key<=67 and old>=74) or (key in (74,75) and old>=78)
                or (key==80 and old<=64)):
            lead = 102 if a==end else 0
            sl = slice(max(0,a-lead-58),a+158)
            u = t[sl]-a
            freedom[sl] *= 1-ease((u+lead+58)/58)*ease((158-u)/58)
    for i,(a,b,key,bar) in enumerate(notes):
        if not bar or not 64<=key<=88 or not 112<=b-a<=380:
            continue
        old = notes[i-1][2] if i else key
        following = notes[i+1][2] if i+1<len(notes) else None
        u = t[a:b]-a
        p, _, h, span, offset = controls[a:b,:5].T
        turn = np.sin(np.pi*(u/(b-a)-.43))
        vowel = ease((u-17)/48)*ease((b-a-u-18)/48)
        body = freedom[a:b]*vowel
        if key<=70:
            # Spread the lower voice across the edge, keeping the
            # long reach. Open the corners slightly on the bass pivot.
            flex = body*np.interp(key,[64,65,69],[.65,.70,1.])
            aim = .275-.045*turn
            ratio = 1-.22*flex
            span *= 1+.07*flex
            p *= (1+.03*flex)**2
        else:
            # A small lift of support into the centre of a syllable,
            # and a softer exchange under a slur. Change reach along
            # with jet speed. Stay close to neutral on the break.
            strength = np.interp(key,[71,73,74,75,76,77,79,80,81,82,84,86,88],
                                 [.45,.38,0,.18,.90,.70,.54,.90,1.,.88,1.,.36,.20])
            weight = freedom[a:b]*strength
            flex = body*strength
            if key==72:
                weight *= .60
                flex = body
                aim, ratio = .02+.025*turn, 1+.08*flex
            elif key in (76,77):
                # Keep the launch of a quiet E or F. Too much roll
                # here can delay the sound until the next fingering.
                weight *= .70
                aim, ratio = .20+.035*turn, 1-.04*flex
            else:
                aim = np.interp(key,[71,74,79,80,81,82,83,84,86],
                                [.23,.12,.33,.31,.227,.34,.30,.31,.24])+.075*turn
                ratio = 1-.20*flex
            crest = (b-a)*(.36 if joined[i] else .39)
            lift = ease((u+10)/(crest+10))*ease((b-a-u-12)/(b-a-12-crest))
            if not joined[i]:
                lift *= ease((u-4)/48)
            lift *= (1.,.76,.94,.71)[marks[i][0]%4]
            if key==81 and old in (76,84):
                lift *= 1.54
            if key==84 and old==following==81:
                # Roll over the crest of A–C–A. Keep the A in front.
                aim = .30+.165*turn
                lift *= .75
            if not i or key>=86:
                lift *= .2
            relax = ease((crest-u)/crest)*joined[i]
            if following is not None and joined[i+1]:
                relax += ease((u-crest)/(b-a-crest))
            if key<=79 or key>84 or old==88 or (key==81 and following is not None and following<=76):
                relax *= .36
            elif key==84 and following==81:
                relax *= .65
            colour = np.interp(key,[71,74,77,79,80,81,82,84,86],
                               [-.06,0,0,.025,.015,.09,.04,-.04,0]) if bar<46 else 0.
            support[a:b] += flex*colour+weight*(.155*lift-.20*relax)
            roll[a:b] = weight*relax*.36
        # A different height at the same area changes the growth of
        # disturbances along the jet. Set aim in units of slot height.
        # Keep the jet centred over C as the tongue approaches the
        # palate. Preparing E needs an early change of support, but
        # rolling out with it feeds the fourth harmonic of C.
        if key==72:
            flex = vowel
        elif key>=86:
            # Centre the sheet over the edge as the high call opens.
            # A large offset here leaves a piercing octave above it.
            flex = ease((u-2)/36)*ease((b-a-u)/56)
            aim = .025 if key==88 else .075
        offset += flex*(np.minimum(.49,aim)*h-offset)
        h *= ratio
        offset *= ratio
        span /= ratio
    # Two notes can ask for different support at a shared slur. Blend
    # their intentions before applying them to the articulated pressure.
    # This preserves every closure and keeps the lip slot inside the oval.
    p, w, h, span, offset = controls[:,:5].T
    headroom = np.sqrt(1500/np.maximum(1,p))
    reach = np.minimum(glide(support),np.maximum(1,headroom))
    offset += glide(roll)*(.48*h-offset)
    p *= reach**2
    controls[:,1:5] *= reach[:,None]
    w[:] = np.minimum(.009874,w)
    span[:] = np.minimum(.0118488,span)
    for i,(a,b,key,bar) in enumerate(notes):
        if not i:
            continue
        old = notes[i-1][2]
        # Set the lips under the tongue, before the stronger pulse or
        # the third mode can take hold. On C down to E the danger is
        # the opposite, staying on the low E of the same fingering.
        retreat = 0.
        if key==84 and old==88:
            # Let the high E taper into C. Ease the support and close
            # the lips together while the cups lift, keeping a little
            # extra flight length against the third mode on the slur.
            sl = slice(a-110,a+92)
            u = t[sl]-a
            taper = .23*ease((u+110)/91)*ease((92-u)/86)
            p[sl] *= (1-taper)**2
            w[sl] *= 1-.55*taper
            controls[sl,2:5] *= 1-taper[:,None]
            if joined[i]:
                retreat = .18
        elif key==79:
            if old==62 and a>notes[i-1][1]:
                retreat = .13
            elif (bar,old) in ((10,72),(11,73)) and not joined[i]:
                # In the second, quicker C–G of the first reading,
                # stay a little nearer the edge. Drawing back as far
                # as on the first leap lets the low G sound first.
                retreat = .045 if bar==10 and marks[i][:2]==(9,False) else .08
            elif bar==44 and old==64:
                retreat = .105
        elif key==78 and bar==27 and old==72:
            # After each bass answer, draw back for the leap from C.
            # The narrower attack can catch the third mode in cold air.
            retreat = .113
        elif key==76:
            if bar==5 and old==71:
                # Let this E grow without the hard puff preceding G sharp.
                sl = slice(a-45,min(b,a+143))
                u = t[sl]-a
                relax = 1-.116*ease((u+45)/36)*ease((143-u)/65)
                p[sl] *= relax**2
                controls[sl,1:5] *= relax[:,None]
                retreat = .085
            elif bar==8 and old==84:
                retreat = -.071
            elif bar==1 and old==69 and marks[i][1]:
                retreat = .07
            elif bar==15 and old==66:
                retreat = .065
        if retreat:
            sl = slice(a-42,min(b,a+112))
            u = t[sl]-a
            w[sl] *= 1+retreat*ease((u+42)/31)*ease((112-u)/70)
        if key==75 and (bar==15 or a>notes[i-1][1]):
            # Spread into the vented D sharp. Keep it flat and near
            # the edge while the short and long air paths settle.
            sl = slice(a-46,min(b,a+121))
            u = t[sl]-a
            wide = ease((u+46)/31)*ease((121-u)/70)
            h[sl] *= 1-.24*wide
            span[sl] *= 1+.24*wide
            offset[sl] *= 1-.85*wide
        if key==65 and a>notes[i-1][1]:
            # Build the low reply on F from a wider, centred opening.
            sl = slice(a-28,min(b,a+102))
            u = t[sl]-a
            full = ease((u+28)/27)*ease((102-u)/73)
            offset[sl] *= 1-.76*full
            span[sl] *= 1+.145*full
            h[sl] *= 1+.055*full
            sl = slice(a-35,min(b,a+99))
            u = t[sl]-a
            full = ease((u+35)/26)*ease((99-u)/65)
            p[sl] *= (1+.10*full)**2
            w[sl] *= 1+.10*full
            span[sl] = np.minimum(.0118488,span[sl]*(1+.14*full))
            h[sl] *= 1+.115*full
        if key==64 and i and notes[i-1][2]-key>=9 and a==notes[i-1][1]:
            # The lower voice needs the full width as the keys seat.
            # Spread the corners under the tongue, then round the lips
            # as the fundamental grows. On the quicker return give the
            # low E a pulse of air before lifting to D.
            sl = slice(max(0,a-54),min(b,a+69))
            u = t[sl]-a
            flat = (.26 if bar==44 else .2)*ease((u+54)/27)*ease((69-u)/52)
            h[sl] *= 1-flat
            offset[sl] *= 1-flat
            span[sl] = np.minimum(.0118488,span[sl]*(1+flat))
            if marks[i][1] and bar in (2,3):
                pulse = ease((u+35)/31)*ease((62-u)/36)
                p[sl] *= (1+.17*pulse)**2
                w[sl] = np.minimum(.009874,w[sl]*(1+.07*pulse))
            elif bar in (35,44):
                # Set the air back for low E before the tongue lifts.
                # The short reply to F needs a narrower initial slit.
                # Coming down from A, roll a little farther instead.
                sl = slice(a-54,min(b,a+112))
                u = t[sl]-a
                pulse = ease((u+54)/29)*ease((112-u)/81)
                land = ease((u+54)/31)*ease((109-u)/58)
                h[sl] *= 1+.13*pulse
                w[sl] = np.minimum(.009874,w[sl]*(1+(.13 if bar==35 else .141)*land))
                p[sl] *= (1+(.045 if bar==35 else .012)*land)**2
                if bar==35:
                    h[sl] *= 1-.085*ease((u+54)/31)*ease((37-u)/44)
                else:
                    offset[sl] += .04*land*h[sl]
        if bar==1 and 1<=marks[i][0]<=13 and key>=80:
            # Each turn leans forward and gives way. Let A sound
            # through the C, particularly the first time around.
            u = t[a:b]-a
            lean = ease((u-25)/36)*ease((b-a+5-u)/57)*(2*u/(b-a)-1)
            reach = 1-(.17 if marks[i][1] else .22)*lean
            if key==84:
                reach *= 1-.1*ease((u+1)/43)*ease((b-a-u)/52)
            p[a:b] *= reach**2
            controls[a:b,1:5] *= reach[:,None]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


BODY = ROOT / "data/anatomy/human/airway.json"


def open_tract():
    """Length (m), effective throat and 45 nodal areas (m²)."""
    # Story (2008), Table I. Borrow the open oral cavity of [ɑ].
    # The speaker constricted the pharynx for speech. During a quick
    # inspiration assume it opens at least as far as the mean male
    # glottis measured by Scheinherr et al. (2015), Table 3.
    path = DATA/"descriptions/voice/story2008-table-I-area-functions.tsv"
    rows = csv.reader((line for line in path.read_text().splitlines()
                       if line and not line.startswith("#")), delimiter="\t")
    col = next(rows).index("ɑ")
    glottis = 221e-6
    section = [max(glottis, float(next(rows)[col])*1e-4) for _ in range(44)]
    length = float(next(rows)[col])*.01*44
    interior = [(a+b)/2 for a,b in zip(section, section[1:])]
    profile = [section[0], *interior, section[-1]]
    # The centre of the mouth is still set for playing. Taper the
    # final centimetre to the two corners at the fully open jaw angle
    # of OralSeal. This is a fixed acoustic approximation. The actual
    # gaps and the pressure drop change throughout every breath.
    card = json.loads(BODY.read_text())
    drop = card["mandible_lever_m"]*np.sin(.105)
    corners = 2*card["corner_width_m"]*drop
    profile[-4:] = np.linspace(profile[-4],corners,4)
    return length, .65*glottis, *profile


AIRWAY = open_tract()


def respiratory_card():
    # Bickley slot integrated across the sheet. Supply density is
    # independent of the gas already in the bore.
    return [*airway_parameters(json.loads(BODY.read_text()), AIRWAY[1]), .8, 1.18]


def performance(notes, *, contacts=False):
    """One set of hands, lips, tongue and lungs from rest through the tail."""
    intent, blade = gestures(notes)
    acted = perform(intent, score_timing=True, contacts=contacts)
    controls, hands = (acted[0].copy(), acted[1]) if contacts else (acted, None)
    pressure = controls[:,0].astype(float)
    for (_,end,key,bar), (begin,_,following,_) in zip(notes,notes[1:]):
        # Leave time to release the jet and re-form the embouchure.
        # Rest before a long intake. Let short catches turn around
        # before reaching the full effort of the longer ones.
        gap = begin-end
        span = min(860,gap-28)
        if span < 32:
            continue
        if gap>1000:
            # Leave the E ringing, then take one long breath with a
            # slight easing of effort in the middle. Effort in Pa.
            span = min(1140,gap-28)
            pressure[begin-span-22:begin-22] = -np.interp(
                (np.arange(span)+.5)/span,
                [0,.21,.32,.41,.55,.67,.85,1],
                [0,328,870,895,785,920,680,0])
            continue
        t = np.arange(span)+.5
        phase = t/span
        # Take air through more of the available rest at a lower
        # peak effort after the two low A's and the sustained E.
        broad = bar in (5,7,21)
        rise = t/max(40., (.15 if broad else .23)*span)
        fall = (span-t)/max(50., (.22 if broad else .32)*span)
        # A slower arch at cadences. Let the shorter catches lean
        # into an upward leap or relax ahead of a lower answer.
        if bar==21 and span>520:
            effort = (.94-.18*(2*phase-1)**2)*520/span
        elif span>520:
            effort = (1.21-.58*(2*phase-1)**2)*520/span
        elif span>360:
            effort = 1.18-.68*(2*phase-1)**2
        elif following>key:
            effort = .85+.30*phase
        else:
            effort = 1.14-.38*phase
        if bar==7:
            effort *= .69
        elif bar==44:
            effort *= .79
        pressure[begin-span-16:begin-16] = -1500*effort*np.sin(
            .5*np.pi*np.minimum(1., np.minimum(rise, fall)))**2
    blade *= ease(1+pressure/600.)
    motion = free_breath(touch_binary(), respiratory_card(), pressure,
                         blade, controls[:,2], controls[:,3])
    controls[:,0] = motion[:,1]
    controls[:,2] = motion[:,2]
    return controls, motion, hands


def intake_pressure(motion):
    return velocity_head(motion[:,6]/AIRWAY[1], 1.20410543).astype("<f4")


def register_study():
    """An uninterrupted blow. Twice hold all inputs fixed for 1.5 s."""
    time = np.arange(17601)
    u = np.tile([0.,.00560,.00098,.00495,.00023,*pads(69)],(len(time),1))
    u[:,0] = np.interp(time,[0,100,400,1900,3400,6300,6600,9500,13500,14700,15000],
                            [0,200,200,700,700,1650,1650,700,700,200,0])
    assert np.array_equal(u[1900:3401],u[9500:11001])
    # Follow the two holds by moving only the lips. The longer flight
    # competes with the upper mode even at constant pressure.
    v = np.clip((time-11000)/400,0,1)
    u[:,1] += .00025*v*v*(3-2*v)
    return u.astype("<f4")


def metal_card(name, geo):
    """Substitute a single stock at fixed dimensions. The gauge is the
    model's 0.4 mm, not a claim about the measured PF-661 specimen."""
    from cello_alloy import properties, yellow_gold
    if name == "gold":
        tag = "gold-14k-px0314"
        au = yellow_gold()
        density, young, poisson, loss = au.density, au.young, au.poisson, au.loss
    elif name == "silver":
        tag = "silver-pure-smith-fickett-nist1995"
        get = properties(tag)
        density = get("density", "kg/m^3")
        young = get("young_modulus", "Pa")
        poisson = get("poisson_ratio", "1")
        loss = .001  # shared Q=1000 scenario, not a measurement
    else:
        raise ValueError("Unknown sheet")
    gauge = .0004
    radii = np.asarray(geo["bore"])
    # Continuous tube blank before drilling and fitting keywork.
    area = np.pi*gauge*(2*radii+gauge)
    mass = density*(geo["stub"]*area[0]+geo["length"]*np.mean((area[:-1]+area[1:])/2))
    return dict(card=tag, density=density, young=young, poisson=poisson,
                loss=loss, gauge=gauge, blankKg=float(mass),
                ringHz=float(np.sqrt(young/density)/(2*np.pi*radii[-1])))


def sheet_text(metal):
    return " ".join(str(metal[k]) for k in ("density","young","poisson","loss","gauge"))


def solve(out, binary, notes, cells=128, sub=4, cold=False, study=False, metal=None):
    out.mkdir(parents=True, exist_ok=False)
    geo, spec = device(cells, sub, cold)
    if metal:
        geo["metal"] = metal_card(metal, geo)
        (out/"sheet.txt").write_text(sheet_text(geo["metal"]))
    (out/"device.txt").write_text(spec)
    if study:
        controls = register_study()
        windows = list(range(0,len(controls)-1,100))
    else:
        controls, motion, _ = performance(notes)
        geo["articulation"] = ''.join(stroke for _,_,stroke in syllables(notes))
        windows = [ms for a,b,_,_ in notes for ms in (a, (a+b)//2-12)]
    if not study:
        geo["tract"] = AIRWAY
        geo["airwayCard"] = digest(BODY)
        (out/"tract.txt").write_text(" ".join(map(str,AIRWAY)))
        intake_pressure(motion).tofile(out/"suction.f32")
        subprocess.run([binary, out, "intake"], check=True, timeout=180)
    geo["jetLaw"] = "shear"
    geo["substeps"] = sub
    (out/"run.json").write_text(json.dumps(dict(**geo, notes=notes, study=study, windows=windows)))
    (out/"windows.txt").write_text(" ".join(map(str, windows)))
    controls.tofile(out/"controls.f32")
    subprocess.run([binary, out, geo["jetLaw"]], check=True, timeout=900)
    files = ["device.txt","controls.f32","ports.f32","field.f32","rms.f32","windows.txt","scope.f32","axial.f32","flight.f32"]
    if not study:
        files.extend(["tract.txt","suction.f32","intake.f32"])
    if metal:
        files.extend(["sheet.txt", "motion.f32", "live.f32"])
    (out/"source.json").write_text(json.dumps({name:digest(out/name) for name in [*files,"run.json"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--cells", type=int, default=128)
    parser.add_argument("--sub", type=int, default=4)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--study", action="store_true")
    parser.add_argument("--metal", choices=("silver","gold"), help="Elastic sheet instead of the rigid reference")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--scale", type=int, nargs="+", choices=[*range(62,87),88,93])
    args = parser.parse_args()
    events = ([[100+i*400,500+i*400,m,0] for i,m in enumerate(args.scale)]
              if args.scale else score()[:args.limit])
    solve(args.out,args.binary,[] if args.study else events,args.cells,args.sub,args.cold,args.study,args.metal)
