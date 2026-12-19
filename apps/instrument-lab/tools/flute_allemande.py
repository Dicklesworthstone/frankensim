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
    # Broad timing landmarks read by ear and by matching the pitch path
    # of Pahud's Allemande to the score. Two readings of the first strain.
    # They guide this interpretation, never the clock of a recorded sample.
    landmarks = [
        1.25,4.1,7.1,10.22,13.95,17.1,20.3,23.48,26.75,29.62,32.6,35.87,
        39.17,42.24,45.25,48.78,51.9,54.9,57.85,
        63.18,65.86,68.84,71.92,75.54,78.74,82.08,85.28,88.6,91.58,
        94.85,98.,101.34,104.51,107.45,110.95,114.1,117.1,120.18,
        124.18,129.,132.14,135.43,138.48,142.52,145.85,148.95,152.7,
        155.82,158.88,162.37,165.3,168.48,171.63,174.83,177.9,180.98,
        184.36,187.56,190.69,194.27,197.3,200.07,204.35,207.88,211.3,216.58,
    ]
    # Places to steal time for a breath. Each pair is (slot before
    # breath, time off the edge in ms). One breath can cross a barline.
    lifts = {4:(15,360),6:(15,255),8:(15,300),12:(0,430),15:(7,295),
             19:(7,1460),21:(0,970),25:(15,490),28:(15,450),31:(15,265),
             33:(15,320),35:(15,230),40:(15,200),41:(15,320),44:(7,470),
             46:(8,245)}
    from itertools import groupby
    for index, (_, group) in enumerate(groupby(notes, key=lambda n:n[3])):
        row = list(group)
        bar = row[0][3]
        a, b = (round(t*1000) for t in landmarks[index:index+2])
        slot, gap = lifts.get(bar, (-1,0))
        # Lean on the bass as the counter-voice enters, let the treble
        # move, give the eighth-note pulse a lighter second sixteenth.
        weights = []
        for j,(on,off,key,_) in enumerate(row):
            pos = round(on*4) % 16
            weight = (1.11,.98,.96,.94, 1.02,.98,.94,.97,
                      1.15,1.01,.95,.96, 1.04,.94,.96,1.03)[pos]
            weight *= 1 + (.16 if key <= 69 and pos%4 == 0 else 0)
            if j == 0 and bar in (1,3,4,5,7,9,11,13,16,17,23,24,26,27,29,30,32,34,36,39,42):
                weight *= 1.25 if index<19 else 1.17
            if bar in (19,20):
                weight = [1.04,.94,.94,1.,1.38,1.07,1.17,1.13][min(j,7)]
            if bar in (12,21) and j==0:
                weight = 2.42
            if bar in (25,28,38,44,45,46) and j>=12:
                weight *= 1+.1*(j-11)
            if bar==47:
                weight = [1.18,.92,.75,.88,.97,.94,1.04,1.52,2.08][j]
            weights.append((off-on)*weight)
        edges = np.rint(np.cumsum([0,*weights])*(b-a-gap)/sum(weights)).astype(int)+a
        for j,note in enumerate(row):
            note[:2] = [int(x)+(gap if j>slot else 0) for x in edges[j:j+2]]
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
        phase = np.interp(key, [65,68,73,74,75,76,78,81,83,86],
                         [.268,.25,.25,.285,.254,.285,.285,.271,.271,.25])
        speed = freq*w/(.4*phase)
        table[key,0] = np.clip(.5*1.18*speed**2,230,1500)
        table[key,1] = max(.0035, min(w, np.sqrt(2*1500/1.18)*.4*phase/freq))
        if key > 88:
            # Bring the lips forward and narrow the slot together on
            # the fourth mode. Preserve jet aspect ratio at shorter reach.
            table[key,1:3] *= 1-(key-88)*.05
    t = np.arange(notes[-1][1]+801)
    start, stop, pitches, bars = np.array(notes).T
    # Advance the lips as the column shortens. Vary jet dimensions
    # together at constant W/h, and pressure as the square of reach
    # to keep flight time and the hydrodynamic Strouhal number.
    shape = np.interp(pitches,[62,69,76,81,84,88,93],[1.19,1.09,1.045,1,.93,.82,1])
    target = np.array([[*table[m], .00029, *pads(m)] for m in pitches])
    target[:,0] *= shape**2
    target[:,1:4] *= shape[:,None]
    target[:,4] *= shape*np.interp(pitches,[62,74,79,87,93],[.48,.75,.83,.68,.70])
    # Attacks across the break need extra support until the upper
    # mode has established itself.
    for i in range(1,len(notes)):
        if pitches[i-1] <= 73 and 76 <= pitches[i] <= 79:
            if pitches[i] >= 77:
                target[i,0] *= (.285/.257)**2
    current = np.clip(np.searchsorted(start,t+24,side="right")-1,0,len(notes)-1)
    previous = np.maximum(0,current-1)
    dt = t-start[current]
    # The keys close in order along the hand. Lead the opening by
    # a few ms to let the bore speak before the next tongue release.
    delay = np.r_[np.zeros(5), np.linspace(-4,0,PORTS)]
    widths = np.r_[[48]*5, [13]*PORTS]
    def ease(x):
        y = np.clip(x,0,1)
        return y*y*(3-2*y)
    mix = ease(.5+(dt[:,None]-delay)/widths)
    controls = target[previous]+(target[current]-target[previous])*mix
    # A different articulation at each return of a subject. 't' releases
    # the tongue crisply, 'd' touches lightly and '-' carries air through.
    groups = {
        1: 'tdd-tddtdd-tdd-', 2: 'td-dtd--td--td--', 3: 'td--td--t---dd--',
        4: 'td-dtd-dtd-dtd--', 5: 'td--d--tt---d---', 6:'td--d--tt-d-d-d-',
        7: 'td--d--dtd--d--d', 8: 'td--d--dtd--d--d',
        9: 'td--d---td--d---', 10:'td------td--d---',11:'td--d---td--dd--',
        12:'tt--d-d-d---d---', 16:'td--td--td--td--', 17:'dd--dd--dd--dd--',
        19:'t----d-t',20:'t----d-td---d--',21:'ttd-d---td--d---',
        26:'td-dtd-dt---d---',31:'td--d---td--td--', 32:'td--dd--d---d---',
        39:'dd--dd--dd--td--',40:'t---d---d---d---',41:'td--ddd-td--t---',
        42:'td-dtd-dtd-dtd-d',44:'td--dd-dttddtdtd',45:'td--d-d-t-d-d-d-',
        46:'td-dtd-dtt--d---',47:'td--d---t',
    }
    # A long phrase arc and an answering voice on the repeat.
    energy = np.interp(t/1000,
        [0,2,4,6,7,10,14,16,20,26,31,36,39,44,48,55,59,62,63,67,70,77,83,88,
         94,101,110,117,121,125,129,137,141,143,150,154,160,164,168,174,181,187,
         191,194,199,203,207,210,213,216.58],
        [.96,1.05,1.0,1.04,.95,.98,.94,1.04,.96,1.03,1.02,.98,.92,1.04,.97,
         1.06,1.,.85,.92,.99,.94,1.,1.03,.95,1.,.97,1.03,1.04,1.,.90,.94,
         1.06,.97,.93,1.05,.99,1.02,.93,1.04,1.,1.07,.96,1.01,1.05,.95,1.05,
         1.08,.94,1.05,.85])
    # The pressure trace captures the change of depth and rate as
    # a sustained note opens up. Use its Pa deviations on long holds.
    source = DATA/"descriptions/players/flute-a5-vauthrin-fig8-10-pressure.txt"
    pulse = np.fromstring(' '.join(r for r in source.read_text().splitlines()
                                    if not r.startswith('#')), sep=' ')
    wave = np.zeros_like(t,dtype=float)
    wave[:] = 14*np.sin(2*np.pi*(.0051*t+.14*np.sin(.003*t)+.08*np.sin(.0011*t)))
    valve = np.ones(len(t))
    valve[:start[0]] = 0
    repeat = False
    for i,(a,b,key,bar) in enumerate(notes):
        if not i or bar!=bars[i-1]:
            j = 0
            repeat |= bool(i and bar==1)
        articulation = groups.get(bar,'td--d---td--d---')[j%16]
        if repeat and bar<19 and articulation=='d' and j%3==1:
            articulation = '-'
        step = abs(key-pitches[i-1]) if i else 0
        if i and pitches[i-1]<=73 and key==76:
            # Launch the second mode, then relax before the neighbouring
            # third resonance can take over. No change in fingering.
            controls[a:b,0] *= 1+((.285/.25)**2-1)*ease((a+94-t[a:b])/65)
        new_air = i==0 or a>stop[i-1]
        if new_air or step>=9 or (i and key==pitches[i-1]) or (key>=86 and step>4):
            articulation = 't'
        elif step>=7 and articulation=='-':
            articulation = 'd'
        # Time to leave the tongue seated, then to clear the jet.
        if articulation!='-':
            width = 72 if new_air or step>=12 else 58 if articulation=='t' else 36
            window = slice(max(0,a-width-10),a+54)
            u = t[window]-a
            # Release with the slot already forward at the top. A slow
            # ramp here can let the neighbouring third mode speak first.
            lift = ease((19-u)/6) if key>88 else ease((11-u)/14)
            if i and pitches[i-1]<=73 and key==76:
                lift = ease((11-u)/6)
            valve[window] *= 1-ease((u+width)/17)*lift
            controls[window,4] *= 1-.53*ease(1-abs(u-9)/42)
        sl = slice(a,b)
        progress = (t[sl]-a)/(b-a)
        lean = (.055,.012,-.024,-.009)[(j+(bar==1))%4]
        energy[sl] *= 1+lean*np.sin(np.pi*progress)
        if b-a<500:
            # Shape each syllable with a softer departure. The lips narrow
            # with the fall in pressure. Leave enough support over the break.
            depth = .11 if articulation=='t' else .075 if articulation=='d' else .042
            energy[sl] *= 1+depth*(np.sin(np.pi*progress**.74)-.68)
        # Inflect the air stream across the note. Pull off the edge at
        # phrase ends, maintaining a supported core through slurred groups.
        controls[sl,4] += .000066*np.cos(2*np.pi*(.82*progress+.14))
        if key>88:
            # Advance towards the knife edge to shorten convection and
            # avoid locking to the lower mode. Pull back as the column
            # catches, then roll away on the long diminuendo.
            controls[sl,4] *= .48+.52*ease((progress-.29)/.63)
            onset = slice(a-23,a+390)
            rel = t[onset]-a
            controls[onset,1] *= 1-.21*ease((rel+23)/25)*ease((390-rel)/190)
        if b-a>500:
            u = np.arange(b-a)
            # Carry the oscillation through the long fermata without
            # restarting the quiet beginning of the source gesture.
            phase = np.where(u<1200,u,320+(u-1200)%880)
            wave[sl] = np.interp(phase,10*np.arange(len(pulse)+2),np.r_[0,pulse,0])
            energy[sl] *= 1+.045*np.sin(np.pi*progress)-.045*progress**3
            controls[sl,1] *= 1-.045*wave[sl]/45.
        if i+1==len(notes) or start[i+1]>b:
            valve[b:start[i+1] if i+1<len(notes) else None] = 0
            length = min((b-a)*.42,275)
            valve[sl] *= ease((b-t[sl])/length)
        j+=1
    # The inward variant of the jet-turn experiment in wind_phrase.
    # The measured Vauthrin fluctuation is a pressure, not audio.
    # Bound travel by Onogi's player offsets as a fraction of jet height.
    travel = np.minimum(.49*controls[:,2]-controls[:,4], controls[:,4]+.01*controls[:,2])
    controls[:,4] -= travel*np.clip(wave/(.1*controls[:,0]),-1,1)
    # At a slur the lips never teleport between two targets. Integrate
    # the short muscle gesture over half a measured 43 Hz frame either
    # side of its centre. Keep the tongue independent of that motion.
    window = np.hanning(25)
    def glide(x):
        return np.convolve(np.pad(x,12,mode='edge'),window/window.sum(),mode='valid')
    controls[:,4] = glide(controls[:,4])
    energy = glide(energy)
    controls[:,0] = valve*(np.minimum(controls[:,0]*energy**2,1500)+wave)
    controls[:,1:4] *= energy[:,None]
    # The slot cannot retreat past the near side of the oval.
    controls[:,1] = np.minimum(.009874,controls[:,1])
    return controls.astype("<f4")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def register_study():
    """An uninterrupted blow. Twice hold all inputs fixed for 1.5 s."""
    time = np.arange(13001)
    u = np.tile([0.,.00585,.00098,.00495,.00023,*pads(69)],(len(time),1))
    u[:,0] = np.interp(time,[0,100,400,1900,3400,6300,6600,9500,11000,12500,12800],
                            [0,200,200,700,700,1650,1650,700,700,200,0])
    assert np.array_equal(u[1900:3401],u[9500:11001])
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
        windows = list(range(0,12901,100))
    else:
        controls = player(notes)
        windows = [ms for a,b,_,_ in notes for ms in (a, (a+b)//2-12)]
    (out/"run.json").write_text(json.dumps(dict(**geo, notes=notes, study=study, windows=windows)))
    (out/"windows.txt").write_text(" ".join(map(str, windows)))
    controls.tofile(out/"controls.f32")
    subprocess.run([binary, out, "lip"], check=True, timeout=3000)
    files = ["device.txt","controls.f32","ports.f32","field.f32","rms.f32","windows.txt","scope.f32"]
    if metal:
        files.extend(["sheet.txt", "motion.f32"])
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
    parser.add_argument("--scale", type=int, nargs="+")
    args = parser.parse_args()
    events = ([[100+i*400,500+i*400,m,1] for i,m in enumerate(args.scale)]
              if args.scale else score()[:args.limit])
    solve(args.out,args.binary,[] if args.study else events,args.cells,args.sub,args.cold,args.study,args.metal)
