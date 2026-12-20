"""Offline player and receiver for BWV 1010. See data/instruments/phrases/bwv1010.md."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import struct

import numpy as np
from scipy import fft, signal, special
from scipy.io import wavfile
from cello_receiver import LAB, RATE, C, RHO
import cello_shell as shell
from room_boundary import air_propagation, cavity_paths, diffuse_wall, paths, vented_panel
from cello_alloy import shielded_effusivity, yellow_gold

DATA = LAB.parents[1] / "data"
OPEN = (36, 43, 50, 57)
# A full-length solid Au585 A3 would exceed the wire tensile strength.
# Tune it to E3 and finger every A-string note five semitones farther up.
GOLD_OPEN = (36, 43, 50, 52)
BOW = .059  # player choice, metres from the bridge
AFTERLENGTH = .116  # m, open-D3.material-strings supported minus speaking spans
VIEW = (2, 1, 0, 3)  # C G D A to scene's D G C A order and vice versa


def string_cards():
    for midi, tag in zip(OPEN, ("ks510_c2", "dominant", "ks510_d3", "ks510_a3")):
        glob = "cello-g-*/properties.tsv" if tag == "dominant" else "cello-ks510-*/properties.tsv"
        path, = (DATA / "matdb/seed-v1").glob(glob)
        card = {r[3]: float(r[4]) for r in (line.split("\t") for line in
                path.read_text().splitlines()) if r[0] == "scalar"}
        yield midi, tag, card


def cylinder_impedance(radius, omega, rho, viscosity):
    """Transverse force / (length × velocity) for a no-slip cylinder.

    Same unsteady Stokes problem as fs-couple::air_path::cylinder.
    Evaluate its defining K1/K0 ratio at positive angular frequencies.
    """
    z = radius*np.sqrt(1j*omega*rho/viscosity)
    return np.pi*viscosity*(z*z+4*z*special.kve(1,z)/special.kve(0,z))


def fluid_loading(wires, metal=None):
    omega = np.arange(1,512)*2*np.pi*RATE/1024
    table = np.zeros((4,512),dtype='<c16')
    for i, (_,tag,card) in enumerate(string_cards()):
        # The synthetic G uses the whole-string measured Q, including air.
        if tag != "dominant" or metal is not None:
            radius = card["diameter_"+tag]/2
            table[i,1:] = cylinder_impedance(radius,omega,shell.RHO,shell.AIR_VISCOSITY)/(2*wires[i,2])
    return table.view('<f8')


def strings(metal=None):
    wires = []
    slots, bridge = shell.setup()
    spans = np.linalg.norm(slots-bridge,axis=1)
    if metal is not None:
        return np.array([metal.wire(length, card["diameter_"+tag], note, BOW)
                         for length, note, (_,tag,card) in
                         zip(spans, GOLD_OPEN, string_cards(), strict=True)])
    for midi, tag, card in string_cards():
        g = tag == "dominant"
        length = spans[len(wires)]
        density = card["linear_density_" + tag]
        bending = card["bending_stiffness_" + tag]
        # Tune before playing, including first-order bending stiffness.
        hz = 440 * 2**((midi-69)/12)
        tension = density*(2*length*hz)**2 - bending*(np.pi/length)**2
        eta = card[("loss_factor_tension_" if g else "loss_friction_") + tag]
        eta_b = card[("loss_factor_bending_" if g else "loss_bending_") + tag]
        twist = [0., 0., 0.]
        if midi == 50:
            table = DATA.parent / "crates/fs-couple/examples/material_strings/measured-torsion.tsv"
            row, = [s.split("\t") for s in table.read_text().splitlines()
                    if s.startswith("mansour-2016-kaplan-cello-d3-open\t")]
            assert np.isclose(float(row[3]), length)
            twist = list(map(float, row[4:7]))
        wires.append([length, tension, density, bending, eta, eta_b, BOW, *twist])
    # Approximate the other two steel Kaplan cores by similar cylinders.
    # Surface impedance I*c/r² with polar inertia I = mu*r²/2. Only D
    # has measured torsion. Don't transfer steel properties to synthetic G.
    speed = 2*wires[2][0]*wires[2][7]
    for i in (0, 3):
        length, _, density = wires[i][:3]
        wires[i][7:] = [speed/(2*length), .5*density*speed, wires[2][9]]
    return np.array(wires)


def bow_stations(wires):
    """Offsets along the hair in metres from the centre of the C–A arc."""
    nuts, bridge = shell.setup()
    points = bridge[:, :2] + (nuts[:, :2]-bridge[:, :2])*(BOW/wires[:, 0])[:, None]
    # Each adjacent pair defines the straight segment of hair between
    # those strings in its double-stop plane. Positive draw advances the
    # stick toward A, so the contact coordinate decreases from C to A.
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return arc[-1]/2 - arc


def bow_roll(wires):
    """Normal travel at either string for a roll around the pair midpoint."""
    _, bridge = shell.setup()
    axes = shell.bow_axes(bridge[:, :2], BOW, wires[:, 0])
    turn = np.diff(np.arctan2(axes[:, 1], axes[:, 0]))
    # Small rotation about the middle of the double-stop plane.
    return -np.diff(bow_stations(wires))*turn/2


def hair_card():
    path, = (DATA / "matdb/seed-v1").glob("bow-hair-horse-*/properties.tsv")
    return {r[3]: float(r[4]) for r in (line.split("\t") for line in
            path.read_text().splitlines()) if r[0] == "scalar"}


def hair():
    card = hair_card()
    area = card["hairs_in_contact_with_string_at_most"] * np.pi * .000095**2
    return [card["young_modulus_dynamic"]*area, card["kelvin_voigt_young_viscosity_pw98_model"]*area,
            card["cello_bow_hair_length_frog_to_tip"]]


def ribbon():
    card = hair_card()
    ea, _, length = hair()
    return [card["cello_bow_ribbon_width"], card["density"]*length*ea/card["young_modulus_dynamic"]]


def ribbon_modes():
    """Transverse bundle and axial skin. Mansour et al. Part 2, Table I."""
    card = hair_card()
    mass = card["cello_bow_hair_ribbon_mass"]
    # Match the total moving mass. Unbonded round fibres bend about
    # their own centroids, without a parallel-axis contribution.
    area = mass/(card["density"]*card["cello_bow_hair_length_frog_to_tip"])
    inertia = area**2/(4*np.pi*card["cello_bow_hair_count_estimate"])
    return [mass, 70., card["young_modulus_dynamic"]*inertia, 20., 64, 10.]


def wolf_weight(wires):
    """Size the G sleeve for the installed tension and afterlength."""
    index = OPEN.index(43)  # G afterlength
    distance = .045  # clamp centre from bridge, player setup in metres
    _, tension, density = wires[index, :3]
    omega = 2*np.pi*194  # fixed-end accessory tuning, not a shell frequency
    # Transverse dynamic stiffness of each taut segment is T k cot(k L).
    k = omega*np.sqrt(density/tension)
    stiffness = tension*k*sum(1/np.tan(k*d) for d in (distance, AFTERLENGTH-distance))
    mass = stiffness/omega**2
    if not 0 < mass < .02:
        raise ValueError("Cannot tune this afterlength with a small brass weight")
    return index, distance, mass


# Stroke starts within a bar, in sixteenths. Unlisted notes are détaché.
SLURS = {49: [0, 10], 50: [6], 51: [0], 59: [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
         60: [0, 4, 7, 8, 12], 61: [0, 4, 7, 8], 74: [0, 4, 6, 8, 10, 12, 14],
         76: [0, 8, 12], 78: [0, 4, 6, 8, 10, 12, 14], 79: [0, 2, 4, 6, 8, 10, 12],
         80: [0, 5, 8, 12], 81: [0, 4, 8], 88: [0, 8], 89: [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
         90: [0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]}
for bar in (56, 57, 58, 77):
    SLURS[bar] = [0, 4, 8, 12]
# Clear the two intervening strings between the low D and high C sharp.
# Retake at the middle of the long scale before reaching the frog.
SLURS[56].insert(1,1)
SLURS[51].append(8)
for bar in range(70, 74):
    SLURS[bar] = [0, 2, 4, 8, 10, 12]

# Interpretive markings, like a conductor's pencil marks. Fractional bar,
# half notes/minute and right-hand speed (m/s). Interpolate through each
# phrase, including the two statements of the opening figure.
PHRASING = np.array([
    (1, 37, .16), (3, 41, .22), (6, 42, .19), (9, 38, .15),
    (13, 42, .23), (17, 41, .20), (21, 40, .17), (24, 37, .21),
    (25, 39, .15), (28, 42, .19), (31, 42, .24), (34, 40, .19),
    (37, 38, .17), (39, 41, .20), (43, 42, .22), (45, 40, .17),
    (48, 39, .21), (49, 34, .18), (50, 41, .14), (52, 40, .17),
    (56, 42, .22), (59, 38, .18), (61, 39, .20), (62, 38, .15),
    (65, 41, .20), (70, 42, .22), (74, 40, .18), (79, 43, .23),
    (81, 38, .17), (82, 36, .14), (85, 41, .20), (88, 40, .23),
    (90, 36, .17), (91, 29, .18), (92, 29, .20),
]).T


# Alternate readings in the reference performance. Keep the source
# edition intact. Keys are measure and sixteenth offset, before fingering.
READINGS = {(29,0):46, (32,10):44, (32,12):48, (32,14):41,
            (35,2):58, (35,4):56, (35,6):52}


# An alternate reading, transcribed by ear from Ma (see bwv1010.md).
# Milliseconds per finger, including the final held principal. The first
# turn starts on the upper neighbour. These are hand instructions, never
# samples of the reference or changes to the resulting pressure.
TURNS = {
    (61, 8): (1, [170, 250, 180, 170, 150, 130, 115, 110, 105, 100,
                  95, 95, 90, 90, 90, 90, 90, 90, 85, 85, 85, 85, 90, 920]),
    (81, 8): (0, [230, 150, 110, 95, 90, 80, 80, 75, 75, 70, 70, 70, 680]),
    (90, 0): (0, [270, 175, 140, 115, 100, 90, 85, 80, 80, 75, 75, 75, 850]),
}


# First statement, answer, changed harmony, answer. Durations in ms
# and relative right-arm speeds *at* those eight attacks. These and the
# markings below are performance choices, independent of material.
OPENING = (
    ([1140,600,385,390,270,340,335,615], [1.,1.,.90,.74,1.28,.75,.80,.67]),
    ([510,410,290,340,275,350,265,600], [.78,.93,.80,.68,.90,.76,.67,.75]),
    ([615,430,340,370,250,350,270,380], [1.,1.10,.98,.87,1.13,.89,.90,.91]),
    ([510,380,335,370,255,320,260,440], [.86,.94,.86,.70,1.07,.67,.79,.63]),
)

# Like PHRASING, in half notes/minute and m/s. Bring out the long
# lines over the repeated figures. Gather pace between the rolled
# chords and pull well back before the return of the opening.
RECITAL_PHRASING = np.array([
    (1,37,.16), (3,41,.22), (5,41,.20), (6,41,.15), (7,42,.19),
    (8,40,.14), (9,40,.16), (10,39,.13), (11,37,.21), (13,44,.24),
    (14,40,.17), (15,39,.20), (17,44,.16), (18,40,.185), (20,41,.145),
    (21,42,.17), (23,43,.205), (24,41,.215), (25,40,.125), (27,41,.19),
    (28,43,.15), (29,44,.22), (30,42,.17), (31,38,.235), (32,40,.18),
    (34,40,.165), (36,43,.20), (37,42,.16), (38,37,.19), (39,37,.145),
    (39.7,44,.085), (41,44,.19), (43,43,.23), (44,38,.185), (45,41,.135),
    (47,42,.195), (48,37,.17), (49,30,.135), (50,44,.12), (51,43,.155),
    (52,39,.115), (53,43,.155), (54,43,.135), (55,41,.185), (56,43,.21),
    (57,48,.17), (58,46,.145), (59,39,.19), (60,38,.205), (61,39,.20),
    (62,29,.095), (63,37,.125), (64,38,.17), (66,40,.15), (68,40,.205),
    (69,39,.15), (70,37,.22), (71,49,.175), (73,50,.145), (75,48,.21),
    (76,39,.195), (77,46,.175), (79,46,.205), (80,37,.22), (81,38,.17),
    (82,38,.165), (83,43,.13), (84,45,.205), (85,45,.165), (86,42,.21),
    (87,40,.18), (88,39,.195), (89,42,.21), (90,35,.17), (91,29,.18), (92,29,.20),
]).T


def score(bars=91, *, recital=False):
    lines = (DATA / "instruments/phrases/bwv1010-prelude.tsv").read_text().splitlines()
    notes = []
    strokes = []
    t = 80.
    phrasing = RECITAL_PHRASING if recital else PHRASING
    for line in (line for line in lines if not line.startswith("#")):
        bar, events = line.split("\t")
        bar = int(bar)
        if bar > bars:
            break
        # Broad half-note pulse. Leave the opening bass and the return
        # of the same figure time to speak before crossing three strings.
        beat = np.arange(16)/16
        beats = 60_000/np.interp(bar+beat, *phrasing[:2])/8
        if len(events.split()) == 8 and bar not in SLURS:
            # Leave room for the sweep across the strings after the bass.
            beats[:2] *= 1.13
            beats[2:10] *= .9675
        if bar == 1:
            beats[:2] *= 3.1
            beats[2:4] *= 1.45
        if bar == 82:
            beats[:2] *= 2
        if bar == 49:
            beats[:6] *= 1.85
        # Give the low D time to speak before the leap to the A string,
        # and broaden the rolled entries as in the reference performance.
        if bar == 56:
            beats[0] *= 2.5
        if bar in (59,60):
            beats[:4] *= 1.8
        if recital:
            if bar <= len(OPENING):
                beats = np.repeat(OPENING[bar-1][0], 2)/2
            elif len(events.split()) == 8 and bar not in SLURS:
                # Place the apex of the line, let the middle notes
                # run and leave time to come back to the bass.
                timing = ([1.,1.10,.97,.92,.96,.94,.89,1.22] if bar < 40 or bar >= 82
                          else [1.,.88,.91,1.01,1.10,.91,1.06,1.13])
                shaped = beats*np.repeat(timing, 2)
                beats = shaped*(beats.sum()/shaped.sum())
            if bar == 49:
                beats[:6] = 305
                beats[6:10] = 490
                beats[10:] = [445, 325, 210, 190, 170, 155]
            if bar in (59, 60):
                beats[:4] *= 1.34
            if bar == 62:
                beats[:2] *= 1.7
            if bar == 80:
                beats[:5] *= 1.62
            if bar == 61:
                # Broaden the rolled chord, breathe after the resolution.
                beats[:8] = [455, 455, 455, 330, 240, 245, 310, 480]
                beats[14:] = 820
            if bar == 81:
                beats[14:] = 705
            for (measure, pos), (_, fingers) in TURNS.items():
                if bar == measure:
                    span = 5 if bar == 90 else 6
                    beats[pos:pos+span] = sum(fingers)/span
        grid = np.rint(t + np.r_[0, beats.cumsum()]).astype(int).tolist()
        t += sum(beats)
        if recital and bar in (61, 81):
            t += 610 if bar == 61 else 245
        chords = {}
        for part in events.split():
            pos, length, pitch = map(int, part.split(":"))
            pitch = READINGS.get((bar,pos),pitch)
            chords.setdefault(pos, []).append((pitch, length))
        # Across the recurring eight-note figures, carry the treble
        # descent in groups of three, two and two. Retake for any
        # crossing over an intervening string. Keep written slurs intact.
        grouped = (bar not in SLURS and sorted(chords) == list(range(0,16,2))
                   and all(len(c) == 1 and c[0][1] == 2 for c in chords.values()))
        for pos, chord in sorted(chords.items()):
            if (pos in SLURS.get(bar, (0,2,8,12) if grouped else chords)
                    or recital and bar in (61, 81) and pos == 14):
                strokes.append(grid[pos])
            below = 4
            for rank, (pitch, length) in enumerate(sorted(chord, reverse=True)):
                wire = max(i for i in range(below) if OPEN[i] <= pitch)
                # In the fast turns keep the bow on D for the whole
                # group, using fourth position to reach A and B flat.
                if bar == 57 or (bar == 77 and pos < 8):
                    wire = 2
                if grouped and strokes[-1] != grid[pos] and abs(wire-notes[-1][2]) > 1:
                    strokes.append(grid[pos])
                below = wire
                # Roll from the bass pair to the treble pair. Let go of
                # the lower strings with the bow, leave them free to ring.
                bass = rank >= len(chord)-2
                roll = 210 if bar == 91 else 320 if len(chord) == 4 else 125 if len(chord) == 3 else 0
                if recital and bar == 91:
                    roll = 350
                elif recital and len(chord) == 3:
                    # Sustain the lower pair while the middle voice
                    # holds and the outer finger changes strings.
                    roll = 185
                start = grid[pos] + (0 if bass else roll)
                if bar == 91:
                    # Fermata. Sustain the upper pair through the third beat.
                    length = 12
                end = grid[pos+length] if rank < 2 else grid[pos]+roll
                trill = bar in (61, 81) and pos == 8 and length == 6
                upper = 0
                if recital and (trill or bar == 90 and pos == 0):
                    upper, fingers = TURNS[bar, pos]
                    edges = [start, *(start+np.cumsum(fingers)).tolist()]
                    assert edges[-1] == end
                    if bar == 90:
                        strokes.append(edges[-2])
                elif trill:
                    edges = np.rint(np.linspace(start, end, 10)).astype(int).tolist()
                else:
                    edges = [start, end]
                for i, (a, b) in enumerate(zip(edges, edges[1:])):
                    notes.append([a, b, wire, pitch+(i+upper)%2, bar])
    return sorted(notes), strokes, round(t+1450)


def transfers(notes, strokes):
    """Single bow stroke, adjacent strings, room to rock across both."""
    result = []
    for j, (a,b,i,_,bar) in enumerate(notes[:-1]):
        start,end,k,_,_ = notes[j+1]
        if start != b or b in strokes or abs(k-i) != 1 or min(b-a,end-b) < 80:
            continue
        # Exclude chords, their rolls and the fermata.
        if (bar in (49,91) or (j and notes[j-1][1] > a)
                or (j+2 < len(notes) and notes[j+2][0] == start)):
            continue
        result.append((b,i,k))
    return result


def finger_release(notes, j, duration, wires, tuning=OPEN):
    """First conflict for a held finger, measured along the fingerboard.

    Assume a hand spanning three semitones in half position. A new
    stopped note must fit the entire held set. Release the earlier
    note first when another string needs the same finger.
    """
    _, end, i, pitch, _ = notes[j]
    position = wires[i, 0]*(1-2**((tuning[i]-pitch)/12))
    reach = wires[i, 0]*(2**(-1/12)-2**(-4/12))
    for start, _, k, other, _ in notes[j+1:]:
        # Allow 90 ms for release plus 65 ms for a fresh landing.
        if k == i:
            return max(end, start-155)
        if other == tuning[k]:
            continue
        stop = wires[k, 0]*(1-2**((tuning[k]-other)/12))
        if other-tuning[k] == pitch-tuning[i] or abs(position-stop) > reach:
            return max(end, start-65)
    return duration-155


def fingertip_losses(wires, tuning):
    # Keep the same empirical finger-side loss proxy for the same hand.
    # Au585 has zero tension loss in the wire, not a lossless fingertip.
    return strings()[:,4] if tuning == GOLD_OPEN else wires[:,4]


def gestures(notes, strokes, duration, wires, tuning=OPEN, *, recital=False):
    finger_losses = fingertip_losses(wires, tuning)
    control = np.zeros((duration+1, 4, 4))
    control[:, :, :2] = 1.
    # Smooth changes of bow direction. Re-centre within the usable hair
    # length by shortening strokes that approach the tip or frog.
    speed = np.zeros(duration+1)
    cruise = np.zeros(duration+1)
    x = .27
    sign = 1
    ease = lambda u: .5-.5*np.cos(np.pi*np.clip(u, 0, 1))
    bars = [next(n[0] for n in notes if n[4] == bar)
            for bar in range(1, notes[-1][4]+1)] + [duration-1450]
    marking = np.interp(np.arange(duration+1), bars, np.arange(1, len(bars)+1))
    phrasing = RECITAL_PHRASING if recital else PHRASING
    bow_speed = np.interp(marking, phrasing[0], phrasing[2])
    eighth = {}
    if recital:
        # The accent follows the written note, even when a long first
        # note displaces the whole group. Count a double stop only once.
        for bar in range(1, len(bars)):
            onsets = sorted({a for a,*_,k in notes if k == bar})
            if len(onsets) == 8 and bar not in SLURS:
                eighth.update((a,i) for i,a in enumerate(onsets))
        stop = bars[min(len(OPENING), len(bars)-1)]
        entries = [a for a in eighth if a < stop]
        speeds = [v for _, row in OPENING for v in row]
        first = notes[0][1]
        bow_speed[:first] *= .65+.64*ease((np.arange(first)-bars[0])/745)
        bow_speed[first:stop] *= np.interp(np.arange(first,stop), [*entries,stop],
                                            [*speeds[:len(entries)],1.])
        # Let the G resolve softly after the long trill. Keep the bow
        # moving across both strings on the B-flat pedal in bar 81.
        for bar, times, draws in (
                (61, [0,210,1200,1640], [.057,.063,.048,.027]),
                (81, [0,330,1100,1410], [.107,.131,.122,.088])):
            if bar < len(bars):
                a = max(t for t,*_,k in notes if k == bar)
                bow_speed[a:a+times[-1]] = np.interp(np.arange(times[-1]), times, draws)
        if 90 < len(bars):
            a = bars[89]
            length = sum(TURNS[90,0][1])
            bow_speed[a:a+length] = np.interp(np.arange(length), [0,375,1400,1580,2030,length-1],
                                              [.135,.177,.205,.124,.106,.13])
    if recital and len(bars) > 49:
        # Let the C-sharp die away. Pick up the scale with very little
        # hair speed, opening the arm as the fingers gather pace.
        a, b = bars[48:50]
        pickup = next(t for t, *_, bar in notes if bar == 49 and t > a)
        bow_speed[a:b] = np.interp(np.arange(a,b), [a, pickup, pickup+445, b],
                                   [.16, .068, .091, bow_speed[b]])
    # Allocate a stroke by hand effort. For comparable stick/slip motion
    # the load scale is Z v / beta and the work rate scales as Z v² / beta.
    # Use open D as the player's reference speed. Double stops share
    # the hand speed and slurred strokes keep the initial allocation.
    impedance = np.sqrt(wires[:, 1]*wires[:, 2])
    resistance = impedance*wires[:, 0]/wires[:, 6]
    for start, stop in zip(strokes, strokes[1:]+[duration]):
        end = min(stop, max(b for a, b, *_ in notes if start <= a < stop))
        u = np.arange(end-start)
        # Guettler start. Seat the hair at rest, then accelerate under
        # load. A 240 Hz bow capture gives 4.54 m/s² at the 98th percentile
        # (Pàmies-Vilà et al., cello-open-strings-bow-kinematics).
        # Keep the draw moving between slurs. A slow open-string exercise
        # has a different attack and release from the running arpeggios.
        pitch, string = min((m, i) for a, _, i, m, _ in notes if a == start)
        effort = resistance[string]*2**((tuning[string]-pitch)/12)
        period = 1000 / (440*2**((pitch-69)/12))
        settle = 6
        ramp = min(.4*(end-start-settle), max(72., 11*period))
        closing = start == strokes[-1] and notes[-1][4] == 91
        fall = min(.29*(end-start), 320. if end-start > 1500 and not closing else 86.)
        if recital:
            # A long slur may end on a very short note. Keep the
            # weight on until that note speaks, leaving at least
            # a small reversal window through a fast trill.
            last_entry = max(a for a, *_ in notes if start <= a < end)
            fall = min(fall, max(52., .52*(end-last_entry)))
        rise = np.clip((u-settle)/ramp, 0, 1)
        retreat = np.clip((end-start-u)/fall, 0, 1)
        arc = (np.sin(np.pi/2*rise)*np.sin(np.pi/2*retreat))**1.35
        # In the arpeggios lean into the high note, then draw away.
        slot = eighth.get(start, int(8*(marking[start] % 1) + .5) % 8)
        emphasis = (.83, 1.15, 1., .87, 1.06, .93, .77, .79)[slot]
        phase = (u/(end-start))**(1.28 if slot < 2 else .67)
        pulse = bow_speed[start:end]*(.85+.48*np.sin(np.pi*phase))
        if recital and 90 < len(bars) and start == bars[89]:
            # Carry the accelerating turn into the new bow on the
            # principal. The arpeggio accent would ease off just as
            # the last neighbour needs the moving hair.
            pulse = bow_speed[start:end]*(.96+.4*ease(u/(end-start)))
        if closing:
            # Spend some hair seating the bass pair. Save enough for the
            # arm to accelerate through the upper pair before lifting.
            pulse = bow_speed[start:end]*(.62+.8*ease((265-u)/140)+1.6*ease(u/(end-start))**3)
            if recital:
                pulse = bow_speed[start:end]*(.7+1.1*ease((380-u)/120)+1.5*ease(u/(end-start))**3)
        pulse *= np.sqrt(resistance[2]/effort)
        if 300 < end-start < 900:
            pulse *= emphasis
        room = .575-x if sign > 0 else x-.04
        # The hair stiffens near either end. Leave a hand's breadth in
        # reserve through a long turn, or the string can lose contact
        # before the resolution even while the player presses.
        margin = .105 if recital and int(marking[start]) in (61, 81, 90) and end-start > 1150 else 0.
        if room-margin < min(.25-margin, max(.06, (arc @ pulse)/1000)):
            sign *= -1
            room = .575-x if sign > 0 else x-.04
        room -= margin
        # Recover hair gradually after unequal slurs instead of arriving
        # at the frog with no room left for the next down-bow.
        pulse *= 1 + sign*(.30-x)
        travel = (arc*pulse).sum()/1000
        cruise[start:end] = pulse * min(1, room/travel)
        speed[start:end] = sign * arc * cruise[start:end]
        # The hair carries part of the load at rest. Relieve pressure
        # faster than speed as the stick begins to lift.
        cruise[start:end] *= np.maximum(.45*(1+rise), arc)*retreat**1.75
        x += speed[start:end].sum()/1000
        sign *= -1
    control[:, :, 2] = speed[:, None]
    crossings = transfers(notes, strokes)
    receiving = {(b, k) for b, _, k in crossings}
    last = [-1]*4
    for j, (a, b, i, pitch, bar) in enumerate(notes):
        idle = a - last[i]
        legato = last[i] == a and a not in strokes
        last[i] = b
        ratio = 2**((tuning[i]-pitch)/12)
        old = control[a-10, i, 0]
        if old == ratio and idle >= 100 and i < 2:
            # Quiet the sympathetic bass before crossing back to it. A
            # light finger touch absorbs returning waves for a few cycles
            # and clears the string before the new bow stroke starts.
            control[a-85:a-5, i, 1] *= 1 - .95*ease(np.arange(80)/24)*ease(np.arange(80, 0, -1)/22)
        if old != ratio:
            # A change of fingers switches between two stationary stops.
            # A continuously moving stop here would play a glissando.
            control[a-5:, i, 0] = ratio
            if legato:
                control[a-10:a, i, 1] *= 1 - .45*ease(np.arange(10)/5)*ease(np.arange(10,0,-1)/5)
            else:
                control[a-27:a, i, 1] *= 1 - .95*ease(np.arange(27)/12)*ease(np.arange(27, 0, -1)/5)
        length, tension, density = wires[i,:3]
        # Retain fingertip loss when replacing the wound strings by solid wire.
        eta = finger_losses[i]
        next_use = next((n[0] for n in notes[j+1:] if n[2] == i), duration)
        # A lifted bow leaves open strings free. A held stop continues
        # to absorb energy even after the bow moves to another string.
        if ratio < 1:
            control[a:b, i, 1] *= np.exp(-2*np.pi*eta)
            # The finger can stay down briefly to let the bass ring. When
            # it lifts, damp the old stop before opening up to the nut.
            if bar == 91:
                # Keep the closing chord fingered while both pairs decay.
                # Relax all four fingers together, without snapping to the nut.
                off = notes[-1][1]
                control[off:, i, 1] *= 1-.96*ease(np.arange(duration+1-off)/340)
            elif next_use > b+225:
                lift = max(b+55, finger_release(notes, j, duration, wires, tuning))
                control[b:lift+60, i, 1] *= np.exp(-2*np.pi*eta)
                control[lift:lift+90, i, 1] *= 1-.97*ease(np.arange(90)/48)*ease(np.arange(90,0,-1)/16)
                control[lift+60:, i, 0] = 1
        u = np.arange(b-a)
        # Keep the load proportional to Z*v/beta for each stop. These
        # are player settings, chosen after a bow-force sweep.
        weight = (1.24, 1.19, 1.23, .81)[i]
        normal = weight*np.sqrt(tension*density)*cruise[a:b]*length*ratio/BOW
        # Keep the load through acceleration. Unload as the bow slows
        # into the reversal, letting the string ring through a crossing.
        release_stroke = b in strokes or b == notes[-1][1] or bar == 49 and a in strokes
        # A crossing needs clearance. Reversing on the same string only
        # requires releasing enough pressure for the next finger to land.
        crossing = j+1 < len(notes) and notes[j+1][2] != i and bar != 91
        lift = min(.12*(b-a), 28. if crossing else 12.) if release_stroke else 0.
        release = min(.16*(b-a), 35.)
        # Seat over the first six ms and continue loading through
        # the start of the draw instead of reaching full pressure at rest.
        # Within a stroke the finger transition or the crossing below
        # already supplies a continuous load. Do not start the bow again.
        loading = 1. if legato or (a, i) in receiving else ease(u/18)
        control[a:b, i, 3] = normal*loading*ease((b-a-u-lift)/release)
        if legato:
            control[a-35:a+3, i, 3] = np.linspace(control[a-35, i, 3], normal[3], 38, endpoint=False)
    # Rock the fingertip on sustained stopped notes. Motion is in metres
    # on the fingerboard and changes the wave travel distance. Keep the
    # final 30 ms clear for the next finger's landing or shift.
    for a, b, i, pitch, _ in notes:
        if pitch == tuning[i] or b-a < 300:
            continue
        u = np.arange(b-a)
        travel = .0042*ease((u-30)/110)*ease((b-a-u-30)/65)
        rate = 5.5 + .4*np.cos(a/530)
        control[a:b, i, 0] += travel*np.sin(2*np.pi*rate*(a+u)/1000)/wires[i, 0]
    # During a slurred crossing the hand keeps pressing as the ribbon
    # rolls over both strings. Seat the new finger before first contact.
    # Transfer the shared normal force over 36 ms, centred 6 ms early.
    for b,i,k in crossings:
        q = np.arange(-36,13)
        u = ease((q+24)/36)
        force = (1-u)*control[b-37,i,3] + u*control[b+13,k,3]
        assert not control[b-52:b,k,3].any()
        control[b-52:b-25,k,:2] = control[b-27:b,k,:2].copy()
        control[b-25:b,k,:2] = control[b,k,:2]
        control[b+q,i,3] = (1-u)*force
        control[b+q,k,3] = u*force
    return control, .27 + np.r_[0, np.cumsum(speed[:-1]+speed[1:])/2000]


def room_paths(angle, order, length, origin):
    """Unfold the listener through specular walls, in shell coordinates."""
    index = np.arange(-order, order+1)
    cells = np.stack(np.meshgrid(index, index, index), axis=-1).reshape(-1, 3)
    cells = cells[np.abs(cells).sum(axis=1) <= order]
    mic = origin+[np.sin(angle), np.cos(angle), 0.]
    delta = cells*length + np.where(cells%2 == 0, mic, length-mic) - origin
    # Aim each cardioid at the instrument. A mirror reverses the
    # corresponding component of the final leg at every bounce.
    arriving = delta*np.where(cells%2 == 0,1.,-1.)
    cosine = (arriving @ (mic-origin))/np.linalg.norm(delta,axis=1)
    pickup = (1+np.clip(cosine,-1,1))/2
    return cells, delta*[1., -1., 1.], pickup


def images(angle, order):
    """Legacy constant-admittance hall retained for comparisons."""
    cells, delta, pickup = room_paths(angle, order, np.array([11.6, 16.7, 7.8]),
                                      np.array([5.2, 5.1, .88]))
    floor, wall = diffuse_wall(.10), diffuse_wall(.15)
    reflected = paths(cells, delta, [(wall, wall), (wall, wall), (floor, wall)])
    return delta, reflected*pickup, abs(cells).sum(axis=1)


def chamber_microphones(model, forces):
    """Exact paths to first reflections. Group distant images by departure angle."""
    rays = np.stack(np.mgrid[-1:2, -1:2, -1:2], axis=-1).reshape(-1, 3)
    rays = rays[np.any(rays, axis=1)]
    rays = rays/np.linalg.norm(rays, axis=1)[:, None]
    # The 26 far-field kernels alone would retain 12.7 GiB on the alloy
    # model. Cache short responses only and stream longer ones per mic.
    kernels = [shell.receiver(model, rays[0], far=True)]
    if len(rays)*kernels[0].nbytes <= 1 << 30:
        kernels.extend(shell.receiver(model, ray, far=True) for ray in rays[1:])
    for angle in (-np.pi/4, 0., np.pi/4):
        points, gain, order = images(angle, 60)
        late = order >= 2
        distance = np.linalg.norm(points[late], axis=1)
        nearest = np.argmax(points[late] @ rays.T, axis=1)
        delay = (distance-1)*RATE/C
        strength = gain[late]/distance
        result = np.zeros((len(kernels[0]), kernels[0].shape[1]+int(delay.max())+2))
        for point, wall in zip(points[~late], gain[~late]):
            path = shell.receiver(model, point)
            result[:, :path.shape[1]] += wall*path
        for i, ray in enumerate(rays):
            kernel = kernels[i] if i < len(kernels) else shell.receiver(model, ray, far=True)
            subset = nearest == i
            t = delay[subset]
            k = t.astype(int)
            train = np.zeros(k.max()+2)
            np.add.at(train, k, strength[subset]*(1-(t-k)))
            np.add.at(train, k+1, strength[subset]*(t-k))
            path = signal.fftconvolve(kernel, train[None, :], axes=1)
            if path.shape[1] > result.shape[1]:
                result = np.pad(result, ((0, 0), (0, path.shape[1]-result.shape[1])))
            result[:, :path.shape[1]] += path
        yield shell.response(forces, result)


RECITAL = dict(size=[8.6, 12.7, 5.7], source=[3.65, 2.55, .88], order=54,
               humidity=.50, sides=.20, rear=.60, ceiling=.45, gapsMm=[8, 24])


def recital_paths(model, angle, rays):
    """Accumulate each wall encounter before applying any bridge loads."""
    cells, points, pickup = room_paths(angle, RECITAL["order"], np.array(RECITAL["size"]),
                                       np.array(RECITAL["source"]))
    late = abs(cells).sum(axis=1) >= 2
    floor, wall = diffuse_wall(.10), diffuse_wall(.15)
    size = 1024
    air = air_propagation(RATE, size, RECITAL["humidity"])
    shallow, deep = (vented_panel(RATE, size, RHO, C, depth=d/1000) for d in RECITAL["gapsMm"])

    def lined(fraction, panel):
        if not 0 <= fraction <= 1:
            raise ValueError("Invalid wall coverage")
        return (1-fraction)*wall + fraction*panel

    # Low Y is the stage reflector behind the player. The rear wall
    # faces the player. Adjacent patches share pressure and add flows.
    side = lined(RECITAL["sides"], shallow)
    walls = [(side, side), (floor, lined(RECITAL["rear"], deep)),
             (floor, lined(RECITAL["ceiling"], (shallow+deep)/2))]
    first = cavity_paths(cells[~late], points[~late], walls, air)
    if np.max(abs(first[:, -16:])) > 1e-9:
        raise ValueError("First arrivals exceed the transform window")
    for point, weight, h in zip(points[~late], pickup[~late], first):
        if weight:
            yield shell.propagation(model, point), weight*h

    # All later images retain their own distance, wall history and
    # incidence. Only the far-field source directivity is quantized.
    distance = np.linalg.norm(points[late], axis=1)
    nearest = np.argmax(points[late] @ rays.T, axis=1)
    delay = (distance-1)*RATE/C
    gain = pickup[late]/distance
    cells, points = cells[late], points[late]
    for i, ray in enumerate(rays):
        indices = np.flatnonzero(nearest == i)
        if not len(indices):
            continue
        train = np.zeros(int(delay[indices].max())+size+1)
        for start in range(0, len(indices), 1024):
            ix = indices[start:start+1024]
            impulses = cavity_paths(cells[ix], points[ix], walls, air)
            if np.max(abs(impulses[:, -16:])) > 1e-9:
                raise ValueError("Wall memory exceeds the transform window")
            t = delay[ix]
            k = t.astype(int)
            bins = k[:, None]+np.arange(impulses.shape[1])
            pressure = impulses*gain[ix, None]
            np.add.at(train, bins, pressure*(1-(t-k))[:, None])
            np.add.at(train, bins+1, pressure*(t-k)[:, None])
        yield shell.propagation(model, ray, far=True), train


def recital_kernel(model, angle):
    # Sum delayed observations BEFORE integrating the modal impulse.
    # A weakly damped metal mode then needs just one long recurrence.
    # The cube's boundary gives 98 distinct outgoing directions.
    rays = np.stack(np.mgrid[-2:3, -2:3, -2:3], axis=-1).reshape(-1, 3)
    rays = rays[np.max(abs(rays), axis=1) == 2]
    rays = rays/np.linalg.norm(rays, axis=1)[:, None]
    paths = list(recital_paths(model, angle, rays))
    length = max(len(h)+len(w)-1 for h, w in paths)
    total = np.zeros((length, len(model[0])))
    size = fft.next_fast_len(length, real=True)
    # Bound temporary storage independently of modal count.
    for start in range(0, total.shape[1], 32):
        span = slice(start, start+32)
        spectrum = 0.
        for h, w in paths:
            spectrum += fft.rfft(h[:, span].T, size)*fft.rfft(w, size)
        total[:, span] = fft.irfft(spectrum, size)[:, :length].T
    return shell.kernels(model[0], total)


def microphones(model, forces):
    """Three one-metre cardioids. Drive the entire field from notch forces."""
    for angle in (-np.pi/4, 0., np.pi/4):
        print("Recital receiver", np.rad2deg(angle), "degrees", flush=True)
        yield shell.response(forces, recital_kernel(model, angle))


def compand(traces, scales):
    return np.rint(np.sign(traces)*np.sqrt(abs(traces)/scales)*127).astype("i1")


def probe_codes(traces, scales):
    codes = compand(traces, scales)
    # Zero carries state for load and both ribbon slips. Reserve it for
    # actual lift or stick, even for motion below half a code step.
    for j in (1, 2, 26):
        tiny = (codes[:, j] == 0) & (traces[:, j] != 0)
        codes[tiny, j] = np.sign(traces[tiny, j])
    if traces.shape[1] == 28:
        # Linear bridge-side fraction. Endpoints mean exact separation.
        share = traces[:,27]
        both = (share > 0) & (share < 1)
        codes[:,27] = np.rint(127*share)
        codes[both,27] = np.clip(codes[both,27], 1, 126)
    return codes


def bearing_changes(edges):
    """The highest-load wire, in runs on the 3 kHz display clock.

    Encode the solver's tie break before load quantization. Zero means
    no contact. One to four are C, G, D and the treble wire.
    """
    tags = np.frombuffer(edges, dtype=np.uint8)[::16] >> 4
    changes = np.flatnonzero(np.diff(tags, prepend=np.uint8(0)))
    return np.column_stack((changes, tags[changes])).tolist()


def export(args, notes, strokes, bow, wires, weight, model, *, written=None, fingering=None):
    width = 28 if args.split_ribbon else 27
    raw = np.memmap(args.output/"probes.f32", "<f4", mode="r").reshape(-1, width+1)
    if len(raw) != (len(bow)-1)*(RATE//1000):
        raise ValueError("Probe duration differs from the played bow motion")
    forces = -raw[:, 3:11].astype(float)
    work = np.einsum("ij,ij->", forces, raw[:, 11:19])/RATE
    print("Bridge work (J)", work)
    if not 0 < work:
        raise ValueError("Nonpositive bridge work")
    # Replay the linear observation from each independent string load.
    # Check it against the actual feedback velocities before evaluating air.
    body = model[0]
    for i in range(8):
        port = shell.kernels(body, body[None, :, i+2], acceleration=False)
        v = shell.response(forces, port)
        error = np.linalg.norm(v-raw[:, i+11])/np.linalg.norm(v)
        if not error < 1e-5:
            raise ValueError(f"Velocity mismatch at notch {i}: {error}")
    # The centre mic has its own acoustic path. Preserve one gain for
    # all three channels and exactly the same time origin in both files.
    left, centre, right = microphones(model, forces)
    scale = max(np.max(abs(x)) for x in (left, centre, right))/.85
    assert np.isfinite(scale) and scale > 0
    # WebKit can retain encoder padding on mono MP3 while trimming the
    # stereo file. Give the centre path an exact sample count with FLAC.
    for name, channels, codec, extension in (
        ("prelude", np.column_stack((left, right)), ["-c:a", "libmp3lame", "-b:a", "256k"], ".mp3"),
        ("centre", centre, ["-c:a", "flac"], ".flac"),
    ):
        path = args.output/(name+".wav")
        wavfile.write(path, RATE, np.rint(channels*(32767/scale)).astype("<i2"))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", path,
                        *codec, "-threads", "1",
                        args.output/("cello-"+name+extension)], timeout=120, check=True)

    # Anti-alias before downsampling force and pressure. Take contact
    # variables at the centre sample so actual stick/slip zeros survive.
    traces = np.empty((len(raw)//16, width), dtype=np.float32)
    channels = [*raw.T[:7], left, centre, right, *raw.T[11:15], *raw.T[7:11], *raw.T[19:]]
    for j, x in enumerate(channels):
        traces[:, j] = x[::16] if j in (1, 2) or j >= 18 else signal.resample_poly(x, 1, 16)
    scales = abs(traces).max(axis=0)
    if args.split_ribbon:
        scales[27] = 1.
    assert (scales > 0).all()
    codes = probe_codes(traces, scales)
    radii = [card["diameter_"+tag]/2 for _,tag,card in string_cards()]
    spans = []
    for i in VIEW:
        length = wires[i, 0]
        spans.append([length+AFTERLENGTH, radii[i], length/(length+AFTERLENGTH)])
    i, distance, mass = weight
    slots, _ = shell.setup()
    header = dict(count=len(codes), rate=3000, notes=notes, scales=scales.tolist(), spans=spans,
                  tuning=GOLD_OPEN if args.gold else OPEN, modes=len(body), room=RECITAL,
                  material="gold-14k-px0314" if args.gold else "wood",
                  audio={name: hashlib.sha256((args.output/name).read_bytes()).hexdigest()
                         for name in ("cello-prelude.mp3","cello-centre.flac")},
                  nut=slots[list(VIEW)].tolist(),
                  transfers=[b for b,_,_ in transfers(notes, strokes)],
                  bowDistance=BOW, scalePa=scale,
                  weight=dict(string=VIEW.index(i), distance=distance, mass=mass))
    if args.experimental_physics:
        header["matchedAir"] = True
    elif args.split_ribbon:
        # Archived BWV9 takes always included the rim linings.
        header["lined"] = False
    if args.shared_bow:
        header["sharedBowOffsetsM"] = bow_stations(wires).tolist()
        header["sharedBowRollM"] = bow_roll(wires).tolist()
    if fingering is not None:
        # Keep the written score identical across editions. The same
        # pitches may require entirely different strings and positions.
        header["notes"]=written
        header["playedStrings"]=[e.wire for e in fingering]
        header["fingering"]=[e.finger for e in fingering]
        header["player"]=hashlib.sha256((args.output/"cello-player.bin").read_bytes()).hexdigest()
    if args.recital:
        # One exact regime byte per native audio frame, before the
        # display decimator or float32 conversion in bowed_strings.
        edges = (args.output/"cello-edges.bin").read_bytes()
        if len(edges) != len(raw):
            raise ValueError("Incomplete ribbon edge history")
        header["edges"] = hashlib.sha256(edges).hexdigest()
        header["bearing"] = bearing_changes(edges)
        header["reading"] = "recital"
    meta = json.dumps(header, separators=(",", ":")).encode()
    with (args.output/"cello-prelude.bin").open("xb") as out:
        tag = b"BWV9" if args.split_ribbon else b"BWV8"
        out.write(tag+struct.pack("<I", len(meta))+meta)
        np.rint(bow[:-1]*100000).astype("<u2").tofile(out)
        codes.tofile(out)


def apply_hand(control, factors):
    """Replay one rehearsal, changing the pressure multiplier only at lift."""
    if factors.shape != (len(control),):
        raise ValueError("Hand rehearsal duration differs from the score")
    if not np.all((.75 <= factors) & (factors <= 1.25)):
        raise ValueError("Hand pressure multiplier outside the rehearsal range")
    if np.any((np.diff(factors) != 0) & control[:-1, :, 3].any(axis=1)):
        raise ValueError("Hand pressure multiplier changes within a stroke")
    control[:, :, 3] *= factors[:, None]


def run(args):
    performer=getattr(args,"performer",None)
    if performer and not args.recital:
        raise ValueError("The articulated player requires the recital score")
    grip_rehearsal = getattr(args, "grip_rehearsal", False)
    if grip_rehearsal and (not performer or args.hand is not None):
        raise ValueError("Grip rehearsal requires a performer and a fresh pressure plan")
    metal = yellow_gold() if args.gold else None
    wires = strings(metal)
    model = shell.modes(args.basis, wires, args.elements, metal,
                        lined=args.experimental_physics, matched=args.experimental_physics)
    bridge = model[0]
    notes, strokes, duration = score(args.bars, recital=args.recital)
    tuning=GOLD_OPEN if metal else OPEN
    written=notes
    fingering=None
    if performer:
        import cello_player
        notes,strokes,fingering=cello_player.reaches(written,strokes,wires,tuning)
    control, bow = gestures(notes, strokes, duration, wires, tuning, recital=args.recital)
    args.output.mkdir()
    def write_inputs(path):
        with path.open("xb") as f:
            rows = np.column_stack((bow, control.reshape(duration+1, 16)))
            for row in ([duration, len(bridge)], hair(), [AFTERLENGTH], wires, bridge, rows, ribbon(), fluid_loading(wires, metal)):
                np.asarray(row, dtype="<f8").tofile(f)
            if metal is not None:
                np.full(4, shielded_effusivity(metal), dtype="<f8").tofile(f)
            np.asarray(ribbon_modes(), dtype="<f8").tofile(f)
            if args.split_ribbon:
                np.asarray([2], dtype="<f8").tofile(f)

    # Rehearsal has no receiver. Its only output is a pressure choice
    # per stroke. Replay continuously from rest, including every release.
    weight = wolf_weight(strings())
    if metal:
        # Same volume as the brass accessory, assuming 8500 kg/m³ brass.
        weight = (*weight[:2], weight[2]*metal.density/8500.)
    draft = args.output / "gestures.f64"
    pressure = args.hand or args.output / "hand.f64"
    settings = list(map(str, weight))
    if performer:
        radii=np.array([card["diameter_"+tag]/2 for _,tag,card in string_cards()])
        performance=cello_player.play(performer,args.output,notes,strokes,fingering,
                                      wires,radii,transfers(notes,strokes),control,bow,
                                      fingertip_losses(wires,tuning),tuning=tuning)
        settings.extend(["--fingers",args.output/"returns.f64"])
        print("Prepared both hands,",len(strokes),"bows")
    if args.shared_bow:
        settings.extend(["--shared-bow", *map(str, bow_stations(wires)),
                         "--roll", *map(str, bow_roll(wires))])
    write_inputs(draft)
    if args.hand is None:
        rehearsal = ["--rehearse"]
        if grip_rehearsal:
            # Rehearse with the pressures that the hand can supply. Muscle
            # activation and the limit on index torque make this nonlinear.
            loads = args.output / "grip-loads.f64"
            trial = control.copy()
            with loads.open("xb") as stream:
                for effort in (1.125, .875, 1.25, .75):
                    trial[:, :, 3] = performance.target * effort
                    performance.press(performer, args.output, trial, f"trial-{effort}")
                    np.asarray([effort], dtype="<f8").tofile(stream)
                    trial[:, :, 3].astype("<f8").tofile(stream)
            rehearsal = ["--rehearse-recovery", loads]
        subprocess.run([args.solver, draft, pressure, *settings, *rehearsal],
                       check=True, timeout=1100)
    factors=np.frombuffer(pressure.read_bytes(), "<f8")
    apply_hand(control,factors)
    if performer:
        performance.finish(performer,args.output,control,factors)
        del performance
        print("Replayed the grip and packed joint histories")
    path = args.output / "controls.f64"
    write_inputs(path)
    probes = args.output / "probes.f32"
    if args.shared_bow or args.recital:
        settings.extend(["--contact-loads", args.output/"contacts.f32"])
    if args.recital:
        settings.extend(["--edge-states", args.output/"cello-edges.bin"])
    subprocess.run([args.solver, path, probes, *settings], check=True, timeout=900)
    print(len(bridge), "modes,", len(notes), "events,", duration, "ms")
    export(args, notes, strokes, bow, wires, weight, model, written=written, fingering=fingering)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--gold", action="store_true")
    parser.add_argument("--recital", action="store_true",
                        help="Play the three accelerating turns and cadential breaths")
    parser.add_argument("--hand", type=Path,
                        help="Reuse hand.f64 from the same score instead of rehearsing again")
    parser.add_argument("--performer", type=Path,
                        help="Path to a compiled tools/cello_performer.rs for --recital")
    parser.add_argument("--grip-rehearsal", action="store_true",
                        help="Solve each trial grip and favour recovery from repeated slips")
    physics = parser.add_mutually_exclusive_group()
    physics.add_argument("--experimental-physics", action="store_true",
                         help="Test independent ribbon loads, linings and shared fluid inertia")
    physics.add_argument("--shared-bow", action="store_true",
                         help="Roll one bending and stretching hair ribbon across the strings")
    parser.add_argument("--split-ribbon", action="store_true",
                        help="Let either edge lift independently, including with --shared-bow")
    parser.add_argument("--bars", type=int, default=91, choices=range(1, 92))
    args = parser.parse_args()
    args.split_ribbon |= args.experimental_physics
    run(args)
