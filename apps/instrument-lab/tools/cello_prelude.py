"""Offline player and receiver for BWV 1010. See data/instruments/phrases/bwv1010.md."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import struct

import numpy as np
from scipy import signal
from scipy.io import wavfile
from cello_receiver import LAB, RATE, C, RHO
import cello_shell as shell
from elastic_alloy import axial_load, fibre_section, served_twist
from enclosed_fluid import cylinder_impedance
from modal_response import cube_directions, oriented_images, specular_receivers
from occupied_room import WORCESTER, port_response
from room_boundary import diffuse_wall, paths
from cello_alloy import composed_gold as yellow_gold, shielded_effusivity

DATA = LAB.parents[1] / "data"
OPEN = (36, 43, 50, 57)
# A full-length solid Au585 A3 would exceed the wire tensile strength.
# Tune it to E3 and finger every A-string note five semitones farther up.
GOLD_OPEN = (36, 43, 50, 52)
BOW = .086  # m from the bridge: six cellists in Bach, .15 to .20 of the sounding string (Chudy 2016, table 8.1)
STEEL = 7850., 200e9, 1.29  # string cores: kg/m³, Pa, and bending over twist stiffness of a round rod
AFTERLENGTH = .116  # m, open-D3.material-strings supported minus speaking spans
VIEW = (2, 1, 0, 3)  # C G D A to scene's D G C A order and vice versa


def string_cards():
    for midi, tag in zip(OPEN, ("ks510_c2", "dominant", "ks510_d3", "ks510_a3")):
        glob = "cello-g-*/properties.tsv" if tag == "dominant" else "cello-ks510-*/properties.tsv"
        path, = (DATA / "matdb/seed-v1").glob(glob)
        card = {r[3]: float(r[4]) for r in (line.split("\t") for line in
                path.read_text().splitlines()) if r[0] == "scalar"}
        yield midi, tag, card


def fluid_loading(wires, metal=None):
    omega = np.arange(1,512)*2*np.pi*RATE/1024
    table = np.zeros((4,512),dtype='<c16')
    radii = gauges(metal)
    for i, (_,tag,_) in enumerate(string_cards()):
        # The synthetic G uses the whole-string measured Q, including air.
        if tag != "dominant" or metal is not None:
            table[i,1:] = cylinder_impedance(radii[i],omega,shell.RHO,shell.AIR_VISCOSITY)/(2*wires[i,2])
    return table.view('<f8')


def drawn_strings(metal):
    """Four strings of one metal, and their outside radii in m.

    Each copies the string it replaces: the same pull, the same pitch (E for
    A) and the same bending stiffness, so the bridge, the bow and the fingers
    meet what they are used to. The core that bends like the real string is
    too light in every case, and one close layer of wire makes up the mass.
    The turns are given the friction measured on the string they replace. The
    synthetic G has no measured windings and borrows the C's, and every
    twist decays like the measured D.
    """
    real = strings()
    rows, radii = [], []
    for row, note, loss in zip(real, GOLD_OPEN, real[[0, 0, 2, 3]], strict=True):
        length, load, _, rigidity = row[:4]
        core = (4*rigidity/(np.pi*metal.young))**.25
        string, outside = metal.wrapped_rod(length, load, load/(np.pi*core**2), 440*2**((note-69)/12), BOW,
                                            friction=loss[4], bending_loss=loss[5], twist_quality=real[2, 9])
        rows.append(string)
        radii.append(outside/2)
    return np.array(rows), radii


def gauges(metal=None):
    """Outside radius of each string in m."""
    if metal is not None:
        return drawn_strings(metal)[1]
    return [card["diameter_"+tag]/2 for _, tag, card in string_cards()]


def strings(metal=None, *, mounted=False):
    """One row per string: length, tension, mass per length, bending stiffness,
    friction in stretching and in bending, bow's distance, and the twist.

    The cards' own losses are those of a string alone on a granite bench.
    `mounted` takes what the same strings lose on a played wooden cello, where
    the nut, the notch and the winding rubbing there have their part. Nobody
    has measured that on gold, so a metal set copies the bench strings.
    """
    if metal is not None:
        return drawn_strings(metal)[0]
    wires = []
    if mounted:
        table = np.loadtxt(DATA/"instruments/descriptions/cello/mounted-string-loss.tsv", skiprows=3)
        played = {int(row[0]): row[1:3] for row in table}
    slots, bridge = shell.setup()
    spans = np.linalg.norm(slots-bridge,axis=1)
    for midi, tag, card in string_cards():
        g = tag == "dominant"
        length = spans[len(wires)]
        density = card["linear_density_" + tag]
        bending = card["bending_stiffness_" + tag]
        # Tune before playing, including first-order bending stiffness.
        hz = 440 * 2**((midi-69)/12)
        tension = axial_load(length, density, bending, 2*length*hz)
        eta = card[("loss_factor_tension_" if g else "loss_friction_") + tag]
        eta_b = card[("loss_factor_bending_" if g else "loss_bending_") + tag]
        if mounted:
            eta, eta_b = played[midi]
        twist = [0., 0., 0.]
        if midi == 50:
            table = DATA.parent / "crates/fs-couple/examples/material_strings/measured-torsion.tsv"
            row, = [s.split("\t") for s in table.read_text().splitlines()
                    if s.startswith("mansour-2016-kaplan-cello-d3-open\t")]
            assert np.isclose(float(row[3]), length)
            twist = list(map(float, row[4:7]))
        wires.append([length, tension, density, bending, eta, eta_b, BOW, *twist])
    # Only the D's twist was measured. A steel core sized by its bending and
    # a close winding foretell it to 2%, so the same law gives the C and A.
    # Surface impedance I*c/r² with polar inertia I = mu*r²/2. Don't
    # transfer steel properties to the synthetic G.
    for i in (0, 3):
        length, _, density, bending = wires[i][:4]
        core = STEEL[0]*np.sqrt(4*np.pi*bending/STEEL[1])
        speed = np.sqrt(served_twist(bending/STEEL[2], core, density-core)/(.5*density*gauges()[i]**2))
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


# The hair is stretched between two points of the stick, and the stick
# follows the hand. All of the hand's force has to reach the string. An
# 80 g bow without its hair, and its inertia about the middle of the hair.
STICK = (.0738, .0038)
# Resistance of the fingers to the stick, N s/m and N m s/rad. An assumption,
# checked on the model alone: at 0 the bow bounces at 12 to 14 Hz, from
# 5 to 40 N s/m it lies still and 98.6 to 99.8 % of the force arrives.
HOLD = (10., .4)


def ribbon_modes():
    """Transverse bundle and axial skin. Mansour et al. Part 2, Table I."""
    card = hair_card()
    mass = card["cello_bow_hair_ribbon_mass"]
    _, inertia = fibre_section(mass, card["density"], card["cello_bow_hair_length_frog_to_tip"],
                               card["cello_bow_hair_count_estimate"])
    return [mass, 70., card["young_modulus_dynamic"]*inertia, 20., 64, 10.]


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

# Where the recording's bow turns, in sixteenths of the bar. A bar without a
# zero begins inside the bow before it. Read from the sign of the string's
# wave: the phase of partial j+k less those of j and k moves by half a turn
# when the bow turns, and each note was compared with every note of its pitch
# in the running figure, which turns every two eighths unless listed here.
BOWING = {49: [0, 10], 50: [5], 51: [6], 56: [0], 57: [0], 58: [0, 8], 59: [0, 5], 60: [0, 8], 61: [0, 3, 8],
          63: [0, 6, 8, 12], 64: [0, 4, 8, 14], 65: [0, 6, 10, 12], 69: [0, 6, 8, 12],
          70: [0, 2, 4, 6, 10, 12, 14], 71: [0, 10], 72: [2, 10], 73: [2, 10], 74: [2, 10], 75: [2, 8, 14],
          76: [0, 6, 8, 12], 77: [0, 4, 8, 12], 78: [0, 4, 8, 12], 79: [0, 4, 8, 12], 80: [0, 5], 81: [0, 4, 8],
          88: [0, 8], 89: [0, 10], 90: [0, 5, 9, 13]}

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
# edition intact. Keys are measure, sixteenth offset and the printed pitch.
READINGS = {(29,0,36):46, (32,10,48):44, (32,12,53):48, (32,14,44):41,
            (35,2,56):58, (35,4,53):56, (35,6,48):52, (59,0,44):45}

# How long the bow stays on the lower pair of a chord before it crosses to the
# upper notes, in ms, read from the same performance: the two moments where
# the partials of the upper note rise and those of the lower one fall.
ROLLS = {(59,0):990, (60,0):700, (60,8):380, (61,0):480, (80,0):840, (91,0):1200}
# The low B flat under the last trill is struck and left. The trill goes on alone.
STRUCK = {(81,8,46):680}


# How the performer turns the three trills (see bwv1010.md): milliseconds on each note,
# to the held principal, beginning on the upper neighbour (1) or on the principal (0).
# Read from which of the two notes sounds, in seven or eight partials at once. A computed
# trill with known fingers was read beside it: a stop is heard 5 to 20 ms after the finger
# lands, the note below it about 40 after it lifts, and that much was taken off.
# Hand instructions only, never samples of the recording.
TURNS = {
    (61, 8): (1, [263, 270, 170, 190, 126, 146, 94, 130, 78, 110, 78,
                  110, 66, 114, 66, 110, 66, 106, 64, 104, 68, 905]),
    (81, 8): (1, [463, 140, 166, 94, 86, 94, 70, 98, 66, 66, 64, 741]),
    (90, 0): (0, [176, 161, 159, 97, 123, 64, 96, 65, 103, 65, 75, 65, 92, 64, 660]),
}


# First statement, answer, changed harmony, answer. Durations in ms
# between those eight attacks. These and the markings below are performance
# choices, independent of material.
OPENING = (
    [1140,600,385,390,270,340,335,615],
    [510,410,290,340,275,350,265,600],
    [615,430,340,370,250,350,270,380],
    [510,380,335,370,255,320,260,440],
)

# The running figure, two eighths to a bow, as Ma plays it. For each of its
# eight notes: hair speed against the phrase, the share of it the note starts
# with, where in the note the draw is fastest, the share left at the end, and the
# length of the first pull in string periods, longest on a thick string. In soft
# bars (second row) the pull takes a period more. The first four numbers follow
# the recording's loudness inside each note, the median over 24 bars: every
# eighth grows by about 5 dB from its first quarter to .8 or .9 of its length,
# most of all the second of a bow, up to the turn.
FIGURE = np.array([
    [(1.39, 0.36, 0.82, 1.00, 11.), (1.05, 0.43, 0.97, 1.00, 13.), (1.14, 0.75, 0.97, 0.92, 10.), (1.70, 0.48, 0.86, 0.50, 10.),
     (1.15, 0.91, 0.97, 0.98, 10.), (2.18, 0.32, 0.97, 0.92, 10.), (1.40, 0.51, 0.97, 0.92, 10.), (1.09, 0.50, 0.88, 0.50, 10.)],
    [(1.39, 0.36, 0.82, 1.00, 11.), (1.05, 0.43, 0.97, 1.00, 14.), (1.14, 0.75, 0.97, 0.92, 11.), (1.70, 0.48, 0.86, 0.50, 11.),
     (1.15, 0.91, 0.97, 0.98, 11.), (2.18, 0.32, 0.97, 0.92, 11.), (1.40, 0.51, 0.97, 0.92, 11.), (1.09, 0.50, 0.88, 0.50, 11.)]])
EIGHTH = 1.12             # the draw of those eight notes together, rms, for a note that has an accent of its own
FIRST = (.76, .14, .68, .35, 12.)
# Bow force over hair acceleration for which a string starts with one slip
# in every period, F beta / (Z T a). Guettler's wedge, mapped with this
# hair and rosin on all four strings (12 to 21 everywhere).
CATCH = 14.
LIGHTEST = .5             # of that, where practice begins: the start that speaks nearest to it is kept
# That wedge is for a string at rest. A string that is already sounding when the
# bow turns takes up the new direction soonest from a short pull under little
# more than its steady weight. Of 26 turns tried on two notes of each string,
# pulls of 35 to 50 ms at 1 to 1.3 times the steady weight gave the first three
# partials back in 50 to 60 ms, against 100 for a pull of 120.
TURN, KEPT, HARDEST = 45., 1.2, 9.       # ms, share of the steady weight, m/s²
RELEASED = 40.            # ms
LANDED = 80.              # ms in which hair that comes from another string has two thirds of its speed
# Steady bow force F beta / (Z v) in a whisper and at full voice. More
# weight sharpens the corner that travels along the string.
WEIGHT = (1.05, 1.48)
LEAST = .94
# Hair stretched between two points fixed in space carries part of the
# hand's force itself. This share reaches the string, read from the solve.
FIXED_HAIR = .78
# The wound C and G keep a rounder corner under a lighter arm.
LEAN = (.88, .95, 1., 1.)

# Like PHRASING, in half notes/minute and m/s. Bring out the long
# lines over the repeated figures. Gather pace between the rolled
# chords and pull well back before the return of the opening.
RECITAL_PHRASING = np.array([
    (1, 37), (3, 41), (5, 41), (6, 41), (7, 42), (8, 40), (9, 40), (10, 39),
    (11, 37), (13, 44), (14, 40), (15, 39), (17, 44), (18, 40), (20, 41),
    (21, 42), (23, 43), (24, 41), (25, 40), (27, 41), (28, 43), (29, 44),
    (30, 42), (31, 38), (32, 40), (34, 40), (36, 43), (37, 42), (38, 37),
    (39, 37), (39.7, 44), (41, 44), (43, 43), (44, 38), (45, 41), (47, 42),
    (48, 37), (49, 30), (50, 44), (51, 43), (52, 39), (53, 43), (54, 43),
    (55, 41), (56, 43), (57, 48), (58, 46), (59, 39), (60, 38), (61, 39),
    (62, 29), (63, 37), (64, 38), (66, 40), (68, 40), (69, 39), (70, 37),
    (71, 49), (73, 50), (75, 48), (76, 39), (77, 46), (79, 46), (80, 37),
    (81, 38), (82, 38), (83, 43), (84, 45), (85, 45), (86, 42), (87, 40),
    (88, 39), (89, 42), (90, 35), (91, 29), (92, 29),
]).T


# How loud each phrase is played, read with a level meter from the same
# performance and written as a player would mark a part: decibels against
# mezzo forte, with a hairpin between one mark and the next. A mark moves the
# hair, one decibel of it for each decibel written, and the weight follows the
# hair. How loud the instrument then is comes out of the solve.
MEZZO_FORTE = .17
DYNAMICS = np.array([
    (1, 0), (1.7, 1), (2, -1), (2.9, -1), (3.1, 2), (3.9, 2), (4.1, 0), (4.9, 0), (5.1, 1), (5.9, 1),
    (6.1, -3), (6.8, -1), (7.5, -1), (8.1, -4), (9.3, -5), (9.7, 1), (10.3, 0), (11, 3), (11.9, 2),
    (12.1, 0), (13.9, 0), (14.1, 2), (14.9, 1), (15.1, -1), (16.3, -2), (16.7, 1), (17.1, 2), (18.3, 3),
    (18.9, 1), (19.1, -4), (20.3, -3), (20.8, -1), (22, 0), (23.3, 0), (23.7, 3), (24.4, 3), (25.2, -1),
    (25.7, 1), (27, 3), (28.7, 4), (29.3, 2), (30.3, 3), (31.6, 1), (32.4, 0), (33.6, -1), (34.8, -4),
    (35.9, -5), (36.4, -3), (37.2, -2), (37.7, 0), (38.2, -2), (38.7, -7), (39, -11), (39.4, -11),
    (39.7, -5), (40.2, -3), (40.7, 2), (41.2, 1), (41.6, 5), (42.4, 4), (43.2, 0), (44.2, 1),
    (44.7, -1), (44.79, -1), (44.83, -5), (44.98, -5), (45.02, -1), (46.8, -1), (48.4, -3), (48.95, -3),
    (49, -5), (49.4, -5), (49.55, -12), (49.65, -15), (49.79, -15), (49.84, -14), (49.88, -12), (50.4, -11),
    (50.8, -7), (51.1, -10), (51.65, -10), (51.85, -13), (51.95, -15), (52.02, -12), (52.2, -11),
    (52.7, -4), (52.86, -4), (53, -7), (53.16, -7), (53.2, -4), (53.3, -2), (54.4, 0), (56.22, 1),
    (56.27, -6), (56.47, -6.5), (56.53, -9), (56.6, -11), (57.05, -11), (57.2, -8), (57.9, -6),
    (58.3, -4), (59.2, -4), (59.25, -6), (59.53, -6), (59.57, -14), (59.61, -13), (59.65, -9),
    (59.69, -7), (59.72, -4), (59.98, -4), (60.01, -1), (60.12, -1), (60.2, -4), (60.28, -7),
    (60.36, -7), (60.45, -3), (61.26, -3), (61.33, -6), (61.38, -9), (61.48, -8), (61.57, -13),
    (61.64, -14), (61.95, -14), (62.02, -15), (62.36, -15), (62.4, -12), (62.5, -10), (62.62, -7),
    (62.72, -7), (62.8, -9), (62.84, -9), (62.87, -13), (62.97, -13), (63.02, -10.5), (63.3, -11),
    (63.62, -13), (63.76, -15), (63.97, -15), (64.03, -11), (64.2, -8), (64.8, -4), (65.8, -1),
    (66.3, -2), (67.2, 0), (67.79, .5), (67.83, -4), (67.98, -4), (68.02, -1.5), (68.22, -1.5),
    (68.27, 1.5), (68.6, 2), (69.2, -1), (70.7, -1), (71.3, 2), (72.2, 2), (73.7, 0), (74.7, 2),
    (75.7, 2), (76.7, 0), (77.6, 2), (78.2, 0), (78.8, 4), (79.7, 1), (80.7, 0), (81.6, 1), (82.4, 1),
    (83, 3), (85.7, 3), (86.8, 4), (87.8, 4), (88.2, -1), (89.2, -1), (90, 1), (90.8, 3), (91, 0),
    (91.4, 0), (92, 1),
]).T
# A player gets louder by going nearer to the bridge as well as by drawing
# faster. For three violinists the step from mezzo forte to forte is 2.1 dB of
# speed and 2.6 of nearness, the one down to pianissimo 4.1 and 2.9: two bow
# lengths of Schoonderwaldt's measurements (2009, figure 2.14), read at the
# length of a bow in this piece. Nearness then takes this share of a mark,
# between the reach of the loudest chord and the end of the fingerboard.
NEARER, LANES = .47, (.050, .105)
# "Closer to the bridge when playing in higher positions" (Chudy 2016, 3.3.2).
# Near a fifth of the sounding string a light bow lets it slip twice in a
# period: in a solve of the whole piece, 54 % of the time between .20 and .21
# with the hair under .16 m/s, and 4 to 6 % between .15 and .19. So the hand
# stays inside. Six cellists in Bach averaged .15 to .20.
FARTHEST, SPAN, ARRIVED = .18, .69, 250  # share, m of open string, ms before and after a note
# The louder and the longer a note, the nearer its limit. Three violinists on
# their lowest string, in bows of .2, 2 and 4 s at pianissimo, mezzo forte and
# forte: the hair's share of the sounding string, and how loud each was against
# its mezzo forte by speed and nearness together (Schoonderwaldt 2009, figure
# 2.14, bar heights of the drawing).
LASTING = .2, 2., 4.                                                   # s
LOUDER = (-4.8, 0., 3.9), (-8., 0., 2.4), (-7., 0., 2.9)               # dB
SHARES = (.202, .178, .157), (.212, .137, .110), (.195, .112, .082)
# In a crescendo the bow comes nearer as well as faster, and goes back when the
# note dies (Schoonderwaldt 2009, figures 2.18 and 2.19, whole and half notes).
# The arm needs half a second to change its lane, so only a note that lasts
# longer than there and back is shaped so. In shorter ones the draw does it all.
SHAPED = 1000             # ms
# The hair can be drawn between these two places, m from the tip. The piece
# opens on a down-bow, frog to tip, a little nearer the frog than the middle.
HAIR, OPENS = (.04, .575), .345
RETAKE = 60.               # what lifting the bow back costs the plan, dB² s: in 70 bars of the figure the recording never does
LONG, RESERVE = 1150, .10  # the hair stiffens near either end: a stroke this long, ms, ends this far from it


# When each written position begins in the recital. Read from the reference
# performance, times only: its rubato is the player's tempo plan.
CLOCK = DATA / "instruments/phrases/bwv1010-prelude-clock.tsv"
BREATHS = {61: 610}              # ms of silence after the last note of the bar


def clock():
    """Milliseconds from the start of the take, by bar and sixteenth."""
    rows = (line.split("\t") for line in CLOCK.read_text().splitlines() if not line.startswith("#"))
    return {int(bar): {int(pos): int(t) for pos, t in (x.split(":") for x in begins.split())}
            for bar, begins in rows}


# The last chord. In the recording the bow draws the bass pair for 1.2 s,
# swells into the crossing, sinks at once on the upper pair, swells again and
# leaves the string 2.8 s into the bar. The two stopped notes fall steadily for
# another 1.9 s and then drop by 15 dB in .4 s, where the hand lets go.
# Times in ms from the start of the bar. Leave the hall time to fall silent.
LIFT, HELD = 2800, 1900
# The second swell cannot come from the hair's speed alone: a faster bow at one
# place gets louder and stays smooth. The player draws towards the bridge
# instead, slower and with more weight, which brings out the upper partials.
# How far is the player's choice: the recording does not show the bow.
CLOSING = (200, 260, 1000, 1200, 1300, 1450, 1600, 1750, 1900, 2050, 2200, 2350, 2560, 2760, 2800), \
          (1.6, 1.15, 1.15, 1.29, 1.22, 1., .79, .79, .88, 1.01, 1.19, 1.46, 1.72, 1.77, 1.77)
NEARING = (200, 1100, 1400, 2500), (0., -.032, -.036, -.038)   # m along the strings
LEANING = (1600, 2500), (1., 1.4)     # weight, times what speed and place ask for
AFTER = 1450, 2600                    # ms from the last bar line to the end, exercise and recital


def score(bars=91, *, recital=False):
    lines = (DATA / "instruments/phrases/bwv1010-prelude.tsv").read_text().splitlines()
    notes = []
    strokes = []
    t = 80.
    phrasing = RECITAL_PHRASING if recital else PHRASING
    begins = clock() if recital else {}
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
                beats = np.repeat(OPENING[bar-1], 2)/2
            elif bar == 48:
                # Keep the run moving until the last D. Broaden into
                # low G and let it speak before the fermata.
                beats = np.repeat([375, 320, 315, 320, 310, 325, 575, 1180], 2)/2
            elif len(events.split()) == 8 and bar not in SLURS:
                # Place the apex of the line, let the middle notes
                # run and leave time to come back to the bass.
                timing = ([1.,1.10,.97,.92,.96,.94,.89,1.22] if bar < 40 or bar >= 82
                          else [1.,.88,.91,1.01,1.10,.91,1.06,1.13])
                shaped = beats*np.repeat(timing, 2)
                beats = shaped*(beats.sum()/shaped.sum())
            if bar == 49:
                # Spend more time on the decaying C sharp, still
                # leaving a separate breath before the slurred pickup.
                beats[:6] = 455
                beats[6:10] = 335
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
        if recital:
            known = begins[bar]
            last = max(known)
            t = begins[bar+1][0] if bar+1 in begins else known[last]+grid[16]-grid[last]
            grid = np.rint(np.interp(range(17), [*known, 16], [*known.values(), t-BREATHS.get(bar, 0)])).astype(int).tolist()
        chords = {}
        for part in events.split():
            pos, length, pitch = map(int, part.split(":"))
            pitch = READINGS.get((bar,pos,pitch),pitch)
            chords.setdefault(pos, []).append((pitch, length))
        # Across the recurring eight-note figures the recording turns its
        # bow after every second note: the wave of a bowed string stands on
        # its head when the bow turns, and 1,651 of 1,665 clear pairs of
        # equal notes say so. The exercise carries the treble descent in
        # groups of three, two and two and retakes for any crossing over an
        # intervening string. Keep written slurs intact.
        grouped = (bar not in SLURS and sorted(chords) == list(range(0,16,2))
                   and all(len(c) == 1 and c[0][1] == 2 for c in chords.values()))
        for pos, chord in sorted(chords.items()):
            if (pos in (BOWING if recital else SLURS).get(bar, chords if not grouped else (0,4,8,12) if recital else (0,2,8,12))
                    or recital and bar in (61, 81) and pos == 14):
                strokes.append(grid[pos])
            below = 4
            for rank, (pitch, length) in enumerate(sorted(chord, reverse=True)):
                wire = max(i for i in range(below) if OPEN[i] <= pitch)
                # In the fast turns keep the bow on D for the whole
                # group, using fourth position to reach A and B flat.
                if bar == 57 or (bar == 77 and pos < 8):
                    wire = 2
                if grouped and not recital and strokes[-1] != grid[pos] and abs(wire-notes[-1][2]) > 1:
                    strokes.append(grid[pos])
                below = wire
                # Roll from the bass pair to the treble pair. Let go of
                # the lower strings with the bow, leave them free to ring.
                bass = rank >= len(chord)-2
                roll = 210 if bar == 91 else 320 if len(chord) == 4 else 125 if len(chord) == 3 else 0
                if recital:
                    roll = ROLLS.get((bar,pos),roll)
                start = grid[pos] + (0 if bass else roll)
                if bar == 91:
                    # Fermata. Sustain the upper pair through the third beat.
                    length = 12
                end = grid[pos+length] if rank < 2 else grid[pos]+roll
                if recital and bar == 91 and rank < 2:
                    end = grid[pos]+LIFT
                if recital:
                    end = min(end, start+STRUCK.get((bar,pos,pitch),end-start))
                trill = bar in (61, 81) and pos == 8 and length == 6
                upper = 0
                if recital and (trill or bar == 90 and pos == 0):
                    upper, fingers = TURNS[bar, pos]
                    turned = np.cumsum(fingers)*(end-start)/sum(fingers)
                    edges = [start, *np.rint(start+turned).astype(int).tolist()]
                elif trill:
                    edges = np.rint(np.linspace(start, end, 10)).astype(int).tolist()
                else:
                    edges = [start, end]
                for i, (a, b) in enumerate(zip(edges, edges[1:])):
                    notes.append([a, b, wire, pitch+(i+upper)%2, bar])
    return sorted(notes), strokes, round(t+AFTER[recital])


def transfers(notes, strokes):
    """Single bow stroke, two strings: room to rock across both, or to pass over those between."""
    result = []
    for j, (a,b,i,_,bar) in enumerate(notes[:-1]):
        start,end,k,_,_ = notes[j+1]
        if start != b or b in strokes or k == i or min(b-a,end-b) < 80:
            continue
        # Exclude chords and their rolls. The gap test above already
        # excludes the fermata. The pickup in that same bar is one slur.
        if (bar == 91 or (j and notes[j-1][1] > a)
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


def landing(notes, start):
    """Time to lay the hair on the string before a pull: two periods.

    None where the bow turns on a string it is still drawing.
    """
    if {i for a, _, i, *_ in notes if a == start} <= {i for _, b, i, *_ in notes if b == start}:
        return 0
    pitch = min(m for a, _, _, m, _ in notes if a == start)
    return int(np.clip(2000/(440*2**((pitch-69)/12)), 10, 24))


# Inside one bow the hair rolls from a string onto its neighbour. Under 1 to 2 N
# the two strings and the hair give 1 to 3 mm each, so both bear while the bow
# turns through 9 to 20 degrees: 90 to 210 ms of an arm that rocks once in two
# eighths. A string at rest cannot follow hair that comes at full speed. It is
# torn loose several times in each period and scratches for a tenth of a second.
# So the arm eases as the weight goes over and then draws again. At six crossings
# in seven that is enough. Where practice finds that the string still scrapes
# (CROSSINGS), more weight would only turn the scrape into a blow. What holds a
# string to the hair is weight over speed. There the arm slows down before the
# weight has gone over, not after, waits until the new string has made its first
# few periods, and draws again. The hand eases with it, by the root of the speed:
# at a third of the speed a full weight would press the string flat. In quick
# notes there is less time, and an arm slows no harder than in long ones, so
# there it slows less.
ROLL, AGAIN = 110, 120                # ms, ms to the full draw
EASED = .70                           # share of the speed at the turn
CAREFUL, SLOW = .35, (10, 30)         # share of the speed, ms before and after the turn


def turning(notes, start):
    """Whether the bow turns here on a string that it is still drawing."""
    return start > min(n[0] for n in notes) and landing(notes, start) == 0


def rolled(notes, b):
    """Half the time, ms, in which the weight goes over to the string that begins at b. Quick notes roll quicker."""
    before = b-max(a for a, e, *_ in notes if e == b)
    after = min(e for a, e, *_ in notes if a == b)-b
    return int(min(ROLL/2, .22*min(before, after)))


def rolling(notes, start):
    """How long before its turn the bow has rolled halfway to another string, or None on one string."""
    new = {i for a, _, i, *_ in notes if a == start}
    old = {i for _, b, i, *_ in notes if b == start}
    if len(new) != 1 or len(old) != 1 or new == old:
        return None
    before = start-max(a for a, b, *_ in notes if b == start)
    after = max(b for a, b, *_ in notes if a == start)-start
    # Violinists lead by about 15 degrees of the cycle of two bows
    # (Schoonderwaldt and Altenmüller 2014). Cellists were not measured.
    return int(np.clip((before+after)/24, 12, 30))


def arriving(notes, start):
    """Milliseconds of a new draw in which its weight still grows: two periods of its string."""
    pitch = min(m for a, _, _, m, _ in notes if a == start)
    return int(np.clip(2000/(440*2**((pitch-69)/12)), 6, 30))


def seated(notes, start, slurred=()):
    """Milliseconds before a draw in which its hair is already on the string."""
    if start in slurred:
        return rolled(notes, start)
    lead = rolling(notes, start)
    return SEATED if lead is None else max(SEATED, lead+SHARE//2+1)


def starts(notes, strokes, duration, slurred=()):
    """One while the player catches the string, zero once it is speaking.

    Practice varies the weight of each start on its own, and leaves the
    phrasing of the rest of the stroke to the written gesture. What it adds
    goes when the hair is up to speed, over eight periods of the string:
    let go at once, it takes the corner that has just formed along with it.
    """
    window = np.zeros(duration+1)
    for start in strokes:
        pitch = min(m for a, _, _, m, _ in notes if a == start)
        period = 1000 / (440*2**((pitch-69)/12))
        lay = max(0, start-seated(notes, start, slurred))
        letting = max(8*period, RELEASED)
        last = start+LANDED+letting
        u = np.arange(lay, min(duration+1, int(last)))
        # A hand needs the time in which the hair is seated to change its weight.
        fade = np.minimum((u-lay)/SEATED, np.clip((last-u)/letting, 0., 1.)).clip(0., 1.)
        window[u] = np.maximum(window[u], .5-.5*np.cos(np.pi*fade))
    return window


def fingertip_losses(wires, tuning):
    # Keep the same empirical finger-side loss proxy for the same hand.
    # Au585 has zero tension loss in the wire, not a lossless fingertip.
    return strings()[:,4] if tuning == GOLD_OPEN else wires[:,4]


# A cellist knows the notes that boom and those that hide, and spends less
# or more bow on them. The right hand takes up as much of the foretold
# difference as proved true in a solved take of bars 1 to 26: .83 of it (.76 to
# .92 when the 30 stops are drawn again). FURTHEST is the most it changes the
# speed either way.
EVENING, FURTHEST = .83, 1.7
REACHED = 2.              # and at most this much for the accent of one note of the running figure


def resistance(tones, wires, tuning, radii):
    """Force with which each string, open and left alone, answers its notch, per m/s of the notch, at the given Hz.

    A stiff line fixed at its other end. Its partials are pits: there the
    notch has to feed the string before it can move, [string, tone]. A radius
    of 0 marks a string whose measured loss already holds the air's.
    """
    length, tension, density, bending, friction, bent = (c[:, None] for c in wires[:, :6].T)
    first = 440*2**((np.asarray(tuning, float)[:, None]-69)/12)
    stiff = np.pi**2*bending/(tension*length**2)
    partial = tones/first
    loss = np.pi*tones*(friction+bent*stiff*partial**2)/(1+stiff*partial**2)
    for row, r, m in zip(loss, radii, density[:, 0]):
        if r:
            row += np.real(cylinder_impedance(r, 2*np.pi*tones, shell.RHO, shell.AIR_VISCOSITY))/(2*m)
    return np.sqrt(tension*density)/np.tanh(1j*np.pi*partial*np.sqrt((1+stiff)/(1+stiff*partial**2))+loss/(2*first))


def voicing(responses, wires, body, radii, tuning=OPEN, stops=32, *, place=BOW, rate=RATE):
    """Level (dB, A-weighted) of one even bow stroke at each stop of each string.

    responses holds, for each ear, the pressure per unit force on each notch.
    The bowed string is an ideal one that lets go once a period, at one hair
    speed and one contact point, `place` metres from the bridge. Its notch moves the others, and they push
    back: a note whose partials an open string shares loses them to it.
    """
    size = 1 << 18
    ears = [np.fft.rfft(np.asarray(r[:8], float), size, axis=1) for r in responses]
    omega, damping, shapes = body[:, 0], body[:, 1], body[:, 2:10]
    pairs = (shapes[:, :, None]*shapes[:, None]).reshape(-1, 64)
    hz = np.fft.rfftfreq(size, 1/rate)
    square = hz**2
    ear = (12194**2*square**2/((square+20.6**2)*np.sqrt((square+107.7**2)*(square+737.9**2))
                               * (square+12194**2)))**2
    level = np.empty((4, stops))
    for i, (length, tension, density) in enumerate(wires[:, :3]):
        for k in range(stops):
            open_hz = 440*2**((tuning[i]-69)/12)*2**(k/12)
            # High on an E string only the fundamental lies below 6 kHz.
            tones = open_hz*np.arange(1, max(2, int(6000/open_hz)))
            force = np.sqrt(tension*density)/(place/length*2**(k/12))/(tones/open_hz)
            # No finger lands on the same hundredth of a semitone twice, and it rocks. An open string stays where it is.
            bends = np.linspace(.99, 1.01, 9) if k else np.ones(1)
            asked = (tones[:, None]*bends).ravel()
            w = 2*np.pi*asked[:, None]
            moves = ((1j*w/(omega**2-w**2+1j*w*damping))@pairs).reshape(-1, 8, 8)
            back = resistance(asked, wires, tuning, radii)
            back[i] = np.sqrt(tension*density)
            notches = np.linalg.solve(np.eye(8)+np.concatenate((back, back)).T[:, :, None]*moves, np.eye(8)[:, [i]])[:, :, 0]
            heard = sum(abs(sum((np.interp(asked, hz, a.real)+1j*np.interp(asked, hz, a.imag))*notches[:, q]
                                for q, a in enumerate(at)))**2 for at in ears)/len(ears)
            level[i, k] = 10*np.log10((force**2*heard.reshape(len(tones), -1).mean(axis=1)*np.interp(tones, hz, ear)).sum())
    return level


def even_bow(notes, duration, level, tuning=OPEN):
    """Factor on the hair speed through the piece that takes up part of the unevenness.

    The slope from a full bass to a lighter top belongs to the instrument.
    Only what stands out from it is evened.
    """
    pitches = np.asarray(tuning, float)[:, None]+np.arange(level.shape[1])
    level = level-np.polyval(np.polyfit(pitches.ravel(), level.ravel(), 1), pitches)
    total, count = np.zeros(duration+1), np.zeros(duration+1)
    for a, b, i, pitch, _ in notes:
        total[a:b] += level[i, int(round(pitch-tuning[i]))]
        count[a:b] += 1
    played = count > 0
    wanted = np.zeros(duration+1)
    wanted[played] = -EVENING*total[played]/count[played]
    # The arm changes speed over a few hundredths of a second.
    window = np.hanning(61)
    wanted = np.convolve(np.pad(wanted, 30, mode="edge"), window/window.sum(), "valid")
    return np.clip(10**(wanted/20), 1/FURTHEST, FURTHEST)


def hair_plan(lengths, durations, place=OPENS, step=.001, *, hair=HAIR, retake=RETAKE, reserve=RESERVE, nearest=0., within=None):
    """Where on the hair each stroke begins, and the last one ends, planned over the whole piece, m from the tip.

    Each stroke would like its own length. The bow turns at the end of every
    stroke, and the hair is only so long, so some have to give way: the plan
    changes the lengths, in decibels squared times seconds, as little as it can.
    A retake repeats the direction and has its own price. A long note needs
    the end of the bow that the strokes before it have to reach, and stops
    a hand's breadth before the other end. `retake` is one price or one for
    each stroke. `nearest` is how near to the tip each turn may lie, one
    distance or one for the start and the end of each stroke. `within` says
    the same of moments inside a stroke: for each, the shares of its hair
    spent by then and how near to the tip the bow may be. Without a
    `place` the piece opens wherever that suits it.
    """
    grid = np.arange(hair[0], hair[1]+step/2, step)
    prices = np.broadcast_to(retake, len(lengths))
    nearest = np.broadcast_to(nearest, len(lengths)+1)
    travel = grid[None, :]-grid[:, None]                       # [from, to]
    far = 1e9
    cost = np.full((2, len(grid)), far)                        # [last direction, place]
    opens = grid >= nearest[0]-1e-9 if place is None else np.argmin(abs(grid-place))
    cost[1, opens] = 0.               # as if after an up-bow, toward the frog: the piece opens on a down-bow
    history = []
    for length, duration, price, end, moments in zip(lengths, durations, prices, nearest[1:],
                                                     within or [()]*len(lengths)):
        with np.errstate(divide="ignore"):
            change = duration/1000*np.minimum((20*np.log10(np.abs(travel)/length))**2, far)
        clear = grid >= end-1e-9
        for share, near in moments:
            clear = clear & ((1-share)*grid[:, None]+share*grid >= near-1e-9)
        new, back = np.empty_like(cost), []
        inside = reserve*(duration > LONG)
        for way, allowed in enumerate(((travel < 0) & (grid >= hair[0]+inside), (travel > 0) & (grid <= hair[1]-inside))):
            before = np.minimum(cost[1-way], cost[way]+price)
            total = np.where(allowed & clear, before[:, None]+change, far)
            origin = total.argmin(0)
            new[way] = total[origin, np.arange(len(grid))]
            back.append((origin, cost[way]+price < cost[1-way]))
        history.append(back)
        cost = new
    way, k = np.unravel_index(cost.argmin(), cost.shape)
    places = [k]
    for back in reversed(history):
        origin, again = back[way]
        k = origin[k]
        way = way if again[k] else 1-way
        places.append(k)
    return grid[places[::-1]]


def markings(notes, duration, recital=True):
    """First millisecond of every bar, and the bar with its fraction at every millisecond."""
    bars = [next(n[0] for n in notes if n[4] == bar)
            for bar in range(1, notes[-1][4]+1)] + [duration-AFTER[recital]]
    return bars, np.interp(np.arange(duration+1), bars, np.arange(1, len(bars)+1))


def farthest(loudness, length):
    """Largest share of the sounding string between bridge and hair in a note so loud (dB against mezzo forte) and so long (ms)."""
    shares = [np.interp(loudness, louder, np.log(share)) for louder, share in zip(LOUDER, SHARES)]
    return min(FARTHEST, np.exp(np.interp(np.log(length/1000), np.log(LASTING), shares)))


def nearness(notes, duration, recital=True, tuning=OPEN):
    """Where the hair lies for the marks of the part, in metres from the bridge. The last chord has a plan of its own."""
    if not recital:
        return np.full(duration+1, BOW)
    marking = markings(notes, duration)[1]
    wanted = np.interp(marking, *DYNAMICS)*np.clip(91-marking, 0, 1)
    asked = wanted.copy()
    course = swells(notes)[0]
    for a, b, *_, bar in notes:
        if b-a >= SHAPED and a in course and bar < 91:
            wanted[a:a+len(course[a])] = asked[a:a+len(course[a])]+course[a]
    window = np.hanning(603)[1:-1]     # the arm changes its lane in half a second
    wanted = np.convolve(np.pad(wanted, 300, mode="edge"), window/window.sum(), "valid")
    place = np.clip(BOW*10**(-NEARER*wanted/20), *LANES)
    free = place.copy()
    for a, b, string, pitch, bar in notes:
        if bar == 91:
            continue
        near = slice(max(0, a-ARRIVED), b+ARRIVED)
        reach = farthest(np.median(asked[a:b]), b-a)*SPAN*2**((tuning[string]-pitch)/12)
        place[near] = np.minimum(place[near], max(reach, LANES[0]))
    window = np.hanning(2*ARRIVED+3)[1:-1]
    return np.minimum(free, np.convolve(np.pad(place, ARRIVED, mode="edge"), window/window.sum(), "valid"))


def lane(notes, duration, recital=True, tuning=OPEN):
    """Distance of the hair from the bridge along the strings at every millisecond, in metres."""
    place = nearness(notes, duration, recital, tuning)
    if recital and notes[-1][4] == 91:
        start = min(a for a, *_, bar in notes if bar == 91)
        # The arm takes a tenth of a second to start and to stop.
        window = np.hanning(203)[1:-1]
        moved = np.interp(np.arange(-100, duration+101)-start, *NEARING)
        place += np.convolve(moved, window/window.sum(), "valid")
        place[start:start+50] = BOW
    return place


DRAWN = DATA / "instruments/descriptions/players/cello-quick-strokes-vienna-2022.tsv"
OWN = 120, 60             # ms at the start and at a turn that keep the cellist's own time


def drawn_strokes(kind):
    """How real cellists set a bow going and turn it (zenodo.org/records/17201350).

    Hair speed over the first OWN[0] ms and the last OWN[1] ms of each stroke,
    ms by ms, against the speed that it reaches there. A stroke that turns on
    its string is of the "same" kind. One that begins on another string is of
    the "other": the hair comes up to speed half as fast. What the bow does
    in between was a scale's business there and is the phrase's here.
    """
    strokes = []
    for row in (line.split("\t") for line in DRAWN.read_text().splitlines()[1:]):
        if row[3] == kind:
            took, course = int(row[2]), np.array(row[4:], float)
            speed = np.interp(np.arange(took+1.)/took*(len(course)-1), np.arange(len(course)), course)
            opening, turn = speed[:OWN[0]+1]/speed[OWN[0]], speed[-OWN[1]-1:]/speed[-OWN[1]-1]
            strokes.append((opening, turn))
    return strokes


# The loudness inside each held note and each bass note that opens a bar of the
# figure, read with a level meter from the same performance, place by place.
# Decibels about the note's own level at the middles of equal parts. They move
# the hair as the marks of DYNAMICS do.
SWELLS = DATA / "instruments/phrases/bwv1010-prelude-swells.tsv"


VIBRATO = DATA / "instruments/phrases/bwv1010-prelude-vibrato.tsv"


# Where a string scraped in practice as the bow came over from its neighbour
# (rough_crossings of a practice without this table).
CROSSINGS = DATA / "instruments/phrases/bwv1010-prelude-crossings.tsv"


def careful(notes):
    """The onsets, ms, at which the arm slows down for the next string."""
    onsets = {}
    for a, *_, bar in notes:
        onsets.setdefault(bar, set()).add(a)
    rows = (line.split() for line in CROSSINGS.read_text().splitlines() if not line.startswith("#"))
    return {sorted(onsets[int(bar)])[int(which)] for bar, which in rows if int(bar) in onsets}


def rough_crossings(notes, strokes, planned, practised):
    """Crossings inside a bow where practice had to press harder than the plan, by measure and onset.

    `planned` and `practised` hold the weight on the four strings at every millisecond.
    """
    onsets = {}
    for a, *_, bar in notes:
        onsets.setdefault(bar, set()).add(a)
    found = []
    for b, _, new in transfers(notes, strokes):
        bar = next(n[4] for n in notes if n[0] == b)
        if practised[b+20:b+90, new].sum() > 1.05*planned[b+20:b+90, new].sum():
            found.append((bar, sorted(onsets[bar]).index(b)))
    return found


def rolls(notes):
    """How far the performer's fingertip rolls in each held note, metres either way in equal parts of the note, and how often, Hz, by onset."""
    onsets = {}
    for a, *_, bar in notes:
        onsets.setdefault(bar, set()).add(a)
    rows = (line.split("\t") for line in VIBRATO.read_text().splitlines() if not line.startswith("#"))
    return {sorted(onsets[int(bar)])[int(which)]: (.001*np.array(widths.split(), float), float(rate))
            for bar, which, widths, rate in rows if int(bar) in onsets}


# How each stop sounds in practice (heard_stops of a take without this table).
HEARD = DATA / "instruments/phrases/bwv1010-prelude-stops.tsv"


def practised_stops():
    """Cents by which each bowed stop sounded beside its pitch, by string and semitones over the open one."""
    rows = (line.split() for line in HEARD.read_text().splitlines() if not line.startswith("#"))
    return {("CGDA".index(wire), int(step)): float(cents) for wire, step, cents, _ in rows}


def heard_stops(notes, control, force, tuning=OPEN):
    """How each stop sounds in a finished take: cents beside the written pitch, by string and
    semitones over the open one, with the number of notes heard.

    `control` holds the solver's rows by the millisecond, `force` the pull of the four strings
    on the bridge, 48 samples to each. The period is read over eight vibrations in the middle
    of the note, and the place the finger took is taken off: what is left is the bow's friction
    and the body giving way. A take played with a table can be heard again and the two added.
    """
    found = {}
    for a, b, i, pitch, _ in notes:
        step, u, v = round(pitch-tuning[i]), int(a+.3*(b-a)), int(a+.9*(b-a))
        if b-a < 90 or not step or control[u:v, 4+4*i].mean() < .03:
            continue
        hz = 440*2**((pitch-69)/12)
        placed = -1200*np.log2(np.median(control[u:v, 1+4*i]))-100*step
        pull = np.asarray(force[48*u:48*v, i], float)
        alike = np.fft.irfft(abs(np.fft.rfft(pull-pull.mean(), 1 << 17))**2)
        many = max(2, min(8, int(.4*len(pull)*hz/48000)))
        lag = round(many*48000/hz)
        near = max(3, int(many*800/hz))
        k = lag-near+int(alike[lag-near:lag+near+1].argmax())
        k += .5*(alike[k-1]-alike[k+1])/(alike[k-1]-2*alike[k]+alike[k+1])
        found.setdefault((i, step), []).append((1200*np.log2(many*48000/(k*hz))-placed, b-a))
    heard = {}
    for stop, told in sorted(found.items()):
        # The short notes of a stop count only where it has no longer one.
        cents, long = np.array(sorted([n for n in told if n[1] >= 150] or told)).T
        heard[stop] = np.interp(.5, (long.cumsum()-long/2)/long.sum(), cents), len(cents)
    return heard


def swells(notes):
    """How the performer shapes the notes: the course of each one, dB at each of its
    milliseconds, and the accent of each note of the running figure against its bar, dB, by onset."""
    onsets, ends = {}, {}
    for a, b, *_, bar in notes:
        onsets.setdefault(bar, set()).add(a)
        ends[a] = max(b, ends.get(a, b))
    begins = sorted(ends)
    course, accent = {}, {}
    for line in SWELLS.read_text().splitlines():
        if line.startswith("#"):
            continue
        bar, which, levels, loud = line.split("\t")
        if int(bar) not in onsets:
            continue
        a = sorted(onsets[int(bar)])[int(which)]
        if loud != "-":
            accent[a] = float(loud)
        if levels == "-":
            continue
        b = min([ends[a], *begins[begins.index(a)+1:][:1]])
        levels = np.array(levels.split(), float)
        middles = a+70+(b-a-120)*(np.arange(len(levels))+.5)/len(levels)
        shape = np.interp(np.arange(a, b)+.5, middles, levels)
        course[a] = shape-10*np.log10(np.mean(10**(shape/10)))
    return course, accent


def accented(notes, accent, marked, level, tuning, evening):
    """Draw of each note of the running figure, against the phrase's, that gives it its accent.

    The player knows how loud the instrument answers at every stop. Where it
    answers weakly the bow gives more. The bar keeps the loudness it had. An
    accent is the note's level against its whole bar, so a hairpin inside the
    bar is in it already: `marked`, the draw the marks ask for, is taken out.
    """
    bars = {}
    for a, b, i, pitch, bar in notes:
        if a in accent:
            gives = 0. if level is None else level[i, int(round(pitch-tuning[i]))]
            bars.setdefault(bar, []).append((a, accent[a], gives, np.mean((marked*evening)[a:b]**2), np.mean(marked[a:b]**2)))
    draw = {}
    for told in bars.values():
        onsets, wanted, gives, before, marks = np.array(told).T
        before = np.mean(before*10**(gives/10))/np.mean(10**(wanted/10))
        whole = np.sqrt(marks.mean())
        push = np.clip(np.sqrt(before*10**((wanted-gives)/10))/whole, 1/REACHED, REACHED)
        draw.update(zip(onsets.astype(int), push*whole/np.sqrt(marks)))
    return draw


def gestures(notes, strokes, duration, wires, tuning=OPEN, *, recital=False, answer=None):
    finger_losses = fingertip_losses(wires, tuning)
    way = lane(notes, duration, recital, tuning)
    control = np.zeros((duration+1, 4, 4))
    control[:, :, :2] = 1.
    # Smooth changes of bow direction. Re-centre within the usable hair
    # length by shortening strokes that approach the tip or frog.
    speed = np.zeros(duration+1)
    cruise = np.zeros(duration+1)
    x = .27
    sign = 1
    ease = lambda u: .5-.5*np.cos(np.pi*np.clip(u, 0, 1))
    bars, marking = markings(notes, duration, recital)
    near = BOW/nearness(notes, duration, recital, tuning)
    # What the place does not give, the speed of the hair does.
    bow_speed = (MEZZO_FORTE*10**(np.interp(marking, *DYNAMICS)/20)/near if recital
                 else np.interp(marking, PHRASING[0], PHRASING[2]))
    eighth = {}
    held, accent = swells(notes) if recital else ({}, {})
    if recital:
        # The accent follows the written note, even when a long first
        # note displaces the whole group. Count a double stop only once.
        for bar in range(1, len(bars)):
            onsets = sorted({a for a,*_,k in notes if k == bar})
            if len(onsets) == 8 and bar not in SLURS:
                eighth.update((a,i) for i,a in enumerate(onsets))
        if len(bars) > 49:
            pickup = next(t for t, *_, bar in notes if bar == 49 and t > bars[48])
    # Allocate a stroke by hand effort. For comparable stick/slip motion
    # the load scale is Z v / beta and the work rate scales as Z v² / beta.
    # Use open D as the player's reference speed. Double stops share
    # the hand speed. A slurred stroke of the recital takes the speed
    # of each note's own string.
    impedance = np.sqrt(wires[:, 1]*wires[:, 2])
    resistance = impedance*wires[:, 0]/wires[:, 6]
    evening = np.ones(duration+1) if answer is None else even_bow(notes, duration, answer, tuning)
    drawing = accented(notes, accent, bow_speed*near, answer, tuning, evening)
    releases = set()
    slowing = {}    # how long before its end each stroke begins to slow
    planned = []    # the recital's strokes before they are fitted to the hair
    for start, stop in zip(strokes, strokes[1:]+[duration]):
        end = min(stop, max(b for a, b, *_ in notes if start <= a < stop))
        releases.add(end)
        closing = start == strokes[-1] and notes[-1][4] == 91
        if recital and closing:
            # The bow leaves the last chord while it is still drawn, and the arm
            # stops it in the air. Hair that comes to rest on the strings stops them.
            end = min(stop, end+86)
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
        fall = min(.29*(end-start), 320. if end-start > 1500 and not closing and not (recital and end in strokes) else 86.)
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
                pulse = bow_speed[start:end]*np.interp(u, *CLOSING)
        if recital:
            # Shape the draw *within* the planned length of hair.
            bar = int(marking[start])
            draw = None
            if bar == 49:
                # Start the pickup on a moving whisper, gathering speed into bar 50.
                if start == pickup:
                    draw = 1.-.70*ease((1140-u)/1040)
            if draw is not None:
                pulse *= draw*((arc @ pulse)/(arc @ (pulse*draw)))
        if eighth.get(start) is None or not recital:
            pulse *= np.sqrt(resistance[2]/effort)
            if 300 < end-start < 900 and not recital:
                pulse *= emphasis
        # The opening bow, the turn into bar 90 and the last chord have a plan of their own.
        figure = eighth.get(start) if recital else None
        own = start == strokes[0] or closing or 90 < len(bars) and start == bars[89]
        turned = recital and turning(notes, start)
        if recital and not own and figure is None and draw is None:
            # Outside the figure nothing but the marks moves the bow. The arm spends
            # the same effort on every note of a slur, so each has the speed of its own string.
            effort = np.empty(end-start)
            for t in sorted({t for t, *_ in notes if start <= t < end}):
                pitch, on = min((m, i) for a, _, i, m, _ in notes if a == t)
                effort[t-start:] = resistance[on]*2**((tuning[on]-pitch)/12)
            pulse = 1.155*bow_speed[start:end]*np.sqrt(resistance[2]/effort)

        def shaped(t, after, level):
            """The bow through a held note: as loud on the whole as the level asks, and moving as the recording does."""
            asked = near[t:after]*level
            return np.sqrt(np.mean(asked**2))/near[t:after]*10**(held[t][:after-t]/20)
        if recital:
            # A string starts cleanly when weight and acceleration are in
            # proportion. Pull evenly from rest over a number of periods.
            def figured(at):
                voiced = np.interp(bow_speed[at]*near[at], [.15, .22], [1., 0.])
                return (1-voiced)*FIGURE[0,eighth[at]]+voiced*FIGURE[1,eighth[at]]
            shape = None if figure is None else figured(start)
            if start == strokes[0]:
                shape = np.array(FIRST)
            pull = min(.4*(end-start), (shape[4] if figure is not None else 12.)*period)
            if figure is not None:
                top, first, place, left, periods = shape
                pull = max(pull, first*top*bow_speed[start]*1000/(4.5 if figure < 2 else 6.5))
                if turned:
                    pull = max(TURN, first*top*1.32*bow_speed[start]*1000/HARDEST)
                # One bow draws on through the change. Each note still starts
                # below its full voice and grows by its own figure.
                entries = [start, *(t for t in eighth if start < t < end), end]
                parts, begin = [], pull
                for t, after in zip(entries, entries[1:]):
                    if t > start:
                        top, first, place, left, _ = figured(t)
                        begin = 0.
                    v = np.arange(after-t)
                    place = max(place*(after-t), begin+1.)
                    part = top*np.where(v < place, first+(1.-first)*ease((v-begin)/(place-begin)),
                                        left+(1.-left)*ease((after-t-v)/(after-t-place)))
                    if t in drawing:
                        # The accent and the growth of this very note, as the performer has them.
                        part = part*EIGHTH*drawing[t]/np.sqrt(np.mean(part**2))
                    if t in held:
                        part = shaped(t, after, bow_speed[t:after]*np.sqrt(np.mean(part**2)))/bow_speed[t:after]
                    parts.append(part)
                # The arm needs a few hundredths of a second to change its speed.
                window = np.hanning(63)[1:-1]
                pulse = 1.32*bow_speed[start:end]*np.convolve(np.pad(np.concatenate(parts), 30, mode="edge"),
                                                              window/window.sum(), "valid")
                fall = min(38. if eighth[t] < 2 else 26., .2*(end-t))
                if end in strokes and turning(notes, end):
                    fall /= 2
            elif not own:
                for t in held:
                    if start <= t < end:
                        after = min(end, t+len(held[t]))
                        pulse[t-start:after-start] = shaped(t, after, pulse[t-start:after-start])
                window = np.hanning(63)[1:-1]
                pulse = np.convolve(np.pad(pulse, 30, mode="edge"), window/window.sum(), "valid")
                if end in strokes:
                    fall = min(fall, 38.)
            # Come to rest before the hair lands for the next bow. On the
            # way to another string it lifts while the hair still moves.
            rest = end-start-(landing(notes, end) if end in strokes and rolling(notes, end) is None else 0)
            slowing[end] = end-start-rest+fall
            leave = ease((rest-u)/fall)
            arc = np.minimum(1., u/pull)*leave
        if figure is None or start not in drawing:
            pulse = pulse*evening[start:end]
        if recital and not own:
            # The arm sets the hair going and turns it like the arm of a cellist,
            # another stroke for every bow. The phrase has what lies between.
            table = drawn_strokes("same" if turned else "other")
            opening, turn = table[np.random.default_rng((1010, len(planned))).integers(len(table))]
            if end in strokes:
                leave = np.interp(rest-u-.5, np.arange(len(turn)), turn[::-1])
                slowing[end] = end-start-rest+np.count_nonzero(turn < .7)
            arc = np.interp(u+.5, np.arange(len(opening)), opening)*leave
            pull = TURN if turned else LANDED
        if recital:
            planned.append((start, end, string, period, pull, leave, arc, pulse))
            continue
        room = .575-x if sign > 0 else x-.04
        if room < min(.25, max(.06, (arc @ pulse)/1000)):
            sign *= -1
            room = .575-x if sign > 0 else x-.04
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
    crossings = transfers(notes, strokes)
    eased, lighter = np.ones((2, duration+1))
    slowly = careful(notes) if recital else ()
    for b, _, _ in crossings if recital else ():
        scale = 2*rolled(notes, b)/ROLL
        share, slow = (1-scale*(1-CAREFUL), SLOW) if b in slowly else (EASED, (0, 0))
        before, lead, wait, after = (int(scale*q) for q in (ROLL/2, *slow, AGAIN))
        u = np.arange(b-before, b+after)
        slower = 1-(1-share)*np.minimum(ease((u-b+before)/(before-lead)), ease((b+after-u)/(after-wait)))
        eased[u] = np.minimum(eased[u], slower)
        if b in slowly:
            lighter[u] = np.minimum(lighter[u], np.sqrt(slower))
    ends = hair_plan([(arc @ (pulse*eased[start:end]))/1000 for start, end, *_, arc, pulse in planned],
                     [end-start for start, end, *_ in planned]) if recital else []
    for (start, end, string, period, pull, leave, arc, pulse), x, y in zip(planned, ends, ends[1:]):
        full = pulse*abs(y-x)*1000/(arc @ (pulse*eased[start:end]))
        drawn = arc*full
        speed[start:end] = np.sign(y-x)*drawn*eased[start:end]
        # Weight follows how loud the bow is meant to be at every moment, by speed
        # and place: in a crescendo players add force as well as speed and come
        # nearer to the bridge (Schoonderwaldt 2009, figure 2.18). So a note that
        # grows also grows brighter. Each note of the bow leans as its string asks.
        lean = np.full(end-start, LEAN[string])
        if start in eighth:
            lean = np.concatenate([np.full(t[1]-t[0], LEAN[t[2]]) for t in notes if start <= t[0] < end])
        voice = np.maximum(LEAST, lean*np.interp(full*near[start:end], [.10, .30], WEIGHT))
        first = drawn[min(int(pull), len(drawn)-1)]/pull*1000        # m/s²
        catch = LIGHTEST*CATCH*period/1000*first
        if turning(notes, start):
            catch = KEPT*voice[min(int(pull), len(voice)-1)]*first*pull/1000
        # Only hair that gathers speed needs the extra weight. In the strokes of
        # `drawn_strokes` it has done so at `pull`. The hand lets go within two
        # periods, or in the RELEASED ms it takes to change its force.
        letting = max(2*period, RELEASED)
        grab = catch*ease((pull+letting-np.arange(end-start))/letting)
        cruise[start:end] = np.maximum(voice*drawn, grab*leave)
    control[:, :, 2] = speed[:, None]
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
                off = notes[-1][1]+HELD*recital
                control[off:, i, 1] *= 1-.96*ease(np.arange(duration+1-off)/340)
            elif next_use > b+225:
                lift = max(b+55, finger_release(notes, j, duration, wires, tuning))
                control[b:lift+60, i, 1] *= np.exp(-2*np.pi*eta)
                control[lift:lift+90, i, 1] *= 1-.97*ease(np.arange(90)/48)*ease(np.arange(90,0,-1)/16)
                control[lift+60:, i, 0] = 1
        u = np.arange(b-a)
        # Keep the load proportional to Z*v/beta for each stop. These
        # are player settings, chosen after a bow-force sweep.
        weight = 1. if recital else (1.24, 1.19, 1.23, .81)[i]
        normal = weight*np.sqrt(tension*density)*cruise[a:b]*length*ratio/way[a:b]
        if recital and bar == 91 and i > 1:
            normal *= np.interp(np.arange(a, b)-bars[90], *LEANING)
        # Keep the load through acceleration. Unload as the bow slows
        # into the reversal, letting the string ring through a crossing.
        release_stroke = b in releases
        # A crossing needs clearance. Reversing on the same string only
        # requires releasing enough pressure for the next finger to land.
        crossing = j+1 < len(notes) and notes[j+1][2] != i and bar != 91
        lift = min(.12*(b-a), 28. if crossing else 12.) if release_stroke else 0.
        release = min(.16*(b-a), 35.)
        # Seat over the first six ms and continue loading through
        # the start of the draw instead of reaching full pressure at rest.
        # Within a stroke the finger transition or the crossing below
        # already supplies a continuous load. Do not start the bow again.
        loading = 1. if legato or (a, i) in receiving or recital else ease(u/18)
        if recital and release_stroke:
            # Off the string while still drawing, or down through the turn.
            lift = landing(notes, b) if b in strokes else 0
            lift, release = (lift+14., 14.) if crossing else (lift, 5.)
            lead = rolling(notes, b) if crossing and b in strokes else None
            if lead is not None:
                # The weight passes from string to string while both strokes
                # move. Over a silent string the bow needs room to pass.
                passing = (SHARE+10)*(abs(notes[j+1][2]-i)-1)
                lift, release = min(lead-SHARE/2+passing, .3*(b-a)), float(SHARE)
            elif crossing and b in slowing:
                # Leave a string while it is still drawn at speed. A string
                # dragged to a halt sticks and stops ringing.
                lift = min(max(lift, slowing[b]), .3*(b-a))
            elif bar == 91:
                release = RELEASED
        control[a:b, i, 3] = normal*loading*ease((b-a-u-lift)/release)
        if recital and a in strokes and idle:
            # Lay the hair on the string at rest just before the pull.
            # From another string its weight comes with the new stroke: a string
            # loaded before the turn starts to speak the wrong way round.
            lead = rolling(notes, a)
            seat = landing(notes, a) if lead is None else lead+SHARE//2
            late = 0 if lead is None else arriving(notes, a)
            span = slice(max(0, a-seat), a)
            control[span, i, 3] = np.maximum(control[span, i, 3],
                                             normal[0]*ease(np.arange(1, seat+1)/(seat+late))[-(a-span.start):])
            control[a:a+late, i, 3] *= ease((seat+1+np.arange(late))/(seat+late))
        elif recital and a in strokes:
            # Two bows on one string: turn with the hair on it. Hair that
            # slows under the weight of a louder start chokes the string, so
            # the old stroke keeps to its own. The hand adds the rest in the
            # time it takes to change its force, once the hair draws again.
            kept = min(normal[0], control[a-90:a-59, i, 3].max())
            control[a-90:a, i, 3] = np.maximum(control[a-90:a, i, 3], kept)
            adding = np.arange(min(int(RELEASED), b-a))
            control[a+adding, i, 3] *= (kept+(normal[adding]-kept)*ease(adding/RELEASED))/normal[adding]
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
    # rolls over both strings. Seat the new finger before first contact,
    # and leave the old one down until the hair is off its string.
    # Over silent strings the hair leaves the old one first and clears them.
    for b,i,k in crossings if recital else ():
        half = rolled(notes, b)
        q = np.arange(b-half, b+half+1)
        u = ease((q-b+half)/(2*half))
        busy = np.flatnonzero(control[:b, k, 3])
        span = min(100, b-half-1-(busy[-1] if len(busy) else -1000))
        assert span >= 27, (b, span)
        control[b-half-span:b-half, k, :2] = control[b-span:b, k, :2].copy()
        control[b-half:b, k, :2] = control[b, k, :2]
        control[q, k, 3] = u*np.where(q < b, control[b, k, 3], control[q, k, 3])
        if abs(k-i) == 1:
            control[b:b+half+1, i, :2] = control[b-1, i, :2]
            control[q, i, 3] = (1-u)*np.where(q < b, control[q, i, 3], control[b-1, i, 3])
        else:
            off = np.arange(b-half-36, b-half)
            control[off, i, 3] *= 1-ease((off-off[0])/36)
            control[b-half:b+half+1, i, 3] = 0.
    for b,i,k in () if recital else crossings:
        q = np.arange(-36,13)
        u = ease((q+24)/36)
        passing = (SHARE+10)*(abs(k-i)-1)
        force = (1-u)*control[b-37-passing,i,3] + u*control[b+13,k,3]
        assert not control[b-52:b,k,3].any()
        control[b-52:b-25,k,:2] = control[b-27:b,k,:2].copy()
        control[b-25:b,k,:2] = control[b,k,:2]
        control[b-passing:b+13,i,3] = 0.
        control[b-passing+q,i,3] = (1-u)*force
        control[b+q,k,3] = u*force
    control[:, :, 3] *= lighter[:, None]
    return control, (OPENS if recital else .27) + np.r_[0, np.cumsum(speed[:-1]+speed[1:])/2000]


def room_paths(angle, order, length, origin):
    """One-metre cardioid aimed back toward the shell."""
    mic = origin+[np.sin(angle), np.cos(angle), 0.]
    return oriented_images(length, origin, mic, order, np.diag([1., -1., 1.]),
                           axis=mic-origin, unit_axis=True)


def images(angle, order):
    """Legacy constant-admittance hall retained for comparisons."""
    cells, delta, pickup = room_paths(angle, order, np.array([11.6, 16.7, 7.8]),
                                      np.array([5.2, 5.1, .88]))
    floor, wall = diffuse_wall(.10), diffuse_wall(.15)
    reflected = paths(cells, delta, [(wall, wall), (wall, wall), (floor, wall)])
    return delta, reflected*pickup, abs(cells).sum(axis=1)


def chamber_microphones(model, forces):
    probes = (images(angle, 60) for angle in (-np.pi/4, 0., np.pi/4))
    yield from specular_receivers(model, forces, probes, cube_directions(1), RATE)


# A recording session in an empty hall. Axes: stage wall to audience, across, up.
HALL = WORCESTER
# Where the cellist sits. Direct sound and echoes cancel in bands a few hertz
# wide, elsewhere at every seat, and can swallow one written note. Of 126 places
# on the stage this one gives back the first four partials of all the notes most
# evenly, each weighted by the time the score holds it. Bridge height .88 m.
SEAT = (1.60, HALL.size[1]/2+.50, .88)
# Omnidirectional capsules 2.4 m from the bridge and .95 m above it: one
# straight ahead, one 45 degrees to either side, and the main pair, half a
# metre apart about the first.
REACH, RISE, PAIR = 2.2, .95, .5
SIDES = -np.pi/4, 0., np.pi/4
EARS = PAIR/2, -PAIR/2
OMNIDIRECTIONAL = 1.
# Displacements in the hall times FRAME are the shell's own.
FRAME = np.array([[0.,-1.,0.], [-1.,0.,0.], [0.,0.,1.]])


def recital_offset(angle, aside=0.):
    return [REACH*np.cos(angle), aside-REACH*np.sin(angle), RISE]


def recital_card():
    """For the page: across from the shell's low x, depth from the stage wall, height."""
    (depth, across, height), (x, y, z) = HALL.size, SEAT
    x0, x1, y0, y1 = HALL.platform
    return dict(size=[across, depth, height], source=[across-y, x, z],
                platform=[across-y1, across-y0, x0, x1], panelling=HALL.panelling,
                microphones=[[-d[1], d[0], d[2]] for d in map(recital_offset, SIDES)],
                pair=[[-d[1], d[0], d[2]] for d in (recital_offset(0., a) for a in EARS)])


def recital_kernel(model, angle, aside=0.):
    return port_response(model, HALL, SEAT, recital_offset(angle, aside), FRAME, pressure=OMNIDIRECTIONAL)


# The strings are solved with the body's modes up to here. A basis may go on
# above it: those modes are driven by the strings and heard, and the little
# they send back to the strings is left out.
FELT = 10_000.  # Hz


def felt(model):
    """The body without the modes that only radiate."""
    body, xyz, flux, neck, *surface = model
    low = body[:, 0] < 2*np.pi*FELT
    if low.all():
        return model
    return (body[low], xyz, flux[:, low], neck[low], *surface)


def driven(model, take, raw):
    """The solved body with all that pushed it in a take: the strings at the notches and the pressure the air lost in the f-holes."""
    body, xyz, flux, neck, *surface = model
    forces = -raw[:, 3:11].astype(float)
    if not (take/"opening.f32").exists():
        return model, forces
    drop = np.fromfile(take/"opening.f32", "<f4").astype(float)
    if len(drop) != len(raw):
        raise ValueError("The f-holes were solved for another duration")
    return (np.column_stack((body, neck)), xyz, flux, neck, *surface), np.column_stack((forces, -drop))


def microphones(model, forces):
    """Five capsules in the hall: left, centre, right, then the main pair.

    Drive the entire field from notch forces.
    """
    for angle, aside in [(a, 0.) for a in SIDES]+[(0., a) for a in EARS]:
        print("Recital receiver", np.rad2deg(angle), "degrees,", aside, "m aside", flush=True)
        yield shell.response(forces, recital_kernel(model, angle, aside))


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


def export(args, notes, strokes, bow, wires, model, *, written=None, fingering=None):
    width = 28 if args.split_ribbon else 27
    raw = np.memmap(args.output/"probes.f32", "<f4", mode="r").reshape(-1, width+1)
    if len(raw) != (len(bow)-1)*(RATE//1000):
        raise ValueError("Probe duration differs from the played bow motion")
    model, forces = driven(model, args.output, raw)
    work = np.einsum("ij,ij->", forces[:, :8], raw[:, 11:19])/RATE
    print("Bridge work (J)", work)
    if not 0 < work:
        raise ValueError("Nonpositive bridge work")
    # Replay the linear observation from each independent string load.
    # Check it against the actual feedback velocities before evaluating air.
    body = felt(model)[0]
    for i in range(8):
        port = shell.kernels(body, body[None, :, i+2], acceleration=False)
        v = shell.response(forces, port)
        error = np.linalg.norm(v-raw[:, i+11])/np.linalg.norm(v)
        if not error < 1e-5:
            raise ValueError(f"Velocity mismatch at notch {i}: {error}")
    # Every capsule has its own acoustic path. Preserve one gain for
    # all of them and exactly the same time origin in every file.
    left, centre, right, *pair = microphones(model, forces)
    scale = max(np.max(abs(x)) for x in (left, centre, right, *pair))/.85
    assert np.isfinite(scale) and scale > 0
    # WebKit can retain encoder padding on mono MP3 while trimming the
    # stereo file. Give the centre path an exact sample count with FLAC.
    for name, channels, codec, extension in (
        ("pair", np.column_stack(pair), ["-c:a", "libmp3lame", "-b:a", "256k"], ".mp3"),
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
    radii = gauges(yellow_gold() if args.gold else None)
    spans = []
    for i in VIEW:
        length = wires[i, 0]
        spans.append([length+AFTERLENGTH, radii[i], length/(length+AFTERLENGTH)])
    slots, _ = shell.setup()
    header = dict(count=len(codes), rate=3000, notes=notes, scales=scales.tolist(), spans=spans,
                  tuning=GOLD_OPEN if args.gold else OPEN, modes=len(body), room=recital_card(),
                  material="gold-14k-px0314" if args.gold else "wood",
                  audio={name: hashlib.sha256((args.output/name).read_bytes()).hexdigest()
                         for name in ("cello-pair.mp3","cello-prelude.mp3","cello-centre.flac")},
                  nut=slots[list(VIEW)].tolist(),
                  transfers=[b for b,_,_ in transfers(notes, strokes)],
                  bowDistance=BOW, scalePa=scale)
    if args.experimental_physics:
        header["matchedAir"] = True
    elif args.split_ribbon:
        # Archived BWV9 takes always included the rim linings.
        header["lined"] = False
    if getattr(args, "twist_cycles", False):
        header["twistCycles"] = True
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
        # Metres from the bridge to the hair, every 100 ms.
        way = BOW+np.fromfile(args.output/"contact.f64", "<f8")
        header["bowPath"] = np.append(way[::100], way[-1]).round(5).tolist()
    meta = json.dumps(header, separators=(",", ":")).encode()
    with (args.output/"cello-prelude.bin").open("xb") as out:
        tag = b"BWV9" if args.split_ribbon else b"BWV8"
        out.write(tag+struct.pack("<I", len(meta))+meta)
        np.rint(bow[:-1]*100000).astype("<u2").tofile(out)
        codes.tofile(out)


def apply_hand(control, factors):
    """Replay one rehearsal. The weight changes at lift."""
    if factors.shape != (len(control),):
        raise ValueError("Hand rehearsal duration differs from the score")
    if not np.all((.75-1e-9 <= factors) & (factors <= 1.25+1e-9)):
        raise ValueError("Hand pressure multiplier outside the rehearsal range")
    if np.any((np.diff(factors) != 0) & control[:-1, :, 3].any(axis=1)):
        raise ValueError("Hand pressure multiplier changes within a stroke")
    control[:, :, 3] *= factors[:, None]


# Weight while the string is caught, over the plan's, and that of the rest of the
# draw. Practice goes down this list until every note of the draw speaks: the
# plan itself, then the smallest change to either side, so that nothing is
# pressed twice as hard where a twentieth less would have done. It ends at half
# as hard again. Where no weight on the list speaks at once, the cleanest start
# on it is kept: an accent on a start is heard as a choked string (Guettler and
# Askenfelt 1997), and that is worse than a few periods that slip twice. The
# rest keeps the weight of the plan, so that no note swells for its start.
TRIES = [(c, 1.) for c in (1., .95, 1.07, .9, 1.15, .86, 1.23, .81, .77, 1.32, .73, 1.41, .69, 1.51, .65, .61, .57)]
GOOD = .050               # seconds without one release per period that a trained ear accepts (Guettler and Askenfelt 1997)
MOST = 9.                 # N, the heaviest this arm goes
SEATED = 26               # ms before the draw in which the hair is already on the string
SHARE = 24                # ms in which the weight passes from one string to another


def rehearsal(notes, strokes, duration, wires, tuning, slurred=()):
    """Rows for the solver: when the hair is laid on, and each note that has to speak in that draw."""
    impedance = np.sqrt(wires[:, 1]*wires[:, 2])
    place = lane(notes, duration, tuning=tuning)
    laid = [max(1, a-seated(notes, a, slurred)) for a in strokes]
    rows = []
    for j, start in enumerate(strokes):
        stop = strokes[j+1] if j+1 < len(strokes) else duration
        after = laid[j+1] if j+1 < len(strokes) else duration
        drawn = [n for n in notes if start <= n[0] < stop]
        end = min(stop, max(n[1] for n in drawn))
        for a, b, i, pitch, _ in sorted(drawn, key=lambda n: (n[0], n[3])):
            hz = 440*2**((pitch-69)/12)
            first = not rows or rows[-1][0] != laid[j]
            last = min(b, end if first else duration-1, duration-1)
            # The lowest string leads a chord, and the others have to speak with
            # it. Afterwards judge every note that begins on its own. A note
            # that lasts less than eight periods cannot be judged.
            if first or (last-a)*hz >= 8000. and (a == start or start+20 < a < after-1):
                rows.append([laid[j], a, last, i, hz, place[a]/wires[i, 0]*2**((pitch-tuning[i])/12), impedance[i]])
    return np.array(rows, float)


def rehearse(solver, folder, draft, settings, rows, share, most):
    """Weights by the millisecond after each start in `rows` has been tried until it speaks."""
    card, loads = (folder/f"{name}.f64" for name in ("starts", "rehearsed"))
    with card.open("xb") as f:
        np.concatenate([[len(rows), len(TRIES), GOOD, most], np.ravel(TRIES), np.ravel(rows),
                        share]).astype("<f8").tofile(f)
    told = subprocess.run([solver, draft, loads, *settings, "--rehearse-starts", card],
                          check=True, timeout=3500, stderr=subprocess.PIPE, text=True).stderr
    cost = np.array([[float(v) for v in line.split()[-2:]] for line in told.splitlines()
                     if line.startswith("start ")])
    for name, lost in (("first try", cost[:, 1]), ("rehearsed", cost[:, 0])):
        print(f"{name}: {np.sum(lost >= 1.3*GOOD)} of {len(lost)} starts chatter,"
              f" quartiles {(1e3*np.percentile(lost, [25, 50, 75])).round(1)} ms, worst {1e3*lost.max():.0f} ms", flush=True)
    return np.fromfile(loads, "<f8").reshape(-1, 4)


def practised(args, notes, strokes, control, wires, tuning, settings, draft):
    """Weight on every string at every millisecond, once each start has been tried until it speaks.

    The solver keeps the whole state of the instrument at the moment the
    hair is laid on and goes back to it, so every try follows exactly the
    notes the player has just played. It judges the bridge force alone:
    one release in each period. It hears nothing. Whether a string catches
    hangs on a few hundredths of a newton in the notes before, so the
    weights found here are kept to the last bit.
    """
    duration = len(control)-1
    # Inside a bow, too, a string that the hair reaches has to be caught.
    slurred = {b for b, _, _ in transfers(notes, strokes)}
    entries = sorted({*strokes, *slurred})
    rows = rehearsal(notes, entries, duration, wires, tuning, slurred)
    return rehearse(args.solver, args.output, draft, settings, rows,
                    starts(notes, entries, duration, slurred), MOST)


def run(args):
    performer=getattr(args,"performer",None)
    if performer and not args.recital:
        raise ValueError("The articulated player requires the recital score")
    grip_rehearsal = getattr(args, "grip_rehearsal", False)
    if grip_rehearsal and (not performer or args.hand is not None):
        raise ValueError("Grip rehearsal requires a performer and a fresh pressure plan")
    if getattr(args, "practise", False) and (not performer or grip_rehearsal or args.hand is not None):
        raise ValueError("Practice requires a performer and a fresh pressure plan")
    notes, strokes, duration = score(args.bars, recital=args.recital)
    pressure = args.hand or args.output / "hand.f64"
    # A conventional plan stores one effort per frame. An articulated
    # grip rehearsal also stores four loads for checking the replay.
    dynamic = grip_rehearsal or (args.hand is not None and
                                 pressure.stat().st_size == 5 * (duration+1) * 8)
    if dynamic and not performer:
        raise ValueError("A saved grip rehearsal requires the articulated performer")
    metal = yellow_gold() if args.gold else None
    wires = strings(metal)
    whole = shell.modes(args.basis, wires, args.elements, metal,
                        lined=args.experimental_physics, matched=args.experimental_physics)
    model = felt(whole)
    bridge = model[0]
    tuning=GOLD_OPEN if metal else OPEN
    written=notes
    fingering=None
    if performer:
        import cello_player
        notes,strokes,fingering=cello_player.reaches(written,strokes,wires,tuning)
    # The player knows how loud this instrument answers at every stop,
    # as the main pair hears it.
    heard = [recital_kernel(model, 0., a) for a in EARS] if args.recital else None
    bare = [r if metal is not None or tag != "dominant" else 0. for r, (_, tag, _) in zip(gauges(metal), string_cards())]
    control, bow = gestures(notes, strokes, duration, wires, tuning, recital=args.recital,
                            answer=None if heard is None else voicing(heard, wires, bridge, bare, tuning))
    if args.shared_bow and args.recital:
        control[:, :, 3] /= FIXED_HAIR
    args.output.mkdir()
    def write_inputs(path, first=0, last=duration, load=None):
        with path.open("xb") as f:
            moves = control[first:last+1].copy()
            if load is not None:
                moves[:, :, 3] = load
            rows = np.column_stack((bow[first:last+1], moves.reshape(last-first+1, 16)))
            for row in ([last-first, len(bridge)], hair(), [AFTERLENGTH], wires, bridge, rows, ribbon(), fluid_loading(wires, metal)):
                np.asarray(row, dtype="<f8").tofile(f)
            if metal is not None:
                np.full(4, shielded_effusivity(metal), dtype="<f8").tofile(f)
            np.asarray(ribbon_modes(), dtype="<f8").tofile(f)
            if args.split_ribbon:
                np.asarray([2], dtype="<f8").tofile(f)

    # Rehearsal has no receiver. Replay the chosen effort continuously
    # from rest, including every release.
    draft = args.output / "gestures.f64"
    settings = []
    way = lane(notes, duration, args.recital, tuning)
    if args.recital:
        settings.extend(["--moving-contact", args.output/"contact.f64"])
        (way-BOW).astype("<f8").tofile(settings[-1])
    if getattr(args, "twist_cycles", False):
        settings.append("--twist-cycles")
    if args.recital and not args.shared_bow:
        settings.extend(["--carrier", *map(str, STICK+HOLD)])
    if args.experimental_physics:
        settings.extend(["--opening", args.output/"opening.f64"])
        shell.opening(model[3]).astype("<f8").tofile(settings[-1])
    if performer:
        radii=np.array(gauges(metal))
        performance=cello_player.play(performer,args.output,notes,strokes,fingering,
                                      wires,radii,transfers(notes,strokes),control,bow,
                                      tuning=tuning,place=way,
                                      grip_rehearsal=dynamic,
                                      rolls=rolls(notes) if args.recital else None,
                                      heard=practised_stops() if args.recital and metal is None else None,
                                      closing=HELD if args.recital else None)
        settings.extend(["--fingers",args.output/"returns.f64"])
        print("Prepared both hands,",len(strokes),"bows")
    if args.shared_bow:
        settings.extend(["--shared-bow", *map(str, bow_stations(wires)),
                         "--roll", *map(str, bow_roll(wires))])
    write_inputs(draft)
    if getattr(args, "practise", False):
        practised(args, notes, strokes, control, wires, tuning, settings, draft).astype("<f8").tofile(pressure)
    commands = args.output / "grip-commands.f64" if grip_rehearsal else None
    demands = performance.grip_choices(commands) if dynamic else None
    if args.hand is None and not getattr(args, "practise", False):
        rehearsal = ["--rehearse-grip", commands] if dynamic else ["--rehearse"]
        subprocess.run([args.solver, draft, pressure, *settings, *rehearsal],
                       check=True, timeout=1100)
    # One effort in each frame, the weight on four strings, or both.
    trial = np.frombuffer(pressure.read_bytes(), "<f8").reshape(duration+1, -1)
    practised_loads = trial.shape[1] == 4
    if practised_loads and not performer:
        raise ValueError("Practised weights need the hand that gives them")
    factors = trial if practised_loads else trial[:, 0]
    if not practised_loads:
        apply_hand(control,factors)
    if performer:
        performance.finish(performer,args.output,control,factors,demands=demands)
        if dynamic:
            # These loads are a check only. The independent replay above
            # supplies every control frame sent to the vibrating strings.
            different = np.flatnonzero((control[:, :, 3] != trial[:, 1:]).any(axis=1))
            if different.size:
                raise ValueError(f"Trial and replay grip disagree at {different[0]} ms")
        del performance
        print("Replayed the grip and packed joint histories")
    path = args.output / "controls.f64"
    write_inputs(path)
    probes = args.output / "probes.f32"
    if args.shared_bow or args.recital:
        settings.extend(["--contact-loads", args.output/"contacts.f32"])
    if args.recital:
        settings.extend(["--edge-states", args.output/"cello-edges.bin"])
    if args.experimental_physics:
        settings.extend(["--opening-pressure", args.output/"opening.f32"])
    subprocess.run([args.solver, path, probes, *settings], check=True, timeout=1800)
    print(len(bridge), "modes,", len(notes), "events,", duration, "ms")
    export(args, notes, strokes, bow, wires, whole, written=written, fingering=fingering)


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
    parser.add_argument("--practise", action="store_true",
                        help="Try every start again until its string catches, after what precedes it")
    parser.add_argument("--experimental-physics", action="store_true",
                        help="Use independent edge loads, linings and matched air inertia on either bow")
    parser.add_argument("--twist-cycles", action="store_true",
                        help="Apply material loss per torsional cycle on the long return path")
    parser.add_argument("--shared-bow", action="store_true",
                        help="Roll one bending and stretching hair ribbon across the strings")
    parser.add_argument("--split-ribbon", action="store_true",
                        help="Let either edge lift independently, including with --shared-bow")
    parser.add_argument("--bars", type=int, default=91, choices=range(1, 92))
    args = parser.parse_args()
    args.split_ribbon |= args.experimental_physics
    run(args)
