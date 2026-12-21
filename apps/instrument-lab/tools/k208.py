"""Data preparation and packaging for the Scarlatti study. No microphone input."""
import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
from elastic_section import axial_load, circular_moments, rectangular_rigidity

# Preparation and export both use assertions for the physical checks,
# including same-key returns, PCM range and matching scores across boards.
if not __debug__:
    raise RuntimeError('K.208 requires Python assertions. Disable -O and PYTHONOPTIMIZE.')

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data/instruments'
SCORE = DATA / 'phrases/k208.tsv'
CARD = DATA / 'descriptions/harpsichord/description.tsv'
RATE = 48000
# One line per value, in plucked_bank's input order.
ASSEMBLY_SCALARS = (
    'mesh band pitch_m bridge_height_m tail_margin_m board_h_m bridge_kg_m '
    'rho el er glr nu eta leaf_length_m overlap_m leaf_width_m leaf_thickness_m '
    'leaf_e travel_m clearance_m pad_drag_kg_s wire_bending_loss air_density '
    'sound_speed air_viscosity bridge_ei'
).split()
RIBS = [[y, .035, end, .009, .011] for y, end in
        [(.148,.71),(.306,.52),(.455,.381),(.657,.305),(.859,.244),(1.062,.164)]]


def read(path):
    return rows_of(path.read_text())


def rows_of(text):
    return [s.split() for s in text.splitlines() if s and not s.startswith('#')]


def scalar(pack, name, unit):
    rows = read(ROOT / 'data/matdb/seed-v1' / pack / 'properties.tsv')
    value, = [float(r[4]) for r in rows if r[0] == 'scalar' and r[1] == name and r[5] == unit]
    assert math.isfinite(value) and value > 0
    return value * (1e6 if unit == 'MPa' else 1)


def performance(study=False):
    if not study:
        return cantabile()
    # Player choice. Light agogic lengthening at each cadence, move through
    # the sequences, leave time for ornaments. Beat lengths precede articulation.
    bpm = [54, 54, 53, 56, 52, 53, 53, 51, 52, 53, 55, 52, 47, 45,
           49, 52, 55, 55, 55, 52, 53, 54, 49, 52, 45]
    bars = list(range(14))*2 + list(range(14, 25))*2
    beats = [0.25]
    for j, bar in enumerate(bars):
        for weight in [1.034, 0.977, 0.982, 1.007]:
            beats.append(beats[-1] + 60 * weight / bpm[bar] * (1.012 if j == 49 else 1))

    def clock(tick):
        i, k = divmod(tick, 384)
        return beats[i] + (beats[i+1]-beats[i])*k/384 if k else beats[i]

    notes = [list(map(int, s)) for s in read(SCORE)]
    assert len(notes) == 1078 and notes == sorted(notes)
    result = []
    prior = {}
    for tick, end, key, hand in notes:
        bar = tick//1536
        # Roll the bass upwards a little, letting the upper voice enter last.
        roll = sum(1 for x in reversed(result[-5:]) if x['tick'] == tick and x['hand'] == hand)
        t = clock(tick) + (0.010*roll if hand else 0.015 + 0.006*roll)
        # Allow a full return before restriking, including the written graces.
        prev = prior.get(key)
        if prev is not None:
            t = max(t, prev['on']+0.079)
            prev['off'] = min(prev['off'], t-0.050)
        hold = (clock(end)-clock(tick)) * (0.91 if hand else 1.0)
        # A longer cantabile overlap for the treble, except on short ornaments.
        if not hand and end-tick >= 96:
            hold += 0.039
        q = dict(key=key, hand=hand, tick=tick, bar=bars[bar]+1, playBar=bar+1,
                 on=t, off=t+max(hold, 0.040), rise=0.023 if hold < 0.16 else 0.035)
        prior[key] = q
        result.append(q)
    return sorted(result, key=lambda e: e['on']), beats[-1]+2


def cantabile(*, articulated=False):
    """The player's pulse and fingering. See k208.md for the reading."""
    # Quarter landmarks in seconds on a listening clock, one line per
    # performed bar. Round the start of the bass roll, not the loudest
    # note in it. The free quarters in the two long rests are inferred.
    landmarks = [
        (5.40, 6.63, 7.69, 8.90),
        (10.03, 11.10, 12.23, 13.25),
        (14.48, 15.55, 16.56, 17.60),
        (19.05, 20.29, 21.20, 22.29),
        (23.38, 25.12, 26.13, 27.28),
        (28.60, 29.64, 30.75, 31.86),
        (32.93, 33.95, 35.03, 36.26),
        (37.39, 39.02, 40.67, 41.79),
        (43.32, 44.39, 45.61, 46.66),
        (47.64, 48.75, 49.95, 51.23),
        (52.35, 53.55, 54.55, 55.56),
        (56.95, 58.40, 59.55, 60.68),
        (61.89, 63.27, 64.38, 65.74),
        (68.31, 70.48, 71.28, 72.20),
        (74.06, 75.38, 76.59, 77.85),
        (79.16, 80.20, 81.25, 82.34),
        (83.80, 84.98, 85.99, 87.06),
        (88.57, 89.83, 90.80, 91.87),
        (92.94, 94.80, 95.84, 96.99),
        (98.32, 99.40, 100.55, 101.65),
        (102.95, 103.97, 105.04, 106.33),
        (107.49, 109.05, 110.70, 111.83),
        (113.26, 114.31, 115.49, 116.55),
        (117.56, 118.70, 120.24, 121.82),
        (122.98, 124.11, 125.11, 126.21),
        (127.75, 129.30, 130.42, 131.47),
        (132.53, 133.71, 134.95, 136.35),
        (139.06, 140.24, 141.37, 142.68),
        (143.65, 144.73, 145.77, 146.81),
        (147.70, 148.80, 149.78, 150.75),
        (151.92, 153.02, 153.92, 154.93),
        (155.95, 157.17, 158.22, 159.31),
        (160.39, 161.33, 162.36, 163.48),
        (164.67, 165.99, 166.99, 168.04),
        (169.59, 170.94, 172.16, 173.09),
        (174.37, 175.36, 176.46, 177.78),
        (179.15, 181.37, 184.07, 185.54),
        (186.60, 187.70, 188.83, 189.97),
        (191.36, 193.45, 196.40, 199.10),
        (200.09, 201.33, 202.47, 203.54),
        (204.54, 205.89, 207.12, 208.17),
        (209.45, 210.55, 211.49, 212.45),
        (213.46, 214.65, 215.77, 216.99),
        (218.11, 219.21, 220.37, 221.72),
        (223.04, 224.42, 225.37, 226.49),
        (228.11, 229.48, 230.89, 231.84),
        (233.21, 234.22, 235.29, 236.46),
        (237.80, 239.91, 242.47, 244.07),
        (245.20, 246.36, 248.34, 250.30),
        (252.13, 255.39, 259.80, 261.34),
    ]
    written = list(range(1, 15))*2 + list(range(15, 26))*2
    beats = [round(t - 5.087, 3) for bar in landmarks for t in bar] + [257.90]
    assert len(beats) == 201 and all(a < b for a, b in zip(beats, beats[1:]))

    # Readings shared by both passes. Leave the engraved pitches on disk.
    figures = {
        (4, 0): (66, 68, 69, 68),
        (4, 1): (71, 73, 74, 73),
        (20, 2): (80, 81, 71, 72),
        (20, 3): (None, 75, 76, 69),
        (22, 3): (78, 83, 80, 74),
    }
    # Compare the two hands separately. In 4 the B belongs to the
    # treble alone. In 9 the low G and its octave move up to A.
    bass = {(4, 1, 59): 57, (9, 0, 44): 43, (9, 0, 56): 55,
            (9, 1, 44): 43, (9, 1, 56): 55}

    # Right-hand entrances after the bass, in ms, first time / return.
    # Unmarked entrances follow the division of the local beat below.
    upper = {
        (1, 0): (74, 139), (1, 384): (26, 78), (1, 724): (1185, 1330),
        (1, 768): (675, 731), (1, 1344): (685, 810), (1, 1440): (907, 1080),
        (2, 0): (12, 28), (2, 192): (610, 766),
        (2, 532): (660, 552), (2, 576): (909, 805),
        (2, 916): (535, 573), (2, 960): (774, 806), (2, 1344): (730, 758),
        (3, 0): (97, 37), (3, 192): (630, 650), (3, 768): (116, 124),
        (3, 960): (608, 643), (3, 1152): (115, 150), (3, 1344): (735, 763),
        (4, 0): (180, 166), (4, 96): (570, 580),
        (4, 192): (837, 840), (4, 288): (1060, 1080),
        (4, 384): (86, 96), (4, 480): (304, 355), (4, 576): (515, 553),
        (4, 672): (735, 798), (4, 768): (111, 88), (4, 864): (375, 390),
        (4, 960): (630, 658), (4, 1056): (862, 888),
        (4, 1152): (18, 35), (4, 1248): (240, 296),
        (4, 1344): (505, 547), (4, 1440): (718, 782),
        (5, 0): (138, 155), (5, 48): (272, 291), (5, 96): (422, 431),
        (5, 576): (520, 566), (5, 960): (500, 546), (5, 1440): (1105, 1120),
        (6, 0): (105, 125), (6, 576): (677, 655), (6, 672): (965, 995),
        (6, 768): (135, 115), (6, 864): (364, 322),
        (6, 1344): (520, 653), (6, 1440): (841, 996),
        (7, 96): (220, 216), (7, 192): (498, 481),
        (7, 768): (88, 198), (7, 864): (540, 637), (7, 960): (815, 892),
        (7, 1056): (1040, 1121), (7, 1152): (60, 68),
        (8, 0): (215, 202), (8, 48): (335, 338), (8, 96): (488, 483),
        (8, 576): (748, 747), (8, 1344): (674, 797),
        (8, 864): (295, 323), (8, 960): (570, 616),
        (9, 96): (304, 253), (9, 192): (556, 491), (9, 576): (670, 661),
        (9, 864): (297, 255), (9, 960): (536, 522), (9, 1344): (492, 531),
        (10, 96): (330, 390), (10, 192): (615, 675), (10, 576): (590, 805),
        (10, 864): (377, 520), (10, 960): (757, 961), (10, 1056): (1080, 1301),
        (11, 96): (246, 230), (11, 192): (534, 510), (11, 288): (884, 841),
        (12, 0): (236, 257), (12, 96): (663, 696), (12, 192): (972, 998), (12, 288): (1231, 1282),
        (12, 864): (319, 242), (12, 1056): (901, 792),
        (13, 96): (660, 501), (13, 192): (922, 756), (13, 288): (1194, 1006),
        (13, 384): (143, 113), (13, 480): (431, 368), (13, 576): (675, 676),
        (13, 672): (917, 1120), (13, 768): (142, 145), (14, 0): (154, 130),
        (15, 384): (12, 6), (15, 1344): (462, 515), (15, 1440): (652, 727),
        (16, 0): (6, 0), (16, 192): (598, 858),
        (16, 480): (315, 360), (16, 576): (566, 712), (16, 672): (750, 991),
        (16, 864): (220, 296), (16, 960): (480, 542), (16, 1056): (719, 780),
        (16, 1248): (260, 264),
        # Repeat C sharp promptly. Leave the wider interval for B.
        (16, 1344): (541, 569), (16, 1440): (876, 1038),
        (17, 384): (28, 8), (17, 768): (87, 67), (17, 1152): (16, 46),
        # The thumb comes back promptly after the first and third high G.
        # Let the octave open out more on the return.
        (17, 480): (246, 269), (17, 576): (492, 512), (17, 672): (704, 744),
        (17, 1056): (783, 759), (17, 1248): (273, 289),
        (17, 1344): (504, 550), (17, 1440): (742, 799),
        (18, 0): (128, 193), (18, 96): (490, 515), (18, 192): (787, 773),
        (18, 288): (1003, 1006), (18, 384): (92, 125),
        (18, 480): (411, 482), (18, 576): (655, 715), (18, 672): (887, 962),
        (18, 768): (137, 186), (18, 864): (417, 519), (18, 960): (658, 793),
        (18, 1056): (869, 1017), (18, 1152): (66, 67),
        (18, 1344): (580, 610), (18, 1440): (826, 856),
        (19, 96): (286, 415), (19, 192): (521, 702), (19, 288): (742, 925),
        (19, 384): (58, 67), (19, 480): (371, 332), (19, 576): (618, 632),
        (19, 672): (852, 972), (19, 768): (161, 287), (19, 864): (419, 602),
        (19, 960): (642, 860), (19, 1248): (287, 268),
        (19, 1344): (540, 587), (19, 1440): (844, 942),
        (20, 0): (138, 188), (20, 96): (457, 583), (20, 192): (785, 860),
        (20, 864): (325, 377),
        (20, 1248): (360, 338), (20, 1344): (672, 691), (20, 1440): (1050, 1094),
        (21, 96): (519, 548), (21, 192): (874, 881), (21, 288): (1164, 1182),
        (21, 384): (102, 83), (21, 480): (320, 345), (21, 576): (607, 657),
        (21, 1248): (374, 375), (21, 1344): (669, 653),
        (22, 480): (322, 315), (22, 576): (595, 593),
        (22, 768): (162, 117), (22, 864): (548, 450),
        (22, 960): (848, 713), (22, 1056): (1106, 978),
        (22, 1152): (45, 109), (22, 1248): (330, 379),
        (22, 1344): (621, 668), (22, 1440): (960, 968),
        (23, 0): (375, 407), (23, 192): (1285, 1100), (23, 240): (1620, 1480),
        (23, 288): (1825, 1685), (23, 336): (1974, 1840), (23, 373): (2118, 1975),
        (23, 864): (617, 712), (23, 960): (937, 1044), (23, 1056): (1226, 1347),
        (24, 480): (281, 326), (24, 576): (556, 649), (24, 672): (803, 1105),
        (24, 864): (313, 898), (24, 960): (650, 1360), (24, 1056): (940, 1690),
        (24, 1152): (108, 102), (24, 1248): (346, 416),
        (24, 1344): (655, 799), (24, 1440): (1190, 1600),
        (25, 0): (375, 1110), (25, 192): (1130, 2325), (25, 240): (1505, 2670),
        (25, 288): (1705, 2845), (25, 336): (1850, 3010), (25, 360): (1986, 3140),
        (25, 768): (143, 168),
    }

    # Milliseconds from the listening landmark, in key order. A negative
    # offset anticipates the pulse. In 8 the second dyad waits for the
    # treble to settle. In 9 the thumb can precede the lower octave.
    fans = {
        (3, 0): ((0, 54), (-25, 18)),
        (3, 1): ((62, 65), (0, 18)),
        (4, 3): ((-45, 0), (0, 68)),
        (5, 3): ((0, 51), (0, 110)),
        (6, 1): ((0, 4), (0, 32)),
        (6, 2): ((0, 94), (0, 96)),
        (6, 3): ((0, 1), (0, 68)),
        (7, 0): ((0, 8), (0, 0)),
        (7, 1): ((0, 0), (0, 6)),
        (7, 2): ((-46, -8, 33), (0, 74, 136)),
        (7, 3): ((0, 27, 51), (0, 34, 91)),
        (8, 0): ((0, 105), (0, 110)),
        (8, 1): ((63, 74), (70, 75)),
        (8, 3): ((0, 4), (0, 0)),
        (9, 0): ((0, 38), (-27, -16)),
        (9, 1): ((65, 60), (19, 12)),
        (9, 3): ((0, 12, 18), (0, 0, 5)),
        (10, 1): ((0, 12, 42), (0, 46, 112)),
        (10, 2): ((0, 22), (0, 4)),
        (10, 3): ((0, 39, 53), (0, 52, 79)),
        (11, 0): ((0, 6), (0, 5)),
        (11, 1): ((0, 5), (0, 21)),
        (12, 0): ((0, 110), (0, 120)),
        (12, 1): ((62, 62), (0, 4)),
        (12, 2): ((0, 64), (-45, 11)),
        (12, 3): ((0, 5), (0, 0)),
        (13, 3): ((0, 182, 284, 260), (0, 227, 336, 325)),
        (16, 2): ((0, 2), (0, 0)),
        (16, 3): ((0, 0), (0, 4)),
        (17, 0): ((0, 0), (0, 23)),
        (17, 1): ((0, 18), (0, 4)),
        (17, 3): ((0, 13), (0, 27)),
        (18, 2): ((0, 64, 128), (0, 83, 120)),
        (18, 3): ((0, 34), (0, 36)),
        (19, 0): ((-51, 2), (0, 52)),
        (19, 2): ((0, 59, 108), (0, 98, 154)),
        (19, 3): ((0, 31, 42), (0, 0, 5)),
        (20, 1): ((0, 0), (0, 7)),
        (20, 2): ((0, 60, 68), (0, 48, 96)),
        (20, 3): ((0, 51, 102), (0, 47, 98)),
        (21, 0): ((0, 35), (0, 72)),
        (21, 2): ((0, 16), (0, 4)),
        (22, 0): ((-34, -9), (0, 23)),
        (23, 0): ((0, 120, 238), (0, 118, 246)),
        (23, 1): ((0, 108), (0, 114)),
        (23, 2): ((0, 112), (0, 104)),
        (24, 0): ((0, 54), (0, 72)),
        (24, 3): ((0, 51), (0, 17)),
        (25, 0): ((0, 105, 227), (0, 161, 315)),
        (25, 1): ((0, 115), (0, 126)),
    }
    result = []
    notes = [list(map(int, row)) for row in read(SCORE)]
    assert len(notes) == 1078 and notes == sorted(notes)
    for tick, end, key, hand in notes:
        j, local = divmod(tick, 1536)
        bar = written[j]
        again = 14 <= j < 28 or j >= 39
        beat, sub = divmod(local, 384)
        i = j*4 + beat
        base = beats[i]
        quarter = beats[i+1] - base
        if hand:
            if bar == 14 and key == 56:
                continue  # open E octave, without the edition's optional third
            key = bass.get((bar, beat, key), key)
            roll = sum(x['tick'] == tick and x['hand'] for x in result[-5:])
            fan = fans.get((bar, beat))
            spacing = ((72, 62, 48, 68) if again else (83, 56, 64, 51))[beat]
            delay = fan[again][roll] if fan else roll * spacing
            if j == 14 and beat == 0:
                delay = 85
            if j == 14 and beat == 1:
                delay = 84
            if j == 1 and beat == 1:
                delay = 65
            if bar == 16 and not beat and again:
                delay = 118
            rise = (.037, .031, .034, .029)[beat] - .002*roll
            if again:
                rise -= .002 if beat < 2 else -.002
            gap = bass_lift(bar, again, beat, roll)
            if bar == 14:
                gap = quarter - (3.58 if again else 2.07) + .061*roll
            if bar == 25 and beat == 1:
                # Air under the last B before the low octave.
                gap = quarter - (1.76 if again else 1.43) + .085*roll
            if bar == 25 and beat == 2:
                gap = quarter - (3.04 if again else 2.47)
            off = base + quarter - gap
        else:
            # A shake is one gesture. Give its fingers their own clock
            # below, including the attached notes on either side.
            if ((bar, beat) in ((11, 3), (13, 3), (23, 1)) or
                    (bar == 15 and 757 <= local <= 1152) or
                    (bar == 25 and 373 <= local < 768)):
                continue
            if (bar, local) == (18, 768):
                key = 74  # the third beat falls to D above the F in the bass
            if (bar, beat) in figures:
                key = figures[bar, beat][sub//96]
                assert key is not None and sub % 96 == 0
            if (bar, local) in upper:
                delay = upper[bar, local][again]
            else:
                # Group the sixteenths toward the next bass. On the
                # repeat let the intervening lower voice arrive earlier.
                divisions = ((.114, .286, .545, .791) if again else
                             (.147, .310, .562, .808))
                if bar in (6, 7, 9, 10, 11, 12, 16, 21, 22, 24) and sub:
                    divisions = (.0, .262, .523, .768) if beat % 2 else (.0, .282, .542, .797)
                delay = round(1000*quarter*divisions[sub//96])
                if bar in (17, 18, 19) and not sub:
                    delay = (108, 133, 88, 96)[beat] + (25 if again else 0)
            if bar == 13 and local == 768 and key == 68:
                delay += 40
            rise = .035 if end-tick > 96 else .029 if not sub else .026
            rise += (.002 if key >= 77 else 0.) + (-.003 if again else .001)
            # Horizontal phrasing is set after the entrances have been
            # placed. Simultaneous right-hand notes share a destination.
            off = base + quarter
            if bar == 14:
                off = base + (3.64 if again else 2.01)
            if bar == 25 and beat == 2:
                off = base + (2.93 if again else 2.38)
        result.append(dict(key=key, hand=hand, tick=tick, bar=bar, playBar=j+1,
                           on=base+delay/1000, off=off, rise=rise))

    ornaments(result, beats, written, articulated)
    # Finger releases relative to the next treble attack, in ms. Positive
    # keeps a voice sounding underneath its neighbour. Sing through the
    # F sharp into E, then leave a breath before the change of bass.
    # The returning B has two extra passing notes on the way to F sharp.
    treble_overlap_ms = {
        1: {0: 45, 384: -69, 724: 180, 768: -51, 1344: 4, 1440: -65},
        2: {0: 273, 192: 9, 532: -54, 576: 6, 916: -49, 960: 123},
        # Gather the two rising groups, clear the leap up to A, then
        # hold the head of the descending figure over the moving line.
        4: {0: 218, 96: 82, 192: -48, 288: -61, 384: 63, 480: -47,
            576: -70, 672: -134, 768: 162, 960: 42, 1056: -49,
            1152: 295, 1248: 183, 1344: 57},
        7: {96: -84, 192: -91, 768: 215, 864: 30, 960: 79, 1056: -45,
            1152: 142, 1248: -50, 1344: 91},
    }
    melody = sorted((q for q in result if not q['hand']), key=lambda q:q['on'])
    for e, following in zip(melody, melody[1:]):
        if 'gesture' in e:
            continue
        bar, local = e['bar'], e['tick'] % 1536
        if bar == 14 or (bar == 25 and local == 768):
            continue
        if bar == 13 and local == 768:
            e['off'] = beats[4*(e['playBar']-1)+3] + (.115 if e['key'] == 64 else .198)
            continue
        # Separate repeated notes *before* the mechanical return guard.
        # Its 51 ms minimum leaves very little time for the pad to act.
        if following['key'] == e['key']:
            gap = {13: 82, 16: 92, 18: 100, 19: 95, 20: 78,
                   21: 89, 22: 96}.get(bar, 80)
            e['off'] = following['on'] - gap / 1000
            continue
        step = abs(e['key'] - following['key'])
        overlap = .028 if following['on'] - e['on'] < .24 else .068
        if step <= 2:
            # Start lifting before the next key. The jack still has to
            # fall to the wire, and damping takes time after contact.
            overlap = -.026 if step == 1 else -.012
        if bar in (5, 8) and local == 96:
            e['off'] = beats[4*(e['playBar']-1)+1] - .074
            continue
        if e['playBar'] == 16 and local == 0:
            overlap = .068  # clear B for the added D–E
        elif bar in treble_overlap_ms and local in treble_overlap_ms[bar]:
            overlap = treble_overlap_ms[bar][local] / 1000
        elif bar == 17 or (bar == 18 and local < 384):
            # Sustain the top of the broken chord while the thumb
            # releases the low G early to reach back up to C sharp.
            overlap = {70: .360, 73: .139, 76: .124, 79: .596, 67: -.068}[e['key']]
        elif bar in (18, 19) and e['key'] == 74 and following['key'] == 65:
            overlap = .320
        elif bar in (18, 19) and step <= 2:
            overlap = -.036 if step == 1 else -.021
        elif step > 2 and bar in (4, 7, 16, 20, 22, 24) and e['key'] >= 76:
            overlap = .172
        if bar in (2, 3, 4, 7, 11, 12, 22, 24) and following['bar'] != bar:
            overlap = -.064
        e['off'] = following['on'] + overlap
    return seat_fingers(result)


def bass_lift(bar, again, beat, roll):
    """Key release lead in seconds. The table uses ms. Negative carries over.

    Each row is a performed phrase. Allow the low note to carry through
    a change of harmony, and give a repeated note its own space. Inside
    fingers release in a group rather than peeling off 59 ms per finger.
    The special final holds and the walk into the repeat are set separately.
    """
    lifts = {
        1: ((89, 72, 76, 24), (114, 96, 85, 14)),
        2: ((86, 113, 102, 81), (132, 82, 76, 104)),
        3: ((18, 67, 74, 49), (32, 85, 92, 141)),
        4: ((115, -34, 82, 42), (132, 4, 90, 71)),
        5: ((-78, 75, 64, 35), (-42, 80, 71, 23)),
        6: ((92, -25, 78, 0), (69, -16, 89, 8)),
        7: ((84, 13, 62, 12), (72, 46, 86, 22)),
        8: ((40, -38, 115, 30), (36, -27, 109, 14)),
        9: ((86, -55, 58, 18), (98, -34, 80, 21)),
        10: ((103, -48, 85, 3), (94, -29, 120, 54)),
        11: ((-24, -35, 115, 43), (-8, -57, 165, 92)),
        12: ((55, -22, 67, 11), (68, 26, 142, 88)),
        13: ((-66, -22, 98, 54), (-54, -15, 146, 79)),
        15: ((-174, -18, -36, 18), (-174, -13, -57, 7)),
        16: ((114, 0, 77, 42), (85, 36, 72, 29)),
        17: ((68, -52, 128, 5), (91, -45, 142, 25)),
        18: ((93, 74, 64, -6), (89, 68, 114, 5)),
        19: ((90, -48, 78, -59), (101, -31, 69, -42)),
        20: ((70, -53, 60, 3), (134, -28, 82, 28)),
        21: ((114, -18, 70, 22), (96, -12, 92, 14)),
        22: ((75, 98, 72, -35), (126, 106, 79, -23)),
        23: ((0, 45, 128, -40), (0, 38, 157, -15)),
        24: ((83, -35, 26, 18), (88, -42, -38, 42)),
        25: ((0, 0, 0, 0), (0, 0, 0, 0)),
    }
    if bar == 14:
        return 0.  # the caller times the final octave from its attack
    inner = (17 if again else 23) if roll else 0
    return (lifts[bar][again][beat]+inner)/1000


def ornaments(result, beats, written, articulated=False):
    """Entrance times and fingers in the performing edition, in milliseconds."""
    def play(j, beat, ms, key, duration, rise, hand=0, tag='turn'):
        i = j*4 + beat
        t = beats[i] + ms/1000
        k = min(383, round(.384*ms/(beats[i+1]-beats[i])))
        e = dict(key=key, hand=hand, tick=j*1536+beat*384+k,
                 bar=written[j], playBar=j+1, on=t, off=t+duration/1000, rise=rise/1000)
        if tag:
            e['gesture'] = tag
        result.append(e)

    # Missing attacks in the repeat and two written ties that are
    # rearticulated. Seat these fingers with the rest of the melody.
    play(15, 0, 530, 74, 102, 29, tag=None)
    play(15, 0, 632, 76, 134, 25, tag=None)
    for j in (32, 43):
        play(j, 0, 78 if j == 32 else 111, 74, 224, 32, tag=None)
    for j in (35, 46):
        play(j, 1, 55, 76, 215, 32, tag=None)
    for j, beat, at, key in ((42, 1, 668, 79), (42, 3, 525, 77),
                             (43, 1, 563, 77), (43, 3, 535, 79)):
        play(j, beat, at, key, 71, 23, tag=None)
    # Only on the last traversal the high A sounds again at the
    # top of the roll, before the thumb answers an octave below.
    play(49, 0, 510, 81, 516, 32, tag=None)

    # An answering E inside the roll, then a held D sharp. The sharp's
    # partials persist under the upper shake without a series of attacks.
    for j, offsets in (
        (12, [394, 535, 706, 853, 981, 1086, 1180, 1266, 1330, 1406, 1608, 1819, 2135]),
        (26, [455, 584, 784, 919, 1029, 1141, 1220, 1305, 1378, 1444, 1504, 1560, 1621, 1834, 2168]),
    ):
        if articulated and j == 12:
            # Keep the D sharp down through one more F sharp–G sharp
            # before the broadening last F sharp of the first statement.
            offsets[-3:-3] = [1470, 1530]
        play(j, 3, 100 if j == 12 else 124, 52, 812, 33, 1, 'roll')
        play(j, 3, offsets[0], 63, offsets[-2]-offsets[0]-86, 36)
        for n, at in enumerate(offsets[:-2]):
            lead = 19 if n == 0 else 0
            lift = 26 if n % 2 else 35
            play(j, 3, at + lead, (66, 68)[n % 2],
                 max(41, offsets[n+1]-at-lead-lift), 34 if n < 2 else 26)
        play(j, 3, offsets[-2], 64, 338, 32)
        play(j, 3, offsets[-1], 66, 388, 32)

    # Approach and resolution belong to the turn. Reserve time for a
    # sustained B before leaving the shake, especially in 23. In 15 the
    # last B rings into beat four, across the change of bass.
    def turn(j, beat, keys, times, until):
        assert len(keys) == len(times)
        for n, (at, key, end) in enumerate(zip(times, keys, times[1:]+[until])):
            rise = 34 if n == 0 else 31 if n >= len(keys)-2 else (24, 29, 26)[n % 3]
            # Finger lift starts the 30 ms key return. The falling jack
            # determines when the pad actually reaches the wire.
            overlap = 26 if n % 2 else 17
            if beat == 3 and n < len(keys)-2:
                overlap = -35 if key == 68 else -54
            if written[j] in (23, 25):
                # Lift the leading A. Bring the alternating fingers
                # closer together as the shake gathers speed.
                if n == 0:
                    overlap = -64 if written[j] == 25 else -54
                elif n == len(keys)-3:
                    overlap = 9 if written[j] == 25 else -24
                elif 2 <= n < len(keys)-3 and end-at < 200:
                    overlap = -9 if key == 71 else -4
            elif key in (71, 73) and n >= 2 and end-at < 200:
                overlap = -34 if key == 71 else -20
            play(j, beat, at, key, max(41, end-at+overlap), rise)

    turn(10, 3, [68, 66]*4+[64, 66], [180, 390, 529, 644, 737, 806, 866, 924, 1065, 1250], 1510)
    turn(24, 3, [68, 66]*5+[64, 66],
         [198, 437, 544, 639, 742, 824, 904, 977, 1036, 1108, 1190, 1398], 1660)
    turn(28, 2, [70, 71]+[73, 71]*4, [135, 309, 454, 564, 655, 735, 806, 875, 945, 1023], 1490)
    if articulated:
        # The second dip into B catches its breath before the bass E.
        turn(39, 2, [70, 71]+[73, 71]*3, [85, 309, 482, 599, 704, 811, 983, 1105], 1565)
    else:
        turn(39, 2, [70, 71]+[73, 71]*4, [85, 309, 482, 599, 704, 799, 876, 955, 1040, 1125], 1565)
    turn(36, 1, [69, 71]+[73, 71]*5+[69, 68],
         [258, 538, 746, 896, 1048, 1160, 1253, 1339, 1412, 1480, 1552, 1637, 2230, 2472], 2875)
    if articulated:
        # One more C sharp on the return. Land on B before the A–G sharp.
        turn(47, 1, [69, 71]+[73, 71]*6+[69, 68],
             [236, 441, 608, 718, 827, 916, 1004, 1068, 1130, 1227, 1281, 1373, 1422, 1509, 2002, 2265], 2730)
    else:
        turn(47, 1, [69, 71]+[73, 71]*5+[69, 68],
             [236, 441, 608, 718, 827, 916, 1004, 1086, 1150, 1227, 1281, 1362, 2002, 2265], 2730)
    # Carry B just past the low A, releasing before the high A speaks.
    turn(38, 1, [69, 71]+[73, 71]*6+[69, 71],
         [280, 520, 742, 885, 1040, 1149, 1243, 1326, 1403, 1468, 1534, 1612, 1704, 1806, 1912, 2260], 2982)
    turn(49, 1, [69, 71]+[73, 71]*8+[69, 71],
         [275, 545, 751, 930, 1087, 1217, 1320, 1415, 1498, 1579, 1652, 1723, 1794,
          1868, 1943, 2034, 2144, 2270, 2450, 3100], 4442)

    # Walk down to the tonic only at the first repeat. Fill the A octaves
    # with the left thumb, which can reach the top of the fifth finger's span.
    for beat, at, key, hold, rise in [(1, 0, 54, 764, 38), (2, 0, 52, 866, 35),
                                      (3, 0, 50, 329, 26), (3, 295, 49, 1176, 32),
                                      (3, 1540, 47, 316, 27)]:
        play(13, beat, at, key, hold, rise, 1, 'descent')
    play(14, 0, 0, 45, 1180, 34, 1, 'descent')
    for j in (38, 49):
        play(j, 2, 62 if j == 38 else 75, 57, 2380 if j == 38 else 2970, 32, 1, 'roll')


def seat_fingers(result):
    """Enforce same-key returns across both voices and release overholds
    that would require spanning more than an octave or a sixth finger."""
    prior, hands = {}, [[],[]]
    for e in sorted(result,key=lambda x:x['on']):
        key = e['key']
        prev = prior.get(key)
        if prev:
            e['on'] = max(e['on'],prev['on']+max(.041,prev['rise']+.003)+.051)
            prev['off'] = min(prev['off'],e['on']-.051)
        prior[key] = e
        e['off'] = max(e['off'],e['on']+max(.041,e['rise']+.003))
        held = hands[e['hand']]
        held[:] = [q for q in held if q['off']>e['on']]
        while len(held)>=5 or any(abs(q['key']-key)>12 for q in held):
            distant=[q for q in held if abs(q['key']-key)>12]
            q = (distant or held)[0]
            q['off']=max(q['on']+max(.041,q['rise']+.003),e['on']-.024)
            held.remove(q)
        held.append(e)
    for e in result:
        down=[q['key'] for q in result if q['hand']==e['hand'] and q['on']<=e['on']<q['off']]
        assert len(down)<=5 and max(down)-min(down)<=12 and len(set(down))==len(down)
    return sorted(result,key=lambda e:e['on']),max(x['off'] for x in result)+3.


def scale(key):
    # Taskin 1786, V&A 1121–1869, catalogue p.100. Extend the last
    # interval by two semitones. Interpolate log length and nut distance.
    anchors = [(36,1390,122), (48,1044,102), (60,653,81),
               (72,345,61), (84,172,41), (89,125,35)]
    for (a, x, r), (b, y, s) in zip(anchors, anchors[1:]):
        if key <= b or b == 89:
            f = (key-a)/(b-a)
            return .001*x*(y/x)**f, .001*(r+(s-r)*f)
    raise ValueError(key)


def strokes(notes, card):
    """Wire, start and lift samples, and rise duration in samples."""
    for e in notes:
        first = int(e['key'] - card['first_key']) * card['ranks']
        on, off, rise = (round(RATE * e[k]) for k in ('on', 'off', 'rise'))
        for rank in range(card['ranks']):
            yield first + rank, on, off, rise


def prepare(out, wood, mesh, band, ranks, study, flexible, stagger=False, tall_bridge=False,
            hands=False, player=None, wrists=False, escapement=False):
    if (player or wrists or escapement) and not hands:
        raise ValueError('A saved fingering, moving wrists or escapement need --hands')
    if hands and (ranks != 2 or study):
        raise ValueError('The hand reading uses the two-register cantabile score')
    p = {k: float(v) for k, v in read(CARD)}
    if tall_bridge:
        # Uniform rectangular section at the midpoints of the Skokloster
        # 8-foot ranges (Gerrard 2024, p. 49, see k208.md). Preserve the
        # card's effective wood density. The alloy replaces it below.
        density = p['bridge_kg_m'] / (p['bridge_width_m'] * p['bridge_height_m'])
        p.update(bridge_width_m=.01125, bridge_height_m=.01825)
        p['bridge_kg_m'] = density * p['bridge_width_m'] * p['bridge_height_m']
    if stagger:
        # The staggered registers are an alternative builder's setting.
        # Only clearance changes. Release times still emerge from contact.
        p['stagger_m'] = .00066
    p.update(mesh=mesh, band=band, ranks=ranks)
    metal = None
    ribs = RIBS
    ratio = 1.
    if wood == 'gold-14k-px0314':
        # Same alloy card and wire strength criterion as the gold cello. Shorten
        # the speaking scale to a fifth above the ordinary scale before
        # retensioning. Changing gauge alone barely changes axial stress.
        from elastic_alloy import yellow_gold
        metal = yellow_gold()
        ratio = 2/3
        ribs = [[ratio*y, *rest] for y,*rest in RIBS]
        # 100 mm folded tube, 11 x 4 mm outside, 0.16 mm wall.
        follower = metal.density*.10*(.011*.004-(.011-.00032)*(.004-.00032))
        p.update(rho=metal.density, el=metal.young, er=1., glr=metal.shear/metal.young,
                 nu=metal.poisson, eta=metal.loss, leaf_e=metal.young,
                 wire_bending_loss=metal.loss, bridge_modulus_pa=metal.young,
                 bridge_kg_m=metal.density*p['bridge_width_m']*p['bridge_height_m'],
                 register_gap_m=p['register_gap_m']*ratio, vent_y=.553*ratio,
                 follower_kg=follower, proof_pa=min(metal.proof,metal.ultimate),
                 leaf_thickness_m=.000065, leaf_tip_m=.000061, second_ratio=.96,
                 leaf_width_m=.006, scale_ratio=ratio)
    else:
        woodpack = wood+'-fpl-gtr282'
        loss = wood+('-loss' if wood == 'spruce-sitka' else '')+'-bremaud2012'
        p.update(rho=scalar(woodpack, 'density-12pct', 'kg/m3'),
                 el=scalar(woodpack, 'young-modulus-longitudinal', 'MPa'),
                 er=scalar(woodpack, 'er-over-el', '1'), glr=scalar(woodpack, 'glr-over-el', '1'),
                 nu=scalar(woodpack, 'nu-lr', '1'), eta=scalar(loss, 'loss-factor-longitudinal', '1'),
                 leaf_e=scalar('ensinger-tecaform-ad-natural', 'flexural-modulus', 'MPa'),
                 leaf_bass_m=.00037, leaf_tip_m=.000505, second_ratio=.92)
    n = int(p['last_key']-p['first_key'])+1
    wires = []
    for i in range(n):
        key = int(p['first_key'])+i
        length, pluck = scale(key)
        brass = not metal and key < 55
        if metal:
            rho, young = metal.density, metal.young
            length *= ratio
            pluck *= ratio
        else:
            pack = 'brass-cartridge-c26000-mil-hdbk-698a' if brass else 'music-wire-spring-moduli-fuchs-1968'
            rho = scalar(pack, 'density', 'kg/m3') if brass else 7850.
            young = scalar(pack, 'young-modulus', 'MPa')
        diameter = .001*next(d for lo,d in [(79,.20),(70,.23),(61,.26),
                             (49,.29),(43,.33),(40,.37),(38,.42),(36,.47)] if key>=lo)
        area, second = circular_moments(diameter)
        mu, ei = area*rho, second*young
        ratio_to_a = 2**((key-69)/12)
        tension = axial_load(length,mu,ei,2*length*p['concert_hz']*ratio_to_a)
        assert 5 < tension < 300 and 0 < pluck < length
        for rank in range(ranks):
            # Pin the second rank to the same bridge curve as the first.
            along = key + rank*p['choir_spacing_m']/p['pitch_m']
            length = scale(along)[0]*ratio
            tension = axial_load(length,mu,ei,2*length*p['concert_hz']*ratio_to_a)
            if metal and not 0 < tension < area*p['proof_pa']:
                raise ValueError(f'Gold wire above proof stress on key {key}')
            x = (i+3)*p['pitch_m'] + rank*p['choir_spacing_m']
            fraction = (x-3*p['pitch_m']) / ((n-1)*p['pitch_m']+(ranks-1)*p['choir_spacing_m'])
            h = p['leaf_thickness_m'] if metal else p['leaf_bass_m']
            thickness = (h+(p['leaf_tip_m']-h)*fraction)*(p['second_ratio'] if rank else 1.)
            arm = p['pivot_to_nut_m']+pluck
            lift = p['travel_m']*(arm-rank*p['register_gap_m'])/arm
            # Regulate the two quill edges level at half dip. The key
            # moves them different distances before and after that point.
            base = p['clearance_m']+.5*(lift-p['travel_m'])
            wires.append(dict(key=key, x=x, overlap=p['overlap_m']*diameter/.00029,
                              lift=lift,
                              thickness=thickness,
                              length=length, diameter=diameter, mu=mu, ei=ei, tension=tension,
                              brass=brass, pluck=pluck-rank*p['register_gap_m'],
                              clearance=base+rank*p['stagger_m']))
    if hands:
        import k208_touch
        saved = None
        if player:
            with gzip.open(player) as stream:
                saved = json.load(stream)
        # The original finger study predates the alternative ornaments.
        edition = k208_touch.EDITION if saved is None else saved.get('edition')
        if edition not in (None, k208_touch.EDITION):
            raise ValueError('Unknown finger edition')
        notes, seconds = cantabile(articulated=edition is not None)
    else:
        notes, seconds = performance(study)
    p['bridge_ei'] = 0. if flexible else rectangular_rigidity(
        p['bridge_width_m'], p['bridge_height_m'], p['bridge_modulus_pa'])
    extras = {}
    if hands:
        extras, commands = k208_touch.perform(p, wires, notes, saved)
        backing = None
        if escapement or (saved and 'action' in saved):
            extras['action'] = k208_touch.regulation(p)
        if wrists or 'action' in extras or (saved and 'arm' in saved):
            backing = k208_touch.supports(p, notes)
            extras['arm'] = backing['arm']
        if edition:
            extras['edition'] = edition
    out.mkdir(parents=True, exist_ok=True)
    with (out/'assembly.txt').open('x') as f:
        print(len(wires), len(notes)*ranks, round(seconds*RATE), file=f)
        for name in ASSEMBLY_SCALARS:
            print(p[name], file=f)
        for w in wires:
            print(*(w[k] for k in ['x','length','diameter','mu','ei','tension','pluck','clearance']), file=f)
        for stroke in strokes(notes, p):
            print(*stroke, file=f)
        for rib in ribs:
            print(*rib,file=f)
        if metal:
            print('mechanism',*(p[k] for k in ('rho','el','eta','follower_kg','vent_y',
                  'leaf_thickness_m','leaf_tip_m','second_ratio','proof_pa')), file=f)
        else:
            # Use the solver's maple rail, jack mass and vent position.
            # The maximum float selects the legacy fixed taper. Reserve
            # its finite predecessor for a custom voicing without a common
            # proof limit (wood, steel, brass and acetal are distinct).
            unbounded = math.nextafter(math.nextafter(math.inf, 0.), 0.)
            print('mechanism', 705.6, 13.86e9, .0109, .004, .553, p['leaf_bass_m'],
                  p['leaf_tip_m'], p['second_ratio'], unbounded, file=f)
        print('geometry',*(p[k] for k in ('pivot_to_nut_m','hinge_m','overhang_m','lid_rad')),file=f)
        if hands:
            k208_touch.mechanism(f, p, commands, backing, extras.get('action'))
    with (out/'layout.json').open('x') as f:
        json.dump(dict(card=p, wood=wood, wires=wires, events=notes, rate=RATE,ribs=ribs,
                       seconds=seconds, **extras), f, separators=(',',':'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(directory):
    files = {'layout.json','assembly.txt','pressure.f32','action.f32',
             'escapes.tsv','frames.f32','nodes.tsv','air.f32','exchange.f32',
             'shapes.f32','radiation.f32','chamber.f32',
             'cycles.f32','player.f32','chamber-seat.f32','dry.f64','echo.f32','contact.f32'}
    manifest = (directory/'take.sha256').read_bytes()
    rows = rows_of(manifest.decode())
    signed = {name: sha for sha, name in rows}
    if 'touch.f32' in signed:
        files.add('touch.f32')
    if 'backing.f32' in signed:
        files.add('backing.f32')
    if 'flyback.f32' in signed:
        files.update(('flyback.f32','pivot.f32'))
    if signed.keys() != files or len(rows) != len(files):
        raise ValueError('incomplete solve')
    # Keep exactly the bytes that passed verification. Reopening 1.7 GB
    # per performance from removable storage also risks mixing two solves
    # if the path changes between verification and quantisation.
    data = {}
    for name, sha in signed.items():
        blob = (directory/name).read_bytes()
        if digest(blob) != sha:
            raise ValueError(f'{directory}/{name} belongs to another solve')
        if name != 'player.f32':  # already propagated to chamber-seat
            data[name] = blob
    return digest(manifest), data


def wavefronts(raw, info, total):
    """Undo both moving-end lifts on 49 spatial stations of each string.

    The first 16 ms at 2 kHz is an inspection of saved positions. There
    is no interpolation from key travel and no audio reconstruction.
    """
    import numpy as np
    from elastic_alloy import moving_support_basis, moving_support_field
    cursor = 0
    wave = np.zeros((total,33,2,49),'<i2')
    valid = np.zeros((total,33),bool)
    lookup = {}
    u = np.linspace(0,1,49)
    while cursor < len(raw):
        event, tick, far, turn, near, size = raw[cursor:cursor+6]
        cursor += 6
        i,k,n = int(event), int(tick), int(size)
        assert 0<=i<total and 0<=k<=768 and k%6==0 and 0<n<=512
        q = raw[cursor:cursor+2*n].reshape(2,n)
        cursor += 2*n
        if k%24:
            continue
        wi = 2*(info['events'][i//2]['key']-int(info['card']['first_key']))+i%2
        if (wi, n) not in lookup:
            w = info['wires'][wi]
            lookup[wi, n] = moving_support_basis(w['mu']*w['length'], n, u)
        y = moving_support_field(lookup[wi, n], q, [near, 0], [far, turn])
        codes = np.rint(y*2e6)
        assert abs(codes).max()<32768 and not valid[i,k//24]
        wave[i,k//24] = codes.astype('<i2')
        valid[i,k//24] = True
    assert valid.all() and cursor==len(raw)
    return wave


def harmonics(info, pcm, channels):
    """A display probe of actual converted left/direct pressure.

    Evaluate the finite-time Fourier integral at eight nominal harmonics.
    Keep all voices in the window. This is not a separation of sources.
    """
    import numpy as np
    signal = np.frombuffer(pcm, '<i2')[::channels]
    time = np.arange(round(.15*RATE))/RATE
    hann = np.hanning(len(time))
    cache = {}
    values = []
    for i, event in enumerate(info['events']):
        key = event['key']
        if key not in cache:
            f = info['card']['concert_hz'] * 2**((key-69)/12)
            phase = -2j*np.pi*f*np.arange(1,9)[:,None]*time
            cache[key] = np.exp(phase)*hann*(2/(hann.sum()*16384))
        start = min(slip[0] for slip in info['escapes'][2*i:2*i+2])
        peaks = np.abs(cache[key] @ signal[start:start+len(time)])
        values.append(np.round(1e6*peaks).astype(int).tolist())
    return values


def dry_modes(directory, signed, data):
    """Mass-orthogonal analysis of actual velocity snapshots.

    The dry plate includes the stiffness and inertia of the bridge and
    ribs. This view never drives a sample of sound. The sign convention
    fixes the largest excursion of each basis vector to be positive.
    """
    import numpy as np
    from modal_response import lumped_modes, velocity_coordinates
    size = signed.shape[1]
    raw = np.frombuffer(data,'<f8').reshape(size+1,size)
    modes = 24
    values, shapes, error = lumped_modes(raw[0], raw[1:], modes)
    speed = velocity_coordinates(raw[0], shapes, signed)
    hz = np.sqrt(values)/(2*math.pi)
    print(directory.name,'dry shapes',modes,'Hz',hz[0],hz[-1],'relative residual',max(error),flush=True)
    values = np.vstack((shapes,speed)).astype('<f4')
    return hz.tolist(), values.tobytes()


def decode_flac(path):
    return subprocess.check_output(
        ['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path.absolute()), '-f', 's16le', 'pipe:1'],
        timeout=90,
    )


def package(directory, target):
    """One pressure calibration and one set of display units for both materials."""
    import numpy as np
    take, inputs = verified(directory)
    def samples(name):
        return np.frombuffer(inputs.pop(name+'.f32'),'<f4')
    info = json.loads(inputs.pop('layout.json'))
    info.update(id=take, assets={}, nodes=np.loadtxt(io.BytesIO(inputs.pop('nodes.tsv')),dtype=int).tolist())
    assembly = inputs.pop('assembly.txt').splitlines()
    n, count, size = map(int, assembly[0].split())
    ranks = info['card']['ranks']
    hands = 'levers' in info
    if hands != ('touch.f32' in inputs) or hands != ('section_m' in info['card']):
        raise ValueError('Mismatched finger trace and construction')
    if ('arm' in info) != ('backing.f32' in inputs):
        raise ValueError('Mismatched arm and support trace')
    if ('action' in info) != ('flyback.f32' in inputs):
        raise ValueError('Mismatched return mechanism and trace')
    if ranks != 2:
        raise ValueError('The comparison view requires both 8-foot registers')
    assert count == len(info['events'])*ranks and n == len(info['wires'])
    assert info['rate'] == RATE and size == round(info['seconds']*RATE)
    # A different bridge can have exactly the same score and wire layout.
    for line, name in enumerate(ASSEMBLY_SCALARS, start=1):
        if float(assembly[line]) != info['card'][name]:
            raise ValueError(f'{directory}: layout disagrees with solver input for {name}')
    # Two readings can have identical wires, counts and duration while
    # differing by a few milliseconds of finger lift. Check both ranks
    # after the header, scalar parameters and wires.
    start = 1 + len(ASSEMBLY_SCALARS) + n
    if hands:
        import k208_touch
        k208_touch.check_commands(info, assembly[start + count + len(info['ribs']) + 2:])
        info.update(attackRows=513, returnRows=512, edgeRows=1024)
    commands = strokes(info['events'], info['card'])
    slips = sorted(rows_of(inputs.pop('escapes.tsv').decode()),key=lambda s:int(s[0]))
    assert len(slips) == count
    info['escapes'] = []
    for index, (command, row) in enumerate(zip(commands, slips, strict=True)):
        if tuple(map(int, assembly[start + index].split())) != command:
            raise ValueError(f'{directory}: layout disagrees with solver input at stroke {index}')
        wire, on, off, _ = command
        i,t,w = map(int,row[:3])
        assert i == index and w == wire and info['wires'][w]['key'] == info['events'][i//ranks]['key']
        assert on < t < off
        work, energy = map(float, row[6:8])
        if not (0 < work < math.inf and 0 < energy < math.inf):
            raise ValueError(f'{directory}: invalid work or stored energy at stroke {index}')
        info['escapes'].append([t, *map(float,row[3:])])

    # Time pages of the dense diagnostics. Keep the compact keyboard strip
    # independent of all 1,962 plate cells. Page boundaries never cut audio.
    def publish(key, data, rows=None):
        if rows is not None:
            block = 64 if key in ('jack','wave','cycle','edge','flight','finger','flyback') else 480
            assert len(data)%rows==0
            stride=len(data)//rows
            for i in range(0,rows,block):
                publish(f'{key}-{i//block}',data[i*stride:(i+block)*stride])
            return
        decoded = digest(data)
        data = gzip.compress(data, compresslevel=6, mtime=0)
        sha = digest(data)
        name = f'{take[:12]}-{key}-{sha[:12]}.gz'
        with (target/name).open('xb') as stream:
            stream.write(data)
        info['assets'][key] = dict(file=name,sha=sha,take=take,decoded=decoded)

    pressure = samples('radiation').reshape(size,12)
    direct = samples('pressure').reshape(size,2)
    assert np.array_equal(direct,pressure[:,1:3])
    del direct
    room = samples('chamber').reshape(size,2)
    seat = samples('chamber-seat')
    assert seat.size==size
    for key, mic in [('direct',pressure[:,0]), ('room',room), ('seat',seat)]:
        channels = 2 if mic.ndim==2 else 1
        pcm = np.rint(mic*16384.)
        assert np.isfinite(pcm).all() and 0 < np.abs(pcm).max() < 32768
        # A silent start and overview let the instrument open before a
        # listener asks for any particular recording.
        assert not np.any(pcm[:577])
        peak = np.abs(pcm).reshape(size, channels).max(axis=1)
        overview = np.maximum.reduceat(peak,np.arange(0,size,1200))/32768.
        pcm = pcm.astype('<i2').tobytes()
        # FFmpeg interprets a relative path starting with '-' as an option.
        dest = target.absolute() / f'{take[:12]}-{key}.flac'
        subprocess.run(
            ['ffmpeg', '-v', 'error', '-threads', '1', '-n', '-f', 's16le', '-ar', str(RATE),
             '-ac', str(channels), '-i', 'pipe:0', '-threads', '1', '-c:a', 'flac', str(dest)],
            input=pcm, check=True, timeout=90,
        )
        if decode_flac(dest) != pcm:
            raise ValueError(f'FLAC round trip changed samples in {dest}')
        info['assets'][key] = dict(file=dest.name,sha=digest(dest.read_bytes()),take=take,
                                   pcm=digest(pcm),channels=channels,
                                   outline=np.rint(overview*255).astype('u1').tolist(),
                                   partials_uPa=harmonics(info,pcm,channels))

    # Trailing 800-sample windows. Jack height is linear, stored energy
    # and board speed use fixed square-root bins. Zero stays zero.
    frames = samples('frames').reshape(size//800,3*n+len(info['nodes']))
    assert np.isfinite(frames).all()
    # The cushioned rail lets the jack rise past the nominal lift.
    travel = info['card']['travel_m']
    if hands:
        travel += info['card']['stop_allowance_m']
        info['jackRange_m'] = travel
        if frames[:,:3*n:3].max() > travel:
            raise ValueError('Follower height outside display range')
    origin = 0.
    if 'action' in info:
        origin = -.0015
        info['jackOrigin_m'] = origin
        if frames[:,:3*n:3].min() < origin:
            raise ValueError('Return beyond lower stop display range')
    fields = np.concatenate(((frames[:,:3*n:3]-origin)/(travel-origin),
                             np.sqrt(frames[:,1:3*n:3]/.001),
                             np.sqrt(frames[:,3*n:]/.025)),axis=1)
    assert np.isfinite(fields).all()
    packed = np.rint(np.clip(fields,0,1)*255).astype('u1')
    publish('keys',packed[:,:2*n].tobytes())
    publish('board',packed[:,2*n:].tobytes(),len(packed))
    if hands:
        pivots = samples('pivot') if 'action' in info else None
        contacts = k208_touch.strips(info, samples('touch'), len(frames), publish, pivots)
        if 'arm' in info:
            wrists = samples('backing').reshape((size+47)//48, 2, 2)
            # One vertical displacement (µm) and total reaction (mN)
            # per hand every millisecond, both at the start of the step.
            units = np.rint(wrists * [1e6, 1e3])
            if not np.isfinite(units).all() or np.abs(units).max() >= 32768:
                raise ValueError('Arm trace out of range')
            publish('backing', units.astype('<i2').tobytes())

    # Cavity volume order is the first visit in the x-major grid walk.
    cells = {}
    info['airMap'] = [cells.setdefault(((x-1)//4,(y-1)//4),len(cells)) for x,y in info['nodes']]
    info['volumes'] = len(cells)
    air = samples('air').reshape(size//800,2+2*len(cells))
    assert np.isfinite(air).all()
    # Signed fixed point on the pressure map. Keep flux and work in SI.
    publish('breath',air[:,:2].tobytes())
    def quantize(name,values,scale):
        scaled=np.rint(values*scale)
        if not np.isfinite(scaled).all() or abs(scaled).max()>=32768:
            raise ValueError(f'{name} out of range')
        publish(name,scaled.astype('<i2').tobytes(),len(values))
    # The same sample clock on both sides of a key. Keep the last
    # four milliseconds before the earlier escape. The lower front
    # quill can lag by more than 320 samples under a gentle finger.
    width = info.get('edgeRows', 512)
    release = np.array([e[0] for e in info['escapes']]).reshape(-1,2)
    first = release.min(axis=1)
    on = np.array([round(e['on']*RATE) for e in info['events']])
    assert (release.max(axis=1)-first).max() < width-192
    contact = samples('contact').reshape(-1,10)
    ids = contact[:,0].astype('i4')
    step = contact[:,1].astype('i4')-(first-on)[ids//2]+192
    mask = (step>=0)&(step<width)
    at = ids[mask]*width+step[mask]
    assert len(at)==count*width and np.all(np.bincount(at)==1)
    edge = np.empty((count*width,8),'<f4')
    edge[at] = contact[mask,2:]
    edge = edge.reshape(count,width,8)
    free = release.ravel()-np.repeat(first,2)+192
    assert (edge[np.arange(count),free-1,5]>0).all()
    assert not np.any(edge[np.arange(count),free,5:7])
    quantize('edge',edge,[2e6,4e6,4e6,4e6,4e6,20000,40000,10000])

    # Positive pressure reflection on a rigid lid can still cancel a
    # direct wave. Retain both signed contributions at the close mic.
    # A row per *key*, indexed twice as wide as a per-jack page.
    echo = samples('echo').reshape(size,3)
    when = first[:,None]+np.arange(769)
    flight = np.stack((pressure[when,0]-echo[when,0],echo[when,0]),axis=-1)
    quantize('flight',flight.reshape(count,769),16384)
    # One common scale for nine outgoing sectors, the near sum and
    # both component pressures, chamber L/R and the player's seat.
    # Integrate after summing signed pressures, never sum the RMS.
    field = np.empty((len(frames),15),'<f4')
    for i in range(0,len(field),120):
        span = slice(800*i,800*min(i+120,len(field)))
        wave = np.column_stack((pressure[span,3:],pressure[span,0],echo[span,0],
                                pressure[span,0]-echo[span,0],room[span],seat[span]))
        field[i:i+120] = np.sqrt(np.mean(wave.reshape(-1,800,15)**2,axis=1,dtype=float))
    quantize('rays',np.sqrt(field),20000)
    del contact,ids,step,mask,edge,flight,echo,when,pressure,room,seat
    quantize('air',air[:,2:],500)
    exchange=samples('exchange').reshape(frames.shape)
    # Signed square roots preserve the sign of power reversals and the
    # common scale across instruments. Autoscaling is confined to drawing.
    power=exchange[:,:3*n].reshape(-1,n,3)
    assert np.isfinite(exchange).all()
    info['work'] = float(power[:,:,:2].sum(dtype=float)/60)
    quantize('port',np.sign(power)*np.sqrt(abs(power)),[80000,80000,16000])
    signed=exchange[:,3*n:]
    info['frequencies'], shapes = dry_modes(directory,signed,inputs.pop('dry.f64'))
    publish('modes',shapes)
    # Signed velocity snapshots at t = 800, 1600, ... . Split for hosting.
    motion=np.clip(np.sign(signed)*np.sqrt(abs(signed)/.10),-1,1)
    publish('motion',np.rint(motion*127).astype('i1').tobytes(),len(signed))
    wave=wavefronts(samples('shapes'),info,count)
    publish('wave',wave.tobytes(),count)

    # Two collocated components of force and velocity at every bridge
    # landing. One 16 ms interval per slip, including both endpoints.
    cycle = samples('cycles').reshape(-1,6)
    slot = cycle[:,0].astype(int)*769+cycle[:,1].astype(int)
    assert len(slot)==count*769 and np.all((cycle[:,1]>=0)&(cycle[:,1]<=768))
    assert np.array_equal(np.bincount(slot),np.ones(count*769,dtype=int))
    ordered = np.empty((count*769,4),'<f4')
    ordered[slot] = cycle[:,2:]
    quantize('cycle',ordered.reshape(count,769,4),[16000,32000,200000,200000])

    # Slip is usually over inside one video frame. Keep a separate
    # 8 kHz strip from every jack including the one-way return.
    trace = samples('action').reshape(-1,9)
    angle = None
    if 'action' in info:
        angle = np.rint(samples('flyback')*1e5)
        if angle.size != len(trace) or not ((angle >= 0) & (angle < 32768)).all():
            raise ValueError('Tongue angle outside display range')
        swing = np.zeros((count, info['attackRows']+info['returnRows']), dtype='<i2')
    assert not inputs
    assert np.isfinite(trace).all()
    ids = trace[:,0].astype(int)
    ticks = trace[:,1].astype(int)
    off = np.repeat([round(e['off']*RATE)-round(e['on']*RATE) for e in info['events']],ranks)
    # A very short tap can start its return inside the attack window.
    # An overlapping sample belongs to both strips, without a second solve.
    attack, returning = info.get('attackRows', 321), info.get('returnRows', 384)
    stride = attack + returning
    strip = np.zeros((count,stride,5),dtype='<i2')
    units = np.rint(trace[:,[2,3,4,5,7]]*[2e6,2e6,2e6,2e6,20000])
    assert np.abs(units).max()<32768
    for mask,slot,width in [(ticks<6*attack,ticks//6,attack),
                            (ticks>=off[ids],attack+(ticks-off[ids])//6,returning)]:
        use = mask & (slot<stride)
        assert np.unique(ids[use]*stride+slot[use]).size==width*count
        strip[ids[use],slot[use]]=units[use]
        if angle is not None:
            swing[ids[use],slot[use]] = angle[use]
    if angle is not None:
        if not (swing.max(axis=1)>0).all():
            raise ValueError('No angular motion on a return')
        publish('flyback', swing.tobytes(), count)
    publish('jack',strip.tobytes(),count)
    publish('force',strip[:,:attack,4].tobytes())
    if hands:
        info['articulation'] = k208_touch.articulation(info, contacts, ids, ticks, off, trace[:,2])
    return info


def export(target, sources, extend=False):
    # Extend only the old four-take edition, leaving every existing file
    # intact. Publish the directory last so an interrupted write is invisible.
    if extend:
        if (target/'catalog.json').exists() or len(sources) != 2:
            raise ValueError('Supply both gold runs to a four-take library')
        base = json.loads(gzip.decompress((target/'index.json.gz').read_bytes()))
        if len(base) != 4:
            raise ValueError('Expected the original four-take library')
    else:
        target.mkdir(parents=True, exist_ok=False)
        base = []
    takes = base+[package(directory,target) for directory in sources]
    write_catalog(target, takes, extend)


def write_catalog(target, takes, extend=False):
    """Cross-check complete packages, including their decoded sound, before publication."""
    # A separate finger study holds the wood fixed and compares two
    # voicings. Never mix this performance into the materials trial.
    study = (len(takes) == 2 and all(t.get('levers') and t['wood']=='spruce-sitka'
                                     for t in takes) and takes[1]['card']['stagger_m'] != 0)
    if len(takes) not in (2,4,6):
        raise ValueError('Supply spruce and cedar, then the staggered pair and both gold settings')
    for field in ('arm', 'edition'):
        if any(t.get(field) != takes[0].get(field) for t in takes[1:]):
            raise ValueError(f'Mixed performances in catalog ({field})')
    for field in ('bridge_height_m', 'bridge_width_m', 'section_m', 'stop_allowance_m'):
        if any(t['card'].get(field) != takes[0]['card'].get(field) for t in takes[1:]):
            raise ValueError(f'Mixed bridge constructions in catalog ({field})')
    boards = takes[:4]
    materials = [] if study else boards
    for a,b in zip(materials[::2],materials[1::2]):
        for key in ['events','wires','rate','nodes','seconds','ribs']:
            assert a[key]==b[key], key
        assert [a['wood'], b['wood']]==['spruce-sitka','cedar-western-red']
        assert {k for k in a['card'] if a['card'][k]!=b['card'][k]} <= {'rho','el','er','glr','nu','eta'}
    pairs = [tuple(takes)] if study else list(zip(boards[:2],boards[2:]))
    if len(takes) == 6:
        from elastic_alloy import yellow_gold
        alloy = yellow_gold()
        for t in takes[4:]:
            p = t['card']
            assert t['wood']=='gold-14k-px0314'
            assert p['rho']==alloy.density and p['el']==p['leaf_e']==p['bridge_modulus_pa']==alloy.young
            assert p['eta']==p['wire_bending_loss']==alloy.loss
            assert p['er']==1 and p['nu']==alloy.poisson and p['glr']==alloy.shear/alloy.young
            assert p['bridge_kg_m']==alloy.density*p['bridge_width_m']*p['bridge_height_m']
            assert t['events']==takes[0]['events'] and t['seconds']==takes[0]['seconds']
            for w,old in zip(t['wires'],takes[0]['wires'],strict=True):
                assert w['key']==old['key'] and w['diameter']==old['diameter']
                area = math.pi/4*w['diameter']**2
                assert math.isclose(w['mu'],alloy.density*area)
                assert math.isclose(w['ei'],alloy.young*area*w['diameter']**2/16)
                assert 0 < w['tension']/area < min(alloy.proof,alloy.ultimate)
        pairs.append((takes[4],takes[5]))
    for a,b in pairs:
        for key in ['events','rate','nodes','seconds','ribs','wood','frequencies']:
            assert a[key]==b[key]
        assert a['card']['stagger_m']==0 and dict(a['card'],stagger_m=.00066)==b['card']
        for i,(x,y) in enumerate(zip(a['wires'],b['wires'],strict=True)):
            assert dict(x,clearance=x['clearance']+.00066*(i%2))==y
    # Keep the metadata compact as well, including on an ordinary static host.
    def encode(item):
        return json.dumps(item,separators=(',',':'),allow_nan=False).encode()
    if not extend:
        with (target/'index.json.gz').open('xb') as stream:
            stream.write(gzip.compress(encode(boards), compresslevel=9, mtime=0))
    # Full-piece pressure on the common 2 Pa digital scale. Re-read the
    # selected FLACs, including old ones during --extend. No loudness
    # compensation is applied to the listener or to the plots.
    import numpy as np
    def pressure(asset):
        path = target / asset['file']
        pcm = decode_flac(path)
        if digest(pcm) != asset['pcm']:
            raise ValueError(f'Mismatched microphone data in {path}')
        samples = np.frombuffer(pcm, '<i2')
        return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))/16384)

    catalog = []
    for t in takes:
        raw = encode(t)
        data = gzip.compress(raw,compresslevel=8,mtime=0)
        name = t['id'][:12]+'-score.json.gz'
        with (target/name).open('xb') as stream:
            stream.write(data)
        catalog.append(dict(id=t['id'],file=name,sha=digest(data),decoded=digest(raw),
                            wood=t['wood'],stagger=t['card']['stagger_m'],work=t['work'],
                            rms={k: pressure(t['assets'][k]) for k in ['room','seat','direct']},
                            rho=t['card']['rho'],el=t['card']['el']))
    with (target/'catalog.json').open('xb') as stream:
        stream.write(encode(catalog))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--export', type=Path,nargs='+', metavar='TAKE')
    parser.add_argument('--wood', choices=['spruce-sitka', 'cedar-western-red'], default='spruce-sitka')
    parser.add_argument('--extend',action='store_true',help='Append two gold solves to a classic export')
    parser.add_argument('--gold', action='store_true', help='14K alloy throughout, shortened scale')
    parser.add_argument('--mesh', type=float, default=0.0175)
    parser.add_argument('--study', action='store_true', help='first rehearsal timing')
    parser.add_argument('--stagger', action='store_true', help='lower the front quill by 0.66 mm')
    parser.add_argument('--hands', action='store_true', help='finger-operated levers and planed board')
    parser.add_argument('--wrists', action='store_true', help='couple the fingers on each arm under load')
    parser.add_argument('--escapement', action='store_true', help='moving wrists, lower rest and sprung tongues')
    parser.add_argument('--player', type=Path, help='replay the gestures in a published K.208 score.json.gz')
    parser.add_argument('--flexible', action='store_true', help='remove bridge bending stiffness')
    parser.add_argument('--tall-bridge', action='store_true',
                        help='use an 11.25 mm wide, 18.25 mm high 8-foot bridge')
    parser.add_argument('--band', type=float, default=16500)
    parser.add_argument('--ranks', type=int, choices=[1,2], default=2)
    args = parser.parse_args()
    if args.export:
        export(args.out,args.export,args.extend)
    else:
        prepare(args.out, 'gold-14k-px0314' if args.gold else args.wood, args.mesh,
                args.band, args.ranks, args.study, args.flexible, args.stagger, args.tall_bridge,
                args.hands, args.player, args.wrists, args.escapement)
