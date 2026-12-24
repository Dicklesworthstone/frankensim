"""Lower the public-domain BWV 1013 to physical gestures for the native voice."""

import csv
import json
import math
import sys
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCORE = ROOT / "data/instruments/phrases/bwv1013.tsv"
REED = ROOT / "data/instruments/descriptions/oboe/description-conservatoire-v1.tsv"
RATE = 48_000

# Rehearsal card by concert MIDI number. Each entry is open-pad bits,
# breath pressure (Pa), unloaded slit (µm) and lip support. Pressures
# start from Ob2's mf to ff arpeggios. The valve's own oscillation and
# register under repeated change of keys govern the final fingering.
FINGER = {
    60: (7340032, 6000, 290, 0),  # low C, open holes 21–23
    62: (8126464, 5467, 272, 0.22),
    63: (7733248, 5040, 282, 0),
    64: (3473408, 6400, 368, 0),
    65: (7667712, 5366, 282, 0),
    66: (7675904, 4940, 284, 0),
    67: (7725056, 5766, 265, 0.33),
    68: (7694336, 5899, 287, 0.22),
    69: (7681024, 5971, 297, 0.22),
    70: (7698176, 6243, 274, 0.33),
    71: (7696512, 6040, 329, 0),
    72: (7697792, 6310, 293, 0.33),
    73: (7697856, 6413, 295, 0.33),
    74: (7602208, 6100, 330, 0),
    75: (7602180, 6466, 288, 0),
    76: (7667716, 6923, 379, 0),
    77: (7405572, 7946, 319, 0.33),
    78: (7438340, 8707, 337, 0.66),
    79: (7696388, 8309, 405, 0.33),
    80: (7698436, 8491, 391, 0.33),
    81: (7697409, 8672, 391, 0.33),
    82: (7698441, 8854, 355, 0.33),
    83: (7693441, 9363, 374, 0.66),
    84: (7698465, 9242, 337, 0.66),
    85: (7698052, 9745, 246, 1),
    86: (7697489, 9615, 292, 1),
    87: (7692833, 10100, 244, 1),
    88: (7696436, 10200, 248, 1),
    93: (7696388, 11400, 157, 2.25),
}
DANCES = [("Allemande", 4), ("Corrente", 3), ("Sarabande", 3), ("Bourrée Angloise", 2)]

# Tempo and support marks at the beginning of numbered bars. Lightness in the
# middle of repeated figures, breadth before cadences. Tempo is in quarters.
PLAN = {
    1: [
        (1, 67, 0.56),
        (3, 70, 0.35),
        (6, 65, 0.79),
        (8, 67, 0.40),
        (10, 66, 0.51),
        (13, 63, 0.67),
        (15, 70, 0.81),
        (17, 64, 0.35),
        (18, 69, 0.59),
        (20, 64, 0.48),
        (21, 50, 0.81),
        (22, 66, 0.32),
        (25, 65, 0.63),
        (27, 69, 0.38),
        (30, 72, 0.77),
        (32, 71, 0.51),
        (35, 66, 0.39),
        (37, 68, 0.82),
        (39, 63, 0.49),
        (41, 65, 0.42),
        (43, 72, 0.9),
        (44, 64, 0.71),
        (45, 60, 0.5),
        (46, 62, 0.78),
        (47, 65, 0.71),
    ],
    2: [
        (0, 109, 0.53),
        (2, 101, 0.8),
        (4, 96, 0.47),
        (5, 106, 0.24),
        (9, 108, 0.8),
        (11, 101, 0.34),
        (14, 102, 0.59),
        (17, 92, 0.87),
        (18, 106, 0.34),
        (21, 104, 0.65),
        (22, 84, 0.43),
        (23, 99, 0.56),
        (26, 94, 0.73),
        (29, 102, 0.28),
        (33, 96, 0.84),
        (35, 91, 0.48),
        (39, 99, 0.68),
        (42, 87, 0.39),
        (44, 91, 0.9),
        (47, 88, 0.36),
        (51, 94, 0.71),
        (53, 98, 0.54),
        (56, 94, 0.81),
        (57, 83, 0.55),
        (59, 95, 0.38),
        (61, 91, 0.72),
        (62, 75, 0.79),
    ],
    3: [
        (1, 54, 0.34),
        (3, 58, 0.66),
        (4, 50, 0.31),
        (5, 56, 0.29),
        (7, 62, 0.69),
        (10, 54, 0.55),
        (14, 59, 0.74),
        (16, 48, 0.41),
        (17, 56, 0.25),
        (20, 59, 0.56),
        (23, 62, 0.76),
        (26, 55, 0.42),
        (28, 56, 0.50),
        (30, 52, 0.76),
        (32, 58, 0.53),
        (34, 46, 0.35),
        (35, 51, 0.30),
        (38, 60, 0.65),
        (41, 56, 0.42),
        (44, 59, 0.63),
        (45, 52, 0.42),
        (46, 44, 0.29),
    ],
    4: [
        (0, 109, 0.64),
        (3, 104, 0.34),
        (6, 111, 0.81),
        (9, 109, 0.42),
        (12, 105, 0.61),
        (15, 111, 0.29),
        (20, 108, 0.82),
        (22, 99, 0.61),
        (24, 106, 0.33),
        (27, 102, 0.58),
        (30, 110, 0.41),
        (33, 107, 0.78),
        (34, 95, 0.32),
        (36, 104, 0.51),
        (39, 97, 0.31),
        (42, 107, 0.62),
        (46, 94, 0.81),
        (48, 92, 0.53),
        (50, 99, 0.25),
        (52, 103, 0.72),
        (56, 105, 0.39),
        (60, 98, 0.77),
        (63, 106, 0.49),
        (66, 101, 0.79),
        (69, 85, 0.74),
        (70, 66, 0.52),
    ],
}

# Places to release the breath, given as the incoming bar and seconds.
RESTS = {
    1: {
        5: 0.22,
        8: 0.38,
        10: 0.64,
        13: 0.29,
        17: 0.45,
        21: 0.37,
        22: 1.28,
        25: 0.18,
        27: 0.9,
        30: 0.77,
        32: 0.5,
        36: 0.21,
        39: 0.25,
        42: 0.62,
        45: 0.64,
    },
    2: {
        5: 0.63,
        11: 0.23,
        15: 0.14,
        18: 0.36,
        23: 1.18,
        27: 0.25,
        32: 0.18,
        35: 0.59,
        39: 0.21,
        43: 0.76,
        47: 0.32,
        51: 0.24,
        54: 0.24,
        58: 0.84,
        61: 0.2,
    },
    3: {
        5: 0.55,
        9: 0.29,
        12: 0.18,
        14: 0.13,
        17: 0.7,
        21: 0.22,
        24: 0.19,
        27: 0.41,
        29: 0.27,
        32: 0.23,
        35: 0.72,
        37: 0.20,
        41: 0.34,
        44: 0.19,
    },
    4: {
        5: 0.20,
        8: 0.16,
        15: 0.19,
        21: 0.21,
        25: 0.12,
        29: 0.19,
        35: 0.48,
        41: 0.27,
        47: 0.54,
        52: 0.15,
        57: 0.25,
        61: 0.27,
        65: 0.18,
        69: 0.27,
    },
}


def mark(dance, position, column):
    knots = PLAN[dance]
    for lo, hi in pairwise(knots):
        if position <= hi[0]:
            alpha = max(0, (position - lo[0]) / (hi[0] - lo[0]))
            return lo[column] + (hi[column] - lo[column]) * alpha
    return knots[-1][column]


# Park reading, timed by ear and checked at 20 ms resolution against the
# performance cited in bwv1013.md. Centiseconds from downbeat to downbeat,
# including air. Start at the pickup for II and IV. I skips ending 1.
# Stop at the last attack, retaining the studio's fermata and room tail.
BAR_TIME = {
    1: [
        348, 338, 360, 364, 366, 386, 432, 366, 476, 358,
        374, 418, 378, 342, 346, 386, 450, 344, None, 450,
        644, 368, 382, 374, 378, 484, 350, 370, 458, 338,
        380, 416, 348, 378, 356, 398, 344, 392, 378, 348,
        366, 508, 316, 496, 440, 436, 276,
    ],
    2: [
        30, 150, 180, 218, 266, 168, 174, 176, 160, 164, 192,
        178, 176, 184, 172, 186, 196, 240, 172, 178, 170,
        172, 366, 182, 184, 190, 202, 174, 172, 172, 198,
        198, 182, 186, 276, 202, 186, 182, 180, 186, 186,
        224, 286, 200, 226, 194, 232, 188, 202, 194, 208,
        188, 210, 230, 186, 180, 202, 324, 210, 202, 192, 210, 218,
    ],
    3: [
        358, 370, 296, 470, 322, 332, 284, 316, 336, 350,
        320, 340, 310, 304, 314, 480, 346, 308, 284, 342,
        300, 306, 278, 282, 330, 424, 304, 354, 284, 346,
        358, 290, 270, 588, 350, 344, 274, 318, 356, 348,
        326, 342, 304, 302, 424,
    ],
    4: [
        30, 110, 130, 130, 106, 106, 138, 122, 106, 102, 110,
        114, 116, 106, 118, 116, 114, 106, 102, 120, 132,
        116, 120, 110, 118, 110, 122, 110, 148, 120, 104,
        114, 106, 114, 180, 114, 122, 114, 134, 132, 118,
        122, 120, 112, 120, 116, 202, 118, 146, 116, 144,
        118, 120, 160, 336, 118, 138, 130, 112, 116, 124,
        112, 122, 132, 118, 124, 114, 112, 116, 194,
    ],
}

# Uninterrupted bars where Park's complete pitch sequence matches the
# reading. Time to the next attack, in centiseconds (usually 20 ms steps).
# These are subdivisions of BAR_TIME, not extra weight on an accent.
PULSE = {
    # Give the bass A its full answer. These are played subdivisions,
    # rounded to keep the slurred fourths intact. The two G sharps
    # after F are short, unlike the A and E at the ends of the arch.
    (1, 1): (44, 29, 18, 20, 19, 20, 22, 39, 22, 19, 18, 18, 18, 19, 23),
    (1, 2): (36, 20, 20, 18, 20, 18, 16, 20, 20, 18, 20, 18, 32, 18, 20, 24),
    (1, 4): (42, 20, 18, 18, 38, 14, 20, 18, 24, 18, 18, 18, 36, 22, 16, 24),
    (1, 6): (34, 22, 18, 20, 18, 26, 16, 28, 34, 18, 22, 24, 26, 24, 22, 34),
    (1, 8): (30, 20, 16, 18, 20, 18, 16, 24, 32, 18, 20, 22, 24, 24, 26, 38),
    (1, 10): (22, 20, 20, 18, 22, 16, 20, 20, 38, 22, 22, 20, 26, 18, 24, 30),
    (1, 11): (50, 24, 20, 18, 24, 16, 20, 18, 24, 20, 20, 18, 24, 22, 24, 32),
    (1, 13): (36, 22, 20, 18, 18, 20, 20, 22, 34, 20, 20, 24, 38, 20, 20, 26),
    (1, 14): (44, 20, 20, 16, 20, 18, 22, 20, 32, 18, 18, 16, 20, 22, 18, 18),
    (1, 16): (36, 18, 16, 24, 34, 20, 16, 18, 28, 20, 18, 24, 38, 24, 24, 28),
    (1, 18): (20, 20, 14, 22, 22, 18, 20, 22, 36, 18, 18, 22, 36, 16, 20, 20),
    (1, 22): (44, 24, 20, 20, 24, 18, 18, 20, 20, 20, 20, 20, 26, 20, 22, 32),
    (1, 23): (48, 26, 20, 18, 20, 20, 20, 18, 18, 20, 20, 22, 42, 24, 24, 22),
    (1, 24): (40, 28, 16, 26, 38, 22, 20, 22, 18, 18, 18, 22, 24, 20, 18, 24),
    (1, 25): (42, 22, 18, 20, 20, 20, 20, 18, 20, 18, 22, 22, 36, 24, 24, 32),
    (1, 27): (24, 18, 20, 18, 22, 18, 20, 22, 48, 22, 20, 18, 20, 14, 24, 22),
    (1, 28): (40, 18, 18, 20, 20, 20, 20, 18, 34, 16, 20, 22, 28, 20, 24, 32),
    (1, 31): (34, 20, 18, 20, 18, 22, 22, 20, 40, 18, 20, 20, 30, 20, 24, 34),
    (1, 33): (36, 18, 20, 20, 24, 18, 18, 22, 32, 16, 20, 20, 18, 22, 20, 24),
    (1, 34): (44, 24, 18, 20, 20, 20, 20, 24, 42, 24, 16, 20, 32, 18, 18, 18),
    (1, 35): (28, 16, 18, 20, 24, 18, 18, 18, 24, 22, 18, 22, 38, 20, 26, 26),
    (1, 37): (32, 18, 20, 22, 38, 22, 20, 16, 20, 20, 18, 20, 18, 18, 22, 20),
    (1, 39): (34, 24, 24, 22, 22, 22, 20, 18, 20, 20, 20, 20, 40, 24, 20, 28),
    (1, 40): (36, 24, 18, 20, 22, 20, 20, 20, 18, 20, 22, 20, 30, 18, 20, 20),
    (1, 41): (28, 18, 18, 22, 18, 18, 22, 18, 26, 18, 22, 30, 26, 22, 24, 36),
    (1, 43): (20, 18, 20, 18, 20, 18, 20, 18, 26, 20, 16, 20, 20, 20, 22, 20),
    (1, 45): (36, 20, 20, 20, 30, 18, 24, 20, 36, 28, 28, 32, 52, 26, 30, 20),
    # Authored subdivision to fit the fixed span. Give the second
    # C and E room to broaden before the last leap.
    (1, 47): (20, 26, 23, 24, 25, 30, 44, 84),
    (2, 2): (26, 26, 68, 60),
    (2, 6): (14, 14, 12, 14, 36, 12, 16, 12, 16, 12, 16),
    (2, 30): (24, 14, 14, 16, 14, 16, 12, 16, 18, 16, 16, 22),
    # A long and a short G, then the bass comes back to the fore.
    (2, 31): (21, 19, 22, 12, 18, 18, 12, 16, 13, 18, 15, 14),
    (2, 32): (16, 16, 12, 20, 12, 16, 12, 18, 12, 14, 18, 16),
    (2, 41): (38, 20, 14, 16, 16, 14, 16, 18, 16, 18, 20, 18),
    (2, 43): (26, 16, 16, 18, 14, 14, 12, 16, 40, 28),
    (2, 45): (18, 14, 16, 16, 14, 18, 10, 16, 22, 14, 18, 18),
    (2, 48): (28, 16, 14, 14, 16, 14, 16, 16, 22, 14, 16, 16),
    (2, 49): (16, 16, 16, 14, 16, 14, 16, 14, 22, 18, 14, 18),
    (2, 55): (12, 16, 16, 16, 14, 14, 14, 18, 14, 16, 14, 16),
    (2, 56): (14, 16, 12, 18, 16, 16, 14, 16, 18, 18, 18, 26),
    (2, 58): (28, 16, 16, 14, 28, 14, 18, 14, 18, 14, 16, 14),
    (2, 59): (16, 16, 16, 16, 30, 14, 16, 14, 18, 16, 16, 14),
    (2, 61): (30, 16, 16, 18, 14, 14, 14, 16, 18, 20, 14, 20),
    (3, 1): (94, 52, 54, 44, 52, 62),
    (3, 3): (42, 48, 54, 46, 58, 48),
    (3, 5): (88, 50, 46, 42, 44, 52),
    (3, 9): (74, 50, 44, 44, 58, 66),
    (3, 11): (48, 24, 24, 20, 22, 20, 22, 22, 32, 26, 28, 32),
    (3, 13): (44, 24, 22, 22, 22, 22, 24, 24, 32, 22, 26, 26),
    (3, 14): (62, 22, 20, 28, 22, 22, 22, 38, 22, 22, 24),
    (3, 17): (80, 56, 50, 46, 50, 64),
    (3, 19): (48, 42, 40, 52, 48, 54),
    (3, 23): (52, 20, 18, 22, 46, 36, 44, 40),
    (3, 27): (76, 56, 38, 42, 48, 44),
    (3, 30): (62, 46, 48, 66, 52, 72),
    (3, 32): (74, 50, 42, 38, 42, 44),
    (3, 35): (94, 58, 50, 44, 50, 54),
    (3, 38): (60, 44, 42, 50, 62, 60),
    (3, 39): (86, 58, 44, 46, 54, 68),
    (3, 41): (44, 22, 22, 20, 22, 22, 20, 22, 38, 26, 28, 40),
    (3, 43): (44, 24, 24, 18, 28, 20, 20, 24, 30, 22, 22, 28),
    (3, 44): (62, 24, 22, 22, 22, 18, 28, 36, 22, 20, 26),
    # The run down from high C gives the time back to C–B–A below.
    (3, 45): (38, 22, 22, 22, 56, 60, 76, 48, 80),
    (4, 16): (12, 14, 26, 12, 50),
    # Give A its space before C sharp at the cadence and in the
    # answering arpeggios. The first statement in bar 30 runs on.
    (4, 24): (12, 14, 14, 12, 38, 28),
    (4, 27): (10, 18, 27, 15, 14, 26),
    (4, 32): (12, 14, 12, 12, 16, 14, 14, 12),
    (4, 47): (12, 14, 32, 18, 10, 32),
    (4, 53): (44, 14, 16, 14, 16, 12, 44),
    (4, 55): (16, 14, 32, 12, 16, 28),
    (4, 60): (16, 14, 34, 46, 14),
    (4, 62): (16, 12, 28, 14, 12, 40),
    (4, 63): (44, 32, 30, 26),
    (4, 65): (40, 16, 12, 14, 14, 14, 14),
    (4, 67): (14, 14, 14, 14, 16, 9, 16, 15),
    (4, 68): (15, 11, 14, 14, 15, 13, 34),
}

# (bar, one-based written attack): (time to next attack, of which air).
# Commas follow the sounding note, including those just AFTER a bar line.
# The remaining notes share the unmarked pulse in their written proportions.
DWELL = {
    1: {
        # Same figure in the distance, after the air at the end of A.
        (3, 1): (50, 16), (3, 2): (24, 0), (3, 3): (18, 0), (3, 4): (18, 0),
        (3, 5): (20, 0), (3, 6): (16, 0), (3, 7): (20, 0), (3, 8): (20, 0),
        (3, 9): (20, 0), (3, 10): (20, 0), (3, 11): (18, 0), (3, 12): (20, 0),
        (3, 13): (34, 0), (3, 14): (18, 0), (3, 15): (22, 0), (3, 16): (22, 0),
        (7, 1): (100, 54), (9, 1): (110, 55),
        (12, 1): (86, 40), (17, 1): (90, 40), (17, 2): (41, 0),
        (17, 3): (33, 0), (17, 4): (26, 0), (17, 5): (34, 0),
        (17, 9): (28, 0), (17, 13): (22, 0), (20, 6): (86, 0),
        (20, 7): (44, 0), (20, 8): (46, 0), (20, 15): (44, 0),
        (21, 1): (270, 150), (26, 1): (112, 55), (29, 1): (92, 49),
        (32, 1): (96, 53), (36, 1): (82, 40), (42, 1): (110, 52),
        (44, 9): (90, 50), (46, 9): (84, 44),
    },
    2: {
        (3, 1): (60, 0), (4, 1): (182, 57), (10, 1): (110, 0),
        (16, 12): (30, 0), (17, 1): (148, 54), (22, 9): (184, 88),
        (22, 10): (34, 0), (25, 1): (50, 0), (26, 5): (96, 38),
        # Finish the descent on F before breathing. Keep the E pickup
        # in its place by taking the extra time out of the rest.
        (34, 12): (90, 38), (42, 3): (108, 52), (44, 1): (104, 36),
        (46, 1): (60, 26), (53, 1): (40, 0), (57, 1): (108, 54),
        (62, 8): (58, 21),
    },
    3: {
        (2, 1): (244, 0), (4, 5): (204, 84),
        (6, 1): (112, 0), (6, 2): (109, 0), (7, 1): (78, 0),
        (8, 1): (102, 0), (8, 2): (103, 0), (8, 3): (58, 0),
        (10, 1): (198, 58), (12, 1): (184, 42),
        (15, 6): (80, 0), (16, 1): (480, 207), (20, 4): (136, 43),
        (25, 1): (90, 39), (26, 6): (154, 72),
        (28, 1): (62, 0), (28, 2): (42, 0), (28, 3): (42, 0),
        (28, 4): (58, 0), (28, 5): (80, 0), (28, 6): (70, 60),
        (29, 1): (72, 0),
        (31, 1): (118, 54), (34, 1): (186, 0), (34, 3): (334, 171),
        # Resolve the turn a little earlier on its return. Leave a
        # full beat to sing the D without moving the next downbeat.
        (36, 1): (118, 0), (36, 2): (119, 0), (40, 1): (196, 58),
        (42, 1): (186, 48),
    },
    4: {
        (2, 3): (68, 24), (3, 1): (32, 0), (6, 4): (76, 29),
        (14, 4): (60, 21), (20, 1): (106, 43), (26, 4): (64, 21),
        (28, 4): (86, 35), (34, 3): (88, 44), (38, 5): (42, 16),
        (39, 1): (32, 0), (40, 1): (26, 0), (41, 1): (30, 0),
        (42, 1): (26, 0), (46, 3): (94, 55), (48, 4): (50, 18),
        (50, 4): (50, 13), (54, 4): (246, 119), (56, 3): (74, 26),
        (57, 1): (30, 0),
        (69, 1): (34, 0), (69, 2): (18, 0), (69, 3): (14, 0), (69, 4): (16, 0),
        (69, 5): (13, 0), (69, 6): (23, 0), (69, 7): (76, 0),
    },
}

# Each ornament is relative to its written host. The entries specify
# successive finger dwell times in parts of the host, including the
# resolution. Some start on the upper auxiliary, some on the main note.
FIGURES = {
    # dance, bar, attack: auxiliary, relative lengths (even count starts above)
    (1, 20, 6): (79, (26, 9, 10, 9, 9, 23)),
    (2, 4, 1): (81, (25, 16, 12, 9, 11, 10, 9, 10, 9, 26)),
    (2, 10, 1): (72, (26, 10, 12, 9, 10, 36)),
    (3, 6, 2): (77, (23, 16, 11, 10, 8, 5, 8, 6, 33)),
    (3, 8, 2): (76, (28, 11, 10, 9, 10, 9, 26)),
    (3, 15, 6): (77, (22, 12, 7, 7, 5, 6, 8, 16)),
    (3, 34, 1): (69, (34, 20, 18, 10, 13, 9, 11, 9, 10, 52)),
    (3, 36, 2): (77, (25, 16, 14, 9, 10, 8, 8, 6, 22)),
    (3, 37, 4): (76, (16, 16)),
    (4, 36, 3): (76, (19, 10, 10)),
    (4, 54, 1): (69, (9, 8, 9, 14)),
    # Turn back to B inside A. Hold G sharp almost to the resolution.
    (4, 69, 6): (71, (6, 8, 9)),
    (4, 69, 7): (69, (58, 9, 9)),
}


def phrase(notes, rows, dance):
    """Distribute the movement across its original studio endpoints."""
    first_bar = int(rows[0]["bar"])
    spans = BAR_TIME[dance]
    start, final = notes[0][0], notes[-1][0]
    scale = (final - start) / sum(v for v in spans if v)
    bars = {}
    for note, row in zip(notes[:-1], rows[:-1], strict=True):
        bars.setdefault(note[3], []).append((note, row))
    clock = 0
    air = 0
    for bar, group in bars.items():
        span = spans[bar - first_bar]
        marks = DWELL[dance]
        pulse = PULSE.get((dance, bar))
        if pulse is not None:
            assert len(pulse) == len(group) and sum(pulse) == span, (dance, bar)
        fixed = {}
        weights = {}
        for i, (note, row) in enumerate(group, 1):
            if pulse is not None:
                assert (bar, i) not in marks
                fixed[i] = pulse[i - 1], 0
                continue
            if (bar, i) in marks:
                fixed[i] = marks[bar, i]
                continue
            weight = float(row["duration"])
            if dance == 1:
                # Lean into the bass and release the answering sixteenths.
                if bar == 1:
                    weight = note[1]
                elif i in (1, 9) or (i in (5, 13) and note[2] <= 72):
                    weight *= 1.8
                elif i == len(group):
                    weight *= 1.15
            elif dance == 3 and i == 1:
                weight *= 1.36
            elif i == 1:
                weight *= 1.16
            weights[i] = weight
        free = span - sum(d for d, _ in fixed.values())
        assert (free > 0 if weights else free == 0), (dance, bar, free)
        unit = free / sum(weights.values()) if weights else 0
        elapsed = 0
        for i, (note, _) in enumerate(group, 1):
            if air or (dance == 1 and (
                (bar == 3 and i in (3, 7, 10))
                or (bar == 17 and i == 13)
                or (bar == 47 and i in (4, 7))
            )):
                note[5] = False
            elif dance == 2 and (bar, i) in (
                (10, 2), (16, 1), (17, 6), (28, 4),
                (34, 9), (34, 11), (34, 12), (40, 12), (41, 1),
            ):
                # Carry the air through C–B and A–G–F before the breath
                # in 34. The next descent crosses into 41 without a
                # breath. Keep the tongued Gs in the answering figures.
                note[5] = True
            elif dance == 3 and bar == 2 and i == 1:
                # Carry A down to the held F without damping the blades.
                note[5] = True
            elif dance == 4 and 39 <= bar <= 42 and note[2] == 78:
                # Park carries G through F sharp across the beat in
                # both descents and their lighter answers.
                note[5] = True
            elif dance == 4 and bar in (39, 40) and note[2] in (76, 75):
                # Carry the first pair through E, D sharp and E.
                # The echo separates those last three notes.
                note[5] = True
            elif dance == 4 and bar in (3, 57) and i == 7:
                # The second low E–F–E turns back without a tongue stop.
                note[5] = True
            elif dance == 4 and (bar, i) in ((1, 5), (55, 5), (55, 6), (59, 2)):
                # Carry B into A in both statements. On the return,
                # continue down to G sharp and later connect C to A.
                note[5] = True
            elif dance == 4 and bar == 69 and i >= 4:
                note[5] = True
            width, air = fixed[i] if i in fixed else (weights[i] * unit, 0)
            note[0] = start + round(scale * (clock + elapsed))
            elapsed += width
            note[1] = start + round(scale * (clock + elapsed - air)) - note[0]
            assert note[1] > 0 and (not air or air * scale >= 6000)
        clock += span
    assert start + round(clock * scale) == final
    if air:
        notes[-1][5] = False


def schedule(soaked=False, *, phrased=False):
    with SCORE.open() as data:
        score = list(csv.DictReader((s for s in data if not s.startswith("#")), delimiter="\t"))
    assert len(score) == 2117
    notes, dances = [], []
    cursor = 0.0
    for j, (name, meter) in enumerate(DANCES, 1):
        rows = [
            r
            for r in score
            if int(r["movement"]) == j and not (j == 1 and 72 <= float(r["start"]) < 76)
        ]
        dances.append([name, round(cursor * RATE)])
        cursor += 0.32
        for i, row in enumerate(rows):
            midi, bar = int(row["midi"]), int(row["bar"])
            # Park drops three answers into the bass. Keep the source
            # edition intact. The new register changes the fingering,
            # lip, wind and approach from the preceding note. The low F
            # heard under the F5 of Bourrée bar 13 is the room, still
            # ringing with the note that opened the bar.
            if phrased and (j, float(row["start"])) in ((2, 42.25), (2, 44.25), (4, 99.5)):
                midi -= 12
            if phrased and j == 2 and float(row["start"]) == 43.5:
                # Park keeps the first G sharp up with the two high Cs.
                # The G sharp that follows the bass D stays in octave 4.
                midi += 12
            if phrased and j == 4 and bar == 10:
                # Park repeats the upper notes of bar 8 in the echo.
                # The flute edition exchanges F and G the second time.
                midi = {18.75: 79, 20.25: 77}.get(float(row["start"]), midi)
            beat = (float(row["start"]) - (0.5 if j in (2, 4) else 0)) % meter
            if not i and j == 1:
                cursor += 0.21
            beginning = not i or bar != notes[-1][3]
            breath = RESTS[j].get(bar, 0) if beginning else 0
            if soaked and j == 2 and bar == 54 and beginning:
                # Carry the last D into the B without taking a breath.
                # Give that time back to the twelve sixteenths of bar 53.
                # The next downbeat stays in place for every player.
                extra = round(breath * RATE / 12)
                for step, note in enumerate(notes[-12:]):
                    assert note[3:5] == [53, 2]
                    note[0] += step * extra
                    note[1] += extra
            cursor += breath
            bpm = mark(j, bar + beat / meter, 1)
            length = float(row["duration"]) * 60 / bpm
            # Weight the bass of a broken chord and the second beat in a sarabande.
            shape = 1.10 if beat % 1 == 0 else 0.96
            if j == 3:
                shape = 1.12 if beat == 1 else 1.035 if beat == 0 else 0.96
            if j == 4:
                shape = 1.08 if beat == 0 else 0.98
            if j == 1 and midi <= 71 and i and notes[-1][2] - midi >= 7:
                shape *= 1.28
            if bar == 1 and j == 1:
                shape = [
                    1.98,
                    1.29,
                    0.81,
                    0.92,
                    0.85,
                    0.88,
                    1,
                    1.63,
                    1,
                    0.9,
                    0.84,
                    0.85,
                    0.85,
                    0.88,
                    0.93,
                ][i]
            if bar == 1 and j == 3 and beat == 0:
                shape = 1.65
            if len(rows) - i <= 8:
                shape *= 1 + 0.019 * (9 - len(rows) + i) ** 1.5
            if j == 1 and bar == 47 and beat == 1.75:
                shape = 3.38
            length *= shape
            if i == len(rows) - 1:
                length = [0, 2.43, 1.61, 3.34, 2.26][j]
            prior = notes[-1][2] if i else midi
            leap = abs(midi - prior)
            joined = (
                i
                and (not breath or phrased)
                and leap
                and (
                    row["slur"] == "1"
                    or (j == 1 and beat % 2 and (leap <= 5 or (bar <= 2 and leap <= 7)))
                    or (j == 2 and beat % 1 and leap <= 4)
                    or (j == 3 and beat and leap <= 5)
                    or (j == 4 and beat % 1 and leap <= 2 and beat < 1)
                )
            )
            if (midi <= 65 and prior > 65) or (j == 2 and 64 <= midi <= 67 and prior != midi):
                joined = False
            if phrased and j == 1 and prior == 69 and midi == 62:
                # Carry the bass down from A. A tongue stop lets the
                # octave dominate the first part of each low D.
                joined = True
            if phrased and midi == 66 and (j, bar, prior) in ((2, 17, 67), (3, 42, 72)):
                # Carry air into F sharp from G and from the Sarabande's
                # descending C. Re-tonguing here jumps a register.
                joined = True
            if phrased and (j, bar, prior, midi) == (2, 60, 66, 64):
                # One exhalation through the bottom of the descent.
                joined = True
            if soaked and prior == 64 and midi == 65 and (not breath or phrased):
                # Carry the lower mode through the E–F turn without a tongue stop.
                joined = True
            t = round(cursor * RATE)
            cursor += length
            notes.append([t, round(cursor * RATE) - t, midi, bar, j, bool(joined)])
        if phrased:
            phrase(notes[-len(rows):], rows, j)
        cursor += 3
    return notes, dances, math.ceil(cursor)


def events(notes, *, phrased=False):
    # upper auxiliary and count, Shapiro's trills and short upper mordents
    turns = {
        (2, 4, 80): (81, 9),
        (2, 10, 71): (72, 9),
        (3, 6, 76): (77, 3),
        (3, 8, 74): (76, 3),
        (3, 36, 76): (77, 3),
    }
    previous_bar = None
    attack = 0
    for t, d, m, b, j, join in notes:
        attack = attack + 1 if previous_bar == (j, b) else 1
        if phrased:
            previous_bar = j, b
            figure = FIGURES.get((j, b, attack))
            if not figure:
                yield t, d, m, b, j, join
                continue
            auxiliary, weights = figure
            boundary = t
            elapsed = 0
            for step, weight in enumerate(weights):
                elapsed += weight
                end = t + round(d * elapsed / sum(weights))
                pitch = m if (len(weights) - step) % 2 else auxiliary
                yield boundary, end - boundary, pitch, b, j, bool(step or join)
                boundary = end
            continue
        sign = turns.get((j, b, m))
        # Both Corrente trills sit on the downbeat. The same pitch
        # returns as an unmarked sixteenth later in each bar.
        if j == 2 and previous_bar == (j, b):
            sign = None
        previous_bar = j, b
        if not sign:
            yield t, d, m, b, j, join
            continue
        high, n = sign
        tr = min(0.102 * RATE, d / (n + 1))
        for r in range(n):
            start = round(t + r * tr)
            end = round(t + (r + 1) * tr) if r < n - 1 else t + d
            yield start, end - start, high if r % 2 else m, b, j, bool(r or join)


def unloaded_compliance():
    """Reference lip load, micrometres of static closure per pascal."""
    with REED.open() as source:
        next(source)  # description format
        rows = {row["key"]: row for row in csv.DictReader(source, delimiter="\t")}
    gap = rows["reed.rest_opening_m"]
    pressure = rows["reed.closing_pressure_pa"]
    assert gap["unit"] == "m" and pressure["unit"] == "Pa"
    return 1e6 * float(gap["value"]) / float(pressure["value"])


def soaked_stiffness_ratio():
    """Static change felt by the player at the same lip position."""
    blade = ROOT / "data/instruments/geometry/oboe-conservatoire-loree-authored-v1/reed-blade-derivation.tsv"
    stock = ROOT / "data/matdb/seed-v1/cane-arundo-wetdry-obataya-jws1999/properties.tsv"
    with blade.open() as source:
        next(source)
        values = {r["parameter"]: r for r in csv.DictReader(source, delimiter="\t")}
    with stock.open() as source:
        [wet] = [r for r in csv.reader(source, delimiter="\t") if r[:2] == ["scalar", "e-l-untreated-wet"]]
    assert wet[5] == values["E_L_wet"]["unit"] == "Pa"
    bend, arch = [float(values[key]["value"]) for key in ("k_bend_single", "k_shell_single")]
    return (bend * float(wet[4]) / float(values["E_L_wet"]["value"]) + arch) / (bend + arch)


# One breath through the opening E, the upper turn and the quieter reply.
# Seconds from the first attack, fractions of the player's wind and unloaded
# opening. Leave room to swell *after* releasing the tongue. The low As have
# their own change of register and don't follow this upper line.
OPENING = (
    (0.14, 0.72), (0.275, 1.03), (0.62, 0.97),
    (0.81, 0.86), (0.97, 1.00), (1.17, 0.92), (1.37, 0.95),
    (1.57, 1.07), (2.04, 1.09), (2.13, 1.06), (2.30, 0.68),
    (2.52, 0.80), (2.72, 0.73), (2.92, 0.82), (3.13, 0.79), (3.33, 0.85),
)


def ease(u):
    u = min(1, max(0, u))
    return u * u * (3 - 2 * u)


def sarabande_turn(bar, pitch, clock, attack, end, bounds, pads, wind, gap, support):
    """Play the E–F turns with a single finger, through the release to D."""
    start, down = bounds
    if attack < start and pitch not in (77, 79, 81):
        return pads, wind, gap, support
    if pitch in (79, 81):
        # Give the G and A before the shorter turn distinct releases
        # without tonguing either change.
        if pitch == 79:
            v = ease(1 + (clock - end) / (0.30 * RATE))
            wind *= 1 - 0.29 * v
            gap *= 1 - 0.21 * v
        else:
            v = ease(((clock - end) / RATE + 0.19) / 0.15)
            wind *= 1 - 0.18 * v
            gap *= 1 - 0.12 * v
    elif pitch in (76, 77):
        # Hold the E fingering. Vent its fork through hole 16 on F.
        # A new lip position for every upper note can choke the reed.
        pads = FINGER[76][0] | (1 << 19)
        if pitch == 77:
            pads |= 1 << 15
        sec = clock / RATE
        phase = math.tau * (5.1 * sec + 0.22 * math.sin(3 * sec))
        progress = max(0, (clock - start) / (down - start))
        short = bar == 15
        level = 1 - (0.04 if short else 0.06) * progress + 0.024 * math.sin(phase)
        mix = ease(((down - clock) / RATE - 0.005) / 0.125)
        wind += mix * ((6660 if short else 6510) * level - wind)
        gap += mix * ((396 if short else 383) * level - gap)
        support += mix * ((0.065 if short else 0.08) - support)
        if attack < start:
            # On the long F, swell early and let the jaw follow the air.
            v = max(0, (clock - attack) / (start - attack))
            arch = ease(v / 0.32) * (1 - ease((v - 0.43) / 0.47)) - 0.55 * (1 - ease(v / 0.26))
            # The second statement has a broader arch and less ripple.
            roll = 0.5 if bar == 6 else 0.33
            roll *= ease((v - 0.15) / 0.26) * (1 - ease((v - 0.72) / 0.28))
            jaw = roll * math.sin(phase - 1.1)
            swell = 1 if bar == 6 else 1 + 0.13 * arch
            wind *= swell * (1 + 0.18 * arch) * (1 + 0.075 * roll * math.sin(phase))
            gap *= swell * (1 + 0.12 * arch) * (1 + 0.04 * jaw)
            support += 0.12 * arch + 0.03 * jaw
        elif short:
            wind *= 1 - 0.05 * (1 - ease((clock - start) / (0.125 * RATE)))

    # The D fingering starts 5 ms before the beat. Let the lower keys
    # settle for 20 ms before uncovering the half-hole with the left index.
    since = (clock - (down - RATE // 200)) / RATE
    if pitch == 74 and attack == down and since < 0.020:
        pads &= ~(1 << 5)
    lean = ease(1 + since / 0.04) * (1 - ease((since - 0.03) / 0.10))
    return pads, wind * (1 + 0.06 * lean), gap * (1 + 0.045 * lean), support


def high_a_breath(elapsed, span):
    """Soaked player's wind in Pa, opening in µm and support after the leap."""
    v = max(0, (elapsed - 0.16) / (span - 0.16))
    dip = ease((v - 0.24) / 0.34) * (1 - ease((v - 0.58) / 0.16))
    # The lip follows the breath pulse. Narrow the slit through the
    # dip, then lean into one last swell before letting the air go.
    phase = math.tau * (4.7 * elapsed + 0.20 * elapsed**2 + 0.095 * math.sin(math.tau * v))
    depth = ease(v / 0.31) * (1 - ease((v - 0.70) / 0.25))
    jaw = math.sin(phase - 1) * depth
    wind = 11400 - 725 * dip + 620 * math.sin(phase) * depth + 275 * ease((v - 0.56) / 0.24)
    wind = min(12000, wind) * (1 - ease((elapsed - span + 0.32) / 0.32))
    height = 171 - 3 * dip + 9 * jaw
    clamp = 2.23 + 0.135 * math.cos(math.pi * v) + 0.05 * jaw + 0.06 * depth
    clamp += 0.16 * ease((elapsed - span + 0.61) / 0.50)
    return wind, height, clamp


def bass_answer(movement, bar, age, remaining, compliance):
    """Player targets for the low D and C answers, in Pa, µm and lip load."""
    if movement == 2:
        # Very short D between B and G sharp. Release the tongue early
        # and keep some lip support all the way through the leap.
        rise = ease((age + 0.010) / 0.090)
        wind = 6700 * (0.98 + 0.02 * rise)
        return wind, compliance * wind / (0.48 - 0.04 * rise), 0.13 + 0.04 * rise

    if bar == 50:
        # With the low B pad down, let the jaw yield as the air builds.
        # The player requests 55 to 57.5 µm of rest gap per kPa. The
        # vibrating opening still follows from the blade and air loads.
        rise = ease(age / 0.075)
        settle = ease((age - 0.110) / 0.120)
        wind = 7400 * (0.92 + 0.08 * rise) * (1 - 0.07 * settle)
        gap = wind * (0.055 + 0.0025 * rise)
        breath = min(1, remaining / 0.145)
        return wind * breath, gap * max(0.70, breath), 0.16 * rise

    # Static closure fraction for the two Bourrée Ds.
    rise = ease((age - 0.015) / 0.090)
    wind = 6150 * (0.96 + 0.04 * rise)
    fraction = 0.49 - 0.05 * rise
    support = 0.21 * rise
    release = 0.231 if bar == 34 else 0.090
    breath = min(1, remaining / release)
    return wind * breath, compliance * wind * max(0.70, breath) / fraction, support


def opening_breath(seconds):
    for (t, p), (end, q) in pairwise(OPENING):
        if seconds <= end:
            return p + (q - p) * ease((seconds - t) / (end - t))
    return OPENING[-1][1]


def drop_to_g_sharp(age, pads, pressure, height):
    """Release the upper register, closing the A key on the way down."""
    if age >= 0.005:
        pads &= ~(3 << 8)
    pads &= ~(1 << 10)
    arrive = ease((0.068 - age) / 0.047)
    height *= 1 - 0.012 * arrive
    pressure *= 1 + 0.043 * arrive
    shade = " 11 %.4f" % (1 - 0.177 * ease(age / 0.06))
    return pads, pressure, height, shade


def bourree_close(bar, ordinal, pitch, age, span, pressure, height, tongue):
    """Three pairs of notes on the ascent and a softer impulse on E."""
    if bar == 68 and pitch == 76:
        # At 620.96 s the pressure dips and recovers on the same E.
        # Keep the fingering and brush the reed for the second pulse.
        weight = ease((age - 0.058) / 0.084)
        pressure *= 1.199 - 0.231 * weight
        height *= 1 + 0.199 * 0.78 - (0.199 * 0.78 + 0.032) * weight
        if 0.122 <= age < 0.142:
            tongue = 0.166
    elif (bar, ordinal) in ((67, 4), (67, 8), (68, 4)):
        release = 0.139 * ease((age - 0.024) / 0.076)
        pressure *= 1 - release
        height *= 1 - release * 0.82
    elif (bar, ordinal) in ((67, 5), (68, 1), (68, 5)):
        pressure *= 1.071
        height *= 1 + 0.071 * 0.985
    elif bar == 68 and pitch == 83:
        pressure *= 1 - 0.142
        height *= 1 - 0.142 * 0.78
    elif bar == 69 and pitch == 68 and span > 0.3:
        # Lead into the long G sharp without dragging the first A.
        weight = ease((0.097 - age) / 0.069)
        pressure *= 1 + 0.062 * weight
        height *= 1 + 0.017 * weight
        height *= 1 + 0.025 * ease((age - 0.277) / 0.249)
    return pressure, height, tongue


def sarabande_descent(ordinal, age, remaining, pads, pressure, height, support):
    """Bar 45. The upper A dies away, E takes over, then connect E–C–B."""
    change = 0
    if ordinal == 5:
        arch = ease((age - 0.091) / 0.349)
        change = 0.036 - 0.387 * arch * ease(remaining / 0.09)
        support -= 0.072 * arch
    elif ordinal == 6:
        change = 0.208 * ease((0.23 - age) / 0.19) + 0.092 * ease((0.164 - remaining) / 0.126)
    elif ordinal == 7:
        change = 0.203 * ease((0.132 - age) / 0.108) - 0.039
    elif ordinal == 8:
        change = -0.051 * ease(age / 0.094) * ease(remaining / 0.16)
        support += 0.015 * ease(age / 0.121) * ease(remaining / 0.126)
    pressure *= 1 + change
    height *= 1 + change * 0.965
    if ordinal == 6:
        # Prepare the jaw under the E. Start the C fingering
        # while E still sounds. Keep the tongue off throughout.
        height *= 1 - 0.034 * ease((0.143 - remaining) / 0.087)
        if remaining < 0.018:
            pads = 7697600
        weight = ease((0.05 - remaining) / 0.039)
        pressure += (6970 - pressure) * weight
        height += (307 - height) * weight
    elif ordinal == 7:
        weight = ease((0.058 - age) / 0.041)
        pressure *= 1 + 0.064 * weight
        height *= 1 + 0.039 * weight
    elif ordinal == 9:
        # Soften the first A before tonguing the second.
        weight = ease((0.26 - remaining) / 0.203)
        pressure *= 1 - 0.118 * weight
        height *= 1 - 0.092 * weight
    return pads, pressure, height, support


def high_b_after_leap(age, pressure, height, support):
    """Unwind the short-note embouchure once a sustained B speaks."""
    # The initial squeeze helps the upper register start after G or D.
    # Keeping it through the swell drives B sharp. Carry a little more
    # air on the first pulse as the pressure and lip load come down.
    settle = ease((age - 0.006) / 0.045)
    level = 1 - 0.22 * ease((age - 0.089) / 0.204)
    pressure *= 1 + settle * (level / 1.08 - 1)
    height *= 1 + settle * (level / 0.939 - 1)
    support -= 0.04 * settle
    swing = math.sin(math.tau * (4.84 * age + 0.30 * age**2 - 0.12))
    depth = ease(age / 0.052) * ease((0.54 - age) / 0.075)
    pulse = depth * (0.11 * swing + 0.032 * ease((0.14 - age) / 0.07))
    pressure *= 1 + pulse
    height *= 1 + 0.88 * pulse
    support += 0.015 * swing * depth
    ease_off = 1 - 0.07 * ease((age - 0.101) / 0.235)
    return pressure * (1 - 0.21 * ease_off), height * (1 - 0.195 * ease_off), support


# Places to take air in the phrased reading, by the bar it leads into.
# Park's audible catches include the two before the first high ending,
# the long pause before the Sarabande returns and the pickup in IV.
# The length of the draw (ms) and net inspiratory effort (Pa) are
# player assumptions. A written lift in the Bourrée need not be a breath.
INTAKES = {
    1: {7: (290, 1750), 9: (330, 1300), 12: (250, 1500), 17: (250, 1500),
        21: (650, 1100), 26: (380, 1500), 29: (300, 1300), 32: (360, 1250),
        36: (240, 1500), 42: (370, 1500), 44: (340, 1500), 46: (290, 1500)},
    2: {0: (700, 1000), 4: (280, 1100), 17: (400, 1500), 22: (550, 1200),
        26: (210, 1400), 35: (240, 1500), 42: (360, 1450), 44: (200, 1200), 57: (400, 1500)},
    3: {1: (700, 1100), 5: (470, 1200), 10: (400, 1400), 12: (230, 1200),
        17: (580, 1000), 21: (290, 1500), 25: (250, 1500), 27: (420, 1200),
        29: (290, 1000), 31: (300, 1200), 35: (510, 1100), 40: (435, 1500), 42: (210, 1100)},
    4: {0: (590, 1000), 20: (280, 1500), 29: (205, 1500), 34: (290, 1500),
        46: (390, 1450), 54: (420, 1250)},
}


def sarabande_breath(track, start, clock, compliance):
    """The opening A–B–C–E and its two returns, on one player clock.

    Return the player's pressure (Pa), free opening (µm) and lip support.
    The three statements have different durations. The breath wave keeps
    running through them while the jaw anticipates each change of key.
    """
    a, b, c, e = track[start:start + 4]
    seconds = (clock - a[0]) / RATE
    to_end = (e[0] + e[1] - clock) / RATE
    at_b = (clock - b[0]) / RATE
    at_c = (clock - c[0]) / RATE
    at_e = (clock - e[0]) / RATE
    bloom = ease((seconds - 0.09) / (0.58 if a[3] == 1 else 0.69))
    crest = ease((at_b + 0.075) / 0.37) * ease((0.2 - at_c) / 0.41)
    phase = math.tau * (4.93 * seconds + 0.03 * seconds**2 + 0.042 * math.sin(5 * seconds))
    depth = ease((seconds - 0.17) / 0.40) * ease(to_end / 0.30)
    pulse = depth * math.sin(phase) * 0.051
    lift = ease((at_b + 0.035) / 0.072)
    turn = ease((at_c + 0.036) / 0.083)
    level = 0.910 - 0.086 * lift - 0.041 * turn
    pressure = (4780 + 1410 * bloom - 67 * crest + 480 * ease(at_c / 0.40)) * (1 + pulse) * level
    closure = 0.475 + 0.010 * lift + 0.012 * turn
    height = compliance * pressure / closure * (1 + 0.012 * depth * math.sin(phase - 0.65))
    support = 0.016 + 0.032 * lift + 0.012 * turn - 0.008 * pulse

    # Lean through the C–E crossing rather than restarting at the
    # octave key. Ease the lip as the wind crests on E.
    rise = ease((at_e + 0.124) / 0.098)
    swell = ease((at_e + 0.026) / 0.365)
    give = ease((at_e - 0.336) / 0.105)
    air = (6230 + 2510 * swell - 2250 * give) * (1 + pulse)
    pressure += (air - pressure) * rise
    height += (0.053 * air * (1 + 0.007 * math.sin(phase - 0.5)) - height) * rise
    support += (0.07 - support) * rise
    cross = ease((at_e + 0.041) / 0.031) * ease((0.049 - at_e) / 0.038)
    pressure += (7350 - pressure) * cross
    height += (344 - height) * cross
    return pressure, height, support


def gestures(notes, seconds, cantabile=False, soaked=False, *, bass_reply=False, phrased=False, player=False,
             intake=False):
    # Keep the lower-register attacks when reading the revised score clock.
    bass_reply = bass_reply or phrased
    if bass_reply and not soaked:
        raise ValueError("The bass reply uses the soaked reed and its opening fingerings")
    result = []
    clock = 0
    track = list(events(notes, phrased=phrased))
    # The first A in bar 3 closes the previous line. The C after the
    # breath starts a piano answer to bar 2, growing back into bar 4.
    echo = next((i + 1 for i, n in enumerate(track) if n[4] == 1 and n[3] == 3), None) if phrased else None
    final_turn = notes[-2] if phrased else None
    if phrased:
        # E, ornamented D, C. Keep the gesture tied to written score
        # boundaries even though D expands into several finger changes.
        lead_in, trill, resolution = [n[0] for n in notes if n[4] == 3 and n[3] == 8][:3]
        turns = {}
        for (movement, bar, index), (upper, _) in FIGURES.items():
            if movement == 3 and upper == 77:
                written = [n for n in notes if n[4] == movement and n[3] == bar]
                turn, down = written[index - 1:index + 1]
                assert turn[2] == 76 and down[2] == 74 and down[5]
                turns[bar] = turn[0], down[0]
    cantabile = cantabile or soaked
    stiffness = soaked_stiffness_ratio() if soaked else 1
    free = unloaded_compliance()
    compliance = free / stiffness if soaked else 0
    # Open-pad masks and the fraction of static closure the player aims
    # to use. The vibrating gap is still solved, including contact.
    low = {
        64: (7667712, 0.43),
        65: (7634944, 0.46),
        67: (7696384, 0.43),
        68: (7698432, 0.445),
        69: (7697408, 0.46),
        71: (7697536, 0.44),
        72: (7697600, 0.44),
    } if soaked else {}
    opening_per_pa = free / 0.46 if cantabile else 0
    shading = {63: " 17 0.61", 64: " 16 0.586"}
    if soaked:
        # Leave the bell vent open and shade hole 17 only after E speaks.
        shading[64] = " 16 0.70"
    elif not cantabile:
        shading.update({62: " 18 0.55", 70: " 8 0.53"})

    def until(t, k, p, g, u, f, shade="", *, draw=0):
        nonlocal clock
        assert t >= clock
        if t > clock:
            pressure = -round(draw) if draw else round(max(0, min(12000, p)))
            result.append(f"{t - clock} {k} {pressure} {g * 1e-6:.9f} {f:.5f} {u:.5f}{shade}\n")
        clock = t

    def position(i):
        _, _, m, b, j, _ = track[i]
        k, p, g, z = FINGER[m]
        # In the Corrente the tongue cuts across G to reach F. Give
        # the blades room to reopen before that upper mode takes over.
        if m == 65 and j == 2:
            g = 300
        if m == 68 and j == 2 and not track[i][5]:
            k, p, g, z = 7682048, 5899, 293, 0.22
        if m == 67 and j == 2:
            k, p, g, z = 7725056, 6030, 353, 0
        if m == 70:
            k, p, g, z = 7698176, 6010, 303, 0.20
        if m == 71 and track[i][5]:
            k, p, g, z = 7689344, 6040, 330, 0
        if cantabile:
            # Leave hole 19 clear on the normal low D fingering. On
            # B-flat use the fork without hole 10, leaving 9 fully open.
            if m == 62:
                k, z = 7602176, 0
            if m == 70:
                k = 7697664
            if m == 76 and j in (1, 3):
                g += 12
        arc = mark(j, b, 2) - 0.5
        power = 1 + 0.20 * arc
        gap = 296 if cantabile and m == 62 else g * (1 + 0.13 * arc)
        p *= power
        if soaked:
            if m < 75:
                p *= stiffness
            if m == 73:
                # Open the side G sharp key under the C sharp fingering.
                k |= 1 << 11
            if m == 76:
                # Vent E through the low C sharp key as well. This gives
                # the upper voice room to carry over the bass in a slur.
                k |= 1 << 19
                p *= 0.98
                z += 0.06
            if 77 <= m <= 84:
                p *= 1.03
                gap *= 0.98
                z += 0.10
            if m == 84:
                # Use the second octave C fingering with the side
                # G sharp key open, instead of venting through hole 6.
                k = 7699649
            if m == 93:
                # Fork high A on the B fingering. Open the C vent (7)
                # with the lower octave vent (3) to break the low mode,
                # and vent the lower joint through low C sharp as on E.
                k, gap = 7693508 | (1 << 19), 171
            if m in low:
                k, fraction = low[m]
                if m == 69:
                    # Fork the low A with hole 17 closed.
                    k &= ~(1 << 16)
                if m == 67 and track[i][1] >= 0.4 * RATE:
                    # Hold the low B key down on sustained Gs. The short
                    # figures use the straight fingering and a firmer lip.
                    k &= ~(1 << 20)
                if m == 68:
                    p = 6200
                if m in (71, 72):
                    p = min(p, 5400 if m == 71 else 5200)
                gap, z = compliance * p / fraction, 0
        return k, p, gap, z

    def vented_f(i):
        # A fully closed fork too early in these figures leaves the
        # upper mode sounding for the first part of the low note. Give
        # the right hand the same cue for key lead and partial closure.
        _, _, m, b, j, joined = track[i]
        if not player or joined:
            return False
        return (m == 65 and (j, b) in ((2, 3), (2, 29), (4, 13))) or (
            m == 66 and j == 2 and b in (23, 25, 60)
        )

    def side_g(i):
        # The upper hand can leave the side key partway up on these
        # descents. Keep it seated through the ascending F sharp–G.
        _, _, m, b, j, joined = track[i]
        if not player or m != 67:
            return False
        if j == 1:
            return not joined or b in (7, 20, 32)
        if j == 3:
            return b in (7, 24) and not joined
        return j == 4 and b in (7, 8, 9, 10, 18, 35, 42, 49)

    # Depth of the four releases over the returning G pedal.
    bass_fall = {(29, 9): 1, (30, 1): 0.45, (30, 9): 0.72, (31, 1): 0.52}
    # In the Bourrée the key can stay down for much longer than
    # the note sounds. Time of tongue return (s) and initial effort.
    short_strokes = {
        (24, 5): (0.106, 0.972), (24, 6): (0.157, 0.906),
        (47, 3): (0.229, 0.871), (47, 6): (0.250, 1.0),
    }

    def lead(i):
        t, _, m, b, j, joined = track[i]
        if not i or t > track[i - 1][0] + track[i - 1][1]:
            return 6000
        if not soaked and j == 1 and b <= 3 and joined:
            # Fingers lead the beat through the first two fourths, the
            # answer in the bass and its repeat. The tongue stays off.
            if b == 1 and m == 76:
                return (14 if track[i - 1][2] == 69 else 12) * (RATE // 1000)
            if b == 1 and m == 80 and i > 8:
                return 9 * (RATE // 1000)
            if b in (2, 3) and m == 72 and track[i - 1][2] == 69:
                return 17 * (RATE // 1000)
            if b in (2, 3) and m == 76 and track[i - 1][2] == 72 and track[i - 2][2] == 69:
                return 11 * (RATE // 1000)
        if vented_f(i):
            lead_ms = 18 if track[i - 1][2] == 72 else 15 if b in (23, 25) else 16
            return lead_ms * (RATE // 1000)
        if side_g(i):
            return 16 * (RATE // 1000)
        if phrased and (j, b, m) == (1, 17, 69) and track[i - 1][2] == 70:
            # Briefly touch the reed while the B flat key closes.
            return round(0.005 * RATE)
        if phrased and joined and m == 66 and (j, b) in ((2, 17), (3, 42)):
            # Keep the full key lead even though the tongue stays off.
            return round(0.020 * RATE)
        if phrased and joined and j == 1 and m == 62 and track[i - 1][2] == 69:
            return round(0.030 * RATE)
        return round(RATE * (0.005 if joined else 0.012 if m > 73 else 0.030 if m <= 65 else 0.020))

    for i, (t, d, m, b, j, join) in enumerate(track):
        if not i or track[i - 1][3:5] != (b, j):
            bar_start = i
        ordinal = i - bar_start + 1
        k, p, g, z = position(i)
        span = d / RATE
        opening_bass = j == 1 and b in (1, 2) and m == 69 and i > 0 and track[i - 1][2] == 76
        clear_attack = not join and not opening_bass and (m == 68 or (m == 69 and span < 0.5))
        rising_sharp = phrased and j == 3 and b in (1, 3, 5, 19, 35) and m == 68 and not join
        # On A, B-flat and sustained C the old lip motion excited competing
        # registers. The player aims for 46% of static closure under the
        # applied wind. No feedback from the sounding note.
        yield_lips = cantabile and m not in low and (m in (69, 70) or (m == 72 and span > 0.4))
        if yield_lips:
            g, z = opening_per_pa * round(p), 0
        end = t + d
        rest = i + 1 == len(track) or track[i + 1][0] > end
        rising = soaked and not rest and track[i + 1][2] - m >= 4
        stop = end if rest else end - lead(i + 1)
        lead_frames = lead(i)
        fork = vented_f(i)
        long_g = player and (j, b, m) == (3, 10, 67)
        roll_g = side_g(i) or long_g
        touch = 0.70 if lead_frames == 6000 or m <= 65 else 0.44 if j in (2, 4) else 0.22
        if m in (65, 67) and j == 2:
            touch = 0.70
        if soaked and m == 68:
            touch = 0.22
        short_sharp = soaked and m == 66 and span < 0.5
        if short_sharp:
            touch = 0.70
        single_pulse = phrased and j == 3 and m in (71, 72, 74, 76) and span > 0.4
        fermata = cantabile and m == 93
        if fermata:
            touch = 0.22 if phrased else 0.34
            z = 2.23 if soaked else 2.10

        attack_pressure = 0

        def deliver(frame, pressure, height, support, tongue, shade=""):
            nonlocal attack_pressure
            if soaked and m == 88:
                # Advance the lip clamp on high E and keep enough wind
                # for the leap. The existing breath release still applies.
                pressure *= 1.10
                height *= 0.96
                support += 0.30
            elif soaked and pressure and m <= 84:
                # Breath continues across fingers. The jaw follows a
                # little later. Let the long notes develop on their own
                # breath without a fresh accent at every pulse.
                sec = clock / RATE
                phase = math.tau * (5.1 * sec + 0.22 * math.sin(sec * 3))
                swell = 0.018 * math.sin(math.tau * (sec * 0.36 - 0.15 * math.cos(sec * 0.75)))
                depth = max(0, min(1, ((clock - t) / RATE - 0.25) / 0.45))
                if m not in (65, 69, 71, 72):
                    depth = 0
                if single_pulse:
                    # On the Sarabande's sustained middle notes, grow
                    # one continuous breath pulse within the phrase.
                    # Restarting a second oscillation on each key change
                    # can almost silence the blades between crests.
                    age = max(0, clock - t)
                    swell += 0.052 * (math.sin(math.pi * (age / d)) - 0.5)
                    strength = min(1, age / (0.35 * RATE), (end - clock) / (0.25 * RATE))
                    roll = 0.018 * strength * math.sin(phase)
                    pressure *= 1 + swell + roll
                    height *= 1 + swell + 0.75 * roll
                elif m == 69:
                    # Use one breath pulse on A. The jaw follows that same
                    # pulse, with a smaller, slightly later movement. A
                    # second note-local oscillation can repeatedly throw
                    # the blades into and out of beating on sustained As.
                    pulse = (0.009 + 0.009 * depth) * math.sin(phase)
                    # On a held A, gradually roll the lip forward on
                    # the stronger part of that pulse, easing off before
                    # the next attack or breath.
                    roll = max(0, min(1, (clock - t) / (0.55 * RATE), (end - clock) / (0.34 * RATE)))
                    roll *= math.sin(phase)
                    if phrased and (j, b) == (4, 70):
                        roll *= 0.5
                    support = max(0, support + 0.02 + 0.07 * roll)
                    pressure *= (1 + swell + pulse) * (1 + 0.03 * roll)
                    height *= (1 + swell + 0.75 * pulse - 0.003 * depth * math.cos(phase)) * (1 + 0.014 * roll)
                else:
                    pressure *= 1 + swell + (0.024 + 0.022 * depth) * math.sin(phase)
                    height *= 1 + swell + (0.009 + 0.036 * depth) * math.sin(phase + 0.35)
                if m in (69, 71, 72):
                    pressure *= 1.06
                    if m == 69:
                        height *= 1.015
                    else:
                        support += 0.06
                if m == 67:
                    if span < 0.4:
                        pressure *= 1.09
                        support += 0.05
                    else:
                        # Keep the two resonances locked as the breath
                        # eases. A wider slit permits a beating G here.
                        pressure *= 1.03
                        height *= 0.97
                if m == 68:
                    # Ease wind and jaw together once G sharp speaks.
                    age = min(1, max(0, (clock - t + lead_frames) / (0.060 * RATE)))
                    release = 1 - 0.08 * age**2 * (3 - 2 * age)
                    pressure *= 1.045 * release
                    height *= 0.97 * release
            if soaked and pressure:
                if m == 63:
                    # Leave the blades further apart on low E flat.
                    pressure *= 1.10
                    height *= 1.05
                    support += 0.03
                elif m == 66:
                    # Short F sharps overblow with the same breath and
                    # lip aperture needed to sustain a long slur.
                    pressure *= 1.14 * (0.97 if short_sharp else 1)
                    height *= 0.96 * (1.02 if short_sharp else 1)
                    support += 0.13
                elif m == 73:
                    pressure *= 1.07
                    # Carry the quarter-note C sharps over the bass in
                    # the Bourrée. Pinching instead can extinguish the
                    # note before the player takes the next breath.
                    if j == 4 and span >= 0.25:
                        pressure *= 1.04
                    support += 0.095
                elif m == 74:
                    # Hold the breath through the half-hole change. This
                    # helps D speak after a slurred E or a leap from G.
                    pressure *= 1.05
                elif m == 82:
                    # Carry the short B flat over the descending leap.
                    pressure *= 1.13
                    height *= 0.92
                    support += 0.08
                elif m == 83 and i and track[i - 1][2] <= 74:
                    # A short B after a low note needs a narrower gap
                    # while the air column is changing register.
                    pressure *= 1.08
                    height *= 0.93
                    support += 0.04
                elif m == 84 and (not i or track[i - 1][2] > 74):
                    pressure *= 0.97
                    height *= 1.02
                    support -= 0.045
                elif m == 85:
                    pressure *= 1.08
                    height *= 0.95
                    support += 0.58
                elif m == 86:
                    pressure *= 1.10
                    support += 0.18
                elif m == 87:
                    # The high D sharp can start on the lower C resonance
                    # after the leap. Roll the lip forward as on high E
                    # and sustain the wind through the change of register.
                    pressure *= 1.08
                    height *= 0.96
                    support += 0.62
                if j == 2 and b in (53, 54, 55) and m in (79, 81, 84):
                    # Keep the upper voice singing over the detached bass.
                    # As the wind eases before the leap down, close the jaw
                    # by half the fractional fall from the attack pressure.
                    # Use the command only, never the measured pressure.
                    if not attack_pressure:
                        attack_pressure = pressure
                    fall = max(0, attack_pressure - pressure)
                    height *= 1 - 0.5 * fall / attack_pressure
                    # Keep some wind under each descent until the key
                    # change. An early release can silence the upper note.
                    pressure += 0.3 * fall
                if rising:
                    # Prepare lip support over the last 50 ms of a leap.
                    # The fingers still move on their own clock. The lip
                    # actuator limits the actual speed of the change.
                    remaining = (end - clock) / RATE
                    advance = max(0, 1 - remaining / 0.050)
                    support += 1.3 * advance * max(0, other[3] - support)
                    if j == 1 and b == 1 and m == 76 and track[i + 1][2] == 81 and advance:
                        # Slur the two opening E–A fourths. Moving the lip
                        # all the way before the fingers kills the E early.
                        # Stay halfway back toward its light support while
                        # bringing the breath up under the change.
                        support = 0.5 * (support + 0.08)
                        pressure += 1200 * advance
            pads = k
            if fermata and phrased:
                # Vent the B fork through both B-flat holes. Hold the third
                # octave key a little past release of the reed. Allow for
                # the finger's own travel when the mechanism is active.
                pads |= 3 << 8
                if clock - t < round((0.094 if player else 0.230) * RATE):
                    pads |= 1 << 1
            if echo is not None and echo <= i < echo + 15:
                v = max(0, min(1, (clock - track[echo][0]) / (2.8 * RATE)))
                # Keep a little more support on D and the low G sharp.
                depth = 0.08 if m == 74 else 0.10 if m == 68 else 0.21
                level = 1 - depth * (1 - v * v * (3 - 2 * v))
                pressure *= level
                height *= level
                if m == 68 and clock - t < 0.010 * RATE:
                    pads |= (1 << 8) | (1 << 9) | (1 << 10)
                if i - echo in (0, 2, 3, 4, 6, 7, 10) and 0 < end - clock < 0.043 * RATE:
                    tongue = 0.29
            if soaked and j == 1 and i:
                previous = track[i - 1][2]
                age = (clock - t) / RATE
                if m == 69 and previous == 76:
                    # Vent both B-flat holes through the tongue release.
                    # The keys take another 10 ms to travel to their seats.
                    if age < 0.015:
                        pads |= (1 << 8) | (1 << 9)
                    release = 0.85 if age < 0.015 else 1
                    if bass_reply and b in (1, 2):
                        # Let the wind return over 75 ms as the jaw opens.
                        # The second A answers more quietly.
                        u = min(1, max(0, (age - 0.015) / 0.075))
                        level = 0.90 if b == 1 else 0.865
                        release = 0.833 + (level - 0.833) * u * u * (3 - 2 * u)
                    pressure *= release
                    height *= release
                if bass_reply and b in (2, 3) and m == 68 and previous == 77:
                    # On the descent from F5, briefly leave holes 9–11
                    # open above the G-sharp key to break the upper mode.
                    if age < 0.015:
                        pads |= (1 << 8) | (1 << 9) | (1 << 10)
                    pressure *= 0.85
                    height *= 0.85
            if soaked and j == 3 and b == 32 and m >= 80:
                # Echo the high phrase over a different bass. Bring the
                # jaw in with the wind so the high D still speaks.
                pressure *= 0.79
                height *= 0.79
            if phrased and (j, b, m) == (1, 17, 73):
                # Carry C sharp to the upward leap without pinching.
                pressure *= 1.03
            if phrased and (j, b, m) == (3, 2, 65):
                # Lean into beat two, then ease off before preparing E.
                age = max(0, clock - t) / RATE
                if age < 2:
                    swell = 1 + 0.14 * math.sin(math.pi * age / 2) ** 2
                    pressure *= swell
                    height *= swell
                # Start the next breath gesture under the sustained F.
                # Waiting for the fingers leaves the reed open while
                # the mouth pressure is still catching up on low E.
                advance = max(0, 1 - (end - clock) / (0.140 * RATE))
                level = 1 + 0.235 * advance**2 * (3 - 2 * advance)
                pressure *= level
                height *= level
            if phrased and (j, b) == (3, 28) and m in (80, 81):
                # Keep the G sharp speaking right up to the fleeting A.
                # Ease the lips as the fingers move and let the wind run
                # down through the grace note before the new breath.
                age = max(0, clock - t) / d
                if m == 80:
                    level = 1 - 0.39 * age**2
                else:
                    seconds = (clock - t) / RATE
                    level = 0.51 * (1 - 0.18 * ease(seconds / 0.095))
                    support -= 0.09 * ease((seconds + 0.006) / 0.040)
                pressure *= level
                height *= level
            if phrased and (j, b, m) == (3, 29, 68):
                # Start the new line quietly an octave below.
                level = 1 - 0.20 * (1 - max(0, clock - t) / d) ** 2
                pressure *= level
                height *= level
            if phrased and j == 4 and b in (9, 10):
                # Echo bars 7–8 with a shorter stroke. Hold a little
                # more pressure under the low G in each broken chord.
                level = 0.87 if m == 67 else 0.79
                pressure *= level
                height *= level
                if track[i + 1][3] <= 10 and 0 < end - clock <= 0.036 * RATE:
                    tongue = 0.32
            if phrased and (j, b, m) == (4, 11, 67) and span > 0.2 and clock - t >= 0.088 * RATE:
                # Lift before the repeated G. Keep the finger down.
                tongue = 0.48
            if phrased and j == 4 and m == 64 and span < 0.2 and track[i - 1][2] == 76:
                # On both octave drops in the Bourrée's E–F figure,
                # push through the tongue release. E5 otherwise hangs
                # on for most of the short low E. The longer entry
                # after the breath uses its own attack.
                pressure *= 1 + 0.095 * max(0, 1 - max(0, clock - t) / (0.060 * RATE))
            if phrased and (j, b, m) == (4, 60, 81):
                # Separate the two As with the tongue, keeping the air
                # moving into E. Save the stronger wind for the second A.
                first_a = track[i + 1][2] == 81
                if first_a and 0 < end - clock <= 0.088 * RATE:
                    tongue = 0.44
                level = 0.75 if first_a else 0.865
                pressure *= level
                height *= level
            if phrased and (j, b, m) == (2, 14, 64):
                # Roll in on the short E after high C. The usual gap
                # leaves only the tail of this bass note audible.
                height *= 0.94
            if phrased and (j, b, m) == (2, 15, 83):
                # Carry B until the fingers move. Preparing the low D
                # too soon cuts this high note short.
                pressure *= 1 + 0.20 * ease((0.140 - (end - clock) / RATE) / 0.110)
            if phrased and j == 4 and (b, m) in ((34, 69), (48, 77), (50, 76)):
                # Lift the upper voice clear of each bass reply. The
                # long F can fall away further than E before low C.
                remaining = (end - clock) / RATE
                if b == 34:
                    lift = ease((0.210 - remaining) / 0.180)
                    pressure *= 1 - 0.25 * lift
                    height *= 1 - 0.03 * lift
                elif b == 48:
                    pressure *= 1 - 0.62 * ease((0.295 - remaining) / 0.265)
                else:
                    pressure *= 1 - 0.17 * ease((0.260 - remaining) / 0.145)
            if phrased and (j, b, m) in ((2, 15, 62), (4, 34, 62), (4, 48, 62), (4, 50, 60)):
                pressure, height, support = bass_answer(
                    j, b, (clock - t) / RATE, (end - clock) / RATE, compliance,
                )
                if clock < t and j == 2:
                    until(t - round(0.018 * RATE), pads, pressure, height, support, tongue)
                    tongue = 0
                elif m == 60:
                    # Seat 19 and the low B pad together. Shade 21 and
                    # leave the bottom vent clear. The former staggered
                    # closure excited the next register on the attack.
                    pads &= ~(1 << 21)
                    # Let the bottom vent open all the way. Asking the
                    # moving finger to stop part way can leave the long
                    # column ringing in its second register after E5.
                    shade = "" if player else " 20 0.83"
                    if clock < t:
                        until(t - round(0.016 * RATE), pads, pressure, height, support, tongue, shade)
                        tongue = 0
            if final_turn and (j, b) == (4, 69) and t >= final_turn[0]:
                # One breath across the whole ornament, with a little
                # more room at the resolution. No new tongue strokes.
                phase_in_turn = max(0, clock - final_turn[0]) / final_turn[1]
                level = 1 - 0.08 * (1 + math.sin(math.pi * phase_in_turn))
                pressure *= level
                height *= level
            if phrased and j == 4 and b == 70:
                if clock < t:
                    tongue = 0.12
                level = 1 - 0.32 * (max(0, clock - t) / d) ** 2
                pressure *= level
                height *= level
            if soaked and j == 4 and b in (41, 42):
                # Echo the preceding descent. Back off the wind and close
                # the jaw together, keeping more support under the bass.
                piano = 0.88 if m in (67, 69) else 0.755
                pressure *= piano
                height *= piano
                if m == 83 and track[i - 1][2] == 67:
                    support -= 0.08
                    height *= 1.02
                if not rest and 0 < end - clock <= 0.039 * RATE:
                    _, _, _, next_bar, _, slurred = track[i + 1]
                    if not slurred and next_bar in (41, 42) and (not phrased or m == 67):
                        tongue = 0.32
            if rising_sharp:
                # Carry the swell into the answering note. Let the jaw
                # open with the wind so the blades keep speaking softly.
                v = max(0, clock - t) / d
                level = (1 - 0.22 * (1 - v) ** 2) * (0.935 + 0.14 * ease(v / 0.82))
                pressure *= level
                height *= level
            if phrased:
                age = max(0, clock - t) / RATE
                progress = age / span
                level = 1
                if j == 1 and b == 1 and m > 69:
                    level = opening_breath((clock - track[0][0]) / RATE)
                    # A firmer lip lets the first A bloom without the
                    # high buzzing edge. Keep the reply light. Ease the
                    # lip back on the last A before the descent below.
                    if ordinal == 2:
                        level *= 0.95 + 0.23 * ease(progress / 0.78)
                        support += 0.19
                    elif ordinal == 3:
                        pressure *= 1.06
                        support += 0.06
                    elif ordinal in (4, 6):
                        level *= 1 + 0.12 * math.sin(math.pi * progress)
                        height *= 1.01
                        release = ease((progress - 0.54) / 0.41) if ordinal == 6 else 0
                        support += 0.18 * (1 - release)
                    # Carry the air across each descending A–E fourth.
                    # Ease the lip before the fingers move, then let the
                    # wind settle once the new fingering is in place.
                    if m == 81 and not rest and track[i + 1][2] == 76 and track[i + 1][5]:
                        remaining = (end - clock) / RATE
                        prepare = min(1, max(0, (0.090 - remaining) / 0.080))
                        support -= 0.30 * prepare
                        pressure *= 1 + 0.08 * prepare
                    elif m == 76 and join and track[i - 1][2] == 81:
                        pressure *= 1 + 0.08 * min(1, max(0, (0.065 - age) / 0.062))
                elif opening_bass:
                    # Leave hole 17 open on the two bass replies. Bring
                    # the air back after venting the upper resonance.
                    pads |= 1 << 16
                    level += (0.08 if b == 1 else 0.04) * ease(age / 0.10)
                elif j == 1 and b in (9, 10, 21, 26, 27, 29, 30) and ordinal > 9 and 71 <= m <= 84:
                    # Echo the treble over the new bass. Keep the breath
                    # behind the high E and recover into the next bar.
                    depth = 0.24 if b in (9, 10, 29, 30) else 0.16
                    level -= depth * (1 - ease((ordinal - 14 + progress) / 3))
                elif j == 2 and b in (51, 52) and m == 76:
                    # The repeated E is an accompaniment to a moving line.
                    level = 0.83 + 0.15 * ease((ordinal - 5 + progress) / 7)
                elif j == 3:
                    if b in (1, 5, 35) and m == 69:
                        if b == 1 and join and track[i - 1][2] == 68:
                            # Lean into the A after G sharp, then give back
                            # some wind before the fingers drop to low F.
                            level = 0.80 + 0.30 * ease(progress / 0.72)
                            level -= 0.06 * ease((progress - 0.66) / 0.34)
                        else:
                            level = 0.90 + 0.13 * ease(progress)
                        height *= 0.977 + 0.023 * ease(progress)
                    elif b in (1, 3, 5, 35) and m in (71, 72, 74, 76):
                        level = 0.91 + 0.09 * ease(progress)
                    elif b in (11, 13, 41, 43) and m >= 72:
                        # Start the cascading thirds under the sustained
                        # voice, growing into the descending answer.
                        level = 0.74 + 0.28 * ease((ordinal - 2 + progress) / 5)
                    elif (b, m) in ((16, 72), (18, 76)) and span > 2 and clock >= t:
                        # Carry the long C and E over a crest, then let
                        # the breath recede. Use less jaw motion than
                        # pressure variation on each breath pulse.
                        level += 0.075 * math.sin(math.tau * progress) - 0.12 * ease((progress - 0.33) / 0.62)
                        phase = math.tau * age * (4.7 + 0.34 * progress)
                        roll = (0.025 if m == 72 else 0.042) * math.sin(math.pi * progress) ** 1.4 * math.sin(phase)
                        pressure *= level + roll
                        height *= level + 0.7 * roll
                        level = 1
                elif j == 4 and b in (3, 4, 57, 58) and m in (72, 74, 76):
                    # Let the upper answer lift clear of the low E–F turn.
                    level = 1 - 0.15 * ease(progress)
                elif j == 4 and b == 30 and m == 73 and track[i - 1][2] == 69:
                    # Support the short C sharp on the way back up from A.
                    support += 0.07
                elif j == 4 and b == 54 and m == 66:
                    # Keep the lower mode through the slurred G sharp turn.
                    height *= 0.93
                    support += 0.025
                # A tongued low G sharp or A can start with an upper
                # resonance beating against the new note. Clear holes
                # 9–11 briefly, then relax the jaw. Keep the two opening
                # bass releases above, and don't interrupt slurs.
                if clear_attack:
                    if clock < t or (not rising_sharp and age < 0.015):
                        pads |= 7 << 8
                    hold, relax = (0.04, 0.15) if j == 3 else (0.025, 0.10)
                    height *= 1 - 0.04 * (1 - ease((age - hold) / relax))
                pressure *= level
                height *= level
                # In the Sarabande, pass the air from G sharp to A.
                # A takes less wind once it is ringing. Ease the air
                # before the key change and let the jaw
                # come back over the following quarter second. The echo
                # in bar 29 starts from a separate breath.
                if j == 3 and b in (1, 5, 35):
                    if m == 68 and not rest and track[i + 1][2] == 69 and track[i + 1][5]:
                        prepare = ease((0.165 - (end - clock) / RATE) / 0.16)
                        ease_off = (0.06 if b == 35 else 0.045) * prepare
                        pressure *= 1 - ease_off
                        height *= 1 - 0.8 * ease_off
                        if b != 35:
                            support += 0.0075 * prepare
                    elif m == 69 and join and track[i - 1][2] == 68:
                        carry = ease((0.31 - age) / 0.24)
                        pressure += (740 if b == 35 else 920) * carry
                        height += (41 if b == 35 else 47) * carry
                        if b != 35:
                            support += 0.015 * carry
            if phrased and (j, b, m) == (3, 7, 67) and span > 0.5:
                # A short lift at the end of the low G before A.
                pressure *= 0.95
                height *= 0.95
                if 0 < end - clock <= 0.080 * RATE:
                    tongue = 0.32
            if phrased and (j, b) == (3, 8) and lead_in < clock and t < resolution:
                # D keeps its half-hole and E its octave key. With the
                # octave key held through both, D is this oboe's D sharp.
                blend = max(0, min(1, (clock - lead_in - 0.05 * RATE) / (0.25 * RATE),
                                    (resolution - clock) / (0.10 * RATE)))
                sec = clock / RATE
                pulse = 1 + 0.021 * math.sin(math.tau * (5.1 * sec + 0.22 * math.sin(3 * sec)))
                breath = pulse * (1 - 0.06 * (clock - trill) / (resolution - trill))
                pressure += blend * (7000 * breath - pressure)
                height += blend * (378 * breath - height)
                support += blend * (0.03 - support)
            if phrased and j == 3 and b in turns:
                pads, pressure, height, support = sarabande_turn(
                    b, m, clock, t, end, turns[b], pads, pressure, height, support,
                )
            if phrased and (j, b) == (1, 47) and ordinal in (7, 8):
                # Broaden the second C. Release some wind as the lips
                # prepare the narrower opening for the held E.
                progress = max(0, clock - t) / d
                if m == 84:
                    light = 1 - ease(progress / 0.42)
                    back = ease(progress / 0.82)
                    pressure *= 1 - 0.095 * back - 0.08 * light
                    height *= 1 - 0.075 * back - 0.06 * light
                    support += 0.015 * back
                elif m == 88:
                    front = 1 - ease(progress)
                    height -= 12 * front
                    support += 0.10 * front
                    pressure *= 1 - 0.03 * (1 - front)
            if player:
                # The physical lip and keys have their own travel. Carry
                # the wind across a change instead of restarting the reed.
                if (j, b) in ((1, 1), (2, 10)):
                    # Carry both opening fourths and the descent from
                    # the Corrente trill. Ease the lip before moving
                    # the fingers and keep breath behind the new note.
                    for step in (i, i + 1):
                        if not step or not track[step][5]:
                            continue
                        pair = track[step - 1][2], track[step][2]
                        offset = (clock - track[step][0]) / RATE
                        if j == 1 and pair in ((76, 81), (81, 76)):
                            lift = ease((offset + 0.08) / 0.06) * ease((0.08 - offset) / 0.05)
                        elif j == 2 and pair == (71, 67):
                            lift = ease((offset + 0.065) / 0.04) * ease((0.085 - offset) / 0.06)
                        else:
                            continue
                        pressure *= 1 + 0.09 * lift
                        height *= 1 + 0.02 * lift
                        support = max(0, support - (0.12 if j == 1 else 0.13) * lift)
                if m == 68:
                    # Allow for the extra travel under load on both G
                    # sharp fingerings. Narrow the attack of a long swell.
                    pressure *= 1.10
                    height *= 1.1881
                    if rising_sharp and b in (1, 5, 35):
                        enter = ease((0.20 - age) / 0.11)
                        pressure *= 1 - 0.02 * enter
                        height *= 1 - 0.035 * enter
                elif j == 3 and b == 1 and m == 69 and join and track[i - 1][2] == 68:
                    # Start the A as an answer to the G sharp, leaving
                    # room for the player to grow into the low F.
                    level = 1 - 0.08 * ease((0.32 - age) / 0.24)
                    pressure *= level
                    height *= level
                elif m == 66:
                    # Vent the fork through the adjacent F key.
                    pads |= 1 << 15
                elif m == 71 and join and i and track[i - 1][2] == 76:
                    # When dropping from E, release the supporting lip
                    # as the B key moves. Keep air under the first stroke.
                    lead_out = 1 - ease(((clock - t) / RATE - 0.04) / 0.08)
                    support *= 1 - lead_out
                    pressure *= 1 + 0.065 * lead_out
                elif m == 62 and join and i and track[i - 1][2] == 69:
                    # Slur A down to D. Close the low B pad and leave
                    # the F vent up until the other keys have travelled.
                    # Settle the jaw and breath together on the long tube.
                    # The arched reed of the intake player jumps an octave
                    # with that vent up: there all fingers fall together.
                    pads &= ~(1 << 21)
                    if clock < t and not intake:
                        pads |= 1 << 15
                    carry = ease((0.12 - (clock - t) / RATE) / 0.09)
                    pressure += (6860 - pressure) * carry
                    height += (380 - height) * carry
                # With the finger plates closer to their seats, set a
                # narrower lip aperture on E and G sharp and draw the
                # lips in further in the second and third registers.
                if m in (72, 73, 74, 75, 76, 77, 78, 79, 81, 83, 84, 86, 88):
                    height *= 0.92
                if m in (73, 75, 77, 86, 88):
                    height *= 0.93
                if m == 75:
                    pads |= 1 << 19
                if m == 82:
                    height *= 1.06
                if m in (64, 68):
                    height *= 0.95
                if m == 73 and join and clock < t:
                    # Brush the tip while changing keys to clear the
                    # preceding resonance without cutting the breath.
                    tongue = 0.20
                # Give the low rising appoggiaturas room to grow before
                # the air and the jaw follow the next note.
                elapsed = max(0, clock - t) / RATE
                remaining = (end - clock) / RATE
                if rising_sharp and b in (1, 5, 35):
                    start = ease((0.25 - elapsed) / 0.13)
                    pressure *= 1 - 0.045 * start
                    height *= 1 - 0.034 * start
                if j == 3 and b in (29, 42) and m == 68 and not join:
                    # A fresh draw has cleared the preceding resonance.
                    # Seat the three release vents on the beat, before
                    # they can give the attack a short B-flat.
                    if clock >= t:
                        pads &= ~(7 << 8)
                    start = ease((0.068 - elapsed) / 0.043)
                    yield_air = ease((elapsed - 0.024) / 0.064) * ease((0.232 - elapsed) / 0.139)
                    pressure *= 1 + 0.124 * start - 0.052 * yield_air
                    height *= 1 + 0.012 * start - 0.052 * 0.8 * yield_air
                    support += 0.044 * start
                if (j, b) == (3, 1) and m == 69 and join and track[i - 1][2] == 68:
                    level = 1 - 0.065 * ease((0.33 - elapsed) / 0.24)
                    pressure *= level
                    height *= level
                if (j, b) == (3, 2) and m == 65:
                    start = ease((0.105 - elapsed) / 0.07)
                    pressure *= 1 + 0.035 * start
                    height *= 1 - 0.05 * start
                if short_sharp and (j, b) == (2, 60):
                    pressure *= 1.06
                    height *= 1.03
                    support += 0.05
                if m in (85, 87):
                    height *= 0.94
                    support += 0.12 if m == 85 else 0.18
                if m == 80:
                    # Change octave vents on the high G sharp.
                    pads ^= (1 << 1) | (1 << 2)
                if m == 88:
                    height *= 1.04
                    support += 0.07

                # Carry the turn on one column of air. Let the fingers
                # articulate C–B–C and B-flat–A–B-flat within each slur.
                # Reserve the tongue for the separated descending pairs.
                if j == 1 and b == 7 and 2 <= ordinal <= 7 and remaining < 0.052:
                    tongue = 0.30
                if j == 1 and 9 <= b <= 11:
                    detached = (b, ordinal) in ((9, 16), (10, 5), (10, 13), (11, 5))
                    if not rest and track[i + 1][5] and elapsed > 0:
                        tongue = 0
                    elif detached and remaining < 0.046:
                        tongue = 0.23
                    if (b == 10 and ordinal in (10, 11, 12, 13, 15)) or (b == 11 and 2 <= ordinal <= 5):
                        fall = 1 - 0.13 * ease((clock - t) / (d * 0.66))
                        pressure *= fall
                        height *= fall
                    if m == 88 and b != 9 and elapsed > 0:
                        tongue = 0.208 if remaining < 0.022 else 0
                # Repeated notes need a new attack even with no change
                # of fingering. Use a shorter touch on the running line.
                if not rest and m == track[i + 1][2] and (j, b) not in ((4, 11), (4, 60), (1, 2)):
                    if j == 4:
                        if remaining <= min(0.077, 0.34 * span):
                            tongue = 0.34
                        roll = 0.87 + 0.13 * ease((remaining - 0.05) / 0.13)
                        pressure *= roll
                        height *= roll
                    elif j == 2 and remaining <= 0.045:
                        tongue = 0.44
                    elif j in (1, 3) and remaining < 0.053:
                        tongue = 0.32

                # Let the pulse of the air run through the line. Lip
                # motion trails it. Attacks, the special low A replies
                # and the turns have their own breath marks above.
                reply = j == 3 and (b == 28 or (b in (1, 5, 35) and m == 69 and join))
                if pressure > 0 and 69 <= m <= 84 and span > 0.28 and not (reply or rising_sharp):
                    phase = elapsed / span
                    size = ease((span - 0.13) / 0.52)
                    arch = ease(phase / 0.64) * ease((1 - phase) / 0.40)
                    hold = ease(elapsed / 0.36) * ease(remaining / 0.34)
                    pulse = math.tau * (5.1 * clock / RATE + 0.22 * math.sin(clock * 3 / RATE))
                    motion = (0.16 + 0.84 * size) * hold
                    depth = 0.084 * (0.40 + 0.60 * size)
                    release = 1 - ease((1 - phase) / 0.39)
                    entry = ease((0.61 - phase) / 0.61)
                    scale = 1 - depth * (entry + 0.82 * release - 0.26 * arch)
                    pressure *= scale * (1 + 0.031 * motion * math.sin(pulse))
                    height *= scale * (1 + 0.058 * motion * math.sin(pulse - 0.30))
                    support = max(0, support - 0.027 * motion * math.sin(pulse))
                if (j, b) == (1, 1):
                    # Release the tongue on a narrower slit and open
                    # the jaw into the first swell. Start supporting A
                    # before the key change, with a continuous pulse.
                    sec = (clock - track[0][0]) / RATE
                    if ordinal == 1:
                        tongue = min(tongue, 0.29)
                        wave = math.tau * (5.04 * sec + 0.078 * math.sin(3.9 * sec))
                        swing = ease((sec - 0.022) / 0.127) * ease(remaining / 0.104)
                        swell = ease((elapsed - 0.008) / 0.299)
                        turn = ease((0.142 - remaining) / 0.136)
                        pressure = (4750 + 2660 * swell + 920 * turn) * (1 + 0.047 * math.sin(wave) * swing)
                        height = (248 + 134 * swell - 27 * turn) * (1 + 0.025 * math.sin(wave - 0.5) * swing)
                        support = 0.111 - 0.032 * swell + 0.108 * turn
                    elif ordinal == 2:
                        roll = ease((0.114 - elapsed) / 0.096)
                        pressure *= 0.945 * (1 - 0.054 * roll)
                        height *= 0.963 * (1 - 0.061 * roll)
                        support -= 0.081 * roll
                    elif ordinal < 8:
                        crest = ease((sec + 0.015) / 0.285) * ease((1.428 - sec) / 0.390)
                        pressure *= 0.948 + 0.037 * crest
                        height *= 0.957 + 0.026 * crest
                    if m == 80:
                        brush = ease((elapsed + 0.008) / 0.063) * ease(remaining / 0.038)
                        height *= 1 - 0.041 * brush
                        support += 0.008 * brush
                    if m == 69:
                        taper = 1 - 0.061 * ease((elapsed - 0.032) / 0.20) * ease(remaining / 0.087)
                        pressure *= taper
                        height *= taper
                    if ordinal >= 9:
                        retreat = ease((sec - 2.07) / 0.28) * ease((3.25 - sec) / 0.31)
                        fall = ease((sec - 2.68) / 0.29) * ease((3.21 - sec) / 0.19)
                        level = 1 - 0.063 * retreat - 0.027 * fall
                        pressure *= level
                        height *= level
                        support = max(0, support - 0.035 * fall)
                    if m == 81 and track[i + 1][2] == 76:
                        # Keep the lip on the blades until the key change.
                        # Letting the jaw go with the wind turned both As
                        # into a loud G sharp for the last 30 ms.
                        roll = ease((0.090 - remaining) / 0.080)
                        support += (0.50 if ordinal == 6 else 0.41) * roll
                        height *= 1 - 0.018 * roll
                    if m == 76:
                        if track[i + 1][2] == 81:
                            delay = ease((0.115 - remaining) / 0.086)
                            support = max(0, support - 0.144 * delay)
                            height *= 1 + 0.082 * delay
                        elif join:
                            height *= 1 + 0.041 * ease((0.09 - elapsed) / 0.068)
                    if ordinal == 3:
                        support -= 0.094 * ease((elapsed + 0.035) / 0.061) * ease(remaining / 0.058)
                    # Carry the quieter second E–A through the entire
                    # motion. Preparing A by pinching E makes it go sharp.
                    if ordinal == 10:
                        pulse = ease((elapsed + 0.015) / 0.084) * ease(remaining / 0.067)
                        pressure *= 1 + 0.114 * pulse
                        height *= 1 + 0.10032 * pulse
                    if ordinal in (10, 12, 14):
                        lay = ease((elapsed + 0.025) / 0.06) * ease(remaining / 0.08)
                        support += 0.038 * lay
                        height *= 1 + 0.033 * lay
                    if ordinal == 10:
                        tail = ease((elapsed - 0.062) / 0.091)
                        pressure *= 1 - 0.025 * tail
                        height *= 1 - 0.022 * tail
                    if ordinal in (9, 10):
                        start = ease((0.059 - remaining) / 0.045) if ordinal == 9 else ease((0.071 - elapsed) / 0.051)
                        pressure *= 1 + 0.074 * start
                        height *= 1 + 0.0592 * start
                if j == 1 and b in (1, 2, 3, 4):
                    # The side vents only break the old register. Seat
                    # them just as the tongue comes away. A longer overlap
                    # plays B flat before G sharp. Keep the A key (11)
                    # open on A, closed on G sharp, including the lead.
                    drop = m == 68 and not join and track[i - 1][2] in (77, 74)
                    if drop:
                        pads, pressure, height, shade = drop_to_g_sharp(elapsed, pads, pressure, height)
                    elif opening_bass:
                        if elapsed >= 0.005:
                            pads &= ~(3 << 8)
                        arrive = ease((0.068 - elapsed) / 0.047)
                        if b == 1:
                            level = 1 + 0.08 * ease((0.10 - (clock - t) / RATE) / 0.10)
                            pressure *= level
                            height *= level
                        height *= 1 + (0.030 if b == 1 else 0.037) * arrive
                        pressure *= 1 + (0.083 if b == 1 else 0.129) * arrive
                    if b in (3, 4) and ordinal == 1 and elapsed >= 0.005:
                        pads &= ~(3 << 8)
                    if b == 4 and ordinal == 1:
                        # Two unequal pulses on A. Lean as the tongue
                        # releases, then leave room for the slurred C.
                        land = ease((0.072 - elapsed) / 0.054)
                        front = ease((elapsed + 0.016) / 0.056) * ease((0.144 - elapsed) / 0.082)
                        dip = ease((elapsed - 0.064) / 0.073) * ease((0.224 - elapsed) / 0.060)
                        swell = ease((elapsed - 0.147) / 0.102) * ease((remaining - 0.022) / 0.109)
                        close = ease((0.119 - remaining) / 0.106)
                        shape = 0.102 * front - 0.108 * dip + 0.08 * swell - 0.175 * close
                        pressure *= 1 + shape + 0.087 * land
                        height *= 1 + 0.971 * shape + 0.044 * land
                        support += 0.042 * land
                    if b in (2, 3):
                        # Lead with the upper joint on C–E and keep the
                        # air behind the fork as the hand closes.
                        if m == 72 and track[i + 1][2] == 76:
                            if remaining < 0.019:
                                pads = FINGER[76][0] | (1 << 19)
                            enter = ease((0.070 - remaining) / 0.052)
                            pressure *= 1 + 0.126 * enter
                            height *= 1 + 0.06552 * enter
                        if m == 76 and join and track[i - 1][2] == 72 and elapsed < 0.029:
                            pressure *= 1.068
                            height *= 0.979
                        if m == 77:
                            support += 0.130 * ease((elapsed + 0.008) / 0.042) * ease(remaining / 0.045)
                        if m == 80:
                            support += 0.10 * ease((elapsed + 0.02) / 0.042) * ease(remaining / 0.031)
                if j == 3 and b in (1, 2, 5, 35):
                    carry = ease((0.16 - elapsed) / 0.13)
                    if b != 2 and ordinal <= 4:
                        pressure, height, support = sarabande_breath(track, bar_start, clock, compliance)
                        if ordinal == 1:
                            tongue = min(tongue, 0.264)
                        elif m == 72:
                            push = 1 + 0.015 * ease((0.061 - remaining) / 0.052)
                            pressure *= push
                            height *= push
                            # Thumb just before the right hand. Leave
                            # the lower vent open for the start of E.
                            if remaining < 0.011:
                                pads |= 1 << 2
                            if remaining < 0.009:
                                pads = 7667716
                        elif m == 76:
                            if elapsed < 0.036:
                                pads |= 1 << 19
                            else:
                                pads &= ~(1 << 19)
                            height *= 1 - 0.011 * (1 - ease((elapsed - 0.014) / 0.052))
                            rise = ease((0.098 - elapsed) / 0.063)
                            pressure *= 1 + 0.06 * rise
                            height *= 1 + 0.013 * rise
                            height *= 1 + 0.013 * ease((elapsed - 0.25) / 0.069)
                    if m == 68:
                        # Leave a little of the G sharp stroke in hand.
                        # With less lift, the approach to A needs less air.
                        shade = " 11 0.8"
                        relax = ease((elapsed - 0.06) / 0.20)
                        pressure *= 1 - 0.04 * relax
                        height *= 1 - 0.0388 * relax
                        if b != 2 and ordinal == 5:
                            # Light contact at the octave drop. Leave
                            # room for the lower voice to swell into A.
                            tongue = min(tongue, 0.20 if clock < t else 0.24)
                            dip = ease((elapsed - 0.012) / 0.061) * ease((0.29 - elapsed) / 0.134)
                            pressure *= 1 - 0.032 * dip
                            height *= 1 - 0.028 * dip
                            wave = math.sin(math.tau * (4.78 * elapsed + 0.28 * elapsed**2))
                            onset = ease((elapsed - 0.13) / 0.192)
                            pressure *= 1 + (0.022 * wave - 0.012) * onset
                            height *= 1 + (0.012 * wave - 0.008) * onset
                            # Bring the air back under the note before
                            # the reed can stop and speak a second time.
                            carry_in = ease((elapsed - 0.070) / 0.032) * ease((0.158 - elapsed) / 0.043)
                            pressure *= 1 + 0.12 * carry_in
                            height *= 1 + 0.08 * carry_in
                            support += 0.05 * carry_in
                            # Hole 12 stays partly open. The quiet answer
                            # takes less key travel than the two statements.
                            release = ease((elapsed - 0.090) / 0.090)
                            if b == 5:
                                lift = 0.8 - 0.112 * ease((0.181 - elapsed) / 0.147)
                                lift = 0.70 + (lift - 0.70) * release
                                settle = ease((0.246 - elapsed) / 0.13)
                                pressure *= 1 - 0.101 * settle
                                height *= 1 - 0.078 * settle
                            else:
                                initial, middle = (0.73, 0.82) if b == 1 else (0.70, 0.86)
                                early = ease((0.050 - elapsed) / 0.020)
                                height *= 1 - 0.02 * early
                                lift = initial * early + (middle + (0.8 - middle) * release) * (1 - early)
                            shade = f" 11 {lift:.5f}"
                    if m == 69 and join and track[i - 1][2] == 68:
                        pressure *= 1 + 0.037 * carry
                        height *= 1 + 0.037 * carry
                    if b == 2 and m == 65:
                        # Support the retreat from the long F. The lower
                        # mode can die before the fingers reach E.
                        lift = ease((elapsed - 1.58) / 0.55)
                        pulse = math.sin(math.tau * (5.05 * elapsed + 0.075 * math.sin(7 * elapsed)))
                        pulse *= ease(elapsed / 0.36) * ease(remaining / 0.28)
                        pressure *= 1 + 0.091 * lift + 0.029 * pulse
                        height *= 1 + 0.091 * lift + 0.041 * pulse
                if (j, b) == (3, 28):
                    # Emphasize F, then let C rise before the leap.
                    if m == 77:
                        crest = ease((elapsed - 0.02) / 0.25) * ease(remaining / 0.293)
                        change = -0.065 + 0.335 * crest
                        pressure *= 1 + change
                        height *= 1 + change * 0.967
                        support += 0.109 * crest
                    elif m == 76:
                        bend = ease(elapsed / 0.213)
                        change = 0.111 * ease((0.147 - remaining) / 0.105) - 0.122 * (1 - bend)
                        pressure *= 1 + change
                        height *= 1 + change * 0.844
                    elif m == 72:
                        fall = ease(elapsed / 0.13)
                        rise = ease((elapsed - 0.233) / 0.261)
                        change = 0.098 * (0.966 * rise - fall)
                        pressure *= 1 + change
                        height *= 1 + change * 0.95
                    # Keep the G sharp alive down to the last flick of
                    # the finger. The short A shares its falling wind.
                    elif m == 80:
                        close = ease((elapsed + 0.02) / 0.085)
                        crest = ease(elapsed / 0.235)
                        retreat = ease((elapsed - 0.24) / 0.68)
                        phase = math.tau * (4.73 * elapsed + 0.52 * elapsed**2)
                        pulse = math.sin(phase) * crest * ease(remaining / 0.235)
                        wind = (8310 + 310 * crest - 3440 * retreat) * (1 + 0.027 * pulse)
                        gap = compliance * wind / 0.618 * (1 + 0.005 * crest * math.sin(phase - 0.7))
                        pressure += close * (wind - pressure)
                        height += close * (gap - height)
                        support += close * (0.475 - 0.079 * retreat - support)
                        weight = ease((0.195 - elapsed) / 0.164)
                        pressure *= 1 - 0.078 * weight
                        height *= 1 - 0.078 * 0.865 * weight
                    elif m == 81:
                        retreat = ease((elapsed + 0.012) / 0.088)
                        pressure *= 1 - 0.24 * retreat
                        height *= 1 - 0.18 * retreat
                        weight = ease((0.088 - elapsed) / 0.054)
                        pressure *= 1 + 0.112 * weight
                        height *= 1 + 0.098 * weight
                        support += 0.06 * weight
                if (j, b) == (3, 45):
                    pads, pressure, height, support = sarabande_descent(
                        ordinal, elapsed, remaining, pads, pressure, height, support
                    )
                if (j, b, m) == (3, 46, 69):
                    # Start with the side vents open, then roll onto
                    # the half hole as the supporting lip comes forward.
                    # This keeps the upper partials in the quiet A.
                    settle = ease((elapsed + 0.025) / 0.091)
                    pressure += (4770 - pressure) * settle
                    height += (compliance * 4770 / 0.498 - height) * settle
                    support += (0.048 - support) * settle
                    start = ease((elapsed - 0.017) / 0.101)
                    rise = ease((elapsed - 0.20) / 0.565)
                    taper = ease((elapsed - 0.806) / 1.986)
                    crest = ease((elapsed - 0.165) / 0.36) * ease((1.40 - elapsed) / 0.49)
                    phase = math.tau * (
                        4.68 * elapsed + 0.119 * elapsed * elapsed - 0.014 * elapsed**3 + 0.058 * math.sin(4 * elapsed)
                    )
                    depth = ease((elapsed - 0.121) / 0.415) * ease((2.52 - elapsed) / 0.65)
                    pulse = math.sin(phase) * depth
                    wind = (5430 + 480 * rise - 1340 * taper + 80 * crest) * (1 + 0.017 * pulse)
                    closure = 0.492 + 0.003 * crest + 0.008 * taper
                    gap = compliance * wind / closure * (1 + 0.003 * depth * math.sin(phase - 0.64))
                    fall = ease((3.21 - elapsed) / 0.64)
                    pressure += (wind * fall - pressure) * start
                    height += (gap * (0.855 + 0.145 * fall) - height) * start
                    support += (0.074 + 0.006 * pulse + 0.029 * taper - support) * start
                    pads = 7631872
                    shade = f" 12 {(0.884 - 0.08 * taper) * start:.4f}"
                    tongue = 0.22 if clock < t else min(0.164, tongue)
                    if elapsed < 0.005:
                        pads |= 3 << 8
                    weight = ease((0.109 - elapsed) / 0.074)
                    pressure *= 1 + 0.119 * weight
                    height *= 1 + 0.037 * weight
                if (j, b, m) == (3, 18, 76) and span > 1:
                    phase = elapsed / span
                    crest = ease(phase / 0.33) * ease((1 - phase) / 0.70)
                    release = ease((phase - 0.33) / 0.62)
                    pressure *= 1 + 0.08 * crest - 0.204 * release
                    height *= 1 + 0.128 * crest - 0.204 * release
                if j == 1 and m == 88:
                    # Advance the supporting lip as the jaw opens for E.
                    # Hand the clamp back before preparing the leap to A.
                    held = span > 0.4
                    hold = ease((remaining - 0.059) / 0.077) if held else 1
                    rise = hold * ease(elapsed / 0.051) * ease(remaining / 0.035)
                    pressure *= 1 + 0.034 * rise
                    height *= 1 + 0.027 * rise
                    support += 0.025 * rise
                    support += (0.25 if b == 47 else 0.30) * hold
                    height *= 1 + (0.036 if b == 47 else 0.045) * hold
                    if held:
                        release = ease((elapsed - 0.39) / 0.37)
                        phase = math.tau * (4.82 * elapsed + elapsed**2 * 0.34)
                        pulse = ease(elapsed / 0.15) * (1 - release) * math.sin(phase)
                        pressure *= 1 + hold * (0.021 * pulse - 0.069 * release)
                        height *= 1 + hold * (0.043 * pulse - 0.079 * release)
                        support -= hold * (0.056 * pulse + 0.13 * release)
                if j == 1 and 9 <= b <= 11:
                    # The thumb moves on its own lead. Prepare the lip
                    # for E while the previous tube is still sounding.
                    if not rest and track[i + 1][2] == 88 and remaining < 0.042:
                        push = ease((0.042 - remaining) / 0.037)
                        pressure += (8550 - pressure) * push
                        height += (237 - height) * push
                        support += (1.23 - support) * push
                    if m == 88:
                        begin = ease((0.090 - elapsed) / 0.063)
                        height *= 0.952 + 0.084 * (1 - begin)
                        support -= 0.09 * begin
                if j == 1 and m == 88:
                    # Keep the lower octave vent barely clear on high E.
                    # Fully open it weakens the second and third partials.
                    lean = ease((elapsed + 0.006) / 0.053) * ease((remaining - 0.017) / 0.027)
                    support += 0.082 * lean
                    height *= 1 + 0.019 * lean
                    shade = " 2 0.093"
                    if b == 9 and ordinal > 8:
                        # An echo of the first C–B–C–E, including the E.
                        retreat = ease((elapsed + 0.009) / 0.044) * ease((remaining - 0.014) / 0.045)
                        pressure *= 1 - 0.142 * retreat
                        height *= 1 - 0.11 * retreat
                        support -= 0.028 * retreat
                        shade = " 2 0.174"
                    elif b in (10, 11):
                        # From B flat the lower mode can take over
                        # completely. Vent while the tongue lifts, then
                        # roll back as the upper register takes hold.
                        start = ease((0.042 - elapsed) / 0.0294)
                        shade = " 2 %.4f" % (0.102 + (0.38 - 0.102) * start)
                        support += 0.195 * start
                        height *= 1 + 0.064 * start
                        pressure *= 1 - 0.044 * start
                    elif b == 42:
                        # A new breath here, more time to move the thumb.
                        start = ease((0.068 - elapsed) / 0.0476)
                        shade = " 2 %.4f" % (0.104 + (0.535 - 0.104) * start)
                    if span > 0.4:
                        # Keep the lip against the cane until the tongue
                        # takes over. Unloading with the breath bent E flat.
                        leave = ease((0.189 - remaining) / 0.123)
                        support = min(2.50, support + 0.27 * leave)
                        pressure *= 1 + 0.02 * leave
                if j == 1 and b in (10, 11):
                    # Ease back on the returning B flat. Keep G and the
                    # bass in the same gesture until the second answer.
                    if m == 82 and not join:
                        part = ease((elapsed + 0.009) / 0.038)
                        fall = (0.213 if ordinal < 9 and b == 10 else 0.253) * part
                        pressure *= 1 - fall
                        height *= 1 - 0.9 * fall
                        support += 0.034 * part
                    if (b == 10 and ordinal >= 8) or (b == 11 and ordinal < 9):
                        back = ease((elapsed + 0.026) / 0.05) * ease(remaining / 0.045)
                        if m in (79, 73, 72) and ordinal not in (2, 10):
                            pressure *= 1 - 0.112 * back
                            height *= 1 - 0.112 * 0.87 * back
                        if m == 88 and (ordinal > 8 or b == 11):
                            pressure *= 1 - 0.138 * back
                            height *= 1 - 0.138 * 0.84 * back
                    if b == 11 and 2 <= ordinal <= 5:
                        answer = ease((elapsed + 0.021) / 0.056) * ease(remaining / 0.07)
                        pressure *= 1 - 0.116 * answer
                        height *= 1 - 0.116 * 0.868 * answer
                if m == 93:
                    # Retain the fork on the high A. A small jaw opening
                    # and the lip roll follow the breath through the dip.
                    shade = " 2 0.128"
                    carry = ease((elapsed - 0.25) / 0.35) * ease((remaining - 0.12) / 0.27)
                    pulse = math.sin(math.tau * (4.9 * elapsed + 0.11 * elapsed**2) + 0.75)
                    support = min(2.50, support + (0.137 + 0.158 * pulse) * carry)
                    height += (pulse - 5) * carry
                    pressure *= 1 + 0.02 * carry * pulse
                if j == 2 and b in (12, 13, 31, 32) and m >= 69 and not join and clock < t:
                    # The upper notes answer a longer bass. Use the tip
                    # only, with less travel on a repeated fingering.
                    tongue = min(tongue, 0.117 if track[i - 1][2] == m else 0.153)
                if (j, b) == (2, 13) and ordinal in (3, 4, 7, 8) and clock >= t:
                    if ordinal in (3, 7):
                        tongue = 0.128 if remaining < 0.021 else 0
                    else:
                        weight = 0.938 + 0.014 * ease(elapsed / 0.051)
                        pressure *= weight
                        height *= weight
                if j == 4:
                    if b in (3, 4, 5, 57, 58, 59, 67, 68) and m >= 69 and not join and clock < t:
                        tongue = min(tongue, 0.145)
                    if b in (3, 4, 5, 57, 58, 59):
                        # The bass moves away in the first bar. Keep
                        # the upper answers short, then let them sing
                        # through a much lighter touch on the return.
                        step = (b - 3) % 54
                        line = step + (ordinal - 1 + progress) / (8 - step)
                        if step == 0 or (step == 1 and ordinal <= 3):
                            level = 1 - 0.135 * ease((line - 0.13) / 1.29)
                            if m == 64:
                                level *= 0.995
                                if shade and elapsed > 0.036:
                                    shade = " 16 0.475"
                            elif m == 65:
                                level *= 1.063
                            elif m > 65:
                                level *= 0.964
                                if elapsed > 0 and remaining < 0.046:
                                    tongue = 0.32
                        else:
                            hush = ease((line - 1.34) / 0.35)
                            bloom = ease((line - 1.88) / 1.15)
                            level = 0.925 - 0.115 * hush + 0.165 * bloom
                            if m in (68, 69, 71):
                                level += 0.049
                            if m >= 76:
                                level *= 0.96 + 0.064 * math.sin(math.pi * progress)
                            release = 0.029 if span < 0.2 else 0.042
                            tongue = 0.151 if remaining < release else min(0.215, tongue)
                        height *= level
                        pressure *= level
                    if b in (67, 68) and not rest and track[i + 1][2] == m:
                        tongue = 0.126 if remaining < 0.034 else 0
                    # Carry the pickup, flick the ends of the answers.
                    # On the repeated G catch the reed on the falling air.
                    if b == 10 and ordinal == 5:
                        tongue = 0
                    if b == 10 and ordinal == 8 and remaining <= 0.062:
                        tongue = 0.34
                    if b == 11 and m == 67 and span > 0.2:
                        fall = ease(elapsed / 0.09) * ease(remaining / 0.125)
                        pressure *= 1 - 0.26 * fall
                        height *= 1 - 0.19 * fall
                        if elapsed >= 0.056:
                            tongue = 0.39
                    if b == 11 and m == 71 and remaining < 0.13:
                        tongue = 0.33
                # A low call and a short, distant answer. Ease the jaw
                # with the breath. The tongue catches the falling reed
                # after the first part of the upper note.
                if (j, b) in ((2, 31), (4, 13), (4, 18)):
                    answer = (
                        (j == 2 and ordinal in (3, 4))
                        or (j, b, ordinal) in ((4, 13, 3), (4, 18, 5))
                    )
                    call = (j == 2 and ordinal in (1, 2, 5, 6)) or (b == 13 and ordinal <= 2)
                    if answer:
                        rise = ease(elapsed / 0.042)
                        release = ease((elapsed - 0.032) / 0.066)
                        level = 0.779 + 0.080 * rise - 0.085 * release
                        pressure *= level
                        height *= level
                        if j == 2 and clock >= t:
                            # Let the second G speak a little more
                            # quietly and lift before the bass comes in.
                            tongue = 0
                            if ordinal == 3 and remaining < 0.079:
                                tongue = 0.23
                            if ordinal == 4 and remaining < 0.022:
                                tongue = 0.16
                            level = 1.055 if ordinal == 3 else 1.017
                            pressure *= level
                            height *= level
                        else:
                            tongue = 0.286 if elapsed > 0.074 else 0
                    elif call and elapsed > 0:
                        level = 1 - 0.115 * ease((elapsed - 0.032) / 0.082)
                        pressure *= level
                        height *= level
                        if j == 2:
                            tongue = 0.158 if remaining < 0.035 else 0
                        elif remaining < 0.051:
                            tongue = 0.303
                    elif (b, ordinal) == (18, 6):
                        support += 0.09
                        height *= 1.038
                    elif b == 13 and ordinal in (4, 5, 6):
                        level = 0.949 + 0.044 * ease((clock - t) / d)
                        pressure *= level
                        height *= level
                if (j, b) == (2, 31):
                    # The returning E under the second G gets a full
                    # column of air and a shorter stroke of the tongue.
                    if ordinal in (1, 5):
                        crest = ease((elapsed + 0.015) / 0.058) * ease((remaining - 0.017) / 0.068)
                        air = crest * (0.093 if ordinal == 5 else 0.093 * 0.62)
                        pressure *= 1 + air
                        height *= 1 + 1.04 * air
                        if clock >= t:
                            tongue = 0.16 if remaining < 0.026 else 0
                    elif ordinal in (2, 3, 4, 6, 7):
                        level = 1 - 0.01 * ease((elapsed + 0.007) / 0.043)
                        pressure *= level
                        height *= level
                if (j, b) == (4, 27) and ordinal <= 3:
                    # Touch C sharp lightly, lean on D and leave a little
                    # daylight between the two groups as E dies away.
                    if ordinal == 1:
                        air = -0.111 * ease((remaining + 0.018) / 0.065)
                    elif ordinal == 2:
                        air = 0.126 * ease((elapsed + 0.023) / 0.053) * ease(remaining / 0.062)
                    else:
                        air = -0.19 * ease((elapsed - 0.063) / 0.137)
                        if remaining < 0.051:
                            tongue = 0.195
                    pressure *= 1 + air
                    height *= 1 + 0.97 * air
                    support += 0.005 * abs(air)
                if fork:
                    # The right hand closes hole 17 on F, 15 on F sharp.
                    # Return the jaw and the wind together after the
                    # tongue lifts. Times here are rehearsed gestures.
                    answer = (j, b, ordinal) == (4, 13, 3)
                    if answer:
                        # F–C–F, the second F softer and lifted early.
                        vent, hold, close = 16, 0.042, 0.064
                        weight = ease((0.114 - elapsed) / 0.085)
                        # Stop the preceding C firmly. A lighter stroke
                        # leaves the octave under the first 30 ms of F.
                        tongue = 0.58 if clock < t else 0.27 if elapsed > 0.110 else 0
                        pressure += (5100 - pressure) * weight
                        height += (300 - height) * weight
                        support += (0.047 - support) * weight
                    else:
                        if m == 65:
                            vent, hold, close = 16, 0.047, 0.075
                            touch_limit, wind, gap, lip = 0.56, 1.15, 1.20, 0.04
                        else:
                            vent, hold, close = 14, 0.027, 0.072
                            if b == 60:
                                touch_limit, wind, gap, lip = 0.34, 1.12, 1.13, 0.14
                            else:
                                touch_limit, wind, gap, lip = 0.45, 1.11, 1.135, 0.105
                        weight = ease((0.092 - elapsed) / 0.052)
                        tongue = min(tongue, touch_limit)
                        pressure *= 1 + (wind - 1) * weight
                        height *= 1 + (gap - 1) * weight
                        support += (lip - support) * weight
                    if elapsed < close:
                        pads |= 1 << vent
                        opening = ease((close - elapsed) / (close - hold))
                        shade = f" {vent} {max(0.003, opening):.5f}"
                if (j, b, ordinal) == (2, 60, 5):
                    # Support the slurred E under the returning F sharp.
                    weight = ease((0.113 - elapsed) / 0.080)
                    pressure *= 1 + 0.04 * weight
                    height *= 1 - 0.02 * weight
                    support += 0.03 * weight
                if roll_g:
                    # Let the left little finger finish closing the
                    # side key just after the attack. Without a tongue
                    # stroke the finger needs a little more time.
                    if long_g:
                        lift, hold, close = 1.0, 0.021, 0.037
                        wind, gap = 0.16, 0.135
                    elif join and b == 32:
                        # Coming off B flat, roll off the side sooner.
                        lift, hold, close = 0.69, 0.010, 0.029
                        wind, gap = 0.115, 0.101
                    elif join:
                        lift, hold, close = 0.91, 0.014, 0.034
                        wind, gap = 0.145, 0.121
                    else:
                        lift, hold, close = 0.78, 0.009, 0.026
                        wind, gap = 0.155, 0.115
                        if clock < t:
                            tongue = 0.50
                    weight = ease((0.077 - elapsed) / 0.053)
                    pressure *= 1 + wind * weight
                    height *= 1 + gap * weight
                    support += 0.006 * weight
                    if elapsed < close:
                        pads |= 1 << 11
                        opening = lift * ease((close - elapsed) / (close - hold))
                        shade = f" 11 {max(0.002, opening):.5f}"
                    if j == 1 and (b, ordinal) in bass_fall:
                        # Four returns to the bass. Give the first
                        # room to fall away before the soft reply.
                        fall = ease((elapsed - 0.066) / (0.79 * span - 0.066))
                        loss = 0.22 * bass_fall[b, ordinal] * fall
                        pressure *= 1 - loss
                        height *= 1 - 1.04 * loss
                    elif j == 3 and b == 24:
                        enter = ease((elapsed - 0.045) / 0.085)
                        swell = -0.06 + 0.17 * ease((elapsed - 0.12) / 0.21)
                        swell -= 0.229 * ease((elapsed - 0.335) / 0.19)
                        pressure *= 1 + enter * swell
                        height *= 1 + 1.04 * enter * swell
                if j == 3 and b == 6 and m == 74 and span > 0.8:
                    # Let the D recede into the soft G. Catch the tip,
                    # then bring the following A up on the same breath.
                    fall = 0.135 + 0.116 * ease((elapsed - 0.428) / 0.568)
                    fall *= ease((elapsed - 0.014) / 0.18)
                    pressure *= 1 - fall
                    height *= 1 - 0.975 * fall
                    if remaining < 0.075:
                        tongue = max(tongue, 0.148)
                if j == 3 and b == 7 and roll_g:
                    enter = ease((elapsed - 0.048) / 0.196)
                    fall = 0.061 * enter + 0.036 * ease((elapsed - 0.325) / 0.405)
                    pressure *= 1 - fall
                    height *= 1 - 1.05 * fall
                    support += 0.02 * enter
                    catch = 0.079 * ease((elapsed - 0.626) / 0.141)
                    tongue = max(tongue, 0.24 if remaining < 0.081 else catch)
                if (j, b, ordinal) == (3, 7, 2):
                    level = 1 - 0.126 * ease((0.28 - elapsed) / 0.21)
                    pressure *= level
                    height *= level
                if long_g:
                    # Settle into G, lean into the middle of the note
                    # and ease the jaw before taking the next breath.
                    enter = ease((elapsed - 0.054) / 0.082)
                    lean = ease((elapsed - 0.180) / 0.290)
                    leave = ease((elapsed - 0.470) / 0.380)
                    amount = enter * (-0.074 + 0.174 * lean - 0.125 * leave)
                    pressure *= 1 + amount
                    height *= 1 + 1.02 * amount
                    support = 0.012 * enter
                if m == 83 and i and track[i - 1][2] <= 74 and span >= 0.5:
                    pressure, height, support = high_b_after_leap(elapsed, pressure, height, support)
                    if j == 4:
                        # Let go with air, then stop the blades. Restore
                        # the pressure behind the tongue for G sharp.
                        fall = ease((0.225 - remaining) / 0.132) * ease((remaining - 0.05) / 0.09)
                        pressure *= 1 - 0.49 * fall
                        height *= 1 - 0.195 * fall
                        if remaining < 0.124:
                            tongue = max(tongue, 0.40)
                if j == 4 and b in (22, 23):
                    if (b, ordinal) in ((22, 3), (23, 3), (23, 4), (23, 5)):
                        # Lift D before the leap. Answer with three
                        # short, separately articulated D–F–Es.
                        release = ease((elapsed - 0.050) / 0.075)
                        pressure *= 1 - 0.16 * release
                        height *= 1 - 0.115 * release
                        if remaining < (0.115 if b == 22 else 0.104):
                            tongue = 0.14
                    elif b == 23 and ordinal == 2 and remaining < 0.028:
                        tongue = 0.135
                    elif b == 23 and ordinal == 1:
                        # As in the opening descent, close the two
                        # side vents promptly to avoid an intervening B.
                        tongue = 0.40 if clock < t else 0
                        pads, pressure, height, shade = drop_to_g_sharp(elapsed, pads, pressure, height)
                if (j, b, ordinal) == (2, 45, 10):
                    pressure *= 0.91
                    height *= 0.91
                    if remaining < 0.035:
                        tongue = 0.14
                if j == 4 and (b, ordinal) in short_strokes:
                    # Ease into each separation and refill behind the
                    # tongue, ready for the next attack on the same air.
                    stop_at, level = short_strokes[b, ordinal]
                    release = ease((elapsed - 0.02) / (stop_at - 0.02)) * ease((remaining - 0.024) / 0.08)
                    loss = (0.165 if b == 24 else 0.21) * release
                    pressure *= level * (1 - loss)
                    height *= level * (1 - 0.80 * loss)
                    if elapsed > stop_at:
                        tongue = max(tongue, 0.19 if b == 24 else 0.14)
                if j == 4 and b == 24:
                    if ordinal == 4 and remaining < 0.034:
                        tongue = 0.13
                    elif ordinal == 5:
                        # Take the short A on a less open fingering.
                        if elapsed >= 0.005:
                            pads = 7627776
                        weight = ease((0.12 - elapsed) / 0.079)
                        pressure *= 1 + 0.127 * weight
                        height *= 1 + 0.056 * weight
                        support += 0.023
                    elif ordinal == 6:
                        weight = ease((0.081 - elapsed) / 0.056)
                        pressure *= 1 + 0.063 * weight
                        height *= 1 + 0.029 * weight
                        if clock < t:
                            tongue = 0.225
                if (j, b, m) == (4, 47, 69):
                    # Close both side vents promptly on the drop from G.
                    if elapsed >= 0.005:
                        pads &= ~(3 << 8)
                    weight = ease((0.072 - elapsed) / 0.042)
                    pressure *= 1 + 0.03 * weight
                    height *= 1 + 0.015 * weight
                    support += 0.013 * weight
                    if clock < t:
                        tongue = 0.495
                if j == 4 and 67 <= b <= 69:
                    pressure, height, tongue = bourree_close(b, ordinal, m, elapsed, span, pressure, height, tongue)
                if (j, b, m) == (4, 70, 69):
                    # Let the reed start freely after the turn. A little
                    # air under the tongue prevents a scoop up from G sharp.
                    start = ease((0.095 - elapsed) / 0.051)
                    pressure *= 1 + 0.129 * start
                    height *= 1 + 0.037 * start
                    if clock < t:
                        tongue = 0.22
                    if elapsed < 0.005:
                        pads |= 3 << 8
                    carry = ease((elapsed - 0.075) / 0.158)
                    relax = ease((elapsed - 0.352) / 1.342)
                    pressure *= 1 + carry * (0.151 - 0.267 * relax)
                    height *= 1 + carry * (0.151 * 0.914 * (1 - relax) - 0.116 * 0.89 * relax)
                    support += 0.024 * carry
                    fade = ease((2.034 - elapsed) / 0.548)
                    pressure *= fade
                    height *= 0.84 + 0.16 * fade
            if not soaked and j == 1 and b in (1, 2, 3):
                # The stiffer comparison blade needs its own grip. Use
                # exactly the same gesture for wood, dry air and both
                # walls of gold. Leave the initial material probe alone.
                age = max(0, (clock - t) / RATE)
                if opening_bass or (b == 3 and ordinal == 1):
                    # Fork the three low answers. Close both B-flat keys as
                    # the tongue leaves, then settle onto the A key. A
                    # partly seated key at release started a second mode.
                    pads = 7603200
                    if clock < t:
                        pads |= 3 << 8
                        tongue = 0.222
                    glide = ease((0.042 - age) / 0.032)
                    shade = f" 10 {0.78 + 0.215 * glide:.4f}"
                    lean = ease((0.085 - age) / 0.052)
                    fraction = 0.456 - 0.009 * lean
                    pressure = (6620 + 1050 * lean) * (1 + 0.012 * math.sin(math.tau * 5 * age))
                    pressure *= 1 - (0.09, 0.201, 0.218)[b - 1] * ease((age - 0.028) / 0.092)
                    height = free * pressure / fraction * (1 + 0.024 * glide)
                    pressure *= 1 + 0.05 * glide
                    support = 0.017
                    roll = ease((age - 0.003) / 0.041)
                    level = 1 - 0.092 * roll
                    pressure *= level
                    height *= level * (1 + 0.014 * roll)
                elif b == 1:
                    sec = (clock - track[0][0]) / RATE
                    if not i and age > 0.095:
                        arch = ease((age - 0.095) / 0.156)
                        wind = 6920 + 330 * math.sin(math.tau * (4.8 * age + 0.03 * math.sin(6 * age)))
                        wind += 440 * ease((age - 0.33) / 0.095)
                        pressure += arch * (wind - pressure)
                        height += arch * (free * wind / 0.419 - height)
                        support *= 1 - arch
                    if m == 76 and (i or age > 0.095):
                        sink = 1 if i else ease((age - 0.095) / 0.055)
                        shade = f" 2 {1 - 0.309 * sink:.4f}"
                        height *= 1 + 0.035 * sink
                        pressure *= 1 + 0.035 * sink
                    # Carry E under the echo. Releasing the wind as much
                    # as on A above it loses the octave on the way down.
                    arch = ease((sec - 0.151) / 0.18) * ease((0.47 - sec) / 0.13)
                    retreat = ease((sec - 2.21) / 0.28)
                    level = 1 - (0.047 if m == 76 else 0.155) * retreat + 0.11 * arch
                    pressure *= level
                    height *= level * (1 + 0.006 * retreat)
                    if m == 76 and i:
                        # Vent E on its way out of both registers of A.
                        lift = ease((0.057 - age) / 0.041)
                        pressure *= 1 + 0.11 * lift
                        height *= 1 + 0.059 * lift
                        shade = " 2 %.4f" % (0.691 + (0.622 - 0.691) * lift)
                    elif not i and cantabile:
                        onset = ease((0.147 - age) / 0.078)
                        pressure *= 1 + 0.036 * onset
                        height *= 1 - 0.033 * onset
                elif ordinal == 2 and m == 72:
                    lift = ease((0.080 - age) / 0.043)
                    pressure *= 1 - 0.055 * lift
                    height *= 1 - 0.116 * lift
                elif ordinal == 3 and m == 76:
                    lift = ease((0.075 - age) / 0.048)
                    shade = " 2 %.4f" % (1 - 0.34 * lift)
                    pressure *= 1 + 0.057 * lift
                    height *= 1 + 0.033 * lift
                elif ordinal == 5 and m == 68 and clock >= t:
                    # Crack the A key as the tongue lifts off G sharp.
                    # Leaving the key shut lets the foil jump to a
                    # second resonance halfway through the answer.
                    pads |= 1 << 10
                    shade = " 10 %.4f" % (0.075 * ease(age / 0.033))
            if rising_sharp and clock < t:
                # Break the upper resonance with a 5 ms touch during
                # the 20 ms key lead. Leaving holes 9–11 clear past
                # the beat gives a brief B before G sharp.
                until(clock + RATE // 200, pads, pressure, height, support, tongue, shade)
                tongue = 0
                if player and b in (1, 5, 35):
                    # Let the fingers finish ahead of the beat. The
                    # quiet repeat loses the low mode if they move as
                    # early as they do in the two outer statements.
                    lead_ms = 3 if b == 5 else 7
                    until(t - lead_ms * (RATE // 1000), pads, pressure, height, support, 0, shade)
                    pads &= ~(7 << 8)
            until(frame, pads, pressure, height, support, tongue, shade)

        if t - lead_frames > clock:
            ready = t - lead_frames
            if intake and b in INTAKES[j]:
                # Take the breath late in a long pause. Give the tongue
                # its approach time at the other end. A delayed pressure
                # release can still shorten the actual draw.
                duration, effort = INTAKES[j][b]
                finish = ready - RATE // 100
                begin = max(clock, finish - duration * (RATE // 1000))
                until(begin, k, 0, g, z, 0)
                while clock < finish:
                    step = min(finish, clock + RATE // 400)
                    mid = (clock + step) / 2
                    # Roll into the draw, quicker to seal than to open.
                    rise = ease((mid - begin) / (0.59 * (finish - begin)))
                    fall = ease((finish - mid) / (0.38 * (finish - begin)))
                    until(step, k, 0, g, z, 0, draw=effort * rise * fall)
            until(ready, k, 0, g, z, 0)
        other = position(i + 1) if not rest else None
        deliver(t, p, g, z, 0 if join else touch)
        # Shape a pressure arch across the sustain and let vibrato grow from it.
        singing = cantabile and j in (1, 3) and span > 0.4 and m in (69, 76, 88, 93)
        prepare_leap = cantabile and m == 88 and not rest and track[i + 1][2] == 93
        support = z
        # On the final high A the clamped lip follows even tiny jaw
        # changes. A 5 ms staircase drives a separate 1.2 kHz tone as
        # the wind dies. Sample the same motion at 24 kHz here.
        stride = 2 if phrased and fermata else 240
        for f in range(t, stop, stride):
            v = (f - t) / d
            cycles = (4.85 + 0.36 * v) * (f - t) / RATE
            if singing:
                # Carry the breath pulse across finger changes. Let its rate
                # drift with the phrase rather than retriggering at each key.
                sec = f / RATE
                cycles = 5 * sec - 0.12 * math.cos(math.tau * sec / 2.7)
            pulse = (
                math.sin(math.tau * cycles)
                * math.sin(math.pi * v) ** 0.7
                * min(1, span * 1.6)
            )
            if single_pulse:
                pulse = 0
            target = p * (1 + 0.018 * math.cos(math.pi * v) + 0.025 * pulse)
            opening = g * (1 + 0.008 * math.cos(math.pi * v) - 0.006 * pulse)
            arch = math.sin(math.pi * v)
            # Sustain high slurs across finger changes. A separate breath
            # arch on tongued notes lends weight to the beginning of a group.
            if m >= 75:
                pressure = 0.08 if not join else 0.05
                target *= 1 + pressure * (arch - 0.58) + 0.022 * pulse
                opening *= 1 - 0.017 * arch + 0.014 * pulse
            # Lean into the second beat. Relax wind and embouchure
            # together on the retreat from the Sarabande's long F.
            if span > 0.43 and j == 3 and (m == 65 or (m == 69 and not cantabile)):
                swell = math.sin(math.pi * (v**0.8))
                scale = 1 - 0.12 * v + 0.05 * swell if m > 66 else 0.92 - 0.18 * v + 0.075 * swell
                target *= scale
                opening *= scale
                if m == 65:
                    z = 0.10 * swell
                    target *= 1 - 0.011 * pulse
            # On a long tone the lips move with the wind. Return to the
            # note's load at each zero crossing without accumulating a drift.
            if soaked and m == 69:
                # Keep only the phrase and the release here. The vibrato
                # lives on the continuous player clock in deliver().
                target = p * (1 + 0.018 * math.cos(math.pi * v))
            elif singing:
                # The lips yield slightly as the breath rises. Opening and
                # support are separately slew-limited in the native voice.
                depth = 1 if m >= 88 else 0.55
                z = max(0, support - 0.16 * depth * pulse)
                target *= 1 + 0.012 * depth * pulse
                opening *= 1 + 0.025 * depth * pulse
            elif span > 0.4:
                depth = 1 if m in (69, 88, 93) else 0.4
                if m != 65:
                    z = max(0, min(2.5, support + 0.12 * depth * pulse))
                target *= 1 + 0.035 * depth * pulse
                opening *= 1 - 0.05 * depth * pulse
            if m in low:
                fraction = low[m][1]
                if m == 68:
                    # Start with a supported entrance and let the wind
                    # subside as the lips give way on a held G sharp.
                    relax = max(0, min(1, ((f - t) / RATE - 0.15) / 0.18))
                    target = p - 710 * relax
                    fraction += 0.015 * relax
                elif m in (71, 72):
                    target = min(target, 5400 if m == 71 else 5200)
            if rest:
                if long_g:
                    target *= min(1, max(0, (end - f - 0.022 * RATE) / (0.460 * RATE)))
                else:
                    target *= min(1, (end - f) / min(0.31 * RATE, d * 0.4))
            else:
                dp = 0 if j == 3 and m == 65 and span > 0.43 else other[1] - target
                ahead = max(0.024, abs(dp) / (29000 if dp < 0 else 79000))
                if rising and dp > 0:
                    # Anticipating the whole rise under the low fingering
                    # drives the blades into contact before the key moves.
                    dp *= 0.5
                target += dp * max(0, 1 - (end - f) / (RATE * ahead))
            if m in low:
                # Stop following the wind as the player takes a breath.
                opening = compliance * max(target, (0.83 if long_g else 0.70) * p) / fraction
                z = 0
                if m == 65:
                    z = 0.04 * (1 + 0.5 * pulse)
                    opening *= 1 - 0.55 * z
                elif m in (71, 72) and span > 0.4:
                    opening *= 1 - 0.018 * pulse
            elif yield_lips:
                # Yield with the breath pulse, but stop closing the jaw
                # when the air falls away at the end of the phrase.
                opening = opening_per_pa * round(max(target, 0.85 * p))
                z = 0
            elif cantabile and m == 62:
                opening, z = g, 0
            tongue = 0
            if prepare_leap:
                # Let go of the high E before the final leap in the Allemande.
                target *= 1 - 0.24 * max(0, min(1, (0.155 - (end - f) / RATE) / 0.14))
            if fermata:
                # Park leaves daylight between E and A. Hold the reed with
                # the tongue, then roll the lip forward as the breath rises.
                # This modulates the player's input, never the bore pressure.
                elapsed = (f - t) / RATE
                tongue = touch if elapsed < (0.070 if player else 0.16) else 0
                envelope = min(elapsed / 0.75, 1, (span - elapsed) / 0.5)
                roll = math.sin(math.tau * (4.6 + 0.21 * elapsed) * elapsed) * envelope
                lip_roll = 0.44 * roll if soaked else roll
                z = support + 0.37 * lip_roll
                opening = (g if soaked else FINGER[m][2]) * (1 + 0.09 * lip_roll)
                target = min(12000, target * (0.96 + 0.08 * roll))
                target *= 1 - 0.25 * max(0, min(1, (elapsed - 1.675) / 0.5))
                if phrased:
                    # Cross into the sustained breath over 300 ms.
                    mix = ease((elapsed - 0.12) / 0.30)
                    wind, height, clamp = high_a_breath(elapsed, span)
                    target += mix * (wind - target)
                    opening += mix * (height - opening)
                    z += mix * (clamp - z)
                    if player:
                        # Carry the first crest into a second, leaving
                        # time for a quiet release of the lip.
                        remaining = span - elapsed
                        attack = 1 - ease((elapsed - 0.33) / 0.66)
                        rise = ease((elapsed - 1.43) / 0.38) * ease((remaining - 0.13) / 0.39)
                        depth = ease((elapsed - 0.07) / 0.38) * ease((remaining - 0.20) / 0.18)
                        phase = math.tau * (4.9 * elapsed + 0.096 * elapsed**2 + 0.051 * math.sin(math.tau * elapsed))
                        pulse = math.sin(phase) * depth
                        target *= 1 + 0.08 * attack + 0.078 * rise + 0.036 * pulse
                        z = min(2.50, z + 0.21 * attack + 0.21 * rise + 0.037 * pulse)
                        opening += -6 * attack + 5 * math.sin(phase - 0.30) * depth
            # Sound the low notes with the key clear, then shade the open
            # hole. Limit the actuator stroke, leaving travel to the solver.
            shade = ""
            if f - t > RATE * (0.021 if m == 64 and join else 0.075 if m == 64 else 0.045):
                shade = shading.get(m, "")
                if m == 71 and join and not soaked:
                    shade = " 7 0.75"
            deliver(min(stop, f + stride), target, opening, z, tongue, shade)
    until(seconds * RATE, k, 0, g, z, 0)
    return "".join(result).encode()


def player_commands(commands):
    """Prepare the muscles before each key change on the phrased player's clock."""
    # Rehearsed time in ms to mid stroke, first spring return then closure,
    # on this particular action. Order matches the nine presses of the grip.
    # Keep the direct levers and the breath on the original clock.
    leads = {5: (12, 6), 7: (13, 9), 10: (17, 9), 12: (14, 9), 14: (12, 6),
             16: (13, 6), 21: (11, 11), 20: (11, 11), 2: (4, 5)}
    held = sum(1 << hole for hole in leads)
    changes = {}
    frame = 0

    def ahead(ms=0):
        return changes.setdefault(max(0, frame - ms * (RATE // 1000)), {})

    previous = None
    shading = []
    touching = False
    for line in commands.decode().splitlines():
        length, mask, air, gap, force, support, *shade = line.split()
        mask, force = int(mask), float(force)
        ahead().update(wind=(air, gap, support), direct=mask & ~held)
        if force or touching or previous is None:
            # Approach early, leaving the release on the written beat. The
            # tongue still has to travel to the reed to exert any force.
            if 0 < force < 0.65:
                force += 0.052
            ahead(10 if force else 0)["tongue"] = f"{force:.5f}"
        touching = force > 0
        for hole, (up, down) in leads.items():
            bit = 1 << hole
            if previous is None or (mask ^ previous) & bit:
                ahead(up if mask & bit else down)[hole] = mask & bit
        if shade or shading:
            hole = int((shade or shading)[0])
            up, down = leads.get(hole, (0, 0))
            ahead(up if mask & (1 << hole) else down)["shade"] = shade
        previous, shading = mask, shade
        frame += int(length)

    state = {"shade": []}
    rows = []
    for at, end in pairwise([*sorted(changes), frame]):
        state.update(changes[at])
        mask = state["direct"] | sum(state[hole] for hole in leads)
        air, gap, support = state["wind"]
        row = [str(end - at), str(mask), air, gap, state["tongue"], support]
        shade = state["shade"]
        if shade and mask & (1 << int(shade[0])):
            row.extend(shade)
        rows.append(" ".join(row) + "\n")
    return "".join(rows).encode()


if __name__ == "__main__":
    modes = ("--cantabile", "--soaked", "--bass-reply", "--phrased", "--player", "--intake")
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in modes):
        sys.exit("usage: oboe.py NEW_FOLDER [--cantabile|--soaked|--bass-reply|--phrased|--player|--intake]")
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=False)
    mode = sys.argv[2] if len(sys.argv) == 3 else None
    player = mode in ("--player", "--intake")
    phrased = player or mode == "--phrased"
    soaked = phrased or mode in ("--soaked", "--bass-reply")
    notes, dances, seconds = schedule(soaked=soaked, phrased=phrased)
    extra = sum(len(weights) - 1 for _, weights in FIGURES.values()) if phrased else 22
    assert len(list(events(notes, phrased=phrased))) == 2109 + extra
    controls = gestures(notes, seconds, cantabile=bool(mode), soaked=soaked,
                        bass_reply=mode == "--bass-reply", phrased=phrased, player=player, intake=mode == "--intake")
    if player:
        controls = player_commands(controls)
    (folder / "gestures").write_bytes(controls)
    (folder / "score.json").write_text(
        json.dumps(
            {
                "notes": notes,
                **({"reading": "phrased"} if phrased else {}),
                "dances": dances,
                "seconds": seconds,
                "score": sha256(SCORE.read_bytes()).hexdigest(),
                "controls": sha256(controls).hexdigest(),
            },
            separators=(",", ":"),
        )
    )
    print(len(notes), seconds, dances)
