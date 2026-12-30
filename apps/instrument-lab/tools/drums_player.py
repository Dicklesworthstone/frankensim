#!/usr/bin/env python3
"""The declared drummer: turn a reading into strokes and forces, never into sound.

usage: drums_player.py READING.tsv [--gold] > SCORE.tsv

A reading (data/instruments/phrases/drums/*.tsv) lists what was played when: time on the
recording, voice, gesture, loudness 0-100. This file decides how a body plays it: which hand,
where the stick lands, how fast it arrives, when the foot or the resting hand presses. The
score it prints is the only input of crates/fs-vkplate/examples/strike_score.rs. Every number
below is labelled measured, choice, estimate or assumption; the sources are in
data/instruments/phrases/drums.md. --gold plays the same strokes on the vessels whose films are 14-karat gold.
"""
import math
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import drums_room

DESCRIPTIONS = "data/instruments/descriptions/drums"
STAGE = Path(__file__).resolve().parents[3] / DESCRIPTIONS / "stage/places.tsv"
# The page calls the kettledrums by their place, the descriptions by their pitch.
PLACED = {"kettle-a2": "kettle-low", "kettle-d3": "kettle-high"}
LEAD_S = 0.25  # choice: silence before the first stroke

# Loudness doubles every 10 dB (Stevens), and pressure is taken as proportional to the striking
# speed, so speed = top * (loudness / 100) ** SPEED_EXPONENT. Assumption, not a measured law.
SPEED_EXPONENT = 10 / (20 * math.log10(2))
# Striking speed of the loudest stroke [m/s].
TOP_SPEED = {
    # Measured range: one professional's stick tip arrives at 1.0-1.9 (p), 3.5-5.2 (mf) and
    # 7.2-10 m/s (f). Dahl, Acoust. Sci. Tech. 32 (2011) 168, Fig. 2.
    "stick": 8.0,
    "mallet": 4.0,  # estimate; the mallet was measured at 1.4 m/s (Rhaouti et al. 1999)
}
# The flesh of a hand stiffens as it is pressed, so a slower blow is also a longer and duller one, and no single
# power of the speed gives its level. A drummer judges the blow by ear. So the whole pattern was solved, and every
# stroke's level read in the room in front of the drums by the ruler that made the reading's loudness column: energy
# above 60 Hz in the 60 ms from its arrival, less what still rang in the 30 ms before, against the median open stroke of
# the high drum. Each gesture then has a line, level [dB] = height + slope * log10(speed in m/s), from which its strokes
# strayed by 0.4 to 1.2 dB. The heights rest on one estimate, since no measured speed of a bare hand was found: the
# median open stroke arrives at 2.5 m/s.
HAND_LINES = {"finger": (-15.6, 41.0), "muted": (-21.1, 44.3), "tips": (-19.0, 48.2), "thumb": (-15.5, 40.8), "low": (-11.0, 54.7)}
# Fingers that land apart speak softer. Blows at times t on one spot drive a shape of frequency f with |sum exp(2 pi i f t)| / n of what they
# do together, for small spreads a loss of 4.34 (2 pi f)^2 var(t) dB. With one f a gesture that rule foretells every solved stroke from the
# others of its gesture within 0.5 to 0.7 dB, against 0.7 to 1.3 dB for the speed alone (194 strokes of two solved takes). The reading's
# loudness is that of the whole stroke, so the hand comes down as much faster as its own landing costs.
LANDING_HZ = {"finger": 453, "muted": 774, "tips": 385, "low": 308}
# How far from the middle the pads of the right hand's fingers land, in radii of the head. Method books say that the outer
# part of the finger strikes the edge of the drum, and no more. Both numbers are FITTED. On the small head single strokes
# were solved at 0.70, 0.80, 0.84 and 0.88. At 0.84 the last link of the finger lies on the head up to its joint at the
# rim, 1.4 cm in, and the notes at 733 and 1104 Hz stand under the lowest one nearly as on the reading's recording. The
# large head was matched on other drums: single open strokes at six places against six recorded ones of a public-domain
# pair (VCSL, CC0, BongoL_Hit), in four bands from 420 Hz to 6 kHz over the first 100 ms: 5.3 cm in from the rim.
REACH = {"high": 0.84, "low": 0.50}
# A wooden stick's laws are flatter: level per speed was read stroke by stroke from one solved shuffle, each voice in
# its own band, as (power, speed at loudness 100). The backbeat is a choice: a plain one at 5 m/s, inside the measured
# mf of one professional (3.5-5.2 m/s, Dahl, above), and a rimshot at 7 m/s, his forte. Every other voice follows from
# it: heard as free bodies in the room, each stroke stands as far under the backbeat as on the recording. The snare's
# strokes and the backbeat are compared between 250 Hz and 5 kHz, the kick between 40 and 250 Hz and over all it has,
# the hats between 3 and 12 kHz, always over the first 90 ms. A tom rings on one low note, whose level says little about
# how loud it is, so the toms are compared by A-weighted level over 60 ms. The floor tom was read from two lone strokes,
# at 5 and at 8 m/s: 2.7 dB under the rack tom at either speed. Loudness 100 on a hat would be one as loud as the
# backbeat, far beyond any arm: the reading asks for 16 to 43.
REHEARSED = {"backbeat": (1.24, 5.0), "rimshot": (1.24, 7.0), "tom": (1.2, 9.46), "floor-tom": (1.4, 11.4), "beater": (1.47, 4.17)}
# Strokes that follow one another on a tom within a tenth of a second are heard together with what still rings, and each
# lands on a head the last one left moving: up to 5 dB between two equal blows, by where in its swing the head is met.
# So the run that opens the fill was rehearsed as a run, in one solve, until each stroke stood as far under the backbeat
# as on the recording (A-weighted, 55 ms). These are the shares of the lone stroke's speed that did it.
RUN_ON_A_TOM = (1.0, 0.98, 0.91, 0.93, 0.51)
# The ghost strokes follow no single power: over nearly slack wires a stroke twice as fast is 4 dB louder at half a metre
# a second and 8 dB at two. So they were rehearsed as the hands on the bongos were: one stroke at a time, 7 cm from the
# middle, between 150 Hz and 5 kHz over 45 ms, against a rimshot of 7 m/s. In a solved shuffle, among the other strokes,
# they stand 2.1 dB higher than alone (26 strokes), which is counted in.
GHOST_SPEEDS, GHOST_LEVELS = (0.4, 0.8, 1.6, 3.2), (-22.9, -18.9, -13.0, -5.0)
# Nor do the strokes on the hi-hat. A soft stroke on a pair held shut is far weaker than its speed says, and a hard one
# makes the rims slip and chatter. Each kind was solved at several speeds under its own foot force, among the others of a
# short passage, and read between 3 and 12 kHz over 90 ms against the same rimshot. The reading's loudness was measured
# over 45 ms. Over 90 ms the recorded strokes stand higher, the half-open ones by 1.2 dB and the open ones by 2.8, so
# their levels here are lower by that much: (speeds [m/s], levels [dB]).
HAT_LINES = {"tight": ((1.5, 3.0, 6.0), (-27.7, -19.9, -13.0)),
             "half": ((2.0, 4.0, 7.0), (-22.1, -16.3, -11.3)),
             "open": ((4.0, 7.0, 10.0), (-20.4, -15.7, -12.7))}
FASTEST_STICK = 10.0  # m/s; the upper end of forte in the same measurement


def session_kit(gold):
    """What a drummer sets before playing, in place of the cards' own estimates, per piece: the rows of the description
    that the playable kit reads too. The gold set lays its own rows over them."""
    found = {}
    for name in ("session-kit.tsv", *(["session-kit.gold-14k.tsv"] if gold else [])):
        lines = (STAGE.parents[1] / name).read_text().splitlines()
        if lines[0] != "frankensim.kit-settings.v1":
            raise ValueError(f"{name}: no kit settings of this version")
        for line in lines[1:]:
            if line and not line.startswith("#"):
                word, piece, setting, value = line.split("\t")
                if word != "set":
                    raise ValueError(f"{name}: {line}")
                found.setdefault(piece, {})[setting] = value
    return found


# What strikes a bongo, hand by hand, in place of the card's one finger: mass [kg], the flesh's law F = K d^alpha
# (1 + mu d') and its patch's radius [m], then the density, radius and length of the flesh that is set moving at first
# touch, and for a pad that is round along its length too the angle [rad] at which it comes down and that radius [m]
# (without them its underside is straight and lands level). A finger is a chain of links on hinges, so the point that lands does not carry its links' whole mass: a blow
# across a free chain meets the inverse of the chain's compliance there. For three uniform links with the lengths and
# masses of data/anatomy/human/hand.json that is 1.8 g at the pad of the index finger if its last link ended at the pad,
# and 4.0 g if the link goes on for 8 mm; 1.6 to 3.9 g for the next two fingers, 2.4 to 4.6 g for the thumb. How far the
# link goes on is not in that record, so the middle case is taken, 4 mm. No joint is held stiff, which is an assumption.
# The fingers land on their pads, the thumb on its side. The flesh is that of crates/fs-biomech (pulp::FINGERTIP, and
# pulp::FINGER for the thumb's side).
# The right hand's fingers land stretched and pressed together, so their undersides count as straight (estimate). The left
# hand is loose, and each of its pads lands on its own curve: 0.030 m along the fingertips and 0.070 m along the side of
# the thumb, between the 23 to 38 mm and 60 to 74 mm measured on the hand surface of data/anatomy/human/hand_envelope.json.
BONGO_HANDS = {"right": "0.0027,5.6e7,2.862,1.5,0.006,1100,0.008,0.012",
               "left": "0.0027,5.6e7,2.862,1.5,0.006,1100,0.008,0.012,0,0.030",
               "thumb": "0.0034,2.16e7,2.368,1.5,0.011,1100,0.010,0.03,0,0.070"}


def on_line(x, xs, ys):
    """The broken line through (xs, ys), its first and last piece carried on beyond the ends."""
    i = next((i for i in range(1, len(xs) - 1) if x < xs[i]), len(xs) - 1)
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])


def speed(kind, loudness):
    if kind in HAND_LINES:
        height, slope = HAND_LINES[kind]
        return 10 ** ((20 * SPEED_EXPONENT * math.log10(loudness / 100) - height) / slope)
    if kind == "ghost":
        return math.exp(on_line(20 * SPEED_EXPONENT * math.log10(loudness / 100), GHOST_LEVELS, [math.log(v) for v in GHOST_SPEEDS]))
    if kind in HAT_LINES:
        speeds, levels = HAT_LINES[kind]
        return min(math.exp(on_line(20 * SPEED_EXPONENT * math.log10(loudness / 100), levels, [math.log(v) for v in speeds])), FASTEST_STICK)
    power, top = REHEARSED.get(kind) or (1.0, TOP_SPEED[kind])
    return min(top * (loudness / 100) ** (SPEED_EXPONENT / power), FASTEST_STICK)


def stage():
    """Where the pieces stand, the pairs of points where each set is heard, and where its player is, in the room."""
    lines = [line.split("\t") for line in STAGE.read_text().splitlines()]
    assert lines[0] == ["frankensim.stage.v1"]
    point = lambda cell: [float(c) for c in cell.split(",")]
    places = {c[1]: (point(c[2]), point(c[3])) for c in lines if c[0] == "place"}
    return (places, [(c[1], c[2], [point(c[3]), point(c[4])], c[5]) for c in lines if c[0] == "listen"],
            {c[1]: point(c[2]) for c in lines if c[0] == "player"})


def towards_player(piece, player):
    """The direction from the middle of a piece to its player, on the struck surface: (across, away)."""
    places, _, players = stage()
    at, facing = places[PLACED.get(piece, piece)]
    x, y, _ = own_frame(facing)([a - b for a, b in zip(players[player], at)])
    size = math.hypot(x, y)
    return x / size, y / size


def own_frame(facing):
    """Room directions in a piece's own frame: z out of the struck surface, y away from the player.
    The piece is turned from lying flat by the shortest way, as the page turns the drawn one."""
    size = math.hypot(*facing)
    nx, ny, nz = (c / size for c in facing)
    a = 1 / (1 + ny)
    across, out, near = (1 - a * nx * nx, -nx, -a * nx * nz), (nx, ny, nz), (-a * nx * nz, -nz, 1 - a * nz * nz)
    along = lambda axis, d: sum(p * q for p, q in zip(axis, d))
    return lambda d: (along(across, d), -along(near, d), along(out, d))


# How far a stroke strays from the place and the speed meant: standard deviations in metres and as a share.
STRAY = (0.004, 0.04)  # assumption
# A drumstick falls wider than a hand or a mallet: its tip swings 28 cm in front of the fingers. One professional's roll
# on a 14-inch snare drum, followed by cameras (arXiv 2608.19055, Fig. 3, left), lands across 118 mm of the head with
# both sticks, 76 mm of it densely. Read off that print, one hand strays by about 15 mm. Twelve are taken: at 120
# pictures a second each landing is smeared a little, and a roll is looser than a single stroke.
STICK_STRAY = (0.012, 0.012)
# How long before the stick the foot moves [s]. Measured in the Groove MIDI Dataset (Gillick, Roberts, Engel, Eck, Bamman,
# ICML 2019, CC BY 4.0: ten drummers, the pedal's position recorded). Before an open stroke that follows the last one by
# 250 to 400 ms the pedal is seen rising at least 80 ms ahead in the middle of 1315 cases, 41 ms ahead in nine of ten.
# Before a closed stroke 130 to 200 ms after an open one it is down 35 ms ahead in the middle of 260 cases; the rims
# meet 35 ms after the force begins to grow, so it begins 70 ms ahead.
FOOT_LIFTS_S, FOOT_SHUTS_S = 0.080, 0.070
# In a roll nobody aims single strokes. Ten rolls on five kettledrums (VCSL, public domain) were followed stroke by
# stroke in two bands, 1 to 3 kHz and 3 to 9 kHz, keeping only what both bands show: the time from stroke to stroke
# strays by 6.2 ms (5 to 7.4), the level by 2.6 dB (1.7 to 3.5). Five milliseconds on every stroke give the first. The
# level is shared out by estimate: 15 % in speed, the rest by where the stroke lands and how it meets the moving head.
ROLL_STRAY = (0.008, 0.15)
ROLL_LATE_S = 0.005


class Score:
    def __init__(self, pieces, name):
        self.pieces, self.events = pieces, []
        # A repeated stroke never lands twice on one spot at one speed (STRAY). Each piece has its own generator, seeded by the reading's name and the piece's, so a
        # change to one drum's part leaves the strokes of the others as they were.
        self.scatter = random.Random(name)
        self.own = {piece: random.Random(f"{name}/{piece}") for piece, *_ in pieces}

    def strike(self, t, piece, x, y, v, limb, beside=(), uneven=0.002, stray=(STRAY[0], STRAY[0]), unsteady=STRAY[1], gesture=None):
        """One blow of one limb. `beside` are further fingertips of the same hand, metres across and away from the
        first. Fingers of one hand never land quite together: each tip lies a little above or below the others, `uneven`
        metres standard deviation, and so lands late or early by that over its speed; and it is 6 % faster or slower than
        the hand (both estimates). A head's lowest note is one push of all of them: spread over a third of its period
        they take most of it away, and three equal blows a third of a millisecond apart cancel each other at 1 kHz,
        where a slap is loudest. The solver takes what strikes
        from the limb (`body` rows) and the page draws the player from it. `stray` is how far the blow lands from where
        it was aimed, towards or away from the middle of the surface and across that [m], `unsteady` how far its speed
        strays, as a share (standard deviations). `gesture` names the line of a hand that makes up for its own landing."""
        own = self.own[piece]
        size = math.hypot(x, y)
        ux, uy = (x / size, y / size) if stray[0] != stray[1] else (1.0, 0.0)
        out, across = own.gauss(0, stray[0]), own.gauss(0, stray[1])
        x, y = x + out * ux - across * uy, y + out * uy + across * ux
        v *= max(1 + own.gauss(0, unsteady), 0.5)
        late = (lambda: max(-2.1, min(2.1, own.gauss(0, 1))) * uneven) if beside else (lambda: 0.0)
        tips = [(across, away, 1 + own.gauss(0, 0.06) if beside else 1.0, late()) for across, away in ((0.0, 0.0), *beside)]
        if gesture in LANDING_HZ:
            above = [height for *_, height in tips]
            middle = sum(above) / len(above)
            spread, aimed = sum((height - middle) ** 2 for height in above) / len(above), v  # [m^2]; over the speed squared, the variance of the landing times
            for _ in range(60):
                v = aimed * 10 ** (4.343 * (2 * math.pi * LANDING_HZ[gesture] / v) ** 2 * spread / HAND_LINES[gesture][1])
        hand = sum(share for *_, share, _ in tips) / len(tips)  # the fingers differ among themselves; together they are the hand
        for across, away, share, after in tips:
            self.events.append((t + after / v, "strike", piece, f"{x + across:.4f}\t{y + away:.4f}\t{v * share / hand:.3f}\t{limb}"))

    def rim(self, t, piece, towards, v, limb, out=0.03):
        """A stick laid across the hoop: its tip lands `out` [m] from the middle of the head on the side the arm comes from,
        3 cm for a backbeat, while its shaft lands on the hoop, a millimetre later. How exactly a player joins the two was
        found measured nowhere: 1 mm and its spread of half a millimetre are estimates. They decide how much of the drum's
        own note is left in a rimshot, so no two are alike."""
        own = self.own[piece]
        # Two standard deviations at most: farther out the tip would lie where this stick cannot reach the hoop as well.
        x, y = (out * c + max(-2.0, min(2.0, own.gauss(0, 1))) * STICK_STRAY[0] for c in towards)
        v *= 1 + own.gauss(0, 0.04)
        late = own.gauss(0.001, 0.0005)
        self.events.append((t, "rim", piece, f"{x:.4f}\t{y:.4f}\t{v:.3f}\t{late:.5f}\t{limb}"))

    def force(self, t, piece, newtons, ramp):
        """Upward force on the piece's pad or rod; negative presses down."""
        self.events.append((t, "force", piece, f"{newtons:g}\t{ramp:g}"))

    def write(self, origin, ring, group):
        used = {piece for _, _, piece, _ in self.events}
        if group == "kit":  # a drum of the set that nobody strikes rings along with the others
            used |= {name for name, *_ in self.pieces if name in ("kick", "tom-12", "tom-14")}
        end = max(t for t, *_ in self.events) - origin + ring
        settings = session_kit(self.gold)
        print("frankensim.strike-score.v1")
        print(f"seconds\t{end:.3f}")
        places, listeners, _ = stage()
        listeners = [row for owner, *row in listeners if owner == group]
        print("# listen\t" + "\t".join(title for title, _, _ in listeners))
        cell = lambda p: ",".join(f"{c:.5f}" for c in p)
        # The solver skips these rows; the room stage reads them.
        for title, pair, around in listeners:
            print(f"# ears\t{title}\t{';'.join(map(cell, pair))}\t{around}")
        for name, kind, source in self.pieces:
            if name not in used:
                continue
            print(f"piece\t{name}\t{kind}\t{source}")
            at, facing = places[PLACED.get(name, name)]
            turn = own_frame(facing)
            ears = [ear for _, pair, _ in listeners for ear in pair]
            seen = [turn(p - at) for p in drums_room.points(at, ears)]
            assert all(p[2] > 0.05 for p in seen[:len(ears)]), f"{name} is heard from behind its struck surface"
            print(f"# stands\t{name}\t{cell(at)}")
            print(f"receiver\t{name}\t{';'.join(map(cell, seen))}")
            for setting, value in (settings.get(name, {}) if kind == "kit" else {}).items():
                print(f"set\t{name}\t{setting}\t{value}")
            limbs = {rest.split("\t")[3] for _, kind, piece, rest in self.events if kind == "strike" and piece == name}
            for limb, body in (BONGO_HANDS.items() if kind == "rig" and name.startswith("bongo") else ()):
                if limb in limbs:
                    print(f"body\t{name}\t{limb}\t{body}")
        # A pad's ramp may begin before the first stroke, never before the clock.
        for t, kind, piece, rest in sorted(self.events):
            print(f"{kind}\t{max(t - origin, 0.0):.5f}\t{piece}\t{rest}")


def sticking(hits, right_drum):
    """Which hand plays each stroke of (seconds, drum, ...): the course with the least trouble, where the
    trouble (a choice) is repeating with one hand, the more the sooner, crossing the hands, and moving."""
    paths = {("", "", ""): (0.0, "")}  # last hand, left hand's drum, right hand's drum: cost and hands so far
    before = -9.0
    for t, drum, *_ in hits:
        gap, before = t - before, t
        found = {}
        for (last, left, right), (cost, hands) in paths.items():
            for hand in "RL":
                l, r = (drum, right) if hand == "L" else (left, drum)
                more = cost + (40 if gap < 0.13 else 0.12 / gap) * (hand == last) + 0.3 * ((l, r) != (left, right))
                more += 1.5 * bool(l == right_drum and r and r != right_drum)
                if (hand, l, r) not in found or more < found[hand, l, r][0]:
                    found[hand, l, r] = more, hands + hand
        paths = found
    return min(paths.values())[1]


# What a timpanist does by ear: a drum that comes out weak in the room is struck harder. The room is a drum studio, and at the
# front pair it weakens the 110 Hz of the drum in A and strengthens the 147 Hz of the drum in D. Each line was read in the
# solved piece: level in front over the first 120 ms, 70 Hz to 4 kHz, as (height [dB re 1 Pa], slope for ten times the speed).
MALLET_LINES = {"D": (-10.7, 19.5), "A": (-16.7, 22.0)}


def mallet_speed(voice, loudness):
    """The drum in D sets how loud a loudness is. The other one is struck at the speed that makes it as loud there."""
    struck = speed("mallet", loudness)
    if voice == "D":
        return struck
    height, slope = MALLET_LINES["D"]
    level = height + slope * math.log10(struck)
    height, slope = MALLET_LINES[voice]
    return min(10 ** ((level - height) / slope), FASTEST_STICK)


def timpani(rows, score):
    """Two mallets on the player's side, 8 cm apart (estimate), the hands planned ahead as a timpanist does. The drums ring on through the rests: in the
    bars where the timpani play alone no hand is heard to stop them."""
    drum = {"D": "kettle-d3", "A": "kettle-a2"}
    near = {voice: towards_player(piece, "timpani") for voice, piece in drum.items()}
    # How far from the middle [m], on a head of 35.7 cm. Teachers name three to four inches from the rim and tell the
    # player to look for the spot where the note is clearest. Single strokes were solved at six places, 6 to 11 cm from
    # the rim. The drum in A has the least sound outside its own series 8 cm in. The drum in D changes by half a
    # decibel from 11 to 9 cm and is struck where Rhaouti et al. (1999) measured, 10 cm in.
    out = {"A": 0.277, "D": 0.257}
    hits = []
    for t, voice, gesture, loudness, extra in rows:
        if gesture == "stroke":
            hits.append((t, voice, loudness, STRAY))
        elif gesture == "roll":
            # Course of the roll's level in the drum's own band (120-170 Hz), read every quarter
            # second from the recording [dB below its peak], and its 12.8 strokes a second.
            course = [-5, -10, -13, -13, -17, -17, -15, -17, -18, -15, -15, -16, -13, -13, -14, -14, -11, -8, -5, -3]
            until = float(extra["until"])
            at, index = t, 0
            while at < until:
                place = min((at - t) / 0.25, len(course) - 1.001)
                low = int(place)
                level = course[low] + (course[low + 1] - course[low]) * (place - low)
                hits.append((at, voice, loudness * 2 ** ((level + 3) / 10), ROLL_STRAY))
                index += 1
                at = t + index / 12.8 + score.scatter.gauss(0, ROLL_LATE_S)
    for (t, voice, loudness, stray), hand in zip(hits, sticking(hits, "D")):
        (x, y), side = near[voice], 1 if hand == "R" else -1
        score.strike(t, drum[voice], out[voice] * x - 0.04 * side * y, out[voice] * y + 0.04 * side * x, mallet_speed(voice, loudness),
                     "right" if side > 0 else "left", stray=(stray[0], stray[0]), unsteady=stray[1])


def bongos(rows, score):
    """Right hand: index, middle and ring finger, held together as in the lesson's still picture, side by side along the
    edge on the side its arm comes from, as far in as REACH says; together means in one plane to 0.4 mm (estimate). The
    hand rests on the rim, which sets how far in the fingertips reach: to 1 mm, against 4 mm along the rim (estimates).
    Left hand: the thumb by the player's side of the rim and three fingertips (index, middle, ring) left of the middle, a
    finger's width apart and, not being held together, in one plane only to 0.6 mm: an estimate from the recording, where
    none of the 24 strokes loses its lowest note, as one would whose tips land 1.5 ms apart. It rocks between the two
    without leaving the drum, so each comes down within 2 mm of its place (estimate). How hard each stroke is comes from
    the reading alone: it holds every stroke's own loudness, so no second scatter is laid over it. The thumb strikes, stays on the
    head under the next edge stroke and fingertips, and lifts before an open stroke. That is the
    martillo's technique; the left hand's places are read, within about 1 cm, from the still picture of the lesson the
    recording belongs to. The hand behind the thumb then lies on the head with 9 N: a relaxed forearm and hand weigh
    9.3 N at the palm (body of 75 kg, de Leva, J. Biomech. 29 (1996) 1223), not always the same: 1 N standard deviation
    (estimate). It comes back lightly, 50 ms before the thumb, with just more than the 0.9 N that hold it down to the skin
    against its own rest height (`pad.suspension` times `pad.clearance` of the card), and puts its weight on behind the
    thumb within 30 ms (both times are estimates). Dropped onto the skin with its whole weight it would be a stroke of
    its own, nearly as loud as the thumb's."""
    drum = {"high": "bongo-macho", "low": "bongo-hembra"}
    radius = {"high": 0.0876, "low": 0.1054}
    thumb_down = False

    def press(t, down):
        nonlocal thumb_down
        if down != thumb_down:
            if down:
                score.force(t - 0.05, "bongo-macho", -1.2, 0.02)
            score.force(t, "bongo-macho", -9.0 + max(-2.5, min(2.5, score.own["bongo-macho"].gauss(0, 1.0))) if down else 0.0,
                        0.03 if down else 0.015)
            thumb_down = down

    for index, (t, voice, gesture, loudness, _) in enumerate(rows):
        edge, reach = radius[voice], REACH[voice] * radius[voice]
        ax, ay = (0.57, -0.82) if voice == "high" else (0.17, -0.985)  # estimate: from the right arm
        together = dict(beside=((-0.018 * ay, 0.018 * ax), (0.018 * ay, -0.018 * ax)), uneven=0.0004, stray=(0.001, 0.004), unsteady=0.0)
        if gesture == "muted":
            if index == 0:
                press(t - 0.2, True)
            score.strike(t, drum[voice], reach * ax, reach * ay, speed("muted", loudness), "right", gesture="muted", **together)
        elif gesture == "open":
            press(t - 0.06, False)
            score.strike(t, drum[voice], reach * ax, reach * ay, speed("finger" if voice == "high" else "low", loudness), "right", gesture="finger" if voice == "high" else "low", **together)
        elif gesture == "finger":
            score.strike(t, drum[voice], -0.50 * edge, 0.0, speed("tips", loudness), "left", gesture="tips", beside=((0.018, 0.0), (-0.018, 0.0)), uneven=0.0006, stray=(0.002, 0.002), unsteady=0.0)
        elif gesture == "thumb":
            score.strike(t, drum[voice], -0.015, -0.063, speed("thumb", loudness), "thumb", stray=(0.002, 0.002), unsteady=0.0)
            press(t - 0.008, True)  # the hand arrives on the head behind the blow


def kit(rows, score):
    """Right foot on the kick, left foot on the hi-hat, left hand on the snare, right on the hat.
    In a fill the hands take turns, from drum to drum, and fall a little apart on the head. The left hand's other
    strokes land 3 cm from the middle on the side the arm comes from: on the head alone, or as a rimshot where the
    reading says so ("rim")."""
    pedal = {"tight": -60.0, "half": -20.0, "foot": -80.0, "open": 12.0}  # [N], fitted on this grid: see drums.md, "The foot"
    near = {piece: towards_player(piece, "kit") for piece in ("hihat", "crash")}
    foot = None
    last, hand, before, run = -1.0, "left", None, 0

    def press(t, state, ramp=0.03):
        nonlocal foot
        if state != foot:
            score.force(t, "hihat", pedal[state], ramp)
            foot = state

    for t, voice, gesture, loudness, _ in rows:
        drum = {"snare": "snare", "high-tom": "tom-12", "low-tom": "tom-14"}.get(voice)
        if drum:
            # Nobody repeats full strokes with one hand in less than a tenth of a second.
            fill = voice != "snare" or t - last < 0.1
            hand = ("left" if hand == "right" and t - last < 0.1 else "right") if fill else "left"
            run = run + 1 if voice == before and t - last < 0.1 else 0
            last, before = t, voice
        if voice == "kick":
            # The axle of a pedal stands about 20 cm above the floor and its beater is about as long, so on a drum of
            # 18 inches it lands above the middle: 7 cm, an estimate.
            score.strike(t, "kick", 0.0, 0.07, speed("beater", loudness), "foot")
        elif voice == "snare" and gesture == "rim":
            score.rim(t, drum, (-0.62, -0.79), speed("rimshot", loudness), hand)  # the way the left stick lies: estimate
        elif voice == "snare" and gesture == "rim-out":
            # The tip farther from the middle. Of four single strokes solved for the shuffle's first one (a rimshot 3 and
            # 6 cm out, a plain stroke 10 and 14 cm out) this place stands nearest to how the recording's differs from its backbeats.
            score.rim(t, drum, (-0.62, -0.79), speed("rimshot", loudness), hand, out=0.06)
        elif voice == "snare" and gesture == "accent" and not fill:
            score.strike(t, drum, -0.62 * 0.03, -0.79 * 0.03, speed("backbeat", loudness), hand, stray=STICK_STRAY)
        elif voice == "snare":
            x, y = (0.02, 0.01) if gesture == "accent" else (0.05, -0.05)  # estimate
            score.strike(t, drum, x + (0.03 if hand == "right" else -0.03) * fill, y, speed("backbeat" if gesture == "accent" else "ghost", loudness), hand,
                         stray=STICK_STRAY)
        elif voice in ("high-tom", "low-tom"):
            score.strike(t, drum, 0.04 if hand == "right" else -0.04, 0.02,
                         speed("tom" if voice == "high-tom" else "floor-tom", loudness) * RUN_ON_A_TOM[min(run, 4)], hand, stray=STICK_STRAY)
        elif voice == "hat":
            if gesture == "foot":
                press(t - 0.035, "foot")  # the rims are heard to meet that long after the foot begins to press
            else:
                press(t - (FOOT_SHUTS_S if gesture == "tight" else FOOT_LIFTS_S), gesture)
                # The tip plays the bow of the top cymbal, an open stroke farther out, 28 mm in from the edge. Estimates.
                # The edge itself is for the stick's shoulder; under the tip it gives way: 5 to 8 dB less at 0.165 m and beyond.
                r = 0.150 if gesture == "open" else 0.13
                score.strike(t, "hihat", r * near["hihat"][0], r * near["hihat"][1],
                             speed(gesture, loudness), "right",
                             # An open stroke is aimed at the edge: wide along it, not off it.
                             stray=(STRAY[0], STICK_STRAY[1]) if gesture == "open" else STICK_STRAY)
        elif voice == "crash":
            score.strike(t, "crash", 0.20 * near["crash"][0], 0.20 * near["crash"][1], speed("stick", loudness), "right", stray=STICK_STRAY)
        else:
            raise SystemExit(f"no way to play {voice}")


PLAYERS = {
    "bach-timpani": (timpani, 3.0, [
        ("kettle-a2", "rig", f"{DESCRIPTIONS}/kettle-73cm-a2.tsv"),
        ("kettle-d3", "rig", f"{DESCRIPTIONS}/kettle-73cm-d3.tsv")]),
    "martillo": (bongos, 1.2, [
        ("bongo-macho", "rig", f"{DESCRIPTIONS}/bongo-macho.tsv"),
        ("bongo-hembra", "rig", f"{DESCRIPTIONS}/bongo-hembra.tsv")]),
    "half-time-shuffle": (kit, 1.5, [
        (name, "kit", name) for name in ("kick", "snare", "hihat", "tom-12", "tom-14", "crash")]),
}


def main():
    gold = "--gold" in sys.argv[2:]
    path = Path(sys.argv[1])
    rows = []
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            t, voice, gesture, loudness, _, _, *extra = line.split("\t")
            rows.append((float(t), voice, gesture, float(loudness), dict(e.split("=") for e in extra)))
    if rows != sorted(rows, key=lambda r: r[0]):
        raise SystemExit("the reading is not in time order")
    play, ring, pieces = PLAYERS[path.stem]
    if gold:
        pieces = [(name, kind, source.replace(".tsv", ".gold-14k.tsv")) for name, kind, source in pieces]
    score = Score(pieces, path.stem)
    score.gold = gold
    play(rows, score)
    score.write(rows[0][0] - LEAD_S, ring, play.__name__)


if __name__ == "__main__":
    main()
