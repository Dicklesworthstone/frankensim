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

DESCRIPTIONS = "data/instruments/descriptions/drums"
STAGE = Path(__file__).resolve().parents[3] / DESCRIPTIONS / "stage/places.tsv"
# The page calls the kettledrums by their place, the descriptions by their pitch.
PLACED = {"kettle-a2": "kettle-low", "kettle-d3": "kettle-high"}
CYMBALS = {"hihat", "splash", "crash", "ride"}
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
# The flesh of a hand stiffens as it is pressed, so a slower blow is also a longer and duller one: in the
# solve, pressure grows as the speed to the power given here, not to the first. A drummer judges the blow by
# ear. So each gesture was rehearsed on the model alone (its level at every speed of one whole performance,
# where it stood 6 dB above what still rang), and the speeds are those that give the reading's loudness:
# (power, speed at loudness 100: as loud as an open stroke on the macho at 4 m/s, itself an estimate, since
# no measured speed of a bare hand was found). The hembra's strokes in a performance are too much alike for that:
# "low" comes from single strokes from rest at 2.2 to 5.0 m/s, which follow their law within 0.3 dB.
# A wooden stick's laws are flatter: level per speed was read stroke by stroke from one solved shuffle, each voice in
# its own band. The backbeat is a choice, 5 m/s, inside the measured mf of one professional (3.5-5.2 m/s, Dahl, above):
# from there down to the ghosts at 1.7 m/s the solve gives the 15 dB the reading asks for. The hats lie 33 dB under the
# backbeat even at the 4 m/s asked of them here; the recording has them louder, and its sound is strongly limited.
REHEARSED = {"finger": (2.92, 4.00), "muted": (2.61, 4.86), "tips": (4.39, 2.54), "thumb": (3.74, 3.05), "low": (2.90, 3.96),
             "backbeat": (1.24, 5.0), "ghost": (1.21, 7.1), "tom": (1.2, 4.6), "beater": (1.25, 3.3),
             "hat": (1.0, 13.0), "open-hat": (1.0, 9.0)}


def speed(kind, loudness):
    power, top = REHEARSED.get(kind) or (1.0, TOP_SPEED[kind])
    return top * (loudness / 100) ** (SPEED_EXPONENT / power)


def stage():
    """Where the pieces stand, the pairs of points where each set is heard, and where its player is, in the room."""
    lines = [line.split("\t") for line in STAGE.read_text().splitlines()]
    assert lines[0] == ["frankensim.stage.v1"]
    point = lambda cell: [float(c) for c in cell.split(",")]
    places = {c[1]: (point(c[2]), point(c[3])) for c in lines if c[0] == "place"}
    return (places, [(c[1], c[2], [point(c[3]), point(c[4])]) for c in lines if c[0] == "listen"],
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


class Score:
    def __init__(self, pieces, name):
        self.pieces, self.events = pieces, []
        # A repeated stroke never lands twice on one spot at one speed. Assumption: 4 mm and 4 %
        # standard deviation, from a generator seeded by the reading's name.
        self.scatter = random.Random(name)

    def strike(self, t, piece, x, y, v, limb, then=None):
        """One blow of one limb. `then` is a second fingertip of the same hand: seconds later, metres across,
        metres away. The solver reads no limb; the page draws the player from it."""
        x += self.scatter.gauss(0, 0.004)
        y += self.scatter.gauss(0, 0.004)
        v *= 1 + self.scatter.gauss(0, 0.04)
        self.events.append((t, "strike", piece, f"{x:.4f}\t{y:.4f}\t{v:.3f}\t{limb}"))
        if then:
            self.events.append((t + then[0], "strike", piece, f"{x + then[1]:.4f}\t{y + then[2]:.4f}\t{v:.3f}\t{limb}"))

    def force(self, t, piece, newtons, ramp):
        """Upward force on the piece's pad or rod; negative presses down."""
        self.events.append((t, "force", piece, f"{newtons:g}\t{ramp:g}"))

    def write(self, origin, ring, group):
        used = {piece for _, _, piece, _ in self.events}
        end = max(t for t, *_ in self.events) - origin + ring
        print("frankensim.strike-score.v1")
        print(f"seconds\t{end:.3f}")
        places, listeners, _ = stage()
        listeners = [(title, pair) for owner, title, pair in listeners if owner == group]
        print("# listen\t" + "\t".join(title for title, _ in listeners))
        cell = lambda p: ",".join(f"{c:.5f}" for c in p)
        for name, kind, source in self.pieces:
            if name not in used:
                continue
            print(f"piece\t{name}\t{kind}\t{source}")
            at, facing = places[PLACED.get(name, name)]
            turn = own_frame(facing)
            seen = [turn([a - b for a, b in zip(ear, at)]) for _, pair in listeners for ear in pair]
            assert all(p[2] > 0.05 for p in seen), f"{name} is heard from behind its struck surface"
            print(f"receiver\t{name}\t{';'.join(map(cell, seen))}")
            if name not in CYMBALS:  # the rug is taken to swallow what a cymbal sends down
                print(f"floor\t{name}\t{cell(turn([0, -at[1], 0]))}\t{cell(turn([0, 1, 0]))}")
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


def timpani(rows, score):
    """Two mallets, 10 cm in from the rim towards the player (measured place, Rhaouti et al. 1999),
    8 cm apart (estimate), the hands planned ahead as a timpanist does. The drums ring on through the rests: in the
    bars where the timpani play alone no hand is heard to stop them."""
    drum = {"D": "kettle-d3", "A": "kettle-a2"}
    near = {voice: towards_player(piece, "timpani") for voice, piece in drum.items()}
    hits = []
    for t, voice, gesture, loudness, extra in rows:
        if gesture == "stroke":
            hits.append((t, voice, loudness))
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
                hits.append((at, voice, loudness * 2 ** ((level + 3) / 10)))
                index += 1
                at = t + index / 12.8 + score.scatter.gauss(0, 0.004)  # assumption: 4 ms unevenness
    for (t, voice, loudness), hand in zip(hits, sticking(hits, "D")):
        (x, y), side = near[voice], 1 if hand == "R" else -1
        score.strike(t, drum[voice], 0.257 * x - 0.04 * side * y, 0.257 * y + 0.04 * side * x, speed("mallet", loudness),
                     "right" if side > 0 else "left")


def bongos(rows, score):
    """Right hand: the index finger near the edge, on the side its arm comes from. Left hand: two fingertips nearer the centre, a
    finger's width apart and 2 ms after one another, and the thumb, which strikes, stays on the skin
    under the next edge stroke and fingertips, and lifts before an open stroke. That is the
    martillo's technique; the forces, the places and the 2 ms are estimates."""
    drum = {"high": "bongo-macho", "low": "bongo-hembra"}
    radius = {"high": 0.0876, "low": 0.1054}
    thumb_down = False

    def press(t, down):
        nonlocal thumb_down
        if down != thumb_down:
            score.force(t, "bongo-macho", -5.0 if down else 0.0, 0.004 if down else 0.015)
            thumb_down = down

    for index, (t, voice, gesture, loudness, _) in enumerate(rows):
        edge = radius[voice]
        ax, ay = (0.57, -0.82) if voice == "high" else (0.17, -0.985)  # estimate: from the right arm
        if gesture == "muted":
            if index == 0:
                press(t - 0.2, True)
            score.strike(t, drum[voice], 0.86 * edge * ax, 0.86 * edge * ay, speed("muted", loudness), "right")
        elif gesture == "open":
            press(t - 0.06, False)
            score.strike(t, drum[voice], 0.80 * edge * ax, 0.80 * edge * ay, speed("finger" if voice == "high" else "low", loudness), "right")
        elif gesture == "finger":
            score.strike(t, drum[voice], -0.10 * edge, 0.35 * edge, speed("tips", loudness), "left", then=(0.002, 0.0, -0.018))
        elif gesture == "thumb":
            score.strike(t, drum[voice], -0.045, 0.0, speed("thumb", loudness), "thumb")
            press(t - 0.008, True)  # the hand arrives on the skin behind the blow


def kit(rows, score):
    """Right foot on the kick, left foot on the hi-hat, left hand on the snare, right on the hat.
    In a fill the hands take turns, from drum to drum, and fall a little apart on the head."""
    pedal = {"tight": -120.0, "half": -25.0, "open": 0.0}  # estimate [N]
    near = {piece: towards_player(piece, "kit") for piece in ("hihat", "crash")}
    foot = None
    last, hand = -1.0, "left"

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
            last = t
        if voice == "kick":
            score.strike(t, "kick", 0.0, 0.0, speed("beater", loudness), "foot")
        elif voice == "snare":
            x, y = (0.02, 0.01) if gesture == "accent" else (0.05, -0.05)  # estimate
            score.strike(t, drum, x + (0.03 if hand == "right" else -0.03) * fill, y, speed("backbeat" if gesture == "accent" else "ghost", loudness), hand)
        elif voice in ("high-tom", "low-tom"):
            score.strike(t, drum, 0.04 if hand == "right" else -0.04, 0.02, speed("tom", loudness), hand)
        elif voice == "hat":
            if gesture == "foot":
                press(t - 0.02, "tight")
            else:
                press(t - 0.035, gesture)
                # The bow of the top cymbal; an open stroke reaches nearer the edge. Estimate.
                r = 0.165 if gesture == "open" else 0.13
                score.strike(t, "hihat", r * near["hihat"][0], r * near["hihat"][1],
                             speed("open-hat" if gesture == "open" else "hat", loudness), "right")
        elif voice == "crash":
            score.strike(t, "crash", 0.20 * near["crash"][0], 0.20 * near["crash"][1], speed("stick", loudness), "right")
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
        if any(kind != "rig" for _, kind, _ in pieces):
            raise SystemExit("no gold card exists for this piece's drums yet")
        pieces = [(name, kind, source.replace(".tsv", ".gold-14k.tsv")) for name, kind, source in pieces]
    score = Score(pieces, path.stem)
    play(rows, score)
    score.write(rows[0][0] - LEAD_S, ring, play.__name__)


if __name__ == "__main__":
    main()
