"""Play a fixed fingering in one native wind solve with pressure and jet gestures."""

import csv
import math
from decimal import Decimal, InvalidOperation

from render_material_strings import row, rust_e


def _pressure_track(text):
    header, marker, schedule = text.partition("frankensim-gesture-schedule-v1\n")
    lines = schedule.splitlines()
    if (not header.startswith("frankensim-flue-performance-v1\n") or len(lines) < 7
            or lines[1:4] != ["tracks\t1", "track\tblow\tblowing-pressure", "initial\tpressure-pa\t0e0"]
            or lines[4] != f"events\t{len(lines) - 5}"):
        raise ValueError("expected a single flue pressure track")
    events = [line.split("\t") for line in lines[5:]]
    if (any(len(e) != 5 or e[0] != "event" or e[3] != "pressure-pa" for e in events)
            or float(events[-1][4]) != 0 or any(not 0 < float(e[4]) < math.inf for e in events[:-1])):
        raise ValueError("expected one breath followed by release")
    return header + marker, lines, events


def jet_reference(card: str, steady: str) -> tuple[str, float]:
    """Set the forced jet's operating point from an independent single plateau."""
    _, _, reference = _pressure_track(steady)
    if len(reference) != 2:
        raise ValueError("expected a single plateau on the reference card")
    body = card.splitlines()
    index, response = row(body, "jet_response")
    if response[1:2] != ["forced-bickley"] or "reference-pa" in response:
        raise ValueError("expected a forced jet without a reference pressure")
    body[index] += f" reference-pa {reference[0][4]}"
    return "\n".join(body) + "\n", float(reference[0][4])


def flute_pressure_pair(card: str, steady: str) -> tuple[str, str, float, float, float]:
    """Share the PF-661 bore, measured operating pressure, attack and shutoff."""
    moving_card, pressure = jet_reference(card, steady)
    header, lines, curve = _pressure_track(moving_card)
    # Keep the original ramp onto the plateau. Removing all following
    # variations leaves the native gesture sampler holding that value.
    end = next((i for i, event in enumerate(curve) if float(event[4]) == pressure), None)
    if end is None or end + 2 >= len(curve):
        raise ValueError("expected the breath to reach the reference pressure before varying")
    held = [*lines[:4], f"events\t{end + 2}", *lines[5:6 + end], lines[-1]]
    held_card = header + "\n".join(held) + "\n"
    return moving_card, held_card, pressure, float(curve[end + 1][1]), float(curve[-1][1])


def flute_momentum_pair(held: str) -> tuple[str, str, float, float]:
    """Compare the profile integral and unit lumped momentum on the same held jet."""
    _, _, events = _pressure_track(held)
    plateau = events[-2][4]
    body = held.splitlines()
    jet, response = row(body, "jet_response")
    drive, law = row(body, "momentum_drive")
    spread, spreading = row(body, "jet_spreading")
    if (response[1:2] != ["forced-bickley"] or spreading != ["jet_spreading", "bickley"]
            or law[1:] not in (["1"], ["bickley-profile"]) or not jet < drive < spread):
        raise ValueError("expected a spreading Bickley jet with a printed momentum law")
    if "reference-pa" in response:
        if response[-2:] != ["reference-pa", plateau]:
            raise ValueError("jet reference must match the final pressure before release")
    else:
        # The C5 card ends its attack on the hold. Both trials need the same
        # operating point and the station width used by the profile integral.
        body[jet] += f" reference-pa {plateau}"
    if not any(line.startswith(("jet_swing_limit ", "jet_cut_width ")) for line in body):
        body[spread + 1:spread + 1] = ["jet_swing_limit fletcher-1976", "jet_cut_width station"]
    if (row(body, "jet_cut_width")[1][1:] != ["station"]
            or row(body, "jet_swing_limit")[1][1:] != ["fletcher-1976"]):
        raise ValueError("expected the same station cut and Fletcher swing limit")
    body[drive] = "momentum_drive bickley-profile"
    profile = "\n".join(body) + "\n"
    body[drive] = "momentum_drive 1"
    return profile, "\n".join(body) + "\n", float(plateau), float(events[-1][1])


def flute_release_pair(moving: str, reads: str) -> tuple[str, str, float]:
    """Continue the printed A5 breath from its last two known columns to rest."""
    header, lines, events = _pressure_track(moving)
    samples = [line.split("\t") for line in reads.splitlines() if not line.startswith("#")]
    if (not samples or samples[0] != ["column", "top_px", "bottom_px", "pressure_pa"]
            or [int(r[0]) for r in samples[1:]] != list(range(447, 453))):
        raise ValueError("expected the six A5 pressure columns including overlap")
    pressures = [float(r[3]) for r in samples[1:]]
    # The card starts the scale's final note with a separate onset, then
    # columns 407..448 at 43 Hz. The synthesized continuation is omitted.
    prefix = events[:1 + (448 - 407 + 1)]
    if ([float(e[4]) for e in prefix[-2:]] != pressures[:2] or pressures[-1] != 0
            or not all(0 < p < math.inf for p in pressures[:-1])):
        raise ValueError("A5 release must join the printed pressure and end at rest")
    start = Decimal(prefix[-1][1]) + Decimal(prefix[-1][2])
    step = Decimal(1) / 43
    release = [f"event\t{rust_e(float(start + i * step))}\t{rust_e(float(step))}\tpressure-pa\t{rust_e(p)}"
               for i, p in enumerate(pressures[2:])]
    quick = [f"event\t{rust_e(float(start))}\t{events[-1][2]}\tpressure-pa\t0e0"]
    body = header.splitlines()
    index, output = row(body, "output")
    # Leave at least the original 0.29 s of free response after both commands.
    output[1] = str(round(1.45 * int(row(body, "clock")[1][2])))
    body[index] = " ".join(output)
    def take(tail):
        rows = [*body, *lines[:4], f"events\t{len(prefix) + len(tail)}", *lines[5:5 + len(prefix)], *tail]
        return flute_audio_controls("\n".join(rows) + "\n")
    return take(release), take(quick), float(start)


def flute_strip_loss(card: str) -> str:
    """Keep the jet on its original strip and use that strip for separation too."""
    body = card.splitlines()
    index, forcing = row(body, "jet_forcing_area")
    if (forcing[1:] != ["open-strip", "source"]
            or row(body, "window")[1][1:2] != ["embouchure"]
            or row(body, "mouth_loss")[1][1:2] != ["contraction"]):
        raise ValueError("expected an embouchure with an open-strip source and a mouth contraction")
    body[index] += " contraction"
    return "\n".join(body) + "\n"


def flute_audio_controls(card: str, *, divisor: int = 1) -> str:
    """Sample the pressure and jet gestures on an integer division of the audio clock."""
    body, marker, schedule = card.partition("frankensim-gesture-schedule-v1\n")
    lines, rows = body.splitlines(), schedule.splitlines()
    if (not marker or len(rows) < 2 or not rows[0].startswith("control_rate_hz\t")
            or not rows[1].startswith("tracks\t")):
        raise ValueError("expected the native flue gesture clock")
    tracks = int(rows[1].split()[1])
    events = [int(r.split()[1]) for r in rows if r.startswith("events\t")]
    frames = int(row(lines, "output")[1][1])
    rate = int(row(lines, "clock")[1][2])
    if divisor <= 0 or frames % divisor or rate % divisor:
        raise ValueError("expected a full number of aligned control ticks")
    frames //= divisor
    rate //= divisor
    if len(events) != tracks or not 0 < frames * tracks <= 262144 or rate <= 0:
        raise ValueError("audio-rate gestures exceed the native flue control budget")
    # Match the gesture compiler's pre-coalescing bounds on track and event scans.
    work = frames * sum(tracks + n + 1 for n in events)
    index, _ = row(lines, "controls")
    lines[index] = f"controls {frames * tracks} {work}"
    rows[0] = f"control_rate_hz\t{rate}"
    return "\n".join(lines) + "\n" + marker + "\n".join(rows) + "\n"


def flute_receiver(card: str, degrees: float) -> str:
    """Rotate the overhead microphone about the mouth, positive toward the foot."""
    body = card.splitlines()
    index, mic = row(body, "receiver")
    _, mouth = row(body, "mouth_radiation")
    x, y, radius = map(float, mic[1:4])
    if ((x, y) != tuple(map(float, mouth[1:3])) or not 0 < radius < math.inf
            or not -90 < degrees < 90):
        raise ValueError("expected an overhead receiver and a turn inside the upper half-space")
    theta = math.radians(degrees)
    mic[1] = f"{x + radius * math.sin(theta):.12f}"
    mic[3] = f"{radius * math.cos(theta):.12f}"
    body[index] = " ".join(mic)
    return "\n".join(body) + "\n"


def jet_angle(card: str, turns: list[tuple[float, float, float]]) -> str:
    """Add (start s, ramp s, target rad) to a free jet without re-timing its breath."""
    body, marker, schedule = card.partition("frankensim-gesture-schedule-v1\n")
    lines, rows = body.splitlines(), schedule.splitlines()
    if (not body.startswith("frankensim-flue-performance-v1\n") or not turns or len(rows) < 5
            or rows[1:3] != ["tracks\t1", "track\tblow\tblowing-pressure"]):
        raise ValueError("expected a single flue pressure track and at least one jet turn")
    if row(lines, "windway")[1][1] != "none":
        raise ValueError("jet turns require a free lip jet")
    initial = float(row(lines, "flue")[1][5])
    rate = int(row(lines, "clock")[1][2])
    frames = int(row(lines, "output")[1][1])
    key, hz = rows[0].split("\t")
    if key != "control_rate_hz" or int(hz) <= 0 or rate <= 0 or not abs(initial) < math.pi / 2:
        raise ValueError("expected positive clocks and an admissible initial angle")
    # The solver admits tracks times control ticks before coalescing steady spans.
    index, limits = row(lines, "controls")
    ticks = (frames * int(hz) + rate - 1) // rate
    limits[1] = str(max(int(limits[1]), 2 * ticks))
    lines[index] = " ".join(limits)
    rows[1] = "tracks\t2"
    rows.extend(["track\tangle\tjet-angle", f"initial\tangle-rad\t{rust_e(initial)}", f"events\t{len(turns)}"])
    end = Decimal(0)
    for start, ramp, angle in turns:
        at, dt = Decimal(str(start)), Decimal(str(ramp))
        if not (at.is_finite() and dt.is_finite() and at >= end and dt > 0 and abs(angle) < math.pi / 2):
            raise ValueError("expected ordered, non-overlapping jet turns inside (-pi/2, pi/2)")
        end = at + dt
        if end * rate > frames:
            raise ValueError("jet turn extends past audio span")
        rows.append(f"event\t{rust_e(start)}\t{rust_e(ramp)}\tangle-rad\t{rust_e(angle)}")
    return "\n".join([*lines, marker.rstrip(), *rows, ""])


def _flute_octave_start(held, note, reads, *, via=None):
    """Set the starting mouth and operating pressure on the shared fingering."""
    # Both pairs share their fingering (UNSW, modern B foot, G4 and A5).
    # De la Cuadra, Fig. 3.4 gives separate mf operating points, not a
    # recorded octave slur. Keep height and the physical window at the first note.
    other = {"G4": "G5", "A5": "A4", "A4": "A5"}.get(note)
    if other is None:
        raise ValueError("expected a PF-661 G4, A4 or A5 start")
    wanted = {note, other} if via is None else {note, other, via}
    schema, *rows = reads.splitlines()
    points = [r for r in csv.DictReader(rows, delimiter="\t")
              if r["note"] in wanted and r["dynamic"] == "mf"]
    if (schema != "frankensim.player-flute-controls-figure-reads.v1" or len(points) != len(wanted)
            or {r["note"] for r in points} != wanted
            or len({(r["source_id"], r["player"]) for r in points}) != 1):
        raise ValueError("expected one measured mf octave from the same flute player")
    values = {r["note"]: (float(r["pm_pa"]), float(r["w_m"]), float(r["width_sm_over_h_m"])) for r in points}
    (p0, w0, width0), (p1, w1, width1) = values[note], values[other]
    header, lines, pressure = _pressure_track(held)
    body = header.splitlines()
    # A4 shares A5's bore and keys. A length and width track alone would
    # leave the fixed contraction area and the lip cover at A5 for the attack.
    if note == "A4":
        fi, flue = row(body, "flue")
        wi, window = row(body, "window")
        ji, jet = row(body, "jet_response")
        if (len(pressure) != 2 or float(pressure[0][4]) != p1
                or jet[-2:] != ["reference-pa", rust_e(p1)]
                or float(flue[1]) != width1 or float(flue[3]) != w1
                or any(float(r["h_m"]) != float(flue[2]) for r in points if r["note"] != via)
                or window[1] != "embouchure" or window[6:7] != ["lip"]
                or row(body, "jet_forcing_area")[1][1:] != ["open-strip", "source"]
                or row(body, "mouth_loss")[1][1] != "contraction"):
            raise ValueError("expected the matching A5 held mouth and a common A4/A5 jet height")
        # ledger.tsv fletcher-1975-coltman-flute-lip-coverage, the same
        # estimate as the fixed cards. C4 to G6 spans 31 semitones.
        window[5] = f"{(0.006 - 0.0025 * 9 / 31):.7f}"
        flue[1], flue[3] = str(width0), str(w0)
        jet[-1] = pressure[0][4] = rust_e(p0)
        lines[5] = "\t".join(pressure[0])
        body[fi], body[wi], body[ji] = " ".join(flue), " ".join(window), " ".join(jet)
    if (not all(0 < v < math.inf for v in (p0, w0, p1, w1)) or w0 == w1 or p0 == p1
            or row(body, "window")[1][1] != "embouchure"
            or float(row(body, "flue")[1][3]) != w0
            or row(body, "jet_response")[1][-2:] != ["reference-pa", rust_e(p0)]
            or float(pressure[-2][4]) != p0
            or float(pressure[-2][1]) + float(pressure[-2][2]) > 0.45 or float(pressure[-1][1]) <= 1.85):
        raise ValueError("expected a matching held jet, operating pressure and cut-up")

    # Fix the spreading boundary from the physical endpoints before authoring
    # the gesture. A held or truncated control must use this same domain.
    index, _ = row(body, "controls")
    lengths = [point[1] for point in values.values()]
    body.insert(index, f"jet_length_domain {rust_e(min(lengths))} {rust_e(max(lengths))}")
    return other, values, body, lines, pressure


def flute_register_return(held: str, note: str, reads: str) -> tuple[str, dict[str, str]]:
    """Compare two lip paths on one continuous breath, including the pressure dip."""
    other, values, body, lines, pressure = _flute_octave_start(held, note, reads, via="D4")
    p0, w0, width0 = values[note]
    p1, w1, width1 = values[other]
    dip, reach, _ = values["D4"]
    if (not (0 < dip < p0 < p1 and 0 < w1 < w0 < reach < math.inf)
            or float(row(body, "flue")[1][1]) != width0 or float(pressure[-1][1]) <= 1.95):
        raise ValueError("expected a low start and room to return via the D4 pressure and distance")

    # Borrow only the D4 pressure and distance. Keep this fingering's
    # opening, lip height, contraction and forcing reference throughout.
    def shifts(unit, targets):
        return [f"event\t{rust_e(t)}\t1e-1\t{unit}\t{rust_e(v)}"
                for t, v in zip((0.65, 1.55, 1.85), targets, strict=True)]

    lines[1] = "tracks\t3"
    lines[4] = f"events\t{len(pressure) + 3}"
    lines[-1:-1] = shifts("pressure-pa", (p1, dip, p0))
    takes = {}
    for key, distance in (("reach", reach), ("press", w0)):
        rows = [*body, *lines,
                "track\tlip\tjet-length", f"initial\tlength-m\t{rust_e(w0)}", "events\t3",
                *shifts("length-m", (w1, distance, w0)),
                "track\tspan\tjet-width", f"initial\tlength-m\t{rust_e(width0)}", "events\t3",
                *shifts("length-m", (width1, width0, width0))]
        takes[key] = flute_audio_controls("\n".join(rows) + "\n", divisor=2)
    return other, takes


def flute_a4_release(a5_held: str, d4_held: str, reads: str, a5_trace: str) -> tuple[str, str, float]:
    """Transfer the D4 rise and A5 ending to a steady A4, preserving their time scales."""
    _, values, body, lines, _ = _flute_octave_start(a5_held, "A4", reads)
    rise, trace = _pressure_track(d4_held)[2], _pressure_track(a5_trace)[2]
    if len(rise) != 13 or len(trace) != 47:
        raise ValueError("expected the twelve D4 onset columns and the printed A5 ending")
    pressure = values["A4"][0]
    # Match pressure at each join. Keep the A5 plateau duration but omit
    # its intervening fluctuations, which can trigger the upper register.
    def scaled(event, anchor):
        return rust_e(round(pressure * float(event[4]) / float(anchor[4]), 1))

    onset = ["\t".join([*e[:4], scaled(e, rise[-2])]) for e in rise[:-1]]
    shift = Decimal(rise[-2][1]) + Decimal(rise[-2][2]) - Decimal(trace[0][2])
    release = [["event", rust_e(float(Decimal(e[1]) + shift)), *e[2:4], scaled(e, trace[-5])]
               for e in trace[-4:]]
    start = release[0][1]
    index, output = row(body, "output")
    output[1] = str(round(1.8 * int(row(body, "clock")[1][2])))
    body[index] = " ".join(output)

    def take(tail):
        rows = [*body, *lines[:4], f"events\t{len(onset) + len(tail)}", *onset, *tail]
        return flute_audio_controls("\n".join(rows) + "\n", divisor=2)
    short = [f"event\t{start}\t{rise[-1][2]}\tpressure-pa\t0e0"]
    return take(["\t".join(e) for e in release]), take(short), float(start)


def flute_a4_motion(shaped: str, reads: str) -> tuple[dict[str, str], float]:
    """Play the inner A4 columns once between the common rise and release."""
    header, lines, pressure = _pressure_track(shaped)
    body = header.splitlines()
    _, flue = row(body, "flue")
    width, height, length = map(float, flue[1:4])
    if len(pressure) != 16 or float(pressure[11][4]) != 478 or height != 0.00098:
        raise ValueError("expected the shaped A4 with twelve rise and four release columns")
    base = (float(pressure[11][4]), length, width)
    source = csv.reader((s for s in reads.splitlines() if not s.startswith("#")), delimiter="\t")
    if next(source, None) != ["column", "pm_top_px", "pm_bottom_px", "w_px", "sm_px"]:
        raise ValueError("expected A4 pressure, jet length and lip area pixels")
    points = []
    for number, top, bottom, distance, area in (map(int, cells) for cells in source):
        if number != 223 + len(points) or not (12 < top <= bottom < 101 and 522 < distance < 618 and 649 < area < 746):
            raise ValueError("A4 readings must be consecutive and inside their panels")
        # Independent grids in Fig. 3.4. Preserve the area at fixed slit
        # height, and use the same SI rounding as the player's note table.
        points.append((round((202 - top - bottom) * 300 / 74, 1),
                       round((618 - distance) * 0.01 / 48, 5),
                       round((746 - area) * 0.00002 / (48.5 * height), 5)))
    if len(points) != 18:
        raise ValueError("expected columns 223 through 240 of the A4 sustain")
    # Use identical integration bounds on all three takes, even the hold.
    points.append(base)
    lengths = [p[1] for p in points]
    body[row(body, "jet_length_domain")[0]] = f"jet_length_domain {rust_e(min(lengths))} {rust_e(max(lengths))}"
    index, output = row(body, "output")
    output[1] = str(round(1.25 * int(row(body, "clock")[1][2])))
    body[index] = " ".join(output)
    start = Decimal(pressure[11][1]) + Decimal(pressure[11][2])
    step = Decimal(1) / 43

    def track(name, unit, values, initial, rise=()):
        ramps = [f"event\t{rust_e(float(start + i * step))}\t{rust_e(float(step))}\t{unit}\t{rust_e(v)}"
                 for i, v in enumerate(values)]
        return [f"track\t{name}", f"initial\t{unit}\t{rust_e(initial)}",
                f"events\t{len(rise) + len(ramps)}", *rise, *ramps]

    takes = {}
    for key in ("level", "breath", "both"):
        pressures = [p[0] if key != "level" else base[0] for p in points]
        pressures.extend(float(e[4]) for e in pressure[-4:])
        lips = points if key == "both" else [base] * len(points)
        rows = [*body, lines[0], "tracks\t3",
                *track("blow\tblowing-pressure", "pressure-pa", pressures, 0.0, lines[5:17]),
                *track("lip\tjet-length", "length-m", [p[1] for p in lips], length),
                *track("span\tjet-width", "length-m", [p[2] for p in lips], width)]
        takes[key] = flute_audio_controls("\n".join(rows) + "\n", divisor=2)
    return takes, float(start + len(points) * step)


def flute_octave(held: str, note: str, reads: str, *, vary_width=False) -> tuple[str, dict[str, str]]:
    """On one fingering compare either lip travel timing or the width of the blown sheet."""
    other, values, body, lines, pressure = _flute_octave_start(held, note, reads)
    (p0, w0, width0), (p1, w1, width1) = values[note], values[other]
    header = "\n".join(body) + "\n"

    # Integer milliseconds keep the 48 kHz change points common across
    # takes. Every track covers the same span for the forced-jet integration.
    def ramp(ms, unit, value):
        return f"event\t{rust_e(ms / 1000)}\t1e-1\t{unit}\t{rust_e(value)}"

    lines[1] = "tracks\t2"
    lines[4] = f"events\t{len(pressure) + 2}"
    lines[-1:-1] = [ramp(650, "pressure-pa", p1), ramp(1550, "pressure-pa", p0)]
    result = {}
    if vary_width:
        if (float(row(body, "flue")[1][1]) != width0 or width0 == width1
                or not all(0 < width < math.inf for width in (width0, width1))):
            raise ValueError("expected two distinct lip widths and a matching exit")
        # Three tracks at 48 kHz exceed 262144 assignments. Both sides use
        # every second output frame, including the very same attack and release.
        lines[1] = "tracks\t3"
        lines += ["track\tlip\tjet-length", f"initial\tlength-m\t{rust_e(w0)}", "events\t2",
                  ramp(650, "length-m", w1), ramp(1550, "length-m", w0),
                  "track\tspan\tjet-width", f"initial\tlength-m\t{rust_e(width0)}", "events\t2"]
        for key, target in (("moving", width1), ("fixed", width0)):
            events = [ramp(650, "length-m", target), ramp(1550, "length-m", width0)]
            result[key] = flute_audio_controls(header + "\n".join(lines + events) + "\n", divisor=2)
        return other, result
    for timing, lag in (("together", 0), ("early", -200), ("late", 200)):
        travel = ["track\tlip\tjet-length", f"initial\tlength-m\t{rust_e(w0)}", "events\t2",
                  ramp(650 + lag, "length-m", w1), ramp(1550 + lag, "length-m", w0)]
        result[timing] = flute_audio_controls(header + "\n".join(lines + travel) + "\n")
    return other, result


def flute_offset_pair(held: str) -> tuple[str, str]:
    """Move the free jet across the edge during a pressure hold and come back."""
    _, _, events = _pressure_track(held)
    body = held.splitlines()
    flue = row(body, "flue")[1]
    h, length, offset, initial = map(float, flue[2:6])
    if not (0 < h < math.inf and 0 < length < math.inf and math.isfinite(offset) and initial == 0):
        raise ValueError("expected an untilted flute jet with positive height and cut-up")
    if (len(events) < 2 or float(events[-2][1]) + float(events[-2][2]) > 0.4
            or float(events[-1][1]) <= 1.7
            or row(body, "jet_response")[1][-2:] != ["reference-pa", events[-2][4]]):
        raise ValueError("jet motion needs a pressure hold at the reference from 0.4 through 1.7 s")
    # Onogi, Yokoyama & Iida (2021), Fig. 2 and Table 1. Positive y/h
    # puts the reference jet outside the edge. FlueGeometry measures the
    # edge on the pipe side of the jet, y = offset - W tan(theta).
    # The reported 0.24 +/- 0.25 is a range, not a recorded movement.
    outer = math.atan((offset - 0.49 * h) / length)
    inner = math.atan((offset + 0.01 * h) / length)
    moving = jet_angle(held, [(0.4, 0.2, outer), (0.9, 0.3, inner), (1.5, 0.2, initial)])
    return flute_audio_controls(moving), flute_audio_controls(held)


def return_ramp(card: str) -> str:
    """Retrace a native flue crescendo at the same rate, then play its original release."""
    body, _, schedule = card.partition("frankensim-gesture-schedule-v1\n")
    lines, rows = body.splitlines(), schedule.splitlines()
    if (not body.startswith("frankensim-flue-performance-v1\n") or len(rows) != 8 or
            rows[1:5] != ["tracks\t1", "track\tblow\tblowing-pressure", "initial\tpressure-pa\t0e0", "events\t3"]):
        raise ValueError("expected a flue crescendo with one rise between attack and release")
    events = [line.split("\t") for line in rows[5:]]
    if any(len(e) != 5 or e[0] != "event" or e[3] != "pressure-pa" for e in events):
        raise ValueError("expected pressure events")
    try:
        curve = [tuple(Decimal(e[i]) for i in (1, 2, 4)) for e in events]
    except InvalidOperation as exc:
        raise ValueError("expected numeric pressure events") from exc
    if not all(value.is_finite() for event in curve for value in event):
        raise ValueError("expected finite pressure events")
    (start, attack, low), (begin, ramp, high), (stop, release, zero) = curve
    if not (0 <= start and 0 < attack and start + attack <= begin and
            0 < ramp and begin + ramp <= stop and 0 < low < high and zero == 0 and release > 0):
        raise ValueError("expected a completed rising pressure ramp before release")
    rate = int(row(lines, "clock")[1][2])
    index, output = row(lines, "output")
    if rate <= 0 or ramp * rate != int(ramp * rate) or (stop + release) * rate > int(output[1]):
        raise ValueError("return ramp or release does not fit the audio clock")
    frames = int(output[1]) + int(ramp * rate)
    output[1] = str(frames)
    lines[index] = " ".join(output)
    # One pressure track. Budget the extended clock before coalescing equal ticks.
    index, limits = row(lines, "controls")
    key, control_rate = rows[0].split("\t")
    if key != "control_rate_hz" or int(control_rate) <= 0:
        raise ValueError("expected a positive control rate")
    ticks = (frames * int(control_rate) + rate - 1) // rate
    limits[1] = str(max(int(limits[1]), ticks))
    lines[index] = " ".join(limits)
    rows[4] = "events\t4"
    rows[-1] = f"event\t{events[2][1]}\t{events[1][2]}\tpressure-pa\t{events[0][4]}"
    events[2][1] = rust_e(float(stop + ramp))
    return "\n".join([*lines, "frankensim-gesture-schedule-v1", *rows, "\t".join(events[2]), ""])


def wind_phrase(card: str, breaths: list[tuple[float, float]], *, duration_s: float | None = None) -> str:
    """Each (attack start, release start) is absolute time in seconds.

    Repeat the whole attack curve and the original shutoff ramp. Tongue contact,
    if present, is a separate physical input and happens only once. Keeping the
    original audio span by default allows matched held and interrupted runs.
    """
    body, marker, schedule = card.partition("frankensim-gesture-schedule-v1\n")
    rows = schedule.splitlines()
    if (not marker or not breaths or len(rows) < 7 or rows[1:4] != [
        "tracks\t1", "track\tblow\tblowing-pressure", "initial\tpressure-pa\t0e0"
    ] or rows[4] != f"events\t{len(rows) - 5}"):
        raise ValueError("expected one blowing-pressure track starting at rest")

    def seconds(value):
        t = Decimal(str(value))
        if not t.is_finite() or t < 0:
            raise ValueError("expected finite, nonnegative time")
        return t

    curve = []
    for record in rows[5:]:
        event, start, ramp, unit, target = record.split("\t")
        if (event, unit) != ("event", "pressure-pa") or seconds(ramp) == 0:
            raise ValueError("expected a pressure ramp")
        curve.append((seconds(start), ramp, target))
    _, shutoff, zero = curve.pop()
    if float(zero) != 0 or any(not 0 < float(p) < float("inf") for _, _, p in curve):
        raise ValueError("expected a single attack ending in one release to zero")

    lines = body.splitlines()
    if lines[0] == "frankensim-flue-performance-v1":
        rate = int(row(lines, "clock")[1][2])
        index, output = row(lines, "output")
        field = 1
    elif lines[0] == "frankensim-reed-performance-v1":
        index, output = row(lines, "audio")
        rate = int(output[1])
        field = 2
    else:
        raise ValueError("expected a native flue or reed performance")
    if duration_s is not None:
        output[field] = str(round(seconds(duration_s) * rate))
        lines[index] = " ".join(output)

    events = []
    end = Decimal(0)
    attack_at = curve[0][0]
    # Measured contours have individually rounded timestamps. Preserve those
    # offsets exactly instead of accumulating the nominal ramp durations.
    attack_end = max(t + seconds(ramp) for t, ramp, _ in curve) - attack_at
    for start, stop in breaths:
        start, stop = seconds(start), seconds(stop)
        if start < end or stop < start + attack_end:
            raise ValueError("breaths overlap or truncate the attack")
        for t, ramp, target in curve:
            at = rust_e(float(start + t - attack_at))
            events.append(f"event\t{at}\t{ramp}\tpressure-pa\t{target}")
        events.append(f"event\t{rust_e(float(stop))}\t{shutoff}\tpressure-pa\t{zero}")
        end = stop + seconds(shutoff)
    if end * rate > int(output[field]):
        raise ValueError("release extends past audio span")
    return "\n".join([*lines, marker.rstrip(), *rows[:4], f"events\t{len(events)}", *events, ""])
