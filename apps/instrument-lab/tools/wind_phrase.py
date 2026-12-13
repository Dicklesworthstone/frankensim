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


def flute_octave(held: str, note: str, reads: str, *, vary_width=False) -> tuple[str, dict[str, str]]:
    """On one fingering compare either lip travel timing or the width of the blown sheet."""
    # Both pairs share their fingering (UNSW, modern B foot, G4 and A5).
    # De la Cuadra, Fig. 3.4 gives separate mf operating points, not a
    # recorded octave slur. Keep height and the physical window at the first note.
    other = {"G4": "G5", "A5": "A4"}.get(note)
    if other is None:
        raise ValueError("expected the PF-661 G4 or A5 fingering")
    schema, *rows = reads.splitlines()
    points = [r for r in csv.DictReader(rows, delimiter="\t")
              if r["note"] in (note, other) and r["dynamic"] == "mf"]
    if (schema != "frankensim.player-flute-controls-figure-reads.v1" or len(points) != 2
            or {r["note"] for r in points} != {note, other}
            or len({(r["source_id"], r["player"]) for r in points}) != 1):
        raise ValueError("expected one measured mf octave from the same flute player")
    values = {r["note"]: (float(r["pm_pa"]), float(r["w_m"]), float(r["width_sm_over_h_m"])) for r in points}
    (p0, w0, width0), (p1, w1, width1) = values[note], values[other]
    header, lines, pressure = _pressure_track(held)
    body = header.splitlines()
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
    body.insert(index, f"jet_length_domain {rust_e(min(w0, w1))} {rust_e(max(w0, w1))}")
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
