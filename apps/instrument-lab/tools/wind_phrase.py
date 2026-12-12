"""Play a fixed fingering in one native wind solve with pressure and jet gestures."""

import math
from decimal import Decimal, InvalidOperation

from render_material_strings import row, rust_e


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
