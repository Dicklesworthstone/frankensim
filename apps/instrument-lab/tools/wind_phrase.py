"""Play a fixed fingering in one native wind solve, changing only the pressure schedule."""

from decimal import Decimal

from render_material_strings import row, rust_e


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
