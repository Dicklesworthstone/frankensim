"""Play a fixed fingering in one native wind solve with pressure and jet gestures."""

import csv
import math
from decimal import Decimal, InvalidOperation
from statistics import median

from render_material_strings import row, rust_e


def slot_flow(pressure_pa, height_m, span_m, density_kg_m3):
    """Volume rate in m³/s of a Bickley sheet jet at Bernoulli speed.

    Integrating sech² across the jet gives twice its half-width (2h/5).
    Use the supply density, independent of the gas in the receiving duct.
    """
    import numpy as np
    return .8*height_m*span_m*np.sqrt(2*pressure_pa/density_kg_m3)


def velocity_head(speed_m_s, density_kg_m3):
    """Pressure drop in Pa across an ideal restriction at the given speed."""
    return .5*density_kg_m3*speed_m_s**2


def open_tract(*, glottis=221e-6, contraction=.65):
    """Length (m), effective throat and 45 nodal areas (m²).

    Supply the open area in m² and the dimensionless contraction of
    the stream. The default uses a sharp restriction. Keep the area
    of the airway distinct from the smaller area of the moving jet.
    """
    import json
    from pathlib import Path
    import numpy as np

    data = Path(__file__).resolve().parents[3] / "data"
    # Story (2008), Table I. Borrow the open oral cavity of [ɑ].
    # The speaker constricted the pharynx for speech. During a quick
    # inspiration assume it opens at least as far as the mean male
    # glottis measured by Scheinherr et al. (2015), Table 3.
    path = data/"instruments/descriptions/voice/story2008-table-I-area-functions.tsv"
    rows = csv.reader((line for line in path.read_text().splitlines()
                       if line and not line.startswith("#")), delimiter="\t")
    col = next(rows).index("ɑ")
    if not (math.isfinite(glottis) and glottis > 0 and 0 < contraction <= 1):
        raise ValueError("Invalid glottal opening or contraction")
    section = [max(glottis, float(next(rows)[col])*1e-4) for _ in range(44)]
    length = float(next(rows)[col])*.01*44
    interior = [(a+b)/2 for a,b in zip(section, section[1:])]
    profile = [section[0], *interior, section[-1]]
    # The centre of the mouth is still set for playing. Taper the
    # final centimetre to the two corners at the fully open jaw angle
    # of OralSeal. This is a fixed acoustic approximation. The actual
    # gaps and the pressure drop change throughout every breath.
    card = json.loads((data/"anatomy/human/airway.json").read_text())
    drop = card["mandible_lever_m"]*np.sin(.105)
    corners = 2*card["corner_width_m"]*drop
    profile[-4:] = np.linspace(profile[-4],corners,4)
    return length, contraction*glottis, *profile


def airway_parameters(card, throat_m2):
    """Two-compartment chest and oral dimensions in native SI order."""
    return [
        card["vital_capacity_m3"], card["initial_m3"], card["resting_m3"],
        card["compliance_m3_per_cmH2O"]/98.0665, card["left_fraction"],
        card["left_resistance_Pa_s_m3"], card["right_resistance_Pa_s_m3"],
        card["diaphragm_fraction"], card["diaphragm_area_m2"],
        card["mandible_lever_m"], card["tongue_rest_gap_m"],
        card["tongue_width_m"], card["corner_width_m"], throat_m2,
    ]


def inspired_flow(binary, card, throat_m2, pressure_pa, out_m3_s):
    """Drive the open mouth and chest on the 1 ms clock. Return m³/s."""
    import subprocess
    import numpy as np
    body = np.array(airway_parameters(card, throat_m2), dtype="<f8")
    drive = np.column_stack((pressure_pa, out_m3_s)).astype("<f8")
    result = subprocess.run([binary, "--breathe"], check=True, timeout=45,
                            input=body.tobytes()+drive.tobytes(), stdout=subprocess.PIPE)
    flow = np.frombuffer(result.stdout, dtype="<f8")
    if flow.shape != (len(drive),):
        raise ValueError("Missing or extra respiratory flow samples")
    return flow


def free_breath(binary, parameters, pressure_pa, activation, gap_m, width_m):
    """Advance one mouth and chest for both phases on the 1 ms clock."""
    import subprocess
    import numpy as np
    body = np.asarray(parameters, dtype="<f8")
    drive = np.column_stack((pressure_pa, activation, gap_m, width_m)).astype("<f8")
    if body.shape != (16,) or drive.shape[1] != 4:
        raise ValueError("Expected a free-mouth card and four drive columns")
    result = subprocess.run([binary, "--blow"], check=True, timeout=45,
                            input=body.tobytes()+drive.tobytes(), stdout=subprocess.PIPE)
    return np.frombuffer(result.stdout, dtype="<f8").reshape(len(drive), 16)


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


def flute_acoustic_feedback(card: str) -> str:
    """Measure the nearest vent along the PF-661's rooted duct tree, including its chimney."""
    lines = card.splitlines()
    distances = {"0": Decimal(0)}
    vents = {row(lines, "outlets")[1][1]}
    for line in lines:
        if line.startswith("duct_section "):
            _, start, end, length, *_ = line.split()
            if start not in distances or end in distances or Decimal(length) <= 0:
                raise ValueError("expected the PF-661 sections in bore order")
            distances[end] = distances[start] + Decimal(length)
        elif line.startswith("outlet "):
            vents.add(line.split()[1])
    if not vents <= distances.keys() or "0" in vents:
        raise ValueError("vent outside the PF-661 duct tree")
    path_m = min(distances[node] for node in vents)
    lines.insert(row(lines, "jet_length_domain")[0], f"jet_feedback acoustic {path_m}")
    return "\n".join(lines) + "\n"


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
    """Rotate the receiver about the mouth's y axis, from +z toward +x."""
    body = card.splitlines()
    index, mic = row(body, "receiver")
    _, mouth = row(body, "mouth_radiation")
    x, y, z = map(float, mic[1:4])
    origin = float(mouth[1])
    if not (all(map(math.isfinite, (x, y, z, origin))) and z > 0 and -90 < degrees < 90):
        raise ValueError("expected a receiver above the baffle and a turn strictly between -90 and 90 degrees")
    if degrees == 0:
        return card
    # Even nominally overhead pan-pipe receivers have rounded x positions.
    # Rotate the actual displacement to preserve the mouth-to-mic distance.
    theta = math.radians(degrees)
    dx = x - origin
    c, s = math.cos(theta), math.sin(theta)
    mic[1] = f"{origin + dx * c + z * s:.12f}"
    mic[3] = f"{z * c - dx * s:.12f}"
    if not (math.isfinite(float(mic[1])) and 0 < float(mic[3]) < math.inf):
        raise ValueError("receiver turn leaves the upper half-space")
    body[index] = " ".join(mic)
    return "\n".join(body) + "\n"


def _flue_gestures(lines: list[str], rows: list[str]) -> str:
    """Budget the edited tracks as fs-couple does before coalescing steady ticks."""
    _, mechanics, audio = row(lines, "clock")[1]
    frames = int(row(lines, "output")[1][1])
    key, hz = rows[0].split("\t")
    mechanics, audio, hz = int(mechanics), int(audio), int(hz)
    if (key != "control_rate_hz" or not 0 < hz <= mechanics or audio <= 0
            or mechanics % audio or frames <= 0):
        raise ValueError("expected positive aligned flue clocks and audio span")
    # The last mechanical frame can precede a fractional control interval.
    last_tick = (frames * (mechanics // audio) - 1) * hz // mechanics
    counts = [int(r.split()[1]) for r in rows if r.startswith("events\t")]
    tracks = len(counts)
    assignments = (last_tick + 1) * tracks
    index, (_, controls, scans) = row(lines, "controls")
    if not counts or max(int(controls), assignments) > 262144 or max(counts) > 16384:
        raise ValueError("gesture exceeds the native flue control or event budget")
    if any(float(r.split()[1]) > last_tick / hz for r in rows if r.startswith("event\t")):
        raise ValueError("gesture starts after the last observed control tick")
    work = (last_tick + 1) * sum(tracks + n + 1 for n in counts)
    lines[index] = f"controls {max(int(controls), assignments)} {max(int(scans), work)}"
    return "\n".join([*lines, "frankensim-gesture-schedule-v1", *rows, ""])


def jet_angle(card: str, turns: list[tuple[float, float, float]]) -> str:
    """Add (start s, ramp s, target rad) to a free jet without re-timing its breath."""
    body, _, schedule = card.partition("frankensim-gesture-schedule-v1\n")
    lines, rows = body.splitlines(), schedule.splitlines()
    if (not body.startswith("frankensim-flue-performance-v1\n") or not turns or len(rows) < 5
            or rows[1:3] != ["tracks\t1", "track\tblow\tblowing-pressure"]):
        raise ValueError("expected a single flue pressure track and at least one jet turn")
    if row(lines, "windway")[1][1] != "none":
        raise ValueError("jet turns require a free lip jet")
    initial = float(row(lines, "flue")[1][5])
    rate = int(row(lines, "clock")[1][2])
    frames = int(row(lines, "output")[1][1])
    if not abs(initial) < math.pi / 2:
        raise ValueError("expected an admissible initial angle")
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
    return _flue_gestures(lines, rows)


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


def flute_register_return(held: str, note: str, reads: str, *, dip_pa: float | None = None) -> tuple[str, dict[str, str]]:
    """Compare two lip paths on one continuous breath, including the pressure dip."""
    other, values, body, lines, pressure = _flute_octave_start(held, note, reads, via="D4")
    p0, w0, width0 = values[note]
    p1, w1, width1 = values[other]
    dip, reach, _ = values["D4"]
    if dip_pa is not None:
        dip = dip_pa
    if (not (0 < dip < p0 < p1 and 0 < w1 < w0 < reach < math.inf)
            or float(row(body, "flue")[1][1]) != width0 or float(pressure[-1][1]) <= 1.95):
        raise ValueError("expected a positive pressure dip below the starting note and room to return via D4 distance")

    # Both lip paths use the same dip, including any pressure override. Keep this fingering's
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


# Fletcher (1975), Eq. 2, median lip-to-edge distance in mm, converted to m.
_A4_DISTANCE = round((1.8 + 100 / math.sqrt(440)) / 1000, 5)


def flute_vibrato(held: str) -> tuple[str, str, float, int]:
    """Vary the player's blowing pressure only. Keep the entire attack and release."""
    header, lines, events = _pressure_track(held)
    _, response = row(header.splitlines(), "jet_response")
    if response[1:2] != ["forced-bickley"] or response[-2] != "reference-pa":
        raise ValueError("expected a forced jet with a fixed pressure reference")
    ref = float(response[-1])
    pressures = [float(e[4]) for e in events]
    if ref <= 0 or max(pressures) != ref:
        raise ValueError("expected a held breath at the reference pressure")
    top = pressures.index(ref)
    if (float(events[top][1]) + float(events[top][2]) > 0.4
            or any(p <= q for p, q in zip(pressures[top:], pressures[top + 1:]))):
        raise ValueError("expected a single hold before release")
    release = Decimal(events[top + 1][1])
    cycles = int((release - Decimal("0.4")) * 5)
    if cycles < 1:
        raise ValueError("hold too short for one full pressure cycle")
    if 20 * cycles + len(events) > 16384:
        raise ValueError("pressure cycles exceed the native event budget")
    # Fletcher (1975), p. 237, reports ~5 Hz and ~10% pressure amplitude.
    # Use a sinusoidal input approximation with 20 linear ramps per cycle.
    # End exactly at the plateau, leaving the release columns untouched.
    ramps = []
    for i in range(20 * cycles):
        phase = math.tau * ((i + 1) % 20) / 20
        target = round(ref * (1 + 0.1 * math.sin(phase)), 6)
        ramps.append(f"event\t{rust_e((40 + i) / 100)}\t1e-2\tpressure-pa\t{rust_e(target)}")
    cut = 6 + top
    rows = [*lines[:4], f"events\t{len(events) + len(ramps)}", *lines[5:cut], *ramps, *lines[cut:]]
    return flute_audio_controls(header + "\n".join(rows) + "\n"), flute_audio_controls(held), float(release), cycles


def flute_a5_vibrato(held: str, reads: str) -> str:
    """Superpose Vauthrin's oscillating mouth pressure on the PF-661 A5 plateau."""
    header, lines, events = _pressure_track(held)
    _, response = row(header.splitlines(), "jet_response")
    if (response[-2:] != ["reference-pa", "6.28e2"] or len(events) != 2
            or float(events[0][4]) != 628 or float(events[0][1]) + float(events[0][2]) > 0.4
            or float(events[1][1]) < 1.75):
        raise ValueError("expected a held PF-661 A5 through the recorded gesture")
    delta = [float(x) for line in reads.splitlines() if not line.startswith("#") for x in line.split()]
    if len(delta) != 134 or any(not -250 <= p <= 250 for p in delta):
        raise ValueError("expected the 10 ms A5 pressure deviations inside the Fig. 8.10 axes")
    # Join the near-zero crossings to the hold. The figure supplies no DC
    # pressure, so retain the card's reference and never scale the deviations.
    ramps = [f"event\t{rust_e((40 + i) / 100)}\t1e-2\tpressure-pa\t{rust_e(628 + p)}"
             for i, p in enumerate([*delta, 0.0])]
    rows = [*lines[:4], f"events\t{len(events) + len(ramps)}", lines[5], *ramps, lines[6]]
    return flute_audio_controls(header + "\n".join(rows) + "\n")


def flute_vibrato_aim(wave: str, cycles: int) -> dict[str, str]:
    """Test both signs of a jet turn on the same breath, keeping the original centre."""
    header, _, events = _pressure_track(wave)
    body = header.splitlines()
    h, length, offset, initial = map(float, row(body, "flue")[1][2:6])
    # Largest symmetric excursion inside Onogi et al. (2021), Table 1.
    # Synchronizing the turn to the breath is an experimental input.
    travel = min(0.49 * h - offset, offset + 0.01 * h)
    if not (initial == 0 and 0 < travel < math.inf and 0 < length < math.inf):
        raise ValueError("expected an untilted jet inside the player offset range")
    start = next((i for i, e in enumerate(events) if float(e[1]) == 0.4), len(events))
    ramps = events[start:start + 20 * cycles]
    if cycles < 1 or len(ramps) != 20 * cycles or ramps[-1][4] != events[start - 1][4]:
        raise ValueError("expected complete pressure cycles returning to the held breath")
    ref = float(ramps[-1][4])
    # y = offset - length * tan(angle). A positive angle brings the jet inward.
    turns = [(float(e[1]), float(e[2]), math.atan(travel * (float(e[4]) - ref) / (0.1 * ref * length)))
             for e in ramps]
    return {key: flute_audio_controls(jet_angle(wave, [(t, dt, sign * a) for t, dt, a in turns]))
            for key, sign in (("in", 1), ("out", -1))}


def flute_a4_release(a5_held: str, d4_held: str, reads: str, a5_trace: str,
                     *, long_jet=False) -> tuple[str, str, float]:
    """Transfer the D4 rise and A5 ending to a steady A4, preserving their time scales."""
    _, values, body, lines, _ = _flute_octave_start(a5_held, "A4", reads)
    if long_jet:
        index, flue = row(body, "flue")
        flue[3] = str(_A4_DISTANCE)
        body[index] = " ".join(flue)
        index, domain = row(body, "jet_length_domain")
        body[index] = f"jet_length_domain {domain[1]} {rust_e(_A4_DISTANCE)}"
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


def flute_a4_motion(shaped: str, reads: str, *, geometry="card") -> tuple[dict[str, str], float]:
    """Play the inner A4 columns once between the common rise and release."""
    header, lines, pressure = _pressure_track(shaped)
    body = header.splitlines()
    index, flue = row(body, "flue")
    width, height, length = map(float, flue[1:4])
    if len(pressure) != 16 or float(pressure[11][4]) != 478 or height != 0.00098:
        raise ValueError("expected the shaped A4 with twelve rise and four release columns")
    shift = 0.0
    if geometry == "scaled":
        # Onogi et al. (2021), Table 1. The card carries 0.29 mm from a
        # 1.2 mm slit. Transfer the measured y/h instead. The reference
        # direction already accounts for jet angle. No second tilt.
        if float(flue[4]) != 0.00029 or float(flue[5]) != 0:
            raise ValueError("expected the original PF-661 offset without extra jet tilt")
        flue[4] = str(Decimal(flue[2]) * Decimal("0.24"))
        body[index] = " ".join(flue)
    elif geometry == "distance":
        # Fletcher (1975), Eq. 2, in mm. Keep FA's excursions about
        # the new median, including the return to it on the last column.
        shift = _A4_DISTANCE - length
        length = _A4_DISTANCE
        flue[3] = str(length)
        body[index] = " ".join(flue)
    elif geometry != "card":
        raise ValueError("expected card, scaled or distance geometry for A4")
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
                       round((618 - distance) * 0.01 / 48 + shift, 5),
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


def flute_played_octave(held: str, reads: str, *, measured_height=False,
                        pressure_reads: str | None = None, area_reads: str | None = None,
                        sheet_area: str | None = None, aim_ratio: float | None = None,
                        repeat: bool = False, entry_reads: str | None = None) -> tuple[str, str]:
    """Compare travel, opening, height or jet offset against a matched control."""
    header, lines, _ = _pressure_track(held)
    body = header.splitlines()
    index, flue = row(body, "flue")
    if (list(map(float, flue[2:4])) != [0.00098, 0.00625]
            or row(body, "jet_response")[1][-2:] != ["reference-pa", "4.38e2"]):
        raise ValueError("expected the PF-661 G4 starting card")
    source = csv.reader((s for s in reads.splitlines() if not s.startswith("#")), delimiter="\t")
    if next(source, None) != ["time_ms", "pm_pa", "w_mm", "h_mm"]:
        raise ValueError("expected Fig. 6 time, pressure, lip distance and height")
    readings = list(source)
    points = [(int(t), int(p), float(Decimal(w) / 1000)) for t, p, w, _ in readings]
    if (len(points) != 36 or points[0][:2] != (6378, 0) or points[-1][:2] != (8405, 0)
            or any(not 0 < p <= 600 for _, p, _ in points[1:-1])
            or any(not 0.005 < w < 0.008 for _, _, w in points)
            or any(a[0] >= b[0] for a, b in zip(points, points[1:]))):
        raise ValueError("expected one complete G octave inside the Fig. 6 axes")

    # Keep the independent pressure reference and the same spreading domain
    # on both sides. Retain the plotted times, including the uneven intervals.
    lengths = [w for _, _, w in points]
    if measured_height:
        # Median of FA's lower G in the h panel (see the readings table).
        # A constant slit lets the solver prepare one consistent jet profile.
        flue[2] = "0.00078"
    flue[3] = str(lengths[0])
    body[index] = " ".join(flue)
    body.insert(row(body, "controls")[0], f"jet_length_domain {rust_e(min(lengths))} {rust_e(max(lengths))}")

    frames = [t for t, _, _ in points]
    period_ms = frames[-1] - frames[0] + 48

    def track(name, unit, times, values, *, silent_first=False, release=None):
        if repeat:
            # The plotted pressure falls away near 6.330 s, 48 ms before
            # the chosen start of the G phrase. Return the lips during rest.
            first_times = times
            first = [0] * len(values) if silent_first else values
            if release is not None:
                # Replace the last 100 ms before the second attack, including
                # the gap. The second copy retains the original G release.
                end = frames[0] + period_ms
                keep = sum(t < end - 100 for t in times)
                first_times = [*times[:keep], *range(end - 100, end, 4)]
                first = [*first[:keep], *release]
            times = [*first_times, *(t + period_ms for t in times)]
            values = [*first, *values]
        rows = [f"track\t{name}", f"initial\t{unit}\t{rust_e(values[0])}", f"events\t{len(values) - 1}"]
        for t, end, value in zip(times[:-1], times[1:], values[1:], strict=True):
            start = (t - points[0][0]) / 1000
            rows.append(f"event\t{rust_e(start)}\t{rust_e((end - t) / 1000)}\t{unit}\t{rust_e(value)}")
        return rows

    times, pressure = frames, [p for _, p, _ in points]
    if pressure_reads is not None:
        # P_m was measured separately from the 17 fps lip video. Preserve
        # both time grids and let the native sampler interpolate each track.
        values = [int(p) for r in pressure_reads.splitlines() if not r.startswith("#") for p in r.split()]
        if len(values) != 505 or any(not 0 < p <= 600 for p in values):
            raise ValueError("expected the 4 ms Fig. 6 mouth pressure readings")
        times, pressure = [frames[0], *range(6382, 8399, 4), frames[-1]], [0, *values, 0]
    if entry_reads is not None and not repeat:
        raise ValueError("the pressure fall needs a preceding octave")
    if repeat:
        if aim_ratio is not None or sheet_area != "measured":
            raise ValueError("repeat needs the measured sheet and the original jet aim")
        # Match onset draws on the second attack even across the silent first pass.
        i, jet = row(body, "jet")
        if len(jet) != 5:
            raise ValueError("expected the PF-661 onset stream")
        body[i] += " sample-clock"
        i, output = row(body, "output")
        output[1] = str(int(output[1]) + period_ms * (int(row(body, "clock")[1][2]) // 1000))
        body[i] = " ".join(output)
    breath = track("blow\tblowing-pressure", "pressure-pa", times, pressure)

    def take(distances, widths=None, heights=None, grid=frames, angles=None, blow=breath):
        lip = track("lip\tjet-length", "length-m", frames, distances)
        span = [] if widths is None else track("span\tjet-width", "length-m", grid, widths)
        slit = [] if heights is None else track("slit\tjet-height", "length-m", grid, heights)
        aim = [] if angles is None else track("angle\tjet-angle", "angle-rad", grid, angles)
        tracks = f"tracks\t{2 + bool(span) + bool(slit) + bool(aim)}"
        # Keep both sides on the same integer-ms grid within 262144 assignments.
        card = "\n".join([*body, lines[0], tracks, *blow, *lip, *span, *slit, *aim]) + "\n"
        divisor = 4 if repeat else 3 if aim else 2 if span else 1
        return flute_audio_controls(card, divisor=divisor)

    if aim_ratio is not None and (sheet_area != "measured" or not math.isfinite(aim_ratio)
                                  or list(map(float, flue[4:6])) != [0.00029, 0.0]):
        raise ValueError("jet aim needs the measured sheet and the PF-661 reference offset")
    if sheet_area is not None and (sheet_area not in ("measured", "fixed") or measured_height
                                   or area_reads is None or pressure_reads is None):
        raise ValueError("a moving slit needs the reference jet, measured pressure and a measured or fixed area")
    if area_reads is not None:
        area = csv.reader((r for r in area_reads.splitlines() if not r.startswith("#")), delimiter="\t")
        if next(area, None) != ["time_ms", "sm_px"]:
            raise ValueError("expected Fig. 3.6 lip area pixels")
        pixels = [(int(t), int(y)) for t, y in area]
        if [t for t, _ in pixels] != frames[:-1] or any(not 645 <= y < 742 for _, y in pixels):
            raise ValueError("expected lip areas on the G octave video grid through the last sounding frame")
        if sheet_area is not None:
            heights = [float(Decimal(h) / 1000) for _, _, _, h in readings]
            if any(not 0 < h <= float(flue[2]) for h in heights) or heights[-1] != heights[-2]:
                raise ValueError("expected the last sounding height through release and the reference as upper bound")
            body.insert(row(body, "controls")[0], f"jet_height_min {rust_e(min(heights))}")
            areas = [(742 - y) * 40e-6 / 97 for _, y in pixels]
            areas.append(areas[-1])
            if sheet_area == "fixed":
                areas = [median(areas[2:18])] * len(frames)
            # S/h is not linear during a ramp. Subdivide each video interval
            # to keep the between-knot area error below 0.001 mm² on both takes.
            grid = [frames[0]]
            moving = [heights[0]]
            opening = [areas[0]]
            travel = [lengths[0]]
            for i, (start, end) in enumerate(zip(frames, frames[1:])):
                for j in range(1, 11):
                    t = start + round(j * (end - start) / 10)
                    grid.append(t)
                    q = (t - start) / (end - start)
                    moving.append(round(heights[i] + q * (heights[i + 1] - heights[i]), 9))
                    opening.append(areas[i] + q * (areas[i + 1] - areas[i]))
                    travel.append(lengths[i] + q * (lengths[i + 1] - lengths[i]))

            def sheet(h, angles=None, blow=breath):
                span = [round(a / value, 9) for a, value in zip(opening, h, strict=True)]
                return take(lengths, span, h, grid, angles, blow)

            if repeat:
                if entry_reads is not None:
                    fall = [int(p) for r in entry_reads.splitlines() if not r.startswith("#") for p in r.split()]
                    if len(fall) != 25 or any(not 0 <= p <= 600 for p in fall):
                        raise ValueError("expected the 100 ms Fig. 6 pressure fall before G")
                    # Keep both traces through 6.330 s. The control closes
                    # by the next bin and stays shut for the final 44 ms.
                    def entry(release):
                        return sheet(moving, blow=track("blow\tblowing-pressure", "pressure-pa",
                                                        times, pressure, release=release))
                    return entry(fall), entry(fall[:14] + [0] * 11)
                silent = track("blow\tblowing-pressure", "pressure-pa", times, pressure, silent_first=True)
                return sheet(moving), sheet(moving, blow=silent)
            if aim_ratio is not None:
                # Solve y = offset - W tan(theta) at each slit knot. This is
                # a relative turn, not the headjoint angle to the horizontal.
                offset = float(flue[4])
                turns = [math.atan((offset - aim_ratio * h) / w)
                         for h, w in zip(moving, travel, strict=True)]
                return sheet(moving, turns), sheet(moving, [0.0] * len(grid))
            return sheet(moving), sheet([median(heights[2:18])] * len(grid))

        # Equal-area rectangular slit, S_m/h. The jet profile keeps a fixed
        # height. Neither the window nor its covered fraction moves here.
        height = float(flue[2])
        widths = [round((742 - y) * 40e-6 / (97 * height), 9) for _, y in pixels]
        fixed = median(w for t, w in zip(frames[:-1], widths, strict=True) if 6492 <= t <= 7368)
        return take(lengths, [*widths, widths[-1]]), take(lengths, [fixed] * len(frames))

    return take(lengths), take([lengths[0]] * len(points))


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
    output[1] = str(int(output[1]) + int(ramp * rate))
    lines[index] = " ".join(output)
    rows[4] = "events\t4"
    rows[-1] = f"event\t{events[2][1]}\t{events[1][2]}\tpressure-pa\t{events[0][4]}"
    events[2][1] = rust_e(float(stop + ramp))
    rows.append("\t".join(events[2]))
    return _flue_gestures(lines, rows)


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
        if len(breaths) * (len(curve) + 1) > 16384:
            raise ValueError("pressure track exceeds the native flue event budget")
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
    rows = [*rows[:4], f"events\t{len(events)}", *events]
    if lines[0] == "frankensim-flue-performance-v1":
        return _flue_gestures(lines, rows)
    return "\n".join([*lines, marker.rstrip(), *rows, ""])
