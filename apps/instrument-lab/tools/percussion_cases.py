"""Physical inputs for the fs-couple percussion bench. All dimensions below are estimates."""
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[3] / "crates/fs-couple/examples/percussion"
# Nominal shell diameter and depth, inches. Reuse the example's film, air and mesh.
DRUMS = {"kick": (22, 16), "snare": (14, 6.5), "snare-off": (14, 6.5),
         "tom-10": (10, 8), "tom-12": (12, 9), "tom-14": (14, 10), "floor-16": (16, 16)}
METAL = {"hihat-closed": 14, "hihat-open": 14, "hihat-pedal": 14, "crash": 16, "ride": 20}
PIECES = tuple(DRUMS) + tuple(METAL)
KIT_IDS = {"snare-off": "snare", "tom-10": "tom10", "tom-12": "tom12", "tom-14": "tom14",
           "floor-16": "floor", "hihat-closed": "hat_closed", "hihat-open": "hat_open",
           "hihat-pedal": "hat_pedal"}
SAMPLE_RATE = 48000


def rows(path):
    for line in path.read_text().splitlines():
        line = line.partition("#")[0].strip()
        if line:
            yield line.split(",")


def write_card(path, records):
    path.write_text("".join(",".join(map(str, row)) + "\n" for row in records))
    return str(path)


def public_piece(piece, inputs):
    """Compose the shipped estimated specimen cards; no reference audio enters the renderer."""
    controls = ["--analytic-newton", "--impact-substeps", "8", "511"]
    mic = []
    if piece in DRUMS:
        diameter, depth = DRUMS[piece]
        radius = diameter * 0.0127
        spec = inputs / f"{piece}.fsd"
        write_card(spec, (["geometry", radius - 0.0075, depth * 0.0254, radius]
                          if row[0] == "geometry" else row
                          for row in rows(EXAMPLE / "estimated_drum.fsd")))
        controls += ["--drum-spec", str(spec)]
        command = "drum-stretch-mic"
        if piece.startswith("snare"):
            command = piece + "-mic"
            controls += ["--snare-spec", str(EXAMPLE / "estimated-snare.fsn"), "--head-stretching"]
        if piece == "kick":
            controls += ["--mallet-spec", str(EXAMPLE / "estimated-felt-mallet.fsmallet")]
        mic = [0.08, 0.05, 0.45]
    else:
        radius = METAL[piece] * 0.0127
        profile = inputs / f"{piece}.profile"
        # Stretch the bow radially while preserving the central mounting hole and felt seats.
        shell = list(rows(EXAMPLE / "estimated-splash.profile"))
        for row in shell:
            if row[0] == "station" and float(row[1]) > 0.012:
                row[1] = 0.012 + (float(row[1]) - 0.012) * (radius - 0.012) / (0.1016 - 0.012)
            if row[0] == "band_hz":
                row[2] = 560  # public issue #10's estimated kit shell window
        write_card(profile, shell)
        if piece.startswith("hihat"):
            card = inputs / f"{piece}.fshh"
            hat = [r for r in rows(EXAMPLE / "estimated-hihat.fshh") if r[0] != "pedal"]
            for row in hat:
                if row[0] == "shell":
                    row[3] = profile.name
                if row[0] == "site":
                    row[1:3] = [float(v) * radius / 0.1016 for v in row[1:3]]
            # Open: no pedal force. Closed: hold through the measured tail.
            # Foot chick: brief loading pulse, with the stick stationary.
            force = {"hihat-closed": [(0, 0), (.001, 60), (4.5, 60), (4.51, 0)],
                     "hihat-open": [(0, 0), (4.51, 0)],
                     "hihat-pedal": [(0, 0), (.008, 60), (.035, 60), (.045, 0)]}[piece]
            write_card(card, hat + [["pedal", t, f] for t, f in force])
            command = "hihat-wav"
        else:
            # A finite receiver also admits the nominal 20-inch ride.
            command = "splash-mic" if piece == "ride" else "splash-wav"
            controls += ["--shell-profile", str(profile)]
    spec = dict(command=command, args=controls, full_scale_pa=200 if piece in DRUMS else 20,
                mic=mic, positions=[[0.28*radius, 0.01], [0.68*radius, 0.01]],
                drive={"min_m_s": 0.65, "max_m_s": 2.4})
    if piece.startswith("hihat"):
        spec["card"] = str(card)
    return spec


def analysis_frames(piece):
    """Maximum observation horizon shared by the render and the specimen bench."""
    if piece in ("crash", "ride"):
        duration = 9  # native WAV limit is 10 s; some reference tails exceed it
    elif piece == "hihat-open":
        duration = 8
    elif piece.startswith(("tom", "floor")):
        duration = 4.5
    else:
        duration = 2.25
    return round(duration * SAMPLE_RATE)


def cases(piece, spec, card_dir, inputs):
    """Two launch speeds at each of two physical positions, or two foot-force amplitudes."""
    command = spec["command"]
    if piece == "snare-off" and command == "snare-mic":
        command = "snare-off-mic"
    frames = max(analysis_frames(piece), spec.get("frames", 0))
    positions = spec["positions"][:2]
    if len(positions) == 1:
        x, y = positions[0]
        positions = [positions[0], [0.74*x, y + 0.006]]
    for velocity in range(2):
        drive = spec["drive"]
        speed = [drive["min_m_s"], drive["max_m_s"]][velocity]
        for pos, xy in enumerate(positions[:1] if piece == "hihat-pedal" else positions):
            args = [command]
            if "card" in spec:
                card = card_dir / spec["card"]
                if piece == "hihat-pedal":
                    # Keep shell inputs relative to the original card; vary pedal impulse
                    # at fixed time with zero stick launch (there is no strike position).
                    modified = list(rows(card))
                    for row in modified:
                        if row[0] == "shell":
                            row[3] = str((card.parent / row[3]).resolve())
                        if row[0] == "pedal":
                            row[2] = float(row[2]) * (0.55 if velocity == 0 else 1.0)
                    card = Path(write_card(inputs / f"pedal-{velocity}.fshh", modified))
                    speed = 0
                args.append(str(card))
            args.extend(map(str, [frames, spec["full_scale_pa"], *spec.get("mic", [])]))
            args.extend(spec["args"])
            if spec.get("mic_right"):
                args += ["--microphone-right", ",".join(map(str, spec["mic_right"]))]
            args += ["--strike-speed-m-s", str(speed), "--strike-position-m", *map(str, xy)]
            yield dict(piece=piece, velocity=velocity, position=pos, frames=frames, args=args)
