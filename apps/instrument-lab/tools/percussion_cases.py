"""Physical inputs for the fs-couple percussion bench. All dimensions below are estimates."""
from pathlib import Path
from typing import NamedTuple

from percussion_radiation import public_radiation_card

EXAMPLE = Path(__file__).resolve().parents[3] / "crates/fs-couple/examples/percussion"


# Nominal size, film and installed tension estimates from music_theory_data_tool
# a4aefcb7d23f, skills/synth-audition/assets/frankensim-kit/{kick22,snare14,
# tom10,tom12,tom14,floor16}.fsd. The native loss and ambient declarations
# come from estimated_drum.fsd because no measured film/edge loss is supplied.
class Drum(NamedTuple):
    diameter_in: float
    depth_in: float
    batter_tension_n_m: int
    resonant_tension_n_m: int
    band_hz: tuple[int, int]
    resonant_thickness_m: float = 0.000254


SNARE = Drum(14, 6.5, 3000, 1500, (80, 800), 0.0000762)
DRUMS = {
    "kick": Drum(22, 16, 1300, 1100, (40, 300)),
    "snare": SNARE, "snare-off": SNARE,
    "tom-10": Drum(10, 8, 2600, 2600, (80, 700)),
    "tom-12": Drum(12, 9, 2300, 2300, (65, 700)),
    "tom-14": Drum(14, 12, 2100, 2100, (55, 550)),
    "floor-16": Drum(16, 16, 1900, 1700, (45, 400)),
}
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
        drum = DRUMS[piece]
        radius = drum.diameter_in * 0.0127
        spec = inputs / f"{piece}.fsd"
        records = list(rows(EXAMPLE / "estimated_drum.fsd"))
        for row in records:
            if row[0] == "geometry":
                row[1:] = [radius - 0.0075, drum.depth_in * 0.0254, radius]
            elif row[:2] == ["head", "batter"]:
                row[6] = drum.batter_tension_n_m
            elif row[:2] == ["head", "resonant"]:
                row[2], row[6] = drum.resonant_thickness_m, drum.resonant_tension_n_m
            elif row[0] == "band_hz":
                row[1:] = drum.band_hz
        write_card(spec, records)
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
        # Nominal meridian scalings from music_theory_data_tool's 14-inch hat,
        # 16-inch crash and 20-inch ride cards (a4aefcb7d23f). A thinner
        # unstretched 8-inch section would give a different retained spectrum.
        height, thickness, upper_hz = {14: (1.45, 1.50, 560), 16: (1.70, 1.25, 500),
                                       20: (1.85, 1.55, 420)}[METAL[piece]]
        shell = list(rows(EXAMPLE / "estimated-splash.profile"))
        for row in shell:
            if row[0] == "station":
                r, z, t = map(float, row[1:])
                scaled_radius = r * radius / 0.1016
                # The stand contacts at 12 mm must lie on bronze. Retain
                # the reference hole on the crash and ride at that mounting.
                if r == 0.00615 and scaled_radius >= 0.012:
                    scaled_radius = r
                row[1:] = [scaled_radius, z * height, t * thickness]
            if row[0] == "band_hz":
                row[2] = upper_hz
        write_card(profile, shell)
        if piece.startswith("hihat"):
            card = inputs / f"{piece}.fshh"
            hat = [r for r in rows(EXAMPLE / "estimated-hihat.fshh") if r[0] != "pedal"]
            for row in hat:
                if row[0] == "shell":
                    row[3] = profile.name
                if row[0] == "site":
                    row[1:3] = [float(v) * (0.96 * radius / 0.098) for v in row[1:3]]
                if row[0] == "separation_m":
                    row[1] = 0.0008 if piece == "hihat-closed" else 0.008
            # Open: no pedal force. Closed: hold through the measured tail.
            # Foot chick: brief loading pulse, with the stick stationary.
            end = analysis_frames(piece) / SAMPLE_RATE
            force = {"hihat-closed": [(0, 0), (.001, 60), (end - 1/SAMPLE_RATE, 60), (end, 0)],
                     "hihat-open": [(0, 0), (end, 0)],
                     "hihat-pedal": [(0, 0), (.006, 70), (.358, 70), (.360, 0)]}[piece]
            write_card(card, hat + [["pedal", t, f] for t, f in force])
            command = "hihat-wav"
        else:
            # A finite receiver also admits the nominal 20-inch ride.
            command = "splash-mic" if piece == "ride" else "splash-wav"
            controls += ["--shell-profile", str(profile)]
    controls += ["--radiation-spec", str(public_radiation_card(piece, inputs))]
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
    # Both wire states share the production kit's snare card. Only the
    # command switches the native wire bank, including for far-field WAVs.
    if piece == "snare-off" and command in ("snare-mic", "snare-wav"):
        command = "snare-off-" + command.removeprefix("snare-")
    if piece in ("snare", "snare-off") and command not in (piece + "-mic", piece + "-wav"):
        raise ValueError(f"{piece}: mismatched snare wire command {command!r}")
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
