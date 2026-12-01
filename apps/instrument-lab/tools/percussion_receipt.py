"""Read the percussion example's final successful WAV record from stderr."""
import json
import math
import re

PREFIX = "percussion_wav_receipt "
WAV_COMMANDS = {
    f"{piece}-{output}"
    for piece in ("splash", "drum", "drum-modal", "drum-stretch", "snare", "snare-off", "hihat")
    for output in ("wav", "mic")
}


def _one(stderr, pattern, field):
    matches = list(re.finditer(pattern, stderr, re.MULTILINE))
    if len(matches) != 1:
        raise ValueError(f"expected one legacy {field}, found {len(matches)}")
    return matches[0]


def _frequencies(text):
    values = json.loads(text)
    if (not isinstance(values, list) or not values
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)):
        raise ValueError("invalid legacy mode frequencies")
    return values


def _legacy_modes(stderr, command):
    families = re.findall(r"^(paired cymbals:|shell input=|drum input=)", stderr, re.MULTILINE)
    expected = ("paired cymbals:" if command.startswith("hihat-") else
                "shell input=" if command.startswith("splash-") else "drum input=")
    if families != [expected]:
        raise ValueError("missing or conflicting legacy instrument descriptions")
    if command.startswith("hihat-"):
        pair = _one(stderr, r"^paired cymbals: upper_modes=(\d+), lower_modes=(\d+), contact_sites=\d+, "
                    r".+?; axial carriage; maximum_rigid_shell_angle_rad=(None|Some\([0-9.eE+-]+\)); "
                    r"squeeze_film=\S+$", "paired-shell reduction")
        # shell_prepare::build adds one heave to each shell; the rocking option
        # adds two rigid tilts as well. Neither the pedal nor the stick is in these ranges.
        rigid = 1
        if pair[3] != "None":
            if not 0 < float(pair[3][5:-1]) <= 0.1:
                raise ValueError("invalid legacy hi-hat rocking bound")
            rigid = 3
        retained = [int(pair[1]), int(pair[2])]
        if min(retained) < rigid:
            raise ValueError("invalid legacy hi-hat shell counts")
        return sum(retained) - 2 * rigid
    if command.startswith("splash-"):
        shell = _one(stderr, r"^shell input=.*?,modes=(\d+),facets=\d+,", "shell reduction")
        line = _one(stderr, r"^modal frequencies_hz=(\[[^\]\n]*\])$", "shell frequencies")
        modes = _frequencies(line[1])
        if len(modes) != int(shell[1]):
            raise ValueError("legacy shell frequencies disagree with retained count")
        return sum(v > 0 for v in modes)

    drum = _one(stderr, r"^drum input=[^\n]*?; barrel=([^,]+), rigid hoops,", "drum description")
    if drum[1] != "rigid" or re.search(r"^snare carrier:", stderr, re.MULTILINE):
        raise ValueError("legacy elastic barrel or translating wire carrier needs a native receipt")
    modes = 0
    for head in (0, 1):
        line = _one(stderr, rf"^head {head}: film_mass_kg=[^,\n]+,frequencies_hz=(\[[^\]\n]*\]),"
                    r" tension_n_m=", f"drumhead {head} frequencies")
        modes += len(_frequencies(line[1]))
    if command.startswith("snare-"):
        wire = _one(stderr, r"^snare bank: strands=(\d+), modal_coordinates=(\d+), contact_points=", "wire bank")
        strands, coordinates = int(wire[1]), int(wire[2])
        if strands == 0 or coordinates == 0 or coordinates % strands:
            raise ValueError("invalid legacy wire coordinate count")
        modes += coordinates
    elif re.search(r"^snare bank:", stderr, re.MULTILINE):
        raise ValueError("unexpected legacy wire bank on a drum command")
    return modes


def _legacy_receipt(stderr, command):
    # Do not promote a pre-solve radiation plan or a partial bake to a receipt.
    summary = _one(stderr, r"^pressure WAV: frames=(\d+), channels=([12]), rate_hz=(\d+), "
                   r"full_scale_pa=[0-9.eE+-]+, clips=\d+, peak_pa=[0-9.eE+-]+, decimator_delay_frames=\d+; "
                   r"no channel normalization; acceleration is step-average tagged at step end$", "pressure WAV summary")
    bakes = list(re.finditer(r"^receiver (\d+) BEM bake: panels=\d+, inputs=\d+, band_hz=(\[[^\]\n]+\]), "
                             r"training=\d+, order_selection=\d+, independent_audit=([1-9]\d*), "
                             r"min_panels_per_wavelength=[0-9.eE+-]+, max_error=[0-9.eE+-]+, "
                             r"worst_input_rms=[0-9.eE+-]+$", stderr, re.MULTILINE))
    channels = int(summary[2])
    if (len(bakes) != channels or {int(b[1]) for b in bakes} != set(range(channels))
            or any(b.start() >= summary.start() for b in bakes)):
        raise ValueError("incomplete or duplicate audited legacy receivers")
    bands = [json.loads(b[2]) for b in bakes]
    if not all(b == bands[0] for b in bands):
        raise ValueError("legacy receivers have different acoustic bands")
    return {"schema": "frankensim-percussion-wav-receipt-v1", "receipt_source": "legacy_stderr",
            "command": command, "sample_rate_hz": int(summary[3]), "frames": int(summary[1]),
            "channels": channels, "fitted_acoustic_band_hz": bands[0],
            "structural_mode_count": _legacy_modes(stderr, command), "bench_verdict": "not_run"}


def read_receipt(stderr: str, command: str | None = None) -> dict:
    records = [line for line in stderr.splitlines() if line.startswith(PREFIX.rstrip())]
    if len(records) == 1:
        if not records[0].startswith(PREFIX):
            raise ValueError("invalid percussion WAV receipt marker")
        receipt = json.loads(records[0][len(PREFIX):])
    elif not records and command in WAV_COMMANDS and "pressure WAV:" in stderr:
        receipt = _legacy_receipt(stderr, command)
    else:
        raise ValueError(f"expected one percussion WAV receipt, found {len(records)}")
    if (not isinstance(receipt, dict)
            or receipt.get("schema") != "frankensim-percussion-wav-receipt-v1"
            or receipt.get("bench_verdict") != "not_run"):
        raise ValueError("unsupported percussion WAV receipt or invalid initial verdict")
    name = receipt.get("command")
    if not isinstance(name, str) or name not in WAV_COMMANDS or (command is not None and name != command):
        raise ValueError("invalid percussion WAV command")
    if (type(receipt.get("sample_rate_hz")) is not int or receipt["sample_rate_hz"] != 48000
            or type(receipt.get("frames")) is not int or not 1 <= receipt["frames"] <= 480000
            or type(receipt.get("structural_mode_count")) is not int or receipt["structural_mode_count"] < 0):
        raise ValueError("invalid percussion WAV frame, rate or structural mode count")
    band = receipt.get("fitted_acoustic_band_hz")
    if (not isinstance(band, list) or len(band) != 2
            or any(type(hz) not in (int, float) or not math.isfinite(hz) for hz in band)
            or not 0 < band[0] < band[1] < receipt["sample_rate_hz"] / 2):
        raise ValueError("invalid fitted acoustic band")
    return receipt
