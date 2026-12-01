"""Radiation inputs for the estimated public percussion kit.

Fit settings from the specimen-specific cards used for FrankenSim issues #10,
#12 and #13. The downstream source is music_theory_data_tool at a4aefcb7,
skills/synth-audition/assets/frankensim-kit/{kick,snare,tom,tom14,floor,hat,crash}-rad.fra.
These are inputs to the renderer's native wavelength, work and holdout checks.
The audio acceptance ranges are derived independently from recordings.
"""
from pathlib import Path

# Upper endpoints of the native collocation fits, in Hz.
DRUM_BANDS = {
    "kick": 350, "snare": 1000, "snare-off": 1000, "tom-10": 700,
    "tom-12": 700, "tom-14": 550, "floor-16": 400,
}
CYMBAL_BANDS = {
    "hihat-closed": 650, "hihat-open": 650, "hihat-pedal": 650, "crash": 600,
    # The downstream kit has no ride. Reuse the crash fit settings on the
    # 20-inch estimated shell with its finite receiver. The fit must be audited.
    "ride": 600,
}


def public_radiation_card(piece: str, inputs: Path) -> Path:
    if piece in DRUM_BANDS:
        upper, image, intervals, order = DRUM_BANDS[piece], "collocation", 20, 8
    else:
        upper, image, intervals, order = CYMBAL_BANDS[piece], "reciprocal", 24, 12
    path = inputs / f"{piece}.fra"
    path.write_text(
        "frankensim-radiation-preparation-v1\n"
        f"image,{image}\nband_hz,40,{upper}\ntraining_intervals,{intervals}\nmax_order,{order}\n"
        "subdivisions,0\nmax_panels,4096\nmax_dense_work,100000000000000\n"
    )
    return path.resolve()
