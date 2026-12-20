"""Measure piano radiation in aligned native-rate mono/stereo recordings (issue #15).

From apps/instrument-lab
  uv run --with numpy --with pillow python tools/piano_radiation.py hero.wav
  uv run --with numpy --with pillow python tools/piano_radiation.py a3-mf.wav \
    --case A3-mf-held-pedal-up --reference take1.wav --reference take2.wav --check-range

Use independent takes of the same note, strike dynamic, hold time and receiver
setup. --check-range gates on the extrema of the supplied takes for this case.
One recording is useful for diagnostics only. Exit 1 for an out-of-range or
unmeasurable required result, 2 for invalid inputs. All inputs must cover the
requested interval. Prefer manual acoustic onsets for recorded reference work.
--onsets-ms lists the candidate first, then each reference. Use --duration 8.28
and an explicit segment start for the groove ratios. Centroid and decay
descriptors are meaningful only for isolated strikes. Rates must be at least
24 kHz. Comparisons use the lowest input Nyquist frequency.
"""

from pressure_analysis import (
    OCTAVES, SR, compare, describe, detect_onset, measure, octave_slopes, report_cli, spectrum,
)

__all__ = [
    "OCTAVES", "SR", "compare", "describe", "detect_onset", "main", "measure", "octave_slopes", "spectrum",
]


def main():
    return report_cli(__doc__, "piano-radiation-v2", "note, dynamic, hold and receiver setup for a matched comparison")


if __name__ == "__main__":
    raise SystemExit(main())
