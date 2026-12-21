"""Log-frequency spectra for Instrument Lab recordings and comparisons."""
import math

import numpy as np

F_LO, F_HI, ROWS = 25.0, 16000.0, 300


def spectrogram(x: np.ndarray, sr: int, cols: int) -> np.ndarray:
    """Calibrated pressure levels in dB re 1 Pa for the main asset generator."""
    return log_spectrum_db(x, sr, cols, F_LO, min(F_HI, sr / 2 * 0.98), ROWS, pressure=True)


def log_spectrum_db(x, sr, cols, low_hz, high_hz, rows, *, pressure=False):
    """Sample the whole timeline, retaining raw FFT magnitudes for relative comparisons."""
    n = 4096 if sr >= 44100 else 2048
    win = np.hanning(n)
    pad = np.concatenate([np.zeros(n // 2), x, np.zeros(n // 2)])
    # Padding centres the first window at t=0. The last belongs at the last
    # sample, even for clips shorter than one window.
    centres = np.rint(np.linspace(0, max(0, len(x) - 1), cols)).astype(np.int64)
    frames = np.lib.stride_tricks.sliding_window_view(pad, n)[centres] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))
    if pressure:
        mag = mag * 2 / win.sum()
    f = np.fft.rfftfreq(n, 1 / sr)
    edges = np.geomspace(low_hz, high_hz, rows + 1)
    out = np.empty((rows, cols))
    for r, (lo, hi) in enumerate(zip(edges, edges[1:])):
        sel = (f >= lo) & (f < hi)
        if sel.any():
            out[r] = mag[:, sel].max(axis=1)
        else:
            centre = math.sqrt(lo * hi)
            out[r] = [np.interp(centre, f, m) for m in mag]
    return 20 * np.log10(out + 1e-12)
