"""Unweighted level variation on the same playback clock for notes and bow gestures."""
import math

BLOCK = 48000 // 20
END_FRAME = 16 * BLOCK
_HANN = tuple(0.5 - 0.5 * math.cos(2 * math.pi * i / (BLOCK - 1)) for i in range(BLOCK))


def level_sd_db(samples):
    """Residual standard deviation in dB, 300–800 ms of a mono 48 kHz clip."""
    if len(samples) < END_FRAME:
        return None
    levels = []
    for start in range(6 * BLOCK, END_FRAME, BLOCK):
        # The common window normalization cancels when we remove the intercept.
        power = sum((float(x) * w) ** 2 for x, w in zip(samples[start:start + BLOCK], _HANN))
        if not math.isfinite(power) or power <= 0:
            return None
        levels.append(10 * math.log10(power))
    # Centre time so that the fitted intercept is the mean level.
    mean = sum(levels) / len(levels)
    times = [i - (len(levels) - 1) / 2 for i in range(len(levels))]
    slope = sum(t * (y - mean) for t, y in zip(times, levels)) / sum(t * t for t in times)
    variance = sum((y - mean - slope * t) ** 2 for t, y in zip(times, levels)) / len(levels)
    return round(math.sqrt(variance), 3)
