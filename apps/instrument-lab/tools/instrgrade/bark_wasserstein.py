"""Exact O(B) 1D Bark-warped Wasserstein-1 perceptual-physics evaluator.

Mirrors `crates/fs-psycho/src/bark_wasserstein.rs` on the exact Zwicker Table 6.1
24 integer critical bands (`0..24` Bark, `0..15500` Hz):

    W_1(mu, nu) = sum_{b=0}^{B-2} |F_mu(b) - F_nu(b)| * (z_{b+1} - z_b)

Normalized W_1 isolates frequency-dependent spectral-envelope and differential
modal-decay tilt across critical bands while remaining invariant to benign
sub-millisecond phase offsets. Uniform overall gain and absolute decay rate are
captured by pairing W_1 with ISO 532-1 stationary loudness (from `fs-psycho`),
modal decay times T60(f), and inharmonicity coefficient B.

THESE METRICS ARE NEVER A SUBSTITUTE FOR HUMAN LISTENING.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Zwicker Table 6.1 integer critical-band edges [Hz], matching
# crates/fs-psycho/src/dw_tables.rs::BARK_FREQS at even indices 2*b.
BARK_24_EDGES_HZ: tuple[float, ...] = (
    0.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0,
    1270.0, 1480.0, 1720.0, 2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0,
    5300.0, 6400.0, 7700.0, 9500.0, 12000.0, 15500.0,
)
BARK_24_CENTERS: tuple[float, ...] = tuple(b + 0.5 for b in range(24))


@dataclass(frozen=True)
class BarkWassersteinReport:
    """Exact O(B) 1D Bark Wasserstein-1 distance report."""

    w1_bark: float
    signed_centroid_shift_bark: float
    per_band_cdf_diff: tuple[float, ...]
    peak_cdf_interval: int
    band_count: int


def bark_wasserstein_1d_ordered(
    z_bark: Sequence[float],
    cand_weights: Sequence[float],
    ref_weights: Sequence[float],
) -> BarkWassersteinReport:
    """Exact O(B) 1D Wasserstein-1 distance on a strictly increasing Bark grid."""
    z = np.asarray(z_bark, dtype=np.float64)
    a = np.asarray(cand_weights, dtype=np.float64)
    b = np.asarray(ref_weights, dtype=np.float64)
    if z.ndim != 1 or a.ndim != 1 or b.ndim != 1 or len(z) == 0 or len(a) != len(z) or len(b) != len(z):
        raise ValueError("z_bark, cand_weights, and ref_weights must be 1D, non-empty, equal length")
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("non-finite values in Bark Wasserstein inputs")
    if len(z) > 1 and np.any(np.diff(z) <= 0.0):
        raise ValueError("z_bark must be strictly increasing")
    if np.any(a < 0.0) or np.any(b < 0.0):
        raise ValueError("Bark band weights must be non-negative")
    sa = float(np.sum(a))
    sb = float(np.sum(b))
    if not (sa > 0.0 and sb > 0.0):
        raise ValueError("Bark distributions must have strictly positive total energy")
    if len(z) == 1:
        return BarkWassersteinReport(0.0, 0.0, (), 0, 1)

    mu = a / sa
    nu = b / sb
    cdf_diff = np.cumsum(mu[:-1]) - np.cumsum(nu[:-1])
    dz = np.diff(z)
    contribs = np.abs(cdf_diff) * dz
    w1 = float(np.sum(contribs))
    signed_shift = float(np.sum((-cdf_diff) * dz))
    peak_idx = int(np.argmax(contribs))
    return BarkWassersteinReport(
        w1_bark=w1,
        signed_centroid_shift_bark=signed_shift,
        per_band_cdf_diff=tuple(float(v) for v in cdf_diff),
        peak_cdf_interval=peak_idx,
        band_count=len(z),
    )


def bark24_wasserstein_1d(
    cand_band_energy: Sequence[float],
    ref_band_energy: Sequence[float],
) -> BarkWassersteinReport:
    """Exact O(24) 1D Wasserstein-1 distance on Zwicker's 24 critical bands."""
    if len(cand_band_energy) != 24 or len(ref_band_energy) != 24:
        raise ValueError("expected 24 Zwicker critical bands")
    return bark_wasserstein_1d_ordered(BARK_24_CENTERS, cand_band_energy, ref_band_energy)


def project_power_spectrum_to_bark24(freqs_hz: Sequence[float], power: Sequence[float]) -> np.ndarray:
    """Project a one-sided power spectrum onto Zwicker's 24 critical bands."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    p = np.asarray(power, dtype=np.float64)
    if f.ndim != 1 or p.ndim != 1 or len(f) == 0 or len(f) != len(p):
        raise ValueError("freqs_hz and power must be 1D, non-empty, equal length")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(p))):
        raise ValueError("non-finite values in power spectrum")
    if np.any(f < 0.0) or np.any(p < 0.0):
        raise ValueError("frequencies and power must be non-negative")

    edges = np.asarray(BARK_24_EDGES_HZ, dtype=np.float64)
    in_range = (f <= edges[-1]) & (p > 0.0)
    f_in = f[in_range]
    p_in = p[in_range]
    bands = np.zeros(24, dtype=np.float64)
    if len(f_in) > 0:
        idx = np.searchsorted(edges, f_in, side="right") - 1
        idx = np.clip(idx, 0, 23)
        np.add.at(bands, idx, p_in)
    if float(np.sum(bands)) <= 0.0:
        raise ValueError("zero spectral energy inside 0..15.5 kHz Bark range")
    return bands


def pcm_to_bark24_power(pcm: Sequence[float], sample_rate_hz: float) -> np.ndarray:
    """Compute Hann-windowed one-sided power spectrum projected onto 24 Bark bands."""
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be finite and positive")
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("PCM record requires at least 2 mono samples")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite PCM sample")
    n = len(x)
    win = np.hanning(n)
    w_sq_sum = float(np.sum(win * win))
    if w_sq_sum <= 0.0:
        raise ValueError("zero window energy")
    spec = np.fft.rfft(x * win)
    power = (spec.real * spec.real + spec.imag * spec.imag) / (w_sq_sum * n)
    if n % 2 == 0:
        power[1:-1] *= 2.0
    else:
        power[1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
    return project_power_spectrum_to_bark24(freqs, power)


class BarkWassersteinEvaluator:
    """Combined perceptual-physics acoustic evaluator pairing O(B) Bark W_1 with
    optional loudness (sones), modal decay T60(f), and inharmonicity B checks."""

    def __init__(self, sample_rate_hz: float = 48_000.0) -> None:
        if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be finite and positive")
        self.sample_rate_hz = float(sample_rate_hz)

    def compare_pcm(
        self,
        cand_pcm: Sequence[float],
        ref_pcm: Sequence[float],
        *,
        cand_loudness_sone: float | None = None,
        ref_loudness_sone: float | None = None,
        cand_t60_s: Sequence[float] | None = None,
        ref_t60_s: Sequence[float] | None = None,
        cand_inharmonicity_b: float | None = None,
        ref_inharmonicity_b: float | None = None,
    ) -> dict[str, object]:
        cand_bands = pcm_to_bark24_power(cand_pcm, self.sample_rate_hz)
        ref_bands = pcm_to_bark24_power(ref_pcm, self.sample_rate_hz)
        w1 = bark24_wasserstein_1d(cand_bands, ref_bands)

        out: dict[str, object] = {
            "w1_bark": w1.w1_bark,
            "signed_centroid_shift_bark": w1.signed_centroid_shift_bark,
            "peak_cdf_interval": w1.peak_cdf_interval,
            "band_count": w1.band_count,
        }
        if cand_loudness_sone is not None and ref_loudness_sone is not None:
            out["loudness_cand_sone"] = float(cand_loudness_sone)
            out["loudness_ref_sone"] = float(ref_loudness_sone)
            out["loudness_diff_sone"] = float(cand_loudness_sone - ref_loudness_sone)
            if ref_loudness_sone > 0.0:
                out["loudness_ratio"] = float(cand_loudness_sone / ref_loudness_sone)
        if cand_t60_s is not None and ref_t60_s is not None:
            tc = np.asarray(cand_t60_s, dtype=np.float64)
            tr = np.asarray(ref_t60_s, dtype=np.float64)
            if len(tc) == 0 or len(tc) != len(tr) or np.any(tc <= 0.0) or np.any(tr <= 0.0):
                raise ValueError("T60 arrays must be non-empty, equal length, and strictly positive")
            out["t60_errors_s"] = [float(v) for v in (tc - tr)]
            out["max_t60_rel_error"] = float(np.max(np.abs(tc - tr) / tr))
        if cand_inharmonicity_b is not None and ref_inharmonicity_b is not None:
            out["inharmonicity_b_rel_error"] = float(
                abs(cand_inharmonicity_b - ref_inharmonicity_b) / max(abs(ref_inharmonicity_b), 1.0e-12)
            )
        return out
