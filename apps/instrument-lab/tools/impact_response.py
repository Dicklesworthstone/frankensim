"""Offline, linear response of an impact-tested mechanical assembly.

Examples include machine foundations, vehicle panels and equipment bays.
A hammer measures force in N and a sensor measures acceleration in m/s².
The resulting transfer only responds to the forces from a new simulation.
Its bandwidth, noise and mounting conditions belong to the measured object.
"""
import numpy as np


def impact_window(data, *, baseline, threshold, guard, before, length):
    """Remove sensor offsets, isolate the applied force and retain the response.

    Columns are force and acceleration. Threshold is in N, windows in samples.
    A window that runs off the measurement cannot establish a response.
    """
    data = np.array(data, dtype=float, copy=True)
    if not (data.ndim == 2 and data.shape[1] == 2 and 0 < baseline < len(data)
            and 0 <= guard <= before < length and np.isfinite(data).all()
            and np.isfinite(threshold) and threshold > 0):
        raise ValueError("Invalid impact record or window")
    data -= data[:baseline].mean(axis=0)
    contact = np.flatnonzero(abs(data[:, 0]) > threshold)
    if not len(contact):
        raise ValueError("No measured contact")
    start, end = contact[[0, -1]]
    first = start-before
    if baseline > start-guard or first < 0 or first+length > len(data) or end >= first+length:
        raise ValueError("Incomplete force or response window")
    data[:start-guard, 0] = data[end+1:, 0] = 0
    return data[first:first+length].T


def accelerance(hits, measured_hz, output_hz, *, band_hz, stop_hz, min_coherence,
                lead, tail, length):
    """H1 accelerance in (m/s²)/N and its analysis delay in output samples.

    Use one-second FFTs so corresponding bins are the same physical frequency
    before and after resampling. The sensor's usable band rises from DC to the
    lower edge and falls from the upper edge to the stop frequency. Reject
    incoherent measurements before deconvolution. The finite window includes
    the pre-response of the bandwidth limit. Its DC acceleration is zero.
    """
    lo, hi = band_hz
    if not (hits.ndim == 3 and hits.shape[0] and hits.shape[1] == 2
            and 0 < hits.shape[2] <= measured_hz and np.isfinite(hits).all()
            and 0 < lo < hi < stop_hz <= output_hz//2 and output_hz <= measured_hz
            and output_hz%2 == 0 and 0 < min_coherence <= 1
            and lead > 0 and tail > 0 and lead+tail < length <= output_hz):
        raise ValueError("Invalid impact shape, clock, window or sensor bandwidth")
    force, accel = np.fft.rfft(hits, n=measured_hz).transpose(1, 0, 2)
    cross = (force.conj() * accel).sum(axis=0)
    power = (abs(force)**2).sum(axis=0)
    product = power * (abs(accel)**2).sum(axis=0)
    coherence = np.divide(abs(cross)**2, product, out=np.zeros_like(power), where=product>0)
    if np.median(coherence[lo:hi+1]) < min_coherence or np.any(power[lo:hi+1] == 0):
        raise ValueError("Inconsistent impact responses")
    f = np.arange(output_hz//2 + 1)
    band = np.sin(np.pi/2 * np.minimum(f/lo, 1))**2
    band *= np.cos(np.pi/2 * np.clip((f-hi)/(stop_hz-hi), 0, 1))**2
    estimate = np.divide(band * cross[f], power[f], out=np.zeros_like(cross[f]), where=power[f]>0)
    kernel = np.fft.irfft(estimate)
    kernel = np.roll(kernel, lead)[:length]
    kernel[:lead] *= np.hanning(2*lead)[:lead]
    kernel[-tail:] *= np.hanning(2*tail)[tail:]
    taper = np.hanning(len(kernel))
    kernel -= kernel.sum() * taper / taper.sum()
    if not np.isfinite(kernel).all():
        raise ValueError("Invalid accelerance")
    return kernel, lead


def observe(force, response, lead, field):
    """Pressure in Pa for a force in N and a field kernel in Pa per m/s².

    Remove the analysis delay, retaining the physical flight time to the
    receiver. Pad through the complete mechanical and acoustic decay to
    avoid circular wrap, then return the pressure over the input interval.
    """
    if not (0 <= lead < len(response) and len(force) and len(field)):
        raise ValueError("Missing response or invalid measurement delay")
    n = 1 << (len(force) + len(response) + len(field) - 3).bit_length()
    spectrum = np.fft.rfft(force, n) * np.fft.rfft(response, n) * np.fft.rfft(field, n)
    pressure = np.fft.irfft(spectrum, n)[lead:lead+len(force)]
    if not np.isfinite(pressure).all():
        raise ValueError("Invalid receiver output")
    return pressure
