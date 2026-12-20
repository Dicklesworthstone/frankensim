"""Offline compact sources, specular enclosures and tube wall probes in SI units."""
import math

import numpy as np
from scipy.signal import oaconvolve, resample_poly

from room_boundary import air_propagation, cavity_paths, image_sites, paths


def ideal_gas(pressure_pa, kelvin, specific_r, gamma):
    """Density and isentropic wave speed of a calorically perfect gas."""
    if not (gamma > 1 and all(math.isfinite(v) and v > 0
                              for v in (pressure_pa, kelvin, specific_r, gamma))):
        raise ValueError("Invalid ideal gas state")
    return pressure_pa / (specific_r * kelvin), math.sqrt(gamma * specific_r * kelvin)


def image_rays(size, source, receiver, walls, order, look=None, origin=0):
    """Unfold a rectangular enclosure around an arbitrary source and capsule.

    Positions are relative to origin. The optional unit look vector makes
    the capsule cardioid. Each crossing mirrors its axis as well as its site.
    """
    cells, image = image_sites(size, receiver, order, origin=origin)
    delta = image - source
    distance = np.linalg.norm(delta, axis=1)
    if not (np.all(distance > 0) and np.all(np.isfinite(distance))):
        raise ValueError("Coincident source and receiver or invalid length")
    gain = paths(cells, delta, walls)
    polar = 1.
    if look is not None:
        if not math.isclose(np.linalg.norm(look), 1., abs_tol=1e-12):
            raise ValueError("Expected a unit receiver direction")
        axes = np.where(cells % 2, -np.asarray(look), look)
        polar = .5 * (1 - (delta * axes).sum(axis=1) / distance)
    return distance, gain, polar, (cells == 0).all(axis=1)


def volume_response(distance, gain, polar, density, speed, rate):
    """Impulse for dQ/dt. Group only excess atmospheric loss and dispersion
    within one metre, retaining every fractional delay at its original range.
    """
    gain = gain * density / (4 * np.pi * distance) * polar
    delay = distance * rate / speed
    i = delay.astype(int)
    air = air_propagation(rate, 512, .50)
    result = np.zeros(i.max() + 514)
    bands = np.rint(distance / 2).astype(int)
    for band in np.unique(bands):
        selected = bands == band
        at = i[selected]
        start = at.min()
        train = np.zeros(at.max() - start + 2)
        frac = delay[selected] - at
        np.add.at(train, at - start, gain[selected] * (1 - frac))
        np.add.at(train, at - start + 1, gain[selected] * frac)
        impulse = np.fft.irfft(np.exp(-air * distance[selected].mean()))
        result[start:start + len(train) + 511] += np.convolve(train, impulse)
    return result


def pressure_response(distance, gain, polar, direct_paths, speed, rate):
    """Direct and total responses for compact pressure referenced to 1 m.

    This version bins atmospheric relaxation by the nearest metre, keeping
    the actual geometric delay and spherical spreading for every path.
    """
    gain = gain / distance * polar
    t = distance * rate / speed
    pole = air_propagation(rate, 64, .5)
    lengths = np.rint(distance).astype(int)
    taps = np.fft.irfft(np.exp(-np.arange(lengths.max() + 1)[:, None] * pole))
    lag = t.astype(int)
    frac = t - lag
    direct = np.zeros(lag.max() + 66)
    reflected = np.zeros_like(direct)
    for dest, mask in [(direct, direct_paths), (reflected, ~direct_paths)]:
        for k in range(64):
            u = lag[mask] + k
            v = gain[mask] * taps[lengths[mask], k]
            np.add.at(dest, u, v * (1 - frac[mask]))
            np.add.at(dest, u + 1, v * frac[mask])
    return direct[:lag[direct_paths].max() + 66], direct + reflected


def volume_paths(cells, delta, walls, air, density, speed, rate, *, aperture_delay):
    """Pressure [Pa] per compact-source volume acceleration [m³/s²].

    Unlike the binned free-field approximation, retain each ray's full
    frequency-dependent wall and air response. A backward difference
    accounts for half a sample of a receiver's aperture delay. For example
    these sources can be valve vents, pump discharges or cooling ports.
    """
    distance = np.linalg.norm(delta, axis=1)
    if not len(distance):
        return np.zeros(1)
    if (not np.all(np.isfinite(distance) & (distance > 0))
            or not min(density, speed, rate) > 0 or len(air) < 2):
        raise ValueError("Invalid medium, clock or propagation distance")
    size = 2*(len(air)-1)
    time = distance*rate/speed + aperture_delay - .5
    if not np.all(time >= 0):
        raise ValueError("Aperture or propagation delay needs a finer step")
    kernel = np.zeros(int(time.max())+size+2)
    for i in range(0, len(time), 512):
        b = slice(i, i+512)
        impulses = cavity_paths(cells[b], delta[b], walls, air)
        integer = time[b].astype(int)
        indices = integer[:, None]+np.arange(size)
        pressure = impulses*(density/(4*np.pi*distance[b, None]))
        fraction = (time[b]-integer)[:, None]
        for off, weight in enumerate((1-fraction, fraction)):
            kernel += np.bincount((indices+off).ravel(), (pressure*weight).ravel(),
                                  minlength=len(kernel))
    return kernel


def receive_flows(sources, rate, frames, *, direct=None):
    """Sum volume flux paths at a probe, retaining any resolved direct pressure."""
    pressure = np.zeros(frames) if direct is None else np.array(direct, dtype=float, copy=True)
    if pressure.shape != (frames,):
        raise ValueError("Inconsistent pressure clock")
    for flux, response in sources:
        if len(flux) != frames:
            raise ValueError("Inconsistent source duration")
        derivative = np.diff(flux.astype(float), prepend=0.) * rate
        pressure += oaconvolve(derivative, response)[:frames]
    return pressure


def receive_pressures(sources, receivers, frames, *, direct=None):
    """Coherently sum compact pressures at fixed receivers.

    Each (site, signal) supplies pressure at 1 m. Each receiver maps a site
    to its direct and total impulse responses. Requesting a direct trace
    prepends one row for that receiver, in the same clock and units.
    """
    extra = int(direct is not None)
    if direct is not None and not 0 <= direct < len(receivers):
        raise ValueError("Unknown direct receiver")
    out = np.zeros((len(receivers) + extra, frames), dtype=np.float32)
    for site, pressure in sources:
        if len(pressure) != frames:
            raise ValueError("Inconsistent pressure duration")
        for j, response in enumerate(receivers):
            free, total = response(site)
            if j == direct:
                arrivals = np.flatnonzero(free[:frames])
                if arrivals.size:
                    offset = arrivals[0]
                    out[0, offset:] += np.convolve(
                        pressure, free[offset:].astype("f"))[:frames-offset]
            if np.any(total[:frames]):
                out[j+extra] += oaconvolve(pressure, total.astype("f"))[:frames]
    return out


def compact_pressures(flows, density, rate, substeps):
    """Pressure at 1 m. Differentiate on the flow clock before decimation."""
    factor = density * rate * substeps / (4 * math.pi)
    for flux in flows:
        yield resample_poly(np.gradient(flux) * factor, 1, substeps)


def span_rms(width, slit, reach):
    """RMS of the average of a field with lateral covariance sech²(s / b).

    Integrate 2 (width - s) sech²(s / b) / width² across the slot.
    The width b uses the same linear spread as the convected sheet.
    """
    u = width / (.45 * slit + .08748866 * reach)
    if u < 1e-4:
        return 1 - u*u/12
    return math.sqrt(2 * (u + math.log1p(math.exp(-2*u)) - math.log(2))) / u


def supported_tube(sheet, length, radius, gauge, peak):
    """Thin ring hoop stress and axial self-weight at a supported base."""
    return dict(peakM=peak, hoopPa=sheet["young"] * peak / radius,
                basePa=sheet["density"] * 9.80665 * length,
                kg=sheet["density"] * math.pi * ((radius + gauge)**2 - radius**2) * length)


def peak_sheet_stress(tube_motion, plate_motion, sheet, bore, plate_radii):
    """Peak sampled thin-ring hoop and clamped circular-plate edge stresses."""
    hoop = np.abs(tube_motion).max(axis=0) * sheet["young"] / bore
    flex = np.abs(plate_motion).max(axis=0) * 12 * sheet["young"] * sheet["gauge"] / (
        (1 - sheet["poisson"]**2) * np.square(plate_radii))
    return float(max(hoop.max(), flex.max()))
