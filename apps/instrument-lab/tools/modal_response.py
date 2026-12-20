"""Retarded probes of a mass-normalized vibrating system, offline only.

Columns after angular frequency and damping rate are signed force ports.
The same recurrence reconstructs strain-gauge velocities on machinery,
radiated pressure from pump housings and the decay of vibrating panels.
All inputs and physical outputs use SI units. No excitation lives here.
"""
from dataclasses import dataclass

import numpy as np
from scipy import fft, signal
from scipy.signal import resample_poly

from enclosed_fluid import AIR
from radiating_surface import delays
from room_boundary import paths, pressure_trains, receive_pressure, receiver_images


def kernels(body, observation, acceleration=True, *, rate=48000):
    """Impulse response of each port to an arbitrary modal observation.

    Propagation commutes with each linear modal equation. Delay its unit
    impulse before integrating to avoid a full time-by-mode array.
    """
    if (body.ndim != 2 or not len(body) or body.shape[1] < 3 or not rate > 0
            or not np.isfinite(body).all() or not np.all(body[:, :2] > 0)
            or not np.all(body[:, 0] < np.pi*rate)
            or observation.ndim != 2 or observation.shape[1] != len(body)):
        raise ValueError("Invalid modal basis or unresolved sample clock")
    omega, loss = body[:, :2].T
    w = omega/rate
    alpha = np.sin(w)*loss/(2*omega)
    b = alpha/(loss*(1+alpha))
    a1, a2 = -2*np.cos(w)/(1+alpha), (1-alpha)/(1+alpha)
    # Each pole envelope falls to 1e-9. Bound memory even if a future
    # reduction contains very weakly damped or overdamped modes.
    if np.any((a2 <= 0) | (a2 >= 1) | (a1*a1 >= 4*a2)):
        raise ValueError("Expected underdamped shell modes")
    count = np.ceil(2*np.log(1e-9)/np.log(a2)).astype(int)+len(observation)+3
    if count.max() > 180*rate or count.max()*(body.shape[1]-2) > 2**28:
        raise ValueError("Receiver impulse exceeds duration or storage budget")
    result = np.zeros((body.shape[1]-2, count.max()))
    for i, n in enumerate(count):
        src = np.zeros(n)
        src[:len(observation)] = observation[:, i]
        velocity = signal.lfilter([b[i], 0., -b[i]], [1., a1[i], a2[i]], src)
        value = rate*np.diff(velocity, prepend=0.) if acceleration else velocity
        result[:, :n] += body[i, 2:, None]*value
    return result


def response(forces, kernel):
    """Apply one signed transfer per collocated force component."""
    return receive_pressure(forces.T, kernel)


def propagation(model, point, far=False, *, rate=48000, fluid=AIR):
    """Retarded surface and aperture terms, one column per shell mode."""
    _, xyz, flux, _, *surface = model
    # A distant ray is referenced to a one-metre plane perpendicular
    # to the direction. The image carries its own 1/R factor.
    distance = 1-xyz @ point if far else np.linalg.norm(xyz-point, axis=1)
    radius = np.ones(len(xyz)) if far else distance
    # The adjacent velocity difference observes acceleration half a sample
    # behind the clock, so subtract that half-step from the travel time.
    if not np.all(np.isfinite(distance) & (distance > .5*fluid.speed/rate)):
        raise ValueError("Receiver closer than the derivative half-step")
    samples = distance*rate/fluid.speed-.5
    gain = fluid.density/(4*np.pi*radius)
    h = delays(samples, gain, flux)
    if surface:
        direction = point if far else (point-xyz)/distance[:, None]
        combined = surface[0].impulse(samples, gain, direction, 0. if far else 1/distance,
                                      flux, delays, rate)
        combined[:len(h)] += h
        h = combined
    return h


def receiver(model, point, far=False, *, rate=48000, fluid=AIR):
    field = propagation(model, point, far, rate=rate, fluid=fluid)
    return kernels(model[0], field, rate=rate)


def microphone(model, forces, angle):
    return response(forces, receiver(model, [np.sin(angle), -np.cos(angle), 0.]))


def cardioid(cells, delta, axis):
    """Unit on axis. Undo the mirror reflections at the receiving end."""
    incoming = delta*np.where(cells % 2 == 0, 1., -1.)
    norm = np.linalg.norm(axis)*np.linalg.norm(delta, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Invalid capsule axis or receiver distance")
    cosine = (incoming @ axis)/norm
    return .5*(1+np.clip(cosine, -1., 1.))


def crossed_pair(source, axis, distance, *, spacing, opening):
    """Positions and arrival axes for spaced, outward-facing cardioids.

    The opening is the included angle in radians. The source and stand
    share a z-up coordinate system. Spacing and distance are in metres.
    """
    axis = np.array(axis, dtype=float)
    if not (np.isfinite(axis).all() and np.linalg.norm(axis[:2]) > 0 and distance > 0
            and spacing >= 0 and 0 <= opening <= np.pi):
        raise ValueError("Expected an inclined horizontal pair and a positive range")
    axis /= np.linalg.norm(axis)
    right = np.cross([0., 0., 1.], axis)
    right /= np.linalg.norm(right)
    centre = np.array(source)+distance*axis
    angle = opening/2
    return [(centre+side*(spacing/2)*right, np.cos(angle)*axis-side*np.sin(angle)*right)
            for side in (-1, 1)]


def cube_directions(n):
    """Unit directions through the boundary points of an integer cube."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("Expected positive angular subdivision")
    axis = np.arange(-n, n+1)
    rays = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    rays = rays[np.max(abs(rays), axis=1) == n]
    return rays/np.linalg.norm(rays, axis=1)[:, None]


def project_paths(body, terms, rate, *, tile=16):
    """Add delayed fields before integrating even very long lived modes."""
    terms = list(terms)
    length = max(len(h)+len(t)-1 for h, t in terms)
    n = fft.next_fast_len(length, real=True)
    projected = np.zeros((length, len(body)))
    spectra = [(h, fft.rfft(t, n)) for h, t in terms]
    for first in range(0, len(body), tile):
        cols = slice(first, first+tile)
        spectrum = sum(fft.rfft(h[:, cols].T, n)*w for h, w in spectra)
        projected[:, cols] = fft.irfft(spectrum, n)[:, :length].T
    return kernels(body, projected, rate=rate)


def room_response(model, size, source, mic, order, frame, walls, rate, *,
                  air=None, axis=None, rays=None, exact_order=1, fluid=AIR):
    """Transfer from mechanical ports to a fixed room pressure capsule.

    Resolve early images on the actual surface. For distant images only
    the departure direction is grouped. Each retains its own propagation
    delay, spreading, incidence, wall history and gas absorption.
    """
    cells, delta = receiver_images(size, source, mic, order)
    points = delta @ frame
    pickup = cardioid(cells, delta, axis) if axis is not None else None
    if air is None:
        amplitude = paths(cells, delta, walls)
        if pickup is not None:
            amplitude *= pickup
        observation = np.zeros((1, len(model[0])))
        for point, gain in zip(points, amplitude, strict=True):
            p = propagation(model, point, rate=rate, fluid=fluid)
            if len(observation) < len(p):
                observation = np.pad(observation, ((0, len(p)-len(observation)), (0, 0)))
            observation[:len(p)] += gain*p
        return kernels(model[0], observation, rate=rate)

    near = np.abs(cells).sum(axis=1) <= exact_order
    if rays is None:
        near[:] = True
        rays = np.empty((0, 3))
        bins = np.empty(len(cells), dtype=int)
    else:
        bins = np.argmax(points @ rays.T, axis=1)
    bins[near] = len(rays)+np.arange(near.sum())
    terms = []
    for i, point in enumerate(np.vstack((rays, points[near]))):
        ids = np.flatnonzero(bins == i)
        if not len(ids):
            continue
        far = i < len(rays)
        kernel = propagation(model, point, far=far, rate=rate, fluid=fluid)
        train, = pressure_trains(cells[ids], delta[ids], np.zeros(len(ids), dtype=int),
                                 1, walls, air, rate, fluid.speed, block=512,
                                 radius=1. if far else None,
                                 pickup=None if pickup is None else pickup[ids])
        # The last guard tap used by the two-phase scatter is always zero.
        terms.append((kernel, train[:-1]))
    return project_paths(model[0], terms, rate)


def resample_kernels(kernels, up, down):
    """Map a sampled unit impulse to a different clock at unit static gain."""
    channels = [resample_poly(h, up, down, axis=1)*(down/up) for h in kernels]
    length = max(h.shape[1] for h in channels)
    return np.stack([np.pad(h, ((0, 0), (0, length-h.shape[1]))) for h in channels], axis=1)


@dataclass(frozen=True)
class ReceiverPlan:
    """Shared observation clock and conversion from Pa to recorder units."""
    block: int
    full_scale: float

    def __call__(self, count, kernels):
        return PressureBank(count, kernels, self)


class PressureBank:
    """Causal overlap-add over an arbitrary number of signed force ports."""
    def __init__(self, count, kernels, plan):
        self.block, self.full_scale = plan.block, plan.full_scale
        if (self.block <= 0 or not np.isfinite(self.full_scale) or self.full_scale <= 0
                or not len(kernels) or any(h.ndim != 2 or h.shape[1] == 0
                                          or len(h) != len(kernels[0]) for h in kernels)):
            raise ValueError("Expected compatible recorder and transfer dimensions")
        self.ports = len(kernels[0])
        self.tail = max(h.shape[1] for h in kernels)-1
        self.n = fft.next_fast_len(self.block+self.tail, real=True)
        self.responses = [fft.rfft(h, self.n) for h in kernels]
        self.pending = np.zeros((len(kernels), self.tail))
        self.channels = np.empty((len(kernels), count), dtype="<f4")
        self.cursor = 0

    def observe(self, force):
        size = len(force)
        if (force.shape != (size, self.ports) or not 0 < size <= self.block
                or self.cursor + size > self.channels.shape[1]):
            raise ValueError("Invalid force block shape or duration")
        drive = fft.rfft(force.T, self.n)
        for i, response in enumerate(self.responses):
            p = fft.irfft(np.sum(drive*response, axis=0), self.n)
            p[:self.tail] += self.pending[i]
            self.pending[i] = p[size:size+self.tail]
            self.channels[i, self.cursor:self.cursor+size] = p[:size]/self.full_scale
        self.cursor += size

    def finish(self):
        if self.cursor != self.channels.shape[1] or not np.isfinite(self.channels).all():
            raise ValueError("Incomplete or invalid microphone pressure")
        return self.channels


def record_loads(blocks, count, green, rate, block_size):
    """Pressure in Pa and work in J from (force, velocity) blocks.

    Partition long-lived modes by time block. Each port's transform
    drives all partitions before a single inverse transform per block.
    """
    if min(count, rate, block_size) <= 0 or green.ndim != 2 or min(green.shape) <= 0:
        raise ValueError("Invalid measurement clock or transfer shape")
    long = green.shape[1] > 2*block_size
    if long:
        parts = (min(count, green.shape[1])+block_size-1)//block_size
        kernels = np.empty((len(green), parts, block_size+1), np.complex128)
        for i, h in enumerate(green):
            for k in range(parts):
                kernels[i, k] = fft.rfft(h[k*block_size:(k+1)*block_size], 2*block_size)
        del green
        pending = np.zeros((parts, block_size+1), np.complex128)
        scratch = np.empty(block_size+1, np.complex128)
        pressure = np.zeros(count+2*block_size)
    else:
        pressure = np.zeros(count+green.shape[1]-1)
    work = 0.
    start = 0
    for forces, velocity in blocks:
        j = start
        start += len(forces)
        if (len(forces) != min(count-j, block_size) or forces.shape != velocity.shape
                or not len(forces)):
            raise ValueError("Incomplete load or mismatched velocity block")
        work += np.sum(forces*velocity)/rate
        if long:
            index = j//block_size
            for force, kernel in zip(forces.T, kernels, strict=True):
                incoming = fft.rfft(force, 2*block_size)
                for k, part in enumerate(kernel):
                    if j+k*block_size >= count:
                        break
                    np.multiply(part, incoming, out=scratch)
                    pending[(index+k) % parts] += scratch
            current = pending[index % parts]
            pressure[j:j+2*block_size] += fft.irfft(current)
            current.fill(0)
        else:
            for force, h in zip(forces.T, green, strict=True):
                wave = signal.oaconvolve(force, h)
                pressure[j:j+len(wave)] += wave
    if start != count or not np.isfinite(work) or not np.isfinite(pressure).all():
        raise ValueError("Incomplete recording or invalid work")
    return pressure, work
