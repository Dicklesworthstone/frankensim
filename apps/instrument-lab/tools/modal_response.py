"""Retarded probes of a mass-normalized vibrating system, offline only.

Columns after angular frequency and damping rate are signed force ports.
The same recurrence reconstructs strain-gauge velocities on machinery,
radiated pressure from pump housings and the decay of vibrating panels.
All inputs and physical outputs use SI units. No excitation lives here.
"""
from dataclasses import dataclass

import numpy as np
from scipy import fft, signal
from scipy.linalg import eigh
from scipy.signal import resample_poly

from enclosed_fluid import AIR
from radiating_surface import delays
from room_boundary import cavity_paths, paths, pressure_trains, receive_pressure, receiver_images


def lumped_modes(mass, stiffness, count=None):
    """Solve K Φ = M Φ Λ for a supported body with diagonal positive M.

    Shapes are mass-normalized columns. A truncated analysis also returns
    dimensionless residuals and sets a deterministic orientation for plots.
    The complete basis retains the solver orientation for signed force data.
    """
    n = len(mass)
    if not (mass.shape == (n,) and n and stiffness.shape == (n, n)
            and np.all(mass > 0) and np.isfinite(mass).all()
            and np.isfinite(stiffness).all()
            and np.allclose(stiffness, stiffness.T, rtol=1e-11, atol=1e-7)
            and (count is None or isinstance(count, (int, np.integer)) and 1 <= count <= n)):
        raise ValueError("Invalid diagonal inertia, stiffness or requested number of modes")
    root = np.sqrt(mass)
    matrix = stiffness/root[:, None]/root[None, :]
    interval = None if count is None else [0, count-1]
    eigen, u = eigh(matrix, subset_by_index=interval)
    if eigen[0] <= 0:
        raise ValueError("Unrestrained or unstable elastic structure")
    if count is None:
        u /= root[:, None]
        return eigen, u, None
    shapes = u/root[:, None]
    elastic = stiffness@shapes
    residual = elastic-mass[:, None]*shapes*eigen
    error = np.linalg.norm(residual, axis=0)/np.linalg.norm(elastic, axis=0)
    if not (np.max(error) < 1e-7 and np.allclose(u.T@u, np.eye(count), atol=1e-9)):
        raise ValueError("Modal residual or orthogonality out of tolerance")
    shapes *= np.sign(shapes[np.argmax(abs(shapes), axis=0), np.arange(count)])
    return eigen, shapes, error


def velocity_coordinates(mass, shapes, snapshots, chunk=256):
    """Project sampled velocities onto mass-normalized modes in bounded blocks."""
    if (chunk < 1 or shapes.ndim != 2 or snapshots.ndim != 2 or mass.ndim != 1
            or shapes.shape[0] != len(mass) or snapshots.shape[1] != len(mass)
            or not np.all(mass > 0) or not np.isfinite(mass).all()):
        raise ValueError("Invalid velocity dimensions or block size")
    weighted = mass[:, None]*shapes
    speed = np.empty((len(snapshots), shapes.shape[1]), "<f4")
    for i in range(0, len(speed), chunk):
        v = snapshots[i:i+chunk].astype(float)
        a = v@weighted
        if not np.all((a*a).sum(axis=1) <= (v*v)@mass*(1+1e-9)):
            raise ValueError("Projection increased kinetic energy")
        speed[i:i+chunk] = a
    return speed


@dataclass(frozen=True)
class RelaxingModes:
    """Diagonal reduction of modes under a passive one-pole surface load.

    For exp(iωt) the load opposing velocity is D iω/(α+iω). Its real part
    dissipates energy. Its low-frequency imaginary part adds inertia.
    This model omits mutual radiation and off-diagonal damping.
    """
    eigen: np.ndarray     # dry omega squared, s^-2
    loss: np.ndarray      # structural viscous rate, s^-1
    drag: np.ndarray      # high-frequency load, s^-1
    rate: float           # relaxation pole alpha, s^-1

    def __post_init__(self):
        if not (self.eigen.ndim == 1 and len(self.eigen)
                and self.eigen.shape == self.loss.shape == self.drag.shape
                and np.all(self.eigen > 0) and np.all(self.loss >= 0) and np.all(self.drag >= 0)
                and np.isfinite([self.eigen, self.loss, self.drag]).all()
                and np.isfinite(self.rate) and self.rate > 0):
            raise ValueError("Invalid or active modal load")

    def dynamic_stiffness(self, w):
        """Mass-normalized dynamic stiffness in s^-2 at angular frequencies w."""
        return self.eigen-w*w + 1j*w*(self.loss+self.drag*(1j*w)/(self.rate+1j*w))

    def low_modes(self, count):
        """One iteration of reactive loading at the dry pole for time stepping.

        The returned effective inertia multiplies the dry modal mass. Evaluate
        damping at the shifted frequency. This is a local pole approximation,
        not an exact time-domain realization of the relaxation state.
        """
        if not 0 <= count <= len(self.eigen):
            raise ValueError("Unresolved modal band")
        drag, eigen = self.drag[:count], self.eigen[:count]
        inertia = 1 + drag*self.rate/(self.rate**2+eigen)
        omega = np.sqrt(eigen/inertia)
        resistance = self.loss[:count] + drag*omega**2/(self.rate**2+omega**2)
        return omega, resistance/inertia, inertia

    def driving_points(self, omega, ports, indices, receivers, *, retained, tile=96):
        """Driving-point mobility and pressure per force for each load axis.

        Every mode loads the driving point. Omit explicitly advanced modes
        only from the harmonic pressure. Each receiver projects acceleration
        through its own outgoing field. Return complex arrays indexed by
        frequency, axis and (for pressure) receiver.
        """
        if not (omega.ndim == 1 and len(omega) and np.isfinite(omega).all() and np.all(omega > 0)
                and ports.ndim == 3 and ports.shape[2] == len(self.eigen)
                and indices.shape == omega.shape and np.issubdtype(indices.dtype, np.integer)
                and np.all((indices >= 0) & (indices < len(ports)))
                and 0 <= retained <= len(self.eigen) and tile >= 1):
            raise ValueError("Invalid modal drive or truncation")
        mobility = np.empty((len(omega), ports.shape[1]), complex)
        pressure = np.empty((*mobility.shape, len(receivers)), complex)
        for start in range(0, len(omega), tile):
            s = slice(start, start+tile)
            w, f = omega[s, None], ports[indices[s]]
            z = self.dynamic_stiffness(w)
            if np.any(z == 0):
                raise ValueError("Undamped resonance at a requested frequency")
            mobility[s] = np.sum(f*f*(1j*w/z)[:, None, :], axis=2)
            for i, receiver in enumerate(receivers):
                response = -receiver(w)*w*w/z
                response[:, :retained] = 0
                pressure[s, :, i] = np.sum(f*response[:, None, :], axis=2)
        if not (np.isfinite(mobility).all() and (mobility.real >= 0).all()
                and np.isfinite(pressure).all()):
            raise ValueError("Nonphysical driving point or receiver")
        return mobility, pressure


def _midpoint(body, rate):
    """Prewarped trapezoid for mass-normalized modal velocities."""
    if (body.ndim != 2 or not len(body) or body.shape[1] < 3
            or not np.isfinite(rate) or not rate > 0
            or not np.isfinite(body).all() or not np.all(body[:, 0] > 0) or np.any(body[:, 1] < 0)
            or not np.all(body[:, 0] < np.pi*rate)):
        raise ValueError("Invalid modal basis or unresolved sample clock")
    omega, loss = body[:, :2].T
    w = omega/rate
    alpha = np.sin(w)*loss/(2*omega)
    # The finite transient has a lossless limit. An unbounded impulse
    # tail is still refused below when constructing a finite transfer.
    b = np.divide(alpha, loss*(1+alpha), out=np.sin(w)/(2*omega), where=loss > 0)
    a1, a2 = -2*np.cos(w)/(1+alpha), (1-alpha)/(1+alpha)
    return b, a1, a2


@dataclass(frozen=True)
class RingingTransfer:
    """Finite pressure impulse followed by delayed free oscillator responses.

    Rows of decay contain the two numerator and two denominator coefficients
    (leading one implicit), then the signed modal participation at each port.
    A lightly mounted machine, a metal vessel or a seismometer can ring for
    minutes after the last path arrives. Retain the states instead of storing
    the long array of pressure samples.
    """
    onset: np.ndarray
    decay: np.ndarray

    def ring_energy(self):
        """Per-port sum of squared impulse samples *after* the finite part.

        For each damped pole pair write the remaining output as
        A z^n + conj(A z^n), including the numerator delay. Sum the
        products over the infinite tail, retaining cross terms between
        modes. The unit is squared response per sample summed over time,
        not mechanical energy.
        """
        ports = self.onset.shape[0]
        if (self.decay.ndim != 2 or self.decay.shape[1] != ports+4
                or not np.isfinite(self.decay).all()):
            raise ValueError("Expected real decaying modal responses")
        b, d, a, q = self.decay[:, :4].T
        if not np.all((q < 1.) & (4*q > a*a)):
            raise ValueError("Expected stable, underdamped pole pairs")
        z = (-a+1j*np.sqrt(4*q-a*a))/2
        amplitude = ((d+z*b)/(z-z.conj()))[:, None]*self.decay[:, 4:]
        z = np.r_[z, z.conj()]
        amplitude = np.vstack((amplitude, amplitude.conj()))
        total = (amplitude * ((1./(1.-np.outer(z, z))) @ amplitude)).sum(axis=0).real
        if not np.isfinite(total).all() or np.any(total < 0.):
            raise ValueError("Unresolved residual energy")
        return total


def kernels(body, observation, acceleration=True, *, rate=48000, split=None):
    """Impulse response of each port to an arbitrary modal observation.

    Propagation commutes with each linear modal equation. Delay its unit
    impulse before integrating to avoid a full time-by-mode array.
    """
    b, a1, a2 = _midpoint(body, rate)
    if observation.ndim != 2 or observation.shape[1] != len(body):
        raise ValueError("Incompatible observation matrix")
    # Each pole envelope falls to 1e-9. Bound memory even if a future
    # reduction contains very weakly damped or overdamped modes.
    if np.any((a2 <= 0) | (a2 >= 1) | (a1*a1 >= 4*a2)):
        raise ValueError("Expected underdamped shell modes")
    count = np.ceil(2*np.log(1e-9)/np.log(a2)).astype(int)+len(observation)+3
    decay = []
    if split is not None:
        # Beyond this point even the acceleration stencil has seen the
        # last delayed impulse. Two samples determine the free motion.
        if not isinstance(split, int) or split < len(observation)+3:
            raise ValueError("Free decay begins after all arrivals")
        count = np.where(count > split, split+2, count)
    if count.max() > 180*rate or count.max()*(body.shape[1]-2) > 2**28:
        raise ValueError("Receiver impulse exceeds duration or storage budget")
    width = count.max() if split is None else min(count.max(), split)
    result = np.zeros((body.shape[1]-2, width))
    for i, n in enumerate(count):
        src = np.zeros(n)
        src[:len(observation)] = observation[:, i]
        velocity = signal.lfilter([b[i], 0., -b[i]], [1., a1[i], a2[i]], src)
        value = rate*np.diff(velocity, prepend=0.) if acceleration else velocity
        if n > width:
            # The recurrence for y[width+1] already uses -a1*y[width].
            # Reintroduce it in the numerator to start from rest.
            decay.append(np.r_[value[width], value[width+1]+a1[i]*value[width],
                               a1[i], a2[i], body[i, 2:]])
        result[:, :n] += body[i, 2:, None]*value[:width]
    if split is not None:
        return RingingTransfer(result, np.asarray(decay).reshape(-1, body.shape[1]+2))
    return result


class MotionSampler:
    """Stream displacement, speed and mean-square speed from signed loads.

    Each row specifies rad/s, viscous rate in 1/s and participation at
    the force ports. An accelerometer survey of a compressor casing, a
    strain probe on a truss and a diaphragm scan use the same recurrence.
    The optional windows retain native-rate motion and one prior window
    of velocity for causal field reconstruction. Outside those windows
    storage scales with the probe clock, plus one full-rate mode.
    """
    def __init__(self, body, rate, window=0):
        self.gain, self.a1, self.a2 = _midpoint(body, rate)
        self.ports = body[:, 2:]
        omega = body[:, 0]
        # q/v = tan(w/2)/omega * (1+z^-1)/(1-z^-1).
        # Use a common denominator to avoid integrating roundoff drift.
        self.step = np.tan((omega/rate)/2)/omega
        self.state = np.zeros((len(body), 2))
        self.last = np.zeros_like(self.state)
        self.history = np.zeros((len(body), window))

    def sample(self, force, stride, starts=()):
        """Return q, v, mean(v²) and a (q, v with history) pair per window.

        Each block starts a sampling interval. A final short interval
        contributes its actual number of samples to the mean square.
        """
        count, modes, width = len(force), *self.history.shape
        if (force.shape != (count, self.ports.shape[1]) or count == 0 or stride <= 0
                or not np.isfinite(force).all()
                or any(s < 0 or width == 0 or s+width > count for s in starts)):
            raise ValueError("Invalid observation block or window")
        times = np.arange(0, count, stride)
        widths = np.minimum(stride, count-times)
        velocity = np.empty((len(times), modes))
        position = np.empty_like(velocity)
        square = np.empty_like(velocity)
        windows = [(np.empty((width, modes)), np.empty((2*width, modes))) for _ in starts]
        for i, participation in enumerate(self.ports):
            y, self.state[i] = signal.lfilter(
                [self.gain[i]], [1., self.a1[i], self.a2[i]],
                force @ participation, zi=self.state[i])
            full = np.r_[self.last[i], y]
            speed = y-full[:-2]
            velocity[:, i] = speed[::stride]
            square[:, i] = np.add.reduceat(speed**2, times)/widths
            position[:, i] = self.step[i]*(y[::stride]+2*full[1:-1:stride]+full[:-2:stride])
            for s, (q, v) in zip(starts, windows, strict=True):
                segment = full[s:s+width+2]
                q[:, i] = self.step[i]*(segment[2:]+2*segment[1:-1]+segment[:-2])
                if s < width:
                    v[:width-s, i] = self.history[i, s:]
                v[max(0, width-s):, i] = speed[max(0, s-width):s+width]
            if width:
                if count < width:
                    self.history[i, :-count] = self.history[i, count:]
                self.history[i, -count:] = speed[-width:]
            self.last[i] = full[-2:]
        return position, velocity, square, windows


def sampled_velocity(body, forces, rate, stride):
    """Band-limit for a slower probe after applying all signed loads."""
    velocity = np.empty(((len(forces)+stride-1)//stride, len(body)))
    for j, mode in enumerate(body):
        impulse = kernels(np.array([[*mode[:2], 1.]]), np.ones((1, 1)), False, rate=rate)
        trace = signal.oaconvolve(forces @ mode[2:], impulse[0])[:len(forces)]
        velocity[:, j] = signal.resample_poly(trace, 1, stride)
    return velocity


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


def outgoing_field(model, histories, directions, rate, length, *, fluid=AIR):
    """Pressure at the one-metre reference plane for each unit direction.

    Histories contain modal velocities, including the samples needed for
    retardation. Only return the requested suffix. Verify that neither
    cyclic wrap nor the unknown derivative at sample zero can enter it.
    """
    batch, n, modes = histories.shape
    directions = np.asarray(directions)
    if (directions.ndim != 2 or directions.shape[1] != 3 or len(directions) == 0
            or not np.allclose(np.linalg.norm(directions, axis=1), 1., rtol=1e-12, atol=1e-12)
            or modes != len(model[0]) or not 0 < length < n or not batch):
        raise ValueError("Expected unit directions and matching modal histories")
    waves = np.empty((batch, length, len(directions)), "<f4")
    acc = rate*np.diff(histories, axis=1, prepend=0.)
    spectra = fft.rfft(acc, axis=1)
    for j, point in enumerate(directions):
        h = propagation(model, point, far=True, rate=rate, fluid=fluid)
        if len(h) > n-length:
            raise ValueError("insufficient wavefront history")
        signal_hz = np.einsum("ijk,jk->ij", spectra, fft.rfft(h, n, axis=0))
        waves[:, :, j] = fft.irfft(signal_hz, n=n, axis=1)[:, n-length:]
        if j == 0:
            first = sum(signal.oaconvolve(x, y)[n-length:n]
                        for x, y in zip(acc[0].T, h.T, strict=True))
            np.testing.assert_allclose(waves[0, :, 0], first, rtol=1e-6, atol=1e-8)
    if not np.isfinite(waves).all():
        raise ValueError("nonfinite pressure field")
    return waves


def receiver(model, point, far=False, *, rate=48000, fluid=AIR):
    field = propagation(model, point, far, rate=rate, fluid=fluid)
    return kernels(model[0], field, rate=rate)


def microphone(model, forces, angle):
    return response(forces, receiver(model, [np.sin(angle), -np.cos(angle), 0.]))


def cardioid(cells, delta, axis, *, unit_axis=False):
    """Unit on axis. Undo the mirror reflections at the receiving end."""
    incoming = delta*np.where(cells % 2 == 0, 1., -1.)
    scale = np.linalg.norm(axis)
    if unit_axis and abs(scale-1.) > 1.e-12:
        raise ValueError("Expected a unit arrival axis")
    norm = np.linalg.norm(delta, axis=1)
    if not unit_axis:
        norm *= scale
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Invalid capsule axis or receiver distance")
    cosine = (incoming @ axis)/norm
    return .5*(1+np.clip(cosine, -1., 1.))


def oriented_images(size, source, mic, order, frame, *, axis, unit_axis=False):
    """Receiver images in the radiator frame, sensitivity in the room frame."""
    cells, delta = receiver_images(size, source, mic, order)
    pickup = cardioid(cells, delta, axis, unit_axis=unit_axis)
    return cells, delta @ frame, pickup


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


def project_paths(body, terms, rate, *, tile=16, split=None):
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
    return kernels(body, projected, rate=rate, split=split)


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

    terms = scattered_paths(model, cells, delta, points, rays, pickup, walls, air, rate,
                            exact_order=exact_order, fluid=fluid)
    return project_paths(model[0], terms, rate)


def scattered_paths(model, cells, delta, points, rays, pickup, walls, air, rate, *,
                    exact_order=1, fluid=AIR, exact_first=False, block=512,
                    tail_limit=1.e-8):
    """Yield a retarded field and a wall impulse per observation direction.

    Delta is in the wall frame, points in the radiator frame. Exact-first
    reduction takes the unpadded local images first, then the preweighted
    spherical trains. Retain the selected order throughout a comparison.
    """
    near = np.abs(cells).sum(axis=1) <= exact_order
    if rays is None:
        near[:] = True
    far = ~near
    if np.any(far):
        nearest = np.argmax(points[far] @ rays.T, axis=1)
        indices = np.flatnonzero(far)

    def local():
        ids = np.flatnonzero(near)
        for start in range(0, len(ids), block):
            ix = ids[start:start+block]
            impulses = cavity_paths(cells[ix], delta[ix], walls, air)
            if not np.isfinite(impulses).all() or np.max(abs(impulses[:, -16:])) > tail_limit:
                raise ValueError("Unresolved local wall response")
            for i, h in zip(ix, impulses, strict=True):
                if pickup is not None:
                    if exact_first and not pickup[i]:
                        continue
                    h = h*pickup[i]
                # The streaming two-phase delay line has one zero guard
                # tap after a local impulse with integral arrival.
                yield (propagation(model, points[i], rate=rate, fluid=fluid),
                       h if exact_first else np.pad(h, (0, 1)))

    if exact_first:
        yield from local()
    if np.any(far):
        for j, ray in enumerate(rays):
            ix = indices[nearest == j]
            if not len(ix):
                continue
            sensitivity = None if pickup is None else pickup[ix]
            gain = None
            if exact_first and sensitivity is not None:
                gain = sensitivity/np.linalg.norm(delta[ix], axis=1)
                sensitivity = None
            train, = pressure_trains(cells[ix], delta[ix], np.zeros(len(ix), dtype=int),
                                     1, walls, air, rate, fluid.speed, block=block,
                                     pickup=sensitivity, range_gain=gain, tail_limit=tail_limit)
            yield propagation(model, ray, far=True, rate=rate, fluid=fluid), train[:-1]
    if not exact_first:
        yield from local()


def specular_receivers(model, forces, images, rays, rate, *, fluid=AIR, cache_bytes=1 << 30):
    """Constant wall admittance, exact first images and directional far field.

    For weak damping, the outgoing fields can be many seconds long. Share
    compact transfers across probes and stream the long ones ray by ray.
    """
    def distant(ray):
        return receiver(model, ray, far=True, rate=rate, fluid=fluid)
    bank = [distant(rays[0])]
    if len(rays)*bank[0].nbytes <= cache_bytes:
        bank.extend(distant(ray) for ray in rays[1:])
    for points, gain, order in images:
        late = order >= 2
        distance = np.linalg.norm(points[late], axis=1)
        if np.any(distance < 1.):
            raise ValueError("An image lies inside the far-field reference sphere")
        nearest = np.argmax(points[late] @ rays.T, axis=1)
        delay = (distance-1)*rate/fluid.speed
        strength = gain[late]/distance
        result = np.zeros((len(bank[0]), bank[0].shape[1]+int(delay.max(initial=0.))+2))
        for point, wall in zip(points[~late], gain[~late], strict=True):
            path = receiver(model, point, rate=rate, fluid=fluid)
            if path.shape[1] > result.shape[1]:
                result = np.pad(result, ((0, 0), (0, path.shape[1]-result.shape[1])))
            result[:, :path.shape[1]] += wall*path
        for i, ray in enumerate(rays):
            subset = nearest == i
            if not subset.any():
                continue
            kernel = bank[i] if i < len(bank) else distant(ray)
            t = delay[subset]
            k = t.astype(int)
            train = np.zeros(k.max()+2)
            np.add.at(train, k, strength[subset]*(1-(t-k)))
            np.add.at(train, k+1, strength[subset]*(t-k))
            path = signal.fftconvolve(kernel, train[None, :], axes=1)
            if path.shape[1] > result.shape[1]:
                result = np.pad(result, ((0, 0), (0, path.shape[1]-result.shape[1])))
            result[:, :path.shape[1]] += path
        yield response(forces, result)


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
        self.ringing = [(i, h, np.zeros((len(h.decay), 2)))
                        for i, h in enumerate(kernels) if isinstance(h, RingingTransfer)]
        kernels = [h.onset if isinstance(h, RingingTransfer) else h for h in kernels]
        if (self.block <= 0 or not np.isfinite(self.full_scale) or self.full_scale <= 0
                or not len(kernels) or any(h.ndim != 2 or h.shape[1] == 0
                                          or len(h) != len(kernels[0]) for h in kernels)):
            raise ValueError("Expected compatible recorder and transfer dimensions")
        self.ports = len(kernels[0])
        self.tail = max(h.shape[1] for h in kernels)-1
        for _, h, _ in self.ringing:
            if (h.decay.ndim != 2 or h.decay.shape[1] != self.ports+4
                    or not np.isfinite(h.decay).all()):
                raise ValueError("Incompatible free decay at receiver")
            self.tail = max(self.tail, h.onset.shape[1])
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
            for j, h, states in self.ringing:
                if j == i:
                    start = h.onset.shape[1]
                    for row, state in zip(h.decay, states, strict=True):
                        y, state[:] = signal.lfilter(row[:2], [1., *row[2:4]], force @ row[4:], zi=state)
                        p[start:start+size] += y
            p[:self.tail] += self.pending[i]
            self.pending[i] = p[size:size+self.tail]
            self.channels[i, self.cursor:self.cursor+size] = p[:size]/self.full_scale
        self.cursor += size

    def finish(self):
        if self.cursor != self.channels.shape[1] or not np.isfinite(self.channels).all():
            raise ValueError("Incomplete or invalid microphone pressure")
        return self.channels

    def record(self, blocks, rate):
        """Record a load history and integrate signed port work in joules."""
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid observation rate")
        work = 0.
        for force, velocity in blocks:
            if force.shape != velocity.shape:
                raise ValueError("Expected one conjugate speed for every load")
            work += np.sum(force*velocity)/rate
            self.observe(force)
        if not np.isfinite(work):
            raise ValueError("Nonfinite port work")
        return self.finish(), work


def port_power(force, velocity, axes, width):
    """Mean power in W by port from axis-major work-conjugate pairs.

    Multiply before reduction so zero-mean oscillations still transfer
    work. This also covers moment and angular speed, or pressure and
    volume flow. Negative values denote returned energy.
    """
    if (force.ndim != 2 or force.shape != velocity.shape or min(axes, width) <= 0
            or len(force) % width or force.shape[1] % axes):
        raise ValueError("Incomplete or mismatched port samples")
    shape = (len(force)//width, width, axes, force.shape[1]//axes)
    return np.einsum("mtpi,mtpi->mi", force.reshape(shape), velocity.reshape(shape),
                     dtype=np.float64)/width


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
