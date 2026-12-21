"""Convert retarded pressure observations into delayed damped modes.

Works with the mass-normalized two-state recurrence in fs-pluck-live.
The spatial quadrature and the decay of the exterior potential are those
of modal_response.propagation. No driving history enters the reduction.
"""
import numpy as np
from scipy.signal import fftconvolve, firwin, oaconvolve

from modal_response import cube_directions, propagation, scattered_paths
from room_boundary import air_propagation


def separate(body, response, delay, rate):
    """Split a pressure path into its pole residues and a finite onset.

    Each column of response maps modal acceleration to Pa. The mechanical
    state is (omega*q, velocity), driven by an impulse just before free
    evolution. Evaluate the transmission at both *damped* poles, relative
    to the central ray delay. The ratio of the two coordinates in the
    positive-frequency eigenvector is (-gamma-i*nu)/omega.

    Subtracting this delayed pole response from the full convolution
    cancels all the free decay once the surface impulse has passed. The
    remainder acts on changes of applied force. Differencing the input
    keeps the pressure from static loads exactly zero after truncation.
    """
    omega, loss = body[:, :2].T
    gamma = loss/2
    if not (0 <= delay < len(response) and np.all((gamma >= 0) & (gamma < omega))):
        raise ValueError("Expected a positive underdamped mode and an in-range arrival")
    nu = np.sqrt(omega**2-gamma**2)
    pole = (-gamma+1j*nu)/rate
    time = np.arange(len(response))[:, None]
    gain = np.sum(response*np.exp(pole*(delay-time)), axis=0)
    strain = -gain.imag*omega/nu
    speed = gain.real+strain*gamma/omega
    # Unit kick on velocity. The equilibrium half-kick bias is removed
    # by taking differences of both coordinates in the receiving bank.
    phase = np.exp(pole*(time+1))
    v = phase.real-phase.imag*(gamma/nu)
    u = phase.imag*(omega/nu)
    error = fftconvolve(response, v, axes=0)[:len(response)]
    n = len(response)-delay
    error[delay:] -= v[:n]*speed+u[:n]*strain
    return np.r_[speed, strain], error@body[:, 2:]


def arrivals(model, paths, budget, *, rank, rate, fluid):
    """One pressure field for every path group.

    A group contains (position, signed wall factor) pairs, in a frame
    centred on the source. The budget for each group limits travel time
    in samples and the number of retained onset coefficients. All paths
    keep their own arrival and their full set of pole residues.
    """
    body = model[0]
    residues, kernels = [], []
    for group, (length, count) in zip(paths, budget, strict=True):
        kernel = np.zeros((length, body.shape[1]-2))
        for point, weight in group:
            lag = round(np.linalg.norm(point)*rate/fluid.speed-.5)
            h = propagation(model, point, rate=rate, fluid=fluid)
            # Remove vacant travel time before evaluating the poles.
            start = np.flatnonzero(np.any(h, axis=1))[0]
            start = min(start, lag)
            coeff, onset = separate(body, h[start:]*weight, lag-start, rate)
            if not 0 <= lag < length:
                raise ValueError("Pressure path exceeds delay line")
            if np.max(np.abs(onset[length-start:]), initial=0.) > 1e-6:
                raise ValueError("Delay line cuts through a surface arrival")
            residues.append([lag, *coeff])
            stop = min(length, start+len(onset))
            kernel[start:stop] += onset[:stop-start]
        kernels.append(kernel)
    # Most of the transient work is shared across neighbouring inputs.
    # Keep the leading independent force directions. Use a separate
    # budget per field so distant images do not vanish behind direct rays.
    _, _, right = np.linalg.svd(np.vstack(kernels), full_matrices=False)
    basis = right[:rank]
    taps = []
    for kernel, (_, count) in zip(kernels, budget, strict=True):
        if not count:
            continue
        k = (kernel@basis.T).ravel()
        keep = np.argsort(np.abs(k), kind="stable")[-count:]
        keep.sort()
        taps.append(np.column_stack([keep//rank, keep%rank, k[keep]]))
    return dict(rays=np.array(residues).tolist(), basis=basis.tolist(),
                taps=np.vstack(taps).tolist())


def fold_paths(body, field, rate):
    """Sum delayed acceleration probes into a finite port kernel and one ray.

    Before the last arrival, apply one free step A to each velocity kick.
    After it, observe the actual body state at that delay, retaining all
    its poles indefinitely. Propagating the observer by A transpose avoids
    ever integrating damping backwards. For a pump casing in a plant room,
    vehicle door in a garage or sheet press in a hall, only the geometry,
    fluid, structural modes and force participation change.
    """
    w, loss = body[:, :2].T
    g = loss/2
    if not (field.shape[1] == len(w) and len(field) and np.all((g >= 0) & (w > g))):
        raise ValueError("Expected an acceleration field on underdamped modes")
    nu = np.sqrt(w*w-g*g)
    pole = np.exp((-g+1j*nu)/rate)
    s = pole.imag/nu
    a, b, d = pole.real+g*s, w*s, pole.real-g*s
    v, u = np.zeros((2, len(w)))
    kicks = np.empty_like(field)
    for i, coefficient in enumerate(field):
        v += coefficient
        if i == len(field)-1:
            # This kick is already in the delayed velocity observation.
            kicks[i] = 0.
            break
        v, u = d*v+b*u, a*u-b*v
        kicks[i] = v
    return kicks@body[:, 2:], np.r_[v, u]


def reflected(model, rooms, rate, fluid, *, humidity, rank):
    """Specular sound pressure from the same mechanical force ports.

    The direct probes keep the mechanical clock. Only the longer paths
    use a coarser quadrature. Reserve time for analysis and synthesis in
    the *flight* interval. The terminal observation is already on a grid
    point, where the other samples of the cardinal window vanish.
    """
    body = model[0]
    stride, half = 3, 42
    window = firwin(2*half+1, 1/stride, window=('kaiser', 9.), scale=False)
    air = air_propagation(rate, 1024, humidity)
    kernels, poles = [], []
    for cells, delta, points, walls, ticks in rooms:
        if np.max(body[:, 0]) >= np.pi*rate/stride or ticks*stride <= 3*half:
            raise ValueError("Insufficient room sampling or delay budget")
        field = np.zeros((ticks*stride+1, len(body)))
        terms = scattered_paths(model, cells, delta, points, cube_directions(2), None,
                                walls, air, rate, exact_order=2, fluid=fluid)
        for h, train in terms:
            response = oaconvolve(h, train[:, None], axes=0)
            n = min(len(field), len(response))
            field[:n] += response[:n]
        if np.max(abs(field[:3*half])) > 1e-12:
            raise ValueError("Image too close for the reflected-pressure grid")
        kernel, tail = fold_paths(body, field, rate)
        smooth = fftconvolve(kernel, window[:, None], axes=0)
        sample = stride*smooth[3*half::stride]
        kernels.append(np.pad(sample, ((0, ticks-len(sample)), (0, 0))))
        poles.append(tail.tolist())
    _, _, basis = np.linalg.svd(np.vstack(kernels), full_matrices=False)
    basis = basis[:rank]
    return dict(window=window.tolist(), poles=poles, basis=basis.tolist(),
                paths=[(basis@k.T).tolist() for k in kernels])
