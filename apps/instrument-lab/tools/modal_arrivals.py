"""Convert retarded pressure observations into delayed damped modes.

Works with the mass-normalized two-state recurrence in fs-pluck-live.
The spatial quadrature and the decay of the exterior potential are those
of modal_response.propagation. No driving history enters the reduction.
"""
import numpy as np
from scipy.signal import fftconvolve

from modal_response import propagation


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
        k = (kernel@basis.T).ravel()
        keep = np.argsort(np.abs(k), kind="stable")[-count:]
        keep.sort()
        taps.append(np.column_stack([keep//rank, keep%rank, k[keep]]))
    return dict(rays=np.array(residues).tolist(), basis=basis.tolist(),
                taps=np.vstack(taps).tolist())
