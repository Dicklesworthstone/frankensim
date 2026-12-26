"""Few coordinates for a support whose modes overlap.

A floor under a machine, a hull under an engine and a soundboard under its
strings are driven at a few ports. At low frequencies each mode answers for
itself. Higher up the modes overlap, and a port meets only their mean, which
is the conductance of the endless structure (Skudrzyk, J. Acoust. Soc. Am. 67,
1105, 1980). A reduction that keeps the strongest modes loses the rest of that
conductance, and the driven part then rings too long.

condense() keeps the modes below `exact_hz` as they are. Above, it divides the
frequency axis into bands, takes in each the combinations of modes that move
the ports most, and widens them until neighbours overlap. Two means are then
held equal to the full support's, band by band: the conductance at every port
and the mean square signal at the receivers per unit force. Nothing measured
enters. The result has unit masses, positive stiffness and positive damping,
and the same row takes force and gives velocity, so it stays passive.
"""
from math import tau

import numpy as np


def answer(freq, load, drag, hear, at):
    """Conductance [frequency, port] and mean square signal per unit force.

    Modes have unit mass. `load` holds each port's mode shapes, `drag` the
    damping matrix [1/s], `hear` [receiver, frequency, mode] the receivers'
    transfer per unit modal acceleration at the frequencies `at`.
    """
    stiff = (tau*np.asarray(freq))**2
    conductance = np.empty((len(at), len(load)))
    signal = np.empty((len(at), len(load)))
    for i, hz in enumerate(at):
        w = tau*hz
        motion = np.linalg.solve(np.diag(stiff-w*w)+1j*w*drag, load.T.astype(complex))
        conductance[i] = (1j*w*np.einsum("pm,mp->p", load, motion)).real
        signal[i] = (abs(hear[:, i] @ (-w*w*motion))**2).mean(0)
    return conductance, signal


def condense(freq, load, drag, hear, at, *, rank, exact_hz, per_octave, overlap=1., rounds=12):
    """Frequencies, basis, port rows, damping and receiver gain of the reduction.

    `overlap` is the least width of a coordinate over the spacing in its band.
    Multiply a surface or a receiver row by `basis*gain` to take it along.
    """
    freq, load, drag, at = (np.asarray(v, dtype=float) for v in (freq, load, drag, at))
    low = int(np.count_nonzero(freq < exact_hz))
    if np.any(np.diff(freq) < 0) or not 0 <= low < rank < len(freq) or per_octave <= 0 or overlap <= 0:
        raise ValueError("expected rising frequencies and more modes than coordinates")
    octaves = np.log2(freq[-1]/exact_hz)
    bands = min(max(1, round(per_octave*octaves)), rank-low)
    edge = exact_hz*2**(np.arange(bands+1)/bands*octaves)
    edge[-1] *= 1.01
    share = np.full(bands, (rank-low)//bands)
    share[:(rank-low) % bands] += 1
    basis, width, spans, used = np.zeros((len(freq), rank)), np.zeros(rank), [], low
    basis[:low, :low] = np.eye(low)
    even = 1/np.sqrt((load[:, low:]**2).sum(1))         # every port counts alike
    for n, a, b in zip(share, edge[:-1], edge[1:]):
        ids = np.flatnonzero((freq >= a) & (freq < b))
        n = min(n, len(ids))
        if not n:
            continue
        rows = load[:, ids]*even[:, None]
        best = np.linalg.eigh(rows.T @ rows)[1][:, ::-1][:, :n]
        turn = np.linalg.eigh(best.T @ (best*(tau*freq[ids, None])**2))[1]
        span = slice(used, used+n)
        basis[ids, span] = best @ turn
        width[span] = tau*(b-a)/n*overlap
        spans.append((span, a, b))
        used += n
    basis, width = basis[:, :used], width[:used]
    out = np.sqrt((basis**2).T @ freq**2)
    damping = basis.T @ drag @ basis
    damping[np.diag_indices(used)] += np.where(np.arange(used) < low, 0, np.maximum(width-damping.diagonal(), 0))
    rows, gain = load @ basis, np.ones(used)
    seen, wanted = hear @ basis, answer(freq, load, drag, hear, at)
    for _ in range(rounds):
        got = answer(out, rows, damping, seen*gain, at)
        for span, a, b in spans:
            i = (at >= a) & (at < b)
            if not i.any():
                i = np.arange(len(at)) == np.argmin(abs(at-np.sqrt(a*b)))
            port = np.sqrt(np.clip(wanted[0][i].mean(0)/got[0][i].mean(0), .1, 10))
            rows[:, span] *= port[:, None]
            gain[span] *= np.sqrt(np.clip(wanted[1][i].mean()/(got[1][i]*port**2).mean(), .1, 10))
    return out, basis, rows, (damping+damping.T)/2, gain
