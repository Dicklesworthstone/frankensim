"""Minimum departure from requested displacements on a finite rail.

For a feed carriage, reciprocating scanner or hydraulic slide. Plan the
motion before the drive is engaged. No integration or force feedback.
"""
import numpy as np


def _ordinate(grid, values, at):
    # Flat costs give vertical segments. Use their right endpoint, then
    # interpolate only on intervals with strictly positive width.
    i = grid.searchsorted(at, side="right")
    if not i:
        return values[0]
    if i == len(grid) or at == grid[i-1]:
        return values[i-1]
    return np.interp(at, grid[i-1:i+1], values[i-1:i+1])


def travel(target, lower, upper, weight, left, right):
    """Return positions (m), including a free start, in [left, right].

    The right stop can move between strokes. Supply a scalar or one
    coordinate per position including the start, in metres.
    Each signed displacement d has limits lower, upper in metres. Minimise
    sum(weight * (d - target)**2). For a fixed final position y, let V(y)
    be the least cost of the prefix, using half the above cost. Store the
    piecewise linear graph x(p) maximising p*y - V(y). Each new displacement
    adds clip(target + p/weight, lower, upper) to that graph. Limiting y to
    the rail flattens both ends. Keep the slopes at those cuts so the reverse
    pass can recover which displacements share the same marginal cost.
    """
    target, lower, upper, weight = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in (target, lower, upper, weight)])
    rail = np.broadcast_to(np.asarray(right, dtype=float), (target.size+1,))
    if (target.ndim != 1 or not len(target) or np.any(rail <= left)
            or not np.all(np.isfinite([target, lower, upper, weight]))
            or not np.isfinite(left) or not np.isfinite(rail).all()
            or (weight <= 0).any() or (lower > upper).any()):
        raise ValueError("invalid travel limits or weights")
    hinges = np.column_stack((lower-target, upper-target))*weight[:, None]
    limit = 1.+np.abs(hinges).max()
    # Every initial position costs zero. The graph jumps at p = 0.
    p = np.array([-limit, 0., 0., limit])
    x = np.array([left, left, rail[0], rail[0]], dtype=float)
    tolerance = 16*np.finfo(float).eps*max(abs(left), np.abs(rail).max())
    cuts = []
    for a, lo, hi, w, corners, right in zip(target, lower, upper, weight, hinges,
                                           rail[1:], strict=True):
        idx = p.searchsorted(corners, side="right")
        x = np.insert(x, idx, [_ordinate(p, x, c) for c in corners])
        p = np.insert(p, idx, corners)
        x += np.clip(a + p/w, lo, hi)
        if x[0] > right+tolerance or x[-1] < left-tolerance:
            raise ValueError("trajectory cannot fit within the travel limits")
        # The graph lies on a stop over a whole stretch of p where every
        # displacement is at a limit. Cut at the ends that face inward.
        low, high = _ordinate(x, p, left), -_ordinate(-x[::-1], -p[::-1], -right)
        cuts.append((low, high))
        i, j = x.searchsorted(left, side="right"), x.searchsorted(right)
        first = min(right, max(left, x[0]))
        last = max(left, min(right, x[-1]))
        p = np.concatenate(([-limit, low], p[i:j], [high, limit]))
        x = np.concatenate(([first, first], x[i:j], [last, last]))
    # The free end has zero marginal cost. A stop on the rail can change it.
    marginal = np.empty_like(target)
    cost = 0.
    for i in reversed(range(len(cuts))):
        lo, hi = cuts[i]
        cost = min(hi, max(lo, cost))
        marginal[i] = cost
    steps = np.clip(target + marginal/weight, lower, upper)
    # Centre the path if more than one translation fits.
    offset = np.r_[0., np.cumsum(steps)]
    return offset + .5*((left-offset.min()) + (rail-offset).min())
