"""What is left of a sound that passes a body standing in its path.

A pipe in front of a loudspeaker, a column in a hall, a sign beside a road and a person before a machine each take a
part out of the wave that goes by. Long waves close behind the body as if it were not there. Short ones leave a
shadow, and in it a weaker sound from the body's edge.

Fresnel and Kirchhoff: over the body's outline, seen along the path, the wave is stopped; everywhere else it goes on
undisturbed. By Babinet's theorem what arrives is the free wave less the one that an opening of the same outline would
let through. Two outlines are enough for most bodies:

- `past_plate`: a round one, of a drum, a tank, a head;
- `past_bar`: a long straight one, of a post, a limb, a beam, with its two ends where they are.

`past_bodies` follows a mirror path between the walls of a room and multiplies what stands in its way.

All return the arriving pressure over the free one, against the wavenumber k [1/m], with the time factor exp(+i w t),
so a filter made of it never arrives before the free wave does.

Holds for a source and a listener more than a few radii away from the body and for paths within some 30 degrees of the
line that passes it. No claim: what the body throws back or lets through, its thickness, two bodies one behind the
other as one obstacle (their factors are multiplied), and a source or a listener close to it.
"""
from functools import lru_cache

import numpy as np
from scipy.special import fresnel, j0

STEEP = .58         # the tangent of 30 degrees: `past_bodies` leaves out what lies further off the path than that


@lru_cache
def _gauss(count):
    return np.polynomial.legendre.leggauss(count)


def _between(before, after):
    if not (before > 0 and after > 0):
        raise ValueError("the body must stand between the source and the listener")
    return before*after/(before+after)


def past_plate(k, radius, offset, before, after):
    """`offset`: how far the straight line passes from the middle of the outline; `before` and `after`: the distances
    from the source to the body and from the body to the listener [m]."""
    if not (radius > 0 and offset >= 0):
        raise ValueError("a plate needs a radius and an offset that is not negative")
    k, reach = np.atleast_1d(np.asarray(k, float)), _between(before, after)
    turns = k.max()*radius*(radius/2+offset)/reach      # how far the phase runs from the middle to the rim
    nodes, weights = _gauss(32*(2+int(turns/64)))
    r = radius*(nodes+1)/2
    phase = k[:, None]*(r*r+offset*offset)/(2*reach)
    through = (np.exp(-1j*phase)*j0(k[:, None]*offset*r/reach)*r) @ weights*radius/2
    return 1-1j*k/reach*through


def _strip(k, reach, low, high):
    """The share of the free wave let through between two parallel edges, `low` and `high` from the line of sight."""
    u = np.sqrt(np.maximum(k, 0)/(np.pi*reach))
    s1, c1 = fresnel(u*high)
    s0, c0 = fresnel(u*low)
    return (1+1j)/2*((c1-c0)-1j*(s1-s0))


def past_bar(k, half_width, offset, before, after, ends=(-1e6, 1e6)):
    """`offset`: how far the straight line passes from the bar's axis, across the path; `ends`: where the bar begins
    and ends along itself, seen from the point where the line passes it [m]."""
    if not (half_width > 0 and ends[0] < ends[1]):
        raise ValueError("a bar needs a width and a length")
    k, reach = np.atleast_1d(np.asarray(k, float)), _between(before, after)
    return 1-_strip(k, reach, offset-half_width, offset+half_width)*_strip(k, reach, *ends)


def past_bodies(k, source, delta, size, bodies, own=None):
    """What the bodies in a box-shaped room leave of the wave on one mirror path, against k.

    The room fills 0 to `size`; `delta` leads from `source` to the listener or to one of the listener's images in the
    walls, and the path is followed leg by leg between them. `bodies` are ("plate", middle, axis, radius, depth), a
    round body with two flat ends, or ("bar", one end, other end, half its width). The body numbered `own` is the
    source itself: it is not in the way of the first leg, but it is when a wall sends the sound back."""
    total = np.linalg.norm(delta)
    k = np.asarray(k, float)
    left = np.ones(len(k), complex)
    cuts = [0., 1.]
    for a, d, s in zip(source, delta, size):
        if d:
            planes = np.arange(np.floor(min(a, a+d)/s), np.ceil(max(a, a+d)/s)+1)*s
            share = (planes-a)/d
            cuts += list(share[(share > 1e-9) & (share < 1-1e-9)])
    cuts = np.unique(cuts)
    x = np.mod((source+cuts[:, None]*delta)/size, 2)
    corners = np.where(x > 1, 2-x, x)*size
    for leg, (a, b) in enumerate(zip(corners[:-1], corners[1:])):
        length = np.linalg.norm(b-a)
        if length < 1e-9:
            continue
        along = (b-a)/length
        for number, (kind, *shape) in enumerate(bodies):
            if number == own and leg == 0:
                continue
            if kind == "plate":
                middle, axis, radius, depth = shape
                to = np.asarray(middle)-a
                far = to @ along
                offset = np.linalg.norm(to-far*along)
                lean = min(1., abs(along @ np.asarray(axis)))
                # The outline of a round body seen from the path, as a circle of the same area.
                outline = np.sqrt((np.pi*radius**2*lean+2*radius*depth*np.sqrt(1-lean**2))/np.pi)
            else:
                p, q, outline = np.asarray(shape[0]), np.asarray(shape[1]), shape[2]
                bar = np.linalg.norm(q-p)
                u = (q-p)/bar
                across = np.cross(along, u)
                sine = np.linalg.norm(across)
                if sine < .3:
                    continue        # nearly along the path: no outline of a long bar
                to = p-a
                far = np.cross(to, u) @ across/sine**2
                at = np.cross(to, along) @ across/sine**2
                offset = abs(to @ across)/sine
                ends = -at*sine, (bar-at)*sine
            if not 0 < far < length or outline <= 0:
                continue
            before = cuts[leg]*total+far
            after = total-before
            aside = offset-outline if kind == "plate" else np.hypot(max(0, offset-outline), max(0, ends[0], -ends[1]))
            if min(before, after) < max(1.5*outline, aside/STEEP):
                continue
            left = left*(past_plate(k, outline, offset, before, after) if kind == "plate" else
                         past_bar(k, outline, offset, before, after, ends))
    return left
