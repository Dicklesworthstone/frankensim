"""One-way sound propagation from a sampled pressure surface in a rectangular room.

An approximately axisymmetric line of compact sources is enclosed in a
one-metre sphere. Each boundary condition is a fresh retarded-time sum of
the device's individual aperture flows and edge source. Continue each ray
outside the sphere as a spherical wave. The direct rays are obtained at
their actual end points by the device. These signals are independent.
No recording or completed performance enters this calculation.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from room_boundary import air_propagation, cavity_paths, diffuse_wall, vented_panel
from scipy.signal import oaconvolve

FS = 48000
C = np.sqrt(141855 / 1.204)
# Geometric and surface assumptions, set before listening. Fraction of
# side walls faced with perforated panels. Source height is at the lip.
VENUES = {
    "parlour": ([5.3, 6.8, 3.15], [2.12, 2.33, 1.47], .35, 21),
    "timber": ([7.2, 10.8, 4.5], [3.1, 3.4, 1.56], .12, 27),
    "lined": ([7.2, 10.8, 4.5], [3.1, 3.4, 1.56], .68, 27),
    "studio": ([4.5, 5.2, 3.1], [2.3, 1.93, 1.5], .68, 20),
}
ANGLE = np.deg2rad(24)
AXIS = np.array([np.cos(ANGLE), 0., -np.sin(ANGLE)])
UP = np.array([np.sin(ANGLE), 0., np.cos(ANGLE)])


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def inputs(folder):
    info = json.loads((folder/"source.json").read_text())
    count = 128 * info["steps"]
    def load(i):
        b = (folder/f"ray{i}").read_bytes()
        if (folder/f"ray{i}.id").read_text().split() != [info["key"], digest(b)]:
            raise ValueError(f"Mixed field on ray {i}")
        a = np.frombuffer(b, "<f4")
        if len(a) != count or not np.isfinite(a).all():
            raise ValueError("Invalid pressure surface")
        return a
    pair = [load(0), load(1)]
    outgoing = [load(i+2) for i in range(len(info["rays"]))]
    rays = np.array(info["rays"]) * .001
    if not np.allclose(np.linalg.norm(rays, axis=1), 1) or not np.allclose(
            rays[:, 0], np.linspace(-1, 1, len(rays))):
        raise ValueError("Nonuniform directional cosines")
    return info, pair, outgoing


def incident(venue, point, n):
    """Propagators from the surface to one capsule. Excludes direct ray."""
    size, origin, fraction, order = VENUES[venue]
    origin = np.array(origin)
    mic = origin + (point[0]*AXIS + point[1]*np.array([0.,1.,0.]) + point[2]*UP)*.001
    if not np.all((0 < mic) & (mic < size)):
        raise ValueError("Listener outside room")
    axis = np.arange(-order, order+1)
    q = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    rank = abs(q).sum(axis=1)
    q = q[(0 < rank) & (rank <= order)]
    delta = q * size + np.where(q % 2, size - mic, mic) - origin
    r = np.linalg.norm(delta, axis=1)
    if r.min() <= 1:
        raise ValueError("Image inside the pressure surface")
    # Nearest outgoing direction, with distance and arrival time retained
    # separately for every path. No spreading or delay charged twice.
    ray = np.rint((1+delta @ AXIS/r)*.5*(n-1)).astype(int)
    samples = (r-1)*FS/C
    length = 1024
    air = air_propagation(FS, length, .5)
    floor = diffuse_wall(.10)
    wall = diffuse_wall(.20)
    def treatment(coverage, gap):
        return (1-coverage)*wall + coverage*vented_panel(FS, length, 1.204, C, depth=gap)
    side = treatment(fraction, .014)
    back = treatment(.56, .024)
    ceiling = treatment(.44, .008)
    walls = [(side, side), (wall, back), (floor, ceiling)]
    result = np.zeros((n, int(samples.max())+length+2))
    # cavity_paths includes propagation in air from the origin. The
    # pressure surface includes geometric spreading and phase but uses
    # ideal gas propagation with no atmospheric excess loss.
    for j in range(0, len(q), 256):
        sel = slice(j, j+256)
        response = cavity_paths(q[sel], delta[sel], walls, air)
        if not np.isfinite(response).all() or np.max(abs(response[:, -16:])) > 1.e-8:
            raise ValueError("Unresolved wall response")
        delay = samples[sel]
        k = delay.astype(int)
        frac = (delay-k)[:, None]
        at = k[:, None] + np.arange(length)
        direction = ray[sel, None]
        pressure = response / r[sel, None]
        np.add.at(result, (direction, at), (1-frac)*pressure)
        np.add.at(result, (direction, at+1), frac*pressure)
    if np.any(result[:, :int(samples.min())]):
        raise ValueError("Noncausal reflection")
    return result, len(q), samples.min()/FS


def observe(venue, info, pair, outgoing):
    # Integrate linear boundary terms. The direct microphone is never
    # propagated through a room. It enters the sum once at the listener.
    if len(info["pair"]) != 2 or len(pair) != 2:
        raise ValueError("Expected two capsules")
    result = []
    first = np.inf
    for position, direct in zip(info["pair"], pair, strict=True):
        boundary, paths, arrival = incident(venue, position, len(outgoing))
        first = min(first, arrival)
        x = np.zeros(len(direct)+boundary.shape[1]-1)
        for ray, propagator in zip(outgoing, boundary, strict=True):
            x += oaconvolve(ray, propagator)
        x[:len(direct)] += direct
        tail = x[len(direct):]
        if max(abs(tail)) > 2.e-5:
            raise ValueError("Lengthen the release")
        result.append(x[:len(direct)].astype("<f4"))
    return np.column_stack(result), paths, first


def emit(folder, venue):
    info, pair, outgoing = inputs(folder)
    output, count, delay = observe(venue, info, pair, outgoing)
    peak = np.max(abs(output))
    if not 0 < peak < 2.5 or not np.isfinite(output).all():
        raise ValueError("Invalid pressure or exceeded calibration")
    with (folder/venue).open("xb") as f:
        output.tofile(f)
    record = {"key": info["key"], "pressure": digest(output), "peak": float(peak),
              "images": count, "first": delay, "room": VENUES[venue]}
    with (folder/(venue+".json")).open("x", encoding="utf-8") as f:
        json.dump(record, f)
    print(venue, record, flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3 or any(name not in VENUES for name in sys.argv[2:]):
        raise SystemExit("Expected SOLVE VENUE [VENUE ...]")
    for choice in sys.argv[2:]:
        emit(Path(sys.argv[1]), choice)
