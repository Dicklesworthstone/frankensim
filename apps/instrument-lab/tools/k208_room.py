"""Stereo receivers for a baffled source. No track is fed to a wall.

The inputs are three lid-aware point pressures and nine outgoing
far-field quadratures of surface acceleration from plucked_bank.rs.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import oaconvolve

from room_boundary import air_propagation, cavity_paths, diffuse_wall, vented_panel

RATE = 48000
C = 343.
# Dimensions over the baffle, centre of quadrature, fractional panel coverage
# on sides, end and ceiling. These are design alternatives, not Ross's room.
ROOMS = {
    'salon': ((6.8, 9.4, 3.65), (2.86, 3.6, 0.), (.35, .50, .40)),
    'small-chamber': ((5.04, 8.04, 4.56), (1.16, 2.02, 0.), (.06, .20, .09)),
    'gallery': ((9.75, 15.2, 6.4), (4.16, 4.78, 0.), (.12, .25, .16)),
    'chapel': ((11.2, 19.6, 8.2), (4.7, 5.2, 0.), (.0, .0, .0)),
}
# "chamber" is the studio's stereo and keyboard export slot. Keep the
# earlier room available by name for comparisons on the same radiation.
ROOMS['chamber'] = ROOMS['salon']


def rays():
    phi = np.arange(8) * np.pi / 4
    k = np.sqrt(1 - .35**2)
    ring = np.array([k*np.cos(phi), k*np.sin(phi), .35*np.ones_like(phi)]).T
    return np.vstack([ring, [0., 0., 1.]])


def images(room, offset, order, seat=False):
    # The radiator is an infinite baffle in the z=0 plane. A nonnegative
    # vertical image index enumerates ceiling first, then floor, once each.
    size, source, _ = ROOMS[room]
    cells = np.array([(i, j, k) for i in range(-order, order + 1)
                      for j in range(abs(i)-order, order-abs(i)+1)
                      for k in range(order+1-abs(i)-abs(j)) if i or j or k])
    mic = np.add(source, [.12, -1.22, .53] if seat else [1.11, -.19+offset, .72])
    point = cells * size + np.where(cells % 2, size - mic, mic) - source
    return cells, point


def trains(room, offset, order=34, seat=False):
    cells, point = images(room, offset, order, seat)
    distance = np.linalg.norm(point, axis=1)
    nearest = np.argmax(point @ rays().T, axis=1)
    # Reuse the cello study's locally reacting wall and humid-air equations.
    n = 1024
    air = air_propagation(RATE, n, .50)
    bare = diffuse_wall(.14)
    shallow, deep = [vented_panel(RATE, n, 1.204, C, depth=d) for d in (.009, .028)]
    side, end, ceiling = ROOMS[room][2]
    def lined(a, panel):
        return (1-a)*bare + a*panel
    wall = lined(side, shallow)
    walls = [(wall, wall), (bare, lined(end, deep)),
             (diffuse_wall(.09), lined(ceiling, (shallow+deep)/2))]
    times = (distance - 1) * RATE / C
    assert np.all(times > 0)
    response = np.zeros((9, int(times.max())+n+2))
    for start in range(0, len(cells), 256):
        s = slice(start, start+256)
        impulse = cavity_paths(cells[s], point[s], walls, air)
        if np.max(abs(impulse[:, -16:])) > 1e-8:
            raise ValueError("Propagation memory exceeds transform window")
        # Add each path with its signed wall history and free flight.
        for row, k, t, dist in zip(impulse, nearest[s], times[s], distance[s]):
            i = int(t)
            response[k, i:i+n] += row * ((1-(t-i))/dist)
            response[k, i+1:i+n+1] += row * ((t-i)/dist)
    return response


def observe(directory, room, order=34, frames=None, seat=False):
    path = directory / 'radiation.f32'
    field = np.memmap(path, '<f4', 'r', shape=(frames or path.stat().st_size//48, 12))
    # Compute both point pressures. Propagate each outgoing aperture
    # separately. The direct microphones do not contribute to an image.
    direct = np.memmap(directory/'player.f32','<f4','r')[:len(field),None] if seat else field[:,1:3]
    assert len(direct)==len(field)
    out = np.empty_like(direct,subok=False)
    for j, offset in enumerate((0.,) if seat else (-.105,.105)):
        network = trains(room, offset, order, seat)
        reflected = np.zeros(len(field))
        for k, arrivals in enumerate(network):
            reflected += oaconvolve(field[:, k+3].astype(float), arrivals)[:len(field)]
        out[:, j] = direct[:,j] + reflected
    if not np.isfinite(out).all() or not 0 < abs(out).max() < 2:
        raise ValueError('Pressure outside the fixed converter range')
    if seat:
        room += '-seat'
    with (directory / (room+'.f32')).open('xb') as stream:
        out.tofile(stream)
    print(room, len(field), 'samples, peak Pa', abs(out).max(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('room', choices=ROOMS)
    parser.add_argument('--order', type=int, default=34)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--seat', action='store_true', help='Receiver at the keyboard')
    args = parser.parse_args()
    observe(args.directory, args.room, args.order, args.frames, args.seat)
