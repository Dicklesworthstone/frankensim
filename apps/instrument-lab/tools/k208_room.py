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
    'chamber': ((6.8, 9.4, 3.65), (1.48, 5.70, 0.), (.08, .16, .10)),
    'salon': ((6.8, 9.4, 3.65), (2.86, 3.6, 0.), (.35, .50, .40)),
    'small-chamber': ((5.04, 8.04, 4.56), (1.16, 2.02, 0.), (.06, .20, .09)),
    'gallery': ((9.75, 15.2, 6.4), (4.16, 4.78, 0.), (.12, .25, .16)),
    'chapel': ((11.2, 19.6, 8.2), (4.7, 5.2, 0.), (.0, .0, .0)),
}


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
                      for k in range(order+1-abs(i)-abs(j)) if i or j or k], dtype=int).reshape(-1, 3)
    if room == 'chamber' and not seat:
        # A spaced pair across the axis of the second outgoing ray.
        # Include the zero image. The direct wave travels from the same
        # 1 m aperture as the images, with zero wall contacts.
        u, v, w = rays()[1]
        mic = np.add(source, 2.60*np.array([u, v, w])
                     + offset*np.array([-v, u, 0])/np.hypot(u, v))
        cells = np.vstack([[0, 0, 0], cells])
    else:
        mic = np.add(source, [.12, -1.22, .53] if seat else [1.11, -.19+offset, .72])
    assert np.all(mic > 0) and np.all(mic < size)
    point = cells * size + np.where(cells % 2, size - mic, mic) - source
    return cells, point


def trains(room, offset, order=34, seat=False):
    cells, point = images(room, offset, order, seat)
    if not len(cells):
        return np.zeros((9, 1))
    distance = np.linalg.norm(point, axis=1)
    nearest = np.argmax(point @ rays().T, axis=1)
    # Reuse the cello study's locally reacting wall and humid-air equations.
    n = 1024
    air = air_propagation(RATE, n, .50)
    bare = diffuse_wall(.07 if room == 'chamber' else .14)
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
    # At the keys and in the earlier near-pair experiments the solver
    # already evaluated the direct path cell by cell. Never add it twice.
    direct = None
    if seat:
        direct = np.memmap(directory/'player.f32','<f4','r',shape=(len(field),1))
    elif room != 'chamber':
        direct = field[:,1:3]
    out = np.empty((len(field), 1 if seat else 2), '<f4')
    for j, offset in enumerate((0.,) if seat else (-.105,.105)):
        network = trains(room, offset, order, seat)
        pressure = np.zeros(len(field))
        for k, arrivals in enumerate(network):
            pressure += oaconvolve(field[:, k+3].astype(float), arrivals)[:len(field)]
        if direct is not None:
            pressure += direct[:,j]
        out[:, j] = pressure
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
