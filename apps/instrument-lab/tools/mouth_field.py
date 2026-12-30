"""Sound outside the open mouth of a described duct: how strongly it goes in every direction.

    mouth_field.py DESCRIPTION.txt OUT.json

reads the description that also builds the solver (crates/fs-valve-column-live), takes the end of its last duct with the duct's round
section and thin rigid wall, and solves the linear air inside and around it in time. OUT holds frequencies "f" in Hz, angles from the
axis "angle" in radians, and "lobe": the pressure far away, by angle and frequency, against that of a small free source of the same
volume flow as leaves the mouth. The pattern comes from the solved field. Its level is set by the power that leaves the duct
through the open end of duct_answer.py, the one the solver has too. Friction, steepening and the metal's own motion are left out.

The solve is in units of the mouth's radius and of the time that sound takes to cross it, so one answer serves a flue and a horn.
"""
import json
import sys

import numpy as np
from scipy.special import j0, j1

from duct_answer import open_end, read

FINE = 64, 96                   # cells to a mouth's radius, in two solves
LONGEST, WAY = 10, 60           # mouth radii of duct behind the mouth, and of sound's way in the time that is solved
AIR, LAYER = 2, .5              # mouth radii of free air on every side of the duct, and of absorbing air round that
PULSE, COURANT, FADE = .135, .55, 21.6
HZ = np.r_[60., 120., 200., np.geomspace(300, 14000, 58)]
ANGLES = (np.arange(30)+.5)*np.pi/30


def field(stations, ka, angles, fine):
    """A plane wave comes down a round duct whose last station is its mouth; a rigid lid closes the outside where the solved piece of
    duct begins. Returns the far pressure times the distance in mouth radii (angles by ka) and the wave sent back at that beginning (by
    ka), both per unit pressure of the wave that came."""
    x, radius = np.array(stations, float).T/stations[-1][1]
    grows = np.r_[True, np.diff(x) > 0]
    h, dt = 1/fine, COURANT/fine
    layer, start = round(LAYER*fine), round((LAYER+AIR)*fine)
    duct = round(min(x[-1]-x[0], LONGEST)*fine)
    wall = np.round(np.interp((np.arange(duct)+.5-duct)*h, x[grows]-x[-1], radius[grows])*fine).astype(int)
    mouth, inner = start+duct, wall[0]
    high, long = wall.max()+start, mouth+start
    if wall.min() < 2:
        raise ValueError("The duct is too narrow for this grid")

    # Pressure in the middle of ring-shaped cells, speeds on their faces; a face in the metal stays at rest.
    p, across, along = np.zeros((high, long)), np.zeros((high+1, long)), np.zeros((high, long+1))
    edge, middle = np.arange(high+1)*h, (np.arange(high)+.5)*h
    open_across, open_along = np.ones_like(across), np.ones_like(along)
    open_across[wall, np.arange(start, mouth)] = 0
    for k in range(1, duct):
        low, top = sorted(wall[k-1:k+1])
        open_along[low:top, start+k] = 0
    open_across[inner, start-1] = 0         # the lid: one cell of metal behind the wave's entrance
    open_along[:inner, start-1] = 0
    # J.-P. Berenger's absorbing layer (1994): the pressure has two parts, one for the flow in each direction, and what moves in a
    # direction fades only with the depth in that direction. Such a layer sends slanting waves back no more than straight ones.
    depth = lambda at, size: np.maximum(0, at-(size-layer))/layer
    fade = lambda deep: np.exp(-FADE/layer*deep**2)
    out, on = np.arange(high)+.5, np.arange(long)+.5
    keep_out = fade(depth(out, high))[:, None]
    keep_on = fade(depth(on, long)+depth(long-on, long))
    open_across *= fade(depth(np.arange(high+1.), high))[:, None]
    face = np.arange(long+1.)
    open_along *= fade(depth(face, long)+depth(long-face, long))
    p_out, p_on = np.zeros_like(p), np.zeros_like(p)

    # A closed surface round the duct, in free air: a ring, a disc before the mouth and one behind the lid.
    room = layer+round(AIR*fine/2)
    ring, back, front = high-room, room, long-room
    ka = np.asarray(ka, float)
    sums = {name: np.zeros((2, len(ka), n), complex) for name, n in (("side", front-back), ("front", ring), ("behind", ring))}
    came, met = np.zeros(len(ka), complex), np.zeros(len(ka), complex)
    every = max(1, int(.3*PULSE/dt))        # the pulse holds nothing quick enough to need more samples in the transform
    for step in range(int(WAY/dt)):
        t = step*dt
        pulse, lagged = np.exp(-.5*((t-np.array((0, .5*(dt+h)))-3.7*PULSE)/PULSE)**2)
        across[1:-1] -= COURANT*(p[1:]-p[:-1])
        across *= open_across
        along[:, 1:-1] -= COURANT*(p[:, 1:]-p[:, :-1])
        along[:inner, start] = pulse+lagged-p[:inner, start]     # the pressure there is that of half a cell and half a step ago
        along *= open_along
        p_out = keep_out*(p_out-COURANT*(edge[1:, None]*across[1:]-edge[:-1, None]*across[:-1])/middle[:, None])
        p_on = keep_on*(p_on-COURANT*(along[:, 1:]-along[:, :-1]))
        p = p_out+p_on
        if step % every:
            continue
        # The speeds and the pulse stand at the time t, the pressures half a step later.
        before = np.exp(-1j*ka*t)[:, None]*dt*every
        now = before*np.exp(-.5j*ka*dt)[:, None]
        for name, pressure, speed in (("side", p[ring-1:ring+1, back:front].mean(0), across[ring, back:front]),
                                      ("front", p[:ring, front-1:front+1].mean(1), along[:ring, front]),
                                      ("behind", p[:ring, back-1:back+1].mean(1), -along[:ring, back])):
            sums[name][0] += now*pressure
            sums[name][1] += before*speed
        came += before[:, 0]*pulse
        met += now[:, 0]*p[:inner, start].mean()

    # Kirchhoff and Helmholtz: what a closed surface sends far away, from the pressure and the speed on it.
    k, far = ka[:, None], np.zeros((len(angles), len(ka)), complex)
    rings, places = 2*np.pi*middle[:ring]*h, ((np.arange(back, front)+.5)-mouth)*h
    for i, angle in enumerate(angles):
        c, s = np.cos(angle), np.sin(angle)
        for name, at, way in (("front", (front-mouth)*h, 1), ("behind", (back-mouth)*h, -1)):
            pressure, speed = sums[name]
            far[i] += (1j*k*(speed+way*c*pressure)*j0(k*s*middle[:ring])*np.exp(1j*k*c*at)*rings).sum(1)
        pressure, speed = sums["side"]
        far[i] += ((1j*k*speed*j0(k*s*ring*h)-k*s*pressure*j1(k*s*ring*h))*np.exp(1j*k*c*places)*2*np.pi*ring*h*h).sum(1)
    return far/(4*np.pi*came), met/came-np.exp(-.5j*ka*h)


def lobes(description, hz=HZ, angles=ANGLES, fine=FINE):
    """Pressure by angle and frequency against a free source of the same flow. The angles are the middles of equal steps from 0 to pi."""
    ducts, chain, _, gas = description
    stations = ducts[chain[-1]][2]
    radius, speed = stations[-1][1], np.sqrt(gas[1]/gas[0])
    w = 2*np.pi*np.asarray(hz, float)
    ka = w*radius/speed
    # A sloping wall is a stair of cells. For waves longer than about 1.5 mouth radii the error that makes shrinks as the cell does, so two
    # grids tell what no cell at all would give. On a trumpet's bell (63.5 mm) the pair below 140 degrees lies within .25 dB up to 5 kHz and
    # .7 dB up to 10 kHz of the same reading from 96 and 160 cells, the finer grid alone within .5 and 1.2 dB.
    coarse, finer = (field(stations, ka, angles, cells)[0] for cells in fine)
    far = abs(finer+(finer-coarse)*fine[0]/(fine[1]-fine[0]))
    leaves = open_end(w, radius, gas).real*np.pi*radius**2/(gas[0]*speed)
    share = (far**2*np.sin(angles)[:, None]).sum(0)*np.pi/len(angles)/2
    return far*np.sqrt(4*leaves/ka**2/share)


if __name__ == "__main__":
    source, target = sys.argv[1:]
    table = lobes(read(source))
    with open(target, "x") as out:
        json.dump({"f": np.round(HZ, 1).tolist(), "angle": np.round(ANGLES, 4).tolist(), "lobe": np.round(table, 4).tolist()}, out,
                  separators=(",", ":"))
