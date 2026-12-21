#!/usr/bin/env python3
"""Two-sided baffled board radiation into a rectangular room with open lid.

The inputs are the signed FE shape table and generalized velocities, never
rendered audio. All numbers here use SI. +x goes from the bass hinge to the
treble curve, +y from the pianist to the tail, +z up. Receivers are specified
in this frame at the underside of the strings (the plate midplane is z=0).
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
from baffled_radiation import BaffledSurface, Screen, observe
from room_boundary import air_propagation, diffuse_wall, panel_coverage, vented_panel
from steinway_trace import HZ, BoardTrace


@dataclass(frozen=True)
class Room:
    size: tuple
    origin: tuple  # position of (0,0,0) of the FE board in the cavity
    bare: float
    floor: float
    lining: tuple  # back, end and ceiling, fractional areas


# Three declared design studies, not reconstructions of the recording venue.
ROOMS = {
    "studio": Room((9.10, 13.20, 5.80), (2.60, 4.70, .77), .14, .09, (.48,.55,.42)),
    "salon": Room((14.00, 11.00, 6.40), (2.35, 4.10, .77), .12, .08, (.26,.32,.20)),
    "recital": Room((23.40, 16.10, 9.80), (3.90, 6.80, .77), .14, .16, (.36,.51,.29)),
}
# Spaced pairs. Left faces the treble from the audience.
MICS = {
    "rim": ((1.82,.17,.53), (1.82,.75,.53)),
    "bench": ((.56,-.88,.45), (.74,-.88,.45)),
    "row": ((4.90,.70,.58), (4.90,1.01,.58)),
    "direct": ((.675,1.,1.),),
}
HINGE = np.array([-.071,0.,.142])
OPENING = np.deg2rad(34.)
# Right edge of the raised main lid, in the hinge plane. Sample the
# outline in steinwayCabinet.ts (casePath with its 9 mm lip), with
# longitudinal station = distance from key front minus 580 mm. The
# folded fly lid lies on top, so it does not extend the reflector.
# As in Screen, the bass edge is approximated by the hinge line.
PROFILE = np.array([
    [.0100,1.5320],[.0198,1.5343],[.0840,1.5341],[.1763,1.5296],[.2176,1.5196],
    [.2528,1.5027],[.2769,1.4843],[.3030,1.4558],[.4155,1.2948],[.4569,1.2456],
    [.5008,1.2024],[.5559,1.1582],[.6162,1.1192],[.6819,1.0855],[.7451,1.0603],
    [.8475,1.0308],[.9703,1.0088],[1.7672,.9118],[1.8841,.8851],[1.9281,.8696],
    [1.9669,.8507],[2.0165,.8178],[2.0510,.7835],[2.0776,.7421],[2.1048,.6788],
    [2.1203,.6205],[2.1320,.5448],[2.1372,.4673],[2.1404,.3354]
])
WAVE = 1024
CENTRE = np.array([.675, 1., 0.])


def air(take):
    gas = take.model["acousticGas"]
    if gas["temperatureK"] != 293.15 or gas["pressurePa"] != 101325:
        raise ValueError("all paths require the reference atmosphere")
    return gas["densityKgM3"],gas["soundSpeedMS"]


def boundaries(room, rho, c):
    a = diffuse_wall(room.bare)
    lo, hi = [vented_panel(HZ, WAVE, rho, c, depth=z) for z in (.009, .028)]
    b, e, t = room.lining
    back = panel_coverage(a, b, lo)
    end = panel_coverage(a, e, hi)
    top = panel_coverage(a, t, .5*(lo+hi))
    return [(back, end), (back, back), (diffuse_wall(room.floor), top)]


def pair(take, name, room, order):
    rho, c = air(take)
    plate = BaffledSurface(take.surface, rho, c, HZ, centre=CENTRE,
                           screen=Screen(HINGE, OPENING, PROFILE))
    enclosure = ROOMS[room]
    walls = boundaries(enclosure, rho, c)
    gas = air_propagation(HZ, WAVE, .65)
    result = []
    for p in MICS[name]:
        t = monotonic()
        if name == "direct":
            kernel, n = plate.free_space(p)
        else:
            kernel, n = plate.response(p, enclosure.size, enclosure.origin, order, walls, gas)
        print(room,name,p,n,"rays",len(kernel),"samples",round(monotonic()-t,2),"s",flush=True)
        result.append(kernel)
    return result


def render(root, out, room, positions, order):
    take = BoardTrace(root)
    out.mkdir(parents=True,exist_ok=False)
    # Use one shared source FFT per stereo pair. Its overlap depends on
    # that pair's last arrival. Adding a more distant seat must not move
    # the FFT boundaries of an already recorded pair.
    start = monotonic()
    for name in dict.fromkeys(positions):
        kernels = pair(take,name,room,order)
        with (out/(name+".npz")).open("xb") as f:
            np.savez(f,*kernels)
        pressure = observe(take.velocity, kernels, HZ)
        if not np.all(np.isfinite(pressure)):
            raise ValueError("nonfinite observer")
        if name == "direct":
            error = np.linalg.norm(pressure[:,0]-take.mic)/np.linalg.norm(take.mic)
            print("relative pressure residual at native receiver",error,flush=True)
        with (out/(name+".f32")).open("xb") as f:
            f.write(np.ascontiguousarray(pressure,dtype="<f4"))
        print(name,"peak Pa",abs(pressure).max(),"rms",np.std(pressure),
              "time",round(monotonic()-start,2),"s",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("take",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("room",choices=ROOMS)
    p.add_argument("--positions",nargs="+",choices=MICS,default=list(MICS))
    p.add_argument("--order",type=int,choices=range(0,30),default=10)
    a = p.parse_args()
    render(a.take,a.out,a.room,a.positions,a.order)
