#!/usr/bin/env python3
"""Two-sided board radiation into a rectangular room with open lid.

The board sits in an endless wall, or below the crossover in its open case.
This file says where the piano, its lid and the microphones are, and which
room they stand in. The sound is worked out in enclosed_source.py.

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
from enclosed_source import Enclosure, OpenBand, gather, heard
from occupied_room import WIGMORE, Room as OccupiedRoom
from room_boundary import air_propagation, diffuse_wall, panel_coverage, vented_panel
from steinway_trace import HZ, BoardTrace


@dataclass(frozen=True)
class Room:
    size: tuple
    origin: tuple  # position of (0,0,0) of the FE board in the cavity
    bare: float
    floor: float
    lining: tuple  # back, end and ceiling, fractional areas


@dataclass(frozen=True)
class Hall(OccupiedRoom):
    """An occupied hall with the piano on its platform, as the takes so far were heard in it.

    Each hit there meets the mean absorption by area itself. The general
    room also counts the seats that lie outside the box.
    """
    origin: tuple = (0., 0., 0.)

    def absorption(self):
        return self.mean_absorption()[0]


# Three declared design studies, not reconstructions of the recording venue.
ROOMS = {
    "studio": Room((9.10, 13.20, 5.80), (2.60, 4.70, .77), .14, .09, (.48,.55,.42)),
    "salon": Room((14.00, 11.00, 6.40), (2.35, 4.10, .77), .12, .08, (.26,.32,.20)),
    "recital": Room((23.40, 16.10, 9.80), (3.90, 6.80, .77), .14, .16, (.36,.51,.29)),
}
# Wigmore Hall, sources in occupied_room.py. With `scatter=.3`, a share
# FITTED to the published decay times of the occupied hall, what the walls
# scatter decays as published from 500 Hz to 4 kHz. The takes so far were
# heard between mirrors, `scatter=0`.
ROOMS["hall"] = Hall(**vars(WIGMORE), origin=(2.05,5.05,.77))
# Spaced pairs. Left faces the treble from the audience.
MICS = {
    "rim": ((1.82,.17,.53), (1.82,.75,.53)),
    "bench": ((.56,-.88,.45), (.74,-.88,.45)),
    "row": ((4.90,.70,.58), (4.90,1.01,.58)),
    "main": ((3.10,.25,1.35), (3.10,.65,1.35)),     # a recital recording's main pair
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
HUMIDITY = .65
CENTRE = np.array([.675, 1., 0.])
# Under the crossover the piano is an open case (steinway_case.py) and no
# longer a board in an endless wall. The air in the case resonates 20 Hz wide
# near 75 and 118 Hz, so the solved frequencies lie close together. With the
# concert board, the spline between them is off by -36 dB up to 140 Hz and
# -30 dB from 290 Hz (-18 dB at one narrow line at 707 Hz).
# From 650 to 1800 Hz the rim, which stands .131 m over the board, still hides
# part of it from the seats, and the lid is smaller than a mirror. Solved every
# 10 Hz, the spline between is off by -45 dB (four frequencies tried). Finer
# panels there, 4.8 to a wave at the top: against .05 m they move the level at
# the seats by up to 2 dB.
# Panel size (m), solved frequencies, and the crossover to what lies above.
# Each band takes the place of all that is under its crossover.
CASE = [(.04, np.arange(650., 1811, 10), (1500., 1800.)),
        (.05, np.r_[np.arange(20., 140, 5), np.arange(140., 290, 2.5), np.arange(290., 906, 7.5)], (650., 850.))]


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


def pair(take, name, room, order, bed=None, *, diffraction=False, case=False):
    """Responses of the pair of microphones `name` to the board's coordinates and then the keybed's.

    With `case` the sound under the crossover comes from both faces of the
    board in the open case with its raised lid. The room does not act back
    on it: a wave that the platform returns under the case is heard, and
    does not go round inside again.
    """
    start = monotonic()
    rho, c = air(take)
    plate = BaffledSurface(take.surface, rho, c, HZ, centre=CENTRE,
                           screen=Screen(HINGE, OPENING, PROFILE))
    enclosure = ROOMS[room]
    gas = air_propagation(HZ, enclosure.memory if isinstance(enclosure, Hall) else WAVE, HUMIDITY)
    if name == "direct":
        kernels = [plate.free_space(p) for p in MICS[name]]
    else:
        if isinstance(enclosure, Hall):
            walls, floor, late = enclosure.surfaces(HZ)
            scattered = {}
            if enclosure.scatter > 0:
                # Each hit keeps its own absorption also in the late part; what leaves the mirror direction comes as rays.
                floor, late = (*floor, np.sqrt(1-enclosure.scatter)), walls
                def aside(centre, receivers, into, groups, speed, **options):
                    return enclosure.aside(np.add(enclosure.origin, centre), np.add(enclosure.origin, receivers), into, groups,
                                           speed=speed, humidity=HUMIDITY, **options)
                scattered = dict(aside=aside, hits=enclosure.HITS)
            space = Enclosure(enclosure.size, enclosure.origin, walls, gas, floor, late, enclosure.seconds, **scattered)
        else:
            space = Enclosure(enclosure.size, enclosure.origin, boundaries(enclosure, rho, c), gas)
        bands = []
        if case:
            from steinway_case import case as walls_of
            bands = [OpenBand(*walls_of(take.surface, panel, threads=4), grid, crossover) for panel, grid, crossover in CASE]
        # Include the raised lid's perimeter in the direct and first
        # floor arrivals. More distant wall images remain specular.
        gathered = [gather(plate, MICS[name], space, order=order, bands=bands)]
        if bed is not None:
            gathered.append(gather(bed.surface, MICS[name], space, order=order))
        kernels = heard(plate, MICS[name], space, gathered[0], order=order, bands=bands,
                        edge_cells={(0, 0, 0), (0, 0, -1)} if diffraction else ())
        if bed is not None:
            for i, (lower, rays) in enumerate(heard(bed.surface, MICS[name], space, gathered[1], order=order)):
                kernel, n = kernels[i]
                rows = max(len(kernel), len(lower))
                kernels[i] = np.column_stack([np.pad(k, ((0,rows-len(k)),(0,0))) for k in (kernel,lower)]), n+rays
    for p, (kernel, n) in zip(MICS[name], kernels):
        print(room,name,p,n,"rays",len(kernel),"samples",round(monotonic()-start,2),"s",flush=True)
    return [kernel for kernel, _ in kernels]


class _Motion:
    """Read only the current observation window of both velocity traces.

    A complete board and keybed take exceeds 16 GiB. Read the backing
    files directly to avoid faulting both mappings into resident memory.
    """
    def __init__(self, board, bed):
        if len(board) != len(bed):
            raise ValueError("board and bed have different clocks")
        self.sources = [(v.filename, v.shape[1]) for v in (board, bed)]
        self.shape = (len(board), board.shape[1]+bed.shape[1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, span):
        start, stop, stride = span.indices(len(self))
        if stride != 1:
            raise ValueError("expected a continuous velocity interval")
        return np.column_stack([
            np.fromfile(path, "<f4", (stop-start)*width, offset=4*start*width).reshape(stop-start,width)
            for path, width in self.sources
        ])


def render(root, out, room, positions, order, action=None, *, diffraction=False, case=False):
    take = BoardTrace(root)
    out.mkdir(parents=True,exist_ok=False)
    bed, motion = None, take.velocity
    if action is not None and any(name != "direct" for name in positions):
        from steinway_keybed import Keybed
        from steinway_trace import Action
        bed = Keybed.prepare(*air(take))
        velocity = bed.solve(Action(action), len(take.velocity), out/"bed.f32")
        motion = _Motion(take.velocity, velocity)
    # Use one shared source FFT per stereo pair. Its overlap depends on
    # that pair's last arrival. Adding a more distant seat must not move
    # the FFT boundaries of an already recorded pair.
    start = monotonic()
    for name in dict.fromkeys(positions):
        kernels = pair(take,name,room,order,bed,diffraction=diffraction,case=case)
        with (out/(name+".npz")).open("xb") as f:
            np.savez(f,*kernels)
        pressure = observe(take.velocity if name == "direct" else motion, kernels, HZ)
        if not np.all(np.isfinite(pressure)):
            raise ValueError("nonfinite observer")
        if name == "direct":
            error = np.linalg.norm(pressure[:,0]-take.mic)/np.linalg.norm(take.mic)
            print("relative pressure residual at native receiver",error,flush=True)
        with (out/(name+".f32")).open("xb") as f:
            f.write(np.ascontiguousarray(pressure,dtype="<f4"))
        print(name,"peak Pa",abs(pressure).max(),"rms",np.std(pressure),
              "time",round(monotonic()-start,2),"s",flush=True)


def live_field(root, board, out, room, order, *, receiver="rim", diffraction=False, frames=None):
    """Prepare the spatial integral only. No velocity or audio enters it.

    The live engine holds 6,000,000 weights. A longer response ends there,
    or after `frames` samples; the energy left out is printed.
    """
    import hashlib
    import json
    import struct
    from types import SimpleNamespace
    raw = board.read_bytes()
    magic, r, keys, count, _, dense, _, _, size = struct.unpack_from("<8s5I2dI", raw)
    if (magic != b"FSLPBRD1" or keys != 88 or not 1 <= r <= 128
            or not 1 <= count <= 65536 or dense > 1):
        raise ValueError("need a live normal-mode surface")
    start = 48 + size
    modes = np.frombuffer(raw, "<f8", 3*r, start).reshape(r, 3)
    start += 8*r*(3 + keys + r*dense)
    dt = np.dtype([("area", "<3f8"), ("modes", ("<f4", r))])
    if len(raw) != start + count * dt.itemsize:
        raise ValueError("wrong surface extent")
    points = np.frombuffer(raw, dt, count, start)
    x, y, area = points["area"].T
    take = SimpleNamespace(model=json.loads((root/"model.json").read_text()),
                           surface=np.column_stack([x, y, np.zeros_like(x), area, points["modes"]]))
    paths = pair(take, receiver, room, order, diffraction=diffraction)
    if len(paths) != 2:
        raise ValueError("the live field needs a pair of receivers")
    frames = min(max(map(len, paths)), 6_000_000//(2*r), frames or 6_000_000)
    whole, lost = (sum(float(np.sum(np.square(path[n:], dtype="f8"))) for path in paths) for n in (0, frames))
    print(receiver, frames/HZ, "s kept; energy left out, dB:", 10*np.log10(max(lost/whole, 1e-30)))
    weights = np.zeros((frames, r, 2), dtype="<f4")
    for channel, path in enumerate(paths):
        path = path[:frames]
        weights[:len(path), :, channel] = path
    if np.any(weights[:64]) or not np.all(np.isfinite(weights)):
        raise ValueError("invalid pressure or arrival before the first live partition")
    meta = np.array([HZ, *air(take), *np.ravel(MICS[receiver]), *modes[:, 0]], dtype="<f8")
    with out.open("xb") as f:
        f.write(struct.pack("<8sII", b"FSFIELD1", r, frames))
        f.write(hashlib.sha256(raw).digest())
        meta.tofile(f)
        weights.tofile(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("take",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("room",choices=ROOMS)
    p.add_argument("--positions",nargs="+",choices=MICS,default=list(MICS))
    p.add_argument("--order",type=int,choices=range(0,30),default=10)
    p.add_argument("--action", type=Path, help="concert_action --loads directory for keybed radiation")
    p.add_argument("--diffraction", action="store_true", help="add first-order diffraction around the lid")
    p.add_argument("--case", action="store_true", help="solve the board in its open case below the crossover")
    p.add_argument("--live-board", type=Path, help="write a paired live field for this board using only the take's air state")
    p.add_argument("--live-frames", type=int, help="end the live field after this many samples, to save time per block")
    a = p.parse_args()
    if a.live_board:
        if a.live_frames is not None and a.live_frames < 64:
            p.error("--live-frames is a count of samples, 64 or more")
        if a.action or a.case or len(a.positions) != 1:
            p.error("the live field observes the soundboard alone, in an endless wall, at one --positions pair")
        live_field(a.take, a.live_board, a.out, a.room, a.order, receiver=a.positions[0], diffraction=a.diffraction, frames=a.live_frames)
    else:
        render(a.take,a.out,a.room,a.positions,a.order,a.action,diffraction=a.diffraction,case=a.case)
