"""Wire a beaming outlet to fixed pairs of ears, using the shared room tools.

trombone-room.py room DEVICE/beam.json NEW_DIRECTORY [--space hall]
trombone-room.py listen DIRECTORY/frames.f32 DIRECTORY/stalls.npy NEW.wav --pa 4
"""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

import relief_room as rr
from duct_observation import receive_flows

DATA = Path(__file__).resolve().parents[3] / "data"
RATE = 48_000
SPACES = {"recital": (10., 16., 6.4), "hall": (13., 22., 8.4), "gallery": (15., 28., 11.)}
BELL = np.array([4.73, 4.08, 1.57])
AXIS = np.array([.088, .993, -.075])
# A seat centre, in metres from the bell. The two capsules 18 cm apart
# face the source except at the player's own ears.
SEATS = {"stalls": (.49, 2.46, -.23), "bell": (1.32, .72, .01),
         "balcony": (-1.72, 9.56, 2.14)}


def generate(args):
    size = SPACES[args.space]
    material = {}
    for line in (DATA / "acoustics/diffuse-absorption.tsv").read_text().splitlines():
        fields = line.split("\t")
        if not line.startswith("#") and len(fields) > 6:
            material[fields[0]] = tuple(map(float, fields[1:7]))
    room = rr.Room(size, rr.Surface(material["brick"], .24, .20),
                   rr.Surface(material["upholstered seats, occupied"], .55, .36),
                   rr.Surface(material["plaster on lath"], .18, .32),
                   (0., size[0], 0., 5.5), material["wooden platform floor"])
    field = json.loads(args.beam.read_text())
    angles = np.array(field["angle"])
    device = json.loads(args.beam.with_name("horn.json").read_text())
    # The axes used by the model. The bell is lower and left of the lips.
    forward = AXIS / np.linalg.norm(AXIS)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    lip = (-device["geometry"]["rim"] * forward + 2 * device["wrap"]["bowRadius"] * up
           + 2 * device["wrap"]["tuningRadius"] * right)
    seats = dict(SEATS, player=lip - .097 * forward + .047 * up)

    def beam(angle, hz):
        i = np.argmin(abs(angles - angle))
        return np.interp(hz, field["f"], field["lobe"][i])

    args.out.mkdir(parents=True)
    book = dict(space=args.space, size=size, source=BELL.tolist(), axis=AXIS.tolist(),
                intake=(BELL + lip).tolist(), seats={})
    for name, offset in seats.items():
        left = np.array([offset[1], -offset[0], 0.]) if name != "player" else -right
        side = .09 * left / np.linalg.norm(left)
        ears = [BELL + offset + side, BELL + offset - side]
        # Two compact openings by the rim are treated as a single small
        # monopole. The flared bell has its own computed directivity.
        for prefix, origin, pattern in (("intake-", BELL + lip, lambda angle, hz: np.ones_like(hz)),
                                        ("", BELL, beam)):
            kernels = rr.response(room, origin, AXIS, pattern, ears, reach=680., hits=18,
                                  rays=args.rays, seed=7241)
            # Keep the propagation time, removing only internal kernel latency.
            kernels = kernels[:, 64:]
            with (args.out / (prefix + name + ".npy")).open("xb") as out:
                np.save(out, kernels)
        book["seats"][name] = [e.tolist() for e in ears]
        energy = np.cumsum(kernels[0, ::-1]**2)[::-1]
        fall = [np.argmax(energy <= energy[0] * 10**(-db / 10)) / RATE for db in (5, 35)]
        print(name, "distance %.2f m, decay T30 %.2f s" % (np.linalg.norm(offset), 2 * (fall[1] - fall[0])), flush=True)
    with (args.out / "room.json").open("x") as file:
        json.dump(book, file)


def listen(args):
    flow = np.memmap(args.frames, dtype="<f4", mode="r").reshape(-1, 9)[:, 0]
    signal = flow.astype(np.float64) * 1.e-6
    inputs = [[(signal, h)] for h in np.load(args.seat)]
    inlet = args.frames.with_name("intake.f32")
    if inlet.exists():
        q = np.memmap(inlet, dtype="<f4", mode="r")
        for sources, h in zip(inputs, np.load(args.seat.with_name("intake-" + args.seat.name)), strict=True):
            sources.append((q, h))
    channels = [receive_flows(s, RATE, len(flow)) for s in inputs]
    peak = max(abs(y).max() for y in channels)
    print(f"{args.out} peak {peak:.4f} Pa")
    if not np.isfinite(channels).all() or not peak < args.pa:
        raise ValueError("Invalid pressure or common full scale exceeded")
    with args.out.open("xb") as file, wave.open(file, "wb") as output:
        output.setparams((len(channels), 2, RATE, 0, "NONE", ""))
        output.writeframes(np.rint(np.stack(channels, axis=1) * (32767 / args.pa)).astype("<i2").tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    venue = actions.add_parser("room")
    venue.add_argument("beam", type=Path)
    venue.add_argument("out", type=Path)
    venue.add_argument("--space", choices=SPACES, default="hall")
    venue.add_argument("--rays", type=int, default=30000)
    venue.set_defaults(run=generate)
    seat = actions.add_parser("listen")
    seat.add_argument("frames", type=Path)
    seat.add_argument("seat", type=Path)
    seat.add_argument("out", type=Path)
    seat.add_argument("--pa", type=float, required=True)
    seat.set_defaults(run=listen)
    options = parser.parse_args()
    options.run(options)
