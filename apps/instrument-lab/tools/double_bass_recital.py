"""Build the continuous recital outside the site tree. See DOUBLE_BASS.md.

Keep the modal basis and each seat's response as numeric arrays. Neither
the score reader nor the physics, receiver or site builder opens a reference sound.
"""
import argparse
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import wavfile

import cello_player
import double_bass as bass
import double_bass_frame as frame
import double_bass_hall as hall
from double_bass_player import commands, END, free_hand, ORIGIN, plan, RATE, write
from elastic_alloy import yellow_gold
from modal_response import ReceiverPlan, RingingTransfer

SECONDS = int(END-ORIGIN)
PAGE = 5
CAPTURE = ReceiverPlan(PAGE*RATE, 2.)
SEATS = {"pair": ("left", "right"), **{k: (k,) for k in list(hall.CAPSULES)[2:]}}


def store_body(path, model, observation):
    body, xyz, flux, neck, _ = model
    with path.open("xb") as f:
        np.savez(f, body=body, xyz=xyz, flux=flux, neck=neck, **observation)


def load_body(path):
    with np.load(path, allow_pickle=False) as src:
        xyz = src["xyz"]
        surface, _ = bass.shell.exterior(xyz, bass.MESH)
        return src["body"], xyz, src["flux"], src["neck"], surface


def store_seat(path, response):
    with path.open("xb") as f:
        if isinstance(response, RingingTransfer):
            np.savez(f, onset=response.onset, decay=response.decay)
        else:
            np.savez(f, onset=response)


def load_seat(path):
    with np.load(path, allow_pickle=False) as src:
        if "decay" in src:
            return RingingTransfer(src["onset"], src["decay"])
        return src["onset"]


def check_programme(take, notes, extra, metal):
    # The hand is allowed to choose different bearing during rehearsal.
    # All timings, pitches and requested draws must still be the ones
    # in the score the visitor will see.
    def fixed(rows):
        for row in rows:
            if not row or row[0] == "#" or row[1] in ("lean", "scope"):
                continue
            yield (int(row[0]), row[1], *map(float, row[2:]))
    desired = commands(notes, extra, metal=metal, rehearse=False)
    with (take/"played.txt").open() as f:
        played = (s.split() for s in f)
        for want, got in zip(fixed(desired), fixed(played), strict=True):
            if (want[:2] != got[:2] or len(want) != len(got)
                    or not np.allclose(want[2:], got[2:], rtol=1e-12, atol=1e-15)):
                raise ValueError(f"Score and take disagree at {want[:2]} and {got[:2]}")


def describe(metal, modes, take=None):
    def view(p):
        return np.array([p[0], p[2], -p[1]])

    # The knuckle arch is perpendicular to the board, with the second
    # basis vector running from the nut down to the bridge.
    x = np.array([1., 0., 0.])
    y = view(frame.AXIS)
    y[0] = 0.
    y /= np.linalg.norm(y)
    posture = cello_player.posture(view(bass.NUT.mean(axis=0)), np.stack((x, y, np.cross(y, x))))
    wires, radii = bass.instrument(metal)
    bow = bass.hair_card()
    titles, notes, extras = plan()
    if take is not None:
        check_programme(take, notes, extras, metal)
    phrases = [[k, name, min(c.time for c in notes if c.phrase == k)-ORIGIN]
               for k, name in titles.items()]
    cards = bass.performer(metal)
    return dict(gold=metal is not None, seconds=SECONDS, page=PAGE, rate=RATE, scalePa=CAPTURE.full_scale,
                tuning=bass.OPEN, nut=bass.NUT.tolist(), bridge=bass.BRIDGE.tolist(), radii=radii.tolist(),
                board=bass.SCALE, spacing=posture_spacing(), slope=bass.SPEC["clearance_slope"],
                hair=bow["double_bass_bow_hair_length_frog_to_tip"],
                ribbon=bow["double_bass_bow_ribbon_width"], after=bass.AFTER,
                tailpiece=bass.SPEC["tailpiece"]["length_m"],
                wires=[dict(length=a, tension=t, density=m, rigidity=ei) for a,t,m,ei,*_ in wires],
                sections=[frame.section(z) for z in np.linspace(frame.END, frame.ZERO, 40)],
                radius=bass.RADIUS, heel=frame.HEEL, pin=frame.PIN, blocks=frame.BLOCKS,
                head=[frame.head(frame.ZERO+s).tolist() for s in (0., *frame.MECHANISMS,.193,.233,.276)],
                corners=[p.tolist() for p in frame.Fittings(bass.MESH, metal).corners],
                modes=len(modes), posture=posture, hall=hall.stage(), cards=cards, phrases=phrases,
                notes=[[round(c.time-ORIGIN, 4), round(c.end-ORIGIN, 4), c.phrase, c.mark, c.stops]
                       for c in notes],
                plucks=[[round(p.time-ORIGIN, 4), bass.OPEN.index(p.pitches[0])] for p in extras if p.mark=="*"],
                free=[[round(when-ORIGIN, 5), lane, finger, p.mark, station]
                      for p in extras for when,lane,finger,station in free_hand(p,notes)])


def posture_spacing():
    return (bass.NUT[-1, 0]-bass.NUT[0, 0])/3


def rows(take, name, width, frequency, dtype="<f4"):
    p = np.memmap(take/name, mode="r", dtype=dtype)
    if p.size != SECONDS*frequency*width:
        raise ValueError(f"Incomplete {name} at {p.size} elements")
    return p.reshape(-1, width)


def observe(take, transfers, seat):
    force = rows(take, "forces.f32", 8, RATE)
    recorder = CAPTURE(len(force), [load_seat(transfers[key]) for key in SEATS[seat]])
    for a in range(0, len(force), recorder.block):
        recorder.observe(force[a:a+recorder.block].astype(np.float64))
    pressure = recorder.finish()
    peak = np.abs(pressure).max(axis=1)
    print(seat, "peak Pa", peak*recorder.full_scale, flush=True)
    if not np.all((peak > 0) & (peak < 1.-2**-24)):
        raise ValueError("Recorder overload or dead channel")
    return pressure


def flac(out, samples):
    """Nearest signed 24-bit PCM, no rescaling. Verify the lossless encoding."""
    quantized = np.rint(samples.T.astype(np.float64)*2**23).astype("<i4")
    pcm = quantized.ravel().view("u1").reshape(-1, 4)[:, :3].tobytes()
    subprocess.run(["flac", "-s", "-2", "--verify", "--no-padding", "--force-raw-format",
                    "--endian=little", "--sign=signed", "--bps=24", f"--channels={len(samples)}",
                    f"--sample-rate={RATE}", f"--input-size={len(pcm)}", "-o", out, "-"],
                   check=True, input=pcm, timeout=30)


def pack(path, data):
    with path.open("xb") as f:
        f.write(gzip.compress(data, compresslevel=3, mtime=0))


def trace(take, folder):
    """Keep every transition. Movement and load gauges share a 5 ms grid."""
    poses = rows(take, "posture.f32", 156, 200)
    meters = rows(take, "meters.f32", 80, 1000)[::5]
    edges = rows(take, "edges.u16", 1, 2*RATE, "<u2")
    for n, second in enumerate(range(0, SECONDS, PAGE)):
        j = slice(second*200, (second+PAGE)*200)
        motion = np.column_stack((poses[j], meters[j]))
        if not np.isfinite(motion).all():
            raise ValueError(f"Nonfinite motion at {second}s")
        # Transpose before compression so constant and unused channels are cheap.
        pack(folder/f"hand{n}.gz", motion.T.tobytes())
        pack(folder/f"edge{n}.gz", edges[second*2*RATE:(second+PAGE)*2*RATE].tobytes())


def publish(folder, take, body, metal, transfers, seats):
    spec = describe(metal, body, take)
    if not seats or seats[0] != "pair" or len(seats)!=len(set(seats)):
        raise ValueError("The first seat must be the stereo pair")
    # Acoustic and visual probes can finish in either order.
    folder.mkdir(exist_ok=True)
    pack(folder/"shell.gz", bass.TABLE.read_bytes())
    spec["seats"] = seats
    trace(take, folder)
    for seat in seats:
        pressure = observe(take, transfers, seat)
        if seat == "pair":
            with (folder/"pair.wav").open("xb") as f:
                wavfile.write(f, RATE, pressure.T)
            spec["peaks"] = np.max(np.abs(pressure[0].reshape(SECONDS*10, -1)), axis=1).round(6).tolist()
        for n, block in enumerate(range(0, len(pressure[0]), PAGE*RATE)):
            flac(folder/f"{seat}{n}.flac", pressure[:, block:block+PAGE*RATE])
    with (folder/"index.json").open("x") as f:
        json.dump(spec, f, allow_nan=False, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--gold", action="store_true")
    tasks = parser.add_subparsers(dest="task", required=True)
    group = tasks.add_parser("assemble")
    group.add_argument("basis", type=Path)
    group.add_argument("elements", type=Path)
    group = tasks.add_parser("listener")
    group.add_argument("seat", choices=list(hall.CAPSULES))
    group = tasks.add_parser("play")
    group.add_argument("solver", type=Path)
    group.add_argument("take", type=Path)
    group = tasks.add_parser("publish")
    group.add_argument("take", type=Path)
    group.add_argument("folder", type=Path)
    group.add_argument("--seats", nargs="+", choices=list(SEATS), default=list(SEATS))
    args = parser.parse_args()
    metal = yellow_gold() if args.gold else None
    project = args.project
    saved = project/"body.npz"
    card = project/"mechanics.card"
    transfers = {k: project/(k+".npz") for k in hall.CAPSULES}
    if args.task == "assemble":
        project.mkdir()
        observation = {}
        model = bass.assembly(args.basis, args.elements, observation, metal, upper=6600.)
        store_body(saved, model, observation)
        with card.open("xb") as f:
            bass.mechanics(bass.instrument(metal)[0], model[0], metal).tofile(f)
    elif args.task == "listener":
        model = load_body(saved)
        opts = dict(split=RATE*12) if metal else {}
        store_seat(transfers[args.seat], hall.at(model, args.seat, **opts))
    elif args.task == "play":
        _, notes, extra = plan()
        programme = args.take.with_suffix(".txt")
        with programme.open("x") as f:
            write(f, commands(notes, extra, metal=metal))
        subprocess.run([args.solver, card, programme, args.take], check=True, timeout=3300)
    else:
        with np.load(saved, allow_pickle=False) as src:
            publish(args.folder, args.take, src["body"], metal, transfers, args.seats)


if __name__ == "__main__":
    main()
