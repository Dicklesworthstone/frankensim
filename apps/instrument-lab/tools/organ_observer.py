"""Evaluate microphones from both volume velocities and export the matching fields."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import oaconvolve, resample_poly

from organ import PERFORMANCE_FRAMES, RATE, score, boundary, frame, inspection, ports, stock, sheet_text
from room_boundary import air_propagation, diffuse_wall, paths

FULL_SCALE_PA = 2.
# Dimensions in metres, pickup relative to front rank, diffuse absorption.
ROOMS = {"chamber": ((12., 21., 10.), (0., 6., 1.55), (.18, .18, .13)),
         "nave": ((18., 32., 14.), (0., 6., 1.55), (.10, .12, .15)),
         "west": ((18., 32., 14.), (-.17, 6., 1.55), (.10, .12, .15)),
         "east": ((18., 32., 14.), (.17, 6., 1.55), (.10, .12, .15))}


def layout(bank):
    """SI mouth centres, shared by the room, the ray view and the builder."""
    positions = {}
    def rank(d):
        return sorted((k for k in bank if int(k)//128==d), key=int)

    def bay(keys, centre, span, depth, crown, height):
        # Alternate C / C-sharp wind chests about the longest pipe.
        line = keys[1::2][::-1] + keys[::2]
        gap = (span - sum(2*bank[k][0][1] for k in line))/len(line)
        if gap < .004:
            raise ValueError("Not enough space on the rack board")
        cursor = -span/2
        for key in line:
            step = bank[key][0][1]*2 + gap
            x = cursor + .5*step
            bow = 1-(2*x/span)**2
            positions[key] = [centre+x, depth+crown*bow, height+.08*bow]
            cursor += step
    pedal = rank(2)
    bay(pedal[:7], 0., 1.40, .12, .38, 3.13)
    for side, d in ((1,0),(-1,1)):
        bay(pedal[7+d::2], side*3.30, 1.11, .06, .27, 2.92)
        bay(rank(d), side*1.75, 1.66, -.18, .13, 2.25)
        bay(rank(3+d), side*1.75, 1.04, .23, .09, 1.60)
    # Inboard octave behind each bass pipe. The right-hand quint sits
    # on its own ledge in front of the superoctave.
    for d in (5,6):
        for key in rank(d):
            x,z,y = positions[str(int(key)%384)]
            positions[key] = [x,z-.19,y+.09] if d==5 else [x,z+.10,y-.05]
    return positions


def propagation(src, temp, name):
    """Image Green function for one compact volume source at its actual position.

    Axis order lateral, distance into hall, height. Each wall has a real,
    angle-dependent pressure reflection. Accumulate geometric fractional
    delays before applying gas relaxation in 1 m travel-distance bins.
    """
    close = name in ("loftL","loftR")
    extent, pickup, alpha = ROOMS["nave" if close else name]
    if close:
        side = -1. if name=="loftL" else 1.
        pickup = (.085*side,2.8,2.38)
    origin = np.array([extent[0]/2, 2., 0.])
    order = 26
    grid = np.arange(-order, order+1)
    cells = np.stack(np.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
    cells = cells[np.abs(cells).sum(1) <= order]
    image = cells*extent + np.where(cells%2, extent-(origin+pickup), origin+pickup)
    delta = image-(src+origin)
    dist = np.linalg.norm(delta, axis=1)
    gain = paths(cells, delta, [(diffuse_wall(a),)*2 for a in alpha])/dist
    if close:
        # ORTF pair. Reflect the receiving axis once for each crossing
        # of a parallel wall. delta points from source to image capsule.
        theta = math.radians(55)
        axis = np.array([side*math.sin(theta),-math.cos(theta),0.])
        axis_images = np.where(cells%2,-axis,axis)
        gain *= .5*(1-(delta*axis_images).sum(axis=1)/dist)
    t = dist*RATE/math.sqrt(1.4*287.05*temp)
    # 20 C reference relaxation law. Cold case uses the same approximate
    # excess attenuation, changing wave speed and density throughout.
    pole = air_propagation(RATE, 64, .5)
    lengths = np.rint(dist).astype(int)
    taps = np.fft.irfft(np.exp(-np.arange(lengths.max()+1)[:, None]*pole))
    lag = t.astype(int)
    frac = t-lag
    direct = np.zeros(lag.max()+66)
    reflected = np.zeros_like(direct)
    for dest, mask in [(direct, (cells == 0).all(1)), (reflected, (cells != 0).any(1))]:
        for k in range(64):
            u = lag[mask]+k
            v = gain[mask]*taps[lengths[mask], k]
            np.add.at(dest, u, v*(1-frac[mask]))
            np.add.at(dest, u+1, v*frac[mask])
    return direct[:lag.min()+66], direct+reflected


def sources(flux, card):
    sub = card[-1]
    # Compact monopole p = rho/(4 pi r) dQ/dt at retarded time.
    # Centered derivative at the mechanical clock, anti-alias before
    # sampling at the audio clock. Edge pressure is already in Pa at 1 m.
    factor = 101325/(287.05*card[9])*RATE*sub/(4*math.pi)
    for i in range(2):
        pressure = np.gradient(flux[:, i])*factor
        if i == 0:
            pressure += flux[:, 2]
        yield resample_poly(pressure, 1, sub)


def listen(flux, run, key, rooms):
    card = run["bank"][key][0]
    pos = np.array(run["positions"][key])
    count = run["count"]
    out = np.zeros((len(rooms)+1, count), dtype=np.float32)
    for end, pressure in enumerate(sources(flux, card)):
        if end and int(key)//128==2:
            if np.any(pressure):
                raise ValueError("Flow through a sealed stopper")
            continue
        src = pos+[0, 0 if end else card[1], card[0] if end else 0]
        for j, room in enumerate(rooms):
            direct, hall = propagation(src, card[9], room)
            if not j:
                offset = np.flatnonzero(direct)[0]
                out[0, offset:] += np.convolve(pressure, direct[offset:].astype("f"))[:count-offset]
            out[j+1] += oaconvolve(pressure, hall.astype("f"))[:count]
    return out


def encode(dest, signal):
    if not np.isfinite(signal).all() or np.max(abs(signal)) >= FULL_SCALE_PA:
        raise ValueError(f"Receiver overload at {np.max(abs(signal))} Pa")
    pcm = np.rint(signal*(32768/FULL_SCALE_PA))
    if pcm.max() > 32767:
        raise ValueError("PCM overflow")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "s16le",
                    "-ar", str(RATE), "-ac", str(1 if signal.ndim==1 else signal.shape[1]), "-i", "-", "-threads", "1",
                    "-c:a", "flac", str(dest)], input=pcm.astype("<i2").tobytes(), check=True, timeout=120)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def pipe_order(run):
    # Start the longest sheet jobs first. Both streaming and standalone
    # exports must sum in exactly this order. Field indices stay in score order.
    keys = list(run["bank"])
    return sorted(keys, key=lambda k:-run["bank"][k][0][-1]) if run.get("sheet") else keys


def export(folder, dest, rooms, read_ports=ports, pending_run=None):
    if rooms != ["chamber","nave"]:
        raise ValueError("Supply both listening rooms in order: chamber nave")
    rooms = ["chamber", "west", "east", "loftL", "loftR"]
    # With a live producer, consume only finished pipes and require its
    # final manifest to match the input exactly before emitting anything.
    run = dict(pending_run[0]) if pending_run else json.loads((folder/"run.json").read_text())
    if (not run["complete"] or run["rate"] != RATE or
            run["events"] != {str(k): v for k, v in score().items()} or
            set(run["bank"]) != set(run["events"]) or
            run["count"] != PERFORMANCE_FRAMES or
            max(e[-1] for e in run["events"].values()) + 4*RATE > run["count"]):
        raise ValueError("Requires the entire BWV 525/I performance")
    sheet = stock(run.get("stock","rigid"))
    if sheet != run.get("sheet"):
        raise ValueError("Selected metal does not match the material database")
    def check_card(key):
        card = run["bank"][key][0]
        if pending_run:
            pending_run[1](key)
        material = folder/key/"sheet.txt"
        if material.exists() != bool(sheet) or (sheet and material.read_text()!=sheet_text(sheet)):
            raise ValueError(f"Wrong sheet for pipe {key}")
        text = (folder/key/"ducts.txt").read_text()
        tag = boundary(int(key))
        if not text.startswith(tag):
            raise ValueError("Wrong termination or jet model")
        row = text[len(tag):].split()
        expected = [int(key), *card, run["count"], *run["events"][key]]
        if list(map(float, row)) != expected or card[9] != run["kelvin"]:
            raise ValueError(f"Wrong card or gesture for pipe {key}")
    dest.mkdir()
    run["positions"] = layout(run["bank"])
    run["capped"] = [k for k in run["bank"] if int(k)//128==2]
    run["bars"] = [frame(tick) for tick in range(0,234*384,4*384)]
    count = run["count"]
    keys = list(run["bank"])
    order = pipe_order(run)
    digest = hashlib.sha256(json.dumps([run,ROOMS,FULL_SCALE_PA,"ORTF .17 110 2.8 2.38"],sort_keys=True).encode())
    fields = np.empty((len(keys), count//480, 34), dtype="<f4")
    combined = np.zeros((len(rooms)+1, count))
    # Propagation is linear. Retain separate physical ranks for listening
    # to each part in the same nave at the same level.
    stops = np.zeros((7,2,count),dtype=np.float64)
    with ThreadPoolExecutor(2) as pool:
        # Bounded batches also fix the acoustic summation order.
        start = 0
        while start<len(keys):
            group = order[start:start+2]
            if any(run["bank"][k][0][-1]>4 for k in group):
                group = group[:1]
            pending = []
            for key in group:
                check_card(key)
                # Hash exactly the bytes used at the receivers, in pipe
                # order. Avoid a second read of every mechanical step.
                trace = read_ports(folder,key,run["bank"][key][0],count)
                digest.update(memoryview(trace).cast("B"))
                pending.append(pool.submit(listen,trace,run,key,rooms))
                del trace
                for ext in ("field", "cycle", "inspect.txt"):
                    path = folder/key/(ext if ext=="inspect.txt" else f"{key}.{ext}")
                    with path.open("rb") as src:
                        while chunk := src.read(2**20):
                            digest.update(chunk)
                fields[keys.index(key)] = np.fromfile(folder/key/f"{key}.field", "<f4").reshape(-1, 34)
            for key, result in zip(group, pending):
                sound = result.result()
                combined += sound
                stops[int(key)//128] += sound[4:6]
            del pending, result, sound
            print(start+len(group), "of", len(keys), flush=True)
            start += len(group)
    if pending_run and json.loads((folder/"run.json").read_text())!=pending_run[0]:
        raise ValueError("Performance changed during export")
    if not np.isfinite(fields).all():
        raise ValueError("Broken field")
    run["take"] = digest.hexdigest()
    run["keys"] = keys
    run["scalePa"] = FULL_SCALE_PA
    print("Peak Pa", abs(combined).max(axis=1))
    def outputs():
        yield "direct", combined[0]
        yield "chamber", combined[1]
        yield "nave", combined[2:4].T
        yield "loft", combined[4:6].T
        yield "right", (stops[0]+stops[3]+stops[6]).T
        yield "left", (stops[1]+stops[4]).T
        yield "pedal", (stops[2]+stops[5]).T
        yield "foundation", (stops[0]+stops[1]+stops[2]).T
        yield "octaves", (stops[3]+stops[4]).T
        yield "flute", stops[5].T
        yield "larigot", stops[6].T
        for d in range(5):
            yield "stop"+str(d), stops[d].T
        yield "trio", (stops[0]+stops[1]+stops[2]+stops[3]+stops[4]).T
    run["audio"], run["levels"] = {}, {}
    for name,signal in outputs():
        run["audio"][name] = encode(dest/(name+".flac"), signal)
        run["levels"][name] = dict(rmsPa=float(np.sqrt(np.mean(signal**2))),
                                   peakPa=float(np.max(np.abs(signal))))
    if sheet:
        run["walls"] = {}
    run["episodes"] = {}
    for key in keys:
        a, b = inspection(run["events"][key])
        if (folder/key/"inspect.txt").read_text().strip()!=f"{a} {b}":
            raise ValueError("Wrong inspection window")
        x = np.fromfile(folder/key/f"{key}.cycle","<f4").reshape(b-a,88 if sheet else 71)
        # G5: at common sample times both paths must see identical fields.
        j = keys.index(key)
        frames = np.arange((a//480+1)*480,b+1,480)
        y = fields[j,frames//480-1]
        if (not np.isfinite(x).all() or
            not np.array_equal(y[:,:5],x[frames-a-1,:5]) or
            not np.array_equal(y[:,8:25],x[frames-a-1,13:30]) or
            not np.array_equal(y[:,25:34],x[frames-a-1,46:71:3])):
            raise ValueError("Aperture, jet or bore changed between clocks")
        # Quantisation applies only to visual data. Use a common scale
        # for all sites of a field, and retain the SI conversion factors.
        scales=np.maximum(abs(x).max(axis=0),1e-24)
        for s,e in [(7,13),(13,30),(30,46),(46,71)]:
            scales[s:e]=scales[s:e].max()
        if sheet:
            # The breathing strips carry hoop tension E*x/r. Evaluate
            # both signs of the sampled stress and axial self-weight for
            # a tube supported at its foot. No case loads or buckling.
            card = run["bank"][key][0]
            length, r, t = card[0],card[1],card[7]
            peak = float(abs(x[:,71:]).max())
            hoop = sheet["young"]*peak/r
            base = sheet["density"]*9.80665*length
            if not peak or hoop+base >= sheet.get("proof",math.inf):
                raise ValueError(f"Check wall excursion and support of pipe {key}")
            run["walls"][key] = dict(peakM=peak,hoopPa=hoop,basePa=base,
                kg=sheet["density"]*math.pi*((r+t)**2-r**2)*length)
            scales[71:] = peak
        codes=np.rint(x/scales*32767).astype("<i2")
        payload=bytes.fromhex(run["take"])+scales.astype("<f4").tobytes()+codes.tobytes()
        page=gzip.compress(payload,compresslevel=4,mtime=0)
        (dest/f"p{key}.bin").write_bytes(page)
        run["episodes"][key]=[a,b,hashlib.sha256(page).hexdigest()]
    # Sparse display coding only. Retain physical scales in the header.
    scale = np.maximum(abs(fields).max(axis=(0, 1)), 1e-20)
    run["scales"] = scale.tolist()
    codes = np.rint(127*np.sign(fields)*np.sqrt(abs(fields)/scale)).astype("i1")
    data = gzip.compress(bytes.fromhex(run["take"])+codes.tobytes(), compresslevel=4, mtime=0)
    run["fields"] = hashlib.sha256(data).hexdigest()
    (dest/"fields.bin").write_bytes(data)
    (dest/"take.json").write_text(json.dumps(run, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("rooms", nargs="+", choices=["chamber","nave"])
    args = parser.parse_args()
    export(args.folder, args.dest, args.rooms)
