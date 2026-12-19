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

from organ import RATE, score
from room_boundary import air_propagation, diffuse_wall, paths

FULL_SCALE_PA = 2.
# Dimensions in metres, pickup relative to front rank, diffuse absorption.
ROOMS = {"chamber": ((12., 21., 10.), (0., 6., 1.55), (.18, .18, .13)),
         "nave": ((18., 32., 14.), (0., 6., 1.55), (.10, .12, .15))}


def layout(bank):
    """Adjacent chromatic pipes alternate between the sides of a V chest."""
    positions = {}
    for d, centre in enumerate([2.12, -2.48, 0., 2.12, -2.48]):
        left = right = 0.
        for key in sorted((int(k) for k in bank if int(k)//128 == d), reverse=True):
            r = bank[str(key)][0][1]
            if left <= right:
                x = -left-r-.012
                left = -x+r+.012
            else:
                x = right+r+.012
                right = x+r+.012
            positions[str(key)] = [centre+x, .16 if d>=3 else 0., [1.27, 1.27, 1.06, .87, .87][d]]
    return positions


def propagation(src, temp, name):
    """Image Green function for one compact volume source at its actual position.

    Axis order lateral, distance into hall, height. Each wall has a real,
    angle-dependent pressure reflection. Accumulate geometric fractional
    delays before applying gas relaxation in 1 m travel-distance bins.
    """
    extent, pickup, alpha = ROOMS[name]
    origin = np.array([extent[0]/2, 2., 0.])
    order = 26
    grid = np.arange(-order, order+1)
    cells = np.stack(np.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
    cells = cells[np.abs(cells).sum(1) <= order]
    image = cells*extent + np.where(cells%2, extent-(origin+pickup), origin+pickup)
    delta = image-(src+origin)
    dist = np.linalg.norm(delta, axis=1)
    gain = paths(cells, delta, [(diffuse_wall(a),)*2 for a in alpha])/dist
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


def sources(folder, key, card, count):
    sub = card[-1]
    data = np.memmap(folder/key/f"{key}.ports", dtype="<f4", mode="r")
    if data.size != count*sub*3:
        raise ValueError("Incomplete aperture trace")
    # Compact monopole p = rho/(4 pi r) dQ/dt at retarded time.
    # Centered derivative at the mechanical clock, anti-alias before
    # sampling at the audio clock. Edge pressure is already in Pa at 1 m.
    flux = data.reshape(-1, 3)
    factor = 101325/(287.05*card[9])*RATE*sub/(4*math.pi)
    for i in range(2):
        pressure = np.gradient(flux[:, i])*factor
        if i == 0:
            pressure += flux[:, 2]
        yield resample_poly(pressure, 1, sub)


def listen(folder, run, key, rooms):
    card = run["bank"][key][0]
    pos = np.array(run["positions"][key])
    count = run["count"]
    out = np.zeros((len(rooms)+1, count), dtype=np.float32)
    for end, pressure in enumerate(sources(folder, key, card, count)):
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
                    "-ar", str(RATE), "-ac", "1", "-i", "-", "-threads", "1",
                    "-c:a", "flac", str(dest)], input=pcm.astype("<i2").tobytes(), check=True, timeout=120)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def export(folder, dest, rooms):
    run = json.loads((folder/"run.json").read_text())
    if (not run["complete"] or run["rate"] != RATE or
            run["events"] != {str(k): v for k, v in score().items()} or
            set(run["bank"]) != set(run["events"]) or
            run["count"] != RATE*(math.ceil(max(e[-1] for e in run["events"].values())/RATE)+4)):
        raise ValueError("Requires the entire BWV 525/I performance")
    for key, (card, _) in run["bank"].items():
        row = (folder/key/"ducts.txt").read_text().split()
        expected = [int(key), *card, run["count"], *run["events"][key]]
        if list(map(float, row)) != expected or card[9] != run["kelvin"]:
            raise ValueError(f"Wrong card or gesture for pipe {key}")
    dest.mkdir()
    run["positions"] = layout(run["bank"])
    count = run["count"]
    keys = list(run["bank"])
    digest = hashlib.sha256((folder/"run.json").read_bytes())
    fields = np.empty((len(keys), count//480, 34), dtype="<f4")
    combined = np.zeros((len(rooms)+1, count))
    with ThreadPoolExecutor(3) as pool:
        # Bounded batches also fix the acoustic summation order.
        for start in range(0, len(keys), 3):
            group = keys[start:start+3]
            for j, sound in enumerate(pool.map(lambda k: listen(folder, run, k, rooms), group)):
                key = group[j]
                for ext in ("ports", "field"):
                    with (folder/key/f"{key}.{ext}").open("rb") as src:
                        while chunk := src.read(2**20):
                            digest.update(chunk)
                fields[start+j] = np.fromfile(folder/key/f"{key}.field", "<f4").reshape(-1, 34)
                combined += sound
            print(start+len(group), "of", len(keys), flush=True)
    if not np.isfinite(fields).all():
        raise ValueError("Broken field")
    run["take"] = digest.hexdigest()
    run["keys"] = keys
    run["scalePa"] = FULL_SCALE_PA
    print("Peak Pa", abs(combined).max(axis=1))
    run["audio"] = {name: encode(dest/(name+".flac"), signal)
                    for name, signal in zip(["direct", *rooms], combined)}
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
    parser.add_argument("rooms", nargs="+", choices=ROOMS)
    args = parser.parse_args()
    export(args.folder, args.dest, args.rooms)
