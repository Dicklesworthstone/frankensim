"""Observer and synchronized probe export for a moving-port solve, off line."""
import argparse
import hashlib
import hmac
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import oaconvolve
from room_boundary import air_propagation, diffuse_wall, paths
from flute_allemande import FS_PA, RATE, PORTS, digest

# Assumed shoeboxes. Dimensions in metres, mouth origin, absorption and
# specular order. The same listener position in every room.
ROOMS = {
    "studio": ([4.8, 6.2, 3.1], [1.91, 2.23, 1.54], .36, 22),
    "rehearsal": ([6.1, 9.1, 4.2], [2.38, 3.1, 1.54], .36, 28),
    "recital": ([8.6, 12.7, 5.7], [3.65, 2.55, 1.54], .19, 36),
    "cardioid": ([8.6, 12.7, 5.7], [3.65, 2.55, 1.54], .19, 36),
}
FLOW = [1, *range(5, 6+PORTS)]
SPEED, RHO = 343.233814, 1.20410543


def kernel(room, x):
    size, origin, absorption, order = ROOMS[room]
    axis = np.arange(-order, order+1)
    cells = np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3)
    cells = cells[abs(cells).sum(axis=1) <= order]
    listener = np.array(origin)+[0., 1.524, 0.]
    delta = cells*size + np.where(cells%2, size-listener, listener) - origin - [x, 0., 0.]
    r = np.linalg.norm(delta, axis=1)
    wall = diffuse_wall(absorption)
    reflection = paths(cells, delta, [(wall, wall)]*2 + [(diffuse_wall(.10), wall)])
    gain = reflection * RHO/(4*np.pi*r)
    if room == "cardioid":
        # Aim the first-order pressure/velocity receiver at the lip plate.
        # Unfolding the microphone flips the final ray at every y bounce.
        gain *= .5*(1+delta[:,1]*np.where(cells[:,1]%2,-1.,1.)/r)
    delay = r*RATE/SPEED
    i = delay.astype(int)
    # Keep each sub-sample time of flight. Group only the excess atmospheric
    # loss and dispersion within one metre of path length (50% RH).
    air = air_propagation(RATE, 512, .50)
    result = np.zeros(i.max()+514)
    bands = np.rint(r/2).astype(int)
    for band in np.unique(bands):
        selected = bands == band
        at = i[selected]
        start = at.min()
        train = np.zeros(at.max()-start+2)
        frac = delay[selected]-at
        np.add.at(train, at-start, gain[selected]*(1-frac))
        np.add.at(train, at-start+1, gain[selected]*frac)
        impulse = np.fft.irfft(np.exp(-air*r[selected].mean()))
        result[start:start+len(train)+511] += np.convolve(train, impulse)
    return result


def receive(taps, geometry, room):
    xs = [0, geometry["length"], *(h[0] for h in geometry["holes"])]
    if len(xs) != len(FLOW):
        raise ValueError("Missing aperture")
    p = np.zeros(len(taps))
    for col, x in zip(FLOW, xs):
        derivative = np.diff(taps[:,col].astype(float), prepend=0.)*RATE
        p += oaconvolve(derivative, kernel(room, x))[:len(p)]
    return p


def produce(run, room, output, audio_only=False):
    source = json.loads((run/"source.json").read_text())
    for name in ["device.txt","controls.f32","ports.f32","field.f32","rms.f32","run.json"]:
        if not hmac.compare_digest(source[name], digest(run/name)):
            raise ValueError("Mixed or incomplete solve at "+name)
    output.mkdir(parents=True, exist_ok=False)
    geo = json.loads((run/"run.json").read_text())
    taps = np.memmap(run/"ports.f32", mode="r", dtype="<f4").reshape(-1, 22)
    if len(taps) != (geo["notes"][-1][1]+800)*48:
        raise ValueError("Truncated performance")
    p = receive(taps, geo, room)
    peak = np.max(np.abs(p))
    print(run.name, room, len(p), "samples, peak Pa", peak, "rms Pa", p.std(), flush=True)
    if not 0 < peak < FS_PA:
        raise ValueError("Silent, nonfinite or clipping")
    pcm = np.rint(p*(32767/FS_PA)).astype("<i2")
    sound = output/"air.flac"
    raw = source["ports.f32"]
    take = hashlib.sha256(pcm).hexdigest()
    subprocess.run(["ffmpeg","-v","error","-n","-f","s16le","-ar",str(RATE),"-ac","1",
                    "-i","-","-metadata","source="+raw,"-metadata","pcm="+take,
                    "-threads","1",str(sound)], input=pcm.tobytes(), check=True, timeout=90)
    if audio_only:
        return
    frames = len(p)//400
    nodes = geo["cells"]+1
    field = np.fromfile(run/"field.f32", "<f4").reshape(-1, 5+PORTS+nodes)[:frames]
    rms = np.fromfile(run/"rms.f32", "<f4").reshape(frames, nodes)
    # The aperture history and jet displacement samples span the same
    # 1/120 s exposure as each pressure envelope. Never infer motion from MIDI.
    mean = np.empty((frames, len(FLOW)), dtype=np.float32)
    for j, col in enumerate(FLOW):
        q = taps[:frames*400,col].reshape(frames,400)
        mean[:,j] = np.sqrt(np.mean(q*q, axis=1))
    eta = taps[:frames*400,2].reshape(frames,400)[:,::5]
    series = np.column_stack((field, rms, mean, eta))
    scale = np.maximum(np.max(abs(series), axis=0), 1.e-12)/32767
    values = np.rint(series/scale).astype("<i2")
    meta = dict(**geo, hz=120, frames=frames, scale=scale.tolist(), raw=raw, pcm=take,
                controls=source["controls.f32"], field=source["field.f32"],
                rms=source["rms.f32"], room=room, samples=len(p), rate=RATE,
                audio=digest(sound), fullScale=FS_PA)
    header = json.dumps(meta,separators=(",",":")).encode()
    binary = output/"air.bin"
    with binary.open("xb") as f:
        f.write(b"JET1"+struct.pack("<I",len(header))+header)
        values.tofile(f)
    (output/"take.json").write_text(json.dumps(dict(audio=meta["audio"], data=digest(binary),
                                                    pcm=take, controls=meta["controls"])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("room", choices=ROOMS)
    cli.add_argument("output", type=Path)
    cli.add_argument("--audio-only", action="store_true")
    args = cli.parse_args()
    produce(args.run, args.room, args.output, args.audio_only)
