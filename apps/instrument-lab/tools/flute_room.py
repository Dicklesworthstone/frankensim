"""Observer and synchronized probe export for a moving-port solve, off line."""
import argparse
import hashlib
import hmac
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import oaconvolve, resample_poly
from room_boundary import air_propagation, diffuse_wall, paths
from flute_allemande import FS_PA, RATE, PORTS, digest, sheet_text, metal_card

# Assumed shoeboxes. Dimensions in metres, mouth origin, absorption and
# specular order. The same listener position in every room.
ROOMS = {
    "studio": ([4.8, 6.2, 3.1], [1.91, 2.23, 1.54], .36, 22),
    "rehearsal": ([6.1, 9.1, 4.2], [2.38, 3.1, 1.54], .36, 28),
    "recital": ([8.6, 12.7, 5.7], [3.65, 2.55, 1.54], .19, 36),
    "cardioid": ([8.6, 12.7, 5.7], [3.65, 2.55, 1.54], .19, 36),
    "salon": ([7.2, 10.8, 4.5], [3.1, 3.4, 1.56], .30, 32),
    "gallery": ([11.6, 16.7, 7.8], [4.8, 4.6, 1.56], .12, 50),
}
# Same receiver, order zero. Suppress all image sources upstream.
ROOMS["direct"] = (*ROOMS["salon"][:3], 0)
ROOMS["free"] = (*ROOMS["gallery"][:3], 0)
FLOW = [1, *range(5, 6+PORTS)]
SPEED, RHO = 343.233814, 1.20410543


def kernel(room, x, angle=0):
    size, origin, absorption, order = ROOMS[room]
    axis = np.arange(-order, order+1)
    cells = np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3)
    cells = cells[abs(cells).sum(axis=1) <= order]
    theta = np.deg2rad(angle)
    distance = 1. if room in ("salon","direct") else 1.524
    listener = np.array(origin)+distance*np.array([np.sin(theta),np.cos(theta),0.])
    delta = cells*size + np.where(cells%2, size-listener, listener) - origin - [x, 0., 0.]
    r = np.linalg.norm(delta, axis=1)
    wall = diffuse_wall(absorption)
    reflection = paths(cells, delta, [(wall, wall)]*2 + [(diffuse_wall(.10), wall)])
    gain = reflection * RHO/(4*np.pi*r)
    if room in ("gallery", "free"):
        # Cardioids aimed individually at the lip plate. Unfolding
        # reflects their axes along with their positions in each cell.
        cosine = (delta[:,0]*np.where(cells[:,0]%2,-1.,1.)*np.sin(theta) +
                  delta[:,1]*np.where(cells[:,1]%2,-1.,1.)*np.cos(theta))/r
        gain *= .5*(1+cosine)
    elif room == "cardioid":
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


def receive(taps, geometry, room, angle=0, intake=None):
    xs = [0, geometry["length"], *(h[0] for h in geometry["holes"])]
    if len(xs) != len(FLOW):
        raise ValueError("Missing aperture")
    p = np.zeros(len(taps))
    sources = [(taps[:,col],x) for col,x in zip(FLOW,xs)]
    if intake is not None:
        sources.append((intake, -.008))  # lip aperture next to the riser
    for flux, x in sources:
        derivative = np.diff(flux.astype(float), prepend=0.)*RATE
        p += oaconvolve(derivative, kernel(room, x, angle))[:len(p)]
    return p


def observe(output, name, taps, geo, room, angle, raw, intake=None):
    # A spaced pair on the same circle. Each capsule
    # sees its own path lengths from every emitting port. No pan law.
    # The gallery pair sits toward the foot to hear the lower vents.
    # Keep the same two positions on switching to direct propagation.
    angles = [angle]
    if angle == 0:
        if room in ("gallery","free"):
            angles = [28,34]
        elif room in ("salon","direct"):
            angles = [-5,5]
    p = np.column_stack([receive(taps,geo,room,a,intake) for a in angles])
    peak = np.max(np.abs(p))
    print(room, angle, len(p), "samples, peak Pa", peak, "rms Pa", p.std(), flush=True)
    if not 0 < peak < FS_PA:
        raise ValueError("Silent, nonfinite or clipping")
    pcm = np.rint(p*(32767/FS_PA)).astype("<i2")
    take = hashlib.sha256(pcm).hexdigest()
    sound = output/name
    subprocess.run(["ffmpeg","-v","error","-n","-f","s16le","-ar",str(RATE),"-ac",str(len(angles)),
                    "-i","-","-metadata","source="+raw,"-metadata","pcm="+take,
                    "-threads","1",str(sound)], input=pcm.tobytes(), check=True, timeout=90)
    return dict(audio=digest(sound),pcm=take,angle=angle,angles=angles,name=name)


def playback(run, taps, frames):
    """Continuous probes for view changes that must never wait for a close-up."""
    samples = np.fromfile(run/"live.f32", "<f4").reshape(frames, 104)
    if not np.isfinite(samples).all():
        raise ValueError("Invalid live exposure")
    # Five mean powers, 33 point velocities and two 33-station RMS maps.
    scale = np.maximum(1.e-15, np.max(abs(samples), axis=0))/32767
    values = np.rint(samples/scale).astype("<i2")
    # One image every four exposures. At 9.6 kHz, 84 samples cover the
    # longest path across the map (2.88 m). Filter the 48 kHz first
    # differences before decimation, preserving their original units.
    ends = np.arange(0, frames, 4)*80
    indices = ends[:,None] + np.arange(-83,1)
    rays = np.empty((len(ends), len(FLOW), 84), "<f4")
    for j, col in enumerate(FLOW):
        diff = np.diff(taps[:,col], prepend=np.float32(0))
        rays[:,j] = resample_poly(diff, 1, 5)[indices.clip(min=0)]
    rays[0,:,:-1] = 0
    # Same signed square-root code as the microscope, one scale per map.
    peak = np.maximum(1.e-15, abs(rays).max(axis=(1,2))).astype("<f4")
    codes = np.rint(127*np.sign(rays)*np.sqrt(abs(rays)/peak[:,None,None])).astype("i1")
    return scale.tolist(), values.tobytes()+peak.tobytes()+codes.tobytes()


def produce(run, room, output, audio_only=False):
    source = json.loads((run/"source.json").read_text())
    for name in ["device.txt","controls.f32","ports.f32","field.f32","rms.f32","run.json","scope.f32","windows.txt"]:
        if not hmac.compare_digest(source[name], digest(run/name)):
            raise ValueError("Mixed or incomplete solve at "+name)
    geo = json.loads((run/"run.json").read_text())
    if "metal" in geo:
        for name in ("sheet.txt", "motion.f32", "live.f32"):
            if source[name] != digest(run/name):
                raise ValueError("Mixed wall solve")
        stock = geo["metal"]
        alloy = "gold" if stock["card"] == "gold-14k-px0314" else "silver"
        if stock != metal_card(alloy, geo) or sheet_text(stock) != (run/"sheet.txt").read_text():
            raise ValueError("Wrong material for these fields")
    intake = None
    if not geo["study"]:
        for name in ("tract.txt","suction.f32","intake.f32"):
            if source[name] != digest(run/name):
                raise ValueError("Mixed respiration solve")
        intake = np.memmap(run/"intake.f32", mode="r", dtype="<f4")
        geo.update(intake=source["intake.f32"],suction=source["suction.f32"])
    if source["axial.f32"] != digest(run/"axial.f32"):
        raise ValueError("Mixed velocity field")
    geo["axial"] = source["axial.f32"]
    if geo["substeps"] != 4 or source["flight.f32"] != digest(run/"flight.f32"):
        raise ValueError("Need the four jet steps of this solve")
    geo["flight"] = source["flight.f32"]
    output.mkdir(parents=True, exist_ok=False)
    taps = np.memmap(run/"ports.f32", mode="r", dtype="<f4").reshape(-1, 22)
    if len(taps) != (17600 if geo["study"] else geo["notes"][-1][1]+2600)*48:
        raise ValueError("Truncated performance")
    raw = source["ports.f32"]
    if intake is not None:
        if len(intake) != len(taps):
            raise ValueError("Truncated respiration")
        raw = hashlib.sha256((raw+geo["intake"]).encode()).hexdigest()
    centre = observe(output,"air.flac",taps,geo,room,0,raw,intake)
    if audio_only:
        return
    frames = len(taps)//400
    nodes = geo["cells"]+1
    field = np.fromfile(run/"field.f32", "<f4").reshape(-1, 5+PORTS+nodes)[:frames]
    rms = np.fromfile(run/"rms.f32", "<f4").reshape(frames, nodes)
    # The aperture history and jet displacement samples span the same
    # 1/120 s exposure as each pressure envelope. Never infer motion from MIDI.
    mean = np.empty((frames, len(FLOW)), dtype=np.float32)
    for j, col in enumerate(FLOW):
        q = taps[:frames*400,col].reshape(frames,400)
        mean[:,j] = np.sqrt(np.mean(q*q, axis=1))
    # 9.6 kHz point probes, not audio. For the octave sweep measure
    # the dominant mouth-flow line independently of any pitch command.
    history = [taps[:frames*400,j].reshape(frames,400)[:,::5] for j in (2,1,3)]
    # Outward lip flux is negative during inspiration. Retain the sign
    # even for short reversals. Use m³/s on both sides of the ledger.
    inhaled = np.zeros(frames) if intake is None else intake[:frames*400].reshape(-1,400).mean(axis=1)
    series = np.column_stack((field,rms,inhaled,mean,*history))
    if "metal" in geo:
        # Signed samples synchronous with field.f32, not an envelope or
        # an inference from the pressure. The covers move much farther.
        moving = np.fromfile(run/"motion.f32","<f4").reshape(-1,nodes+PORTS)[:frames]
        if moving.shape[0] != frames or not np.isfinite(moving).all():
            raise ValueError("Truncated or invalid shell")
        stock["tubePeak"] = float(np.max(abs(moving[:,:nodes])))
        stock["coverPeak"] = float(np.max(abs(moving[:,nodes:])))
        # Thin ring hoop stress and clamped plate edge stress at the
        # recorded instants. This is not a guarantee between samples.
        hoop = np.abs(moving[:,:nodes]).max(axis=0)*stock["young"]/geo["bore"]
        flex = np.abs(moving[:,nodes:]).max(axis=0)*12*stock["young"]*stock["gauge"]/(
            (1-stock["poisson"]**2)*np.square(np.asarray(geo["holes"])[:,1]))
        stock["stressPa"] = float(max(hoop.max(), flex.max()))
        if alloy == "gold":
            from cello_alloy import yellow_gold
            if stock["stressPa"] >= yellow_gold().proof:
                raise ValueError("Gold sheet exceeds estimated elastic limit")
        series = np.column_stack((series,moving[:,:nodes:4],moving[:,nodes:]))
    scale = np.maximum(np.max(abs(series),axis=0),1.e-12)/32767
    values = np.rint(series/scale).astype("<i2")
    if geo["study"]:
        pitch = []
        for at in geo["windows"]:
            clip = taps[at*48:(at+80)*48,1].astype(float)
            mag = abs(np.fft.rfft(clip*np.hanning(len(clip)),48000))
            pitch.append(100+int(mag[100:].argmax()) if clip.std()>1e-6 else 0)
        geo["pitch"] = pitch
    mics = [centre]
    for angle,name in ((-45,'head.flac'),(45,'foot.flac')):
        mics.append(observe(output,name,taps,geo,room,angle,raw,intake))
    if room in ("salon","gallery") and "metal" in geo:
        free = "free" if room=="gallery" else "direct"
        mics.append(observe(output,"direct.flac",taps,geo,free,0,raw,intake))
    pages = microscope(run,geo,taps,output)
    meta = dict(**geo,hz=120,frames=frames,scale=scale.tolist(),raw=raw,pcm=centre['pcm'],
                controls=source["controls.f32"],field=source["field.f32"],mics=mics,pages=pages,
                rms=source["rms.f32"],room=room,samples=len(taps),rate=RATE,
                audio=centre['audio'],fullScale=FS_PA)
    extra = b""
    if "metal" in geo:
        meta.update(sheet=source["sheet.txt"],motion=source["motion.f32"])
        meta["playback"], extra = playback(run, taps, frames)
    header = json.dumps(meta,separators=(",",":")).encode()
    binary = output/"air.bin"
    with binary.open("xb") as f:
        f.write((b"JET5" if "metal" in geo else b"JET2")+struct.pack("<I",len(header))+header)
        values.tofile(f)
        f.write(extra)
    binding = dict(audio=meta["audio"],data=digest(binary), pcm=meta["pcm"],
                   controls=meta["controls"],pages=pages,mics=mics)
    if "metal" in geo:
        binding.update(card=stock["card"], sheet=source["sheet.txt"], motion=source["motion.f32"])
    (output/"take.json").write_text(json.dumps(binding))


def microscope(run,geo,taps,output):
    """Two time lenses per note. Preserve sign and publish actual units.

    48 kHz, 1152 instants per window, with 192 kHz jet histories.
    Per-window square-root coding
    gives a maximum absolute error of 0.79% of each group's peak.
    Store source control knots separately, without quantization.
    """
    import gzip
    starts = np.asarray(geo['windows'])
    if not np.array_equal(starts,np.loadtxt(run/"windows.txt",dtype=int,ndmin=1)):
        raise ValueError("Microscope window mismatch")
    scope = np.memmap(run/"scope.f32",mode="r",dtype="<f4").reshape(len(starts),1152,51)
    axial = np.memmap(run/"axial.f32",mode="r",dtype="<f4").reshape(len(starts),1152,33)
    flight = np.memmap(run/"flight.f32",mode="r",dtype="<f4").reshape(len(starts),1152,39)
    controls = np.fromfile(run/"controls.f32","<f4").reshape(-1,21)
    pages = []
    for begin in range(0,len(starts),32):
        slots = starts[begin:begin+32]
        samples = slots[:,None]*48+np.arange(1152)
        field = scope[begin:begin+len(slots)]
        # The final jet station must be the actual labium history.
        if not np.array_equal(field[:,:,45],taps[samples,2]):
            raise ValueError("Wrong convected jet history")
        window = slice(begin,begin+len(slots))
        probes = np.concatenate([field,taps[samples][:,:,[*FLOW,3,4]],axial[window],flight[window]],axis=2)
        # Scale spatial groups together across the entire exposure so
        # images retain actual nodal contrasts and the power balance.
        scales = np.empty((len(slots),143),"<f4")
        for lo,hi in [(0,33),(33,46),(46,51),(51,69),(69,70),(70,71),(71,104),(104,143)]:
            scales[:,lo:hi] = np.maximum(1e-15,abs(probes[:,:,lo:hi]).max(axis=(1,2)))[:,None]
        # One scale across the four phases prevents a periodic
        # quantization change on an otherwise steady jet.
        scales[:,33:46] = scales[:,104:] = np.maximum(scales[:,33],scales[:,104])[:,None]
        scaled = probes/scales[:,None,:]
        values = np.rint(127*np.sign(scaled)*np.sqrt(abs(scaled))).astype("i1")
        knots = controls[slots[:,None]+np.arange(25)]
        # Transpose for spatial / temporal locality during lossless packing.
        data = scales.tobytes()+knots.tobytes()+values.transpose(0,2,1).tobytes()
        path = output/("lens-%02d.bin" % len(pages))
        path.write_bytes(gzip.compress(data,compresslevel=2,mtime=0))
        pages.append(dict(name=path.name,sha=digest(path),count=len(slots)))
    return pages


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("room", choices=ROOMS)
    cli.add_argument("output", type=Path)
    cli.add_argument("--audio-only", action="store_true")
    args = cli.parse_args()
    produce(args.run, args.room, args.output, args.audio_only)
