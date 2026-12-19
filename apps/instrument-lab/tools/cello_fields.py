"""Reduce the two existing 48 kHz takes for the studio's acoustic views.

The open D uses a compact source and a pair of discs. The Prelude uses
signed shell velocities and the cavity plug. Both keep three microphones.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy import signal
from scipy.io import wavfile

from cello_receiver import C, LAB, RATE, RHO, accelerance, impacts, spacing
import cello_shell as shell
from cello_alloy import yellow_gold
from cello_prelude import compand


def header(data):
    base = 8+int.from_bytes(data[4:8], "little")
    return base, json.loads(data[8:base])


def pack(path, take, direct, force, listeners, acc, lead):
    # Axisymmetric disc strength before propagation, in Pa m. The two
    # patches in cello_receiver.rocking have equal area and opposite sign.
    gap = spacing()
    velocity_rate = signal.oaconvolve(force, acc)[lead:lead+len(force)]
    strength = velocity_rate * RHO*(gap/2)**2/2
    arrays = [direct, strength, *listeners]
    codes = np.empty((len(force)//4, 5), dtype="i1")
    scales = []
    for i, field in enumerate(arrays):
        down = signal.resample_poly(field, 1, 4)
        scale = float(np.max(np.abs(down)))
        assert np.isfinite(scale) and scale > 0 and len(down) == len(codes)
        scales.append(scale)
        codes[:, i] = np.rint(127*np.sign(down)*np.sqrt(np.abs(down)/scale))
    info = dict(rate=RATE//4, count=len(codes), gap=gap, speed=C, scales=scales,
                take=hashlib.sha256(take).hexdigest())
    meta = json.dumps(info).encode()
    with path.open("xb") as out:
        out.write(b"ACF2"+struct.pack("<I", len(meta))+meta)
        codes.tofile(out)
    print(path.name, len(codes), "samples at", info["rate"], "Hz")


def stroke_field(hits, dest):
    stroke = LAB/"src/cello-stroke.bin"
    raw = stroke.read_bytes()
    acc, lead = accelerance(impacts(hits))
    offset, h = header(raw)
    n = h["count"]
    direct = np.ndarray((n,), "<i2", raw, offset, (32,)).astype(float)*h["scalePa"]/32767
    force = -np.ndarray((n, 4), "<f4", raw, offset+16, (32, 4)).sum(1, dtype=float)
    side = (LAB/"src/cello-rocking.bin").read_bytes()
    assert side[:32] == hashlib.sha256(raw).digest()
    delay = int.from_bytes(side[32:36], "little")
    common = np.pad(direct, (delay, 0))[:n]
    delta = np.frombuffer(side, "<f4", offset=36)
    pack(dest/"cello-air-stroke.bin", raw, direct, force,
         (common-delta, common, common+delta), acc, lead)

def plate_motion(dest, take, forces, model):
    """Low-order normal velocities from the same shell modes and eight loads."""
    body, _, flux, *_ = model
    ids = np.argsort(body[:, 0])[:16]
    # Sum area vectors and volume flux at shared material seams before
    # dividing. Keep the first occurrence order used by plate() in the viewer.
    offset = 0
    pieces = {"top": [], "back": []}
    for name, nodes, tri, outside in shell.geometry(shell.TABLE.read_bytes()):
        if not outside:
            continue
        plate = name.split("-")[0]
        if plate in pieces:
            pieces[plate].append(np.column_stack((nodes[:, :3], shell.patches(nodes, tri),
                                                  flux[offset:offset+len(nodes)][:, ids])))
        offset += len(nodes)
    shapes = []
    for rows in pieces.values():
        data = np.vstack(rows)
        _, first, index = np.unique(data[:, :3], axis=0, return_index=True, return_inverse=True)
        totals = np.zeros((len(first), 3+len(ids)))
        np.add.at(totals, index.ravel(), data[:, 3:])
        area = np.linalg.norm(totals[:, :3], axis=1)
        if np.any(area <= 0):
            raise ValueError("Degenerate plate patch")
        shapes.append((totals[:, 3:]/area[:, None])[np.argsort(first)])

    # Project the recorded reactions at full rate before the velocity
    # recurrence. Low-pass for display only, independently of the audio.
    stride = 32
    velocity = np.empty(((len(forces)+stride-1)//stride, len(ids)), dtype=float)
    for j, i in enumerate(ids):
        mode = body[i]
        impulse = shell.kernels(np.array([[*mode[:2], 1.]]), np.ones((1, 1)), acceleration=False)
        response = signal.oaconvolve(forces @ mode[2:], impulse[0])[:len(forces)]
        velocity[:, j] = signal.resample_poly(response, 1, stride)
    scale = np.max(abs(velocity), axis=0)
    if not np.all((scale > 0) & np.isfinite(scale)):
        raise ValueError("Invalid modal velocity")
    codes = np.rint(127*np.sign(velocity)*np.sqrt(abs(velocity)/scale)).astype("i1")
    info = dict(rate=RATE//stride, count=len(codes), sizes=list(map(len, shapes)),
                hz=(body[ids, 0]/(2*np.pi)).tolist(), take=hashlib.sha256(take).hexdigest())
    meta = json.dumps(info).encode()
    meta += b" "*(-len(meta)%4)
    with (dest/"cello-modes.bin").open("xb") as out:
        out.write(b"PLV1"+struct.pack("<I", len(meta))+meta)
        (np.vstack(shapes)*scale/127**2).astype("<f4").tofile(out)
        codes.tofile(out)


def prelude_probes(take, data):
    """Check the actual loads driving both views against the compact take."""
    base, h = header(take)
    width = {b"BWV8": 27, b"BWV9": 28}.get(take[:4])
    matched = h.get("matchedAir", False)
    # Original BWV9 coupled the extra contact probe to a lined shell.
    # The split ribbon can now be played on the original body as well.
    lined = h.setdefault("lined", width == 28)
    if (not width or not isinstance(matched, bool) or not isinstance(lined, bool)
            or (matched and not lined) or (lined and width != 28)):
        raise ValueError("Unsupported Prelude reduction")
    n = h["count"]
    start = base+2*(n//3)
    if (h["rate"] != RATE//16 or n <= 0 or n%3 or len(h["scales"]) != width or
            len(take) != start+n*width or data.size != n*16*(width+1)):
        raise ValueError("Prelude and raw probes have inconsistent clocks or widths")
    codes = np.frombuffer(take, "i1", offset=start).reshape(n, width)
    raw = data.reshape(-1, width+1)
    # Four tangential reactions followed by four normal ones. Check
    # both scale and sign, before negating the loads for the shell.
    for src, dst in enumerate((3,4,5,6,14,15,16,17), start=3):
        trace = signal.resample_poly(raw[:, src], 1, 16)
        scale = np.max(abs(trace))
        if (not 0 < scale < np.inf or float(scale) != h["scales"][dst] or
                not np.array_equal(compand(trace, scale), codes[:, dst])):
            raise ValueError(f"Bridge reaction {src-3} does not match the performance")
    return h, codes, raw


def bridge_power(raw):
    """Mean watts into each notch per millisecond, in native C G D A order."""
    # The stored reactions act on the strings. The opposite forces do
    # work on the body. Multiply BEFORE reduction so an oscillating pair
    # with zero mean force and velocity can still deliver net work.
    frames = RATE//1000
    loads = raw[:, 3:11].reshape(-1, frames, 2, 4)
    motion = raw[:, 11:19].reshape(loads.shape)
    power = -np.einsum("mtpi,mtpi->mi", loads, motion, dtype=np.float64)/frames
    if not np.isfinite(power).all() or power.sum() <= 0:
        raise ValueError("Expected finite bridge power and positive total work")
    return power.astype("<f4")


def write_power(dest, take, power):
    with (dest/"cello-power.bin").open("xb") as out:
        out.write(b"PWR1"+hashlib.sha256(take).digest())
        power.tofile(out)


def contact_shares(loads, total):
    """C G D A shares at the exact 3 kHz load probes. Zero means separation."""
    if (loads.shape != (len(total), 4) or not np.isfinite(loads).all() or
            (loads < 0).any() or not np.allclose(loads.sum(axis=1), total, atol=0, rtol=3e-7)):
        raise ValueError("String loads do not match the played bow")
    # At most two strings can bear. Quantize the smaller share and give
    # the balance to the larger so that occupied rows sum to exactly 255.
    if np.any(np.count_nonzero(loads, axis=1) > 2):
        raise ValueError("Expected at most two bearing strings")
    share = loads / np.where(total > 0, total, 1)[:, None]
    codes = np.where(loads > 0, np.maximum(1, np.rint(255*share)), 0).astype(int)
    codes[np.arange(len(total)), loads.argmax(axis=1)] += 255*(total > 0)-codes.sum(axis=1)
    return codes.astype("u1")


def write_contacts(dest, run, take, data):
    loads = np.fromfile(run/"contacts.f32", "<f4").reshape(-1, 4)
    shares = contact_shares(loads, data[::16, 1])
    with (dest/"cello-contacts.bin").open("xb") as out:
        out.write(b"BOW1"+hashlib.sha256(take).digest())
        shares.tofile(out)


def prelude_field(basis, run, dest, elements):
    for name in ("cello-modes.bin", "cello-air-prelude.bin", "cello-power.bin"):
        if (dest/name).exists():
            raise FileExistsError(dest/name)
    take = (run/"cello-prelude.bin").read_bytes()
    h, codes3, data = prelude_probes(take, np.memmap(run/"probes.f32", "<f4", mode="r"))
    if "sharedBowOffsetsM" in h:
        write_contacts(dest, run, take, data)
    power = bridge_power(data)
    rate, stereo = wavfile.read(run/"prelude.wav", mmap=True)
    centre_rate, centre = wavfile.read(run/"centre.wav", mmap=True)
    if (rate != RATE or centre_rate != RATE or stereo.shape != (len(data), 2) or
            centre.shape != (len(data),) or stereo.dtype != np.int16 or centre.dtype != np.int16):
        raise ValueError("Expected matching 48 kHz stereo and centre PCM16 recordings")
    wires = np.fromfile(run/"controls.f64", "<f8", count=40, offset=6*8).reshape(4, 10)
    metal = yellow_gold() if h.get("material")=="gold-14k-px0314" else None
    model = shell.modes(basis, wires, elements, metal,
                        lined=h["lined"], matched=h.get("matchedAir", False))
    body, _, _, neck, _ = model
    controls = np.fromfile(run/"controls.f64", "<f8", count=body.size, offset=46*8)
    if len(body) != h["modes"] or not np.array_equal(body.ravel(), controls):
        raise ValueError("The shell reduction differs from the played instrument")
    forces = -data[:, 3:11].astype(float)
    angles = [-75, -45, -22.5, 0, 22.5, 45, 75]
    # Seven one-metre direct paths + volume acceleration of the aperture
    # at 6 kHz. Interleave two 12 kHz microphone frames for the spectrum.
    codes = np.empty((len(data)//8, 14), dtype="i1")
    scales = np.zeros(11)

    def record(i, field):
        down = signal.resample_poly(field, 1, 8 if i < 8 else 4)
        scales[i] = np.max(np.abs(down))
        assert 0 < scales[i] < np.inf
        stream = np.rint(127*np.sign(down)*np.sqrt(np.abs(down)/scales[i]))
        if i < 8:
            codes[:, i] = stream
        else:
            codes[:, i::3] = stream.reshape(-1, 2)

    for i, degrees in enumerate(angles):
        angle = np.deg2rad(degrees)
        direct = shell.microphone(model, forces, angle)
        record(i, direct)
        # Keep the direct wavefront separate from the room microphones.
        if i in (1, 3, 5):
            j = i//2
            pcm = (stereo[:, 0], centre, stereo[:, 1])[j]
            if "room" in h:
                # Recover the receiver pressure from the uncompressed
                # export. Check the channel, gain and clock at every 3 kHz
                # probe before packing the 12 kHz spectrum. Allow ± half
                # a companded step plus the decimator's PCM rounding error.
                field = pcm*(h["scalePa"]/32767)
                x = signal.resample_poly(field, 1, 16)
                q = codes3[:, 7+j].astype(float)
                unit = h["scales"][7+j]/127**2
                error = abs(x-unit*q*abs(q))
                if not np.all(error <= unit*(abs(q)+.25)+2*h["scalePa"]/32767):
                    raise ValueError("Room microphone does not match the performance")
                record(8+j, field)
            else:
                if not np.max(abs(direct*(32767/h["scalePa"])-pcm)) <= .5:
                    raise ValueError("Direct microphone does not match the performance")
                record(8+j, direct)
    strength = shell.response(forces, shell.kernels(body, neck[None, :]))*RHO/(4*np.pi)
    record(7, strength)
    top = [(v, t) for name, v, t, _ in shell.geometry(shell.TABLE.read_bytes()) if name.startswith("top-")]
    openings = []
    end = len(model[1])
    for pts, share in reversed(list(shell.apertures(top))):
        centre = np.average(model[1][end-len(pts):end], axis=0, weights=share)
        openings.append([*centre, share.sum()])
        end -= len(pts)
    info = dict(rate=RATE//4, count=len(data)//4, speed=C, scales=scales.tolist(), angles=angles, openings=openings,
                take=hashlib.sha256(take).hexdigest())
    meta = json.dumps(info).encode()
    plate_motion(dest, take, forces, model)
    with (dest/"cello-air-prelude.bin").open("xb") as out:
        out.write(b"ACF3"+struct.pack("<I", len(meta))+meta)
        codes.tofile(out)
    write_power(dest, take, power)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basis", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--stroke-hits", type=Path, help="Also rebuild the separate open D field")
    parser.add_argument("--dest", type=Path, default=LAB/"src/cello-performance")
    args = parser.parse_args()
    if args.stroke_hits:
        stroke_field(args.stroke_hits, args.dest)
    prelude_field(args.basis, args.run, args.dest, args.elements)
