"""Read-only probes for the double bass, all in the clock of the selected take.

The membrane and bridge use the same translations as the body solve.
At the air probes, the one-metre plane precedes all room reflections.
Only the visitor's visual channels are reduced here. Audio is untouched.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import double_bass as bass
from double_bass_player import DETAIL, ORIGIN, RATE
from double_bass_recital import PAGE, SECONDS, load_body, load_seat, pack, rows, store_seat
from modal_response import AIR, MotionSampler, ReceiverPlan, kernels, propagation
from radiating_surface import normal_modes, patch_fluxes, radiated_power

ANGLES = np.arange(-90, 91, 15)
BEAMS = [f"front{a}" for a in ANGLES] + ["apertures"]
RAY_RATE = 8000
PLATE_MODES = 32
PLATE_RATE = 2000
BRIDGE_RATE = 100


def projections(project):
    """One transfer per direct ray, reusable across takes of the same body."""
    model = load_body(project/"body.npz")
    body, xyz, flux, neck, _ = model
    angles = np.radians(ANGLES)
    for index, key in enumerate(BEAMS):
        path = project/(key+".npz")
        if path.exists():
            continue
        if key == "apertures":
            # Retain retardation even when observing just the two
            # openings. Both lie at the front of the instrument.
            mesh = bass.shell.geometry(bass.TABLE.read_bytes())
            start = sum(len(n) for _, n, _, outside in mesh if outside)
            apertures = flux[start:]
            np.testing.assert_allclose(apertures.sum(axis=0), neck, atol=1e-12)
            incident = propagation((body, xyz[start:], apertures, neck),
                                   np.array([0., -1., 0.]), far=True)
        else:
            a = angles[index]
            incident = propagation(model, np.array([np.sin(a), -np.cos(a), 0.]), far=True)
        response = kernels(body, incident, split=12*RATE)
        store_seat(path, response)
        print(key, len(response.decay), "free tails", flush=True)



def signed(data):
    """16-bit signed square-root codes, one physical unit per channel."""
    if not np.isfinite(data).all() or data.ndim != 2:
        raise ValueError("Invalid observation")
    peak = np.maximum(np.max(np.abs(data), axis=0), 1e-30)
    quant = np.rint(np.sign(data)*32767*np.sqrt(np.abs(data)/peak)).astype("<i2")
    return (peak/32767**2).astype("<f4").tobytes()+quant.T.tobytes()


def direct(project, dest, force):
    """Band-limit the continuous propagations before splitting for transport."""
    n = len(force)
    pressure = np.empty((n*RAY_RATE//RATE, len(BEAMS)), "<f4")
    # Bound FFT scratch even when the free ring lasts several minutes.
    plan = ReceiverPlan(5*RATE, 1.)
    for j, key in enumerate(BEAMS):
        bank = plan(n, [load_seat(project/(key+".npz"))])
        for i in range(0,n,plan.block):
            bank.observe(force[i:i+plan.block].astype(float))
        pressure[:, j] = resample_poly(bank.finish()[0], 1, RATE//RAY_RATE)
        print(key, np.abs(pressure[:, j]).max(), "Pa", flush=True)
        del bank
    # Include 40 ms on either side for retardation and RMS windows.
    guard = RAY_RATE//25
    data = np.pad(pressure, ((guard,guard),(0,0)))
    count = PAGE*RAY_RATE
    for k, start in enumerate(range(0,len(pressure),count)):
        pack(dest/f"air{k}.gz", signed(data[start:start+count+guard*2]))


def shapes(src, order):
    geometry = list(bass.shell.geometry(bass.TABLE.read_bytes()))
    xyz = src["xyz"]
    # Check both order and origin before painting any measured displacement.
    offsets = [nodes[:, :3]-xyz[idx] for _,nodes,_,idx in
               patch_fluxes(geometry,np.arange(len(xyz)))]
    if np.ptp(np.vstack(offsets),axis=0).max() > 1e-6:
        raise ValueError("Mesh order differs from the played body")
    patches = list(patch_fluxes(geometry, src["flux"][:,order]))
    faces = [normal_modes((p,t,v) for name,p,t,v in patches if name.startswith(plate))
             for plate in ("top-","back-")]
    return faces, offsets[0][0]


def mechanics(project, dest, force):
    with np.load(project/"body.npz",allow_pickle=False) as src:
        body, resistance = src["body"],src["resistance"]
        bridge = src["bridge"]
        if bridge.shape[0] != len(body):
            raise ValueError("Bridge does not share the body modes")
        order = np.argsort(body[:,0])[:PLATE_MODES]
        plates, origin = shapes(src,order)
        pack(dest/"plates.gz", np.vstack(plates).astype("<f4").tobytes())
        pack(dest/"bridge.gz", bridge.astype("<f4").tobytes())
    # Mass-normalized displacement coordinates can drive all three bridge
    # translations. Retain every mode at each snapshot. For the plate
    # field, keep a faster scan of the lower band for signed playback.
    sampler = MotionSampler(body,RATE)
    low = MotionSampler(body[order],RATE)
    width = PAGE*RATE
    stride = RATE//BRIDGE_RATE
    power = []
    for j,start in enumerate(range(0,len(force),width)):
        f = force[start:start+width].astype(float)
        q,_,square,_ = sampler.sample(f,stride)
        watts,_ = radiated_power(square,resistance,body[:,1])
        power.append(watts.sum(axis=1))
        pack(dest/f"flex{j}.gz", signed(q))
        _,v,_,_ = low.sample(f,RATE//PLATE_RATE)
        if j:
            # Preserve a trailing 24 ms observation across page changes.
            v = np.concatenate((tail,v))
        else:
            v = np.pad(v, ((PLATE_RATE*24//1000,0),(0,0)))
        tail = v[-(PLATE_RATE*24//1000):].copy()
        pack(dest/f"motion{j}.gz", signed(v))
        if j%10 == 0:
            print("mechanics", start//RATE, "s", flush=True)
    p = np.concatenate(power)
    pack(dest/"radiation.gz",p.astype("<f4").tobytes())
    print("Outgoing diagonal estimate", p.sum()/BRIDGE_RATE, "J", flush=True)
    return dict(plates=list(map(len,plates)), hz=(body[order,0]/(2*np.pi)).tolist(),
                nodes=bridge.shape[1], modes=len(body), plateRate=PLATE_RATE,
                flexRate=BRIDGE_RATE, airRate=RAY_RATE, angles=ANGLES.tolist(),
                c=AIR.speed, origin=origin.tolist())



def touches(values,start,step):
    """Engagement and separation of the passing pad, in 96 kHz ticks."""
    contact = (values[:,6:64:16]!=0) | (values[:,7:64:16]!=0)
    return [list(map(int, start+step*np.flatnonzero(np.diff(row,prepend=False))))
            for row in contact.T]


def contact(dest, take):
    probes = rows(take,"meters.f32",80,1000)
    work = rows(take,"work.f32",20,1000)
    totals = work.sum(axis=0,dtype=float)*.001
    if not np.isfinite(totals).all() or totals[:8].sum() <= 0:
        raise ValueError("Invalid total work")
    print("Into bridge", totals[:8].sum(), "J", flush=True)
    for j,t in enumerate(range(0,SECONDS,PAGE)):
        section = slice(t*1000,(t+PAGE)*1000)
        pack(dest/f"power{j}.gz",work[section].T.tobytes())
        pack(dest/f"load{j}.gz",probes[section].T.tobytes())

    # The offsets come from the actual scope commands. Compare the detail
    # against gauges in the independent 1 ms stream before linking a lens.
    changes = []
    for line in (take/"played.txt").read_text().splitlines():
        words = line.split()
        if len(words) >= 3 and words[1]=="scope":
            changes.append((int(words[0])*2,int(float(words[2]))))
    expected = [(2*round((t-ORIGIN)*RATE),1-i) for window in DETAIL for i,t in enumerate(window)]
    if changes != expected:
        raise ValueError("Contact windows do not belong to this take")
    raw = np.memmap(take/"detail.f32",mode="r",dtype="<f4").reshape(-1,80)
    cursor = 0
    tiles = []
    fingers = touches(probes,0,96)
    for (a,_),(b,_) in zip(changes[::2],changes[1::2],strict=True):
        # These windows reach into the air on both sides of a brush.
        # Do not label the edge of a recording as a touch or release.
        fine = raw[cursor:cursor+b-a]
        timing = touches(fine,a,1)
        for i,events in enumerate(timing):
            if len(events)%2 or events and events[0]==a:
                raise ValueError(f"Pad pressed across window edge at {a}")
            fingers[i] = sorted(events + [t for t in fingers[i] if not a<=t<b])
        # Each file covers at most 100 ms to bound a seek on mobile.
        for left in range(a,b,9600):
            right = min(left+9600,b)
            sample = raw[cursor:cursor+right-left]
            np.testing.assert_array_equal(sample[(-left)%96::96],
                                          probes[(left+95)//96:(right+95)//96])
            pack(dest/f"detail{len(tiles)}.gz",sample.T.tobytes())
            tiles.append([left,right])
            cursor += len(sample)
    if cursor != len(raw):
        raise ValueError("Unclaimed mechanical samples")
    return dict(tiles=tiles,contacts=fingers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("task",choices=["project","air","body","contact"])
    parser.add_argument("take",nargs="?",type=Path)
    parser.add_argument("dest",nargs="?",type=Path)
    args = parser.parse_args()
    if args.task=="project":
        projections(args.project)
        return
    if args.take is None or args.dest is None:
        parser.error("Expected take and output directories")
    args.dest.mkdir(exist_ok=True)
    force = rows(args.take,"forces.f32",8,RATE)
    if args.task=="air":
        direct(args.project,args.dest,force)
        return
    if args.task=="body":
        data = mechanics(args.project,args.dest,force)
    else:
        data = contact(args.dest,args.take)
    with (args.dest/(args.task+".json")).open("x") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))


if __name__ == "__main__":
    main()
