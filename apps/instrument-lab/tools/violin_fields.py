"""Export Chaconne observations from the take's eight force and velocity pairs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.spatial import ConvexHull

from violin import (BRIDGE, NUT, MESH, RATE, ROOM, SOURCE, SEATS, FULL_SCALE,
                    PressureBank, assembly, bow, concert_kernels, digest, front_pair,
                    hands as plan, instrument, listen, replay_count, shell, wolf_weight)
from cello_alloy import yellow_gold, shielded_effusivity
from violin_player import SCORE, GOLD_OPEN

FRAME = RATE//100
MODES = 12


def surfaces(flux):
    """Combine signed patch fluxes on duplicated plate seams before division."""
    nodes = np.vstack([np.column_stack((n[:, :3], shell.patches(n, t)))
                       for name, n, t, outside in shell.geometry(MESH.table.read_bytes())
                       if outside and name.startswith(("top-", "back-"))])
    _, index = np.unique(nodes[:, :3], axis=0, return_inverse=True)
    index = index.ravel()
    combined = np.zeros((index.max()+1, 3+MODES))
    np.add.at(combined, index, np.column_stack((nodes[:, 3:], flux[:len(nodes), :MODES])))
    area = np.linalg.norm(combined[:, :3], axis=1)
    if not np.all(area > 0):
        raise ValueError("zero area plate")
    return (combined[:, 3:]/area[:, None])[index]


def volume_motion(flux, neck):
    """Signed volume flow per unit modal speed on each radiating surface."""
    start, top = 0, []
    fields = {k: np.zeros(MODES) for k in ("top", "back", "rib")}
    for name, nodes, tri, outside in shell.geometry(MESH.table.read_bytes()):
        if not outside:
            continue
        if name.startswith("top-"):
            top.append((nodes, tri))
        fields[name.split("-")[0]] += flux[start:start+len(nodes), :MODES].sum(axis=0)
        start += len(nodes)
    holes = []
    for points, weights in shell.apertures(top, mesh=MESH):
        centre = np.average(points, axis=0, weights=weights)
        area = flux[start:start+len(points), :MODES].sum(axis=0)
        holes.append(dict(point=centre.tolist(), flow=area.tolist()))
        start += len(points)
    if start != len(flux) or len(holes) != 2:
        raise ValueError("exterior order mismatch")
    np.testing.assert_allclose(np.sum([p["flow"] for p in holes], axis=0),
                               neck[:MODES], atol=1e-12)
    np.testing.assert_allclose(sum(fields.values())+neck[:MODES],
                               flux[:, :MODES].sum(axis=0), atol=1e-12)
    return dict(holes=holes, **{k: v.tolist() for k, v in fields.items()})


def encode(values, scale):
    """Signed square-root codes for the view only. Zero stays exact."""
    x = values/scale
    if not np.isfinite(x).all() or abs(x).max() > 1.00001:
        raise ValueError("probe outside its declared range")
    return np.rint(127*np.sign(x)*np.sqrt(abs(x))).astype("i1")


def edge_states(load, share, near, far):
    """Lossless contact flags before the signed velocity display quantization.

    The solver records the two slips on the most loaded string only.
    Break ties in string order as in play(). Low and high pairs of bits
    mean lifted (0), still (1) or moving (2) at each loaded station.
    """
    def code(bearing, velocity):
        return np.where(bearing, 1+(velocity != 0).astype("u1"), 0)
    active = load.max(axis=1) > 0
    owner = load.argmax(axis=1)
    if not np.all((0 <= share) & (share <= 1)):
        raise ValueError("invalid load fraction")
    return np.where(active, 16*(1+owner)+code(share > 0, near)+4*code(share < 1, far), 0)


# Fractions of a measure choose observation times only. The windows
# are short enough to store every state at native precision on a phone.
CLOSEUPS = [(1, .07), (1, .40), (2, .05), (4, .37), (29, .52), (73, .85),
            (85, .33), (86, .82), (89, .11), (91, .030), (91, .072),
            (121, .44), (133, .17), (157, .38),
            (177, .43), (201, .42), (209, .55), (241, .62), (249, .075), (257, .28)]
WINDOW = 4*FRAME


def cycle_starts(bars):
    out = []
    for bar, fraction in CLOSEUPS:
        if bar < len(bars):
            a, b = bars[bar-1:bar+1]
            start = int((a+(b-a)*fraction)//40)*WINDOW
            out.append((bar, start))
    if len(bars) == 258:
        # The player has released the final D and lifted the bow.
        out.append((257, int((bars[-1]+300)//40)*WINDOW))
    return out


def unisons(bars, snapshots):
    """The G and D notches at two unison notes and in the free decay."""
    if len(bars) != 258:
        return []
    studies = []
    for i, (bar, n) in enumerate(cycle_starts(bars)):
        if bar != 91 and n < bars[-1]*96:
            continue
        entry = snapshots[i]
        # Same columns as the live scope, before byte coding. Preserve
        # extrema within every ten samples for the two thumbnail plots.
        force = entry[:, 1:3].astype(float)
        cells = force.reshape(-1, 10, 2)
        envelope = np.stack((cells.min(axis=1), cells.max(axis=1)), axis=2)
        studies.append(dict(index=i, load=entry[:, 40:42].mean(axis=0, dtype=float).tolist(),
                            rms=np.sqrt((force**2).mean(axis=0)).tolist(),
                            envelope=envelope.transpose(1, 0, 2).round(6).tolist()))
    return studies


def wavefronts(model, histories):
    """Coherent, outgoing pressure on a circle transverse to the neck.

    Use the same signed propagation as the hall, before wall returns.
    The one-metre far-field reference carries its physical time of flight.
    Keep eight extra ms so the display can evaluate distances to 3.6 m.
    """
    from scipy import fft
    n = 2*WINDOW
    waves = np.empty((len(histories), WINDOW+768, 48), "<f4")
    # Only the last 48 ms of the circular convolution are used. Require
    # enough prehistory that wrap-around cannot enter those samples.
    acc = RATE*np.diff(histories, axis=1, prepend=0.)
    spectra = fft.rfft(acc, axis=1)
    for j in range(48):
        a = j*np.pi/24
        h = shell.propagation(model, np.array([np.sin(a), -np.cos(a), 0.]), far=True, rate=RATE)
        if len(h) > WINDOW-768:
            raise ValueError("insufficient wavefront history")
        signal_hz = np.einsum("ijk,jk->ij", spectra, fft.rfft(h, n, axis=0))
        waves[:, :, j] = fft.irfft(signal_hz, axis=1)[:, WINDOW-768:]
        if j == 0:
            first = sum(signal.oaconvolve(x, y)[WINDOW-768:n]
                        for x, y in zip(acc[0].T, h.T, strict=True))
            np.testing.assert_allclose(waves[0, :, 0], first, rtol=1e-6, atol=1e-8)
    if not np.isfinite(waves).all():
        raise ValueError("nonfinite pressure field")
    return waves


def probes(src, body, samples, microphones, bars, bank=None):
    n = (samples+FRAME-1)//FRAME
    frames = np.zeros((n, 18+MODES), "<f4")
    slip = np.zeros((n, FRAME//10), "<f4")
    q = np.zeros((n, len(body)), "<f4")
    mean_square = np.empty_like(q)
    # Every sixteenth solver point, synchronous across all channels.
    # Traction, 4 transverse + 4 inward reactions on the bridge, two
    # slip velocities, near share and three actual microphone pressures.
    scope = np.zeros((samples//16, 15), "<f4")
    tags = np.memmap(src/"edges.bin", "u1", "r")
    if len(tags) != samples:
        raise ValueError("edge clock mismatch")
    cycles = cycle_starts(bars)
    snapshots = np.empty((len(cycles), WINDOW, 44+len(body)), "<f4")
    histories = np.empty((len(cycles), 2*WINDOW, len(body)))
    prior_tile = np.zeros((WINDOW, len(body)))
    edges = np.zeros(samples//16, "u1")
    omega, loss = body[:, :2].T
    w = omega/RATE
    alpha = np.sin(w)*loss/(2*omega)
    gain = alpha/(loss*(1+alpha))
    state = np.zeros((len(body), 2))
    last = np.zeros((len(body), 2))
    # Prewarped trapezoid. q/v = tan(w/2)/omega * (1+z^-1)/(1-z^-1).
    # Use the common second-order denominator to avoid integrating drift.
    step = np.tan(w/2)/omega
    error = 0.
    checksum = hashlib.sha256()
    # Keep complete 40 ms probes inside a single block, including the
    # extra 40 ms of modal history used to draw the travelling wave.
    block = bank.block//FRAME if bank is not None else 300
    with (src/"ports.bin").open("rb") as ports, (src/"contact.bin").open("rb") as contact:
        for j in range(0, n, block):
            size = min(block, n-j)
            target = frames[j:j+size]
            count = min(samples-j*FRAME, size*FRAME)
            raw = np.frombuffer(ports.read(count*29*4), "<f4").reshape(count, 29)
            checksum.update(raw)
            forces = -raw[:, 3:11].astype(float)
            if bank is not None:
                bank.observe(forces)
            load = np.fromfile(contact, "<f4", count//4).reshape(-1, 4)
            np.testing.assert_allclose(load.sum(axis=1), raw[::16, 1], rtol=2e-6, atol=1e-7)
            base = j*FRAME
            scope[base//16:(base+count)//16] = np.column_stack((
                raw[::16, 0], forces[::16], raw[::16, 27], raw[::16, 2],
                np.where(raw[::16, 1] > 0, raw[::16, 28], -1.),
                *(mic[base:base+count:16]*FULL_SCALE for mic in microphones)))
            exact = tags[base:base+count:16]
            edges[base//16:(base+count)//16] = exact
            # A tie may round differently when the larger load is
            # narrowed to f32. Check the edge states independently.
            expected = edge_states(load, raw[::16, 28], raw[::16, 27], raw[::16, 2])
            np.testing.assert_array_equal(exact & 15, expected & 15)
            windows = []
            for snapshot, history, (_, start) in zip(snapshots, histories, cycles, strict=True):
                if base <= start < base+count:
                    assert start+WINDOW <= base+count
                    local = slice(start-base, start-base+WINDOW)
                    windows.append((snapshot, history, local))
                    r = raw[local]
                    snapshot[:, :28] = np.column_stack((
                        r[:, 0], forces[local], r[:, 27], r[:, 2],
                        np.where(r[:, 1] > 0, r[:, 28], -1.),
                        *(m[start:start+WINDOW]*FULL_SCALE for m in microphones),
                        tags[start:start+WINDOW], r[:, 11:19], (r[:, 19:23]+r[:, 23:27])/2))
                    # Four normal loads are sampled at 6 kHz even here.
                    p = (start-base)//16
                    snapshot[:, 40:44] = np.repeat(load[p:p+WINDOW//16], 16, axis=0)
            widths = np.full(size, FRAME)
            widths[-1] -= size*FRAME-count

            def mean(values, step=1):
                return np.add.reduceat(values, np.arange(size)*FRAME//step, axis=0)*step/widths[:, None]

            target[:, 6:10] = mean(load, 16)
            power = forces*raw[:, 11:19]
            target[:, 10:14] = mean(power[:, :4]+power[:, 4:])
            target[:, 14:18] = mean((raw[:, 19:23]+raw[:, 23:27])/2)
            # Signed extremum of each group of ten samples at the far station
            # of the most loaded string. Do not average away brief breakaways.
            v = np.pad(raw[:, 2], (0, size*FRAME-count)).reshape(-1, 10)
            slip[j:j+size] = v[np.arange(len(v)), abs(v).argmax(axis=1)].reshape(size, -1)
            # Reproduce the midpoint recurrence at full rate, including state
            # across blocks. Sample the field at the start of each window.
            velocity = np.empty((size, len(body)))
            for i, mode in enumerate(body):
                # Displacement and velocity share the same two delayed
                # states. Evaluate both numerators at the displayed times.
                y, state[i] = signal.lfilter(
                    [gain[i]],
                    [1., -2*np.cos(w[i])/(1+alpha[i]), (1-alpha[i])/(1+alpha[i])],
                    forces @ mode[2:], zi=state[i])
                prior = np.r_[last[i, 1], y[FRAME-1:count-1:FRAME]]
                older = np.r_[last[i, 0], y[FRAME-2:count-2:FRAME]]
                velocity[:, i] = y[::FRAME]-older
                # The model charges each mode its own outgoing resistance.
                # Apply that same law to every time sample, including those
                # between images. Carry both history terms across tiles.
                speed = y-np.r_[last[i], y[:-2]]
                mean_square[j:j+size, i] = np.add.reduceat(
                    speed**2, np.arange(size)*FRAME)/widths
                q[j:j+size, i] = step[i]*(y[::FRAME]+2*prior+older)
                for snapshot, history, span in windows:
                    history[WINDOW:, i] = speed[span]
                    history[:WINDOW, i] = (prior_tile[:, i] if span.start == 0
                                            else speed[span.start-WINDOW:span.start])
                    if i < MODES:
                        snapshot[:, 28+i] = speed[span]
                    # Include the two samples before the window. Its
                    # first frame has the entire prior motion behind it.
                    segment = np.r_[last[i], y][span.start:span.stop+2]
                    snapshot[:, 44+i] = step[i]*(segment[2:]+2*segment[1:-1]+segment[:-2])
                if len(speed) >= WINDOW:
                    prior_tile[:, i] = speed[-WINDOW:]
                last[i] = y[-2:]
            target[:, 18:] = velocity[:, :MODES]
            error = max(error, abs(velocity @ body[:, 2:]-raw[::FRAME, 11:19]).max())
        if ports.read(1) or contact.read(1):
            raise ValueError("probe overrun")
    print("8-port velocity replay error m/s", error)
    if error > 2e-6:
        raise ValueError("modal reconstruction does not replay the bridge")
    for snapshot, (_, start) in zip(snapshots, cycles, strict=True):
        first = start//FRAME
        np.testing.assert_array_equal(snapshot[::FRAME, 44:], q[first:first+4])
        np.testing.assert_array_equal(snapshot[::FRAME, 28:40], frames[first:first+4, 18:])
        np.testing.assert_array_equal(snapshot[::16, :15], scope[start//16:(start+WINDOW)//16])
    return frames, slip, q, scope, mean_square, edges, snapshots, histories, checksum.hexdigest()


def export(basis, src, dest, steel, elements, gold=False, concert=False):
    if concert and (gold or not steel):
        raise ValueError("Concert requires the solid E")
    order = 32
    observation = {}
    metal = yellow_gold() if gold else None
    wires, _, sections = instrument(steel, metal=metal, concert=concert)
    model = assembly(basis, wires, elements, observation, metal, concert=concert)
    body, _, flux, neck, _ = model
    hands = np.load(src/"hands.npz")
    if (src/"normal-support.txt").read_text().strip() != "rigid fingerboard":
        raise ValueError("wrong normal support")
    position, control = hands["position"], hands["controls"]
    samples = (len(position)-1)*(RATE//1000)
    drive = np.memmap(src/"drive.bin", "<f8", "r")
    if concert:
        # The sleeve is a solver argument, outside the binary force plan.
        sleeve = wolf_weight(wires)
        np.testing.assert_array_equal(hands["sleeve"], sleeve)
    elif "sleeve" in hands:
        raise ValueError("The matched study has an unweighted afterlength")
    np.testing.assert_array_equal(drive[6:46].reshape(4, 10), wires)
    np.testing.assert_array_equal(drive[46:46+body.size].reshape(body.shape), body)
    rows = drive[46+body.size:46+body.size+17*len(position)].reshape(-1, 17)
    np.testing.assert_array_equal(rows[:, 0], position)
    np.testing.assert_array_equal(rows[:, 1:].reshape(control.shape), control)
    # Notes and beats drive the visual score. A different fingering or
    # player revision on the same clock would still play in sync.
    if gold:
        np.testing.assert_array_equal(drive[-11:-7], np.full(4, shielded_effusivity(metal)))
    x, gestures, clock, events = plan(wires, len(hands["bars"])-1, 1., metal, concert)
    for actual, expected in zip((position, control, hands["bars"], hands["notes"]),
                                (x, gestures, clock, events), strict=True):
        np.testing.assert_array_equal(actual, expected)
    del x, gestures
    # Re-observe these exact loads. Refuse a stale take even if the clocks
    # agree. A fresh export can start directly from the mechanical solve.
    microphones, files = [], []
    if concert:
        if replay_count(src, model) != samples:
            raise ValueError("wrong concert clock")
        bank = PressureBank(samples, concert_kernels(model, order))
        # Each block fills the microphone views before the simultaneous
        # pressure and motion samples enter the scope and cycle windows.
        left, _, gallery, box = bank.channels
        fields = probes(src, body, samples, [left, gallery, box], hands["bars"], bank)
        recordings = [bank.finish()[:2].T, gallery, box]
        del bank
    dest.mkdir()
    for seat, name in enumerate(("take", "gallery", "box")):
        wave = src/("room32.wav" if not seat else name+".wav")
        audio = recordings[seat] if concert else listen(src, model, order, seat)
        stereo = concert and seat == 0
        if audio.shape != ((samples, 2) if stereo else (samples,)):
            raise ValueError("pressure clock mismatch")
        if wave.exists():
            rate, saved = wavfile.read(wave, mmap=True)
            if rate != RATE or not np.array_equal(saved, audio):
                raise ValueError("different pressure history")
        else:
            with wave.open("xb") as f:
                wavfile.write(f, RATE, audio)
        if np.max(abs(audio)) >= 1:
            raise ValueError("microphone overload")
        if not concert:
            microphones.append(audio)
        flac = dest/(name+".flac")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "1",
                        "-i", wave, "-c:a", "flac", "-sample_fmt", "s16",
                        "-threads", "1", flac], check=True, timeout=180)
        files.append(digest(flac))
    if not concert:
        fields = probes(src, body, samples, microphones, hands["bars"])
    frames, slip, q, scope, mean_square, edges, cycles, histories, ports_hash = fields
    del fields
    with (dest/"cycles.bin").open("xb") as f:
        for snapshot, wave in zip(cycles, wavefronts(model, histories), strict=True):
            snapshot.tofile(f)
            wave.tofile(f)
    del histories
    frames[:, 0] = position[:-1:10]
    frames[:, 1] = control[:-1:10, 0, 2]
    frames[:, 2:6] = control[:-1:10, :, 0]
    shape = surfaces(flux)
    peak = float(abs(slip).max())
    if not (peak > 0 and np.isfinite(peak) and np.isfinite(frames).all()
            and np.isfinite(shape).all() and np.all(frames[:, 6:10] >= 0)):
        raise ValueError("bad field")
    qscale = np.maximum(1e-22, abs(q).max(axis=0))
    limits = np.maximum(1e-22, abs(scope).max(axis=0))
    # Scales describe codes, never plot limits. Both setups share SI
    # axes in the viewer. Layout is time-major for on-demand pages.
    bridge = observation["bridge"]
    direction = observation["directions"]
    resistance = observation["resistance"]
    mean = resistance.mean(axis=0)
    if not np.all((mean >= 0) & (mean <= body[:, 1])):
        raise ValueError("directional radiation outside modal loss budget")
    watts = mean_square*mean
    widths = np.minimum(FRAME, samples-np.arange(len(frames))*FRAME)
    energy = widths @ watts.sum(axis=1)/RATE
    work = widths @ frames[:, 10:14].sum(axis=1)/RATE
    print("radiated J", energy, "bridge work J", work)
    if not 0 < energy <= work:
        raise ValueError("radiation exceeds bridge work")
    directivity = resistance/np.maximum(mean, 1e-30)
    peak_watts = np.maximum(1e-30, watts.max(axis=0))
    levels = np.rint(255*(watts/peak_watts)**.25).astype("u1")
    recovered = (levels/255.)**4*peak_watts
    if abs(widths @ recovered.sum(axis=1)/RATE-energy) > .01*energy:
        raise ValueError("excessive energy error in radiation display")
    meta = dict(audio=files[0], gallery=files[1], box=files[2],
                cycles=cycle_starts(hands["bars"]), windows=digest(dest/"cycles.bin"),
                unisons=unisons(hands["bars"], cycles),
                edges=digest(src/"edges.bin"), geometry=digest(MESH.table), basis=digest(basis),
                board=True, volume=volume_motion(flux, neck),
                directions=direction.tolist(), hull=ConvexHull(direction).simplices.tolist(),
                watts=peak_watts.tolist(), frequencies=(body[:, 0]/(2*np.pi)).tolist(),
                radiated=energy, work=work,
                score=digest(SCORE), drive=digest(src/"drive.bin"), ports=ports_hash,
                contacts=digest(src/"contact.bin"), modes=len(body), nodes=bridge.shape[1],
                limits=limits.tolist(), qscale=qscale.tolist(), notes=hands["notes"].tolist(),
                room=ROOM, source=SOURCE, seats=SEATS, scale=FULL_SCALE,
                hands=hashlib.sha256(rows).hexdigest(),
                bars=hands["bars"].tolist(), hz=(body[:MODES, 0]/(2*np.pi)).tolist(),
                samples=samples, rate=RATE, vertices=len(shape), slipPeak=peak,
                nut=NUT.tolist(), bridge=BRIDGE.tolist(), station=wires[:, 6].tolist(),
                hair=bow(wires)[1][0], radii=[s[1] for s in sections], steel=steel, order=order)
    if concert:
        pair = front_pair()
        meta.update(concert=True, sleeve=dict(string=sleeve[0], distance=sleeve[1], mass=sleeve[2]),
                    front="ortf", seats=[pair[0][0].tolist(), *SEATS[1:]],
                    capsules=[dict(point=p.tolist(), axis=a.tolist()) for p, a in pair],
                    bridgeSections=digest(MESH.table.parent/"bridge-sections.tsv"),
                    bridgeSilhouette=digest(MESH.table.parent/"bridge-silhouette.tsv"),
                    cavityHz=5000)
    if gold:
        # Compare a specific pair of measured volumes. Avoid claiming a
        # mass for unsegmented fittings or treating shell quadrature as CT.
        plates = sum(float(row.split()[1]) for row in
                     (MESH.table.parent/"part-volumes.tsv").read_text().splitlines()[2:]
                     if row.split()[0] in {"top-plate", "back-plate"})*1e-9
        meta.update(material=sections[0][0], tuning=GOLD_OPEN, density=metal.density,
                    plateKg=metal.density*plates, proofMPa=metal.proof/1e6,
                    stressMPa=(metal.density*wires[:, 1]/wires[:, 2]/1e6).tolist())
    data = json.dumps(meta).encode()
    data += b" "*(-len(data) % 4)
    with (dest/"field.bin").open("xb") as out:
        out.write(b"VIO5"+struct.pack("<I", len(data))+data)
        shape.astype("<f4").tofile(out)
        frames.tofile(out)
        bridge.astype("<f4").tofile(out)
        encode(q, qscale).tofile(out)
        encode(slip, peak).tofile(out)
        directivity.astype("<f4").tofile(out)
        levels.tofile(out)
    with (dest/"scope.bin").open("xb") as out:
        out.write(hashlib.sha256((dest/"field.bin").read_bytes()).digest())
        # Append one unsigned state byte to each 15-channel record.
        for j in range(0, len(edges), 48000):
            stop = j+48000
            codes = encode(scope[j:stop], limits).view("u1")
            np.column_stack((codes, edges[j:stop])).tofile(out)
    print("export", meta["audio"], len(frames), "frames", "peak slip", peak,
          "work", frames[:, 10:14].sum()/100)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("basis", "src", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--steel", action="store_true")
    p.add_argument("--gold", action="store_true")
    p.add_argument("--concert", action="store_true")
    p.add_argument("--elements", type=Path, default=os.environ.get("BEAM_ELEMENTS"))
    args = p.parse_args()
    export(args.basis, args.src, args.dest, args.steel, args.elements, args.gold, args.concert)
