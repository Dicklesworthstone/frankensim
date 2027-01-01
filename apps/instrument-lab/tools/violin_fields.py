"""Export Chaconne observations from the take's eight force and velocity pairs."""
import argparse
from dataclasses import replace
import hashlib
import hmac
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
from scipy.io import wavfile
from scipy.spatial import ConvexHull

from violin import (BRIDGE, NUT, MESH, RATE, ROOM, SOURCE, SEATS, FULL_SCALE,
                    PressureBank, assembly, bow, concert_kernels, digest,
                    hands as plan, instrument, listen, recital_card, replay_count, shell, wolf_weight)
from cello_alloy import yellow_gold, shielded_effusivity
from violin_player import SCORE, GOLD_OPEN
from modal_response import MotionSampler, outgoing_field
from radiating_surface import integrated_flows, normal_modes, patch_fluxes, radiated_power

FRAME = RATE//100
MODES = 12


def surfaces(flux, mesh=MESH):
    parts = patch_fluxes(shell.geometry(mesh.table.read_bytes()), flux[:, :MODES])
    return normal_modes(((n, t, f) for name, n, t, f in parts if name.startswith(("top-", "back-"))),
                        repeated=True)


def volume_motion(flux, neck, mesh=MESH):
    parts = list(patch_fluxes(shell.geometry(mesh.table.read_bytes()), flux[:, :MODES]))
    top = [(n, t) for name, n, t, _ in parts if name.startswith("top-")]
    groups = [(name.split("-")[0], f) for name, _, _, f in parts]
    fields, vents = integrated_flows(groups, shell.apertures(top, mesh=mesh),
                                     flux[:, :MODES], neck[:MODES])
    if len(vents) != 2 or set(fields) != {"top", "back", "rib"}:
        raise ValueError("exterior order mismatch")
    holes = [dict(point=p.tolist(), flow=f.tolist()) for p, f in vents]
    return dict(holes=holes, **{k: fields[k].tolist() for k in ("top", "back", "rib")})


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
    """Pressure around the neck axis, with 8 ms for travel out to 3.6 m."""
    rays = [[np.sin(a), -np.cos(a), 0.] for a in (j*np.pi/24 for j in range(48))]
    return outgoing_field(model, histories, rays, RATE, WINDOW+768)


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
    if any(start < 0 or start+WINDOW > samples for _, start in cycles):
        raise ValueError("Observation window outside the recorded performance")
    snapshots = np.empty((len(cycles), WINDOW, 44+len(body)), "<f4")
    histories = np.empty((len(cycles), 2*WINDOW, len(body)))
    sampler = MotionSampler(body, RATE, WINDOW)
    edges = np.zeros(samples//16, "u1")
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
            offsets = [span.start for _, _, span in windows]
            q[j:j+size], velocity, mean_square[j:j+size], captures = sampler.sample(
                forces, FRAME, offsets)
            for (snapshot, history, _), (position, trace) in zip(windows, captures, strict=True):
                history[:] = trace
                snapshot[:, 28:28+MODES] = trace[WINDOW:, :MODES]
                snapshot[:, 44:] = position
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


def export(basis, src, dest, steel, elements, gold=False, concert=False, *, recoil=False,
           performer=None, plates=None):
    if concert and (gold or not steel):
        raise ValueError("Concert requires the solid E")
    order = 32
    observation = {}
    metal = yellow_gold() if gold else None
    wires, _, sections = instrument(steel, metal=metal, concert=concert)
    hands = np.load(src/"hands.npz")
    model = assembly(basis, wires, elements, observation, metal, concert=concert, recoil=recoil,
                     plates=plates, seated=bool(hands.get("seated", False)))
    mesh = replace(MESH, table=plates) if plates is not None else MESH
    body, _, flux, neck, _ = model
    for name in ("returns.f64","player.bin"):
        if (name in hands) != bool(performer) or (src/name).is_file() != bool(performer):
            raise ValueError("--performer must match the mechanical take")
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
    if performer:
        dest.mkdir()
    x, gestures, clock, events = plan(wires, len(hands["bars"])-1, 1., metal, concert,
                                      performer=performer, folder=dest, trial=hands.get("trial"),
                                      answer=hands.get("answer"))
    if "weights" in hands:
        # The weights come from a practice on this instrument, not from the plan.
        practised = control[:, :, 3].astype("<f8")
        if not hmac.compare_digest(hashlib.sha256(practised.tobytes()).hexdigest(), str(hands["weights"])):
            raise ValueError("The weights in this take are not the practised ones")
        gestures[:, :, 3] = practised
    for actual, expected in zip((position, control, hands["bars"], hands["notes"]),
                                (x, gestures, clock, events), strict=True):
        np.testing.assert_array_equal(actual, expected)
    del x, gestures
    if performer:
        # The waves see the second stop as well as the speaking one.
        # Neither this boundary nor the ten-digit pose is in drive.bin.
        for name in ("returns.f64", "player.bin"):
            expected = str(hands[name])
            if not hmac.compare_digest(digest(src/name), expected):
                raise ValueError(f"Changed player file in recorded take ({name})")
            if not hmac.compare_digest(digest(dest/name), expected):
                raise ValueError(f"Different player during export ({name})")
    # Re-observe these exact loads. Refuse a stale take even if the clocks
    # agree. A fresh export can start directly from the mechanical solve.
    microphones, files = [], []
    if concert:
        if replay_count(src, model) != samples:
            raise ValueError("wrong concert clock")
        bank = PressureBank(samples, concert_kernels(model))
        # Each block fills the microphone views before the simultaneous
        # pressure and motion samples enter the scope and cycle windows.
        left, _, gallery, box = bank.channels
        fields = probes(src, body, samples, [left, gallery, box], hands["bars"], bank)
        recordings = [bank.finish()[:2].T, gallery, box]
        del bank
    if not performer:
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
    shape = surfaces(flux, mesh)
    peak = float(abs(slip).max())
    if not (peak > 0 and np.isfinite(peak) and np.isfinite(frames).all()
            and np.isfinite(shape).all() and np.all(frames[:, 6:10] >= 0)):
        raise ValueError("bad field")
    qscale = np.maximum(1e-22, abs(q).max(axis=0))
    limits = np.maximum(1e-22, abs(scope).max(axis=0))
    # Scales describe codes, never plot limits. Both setups share SI
    # axes in the viewer. Layout is time-major for on-demand pages.
    # The viewer draws the scan's vertices. A finer bridge keeps them first.
    bridge = observation["bridge"][:, :next(len(p) for name, p, *_ in shell.geometry(MESH.table.read_bytes())
                                            if name == "bridge")]
    direction = observation["directions"]
    resistance = observation["resistance"]
    watts, directivity = radiated_power(mean_square, resistance, body[:, 1])
    widths = np.minimum(FRAME, samples-np.arange(len(frames))*FRAME)
    energy = widths @ watts.sum(axis=1)/RATE
    work = widths @ frames[:, 10:14].sum(axis=1)/RATE
    print("radiated J", energy, "bridge work J", work)
    if not 0 < energy <= work:
        raise ValueError("radiation exceeds bridge work")
    peak_watts = np.maximum(1e-30, watts.max(axis=0))
    levels = np.rint(255*(watts/peak_watts)**.25).astype("u1")
    recovered = (levels/255.)**4*peak_watts
    if abs(widths @ recovered.sum(axis=1)/RATE-energy) > .01*energy:
        raise ValueError("excessive energy error in radiation display")
    meta = dict(audio=files[0], gallery=files[1], box=files[2],
                cycles=cycle_starts(hands["bars"]), windows=digest(dest/"cycles.bin"),
                unisons=unisons(hands["bars"], cycles),
                edges=digest(src/"edges.bin"), geometry=digest(mesh.table), basis=digest(basis),
                board=True, volume=volume_motion(flux, neck, mesh),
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
    if performer:
        meta.update(player=str(hands["player.bin"]),returns=str(hands["returns.f64"]))
    if hands.get("seated", False):
        from violin_hands import CARD
        meta["supports"] = CARD["supports"]
    if concert:
        meta.update(concert=True, sleeve=dict(string=sleeve[0], distance=sleeve[1], mass=sleeve[2]),
                    **recital_card(),
                    bridgeSections=digest(MESH.table.parent/"bridge-sections.tsv"),
                    bridgeSilhouette=digest(MESH.table.parent/"bridge-silhouette.tsv"),
                    cavityHz=5000)
        if recoil:
            meta["recoil"] = True
        if plates is not None:
            from violin_plates import AIR, seating
            meta.update(cavityHz=AIR, graduation=seating(plates))
            with (dest/"plates.tsv").open("xb") as out:
                out.write(plates.read_bytes())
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
    p.add_argument("--recoil", action="store_true", help="use the same free frame as the solve")
    p.add_argument("--plates", type=Path, help="use the same graduated shell as the solve")
    p.add_argument("--performer", type=Path, help="replay the same finger and grip solver as the take")
    p.add_argument("--elements", type=Path, default=os.environ.get("BEAM_ELEMENTS"))
    args = p.parse_args()
    export(args.basis, args.src, args.dest, args.steel, args.elements, args.gold, args.concert,
           recoil=args.recoil, performer=args.performer, plates=args.plates)
