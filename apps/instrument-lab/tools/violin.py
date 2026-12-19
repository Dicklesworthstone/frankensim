"""Offline Chaconne take. Inputs are a shell basis, cards and score only."""
import argparse
import hashlib
import os
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

import cello_shell as shell
from cello_prelude import DATA, cylinder_impedance, hair_card
from room_boundary import air_propagation, cavity_paths, diffuse_wall, paths
from violin_player import OPEN, GOLD_OPEN, perform
from cello_alloy import yellow_gold, shielded_effusivity
from violin_frame import Fittings

RATE = 96000
FULL_SCALE = 2.  # Pa, fixed before trials
AFTERLENGTH = .055
G = shell.SHELL.parent/"violin-cannone-guarneri-1743-esrf2026"
MESH = shell.ShellMesh(G/"shell-assembly-h6.tsv", G/"top-plate-fhole-conductance.tsv",
                       8, (.06, .09), .0035, .021, .014,
                       np.loadtxt(G/"string-contacts.tsv", skiprows=2,
                                  usecols=(3, 4, 2)).reshape(4, 2, 3)*.001)
NUT, BRIDGE = shell.setup(MESH)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# The dispersive precursor on the solid gold G must resolve between
# bridge and near edge of the hair. 26 mm fails the transit DC check.
def instrument(steel=False, station=None, metal=None):
    if station is None:
        station = .028 if metal is not None else .026
    if steel and metal is not None:
        raise ValueError("A solid gold violin cannot have a steel E")
    description = DATA/"instruments/descriptions/violin/cannone-h6-bow-hair.material-strings"
    sections = [(line.split()[1].split(".")[0], float(line.split()[3]))
                for line in description.read_text().splitlines() if line.startswith("string ")]
    if steel or metal is not None:
        sections[-1] = ("violin-string-super-sensitive-e-pickering1985-music-wire-section", .000132)
    lengths = np.linalg.norm(NUT-BRIDGE, axis=1)
    omega = np.arange(1, 512)*2*np.pi*RATE/1024
    fluid = np.zeros((4, 512), dtype="<c16")
    wires = []
    for i, (name, r) in enumerate(sections):
        source = DATA/"matdb/seed-v1"/name/"properties.tsv"
        c = {s[3]: float(s[4]) for s in (l.split("\t") for l in source.read_text().splitlines())
             if s[0] == "scalar"}
        length = lengths[i]
        mu = np.pi*r*r*c["density"]
        ei = c["young_modulus"]*np.pi*r**4/4
        freq = 440*2**((OPEN[i]-69)/12)
        tension = mu*(2*length*freq)**2-ei*(np.pi/length)**2
        twist = np.sqrt(c["shear_modulus"]/c["density"])
        q = c["shear_modulus"]/(c["kelvin_voigt_shear_viscosity"]
                                * c["shear_viscosity_constant_loss_reference_omega"])
        if metal is None:
            wires.append([length, tension, mu, ei, 0., 0., station, twist/(2*length), mu*twist/2, q])
        else:
            # Draw each wire to keep the steel-E setup's static preload.
            # T = a A - b A² for area A. Use the smaller, flexible root.
            hz = 440*2**((GOLD_OPEN[i]-69)/12)
            a = metal.density*(2*length*hz)**2
            b = metal.young*np.pi/(4*length**2)
            area = 2*tension/(a+np.sqrt(a*a-4*b*tension))
            r = np.sqrt(area/np.pi)
            wires.append(metal.wire(length, 2*r, GOLD_OPEN[i], station))
            sections[i] = ("gold-14k-px0314", r)
            mu = wires[-1][2]
        fluid[i, 1:] = cylinder_impedance(r, omega, shell.RHO, shell.AIR_VISCOSITY)/(2*mu)
    return np.array(wires), fluid, sections


def assembly(basis, wires, elements, observation, metal=None, *, concert=False):
    if not elements:
        raise ValueError("Specify --elements or BEAM_ELEMENTS pointing to the fs-plate integrator")
    frame = Fittings(G, metal=metal)
    mesh = replace(MESH, cavity_limit=2*np.pi*5000/shell.C) if concert else MESH
    return shell.modes(basis, wires, elements, metal, matched=True, mesh=mesh,
                       fixtures=frame, observation=observation,
                       section_update=frame.taper if concert else None)


def bow(wires):
    c = hair_card()
    mass = c["violin_bow_hair_ribbon_mass"]
    length = c["violin_bow_hair_length_frog_to_tip"]
    area = mass/(c["density"]*length)
    inertia = area**2/(4*np.pi*c["violin_bow_hair_count_estimate"])
    young = c["young_modulus_dynamic"]
    axial = [young*area, c["kelvin_voigt_young_viscosity_pw98_model"]*area, length]
    transverse = [mass, 60., young*inertia, 20., 64, 10., 2.]
    points = BRIDGE+(NUT-BRIDGE)*(wires[:, 6]/wires[:, 0])[:, None]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    return axial, [c["violin_bow_ribbon_width"], mass], transverse, arc[-1]/2-arc


def hands(wires, bars, pressure, metal, concert=False):
    # Keep the same right-hand motion and force plan on all three
    # instruments. The gold player's left hand compensates for retuning.
    if metal is None:
        return perform(instrument(station=wires[0, 6])[0], bars, pressure, concert=concert)
    if concert:
        raise ValueError("Gold uses the matched bowing")
    position, controls, clock, notes = perform(wires, bars, pressure, GOLD_OPEN)
    controls[:, :, 3] = perform(instrument()[0], bars, pressure)[1][:, :, 3]
    return position, controls, clock, notes


def wolf_weight(wires):
    """Fixed-end tuning of the Concert G-string sleeve, before coupling."""
    # Fitted setup. The hollow C#5 in the bare simulation prompted the
    # tuning. The station was selected by ear across four sleeve trials.
    # Neither is a measurement of Il Cannone. See bwv1004.md, bar 99.
    distance = .034
    _, tension, mu = wires[0, :3]
    # The player's accessory is tuned to C sharp above A440. The two
    # taut spans exert restoring forces T k cot(k L) per unit deflection.
    # In the actual solve both polarizations scatter at the mass and the
    # bridge moves. No frequency or damping of the shell is edited.
    omega = 2*np.pi*440*2**(4/12)
    k = omega*np.sqrt(mu/tension)
    mass = tension*k*sum(1/np.tan(k*d) for d in (distance, AFTERLENGTH-distance))/omega**2
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("G afterlength requires a positive finite sleeve mass")
    return 0, distance, mass


def solve(out, binary, wires, fluid, body, bars, pressure, metal=None, concert=False):
    position, controls, clock, notes = hands(wires, bars, pressure, metal, concert)
    axial, ribbon, transverse, offsets = bow(wires)
    with (out/"drive.bin").open("xb") as f:
        for row in ([len(position)-1, len(body)], axial, [AFTERLENGTH], wires, body,
                    np.column_stack((position, controls.reshape(len(position), 16))), ribbon):
            np.asarray(row, dtype="<f8").tofile(f)
        fluid.tofile(f)
        if metal is not None:
            np.full(4, shielded_effusivity(metal), dtype="<f8").tofile(f)
        np.array(transverse, dtype="<f8").tofile(f)
    sleeve = wolf_weight(wires) if concert else ()
    np.savez(out/"hands.npz", position=position, controls=controls, bars=clock, notes=notes,
             **({"sleeve": sleeve} if sleeve else {}))
    print(len(notes), "notes", clock[-1]/1000, "s", flush=True)
    axes = shell.bow_axes(BRIDGE[:, :2], wires[:, 6], wires[:, 0], MESH)
    roll = -np.diff(offsets)*np.diff(np.arctan2(axes[:, 1], axes[:, 0]))/2
    subprocess.run([binary, out/"drive.bin", out/"ports.bin", *map(str, sleeve),
                    "--shared-bow", *map(str, offsets),
                    "--roll", *map(str, roll), "--board", "--contact-loads", out/"contact.bin",
                    "--edge-states", out/"edges.bin"],
                   check=True, timeout=3200)
    if (out/"ports.bin").stat().st_size != (len(position)-1)*96*29*4:
        raise ValueError("unexpected probe clock or strip count")
    if (out/"edges.bin").stat().st_size != (len(position)-1)*96:
        raise ValueError("unexpected contact state clock")
    with (out/"normal-support.txt").open("x") as f:
        print("rigid fingerboard", file=f)


ROOM = [9.6, 14.7, 6.2]
SOURCE = [4.3, 4.7, 1.48]
SEATS = [[3.7, 6.6, 2.24], [6.75, 10.2, 1.28], [7.28, 6.38, 3.1]]


def cardioid(cells, delta, axis):
    """Unit on axis. Undo the mirror reflections at the receiving end."""
    incoming = delta*np.where(cells % 2 == 0, 1., -1.)
    cosine = (incoming @ axis)/(np.linalg.norm(axis)*np.linalg.norm(delta, axis=1))
    return .5*(1+np.clip(cosine, -1., 1.))


def front_pair(distance=1.85):
    """ORTF. Axes point along direct sound travel for cardioid()."""
    # Fitted listening position. The default preserves the bass attacks
    # in bar 99 of the simulated hall. It does not locate Perlman's mics.
    # A stand straight ahead, just above the height of the bridge.
    axis = np.array([0., 1., .12])
    axis /= np.linalg.norm(axis)
    right = np.cross([0., 0., 1.], axis)
    right /= np.linalg.norm(right)
    angle = np.deg2rad(55.)
    centre = np.array(SOURCE)+distance*axis
    return [(centre+side*.085*right, np.cos(angle)*axis-side*np.sin(angle)*right)
            for side in (-1, 1)]


def hall(model, order, seat=0, *, capsule=None):
    """Long paths with molecular relaxation and individual wall histories."""
    size = np.array(ROOM)
    origin, mic = np.array(SOURCE), np.array(SEATS[seat])
    if capsule is not None:
        mic, axis = capsule
    index = np.arange(-order, order+1)
    cells = np.stack(np.meshgrid(index, index, index), axis=-1).reshape(-1, 3)
    cells = cells[np.abs(cells).sum(axis=1) <= order]
    delta = cells*size+np.where(cells % 2 == 0, mic, size-mic)-origin
    c = np.cos(np.pi/6)
    points = delta @ [[1., 0., 0.], [0., -.5, c], [0., -c, -.5]]
    distance = np.linalg.norm(delta, axis=1)
    pickup = cardioid(cells, delta, axis) if capsule is not None else None
    floor, wall = diffuse_wall(.10), diffuse_wall(.16)
    walls = [(wall, wall), (wall, wall), (floor, wall)]
    memory = 1024
    # Exact directions through first reflections. Group only the departure
    # direction of distant rays. Every image has its own flight and loss.
    rays = np.stack(np.mgrid[-1:2, -1:2, -1:2], axis=-1).reshape(-1, 3)
    rays = rays[np.any(rays, axis=1)]
    rays = rays/np.linalg.norm(rays, axis=1)[:, None]
    near = np.abs(cells).sum(axis=1) < 2
    bins = np.argmax(points @ rays.T, axis=1)
    bins[near] = len(rays)+np.arange(near.sum())
    air = air_propagation(RATE, memory, .5)
    paths = []
    for i, point in enumerate(np.vstack((rays, points[near]))):
        ids = np.flatnonzero(bins == i)
        far = i < len(rays)
        if not len(ids):
            continue
        kernel = shell.propagation(model, point, far=far, rate=RATE)
        delays = (distance[ids]-1)*RATE/shell.C if far else np.zeros(1)
        train = np.zeros(int(delays.max())+memory+1)
        for j in range(0, len(ids), 512):
            take = ids[j:j+512]
            impulse = cavity_paths(cells[take], delta[take], walls, air)
            if pickup is not None:
                impulse *= pickup[take, None]
            if abs(impulse[:, -16:]).max() > 1e-8:
                raise ValueError("Unresolved acoustic memory")
            if far:
                impulse /= distance[take, None]
            t = delays[j:j+512, None]
            ix = t.astype(int)
            k = ix+np.arange(memory)
            np.add.at(train, k, impulse*(1-(t-ix)))
            np.add.at(train, k+1, impulse*(t-ix))
        paths.append((kernel, train))
    length = max(len(h)+len(t)-1 for h, t in paths)
    n = fft.next_fast_len(length, real=True)
    projected = np.zeros((length, len(model[0])))
    for first in range(0, len(model[0]), 16):
        cols = slice(first, first+16)
        spectrum = sum(fft.rfft(h[:, cols].T, n)*fft.rfft(t, n) for h, t in paths)
        projected[:, cols] = fft.irfft(spectrum, n)[:, :length].T
    return shell.kernels(model[0], projected, rate=RATE)


def receiver(model, order, seat=0):
    if order == 32:
        return hall(model, order, seat)
    if seat:
        raise ValueError("Second seat belongs to the recital hall")
    # Source at shoulder height, belly tilted 30 degrees towards the listener.
    # The room is an assumed chamber, unrelated to the recording venue.
    side, source, mic = np.array([7., 11., 5.]), np.array([3.4, 3., 1.48]), np.array([3., 4., 1.88])
    axis = np.arange(-order, order+1)
    cells = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    cells = cells[np.abs(cells).sum(axis=1) <= order]
    delta = cells*side+np.where(cells % 2 == 0, mic, side-mic)-source
    wall, floor = diffuse_wall(.24), diffuse_wall(.10)
    amplitude = paths(cells, delta, [(wall, wall), (wall, wall), (floor, wall)])
    c = np.cos(np.pi/6)
    points = delta @ [[1., 0., 0.], [0., -.5, c], [0., -c, -.5]]
    observation = np.zeros((1, len(model[0])))
    for point, gain in zip(points, amplitude, strict=True):
        p = shell.propagation(model, point, rate=RATE)
        if len(observation) < len(p):
            observation = np.pad(observation, ((0, len(p)-len(observation)), (0, 0)))
        observation[:len(p)] += gain*p
    return shell.kernels(model[0], observation, rate=RATE)


def replay_count(out, model):
    count, remainder = divmod((out/"ports.bin").stat().st_size, 29*4)
    if remainder or count < RATE:
        raise ValueError("incomplete solve")
    body = model[0]
    probe = np.fromfile(out/"ports.bin", "<f4", RATE*29).reshape(-1, 29)
    kernel = shell.kernels(body, body[None, :, 2], False, rate=RATE)
    replay = shell.response(-probe[:, 3:11].astype(float), kernel)
    print("G0 bridge replay max error m/s", np.max(abs(replay-probe[:, 11])))
    np.testing.assert_allclose(replay, probe[:, 11], atol=2e-6)
    return count


class PressureBank:
    """Causal pressure at all capsules, sharing each block of eight reactions."""
    block = 4*RATE

    def __init__(self, count, kernels):
        self.tail = max(h.shape[1] for h in kernels)-1
        self.n = fft.next_fast_len(self.block+self.tail, real=True)
        self.responses = [fft.rfft(h, self.n) for h in kernels]
        self.pending = np.zeros((len(kernels), self.tail))
        self.channels = np.empty((len(kernels), count), dtype="<f4")
        self.cursor = 0

    def observe(self, force):
        size = len(force)
        if not 0 < size <= self.block:
            raise ValueError("invalid pressure block length")
        drive = fft.rfft(force.T, self.n)
        for i, response in enumerate(self.responses):
            p = fft.irfft(np.sum(drive*response, axis=0), self.n)
            p[:self.tail] += self.pending[i]
            self.pending[i] = p[size:size+self.tail]
            self.channels[i, self.cursor:self.cursor+size] = p[:size]/FULL_SCALE
        self.cursor += size

    def finish(self):
        if self.cursor != self.channels.shape[1] or not np.isfinite(self.channels).all():
            raise ValueError("incomplete or invalid microphone pressure")
        print("peak Pa", abs(self.channels).max(axis=1)*FULL_SCALE)
        return self.channels


def pressure_bank(out, count, kernels):
    bank = PressureBank(count, kernels)
    work = 0.
    with (out/"ports.bin").open("rb") as f:
        for start in range(0, count, bank.block):
            size = min(bank.block, count-start)
            rows = np.fromfile(f, "<f4", 29*size).reshape(size, 29)
            force = -rows[:, 3:11].astype(float)
            work += np.sum(force*rows[:, 11:19])/RATE
            bank.observe(force)
    if not np.isfinite(work) or work <= 0:
        raise ValueError("Invalid bridge work")
    print("work J", work)
    return bank.finish()


def concert_kernels(model, order, *, front_only=False):
    kernels = [hall(model, order, capsule=p) for p in front_pair()]
    if not front_only:
        kernels.extend(hall(model, order, seat) for seat in (1, 2))
    return kernels


def listen(out, model, order, seat=0, concert=False):
    if concert:
        count = replay_count(out, model)
        channels = pressure_bank(out, count, concert_kernels(model, order, front_only=seat == 0))
        return channels[:2].T if seat == 0 else channels[seat+1]
    count = replay_count(out, model)
    green = receiver(model, order, seat)
    # The alloy's longest impulse spans over a minute. Partition it
    # exactly at tile boundaries so each transform is used once per
    # input block. Accumulate in the frequency domain across all eight
    # ports and perform a single inverse FFT per output block.
    block_size = 4*RATE
    long = green.shape[1] > 2*block_size
    if long:
        parts = (min(count, green.shape[1])+block_size-1)//block_size
        kernels = np.empty((8, parts, block_size+1), np.complex128)
        for i, h in enumerate(green):
            for k in range(parts):
                kernels[i, k] = fft.rfft(h[k*block_size:(k+1)*block_size], 2*block_size)
        del green
        pending = np.zeros((parts, block_size+1), np.complex128)
        scratch = np.empty(block_size+1, np.complex128)
        pressure = np.zeros(count+2*block_size)
    else:
        pressure = np.zeros(count+green.shape[1]-1)
    work = 0.
    for j in range(0, count, block_size):
        block = np.fromfile(out/"ports.bin", "<f4", block_size*29, offset=j*29*4).reshape(-1, 29)
        forces = -block[:, 3:11].astype(float)
        work += np.sum(forces*block[:, 11:19])/RATE
        if long:
            index = j//block_size
            for force, kernel in zip(forces.T, kernels, strict=True):
                incoming = fft.rfft(force, 2*block_size)
                for k, part in enumerate(kernel):
                    if j+k*block_size >= count:
                        break
                    np.multiply(part, incoming, out=scratch)
                    pending[(index+k) % parts] += scratch
            current = pending[index % parts]
            pressure[j:j+2*block_size] += fft.irfft(current)
            current.fill(0)
        else:
            for force, h in zip(forces.T, green, strict=True):
                wave = signal.oaconvolve(force, h)
                pressure[j:j+len(wave)] += wave
    print("work J", work, "peak Pa", np.max(abs(pressure)))
    if not np.isfinite(pressure).all() or work <= 0:
        raise ValueError("invalid shell work or microphone range")
    # Preserve pressure in floating-point Pa/2 even for an over-range
    # observation. Encoding is forbidden until both seats fit one scale.
    return (pressure[:count]/FULL_SCALE).astype("<f4")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("basis", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--solver", type=Path)
    p.add_argument("--elements", type=Path, default=os.environ.get("BEAM_ELEMENTS"))
    p.add_argument("--station", type=float, help="bow station from bridge, m (wood .026, gold .028)")
    p.add_argument("--bars", type=int, default=257)
    p.add_argument("--pressure", type=float, default=1.)
    p.add_argument("--steel", action="store_true")
    p.add_argument("--gold", action="store_true")
    p.add_argument("--concert", action="store_true", help="concert reading on the solid E")
    p.add_argument("--room", type=int, choices=[0, 1, 2, 3, 4, 32])
    args = p.parse_args()
    if args.concert and not args.steel:
        p.error("--concert requires --steel")
    if args.concert and args.room not in (None, 32):
        p.error("The concert microphone uses the recital hall (--room 32)")
    if not 1 <= args.bars <= 257 or not 0 < args.pressure <= 2:
        p.error("Expected bars 1–257 and a positive pressure multiplier up to 2")
    if not args.solver and args.room is None:
        p.error("Choose --solver or --room")
    metal = yellow_gold() if args.gold else None
    wires, fluid, sections = instrument(args.steel, args.station, metal)
    model = assembly(args.basis, wires, args.elements, {}, metal, concert=args.concert)
    if args.solver:
        args.out.mkdir()
        solve(args.out, args.solver, wires, fluid, model[0], args.bars, args.pressure, metal, args.concert)
    if args.room is not None:
        wave = listen(args.out, model, args.room, concert=args.concert)
        with (args.out/f"room{args.room}.wav").open("xb") as f:
            wavfile.write(f, RATE, wave)


if __name__ == "__main__":
    main()
