"""Offline Chaconne take. Inputs are a shell basis, cards and score only."""
import argparse
import hashlib
import os
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import wavfile

import cello_shell as shell
from cello_prelude import DATA, EARS, OMNIDIRECTIONAL, SEAT, hair_card, recital_offset, rehearse, voicing
from elastic_alloy import axial_load, circular_rigidity, drawn_radius, fibre_section, point_inertia
from enclosed_fluid import cylinder_impedance
from occupied_room import WORCESTER, port_response
from modal_response import (ReceiverPlan, cardioid, cube_directions,
                            record_loads, room_response)
from room_boundary import air_propagation, diffuse_wall
from violin_player import (ARM, CONCERT_EFFORT, CONCERT_STATION, HANDOVER_MS, OPEN, GOLD_OPEN,
                           perform, rehearsal)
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
def instrument(steel=False, station=None, metal=None, *, concert=False):
    if concert and not steel:
        raise ValueError("Concert requires the solid E")
    if station is None:
        station = CONCERT_STATION if concert else (.028 if metal is not None else .026)
    if steel and metal is not None:
        raise ValueError("A solid gold violin cannot have a steel E")
    description = DATA/"instruments/descriptions/violin/cannone-h6-bow-hair.material-strings"
    sections = [(line.split()[1].split(".")[0], float(line.split()[3]))
                for line in description.read_text().splitlines() if line.startswith("string ")]
    if steel or metal is not None:
        sections[-1] = ("violin-string-super-sensitive-e-pickering1985-music-wire-section", .000132)
    lengths = np.linalg.norm(NUT-BRIDGE, axis=1)
    # What the strings lose on a played violin, at the nut, the notch and in
    # the winding. The matched study keeps strings that lose nothing.
    own = np.zeros((4, 2))
    if concert:
        own = np.loadtxt(DATA/"instruments/descriptions/violin/mounted-string-loss.tsv", skiprows=3)[:, 1:3]
    omega = np.arange(1, 512)*2*np.pi*RATE/1024
    fluid = np.zeros((4, 512), dtype="<c16")
    wires = []
    for i, (name, r) in enumerate(sections):
        source = DATA/"matdb/seed-v1"/name/"properties.tsv"
        c = {s[3]: float(s[4]) for s in (l.split("\t") for l in source.read_text().splitlines())
             if s[0] == "scalar"}
        length = lengths[i]
        mu = np.pi*r*r*c["density"]
        ei = circular_rigidity(r, c["young_modulus"])
        freq = 440*2**((OPEN[i]-69)/12)
        tension = axial_load(length, mu, ei, 2*length*freq)
        twist = np.sqrt(c["shear_modulus"]/c["density"])
        q = c["shear_modulus"]/(c["kelvin_voigt_shear_viscosity"]
                                * c["shear_viscosity_constant_loss_reference_omega"])
        if metal is None:
            wires.append([length, tension, mu, ei, *own[i], station, twist/(2*length), mu*twist/2, q])
        else:
            # Draw each wire to keep the steel-E setup's static preload.
            hz = 440*2**((GOLD_OPEN[i]-69)/12)
            r = drawn_radius(length, metal.density, metal.young, tension, hz)
            wires.append(metal.wire(length, 2*r, GOLD_OPEN[i], station))
            sections[i] = ("gold-14k-px0314", r)
            mu = wires[-1][2]
        fluid[i, 1:] = cylinder_impedance(r, omega, shell.RHO, shell.AIR_VISCOSITY)/(2*mu)
    return np.array(wires), fluid, sections


def assembly(basis, wires, elements, observation, metal=None, *, concert=False, recoil=False,
             plates=None, seated=False, band=None):
    if not elements:
        raise ValueError("Specify --elements or BEAM_ELEMENTS pointing to the fs-plate integrator")
    if recoil and not concert:
        raise ValueError("Recoil requires the Concert section masses")
    mesh = replace(MESH, cavity_limit=2*np.pi*5000/shell.C) if concert else MESH
    densities = None
    if plates is not None:
        import violin_plates as study
        if not recoil or metal is not None:
            raise ValueError("Graduated plates require the free Concert frame")
        if plates.read_bytes() != study.table(MESH.table.read_bytes()):
            raise ValueError("Graduated plates do not match this outline and seating")
        # Waves leave this skin at every angle, from poles 15 mm below it. The
        # pressure on the exact surface is met within .7 dB up to 4.2 kHz.
        mesh = replace(mesh, table=plates, upper_hz=band or study.BAND,
                       cavity_limit=2*np.pi*study.AIR/shell.C,
                       oblique=True, clearance=.015, pole_step=.020)
        densities = study.DENSITY
    supports = None
    if seated:
        from violin_hands import CARD
        supports = CARD["supports"]
    frame = Fittings(G, metal=metal, recoil=recoil, densities=densities, supports=supports)
    return shell.modes(basis, wires, elements, metal, matched=True, mesh=mesh,
                       fixtures=frame, observation=observation,
                       section_update=frame.taper if concert else None)


def bow(wires):
    c = hair_card()
    mass = c["violin_bow_hair_ribbon_mass"]
    length = c["violin_bow_hair_length_frog_to_tip"]
    area, inertia = fibre_section(mass, c["density"], length, c["violin_bow_hair_count_estimate"])
    young = c["young_modulus_dynamic"]
    axial = [young*area, c["kelvin_voigt_young_viscosity_pw98_model"]*area, length]
    transverse = [mass, 60., young*inertia, 20., 64, 10., 2.]
    points = BRIDGE+(NUT-BRIDGE)*(wires[:, 6]/wires[:, 0])[:, None]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    return axial, [c["violin_bow_ribbon_width"], mass], transverse, arc[-1]/2-arc


def hands(wires, bars, pressure, metal, concert=False, *, performer=None, folder=None,
          commands=None, trial=None, answer=None):
    if performer is not None and (not concert or folder is None):
        raise ValueError("The articulated reading needs Concert and a pose directory")
    if concert:
        if metal is not None:
            raise ValueError("Gold uses the matched bowing")
        # Plan the stroke against the impedance of the actual steel E.
        if performer is not None:
            from violin_hands import PREPARE, play

            def strokes(limits=None):
                return perform(wires, bars, pressure*CONCERT_EFFORT, concert=True,
                               score_cues=True, limits=limits, answer=answer)

            radii = np.array([r for _,r in instrument(steel=True,concert=True)[2]])
            x,control,clock,notes = play(performer,folder,wires,radii,NUT,BRIDGE,bow(wires)[3],
                                         strokes,commands=commands,trial=trial)
            if commands is not None:
                x = np.pad(x,(PREPARE,0),mode="edge")
                control = np.pad(control,((PREPARE,0),(0,0),(0,0)),mode="edge")
            return x,control,clock,notes
        return perform(wires, bars, pressure*CONCERT_EFFORT, concert=True)
    # The three matched instruments share the wound set's force plan.
    # The gold player's left hand compensates for retuning.
    if metal is None:
        return perform(instrument(station=wires[0, 6])[0], bars, pressure)
    position, controls, clock, notes = perform(wires, bars, pressure, GOLD_OPEN)
    controls[:, :, 3] = perform(instrument()[0], bars, pressure)[1][:, :, 3]
    return position, controls, clock, notes


def wolf_weight(wires):
    """Fixed-end tuning of the Concert G-string sleeve, before coupling."""
    # Fitted setup. The hollow C#5 in the bare simulation prompted the
    # tuning. Three of four sleeve positions resolved for listening.
    # Neither is a measurement of Il Cannone. See bwv1004.md, bar 99.
    distance = .034
    _, tension, mu = wires[0, :3]
    # The player's accessory is tuned to C sharp above A440. The two
    # taut spans exert restoring forces T k cot(k L) per unit deflection.
    # In the actual solve both polarizations scatter at the mass and the
    # bridge moves. No frequency or damping of the shell is edited.
    omega = 2*np.pi*440*2**(4/12)
    mass = point_inertia(AFTERLENGTH, distance, tension, mu, omega)
    return 0, distance, mass


def solve(out, binary, wires, fluid, body, bars, pressure, metal=None, concert=False, *,
          performer=None, rehearse_grip=False, grip=None, incline=False, seated=False,
          practise=False, weights=None, answer=None):
    if incline and not (concert and performer):
        raise ValueError("Hand inclination requires the Concert player")
    commands = out/"grip-commands.f64" if rehearse_grip else None
    trial = np.memmap(grip,"<f8","r").reshape(-1,5) if grip is not None else None
    position, controls, clock, notes = hands(wires, bars, pressure, metal, concert,
                                             performer=performer, folder=out,
                                             commands=commands, trial=trial, answer=answer)
    axial, ribbon, transverse, offsets = bow(wires)

    def write(path):
        with path.open("xb") as f:
            for row in ([len(position)-1, len(body)], axial, [AFTERLENGTH], wires, body,
                        np.column_stack((position, controls.reshape(len(position), 16))), ribbon):
                np.asarray(row, dtype="<f8").tofile(f)
            fluid.tofile(f)
            if metal is not None:
                np.full(4, shielded_effusivity(metal), dtype="<f8").tofile(f)
            np.array(transverse, dtype="<f8").tofile(f)

    sleeve = wolf_weight(wires) if concert else ()
    print(len(notes), "notes", clock[-1]/1000, "s", flush=True)
    axes = shell.bow_axes(BRIDGE[:, :2], wires[:, 6], wires[:, 0], MESH)
    roll = -np.diff(offsets)*np.diff(np.arctan2(axes[:, 1], axes[:, 0]))/2
    tilt = ["--pivot-clear", str(HANDOVER_MS/1000)] if concert else ["--roll"]
    settings = [*map(str, sleeve), *(["--short-spans"] if concert else []),
                *(["--fingers", out/"returns.f64"] if performer else []),
                "--shared-bow", *map(str, offsets), *tilt, *map(str, roll),
                *(["--incline"] if incline else []), "--board"]
    if practise:
        # The solver keeps the instrument as every start found it, and goes
        # back to it until the string speaks. Another run plays the weights
        # it leaves in rehearsed.f64.
        if answer is not None:
            np.save(out/"answer.npy", answer)
        write(out/"plan.bin")
        rehearse(binary, out, out/"plan.bin", settings, *rehearsal(controls, notes, wires), ARM)
        return
    if weights is not None:
        practised = np.fromfile(weights, "<f8")
        if practised.size != controls[:, :, 3].size:
            raise ValueError("These weights were practised on other bars")
        controls[:, :, 3] = practised.reshape(-1, 4)
    write(out/"drive.bin")
    if rehearse_grip:
        subprocess.run([binary, out/"drive.bin", out/"grip.f64", *settings,
                        "--rehearse-grip", commands], check=True, timeout=3200)
        return
    motion = {name:digest(out/name) for name in ("returns.f64","player.bin")} if performer else {}
    if seated:
        motion["seated"] = True
    if trial is not None:
        motion["trial"] = trial
    if weights is not None:
        motion["weights"] = digest(weights)
    if answer is not None:
        motion["answer"] = answer
    np.savez(out/"hands.npz", position=position, controls=controls, bars=clock, notes=notes,
             **motion, **({"sleeve": sleeve} if sleeve else {}), **({"incline": True} if incline else {}))
    subprocess.run([binary, out/"drive.bin", out/"ports.bin", *settings,
                    "--contact-loads", out/"contact.bin",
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


# Body orientation relative to the listening space.
_C = np.cos(np.pi/6)
FRAME = [[1., 0., 0.], [0., -.5, _C], [0., -_C, -.5]]


# In the recital the player stands where the cellist sits, on the platform of
# Mechanics Hall, and the same main pair hears both.
# Axes of the hall: from the stage wall to the audience, across to a listener's
# right, up. The left capsule of the pair comes first. Two more people listen, one in
# a chair on the floor, ears 1.2 m up, and one in the balcony. Their places are choices.
STAND = (*SEAT[:2], SOURCE[2])
FACING = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]) @ np.array(FRAME)
LISTENERS = [[10., -2.5, 1.2-SOURCE[2]], [18., 5., 4.6]]


def pair_offsets():
    """From the violin to the left and to the right capsule."""
    return [recital_offset(0., aside) for aside in sorted(EARS)]


def heard_at(model, offsets):
    """Pressure at each place of the hall per unit force at each notch."""
    return [port_response(model, WORCESTER, STAND, d, FACING, pressure=OMNIDIRECTIONAL, rate=RATE) for d in offsets]


def main_pair(model):
    return heard_at(model, pair_offsets())


def recital_card():
    """The hall for the page: across, depth and height from its corner, as a listener sees them."""
    (depth, across, height), (x, y, z) = WORCESTER.size, STAND
    x0, x1, y0, y1 = WORCESTER.platform
    left, right, *others = ([y+d[1], x+d[0], z+d[2]] for d in [*pair_offsets(), *LISTENERS])
    return dict(room=[across, depth, height], source=[y, x, z], platform=[y0, y1, x0, x1],
                panelling=WORCESTER.panelling, front="pair", seats=[left, *others],
                capsules=[dict(point=p) for p in (left, right)])


def hall(model, order, seat=0, *, capsule=None):
    mic, axis = capsule if capsule is not None else (SEATS[seat], None)
    floor, wall = diffuse_wall(.10), diffuse_wall(.16)
    walls = [(wall, wall), (wall, wall), (floor, wall)]
    return room_response(model, ROOM, SOURCE, mic, order, FRAME, walls, RATE,
                         air=air_propagation(RATE, 1024, .5), axis=axis, rays=cube_directions(1))


def receiver(model, order, seat=0):
    if order == 32:
        return hall(model, order, seat)
    if seat:
        raise ValueError("Second seat belongs to the recital hall")
    wall, floor = diffuse_wall(.24), diffuse_wall(.10)
    return room_response(model, [7., 11., 5.], [3.4, 3., 1.48], [3., 4., 1.88],
                         order, FRAME, [(wall, wall), (wall, wall), (floor, wall)], RATE)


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


PressureBank = ReceiverPlan(block=4*RATE, full_scale=FULL_SCALE)


def reactions(out, count):
    """Convert the recorded support reactions into eight outward loads."""
    with (out/"ports.bin").open("rb") as f:
        for start in range(0, count, PressureBank.block):
            size = min(PressureBank.block, count-start)
            rows = np.fromfile(f, "<f4", 29*size).reshape(size, 29)
            yield -rows[:, 3:11].astype(float), rows[:, 11:19]


def pressure_bank(out, count, kernels):
    channels, work = PressureBank(count, kernels).record(reactions(out, count), RATE)
    if work <= 0:
        raise ValueError("Invalid bridge work")
    print("work J", work)
    return channels


def concert_kernels(model, *, front_only=False):
    return heard_at(model, [*pair_offsets(), *([] if front_only else LISTENERS)])


def listen(out, model, order, seat=0, concert=False):
    if concert:
        count = replay_count(out, model)
        channels = pressure_bank(out, count, concert_kernels(model, front_only=seat == 0))
        return channels[:2].T if seat == 0 else channels[seat+1]
    count = replay_count(out, model)
    green = receiver(model, order, seat)
    pressure, work = record_loads(reactions(out, count), count, green, RATE, PressureBank.block)
    print("work J", work, "peak Pa", np.max(abs(pressure)))
    if work <= 0:
        raise ValueError("Invalid bridge work")
    return (pressure[:count]/FULL_SCALE).astype("<f4")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("basis", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--solver", type=Path)
    p.add_argument("--performer", type=Path, help="shared finger and grip solver for Concert")
    p.add_argument("--incline", action="store_true",
                   help="incline the grip as the two strings in a double stop settle")
    p.add_argument("--seated", action="store_true",
                   help="mount the two plates on the player's jaw and shoulder")
    practice = p.add_mutually_exclusive_group()
    practice.add_argument("--rehearse-grip", action="store_true",
                          help="try muscle efforts at bow lifts and write grip.f64")
    practice.add_argument("--grip", type=Path, help="replay a grip.f64 rehearsal")
    practice.add_argument("--practise", action="store_true",
                          help="try every start under other weights until the string speaks and write rehearsed.f64")
    practice.add_argument("--weights", type=Path, help="play the rehearsed.f64 of a practice")
    p.add_argument("--elements", type=Path, default=os.environ.get("BEAM_ELEMENTS"))
    p.add_argument("--station", type=float,
                   help="bow station from bridge, m (Concert .028, matched wood .026, gold .028)")
    p.add_argument("--bars", type=int, default=257)
    p.add_argument("--pressure", type=float, default=1.)
    p.add_argument("--steel", action="store_true")
    p.add_argument("--gold", action="store_true")
    p.add_argument("--concert", action="store_true", help="concert reading on the solid E")
    p.add_argument("--plates", type=Path, help="graduated Concert table used to solve this basis")
    p.add_argument("--recoil", action="store_true", help="balance momentum after attaching the frame (Concert)")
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
    if args.performer and not (args.solver and args.concert):
        p.error("--performer needs --solver and --concert")
    if args.incline and not args.performer:
        p.error("--incline needs --performer")
    if (args.rehearse_grip or args.grip or args.practise or args.weights) and not args.performer:
        p.error("Rehearsal and replay need --performer")
    if args.rehearse_grip and args.room is not None:
        p.error("Rehearsal selects efforts only. Run --grip to record.")
    if args.practise and args.room is not None:
        p.error("Practice finds weights only. Run --weights to record.")
    metal = yellow_gold() if args.gold else None
    wires, fluid, sections = instrument(args.steel, args.station, metal, concert=args.concert)
    model = assembly(args.basis, wires, args.elements, {}, metal, concert=args.concert,
                     recoil=args.recoil, plates=args.plates, seated=args.seated)
    if args.solver:
        args.out.mkdir()
        # The player knows how loud this violin answers at every stop, as the main pair hears it.
        answer = None
        if args.weights:
            # The practice before this take found that out.
            answer = np.load(args.weights.with_name("answer.npy"))
        elif args.performer:
            answer = voicing(main_pair(model), wires, model[0], [r for _, r in sections], OPEN,
                             place=wires[0, 6], rate=RATE)
        solve(args.out, args.solver, wires, fluid, model[0], args.bars, args.pressure, metal, args.concert,
              performer=args.performer, rehearse_grip=args.rehearse_grip, grip=args.grip,
              incline=args.incline, seated=args.seated, practise=args.practise, weights=args.weights,
              answer=answer)
    if args.room is not None:
        wave = listen(args.out, model, args.room, concert=args.concert)
        with (args.out/f"room{args.room}.wav").open("xb") as f:
            wavfile.write(f, RATE, wave)


if __name__ == "__main__":
    main()
