"""Offline assembly for the Op. 120 study. All physics inputs are in SI."""
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np

import cello_shell as shell
from cello_prelude import DATA, STEEL, hair_card
from elastic_alloy import axial_load, fibre_section, properties, served_twist
from enclosed_fluid import cylinder_impedance

G = DATA/"instruments/geometry/viola-cassavetti-1727-shell"
PACK = "viola-percival-2013-guettler-2012"
TABLE = G/"shell-assembly-h6.5.tsv"
CONDUCTANCE = G/"top-plate-fhole-conductance-ellipse.tsv"
OPEN = (48, 55, 62, 69)
# A solid PX0314 wire at A4 on this scale would exceed even its ultimate
# strength. Retune in fifths, then finger the same concert pitches.
GOLD_OPEN = (43, 50, 57, 64)
RATE = 96000
AFTERLENGTH = .0625
STATION = .0375  # one tenth of the speaking length from the bridge
BOARD = .305
RADIUS = .038
TUNING = 442.


def contacts():
    """Maker's 17 mm nut spread on a 38 mm crown. Solve the D string's run."""
    notch = np.loadtxt(G/"string-contacts.tsv", skiprows=2, usecols=(3, 4, 2))*.001
    x = np.linspace(-.0085, .0085, 4)
    # The 9 mm root elevation plus the 6 mm edge and crown of the
    # board put the nut very close to the plane of the top rim.
    y = RADIUS-np.sqrt(RADIUS**2-x**2)
    length = properties(PACK)("playing_length", "m")
    z = notch[2, 2]+np.sqrt(length**2-(notch[2, 0]-x[2])**2-(notch[2, 1]-y[2])**2)
    return np.stack((notch, np.column_stack((x, y, np.full(4, z)))), axis=1)


MESH = shell.ShellMesh(TABLE, CONDUCTANCE, 8, (.063, .100), .004, .020, .015,
                       contacts(), cavity_limit=2*np.pi*5200/shell.C, upper_hz=None,
                       fastening=shell.FASTENING, oblique=True)
NUT, BRIDGE = shell.setup(MESH)


def sections(tuning=TUNING):
    """Guettler line loads, Percival outside radii and inferred flexural stiffness."""
    get = properties(PACK)
    for length, midi, tag in zip(np.linalg.norm(BRIDGE-NUT, axis=1), OPEN,
                                 ("c3", "g3", "d4", "a4"), strict=True):
        mass = get("linear_density_viola_"+tag, "kg/m")
        ei = get("bending_stiffness_viola_"+tag, "N*m^2")
        radius = .5*get("diameter_viola_"+tag, "m")
        hz = tuning*2**((midi-69)/12)
        yield length, axial_load(length, mass, ei, 2*length*hz), mass, ei, radius


def instrument(metal=None, station=STATION, loss=None):
    """Return the four ten-column input rows, air impedances and gauges."""
    if loss is None:
        loss = np.loadtxt(G/"mounted-string-loss.tsv", skiprows=3)[:, 1:3]
    # Twist Q of the one wound D with a measured torsional impedance.
    torsion = DATA.parent/"crates/fs-couple/examples/material_strings/measured-torsion.tsv"
    q, = (float(r.split("\t")[6]) for r in torsion.read_text().splitlines()
          if r.startswith("mansour-2016-kaplan-cello-d3-open\t"))
    wires, gauges = [], []
    fluid = np.zeros((4, 512), "<c16")
    omega = np.arange(1, 512)*2*np.pi*RATE/1024
    for i, (length, load, mass, ei, r) in enumerate(sections()):
        if metal is None:
            # Equivalent steel core sized by EI. The close winding contributes
            # to twist stiffness and is included in the polar line inertia.
            core = STEEL[0]*np.sqrt(4*np.pi*ei/STEEL[1])
            if not 0 < core < mass:
                raise ValueError("The wound core exceeds the line density")
            speed = np.sqrt(served_twist(ei/STEEL[2], core, mass-core)/(.5*mass*r*r))
            row = [length, load, mass, ei, *loss[i], station, speed/(2*length), mass*speed/2, q]
        else:
            hz = TUNING*2**((GOLD_OPEN[i]-69)/12)
            # Keep the preload. A drawn core and close serving share one alloy.
            row, diameter = metal.wrapped_rod(length, load, .97*metal.proof, hz, station,
                                              friction=loss[i, 0], bending_loss=loss[i, 1],
                                              twist_quality=q)
            r = diameter/2
        fluid[i, 1:] = cylinder_impedance(r, omega, shell.RHO, shell.AIR_VISCOSITY)/(2*row[2])
        wires.append(row)
        gauges.append(r)
    return np.array(wires), fluid, np.array(gauges)


def bow(wires):
    """Two edges of a single ribbon, Pitteroff–Woodhouse viola hair inventory."""
    c = hair_card()
    mass = c["viola_bow_hair_ribbon_mass"]
    length = c["viola_bow_hair_length_frog_to_tip"]
    area, inertia = fibre_section(mass, c["density"], length, c["viola_bow_hair_count_estimate"])
    young = c["young_modulus_dynamic"]
    axial = [young*area, c["kelvin_voigt_young_viscosity_pw98_model"]*area, length]
    transverse = [mass, 60., young*inertia, 20., 64, 10., 2.]
    xyz = BRIDGE+(NUT-BRIDGE)*(wires[:, 6]/wires[:, 0])[:, None]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))]
    return axial, [c["viola_bow_ribbon_width"], mass], transverse, arc[-1]/2-arc


def saddles():
    """Slot positions at the tailpiece fret. Keep a 1:6 afterlength on each wire."""
    x = np.array([-1.5, -.5, .5, 1.5])*.0105
    xy = np.column_stack((x, .0043*(x/.020)**2-.0392))
    z = BRIDGE[:, 2]-np.sqrt(AFTERLENGTH**2-np.sum((xy-BRIDGE[:, :2])**2, axis=1))
    return np.column_stack((xy, z))


def grooves(wires, radii):
    """Lateral rolling stiffness at the crown. Assume a seat 25% wider than
    each serving, as in the Castelbarco guide. Use the actual bend at the notch.
    """
    bend = sum(d/np.linalg.norm(d, axis=1)[:, None] for d in (NUT-BRIDGE, saddles()-BRIDGE))
    return wires[:, 1]*np.linalg.norm(bend, axis=1)/(.25*radii)


def termination(wires, metal=None):
    """Two small swings of the tailpiece about the gut. Integrate the same
    tapered elliptical sections as the carving for the inertia felt at the
    fret. This is the pivot reduction of fs-sliding-spans, with no roll,
    adjuster masses, local bending modes or direct radiation by the fitting.
    """
    length = np.hypot(.291+saddles()[:, 2].mean(), .026)
    u = np.linspace(0., 1., 129)
    radius = .0087+.013*(1-u)**3+.0016*u**6
    density = metal.density if metal else 1210.
    area = np.pi*.0037*radius
    volume = length*np.trapezoid(area, u)
    effective = density*length*np.trapezoid(area*(1-u)**2, u)
    omega = np.sqrt(sum(wires[:, 1])/(length*effective))
    axes = shell.bow_axes(BRIDGE[:, :2], wires[:, 6], wires[:, 0], MESH)
    side = np.column_stack((-axes[:, 1], axes[:, 0]))
    shapes = np.vstack((axes[:, :2], side)).T/np.sqrt(effective)
    return length, volume, np.column_stack(([omega, omega], [0., 0.], shapes))


def assembly(basis, wires, observation, elements=None, metal=None, *, air=5200, band=None):
    mesh = replace(MESH, cavity_limit=2*np.pi*air/shell.C, upper_hz=band)
    frame = None
    if elements is not None:
        from viola_frame import Fittings
        frame = Fittings(mesh, metal)
    return shell.modes(basis, wires, elements, metal, matched=True, mesh=mesh,
                       fixtures=frame, observation=observation)


def solve(out, binary, performer, model, *, first=1, last=236, metal=None, effort=.79,
          rehearse=False, grip=None):
    """Run from rest. Four contacts, eight power ports, no sampled excitation."""
    import viola_player
    from cello_alloy import shielded_effusivity
    from violin_hands import PREPARE
    if rehearse and grip is not None:
        raise ValueError("Supply either a previous rehearsal or a request to practise")
    commands = out/"grip-commands.f64" if rehearse else None
    trial = None if grip is None else np.memmap(grip, "<f8", "r").reshape(-1, 5)
    wires, fluid, radii = instrument(metal)
    axial, ribbon, transverse, offsets = bow(wires)
    position, control, clock, notes = viola_player.play(
        performer, out, wires, radii, GOLD_OPEN if metal else OPEN, first, last, effort=effort,
        commands=commands, trial=trial)
    print(len(notes), "attacks,", len(position)-1, "ms", flush=True)
    if rehearse:
        # Carry the preparatory grasp through the Rust trial and the
        # independent replay. Its 150 ms never enter the performance.
        position = np.pad(position, (PREPARE, 0), mode="edge")
        control = np.pad(control, ((PREPARE, 0), (0, 0), (0, 0)), mode="edge")
    else:
        with (out/"hands.npz").open("xb") as f:
            np.savez(f, position=position, controls=control, bars=clock, notes=notes,
                     tuning=GOLD_OPEN if metal else OPEN, wires=wires, radii=radii, effort=effort)
    body = model[0]
    with (out/"drive.bin").open("xb") as f:
        for row in ([len(position)-1, len(body)], axial, [AFTERLENGTH], wires, body,
                    np.column_stack((position, control.reshape(-1, 16))), ribbon):
            np.ascontiguousarray(row, dtype="<f8").tofile(f)
        fluid.tofile(f)
        if metal is not None:
            np.full(4, shielded_effusivity(metal), dtype="<f8").tofile(f)
        np.array(transverse, dtype="<f8").tofile(f)
    axes = shell.bow_axes(BRIDGE[:, :2], wires[:, 6], wires[:, 0], MESH)
    roll = -np.diff(offsets)*np.diff(np.arctan2(axes[:, 1], axes[:, 0]))/2
    with (out/"pivot.f64").open("xb") as f:
        termination(wires, metal)[2].astype("<f8").tofile(f)
    settings = ["--short-spans", "--grooves", *map(str, grooves(wires, radii)),
                "--termination", out/"pivot.f64", "--fingers", out/"returns.f64",
                "--shared-bow", *map(str, offsets),
                "--pivot-clear", str(viola_player.arm.HANDOVER_MS/1000), *map(str, roll),
                "--incline", "--board"]
    if rehearse:
        subprocess.run([binary, out/"drive.bin", out/"grip.f64", *settings, "--rehearse-grip",
                        commands], check=True, timeout=3200)
        return
    subprocess.run([binary, out/"drive.bin", out/"ports.bin", *settings, "--contact-loads",
                    out/"contact.bin", "--edge-states", out/"edges.bin"], check=True, timeout=3200)
    count = (len(position)-1)*(RATE//1000)
    for file, columns in (("ports.bin", 29*4), ("edges.bin", 1), ("contact.bin", 1)):
        if (out/file).stat().st_size != count*columns:
            raise ValueError(f"Unexpected solver clock or strip count in {file}")
