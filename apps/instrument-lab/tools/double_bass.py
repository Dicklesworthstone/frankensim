"""Jóhannsson four-string assembly for the Martín recital and its live player.

SI units. Coordinates are those of bass-h19-s2d.tsv, Y toward the back.
This is a description. It contains no excitation, sound data or time step.
"""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

import cello_shell as shell
import cello_player as hand
from cello_prelude import DATA, STEEL, hair_card
from elastic_alloy import axial_load, properties, served_twist, shielded_effusivity
from guitar_hands import anatomy

GEOMETRY = DATA / "instruments/geometry/double-bass-johannsson-shell"
TABLE = GEOMETRY / "bass-h19-s2d.tsv"
DESCRIPTION = DATA / "instruments/descriptions/double-bass/recital.json"
SPEC = json.loads(DESCRIPTION.read_text())
OPEN = tuple(SPEC["open"])
STATION = SPEC["station_m"]
SCALE = SPEC["scale_m"]
AFTER = SPEC["afterlength_m"]
RADIUS = .072
TIP_WIDTH = .102
NUT_WIDTH = .045
NUT_Y = -.014
BOARD = .95


def contacts():
    """Project the maker's four slots to the actual bridge crest nodes."""
    crest = np.array([[-42.5, -188.25], [-14.17, -190.75],
                      [14.17, -190.00], [42.50, -181.00]]) * .001
    nodes = next(n for name, n, _, _ in shell.geometry(TABLE.read_bytes()) if name == "bridge")
    distance = np.linalg.norm(nodes[None, :, :2]-crest[:, None, :], axis=2)
    bridge = nodes[distance.argmin(axis=1), :3]
    if distance.min(axis=1).max() > .0026:
        raise ValueError("Unresolved bridge crest")
    x = np.linspace(-.0185, .0185, 4)
    y = NUT_Y + RADIUS-np.sqrt(RADIUS**2-x*x)
    z = bridge[2, 2]+np.sqrt(SCALE**2-(x[2]-bridge[2, 0])**2-(y[2]-bridge[2, 1])**2)
    return np.stack((bridge, np.column_stack((x, y, np.full(4, z)))), axis=1)


MESH = shell.ShellMesh(TABLE, GEOMETRY/"top-plate-fhole-conductance-ellipse.tsv",
                       7, (.17, .24), .012, .045, .056, contacts(),
                       cavity_limit=2*np.pi*1400/shell.C, upper_hz=None,
                       fastening=shell.FASTENING, oblique=True)
NUT, BRIDGE = shell.setup(MESH)
LENGTHS = np.linalg.norm(BRIDGE-NUT, axis=1)


def instrument(metal=None):
    """Describe the installed wires. Tension is the static setting of the pegs."""
    get = properties(SPEC["wound_pack"])
    eta = get("loss_factor_tension_bass_surrogate", "1")
    loss = get("loss_factor_bending_bass_surrogate", "1")
    q = SPEC["twist_q"]
    wires, radii = [], []
    for i, tag in enumerate(("e1", "a1", "d2", "g2")):
        f = 440*2**((OPEN[i]-69)/12)
        length = LENGTHS[i]
        # The nominal solo set is in fourths. Preserve its mass when lowering
        # the first wire. Use the concert pitch, not measured performance F0.
        mu = SPEC["tension_lbf"][i]*4.4482216152605/(2*SCALE*440*2**((30+5*i-69)/12))**2
        bound = "bending_stiffness_bass_"+tag
        ei = np.sqrt(get(bound+"_lo", "N*m^2")*get(bound+"_hi", "N*m^2"))
        tension = axial_load(length, mu, ei, 2*length*f)
        if metal is None:
            scale = np.sqrt(mu/get("linear_density_bass_"+tag, "kg/m"))
            radius = scale*.5*get("diameter_bass_"+tag, "m")
            core = STEEL[0]*np.sqrt(4*np.pi*ei/STEEL[1])
            twist = served_twist(ei/STEEL[2], core, mu-core)
            speed = np.sqrt(twist/(.5*mu*radius**2))
            row = [length, tension, mu, ei, eta, loss, STATION, speed/(2*length), .5*mu*speed, q]
        else:
            row, diameter = metal.wrapped_rod(length, tension, .97*metal.proof, f, STATION,
                                              friction=eta, bending_loss=loss, twist_quality=q)
            radius = diameter/2
        wires.append(row)
        radii.append(radius)
    return np.array(wires), np.array(radii)


def mechanics(wires, body, metal=None):
    """Binary fs-sliding-spans card. The two Gauss strips share the ribbon."""
    c = hair_card()
    bow = SPEC["bow"]
    tail = SPEC["tailpiece"]
    header = [
        4, SCALE, (NUT[-1, 0]-NUT[0, 0])/3, SPEC["clearance_slope"],
        tail["length_m"], tail["volume_m3"], metal.density if metal else tail["density_kg_m3"],
        bow["normal_limit_n"], c["double_bass_bow_hair_length_frog_to_tip"],
        c["double_bass_bow_ribbon_width"], c["double_bass_bow_hair_ribbon_mass"]/2,
        c["density"], bow["tension_n"]/2, c["double_bass_bow_hair_count_estimate"]/2,
        c["young_modulus_dynamic"], c["kelvin_voigt_young_viscosity_pw98_model"], bow["hair_q"],
        bow["modes"],
    ]
    xyz = BRIDGE+(NUT-BRIDGE)*(STATION/LENGTHS)[:, None]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))]
    slots = arc[-1]/2-arc
    whole = np.exp(-np.pi*wires[:, 4])
    rows = [[*wire, slots[i], AFTER, 0., 0., whole[i], whole[i], whole[i]**3, 0.]
            for i, wire in enumerate(wires)]
    if body.ndim != 2 or body.shape[1] != 10 or not (0 < len(body) <= 2048):
        raise ValueError("Expected up to 2048 mass-normalized modes and eight signed ports")
    values = np.concatenate((header, np.ravel(rows), body.ravel())).astype("<f8")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite input")
    return values


def performer(metal=None):
    """Overhand hold. Reuse the measured human hand and finger links."""
    axes = shell.bow_axes(BRIDGE[:, :2], np.full(4, STATION), LENGTHS, MESH)
    angles = np.arctan2(axes[:, 1], axes[:, 0])
    fingers = np.column_stack((hand.GRASP, hand.MIDDLE, hand.PULP, hand.LEVERS, hand.PINCH))
    bow = SPEC["bow"]
    grip = np.r_[bow["mass_kg"]*9.80665, bow["balance_m"], hand.THUMB_AT,
                 bow["moment_limit_nm"], hand.OPPOSITION, angles, fingers.ravel(),
                 hand.SUPPORT.ravel()]
    digit = anatomy()[1]
    digit[:3] = hand.LINKS[0, :3].tolist()
    return dict(grip=grip.tolist(), finger=[*digit, *SPEC["pluck_pose"]],
                pluck=SPEC["pluck_m"], travel=SPEC["travel"],
                effusivity=shielded_effusivity(metal) if metal else 0.)


def assembly(basis, elements, observation, metal=None, *, upper=None, mesh=MESH):
    """The same geometry, supports and air for both materials."""
    from double_bass_frame import Fittings
    wires, _ = instrument(metal)
    mesh = replace(mesh, upper_hz=upper)
    return shell.modes(basis, wires, elements, metal, matched=True, mesh=mesh,
                       fixtures=Fittings(mesh, metal) if elements else None, observation=observation)
