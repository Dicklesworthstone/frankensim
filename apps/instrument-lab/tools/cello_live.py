"""Export live Castelbarco mechanics and two linear receivers, without a score."""
import argparse
import json
from pathlib import Path

import numpy as np

import cello_prelude as p
import cello_player as player
from guitar_hands import anatomy


DESCRIPTION = json.loads((p.DATA / "instruments/descriptions/cello/castelbarco-live.json").read_text())
# The strings, their planes and the body's ports all read the bow's place here.
p.BOW = DESCRIPTION["bow"]["station_m"]
UPPER = 5000.  # Hz. Modes above it reach the microphones but do not push back on the live strings.


def mountings():
    """What strings lose on a played wooden cello, C G D A (`derive_mounted_string_loss.py`): friction in stretching and in bending,
    the friction of an end that rocks in its notch (a moment of that times the rate of the slope), how far the pair is from the
    measured curve, and all that the open string's fundamental loses, in 1/s."""
    table = np.loadtxt(p.DATA/"instruments/descriptions/cello/mounted-string-loss.tsv", skiprows=3)
    if tuple(table[:, 0]) != p.OPEN:
        raise ValueError("Expected the four open strings from the bass side")
    return table[:, 1:]


def far_return(wires, rubbing):
    """What the piece of string behind the bridge gives back of a wave in one trip there and back, its own friction apart.

    Both its ends rock in a notch and rub as those of the speaking string do: a moment `rubbing` (N m s) times the rate of the slope.
    Two such ends take 8 c w^2/(speed^2 Z) of the energy, here at the piece's own lowest resonance, where it holds the bridge still.
    """
    tension, density = wires[:, 1], wires[:, 2]
    resonance = np.pi*np.sqrt(tension/density)/p.AFTERLENGTH
    return np.sqrt(1-8*rubbing*resonance**2*density/tension/np.sqrt(tension*density))


def assembly(wires, body, metal=None):
    """fs-sliding-spans card in SI, channels ordered from the bass side."""
    nut, _ = p.shell.setup()
    tail = DESCRIPTION["tailpiece"]
    hand = DESCRIPTION["hand"]
    hair = p.hair_card()
    mass, tension, _, quality, modes, _ = p.ribbon_modes()
    # Each quadrature strip owns half of the bundle.
    header = [
        len(wires), wires[2, 0], (nut[-1, 0]-nut[0, 0])/3, hand["clearance_slope"],
        tail["length_m"], tail["volume_m3"], metal.density if metal else tail["density_kg_m3"],
        hand["max_normal_load_n"], p.hair()[2], p.ribbon()[0], mass/2, hair["density"],
        tension/2, hair["cello_bow_hair_count_estimate"]/2, hair["young_modulus_dynamic"],
        hair["kelvin_voigt_young_viscosity_pw98_model"], quality, modes,
    ]
    tuning = p.GOLD_OPEN if metal else p.OPEN
    # The finger is the same one on any string, so what the mounting takes is not its doing.
    losses = p.fingertip_losses(p.strings(metal), tuning)
    hz = 440*2.**((np.array(tuning)-69)/12)
    # The open fundamental's return, and that of the piece behind the bridge.
    whole = behind = np.exp(-np.pi*wires[:, 4])
    if metal is None:
        played = mountings()
        # Measured whole on mounted strings, the air's drag included.
        whole = np.exp(-played[:, 4]/hz)
        behind = behind*far_return(wires, played[:, 2])
    rows = []
    for i, (wire, offset) in enumerate(zip(wires, p.bow_stations(wires), strict=True)):
        # Losses above the fundamental come from the string's own two factors.
        rows.append([*wire, offset, p.AFTERLENGTH, 0., 0.,
                     behind[i], whole[i], whole[i]*np.exp(-2*np.pi*losses[i]),
                     DESCRIPTION["return"]["spreading"]])
    if body.ndim != 2 or body.shape[1] != 10 or not np.isfinite(body).all():
        raise ValueError("Expected angular frequency, damping and eight port velocities")
    return np.concatenate((header, np.ravel(rows), body.ravel())).astype("<f8")


def carrier():
    """Bow that turns about the thumb, from the taper of its stick. SI units:
    inertia, ready height, return time, mass, stiffness and quality."""
    bow = DESCRIPTION["bow"]
    x, d = np.transpose(bow["diameters_mm"])/1e3
    s = np.linspace(0., bow["thumb_from_head_m"], 4001)
    lever = s[-1]-s
    bending = bow["young_modulus_pa"]*np.pi/64*np.interp(s, x, d)**4
    s_all = np.linspace(0., x[-1], 4001)
    line = bow["density_kg_m3"]*np.pi/4*np.interp(s_all, x, d)**2
    arm = s[-1]-s_all
    mass, length = p.ribbon_modes()[0], p.hair()[2]
    free = length-player.THUMB_AT
    head = (player.MASS*player.BALANCE-np.trapezoid(line*arm, s_all)
            - mass*(length/2-player.THUMB_AT))/lever[0]
    inertia = (np.trapezoid(line*arm**2, s_all) + head*lever[0]**2
               + mass*(free**3+player.THUMB_AT**3)/(3*length))
    # The engine asks for a uniform stick between supports under a load at
    # the middle. Give it the one that yields as much at the head.
    tip = 1/np.trapezoid(s**2/bending, s)
    return [inertia, bow["lift_m"], bow["return_s"], player.MASS,
            16*tip*(free/length)**3, bow["held_q"]]


def grooves(wires, nut, bridge, radii):
    """Sideways stiffness of each string against its bridge groove, N/m. The
    pull of its two bends presses it into a groove a little wider than itself."""
    x = .68*bridge[:, 0]
    slot = np.column_stack((x, 6*x**2-.073))
    drop = np.sqrt(p.AFTERLENGTH**2-np.sum((slot-bridge[:, :2])**2, axis=1))
    after = np.column_stack((slot-bridge[:, :2], -drop))
    bend = sum(v/np.linalg.norm(v, axis=1)[:, None] for v in (nut-bridge, after))
    ratio = DESCRIPTION["return"]["gold_guide"]["groove_radius_ratio"]
    return wires[:, 1]*np.linalg.norm(bend, axis=1)/((ratio-1)*np.asarray(radii))


def plucker():
    """The bow hand's index finger as fs_biomech::digit takes it, with the pose
    in which it plucks. Its bones are the ones drawn, its tissue the shared hand's."""
    pluck = DESCRIPTION["pluck"]
    card = anatomy()[1]
    card[:3] = player.LINKS[0, :3].tolist()
    return dict(at=pluck["place_m"],
                finger=[*card, *pluck["links_rad"], pluck["azimuth_rad"], pluck["tone"], 0.])


def performer(wires):
    """Live grip in SI, from the same player and support planes as the recital."""
    _, bridge = p.shell.setup()
    axes = p.shell.bow_axes(bridge[:, :2], p.BOW, wires[:, 0])
    angles = np.arctan2(axes[:, 1], axes[:, 0])
    fingers = np.column_stack((player.GRASP, player.MIDDLE, player.PULP,
                               player.LEVERS, player.PINCH))
    grip = np.r_[player.bow_weight(0.), player.BALANCE, player.THUMB_AT,
                 player.MOMENT_LIMIT, player.OPPOSITION, angles,
                 fingers.ravel(), player.SUPPORT.ravel()]
    return dict(posture=player.posture(), grip=grip.tolist(), suspension=carrier(),
                pluck=plucker())


def export(target, wires, body, receivers, metal=None):
    """One mechanical card and sixteen real pressure/force paths per material."""
    name = "gold" if metal else "wood"
    card = assembly(wires, body, metal)
    with (target / (name+".card")).open("xb") as file:
        card.tofile(file)
    receiver = DESCRIPTION["receiver"]
    keep = round(p.RATE*receiver[name+"_seconds"])
    omitted = 0.
    with (target / (name+".room")).open("xb") as file:
        for _, h in zip(range(2), receivers, strict=True):
            if h.shape[0] != 8 or h.shape[1] < keep or not np.isfinite(h).all():
                raise ValueError("Expected eight complete pressure paths per microphone")
            total = np.einsum("ij,ij->i", h, h)
            rest = np.einsum("ij,ij->i", h[:, keep:], h[:, keep:])
            if np.any(total <= 0):
                raise ValueError("Silent pressure path")
            omitted = max(omitted, float(np.max(rest/total)))
            h[:, :keep].astype("<f4").tofile(file)
    nut, bridge = p.shell.setup()
    radii = p.gauges(metal)
    geometry = dict(tuning=p.GOLD_OPEN if metal else p.OPEN, nut=nut.tolist(),
                    bridge=bridge.tolist(), radii=radii, modes=len(body), samples=keep,
                    scalePa=receiver["pascal_per_full_scale"], rate=p.RATE, hall=p.recital_card(),
                    omittedEnergyFraction=omitted, **performer(wires))
    if metal:
        # Same shielded substrate as in the full-length solver.
        geometry["effusivity"] = p.shielded_effusivity(metal)
        geometry["guides"] = grooves(wires, nut, bridge, radii).tolist()
    with (target / (name+".json")).open("x") as file:
        json.dump(geometry, file, allow_nan=False)
    print(name, len(body), "modes,", keep, "samples, worst omitted energy fraction", omitted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basis", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--gold", action="store_true")
    args = parser.parse_args()
    metal = p.yellow_gold() if args.gold else None
    wires = p.strings(metal, mounted=not metal)
    model = p.shell.modes(args.basis, wires, args.elements, metal, lined=True, matched=True)
    args.output.mkdir(exist_ok=True)
    export(args.output, wires, model[0][model[0][:, 0] < 2*np.pi*UPPER], (p.recital_kernel(model, 0., aside)
           for aside in p.EARS), metal)
