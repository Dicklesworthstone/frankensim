"""Export live Castelbarco mechanics and two linear receivers, without a score."""
import argparse
import json
from pathlib import Path

import numpy as np

import cello_prelude as p
import cello_player as player


DESCRIPTION = json.loads((p.DATA / "instruments/descriptions/cello/castelbarco-live.json").read_text())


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
    string, position, weight = p.wolf_weight(p.strings())
    if metal:
        weight *= metal.density/8500.
    losses = p.fingertip_losses(wires, p.GOLD_OPEN if metal else p.OPEN)
    rows = []
    for i, (wire, offset) in enumerate(zip(wires, p.bow_stations(wires), strict=True)):
        reflection = np.exp(-np.pi*wire[4])
        sleeve = (position, weight) if string == i else (0., 0.)
        rows.append([*wire[:4], 0., 0., *wire[6:], offset, p.AFTERLENGTH, *sleeve,
                     reflection, reflection, reflection*np.exp(-2*np.pi*losses[i]),
                     DESCRIPTION["return"]["spreading"]])
    if body.ndim != 2 or body.shape[1] != 10 or not np.isfinite(body).all():
        raise ValueError("Expected angular frequency, damping and eight port velocities")
    return np.concatenate((header, np.ravel(rows), body.ravel())).astype("<f8")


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
    return dict(posture=player.posture(), grip=grip.tolist())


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
    radii = [c["diameter_"+tag]/2 for _, tag, c in p.string_cards()]
    geometry = dict(tuning=p.GOLD_OPEN if metal else p.OPEN, nut=nut.tolist(),
                    bridge=bridge.tolist(), radii=radii, modes=len(body), samples=keep,
                    scalePa=receiver["pascal_per_full_scale"], rate=p.RATE,
                    omittedEnergyFraction=omitted, **performer(wires))
    if metal:
        # Same shielded substrate as in the full-length solver.
        geometry["effusivity"] = p.shielded_effusivity(metal)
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
    wires = p.strings(metal)
    model = p.shell.modes(args.basis, wires, args.elements, metal)
    args.output.mkdir(exist_ok=True)
    export(args.output, wires, model[0], (p.recital_kernel(model, angle)
           for angle in (-np.pi/4, np.pi/4)), metal)
