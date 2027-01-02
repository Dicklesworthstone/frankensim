"""The playable viola. No recital notes, excitation or pressure samples."""
import json

import numpy as np

import viola as v
from modal_response import resample_kernels
from viola_player import HOLD, arm, hand, posture


def mechanics(model):
    """SI input rows for fs-sliding-spans. Project the same crown, pivot
    and four tangential and four normal ports as the offline performance.
    """
    wires, _, radii = v.instrument()
    hair = v.hair_card()
    axial, ribbon, trans, offsets = v.bow(wires)
    length, _, swing = v.termination(wires)
    # The live pivot assumes a uniform bar. Preserve the moment about
    # the gut by giving the uniform bar the same I/L² at its end.
    density = 1210.
    effective = wires[:, 1].sum()/length/swing[0, 0]**2
    scale = wires[2, 0]
    spacing = (v.NUT[-1, 0]-v.NUT[0, 0])/3
    slope = .004/v.BOARD
    header = [4, scale, spacing, slope, length, 3*effective/density, density, arm.ARM,
              axial[2], ribbon[0], trans[0]/2, hair["density"], trans[1]/2,
              hair["viola_bow_hair_count_estimate"]/2, hair["young_modulus_dynamic"],
              hair["kelvin_voigt_young_viscosity_pw98_model"], trans[3], trans[4]]
    losses = posture.CARD["return"]
    rows = [[*w, dx, v.AFTERLENGTH, 0., 0., *(losses[i] for i in ("tail", "nut", "pad", "spreading"))]
            for w, dx in zip(wires, offsets, strict=True)]
    body = model[0]
    card = np.concatenate((header, np.ravel(rows), body.ravel())).astype("<f8")
    if body.shape[1] != 10 or not np.isfinite(card).all():
        raise ValueError("Expected a finite eight-port assembly")

    nut, bridge = (a[:, [0, 2, 1]]*[1, 1, -1] for a in (v.NUT, v.BRIDGE))
    origin, basis, _ = posture.board(nut, bridge, slope)
    fingers, geometry = posture.bow_hold(origin, basis)
    axes = v.shell.bow_axes(v.BRIDGE[:, :2], wires[:, 6], wires[:, 0], v.MESH)
    grip = np.r_[HOLD["mass_kg"]*9.80665*np.cos(np.deg2rad(HOLD["tilt_degrees"])),
                 HOLD["balance_m"]-HOLD["heel_m"]-hand.THUMB_AT, hand.THUMB_AT,
                 HOLD["moment_limit_nm"], HOLD["thumb_rest_n"], HOLD["opposition"],
                 np.arctan2(axes[:, 1], axes[:, 0]),
                 np.column_stack((geometry["grasp"], fingers[:, 9:], hand.LEVERS, HOLD["preload_n"])).ravel(),
                 hand.SUPPORT.ravel()]
    bounce = HOLD["bounce"]
    # Scale the study bow inertia with the mass. Stiffness and hand
    # recovery are assumptions shared with the violin player.
    suspension = [bounce["inertia_kg_m2"]*HOLD["mass_kg"]/posture.CARD["hold"]["mass_kg"],
                  bounce["lift_m"], bounce["return_s"], HOLD["mass_kg"],
                  bounce["midspan_n_m"], bounce["held_q"]]
    mounts = dict(nut=v.NUT.tolist(), bridge=v.BRIDGE.tolist(), radii=radii.tolist())
    left = dict(**mounts, fingerTensions=True, board=scale, spacing=spacing, slope=slope,
                wires=[dict(length=w[0]) for w in wires], posture=geometry)
    return card, dict(**mounts, wires=wires.tolist(), gold=False, tuning=list(v.OPEN), hand=left,
                      grip=grip.tolist(), suspension=suspension, modes=len(body),
                      crossing=[HOLD["sweep_speed_mps"], HOLD["wrist_extension_m"]],
                      # Semitones, minimum hair station and minimum return
                      # leg (metres). Allow the 6 mm wrist excursion too.
                      travel=[18, .020, .090], cardBytes=card.nbytes,
                      ringFrames=48000*posture.CARD["ring_seconds"])


def export(folder, model, kernels):
    """The same stereo pair. Convert the unit impulse, preserving its DC
    transfer. Keep the shortest whole seconds with <3 ppm of energy omitted
    in every port. The convolution in Web Audio has normalization disabled.
    """
    card, setup = mechanics(model)
    h = resample_kernels(kernels, 1, 2)
    if h.shape[:2] != (8, 2) or not np.isfinite(h).all():
        raise ValueError("Expected eight stereo radiation paths")
    energy = (h*h).sum(axis=2)
    if np.any(energy <= 0):
        raise ValueError("One bridge port is inaudible")
    for n in range(48000, h.shape[2]+48000, 48000):
        loss = ((h[:, :, n:]**2).sum(axis=2)/energy).max()
        if loss < 3e-6:
            break
    setup.update(frames=min(h.shape[2], n), omitted=float(loss))
    folder.mkdir()
    with (folder/"model.bin").open("xb") as f:
        card.tofile(f)
        h[:, :, :n].astype("<f4").tofile(f)
    with (folder/"setup.json").open("x") as f:
        json.dump(setup, f, allow_nan=False, separators=(",", ":"))
    print("Live pair", setup["modes"], "modes,", setup["frames"], "frames, omitted", loss)
