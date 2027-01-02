"""Mechanical card, initial gestures and two unit pressure receivers for play.

Use the installed body and front pair from double_bass_recital. No excitation
or recorded sound belongs in the payload. The worklet advances every mode.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import double_bass as b
from double_bass_player import RATE, ORIGIN, commands, plan, setup
from double_bass_recital import CAPTURE, SEATS, load_body, load_seat
from elastic_alloy import yellow_gold
from modal_response import RingingTransfer


def receivers(paths, budget=3e-6):
    """Keep a whole number of quarter seconds at the native 48 kHz clock.
    Budget the omitted squared impulse over the full tail, separately per
    port, also accounting for rounding the retained IR to float32.
    """
    heads, tails = [], []
    for path in paths:
        h = load_seat(path)
        if isinstance(h, RingingTransfer):
            heads.append(h.onset)
            tails.append(h.ring_energy())
        else:
            heads.append(h)
            tails.append(np.zeros(8))
    n = max(x.shape[1] for x in heads)
    h = np.stack([np.pad(x, ((0, 0), (0, n-x.shape[1]))) for x in heads])
    if h.shape[:2] != (2, 8) or not np.isfinite(h).all():
        raise ValueError("Expected eight stereo pressure paths")
    h32 = h.astype("<f4")
    extra = np.asarray(tails)
    total = (h*h).sum(axis=2)+extra
    if not np.all(total > 0):
        raise ValueError("Silent pressure path")
    step = RATE//4
    for stop in range(step, n+step, step):
        k = min(n, stop)
        omitted = extra+(h[:, :, k:]**2).sum(axis=2)
        if np.any(omitted >= total*budget):
            continue
        rounding = ((h[:, :, :k]-h32[:, :, :k])**2).sum(axis=2)
        loss = float(np.max((omitted+rounding)/total))
        if loss < budget:
            return h32[:, :, :k], loss
    raise ValueError("Extend the finite impulse before exporting")


def export(root, folder, metal):
    wires, _ = b.instrument(metal)
    body = load_body(root/"body.npz")[0]
    card = b.mechanics(wires, body, metal)
    if card.tobytes() != (root/"mechanics.card").read_bytes():
        raise ValueError("Mounted body and current wire settings disagree")
    ir, loss = receivers([root/(ear+".npz") for ear in SEATS["pair"]])
    events = []
    setup(lambda frame, action, *args: events.append([action, *args]), metal)
    _, notes, extras = plan()
    # One complete call. These are frame-stamped *gestures*. The live host
    # runs them through the same arm, finger, strings and structure.
    call = [row for row in commands(notes, extras, ORIGIN, ORIGIN+5., metal=metal,
                                    detail=(), rehearse=False) if row[1] not in {e[0] for e in events}]
    m = dict(rate=RATE, scalePa=CAPTURE.full_scale, modes=len(body),
             frames=ir.shape[2], loss=loss, setup=events, call=call, gold=metal is not None)
    folder.mkdir()
    for index, name in enumerate(SEATS["pair"]):
        with (folder/(name+".bin")).open("xb") as f:
            ir[index].tofile(f)
    with (folder/"mechanics.card").open("xb") as f:
        card.tofile(f)
    with (folder/"setup.json").open("x") as f:
        json.dump(m, f, separators=(",", ":"), allow_nan=False)
    print(folder, m["modes"], "modes", ir.shape[2], "frames, largest squared error", loss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("body", type=Path)
    parser.add_argument("new_folder", type=Path)
    parser.add_argument("--gold", action="store_true")
    args = parser.parse_args()
    export(args.body, args.new_folder, yellow_gold() if args.gold else None)
