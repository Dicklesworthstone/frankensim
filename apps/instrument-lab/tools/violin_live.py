"""Build live violin coefficients from the Concert assembly, with no takes or score."""
from pathlib import Path
import argparse
import json
import os
import numpy as np
from modal_response import crossed_pair, resample_kernels
import violin as v


def live_pair():
    """ORTF on the high stand from the Concert listening trials."""
    return crossed_pair(v.SOURCE, [-.22, .76, .65], 1.6, spacing=.17, opening=np.deg2rad(110.))


def export(basis, target, *, plates=None, seated=False):
    # Keep the live player's 26 mm neutral contact and reproject the
    # eight directions there, including the paths to both microphones.
    wires = v.instrument(True)[0]
    card = json.loads((v.DATA/"instruments/descriptions/violin/cannone-live.json").read_text())
    if plates is not None:
        from violin_plates import AIR, seating
        card = card["graduated"]
        if AIR != card["cavity_hz"]:
            raise ValueError("Wrong cavity band for the live player")
    # rad/s, loss/s, four tangential then four normal notch velocities.
    # A keyboard cannot wait for the wood above the band of its air.
    model = v.assembly(basis, wires, Path(os.environ["BEAM_ELEMENTS"]), {}, concert=True,
                       recoil=plates is not None, plates=plates, seated=seated,
                       band=card.get("cavity_hz"))
    if model[0].shape != (card["body_modes"], 10):
        raise ValueError("Wrong live violin basis")
    modes = model[0]
    # 96 kHz force to 48 kHz receiver. The response of a unit input held
    # constant must retain its sum when the filter is decimated.
    h = resample_kernels((v.hall(model, 32, capsule=p) for p in live_pair()), 1, 2)
    energy = (h*h).sum(axis=2)
    for n in (12000, 24000, 48000, 96000):
        print(n, "worst omitted energy fraction", ((h[:, :, n:]**2).sum(axis=2)/energy).max())
    print("range", h.shape, abs(h).max(), energy, flush=True)
    with target.open("xb") as file:
        for x in (wires, modes):
            x.astype("<f8").tofile(file)
        h.astype("<f4").tofile(file)
    if plates is not None:
        with Path(str(target)+".json").open("x") as file:
            json.dump(dict(model=v.digest(target), graduation=seating(plates), seated=seated), file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basis", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--plates", type=Path, help="Seated, graduated plate assembly")
    parser.add_argument("--seated", action="store_true", help="Load the body at the player's jaw and shoulder")
    export(**vars(parser.parse_args()))
