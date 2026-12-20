"""Build live violin coefficients from the Concert assembly, with no takes or score."""
from pathlib import Path
import os
import sys
import numpy as np
from modal_response import crossed_pair, resample_kernels
import violin as v


def live_pair():
    """ORTF on the high stand from the Concert listening trials."""
    return crossed_pair(v.SOURCE, [-.22, .76, .65], 1.6, spacing=.17, opening=np.deg2rad(110.))


def export(basis, target):
    wires = v.instrument(True)[0]
    model = v.assembly(basis, wires, Path(os.environ["BEAM_ELEMENTS"]), {}, concert=True)
    # rad/s, loss/s, four tangential then four normal notch velocities.
    assert model[0].shape == (178, 10)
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


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
