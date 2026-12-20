"""Build live violin coefficients from the Concert assembly, with no takes or score."""
from pathlib import Path
import os
import sys
import numpy as np
from scipy.signal import resample_poly
import violin as v


def export(basis, target):
    wires = v.instrument(True)[0]
    model = v.assembly(basis, wires, Path(os.environ["BEAM_ELEMENTS"]), {}, concert=True)
    # The live ribbon drives the four tangential ports. Keep all body modes
    # (rad/s, loss/s, four signed velocities per unit modal velocity).
    assert model[0].shape == (178, 10)
    modes = model[0][:, :6]
    # 96 kHz force to 48 kHz receiver. The response of a unit input held
    # constant must retain its sum when the filter is decimated.
    pair = [resample_poly(v.hall(model, 32, capsule=p)[:4], 1, 2, axis=1)*2
            for p in v.front_pair()]
    h = np.stack(pair, axis=1)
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
