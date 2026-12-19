"""One-way specular exterior for a vertical wind instrument. Offline only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import oaconvolve
from room_boundary import air_propagation, cavity_paths, diffuse_wall

# Dimensions in metres, diffuse absorption estimates (walls, floor, ceiling).
# Timber recital room with plaster walls, or treated studio with carpet.
ROOMS = {"recital": ([8.6, 12.7, 5.7], (.16, .10, .22)),
         "studio": ([6.5, 9., 3.2], (.36, .5, .44))}
RATE, ORDER, SIZE = 48000, 18, 512
RHO = 101325*.028965/(8.314462618*293.15)
C = np.sqrt(101325*29.12/((29.12-8.314462618)*RHO))
BELL = np.array([3.65, 2.55, 1.])
MIC = BELL+[0., .45, 0.]


def outlets(layout):
    n = int(layout[7])
    keys = 10 + 4*(n+24) + 2 + 136*13
    for j in range(24):
        k = 10+4*(n+j)
        x, _, chimney, bore = layout[k:k+4]
        a = layout[keys+49+j]
        yield BELL+[(bore+chimney)*np.sin(a), (bore+chimney)*np.cos(a), layout[8]-x]
    yield BELL


def images(dimensions):
    cells = np.indices([2*ORDER+1]*3).reshape(3, -1).T-ORDER
    hits = abs(cells).sum(axis=1)
    cells = cells[(hits > 0) & (hits <= ORDER)]
    return cells, cells*dimensions+np.where(cells % 2, dimensions-MIC, MIC)


def reflected_kernel(cells, delta, walls, air):
    distance = np.linalg.norm(delta, axis=1)
    # Match the native receiver's 30 substep aperture delay. The backward
    # difference on outlet samples contributes half an output frame.
    time = distance*RATE/C + 30/3 - .5
    kernel = np.zeros(int(time.max())+SIZE+2)
    for i in range(0, len(time), 512):
        b = slice(i, i+512)
        impulses = cavity_paths(cells[b], delta[b], walls, air)
        integer = time[b].astype(int)
        indices = integer[:, None]+np.arange(SIZE)
        pressure = impulses*(RHO/(4*np.pi*distance[b, None]))
        fraction = (time[b]-integer)[:, None]
        for off, weight in enumerate((1-fraction, fraction)):
            kernel += np.bincount((indices+off).ravel(), (pressure*weight).ravel(),
                                  minlength=len(kernel))
    return kernel


def solve(folder, room):
    source = (folder/"take.json").read_bytes()
    take = json.loads(source)
    count = take["frames"]
    if take["rate"] != RATE:
        raise ValueError("Unexpected source clock")

    def read(name):
        array = np.memmap(folder/(name+".f32"), dtype="<f4", mode="r")
        if hashlib.sha256(array).hexdigest() != take["files"][name]:
            raise ValueError("Source changed " + name)
        return array

    ports = read("ports").reshape(count, 25)
    dimensions, alpha = ROOMS[room]
    cells, positions = images(dimensions)
    wall, floor, ceiling = map(diffuse_wall, alpha)
    walls = [(wall, wall), (wall, wall), (floor, ceiling)]
    air = air_propagation(RATE, SIZE, .5)
    echo = np.zeros(count)
    for j, location in enumerate(outlets(read("layout"))):
        impulse = reflected_kernel(cells, positions-location, walls, air)
        acceleration = RATE*np.diff(ports[:, j].astype(float), prepend=0.)
        echo += oaconvolve(acceleration, impulse)[:count]
    # The real cell is counted exactly once, with the native bell pattern.
    receiver = (read("broad")+echo).astype("<f4")
    if not np.isfinite(receiver).all() or abs(receiver).max() >= 20:
        raise ValueError("Receiver outside playback range")
    with (folder/(room+".f32")).open("xb") as f:
        receiver.tofile(f)
    receipt = dict(room=room, dimensions=dimensions, alpha=alpha, images=len(cells),
                   parent=hashlib.sha256(source).hexdigest(),
                   pressure=hashlib.sha256(receiver).hexdigest())
    with (folder/(room+".json")).open("x") as f:
        json.dump(receipt, f)
    print(receipt, flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        solve(Path(sys.argv[1]), name)
