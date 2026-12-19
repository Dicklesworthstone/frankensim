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
ROOMS = {"salon": ([7.8, 11.2, 5.1], (.12, .09, .18)),
         "hall": ([10.5, 16., 7.8], (.10, .10, .14)),
         "recital": ([8.6, 12.7, 5.7], (.16, .10, .22)),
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


def images(dimensions, mic=MIC, order=ORDER):
    cells = np.indices([2*order+1]*3).reshape(3, -1).T-order
    hits = abs(cells).sum(axis=1)
    cells = cells[(hits > 0) & (hits <= order)]
    return cells, cells*dimensions+np.where(cells % 2, dimensions-mic, mic)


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
    wall, floor, ceiling = map(diffuse_wall, alpha)
    walls = [(wall, wall), (wall, wall), (floor, ceiling)]
    air = air_propagation(RATE, SIZE, .5)
    locations = list(outlets(read("layout")))
    pair = room in ("salon", "hall")
    microphones = [BELL + [x, .29, .30] for x in (-.09, .09)] if pair else [MIC]
    # Both capsules see exactly the same unflanged bell angle. Its direct
    # pressure already includes the sampling aperture and flight time.
    # All other paths start from volume velocity at the corresponding rim.
    channels = []
    order = 32 if pair else ORDER
    for mic in microphones:
        cells, positions = images(dimensions, mic, order)
        pressure = read("flare" if pair else "broad").astype(float)
        for j, location in enumerate(locations):
            delta = positions-location
            if pair and j < 24:
                # Include the real cell once, with no wall hits. The open
                # holes are compact. The native bell stays directional.
                zero = np.zeros((1, 3), dtype=int)
                impulse = reflected_kernel(np.vstack((zero, cells)),
                                           np.vstack((mic-location, delta)), walls, air)
            else:
                impulse = reflected_kernel(cells, delta, walls, air)
            acceleration = RATE*np.diff(ports[:, j].astype(float), prepend=0.)
            pressure += oaconvolve(acceleration, impulse)[:count]
        channels.append(pressure)
    receiver = np.stack(channels, axis=1).astype("<f4")
    if not np.isfinite(receiver).all() or abs(receiver).max() >= 20:
        raise ValueError("Receiver outside playback range")
    with (folder/(room+".f32")).open("xb") as f:
        receiver.tofile(f)
    receipt = dict(room=room, dimensions=dimensions, alpha=alpha, images=len(cells),
                   channels=len(channels), order=order,
                   mic=[(m-BELL).tolist() for m in microphones],
                   parent=hashlib.sha256(source).hexdigest(),
                   pressure=hashlib.sha256(receiver).hexdigest())
    with (folder/(room+".json")).open("x") as f:
        json.dump(receipt, f)
    print(receipt, flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        solve(Path(sys.argv[1]), name)
