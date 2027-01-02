"""Listener and stage layout in the occupied Worcester hall, metres."""
import numpy as np

from occupied_room import WORCESTER, port_response
from double_bass_frame import PIN

# A level soundboard facing the front, with the endpin on the stage.
ROOM = WORCESTER
SOURCE = (2.10, ROOM.size[1]/2+.50, -PIN[1])
FRAME = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., 1.]])
# Offsets in the axes of the specimen. The first two omnidirectional
# capsules are a spaced pair. The other listeners can hear a single point.
CAPSULES = {
    "left": (-.21, -2.40, .52), "right": (.21, -2.40, .52),
    "wing": (-2.30, -1.40, .60), "desk": (2.30, -1.40, .60),
    "ear": (.23, .37, .75), "stalls": (.70, -10.5, .28),
}


def stage():
    (depth, across, height), (x, y, z) = ROOM.size, SOURCE
    x0, x1, y0, y1 = ROOM.platform
    def capsule(key):
        u, v, w = CAPSULES[key]
        return [u, -v, w]
    return dict(size=[across, depth, height], source=[across-y, x, z],
                platform=[across-y1, across-y0, x0, x1], panelling=ROOM.panelling,
                pair=[capsule(k) for k in ("left", "right")],
                microphones=[capsule(k) for k in list(CAPSULES)[2:]])


def at(model, name, *, rays=2, **options):
    return port_response(model, ROOM, SOURCE, CAPSULES[name] @ FRAME.T, FRAME,
                         pressure=1., rays=rays, **options)
