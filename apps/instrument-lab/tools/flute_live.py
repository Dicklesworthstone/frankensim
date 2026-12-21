"""Live instrument card, or a separate contact trace for the recital."""
import gzip
import hashlib
import json
import sys

import numpy as np

from flute_allemande import AIRWAY, device, metal_card, performance, player, respiratory_card, score, sheet_text


def card():
    geometry, dimensions = device(128, 4, False)
    metal = metal_card("silver", geometry)
    # Sample our player's setup for an isolated breath. The live player
    # determines every attack time, pressure ramp and release from input.
    positions = []
    for key in range(62, 87):
        controls = player([[100, 1800, key, 1]], positions_only=True)
        positions.append(dict(pads=controls[100, 5:].tolist(),
                              attack=controls[115, :5].tolist(),
                              sustain=controls[260, :5].tolist()))
    return dict(geometry={**geometry, "metal": metal},
                device=list(map(float, (dimensions+" "+sheet_text(metal)).split())),
                positions=positions, body=respiratory_card(), tract=AIRWAY)


def contacts(expected):
    """Replay the exact player on the original millisecond clock."""
    controls, motion, state = performance(score(), contacts=True)
    if hashlib.sha256(controls).hexdigest() != expected:
        # Historical takes remain playable, without a mismatched hand.
        print("Different controls, omitting the player views", file=sys.stderr)
        return b""
    # Two displacements in µm, reaction in 0.1 mN, tension in mN,
    # ligament torque in µN m. Delta-code before compression. The
    # corresponding Int16 addition in the viewer wraps at 16 bits.
    # After the ten fingers, the same 16 SI channels as live --blow,
    # then reach, span and offset in µm for stepping across a closure
    # between two 120 Hz exposures. Keep even the lightest contact.
    scales = [1e6, 1e6, 1e4, 1e3, 1e6] * 10 + [
        10, 10, 1e6, 1e6, 1e4, 1e5, 1e6, 1e7, 1e6, 1e5,
        1e6, 1e6, 5e7, 5e7, 1e7, 1e7, 1e6, 1e6, 1e6]
    codes = np.rint(np.column_stack((state, motion, controls[:, [1, 3, 4]])) * scales)
    codes[:, 54] = np.where(motion[:, 4] > 0, np.maximum(1, codes[:, 54]), 0)
    if not np.all(np.abs(codes) <= 32767):
        raise ValueError("Contact trace out of range")
    packed = codes.astype("<i2")
    packed[1:] = np.diff(packed, axis=0)
    return gzip.compress(packed.tobytes(), compresslevel=6, mtime=0)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--hands":
        sys.stdout.buffer.write(contacts(sys.argv[2]))
    else:
        print(json.dumps(card(), allow_nan=False, separators=(",", ":")))
