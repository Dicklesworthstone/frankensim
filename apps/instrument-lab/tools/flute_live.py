"""Build geometry and playing positions only. No waveform or score data."""
import json

from flute_allemande import device, key_drives, key_travel, metal_card, player, sheet_text


def card():
    geometry, dimensions = device(128, 4, False)
    metal = metal_card("silver", geometry)
    # Sample our player's setup for an isolated breath. The live player
    # determines every attack time, pressure ramp and release from input.
    positions = []
    for key in range(62, 87):
        controls = player([[100, 1800, key, 1]])
        positions.append(dict(pads=controls[100, 5:].tolist(),
                              attack=controls[115, :5].tolist(),
                              sustain=controls[260, :5].tolist()))
    # Resolve clutches before entering the audio thread. A row selects
    # one of the shared finger strokes per vent, even on a partial move.
    drives = [[key_drives(p["pads"], q["pads"]) for q in positions] for p in positions]
    return dict(geometry={**geometry, "metal": metal},
                travel=key_travel().tolist(), drives=drives,
                device=list(map(float, (dimensions+" "+sheet_text(metal)).split())),
                positions=positions)


if __name__ == "__main__":
    print(json.dumps(card(), allow_nan=False, separators=(",", ":")))
