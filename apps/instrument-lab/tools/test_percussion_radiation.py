"""Wavelength-admission regression for the actual generated public-kit meshes."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from percussion_cases import DRUMS, PIECES, public_piece, rows


def longest_edge(stations, azimuths):
    # In an axisymmetric mesh, a triangle edge connects this ring or the next
    # across at most one azimuth cell (fs-plate's revolve, fs-couple's drum).
    angle = 2 * math.pi / azimuths
    largest = max(2 * r * math.sin(angle / 2) for r, _ in stations)
    for (r0, z0), (r1, z1) in zip(stations, stations[1:]):
        largest = max(largest, math.dist((r0, 0, z0), (r1 * math.cos(angle), r1 * math.sin(angle), z1)))
    return largest


def mesh_edge_bound(piece, inputs):
    if piece in DRUMS:
        records = list(rows(inputs / f"{piece}.fsd"))
        clear, depth, outer = map(float, next(r[1:] for r in records if r[0] == "geometry"))
        nr, az = map(int, next(r[1:] for r in records if r[0] == "mesh"))
        # Uniform radial head rings, bearing edge, then triangulated rigid
        # cylinder (acoustics.rs::drum_with_barrel). The bottom mirrors the top.
        axial = math.ceil(depth / (2 * math.pi * outer / az))
        rings = [(clear * j / nr, 0) for j in range(nr + 1)]
        rings += [(outer, depth * j / axial) for j in range(axial + 1)]
        return longest_edge(rings, az)
    records = list(rows(inputs / f"{piece}.profile"))
    az = int(next(r[1] for r in records if r[0] == "azimuths"))
    stations = [tuple(map(float, r[1:])) for r in records if r[0] == "station"]
    # A skin endpoint moves by at most half the local thickness along a unit
    # director. This bounds either skin's edges and the triangles around its rim.
    return longest_edge([(r, z) for r, z, _ in stations], az) + max(h for _, _, h in stations)


class PublicKitRadiationTests(unittest.TestCase):
    def test_all_generated_cards_resolve_their_top_frequency_on_the_actual_mesh(self):
        with TemporaryDirectory() as tmp:
            inputs = Path(tmp)
            for piece in PIECES:
                with self.subTest(piece=piece):
                    controls = public_piece(piece, inputs)["args"]
                    self.assertEqual(controls.count("--radiation-spec"), 1)
                    card = Path(controls[controls.index("--radiation-spec") + 1])
                    header, *settings = rows(card)
                    self.assertEqual(header, ["frankensim-radiation-preparation-v1"])
                    cfg = {key: values for key, *values in settings}
                    self.assertEqual(cfg["subdivisions"], ["0"])
                    lo, hi = map(float, cfg["band_hz"])
                    self.assertEqual(lo, 40)
                    edge = mesh_edge_bound(piece, inputs)
                    # Conservative lower bound for c in the public 20 °C air.
                    # Native BEM uses the maximum skin-triangle diameter and 6 ppw.
                    self.assertGreaterEqual(340 / (hi * edge), 6)
                    if piece in DRUMS:
                        self.assertEqual((cfg["image"], cfg["training_intervals"], cfg["max_order"]),
                                         (["collocation"], ["20"], ["8"]))
                    else:
                        self.assertEqual((cfg["image"], cfg["training_intervals"], cfg["max_order"]),
                                         (["reciprocal"], ["24"], ["12"]))
