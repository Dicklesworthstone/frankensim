from pathlib import Path
import tempfile
import unittest

from percussion_cases import public_piece, rows


class PublicDrumCards(unittest.TestCase):
    def test_generated_native_inputs_match_the_kit_estimates(self):
        # Pinned kit .fsd rows, in SI. Only the snare has a 3-mil resonant film.
        expected = {
            "kick": ((0.2719, 0.4064, 0.2794), (1300, 1100), .000254, (40, 300)),
            "snare": ((0.1703, 0.1651, 0.1778), (3000, 1500), .0000762, (80, 800)),
            "tom-10": ((0.1195, 0.2032, 0.1270), (2600, 2600), .000254, (80, 700)),
            "tom-12": ((0.1449, 0.2286, 0.1524), (2300, 2300), .000254, (65, 700)),
            "tom-14": ((0.1703, 0.3048, 0.1778), (2100, 2100), .000254, (55, 550)),
            "floor-16": ((0.1957, 0.4064, 0.2032), (1900, 1700), .000254, (45, 400)),
        }
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for piece, (geometry, tension, resonant_film, band) in expected.items():
                with self.subTest(piece=piece):
                    args = public_piece(piece, root)["args"]
                    card = list(rows(Path(args[args.index("--drum-spec") + 1])))
                    fields = {r[0]: r[1:] for r in card if r[0] != "head"}
                    for actual, target in zip(fields["geometry"], geometry, strict=True):
                        self.assertAlmostEqual(float(actual), target)
                    self.assertEqual(tuple(map(int, fields["band_hz"])), band)
                    self.assertEqual(fields["mesh"], ["5", "32"])
                    self.assertIn("ambient", fields)
                    heads = {r[1]: r[2:] for r in card if r[0] == "head"}
                    for i, name in enumerate(("batter", "resonant")):
                        film, young, poisson, density, load, loss = heads[name]
                        self.assertEqual(float(film), (.000254, resonant_film)[i])
                        self.assertEqual((float(young), float(poisson), float(density)),
                                         (4e9, .38, 1390))
                        self.assertEqual(float(load), tension[i])
                        self.assertEqual(loss, "stated-unknown")
            public_piece("snare-off", root)
            self.assertEqual((root / "snare.fsd").read_bytes(), (root / "snare-off.fsd").read_bytes())


if __name__ == "__main__":
    unittest.main()
