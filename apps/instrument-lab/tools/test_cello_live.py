"""Checks the loss of the strings that cello_live.py hands to the live engine, against laws and measurements it does not use."""
import sys
import unittest

import numpy as np

import cello_live as live

p = live.p
sys.path.insert(0, str(p.DATA/"instruments/descriptions/cello"))
import derive_mounted_string_loss as d  # noqa: E402

BODY = np.ones((1, 10))


def rows(metal=None):
    wires = p.strings(metal, mounted=not metal)
    return wires, live.assembly(wires, BODY, metal)[18:90].reshape(4, 18)


class StringReturns(unittest.TestCase):
    def test_the_piece_behind_the_bridge(self):
        # The exact share that a rocking end takes from a stiff line, twice in a trip there and back.
        wires, card = rows()
        for wire, row, (_, _, rubbing, *_) in zip(wires, card, live.mountings(), strict=True):
            lowest = np.sqrt(wire[1]/wire[2])/2/p.AFTERLENGTH
            exact = (1-d.taken(lowest, wire[1], wire[2], wire[3], rubbing))*np.exp(-np.pi*wire[4])
            self.assertAlmostEqual(row[14], exact, delta=.02)
            self.assertLess(row[14], np.exp(-np.pi*wire[4]))

    def test_an_open_string_dies_as_on_played_cellos(self):
        # Percival's three cellos one by one: the card's fundamental lies among them, and a finger only takes more.
        measured = d.read(p.DATA/"instruments/descriptions/cello/open-string-decay-percival-2013.tsv")
        for midi, row, cellos in zip(p.OPEN, rows()[1], measured.values(), strict=True):
            rate = -np.log(row[15])*440*2**((midi-69)/12)
            first = [low[0] for _, _, *low in cellos]
            self.assertTrue(min(first)-1e-3 <= rate <= max(first)+1e-3, (midi, rate, first))
            self.assertLess(row[16], row[15])

    def test_gold_keeps_the_bench(self):
        metal = p.yellow_gold()
        wires, card = rows(metal)
        np.testing.assert_array_equal(card[:, 14], np.exp(-np.pi*wires[:, 4]))
        np.testing.assert_array_equal(card[:, 15], card[:, 14])


if __name__ == "__main__":
    unittest.main()
