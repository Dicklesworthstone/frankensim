import csv
import tempfile
import unittest
from math import pi
from pathlib import Path

import steinway_alloy as alloy


def read(path):
    with path.open() as file:
        return list(csv.DictReader(line for line in file if not line.startswith("#")))


def pitch(row):
    length,mass,tension,stiffness = (float(row[k]) for k in (
        "length_m","linear_density_kg_m","tension_n","flexural_rigidity_nm2"))
    return ((tension+stiffness*(pi/length)**2)/mass)**.5/(2*length)


class ConcertScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        out = Path(cls.folder.name)
        alloy.concert_scale(out/"steel.csv")
        cls.steel = read(out/"steel.csv")
        gold = alloy.yellow_gold()
        alloy.octave_scale(out/"gold.csv",gold,alloy.tube(gold)[1])
        cls.gold = read(out/"gold.csv")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_243_strings_pull_about_twenty_tonnes(self):
        self.assertEqual(sum(int(r["unison"]) for r in self.steel),243)
        # The frame's load was never entered. Published: about 20 tonnes.
        load = sum(int(r["unison"])*float(r["tension_n"]) for r in self.steel)/9806.65
        self.assertTrue(18<load<21,load)

    def test_every_string_has_the_offset_the_table_gives(self):
        setup = alloy.course_setup()
        for row in self.steel:
            cents = [float(c) for c in str(row["detune_cents"]).split()]
            self.assertEqual(len(cents),int(row["unison"]))
            self.assertEqual(cents,setup[int(row["midi"])]["string_cents"])
            self.assertLess(max(cents)-min(cents),4)

    def test_a4_and_the_stretch(self):
        f = {int(r["midi"]):pitch(r) for r in self.steel}
        self.assertAlmostEqual(f[69],442,places=6)
        self.assertGreater(f[108],442*2**(39/12))
        self.assertLess(f[21],442/16)

    def test_gold_sounds_an_octave_under_steel(self):
        for steel,gold in zip(self.steel,self.gold,strict=True):
            self.assertEqual(steel["midi"],gold["midi"])
            self.assertAlmostEqual(2*pitch(gold)/pitch(steel),1,places=9)
            for same in ("length_m","unison","strike_fraction","duplex_length_m","detune_cents"):
                self.assertEqual(steel[same],gold[same])
            self.assertLess(float(gold["hammer_mass_kg"]),float(steel["hammer_mass_kg"]))

    def test_a_single_string_refuses_a_second_offset(self):
        lines = alloy.COURSES.read_text().splitlines()
        at = next(i for i,line in enumerate(lines) if line.startswith("21\t"))
        lines[at] = "\t".join([*lines[at].split("\t")[:4],"1.0 -1.0","-"])
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder)/"courses.tsv"
            bad.write_text("\n".join(lines)+"\n")
            before,alloy.COURSES = alloy.COURSES,bad
            try:
                with self.assertRaises(ValueError):
                    alloy.course_setup()
            finally:
                alloy.COURSES = before


if __name__ == "__main__":
    unittest.main()
