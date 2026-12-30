"""G0/G3. What the declared trumpeter asks of the body, over the whole piece."""
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
from scipy.signal import butter, sosfiltfilt

import trumpet_player as player

LIST = Path(__file__).parents[3] / "data/instruments/phrases/trumpet-voluntary.tsv"
SECONDS = 80.6


class Orders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notes = player.read(LIST)
        cls.timed = player.timed(cls.notes)
        cls.t, cls.courses, cls.strokes = player.play(cls.notes, SECONDS)
        cls.rows = player.rows(cls.courses, cls.strokes)

    def at(self, seconds, column):
        return np.interp(seconds, self.t, self.courses[:, column])

    def test_rows_cover_the_piece_and_order_fingers_when_the_body_steps(self):
        frames = self.rows[:, 0]
        self.assertEqual(frames.sum(), round(SECONDS * 48_000))
        self.assertTrue((frames >= 1).all() and (frames <= player.FRAMES).all())
        self.assertTrue(np.isfinite(self.rows).all())
        begins = np.r_[0, np.cumsum(frames)[:-1]]
        moved = np.flatnonzero((np.diff(self.rows[:, 9:], axis=0) != 0).any(1)) + 1
        self.assertGreater(len(moved), 100)
        self.assertTrue((begins[moved] % player.STRIDE == 0).all())
        # A row that is cut in two for a stroke leaves the other orders where they were.
        ends = np.cumsum(frames) / 48
        for column in (1, 2, 6, 8):
            whole = np.interp(ends, 1000 * self.t, self.courses[:, column - 1])
            self.assertLess(np.abs(whole - self.rows[:, column]).max(), 1e-9 + 1e-9 * np.abs(whole).max())

    def test_each_note_finds_its_fingers_down_and_its_tongue_lowered(self):
        wanted = {1: [], 2: [], 3: []}
        for at, piston, press in self.strokes:
            wanted[piston].append((at + player.LAG["brass"][0 if press else 1], press))
        for n, after in zip(self.timed, self.timed[1:] + [None]):
            middle = (n["on"] + n["stop"]) / 2
            down = "".join(str(v) for v in (1, 2, 3) if [p for a, p in wanted[v] if a <= middle][-1:] == [True])
            self.assertEqual(down, player.CHART[n["name"]][0], n["on"])
            # A tongue that has to end the note sets out before its end (the D5 of 28 ms at 51.3 s).
            home = player.PLAIN["shut"] if after and after["tongued"] else 0.0
            self.assertLess(self.at(min(n["on"] + 0.020, n["stop"] - home), 1), 0.02, n["on"])
            self.assertGreater(self.at(n["on"], 0), 1500, n["on"])

    def test_heavier_pistons_are_sent_off_earlier_and_nothing_else_changes(self):
        _, courses, strokes = player.play(self.notes, SECONDS, "gold")
        np.testing.assert_array_equal(courses, self.courses)
        self.assertEqual([s[1:] for s in strokes], [s[1:] for s in self.strokes])
        for (gold, _, press), (brass, _, _) in zip(strokes, self.strokes):
            slow, quick = (player.LAG[metal][0 if press else 1] for metal in ("gold", "brass"))
            self.assertGreater(slow, quick)
            self.assertAlmostEqual(gold + slow, brass + quick, places=12)

    def test_no_breath_is_drawn_while_a_note_sounds(self):
        drawing = self.courses[:, 0] < 0
        self.assertGreater(drawing.sum(), 1000)
        for n in self.timed:
            self.assertFalse(drawing[(self.t >= n["on"] - 0.09) & (self.t <= n["stop"] + 0.02)].any(), n["on"])
        nose = self.courses[:, 2] > 0
        self.assertTrue(nose.any())
        self.assertTrue((self.courses[nose, 0] <= 0).all(), "nobody blows a trumpet with the nose open")

    def test_the_tongue_is_shut_between_tongued_notes(self):
        for n, m in zip(self.timed, self.timed[1:]):
            if m["tongued"]:
                between = (self.t >= n["stop"] - 0.02) & (self.t <= m["release"])
                self.assertGreater(self.courses[between, 1].max(), 0.98, m["on"])

    def test_a_note_that_the_tongue_stops_keeps_its_breath_through_the_rest(self):
        stopped = [n for n in self.timed if n.get("shut")]
        self.assertTrue(stopped)
        without = [{k: v for k, v in n.items() if k != "shut"} for n in self.notes]
        _, faded, _ = player.play(without, SECONDS)
        for n in stopped:
            self.assertGreater(n["room"], player.BREATH_ENDS, "a shorter rest is the tongue's anyway")
            self.assertGreater(self.at(n["stop"] + 0.005, 1), 0.98, n["on"])
            self.assertGreater(self.at(n["stop"], 0), 0.8 * self.at((n["on"] + n["stop"]) / 2, 0), n["on"])
            self.assertLess(np.interp(n["stop"], self.t, faded[:, 0]), 0.6 * self.at(n["stop"], 0), n["on"])

    def test_the_tongue_is_asked_to_move_as_fast_as_players_tongues_do(self):
        # The gap over it is 5.5 mm when it is down. Horn players' tongue tips cover some 15 mm in 60 ms,
        # 25 cm/s (Iltis and others 2015). In the middle of an eased stroke the speed is 1.88 times its mean.
        # In the opening call and in the verse the player strikes harder, with a tip that crosses in 12 ms.
        speed = np.abs(np.diff(self.courses[:, 1])) * 5.5e-3 / np.diff(self.t)
        now = self.t[:-1]
        harder = []
        for a, b in (player.OPENING, player.VERSE):
            struck = [n for n in self.timed if a <= n["on"] < b]
            harder.append((now > struck[0]["release"] - 0.01) & (now < struck[-1]["stop"] + 0.1))
        self.assertLess(speed[~(harder[0] | harder[1])].max(), 1.88 * 0.25)
        for part in harder:
            self.assertGreater(speed[part].max(), 1.88 * 0.35)
            self.assertLess(speed[part].max(), 1.88 * 0.46)
        plain = [n for n in self.timed if n["tongued"] and player.stroke(n) is player.PLAIN]
        opens = [self.at(n["release"] + 0.012, 1) for n in plain]
        self.assertGreater(len(opens), 75)
        np.testing.assert_allclose(opens, 0.5, atol=0.05)

    def test_a_shake_keeps_one_embouchure_and_one_breath(self):
        lips = np.sqrt(self.courses[:, 5] / self.courses[:, 4]) / (2 * np.pi)
        shakes = [n for n in self.timed if n["how"] == "R" and n["stop"] - n["on"] < 0.1]
        self.assertGreater(len(shakes), 20)
        # The notes are 200 cents apart. The lips lean towards each by a quarter of that, and wander.
        # They change over before the finger does, by as much as the player says.
        self.assertEqual({n.get("ahead", 0) for n in shakes}, {0, 1})
        leans = []
        for n in shakes:
            way, edge = n.get("ahead", 0), (n["stop"] - n["on"]) / 4
            ahead = player.SWING[1][way]
            here = lips[(self.t > n["on"] - ahead + edge) & (self.t < n["stop"] - ahead - edge)].mean()
            leans.append(1200 * np.log2(here / player.SHAKE) * (1 if n["name"] == "D5" else -1))
            self.assertGreater(leans[-1], 10, n["on"])
            self.assertLess(leans[-1], 95, n["on"])
        self.assertAlmostEqual(np.mean(leans), 1200 * np.log2(1 + player.GIVE), delta=5)

    def test_lips_in_a_held_note_are_as_uneven_as_the_player_says(self):
        lips = np.log(self.courses[:, 5] / self.courses[:, 4]) / 2
        quick = sosfiltfilt(butter(2, player.RATES[0], "high", fs=1000, output="sos"), lips)
        held = [n for n in self.timed if n["stop"] - n["on"] > 0.7 and n["how"] != "R"]
        self.assertGreater(len(held), 10)
        for n in held:
            inside = (self.t > n["on"] + 0.2) & (self.t < n["stop"] - 0.1)
            self.assertAlmostEqual(quick[inside].std() / player.UNEVEN, 1, delta=0.15, msg=n["on"])

    def test_the_wandering_of_the_breath_leaves_the_strengths_that_were_read(self):
        drift = player.unwritten(player.wander(len(self.t), 1), self.t, self.timed)
        for n in self.timed:
            if not n["swell"]:
                inside = (self.t >= n["on"]) & (self.t < max(n["stop"], n["on"] + 0.03))
                self.assertLess(abs(drift[inside].mean()), 0.02, n["on"])
        self.assertGreater(np.abs(drift).max(), 0.3)

    def test_a_louder_note_asks_for_more_breath_and_nothing_else(self):
        again = [dict(n) for n in self.notes]
        k = next(i for i, n in enumerate(again) if n["how"] == "T" and n["stop"] - n["on"] > 1)
        again[k]["push"] *= 1.1
        _, louder, strokes = player.play(again, SECONDS)
        inside = (self.t > again[k]["on"] + 0.2) & (self.t < again[k]["stop"] - 0.3)
        ratio = louder[inside, 0] / self.courses[inside, 0]
        self.assertTrue(np.allclose(ratio, 1.1, atol=1e-9))
        self.assertEqual(strokes, self.strokes)
        self.assertTrue(np.array_equal(louder[:, 1:], self.courses[:, 1:]))

    def test_the_call_has_light_lips_and_a_note_of_the_tune_its_own(self):
        for n in self.timed:
            middle = (n["on"] + n["stop"]) / 2
            rule = player.LIP * player.hz("Bb4") / player.hz(n["name"]) * n.get("mass", 1.0)
            if n["on"] < player.CALL_ENDS:
                part = 1.0 if n["name"] == "F4" else 0.35
            else:
                part = player.HEFT.get(n["name"].rstrip("'"), 1.0)
            self.assertEqual(n["lips"].mass, part, n["on"])
            if n["how"] == "R":
                part = player.SHAKE_MASS     # whatever its two notes have elsewhere
            # In a short note the lips are still on their way from the last one.
            # One course can serve notes of several lengths: it ends where the note does.
            if n["stop"] - n["on"] > 0.25:
                reached = [q for q in n.get("loose", [(middle - n["on"], 1.0)]) if q[0] < n["stop"] - n["on"]]
                self.assertTrue(reached, n["on"])
                for s, share in reached:
                    self.assertAlmostEqual(self.at(n["on"] + s, 4) / rule, part * share, delta=1e-6, msg=(n["on"], s))

    def test_a_shake_does_not_take_over_the_lips_of_its_notes(self):
        shakes = [n for n in self.timed if n["how"] == "R"]
        with mock.patch.object(player, "HEFT", {}):
            _, alike, _ = player.play(player.read(LIST), SECONDS)
        for n, after in zip(shakes, shakes[1:]):
            if after["on"] == n["stop"]:
                held = (self.t > n["on"] + 0.03) & (self.t < after["on"] - 0.03)
                self.assertTrue(np.allclose(self.courses[held, 4] / alike[held, 4], 1, atol=1e-9), n["on"])

    def test_only_the_low_f_of_the_tune_rests_with_its_lips_wide(self):
        with mock.patch.object(player, "WIDE", {}):
            _, alike, strokes = player.play(player.read(LIST), SECONDS)
        gap, reach = player.WIDE["F4"]
        away = np.ones(len(self.t), bool)
        low = [k for k, n in enumerate(self.timed) if n["name"] == "F4" and n["on"] > player.CALL_ENDS]
        self.assertEqual(len(low), 4)
        for k in low:
            n, after = self.timed[k], self.timed[k + 1]
            held = (self.t > n["on"] + 0.08) & (self.t < n["stop"] - 0.03)
            self.assertTrue(np.allclose(self.courses[held, 7] / alike[held, 7], gap, atol=1e-9), n["on"])
            self.assertTrue(np.allclose(self.courses[held, 6] / alike[held, 6], reach, atol=1e-9), n["on"])
            away &= (self.t < self.timed[k - 1]["stop"] - 0.1) | (self.t > after["on"] + 0.1)
        np.testing.assert_array_equal(self.courses[away], alike[away])
        np.testing.assert_array_equal(self.courses[:, :6], alike[:, :6])
        self.assertEqual(self.strokes, strokes)

    def test_the_effort_of_the_call_moves_its_breath_and_nothing_else(self):
        call, tune = player.EFFORT
        self.assertLess(call, tune)             # its lips are lighter
        with mock.patch.object(player, "EFFORT", (call, call)):
            t, alike, strokes = player.play(self.notes, SECONDS)
        ends = next(n for n in self.timed if n["on"] > player.CALL_ENDS)["release"] - 0.1
        blown = (alike[:, 0] > 0) & (self.courses[:, 0] > 0)
        part = self.courses[blown, 0] / alike[blown, 0]
        self.assertTrue(np.allclose(part[t[blown] < ends], 1, atol=1e-12))
        self.assertTrue(np.allclose(part[t[blown] > ends + 0.2], tune / call, atol=1e-9))
        np.testing.assert_array_equal(alike[:, 1:], self.courses[:, 1:])
        self.assertEqual(strokes, self.strokes)

    def test_lips_of_another_mass_play_one_note_and_no_other(self):
        again = [dict(n) for n in self.notes]
        k = next(i for i, n in enumerate(again) if n["how"] == "T" and n["stop"] - n["on"] > 1)
        again[k]["mass"] = 0.75 * again[k].get("mass", 1.0)
        _, lighter, strokes = player.play(again, SECONDS)
        note = self.timed[k]
        inside = (self.t > note["on"] + 0.1) & (self.t < note["stop"] - 0.1)
        self.assertTrue(np.allclose(lighter[inside, 4] / self.courses[inside, 4], 0.75, atol=1e-9))
        # The pitch of the lips, the root of stiffness over mass, stays with the note.
        pitch = lambda c: np.sqrt(c[inside, 5] / c[inside, 4])
        self.assertTrue(np.allclose(pitch(lighter) / pitch(self.courses), 1, atol=1e-9))
        far = (self.t < note["on"] - 0.2) | (self.t > self.timed[k + 1]["on"] + 0.2)
        self.assertTrue(np.allclose(lighter[far], self.courses[far], rtol=1e-9))
        self.assertEqual(strokes, self.strokes)

    def test_lips_let_more_of_themselves_swing_inside_one_note(self):
        again = [{k: v for k, v in n.items() if k != "loose"} for n in self.notes]
        k = next(i for i, n in enumerate(again) if n["how"] == "T" and n["stop"] - n["on"] > 1)
        _, still, _ = player.play(again, SECONDS)
        again[k]["loose"] = [(0.1, 0.8), (0.5, 1.2)]
        _, moved, strokes = player.play(again, SECONDS)
        note, part = self.timed[k], moved[:, 4] / still[:, 4]
        for s, expected in ((0.05, 0.8), (0.1, 0.8), (0.3, 1.0), (0.5, 1.2), (0.8, 1.2)):
            self.assertAlmostEqual(np.interp(note["on"] + s, self.t, part), expected, 6)
        # The pitch of the lips stays, and so does every other note.
        self.assertTrue(np.allclose(moved[:, 5] / moved[:, 4], still[:, 5] / still[:, 4], rtol=1e-9))
        self.assertTrue(np.allclose(np.delete(moved, (4, 5), 1), np.delete(still, (4, 5), 1), rtol=1e-9))
        far = (self.t < note["on"] - 0.05) | (self.t > note["stop"] + 0.05)
        self.assertTrue(np.allclose(moved[far], still[far], rtol=1e-9))
        self.assertEqual(strokes, self.strokes)

    def test_an_unknown_word_in_the_list_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "list.tsv"
            path.write_text("0.5\tBb4\tT\t1.0\t0\t\t\tpuf=0.1\n")
            with self.assertRaisesRegex(ValueError, "puf"):
                player.read(path)


if __name__ == "__main__":
    unittest.main()
