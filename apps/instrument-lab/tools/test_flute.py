"""Build the actual Cargo script. Keep test probes in a fresh directory."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from flute_allemande import RATE, PORTS, ROOT, device, pads, player, score
from flute_room import kernel


def pitch(signal):
    if np.std(signal) < 1e-8:
        raise ValueError("silent port")
    spectrum = abs(np.fft.rfft(signal*np.hanning(len(signal)), RATE))
    return np.argmax(spectrum[100:])+100


class Performance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = subprocess.run(["cargo", "-Zscript", "build", "--release", "--jobs", "2",
                                "--manifest-path", "tools/jet_pipe.rs", "--message-format=json"],
                               cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True, timeout=100)
        artifacts = [json.loads(line) for line in build.stdout.splitlines()]
        cls.binary, = [r["executable"] for r in artifacts
                       if r.get("executable") and r["target"]["name"] == "jet_pipe"]
        cls.lab = Path(tempfile.mkdtemp(prefix="jet-"))
        print("Retaining test traces in", cls.lab)
        cls.notes = [[100, 500, 69, 1], [500, 900, 76, 1]]
        cls.warm = cls.run_pipe("warm", player(cls.notes))

    @classmethod
    def run_pipe(cls, name, gestures, cold=False):
        out = cls.lab/name
        out.mkdir()
        (out/"device.txt").write_text(device(128, 4, cold)[1])
        gestures.tofile(out/"controls.f32")
        subprocess.run([cls.binary, out, "angle"], check=True, timeout=25)
        return np.fromfile(out/"ports.f32", "<f4").reshape(-1, PORTS+6)

    def test_g2_fingering_and_pitch(self):
        # Frequency in the radiated field, never an input to the executable.
        self.assertLess(abs(pitch(self.warm[12000:22000,0])-440), 12)
        self.assertLess(abs(pitch(self.warm[32000:40000,0])-659.26), 15)
        self.assertLess(np.max(abs(self.warm[-2400:,0])), 1e-5)

    def test_g3_cooling(self):
        cold = self.run_pipe("dry", player(self.notes), True)
        ratio = pitch(cold[12000:22000,0])/pitch(self.warm[12000:22000,0])
        self.assertTrue(.945 < ratio < .979, ratio)

    def test_g5_replay_and_history(self):
        np.testing.assert_array_equal(self.warm, self.run_pipe("repeat", player(self.notes)))
        # Both approaches must use the same tongue gesture on the leap.
        other = [[100,500,67,1], self.notes[1]]
        np.testing.assert_array_equal(player(self.notes)[525:], player(other)[525:])
        alt = self.run_pipe("alt", player(other))
        self.assertGreater(np.std(self.warm[25200:26000,1]-alt[25200:26000,1]), 1e-7)

    def test_g0_no_supply_and_closed_ports(self):
        u = player(self.notes)
        u[:,0] = 0
        silent = self.run_pipe("rest", u)
        self.assertFalse(np.any(silent))
        with self.assertRaises(ValueError):
            pitch(silent[:,0])
        self.assertFalse(np.any(self.warm[:,6:9]))

    def test_g1_direct_arrival(self):
        # No image arrives before the direct source 1.524 m away.
        arrival = np.flatnonzero(kernel("recital", 0.0))[0]
        self.assertEqual(arrival, int(RATE*1.524/343.233814))

    def test_g0_score(self):
        events = score()
        self.assertEqual(len(events), 1022)
        self.assertEqual([sum(n[3]==b for n in events) for b in (1,19,20)], [30,8,15])
        self.assertEqual(events[-1][2:], [93,47])
        self.assertTrue(all(a[1]<=b[0] for a,b in zip(events,events[1:])))
        self.assertEqual(pads(88)[6:9], [1,0,0])
        self.assertEqual(pads(69), pads(81))


if __name__ == "__main__":
    unittest.main()
