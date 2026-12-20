"""Readers for the two instruments on the same sample clock, lever and piano.

Offline only. Index memory maps by event and by video frame so neither the
studio build nor a local contact study needs to load a movement into RAM.
"""
import json
from pathlib import Path

import numpy as np

HZ = 48000
FPS = 120
STEP = HZ // FPS
LIMB = HZ // 2000
CONTACT = np.dtype([("sample", "<u4"), ("key", "u1"), ("members", "u1"),
                    ("flying", "u1"), ("pad", "u1"), ("crown", "<f4"), ("speed", "<f4"),
                    ("jack", "<f4"), ("bridge", "<f4"), ("bridge_rate", "<f4"),
                    ("reaction", "<f4"), ("force", "<f4", 3), ("wire", "<f4", 3),
                    ("elastic", "<f4", 3)])


def floats(path, cols=1):
    data = np.memmap(path, dtype="<f4", mode="r")
    return data.reshape(-1, cols) if cols != 1 else data


class Action:
    """Rows by stroke. Last row is the continuous foot and sustain lever."""
    def __init__(self, path):
        self.path = Path(path)
        self.index = np.genfromtxt(self.path/"action.csv", names=True, delimiter=",",
                                   dtype=None, ndmin=1, encoding="utf-8")
        self.data = floats(self.path/"action.f32", 11)
        n, rem = np.divmod(self.index["end"]-self.index["start"], LIMB)
        self.offset = np.r_[0, n.cumsum()]
        if rem.any() or (n <= 0).any() or self.offset[-1] != len(self.data):
            raise ValueError("broken action trace")
        self.has_foot = self.index["key"][-1] == 0
        self.notes = self.index[:-1] if self.has_foot else self.index
        if not np.array_equal(self.notes["index"], np.arange(len(self.notes))):
            raise ValueError("unexpected stroke order")

    def __getitem__(self, i):
        if i == -1 and self.has_foot:
            i = len(self.notes)
        if i < 0 or i >= len(self.index):
            raise IndexError(i)
        return self.data[self.offset[i]:self.offset[i+1]]

    def times(self, i):
        return (self.index["start"][i] + np.arange(len(self[i])) * LIMB) / HZ


class BoardTrace:
    """Surface and modal velocities of a single projected FE mesh."""
    def __init__(self, path):
        self.path = Path(path)
        self.model = json.loads((self.path/"model.json").read_text())
        self.r = self.model["boardCoordinates"]
        self.modes = floats(self.path/"modes.f32", 90)
        self.surface = floats(self.path/"surface.f32", 4 + self.r)
        self.velocity = floats(self.path/"velocity.f32", self.r)
        self.mic = floats(self.path/"mic.f32")
        if len(self.modes) != self.r or len(self.velocity) != len(self.mic):
            raise ValueError("incomplete receiver")


class Take(BoardTrace):
    """Full playback also needs the variable-width string frames and blows."""
    def __init__(self, path):
        super().__init__(path)
        self.strings = floats(self.path/"strings.f32")
        self.contacts = np.memmap(self.path/"strikes.raw", CONTACT, mode="r")
        self.frames = (len(self.mic) + STEP - 1) // STEP
        self.stations = int(self.strings[1])
        self.width = 9 + self.stations
        self.starts = np.empty(self.frames+1, np.int64)
        cursor = 0
        for i in range(self.frames):
            keys, n, r = self.strings[cursor:cursor+3]
            if not (0 <= keys <= 88 and n == self.stations and r == self.r):
                raise ValueError(f"invalid string frame {i}")
            self.starts[i] = cursor
            cursor += 19 + self.r + int(keys) * self.width
        if cursor != len(self.strings):
            raise ValueError("frame count disagrees with microphone")
        self.starts[self.frames] = cursor

    def frame(self, i):
        if not 0 <= i < self.frames:
            raise IndexError(i)
        y = self.strings[self.starts[i]:self.starts[i+1]]
        return y[:19], y[19:19+self.r], y[19+self.r:].reshape(-1, self.width)

    def blows(self, start=0, stop=None):
        """Collect interleaved hammer records, keeping simultaneous blows separate."""
        a = np.searchsorted(self.contacts["sample"], start)
        b = len(self.contacts) if stop is None else np.searchsorted(self.contacts["sample"], stop)
        window = self.contacts[a:b]
        by_key = np.argsort(window["key"], kind="stable")
        # The terminal sample belongs to the preceding blow.
        keys = window["key"][by_key]
        terminal = np.flatnonzero((window["flying"][by_key[:-1]] == 0) |
                                  (keys[1:] != keys[:-1]))
        groups = np.split(by_key, terminal + 1)
        for index in sorted((g for g in groups if len(g)), key=lambda g: g[0]):
            yield window[index]
