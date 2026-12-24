"""Readers for the two instruments on the same sample clock, lever and piano.

Offline only. Index memory maps by event and by video frame so neither the
studio build nor a local contact study needs to load a movement into RAM.
"""
import csv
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

    def key_spans(self):
        """Half-open sample intervals. A restrike supersedes the returning key."""
        until = {}
        rows = sorted(range(len(self.notes)), key=lambda i: self.notes[i]["start"], reverse=True)
        for i in rows:
            key, start, end = (int(self.notes[i][k]) for k in ("key", "start", "end"))
            stop = min(end, until.get(key, end))
            if not 21 <= key <= 108 or start < 0 or stop <= start:
                raise ValueError("invalid or simultaneous stroke on one key")
            until[key] = start
            yield i, key, start, stop

    def write_guided_performance(self, out, left=None):
        """Send the actual key returns and pedal travel to the guided pads.

        Key dip is the reference front coordinate, including when the finger
        plays further in. The lever meets its spoon at 4.5 mm and is fully
        down at 10 mm. The 18 mm pedal has 3 mm of lost travel. Preserve the
        2 kHz observation clock and the acoustic solver's original launches.
        `left` is the solved left foot. Past half the soft pedal's throw the
        hammers of the next strokes meet one string fewer.
        """
        with (self.path/"performance.csv").open(newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if header != ["sample", "event", "key", "value"]:
                raise ValueError("unknown performance clock")
            events = [(int(n), kind, int(key), value) for n, kind, key, value in reader
                      if not (self.has_foot and kind == "sustain")]

        for i, key, start, stop in self.key_spans():
            count = (stop - start + LIMB - 1)//LIMB
            height = self[i][:count, 2].astype(float)
            if not np.isfinite(height).all():
                raise ValueError("invalid key trajectory")
            travel = np.clip((height - .0045)/.0055, 0., 1.)
            for n in np.flatnonzero(np.r_[True, np.diff(travel) != 0.]):
                events.append((start + int(n)*LIMB, "support", key, travel[n]))
        if self.has_foot:
            height = self[-1][:, 2].astype(float)
            if not np.isfinite(height).all():
                raise ValueError("invalid pedal trajectory")
            travel = np.clip((height - .003)/.015, 0., 1.)
            for n in np.flatnonzero(np.r_[True, np.diff(travel) != 0.]):
                events.append((int(self.index[-1]["start"]) + int(n)*LIMB, "sustain", 0, travel[n]))
        if left is not None:
            foot = Action(left)
            height = foot[-1][:, 2].astype(float)
            if not np.isfinite(height).all():
                raise ValueError("invalid soft pedal trajectory")
            down = (height >= .009).astype(int)
            for n in np.flatnonzero(np.diff(down, prepend=0)):
                events.append((int(foot.index[-1]["start"]) + int(n)*LIMB, "una_corda", 0, down[n]))
        events.sort(key=lambda e: e[0])
        with Path(out).open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(events)


class BoardTrace:
    """Surface and modal velocities of a single projected FE mesh."""
    def __init__(self, path):
        self.path = Path(path)
        self.model = json.loads((self.path/"model.json").read_text())
        self.r = self.model["boardCoordinates"]
        self.modes = floats(self.path/"modes.f32", 90)
        self.surface = floats(self.path/"surface.f32", 4 + self.r)
        self.mic = floats(self.path/"mic.f32")
        # A whole movement of modal motion takes 57 GB. The page needs its
        # rms over each frame, which can be taken while the board is solved.
        self.velocity = self.speed = None
        if (self.path/"speed.f32").exists():
            self.speed = floats(self.path/"speed.f32", self.r)
            if len(self.speed) != (len(self.mic) + STEP - 1)//STEP:
                raise ValueError("incomplete frame speeds")
        else:
            self.velocity = floats(self.path/"velocity.f32", self.r)
            if len(self.velocity) != len(self.mic):
                raise ValueError("incomplete receiver")
        self.guides = None
        if self.model.get("damperGuide") is not None:
            self.guides = floats(self.path/"guides.f32", 88)
            if len(self.guides) != (len(self.mic) + STEP - 1)//STEP:
                raise ValueError("incomplete guide positions")
        if len(self.modes) != self.r:
            raise ValueError("incomplete receiver")

    def speeds(self, first, end):
        """RMS modal velocity in each frame, so that beating is not aliased."""
        if self.speed is not None:
            return self.speed[first:end]
        # Release each page after packing it. Touching every row of the
        # long-lived mapping otherwise pins up to 10 GiB for this movement.
        lo, hi = first*STEP, min(end*STEP, len(self.velocity))
        v = np.memmap(self.path/"velocity.f32", mode="r", dtype="<f4",
                      offset=lo*self.r*4, shape=(hi-lo, self.r))
        return np.array([np.sqrt(np.mean(b*b, axis=0)) for b in
                         (v[i:i+STEP] for i in range(0, len(v), STEP))])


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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare the guided key and pedal events.")
    parser.add_argument("action", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--left", type=Path, help="the solved left foot (concert_action PLAN/left LEFT)")
    args = parser.parse_args()
    Action(args.action).write_guided_performance(args.out, args.left)
