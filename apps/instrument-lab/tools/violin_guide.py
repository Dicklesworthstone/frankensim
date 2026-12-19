"""Export the listening companion for the three published Chaconne takes."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


BARS = (1, 29, 73, 85, 89, 91, 121, 129, 133, 157, 177, 197, 201, 209, 241, 249, 257)
TAKES = ("08036d051f8a5566d3f7b6c650341f1403f07f8bdfa5bd22f829a2060f0bde7a",
         "798c6a3453831358f989127546e60a3769a0e5cabeb519db7f8127d17a3955ba",
         "c4810dd67d52fe6802ec5198da9999c953525a7a54e1920a9bd531af758fbfa1")


def ffmpeg(*args, data=b""):
    return subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", *args],
                          input=data, stdout=subprocess.PIPE, check=True, timeout=30).stdout


def encode(data):
    return base64.b64encode(data).decode("ascii")


def build(out, scratch, solid, gold, wound, wood_image, gold_image, movie):
    # Keep seekable FLACs in the lab so the browser gets exact durations.
    scratch.mkdir()
    book = {}
    clips = []
    opening = bytearray()
    for variant, take in enumerate((solid, gold, wound)):
        with (take / "field.bin").open("rb") as f:
            size = int.from_bytes(f.read(8)[4:], "little")
            meta = json.loads(f.read(size))
        if meta["audio"] != TAKES[variant] or meta["rate"] != 96000 or meta["scale"] != 2:
            raise ValueError("The listening notes describe different recordings")
        bars = meta["bars"]
        if not book:
            book = {b: dict(start=bars[b-1], end=bars[b], tracks=[]) for b in BARS}
        for seat, (name, key) in enumerate(zip(("take", "gallery", "box"), ("audio", "gallery", "box"))):
            src = take / (name + ".flac")
            if hashlib.sha256(src.read_bytes()).hexdigest() != meta[key]:
                raise ValueError(f"Mismatched recording {src}")
            raw = ffmpeg("-i", src, "-f", "s16le", "-")
            if len(raw) != 2 * meta["samples"]:
                raise ValueError("Unexpected channel count or length")
            if not seat and variant < 2:
                opening.extend(raw[:2 * 1294751])
            for bar in BARS if variant < 2 else (129,):
                entry = book[bar]
                start, end = (96 * t for t in bars[bar-1:bar+1])
                if (start, end) != (entry["start"] * 96, entry["end"] * 96):
                    raise ValueError("Bar clocks disagree")
                sample = raw[2*start:] if bar == 257 else raw[2*start:2*end]
                tag = f"t{bar}-{variant}-{seat}"
                track = scratch / (tag + ".flac")
                ffmpeg("-f", "s16le", "-ar", "96000", "-ac", "1", "-i", "-", "-threads", "1",
                       "-compression_level", "5", "-n", track, data=sample)
                if ffmpeg("-i", track, "-f", "s16le", "-") != sample:
                    raise ValueError(f"Changed samples in {tag}")
                x = np.frombuffer(sample, "<i2").astype(float) / 16384
                points = [round(np.mean(y*y)**.5 * 1e6) for y in np.array_split(x, 360)]
                entry["tracks"].append(dict(id=tag, rms=np.mean(x[:end-start]**2)**.5 * 1000,
                                            points=points, duration=len(x)/96000))
                clips.append(f'<script type="text/plain" id="{tag}">{encode(track.read_bytes())}</script>')
    if ffmpeg("-i", movie, "-vn", "-f", "s16le", "-") != opening:
        raise ValueError("The movie does not play these two opening excerpts")
    art = ["data:image/jpeg;base64," + encode(p.read_bytes()) for p in (wood_image, gold_image)]
    page = (Path(__file__).parents[1] / "violin-listening.html").read_text()
    page = page.replace("@@CLIPS@@", "\n".join(clips)).replace("@@ART@@", json.dumps(art))
    page = page.replace("@@BOOK@@", json.dumps(book, separators=(",", ":")))
    (out / "listening").mkdir()
    with (out / "listening/index.html").open("x") as f:
        f.write(page)
    with (out / "Chaconne.mov").open("xb") as f:
        f.write(movie.read_bytes())
    print(len(clips), "clips verified against the original samples")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
