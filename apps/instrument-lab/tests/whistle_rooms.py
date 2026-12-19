"""Check an exported AIR1 library against the device rows and the room.

Usage from apps/instrument-lab with NumPy and SciPy installed
    PYTHONPATH=tools python3 -B tests/whistle_rooms.py SOLVES WEB_LIBRARY
"""
import gzip
from hmac import compare_digest
import json
import sys
from pathlib import Path

import numpy as np

from radiation_surface import FS, digest, incident, inputs, observe

NOTES = dict(zip(("F♯5","G5","A5","B5","D6","E6","F♯6","G6","A6","B6"),
                 (78,79,81,83,86,88,90,91,93,95),strict=True))


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def fundamental(a):
    # Measure a periodicity without reading a note name or the player.
    x = a.astype(np.float64)
    if np.std(x) < 1.e-3:
        raise ValueError("Silent interval")
    n = 2 ** int(np.ceil(np.log2(2*len(a))))
    lag = np.fft.irfft(np.abs(np.fft.rfft(x, n))**2)
    c = lag[:116]/lag[0]
    peaks = np.flatnonzero((c[1:-1] > c[:-2]) & (c[1:-1] > c[2:]))+1
    peaks = peaks[peaks >= 13]
    if not len(peaks):
        raise ValueError("No period")
    j = peaks[np.argmax(c[peaks] > .93*c[peaks].max())]
    return FS/(j+.5*(c[j+1]-c[j-1])/(2*c[j]-c[j+1]-c[j-1]))


def harmonic(a):
    # A reflected note can dominate the long-lag correlation, especially
    # around a short cut. Estimate the room pitch independently of the lag
    # and the notation. A dominant overtone must have a resolved lower
    # spectral peak to be called a harmonic. Never fold into a target octave.
    n = 65536
    levels = np.abs(np.fft.rfft(a * np.hanning(len(a)), n))
    top = 1 + np.argmax(levels[1:])
    require(levels[top] > 1.e-3, "Silence")
    for multiple in (4, 3, 2):
        lo = int(.985 * top/multiple)
        hi = int(1.015 * top/multiple)+1
        if lo < 1:
            continue
        k = lo + np.argmax(levels[lo:hi])
        if levels[k] >= .25*levels[top] and levels[k] > max(levels[k-1], levels[k+1]):
            return k * FS/n
    return top * FS/n


def centres(samples, notes, transpose, estimator=fundamental):
    errors = []
    for note in notes:
        s, e = note["start"], note["end"]
        lo, hi = (s+(e-s)//3)*128, (e-(e-s)//8)*128
        hz = estimator(samples[lo:hi])
        off = 1200*np.log2(hz/440) - 100*(NOTES[note["name"]]+transpose-69)
        errors.append(off)
    return np.array(errors)


def check(solves, library):
    manifest = json.loads((library/"library.json").read_bytes())
    errors = {}
    for name in ("concert", "cool", "clare", "sweep"):
        b = manifest[name]
        folder = solves/name

        def read(f):
            raw = gzip.decompress((library/f["path"]).read_bytes())
            require(len(raw) == f["length"] and compare_digest(digest(raw), f["sha"]), "Corrupt file")
            require(compare_digest(raw[:68], ("AIR1"+b["digest"]).encode()), "Mixed geometry")
            return raw[68:]

        mic = read(b["mic"])
        packed = b"".join(map(read, b["pair"]))
        key = digest((folder/"geometry").read_bytes()+mic+read(b["fields"])+
                     (folder/"envelope").read_bytes()+packed)
        require(compare_digest(key, b["digest"]), "Wrong digest")
        require(mic == (folder/"direct").read_bytes(), "Direct pressure mismatch")
        pressure = np.frombuffer(mic, "<f4")
        source = b["source"]
        if b["room"]:
            info, pair, rays = inputs(folder)
            require(info == source, "Wrong source")
            actual, paths, first = observe("timber", source, pair, rays)
            require(actual.tobytes() == packed, "Room replay differs")
            require(paths == 27774 and first > 0, "Bad direct path exclusion")
            require(not np.array_equal(actual[:,0], actual[:,1]), "Mono pair")
            require(not np.array_equal(rays[0], rays[-1]), "No angular structure")
            require(np.max(abs(actual)) < 2.5, "Full scale exceeded")
            for j, side in enumerate(("left","right","near")):
                samples = pressure if side=="near" else actual[:,j]
                lag = centres(samples, b["notes"], name!="clare")
                result = centres(samples, b["notes"], name!="clare", harmonic)
                errors[name,side] = result
                # Keep the original diagnostic, including its subharmonic failures.
                print(name, side, len(result), "lag within 45 cents", sum(abs(lag)<=45),
                      "spectral within 45", sum(abs(result)<=45),
                      "median", round(float(np.median(result)),2), "worst", round(max(abs(result)),2),flush=True)
                if side=="near":
                    require(max(abs(lag)) < 100,"Source pitch or register")
        energy = np.frombuffer(read(b["energy"]), "<f4")
        require(len(energy) == b["n"]*150, "Wrong display clock")
        edge = energy[b["n"]*134:]
        for i, f in enumerate(b["pages"]):
            raw = read(f)
            fields = (folder/("page"+str(i))).read_bytes()
            require(raw[:len(fields)] == fields, "Different microscope page")
            measured = np.frombuffer(fields,"<f4").reshape(-1,166)[:,10]
            require(np.array_equal(measured, edge[i*6000:(i+1)*6000]), "Wrong edge force")
            if b["room"]:
                arc = np.frombuffer(raw[len(fields):], "<f4").reshape(-1,17)
                for j, ray in enumerate(rays):
                    require(np.array_equal(ray[i*FS:(i+1)*FS:8], arc[:,j]), "Wrong angle")
        if name=="sweep":
            pitches = [fundamental(pressure[i*128-520:i*128+520]) for i in (731,2176)]
            require(1.8 < pitches[1]/pitches[0] < 2.1, "Register memory absent")
    for side in ("left","right","near"):
        d = errors["concert",side]
        require(len(d)==347 and max(abs(d)) < 100, "Check every pitch and octave")
        require(abs(np.median(errors["clare",side]-d)) < 15, "Expected a semitone")
        require(-55 < np.median(errors["cool",side]-d) < -25, "Cooling perturbation")
    t = np.arange(4000)/FS
    for hz in (440, 880, 1760):
        signal = .45*np.sin(2*np.pi*t*hz) + np.sin(6*np.pi*t*hz)
        require(abs(harmonic(signal)-hz) < 2, "Wrong strong partial")
        require(abs(harmonic(np.sin(4*np.pi*t*hz))-2*hz) < 2, "Octave folded")
    try:
        fundamental(np.zeros(1000))
    except ValueError:
        pass
    else:
        raise ValueError("Silence accepted")
    try:
        incident("timber", [0,15000,0],17)
    except ValueError:
        pass
    else:
        raise ValueError("Outside listener accepted")


if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
