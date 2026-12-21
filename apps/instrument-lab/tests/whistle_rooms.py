"""Check an exported AIR1 library against the device rows and the room.

Usage from apps/instrument-lab with NumPy and SciPy installed
    PYTHONPATH=tools python3 -B tests/whistle_rooms.py SOLVES WEB_LIBRARY
"""
import gzip
import json
import sys
from hmac import compare_digest
from pathlib import Path

import numpy as np
from radiation_surface import FS, digest, incident, inputs, observe

NOTES = dict(zip(("F♯5","G5","A5","B5","C♯6","D6","E6","F♯6","G6","A6","B6","C7","C♯7"),
                 (78,79,81,83,85,86,88,90,91,93,95,96,97),strict=True))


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


def check_turns(key, pressure, notes):
    # A high B fingered on G's breath can fall an octave for just
    # 40 ms. Check the measured attack and release as well as the centre.
    turns = [n for n in notes if n["beat"] == 2.625]
    require([n["bar"] for n in turns] == [19,21,27,29,51,53,59,61], "Missing high turn")
    for n in turns:
        first, last = n["start"]*128, n["end"]*128
        for at in (first+5*128, (first+last)//2, last-3*128):
            hz = harmonic(pressure[at-384:at+384])
            require(1820 < hz < 2220, f"{key} bar {n['bar']} turn at {at/FS:.4f}s fell to {hz:.1f} Hz")
    # A cut that opens the top hole too soon can spend 60 ms near
    # 1.2 kHz before a perfectly good B centre. Allow the pickup on A.
    entries = [n for n in notes if n["name"] in ("B6","C7") and n["gesture"] in ("breath", "strike")]
    require([(n["bar"],n["name"]) for n in entries] ==
            [(19,"B6"),(26,"C7"),(27,"B6"),(51,"B6"),(58,"B6"),(59,"B6")], "Missing upper entrance")
    for n in entries:
        for step in range(6,37,5):
            at = (n["start"]+step)*128
            hz = harmonic(pressure[at-384:at+384])
            require(1650 < hz < 2500, f"{key} bar {n['bar']} attack at {at/FS:.4f}s reached {hz:.1f} Hz")
    # The upper all-open note can start high and lose the mode halfway.
    crest, = (n for n in notes if n["name"] == "C♯7")
    require(crest["bar"] == 18 and crest["mask"] == 63, "Missing all-open crest")
    for step in range(6,37,6):
        at = (crest["start"]+step)*128
        hz = harmonic(pressure[at-384:at+384])
        require(2150 < hz < 2450, f"{key} crest at {at/FS:.4f}s reached {hz:.1f} Hz")


def check(solves, library):
    manifest = json.loads((library/"library.json").read_bytes())
    errors = {}
    for key, b in manifest.items():
        name = b["body"]
        folder = solves/key
        require(b["id"] == key and name == key.removeprefix("gold-"), "Mixed material")
        gold = key.startswith("gold-")
        wall = b["source"]["wall"]
        require(gold == wall["aurum"], "Wrong alloy flag")
        for part in ("head", "tube"):
            require((wall[part]["card"] == "gold-14k-px0314") == gold, "Partial material")
        if gold:
            reference = manifest[name]
            for field in ("score", "commands", "solver", "geometry", "pair", "rays"):
                require(reference["source"][field] == b["source"][field], "Mismatched base")
            require(wall["grams"] > reference["source"]["wall"]["grams"], "Mass")
            require(wall["balance"] < reference["source"]["wall"]["balance"], "Moment")
            require(wall["hoopRatio"]*b["peakPa"] < wall["tube"]["proof"], "Hoop stress")

        def read(f, expected=("AIR1"+b["digest"]).encode()):
            raw = gzip.decompress((library/f["path"]).read_bytes())
            require(len(raw) == f["length"] and compare_digest(digest(raw), f["sha"]), "Corrupt file")
            require(compare_digest(raw[:68], expected), "Mixed geometry")
            return raw[68:]

        mic = (folder/"direct").read_bytes()
        packed = b"".join(read(p["pair"]) for p in b["pages"] if p["pair"])
        total = digest((folder/"geometry").read_bytes()+mic+(folder/"frames").read_bytes()+
                       (folder/"envelope").read_bytes()+packed)
        require(compare_digest(total, b["digest"]), "Wrong digest")
        summary = np.frombuffer(read(b["overview"]),"<f4")
        n = b["n"]
        live = np.fromfile(folder/"frames","<f4").reshape(n,166)
        overview = summary[:n*8].reshape(n,8)
        require(np.array_equal(overview[:,:7],live[:,[0,152,153,154,155,156,157]]), "Wrong overview")
        if not b["room"]:
            require(summary[n*14:].tobytes() == mic, "Wrong sweep")
        pressure = np.frombuffer(mic, "<f4")
        source = b["source"]
        if b["room"]:
            check_turns(key, pressure, b["notes"])
            info, pair, rays = inputs(folder)
            require(info == source, "Wrong source")
            actual, paths, first = observe("atrium", source, pair, rays)
            require(actual.tobytes() == packed, "Room replay differs")
            require(paths == 27774 and first > 0, "Bad direct path exclusion")
            require(paths == b["room"]["images"] and first == b["room"]["first"], "Stale room metadata")
            if key == "concert":
                # The earlier arrival belongs to the right capsule for this seat.
                # Reversing both inputs must preserve the delay and swap only L/R.
                reverse = dict(source, pair=source["pair"][::-1])
                swapped, count, delay = observe("atrium", reverse, pair[::-1], rays)
                require(count == paths and delay == first, "Order-dependent first reflection")
                require(np.array_equal(swapped, actual[:, ::-1]), "Reversed capsules disagree")
            require(not np.array_equal(actual[:,0], actual[:,1]), "Mono pair")
            require(not np.array_equal(rays[0], rays[-1]), "No angular structure")
            require(np.max(abs(actual)) < 2.5, "Full scale exceeded")
            for j, side in enumerate(("left","right","near")):
                samples = pressure if side=="near" else actual[:,j]
                lag = centres(samples, b["notes"], name!="clare")
                result = centres(samples, b["notes"], name!="clare", harmonic)
                errors[key,side] = result
                # Keep the original diagnostic, including its subharmonic failures.
                print(key, side, len(result), "lag within 45 cents", sum(abs(lag)<=45),
                      "spectral within 45", sum(abs(result)<=45),
                      "median", round(float(np.median(result)),2), "worst", round(max(abs(result)),2),flush=True)
                if side=="near":
                    # Preserve the original raw-lag gate on the original bodies.
                    # Sharp transients at a window edge can bias the strongest
                    # period towards a multiple. Check *all* centres a second
                    # time with a tapered autocorrelation, including cold gold.
                    if not gold:
                        require(max(abs(lag)) < 100, "Source pitch or register")
                    tapered = centres(samples, b["notes"], name!="clare",
                                      lambda x: fundamental(np.hanning(len(x))*x))
                    require(max(abs(tapered)) < 100, "Tapered source period")
                    require(max(abs(result)) < 100, "Source spectrum")
                    if gold:
                        require(max(abs(result-errors[name,side])) < 15, "Material register change")
                    for j in np.flatnonzero(abs(lag) >= 100):
                        print(key, "raw lag outlier", int(j), "cents", lag[j],
                              "tapered", tapered[j], "spectral", result[j], flush=True)
        for i, p in enumerate(b["pages"]):
            state = read(p["state"])
            offset = int.from_bytes(state[:4], "little")
            require(state[4:offset] == (folder/("state"+str(i))).read_bytes(), "Changed device")
            require(len(state)-offset == min(n-375*i,375)*17, "Command count")
            fields = (folder/("page"+str(i))).read_bytes()
            require(compare_digest(digest(fields),p["fields"]), "Different microscope page")
            samples = mic[4*i*FS:4*(i+1)*FS]
            require(compare_digest(digest(samples),p["pressure"]), "Different microphone")
            if b["room"]:
                raw = np.frombuffer(read(b["rays"][i]), "<f4").reshape(-1,17)
                polar, arc = np.split(raw,[len(samples)//512])
                for j, ray in enumerate(rays):
                    x = ray[i*FS:(i+1)*FS]
                    require(np.array_equal(x[::8], arc[:,j]), "Wrong angle")
                    rms = np.sqrt(np.mean(x.astype("f8").reshape(-1,128)**2,axis=1))
                    require(np.allclose(rms,polar[:,j],rtol=1e-6,atol=1e-10),"Wrong polar level")
        if name=="sweep":
            pitches = [fundamental(pressure[i*128-520:i*128+520]) for i in (731,2176)]
            require(1.8 < pitches[1]/pitches[0] < 2.1, "Register memory absent")
    require(len(manifest)==8, "Missing material or body")
    for side in ("left","right","near"):
        for prefix in ("","gold-"):
            d = errors[prefix+"concert",side]
            require(len(d)==367 and max(abs(d))<45, "Check every pitch and octave")
            require(max(abs(errors[prefix+"clare",side]))<45, "D tuning")
            require(abs(np.median(errors[prefix+"clare",side]-d)) < 15, "Expected a semitone")
            require(-55 < np.median(errors[prefix+"cool",side]-d) < -25, "Cooling perturbation")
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
