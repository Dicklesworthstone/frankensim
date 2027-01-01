"""G1/G3. Run against each full render directory, including stereo salon.f32."""
from pathlib import Path
import json
import sys
import numpy as np


def line_share(signal, times):
    """Median share of the 200-5000 Hz power within 15 Hz of the strongest line, 100 ms Hann windows."""
    shares = []
    for a, b in zip(times, times[1:]):
        for t in np.arange(a+.05, b-.1, .1):
            x = signal[round(t*48000):round(t*48000)+4800]
            power = abs(np.fft.rfft(x*np.hanning(4800), 48000))[200:5000]**2
            k = power.argmax()
            shares.append(power[max(0, k-15):k+16].sum()/power.sum())
    return float(np.median(shares))


def check(folder):
    def read(key):
        return np.memmap(folder/(key+".f32"), dtype="<f4", mode="r")

    layout = read("layout")
    fields = read("field").reshape(-1, 495)
    flow = read("ports").reshape(-1, 25)
    trace = read("trace").reshape(-1, 5)
    moments = [np.arange(180)+t*6 for t in (2670, 3320, 22080, 47040, 58000, 76000)]
    indices = np.concatenate([np.arange(0, len(trace), 125), *moments])
    np.testing.assert_array_equal(fields[:, [0, 1, 2, 4, 9]], trace[indices])
    np.testing.assert_array_equal(fields[:, 190:214], flow[indices*8, :24])
    np.testing.assert_array_equal(fields[:, 11], flow[indices*8, 24])

    action = read("action").reshape(-1, 5)
    np.testing.assert_array_equal(fields[:, [214, 5, 9, 10, 3]], action[indices])
    np.testing.assert_array_equal(action[:, 0]-trace[:, 1], read("sweep").reshape(-1, 3)[:, 0])

    # Work at the reed ports. Pressure force and distributed swept flow
    # come from the beam. A tip-speed times total area shortcut is wrong.
    area = layout[10+(int(layout[7])+24)*4]
    s = fields[-1080:].astype(float)
    u = s[:, 4]+s[:, 5]
    work = np.array([s[:, 214]*u, s[:, 1]*u, (s[:, 214]-s[:, 1])*s[:, 4],
                     -s[:, 6]*s[:, 5]/area]).reshape(4, 6, 180).sum(axis=2)/6000
    if not np.all(work[:3] > 0):
        raise ValueError("Absent or reversed port work")
    np.testing.assert_allclose(work[0], work[1:].sum(axis=0), atol=1e-10, rtol=1e-6)
    if np.allclose(work[0], work[1]+work[2]-work[3], atol=1e-10, rtol=1e-6):
        raise ValueError("Failed to detect a reversed reed port")
    print(folder, "sampled mouth, bore, jet, reed work (J)", work.sum(axis=1))

    # Reconstruct the quantities in Power from the independent inlet
    # channel and the original trace. Test sign reversals over a cycle.
    tongue = action[:, 3] != 0
    starts = np.flatnonzero(tongue & ~np.r_[False, tongue[:-1]])
    # Include the portato leading into the turn and the brush across
    # the 8 s page seam. The tied G later has no fourth attack.
    assert len(starts) == 34
    assert starts[starts < 11000*6].tolist() == [2330*6, 3294*6, 4226*6, 5459*6, 7999*6]
    g_starts = starts[(starts >= 46000*6) & (starts < 48330*6)]
    assert g_starts.tolist() == [46380*6, 47042*6, 47574*6]
    mouth, inlet = action[:, 0].astype(float), trace[:, 1].astype(float)
    jet, swept = trace[:, 3].astype(float), action[:, 1].astype(float)
    bore = inlet*(jet+swept)
    power = np.array([mouth*(jet+swept), bore, (mouth-inlet)*jet, (mouth-inlet)*swept])
    print("Whole take, sampled port work (J)", power.sum(axis=1)/6000)
    # Independent reduction of each 90 ms reel. Check both clocks and
    # the force at the tip, where a one-sample impact may disappear at 6 kHz.
    film = read("film").reshape(10, 4320, 82)
    mean = read("power").reshape(len(trace), 4)
    np.testing.assert_allclose(mean[:, 0], mean[:, 1:].astype(float).sum(1), atol=2e-7)
    print("Audio-rate integral (J)", mean.astype(float).sum(0)/6000)
    for reel, event in zip(film, (2510, 2670, 3320, 22080, 27885, 46560, 47065, 58000, 66500, 76000), strict=True):
        i = (event-45)*6
        np.testing.assert_array_equal(reel[::8, [0, 1, 2, 4, 9]], trace[i:i+540])
        np.testing.assert_array_equal(reel[::8, [13, 5, 9, 10, 3]], action[i:i+540])
        assert np.isfinite(reel).all() and (reel[:, 48:] >= 0).all()
        m, b, q, v = reel[:, [13, 1, 4, 5]].astype(float).T
        p = np.column_stack([m*(q+v), b*(q+v), (m-b)*q, (m-b)*v])
        np.testing.assert_allclose(p.reshape(-1, 8, 4).mean(1), mean[i:i+540], atol=1e-8)
    for j, k in enumerate([1, 2, 3, 6, 7, 9]):
        at = 20 if j == 3 else 45
        np.testing.assert_array_equal(film[k, at*48:(at+30)*48:8, 14:], s[j*180:(j+1)*180, 333:401])
    assert np.any(bore < 0) and np.mean(bore) > 0
    sample = g_starts[1]
    print("47.042 s, instant and 24 ms bore power (mW)",
          bore[sample]*1000, mean[sample-143:sample+1, 1].mean(dtype=float)*1000)

    part = Path(__file__).resolve().parents[3]/"data/instruments/phrases/tosca.tsv"
    notes = [line.split("\t") for line in part.read_text().splitlines()[1:]]
    times = [int(n[0])/1000 for n in notes]+[82.4]
    pair = read("salon").reshape(-1, 2)
    if np.array_equal(pair[:, 0], pair[:, 1]):
        raise ValueError("Collapsed microphone pair")
    record = json.loads((folder/"take.json").read_text())
    sealed = record["sealed"]
    cut = record["flags"] >> 30
    if not cut and not sealed and not record["flags"] & 8:
        # G2. The fast climb must sustain the short D. The
        # old breath envelope let the reed die before the E entrance.
        assert inlet[19500*6:19550*6].std() > 200
        # A tongue command can fail to separate two notes. Look for a
        # 14 ms dip in oscillation relative to both 60 ms flanks.
        # Deep interruptions on the connected B, G and D are as
        # intrusive as missing attacks. Keep the F sharp more separate.
        for ms, lower, upper in (
            (13615, .25, .50), (27885, .05, .30), (40720, .40, .70),
            (43775, .50, .80), (47065, .40, .70), (47595, .50, .80),
            (55575, .15, .50), (56090, .20, .50), (60000, .40, .70), (69905, .12, .45),
        ):
            i = ms*6
            flank = min(inlet[i-660:i-300].std(), inlet[i+480:i+840].std())
            attack = np.lib.stride_tricks.sliding_window_view(inlet[i-300:i+480], 84)[::6]
            dips = attack.std(axis=1)
            # The first centred window is 43 ms ahead of the onset.
            assert lower < dips.min()/flank < upper and abs(dips.argmin()-43) <= 15, ms
        # G2. Hear the entrance at the microphones. Granero left channel,
        # first quarter of local fundamental strength, 32 ms Hann, 2 ms hop.
        # The time base and comparison points are independent of the score.
        for channel in pair.T:
            # G2. The opening can have the right onsets but the wrong
            # accents. Hear the late swell, the D retreat, the slurred
            # turn growing into the next E and the returning pickup.
            def level(ms):
                return channel[ms*48:(ms+100)*48].std()

            assert level(4040) > 1.8*level(2890)
            # Compare each C sharp to its own earlier sustain. Comparing
            # only to the preceding F sharp would allow a flat envelope.
            assert level(4040) > 1.1*level(3630)
            assert level(9200) > 1.1*level(8400)
            assert level(5240) < .7*level(4450)
            assert level(6730) > 1.4*level(6430)
            assert level(10100) > 1.8*level(10420)
            assert level(11010) > 1.6*level(10600)
            assert level(12300) > 1.7*level(11350)
            for ms, hz, offset in [(19782, 659, 4), (31360, 370, 2), (46528, 784, 0),
                                   (54926, 659, 14), (63372, 440, 24)]:
                segment = channel[(ms-136)*48:(ms+156)*48]
                windows = np.lib.stride_tricks.sliding_window_view(segment, 1536)[::96]
                tone = np.hanning(1536)*np.exp(-2j*np.pi*hz*np.arange(1536)/48000)
                amplitude = abs(windows @ tone)
                threshold = .25*np.median(amplitude[90:121])  # +60 to +120 ms
                onset = np.flatnonzero(amplitude > threshold)
                assert onset.size and abs(2*onset[0]-120-offset) <= 30, ms
            # Withdraw through the tie, then lean into the breath.
            before, dip, end = (channel[t*48:(t+120)*48].std() for t in (43100, 44700, 45780))
            assert 0 < dip < .8*min(before, end)
        # G2. The lower mode can spoil an entrance and disappear before
        # a sustained-note check. Compare the largest pressures at the
        # bore entrance in 20 ms windows through the first 150 ms.
        for ms, hz in [(19810, 659), (46560, 784), (54890, 659)]:
            x = inlet[(ms-110)*6:(ms+150)*6]
            windows = np.lib.stride_tricks.sliding_window_view(x, 120)[::6]
            ac = windows-windows.mean(axis=1, keepdims=True)
            spectrum = abs(np.fft.rfft(ac*np.hanning(120), 6000, axis=1))
            low = spectrum[:, 200:340].max()
            note = spectrum[:, hz-15:hz+16].max()
            assert low < .10*note, (ms, low, note)
            assert fields[round((ms-50)*48/1000), 240] == 5  # Ee
            assert fields[round((ms+30)*48/1000), 240] == 4  # Aw
        # G2. Inlet pitch alone missed a short F in the radiated sound.
        # Include both capsules from the attack, before the first steady
        # window. The 30 ms aperture initially also contains the old note.
        for ms in (18380, 63345, 68760):
            assert fields[round(ms*48/1000), 240] == 8  # A short, high
            for channel in pair.T:
                for offset in range(30, 91, 5):
                    mid = 48*(ms+offset)
                    z = abs(np.fft.rfft(channel[mid-720:mid+720]*np.hanning(1440), 48000))
                    assert z[675:729].max() < z[412:467].max(), (ms, offset)
        for ms in (29750, 53500):
            assert inlet[ms*6:(ms+100)*6].std() > 50, ms
        # G0. The A crests use the 40-cell High tract. Check that the
        # time microscope never crosses into a different cell layout.
        for ms in (22350, 66500):
            row = fields[round(ms*48/1000)]
            assert row[240] == 3 and row[242] == 40
            assert np.all(row[243:283] > 0) and np.all(row[283:287] == 0)
        assert np.all(s[180:360, 240] == 7)  # Mid, short measurement tube
        assert np.all(s[:, 242].reshape(6, 180) == np.array([44, 40, 40, 44, 44, 44])[:, None])
    if cut:
        # Check the sampled curvature against the card. The last retained
        # point is 1 mm from the eliminated clamp with a reflected ghost.
        tip = 10 + (int(layout[7])+24)*4 + 2
        blade = layout[tip:tip+136*13].reshape(136, 13)
        u = blade[:68:2, 2].astype(float)-fields[:, 333:367]
        second = np.diff(np.pad(u, ((0, 0), (0, 1))), n=2, axis=1)
        curvature = np.column_stack((second, 2*u[:, -1]))/1e-6
        card = layout[-161:]
        stress = abs(curvature)*blade[2:69:2, 4]*card[0]/2
        assert 0 < stress.max() < card[2]
        assert np.isfinite(card).all() and card[1] == 13600
        print("Sampled peak bending stress (MPa)", stress.max()/1e6)
    for name, signal in [("broad", read("broad")), ("left", pair[:, 0]), ("right", pair[:, 1])]:
        if len(signal) != 3955200 or not np.max(abs(signal)) < 20 or not np.max(abs(signal[-4800:])) < 1e-5:
            raise ValueError("Invalid length, peak or tail")
        if cut == 1:
            # Original thickness. The score is deliberately unreachable and
            # the player's air is all that is left. The strongest line holds
            # little of the power, as in no take that sounds (see below).
            share = line_share(signal, times)
            assert 0 < np.max(abs(signal)) < .05 and share < .2, (name, share)
            print(name, "uncut 14K, air without a tone. Strongest line", round(share, 2))
            continue
        # The same reading must find a tone in every other take, also in the
        # sealed one with its many partials.
        assert line_share(signal, times) > .3, name
        if cut == 2:
            # Same fingering, different histories. The thin solid blade
            # starts high and flat, then drops and recovers within the
            # second C sharp. Its recovery lasts less than 400 ms.
            for t, ms, expected, tolerance in [
                (3.6, 400, 526, 3), (8.4, 400, 528, 3), (9.5, 400, 207, 3),
                (10.30, 85, 530, 5), (36, 400, 210, 3), (41.38, 400, 554.365, 16),
            ]:
                start = round(t*48000)
                x = signal[start:start+ms*48]
                # Interpolate on a 0.1 Hz grid. A 1 Hz bin rounds the
                # right microphone to 207 Hz at 36 s, on the boundary.
                m = abs(np.fft.rfft(x*np.hanning(len(x)), 480000))
                k = np.arange(1000, 14000)
                hz = k[np.argmax(m[k]+.35*m[2*k]+.29*m[3*k])]/10
                assert x.std() > .01 and abs(hz-expected) < tolerance, (name, t, hz)
            # Solid recut. The 22 s leap falls to the lower regime.
            x = signal[22*48000:23*48000]
            peak = np.argmax(abs(np.fft.rfft(x*np.hanning(48000))))
            assert x.std() > .05 and 280 < peak < 330
            print(name, "thin 14K lower register", peak)
            continue
        if sealed:
            # Compare the emergent periods without requiring this instrument
            # to play the written part. The first note should be unaffected.
            for t, band in [(2.6, (350, 390)), (3.6, (175, 197))]:
                x = signal[round(t*48000):round(t*48000)+14400].astype(float)
                lags = np.arange(41, 360)
                y = x[360:]
                r = [np.corrcoef(y, x[360-k:-k])[0, 1] for k in lags]
                peaks = [j for j in range(1, len(r)-1) if r[j] > .93 and r[j-1] < r[j] >= r[j+1]]
                if not peaks or not band[0] < 48000/lags[peaks[0]] < band[1]:
                    raise ValueError(("Unexpected sealed register", name, t))
            print(name, "sealed first leap verified")
            continue
        errors = []
        for i, (_, written, _) in enumerate(notes):
            # G3. Pressure can fall below the playing threshold before
            # a breath or at the end. A dip inside a slur must fail even
            # when other windows in that note have the right pitch.
            if i+1 < len(notes) and notes[i+1][2] != "breath":
                start, stop = round(times[i]*6000), round(times[i+1]*6000)
                if trace[start:stop, 0].min() < 1620:
                    raise ValueError(("Interrupted support", i, written))
            pitch = "C D EF G A B".index(written[0])+12*int(written[-1])
            midi = pitch+9+int("#" in written)-int("b" in written)
            target = 440*2**((midi-69)/12)
            before = len(errors)
            for dt in np.arange(.05, times[i+1]-times[i]-.116, .075):
                t = times[i]+dt
                # Skip releases and breaths, never skip an entire note.
                if min(trace[round(t*6000):round(t*6000)+600, 0]) < 1620:
                    continue
                x = signal[round(t*48000):round(t*48000)+4800]
                spectrum = abs(np.fft.rfft((x-x.mean())*np.hanning(4800), 48000))
                k = np.arange(100, 1400)
                hz = k[np.argmax(spectrum[k]+.35*spectrum[2*k]+.29*spectrum[3*k])]
                error = abs(1200*np.log2(hz/target))
                if x.std() < 1e-4 or error > 50:
                    raise ValueError((name, written, t, hz, target))
                errors.append(error)
            if before == len(errors):
                raise ValueError(("No sustained window", i, written))
        # G1. A half-semitone catches register errors but misses a whole
        # phrase riding sharp. Only the warm player rehearses this setup.
        median, p90, worst = np.percentile(errors, [50, 90, 100])
        print(name, len(notes), "events", len(errors), "windows, absolute cents",
              np.round([median, p90, worst], 2))
        if cut == 0 and not record["flags"] & 8:
            if median > 3 or p90 > 6 or worst > 16:
                raise ValueError(("Warm intonation", name, median, p90, worst))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: tosca_take.py RENDER_DIR [RENDER_DIR ...]")
    if not __debug__:
        sys.exit("Tosca checks require Python assertions. Run without -O.")
    for root in sys.argv[1:]:
        check(Path(root))
