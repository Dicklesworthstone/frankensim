"""Direct physical checks for a generated organ performance. See bwv525.md."""
import argparse
import math
from pathlib import Path
import json

import numpy as np

from duct_observation import ideal_gas, receive_pressures
from organ import RATE, frame, hz, peak, ports, run, score, span_rms, stock
from organ_observer import export, layout, propagation, sources


def direct_pitch(ports, card, position):
    """Independent free-field check, both compact sources at the listener.

    Retain native time steps, including the relative propagation delay.
    No pitch hint or frequency folding. Exclude the pressure opening.
    """
    fs = RATE*card[-1]
    c = math.sqrt(1.4*287.05*card[9])
    rho = 101325/(287.05*card[9])
    mic = np.array([0.,6.,1.55])
    distances = [np.linalg.norm(mic-position-offset)
                 for offset in ([0.,card[1],0.], [0.,0.,card[0]])]
    lag = (distances[1]-distances[0])*fs/c
    base = np.arange(len(ports))
    pressure = np.gradient(ports[:,0])*fs*rho/(4*math.pi)
    pressure /= distances[0]
    pressure += np.interp(base-lag, base, np.gradient(ports[:,1]))*fs*rho/(4*math.pi*distances[1])
    return peak(pressure[round(.048*fs):-round(.004*fs)],fs)


def check_performance(folder, meta, dest=None, pending_run=None, read_ports=ports):
    positions = layout(meta["bank"])
    events = score()
    assert meta["events"] == {str(k): v for k,v in events.items()}
    errors = [[] for _ in range(7)]

    # For a full export check the same uncompressed traces, once, before
    # any receiver calculation. Each bank is tens of GB even compressed.
    def checked(root,k,card,count):
        stream = read_ports(root,k,card,count)
        i = int(k)
        e, sub = events[i], card[-1]
        target = hz(i)*math.sqrt(meta["kelvin"]/293.15)
        for a,b in zip(e[::2],e[1::2]):
            measured = direct_pitch(stream[a*sub:b*sub], card, positions[k])
            err = 1200*math.log2(measured/target)
            if abs(err)>50:
                print("outlier", i, a/RATE, round(measured,2), round(target,2), flush=True)
            errors[i//128].append(abs(err))
        return stream

    if dest is None:
        for key,(card,_) in meta["bank"].items():
            checked(folder,key,card,meta["count"])
    else:
        export(folder,dest,["chamber","nave"],checked,pending_run)
    for d,cents in enumerate(errors):
        assert len(cents)==[625,616,327,625,616,328,625][d]
        print(d, sum(x<=50 for x in cents), "of", len(cents),
              "within half a semitone, median / max cents", np.median(cents),max(cents),flush=True)
        yield max(cents)


def resonance(card, stopped):
    """Independent lossless cylinder with inertive loads at the openings.

    At a port of effective length m, the pressure node lies atan(km)/k
    outside the tube. A rigid stopper instead imposes a velocity node.
    """
    length, r, width, _, cut, _, _, wall = card[:8]
    mouth = (wall+.85*math.sqrt(width*cut))*math.pi*r*r/(width*cut)
    angle = math.pi/2 if stopped else math.pi
    lo, hi = 0., angle/length
    for _ in range(52):
        k = (lo+hi)/2
        phase = k*length+math.atan(k*mouth)+(0 if stopped else math.atan(k*.6133*r))
        if phase < angle:
            lo = k
        else:
            hi = k
    return k*math.sqrt(1.4*287.05*card[9])/(2*math.pi)


def check_player_and_span(bank):
    events = score()
    assert frame(84*384) == round(63.895*RATE)
    # G3. Distinguish the two opening eighths, and sustain the
    # stepwise answer longer than either one.
    def gap(key, tick):
        on = frame(tick)
        off = events[key][events[key].index(on)+1]
        return 1 - (off-on)/(frame(tick+192)-on)
    assert abs(gap(191, 0) - .42) < 1e-4
    assert abs(gap(195, 192) - .47) < 1e-4
    assert gap(198, 1920) < gap(191, 0)
    # The subdivision changes between the opening, the answer and the
    # descending sequence. Release it again at the final ritardando.
    assert frame(1824) in events[200][::2]
    assert frame(2208) in events[196][::2]
    assert frame(3168-4) in events[191][::2]
    assert frame(69216-12) in events[186][::2]
    assert frame(87648) in events[202][::2]
    # Both readings share the same score. Only the six named turns
    # lose alternating attacks in the performed version.
    source = score(articulated=False)
    for beat, base, neighbour in [(30,195,196), (31,193,195), (130,68,70),
                                  (131,67,68), (218,195,196), (219,193,195)]:
        tick = beat*384
        for take, played, notes in [(source,False,7), (events,True,3)]:
            attacks = sorted((a,k) for k in (base,neighbour) for a in take[k][::2]
                             if frame(tick,played) <= a < frame(tick+384,played))
            assert attacks == [(frame(tick+48*j,played), (base,neighbour)[j%2])
                               for j in range(notes)]
        last = events[base].index(frame(tick+96))
        assert events[base][last+1] > frame(tick+288)
    for rank, count in [(0,625), (1,616), (5,328)]:
        line = sorted((a,b) for k,e in events.items() if k//128 == rank
                      for a,b in zip(e[::2],e[1::2]))
        assert len(line) == count
        assert all(b <= c for (_,b),(c,_) in zip(line,line[1:]))
    assert [events[k][-1] for k in (679,195,75)] == [
        round(s*RATE) for s in (176.53625,176.5875,176.69)]
    assert events[679][-2] == frame(230*384)
    assert all(e[-1] < events[679][-2] for k,e in events.items() if k//128 == 2)
    for key, strokes in events.items():
        if key == 679:
            assert strokes[:-2] == events[295]
        else:
            assert strokes == events[key%384]
        assert all(a < b for a,b in zip(strokes,strokes[1:]))
    # G0/G3. Integrate the covariance independently across pairs of strips.
    # A narrow slit span is coherent. Two wider spans lose coherence.
    assert abs(span_rms(1e-10,.0004,.007) - 1) < 1e-14
    for key in ("191","307","575"):
        card = bank[key][0]
        width, slit, reach = card[2:5]
        b = .45*slit + .08748866*reach
        x = np.arange(512)*width/512
        variance = np.mean(1/np.cosh((x[:,None]-x)/b)**2)
        assert abs(card[10]**2 - variance) < 1e-6
        assert 0 < span_rms(2*width,slit,reach) < card[10] < 1


def check_duct(binary, root, meta):
    # G1. Opposed vents of an extraction line, a pressure-release
    # reflection and a receiver outside the observation window.
    rho, c = ideal_gas(90_000, 300, 300, 1.2)
    assert rho == 1 and abs(rho*c*c - 108_000) < 1e-9
    pulse = np.array([2., 0., 0., 0.], dtype=np.float32)
    def near(site):
        return np.array([0., .5]), np.array([0., .5, 0., -.25])
    def far(site):
        return np.zeros(7), np.array([0., 0., 0., 0., 0., .125])
    vents = [(0, pulse), (1, -pulse)]
    assert not np.any(receive_pressures(vents, [near], len(pulse), direct=0))
    traces = receive_pressures(vents[:1], [far, near], len(pulse), direct=1)
    assert np.allclose(traces, [[0,1,0,0], [0,0,0,0], [0,1,0,-.5]], atol=1e-6)

    # G1 / G3. Independent open-pipe length law, then the same pipe in
    # cold air. Keep the mouth and all key events identical.
    root.mkdir()
    check_player_and_span(meta["bank"])
    card = meta["bank"]["191"][0].copy()
    card[9] = 293.15
    def trial(label, c, strokes=(0,RATE-1), metal="rigid"):
        path = run(binary,root/label,191,c,RATE,strokes,sheet=stock(metal))
        return np.fromfile(path,"<f4").reshape(-1,3)
    x = trial("base",card)
    assert x.tobytes() == trial("repeat",card).tobytes()  # G5
    captured = run(binary,root/"stream",191,card,RATE,(0,RATE-1),[0,4800],stream=True)
    assert x.tobytes() == captured.tobytes()
    coherent = card.copy()
    coherent[10] = 1.
    reference = trial("coherent",coherent)
    # The pressure fluctuation moves the plug and travels to the far end.
    # Neither new force diagnostics nor legacy edge traces drive the receiver.
    assert all(not np.array_equal(x[:,i],reference[:,i]) for i in range(3))
    diagnostics = np.zeros_like(x)
    diagnostics[:,2] = reference[:,2]
    assert np.any(diagnostics[:,2])
    assert all(not np.any(channel) for channel in sources(diagnostics,card))
    assert not trial("idle",card,(RATE,RATE+1)).any()
    try:
        peak(np.zeros(RATE),RATE)
    except ValueError:
        pass
    else:
        raise AssertionError("silence passed as a note")
    # A late sustained tone must win over a different first second.
    seconds = np.arange(3*RATE)/RATE
    rising = np.sin(2*np.pi*seconds*np.where(seconds<1,110,220))
    assert abs(peak(rising, RATE)-220)<.01
    for strokes in score(articulated=False).values():
        assert all(a<b for a,b in zip(strokes, strokes[1:]))
    fs = RATE*card[-1]
    def pitch(y):
        return peak(y[-fs//2:,1],fs)
    f = pitch(x)
    # G3 / G5. Same flue, load, gesture, air and wind. Compare two
    # elastic sheets as well as the rigid control, before any observer.
    gold = trial("gold",card,metal="gold")
    tin = trial("tin",card,metal="tin")
    assert gold.tobytes()==trial("gold-again",card,metal="gold").tobytes()
    assert np.isfinite(gold).all() and np.isfinite(tin).all()
    for other in (x,tin):
        assert not np.array_equal(gold[:,0],other[:,0])
        assert not np.array_equal(gold[:,1],other[:,1])
    assert max(abs(pitch(y)/f-1) for y in (gold,tin))<.01
    print("191, rigid / tin / gold Hz",f,pitch(tin),pitch(gold),flush=True)
    assert abs(f/resonance(card,False)-1)<.025
    assert abs(f/resonance(card,True)-1)>.25
    pedal = meta["bank"]["307"][0].copy()
    pedal[9] = 293.15
    path = run(binary,root/"stopped",307,pedal,RATE,(0,RATE-1))
    stopped = np.fromfile(path,"<f4").reshape(-1,3)
    assert not stopped[:,1].any()
    sf = RATE*pedal[-1]
    pitch_cap = peak(stopped[-sf//2:,0],sf)
    assert abs(pitch_cap/resonance(pedal,True)-1)<.025
    assert abs(pitch_cap/resonance(pedal,False)-1)>.25
    longer = card.copy()
    longer[0] *= 1.05
    ratio = pitch(trial("long",longer))/f
    assert abs(ratio-resonance(longer,False)/resonance(card,False))<.005
    cold = card.copy()
    cold[9] = 273.15
    change = pitch(trial("cold",cold))/f
    assert abs(change-math.sqrt(273.15/293.15))<.005
    # A reattack keeps its history. Equal wind commands after reopening.
    second = RATE//4
    a = trial("repeat-note",card,(0,second-960,second,RATE-1))
    b = trial("late",card,(second,RATE-1))
    assert not np.array_equal(a[fs//4:fs//4+512], b[fs//4:fs//4+512])
    direct, hall = propagation(np.array([0.,0.,1.55]),293.15,"nave")
    assert abs(np.flatnonzero(direct)[0]-6*RATE/343.23)<1.1
    assert np.array_equal(direct,hall[:len(direct)])
    print("G1/G3/G5", f, "length and cold ratios", ratio,change)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("binary",type=Path)
    cli.add_argument("checks",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--listen",type=Path,help="also export the full studio from the same streams")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Run without Python optimization so the physical checks remain enabled")
    meta = json.loads((args.folder/"run.json").read_text())
    check_duct(args.binary,args.checks,meta)
    if max(check_performance(args.folder,meta,args.listen))>50:
        raise ValueError("A performed pitch missed its target by more than half a semitone")
