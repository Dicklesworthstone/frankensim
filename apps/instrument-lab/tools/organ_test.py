"""Direct physical checks for a generated organ performance. See bwv525.md."""
import argparse
import math
from pathlib import Path
import json

import numpy as np

from organ import RATE, hz, peak, run, score
from organ_observer import layout, propagation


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
    pressure = np.gradient(ports[:,0])*fs*rho/(4*math.pi)+ports[:,2]
    pressure /= distances[0]
    pressure += np.interp(base-lag, base, np.gradient(ports[:,1]))*fs*rho/(4*math.pi*distances[1])
    return peak(pressure[round(.048*fs):-round(.004*fs)],fs)


def check_performance(folder, meta):
    positions = layout(meta["bank"])
    events = score()
    assert meta["events"] == {str(k): v for k,v in events.items()}
    for d in range(5):
        cents = []
        for i,e in events.items():
            if i//128 != d:
                continue
            k = str(i)
            card = meta["bank"][k][0]
            sub = card[-1]
            ports = np.memmap(folder/k/(k+".ports"), "<f4", "r").reshape(-1,3)
            assert len(ports) == meta["count"]*sub
            target = hz(i)*math.sqrt(meta["kelvin"]/293.15)
            for a,b in zip(e[::2],e[1::2]):
                measured = direct_pitch(ports[a*sub:b*sub], card, positions[k])
                err = 1200*math.log2(measured/target)
                if abs(err)>50:
                    print("outlier", i, a/RATE, round(measured,2), round(target,2), flush=True)
                cents.append(abs(err))
        print(d, sum(x<=50 for x in cents), "of", len(cents),
              "within half a semitone, median / max cents", np.median(cents),max(cents),flush=True)
        yield max(cents)


def check_duct(binary, root, meta):
    # G1 / G3. Independent open-pipe length law, then the same pipe in
    # cold air. Keep the mouth and all key events identical.
    root.mkdir()
    card = meta["bank"]["191"][0].copy()
    card[9] = 293.15
    def trial(label, c, strokes=(0,RATE-1)):
        path = run(binary,root/label,191,c,RATE,strokes)
        return np.fromfile(path,"<f4").reshape(-1,3)
    x = trial("base",card)
    assert x.tobytes() == trial("repeat",card).tobytes()  # G5
    assert not trial("idle",card,(RATE,RATE+1)).any()
    try:
        peak(np.zeros(RATE),RATE)
    except ValueError:
        pass
    else:
        raise AssertionError("silence passed as a note")
    fs = RATE*card[-1]
    def pitch(y):
        return peak(y[-fs//2:,1],fs)
    f = pitch(x)
    assert .85 < f/(343.23/(2*card[0])) < 1
    longer = card.copy()
    longer[0] *= 1.05
    ratio = pitch(trial("long",longer))/f
    assert .945 < ratio < .97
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
    args = cli.parse_args()
    meta = json.loads((args.folder/"run.json").read_text())
    check_duct(args.binary,args.checks,meta)
    assert max(check_performance(args.folder,meta))<=50
