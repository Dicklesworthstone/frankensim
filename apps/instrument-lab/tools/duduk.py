"""Offline player and one-way listeners for the duduk. No audio input."""
from pathlib import Path
import sys, math, subprocess, json, hashlib
import numpy as np

RATE = 48000
SCORE = Path(__file__).resolve().parents[3] / "data/instruments/phrases/duduk.tsv"
# Score intentions -> open-hole mask (LSB nearest the tip), support, gap
# in micrometres. B flat half-holes with the right middle finger.
# Keep the right hand on the tube in the upper register.
CHART = {
    52: (0, .034, 218), 54: (512, .037, 223), 55: (768, .050, 218),
    57: (896, .051, 224), 58: (960, .039, 225), 59: (960, .247, 207),
    60: (992, .051, 221), 61: (560, .040, 219), 62: (536, .095, 220),
    64: (540, .067, 189), 66: (542, .022, 197),
    67: (542, .318, 168), 69: (543, .175, 216)
}
# Proportions of the reed's static closure pressure, first at rest then
# the extra effort at a crest. Rehearsed on this model without a receiver.
AIR = {
    52: (.445, .034), 54: (.451, .037), 55: (.453, .046),
    57: (.448, .039), 58: (.464, .04), 59: (.491, .040),
    60: (.439, .043), 61: (.437, .047), 62: (.446, .050),
    64: (.454, .036), 66: (.491, .028), 67: (.460, .045), 69: (.485, .044)
}
FILL = (255.8, 264.3, 273.7, 281.9, 290.4, 297.8, 306.7, 315.0)

def read():
    def pairs(field, cast):
        return [(float(a),cast(b)) for a,b in (v.split(':') for v in field.split())]
    for row in SCORE.read_text().splitlines():
        if row.startswith('#') or not row: continue
        end,attack,release,rate,jaw,notes,knots,title=row.split('\t')
        yield dict(end=float(end),attack=float(attack),release=float(release),
                   rate=float(rate),jaw=float(jaw),notes=pairs(notes,int),
                   effort=pairs(knots,float),title=title)

def ramp(u):
    x=max(0.,min(1.,u))
    return x*x*(3-2*x)

def effort_at(t,knots):
    for (s,a),(e,b) in zip(knots,knots[1:]):
        if t<e: return a+(b-a)*ramp((t-s)/(e-s))
    return knots[-1][1]

def neighbour(notes,t,j):
    if j and (j+1==len(notes) or t<(notes[j][0]+notes[j+1][0])*.5):
        return j
    return j+1

def transition(notes, t, j):
    """Open from the foot, shading the first speaking hole through the turn."""
    key = notes[j][1]
    mask = CHART[key][0]
    # Changes in the hand and the embouchure need not be simultaneous.
    idx=neighbour(notes,t,j)
    if idx >= len(notes) or abs(notes[idx][0] - t) > .133:
        return mask, 6 if key == 58 else -1, .397
    when, dest = notes[idx]
    src = notes[idx - 1][1]
    before, after = CHART[src][0], CHART[dest][0]
    if before == after:
        return mask, -1, 0.
    if 58 in (src,dest):
        # Roll the middle finger off one edge, keep ring and little raised.
        u = ramp((t - when + .142) / .211)
        lift = u if dest == 58 else 1 - u
        return 960, 6, .397 * lift
    # The uppermost changed finger is rolled off over the interval. The
    # lower fingers follow it with a few ms' spread, even in a quick flick.
    first = ((before ^ after) & -(before ^ after)).bit_length() - 1
    turn = when - notes[idx-1][0] < .28
    travel = .019 if turn else .035 + .010 * math.sin(when)
    phase = (t - when + .022) / travel
    up = bool(after & (1 << first))
    lift = ramp(phase+.36) if up else ramp(.64-phase)
    for h in range(first+1,10):
        delay = .18*travel + .0023*(h-first) if up else -.0017*(h-first)
        flag = after if t >= when+delay-.019 else before
        mask = (mask & ~(1 << h)) | (flag & (1 << h))
    return mask | (1 << first), first, lift


def lips(notes, t, j):
    """Travel into the high notes begins in the preceding note."""
    key = notes[j][1]
    def pose(n):
        return (*CHART[n][1:], *AIR[n])
    idx = neighbour(notes,t,j)
    if idx >= len(notes):
        return pose(key)
    when, b = notes[idx]
    a = notes[idx-1][1]
    if {a,b} == {66,67}:
        lead, span = .056, .100
    elif b == 69:
        lead, span = .066, .090
    else:
        lead, span = .049, .094
    u = ramp((t - when + lead) / span)
    return tuple(x+(y-x)*u for x,y in zip(pose(a),pose(b)))


def play(score, seconds):
    # 2 ms commands. The wind owner limits finger speed, breath and lip travel.
    which = 0
    for i in range(seconds*500):
        t = i/500
        if which+1<len(score) and t>=score[which]['end']:
            which += 1
        line = score[which]
        notes = line['notes']
        start, end = notes[0][0], line['end']
        j = sum(t>=when for when,_ in notes[1:])
        onset,note = notes[j]
        age, left = max(0,t-onset), end-t
        level = effort_at(t,line['effort'])
        load, gap, floor, reach = lips(notes,t,j)
        mask, finger, shade = transition(notes,t,j)

        # The jaw gathers speed and excursion under the long arch. Keep
        # phase across slurs but let short turns pass under the fingers.
        phase = math.tau*line['rate']*(t-start)+.74*math.sin(3*t)+.45*math.sin(5.3*t)
        dwell = min(age, left, notes[j+1][0]-t if j+1<len(notes) else left)
        swell = .67+.22*math.sin(t*1.64)+.11*math.sin(t*2.8)
        swing = line['jaw']*swell*ramp((dwell-.08)/.81)
        jaw = swing*(math.sin(phase)+.14*math.sin(2*phase+.34))
        scoop = (1-ramp(age/.35)) if not j else 0
        # Fingerings share some notes. Lip roll and a squeeze on the
        # lower blade carry the vibrato. The diaphragm moves more slowly.
        travel, pinch = {
            67:(.222,.135), 66:(.096,.072), 64:(.110,.094),
            62:(.104,.086), 59:(.132,.081), 61:(.085,.064),
        }.get(note,(.054,.052))
        base = max(0,load + .025*(level-.45) - min(load,.032)*scoop)
        support = max(0,base + travel*jaw)
        tonic = gap*(.715+.625*level+.014*scoop)
        opening = tonic*(1-pinch*jaw)
        ratio = floor+reach*level+.005*jaw

        # Let the column relax before large lower slurs. Keep pressure up
        # on the short upper turns so the oscillation follows the new vent.
        for k in range(max(0,j-1),min(len(notes)-1,j+1)):
            _,src = notes[k]
            change,dest = notes[k+1]
            if abs(dest-src)>=2 and 69!=dest:
                drop = .104 if src<=62 else .073
                ratio *= 1-drop*ramp((.138-abs(t-change+.044))/.138)
        if end-start > 40:
            # Circular breathing. Brief cheek compression bridges each
            # refill. No change of fingering or restart in the bore.
            for fill in FILL:
                ratio *= 1-.022*ramp(1-abs(t-fill)/.19)+.019*ramp(1-abs(t-fill-.19)/.25)

        # Start the breath under light tongue contact. Measured from the
        # preceding release if there is little time between phrases.
        rest = score[which-1]['end'] if which else 0
        low = notes[0][1]<=55
        lead = min((.224 if low else .134)+line['attack']*.43, start-rest)
        elapsed = t-start+lead
        ratio += max(0,(.57 if low else .553)-ratio)*ramp((start+.21-t)/.16)
        if t-rest < .15:
            # Change the embouchure during the rest without flicking the
            # blades. Prepare the first pickup from an unloaded instrument.
            u = ramp((t-rest)/min(.15,(start-rest)*.48))
            old_load,old_gap = 0,300
            if which:
                previous=score[which-1]
                _,old_load,old_gap = CHART[previous['notes'][-1][1]]
                last_level = previous['effort'][-1][1]
                old_load = max(0,old_load+.025*(last_level-.45))
                old_gap *= .715+.625*last_level
            opening = old_gap+u*(opening-old_gap)
            support = old_load+u*(support-old_load)
        pressure = tonic*15*(1+1.915*base)/(1-.30*base)*ratio
        pressure *= ramp(elapsed/(.58*lead))*ramp(left/(.28*line['release']))
        tongue = (.105 if low else .062)*ramp(elapsed/.03)*ramp((.61*lead-elapsed)/.028)
        yield f'96 {mask} {pressure:.5f} {opening:.5f} {tongue:.6f} {support:.7f} {finger} {shade:.7f}\n'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def listen(raw, out, seconds, sample=False):
    """Same retarded image-source paths for all materials, in pascals.
    Shared forward transforms of the eleven monopoles, overlap-add per ear.
    """
    from scipy.fft import rfft, irfft
    from scipy.io.wavfile import write
    n=131072
    b=n//2
    h=np.fromfile(raw/'room.f32','<f4').reshape(6,11,-1)
    if sample is True: h=h[2:4]
    else:
        dry=np.fromfile(raw/'direct.f32','<f4').reshape(2,11,-1)
        h=dry if sample=='direct' else np.concatenate((h,dry))
    if h.shape[-1]>b or not np.isfinite(h).all():
        raise ValueError('Invalid observer impulse')
    H=rfft(h,n,axis=-1)
    flow=np.memmap(raw/'flow.f32','<f4','r',shape=(seconds*RATE,11))
    previous=np.zeros((1,11),np.float32)
    tail=np.zeros((len(h),b),np.float32)
    audio=np.empty((len(h),len(flow)),dtype='<i2')
    peak=0
    for i in range(0,len(flow),b):
        src=flow[i:i+b]
        flux=np.diff(src,axis=0,prepend=previous)
        previous=src[-1:]
        q=rfft(flux.T,n,axis=-1)*(RATE*1.204/(4*math.pi))
        pa=irfft(np.einsum('pf,epf->ef',q,H),n,axis=-1)
        pa[:,:b]+=tail
        tail=pa[:,b:]
        values=pa[:,:len(src)]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite pressure at listener')
        peak=max(peak,float(abs(values).max()))
        if peak>=2.:
            raise ValueError(f"Clipped at {peak:.4f} Pa")
        audio[:,i:i+b]=np.rint(values*(32767/2))
    print('max Pa',peak,flush=True)
    if sample:
        write(raw/'sample.wav',RATE,audio[0])
        return
    assets={}
    for pos,name in enumerate(['foot','centre','reed','direct']):
        target=out/(name+'.flac')
        subprocess.run(['ffmpeg','-v','error','-n','-f','s16le','-ar','48000','-ac','2',
            '-i','pipe:0','-threads','1','-compression_level','9',str(target)],
            input=audio[2*pos:2*pos+2].T.tobytes(),check=True)
        assets[name]=digest(target.read_bytes())
    return assets

def publish(raw):
    from scipy.signal import firwin, upfirdn
    seconds,extra=divmod((raw/'flow.f32').stat().st_size,44*RATE)
    assert not extra and seconds==424
    out=raw/'public'
    out.mkdir()
    pages=[]
    contact=[]
    vocal = (raw/'vocal.tsv').read_text().split()
    if len(vocal) != 43:
        raise ValueError("Expected glottis and forty upper airway stations")
    oral = np.memmap(raw/'oral.f32','<f4','r',shape=(seconds*1000,41))
    # The radiation view receives a separate low-passed volume derivative
    # for each port. Keep the FIR centred across page boundaries.
    filt=firwin(961,350,fs=RATE).astype('<f4')
    flow=np.memmap(raw/'flow.f32','<f4','r',shape=(seconds*RATE,11))
    with (raw/'bore.f32').open('rb') as fields,(raw/'tip.f32').open('rb') as probes:
        for i in range(seconds//2):
            row=np.fromfile(fields,'<f4',2000*96).reshape(2000,96)
            tip=np.fromfile(probes,'<f4',2*RATE*6).reshape(2*RATE,6)
            # Slow fields retain their raw signed samples. Store fast
            # channels in physical units with an explicit scale per page.
            scale=np.maximum(abs(tip).max(axis=0),1e-9)/32767
            assert np.isfinite(scale).all() and np.isfinite(row).all()
            q=np.rint(tip/scale).astype('<i2')
            active=tip[:,4]>0
            q[active,4]=np.maximum(1,q[active,4])
            if active.any(): contact.append(int(i*2*RATE+active.argmax()))
            start=2*i*RATE
            a=max(0,start-481)
            src=flow[a:start+2*RATE+480]
            if i==0: src=np.pad(src,((481,0),(0,0)))
            derivative=np.diff(src,axis=0)*(RATE*1.204/(4*math.pi))
            radiation=upfirdn(filt,derivative,down=48,axis=0)[20:2020]
            assert radiation.shape==(2000,11)
            tract=oral[2000*i:2000*i+2000]
            full=np.maximum(abs(tract).max(axis=0),1e-9)/32767
            if not np.isfinite(full).all():
                raise ValueError("Nonfinite vocal tract pressure")
            data=(scale.tobytes()+row.tobytes()+q.tobytes()+radiation.tobytes()
                  +full.tobytes()+np.rint(tract/full).astype('<i2').tobytes())
            pages.append(digest(data))
            (out/f'{i}.bin').write_bytes(data)
        assert not fields.read(1) and not probes.read(1)
    manifest=dict(seconds=seconds,score=list(read()),chart=CHART,
        vocal=list(map(float,vocal)), refills=FILL,
        geometry=np.loadtxt(raw/'shape.tsv').tolist(),pages=pages,contacts=contact,
        audio=listen(raw,out,seconds),scoreHash=digest(SCORE.read_bytes()))
    (out/'index.json').write_text(json.dumps(manifest,separators=(',',':')))

if __name__=='__main__':
    if sys.argv[1]=='sample':
        root=Path(sys.argv[2])
        listen(root,None,int(sys.argv[3]),True)
    elif sys.argv[1]=='publish':
        publish(Path(sys.argv[2]))
    else:
        sys.stdout.writelines(play(list(read()),int(sys.argv[1])))
