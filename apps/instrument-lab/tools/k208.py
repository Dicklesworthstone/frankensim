"""Data preparation and packaging for the Scarlatti study. No microphone input."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data/instruments'
SCORE = DATA / 'phrases/k208.tsv'
CARD = DATA / 'descriptions/harpsichord/description.tsv'
RATE = 48000


def read(path):
    return [s.split() for s in path.read_text().splitlines() if s and not s.startswith('#')]


def scalar(pack, name, unit):
    rows = read(ROOT / 'data/matdb/seed-v1' / pack / 'properties.tsv')
    value, = [float(r[4]) for r in rows if r[0] == 'scalar' and r[1] == name and r[5] == unit]
    assert math.isfinite(value) and value > 0
    return value * (1e6 if unit == 'MPa' else 1)


def performance(study=False):
    # Player choice. Light agogic lengthening at each cadence, move through
    # the sequences, leave time for ornaments. Beat lengths precede articulation.
    bpm = [54, 54, 53, 56, 52, 53, 53, 51, 52, 53, 55, 52, 47, 45,
           49, 52, 55, 55, 55, 52, 53, 54, 49, 52, 45]
    if not study:
        bpm = [51, 52, 53, 54, 48, 52, 52, 49, 51, 52, 53, 51, 47, 41,
               42, 46, 48, 49, 50, 47, 46, 48, 44, 46, 36]
    bars = list(range(14))*2 + list(range(14, 25))*2
    beats = [0.25]
    for j, bar in enumerate(bars):
        for weight in [1.034, 0.977, 0.982, 1.007]:
            beats.append(beats[-1] + 60 * weight / bpm[bar] * (1.012 if j == 49 else 1))
        if not study and j in [13, 27, 38]:
            beats[-1] += .48 if j != 27 else 1.10

    def clock(tick):
        i, k = divmod(tick, 384)
        return beats[i] + (beats[i+1]-beats[i])*k/384 if k else beats[i]

    notes = [list(map(int, s)) for s in read(SCORE)]
    assert len(notes) == 1078 and notes == sorted(notes)
    result = []
    prior = {}
    for tick, end, key, hand in notes:
        bar = tick//1536
        # Roll the bass upwards a little, letting the upper voice enter last.
        roll = sum(1 for x in reversed(result[-5:]) if x['tick'] == tick and x['hand'] == hand)
        t = clock(tick) + (0.010*roll if hand else 0.015 + 0.006*roll)
        # Allow a full return before restriking, including the written graces.
        prev = prior.get(key)
        if prev is not None:
            t = max(t, prev['on']+0.079)
            prev['off'] = min(prev['off'], t-0.032)
        hold = (clock(end)-clock(tick)) * ((0.91 if study else 1.12) if hand else 1.0)
        # A longer cantabile overlap for the treble, except on short ornaments.
        if not hand and end-tick >= 96:
            hold += 0.039
        q = dict(key=key, hand=hand, tick=tick, bar=bars[bar]+1, playBar=bar+1,
                 on=t, off=t+max(hold, 0.040), rise=0.023 if hold < 0.16 else 0.035)
        prior[key] = q
        result.append(q)
    return sorted(result, key=lambda e: e['on']), beats[-1]+2


def scale(key):
    # Taskin 1786, V&A 1121–1869, catalogue p.100. Extend the last
    # interval by two semitones. Interpolate log length and nut distance.
    anchors = [(36,1390,122), (48,1044,102), (60,653,81),
               (72,345,61), (84,172,41), (89,125,35)]
    for (a, x, r), (b, y, s) in zip(anchors, anchors[1:]):
        if key <= b or b == 89:
            f = (key-a)/(b-a)
            return .001*x*(y/x)**f, .001*(r+(s-r)*f)
    raise ValueError(key)


def prepare(out, wood, mesh, band, ranks, study, flexible):
    p = {k: float(v) for k, v in read(CARD)}
    woodpack = wood+'-fpl-gtr282'
    loss = wood+('-loss' if wood == 'spruce-sitka' else '')+'-bremaud2012'
    p.update(rho=scalar(woodpack, 'density-12pct', 'kg/m3'),
             el=scalar(woodpack, 'young-modulus-longitudinal', 'MPa'),
             er=scalar(woodpack, 'er-over-el', '1'), glr=scalar(woodpack, 'glr-over-el', '1'),
             nu=scalar(woodpack, 'nu-lr', '1'), eta=scalar(loss, 'loss-factor-longitudinal', '1'),
             leaf_e=scalar('ensinger-tecaform-ad-natural', 'flexural-modulus', 'MPa'),
             mesh=mesh, band=band, ranks=ranks)
    n = int(p['last_key']-p['first_key'])+1
    wires = []
    for i in range(n):
        key = int(p['first_key'])+i
        length, pluck = scale(key)
        brass = key < 55
        pack = 'brass-cartridge-c26000-mil-hdbk-698a' if brass else 'music-wire-spring-moduli-fuchs-1968'
        rho = scalar(pack, 'density', 'kg/m3') if brass else 7850.
        young = scalar(pack, 'young-modulus', 'MPa')
        diameter = .001*next(d for lo,d in [(79,.20),(70,.23),(61,.26),
                             (49,.29),(43,.33),(40,.37),(38,.42),(36,.47)] if key>=lo)
        mu = math.pi/4 * diameter**2 * rho
        ei = math.pi/64 * diameter**4 * young
        tension = mu*(2*length*p['concert_hz']*2**((key-69)/12))**2 - ei*(math.pi/length)**2
        assert 5 < tension < 300 and 0 < pluck < length
        for rank in range(ranks):
            wires.append(dict(key=key, x=(i+3)*p['pitch_m'] + rank*p['choir_spacing_m'],
                              length=length, diameter=diameter, mu=mu, ei=ei, tension=tension,
                              brass=brass, pluck=pluck-rank*p['register_gap_m'],
                              clearance=p['clearance_m']+rank*p['stagger_m']))
    notes, seconds = performance(study)
    p['bridge_ei'] = 0. if flexible else p['bridge_modulus_pa']*p['bridge_width_m']*p['bridge_height_m']**3/12
    out.mkdir(parents=True, exist_ok=True)
    with (out/'assembly.txt').open('x') as f:
        print(len(wires), len(notes)*ranks, round(seconds*RATE), file=f)
        for name in 'mesh band pitch_m bridge_height_m tail_margin_m board_h_m bridge_kg_m rho el er glr nu eta leaf_length_m overlap_m leaf_width_m leaf_thickness_m leaf_e travel_m clearance_m pad_drag_kg_s wire_bending_loss air_density sound_speed air_viscosity'.split():
            print(p[name], file=f)
        print(p['bridge_ei'], file=f)
        for w in wires:
            print(*(w[k] for k in ['x','length','diameter','mu','ei','tension','pluck','clearance']), file=f)
        for e in notes:
            for rank in range(ranks):
                print(int(e['key']-p['first_key'])*ranks+rank, *(round(RATE*e[k]) for k in ['on','off','rise']), file=f)
    with (out/'layout.json').open('x') as f:
        json.dump(dict(card=p, wood=wood, wires=wires, events=notes, rate=RATE,
                       seconds=seconds), f, separators=(',',':'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(directory):
    files = {'layout.json','assembly.txt','pressure.f32','action.f32',
             'escapes.tsv','frames.f32','nodes.tsv'}
    signed = {name: sha for sha, name in read(directory/'take.sha256')}
    if signed.keys() != files:
        raise ValueError('incomplete solve')
    for name, sha in signed.items():
        if digest((directory/name).read_bytes()) != sha:
            raise ValueError(f'{directory}/{name} belongs to another solve')
    return digest((directory/'take.sha256').read_bytes())


def package(directory, target):
    """One pressure calibration and one set of display units for both materials."""
    import numpy as np
    take = verified(directory)
    info = json.loads((directory/'layout.json').read_text())
    info.update(id=take, assets={}, nodes=np.loadtxt(directory/'nodes.tsv',dtype=int).tolist())
    n, count, size = map(int, (directory/'assembly.txt').read_text().splitlines()[0].split())
    ranks = info['card']['ranks']
    if ranks != 2:
        raise ValueError('The comparison view requires both 8-foot registers')
    assert count == len(info['events'])*ranks and n == len(info['wires'])
    assert size == round(info['seconds']*RATE)
    slips = sorted(read(directory/'escapes.tsv'),key=lambda s:int(s[0]))
    assert len(slips) == count
    info['escapes'] = []
    for index, row in enumerate(slips):
        i,t,w = map(int,row[:3])
        e = info['events'][i//ranks]
        assert i == index and info['wires'][w]['key']==e['key'] and w%ranks==i%ranks
        assert e['on']*RATE < t < e['off']*RATE and float(row[7])>0
        info['escapes'].append([t, *map(float,row[3:])])

    def publish(key, data):
        decoded = digest(data)
        data = gzip.compress(data, compresslevel=2, mtime=0)
        sha = digest(data)
        name = f'{take[:12]}-{key}-{sha[:12]}.gz'
        with (target/name).open('xb') as stream:
            stream.write(data)
        info['assets'][key] = dict(file=name,sha=sha,take=take,decoded=decoded)

    pressure = np.fromfile(directory/'pressure.f32','<f4').reshape(size,2)
    for key, mic in [('direct',pressure[:,0]), ('room',pressure.sum(axis=1))]:
        pcm = np.rint(mic*16384.)
        assert np.isfinite(pcm).all() and 0 < np.abs(pcm).max() < 32768
        pcm = pcm.astype('<i2').tobytes()
        ff = ['ffmpeg','-v','error','-threads','1']
        dest = target / f'{take[:12]}-{key}.flac'
        subprocess.run(ff+['-n','-f','s16le','-ar','48000','-ac','1','-i','pipe:0',
            '-threads','1','-c:a','flac',str(dest)],input=pcm,check=True)
        assert subprocess.check_output(ff+['-i',str(dest),'-f','s16le','pipe:1'])==pcm
        info['assets'][key] = dict(file=dest.name,sha=digest(dest.read_bytes()),take=take,pcm=digest(pcm))

    # Trailing 800-sample windows. Jack height is linear, stored energy
    # and board speed use fixed square-root bins. Zero stays zero.
    frames = np.fromfile(directory/'frames.f32','<f4').reshape(size//800,3*n+len(info['nodes']))
    assert np.isfinite(frames).all()
    fields = np.concatenate((frames[:,:3*n:3]/info['card']['travel_m'],
                             np.sqrt(frames[:,1:3*n:3]/.001),
                             np.sqrt(frames[:,3*n:]/.025)),axis=1)
    assert np.isfinite(fields).all()
    packed = np.rint(np.clip(fields,0,1)*255).astype('u1')
    for j,chunk in enumerate(np.array_split(packed,2)):
        publish(f'field{j}',chunk.tobytes())

    # Slip is usually over inside one video frame. Keep a separate
    # 8 kHz strip from every jack including the one-way return.
    trace = np.fromfile(directory/'action.f32','<f4').reshape(-1,9)
    assert np.isfinite(trace).all()
    ids = trace[:,0].astype(int)
    ticks = trace[:,1].astype(int)
    off = np.repeat([round(e['off']*RATE)-round(e['on']*RATE) for e in info['events']],ranks)
    # The last sample on the way back is within six ticks of rest.
    strip = np.zeros((count,321+240,5),dtype='<i2')
    units = np.rint(trace[:,[2,3,4,5,7]]*[2e6,2e6,2e6,2e6,20000])
    assert np.abs(units).max()<32768
    for mask,slot,width in [(ticks<=1920,ticks//6,321),
                            (ticks>=off[ids],321+(ticks-off[ids])//6,240)]:
        use = mask & (slot<561)
        assert np.unique(ids[use]*561+slot[use]).size==width*count
        strip[ids[use],slot[use]]=units[use]
    publish('jack',strip.tobytes())
    return info


def export(target, sources):
    target.mkdir(parents=True,exist_ok=False)
    takes = [package(directory,target) for directory in sources]
    a,b = takes
    for key in ['events','wires','rate','nodes','seconds']:
        assert a[key]==b[key], key
    assert [a['wood'], b['wood']]==['spruce-sitka','cedar-western-red']
    assert {k for k in a['card'] if a['card'][k]!=b['card'][k]} <= {'rho','el','er','glr','nu','eta'}
    with (target/'index.json').open('x') as stream:
        json.dump(takes,stream,separators=(',',':'),allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--export', type=Path,nargs=2, metavar=('SPRUCE','CEDAR'))
    parser.add_argument('--wood', choices=['spruce-sitka', 'cedar-western-red'], default='spruce-sitka')
    parser.add_argument('--mesh', type=float, default=0.0175)
    parser.add_argument('--study', action='store_true', help='first rehearsal timing')
    parser.add_argument('--flexible', action='store_true', help='remove bridge bending stiffness')
    parser.add_argument('--band', type=float, default=16500)
    parser.add_argument('--ranks', type=int, choices=[1,2], default=2)
    args = parser.parse_args()
    if args.export:
        export(args.out,args.export)
    else:
        prepare(args.out, args.wood, args.mesh, args.band, args.ranks, args.study, args.flexible)
