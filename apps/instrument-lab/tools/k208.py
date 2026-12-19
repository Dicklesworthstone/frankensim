"""Data preparation and packaging for the Scarlatti study. No microphone input."""
import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data/instruments'
SCORE = DATA / 'phrases/k208.tsv'
CARD = DATA / 'descriptions/harpsichord/description.tsv'
RATE = 48000
RIBS = [[y, .035, end, .009, .011] for y, end in
        [(.148,.71),(.306,.52),(.455,.381),(.657,.305),(.859,.244),(1.062,.164)]]


def read(path):
    return rows_of(path.read_text())


def rows_of(text):
    return [s.split() for s in text.splitlines() if s and not s.startswith('#')]


def scalar(pack, name, unit):
    rows = read(ROOT / 'data/matdb/seed-v1' / pack / 'properties.tsv')
    value, = [float(r[4]) for r in rows if r[0] == 'scalar' and r[1] == name and r[5] == unit]
    assert math.isfinite(value) and value > 0
    return value * (1e6 if unit == 'MPa' else 1)


def performance(study=False):
    if not study:
        return cantabile()
    # Player choice. Light agogic lengthening at each cadence, move through
    # the sequences, leave time for ornaments. Beat lengths precede articulation.
    bpm = [54, 54, 53, 56, 52, 53, 53, 51, 52, 53, 55, 52, 47, 45,
           49, 52, 55, 55, 55, 52, 53, 54, 49, 52, 45]
    bars = list(range(14))*2 + list(range(14, 25))*2
    beats = [0.25]
    for j, bar in enumerate(bars):
        for weight in [1.034, 0.977, 0.982, 1.007]:
            beats.append(beats[-1] + 60 * weight / bpm[bar] * (1.012 if j == 49 else 1))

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
            prev['off'] = min(prev['off'], t-0.050)
        hold = (clock(end)-clock(tick)) * (0.91 if hand else 1.0)
        # A longer cantabile overlap for the treble, except on short ornaments.
        if not hand and end-tick >= 96:
            hold += 0.039
        q = dict(key=key, hand=hand, tick=tick, bar=bars[bar]+1, playBar=bar+1,
                 on=t, off=t+max(hold, 0.040), rise=0.023 if hold < 0.16 else 0.035)
        prior[key] = q
        result.append(q)
    return sorted(result, key=lambda e: e['on']), beats[-1]+2


def cantabile():
    """Phrasing decisions in score space. No microphone or random timing."""
    # Take time over the appoggiaturas, gather the four-note figures,
    # broaden the cadences. Each return has its own reading.
    # Quarter lengths (seconds). Rounded listening landmarks from the Ross
    # performance inform the pulse, never a pitch, amplitude or decay.
    pulse = [
        (1.22,1.06,1.21,1.15), (1.11,1.07,1.20,1.23),
        (1.11,1.03,1.11,1.21), (1.12,1.07,1.12,1.10),
        (1.34,1.33,1.25,1.30), (1.04,1.13,1.09,1.06),
        (1.06,1.08,1.18,1.18), (1.63,1.54,1.22,1.42),
        (1.12,1.15,1.08,1.09), (1.11,1.20,1.28,1.13),
        (1.14,1.03,1.07,1.60), (1.26,1.10,1.14,1.19),
        (1.39,1.08,1.21,2.61), (1.45,1.40,1.52,1.43),
        (1.32,1.14,1.26,1.29), (1.16,1.08,1.09,1.21),
        (1.17,1.10,1.16,1.28), (1.17,1.12,1.12,1.06),
        (1.60,1.25,1.30,1.33), (1.07,1.18,1.09,1.15),
        (1.10,1.16,1.19,1.13), (1.61,1.52,1.23,1.39),
        (1.09,1.18,1.05,1.12), (1.14,1.31,1.47,1.24),
        (1.14,1.03,1.08,1.61), (1.31,1.09,1.13,1.22),
        (1.24,1.13,1.42,2.07), (1.09,1.04,1.01,2.26),
        (1.08,1.04,1.12,1.04), (1.14,1.01,1.04,1.12),
        (1.08,.96,.99,1.12), (1.10,1.11,1.04,1.06),
        (1.05,1.07,1.09,1.18), (1.20,1.08,1.07,1.43),
        (1.30,1.15,1.08,1.16), (1.10,1.14,1.16,1.52),
        (2.09,2.24,1.63,1.19), (1.16,1.13,1.18,1.40),
        (2.10,2.79,1.45,2.22),
        (1.18,1.08,1.29,1.16), (1.27,1.17,1.13,1.19),
        (1.07,1.01,.99,1.06), (1.17,1.14,1.14,1.15),
        (1.21,1.18,1.24,1.27), (1.33,1.09,1.32,1.25),
        (1.35,1.32,1.13,1.26), (1.11,1.13,1.07,1.36),
        (2.04,2.54,1.61,1.20), (1.25,1.79,1.92,1.97),
        (3.25,4.24,1.55,1.48),
    ]
    written = list(range(1,15))*2 + list(range(15,26))*2
    beats = [.32]
    for quarters in pulse:
        for duration in quarters:
            beats.append(beats[-1]+duration)

    # Relative lengths of the individual finger actions. Reserve the tail
    # of each turn separately. In the last bar the arrival on B is held
    # over a long silence in the bass before the octave resolution.
    turns = {
        (11,3): [170,115,96,89,82,75,81,72,78,84,92,104,180,212],
        (13,3): [254,151,138,111,108,92,103,92,104,94,106,109,119,124,139,155,107,122],
        (15,2): [168,112,108,87,92,79,86,78,81,77,92,90,99,108,119,136],
        (23,1): [242,170,138,126,108,107,104,93,106,102,122,142,226,287],
        (25,1): [400,174,146,128,117,98,112,99,124,130,139,173,357,545],
    }

    def clock(tick):
        i, k = divmod(tick, 384)
        if not k:
            return beats[i]
        j, beat = divmod(i,4)
        which = written[j],beat
        weights = turns.get(which)
        u = k/384
        if weights:
            if j==49:
                weights = [451,176,152,135,120,108,123,105,134,158,160,186,670,1290]
            elif j in (24,26,39,47):
                weights = [x*(1.12 if n<2 or n==len(weights)-1 else .98)
                           for n,x in enumerate(weights)]
            if which==(13,3):
                step = min(16,u*384/22.5) if k<360 else 16+(k-360)/12
            elif which==(15,2):
                step = k/24
            else:
                step = k/24 if k<288 else 12+(k-288)/48
            n = int(step)
            u = (sum(weights[:n])+(step-n)*weights[n])/sum(weights)
        elif which==(25,0):
            # A fermata is not an instruction to stretch each grace note.
            stops = [0,192,240,288,336,360,373,384]
            offsets = ([0,2.13,2.49,2.68,2.83,2.97,3.09,3.25] if j==49 else
                       [0,1.14,1.38,1.57,1.73,1.86,1.98,2.10])
            n = next(n for n in range(1,len(stops)) if k<=stops[n])
            f = (k-stops[n-1])/(stops[n]-stops[n-1])
            u = (offsets[n-1]*(1-f)+offsets[n]*f)/offsets[-1]
        else:
            # Lean on the first note after a leap and swing back to the
            # bass. The last sixteenths of a group lead into the next beat.
            lean = .096 if which in [(13,0),(17,1),(18,0),(22,2)] else .045
            if written[j] in (5,8) and beat==0:
                lean = -.032
            u += lean*math.sin(math.pi*u) + (.021 if beat%2 else .012)*math.sin(2*math.pi*u)
        return beats[i] + u*(beats[i+1]-beats[i])

    result = []
    notes = [list(map(int,row)) for row in read(SCORE)]
    assert len(notes)==1078 and notes==sorted(notes)
    for tick, end, key, hand in notes:
        j, local = divmod(tick,1536)
        bar, beat = written[j], local//384
        again = 14<=j<28 or j>=39
        trill = end-tick<=48
        cadence = bar==14 or (bar==25 and beat==2)
        roll = sum(x['tick']==tick and x['hand']==hand for x in result[-6:])
        length = clock(end)-clock(tick)
        if hand:
            # The bass often anticipates a suspension. Fan the dyads in
            # rising pitch order, widening into the cadence.
            step = .046 if cadence else (.024 if beat==0 else .013)
            delay = step*roll - (.019 if bar in (5,8,13,15,23,25) else .007)
            hold = length * (1.21 if end-tick<=288 else 1.055)
            if bar in (1,2,4,6,7,9,17,18,19,20,21,22):
                hold = pulse[j][beat]*((.90,.75,.87,.68) if again else (.89,.82,.90,.77))[beat]
            if end-tick==384 and bar in (3,8,10,23,24):
                hold = length * (.80 if again else .88)
            rise = (.037,.030,.034,.032)[beat] - .002*roll
            if bar in (13,23,25) and (bar,beat) in turns:
                delay = -.048 + roll*(.042 if again else .029)
                hold = min(length,.93 if bar==25 else 1.32)
        else:
            delay = (.032,.013,.024,.009)[beat] if local%384==0 else .006
            if bar in (6,7,9,18,19) and local%384==0:
                delay += .024
            if cadence:
                delay = .117 if again else .083
            if trill:
                delay = (.017 if key%12 in (1,4,8) else .006) + (.011 if again else .007)*roll
            elif again and local%384==0:
                delay *= .64
            hold = length + (.015 if trill else .042 if end-tick<=96 else .084)
            if bar in (4,17,18,20,24) and end-tick==96:
                # Separate the repeated groups, carry a high note over its skip.
                hold += .105 if key>=77 else -.063 if local%384==288 else 0.
            rise = (.021 if key%12 in (1,3,6,8,10) else .024) if trill else (
                .027 if end-tick<=96 else .038 if beat==0 else .033)
        if cadence:
            hold = (3.47 if again else 4.72) if bar==14 else (3.41 if again else 1.95)
            if hand:
                hold += .091
        if not hand and bar in (1,2) and end-tick==43:
            delay -= .069
            hold += .061
        if not hand and (bar,beat) in turns:
            rise = min(.036,rise + (.009 if local%384==0 else .003*roll))
            if local%384>=288:
                rise += .003
            hold = length + (.024 if bar==15 else .012)
        # Keep the engraved clock as the common reference even when an
        # ornament crosses a beat. Realise the turns below as gestures.
        if not hand and ((bar==13 and beat==3) or (bar==15 and 757<=local<1152)
                         or (bar==25 and 360<=local<768)):
            continue
        t = clock(tick)+delay
        if not hand and bar==1:
            # Ross 5.4–10.1 and 74.1–79.2. F sharp is an appoggiatura
            # OVER the new bass. The two last notes lead to D.
            offsets = ([.036,1.36,2.60,3.18,4.52,4.80] if again else
                       [.067,1.26,2.48,2.96,4.17,4.41])
            index = [0,384,724,768,1344,1440].index(local)
            t = beats[4*j]+offsets[index]
            hold = (offsets+[sum(pulse[j])])[index+1]-offsets[index]+(.076 if index<3 else .018)
        if not hand and bar==2:
            # 11.76, 12.01, 12.76. Lean into the upper neighbour each
            # time, letting the two resolutions arrive after the off-beat.
            offsets = [.052,.570,1.69,1.95,2.72,2.98,3.92]
            index = [0,192,532,576,916,960,1344].index(local)
            t = beats[4*j] + offsets[index] + (.064 if again and index in (2,4) else 0.)
            hold = beats[4*j]+(offsets+[sum(pulse[j])])[index+1]-t+.045
        if hand and bar==13 and beat==3:
            t = beats[4*j+3] + ([0,.095,.162,.226] if again else [0,.127,.217,.331])[roll]
            hold = pulse[j][beat] - (t-beats[4*j+3]) - (.37 if again else .19)
        if bar==14:
            t = beats[4*j]+([.0,.066,.14] if again else [.0,.058,.157])[roll if hand else 2]
            hold = (3.22 if again else 1.87) - (t-beats[4*j])
        if not hand and bar==15 and local==384:
            hold = pulse[j][1]+.105
        if hand and bar==15 and local==0:
            hold = pulse[j][0] + (.23 if again else .13)
        if hand and bar in (3,4,6,7,8,9,10,11,12,17,18,19,20,21,22):
            # Dwell on the low finger, letting the top of the chord
            # lift earlier. Anticipate big changes of position.
            direction = 1 if (beat+int(again))%2==0 else -1
            t += roll*((.033 if beat==0 else .022)+direction*.012)
            hold += (.098 if not roll else -.076) - (.066 if beat==3 else 0.)
        if bar in (5,8,23) and beat==0:
            t += (.09 if again else .067) * (roll if hand else 1)
        if not hand and bar in (4,7,11,12,13,16,17,18,19,20,21,22,24) and not trill:
            # The high strand is played by different fingers from the
            # intervening notes. Hold it across a leap, not across an
            # unrelated harmony. See the finger reach check below.
            slot = local%384//96
            if 72<=key and end-tick<=96:
                hold += (.229 if again else .17) if key>=77 else .066
            if end-tick<=96:
                t += ([.009,.019,-.026,-.039] if again else [.016,.038,-.003,-.018])[slot]
            if bar in (17,18,19) and key>=77:
                t += .044 if beat<2 else .018
                hold = min(hold,.54 if again else .63)
        if bar in (6,7,8,9,10,16,20,21) and not hand and local%384==0 and not trill:
            t += (.041,.011,.052,-.005)[beat] * (-.6 if again else 1)
        if bar in (4,5,12,14,22,24) and local>=1344 and not trill:
            hold = min(hold,beats[4*j+4]-t-(.096 if again else .053))
        # Light fingertips returning to the same key need not start
        # from as high as the hand coming down onto a chord.
        rise += (.002 if roll else 0.) + (-.003 if again and beat<=1 else .001)
        if not hand and key>=77:
            rise += .003 if beat in (0,2) else -.004
        result.append(dict(key=key,hand=hand,tick=tick,bar=bar,playBar=j+1,on=t,
                           off=t+max(.041,hold),rise=min(.040,rise)))
    ornaments(result, beats, written)
    return seat_fingers(result)


def ornaments(result, beats, written):
    """Alternative readings, in the player's layer only. See k208.md."""
    def play(j,beat,dt,key,hold,rise,hand=0,tag='turn'):
        t = beats[j*4+beat]+dt
        k = min(383,round(384*dt/(beats[j*4+beat+1]-beats[j*4+beat])))
        result.append(dict(key=key,hand=hand,tick=j*1536+beat*384+k,
                           bar=written[j],playBar=j+1,on=t,off=t+hold,rise=rise,gesture=tag))

    # 70.48–74.15. An improvised descent back into the opening tonic,
    # absent at the second cadence. The step onto A doubles the octave.
    for dt,key,hold,rise in [(2.13,54,.74,.038),(2.91,52,.90,.035),(3.84,50,.37,.026),
                              (4.18,49,1.09,.032),(5.34,47,.37,.027)]:
        b = next(i for i in range(4) if beats[53+i]-beats[52]>dt)
        play(13,b,dt-(beats[52+b]-beats[52]),key,hold,rise,1,'descent')
    play(14,0,0.,45,1.17,.034,1,'descent')

    # 65.74 and 136.8. Unroll the lower hand *before* the double
    # shake. Alternate pairs with a changing lead finger.
    for j,offsets in [(12,[.45,.634,.761,.864,.952,1.054,1.137,1.241,1.333,1.432,1.559,1.687,1.86,2.154]),
                      (26,[.30,.476,.610,.705,.792,.869,.958,1.04,1.122,1.212,1.300,1.429,1.571,1.787])]:
        for i,at in enumerate(offsets):
            keys = [(64,68),(63,66)][i%2] if i<12 else [(64,),(66,)][i-12]
            length = (offsets[i+1] if i+1<len(offsets) else beats[j*4+4]-beats[j*4+3])-at
            for r,key in enumerate(keys):
                lead = r if i%2==0 else 1-r
                play(j,3,at+lead*(.019 if i<3 else .009),key,length+.031,
                     (.034 if i in (0,12) else .022)+.002*lead)

    # 145.77 and 202.5. Lower neighbour (A sharp), then trill up
    # from B. No double strike on B as it settles onto the next beat.
    for j,offsets in [(28,[.144,.309,.450,.569,.657,.750,.834,.936]),
                      (39,[.095,.247,.395,.526,.624,.709,.791,.881,.975,1.087])]:
        for i,at in enumerate(offsets[:-1]):
            play(j,2,at,70 if i==0 else (71 if i%2 else 73),
                 offsets[i+1]-at+.026,.029 if i<2 else .021)
        anchor = next(q for q in result if q['playBar']==j+1 and q['hand']==0 and q['tick']%1536==1152)
        anchor['on']=beats[4*j+2]+offsets[-1]
        anchor['gesture']='turn'

    # 193.4 and 255.4. The final suspension grows longer on return.
    # Leave more space at the start of the repeat, then accelerate into
    # the turn, separate its two last notes, wait for the octave.
    for j,offsets in [(38,[.016,.42,.59,.759,.91,1.053,1.182,1.304,1.411,1.53,1.644,1.739,1.876,2.189]),
                      (49,[.032,.32,.557,.765,.937,1.104,1.26,1.414,1.555,1.692,1.822,1.99,2.15,2.302,2.477,3.131])]:
        keys = [71,69]+[71,73]*((len(offsets)-4)//2)+[69,71]
        for i,(at,key) in enumerate(zip(offsets,keys)):
            end = offsets[i+1] if i+1<len(keys) else beats[4*j+2]-beats[4*j+1]-.094
            play(j,1,at,key,end-at+(.018 if i<2 else .047),.035 if i<2 or i>=len(keys)-2 else .024)


def seat_fingers(result):
    """Enforce same-key returns across both voices and release overholds
    that would require spanning more than an octave or a sixth finger."""
    prior, hands = {}, [[],[]]
    for e in sorted(result,key=lambda x:x['on']):
        key = e['key']
        prev = prior.get(key)
        if prev:
            e['on'] = max(e['on'],prev['on']+max(.041,prev['rise']+.003)+.051)
            prev['off'] = min(prev['off'],e['on']-.051)
        prior[key] = e
        e['off'] = max(e['off'],e['on']+max(.041,e['rise']+.003))
        held = hands[e['hand']]
        held[:] = [q for q in held if q['off']>e['on']]
        while len(held)>=5 or any(abs(q['key']-key)>12 for q in held):
            distant=[q for q in held if abs(q['key']-key)>12]
            q = (distant or held)[0]
            q['off']=max(q['on']+max(.041,q['rise']+.003),e['on']-.024)
            held.remove(q)
        held.append(e)
    for e in result:
        down=[q['key'] for q in result if q['hand']==e['hand'] and q['on']<=e['on']<q['off']]
        assert len(down)<=5 and max(down)-min(down)<=12 and len(set(down))==len(down)
    return sorted(result,key=lambda e:e['on']),max(x['off'] for x in result)+3.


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


def prepare(out, wood, mesh, band, ranks, study, flexible, stagger=False):
    p = {k: float(v) for k, v in read(CARD)}
    if stagger:
        # The staggered registers are an alternative builder's setting.
        # Only clearance changes. Release times still emerge from contact.
        p['stagger_m'] = .00066
    p.update(mesh=mesh, band=band, ranks=ranks)
    metal = None
    ribs = RIBS
    ratio = 1.
    if wood == 'gold-14k-px0314':
        # Same card and wire strength criterion as the gold cello. Shorten
        # the speaking scale to a fifth above the ordinary scale before
        # retensioning. Changing gauge alone barely changes axial stress.
        from cello_alloy import yellow_gold
        metal = yellow_gold()
        ratio = 2/3
        ribs = [[ratio*y, *rest] for y,*rest in RIBS]
        # 100 mm folded tube, 11 x 4 mm outside, 0.16 mm wall.
        follower = metal.density*.10*(.011*.004-(.011-.00032)*(.004-.00032))
        p.update(rho=metal.density, el=metal.young, er=1., glr=metal.shear/metal.young,
                 nu=metal.poisson, eta=metal.loss, leaf_e=metal.young,
                 wire_bending_loss=metal.loss, bridge_modulus_pa=metal.young,
                 bridge_kg_m=metal.density*p['bridge_width_m']*p['bridge_height_m'],
                 register_gap_m=p['register_gap_m']*ratio, vent_y=.553*ratio,
                 follower_kg=follower, proof_pa=min(metal.proof,metal.ultimate),
                 leaf_thickness_m=.000065, leaf_tip_m=.000061, second_ratio=.96,
                 leaf_width_m=.006, scale_ratio=ratio)
    else:
        woodpack = wood+'-fpl-gtr282'
        loss = wood+('-loss' if wood == 'spruce-sitka' else '')+'-bremaud2012'
        p.update(rho=scalar(woodpack, 'density-12pct', 'kg/m3'),
                 el=scalar(woodpack, 'young-modulus-longitudinal', 'MPa'),
                 er=scalar(woodpack, 'er-over-el', '1'), glr=scalar(woodpack, 'glr-over-el', '1'),
                 nu=scalar(woodpack, 'nu-lr', '1'), eta=scalar(loss, 'loss-factor-longitudinal', '1'),
                 leaf_e=scalar('ensinger-tecaform-ad-natural', 'flexural-modulus', 'MPa'))
    n = int(p['last_key']-p['first_key'])+1
    wires = []
    for i in range(n):
        key = int(p['first_key'])+i
        length, pluck = scale(key)
        brass = not metal and key < 55
        if metal:
            rho, young = metal.density, metal.young
            length *= ratio
            pluck *= ratio
        else:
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
            # Pin the second rank to the same bridge curve as the first.
            along = key + rank*p['choir_spacing_m']/p['pitch_m']
            length = scale(along)[0]*ratio
            tension = mu*(2*length*p['concert_hz']*2**((key-69)/12))**2 - ei*(math.pi/length)**2
            if metal and not 0 < tension < math.pi/4 * diameter**2 * p['proof_pa']:
                raise ValueError(f'Gold wire above proof stress on key {key}')
            x = (i+3)*p['pitch_m'] + rank*p['choir_spacing_m']
            fraction = (x-3*p['pitch_m']) / ((n-1)*p['pitch_m']+(ranks-1)*p['choir_spacing_m'])
            thickness = (.00047-.00013*fraction)*(.92 if rank else 1.)
            if metal:
                h = p['leaf_thickness_m']
                thickness = (h+(p['leaf_tip_m']-h)*fraction)*(p['second_ratio'] if rank else 1.)
            arm = p['pivot_to_nut_m']+pluck
            lift = p['travel_m']*(arm-rank*p['register_gap_m'])/arm
            # Regulate the two quill edges level at half dip. The key
            # moves them different distances before and after that point.
            base = p['clearance_m']+.5*(lift-p['travel_m'])
            wires.append(dict(key=key, x=x, overlap=p['overlap_m']*diameter/.00029,
                              lift=lift,
                              thickness=thickness,
                              length=length, diameter=diameter, mu=mu, ei=ei, tension=tension,
                              brass=brass, pluck=pluck-rank*p['register_gap_m'],
                              clearance=base+rank*p['stagger_m']))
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
        for rib in ribs:
            print(*rib,file=f)
        if metal:
            print('mechanism',*(p[k] for k in ('rho','el','eta','follower_kg','vent_y',
                  'leaf_thickness_m','leaf_tip_m','second_ratio','proof_pa')), file=f)
        print('geometry',*(p[k] for k in ('pivot_to_nut_m','hinge_m','overhang_m','lid_rad')),file=f)
    with (out/'layout.json').open('x') as f:
        json.dump(dict(card=p, wood=wood, wires=wires, events=notes, rate=RATE,ribs=ribs,
                       seconds=seconds), f, separators=(',',':'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(directory):
    files = {'layout.json','assembly.txt','pressure.f32','action.f32',
             'escapes.tsv','frames.f32','nodes.tsv','air.f32','exchange.f32',
             'shapes.f32','radiation.f32','chamber.f32',
             'cycles.f32','player.f32','chamber-seat.f32','dry.f64','echo.f32','contact.f32'}
    manifest = (directory/'take.sha256').read_bytes()
    rows = rows_of(manifest.decode())
    signed = {name: sha for sha, name in rows}
    if signed.keys() != files or len(rows) != len(files):
        raise ValueError('incomplete solve')
    # Keep exactly the bytes that passed verification. Reopening 1.7 GB
    # per performance from removable storage also risks mixing two solves
    # if the path changes between verification and quantisation.
    data = {}
    for name, sha in signed.items():
        blob = (directory/name).read_bytes()
        if digest(blob) != sha:
            raise ValueError(f'{directory}/{name} belongs to another solve')
        if name != 'player.f32':  # already propagated to chamber-seat
            data[name] = blob
    return digest(manifest), data


def wavefronts(raw, info, total):
    """Undo both moving-end lifts on 49 spatial stations of each string.

    The first 16 ms at 2 kHz is an inspection of saved positions. There
    is no interpolation from key travel and no audio reconstruction.
    """
    import numpy as np
    cursor = 0
    wave = np.zeros((total,33,2,49),'<i2')
    valid = np.zeros((total,33),bool)
    lookup = {}
    u = np.linspace(0,1,49)
    while cursor < len(raw):
        event, tick, far, turn, near, size = raw[cursor:cursor+6]
        cursor += 6
        i,k,n = int(event), int(tick), int(size)
        assert 0<=i<total and k<=768 and k%6==0 and 0<n<=512
        q = raw[cursor:cursor+2*n].reshape(2,n)
        cursor += 2*n
        if k%24:
            continue
        wi = 2*(info['events'][i//2]['key']-int(info['card']['first_key']))+i%2
        if wi not in lookup:
            w = info['wires'][wi]
            mass = w['mu']*w['length']
            j = np.arange(1,n+1)
            sine = np.sin(np.pi*j[:,None]*u)*math.sqrt(2/mass)
            beta = math.sqrt(2*mass)/(np.pi*j)
            lookup[wi] = sine, beta, beta*np.where(j%2,1,-1)
        sine, left, right = lookup[wi]
        a,b = np.array([[near],[0]]), np.array([[far],[turn]])
        y = (q-a*left-b*right) @ sine + a*(1-u)+b*u
        codes = np.rint(y*2e6)
        assert abs(codes).max()<32768 and not valid[i,k//24]
        wave[i,k//24] = codes.astype('<i2')
        valid[i,k//24] = True
    assert valid.all() and cursor==len(raw)
    return wave


def harmonics(info, pcm, channels):
    """A display probe of actual converted left/direct pressure.

    Evaluate the finite-time Fourier integral at eight nominal harmonics.
    Keep all voices in the window. This is not a separation of sources.
    """
    import numpy as np
    signal = np.frombuffer(pcm, '<i2')[::channels]
    time = np.arange(round(.15*RATE))/RATE
    hann = np.hanning(len(time))
    cache = {}
    values = []
    for i, event in enumerate(info['events']):
        key = event['key']
        if key not in cache:
            f = info['card']['concert_hz'] * 2**((key-69)/12)
            phase = -2j*np.pi*f*np.arange(1,9)[:,None]*time
            cache[key] = np.exp(phase)*hann*(2/(hann.sum()*16384))
        start = min(slip[0] for slip in info['escapes'][2*i:2*i+2])
        peaks = np.abs(cache[key] @ signal[start:start+len(time)])
        values.append(np.round(1e6*peaks).astype(int).tolist())
    return values


def dry_modes(directory, signed, data):
    """Mass-orthogonal analysis of actual velocity snapshots.

    The dry plate includes the stiffness and inertia of the bridge and
    ribs. This view never drives a sample of sound. The sign convention
    fixes the largest excursion of each basis vector to be positive.
    """
    import numpy as np
    from scipy.linalg import eigh
    size = signed.shape[1]
    raw = np.frombuffer(data,'<f8').reshape(size+1,size)
    mass = raw[0]
    stiffness = raw[1:]
    assert np.all(mass>0) and np.allclose(stiffness,stiffness.T,rtol=1e-11,atol=1e-7)
    root = np.sqrt(mass)
    modes = 24
    values, u = eigh(stiffness/root[:,None]/root[None,:],subset_by_index=[0,modes-1])
    shapes = u/root[:,None]
    assert np.all(values>0)
    residual = stiffness@shapes-mass[:,None]*shapes*values
    error = np.linalg.norm(residual,axis=0)/np.linalg.norm(stiffness@shapes,axis=0)
    assert np.max(error)<1e-7 and np.allclose(u.T@u,np.eye(modes),atol=1e-9)
    shapes *= np.sign(shapes[np.argmax(abs(shapes),axis=0),np.arange(modes)])
    weighted = mass[:,None]*shapes
    speed = np.empty((len(signed),modes),'<f4')
    for i in range(0,len(speed),256):
        v = signed[i:i+256].astype(float)
        a = v@weighted
        assert np.all((a*a).sum(axis=1)<=(v*v)@mass*(1+1e-9))
        speed[i:i+256] = a
    hz = np.sqrt(values)/(2*math.pi)
    print(directory.name,'dry shapes',modes,'Hz',hz[0],hz[-1],'relative residual',max(error),flush=True)
    values = np.vstack((shapes,speed)).astype('<f4')
    return hz.tolist(), values.tobytes()


def package(directory, target):
    """One pressure calibration and one set of display units for both materials."""
    import numpy as np
    take, inputs = verified(directory)
    def samples(name):
        return np.frombuffer(inputs.pop(name+'.f32'),'<f4')
    info = json.loads(inputs.pop('layout.json'))
    info.update(id=take, assets={}, nodes=np.loadtxt(io.BytesIO(inputs.pop('nodes.tsv')),dtype=int).tolist())
    n, count, size = map(int, inputs.pop('assembly.txt').splitlines()[0].split())
    ranks = info['card']['ranks']
    if ranks != 2:
        raise ValueError('The comparison view requires both 8-foot registers')
    assert count == len(info['events'])*ranks and n == len(info['wires'])
    assert size == round(info['seconds']*RATE)
    slips = sorted(rows_of(inputs.pop('escapes.tsv').decode()),key=lambda s:int(s[0]))
    assert len(slips) == count
    info['escapes'] = []
    for index, row in enumerate(slips):
        i,t,w = map(int,row[:3])
        e = info['events'][i//ranks]
        assert i == index and info['wires'][w]['key']==e['key'] and w%ranks==i%ranks
        assert e['on']*RATE < t < e['off']*RATE and float(row[7])>0
        info['escapes'].append([t, *map(float,row[3:])])

    # Time pages of the dense diagnostics. Keep the compact keyboard strip
    # independent of all 1,962 plate cells. Page boundaries never cut audio.
    def publish(key, data, rows=None):
        if rows is not None:
            block = 64 if key in ('jack','wave','cycle','edge','flight') else 480
            assert len(data)%rows==0
            stride=len(data)//rows
            for i in range(0,rows,block):
                publish(f'{key}-{i//block}',data[i*stride:(i+block)*stride])
            return
        decoded = digest(data)
        data = gzip.compress(data, compresslevel=6, mtime=0)
        sha = digest(data)
        name = f'{take[:12]}-{key}-{sha[:12]}.gz'
        with (target/name).open('xb') as stream:
            stream.write(data)
        info['assets'][key] = dict(file=name,sha=sha,take=take,decoded=decoded)

    pressure = samples('radiation').reshape(size,12)
    direct = samples('pressure').reshape(size,2)
    assert np.array_equal(direct,pressure[:,1:3])
    del direct
    room = samples('chamber').reshape(size,2)
    seat = samples('chamber-seat')
    assert seat.size==size
    for key, mic in [('direct',pressure[:,0]), ('room',room), ('seat',seat)]:
        channels = 2 if mic.ndim==2 else 1
        pcm = np.rint(mic*16384.)
        assert np.isfinite(pcm).all() and 0 < np.abs(pcm).max() < 32768
        # A silent start and overview let the instrument open before a
        # listener asks for any particular recording.
        assert not np.any(pcm[:577])
        peak = np.abs(pcm).reshape(size, channels).max(axis=1)
        overview = np.maximum.reduceat(peak,np.arange(0,size,1200))/32768.
        pcm = pcm.astype('<i2').tobytes()
        ff = ['ffmpeg','-v','error','-threads','1']
        dest = target / f'{take[:12]}-{key}.flac'
        subprocess.run(ff+['-n','-f','s16le','-ar','48000','-ac',str(channels),'-i','pipe:0',
            '-threads','1','-c:a','flac',str(dest)],input=pcm,check=True)
        assert subprocess.check_output(ff+['-i',str(dest),'-f','s16le','pipe:1'])==pcm
        info['assets'][key] = dict(file=dest.name,sha=digest(dest.read_bytes()),take=take,
                                   pcm=digest(pcm),channels=channels,
                                   outline=np.rint(overview*255).astype('u1').tolist(),
                                   partials_uPa=harmonics(info,pcm,channels))

    # Trailing 800-sample windows. Jack height is linear, stored energy
    # and board speed use fixed square-root bins. Zero stays zero.
    frames = samples('frames').reshape(size//800,3*n+len(info['nodes']))
    assert np.isfinite(frames).all()
    fields = np.concatenate((frames[:,:3*n:3]/info['card']['travel_m'],
                             np.sqrt(frames[:,1:3*n:3]/.001),
                             np.sqrt(frames[:,3*n:]/.025)),axis=1)
    assert np.isfinite(fields).all()
    packed = np.rint(np.clip(fields,0,1)*255).astype('u1')
    publish('keys',packed[:,:2*n].tobytes())
    publish('board',packed[:,2*n:].tobytes(),len(packed))

    # Cavity volume order is the first visit in the x-major grid walk.
    cells = {}
    info['airMap'] = [cells.setdefault(((x-1)//4,(y-1)//4),len(cells)) for x,y in info['nodes']]
    info['volumes'] = len(cells)
    air = samples('air').reshape(size//800,2+2*len(cells))
    assert np.isfinite(air).all()
    # Signed fixed point on the pressure map. Keep flux and work in SI.
    publish('breath',air[:,:2].tobytes())
    def quantize(name,values,scale):
        scaled=np.rint(values*scale)
        if not np.isfinite(scaled).all() or abs(scaled).max()>=32768:
            raise ValueError(f'{name} out of range')
        publish(name,scaled.astype('<i2').tobytes(),len(values))
    # The same sample clock on both sides of a key. Keep the last
    # four milliseconds before the earlier escape, then another 320
    # samples including both unloads. Never infer a slip from a graph.
    release = np.array([e[0] for e in info['escapes']]).reshape(-1,2)
    first = release.min(axis=1)
    on = np.array([round(e['on']*RATE) for e in info['events']])
    assert (release.max(axis=1)-first).max()<320
    contact = samples('contact').reshape(-1,10)
    ids = contact[:,0].astype('i4')
    step = contact[:,1].astype('i4')-(first-on)[ids//2]+192
    mask = (step>=0)&(step<512)
    at = ids[mask]*512+step[mask]
    assert len(at)==count*512 and np.all(np.bincount(at)==1)
    edge = np.empty((count*512,8),'<f4')
    edge[at] = contact[mask,2:]
    edge = edge.reshape(count,512,8)
    free = release.ravel()-np.repeat(first,2)+192
    assert (edge[np.arange(count),free-1,5]>0).all()
    assert not np.any(edge[np.arange(count),free,5:7])
    quantize('edge',edge,[2e6,4e6,4e6,4e6,4e6,20000,40000,10000])

    # Positive pressure reflection on a rigid lid can still cancel a
    # direct wave. Retain both signed contributions at the close mic.
    # A row per *key*, indexed twice as wide as a per-jack page.
    echo = samples('echo').reshape(size,3)
    when = first[:,None]+np.arange(769)
    flight = np.stack((pressure[when,0]-echo[when,0],echo[when,0]),axis=-1)
    quantize('flight',flight.reshape(count,769),16384)
    # One common scale for nine outgoing sectors, the near sum and
    # both component pressures, chamber L/R and the player's seat.
    # Integrate after summing signed pressures, never sum the RMS.
    field = np.empty((len(frames),15),'<f4')
    for i in range(0,len(field),120):
        span = slice(800*i,800*min(i+120,len(field)))
        wave = np.column_stack((pressure[span,3:],pressure[span,0],echo[span,0],
                                pressure[span,0]-echo[span,0],room[span],seat[span]))
        field[i:i+120] = np.sqrt(np.mean(wave.reshape(-1,800,15)**2,axis=1,dtype=float))
    quantize('rays',np.sqrt(field),20000)
    del contact,ids,step,mask,edge,flight,echo,when,pressure,room,seat
    quantize('air',air[:,2:],500)
    exchange=samples('exchange').reshape(frames.shape)
    # Signed square roots preserve the sign of power reversals and the
    # common scale across instruments. Autoscaling is confined to drawing.
    power=exchange[:,:3*n].reshape(-1,n,3)
    assert np.isfinite(exchange).all()
    info['work'] = float(power[:,:,:2].sum(dtype=float)/60)
    quantize('port',np.sign(power)*np.sqrt(abs(power)),[80000,80000,16000])
    signed=exchange[:,3*n:]
    info['frequencies'], shapes = dry_modes(directory,signed,inputs.pop('dry.f64'))
    publish('modes',shapes)
    # Signed velocity snapshots at t = 800, 1600, ... . Split for hosting.
    motion=np.clip(np.sign(signed)*np.sqrt(abs(signed)/.10),-1,1)
    publish('motion',np.rint(motion*127).astype('i1').tobytes(),len(signed))
    wave=wavefronts(samples('shapes'),info,count)
    publish('wave',wave.tobytes(),count)

    # Two collocated components of force and velocity at every bridge
    # landing. One 16 ms interval per slip, including both endpoints.
    cycle = samples('cycles').reshape(-1,6)
    slot = cycle[:,0].astype(int)*769+cycle[:,1].astype(int)
    assert len(slot)==count*769 and np.all((cycle[:,1]>=0)&(cycle[:,1]<=768))
    assert np.array_equal(np.bincount(slot),np.ones(count*769,dtype=int))
    ordered = np.empty((count*769,4),'<f4')
    ordered[slot] = cycle[:,2:]
    quantize('cycle',ordered.reshape(count,769,4),[16000,32000,200000,200000])

    # Slip is usually over inside one video frame. Keep a separate
    # 8 kHz strip from every jack including the one-way return.
    trace = samples('action').reshape(-1,9)
    assert not inputs
    assert np.isfinite(trace).all()
    ids = trace[:,0].astype(int)
    ticks = trace[:,1].astype(int)
    off = np.repeat([round(e['off']*RATE)-round(e['on']*RATE) for e in info['events']],ranks)
    # The last sample on the way back is within six ticks of rest.
    strip = np.zeros((count,321+384,5),dtype='<i2')
    units = np.rint(trace[:,[2,3,4,5,7]]*[2e6,2e6,2e6,2e6,20000])
    assert np.abs(units).max()<32768
    for mask,slot,width in [(ticks<=1920,ticks//6,321),
                            (ticks>=off[ids],321+(ticks-off[ids])//6,384)]:
        use = mask & (slot<705)
        assert np.unique(ids[use]*705+slot[use]).size==width*count
        strip[ids[use],slot[use]]=units[use]
    publish('jack',strip.tobytes(),count)
    publish('force',strip[:,:321,4].tobytes())
    return info


def export(target, sources, extend=False):
    # Extend only the old four-take edition, leaving every existing file
    # intact. Publish the directory last so an interrupted write is invisible.
    if extend:
        if (target/'catalog.json').exists() or len(sources) != 2:
            raise ValueError('Supply both gold runs to a four-take library')
        base = json.loads(gzip.decompress((target/'index.json.gz').read_bytes()))
        if len(base) != 4:
            raise ValueError('Expected the original four-take library')
    else:
        target.mkdir(parents=True, exist_ok=False)
        base = []
    takes = base+[package(directory,target) for directory in sources]
    if len(takes) not in (2,4,6):
        raise ValueError('Supply spruce and cedar, then the staggered pair and both gold settings')
    boards = takes[:4]
    for a,b in zip(boards[::2],boards[1::2]):
        for key in ['events','wires','rate','nodes','seconds','ribs']:
            assert a[key]==b[key], key
        assert [a['wood'], b['wood']]==['spruce-sitka','cedar-western-red']
        assert {k for k in a['card'] if a['card'][k]!=b['card'][k]} <= {'rho','el','er','glr','nu','eta'}
    pairs = list(zip(boards[:2],boards[2:]))
    if len(takes) == 6:
        from cello_alloy import yellow_gold
        alloy = yellow_gold()
        for t in takes[4:]:
            p = t['card']
            assert t['wood']=='gold-14k-px0314'
            assert p['rho']==alloy.density and p['el']==p['leaf_e']==p['bridge_modulus_pa']==alloy.young
            assert p['eta']==p['wire_bending_loss']==alloy.loss
            assert p['er']==1 and p['nu']==alloy.poisson and p['glr']==alloy.shear/alloy.young
            assert p['bridge_kg_m']==alloy.density*p['bridge_width_m']*p['bridge_height_m']
            assert t['events']==takes[0]['events'] and t['seconds']==takes[0]['seconds']
            for w,old in zip(t['wires'],takes[0]['wires'],strict=True):
                assert w['key']==old['key'] and w['diameter']==old['diameter']
                area = math.pi/4*w['diameter']**2
                assert math.isclose(w['mu'],alloy.density*area)
                assert math.isclose(w['ei'],alloy.young*area*w['diameter']**2/16)
                assert 0 < w['tension']/area < min(alloy.proof,alloy.ultimate)
        pairs.append((takes[4],takes[5]))
    for a,b in pairs:
        for key in ['events','rate','nodes','seconds','ribs','wood','frequencies']:
            assert a[key]==b[key]
        assert a['card']['stagger_m']==0 and dict(a['card'],stagger_m=.00066)==b['card']
        for i,(x,y) in enumerate(zip(a['wires'],b['wires'],strict=True)):
            assert dict(x,clearance=x['clearance']+.00066*(i%2))==y
    # Keep the metadata compact as well, including on an ordinary static host.
    def encode(item):
        return json.dumps(item,separators=(',',':'),allow_nan=False).encode()
    if not extend:
        with (target/'index.json.gz').open('xb') as stream:
            stream.write(gzip.compress(encode(boards), compresslevel=9, mtime=0))
    # Full-piece pressure on the common 2 Pa digital scale. Re-read the
    # selected FLACs, including old ones during --extend. No loudness
    # compensation is applied to the listener or to the plots.
    import numpy as np
    def pressure(asset):
        path = target / asset['file']
        pcm = subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(path),
                                       '-f','s16le','pipe:1'])
        if digest(pcm) != asset['pcm']:
            raise ValueError(f'Mismatched microphone data in {path}')
        samples = np.frombuffer(pcm, '<i2')
        return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))/16384)

    catalog = []
    for t in takes:
        raw = encode(t)
        data = gzip.compress(raw,compresslevel=8,mtime=0)
        name = t['id'][:12]+'-score.json.gz'
        with (target/name).open('xb') as stream:
            stream.write(data)
        catalog.append(dict(id=t['id'],file=name,sha=digest(data),decoded=digest(raw),
                            wood=t['wood'],stagger=t['card']['stagger_m'],work=t['work'],
                            rms={k: pressure(t['assets'][k]) for k in ['room','seat','direct']},
                            rho=t['card']['rho'],el=t['card']['el']))
    with (target/'catalog.json').open('xb') as stream:
        stream.write(encode(catalog))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--export', type=Path,nargs='+', metavar='TAKE')
    parser.add_argument('--wood', choices=['spruce-sitka', 'cedar-western-red'], default='spruce-sitka')
    parser.add_argument('--extend',action='store_true',help='Append two gold solves to a classic export')
    parser.add_argument('--gold', action='store_true', help='14K alloy throughout, shortened scale')
    parser.add_argument('--mesh', type=float, default=0.0175)
    parser.add_argument('--study', action='store_true', help='first rehearsal timing')
    parser.add_argument('--stagger', action='store_true', help='lower the front quill by 0.66 mm')
    parser.add_argument('--flexible', action='store_true', help='remove bridge bending stiffness')
    parser.add_argument('--band', type=float, default=16500)
    parser.add_argument('--ranks', type=int, choices=[1,2], default=2)
    args = parser.parse_args()
    if args.export:
        export(args.out,args.export,args.extend)
    else:
        prepare(args.out, 'gold-14k-px0314' if args.gold else args.wood, args.mesh,
                args.band, args.ranks, args.study, args.flexible, args.stagger)
