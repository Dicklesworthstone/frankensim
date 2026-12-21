"""K.208 player and balance-rail choices. No acoustic data enters this file."""
import gzip
import json
from pathlib import Path
import subprocess

TOOLS = Path(__file__).resolve().parent


def phrasing(events):
    """Play through the two repeats. Offsets in ms, by sounding bar and tick.

    Separate the upper voice from the octave strokes, take more time over
    the two descents in the reprise, let the following turn catch up. The
    octave G is tucked under the upper G. In the shakes, lean on the first
    B, then release towards the resolution. This is a reading of Ross,
    with the same score and concert pitch as the preceding performance.
    """
    inflection = {
        1: {724: 10, 1440: -8},
        8: {0: -10, 576: 7, 1344: 10},
        10: {1248: 33, 1344: 22},
        11: {96: 8, 192: 12, 480: 10, 576: 17, 672: 10, 864: 24, 960: 15, 1056: 7},
        # Wait above C-sharp and A before the second A–G-sharp–A.
        # Recover the time as the fourth finger reaches for C-sharp.
        12: {192: 9, 288: 13, 480: 46, 576: 48, 672: 39, 864: -18, 960: -7, 1056: -9},
        20: {96: 32},
        21: {1152: 9, 1248: 31, 1440: -8},
        22: {576: 6, 864: -19, 960: -20},
        23: {1344: 32},
        24: {1248: 24},
        25: {96: 9, 192: 6, 480: 30, 576: 38, 672: 35, 864: 32, 960: 36, 1056: 23},
        29: {936: 8, 976: 13, 1010: 12, 1039: 10, 1066: 9, 1091: 7, 1117: 8},
        31: {192: 9, 288: 8, 864: 17},
        32: {96: 16, 192: 11, 288: 6, 480: 10, 576: 11, 672: 12,
             768: 14, 864: 14, 960: 7, 1056: 9, 1152: 10},
        37: {336: 10, 373: 8, 421: 5, 533: 6, 549: 11, 562: 15, 574: 17,
             585: 18, 594: 14, 605: 9, 617: 6, 1248: -25, 1344: -18, 1440: -23},
        39: {420: -16, 452: 13, 481: 9, 499: 24, 519: 13, 534: 9, 546: 5, 678: 11},
        40: {941: 9, 983: 13, 1021: 14},
        44: {960: 9, 1056: 35, 1248: 9},
        46: {1344: 8, 1440: 29},
        48: {419: 7, 450: 10, 475: 12, 492: 23, 508: 11, 535: 9, 547: 13,
             768: 29, 864: 18, 960: 15, 1056: 9, 1248: 17, 1344: -12, 1440: -26},
        50: {192: 9, 240: 12, 288: -9, 408: 5, 431: 12, 449: 16, 465: 14,
             479: 10, 490: 16, 499: 9, 507: 5, 514: 6, 521: 4, 540: 7, 654: 16},
    }
    # Departures from the previous release plan. Bind the short steps
    # into the second call, leave air at the ends of the two figures.
    carry = {
        1: {0: 27, 384: 32, 724: -24, 768: 21, 1344: 10, 1440: 27},
        2: {0: -25, 192: 16, 532: 36, 576: 11, 916: 30, 960: -18},
        8: {576: 72, 864: 29, 960: 41, 1344: 41},
        22: {576: 53, 864: 30, 960: 66, 1344: 35},
        25: {288: 29, 480: 29, 576: 25, 672: 35, 864: 21, 960: 25},
        37: {421: 10, 461: -18, 490: 5, 511: 3, 617: 18},
        39: {420: 16, 452: -15, 481: 16, 499: -4, 633: 21},
        48: {419: 14, 450: -12, 475: 17, 492: -7, 684: 13},
        50: {408: 13, 431: -12, 449: 17, 465: 7, 479: 8, 490: 5,
             507: -7, 547: -5, 561: 10, 571: 12, 597: 18, 654: 31},
    }
    prior = {}
    for e in events:
        k, bar, tick = e['key'], e['playBar'], e['tick'] % 1536
        delay = 0 if e['hand'] else .001*inflection.get(bar,{}).get(tick,0)
        length = 0 if e['hand'] else .001*carry.get(bar,{}).get(tick,0)
        # Anticipate the unloaded approach of the pad and the time to
        # move both followers against their loads. No slip is prescribed.
        short = e.get('gesture') == 'turn' and e['off']-e['on'] < .14
        rise = .015 + e['rise'] * (1. if short else 1.09)
        e['on'] += delay + .49*e['rise'] - .57*rise
        e['rise'] = rise
        e['off'] += delay + length - (.006 if short else .008)
        e['off'] = max(e['off'], e['on']+rise+.001)
        if k in prior:
            p = prior[k]
            e['on'] = max(e['on'], p['on'] + p['rise'] + .066)
            p['off'] = min(p['off'], e['on']-.065)
            e['off'] = max(e['off'], e['on']+rise+.001)
        prior[k] = e
    events.sort(key=lambda e:e['on'])


def choose(card, events):
    return json.loads(subprocess.check_output(
        ['node', '--max-old-space-size=650', TOOLS/'k208_fingering.mjs'],
        input=json.dumps(dict(card=card, events=events)).encode(), timeout=840))


def prepare_touch(card, wires, events, plan):
    """A wood stock, or a folded section for the light alloy mechanism.

    Measured balance distances and assumed section in k208.md. The pin
    line for the raised keys is further from the sitter. Use the same
    geometry for both rank lifts, the reflected loads and the 3D model.
    """
    assert card['ranks'] == 2 and len(events) == len(plan)
    metal = 'proof_pa' in card
    section = .011*.012
    if metal:
        section -= (.011-.00032)*(.012-.00032)
    density = card['rho'] if metal else 448.
    levers = []
    for back,front in zip(wires[::2], wires[1::2], strict=True):
        sharp = back['key'] % 12 in (1,3,6,8,10)
        balance = .257 - .141 - (.0138 if sharp else 0.)
        length = .257 + back['pluck']
        mass = section*length*density
        bias = .0125
        levers.append([balance,mass*(length**2/12+bias**2),mass*9.80665*bias,.0008])
        back['pivot'] = front['pivot'] = balance
        front['lift'] = back['lift']*(balance+front['pluck'])/(balance+back['pluck'])
        front['clearance'] = back['clearance']+.5*(front['lift']-back['lift'])+card['stagger_m']
    reaches = []
    for e,grip in zip(events,plan,strict=True):
        e.update(grip)
        angle, side, roll = e['pose'][:3], e['pose'][3], e['pose'][4]
        arm = .257-.001*e['land'][1]-levers[int(e['key']-card['first_key'])][0]
        if not 0 < arm < .16:
            raise ValueError('Finger beyond the head of the lever')
        # A flexion command, followed by an earlier, quicker opening.
        # The jack can leave its support and continue falling on its own.
        if e['rise'] > e['off']-e['on']:
            raise ValueError('Lift before the end of the approach')
        turn = e.get('gesture') == 'turn'
        e['lift'] = .016 if turn else .023 if e['hand'] else .020
        e['preload'] = 1.30 if turn else 1.42 if e['hand'] else 1.35
        e['hold'] = .55
        e['settle'] = .068
        e['tone'] = 1.6
        digit = e['finger']+(0 if e['hand'] else 5)
        reaches.append([digit,arm,e['preload'],e['lift'],e['hold'],e['settle'],
                        *angle,side,e['tone'],roll])
    return levers,reaches


def write_manual(f, bones, levers, reaches, allowance):
    f.write('manual ')
    for row in [*bones,[allowance],*levers,*reaches]:
        print(*row,file=f)


def perform(card, wires, events, player=None):
    """Author the same played notes for both registers and every material."""
    if player is None:
        phrasing(events)
        fingers = choose(card, events)
    else:
        # Recover only the player's inputs. Even the finger dimensions
        # come from the shared anatomy, never the recorded contact traces.
        with gzip.open(player) as f:
            score = json.load(f)
        def written(notes):
            return sorted((e['playBar'],e['tick'],e['hand'],e['key']) for e in notes)
        if written(score['events']) != written(events):
            raise ValueError('Different notes in saved fingering')
        events[:] = score['events']
        fingers = dict(plan=[{} for e in events], reach=score['reach'],
                       bones=json.loads(subprocess.check_output(
                           ['node', TOOLS/'k208_fingering.mjs', '--bones'], timeout=60)))
    levers, reaches = prepare_touch(card, wires, events, fingers['plan'])
    card.update(section_m=[.0035,.0025], stop_allowance_m=.0015)
    return dict(levers=levers, reach=fingers['reach']), (fingers['bones'],levers,reaches)


def mechanism(f, card, commands):
    print('sections',*card['section_m'],file=f)
    write_manual(f,*commands,card['stop_allowance_m'])


def check_commands(info, rows):
    """The drawn hand must agree with the arm and posture used for each press."""
    p = info['card']
    if (rows[0].split()[0] != b'sections' or list(map(float, rows[0].split()[1:])) != p['section_m']
            or not rows[1].startswith(b'manual ') or float(rows[6]) != p['stop_allowance_m']):
        raise ValueError('Inconsistent soundboard or stop')
    count = len(info['levers'])
    if [list(map(float, r.split())) for r in rows[7:7+count]] != info['levers']:
        raise ValueError('Different balance rails')
    for e, row in zip(info['events'], rows[7+count:], strict=True):
        digit = e['finger']+(0 if e['hand'] else 5)
        arm = .257-.001*e['land'][1]-info['levers'][int(e['key']-p['first_key'])][0]
        expected = [digit,arm,e['preload'],e['lift'],e['hold'],e['settle'],
                    *e['pose'][:4],e['tone'],e['pose'][4]]
        if list(map(float, row.split())) != expected:
            raise ValueError(f"Different finger command at {e['on']} s")


def strips(info, trace, frames, publish):
    """Retain every recorded contact. Age codes are positive milliseconds
    plus one during flexion and negative milliseconds minus one on lift.
    The padding in each two-row strip compresses to almost nothing.
    """
    import numpy as np

    events = info['events']
    rate = info['rate']
    assert rate == 48000 and np.isfinite(trace).all()
    rows = trace.reshape(-1, 13)
    rows = rows[rows[:, 0].argsort(kind='stable')]
    counts = np.bincount(rows[:, 0].astype(int))
    assert len(counts) == len(events) and counts.min() > 0
    width = int(counts.max()+1)//2
    scale = [320000, 16000, 2e6, 2e5, 2e5, 2e5, 8e6, 5000, 1000, 1000, 5e5]
    hands = np.zeros((len(events), 2*width, 12), dtype='<i2')
    # The overview and key close-up read the actual angle at their
    # 60 Hz clock, even before opening the high-rate finger trace.
    pivot = np.zeros((frames, len(info['levers'])), dtype='u1')
    start = 0
    for i, (e, count) in enumerate(zip(events, counts, strict=True)):
        on, off = (round(e[field]*rate) for field in ('on', 'off'))
        length = off-on
        part = rows[start:start+count]
        start += count
        t = np.r_[0:min(3841, length):48, 4800:length:960, length:length+3073:48]
        assert (part[:, 0] == i).all() and np.array_equal(t, part[:, 1])
        codes = np.where(t < length, 1+t//48, -1-(t-length)//48)
        values = np.rint(part[:, 2:] * scale)
        if abs(values).max() >= 32768 or abs(codes).max() >= 32768:
            raise ValueError(f'Finger trace out of range at note {i}')
        hands[i, :count, 0] = codes
        hands[i, :count, 1:] = values
        k = int(e['key']-info['card']['first_key'])
        idx = np.arange(on//800, (off+3073)//800)
        angle = np.interp(800*idx+799-on, t, part[:, 2])
        assert (angle >= 0).all() and (angle <= .1).all()
        pivot[idx, k] = np.rint(angle*2550)
    info['gripRows'] = 2*width
    publish('pivot', pivot.tobytes())
    publish('finger', hands.tobytes(), 2*len(events))
