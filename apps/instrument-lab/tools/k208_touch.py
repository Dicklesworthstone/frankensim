"""K.208 player and balance-rail choices. No acoustic data enters this file."""
import json
import math
from pathlib import Path
import subprocess

TOOLS = Path(__file__).resolve().parent
EDITION = 'articulated'


# Milliseconds to curl and to begin opening, both from the start of
# flexion. One line per gesture, in the order in which the fingers enter.
# The long D sharps in 13 and 27 lie under the answering fingers. At
# the two A cadences the second finger takes the weight back from the
# third as the left hand moves. The repeating key must still reset.
SHAKES = {
    11: [(46,231),(50,97),(34,121),(44,59),(37,53),(39,46),(41,46),(53,109),
         (46,270),(56,277)],
    13: [(54,1344),(48,98),(51,174),(42,96),(46,122),(38,71),(41,87),(39,55),
         (42,51),(35,42),(38,55),(34,45),(40,61),(47,148),(51,374),(55,362)],
    25: [(49,252),(44,72),(36,89),(41,59),(35,70),(42,60),(37,52),(39,51),
         (33,42),(43,63),(46,239),(52,246)],
    27: [(53,1298),(44,79),(55,192),(41,86),(48,111),(37,74),(40,76),(36,63),
         (38,65),(34,43),(37,47),(35,40),(39,54),(50,187),(54,320),(48,421)],
    29: [(53,149),(46,188),(37,80),(42,84),(36,51),(40,60),(35,50),(38,56),
         (43,59),(54,486)],
    37: [(55,197),(45,238),(42,104),(46,171),(37,93),(40,84),(36,56),(42,66),
         (35,49),(39,67),(37,61),(48,574),(43,305),(55,391)],
    39: [(52,174),(46,257),(38,112),(45,163),(37,83),(42,87),(35,52),(39,65),
         (34,47),(38,54),(36,51),(41,76),(40,69),(46,127),(51,325),(56,832)],
    40: [(56,179),(43,216),(40,95),(44,114),(36,76),(49,133),(41,80),(54,468)],
    48: [(49,144),(41,189),(36,83),(43,114),(35,64),(40,77),(34,48),(38,54),
         (37,72),(35,44),(39,53),(36,49),(42,62),(50,471),(44,307),(53,462)],
    50: [(52,172),(47,268),(44,183),(45,190),(40,107),(42,103),(37,64),(47,63),
         (38,58),(42,60),(40,45),(45,59),(36,44),(46,60),(35,53),(42,84),
         (48,120),(54,219),(49,608),(53,1420)],
}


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
        48: {419: 7, 450: 10, 475: 12, 492: 23, 508: 11, 535: 9, 544: 13,
             768: 29, 864: 18, 960: 15, 1056: 9, 1248: 17, 1344: -12, 1440: -26},
        50: {192: 9, 240: 12, 288: -9, 408: 5, 431: 12, 449: 15, 465: 12,
             479: 7, 490: 20, 499: 3, 507: 4, 514: -2, 521: -2, 528: -7, 534: -8,
             540: -5, 547: -12, 553: -24, 561: -43, 571: -76, 582: -47, 654: 18},
    }
    # Departures from the previous release plan. Bind the short steps
    # into the second call, leave air at the ends of the two figures.
    carry = {
        1: {0: -18, 384: -6, 724: 47, 768: 86, 1344: 130, 1440: 75},
        2: {0: -80, 192: -17, 532: 125, 576: 19, 916: 70, 960: -113, 1344: -94},
        8: {96: 128, 576: 190, 864: -102, 960: 369, 1344: -67},
        9: {96: 52, 192: 240, 576: -39, 864: -76, 960: 122},
        11: {864: 25, 960: 27, 1056: -45},
        12: {0: 64, 96: 9, 192: 53, 288: -58, 480: 41, 576: 59, 672: -10, 864: -20},
        15: {0: 41, 384: -24, 724: 63, 768: 55, 1344: 96, 1440: 102},
        16: {0: -73, 192: 8, 532: 104, 576: -9, 916: 91, 960: -60, 1344: -129},
        22: {96: 58, 576: 159, 864: -135, 960: 312, 1344: -42},
        23: {96: 88, 192: 178, 576: 29, 864: -119, 960: 94},
        25: {288: 29, 480: 29, 576: 25, 672: 35, 864: 21, 960: 25},
        # Low G clears to let the thumb travel. Tie the upper E into
        # each high G, taper off before the repeated Fs and Es.
        31: {192: -72, 288: 63, 384: -26, 480: -44, 576: -54, 672: 39,
             768: 75, 864: -51, 960: -82, 1056: 91, 1152: 86, 1248: -30, 1440: 73},
        32: {0: -103, 96: -53, 192: -32, 288: 54, 384: 76, 480: -33, 576: 51,
             672: -79, 768: 68, 864: -78, 1056: 48, 1248: -34, 1344: 65},
        42: {192: -104, 288: 28, 384: 62, 480: -36, 576: -75, 672: 66,
             768: 36, 864: -29, 960: -68, 1056: 54, 1152: 97, 1248: -65, 1440: 102},
        43: {0: -86, 96: -58, 192: -71, 288: 26, 384: 32, 480: -51, 576: 49,
             672: -107, 768: 84, 864: -88, 1056: 73, 1248: -62, 1344: 38},
    }
    prior = {}
    turns = {bar: iter(presses) for bar, presses in SHAKES.items()}
    for e in events:
        k, bar, tick = e['key'], e['playBar'], e['tick'] % 1536
        delay = 0 if e['hand'] else .001*inflection.get(bar,{}).get(tick,0)
        length = 0 if e['hand'] else .001*carry.get(bar,{}).get(tick,0)
        # Anticipate the unloaded approach of the pad and the time to
        # move both followers against their loads. No slip is prescribed.
        if e.get('gesture') == 'turn':
            press = next(turns[bar], None)
            if press is None:
                raise ValueError(f'Extra note in the shake in playing bar {bar}')
            curl, hold = press
            rise = curl/1000
            # Open quickly during the alternation. Rest more of the
            # hand on the finger going into, and coming out of, a hold.
            e['lift'] = (.014 if hold < 80 else .017 if hold < 170 else .021)
            e['preload'] = (1.26 if hold < 80 else 1.32 if hold < 170 else 1.40)
        else:
            hold = None
            rise = .015 + 1.09*e['rise']
        e['on'] += delay + .49*e['rise'] - .57*rise
        e['rise'] = rise
        e['off'] = e['on'] + hold/1000 if hold else e['off'] + delay + length - .008
        e['off'] = max(e['off'], e['on']+rise+.001)
        if k in prior:
            p = prior[k]
            e['on'] = max(e['on'], p['on'] + p['rise'] + .066)
            p['off'] = min(p['off'], e['on']-.065)
            e['off'] = max(e['off'], e['on']+rise+.001)
        prior[k] = e
    for bar, presses in turns.items():
        if next(presses, None):
            raise ValueError(f'Missing notes in the shake in playing bar {bar}')
    events.sort(key=lambda e:e['on'])


def choose(card, events):
    return json.loads(subprocess.check_output(
        ['node', '--max-old-space-size=650', TOOLS/'k208_fingering.mjs'],
        input=json.dumps(dict(card=card, events=events)).encode(), timeout=840))


def supports(card, events):
    return json.loads(subprocess.check_output(
        ['node', TOOLS/'k208_fingering.mjs', '--supports'],
        input=json.dumps(dict(card=card, events=events)).encode(), timeout=50))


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
        e.setdefault('lift', .023 if e['hand'] else .020)
        e.setdefault('preload', 1.42 if e['hand'] else 1.35)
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


def perform(card, wires, events, score=None):
    """Author the same played notes for both registers and every material."""
    if score is None:
        phrasing(events)
        fingers = choose(card, events)
    else:
        # Recover only the player's inputs. Even the finger dimensions
        # come from the shared anatomy, never the recorded contact traces.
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


def regulation(card):
    """Nominal stock and spring dimensions. See k208.md for provenance.

    The axle and spring move with the jack. Their translating mass is
    already in the follower budget. Only add rotation relative to it.
    """
    gold = 'proof_pa' in card
    rise = .0127
    over, top, width = .003, .0155, .0025
    depth = .0068 if gold else .0037
    area = width*depth
    if gold:
        area -= (width-.00032)*(depth-.00032)
    mass = area*(over+top)*(card['rho'] if gold else 705.6)
    inertia = mass*((over**3+top**3)/(3*(over+top))+width**2/12)
    length = card['leaf_length_m']
    gauge = (card.get('leaf_bass_m', card['leaf_thickness_m'])+card['leaf_tip_m'])/2
    blade = length*gauge*card['leaf_width_m']*(card['rho'] if gold else 1410.)
    assert mass+blade < card.get('follower_kg', .004)
    inertia += blade*(rise**2+length**2/3)
    stick, diameter, bias = (.014, .00024, .0001) if gold else (.021, .0005, .0001)
    young = card['el'] if gold else 4.5e9
    loss = card['eta'] if gold else .25/4.5
    stiffness = 3*young*(math.pi*diameter**4/64)/stick**3*rise**2
    return dict(rest=[.020, .018, .010, 6000., 6.],
                hinge=[rise, inertia, stiffness, stiffness*bias/rise,
                       loss*math.sqrt(inertia*stiffness)],
                stock=[over, top, width, depth], spring=[stick, diameter, bias, young, loss])


def mechanism(f, card, commands, backing=None, action=None):
    print('sections',*card['section_m'],file=f)
    write_manual(f,*commands,card['stop_allowance_m'])
    if backing:
        print('backing', *backing['arm'], file=f)
        for row in backing['sections']:
            print(*row, file=f)
    if action:
        print('rest', *action['rest'], file=f)
        print('hinge', *action['hinge'], file=f)


def check_commands(info, rows):
    """The drawn hand must agree with the arm and posture used for each press."""
    p = info['card']
    if (rows[0].split()[0] != b'sections' or list(map(float, rows[0].split()[1:])) != p['section_m']
            or not rows[1].startswith(b'manual ') or float(rows[6]) != p['stop_allowance_m']):
        raise ValueError('Inconsistent soundboard or stop')
    count = len(info['levers'])
    if [list(map(float, r.split())) for r in rows[7:7+count]] != info['levers']:
        raise ValueError('Different balance rails')
    if 'action' in info:
        spec = regulation(p)
        if spec != info['action']:
            raise ValueError('Different action parts')
        for name in ('hinge', 'rest'):
            tag, *values = rows[-1].split()
            if tag.decode() != name or list(map(float, values)) != spec[name]:
                raise ValueError(f'Different {name} on the return')
            rows = rows[:-1]
    if 'arm' in info:
        backing = supports(p, info['events'])
        stop = 7+count+len(info['events'])
        header = rows[stop].split()
        if (header[0] != b'backing' or list(map(float, header[1:])) != info['arm']
                or info['arm'] != backing['arm']
                or [list(map(float, r.split())) for r in rows[stop+1:]] != backing['sections']):
            raise ValueError('Different wrist position or arm')
        rows = rows[:stop]
    for e, row in zip(info['events'], rows[7+count:], strict=True):
        digit = e['finger']+(0 if e['hand'] else 5)
        arm = .257-.001*e['land'][1]-info['levers'][int(e['key']-p['first_key'])][0]
        expected = [digit,arm,e['preload'],e['lift'],e['hold'],e['settle'],
                    *e['pose'][:4],e['tone'],e['pose'][4]]
        if list(map(float, row.split())) != expected:
            raise ValueError(f"Different finger command at {e['on']} s")


def strips(info, trace, frames, publish, whole=None):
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
    contacts = []
    start = 0
    for i, (e, count) in enumerate(zip(events, counts, strict=True)):
        on, off = (round(e[field]*rate) for field in ('on', 'off'))
        length = off-on
        part = rows[start:start+count]
        start += count
        t = np.r_[0:min(3841, length):48, 4800:length:960, length:length+3073:48]
        assert (part[:, 0] == i).all() and np.array_equal(t, part[:, 1])
        # Keep the actual boundaries of pad load. The last loaded
        # sample can be several ms after the command to open the hand.
        loaded = np.flatnonzero(part[:, 9] > 0)
        if not loaded.size or loaded[-1]+1 == count:
            raise ValueError(f'Incomplete finger contact at note {i}')
        contacts.append([on + int(t[loaded[0]]), on + int(t[loaded[-1]+1])])
        codes = np.where(t < length, 1+t//48, -1-(t-length)//48)
        values = np.rint(part[:, 2:] * scale)
        if abs(values).max() >= 32768 or abs(codes).max() >= 32768:
            raise ValueError(f'Finger trace out of range at note {i}')
        hands[i, :count, 0] = codes
        hands[i, :count, 1:] = values
        k = int(e['key']-info['card']['first_key'])
        if whole is None:
            idx = np.arange(on//800, (off+3073)//800)
            angle = np.interp(800*idx+799-on, t, part[:, 2])
            assert (angle >= 0).all() and (angle <= .1).all()
            pivot[idx, k] = np.rint(angle*2550)
    if whole is not None:
        # Same step size. A resilient lower rest also allows negative angles.
        info['pivotZero'] = 26
        codes = np.rint(whole.reshape(pivot.shape)*2550)+info['pivotZero']
        if not ((codes >= 0) & (codes <= 255)).all():
            raise ValueError('Key angle outside display range')
        pivot[:] = codes
    info['gripRows'] = 2*width
    publish('pivot', pivot.tobytes())
    publish('finger', hands.tobytes(), 2*len(events))
    return contacts


def articulation(info, contacts, ids, ticks, off, height):
    """Sample the two crossings of the drag threshold in Span.engage_pad.

    Each row holds first load and final unloading of the finger (1 kHz),
    then both dampers clear and both returning to the strings (8 kHz,
    back then front in each pair). All six times use the audio sample clock.
    """
    import numpy as np

    on = np.repeat([round(e['on']*info['rate']) for e in info['events']], 2)
    clear = height >= .5 * info['card']['clearance_m']
    slip = np.array([row[0] for row in info['escapes']])

    def first(mask):
        missing = ticks.max() + 1
        age = np.full(len(on), missing)
        np.minimum.at(age, ids[mask], ticks[mask])
        if missing in age:
            raise ValueError(f'Missing damper crossing at stroke {int(age.argmax())}')
        return on + age

    open_at = first(clear & (ticks < off[ids]))
    close_at = first(~clear & (ticks >= off[ids]))
    if not ((open_at <= slip) & (slip < close_at)).all():
        raise ValueError('Release outside the undamped interval')
    return np.column_stack((contacts, open_at.reshape(-1,2), close_at.reshape(-1,2))).tolist()
