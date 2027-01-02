"""Brahms I. Motor intentions for the shared finger, wrist and bow solvers."""
from dataclasses import replace

import numpy as np

import cello_player as hand
import violin_hands as posture
import violin_player as arm
import viola as v
from viola_score import reading

# Same adult, longer scale and a thumb that can come round the shoulder.
# Limit the stop itself, separately from the centre of the hand.
REACH = replace(posture.REACH, centres=np.arange(8, 55)*.005, max_step=22, ring=165)
HOLD = posture.HOLD | {"mass_kg": .070, "balance_m": .262}
END_MS = 519000
# The load at the start of a pull, in units of Z T a/beta. The C takes
# longer to release. Give it less weight at takeoff than a violinist's
# attack at the same acceleration. The ability to speak is tested at
# the bridge, not assumed here.
CATCH = 8.8
# Additional changes inside long phrase marks. No tongue or amplitude gates.
RETAKES = {(69, 2), (70, 1), (71, 1), (112, 0), (114, 2),
           (184, 2), (185, 1), (186, 1), (231, 2), (232, 1)}
# Expressive stops where there is also an open choice, and the open
# pedal under the adjacent pairs. Other assignments are solved together.
STRINGS = {(5, 0): 1, (5, 1): 1, (6, 0): 0, (7, 0): 2, (7, 1): 1,
           (6, 1): 2, (7, 2): 2, (8, 0): 1, (8, 1): 3, (9, 0): 2, (11, 0): 0,
           # Come down the D through Gb/F# before the Db and C.
           (28, 7): 2, (33, 8): 2, (83, 7): 2, (146, 2): 2, (218, 0): 2,
           (147, 1): 2, (147, 2): 2, (147, 4): 2, (148, 0): 2, (148, 2): 2,
           (149, 2): 1, (149, 4): 1, (150, 0): 1, (150, 2): 1, (150, 4): 1,
           # Descend to the D string a note early for the slurred D–B–G.
           (198, 3): 2, (201, 4): 2}


def section(first, last):
    """Millisecond times. Practice excerpts include a run-in and decay."""
    clock, gestures = reading()
    if not 1 <= first <= last <= 236:
        raise ValueError("Expected a range inside movement I")
    events = [g for g in gestures if first <= g.head.bar <= last]
    if not events:
        raise ValueError("The viola is resting throughout these bars")
    origin = 0 if first == 1 else events[0].begin-500
    end = END_MS if last == 236 else events[-1].end+1850
    # A grace and the first note can occupy the same tick.
    bars = np.array([ms for i, (h, ms) in enumerate(clock)
                     if not i or clock[i-1][0].bar != h.bar])
    return events, origin, end-origin, np.r_[bars, END_MS]-origin


def stations(events, origin, wires, tuning):
    score, marks, draws = [], {}, []
    for g in events:
        a, z = g.begin-origin, g.end-origin
        cue = g.head.bar, g.index
        if not draws or not g.head.slur or cue in RETAKES or draws[-1][-1].end != g.begin:
            draws.append([])
        draws[-1].append(g)
        for member, key in enumerate(g.keys):
            k = int(np.searchsorted(tuning, key, side="right"))-1
            if tuning == v.OPEN and cue in STRINGS:
                marks[len(score)] = STRINGS[cue]+member
            elif len(g.keys) == 1:
                # Lower positions on the descent. In the low tuning,
                # carry the upper register on the E rather than taking
                # the A over the shoulder for isolated stops.
                if tuning == v.OPEN and key == 66:
                    marks[len(score)] = 2
                if tuning == v.GOLD_OPEN and key >= 71:
                    marks[len(score)] = 3
            score.append((a, z, k, key, g.head.bar))
    score = np.asarray(score, dtype=int)
    changes = {d[0].begin-origin for d in draws}
    stops = hand.fingering(score, changes, wires, tuning, on_string=marks, reach=REACH)
    score[:, 2] = [s.wire for s in stops]
    notes = score[:, :4].copy()
    notes[:, 3] -= np.asarray(tuning)[score[:, 2]]
    return score, stops, notes, draws, changes


def bow_intent(draws, origin):
    """Piecewise smooth hair speed. Between phrases allow a silent return."""
    spans, profiles = [], []
    for group in draws:
        a, z = group[0].begin-origin, group[-1].end-origin
        if spans and a-spans[-1][1] >= 375:
            end = spans[-1][1]
            t = np.linspace(0., 1., a-end)
            spans.append((end, a))
            profiles.append(.48*np.sin(np.pi*t)**2*min(1., 925/(a-end)))
        profiles_in_draw = []
        for g in group:
            x = np.arange(g.end-g.begin)/(g.end-g.begin)
            begin, peak, end = g.speed
            profiles_in_draw.append(begin+(peak-begin)*hand.ease(x/g.crest)
                                    +(end-peak)*hand.ease((x-g.crest)/(1-g.crest)))
        u = np.arange(z-a)
        row = hand.soften(np.concatenate(profiles_in_draw), min(22, len(u)//5))
        row *= hand.ease((u+1)/min(42, .23*len(u)))*hand.ease((len(u)-u)/min(50, .24*len(u)))
        spans.append((a, z))
        profiles.append(row)
    return spans, profiles


def travel(draws, origin, changes, drag, inertia, limits):
    spans, profiles = bow_intent(draws, origin)
    # Replan both neighbouring draws when a roll has to be nearer the frog.
    bounds = np.full(len(spans)+1, .595)
    within = []
    for (a, z), profile in zip(spans, profiles, strict=True):
        if limits is None:
            within.append([])
        else:
            held = np.flatnonzero(limits[a:z] < .595)
            within.append(list(zip((np.cumsum(profile)/profile.sum())[held], limits[a+held])))
    plan = arm.directions(profiles, spans, bounds, np.array([a not in changes for a, _ in spans]), within)
    for i, points in enumerate(within):
        if points:
            free = min(far-(1-s)*plan[i]-s*plan[i+1] for s, far in points)
            bounds[i:i+2] = np.minimum(bounds[i:i+2], plan[i:i+2]+max(0., free))
    turns, needs = arm.gather(profiles, spans, drag, inertia*(CATCH/arm.CATCH),
                              bounds, np.sign(np.diff(plan)))
    velocity = np.zeros(len(drag))
    for (a, z), profile, distance in zip(spans, profiles, np.diff(turns), strict=True):
        velocity[a:z] = distance*1000*profile/profile.sum()
    position = turns[0]+np.cumsum(velocity)*.001
    if position.min() < .054 or position.max() > .596:
        raise ValueError("Unreachable position along the ribbon")
    return position, velocity, spans, needs


def intentions(events, origin, notes, changes, drag, velocity, spans, needs, effort):
    """One rolling wrist. The request becomes a moving stop only on seating."""
    control = np.zeros((len(drag), 4, 4))
    control[:, :, :2] = 1.
    control[:, :, 2] = velocity[:, None]
    force = control[:, :, 3]
    aims = [g for g in events for _ in g.keys]
    rate = np.interp(np.arange(len(drag)), [g.begin-origin for g in events],
                     [g.rate for g in events])
    phase = 2*np.pi*(np.cumsum(rate)/1000+.048*np.sin(np.arange(len(rate))*.009))
    for (a, z, k, step), g in zip(notes, aims, strict=True):
        n = z-a
        u = np.arange(n)
        if step:
            # Settle a fresh stop before the wrist rolls. The width
            # grows toward the crest of the phrase and relaxes with
            # the draw, even on one finger sustained across a bar.
            rocking = hand.ease((u-15)/min(164, .34*n))*hand.ease((n-u)/min(107, .31*n))
            centre = hand.ease(u/(g.crest*n))
            relax = hand.ease((u/n-g.crest)/(1-g.crest))
            depth = .72+.46*centre-.38*relax
            roll = g.width*rocking*depth*np.sin(phase[a:z])
            control[a:z, k, 0] = 2**(-(step+roll/100)/12)
        # Hand weight before the pull, then force proportional to the
        # characteristic impedance divided by relative bow-bridge distance.
        speed = abs(velocity[a:z])
        lead = speed[np.minimum(u+min(28, n//7), n-1)]
        touch = hand.ease(u/min(13, .14*n))*hand.ease((n-u-2)/min(36, .16*n))
        weight = min(1., speed.max()/arm.MEZZO_FORTE)
        grip = .15*weight+drag[a:z, k]*(.61*lead+.43*speed)
        if a in changes:
            grip += .39*weight*hand.ease(1-u/min(83, .46*n))
        force[a:z, k] = touch*np.maximum(arm.HELD*drag[a:z, k]*speed, effort*grip)

    crossings = []
    for j, (a, z, k, _) in enumerate(notes[:-1]):
        t, end, h, _ = notes[j+1]
        if (z != t or t in changes or abs(h-k) > 1 or min(z-a, end-t) < 50
                or (j and notes[j-1, 1] > t-24)
                or (j+2 < len(notes) and notes[j+2, 0] < t+24)):
            continue
        # Do not unload between stopped notes in one bow. Carry the
        # instantaneous arm weight across a common tangent if changing string.
        if h != k:
            crossings.append((t, k, h))
        region = force[t-18:t-18+arm.HANDOVER_MS]
        w = hand.ease(np.linspace(0., 1., len(region)))
        load = (1-w)*region[0, k]+w*region[-1, h]
        region[:, k] = (1-w)*load
        region[:, h] += w*load
    lifts = np.ones(len(control))
    for (a, z), need in zip(spans, needs, strict=True):
        arm.press(force, velocity, drag, lifts, a, z, need)
    force /= np.maximum(1., force.sum(axis=1)/arm.ARM)[:, None]
    return control, crossings


def play(solver, folder, wires, radii, tuning=v.OPEN, first=1, last=236, *,
         effort=.79, commands=None, trial=None):
    """Pass the reading and a single, reachable control history to both hands."""
    events, origin, duration, bars = section(first, last)
    score, stops, notes, draws, changes = stations(events, origin, wires, tuning)
    drag, inertia = arm.resistance(notes, duration+1, wires, tuning)
    inertia *= 440/v.TUNING

    def plan(limits=None):
        pos, speed, spans, needs = travel(draws, origin, changes, drag, inertia, limits)
        control, crossings = intentions(events, origin, notes, changes, drag, speed, spans, needs, effort)
        return pos, control, bars, notes, changes, crossings

    drawing = plan()
    nut, bridge = (p[:, [0, 2, 1]]*[1, 1, -1] for p in (v.NUT, v.BRIDGE))
    anchor, basis, placement = posture.board(nut, bridge, .004/v.BOARD)
    left = hand.prepare(score, stops, duration, wires, radii, drawing[-1],
                        tuning=tuning, strokes=changes, reach=REACH, placement=placement,
                        final_bar=236, prelude=False, sustain=True)
    return posture.perform(solver, folder, wires, radii, nut, bridge, v.bow(wires)[3],
                           plan, drawing, score, stops, left, anchor, basis, hold=HOLD,
                           commands=commands, trial=trial)
