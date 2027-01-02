"""Shoulder-held posture and Chaconne plan for the common bowed-string player.

The score gives the pitches, desired wrist roll and bowing. The pads
determine when a stop speaks, whether it seats and how much of the load
actually reaches the ribbon. All positions here are SI, times in ms.
"""
import json

import numpy as np

import cello_player as hand
from violin_player import OPEN


# The same adult skeleton, with a closer hand frame in high positions.
# A wide pad can bear across two neighbouring strings. Its two string
# stations need not coincide, particularly at the shorter G.
REACH = hand.Reach(np.array([-.040,-.012,.012,.035]),
                   np.array([.026,.019,.018,.018]),
                   np.arange(10,37)*.005, fifth=.005,
                   stagger=True, sustain_pair=True)
PREPARE = 150
CARD = json.loads((hand.DATA/"instruments/descriptions/violin/cannone-live.json").read_text())
HOLD = CARD["hold"] | CARD["recital_fingers"]


def notation(notes, bars):
    score = np.asarray(notes, dtype=int).copy()
    score[:,3] += np.asarray(OPEN)[score[:,2]]
    return np.column_stack((score, np.searchsorted(bars,score[:,0],side="right")))


def board(nut, bridge, slope=CARD["clearance_slope"]):
    """The fingers reach across the board from the treble side."""
    origin = nut.mean(axis=0)
    along = bridge.mean(axis=0)-origin
    along[0] = 0.
    along /= np.linalg.norm(along)
    basis = np.array([[1.,0.,0.],along,[0.,along[2],-along[1]]])

    def placement(wires,radii,k,stop):
        point = nut[k]+(bridge[k]-nut[k])*(stop/wires[k,0])
        # Same linear string clearance as the interactive fingerboard.
        return (point-origin)@basis.T+[0.,0.,radii[k]], slope*stop
    return origin,basis,placement


def wrist(score,stops,left,fingers,control,wires):
    """One rolling hand, including fifths and held notes under a trill.

    Follow the uppermost seated voice. A finger preparing a new station
    must not carry a previous one's roll through the shift.
    """
    turn = np.zeros(len(control))
    for (a,b,k,_,_),stop in zip(score,stops,strict=True):
        if not stop.finger:
            continue
        i = stop.finger-1
        j = left.assigned[a,i]
        if j < 0:
            continue
        seated = ((left.assigned[a:b,i]==j) &
                  (fingers[a:b,i,3]>=left.rows[a:b,i,3]))
        ask = (1.-control[a:b,k,0])*wires[k,0]-stop.stop
        turn[a:b][seated] = ask[seated]
    # Blend the release of one finger's roll into the next one's pickup.
    return hand.soften(turn,9)


def swing(before,after,edge):
    """Angle the bow has to turn from some strings to others, rad.

    `edge` holds the tangents of the bridge: under the lowest string, to each pair
    of neighbours, over the highest. A pair has one of them, a single string
    all from one to the next.
    """
    (low,high),(other_low,other_high) = ((max(s),min(s)+1) for s in (before,after))
    return max(edge[low]-edge[other_high],edge[other_low]-edge[high],0.)


def changes(score,position,control,edge,*,chaconne=True):
    """Clear a leap on the preceding draw. Preserve the bass attack.

    A three-note roll pivots over its middle string. A leap to a new
    pair needs flight time instead, longest at the tip of the bow.
    """
    def remaining(j,a):
        start,_,k = score[j,:3]
        # Two skips can bracket one short note. Count the actual time
        # left after the first landing, not the original note length.
        contacts = np.flatnonzero(control[start:a,k,3])
        reserve = max(43,int(.34*(a-start)))
        return max(0,a-start-contacts[reserve-1]-1) if len(contacts)>reserve else 0

    def arrival(j,a):
        _,end,k = score[j,:3]
        contacts = np.flatnonzero(control[a:end,k,3])
        # A finger leaving early for a new stop can shorten the
        # available landing even when the next stroke is still far off.
        return min(int(.32*(end-a)),max(0,contacts[-43]-1)) if len(contacts)>43 else 0

    groups = list(hand.phrases(score))
    for (previous,old),(a,new) in zip(groups,groups[1:]):
        before = {score[i,2]:i for i in old}
        after = {score[i,2]:i for i in new}
        common = before.keys() & after.keys()
        through = bool(set(old) & set(new))
        # At the crest of the first arpeggio the outside note leads
        # each stroke. The middle A returns on the very next attack.
        # Roll off the outside wire towards A. Lifting the whole pair
        # here can take more than half the middle note away.
        if (chaconne and len(before)==2 and len(after)==1 and 110<=score[new[0],4]<=116
                and 2 in before and before.keys()|after.keys()=={1,2,3}):
            outside, = before.keys()-{2}
            n=min(108,remaining(before[outside],a),int(.72*(a-previous)))
            if n:
                control[a-n:a,outside,3]*=hand.ease((np.arange(n,0,-1)/n-.58)/.42)
            continue
        if common and (through or len(before)+len(after)<4 or len(common)==2):
            if len(before)==len(after)==2 and len(common)==1:
                # Use the time on this pair, not the whole duration of
                # either note. The inner pair of a four-note roll can
                # last only half as long as the bass. Keep its contact.
                # Start the first roll at the heel, with little lever
                # arm. Turn about the D string without a second attack.
                roll = 58 if previous == 0 and score[old[0],4] == 1 else 108
                if chaconne and score[old[0],4] == 176:
                    # The hand has moved close to the frog for these
                    # three-note chords. Turn through A without a break.
                    roll = 60
                for k in before.keys()-common:
                    n = min(roll,remaining(before[k],a),int(.72*(a-previous)))
                    if not n:
                        continue
                    control[a-n:a,k,3] *= hand.ease((np.arange(n,0,-1)/n-.58)/.42)
                for k in after.keys()-common:
                    n = min(roll,int(.72*(min(score[j,1] for j in new)-a)))
                    if not n:
                        continue
                    control[a:a+n,k,3] *= hand.ease((np.arange(n)/n-.58)/.42)
            continue
        angle = swing(before.keys(),after.keys(),edge)
        if angle > 1e-6:
            # Rest-to-rest sweep at an assumed 45 m/s². Even at the
            # heel the wrist needs time to roll across a skipped string.
            # The shoulder-held viola can pivot at the frog in the
            # time to lift (48 ms). Longer levers need the full sweep.
            dt = max(110 if chaconne else 48,int(np.ceil(1000*np.sqrt(6*angle*(position[a]+.04)/45))))
            # A rest between phrases is already available for the sweep.
            # Otherwise remaining() sees the last attack followed by its
            # own full gap and may delay a new attack after seconds of air.
            # Keep the historical Chaconne plan byte-for-byte.
            if not chaconne and a - max(score[j,1] for j in old) >= dt:
                continue
            early = min(remaining(j,a) for j in before.values())
            late = min(arrival(j,a) for j in after.values())
            free = min(early,dt)
            wait = min(late,dt-free)
            for k,j in before.items():
                t = score[j,0]
                control[t:a,k,3] *= hand.ease((np.arange(a-t,0,-1)-free)/min(38,max(12,(a-t)//6)))
            if wait:
                for k,j in after.items():
                    n = min(wait+18,score[j,1]-a)
                    control[a:a+n,k,3] *= hand.ease((np.arange(n)-wait)/18.)


def attacks(left,score,control,*,chaconne=True):
    """An impulse on arrival, then only the squeeze needed for the hold.

    Kinoshita et al. (2009), PMID 19603895, motivate the dependence
    on tempo, finger and dynamic. Pulse widths and forces here describe
    a player, not measurements of the soloist.
    """
    for i,events in enumerate(left.presses):
        for event in events:
            if event.last is None:
                continue
            a,b = event.begin,event.end
            j = event.indexes[0]
            start,end,k,pitch,bar = score[j]
            effort = min(1.,control[start:end,k,3].max()/1.7)
            strength = (.72+.48*effort)*(1.,.97,.85,.78)[i]
            pulse = hand.ease(np.arange(b-a)/9.)*hand.ease((76.-np.arange(b-a))/52.)
            # Preserve the reaction of the string(s) and the lift planned
            # by the shared player. Change the excess finger force only.
            rows = left.rows[a:b,i]
            action,tension,l,r = rows[:,3:7].T
            seated = hand.seat_force(tension,action,l,l+r)
            if chaconne and k == 0 and (bar,pitch) in RINGING_BASS and b > end:
                # Relax the bass in place before lifting the pad.
                release = min(130,b-end)
                rows[-release:,7] *= 1.-hand.ease(np.arange(release)/release)
            excess = np.maximum(0.,rows[:,7]-seated)
            rows[:,7] += excess*(strength*(.86+.90*pulse)-1.)


def bow_hold(origin,basis):
    """Three middle links curl around the cane. The little tip rests on top."""
    geometry = hand.posture(origin,basis)
    cards = hand.GRIP.copy()
    cards[3,9:] = 0.
    # The recital grip curls further around the same bow. The fulcrum
    # is the inner face of each middle link, offset from the bone. Both
    # the motor command and the rendered digit need the unloaded reach.
    angle = np.deg2rad(HOLD["bearing_degrees"])
    geometry["contact"] = np.column_stack((
        cards[:,9:],np.array(HOLD["cane_height_m"])-.00054,
        HOLD["cane_radius_m"],angle)).tolist()
    for i,base in enumerate(np.deg2rad(HOLD["base_degrees"])):
        length,s,h = cards[i,[0,9,10]]
        a = angle[i]
        geometry["grasp"][i] = [length*np.cos(base)+s*np.cos(a)-h*np.sin(a),
                                length*np.sin(base)+s*np.sin(a)+h*np.cos(a)]
    geometry["grasp"][3] = HOLD["little_span_drop_m"]
    return cards,geometry


def grip_drive(target,weight,distance,balance,cards,geometry,*,commands=None,trial=None):
    """Recruit continuously through each reversal, including the initial hold.

    A trial selects the muscles, never the load delivered by a pad. Let
    the shared finger solver replay the selection without resetting at
    a bow change. The four recorded loads are an independent check.
    """
    if trial is None and commands is None:
        return hand.recruitment(target,weight,distance,balance=balance)
    if trial is not None:
        if trial.shape != (len(target),5) or not np.isin(trial[:,0],hand.EFFORT).all():
            raise ValueError("Wrong duration or effort in bow rehearsal")
        selected = np.empty_like(target)
    else:
        choices = np.empty((len(target),len(hand.EFFORT),4))
    for i,effort in enumerate(hand.EFFORT):
        if trial is not None and not (trial[:,0]==effort).any():
            continue
        drive = hand.recruitment(target*effort,weight,distance,balance=balance)
        if trial is None:
            choices[:,i] = drive
        else:
            use = trial[:,0]==effort
            selected[use] = drive[use]
    if trial is not None:
        return selected
    arm,share = hand.bearings(target,distance)
    with commands.open("xb") as out:
        for part in (hand.EFFORT,np.column_stack((cards,geometry["grasp"],hand.LEVERS)),
                     np.column_stack((weight*balance,arm,share,choices.reshape(len(target),-1)))):
            np.asarray(part,dtype="<f8").tofile(out)


# Finger tenures in ms, counted from the attack on G. The upper pair
# can ring under the same hand frame after the bow leaves the bass.
RINGING_BASS = {(1,62):740, (2,61):600}


def crossing_limits(position, speed, fast, speed_limit):
    """How far from the frog the bow may be at each moment the hand would be too fast."""
    shorter = np.minimum(position[fast],position[fast+1])
    return np.maximum(.125,shorter*(speed_limit-.17)/speed[fast])


def play(solver,folder,wires,radii,nut,bridge,offsets,plan,*,commands=None,trial=None):
    """Realise the prepared posture and the entire score without resets."""
    drawing = plan()
    position,control,bars,notes,strokes,crossings = drawing
    score = notation(notes,bars)
    stops = hand.fingering(score,strokes,wires,OPEN,
                           on_string=dict(enumerate(score[:,2])),reach=REACH)
    nut,bridge = (p[:,[0,2,1]]*[1,1,-1] for p in (nut,bridge))
    origin,basis,placement = board(nut,bridge)
    # Extend only the finger's tenure. Keep the bow on its own clock.
    # Unloading starts eight ms before the end of the requested hold.
    seats = score.copy()
    for j,(a,b,k,pitch,bar) in enumerate(score):
        if k == 0 and (bar,pitch) in RINGING_BASS and j+2 < len(stops):
            if stops[j].position == stops[j+2].position:
                until = min(a+RINGING_BASS[bar,pitch]+8,score[j+2,1]-135)
                seats[j,1] = max(b,until)
    # Leave the stopped D under the fourth finger. After two seconds
    # of free decay the spare middle finger comes to rest on open D.
    # The light touch acts through the pad after the hair has lifted.
    rests = []
    rest_at = score[-1,1]+2000
    if (score[-1,4] == 257 and score[-1,2] == 1 and not stops[-1].finger
            and rest_at < len(position)):
        rests.append((rest_at,len(position),1,2))
    left = hand.prepare(seats,stops,len(position)-1,wires,radii,crossings,
                        strokes=strokes,reach=REACH,placement=placement,
                        final_bar=257,prelude=False,touches=rests)
    return perform(solver,folder,wires,radii,nut,bridge,offsets,plan,drawing,
                   score,stops,left,origin,basis,commands=commands,trial=trial,chaconne=True)


def perform(solver,folder,wires,radii,nut,bridge,offsets,plan,drawing,
            score,stops,left,origin,basis,*,commands=None,trial=None,
            chaconne=False,hold=HOLD,nut_return=CARD["return"]["nut"]):
    """Replay a prepared hand on a given board, with one continuous bow hold."""
    position,control,bars,notes,_,_ = drawing
    # Rehearse the crossing at the frog, not just the speed along the
    # hair. A quick turn at the tip can demand too much hand travel.
    # Allow 0.17 m/s for changes in neighbouring draws. Keep the
    # finger plan and recheck the revised grip path every time.
    limits = np.full(len(position),.595)
    edge = hand.tangents(bridge+(nut-bridge)*(wires[:,6]/wires[:,0])[:,None],radii)
    speed_limit = hold["sweep_speed_mps"]
    for _ in range(6):
        hand.coordinate(score,control,position,left,prelude=False)
        changes(score,position,control,edge,chaconne=chaconne)
        frog,angle,lift,distance = hand.right_arm(control,position,wires,radii,
                                                  nut=nut,bridge=bridge,offsets=offsets)
        speed = np.linalg.norm(np.diff(frog,axis=0),axis=1)*1000.
        fast = np.flatnonzero(speed > speed_limit)
        if not len(fast):
            break
        # An arm that gathers speed slowly can end up beyond its plan.
        cap = crossing_limits(np.minimum(position,limits),speed,fast,speed_limit)
        limits[fast] = np.minimum(limits[fast],cap)
        position,control = plan(limits)[:2]
    else:
        raise ValueError(f"Bow hand cannot make the crossing at {speed.argmax()} ms")
    attacks(left,score,control,chaconne=chaconne)

    def prepared(x):
        return np.concatenate([np.repeat(x[:1],PREPARE,axis=0),x])

    fingers = hand.simulate(solver,folder,"stopping",hand.LINKS,prepared(left.rows),
                            line_impedance=np.sqrt(wires[:,1]*wires[:,2]))
    motion = fingers[PREPARE:,:,:12]
    turn = wrist(score,stops,left,motion,control,wires)
    # A measured-in-the-solve pad already contributes its resistance on
    # every return. The constant pad factor belongs to an unmodelled hand.
    losses = np.zeros(len(wires))
    _,_,*paths = hand.string_ends(control,score,stops,left,motion,wires,losses,
                                  roll=turn,pad_loss=fingers[PREPARE:,:,12:],
                                  nut_return=nut_return)
    with (folder/"returns.f64").open("xb") as out:
        if commands is not None:
            # The rehearsal includes the silent time in which the
            # performer settles the bow hold before the first draw.
            first = np.stack([path[0] for path in paths],axis=-1)
            np.repeat(first[None],PREPARE,axis=0).astype("<f8").tofile(out)
        np.stack(paths,axis=-1).astype("<f8",copy=False).tofile(out)
    del paths

    # Ablitzer et al. (2012), Table III, B1. Balance measured from
    # the stick end. The leather starts in front of the 51 mm heel.
    balance = hold["balance_m"]-hold["heel_m"]-hand.THUMB_AT
    target = control[:,:,3].copy()
    weight = hold["mass_kg"]*9.80665*np.cos(np.deg2rad(hold["tilt_degrees"]))*np.cos(angle)
    cards,geometry = bow_hold(origin,basis)
    drive = grip_drive(prepared(target),prepared(weight),prepared(distance),balance,
                       cards,geometry,commands=commands,trial=trial)
    if commands is not None:
        if np.any(control[0,:,2:]):
            raise ValueError("Rehearsal must begin at rest")
        return position,control,bars,notes
    rows = hand.grip_rows(drive)
    rows[:,:,:2] = geometry["grasp"]
    grip = hand.simulate(solver,folder,"grip",cards,rows)
    reaction = hand.press_bow(control,distance,weight,grip[PREPARE:],rehearsed=True,
                              balance=balance)
    if reaction.min()<0.:
        raise ValueError("The thumb cannot pull on the bow")
    if trial is not None:
        if trial[:PREPARE,1:].any():
            raise ValueError("Unexpected contact before the first draw")
        different = np.flatnonzero((control[:,:,3] != trial[PREPARE:,1:]).any(axis=1))
        if different.size:
            raise ValueError(f"Grip rehearsal differs from fresh replay at {different[0]} ms")

    rows = np.zeros((len(grip),2,8))
    rows[:,:,:2] = hand.SUPPORT
    rows[:,:,5:7] = 1.
    rows[:,0,7] = hold["thumb_rest_n"]+hold["opposition"]*fingers[:,:,4].sum(axis=1)
    rows[:PREPARE,1,7] = grip[:PREPARE,:,4].sum(axis=1)+weight[0]
    rows[PREPARE:,1,7] = reaction
    thumbs = hand.simulate(solver,folder,"thumbs",hand.THUMB.repeat(2,axis=0),
                           rows,opposition=True)
    player = hand.Performance(left,motion,turn,frog,angle,lift,distance,target,
                              [stop.wire for stop in (*stops,*left.damping)])
    player.save(folder/"player.bin",control,grip[PREPARE:],thumbs[PREPARE:],
                geometry=geometry)
    return position,control,bars,notes
