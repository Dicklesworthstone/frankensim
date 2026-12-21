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
    57: (896, .046, 224), 58: (960, .018, 225), 59: (960, .318, 203),
    60: (992, .021, 222), 61: (992, .245, 208), 62: (560, .124, 218),
    64: (536, .051, 192), 66: (580, .126, 196),
    67: (514, .148, 193), 69: (581, .198, 193)
}
# Proportions of the reed's static closure pressure, first at rest then
# the extra effort at a crest. Rehearsed on this model without a receiver.
AIR = {
    52: (.445, .034), 54: (.451, .037), 55: (.453, .046),
    57: (.448, .039), 58: (.514, .04), 59: (.491, .040),
    60: (.502, .044), 61: (.466, .046), 62: (.451, .048),
    64: (.454, .036), 66: (.479, .034), 67: (.476, .048), 69: (.477, .037)
}
FILL = (255.8, 264.3, 273.7, 281.9, 290.4, 297.8, 306.7, 315.0)
# Contact intervals. Shorter refills when nearing the next finger roll.
HOLD = (.382, .408, .401, .363, .391, .375, .342, .383)
HALF_HOLE = .301
C_SHADE = .307
# The recital uses thirteen notes. Complete the live E3–A4 compass with
# forked fingerings and partial lifts, rehearsed on the low E player.
# After the usual three intentions come the stroke of the first open pad
# and breath as a fraction of closing pressure at the neutral Air setting.
LIVE_CHART = {n:(*pose,1.,.5) for n,pose in CHART.items()}
LIVE_CHART.update({
    53: (512, .000, 289, .260, .636), 56: (896, .000, 289, .287, .588),
    # A steady live half-hole needs the jaw opening that the recital
    # player gives these notes in the middle of a sustained breath.
    58: (960, .000, 269, .315, .510), 60: (992, .000, 269, .321, .500),
    63: (520, .000, 289, .366, .530), 65: (580, .010, 222, .395, .530),
    68: (769, .090, 194, 1., .530)
})
# Starting roll, duration of bend into G, effort and delay of the hand.
# The other ascents have a separate, articulated F sharp in the score.
RISES = {'High cry': (.056,.174,.030,0.), 'The return': (.074,.303,.018,.032),
         'One breath': (.042,.186,.013,.044)}
# Breath and lip gestures on the five calls. Fraction withdrawn on the
# ascent, relaxation into the held G, then jaw, breath and roll excursions.
# The two calls through F sharp use an opposing lip and breath pulse.
CALLS = {
    'High cry':     (.19, .145,  .047, .084, 0.),
    'Late lift':    (.24, .109, -.054, .041, .035),
    'Third ascent': (.21, .117, -.039, .038, .027),
    'The return':   (.25, .182,  .084, .079,-.021),
    'One breath':   (.23, 0.,    .040, .035, .012),
}
# A can be reached by releasing the left thumb alone. Leave the lower
# fingers where they are until the D. Each answer has its own lip roll,
# relaxation and thumb opening time.
CROWNS = {'Crown': (.058,.189,.074), 'Short crown': (.045,.136,.061),
          'Fleeting summit': (.051,.154,.063), 'Open sky': (.060,.182,.080),
          'One breath': (.036,.145,.070)}
# Quick pairs before the next change of fingering. Keep the main note
# under both turns. These are separate excursions of the lower lip.
TURNS = {
    'Three steps': ((141.70,.112),(141.90,.164)),
    'Over the strings': ((208.36,.106),(208.57,.184)),
    'Minor inflection': ((228.29,.166),(228.49,.232)),
    'Sustained answer': ((346.03,.119),(346.22,.193)),
    'Last climb': ((378.53,.143),(378.70,.205)),
    'Farewell': ((398.60,.154),(398.78,.209)),
}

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

def circular(t,charge):
    """Pre-charge the cheeks, raise the tongue, then inhale nasally."""
    for fill,duration in zip(FILL,HOLD):
        dt=t-fill
        if -1.<dt<1.4:
            half=duration*.5
            fill_more=ramp((dt+.93)/.56)*ramp((1.36-dt)/1.20)
            return (charge+(1-charge)*fill_more,
                    ramp((dt+half+.065)/.065)*ramp((half+.12-dt)/.12),
                    ramp((dt+half)/.048)*ramp((half-dt)/.048))
    return (charge,0.,0.)

def shade_stroke(t,when,up):
    return (ramp((t-when+.214)/.317) if up else 1-ramp((t-when+.177)/.270))**.66

def drone(notes,t,j):
    # Keep a small embouchure on A. Roll the middle finger *before*
    # opening the jaw on the ascent. Gather air a little earlier on
    # the return as the pad rolls back onto the last sector of the rim.
    when,key = notes[neighbour(notes,t,j)]
    up=key==58
    time=(t-when) if up else (when-t)
    shift=ramp((time-.058+.082)/.17)
    finger=shade_stroke(t,when,up)
    return 1-.168*(1-shift),1+(.514/.448-1)*(shift-finger)

def curl_g(notes,j):
    # An upper neighbour in the F sharp turn stays on that fingering.
    # Two successive bites of the lower lip, the second more pronounced.
    return (0<j<len(notes)-1 and notes[j][1]==67 and
            notes[j-1][1]==notes[j+1][1]==66 and notes[j+1][0]-notes[j][0]<.23)

def fingering(notes,j):
    return CHART[66 if curl_g(notes,j) else notes[j][1]][0]

def transition(notes, t, j, crown=None):
    """Open from the foot, shading the first speaking hole through the turn."""
    key = notes[j][1]
    mask = fingering(notes,j)
    # Changes in the hand and the embouchure need not be simultaneous.
    idx=neighbour(notes,t,j)
    if idx >= len(notes) or abs(notes[idx][0] - t) > .218:
        if key==60:return mask,5,C_SHADE
        return mask, 6 if key == 58 else -1, HALF_HOLE
    when, dest = notes[idx]
    src = notes[idx - 1][1]
    before, after = fingering(notes,idx-1),fingering(notes,idx)
    if crown and dest==69:
        return after,0,ramp((t-when+.036)/crown[2])
    if crown and src==69:
        # Prepare D under the open thumb. Move the middle finger early
        # enough for its pad to seat as the thumb seals. Otherwise the
        # still open middle hole briefly speaks an unintended F sharp.
        dt=t-when
        mask=before
        for h,lead in ((6,.035),(5,.017),(4,.009),(2,0.)):
            if dt+.056+lead>=0:
                mask=(mask&~(1<<h)) | (after&(1<<h))
        return mask,0,ramp(.5-(dt+.067)/.142)
    if src==57 and dest==59 and idx+1<len(notes) and notes[idx+1][1]==60:
        # Roll through B on the way to C. The index still seals its hole.
        return after,6,ramp((t-when+.090)/.117)
    if {src,dest}=={59,60}:
        u=ramp((t-when+.067)/.087)
        return 992,5,C_SHADE*(u if dest==60 else 1-u)
    if src==60 and dest==62:
        # Seat the three lower fingers while the right index still
        # shades C. Uncover it before lifting the left little finger.
        dt=t-when
        mask=before
        for h,lead in ((8,.076),(7,.054),(6,.024)):
            if dt>=-lead:
                mask &= ~(1<<h)
        if dt<-.018:
            return mask,5,C_SHADE
        return after,4,ramp((dt+.042)/.14)
    if before == after:
        return mask, -1, 0.
    if 58 in (src,dest):
        # Roll the middle finger off one edge, keep ring and little raised.
        return 960, 6, HALF_HOLE * shade_stroke(t,when,dest == 58)
    if src==57 and dest==67:
        # Brush the middle pad up just before the index leaves the rim.
        # Seat it again as the lower fingers settle back onto the tube.
        dt=t-when
        mask=before if dt<.005 else after
        if dt>=-.011:mask|=1<<1
        if -.019<=dt<.020:return mask|(1<<2),2,.88
        return mask,-1,0.
    if src==64 and dest==59:
        # Uncurl the lower hand under E. Start rolling the little
        # finger down first, then let the ring finger land ahead of it.
        dt=t-when
        mask=before
        for h in range(6,9):
            if dt>=-.067+.009*(h-6):
                mask|=1<<h
        if dt>=-.035:
            mask&=~(1<<3)
        return mask,4,1-ramp((dt+.068)/.079)
    if src==52 and dest in (57,59):
        # Roll the leading pad off the rim. Into B, uncurl the ring
        # finger almost together with it. The thumb lever opens last.
        first,lead,span,stagger=((7,.075,.152,(.038,.076)) if dest==57 else
                                 (6,.061,.133,(.004,.028,.070)))
        stroke=t-when+lead
        mask=1<<first
        for h,delay in enumerate(stagger,first+1):
            if stroke>=delay:mask|=1<<h
        return mask,first,ramp(stroke/span)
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
    def pose(k):
        n=notes[k][1]
        if curl_g(notes,k):
            return (.343 if k>1 else .275,171,.475,.033)
        return (*CHART[n][1:], *AIR[n])
    idx = neighbour(notes,t,j)
    if idx >= len(notes):
        return pose(j)
    when, b = notes[idx]
    a = notes[idx-1][1]
    if 58 in (a,b):
        u=shade_stroke(t,when,b==58)
        if b!=58:u=1-u
    elif {a,b} == {66,67}:
        lead, span = (.041,.078) if curl_g(notes,idx-1) or curl_g(notes,idx) else (.056,.100)
        u = ramp((t - when + lead) / span)
    elif b == 69:
        u = ramp((t - when + .066) / .090)
    else:
        u = ramp((t - when + .049) / .094)
    return tuple(x+(y-x)*u for x,y in zip(pose(idx-1),pose(idx)))


def loading(s):
    return (1+1.915*s)/(1-.30*s)

def minor_turn(line,j,t,support,opening,pressure):
    # The C vent stays partly covered. Take a smaller B, then let the
    # lower lip out as the index rolls. On the 110 ms turn there is
    # time for one roll in each direction, with no new tongue stroke.
    notes=line['notes']
    dt=t-notes[-2][0]
    weight=ramp((t-notes[1][0]+.074)/.13)*ramp(-dt/.187)
    # Allow the D to bloom under the two lip turns.
    gather=ramp((dt+.115)/.147)*ramp((.45-dt)/.32)
    if not (weight or gather):
        return support,opening,pressure
    idx=neighbour(notes,t,j)
    when,dest=notes[idx]
    c=float(notes[j][1]==60)
    # Successive turns can overlap. Use both withdrawals at the crossing
    # so pressure does not jump as the nearest note changes.
    ease=max((ramp((.09-abs(t-change-.026))/.076)
              for (_,a),(change,b) in zip(notes,notes[1:]) if {a,b}=={59,60}),default=0.)
    if {dest,notes[idx-1][1]}=={59,60}:
        u=ramp((t-when+.048)/.096)
        c=u if dest==60 else 1-u
    roll=max(0,support-.017*c*weight)
    change=loading(support)/loading(roll)
    opening*=change**.55
    scale=min(1+(.154*c-.123*(1-c))*weight,298/opening)
    opening*=scale
    pressure*=scale*(1-.077*ease)/change**.45
    gap,push,lean=(.22,.028,.021) if line['title']=='Farewell' else (.13,-.044,-.021)
    support=max(0,roll-lean*gather)
    change=loading(roll)/loading(support)
    opening*=change**.72*(1-gap*gather)
    pressure*=(1-gap*gather)*(1+push*gather)/change**.28
    return support,opening,pressure

def lift(line,j,t,level,phase,support,opening,pressure):
    notes=line['notes']
    call=CALLS.get(line['title'])
    unroll=push=0.
    if call:
        # Gather on A, before any finger opens. Keep that smaller breath
        # through the passing F sharp. Relax once the G has taken over.
        high=1 if notes[1][1]==67 else 2
        age=t-notes[high][0]
        left=(notes[high+1][0] if high+1<len(notes) else line['end'])-t
        gather,relax,jaw,air,lean=call
        close=ramp((t-notes[1][0]+.158)/.17)*ramp((.415-age)/.33)
        swell=ramp((age-.05)/.43)*ramp(left/1.4)*(1-ramp((level-.36)/.5))
        scale=1-gather*close+relax*swell
        # The breath follows the jaw. Vary the depth across the phrase,
        # leaving the attack and the release free of the periodic motion.
        strength=ramp((age-.05)/.94)*ramp(left/.91)*(.44+.63*level)
        strength*=.48+.32*math.sin(3.21*t)+.14*math.cos(.9*t)
        pulse=strength*(math.sin(phase)-.2*math.sin(2*phase+.9))
        opening*=scale*(1+jaw*pulse)
        pressure*=scale*(1+air*strength*(math.sin(phase-.47)-.14*math.sin(2*phase+.6)))
        roll=support+.016*close+lean*pulse
        follow=.8
        if high==1:
            # Let the lip out as the middle finger returns. Sustain
            # the jet into the shorter column during this exchange.
            motion=ramp(1-abs(age-RISES[line['title']][3]-.012)/.14)
            unroll,push=.031*motion,.092*motion
        # Vary the speed of the lip roll independently of the jaw. Give
        # the first call a single accent at the break in the crescendo.
        hold=ramp((age-.126)/.84)*ramp((left-.132)/.64)
        power=.8+.02*hold
        if hold:
            accent=0.
            if line['title']=='High cry':
                bias,travel,drive,aperture=-.027,.046,.014,.021
                accent=ramp(1-abs(t-line['effort'][4][0]+.13)/.207)
            elif high==2:
                bias,travel,drive,aperture=-.014,.038,.048,.008
            else:
                bias,travel,drive,aperture=-.008,.056,.024,.062
            phi=phase-.95*math.sin(1.9*age)-.36*math.sin(4.2*age+.4)
            depth=hold*(.16+.71*math.sin(age*1.33-.67)**2)*(.54+.51*level)
            curl=depth*(math.sin(phi)+.19*math.sin(2*phi-.28))
            unroll-=bias*hold+travel*curl+.086*accent
            push+=drive*depth*math.sin(phi-.63)+.025*accent
            opening*=1+aperture*curl
    else:
        # The low E needs a fuller breath. Make space before the lift,
        # then take a smaller opening into B, where the lip rolls in.
        power=.74
        idx=j+1 if notes[j][1]==52 else j
        if not 0<idx<len(notes) or notes[idx-1][1]!=52 or notes[idx][1] not in (57,59):
            return support,opening,pressure
        dt=t-notes[idx][0]
        lead=.13 if idx==1 else 0.
        before=ramp((t-notes[idx-1][0]+lead)/.46)*ramp((.075-dt)/.24)
        after=ramp((dt+.09)/.16)*ramp((1.22-dt)/.89)
        if idx+1<len(notes):
            after*=ramp((notes[idx+1][0]-t)/.20)
        a=notes[idx][1]==57
        scale=(1+(.32 if a else .185)*before)*(1-(.038 if a else .123)*after)
        opening*=scale
        pressure*=scale*(1+(.053 if a else -.036)*ramp((dt+.28)/.22)*ramp((.27-dt)/.31))
        roll=support+(.029*before if a else -.014*before-.033*after)
        follow=.92
        if not a:
            motion=ramp(1-abs(dt+.026)/.209)
            unroll,push=.046*motion,.04*motion
    roll=max(0,roll)
    change=loading(support)/loading(roll)
    opening*=change**follow
    pressure*=change**(follow-1)
    if unroll or push:
        relaxed=max(0,roll-unroll)
        change=loading(roll)/loading(relaxed)
        opening*=change**power
        pressure*=(1+push)*change**(power-1)
        roll=relaxed
    return roll,opening,pressure

def taper(note,left,span,last):
    # Start to gather the lips while air still flows. Unlike the
    # articulations within a slur, this takes much of the final note.
    # The upper register lets go more readily and needs less withdrawal.
    air,lip,time={
        54:(.192,.101,1.85),57:(.34,.215,2.12),
        61:(.295,.219,1.92),62:(.30,.204,2.12),
        64:(.195,.137,1.76),67:(.276,.205,1.71)
    }.get(note,(.256,.186,1.91))
    u=ramp(1-left/min(time*span,.66*last))
    return 1-air*u,1-lip*u

def play(score, seconds):
    # 2 ms commands. The wind owner limits finger speed, breath and lip travel.
    which = 0
    old_load,old_gap=0.,300.
    for i in range(seconds*500):
        t = i/500
        if which+1<len(score) and t>=score[which]['end']:
            old_load,old_gap=support,opening
            which += 1
        line = score[which]
        notes = line['notes']
        start, end = notes[0][0], line['end']
        j = sum(t>=when for when,_ in notes[1:])
        onset,note = notes[j]
        age, left = max(0,t-onset), end-t
        level = effort_at(t,line['effort'])
        load, gap, floor, reach = lips(notes,t,j)
        rise=RISES.get(line['title'])
        delay=rise[3] if rise and abs(t-notes[1][0])<.14 else 0
        crown=CROWNS.get(line['title'])
        mask, finger, shade = transition(notes,t-delay,j,crown)
        if finger==5 and (note==60 or (j+1<len(notes) and notes[j+1][1]==60)):
            shade*=1+.019*shade/C_SHADE
            if note==60:
                shade*=1+.101*ramp((level-.5)/.48)*ramp((age-.18)/.2)
                if j+1<len(notes) and notes[j+1][1]==62:
                    shade+=(1-shade)*ramp((t-notes[j+1][0]+.055)/.037)

        # The jaw gathers speed and excursion under the long arch. Keep
        # phase across slurs but let short turns pass under the fingers.
        phase = math.tau*line['rate']*(t-start)+.74*math.sin(3*t)+.45*math.sin(5.3*t)
        dwell = min(age, left, notes[j+1][0]-t if j+1<len(notes) else left)
        swell = .67+.22*math.sin(t*1.64)+.11*math.sin(t*2.8)
        length=left+age if j+1==len(notes) else notes[j+1][0]-onset
        spread = min(1.96,max(.72,.29*length))
        swing = line['jaw']*swell*ramp((dwell-.09)/spread)*(.30+.74*level)
        jaw = swing*(math.sin(phase)+.14*math.sin(2*phase+.34))
        scoop = (1-ramp(age/.35)) if not j else 0
        # Fingerings share some notes. Lip roll and a squeeze on the
        # lower blade carry the vibrato. The diaphragm moves more slowly.
        travel, pinch = {
            67:(.098,.081), 66:(.071,.061), 64:(.088,.076),
            62:(.071,.062), 59:(.076,.062), 61:(.060,.064),
        }.get(note,(.048,.049))
        base = max(0,load + .025*(level-.45) - min(load,.032)*scoop)
        support = max(0,base + travel*jaw)
        tonic = gap*(.715+.625*level+.014*scoop)
        opening = tonic*(1-pinch*jaw)
        ratio = floor+reach*level+.005*jaw

        # The lower lip rolls along the reed as it squeezes. Shortening
        # the free span while narrowing the gap keeps the closure pressure
        # steadier than commanding the same gap at each lip position.
        if note in (57,59,61,62,64,66,67,69):
            follow=ramp(dwell/.13)
            excursion=.67*travel*jaw
            if note==57 and end-start<40:
                excursion=1.42*travel*jaw+.046*(2*level-1)+.017*math.sin(3.38*t+.7*math.sin(.59*t))
            if note==67 and length>1.:
                excursion+=-.029*ramp((age+.1)/.3)*ramp((1.43-age)/1.18)+.019*(2*level-1)
            roll=max(0,base+excursion)
            opening+=follow*(tonic*loading(base)/loading(roll)-opening)
            support+=follow*(roll-support)
        if rise:
            low,span,push,_=rise
            time=t-notes[1][0]
            roll=support+(low-support)*ramp((time+.068)/.082)*ramp((span-time)/span)
            ratio*=1+push*ramp((time+.11)/.132)*ramp((span+.42-time)/.45)
            opening*=(loading(support)/loading(roll))**.48
            ratio*=(loading(roll)/loading(support))**.52
            support=roll

        # Let the column relax before large lower slurs. Keep pressure up
        # on the short upper turns so the oscillation follows the new vent.
        for k in range(max(0,j-1),min(len(notes)-1,j+1)):
            _,src = notes[k]
            change,dest = notes[k+1]
            if abs(dest-src)>=2 and 69!=dest and (src,dest)!=(52,57):
                drop = .036 if src<=62 else .028
                ratio *= 1-drop*ramp((.138-abs(t-change+.044))/.138)

        # Start the breath under light tongue contact. Measured from the
        # preceding release if there is little time between phrases.
        rest = score[which-1]['end'] if which else 0
        low = notes[0][1]<=55
        lead = min((.224 if low else .134)+line['attack']*.43, start-rest)
        elapsed = t-start+lead
        attack = ramp((start+.21-t)/.16)
        ratio += max(0,(.57 if low else .553)-ratio)*attack
        # Take the pickup on a smaller breath and open the jaw as the
        # tongue leaves the reed. Allow for the time it takes the lips to
        # release their grip. Do this before travelling from the old pose.
        restraint = (.14 if low else .085)*attack
        opening *= 1-restraint
        ratio *= (1-restraint)*(1-.03*attack)
        pressure = tonic*15*loading(base)*ratio
        for peak,amount in TURNS.get(line['title'],()):
            curl=amount*ramp(1-abs(t-peak+.029)/.097)
            if curl:
                change=loading(support)/loading(support+curl)
                opening*=change**.72
                pressure/=change**.28
                support+=curl
        if crown:
            bend,relax,_=crown
            time=t-notes[-2][0]
            fade=notes[-1][0]-t
            soften=1-relax*ramp((time+.12)/.16)*ramp((fade+.012)/.23)
            roll=max(0,support-bend*ramp((time+.078)/.098)*ramp((.28-time)/.21))
            change=loading(support)/loading(roll)
            opening*=soften*change**.6
            pressure*=soften/change**.4
            pressure*=1-.027*ramp((.15-abs(fade-.051))/.103)
            # Follow the thumb back down without re-tonguing. Let the
            # lower lip out and lean into the breath as the pads seat.
            turn=ramp(1-abs(fade-.036)/.173)
            support=max(0,roll-.043*turn)
            change=loading(roll)/loading(support)
            pressure*=(1+.076*turn)*change**(-.26)
            opening*=(1+.031*turn)*change**.74
        # Shape the first call and the four long high Gs with the lips.
        # Start small, open at the crest, then gather. On G let the
        # fingers complete the ascent before relaxing the lower lip.
        if line['title'] in ('First light','High cry','Late lift','Third ascent','The return'):
            phrase=ramp((t-start+.05)/.37)*ramp(left/(.92*line['release']))
            if line['title']=='First light':
                quiet,louder,air,lean,swing=.28,.03,.046,.041,.026
                phrase*=.68+.32*ramp((t-1.96)/.47)
            else:
                quiet,louder,air,lean,swing=.24,0.,.081,.011,.043
                phrase*=ramp((t-notes[-1][0]+.01)/.53)
            scale=1+phrase*((louder+quiet)*ramp((level-.34)/.63)-quiet)
            ease=lean*(1-ramp((level-.6)/.4))
            roll=max(0,support-phrase*(ease+swing*math.sin(phase)*level))
            change=loading(support)/loading(roll)
            opening*=scale*change**.83
            pressure*=scale*change**(-.17)*(1+air*phrase*(.93-level))
            support=roll
        support,opening,pressure=lift(line,j,t,level,phase,support,opening,pressure)
        if line['title']=='The catch':
            # This E is only a pickup. Let it speak under a fuller
            # breath, then gather both air and gap together. Move
            # into the firmer lip position while the pads land.
            dt=t-notes[1][0]
            lead_in=ramp((t-start+.44)/.20)*ramp((-.005-dt)/.172)
            gather=ramp(1-abs(dt+.015)/.152)
            roll=max(0,support-.034*lead_in)
            change=loading(support)/loading(roll)
            opening*=change**.8*(1+.21*lead_in)*(1-.145*gather)
            pressure*=change**(-.2)*(1+.20*lead_in)*(1-.148*gather)
            support=roll
        if note==57 and line['title'] in ('First light','Remain'):
            # The two long As frame the piece. Pulse the lower lip a
            # little ahead of the breath, easing off between the swells.
            # Rest the ring finger near the rim during the swell, then
            # lift it clear again. On the return ease off much earlier.
            first=line['title']=='First light'
            lean,drive,width=(.061,.042,.036) if first else (.041,.046,.042)
            u=ramp((age-.09)/1.24)*ramp((left-.5)/1.84)
            phi=phase+.82*math.sin(age*1.45-.32)+.27*math.sin(age*3.6+.3)
            strength=u*(.55+.36*math.sin(age*1.51-.71)+.09*math.cos(age*2.03))*(.3+.94*level)
            pulse=strength*(math.sin(phi)+.17*math.sin(2*phi-.28))
            breath=u*(.46+.42*level if first else .64*ramp(left/6.))
            drift=ramp((age-.245)/1.38)*ramp((left-.26)/1.56)
            sway=math.sin(1.46*age+.44*math.cos(1.2*age))
            if drift:
                finger=7
                shade=1-drift*((.47 if first else .39)-.042*sway-.013*pulse)
            roll=max(0,support-.039*breath+.033*drift*sway+lean*pulse)
            change=loading(support)/loading(roll)
            room=.06 if first else -.021
            opening*=change**.74*(1+width*pulse)*(1+.022*breath+drift*(room-.027*sway))
            pressure*=change**(-.26)*(1+drive*strength*math.sin(phi-.48))*(1+.229*breath+drift*(.02+.01*sway))
            support=roll
        if line['title'] in ('Minor inflection','Farewell'):
            support,opening,pressure=minor_turn(line,j,t,support,opening,pressure)
        if line['title']=='The long breath':
            air,shift=drone(notes,t,j)
            opening*=air
            pressure*=air*shift
        # On a long note bring the nearest raised pad back towards the
        # rim. For low F sharp it is the thumb on the extension lever.
        # Keep the pad clear during the slurs on either side. The player
        # asks for a fraction of finger travel, never a vent area or pitch.
        remaining=notes[j+1][0]-t if j+1<len(notes) else left
        # The two lip turns on C sharp need the index close to the rim.
        # Give it time to lift just before the next pad starts up for D.
        rising=note==61 and j+1<len(notes) and notes[j+1][1]==62
        clear,lift_time=(.04,.10) if rising else (.22,.44)
        if length>1.4 and note in (54,59,61,62,64,67) and age>.22 and remaining>clear:
            u=ramp((age-.22)/.39)*ramp((remaining-clear)/lift_time)
            phi=math.tau*line['rate']*age+.65*math.cos(2.1*t)
            pulse=(.63+.28*math.cos(3.7*t)-.09*math.sin(1.48*t))*math.sin(phi)
            if note==54:
                height,sway,relax,turn,air,lag,width=.415,.021,.05,.027,.04,.015,-.013
            elif note==62:
                height,sway,relax,turn,air,lag,width=.53,.033,.038,.03,.026,-.01,.031
            elif note==64:
                # Relax onto the longer E. Open the jaw at the crest and
                # let the ring pad follow the lip pulses at a distance.
                height,sway,relax,turn,air,lag,width=.61,.037,.04,.076,.19,-.019,.18
                u*=ramp((age-.24)/.84)*ramp((remaining-.30)/1.27)
            elif note==67:
                # The left index stays higher for the G. Delay this
                # motion so it does not fight the lift through F sharp.
                phi=1.81*age+.64*math.sin(1.37*t)
                pulse=math.sin(phi)
                height,sway,relax,turn,air,lag,width=.66,.045,-.01,.024,.063,.012,.115
                u*=ramp((age-.36)/.64)*ramp((remaining-.32)/.74)
            else:
                height,sway,relax,turn,air,lag,width=.443,.038,.057,.030,.029,-.006,.027
            roll=max(0,support+u*(turn*pulse-relax))
            change=loading(support)/loading(roll)
            opening*=change**.79*(1+u*width)
            pressure*=change**(-.21)*(1+u*(air+lag*pulse))
            support=roll
            # transition can already designate D's leading pad at zero
            # lift. Keep that one sealed while shading the current hole.
            if rising:
                mask=fingering(notes,j)
            finger=(mask&-mask).bit_length()-1
            shade=1+u*(height+sway*math.sin(phi-.43)-1)
        if note in (52,55) and length>2.:
            # Keep the low notes alive as the line recedes. Ease the
            # lower lip on G, then gather it for A before lifting a pad.
            u=ramp((t-onset+(.035 if j==0 else 0))/.22)*ramp((remaining-.082)/.17)
            pulse=(.60+.40*math.cos(4.22*t))*math.sin(phase-.27)
            if note==52:
                width,drive,lean,turn=.13,.23,.01,.055
            else:
                width,drive,lean,turn=.06,.164,-.016,.036
            extra=.063*ramp((1.36-remaining)/.92) if j+1==len(notes) else 0.
            roll=max(0,support+u*(lean+turn*pulse))
            change=loading(support)/loading(roll)
            opening*=change**.79*(1+u*width)
            pressure*=change**(-.21)*(1+u*(drive+extra))
            support=roll
        last=end-notes[-1][0]
        ease,gather=taper(note,left,line['release'],last)
        opening*=gather
        pressure *= ease*ramp(elapsed/(.58*lead))*ramp(left/(.53*line['release']))
        if t-rest < .15:
            # Interpolate from the actual last command, including the
            # smaller jaw opening on both sides of the long drone.
            u=ramp((t-rest)/min(.15,(start-rest)*.48))
            opening=old_gap+u*(opening-old_gap)
            support=old_load+u*(support-old_load)
        tongue = (.095 if low else .062)*ramp(elapsed/.03)*ramp((.61*lead+.009-elapsed)/.049)
        if line['title']=='The catch':
            tongue*=1.16
        # The cheeks round on the pickup, well before a nasal refill.
        # Release the brace gradually, leaving the pressure to do the work.
        charge=(.69 if line['title']=='The long breath' else .76)
        charge*=ramp((elapsed-.07)/.67)*ramp(left/.56)
        inflate,seal,nose=circular(t,charge)
        yield (f'96 {mask} {pressure:.5f} {opening:.5f} {tongue:.6f} {support:.7f} '
               f'{finger} {shade:.7f} {inflate:.7f} {seal:.7f} {nose:.7f}\n')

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
    # room() in examples/duduk.rs writes pairs in increasing x, from
    # the reed toward the open end. The direct centre pair comes last.
    for pos,name in enumerate(['reed','centre','foot','direct']):
        target=out/(name+'.flac')
        subprocess.run(['ffmpeg','-v','error','-n','-f','s16le','-ar','48000','-ac','2',
            '-i','pipe:0','-threads','1','-compression_level','9',str(target)],
            input=audio[2*pos:2*pos+2].T.tobytes(),check=True)
        assets[name]=digest(target.read_bytes())
    return assets

def finger_contacts(hand,score):
    # Start of contact on any rim sector (or the thumb lever), at the
    # 500 Hz observation cadence. Keep the change across page boundaries.
    # Skip initial settling and silent preparations between breaths.
    during=np.zeros(len(hand),dtype=bool)
    for line in score:
        during[round(500*line['notes'][0][0]):round(500*line['end'])]=True
    touching=hand[:,2:80:8]>0
    landing=touching[1:] & ~touching[:-1] & during[1:,None]
    return [((np.flatnonzero(x)+1)*(RATE//500)).tolist() for x in landing.T]

def publish(raw):
    from scipy.signal import firwin, upfirdn
    seconds,extra=divmod((raw/'flow.f32').stat().st_size,44*RATE)
    if extra or seconds!=424:
        raise ValueError("Expected 424 s of complete vent frames")
    out=raw/'public'
    out.mkdir()
    pages=[]
    contact=[]
    release=[]
    previous=False
    vocal = (raw/'vocal.tsv').read_text().split()
    if len(vocal) != 43:
        raise ValueError("Expected glottis and forty upper airway stations")
    oral = np.memmap(raw/'oral.f32','<f4','r',shape=(seconds*1000,41))
    hand = np.memmap(raw/'player.f32','<f4','r').reshape(seconds*500,128)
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
            if not np.isfinite(scale).all() or not np.isfinite(row).all():
                raise ValueError(f'Invalid field in page {i}')
            q=np.rint(tip/scale).astype('<i2')
            active=tip[:,4]>0
            q[active,4]=np.maximum(1,q[active,4])
            start=2*i*RATE
            # Keep the first actual edge per page in each direction.
            # The viewer scans the resident page for a closer transition.
            edges=np.diff(active.astype(np.int8),prepend=int(previous))
            for direction,markers in ((1,contact),(-1,release)):
                change=edges==direction
                if change.any(): markers.append(int(start+change.argmax()))
            previous=active[-1]
            a=max(0,start-481)
            src=flow[a:start+2*RATE+480]
            if i==0: src=np.pad(src,((481,0),(0,0)))
            derivative=np.diff(src,axis=0)*(RATE*1.204/(4*math.pi))
            radiation=upfirdn(filt,derivative,down=48,axis=0)[20:2020]
            if radiation.shape!=(2000,11) or not np.isfinite(radiation).all():
                raise ValueError('Invalid receiver field')
            tract=oral[2000*i:2000*i+2000]
            full=np.maximum(abs(tract).max(axis=0),1e-9)/32767
            if not np.isfinite(full).all():
                raise ValueError("Nonfinite vocal tract pressure")
            touch=hand[1000*i:1000*i+1000]
            calib=np.maximum(abs(touch).max(axis=0),1e-9)/32767
            if not np.isfinite(calib).all():
                raise ValueError('Invalid player data')
            data=(scale.tobytes()+row.tobytes()+q.tobytes()+radiation.tobytes()
                  +full.tobytes()+np.rint(tract/full).astype('<i2').tobytes()
                  +calib.tobytes()+np.rint(touch/calib).astype('<i2').tobytes())
            pages.append(digest(data))
            (out/f'{i}.bin').write_bytes(data)
        if fields.read(1) or probes.read(1):
            raise ValueError('Extra bore or blade frames')
    score=list(read())
    manifest=dict(instrument=(raw/'instrument.txt').read_text().strip(),
        seconds=seconds,score=score,chart=LIVE_CHART,fingerContacts=finger_contacts(hand,score),
        vocal=list(map(float,vocal)), refills=FILL,
        grip=np.loadtxt(raw/'grip.tsv').tolist(),edge=75,shade=HALF_HOLE,shadeC=C_SHADE,
        geometry=np.loadtxt(raw/'shape.tsv').tolist(),pages=pages,contacts=contact,releases=release,
        playerWidth=hand.shape[1],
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
