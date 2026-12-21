"""Offline player and one-way listeners for the duduk. No audio input."""
from pathlib import Path
import sys, math, subprocess, json, hashlib
import numpy as np

RATE = 48000
SOURCES = 12  # Ten side holes, the foot and the player's nasal intake.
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
# Peak inspiratory effort, rise and relaxation in seconds. Carry less
# air on the short returns. The posterior seal still gates the intake.
INTAKES = ((.744,.170,.211),(.905,.095,.160),(.792,.128,.210),(.715,.210,.156),
           (.813,.141,.179),(.884,.113,.168),(.696,.173,.159),(.735,.174,.202))
HALF_HOLE = .301
C_SHADE = .307
# The recital uses thirteen notes. Complete the live E3–A4 compass with
# forked fingerings and partial lifts, rehearsed on the low E player.
# Store pad mask, lip roll, jaw opening (µm), travel of the first open
# pad and fraction of closing pressure, all at medium velocity. The
# player leaves room for opening the jaw on a harder stroke.
LIVE_CHART = {
    52:(  0,.166,177,1.,.47), 54:(512,.169,181,1.,.47),
    55:(768,.182,177,1.,.47), 57:(896,.178,181,1.,.47),
    59:(960,.430,168,1.,.47), 61:(992,.357,173,1.,.47),
    62:(560,.236,181,1.,.47), 64:(536,.129,169,1.,.47),
    66:(580,.204,172,1.,.47), 67:(514,.226,170,1.,.47),
    68:(769,.153,171,1.,.47), 69:(581,.261,170,1.,.47),
}
LIVE_CHART.update({
    # F uses the spring key. Give the two smallest lifts a little
    # more air, and reserve an extra fraction of the key travel.
    53:(512,.038,195,.278,.51), 56:(896,.038,195,.306,.51),
    58:(960,.038,188,.333,.47), 60:(992,.038,188,.339,.47),
    63:(520,.038,188,.385,.47), 65:(580,.048,188,.415,.47),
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
# Settled hand height, extra breath, lip offset and excursion, seconds
# to the lip accent. The return is quieter and the accent comes later.
CRESTS = {
    'High cry':     (.50, .011, -.018, .107, 2.79),
    'Late lift':    (.53, .026, -.013, .090, 3.91),
    'Third ascent': (.51, .020, -.016, .112, 2.71),
    'The return':   (.55, .010, -.001, .067, 5.28),
    'One breath':   (.54, .025, -.008, .108, 2.70),
}
# The left thumb takes F sharp to A. On the way back the ring or middle
# finger briefly unloads and returns to D, without a new tongue stroke.
# Roll, relaxation, thumb lift time, finger and (start, end, travel) of
# each flick relative to D. The return only brushes the rim.
CROWNS = {
    'Crown':           (.058,.189,.074,3, ((.015,.078,.74),(.129,.201,.65))),
    'Short crown':     (.045,.136,.061,2, ((.084,.157,.66),)),
    'Fleeting summit': (.051,.154,.063,2, ((.026,.092,.68),(.136,.211,.64))),
    'Open sky':        (.060,.182,.080,2, ((.057,.125,.37),)),
    'One breath':      (.036,.145,.070,3, ((.016,.080,.65),(.138,.216,.82))),
}
# B–A–B to the extension key. Middle finger roll time, extra lung effort,
# resting jaw, thumb excursion, fraction of closing pressure, lip roll.
ANSWERS = {
    'First turn':     (.115,.009,243,.54,.555,-.016),
    'Falling answer': (.081,.018,237,.61,.541, .011),
    'A longer turn':  (.096,.014,245,.51,.566, .019),
}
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
    for fill,duration,(effort,rise,fade) in zip(FILL,HOLD,INTAKES,strict=True):
        dt=t-fill
        if -1.<dt<1.4:
            half=duration*.5
            fill_more=ramp((dt+.93)/.56)*ramp((1.36-dt)/1.20)
            return (charge+(1-charge)*fill_more,
                    ramp((dt+half+.065)/.065)*ramp((half+.12-dt)/.12),
                    effort*ramp((dt+half)/rise)*ramp((half-dt)/fade))
    return (charge,0.,0.)

def shade_stroke(t,when,up):
    return (ramp((t-when+.214)/.317) if up else 1-ramp((t-when+.177)/.270))**.66

def drone(line,t,j,level,lip,gap,pressure,shade):
    # Let the jaw open under the shaded vent. As the pad rolls back
    # gather the breath before the last part of the rim seals.
    notes=line['notes']
    when,key = notes[neighbour(notes,t,j)]
    up=key==58
    age=t-notes[0][0]
    dt=t-when
    c=shade_stroke(t,when,up)
    shift=ramp((dt+.15)/.22) if up else ramp((.10-dt)/.192)
    attack=ramp(1-abs(dt-.04)/.164) if up else 0.
    down=0. if up else ramp(1-abs(dt+.039)/.168)
    u=ramp((age-.165)/.72)*ramp((line['end']-t-.45)/2.24)
    phi=math.tau*line['rate']*age+.7*math.cos(2.14*t)
    beat=(.47+.47*math.sin(1.4*age)**2)*math.sin(phi)*(.34+.67*level)
    roll=max(0,.041+.034*level-.048*c+.038*beat)
    jaw=189+54*level+50*c
    base=.046-.039*c
    ratio=loading(base)/loading(roll)
    air=.488+.091*level+.108*c+.008*beat
    air*=1+.045*(shift-c)+.083*attack-.089*down
    opening=min(300,jaw*ratio**.81*(1+.04*attack-.03*down))
    drive=15*jaw*loading(base)*air*ratio**(-.19)
    shade*=1+u*((.318+.006*beat)/HALF_HOLE-1)
    return lip+u*(roll-lip),gap+u*(opening-gap),pressure+u*(drive-pressure),shade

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
        for h,lead in ((6,.117),(5,.109),(4,.101),(2,.087)):
            if dt+lead>=0:
                mask=(mask&~(1<<h)) | (after&(1<<h))
        # Roll the thumb across its rim. Once it has settled, rock the
        # next pad, leaving the other fingers in the D position. Finish
        # before shading the open little-finger hole on the long note.
        _,_,_,finger,strokes=crown
        if dt<strokes[0][0]:
            # Let the ring finger yield as the thumb comes down.
            # The partial vent bridges the two columns. Land before
            # the first turn, even when this pad has to lift again.
            if -.056<=dt<-.024:mask|=1<<3
            return mask,0,ramp(.5-(dt+.054)/.144)
        travel=max(height*ramp((dt-start)/.033)*ramp((end-dt)/.030)
                   for start,end,height in strokes)
        return after|(1<<finger),finger,travel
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
        # A quick return of that fingertip as D begins, then clear
        # the rim again. Both turns in the coda have this inflection.
        lift=ramp((dt+.018)/.061)
        touch=ramp((dt-.044)/.112)*ramp((.215-dt)/.059)
        return after,4,lift*(1-.97*touch)
    if before == after:
        return mask, -1, 0.
    if 58 in (src,dest):
        # Roll the middle finger off one edge, keep ring and little raised.
        return 960, 6, HALF_HOLE * shade_stroke(t,when,dest == 58)
    if src==57 and dest==67:
        # On direct leaps keep the middle finger seated. Even a brief
        # brush can expose F sharp before the index clears its rim.
        # The final ascent continues into the fast thumb turn.
        dt=t-when
        if dt<-.085:return before,-1,0.
        return before|2,1,ramp((dt+.044)/(.083 if crown else .092))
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
        # Into B let the middle finger clear the rim before the ring
        # finger follows. Lifting both together lets A speak first.
        # Crossing the edge too slowly all but stops the low column.
        # For A the thumb starts releasing its sprung key just
        # before the little finger leaves the rim.
        first,lead,span,stagger=((7,.036,.084,(.043,.031)) if dest==57 else
                                 (6,.058,.070,(.031,.047,.075)))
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

def first_light(line,t,level):
    """A single breath, from the low E through the opening A."""
    age=t-line['notes'][0][0]
    dt=t-line['notes'][1][0]
    left=line['end']-t
    # Meet the rising pressure with a slow roll. Leave the tongue off
    # through the lift and coast into A as the jaw draws back in.
    rise=ramp(age/.85)
    across=ramp((dt+.04)/.155)
    grip=(.082+.116*rise)*(1-across)+.017*across
    gap=(143+130*rise)*(1-across)+193*across
    air=(.460+.145*rise)*(1-across)+.495*across-.064*ramp(1-abs(dt)/.116)
    pressure=gap*15*loading(grip)*air*ramp((age+.15)/.09)

    # The lower lip starts the vibrato. The finger hovers above the rim
    # and follows through a smaller arc. Allow the hand to lift off as
    # the player finishes the note and takes the next breath.
    u=ramp((dt-.19)/.87)
    crest=ramp((level-.78)/.22)
    phi=math.tau*line['rate']*dt+.66*math.sin(3*t)+.39*math.sin(5.3*t)+.77*math.sin(1.4*dt)
    depth=(.19+.57*level+.24*crest+.17*math.sin(2.07*t+.6*math.sin(1.62*t)))*ramp(left/.93)
    pulse=depth*(math.sin(phi)+.11*math.sin(2*phi-.2))
    base=.042+.032*level
    roll=max(0,base+.181*line['jaw']*pulse)
    load=loading(base)/loading(roll)
    jaw=195+66*level+18*crest+16*ramp((t-9.5)/1.65)+9*math.sin(t*2.54)
    effort=.489+.108*level+.015*crest+.007*depth*math.sin(phi+1.98)
    opening=min(300,jaw*load**.68*(1-.026*pulse))
    drive=jaw*loading(base)*15*effort*load**(-.32)
    lift=ramp((dt-.30)/1.37)*ramp(left/1.11)
    shade=1+lift*(-.58+.021*math.sin(2.41*t)+.044*depth*math.sin(phi+.3)
                  +.040*math.sin(phi+.85)*ramp((left-1.14)/1.39))
    # Settle the lips on the new column, let the middle of the arc
    # recede, then take one last push before releasing it.
    relax=ramp((dt-.16)/.97)*ramp((8.8-t)/1.68)
    peak=ramp((t-7.8)/1.46)*ramp((10.2-t)/.95)
    engage=ramp((dt+.060)/.131)
    grip+=u*(roll-grip)
    support=grip+.116*engage
    shift=loading(grip)/loading(support)
    opening=(gap+u*(opening-gap))*shift**.48
    pressure=(pressure+u*(drive-pressure))*shift**(-.52)*(1-.016*engage-.118*relax+.069*peak)
    return support,opening,pressure,shade if dt>.19 else None

def answer(line,t,mask,finger,shade,lip,gap,pressure):
    """Rock the middle finger and carry the exhale down to the long tube."""
    span,push,rest,held,effort,lean=ANSWERS[line['title']]
    a,b,low=(when for when,_ in line['notes'][1:])
    dt,age,left=t-a,t-low,line['end']-t
    if -.175<dt and age<.18:
        # Ring and little remain up on A. Seat them in sequence under
        # the middle finger on the way to F sharp, leaving the thumb on.
        finger=6
        if age<-.132:
            mask=960
            shade=1-ramp((dt+.71*span)/span)*ramp((b+.34*span-t)/(span+.012))
        else:
            mask=576|(128 if age<-.016 else 0)|(256 if age<.011 else 0)
            shade=1-ramp((age+.072)/.103)
    # Do not release the lip load in three isolated steps. The jaw
    # moves through the turn in one swing followed by a longer opening.
    u=ramp((dt+.64)/.54)*ramp((.95-age)/.59)
    if u:
        turn=ramp((dt+.105)/.178)*ramp((b+.064-t)/.143)
        fall=ramp((age+.12)/.167)
        roll=.293-.22*turn-.237*fall
        jaw=211+20*turn+28*fall
        swell=ramp((dt+.5)/.49)*ramp((-.06-age)/.19)
        drive=.52+push*(swell+.83*fall)+.019*ramp(1-abs(age+.04)/.175)
        lip+=u*(roll-lip)
        gap+=u*(jaw-gap)
        pressure+=u*(15*jaw*loading(roll)*drive-pressure)
    u=ramp((age-.07)/.43)*ramp((left-.16)/1.15)
    if u:
        swell=ramp((age-.21)/(line['end']-low-2))*ramp((left-.47)/.96)
        phi=math.tau*(line['rate']-.17)*age+.59*math.sin(1.6*t)
        pulse=(.58+.4*math.sin(3.7*age))*math.sin(phi-.371)
        roll=max(0,.042+.046*pulse+lean*swell)
        jaw=rest+46*swell
        air=effort+.054*swell+.014*pulse
        shift=loading(.042)/loading(roll)
        lip+=u*(roll-lip)
        gap+=u*(min(300,jaw*shift**.78)-gap)
        pressure+=u*(air*jaw*loading(.042)*15*shift**(-.22)-pressure)
        if age>.218:
            v=ramp((age-.22)/.88)*ramp((left-.22)/.7)
            finger,shade=9,1+v*(held+.024*pulse-1)
    return mask,finger,shade,lip,gap,pressure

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
        # Make space before the lift from E to B and roll the lip in.
        power=.74
        idx=j+1 if notes[j][1]==52 else j
        if not 0<idx<len(notes) or notes[idx-1][1]!=52 or notes[idx][1]!=59:
            return support,opening,pressure
        dt=t-notes[idx][0]
        lead=.13 if idx==1 else 0.
        before=ramp((t-notes[idx-1][0]+lead)/.46)*ramp((.075-dt)/.24)
        after=ramp((dt+.09)/.16)*ramp((1.22-dt)/.89)
        if idx+1<len(notes):
            after*=ramp((notes[idx+1][0]-t)/.20)
        scale=(1+.185*before)*(1-.123*after)
        opening*=scale
        pressure*=scale*(1-.036*ramp((dt+.28)/.22)*ramp((.27-dt)/.31))
        roll=support+(-.014*before-.033*after)
        follow=.92
        motion=ramp(1-abs(dt+.026)/.209)
        # Follow the first moving pad with the jaw, then carry the
        # pressure over the change with a small extra push of air.
        carry=ramp(1-abs(dt+.006)/.157)
        unroll,push=.046*motion+.017*carry,.04*motion
        opening*=1+.034*carry
        pressure*=1+.063*carry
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

def call_gesture(line,t,level,mask,finger,shade,lip,gap,pressure):
    """Carry the A into the high register with the lower hand open."""
    notes=line['notes']
    first,move=notes[0][0],notes[1][0]
    high=1 if notes[1][1]==67 else 2
    peak=notes[high][0]
    end=notes[high+1][0] if high+1<len(notes) else line['end']
    delay=RISES[line['title']][3] if high==1 else 0.
    dt=t-move-delay
    age,left=t-peak,end-t
    if dt<.22:
        # Lean into A, gather at the wrist and open the jaw under
        # the crossing. The ring finger shades only the pickup.
        reach=ramp((t-first+.16)/(move-first-.27))*ramp((.026-dt)/.196)
        hand=ramp((t-first)/.503)*ramp((-.04-dt)/.188)
        roll=max(0.,lip-.055*reach)
        ratio=loading(lip)/loading(roll)
        lip=roll
        pressure*=ratio**(-.21)*(1+.23*reach*ramp((t-first)/.57)+.086*ramp(1-abs(dt+.032)/.162))
        gap=min(300.,gap*ratio**.79*(1+.126*reach+.04*ramp(1-abs(dt-.072)/.182)))
        if mask==896 and hand and finger in (-1,7):
            finger,shade=7,1+hand*(-.524+.024*math.sin(dt*23))
    if high==2:
        # Two calls articulate F sharp with a separate pad lift. Roll
        # the left index up as the middle drops. The right hand does
        # not have to close and reopen for this brief neighbour.
        if dt>=-.055 and age<.04:
            mask=896|(4 if age<-.025 else 0)|(64 if dt>=0 and age<-.025 else 0)
            if age<-.046:finger,shade=2,ramp((dt+.028)/.055)
            else:mask,finger,shade=mask|2,1,ramp((age+.046)/.069)
        u=ramp((dt+.093)/.102)*ramp((.19-age)/.26)
        roll=max(0.,lip-.044*u)
        change=loading(lip)/loading(roll)
        lip=roll
        pressure*=change**(-.23)*(1+.063*u)
        gap*=change**.77
    if age>delay+.028 and left>.184:
        height,air,bias,travel,accent=CRESTS[line['title']]
        # In one breath the hand hangs over the vent, the lower lip
        # varies its roll, and the air follows on the longer swell.
        phase=math.tau*line['rate']*age+.58*math.sin(3.15*age)-.81*math.cos(1.83*age)
        depth=(.28+.62*math.sin(1.48*age+.4)**2+.16*math.sin(2.45*age))
        depth*=ramp((age-.21)/1.53)*ramp(left/.91)
        pulse=depth*(math.sin(phase)+.14*math.sin(2*phase-.4))
        lean=ramp(1-abs(age-accent)/.282)
        base=.113+.062*level+bias+.041*lean
        roll=max(0.,base+travel*pulse+.051*lean+.021*math.sin(2.43*t))
        change=loading(base)/loading(roll)
        jaw=153+112*level+12*ramp((age-.114)/1.49)+6*math.sin(age*2.08)
        effort=.446+.078*level+air-.047*(1-ramp((age-.046)/1.44))+.032*depth*math.sin(phase-.49)
        u=ramp((age-.066)/.42)*ramp((left-.188)/.59)
        lip+=u*(roll-lip)
        gap+=u*(jaw*change**.78*(1+.024*pulse)-gap)
        pressure+=u*(jaw*15*loading(base)*effort*change**(-.22)-pressure)
        if finger in (-1,1):
            mask,finger=898,1
            lift=ramp((age-.141)/.62)*ramp((left-.275)/.69)
            shade=1+lift*(height+.03*math.sin(2.31*t)+.028*depth*math.sin(phase-.38)-1)
    if high+1==len(notes) and left<1.12:
        # Keep the lower fingers aloft through the exhale. Gather the
        # lower lip once and reduce the pressure with the jaw.
        mask,finger,shade=898,1,min(shade,.94) if finger==1 else .94
        u=ramp((1.12-left)/.54)
        roll=lip+u*(.13+.032*math.sin(29*t)*ramp(left/.82)-lip)
        change=loading(lip)/loading(roll)
        lip=roll
        jaw=154+62*ramp((left-.085)/.8)
        effort=(.432+.04*ramp(left/.94))*ramp(left/.42)
        pressure=(1-u)*pressure*change**(-.22)+u*15*loading(.13)*jaw*effort
        gap=(1-u)*gap*change**.78+u*jaw
    elif high+1<len(notes) and left<=.184 and t<notes[-1][0]-.117:
        # Continue on to F sharp with the lower hand still up. Bring
        # it home only as the thumb starts to cover the back vent.
        mask=(mask|384)&~64
    if high==1 and -.156<dt<.44:
        # Let the lung effort recede before the roll and restore it
        # over the new column. The last call leans into the blade
        # instead of relaxing the lower lip for a sustained high note.
        w=ramp((dt+.156)/.129)*ramp((.44-dt)/.358)
        ease,width,bend=(.057,.016,.024) if high+1<len(notes) else (.072,-.011,-.030)
        roll=max(0.,lip+bend*w)
        change=loading(lip)/loading(roll)
        pressure*=change**(-.22)*(1-ease*w)
        gap*=change**.78*(1+width*w)
        lip=roll
    return mask,finger,shade,lip,min(300.,gap),pressure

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
            bend,relax=crown[:2]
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
            # Follow the opening thumb into A. Carry the air over the
            # top, easing the lip as the lower hand prepares the D.
            u=ramp((time+.046)/.133)*ramp((fade-.033)/.18)
            arch=ramp((time-.08)/(notes[-1][0]-notes[-2][0]-.185))
            pulse=math.sin(1.22-29*fade)
            roll=max(0,support+u*(.015-.055*arch+.021*pulse))
            change=loading(support)/loading(roll)
            swell=.13+.08*arch
            opening*=change**.65*(1+u*.72*swell)
            pressure*=change**(-.35)*(1+u*(swell+.010*pulse))
            pressure*=1+.043*ramp(1-abs(fade-.032)/.162)
            # Hold the roll while the thumb seals. Let it out over
            # the first brush of the fingers. Give the gap room to
            # widen while keeping the breath on the longer column.
            fall=ramp((.197-fade)/.131)*ramp((.451+fade)/.365)
            gather=ramp((.174-fade)/.135)*ramp((.281+fade)/.214)
            support=max(0,roll-.055*fall)+.064*gather
            change=loading(roll)/loading(support)
            opening*=change**.69*(1+.026*fall)*(1+.04*gather)
            pressure*=change**(-.31)*(1+.091*fall)*(1-.012*gather)
        # Shape the four long high Gs with the lips.
        # Start small, open at the crest, then gather. On G let the
        # fingers complete the ascent before relaxing the lower lip.
        if line['title'] in ('High cry','Late lift','Third ascent','The return'):
            phrase=ramp((t-start+.05)/.37)*ramp(left/(.92*line['release']))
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
        if note==57 and line['title']=='Remain':
            # Ease off earlier on the return than in the opening.
            lean,drive,width=.041,.046,.042
            u=ramp((age-.09)/1.24)*ramp((left-.5)/1.84)
            phi=phase+.82*math.sin(age*1.45-.32)+.27*math.sin(age*3.6+.3)
            strength=u*(.55+.36*math.sin(age*1.51-.71)+.09*math.cos(age*2.03))*(.3+.94*level)
            pulse=strength*(math.sin(phi)+.17*math.sin(2*phi-.28))
            breath=u*(.64*ramp(left/6.))
            drift=ramp((age-.245)/1.38)*ramp((left-.26)/1.56)
            sway=math.sin(1.46*age+.44*math.cos(1.2*age))
            if drift:
                finger=7
                shade=1-drift*(.39-.042*sway-.013*pulse)
            roll=max(0,support-.039*breath+.033*drift*sway+lean*pulse)
            change=loading(support)/loading(roll)
            room=-.021
            opening*=change**.74*(1+width*pulse)*(1+.022*breath+drift*(room-.027*sway))
            pressure*=change**(-.26)*(1+drive*strength*math.sin(phi-.48))*(1+.229*breath+drift*(.02+.01*sway))
            support=roll
        if line['title'] in ('Minor inflection','Farewell'):
            support,opening,pressure=minor_turn(line,j,t,support,opening,pressure)
        if line['title']=='The long breath':
            support,opening,pressure,shade=drone(
                line,t,j,level,support,opening,pressure,shade)
        # On a long note bring the nearest raised pad back towards the
        # rim. For low F sharp it is the thumb on the extension lever.
        # Keep the pad clear during the slurs on either side. The player
        # asks for a fraction of finger travel, never a vent area or pitch.
        remaining=notes[j+1][0]-t if j+1<len(notes) else left
        if note==60 and length>1.4 and finger==5:
            # Take the sustained C from the edge of the right index.
            # Let the jaw follow the finger, and rock back a little as
            # the breath swells. Leave both changes of fingering alone.
            u=ramp((age-.04)/.43)*ramp((remaining-.083)/.39)
            crest=ramp((age-.24)/1.71)
            phi=math.tau*4.64*age+.42*math.cos(t*2.68)
            pulse=(.69+.31*math.cos(t*2.15))*math.sin(phi)
            roll=max(0,support+u*(.008+.018*pulse))
            change=loading(support)/loading(roll)
            opening=min(300,opening*change**.64*(1+.063*u))
            pressure*=change**(-.36)
            support=roll
            shade+=u*(.298+.013*crest+.011*math.sin(phi-.27)-shade)
            drive=.621+.052*crest+.006*math.sin(phi)
            pressure+=u*(15*drive*loading(roll)*opening-pressure)
        # The two lip turns on C sharp need the index close to the rim.
        # Give it time to lift just before the next pad starts up for D.
        rising=note==61 and j+1<len(notes) and notes[j+1][1]==62
        clear,lift_time=(.04,.10) if rising else (.22,.44)
        if length>1.4 and note in (59,61,62,64,67) and age>.22 and remaining>clear:
            u=ramp((age-.22)/.39)*ramp((remaining-clear)/lift_time)
            phi=math.tau*line['rate']*age+.65*math.cos(2.1*t)
            pulse=(.63+.28*math.cos(3.7*t)-.09*math.sin(1.48*t))*math.sin(phi)
            if note==62:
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
        if line['title']=='First light':
            support,opening,pressure,travel=first_light(line,t,level)
            if travel is not None:
                finger,shade=7,travel
            fade=ramp(1-left/2.24)
            ease,gather=1-.29*fade,1-.187*fade
        opening*=gather
        pressure *= ease*ramp(elapsed/(.58*lead))*ramp(left/(.53*line['release']))
        if line['title'] in CRESTS and t>=start-.38:
            mask,finger,shade,support,opening,pressure=call_gesture(
                line,t,level,mask,finger,shade,support,opening,pressure)
        if line['title'] in ANSWERS:
            mask,finger,shade,support,opening,pressure=answer(
                line,t,mask,finger,shade,support,opening,pressure)
        elif note==54 and length>2. and age>.074 and remaining>.176:
            # Return to the low lever with a small jaw opening. Let the
            # lips part as the air builds, then hand the last part of the
            # release back to the phrase taper. The isolated pickup leads
            # on to A and needs less of a crest than a falling answer.
            u=ramp((age-.074)/.55)*ramp((remaining-.176)/.66)
            rise=ramp((age-.42)/1.54)
            phi=math.tau*4.7*age+.51*math.sin(t*3.2)
            tremor=math.sin(phi)*(.60+.33*math.cos(t*3.7))
            roll=max(0,support+u*(.026+.017*tremor-support))
            change=loading(support)/loading(roll)
            opening=min(300,opening*change**.79*(1+u*(-.068+.295*rise-.016*tremor)))
            support=roll
            drive=.535+(.085 if j else .035)*rise+.005*math.sin(phi-.75)
            pressure+=u*(drive*15*loading(roll)*opening-pressure)
            pad=ramp((age-.22)/.39)*ramp((remaining-.22)/.44)
            if pad:
                finger=9
                shade=1+pad*(.407+.023*math.sin(phi-.7)-1)
        if t-rest < .15:
            # Interpolate from the actual last command, including the
            # smaller jaw opening on both sides of the long drone.
            u=ramp((t-rest)/min(.15,(start-rest)*.48))
            opening=old_gap+u*(opening-old_gap)
            support=old_load+u*(support-old_load)
        # The lungs can start before the tongue. Brace the tip during
        # the pressure rise and withdraw under load. Ask for a firmer
        # stroke and follow through on the long tube and the B pickup.
        # Once the phrase is moving, the finger rolls are all slurred.
        firm=low or notes[0][1]==59
        force,advance,release=(.170,.044,.013) if firm else (.140,.050,.022)
        until=start-t
        tongue=force*ramp(min(elapsed,.122+advance-until)/.040)*ramp((until-advance)/release)
        if line['title']=='First light':
            tongue=.180*ramp((.169-until)/.049)*ramp((until-.019)/.035)
        elif firm:
            pressure*=1+.06*ramp((.149-until)/.10)*ramp((.116+until)/.157)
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
    One forward transform per source, overlap-add per ear.
    """
    from scipy.fft import rfft, irfft
    from scipy.io.wavfile import write
    n=131072
    b=n//2
    h=np.fromfile(raw/'room.f32','<f4').reshape(6,SOURCES,-1)
    if sample is True: h=h[2:4]
    elif sample=='audience': h=np.fromfile(raw/'audience.f32','<f4').reshape(2,SOURCES,-1)
    else:
        dry=np.fromfile(raw/'direct.f32','<f4').reshape(2,SOURCES,-1)
        if sample=='direct': h=dry
        else:
            rear=np.fromfile(raw/'audience.f32','<f4').reshape(2,SOURCES,-1)
            h=np.concatenate((h,dry,rear))
    if h.shape[-1]>b or not np.isfinite(h).all():
        raise ValueError('Invalid observer impulse')
    H=rfft(h,n,axis=-1)
    flow=np.memmap(raw/'flow.f32','<f4','r').reshape(seconds*RATE,SOURCES)
    previous=np.zeros((1,SOURCES),np.float32)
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
    # the reed toward the open end, then a dry pair and a distant pair.
    for pos,name in enumerate(['reed','centre','foot','direct','audience']):
        target=out/(name+'.flac')
        # 424 s at 48 kHz fills 6625 blocks of 3072 samples. With the
        # default 4608, WebKit can count the short final block as full
        # and report an extra 32 ms when loading the performance.
        subprocess.run(['ffmpeg','-v','error','-n','-f','s16le','-ar','48000','-ac','2',
            '-i','pipe:0','-threads','1','-frame_size','3072','-compression_level','9',str(target)],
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

def tongue_contacts(hand, score):
    """First loaded frame and first clear frame of each phrase, in samples."""
    events = []
    rest = 0
    for line in score:
        end = round(500 * line['end'])
        loaded = np.flatnonzero(hand[rest:end, 91] > 0)
        if len(loaded):
            events.append([int(rest + i) * (RATE // 500) for i in (loaded[0], loaded[-1]+1)])
        rest = end
    return events

def publish(raw):
    from scipy.signal import firwin, upfirdn
    seconds,extra=divmod((raw/'flow.f32').stat().st_size,4*SOURCES*RATE)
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
    hand = np.memmap(raw/'player.f32','<f4','r').reshape(seconds*500,140)
    # The radiation view receives a separate low-passed volume derivative
    # for each instrument port. The nasal source is external to the
    # bore. Keep the FIR centred across page boundaries.
    filt=firwin(961,350,fs=RATE).astype('<f4')
    flow=np.memmap(raw/'flow.f32','<f4','r').reshape(seconds*RATE,SOURCES)[:,:11]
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
        playerWidth=hand.shape[1],tongueContacts=tongue_contacts(hand,score),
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
