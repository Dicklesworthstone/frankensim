#!/usr/bin/env python3
"""Continuous two-hand posture rehearsal for Op 58. Offline authoring only.

Constrained cubic trajectories of the two palms. A finger has a single
landing point for its entire stroke, including a raised or moving key. Fit
the landing points and both moving palms together. These are player choices,
not mocap. Lengths in mm, angles in radians, time in seconds.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.interpolate import BSpline
from scipy.sparse.linalg import spsolve
from steinway_fingering import BLACK, SIGN, key_x
from steinway_trace import Action, HZ, LIMB

# In each hand's local frame x points to the little finger, y up and z
# away from the bench. Digit 1 starts at the saddle joint, the others
# at the four metacarpophalangeal joints. The moment arms, contact
# sites and link inertia must see the same reach as the drawn hand.
CARD = Path(__file__).resolve().parents[3]/"data/anatomy/human/pressing_hand.json"
SHAPE = np.asarray(json.loads(CARD.read_text()))
ROOT = SHAPE[:, 5:8].copy()
LENGTH = SHAPE[:, :3].copy()
PULP = 6.5*SHAPE[:, 4]
LOW, HIGH, YAW, BEND = np.deg2rad(SHAPE[:, 8:12].T)
COUPLE = SHAPE[:, 12].copy()
KNOT = .05
ANGLE = 65.


def opposition(abduction):
    """CMC axial rotation while the thumb tucks under the fingers.

    This chosen thumb opposition leaves the pad fixed and carries the
    metacarpal radially around the saddle-to-pad line.
    """
    # With the palm facing the support the first metacarpal is
    # already rotated. Continue the opposition as the thumb tucks.
    return np.clip(.60+.54*(abduction+.65),.18,.98)


def arc(digit, flex):
    # Complex endpoint relative to the first link. DIP follows PIP
    # flexion (IP follows MCP in the thumb).
    l1, l2, l3 = LENGTH[digit].T
    theta = flex * (1 + COUPLE[digit])
    return (l1 + l2*np.cos(flex) + l3*np.cos(theta),
            l2*np.sin(flex) + l3*np.sin(theta))


def bearing_pitch(digit, first, flex, clearance):
    """Choose a pad orientation on the circle of equal fingertip reach.

    The passive grasp supplies two endpoint coordinates. A three-link
    chain has another degree of freedom. Extend the terminal link as the
    finger comes down, as in the S17 example in Goebl & Palmer (2013),
    doi:10.1371/journal.pone.0050901, figs. 4 & 6. This player's lift and
    extension are choices, not a fit to a motion capture. The thumb uses
    its own opposition. Absolute pitches are those sent to the actuator.
    """
    a,b,c = LENGTH[digit].T
    middle = first+flex
    last = middle + COUPLE[digit]*flex
    if np.ndim(digit)==0 and digit==0:
        return first,middle,last
    x = a*np.cos(first)+b*np.cos(middle)+c*np.cos(last)
    y = a*np.sin(first)+b*np.sin(middle)+c*np.sin(last)
    r = np.hypot(x,y)
    line = np.arctan2(y,x)
    # Lowest terminal pitch for a straight DIP and for maximum PIP
    # flexion respectively. The latter is a lower bound on the distance
    # from the knuckle to the DIP. Both follow by the cosine rule.
    def limit(d, span2):
        return line+np.arccos(np.clip((r*r+d*d-span2)/(2*d*r),-1.,1.))
    straight = limit(b+c,a*a)
    full = limit(c,a*a+b*b+2*a*b*np.cos(BEND[digit]))
    rise = np.clip((clearance-12.)/26.,0.,1.)
    open_angle = np.minimum(last-.17*flex,np.deg2rad(82.))
    low = np.maximum(straight,full)
    give = (1-rise*rise*(3-2*rise))*np.maximum(0.,last-np.maximum(low,open_angle))
    target = last-give
    # The fingertip has not moved. Solve the proximal pair up to the
    # new DIP point on the same branch (flexion, not hyperextension).
    u,v = x-c*np.cos(target),y-c*np.sin(target)
    q = np.arccos(np.clip((u*u+v*v-a*a-b*b)/(2*a*b),-1.,1.))
    p = np.arctan2(v,u)-np.arctan2(b*np.sin(q),a+b*np.cos(q))
    active = (digit!=0)&(give>1.e-9)&(flex>1.e-6)
    return np.where(active,p,first),np.where(active,p+q,middle),np.where(active,target,last)


def solve_angles(digit, dx, down, dz):
    """Invert the closing synergy, leaving all three lengths unchanged."""
    target = np.sqrt(dx*dx + dz*dz + down*down)
    lo = np.zeros_like(target)
    hi = BEND[digit].copy()
    for _ in range(20):
        mid = (lo+hi)*.5
        bigger = np.hypot(*arc(digit, mid)) > target
        lo = np.where(bigger, mid, lo)
        hi = np.where(bigger, hi, mid)
    ux, uy = arc(digit, mid)
    first = np.arctan2(down, np.hypot(dx, dz)) - np.arctan2(uy, ux)
    return np.column_stack((np.arctan2(dx, dz), first, mid, mid*COUPLE[digit]))


def contact_local(palms, d, x, y, z):
    a, height, b, theta = palms.T
    c, s = np.cos(theta/ANGLE), np.sin(theta/ANGLE)
    return ((x-a)*c - (z-b)*s - ROOT[d, 0], height+ROOT[d, 1]-y,
            (x-a)*s + (z-b)*c - ROOT[d, 2])


def lever_depth(z, height, sin_q):
    """Fore-aft position of the key surface about its 246 mm balance pin."""
    return 246. + (z-246.)*np.sqrt(1.-sin_q**2) - height*sin_q


def coords(seq):
    return np.array([a["x"] for a in seq]), np.array([a["z"] for a in seq])


def spline(times, knots):
    return sp.csr_matrix(BSpline.design_matrix(times, knots, 3))


def rowmap(matrix, weight):
    return matrix.multiply(np.broadcast_to(weight, matrix.shape[0])[:, None]).tocsr()


def fit(seq, begin, launch, end, *, measured=None, rounds=17, fixed=False):
    # Sample both ends and several points of every hold. A fast change
    # in the middle of a sustaining chord must not break contact.
    n = len(seq)
    d = np.array([f["digit"]-1 for f in seq])
    side = np.array([SIGN[f["hand"]] for f in seq])
    black = np.array([f["key"] % 12 in BLACK for f in seq])
    centre = np.array([f["centre"] for f in seq]) * side
    key = np.array([key_x(f["key"]) for f in seq]) * side
    x, z = coords(seq)
    x *= side
    # When the thumb has to play a black key, play the inner naturals
    # between the sharps. Respect their narrower and asymmetric slot.
    rear = np.zeros(n,dtype=bool)
    # Keep the held A between its sharps as the thumb and little finger
    # move up to the two C sharps. Likewise the E beneath the B flat.
    rear |= np.array([f["id"] in ("1418","4110","4119") for f in seq])
    for i in np.flatnonzero(black & (d==0)):
        rear |= (abs(launch-launch[i])<.046)&(side==side[i])&~black&(d>0)&(d<4)
    if not fixed:
        z[rear] = 68.
    top = black*12 + PULP[d]
    times, ids, tilt, compression = [], [], [], []
    for i in range(n):
        # A wrist reversal can peak between the two ends of one knot
        # span. Resolve the interior of that turn during a held chord.
        step = KNOT/4 if measured is not None else .030
        h = np.linspace(launch[i], end[i], max(2, 1+int(np.ceil((end[i]-launch[i])/step))))
        # The loading phase can itself span a full knot. In a reversal
        # at a leap the most abducted pose can precede let-off even on
        # a short note. Resolve it at least as well as the hold.
        count = max(2,int(np.ceil((launch[i]-begin[i])/step)))
        instants = np.r_[np.linspace(begin[i],launch[i],count,endpoint=False),h]
        if measured is not None:
            # Include peak compression near the landing in addition to
            # the release. An intercepted key need not start at the top.
            u = measured[i]
            t = measured.times(i)
            # The wrist may already be moving towards the next chord
            # while the pad is still at the bottom of the key.
            instants = np.r_[instants,t[u[:,0].argmax()],max(launch[i],end[i]-.009),
                             max(launch[i],end[i]-.004)]
            travel = np.interp(instants,t,u[:,0])*1000
            dip = np.interp(instants,t,u[:,2])*1000
            # Keep the measured pad deflection when a landing shifts
            # along the key and changes the player's lever arm.
            tilt.extend(dip/226.)
            compression.extend(travel-measured.notes["arm"][i]*dip)
        else:
            # Before the force solve, interpolate the nominal half-stroke
            # at every approach sample, including slow, soft arrivals.
            phase = np.r_[np.interp(np.arange(count)/count,
                                    [0.,.5,1.],[0.,.45,1.]),np.ones(len(h))]
            tilt.extend(phase*(10./226.))
            compression.extend(phase*2.4)
        times.extend(instants)
        ids.extend([i]*len(instants))
    times, ids, sin_q, pad = map(np.asarray, (times, ids, tilt, compression))
    cos_q = np.sqrt(1.-sin_q**2)
    digit = d[ids]
    # The nearest keys on either side of the playing key, in the
    # reflected palm frame. Even at the front edge of a white key the
    # thumb IP joint can foul the next natural during a wide stretch.
    position = key[ids]*side[ids]
    neighbors = []
    for raised,width,height,front in ((True,5.2,12.,48.7),(False,11.35,0.,0.)):
        row = np.array([key_x(i) for i in range(21,109) if (i%12 in BLACK)==raised])
        for i in (np.searchsorted(row,position,"left")-1,np.searchsorted(row,position,"right")):
            valid = (i>=0) & (i<len(row))
            edge = row[np.clip(i,0,len(row)-1)]*side[ids]
            neighbors.append((valid,edge,width,height,front))
    radius = np.array([9.,7.,7.2,7.,6.2])[digit]
    timespan = (max(end)-min(begin))
    knots = np.arange(-3, 5+int(np.ceil(timespan/KNOT)))*KNOT + min(begin)-1e-6
    p = len(knots)-4
    k = p*2
    right = side[ids] > 0
    palm = sp.vstack([sp.hstack([spline(times[~right], knots), sp.csr_matrix(((~right).sum(),p))]),
                      sp.hstack([sp.csr_matrix((right.sum(),p)), spline(times[right], knots)])],
                     format="csr")[np.argsort(right, kind="stable").argsort()]
    pick = sp.csr_matrix((np.ones(len(ids)), (np.arange(len(ids)), ids)), shape=(len(ids), n))
    # A two-second bass chord must keep the hand on its keys until
    # release, even when the *next* attack is several octaves away.
    # Only interpolate across spline spans with no contacts.
    coverage = np.asarray(palm.sum(axis=0)).ravel()
    seed = palm.T @ centre[ids] / np.maximum(1.e-12,coverage)
    init = []
    for start in (0,p):
        valid = np.flatnonzero(coverage[start:start+p] > 1.e-5)
        if len(valid):
            init.extend(np.interp(np.arange(p),valid,seed[start+valid]))
        else:
            init.extend([176.]*p)
    # Unknowns are spline control points, then individual fingertip
    # placement on the top of each key. Scale twist to rim travel.
    # During a rest, lift and open space for the other hand to pass.
    # A fraction of a second away from either contact is a full rest.
    retreat = np.interp(coverage,[0.,.25,1.],[1.,.35,0.])
    baseline = np.r_[np.asarray(init)+68.*retreat, 58.+12.*retreat,
                     -18.-17.*retreat, np.zeros(k), x, z]
    u = baseline.copy()

    # Smoothing penalties on wrist speed and acceleration. The free
    # resting position is a preference. Bone and key limits are hard.
    def diff(order):
        eye = sp.eye(p, format="csr")
        for _ in range(order):
            eye = eye[1:]-eye[:-1]
        return sp.block_diag([eye, eye], format="csr")

    amplitudes = np.repeat([40., 12., 26., 16.], k)
    regular = sp.diags(1./np.r_[amplitudes, np.full(n, 3.), np.full(n, 18.)])
    deltas = []
    for r, scales in ((1, [24., 9., 13., 10.]), (2, [10., 5., 5., 5.])):
        base = diff(r)
        mat = sp.block_diag([base/s for s in scales], format="csr")
        deltas.append(sp.hstack([mat, sp.csr_matrix((mat.shape[0], n*2))]))
    smooth = sp.vstack(deltas, format="csr")
    # Protect the two palm envelopes when the hands interleave. The left
    # lane has been reflected, so the signed separation is their sum.
    sep = sp.hstack([sp.eye(p), sp.eye(p), sp.csr_matrix((p, 3*k+2*n))], format="csr")
    bound = sp.eye(len(u), format="csr")
    margin = np.where(black,3.9,11.50-PULP[d])
    left,right_edge = key-margin,key+margin
    for i in np.flatnonzero(rear):
        q=seq[i]["key"]
        for direction in (-1,1):
            if (q+direction)%12 not in BLACK:
                continue
            edge = (key_x(q+direction)-direction*(5.2+PULP[d[i]]))*side[i]
            if direction*side[i]>0:
                right_edge[i] = min(right_edge[i],edge)
            else:
                left[i] = max(left[i],edge)
    lower = np.r_[np.full(k, -680.),np.full(k,33.),np.full(k,-68.),np.full(k,-33.),
                  left,np.where(black,np.where(d==0,56.,53.),np.where(rear,53.,12.))]
    upper = np.r_[np.full(k, 680.),np.full(k,78.),np.full(k,42.),np.full(k,33.),
                  right_edge,np.where(black,105.,np.where(rear,90.,40.))]
    # Avoid catching a sharp against the back of the nail as the wrist
    # starts its next turn in these curled inner voices.
    for i, choice in enumerate(seq):
        note = choice["id"]
        if note == "619":
            upper[4*k+n+i] = 28.
        if note in ("303","1180","2977","4619"):
            upper[4*k+n+i] = 36.
        # Give the two bent knuckles room in the F / F sharp trill.
        # Land on opposite sides of the key centres.
        if note.startswith("1258.") and choice["key"] == 66:
            lower[4*k+i] = key[i] + 2.5
        if note.startswith("1258.") and choice["key"] == 65:
            upper[4*k+i] = key[i] - 2.5
    shortest = np.hypot(*arc(digit,BEND[digit]))
    longest = LENGTH[digit].sum(axis=1)
    for iteration in range(rounds):
        ctrl = u[:4*k].reshape(4,k).T
        tx, tz = u[4*k:].reshape(2,n)[:,ids]
        wrist = palm@ctrl
        c, s = np.cos(wrist[:,3]/ANGLE), np.sin(wrist[:,3]/ANGLE)
        downstroke = (246-tz)*sin_q + pad
        contact_z = lever_depth(tz,12*black[ids],sin_q)
        dx, dy, dz = contact_local(wrist, digit, tx, top[ids]-downstroke, contact_z)
        X, Z = dx + ROOT[digit,0], dz + ROOT[digit,2]
        length = np.sqrt(dx*dx + dy*dy + dz*dz)
        J = [regular,smooth]
        values = [regular@(u-baseline),smooth@u]
        weight = min(10., .25*1.6**iteration)

        def penalty(m, residual, scale):
            mask = residual != 0.
            if mask.any():
                J.append(m[mask]*scale)
                values.append(residual[mask]*scale)

        penalty(bound, u-np.clip(u,lower,upper),weight*2)
        penalty(sep, np.minimum(sep@u-95,0),weight)
        # Leave a lane for the thumbs in the approach to a close
        # position. The hand can still reach across the centre line.
        penalty(sep, np.minimum(sep@u-163,0),.080)
        # Chain rule from local distance and abduction constraints to
        # the four palm coordinates and two fixed fingertip coordinates.
        def local(error, gx, gy, gz, scale, *, twist=0., lateral=0., depth=0.):
            mask = np.flatnonzero(error)
            if not len(mask):
                return
            a = (gx*c+gz*s)
            b = (gz*c-gx*s)
            jac = [-a,np.broadcast_to(gy,dx.shape),-b,(gz*X-gx*Z+twist)/ANGLE,
                   a+lateral,b*cos_q-gy*sin_q+depth]
            J.append(sp.hstack([rowmap(m[mask], col[mask]) for col,m in
                                zip(jac,[palm]*4+[pick]*2)],format="csr")*scale)
            values.append(error[mask]*scale)

        local(length-np.clip(length,shortest+1.,longest-1.7),
              dx/length,dy/length,dz/length,weight)
        if fixed and iteration>=10:
            # At a locked octave the comfortable margin can be impossible
            # even when every true limit is feasible. In that last mm
            # favour a reachable finger over padding either side of it.
            local(length-np.clip(length,shortest+.12,longest-.12),
                  dx/length,dy/length,dz/length,weight*16.)
            for angle, sign in ((LOW+.005,-1), (HIGH-.005,1)):
                gx,gz = np.cos(angle[digit]),-np.sin(angle[digit])
                r = gx*dx + gz*dz
                local(np.where(sign*r<0,0.,r),gx,0.,gz,weight*16.)
        # A thumb landing on its radial edge has a much shallower bend
        # than a fingertip striking nearly vertically. Let a wide reach
        # override either preference without extending a phalanx.
        local(length-np.where(digit==0,.928,.855)*longest,dx/length,dy/length,dz/length,.028)
        # A curled-under nail cannot transmit a normal blow. Keep the
        # endpoint clear of the zero moment arm under the knuckles.
        reach = np.hypot(dx,dz)
        local(np.minimum(reach-.36*longest,0.),dx/reach,0.,dz/reach,weight*.85)
        # Clear the front of the neighbouring keys with the distal joint
        # as well as the pad. Differentiate the three-link closure.
        # The distal inclination is atan2(down,reach) - arg(arc) + g*curl.
        if iteration >= 2:
            _,q,beta,gamma = solve_angles(digit,dx,dy,dz).T
            l2,l3 = LENGTH[digit,1:].T
            g = 1+COUPLE[digit]
            last = q+beta+gamma
            u0,v0 = arc(digit,beta)
            u1 = -l2*np.sin(beta)-g*l3*np.sin(g*beta)
            v1 = l2*np.cos(beta)+g*l3*np.cos(g*beta)
            turn = (g-(u0*v1-v0*u1)/(u0*u0+v0*v0)) / np.minimum(-660.,u0*u1+v0*v1)
            da = -dy/length**2 + turn*reach
            db = reach/length**2 + turn*dy
            # Keep the bearing on the soft pad. Reaching the target with
            # the nail turned under is possible even at a large wrist
            # radius. A one-sided cost on the terminal inclination lets
            # the wrist move back and the contacting digit open. Prefer
            # the side of the thumb and the crown of each finger pad.
            # This is a playing preference. The joint, key and collision
            # inequalities must still win in a close chord.
            tilt = np.where(digit==0,np.deg2rad(58.),np.deg2rad(81.))
            local(np.maximum(0.,last-tilt),da*dx/reach,db,da*dz/reach,4.)
            # With the distal phalanx vertical and a straight terminal
            # joint, the middle and last links stand on the pad. If the
            # resulting PIP position lies inside the proximal link's
            # reach circle, a flexed finger would land nail first. Move
            # the wrist while the other contacts still have slack.
            lift = dy - l2 - l3
            span = np.hypot(reach,lift)
            need = np.where(digit>0,np.minimum(0.,span-LENGTH[digit,0]-2.),0.)
            local(need,dx/span,lift/span,dz/span,min(.035*weight,.20))
            az = np.arctan2(dx,dz)+wrist[:,3]/ANGLE
            lateral, back = np.sin(az), np.cos(az)
            tip_z = contact_z-l3*np.cos(last)*back
            tip_x = tx-l3*np.cos(last)*lateral
            tip_y = top[ids]-downstroke+l3*np.sin(last)
            for valid,edge,width,height,front in neighbors:
                faces = np.column_stack((np.abs(tip_x-edge)-width,tip_y-height,front-tip_z))
                normal = np.maximum(0.,faces)
                dist = np.linalg.norm(normal,axis=1)
                inner = np.flatnonzero(dist<1.e-8)
                face = faces[inner].argmax(axis=1)
                normal[inner,face] = 1.
                normal /= np.where(dist>1.e-8,dist,1.)[:,None]
                dist[inner] = faces[inner,face]
                nx,ny,nz = normal.T
                nx = nx*np.sign(tip_x-edge)
                nz = -nz
                tang = l3*np.cos(last)*(nz*lateral-nx*back)
                radial = l3*(np.sin(last)*(nx*lateral+nz*back)+ny*np.cos(last))
                collision = np.where(valid,np.minimum(dist-radius-.9,0.),0.)
                local(collision,(radial*da*dx+tang*dz/reach)/reach,
                      radial*db,(radial*da*dz-tang*dx/reach)/reach,
                      min(weight*.4,1.65),twist=tang,lateral=nx,depth=nz*cos_q+ny*sin_q)
            # The first metacarpal emerges on the radial side of the
            # palm. Let the thumb go under for a turn, not through MCP II.
            sidewall = np.deg2rad(-22.)
            gx,gz = np.cos(sidewall),-np.sin(sidewall)
            local(np.where(digit==0,np.maximum(0.,gx*dx+gz*dz),0.),gx,0.,gz,min(weight*.25,.48))
        for angles, direction in ((LOW+.045,-1),(HIGH-.045,1),(YAW,0)):
            gx, gz = np.cos(angles[digit]), -np.sin(angles[digit])
            r = gx*dx + gz*dz
            local(np.where(direction*r<0,0.,r),gx,0.,gz,weight if direction else .016)
        J = sp.vstack(J,format="csr")
        # Damp changes of active set when a fingertip is just inside
        # either its curl or its extension limit.
        # Rendering a performance already solved at these exact lever arms
        # locks both landing coordinates. Eliminate them from the normal
        # equations so a wrist cannot trade error against a different key dip.
        if fixed:
            J = J[:, :4*k]
        size = J.shape[1]
        step = spsolve((J.T@J+bound[:size,:size]*(.002+.012*weight**2)).tocsc(),
                       J.T@np.concatenate(values))
        limit = 35. if iteration<4 else (12. if iteration<10 else 3.)
        u[:size] -= np.clip(step,-limit,limit)*(.8 if iteration<rounds-2 else .62)
    ctrl = u[:4*k].reshape(4,k).T
    if fixed:
        return knots, ctrl, *coords(seq)
    x,z = np.clip(u[4*k:],lower[4*k:],upper[4*k:]).reshape(2,n)
    return knots, ctrl, x*side, z


def palms_at(knots, ctrl, t, side):
    half = len(ctrl)//2
    left = BSpline(knots,ctrl[:half],3)(t)
    right = BSpline(knots,ctrl[half:],3)(t)
    return np.where((side>0)[:,None],right,left)


def rehearse(plan, dest, stop, measured=None, fixed=False):
    choices = json.loads((plan/"fingers.json").read_text())[:stop]
    raw = np.loadtxt(plan/"intent.csv", delimiter=",", skiprows=1, ndmin=2)[:stop]
    if raw.shape[1] not in (9, 10, 11, 13, 14, 15):
        raise ValueError("unknown gesture format")
    # A plan without an individual withdrawal still round-trips through
    # the original thirteen-column articulated action reader.
    core = 9 if raw.shape[1] < 13 else 13
    timing = ["withdraw_s", "arrival_m_s"][:raw.shape[1]-core]
    a = raw[:, :9].copy()
    launch = a[:,3]
    begin = launch - (.056/a[:,5] + .017 + a[:,8]*.12)
    end = a[:,4]+.012
    if measured is not None:
        if (len(measured.notes)!=len(choices) or
                not np.array_equal(a[:,1:3],np.column_stack(
                    (measured.notes["key"],measured.notes["digit"]))) or
                np.max(abs(measured.notes["launch"]-HZ*launch))>.500001):
            raise ValueError("rehearsal does not match this fingering")
        begin = measured.notes["start"]/HZ
        end = begin + np.array([np.flatnonzero(measured[i][:,4]>0.)[-1]+1
                                for i in range(len(choices))])*LIMB/HZ
    if fixed:
        if measured is None or core != 13:
            raise ValueError("locked landings need an articulated plan and matching action")
        if np.max(abs(coords(choices)[1] - a[:,8]*1000.)) > 1.e-6:
            raise ValueError("the lever arms have changed since this plan was solved")
    knots, ctrl, x, z = fit(choices,begin,launch,end,measured=measured,fixed=fixed,
                            rounds=23 if fixed else 17)
    d = np.array([f["digit"]-1 for f in choices])
    side = np.array([SIGN[f["hand"]] for f in choices])
    black = np.array([f["key"]%12 in BLACK for f in choices])
    top = black*12+PULP[d]
    max_error = np.zeros(len(d))
    for t in (begin,launch,end):
        if measured is not None:
            travel,dip = 1000*np.array([
                [np.interp(t[i],measured.times(i),measured[i][:,j]) for j in (0,2)]
                for i in range(len(choices))]).T
            sin_q = dip/226.
            y = top-travel+measured.notes["arm"]*dip-(246-z)*sin_q
        else:
            sin_q = 0. if t is begin else 10./226.
            y = top if t is begin else top-(246-z)*sin_q-2.4
        palms = palms_at(knots,ctrl,t,side)
        dx,dy,dz = contact_local(palms,d,x*side,y,lever_depth(z,12*black,sin_q))
        length = np.sqrt(dx*dx+dy*dy+dz*dz)
        angles = solve_angles(d,dx,dy,dz)
        err = abs(length-np.hypot(*arc(d,angles[:,2])))
        aerr = np.rad2deg(abs(angles[:,0]-np.clip(angles[:,0],LOW[d],HIGH[d])))
        max_error = np.maximum(max_error,err)
        if t is launch:
            pitch = np.column_stack(bearing_pitch(d,angles[:,1],angles[:,2],y-PULP[d]))
            roll = np.where(d==0,opposition(angles[:,0]),0.)
            a[:,7] = (x*side-palms[:,0])*.001
        print("length error mm",np.round(err.max(),3),sum(err>.1),
              "abduction excess °",np.round(aerr.max(),2),sum(aerr>1.),
              "MCP range °",np.round(np.rad2deg([min(angles[:,1]),max(angles[:,1])]),1))
    print("worst length", [(choices[i]["id"],round(float(max_error[i]),2))
                           for i in np.argsort(max_error)[-5:]])
    dest.mkdir(exist_ok=False,parents=True)
    for f,tx,tz in zip(choices,x,z):
        f.update(x=tx,z=tz)
    a[:,8] = z*.001
    with (dest/"intent.csv").open("x") as file:
        writer = csv.writer(file,lineterminator="\n")
        writer.writerow(["index","key","digit","launch_s","release_s","goal_m_s",
                         "hammer_kg","offset_m","depth_m","pitch1","pitch2","pitch3","opposition"]
                        + timing)
        for i,(row,angles,r) in enumerate(zip(a,pitch,roll)):
            tail = raw[i, core:]
            # Preserve the original joint command and force calculation.
            if fixed:
                writer.writerow([*map(int,row[:3]),*raw[i,3:13],*tail])
            else:
                writer.writerow([*map(int,row[:3]),*row[3:],*angles,r,*tail])
    with (dest/"fingers.json").open("x") as file:
        json.dump(choices,file,separators=(",",":"))
    with (dest/"posture.npz").open("xb") as file:
        np.savez(file,ctrl=ctrl,knots=knots)
    with (dest/"foot.csv").open("x") as file:
        file.write((plan/"foot.csv").read_text())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--limit",type=int)
    cli.add_argument("--action",type=Path)
    cli.add_argument("--fixed-landings",action="store_true",
                     help="refit wrists to solved contacts, retaining every original stroke")
    args = cli.parse_args()
    rehearse(args.plan,args.out,args.limit,Action(args.action) if args.action else None,args.fixed_landings)
