#!/usr/bin/env python3
"""Fit the free motion between measured contacts of the two hands.

The plan supplies the palm splines and pad locations on each key. The
lever solve supplies the normal motion, compression and forces. Nothing
here can move a sounding key, trigger a note, change the audio, or stretch
a phalanx. The forefinger-to-little-finger curl relation is DIP = .6 PIP.
"""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse.linalg import spsolve

from steinway_fingering import BLACK, SIGN, key_x
from steinway_posture import (ANGLE, BEND, COUPLE, HIGH, LENGTH, LOW, PULP, ROOT,
                              arc, contact_local, lever_depth, opposition, palms_at, solve_angles)
from steinway_trace import Action, HZ, LIMB

# Web of the thumb, proximal, middle and distal soft envelopes (mm).
RADIUS = np.array([[12., 11.4, 9.6, 7.8], [9.7, 9.2, 7.5, 6.5],
                   [10., 9.55, 7.8, 6.76], [9.5, 9., 7.35, 6.435],
                   [8.4, 8., 6.55, 5.85]])
# Rest over five neighbouring notes. The wider stance used to seed chord
# selection is too extended for a hand with no load or impending reach.
SPREAD = np.deg2rad([-22., -4., -1., 1., 4.])
NEUTRAL = np.deg2rad([19., 41., 46., 46., 38.])
UP = np.deg2rad([-48., -43., -43., -43., -43.])
DOWN = np.deg2rad([60., 83., 83., 83., 83.])


def key_profiles():
    # Same shoulders as keytops in steinwayAction.ts, in millimetres.
    for black in (False, True):
        notes = np.array([i for i in range(21,109) if (i%12 in BLACK)==black])
        keys = np.array([key_x(i) for i in notes])
        if black:
            yield notes,keys,[(keys-5.225,keys+5.225,50.,162.,12.,1.45)]
        else:
            left, right = keys-11.31, keys+11.31
            a, b = left.copy(), right.copy()
            for j, i in enumerate(notes):
                if (i-1)%12 in BLACK:
                    a[j] = key_x(i-1)+6.
                if (i+1)%12 in BLACK:
                    b[j] = key_x(i+1)-6.
            # Overlap the two rectangles to avoid an artificial lip
            # where a white key narrows to pass between the sharps.
            yield notes,keys,[(left,right,.5,48.,0.,.36),(a,b,1.,163.,0.,.36)]


PROFILES = tuple(key_profiles())


def ease(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def free_height(depth, d):
    # Float close to the naturals in front of the sharps. At the rear
    # the neighbouring raised keys need another 12 mm of clearance.
    # The outside digits lie lower in the relaxed hand.
    return PULP[d] + (3., 5., 6., 5., 4.)[d] + 12*ease((depth-32)/20)


def neutral(palm, d):
    dx, dy = arc(d, NEUTRAL[d])
    turn = palm[:, 3] / ANGLE
    z = palm[:, 2] - ROOT[d, 0]*np.sin(turn) + ROOT[d, 2]*np.cos(turn)
    length = np.hypot(dx, dy)
    reach = length
    for _ in range(3):
        depth = z + reach*np.cos(turn+SPREAD[d])
        height = palm[:, 1] + ROOT[d, 1] - free_height(depth, d)
        reach = np.sqrt(np.maximum(1., length**2-height**2))
    pitch = np.arcsin(np.clip(height/length, -.99, .99)) - np.arctan2(dy, dx)
    return np.column_stack((np.full(len(palm), SPREAD[d]), pitch, np.full(len(palm), NEUTRAL[d])))


def forward(palm, d, angles, side):
    """CMC/MCP, the next two joints, and the distal pad centre."""
    a, y, b, r = palm.T
    yaw, pitch, curl = angles.T
    r = r / ANGLE
    sx, cx = np.sin(r), np.cos(r)
    root = ROOT[d]
    joints = np.empty((len(palm), 4, 3))
    joints[:, 0, 0] = side*(a+root[0]*cx+root[2]*sx)
    joints[:, 0, 1] = y+root[1]
    joints[:, 0, 2] = b-root[0]*sx+root[2]*cx
    sx, cx = side*np.sin(r+yaw), np.cos(r+yaw)
    for j, ratio in enumerate((0, 1, 1+COUPLE[d])):
        tilt = pitch+ratio*curl
        shift = LENGTH[d,j] * np.cos(tilt)
        joints[:, j+1, 0] = joints[:, j, 0] + sx*shift
        joints[:, j+1, 1] = joints[:, j, 1] - LENGTH[d,j]*np.sin(tilt)
        joints[:, j+1, 2] = joints[:, j, 2] + cx*shift
    if d==0:
        axis = joints[:,3]-joints[:,0]
        axis /= np.linalg.norm(axis,axis=1)[:,None]
        theta = side*opposition(yaw)
        c,s = np.cos(theta)[:,None], np.sin(theta)[:,None]
        for j in (1,2):
            v = joints[:,j]-joints[:,0]
            joints[:,j] = (joints[:,0]+v*c+np.cross(axis,v)*s
                           +axis*np.sum(v*axis,axis=1)[:,None]*(1-c))
    return joints


class Player:
    def __init__(self, path, action, seconds, rate):
        self.rate = rate
        self.t = np.arange(int(np.ceil(seconds*rate)))/rate
        self.action = action
        self.choice = json.loads((path/"fingers.json").read_text())
        data = np.load(path/"posture.npz")
        self.knots, self.ctrl = data["knots"], data["ctrl"]
        self.palm = np.stack([self.palms_at(self.t, side) for side in (-1, 1)], axis=1)
        self.source = np.full((len(self.t), 10), -1, np.int32)
        self.angle = np.zeros((len(self.t), 10, 3))
        self.work = np.zeros((len(self.t), 10, 7), np.float32)
        self.distance = np.zeros((len(self.t), 10))
        self.joint = np.empty((len(self.t), 10, 4, 3))
        self.free = np.zeros((len(self.t), 10))
        self.times = np.empty((len(action.notes), 2))
        self.fingers = [[] for _ in range(10)]
        for i, (a, f) in enumerate(zip(action.notes, self.choice, strict=True)):
            if f["digit"] != a["digit"] or f["key"] != a["key"]:
                raise ValueError(f"action does not match plan at {i}")
            # Separation after release. Include the outgoing velocity in
            # the gap trajectory, even when contact has left the bottom.
            trace = action[i]
            hit = np.flatnonzero(trace[:, 4] > 0.)
            if not len(hit) or hit[-1]+1 >= len(trace):
                raise ValueError(f"no complete finger contact at {i}")
            self.times[i] = [a["start"]/HZ, (a["start"] + (hit[-1]+1)*LIMB)/HZ]
            k = f["digit"]-1 + (5 if f["hand"] == "R" else 0)
            self.fingers[k].append(i)
        for k, group in enumerate(self.fingers):
            if group:
                self.pose(k, np.array(sorted(group, key=lambda i: self.times[i,0])))
            else:
                self.angle[:,k] = neutral(self.palm[:,k//5], k%5)
                self.free[:,k] = 1.
        self.coarticulate()
        for k in range(10):
            self.position(k)

    def coarticulate(self):
        """Relax the free fingers toward a common hand shape.

        Expert players can move adjacent fingers independently, and
        the motion of the idle fingers varies with the passage. See
        Furuya et al., doi:10.1152/jn.00378.2011. The amount of shared
        flexion in mid-flight and its duration are choices for this
        player. The thumb opposes separately. Endpoints in contact
        and their approach and release velocities are hard constraints.
        """
        # Work on a copy so the result is independent of finger order.
        posture = gaussian_filter1d(self.angle,.028*self.rate,axis=0,mode="nearest")
        for a,b,coupling in ((1,2,.13),(2,3,.24),(3,4,.19)):
            for hand in (0,5):
                i,j = hand+a,hand+b
                extension = posture[:,j]-posture[:,i]
                # Keep the resting fan. Share flexion more than spread.
                extension[:,0] -= SPREAD[b]-SPREAD[a]
                extension[:,0] *= .45
                extension[:,2] -= NEUTRAL[b]-NEUTRAL[a]
                step = coupling*np.clip(extension,-.52,.52)
                self.angle[:,i] += self.free[:,i,None]*step
                self.angle[:,j] -= self.free[:,j,None]*step
        self.angle -= np.deg2rad(self.limits())*(self.source<0)[:,:,None]

    def palms_at(self, t, side):
        # Natural rest at the lead-in and after the final release.
        knots = self.knots
        return palms_at(knots, self.ctrl, np.clip(t, knots[3], knots[-4]),
                        np.full(len(t), side))

    def targets(self, k, group, at):
        d, side = k%5, -1 if k<5 else 1
        ix = self.action.index[group]
        j = np.clip((at*HZ-ix["start"])/LIMB, 0., (ix["end"]-ix["start"])/LIMB-1.001)
        low = j.astype(np.int64)
        f = (j-low)[:, None]
        row = self.action.offset[group]+low
        u = self.action.data[row]*(1-f) + self.action.data[row+1]*f
        top = np.array([float(i % 12 in BLACK)*12 for i in ix["key"]])
        x = np.array([self.choice[i]["x"] for i in group])
        z = np.array([self.choice[i]["z"] for i in group])
        # The contact point travels in an arc about the balance pin.
        z = lever_depth(z,top,u[:,2]/.226)
        y = top+PULP[d]-1000*u[:,0]
        p = self.palms_at(at, side)
        v = np.full(len(p), d, dtype=int)
        dx, dy, dz = contact_local(p, v, x*side, y, z)
        a = solve_angles(v, dx, dy, dz)[:,:3]
        err = np.sqrt(dx*dx+dy*dy+dz*dz) - np.hypot(*arc(v, a[:,2]))
        return a, u[:,4:], err, np.column_stack((x,y,z,-u[:,1]*1000))

    def pose(self, k, group):
        start, end = self.times[group].T
        overlap = np.flatnonzero(start[1:] < end[:-1])
        if len(overlap):
            raise ValueError(f"finger {k} in use twice: {group[overlap[:5]]}")
        t = self.t
        # Previous release and following landing for every sample.
        prior = np.searchsorted(end, t, side="right") - 1
        nxt = prior+1
        after = nxt == len(end)
        before = prior < 0
        i, j = np.maximum(prior, 0), np.minimum(nxt, len(end)-1)
        active = (t >= start[j]) & ~after
        release, _, _, departure = self.targets(k, group, end)
        onset, _, _, arrival = self.targets(k, group, start)
        palm = self.palm[:,k//5]
        d,side = k%5,-1 if k<5 else 1
        rest = neutral(palm,d)
        a = np.where(before, t-1., end[i])
        b = np.where(after, t+1., start[j])
        gap = np.maximum(b-a, .0001)
        # Long gaps relax to the natural arch. In short ones roll
        # directly from release to the next key without a frozen pose.
        left = 1.-ease((t-a)/np.minimum(gap, .225))
        right = 1.-ease((b-t)/np.minimum(gap, .225))
        angles = rest + (release[i]-rest)*left[:,None] + (onset[j]-rest)*right[:,None]
        blend = np.clip(np.minimum(t-a, b-t)/.016, 0., 1.)
        self.free[:,k] = ease(blend)
        self.free[active,k] = 0.
        # Clear the key well before moving sideways. The two short
        # Hermite arcs inherit endpoint normal velocities from contact.
        # An abbreviated lift suffices in a repetition on the same key.
        start_pad = departure[i]
        end_pad = arrival[j]
        span = np.linalg.norm(start_pad[:,[0,2]]-end_pad[:,[0,2]],axis=1)
        apex = np.maximum(start_pad[:,1],end_pad[:,1])
        room = np.minimum(1.,gap/.074)
        lift = np.minimum(1., span/27.+.32)
        idle = forward(palm,d,rest,side)[:,3,1]
        clearance = free_height(np.maximum(start_pad[:,2], end_pad[:,2]), d)
        peak = apex + np.maximum(3.,clearance-apex)*room*lift
        peak += (idle-peak)*ease((gap-.115)/.15)
        lift_time = np.minimum(.045,gap*.47)
        approach_time = np.minimum(.071,gap*.53)
        a1 = np.clip((t-a)/lift_time,0.,1.)
        a2 = np.clip((b-t)/approach_time,0.,1.)
        height = (peak + (start_pad[:,1]-peak)*(1-ease(a1))
                  + (end_pad[:,1]-peak)*(1-ease(a2))
                  + start_pad[:,3]*lift_time*a1*(1.-a1)**2
                  - end_pad[:,3]*approach_time*a2*(1.-a2)**2)
        base = forward(palm,d,angles,side)[:,3]
        pin1 = (1-ease((t-a)/np.minimum(.063,.55*gap)))[:,None]
        pin2 = (1-ease((b-t)/np.minimum(.070,.55*gap)))[:,None]
        point = base + pin1*(start_pad[:,:3]-base) + pin2*(end_pad[:,:3]-base)
        digits = np.full(len(t),d)
        dx, dy, dz = contact_local(palm,digits,point[:,0]*side,height,point[:,2])
        # A straight chain is the limit, even if the palm has already
        # moved away. Keep the pad height while shortening its reach.
        shortest = np.hypot(*arc(d,BEND[d]-.012))
        longest = np.sum(LENGTH[d])-.45
        dy = np.clip(dy,-longest,longest)
        reach = np.sqrt(np.maximum(0.,np.clip(dx*dx+dy*dy+dz*dz,shortest**2,longest**2)-dy*dy))
        scale = reach / np.maximum(.0001,np.hypot(dx,dz))
        angles = solve_angles(digits,dx*scale,dy,dz*scale)[:,:3]
        angles[:,0] = np.clip(angles[:,0],LOW[d],HIGH[d])
        angles[:,1] = np.clip(angles[:,1],UP[d],DOWN[d])
        take = group[j[active]]
        angles[active], self.work[active,k], self.distance[active,k], _ = self.targets(k,take,t[active])
        self.source[active,k] = take
        self.angle[:,k] = angles

    def position(self, k):
        self.joint[:,k] = forward(self.palm[:,k//5], k%5, self.angle[:,k],
                                   -1 if k<5 else 1)

    def limits(self):
        a = self.angle
        over = np.zeros((*self.source.shape, 3))
        for q, (lo, hi) in enumerate(((LOW,HIGH), (UP,DOWN), (np.zeros(5),BEND))):
            over[:,:,q] = a[:,:,q]-np.clip(a[:,:,q], np.tile(lo,2),np.tile(hi,2))
        return np.rad2deg(over)

    def keybed(self):
        # Depth in mm at the reference point of each key. The second
        # contact in a repetition takes ownership from its first sample.
        q = np.zeros((len(self.t),88),np.float32)
        for i in np.argsort(self.action.notes["start"]):
            a = self.action.notes[i]
            r = np.searchsorted(self.t,[a["start"]/HZ,a["end"]/HZ])
            if r[1] > r[0]:
                j = slice(*r)
                q[j,a["key"]-21] = 1000*np.interp(self.t[j],self.action.times(i),self.action[i][:,2])
        self.keys = q

    def obstacle(self, k, j):
        # Distance from the distal capsule to the tops and edges of
        # neighbouring keys. Check the front lip of the raised black keys.
        d = k%5
        p = self.joint[:,k,j]
        x, y, z = p.T
        r = RADIUS[d,j]
        penetration = np.full(len(p), -1e3)
        normal = np.zeros_like(p)
        t = np.arange(len(x))
        src = self.source[:,k]
        active = self.action.notes["key"][np.maximum(0,src)]
        for note,keys,parts in PROFILES:
            ix = np.searchsorted(keys, x)
            for offset in (-1,0):
                nearest = np.clip(ix+offset,0,len(note)-1)
                key = note[nearest]
                # Rotate back about the balance pin. This includes the
                # fore-aft movement of the high lip of a descending sharp.
                s = self.keys[t,key-21].astype(float)/226.
                c = np.sqrt(1.-s*s)
                h = c*y-s*(z-246.)
                depth = 246.+s*y+c*(z-246.)
                for left,right,front,back,top,rounding in parts:
                    a,b = left[nearest],right[nearest]
                    side = np.maximum(a-x,x-b) + rounding
                    end = np.maximum(front-depth,depth-back) + rounding
                    above = h-top + rounding
                    # SDF of the rounded upper edges and vertical faces.
                    u,w,v = np.maximum(side,0.),np.maximum(above,0.),np.maximum(end,0.)
                    distance = np.sqrt(u*u+w*w+v*v)
                    inside = distance < 1.e-9
                    distance[inside] = np.maximum(np.maximum(side,above),end)[inside]
                    gap = r+rounding-distance
                    update = gap > penetration
                    if j == 3:
                        update &= (src < 0) | (key != active)
                    f = np.flatnonzero(update)
                    if not len(f):
                        continue
                    u[inside] = side[inside]==distance[inside]
                    w[inside] = (u[inside]==0.) & (above[inside]==distance[inside])
                    v[inside] = 1.-u[inside]-w[inside]
                    u[f] *= np.where(x[f] < .5*(a[f]+b[f]),-1.,1.)
                    v[f] *= np.where(depth[f] < .5*(front+back),-1.,1.)
                    normal[f] = np.column_stack((u[f],c[f]*w[f]+s[f]*v[f],c[f]*v[f]-s[f]*w[f]))
                    normal[f] /= np.where(inside[f],1.,distance[f])[:,None]
                    penetration[f] = gap[f]
        return penetration,normal

    def clearance(self,k,j):
        return self.obstacle(k,j)[0]

    def between(self, margin=0., only=None):
        """Closest points of two finite bone segments. s,t in [0,1]."""
        coords = self.joint
        lo,hi = coords.min(axis=2), coords.max(axis=2)
        for k in range(10):
            for h in range(k+1,10):
                if only is not None and only not in (k,h):
                    continue
                mask = np.all(np.maximum(lo[:,k]-hi[:,h],lo[:,h]-hi[:,k]) < 24.+margin,axis=1)
                frames = np.flatnonzero(mask)
                if not len(frames):
                    continue
                a,b = coords[frames,k],coords[frames,h]
                for i in range(3):
                    p = a[:,i]
                    u = a[:,i+1]-p
                    uu = LENGTH[k%5,i]**2
                    r1 = RADIUS[k%5,i:i+2]
                    for j in range(3):
                        q = b[:,j]
                        v = b[:,j+1]-q
                        vv = LENGTH[h%5,j]**2
                        r2 = RADIUS[h%5,j:j+2]
                        # Midpoint enclosing spheres before line projection.
                        m = p-q + .5*(u-v)
                        radius = .5*(np.sqrt(uu)+np.sqrt(vv)) + r1[0]+r2[0]+margin
                        ix = np.flatnonzero(np.einsum("ij,ij->i",m,m) < radius**2)
                        if not len(ix):
                            continue
                        diff, du, dv = (p[ix]-q[ix]), u[ix], v[ix]
                        uv = np.einsum("ij,ij->i",du,dv)
                        ur = np.einsum("ij,ij->i",du,diff)
                        vr = np.einsum("ij,ij->i",dv,diff)
                        s = np.clip((uv*vr-vv*ur)/np.maximum(uu*vv-uv**2,1e-10),0.,1.)
                        t = np.clip((uv*s+vr)/vv,0.,1.)
                        s = np.clip((uv*t-ur)/uu,0.,1.)
                        gap = diff + s[:,None]*du - t[:,None]*dv
                        distance = np.linalg.norm(gap,axis=1)
                        # Soft lateral envelopes can deform. Report deep
                        # overlaps separately from these light brushes.
                        need = .90*(r1[0]+s*(r1[1]-r1[0])+r2[0]+t*(r2[1]-r2[0]))
                        close = distance < need+margin
                        if close.any():
                            f = frames[ix[close]]
                            n = gap[close]/np.maximum(.001,distance[close,None])
                            yield f, k, h, i, j, s[close], t[close], n, (need-distance)[close]

    def avoid(self, passes):
        self.keybed()
        # Find room for *both* hands before a crossing. A lateral guide
        # in the gap left by the sounding notes keeps a resting finger
        # from sweeping through the other palm on the way to a chord.
        contact = self.source>=0
        x = self.joint[:,:,3,0]
        left = np.max(np.where(contact[:,:5],x[:,:5]+7.,-1.e3),axis=1)
        right = np.min(np.where(contact[:,5:],x[:,5:]-7.,1.e3),axis=1)
        guide = np.minimum(right,np.maximum(left,.5*(self.palm[:,1,0]-self.palm[:,0,0])))
        guide = gaussian_filter1d(guide,.041*self.rate,mode="nearest")
        for run in range(passes+1):
            # At the thumb a change of abduction also rolls the MCP and
            # IP around the CMC-to-pad axis. Differentiate that whole map.
            thumb = {}
            for k in (0,5):
                theta = self.angle[:,k]
                thumb[k] = np.stack([(forward(self.palm[:,k//5],0,theta+e,-1 if k==0 else 1)
                                     - self.joint[:,k])*1.e5 for e in np.eye(3)*1.e-5],axis=3)
            changes = np.zeros_like(self.angle)
            height = np.zeros_like(self.free)
            count = np.zeros_like(self.free)
            violations = []
            planes = []
            def gradient(f,k,i,s,normal):
                # Jacobian of any affected station on the digit. Angles
                # are solved together so a lateral move can open the arch.
                if k in thumb:
                    start, end = thumb[k][f,i],thumb[k][f,i+1]
                    return np.einsum("ijk,ij->ik",start+(end-start)*s[:,None,None],normal)
                a = self.joint[f,k]
                sign = -1 if k<5 else 1
                theta = self.palm[f,k//5,3]/ANGLE + self.angle[f,k,0]
                nx = sign * normal[:,0]
                ny = normal[:,1]
                nz = normal[:,2]
                lateral = nx*np.cos(theta) - nz*np.sin(theta)
                along = nx*np.sin(theta) + nz*np.cos(theta)
                derivative = np.zeros((len(f),3))
                for m in range(i+1):
                    u = a[:,m+1]-a[:,m]
                    station = (s if m==i else 1.)
                    forward_m = station*(u[:,0]*sign*np.sin(theta)+u[:,2]*np.cos(theta))
                    derivative[:,0] += forward_m*lateral
                    rot = -forward_m*ny + station*u[:,1]*along
                    derivative[:,1] += rot
                    derivative[:,2] += rot*(0.,1.,1.+COUPLE[k%5])[m]
                return derivative

            def push(f,k,i,s,normal,penetration):
                derivative = gradient(f,k,i,s,normal)
                denominator = np.sum(derivative**2,axis=1)+55.
                changes[f,k] += derivative*(penetration/denominator)[:,None]
                count[f,k] += 1

            for k in range(10):
                sign = -1 if k<5 else 1
                air = self.source[:,k] < 0
                for j in (2,3):
                    gap,axis = self.obstacle(k,j)
                    if j == 3:
                        height[:,k] = gap
                    at = np.flatnonzero(air & (gap > -14.))
                    if len(at):
                        jac = gradient(at,k,j-1,np.ones(len(at)),axis[at])
                        planes.append((at,k,jac,gap[at]))
                if run < 5:
                    for j in (1,2,3):
                        gap = RADIUS[k%5,j]+.6 - sign*(self.joint[:,k,j,0]-guide)
                        at = np.flatnonzero(air & (gap>0.) & (left<right))
                        if len(at):
                            push(at,k,j-1,np.ones(len(at)),np.tile([sign,0.,0.],(len(at),1)),gap[at])
            # For the four fingers, choose a side of each neighbour in
            # the palm frame before resolving the curved surfaces. Two
            # fingertips can be well apart yet have traded places in
            # flight. Distance alone then pushes them farther across.
            # Exclude the opposed thumb, which really does pass under.
            for k in (1,2,3,6,7,8):
                turn = self.palm[:,k//5,3]/ANGLE
                side = (1 if k>=5 else -1)*np.cos(turn)
                across = np.column_stack((side,np.zeros_like(turn),-np.sin(turn)))
                delta = self.joint[:,k+1]-self.joint[:,k]
                distance = np.einsum("ijk,ik->ij",delta,across)
                for j,width in ((1,13.),(2,9.),(3,6.)):
                    at = np.flatnonzero(distance[:,j]<width)
                    if not len(at):
                        continue
                    gap = width-distance[at,j]
                    freedom = np.maximum(.025,self.free[at,k]+self.free[at,k+1])
                    for digit,sign in ((k,-1.),(k+1,1.)):
                        push(at,digit,j-1,np.ones(len(at)),sign*across[at],
                             gap*self.free[at,digit]/freedom)
            for f,k,h,i,j,s,t,n,gap in self.between():
                movable1 = self.free[f,k]
                movable2 = self.free[f,h]
                total = movable1 + movable2
                first = movable1/np.maximum(.025,total)
                second = movable2/np.maximum(.025,total)
                push(f,k,i,s,n,(gap+.7)*first)
                push(f,h,j,t,-n,(gap+.7)*second)
                worst = np.argmax(gap)
                u = f[worst]
                violations.append((gap[worst],self.t[u],k,h,i,j,self.source[u,k],
                                   self.source[u,h],sum(gap>3.),sum((gap>3.)&(total==0.))))
            if run in (0,passes):
                print("pass",run,"pad conflicts > 2mm",int(np.sum(height>2.)),
                      "peak mm", round(float(np.max(height)),2),"deep pairs",sum(r[-2] for r in violations),
                      "pinned pairs",sum(r[-1] for r in violations))
                for gap,t,k,h,i,j,a,b,*_ in sorted(violations,reverse=True)[:6]:
                    print(f"  {gap:.2f} mm at {t:.3f}: {k}.{i} {h}.{j}, strokes {a}/{b}")
            if run == passes:
                break
            # Project rapid transfers in space as well as time. Pull each
            # end towards its neighbour in proportion to its freedom. A
            # hard change from one side of a finger to the other is not
            # a route, even if both samples are individually clear.
            for k in range(10):
                path = self.joint[:,k,3]
                delta = np.diff(path,axis=0)
                travel = np.linalg.norm(delta,axis=1)
                allowance = 2200/self.rate
                at = np.flatnonzero(travel>allowance)
                if len(at):
                    n = delta[at]/travel[at,None]
                    total = self.free[at,k]+self.free[at+1,k]
                    for f,sign in ((at,1.),(at+1,-1.)):
                        amount = self.free[f,k]/np.maximum(.025,total)
                        push(f,k,2,np.ones(len(at)),n*sign,(travel[at]-allowance)*amount)
            # Spread a correction over neighbouring flight samples only.
            # A correction cannot displace an engaged fingertip.
            correction = changes/np.maximum(1.,count)[:,:,None]
            sigma = self.rate*(.026 if run < 3 else .014 if run < 9 else .008)
            if run < passes-8:
                correction = gaussian_filter1d(correction,sigma,axis=0,mode="nearest")
                carry = gaussian_filter1d(self.angle,.016*self.rate,axis=0,mode="nearest")
                correction += (.42 if run < 9 else .18)*(carry-self.angle)
            else:
                correction = gaussian_filter1d(correction,.005*self.rate,axis=0,mode="nearest")
                correction[1:-1] += .125*np.diff(self.angle,n=2,axis=0)
            step = np.clip(correction,-.17,.17)*self.free[:,:,None]
            # Project the actual step onto the separating half-spaces of
            # the keyboard. Revisit the curved constraints next iteration.
            for at,k,jac,gap in planes:
                size = np.einsum("ij,ij->i",jac,jac)
                err = gap + .48*self.free[at,k] - np.einsum("ij,ij->i",jac,step[at,k])
                step[at,k] += jac*np.clip(err/(size+5.),0.,.006)[:,None]
            self.angle += step
            self.angle -= np.deg2rad(self.limits())*(self.source<0)[:,:,None]
            for k in range(10):
                self.position(k)

    def refine(self, rounds, *, polish=False):
        """Rehearse tight transfers jointly instead of choosing a side
        independently at each time. The unknowns are free joints only.
        Keep all sounding fingers and the wrist at their measured poses.
        """
        dt = self.rate/120.
        speed = 2.15  # m/s, preference on the way between keys
        clearance_weight = dt if polish else 1.
        bad = np.zeros_like(self.source,dtype=bool)
        for f,k,h,*_,gap in self.between():
            for a in (k,h):
                bad[f[gap>(.72 if polish else 1.7)],a] = True
        for k in range(10):
            bad[:,k] |= np.maximum(self.clearance(k,2),self.clearance(k,3))>.95
        bad &= self.source<0
        v = np.linalg.norm(np.diff(self.joint[:,:,3],axis=0),axis=-1)
        fast = v*self.rate>speed*1000
        bad[1:] |= fast
        bad[:-1] |= fast
        change = maximum_filter1d(bad,int(.150*self.rate)+1,axis=0) & (self.source<0)
        if not change.any():
            return
        # Keep two neighbours on either side for bending energy. Exclude
        # differences across disjoint spans from the time derivative.
        rows = np.flatnonzero(maximum_filter1d(change.any(axis=1),5))
        p = copy(self)
        for attr in ("t","source","palm","angle","keys","joint"):
            setattr(p,attr,getattr(self,attr)[rows])
        movable = change[rows]
        columns = np.full(p.angle.shape,-1,int)
        n = int(movable.sum()*3)
        columns[movable] = np.arange(n).reshape(-1,3)
        first = p.angle.copy()
        angular = sparse.eye(n,format="csr")
        # Millimetre-equivalent stiffness of the motor preference and
        # the acceleration penalty. These costs apply to free motion.
        line = np.flatnonzero(np.diff(rows)==1)
        smooth = []
        # Resolve which side to pass on with a smooth path first. Then
        # give the contact constraints more weight on that same path.
        for order,weight in ((1,1.5*dt),(2,6.*dt**2/clearance_weight)):
            k = np.arange(10)
            ix = np.flatnonzero(rows[order:]-rows[:-order]==order)
            stencil = np.diff(np.eye(order+1),n=order,axis=0)[0]
            j = ((ix[:,None,None]+np.arange(order+1)[None,None,:])*10+k[None,:,None])
            j = (j[:,:,None,:]*3+np.arange(3)[None,None,:,None]).reshape(-1,order+1)
            j = j[np.any(columns.ravel()[j]>=0,axis=1)]
            m = sparse.csr_matrix((np.tile(stencil*weight,len(j)),
                                   (np.repeat(np.arange(len(j)),order+1),j.ravel())),
                                  shape=(len(j),p.angle.size))
            smooth.append((m,m[:,columns.ravel()>=0]))
        lo = np.tile(np.stack([LOW,UP,np.zeros(5)],axis=1),(2,1))
        hi = np.tile(np.stack([HIGH,DOWN,BEND],axis=1),(2,1))
        lower = np.broadcast_to(lo,p.angle.shape)[movable].ravel()
        upper = np.broadcast_to(hi,p.angle.shape)[movable].ravel()
        for iteration in range(rounds):
            # Stencil columns of the station Jacobians in mm/radian.
            jac = np.empty((*p.joint.shape,3))
            for k in range(10):
                for j,e in enumerate(np.eye(3)*1.e-5):
                    moved = forward(p.palm[:,k//5],k%5,p.angle[:,k]+e,-1 if k<5 else 1)
                    jac[:,k,:,:,j] = (moved-p.joint[:,k])*1.e5
            values,indices,coeff = [],[],[]
            def constraint(error, scale, *terms):
                ids, slopes = zip(*terms)
                col = np.column_stack(ids)
                valid = np.any(col>=0,axis=1) & (error>-2.)
                if valid.any():
                    weight = np.clip(1.+error[valid]*.5,0.,1.)*scale
                    values.append(np.maximum(error[valid],0.)*weight)
                    indices.append(col[valid])
                    coeff.append(np.column_stack(slopes)[valid]*weight[:,None])

            def plane(f,k,j,n):
                return columns[f,k],np.einsum("ijk,ij->ik",jac[f,k,j],n)

            def touch(f,k,j,s,n):
                q = jac[f,k,j]+s[:,None,None]*(jac[f,k,j+1]-jac[f,k,j])
                return columns[f,k],np.einsum("ijk,ij->ik",q,n)

            for k in range(10):
                for j in (2,3):
                    gap,axis = p.obstacle(k,j)
                    f = np.flatnonzero(movable[:,k] & (gap>-2.2))
                    constraint(gap[f]+.15,3.*clearance_weight,plane(f,k,j,axis[f]))
                for j,mass in ((2,.55),(3,1.)):
                    delta = p.joint[line+1,k,j]-p.joint[line,k,j]
                    size = np.linalg.norm(delta,axis=1)
                    f = np.flatnonzero(size>speed*1000/p.rate)
                    d = delta[f]/size[f,None]
                    constraint(size[f]-speed*1000/p.rate,1.24*dt*mass,
                               plane(line[f],k,j,d),plane(line[f]+1,k,j,-d))
            for f,k,h,i,j,s,t,norm,gap in p.between(2.):
                constraint(gap,1.9*clearance_weight,touch(f,k,i,s,norm),touch(f,h,j,t,-norm))
            reg = 2.8
            mats = [angular*reg]
            goals = [(first[movable]-p.angle[movable]).ravel()*reg]
            for m,z in smooth:
                mats.append(z)
                goals.append(-(m@p.angle.ravel()))
            if values:
                r = np.repeat(np.arange(sum(map(len,values))),
                              np.concatenate([np.full(len(c),c.shape[1]) for c in indices]))
                c = np.concatenate([z.ravel() for z in indices])
                x = np.concatenate([z.ravel() for z in coeff])
                ok = c>=0
                mats.append(sparse.csr_matrix((x[ok],(r[ok],c[ok])),shape=(sum(map(len,values)),n)))
                goals.extend(values)
            A = sparse.vstack(mats,format="csr")
            b = np.concatenate(goals)
            H = (A.T@A+angular*1400.).tocsc()
            drive = A.T@b
            step = spsolve(H,drive)
            if polish:
                # A saturated joint cannot keep taking a share of the
                # correction. Redirect it to the other free joints.
                angles = p.angle[movable].ravel()
                stuck = ((angles<=lower) & (step<0) | (angles>=upper) & (step>0))
                if stuck.any():
                    step[stuck] = 0.
                    step[~stuck] = spsolve(H[~stuck][:,~stuck],drive[~stuck])
            p.angle[movable] += .51*np.clip(step.reshape(-1,3),-.058,.058)
            p.angle[movable] = np.clip(p.angle,lo,hi)[movable]
            for k in range(10):
                p.position(k)
        self.angle[rows] = p.angle
        self.joint[rows] = p.joint
        worst = sorted(((float(max(g)),k,h,p.t[f[np.argmax(g)]])
                        for f,k,h,*_,g in p.between()),reverse=True)
        print("refined",n,"angles, deepest overlap",worst[:3])

    def follow(self, coarse, rounds):
        """Check the free paths *between* display frames. Start at the
        interpolated rehearsal, then refine the tight transfers on this
        finer clock. Respect every loaded pose, including short contacts
        missed altogether by a coarser sampling.
        """
        t = self.t*coarse.rate
        i = np.minimum(t.astype(int),len(coarse.t)-1)
        j = np.minimum(i+1,len(coarse.t)-1)
        for k in range(10):
            free = np.flatnonzero(self.source[:,k]<0)
            a,b = i[free],j[free]
            self.angle[free,k] = (coarse.angle[a,k]
                +(t[free]-a)[:,None]*(coarse.angle[b,k]-coarse.angle[a,k]))
            self.position(k)
        if not rounds:
            return
        self.keybed()
        self.refine(rounds)
        self.refine(rounds,polish=True)
        self.route()

    def route(self):
        """Try the other side when a local solve has trapped two fingers.

        Compare free poses by skin interference, key penetration, end
        speed and acceleration. The first proposal is the current pose.
        """
        bad = np.zeros_like(self.source,dtype=bool)
        for f,k,h,*_,gap in self.between():
            bad[f[gap>.9],k] = True
            bad[f[gap>.9],h] = True
        for k in range(10):
            bad[:,k] |= np.maximum(self.clearance(k,2),self.clearance(k,3))>.85
        bad &= self.source<0
        # Keep both ends of the candidate flight attached.
        bad = maximum_filter1d(bad,7,axis=0) & (self.source<0)
        bad[[0,-1]] = False
        span = np.array([0.,-1.,1.,-2.,2.,-4.,4.])
        grid = np.stack(np.meshgrid(span,span,span),axis=-1).reshape(-1,3)
        for run,step in enumerate((.067,.086,.04,.019,.022,.011,.006)):
            for k in (range(10) if run%2==0 else reversed(range(10))):
                d = k%5
                for parity in (0,1):
                    ix = np.flatnonzero(bad[:,k])
                    ix = ix[ix%2==parity]
                    if not len(ix):
                        continue
                    # Independent trials at each frame. Duplicate no long
                    # trace, only the neighbourhood being tested.
                    p = copy(self)
                    f = np.repeat(ix,len(grid))
                    p.source,p.joint,p.keys = self.source[f],self.joint[f],self.keys[f]
                    theta = self.angle[f,k]+np.tile(grid*step,(len(ix),1))
                    theta = np.clip(theta,[LOW[d],UP[d],0.],[HIGH[d],DOWN[d],BEND[d]])
                    x = forward(self.palm[f,k//5],d,theta,-1 if k<5 else 1)
                    p.joint[:,k] = x
                    collision = np.maximum(0.,np.maximum(p.clearance(k,2),p.clearance(k,3)))
                    for j,*_,gap in p.between(only=k):
                        collision[j] = np.maximum(collision[j],gap)
                    a = self.joint[f-1,k,1:]-x[:,1:]
                    b = self.joint[f+1,k,1:]-x[:,1:]
                    speed = np.maximum(np.linalg.norm(a,axis=2),np.linalg.norm(b,axis=2)).max(axis=1)
                    cost = ((1.+.48*run)*collision**2 + .35*np.maximum(0.,speed-2550/self.rate)**2
                            + .00034*np.sum((a+b)**2,axis=(1,2)))
                    pick = cost.reshape(-1,len(grid)).argmin(axis=1)+np.arange(len(ix))*len(grid)
                    self.joint[ix,k] = x[pick]
                    self.angle[ix,k] = theta[pick]

    def report(self):
        err = np.abs(self.distance)
        over = np.abs(self.limits()).max(axis=-1)
        contact = self.source >= 0
        for data, threshold, unit in ((err,.05,"reach (mm)"),(over,.25,"joints (deg)")):
            x = np.where(contact, data, 0.).max(axis=1)
            ids = np.unique(self.source[(data>threshold) & contact])
            print(unit, "max", round(x.max(),3), "attacks", len(ids),
                  [self.choice[i]["id"] for i in ids[:20]])
        v = np.linalg.norm(np.diff(self.joint[:,:,-1],axis=0),axis=-1)*.001*self.rate
        print("speed m/s", np.round(np.percentile(v,[90,99,99.9,100]),2))
        t, k = np.unravel_index(v.argmax(),v.shape)
        print("fastest", round(self.t[t],3),k)
        print("in flight",round(np.max(np.where(contact,0.,over)),2))

    def save(self, path):
        # Preserve angles, not a disconnected set of animated positions.
        if not np.isfinite(self.angle).all() or not np.isfinite(self.palm).all():
            raise ValueError("nonfinite hand trajectory")
        with path.open("xb") as f:
            np.savez(f, rate=self.rate, palm=self.palm.astype("<f4"),
                     angle=self.angle.astype("<f4"), source=self.source, work=self.work)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan",type=Path)
    cli.add_argument("action",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--rate",type=int,default=480)
    cli.add_argument("--seconds",type=float,default=579.45)
    cli.add_argument("--passes",type=int,default=28)
    cli.add_argument("--refine",type=int,default=40)
    args = cli.parse_args()
    player = Player(args.plan, Action(args.action), args.seconds, min(args.rate,120))
    player.avoid(args.passes)
    if args.refine:
        player.refine(args.refine)
        player.route()
    if args.rate > player.rate:
        dense = Player(args.plan, player.action, args.seconds, args.rate)
        dense.follow(player,args.refine)
        player = dense
    player.report()
    player.save(args.out)
