#!/usr/bin/env python3
"""Two-sided baffled board radiation into a rectangular room with open lid.

The inputs are the signed FE shape table and generalized velocities, never
rendered audio. All numbers here use SI. +x goes from the bass hinge to the
treble curve, +y from the pianist to the tail, +z up. Receivers are specified
in this frame at the underside of the strings (the plate midplane is z=0).
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np
from scipy import fft, sparse

from room_boundary import air_propagation, cavity_paths, diffuse_wall, vented_panel
from steinway_trace import HZ, BoardTrace


@dataclass(frozen=True)
class Room:
    size: tuple
    origin: tuple  # position of (0,0,0) of the FE board in the cavity
    bare: float
    floor: float
    lining: tuple  # back, end and ceiling, fractional areas


# Three declared design studies, not reconstructions of the recording venue.
ROOMS = {
    "studio": Room((9.10, 13.20, 5.80), (2.60, 4.70, .77), .14, .09, (.48,.55,.42)),
    "salon": Room((14.00, 11.00, 6.40), (2.35, 4.10, .77), .12, .08, (.26,.32,.20)),
    "recital": Room((23.40, 16.10, 9.80), (3.90, 6.80, .77), .14, .16, (.36,.51,.29)),
}
# Spaced pairs. Left faces the treble from the audience.
MICS = {
    "rim": ((1.82,.17,.53), (1.82,.75,.53)),
    "bench": ((.56,-.88,.45), (.74,-.88,.45)),
    "row": ((4.90,.70,.58), (4.90,1.01,.58)),
    "direct": ((.675,1.,1.),),
}
HINGE = np.array([-.071,0.,.142])
OPENING = np.deg2rad(34.)
LID = np.array([-np.sin(OPENING),0.,np.cos(OPENING)])
# Lid plan form, right edge relative to the hinge vs y, including the lip.
PROFILE = np.array([[-.255,1.54],[.205,1.54],[.32,1.50],[.46,1.34],[.58,1.16],
                    [.74,1.055],[.92,1.011],[1.25,.961],[1.61,.915],[1.84,.877],
                    [1.97,.835],[2.07,.742],[2.128,.53],[2.146,.30],[2.14,.13]])
WAVE = 1024
CENTRE = np.array([.675, 1., 0.])


def air(take):
    gas = take.model["acousticGas"]
    if gas["temperatureK"] != 293.15 or gas["pressurePa"] != 101325:
        raise ValueError("all paths require the reference atmosphere")
    return gas["densityKgM3"],gas["soundSpeedMS"]


def boundaries(room, rho, c):
    a = diffuse_wall(room.bare)
    lo,hi = [vented_panel(HZ,WAVE,rho,c,depth=z) for z in (.009,.028)]
    b,e,t = room.lining
    back = (1-b)*a + b*lo
    end = (1-e)*a + e*hi
    top = (1-t)*a + t*.5*(lo+hi)
    return [(back,end),(back,back),(diffuse_wall(room.floor),top)]


def images(room, mic, order):
    size, origin = np.array(room.size), np.array(room.origin)
    p = origin + mic
    if np.any(p <= 0.) or np.any(p >= size):
        raise ValueError("receiver outside the room")
    ix = np.arange(-order,order+1)
    cells = np.stack(np.meshgrid(ix,ix,ix),axis=-1).reshape(-1,3)
    cells = cells[np.sum(abs(cells),axis=1) <= order]
    points = cells*size + np.where(cells%2,size-p,p) - origin
    order = np.argsort(np.linalg.norm(points-CENTRE,axis=1))
    return cells[order],points[order]


def paths(room, mic, rho, c, order):
    # Mirror the observation point in the lid for a one-bounce ray.
    cells, points = images(room,mic,order)
    walls = boundaries(room,rho,c)
    gas = air_propagation(HZ,WAVE,.65)
    flip = np.eye(3)-2*np.outer(LID,LID)
    for reflected in (False,True):
        below = (points-HINGE)@LID < 0
        mask = below if reflected else np.ones_like(below)
        point = points[mask]
        origin = CENTRE
        if reflected:
            origin = HINGE + (CENTRE-HINGE)@flip
        # Wall incidence and air loss evaluated on the patch-centre ray.
        # The phase and geometric spreading use each individual cell.
        delta = point-origin
        for i in range(0,len(point),96):
            s = slice(i,i+96)
            filt = cavity_paths(cells[mask][s],delta[s],walls,gas)
            if abs(filt[:,-16:]).max() > 1.e-7:
                raise ValueError("wave memory exceeds transform")
            for p,h in zip(point[s],filt):
                yield HINGE + (p-HINGE)@flip if reflected else p, reflected, h


@lru_cache(maxsize=16)
def cardinal(sub):
    # The delay bin is one of 'sub' fractional phases. Keep unit response
    # at DC. Relative time zero is at tap 12.
    x = np.arange(-12,13)[None,:]-np.arange(sub)[:,None]/sub
    sinc = np.sinc(x) * np.kaiser(25,8.)[None,:]
    return sinc / np.sum(sinc,axis=1,keepdims=True)


class Plate:
    def __init__(self, surface, rho, c):
        self.rho = rho
        self.c = c
        self.x,self.y,self.z = np.ascontiguousarray(surface[:,:3].T,dtype=float)
        self.area = np.asarray(surface[:,3],float)
        self.shapes = np.ascontiguousarray(surface[:,4:],dtype=float)
        self.cols = np.arange(len(self.area),dtype="i")
        self.from_lid = (self.x-HINGE[0])*LID[0]+(self.z-HINGE[2])*LID[2]

    def intercept(self,p):
        signed = (p-HINGE)@LID
        if signed <= 0.:
            return None
        u = self.from_lid/(self.from_lid-signed)
        y = self.y + u*(p[1]-self.y)
        plane_x = (self.x-HINGE[0]+u*(p[0]-self.x))/np.cos(OPENING)
        width = np.interp(y,PROFILE[:,0],PROFILE[:,1],left=-1.,right=-1.)
        return (plane_x>=0.) & (plane_x<=width)

    def ray(self,p,reflected,*,lid=True,sub=16):
        # The positive half-space radiates from the top, the negative
        # from the underside. Don't duplicate a ray at the lid.
        hit = self.intercept(p) if lid else None
        if reflected and (hit is None or not hit.any()):
            return None
        if not reflected and hit is not None and hit.all():
            return None
        d = np.sqrt((self.x-p[0])**2+(self.y-p[1])**2+(self.z-p[2])**2)
        scale = (1 if p[2]>0. else -1)*self.rho/(2*np.pi)
        weight = self.area*scale/d
        if hit is not None:
            weight[hit != reflected] = 0.
        delays = np.rint(d*(HZ*sub/self.c)).astype("i")
        start = int(delays.min()//sub)
        width = int(delays.max()//sub-start+1)
        # Factor the integral into a signed area sum at each delay
        # and a shared band-limited interpolation of those delayed sources.
        transfer = sparse.csr_matrix((weight,(delays-start*sub,self.cols)),
                                     shape=(width*sub,len(self.area)))
        grouped = (transfer@self.shapes).reshape(width,sub,-1)
        h = np.zeros((width+24,self.shapes.shape[1]))
        for j,col in enumerate(cardinal(sub).T):
            h[j:j+width] += col@grouped
        return start-12,h

    def response(self,room,mic,order,*,direct=False):
        if direct:
            start,m = self.ray(np.array(mic),False,lid=False,sub=256)
            return np.pad(m,((start,0),(0,0))),1
        result = np.zeros((2048,self.shapes.shape[1]))
        count = 0
        for p,refl,h in paths(room,mic,self.rho,self.c,order):
            ray = self.ray(p,refl,sub=32 if np.linalg.norm(p-CENTRE)<15 else 8)
            if ray is None:
                continue
            offset,m = ray
            size = len(m)+len(h)-1
            n = fft.next_fast_len(size,real=True)
            transfer = fft.rfft(m,n,axis=0)*fft.rfft(h,n)[:,None]
            if offset+size>len(result):
                result = np.pad(result,((0,offset+size-len(result)+4096),(0,0)))
            result[offset:offset+size] += fft.irfft(transfer,n,axis=0)[:size]
            count += 1
        return result[:np.flatnonzero(np.any(result!=0,axis=1))[-1]+1],count


def observe(velocity, kernels):
    # Overlap-save from signed modal velocities. The derivative of
    # the interpolated retarded potential gives the pressure in Pa.
    # A symmetric differentiator is centred at the native observer's
    # declared 80-sample numerical delay, common to every channel.
    h = np.arange(-64,65)
    deriv = np.zeros(len(h))
    nz = h != 0
    deriv[nz] = HZ * (-1.)**h[nz] / h[nz]
    deriv *= np.kaiser(len(h),9.)
    support = max(map(len,kernels))+len(h)+16
    n = 2**max(14,int(np.ceil(np.log2(2*support))))
    block = n - support
    w = fft.rfft(np.pad(deriv,(16,0)),n).astype(np.complex64)
    transfers = [fft.rfft(k.astype(np.float32),n,axis=0)*w[:,None] for k in kernels]
    out = np.empty((len(velocity),len(kernels)),np.float32)
    y = np.zeros((n,velocity.shape[1]),np.float32)
    for i in range(0,len(out),block):
        j = min(i+block,len(out))
        y.fill(0)
        lo = max(0,i-support)
        y[support+lo-i:support+j-i] = velocity[lo:j]
        f = fft.rfft(y,axis=0)
        for k,g in enumerate(transfers):
            spectrum = np.einsum("ij,ij->i",f,g)
            out[i:j,k] = fft.irfft(spectrum,n)[support:support+j-i]
    return out


def pair(take, name, room, order):
    plate = Plate(take.surface,*air(take))
    result = []
    for p in MICS[name]:
        t = monotonic()
        kernel,n = plate.response(ROOMS[room],p,order,direct=name=="direct")
        print(room,name,p,n,"rays",len(kernel),"samples",round(monotonic()-t,2),"s",flush=True)
        result.append(kernel)
    return result


def render(root, out, room, positions, order):
    take = BoardTrace(root)
    out.mkdir(parents=True,exist_ok=False)
    # The full velocity trace is over 10 GB. Each block and its forward
    # transform serve every seat. Each ear retains its own retarded kernel.
    channels = {}
    all_kernels = []
    start = monotonic()
    for name in dict.fromkeys(positions):
        kernels = pair(take,name,room,order)
        channels[name] = slice(len(all_kernels),len(all_kernels)+len(kernels))
        all_kernels.extend(kernels)
        with (out/(name+".npz")).open("xb") as f:
            np.savez(f,*kernels)
    signals = observe(take.velocity,all_kernels)
    for name,col in channels.items():
        pressure = signals[:,col]
        if not np.all(np.isfinite(pressure)):
            raise ValueError("nonfinite observer")
        if name == "direct":
            error = np.linalg.norm(pressure[:,0]-take.mic)/np.linalg.norm(take.mic)
            print("relative pressure residual at native receiver",error,flush=True)
        with (out/(name+".f32")).open("xb") as f:
            f.write(np.ascontiguousarray(pressure,dtype="<f4"))
        print(name,"peak Pa",abs(pressure).max(),"rms",np.std(pressure),
              "time",round(monotonic()-start,2),"s",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("take",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("room",choices=ROOMS)
    p.add_argument("--positions",nargs="+",choices=MICS,default=list(MICS))
    p.add_argument("--order",type=int,choices=range(0,30),default=10)
    a = p.parse_args()
    render(a.take,a.out,a.room,a.positions,a.order)
