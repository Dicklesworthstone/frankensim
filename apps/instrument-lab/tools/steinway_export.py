#!/usr/bin/env python3
"""Page a continuous Model D performance. Never restart a solve at a page.

The 48 kHz sample number is the shared address for the lever, escapement,
hammer, soundboard and receivers. All audio tracks use the same Pa per
full scale. The only quantization of sound is the final lossless PCM export.
"""
import argparse
import csv
import io
import json
import struct
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import sparse
from scipy.sparse.linalg import splu

from steinway_alloy import board_mesh, wire_geometry
from steinway_fingering import BLACK, key_x
from steinway_posture import ROOT, LENGTH, COUPLE, PULP, ANGLE
from steinway_hands import RADIUS
from steinway_trace import Take, Action, HZ, LIMB, FPS, STEP

PAGE = 4*HZ
PHRASE = Path(__file__).resolve().parents[3]/"data/instruments/phrases"
# Maximum absolute physical magnitudes. Store signed numbers, round once,
# never saturate. Action order agrees with concert_action::save.
PAD = np.array([.032,4.,.024,4.,128.,.002,.006,.001,320.,160.,1.])


class Packet:
    """A small aligned directory followed by typed arrays, little endian."""
    def __init__(self, **metadata):
        self.meta = dict(metadata,fields={})
        self.data = bytearray()

    def add(self, name, values, fmt="<f4", scale=None):
        a = np.asarray(values)
        if name in self.meta["fields"] or not np.isfinite(a).all():
            raise ValueError(f"bad field {name}")
        if scale is not None:
            a = np.rint(a*32767/np.asarray(scale))
            if a.size and np.max(abs(a))>32767:
                raise ValueError(f"range exceeded in {name}")
            fmt = "<i2"
        self.meta["fields"][name] = [len(self.data),a.size,fmt]
        self.data.extend(np.asarray(a,dtype=fmt).tobytes())
        self.data.extend(bytes(-len(self.data)%4))

    def write(self, path):
        b = json.dumps(self.meta,ensure_ascii=True,allow_nan=False,separators=(",",":")).encode()
        b += b" "*(-len(b)%4)
        with path.open("xb") as f:
            f.write(struct.pack("<4sI",b"D274",len(b)))
            f.write(b)
            f.write(self.data)


def sides(elem, count):
    """Every side of a triangle mesh once, and the number of its middle in each
    triangle (sides 01, 12, 20), counted on from the corners."""
    ends = np.sort(np.concatenate((elem[:,:2],elem[:,1:],elem[:,[2,0]])),axis=1)
    pairs,which = np.unique(ends,axis=0,return_inverse=True)
    return pairs,count+which.reshape(3,-1).T


def nodal_shapes(points, elem, weights, values):
    """The cells to draw and every shape at their corners, from samples inside.

    `values` is cells x samples x shapes, `weights` the samples' barycentric
    coordinates, the same in every cell. Straight-sided linear cells return
    their own nodes. Otherwise the shapes are quadratic on every cell cut in
    four, the mesh of the upper modes (the lower ones are quadratic on the
    whole cell and so on its quarters). Recover that field at its corners and
    middles and keep the corners: the numbered nodes, then the middle of each
    numbered side. Three samples a quarter leave one pattern of the whole mesh
    free. It has a kink in the middle of every side, so ask for none there.
    """
    limit = np.max(abs(values))*1.e-5
    local = np.linalg.pinv(weights)@values
    shapes = np.zeros((len(points),values.shape[2]))
    np.add.at(shapes, elem.ravel(),local.reshape(-1,values.shape[2]))
    shapes /= np.bincount(elem.ravel())[:,None]
    if np.max(abs(weights@shapes[elem]-values)) <= limit:
        return points,elem,shapes
    pairs,middle = sides(elem,len(points))
    corners = np.vstack((points,points[pairs].mean(axis=1)))
    (a,b,c),(d,e,f) = elem.T,middle.T
    quarters = np.stack((a,d,f,d,b,e,f,e,c,d,e,f),axis=1).reshape(-1,3)
    halves,inner = sides(quarters,len(corners))
    six = np.column_stack((quarters,inner)).reshape(len(elem),4,6)
    part = np.where((weights>.5).any(axis=1),weights.argmax(axis=1),3)
    own = np.array([np.where(np.arange(3)==k,2*w-1,2*w) if k<3 else 1-2*w[[2,0,1]]
                    for k,w in zip(part,weights)])
    x,y,z = own.T
    basis = np.column_stack((x*(2*x-1),y*(2*y-1),z*(2*z-1),4*x*y,4*y*z,4*z*x))
    count,rows = len(corners)+len(halves),len(elem)*len(weights)
    field = sparse.csr_matrix((np.tile(basis.ravel(),len(elem)),
        (np.repeat(np.arange(rows),6),six[:,part].ravel())),(rows,count))
    # The change of slope where the two halves of a numbered side meet.
    mid = len(points)+np.arange(len(pairs))
    number = halves@(len(corners),1)
    half = len(corners)+np.searchsorted(number,pairs*len(corners)+mid[:,None])
    kink = sparse.csr_matrix((np.tile((6.,1.,1.,-4.,-4.),len(pairs)),
        (np.repeat(np.arange(len(pairs)),5),
         np.column_stack((mid,pairs,half)).ravel())),(len(pairs),count))
    flat = values.reshape(rows,-1).astype(float)
    solve = splu((field.T@field+1.e-8*(kink.T@kink)).tocsc())
    shapes = solve.solve(field.T@flat)
    misfit = np.max(abs(field@shapes-flat))
    if not misfit <= limit:
        raise ValueError(f"shapes are neither linear nor quadratic on these cells: {misfit}")
    return corners,quarters,shapes[:len(corners)]


def mesh(meta, take, geometry, scale):
    """The board as the solver bent it, on the mesh it was solved on."""
    points,elem,beams,names,seat,thickness = board_mesh(geometry)
    tri = points[elem]
    samples = take.surface.reshape(len(tri),-1,4+take.r)
    # Same quadrature pattern in each element. Pick the largest triangle
    # to avoid subtracting nearly equal 32-bit numbers at the narrow rim.
    i = samples[:,0,3].argmax()
    matrix = np.column_stack((tri[i],np.ones(3)))
    weights = np.column_stack((samples[i,:,:2],np.ones(samples.shape[1])))@np.linalg.inv(matrix)
    if np.max(abs(weights@tri-samples[:,:,:2]))>3.e-6:
        raise ValueError("acoustic points belong to a different board")
    nodes,cells,shapes = nodal_shapes(points,elem,weights,samples[:,:,4:])
    meta.add("nodes",nodes)
    # Display both faces about the FE midplane. Share the area-weighted
    # thickness at a corner so adjacent panels meet along the full edge.
    drawn = nodes[cells]
    area = np.abs(np.linalg.det(drawn[:,1:]-drawn[:,:1]))/2
    thickness = np.repeat(thickness,len(cells)//len(elem))
    if not np.all((thickness>0)&(area>0)):
        raise ValueError("nonpositive plate cell")
    weights = np.bincount(cells.ravel(),np.repeat(area,3))
    meta.add("thickness",np.bincount(cells.ravel(),np.repeat(area*thickness,3))/weights)
    meta.add("triangles",cells,"<u2")
    meta.add("beams",[[*b,names[j]] for j,b in enumerate(beams)])
    # A stepped cap puts the underside of every string on one of two
    # planes. Older, tapered equivalent beams lack a physical cap datum.
    caps = np.unique(np.round([z+h/2 for j,(_,_,_,h,z) in enumerate(beams)
                               if names[j]==1],9))
    if len(caps)==2:
        meta.meta["planes"] = caps.tolist()
    q = np.max(abs(shapes),axis=0)
    meta.add("normal",q)
    meta.add("modes",take.modes[:,:2])
    # A step of 1/127 of each shape is .4 mm where the view bends the board
    # by 50 mm. Hundreds of shapes would double the first download otherwise.
    meta.add("shape",np.rint(shapes*127/q),"|i1")
    strings = []
    with scale.open() as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        for a in rows:
            key = int(a["midi"])
            i,w = seat[key]
            if key!=len(strings)+21:
                raise ValueError("unordered courses")
            # The view shows a course's width: the mean step between its strings.
            cents = [float(c) for c in a["detune_cents"].split()]
            step = (max(cents)-min(cents))/max(1,len(cents)-1)
            strings.append([key_x(key),int(key%12 in BLACK),*(w@tri[i]),
                            *[float(a[n]) for n in ["unison","length_m","linear_density_kg_m",
                            "tension_n","flexural_rigidity_nm2","strike_fraction","hammer_mass_kg",
                            "duplex_length_m"]],step])
    if len(strings)!=88:
        raise ValueError("incomplete course table")
    meta.add("courses",strings)
    # Both builds keep the drawn core radius and wrap wire diameter.
    # Linear density includes the helical path and changes with the metal.
    section = wire_geometry()
    meta.add("sections",[section[k] for k in range(21,109)])
    print("FE nodes",len(points),"elements",len(tri),"drawn as",len(nodes),"and",len(cells))


def landings(notes, choices):
    """Refuse a plan whose key points are not those of the solved strokes.

    The fitted wrists move the landing points of the first fingering. The
    key action keeps the lever arm it was solved with, which gives back the
    depth of the fingertip on the key: arm = (246 - z)/226, both in mm.
    """
    depth = 246.-226.*np.asarray(notes["arm"],float)
    gap = np.abs(depth-[v["z"] for v in choices])
    if not np.all(gap<.01):
        raise ValueError(f"the action was solved with other landing points: {np.sum(gap>=.01)} "
                         f"of {len(gap)} strokes, up to {gap.max():.1f} mm")


def score(meta, plan, action, count):
    choices = json.loads((plan/"fingers.json").read_text())
    with (PHRASE/"op58-score.tsv").open() as f:
        bars = {r["id"]:int(r["bar"]) for r in csv.DictReader(f,delimiter="\t")}
    ticks, notes, ids, hits = [],[],[],{}
    if len(choices)!=len(action.notes):
        raise ValueError("mismatched hands")
    landings(action.notes,choices)
    for i,(a,v) in enumerate(zip(action.notes,choices,strict=True)):
        if a["key"]!=v["key"] or a["digit"]!=v["digit"]:
            raise ValueError("mismatched hands")
        if a["start"]>=count:
            continue
        touch = np.flatnonzero(action[i][:,4]>0)
        last = a["start"] + (touch[-1]+1)*LIMB
        pressed = np.flatnonzero(action[i][:,2]>=.0045)
        off = a["start"] + (pressed[-1]+1)*LIMB
        ticks.append([a["start"],a["launch"],last,off,a["end"]])
        notes.append([a["key"],a["digit"]*(1 if v["hand"]=="R" else -1),
                      bars[v["id"].split(".")[0]],v["x"],v["z"],a["hammer_m_s"],
                      a["peak_n"],a["hammer_j"],a["work_j"],a["jacobian"]])
        hits[int(a["launch"]),int(a["key"])] = len(ids)
        ids.append(i)
    meta.add("ticks",ticks,"<u4")
    meta.add("notes",notes)
    return np.array(ticks),np.array(ids),hits


def movement(page, action, left, data, ids, ticks, start, stop, dry):
    stride = int(data["rate"])//FPS
    first, end = page.meta["first"]*stride,page.meta["end"]*stride
    page.add("wrist",data["palm"][first:end],scale=[800.,128.,96.,64.])
    page.add("joint",data["angle"][first:end],scale=np.pi)
    # At the instant of contact use the 2 kHz trajectory. Samples at
    # each end are kept for inspection even if a stroke crosses a seam.
    timing, traces, offset = [],[],0
    for i in np.flatnonzero((ticks[:,0]<stop)&(ticks[:,4]>start)):
        x = action[ids[i]]
        timing.append([i,offset,len(x)])
        traces.append(x)
        offset += len(x)
    page.add("held",timing,"<u4")
    page.add("limb",np.concatenate(traces) if traces else [],scale=PAD if traces else None,
             fmt="<i2")
    # Each foot is a continuous trace, including the rests.
    for name,limb in (("foot",None if dry else action),("left",left)):
        x = np.zeros(((stop-start+LIMB-1)//LIMB,11))
        if limb is not None:
            q = limb[-1][start//LIMB:start//LIMB+len(x)]
            x[:len(q)] = q
        elif name=="left":
            continue
        page.add(name,x,scale=PAD)


def strike(page, take, ids, hits, start, stop):
    # Preserve every integration step through all contacts including
    # re-contacts. In the free return keep one sample in twelve.
    ix, values, cursor = [],[],0
    for blow in take.blows(start-HZ//2,stop+HZ//2):
        key = int(blow["key"][0])
        at = int(blow["sample"][0])
        if at>=stop or int(blow["sample"][-1])<start:
            continue
        if (at,key) not in hits or not np.all(np.diff(blow["sample"])==1):
            raise ValueError("flight and key clock disagree")
        i = hits[at,key]
        if abs(blow["speed"][0]-ids[i])>.05:
            raise ValueError(f"launch speed does not match for note {i}")
        contact = np.flatnonzero(np.max(blow["force"],axis=1)>0)
        limit = min(len(blow),int(contact[-1])+24) if len(contact) else len(blow)
        sample = np.r_[np.arange(limit),np.arange(limit,len(blow),12)]
        # The last probe is the caught hammer. Preserve it even when
        # the final free-flight interval is shorter than twelve samples.
        if sample[-1]!=len(blow)-1:
            sample = np.append(sample,len(blow)-1)
        y = blow[sample]
        peak = int(np.argmax(np.sum(y["force"],axis=1)))
        ix.append([i,cursor,len(y),limit,len(blow),peak])
        values.append(np.column_stack([y[k] for k in ("crown","speed","jack","bridge",
                                       "bridge_rate","reaction","force","wire","elastic")]))
        cursor += len(y)
    page.add("blows",ix,"<u4")
    a = np.concatenate(values) if values else np.zeros((0,15))
    scale = np.maximum(1.e-16,np.max(np.abs(a),axis=0,initial=0.))
    page.add("hammerScale",scale)
    page.add("hammer",a,scale=scale)


def instrument(page, take):
    first,end = page.meta["first"],page.meta["end"]
    pos, energy, index, strings = [],[],[],[]
    # All 88 energy cells, plus the twelve highest energy string shapes
    # at each sample. The string snapshot is member zero of each course.
    for frame in range(first,end):
        ledger, q, active = take.frame(frame)
        energy.append(ledger)
        pos.append(q)
        row = np.zeros(88)
        row[active[:,0].astype(int)-21] = active[:,5]
        index.append(row)
        bright = active[np.argsort(-active[:,5],kind="stable")[:12]]
        u = np.zeros((12,2+take.stations))
        u[:len(bright),:2] = bright[:,[0,8]]
        u[:len(bright),2:] = bright[:,9:]
        strings.append(u)
    page.add("ledger",energy)
    if take.guides is not None:
        # Keep the seated part of a pedal change. The first 0.8 mm
        # unloads the facing. Reserve room for future larger strokes.
        page.add("guides",take.guides[first:end],scale=.008)
    page.add("energy",np.sqrt(np.maximum(index,0.)),scale=2.)
    page.add("strings",np.array(strings)[:,:,:2])
    motion = np.array(strings)[:,:,2:]
    mm = np.maximum(1.e-14,np.max(abs(motion),axis=2))
    page.add("amplitude",mm)
    page.add("wire",np.rint(motion*127/mm[:,:,None]),"|i1")
    q = np.asarray(pos)
    # One scale for every shape: they are seen as one deflected surface, and
    # hundreds of shapes too small to see then cost little in the page.
    peak = np.full(take.r,np.maximum(np.max(abs(q)),1.e-14))
    page.add("qMax",peak)
    page.add("q",q,scale=peak)
    # Generalized speed, and from it the modal power.
    rms = take.speeds(first,end)
    peak = np.full(take.r,np.maximum(np.max(rms),1.e-14))
    page.add("vMax",peak)
    page.add("vRms",rms,scale=peak)


def emit_audio(out, name, track, count, pa):
    """Allow another matched room receiver to arrive after the dynamics."""
    if len(track)!=count or (name!="direct" and track.shape!=(count,2)):
        raise ValueError(f"wrong length or channel count for {name}")
    for i,lo in enumerate(range(0,count,PAGE)):
        block = track[lo:lo+PAGE]
        if not np.isfinite(block).all() or abs(block).max()>=pa:
            raise ValueError(f"invalid pressure at {name}, sample block {lo}")
        # Keep the encoder's seeks and small writes local on network volumes.
        encoded = io.BytesIO()
        sf.write(encoded,block/pa,HZ,format="FLAC",subtype="PCM_16")
        with (out/f"{name}{i}.flac").open("xb") as f:
            f.write(encoded.getbuffer())


def export(args):
    take = Take(args.take)
    action = Action(args.action)
    left = Action(args.left) if args.left else None
    count = len(take.mic)
    data = dict(np.load(args.hands))
    rate = int(data["rate"])
    if rate<FPS or rate%FPS or HZ%rate or data["rate"]!=rate:
        raise ValueError("hand rate must divide the audio clock and align with the field frames")
    rows = take.frames*(rate//FPS)
    if min(len(data["palm"]),len(data["angle"]))<rows:
        raise ValueError("incomplete hand trajectory")
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    if str(args.pressure)=="-":
        pressure = None
    elif args.pressure.suffix==".f32":
        pressure = np.memmap(args.pressure,mode="r",dtype="<f4").reshape(-1,2)
    else:
        pressure,fs = sf.read(args.pressure)
        if fs!=HZ:
            raise ValueError("need native rate")
        pressure *= args.pa
    tracks = {} if pressure is None else {"hall":pressure}
    for name in ("bench","row"):
        path = getattr(args,name)
        if path:
            tracks[name] = np.memmap(path,mode="r",dtype="<f4").reshape(-1,2)
    if any(track.shape!=(count,2) for track in tracks.values()):
        raise ValueError("need stereo for every native frame at each room receiver")
    tracks["direct"] = take.mic
    peak = 0.
    for name,track in tracks.items():
        for lo in range(0,count,PAGE):
            block = track[lo:lo+PAGE]
            if not np.isfinite(block).all():
                raise ValueError(f"invalid pressure at {name}, sample block {lo}")
            peak = max(peak,float(abs(block).max()))
    if not peak<args.pa:
        raise ValueError(f"peak {peak} Pa exceeds full scale")
    meta = Packet(samples=count,hz=HZ,frames=take.frames,step=STEP,limbStep=LIMB,handStep=HZ//rate,
                  page=PAGE,pa=args.pa,peak=peak,stations=take.stations,rank=take.r,
                  padScale=PAD.tolist(),root=ROOT.tolist(),length=LENGTH.tolist(),
                  bend=COUPLE.tolist(),pulp=PULP.tolist(),radii=RADIUS.tolist(),
                  wristArc=ANGLE,kind=args.kind,tracks=list(tracks),soft=left is not None)
    mesh(meta,take,args.board,args.scale)
    ticks,ids,hits = score(meta,args.plan,action,count)
    meta.add("envelope",np.maximum.reduceat(abs(take.mic) if pressure is None else abs(pressure).max(axis=1),
             np.arange(0,count,HZ//50)))
    meta.write(out/"model.d274")
    for name,track in tracks.items():
        emit_audio(out,name,track,count,args.pa)
    for i,lo in enumerate(range(0,count,PAGE)):
        hi = min(lo+PAGE,count)
        start,stop = max(0,lo-HZ//8),min(count,hi+HZ//8)
        page = Packet(start=start,stop=stop,first=start//STEP,
                      end=min(take.frames,1+(stop+STEP-1)//STEP))
        movement(page,action,left,data,ids,ticks,start,stop,args.kind=="dry")
        strike(page,take,action.notes["hammer_m_s"][ids],hits,start,stop)
        instrument(page,take)
        page.write(out/f"p{i}.d274")
        if i%10==0:
            print("page",i,"of",(count+PAGE-1)//PAGE,"peak Pa",peak,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("take","plan","action","hands","board","scale","pressure","out"):
        cli.add_argument(k,type=Path)
    cli.add_argument("--kind",choices=["grand","gold","dry"],default="grand")
    cli.add_argument("--pa",type=float,default=32.)
    cli.add_argument("--left",type=Path,help="the solved left foot, on the soft pedal")
    cli.add_argument("--bench",type=Path)
    cli.add_argument("--row",type=Path)
    export(cli.parse_args())
