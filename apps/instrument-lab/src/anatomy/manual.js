// Adult hands over a manual. Millimetres, +x to the player's right,
// +y away from the player, z up. Card order is fs_biomech::digit::DIM.
import human from "../../../../data/anatomy/human/hand.json" with { type: "json" };
import { articulate, spanLimits } from "./digit.js";

export const bones = human.digits.map((d, i) => [
  ...[...d.link_mm, ...d.mass_g, ...d.deep_mm, ...d.superficial_mm, d.nail_mm.span,
    d.nail_mm.overlap, d.nail_mm.width, d.nail_mm.thickness].map(x => x * .001),
  human.nail_modulus_Pa, d.pad_mm * .001,
  i ? human.callus_m.left_finger : human.callus_m.left_thumb, human.callus_m.right, human.friction,
]);
// Arch and opposition of the prepared hand, CMC then four MCPs.
// The palm translates as a unit. The two hands face the same surface.
const origins = [[-34,-46,-14], [-32,3,1], [-10,8,4], [12,4,1], [32,-6,-5]];
export const spans = bones.map((b, d) => spanLimits(d, b));

const square = x => x*x;
const relaxed = [-69,-31,-8,16,44];
export const inward = [-106,-46,-31,-19,-12];
export const outward = [14,21,26,38,62];
export const rad = Math.PI/180;

// A finger keeps its spot until it lifts. Reserve length for the full
// key dip, the soft pad and the clearance on approach. Try the front
// of a raised key and the broad head of a natural before reaching in.
export function landing(palm, side, key, d) {
  const root = base(palm,d,side);
  const [lo,hi] = spans[d];
  const dx = (key.x-root[0])*side;
  let best;
  const ys = key.sharp ? [68,76,63,85] : d ? (key.near ? [30,24,36,18] : [36,28,43,21]) : [15,24,32,40];
  for (const y of ys) {
    const dy = y-root[1];
    const azimuth = Math.atan2(dx,dy);
    if (azimuth < inward[d]*rad || azimuth > outward[d]*rad) continue;
    const down = root[2]-key.z;
    if (Math.hypot(dx,dy,down+9) >= hi || Math.hypot(dx,dy,down-4) <= lo) continue;
    const cost = square(((key.x-palm[0])*side-relaxed[d])/30)
      + square((Math.hypot(dx,dy,down)/hi-.79)/.16)
      + square((y-ys[0])/24) + (key.sharp && d===0 ? 1.4 : 0);
    if (!best || cost < best.cost) best = { d, tip:[key.x,y,key.z], cost };
  }
  return best;
}

// Two pads on different levels can clear each other while the middle
// phalanx of one passes through the other finger. Sample the shafts in
// preparation and at full dip, in the same plane used for the springs.
// A 15 mm centre spacing is an assumed clearance, not a skin model.
const chains = new WeakMap();
export function separated(palm, side, d, tip, other, land) {
  const dx = (tip[0]-land[0])*side;
  if (dx*(d-other) <= 0) return false;
  if (Math.abs(d-other)>1 && Math.abs(dx) < 14*Math.abs(d-other)) return false;
  if (Math.abs(dx) > 21) return true;
  if (!chains.has(palm)) chains.set(palm,new Map());
  const cache=chains.get(palm);
  const points=(digit,pad)=>{
    const name = digit+"/"+pad[0]+"/"+pad[1];
    if (!cache.has(name)) {
      const samples=[];
      for (const dip of [0,7]) {
        const {joints}=jointPose(palm,[pad[0],pad[1],pad[2]-dip],digit,side);
        for (let i=1;i<=3;i++) for(let j=1;j<=6;j++)
          samples.push(joints[i].map((x,k)=>x*j/6+joints[i-1][k]*(1-j/6)));
      }
      cache.set(name,samples);
    }
    return cache.get(name);
  };
  const a=points(d,tip), b=points(other,land);
  for (const x of a) for (const y of b)
    if (square(x[0]-y[0])+square(x[1]-y[1])+square(x[2]-y[2])<225) return false;
  return true;
}

// A controller has no future score. Choose a free finger, giving
// priority to held notes. Keep the palm where it is if possible,
// otherwise make a small adjustment with the old contacts anchored.
export function liveGrip(key, centre, held, previous) {
  let best;
  const raised=held.find(q=>q.land[2] && Math.abs(key.x-q.land[0])<15);
  const target=raised && !key.sharp
    ? {...key,x:key.x+4*Math.sign(key.x-raised.land[0]),near:true} : key;
  const possible = (side, palm, old, d, spot) => {
    if (Math.abs(palm[0] - centre - side*181) > 315) return false;
    for (const other of held) {
      if (other.side !== side) {
        if ((palm[0]-other.palm[0])*side < 100 || (key.x-other.land[0])*side < 10) return false;
        if (Math.hypot(key.x-other.land[0],spot.tip[1]-other.land[1])<19) return false;
        continue;
      }
      if (!separated(palm,side,d,spot.tip,other.d,other.land)) return false;
      if (palm===old) continue;
      const [x,y,z] = base(palm,other.d,side).map((p,i)=>other.land[i]-p);
      const a = Math.atan2(side*x,y);
      if (Math.hypot(x,y,z-9) >= spans[other.d][1] || Math.hypot(x,y,z+4)<=spans[other.d][0] ||
          a<inward[other.d]*rad || a>outward[other.d]*rad) return false;
    }
    return true;
  };
  for (const side of [-1,1]) {
    const old = held.find(q => q.side===side)?.palm;
    const last = old ?? previous[side<0 ? 0 : 1];
    // With no future score, leave room for an ascending scale or
    // triad. Towards the ends of the compass use the outside digits.
    const outer = (key.x-centre)*side;
    const preferred = side<0 ? Math.max(0,Math.min(4,(outer-40)/39)) :
      Math.min(4,Math.max(key.sharp?1:0,(outer-267)/23));
    const tryPalm = (palm,d) => {
      const shift = Math.hypot(...palm.map((x,i) => x-last[i]));
      if (old && shift > 42) return;
      const spot = landing(palm,side,target,d);
      if (!spot || !possible(side,palm,old,d,spot)) return;
      let cost = spot.cost + square(shift/(old?26:188))
        + square((palm[0]-centre-side*144)/188)
        + square((palm[2]-51)/25) + square((palm[1]+14)/52);
      if (!old) {
        cost += .91*square(preferred-d);
        if ((key.x-centre+36)*side<0) cost+=3;
      }
      for (const other of held) if (other.side===side) {
        const gap=(key.x-other.land[0])*side;
        cost+=.7*square(Math.abs(d-other.d)-Math.max(1,Math.abs(gap)/33));
      }
      if (!best || cost < best.cost)
        best = { cost, side, d, palm, land:spot.tip, key:key.key };
    };
    for (let d=0; d<5; d++) {
      if (held.some(q=>q.side===side && q.d===d)) continue;
      tryPalm(last,d);
      for (const offset of [0,14,-14,26,-26]) {
        const x = target.x-side*(relaxed[d]+offset);
        if (old && Math.abs(x-last[0])>42) continue;
        for (const y of key.sharp?[12,22,0]:[-19,-9,1,12]) {
          tryPalm([x,y,52],d);
          if (old) tryPalm([x,y,43],d);
        }
      }
    }
  }
  // A sequencer or several controllers may play beyond one body's
  // reach. Solve the independent contact but don't draw a false hand.
  if (!best) {
    if (!held.length) throw RangeError("No isolated reach to this key");
    return {...liveGrip(key,centre,[],previous),isolated:true};
  }
  const {angles,yaw,roll,error}=jointPose(best.palm,best.land,best.d,best.side);
  if (error>.001) throw RangeError("Unreachable finger");
  return {...best,pose:[...angles,yaw,roll], id:best.d+(best.side<0?0:5)};
}

export function base([x,y,z], d, side) {
  const [u,v,w] = origins[d];
  return [x + side*u, y+v, z+w];
}

// The sitter is centred on the manual. All three coordinates and the
// swivel guide are posture assumptions, distinct from the arm lengths.
export function armLayout([x,y,z], side, centre) {
  return {
    wrist:[x+side*2,y-79,z-4],
    shoulder:[centre+side*181,-390,324],
    guide:[centre+side*255,-344,3],
  };
}

// Vertical section through shoulder and wrist for the local arm
// Jacobian. Coordinates in metres, positive along the pressing normal.
export function armSection(palm, side, centre) {
  const {shoulder:s, wrist:w}=armLayout(palm,side,centre);
  return [.001*(s[2]-w[2]), .001*Math.hypot(w[0]-s[0],w[1]-s[1])];
}

export function jointPose(palm, tip, d, side, elastic) {
  const root = base(palm, d, side);
  // Both hands approach from above. Roll the saddle joint outwards
  // about the reach line. There is no change to the pad location.
  const twist = d === 0 ? side * 1.03 : Math.atan2(tip[0]-root[0], tip[1]-root[1]) * .3;
  const ray = articulate(root, tip, d, false, bones[d], twist, elastic);
  return { ...ray, left: side < 0, bone: bones[d], id: d + (side < 0 ? 0 : 5),
    slope: 0, opposed: false, shortNail: true };
}

// Move unloaded fingertips in the palm frame. On a quick change, go
// straight to the next key with clearance for the raised slips.
// Long gaps allow a return to the resting posture.
const smooth = t => (t=Math.min(1,Math.max(0,t)), t*t*(3-2*t));
function hover(palm, d, side, from, to, now) {
  const tip = [palm[0]+[-65,-33,-9,15,38][d]*side,
    palm[1]+[27,60,65,59,49][d],18+.6*(palm[2]-52)];
  const duration = from && to ? Math.max(.001,to.at-from.at) : Infinity;
  const rest = smooth((duration-.075)/.21);
  const local = p => p.tip.map((x,i)=>x+palm[i]-p.palm[i]);
  if (rest < 1) {
    const f=smooth((now-from.at)/duration), a=local(from), b=local(to);
    const middle=4*f*(1-f);
    for(let i=0;i<3;i++) {
      const carry=a[i]+f*(b[i]-a[i]);
      tip[i]=carry+middle*(i===2 ? Math.min(tip[i]-carry,duration*150) : rest*(tip[i]-carry));
    }
  } else {
    const p=from && (!to || now-from.at < to.at-now) ? from : to;
    if (p) {
      const w=smooth(1-Math.abs(p.at-now)/.142);
      if (w) for(const [i,x] of local(p).entries()) tip[i]+=w*(x-tip[i]);
    }
  }
  // Come over the broad key head as the pad lifts towards a sharp.
  const near=to && from ? smooth((now-from.at)/duration) : to ? 1 : 0;
  const height=Math.max(from?.tip[2] ?? 0,to?.tip[2] ?? 0);
  const raised=height && ((from?.tip[2] ?? 0)*(1-near)+(to?.tip[2] ?? 0)*near)/height;
  tip[1]-=(1-raised)*Math.max(0,tip[1]-45)*smooth((15-tip[2])/6);
  if (raised) tip[2]=Math.max(tip[2],height*Math.min(1,raised*1.12));
  return tip;
}

// Keep adjacent fingers in their natural order. An anchored pad is
// immovable. Its free neighbours spread before they reach its shaft.
// Do not move through the anatomical reach limits in doing so.
function spread(palm, side, tips, freedom) {
  const roots=tips.map((_,d)=>base(palm,d,side));
  for (let pass=0;pass<6;pass++) {
    for (let k=0;k<4;k++) {
      const d=pass%2?3-k:k;
      const i=tips[d],j=tips[d+1],a=freedom[d],b=freedom[d+1];
      if (a+b===0) continue;
      const dx=side*(j[0]-i[0]);
      // A thumb close to the player's body can pass under the index.
      const deficit=(d===0 ? 24-47*smooth((j[1]-i[1]-15)/26) : 19)-dx;
      if (deficit<=0) continue;
      const move=side*deficit/(a+b);
      i[0]-=a*move;
      j[0]+=b*move;
    }
    for(let d=0;d<5;d++){
      if (!freedom[d]) continue;
      const root=roots[d], tip=tips[d], [min,max]=spans[d];
      const delta=tip.map((x,i)=>x-root[i]);
      const l=Math.hypot(...delta);
      const scale=Math.min(max-.01,Math.max(min+.01,l))/l;
      if (scale!==1) for(let i=0;i<3;i++)tip[i]=root[i]+scale*delta[i];
    }
  }
}

// The weights approach zero at first and last touch. For a live
// performance the free fingers have no advance notice of a target.
export function carriage(palms, fingers, travel, time) {
  const freedom=[];
  const tips=Array.from({length:10},(_,id)=>{
    const contact=fingers[id];
    if (contact) {
      freedom.push(0);
      const [x,y,z]=contact.land;
      return [x,y,z-1000*contact.data[2]];
    }
    const {before,after}=travel[id]??{};
    const gap=Math.min(time-(before?.at??-Infinity),(after?.at??Infinity)-time);
    freedom.push(Math.max(1e-6,smooth(gap/.075)));
    return hover(palms[id<5?0:1],id%5,id<5?-1:1,before,after,time);
  });
  for (let i=0;i<10;i+=5)
    spread(palms[i/5],i===0?-1:1,tips.slice(i,i+5),freedom.slice(i,i+5));
  return tips;
}

export function manualKeys(first, count, left, width, rise) {
  const raised = Array.from({ length: count }, (_, i) => [1,3,6,8,10].includes((first+i)%12));
  const step = width / raised.filter(a => !a).length;
  let cursor = left;
  return raised.map((sharp, i) => {
    const x = cursor + (sharp ? 0 : step/2);
    if (!sharp) cursor += step;
    return { key: first+i, x, sharp, z: sharp ? rise : 0 };
  });
}
