// Soft tissues in the exposed tendon view. The outer skin and nail
// surfaces share the anatomical mesh in anatomy/handEnvelope.ts.
import {Vector3 as V} from "three";
import type {DigitChain,Hand} from "./celloAnatomy";
import type {Surface} from "./celloHands";
import {up,v} from "./steinwayCraft";
import {clamp} from "./steinwayTrace";

const axis=(a:V,b:V)=>b.clone().sub(a).normalize();
const mix=(a:V,b:V,t:number)=>a.clone().lerp(b,t);
const cross=(a:V,b:V,s=1)=>v().crossVectors(a,b).normalize().multiplyScalar(s);

// Additional twist of the soft tissues about the phalanx after basal
// thumb opposition. The nail, sheaths and tendon slips turn together.
export const skinRoll=(c:DigitChain,i:number)=>i===4?-.22:.064*(i-1.5)*c.probe.angles[1];

function ray(c:DigitChain,s:number,i:number,centre:V,radii:number[],pad:number){
  const {origin:a,pip:b,dip:d}=c;
  const thumb=i===4;
  const directions=[axis(a,b),axis(b,d),axis(d,centre)];
  // Flexion lies in one plane. Its normal is well defined even for a
  // completely straight finger, using the free yaw in that limit.
  const across=c.across;
  function frame(dir:V,t:number){
    const u=across.clone();
    // Axial rotation about the thumb. The little finger turns slightly
    // inwards as it closes round a chord.
    const rotation=skinRoll(c,i);
    u.applyAxisAngle(dir,s*t*rotation);
    return {u,h:cross(u,dir,s)};
  }
  return {a,b,d,centre,directions,frame,thumb,r:radii.map(q=>q*.001),pad:pad*.001};
}
// Landmarks are drawn from the very same control paths as the sheaths.
const tendonPaths=new WeakMap<DigitChain,{extensor:V;flexor:V}>();
export const tendonPoints=(digit:DigitChain)=>tendonPaths.get(digit);

/** Equivalent footprint semi-axes and the shortening of the two layers [m]. */
export type Bearing={width:number;length:number;skin:number;pulp:number};

// Guide tendons on both sides of the joints. The deep flexor inserts
// distally, the superficialis divides on the middle phalanx. The extensor
// expansion has a central slip and two lateral bands. The thumb has its
// own pair of extensors and a single long flexor.
export function handTendons(surface:Surface,hand:Hand,centres:V[],sign:number,
                            radii:number[][],pads:number[],bearings:(Bearing|undefined)[]){
  const {wrist,elbow,digits}=hand;
  const palm=mix(digits[1]!.origin,digits[2]!.origin,.5);
  const across=cross(axis(wrist,palm),up,sign);
  const forearm=axis(elbow,wrist);
  const back=cross(across,forearm,sign);
  type Path=[V,number,number,number][];
  // Cut the corners of the pulley polygon. Each new pair stays in the
  // segment between two guides, including at an almost closed knuckle.
  // Keep the actual attachment and insertion fixed at each refinement.
  function round(curve:Path):Path{
    const arc:Path=[curve[0]!];
    for(let i=1;i<curve.length;i++){
      const [a,r,h,c]=curve[i-1]!,[b,w,d,l]=curve[i]!;
      for(const t of [.25,.75]){
        arc.push([mix(a,b,t),r+(w-r)*t,h+(d-h)*t,c+(l-c)*t]);
      }
    }
    arc.push(curve[curve.length-1]!);
    return arc;
  }
  const plus=(from:V,r:number,t:number)=>from.clone().addScaledVector(across,r).addScaledVector(back,t);
  for(const [i,digit] of digits.entries()){
    const index=(i+1)%5;
    const f=ray(digit,sign,i,centres[i]!,radii[index]!,pads[index]!);
    const {a,b,d,centre,thumb,frame}=f;
    const [l,m,n]=f.directions as [V,V,V];
    const s=frame(l,.8).u;
    const carpus=plus(wrist,thumb?-.022:.012*(i-1.5),0);
    const base=mix(carpus,palm,.208);
    const metacarpal=axis(base,a);
    const tunnel=(thumb?-2.:i-1.5)*.0065;
    const {depth,pulls,force}=digit.probe;
    const fat=f.pad;
    const wrap=(t:V,k:number,h:number,shift:number)=>{
      const {u,h:radial}=frame(t,1);
      return u.multiplyScalar(shift).addScaledVector(radial,h*f.r[k]!);
    };
    function strand(palmar:boolean,insertion:"distal"|"middle"|"split",band:number){
      const load=pulls[palmar?0:2]??0;
      const taut=load/(load+14);
      const light=.9+.29*taut;
      const split=insertion==="split";
      const radius=band?(thumb?.001:.00073):palmar?.00112:.0014;
      const h=palmar?(split?-.906:-.664):.73;
      const end=insertion==="distal";
      const path:Path=[];
      const knot=(q:V,w=1,d=1)=>path.push([q,radius*w,radius*d,light]);
      const guide=(q:V,t:V,j:number,r:number,shift=0,w=1)=>
        knot(q.clone().add(wrap(t,j,r,shift)),w,palmar?1:.67);
      if(!band||thumb){
        const guideAt=(i:number)=>plus(wrist,(tunnel-band*.007)*(1+i*.44),h*(.014+.004*i)).addScaledVector(forearm,-i*.113);
        knot(guideAt(1),1.47,1);
        knot(guideAt(.51),1.19,.88);
        knot(guideAt(.16));
        knot(guideAt(0));
        knot(plus(base,-band*.005,h*.015));
        if(!thumb)guide(mix(base,a,.61),metacarpal,0,h*1.2,0,1.51);
      }
      const joint=(p:V,from:V,to:V,j:number,r:number,move:number)=>{
        // A tangent fillet outside the knuckle and a pulley inside it.
        const span=f.r[j]!;
        if(palmar){
          guide(p.clone().addScaledVector(from,-span*.9),from,j,r,move,1.18);
          guide(p,mix(from,to,.5).normalize(),j,r*.96,move,1.06);
          guide(p.clone().addScaledVector(to,span*.95),to,j,r,move,1.11);
        }else{
          for(const t of [0,.23,.5,.77,1])
            guide(p,mix(from,to,t).normalize(),j,r,move,band?1.09:1.63);
        }
      };
      if(!thumb&&!band)joint(a,metacarpal,l,0,h*1.1,0);
      else if(thumb)guide(a,l,0,h,-band*.005);
      // The superficial flexor shares the tunnel with the deep one.
      // At the proximal phalanx two slips part to admit the deep tendon.
      if(split){
        guide(mix(a,b,.21),l,1,h);
        guide(mix(a,b,.37),l,1,h);
        surface.tube(round(round(path)),s,0xf1a551,10);
        return path.at(-1)![0];
      }
      if(!band||thumb)guide(mix(a,b,.5),l,1,h*.954,thumb?-band*.004:0,1.18);
      else{
        guide(mix(a,b,.37),l,1,palmar?-.906:h);
        guide(mix(a,b,.56),l,1,palmar?-.86:h,.002*band);
      }
      const offset=band*(thumb?-.003:.00365);
      joint(b,l,m,1,h*(band?.7:1),offset);
      guide(mix(b,d,end?.4:palmar?.38:.115),m,2,h*(band?.655:.92),offset);
      const landmark=path[path.length-(palmar?1:4)]![0];
      if(end){
        joint(d,m,n,2,h*.88,offset*.69);
        guide(mix(d,centre,.22),n,3,h*.61,offset*.34,1.18);
        guide(mix(d,centre,.34),n,3,h*.34,0,1.05);
      }else if(palmar){
        guide(mix(b,d,.58),m,2,h*.53,offset,.93);
        guide(mix(b,d,.63),m,2,h*.39,offset*.96,.73);
      }else{
        // Central slip at the base of the middle phalanx. On the
        // thumb this is the short extensor at the proximal phalanx.
        guide(mix(b,d,.18),m,2,h*.53,offset*.55,1.26);
      }
      const colour=palmar?(band?0xf1a551:0xce4d39):(band?0x599aaf:0x58cec3);
      surface.tube(round(round(path)),s,colour,10);
      return landmark;
    }
    const flexor=strand(true,"distal",0);
    const extensor=strand(false,thumb?"distal":"middle",0);
    tendonPaths.set(digit,{flexor,extensor});
    if(thumb){
      strand(false,"middle",1);
    }else{
      strand(true,"split",0);
      for(const side of [-1,1]){
        strand(true,"middle",side);
        strand(false,"distal",side);
      }
    }
    const station=frame(n,1);
    const pad:Path=[];
    // Fat surrounds the bony tuft. Constrain its base to the actual
    // plane of bearing and leave the outer skin's share of the dent.
    const run=centre.distanceTo(d);
    for(let j=0;j<=20;j++){
      const t=j/20,close=Math.sin(t*Math.PI);
      const tip=t>.69?Math.sqrt(Math.max(0,1-((t-.69)/.31)**2)):1;
      const taper=clamp(t*5,0,1)*(.46+.54*Math.sin(.72*t*Math.PI));
      const w=Math.max(.00004,tip*taper*(fat*.945+depth*.18));
      const p=mix(d,centre,.09+t*(.91+fat/run))
        .addScaledVector(station.h,-fat*close*(.57-.4*t));
      pad.push([p,w,w*(.61+.31*t),.87+.13*t+force/(force+12)*.15]);
    }
    const patch=bearings[i];
    if(!patch){
      surface.tube(pad,station.u,0xe9a343,18);
      continue;
    }
    // The skin occupies 1.1 of the unloaded 6.5 mm pad in normal_load.
    // Stop the exposed fat at the skin, not at the wooden key underneath.
    const skin=fat*(1.1/6.5)-patch.skin;
    const at=(height:number)=>digit.contact.clone().addScaledVector(digit.normal,-height);
    surface.tube(pad,station.u,0xe9a343,18,{...digit,contact:at(skin),
      probe:{...digit.probe,depth:patch.pulp}});
    const {width:w,length:h}=patch;
    const thickness=fat-depth-skin;
    const transverse=v(1,0,0);
    // Carry the loaded pulp right up to the tuft, including the
    // shoulder outside the cut through the distal shaft.
    const footprint:Path=[];
    for(const [height,scale,shade] of [[skin*.02,1,.87],[skin*.5,1.03,.98],[skin,1.04,1.15],
          [skin+.3*thickness,1.05,1.08],[skin+.83*thickness,1,.96],
          [skin+1.33*thickness,.8,.94],[skin+1.6*thickness,.04,.9]] as const){
      footprint.push([at(height),w*scale,h*scale,shade]);
    }
    surface.tube(footprint,transverse,0xe9a343,32);
  }
}
