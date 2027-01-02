import { Vector3 as V } from "three";
import type { Digit, Gesture } from "./celloPlayer";

// Coordinates are in metres in the unrotated instrument frame. All
// fingers rotate in their own flexion planes about fixed-length bones.
const vector=(a:number[])=>new V(a[0],a[1],a[2]);
/** Instrument frame and arm geometry for another playing posture.
 * In the seated frame the tip points along +X and the wrist is above
 * the stick. Holding the board at the shoulder reverses both axes. */
export type Mount={
  reverse:boolean;
  upper:number; lower:number;
  /** With fromWrist, pole gives the forearm direction from the wrist.
   * The shoulder girdle follows the resulting elbow. */
  arm:(wrist:V,left:boolean)=>{shoulder:V;pole:V;fromWrist?:boolean};
  thumb:(station:number,side:number)=>{pad:V;face:V;rest:V};
};
const unit=(a:V,b:V)=>b.clone().sub(a).normalize();
const between=(a:V,b:V,t:number)=>a.clone().lerp(b,t);
const offset=(a:V,axis:V,t:number)=>a.clone().addScaledVector(axis,t);
export type DigitChain={
  origin:V; pip:V; dip:V; tip:V; contact:V;
  across:V; normal:V; radius:number; probe:Digit;
  cane?:{centre:V;axis:V;radius:number;pad:V};
};

function chain(frame:Gesture,probe:Digit,i:number,origin:V,across:V,normal:V):DigitChain {
  const bone=frame.card.bones[i]!;
  let q=0;
  function next(previous:V,j:number){
    q+=probe.angles[j]!;
    return previous.clone().addScaledVector(across,bone[j]!*Math.cos(q))
      .addScaledVector(normal,bone[j]!*Math.sin(q));
  }
  const pip=next(origin,0), dip=next(pip,1),tip=next(dip,2);
  // The third length includes uncompressed soft tissue. Its free end
  // indents against the string or the frog. Keep the bone lengths fixed.
  const contact=tip.clone().addScaledVector(normal,-probe.depth);
  return {origin,pip,dip,tip,contact,across,normal,radius:bone[3],probe};
}

// D-shaped neck at the centre line. Let the thumb slide around the side
// of the heel as the hand moves over the upper bout. Same profile as
// the carved neck in celloStage.
const profile=[
  [.217,-.025],[.220,-.017],[.224,-.012],[.230,-.0095],[.238,-.009],
  [.250,-.0105],[.320,-.022],[.409,-.038],[.432,-.0425],[.443,-.046],[.451,-.052],[.458,-.056]
];
function neck(y:number){
  const i=profile.findIndex(([at])=>at!>=y);
  if(i<1)return profile[i===0 ? 0 : profile.length-1]![1]!;
  const [a,u]=profile[i-1]!,[b,v]=profile[i]!;
  return u!+(v!-u!)*(y-a!)/(b!-a!);
}
function smooth(x:number){
  const a=Math.max(0,Math.min(1,x));
  return a*a*(3-2*a);
}

/** Splay of the bow hand's fingers about their knuckles, index first, as the
 * slope of each toward the point of the bow. */
export const SPLAY=[.22,.05,-.01,-.19];

/** Shoulder joints of the seated player at rest, the left one's side. The
 * chest in front of them bears on the upper back where the solver holds it. */
export const SHOULDERS={x:.187,y:.215,z:-.25};

// Ease of the seated left arm. Each term is one when that joint is turned by
// its own comfortable range: the wrist sideways, the wrist in flexion, and the
// upper arm raised from hanging. The ranges are estimates [rad].
const EASE={sideways:.36,flexion:.44,raised:.8};
// Swing the elbow on its circle to the least effort. Search the outboard side
// only, evenly first and then by a parabola, so the arm follows the hand
// without a jump.
function relaxed(wrist:V,centre:V,direction:V,radius:number,back:V,across:V){
  const side=across.clone().addScaledVector(back,-across.dot(back)).normalize();
  const palm=new V().crossVectors(back,side);
  const out=new V(1,-.35,0);
  out.addScaledVector(direction,-out.dot(direction)).normalize();
  const up=new V().crossVectors(direction,out),pole=new V(),fore=new V(),upper=new V();
  const n=16,span=1.45;
  function turn(a:number){return pole.copy(out).multiplyScalar(Math.cos(a)).addScaledVector(up,Math.sin(a))}
  function effort(a:number){
    turn(a);
    fore.copy(centre).addScaledVector(pole,radius).sub(wrist).normalize();
    // From the elbow back along the shoulder line: only its height counts.
    upper.copy(pole).multiplyScalar(radius).addScaledVector(direction,upperRun).normalize();
    const raised=Math.acos(Math.max(-1,Math.min(1,-upper.y)));
    return (Math.asin(fore.dot(side))/EASE.sideways)**2+(Math.asin(fore.dot(palm))/EASE.flexion)**2
      +(raised/EASE.raised)**2;
  }
  const upperRun=Math.sqrt(Math.max(0,.302**2-radius*radius));
  const cost=Array.from({length:n+1},(_,i)=>effort(span*(2*i/n-1)));
  let best=1;
  for(let i=1;i<n;i++)if(cost[i]!<cost[best]!)best=i;
  const [a,b,c]=[cost[best-1]!,cost[best]!,cost[best+1]!];
  const shift=Math.max(-1,Math.min(1,.5*(a-c)/Math.max(1e-9,a-2*b+c)));
  return turn(span*(2*(best+shift)/n-1)).clone();
}

// The shoulders are prescribed in the seated player's frame. Allow a
// little protraction before a long reach. Select the outboard branch
// of the elbow circle continuously, never stretch a forearm to fit.
function arm(wrist:V,left:boolean,back:V,across:V,mount?:Mount){
  // Joint centres of STUDY_ARM (data/anatomy/human/upper_limb.rs).
  // The seated and raised players use the same guide-arm dimensions.
  const upper=mount?.upper??.302, lower=mount?.lower??.255, side=left ? 1 : -1;
  const seat=mount?.arm(wrist,left);
  if(seat?.fromWrist){
    const elbow=wrist.clone().add(seat.pole.clone().setLength(lower));
    const shoulder=seat.shoulder.clone().sub(elbow).setLength(upper).add(elbow);
    return {wrist,elbow,shoulder};
  }
  const lean=left ? 0 : smooth((-wrist.x-.255)/.26);
  const shoulder=seat?.shoulder??new V(SHOULDERS.x*side-.062*lean,SHOULDERS.y-.036*lean,SHOULDERS.z+.066*lean);
  const direction=unit(shoulder,wrist);
  const reach=wrist.distanceTo(shoulder);
  const slack=Math.max(0,reach-(upper+lower-.046));
  const travel=slack*slack/(slack+.021);
  if(travel>.085 || reach<.19)throw new Error("Unreachable wrist");
  shoulder.addScaledVector(direction,travel);
  const d=reach-travel;
  const pole=seat?.pole??(left ? new V(1,-.56,-1.45) : new V(-.74-1.72*lean,-.78,-.94));
  pole.addScaledVector(back,left ? 1.4 : .70);
  pole.addScaledVector(direction,-pole.dot(direction)).normalize();
  const u=(upper**2-lower**2+d*d)/(2*d);
  const radius=Math.sqrt(upper*upper-u*u);
  const elbow=shoulder.clone().addScaledVector(direction,u);
  if(left&&!mount){
    elbow.addScaledVector(relaxed(wrist,elbow,direction,radius,back,across),radius);
    return {wrist,elbow,shoulder};
  }
  // The elbow can swivel around the shoulder–wrist line without
  // changing either bone length. Minimise the transverse part of
  // wrist deviation along that circle, staying on the chosen branch.
  const lateral=across.clone().addScaledVector(back,-across.dot(back)).normalize();
  const base=elbow.clone().sub(wrist).dot(lateral);
  const tangent=new V();
  // In the raised posture a crossing turns the grip much faster than
  // the upper arm. Share it with the wrist. Repeated lateral corrections
  // here can swivel the elbow through half a circle during a single roll.
  const corrections=mount?1:4;
  for(let i=0;i<corrections;i++){
    const sideways=(base+radius*pole.dot(lateral))/lower;
    tangent.crossVectors(direction,pole);
    const gradient=tangent.dot(lateral)*radius/lower;
    pole.addScaledVector(tangent,-.83*sideways*gradient).normalize();
  }
  elbow.addScaledVector(pole,radius);
  return {wrist,elbow,shoulder};
}

// The four metacarpals fan out from one wrist. Keep the palm
// length and its obliquity to the knuckle line constant. The wrist can
// only move around that line, rather than sliding from index to pinky.
function reach(rest:V,digits:DigitChain[],left:boolean,contact:V,r:number,mount?:Mount) {
  const centre=between(digits[1]!.origin,digits[2]!.origin,.5);
  const across=unit(digits[0]!.origin,digits[3]!.origin);
  const skew=left ? .085 : .15;
  function direction(d:V){
    return d.addScaledVector(across,-d.dot(across)).normalize()
      .multiplyScalar(Math.sqrt(1-skew*skew)).addScaledVector(across,skew);
  }
  const back=direction(rest);
  const hand=.084;
  // Rigid palm closure. The thumb saddle is fixed relative to the
  // wrist and the knuckle line. It describes a circle as the palm
  // turns. Intersect that circle with the sphere about the load
  // point, taking the smaller turn from the relaxed wrist.
  const palm=new V().crossVectors(across,back).normalize();
  if(palm.dot(digits[1]!.normal)<0)palm.negate();
  const saddle=back.clone().multiplyScalar(hand-.021)
    .addScaledVector(across,-.020).addScaledVector(palm,.013);
  const axial=across.clone().multiplyScalar(saddle.dot(across));
  const radius=saddle.clone().sub(axial);
  const q=contact.clone().sub(centre).sub(axial);
  const a=radius.dot(q), b=new V().crossVectors(across,radius).dot(q);
  const cos=(radius.lengthSq()+q.lengthSq()-r*r)/(2*Math.hypot(a,b));
  if(!(Math.abs(cos)<=1))throw new Error("Thumb cannot oppose this grip");
  const turn=Math.atan2(b,a)-(b<0 ? -1 : 1)*Math.acos(cos);
  back.applyAxisAngle(across,turn);
  saddle.applyAxisAngle(across,turn).add(centre);
  const limb=arm(offset(centre,back,hand),left,back,across,mount);
  return {...limb,digits,saddle};
}

// Close the thumb chain at the other side of the neck or stick. Its
// CMC seats on the radial side of the carpus. Rotate its flexion plane
// to present the pulp to the contact. The three angles still come
// from the force balance for this exact span and drop.
function oppose(g:Gesture,hand:Hand,left:boolean,contact:V,face:V){
  const {saddle,digits}=hand;
  const [span,drop]=g.card.support[left ? 0 : 1]!;
  const chord=unit(saddle,contact);
  const r=Math.hypot(span,drop);
  const side=face.clone().addScaledVector(chord,-chord.dot(face)).normalize();
  const across=chord.clone().multiplyScalar(span/r).addScaledVector(side,-drop/r);
  const normal=side.multiplyScalar(span/r).addScaledVector(chord,drop/r);
  digits.push(chain(g,(left ? g.left : g.right)[4]!,4,saddle,across,normal));
}

export function anatomy(g:Gesture,mount?:Mount) {
  const {card,side}=g;
  const [x,along,up]=card.basis.map(vector) as [V,V,V];
  const origin=vector(card.origin);
  const zDown=up.clone().negate();
  const station=g.station+g.roll;
  const at=(u:number,s:number,h:number)=>origin.clone().addScaledVector(x,u)
    .addScaledVector(along,s).addScaledVector(up,h);
  const left=g.left.slice(0,4).map((digit,i)=>{
    const [u,s,h]=card.knuckles[i]!;
    const base=at(side+u,station+s,h);
    const reach=x.clone().multiplyScalar(-Math.cos(digit.yaw)).addScaledVector(along,Math.sin(digit.yaw));
    return chain(g,digit,i,base,reach,zDown);
  });
  function seated(){
    // Roll round the actual D section before reaching the deep heel.
    // Above it the pad rests on the exposed edge of the fingerboard.
    const high=smooth((station-.207)/.054);
    const pad=at(0,station-.018,0);
    const angle=high*Math.PI/2+(1-high)*.97*smooth((side+.015)/.030);
    const slope=.0495/(origin.y-.190398);
    const width=.0155+.016*(origin.y-pad.y)*Math.hypot(1,slope)/.580;
    const glue=.019-slope*(pad.y-.190398);
    pad.x=width*Math.sin(angle);
    pad.z=glue+(neck(pad.y)-glue)*Math.cos(angle)+.004*smooth((station-.242)/.036);
    return {pad,rest:x.clone().addScaledVector(up,-1.28+.31*high),face:up.clone().lerp(along,high)};
  }
  const thumb=mount ? mount.thumb(station,side) : seated();
  const stop=reach(thumb.rest,left,true,thumb.pad,Math.hypot(...card.support[0]!),mount);
  oppose(g,stop,true,thumb.pad,thumb.face);

  const frog=vector(g.frog);
  const stick=new V(Math.cos(g.angle),0,-Math.sin(g.angle));
  const out=new V(-stick.z,0,stick.x),press=out.clone().negate();
  const yAxis=new V(0,1,0);
  if(mount?.reverse){stick.negate();yAxis.negate()}
  const hold=(u:number,y:number,h:number)=>frog.clone().addScaledVector(stick,u)
    .addScaledVector(yAxis,y).addScaledVector(out,h);
  const right=g.right.slice(0,4).map((digit,i)=>{
    const [span,drop]=card.grasp[i]!;
    const lever=card.levers[i]!;
    const reach=stick.clone().multiplyScalar(SPLAY[i]!)
      .addScaledVector(yAxis,-1).normalize();
    const site=card.contact?.[i];
    if(site){
      // Locate the inner face of the curled finger on the cane.
      // Reconstruct its loaded position from the two solved joints,
      // including the offset from the centre of the middle phalanx.
      const [s,h,z,r,theta]=site;
      const centre=hold(lever,0,z);
      const bearing=hold(lever,-r*Math.sin(theta),z+r*Math.cos(theta));
      const base=bearing.addScaledVector(reach,-span).addScaledVector(out,drop);
      // A finger that leaves the stick opens about its own knuckle.
      if(digit.yaw)reach.applyAxisAngle(out,digit.yaw);
      const finger=chain(g,digit,i,base,reach,press);
      if(!s&&!h||digit.yaw)return finger; // distal pad, already closed by chain()
      const angle=digit.angles[0]+digit.angles[1];
      const pad=offset(finger.pip,unit(finger.pip,finger.dip),s);
      finger.contact=offset(pad,reach,-h*Math.sin(angle)).addScaledVector(press,h*Math.cos(angle)-digit.depth);
      finger.cane={centre,axis:stick,radius:r,pad};
      return finger;
    }
    const bearing=hold(lever,-.001,[.024,.0258,.0265,.027][i]!);
    const base=bearing.addScaledVector(reach,-span).addScaledVector(out,drop);
    return chain(g,digit,i,base,reach,press);
  });
  const reachTip=smooth(((mount?.reverse?frog.x:-frog.x)-.18)/.32);
  const theta=.46;
  const under=card.contact ? hold(card.thumbAt!,.0052*Math.sin(theta),.0219-.0052*Math.cos(theta))
    : hold(0,.003,.016);
  const grip=reach(yAxis.clone().addScaledVector(out,-.80-.37*reachTip),right,false,under,
    Math.hypot(...card.support[1]!),mount);
  // Bear on the underside of the leather, turning the thumb just
  // far enough to clear the ribbon at the ferrule.
  const face=card.contact ? out.clone().multiplyScalar(Math.cos(theta))
    .addScaledVector(yAxis,-Math.sin(theta)) : out;
  oppose(g,grip,false,under,face);
  return {
    left:stop,right:grip,
    frog,up,along,origin,stick,out
  };
}
export type Posture=ReturnType<typeof anatomy>;
export type Hand=Posture["left"];
