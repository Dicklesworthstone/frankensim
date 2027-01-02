// A hand closed on a straight shaft (a stick, a tool's handle, a rail), or open to strike with its
// fingertips, on a sleeved arm. Joint centres are in the hand's own frame, in millimetres: the wrist at
// the origin, +x towards the little finger, +y along the palm, +z out of its back. That describes a right
// hand; a left hand is its mirror image. The links are the shared adult study hand's. This is posture for
// a drawing: the bones have their lengths and the pads touch the shaft, but no force is computed here.
import * as T from "three";
import links from "../../../../data/anatomy/human/pressing_hand.json" with {type:"json"};
import nails from "../../../../data/anatomy/human/fingernails.json" with {type:"json"};
import {armPose} from "./arm.js";
import {handEnvelope,type Ray} from "./handEnvelope";
import type {Surface} from "../celloHands";

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const {sin,cos,hypot,max,min,abs}=Math;
// Radius of each distal pad, and how thick the flesh is on the palm side of the first two links.
const pulp=nails.digits.map(n=>n.jointWidth*.4);
export {pulp as pads,thumb as opposing,finger as curled};
const FIRST=9,MIDDLE=7.6;
// Knuckles (the thumb's root for ray 0) from the wrist: columns 5, 6 and 7 of the card are across, up and
// along, the last from a line 78 mm in front of the wrist.
const roots=links.map(m=>v(m[5]!,78+m[7]!,m[6]!));

/** A straight shaft: a point on it, its direction, its radius there, and for a turned one the radius at each distance
 *  along it [mm]. */
export type Shaft={at:V;along:V;radius:number;outline?:(s:number)=>number};
/** The radius of a shaft at a distance along it [mm]. */
export const girth=(shaft:Shaft,s:number)=>shaft.outline?.(s)??shaft.radius;
/** Anything a hand closes on: how far a point is outside its surface, and the way out from there [mm, hand's frame]. */
export type Solid={distance(p:V):number;out(p:V):V};
/** Five rays, thumb first, with what they hold or the pads they strike with. */
export type Grasp={rays:Ray[];shaft?:Shaft;solid?:Solid};

const away=(p:V,s:Shaft)=>{const d=p.clone().sub(s.at);return d.addScaledVector(s.along,-d.dot(s.along));};
const rod=(s:Shaft):Solid=>({distance:p=>away(p,s).length()-girth(s,p.clone().sub(s.at).dot(s.along)),out:p=>away(p,s).normalize()});
/** Smallest distance from a bone to the surface. */
function clear(a:V,b:V,s:Solid){
  let best=Infinity;
  for(let i=0;i<=6;i++)best=min(best,s.distance(a.clone().lerp(b,i/6)));
  return best;
}

/** One finger bent by `knuckle` and `middle` radians and turned sideways by `splay`; the last joint follows the middle one. */
function finger(d:number,knuckle:number,middle:number,splay:number,support?:V):Ray{
  const m=links[d]!,ahead=v(sin(splay),cos(splay),0),joints=[roots[d]!.clone()];
  let angle=0,palmar=v();
  for(const [i,turn] of [knuckle,middle,.67*middle].entries()){
    angle+=turn;
    joints.push(joints[i]!.clone().addScaledVector(ahead,m[i]!*cos(angle)).add(v(0,0,-m[i]!*sin(angle))));
    palmar=ahead.clone().multiplyScalar(-sin(angle)).add(v(0,0,-cos(angle)));
  }
  return{joints:joints as Ray["joints"],across:v(cos(splay),-sin(splay),0),pad:pulp[d]!,normal:support??palmar};
}

/** A finger whose pad centre reaches a point, its two outer joints bending together [mm]. */
export function reaching(d:number,pad:V,support?:V,fold:"forward"|"under"="forward"):Ray{
  const m=links[d]!,to=pad.clone().sub(roots[d]!),run=hypot(to.x,to.y),far=hypot(run,to.z);
  const chain=(b:number)=>[m[0]!+m[1]!*cos(b)+m[2]!*cos(1.67*b),m[1]!*sin(b)+m[2]!*sin(1.67*b)] as const;
  let lo=0,hi=1.9;
  for(let i=0;i<40;i++){const b=(lo+hi)/2,[x,z]=chain(b);if(hypot(x,z)>far)lo=b;else hi=b;}
  const [x,z]=chain(lo);
  if(fold==="under"){
    // A grip can carry a fingertip directly under its knuckle and
    // back towards the wrist. Keep the bend in the palmar direction
    // through that pole. A splay angle from (x,y) flips by π there.
    const bend=Math.atan2(hypot(to.x,to.z),to.y)-Math.atan2(z,x);
    const ray=finger(d,bend,lo,0,support);
    const pivot=ray.joints[0],along=v(0,1,0),roll=Math.atan2(-to.x,-to.z);
    for(const p of ray.joints.slice(1))p.sub(pivot).applyAxisAngle(along,roll).add(pivot);
    ray.across.applyAxisAngle(along,roll);
    if(!support)ray.normal.applyAxisAngle(along,roll);
    return ray;
  }
  return finger(d,Math.atan2(-to.z,run)-Math.atan2(z,x),lo,Math.atan2(to.x,to.y),support);
}

/** Close one finger until its pad and its middle link both meet the surface. */
function curl(d:number,s:Solid,lean:number):Ray{
  const cost=([a,b,c]:number[])=>{
    const f=finger(d,a!,b!,c!),[root,pip,dip,pad]=f.joints;
    const hit=(gap:number,want:number)=>gap<want?6*(want-gap)**2:.12*(gap-want)**2;
    return(s.distance(pad)-f.pad)**2+hit(clear(pip,dip,s),MIDDLE)+6*max(0,FIRST-clear(root,pip,s))**2
      +45*(1+f.normal.dot(s.out(pad)))+90*(c!-lean)**2+3*max(0,b!-1.8)**2+2*max(0,-a!)**2;
  };
  let best=[.6,1,lean],least=Infinity;
  for(let a=0;a<=1.55;a+=.0775)for(let b=.1;b<=1.95;b+=.0925)for(const c of [lean-.12,lean,lean+.12]){
    const e=cost([a,b,c]);
    if(e<least){least=e;best=[a,b,c];}
  }
  for(let step=.05;step>1e-4;step*=.6)for(let moved=true;moved;){
    moved=false;
    for(let k=0;k<3;k++)for(const sign of [-1,1]){
      const next=best.slice();next[k]!+=sign*step;
      const e=cost(next);
      if(e<least-1e-9){least=e;best=next;moved=true;}
    }
  }
  const f=finger(d,best[0]!,best[1]!,best[2]!);
  f.normal=s.out(f.joints[3]).negate();
  return f;
}

/** A thumb whose pad presses at `point` towards `press`, bowed away from the load, its two outer joints bending together. */
function thumb(point:V,press:V):Ray{
  const m=links[0]!,root=roots[0]!.clone(),pad=point.clone().addScaledVector(press,-pulp[0]!);
  const along=pad.clone().sub(root),reach=along.length();along.normalize();
  const out=press.clone().negate();out.addScaledVector(along,-out.dot(along)).normalize();
  const chain=(q:number)=>{
    const p=[[0,0]];
    let a=0;
    for(const [i,turn] of [0,.8*q,q].entries()){a-=turn;const l=p[i]!;p.push([l[0]!+m[i]!*cos(a),l[1]!+m[i]!*sin(a)]);}
    return p;
  };
  let lo=0,hi=1.5;
  for(let i=0;i<40;i++){const q=(lo+hi)/2,e=chain(q)[3]!;if(hypot(e[0]!,e[1]!)>reach)lo=q;else hi=q;}
  const flat=chain(lo),end=flat[3]!,turn=Math.atan2(end[1]!,end[0]!);
  const joints=flat.map(([x,y])=>root.clone().addScaledVector(along,x!*cos(turn)+y!*sin(turn)).addScaledVector(out,y!*cos(turn)-x!*sin(turn)));
  const last=joints[3]!.clone().sub(joints[2]!).normalize(),back=press.clone().negate();
  back.addScaledVector(last,-back.dot(last)).normalize();
  return{joints:joints as Ray["joints"],across:last.cross(back),pad:pulp[0]!,normal:press.clone()};
}

/** Palm down on a shaft that crosses the palm from between thumb and forefinger to the heel of the hand,
 *  `crossing` radians from the hand's own direction. `along` points out past the thumb, and `outline` is read that way. */
export function palmShaft(radius:number,crossing=.80,outline?:Shaft["outline"]):Shaft{
  const along=v(-sin(crossing),cos(crossing),.03).normalize();
  return{at:v(-33,97,-27-radius),along,radius,outline};
}

/** Close all five digits over the shaft. */
export function holdShaft(radius:number,crossing=.80,outline?:Shaft["outline"]):Grasp{
  const shaft=palmShaft(radius,crossing,outline),{along}=shaft;
  // The thumb presses from the palm's side, across from the forefinger's first joint.
  const press=v(cos(crossing),sin(crossing),.12).normalize(),station=shaft.at.clone().addScaledVector(along,2);
  const rays=[thumb(station.addScaledVector(press,-girth(shaft,2)),press),...[1,2,3,4].map(d=>curl(d,rod(shaft),[0,.02,-.02,-.07,-.13][d]!))];
  return{rays,shaft};
}

/** Fingers closed round any solid, each with its own sideways lean, while the thumb's pad presses at a point. */
export function closeOn(solid:Solid,leans:readonly[number,number,number,number],at:V,press:V):Grasp{
  return{rays:[thumb(at,press.clone().normalize()),...leans.map((lean,i)=>curl(i+1,solid,lean))],solid};
}

/** An open hand, fingers a little apart and curved, the thumb beside them. */
export function openHand(bend=.16):Grasp{
  const rays=[1,2,3,4].map(d=>finger(d,bend+[0,0,.02,.05,.10][d]!,.30+.05*d,[0,-.07,0,.06,.15][d]!));
  return{rays:[thumb(v(-66,84,-21),v(.72,.10,-.69).normalize()),...rays]};
}

const mirror=(p:V)=>v(-p.x,p.y,p.z);
/** The same grasp for the other hand. */
export function mirrored(g:Grasp):Grasp{
  return{rays:g.rays.map(r=>({...r,joints:r.joints.map(mirror) as Ray["joints"],across:mirror(r.across),normal:mirror(r.normal)})),
    shaft:g.shaft&&{...g.shaft,at:mirror(g.shaft.at),along:mirror(g.shaft.along)},
    solid:g.solid&&{distance:p=>g.solid!.distance(mirror(p)),out:p=>mirror(g.solid!.out(mirror(p)))}};
}

const STEP=Math.PI/12,FOREARM=278;
type Skin={p:Float32Array;n:Float32Array};
/** Skin on one hand. The hand itself is rigid while it holds; only the wrist bends. Its skin is solved for
 *  wrist angles 15 degrees apart, when they are first needed, and drawn in between. Moving the hand moves `group`. */
export function graspingHand(parent:T.Object3D,left:boolean){
  const group=new T.Group();group.name=left?"Left hand":"Right hand";parent.add(group);
  const bind=handEnvelope(group,left,pulp),{geometry}=group.children[0] as T.Mesh;
  const wrist=v(),point=v(),solved=new Map<Grasp,Map<number,Skin>>();
  function skin(grasp:Grasp,i:number,j:number){
    let known=solved.get(grasp);
    if(!known)solved.set(grasp,known=new Map());
    const key=100*i+j,found=known.get(key);
    if(found)return found;
    const a=i*STEP,b=j*STEP,s=grasp.shaft,body=grasp.solid;
    bind(wrist,v(sin(a)*cos(b),-cos(a)*cos(b),sin(b)).multiplyScalar(FOREARM),grasp.rays,p=>{
      if(body)for(let k=0;k<p.length;k+=3){
        const deep=body.distance(point.fromArray(p,k));
        if(deep<0)point.addScaledVector(body.out(point),-deep).toArray(p,k);
      }
      if(!s)return;
      // Skin gives way to the shaft: whatever would lie inside it rests on its surface.
      for(let k=0;k<p.length;k+=3){
        const dx=p[k]!-s.at.x,dy=p[k+1]!-s.at.y,dz=p[k+2]!-s.at.z,t=dx*s.along.x+dy*s.along.y+dz*s.along.z;
        point.set(dx-t*s.along.x,dy-t*s.along.y,dz-t*s.along.z);
        const r=point.length();
        if(r>=s.radius||r<1e-6)continue;
        const f=s.radius/r-1;
        p[k]=p[k]!+f*point.x;p[k+1]=p[k+1]!+f*point.y;p[k+2]=p[k+2]!+f*point.z;
      }
    });
    const copy=(name:string)=>(geometry.getAttribute(name) as T.BufferAttribute).array.slice() as Float32Array;
    const made={p:copy("position"),n:copy("normal")};
    known.set(key,made);
    return made;
  }
  let held:Grasp|undefined,u=NaN,w=NaN;
  return{group,
    /** `elbow` in the hand's frame, mm. */
    pose(grasp:Grasp,elbow:V){
      const x=T.MathUtils.clamp(Math.atan2(elbow.x,-elbow.y)/STEP,-3.999,3.999);
      const y=T.MathUtils.clamp(Math.atan2(elbow.z,hypot(elbow.x,elbow.y))/STEP,-3.999,3.999);
      if(grasp===held&&abs(x-u)+abs(y-w)<.004)return;
      held=grasp;u=x;w=y;
      const i=Math.floor(x),j=Math.floor(y),f=x-i,g=y-j;
      const corners=[skin(grasp,i,j),skin(grasp,i+1,j),skin(grasp,i,j+1),skin(grasp,i+1,j+1)] as const;
      const wa=(1-f)*(1-g),wb=f*(1-g),wc=(1-f)*g,wd=f*g;
      for(const [name,q] of [["position","p"],["normal","n"]] as const){
        const attribute=geometry.getAttribute(name) as T.BufferAttribute,out=attribute.array;
        const [a,b,c,d]=corners.map(s=>s[q]) as [Float32Array,Float32Array,Float32Array,Float32Array];
        for(let k=0;k<out.length;k++)out[k]=wa*a[k]!+wb*b[k]!+wc*c[k]!+wd*d[k]!;
        attribute.needsUpdate=true;
      }
    }};
}

/** A hand that stays at its place while single fingers travel, as on keys, buttons or valves. `at` gives a finger's ray
 *  for a travel from 0 to 1. Every finger moves its own part of the skin, so the parts are solved once and added. */
export function workingHand(parent:T.Object3D,left:boolean,rest:Ray[],moving:{d:number;at:(u:number)=>Ray}[],elbow:V,steps=5){
  const group=new T.Group();group.name=left?"Left hand":"Right hand";parent.add(group);
  const bind=handEnvelope(group,left,pulp),{geometry}=group.children[0] as T.Mesh,wrist=v();
  const copy=(name:string)=>(geometry.getAttribute(name) as T.BufferAttribute).array.slice() as Float32Array;
  const solve=(rays:Ray[]):Skin=>{bind(wrist,elbow,rays,()=>{});return{p:copy("position"),n:copy("normal")};};
  const start=rest.slice();for(const m of moving)start[m.d]=m.at(0);
  const base=solve(start);
  const parts=moving.map(m=>{
    const poses=Array.from({length:steps},(_,i)=>{const r=start.slice();r[m.d]=m.at((i+1)/steps);return solve(r);}),index:number[]=[];
    for(let k=0;k<base.p.length;k++)if(poses.some(q=>abs(q.p[k]!-base.p[k]!)>2e-4||abs(q.n[k]!-base.n[k]!)>2e-4))index.push(k);
    const change=(name:"p"|"n")=>[new Float32Array(index.length),...poses.map(q=>Float32Array.from(index,k=>q[name][k]!-base[name][k]!))];
    return{index:Uint32Array.from(index),p:change("p"),n:change("n")};
  });
  const position=geometry.getAttribute("position") as T.BufferAttribute,normal=geometry.getAttribute("normal") as T.BufferAttribute;
  let last:number[]=[];
  return{group,
    pose(travel:readonly number[]){
      if(last.length&&travel.every((u,i)=>abs(u-last[i]!)<.002))return;
      last=[...travel];
      const out=position.array,way=normal.array;out.set(base.p);way.set(base.n);
      parts.forEach((q,i)=>{
        const u=T.MathUtils.clamp(travel[i]!,0,1)*steps,j=min(steps-1,Math.floor(u)),f=u-j;
        const a=q.p[j]!,b=q.p[j+1]!,c=q.n[j]!,d=q.n[j+1]!;
        for(let k=0;k<q.index.length;k++){
          const at=q.index[k]!;
          out[at]=out[at]!+a[k]!+f*(b[k]!-a[k]!);way[at]=way[at]!+c[k]!+f*(d[k]!-c[k]!);
        }
      });
      position.needsUpdate=normal.needsUpdate=true;
    }};
}

const linen=0xd7cfb7,wool=0x192629;
/** The cuff of a shirt round a wrist [mm]. `span` is the wrist's broad side. */
export function shirtCuff(cloth:Surface,wrist:V,elbow:V,span:V){
  const fore=elbow.clone().sub(wrist).normalize(),at=(t:number)=>wrist.clone().addScaledVector(fore,t);
  cloth.tube([[at(52),1,1,.3],[at(32),25,19,.42],[at(25),27,21,.71],[at(24),31,24,.91]],span,linen,48);
  cloth.tube([[at(24),31,24,.91],[at(25),32,25],[at(27),32,25],[at(28),31.7,24.8,.79],[at(29),32,25],[at(56),35,27]],span,linen,48);
}
/** Shirt cuff and jacket sleeve from a wrist to a shoulder [mm], as one cloth for an arm that moves. `span` is the wrist's
 *  broad side. With `forearm` the sleeve fades out before the elbow, for a view past a body that is not drawn. */
export function suitSleeve(cloth:Surface,wrist:V,elbow:V,shoulder:V,span:V,forearm=false){
  const fore=elbow.clone().sub(wrist),length=fore.length();fore.normalize();
  const upper=shoulder.clone().sub(elbow),rest=upper.length();upper.normalize();
  const at=(t:number)=>wrist.clone().addScaledVector(fore,t);
  shirtCuff(cloth,wrist,elbow,span);
  const cuff:[V,number,number,number?][]=[[at(43),33,24,.38],[at(43.4),34,26,.72],[at(44),37,29],[at(46),38,30],[at(54),38,30],[at(57),37.5,30,.91],[at(70),39,31]];
  if(forearm){
    cloth.tube([...cuff,[at(98),43,36],[at(123),46,40,1,1],[at(150),48,43,1,.82],[at(178),49,45,1,.45],[at(205),50,46,1,.14],[at(225),50,46,1,0]],span,wool,48);
    return;
  }
  const run=52,corner:[V,number,number,number][]=[];
  for(let i=0;i<=8;i++){
    const t=i/8,s=1-t,crease=sin(Math.PI*t);
    const p=elbow.clone().addScaledVector(fore,-run*s*s).addScaledVector(upper,run*t*t);
    corner.push([p,52+2*crease,48+3*crease,.97-.13*crease**6]);
  }
  const over=(t:number)=>elbow.clone().addScaledVector(upper,t*rest);
  cloth.tube([...cuff,[at(98),43,36],[at(123),46,40],[at(172),49,45],[at(max(180,length-run-16)),51,47,.98],...corner,
    [over(.32),54,52],[over(.48),58,57,.98],[over(.64),62,62],[over(.80),66,66,.97],[over(.92),67,67,.96],[over(1),63,63,.94],[over(1.07),53,53,.92],[over(1.13),36,36,.9],[over(1.16),18,18,.9],[over(1.167),1,1,.9]],span,wool,48);
}

/** The elbow on its circle between wrist and shoulder, and the shoulder drawn along when the reach is too long [mm]. */
export function reachFor(wrist:V,shoulder:V,guide:V){
  const far=shoulder.clone().sub(wrist),reach=far.length(),most=570;
  const root=reach>most?wrist.clone().addScaledVector(far,most/reach):shoulder;
  return armPose(wrist,root,guide);
}
