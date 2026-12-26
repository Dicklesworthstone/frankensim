// A moving hand on a tool or a plane. The same five joint chains feed the
// continuous skin and both anatomical sections. Hand coordinates are mm.
// The approach and tendon loads are sampled from fs-biomech. Fitting the
// bones and laying the skin on the bearing here are rendering operations.
import * as T from "three";
import adult from "../../../../data/anatomy/human/arm.json" with {type:"json"};
import {handEnvelope,type Ray} from "./handEnvelope";
import {girth,holdShaft,openHand,opposing,pads,reachFor,reaching,type Grasp,type Shaft} from "./graspingArm";
import {Surface,anatomyLayer,type Layer} from "../celloHands";
import type {DigitChain} from "../celloAnatomy";
import type {Load} from "./impactDrive";

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const metres=(p:V)=>p.clone().multiplyScalar(.001);
const flip=(p:V)=>v(-p.x,p.y,p.z);
const direction=(a:V,b:V)=>b.clone().sub(a).normalize();

/** Choose the swivel on the two-link arm's elbow circle. The guide is
 * a preferred posture, in mm. The second target would put the wrist
 * straight. Projecting their weighted mean minimizes the sum of their
 * squared distances subject to both link lengths. */
export function playingArm(wrist:V,shoulder:V,turn:T.Quaternion,guide:V,neutral:number){
  const back=v(0,-adult.stature_mm*adult.forearm_fraction,0).applyQuaternion(turn);
  return reachFor(wrist,shoulder,guide.clone().lerp(back.add(wrist),neutral));
}

/** Smallest rotation at the hip bringing the shoulder within reach
 * of the wrist. All points and the reach use the same units. */
export function leanFor(hip:V,shoulder:V,wrist:V,reach:number,limit:number){
  const turn=new T.Quaternion();
  if(shoulder.distanceToSquared(wrist)<=reach*reach)return turn;
  const a=shoulder.clone().sub(hip),b=wrist.clone().sub(hip),axis=a.clone().cross(b);
  if(axis.lengthSq()<1e-15)return turn;
  const cos=(a.lengthSq()+b.lengthSq()-reach*reach)/(2*a.length()*b.length());
  const angle=a.angleTo(b)-Math.acos(T.MathUtils.clamp(cos,-1,1));
  return turn.setFromAxisAngle(axis.normalize(),T.MathUtils.clamp(angle,0,limit));
}

/** A round handle is free to roll in the grip. Align the long axis
 * of the hand and forearm as seen down the shaft, within the player's
 * pronation allowance. The bearing and the shaft stay put. */
export function gripRoll(axis:V,turn:T.Quaternion,wrist:V,elbow:V,limit:number){
  const hand=v(0,-1,0).applyQuaternion(turn).projectOnPlane(axis);
  const fore=direction(wrist,elbow).projectOnPlane(axis);
  // Fade the correction when looking straight along the forearm.
  const angle=Math.atan2(axis.dot(hand.clone().cross(fore)),Math.max(.25,hand.dot(fore)));
  return T.MathUtils.clamp(angle,-limit,limit);
}

/** Bearing plane in the hand's own frame. A positive gap is free air. */
export class PadPlane{
  readonly up:V;
  readonly down:V;
  readonly offset:number;
  constructor(down:V,offset:number){
    this.down=down;this.offset=offset;this.up=down.clone().negate();
  }
  /** A local tangent through the measured supports under the hand.
   * With two points use the least tilt. Ignore a redundant point
   * closer to the existing line than a pad radius. */
  static through(down:V,first:V,others:V[],radius:number){
    const normal=down.clone();
    let along:V|undefined;
    for(const point of others){
      const tangent=point.clone().sub(first);
      if(along)tangent.projectOnPlane(along);
      if(tangent.lengthSq()<radius*radius)continue;
      normal.projectOnPlane(tangent.normalize());
      if(along)break;
      along=tangent;
    }
    if(normal.lengthSq()<1e-12)normal.copy(down);
    normal.normalize();
    return new PadPlane(normal,normal.dot(first));
  }
  distance(p:V){return this.offset-p.dot(this.down);}
  out(){return this.up;}
}

// A ringing instrument can outlast the motion by several seconds.
// Compare in hand space, so moving the hand as a whole can reuse all
// the skin and nail vertices. Store the numbers, since callers can
// mutate their vectors. Arbitrary surface and pulp laws may have state.
function skinChanged(){
  const previous=new Float64Array(3+5*20+7+4);
  let valid=false,changed=false,i=0;
  function scalar(x:number){
    if(previous[i]!==x)changed=true;
    previous[i++]=x;
  }
  function vector(p:V){scalar(p.x);scalar(p.y);scalar(p.z);}
  return({rays,shaft,solid}:Grasp,elbow:V)=>{
    if((solid&&!(solid instanceof PadPlane))||rays.some(ray=>ray.pulp)){
      valid=false;return true;
    }
    i=0;changed=!valid;valid=true;
    vector(elbow);
    for(const ray of rays){
      for(const joint of ray.joints)vector(joint);
      vector(ray.across);vector(ray.normal);scalar(ray.pad);scalar(ray.roll??0);
    }
    scalar(shaft?.radius??0);vector(shaft?.at??zero);vector(shaft?.along??zero);
    if(solid){scalar(solid.offset);vector(solid.down);}
    else{scalar(Infinity);vector(zero);}
    return changed;
  };
}
const zero=v();

/** Rest the long axis of the thumb beside the index rather than folding
 * it into the palm. Hand coordinates below refer to the right hand. */
export function looseHand(){
  const palm=openHand(.14);
  palm.rays[0]=opposing(v(-74,111,-28),v(.47,.05,-.88).normalize());
  return palm;
}

/** Balance a shaft on the forefinger. The thumb runs up the shaft,
 * its pad forward of the curled fingers, leaving the butt free to pivot. */
export function balance(radius:number,outline?:Shaft["outline"]){
  const hand=holdShaft(radius,undefined,outline),{at,along}=hand.shaft!;
  const press=v(along.y,-along.x,.16);
  press.addScaledVector(along,-press.dot(along)).normalize();
  hand.rays[0]=opposing(at.clone().addScaledVector(along,27).addScaledVector(press,-girth(hand.shaft!,27)),press);
  return hand;
}

/** Reach in the canonical right hand, reflecting the whole chain for
 * the other hand. The knuckles never translate in the palm. */
export function seatPad(left:boolean,d:number,centre:V,normal:V):Ray{
  const target=left?flip(centre):centre,toward=left?flip(normal):normal;
  const ray=d?reaching(d,target,toward):opposing(target.clone().addScaledVector(toward,pads[0]!),toward);
  return left?{...ray,joints:ray.joints.map(flip) as Ray["joints"],across:flip(ray.across),normal}:ray;
}

/** Preserve a wrapped finger's bend. A fingertip under the palm may be
 * behind the knuckle, so aiming a straight finger at it can reverse
 * the whole joint chain. Intersect the two distal links about the old
 * first joint, choosing the point nearest the original bend. */
function indent(r:Ray,depth:number):Ray{
  const [base,first,second,pad]=r.joints;
  const a=second.distanceTo(first),b=pad.distanceTo(second);
  const axis=pad.clone().addScaledVector(r.normal,depth).sub(first);
  const distance=T.MathUtils.clamp(axis.length(),Math.abs(a-b)+1e-5,a+b-1e-5);
  axis.normalize();
  const end=first.clone().addScaledVector(axis,distance);
  const along=(a*a-b*b+distance*distance)/(2*distance);
  const bend=second.clone().sub(first);
  bend.addScaledVector(axis,-bend.dot(axis)).normalize();
  const joint=first.clone().addScaledVector(axis,along).addScaledVector(bend,Math.sqrt(Math.max(0,a*a-along*along)));
  return{...r,joints:[base,first,joint,end]};
}

export function squeeze(grasp:Grasp,load?:Load):Grasp{
  if(!load||!grasp.shaft)return grasp;
  return{shaft:grasp.shaft,rays:grasp.rays.map((r,d)=>{
    // The pad centre moves into the bearing by the solved indentation.
    // Use the opposed thumb too. Its reaction balances the four fingers.
    return indent(r,load.motion[d]!);
  })};
}

/** Keep the pinch on a tool while the other three pads settle on a
 * plane. Interpolate link rotations so the bones keep their lengths
 * even in the middle of unfolding. The returned point is the centre
 * of the three bearings at full extension in hand coordinates [mm]. */
export function layFingers(hand:Grasp,left:boolean,amount:number,down=v(0,0,-1)){
  const centre=v(),plane=v(0,130,-67).dot(down);
  const rays=hand.rays.map((r,d)=>{
    if(d<2)return r;
    const root=r.joints[0]!,reach=[0,0,62,56,42][d]!;
    // Project each centre onto the actual bearing, leaving the distal
    // pad radius below its bone. The surface may tilt across the palm.
    const target=v(root.x,root.y+reach,r.pad-67);
    target.addScaledVector(down,plane-r.pad-target.dot(down));
    const open=seatPad(left,d,target,down);
    centre.add(open.joints[3]).addScaledVector(down,open.pad);
    if(amount>=1)return open;
    const joints:Ray["joints"]=[root,v(),v(),v()];
    for(let k=1;k<=3;k++){
      const a=r.joints[k]!.clone().sub(r.joints[k-1]!);
      const b=direction(open.joints[k-1]!,open.joints[k]!);
      const turn=new T.Quaternion().setFromUnitVectors(a.clone().normalize(),b);
      joints[k]!.copy(joints[k-1]!).add(a.applyQuaternion(new T.Quaternion().slerp(turn,amount)));
    }
    const across=r.across.clone().lerp(open.across,amount).normalize();
    const normal=r.normal.clone().lerp(down,amount).normalize();
    return{joints,across,normal,pad:r.pad};
  });
  return{grasp:{...hand,rays,solid:amount===1?new PadPlane(down,plane):hand.solid},centre:centre.multiplyScalar(1/3)};
}

/** Reconstruct the bones from the tuft centres, not from the patch of
 * skin that flattens against the shaft. Convert mm to metres only here. */
function section(s:Surface,left:boolean,grasp:Grasp,elbow:V,shoulder:V,load:Load|undefined,tendons:boolean){
  const order=[1,2,3,4,0],links:{side:V;end:V}[]=[];
  const digits=order.map((d):DigitChain=>{
    const r=grasp.rays[d]!,side=r.across.clone().multiplyScalar(left?1:-1);
    const [origin,pip,dip,end]=r.joints.map(metres) as Ray["joints"];
    const normal=r.normal,radius=r.pad*.001;
    const tip=end.clone().addScaledVector(normal,radius);
    const depth=grasp.shaft?(load?.motion[d]??0)*.001:
      .001*Math.max(0,-(grasp.solid?.distance(tip.clone().multiplyScalar(1000))??0));
    const contact=tip.clone().addScaledVector(normal,-depth);
    const base=direction(origin,pip),middle=direction(pip,dip),last=direction(dip,end);
    links.push({side,end});
    return {origin,pip,dip,tip,contact,across:r.across,normal,radius,
      probe:{depth,pulls:load?.pulls[d]??[0,0,0,0],force:d===0?load?.support??0:0,
        angles:[Math.asin(-base.z),base.angleTo(middle),middle.angleTo(last)],
        yaw:Math.atan2(base.x,base.y),travel:(load?.motion[d]??0)*.001,mask:depth>0?1:0}};
  });
  anatomyLayer(s,{wrist:v(),saddle:digits[4]!.origin,elbow:metres(elbow),shoulder:metres(shoulder),digits},tendons,links);
}

export function strikingHand(parent:T.Group,left:boolean){
  const group=new T.Group(),skin=new T.Group(),inside=new T.Group(),origin=v();
  group.name=left?"Left hand":"Right hand";
  parent.add(group);group.add(skin,inside);inside.scale.setScalar(1000);
  const bind=handEnvelope(skin,left,pads),point=v(),changed=skinChanged();
  let tissue:Surface|undefined;
  return {group,pose(grasp:Grasp,elbow:V,shoulder:V,load:Load|undefined,layer:Layer){
    skin.visible=layer==="skin";inside.visible=!skin.visible;
    if(inside.visible){
      tissue??=new Surface(inside,.61);
      tissue.begin();section(tissue,left,grasp,elbow,shoulder,load,layer==="tendons");tissue.finish();
      return;
    }
    if(!changed(grasp,elbow))return;
    const {shaft,solid}=grasp;
    bind(origin,elbow,grasp.rays,positions=>{
      if(solid)for(let i=0;i<positions.length;i+=3){
        point.fromArray(positions,i);
        const gap=solid.distance(point);
        if(gap<0)point.addScaledVector(solid.out(point),-gap).toArray(positions,i);
      }
      if(!shaft)return;
      // Match the compressed skin to the actual handle. Projection is
      // radial about the shaft and never shortens a finger bone.
      for(let i=0;i<positions.length;i+=3){
        point.fromArray(positions,i).sub(shaft.at);
        const s=point.dot(shaft.along),radius=girth(shaft,s);
        point.addScaledVector(shaft.along,-s);
        const r2=point.lengthSq();
        if(r2>=radius**2||r2<1e-12)continue;
        point.multiplyScalar(radius/Math.sqrt(r2)-1);
        positions[i]=positions[i]!+point.x;positions[i+1]=positions[i+1]!+point.y;positions[i+2]=positions[i+2]!+point.z;
      }
    });
  }};
}
