// The player's body at the kit, the timpani or the bongos: the instrument lab's shared adult, whose hands
// hold the sticks where the take puts them. Kinematic: the limbs have their lengths, the hands close on
// the sticks and the feet stand on the pedals, but the forces of a stroke are the solver's alone.
import * as T from "three";
import adult from "../../../../data/anatomy/human/arm.json" with {type:"json"};
import {graspingHand,holdShaft,mirrored,openHand,reachFor,suitSleeve,type Grasp} from "../anatomy/graspingArm";
import {seatedPlayer} from "../anatomy/seated";
import {Surface} from "../celloHands";
import {oxford} from "../steinwayOxford";
import {places,type DrumSet} from "./set";
import {BREADTH,GRIP,chest,sides,type Reach,type Side,type Sticks,type Touch} from "./sticks";
import type {Station} from "./live";

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z),UP=v(0,1,0);
const {sin,cos,sqrt,atan2,acos}=Math,{clamp,smoothstep}=T.MathUtils;
const THIGH=.232*adult.stature_mm*.001,SHANK=.247*adult.stature_mm*.001;
const both=(g:Grasp):Record<Side,Grasp>=>({right:g,left:mirrored(g)});
// The butt end of a stick is 7.15 mm in radius where the hand holds it, a timpani stick's handle 7 mm.
const stick=both(holdShaft(7.15)),mallet=both(holdShaft(7.0)),open=both(openHand());

/** A rotation that takes two directions of the hand to two directions in the room; the first exactly. */
function turn(a:V,b:V,A:V,B:V){
  const frame=(x:V,y:V)=>{
    const p=x.clone().normalize(),q=y.clone().addScaledVector(p,-y.dot(p)).normalize();
    return new T.Matrix4().makeBasis(p,q,p.clone().cross(q));
  };
  return new T.Quaternion().setFromRotationMatrix(frame(A,B).multiply(frame(a,b).transpose()));
}
type Placed={at:V;turn:T.Quaternion;grasp:Grasp};

/** The hand that holds a stick: the shaft lies in the grasp, the back of the hand is up. */
function holding(side:Side,r:Extract<Reach,{tip:V}>):Placed{
  const grasp=(r.tool==="stick"?stick:mallet)[side],shaft=grasp.shaft!;
  const q=turn(shaft.along,v(0,0,1),r.back.clone().negate(),UP);
  const at=r.tip.clone().addScaledVector(r.back,GRIP[r.tool]).sub(shaft.at.clone().multiplyScalar(.001).applyQuaternion(q));
  return{at,turn:q,grasp};
}
/** The open hand at the moment its fingertips, or the side of its thumb, lie on a head. */
function landing(side:Side,station:Station,t:Touch):Placed{
  const s=side==="left"?-1:1,grasp=open[side],under=(d:number)=>{
    const r=grasp.rays[d]!;
    return r.joints[3].clone().addScaledVector(r.normal,r.pad);
  };
  let up:V,contact:V;
  if(t.thumb){contact=under(0);up=v(s*.53,.14,.84).normalize();}
  else{
    // The plane under the first and the last fingertip, with the wrist 45 mm above it.
    const a=under(1),b=under(4),across=b.clone().sub(a).normalize();
    const u=v(0,0,1).addScaledVector(across,-across.z).normalize(),w=u.clone().cross(across).normalize();
    const p=-a.dot(u),q=-a.dot(w),turned=atan2(q,p),open=acos(clamp(45/sqrt(p*p+q*q),-1,1)),phi=turned-Math.sign(turned)*open;
    up=u.multiplyScalar(cos(phi)).addScaledVector(w,sin(phi));
    contact=under(1).add(under(2)).multiplyScalar(.5);
  }
  const elbow=chest(station).add(v(s*(BREADTH+.10),-.28,-.04)),fore=t.at.clone().sub(elbow);fore.y=0;
  const q=turn(up,v(0,1,0),t.normal,fore);
  return{at:t.at.clone().sub(contact.multiplyScalar(.001).applyQuaternion(q)),turn:q,grasp};
}
/** On its way between two strokes a bare hand lifts from the wrist. */
function reaching(side:Side,station:Station,r:Extract<Reach,{tool:"hand"}>):Placed{
  const a=landing(side,station,r.from),b=landing(side,station,r.to);
  const at=a.at.lerp(b.at,r.share),q=a.turn.slerp(b.turn,r.share),normal=r.from.normal.clone().lerp(r.to.normal,r.share).normalize();
  const lift=Math.max(0,r.up);
  at.addScaledVector(normal,r.up<0?r.up:.4*lift);
  q.multiply(new T.Quaternion().setFromAxisAngle(v(1,0,0),Math.min(.6,.6*lift/.165)));
  return{at,turn:q,grasp:a.grasp};
}

/** Distance between a point's neighbourhood and the line of sight. */
function sight(eye:V,far:V,centre:V){
  const d=far.clone().sub(eye),t=clamp(centre.clone().sub(eye).dot(d)/d.lengthSq(),0,1);
  return eye.clone().addScaledVector(d,t).distanceTo(centre);
}

function body(parent:T.Object3D,station:Station,set:DrumSet){
  const root=new T.Group(),mid=chest(station),seated=station==="kit";root.name="Player";parent.add(root);
  const up=v(0,1,seated?-.10:-.03).normalize(),right=v(1,0,0),front=up.clone().cross(right).normalize();
  const offset=(x:number,y:number,z:number)=>v().addScaledVector(right,x).addScaledVector(front,y).addScaledVector(up,z);
  const hips=mid.clone().addScaledVector(up,-.3*adult.stature_mm*.001);

  // Shoes first: on the two pedals, or flat on the floor.
  const shoes=sides.map((_,i)=>{const g=new T.Group();root.add(g);oxford(g,{bronze:set.m.chrome},i?1:-1);return g;}) as [T.Group,T.Group];
  const sole=-new T.Box3().setFromObject(shoes[0]).min.y,hat=places.hihat.at;
  const tread=(k:0|1,at:V,tilt:number,forward=.01)=>{
    const g=shoes[k];
    g.quaternion.setFromAxisAngle(right,tilt);
    g.position.copy(at).add(v(0,sole,forward).applyQuaternion(g.quaternion));
  };
  const step=(open:number)=>{
    if(!seated)return;
    const {board}=set.pedal;
    tread(1,v(board.position.x,board.position.y+.0068,board.position.z),board.rotation.x);
    tread(0,v(hat.x,.0425,hat.z+.285),.197+.05*open,.03);
  };
  if(seated)step(0);
  else for(const k of [0,1] as const)tread(k,v(mid.x+(k?.12:-.12),.0006,mid.z-.02+(k?.04:-.03)),0);

  // Two links from the hip to the ankle; the knee bends forwards and a little out.
  const knees:V[]=[],shins:V[]=[];
  for(const k of [0,1] as const){
    const hip=hips.clone().add(v(k?.075:-.075,0,0)),ankle=v(0,.072-sole,-.006).applyQuaternion(shoes[k].quaternion).add(shoes[k].position);
    const line=ankle.clone().sub(hip),d=Math.min(line.length(),THIGH+SHANK-.002);line.normalize();
    const along=(THIGH*THIGH+d*d-SHANK*SHANK)/(2*d),guide=v(k?.25:-.25,.15,-1);
    guide.addScaledVector(line,-guide.dot(line)).normalize();
    const knee=hip.clone().addScaledVector(line,along).addScaledVector(guide,sqrt(Math.max(0,THIGH*THIGH-along*along)));
    knees.push(knee.clone().sub(hip));shins.push(ankle.sub(knee));
  }
  const legs=([0,1] as const).flatMap(k=>{
    const hip=hips.clone().add(v(k?.075:-.075,0,0)),knee=hip.clone().add(knees[k]!);
    return [.35,.7,1].map(t=>hip.clone().lerp(knee,t)).concat([.35,.7].map(t=>knee.clone().addScaledVector(shins[k]!,t)));
  });
  const pose={left:{shoulder:v(),elbow:v()},right:{shoulder:v(),elbow:v()}};
  const sit=seatedPlayer(root,{left:mid.clone().addScaledVector(right,-BREADTH),right:mid.clone().addScaledVector(right,BREADTH),up,
    jaw:mid.clone().add(offset(0,.112,.145)),crown:offset(0,.34,.94),look:offset(0,.94,-.34),
    knees:knees as [V,V],shins:shins as [V,V],bearing:{point:mid.clone().addScaledVector(right,2),normal:front},hem:seated?-600:-690});

  // Hands and sleeves are drawn in millimetres.
  const small=new T.Group();small.scale.setScalar(.001);root.add(small);
  const hands={left:graspingHand(small,true),right:graspingHand(small,false)};
  const cloth=()=>({whole:new Surface(small,.86,false,true,0xffffff,5200),faded:new Surface(small,.86,true,false,0xffffff,3200)}),sleeves={left:cloth(),right:cloth()};
  const torso=root.children.filter(c=>c!==small),head=root.getObjectByName("Portrait");
  const brow=mid.clone().add(offset(0,.05,.31)),chestAt=mid.clone().add(offset(0,.02,-.16)),far=v(),eye=v(),look=v();

  return{root,
    show(sticks:Sticks,gaze:V,camera:T.Camera,open:number){
      step(open);
      // The upper body turns a little towards the drum in play.
      const to=gaze.clone().sub(mid),yaw=clamp(.32*atan2(to.x,Math.max(.25,-to.z)),-.4,.4),across=v(cos(yaw),0,sin(yaw));
      // The body never stands between the viewer and the drums; then only the forearms are left, fading out.
      camera.getWorldPosition(eye);far.copy(gaze);
      const clear=sight(eye,far,chestAt)>.36&&eye.distanceTo(chestAt)>.62&&
        !legs.some(p=>eye.distanceTo(p)<.6&&(eye.distanceTo(p)<.24||sight(eye,far,p)<.2));
      for(const side of sides){
        const s=side==="left"?-1:1,reach=sticks.hands[side],shoulder=mid.clone().addScaledVector(across,s*BREADTH);
        const hand=hands[side],{whole,faded}=sleeves[side],sleeve=clear?whole:faded;
        whole.begin();faded.begin();
        hand.group.visible=!!reach;
        if(reach){
          const p=reach.tool==="hand"?reaching(side,sticks.station,reach):holding(side,reach);
          const wrist=p.at.clone().multiplyScalar(1000),joint=shoulder.clone().multiplyScalar(1000);
          const guide=joint.clone().add(v(s*330,-420,120));
          const arm=reachFor(wrist,joint,guide);
          hand.group.position.copy(wrist);hand.group.quaternion.copy(p.turn);
          hand.pose(p.grasp,arm.elbow.clone().sub(wrist).applyQuaternion(p.turn.clone().invert()));
          // From close by, the arm that reaches across to another drum would hide this one.
          const crossing=!clear&&[.25,.6,1].some(t=>{
            const at=wrist.clone().lerp(arm.elbow,t).multiplyScalar(.001);
            return sight(eye,far,at)<.13&&eye.distanceTo(at)<eye.distanceTo(far)-.12;
          });
          if(!crossing)suitSleeve(sleeve,wrist,arm.elbow,arm.shoulder,v(1,0,0).applyQuaternion(p.turn),!clear);
          pose[side].shoulder.copy(arm.shoulder).multiplyScalar(.001);pose[side].elbow.copy(arm.elbow).multiplyScalar(.001);
        }else{pose[side].shoulder.copy(shoulder);pose[side].elbow.copy(shoulder).add(v(0,-.3,0));}
        whole.finish();faded.finish();
      }
      for(const part of torso)part.visible=clear;
      sit(clear?pose:undefined,look.copy(gaze));
      if(head)head.visible=clear&&sight(eye,far,brow)>.24&&eye.distanceTo(brow)>.42;
    }};
}

/** The player of whichever station is in use. Bodies are built when their station is first shown. */
export class Player{
  private readonly bodies=new Map<Station,ReturnType<typeof body>>();
  private readonly gaze=v();
  private set?:DrumSet;
  /** `open` is how far the left foot has let the hi-hat go, from 0 to 1. */
  show(set:DrumSet,sticks:Sticks,sample:number,camera:T.Camera,open=0){
    const {station}=sticks,parent=set.g.parent!;
    if(this.set!==set){for(const b of this.bodies.values())b.root.removeFromParent();this.bodies.clear();this.set=set;}
    let now=this.bodies.get(station);
    if(!now)this.bodies.set(station,now=body(parent,station,set));
    for(const b of this.bodies.values())b.root.visible=b===now;
    now.show(sticks,sticks.gaze(sample,this.gaze),camera,smoothstep(open,0,1));
  }
  hide(){for(const b of this.bodies.values())b.root.visible=false;}
}
