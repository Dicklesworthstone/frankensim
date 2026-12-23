// The lab's shared adult. A local arm and digit solve supplies the launch.
// Here we fit that motion to the described set. The torso, gaze and travel
// between playing positions are kinematic.
import * as T from "three";
import adult from "../../../../data/anatomy/human/arm.json" with {type:"json"};
import controller from "../../../../data/instruments/descriptions/drums/controller.json" with {type:"json"};
import {mirrored,suitSleeve,type Grasp} from "../anatomy/graspingArm";
import {PadPlane,balance,gripRoll,layFingers,leanFor,looseHand,playingArm,seatPad,squeeze,strikingHand} from "../anatomy/strikingHand";
import {seatedPlayer} from "../anatomy/seated";
import {Surface,type Layer} from "../celloHands";
import {oxford} from "../steinwayOxford";
import {pedalAnatomy} from "../steinwayPedal";
import {places,type DrumSet} from "./set";
import {BREADTH,GRIP,chest,sides,type Reach,type Side,type Sticks,type Touch} from "./sticks";
import type {Station} from "./live";

type V=T.Vector3;
export type Detail=Side|"both"|"figure"|"foot"|"hat";
export type Study={detail:Detail;layer:Layer};
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z),UP=v(0,1,0);
const {sin,cos,sqrt,atan2,acos}=Math,{clamp,smoothstep}=T.MathUtils;
const THIGH=.232*adult.stature_mm*.001,SHANK=.247*adult.stature_mm*.001;
const posture=controller.posture,rollLimit=T.MathUtils.degToRad(posture.handleRollDeg);
const both=(g:Grasp):Record<Side,Grasp>=>({right:g,left:mirrored(g)});
// The butt end of a stick is 7.15 mm in radius where the hand holds it, a timpani stick's handle 7 mm.
const stick=both(balance(7.15)),mallet=both(balance(7.0)),open=both(looseHand());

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
function holding(side:Side,r:Extract<Reach,{tip:V}>,joint:V,guide:V):Placed{
  const grasp=squeeze((r.tool==="stick"?stick:mallet)[side],r.load),shaft=grasp.shaft!;
  const q=turn(shaft.along,v(0,0,1),r.back.clone().negate(),UP);
  const along=r.tip.clone().addScaledVector(r.back,GRIP[r.tool]);
  const at=along.clone().sub(shaft.at.clone().multiplyScalar(.001).applyQuaternion(q));
  const wrist=at.clone().multiplyScalar(1000);
  const arm=playingArm(wrist,joint,q,guide,posture.neutralWeight);
  const roll=gripRoll(r.back,q,wrist,arm.elbow,rollLimit)*(1-(r.damper?.weight??0));
  q.premultiply(new T.Quaternion().setFromAxisAngle(r.back,roll));
  at.copy(along).sub(shaft.at.clone().multiplyScalar(.001).applyQuaternion(q));
  if(r.damper){
    const down=r.damper.normal.clone().negate().applyQuaternion(q.clone().invert());
    const {grasp:open,centre}=layFingers(grasp,side==="left",r.damper.weight,down);
    const shift=r.damper.at.clone().sub(centre.multiplyScalar(.001).applyQuaternion(q)).sub(at).multiplyScalar(r.damper.weight);
    r.tip.add(shift);at.add(shift);
    return{at,turn:q,grasp:open};
  }
  return{at,turn:q,grasp};
}
/** The open hand at the moment its fingertips, or the side of its thumb, lie on a head. */
function landing(side:Side,station:Station,t:Touch):Placed{
  const s=side==="left"?-1:1,grasp=open[side],under=(d:number)=>{
    const r=grasp.rays[d]!;
    return r.joints[3].clone().addScaledVector(r.normal,r.pad);
  };
  let up:V,contact:V;
  if(t.thumb){contact=under(0);up=v(s*.42,.23,.88).normalize();}
  else{
    // The plane under the first and the last fingertip, with the wrist 45 mm above it.
    const a=under(1),b=under(4),across=b.clone().sub(a).normalize();
    const u=v(0,0,1).addScaledVector(across,-across.z).normalize(),w=u.clone().cross(across).normalize();
    const p=-a.dot(u),q=-a.dot(w),turned=atan2(q,p),open=acos(clamp(45/sqrt(p*p+q*q),-1,1)),phi=turned-Math.sign(turned)*open;
    up=u.multiplyScalar(cos(phi)).addScaledVector(w,sin(phi));
    contact=t.pair?under(1).add(under(2)).multiplyScalar(.5):under(1);
  }
  const elbow=chest(station).add(v(s*(BREADTH+.10),-.28,-.04)),fore=t.at.clone().sub(elbow);fore.y=0;
  const q=turn(up,v(0,1,0),t.normal,fore);
  if(t.pair){
    // Orient the palm across the two contacts. Merely reaching from
    // the neutral wrist makes the long fingers scissor when the line
    // of contact points runs along the forearm. Either pad can lead.
    const span=under(2).sub(under(1)).applyQuaternion(q).projectOnPlane(t.normal);
    const line=t.pair.clone().sub(t.at).projectOnPlane(t.normal);
    if(line.dot(span)<0)line.negate();
    const angle=atan2(t.normal.dot(span.clone().cross(line)),span.dot(line));
    q.premultiply(new T.Quaternion().setFromAxisAngle(t.normal,clamp(angle,-Math.PI/4,Math.PI/4)));
    // Leave a little flexion for seating both pads and opposing the thumb.
    contact.y-=6;
  }
  const target=t.pair?t.at.clone().lerp(t.pair,.5):t.at.clone();
  return{at:target.sub(contact.multiplyScalar(.001).applyQuaternion(q)),turn:q,grasp};
}
/** On its way between two strokes a bare hand lifts from the wrist. */
function reaching(side:Side,station:Station,r:Extract<Reach,{tool:"hand"}>):Placed{
  const a=landing(side,station,r.from),b=landing(side,station,r.to);
  const at=a.at.lerp(b.at,r.share),q=a.turn.slerp(b.turn,r.share),normal=r.from.normal.clone().lerp(r.to.normal,r.share).normalize();
  const lift=Math.max(0,r.up);
  // A pad can flatten against the moving film without pulling the
  // entire wrist through it.
  at.addScaledVector(normal,.4*lift);
  q.multiply(new T.Quaternion().setFromAxisAngle(v(1,0,0),Math.min(.6,.6*lift/.165)));
  if(r.rest){
    const held=landing(side,station,r.rest);
    at.lerp(held.at,r.weight);q.slerp(held.turn,r.weight);
  }
  const here=r.share<.5?r.from:r.to,left=side==="left";
  const inverse=q.clone().invert(),down=normal.clone().negate().applyQuaternion(inverse);
  const local=(p:V)=>p.clone().sub(at).multiplyScalar(1000).applyQuaternion(inverse);
  // A pair may run across the head or towards the player. Assign the
  // two contacts in the palm frame, keeping the index on the thumb side.
  const gap=a.grasp.rays[2]!.joints[3].clone().sub(a.grasp.rays[1]!.joints[3]);
  const lead=here.thumb?0:here.pair&&gap.dot(local(here.pair).sub(local(here.at)))<0?2:1;
  const other=lead===2?1:2;
  const surface=(p:V,lift:number)=>local(p).addScaledVector(down,-1000*lift);
  const points=[surface(here.at,here.lift)];
  if(here.pair)points.push(surface(here.pair,here.pairLift));
  if(r.rest&&r.support){
    const thumb=surface(r.rest.at,r.rest.lift);
    if(r.weight===1)points.splice(0,points.length,thumb);
    else if(thumb.distanceTo(points[0]!)<120)points.push(thumb);
  }
  const solid=PadPlane.through(down,points[0]!,points.slice(1),a.grasp.rays[lead]!.pad);
  const rays=a.grasp.rays.map((ray,d)=>{
    const end=ray.joints[3].clone(),curl=r.load?.motion[d]??0;
    // During the sweep each outer joint follows its own digit. As the
    // pad seats, constrain its centre to one radius above the bearing.
    if(d!==lead)end.addScaledVector(down,curl*(1-r.weight));
    const bearing=d===lead?here.at:d===other?here.pair:undefined;
    if(bearing){
      const seat=local(bearing);
      seat.addScaledVector(down,-ray.pad-1000*(r.up+(d===lead?0:r.spread)));
      end.lerp(seat,(1-smoothstep(lift,.002,.032))*(1-r.weight));
    }
    // The thumb can remain on the head under a fingertip stroke. Keep
    // all free pads clear of the plane, including the long middle finger.
    const planted=r.rest&&(r.rest.thumb?d===0&&(!here.thumb||r.weight>0):d===1&&r.weight>0);
    if(planted){
      const seat=local(r.rest!.at);
      end.lerp(seat.addScaledVector(down,-ray.pad-1000*r.rest!.lift),r.rest!.thumb?r.support:r.weight);
    }else if(!bearing||r.weight>0){
      const spare=solid.distance(end)-ray.pad;
      const margin=(d?Math.min(10,3+3*Math.abs(d-lead)):6)*(bearing?r.weight:1);
      if(spare<margin)end.addScaledVector(solid.down,spare-margin);
    }
    if(end.distanceToSquared(ray.joints[3])<1e-6)return ray;
    return seatPad(left,d,end,bearing||planted?down:ray.normal);
  });
  return{at,turn:q,grasp:{rays,solid}};
}

/** Distance between a point's neighbourhood and the line of sight. */
function sight(eye:V,far:V,centre:V){
  const d=far.clone().sub(eye),t=clamp(centre.clone().sub(eye).dot(d)/d.lengthSq(),0,1);
  return eye.clone().addScaledVector(d,t).distanceTo(centre);
}

/** Lean from the hips. Move the collar, head and both sockets together
 * instead of borrowing extra reach from one shoulder during a fill. */
function stance(station:Station){
  const home=chest(station),spine=.3*adult.stature_mm*.001;
  const hips=home.clone().addScaledVector(v(0,1,station==="kit"?-.10:-.03).normalize(),-spine);
  if(station==="kit")hips.add(v().fromArray(posture.kitSeatOffsetMm).multiplyScalar(.001));
  const tilt=T.MathUtils.degToRad(posture.trunkLeanDeg[station]),up=v(0,cos(tilt),-sin(tilt));
  return {home,hips,up,mid:hips.clone().addScaledVector(up,spine)};
}

/** Turn the entire upper body about the hip, including the neck and
 * coat. Both wrists constrain the same rigid shoulder line. */
function lean(sticks:Sticks,hips:V,mid:V,across:V){
  const limit=T.MathUtils.degToRad(posture.extraLeanDeg[sticks.station]),reach=.001*posture.comfortableReachMm;
  const turn=new T.Quaternion();
  for(const side of sides){
    const r=sticks.hands[side];
    if(!r)continue;
    const s=side==="left"?-1:1;
    const socket=mid.clone().addScaledVector(across,s*BREADTH).sub(hips).applyQuaternion(turn).add(hips);
    let wrist:V;
    if(r.tool==="hand"){
      wrist=r.from.at.clone().lerp(r.to.at,r.share).add(v(s*.06,.045+.4*Math.max(0,r.up),.13));
      if(r.rest)wrist.lerp(r.rest.at.clone().add(v(s*.09,.035,.10)),r.weight);
    }else{
      wrist=r.tip.clone().addScaledVector(r.back,GRIP[r.tool]+.09);
      if(r.damper)wrist.lerp(r.damper.at.clone().add(v(-s*.09,.067,.10)),r.damper.weight);
    }
    turn.premultiply(leanFor(hips,socket,wrist,reach,limit));
  }
  return new T.Quaternion().rotateTowards(turn,limit);
}

function body(parent:T.Object3D,station:Station,set:DrumSet){
  const root=new T.Group(),seated=station==="kit";root.name="Player";parent.add(root);
  const {home,hips,up,mid}=stance(station),right=v(1,0,0),front=up.clone().cross(right).normalize();
  const offset=(x:number,y:number,z:number)=>v().addScaledVector(right,x).addScaledVector(front,y).addScaledVector(up,z);

  // Shoes first: on the two pedals, or flat on the floor.
  const shoes=sides.map((_,i)=>{const g=new T.Group();root.add(g);oxford(g,{bronze:set.m.chrome},i?1:-1);return g;}) as [T.Group,T.Group];
  const sole=-new T.Box3().setFromObject(shoes[0]).min.y,hat=places.hihat.at;
  const tread=(k:0|1,at:V,tilt:number,forward=.01)=>{
    const g=shoes[k];
    g.quaternion.setFromAxisAngle(right,tilt);
    g.position.copy(at).add(v(0,sole,forward).applyQuaternion(g.quaternion));
  };
  const step=()=>{
    if(!seated)return;
    const {board}=set.pedal;
    tread(1,v(board.position.x,board.position.y+.0068,board.position.z),board.rotation.x);
    tread(0,v(hat.x,.041,hat.z+.285),set.hatBoard.rotation.x,.03);
  };
  if(seated)step();
  else for(const k of [0,1] as const)tread(k,v(home.x+(k?.12:-.12),.0006,home.z-.02+(k?.04:-.03)),0);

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
  const hands={left:strikingHand(small,true),right:strikingHand(small,false)};
  const cloth=()=>({whole:new Surface(small,.86,false,true,0xffffff,5200),faded:new Surface(small,.86,true,false,0xffffff,3200)}),sleeves={left:cloth(),right:cloth()};
  const torso=root.children.filter(c=>c!==small);
  const trunk=root.getObjectByName("Shoulder study")!;
  const brow=mid.clone().add(offset(0,.05,.31)),chestAt=mid.clone().add(offset(0,.02,-.16)),eye=v(),look=v();
  const target=seated?places.snare.at:station==="timpani"?places["kettle-low"].at.clone().lerp(places["kettle-high"].at,.5):
    places["bongo-macho"].at.clone().lerp(places["bongo-hembra"].at,.5);

  const footView=new T.Group(),foot=new T.Group(),shin=new T.Group();
  root.add(footView);footView.add(foot,shin);
  let lower:ReturnType<typeof pedalAnatomy>|undefined;
  function studyFoot(k:0|1,layer:Layer,sticks:Sticks){
    lower??=pedalAnatomy(footView,foot,shin);
    const load=k?sticks.foot:sticks.hat,pull=load?.pulls[0];
    const skin=(load?.motion[0]??0)*.001,pulp=(load?.motion[1]??0)*.001;
    // Reflect the full medial arch around the heel. Both views use the
    // same heel pivot, footboard angle and ankle position as the shoe.
    footView.position.copy(shoes[k].position);footView.scale.x=k?1:-1;
    // Compress the forefoot around the seated heel. Lower the bones
    // by the same depth that the plantar surface moves towards them.
    foot.rotation.x=shoes[k].rotation.x-Math.atan2(skin+pulp,.182);
    foot.position.set(0,.032,0).applyQuaternion(foot.quaternion)
      .sub(v(0,sole,0).applyQuaternion(shoes[k].quaternion));
    shin.position.set(0,.038,-.023).applyQuaternion(foot.quaternion).add(foot.position);
    const axis=shins[k]!.clone().negate().normalize();axis.x*=footView.scale.x;
    shin.quaternion.setFromUnitVectors(UP,axis);
    shin.scale.y=shins[k]!.length()/.423;
    lower.show(layer,true,skin+pulp,skin,pulp,pull?.[0]??0,pull?.[2]??0);
  }
  return{root,
    show(sticks:Sticks,gaze:V,camera:T.Camera,study?:Study){
      step();
      const feet=study?.detail==="foot"||study?.detail==="hat";
      footView.visible=feet;small.visible=!feet;
      if(feet){
        for(const part of torso)part.visible=false;
        studyFoot(study.detail==="foot"?1:0,study.layer,sticks);
        return;
      }
      // The upper body turns a little towards the drum in play.
      const to=gaze.clone().sub(home),yaw=clamp(.32*atan2(to.x,Math.max(.25,-to.z)),-.4,.4);
      const across=v(cos(yaw),0,0).addScaledVector(front,-sin(yaw));
      const rotation=lean(sticks,hips,mid,across),back=rotation.clone().invert();
      trunk.quaternion.copy(rotation);
      trunk.position.copy(hips).applyQuaternion(rotation).negate().add(hips);
      const point=(p:V)=>p.clone().applyQuaternion(rotation).add(trunk.position);
      const localPose=(p:V)=>p.sub(trunk.position).applyQuaternion(back);
      // Decide from the fixed playing area, never the moving gaze. In
      // a fixed view a glance across the drums cannot hide the player.
      camera.getWorldPosition(eye);
      const figure=study?.detail==="figure",layer=figure?"skin":study?.layer??"skin";
      const clear=eye.distanceTo(chestAt)>.62&&eye.distanceTo(brow)>.42&&
        (eye.z<chestAt.z||sight(eye,target,chestAt)>.36&&sight(eye,target,brow)>.24)&&
        !legs.some(p=>eye.distanceTo(p)<.6&&(eye.distanceTo(p)<.24||sight(eye,target,p)<.2));
      const bodyVisible=figure||clear&&(!study||study.detail==="both"&&layer==="skin");
      for(const side of sides){
        const s=side==="left"?-1:1,reach=sticks.hands[side],shoulder=point(mid.clone().addScaledVector(across,s*BREADTH));
        const hand=hands[side],{whole,faded}=sleeves[side],sleeve=bodyVisible?whole:faded;
        whole.begin();faded.begin();
        hand.group.visible=!!reach&&(figure||!study||study.detail==="both"||study.detail===side);
        if(reach&&hand.group.visible){
          const joint=shoulder.clone().multiplyScalar(1000),guide=v().fromArray(posture.elbowGuideMm);
          guide.x*=s;guide.add(joint);
          const p=reach.tool==="hand"?reaching(side,sticks.station,reach):holding(side,reach,joint,guide);
          const wrist=p.at.clone().multiplyScalar(1000);
          const arm=playingArm(wrist,joint,p.turn,guide,posture.neutralWeight);
          hand.group.position.copy(wrist);hand.group.quaternion.copy(p.turn);
          const inverse=p.turn.clone().invert(),local=(x:V)=>x.clone().sub(wrist).applyQuaternion(inverse);
          hand.pose(p.grasp,local(arm.elbow),local(arm.shoulder),reach.load,layer);
          if(layer==="skin")suitSleeve(sleeve,wrist,arm.elbow,arm.shoulder,v(1,0,0).applyQuaternion(p.turn),!bodyVisible);
          pose[side].shoulder.copy(arm.shoulder).multiplyScalar(.001);pose[side].elbow.copy(arm.elbow).multiplyScalar(.001);
        }else{pose[side].shoulder.copy(shoulder);pose[side].elbow.copy(shoulder).add(v(0,-.3,0));}
        localPose(pose[side].shoulder);localPose(pose[side].elbow);
        whole.finish();faded.finish();
      }
      for(const part of torso)part.visible=bodyVisible;
      sit(bodyVisible?pose:undefined,localPose(look.copy(gaze)));
    }};
}

/** The player of whichever station is in use. Bodies are built when their station is first shown. */
export class Player{
  private readonly bodies=new Map<Station,ReturnType<typeof body>>();
  private readonly gaze=v();
  private set?:DrumSet;
  show(set:DrumSet,sticks:Sticks,sample:number,camera:T.Camera,study?:Study){
    const {station}=sticks,parent=set.g.parent!;
    if(this.set!==set){for(const b of this.bodies.values())b.root.removeFromParent();this.bodies.clear();this.set=set;}
    let now=this.bodies.get(station);
    if(!now)this.bodies.set(station,now=body(parent,station,set));
    for(const b of this.bodies.values())b.root.visible=b===now;
    now.show(sticks,sticks.gaze(sample,this.gaze),camera,study);
  }
  hide(){for(const b of this.bodies.values())b.root.visible=false;}
}
