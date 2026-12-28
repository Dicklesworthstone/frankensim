// A standing adult who holds a wind instrument to the lips: head, neck, coat, sleeves, legs, and inside them the lungs.
// The caller gives its own frame [mm]: where the tube leaves the lips, along which way, and the two wrists of its grip.
// Posture for a picture. Bone lengths are the shared adult's, the lungs and the diaphragm follow the solved volumes, and
// nothing here is an input to a contact or a flow.
import * as T from "three";
import {Surface} from "../celloHands";
import {Part,armStudy,chest} from "../windAnatomy";
import {armPose} from "./arm.js";
import {shirtCuff} from "./graspingArm";
import {wornSleeve} from "./wornSleeve";
import {seatedPlayer} from "./seated";
import adult from "../../../../data/anatomy/human/arm.json" with {type:"json"};

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const {sin,cos,abs}=Math,{smoothstep:step}=T.MathUtils;

export type Stance={
  /** Where the lips close on the tube, the way it leaves them, and its upper side. */
  mouth:V;away:V;top:V;
  /** How far the tube hangs below the level, and how far the head bows to it [rad]. */
  droop:number;bow:number;
};
/** The body's own axes and joints in the caller's frame. The player's right hand is on the side of `away` x `top`. */
export function stand({mouth,away,top,droop,bow}:Stance){
  const right=away.clone().cross(top).normalize();
  const turn=(a:number)=>({front:away.clone().multiplyScalar(cos(a)).addScaledVector(top,sin(a)),
    up:top.clone().multiplyScalar(cos(a)).addScaledVector(away,-sin(a))});
  const {front,up}=turn(droop),{front:look,up:crown}=turn(droop-bow);
  const from=(f:number,u:number,r:number)=>mouth.clone().addScaledVector(front,f).addScaledVector(up,u).addScaledVector(right,r);
  // The shoulder joints stand 190 mm to either side, 95 mm behind the lips and 196 mm below them, as for every standing player here.
  const shoulders=[-1,1].map(s=>from(-95,-196,190*s)) as [V,V];
  return{front,up,right,look,crown,from,shoulders,
    /** Elbows hang, a little away from the ribs. */
    arms:(wrists:readonly[V,V])=>wrists.map((wrist,i)=>armPose(wrist,shoulders[i]!,
      wrist.clone().addScaledVector(up,-400).addScaledVector(right,i?180:-180))) as [ReturnType<typeof armPose>,ReturnType<typeof armPose>]};
}

/** `tube` is the half height of the body between the lips at a distance along it and to the side of it, 0 beside it. */
export function standingPlayer(parent:T.Group,stance:Stance,wrists:readonly[V,V],spans:readonly[V,V],tube:(x:number,z:number)=>number){
  const root=new T.Group();root.name="Standing player";parent.add(root);
  const {mouth,away,top}=stance,body=stand(stance),{front,up,right,look,crown,from}=body;
  const arms=body.arms(wrists);
  const sleeves=new T.Group();root.add(sleeves);
  for(const [i,{wrist,elbow,shoulder}] of arms.entries()){
    const cuff=new Surface(sleeves,.86,false,true,0xffffff,1000);
    cuff.begin();shirtCuff(cuff,wrist,elbow,spans[i]!);cuff.finish();
    wornSleeve(sleeves,{wrist,elbow,shoulder,span:spans[i]!,up,seed:1.9*i+.4});
  }
  const person=new T.Group();person.scale.setScalar(1000);root.add(person);
  const metres=(p:V)=>p.clone().multiplyScalar(.001);
  const tall=adult.stature_mm*.001;
  const down=(f:number,u:number)=>front.clone().multiplyScalar(f).addScaledVector(up,u);
  const knee=(side:number)=>down(.05,-.232*tall).addScaledVector(right,.02*side),shin=()=>down(-.05,-.247*tall);
  const seat={left:metres(body.shoulders[0]),right:metres(body.shoulders[1])};
  const dress=seatedPlayer(person,{...seat,up,look,crown:crown.clone().multiplyScalar(.98),
    jaw:metres(mouth.clone().addScaledVector(look,-26.5).addScaledVector(crown,-38.5).addScaledVector(right,-21)),
    knees:[knee(-1),knee(1)],shins:[shin(),shin()],
    bearing:{point:metres(from(0,0,2000)),normal:front},hem:-690});
  const pose={left:{shoulder:metres(arms[0].shoulder),elbow:metres(arms[0].elbow)},right:{shoulder:metres(arms[1].shoulder),elbow:metres(arms[1].elbow)}};
  // The lips part round the tube and close again beside it.
  let portrait!:T.Mesh;
  person.traverse(o=>{
    if(o.name!=="Portrait"||!(o instanceof T.Mesh))return;
    portrait=o;
    const p=o.geometry.getAttribute("position") as T.BufferAttribute,q=v();
    for(let i=0;i<p.count;i++){
      q.fromBufferAttribute(p,i).multiplyScalar(1000).sub(mouth);
      const x=q.dot(away),y=q.dot(top),z=q.dot(right);
      if(abs(z)>14||x<-14||x>16||abs(y)>14)continue;
      const side=q.dot(crown)>=0?1:-1,half=tube(x,z);
      const need=half>0?half+.25:0,lack=need-side*y;
      if(need>0&&lack>0)q.addScaledVector(top,side*lack*step(16-x,0,4));
      else continue;
      q.add(mouth).multiplyScalar(.001);p.setXYZ(i,q.x,q.y,q.z);
    }
    p.needsUpdate=true;o.geometry.computeVertexNormals();
  });
  let lungs:ReturnType<typeof chest>|undefined;
  function open(){
    lungs=chest(true);
    // The front of the rib cage stays off, so that the lungs are seen.
    lungs.front.visible=false;
    const {position,quaternion}=lungs.root;
    position.copy(body.shoulders[0]).lerp(body.shoulders[1],.5).addScaledVector(front,32).addScaledVector(up,56);
    quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(front,up,right));
    root.add(lungs.root);
    const back=quaternion.clone().invert(),into=(p:V)=>p.clone().sub(position).applyQuaternion(back);
    const limbs=new Part();
    for(const [i,{wrist,elbow,shoulder}] of arms.entries())
      armStudy(limbs,i?1:-1,into(shoulder),into(elbow),into(wrist),spans[i]!.clone().applyQuaternion(back));
    // The windpipe goes on through the voice box, in front of the spine, to the back of the mouth.
    const throat=(l:number,c:number)=>into(mouth.clone().addScaledVector(look,l).addScaledVector(crown,c));
    const hyoid=throat(-80,-60),low=v(0,3,0),pharynx=throat(-92,-18);
    const way=(t:number)=>low.clone().lerp(hyoid,t);
    limbs.cord([low,way(.35),way(.7),hyoid,pharynx].map(p=>p.toArray()),9.5,0xb96955);
    for(const t of [.10,.22])limbs.oval(way(t).x,way(t).y,way(t).z,11,3.2,12,0xe2cdb1);
    limbs.spindle(way(.30),way(.86),13,14,0x9fc6c8);
    limbs.build(lungs.root);
  }
  return{root,arms,portrait,
    /** `air` holds the two lungs [ml] and the travel of the diaphragm [mm]. `inside` takes the clothes and the skin off. */
    pose(air:readonly[number,number,number],inside:boolean){
      sleeves.visible=!inside;
      dress(pose,undefined,inside?"bones":"skin");
      if(inside&&!lungs)open();
      if(lungs){
        lungs.root.visible=inside;
        if(inside)lungs.poseMl(...air);
      }
    }};
}
