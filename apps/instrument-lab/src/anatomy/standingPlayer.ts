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
import {COLUMN,THROAT,openHead} from "./openHead";
import {seatedPlayer} from "./seated";
import adult from "../../../../data/anatomy/human/arm.json" with {type:"json"};

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const {sin,cos,abs}=Math,{smoothstep:step,lerp}=T.MathUtils;

export type Stance={
  /** Where the lips close on the tube, the way it leaves them, and its upper side. */
  mouth:V;away:V;top:V;
  /** How far the tube hangs below the level, and how far the head bows to it [rad]. */
  droop:number;bow:number;
  /** Optional thigh and shin directions, left first, when playing on a chair. */
  seated?:{knees:[V,V];shins:[V,V]};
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

/** The cartilages of the voice box round a windpipe that runs up along `way`: a ring like a signet, and over it two plates
 *  that meet in front in a keel with a notch, with a horn behind on either side. Drawn, not solved. */
export function voiceBox(part:Part,way:(t:number)=>V,front:V){
  const up=way(1).sub(way(0)),length=up.length();up.normalize();
  const ahead=front.clone().addScaledVector(up,-front.dot(up)).normalize(),side=up.clone().cross(ahead);
  // Along the windpipe from the foot of the ring, round it from the front, and out from its axis.
  const foot=way(.46),at=(t:number,a:number,r:number)=>foot.clone().addScaledVector(up,t)
    .addScaledVector(ahead,r*cos(a)).addScaledVector(side,r*sin(a));
  const shell=(rows:number,cols:number,point:(u:number,w:number)=>V,colour:number)=>{
    const p:number[]=[],f:number[]=[];
    for(let j=0;j<=rows;j++)for(let i=0;i<=cols;i++){
      point(j/rows,2*i/cols-1).toArray(p,p.length);
      if(j<rows&&i<cols){const a=j*(cols+1)+i,b=a+cols+1;f.push(a,a+1,b,b,a+1,b+1);}
    }
    const g=new T.BufferGeometry();
    g.setAttribute("position",new T.Float32BufferAttribute(p,3));g.setIndex(f);g.computeVertexNormals();
    part.add(g,colour);
  };
  // The ring stands three times as high behind as in front.
  shell(8,48,(u,w)=>at(-5+(4+13*step(abs(w),.35,1))*u,Math.PI*w,11.4+.9*sin(Math.PI*u)),0xa9c9c8);
  const plate=(u:number,w:number)=>{
    const s=abs(w),low=3+3*s*s,high=21+5*step(s,-.04,.3)-2.5*s;
    return at(lerp(low,high,u),1.95*w,12.6+6.4*(1-step(s,0,.42))*(1-.5*abs(u-.72))+1.2*s-1.1*(2*u-1)**8);
  };
  shell(24,88,plate,0xb3d0cd);
  for(const w of [-1,1])for(const [u,far] of [[1,15],[0,-7]] as const){
    const root=plate(u,w),horn=(t:number)=>root.clone().addScaledVector(up,far*t).addScaledVector(ahead,-2.6*t);
    part.cord([root,horn(.5),horn(1)].map(q=>q.toArray()),1.5,0xb3d0cd,10);
  }
  // Open rings hold the windpipe wide between here and the collar bones.
  for(let d=-9;d>-.46*length-8;d-=5.2)shell(3,30,(u,w)=>at(d+2.6*(u-.5),2.3*w,10+.55*sin(Math.PI*u)),0xb9d2cf);
}

/** `tube` is the half height of the body between the lips at a distance along it and to the side of it, 0 beside it. */
export function standingPlayer(parent:T.Group,stance:Stance,wrists:readonly[V,V],spans:readonly[V,V],tube:(x:number,z:number)=>number,
    /** The end of the tube in the mouth, the way from it to the tongue and half its height there. */
    reed:{tip:V;under:V;half:number}){
  const root=new T.Group();root.name=stance.seated?"Seated player":"Standing player";parent.add(root);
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
    knees:stance.seated?.knees??[knee(-1),knee(1)],shins:stance.seated?.shins??[shin(),shin()],worn:!!stance.seated,
    // From the lips to the frame of the sculpted head.
    column:[-138.5-COLUMN[0],189.5+COLUMN[1]],
    bearing:{point:metres(from(0,0,2000)),normal:front},hem:stance.seated?-590:-690,throat:0,collar:{lean:0,drop:22},hairline:true});
  const pose={left:{shoulder:metres(arms[0].shoulder),elbow:metres(arms[0].elbow)},right:{shoulder:metres(arms[1].shoulder),elbow:metres(arms[1].elbow)}};
  // The lips part round the tube and close again beside it.
  let portrait!:T.Mesh,bust:T.Object3D|undefined;
  person.traverse(o=>{
    if(o.name==="Jaw and head contour")bust=o;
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
  let lungs:ReturnType<typeof chest>|undefined,head:ReturnType<typeof openHead>|undefined;
  function open(){
    lungs=chest(true,false);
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
    // The windpipe goes on through the voice box, in front of the spine, to the throat of the opened head.
    const throat=(l:number,c:number)=>into(mouth.clone().addScaledVector(look,l).addScaledVector(crown,c));
    const low=v(0,3,0),top=throat(THROAT[0]+1.5,THROAT[1]-7);
    const way=(t:number)=>low.clone().lerp(top,t);
    limbs.cord([v(0,-20,0),low,way(.35),way(.7),top,throat(...THROAT)].map(p=>p.toArray()),8.8,0xb96955);
    voiceBox(limbs,way,front.clone().applyQuaternion(back));
    limbs.build(lungs.root);
    head=openHead(root,portrait,{mouth,look,crown,right,...reed});
  }
  return{root,arms,portrait,
    /** Build the opened body, hidden, before `pose` needs it. False if it is there already. */
    prepare(){
      if(lungs)return false;
      open();lungs!.root.visible=head!.root.visible=false;
      return true;
    },
    /** `air` holds the two lungs [ml] and the travel of the diaphragm [mm]. `inside` takes the clothes and the skin off and
     *  opens the head. `oral` is the clearance of the tongue from the tube [mm], the turn of the jaw [rad], closing positive,
     *  and how far the corners of the mouth are open for a breath [mm]. */
    pose(air:readonly[number,number,number],inside:boolean,oral:readonly[number,number,number]){
      sleeves.visible=!inside;
      dress(pose,undefined,inside?"bones":"skin");
      if(inside&&!lungs)open();
      if(lungs){
        lungs.root.visible=inside;
        if(inside)lungs.poseMl(...air);
      }
      if(head){
        head.root.visible=inside;
        if(inside){head.pose(...oral);if(bust)bust.visible=false;}
      }
    }};
}
