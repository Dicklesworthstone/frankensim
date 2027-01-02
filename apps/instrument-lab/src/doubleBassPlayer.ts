import { Group, Vector3 as V, Box3, MeshStandardMaterial, MathUtils } from "three";
import { seatedPlayer } from "./anatomy/seated";
import { liveHands } from "./celloLiveHands";
import { anatomy, type Mount, type Posture } from "./celloAnatomy";
import { seatedHands, type Layer } from "./celloHands";
import { oxford } from "./steinwayOxford";
import adult from "../../../data/anatomy/human/arm.json" with {type:"json"};
import type { Body, Frame } from "./doubleBassRecital";

const height=adult.stature_mm*.001;
const upper=height*adult.upper_arm_fraction,lower=height*adult.forearm_fraction;
const up=new V(0,1,0);
// Wide stance with the torso turned towards the bow arm. Metres in
// the instrument's frame. The head and suit are kinematic studies.
const left=new V(.177,.400,-.268),right=new V(-.177,.361,-.151);
const centre=left.clone().lerp(right,.5);

function mount(body:Body):Mount {
  const start=new V(...body.posture.origin);
  const along=new V(...body.posture.basis[1]!);
  const out=new V(...body.posture.basis[2]!);
  const heel=(body.heel-start.y)/along.y;
  return {
    reverse:false,upper,lower,
    arm(wrist,isLeft){
      const home=isLeft?left:right;
      const shoulder=home.clone();
      // Lower the arm with the advancing hand. The remaining reach is
      // supplied by the shoulder girdle in the common two-link solver.
      const turn=MathUtils.smoothstep(home.y-wrist.y,.23,.65);
      shoulder.y-=(isLeft?.087:.079)*turn;
      const delta=wrist.clone().sub(shoulder);
      shoulder.addScaledVector(delta.normalize(),Math.max(0,shoulder.distanceTo(wrist)-upper-lower-.022));
      const pole=isLeft?new V(1.6,-.74,-1.1):new V(-1.48,-1.15,-1.22);
      return {shoulder,pole};
    },
    thumb(station,side){
      const s=station-.02;
      const u=MathUtils.clamp(s/.95,0,1);
      const width=MathUtils.lerp(body.sections.at(-1)![1],body.sections[0]![1],u);
      const edge=body.radius-Math.sqrt(body.radius**2-(width/2)**2);
      const high=MathUtils.smoothstep(s,heel-.17,heel-.065);
      const angle=high*Math.PI/2+(1-high)*(.33+.68*MathUtils.smoothstep(side,-.012,.012));
      const pad=start.clone().addScaledVector(along,s);
      const drop=.0116+edge+body.slope*s;
      pad.x=.5*width*Math.sin(angle);
      pad.addScaledVector(out,-drop-(.04+.01*s/heel)*Math.cos(angle)+.005*high);
      const face=out.clone().multiplyScalar(Math.cos(angle)).add(new V(-Math.sin(angle),0,0));
      return {pad,face,rest:new V(1,0,0).addScaledVector(out,-1.4+.4*high)};
    }
  };
}

export function joints(body:Body){
  const target=mount(body);
  const recover=liveHands(body);
  return (f:Frame)=>{
    const g=recover(f.hand);
    g.left.slice(0,4).forEach((d,i)=>{
      const j=116+4*i;
      d.pulls=[f.pose[j]!,f.pose[j+1]!,f.pose[j+2]!,f.pose[j+3]!];
    });
    f.gesture=g;
    return anatomy(g,target);
  };
}

export function player(stage:Group,body:Body){
  const person=new Group();
  stage.add(person);
  const hands=seatedHands(person,undefined,{fullSleeve:true,softWeb:true,bentElbow:true},up);
  const knees:V[]=[],shins:V[]=[];
  const shoes=new Group();
  person.add(shoes);
  const bronze=new MeshStandardMaterial({color:0x835823,metalness:.82,roughness:.45});
  for(const s of [1,-1]){
    const shoe=new Group();
    shoes.add(shoe);
    oxford(shoe,{bronze},-s);
    const hip=centre.clone().add(new V(.075*s,-.3*height,0));
    const ankle=hip.clone().add(new V(.108*s,0,s===1?.055:-.098));
    ankle.y=body.pin[1]+.072;
    const axis=ankle.clone().sub(hip),dist=axis.length();
    const a=.232*height,b=.247*height,d=(dist*dist+a*a-b*b)/(2*dist);
    const bend=new V(.7*s,0,1);
    axis.normalize();
    bend.addScaledVector(axis,-bend.dot(axis)).normalize();
    const thigh=axis.multiplyScalar(d).addScaledVector(bend,Math.sqrt(Math.max(0,a*a-d*d)));
    knees.push(thigh);shins.push(ankle.clone().sub(hip).sub(thigh));
    shoe.rotation.y=Math.PI+s*.42-.15;
    shoe.position.set(ankle.x,body.pin[1]-new Box3().setFromObject(shoe).min.y,ankle.z);
  }
  const suit=seatedPlayer(person,{left,right,up,throat:52,collar:{lean:.17,drop:32},
    jaw:centre.clone().add(new V(-.054,.117,.092)),crown:new V(-.06,.98,.08),look:new V(.22,-.37,.91),
    knees:knees as [V,V],shins:shins as [V,V],worn:true,hem:-.67*1000,hairline:true,closeUp:true,
    bearing:{point:new V(0,.05,-.22),normal:new V(0,0,1)}});
  return (pose:Posture|undefined,layer:Layer,torso:boolean)=>{
    person.visible=!!pose;
    if(!pose)return;
    hands(pose,layer);
    shoes.visible=torso&&layer==="skin";
    suit(torso?pose:undefined,pose.left.digits[1]!.origin.clone().lerp(pose.frog,.34),layer);
  };
}
