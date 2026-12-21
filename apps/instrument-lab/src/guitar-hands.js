// Map the solved joint, nail and grip channels into the shared hand view.
import {Group,Vector3} from "three";
import {armPose} from "./anatomy/arm.js";
import {neckBack,rightShoulder} from "./guitar-posture.js";
import {makeHandView} from "./anatomy/hand.js";
import {movements,pluckingWrist} from "./guitar-movement.js";

// Seated interpretation in the saddle frame, neck raised about 26°.
// These are posture assumptions. The guide selects the elbow plane,
// allowing the elbow to follow part of each hand shift. Only the normal
// approach during a palm rest is dynamically loaded at the wrist.
const shoulders=[new Vector3(-427,-190,-284),new Vector3(...rightShoulder)];
const guides=[new Vector3(-505,120,-633),new Vector3(3,-455,46)];
export function playerArms({poses,palm}){
  const base=i=>new Vector3(...poses[i].joints[0]);
  const left=base(2).lerp(base(3),.45);
  left.x+=1;
  left.y=base(0).y+14;
  left.z-=96;
  const right=base(7).lerp(base(8),.45).add(new Vector3(...(palm?.wrist||pluckingWrist)));
  return [left,right].map((wrist,i)=>armPose(wrist,shoulders[i],guides[i]));
}

export function makeHands(parent,assembly){
  const poseAt=movements(assembly);
  const support=(x,y)=>neckBack(x,y,assembly.wood.wires.length).height;
  const group=new Group();
  group.scale.setScalar(.001);
  group.position.x=assembly.saddle;
  parent.add(group);
  const draw=makeHandView(group);
  let previous;
  return d=>{
    group.visible=d.showHands;
    if(!group.visible)return null;
    if(previous?.frame===d)return previous.grip;
    const grip=poseAt(d);
    grip.arms=playerArms(grip);
    grip.poses[0].support=support;
    for(const p of grip.poses){
      p.nailBend=p.left||!p.active?0:d.row[22+10*p.s+4]*1000;
      p.deep=p.active?d.row[p.k+3]:0;
      p.shallow=p.active?d.row[p.k+4]:0;
      p.ligament=p.active?d.row[p.k+5]:0;
    }
    draw(grip,d.cut);
    previous={frame:d,grip};
    return grip;
  };
}
