// Map the solved joint, nail and grip channels into the shared hand view.
import {Group,Vector3} from "three";
import {armPose} from "./anatomy/arm.js";
import {neckBack,rightShoulder} from "./guitar-posture.js";
import {makeHandView} from "./anatomy/hand.js";
import {movements,pluckingWrist} from "./guitar-movement.js";
import nails from "../../../data/anatomy/human/fingernails.json" with {type:"json"};

// Mirror the same adult hand around the two grips. The measured widths
// describe the plate, not the smaller strip loaded by a single string.
// Estimate the soft envelopes from the breadth of each distal joint.
const contours=nails.digits.map(nail=>{
  const r=nail.jointWidth/2;
  return {radii:[1.05*r,r,.82*r,.71*r],nail};
});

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
  const draw=makeHandView(group,{solidForearm:true});
  let previous;
  return d=>{
    group.visible=d.showHands;
    if(!group.visible)return null;
    if(previous?.frame===d)return previous.grip;
    const grip=poseAt(d);
    grip.arms=playerArms(grip);
    grip.poses[0].support=support;
    for(const p of grip.poses){
      p.contour=contours[p.d];
      p.shortNail=p.left;
      p.nailBend=p.left||!p.active?0:d.row[22+10*p.s+4]*1000;
      const measured=p.active||p.id===0;
      p.deep=measured?d.row[p.k+3]:0;
      p.shallow=measured?d.row[p.k+4]:0;
      p.ligament=measured?d.row[p.k+5]:0;
    }
    draw(grip,d.cut,d.cut&&d.bones);
    previous={frame:d,grip};
    return grip;
  };
}
