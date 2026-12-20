// Map the solved joint, nail and grip channels into the shared hand view.
import {Group} from "three";
import {makeHandView} from "./anatomy/hand.js";
import {movements} from "./guitar-movement.js";

export function makeHands(parent,assembly){
  const poseAt=movements(assembly);
  const group=new Group();
  group.scale.setScalar(.001);
  group.position.x=assembly.saddle;
  parent.add(group);
  const draw=makeHandView(group);
  let previous,grip;
  return d=>{
    group.visible=d.showHands;
    if(!group.visible)return null;
    if(previous===d)return grip;
    previous=d;
    grip=poseAt(d);
    for(const p of grip.poses){
      p.nailBend=p.left||!p.active?0:d.row[22+10*p.s+4]*1000;
      p.deep=p.active?d.row[p.k+3]:0;
      p.shallow=p.active?d.row[p.k+4]:0;
      p.ligament=p.active?d.row[p.k+5]:0;
    }
    draw(grip,d.cut);
    return grip;
  };
}
