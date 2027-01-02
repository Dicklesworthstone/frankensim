import {Group,Matrix4,Vector3 as V} from "three";
import {drawButtons,type HandPlacement,type ButtonContact} from "../anatomy/buttonGrip.js";
import {handEnvelope} from "../anatomy/handEnvelope";
import {Surface} from "../celloHands";
import {armPose} from "../anatomy/arm.js";
import {suitSleeve} from "../anatomy/graspingArm";
import {axis,rad} from "./card";
import {tipSeat,type buildInstrument} from "./instrument";

// The shared grip is measured in mm down the straight run of the horn,
// to the player's left, and forwards. Wrist positions and knuckle spreads
// are poses for the picture. The contact loads come from the touch card.
const palms:HandPlacement[]=[
  {wrist:[280,105,-26],shoulder:[242,190,-173],elbow:[590,288,-257],
    origins:[[-25,-19,10],[-31,-39,57],[-9,-35,60],[13,-37,57],[34,-35,52]],
    twists:[-2.5,-.1,-.04,.1,.21]},
  {wrist:[412,-108,-31],shoulder:[242,-190,-173],elbow:[720,-293,-263],
    origins:[[-22,18,12],[-34,38,62],[-12,33,65],[10,36,62],[31,33,57]],
    twists:[2.5,-.12,-.12,-.02,.09]}
];
const origin=axis(122).o.add(new V(0,122,0)),shaft=new V(0,-1,0);
const local=(v:V):[number,number,number]=>[origin.y-v.y,-v.z,v.x-origin.x];
const world=([s,b,h]:[number,number,number])=>new V(h,-s,-b).add(origin);
type Horn=ReturnType<typeof buildInstrument>;

function contacts(m:Horn,row:Float32Array){
  const touch=m.buttons.map(({at,normal:n},i):ButtonContact=>{
    const j=24+5*i,thumb=i===8;
    return {at:local(at),tilt:thumb?Math.atan2(-n.z,-n.x):Math.atan2(n.z,n.x),
      advance:row[j]!,stroke:row[j+1]!,force:row[j+2]!,tension:row[j+3]!,resistance:row[j+4]!};
  });
  // The lower thumb supports the fixed hook. No independent load cell.
  const rest:ButtonContact={at:local(m.rest),tilt:0,advance:0,stroke:0,force:0,tension:0,resistance:0};
  return [touch[8]!,...touch.slice(0,3),touch[6]!,rest,...touch.slice(3,6),touch[7]!];
}

export function musician(model:Horn){
  const root=new Group(),grip=new Group();
  grip.position.copy(origin);
  grip.quaternion.setFromRotationMatrix(new Matrix4().makeBasis(shaft,new V(0,0,-1),new V(1,0,0)));
  root.add(grip);root.visible=false;
  const paint=drawButtons(grip,palms,handEnvelope);
  for(const mesh of grip.children)if(mesh.type==="Mesh")mesh.visible=false;
  const cuffs=new Group();
  grip.add(cuffs);
  for(const palm of palms){
    const wrist=new V(...palm.wrist),shoulder=new V(...palm.shoulder);
    const {elbow}=armPose(wrist,shoulder,new V(...palm.elbow));
    const cloth=new Surface(cuffs,.86,true,false,0xffffff,2600);
    cloth.begin();suitSleeve(cloth,wrist,elbow,shoulder,new V(1,0,0),true);cloth.finish();
  }
  const dress=()=>import("../anatomy/standingPlayer");
  let body:ReturnType<Awaited<ReturnType<typeof dress>>["standingPlayer"]>|undefined;
  async function assemble(){
    if(body)return;
    const {standingPlayer}=await dress();
    const {t:away,n:top}=axis(0);
    // Seat the lips on the tapered part of the beak, ahead of the ligature.
    const mouth=axis(15).o.addScaledVector(top,-.48);
    const stance={mouth,away,top,droop:27*rad,bow:.192};
    body??=standingPlayer(root,stance,[world(palms[0]!.wrist),world(palms[1]!.wrist)],[shaft,shaft],
      (x,z)=>Math.abs(z)<6.55?Math.max(1.8,4.72+x*.154):0,
      {tip:top.clone().multiplyScalar(tipSeat),under:top.clone().negate(),half:0});
    body.root.visible=false;
  }
  function pose(row:Float32Array,section:boolean,whole:boolean){
    cuffs.visible=!whole;
    paint(contacts(model,row),section);
    if(body){
      body.root.visible=whole;
      // Before the live solver's first packet, show its initial resting pose.
      if(whole)body.pose(row[79]?[1e6*row[79]!,1e6*row[80]!,1e3*row[81]!]:[1800,2200,52],
        section,[model.underside+1e3*row[70]!,row[72]!,1e3*row[85]!]);
    }
  }
  return {root,assemble,pose};
}
