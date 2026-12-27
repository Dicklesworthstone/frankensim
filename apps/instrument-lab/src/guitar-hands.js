// Map the solved joint, nail and grip channels into the shared hand view.
import {FrontSide,Group,Vector3} from "three";
import {armPose} from "./anatomy/arm.js";
import {neckBack,rightShoulder,wireY,wireZ,spanAt} from "./guitar-posture.js";
import {FINGERS,HARMONICS,PIN,STOP,SURFACE,TIP} from "./guitar-engine.js";
import {makeHandView} from "./anatomy/hand.js";
import {makeWristView} from "./anatomy/wrist.js";
import {movements,pluckingWrist} from "./guitar-movement.js";
import nails from "../../../data/anatomy/human/fingernails.json" with {type:"json"};

// Mirror the same adult hand around the two grips. The measured widths
// describe the plate, not the smaller strip loaded by a single string.
// Estimate the soft envelopes from the breadth of each distal joint.
const contours=nails.digits.map((nail,d)=>{
  const r=nail.jointWidth/2;
  return {radii:[1.05*r,r,.82*r,.71*r],nail,breadth:nails.breadth[d]};
});

// Height in mm in the same moving contact frame as Finger::strike.
// The wire rolls across the pad during a brush. A single stroke
// instead transfers from the pulp to the underside of the free edge.
function relief(bone,brush,rest){
  const lap=1000*bone[13],radius=1700*bone[17];
  if(brush)return y=>radius-Math.sqrt(Math.max(0,radius**2-(y+2*lap)**2));
  const edge=y=>.9*(1-Math.cos(Math.PI*Math.max(0,Math.min(1,1-(lap-y)/(1.15*lap)))));
  if(!rest)return edge;
  // Round the local contact into the rest of the pulp. Ease back
  // to the free contour as the wire leaves the approach clearance.
  return y=>{
    const h=radius-Math.sqrt(Math.max(0,radius**2-y**2));
    const w=rest*Math.max(0,1-(y/radius)**2)**2;
    return w*h+(1-w)*edge(y);
  };
}

// The local contact law acts at one station. The skin and plate have
// finite width. Sample the vibrating wire at the centre and shoulders
// of that patch, in the same two coordinates as the nail section.
function bearing({row,section,card},{s,joints,contour,nailEdge}){
  const {radius,normal,tangent}=nailEdge,[x,y,z]=joints[3];
  const half=contour.nail.width/2,w=card.wires[s],f=row[STOP+s];
  let side=0;
  for(let j=1;j<=4;j++){
    const p=SURFACE+j*TIP;
    if(f&&section[p]===s+1&&section[p+2]===f)side=row[FINGERS+j*TIP+10];
  }
  const sample=at=>{
    const a=-at/(1000*spanAt(f,w));
    let dy=wireY(s,at,card.wires.length)-y+1000*side*a;
    let dz=wireZ(w,at,f)-z+1000*section[PIN+s]*a;
    for(let j=0,k=s*2*HARMONICS;j<HARMONICS;j++){
      const mode=1000*Math.sin((j+1)*Math.PI*a);
      dy+=mode*section[k+j+HARMONICS];dz+=mode*section[k+j];
    }
    return [normal[1]*dy+normal[2]*dz,tangent[1]*dy+tangent[2]*dz];
  };
  const mid=sample(x),left=sample(x-half),right=sample(x+half);
  // The finger endpoint travels past the wire as the nail rolls.
  // Retain the actual centre of the vibrating wire at this station.
  nailEdge.wire=[x,y+normal[1]*mid[0]+tangent[1]*mid[1],z+normal[2]*mid[0]+tangent[2]*mid[1]];
  return (dx,t)=>{
    const w=Math.min(1,Math.abs(dx)/half),p=dx<0?left:right;
    const n=mid[0]+w*(p[0]-mid[0]),dt=t-mid[1]-w*(p[1]-mid[1]);
    // Tangent continuation at the shoulders keeps the pulp smooth
    // where the cylinder rolls out from under it.
    return n+(Math.abs(dt)<.8*radius?Math.sqrt(radius**2-dt**2):
      .6*radius-(Math.abs(dt)-.8*radius)*4/3);
  };
}

// Seated interpretation in the saddle frame, neck raised about 26°.
// These are posture assumptions. The guide selects the elbow plane,
// allowing the elbow to follow part of each hand shift. Only the normal
// approach during a palm rest is dynamically loaded at the wrist.
const shoulders=[new Vector3(-427,-190,-284),new Vector3(...rightShoulder)];
const guides=[new Vector3(-385,99,-284),new Vector3(3,-455,46)];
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
  // The same wrist and digit poses drive both scales. Keep the faded
  // study sleeves for looking back along the forearm at a fingertip.
  const study=new Group(),concert=new Group(),surface=new Group();
  for(const group of [study,concert,surface]){
    group.scale.setScalar(.001);
    group.position.x=assembly.saddle;
    parent.add(group);
  }
  let close,full,wrists,skin;
  let previous;
  return d=>{
    concert.visible=d.showHands&&d.view==="whole"&&!d.study;
    study.visible=d.showHands&&!concert.visible;
    surface.visible=study.visible&&!!d.study;
    if(!d.showHands)return null;
    if(previous?.frame===d)return previous.grip;
    const grip=poseAt(d);
    grip.arms=playerArms(grip);
    if(d.trimSleeves)for(const arm of grip.arms)arm.closeUp=true;
    grip.poses[0].support=support;
    for(const p of grip.poses){
      p.contour=contours[p.d];
      p.shortNail=p.left;
      if(p.id===5)p.nailRoll=.58;
      if(p.nailEdge){
        const pad=p.active&&d.row[p.k+11]===9?
          Math.max(0,Math.min(1,1+d.section[SURFACE+p.id*TIP+4]/.0035)):0;
        p.nailEdge.relief=relief(p.bone,p.nailEdge.brush,pad);
        if(pad){
          // The wire lies in the pulp. Keep the nail clear of the
          // flattened pad while the finger rests against its side.
          const edge=p.nailEdge;
          edge.offset=edge.offset.map((x,j)=>x+p.indent*edge.normal[j]);
        }
        if(p.active&&!p.nailEdge.brush)p.nailEdge.bearing=bearing(d,p);
      }
      if(p.left)p.nailBend=0;
      const measured=p.active||p.id===0;
      p.deep=measured?d.row[p.k+3]:0;
      p.shallow=measured?d.row[p.k+4]:0;
      p.ligament=measured?d.row[p.k+5]:0;
    }
    const draw=concert.visible
      ?full??=makeHandView(concert,{fullSleeve:true,closeSkin:true})
      :close??=makeHandView(study,{solidForearm:true,closeSkin:true});
    const expose=d.cut&&!d.bones;
    // Only the woven sleeves are single-sided. Hide both before posing
    // the cutaway so the fingertip views alone build the cloth.
    if(study.visible)for(const child of study.children)if(child.material.side===FrontSide)child.visible=!expose;
    const plates=draw(grip,d.cut,d.cut&&d.bones);
    if(study.visible){
      if(expose)wrists??=makeWristView(study);
      wrists?.(grip,expose,d.deepLayer);
      // The anatomical overview and the wrist share layer 1. Both
      // fingertip cameras see the same grip clothed in skin on layer 2.
      // Layer 0 holds the instrument, including its vibrating strings.
      for(const child of study.children)child.layers.set(d.study?1:0);
      if(surface.visible){
        if(!skin){
          skin=makeHandView(surface,{solidForearm:true,closeSkin:true,sharedNails:plates});
          for(const child of surface.children)child.layers.set(2);
        }
        skin(grip,false);
      }
    }
    previous={frame:d,grip};
    return grip;
  };
}
