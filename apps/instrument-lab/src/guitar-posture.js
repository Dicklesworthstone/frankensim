// Player geometry in mm, origin at the saddle projected onto the top.
// A material contact and the view use the SAME inverse kinematics.
// Each three-link chain has a plane of flexion and an abduction angle.
// The player coordinates the interphalangeal joints, opening the last
// one in tight grips. Rust integrates deviations under string force.
import {articulate} from "./anatomy/digit.js";
import adult from "../../../data/anatomy/human/arm.json" with {type:"json"};
import setup from "../../../data/instruments/descriptions/guitar/setup.json" with {type:"json"};
export {articulate,spanLimits} from "./anatomy/digit.js";
const {cos,sin}=Math;
const offsets=[0, -29,-9,10,28];
const station=[54,12,-3,-18];
const slide=[8,1,-2,-5];
const {measured_mm:measured,assumed_mm:assumed}=setup;
export const lengthMM=measured.sounding_length;
export const fretScale=assumed.fret_scale*.001;
// SI for the resonating length, mm for the hand and contact points.
// The nut and every fret stay put when the saddle is set back.
export function spanAt(f,wire){
  const end=wire?wire[0]:lengthMM*.001;
  return end-fretScale+fretScale*2**(-f/12);
}

export function wristAt(player,t){
  const {knots:k,step}=player.wrist;
  const v=Math.max(0,Math.min(k.length-1,t/step)),i=Math.floor(v),u=v-i;
  const p=k[i],q=k[i+1]||p,a=k[i-1]||p,b=k[i+2]||q;
  return p.map((x,j)=>x+u*.5*((q[j]-a[j])+u*(2*a[j]-5*x+4*q[j]-b[j]+u*(3*(x-q[j])+b[j]-a[j]))));
}

export function stationAt(point,d,near){
  return (point-slide[d])*(near?.51:1)+station[d];
}

export function wireY(s,x,count=6){
  return ((s<6?s:5-s)-2.5+(count-6)/2)*(11.7+2.9*x/lengthMM);
}

// One home posture for the waiting hand and its first reach, on
// both neck widths. The picking wrist has its own station in play.
export function homeWrist(count){
  const middle=wireY(2.5,-585,count);
  return [-585,55+middle,104,middle-25,0];
}

// The fifth metacarpal and little finger lie obliquely across the
// strings. The origin of the moving frame is the little finger MCP.
export const rightShoulder=[-91,-353,-285],heel=[-12,-81,-4];
export const rollWindow=6720; // samples to turn the hand on or off its edge
export function palmMount(station,near,wires,clearance=0){
  const count=wires.length,centre=(near?.66:1)*station;
  const wireX=y=>centre+.12*y;
  const crossing=s=>{
    let y=wireY(s,-station,count);
    for(let j=0;j<3;j++)y=wireY(s,-wireX(y),count);
    return [wireX(y),y];
  };
  // Aim the edge relative to the open wires. Intend about half a
  // millimetre of compression on I and a deeper plant on VI. The
  // wider grip bears down slightly further across the longer reach.
  function top(s){
    const [x,y]=crossing(s),w=wires[s];
    return [y,wireZ(w,-x,0)+500*w[7]];
  }
  const [first,a]=top(5),[sixth,b]=top(0),[last,c]=top(count===6?0:count-1);
  const extra=(count-6)/4;
  const depth=.52+.18*extra-clearance;
  // Roll about string one until the outer bass meets the edge at
  // least as early. Solve contact pressure separately in the bank.
  const tilt=Math.max((a-b+.62+.22*extra)/(first-sixth),(a-c)/(first-last));
  const edge=y=>[wireX(y),a-depth+tilt*(y-first)];
  const cross=s=>{
    const [x,y]=crossing(s);
    return [x,y,edge(y)[1]];
  };
  const [x,z]=edge(-7);
  const origin=gap=>[-x,-7,z+6.6+gap];
  const rotation=u=>{
    const yaw=u*Math.atan(.12),pitch=u*Math.atan(tilt/Math.hypot(1,.12)),roll=u*1.56;
    return ([a,b,c])=>{
      const p=a*cos(roll)+c*sin(roll),q=c*cos(roll)-a*sin(roll);
      const r=b*cos(pitch)-q*sin(pitch);
      return [p*cos(yaw)-r*sin(yaw),r*cos(yaw)+p*sin(yaw),q*cos(pitch)+b*sin(pitch)];
    };
  };
  // Project the shoulder and wrist onto the plane containing the
  // approach line. Same middle/ring metacarpal anchor as the view.
  const guide=()=>{
    const kn=d=>knuckle([0,0,0,0,0],false,d,near);
    const m=kn(2),r=kn(3),little=kn(4);
    const arm=rotation(1)(m.map((v,i)=>v+.45*(r[i]-v)-little[i]+heel[i]));
    const [dx,dy,dz]=origin(0).map((v,i)=>v+arm[i]-rightShoulder[i]);
    const height=adult.stature_mm/1000;
    // Assumed translating hand mass in kg as in the shared drawer study.
    return [dz/1000,Math.hypot(dx,dy)/1000,height*adult.upper_arm_fraction,height*adult.forearm_fraction,.42];
  };
  return {edge,cross,origin,rotation,guide};
}

// Depth and half-width at the straight sections of the Spanish heel.
// x is measured from the saddle, like the hands and sounding lengths.
export const neckSections=[[0,17,25.5],[36.96,17.6,26],[246.96,20,29],[264.96,21,29.2]]
  .map(([x,h,b])=>[x-lengthMM,h,b]);

// Same elliptical sections as the neck mesh, in saddle coordinates.
// The thumb follows the palm a little towards the treble edge as the
// wrist turns. Avoid the two ends where the profile becomes the heel.
export function neckBack(x,y,count){
  // Extend the last section across the narrow shoulder of the heel.
  // The centre of the pad stays between the first and last stations.
  x=Math.min(neckSections.at(-1)[0],Math.max(neckSections[0][0],x));
  const i=neckSections.findIndex((a,j)=>j&&a[0]>=x);
  const [left,d,a]=neckSections[i-1],[right,h,b]=neckSections[i];
  const u=(x-left)/(right-left);
  const depth=d+(h-d)*u;
  const width=a+(b-a)*u+wireY(2.5,x,count);
  const z=Math.sqrt(Math.max(0,1-(y/width)**2));
  return {height:.3-depth*z,slope:z?depth*y/(width*width*z):0};
}
export function thumbBehind(w,count){
  const x=Math.max(15-lengthMM,Math.min(262-lengthMM,w[0]-13));
  const y=.23*(w[1]-57)-3+wireY(2.5,x,count)*.52;
  const {height,slope}=neckBack(x,y,count);
  return {tip:[x,y,height],slope};
}

export function brace(digits,wrist,count){
  const {tip,slope}=thumbBehind(wrist,count);
  const pose=articulate(knuckle(wrist,true,0),tip,0,true,digits[0]);
  if(pose.error>.05)throw Error("Opposing thumb out of reach");
  return [...pose.angles,pose.yaw,2.1,pose.roll,slope];
}

// Heights in the same frame as the player's bones. Extend the line
// of the fret crowns to the saddle as the datum for action dimensions.
const nut=assumed.bass_nut_clearance;
const datum=measured.string_over_top-nut-(measured.bass_action_12-nut)*2*lengthMM/assumed.fret_scale;
export function crownZ(x){
  return datum-(assumed.nut_fret_plane-datum)*x/lengthMM;
}
export function wireZ(card,x,f){
  const end=spanAt(f,card);
  return crownZ(x)+1000*(card[7]*.5+card[9])+(card[9]-(f?0:card[8]))*x/end;
}

export function boardPoint([,,s,f,,behind],wires){
  if(!f){
    // Light contact on the open string, measured from the saddle.
    const x=-behind,w=wires[s];
    return [x,wireY(s,x,wires.length),wireZ(w,x,0)+500*w[7]];
  }
  const x=-1000*spanAt(f,wires?.[s])-behind;
  return [x,wireY(s,x,wires?.length),crownZ(x)+(wires?1000*wires[s][7]:.9)];
}

// The four extra basses are numbered outward from the sixth string.
export function nextWire(s,d,count){
  const lane=(s<6?s:5-s)+(d?-1:1);
  if(lane>5||lane<6-count)return null;
  return lane<0?5-lane:lane;
}

export function landing(digits,wires,d,s,f,x,base,duration){
  const y=wireY(s,-x,wires.length),z=wireZ(wires[s],-x,f);
  const p=articulate(base,[-x,y,z],d,false,digits[d]);
  if(p.error>.02)return null;
  // Drop one mm per four across as the pulp settles onto the side
  // of the next string. Aim one sixth of a pad depth past first touch.
  const tilt=(d?-1:1)*Math.atan(4);
  const depth=digits[d][17]/6;
  return {s,params:[d,...p.angles,p.yaw,1,depth,duration,x/1000,f,p.roll,tilt]};
}

export function nailPoint([,s,f,,,point,d],near,wires){
  const x=-stationAt(point,d,near);
  return [x,wireY(s,x,wires?.length),wires?wireZ(wires[s],x,f):11];
}

export function knuckle([x,y,r,v,slope],left,d,near){
  if(left){
    // Opposing CMC at the radial edge of the carpus. As the palm
    // wraps, the heel follows only half the lateral knuckle travel.
    if(!d)return [x-17, 55+.5*y, -59];
    const off=offsets[d];
    return [x+off*cos(slope),y+off*sin(slope)+[0,0,2,1,-3][d],[0,24,29,26,22][d]];
  }
  const center=-r*(near?.51:1);
  if(!d)return [center-15,v-48,72];
  return [center+[0,-16,1,17,32][d],v+[0,-3,0,4,6][d],[0,67,69,67,62][d]];
}

export function restingTip(b,d,left){
  if(left){
    return [b[0]+[0,-10,-4,4,11][d],b[1]-[0,54,60,56,44][d],25+Math.abs(d-2)*2];
  }
  if(!d)return [b[0]-48,b[1]+60,30];
  return [b[0]+[0,4,3,5,10][d],b[1]+[0,42,51,54,50][d],18+[0,5,3,7,18][d]];
}

export function contact(player,t,event,left,near=false,wires){
  const d=event[left?4:6];
  const base=knuckle(wristAt(player,t),left,d,near);
  const tip=left?boardPoint(event,wires):nailPoint(event,near,wires);
  return articulate(base,tip,d,left,player.digits[d]);
}
