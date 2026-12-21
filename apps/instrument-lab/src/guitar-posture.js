// Player geometry in mm, origin at the saddle projected onto the top.
// A material contact and the view use the SAME inverse kinematics.
// Each three-link chain has a plane of flexion and an abduction angle.
// The player coordinates the interphalangeal joints, opening the last
// one in tight grips. Rust integrates deviations under string force.
import {articulate} from "./anatomy/digit.js";
export {articulate,spanLimits} from "./anatomy/digit.js";
const {cos,sin}=Math;
const offsets=[0, -29,-9,10,28];
const station=[54,12,-3,-18];
const slide=[8,1,-2,-5];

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
  return ((s<6?s:5-s)-2.5+(count-6)/2)*(11.7+2.9*x/650);
}

// The fifth metacarpal and little finger rest obliquely across the
// strings. This is the bottom of the unloaded skin, mm above the top.
export function palmEdge(station,near,y,count){
  const x=(near?.66:1)*station+.12*y;
  // The saddle is higher on the bass side. Lift the hand a little
  // on the wider neck, where the six melody strings sit further over.
  return [x,10.62-.022*y-.005*(x-105)+.08*(count-6)];
}

// Intersect the oblique edge with the fan of strings. Use the same
// crossing for the two force patches and the skin over each wire.
export function palmCrossing(s,station,near,count){
  let y=wireY(s,-station,count);
  for(let j=0;j<3;j++)y=wireY(s,-palmEdge(station,near,y,count)[0],count);
  const [x,z]=palmEdge(station,near,y,count);
  return [x,y,z];
}

// Depth and half-width at the straight sections of the Spanish heel.
// x is measured from the saddle, like the hands and sounding lengths.
export const neckSections=[[-650,17,25.5],[-613.04,17.6,26],[-403.04,20,29],[-385.04,21,29.2]];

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
  const x=Math.max(-635,Math.min(-388,w[0]-13));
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
export function crownZ(x){
  return 4.35-2.85*x/650;
}
export function wireZ(card,x,f){
  const end=card[0]*2**(-f/12);
  return crownZ(x)+1000*(card[7]*.5+card[9])+(card[9]-(f?0:card[8]))*x/end;
}

export function boardPoint([,,s,f,,behind],wires){
  const x=-650*2**(-f/12)-behind;
  return [x,wireY(s,x,wires?.length),crownZ(x)+(wires?1000*wires[s][7]:.9)];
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
