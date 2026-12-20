// Player geometry in mm, origin at the saddle projected onto the top.
// A material contact and the view use the SAME inverse kinematics.
// Each three-link chain has a plane of flexion and an abduction angle.
// The player coordinates the interphalangeal joints, opening the last
// one in tight grips. Rust integrates deviations under string force.
const {hypot,cos,sin,atan2}=Math;
const offsets=[0, -29,-9,10,28];
const station=[54,12,-3,-18];
const slide=[8,1,-2,-5];

function flexion(d){
  return d?[.67,2.025]:[.66,1.48];
}
export function spanLimits(d,model){
  const [q,a]=flexion(d);
  const [l,m,n]=model.slice(0,3).map(v=>1000*v);
  return [hypot(l+m*cos(a)+n*cos(a*(1+q)),m*sin(a)+n*sin(a*(1+q))),l+m+n];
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
export function thumbBehind(w,count){
  const x=Math.max(-635,Math.min(-388,w[0]-13));
  const y=.23*(w[1]-57)-3+wireY(2.5,x,count)*.52;
  const i=neckSections.findIndex(a=>a[0]>=x);
  const [left,d,a]=neckSections[i-1],[right,h,b]=neckSections[i];
  const u=(x-left)/(right-left);
  const depth=d+(h-d)*u;
  const width=a+(b-a)*u+wireY(2.5,x,count);
  const z=Math.sqrt(1-(y/width)**2);
  return {tip:[x,y,.3-depth*z],slope:depth*y/(width*width*z)};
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

// In a flexion plane, the squared distance between the two ends of
// this chain decreases monotonically over the admitted range.
export function articulate(base,tip,d,left,model,twist,elastic){
  const lengths=model.slice(0,3).map(v=>1000*v);
  const [l,m,n]=lengths;
  const [x,y,z]=tip.map((t,j)=>t-base[j]), r=hypot(x,y), reach=hypot(r,z);
  const open=l+m+n;
  const [coupling,limit]=flexion(d);
  // The opposing thumb wraps behind the neck. The plucking thumb
  // reaches forward, with most of the bend at its MCP joint. Let the
  // IP joint contribute when reaching back for an outer bass.
  const ratio=d?coupling:left?.16:.24+.42*Math.min(1,Math.max(0,(.91-reach/open)/.20));
  let lo=0,hi=limit;
  for(let i=0;i<24;i++){
    const a=(lo+hi)/2;
    const h=l*l+m*m+n*n+2*(l*m*cos(a)+m*n*cos(a*ratio)+l*n*cos(a*(1+ratio)));
    if(h>reach*reach)lo=a;
    else hi=a;
  }
  let pip=(lo+hi)/2,dip=pip*ratio;
  const elevation=atan2(z,r);
  const raised=()=>elevation+atan2(m*sin(pip)+n*sin(pip+dip),l+m*cos(pip)+n*cos(pip+dip));
  let a=raised();
  // Aim the last link within 15 degrees of vertical on the folded
  // side. Otherwise its shaft can catch the next wire. Resolve the
  // remaining two links to the same pad, reserving flexion under load.
  const steep=-105*Math.PI/180;
  if(left&&d&&a-pip-dip<steep&&pip<1.9){
    const x2=r-n*cos(steep),z2=z-n*sin(steep);
    const cosine=(x2*x2+z2*z2-l*l-m*m)/(2*l*m);
    pip=Math.min(1.9,Math.acos(Math.max(-1,Math.min(1,cosine))));
    const u=l+m*cos(pip),v=m*sin(pip),b=hypot(u,v);
    const bend=(reach*reach-b*b-n*n)/(2*b*n);
    dip=Math.acos(Math.max(-1,Math.min(1,bend)))+atan2(v,u)-pip;
    a=raised();
  }
  const angles=[a,a-pip,a-pip-dip];
  const plane=[r?x/r:0,r?y/r:1];
  const yaw=atan2(plane[1],plane[0]);
  const roll=twist??(d===0?(left?1.66:.38):left?
    -.52*atan2(x,-y)+(d-2.5)*.165:.76*atan2(x,y)-(d-2.5)*.046);
  const [cx,cy]=plane,cl=cos(elevation),sl=sin(elevation),cr=cos(roll),sr=sin(roll);
  const along=[cl*cx,cl*cy,sl];
  const bend=[-sl*cx*cr-cy*sr,-sl*cy*cr+cx*sr,cl*cr];
  const joints=[base];
  let deflection=0;
  for(let i=0;i<3;i++){
    if(elastic)deflection+=elastic[i];
    const angle=angles[i]-elevation-deflection;
    const u=lengths[i]*cos(angle),v=lengths[i]*sin(angle);
    joints.push(joints[i].map((p,k)=>p+u*along[k]+v*bend[k]));
  }
  const error=hypot(...joints[3].map((q,j)=>q-tip[j]));
  return {d,left,angles,plane,joints,reach,open,error,pip,dip,yaw,roll,along,bend};
}

export function contact(player,t,event,left,near=false,wires){
  const d=event[left?4:6];
  const base=knuckle(wristAt(player,t),left,d,near);
  const tip=left?boardPoint(event,wires):nailPoint(event,near,wires);
  return articulate(base,tip,d,left,player.digits[d]);
}
