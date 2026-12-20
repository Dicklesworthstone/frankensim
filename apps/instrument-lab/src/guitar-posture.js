// Player geometry in mm, origin at the saddle projected onto the top.
// A material contact and the view use the SAME inverse kinematics.
// Each three-link chain has a plane of flexion and an abduction angle.
// A prescribed PIP:DIP coordination resolves the redundant degree of
// freedom. The Rust digit integrates deviations under the string force.
const {hypot,cos,sin,atan2,sqrt}=Math;
const offsets=[0, -29,-9,10,28];
const station=[39,12,-3,-18];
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

export function wireY(s,x){
  return ((s<6?s:5-s)-2.5)*(11.7+2.9*x/650);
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

export function boardPoint([,,s,f,,behind]){
  const x=-650*2**(-f/12)-behind;
  return [x,wireY(s,x),7.5];
}

export function nailPoint([,s,f,,,point,d],near){
  const x=-stationAt(point,d,near);
  const lift=(f?7.46:8.19)-11.35;
  return [x,wireY(s,x),11.35-lift*x*2**(f/12)/650];
}

export function knuckle([x,y,r,v,slope],left,d,near){
  if(left){
    if(!d)return [x-23, y+1, -65];
    const off=offsets[d];
    return [x+off*cos(slope),y+off*sin(slope)+[0,0,2,1,-3][d],22];
  }
  const center=-r*(near?.51:1);
  if(!d)return [center-24,v-56,68];
  return [center+[0,-16,1,17,32][d],v+[0,-3,0,4,6][d],[0,67,69,67,62][d]];
}

// In a flexion plane, the squared distance between the two ends of
// this chain decreases monotonically over the admitted range.
export function articulate(base,tip,d,left,model){
  const lengths=model.slice(0,3).map(v=>1000*v);
  const [l,m,n]=lengths;
  const [x,y,z]=tip.map((t,j)=>t-base[j]), r=hypot(x,y), reach=hypot(r,z);
  const ratio=d?.67:.66;
  const open=l+m+n;
  let lo=0,hi=d?2.025:1.48;
  for(let i=0;i<24;i++){
    const a=(lo+hi)/2;
    const h=l*l+m*m+n*n+2*(l*m*cos(a)+m*n*cos(a*ratio)+l*n*cos(a*(1+ratio)));
    if(h>reach*reach)lo=a;
    else hi=a;
  }
  const pip=(lo+hi)/2,dip=pip*ratio;
  const turn=atan2(m*sin(pip)+n*sin(pip+dip),l+m*cos(pip)+n*cos(pip+dip));
  const side=d?1:-1;
  const a=atan2(z,r)+turn*side;
  const angles=[a,a-pip*side,a-(pip+dip)*side];
  const plane=[r?x/r:0,r?y/r:1];
  const joints=[base];
  for(let i=0;i<3;i++){
    const length=lengths[i],p=joints[i],depth=length*cos(angles[i]);
    joints.push([p[0]+depth*plane[0],p[1]+depth*plane[1],p[2]+length*sin(angles[i])]);
  }
  const error=hypot(...joints[3].map((q,j)=>q-tip[j]));
  return {d,left,angles,plane,joints,reach,open,error,pip,dip};
}

export function contact(player,t,event,left,near=false){
  const d=event[left?4:6];
  const base=knuckle(wristAt(player,t),left,d,near);
  const tip=left?boardPoint(event):nailPoint(event,near);
  return articulate(base,tip,d,left,player.digits[d]);
}
