// Unloaded chain geometry and its elastic offsets. Link lengths in
// the dimension card are in m. Positions are in mm, angles in radians.
const {hypot,cos,sin,atan2}=Math;

function flexion(d,left){
  return d?[.67,2.025]:[left?.16:.66,1.48];
}
export function spanLimits(d,model,left=false){
  const [q,a]=flexion(d,left);
  const [l,m,n]=model.slice(0,3).map(v=>1000*v);
  return [hypot(l+m*cos(a)+n*cos(a*(1+q)),m*sin(a)+n*sin(a*(1+q))),l+m+n];
}

// The first bisections visit the same angles for every link length.
// Store their exact cosines in tree order, rounding each midpoint as
// in the live search. Twelve levels cost 96 KiB per flexion ratio.
const levels=12;
function cosineTree(d){
  const [ratio,limit]=flexion(d,true);
  const tree=new Float64Array(3*(1<<levels));
  function fill(i,lo,hi){
    if(i>=1<<levels)return;
    const a=(lo+hi)/2;
    tree[3*i]=cos(a);
    tree[3*i+1]=cos(a*ratio);
    tree[3*i+2]=cos(a*(1+ratio));
    fill(2*i,lo,a);
    fill(2*i+1,a,hi);
  }
  fill(1,0,limit);
  return tree;
}
const fingers=cosineTree(1),opposingThumb=cosineTree(0);

// In a flexion plane, the squared distance between the two ends of
// this chain decreases monotonically over the admitted range.
export function articulate(base,tip,d,left,model,twist,elastic){
  const lengths=model.slice(0,3).map(v=>1000*v);
  const [l,m,n]=lengths;
  const [x,y,z]=tip.map((t,j)=>t-base[j]), r=hypot(x,y), reach=hypot(r,z);
  const open=l+m+n;
  const [coupling,limit]=flexion(d,left);
  // The opposing thumb wraps around the grip. The leading thumb
  // reaches forward, with most of the bend at its MCP joint. Let the
  // IP joint contribute when reaching back across the palm.
  const ratio=d||left?coupling:.24+.42*Math.min(1,Math.max(0,(.91-reach/open)/.20));
  let lo=0,hi=limit,i=0;
  if(d||left){
    const tree=d?fingers:opposingThumb;
    for(let j=1;i<levels;i++){
      const a=(lo+hi)/2,k=3*j;
      const h=l*l+m*m+n*n+2*(l*m*tree[k]+m*n*tree[k+1]+l*n*tree[k+2]);
      if(h>reach*reach){lo=a;j=2*j+1;}
      else{hi=a;j=2*j;}
    }
  }
  for(;i<24;i++){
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
  // side. Otherwise its shaft can catch a neighbour. Resolve the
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
  // Oppose from the radial border. With the opposite sign the first
  // metacarpal crosses the palm towards the little finger on the way
  // out to the support, even though the endpoint test still passes.
  const roll=twist??(d===0?(left?-1.21:.38):left?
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
