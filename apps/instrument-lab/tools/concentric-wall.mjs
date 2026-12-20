// Open-ended cylinder under plane stress. The stress components are
// A ∓ B/r², so u(r)/r = (hoop - nu*radial)/E. Pressures are relative.
export function strain({E,nu},a,b,inside,outside,r){
  if(![E,nu,a,b,inside,outside,r].every(Number.isFinite)||
      !(E>0&&nu> -1&&nu<.5&&a>0&&b>a&&r>=a&&r<=b))throw Error("Invalid cylinder");
  const den=b*b-a*a;
  const A=(a*a*inside-b*b*outside)/den,B=(inside-outside)*a*a*b*b/den;
  return ((1-nu)*A+(1+nu)*B/(r*r))/E;
}

// Equal radial displacement at the interface for unit internal pressure.
export function jacket(inner,outer,a,b,c){
  const p=strain(inner,a,b,1,0,b)/(strain(outer,b,c,1,0,b)-strain(inner,a,b,0,1,b));
  if(!(p>0&&p<1))throw Error("Non-compressive socket contact");
  return {p,area:2*strain(inner,a,b,1,p,a)};
}

// The bores are parallel, nonoverlapping radial drills through one side.
// Their intersections with both cylindrical surfaces use horizontal chords.
// All lengths in one consistent unit. The result has that unit cubed.
export function drilledTube(a,b,start,end,drills){
  if(![a,b,start,end].every(Number.isFinite)||!(0<a&&a<b&&start<end))
    throw Error("Invalid tube");
  let volume=Math.PI*(b*b-a*a)*(end-start),moment=volume*(end+start)/2;
  const intervals=[];
  for(const [x,r] of drills){
    if(!(r>0&&r<a&&x-r>=start&&x+r<=end)||
        intervals.some(([u,v])=>x-r<v&&x+r>u))throw Error("Invalid or overlapping drill");
    intervals.push([x-r,x+r]);
    let hole=0;
    for(let j=0;j<1024;j++){
      const z=r*(j+.5)/1024;
      hole+=4*r/1024*Math.sqrt(r*r-z*z)*(Math.sqrt(b*b-z*z)-Math.sqrt(a*a-z*z));
    }
    volume-=hole;
    moment-=hole*x;
  }
  return {volume,x:moment/volume};
}

// Voxel quadrature for an arbitrary signed distance field symmetric in z.
export function symmetricSolid(sdf,start,end,radius,spacing){
  if(![start,end,radius,spacing].every(Number.isFinite)||start>=end||radius<=0||spacing<=0)
    throw Error("Invalid voxel bounds");
  let volume=0,moment=0;
  for(let x=start-spacing/2;x<end+spacing;x+=spacing){
    let count=0;
    for(let z=spacing/2;z<radius+spacing;z+=spacing)
      for(let y=-radius-spacing/2;y<radius+spacing;y+=spacing)
        count+=Math.min(1,Math.max(0,.5-sdf(x,y,z)/spacing));
    const slab=count*2*spacing**3;
    volume+=slab;
    moment+=x*slab;
  }
  if(!(volume>0))throw Error("Empty or nonfinite solid");
  return {volume,x:moment/volume};
}

// Harmonic pressure storage per unit volume is 1/K + (dA/dp)/A.
export function effectiveModulus(bulkPa,areaCompliance){
  if(!Number.isFinite(bulkPa)||!Number.isFinite(areaCompliance)||bulkPa<=0||areaCompliance<0)
    throw Error("Invalid wall or medium");
  return bulkPa/(1+areaCompliance*bulkPa);
}

// Length-average the free inner tube, overlapping joint and free outer
// tube. The sleeve and inner tube have the same bore radius at both ends.
export function sleevedTube(inner,outer,a,b,c,length,extension,joint){
  if(!(extension>=0&&joint>=0&&extension+joint<=length&&length>0))
    throw Error("Invalid sleeve overlap");
  const free=2*strain(inner,a,b,1,0,a),nose=2*strain(outer,a,c,1,0,a);
  const socket=jacket(inner,outer,a,b,c);
  const area=(nose*extension+socket.area*joint+free*(length-extension-joint))/length;
  const ringHz=Math.sqrt(inner.E/inner.rho)/(Math.PI*(a+b));
  const hoopRatio=(b*b+a*a)/(b*b-a*a);
  return {free,nose,socket,area,ringHz,hoopRatio};
}
