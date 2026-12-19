import type { FluteGeometry } from './fluteTrace';

// The four source groups differ only in x. Index each axis by signed
// reflection order + order, retaining the original double precision.
const order=16;
function ray(i:number,length:number,p:number,offset:number){
  return i*length+(i%2?length-p-offset:p+offset)-p;
}
const indices=Array.from({length:2*order+1},(_,i)=>i-order);
const vertical=indices.map(k=>{
  const nz=Math.abs(k),bottom=Math.floor((nz+Number(k<0))/2);
  return {dz:ray(k,7.8,1.56,0),top:nz-bottom,bottom};
});
const listeners=[28,34].map(angle=>{
  const sin=Math.sin(angle*Math.PI/180),cos=Math.cos(angle*Math.PI/180);
  const x=indices.map(i=>ray(i,11.6,4.8,1.524*sin));
  const y=indices.map(j=>{
    const dy=ray(j,16.7,4.6,1.524*cos);
    return {dy,projection:(j%2?-dy:dy)*cos};
  });
  return {sin,x,y};
});

// Unfold the gallery around four source groups. The direct wave is
// already in the Wasm output for all 18 apertures. These kernels start
// at the first reflection and contain only geometry and wall response.
function reflections(context:AudioContext,source:number){
  const rate=context.sampleRate, speed=343.233814;
  const buffer=context.createBuffer(2,Math.ceil((order+1)*16.7*rate/speed),rate);
  // room_boundary.diffuse_wall for absorption .12 (walls), .10 (floor).
  const wall=.01710236901719935, ground=.013982197392941084;
  function bounce(n:number,mu:number,y:number){
    if(n===0)return 1;
    const r=(mu-y)/(mu+y);
    return n===1?r:n===2?r**2:r**n;
  }
  for(const [channel,{sin,x,y}] of listeners.entries()){
    const ir=buffer.getChannelData(channel);
    for(let i=-order;i<=order;i++){
      const dx=x[i+order]!-source,projectionX=(i%2?-dx:dx)*sin;
      const nx=Math.abs(i),width=order-nx;
      for(let j=-width;j<=width;j++){
        const {dy,projection}=y[j+order]!,direction=projectionX+projection;
        const ny=Math.abs(j),height=width-ny;
        for(let k=-height;k<=height;k++){
          if(!i&&!j&&!k)continue;
          const {dz,top,bottom}=vertical[k+order]!,r=Math.hypot(dx,dy,dz);
          const cardioid=.5*(1+direction/r),mu=Math.abs(dz)/r;
          const gain=1.20410543/(4*Math.PI*r)*cardioid*bounce(nx,Math.abs(dx)/r,wall)*
            bounce(ny,Math.abs(dy)/r,wall)*(bounce(top,mu,wall)*bounce(bottom,mu,ground));
          const t=r*rate/speed,n=Math.floor(t);
          ir[n]=ir[n]!+gain*(1-(t-n));
          ir[n+1]=ir[n+1]!+gain*(t-n);
        }
      }
    }
  }
  return buffer;
}

export function gallery(ctx:AudioContext,node:AudioWorkletNode,geo:FluteGeometry){
  const room=ctx.createGain();
  const xs=geo.holes.map(row=>row[0]!);
  const mean=(a:number[])=>a.reduce((sum,x)=>sum+x,0)/a.length;
  const groups=[0,mean(xs.slice(0,6)),mean(xs.slice(6,12)),mean([...xs.slice(12),geo.length])];
  groups.forEach((x,k)=>{
    const path=ctx.createConvolver();
    path.normalize=false;
    path.buffer=reflections(ctx,x);
    node.connect(path,1+k);
    path.connect(room);
  });
  room.connect(ctx.destination);
  return room;
}
