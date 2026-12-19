import type { FluteGeometry } from './fluteTrace';

// Unfold the gallery around four source groups. The direct wave is
// already in the Wasm output for all 18 apertures. These kernels start
// at the first reflection and contain only geometry and wall response.
function reflections(context:AudioContext,source:number){
  const size=[11.6,16.7,7.8],origin=[4.8,4.6,1.56];
  const order=16, rate=context.sampleRate, speed=343.233814;
  const buffer=context.createBuffer(2,Math.ceil((order+1)*16.7*rate/speed),rate);
  // room_boundary.diffuse_wall for absorption .12 (walls), .10 (floor).
  const wall=.01710236901719935, ground=.013982197392941084;
  function bounce(n:number,mu:number,y:number){
    if(n===0)return 1;
    const r=(mu-y)/(mu+y);
    return n===1?r:n===2?r**2:r**n;
  }
  for(const [channel,angle] of [28,34].entries()){
    const ir=buffer.getChannelData(channel);
    const sin=Math.sin(angle*Math.PI/180),cos=Math.cos(angle*Math.PI/180);
    const ray=(axis:number,i:number,offset:number)=>{
      const p=origin[axis]!, length=size[axis]!;
      return i*length+(i%2?length-p-offset:p+offset)-p;
    };
    for(let i=-order;i<=order;i++){
      const dx=ray(0,i,1.524*sin)-source;
      const nx=Math.abs(i),width=order-nx;
      for(let j=-width;j<=width;j++){
        const dy=ray(1,j,1.524*cos);
        const ny=Math.abs(j),height=width-ny;
        for(let k=-height;k<=height;k++){
          if(!i&&!j&&!k)continue;
          const dz=ray(2,k,0),r=Math.hypot(dx,dy,dz);
          const cardioid=.5*(1+((i%2?-dx:dx)*sin+(j%2?-dy:dy)*cos)/r);
          const nz=Math.abs(k),bottom=Math.floor((nz+Number(k<0))/2),mu=Math.abs(dz)/r;
          const gain=1.20410543/(4*Math.PI*r)*cardioid*bounce(nx,Math.abs(dx)/r,wall)*
            bounce(ny,Math.abs(dy)/r,wall)*(bounce(nz-bottom,mu,wall)*bounce(bottom,mu,ground));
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
