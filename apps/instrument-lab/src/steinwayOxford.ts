// The last is defined with the shoe flat. Each station specifies, in mm,
// distance from the heel bearing, lateral shift, half-width, seat of the
// welt, dorsal height and the angular opening for the foot. Both shoes
// use the same last with the medial arch and toe box mirrored.
import * as T from "three";
import {assemble, line, material, mesh, rim, tau, v, type Finishes} from "./steinwayCraft";

const last=[
  [-40,0,.4,-5,17,0],[-39,0,9,-9,31,0],[-36,0,18,-11,42,0],
  [-31,0,24,-12,49,.21],[-24,0,29,-12,51,.73],[-12,0,33,-12,52,1.1],
  [4,0,35,-12,55,1.15],[22,0,35,-12,61,1.04],[40,1,34,-12,66,.73],
  [54,2,34,-12,69,.18],[60,3,35,-12,69,0],[78,5,36,-13,63,0],
  [99,6,38,-16,53,0],[121,6,41,-20,42,0],[142,6,45,-23,34,0],
  [161,5,49,-25,29,0],[180,3,51,-26,26,0],[198,0,51,-26,24,0],
  [212,-2,50,-26,23,0],[228,-5,46,-25,21,0],[243,-9,40,-23,19,0],
  [257,-12,33,-20,17,0],[267,-14,26,-17,13,0],[274,-16,17,-14,9,0],
  [278,-17,7,-11,5,0],[279,-17,.4,-8,0,0]
] as const;
const pow=(a:number,p:number)=>Math.sign(a)*Math.pow(Math.abs(a),p);

function station(z:number){
  let i=1;
  while(i<last.length-1&&z>last[i]![0])i++;
  const a=last[i-1]!,b=last[i]!,l=last[Math.max(0,i-2)]!,r=last[Math.min(last.length-1,i+1)]!;
  const dz=b[0]-a[0],t=T.MathUtils.clamp((z-a[0])/dz,0,1);
  function value(j:number){
    const u=(b[j]!-l[j]!)/(b[0]-l[0]);
    const v=(r[j]!-a[j]!)/(r[0]-a[0]);
    return a[j]!+(b[j]!-a[j]!)*t*t*(3-2*t)+dz*t*(1-t)*(u*(1-t)-v*t);
  }
  return {mid:value(1),w:value(2),base:Math.max(-26,value(3)),top:value(4),mouth:Math.max(0,value(5))};
}

// Keep a common UV seam along the throat, with an actual opening in
// the upper. The outsole wraps underneath the toe, with a separate heel.
function surface(g:T.Group,m:T.Material,f:(q:number,t:number)=>T.Vector3,n=112,k=52){
  const p=[],ix=[],uv=[];
  for(let i=0;i<=n;i++)for(let j=0;j<=k;j++){
    const v=f(i/n,j/k);
    p.push(v.x,v.y,v.z);uv.push(i/n,j/k);
    const a=i*(k+1)+j;
    if(i&&j)ix.push(a-k-2,a-k-1,a-1,a-1,a-k-1,a);
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute("position",new T.Float32BufferAttribute(p,3));
  geo.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  geo.setIndex(ix);geo.computeVertexNormals();
  mesh(g,geo,m);
}

export function oxford(parent:T.Group,m:Pick<Finishes,"bronze">,side:number){
  const leather=material(0x291b17,.34),toe=material(0x251916,.26),welt=material(0x43291e,.53);
  const sole=material(0x140f0d,.62),lace=material(0x171214,.71),thread=material(0x573c2d,.72);
  leather.side=toe.side=T.DoubleSide;
  const point=(x:number,y:number,z:number)=>v(x*.001,y*.001,-z*.001);
  function upper(z:number,a:number,d=0){
    const {mid,w,base,top}=station(z);
    const t=Math.cos(a),u=Math.sin(a);
    const arch=Math.exp(-(((z-99)/41)**2));
    const radius=w*(.97-.096*t+.035*(1-t*t))+(d*.77);
    const x=side*mid+radius*pow(u,.83);
    const y=base+(top-base)*(.5+.5*pow(t,t>0?.86:.38))+d*t;
    return point(x,y+4*arch*Math.max(0,-u*side),z);
  }
  function skin(q:number,t:number){
    const {mouth}=station(q);
    // Open only the upper quarter panels. Sliding the whole ring
    // through the break between upper and sole left a kink in the side.
    const quarter=Math.max(0,1-4*Math.min(t,1-t));
    return upper(q,tau*t+(t<.5?mouth:-mouth)*quarter**1.24);
  }
  const lastMesh=assemble(parent,g=>{
    surface(g,leather,(q,t)=>skin(-40+319*q,t),144,64);
    // Two courses of stitching on the cap, with a shallow raised edge.
    const cap=(q:number,t:number)=>{
      const a=tau*t,z=180+6*Math.sin(a)*side;
      return upper(z+(279-z)*q,a,.86);
    };
    surface(g,toe,cap,52,64);
    for(const s of [0,.024,.045]){
      line(g,s?thread:welt,Array.from({length:65},(_,i)=>cap(s,i/64)),s?.00032:.00072,6,1);
    }
    for(const [y,h,flare,mat] of [[-3.3,2.7,1.7,sole],[-.2,1,2.2,welt],[1.1,.46,2.1,thread]] as const){
      surface(g,mat,(q,t)=>{
        const z=-40+319*q,{mid,w,base}=station(z);
        return point(mid*side+(w+flare)*pow(Math.sin(t*tau),.38),
          y+base+h*pow(Math.cos(t*tau),.21),z);
      },116,36);
    }
    surface(g,sole,(q,t)=>{
      const z=-36+88*q;
      const {mid,w}=station(z);
      const r=Math.sqrt(Math.max(0,1-((q-.54)/.54)**8));
      const top=-15;
      const bottom=-Math.min(32,z<0?Math.sqrt(Math.max(0,32**2-z*z)):32);
      const b=Math.min(top-.5,bottom);
      return point(side*mid+r*(w-1)*pow(Math.sin(t*tau),.32),
        .5*(top+b+(top-b)*pow(Math.cos(t*tau),.24)),z);
    },52,40);
    // Turned collar, quarter panels and the folded tongue underneath.
    for(const sign of [-1,1]){
      const collar=Array.from({length:50},(_,i)=>skin(-35+i*1.9,sign===1?0:1));
      line(g,leather,collar,.002,12,2);
      const seam=Array.from({length:28},(_,i)=>{
        const t=i/27;
        return upper(47+93*t,sign*(.66+t*t*1.91),.59);
      });
      line(g,welt,seam,.00084,8,1);
      line(g,leather,Array.from({length:26},(_,i)=>upper(56+2.54*i,sign*(.25+.003*i),1)),.0025,10,2);
    }
    surface(g,welt,(q,t)=>upper(47+76*q,(t-.5)*.7,1.05),30,18);
    for(let j=0;j<5;j++)for(const s of [-1,1]){
      const z=64+11*j;
      const hole=upper(z,s*.302,2.2);
      const dx=upper(z,s*.302+.01).sub(upper(z,s*.302-.01));
      const dz=upper(z+1,s*.302).sub(upper(z-1,s*.302));
      rim(g,m.bronze,hole,.0021,.00054,dx.cross(dz).normalize(),14);
      const points=Array.from({length:13},(_,i)=>{
        const q=i/12;
        return upper(z+(j<4?11:0)*q,s*.302*(1-q*2),2.9+(.95+.8*s)*Math.sin(Math.PI*q));
      });
      line(g,lace,points,.00104,7,1);
    }
  });
  const vertices=lastMesh.children.map(o=>{
    const attr=(o as T.Mesh).geometry.getAttribute("position") as T.BufferAttribute;
    const moving=[];
    for(let i=0;i<attr.count;i++){
      const y=attr.getY(i),z=-attr.getZ(i);
      const weight=T.MathUtils.smoothstep(-y,.009,.027)*(1-T.MathUtils.smoothstep(Math.abs(z-.183),.017,.054));
      if(weight>0)moving.push({i,y,weight});
    }
    return {attr,moving};
  }).filter(a=>a.moving.length);
  let lastDepth=0;
  return (depth:number)=>{
    if(depth===lastDepth)return;
    for(const {attr,moving} of vertices){
      for(const {i,y,weight} of moving)attr.setY(i,y+weight*depth);
      attr.needsUpdate=true;
    }
    lastDepth=depth;
  };
}
