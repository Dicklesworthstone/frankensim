// Cut each post of the unrolled sheet at the edge of a chimney. Rows have
// different numbers of vertices. Join them in angle order to keep each
// opening round right down to the two tangencies at its ends.
import * as T from "three";
import {axis, length, ports, radius, sections, skin, tau, rad, clamp} from "./card";
const seam=190*rad;
const windows=ports.map(port=>({...port,a:(port.angle+tau-seam)%tau}));
const grid=[...new Set([...Array.from({length:96},(_,i)=>tau*i/96),...windows.map(w=>w.a)])].sort((a,b)=>a-b);
const stations=[...new Set([...sections.map(p=>p.s),
  ...Array.from({length:Math.ceil((length-44)/3)},(_,i)=>44+i*3),
  ...Array.from({length:80},(_,i)=>length-(i+1)*.39),
  ...windows.flatMap(p=>Array.from({length:21},(_,i)=>p.s+p.r*Math.cos(i*Math.PI/20)))])].sort((a,b)=>a-b);

export function sheet(inside:boolean){
  const pos:number[]=[],normal:number[]=[],uv:number[]=[],index:number[]=[],color:number[]=[];
  const roll=(s:number)=>{
    const r=radius(s)+(inside?0:skin),f=axis(s);
    // Average the surface normal over the polishing radius at the rim.
    // The stations and the acoustic cross sections are unchanged.
    const eps=s>674?3.6:.035,top=Math.min(s+eps,length);
    const slope=(radius(top)-radius(s-eps))/(top-s+eps);
    const points=new Map<number,number>();
    function vertex(a:number){
      const prev=points.get(a);
      if(prev!==undefined)return prev;
      const az=seam+a, n=f.normal(az),p=f.point(az,r);
      const idx=pos.length/3;
      pos.push(p.x,p.y,p.z);
      n.addScaledVector(f.t,-slope).normalize();
      if(inside)n.negate();
      normal.push(n.x,n.y,n.z);
      uv.push(a/tau,(s-44)/(length-44));
      const sky=clamp(1-(length-s)/Math.hypot(length-s,r));
      const shade=inside?.021+.92*sky:1;
      color.push(shade,shade,shade);
      points.set(a,idx);
      return idx;
    }
    const span=(w:typeof windows[number],dir:number)=>{
      const y=Math.sqrt(Math.max(0,w.r*w.r-(w.s-s)**2));
      return w.a+dir*Math.asin(Math.min(1,y/r));
    };
    function arc(lo:number,hi:number){
      const angle=[lo,...grid.filter(t=>t>lo+1e-7&&t<hi-1e-7),hi];
      return {angle,vertices:angle.map(vertex)};
    }
    return {span,arc,s};
  };
  let prev=roll(stations[0]!);
  for(const s of stations.slice(1)){
    const next=roll(s),mid=(prev.s+s)/2;
    const open=windows.filter(w=>Math.abs(w.s-mid)<w.r).sort((a,b)=>a.a-b.a);
    let lo=0,bot=0;
    for(let k=0;k<=open.length;k++){
      const w=open[k];
      const a=prev.arc(lo,w?prev.span(w,-1):tau),b=next.arc(bot,w?next.span(w,-1):tau);
      let i=0,j=0;
      while(i+1<a.vertices.length||j+1<b.vertices.length){
        const l=a.vertices[i]!,r=b.vertices[j]!;
        const q=(a.angle[i+1]??Infinity)<(b.angle[j+1]??Infinity)?a.vertices[++i]!:b.vertices[++j]!;
        if(inside)index.push(l,r,q);else index.push(l,q,r);
      }
      if(w){lo=prev.span(w,1);bot=next.span(w,1);}
    }
    prev=next;
  }
  const mesh=new T.BufferGeometry();
  for(const [key,data,dim] of [["position",pos,3],["normal",normal,3],["color",color,3],["uv",uv,2]] as const)
    mesh.setAttribute(key,new T.Float32BufferAttribute(data,dim));
  mesh.setIndex(index);
  return mesh;
}

// The inner sleeve seats on the cut edge of the cone, not on a flat
// disk. At the bow each side of a socket sits at a different elevation.
export function socket(p:typeof ports[number]){
  const pos:number[]=[],tri:number[]=[],uv:number[]=[];
  const count=40, wall=Math.min(.51,p.r*.23);
  for(let i=0;i<=count;i++){
    const a=tau*i/count,dx=Math.cos(a),dy=Math.sin(a);
    for(const [offset,top] of [[-.02,0],[-.02,1],[wall,1],[wall,0]] as const){
      const u=p.r+offset,s=p.s+u*dx,r=radius(s);
      const at=top?p.rim.clone().addScaledVector(p.t,u*dx).addScaledVector(p.side,u*dy):
        axis(s).point(p.angle+Math.asin(clamp(u*dy/r,-1,1)),r-.04);
      pos.push(at.x,at.y,at.z);uv.push(i/count,top);
    }
    if(i>0)for(let k=0;k<3;k++){
      const j=4*i+k;
      tri.push(j-4,j,j+1,j+1,j-3,j-4);
    }
  }
  const mesh=new T.BufferGeometry();
  mesh.setAttribute("position",new T.Float32BufferAttribute(pos,3));
  mesh.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  mesh.setIndex(tri);
  mesh.computeVertexNormals();
  return mesh;
}
