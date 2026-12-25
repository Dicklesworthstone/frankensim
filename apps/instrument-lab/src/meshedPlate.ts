import * as T from "three";

// Draw the very mesh that was solved: a plate of varying thickness, given
// as a triangulated midsurface in the x-z plane. Its cut edge is rounded
// with a small radius. All lengths share one unit.
export function outlineOf(faces:number[]) {
  // A boundary edge belongs to one triangle. Follow them head to tail.
  const next=new Map<number,number>(), seen=new Set<string>();
  for(let k=0;k<faces.length;k+=3)for(let j=0;j<3;j++)
    seen.add(faces[k+j]!+","+faces[k+(j+1)%3]!);
  for(const edge of seen){
    const [a,b]=edge.split(",").map(Number) as [number,number];
    if(!seen.has(b+","+a))next.set(a,b);
  }
  const loops:number[][]=[];
  while(next.size){
    const first=next.keys().next().value!, loop=[first];
    for(let k=next.get(first)!;k!==first;k=next.get(k)!){
      if(!next.has(k))throw new Error("The plate has an open edge");
      loop.push(k);
    }
    loop.forEach(k=>next.delete(k));
    loops.push(loop);
  }
  return loops;
}

export function meshedPlate(points:T.Vector3[],faces:number[],thickness:(node:number)=>number,
  {round=.0005,steps=4,texture=(x:number,depth:number,z:number):[number,number]=>[x+.4*depth,z+.4*depth]}={}) {
  const n=points.length, position:number[]=[], uv:number[]=[], index:number[]=[];
  const inset=new Map<number,T.Vector2>();        // unit step into the wood
  const loops=outlineOf(faces);
  for(const loop of loops)loop.forEach((k,i)=>{
    const a=points[loop[(i+loop.length-1)%loop.length]!]!,p=points[k]!,b=points[loop[(i+1)%loop.length]!]!;
    const left=(u:T.Vector3,w:T.Vector3)=>new T.Vector2(w.z-u.z,-(w.x-u.x)).normalize();
    inset.set(k,left(a,p).add(left(p,b)).normalize());
  });
  // The triangles may run either way round. Probe one edge for the wood.
  const [a,b,c]=faces as [number,number,number];
  const turn=(points[b]!.x-points[a]!.x)*(points[c]!.z-points[a]!.z)-(points[b]!.z-points[a]!.z)*(points[c]!.x-points[a]!.x);
  if(turn>0)inset.forEach(v=>v.negate());
  const put=(k:number,back:number,depth:number)=>{
    const p=points[k]!,step=inset.get(k),x=p.x+(step?back*step.x:0),z=p.z+(step?back*step.y:0);
    position.push(x,p.y+depth,z);uv.push(...texture(x,depth,z));
    return position.length/3-1;
  };
  for(const side of [1,-1])for(let k=0;k<n;k++)put(k,round,side*thickness(k)/2);
  // Seen from +y, a triangle that turns from x towards z faces away.
  for(let k=0;k<faces.length;k+=3){
    const [p,q,r]=faces.slice(k,k+3) as [number,number,number];
    if(turn>0)index.push(p,r,q,n+p,n+q,n+r);
    else index.push(p,q,r,n+p,n+r,n+q);
  }
  for(const loop of loops){
    // From one face over the rounded edge, down the wall, to the other.
    const rings=loop.map(k=>{
      const half=thickness(k)/2, ring=[k];
      for(const side of [1,-1])for(let j=side>0?1:0;j<=steps-(side>0?0:1);j++){
        const angle=(side>0?j:steps-j)/steps*Math.PI/2;
        ring.push(put(k,round*(1-Math.sin(angle)),side*(half-round*(1-Math.cos(angle)))));
      }
      return [...ring,n+k];
    });
    rings.forEach((from,i)=>{
      const to=rings[(i+1)%rings.length]!;
      for(let j=1;j<from.length;j++){
        const quad=[from[j-1]!,from[j]!,to[j-1]!, to[j-1]!,from[j]!,to[j]!];
        if(turn>0)quad.reverse();
        index.push(...quad);
      }
    });
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(position,3));
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.setIndex(index);
  g.computeVertexNormals();
  return g;
}
