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

// The outline of a part that was read off a raster climbs in steps. Draw the
// smoothest outline that stays within a given distance of the solved one.
// Inner nodes and held ones do not move. A triangle at the edge is cut into
// a fan along the new outline. Each point lies between two solved nodes, so
// whatever is known at the nodes can be drawn on the finer edge as well.
export function fairPlate(points:T.Vector3[],faces:number[],
  {within,spacing,held=new Set<number>()}:{within:number;spacing:number;held?:Set<number>}) {
  const between=points.map((_,k):[a:number,b:number,share:number]=>[k,k,0]);
  const drawn=points.map(p=>p.clone()), cut=[...faces];
  const element=Array.from({length:faces.length/3},(_,i)=>i);
  const owner=new Map<string,number>();
  const own=(i:number)=>{
    for(let j=0;j<3;j++)owner.set(cut[3*i+j]!+","+cut[3*i+(j+1)%3]!,i);
  };
  element.forEach(i=>own(i));
  for(const loop of outlineOf(faces)){
    const line:number[]=[];
    loop.forEach((a,k)=>{
      const b=loop[(k+1)%loop.length]!, from=points[a]!, to=points[b]!;
      const parts=held.has(a) && held.has(b) ? 1 : Math.max(1,Math.ceil(from.distanceTo(to)/spacing));
      const chain=[a];
      for(let j=1;j<parts;j++){
        chain.push(drawn.length);
        between.push([a,b,j/parts]);
        drawn.push(from.clone().lerp(to,j/parts));
      }
      line.push(...chain);
      if(parts===1)return;
      chain.push(b);
      const first=owner.get(a+","+b)!;
      const c=cut.slice(3*first,3*first+3).find(i=>i!==a && i!==b)!;
      for(let j=0;j<parts;j++){
        const i=j ? element.length : first;
        if(j)element.push(element[first]!);
        cut.splice(3*i,3,chain[j]!,chain[j+1]!,c);
        own(i);
      }
    });
    if(within<=0)continue;
    // Descend the bending energy of the line. After every step bring each
    // point back to within the distance allowed.
    const n=line.length, x0=line.map(k=>drawn[k]!.x), z0=line.map(k=>drawn[k]!.z), x=[...x0], z=[...z0];
    const bend=(v:number[])=>v.map((_,i)=>v[(i+n-1)%n]!+v[(i+1)%n]!-2*v[i]!);
    for(let step=0;step<300;step++){
      const bx=bend(bend(x)), bz=bend(bend(z));
      for(let i=0;i<n;i++){
        if(held.has(line[i]!))continue;
        const dx=x[i]!-.06*bx[i]!-x0[i]!, dz=z[i]!-.06*bz[i]!-z0[i]!;
        const back=Math.min(1,within/(Math.hypot(dx,dz)||1));
        x[i]=x0[i]!+back*dx;
        z[i]=z0[i]!+back*dz;
      }
    }
    line.forEach((k,i)=>{drawn[k]!.x=x[i]!;drawn[k]!.z=z[i]!;});
  }
  // Where a step was cut off, its triangle now folds over the next one.
  // Exchange the edge the two share for the other diagonal, as long as that
  // unfolds a definite area: on a mere difference in rounding two triangles
  // could change places for ever. The ground belongs to the triangle below.
  const step=1e-6*within**2;
  const twice=(p:T.Vector3[],a:number,b:number,c:number)=>
    (p[b]!.x-p[a]!.x)*(p[c]!.z-p[a]!.z)-(p[b]!.z-p[a]!.z)*(p[c]!.x-p[a]!.x);
  const way=Math.sign(twice(points,faces[0]!,faces[1]!,faces[2]!));
  const area=(a:number,b:number,c:number)=>way*twice(drawn,a,b,c);
  const fold=(a:number,b:number,c:number)=>Math.max(0,-area(a,b,c));
  for(let folded=within>0;folded;){
    folded=false;
    for(const i of element.keys())for(let j=0;j<3;j++){
      const [a,b,c]=[0,1,2].map(k=>cut[3*i+(j+k)%3]!) as [number,number,number];
      if(area(a,b,c)>0)break;
      const other=owner.get(b+","+a);
      if(other===undefined)continue;
      const d=cut.slice(3*other,3*other+3).find(k=>k!==a && k!==b)!;
      if(fold(a,d,c)+fold(d,b,c)>fold(a,b,c)+fold(b,a,d)-step)continue;
      cut.splice(3*i,3,a,d,c);
      cut.splice(3*other,3,d,b,c);
      element[i]=element[other]!;
      owner.delete(a+","+b);
      owner.delete(b+","+a);
      own(i);
      own(other);
      folded=true;
      break;
    }
  }
  return {points:drawn,faces:cut,element,between};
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
