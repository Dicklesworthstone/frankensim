import * as T from "three";
import {decode, type Cycle, type Field} from "./violinReplay.ts";

// Shell coordinates are (x, inward, length), stage coordinates
// (x, length, outward). Each triangle has an independent strain
// tensor. Sharing display vertices would smear across element edges.
export function flex(vertices:T.Vector3[],faces:number[]){
  const count=vertices.length, n=faces.length;
  const xyz=new T.BufferAttribute(new Float32Array(3*n),3);
  const rgb=new T.BufferAttribute(new Float32Array(3*n),3);
  const geo=new T.BufferGeometry();
  geo.setAttribute("position",xyz);geo.setAttribute("color",rgb);
  const material=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,
    polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:2});
  const mesh=new T.Mesh(geo,material);
  mesh.frustumCulled=false;
  const edges=new T.BufferGeometry();
  edges.setAttribute("position",xyz);
  // Colour is discontinuous across elements, position is not. Draw a
  // shared edge only once, including when its neighbours have opposite strain.
  const seen=new Set<number>(),segments:number[]=[];
  for(let i=0;i<n;i++){
    const j=i%3===2?i-2:i+1,a=faces[i]!,b=faces[j]!;
    const key=Math.min(a,b)*count+Math.max(a,b);
    if(!seen.has(key)){seen.add(key);segments.push(i,j)}
  }
  edges.setIndex(segments);
  const lines=new T.LineSegments(edges,new T.LineBasicMaterial({color:0xd0e7ee,
    transparent:true,opacity:.52,depthWrite:false}));
  lines.frustumCulled=false;
  mesh.add(lines);
  const delta=new Float64Array(3*count);
  const strain=new Float64Array(n/3);
  const minor=new Float64Array(n/3),angle=new Float64Array(n/3);
  // One large element per 5 mm cell. Keep the choice fixed as the
  // bridge moves so a change of sign cannot make the arrows jump.
  const centres=new Map<string,{id:number;area:number}>();
  for(let i=0;i<n;i+=3){
    const a=vertices[faces[i]!]!,b=vertices[faces[i+1]!]!,c=vertices[faces[i+2]!]!;
    const area=Math.abs((b.x-a.x)*(c.z-a.z)-(b.z-a.z)*(c.x-a.x));
    if(!area)throw Error("Degenerate bridge triangle");
    const cell=Math.round((a.x+b.x+c.x)/.015)+"/"+Math.round((a.z+b.z+c.z)/.015);
    if((centres.get(cell)?.area??0)<area)centres.set(cell,{id:i/3,area});
  }
  const cold=new T.Color("#48e4e2"),hot=new T.Color("#ff833b"),zero=new T.Color("#12243f");
  const tint=new T.Color(), gold=new T.Color("#fff4d1");
  let selected=-1, peak=0;
  // A fixed material line avoids switching axes when the two principal
  // strains trade places. Project each mode once, then combine at 96 kHz.
  function history(f:Field,cycle:Cycle,id:number,vertical:boolean){
    const a=faces[3*id]!,b=faces[3*id+1]!,c=faces[3*id+2]!;
    const p=vertices[a]!,r=vertices[b]!,s=vertices[c]!;
    const x=r.x-p.x,y=r.z-p.z,u=s.x-p.x,v=s.z-p.z;
    const det=x*v-y*u;
    const factors=new Float64Array(f.meta.modes);
    for(let k=0;k<factors.length;k++){
      const j=k*3*count+(vertical?1:0),d=f.bridge[j+3*a]!;
      const ab=f.bridge[j+3*b]!-d,ac=f.bridge[j+3*c]!-d;
      // The second shell coordinate points inward.
      factors[k]=1e6*(vertical?u*ab-x*ac:v*ab-y*ac)/det;
    }
    const values=new Float64Array(cycle.end-cycle.start);
    let low=0,high=0;
    for(let i=0;i<values.length;i++){
      let value=0;
      for(let k=0;k<factors.length;k++)value+=factors[k]!*cycle.read(cycle.start+i,44+k);
      values[i]=value;
      if(value<values[low]!)low=i;
      if(value>values[high]!)high=i;
    }
    return {values,low,high};
  }
  const outline=new T.Line(new T.BufferGeometry().setFromPoints(Array.from({length:4},()=>new T.Vector3())),
    new T.LineBasicMaterial({color:0xffefcf,depthTest:false,depthWrite:false}));
  outline.frustumCulled=false;outline.renderOrder=5;mesh.add(outline);
  function update(f:Field,frame:number,gain:number,wire:boolean,coordinates?:Float32Array){
    if(f.meta.nodes!==count)throw Error("Bridge mesh mismatch");
    return deform(f.bridge,f.meta.modes,
      k=>coordinates?.[k]??decode(f.q[frame*f.meta.modes+k]!,f.meta.qscale[k]!),gain,wire);
  }
  // The bridge basis is common to packed and direct modal coordinates.
  function deform(bridge:Float32Array,modes:number,coordinate:(k:number)=>number,gain:number,wire:boolean){
    if(bridge.length!==modes*3*count)throw Error("Bridge basis mismatch");
    lines.visible=wire;
    delta.fill(0);
    const stride=3*count;
    for(let k=0;k<modes;k++){
      const q=coordinate(k);
      if(!q)continue;
      for(let j=0;j<stride;j++)delta[j]=delta[j]!+q*bridge[stride*k+j]!;
    }
    for(let i=0;i<n;i++){
      const j=faces[i]!, p=vertices[j]!;
      xyz.setXYZ(i,p.x+gain*delta[j*3]!,p.y+gain*delta[j*3+2]!,p.z-gain*delta[j*3+1]!);
    }
    peak=0;
    for(let i=0;i<n;i+=3){
      const a=faces[i]!,b=faces[i+1]!,c=faces[i+2]!;
      const p=vertices[a]!,r=vertices[b]!,s=vertices[c]!;
      // Linear small strain on the flat bridge midsurface. The
      // deformed display gain never enters this calculation.
      const x=r.x-p.x,y=r.z-p.z,u=s.x-p.x,v=s.z-p.z;
      const det=x*v-y*u;
      const ab=delta[b*3]!-delta[a*3]!,ac=delta[c*3]!-delta[a*3]!;
      const db=delta[a*3+1]!-delta[b*3+1]!,dc=delta[a*3+1]!-delta[c*3+1]!;
      const xx=(v*ab-y*ac)/det,zz=(x*dc-u*db)/det;
      const xz=(x*ac-u*ab+v*db-y*dc)/(2*det);
      const mean=(xx+zz)/2,radius=Math.hypot((xx-zz)/2,xz);
      const signed=mean<0?-radius:radius;
      const value=1e6*(mean+signed);
      strain[i/3]=value;
      minor[i/3]=1e6*(mean-signed);
      // Principal lines are unoriented. atan2 gives twice the angle
      // of the larger eigenvalue. Swap axes if compression dominates.
      // An isotropic strain has no distinguished direction.
      angle[i/3]=radius>1e-12?.5*Math.atan2(2*xz,xx-zz)+(mean<0?Math.PI/2:0):NaN;
      if(Math.abs(value)>Math.abs(strain[peak]!))peak=i/3;
      const w=Math.abs(value);
      tint.copy(zero).lerp(value<0?cold:hot,1-Math.exp(-w/2));
      if(selected===i/3)tint.lerp(gold,.55);
      for(let k=i;k<i+3;k++)rgb.setXYZ(k,tint.r,tint.g,tint.b);
    }
    xyz.needsUpdate=rgb.needsUpdate=true;
    const id=selected>=0?selected:peak,attr=outline.geometry.getAttribute("position");
    for(let i=0;i<4;i++){
      const j=id*3+i%3;
      attr.setXYZ(i,xyz.getX(j),xyz.getY(j),xyz.getZ(j));
    }
    attr.needsUpdate=true;
    return {id,value:strain[id]!,other:minor[id]!,angle:angle[id]!,peak:strain[peak]!,locked:selected>=0};
  }
  // Project the material directions from the reference plane at the
  // displayed centroid. The flex magnifier must not rotate the tensor.
  function directions(mark:(p:T.Vector3,axis:T.Vector3,value:number,focus:boolean)=>void){
    const id=selected>=0?selected:peak;
    const p=new T.Vector3(),axis=new T.Vector3(),v=new T.Vector3();
    function draw(i:number){
      const a=angle[i]!;
      if(!Number.isFinite(a))return;
      p.set(0,0,0);
      for(let j=0;j<3;j++)p.add(v.fromBufferAttribute(xyz,3*i+j));
      p.divideScalar(3);
      mark(p,axis.set(Math.cos(a),0,Math.sin(a)),strain[i]!,i===id);
      if(i===id)mark(p,axis.set(-Math.sin(a),0,Math.cos(a)),minor[i]!,true);
    }
    for(const cell of centres.values())if(cell.id!==id)draw(cell.id);
    draw(id);
  }
  function pick(camera:T.Camera,x:number,y:number){
    geo.computeBoundingSphere();
    const ray=new T.Raycaster();
    ray.setFromCamera(new T.Vector2(x,y),camera);
    const hit=ray.intersectObject(mesh,false)[0]?.faceIndex??-1;
    selected=selected===hit?-1:hit;
  }
  // Keep the live view readable even at the whole-instrument scale.
  function thumbnail(c:CanvasRenderingContext2D){
    const width=c.canvas.width,height=c.canvas.height;
    c.clearRect(0,0,width,height);
    const scale=Math.min(width/.05,height/.039);
    for(let i=0;i<n;i++){
      if(i%3===0)c.beginPath();
      c.lineTo(width/2+scale*xyz.getX(i),height/2+scale*(.037-xyz.getZ(i)));
      if(i%3===2){
        c.closePath();
        c.fillStyle=tint.fromBufferAttribute(rgb,i).getStyle();c.fill();
        c.strokeStyle=c.fillStyle;c.lineWidth=1;c.stroke();
      }
    }
  }
  return {mesh,update,deform,pick,thumbnail,directions,history,
    pinPeak(){selected=selected<0?peak:-1}};
}
