import * as T from "three";
import { mergeAttributes, mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { CHIMNEY, gapAt, KEYS, NODES, START, type Geometry } from "./engine";

// Drawing coordinates are millimetres, x=0 at the barrel entry. Downstream
// of the mouthpiece, all bore and chimney coordinates come from the solver.
const vec = (x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const radial = (x:number, r:number, a:number)=>vec(x,r*Math.sin(a),r*Math.cos(a));
const up=vec(0,1,0), axis=vec(1,0,0), front=vec(0,0,1);
const metal = (color:number, roughness:number, metalness=0.93)=>
  new T.MeshStandardMaterial({color,metalness,roughness,side:T.DoubleSide});
const silver=metal(0xcbd5d9,0.14);
const satin=metal(0x8b9999,0.32);
const brass=metal(0xd7a35d,0.25,0.83);
const pad=metal(0xc7a476,0.68,0);
const cork=metal(0xac753f,0.82,0);
const cane=metal(0xdca963,0.54,0.05);
const finishes={cane,coated:metal(0x363131,0.33,0.02),polymer:metal(0xf1dbab,0.38,0.02)};
const bore=metal(0x171411,0.6,0.04);
const ebonite=metal(0x15191b,0.18,0.12);
const wood=metal(0x181411,0.37,0.05);
const black=metal(0x080908,0.6,0.06);
const pressure=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide});
// Moving parts read the stationary depth texture. Keep their finishes
// separate from the meshes that write that texture in the first pass.
const keyFinish=new Map([silver,satin,pad,cork].map(m=>[m,m.clone()]));
const warm=new T.Color(0xffb34e), cool=new T.Color(0x46e0de), zero=new T.Color(0x1f3c40);

// Fine lengthwise grain follows the profile UV. It modulates only the finish.
const grain=new Uint8Array(512*64*4);
for(let v=0;v<64;v++) for(let u=0;u<512;u++) {
  const a=u*Math.PI/256, b=v*Math.PI/32;
  const z=194+23*Math.sin(131*a+.8*Math.sin(b))+13*Math.sin(57*a-1.4*Math.cos(2*b))
    +14*Math.cos(31*a+.5*Math.sin(b))+9*Math.sin(231*a);
  grain.set([z,z*.95,z*.9,255],(v*512+u)*4);
}
const texture=new T.DataTexture(grain,512,64);
texture.magFilter=T.LinearFilter;
texture.minFilter=T.LinearMipmapLinearFilter;
texture.generateMipmaps=texture.needsUpdate=true;
texture.wrapS=texture.wrapT=T.RepeatWrapping;
wood.map=texture; wood.roughnessMap=texture;

// Write rebased indices straight into the final buffer, avoiding a large
// temporary number[] for each finish. Leave other layouts to Three.
export function mergeParts(list:T.BufferGeometry[]) {
  const names=Object.keys(list[0]!.attributes);
  let count=0, vertices=0, wide=false;
  for(const piece of list) {
    const index=piece.index;
    if(!index || index.itemSize!==1 || index.normalized ||
      !(index.array instanceof Uint16Array || index.array instanceof Uint32Array) ||
      !piece.attributes.position || Object.keys(piece.attributes).length!==names.length ||
      names.some(name=>!(piece.attributes[name] instanceof T.BufferAttribute)) ||
      piece.morphTargetsRelative || Object.keys(piece.morphAttributes).length)
      return mergeGeometries(list);
    count+=index.count;
    // Three reserves 65535 for primitive restart. Unused vertices don't count.
    for(let i=index.count-1;!wide && i>=0;i--) wide=index.array[i]!+vertices>=65535;
    vertices+=piece.attributes.position.count;
  }
  const merged=new T.BufferGeometry();
  const index=wide?new T.Uint32BufferAttribute(count,1):new T.Uint16BufferAttribute(count,1);
  let cursor=0, offset=0;
  for(const piece of list) {
    const src=piece.index!.array;
    for(let i=0;i<src.length;i++) index.array[cursor++]=src[i]!+offset;
    offset+=piece.attributes.position!.count;
  }
  merged.setIndex(index);
  for(const name of names) {
    const attr=mergeAttributes(list.map(piece=>piece.attributes[name] as T.BufferAttribute));
    if(!attr) throw Error("Incompatible clarinet geometry");
    merged.setAttribute(name,attr);
  }
  return merged;
}

// Group the fixed pieces by finish. Key cups and the reed retain independent
// transforms, so moving a finger does not require rebuilding a mesh.
class Parts {
  private sets = new Map<T.Material,T.BufferGeometry[]>();
  private overview?:Parts;
  constructor(private readonly detail:"fixed"|"key"|"small"="fixed") {
    if(detail==="key")this.overview=new Parts("small");
  }
  put(material:T.Material,geometry:T.BufferGeometry) {
    const list=this.sets.get(material) ?? [];
    list.push(geometry);
    this.sets.set(material,list);
  }
  rod(a:T.Vector3,b:T.Vector3,r:number,mat:T.Material=silver,r2=r) {
    this.overview?.rod(a,b,r,mat,r2);
    const v=b.clone().sub(a);
    const sides=Math.max(r,r2)>2?64:36;
    const g=new T.CylinderGeometry(r2,r,v.length(),this.detail==="small"?sides/2:sides);
    g.applyQuaternion(new T.Quaternion().setFromUnitVectors(up,v.normalize()));
    this.put(mat,g.translate((a.x+b.x)/2,(a.y+b.y)/2,(a.z+b.z)/2));
  }
  // A hollow journal with rolled edges, in place of solid end caps
  // intersecting the axle. Both resolutions share the same profile.
  sleeve(){
    this.overview?.sleeve();
    const profile=[[1.22,-3.9],[1.63,-3.9],[1.78,-3.85],[1.87,-3.71],
      [1.87,-3.24],[1.78,-3.14],[1.78,-3.02],[1.87,-2.92]];
    const path=profile.concat(profile.slice().reverse().map(([r,x])=>[r!,-x!]));
    const g=new T.LatheGeometry(path.map(([r,x])=>new T.Vector2(r,x)),this.detail==="small"?24:56);
    this.put(silver,g.rotateZ(-Math.PI/2));
  }
  // Five hardware radii, each with one full grid and at most two overview grids.
  private static readonly balls=new Map<string,()=>T.BufferGeometry>();
  ball(p:T.Vector3,r:number,mat:T.Material=silver,sx=1,sy=1,sz=1) {
    this.overview?.ball(p,r,mat,sx,sy,sz);
    const small=this.detail==="small";
    const width=small?(sx>2?24:16):(r>3?48:24), height=small?10:(r>3?24:14);
    const key=`${r}/${width}/${height}`, copy=Parts.balls.get(key);
    const g=copy?copy():new T.SphereGeometry(r,width,height);
    if(!copy && (r===.48 || r===2.22 || r===1.08 || r===1.38 || r===3.7)) {
      // Keep Three's original radius rounding. Each attribute constructor
      // copies its input, so scale and translation never touch the template.
      const index=g.index!.array.slice(), position=g.attributes.position!.array.slice();
      const normal=g.attributes.normal!.array.slice(), uv=g.attributes.uv!.array.slice();
      Parts.balls.set(key,()=>new T.BufferGeometry()
        .setIndex(new T.Uint16BufferAttribute(index,1))
        .setAttribute("position",new T.Float32BufferAttribute(position,3))
        .setAttribute("normal",new T.Float32BufferAttribute(normal,3))
        .setAttribute("uv",new T.Float32BufferAttribute(uv,2)));
    }
    this.put(mat,g.scale(sx,sy,sz).translate(p.x,p.y,p.z));
  }
  ring(p:T.Vector3,normal:T.Vector3,r:number,t:number,mat:T.Material=silver) {
    this.overview?.ring(p,normal,r,t,mat);
    const g=this.detail==="small"?new T.TorusGeometry(r,t,8,28):
      new T.TorusGeometry(r,t,t>.5?16:10,r>20?192:r>9?144:r>3?64:36);
    g.applyQuaternion(new T.Quaternion().setFromUnitVectors(front,normal));
    this.put(mat,g.translate(p.x,p.y,p.z));
  }
  // A continuous rolled edge and domed lid, with the underside open onto
  // the pad. Stacking a capped cylinder on a flattened sphere leaves two
  // disks at the pad joint and a second skin cutting through the crown.
  cup(base:T.Vector3,r:number,lining:T.Material){
    this.overview?.cup(base,r,lining);
    const turn=(m:T.Material,path:[number,number][])=>{
      const g=new T.LatheGeometry(path.map(([x,y])=>new T.Vector2(x,y)),this.detail==="small"?28:72);
      this.put(m,g.rotateX(Math.PI/2).translate(base.x,base.y,base.z));
    };
    turn(lining,[[0,0],[r-.32,0],[r-.1,.06],[r,.22],[r,1.55]]);
    const lip=r+.55;
    turn(silver,[[r-.09,1.42],[lip-.15,1.42],[lip,1.57],[lip,2.28],
      [lip+.08,2.42],[lip+.03,2.56],[lip-.12,2.68],[r,2.76],
      [r*.8,2.85+r*.08],[r*.5,2.9+r*.15],[r*.22,2.91+r*.18],[0,2.91+r*.19]]);
  }
  revolved(points:number[][],material:T.Material,segments=144,arc=Math.PI*2) {
    const section=points.map(p=>new T.Vector2(p[1]!,p[0]!));
    const g=new T.LatheGeometry(section,segments,arc<Math.PI*2 ? Math.PI/2 : 0,arc);
    this.put(material,g.rotateZ(-Math.PI/2));
  }
  group():T.Group {
    const g=new T.Group();
    for(const [mat,list] of this.sets){
      const merged=mergeParts(list);
      if(!merged) throw Error("Incompatible clarinet geometry");
      for(const piece of list) piece.dispose();
      g.add(new T.Mesh(merged,mat));
    }
    this.sets.clear();
    if(this.overview)return new T.Group().add(g,this.overview.group());
    return g;
  }
}

// The free part of the blade spans 34 mm at half-millimetre spacing.
export const MOVING_SLICES=68;

// Cross-sectional loft for the non-circular beak and clamped cane blade.
function loft(n:number,m:number,section:(i:number,j:number)=>T.Vector3,blade=false) {
  const values:number[]=[],indices:number[]=[];
  for(let i=0;i<=n;i++) for(let j=0;j<m;j++) {
    const p=section(i,j);
    values.push(p.x,p.y,p.z);
    const a=i*m+j,b=i*m+(j+1)%m;
    // The fixed heel rests flush on the table. Only the table owns that
    // face. Keep both edges of the blade and all moving contact stations.
    if(i<n && !(blade && i>=MOVING_SLICES && j<16))indices.push(a,b,a+m,a+m,b,b+m);
  }
  for(const offset of [0,n*m]){
    // A fan from the first vertex folds across the concave throat.
    // Triangulate in the end plane, keeping the slot open.
    const loop=Array.from({length:m},(_,j)=>{
      const k=3*(offset+j);
      return new T.Vector2(values[k+1],values[k+2]);
    });
    const reverse=T.ShapeUtils.isClockWise(loop)!==(offset===0);
    for(const [a,b,c] of T.ShapeUtils.triangulateShape(loop,[]))
      indices.push(offset+a!,offset+(reverse?c!:b!),offset+(reverse?b!:c!));
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(values,3));
  g.setIndex(indices);
  g.computeVertexNormals();
  return g;
}

// Millimetres from the tip. The player and the loft share the same
// slope, transverse radius and truncation at the table.
function beakSection(x:number,base:number){
  const t=Math.min(1,x/43),r=6.7+6.4*t;
  const crown=-4.85+17.95*(1-(1-t)**1.45);
  return {r,crown,depth:Math.min(r,crown-base)};
}
export function beakHeight(profile:Geometry,x:number,z:number){
  const base=-8.3+1000*profile.blade[Math.round(2*x)]!.lay;
  const {r,crown,depth}=beakSection(x,base);
  return crown-depth*(1-Math.sqrt(Math.max(0,1-(z/r)**2)));
}

function mouthpiece(x0:number,parts:Parts,profile:Geometry) {
  const socket=1000*profile.socket, shoulder=1000*profile.mouthpieceLength-socket;
  const slices=profile.blade;
  const station=(i:number)=>Math.min(shoulder,i/2);
  const face=(i:number)=>-8.3+(slices[i]?.lay??0)*1000;
  const surface=(i:number,a:number)=>{
    const x=station(i);
    const base=face(i)-Math.max(0,x-67.5)*1.16;
    const {r,crown,depth}=beakSection(x,base);
    const y=crown-depth*(1-Math.sin(a));
    return vec(x0+x, Math.max(base,y),r*Math.cos(a));
  };
  const cap=new T.Mesh(loft(144,128,(i,j)=>surface(i,2*Math.PI*j/128)),ebonite);
  // A section through the actual slot and round throat. The reference
  // cylinder mode has no baffle geometry, so keep its outside view.
  const windowed=profile.pieces[0]!.x1<.01;
  const chamber=new T.Group();
  const samples:{left:number;f:number}[]=[];
  const sheet=new T.BufferGeometry();
  const paint=new T.BufferAttribute(new Float32Array(145*6),3);
  const tint=new T.Color();
  if(windowed) {
    // Recover both window widths from the solver's areas at the tip
    // and at the 15 mm deep turn. The slot then joins a round bore.
    const entry=Math.PI*(1000*profile.pieces[0]!.r0)**2/(1000*slices[0]!.lay);
    const turn=Math.PI*(1000*profile.pieces[4]!.r1)**2/15;
    const positions:number[]=[],indices:number[]=[];
    const section=Array.from({length:145},(_,i)=>{
      const x=station(i),s=profile.pieces.find(p=>p.x1*1000>=x)!;
      const r=1000*(s.r0+(s.r1-s.r0)*(.001*x-s.x0)/(s.x1-s.x0));
      const width=entry+(turn-entry)*Math.min(1,x/31);
      const u=Math.max(0,Math.min(1,(x-31)/7));
      const bottom=(1-u)*face(i)-u*r;
      const height=(1-u)*Math.PI*r*r/width+u*2*r;
      // At the entrance the tip rail covers the first 1.4 mm.
      const top=x<1.4?bottom:bottom+height;
      const a=i*2;
      positions.push(x0+x,bottom,.01,x0+x,top,.01);
      if(i)indices.push(a-2,a-1,a,a,a-1,a+1);
      const q=x*.001*(NODES-1)/profile.length;
      samples.push({left:START+Math.floor(q),f:q%1});
      return {bottom,top,u,r,width};
    });
    const wall=loft(144,130,(i,j)=>{
      if(j<=64)return surface(i,Math.PI*(.5+j/64));
      const {bottom,top,u,r,width}=section[i]!;
      const a=Math.PI*(j-65)/64;
      const y=bottom+(top-bottom)*.5*(1-Math.cos(a));
      const side=width*.5*Math.min(1,Math.sin(a)*5);
      return vec(x0+station(i),y,-((1-u)*side+u*r*Math.sin(a)));
    });
    sheet.setAttribute("position",new T.Float32BufferAttribute(positions,3));
    sheet.setAttribute("color",paint);
    sheet.setIndex(indices);
    const air=new T.Mesh(sheet,pressure);
    air.layers.set(1);
    chamber.add(new T.Mesh(wall,ebonite),air);
  }
  const reed=loft(slices.length-1,34,(i,j)=>{
    const {x,radius,lay,thickness}=slices[i]!;
    const across=(j<=16?j:33-j)-8;
    const depth=j<17?0:thickness[Math.abs(across)]!;
    return vec(x0+1000*x,-8.3+1000*(lay-depth),1000*radius*across/8);
  },true);
  const base=reed.getAttribute("position") as T.BufferAttribute;
  const reference=new Float32Array(base.array);
  const index=reed.getIndex()!.array, normal=reed.getAttribute("normal");
  // Bend moves slices 0–67, so normals can change through slice 68.
  // Keep every incident triangle in loft order, including the tip cap.
  const flexVertices=(MOVING_SLICES+1)*34, flexIndex=index.slice();
  let flexCount=0, heelDirty=true;
  for(let i=0;i<index.length;i+=3) {
    const a=index[i]!, b=index[i+1]!, c=index[i+2]!;
    if(a<flexVertices || b<flexVertices || c<flexVertices) {
      flexIndex[flexCount++]=a; flexIndex[flexCount++]=b; flexIndex[flexCount++]=c;
    }
  }
  // Faces crossing 68–69 may write one extra ring. Discard that ring
  // so the complete normals from the last full update stay intact.
  const scratch=new Float32Array(3*(flexVertices+34));
  const flexNormals=scratch.subarray(0,3*flexVertices);
  // The reed loft has packed Float32 triples and three distinct indices per
  // face. Keep Three's winding and round each face addition back to Float32.
  function updateReedNormals() {
    const p=base.array, n=heelDirty?normal.array:scratch;
    const faces=heelDirty?index:flexIndex, count=heelDirty?index.length:flexCount;
    n.fill(0);
    for(let i=0;i<count;i+=3) {
      const a=3*faces[i]!, b=3*faces[i+1]!, c=3*faces[i+2]!;
      const bx=p[b]!, by=p[b+1]!, bz=p[b+2]!;
      const cx=p[c]!-bx, cy=p[c+1]!-by, cz=p[c+2]!-bz;
      const ax=p[a]!-bx, ay=p[a+1]!-by, az=p[a+2]!-bz;
      const x=cy*az-cz*ay, y=cz*ax-cx*az, z=cx*ay-cy*ax;
      n[a]!+=x; n[a+1]!+=y; n[a+2]!+=z;
      n[b]!+=x; n[b+1]!+=y; n[b+2]!+=z;
      n[c]!+=x; n[c+1]!+=y; n[c+2]!+=z;
    }
    const end=heelDirty?n.length:flexNormals.length;
    for(let i=0;i<end;i+=3) {
      const x=n[i]!, y=n[i+1]!, z=n[i+2]!;
      const inv=1/(Math.sqrt(x*x+y*y+z*z)||1);
      n[i]=x*inv; n[i+1]=y*inv; n[i+2]=z*inv;
    }
    if(!heelDirty)normal.array.set(flexNormals);
    heelDirty=false;
    normal.needsUpdate=true;
  }
  // Same facing, different blade section. Rebuild the back of the reed
  // from the solver's half-sections, including the fixed part at the heel.
  function fitBlade(p:Geometry) {
    for(const [i,q] of p.blade.entries())for(let j=17;j<34;j++){
      const k=i*34+j;
      reference[3*k+1]=-8.3+1000*(q.lay-q.thickness[Math.abs(25-j)]!);
      base.setY(k,reference[3*k+1]!);
    }
    heelDirty=true;
    base.needsUpdate=true;
  }
  function bend(s:Float32Array,p:Geometry,magnification:number) {
    for(let i=0;i<MOVING_SLICES;i++){
      const gap=1000*magnification*gapAt(s,p,i);
      for(let j=i*34;j<(i+1)*34;j++) base.setY(j,reference[j*3+1]!-gap);
    }
    base.needsUpdate=true;
    updateReedNormals();
    if(chamber.visible) {
      const air=sheet.getAttribute("position");
      for(const [i,{left,f}] of samples.entries()) {
        // Extend the open window to the same moving blade as the 3D mesh.
        if(i<=62)air.setY(2*i,base.getY(i*34));
        const p=s[left]!+f*(s[left+1]!-s[left]!);
        tint.copy(zero).lerp(p>0?warm:cool,Math.min(1,Math.abs(p)/1800));
        paint.setXYZ(i*2,tint.r,tint.g,tint.b);
        paint.setXYZ(i*2+1,tint.r,tint.g,tint.b);
      }
      air.needsUpdate=paint.needsUpdate=true;
    }
  }
  const blade=new T.Mesh(reed,finishes[profile.bladeFinish]);
  // Cutting away the near half of the table exposes the top of the
  // clamped heel. Restore only that half, only in the cutaway.
  if(windowed){
    const heel=new T.PlaneGeometry(1,1,8,slices.length-MOVING_SLICES-1);
    const pos=heel.getAttribute("position") as T.BufferAttribute;
    for(let i=MOVING_SLICES;i<slices.length;i++)for(let j=0;j<=8;j++)
      pos.copyAt((i-MOVING_SLICES)*9+j,base,i*34+8+j);
    heel.computeVertexNormals();
    chamber.add(new T.Mesh(heel,blade.material));
  }
  const trim=new Parts();
  for(const x of [68.5,70.2])trim.ring(vec(x0+x),axis,13.1,.32,brass);
  cap.add(trim.group());
  // Twin bands and thumb screws. Their positions and all exterior contours
  // are illustrative where the specimen table records only internal data.
  for(const x of [x0+39,x0+56]) {
    parts.revolved([[x-2.2,13.3],[x-2,14.1],[x+2,14.1],[x+2.2,13.3]],brass);
    parts.ring(vec(x-1.7),axis,14,0.48,brass);
    parts.ring(vec(x+1.7),axis,14,0.48,brass);
    parts.rod(vec(x,-15,-7),vec(x,-15,10),1,brass);
    for (const z of [-3,3]) parts.rod(vec(x,-12.6,z),vec(x,-15,z),1.75,brass);
    parts.rod(vec(x,-15,6),vec(x,-15,9),2.1,brass);
    parts.ball(vec(x,-15,11),2.35,brass,1.5,1,0.48);
  }
  parts.rod(vec(x0+39,0,13.4),vec(x0+56,0,13.4),0.95,brass);
  parts.rod(vec(x0+39,-14.5,3),vec(x0+56,-14.5,3),1.45,brass);
  if(x0+shoulder< -socket-.001)parts.rod(vec(x0+shoulder),vec(-socket),11.3,cork);
  return {cap,blade,bend,fitBlade,chamber,windowed};
}

// Inferred from the RC Prestige assembly drawing, p. 1. Axial dimensions
// still come from the older measured instrument. Angles are estimates.
const axle=[.14,-.14,.14,-.14,1.21,1.21,-2.3,1.21,1.21,-2,-1,-2,2.55,1.02,1.02,1.02,-2,2.55,1.02,2.55,-1.04,-2,-2,2.55];
const coupled=new Map([[5,9],[6,9],[8,9],[14,15],[16,19]]);

// Cut a rectangular patch around each well in the turned body, then join
// its perimeter to the actual outer loop of the seat. Both meshes use the
// very same Float32 positions. No alpha test, hidden disk or depth bias.
const facets=96;
function drilled(outer:number[][],wells:{x:number;a:number;edge:number;lip:T.BufferAttribute}[]){
  const tau=2*Math.PI, turns=224, step=tau/turns, seam=-4.1;
  const start=outer[0]![0]!,length=outer.at(-1)![0]!-start;
  const cuts=new Set<number>();
  for(const {x,edge} of wells){
    const d=edge+.66,n=Math.ceil(d/2.7);
    for(let i=-n;i<=n;i++)cuts.add(x+d*(i/n));
  }
  const stations=outer.map(([x,r])=>new T.Vector2(r,x));
  for(const x of cuts){
    const k=outer.findIndex(p=>p[0]!>=x),l=outer[k-1]!,r=outer[k]!;
    if(x!==r[0])stations.push(new T.Vector2(T.MathUtils.lerp(l[1]!,r[1]!,
      (x-l[0]!)/(r[0]!-l[0]!)),x));
  }
  stations.sort((a,b)=>a.y-b.y);
  const count=stations.length;
  const g=new T.LatheGeometry(stations,turns,seam).rotateZ(-Math.PI/2);
  const p=g.getAttribute("position"),n=g.getAttribute("normal"),uv=g.getAttribute("uv");
  for(let i=0;i<p.count;i++)uv.setXY(i,seam/tau+uv.getX(i),(p.getX(i)-start)/length);
  // Each well adds one rim without its duplicate closing vertex.
  const total=p.count+wells.length*facets;
  const vertices=new T.BufferAttribute(new Float32Array(3*total),3);
  const normals=new T.BufferAttribute(new Float32Array(3*total),3);
  const coords=new T.BufferAttribute(new Float32Array(2*total),2);
  vertices.array.set(p.array);
  normals.array.set(n.array);
  coords.array.set(uv.array);
  let next=p.count;
  const skip=new Uint8Array(p.count),faces:number[]=[];
  for(const {x,a,edge,lip} of wells){
    const half=edge+.66;
    const left=stations.findIndex(s=>s.y===x-half),right=stations.findIndex(s=>s.y===x+half);
    const radius=Math.min(...stations.slice(left,right+1).map(s=>s.x));
    const angle=Math.asin(half/radius);
    const lo=Math.floor((-a-angle-seam)/step),hi=Math.ceil((-a+angle-seam)/step);
    const perimeter:{index:number;angle:number}[]=[];
    for(let i=lo;i<=hi;i++)for(let j=left;j<=right;j++){
      const index=i*count+j;
      if(i<hi && j<right)skip[index]=1;
      if(i===lo||i===hi||j===left||j===right){
        const u=p.getX(index)-x,v=p.getY(index)*Math.cos(a)-p.getZ(index)*Math.sin(a);
        perimeter.push({index,angle:(Math.atan2(v,u)+tau)%tau});
      }
    }
    perimeter.sort((a,b)=>a.angle-b.angle);
    const first=next,segments=facets;
    for(let i=lip.count-segments-1;i<lip.count-1;i++){
      const u=lip.getX(i),y=lip.getY(i),z=lip.getZ(i),r=Math.hypot(y,z);
      const k=outer.findIndex(s=>s[0]!>u),l=outer[k-1]!,b=outer[k]!;
      const slope=(b[1]!-l[1]!)/(b[0]!-l[0]!),norm=1/Math.hypot(1,slope);
      const phi=-a-Math.asin((y*Math.cos(a)-z*Math.sin(a))/r);
      vertices.setXYZ(next,u,y,z);
      normals.setXYZ(next,-slope*norm,y*norm/r,z*norm/r);
      coords.setXY(next,phi/tau,(u-start)/length);
      next++;
    }
    // Walk both loops counterclockwise in the tangent plane. Advancing
    // the nearer midpoint keeps the triangles short around each corner.
    const m=perimeter.length;
    const outside=(i:number)=>perimeter[i%m]!.index;
    const theta=(i:number)=>perimeter[i%m]!.angle+(i>=m?tau:0);
    for(let i=0,j=0;i<m||j<segments;){
      const inner=first+j%segments;
      if(j===segments||i<m&&(theta(i)+theta(i+1))*.5 < (j+.5)*tau/segments){
        faces.push(inner,outside(i),outside(i+1));i++;
      }else{
        faces.push(inner,outside(i),first+(j+1)%segments);j++;
      }
    }
  }
  for(let i=0;i<turns;i++)for(let j=0;j<count-1;j++){
    const k=i*count+j;
    if(!skip[k])faces.push(k,k+count,k+1,k+count+1,k+1,k+count);
  }
  g.setAttribute("position",vertices);
  g.setAttribute("normal",normals);
  g.setAttribute("uv",coords);
  g.setIndex(faces);
  return g;
}
function seats(profile:Geometry,outer:number[][],parts:Parts) {
  const jacket=wood.clone();
  const wells=profile.holes.map((h,i)=>{
    const a=h.azimuth, x=(h.x-profile.barrel)*1000;
    const depth=h.chimney*1000, top=depth+h.bore*1000, r=h.radius*1000;
    const rim=r+profile.rim*1000, edge=Math.max(rim+1,h.pad*1000+1.15);
    const p=radial(x,top,a);
    const cut=h.cut*1000;
    const recess=.12;
    const wall=new T.CylinderGeometry(r,r,depth-cut-recess,facets,1,true);
    parts.put(i===23?satin:black,wall.rotateX(Math.PI/2).translate(0,0,(cut-depth-recess)/2).rotateX(-a).translate(p.x,p.y,p.z));
    if(cut) {
      const cone=new T.CylinderGeometry(r,h.inlet*1000,cut,facets,1,true);
      parts.put(black,cone.rotateX(Math.PI/2).translate(0,0,cut/2-depth).rotateX(-a).translate(p.x,p.y,p.z));
    }
    // The closed pad owns the contact plane. Recess the seat below it
    // and let the rounded sealing bead meet the pad along a single ring.
    const seat=top-recess;
    parts.put(ebonite,new T.RingGeometry(r,rim,facets).translate(0,0,-recess).rotateX(-a).translate(p.x,p.y,p.z));
    // A recessed pad needs a cylindrical pocket right out to the rolled
    // edge of its cup. A straight cone from the seal intersects the pad.
    // Raised chimneys instead curve outwards from a narrow throat.
    const relief=new T.RingGeometry(rim,edge,facets,8);
    const pos=relief.getAttribute("position");
    for(let i=0;i<=facets;i++){
      const theta=2*Math.PI*i/facets,u=Math.cos(theta),v=Math.sin(theta);
      const k=outer.findIndex(pair=>pair[0]!>x+u*edge);
      const l=outer[k-1]!,b=outer[k]!;
      const radius=T.MathUtils.lerp(l[1]!,b[1]!,(x+edge*u-l[0]!)/(b[0]!-l[0]!));
      const rise=Math.sqrt(radius*radius-edge*edge*v*v)-seat;
      const pocket=rise>0?Math.max(rim,h.pad*1000+.70):rim;
      for(let j=1;j<=8;j++){
        const t=j/8;
        const d=rise>0?pocket+(edge-pocket)*t:rim+(edge-rim)*(.32*t+.68*t*t);
        const z=rise*(rise>0?t*t*(3-2*t):t*(1.48-.48*t));
        pos.setXYZ(j*(facets+1)+i,d*u,d*v,z);
      }
    }
    relief.computeVertexNormals();
    parts.put(i===23?satin:ebonite,relief.translate(0,0,-recess).rotateX(-a).translate(p.x,p.y,p.z));
    return {x,a,edge,lip:pos as T.BufferAttribute};
  });
  return {jacket,skin:drilled(outer,wells)};
}

function mechanism(profile:Geometry,hardware:Parts,extension:number) {
  const moving:T.Group[]=[];
  const seals:T.Group[]=[];
  const touches=new Map<number,{arm:T.Group;point:T.Vector3}>();
  const centers:T.Vector3[]=[];
  const postsOnBody:T.Vector3[]=[];
  const rail=(x:number,a:number)=>radial(x,20,a);
  for (const [a,x0,x1,posts] of [
    [1.02,60,227,[78,112,158,193]],[-1.04,75,233,[122,165,215]],
    [1.21,247,458,[261,310,345,385,425]],[-.97,251,424,[285,332,392]],
    [2.55,57,214,[136]],[-2,64,234,[129,213]],[-2.3,255,306,[]],
    [.14,337,460,[396]],[-.14,337,430,[387]],
  ] as const) {
    hardware.rod(rail(x0+extension,a),rail(x1+extension,a),1.18);
    // Seat the spring wire in the end posts with two short angled returns.
    const wire=(x:number)=>radial(x+extension,17.7,a+.11);
    hardware.rod(wire(x0+3),wire(x1-3),.48,satin);
    for(const [x,d] of [[x0,3],[x1,-3]] as const){
      hardware.rod(radial(x+extension,17.7,a),wire(x+d),.48,satin);
      hardware.ball(wire(x+d),.48,satin);
    }
    for(const station of [x0,...posts,x1]){
      const x=station+extension;
      postsOnBody.push(radial(x,14.8,a));
      hardware.rod(radial(x,12.5,a),rail(x,a),2.4,silver,1.4);
      hardware.ball(rail(x,a),2.22);
      hardware.ring(radial(x,14.8,a),radial(0,1,a),2.4,0.4,satin);
    }
  }
  for (const [i,h] of profile.holes.entries()) {
    const id=i+1, angle=h.azimuth;
    const x=(h.x-profile.barrel)*1000, r=h.radius*1000;
    const top=(h.chimney+h.bore)*1000;
    const p=radial(x,top,angle), normal=radial(0,1,angle);
    const pivot=rail(x,axle[i]!);
    centers.push(p);
    if(!h.pad) {
      const contact=new Parts("key");
      contact.ball(vec(),r+.55,pad,1,1,.23);
      const print=contact.group();
      print.position.copy(p);print.rotation.x=-angle;
      print.userData.index=i;
      seals.push(print);
      if(id===11)continue; // bare left ring finger, no metal ring
    }
    hardware.ring(p.clone().addScaledVector(normal,-.35),normal,r+.35,.35,ebonite);
    const part=new Parts("key");
    // Local z is outward. Rotation about the axial rod carries pad and arm.
    const base=p.clone().sub(pivot).applyAxisAngle(axis,angle);
    const home=base.clone().add(vec(0,0,1.5));
    const offset=home.y<0 ? 1 : -1;
    const disk=h.pad*1000;
    const arm=home.clone().add(vec(0,offset*(disk||r+0.9),0));
    part.rod(vec(),arm,1.45);
    // Adjacent sleeves on a common axle are as little as 8.5 mm apart.
    part.sleeve();
    if(!disk) {
      part.ring(home,front,r+1.35,1.04);
      part.ring(home,front,r+.43,.44,satin);
    } else {
      part.cup(base,disk,id===24?cork:pad);
    }
    // Touch pieces by hand station, including the four long side keys.
    const touch=[341,339,353,348,0,0,298,0,0,236,0,281,218,0,0,0,271,0,0,136,145,260,249,137][i]!;
    let touchPoint:T.Vector3|undefined;
    if(touch) {
      const key=vec(touch+extension-x, 6*offset,3);
      touchPoint=key;
      // Carry the long levers clear of the axle. A coaxial rod slowly
      // emerging through its surface leaves a flashing hairline.
      const elbow=vec(0,key.y,key.z).setLength(3.05);
      const end=elbow.clone();end.x=key.x;
      part.rod(vec(),elbow,1.08);
      part.ball(elbow,1.08);
      part.rod(elbow,end,.96);
      part.ball(end,1.38);
      part.rod(end,key,1.38);
      part.ball(key,3.7,silver,id===24 ? 3.4 : 1.92,1,.36);
    }
    const g=part.group();
    g.position.copy(pivot);
    g.rotation.x=-angle;
    g.userData.rest=-angle;
    g.userData.index=(coupled.get(id)??id)-1;
    if(touchPoint)touches.set(id,{arm:g,point:touchPoint});
    else if(!disk)touches.set(id,{arm:g,point:home});
    // Axial hinge. Invert y sin(t) + z (cos(t)-1) to match the solver
    // clearance at the centre of the cup throughout the stroke.
    const pivotPoint=disk?base:home;
    const d=Math.hypot(pivotPoint.y,pivotPoint.z), phase=Math.asin(pivotPoint.z/d);
    const travel=1000*profile.holes[g.userData.index]!.rise;
    g.userData.turn=(u:number)=>Math.sign(pivotPoint.y)*
      (Math.asin((pivotPoint.z+travel*u)/d)-phase);
    moving.push(g);
  }
  hardware.ball(vec(258+extension,-3,-19),5,silver,1.5,1.6,.3);
  hardware.rod(vec(258+extension,-3,-14),vec(258+extension,-3,-22),2.2);
  // Bridge across the two joints and overlapping little-finger levers.
  for(const angle of [.81,-.85]) {
    const a=radial(225+extension,18,angle), b=radial(255+extension,18,angle);
    hardware.rod(a,b,1.15);
    hardware.rod(a,radial(a.x,18,angle>0?1.02:-1.04),1.6);
    hardware.rod(b,radial(b.x,18,angle>0?1.21:-.97),1.6);
    hardware.ball(radial(240+extension,18,angle),2.7,silver,2.6,.7,1);
  }
  return {moving,seals,touches,centers,postsOnBody};
}

export function instrument(profile:Geometry) {
  const group=new T.Group(),shell=new Parts(),hardware=new Parts(),half=new Parts();
  const cone=profile.pieces.find(s=>s.x1-s.x0>.044 && s.x0<profile.barrel)!;
  const pull=1000*(profile.barrel-cone.x1);
  const tip=-1000*profile.mouthpieceLength-pull, bell=(profile.length-profile.barrel)*1000;
  const {blade,cap,bend,fitBlade,chamber,windowed}=mouthpiece(tip,hardware,profile);
  const socket=1000*profile.socket, joint=1000*profile.barrelSpan+socket;
  // Fixed key hardware and shell stations were measured from the 28.9 mm
  // barrel. Move them with the survey, leaving the mouthpiece in place.
  const ext=1000*profile.barrelSpan-28.9;
  const outer=[[-socket,11.35],[-socket,15.6],[-socket+.7,16.1],[-11,16.3],[3,17.1],
    [15,17.5],[27,17.1],[40,16.3],[joint,16.1],[joint,14.8],
    [50,14.5],[74,14.2],[126,14.2],[228,14.7],[233,15.5],[242,15.7],
    [245,14.8],[320,14.9],[390,15.2],[437,15.7],[462,16.8],[470,17.4],[478,17.3]];
  for(const v of outer)if(v[0]!>=50)v[0]=v[0]!+ext;
  const inside:number[][]=[];
  for(const s of profile.pieces) {
    if(s.x0<profile.barrel-1e-6) continue;
    // A step needs both radii at the same axial coordinate. Omitting
    // the upstream one would draw a cone through the straight plateau.
    const x=(s.x0-profile.barrel)*1000;
    if(!inside.length || inside.at(-1)![1]!==s.r0*1000)inside.push([x,s.r0*1000]);
    inside.push([(s.x1-profile.barrel)*1000,s.r1*1000]);
  }
  // Turn the exterior independently of the piecewise conical acoustic
  // bore. Match the collar and rim without printing every bore joint
  // through the finish as a separate band of reflected light.
  const neck=478+ext;
  function flare(x:number){
    const u=(x-neck)/(bell-4-neck);
    return 17.3+u*(2+u*(22-5.5*u));
  }
  for(let i=1;i<48;i++){
    const x=neck+(bell-4-neck)*i/48;
    outer.push([x,flare(x)]);
  }
  const endRadius=profile.pieces.at(-1)!.r1*1000;
  outer.push([bell-4,35.8],[bell-2,36.1],[bell-.55,35.85],[bell-.16,35.59],
    [bell-.03,35.3],[bell,34.9],[bell,endRadius+.5],[bell,endRadius]);
  const {jacket,skin}=seats(profile,outer,hardware);
  shell.put(jacket,skin);
  shell.revolved(inside.slice().reverse(),bore,224);
  half.revolved(outer,wood,112,Math.PI);
  half.revolved(inside.slice().reverse(),bore,112,Math.PI);
  // The cutaway is drawn in acoustic coordinates, including the equivalent
  // mouthpiece volume up to the barrel. The shell keeps the physical length.
  const entry=profile.pieces.filter(p=>p.x0<profile.barrel-1e-6).map(p=>
    [1000*(p.x0-profile.barrel),1000*p.r0]);
  half.revolved([...entry,[0,cone.r1*1000]],bore,48,Math.PI);
  half.revolved([[entry[0]![0]!,8.2],[-54,11.2],[-31,13.7],[-socket,13.5]],ebonite,48,Math.PI);
  for(const [x,r,w] of [[2-socket,16.2,3],[joint-2,16.2,3],[237+ext,15.7,5],[472+ext,17.6,4],[bell-2.3,36,3.5]] as const) {
    shell.revolved([[x-w/2,r-.45],[x-w/2+.3,r+.5],[x-w/2+.55,r+.5],
      [x+w/2-.55,r+.5],[x+w/2-.3,r+.5],[x+w/2,r-.45]],silver,192);
    for(const edge of [x-w/2,x+w/2]) shell.ring(vec(edge),axis,r+.1,.42);
  }
  for(const [x,r] of [[-11,16.3],[40,16.3],[50+ext,14.5],[229+ext,15.1],[246+ext,14.9],[461+ext,16.8],[481+ext,17.3],[bell-7,34.95]] as const) {
    shell.ring(vec(x),axis,r,.36,black);
  }
  const {moving,seals,touches,centers,postsOnBody}=mechanism(profile,hardware,ext);
  const mechanisms=[...moving,...seals];
  for(const key of mechanisms) key.traverse(o=>{
    if(o instanceof T.Mesh) {
      o.layers.set(1);
      o.material=keyFinish.get(o.material)!;
    }
  });
  const exterior=shell.group(),keys=hardware.group();
  const air=new T.BufferGeometry();
  const positions:number[]=[],indices:number[]=[];
  for(let i=0;i<NODES;i++){
    const x=i/(NODES-1)*profile.length;
    const s=profile.pieces.find(q=>q.x1>=x) ?? profile.pieces.at(-1)!;
    const r=1000*(s.r0+(s.r1-s.r0)*(x-s.x0)/(s.x1-s.x0));
    const u=1000*(x-profile.barrel);
    positions.push(u,-r,0,u,r,0);
    const a=2*i;
    if(i>0) indices.push(a-2,a-1,a,a,a-1,a+1);
  }
  // Unfold the side branches onto the longitudinal section. Distances,
  // radii and heights are in scale. The two faces separate adjacent holes,
  // including the three around x=197 mm. Pressure is the T-cell state.
  const vents=profile.holes.map((h,i)=>{
    const x=(h.x-profile.barrel)*1000, radius=h.radius*1000;
    const side=i%2===0?-1:1;
    const base=side*h.bore*1000, end=base+side*h.chimney*1000;
    const first=positions.length/3;
    const inlet=h.inlet*1000, shoulder=base+side*h.cut*1000;
    positions.push(x-inlet,base,.4,x+inlet,base,.4);
    function segment(y0:number,r0:number,y1:number) {
      const a=positions.length/3-2;
      positions.push(x-radius,y1,.4,x+radius,y1,.4);
      indices.push(a,a+1,a+2,a+2,a+1,a+3);
      for(const d of [-1,1]) {
        half.rod(vec(x+d*(r0+.46),y0,.4),vec(x+d*(radius+.46),y1,.4),.45,satin);
      }
    }
    if(h.cut) segment(base,inlet,shoulder);
    segment(shoulder,radius,end);
    const p=vec(x,end,.8), dir=vec(0,side,0);
    const cup=new Parts(), disk=h.pad*1000;
    if(disk) {
      cup.rod(vec(),vec(0,side*1.55),disk,pad);
      cup.rod(vec(0,side*1.48),vec(0,side*3.1),disk+.45,silver);
      cup.ring(vec(0,side*2.2),dir,disk+.35,.55);
    } else {
      cup.ball(vec(0,side*1.4),radius+1.3,pad,1,1.4/(radius+1.3),.65);
    }
    const lid=cup.group();
    return {p,dir,lid,rise:h.rise*1000,first,stop:positions.length/3};
  });
  const cut=half.group();
  cut.add(...vents.map(v=>v.lid));
  air.setAttribute("position",new T.Float32BufferAttribute(positions,3));
  const colors=new T.BufferAttribute(new Float32Array(positions.length),3);
  air.setAttribute("color",colors);
  air.setIndex(indices);
  const waves=new T.Mesh(air,pressure);
  cut.add(waves);
  group.add(cap,chamber,blade,keys,exterior,cut,...moving,...seals);
  // The moving layer shares the stationary depth buffer. The keywork
  // remains at its exact pose until the solver reports a new lift.
  waves.layers.set(1);
  blade.layers.set(1);
  const color=new T.Color();
  function apply(t:Float32Array,view:string,pixelsPerMm:number) {
    const section=view==="section";
    // Both resolutions share exactly the same hinge and contact poses.
    // The two faces of a subpixel key rim need fewer angular subdivisions.
    if(!section)for(const key of mechanisms) {
      key.children[0]!.visible=pixelsPerMm>2;
      key.children[1]!.visible=pixelsPerMm<=2;
    }
    cut.visible=section;
    chamber.visible=windowed && (view==="tip" || view==="mouth");
    cap.visible=!section && !chamber.visible;
    exterior.visible=keys.visible=blade.visible=!section;
    if(!section) bend(t,profile,view==="tip"?6:1);
    for (const g of moving) {
      const f=t[KEYS+g.userData.index]!;
      g.visible=!section;
      g.rotation.x=g.userData.rest+g.userData.turn(f);
    }
    for (const seal of seals) {
      const f=t[KEYS+seal.userData.index]!;
      seal.visible=!section && f<1;
      seal.scale.setScalar(Math.sqrt(1-f));
    }
    if(section) {
      for (const [i,v] of vents.entries()) {
        v.lid.position.copy(v.p).addScaledVector(v.dir,v.rise*t[KEYS+i]!);
        const p=t[CHIMNEY+i]!;
        color.copy(zero).lerp(p>0?warm:cool,Math.min(1,Math.abs(p)/1800));
        for(let k=v.first;k<v.stop;k++) colors.setXYZ(k,color.r,color.g,color.b);
      }
      for(let i=0;i<NODES;i++) {
        const p=t[START+i]!;
        color.copy(zero).lerp(p>0?warm:cool,Math.min(1,Math.abs(p)/1800));
        colors.setXYZ(2*i,color.r,color.g,color.b);
        colors.setXYZ(2*i+1,color.r,color.g,color.b);
      }
      colors.needsUpdate=true;
    }
  }
  return {group,tip,bell,blade,flare,centers,seals,touches,postsOnBody,vents,apply,fitBlade,live:[...Object.values(finishes),pressure,...keyFinish.values()],jacket,windowed};
}
