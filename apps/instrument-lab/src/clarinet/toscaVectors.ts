import * as T from "three";
import {AXIAL, CONTACT, FLOW, NODES, START, STATIONS, type Geometry} from "./engine";

// Shared geometry for forces and flows. An arrow is a signed scalar
// resolved along one physical axis, never a reconstructed fluid path.
export function vectors(group:T.Group,p:Geometry,tip:number,outlets:T.Vector3[]){
  const shaft=new T.LatheGeometry([[0,0],[.39,0],[.39,.59],[1,.59],[0,1]].map(
    ([x,y])=>new T.Vector2(x,y)),32);
  const arrows=new T.InstancedMesh(shaft,new T.MeshStandardMaterial({
    roughness:.26,metalness:.23,emissive:0x202032
  }),36);
  arrows.frustumCulled=false;
  arrows.instanceMatrix.setUsage(T.DynamicDrawUsage);
  const up=new T.Vector3(0,1,0),along=new T.Vector3(1,0,0);
  const down=new T.Vector3(0,-1,0),v=new T.Vector3(),dir=new T.Vector3();
  // Compose instances directly to skip Object3D's unused Euler updates.
  const position=new T.Vector3(),rotation=new T.Quaternion(),size=new T.Vector3(),pose=new T.Matrix4();
  const forward=new T.Color(0xff992e).multiplyScalar(2.2);
  const back=new T.Color(0x17eaff).multiplyScalar(2.3),reaction=new T.Color(0xff375e).multiplyScalar(3);
  const normals=p.holes.map(q=>new T.Vector3(0,Math.sin(q.azimuth),Math.cos(q.azimuth)));
  normals.push(along);
  function arrow(here:T.Vector3,axis:T.Vector3,value:number,len:number,r:number,colour?:T.Color){
    if(!value||len<.0001)return;
    dir.copy(axis).multiplyScalar(Math.sign(value));
    position.copy(here);
    if(value<0)position.addScaledVector(axis,len);
    rotation.setFromUnitVectors(up,dir);
    size.set(r,len,r);pose.compose(position,rotation,size);
    arrows.setMatrixAt(arrows.count,pose);
    arrows.setColorAt(arrows.count++,colour??(value>0?forward:back));
  }
  // Each x position is the centre of the corresponding finite-volume
  // edge. Place this row below the section, clear of the pressure trace.
  const samples=Array.from({length:STATIONS},(_,i)=>
    new T.Vector3(1000*(p.length*(i*8+4.5)/(NODES-1)-p.barrel),-49,1));

  // A ruled curtain in acoustic coordinates. Keep its base above the
  // tallest chimney. The brass edge is the current pressure, the narrow
  // silver rail is zero. Overlay colours match those of the cutaway.
  const sheet=new T.PlaneGeometry(1,1,NODES-1,4),a=sheet.getAttribute("position");
  // Two independent strips. Connecting the lower edge of the white
  // trace back to the pressure area folds triangles over one another.
  const faces=Array.from(sheet.getIndex()!.array.slice(0,6*(NODES-1)));
  // Fan each interval about a point on the baseline. Move that point
  // to the zero crossing when signs differ so the two lobes meet there
  // without folding a quad back through the same plane.
  for(let i=0;i<NODES-1;i++){
    const top=i+2*NODES,base=top+NODES,zero=base+NODES;
    faces.push(top,base,zero, top,zero,top+1, top+1,zero,base+1);
  }
  sheet.setIndex(faces);
  const colours=new T.BufferAttribute(new Float32Array(3*a.count),3);
  const tint=new T.Color(),hot=new T.Color(0xf38128),cold=new T.Color(0x0bbbd2);
  sheet.setAttribute("color",colours);
  const pressure=new T.Mesh(sheet,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}));
  pressure.frustumCulled=false;
  const rail=new T.Mesh(new T.CylinderGeometry(.34,.34,p.length*1000,6).rotateZ(Math.PI/2),
    new T.MeshBasicMaterial({color:0x888692}));
  const pin=new T.Mesh(new T.SphereGeometry(3.1,18,12),new T.MeshStandardMaterial({color:0xffe89d,emissive:0x996329}));
  const curtain=new T.Group();curtain.add(pressure,pin,rail);
  const x=(i:number)=>1000*(p.length*i/(NODES-1)-p.barrel);
  rail.position.set((x(0)+x(NODES-1))*.5,0,0);
  group.add(arrows,curtain);
  const shades=new Int8Array(NODES);
  let initialized=false;
  function profile(row:Float32Array,tap:number,scale:number){
    curtain.position.y=scale*86;
    // Leave the hidden plane untouched until the first section frame.
    if(!initialized){
      for(let i=0;i<NODES;i++){
        const xi=x(i);
        a.setXYZ(i,xi,0,.45);
        a.setXYZ(i+NODES,xi,0,.45);
        a.setXYZ(i+2*NODES,xi,0,0);
        a.setXYZ(i+3*NODES,xi,0,0);
        if(i<NODES-1)a.setXYZ(i+4*NODES,0,0,0);
        colours.setXYZ(i,2,1.65,1.3);colours.setXYZ(i+NODES,2,1.65,1.3);
      }
      initialized=true;
    }
    for(let i=0;i<NODES;i++){
      const q=row[START+i]!,y=q*.020*scale;
      a.setY(i,y+1);
      a.setY(i+NODES,y-1);
      a.setY(i+2*NODES,y);
      const shade=q>0?1:-1;
      if(shades[i]!==shade){
        shades[i]=shade;
        tint.copy(shade>0?hot:cold);
        colours.setXYZ(i+2*NODES,tint.r,tint.g,tint.b);
        tint.multiplyScalar(.12);
        colours.setXYZ(i+3*NODES,tint.r,tint.g,tint.b);
        if(i<NODES-1)colours.setXYZ(i+4*NODES,tint.r,tint.g,tint.b);
      }
      if(i<NODES-1){
        const next=row[START+i+1]!;
        const fraction=q*next<0?q/(q-next):.5;
        a.setX(i+4*NODES,x(i+fraction));
      }
      if(i===tap)pin.position.set(x(i),y,0);
    }
    a.needsUpdate=colours.needsUpdate=true;
  }

  return (view:string,row:Float32Array,tap:number,scale:number,enabled:boolean)=>{
    arrows.count=0;
    curtain.visible=view==="section"&&enabled;
    if(enabled && view==="section"){
      profile(row,tap,scale);
      for(let i=0;i<samples.length;i++){
        const flow=row[AXIAL+i]!;
        const len=Math.min(32,Math.sqrt(Math.abs(flow)*1e6)*.9);
        v.copy(samples[i]!);v.x-=len*.5;
        arrow(v,along,flow,len,Math.min(4.5,.24*len));
      }
    }else if(enabled && view==="tip"){
      for(let i=0;i<34;i++){
        const f=row[CONTACT+i]!;
        // Local unilateral reaction of the facing ON the blade, away
        // from the lay. Offset to the visible edge of the half-section.
        const s=p.blade[2*i]!;
        v.set(tip+s.x*1000,-8.3+s.lay*1000,s.radius*1000+.18);
        const len=6*Math.sqrt(f);
        arrow(v,down,f,len,Math.min(.41,len*.26),reaction);
      }
      const flow=row[4]!,magnitude=Math.sqrt(Math.abs(flow)*1e6);
      const len=.93*magnitude;
      // End the entering jet just outside the window. A centred arrow
      // would bury its point inside the mouthpiece.
      v.set(tip-len-.5,-6.1,0);
      arrow(v,along,flow,len,Math.min(1.6,len*.19));
    }else if(enabled && view==="flow"){
      for(const [j,o] of outlets.entries()){
        const flow=row[j===24?11:FLOW+j]!;
        const axis=normals[j]!,len=4.3*Math.sqrt(Math.abs(flow)*1e6);
        v.copy(o).addScaledVector(axis,j===24?2:7);
        arrow(v,axis,flow,len,Math.min(j===24?11:6.2,len*.18));
      }
    }
    arrows.visible=arrows.count>0;
    if(arrows.visible){
      arrows.instanceMatrix.needsUpdate=true;
      arrows.instanceColor!.needsUpdate=true;
      arrows.computeBoundingSphere();
    }
  };
}
