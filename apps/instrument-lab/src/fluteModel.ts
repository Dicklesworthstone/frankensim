import * as T from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { Exposure, Metadata } from './fluteTrace';

// Work in millimetres in the workshop. Transform to metres once on exit.
const pi=Math.PI, v=(x:number,y:number,z:number)=>new T.Vector3(x,y,z);
const alloy=(color:number,roughness:number,metalness=1)=>
  new T.MeshStandardMaterial({color,metalness,roughness,side:T.DoubleSide});

export function fluteModel(meta:Metadata) {
  const body=new T.Group(), tube=new T.Group(), action=new T.Group();
  body.scale.setScalar(.001);
  body.add(tube,action);
  const silver=alloy(0xe1e5e8,.115), satin=alloy(0xb3b4b3,.23), gilt=alloy(0xe2ad60,.2);
  const etched=alloy(0x826339,.35);
  const recess=alloy(0x252123,.5,.25), leather=alloy(0xad7544,.67,.03);
  const buckets=new Map<T.Material,T.BufferGeometry[]>();
  function part(m:T.Material,g:T.BufferGeometry,x=0,y=0,z=0) {
    if(!buckets.has(m))buckets.set(m,[]);
    buckets.get(m)!.push(g.translate(x,y,z));
  }
  function finish(group:T.Group) {
    for(const [material,shapes] of buckets){
      const combined=mergeGeometries(shapes);
      group.add(new T.Mesh(combined,material));
      shapes.forEach(s=>s.dispose());
    }
    buckets.clear();
  }
  function rod(m:T.Material,p:T.Vector3,q:T.Vector3,r:number) {
    const axis=q.clone().sub(p), mid=p.clone().lerp(q,.5);
    const g=new T.CylinderGeometry(r,r,axis.length(),24);
    g.applyQuaternion(new T.Quaternion().setFromUnitVectors(v(0,1,0),axis.normalize()));
    part(m,g,mid.x,mid.y,mid.z);
  }
  function bead(m:T.Material,p:T.Vector3,r:number){
    part(m,new T.SphereGeometry(r,24,12),p.x,p.y,p.z);
  }
  const ring=(m:T.Material,x:number,r:number,b:number)=>
    part(m,new T.TorusGeometry(r,b,12,80).rotateY(pi/2),x);
  const sleeve=(m:T.Material,a:number,b:number,r:number)=>
    part(m,new T.CylinderGeometry(r,r,b-a,80,1,true).rotateZ(-pi/2),(a+b)/2);
  // Annular sheets with real openings, including a curved lip plate.
  function sheet(m:T.Material,n:number,rows:number,point:(a:number,f:number)=>T.Vector3) {
    const g=new T.PlaneGeometry(1,1,n,rows);
    const p=g.getAttribute('position');
    for(let j=0;j<=rows;j++)for(let i=0;i<=n;i++){
      const t=point(2*pi*i/n,j/rows);
      p.setXYZ(j*(n+1)+i,t.x,t.y,t.z);
    }
    g.computeVertexNormals();
    part(m,g);
  }
  function crown(m:T.Material,x:number,y:number,r:number,b:number) {
    part(m,new T.TorusGeometry(r,b,12,48).rotateX(pi/2),x,y);
  }
  function disk(m:T.Material,x:number,y:number,r:number,h:number) {
    part(m,new T.CylinderGeometry(r,r,h,48),x,y);
  }
  const length=1000*meta.length;
  const bore=(x:number)=>{
    const s=T.MathUtils.clamp(x/length,0,1)*meta.cells;
    return T.MathUtils.lerp(meta.bore[Math.floor(s)]!,meta.bore[Math.ceil(s)]!,s%1)*1000;
  };
  const holes=meta.holes.map(([x,r,h])=>({x:x!*1000,r:r!*1000,h:h!*1000}));
  const all=[{x:0,r:5.9244,h:5.0323},...holes];
  for(const [j,{x,r,h}] of all.entries()){
    const left=j?(x+all[j-1]!.x)/2:-meta.stub*1000;
    const right=j===all.length-1?length:(x+all[j+1]!.x)/2;
    const R=bore(x)+.4, b=j?r:4.937;
    // Unroll the upper cylinder and bridge the elliptical opening to
    // the boundary of its strip. Include the long headjoint taper.
    for(const side of [0,1]){
      sheet(side?recess:silver,128, j?3:32,(a,f)=>{
        const c=Math.cos(a),s=Math.sin(a);
        const edge=Math.min((c>=0?right-x:x-left)/Math.max(1e-9,Math.abs(c)),pi*R/(2*Math.max(1e-9,Math.abs(s))));
        const u=x+c*(r+(edge-r)*f);
        const theta=T.MathUtils.lerp(Math.asin(b*s/R),s*edge/R,f);
        const radius=bore(u)+(side?0:.4);
        return v(u,radius*Math.cos(theta),radius*Math.sin(theta));
      });
      sheet(side?recess:silver,48,j?1:32,(a,f)=>{
        const u=left+f*(right-left),theta=(a+pi)/2;
        return v(u,(bore(u)+(side?0:.4))*Math.cos(theta),(bore(u)+(side?0:.4))*Math.sin(theta));
      });
    }
    for(const d of [0,.45]){
      sheet(d?silver:satin,64,2,(a,f)=>{
        const z=(b+d)*Math.sin(a);
        return v(x+(r+d)*Math.cos(a),T.MathUtils.lerp(Math.sqrt((R-.4)**2-z*z),R+h-.4,f),z);
      });
    }
    if(j){
      crown(silver,x,R+h-.49,r+.19,.33);
    }else{
      const plate=(a:number,f:number)=>{
        const c=Math.cos(a),s=Math.sin(a);
        const z=b*s+f*s*(5.4+3*c*c);
        return v(c*(r+14*f+2*f*s*s),R+h-.22-z*z*.037-.76*f*f,z);
      };
      for(const d of [0,.64])
        sheet(gilt,128,18,(a,f)=>plate(a,f).add(v(0,-d,0)));
      for(const f of [0,1])
        sheet(gilt,128,2,(a,t)=>plate(a,f).add(v(0,-.64*t,0)));
      for(const f of [.08,.88,.93])
        sheet(etched,128,2,(a,t)=>plate(a,f+.007*t).add(v(0,.012,0)));
      // Decorative chased scrolls only, outside the acoustic window.
      for(const side of [0,pi]) for(const s of [-1,1]){
        sheet(etched,100,2,(a,t)=>{
          const f=.53+.25*Math.cos(a*1.85)*(a/(2*pi));
          const angle=side+s*(.31+.38*Math.sin(a*1.85)*(a/(2*pi))+.012*t);
          return plate(angle,f).add(v(0,.02,0));
        });
      }
    }
  }
  // Stopper, knurled crown, joint ferrules and foot rim.
  const stop=-meta.stub*1000;
  rod(recess,v(stop-2,0,0),v(stop,0,0),bore(0));
  sleeve(satin,stop-22,stop+.1,8.9);
  rod(silver,v(stop-27,0,0),v(stop-21,0,0),10);
  for(let i=0;i<68;i++){
    const y=10*Math.cos(2*pi*i/68),z=10*Math.sin(2*pi*i/68);
    rod(silver,v(stop-26,y,z),v(stop-22,y,z),.25);
  }
  for(const x of [stop-27,stop-21,stop-18])ring(x===stop-21?gilt:silver,x,9.8,.57);
  for(const [a,b] of [[112,163],[505,521],[length-6,length]] as const){
    sleeve(satin,a,b,10.52);
    for(const d of [a+.6,a+2,a+3.2,b-2,b-.5]) ring(d===a+2?gilt:silver,d,10.53,.43);
  }
  ring(silver,length,10,.55);
  finish(tube);
  for(const sign of [-1,1]){
    const z=sign*11.4;
    rod(satin,v(193,8,z),v(619,8,z),1.26);
    for(const x of [194,235,265,307,351,398,451,490,522,580,618]){
      const p=v(x,8,z);
      rod(silver,v(x,3,sign*8),p,1.63);
      bead(silver,p,2.22);
      rod(gilt,p,v(x,10.52,z),.87);
      part(recess,new T.BoxGeometry(1.3,.1,.23),x,10.54,z);
    }
  }
  finish(action);
  const cups=holes.map(({x,r,h},i)=>{
    const pivot=new T.Group();
    const z=(i%3===0?-1:1)*11.4, y=bore(x)+h;
    rod(satin,v(x-5,8,z),v(x+5,8,z),1.75);
    rod(silver,v(x,8,z),v(x,y+2.6,0),1.22);
    rod(silver,v(x-2,9,z),v(x-2,y+1.4,0),.61);
    disk(leather,x,y+.48,r+.7,.91);
    disk(silver,x,y+1.5,r+1.23,1.52);
    crown(silver,x,y+2.1,r+.78,.58);
    crown(satin,x,y+2.3,r-.31,.24);
    sheet(silver,48,10,(a,t)=>{
      const radius=(r-.39)*t;
      return v(x+radius*Math.cos(a),y+2.32+.38*t*t,radius*Math.sin(a));
    });
    crown(satin,x,y+2.41,1.7,.12);
    bead(gilt,v(x,y+2.11,0),.94);
    if(i>=3){
      const arm=v(x,y+2.92,z*.63);
      rod(silver,arm,v(x,y+2.76,.8*Math.sign(z)),.43);
      rod(silver,arm,v(x,8,z),.7);
      bead(silver,arm,.73);
    }
    if([2,6,11,13,15].includes(i)){
      rod(silver,v(x,8,z),v(x-6,16,z*1.62),1.05);
      part(silver,new T.SphereGeometry(1,32,12).scale(6.8,1.38,3.5),x-6,16,z*1.62);
    }
    finish(pivot);
    for(const child of pivot.children) child.position.set(-x,-8,-z);
    pivot.position.set(x,8,z);
    action.add(pivot);
    return {pivot,z};
  });
  // Ribbon joins the commanded lip slot to the range of jet displacements
  // sampled at the edge. There is no interior CFD field on this lumped jet.
  const veil=new T.Mesh(new T.BoxGeometry(1,1,1),
    new T.MeshBasicMaterial({color:0x71f6da,transparent:true,opacity:.53,side:T.DoubleSide}));
  const lips=new T.Mesh(new T.BoxGeometry(1,1,1),new T.MeshBasicMaterial({color:0xffcd75}));
  const sheetPos=veil.geometry.getAttribute('position'), template=sheetPos.array.slice();
  body.add(veil,lips);
  // Centred pressure envelope. Radius uses a fixed, labelled visual scale.
  const column=new T.Mesh(new T.CylinderGeometry(1,1,length,32,meta.cells,true).rotateZ(pi/2),
    new T.MeshStandardMaterial({vertexColors:true,roughness:.32,side:T.DoubleSide}));
  column.position.x=length/2;
  body.add(column);
  const pos=column.geometry.getAttribute('position'), rest=pos.array.slice();
  const colors=new T.BufferAttribute(new Float32Array(pos.count*3),3);
  column.geometry.setAttribute('color',colors);
  const hot=new T.Color(0xff8430), cool=new T.Color(0x1696bb), c=new T.Color();
  // Reference hoops mark the physical stations even when a pad is shut.
  const stations=[0,length,...holes.map(h=>h.x)].map(x=>{
    const hoop=new T.Mesh(new T.TorusGeometry(1,.019,6,48).rotateY(pi/2),
      new T.MeshBasicMaterial({color:0xffdaa6}));
    hoop.position.x=x;
    body.add(hoop);
    return hoop;
  });
  const streams=[0,length,...holes.map(h=>h.x)].map(x=>{
    const s=new T.Mesh(new T.CylinderGeometry(.48,2.2,1,12),new T.MeshBasicMaterial({color:0xffdc97}));
    s.position.x=x;
    body.add(s);
    return s;
  });
  function update(f:Exposure,mode:number){
    cups.forEach(({pivot,z},i)=>{pivot.rotation.x=Math.sign(z)*.31*f.keys[i]!;});
    tube.visible=action.visible=mode!==3;
    column.visible=mode===3;
    veil.visible=lips.visible=mode===2&&f.speed>0;
    if(veil.visible){
      const low=Math.min(...f.eta), high=Math.max(...f.eta);
      const lipY=bore(0)+all[0]!.h-f.offset*1000;
      const start=f.reach*1000-4.937;
      lips.position.set(0,lipY,start);
      lips.scale.set(f.span*1000,f.height*1000,.12);
      for(let j=0;j<sheetPos.count;j++){
        const exit=template[j*3+2]!>0;
        const dy=template[j*3+1]!;
        sheetPos.setXYZ(j,template[j*3]!*f.span*1000,
          lipY+1000*(exit?f.height*dy:dy>0?high:low),exit?start:-4.937);
      }
      sheetPos.needsUpdate=true;
    }
    const radius=(j:number)=>2+1.48*Math.sqrt(f.rms[j]!);
    streams.forEach((s,i)=>{
      const station=stations[i]!;
      station.visible=mode===3;
      const r=radius(Math.round(s.position.x/length*meta.cells))+1;
      station.scale.setScalar(r);
      s.visible=mode===3&&f.flow[i]!>0;
      s.scale.y=f.flow[i]!*125000;
      s.position.y=r+s.scale.y/2;
    });
    if(mode!==3)return;
    for(let i=0;i<pos.count;i++){
      const j=Math.round((rest[3*i]!/length+.5)*meta.cells);
      const a=f.rms[j]!, rad=radius(j);
      pos.setY(i,rest[i*3+1]!*rad);
      pos.setZ(i,rest[i*3+2]!*rad);
      c.copy(cool).lerp(hot,T.MathUtils.clamp(a/450,0,1));
      colors.setXYZ(i,c.r,c.g,c.b);
    }
    pos.needsUpdate=colors.needsUpdate=true;
    column.geometry.computeVertexNormals();
  }
  return {body,update};
}
