import * as T from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { Exposure, FluteGeometry } from './fluteTrace';
import { airVectors, bellyRows, lipPlate, plateRows, pressureSlice, sectionShell, shoulderRows } from './fluteSection.ts';

// Work in millimetres in the workshop. Transform to metres once on exit.
const pi=Math.PI, v=(x:number,y:number,z:number)=>new T.Vector3(x,y,z);
const alloy=(color:number,roughness:number,metalness=1)=>
  new T.MeshStandardMaterial({color,metalness,roughness,side:T.DoubleSide});

// Fine concentric tool marks on the turned metal. Restrict the variation
// to microfacet roughness. Mip filtering flattens it at concert distance.
function turned(){
  const size=256,data=new Uint8Array(size*size*4).fill(255);
  // Only green varies. Each column shares the same tool mark phase.
  for(let i=0;i<size;i++){
    const a=2*pi*i/size,phase=.45*Math.cos(3*a);
    for(let j=0;j<size;j++){
      const b=2*pi*j/size;
      data[4*(j*size+i)+1]=209+24*Math.sin(81*b+phase)+12*Math.sin(39*b+a)+8*Math.sin(71*a-29*b);
    }
  }
  const map=new T.DataTexture(data,size,size);
  map.minFilter=T.LinearMipmapLinearFilter;map.magFilter=T.LinearFilter;
  map.generateMipmaps=map.needsUpdate=true;
  return map;
}

export function fluteModel(meta:FluteGeometry) {
  const body=new T.Group(), tube=new T.Group(), action=new T.Group();
  body.scale.setScalar(.001);
  body.add(tube,action);
  const silver=alloy(0xe1e5e8,.145), satin=alloy(0xb3b4b3,.3), gilt=alloy(0xe2ad60,.25);
  silver.roughnessMap=satin.roughnessMap=turned();
  const etched=alloy(0x826339,.35);
  // Satin inside the opening. Avoid a bright screen-space reflection
  // of the air diagram on the wall behind it.
  const riser=alloy(0xd8ae6b,.69);
  const recess=alloy(0x252123,.5,.25), leather=alloy(0xad7544,.67,.03);
  // Keep the mesh batches and pipelines alive. All solid parts, including
  // the pad faces, change together. Preserve dark recesses on the inside.
  const finishes=[silver,satin,gilt,etched,recess,leather,riser];
  const original=finishes.map(m=>m.clone());
  const yellow=[0xffc759,0xe9a238,0xffd37a,0xa46319,0x493215,0xd69536,0xf2ba61];
  let metal=false;
  function material(gold:boolean){
    if(gold===metal)return;
    metal=gold;
    finishes.forEach((m,i)=>{
      const base=original[i]!;
      if(gold)m.color.setHex(yellow[i]!);
      else m.color.copy(base.color);
      m.metalness=gold?1:base.metalness;
      m.roughness=gold&&m===leather ? .26 : base.roughness;
    });
  }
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
    // A closed sheet has two UVs on the seam, but only one normal.
    const normals=g.getAttribute('normal'),normal=v(0,0,0),other=v(0,0,0);
    for(let j=0;j<=rows;j++){
      const i=j*(n+1);
      if(normal.fromBufferAttribute(p,i).distanceToSquared(other.fromBufferAttribute(p,i+n))>1e-12)continue;
      normal.fromBufferAttribute(normals,i).add(other.fromBufferAttribute(normals,i+n)).normalize();
      for(const k of [i,i+n])normals.setXYZ(k,normal.x,normal.y,normal.z);
    }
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
  const wall=meta.metal.gauge*1000,plate=lipPlate(bore(0),wall);
  for(const [j,{x,r,h}] of all.entries()){
    const left=j?(x+all[j-1]!.x)/2:-meta.stub*1000;
    const right=j===all.length-1?length:(x+all[j+1]!.x)/2;
    const R=bore(x)+wall, b=j?r:4.937;
    // Unroll the upper cylinder and bridge the elliptical opening to
    // the boundary of its strip. Include the long headjoint taper.
    for(const side of [0,1]){
      const rim=(a:number)=>plate(a,0,!side);
      const skin=(u:number)=>bore(u)+(side?0:wall);
      sheet(side?recess:silver,j?128:256,j?3:shoulderRows,(a,f)=>{
        const c=Math.cos(a),s=Math.sin(a);
        const edge=Math.min((c>=0?right-x:x-left)/Math.max(1e-9,Math.abs(c)),pi*R/(2*Math.max(1e-9,Math.abs(s))));
        const start=j?v(x+r*c,0,b*s):rim(a);
        const u=T.MathUtils.lerp(start.x,x+c*edge,f);
        const theta=T.MathUtils.lerp(Math.asin(start.z/(j?R:skin(start.x))),s*edge/R,f);
        const radius=skin(u);
        return v(u,radius*Math.cos(theta),radius*Math.sin(theta));
      });
      sheet(side?recess:silver,bellyRows,j?1:32,(a,f)=>{
        // Put an exact ring at the Jet cut, including the underside.
        const u=j?left+f*(right-left):f<1/8?T.MathUtils.lerp(left,0,8*f):right*(8*f-1)/7;
        const theta=(a+pi)/2;
        const radius=skin(u);
        return v(u,radius*Math.cos(theta),radius*Math.sin(theta));
      });
      if(!j)sheet(riser,256,1,(a,f)=>{
        const p=rim(a);
        const radius=skin(p.x);
        // Wind the inner wall toward the air, the outer wall away.
        p.y=T.MathUtils.lerp(Math.sqrt(radius*radius-p.z*p.z),p.y,side?1-f:f);
        return p;
      });
    }
    if(j){
      for(const d of [0,.45]){
        sheet(d?silver:satin,128,2,(a,f)=>{
          const z=(b+d)*Math.sin(a);
          return v(x+(r+d)*Math.cos(a),T.MathUtils.lerp(Math.sqrt((R-.4)**2-z*z),R+h-.4,f),z);
        });
      }
      crown(silver,x,R+h-.49,r+.19,.33);
    }else{
      for(const under of [false,true])
        sheet(gilt,256,plateRows,(a,f)=>plate(a,f,under));
      // Only the outside perimeter needs a return. The inner edge
      // already meets the riser over its entire circumference.
      sheet(gilt,256,1,(a,t)=>plate(a,1,!!t));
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
  const {longitudinal,transverse}=sectionShell(tube,meta,bore,satin);
  const pressure=pressureSlice(meta),flow=airVectors(meta);
  body.add(longitudinal,transverse,pressure.slice,flow.group);
  // Drawn silver posts, swivelling barrels, springs and key stops.
  // Mechanism stations are illustrative. The sealing faces are centred
  // on the actual acoustic ports, including the two high trill vents.
  const ball=(m:T.Material,x:number,y:number,z:number,a:number,b:number,c:number)=>
    part(m,new T.SphereGeometry(1,28,14).scale(a,b,c),x,y,z);
  const bridge=(m:T.Material,path:T.Vector3[],r:number)=>
    part(m,new T.TubeGeometry(new T.CatmullRomCurve3(path),24,r,12,false));
  const screw=(x:number,y:number,z:number)=>{
    ball(silver,x,y,z,1.3,.75,1.3);
    part(recess,new T.BoxGeometry(1.9,.13,.3).rotateY(.84),x,y+.71,z);
  };
  for(const [z,posts] of [
    [-11.7,[199,235,258,305,350,373,401,425,454,490]],
    [-11.7,[522,553,584,622]],[11.5,[235,266,305,334]],[11.5,[521,554]],
  ] as const){
    const p=(x:number)=>v(x,7.8,z);
    const end=posts.at(-1)!;
    rod(silver,p(posts[0]),p(end),1.16);
    for(const x of posts){
      const base=v(x,3.5,z*.74),mid=p(x);
      ball(satin,x,base.y,base.z,3.4,1.87,1.95);
      rod(silver,base,mid,1.54);
      bead(silver,mid,2.27);
      screw(x,9.57,z);
      if(x!==end) {
        rod(etched,v(x,5,z),v(x+16,5.85,z*.84),.23);
        rod(satin,p(x+2),p(x+4),1.53);
      }
    }
  }
  // The thumb key and its second touchpiece run underneath the body.
  for(const x of [257,291]){
    bridge(silver,[v(x,7.8,11.5),v(x-2,-5,12.5),v(x+6,-12,6)],1.58);
    ball(silver,x+8,-13,5,10,1.7,5.6);
  }
  // Short cylindrical rollers on the foot joint, beside the spatulas.
  for(const [i,z] of [9,14].entries()) {
    rod(silver,v(520,14,z),v(542,14,z),2.24);
    for(const x of [519,543]) {
      bead(silver,v(x,14,z),2.46);
      rod(silver,v(x,14,z),v(x+3,9,11.5),1.36);
    }
    ball(satin,518-i*4,14,z,2.7,1.89,2.75);
  }
  finish(action);
  // Leave the near-side thumb mechanism off the section, where it would
  // obscure both the gas and the location of the vents.
  const posts=action.children.slice();
  const cups=holes.map(({x,r,h},i)=>{
    const pivot=new T.Group();
    const z=i===2||i===12?11.5:-11.7, y=bore(x)+h+.08;
    const pierced=[4,6,9,10,11].includes(i);
    const hole=pierced?3.1:0;
    const sleeve=(dx:number)=>v(x+dx,7.8,z);
    rod(satin,sleeve(-5.9),sleeve(5.9),1.78);
    for(const a of [-5.55,5.55])rod(silver,sleeve(a-.3),sleeve(a+.3),1.92);
    // Spun key cups. Roll both edges, recess the touch surface and
    // reveal the leather underside and central chimney on a ring key.
    function spin(m:T.Material,profile:number[][]){
      part(m,new T.LatheGeometry(profile.map(([r,a])=>new T.Vector2(r!,a!)),56),x,y);
    }
    spin(leather,[[hole,1.5],[hole,0],[r+.82,0],[r+.86,1.62]]);
    spin(silver,[[r+.76,.76],[r+1.06,.7],[r+1.26,.95],[r+1.32,2.48],
      [r+1.19,2.86],[r+.77,3.05],[r+.22,3.08],[r-.17,2.76],[r-.37,2.51],
      [r-.84,2.4],[hole+.5,2.29],[hole,2.45]]);
    crown(silver,x,y+2.88,r+.61,.27);
    crown(satin,x,y+2.48,r-.75,.14);
    if(pierced){
      spin(satin,[[hole+.66,2.26],[hole+.2,2.58],[hole-.28,2.52],[hole-.74,1.96],
        [hole-.79,.17],[hole-.45,0],[hole,0]]);
      crown(silver,x,y+2.48,hole-.1,.22);
    }else {
      ball(silver,x,y+2.23,0,r-.46,.4,r-.46);
      // Point arm, tapered in plan and in section, soldered to the barrel.
      const arm=v(x,y+3.21,z*.57), tip=v(x,y+2.69,.2*Math.sign(z));
      const axis=tip.clone().sub(arm);
      part(silver,new T.CylinderGeometry(.2,1.68,axis.length(),18).scale(1,1,.55)
        .applyQuaternion(new T.Quaternion().setFromUnitVectors(v(0,1,0),axis.normalize())),
        x,(arm.y+tip.y)/2,(arm.z+tip.z)/2);
      bead(silver,arm,1.12);
    }
    bridge(silver,[sleeve(0),v(x,y+1,z*.95),v(x,y+2.66,z*.79),
      v(x,y+2.63,Math.sign(z)*(r+.55))],1.39);
    rod(satin,sleeve(-3),v(x-3,10.8,z*1.29),.94);
    ball(gilt,x-3,10.8,z*1.29,1.06,.74,1.05);
    if([2,7,12,13].includes(i)){
      const toe=i===7?1:Math.sign(z);
      const end=v(x-6,16,toe*(i===7?20:18));
      bridge(silver,[sleeve(2),v(x+4,14,z),v(x+1,16.2,13*toe),end],1.32);
      ball(silver,end.x,end.y,end.z,8.2,1.48,4.57);
    }
    if(i===0||i===1){
      const q=i===0?453:425;
      rod(silver,v(q,7.8,z),v(q,12.8,-8),1.02);
      ball(silver,q,13.1,-8,3.18,1.4,4.04);
    }
    finish(pivot);
    for(const child of pivot.children)child.position.set(-x,-7.8,-z);
    pivot.position.set(x,7.8,z);
    action.add(pivot);
    return {pivot,z};
  });
  for(const group of [tube,action,longitudinal,transverse])group.traverse(o=>{
    if(o instanceof T.Mesh)o.castShadow=o.receiveShadow=true;
  });
  // The jet has a finite thickness. Pencil through the Bickley profile at
  // thirteen stations, from -2b to +2b. All nine strips share one draw.
  const layers=Array.from({length:9},()=>new T.PlaneGeometry(1,1,12,8));
  const veil=new T.Mesh(mergeGeometries(layers),
    new T.MeshBasicMaterial({vertexColors:true,transparent:true,opacity:.72,depthWrite:false,side:T.DoubleSide}));
  for(const layer of layers)layer.dispose();
  // The slot and contour ink belong to the translucent diagram.
  // Depth-test against the instrument without writing into the depth
  // buffer the Cinematic lighting passes use for the metal.
  const lips=new T.Mesh(new T.BoxGeometry(1,1,1),new T.MeshBasicMaterial({
    color:0xffcb80,transparent:true,depthWrite:false,
  }));
  const sheetPos=veil.geometry.getAttribute('position');
  const dye=new T.BufferAttribute(new Float32Array(sheetPos.count*4),4);
  // The ribbons move, but each vertex keeps its place in the Bickley profile.
  for(let j=0;j<sheetPos.count;j++){
    const s=(j%13)/12, t=(Math.floor(j/13)%9)/8-.5;
    const section=(Math.floor(j/(13*9))-4)/2;
    const weight=1/Math.cosh(section)**2;
    dye.setXYZW(j,.06+.45*(t*2)**6,.48+.52*weight,.52+.48*s,weight);
  }
  veil.geometry.setAttribute('color',dye);
  veil.frustumCulled=false;
  body.add(veil,lips);
  // On the meridian look into a slice of the jet. Draw its continuous
  // Bickley profile in one pass instead of looking along nine sheets.
  const profile=new T.PlaneGeometry(1,1,12,32);
  const ink=new T.BufferAttribute(new Float32Array(13*33*4),4);
  // All thirteen stations share the same transverse Bickley profile.
  const profileRows=Array.from({length:33},(_,row)=>{
    const u=(16-row)/6,weight=1/Math.cosh(u)**2;
    return {u,red:.008+.09*weight,green:.18+.28*weight,
      jetAlpha:.9*weight,envelopeAlpha:.72*Math.sqrt(weight)-.09};
  });
  profile.setAttribute('color',ink);
  const crossJet=new T.Mesh(profile,new T.MeshBasicMaterial({
    vertexColors:true,transparent:true,depthWrite:false,side:T.DoubleSide,
  }));
  crossJet.frustumCulled=false;
  body.add(crossJet);
  // Highlight equal-speed contours, the centreline and the two observed
  // bounds at real time. Restrict all three strokes to the flight.
  const traces=Array.from({length:3},()=>new T.PlaneGeometry(1,1,12,1));
  const lines=mergeGeometries(traces);
  traces.forEach(g=>g.dispose());
  const stroke=new T.Mesh(lines,new T.MeshBasicMaterial({
    vertexColors:true,side:T.DoubleSide,transparent:true,depthWrite:false,
  }));
  stroke.renderOrder=1;
  const strokeColor=new T.BufferAttribute(new Float32Array(78*3),3);
  lines.setAttribute('color',strokeColor);
  stroke.frustumCulled=false;
  body.add(stroke);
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
  function update(f:Exposure,mode:number,section=false,air=true){
    cups.forEach(({pivot,z},i)=>{pivot.rotation.x=Math.sign(z)*.31*f.keys[i]!;});
    const cut=mode===3&&section,mouth=mode===2&&section;
    body.scale.y=cut?.003:.001;
    tube.visible=mode!==3&&!mouth;
    longitudinal.visible=pressure.slice.visible=cut;
    transverse.visible=mouth;
    action.visible=(mode!==3||cut)&&!mouth;
    for(const mesh of posts)mesh.visible=!cut;
    column.visible=mode===3&&!cut;
    if(cut)pressure.paint(f);
    flow.group.visible=cut||(mode<2&&air);
    if(flow.group.visible)flow.update(f,mode,cut);
    lips.visible=mode===2&&f.speed>0;
    veil.visible=lips.visible&&!mouth;
    crossJet.visible=lips.visible&&mouth;
    stroke.visible=crossJet.visible;
    if(lips.visible){
      const lipY=bore(0)+wall+all[0]!.h-.22-f.offset*1000;
      const start=f.reach*1000-4.937;
      lips.position.set(mouth?-f.span*250:0,lipY-.037*start*start,start);
      lips.scale.set(f.span*(mouth?500:1000),f.height*1000,.12);
      const low=Math.min(...f.eta),high=Math.max(...f.eta);
      // The reference plane runs from the slot to the sharp edge, not
      // along the surface of the lip plate. Both lie above the aperture.
      const inletY=lipY-.037*start*start,edgeY=lipY-.037*4.937**2;
      if(mouth){
        const p=profile.getAttribute('position');
        const b=.4*f.height;
        for(let row=0;row<profileRows.length;row++){
          const {u,red,green,jetAlpha,envelopeAlpha}=profileRows[row]!;
          const normal=b*u,alpha=f.jet?jetAlpha:envelopeAlpha;
          const envelope=f.jet?0:T.MathUtils.lerp(low,high,.5+u*3/16);
          for(let k=0;k<13;k++){
            const j=row*13+k,s=k/12;
            const dy=(f.jet?f.jet[k]!:s*envelope)+normal;
            const y=T.MathUtils.lerp(inletY,edgeY,s)+dy*1000;
            p.setXYZ(j,.025,y,start-s*1000*f.reach);
            const above=dy>f.offset;
            ink.setXYZW(j,red,above?.8:green,above?.54:1,alpha);
          }
        }
        p.needsUpdate=ink.needsUpdate=true;
        const trail=lines.getAttribute('position'),centreHalf=.039;
        for(let i=0;i<trail.count;i++){
          const k=i%13,s=k/12,which=Math.floor(i/26)-1;
          const a=which===0;
          const eta=f.jet?f.jet[k]!+which*.4*f.height:
            s*(which<0?low:which>0?high:(high+low)*.5);
          // The bounds meet at the slot. Trim their inner edges against
          // the centre stroke rather than drawing three faces on top.
          const centre=(f.jet?f.jet[k]!:(low+high)*s*.5)*1000;
          const half=a?centreHalf:.018;
          let y=eta*1000+(i%26<13?half:-half);
          if(!a)y=centre+which*Math.max(centreHalf,which*(y-centre));
          trail.setXYZ(i,.042,T.MathUtils.lerp(inletY,edgeY,s)+y,start-s*f.reach*1000);
          if(a)strokeColor.setXYZ(i,1,2,1.8);
          else strokeColor.setXYZ(i,.03,which<0?.37:1,which<0?1:.58);
        }
        trail.needsUpdate=strokeColor.needsUpdate=true;
      }else for(let j=0;j<sheetPos.count;j++){
        const s=(j%13)/12, t=(Math.floor(j/13)%9)/8-.5;
        const section=(Math.floor(j/(13*9))-4)/2;
        const dy=f.jet?f.jet[j%13]!:s*T.MathUtils.lerp(low,high,.5+section*.25);
        const z=start-s*1000*f.reach;
        const normal=section*.4*f.height;
        sheetPos.setXYZ(j,1000*f.span*t,T.MathUtils.lerp(inletY,edgeY,s)+(dy+normal)*1000,z);
      }
      if(!mouth)sheetPos.needsUpdate=true;
    }
    if(!column.visible){
      if(stations[0]!.visible)for(const mesh of [...streams,...stations])mesh.visible=false;
      return;
    }
    const radius=(j:number)=>3+1.64*Math.sqrt(f.jet?Math.abs(f.wave[j]!):f.rms[j]!);
    streams.forEach((s,i)=>{
      const station=stations[i]!;
      station.visible=mode===3;
      const r=radius(Math.round(station.position.x/length*meta.cells))+1;
      station.scale.setScalar(r);
      const q=f.flow[i]!;
      s.visible=mode===3&&Math.abs(q)>0;
      s.scale.y=Math.abs(q)*160000;
      s.rotation.z=(q<0?pi:0)-(i===1?pi/2:0);
      s.material.color.setHex(q<0?0x7bdfff:0xffdc97);
      if(i===1){s.position.x=length+s.scale.y/2;s.position.y=0;}
      else s.position.y=r+s.scale.y/2;
    });
    for(let i=0;i<pos.count;i++){
      const j=Math.round((rest[3*i]!/length+.5)*meta.cells);
      const a=f.rms[j]!, rad=radius(j);
      pos.setY(i,rest[i*3+1]!*rad);
      pos.setZ(i,rest[i*3+2]!*rad);
      if(f.jet)c.setHex(0x193040).lerp(f.wave[j]!<0?cool:hot,Math.min(1,Math.sqrt(Math.abs(f.wave[j]!)/420)));
      else c.copy(cool).lerp(hot,T.MathUtils.clamp(a/400,0,1));
      colors.setXYZ(i,c.r,c.g,c.b);
    }
    pos.needsUpdate=colors.needsUpdate=true;
    // Analytic normals of the surface of revolution. Recover the unit
    // radial direction from the rest cylinder, including at its seam.
    const normal=column.geometry.getAttribute('normal');
    const stride=33,spacing=length/meta.cells;
    for(let j=0;j<=meta.cells;j++){
      const k=j*stride;
      const a=Math.max(0,j-1),b=Math.min(meta.cells,j+1);
      const slope=(radius(b)-radius(a))/((b-a)*spacing);
      const scale=1/Math.hypot(1,slope);
      for(let i=k;i<k+stride;i++)normal.setXYZ(i,-scale*slope,scale*rest[3*i+1]!,scale*rest[3*i+2]!);
    }
    normal.needsUpdate=true;
  }
  return {body,update,cups,material};
}
