import * as T from 'three';
import { mergeAttributes, mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { Exposure, FluteGeometry } from './fluteTrace';
import { drawButtons, type HandPlacement, type ButtonContact } from './anatomy/buttonGrip.js';
import { freeBreath } from './anatomy/freeBreath.ts';
import { airVectors, bellyRows, engraving, lipPlate, plateRows, pressureSlice, sectionShell, shoulderRows } from './fluteSection.ts';

// Work in millimetres in the workshop. Transform to metres once on exit.
const pi=Math.PI, v=(x:number,y:number,z:number)=>new T.Vector3(x,y,z);
export type Hands={state:Float32Array;travel?:Float32Array|undefined;cut:boolean;region?:'mouth'|'lips'|'lungs'|undefined};
// Player placement in the handle frame, mm. The left palm is almost
// vertical behind the tube. The right approaches from the player side.
// The origins are fixed relative to their wrist, twists in radians.
export const placement:HandPlacement[]=[
  {wrist:[306,60,-98],shoulder:[-47,-186,-249],elbow:[145,76,-299],
    origins:[[-30,-22,12],[-28,-32,85],[-5,-17,87],[17,-10,85],[37,-5,85]],
    twists:[-2.67,.14,.27,.28,.32]},
  {wrist:[453,-126,-11],shoulder:[265,-318,-249],elbow:[582,-264,-218],
    origins:[[-26,29,-12],[-34,71,31],[-13,68,36],[8,69,34],[27,65,25]],
    twists:[2.54,-.03,-.03,.03,.12]},
];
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
      data[4*(j*size+i)+1]=222+9*Math.sin(47*b+phase)+5*Math.sin(31*b+a)+3*Math.sin(23*a-17*b);
    }
  }
  const map=new T.DataTexture(data,size,size);
  map.minFilter=T.LinearMipmapLinearFilter;map.magFilter=T.LinearFilter;
  map.generateMipmaps=map.needsUpdate=true;
  return map;
}

// Static parts are indexed primitives. Write rebased triangles directly
// into the final buffer, reserving 65535 for primitive restart like Three.
function partIndices(shapes:T.BufferGeometry[]){
  let count=0,vertices=0,wide=false;
  for(const g of shapes){
    const index=g.index!,size=g.getAttribute('position').count;
    count+=index.count;
    if(!wide&&vertices+size>65535)wide=index.array.some(i=>vertices+i>=65535);
    vertices+=size;
  }
  const indices=wide?new Uint32Array(count):new Uint16Array(count);
  let offset=0,cursor=0;
  for(const g of shapes){
    const src=g.index!.array;
    for(let i=0;i<src.length;i++)indices[cursor++]=offset+src[i]!;
    offset+=g.getAttribute('position').count;
  }
  return new T.BufferAttribute(indices,1);
}

export function fluteModel(meta:FluteGeometry) {
  const body=new T.Group(), tube=new T.Group(), action=new T.Group();
  body.scale.setScalar(.001);
  body.add(tube,action);
  const silver=alloy(0xe1e5e8,.19), satin=alloy(0xb3b4b3,.34), gilt=alloy(0xe2ad60,.25);
  silver.roughnessMap=satin.roughnessMap=turned();
  const etched=alloy(0x826339,.35);
  const chased=gilt.clone();
  chased.map=engraving(true);
  // Satin inside the opening. Avoid a bright screen-space reflection
  // of the air diagram on the wall behind it.
  const riser=alloy(0xd8ae6b,.69);
  const recess=alloy(0x252123,.78,.25), leather=alloy(0xad7544,.67,.03);
  // Keep the mesh batches and pipelines alive. All solid parts, including
  // the pad faces, change together. Preserve dark recesses on the inside.
  const finishes=[silver,satin,gilt,etched,recess,leather,riser,chased];
  const original=finishes.map(m=>m.clone());
  const yellow=[0xffc759,0xe9a238,0xffd37a,0xa46319,0x493215,0xd69536,0xf2ba61,0xffd37a];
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
      const combined=new T.BufferGeometry().setIndex(partIndices(shapes));
      for(const name of Object.keys(shapes[0]!.attributes))
        combined.setAttribute(name,mergeAttributes(shapes.map(g=>g.getAttribute(name) as T.BufferAttribute)));
      group.add(new T.Mesh(combined,material));
      shapes.forEach(s=>s.dispose());
    }
    buckets.clear();
  }
  function rod(m:T.Material,p:T.Vector3,q:T.Vector3,r:number) {
    const axis=q.clone().sub(p), mid=p.clone().lerp(q,.5);
    const g=new T.CylinderGeometry(r,r,axis.length(),r>5?128:32);
    g.applyQuaternion(new T.Quaternion().setFromUnitVectors(v(0,1,0),axis.normalize()));
    part(m,g,mid.x,mid.y,mid.z);
  }
  function bead(m:T.Material,p:T.Vector3,r:number){
    part(m,new T.SphereGeometry(r,24,12),p.x,p.y,p.z);
  }
  const ring=(m:T.Material,x:number,r:number,b:number)=>
    part(m,new T.TorusGeometry(r,b,20,128).rotateY(pi/2),x);
  const sleeve=(m:T.Material,a:number,b:number,r:number)=>
    part(m,new T.CylinderGeometry(r,r,b-a,128,1,true).rotateZ(-pi/2),(a+b)/2);
  // The tube supplies every attribute itself. Share only the triangle
  // indices until finish() copies them into the material batches.
  const skinIndices=new Map<string,T.BufferAttribute>();
  function skinGrid(n:number,rows:number,outside:boolean){
    const count=(n+1)*(rows+1),key=`${n}:${rows}:${outside}`;
    let index=skinIndices.get(key);
    if(!index){
      const faces=count>65535?new Uint32Array(6*n*rows):new Uint16Array(6*n*rows);
      let k=0;
      for(let j=0;j<rows;j++)for(let i=0;i<n;i++){
        // PlaneGeometry uses (a,b,d), (b,c,d). Reverse each outside face.
        const a=j*(n+1)+i,b=a+n+1,c=b+1,d=a+1;
        faces[k++]=outside?b:a;faces[k++]=outside?a:b;faces[k++]=d;
        faces[k++]=outside?c:b;faces[k++]=outside?b:c;faces[k++]=d;
      }
      index=new T.BufferAttribute(faces,1);
      skinIndices.set(key,index);
    }
    return new T.BufferGeometry().setIndex(index)
      .setAttribute('position',new T.BufferAttribute(new Float32Array(count*3),3))
      .setAttribute('normal',new T.BufferAttribute(new Float32Array(count*3),3))
      .setAttribute('uv',new T.BufferAttribute(new Float32Array(count*2),2));
  }
  // Annular sheets with real openings, including a curved lip plate.
  function sheet(m:T.Material,n:number,rows:number,point:(a:number,f:number,i:number)=>T.Vector3,
    skin?:'inside'|'outside') {
    const g=skin?skinGrid(n,rows,skin==='outside'):new T.PlaneGeometry(1,1,n,rows);
    const p=g.getAttribute('position');
    for(let j=0;j<=rows;j++)for(let i=0;i<=n;i++){
      const t=point(2*pi*i/n,j/rows,i);
      p.setXYZ(j*(n+1)+i,t.x,t.y,t.z);
    }
    if(skin){
      // A cylinder has one normal field, independent of the triangulation
      // around the vents. Match UVs and the bore taper across every join.
      const sign=skin==='outside'?1:-1;
      const normal=g.getAttribute('normal'),uv=g.getAttribute('uv');
      const underside=n===bellyRows;
      for(let i=0;i<p.count;i++){
        const x=p.getX(i),y=p.getY(i),z=p.getZ(i),r=Math.hypot(y,z);
        const slope=bore(x+.5)-bore(x-.5);
        const k=sign/Math.hypot(1,slope);
        normal.setXYZ(i,-k*slope,k*y/r,k*z/r);
        const angle=Math.atan2(z,y);
        uv.setXY(i,(x+meta.stub*1000)/(length+meta.stub*1000),angle/(2*pi)+(underside&&angle<0?1.25:.25));
      }
      part(m,g);
      return;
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
  const length=1000*meta.length,segments=192;
  const bore=(x:number)=>{
    const s=T.MathUtils.clamp(x/length,0,1)*meta.cells;
    return T.MathUtils.lerp(meta.bore[Math.floor(s)]!,meta.bore[Math.ceil(s)]!,s%1)*1000;
  };
  const holes=meta.holes.map(([x,r,h])=>({x:x!*1000,r:r!*1000,h:h!*1000}));
  const all=[{x:0,r:5.9244,h:5.0323},...holes];
  const wall=meta.metal.gauge*1000,plate=lipPlate(bore(0),wall);
  // The first row of each shoulder sets both endpoints of every ruling
  // in (x, angle), including a separate column for each side of the seam.
  const rulings=new Float64Array(4*(segments+1));
  for(const [j,{x,r,h}] of all.entries()){
    const left=j?(x+all[j-1]!.x)/2:-meta.stub*1000;
    const right=j===all.length-1?length:(x+all[j+1]!.x)/2;
    const R=bore(x)+wall;
    // Unroll the upper cylinder and bridge the elliptical opening to
    // the boundary of its strip. Include the long headjoint taper.
    for(const side of [0,1]){
      const rim=(a:number)=>plate(a,0,!side);
      const skin=(u:number)=>bore(u)+(side?0:wall);
      const surface=side?'inside':'outside';
      // Match all four corners and both end arcs exactly. Casting rays
      // from the hole misses the corners of long, narrow strips.
      sheet(side?recess:silver,segments,j?6:shoulderRows,(a,f,i)=>{
        const k=4*i;
        if(f===0){
          const c=Math.cos(a),s=Math.sin(a),margin=side?0:.45;
          const start=j?v(x+(r+margin)*c,0,(r+margin)*s):rim(a);
          const along=T.MathUtils.clamp(4*Math.atan2(c,Math.abs(s))/pi,-1,1);
          rulings[k]=start.x;
          rulings[k+1]=x+(c>=0?right-x:x-left)*along;
          rulings[k+2]=Math.asin(start.z/skin(start.x));
          rulings[k+3]=T.MathUtils.clamp(2*Math.atan2(s,Math.abs(c)),-pi/2,pi/2);
        }
        const u=T.MathUtils.lerp(rulings[k]!,rulings[k+1]!,f);
        const theta=T.MathUtils.lerp(rulings[k+2]!,rulings[k+3]!,f);
        const radius=skin(u);
        return v(u,radius*Math.cos(theta),radius*Math.sin(theta));
      },surface);
      sheet(side?recess:silver,bellyRows,j?1:32,(a,f)=>{
        // Put an exact ring at the Jet cut, including the underside.
        const u=j?left+f*(right-left):f<1/8?T.MathUtils.lerp(left,0,8*f):right*(8*f-1)/7;
        const theta=(a+pi)/2;
        const radius=skin(u);
        return v(u,radius*Math.cos(theta),radius*Math.sin(theta));
      },surface);
      if(!j)sheet(riser,segments,1,(a,f)=>{
        const p=rim(a);
        const radius=skin(p.x);
        // Wind the inner wall toward the air, the outer wall away.
        p.y=T.MathUtils.lerp(Math.sqrt(radius*radius-p.z*p.z),p.y,side?1-f:f);
        return p;
      });
    }
    if(j){
      for(const d of [0,.45]){
        sheet(d?silver:satin,segments,1,(a,f)=>{
          const z=(r+d)*Math.sin(a);
          const base=d?R:bore(x);
          return v(x+(r+d)*Math.cos(a),T.MathUtils.lerp(Math.sqrt(base*base-z*z),bore(x)+h-.145,f),z);
        });
      }
      // The rolled seat joins both walls and just touches a closed
      // pad. A complete torus here used to protrude inside the vent.
      sheet(silver,segments,8,(a,f)=>{
        const radius=r+.225*(1+Math.cos(pi*f));
        return v(x+radius*Math.cos(a),bore(x)+h-.145+.225*Math.sin(pi*f),radius*Math.sin(a));
      });
    }else{
      for(const under of [false,true])
        sheet(under?gilt:chased,segments,plateRows,(a,f)=>plate(a,f,under));
      // Only the outside perimeter needs a return. The inner edge
      // already meets the riser over its entire circumference.
      sheet(gilt,segments,1,(a,t)=>plate(a,1,!!t));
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
  // Keep the ferrule clear of the last body vent at 499.5 mm.
  for(const [a,b] of [[112,163],[510,521],[length-6,length]] as const){
    sleeve(satin,a,b,10.52);
    for(const d of [a+.6,a+2,a+3.2,b-1.6])ring(d===a+2?gilt:silver,d,10.53,.43);
    if(b!==length)ring(silver,b-.5,10.53,.43);
  }
  ring(silver,length,10,.55);
  finish(tube);
  skinIndices.clear();
  const {longitudinal,transverse}=sectionShell(tube,meta,bore,satin);
  const pressure=pressureSlice(meta),flow=airVectors(meta);
  body.add(longitudinal,transverse,pressure.slice,flow.group);
  // Drawn silver posts, swivelling barrels, springs and key stops.
  // Mechanism stations are illustrative. The sealing faces are centred
  // on the actual acoustic ports, including the two high trill vents.
  const ball=(m:T.Material,x:number,y:number,z:number,a:number,b:number,c:number)=>
    part(m,new T.SphereGeometry(1,a>4?48:28,a>4?24:14).scale(a,b,c),x,y,z);
  const bridge=(m:T.Material,path:T.Vector3[],r:number)=>
    part(m,new T.TubeGeometry(new T.CatmullRomCurve3(path),36,r,20,false));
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
  finish(action);
  // Leave the near-side thumb mechanism off the section, where it would
  // obscure both the gas and the location of the vents.
  const posts=action.children.slice();
  // Offset touchpieces have their own motion. An open lower G
  // vent alone, for instance, cannot tell us if the little finger
  // depressed its lever. The shanks slide inside the adjacent sockets.
  const buttons=[
    {axis:0,x:278,y:23.1,z:1,pin:244,rail:11.5},
    {axis:1,x:276,y:-16.5,z:6,pin:265,rail:11.5},
    {axis:9,x:291,y:-16.5,z:6,pin:300,rail:11.5},
    {axis:4,x:355,y:16,z:-21,pin:362,rail:-11.7},
    {axis:8,x:493,y:16,z:18,pin:495,rail:11.5},
    // Right middle and ring move off their cups onto the two short
    // levers. The little finger crosses three rollers and can reach
    // the separate B closer from the player side of the foot.
    {axis:6,x:426,y:17,z:6,pin:424,rail:11.5},
    {axis:7,x:455,y:17,z:6,pin:453,rail:11.5},
    {axis:8,x:503,y:16,z:18,pin:504,rail:11.5},
    {axis:8,x:513,y:16,z:18,pin:514,rail:11.5},
    {axis:8,x:523,y:16,z:18,pin:524,rail:11.5},
    {axis:8,x:518,y:19,z:26,pin:531,rail:11.5},
  ].map(({axis,x,y,z,pin,rail},i)=>{
    const group=new T.Group(),thumb=y<0,sign=Math.sign(y);
    const dy=thumb?-5:11;
    rod(satin,v(pin,7.8,rail),v(pin,dy,rail),1.66);
    const socket=new T.Group();
    finish(socket);
    action.add(socket);
    posts.push(socket);
    rod(silver,v(pin,dy-sign*4,rail),v(pin,y-sign*2,rail),1.12);
    bridge(silver,[v(pin,y-sign*2,rail),v((pin+x)/2,y-sign,rail),v(x,y,z)],1.25);
    const roller=i>=7&&i<=9;
    if(roller){
      rod(silver,v(x,y,z-5),v(x,y,z+5),2.35);
      for(const side of [-1,1]){
        const end=v(x,y,z+5.35*side);
        bead(satin,end,1.85);
        rod(silver,v(x,y-2.15,z),end,1.21);
      }
    }else{
      ball(silver,x,y,z,thumb?7.3:i<4?8.25:4.85,1.55,axis===0?7.5:i===10?3.4:5.7);
    }
    finish(group);
    action.add(group);
    return {axis,x,y:y+sign*(roller?2.35:1.55),z,group,sign};
  });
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
      part(m,new T.LatheGeometry(profile.map(([r,a])=>new T.Vector2(r!,a!)),96),x,y);
    }
    spin(leather,[[hole,1.5],[hole,0],[r+.82,0],[r+.86,1.62]]);
    // Turn the rim, bevel and crown as one profile. No near-tangent
    // spheres or stacked tori over the reflective face of the cup.
    spin(silver,[[r+.76,.76],[r+1.06,.7],[r+1.26,.95],[r+1.32,2.48],
      [r+1.27,2.69],[r+1.14,2.9],[r+.88,3.06],[r+.61,3.15],[r+.38,3.12],
      [r+.13,3.03],[r-.17,2.76],[r-.37,2.51],[r-.54,2.47],[r-.73,2.57],
      [r-.84,2.52],[r-1,2.4],...(pierced?[[hole+.66,2.26]]:
        [[(r-1)*.75,2.49],[(r-1)*.5,2.57],[(r-1)*.25,2.62],[0,2.63]])]);
    if(pierced){
      spin(satin,[[hole+.66,2.26],[hole+.34,2.48],[hole+.2,2.62],[hole-.1,2.7],
        [hole-.32,2.57],[hole-.74,1.96],[hole-.79,.17],[hole-.45,0],[hole,0]]);
    }else {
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
    if(i===13){
      const toe=Math.sign(z);
      const end=v(x-6,16,toe*18);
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
    if(o instanceof T.Mesh){
      o.castShadow=true;
      // At macro scale the opposing chimney walls are closer than the
      // filtered shadow footprint. Keep their occlusion and indirect light
      // without projecting the perforated rim's shadow back onto itself.
      o.receiveShadow=o.material!==recess&&o.material!==riser;
    }
  });
  // The jet has a finite thickness. Pencil through the Bickley profile at
  // thirteen stations, from -2b to +2b. Integrate the translucent
  // cross-section in one draw, with soft edges across the slot width.
  const layers=Array.from({length:25},()=>new T.PlaneGeometry(1,1,12,12));
  const veil=new T.Mesh(mergeGeometries(layers),
    new T.MeshBasicMaterial({vertexColors:true,transparent:true,depthWrite:false,side:T.DoubleSide}));
  for(const layer of layers)layer.dispose();
  // The slot and contour ink belong to the translucent diagram.
  // Depth-test against the instrument without writing into the depth
  // buffer the Cinematic lighting passes use for the metal.
  const lips=new T.Mesh(new T.BoxGeometry(1,1,1),new T.MeshBasicMaterial({
    color:0xffcb80,transparent:true,depthWrite:false,
  }));
  const sheetPos=veil.geometry.getAttribute('position');
  // Work in the solved jet frame (distance from the edge, deflection).
  // For the reconstruction only, incline this frame by the angle in
  // Yoshikawa, Sakamoto & Bamberger's mechanical metal flute (2005, §2).
  const plume=new T.Group(),incline=33*pi/180;
  plume.position.copy(plate(-pi/2,0));
  plume.rotation.x=-incline;
  body.add(plume);
  function flight(f:Exposure,u=0,deflection=0){
    return v(0,1000*(deflection-f.offset),1000*(1-u)*f.reach)
      .applyQuaternion(plume.quaternion).add(plume.position);
  }
  const dye=new T.BufferAttribute(new Float32Array(sheetPos.count*4),4);
  const ribbon=Array.from({length:sheetPos.count/13},(_,row)=>({
    t:row%13/12-.5,section:(Math.floor(row/13)-12)/6,
  }));
  for(let j=0;j<sheetPos.count;j++){
    const s=(j%13)/12,{t,section}=ribbon[Math.floor(j/13)]!;
    const weight=1/Math.cosh(section)**2;
    const edge=1-T.MathUtils.smoothstep(Math.abs(t),.28,.5);
    const alpha=(1-Math.exp(-.15*weight*edge))*(s===1?0:1);
    dye.setXYZW(j,.025+.35*(t*2)**6,.34+.54*weight,.68+.32*s,alpha);
  }
  veil.geometry.setAttribute('color',dye);
  veil.frustumCulled=false;
  plume.add(veil,lips);
  // On the meridian look into a slice of the jet. Draw its continuous
  // Bickley profile in one pass instead of looking along nine sheets.
  const profile=new T.PlaneGeometry(1,1,12,32);
  const ink=new T.BufferAttribute(new Float32Array(13*33*4),4);
  // All thirteen stations share the same transverse Bickley profile.
  const profileRows=Array.from({length:33},(_,row)=>{
    const u=(16-row)/6,weight=1/Math.cosh(u)**2;
    return {u,red:.008+.09*weight,green:.18+.28*weight,
      jetAlpha:.9*weight,envelopeAlpha:Math.max(0,.72*Math.sqrt(weight)-.1)};
  });
  profile.setAttribute('color',ink);
  const crossJet=new T.Mesh(profile,new T.MeshBasicMaterial({
    vertexColors:true,transparent:true,depthWrite:false,side:T.DoubleSide,
  }));
  crossJet.frustumCulled=false;
  plume.add(crossJet);
  // Highlight equal-speed contours, the centreline and the two observed
  // bounds at real time. Restrict all three strokes to the flight.
  // Use a coverage ramp on both edges of each moving stroke. Temporal
  // reconstruction alone cannot smooth a trace moving every exposure.
  const bands=[1.55,.45,-.45,-1.55];
  const traces=Array.from({length:3},()=>new T.PlaneGeometry(1,1,12,bands.length-1));
  const lines=mergeGeometries(traces);
  traces.forEach(g=>g.dispose());
  const stroke=new T.Mesh(lines,new T.MeshBasicMaterial({
    vertexColors:true,side:T.DoubleSide,transparent:true,depthWrite:false,
  }));
  stroke.renderOrder=1;
  const strokeColor=new T.BufferAttribute(new Float32Array(lines.getAttribute('position').count*4),4);
  for(let i=0;i<strokeColor.count;i++){
    const row=Math.floor(i/13),which=Math.floor(row/bands.length)-1;
    const alpha=Math.abs(bands[row%bands.length]!)>1?0:1;
    if(which===0)strokeColor.setXYZW(i,1,2,1.8,alpha);
    else strokeColor.setXYZW(i,.03,which<0?.46:1,which<0?1:.58,alpha);
  }
  lines.setAttribute('color',strokeColor);
  stroke.frustumCulled=false;
  plume.add(stroke);
  // Centred pressure envelope. Radius uses a fixed, labelled visual scale.
  const column=new T.Mesh(new T.CylinderGeometry(1,1,length,32,meta.cells,true).rotateZ(pi/2),
    new T.MeshStandardMaterial({vertexColors:true,roughness:.32,side:T.DoubleSide}));
  column.position.x=length/2;
  body.add(column);
  const pos=column.geometry.getAttribute('position'), rest=pos.array.slice();
  const colors=new T.BufferAttribute(new Float32Array(pos.count*3),3);
  column.geometry.setAttribute('color',colors);
  const hot=new T.Color(0xff8430), cool=new T.Color(0x1696bb);
  const neutral=new T.Color(0x193040), c=new T.Color();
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
  const player=new T.Group();
  player.rotation.x=-pi/2;
  body.add(player);
  // The median plane looks across the tube. The head stays fixed as
  // the lips roll in or out over the near shoulder of the blowing hole.
  const head=new T.Group(),crown=plate(pi/2,0).y+.037*4.937**2;
  head.position.set(0,crown+3,18);
  head.rotation.y=pi/2;
  const breathe=freeBreath(body,head);
  // Sample the outer contour of the actual plate once. The padded
  // lip follows it around the sides of the elliptical opening.
  const shoulder=Float32Array.from({length:162},(_,i)=>{
    let lo=0,hi=pi/2;
    for(let j=0;j<14;j++){
      const a=.5*(lo+hi);
      if(plate(a,1).x>i/8)lo=a;else hi=a;
    }
    return plate(lo,1).z;
  });
  const floor=(x:number,lateral:number)=>{
    const z=head.position.z-x;
    const rim=4.937*Math.sqrt(Math.max(0,1-(lateral/5.9244)**2));
    const outside=shoulder[Math.floor(lateral*8)]??0;
    // The portion overhanging the opening is only supported at its
    // margin. Outside the plate the tissue can wrap under the edge.
    const extension=Math.max(0,Math.abs(z)-outside);
    return -3-.037*Math.max(z*z,rim*rim)-.09*Math.max(0,rim-z)-2.8*extension;
  };
  let paint:ReturnType<typeof drawButtons>|undefined;
  // Convert from tube coordinates to the horizontal plane of the
  // hand renderer. Rotate the actual cup contact about its own barrel.
  let travel:Float32Array|undefined;
  function contacts(state:Float32Array){
    const contact=(axis:number,at:ButtonContact['at']):ButtonContact=>{
      const j=axis*5;
      return {at,advance:state[j]!,stroke:state[j+1]!,force:state[j+2]!,
        tension:state[j+3]!,resistance:state[j+4]!};
    };
    const key=(axis:number,i:number)=>{
      const {x,h}=holes[i]!,{pivot,z}=cups[i]!;
      const r=bore(x)+h+.08+(i===5?2.89:2.65)-7.8;
      const a=pivot.rotation.x;
      return contact(axis,[x,z*(Math.cos(a)-1)-r*Math.sin(a),7.8+r*Math.cos(a)+z*Math.sin(a)]);
    };
    const button=(i:number)=>{
      const {axis,x,y,z,group}=buttons[i]!;
      return contact(axis,[x,-z,y+group.position.y]);
    };
    const across=(a:ButtonContact,b:ButtonContact,s:number)=>{
      for(let j=0;j<3;j++)a.at[j]=a.at[j]!+s*(b.at[j]!-a.at[j]!);
      return a;
    };
    const index=button(0),main=button(1),aux=button(2),little=button(3);
    const middle=across(key(6,10),button(5),travel?.[0]??0);
    const ring=across(key(7,11),button(6),travel?.[1]??0);
    const pos=travel?.[2]??0,stop=Math.min(3,Math.floor(pos));
    const foot=across(button(stop?6+stop:4),button(7+stop),pos-stop);
    const thumb=main!,roll=aux!;
    // The two contact points share one thumb. Bias the pad toward
    // the second lever as it rolls over, adding their reactions.
    const u=Math.min(.5,roll.stroke/.006);
    thumb.at[0]+=(roll.at[0]-thumb.at[0])*u;
    thumb.force+=roll.force;
    return [thumb,index!,key(2,5),key(3,6),little!,
      {at:[428,0,-bore(428)-wall],advance:0,stroke:0,force:0,tension:0,resistance:0} as ButtonContact,
      key(5,9),middle,ring,foot];
  }
  function update(f:Exposure,mode:number,section=false,air=true,hands?:Hands){
    cups.forEach(({pivot,z},i)=>{pivot.rotation.x=Math.sign(z)*.31*f.keys[i]!;});
    const region=hands?.region,thorax=region==='lungs';
    const cut=mode===3&&section,mouth=mode===2&&section||region==='mouth'||region==='lips';
    const slot=flight(f);
    breathe(region,hands?.state,{exit:head.position.z-slot.z,centre:slot.y-head.position.y,
      span:f.span*1000,incline,floor});
    // With the player hidden use the observable linkages only.
    travel=hands?.travel;
    const inferred=[1-f.keys[2]!,1-f.keys[3]!,0,Math.min(1-f.keys[6]!,f.keys[7]!),
      f.keys[12]!,f.keys[1]!,f.keys[0]!,1-f.keys[13]!,1-f.keys[14]!,
      1-Math.max(f.keys[14]!,f.keys[15]!),1-f.keys[15]!];
    buttons.forEach(({axis,group,sign},i)=>{
      group.visible=!cut;
      // A single digit may be above any of several touchpieces.
      // Follow that lever's linkage, never all the finger's keys.
      group.position.y=-sign*(hands&&i<4?1000*hands.state[axis*5+1]!:3*inferred[i]!);
    });
    player.visible=!!hands&&!region&&mode<2;
    if(player.visible&&hands){
      paint??=drawButtons(player,placement);
      paint(contacts(hands.state),hands.cut);
    }
    body.scale.y=cut?.003:.001;
    tube.visible=mode!==3&&!mouth&&!thorax;
    longitudinal.visible=pressure.slice.visible=cut;
    transverse.visible=mouth;
    action.visible=(mode!==3||cut)&&!mouth&&!thorax;
    for(const mesh of posts)mesh.visible=!cut;
    column.visible=mode===3&&!cut;
    if(cut)pressure.paint(f);
    flow.group.visible=cut||(mode<2&&air&&!region);
    if(flow.group.visible)flow.update(f,mode,cut);
    lips.visible=(mode===2||mouth)&&f.speed>0;
    veil.visible=lips.visible&&!mouth;
    crossJet.visible=lips.visible&&mouth;
    stroke.visible=crossJet.visible;
    if(lips.visible){
      const baseline=-f.offset*1000,reach=f.reach*1000;
      lips.position.set(mouth?-f.span*250:0,baseline,reach);
      lips.scale.set(f.span*(mouth?500:1000),f.height*1000,.12);
      const low=Math.min(...f.eta),high=Math.max(...f.eta);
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
            p.setXYZ(j,.025,baseline+dy*1000,(1-s)*reach);
            const above=T.MathUtils.smoothstep((dy-f.offset)/b,-.15,.15);
            ink.setXYZW(j,red,T.MathUtils.lerp(green,.8,above),1-.46*above,alpha);
          }
        }
        p.needsUpdate=ink.needsUpdate=true;
        const trail=lines.getAttribute('position'),centreHalf=.039;
        for(let i=0;i<trail.count;i++){
          const k=i%13,s=k/12,row=Math.floor(i/13),which=Math.floor(row/bands.length)-1;
          const a=which===0;
          const eta=f.jet?f.jet[k]!+which*.4*f.height:
            s*(which<0?low:which>0?high:(high+low)*.5);
          // The bounds meet at the slot. Trim their inner edges against
          // the centre stroke rather than drawing three faces on top.
          const centre=(f.jet?f.jet[k]!:(low+high)*s*.5)*1000;
          const half=a?centreHalf:.024;
          let y=eta*1000+bands[row%bands.length]!*half;
          if(!a)y=centre+which*Math.max(centreHalf*bands[0]!,which*(y-centre));
          trail.setXYZ(i,.042,baseline+y,(1-s)*reach);
        }
        trail.needsUpdate=true;
      }else for(let row=0;row<ribbon.length;row++){
        const {t,section}=ribbon[row]!;
        const x=1000*f.span*t,normal=section*.4*f.height;
        const envelope=f.jet?0:T.MathUtils.lerp(low,high,.5+section*.25);
        for(let k=0;k<13;k++){
          const j=row*13+k,s=k/12;
          const dy=f.jet?f.jet[k]!:s*envelope;
          sheetPos.setXYZ(j,x,baseline+(dy+normal)*1000,(1-s)*reach);
        }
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
    // Each ring samples one axial station, including the duplicate seam vertex.
    const stride=33;
    for(let k=0;k<pos.count;k+=stride){
      const j=Math.round((rest[3*k]!/length+.5)*meta.cells);
      const a=f.rms[j]!, rad=radius(j);
      if(f.jet)c.copy(neutral).lerp(f.wave[j]!<0?cool:hot,Math.min(1,Math.sqrt(Math.abs(f.wave[j]!)/420)));
      else c.copy(cool).lerp(hot,T.MathUtils.clamp(a/400,0,1));
      for(let i=k;i<k+stride;i++){
        pos.setY(i,rest[i*3+1]!*rad);
        pos.setZ(i,rest[i*3+2]!*rad);
        colors.setXYZ(i,c.r,c.g,c.b);
      }
    }
    pos.needsUpdate=colors.needsUpdate=true;
    // Analytic normals of the surface of revolution. Recover the unit
    // radial direction from the rest cylinder, including at its seam.
    const normal=column.geometry.getAttribute('normal');
    const spacing=length/meta.cells;
    for(let j=0;j<=meta.cells;j++){
      const k=j*stride;
      const a=Math.max(0,j-1),b=Math.min(meta.cells,j+1);
      const slope=(radius(b)-radius(a))/((b-a)*spacing);
      const scale=1/Math.hypot(1,slope);
      for(let i=k;i<k+stride;i++)normal.setXYZ(i,-scale*slope,scale*rest[3*i+1]!,scale*rest[3*i+2]!);
    }
    normal.needsUpdate=true;
  }
  return {body,update,cups,material,contacts,head:head.position,flight,edge:plume.position};
}
