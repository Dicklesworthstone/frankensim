import * as T from "three";
import { Vector3 as V } from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { bowModel, breath, bridgeMap, plate, varnishes } from "./luthier";
import { fairPlate, meshedPlate, outlineOf } from "./meshedPlate";
import { catalogue, unpack, type Body, type Take, type Frame, type XYZ } from "./doubleBassRecital";
import type { Posture } from "./celloAnatomy";
import { shift } from "./doubleBassPlayer";

const { PI, cos, sin, sqrt }=Math;
const { lerp, smoothstep }=T.MathUtils;
const yAxis=new V(0,1,0);
const at=([x,y,z]:XYZ)=>new V(x,z,-y);
const samples=<A>(n:number,f:(s:number,i:number)=>A)=>Array.from({length:n+1},(_,i)=>f(i/n,i));
type Part={name:string; thickness:number; gauge?:number[]; vertices:V[]; normals:V[]; faces:number[]};

async function carved(){
  const parts:Part[]=[];
  const table=new TextDecoder().decode(await unpack(catalogue.shell));
  for(const line of table.split("\n")){
    const [kind,name,b,c,d,e,f]=line.split("\t");
    if(kind==="component")parts.push({name:name!,thickness:+c!,vertices:[],normals:[],faces:[]});
    const p=parts.at(-1)!;
    if(kind==="node"){
      p.vertices.push(new V(+name!,+c!,-b!));
      p.normals.push(new V(+d!,+f!,-e!).normalize());
    }
    if(kind==="tri")p.faces.push(+name!,+b!,+c!);
    if(kind==="meta"&&name==="nodal_thickness_mm_bridge"){
      const bridge=parts.find(p=>p.name==="bridge")!;
      bridge.gauge=b!.split(" ").map(x=>+x*.001);
      if(bridge.gauge.length!==bridge.vertices.length||bridge.gauge.some(x=>!(x>0)))
        throw Error("Incomplete bridge taper");
    }
  }
  return parts;
}

function place(parent:T.Group,g:T.BufferGeometry,m:T.Material,point?:V){
  const piece=new T.Mesh(g,m);
  piece.castShadow=piece.receiveShadow=true;
  if(point)piece.position.copy(point);
  parent.add(piece);
  return piece;
}
function group(parent:T.Group,name:string){
  const g=new T.Group();
  g.name=name;
  parent.add(g);
  return g;
}

function line(m:T.Mesh,a:V,b:V,r:number){
  m.position.lerpVectors(a,b,.5);
  m.scale.set(r,a.distanceTo(b),r);
  m.quaternion.setFromUnitVectors(yAxis,new V().subVectors(b,a).normalize());
}
function rod(g:T.Group,m:T.Material,a:V,b:V,r:number,t=r,sides=20){
  const piece=place(g,new T.CylinderGeometry(t/r,1,1,sides),m);
  line(piece,a,b,r);
  return piece;
}
function bead(g:T.Group,m:T.Material,c:V,x:number,y=x,z=y){
  const piece=place(g,new T.SphereGeometry(1,28,18),m,c);
  piece.scale.set(x,y,z);
  return piece;
}
function cord(g:T.Group,m:T.Material,p:V[],r:number,closed=false){
  const curve=new T.CatmullRomCurve3(p,closed);
  return place(g,new T.TubeGeometry(curve,Math.max(12,p.length*2),r,10,closed),m);
}

/** Sweep complete sections in station order. Duplicate the seam only
 * where the texture wraps. Average normals on the two sides of it. */
function sweep(g:T.Group,m:T.Material,rings:V[][],close=true) {
  const xyz:number[]=[],faces:number[]=[],uv:number[]=[];
  const width=rings[0]!.length+(close?1:0);
  for(const [j,row] of rings.entries()){
    for(let k=0;k<width;k++){
      row[k%row.length]!.toArray(xyz,xyz.length);
      uv.push(k/(width-1),j/(rings.length-1));
      const i=j*width+k;
      if(j&&k)faces.push(i-width-1,i-width,i,i,i-1,i-width-1);
    }
  }
  const mesh=new T.BufferGeometry();
  mesh.setAttribute("position",new T.Float32BufferAttribute(xyz,3));
  mesh.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  mesh.setIndex(faces);
  mesh.computeVertexNormals();
  if(close){
    const ns=mesh.getAttribute("normal");
    for(let i=0;i<ns.count;i+=width){
      const n=new V().fromBufferAttribute(ns,i).add(new V().fromBufferAttribute(ns,i+width-1)).normalize();
      for(const id of [i,i+width-1])ns.setXYZ(id,n.x,n.y,n.z);
    }
  }
  m.side=T.DoubleSide;
  return place(g,mesh,m);
}

function batch(g:T.Group){
  const sets=new Map<string,T.Mesh[]>();
  for(const p of g.children){
    if(!(p instanceof T.Mesh)||p.children.length)continue;
    const key=[p.material.id,!!p.geometry.index,Object.keys(p.geometry.attributes).sort()].join();
    const list=sets.get(key)??[];
    list.push(p);
    sets.set(key,list);
  }
  for(const set of sets.values())if(set.length>1){
    const geom=mergeGeometries(set.map(p=>{p.updateMatrix();return p.geometry.applyMatrix4(p.matrix);}));
    place(g,geom,set[0]!.material as T.Material);
    for(const p of set)p.geometry.dispose();
    g.remove(...set);
  }
}

function boxwood(parent:T.Group,body:Body,wood:T.Material,brass:T.Material,dark:T.Material,steel:T.Material) {
  const g=group(parent,"Geared head");
  const centres=body.head.map(at);
  const start=centres[0]!;
  function box(a:V,b:V,w:number,depth:number,m:T.Material){
    const q=place(g,new T.BoxGeometry(w,a.distanceTo(b),depth),m,a.clone().lerp(b,.5));
    q.quaternion.setFromUnitVectors(yAxis,b.clone().sub(a).normalize());
  }
  for(const s of [-1,1]){
    const j=centres[5]!;
    const point=(u:number,delta:number)=>start.clone().lerp(j,u).add(new V(s*(.0275-.0075*u+delta),0,.006));
    box(point(0,0),point(1,0),.010,.049,wood);
    box(point(.032,.0062),point(.97,.0062),.003,.029,brass);
    for(const d of [-.012,.012]){
      cord(g,brass,[point(.045,.008),point(.955,.008)].map(p=>p.add(new V(0,-.38*d,d))),.0012);
    }
    for(const t of [.08,.31,.54,.77,.918])bead(g,dark,point(t,.008),.0009,.002,.002);
  }
  const back=(k:number)=>centres[k]!.clone().add(new V(0,0,-.012));
  box(back(0),back(5),.039,.011,wood);
  for(const [i,p] of centres.slice(1,5).entries()){
    const side=i%2?1:-1,dx=.035-.0035*i;
    const pin=(x:number,y=0,z=0)=>p.clone().add(new V(side*(dx+x),y,z));
    rod(g,brass,pin(-2*dx),pin(.009),.0056);
    rod(g,brass,pin(.001),pin(.006),.0125,.0125,40);
    rod(g,dark,pin(.00605),pin(.00675),.0088);
    rod(g,brass,pin(.0068),pin(.008),.006);
    bead(g,steel,pin(.008),.002,.0034,.0034);
    for(let j=0;j<24;j++){
      const a=j*PI/12;
      bead(g,brass,pin(.0038,.0125*sin(a),.0125*cos(a)),.002,.00128,.00128);
    }
    // Tangential worm, bearing sleeves and the scalloped thumb key.
    rod(g,steel,pin(.004,-.015,-.016),pin(.032,-.015,-.016),.0027);
    for(const x of [.006,.018])rod(g,brass,pin(x,-.015,-.016),pin(x+.004,-.015,-.016),.005);
    const twist=samples(64,t=>pin(.008+.011*t,-.015+.0033*cos(t*PI*10),-.016+.0033*sin(t*PI*10)));
    cord(g,brass,twist,.00094);
    const key=bead(g,brass,pin(.038,-.015,-.016),.010,.018,.0038);
    key.rotation.x=side*.36;
    const rim=bead(g,dark,pin(.038,-.015,-.016),.009,.015,.0039);
    rim.rotation.copy(key.rotation);
  }
  // Fluted volute, with a raised ridge continuing into the pegbox.
  const heart=centres[6]!;
  const scroll=samples(148,u=>{
    const t=-.6+u*3.68*PI;
    const r=.054*(1-u)**1.24+.003;
    const a=heart.y+r*sin(t),b=heart.z+r*cos(t);
    const h=.027-.012*u, w=.012-.009*u;
    return samples(24,f=>{
      const z=(2*f-1), fillet=(.72+.28*z**6)*w;
      return new V(h*z,a+fillet*sin(t),b+fillet*cos(t));
    });
  });
  box(centres[5]!,heart,.048,.046,wood);
  bead(g,wood,heart,.028,.043,.043);
  sweep(g,wood,scroll,false);
  for(const side of [-1,1]){
    const rail=scroll.map((row,k)=>{
      const p=row[12]!.clone();
      p.x=side*(.026+.009*k/(scroll.length-1));
      return p;
    });
    cord(g,wood,rail,.0058);
    cord(g,dark,rail.map(p=>p.clone().add(new V(side*.0056,0,0))),.00066);
    const eye=heart.clone();eye.x=side*.035;
    bead(g,wood,eye,.008,.012,.012);
  }
  batch(g);
}

function neck(g:T.Group,body:Body,ebony:T.Material,maple:T.Material){
  const {radius}=body;
  const arc=(x:number)=>radius-sqrt(radius**2-x*x);
  const boards=body.sections.map(([y,w,face,flat,crown])=>[
    ...crown.map((h,k)=>new V(w*(k/(crown.length-1)-.5),y,-face-h)),
    new V(w*.495,y,-flat+.0008),new V(w*.48,y,-flat),
    new V(-w*.48,y,-flat),new V(-w*.495,y,-flat+.0008)
  ]);
  sweep(g,ebony,boards);
  for(const end of [boards[0]!,boards.at(-1)!]){
    const shape=new T.Shape(end.map(p=>new T.Vector2(p.x,-p.z)));
    const q=place(g,new T.ShapeGeometry(shape),ebony);
    q.rotation.x=-PI/2;q.position.y=end[0]!.y;
  }
  const nut=at(body.nut[1]!);
  const grip=body.sections.filter(([y])=>y>=body.heel-.024).map(([y,w,,flat])=>{
    const deep=.04+.010*(nut.y-y)/(nut.y-body.heel)+.052*smoothstep(body.heel+.066-y,0,.073);
    return samples(40,t=>new V(-.455*w*cos(PI*t),y,-flat+.0001-deep*sin(PI*t)));
  });
  sweep(g,maple,grip);
  const foot=grip[0]!;
  bead(g,maple,foot[20]!.clone().add(new V(0,-.007,.025)),.033,.041,.061);
  const flat=body.sections.at(-1)![3];
  sweep(g,ebony,samples(14,s=>[
    ...samples(32,t=>{
      const x=.047*(t-.5);
      return new V(x,nut.y+.012*s,nut.z+arc(nut.x)-arc(x)-.004*s*s-.00031);
    }),
    new V(.023,nut.y+.012*s,-flat-.001),new V(-.023,nut.y+.012*s,-flat-.001)
  ]));
}

function inside(parent:T.Group,parts:Part[],body:Body,maple:T.Material){
  const g=group(parent,"Liners, four corners and blocks");
  const ribs=parts.find(p=>p.name==="rib")!;
  for(const edge of [0,6]){
    const band:V[][]=[];
    for(let i=edge;i<ribs.vertices.length;i+=7){
      const p=ribs.vertices[i]!,n=ribs.normals[i]!,s=edge===0?-1:1;
      const away=ribs.vertices[i+s*-1]!.clone().sub(p).normalize();
      band.push([[.001,0],[.006,.001],[.006,.023],[.004,.025],[.001,.025]].map(([r,h])=>
        p.clone().addScaledVector(n,-r!).addScaledVector(away,h!)));
    }
    sweep(g,maple,[...band,band[0]!]);
  }
  for(const [y,width,h] of body.blocks){
    // Trim the ends of each block to the measured rib rather than
    // letting the square blank show through the purfling.
    const block=new T.BoxGeometry(width,h,.182,18,1,1);
    const pos=block.getAttribute("position");
    for(let i=0;i<pos.count;i++){
      const x=pos.getX(i);
      const p=ribs.vertices.reduce((a,b)=>{
        const d=(v:V)=>Math.hypot(v.x-x,v.y-y-Math.sign(y)*h/2);
        return d(b)<d(a)?b:a;
      });
      const dy=Math.sign(y)*(p.y-y)-.005;
      if(dy>0&&pos.getY(i)*Math.sign(y)>dy)pos.setY(i,dy*Math.sign(y));
    }
    block.computeVertexNormals();
    place(g,block,maple,new V(0,y,-.098));
  }
  for(const points of body.corners){
    const outline=new T.Shape(points.map(([x,y])=>new T.Vector2(x,y)));
    const corner=new T.ExtrudeGeometry(outline,{depth:.18,bevelEnabled:false});
    place(g,corner,maple,new V(0,0,-.187));
  }
  const bar=parts.find(p=>p.name==="bass-bar")!;
  const work=bar.vertices.map(p=>new V(-p.z,p.x,p.y));
  const bracing=meshedPlate(work,bar.faces,()=>bar.thickness,{round:.0014});
  bracing.applyMatrix4(new T.Matrix4().set(0,1,0,0, 0,0,1,0, -1,0,0,0, 0,0,0,1));
  place(g,bracing,maple);
  const post=parts.find(p=>p.name==="soundpost")!;
  const end=(s:number)=>{
    const z=Math.max(...post.vertices.map(p=>p.z*s));
    const ring=post.vertices.filter(p=>z-p.z*s<.0011);
    return ring.reduce((sum,p)=>sum.add(p),new V()).divideScalar(ring.length);
  };
  rod(g,maple,end(-1),end(1),.009,.009,32);
  batch(g);
}

// An enamel cartouche seated on the tailpiece. Purely decorative.
function cartouche(g:T.Group,point:V,angle:number,brass:T.Material){
  const inset=group(g,"FrankenSim · maker’s mark");
  inset.position.copy(point);
  inset.rotation.x=angle;
  const c=document.createElement("canvas");
  c.width=768;c.height=246;
  const pen=c.getContext("2d")!;
  pen.fillStyle="#082525";pen.fillRect(0,0,c.width,c.height);
  pen.strokeStyle=pen.fillStyle="#ffdd93";
  pen.lineWidth=5;
  pen.beginPath();pen.ellipse(384,123,366,111,0,0,2*PI);pen.stroke();
  pen.font="bold italic 105px Georgia,serif";
  pen.textAlign="center";pen.fillText("FrankenSim",384,156);
  const map=new T.CanvasTexture(c);
  map.colorSpace=T.SRGBColorSpace;
  map.anisotropy=8;
  const enamel=new T.MeshPhysicalMaterial({map,clearcoat:.83,roughness:.36});
  const edge=rod(inset,brass,new V(0,0,-.003),new V(0,0,.0006),.022,.022,64);
  edge.scale.z=.0075;
  const face=place(inset,new T.CircleGeometry(1,64),enamel,new V(0,0,.00061));
  face.scale.set(.0211,.0068,1);
  const jewel=new T.MeshPhysicalMaterial({color:0x097f71,roughness:.1,metalness:.32,clearcoat:1});
  for(const s of [-1,1])bead(inset,jewel,new V(.019*s,0,.00072),.00155,.00155,.00112);
}

function tail(parent:T.Group,body:Body,ebony:T.Material,brass:T.Material,steel:T.Material){
  const g=group(parent,"Ebony tailpiece, collar and pin");
  const [deep,foot]=body.pin;
  const socket=new V(0,-.825,-deep),end=new V(0,foot,-deep);
  rod(g,steel,socket,end,.0046);
  rod(g,ebony,socket,new V(0,-.861,-deep),.018,.014);
  rod(g,brass,new V(0,-.852,-deep),new V(0,-.858,-deep),.015);
  rod(g,steel,end,new V(0,foot+.016,-deep),.002,.006);
  const screw=new V(.024,-.85,-deep);
  rod(g,steel,screw,new V(.007,-.85,-deep),.003);
  bead(g,ebony,screw,.0045,.009,.006);
  const z=.135,cap=body.bridge.map(at).map((p,i)=>{
    const x=(i-1.5)*.0168,front=z-.0024*(i-1.5)**2;
    const h=sqrt(body.after**2-(x-p.x)**2-(front-p.z)**2);
    return new V(x,p.y-h,front);
  });
  const crown=cap[2]!;
  const drop=.105;
  const length=sqrt(body.tailpiece**2-drop**2);
  const section=(t:number)=>new V(0,crown.y-length*t,z-drop*t-.011);
  const width=(t:number)=>.016+.023*(1-smoothstep(t,.01,.78))+.004*smoothstep(t,.91,1);
  const top=samples(56,t=>samples(44,u=>{
    const a=2*PI*u,w=width(t);
    const p=section(t);
    return new V(w*sin(a),p.y,p.z+.008*cos(a)-.005*sin(a)**2);
  }).slice(0,-1));
  sweep(g,ebony,top);
  for(const t of [0,1])bead(g,ebony,section(t),width(t),.004,.009);
  const crest=samples(32,t=>{
    const x=.036*(2*t-1);
    return new V(x,crown.y,z-.0017-.0024*(x/.0168)**2);
  });
  cord(g,ebony,crest,.0022);
  cord(g,brass,crest.map(p=>p.clone().add(new V(0,-.006,0))),.0006);
  cartouche(g,section(.236).add(new V(0,0,.0083)),Math.atan2(drop,length),brass);
  for(const p of cap){
    const q=p.clone().add(new V(0,-.022,-.009));
    rod(g,steel,p,q,.00115);
    bead(g,brass,q,.0037,.0045,.0028);
  }
  for(const s of [-1,1]){
    const x=s*.009;
    cord(g,ebony,[section(1).add(new V(x,0,0)),new V(x,-.84,.008),
      new V(x,-.849,-.066),new V(.016*s,-.842,-deep),new V(0,-.842,-deep-.017)],.0028);
  }
  batch(g);
  return {cap,group:g};
}

function ribMesh(p:Part){
  // The corner blocks end at the mean wall. Give the ribs their real
  // thickness on both sides, so the joint stays buried as the wall tapers.
  const count=p.vertices.length,points:V[]=[],normals:V[]=[];
  for(const side of [1,-1])p.vertices.forEach((q,i)=>{
    const n=p.normals[i]!.clone().multiplyScalar(side);
    points.push(q.clone().addScaledVector(n,p.thickness/2));
    normals.push(n);
  });
  const faces=p.faces.slice();
  for(const ring of outlineOf(p.faces)){
    const start=points.length;
    ring.forEach((v,i)=>{
      const a=start+2*i,b=start+2*((i+1)%ring.length);
      const across=points[ring[(i+1)%ring.length]!]!.clone().sub(points[v]!);
      const n=across.cross(normals[v]!).normalize();
      points.push(points[v]!,points[count+v]!);
      normals.push(n,n);
      faces.push(b,a,a+1,a+1,b+1,b);
    });
  }
  const g=new T.BufferGeometry().setFromPoints(points);
  g.setIndex(faces);
  g.setAttribute("normal",new T.Float32BufferAttribute(normals.flatMap(n=>n.toArray()),3));
  g.setAttribute("uv",new T.Float32BufferAttribute(points.flatMap(q=>[.6+1.45*q.z,.6+.68*q.y+.18*q.x]),2));
  const lining=new T.BufferGeometry();
  for(const key of ["position","normal","uv"])lining.setAttribute(key,g.getAttribute(key));
  lining.setIndex(p.faces.map(i=>count+i).reverse());
  return {wall:g,lining};
}

export async function instrument(parent:T.Group,body:Take){
  const [parts,[spruce,maple]]=await Promise.all([carved(),varnishes()]);
  const light=new T.MeshStandardMaterial({map:bridgeMap(),roughness:.59,side:T.DoubleSide});
  const ebony=new T.MeshPhysicalMaterial({color:0x211916,roughness:.34,clearcoat:.19,clearcoatRoughness:.22});
  const brass=new T.MeshPhysicalMaterial({color:0xefad55,roughness:.28,metalness:.91});
  const steel=new T.MeshPhysicalMaterial({color:0xc4c4bc,roughness:.28,metalness:.84});
  const windings=new T.MeshStandardMaterial({color:0xdbd5c8,roughness:.31,metalness:.76});
  const instrument=group(parent,"1130 mm violin-form double bass");
  const fittings=group(instrument,"Playing surface and fittings");
  const skins=group(instrument,"Arched plates");
  const face=group(skins,"Table"),back=group(skins,"Back");
  // The luthier templates measure wood grain and fluting in cello metres.
  // Change units for that operation only. Solver nodes stay coincident.
  const k=.6312;
  skins.scale.setScalar(1/k);
  const scaled=parts.map(p=>({...p,vertices:p.vertices.map(q=>q.clone().multiplyScalar(k))}));
  const table=plate(face,scaled,true,spruce);
  await breath();
  const rear=plate(back,scaled,false,maple);
  // Inside the box only the light through the two apertures reaches
  // the inner wood. Reveal the unvarnished surface on removing the top.
  const inner=light.clone();
  inner.color.setHex(0x110c07);
  inner.side=T.BackSide;
  const insideBack=place(back,rear.piece.geometry,inner);
  rear.piece.material=rear.piece.material.clone();
  rear.piece.material.side=T.FrontSide;
  const rib=parts.find(p=>p.name==="rib")!;
  maple.side=T.DoubleSide;
  const sides=group(instrument,"Ribs");
  const {wall,lining}=ribMesh(rib);
  place(sides,wall,maple);
  const unfinished=inner.clone();
  unfinished.side=T.DoubleSide;
  place(sides,lining,unfinished);
  inside(instrument,parts,body,unfinished);
  const bridge=parts.find(p=>p.name==="bridge")!;
  const slots=body.bridge.map(at),nut=body.nut.map(at);
  const fixed=new Set<number>();
  bridge.vertices.forEach((q,i)=>{
    if(q.z<.043||slots.some(s=>s.distanceToSquared(q)<1e-9))fixed.add(i);
  });
  const cut=fairPlate(bridge.vertices,bridge.faces,{within:.00019,spacing:.0007,held:fixed});
  const gauge=bridge.gauge;
  if(!gauge)throw Error("Missing carved bridge");
  const width=cut.between.map(([a,b,s])=>lerp(gauge[a]!,gauge[b]!,s));
  const carving=place(fittings,meshedPlate(cut.points,cut.faces,k=>width[k]!,{
    round:.00047,texture:(x,depth,z)=>[.5+4*(x+.44*depth),4.7*(z+.4*depth)]
  }),light);
  await breath();
  const support=group(fittings,"Neck and fingerboard");
  neck(support,body,ebony,maple);
  boxwood(support,body,maple,brass,ebony,steel);
  const {cap,group:tailpiece}=tail(fittings,body,ebony,brass,steel);
  const pins=[1,3,4,2].map(i=>at(body.head[i]!));
  const strings=group(fittings,"Four wires and speaking lengths");
  const silk=[0x853627,0xad6f36,0x363f68,0x497166].map(color=>new T.MeshStandardMaterial({color,roughness:.59}));
  const wires=slots.map((q,i)=>{
    const p=nut[i]!,r=body.radii[i]!;
    const seat=pins[i]!.clone();seat.x=.008*(i-1.5);seat.z+=.006;
    const loop=samples(60,t=>new V(seat.x+.006*(t-.5),seat.y+.006*sin(8*PI*t),seat.z+.006*(cos(8*PI*t)-1)));
    cord(strings,silk[i]!,loop,r*1.28);
    const segments=Array.from({length:3},()=>rod(strings,windings,p,q,r));
    const top=rod(strings,windings,p,seat,r);
    const bottom=rod(strings,windings,q,cap[i]!,r);
    const sleeve=rod(strings,silk[i]!,cap[i]!,cap[i]!.clone().lerp(q,.23),r*1.24);
    return {segments,top,bottom,sleeve};
  });
  const original=new Map<T.Mesh,T.Material>();
  const gold=new T.MeshPhysicalMaterial({metalness:.96,color:0xffc759,roughness:.27,clearcoat:.17});
  const goldSheet=gold.clone();
  goldSheet.side=T.DoubleSide;
  const highlight=new T.MeshPhysicalMaterial({metalness:.97,color:0xffdd91,roughness:.21});
  instrument.traverse(o=>{if(o instanceof T.Mesh&&o!==insideBack&&o.material!==unfinished&&o.material.map?.isCanvasTexture!==true)original.set(o,o.material);});
  const bow=group(parent,"French bow"),stick=group(bow,"530 mm ribbon");
  bowModel(stick,body.ribbon,ebony,steel);
  stick.scale.x=-body.hair/.65;
  let state=body;
  let cutAway=false;
  function cavity(){
    // Keep the inside in shade through the f-holes. Only light the
    // exposed linings and blocks when the table and ribs come off.
    const tint=cutAway?(state.gold?0xffc759:0xf0cf9b):0x110c07;
    for(const surface of [inner,unfinished]){
      surface.color.setHex(tint);
      surface.metalness=state.gold?.96:0;
      surface.roughness=state.gold&&cutAway?.27:.72;
    }
  }
  function finish(next:Take){
    state=next;
    cavity();
    for(const [piece,surface] of original){
      const alloy=surface===steel||surface===windings?highlight:surface.side===T.DoubleSide?goldSheet:gold;
      piece.material=next.gold?alloy:surface;
    }
    wires.forEach(({top,bottom,sleeve},i)=>{
      const r=state.radii[i]!;
      top.scale.x=top.scale.z=bottom.scale.x=bottom.scale.z=r;
      sleeve.scale.x=sleeve.scale.z=r*1.24;
    });
  }
  function perform(frame:Frame,pose:Posture,pixel:number){
    bow.position.copy(pose.frog).addScaledVector(pose.out,-.00054);
    bow.rotation.y=Math.atan2(-pose.stick.z,pose.stick.x);
    for(let i=0;i<4;i++){
      const {segments}=wires[i]!,h=i*16,p=nut[i]!,q=slots[i]!;
      const reach=1-frame.meter[h+11]!;
      const radius=state.radii[i]!,width=Math.max(radius,.36*pixel);
      const stopped=p.clone().lerp(q,reach);
      // A resting finger damps the wire before it reaches the board.
      // The same flexor that deflects it supplies the loaded fraction.
      let seating=0;
      for(let j=8;j<48;j+=10)if(frame.pose[j]!&(1<<i))seating=frame.pose[j+5]!;
      stopped.addScaledVector(pose.up,-reach*state.board*state.slope*seating);
      const bearing=p.clone().lerp(q,1-frame.meter[h+12]!/state.wires[i]!.length);
      // Pluck pose supplies pad travel relative to the unloaded wire.
      const j=132+6*i;
      if(frame.pose[j+2]||frame.pose[j+3]){
        // The wire follows its two integrated displacements. The
        // adjacent pair in the record is the centre of the soft pad.
        shift(bearing,state,i,frame.pose[j+2]!,frame.pose[j+3]!);
      }
      const points=[p,stopped,bearing,q];
      segments.forEach((part,k)=>{
        part.visible=k>0||reach>.0001;
        if(part.visible)line(part,points[k]!,points[k+1]!,width);
      });
    }
  }
  function openBody(open:boolean){
    face.visible=fittings.visible=bow.visible=!open;
    sides.visible=!open;
    cutAway=open;
    cavity();
  }
  function revealBridge(on:boolean){
    tailpiece.visible=!on;
    for(const {bottom,sleeve} of wires)bottom.visible=sleeve.visible=!on;
  }
  finish(body);
  return {perform,finish,openBody,revealBridge,instrument,face,back,insideBack,sides,table,rear,carving,bridge,cut,parts,slots,nut,strings,bow};
}

export type Model=Awaited<ReturnType<typeof instrument>>;
