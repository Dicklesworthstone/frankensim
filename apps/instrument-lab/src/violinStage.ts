import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {plate, varnish, bowModel, recitalStage} from "./luthier";
import {flex} from "./violinBridge";
import {galleryLight} from "./violinLight";
import {rose,wavefront} from "./violinRadiation";
import {type Meta, type Field, names, palette, pairAngle, volumeFlow} from "./violinReplay";
import table from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/shell-assembly-h6.tsv?raw";
import neck from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/neck-sections.tsv?raw";
import fingerboard from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/fingerboard-sections.tsv?raw";
import seams from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/linings-sections.tsv?raw";
import tailblock from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/tail-block-sections.tsv?raw";

export type Display={arrows:boolean;wire:boolean;axes:boolean;isolate:boolean;gain:number;string:number;sample:number;frame:number;coordinates?:Float32Array};
type Part={name:string;vertices:T.Vector3[];normals:T.Vector3[];faces:number[];thickness:number};
const V=T.Vector3;
const vec=(p:number[])=>new V(p[0],p[2],-p[1]!);

function scan(){
  const parts:Part[]=[];
  for(const line of table.split("\n")){
    const r=line.split("\t");
    if(r[0]==="component") parts.push({name:r[1]!,vertices:[],normals:[],faces:[],thickness:Number(r[3])});
    const p=parts.at(-1)!;
    if(r[0]==="node"){
      p.vertices.push(vec(r.slice(1,4).map(Number)));
      p.normals.push(vec(r.slice(4,7).map(Number)).normalize());
    }
    if(r[0]==="tri") p.faces.push(...r.slice(1,4).map(Number));
  }
  return parts;
}

function object(parent:T.Object3D,geo:T.BufferGeometry,material:T.Material){
  const mesh=new T.Mesh(geo,material);
  mesh.castShadow=mesh.receiveShadow=true;
  parent.add(mesh);
  return mesh;
}
function rod(parent:T.Object3D,a:T.Vector3,b:T.Vector3,r:number,m:T.Material,r2=r){
  const piece=object(parent,new T.CylinderGeometry(r2,r,a.distanceTo(b),20),m);
  piece.position.copy(a).lerp(b,.5);
  piece.quaternion.setFromUnitVectors(new V(0,1,0),b.clone().sub(a).normalize());
  return piece;
}
function solid(p:Part){
  const v=p.vertices.map(a=>a.clone()), ix=p.faces.slice();
  if(p.name==="bridge" || p.name==="bass-bar"){
    const n=v.length, borders=new Map<string,[number,number]>();
    p.vertices.forEach((point,i)=>{
      const normal=p.name==="bridge"?new V(0,1,0):p.normals[i]!;
      v[i]!.addScaledVector(normal,p.thickness/2);
      v.push(point.clone().addScaledVector(normal,-p.thickness/2));
    });
    for(let j=0;j<p.faces.length;j+=3){
      const tri=p.faces.slice(j,j+3);
      ix.push(...tri.map(i=>i+n).reverse());
      tri.forEach((a,k)=>{
        const b=tri[(k+1)%3]!, id=[Math.min(a,b),Math.max(a,b)].join("/");
        if(!borders.delete(id)) borders.set(id,[a,b]);
      });
    }
    for(const [a,b] of borders.values())ix.push(a,b,b+n,a,b+n,a+n);
  }
  const g=new T.BufferGeometry().setFromPoints(v);
  g.setIndex(ix);
  g.setAttribute("uv",new T.Float32BufferAttribute(v.flatMap(a=>[.5+a.z*5+a.x*3,.62+a.y*2]),2));
  g.computeVertexNormals();
  return g;
}

// Loft the measured section bounds. Cross-section profiles, peg hardware
// and tailpiece contours are illustrative where the shell ends.
function loft(rows:number[][],board=false){
  const pts:T.Vector3[]=[],ix:number[]=[],uv:number[]=[];
  const steps=40;
  rows.forEach((r,j)=>{
    const [y,x,w,low,high]=r as [number,number,number,number,number];
    for(let i=0;i<steps;i++){
      const u=2*Math.PI*i/steps, a=Math.cos(u), b=Math.sin(u);
      const z=board ? high-(high-low)*(.65*a*a+.35*(1-Math.sign(b)*Math.sqrt(Math.abs(b)))/2)
        : low+(high-low)*(.5+b/2);
      pts.push(new V(x+w*a,y,z).multiplyScalar(.001));
      uv.push(.5+(x+w*a)/260,.12+y/450);
      if(j){
        const k=j*steps+i, next=j*steps+(i+1)%steps;
        ix.push(k-steps,k,next,next,next-steps,k-steps);
      }
    }
  });
  for(const k of [0,pts.length-steps])for(let i=1;i<steps-1;i++)ix.push(k,k+i,k+i+1);
  const g=new T.BufferGeometry().setFromPoints(pts);
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.setIndex(ix);g.computeVertexNormals();return g;
}
function sections(data:string){
  return data.trim().split("\n").slice(2).map(line=>{
    const r=line.split("\t").map(Number);
    return [r[0]!, (r[4]!+r[5]!)/2,(r[5]!-r[4]!)/2,-r[7]!,-r[6]!];
  });
}

// Loft both reinforcing strips through the measured radial sections.
// Keep gaps where the segmentation runs into an end block.
function interior(parent:T.Group,m:T.Material){
  const rows=seams.trim().split("\n").slice(2).map(line=>line.split("\t").map(Number));
  for(const col of [3,9]){
    const xyz:T.Vector3[]=[],faces:number[]=[];
    let open=false;
    for(const r of [...rows,rows[0]!]){
      if(!r[col]){open=false;continue}
      const angle=r[0]!*Math.PI/180;
      const k=xyz.length;
      for(const [u,v] of [[1,3],[2,3],[2,4],[1,4]] as const){
        xyz.push(new V(r[1]!+r[col+u]!*Math.cos(angle),r[2]!+r[col+u]!*Math.sin(angle),
          -r[col+v]!).multiplyScalar(.001));
      }
      if(open)for(let j=0;j<4;j++){
        const a=k+j,b=k+(j+1)%4;
        faces.push(a-4,b-4,b,b,a,a-4);
      }
      open=true;
    }
    const g=new T.BufferGeometry().setFromPoints(xyz);
    g.setIndex(faces);g.computeVertexNormals();object(parent,g,m);
  }
  object(parent,loft(sections(tailblock)),m);
  const block=object(parent,new T.BoxGeometry(.034,.014,.033),m);
  block.position.set(0,.081,-.007);
}

// Rigid groups only. Preserve the material, UVs, normal transforms and
// full triangle count. The four moving wires and gauge-dependent tails
// must remain separate. Never merge the measurement meshes.
function batch(group:T.Group,movable:T.Mesh[]=[]){
  const groups=new Map<string,T.Mesh[]>();
  for(const obj of group.children){
    if(!(obj instanceof T.Mesh)||obj.children.length||movable.includes(obj)||
       Array.isArray(obj.material)||obj.material.transparent)continue;
    const geo=obj.geometry;
    const id=[obj.material.uuid,obj.castShadow,obj.receiveShadow,!!geo.index,
      ...Object.keys(geo.attributes).sort()].join("/");
    const items=groups.get(id)??[];
    items.push(obj);groups.set(id,items);
  }
  for(const meshes of groups.values()){
    if(meshes.length<2)continue;
    const geometry=mergeGeometries(meshes.map(obj=>{
      obj.updateMatrix();return obj.geometry.clone().applyMatrix4(obj.matrix);
    }));
    if(!geometry)continue;
    const first=meshes[0]!;
    const single=object(group,geometry,first.material as T.Material);
    single.castShadow=first.castShadow;
    single.receiveShadow=first.receiveShadow;
    group.remove(...meshes);
  }
}

function violin(m:Meta){
  const group=new T.Group(),front=new T.Group(),back=new T.Group(), fittings=new T.Group();
  const structure=new T.Group();group.add(structure);
  const map=new T.Group(), stick=new T.Group(), wires=new T.Group();
  group.add(front,back,fittings,map,wires,stick);
  const parts=scan(),spruce=varnish(),maple=varnish(true);
  spruce.color.setHex(0xecdbcb);spruce.clearcoatRoughness=.46;
  // Use the luthier's bevels at violin scale. The input and output
  // midsurface coordinates coincide after this uniform unit conversion.
  const enlarged=parts.map(p=>({...p,vertices:p.vertices.map(v=>v.clone().multiplyScalar(2))}));
  front.scale.setScalar(.5);back.scale.setScalar(.5);
  plate(front,enlarged,true,spruce);
  const inside=plate(back,enlarged,false,maple);
  const lining=new T.MeshStandardMaterial({color:0x110906,roughness:.88,side:T.DoubleSide});
  const wall=object(back,inside.piece.geometry,lining);
  wall.position.z=.003;
  const ebony=new T.MeshPhysicalMaterial({color:0x100e0e,roughness:.45,clearcoat:.16,side:T.DoubleSide});
  const silver=new T.MeshStandardMaterial({color:0xd4c5ad,metalness:.52,roughness:.28});
  const gold=new T.MeshStandardMaterial({color:0xf7b658,metalness:.45,roughness:.33});
  const pale=new T.MeshStandardMaterial({color:0xf1cb8b,roughness:.49,side:T.DoubleSide});
  const inner=new T.Group();group.add(inner);
  interior(inner,new T.MeshStandardMaterial({color:0xd5a76b,roughness:.78,side:T.DoubleSide}));
  const wooden=parts.find(p=>p.name==="bridge")!;
  const flexure=flex(wooden.vertices,wooden.faces);
  const radiation=rose(m);
  radiation.group.position.set(0,-.106,.021);
  const waves=wavefront();
  group.add(radiation.group,waves.mesh);
  group.add(flexure.mesh);
  const panels:T.Vector3[]=[],indices:number[]=[];
  // Pick one actual vertex per 26 mm square on each plate. Shared seams
  // already have the area-weighted velocities of both patches.
  const probes=new Map<string,{i:number;normal:T.Vector3;v:number}>();
  for(const p of parts){
    if(p.name.startsWith("top-") || p.name.startsWith("back-")){
      const start=panels.length;
      p.vertices.forEach(({x,y},i)=>{
        const cell=[p.name.split("-")[0],Math.round(x/.026),Math.round(y/.026)].join("/");
        if(!probes.has(cell))probes.set(cell,{i:start+i,normal:p.normals[i]!,v:0});
      });
      panels.push(...p.vertices);
      indices.push(...p.faces.map(i=>i+start));
    }else if(p!==wooden)object(structure,solid(p),p.name==="rib"?maple:pale);
  }
  const carved=object(structure,solid(wooden),pale);
  if(panels.length!==m.vertices)throw Error("Plate probe order does not match the violin");
  const skin=new T.BufferGeometry().setFromPoints(panels);
  skin.setIndex(indices);
  const colors=new T.BufferAttribute(new Float32Array(3*panels.length),3);
  skin.setAttribute("color",colors);
  object(map,skin,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}));
  const grid=new T.LineSegments(new T.WireframeGeometry(skin),
    new T.LineBasicMaterial({color:0xdff7ff,transparent:true,opacity:.13,depthWrite:false}));
  map.add(grid);
  const speeds=new Float32Array(panels.length);
  const headstock=new T.Group(); group.add(headstock);
  const stock=sections(neck);
  object(headstock,loft(stock.filter(p=>p[0]!<=225)),maple);
  const slot=stock.filter(p=>p[0]!>=225&&p[0]!<=285);
  const box=slot.map(([y,x,w,lo])=>[y!,x!,w!,lo!,lo!+5]);
  object(headstock,loft(box),maple);
  object(headstock,loft(stock.filter(p=>p[0]!>=285)),maple);
  for(const side of [-1,1]){
    const cheek=slot.map(([y,x,w,lo,hi])=>[y!,x!+side*(w!-2.4),2.4,lo!,hi!]);
    object(headstock,loft(cheek),maple);
  }
  // The equivalent beam carries scroll mass. These carved volutes
  // describe the visual finish around its scanned section bounds.
  const ridge=new T.MeshPhysicalMaterial({color:0x8b3513,clearcoat:.48,roughness:.36});
  for(const sign of [-1,1]){
    const spiral=Array.from({length:130},(_,j)=>{
      const t=j/129, a=4*Math.PI*t, radius=.018-.016*t;
      return new V(.0054+sign*(.011+.011*t),.300-radius*Math.cos(a),-.030+radius*Math.sin(a));
    });
    object(headstock,new T.TubeGeometry(new T.CatmullRomCurve3(spiral),128,.0025,12,false),ridge);
    rod(headstock,new V(.0054,.3,-.03),new V(.0054+sign*.024,.3,-.03),.012,ridge,.0045);
    const lip=spiral.map(p=>p.clone().add(new V(sign*.0018,0,.00065)));
    object(headstock,new T.TubeGeometry(new T.CatmullRomCurve3(lip),128,.00048,8,false),pale);
  }
  object(fittings,loft(sections(fingerboard),true),ebony);
  object(fittings,loft([[-266,0,5,5,10],[-238,0,8,12,20],[-215,0,10,17,25],
    [-188,0,15,24,31],[-172,0,19,28,36],[-161,0,19,29,37]]),ebony);
  rod(fittings,new V(-.018,-.166,.036),new V(.018,-.166,.036),.0008,gold);
  // Tail gut, saddle, end button and four inlaid string holes.
  const tailButton=new V(.001,-.271,-.007);
  rod(fittings,new V(.001,-.26,-.007),tailButton,.0036,ebony,.005);
  rod(fittings,tailButton,new V(.001,-.273,-.007),.0048,ebony,.004);
  rod(fittings,new V(-.017,-.261,.010),new V(.017,-.261,.010),.0026,ebony);
  for(const side of [-1,1]){
    const gut=[new V(side*.004,-.242,.016),new V(side*.004,-.262,.012),
      new V(side*.004,-.267,.009),tailButton.clone().add(new V(side*.003,0,0))];
    object(fittings,new T.TubeGeometry(new T.CatmullRomCurve3(gut),24,.0009,9,false),ebony);
  }
  const nuts=m.nut.map(vec),bridge=m.bridge.map(vec);
  const contact=bridge.map(pt=>pt.clone()),axes=bridge.map(()=>new V()),arc=[0];
  const pairs=bridge.slice(1).map(()=>new V());
  const afterlength:T.Mesh[]=[];
  rod(headstock,nuts[0]!.clone().add(new V(-.004,0,0)),nuts[3]!.clone().add(new V(.004,0,0)),.002,ebony);
  const strings=bridge.map((b,i)=>{
    const j=[0,2,3,1][i]!, y=.234+j*.015, dir=i<2?-1:1, z=[-.012,-.015,-.026,-.034][j]!;
    const shaft=new V(.005+dir*.029,y,z), ferrule=new V(.005+dir*.022,y,z);
    rod(headstock,new V(.005-dir*.016,y,z),shaft,.0029,ebony);
    rod(headstock,ferrule,shaft,.0038,gold);
    const peg=object(headstock,new T.SphereGeometry(.009,24,14),ebony);
    peg.position.copy(shaft);peg.position.x+=dir*.004;peg.scale.set(.94,1,.44);
    rod(headstock,shaft.clone().add(new V(.011*dir,0,0)),shaft.clone().add(new V(.013*dir,0,0)),.0023,pale,.0018);
    const axle=new V(.005+(i-1.5)*.0045,y,z+.0031);
    rod(fittings,nuts[i]!,axle,.00031,silver);
    const coil=Array.from({length:85},(_,k)=>new V(axle.x-dir*.003*k/84,
      y+.00318*Math.sin(k*Math.PI/14),z+.00318*Math.cos(k*Math.PI/14)));
    object(headstock,new T.TubeGeometry(new T.CatmullRomCurve3(coil),84,.00043,7,false),gold);
    const tail=new V((i-1.5)*.0095,-.161,.036);
    afterlength.push(rod(fittings,tail,b,m.radii[i]!,silver));
    rod(fittings,tail,b.clone().lerp(tail,.68),.00066,new T.MeshStandardMaterial({color:[0x992713,0x472e94,0x294096,0xa27b2a][i]!}));
    const pin=object(fittings,new T.SphereGeometry(.0016),gold);pin.position.copy(tail);
    const ring=object(fittings,new T.TorusGeometry(.0021,.00036,8,32),silver);ring.position.copy(tail);
    return rod(wires,b,nuts[i]!,m.radii[i]!,silver);
  });
  batch(headstock);batch(fittings,afterlength);batch(inner);batch(structure,[carved]);
  // Keep this fitting out of the batch. The matched instruments have
  // bare afterlengths. The solver treats the short sleeve as a point mass.
  const sleeve=object(fittings,new T.CylinderGeometry(1,1,1,24),gold);
  // The bow and scientific overlays keep their own materials. Share
  // finishes and geometry across takes, including every interior part.
  const surfaces:{part:T.Mesh;original:T.MeshStandardMaterial;alloy:T.MeshStandardMaterial;
    woodGeometry:T.BufferGeometry;goldGeometry:T.BufferGeometry}[]=[];
  const finishes=new Map<T.MeshStandardMaterial,T.MeshStandardMaterial>();
  for(const root of [front,back,fittings,headstock,structure,inner,wires])root.traverse(part=>{
    if(!(part instanceof T.Mesh)||!(part.material instanceof T.MeshStandardMaterial))return;
    const original=part.material;
    let alloy=finishes.get(original);
    if(!alloy){
      const brushed=original===ebony, recessed=original===lining;
      const polished=original===gold||original===silver;
      // A dark brushed board, satin edge work and polished plates
      // catch different widths of the same gallery reflection.
      alloy=new T.MeshStandardMaterial({
        color:recessed?0x925622:brushed?0xc38b3e:0xffce72,
        roughness:recessed?.54:brushed?.34:polished?.116:original===pale?.27:.166,
        metalness:.98,side:original.side,envMapIntensity:1.32,vertexColors:original.vertexColors
      });
      finishes.set(original,alloy);
    }
    const woodGeometry=part.geometry as T.BufferGeometry;
    let goldGeometry=woodGeometry;
    const colors=woodGeometry.getAttribute("color");
    if(original.vertexColors&&colors){
      // In luthier.plate the two channels contain visibility times
      // (1−.66 glaze) and (1−.88 glaze). Eliminate the glaze exactly.
      // The lip instead has discrete bands. Retain its recessed lines.
      const metalColors=new T.BufferAttribute(new Float32Array(colors.count*3),3);
      for(let k=0;k<colors.count;k++){
        const r=colors.getX(k),g=colors.getY(k);
        const visibility=original.map?T.MathUtils.clamp(4*r-3*g,0,1):
          r<.013?.16:.47+.53*Math.sqrt(r);
        metalColors.setXYZ(k,visibility,visibility,visibility);
      }
      goldGeometry=new T.BufferGeometry();
      goldGeometry.setIndex(woodGeometry.index);
      for(const key of Object.keys(woodGeometry.attributes))
        goldGeometry.setAttribute(key,key==="color"?metalColors:woodGeometry.getAttribute(key));
    }
    surfaces.push({part,original,alloy,woodGeometry,goldGeometry});
  });
  function release(){
    for(const [wood,metal] of finishes){wood.map?.dispose();wood.dispose();metal.dispose()}
    for(const s of surfaces)if(s.woodGeometry!==s.goldGeometry)
      (s.part.geometry===s.woodGeometry?s.goldGeometry:s.woodGeometry).dispose();
  }
  const markers=bridge.map((_,i)=>object(wires,new T.SphereGeometry(.00235,20,14),
    new T.MeshBasicMaterial({color:palette[i]!})));
  const touches=contact.map(pt=>{
    const dot=object(wires,new T.SphereGeometry(.002,20,12),new T.MeshBasicMaterial({color:0x77ecdc}));
    dot.position.copy(pt);return dot;
  });
  let installed:Meta|undefined;
  function fit(meta:Meta){
    if(installed?.material!==meta.material||!installed)
      for(const {part,original,alloy,woodGeometry,goldGeometry} of surfaces){
        part.material=meta.material?alloy:original;
        part.geometry=meta.material?goldGeometry:woodGeometry;
      }
    installed=meta;
    sleeve.visible=!!meta.sleeve;
    if(meta.sleeve){
      const {string:i,distance,mass}=meta.sleeve;
      const wire=afterlength[i]!;
      const length=.005; // illustrative brass cylinder, SI
      const radius=Math.sqrt(meta.radii[i]!**2+mass/(8500*Math.PI*length));
      sleeve.scale.set(radius,length,radius);
      sleeve.quaternion.copy(wire.quaternion);
      sleeve.position.copy(bridge[i]!).addScaledVector(new V(0,1,0).applyQuaternion(wire.quaternion),-distance);
    }
    // The alloy changes bow station as well as gauge. Reconstruct all
    // four contact points and local axes exactly as cello_shell.bow_axes.
    for(let i=0;i<4;i++){
      const pt=bridge[i]!,nut=nuts[i]!,ratio=meta.radii[i]!/m.radii[i]!;
      strings[i]!.scale.set(ratio,1,ratio);
      afterlength[i]!.scale.set(ratio,1,ratio);
      contact[i]!.copy(pt).lerp(nut,meta.station[i]!/pt.distanceTo(nut));
      touches[i]!.position.copy(contact[i]!);
    }
    const plane=contact.slice(1).map((p,i)=>Math.atan2(p.z-contact[i]!.z,p.x-contact[i]!.x));
    const [a,b,c]=plane as [number,number,number];
    [3*a-b,a+b,b+c,3*c-b].forEach((t,i)=>axes[i]!.set(Math.cos(t/2),0,Math.sin(t/2)));
    for(let i=1;i<4;i++){
      const dx=contact[i]!.x-contact[i-1]!.x,dz=contact[i]!.z-contact[i-1]!.z;
      arc[i]=arc[i-1]!+Math.hypot(dx,dz);
      const angle=pairAngle(dx,dz,meta.radii[i-1]!,meta.radii[i]!);
      pairs[i-1]!.set(Math.cos(angle),0,Math.sin(angle));
    }
  }
  fit(m);
  const flow=bridge.map(pt=>{
    const arrow=new T.Group();
    const material=new T.MeshBasicMaterial();
    const shaft=object(arrow,new T.CylinderGeometry(.001,.001,1,12),material);
    const head=object(arrow,new T.ConeGeometry(.0036,.007,18),material);
    arrow.position.copy(pt);
    arrow.position.y-=.008;
    group.add(arrow);
    return {arrow,shaft,head,material};
  });
  bowModel(stick,m.hair,ebony,silver);batch(stick);
  // Keep the pearl highlight in the same franken_threed scene path.
  stick.traverse(child=>{
    if(child instanceof T.Mesh&&child.material instanceof T.MeshPhysicalMaterial)
      child.material.iridescence=0;
  });
  const teal=new T.Color(0x2edbc3),amber=new T.Color(0xff8234),zero=new T.Color(0x102332);
  const tint=new T.Color();
  function pose(field:Field,r:Float32Array,view:number,mode:number,options:Display){
    if(installed!==field.meta)fit(field.meta);
    const cut=view===3, heat=view===2, inspect=view===4;
    inner.visible=cut;
    const frame=options.frame;
    const result=inspect||view<2?flexure.update(field,frame,options.gain,options.wire,options.coordinates):undefined;
    const cycle=field.scope.cycle;
    waves.mesh.visible=view===6&&!!cycle;
    radiation.group.visible=view===6&&!cycle;
    if(view===6){
      if(cycle)waves.update(cycle,options.sample);
      else radiation.update(field,frame,mode);
    }
    const isolated=inspect&&options.isolate;
    flexure.mesh.visible=inspect;carved.visible=!inspect;
    structure.visible=headstock.visible=!isolated;
    wires.visible=!isolated&&!heat&&!cut;
    lining.color.setHex(cut?0x613421:0x100806);
    front.visible=!isolated&&!cut&&!heat;back.visible=!isolated&&!heat;map.visible=heat;
    fittings.visible=!isolated&&!cut&&!heat;stick.visible=view===0||view===1;
    const weights=r.subarray(6,10);
    let load=0, center=0;
    weights.forEach((value,i)=>{load+=value;center+=i*value});
    const at=2*(field.first+frame);
    // A sub-frame lift may occur inside a loaded 10 ms frame. Fall
    // back to that frame's centre, never the middle of the bridge.
    if(!load&&!field.carry[at+1]){
      for(let k=0;k<4;k++){
        const mean=field.frames[frame*30+6+k]!;
        center+=k*mean;load+=mean;
      }
    }
    const index=load>0?Math.min(3,center/load):field.carry[at]!/85;
    const lo=Math.min(2,Math.floor(index)), frac=index-lo;
    const pt=contact[lo]!.clone().lerp(contact[lo+1]!,frac);
    // The hair coordinate increases from the frog towards the tip (-X).
    const axis=weights[lo]!>0&&weights[lo+1]!>0?pairs[lo]!:
      axes[lo]!.clone().lerp(axes[lo+1]!,frac).normalize();
    // Bring the underside of luthier.bowModel's ribbon to the wire
    // surface. A single G or E uses the extrapolated outer tangent.
    const normal=new V(-axis.z,0,axis.x);
    let surface=-Infinity;
    for(let i=0;i<4;i++)surface=Math.max(surface,normal.dot(contact[i]!)+field.meta.radii[i]!);
    const underside=.00075-.00021-.00006;
    const clearance=load?0:.0005*field.carry[at+1]!;
    pt.addScaledVector(normal,surface-normal.dot(pt)-underside+clearance);
    stick.quaternion.setFromUnitVectors(new V(1,0,0),axis);
    const offset=arc[3]!/2-T.MathUtils.lerp(arc[lo]!,arc[lo+1]!,frac);
    stick.position.copy(pt).addScaledVector(axis,r[0]!+offset);
    for(let i=0;i<4;i++){
      // Signed power, instantaneous in a cycle and averaged in the overview.
      // Positive power points into the body. Length saturates at 40 mm.
      const {arrow,shaft,head,material}=flow[i]!;
      const power=r[10+i]!,span=.04*Math.tanh(Math.abs(power)/.002);
      arrow.visible=cut && span>0 && options.arrows;
      arrow.rotation.x=power>0?-Math.PI/2:Math.PI/2;
      shaft.scale.y=span;shaft.position.y=span/2;
      const tip=Math.min(1,span/.007);
      head.scale.setScalar(tip);head.position.y=span+.0035*tip;
      material.color.copy(power>0?teal:amber);
      const dot=touches[i]!,marker=markers[i]!;
      dot.visible=view===0&&options.arrows&&weights[i]!>0;
      dot.scale.setScalar(Math.sqrt(weights[i]!));
      marker.visible=(view===5||options.arrows&&view<2)&&r[i+2]!<.9999;
      marker.position.copy(bridge[i]!).lerp(nuts[i]!,r[i+2]!);
    }
    if(heat){
      grid.visible=options.wire;
      for(let i=0;i<panels.length;i++){
        let v=0;
        if(mode>=0)v=field.shape[i*12+mode]!*r[18+mode]!;
        else for(let k=0;k<12;k++)v+=field.shape[i*12+k]!*r[18+k]!;
        speeds[i]=v;
        tint.copy(zero).lerp(v<0?teal:amber,Math.tanh(Math.abs(v)/.003));
        colors.setXYZ(i,tint.r,tint.g,tint.b);
      }
      for(const p of probes.values())p.v=speeds[p.i]!;
      colors.needsUpdate=true;
    }
    return {strain:result,air:radiation.reading()};
  }
  const centre=(name:string)=>{const p=parts.find(p=>p.name===name)!.vertices;
    return p.reduce((a,b)=>a.add(b),new V()).divideScalar(p.length)};
  return {group,pose,release,flexure,bridge,contact,markers,post:centre("soundpost"),
    bar:centre("bass-bar"),radiation,axes,panels,probes};
}

type CanvasRenderer=Pick<T.WebGLRenderer,"setDrawingBufferSize"|"render"|"dispose"|"shadowMap">;
type GPU=CanvasRenderer & {init():Promise<void>;renderAsync(s:T.Scene,c:T.Camera):Promise<void>;onDeviceLost:()=>void;
  info:{f3d:{visualPreset:{name:string;gi?:{capturedProbes:number;probeCount:number;state:string}};idle?:{reason:string;samples:number}}}};
type RendererAPI={createWebGPURendererClass(t:typeof import("three/webgpu"),opt:object):new(opt:object)=>GPU};
const [load]=Object.values(import.meta.glob<RendererAPI>("../../../../franken_threed/tools/ingest/three_renderer.mjs"));

export async function start(canvas:HTMLCanvasElement,meta:Meta,status:HTMLElement,refresh:()=>void){
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const requestAdapter=()=>gpu?.requestAdapter().catch(()=>null);
  const initialAdapter=requestAdapter();
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(32,1,.001,28);
  const {group,pose,release,flexure,bridge,contact,markers,post,bar,radiation,axes,panels,probes}=violin(meta);scene.add(group);
  const room=recitalStage({size:meta.room,source:meta.source});
  // The bakes never change. CanvasTexture tells the renderer to expect
  // new pixels every frame and prevents still-camera refinement.
  const bakes=new Map<T.CanvasTexture,T.Texture>();
  for(const p of room.children)if(p instanceof T.Mesh&&p.material.map instanceof T.CanvasTexture){
    const original=p.material.map;
    if(!bakes.has(original)){
      const bake=new T.Texture(original.image);
      bake.colorSpace=original.colorSpace;bake.anisotropy=original.anisotropy;
      bake.needsUpdate=true;bakes.set(original,bake);
    }
    p.material.map=bakes.get(original);
    if(!p.receiveShadow)p.material.color.setHex(0x737477);
  }
  const [width,length,height]=meta.room,[sx,sy,sz]=meta.source;
  const ceiling=object(room,new T.PlaneGeometry(width,length),new T.MeshBasicMaterial({color:0x101622}));
  ceiling.position.set(width/2-sx!,height-sz!,length/2-sy!);
  ceiling.rotation.x=Math.PI/2;ceiling.castShadow=false;
  batch(room);
  scene.add(room);scene.environment=galleryLight();scene.environmentIntensity=.43;
  const hud=document.querySelector<HTMLCanvasElement>("#hud")!;
  const miniature=document.querySelector<HTMLCanvasElement>("#miniature")!.getContext("2d")!;
  const ctx=hud.getContext("2d")!;
  const sky=new T.HemisphereLight(0xfff7ed,0xffc39e,.78);scene.add(sky);
  for(const [x,y,z,color,power] of [[-.6,.55,.65,0xffe6c4,3.1],[.6,.1,.35,0xd2ebff,1.35],[0,.4,-.6,0xffce8e,3.2]] as const){
    const light=new T.DirectionalLight(color,power);light.position.set(x,y,z);
    if(x<0){
      light.castShadow=true;
      Object.assign(light.shadow.camera,{left:-.43,right:.43,top:.43,bottom:-.43,near:.01,far:2});
      light.shadow.mapSize.set(2048,2048);light.shadow.bias=-.00008;
    }
    scene.add(light);
  }
  const controls=new OrbitControls(camera,canvas);
  controls.minDistance=.024;controls.maxDistance=2.3;
  controls.zoomToCursor=true;
  let renderer:CanvasRenderer, cinematic:GPU|undefined;
  let busy=false,queued=false,current=0,dead=false,still=0,pending=0,recovering=false;
  let objects=0;
  scene.traverse(child=>{if(child instanceof T.Mesh||child instanceof T.Line)objects++});
  // Size per-pipeline storage from the entire scene, counting even
  // mutually exclusive objects. Keep room for back faces and passes.
  const capacity=2**Math.ceil(Math.log2(2*objects));
  canvas.dataset.drawBudget=objects+"/"+capacity;
  async function install(adapter:unknown){
    const [api,web]=await Promise.all([load!(),import("three/webgpu")]);
    const Cinema=api.createWebGPURendererClass(web,{visualPreset:"cinematic",visualStaging:"none",
      autoIbl:"none",agxLook:"punchy",idleRefine:true,idleMaxSamples:16,maxDraws:capacity,
      firstAdapter:{gpu,adapter},dof:{focusDistance:.84,fStop:13,focalLengthMm:55,maxCocPx:2}});
    const device=new Cinema({canvas,alpha:true,antialias:true});
    await device.init();
    if(dead){device.dispose();return}
    device.shadowMap.enabled=true;
    device.onDeviceLost=()=>{
      if(dead||recovering||device!==renderer)return;
      recovering=true;cancelAnimationFrame(pending);
      status.textContent="Restoring WebGPU…";
      void (async()=>{
        const next=await requestAdapter();
        if(!next)throw Error("Adapter unavailable");
        await install(next);
        device.dispose();
        recovering=false;
        if(!dead){resize();refresh()}
      })().catch(e=>{
        status.textContent="Unable to restore 3D. Audio and probes remain active.";
        console.error(e);
      });
    };
    renderer=cinematic=device;
    status.textContent="Preparing WebGPU scene…";
  }
  const adapter=await initialAdapter;
  if(adapter&&load){
    await install(adapter);
  }else{
    const fallback=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
    fallback.toneMapping=T.ACESFilmicToneMapping;
    fallback.shadowMap.enabled=true;
    fallback.outputColorSpace=T.SRGBColorSpace;fallback.toneMappingExposure=1.15;renderer=fallback;
    status.textContent="WebGL fallback · WebGPU unavailable";
  }
  let drawOverlay=()=>{};
  async function draw(refine=false){
    if(dead||recovering)return;
    if(!refine){
      still=0;cancelAnimationFrame(pending);
      // The HUD and the force meters describe the same probe. Draw
      // both in this frame even if WebGPU is finishing an older pose.
      group.updateWorldMatrix(true,false);
      camera.updateMatrixWorld();
      drawOverlay();
    }
    if(busy){queued=true;return}
    busy=true;
    try{
      if(cinematic)await cinematic.renderAsync(scene,camera);
      else renderer.render(scene,camera);
      if(cinematic){
        const {idle,visualPreset}=cinematic.info.f3d;
        if(visualPreset.name!=="cinematic")throw Error("Cinematic renderer unavailable");
        if(status.textContent!=="FrankenThreeD · WebGPU · Cinematic")status.textContent="FrankenThreeD · WebGPU · Cinematic";
        canvas.dataset.preset=visualPreset.name;
        canvas.dataset.idle=idle?.reason??"unavailable";
        canvas.dataset.samples=String(idle?.samples??0);
        const gi=visualPreset.gi;
        if(gi)canvas.dataset.lighting=gi.state+" "+gi.capturedProbes+"/"+gi.probeCount;
        // Each frame captures only a small batch of lighting probes.
        // Allow one per frame plus settling and the 16 AA samples.
        // Stop on convergence, a hidden scene, or the finite budget.
        if(!queued&&idle&&idle.reason!=="converged-reuse"&&still++<(gi?.probeCount??256)+64)
          pending=requestAnimationFrame(()=>{
            if(!document.hidden&&canvas.checkVisibility({visibilityProperty:true}))void draw(true);
          });
      }
      if(canvas.dataset.renderer!==status.textContent)canvas.dataset.renderer=status.textContent!;
      if(!canvas.dataset.ready)canvas.dataset.ready="yes";
    }catch(e){status.textContent="3D render failed. Reload to retry.";console.error(e)}
    finally{busy=false;if(queued){queued=false;void draw()}}
  }
  function reset(view=current,focus=""){
    current=view;
    const close=view===1, portrait=view===0, narrow=camera.aspect<1;
    room.visible=portrait||view===5;
    group.rotation.z=portrait?(narrow?-.38:-1.03):view===4?0:view===5?-Math.PI/2:close?-.15:-.49;
    controls.target.set(0,portrait?-.021:close?-.08:-.09,close?.046:.013).applyEuler(group.rotation);
    let size=portrait?(narrow?.73:Math.max(.425,.77/camera.aspect)):close?.135:.464;
    let direction=close?new V(.34,-.94,.48):view===3?new V(.61,-.69,.68):new V(-.24,-.27,1);
    if(view===4){
      size=Math.max(.059,.070/camera.aspect);direction=new V(.16,-1,.42);
      controls.target.set(0,-.106,.037);
    }
    if(view===3){
      controls.target.set(0,-.088,.002).applyEuler(group.rotation);
      direction=new V(.45,-.62,.89);size=.431;
    }
    if(view===5){
      size=Math.max(.14,.395/camera.aspect);direction=new V(0,-.24,1);
      controls.target.set(.062,-.004,.034);
    }
    if(view===6){
      size=Math.max(.94,1.01/camera.aspect);
      controls.target.set(0,-.068,.021).applyEuler(group.rotation);
      direction=new V(.32,-.63,.8);
    }
    if(focus){
      const scroll=focus==="scroll",side=focus==="side";
      size=scroll?.165:side?.42:.45;
      controls.target.set(0,scroll?.252:-.09,scroll?-.014:.008).applyEuler(group.rotation);
      direction=scroll?new V(-1,.25,.52):side?new V(-.79,.42,.24):new V(.18,.12,-1);
    }
    if(camera.aspect<.84&&view===2)size=.50;
    camera.position.copy(controls.target).addScaledVector(direction.normalize(),size/.574);
    if(!controls.update())void draw();
  }
  function resize(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w || !h)return;
    const density=Math.min(Math.max(2,window.devicePixelRatio),3,Math.sqrt(2850000/(w*h)));
    renderer.setDrawingBufferSize(w,h,density);
    hud.width=Math.round(w*density);hud.height=Math.round(h*density);
    ctx.setTransform(density,0,0,density,0,0);
    camera.aspect=w/h;camera.updateProjectionMatrix();reset();
  }
  controls.addEventListener("change",()=>void draw());
  // ResizeObserver sends an initial size. A second synchronous resize
  // would allocate two sets of full-resolution render targets.
  const observer=new ResizeObserver(resize);observer.observe(canvas);
  function overlay(field:Field,r:Float32Array,opt:Display,mode:number){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    ctx.clearRect(0,0,w,h);
    if(!opt.arrows&&current<4&&current!==2)return;
    const project=(p:T.Vector3)=>{
      const q=p.clone().applyMatrix4(group.matrixWorld).project(camera);
      return [(1+q.x)*w/2,(1-q.y)*h/2] as const;
    };
    const k=opt.string,ink=palette[k]!;
    function arrow(start:T.Vector3,end:T.Vector3,colour:string,width:number){
      const [x,y]=project(start),[u,v]=project(end);
      const d=Math.hypot(u-x,v-y);
      if(d<2.5)return;
      const head=Math.min(d*.5,4*width),dx=head*(u-x)/d,dy=head*(v-y)/d;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);
      ctx.lineTo(u-dx+.55*dy,v-dy-.55*dx);ctx.moveTo(u,v);ctx.lineTo(u-dx-.55*dy,v-dy+.55*dx);
      ctx.lineWidth=width+1.5;ctx.strokeStyle="#09121aba";ctx.stroke();
      ctx.lineWidth=width;ctx.strokeStyle=colour;ctx.stroke();
    }
    const callout=(p:T.Vector3,label:string,detail:string,colour:string,right:boolean,ty:number)=>{
      const [x,y]=project(p);
      if(x<0||x>w||y<0||y>h)return;
      const narrow=w<540;
      ctx.font="12px 'JetBrains Mono',monospace";
      const secondary=narrow?0:ctx.measureText(detail).width;
      ctx.font="600 "+(narrow?11:13)+"px 'Inter Variable',sans-serif";
      const box=Math.max(ctx.measureText(label).width,secondary)+23;
      const left=right?w-box-12:12,attach=right?left:left+box;
      ctx.lineWidth=1;ctx.strokeStyle=colour;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(attach+(right?-12:12),ty);ctx.lineTo(attach,ty);ctx.stroke();
      ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.stroke();
      ctx.fillStyle=colour;ctx.beginPath();ctx.arc(x,y,2.2,0,Math.PI*2);ctx.fill();
      const height=narrow?29:52;
      ctx.fillStyle="#091119ee";ctx.beginPath();ctx.roundRect(left,ty-height/2,box,height,7);ctx.fill();
      ctx.fillStyle=colour;ctx.fillText(label,left+10,ty+(narrow?4:-4));
      if(!narrow){
        ctx.fillStyle="#f5f0e3";ctx.font="12px 'JetBrains Mono',monospace";
        ctx.fillText(detail,left+10,ty+14);
      }
    };
    if(current===2){
      const {flows}=volumeFlow(field.meta,r,mode);
      const facing=new V(0,0,1).applyQuaternion(group.quaternion).dot(camera.position)>0;
      if(opt.arrows){
        const eye=group.worldToLocal(camera.position.clone());
        for(const {i,normal,v} of probes.values()){
          const start=panels[i]!;
          if(facing!==(normal.z>0)||normal.dot(eye.clone().sub(start))<=0)continue;
          const end=start.clone().addScaledVector(normal,.032*Math.tanh(v/.003));
          arrow(start,end,v<0?"#c9fffe":"#ffedbd",1.35);
        }
      }
      if(facing)field.meta.volume.holes.forEach((hole,i)=>{
        const v=flows[i]!;
        callout(vec(hole.point),v.toFixed(1)+" mL/s",v===0?"Still":v<0?"Air in":"Air out",
          v<0?"#72f3dc":"#ffc883",i===1,i===1?h*.72:h*.26);
      });
      return;
    }
    if(current===3){
      callout(bar,"Bass bar","Under the G string","#ffc883",false,h*.27);
      callout(post,"Soundpost","Top to back","#72f3dc",true,h*.70);
      if(w>600)callout(new V(0,-.256,-.006),"Tail block","Supports the saddle","#ffc883",false,h*.78);
      return;
    }
    if(current===4){
      if(opt.axes){
        const occupied=new Set<string>();
        flexure.directions((p,axis,value,focus)=>{
          const [u,v]=project(p);
          if(u<0||u>w||v<0||v>h||Math.abs(value)<.005)return;
          // Cull nearby marks when zooming out. The two principal
          // directions of the outlined element always get priority.
          const tile=Math.floor(u/28)+"/"+Math.floor(v/28);
          if(!focus&&occupied.has(tile))return;
          occupied.add(tile);
          const len=(focus?.0036:.0021)*Math.tanh(Math.abs(value)/2);
          const ink=value<0?"#a4ffff":"#ffdf9d";
          for(const sign of [-1,1]){
            const inner=p.clone().addScaledVector(axis,sign*len*.14);
            const outer=p.clone().addScaledVector(axis,sign*len);
            const [x,y]=project(outer);
            if(!focus&&Math.hypot(x-u,y-v)<6)continue;
            arrow(value>0?inner:outer,value>0?outer:inner,ink,focus?2:1.2);
          }
        });
      }
      const x=field.scope.read(opt.sample,k+1),y=field.scope.read(opt.sample,k+5);
      if(opt.arrows&&Number.isFinite(x+y)){
        const axis=axes[k]!,inward=new V(axis.z,0,-axis.x);
        const norm=Math.hypot(x,y);
        const scale=.012*Math.tanh(norm/.6)/Math.max(norm,1e-12);
        const origin=bridge[k]!,elbow=origin.clone().addScaledVector(axis,scale*x);
        const end=elbow.clone().addScaledVector(inward,scale*y);
        arrow(origin,elbow,"#ffd080",1.7);
        arrow(elbow,end,"#82f6f1",1.7);
        arrow(origin,end,"#fffdf6",2.4);
      }
      for(let j=0;j<4;j++){
        const [x,y]=project(bridge[j]!);
        if(x<14||x>w-14||y<17||y>h-30)continue;
        ctx.strokeStyle=ctx.fillStyle=palette[j]!;
        ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,y-3);ctx.lineTo(x,y-22);ctx.stroke();
        ctx.font="600 14px 'Inter Variable',sans-serif";ctx.fillText(names[j]!,x-5,y-28);
      }
      return;
    }
    if(current===6){
      const c=field.scope.cycle;
      if(c){
        for(const j of [9,39]){
          const a=j*Math.PI/24,d=j===9?2:3;
          const p=c.pressure(opt.sample,j,d);
          const loc=new V(d*.125*Math.sin(a),-.106-.042*Math.tanh(p/.23),.021+d*.125*Math.cos(a));
          callout(loc,(p*1000).toFixed(1)+" mPa",d+" m · direct",p<0?"#73ede2":"#ffc087",j===9,j===9?Math.max(h*.43,w<540?194:220):h*.73);
        }
        return;
      }
      const {sum,high}=radiation.reading();
      if(sum)callout(radiation.dot.position.clone().add(radiation.group.position),"Strongest ray",
        (1000*high/(4*Math.PI)).toFixed(2)+" µW/sr","#ffca8a",false,h*.19);
      return;
    }
    const anchor=current===5?markers[k]!.position:contact[k]!;
    const [x,y]=project(anchor);
    if(x<0||x>w||y<0||y>h)return;
    const length=1000*r[2+k]!*bridge[k]!.distanceTo(vec(meta.nut[k]!));
    if(current===5){
      callout(anchor,names[k]+" · "+length.toFixed(1)+" mm",r[k+2]===1?"Open string":"Stopped string",ink,false,h*.78);
      return;
    }
    const across=field.scope.read(opt.sample,k+1),down=field.scope.read(opt.sample,k+5);
    const hand=r[6+k]!;
    if(current===1){
      // Two Gauss stations across a finite ribbon. These are projections
      // onto the string, not two force vectors at the centre of the hair.
      const edge=field.scope.contact(opt.sample);
      if(edge&&edge.owner>=0){
        const j=edge.owner;
        const axis=vec(meta.nut[j]!).sub(bridge[j]!).normalize();
        const d=meta.hair/(2*Math.sqrt(3));
        const label=["lift","grip","slip"];
        callout(contact[j]!.clone().addScaledVector(axis,-d),names[j]+" · "+label[edge.near],
          "Bridge side","#ffc37e",false,w<540?28:35);
        callout(contact[j]!.clone().addScaledVector(axis,d),names[j]+" · "+label[edge.far],
          "Nut side","#94bcff",false,h-(w<540?72:90));
      }
    }else callout(anchor,names[k]+" · "+hand.toFixed(2)+" N","Bow force",ink,false,w<540?29:35);
    if(Number.isFinite(across)){
      callout(bridge[k]!,names[k]+" · "+Math.hypot(across,down).toFixed(2)+" N","Bridge load","#ffd080",true,h-86);
    }
    // The history ribbon starts at the notch. Height is signed
    // tangential reaction. Keep a gap while a page is in flight.
    const [bx,by]=project(bridge[k]!);
    const sign=bx<w/2?1:-1;
    ctx.strokeStyle="#ffda91";ctx.beginPath();
    for(let j=0;j<=144;j++){
      const v=field.scope.read(opt.sample-j*(field.scope.cycle?4:1),k+1);
      if(Number.isFinite(v))ctx.lineTo(bx+sign*j*w*.0015,by-27*v);
    }
    ctx.stroke();
  }
  let pointer=[0,0];
  canvas.addEventListener("pointerdown",e=>pointer=[e.clientX,e.clientY]);
  canvas.addEventListener("click",e=>{
    if(current!==4||Math.hypot(e.clientX-pointer[0]!,e.clientY-pointer[1]!)>4)return;
    const rect=canvas.getBoundingClientRect();
    flexure.pick(camera,2*(e.clientX-rect.left)/rect.width-1,1-2*(e.clientY-rect.top)/rect.height);
    refresh();
  });
  canvas.addEventListener("dblclick",()=>reset());
  canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();dead=true;status.textContent="Restoring WebGL…"});
  canvas.addEventListener("webglcontextrestored",()=>{dead=false;status.textContent="WebGL fallback";resize()});
  return {reset,history:flexure.history,pinPeak:flexure.pinPeak,zoom(factor:number){
    const d=camera.position.clone().sub(controls.target);
    camera.position.copy(controls.target).add(d.setLength(T.MathUtils.clamp(d.length()*factor,.024,2.3)));
    controls.update();
  },dispose(){
    dead=true;cancelAnimationFrame(pending);observer.disconnect();controls.dispose();renderer.dispose();
    release();scene.environment?.dispose();
    scene.traverse(child=>{if(child instanceof T.Mesh||child instanceof T.Line){
      child.geometry.dispose();
      for(const mat of [child.material].flat()){mat.map?.dispose();mat.dispose()}
    }});
  },show(field:Field,r:Float32Array,view:number,mode:number,opt:Display){
    const material=field.meta.material??"wood";
    if(canvas.dataset.material!==material)canvas.dataset.material=material;
    const result=pose(field,r,view,mode,opt);
    if(view===0||view===1)flexure.thumbnail(miniature);
    drawOverlay=()=>overlay(field,r,opt,mode);
    if(current!==view)reset(view);else void draw();
    return result;
  }};
}
