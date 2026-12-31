import * as T from "three";
import {film,recitalRenderer} from "./recitalRenderer";
import {program} from "./insist";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {plate, varnishRows, bowModel, bridgeMap, recitalStage} from "./luthier";
import {flex} from "./violinBridge";
import {galleryLight} from "./violinLight";
import {hallStage} from "./hallStage";
import {rose,wavefront} from "./violinRadiation";
import {liveHand,stance,stoppedPath,violinist,type HandStudy} from "./violinHands";
import {palm,seatedHands,wristFrame,type Layer} from "./celloHands";
import {handStudies} from "./violinInsets";
import {playerTorso} from "./anatomy/playerTorso";
import fingernails from "../../../data/anatomy/human/fingernails.json" with {type:"json"};
import type {Gesture} from "./celloPlayer";
import {type Meta, type Field, names, palette, pairAngle, volumeFlow} from "./violinReplay";
import table from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/shell-assembly-h6.tsv?raw";
import neck from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/neck-sections.tsv?raw";
import fingerboard from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/fingerboard-sections.tsv?raw";
import seams from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/linings-sections.tsv?raw";
import tailblock from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/tail-block-sections.tsv?raw";

export type Display={arrows:boolean;wire:boolean;axes:boolean;isolate:boolean;gain:number;string:number;sample:number;frame:number;playing:boolean;coordinates?:Float32Array;
  gesture?:Gesture;layer?:Layer;digit?:number};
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
function solid(p:Part,depth?:number[]){
  const v=p.vertices.map(a=>a.clone()), ix=p.faces.slice();
  if(p.name==="bridge" || p.name==="bass-bar"){
    const n=v.length, borders=new Map<string,[number,number]>();
    if(depth&&(depth.length!==n||!depth.every(t=>t>0&&Number.isFinite(t))))
      throw Error("Invalid section depths for "+p.name);
    p.vertices.forEach((point,i)=>{
      const normal=p.name==="bridge"?new V(0,1,0):p.normals[i]!;
      const half=(depth?.[i]??p.thickness)/2;
      v[i]!.addScaledVector(normal,half);
      v.push(point.clone().addScaledVector(normal,-half));
    });
    for(let j=0;j<p.faces.length;j+=3){
      const tri=p.faces.slice(j,j+3);
      ix.push(...tri.map(i=>i+n).reverse());
      tri.forEach((a,k)=>{
        const b=tri[(k+1)%3]!, id=[Math.min(a,b),Math.max(a,b)].join("/");
        if(!borders.delete(id)) borders.set(id,[a,b]);
      });
    }
    // The face and the cut edge meet at a sharp corner. Sharing their
    // normals pulls long triangular highlights across the bridge.
    for(const [a,b] of borders.values()){
      const j=v.length;
      v.push(v[a]!,v[b]!,v[b+n]!,v[a+n]!);
      ix.push(j,j+1,j+2,j,j+2,j+3);
    }
  }
  const g=new T.BufferGeometry().setFromPoints(v);
  g.setIndex(ix);
  g.setAttribute("uv",new T.Float32BufferAttribute(v.flatMap(a=>p.name==="bridge"?
    [.5+(a.x+.45*(a.y+.106))/.057,(a.z-.012+.5*(a.y+.106))/.063]:[.5+a.z*5+a.x*3,.62+a.y*2]),2));
  g.computeVertexNormals();
  return g;
}

// Loft the measured section bounds. Cross-section profiles, peg hardware
// and tailpiece contours are illustrative where the shell ends.
function loft(rows:number[][],kind:"round"|"board"|"neck"="round"){
  const pts:T.Vector3[]=[],ix:number[]=[],uv:number[]=[];
  const steps=80;
  // One continuous U-shaped section through the pegbox. Its floor and
  // cheeks used to be separate capped solids meeting on two common planes.
  const channel=new T.CatmullRomCurve3([
    [1,.55],[.98,.89],[.90,1],[.73,.98],[.67,.88],[.62,.24],[.51,.18],[0,.16],
    [-.51,.18],[-.62,.24],[-.67,.88],[-.73,.98],[-.9,1],[-.98,.89],[-1,.55],
    [-.94,.18],[-.72,.055],[0,0],[.72,.055],[.94,.18]
  ].map(([a,b])=>new V(a,b,0)),true);
  const section=Array.from({length:steps},(_,i)=>channel.getPoint(i/steps));
  // Interpolate the measured sections, retaining the exact sample rows.
  const sections=kind==="neck"?4:1;
  for(let j=0;j<=(rows.length-1)*sections;j++){
    const k=Math.floor(j/sections),t=j/sections-k;
    const r=rows[k]!.map((v,l)=>{
      if(!t)return v;
      const next=rows[k+1]![l]!;
      const a=(next-rows[Math.max(0,k-1)]![l]!)/2;
      const b=(rows[Math.min(rows.length-1,k+2)]![l]!-v)/2;
      return l===0?T.MathUtils.lerp(v,next,t):v+(next-v)*t*t*(3-2*t)+t*(1-t)*(a*(1-t)-b*t);
    });
    const [y,x,w,low,high]=r as [number,number,number,number,number];
    const cut=kind==="neck"?T.MathUtils.smoothstep(y,217,232)*(1-T.MathUtils.smoothstep(y,280,292)):0;
    for(let i=0;i<steps;i++){
      // Align the two shoulders of the channel with the oval neck.
      const f=i/steps,u=Math.PI*(f<.7?f/.7:1+(f-.7)/.3);
      const a=T.MathUtils.lerp(Math.cos(u),section[i]!.x,cut),b=Math.sin(u);
      const z=kind==="board" ? high-(high-low)*(.65*a*a+.35*(1-Math.sign(b)*Math.sqrt(Math.abs(b)))/2)
        : low+(high-low)*T.MathUtils.lerp(.5+b/2,section[i]!.y,cut);
      pts.push(new V(x+w*a,y,z).multiplyScalar(.001));
      uv.push(.5+(x+w*a)/260,.12+y/450);
      if(j){
        const k=j*steps+i, next=j*steps+(i+1)%steps;
        ix.push(k-steps,k,next,next,next-steps,k-steps);
      }
    }
  }
  // The underside of the board is concave. A fan from one corner
  // overlaps itself. Triangulate in the section plane and give the end
  // grain its own vertices to keep its normals off the polished surface.
  for(const k of [0,pts.length-steps]){
    const rim=pts.slice(k,k+steps),base=pts.length;
    pts.push(...rim);uv.push(...uv.slice(2*k,2*(k+steps)));
    for(const tri of T.ShapeUtils.triangulateShape(rim.map(p=>new T.Vector2(p.x,p.z)),[])){
      if(k)tri.reverse();
      ix.push(...tri.map(i=>base+i));
    }
  }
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

type Setup=Pick<Meta,"nut"|"bridge"|"radii"|"hair"|"station"|"sleeve"|"material"|"room"|"source"|"platform"|"panelling"|"graduation">&{hand?:HandStudy};
async function finishPlates(){
  const pass=varnishRows();
  let start=performance.now();
  for(;;){
    const next=pass.next();
    if(next.done)return next.value;
    if(performance.now()-start>15){
      await new Promise(resolve=>setTimeout(resolve,0));
      start=performance.now();
    }
  }
}

async function violin(m:Meta|Setup){
  const group=new T.Group(),front=new T.Group(),back=new T.Group(), fittings=new T.Group();
  const structure=new T.Group();group.add(structure);
  const map=new T.Group(), stick=new T.Group(), wires=new T.Group();
  group.add(front,back,fittings,map,wires,stick);
  const parts=scan(),[spruce,maple]=await finishPlates();
  spruce.color.setHex(0xecdbcb);spruce.clearcoatRoughness=.46;
  // Use the luthier's bevels at violin scale. The input and output
  // midsurface coordinates coincide after this uniform unit conversion.
  const enlarged=parts.map(p=>({...p,vertices:p.vertices.map(v=>v.clone().multiplyScalar(2))}));
  front.scale.setScalar(.5);back.scale.setScalar(.5);
  plate(front,enlarged,true,spruce);
  const inside=plate(back,enlarged,false,maple);
  const bareMaple=bridgeMap();
  const lining=new T.MeshStandardMaterial({color:0x110906,map:bareMaple,roughness:.88,side:T.DoubleSide});
  const wall=object(back,inside.piece.geometry,lining);
  wall.position.z=.003;
  // The grain modulates the sheen of polished ebony, without tinting
  // it with the colour of the spruce plate.
  const ebony=new T.MeshPhysicalMaterial({color:0x120e0d,roughness:.66,roughnessMap:spruce.roughnessMap,
    clearcoat:.23,clearcoatRoughness:.32,side:T.DoubleSide});
  const silver=new T.MeshStandardMaterial({color:0xd4c5ad,metalness:.52,roughness:.28});
  const gold=new T.MeshStandardMaterial({color:0xf7b658,metalness:.45,roughness:.33});
  const pale=new T.MeshStandardMaterial({color:0xffebd1,map:bareMaple,roughness:.58,side:T.DoubleSide});
  const inner=new T.Group();group.add(inner);
  interior(inner,new T.MeshStandardMaterial({color:0xd5a76b,roughness:.78,side:T.DoubleSide}));
  const wooden=parts.find(p=>p.name==="bridge")!;
  const flexure=flex(wooden.vertices,wooden.faces);
  const radiation="directions" in m?rose(m):undefined;
  radiation?.group.position.set(0,-.106,.021);
  const waves=wavefront();
  if(radiation)group.add(radiation.group);
  group.add(waves.mesh);
  group.add(flexure.mesh);
  const panels:T.Vector3[]=[],indices:number[]=[];
  // Pick one actual vertex per 26 mm square on each plate. Shared seams
  // already have the area-weighted velocities of both patches.
  const probes=new Map<string,{i:number;normal:T.Vector3;v:number}>();
  // The plate midsurfaces are common. Their skins seat the rib, post,
  // bar and bridge at slightly different points in the lighter build.
  const seats:{piece:Part;mesh:T.Mesh;rest:T.Vector3[];base:T.BufferGeometry;light?:T.BufferGeometry}[]=[];
  function attach(piece:Part,material:T.Material){
    const base=solid(piece),mesh=object(structure,base,material);
    seats.push({piece,mesh,rest:piece.vertices.map(p=>p.clone()),base});
    return mesh;
  }
  for(const p of parts){
    if(p.name.startsWith("top-") || p.name.startsWith("back-")){
      const start=panels.length;
      p.vertices.forEach(({x,y},i)=>{
        const cell=[p.name.split("-")[0],Math.round(x/.026),Math.round(y/.026)].join("/");
        if(!probes.has(cell))probes.set(cell,{i:start+i,normal:p.normals[i]!,v:0});
      });
      panels.push(...p.vertices);
      indices.push(...p.faces.map(i=>i+start));
    }else if(p!==wooden)attach(p,p.name==="rib"?maple:pale);
  }
  const bridgeWood=new T.MeshStandardMaterial({map:bareMaple,roughness:.62,side:T.DoubleSide});
  const carved=attach(wooden,bridgeWood);
  if("vertices" in m&&panels.length!==m.vertices)throw Error("Plate probe order does not match the violin");
  const skin=new T.BufferGeometry().setFromPoints(panels);
  skin.setIndex(indices);
  const colors=new T.BufferAttribute(new Float32Array(3*panels.length),3);
  skin.setAttribute("color",colors);
  // Bias only the filled faces. The grid stays on the measured surface,
  // with ordinary depth testing so the far side remains hidden.
  object(map,skin,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,
    polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:2}));
  const grid=new T.LineSegments(new T.WireframeGeometry(skin),
    new T.LineBasicMaterial({color:0xdff7ff,transparent:true,opacity:.32,depthWrite:false}));
  map.add(grid);
  const speeds=new Float32Array(panels.length);
  const headstock=new T.Group(); group.add(headstock);
  object(headstock,loft(sections(neck),"neck"),maple);
  // The equivalent beam carries scroll mass. These carved volutes
  // describe the visual finish around its scanned section bounds.
  const ridge=new T.MeshPhysicalMaterial({color:0x812b0e,clearcoat:.48,roughness:.36});
  for(const sign of [-1,1]){
    const spiral=Array.from({length:130},(_,j)=>{
      const t=j/129, a=4*Math.PI*t, radius=.018-.016*t;
      return new V(.0054+sign*(.011+.011*t),.300-radius*Math.cos(a),-.030+radius*Math.sin(a));
    });
    object(headstock,new T.TubeGeometry(new T.CatmullRomCurve3(spiral),128,.0025,12,false),ridge);
    rod(headstock,new V(.0054+sign*.003,.3,-.03),new V(.0054+sign*.024,.3,-.03),.012,ridge,.0045);
    const lip=spiral.map(p=>p.clone().add(new V(sign*.00235,0,.00065)));
    object(headstock,new T.TubeGeometry(new T.CatmullRomCurve3(lip),128,.00048,8,false),pale);
  }
  object(fittings,loft(sections(fingerboard),"board"),ebony);
  object(fittings,loft([[-266,0,5,5,10],[-238,0,8,12,20],[-215,0,10,17,25],
    [-188,0,15,24,31],[-172,0,19,28,36],[-161,0,19,29,37]]),ebony);
  rod(fittings,new V(-.018,-.166,.036),new V(.018,-.166,.036),.0008,gold);
  // Tail gut, saddle, end button and four inlaid string holes.
  const tailButton=new V(.001,-.271,-.007);
  rod(fittings,new V(.001,-.26,-.007),new V(.001,-.2716,-.007),.0036,ebony,.0046);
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
    rod(headstock,new V(.005-dir*.016,y,z),shaft.clone().lerp(ferrule,.45),.0029,ebony);
    const along=(mm:number)=>shaft.clone().add(new V(dir*mm*.001,0,0));
    rod(headstock,ferrule,along(-3),.0033,ebony,.004);
    rod(headstock,along(-6.5),along(-5.8),.00365,gold,.00378);
    rod(headstock,along(-4.8),along(-4.3),.00394,gold);
    const peg=object(headstock,new T.SphereGeometry(.009,40,24),ebony);
    peg.position.copy(along(4));peg.scale.set(.94,1,.44);
    rod(headstock,along(11),along(12.6),.0028,gold,.0024);
    const eye=object(headstock,new T.SphereGeometry(.00194,24,16),pale);
    eye.position.copy(along(12.45));eye.scale.x=.44;
    const axle=new V(.005+(i-1.5)*.0045,y,z+.0031);
    rod(fittings,nuts[i]!,axle,.00031,silver);
    const coil=Array.from({length:85},(_,k)=>new V(axle.x-dir*.003*k/84,
      y+.00318*Math.sin(k*Math.PI/14),z+.00318*Math.cos(k*Math.PI/14)));
    object(headstock,new T.TubeGeometry(new T.CatmullRomCurve3(coil),84,.00043,7,false),gold);
    const tail=new V((i-1.5)*.0095,-.161,.036);
    afterlength.push(rod(fittings,tail,b,m.radii[i]!,silver));
    rod(fittings,tail.clone().lerp(b,.015),b.clone().lerp(tail,.68),.00066,new T.MeshStandardMaterial({color:[0x992713,0x472e94,0x294096,0xa27b2a][i]!}));
    const pin=object(fittings,new T.SphereGeometry(.0016),gold);pin.position.copy(tail);
    const ring=object(fittings,new T.TorusGeometry(.0021,.00036,8,32),silver);ring.position.copy(tail);
    // A continuous open wire, or at most five spans under four pads.
    // Reuse the cylinder and finish. Hidden spans cost no draw calls.
    const open=rod(wires,nuts[i]!,b,m.radii[i]!,silver);
    const spans=[open];
    for(let j=0;j<4;j++){
      const part=open.clone();
      part.visible=false;
      wires.add(part);
      spans.push(part);
    }
    return spans;
  });
  batch(headstock);batch(fittings,afterlength);batch(inner);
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
        roughness:recessed?.54:brushed?.34:polished?.18:original===pale||original===bridgeWood?.29:.21,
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
    for(const s of seats)if(s.light)(s.mesh.geometry===s.base?s.light:s.base).dispose();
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
  let installed:Setup|undefined;
  function fit(meta:Setup){
    if(installed?.material!==meta.material||installed?.graduation!==meta.graduation||!installed){
      for(const {part,original,alloy,woodGeometry,goldGeometry} of surfaces){
        part.material=meta.material?alloy:original;
        part.geometry=meta.material?goldGeometry:woodGeometry;
      }
      for(const s of seats){
        const {name,vertices}=s.piece;
        // The strain view shares these reference vertices. Keep the
        // coordinates in place through Concert / matched / gold changes.
        if(meta.graduation){
          const xyz=meta.graduation.nodes[name];
          if(xyz?.length!==3*vertices.length||!xyz.every(Number.isFinite))
            throw Error("Incomplete seating of "+name);
          vertices.forEach((v,i)=>v.set(xyz[3*i]!,xyz[3*i+2]!,-xyz[3*i+1]!));
          s.mesh.geometry=s.light??=solid(s.piece,name==="bridge"?meta.graduation.bridgeDepth:undefined);
        }else vertices.forEach((v,i)=>v.copy(s.rest[i]!));
      }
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
    ribbon(meta);
  }
  function ribbon(meta:Setup,station?:number){
    // The alloy changes bow station as well as gauge. Reconstruct all
    // four contact points and local axes exactly as cello_shell.bow_axes.
    for(let i=0;i<4;i++){
      const pt=bridge[i]!,nut=nuts[i]!;
      contact[i]!.copy(pt).lerp(nut,(station??meta.station[i]!)/pt.distanceTo(nut));
      touches[i]!.position.copy(contact[i]!);
    }
    const plane=contact.slice(1).map((p,i)=>Math.atan2(p.z-contact[i]!.z,p.x-contact[i]!.x));
    const [a,b,c]=plane as [number,number,number];
    [3*a-b,a+b,b+c,3*c-b].forEach((t,i)=>axes[i]!.set(Math.cos(t/2),0,Math.sin(t/2)));
    for(let i=1;i<4;i++){
      const dx=contact[i]!.x-contact[i-1]!.x,dz=contact[i]!.z-contact[i-1]!.z;
      // The live solver measures these offsets at the nominal station.
      if(station===undefined)arc[i]=arc[i-1]!+Math.hypot(dx,dz);
      const angle=pairAngle(dx,dz,meta.radii[i-1]!,meta.radii[i]!);
      pairs[i-1]!.set(Math.cos(angle),0,Math.sin(angle));
    }
  }
  fit(m);
  // A subpixel cylinder can miss every coverage sample at a shallow
  // angle. Resolve at least one pixel across the speaking length at
  // the focus plane. Preserve the actual radii for contact and close-ups.
  function resolveStrings(pixel:number){
    const radii=installed!.radii;
    const minimum=Math.min(.00095,pixel*.53);
    for(let i=0;i<4;i++){
      const r=Math.max(radii[i]!,minimum)/m.radii[i]!;
      for(const span of strings[i]!)span.scale.set(r,span.scale.y,r);
      // Leave clearance for the coloured silk winding.
      const tail=Math.max(radii[i]!,Math.min(.00053,minimum))/m.radii[i]!;
      afterlength[i]!.scale.set(tail,1,tail);
    }
  }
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
  const thumb="hand" in m?m.hand?.posture.thumbAt:undefined;
  const movingBow=bowModel(stick,m.hair,ebony,silver,thumb);
  batch(stick,movingBow?.movable);
  // Keep the pearl highlight in the same franken_threed scene path.
  stick.traverse(child=>{
    if(child instanceof T.Mesh&&child.material instanceof T.MeshPhysicalMaterial)
      child.material.iridescence=0;
  });
  const teal=new T.Color(0x2edbc3),amber=new T.Color(0xff8234),zero=new T.Color(0x102332);
  const player=violinist(sections(neck));
  // Thumb first, millimetres. Estimate the soft envelope from the
  // measured joint width. Only the solved pads set contact and force.
  const contours=fingernails.digits.map(nail=>{
    const r=nail.jointWidth/2;
    return {radii:[1.05*r,r,.82*r,.71*r],nail};
  });
  const perform="hand" in m&&m.hand?liveHand(m.hand):undefined;
  let dress:ReturnType<typeof seatedHands>|undefined;
  let coat:ReturnType<typeof playerTorso>|undefined;
  const focus=new V();
  const wristBasis=new T.Matrix4();
  const axisY=new V(0,1,0),direction=new V();
  function seatStrings(pose?:ReturnType<typeof player>){
    strings.forEach((spans,i)=>{
      const nut=nuts[i]!,end=bridge[i]!;
      const path=pose?stoppedPath(nut,end,i,pose):[nut,end];
      if(path.length===2&&!spans[1]!.visible)return;
      spans.forEach((span,j)=>{
        span.visible=j+1<path.length;
        if(!span.visible)return;
        const a=path[j]!,b=path[j+1]!;
        direction.subVectors(b,a);
        span.position.copy(a).lerp(b,.5);
        span.scale.y=direction.length()/nut.distanceTo(end);
        span.quaternion.setFromUnitVectors(axisY,direction.normalize());
      });
    });
  }
  let study:ReturnType<typeof player>|undefined;
  let tissue:Layer="tendons";
  function musician(view:number,layer:Layer="tendons",g?:Gesture){
    study=undefined;
    tissue=layer;
    if(view<7||!g){
      coat?.();
      if(dress){dress(undefined,layer);seatStrings()}
      return;
    }
    const pose=player(g);
    seatStrings(pose);
    // Keep the shoulder cap and cuff on the very same shoulder,
    // elbow and wrist chain as the tendon and bone views.
    dress??=seatedHands(group,contours,{fullSleeve:true,closeSkin:true},stance.up);
    dress(pose,layer);
    if(view===7&&layer!=="skin")study=pose;
    if(view===7){
      coat??=playerTorso(group,stance);
      coat(pose,layer);
    }else coat?.();
    // The player reports the hair underside at the frog. Keep the shaft
    // and the pad contact on the same tangent, including in flight.
    stick.quaternion.setFromUnitVectors(new V(-1,0,0),pose.stick);
    stick.position.copy(pose.frog).addScaledVector(pose.out,-.00048);
    if(view===8){
      // The wrist inset opens here. Keep the fingers on the cane
      // and the tendons running into the wrist in the same shot.
      focus.copy(pose.frog).addScaledVector(pose.out,.037).addScaledVector(pose.stick,.016);
      if(layer!=="skin"){
        const {back,shaft,width,forward}=wristFrame(pose.right);
        // Keep the dissection in the forearm frame through a crossing.
        // Looking straight down the cane hid the wrist behind the MCPs.
        const front=back.lerp(palm(pose.right).dorsal,.53).addScaledVector(width,.26).normalize();
        const right=shaft.negate().lerp(forward,.34).projectOnPlane(front).normalize();
        wristBasis.makeBasis(right,new V().crossVectors(front,right),front).transpose();
        focus.lerp(pose.right.wrist,.69);
      }
    }
    if(view===9)focus.copy(pose.left.digits[1]!.contact).lerp(pose.left.digits[2]!.contact,.5)
      .addScaledVector(pose.up,.019);
    return pose;
  }
  const tint=new T.Color();
  function pose(field:Field,r:Float32Array,view:number,mode:number,options:Display){
    if(!radiation)throw Error("Recorded field needs a studio assembly");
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
    lining.color.setHex(cut?0xd9bf9b:0x100806);
    front.visible=!isolated&&!cut&&!heat;back.visible=!isolated&&!heat;map.visible=heat;
    fittings.visible=!isolated&&!cut&&!heat;stick.visible=view===0||view===1||view>=7;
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
    const clearance=load?0:.0005*field.carry[at+1]!;
    const lo=Math.min(2,Math.floor(index));
    bow(index,weights[lo]!>0&&weights[lo+1]!>0,r[0]!,clearance,true);
    const body=musician(view,options.layer,options.gesture);
    const pad=body&&options.digit!==undefined?(view===9?body.left:body.right).digits[options.digit]?.contact:undefined;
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
    return {strain:result,air:radiation.reading(),pad};
  }
  function bow(index:number,pair:boolean,travel:number,clearance:number,centred:boolean,tilt=0){
    const lo=Math.min(2,Math.floor(index)),frac=index-lo;
    const pt=contact[lo]!.clone().lerp(contact[lo+1]!,frac);
    const axis=pair?pairs[lo]!:axes[lo]!.clone().lerp(axes[lo+1]!,frac).normalize();
    // Bring the underside of the ribbon to the wire surface.
    const normal=new V(-axis.z,0,axis.x);
    let surface=-Infinity;
    for(let i=0;i<4;i++)surface=Math.max(surface,normal.dot(contact[i]!)+installed!.radii[i]!);
    const underside=.00075-.00021-.00006;
    pt.addScaledVector(normal,surface-normal.dot(pt)-underside+clearance);
    // The bow points along -X from the grip. Pitch it up towards the
    // tip while keeping the measured height over the active string.
    if(tilt)axis.multiplyScalar(Math.cos(tilt)).addScaledVector(normal,-Math.sin(tilt));
    stick.quaternion.setFromUnitVectors(new V(1,0,0),axis);
    // The studio and the shared live arm report travel at bridge
    // centre. Only Independent measures at the individual string.
    const offset=centred?arc[3]!/2-T.MathUtils.lerp(arc[lo]!,arc[lo+1]!,frac):0;
    stick.position.copy(pt).addScaledVector(axis,travel+offset);
  }
  function live(p:Float32Array,lane:number,stops:number,shared:boolean,view:number,layer:Layer,digit?:number){
    map.visible=inner.visible=flexure.mesh.visible=false;
    const k=7*lane,index=shared?T.MathUtils.clamp(p[33]!,0,3):lane;
    const mask=shared?p[34]!:p[k+2]!>0?1<<lane:0;
    // Place the bow from the arm command. Mark only strings that
    // actually pressed back during the audio block.
    const touched=shared?p[78]!:p[78]!&(1<<lane);
    ribbon(m,p[k+4]!);
    const flight=shared&&p[83]!>0;
    const tilt=flight?p[81]!:0;
    const height=flight?tilt*(p[83]!-(thumb??0)):(mask?0:.004);
    movingBow?.flex(p[82]!,flight?p[83]!:0,tilt,p[80]!);
    bow(index,!!(mask&(mask>>1)),p[k+3]!,height,shared,tilt);
    const body=musician(view,layer,shared&&view>=7?perform?.(p):undefined);
    for(let i=0;i<4;i++){
      flow[i]!.arrow.visible=false;
      touches[i]!.visible=view<7&&!!(touched&(1<<i));
      markers[i]!.visible=view<7&&!!(stops&(1<<i));
      markers[i]!.position.copy(bridge[i]!).lerp(nuts[i]!,p[7*i]!);
    }
    if(body&&digit!==undefined)return (view===9?body.left:body.right).digits[digit]?.contact;
  }
  const centre=(name:string)=>{const p=parts.find(p=>p.name===name)!.vertices;
    return p.reduce((a,b)=>a.add(b),new V()).divideScalar(p.length)};
  return {group,pose,live,release,resolveStrings,strings,study:()=>study,tissue:()=>tissue,flexure,bridge,contact,markers,focus,wristBasis,post:centre("soundpost"),
    bar:centre("bass-bar"),radiation,axes,panels,probes};
}

type CanvasRenderer=Pick<T.WebGLRenderer,"setDrawingBufferSize"|"render"|"dispose"|"shadowMap">;
type GPU=CanvasRenderer & {init():Promise<void>;renderAsync(s:T.Scene,c:T.Camera):Promise<void>;onDeviceLost:()=>void;
  backend:{device:GPUDevice};toneMappingExposure:number;
  info:{f3d:{visualPreset:{name:string;internalReversedZ:boolean;specularAA:string;gi?:{capturedProbes:number;probeCount:number;state:string}};
    idle?:{reason:string;samples:number};sessionDiagnostics?:{renderer?:{visualPasses:number;bentNormalActive:boolean}}}}};
type RendererAPI={createWebGPURendererClass(t:typeof import("three/webgpu"),opt:object):new(opt:object)=>GPU};
const [load]=Object.values(import.meta.glob<RendererAPI>("../../../../franken_threed/tools/ingest/three_renderer.mjs"));

function auditorium(meta:Meta|Setup){
  const {room:size,source,platform}=meta;
  const room=platform?hallStage({size,source,platform,panelling:meta.panelling??0}):recitalStage({size,source});
  // The bakes never change. CanvasTexture tells the renderer to expect
  // new pixels every frame and prevents still-camera refinement.
  const bakes=new Map<T.CanvasTexture,T.Texture>();
  for(const p of room.children)if(p instanceof T.Mesh&&p.material.map instanceof T.CanvasTexture){
    const original=p.material.map;
    if(!bakes.has(original)){
      // Soften only the distant walls. Reduce by powers of two so even
      // browsers without canvas filters integrate the fine timber slats.
      // The floor keeps its grain, and the instrument stays in focus
      // from the wide shot down to individual strings.
      let pixels=original.image;
      if(!p.receiveShadow){
        while(pixels.width>64){
          const half=document.createElement("canvas");
          half.width=pixels.width/2;half.height=pixels.height/2;
          half.getContext("2d")!.drawImage(pixels,0,0,half.width,half.height);
          pixels=half;
        }
      }
      const bake=new T.Texture(pixels);
      bake.colorSpace=original.colorSpace;bake.anisotropy=original.anisotropy;
      bake.wrapS=original.wrapS;bake.wrapT=original.wrapT;bake.repeat.copy(original.repeat);
      bake.needsUpdate=true;bakes.set(original,bake);
    }
    p.material.map=bakes.get(original);
    if(!p.receiveShadow)p.material.color.setHex(0x827e86);
  }
  if(platform){batch(room);return room}   // with its own ceiling and seats
  const [width,length,height]=size,[sx,sy,sz]=source;
  const ceiling=object(room,new T.PlaneGeometry(width,length),new T.MeshBasicMaterial({color:0x101622}));
  ceiling.position.set(width/2-sx!,height-sz!,length/2-sy!);
  ceiling.rotation.x=Math.PI/2;ceiling.castShadow=false;
  batch(room);
  return room;
}

export async function start(canvas:HTMLCanvasElement,meta:Meta|Setup,status:HTMLElement,refresh:()=>void){
  const interactive=!("vertices" in meta);
  const portable=matchMedia("(pointer: coarse)").matches;
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const requestAdapter=()=>gpu?.requestAdapter().catch(()=>null);
  // Keep both performances in one graphics context on iOS. Cinematic
  // rendering holds a second canvas, film history and its own shadow
  // passes alongside Safari's media buffers or the real-time solver.
  const compact=portable&&navigator.vendor.startsWith("Apple");
  const studioLabel="FrankenThreeD · WebGPU · Cinematic";
  const choice=recitalRenderer(canvas,status,!!(!compact&&gpu&&load),studioLabel);
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(32,1,.006,28);
  const {group,pose,live,release,resolveStrings,strings,study,tissue,flexure,bridge,contact,markers,focus:hand,wristBasis,post,bar,radiation,axes,panels,probes}=await violin(meta);scene.add(group);
  const insets=handStudies(canvas,scene,group,strings);
  // Neither hand camera nor the anatomical view sees the hall. Don't
  // paint its large floor and wall textures until they enter the shot.
  let room:T.Group|undefined;
  const hud=document.querySelector<HTMLCanvasElement>("#hud")!;
  const miniature=document.querySelector<HTMLCanvasElement>("#miniature")?.getContext("2d");
  const ctx=hud?.getContext("2d");
  const history=new Float64Array(145);
  const sky=new T.HemisphereLight(0xd8edff,0xf4b683,.52);scene.add(sky);
  let key!:T.DirectionalLight;
  for(const [x,y,z,color,power] of [[-.6,.55,.65,0xffebd4,3],[.6,.1,.35,0xb8d9ff,1.13],[0,.4,-.6,0xffd498,3.6]] as const){
    const light=new T.DirectionalLight(color,power);light.position.set(x,y,z);
    if(x<0){
      key=light;
      light.castShadow=true;
      Object.assign(light.shadow.camera,{left:-.43,right:.43,top:.43,bottom:-.43,near:.01,far:2});
      light.shadow.mapSize.setScalar(portable?1024:2048);light.shadow.bias=-.00008;
      light.shadow.normalBias=.00024;
    }
    scene.add(light);
  }
  const controls=new OrbitControls(camera,canvas);
  // OrbitControls sets an inline touch-action:none. That also blocks
  // page scrolling when a thumb starts on the instrument. Let Safari
  // claim vertical pans. Horizontal drags still turn the instrument.
  if(portable)canvas.style.touchAction="pan-y";
  controls.minDistance=.024;controls.maxDistance=2.3;
  controls.zoomToCursor=true;
  let renderer:CanvasRenderer, cinematic:GPU|undefined;
  let present:ReturnType<typeof film>|undefined;
  let source:HTMLCanvasElement|undefined,webgl:T.WebGLRenderer|undefined;
  let busy=false,queued=false,poseWaiting=false,current=-1,dead=false,still=0,pending=0,recovering=false;
  const glShadow=key.shadow,studioShadow=glShadow.clone();
  let native:GPU|undefined,environment:T.DataTexture|undefined;
  let submitted:Promise<unknown>|undefined;
  let displayHeight=0,revision=0;
  // The displayed transform and take define the filter history. A seek,
  // camera cut or material change must never inherit the previous image.
  const lastCamera=new T.Matrix4();
  let lastMs=-1,timeMs=0,lastTake:Setup|undefined,take=meta,lastView=-1,playing=false;
  let objects=0;
  scene.traverse(child=>{if(child instanceof T.Mesh||child instanceof T.Line)objects++});
  // Size per-pipeline storage from the entire scene, counting even
  // mutually exclusive objects. Keep room for back faces and passes.
  const planes=meta.platform?16:6;
  const capacity=2**Math.ceil(Math.log2(2*(objects+3+planes))); // three dynamic anatomy surfaces and the room
  canvas.dataset.drawBudget=objects+"/"+capacity;
  async function install(){
    const adapter=await requestAdapter();
    if(!adapter)throw Error("No WebGPU adapter");
    const [api,web]=await program(()=>Promise.all([load!(),import("three/webgpu")]));
    // An explicit equirectangular environment selects the native node
    // route for the whole scene, bypassing projection jitter and probe GI.
    // Use the renderer's own area reflections. Keep close studies in focus.
    const Cinema=api.createWebGPURendererClass(web,{visualPreset:"cinematic",visualStaging:"none",
      autoIbl:"studio-softbox",agxLook:"punchy",idleRefine:true,idleMaxSamples:24,maxDraws:capacity,
      firstAdapter:{gpu,adapter}});
    const input=document.createElement("canvas");
    const device=new Cinema({canvas:input,alpha:true,antialias:true});
    device.toneMappingExposure=.90;
    try{await device.init()}catch(e){device.dispose();throw e}
    if(dead){device.dispose();return}
    // Claim the visible canvas only after a successful first frame.
    // WebKit can offer an adapter that fails at device or pipeline creation.
    source=input;
    present=undefined;
    device.shadowMap.enabled=true;
    device.shadowMap.type=T.PCFShadowMap;
    device.onDeviceLost=()=>{if(!dead&&native===device)fallbackStage("Graphics device lost")};
    native=device;
  }
  // The studio lifts the hall's dim walls. WebGL's tone curve takes them to
  // black, so give it brighter paint and a veil that starts behind the player.
  // The plaster of the recital's hall is light enough as it is.
  function lightHall(){
    scene.fog=cinematic?null:new T.Fog(0x1d2742,2.5,9);
    const paint=cinematic?new T.Color(0x827e86):meta.platform?new T.Color(.62,.56,.55):new T.Color(2.6,1.75,.95);
    room?.traverse(p=>{
      if(p instanceof T.Mesh&&p.material.isMeshBasicMaterial&&p.material.map)p.material.color.copy(paint);
    });
  }
  function activate(studio:boolean){
    cancelAnimationFrame(pending);still=0;lastMs=-1;
    cinematic=studio?native:undefined;
    renderer=cinematic??webgl!;
    key.shadow=studio?studioShadow:glShadow;
    camera.coordinateSystem=key.shadow.camera.coordinateSystem=
      studio?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem;
    key.shadow.camera.updateProjectionMatrix();
    // The studio has its own filtered probes. The fast path lights the
    // varnish from the gallery without blowing out the ivory and tendon.
    scene.environment=studio?null:(environment??=galleryLight());
    scene.environmentIntensity=studio?1:.27;
    lightHall();
    if(!studio){
      for(const k of ["preset","lighting","samples","idle"])delete canvas.dataset[k];
      status.textContent=compact?"WebGL · Mobile":"WebGL 2 · Fast";
    }
    if(current>=0){resize(false);refresh();}
  }
  function fallbackStage(error:unknown){
    console.warn("Violin Cinematic unavailable",error);choice.unavailable();
    const failed=native;native=source=present=undefined;
    if(webgl)activate(false);
    else status.textContent="Unable to restore 3D. Audio and probes remain active.";
    failed?.dispose();
  }
  try{
    webgl=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:"high-performance"});
    webgl.toneMapping=T.ACESFilmicToneMapping;
    // One shadow map serves the insets and the main view of a frame. Turning
    // shadows off for the insets would compile shared materials without them.
    webgl.shadowMap.enabled=true;webgl.shadowMap.autoUpdate=false;
    webgl.shadowMap.type=T.PCFShadowMap;
    webgl.outputColorSpace=T.SRGBColorSpace;webgl.toneMappingExposure=.74;
  }catch(e){if(!gpu||!load)throw e;}
  if(!webgl)await install();
  activate(!webgl);
  if(webgl)choice.bind(async studio=>{
    try{
      if(studio&&!native)await install();
      if(!studio&&submitted){
        recovering=true;
        try{await submitted;}finally{recovering=false;}
      }
      if(!dead)activate(studio);
    }catch(e){fallbackStage(e);}
  });
  let drawOverlay=()=>{};
  async function draw(refine=false){
    if(dead||recovering||!displayHeight||current<0)return;
    if(!refine){
      revision++;
      still=0;cancelAnimationFrame(pending);
      // The HUD and the force meters describe the same probe. Draw
      // both in this frame even if WebGPU is finishing an older pose.
      group.updateWorldMatrix(true,false);
      camera.updateMatrixWorld();
      // Fit the shadow cascades to the specimen in the analytical views.
      // Otherwise the smallest cascade covers metres of empty auditorium.
      const distance=camera.position.length();
      const far=room?.visible?(meta.platform?48:28):distance+.9;
      const near=Math.max(.004,distance-.9);
      if(camera.near!==near||camera.far!==far){
        camera.near=near;camera.far=far;camera.updateProjectionMatrix();
      }
      if(study())resolveStrings(0);
      if(webgl)webgl.shadowMap.needsUpdate=!cinematic;
      key.castShadow=!cinematic; // the studio's shadow map is not WebGL's
      insets.draw(study(),tissue(),webgl);
      key.castShadow=true;
      resolveStrings(2*controls.getDistance()/(camera.projectionMatrix.elements[5]*displayHeight));
      drawOverlay();
    }
    if(busy){queued=true;return}
    busy=true;
    try{
      if(cinematic){
        const device=cinematic,frame=revision;
        await (submitted=device.renderAsync(scene,camera));
        if(device!==cinematic||recovering||dead)return;
        present??=film(device.backend.device,source!,choice.film);
        const {idle,visualPreset,sessionDiagnostics}=device.info.f3d;
        if(frame!==revision)return;
        // Average the jittered exposures of a still. During normal playback
        // only the shaded views use the clipped, motion-rejecting filter.
        // A force or strain sample must never blend with another instant.
        // Allow two frames at 60 Hz with headroom for the worklet.
        const continuous=playing&&(current===0||current===1||current===5||current>=7)&&lastView===current&&
          lastTake===take&&lastMs>=0&&timeMs>lastMs&&timeMs-lastMs<=50&&
          lastCamera.equals(camera.matrixWorld);
        if(idle?.reason!=="converged-reuse")
          present!(refine?"refine":continuous?"orbit":"fresh");
        lastCamera.copy(camera.matrixWorld);
        lastMs=timeMs;lastTake=take;lastView=current;
        if(visualPreset.name!=="cinematic")throw Error("Cinematic renderer unavailable");
        if(status.textContent!==studioLabel)status.textContent=studioLabel;
        canvas.dataset.preset=visualPreset.name;
        canvas.dataset.idle=idle?.reason??"unavailable";
        canvas.dataset.samples=String(idle?.samples??0);
        const gi=visualPreset.gi;
        if(gi)canvas.dataset.lighting=gi.state+" "+gi.capturedProbes+"/"+gi.probeCount;
        const pipeline=sessionDiagnostics?.renderer;
        if(pipeline)status.title=[status.getAttribute("aria-label"),pipeline.visualPasses+" passes",visualPreset.internalReversedZ?"Reversed Z":"",
          visualPreset.specularAA==="kaplanyan-hill"?"Specular AA":"",pipeline.bentNormalActive?"Bent normals":"",
          canvas.dataset.lighting,idle?.reason].filter(Boolean).join(" · ");
        // Each frame captures only a small batch of lighting probes.
        // Allow one per frame plus settling and still accumulation.
        // Stop on convergence, a hidden scene, or the finite budget.
        if(!playing&&!queued&&idle&&idle.reason!=="converged-reuse"&&still++<(gi?.probeCount??256)+64)
          pending=requestAnimationFrame(()=>{
            if(!document.hidden&&canvas.checkVisibility({visibilityProperty:true}))void draw(true);
          });
      }else renderer.render(scene,camera);
      choice.show(!!cinematic);
      if(canvas.dataset.renderer!==status.textContent)canvas.dataset.renderer=status.textContent!;
      if(!canvas.dataset.ready)canvas.dataset.ready="yes";
    }catch(e){
      if(cinematic&&!dead)fallbackStage(e);
      else{status.textContent="3D render failed. Reload to retry.";console.error(e)}
    }
    finally{
      busy=false;
      if(queued){queued=false;void draw()}
      if(poseWaiting){poseWaiting=false;refresh()}
    }
  }
  let thumbSide=false,dissection=false,wristStudy=false;
  function reset(view=current,focus=""){
    current=view;
    const close=view===1, portrait=view===0, narrow=camera.aspect<1.23;
    const hall=portrait||view===5;
    if(hall&&!room){room=auditorium(meta);scene.add(room);lightHall()}
    if(room)room.visible=hall;
    group.rotation.set(0,0,portrait?(narrow?-.66:-1.03):view===4?0:view===5?-Math.PI/2:close?-.15:-.49);
    controls.target.set(0,portrait?-.021:close?-.08:-.09,close?.046:.013).applyEuler(group.rotation);
    let size=portrait?(narrow?Math.max(.64,.54/camera.aspect):Math.max(.43,.729/camera.aspect)):close?.112:.464;
    let direction=portrait?new V(-.07,-.39,1):close?new V(.58,-.70,.86):new V(-.24,-.27,1);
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
    if(view===7){
      // Frame the entire stroke, including the tip at the E-string
      // frog and the right elbow at full extension on G. The swept
      // envelope is wider than the instrument. Keep the camera fixed
      // through crossings so the violin stays still under the hands.
      // The live arm starts near the frog on G. Look over the hand
      // there so the bow clears the cheek and the top plate stays visible.
      // In dissection look down on the bridge so the bow on G
      // projects across the fingerboard instead of along its edge.
      const up=(dissection?new V(-.2038,-.4831,.8515):interactive?new V(-.2584,-.5274,.8094):new V(-.28,-.21,.93)).normalize();
      const front=(dissection?new V(.511,.6894,.5134):interactive?new V(.3743,.7178,.5871):new V(.52,.6,.805)).projectOnPlane(up).normalize();
      const side=new V().crossVectors(up,front);
      group.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(side,up,front).transpose());
      if(interactive&&!dissection){
        controls.target.set(.077,-.164,-.001);
        size=Math.max(.861,1.41/camera.aspect);
      }else{
        controls.target.set(.094,-.168,-.007);
        size=Math.max(.961,1.39/camera.aspect);
      }
      controls.target.applyEuler(group.rotation);
      // Let the frame of a tall stage cut the coat, not its own lower edge.
      if(interactive&&!dissection&&narrow)controls.target.y+=.09;
      if(dissection){
        const side=camera.aspect>1.35;
        insets.layout(side);
        // Keep one consistent sweep through the phrase. Wide stages
        // put the close views beside it, tall ones under the scroll.
        size=side?Math.max(.945,1.93/camera.aspect):Math.max(1.49,1.25/camera.aspect);
        const phone=!side&&canvas.clientWidth<600;
        if(phone)size=Math.max(1.30,1.23/camera.aspect);
        if(side){
          controls.target.x+=size*camera.aspect*.154;
        }else{
          // On a phone the bow tip passes beside the column of zoom buttons.
          controls.target.x+=phone&&!interactive?.05:.005;
          controls.target.y-=size*(phone?.174:interactive?.183:.202);
        }
      }
      direction=new V(0,0,1);
    }
    if(view===8||view===9){
      group.rotation.z=view===8?3.24:-1.14;
      if(wristStudy&&!thumbSide)group.quaternion.setFromRotationMatrix(wristBasis);
      controls.target.copy(hand).applyEuler(group.rotation);
      size=wristStudy?Math.max(.211,.277/camera.aspect):Math.max(view===8?.184:.157,.197/camera.aspect);
      // Look along the cane far enough to see the curl around the stick.
      direction=thumbSide ? (view===8?new V(-.89,.31,-1.02):new V(-.38,.84,-.75))
        : view===8?new V(.77,-.45,.45):new V(-.36,.62,1.12);
      if(wristStudy&&!thumbSide)direction.set(0,0,1);
    }
    if(focus){
      const scroll=focus==="scroll",side=focus==="side";
      size=scroll?.165:side?.42:.45;
      controls.target.set(0,scroll?.252:-.09,scroll?-.014:.008).applyEuler(group.rotation);
      direction=scroll?new V(-1,.25,.52):side?new V(-.79,.42,.24):new V(.18,.12,-1);
    }
    if(camera.aspect<.84&&view===2)size=.50;
    const distance=size/.574;
    controls.maxDistance=Math.max(2.3,distance);
    camera.position.copy(controls.target).addScaledVector(direction.normalize(),distance);
    if(!controls.update())void draw();
  }
  function follow(view:number,digit?:number){
    // Look under the stick or neck when the player asks for the
    // opposing thumb. Keep a manual orbit through subsequent notes.
    const underside=(view===8||view===9)&&digit===4;
    const wrist=view===8&&tissue()!=="skin";
    if(current!==view||thumbSide!==underside||dissection!==!!study()||wristStudy!==wrist){
      thumbSide=underside;dissection=!!study();wristStudy=wrist;reset(view);return;
    }
    if(view===8||view===9){
      // Follow without disturbing the chosen orbit or magnification.
      if(wristStudy&&!thumbSide)group.quaternion.setFromRotationMatrix(wristBasis);
      const centre=hand.clone().applyEuler(group.rotation);
      camera.position.add(centre).sub(controls.target);
      controls.target.copy(centre);
      if(controls.update())return;
    }
    void draw();
  }
  function resize(reframe=true){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w || !h)return;
    const dpr=Math.max(1,window.devicePixelRatio);
    // A 3x phone otherwise asks for 6x shading on every HDR, depth and
    // history target. Bound the total through rotation and fullscreen.
    const budget=portable?900000:w<600?3100000:5100000;
    const density=Math.min(portable?2.5:cinematic?Math.max(3,2*dpr):Math.max(2,dpr),
      Math.sqrt(budget/(w*h)),4096/Math.max(w,h));
    lastMs=-1;
    displayHeight=Math.round(h*Math.min(dpr,density));
    if(cinematic){
      choice.film.width=Math.round(w*Math.min(dpr,density));
      choice.film.height=displayHeight;
    }
    renderer.setDrawingBufferSize(w,h,density);
    canvas.dataset.buffer=Math.floor(w*density)+"×"+Math.floor(h*density);
    // CSS downsamples the HUD with a bilinear filter. Keep it to two
    // texels per display pixel to avoid skipping fine strokes at 1×.
    const overlayDensity=Math.min(2*dpr,density);
    if(hud&&ctx){
      hud.width=Math.round(w*overlayDensity);hud.height=Math.round(h*overlayDensity);
      ctx.setTransform(hud.width/w,0,0,hud.height/h,0,0);
      ctx.lineJoin=ctx.lineCap="round";
    }
    camera.aspect=w/h;camera.updateProjectionMatrix();
    if(reframe&&current>=0)reset();
  }
  controls.addEventListener("change",()=>void draw());
  // ResizeObserver sends an initial size. A second synchronous resize
  // would allocate two sets of full-resolution render targets.
  const observer=new ResizeObserver(()=>resize());observer.observe(canvas);
  function project(p:T.Vector3){
    const q=p.clone().applyMatrix4(group.matrixWorld).project(camera);
    return [(1+q.x)*canvas.clientWidth/2,(1-q.y)*canvas.clientHeight/2] as const;
  }
  function markPad(ctx:CanvasRenderingContext2D,pad?:T.Vector3){
    ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
    if(!pad)return;
    const [x,y]=project(pad);
    ctx.save();ctx.beginPath();ctx.arc(x,y,8,0,2*Math.PI);
    ctx.strokeStyle="#0a1317bf";ctx.lineWidth=4;ctx.stroke();
    ctx.strokeStyle="#ffe1a0";ctx.lineWidth=2;ctx.stroke();ctx.restore();
  }
  function overlay(ctx:CanvasRenderingContext2D,field:Field,r:Float32Array,opt:Display,mode:number,pad?:T.Vector3){
    if(!radiation)return;
    if(current>=7)return markPad(ctx,pad);
    const w=canvas.clientWidth,h=canvas.clientHeight;
    ctx.clearRect(0,0,w,h);
    if(!opt.arrows&&current<4&&current!==2)return;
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
    // From the back, neither contact is visible through the plates.
    if(camera.position.z<0)return;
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
    if(!Number.isFinite(across))return;
    callout(bridge[k]!,names[k]+" · "+Math.hypot(across,down).toFixed(2)+" N","Bridge load","#ffd080",true,h-86);
    // Plot the signed reaction on a linear scale. Leave gaps for missing pages.
    const width=Math.min(202,Math.floor(w*.44)),left=w-12-width,top=h-163;
    const cycle=field.scope.cycle;
    let peak=.5;
    for(let j=0;j<history.length;j++){
      const v=field.scope.read(opt.sample-j*(cycle?4:1),k+1);
      history[j]=v;
      if(Number.isFinite(v))peak=Math.max(peak,Math.abs(v));
    }
    ctx.fillStyle="#091119e8";ctx.beginPath();ctx.roundRect(left,top,width,52,7);ctx.fill();
    ctx.fillStyle="#f7ddab";ctx.font="11px 'JetBrains Mono',monospace";
    ctx.fillText("Sideways · "+(cycle?6:24)+" ms",left+9,top+14);
    ctx.fillStyle="#ffecbc52";ctx.fillRect(left+9,top+32,width-18,1);
    ctx.strokeStyle="#ffda91";ctx.lineWidth=1.25;ctx.beginPath();
    let connected=false;
    for(let j=history.length-1;j>=0;j--){
      const v=history[j]!;
      if(!Number.isFinite(v)){connected=false;continue}
      const u=left+9+(1-j/(history.length-1))*(width-18),y=top+32-13*v/peak;
      if(connected)ctx.lineTo(u,y);else ctx.moveTo(u,y);
      connected=true;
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
  canvas.addEventListener("webglcontextrestored",()=>{dead=false;activate(!!cinematic);});
  return {reset,history:flexure.history,pinPeak:flexure.pinPeak,zoom(factor:number){
    const d=camera.position.clone().sub(controls.target);
    camera.position.copy(controls.target).add(d.setLength(T.MathUtils.clamp(d.length()*factor,controls.minDistance,controls.maxDistance)));
    controls.update();
  },dispose(){
    dead=true;cancelAnimationFrame(pending);observer.disconnect();controls.dispose();
    choice.bind(undefined);choice.show(false);
    native?.dispose();webgl?.dispose();studioShadow.dispose();glShadow.dispose();
    insets.dispose();release();environment?.dispose();
    scene.traverse(child=>{if(child instanceof T.Mesh||child instanceof T.Line){
      child.geometry.dispose();
      for(const mat of [child.material].flat()){mat.map?.dispose();mat.dispose()}
    }});
  },play(p:Float32Array,lane:number,stops:number,shared:boolean,view:number,layer:Layer="tendons",digit?:number){
    if(!interactive||dead||recovering||document.hidden)return;
    // Poses can arrive faster than the first GPU pipeline compiles.
    // Let this same-camera frame reach the screen, then read the newest
    // pose. Camera cuts still invalidate a frame from the old view.
    if(busy&&view===current){poseWaiting=true;return}
    timeMs=performance.now();playing=true;
    const pad=live(p,lane,stops,shared,view,layer,digit);
    if(hud)hud.hidden=!pad;
    drawOverlay=()=>{if(ctx&&pad)markPad(ctx,pad)};
    follow(view,digit);
  },show(field:Field,r:Float32Array,view:number,mode:number,opt:Display){
    timeMs=opt.sample/6;take=field.meta;playing=opt.playing;
    const material=field.meta.material??"wood";
    if(canvas.dataset.material!==material)canvas.dataset.material=material;
    const result=pose(field,r,view,mode,opt);
    if(miniature&&(view===0||view===1))flexure.thumbnail(miniature);
    drawOverlay=()=>{if(ctx)overlay(ctx,field,r,opt,mode,result.pad)};
    follow(view,opt.digit);
    return result;
  }};
}
