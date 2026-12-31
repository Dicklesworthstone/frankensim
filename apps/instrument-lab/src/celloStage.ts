import * as T from "three";
import {film,recitalRenderer,sample,stillSamples} from "./recitalRenderer";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import shell from "../../../data/instruments/geometry/cello-castelbarco-1697-shell/shell-assembly-h12.5-outline-r24-corners-bridge-bem.tsv?raw";
import assembly from "../../../data/instruments/geometry/cello-castelbarco-1697-shell/cello-quartet.assembly?raw";
import type { Stroke } from "./celloTrace";
import type { PerformanceFrame } from "./celloPrelude";
import type { Digit, Gesture } from "./celloPlayer";
import { anatomy, type Posture } from "./celloAnatomy";
/** A string held aside: how far from the bridge (m) and by how much. */
type Drawn={at:number;by:T.Vector3}|undefined;
import { seatedHands, type Layer } from "./celloHands";
import { behindPlayer, cellist, STAND, UPRIGHT } from "./celloSeat";
import { alongGrain, plateVelocity, type PlateModes, type Air } from "./celloAcoustics";
import { radiation, fieldMap, modalSkin, bridgePixels, bridgeVectors } from "./celloRadiation";
import { bowModel, breath, bridgeMap, plate, varnishes } from "./luthier";
import { hallStage, roomStage, type Hall, type Room } from "./hallStage";
import { fairPlate, meshedPlate } from "./meshedPlate";
import { forcePlate, forceRibbon, type ForceSample } from "./forcePlate";
export type Inspection = {
  gesture?:Gesture;
  tracked?:Digit;
  signal:ForceSample;
  edge?:number;
  shares?:number[];
  /** The string that bears most of the hair's force, C to A as 1 to 4. */
  bearing?:number;
  links:number[]; index:number; time:number; live:boolean; pair:boolean;
  modes?:PlateModes; solo?:number; glyphs?:boolean;
  moment?:Float64Array; mean?:number[]; rise?:number[]; bridgeSide?:boolean;
};
type Instrument = Pick<Stroke,"spans"|"bowStation"|"rate"> & {
  room?:Hall|Room;
  /** Height of the origin above the floor when no hall is named. */
  stand?:number;
  material?:string;
  bowDistance?:number;
  ribbon?:boolean;
  /** Where a bow in flight turns in the hand, in m from the frog's end of
   * the hair. Its stick then bends and its hair gives way. */
  thumb?:number;
  nut?:[number,number,number][];
  weight?:{string:number; distance:number; mass:number};
};

const v = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
type Part = { name: string; thickness: number; taper?: number[]; vertices: T.Vector3[]; normals: T.Vector3[]; faces: number[] };
const thicknessAt = (p: Part) => (node: number) => p.taper?.[node] ?? p.thickness;

// Use the same midsurfaces, holes and projected bridge landmarks as assemble-shell.
// The rotation from specimen XYZ to screen coordinates is (X, Z, -Y).
function parts(): Part[] {
  const result: Part[] = [];
  // One thickness per node, for a part that is not a uniform sheet.
  const tapers = new Map<string, number[]>();
  const taper = "nodal_thickness_mm_";
  for (const row of shell.split("\n")) {
    const [kind, a, b, c, d, e, f] = row.split("\t");
    if (kind === "meta" && a!.startsWith(taper))
      tapers.set(a!.slice(taper.length), b!.trim().split(" ").map(t => Number(t) / 1000));
    if (kind === "component")
      result.push({ name: a!, thickness: Number(c), vertices: [], normals: [], faces: [] });
    const part = result.at(-1)!;
    if (kind === "node") {
      part.vertices.push(v(Number(a), Number(c), -Number(b)));
      part.normals.push(v(Number(d), Number(f), -Number(e)).normalize());
    }
    if (kind === "tri") part.faces.push(Number(a), Number(b), Number(c));
  }
  for (const part of result) {
    part.taper = tapers.get(part.name);
    if (part.taper && part.taper.length !== part.vertices.length)
      throw new Error(part.name + " has a thickness for " + part.taper.length + " of " + part.vertices.length + " nodes");
  }
  return result;
}

function surface(p: Part, nodeIds?:number[]) {
  const geometry = new T.BufferGeometry();
  const positions: number[] = [], uv: number[] = [];
  const vertex = (pt: T.Vector3) => {
    positions.push(pt.x, pt.y, pt.z);
    // On the ribs the growth rings run around the bouts. Use depth
    // across the strip so the grain continues over its curved surface.
    if (p.name==="rib") uv.push(.64+pt.z*2, .6+pt.y+.16*pt.x);
    else uv.push(pt.x * 2 + .5, pt.y + .6);
  };
  p.vertices.forEach(vertex);
  const faces = [...p.faces];
  // The bridge and bass bar are midsurfaces in the shell study.
  // Close both edges at the card thickness for a view along the grain.
  if (p.name === "bridge" || p.name === "bass-bar") {
    const n = p.vertices.length;
    p.vertices.forEach((pt, i) => {
      const normal=p.name==="bridge" ? v(0,1,0) : p.normals[i]!;
      const half=thicknessAt(p)(i)/2;
      pt.clone().addScaledVector(normal,half).toArray(positions,3*i);
      vertex(pt.clone().addScaledVector(normal,-half));
    });
    const edges = new Map<number, [number, number]>();
    for (let k = 0; k < p.faces.length; k += 3) {
      const [a, b, c] = p.faces.slice(k, k + 3) as [number, number, number];
      faces.push(c + n, b + n, a + n);
      for (const [i, j] of [[a,b], [b,c], [c,a]] as const) {
        const key = Math.min(i,j) * n + Math.max(i,j);
        if (edges.has(key)) edges.delete(key);
        else edges.set(key, [i,j]);
      }
    }
    for (const [i,j] of edges.values()) faces.push(i,j,i+n, i+n,j,j+n);
  }
  geometry.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
  geometry.setIndex(faces);
  if(nodeIds) for(const i of faces)nodeIds.push(i%p.vertices.length);
  if (p.name === "bridge" || p.name === "bass-bar") return flat(geometry);
  geometry.setAttribute("normal", new T.Float32BufferAttribute(p.normals.flatMap(n => n.toArray()), 3));
  return geometry;
}

function flat(g: T.BufferGeometry) {
  const triangles = g.toNonIndexed();
  triangles.computeVertexNormals();
  return triangles;
}

// Linear radiance seen by the varnish and metal. Construct the
// barred panels on planes so the bars remain straight in reflection.
// Every panel has the colour of the hall's lamps: gold turns green
// under daylight. Bake the low-frequency floor bounce into the probe.
export function studioLights(metal:boolean) {
  const width=1024, height=512;
  const data=new Uint16Array(width*height*4);
  const phi=Float64Array.from({length:width},(_,x)=>((x+.5)/width-.5)*Math.PI*2);
  const lat=Float64Array.from({length:height},(_,y)=>((y+.5)/height-.5)*Math.PI);
  const reflection=phi.map(a=>.14+.43*(.5+.5*Math.cos(a-2.6))**4);
  function box(u:number,v:number,w:number,h:number){
    const az=phi.map(a=>Math.exp(-(((a-u)/w)**8)));
    const el=lat.map(b=>Math.exp(-(((b-v)/h)**8)));
    return (x:number,y:number)=>az[x]!*el[y]!;
  }
  // A planar window is not separable. Precompute which columns face
  // the glass, but project every transom at the actual ray distance.
  function window(centre:number,w:number,h:number){
    const distances=phi.map(a=>Math.cos(a-centre)),shade=new Float64Array(width);
    const frames=phi.map((a,x)=>{
      const u=Math.tan(a-centre)/w;
      if(distances[x]!<=0||Math.abs(u)>=1)return 0;
      shade[x]=.9+.1*Math.cos(6*u);
      return T.MathUtils.smoothstep(Math.min(Math.abs(u),Math.abs(Math.abs(u)-.5)),.018,.037);
    });
    return (x:number,rise:number)=>{
      if(!frames[x])return 0;
      const v=(rise/distances[x]!-.37)/h;
      if(Math.abs(v)>=1)return 0;
      return frames[x]!*T.MathUtils.smoothstep(Math.abs(Math.abs(v)-.47),.013,.03)*(1+.48*v)*shade[x]!;
    };
  }
  const left=window(2.97,.26,1.04),edge=window(2.52,.072,.55);
  const right=window(.19,.29,1.3),sky=window(-.69,.33,.48);
  const high=box(1.55,1.12,1.2,.092),low=box(1.8,-.71,.84,.12),rim=box(2.68,.24,.021,.82);
  const strip=box(.88,.27,.042,.82),rail=box(1.98,.43,.024,.74);
  const one=T.DataUtils.toHalfFloat(1);
  for(let y=0;y<height;y++){
    const rise=Math.tan(lat[y]!),up=Math.sin(lat[y]!);
    const floor=Math.max(0,-up),fill=.005+.025*Math.max(0,up);
    for(let x=0;x<width;x++){
      const bounce=floor*reflection[x]!;
      const lamps=bounce+6.2*left(x,rise)+1.8*high(x,y)+1.1*low(x,y)
        +(metal?5.8:7.2)*edge(x,rise)+3.8*rim(x,y)
        +3.5*right(x,rise)+3.3*sky(x,rise)+1.5*strip(x,y)+(metal?.57:2.9)*rail(x,y);
      const k=4*(y*width+x);
      data[k]=T.DataUtils.toHalfFloat(fill+lamps);
      data[k+1]=T.DataUtils.toHalfFloat(fill+.8*lamps-.23*bounce);
      data[k+2]=T.DataUtils.toHalfFloat(fill+.53*lamps-.32*bounce);
      data[k+3]=one;
    }
  }
  const env=new T.DataTexture(data,width,height,T.RGBAFormat,T.HalfFloatType);
  env.mapping=T.EquirectangularReflectionMapping;
  env.colorSpace=T.LinearSRGBColorSpace;
  env.needsUpdate=true;
  return env;
}

function mesh(parent: T.Object3D, geometry: T.BufferGeometry, mat: T.Material, centre?: T.Vector3) {
  const m = new T.Mesh(geometry, mat);
  m.castShadow = true;
  m.receiveShadow = true;
  if (centre) m.position.copy(centre);
  parent.add(m);
  return m;
}

function rod(parent: T.Object3D, a: T.Vector3, b: T.Vector3, r1: number, r2: number, mat: T.Material) {
  const m = mesh(parent, new T.CylinderGeometry(r2, r1, a.distanceTo(b), 16), mat, a.clone().lerp(b, .5));
  m.quaternion.setFromUnitVectors(v(0,1,0), b.clone().sub(a).normalize());
  return m;
}

// Join closed cross sections in the order of the grain. Separate cap
// vertices keep the cut ends sharp without facets on the curved sides.
function loft(parent:T.Group, sections:T.Vector3[][], mat:T.Material) {
  const g=new T.BufferGeometry(), pos:number[]=[], uv:number[]=[], faces:number[]=[];
  const n=sections[0]!.length;
  const put=(p:T.Vector3)=>{
    pos.push(p.x,p.y,p.z);
    uv.push(.5+p.x*3+p.z*.7,.5+p.y*.68);
  };
  sections.forEach((row,i)=>{
    row.forEach((p,j)=>{
      put(p);
      if (!i) return;
      const a=i*n+j,b=i*n+(j+1)%n;
      faces.push(a-n,b-n,a,a,b-n,b);
    });
  });
  for (const end of [0,sections.length-1]) {
    const row=sections[end]!, base=pos.length/3;
    row.forEach(put);
    // Project onto the cap's dominant plane. A peg ends in the YZ
    // plane and collapses to a line if treated as a neck cross section.
    const normal=new T.Vector3();
    for(let i=0;i<n;i++)normal.add(new T.Vector3().crossVectors(row[i]!,row[(i+1)%n]!));
    const {x,y,z}=normal;
    const contour=row.map(p=>Math.abs(y)>=Math.max(Math.abs(x),Math.abs(z))
      ? new T.Vector2(p.x,p.z) : Math.abs(x)>Math.abs(z)
        ? new T.Vector2(p.z,p.y) : new T.Vector2(p.y,p.x));
    for (const [a,b,c] of T.ShapeUtils.triangulateShape(contour,[]))
      faces.push(base+a!,base+(end ? c! : b!),base+(end ? b! : c!));
  }
  g.setAttribute("position",new T.Float32BufferAttribute(pos,3));
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.setIndex(faces);
  g.computeVertexNormals();
  return mesh(parent,g,mat);
}

// The side profile and back button follow the Castelbarco photographs
// (Library of Congress, images 3 and 10). The glue line is also the
// reference line of the laminated beams in cello_shell.fittings.
function fingerboard(parent:T.Group, station:number, ebony:T.Material, varnish:T.Material) {
  const heel=.190398, run=station-heel, slope=.0495/run;
  const glue=(y:number)=>.019-slope*(y-heel);
  const length=.580/Math.hypot(1,slope);
  const half=(y:number)=>.0155+.016*(station-y)/length;
  const sample=(n:number,f:(u:number)=>T.Vector3)=>Array.from({length:n+1},(_,i)=>f(i/n));
  const crown=(x:number)=>.062-Math.sqrt(.062**2-x*x);
  const board=Array.from({length:49},(_,j)=>{
    const u=j/48,y=station-u*length,w=half(y);
    // Compound longitudinal scoop under the bass and treble sides.
    // Relieve the underside only beyond the unsupported end of the neck.
    const at=(x:number)=>glue(y)+.0115+.004*u-crown(x)
      -4*u*(1-u)*(.0012-.0003*x/w);
    const relief=T.MathUtils.smoothstep(heel-y,0,.05);
    return [...sample(32,t=>{
      const x=w*(2*t-1);
      return v(x,y,at(x));
    }),...sample(24,t=>{
      const x=w*(1-2*t);
      return v(x,y,glue(y)+relief*.006*(1-(x/w)**2));
    })];
  });
  loft(parent,board,ebony);
  const bare=new T.MeshStandardMaterial({color:0xe8b77b,roughness:.46,side:T.DoubleSide});
  // Rounded D section. The thumb recess curls continuously into the
  // much deeper, tapered heel that fits the upper block mortise.
  const profile=[
    [.181,-.125],[.191,-.125],[.202,-.125],[.206,-.099],[.210,-.066],
    [.214,-.040],[.217,-.025],[.220,-.017],[.224,-.012],[.230,-.0095],
    [.238,-.009],[.250,-.0105],[.320,-.022],[.409,-.038],[.432,-.0425],
    [.443,-.046],[.451,-.052],[.458,-.056],[station+.008,-.057],
  ] as const;
  const neck=profile.map(([y,back])=>{
    const w=half(y), top=glue(y)+.0001;
    const extent=T.MathUtils.smoothstep(y,.206,.234);
    return sample(40,t=>{
      const a=Math.PI*t;
      const z=top+(back-top)*Math.sin(a);
      const taper=T.MathUtils.smoothstep(top-z,0,.14);
      const x=T.MathUtils.lerp(Math.sign(Math.cos(a))*Math.abs(Math.cos(a))**.48,Math.cos(a),extent);
      return v(x*(w-.006*taper),y,z);
    });
  });
  // A single surface keeps the heel and shaft tangent across the colour change.
  const shaft=loft(parent,neck,bare);
  const g=shaft.geometry, pos=g.getAttribute("position");
  const colors=new T.BufferAttribute(new Float32Array(pos.count*3),3);
  const color=new T.Color(), maple=new T.Color(0xffedce);
  for (let i=0;i<pos.count;i++) {
    const y=pos.getY(i),z=pos.getZ(i);
    const exposed=T.MathUtils.smoothstep(y,.210,.250)*(1-T.MathUtils.smoothstep(y,.441,.465));
    color.set(0x9d5429).lerp(maple,exposed);
    color.multiplyScalar(.94+.045*Math.sin(820*y+8*Math.sin(42*z))+.01*Math.sin(2900*y));
    colors.setXYZ(i,color.r,color.g,color.b);
  }
  g.setAttribute("color",colors);
  bare.vertexColors=true;
  const button=new T.Shape();
  button.moveTo(-.018,.186);
  button.lineTo(-.018,.194);
  button.bezierCurveTo(-.017,.208,.017,.208,.018,.194);
  button.lineTo(.018,.186);
  button.closePath();
  const cap=new T.ExtrudeGeometry(button,{depth:.005,bevelThickness:.0006,bevelSize:.0006,bevelSegments:3});
  const points=cap.getAttribute("position"),uv=cap.getAttribute("uv");
  for (let i=0;i<points.count;i++)
    uv.setXY(i,.5+points.getX(i)*2,.6+points.getY(i)+points.getZ(i));
  mesh(parent,cap,varnish,v(0,0,-.129));
  loft(parent,[0,.002,.0095].map(u=>{
    const y=station+u;
    return [...sample(24,t=>{
      const x=.0155*(2*t-1);
      return v(x,y,-.0184-crown(x)-u*u*30);
    }),v(.0155,y,-.0325),v(-.0155,y,-.0325)];
  }),ebony);
}

// Keep the exact triangles, split normals and UVs, but give the native
// renderer one material graph per rigid batch instead of one per fitting.
// Only direct children with a shared, explicitly static finish participate.
function fittings(parent:T.Group,materials:T.Material[]) {
  const groups=new Map<string,T.Mesh[]>();
  for(const piece of parent.children){
    if(!(piece instanceof T.Mesh) || !materials.includes(piece.material) ||
       piece.children.length || !piece.visible || !piece.castShadow || !piece.receiveShadow)continue;
    const g=piece.geometry;
    const key=[piece.material.id,!!g.index,...Object.keys(g.attributes).sort()].join("/");
    const group=groups.get(key) ?? [];
    group.push(piece);
    groups.set(key,group);
  }
  for(const group of groups.values()){
    if(group.length<2)continue;
    const joined=mergeGeometries(group.map(part=>{
      part.updateMatrix();
      return part.geometry.clone().applyMatrix4(part.matrix);
    }));
    mesh(parent,joined,group[0]!.material as T.Material);
    parent.remove(...group);
  }
}

export async function makeCello(parent: T.Group, stroke: Instrument, stress?:ArrayBuffer) {
  const [wood,figured] = await varnishes();
  const finish = (color: number, metalness = .06) => new T.MeshStandardMaterial({
    color, roughness: .4, metalness, side: T.DoubleSide,
  });
  const maple = finish(0xe2b776), silver = finish(0xebe4d5, .82);
  const brass = finish(0xf5be6a, .75), black = finish(0x100e12);
  const ebony=new T.MeshPhysicalMaterial({color:0x211713,roughness:.34,
    clearcoat:.31,clearcoatRoughness:.23,side:T.DoubleSide,roughnessMap:wood.roughnessMap});
  black.roughness=.39;
  silver.roughness=.21;
  const front = new T.Group();
  parent.add(front);
  const components = parts();
  const bridge = components.find(p => p.name === "bridge")!;
  // The bridge stands on the top along these nodes of its mesh.
  const rows=shell.split("\n");
  const soles=rows.flatMap((row,i)=>row.startsWith("tie\t") && row.split("\t")[2]==="bridge"
    ? [rows[i+2]!.split(/\s+/).slice(1).map(Number)] : []);
  // Each string bears on the node nearest to its measured notch.
  const seats=assembly.split("\n").filter(row => row.startsWith("bridge ")).map(row => {
    const [,x,y] = row.split(/\s+/).map(Number);
    const d = (k:number) => (bridge.vertices[k]!.x-x!)**2 + (bridge.vertices[k]!.z+y!)**2;
    return bridge.vertices.reduce((best,_,k) => d(k) < d(best) ? k : best, 0);
  });
  // The recital's bridge was traced as a curve. The older one was read off
  // a raster, and its outline climbs in steps of .75 mm that nobody carved.
  // The soles and the notches stay: forces are read along the strings there.
  const {points:cutout,faces:facets,element,between}=fairPlate(bridge.vertices,bridge.faces,
    bridge.taper ? {within:0,spacing:Infinity} : {within:.00055,spacing:.001,held:new Set([...soles.flat(),...seats])});
  const drawnBridge:Part={...bridge,vertices:cutout,faces:facets,
    taper:bridge.taper && between.map(([a,b,t])=>(1-t)*bridge.taper![a]!+t*bridge.taper![b]!)};
  const nodeIds:number[]=[];
  const bridgeMesh=mesh(parent,surface(drawnBridge,nodeIds),maple);
  const positions=bridgeMesh.geometry.getAttribute("position") as T.BufferAttribute;
  positions.setUsage(T.DynamicDrawUsage);
  const flex=document.getElementById("flex")!;
  const vectors=document.getElementById("motion-vectors")!;
  const movement=bridgeVectors(bridgeMesh,cutout.slice(0,bridge.vertices.length),thicknessAt(bridge));
  const tailAssembly=new T.Group();
  parent.add(tailAssembly);
  const deflection=document.getElementById("deflection")!;
  const count=bridge.faces.length/3, skin=facets.length/3;
  const width=stroke.ribbon ? 8 : 4;
  const basis=new Float32Array(width*count);
  const displacement=new Float64Array(bridge.vertices.length*2);
  const motion=new Float32Array(width*displacement.length);
  const elementView=document.getElementById("elements")!;
  const signed=fieldMap(false,true,true), power=fieldMap(true,true,true);
  const rawSigned=fieldMap(false,false,true), rawPower=fieldMap(true,false,true);
  const thumbnail=document.querySelector<HTMLCanvasElement>("#bridge-preview canvas");
  const ctx=thumbnail?.getContext("2d");
  const section=thumbnail && ctx?.createImageData(thumbnail.width,thumbnail.height);
  const sampleSection=thumbnail && bridgePixels(cutout,facets,thumbnail.width,thumbnail.height);
  const miniature=document.getElementById("bridge-reading")!;
  const heat=new T.MeshBasicMaterial({side:T.DoubleSide,map:signed,toneMapped:false});
  const uv=bridgeMesh.geometry.getAttribute("uv") as T.BufferAttribute;
  uv.setUsage(T.DynamicDrawUsage);
  const areas=new Float64Array(count), stressPa=new Float64Array(count);
  const nodal=new Float64Array(bridge.vertices.length),weights=nodal.slice();
  for(let i=0;i<count;i++){
    const a=bridge.vertices[bridge.faces[3*i]!]!;
    const b=bridge.vertices[bridge.faces[3*i+1]!]!;
    const c=bridge.vertices[bridge.faces[3*i+2]!]!;
    areas[i]=b.clone().sub(a).cross(c.clone().sub(a)).length()/2;
    for(let j=0;j<3;j++)weights[bridge.faces[3*i+j]!]!+=areas[i]!;
  }
  const stressKey=document.querySelector(".stress-key")!;
  const triangle=document.getElementById("triangle")!;
  const localStress=document.getElementById("local-stress")!;
  const probeKind=document.getElementById("probe-kind")!;
  // Where each node is drawn on the front skin. The back winds the other way.
  const seat=new Int32Array(cutout.length);
  facets.forEach((node,i)=>{seat[node]=i;});
  let pinned:number|undefined,peakIndex=0;
  function pick(camera:T.PerspectiveCamera,point:T.Vector2){
    // The two skins have opposite winding but the same element order.
    // Side walls carry no separate plane-stress estimate.
    const ray=new T.Raycaster();
    ray.setFromCamera(point,camera);
    const face=ray.intersectObject(bridgeMesh,false)[0]?.faceIndex;
    const next=face!=null && face<2*skin ? element[face%skin] : undefined;
    pinned=next===pinned ? undefined : next;
  }
  function mark(camera:T.PerspectiveCamera,canvas:HTMLCanvasElement){
    const i=pinned ?? peakIndex;
    const back=camera.position.y<bridge.vertices[0]!.y;
    const corners=[];
    for(let k=0;k<3;k++){
      const j=seat[bridge.faces[3*i+k]!]!;
      const p=new T.Vector3().fromBufferAttribute(positions,back ? 3*skin+j+2-2*(j%3) : j).project(camera);
      corners.push([(1+p.x)*canvas.clientWidth/2,(1-p.y)*canvas.clientHeight/2].join(","));
    }
    triangle.setAttribute("points",corners.join(" "));
    probeKind.textContent=(pinned===undefined ? "Peak" : "Pinned")+" · element "+(i+1);
    localStress.textContent=(stressPa[i]!/1000).toFixed(2)+" kPa";
  }
  const value=document.getElementById("stress-value")!;
  let lastProbe:Inspection|undefined;
  function stressMap(active:boolean,probe:Inspection,preview:boolean) {
    tailAssembly.visible=!active;
    carving.visible=!active;
    bridgeMesh.visible=active;
    bridgeMesh.material=heat;
    if ((!active && !preview) || lastProbe===probe) return;
    lastProbe=probe;
    // Replay the same signed load case at every vertex, including the
    // two wall seams. Never displace a node using an unsigned RMS load.
    const forces=probe.mean ?? probe.links;
    let maximum=0;
    for(let i=0;i<displacement.length;i++){
      let d=0;
      for(let j=0;j<width;j++) d-=motion[i*width+j]!*forces[j]!;
      displacement[i]=d;
      if(i%2)maximum=Math.max(maximum,Math.hypot(displacement[i-1]!,d));
    }
    const scale=maximum>0 && flex.getAttribute("aria-pressed")==="true"
      ? Math.min(4000,Math.floor(.005/maximum)) : 0;
    movement(active && vectors.getAttribute("aria-pressed")==="true",displacement,scale,maximum);
    for(let i=0;i<nodeIds.length;i++){
      const node=nodeIds[i]!,rest=cutout[node]!,[a,b,t]=between[node]!;
      positions.setX(i,rest.x+scale*((1-t)*displacement[2*a]!+t*displacement[2*b]!));
      positions.setZ(i,rest.z-scale*((1-t)*displacement[2*a+1]!+t*displacement[2*b+1]!));
    }
    positions.needsUpdate=true;
    bridgeMesh.geometry.computeBoundingSphere();
    deflection.textContent=(maximum*1e9).toFixed(1)+" nm"+(scale ? " · ×"+scale : "");
    let peak=0;
    const rms=!!probe.moment;
    const raw=elementView.getAttribute("aria-pressed")==="true";
    stressKey.classList.toggle("rms",rms);
    const palette=raw ? (rms?rawPower:rawSigned) : (rms?power:signed);
    heat.map=palette;
    nodal.fill(0);
    for (let i=0;i<count;i++) {
      const pa=alongGrain(basis,width*i,probe.links,probe.moment);
      if(i===0 || Math.abs(pa)>peak){peak=Math.abs(pa);peakIndex=i;}
      stressPa[i]=pa;
      for(let j=0;j<3;j++)nodal[bridge.faces[3*i+j]!]!+=pa*areas[i]!;
    }
    // Area-weighted recovery for the contour view only. Peak and raw
    // elements always come from the original element stresses. The back
    // triangle has opposite winding. No stresses are solved on the walls.
    for(let i=0;i<nodal.length;i++)nodal[i]!/=weights[i]!;
    for(let i=0;i<skin;i++)for(let j=0;j<3;j++){
      const [a,b,t]=between[facets[3*i+j]!]!;
      const pa=raw ? stressPa[element[i]!]! : (1-t)*nodal[a]!+t*nodal[b]!;
      const u=rms ? pa/1e6 : .5+pa/2e6;
      uv.setXY(i*3+j,u,.5);
      uv.setXY((i+skin)*3+2-j,u,.5);
    }
    for(let i=6*skin;i<uv.count;i++)uv.setXY(i,rms?0:.5,.5);
    uv.needsUpdate=true;
    value.textContent="Peak "+(peak/1000).toFixed(1)+" kPa";
    if(preview && ctx && section && sampleSection){
      sampleSection(uv,palette,section.data);
      ctx.putImageData(section,0,0);
      miniature.textContent=(peak/1000).toFixed(1)+(rms?" kPa RMS":" kPa");
    }
  }
  const shade = finish(0x1c0b08,0);
  await breath();
  shade.roughness=.83;
  shade.map=wood.map;
  shade.normalMap=wood.normalMap;
  const plates=[plate(front,components,true,wood),plate(parent,components,false,figured)];
  let fields:ReturnType<typeof modalSkin>[]|undefined;
  const speeds=new Float32Array(plates[0]!.n+plates[1]!.n);
  const maxSpeed=document.getElementById("speed-max")!;
  const lowSpeed=document.getElementById("speed-low")!;
  let previousField:Inspection|undefined;
  function plateField(probe:Inspection){
    if(probe===previousField)return;
    previousField=probe;
    const modes=probe.modes;
    if(!modes){
      fields?.forEach(p=>p.visible(false));
      return;
    }
    fields??=plates.map(modalSkin);
    // Force samples are window-relative. Plate modes use the score clock.
    plateVelocity(modes,probe.time,probe.live,probe.solo??-1,speeds);
    let peak=0;
    for(const x of speeds)peak=Math.max(peak,Math.abs(x));
    const limit=Math.max(peak,1e-10);
    let offset=0;
    for(const field of fields){
      field.visible(true);
      field.show(speeds,offset,limit,probe.live,!!probe.glyphs);
      offset+=field.n;
    }
    lowSpeed.textContent=probe.live?"0":"Inward";
    maxSpeed.textContent=(probe.live?"RMS ":"Outward ")+(peak*1000).toPrecision(3)+" mm/s";
    maxSpeed.parentElement!.classList.toggle("rms",probe.live);
  }
  const linings=new T.Group();
  parent.add(linings);
  for (const p of components) {
    if (p===bridge || p.name.startsWith("top-")) continue;
    const inside = ["bass-bar", "soundpost"].includes(p.name);
    const geometry = surface(p);
    if (!p.name.startsWith("back-")) mesh(parent,geometry,inside ? maple : figured);
    if (p.name.startsWith("back-") || p.name === "rib") {
      const lining = geometry.clone();
      const pts = lining.getAttribute("position");
      p.vertices.forEach((pt,i) => {
        const q = pt.clone().addScaledVector(p.normals[i]!, p.name==="rib" ? -p.thickness/2 : -.003);
        pts.setXYZ(i,q.x,q.y,q.z);
      });
      mesh(parent,lining,shade);
      if(p.name==="rib"){
        // The r24 rib has 25 vertices per station, from table to back.
        // Roll a pale lining just inside both ends of the open rib.
        for(const end of [0,24]){
          const curve=p.vertices.flatMap((pt,i)=>i%25===end ?
            [pt.clone().addScaledVector(p.normals[i]!,-.0024).setZ(pt.z+(end ? .005 : -.005))]:[]);
          const path=new T.CatmullRomCurve3(curve,true);
          mesh(linings,new T.TubeGeometry(path,curve.length*2,.0028,10,true),maple);
        }
      }
    }
  }
  const feet=soles.map(nodes=>nodes.reduce((p,k)=>p.add(bridge.vertices[k]!),v(0,0,0))
    .divideScalar(nodes.length)).sort((a,b)=>a.x-b.x);
  const notches=seats.map(k=>cutout[k]!);

  // The maple is drawn from the solved mesh, with its thickness at every node
  // and a softened edge. The stress map colours the same triangles.
  const carving=mesh(parent,meshedPlate(cutout,facets,thicknessAt(drawnBridge),
    {round:.0004,texture:(x,depth,z)=>[.5+(x+.48*depth)/.112,(z+.52*depth)/.13]}),
    new T.MeshStandardMaterial({map:bridgeMap(),roughness:.62}));
  bridgeMesh.visible=false;
  // Draw the two block footprints up to the measured rib outline.
  if (stroke.bowDistance) {
    const ring = components.find(p=>p.name==="rib")!.vertices;
    for (const [sign,end,width] of [[1,.185,.090],[-1,.551,.085]] as const) {
      const arc=ring.filter((p,i)=>i%25===0 && Math.abs(p.x)<width/2 && sign*p.y>end-.03)
        .sort((a,b)=>a.x-b.x);
      // The rib mesh is a midsurface. Seat the outer edge of the
      // block just inside the lining, clear of the rib's two faces.
      const edge=(pt:T.Vector3)=>pt.y-sign*.0018;
      const outline=new T.Shape();
      outline.moveTo(-width/2,sign*(end-.03));
      outline.lineTo(-width/2,edge(arc[0]!));
      for (const pt of arc) outline.lineTo(pt.x,edge(pt));
      outline.lineTo(width/2,edge(arc.at(-1)!));
      outline.lineTo(width/2,sign*(end-.03));
      outline.closePath();
      // A rectangular approximation to the block must stay inside
      // the back arch, including its shallowest point at the lining.
      mesh(parent,new T.ExtrudeGeometry(outline,{depth:.117,bevelEnabled:false}),maple,v(0,0,-.118));
    }
  }
  // The Prelude exports the four slots in shell coordinates. The
  // separate open-D experiment keeps its original unequal lengths.
  await breath();
  const nuts: T.Vector3[] = [];
  // Each metal is drawn to its own thickness. The slots stay where they are.
  const gauges=stroke.spans.map(([,r])=>r);
  const tails: T.Vector3[] = [];
  const wires=notches.map((b,i) => {
    const [length,r,station] = stroke.spans[i]!;
    const stop = (x: number, z: number, span: number, sign: number) =>
      v(x, b.y + sign * Math.sqrt(span**2 - (x-b.x)**2 - (z-b.z)**2), z);
    const slot=stroke.nut?.[i];
    const x=[1,-1,-3,3][i]!*.011/3;
    const nut=slot ? v(slot[0],slot[2],-slot[1]) :
      stop(x,Math.sqrt(.062**2-x*x)-.080,length*station,1);
    const tail = stop(b.x*.68, .073-6*(b.x*.68)**2, length*(1-station), -1);
    nuts.push(nut);
    tails.push(tail);
    const metal=(i===0 ? brass : silver).clone();
    metal.emissive.set(0x72ffe1);
    metal.emissiveIntensity=0;
    const span=rod(parent,nut,b,r,r,metal);
    // Up to four fingers may bear on one string and a fifth pluck it.
    // Each divides the speaking line without moving either end.
    const pieces=[span];
    for(let j=0;j<5;j++){
      const part=span.clone();
      part.visible=false;
      parent.add(part);
      pieces.push(part);
    }
    const after=rod(tailAssembly,b,tail,r,r,metal);
    const silk=finish([0x973416,0x214260,0x803427,0x344542][i]!);
    rod(tailAssembly,tail,tail.clone().lerp(b,.145),r*1.5,r*1.3,silk);
    if (stroke.weight?.string === i) {
      // Equal-volume sleeve. The point mass in the solver is at its centre.
      const axis = tail.clone().sub(b).normalize();
      const half = .005;
      const density=stroke.material==="gold-14k-px0314" ? 13600 : 8500;
      const outer = Math.sqrt(r*r + stroke.weight.mass/(density*Math.PI*2*half));
      const centre = b.clone().addScaledVector(axis,stroke.weight.distance);
      const at = (mm:number)=>centre.clone().addScaledVector(axis,mm*.001);
      rod(tailAssembly,at(-5),at(5),outer,outer,brass);
      for (const edge of [-4,4]) rod(tailAssembly,at(edge-.35),at(edge+.35),outer+.0001,outer+.0001,black);
    }
    // Individual fine tuners. The string ends in a hook above an
    // inset lever, with a turned, fluted thumb screw behind the saddle.
    const pivot=tail.clone().add(v(0,-.016,-.003));
    rod(tailAssembly,tail,pivot,.0017,.0023,brass);
    rod(tailAssembly,tail.clone().add(v(-.003,0,0)),tail.clone().add(v(.003,0,0)),.002,.002,silver);
    const hub=(z:number)=>pivot.clone().add(v(0,0,z));
    rod(tailAssembly,hub(-.003),hub(.003),.0048,.0035,black);
    rod(tailAssembly,hub(.003),hub(.01),.0017,.0017,silver);
    rod(tailAssembly,hub(.007),hub(.008),.0036,.0036,brass);
    const knob=new T.CylinderGeometry(.004,.004,.0036,48);
    const pos=knob.getAttribute("position");
    for(let j=0;j<pos.count;j++){
      const a=Math.atan2(pos.getX(j),pos.getZ(j));
      const radius=1+.064*Math.cos(24*a);
      pos.setXYZ(j,radius*pos.getX(j),pos.getY(j),radius*pos.getZ(j));
    }
    knob.computeVertexNormals();
    mesh(tailAssembly,knob,ebony,hub(.0098)).rotation.x=Math.PI/2;
    rod(tailAssembly,hub(.0116),hub(.012),.0021,.0018,brass);
    return {pieces,after,metal,r};
  });
  const station=nuts[0]!.y;
  fingerboard(parent,station,ebony,figured);
  // Hollow, recurved pegbox. Wind each string on the shaft on its own
  // side of the channel. The two cheeks grow into the volute.
  const cheeks=[
    [0,16,-29,-56],[10,17,-23,-58],[17,17.5,-24,-58],
    [35,17.5,-26,-59],[58,17,-32,-64],[86,16,-44,-77],
    [109,15,-55,-88],[124,14,-60,-92],[140,13,-57,-93],
    [154,12,-50,-90],[171,11,-43,-84],
  ] as const;
  // Gouge two flutes in the back of the pegbox, leaving a centre
  // arris. Continue the chamfers around the rim of the hollow channel.
  const ridges:[T.Vector3[],T.Vector3[]]=[[],[]];
  loft(parent,cheeks.map(([s,w,z,b])=>{
    const at=(x:number,d:number)=>v(.001*x,station+.001*s,.001*d);
    ridges[0].push(at(-w+1,z));ridges[1].push(at(w-1,z));
    const back=Array.from({length:33},(_,i)=>{
      const u=1-i/16;
      return at((w-2)*u,b+2.5*Math.sin(Math.PI*u)**2-.6*Math.cos(2*Math.PI*u));
    });
    return [at(-w,b+3),at(-w,z-1),at(1-w,z),at(4-w,z),at(5-w,z-1),at(5-w,b+10),
            at(8-w,b+7),at(w-8,b+7),at(w-5,b+10),at(w-5,z-1),at(w-4,z),at(w-1,z),
            at(w,z-1),at(w,b+3),...back];
  }),figured);
  for(const line of ridges)mesh(parent,new T.TubeGeometry(new T.CatmullRomCurve3(line),80,.00059,8),black);
  const pegs=[[.025,-.041],[.052,-.046],[.089,-.061],[.116,-.073]] as const;
  for (let i=0; i<4; i++) {
    const side = i%2 ? -1 : 1;
    const [dy,z]=pegs[i]!,y=station+dy;
    const at=(x:number)=>v(side*x,y,z);
    rod(parent,at(-.020),at(.044),.0044,.0057,ebony);
    rod(parent,at(.031),at(.035),.007,.007,ebony);
    rod(parent,at(.032),at(.033),.0072,.0072,brass);
    const nut=nuts[[3,2,0,1][i]!]!;
    const end=at(side*.009);
    end.z+=.005;
    rod(parent,nut,end,.00056,.00056,silver);
    const turn=.63*i-.78;
    const grip=loft(parent,[[37,5,4],[39,6,4.5],[41,9,4.7],[45,13.8,5.1],[49,15.4,4.4],
      [53,15.7,3.8],[57,14,3.65],[61,10.8,3.9],[63,7.8,4],[65,4,3.5],[65.4,2.8,2.7]].map(([x,w,h])=>
      Array.from({length:36},(_,j)=>{
        const t=j*Math.PI/18;
        return v(side*x!*.001,w!*.001*Math.cos(t),h!*.001*Math.sin(t)*(1+.52*Math.cos(t)**2));
      })),ebony);
    grip.position.copy(at(0));
    grip.rotation.x=turn;
    // Wind the peg end of each string around its shaft in the channel.
    const winding=Array.from({length:145},(_,j)=>{
      const t=j*Math.PI/12;
      return at(.009-j*.00005).add(v(0,.0053*Math.sin(t),.0053*Math.cos(t)));
    });
    mesh(parent,new T.TubeGeometry(new T.CatmullRomCurve3(winding),144,.00056,6),silver);
    rod(parent,at(.063),at(.066),.003,.002,brass);
  }
  // A scroll is a continuous pair of fluted turns. Sweep a concave
  // moulding from the broad throat to a raised central eye. The spacing
  // between successive turns sets the width of the cutting tool.
  const eye=v(0,station+.164,-.060);
  const turn=2*Math.PI;
  const radius=(t:number)=>.0355*Math.exp(-.137*t);
  const rim=(t:number)=>.012+.017*(1-Math.exp(-.18*t));
  const outside=Array.from({length:97},(_,i)=>{
    const t=i*turn/96, a=t-.48, r=radius(t);
    return Array.from({length:33},(_,j)=>{
      const u=j/16-1, depth=r-.0008-.0032*Math.sin(Math.PI*u)**2;
      return v(.012*u,eye.y-depth*Math.cos(a),eye.z+depth*Math.sin(a));
    });
  });
  loft(parent,outside,figured);
  for (const side of [-1,1]) {
    const spiral=(t:number,r:number,x:number)=>v(side*x,
      eye.y-r*Math.cos(t-.48),eye.z+r*Math.sin(t-.48));
    const lip:T.Vector3[]=[];
    const turns=Array.from({length:225},(_,i)=>{
      const t=turn*2.13*i/224,r=radius(t),x=rim(t),cut=r-radius(t+turn);
      const w=Math.min(.0015,.21*cut);
      lip.push(spiral(t,r-.4*w,x-.08*w));
      const flute=Array.from({length:14},(_,j)=>{
        const u=j/13;
        return spiral(t,r-w-(cut-w)*u,x-.18*w-.0034*Math.sin(Math.PI*.68*u));
      });
      return [spiral(t,r,x-w),spiral(t,r-.36*w,x),...flute,
              spiral(t,r-cut-.0004,.009),spiral(t,r,.009)];
    });
    loft(parent,turns,figured);
    mesh(parent,new T.TubeGeometry(new T.CatmullRomCurve3(lip),240,.00037,8),black);
    const boss=[[10,6.2],[26,5.9],[28,6.7],[30,6.6],[30.7,5.8],[30.9,4.9],[30,3.7],[29.6,.5]];
    loft(parent,boss.map(([x,r])=>Array.from({length:48},(_,j)=>spiral(j*turn/48,r!*.001,x!*.001))),wood);
  }
  const tip=Math.max(...tails.map(p=>p.y))+.001;
  const saddle=new T.CatmullRomCurve3(Array.from({length:25},(_,i)=>{
    const x=(i-12)*.0025;
    return v(x,tip-.004,.073-6*x*x);
  }));
  mesh(tailAssembly,new T.TubeGeometry(saddle,32,.0014,10),brass);
  const tailProfile=new T.CatmullRomCurve3([v(.032,tip,.073),v(.031,tip-.019,.070),
    v(.022,-.383,.058),v(.015,-.421,.046),v(.012,-.469,.031),
    v(.014,-.510,.022),v(.012,-.528,.017)]);
  const tailSections=tailProfile.getPoints(56);
  loft(tailAssembly,tailSections.map(({x:w,y,z})=>Array.from({length:48},(_,i)=>{
    const t=2*Math.PI*i/48,x=w*Math.cos(t);
    return v(x,y,z-.006+.006*Math.sin(t)-6*x*x+.002*(1-Math.abs(x/w)));
  })),ebony);
  for(const side of [-1,1]){
    const line=tailSections.map(({x:w,y,z})=>v(side*w*.86,y,z-.00275-6*(.86*w)**2));
    mesh(tailAssembly,new T.TubeGeometry(new T.CatmullRomCurve3(line),72,.00043,8),brass);
  }
  for (const side of [-1,1])
    rod(tailAssembly,v(side*.009,-.5,.015),v(side*.007,-.555,-.038),.002,.002,black);
  rod(parent, v(0,-.547,-.059), v(0,-.581,-.059), .015,.01,black);
  rod(parent, v(0,-.56,-.059), v(0,-.563,-.059), .014,.014,brass);
  rod(parent, v(0,-.579,-.059), v(0,-.583,-.059), .009,.007,silver);
  const floorY=-(stroke.room?.source[2]??stroke.stand??.681);
  rod(parent, v(0,-.581,-.059), v(0,floorY+.011,-.059), .004,.004,silver);
  rod(parent, v(0,floorY+.015,-.059), v(0,floorY,-.059), .007,.008,black);
  // The strings have independent, emissive metal clones. The tailpiece
  // and playing bow each keep their own visibility and motion transform.
  fittings(parent,[ebony,brass,silver,black,shade,figured,wood]);
  fittings(tailAssembly,[ebony,brass,silver,black]);

  // Keep the playing bow, probe markers and false-colour stress mesh
  // independent of the instrument finish. Share finishes across parts.
  const surfaces:{mesh:T.Mesh; original:T.MeshStandardMaterial; alloy:T.MeshStandardMaterial}[]=[];
  const finishes=new Map<T.Material,T.MeshStandardMaterial>();
  parent.traverse(obj=>{
    if (!(obj instanceof T.Mesh) || obj===bridgeMesh || !(obj.material instanceof T.MeshStandardMaterial)) return;
    const original=obj.material;
    let alloy=finishes.get(original);
    if(!alloy){
      const brushed=original===ebony || original===black || original===shade;
      // The plates clone the varnish. Retain their neutral contact shadows
      // without carrying the painted neck or binding colours onto the metal.
      const plateFinish=original!==shade && (original.map===wood.map || original.map===figured.map);
      alloy=new T.MeshStandardMaterial({
        color:brushed ? 0xb07832 : 0xffcf70, metalness:.98, side:original.side,
        roughness:original===shade ? .52 : brushed ? .31 : plateFinish ? .155 : .16,
        envMapIntensity:1.24,
      });
      alloy.emissive.copy(original.emissive);
      alloy.emissiveIntensity=original.emissiveIntensity;
      finishes.set(original,alloy);
    }
    surfaces.push({mesh:obj,original,alloy});
  });
  const bow = new T.Group(), stick = new T.Group();
  parent.add(bow);
  bow.add(stick);
  const contact = nuts[0]!.clone().lerp(notches[0]!, stroke.bowStation / stroke.spans[0]![2]);
  bow.position.copy(contact);
  bow.rotation.y = .145;
  const ribbonWidth=stroke.ribbon ? .013 : .010;
  // The model of the bow has .65 m of hair and this one .61 m.
  const hairScale=.61/.65;
  const spring=bowModel(stick,ribbonWidth,ebony,silver,stroke.thumb && stroke.thumb/hairScale);
  // As a thrown bow lands, its ends go on down while the hair rests on the
  // string. Lengths in m from the hand, the turn in rad, as they were solved.
  function bend(tip:number,at:number,turn:number,gap:number){
    spring?.flex(tip,at/hairScale,turn*hairScale,gap);
  }
  fittings(stick,[ebony,silver]);
  const anchor = (name: string, axis:"y"|"z", value: number) => components.find(p => p.name === name)!.vertices
    .reduce((a,b) => Math.abs(b[axis]-value) < Math.abs(a[axis]-value) ? b : a);
  if (stroke.bowDistance) stick.scale.x = hairScale;
  const tips = notches.map(()=> {
    const dot = new T.Mesh(new T.SphereGeometry(.0075,24,18),
      new T.MeshPhysicalMaterial({color:0xffcf91,roughness:.24,clearcoat:.7,
        emissive:0xb35315,emissiveIntensity:.42}));
    dot.add(new T.Mesh(new T.TorusGeometry(.0095,.00084,8,32),
      new T.MeshBasicMaterial({color:0xffc274,toneMapped:false})));
    dot.visible = false;
    parent.add(dot);
    return dot;
  });
  const wireOrder=[2,1,0,3];
  const points = wireOrder.map(i=>{
    const [length,,station] = stroke.spans[i]!;
    return notches[i]!.clone().lerp(nuts[i]!, (stroke.bowDistance ?? 0)/(length*station));
  });
  // Mark the actual bearing strings independently of the hand angle.
  const contactDots=points.map(point=>{
    const dot=new T.Mesh(new T.SphereGeometry(.006,16,12),
      new T.MeshBasicMaterial({color:0x6ddac1,toneMapped:false}));
    dot.position.copy(point);
    dot.visible=false;
    parent.add(dot);
    return dot;
  });
  // Use the slope of the actual bridge arc at each notch. At the
  // half-way positions the ribbon touches both adjacent strings.
  const angles = new Float64Array(7);
  function bowAngles(){
    for(let i=0;i<3;i++){
      const p=points[i]!, q=points[i+1]!;
      angles[2*i+1]=Math.atan2(p.z-q.z,q.x-p.x);
    }
    angles[0]=angles[1]!-(angles[3]!-angles[1]!)/2;
    angles[2]=(angles[1]!+angles[3]!)/2;
    angles[4]=(angles[3]!+angles[5]!)/2;
    angles[6]=angles[5]!+(angles[5]!-angles[3]!)/2;
  }
  bowAngles();
  // The shell and the stress solves use D G C A here. For the Prelude
  // each string also vibrates perpendicular to the hair. The separate
  // open D experiment drives the assembly's horizontal direction.
  const axes=[4,2,0,6].map(i=>stroke.bowDistance ? angles[i]! : 0);
  if (stroke.ribbon) axes.push(...axes.map(a=>a+Math.PI/2));
  // Each metal has strings of its own thickness.
  function applyFinish(isGold:boolean,spans?:Instrument["spans"]) {
    spans?.forEach(([,r],i)=>{ gauges[i]=r; });
    for(const part of surfaces) part.mesh.material=isGold ? part.alloy : part.original;
  }
  function material(isGold:boolean,bytes:ArrayBuffer,spans=stroke.spans) {
    const data=new DataView(bytes);
    const split=4+count*8*4;
    const tag=isGold ? 0x42524741 : 0x42524732; // BRGA or BRG2
    if (bytes.byteLength!==split+4+8*4*displacement.length ||
        data.getUint32(0)!==tag || data.getUint32(split)!==0x44535031) // DSP1
      throw new Error("Bridge stress data does not match the mesh");
    function project(result:Float32Array,offset:number){
      const componentsXY=new Float32Array(bytes,offset);
      for (let i=0;i<result.length;i++) {
        const a=axes[i%width]!;
        const k=2*(4*Math.floor(i/width)+i%4);
        result[i]=componentsXY[k]!*Math.cos(a)+componentsXY[k+1]!*Math.sin(a);
      }
    }
    project(basis,4);
    project(motion,split+4);
    applyFinish(isGold,spans);
  }
  if(stress)material(stroke.material==="gold-14k-px0314",stress);
  else applyFinish(stroke.material==="gold-14k-px0314");
  // These indicators stay on the string when the hair lifts.
  const spots=points.map(point=>{
    const bead=new T.Mesh(new T.RingGeometry(.75,1,48),
      new T.MeshBasicMaterial({color:0xff762f,toneMapped:false,transparent:true,depthWrite:false,depthTest:false}));
    bead.renderOrder=5;
    bead.position.copy(point);
    bead.visible=false;
    parent.add(bead);
    return bead;
  });
  const directions=points.map((_,i)=>{
    const j=[2,1,0,3][i]!;
    return nuts[j]!.clone().sub(notches[j]!).normalize();
  });
  // Sample the two Gauss points on the solver's actual bearing string.
  // Render as annotation rings so the player can see through the stick.
  const edges=[-1,1].map(sign=>{
    const ring=new T.Mesh(new T.RingGeometry(.54,1,40),new T.MeshBasicMaterial({
      transparent:true,depthWrite:false,depthTest:false,toneMapped:false,
    }));
    // Keep a dark rim on both sides of the band. The contact may
    // project onto pale horsehair, the stick or a bearing marker.
    const rim=new T.Mesh(new T.RingGeometry(.32,1.19,40),new T.MeshBasicMaterial({
      color:0x0d1617,transparent:true,depthWrite:false,depthTest:false,toneMapped:false,
    }));
    rim.renderOrder=6;
    ring.add(rim);
    ring.renderOrder=7;
    ring.visible=false;
    parent.add(ring);
    return {sign,ring};
  });
  function edgeMarkers(camera:T.Camera,pixel:number,tag?:number){
    for(const [i,{sign,ring}] of edges.entries()){
      ring.visible=!!tag;
      if(!tag)continue;
      const k=(tag>>4)-1;
      const state=(tag>>(2*i))&3;
      ring.position.copy(points[k]!).addScaledVector(directions[k]!,sign*ribbonWidth/(2*Math.sqrt(3)));
      ring.quaternion.copy(camera.quaternion);
      ring.material.color.set(state===1 ? 0x6ddac1 : state===2 ? 0xffbf72 : 0xabbbc2);
      ring.scale.setScalar(Math.min(.0029,8*pixel));
    }
  }
  function temperature(camera:T.Camera,pixel:number,rise?:number[],bridgeSide=false) {
    for (const [i,bead] of spots.entries()) {
      const string=[2,1,0,3][i]!;
      const delta=rise?.[string] ?? 0;
      bead.visible=delta>0;
      if (bead.visible) {
        bead.position.copy(points[i]!).addScaledVector(directions[i]!,
          (bridgeSide ? -1 : 1)*ribbonWidth/(2*Math.sqrt(3)));
        bead.quaternion.copy(camera.quaternion);
        bead.scale.setScalar(8*pixel);
        bead.material.opacity=Math.min(1,delta/40);
      }
    }
  }
  const yAxis=v(0,1,0);
  function stopStrings(p?:Posture,drawn?:Drawn[]){
    wires.forEach(({pieces},i)=>{
      const nut=nuts[i]!, bridge=notches[i]!, length=nut.distanceTo(bridge);
      const path=[nut];
      if(p){
        const along=bridge.clone().sub(nut).dot(p.along);
        const digits=p.left.digits.filter(c=>(c.probe.mask & (1<<wireOrder[i]!)) && c.probe.travel>0.);
        digits.sort((a,b)=>a.contact.dot(p.along)-b.contact.dot(p.along));
        for(const {probe,contact} of digits){
          const t=(contact.dot(p.along)-nut.dot(p.along))/along;
          path.push(nut.clone().lerp(bridge,t).addScaledVector(p.up,-probe.travel));
        }
      }
      const aside=drawn?.[i];
      if(aside)path.push(bridge.clone().lerp(nut,aside.at/length).add(aside.by));
      path.push(bridge);
      pieces.forEach((span,j)=>{
        span.visible=j+1<path.length;
        if(!span.visible)return;
        const a=path[j]!, b=path[j+1]!;
        span.position.lerpVectors(a,b,.5);
        span.scale.y=a.distanceTo(b)/length;
        span.quaternion.setFromUnitVectors(yAxis,b.clone().sub(a).normalize());
      });
    });
  }
  let distance=stroke.bowDistance;
  // In a double stop the hair pulls between the two strings that it lies on.
  // Otherwise it pulls on the string that the solver found under it. The
  // written crossing is slower than the arm and would leave the force behind.
  function pullAt(out:T.Vector3,pair:boolean,bearing?:number){
    const height=points.map(q=>q.dot(out)), top=Math.max(...height);
    const lead=bearing ? bearing-1 : height.indexOf(top);
    const share=height.map((h,i)=>pair ? Math.max(0,1-(top-h)/.0006) : Number(i===lead));
    const sum=share.reduce((a,b)=>a+b);
    contact.set(0,0,0);
    points.forEach((q,i)=>contact.addScaledVector(q,share[i]!/sum));
  }
  function perform(frame:Pick<PerformanceFrame,"crossing"|"stops">,shares?:number[],p?:Posture,station?:number,drawn?:Drawn[],bearing?:number) {
    if(station!==undefined && distance!==station){
      distance=station;
      wireOrder.forEach((j,i)=>{
        const [length,,fraction]=stroke.spans[j]!;
        points[i]!.lerpVectors(notches[j]!,nuts[j]!,station/(length*fraction));
        contactDots[i]!.position.copy(points[i]!);
      });
      bowAngles();
    }
    contactDots.forEach((dot,i)=>{
      const share=shares?.[wireOrder[i]!] ?? 0;
      dot.visible=share>0;
      dot.scale.setScalar(.4+.6*Math.sqrt(share));
    });
    const i = Math.min(2,Math.floor(frame.crossing)), j = Math.min(5,Math.floor(frame.crossing*2));
    contact.lerpVectors(points[i]!,points[i+1]!,frame.crossing-i);
    bow.position.copy(contact);
    bow.rotation.y = T.MathUtils.lerp(angles[j]!,angles[j+1]!,2*frame.crossing-j);
    for (const tip of tips) tip.visible=false;
    stopStrings(p,drawn);
    if(stroke.bowDistance)stick.scale.x=(p ? -1 : 1)*hairScale;
    if(p){
      // Audience left is the seated player's right. CEL1 follows
      // the frog, while the wave solver measures from the bow tip.
      bow.position.copy(p.frog).addScaledVector(p.out,-.00054);
      bow.rotation.y=Math.atan2(-p.stick.z,p.stick.x);
      stick.position.set(0,0,0);
      pullAt(p.out,frame.stops.length===2,bearing);
      return;
    }
    for (const {string,ratio} of frame.stops) {
      const tip=tips[string]!;
      tip.visible = ratio < 1;
      tip.position.lerpVectors(notches[string]!,nuts[string]!,ratio);
    }
  }
  function strings(pixel:number,levels?:number[]) {
    wires.forEach(({pieces,after,metal,r},i)=>{
      // Keep a subpixel string from breaking up, then return to the
      // physical radius as the camera approaches the bridge.
      const scale=Math.max(gauges[i]!,.62*pixel)/r;
      after.scale.x=after.scale.z=scale;
      for(const span of pieces)span.scale.x=span.scale.z=scale;
      metal.emissiveIntensity=levels ? 1.6*Math.min(1,levels[i]!/1.5) : 0;
      const alloy=finishes.get(metal);
      if(alloy) alloy.emissiveIntensity=metal.emissiveIntensity;
    });
  }
  function openBody(open:boolean){
    front.visible=!open;
    linings.visible=open;
    shade.color.set(open ? 0xffedca : 0x140904);
    shade.emissive.set(open ? 0x593619 : 0);
    // The closed box screens its inner surface from the studio softboxes.
    const interior=finishes.get(shade);
    if(interior){
      interior.color.set(open ? 0xdda040 : 0x231804);
      interior.envMapIntensity=open ? 1.2 : .04;
    }
  }
  openBody(false);
  const pull=forceRibbon(parent,"#ffb333",stroke.rate);
  const reaction=forceRibbon(parent,"#18ffd8",stroke.rate);
  let lastSignal:ForceSample|undefined,lastPixel=0;
  function history(signal:ForceSample|undefined,pixel:number) {
    // Reusing an unchanged buffer lets idle accumulation converge.
    if(signal===lastSignal && pixel===lastPixel)return;
    lastSignal=signal;lastPixel=pixel;
    const i=signal?.string ?? 0, at=signal?.at ?? 0;
    const plane=(a:number)=>v(Math.cos(a),0,-Math.sin(a));
    const axis=plane(axes[signal?.normal ? i+4 : i]!);
    const force=signal?.normal ? signal.perpendicular : signal?.parallel;
    pull(signal?.traction,at,contact,plane(bow.rotation.y).multiplyScalar(.24),v(0,.058,0),pixel,signal?.bowPeak);
    reaction(force?.[i],at,notches[i]!,nuts[i]!.clone().sub(notches[i]!).setLength(.33),
      axis.multiplyScalar(.060),pixel,signal?.linkPeak,signal?.resultant && signal.perpendicular
        ? {values:signal.perpendicular[i]!,axis:plane(axes[i+4]!).multiplyScalar(.060)} : undefined);
  }
  return { material,finish:applyFinish,openBody, stick, contact, notches, perform, bend, feet, stressMap, pick, mark, plateField, axes, temperature, strings, history, bowPlane:()=>bow.rotation.y,
    bowCentre:points[1]!.clone().lerp(points[2]!,.5),
    plateNodes:plates.map(p=>p.n),
    edgeMarkers,bar: anchor("bass-bar","y",.038), post: anchor("soundpost","z",-.082) };
}

// The Explorer build requires the sibling renderer. An isolated Lab checkout
// and devices without WebGPU can still use the same scene through WebGL2.
export type Renderer = Pick<T.WebGLRenderer, "render" | "setDrawingBufferSize" | "shadowMap" | "dispose">;
type Lens=T.PerspectiveCamera|T.OrthographicCamera;
export type Cinematic = Awaited<ReturnType<typeof celloFilm>>;
type Studio = Renderer & Pick<T.WebGLRenderer,"toneMapping"|"toneMappingExposure"> & {
  backend:{device:GPUDevice};
  onDeviceLost:(info:{message:string})=>void;
  init():Promise<void>; renderAsync(s:T.Scene,c:T.Camera):Promise<void>;
  compileAsync(s:T.Scene,c:T.Camera):Promise<void>;
  setRenderScale(scale:number):number; getRenderScale():number;
};
type F3D = {
  createWebGPURendererClass(three: typeof import("three/webgpu"), options:{
    visualPreset:"studio"; visualStaging:"none"; autoIbl:"none"; forwardStudio:true; skinScattering:true;
    maxDraws:number; firstAdapter:{gpu:unknown;adapter:unknown};
    dof:{focusDistance:number; fStop:number; focalLengthMm:number; maxCocPx:number};
  }): new (opts: T.WebGLRendererParameters) => Studio;
};
const [loadRenderer] = Object.values(import.meta.glob<F3D>("../../../../franken_threed/tools/ingest/three_renderer.mjs"));
export { loadRenderer };

export function celloWebGL(canvas:HTMLCanvasElement){
  const gl=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:"high-performance"});
  gl.toneMapping=T.AgXToneMapping;
  gl.toneMappingExposure=1.1;
  return gl;
}

// Both players own their studio lights and reflection cards. An automatic
// floor or sky would cover the cavity and the recital's air slice.
export async function celloFilm(display:HTMLCanvasElement,api:{requestAdapter():Promise<unknown>}|undefined,
                                focusDistance:number,fStop:number,focalLengthMm:number){
  const adapter=await api?.requestAdapter();
  if(!adapter||!loadRenderer)throw Error("No WebGPU adapter");
  const [{createWebGPURendererClass},three]=await Promise.all([loadRenderer(),import("three/webgpu")]);
  const GPU=createWebGPURendererClass(three,{
    firstAdapter:{gpu:api,adapter},maxDraws:512,
    visualPreset:"studio",visualStaging:"none",autoIbl:"none",forwardStudio:true,skinScattering:true,
    dof:{focusDistance,fStop,focalLengthMm,maxCocPx:2},
  });
  const canvas=document.createElement("canvas");
  const gpu=new GPU({canvas,alpha:true,antialias:true});
  gpu.toneMapping=T.AgXToneMapping;
  gpu.toneMappingExposure=1.1;
  try{await gpu.init();}
  catch(error){gpu.dispose();throw error;}
  let resolve:ReturnType<typeof film>|undefined;
  return Object.assign(gpu,{
    expose(scene:T.Scene,camera:Lens,pass:number){
      if(pass)sample(camera,canvas.width,canvas.height,pass);
      // Native capture happens at the call. Picking, projected pressure
      // and finger labels must always see the unshifted camera.
      try{return gpu.renderAsync(scene,camera);}
      finally{if(pass)camera.updateProjectionMatrix();}
    },
    present(w:number,h:number,pass:number,live:boolean){
      const width=Math.min(canvas.width,Math.round(w*devicePixelRatio));
      const height=Math.min(canvas.height,Math.round(h*devicePixelRatio));
      if(display.width!==width)display.width=width;
      if(display.height!==height)display.height=height;
      resolve??=film(gpu.backend.device,canvas,display);
      resolve(live?"single":pass?"refine":"fresh");
    }
  });
}

export function celloStudio(gold:boolean) {
  const scene = new T.Scene(), cello = new T.Group();
  const studio=studioLights(false),polished=studioLights(true);
  scene.environment=gold ? polished : studio;
  scene.environmentIntensity=.41;
  scene.add(cello, new T.HemisphereLight(0xe0edff, 0xb26135, .18));
  const light = (pos: T.Vector3, color: number, intensity: number) => {
    const l = new T.DirectionalLight(color, intensity);
    l.position.copy(pos);
    scene.add(l);
    return l;
  };
  const key = light(v(-1.12,1.52,.73),0xffe3bb,3.08);
  key.castShadow = true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-.86,right:.86,bottom:-.96,top:.96,near:.1,far:4.5});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias = .00065;
  key.shadow.bias = -.00009;
  key.shadow.radius=4;
  light(v(.34,.47,-.8),0xffdcae,2.7);
  // What comes from below has met the wooden floor.
  light(v(.65,-.38,.52),0xc98f58,.25);
  light(v(-.84,-.28,-.67),0xc98f58,.25);
  return {scene,cello,studio,polished,key};
}

export async function celloStage(canvas: HTMLCanvasElement, stroke: Instrument, stress:ArrayBuffer) {
  const webGPU=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const label=document.getElementById("renderer")!,studioLabel="FrankenThreeD · WebGPU · Studio";
  const choice=recitalRenderer(canvas,label,!!(webGPU&&loadRenderer),studioLabel);
  const {scene,cello,studio,polished,key}=celloStudio(stroke.material==="gold-14k-px0314");
  const space=stroke.room,room=space && ("platform" in space ? hallStage(space) : roomStage(space));
  if(room)scene.add(room);
  await breath();
  const {material,finish,openBody,stick,contact,notches,bar,post,perform,feet,stressMap,pick,mark,plateField,plateNodes,axes,temperature,edgeMarkers,strings,history,bowPlane,bowCentre}=await makeCello(cello,stroke,stress);
  const axis=feet[0]!.clone().lerp(feet[1]!,.5);
  // Whole sleeves run into the coat, and whole arms into the shoulder girdle.
  // Where the player's back would cover a close view, only the arms are
  // drawn. A faded sleeve is kept for the thumb behind the neck.
  const dressed=seatedHands(cello,undefined,{fullSleeve:true,softWeb:true,bentElbow:true},UPRIGHT),
    bare=seatedHands(cello,undefined,{softWeb:true});
  await breath();
  const sitter=cellist(cello,-(stroke.room?.source[2]??STAND));
  await breath();
  function musician(p:Posture|undefined,layer:Layer,pixel:number){
    // Clothes would hide the hands from behind. Bones and tendons do not.
    // A picture that reaches up to the shoulders shows the whole player.
    const wide=lens==="player" ? playerView==="both" : framing==="full" || framing==="neck" || zoom<1;
    const covered=layer==="skin" && !wide && behindPlayer(camera.position,target);
    dressed(followThumb ? undefined : p,layer);
    bare(followThumb ? p : undefined,layer);
    sitter(followThumb || covered ? undefined : p,layer,pixel);
  }
  let playerLayer:Layer="skin", playerView="both", followThumb=false;
  let player:Posture|undefined;
  const focusHand=new T.Vector3();
  function landmark(p:Posture) {
    if(followThumb){
      const thumb=(playerView==="grip" ? p.right : p.left).digits[4]!;
      return thumb.contact.clone().lerp(thumb.pip,.5);
    }
    if(playerView==="fingers"){
      const digits=p.left.digits;
      return digits[1]!.origin.clone().lerp(digits[2]!.origin,.5)
        .addScaledVector(p.up,-.019).add(v(-.016,0,0));
    }
    if(playerView==="grip")return p.frog.clone().addScaledVector(p.out,.031).add(v(0,.031,0));
    return v(-.025,.112,0.);
  }
  const separation=feet[1]!.x-feet[0]!.x;
  const lever=axes.map((a,i)=>{
    const pt=notches[i%4]!;
    return (pt.z-axis.z)*Math.cos(a)+(pt.x-axis.x)*Math.sin(a);
  });
  const map=radiation(axis);
  map.root.traverse(part=>part.layers.set(1));
  scene.add(map.root);
  let mapped=false, lens="whole", zoom=1, heat=false;
  const relief=document.getElementById("relief")!;
  const padLocation=document.getElementById("pad-location")!;
  const labels = [bar,post].map((point,i) => ({
    point, label: document.getElementById(i ? "post" : "bar")!,
  }));
  // The focus plane passes through the selected landmark. Use a flat
  // projection only for the metric polar slice and receiver positions.
  const focus=1.65;
  // From anywhere in the hall its farthest corner stays in the picture.
  const lensCamera=new T.PerspectiveCamera(35,1,.08,stroke.room ? Math.hypot(...stroke.room.size) : 30);
  const fieldCamera=new T.OrthographicCamera(-1,1,1,-1,.08,6);
  let camera:Lens=lensCamera;
  const target = new T.Vector3();
  const layer=document.querySelector<HTMLCanvasElement>("#forces")!;
  const vectors=forcePlate(layer,lensCamera);
  const toggle=document.querySelector<HTMLButtonElement>("#show-forces")!;
  let inspection:Inspection|undefined, load=0;
  let detail=false, roll=0, framing="body";
  const moment=document.getElementById("torque")!, pair=document.getElementById("feet")!;
  let azimuth = .32, elevation = .08, span = 1.62, height = span;
  let renderer: Renderer;
  let fast:T.WebGLRenderer|undefined,native:Cinematic|undefined;
  const glShadow=key.shadow,studioShadow=glShadow.clone();
  let rendering:Promise<void>|undefined;
  let contextLost=false;
  let lastWidth=0,lastHeight=0;
  function configure() {
    lastWidth=lastHeight=0;
    key.shadow=renderer===fast?glShadow:studioShadow;
    for(const view of [lensCamera,fieldCamera,key.shadow.camera]){
      view.coordinateSystem=renderer===fast?T.WebGLCoordinateSystem:T.WebGPUCoordinateSystem;
      view.updateProjectionMatrix();
    }
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFShadowMap;
    layout();
  }
  function webgl() {
    renderer=fast=celloWebGL(canvas);
    canvas.addEventListener("webglcontextlost",event=>{
      event.preventDefault();
      if(renderer!==fast)return;
      contextLost=true;
      delete canvas.dataset.ready;
      document.getElementById("scene-error")!.textContent="Restoring the 3D view…";
    });
    // Three restores its GL resources first. Resubmit the current probes
    // even if playback is paused and no new frame would otherwise arrive.
    canvas.addEventListener("webglcontextrestored",()=>{
      if(renderer!==fast)return;
      contextLost=false;
      document.getElementById("scene-error")!.textContent="";
      resize();
    });
    configure();
  }
  async function cinematic(){
    const gpu=native=await celloFilm(choice.film,webGPU,focus,13,55);
    gpu.onDeviceLost=info=>{if(native===gpu)recover(info.message);};
    return gpu;
  }
  function recover(error:unknown){
    console.warn("Cello Cinematic unavailable",error);
    choice.unavailable();
    const old=native;native=undefined;
    if(fast){
      renderer=fast;busy=queued=contextLost=false;
      configure();draw();
    }else document.getElementById("scene-error")!.textContent="3D unavailable. The audio and force traces are still active.";
    old?.dispose();
  }
  try{webgl();}
  catch(error){
    if(!webGPU||!loadRenderer)throw error;
    renderer=await cinematic();configure();
  }
  if(fast)choice.bind(async studio=>{
    try{
      if(!studio)await rendering;
      renderer=studio?native??await cinematic():fast!;
      queued=contextLost=false;
      revision++;lateFrames=0;configure();draw();
    }catch(error){recover(error);}
  });
  function pose() {
    camera.position.copy(target).add(v(Math.sin(azimuth)*Math.cos(elevation),
      Math.sin(elevation), Math.cos(azimuth)*Math.cos(elevation)).multiplyScalar(focus));
    camera.lookAt(target);
    camera.rotateZ(roll);
    camera.updateMatrixWorld();
  }
  // renderAsync drains the renderer's whole queue. In particular, never
  // enqueue each audio tick while the first frame of a new view compiles.
  // The latest camera, probe and lens win when the pending frame finishes.
  let busy=false, queued=false, settle=0, revision=0, lateFrames=0;
  // The native node builder specializes each (object, material) for the
  // projection. Giving the orthographic lens a distinct material identity
  // keeps switching cameras from rebuilding every perspective shader.
  // Geometry, textures and the live finish remain shared.
  const polar=new WeakMap<T.Material,T.Material>();
  function polarPass(submit:()=>Promise<void>) {
    const restore=new Map<T.Mesh,T.Material>();
    const updated=new Set<T.Material>();
    try {
      cello.traverseVisible(part=>{
        if(!(part instanceof T.Mesh) || Array.isArray(part.material))return;
        const original:T.Material=part.material;
        let copy=polar.get(original);
        if(!copy){
          copy=original.clone();
          polar.set(original,copy);
        }else if(!updated.has(original))copy.copy(original);
        updated.add(original);
        restore.set(part,original);
        part.material=copy;
      });
      return submit();
    } finally {
      for(const [part,original] of restore)part.material=original;
    }
  }
  function preparePose(){
    pose();
    if(room)room.visible=(lens==="whole" || lens==="player") && camera.position.y>-(stroke.room!.source[2])+.02;
    const pixel=height/Math.max(canvas.clientHeight,1);
    musician(lens==="whole" || lens==="player" ? player : undefined,lens==="player" ? playerLayer : "skin",pixel);
    // Commit the readout and mesh from one probe, even when the audio
    // clock has delivered several samples during the last GPU frame.
    // The small bridge makes way for close-ups and phase plots.
    if(inspection)stressMap(heat,inspection,lens==="whole" && !detail && !layer.hidden && !inspection.signal.phase);
    if(inspection)plateField(inspection);
    if(heat)mark(lensCamera,canvas);
    const show=!layer.hidden && lens!=="air" && lens!=="player" && lens!=="modes" && !detail;
    const signal=show ? inspection?.signal : undefined;
    temperature(camera,pixel,show && lens!=="power" ? inspection?.rise : undefined,inspection?.bridgeSide);
    edgeMarkers(camera,pixel,lens==="whole" && framing==="bow-detail" ? inspection?.edge : undefined);
    history(lens==="whole" ? signal : undefined,pixel);
    strings(pixel,heat || lens==="power" ? undefined : signal?.levels);
    vectors(lens,signal,contact,stroke.bowDistance ? bowPlane() : 0,notches,axes,feet,load,heat,lever);
  }
  function draw(pass=0) {
    window.clearTimeout(settle);
    if(pass&&document.hidden)return;
    if (lens==="spectrum" || contextLost || (choice.returning&&renderer!==fast)) return;
    if (busy) { queued=true; return; }
    const active=lens, submitted=revision,live=!!inspection?.live;
    const hasMap=mapped;
    const done=()=>{
      if (submitted===revision && active===lens && (active!=="air" || hasMap)) {
        choice.show(renderer!==fast);
        const name=renderer===fast?"WebGL 2 · Fast":studioLabel;
        if(canvas.dataset.renderer!==name)canvas.dataset.renderer=label.textContent=name;
        canvas.dataset.ready=active;
        canvas.removeAttribute("aria-busy");
      }
      busy=false;
      if(choice.returning&&renderer!==fast)return;
      if (queued) { queued=false; draw(); }
      else if (pass+1<stillSamples && submitted===revision && !live && renderer===native && !document.hidden)
        settle=window.setTimeout(()=>draw(pass+1),pass?24:120);
    };
    // Reproject the frozen geometry. Rebuilding hands and fields here
    // would upload the same mesh again on every exposure.
    if(!pass)preparePose();
    if ("renderAsync" in renderer) {
      busy=true;
      const gpu=renderer as Cinematic;
      // Preserve overlay resolution if the moving image needs fewer pixels.
      if(!live)lateFrames=0;
      const scale=lateFrames>=6 ? .8 : 1;
      if(gpu.getRenderScale()!==scale)gpu.setRenderScale(scale);
      const started=performance.now();
      const submit=()=>gpu.expose(scene,camera,pass);
      rendering=(camera===fieldCamera ? polarPass(submit) : submit()).then(()=>{
        if(renderer!==gpu || contextLost)return;
        const elapsed=performance.now()-started;
        if(live && lateFrames<6)lateFrames=queued && elapsed>40 ? lateFrames+1 : 0;
        if(submitted===revision && !choice.returning)gpu.present(lastWidth,lastHeight,pass,live);
        done();
      }).catch(error=>{
        if(renderer!==gpu || contextLost)return;
        busy=false; queued=false;
        recover(error);
      });
    } else { renderer.render(scene,camera); done(); }
    if(pass)return;
    if (lens==="air") map.project(camera,canvas);
    // Follow the same solved pad as the load panel, including a
    // middle-phalanx bearing on the stick rather than the fingertip.
    const tracked=inspection?.tracked;
    padLocation.hidden=true;
    if(lens==="player" && player && tracked){
      const digit=player.left.digits.find(d=>d.probe===tracked) ??
                  player.right.digits.find(d=>d.probe===tracked);
      if(digit){
        const p=digit.contact.clone().project(camera);
        padLocation.hidden=Math.max(Math.abs(p.x),Math.abs(p.y),Math.abs(p.z))>1;
        padLocation.classList.toggle("lifted",!tracked.force);
        padLocation.style.left=(1+p.x)*50+"%";
        padLocation.style.top=(canvas.offsetTop+(1-p.y)*canvas.clientHeight/2)+"px";
      }
    }
    for (const {point,label} of labels) {
      label.hidden = lens!=="inside";
      if (label.hidden) continue;
      const p = point.clone().project(camera);
      if (Math.abs(p.y)>.85 || Math.abs(p.x)>.61) { label.hidden=true; continue; }
      label.style.left = ((1+p.x)*50)+"%";
      label.style.top = (canvas.offsetTop + (1-p.y)*canvas.clientHeight/2)+"px";
    }
  }
  function layout() {
    const w = Math.max(1,canvas.clientWidth), h = Math.max(1,canvas.clientHeight);
    if(w!==lastWidth || h!==lastHeight){
      lastWidth=w;lastHeight=h;
      // At 1× output resolve a complete 2×2 footprint per pixel. A
      // fractional 2.5× scale gave alternating weights on fine wires.
      // Apply the new size and pixel ratio atomically. Otherwise the old
      // viewport also gets a full set of targets at the new pixel ratio.
      const ratio=Math.min(Math.max(2,Math.min(3,window.devicePixelRatio)),Math.sqrt(2850000/(w*h)));
      renderer.setDrawingBufferSize(w,h,ratio);
    }
    const aspect = w / Math.max(h,1);
    const portrait=lens==="whole" && framing==="full";
    const body=lens==="whole" && framing==="body";
    roll=room && lens==="whole" ? 0 : portrait ? T.MathUtils.lerp(.23,.83,T.MathUtils.smoothstep(aspect,.75,1.4))
      : body ? T.MathUtils.lerp(.18,.59,T.MathUtils.smoothstep(aspect,.7,1.38)) : 0;
    height = lens==="air" ? Math.max(span,2.66/aspect)/zoom : portrait && room ?
      Math.max(1.93,1.08/aspect)/zoom : portrait ?
      Math.max(1.42*Math.cos(roll)+.145, (1.4*Math.sin(roll)+.29)/aspect)/zoom :
      span*Math.max(1,.8/aspect)/zoom;
    if(lens==="air"){
      camera=fieldCamera;
      fieldCamera.top=height/2;fieldCamera.bottom=-height/2;
      fieldCamera.left=-height*aspect/2;fieldCamera.right=-fieldCamera.left;
      fieldCamera.updateProjectionMatrix();
    } else {
      camera=lensCamera;
      lensCamera.fov=T.MathUtils.radToDeg(2*Math.atan(height/(2*focus)));
      lensCamera.aspect=aspect;
      lensCamera.updateProjectionMatrix();
    }
  }
  function resize() {
    layout();
    draw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  let drag: {id:number;x:number;y:number;pan:boolean;moved:boolean} | undefined;
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{
    if(drag || !e.isPrimary || (e.button!==0 && e.button!==2))return;
    canvas.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,pan:e.button===2 || e.shiftKey,moved:false};
    canvas.style.cursor=drag.pan ? "move" : "grabbing";
  };
  canvas.onlostpointercapture=e=>{
    if(e.pointerId===drag?.id){drag=undefined;canvas.style.cursor="";}
  };
  canvas.onpointerup=e=>{
    if(heat && drag?.id===e.pointerId && !drag.pan && !drag.moved){
      const rect=canvas.getBoundingClientRect();
      pick(lensCamera,new T.Vector2(2*(e.clientX-rect.left)/rect.width-1,1-2*(e.clientY-rect.top)/rect.height));
      draw();
    }
  };
  // Camera-plane coordinates in metres. Use the actual view basis,
  // including the portrait roll, for both pan and cursor-centred zoom.
  function translate(x:number,y:number) {
    pose();
    const axis=new T.Vector3();
    target.addScaledVector(axis.setFromMatrixColumn(camera.matrixWorld,0),x);
    target.addScaledVector(axis.setFromMatrixColumn(camera.matrixWorld,1),y);
  }
  function orbit(dx: number, dy: number) {
    azimuth -= (dx*Math.cos(roll)+dy*Math.sin(roll))*.009;
    elevation = T.MathUtils.clamp(elevation+(dy*Math.cos(roll)-dx*Math.sin(roll))*.009,-1.52,1.52);
    draw();
  }
  function pan(dx:number,dy:number) {
    const scale=height/Math.max(canvas.clientHeight,1);
    translate(-dx*scale,dy*scale);
    draw();
  }
  canvas.onpointermove = e => {
    if(!drag || e.pointerId!==drag.id)return;
    if(!drag.moved && Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<3)return;
    drag.moved=true;
    (drag.pan ? pan : orbit)(e.clientX-drag.x,e.clientY-drag.y);
    drag.x=e.clientX;drag.y=e.clientY;
  };
  canvas.addEventListener("wheel",e=>{
    if(e.ctrlKey || e.metaKey || !e.deltaY)return;
    e.preventDefault();
    const rect=canvas.getBoundingClientRect();
    const dy=e.deltaY*(e.deltaMode===1 ? 16 : e.deltaMode===2 ? rect.height : 1);
    const before=height;
    distance(zoom*Math.exp(-T.MathUtils.clamp(dy*.0018,-.45,.45)),false);
    const delta=(before-height)/rect.height;
    translate((e.clientX-rect.left-rect.width/2)*delta,(rect.top+rect.height/2-e.clientY)*delta);
    draw();
  },{passive:false});
  canvas.onkeydown = e => {
    if(e.key==="Home"){e.preventDefault();reset();return;}
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    (e.shiftKey ? pan : orbit)(e.key === "ArrowLeft" ? -12 : e.key === "ArrowRight" ? 12 : 0,
          e.key === "ArrowUp" ? 12 : e.key === "ArrowDown" ? -12 : 0);
  };
  const closer=document.querySelector<HTMLButtonElement>("#closer")!;
  const farther=document.querySelector<HTMLButtonElement>("#farther")!;
  const frames=document.querySelectorAll<HTMLButtonElement>(".camera button");
  toggle.onclick=()=>{
    layer.hidden=!layer.hidden;
    toggle.setAttribute("aria-pressed",String(!layer.hidden));
    draw();
  };
  function frameCello() {
    detail=framing==="neck" || framing==="bow-detail";
    const body=framing==="body";
    for(const button of frames)button.setAttribute("aria-pressed",String(button.id===framing));
    if(framing==="bow-detail"){
      target.copy(bowCentre);
      span=.145;
      elevation=-.64;
      azimuth=.15;
      return;
    }
    target.set(0,detail ? .365 : body ? -.206 : room ? -.163 : -.058,detail ? -.055 : body ? .049 : -.039);
    span=detail ? .704 : body ? .855 : 1.46;
    elevation=detail ? .045 : body ? -.32 : room ? .12 : -.23;
    azimuth=detail ? 1.12 : body ? .395 : room ? .326 : .49;
  }
  function distance(value:number, redraw=true) {
    zoom=T.MathUtils.clamp(value,.5,6);
    closer.disabled=zoom>=6;
    farther.disabled=zoom<=.5;
    layout();
    if (redraw) draw();
  }
  closer.onclick=()=>distance(zoom*1.24);
  farther.onclick=()=>distance(zoom/1.24);
  function reset(redraw=true) {
    detail=false;
    if (heat) { target.set(0,-.214,.064); span=.164; elevation=-1.14; azimuth=-.12; }
    else if(lens==="player"){
      focusHand.copy(player ? landmark(player) : v(0,0,0));
      target.copy(focusHand);
      // Look past the heel of the bow or round the back of the neck.
      // The usual knuckle views hide both opposing pads.
      // The cello's edge stands before the bow's thumb from farther round.
      if(followThumb && playerView==="grip"){span=.165; elevation=-.99; azimuth=-1.64;}
      else if(followThumb){span=.156; elevation=.1; azimuth=-3.24;}
      else if(playerView==="fingers"){span=.205; elevation=.18; azimuth=-1.28;}
      else if(playerView==="grip"){span=.226; elevation=.35; azimuth=1.18;}
      else {span=1.13; elevation=.10; azimuth=-.30;}
    }
    else if (lens==="power") { target.set(0,-.206,.095); span=.223; elevation=-.88; azimuth=.19; }
    else if (lens==="bridge") { target.set(0,-.19,.070); span=.29; elevation=-.86; azimuth=-.34; }
    else if (lens==="inside") { target.set(0,-.18,-.04); span=.77; elevation=-.72; azimuth=-.56; }
    else if (lens==="modes") { target.set(0,-.188,-.045); span=1.03; elevation=-.28; azimuth=.68; }
    else if (lens==="air") { target.copy(axis).add(v(0,0,.46)); span=1.87; elevation=.83; azimuth=0; }
    else frameCello();
    distance(1,redraw);
  }
  document.getElementById("reset-view")!.onclick=()=>reset();
  document.getElementById("turn-plate")!.onclick=()=>{
    azimuth+=Math.PI;
    draw();
  };
  for(const button of frames)button.onclick=()=>{
    framing=button.id;
    frameCello();
    distance(1);
  };
  // The shaders compile beside the page, and the first picture finds them ready.
  if(fast)await fast.compileAsync(scene,lensCamera);
  return {
    plateNodes,
    focusPlayer(view:string,layer:Layer,thumb:boolean){
      playerLayer=layer;
      if(view!==playerView || thumb!==followThumb){
        playerView=view;
        followThumb=thumb;
        if(lens==="player")reset(false);
      }
      if(lens==="player")draw();
    },
    async prepareComparison() {
      if(contextLost || !("renderAsync" in renderer) || lens!=="whole" || inspection?.live)return;
      const gpu=renderer as Cinematic;
      // Include the whole fan and both ends of the instrument in the
      // compilation frustum, even before the first time slice arrives.
      const preview=new T.OrthographicCamera(-2,2,2,-2,.08,6);
      preview.position.set(0,1.5,1.5);
      preview.lookAt(axis);
      preview.layers.enable(1);
      preview.updateMatrixWorld();
      // compileAsync captures material selection before yielding. No frame
      // is drawn or presented by compilation. Restore the live selection
      // before another event or animation tick can observe the other finish.
      const previous=scene.environment;
      await polarPass(()=>gpu.compileAsync(scene,preview));
      for(const orthographic of [false,true]){
        // Give foreground input a turn between the two projections.
        await new Promise(resolve=>window.setTimeout(resolve,100));
        if(contextLost || renderer!==gpu || lens!=="whole" || inspection?.live || scene.environment!==previous)return;
        let task;
        try {
          finish(previous===studio);
          scene.environment=previous===studio ? polished : studio;
          task=orthographic ? polarPass(()=>gpu.compileAsync(scene,preview))
            : gpu.compileAsync(scene,lensCamera);
        } finally {
          finish(previous===polished);
          scene.environment=previous;
        }
        await task;
      }
    },
    material(isGold:boolean,bytes:ArrayBuffer,spans?:Instrument["spans"]) {
      material(isGold,bytes,spans);
      scene.environment=isGold ? polished : studio;
      mapped=false;
      fieldCamera.layers.disable(1);
      // A pending frame may still contain the other body's finish and
      // load vectors. Only a render submitted after this swap can reveal it.
      revision++;
      delete canvas.dataset.ready;
      canvas.setAttribute("aria-busy","true");
    },
    attach(air:Air) {
      map.replace(air);
      mapped=true;
      fieldCamera.layers.enable(1);
    },
    view(name: string, showStress:boolean) {
      revision++;
      lens=name;
      layer.hidden=name!=="power" && toggle.getAttribute("aria-pressed")!=="true";
      detail=false;
      delete canvas.dataset.ready;
      heat=name==="bridge" && showStress;
      openBody(name==="inside");
      for (const {label} of labels) label.hidden=name!=="inside";
      // update() will submit the first frame after changing materials.
      reset(false);
    },
    update(position:number,released:boolean,probe:Inspection,frame?:PerformanceFrame) {
      if (lens==="spectrum") return;
      stick.visible=lens!=="modes" && lens!=="power";
      stick.position.x = position+(frame?.bowOffset ?? 0);
      stick.position.z = released ? (frame ? .004 : .025) : 0;
      player=probe.gesture && anatomy(probe.gesture);
      if(player && lens==="player"){
        const next=landmark(player);
        target.sub(focusHand).add(next);
        focusHand.copy(next);
      }
      if (frame) perform(frame,stick.visible && lens!=="player" ? probe.shares : undefined,player,frame.station,undefined,probe.bearing);
      const outside=lens==="air";
      if (outside && mapped) map.update(probe.index,probe.live,probe.pair,relief.getAttribute("aria-pressed")==="true");
      inspection=probe;
      // Link probes are forces on strings. Negate for the bridge and
      // take moments about the line through the two tied foot centres.
      const torque=probe.links.reduce((sum,f,i)=>sum-lever[i]!*f,0);
      const force=torque/separation;
      load=force;
      if (lens==="inside") {
        moment.textContent=(torque*1000).toFixed(1)+" mN·m";
        pair.textContent="±"+Math.abs(force).toFixed(2)+" N";
      }
      draw();
    },
  };
}
