import * as T from "three";
import shell from "../../../data/instruments/geometry/cello-castelbarco-1697-shell/shell-assembly-h12.5-outline-r24-bem.tsv?raw";
import assembly from "../../../data/instruments/geometry/cello-castelbarco-1697-shell/cello-quartet.assembly?raw";
import type { Stroke } from "./celloTrace";
import type { PerformanceFrame } from "./celloPrelude";
import { alongGrain, type Air } from "./celloAcoustics";
import { radiation } from "./celloRadiation";
export type Inspection = {
  links:number[]; index:number; live:boolean; pair:boolean;
  moment?:Float64Array;
};
type Instrument = Pick<Stroke,"spans"|"bowStation"> & {
  bowDistance?:number;
  weight?:{string:number; distance:number; mass:number};
};

const v = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
type Part = { name: string; thickness: number; vertices: T.Vector3[]; normals: T.Vector3[]; faces: number[] };

// Use the same midsurfaces, holes and projected bridge landmarks as assemble-shell.
// The rotation from specimen XYZ to screen coordinates is (X, Z, -Y).
function parts(): Part[] {
  const result: Part[] = [];
  for (const row of shell.split("\n")) {
    const [kind, a, b, c, d, e, f] = row.split("\t");
    if (kind === "component")
      result.push({ name: a!, thickness: Number(c), vertices: [], normals: [], faces: [] });
    const part = result.at(-1)!;
    if (kind === "node") {
      part.vertices.push(v(Number(a), Number(c), -Number(b)));
      part.normals.push(v(Number(d), Number(f), -Number(e)).normalize());
    }
    if (kind === "tri") part.faces.push(Number(a), Number(b), Number(c));
  }
  return result;
}

function surface(p: Part) {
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
      pt.clone().addScaledVector(normal,p.thickness/2).toArray(positions,3*i);
      vertex(pt.clone().addScaledVector(normal,-p.thickness/2));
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
  if (p.name === "bridge" || p.name === "bass-bar") return flat(geometry);
  geometry.setAttribute("normal", new T.Float32BufferAttribute(p.normals.flatMap(n => n.toArray()), 3));
  return geometry;
}

function flat(g: T.BufferGeometry) {
  const triangles = g.toNonIndexed();
  triangles.computeVertexNormals();
  return triangles;
}

function varnish(maple=false) {
  const width = 1024, height = 1024;
  const data = new Uint8Array(width * height * 4);
  const finish = new Uint8Array(data.length);
  const sin=Math.sin, cos=Math.cos;
  const lines=Array.from({length:width},(_,i)=>Math.abs(i-width/2));
  const curl=lines.map(x=>1.8*sin(.022*x)+.69*sin(.074*x));
  const chroma=lines.map(x=>.026*cos(.043*x)+.027*sin(.132*x)+.034*sin(.79*x));
  let seed=173;
  for (let y = 0; y < height; y++) {
    const drift=1.1*sin(y*.012)+.8*sin(y*.043);
    const band=y*.56+1.4*sin(y*.08)+.7*sin(y*.22);
    for (let x = 0; x < width; x++) {
      const a=lines[x]!, u=a+drift+.4*sin(y*.029+curl[x]!);
      seed=(1664525*seed+1013904223)>>>0;
      const speck=seed/4294967296-.5;
      const grain=.5+.5*sin(1.53*u+curl[x]!+speck*.38);
      const latewood=grain**7;
      const flame=sin(band+.022*a+curl[x]!+drift*.74+.9*cos(.035*y+.05*a));
      // Book-matched figure on maple, longitudinal growth rings on spruce.
      const figure=maple ? .105*flame-.08*latewood : .012*flame-.19*latewood;
      const edge=Math.min(1,(a/480)**2+((y-428)/480)**4);
      const wear=.5+.5*sin(.026*y+.011*x+2*sin(.043*x))*cos(y*.023);
      const dye=.88+figure+chroma[x]!+.092*speck-.37*edge+.13*wear;
      const k=(y*width+x)*4;
      data[k]=Math.min(250,196*dye);
      data[k+1]=Math.min(220,80*dye**1.7+21*wear);
      data[k+2]=Math.min(170,28*dye**2+6*wear);
      data[k+3]=255;
      finish[k+1]=140+65*wear+38*latewood;
      finish[k+3]=255;
    }
  }
  const map = new T.DataTexture(data, width, height);
  const gloss = new T.DataTexture(finish, width, height);
  map.colorSpace = T.SRGBColorSpace;
  for (const tex of [map,gloss]) {
    tex.generateMipmaps = true;
    tex.minFilter = T.LinearMipmapLinearFilter;
    tex.magFilter = T.LinearFilter;
    tex.needsUpdate = true;
  }
  return new T.MeshPhysicalMaterial({ map, roughnessMap:gloss, clearcoat: maple ? .34 : .46,
    clearcoatRoughness: maple ? .38 : .32, roughness: .65, side: T.DoubleSide });
}

// A small linear HDR studio panorama. Broad reflectors give the
// curved varnish moving highlights without a photographic backdrop.
function studioLights() {
  const width=256, height=128;
  const data=new Uint16Array(width*height*4);
  for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
    const phi=(x/width-.5)*Math.PI*2, lat=(y/height-.5)*Math.PI;
    const box=(u:number,v:number,w:number,h:number)=>
      Math.exp(-(((phi-u)/w)**8+((lat-v)/h)**8));
    const warm=6*box(2.68,.38,.19,.7)+3*box(1.55,1.05,.48,.18);
    const cool=4*box(.27,.16,.11,.94)+2*box(-.65,.52,.3,.52);
    const fill=.035+.044*(1+Math.sin(lat));
    const k=4*(y*width+x);
    data[k]=T.DataUtils.toHalfFloat(fill+warm+.72*cool);
    data[k+1]=T.DataUtils.toHalfFloat(fill+.9*warm+.86*cool);
    data[k+2]=T.DataUtils.toHalfFloat(fill+.76*warm+cool);
    data[k+3]=T.DataUtils.toHalfFloat(1);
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

// Keep the true f-hole perimeters. Interior zone boundaries share edges
// geometrically even when the shell table gives them separate local IDs.
function rim(parent: T.Group, components: Part[], mat: T.Material) {
  const boundary = new Map<string,[T.Vector3,T.Vector3]>();
  for (const part of components.filter(p => p.name.startsWith("top-"))) {
    for (let k=0; k<part.faces.length; k+=3) {
      for (let i=0; i<3; i++) {
        const a = part.vertices[part.faces[k+i]!]!, b = part.vertices[part.faces[k+(i+1)%3]!]!;
        const key = [a.toArray().join(),b.toArray().join()].sort().join("/");
        if (boundary.has(key)) boundary.delete(key);
        else boundary.set(key,[a,b]);
      }
    }
  }
  const edge = new T.InstancedMesh(new T.CylinderGeometry(.00145,.00145,1,8),mat,boundary.size);
  const pose = new T.Object3D();
  let index=0;
  for (const [a,b] of boundary.values()) {
    pose.position.copy(a).lerp(b,.5);
    pose.quaternion.setFromUnitVectors(v(0,1,0),b.clone().sub(a).normalize());
    pose.scale.y=a.distanceTo(b)+.0006;
    pose.updateMatrix();
    edge.setMatrixAt(index++,pose.matrix);
  }
  parent.add(edge);
  // Inlaid border follows the actual outside seam. F-hole edges belong
  // to the interior zones and never receive an inlay.
  const ring=components.find(p=>p.name==="top-ring1")!;
  const outer=new Set(ring.vertices);
  const outline=Array.from(boundary.values()).filter(([a,b])=>outer.has(a)&&outer.has(b));
  const strip=new T.InstancedMesh(new T.CylinderGeometry(.00088,.00088,1,6),mat,outline.length);
  const roll=new T.InstancedMesh(new T.CylinderGeometry(.00235,.00235,1,10),
    new T.MeshStandardMaterial({color:0xb86020,roughness:.34}),outline.length);
  const inset=(p:T.Vector3)=>v(p.x*.974,(p.y+.18)*.984-.18,p.z+.002);
  outline.forEach(([a,b],i)=>{
    for (const m of [roll,strip]) {
      const u=m===roll ? a : inset(a), w=m===roll ? b : inset(b);
      pose.position.copy(u).lerp(w,.5);
      pose.quaternion.setFromUnitVectors(v(0,1,0),w.clone().sub(u).normalize());
      pose.scale.y=u.distanceTo(w)+.0008;
      pose.updateMatrix();
      m.setMatrixAt(i,pose.matrix);
    }
  });
  parent.add(strip,roll);
  return roll;
}

function makeCello(parent: T.Group, stroke: Instrument, stress:ArrayBuffer) {
  const wood = varnish();
  const figured = varnish(true);
  const finish = (color: number, metalness = .06) => new T.MeshStandardMaterial({
    color, roughness: .4, metalness, side: T.DoubleSide,
  });
  const maple = finish(0xf1c990), ebony = finish(0x211b19), silver = finish(0xe4e0d6, .5);
  const brass = finish(0xf5be6a, .42), black = finish(0x100f10);
  const front = new T.Group();
  parent.add(front);
  const components = parts();
  const bridge = components.find(p => p.name === "bridge")!;
  const bridgeMesh=mesh(parent,surface(bridge),maple);
  const componentsXY=new Float32Array(stress,4);
  const count=bridge.faces.length/3;
  if (new DataView(stress).getUint32(0)!==0x42524732 || count*8!==componentsXY.length)
    throw new Error("Bridge stress data does not match the mesh");
  const basis=new Float32Array(4*count);
  const heat=new T.MeshBasicMaterial({side:T.DoubleSide,vertexColors:true,toneMapped:false});
  const colors=new T.BufferAttribute(new Float32Array(bridgeMesh.geometry.getAttribute("position").count*3),3);
  colors.setUsage(T.DynamicDrawUsage);
  bridgeMesh.geometry.setAttribute("color",colors);
  for (let i=6*count;i<colors.count;i++) colors.setXYZ(i,.22,.13,.08);
  const stressKey=document.querySelector(".stress-key")!;
  const value=document.getElementById("stress-value")!;
  const ink=new T.Color();
  function stressMap(active:boolean,probe:Inspection) {
    bridgeMesh.material=active ? heat : maple;
    if (!active) return;
    let peak=0;
    const rms=!!probe.moment;
    stressKey.classList.toggle("rms",rms);
    for (let i=0;i<count;i++) {
      const pa=alongGrain(basis,4*i,probe.links,probe.moment);
      peak=Math.max(peak,Math.abs(pa));
      const s=Math.min(1,Math.sqrt(Math.abs(pa)/50000));
      const cool=pa<0;
      if (rms) {
        if (s<.4) ink.set(0x131e36).lerp(blue,s/.4);
        else if (s<.75) ink.copy(blue).lerp(teal,(s-.4)/.35);
        else ink.copy(teal).lerp(gold,(s-.75)*4);
      } else if (s<.55) ink.set(0x242e48).lerp(cool ? blue : red,s/.55);
      else ink.copy(cool ? blue : red).lerp(cool ? ice : gold,(s-.55)/.45);
      // surface() emits one triangle per element on each face before the walls.
      for (let j=0;j<3;j++) {
        colors.setXYZ(i*3+j,ink.r,ink.g,ink.b);
        colors.setXYZ((i+count)*3+j,ink.r,ink.g,ink.b);
      }
    }
    colors.needsUpdate=true;
    value.textContent="Peak "+(peak/1000).toFixed(1)+" kPa";
  }
  const blue=new T.Color(0x206ad9), teal=new T.Color(0x42dad2), red=new T.Color(0xbf5935);
  const ice=new T.Color(0x79ecff), gold=new T.Color(0xffe689);
  const shade = finish(0x291410);
  const roll=rim(front,components,finish(0x381809));
  parent.add(roll);
  for (const p of components) {
    if (p===bridge) continue;
    const top = p.name.startsWith("top-");
    const inside = ["bass-bar", "soundpost"].includes(p.name);
    const geometry = surface(p);
    mesh(top ? front : parent, geometry, inside ? maple : top ? wood : figured);
    if (p.name.startsWith("back-") || p.name === "rib") {
      const lining = geometry.clone();
      const pts = lining.getAttribute("position");
      p.vertices.forEach((pt,i) => {
        const q = pt.clone().addScaledVector(p.normals[i]!, -p.thickness/2);
        pts.setXYZ(i,q.x,q.y,q.z);
      });
      mesh(parent,lining,shade);
    }
  }
  const rows=shell.split("\n");
  const feet:T.Vector3[]=[];
  for (let i=0;i<rows.length;i++) {
    if (!rows[i]!.startsWith("tie\t") || rows[i]!.split("\t")[2]!=="bridge") continue;
    const nodes=rows[i+2]!.split(/\s+/).slice(1).map(Number);
    feet.push(nodes.reduce((p,k)=>p.add(bridge.vertices[k]!),v(0,0,0)).divideScalar(nodes.length));
  }
  feet.sort((a,b)=>a.x-b.x);
  const notches = assembly.split("\n").filter(row => row.startsWith("bridge ")).map(row => {
    const [,x,y] = row.split(/\s+/).map(Number);
    const d = (pt: T.Vector3) => (pt.x-x!)**2 + (pt.z+y!)**2;
    return bridge.vertices.reduce((best, pt) => d(pt) < d(best) ? pt : best);
  });

  // Display fittings are outside the reduced shell. String centre lines
  // respect the actual speaking and afterlength spans, including the long G.
  const nuts: T.Vector3[] = [];
  notches.forEach((b,i) => {
    const [length,radius,station] = stroke.spans[i]!;
    const stop = (x: number, z: number, span: number, sign: number) =>
      v(x, b.y + sign * Math.sqrt(span**2 - (x-b.x)**2 - (z-b.z)**2), z);
    const nut = stop(b.x * .52, .042, length * station, 1);
    const tail = stop(b.x * .72, .068, length * (1-station), -1);
    nuts.push(nut);
    const r = Math.max(radius, .00062);
    rod(parent, nut, b, r, r, i === 0 ? brass : silver);
    rod(parent, b, tail, r, r, silver);
    if (stroke.weight?.string === i) {
      // Annular brass sleeve. The point mass in the solver is at its centre.
      const axis = tail.clone().sub(b).normalize();
      const half = .005;
      const outer = Math.sqrt(r*r + stroke.weight.mass/(8500*Math.PI*2*half));
      const centre = b.clone().addScaledVector(axis,stroke.weight.distance);
      const at = (mm:number)=>centre.clone().addScaledVector(axis,mm*.001);
      rod(parent,at(-5),at(5),outer,outer,brass);
      for (const edge of [-4,4]) rod(parent,at(edge-.35),at(edge+.35),outer+.0001,outer+.0001,black);
    }
    rod(parent, tail, tail.clone().add(v(0,-.016,-.003)), .002, .002, brass);
    const adjuster=tail.clone().add(v(0,-.02,.002));
    rod(parent,adjuster,adjuster.clone().add(v(0,0,.009)),.002,.002,brass);
    mesh(parent,new T.CylinderGeometry(.004,.004,.004,16),silver,
      adjuster.clone().add(v(0,0,.009))).rotation.x=Math.PI/2;
    rod(parent, nut, nut.clone().add(v(0,-.002,-.009)), .002, .003, black);
  });
  // Tapered fingerboard, neck heel, pegbox, scroll, tailpiece and spike.
  rod(parent, v(0,.138,-.035), v(0,.222,.004), .036,.024,wood);
  rod(parent, v(0,.19,-.003), v(0,.49,.018), .026,.019,maple);
  const board = rod(parent, v(0,-.102,.084), v(0,.478,.033), .031,.017,black);
  board.scale.z = .34;
  rod(parent, v(0,.473,.021), v(0,.61,-.025), .021,.017,wood);
  for (let i=0; i<4; i++) {
    const side = i%2 ? -1 : 1;
    const y = .491 + i*.031, z = .013 - i*.01;
    rod(parent, v(-side*.024,y,z), v(side*.052,y,z), .005,.005,ebony);
    rod(parent, v(side*.035,y,z), v(side*.038,y,z), .008,.008,brass);
    const nut=nuts[[2,3,1,0][i]!]!;
    rod(parent,nut,v(side*.009,y,z+.006),.00065,.00065,silver);
    mesh(parent, new T.SphereGeometry(.014, 16, 12), ebony, v(side*.052,y,z)).scale.set(.73,1,.55);
  }
  for (const side of [-1,1]) {
    const spiral = Array.from({length:70}, (_,i) => {
      const t = .19*i, r = .036 - .00048*i;
      return v(side*(.012 + i*.00024), .631-r*Math.cos(t), -.016+r*Math.sin(t));
    });
    mesh(parent, new T.TubeGeometry(new T.CatmullRomCurve3(spiral), 84, .006, 8), wood);
  }
  rod(parent, v(-.016,.63,-.016), v(.016,.63,-.016), .031,.031,wood);
  const tailpiece = rod(parent, v(0,-.327,.058), v(0,-.517,.015), .031,.012,ebony);
  tailpiece.scale.z = .42;
  for (const side of [-1,1])
    rod(parent,v(side*.009,-.5,.015),v(side*.007,-.555,-.038),.002,.002,black);
  rod(parent, v(0,-.547,-.059), v(0,-.581,-.059), .015,.01,black);
  rod(parent, v(0,-.581,-.059), v(0,-.67,-.059), .003,.003,silver);
  rod(parent, v(0,-.666,-.059), v(0,-.681,-.059), .007,.008,black);

  const bow = new T.Group(), stick = new T.Group();
  parent.add(bow);
  bow.add(stick);
  const contact = nuts[0]!.clone().lerp(notches[0]!, stroke.bowStation / stroke.spans[0]![2]);
  bow.position.copy(contact);
  bow.rotation.y = .145;
  const hair = finish(0xffe4ba);
  mesh(stick, new T.BoxGeometry(.65,.010,.0011), hair, v(-.325,0,.001));
  const arc = [v(-.65,0,.018),v(-.46,0,.011),v(-.19,0,.012),v(.054,0,.024)];
  mesh(stick, new T.TubeGeometry(new T.CatmullRomCurve3(arc), 56,.0038,10), finish(0x863e20));
  rod(stick, v(-.65,0,.001), v(-.65,0,.018), .003,.006,maple);
  mesh(stick, new T.BoxGeometry(.047,.011,.021), ebony, v(.021,0,.012));
  mesh(stick, new T.BoxGeometry(.009,.012,.01), silver, v(.002,0,.005));
  rod(stick, v(.044,0,.024), v(.066,0,.024), .005,.005,silver);
  const anchor = (name: string, axis:"y"|"z", value: number) => components.find(p => p.name === name)!.vertices
    .reduce((a,b) => Math.abs(b[axis]-value) < Math.abs(a[axis]-value) ? b : a);
  if (stroke.bowDistance) stick.scale.x = .61/.65;
  const tips = notches.map(()=> {
    const dot = new T.Mesh(new T.SphereGeometry(.009,16,12),new T.MeshBasicMaterial({color:0xffc274}));
    dot.visible = false;
    parent.add(dot);
    return dot;
  });
  const points = [2,1,0,3].map(i=>{
    const [length,,station] = stroke.spans[i]!;
    return notches[i]!.clone().lerp(nuts[i]!, (stroke.bowDistance ?? 0)/(length*station));
  });
  // Use the slope of the actual bridge arc at each notch. At the
  // half-way positions the ribbon touches both adjacent strings.
  const slopes = points.slice(0,3).map((p,i)=>{
    const q=points[i+1]!;
    return Math.atan2(p.z-q.z,q.x-p.x);
  });
  const angles = [slopes[0]!-(slopes[1]!-slopes[0]!)/2, slopes[0]!,
    (slopes[0]!+slopes[1]!)/2, slopes[1]!, (slopes[1]!+slopes[2]!)/2,
    slopes[2]!, slopes[2]!+(slopes[2]!-slopes[1]!)/2];
  // The shell and the stress solves use D G C A here. For the Prelude
  // each string vibrates in its single-stop bow plane. The separate
  // open D experiment drives the assembly's horizontal direction.
  const axes=[4,2,0,6].map(i=>stroke.bowDistance ? angles[i]! : 0);
  for (let i=0;i<basis.length;i++) {
    const a=axes[i%4]!;
    basis[i]=componentsXY[2*i]!*Math.cos(a)+componentsXY[2*i+1]!*Math.sin(a);
  }
  function perform(frame:PerformanceFrame) {
    const i = Math.min(2,Math.floor(frame.crossing)), j = Math.min(5,Math.floor(frame.crossing*2));
    contact.lerpVectors(points[i]!,points[i+1]!,frame.crossing-i);
    bow.position.copy(contact);
    bow.rotation.y = T.MathUtils.lerp(angles[j]!,angles[j+1]!,2*frame.crossing-j);
    for (const tip of tips) tip.visible=false;
    for (const {string,ratio} of frame.stops) {
      const tip=tips[string]!;
      tip.visible = ratio < 1;
      tip.position.lerpVectors(notches[string]!,nuts[string]!,ratio);
    }
  }
  return { front, stick, contact, notches, shade, perform, feet, stressMap, axes, bowPlane:()=>bow.rotation.y,
    bar: anchor("bass-bar","y",-.035), post: anchor("soundpost","z",-.082) };
}

// The Explorer build requires the sibling renderer. An isolated Lab checkout
// and devices without WebGPU can still use the same scene through WebGL2.
type Renderer = Pick<T.WebGLRenderer, "render" | "setSize" | "setPixelRatio" | "shadowMap" | "dispose">;
type F3D = {
  createWebGPURendererClass(three: typeof import("three/webgpu")): new (opts: T.WebGLRendererParameters) =>
    Renderer & { init(): Promise<void>; renderAsync(s: T.Scene,c: T.Camera): Promise<void> };
};
const [loadRenderer] = Object.values(import.meta.glob<F3D>("../../../../franken_threed/tools/ingest/three_renderer.mjs"));

export async function celloStage(canvas: HTMLCanvasElement, stroke: Instrument, stress:ArrayBuffer) {
  const scene = new T.Scene(), cello = new T.Group();
  scene.environment=studioLights();
  scene.environmentIntensity=.8;
  scene.add(cello, new T.HemisphereLight(0xfff5e6, 0xa1b3cb, .46));
  const light = (pos: T.Vector3, color: number, intensity: number) => {
    const l = new T.DirectionalLight(color, intensity);
    l.position.copy(pos);
    scene.add(l);
    return l;
  };
  const key = light(v(-.61,.75,.9),0xffead5,2.6);
  key.castShadow = true;
  key.shadow.mapSize.set(1024,1024);
  Object.assign(key.shadow.camera,{left:-.72,right:.72,bottom:-.72,top:.72,near:.1,far:3});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias = .0015;
  key.shadow.bias = -.0002;
  light(v(.9,.42,-.5),0xffcf95,2.2);
  light(v(.7,-.5,1),0xd8eaff,.55);
  light(v(-.9,-.25,-.27),0x93cfff,1.7);
  const {front, stick, contact, notches, shade, bar, post, perform, feet, stressMap, axes, bowPlane} = makeCello(cello, stroke,stress);
  const axis=feet[0]!.clone().lerp(feet[1]!,.5);
  const separation=feet[1]!.x-feet[0]!.x;
  const lever=notches.map((pt,i)=>(pt.z-axis.z)*Math.cos(axes[i]!)+(pt.x-axis.x)*Math.sin(axes[i]!));
  let map:ReturnType<typeof radiation>|undefined, lens="whole", zoom=1, heat=false;
  const labels = [bar,post].map((point,i) => ({
    point, label: document.getElementById(i ? "post" : "bar")!,
  }));
  const camera = new T.OrthographicCamera(-1,1,1,-1,.01,6);
  const target = new T.Vector3();
  const arrow = (color: number) => {
    // Mesh shafts stay legible on high density displays and in front of
    // the bow hair. Length and direction remain in the force's local axis.
    const a = new T.Group();
    const ink = new T.MeshBasicMaterial({color,depthTest:false,depthWrite:false});
    const shaft = new T.Mesh(new T.CylinderGeometry(1,1,1,8),ink);
    const head = new T.Mesh(new T.ConeGeometry(1,1,12),ink);
    const dot = new T.Mesh(new T.SphereGeometry(1,12,8),ink);
    for (const part of [shaft,head,dot]) {
      a.add(part);
      part.renderOrder = 3;
    }
    scene.add(a);
    return (origin:T.Vector3, fraction:number, vertical=false, angle=0) => {
      const pixel = height / Math.max(canvas.clientHeight,1);
      const length = height*.24*Math.abs(fraction);
      const tip = Math.min(length*.6,pixel*11);
      a.position.copy(origin);
      a.rotation.set(vertical ? Math.sign(fraction)*Math.PI/2 : 0,angle,
        vertical ? 0 : -Math.sign(fraction)*Math.PI/2);
      a.visible = fraction !== 0;
      shaft.scale.set(pixel*1.65,length-tip,pixel*1.65);
      shaft.position.y = (length-tip)*.5;
      head.scale.set(tip*.55,tip,tip*.55);
      head.position.y = length - tip*.5;
      dot.scale.setScalar(3*pixel);
    };
  };
  const pull = arrow(0xffbf72), reaction = arrow(0x6ddac1);
  const lowFoot=arrow(0xffbd64), highFoot=arrow(0x7ad6ff);
  const moment=document.getElementById("torque")!, pair=document.getElementById("feet")!;
  let azimuth = .32, elevation = .08, span = 1.62, height = span;
  let renderer: Renderer;
  function configure() {
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFShadowMap;
    layout();
  }
  function webgl() {
    renderer = new T.WebGLRenderer({canvas, alpha: true, antialias: true});
    configure();
    canvas.dataset.renderer = "WebGL 2";
  }
  if (loadRenderer && "gpu" in navigator) {
    try {
      const [{ createWebGPURendererClass }, three] = await Promise.all([loadRenderer(), import("three/webgpu")]);
      const GPU = createWebGPURendererClass(three);
      const gpu = new GPU({canvas, alpha: true, antialias: true});
      renderer = gpu;
      await gpu.init();
      configure();
      pose();
      await gpu.renderAsync(scene,camera);
      canvas.dataset.renderer = "FrankenThreeD · WebGPU";
    } catch (error) {
      console.warn("FrankenThreeD could not initialize the cello",error);
      renderer!?.dispose();
      // A canvas that acquired a WebGPU context cannot also host WebGL.
      const fresh = canvas.cloneNode(false) as HTMLCanvasElement;
      canvas.replaceWith(fresh);
      canvas = fresh;
      webgl();
    }
  } else webgl();
  document.getElementById("renderer")!.textContent = canvas.dataset.renderer!;
  function pose() {
    camera.position.copy(target).add(v(2*Math.sin(azimuth)*Math.cos(elevation),
      2*Math.sin(elevation), 2*Math.cos(azimuth)*Math.cos(elevation)));
    camera.lookAt(target);
  }
  // renderAsync drains the renderer's whole queue. In particular, never
  // enqueue each audio tick while the first frame of a new view compiles.
  // The latest camera, probe and lens win when the pending frame finishes.
  let busy=false, queued=false;
  function draw() {
    if (lens==="spectrum") return;
    if (busy) { queued=true; return; }
    const active=lens;
    const hasMap=!!map;
    const done=()=>{
      if (active===lens && (active!=="air" || hasMap))
        canvas.dataset.ready=active;
      busy=false;
      if (queued) { queued=false; draw(); }
    };
    pose();
    if ("renderAsync" in renderer) {
      busy=true;
      const gpu=renderer as Renderer & {renderAsync(s:T.Scene,c:T.Camera):Promise<void>};
      gpu.renderAsync(scene,camera).then(done,error=>{
        busy=false; queued=false;
        console.error(error);
        document.getElementById("scene-error")!.textContent="The renderer stopped. Reload the studio to retry.";
      });
    } else { renderer.render(scene,camera); done(); }
    if (lens==="air") map?.project(camera,canvas);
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
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(w,h,false);
    const aspect = w / Math.max(h,1);
    height = lens==="air" ? Math.max(span,2.66/aspect) : span * Math.max(1,.8/aspect)/zoom;
    camera.top = height/2; camera.bottom = -height/2;
    camera.left = -height*aspect/2; camera.right = -camera.left;
    camera.updateProjectionMatrix();
  }
  function resize() {
    layout();
    draw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  let drag: [number,number] | undefined;
  canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); drag = [e.clientX, e.clientY]; };
  canvas.onlostpointercapture = () => { drag = undefined; };
  function orbit(dx: number, dy: number) {
    if (lens==="air") return;
    azimuth -= dx*.009;
    elevation = T.MathUtils.clamp(elevation+dy*.009,-1.35,1.35);
    draw();
  }
  canvas.onpointermove = e => {
    if (drag) { orbit(e.clientX-drag[0],e.clientY-drag[1]); drag = [e.clientX,e.clientY]; }
  };
  canvas.onkeydown = e => {
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    orbit(e.key === "ArrowLeft" ? -12 : e.key === "ArrowRight" ? 12 : 0,
          e.key === "ArrowUp" ? 12 : e.key === "ArrowDown" ? -12 : 0);
  };
  const closer=document.querySelector<HTMLButtonElement>("#closer")!;
  const farther=document.querySelector<HTMLButtonElement>("#farther")!;
  function distance(value:number, redraw=true) {
    zoom=T.MathUtils.clamp(value,.7,2.8);
    closer.disabled=zoom>=2.8;
    farther.disabled=zoom<=.7;
    layout();
    if (redraw) draw();
  }
  closer.onclick=()=>distance(zoom*1.24);
  farther.onclick=()=>distance(zoom/1.24);
  return {
    attach(air:Air) {
      map=radiation(air,axis);
      map.root.visible=lens==="air";
      scene.add(map.root);
    },
    view(name: string, showStress:boolean) {
      lens=name;
      delete canvas.dataset.ready;
      heat=name==="bridge" && showStress;
      if (map) map.root.visible=name==="air";
      front.visible = name !== "inside";
      shade.color.set(front.visible ? 0x291410 : 0x995d34);
      for (const {label} of labels) label.hidden=name!=="inside";
      if (heat) { target.set(0,-.214,.060); span=.164; elevation=-1.04; azimuth=-.17; }
      else if (name === "bridge") { target.set(0,-.18,.075); span=.36; elevation=-.72; azimuth=-.29; }
      else if (name === "inside") { target.set(0,-.18,-.04); span=.85; elevation=-.61; azimuth=-.41; }
      else if (name === "air") { target.copy(axis).add(v(0,0,.46)); span=1.98; elevation=1.04; azimuth=0; }
      else { target.set(0,0,0); span=1.49; elevation=.08; azimuth=.32; }
      // update() will submit the first frame after changing materials.
      distance(1,false);
    },
    update(position: number, string: number, bow: number, link: number, released: boolean,
           probe:Inspection, frame?:PerformanceFrame) {
      if (lens==="spectrum") return;
      if (frame) perform(frame);
      stressMap(heat,probe);
      stick.position.x = position;
      stick.position.z = released ? (frame ? .004 : .025) : 0;
      const outside=lens==="air";
      if (outside) map?.update(probe.index,probe.live,probe.pair);
      pull(contact, outside ? 0 : bow,false,frame ? bowPlane() : 0);
      reaction(notches[string]!, outside ? 0 : link,false,axes[string]!);
      // Link probes are forces on strings. Negate for the bridge and
      // take moments about the line through the two tied foot centres.
      const torque=probe.links.reduce((sum,f,i)=>sum-lever[i]!*f,0);
      const force=torque/separation;
      const shaft=lens==="inside" ? Math.tanh(force/1.4) : 0;
      lowFoot(feet[0]!,shaft,true);
      highFoot(feet[1]!,-shaft,true);
      if (lens==="inside") {
        moment.textContent=(torque*1000).toFixed(1)+" mN·m";
        pair.textContent="±"+Math.abs(force).toFixed(2)+" N";
      }
      draw();
    },
  };
}
