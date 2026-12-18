import * as T from "three";
import shell from "../../../data/instruments/geometry/cello-castelbarco-1697-shell/shell-assembly-h12.5-outline-r24-bem.tsv?raw";
import assembly from "../../../data/instruments/geometry/cello-castelbarco-1697-shell/cello-quartet.assembly?raw";
import type { Stroke } from "./celloTrace";
import type { PerformanceFrame } from "./celloPrelude";
import { alongGrain, type Air } from "./celloAcoustics";
import { radiation, fieldMap } from "./celloRadiation";
import { bowModel, carvedBridge, plate, varnish } from "./luthier";
import { forcePlate, forceRibbon, type ForceSample } from "./forcePlate";
export type Inspection = {
  signal:ForceSample;
  links:number[]; index:number; live:boolean; pair:boolean;
  moment?:Float64Array; rise?:number[]; bridgeSide?:boolean;
};
type Instrument = Pick<Stroke,"spans"|"bowStation"|"rate"> & {
  material?:string;
  bowDistance?:number;
  ribbon?:boolean;
  nut?:[number,number,number][];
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

// A small linear HDR studio panorama. Broad reflectors give the
// curved varnish moving highlights without a photographic backdrop.
function studioLights(metal:boolean) {
  const width=512, height=256;
  const data=new Uint16Array(width*height*4);
  for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
    const phi=(x/width-.5)*Math.PI*2, lat=(y/height-.5)*Math.PI;
    const box=(u:number,v:number,w:number,h:number)=>
      Math.exp(-(((phi-u)/w)**8+((lat-v)/h)**8));
    // Two tall strip lights, black flags, a low bounce and a narrow
    // overhead skylight. High contrast keeps the arch visible in gold.
    const warm=10*box(2.88,.22,.055,.9)+3*box(2.68,.22,.031,.81)
      +8*box(1.55,1.12,1.2,.105)+1.4*box(1.8,-.71,.84,.12)
      +(metal ? 7 : 1.8)*box(2.29,.22,metal ? .056 : .024,.72);
    const cool=7*box(.14,.05,.055,1.05)+6*box(-.68,.65,.25,.45)
      +2.1*box(.88,.27,.042,.82)+(metal?1.55:0)*box(1.81,-.06,.103,.69);
    const fill=.008+.018*(1+Math.sin(lat));
    const k=4*(y*width+x);
    data[k]=T.DataUtils.toHalfFloat(fill+warm+.42*cool);
    data[k+1]=T.DataUtils.toHalfFloat(fill+.81*warm+.72*cool);
    data[k+2]=T.DataUtils.toHalfFloat(fill+.54*warm+cool);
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

function makeCello(parent: T.Group, stroke: Instrument, stress:ArrayBuffer) {
  const wood = varnish();
  const figured = varnish(true);
  const finish = (color: number, metalness = .06) => new T.MeshStandardMaterial({
    color, roughness: .4, metalness, side: T.DoubleSide,
  });
  const maple = finish(0xe2b776), silver = finish(0xebe4d5, .82);
  const brass = finish(0xf5be6a, .75), black = finish(0x100e12);
  const ebony=new T.MeshPhysicalMaterial({color:0x1a1311,roughness:.31,
    clearcoat:.35,clearcoatRoughness:.18,side:T.DoubleSide});
  black.roughness=.29;
  silver.roughness=.21;
  const front = new T.Group();
  parent.add(front);
  const components = parts();
  const bridge = components.find(p => p.name === "bridge")!;
  const bridgeMesh=mesh(parent,surface(bridge),maple);
  const count=bridge.faces.length/3;
  const width=stroke.ribbon ? 8 : 4;
  const basis=new Float32Array(width*count);
  const elementView=document.getElementById("elements")!;
  const signed=fieldMap(false), power=fieldMap(true);
  const rawSigned=fieldMap(false,false), rawPower=fieldMap(true,false);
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
  const value=document.getElementById("stress-value")!;
  function stressMap(active:boolean,probe:Inspection) {
    carving.visible=!active;
    bridgeMesh.visible=active;
    bridgeMesh.material=heat;
    if (!active) return;
    let peak=0;
    const rms=!!probe.moment;
    const raw=elementView.getAttribute("aria-pressed")==="true";
    stressKey.classList.toggle("rms",rms);
    heat.map=raw ? (rms?rawPower:rawSigned) : (rms?power:signed);
    nodal.fill(0);
    for (let i=0;i<count;i++) {
      const pa=alongGrain(basis,width*i,probe.links,probe.moment);
      peak=Math.max(peak,Math.abs(pa));
      stressPa[i]=pa;
      for(let j=0;j<3;j++)nodal[bridge.faces[3*i+j]!]!+=pa*areas[i]!;
    }
    // Area-weighted recovery for the contour view only. Peak and raw
    // elements always come from the original element stresses. The back
    // triangle has opposite winding. No stresses are solved on the walls.
    for(let i=0;i<count;i++)for(let j=0;j<3;j++){
      const node=bridge.faces[3*i+j]!;
      const pa=raw ? stressPa[i]! : nodal[node]!/weights[node]!;
      const u=rms ? pa/50000 : .5+pa/100000;
      uv.setXY(i*3+j,u,.5);
      uv.setXY((i+count)*3+2-j,u,.5);
    }
    for(let i=6*count;i<uv.count;i++)uv.setXY(i,rms?0:.5,.5);
    uv.needsUpdate=true;
    value.textContent="Peak "+(peak/1000).toFixed(1)+" kPa";
  }
  const shade = finish(0x1c0b08,0);
  shade.roughness=.83;
  shade.map=wood.map;
  shade.normalMap=wood.normalMap;
  plate(front,components,true,wood);
  plate(parent,components,false,figured);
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

  const carving=carvedBridge(parent,notches,feet);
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
      mesh(parent,new T.ExtrudeGeometry(outline,{depth:.122,bevelEnabled:false}),maple,v(0,0,-.123));
    }
  }
  // The Prelude exports the four slots in shell coordinates. The
  // separate open-D experiment keeps its original unequal lengths.
  const nuts: T.Vector3[] = [];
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
    const after=rod(parent,b,tail,r,r,metal);
    const silk=finish([0x973416,0x214260,0x803427,0x344542][i]!);
    rod(parent,tail,tail.clone().lerp(b,.145),r*1.5,r*1.3,silk);
    if (stroke.weight?.string === i) {
      // Equal-volume sleeve. The point mass in the solver is at its centre.
      const axis = tail.clone().sub(b).normalize();
      const half = .005;
      const density=stroke.material==="gold-14k-px0314" ? 13600 : 8500;
      const outer = Math.sqrt(r*r + stroke.weight.mass/(density*Math.PI*2*half));
      const centre = b.clone().addScaledVector(axis,stroke.weight.distance);
      const at = (mm:number)=>centre.clone().addScaledVector(axis,mm*.001);
      rod(parent,at(-5),at(5),outer,outer,brass);
      for (const edge of [-4,4]) rod(parent,at(edge-.35),at(edge+.35),outer+.0001,outer+.0001,black);
    }
    // Individual fine tuners. The string ends in a hook above an
    // inset lever, with a turned, fluted thumb screw behind the saddle.
    const pivot=tail.clone().add(v(0,-.016,-.003));
    rod(parent,tail,pivot,.0017,.0023,brass);
    rod(parent,tail.clone().add(v(-.003,0,0)),tail.clone().add(v(.003,0,0)),.002,.002,silver);
    const hub=(z:number)=>pivot.clone().add(v(0,0,z));
    rod(parent,hub(-.003),hub(.003),.0048,.0035,black);
    rod(parent,hub(.003),hub(.01),.0017,.0017,silver);
    rod(parent,hub(.007),hub(.008),.0036,.0036,brass);
    const knob=new T.CylinderGeometry(.004,.004,.0036,48);
    const pos=knob.getAttribute("position");
    for(let j=0;j<pos.count;j++){
      const a=Math.atan2(pos.getX(j),pos.getZ(j));
      const radius=1+.064*Math.cos(24*a);
      pos.setXYZ(j,radius*pos.getX(j),pos.getY(j),radius*pos.getZ(j));
    }
    knob.computeVertexNormals();
    mesh(parent,knob,ebony,hub(.0098)).rotation.x=Math.PI/2;
    rod(parent,hub(.0116),hub(.012),.0021,.0018,brass);
    return {span,after,metal,r};
  });
  const station=nuts[0]!.y;
  fingerboard(parent,station,black,figured);
  // Hollow, recurved pegbox. Wind each string on the shaft on its own
  // side of the channel. The two cheeks grow into the volute.
  const cheeks=[
    [0,16,-29,-56],[10,17,-23,-58],[17,17.5,-24,-58],
    [35,17.5,-26,-59],[58,17,-32,-64],[86,16,-44,-77],
    [109,15,-55,-88],[124,14,-60,-92],[140,13,-57,-93],
    [154,12,-50,-90],[171,11,-43,-84],
  ] as const;
  loft(parent,cheeks.map(([s,w,z,b])=>{
    const at=(x:number,d:number)=>v(.001*x,station+.001*s,.001*d);
    return [at(-w,b+3),at(-w,z),at(-w+5,z),at(-w+5,b+7),
            at(w-5,b+7),at(w-5,z),at(w,z),at(w,b+3),
            at(w-2,b),at(0,b-1),at(2-w,b)];
  }),figured);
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
    const grip=loft(parent,[[38,5,4],[41,8,4.5],[45,13,5.1],[51,15,5],[56,14,4.2],
      [61,10,3.6],[64,5,3.1],[64.5,2.6,2.5]].map(([x,w,h])=>
      Array.from({length:36},(_,j)=>{
        const t=j*Math.PI/18;
        return v(side*x!*.001,w!*.001*Math.cos(t),h!*.001*Math.sin(t));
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
  // Carved spiral cheeks, with a raised edge running inward to the eye.
  const eye=v(0,station+.164,-.060);
  const core=rod(parent,eye.clone().setX(-.012),eye.clone().setX(.012),.029,.029,figured);
  core.scale.z=.92;
  for (const side of [-1,1]) {
    const spiral=(t:number,r:number,x:number)=>
      v(side*x,eye.y-r*Math.cos(t),eye.z+r*Math.sin(t));
    const lip:T.Vector3[]=[];
    const turns=Array.from({length:129},(_,i)=>{
      const u=i/128,t=4*Math.PI*u-.45,r=.032-.027*u,x=.011+.017*u;
      lip.push(spiral(t,r,x));
      return [spiral(t,r,x),spiral(t,r-.003,x-.002),spiral(t,r*.52,x-.003),
              spiral(t,r*.52,.009),spiral(t,r,.009)];
    });
    loft(parent,turns,figured);
    mesh(parent,new T.TubeGeometry(new T.CatmullRomCurve3(lip),144,.0012,8),wood);
    rod(parent,eye.clone().setX(side*.012),eye.clone().setX(side*.031),.009,.006,figured);
  }
  const tip=Math.max(...tails.map(p=>p.y))+.001;
  const saddle=new T.CatmullRomCurve3(Array.from({length:25},(_,i)=>{
    const x=(i-12)*.0025;
    return v(x,tip-.004,.073-6*x*x);
  }));
  mesh(parent,new T.TubeGeometry(saddle,32,.0014,10),brass);
  const tailProfile=new T.CatmullRomCurve3([v(.032,tip,.073),v(.031,tip-.019,.070),
    v(.022,-.383,.058),v(.015,-.421,.046),v(.012,-.469,.031),
    v(.014,-.510,.022),v(.012,-.528,.017)]);
  const tailSections=tailProfile.getPoints(56);
  loft(parent,tailSections.map(({x:w,y,z})=>Array.from({length:48},(_,i)=>{
    const t=2*Math.PI*i/48,x=w*Math.cos(t);
    return v(x,y,z-.006+.006*Math.sin(t)-6*x*x+.002*(1-Math.abs(x/w)));
  })),ebony);
  for(const side of [-1,1]){
    const line=tailSections.map(({x:w,y,z})=>v(side*w*.86,y,z-.00275-6*(.86*w)**2));
    mesh(parent,new T.TubeGeometry(new T.CatmullRomCurve3(line),72,.00043,8),brass);
  }
  for (const side of [-1,1])
    rod(parent,v(side*.009,-.5,.015),v(side*.007,-.555,-.038),.002,.002,black);
  rod(parent, v(0,-.547,-.059), v(0,-.581,-.059), .015,.01,black);
  rod(parent, v(0,-.56,-.059), v(0,-.563,-.059), .014,.014,brass);
  rod(parent, v(0,-.579,-.059), v(0,-.583,-.059), .009,.007,silver);
  rod(parent, v(0,-.581,-.059), v(0,-.67,-.059), .003,.003,silver);
  rod(parent, v(0,-.666,-.059), v(0,-.681,-.059), .007,.008,black);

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
        roughness:original===shade ? .52 : brushed ? .31 : plateFinish ? .185 : .16,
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
  bowModel(stick,ribbonWidth,ebony,silver);
  const anchor = (name: string, axis:"y"|"z", value: number) => components.find(p => p.name === name)!.vertices
    .reduce((a,b) => Math.abs(b[axis]-value) < Math.abs(a[axis]-value) ? b : a);
  if (stroke.bowDistance) stick.scale.x = .61/.65;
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
  // each string also vibrates perpendicular to the hair. The separate
  // open D experiment drives the assembly's horizontal direction.
  const axes=[4,2,0,6].map(i=>stroke.bowDistance ? angles[i]! : 0);
  if (stroke.ribbon) axes.push(...axes.map(a=>a+Math.PI/2));
  function material(isGold:boolean,bytes:ArrayBuffer) {
    const componentsXY=new Float32Array(bytes,4);
    const tag=isGold ? 0x42524741 : 0x42524732; // BRGA or BRG2
    if (new DataView(bytes).getUint32(0)!==tag || count*8!==componentsXY.length)
      throw new Error("Bridge stress data does not match the mesh");
    for (let i=0;i<basis.length;i++) {
      const a=axes[i%width]!;
      const k=2*(4*Math.floor(i/width)+i%4);
      basis[i]=componentsXY[k]!*Math.cos(a)+componentsXY[k+1]!*Math.sin(a);
    }
    for(const part of surfaces) part.mesh.material=isGold ? part.alloy : part.original;
  }
  material(stroke.material==="gold-14k-px0314",stress);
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
  function strings(pixel:number,levels?:number[]) {
    wires.forEach(({span,after,metal,r},i)=>{
      // Keep a subpixel string from breaking up, then return to the
      // physical radius as the camera approaches the bridge.
      const scale=Math.max(1,.62*pixel/r);
      span.scale.x=span.scale.z=after.scale.x=after.scale.z=scale;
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
  function history(signal:ForceSample|undefined,pixel:number) {
    const i=signal?.string ?? 0, at=signal?.at ?? 0;
    const plane=(a:number)=>v(Math.cos(a),0,-Math.sin(a));
    const axis=plane(axes[i]!);
    const force=signal?.normal ? signal.perpendicular : signal?.parallel;
    pull(signal?.traction,at,contact,plane(bow.rotation.y).multiplyScalar(.29),v(0,.084,0),pixel,signal?.bowPeak);
    reaction(force?.[i],at,notches[i]!,nuts[i]!.clone().sub(notches[i]!).setLength(.39),
      axis.multiplyScalar(.071),pixel,signal?.linkPeak);
  }
  return { material,openBody, stick, contact, notches, perform, feet, stressMap, axes, temperature, strings, history, bowPlane:()=>bow.rotation.y,
    bar: anchor("bass-bar","y",.038), post: anchor("soundpost","z",-.082) };
}

// The Explorer build requires the sibling renderer. An isolated Lab checkout
// and devices without WebGPU can still use the same scene through WebGL2.
type Renderer = Pick<T.WebGLRenderer, "render" | "setSize" | "setPixelRatio" | "shadowMap" | "dispose">;
type Cinematic = Renderer & {
  init():Promise<void>; renderAsync(s:T.Scene,c:T.Camera):Promise<void>;
  setRenderScale(scale:number):number; getRenderScale():number;
};
type F3D = {
  createWebGPURendererClass(three: typeof import("three/webgpu"), options:{
    visualPreset:"cinematic"; visualStaging:"none"; autoIbl:"none"; agxLook:"punchy";
    idleRefine:"auto"; idleMaxSamples:number;
    dof:{focusDistance:number; fStop:number; focalLengthMm:number; maxCocPx:number};
  }): new (opts: T.WebGLRendererParameters) => Cinematic;
};
const [loadRenderer] = Object.values(import.meta.glob<F3D>("../../../../franken_threed/tools/ingest/three_renderer.mjs"));

export async function celloStage(canvas: HTMLCanvasElement, stroke: Instrument, stress:ArrayBuffer) {
  const scene = new T.Scene(), cello = new T.Group();
  const studio=studioLights(false),polished=studioLights(true);
  scene.environment=stroke.material==="gold-14k-px0314" ? polished : studio;
  scene.environmentIntensity=.36;
  scene.add(cello, new T.HemisphereLight(0xdee8ff, 0x9b6649, .16));
  const light = (pos: T.Vector3, color: number, intensity: number) => {
    const l = new T.DirectionalLight(color, intensity);
    l.position.copy(pos);
    scene.add(l);
    return l;
  };
  const key = light(v(-.97,-.38,.77),0xffeedb,2.1);
  key.castShadow = true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-.72,right:.72,bottom:-.72,top:.72,near:.1,far:3});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias = .00065;
  key.shadow.bias = -.00009;
  key.shadow.radius=3;
  light(v(.46,.4,-.8),0xffb15b,3.55);
  light(v(.82,-.53,.46),0xb7d4ff,.68);
  light(v(-.84,-.28,-.67),0x8dcaff,3);
  const {material,openBody,stick,contact,notches,bar,post,perform,feet,stressMap,axes,temperature,strings,history,bowPlane}=makeCello(cello,stroke,stress);
  const axis=feet[0]!.clone().lerp(feet[1]!,.5);
  const separation=feet[1]!.x-feet[0]!.x;
  const lever=axes.map((a,i)=>{
    const pt=notches[i%4]!;
    return (pt.z-axis.z)*Math.cos(a)+(pt.x-axis.x)*Math.sin(a);
  });
  let map:ReturnType<typeof radiation>|undefined, lens="whole", zoom=1, heat=false;
  const relief=document.getElementById("relief")!;
  const labels = [bar,post].map((point,i) => ({
    point, label: document.getElementById(i ? "post" : "bar")!,
  }));
  // The focus plane passes through the selected landmark. Use a flat
  // projection only for the metric polar slice and receiver positions.
  const focus=1.65;
  const lensCamera=new T.PerspectiveCamera(35,1,.08,6);
  const fieldCamera=new T.OrthographicCamera(-1,1,1,-1,.08,6);
  let camera:T.Camera=lensCamera;
  const target = new T.Vector3();
  const layer=document.querySelector<HTMLCanvasElement>("#forces")!;
  const vectors=forcePlate(layer,lensCamera);
  const toggle=document.querySelector<HTMLButtonElement>("#show-forces")!;
  let inspection:Inspection|undefined, load=0;
  let detail=false, roll=0, framing="body";
  const moment=document.getElementById("torque")!, pair=document.getElementById("feet")!;
  let azimuth = .32, elevation = .08, span = 1.62, height = span;
  let renderer: Renderer;
  function configure() {
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFShadowMap;
    layout();
  }
  function webgl() {
    const fallback=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
    fallback.toneMapping=T.AgXToneMapping;
    fallback.toneMappingExposure=1.1;
    renderer=fallback;
    configure();
    canvas.dataset.renderer = "WebGL 2";
  }
  if (loadRenderer && "gpu" in navigator) {
    try {
      const [{ createWebGPURendererClass }, three] = await Promise.all([loadRenderer(), import("three/webgpu")]);
      // Own the studio reflection cards and backdrop. Automatic ground
      // or sky would obscure the air slice and the open cavity.
      const GPU = createWebGPURendererClass(three,{
        visualPreset:"cinematic",visualStaging:"none",autoIbl:"none",
        agxLook:"punchy",idleRefine:"auto",idleMaxSamples:16,
        dof:{focusDistance:focus,fStop:8,focalLengthMm:65,maxCocPx:4},
      });
      const gpu = new GPU({canvas, alpha: true, antialias: true});
      renderer = gpu;
      await gpu.init();
      configure();
      pose();
      await gpu.renderAsync(scene,camera);
      canvas.dataset.renderer = "FrankenThreeD · WebGPU · Cinematic";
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
  function draw(remaining=5) {
    window.clearTimeout(settle);
    if (lens==="spectrum") return;
    if (busy) { queued=true; return; }
    const active=lens, submitted=revision;
    const hasMap=!!map;
    const done=()=>{
      if (submitted===revision && active===lens && (active!=="air" || hasMap)) {
        canvas.dataset.ready=active;
        canvas.removeAttribute("aria-busy");
      }
      busy=false;
      if (queued) { queued=false; draw(); }
      // Give cinematic temporal AA a few samples after a jump or camera
      // cut. New input cancels the tail. Never poll a stationary scene.
      else if (remaining && active===lens && !inspection?.live && "renderAsync" in renderer)
        settle=window.setTimeout(()=>draw(remaining-1),remaining===5 ? 100 : 16);
    };
    pose();
    const show=!layer.hidden && lens!=="air" && !detail;
    const pixel=height/Math.max(canvas.clientHeight,1);
    const signal=show ? inspection?.signal : undefined;
    temperature(camera,pixel,show ? inspection?.rise : undefined,inspection?.bridgeSide);
    history(lens==="whole" ? signal : undefined,pixel);
    strings(pixel,heat ? undefined : signal?.levels);
    vectors(lens,signal,contact,stroke.bowDistance ? bowPlane() : 0,notches,axes,feet,load,heat,lever);
    if ("renderAsync" in renderer) {
      busy=true;
      const gpu=renderer as Cinematic;
      // Preserve the output canvas and overlay resolution. Let cinematic
      // temporal reconstruction help during sustained playback backlog,
      // restoring native resolution as soon as the listener pauses.
      const live=inspection?.live;
      if(!live)lateFrames=0;
      const scale=lateFrames>=6 ? .8 : 1;
      if(gpu.getRenderScale()!==scale)gpu.setRenderScale(scale);
      const started=performance.now();
      gpu.renderAsync(scene,camera).then(()=>{
        if(live && lateFrames<6)lateFrames=queued && performance.now()-started>40 ? lateFrames+1 : 0;
        done();
      },error=>{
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
    renderer.setPixelRatio(Math.min(2,Math.sqrt(1650000/(w*h))));
    renderer.setSize(w,h,false);
    const aspect = w / Math.max(h,1);
    const portrait=lens==="whole" && framing==="full";
    const body=lens==="whole" && framing==="body";
    roll=portrait ? T.MathUtils.lerp(.23,.83,T.MathUtils.smoothstep(aspect,.75,1.4))
      : body ? T.MathUtils.lerp(.28,.71,T.MathUtils.smoothstep(aspect,.7,1.38)) : 0;
    height = lens==="air" ? Math.max(span,2.66/aspect) : portrait ?
      Math.max(1.48*Math.cos(roll)+.17, (1.4*Math.sin(roll)+.29)/aspect)/zoom :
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
  const frames=document.querySelectorAll<HTMLButtonElement>(".camera button");
  toggle.onclick=()=>{
    layer.hidden=!layer.hidden;
    toggle.setAttribute("aria-pressed",String(!layer.hidden));
    draw();
  };
  function frameCello() {
    detail=framing==="neck";
    const body=framing==="body";
    for(const button of frames)button.setAttribute("aria-pressed",String(button.id===framing));
    target.set(0,detail ? .365 : body ? -.178 : -.025,detail ? -.055 : body ? .049 : -.039);
    span=detail ? .72 : body ? .698 : 1.46;
    elevation=detail ? .045 : body ? -.43 : -.18;
    azimuth=detail ? .99 : body ? .51 : .46;
  }
  function distance(value:number, redraw=true) {
    zoom=T.MathUtils.clamp(value,.7,2.8);
    // At higher magnification keep the heel under the viewer's eye.
    if (lens==="whole" && detail)
      target.y=T.MathUtils.lerp(.365,.206,T.MathUtils.smoothstep(zoom,1,2.8));
    closer.disabled=zoom>=2.8;
    farther.disabled=zoom<=.7;
    layout();
    if (redraw) draw();
  }
  closer.onclick=()=>distance(zoom*1.24);
  farther.onclick=()=>distance(zoom/1.24);
  for(const button of frames)button.onclick=()=>{
    framing=button.id;
    frameCello();
    distance(1);
  };
  return {
    material(isGold:boolean,bytes:ArrayBuffer) {
      material(isGold,bytes);
      scene.environment=isGold ? polished : studio;
      // A pending frame may still contain the other body's finish and
      // load vectors. Only a render submitted after this swap can reveal it.
      revision++;
      delete canvas.dataset.ready;
      canvas.setAttribute("aria-busy","true");
    },
    attach(air:Air) {
      if (map) { map.replace(air); return; }
      map=radiation(air,axis);
      map.root.visible=lens==="air";
      scene.add(map.root);
    },
    view(name: string, showStress:boolean) {
      revision++;
      lens=name;
      detail=false;
      delete canvas.dataset.ready;
      heat=name==="bridge" && showStress;
      if (map) map.root.visible=name==="air";
      openBody(name==="inside");
      for (const {label} of labels) label.hidden=name!=="inside";
      if (heat) { target.set(0,-.214,.060); span=.165; elevation=-1.22; azimuth=-.19; }
      else if (name === "bridge") { target.set(0,-.19,.070); span=.29; elevation=-.86; azimuth=-.34; }
      else if (name === "inside") { target.set(0,-.18,-.04); span=.77; elevation=-.72; azimuth=-.56; }
      else if (name === "air") { target.copy(axis).add(v(0,0,.46)); span=1.87; elevation=.83; azimuth=0; }
      else frameCello();
      // update() will submit the first frame after changing materials.
      distance(1,false);
    },
    update(position:number,released:boolean,probe:Inspection,frame?:PerformanceFrame) {
      if (lens==="spectrum") return;
      if (frame) perform(frame);
      stressMap(heat,probe);
      stick.position.x = position;
      stick.position.z = released ? (frame ? .004 : .025) : 0;
      const outside=lens==="air";
      if (outside) map?.update(probe.index,probe.live,probe.pair,relief.getAttribute("aria-pressed")==="true");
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
