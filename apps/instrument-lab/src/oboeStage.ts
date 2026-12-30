/** One display frame is one row of the performance. The scene has no note, clock,
 * oscillator, or independent key schedule. Dimensions enter and leave in SI.
 * The drafting helpers work in millimetres along the specimen's +x axis. */
import * as T from "three";
import { film, recitalRenderer } from "./recitalRenderer";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { drilled, keywork, portLayout } from "./oboeMechanism";
import { fingerPorts, thumbRest } from "./oboeContacts";
import { drawButtons, type ButtonContact, type HandPlacement } from "./anatomy/buttonGrip.js";
import { handEnvelope } from "./anatomy/handEnvelope";
import { armPose } from "./anatomy/arm.js";
import { suitSleeve } from "./anatomy/graspingArm";
import { Surface } from "./celloHands";
import turning from "../../../data/instruments/descriptions/oboe/turned.tsv?raw";

export type PickupGeometry = { soundSpeed: number; seats: number[][]; outlets: number[][] };
type Geometry = { bore: number[][]; holes: number[][]; soaked?: number[][]; foil?: { thickness: number; radius: number }; listening?: PickupGeometry };
type Point = [number, number];
type XYZ = [number, number, number];
type Patches = Map<T.Material, T.BufferGeometry[]>;
const vector = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
const pi = Math.PI;
const holes = 23, stations = 64, pads = 5, flows = pads + holes, pressure = flows + holes;
const hydraulic = pressure+stations, openWidth=hydraulic+1, spread=hydraulic+2;
const clamp = T.MathUtils.clamp;
const mix = T.MathUtils.lerp;
const neutral = new T.Color(0x223849);
const outward = new T.Color(0xffb35f), inward = new T.Color(0x52dfea);
const strength = (v: number, range: number) => Math.min(1, Math.asinh(Math.abs(v)) / Math.asinh(range));

function mesh(parent: T.Object3D, g: T.BufferGeometry, m: T.Material) {
  const part = new T.Mesh(g, m);
  part.castShadow = part.receiveShadow = !(m instanceof T.MeshBasicMaterial);
  parent.add(part);
  return part;
}

// Batch rigid pieces in local space. Moving pads keep a pivot at the hinge pin.
function add(parts: Patches, material: T.Material, g: T.BufferGeometry) {
  if (!parts.has(material)) parts.set(material, []);
  parts.get(material)!.push(g);
}

function assemble(parent: T.Object3D, parts: Patches) {
  for (const [material, pieces] of parts) {
    mesh(parent, mergeGeometries(pieces), material);
    for (const piece of pieces) piece.dispose();
  }
  parts.clear();
}

function lathe(profile: Point[], segments = 80, cut = false) {
  return new T.LatheGeometry(profile.map(([x, r]) => new T.Vector2(r, x)), segments,
    cut ? pi / 2 : 0, cut ? pi : 2 * pi).rotateZ(-pi / 2);
}

function wire(radius: number, ...points: XYZ[]) {
  return new T.TubeGeometry(new T.CatmullRomCurve3(points.map(p => vector(...p))),
    points.length === 2 ? 1 : 5 * points.length, radius, 12);
}

/** A deterministic streak field along the fibres, varying slowly along x.
 * No browser painting surface or per-frame map upload. */
function grain(base: number, streak: number, weave = false) {
  const size = 256, texels = new Uint8Array(size * size * 4);
  let seed = 904;
  const noise = () => ((seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296 - .5);
  const color = new T.Color(base).convertLinearToSRGB();
  const strands = Array.from({ length: size }, noise);
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    const stripe = weave ? Math.cos(2 * pi * (j * 24 + i) / size)
      : strands[i]! * Math.cos(2 * pi * j / size + i) + .3 * Math.sin(i * .54);
    const v = 255 * (1 + streak * (stripe + .36 * noise()));
    texels.set([Math.min(255, v * color.r), Math.min(255, v * color.g), Math.min(255, v * color.b), 255],
      (j * size + i) * 4);
  }
  const map = new T.DataTexture(texels, size, size);
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.generateMipmaps = true;
  map.minFilter = T.LinearMipmapLinearFilter;
  map.magFilter = T.LinearFilter;
  map.colorSpace = T.SRGBColorSpace;
  map.needsUpdate = true;
  return map;
}

// The fibre direction follows x around each shoulder. The same pores break
// up dye, relief and polish, so highlights track the growth of the wood
// as the instrument turns. No part of this finish enters the air model.
function grenadilla() {
  const w=768, h=1024;
  const color=new Uint8Array(w*h*4), normal=new Uint8Array(color.length), gloss=new Uint8Array(color.length);
  let seed=76121;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296-.5);
  const fibres=Float32Array.from({length:w},random);
  for(let j=0;j<h;j++) {
    const a=2*pi*j/h, bend=1.24*Math.sin(a)+.55*Math.cos(3*a);
    for(let i=0;i<w;i++) {
      const k=4*(j*w+i), phi=2*pi*i/w, slow=Math.sin(21*phi+a), depth=Math.cos(14*phi+2*a);
      const offset=i+bend+.27*slow+.1*depth, left=Math.floor(offset);
      const line=mix(fibres[(left+w)%w]!,fibres[(left+1+w)%w]!,offset-left);
      const wave=Math.cos(101*phi+3.3*slow+1.92*depth+1.12*Math.sin(4*phi+a));
      const pore=(1+Math.sin(4*a+156*phi))*.5*(line+.5)**5;
      const streak=.71+.064*wave+.62*line+.135*depth+.055*slow+.12*random();
      const amber=(.5+.5*Math.sin(5*phi+.18*Math.sin(a)))**2;
      color[k]=(14+7*amber)*streak;
      color[k+1]=(11+4*amber)*streak;
      color[k+2]=(10+3*amber)*streak;
      color[k+3]=255;
      // Encode the final slope here. Unit normal scale lets FrankenThreeD
      // fold unresolved normal variance into the roughness mip chain.
      normal[k]=128+.42*(8*line+1.2*wave+10*pore+1.3*random());
      normal[k+1]=128+.69*random();
      normal[k+2]=normal[k+3]=255;
      gloss[k]=gloss[k+3]=255;
      gloss[k+1]=166+6*wave+18*line+8*depth+26*pore;
    }
  }
  function map(bytes:Uint8Array) {
    const image=new T.DataTexture(bytes,w,h);
    image.wrapS=image.wrapT=T.RepeatWrapping;
    image.minFilter=T.LinearMipmapLinearFilter;
    image.magFilter=T.LinearFilter;
    image.anisotropy=8;
    image.generateMipmaps=image.needsUpdate=true;
    return image;
  }
  const dye=map(color);
  dye.colorSpace=T.SRGBColorSpace;
  return new T.MeshPhysicalMaterial({map:dye,normalMap:map(normal),roughnessMap:map(gloss),
    roughness:.72,specularIntensity:.23,clearcoat:.085,clearcoatRoughness:.29});
}

// The tip is scraped nearly clear. Small dark vascular bundles appear
// through the lighter cane as the cut returns to bark at the shoulder.
function scrapedCane() {
  const width=512, height=768;
  const dye=new Uint8Array(width*height*4), relief=new Uint8Array(dye.length);
  let seed=9557;
  const noise=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296-.5);
  const vein=Float32Array.from({length:width},noise);
  for(let i=0;i<width;i++) {
    const u=i*2/width-1;
    for(let j=0;j<height;j++){
      const x=j*25/height, k=(j*width+i)*4;
      const n=noise(), m=Math.sin(7*u+.35*x), column=i+.84*m+.37*Math.sin(.95*x+21*u);
      const a=Math.floor(column);
      const line=mix(vein[(a+width)%width]!,vein[(a+1+width)%width]!,column-a);
      const pore=(.5+line)**4*(.64+.36*Math.cos(1.7*x+28*u));
      const edge=x-11+.8*u*u+.16*line+.07*n;
      const bark=T.MathUtils.smoothstep(edge,-.28,.45);
      const tip=1-T.MathUtils.smoothstep(x+.5*u*u,.9,2.7);
      const pigment=.93-.47*pore+.21*line+.093*n+.057*m;
      dye[k]=(232-41*bark+19*tip)*pigment;
      dye[k+1]=(171-67*bark+46*tip)*pigment;
      dye[k+2]=(94-49*bark+61*tip)*pigment;
      dye[k+3]=255;
      relief[k]=128+21*line+10*n;
      relief[k+1]=128+5*n;
      relief[k+2]=relief[k+3]=255;
    }
  }
  const map=new T.DataTexture(dye,width,height), normalMap=new T.DataTexture(relief,width,height);
  for(const t of [map,normalMap]) {
    t.minFilter=T.LinearMipmapLinearFilter;
    t.magFilter=T.LinearFilter;
    t.anisotropy=8;
    t.generateMipmaps=t.needsUpdate=true;
  }
  map.colorSpace=T.SRGBColorSpace;
  return new T.MeshPhysicalMaterial({map,normalMap,normalScale:new T.Vector2(.5,.5),
    roughness:.55,clearcoat:.26,clearcoatRoughness:.24,side:T.DoubleSide,vertexColors:true});
}

// The blade derivation supplies 7.1 → 5.2 mm width, 11 mm scrape,
// 0.06 → 0.48 → 0.58 mm wall and 4.4 mm crown radius. The solver
// supplies the slit, not an independent deflection at each surface node.
function cane(parent: T.Group, foil?: Geometry["foil"]) {
  const material = scrapedCane();
  const g = new T.BufferGeometry();
  const xyz: number[] = [], uv: number[] = [], indexes: number[] = [], bend: number[] = [];
  const nx = 60, nz = 36, ring = 2 * (nz + 1);
  // The card distinguishes the 7.1 mm cane tip and the effective 5.6 mm
  // slit. Keep the midline and edges fixed and integrate the polygonal
  // aperture itself, so its area is 5.6 mm × positive gap at every frame.
  // This constrains the mouth of the slit only, not a 3D swept volume.
  let width = 0, moment = 0;
  for (let j=1; j<nz; j++) {
    const u = j*2/nz-1, strip = 7.1/nz*Math.sqrt(1-u*u);
    width += strip;
    moment += strip*u*u;
  }
  const shoulder = (5.6-width)/moment;
  for (let i = 0; i <= nx; i++) {
    const x = 25 * i / nx, t = Math.min(1, x / 11);
    const sleeve = T.MathUtils.smoothstep(x, 11, 19);
    const halfWidth = mix(mix(3.55, 2.6, t), 1.78, sleeve);
    const wall = (.06 + .42 * T.MathUtils.smoothstep(x, 0, 4) + .1 * T.MathUtils.smoothstep(x, 4, 11))
      * mix(foil?.thickness ?? 1, 1, sleeve);
    const radius = foil?.radius ?? 4.4;
    const crown = radius - Math.sqrt(radius ** 2 - 2.6 ** 2);
    const height = mix(crown * t, 1.2, sleeve);
    for (let k = 0; k < ring; k++) {
      const outer = k <= nz, u = (outer ? k : ring - k - 1) * 2 / nz - 1;
      const arc = Math.sqrt(1 - u * u);
      const skin = outer ? wall * (.7 + .3 * arc) : 0;
      xyz.push(x, height * arc + skin * mix(1, arc, sleeve), u * (halfWidth - (outer ? 0 : sleeve * wall)));
      bend.push(.5 * (1 - t) ** 2 * arc * (1 + shoulder*u*u));
      uv.push(.5 * (u + 1), i / nx);
      if (i === nx) continue;
      // Behind the binding the two halves meet along the entire rail.
      // This is an internal joint, not two coincident exterior faces.
      if (x>=19 && (k===nz || k===ring-1)) continue;
      const a = i * ring + k, b = i * ring + (k + 1) % ring;
      // Fan the inner lip towards the open channel. Even in complete
      // contact no triangle may have all three corners on the midplane.
      if (k===nz && x<19 && 25*(i+1)/nx>=19) indexes.push(a,b,a+ring);
      else if (i===0 && k===nz+1) indexes.push(a,b,b+ring,a,b+ring,a+ring);
      else indexes.push(a, b, a + ring, b, b + ring, a + ring);
    }
  }
  for (let k = 0; k < nz; k++) indexes.push(k, k + 1, ring - k - 1, k + 1, ring - k - 2, ring - k - 1);
  g.setIndex(indexes);
  const positions = new T.Float32BufferAttribute(xyz, 3);
  // The channel walls are in the blades' own shadow. Bake the occlusion
  // into the inner surface so the slit stays legible in the macro view.
  const occlusion = new T.BufferAttribute(new Float32Array(positions.count*3),3);
  for (let i=0; i<positions.count; i++) {
    const v = i%ring <= nz ? 1 : .026;
    occlusion.setXYZ(i,v,v,v);
  }
  g.setAttribute("color",occlusion);
  g.setAttribute("position", positions);
  g.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
  g.computeVertexNormals();
  const normals = g.getAttribute("normal"), triangles = g.getIndex()!.array;
  function updateNormals() {
    // Fixed, packed blade buffers. Match Three's (C-B) × (A-B) in index
    // order, rounding each face contribution into the Float32 accumulator.
    const p = positions.array, n = normals.array;
    n.fill(0);
    for (let i = 0; i < triangles.length; i += 3) {
      const a = 3*triangles[i]!, b = 3*triangles[i+1]!, c = 3*triangles[i+2]!;
      const cx = p[c]!-p[b]!, cy = p[c+1]!-p[b+1]!, cz = p[c+2]!-p[b+2]!;
      const ax = p[a]!-p[b]!, ay = p[a+1]!-p[b+1]!, az = p[a+2]!-p[b+2]!;
      const x = cy*az-cz*ay, y = cz*ax-cx*az, z = cx*ay-cy*ax;
      n[a]! += x; n[a+1]! += y; n[a+2]! += z;
      n[b]! += x; n[b+1]! += y; n[b+2]! += z;
      n[c]! += x; n[c+1]! += y; n[c+2]! += z;
    }
    for (let i = 0; i < n.length; i += 3) {
      const x = n[i]!, y = n[i+1]!, z = n[i+2]!;
      const scale = 1 / (Math.sqrt(x*x+y*y+z*z) || 1);
      n[i] = x*scale; n[i+1] = y*scale; n[i+2] = z*scale;
    }
    normals.needsUpdate = true;
  }
  mesh(parent, g, material);
  mesh(parent, g, material).scale.y = -1;
  const local = new Float64Array(nz+1), shift=local.slice();
  function open(sample: Float32Array) {
    const gap=1000*sample[2]!, a=1000*sample[spread]!;
    if (a>0) {
      // Finite contact: a 5.6 mm effective slit across a 7.1 mm blade.
      // The two outer strips on either side form the closed rails. Move
      // the nearest interior vertex onto the boundary u=1-2f so the
      // positive part has the exact triangular area even at first opening.
      const f=sample[openWidth]!, count=nz-4;
      const boundary=clamp(Math.round((1-f)*count),1,count-1);
      for(let j=0;j<=nz;j++) {
        const k=j-2;
        const contact=k===boundary && f>0 && f<1;
        const u=contact ? 1-2*f : clamp(2*k/count-1,-1,1);
        const z=j===0 ? -3.55 : j===nz ? 3.55 : 2.8*u;
        shift[j]=z-3.55*(2*j/nz-1);
        local[j]=k<0 || k>count || contact || sample[hydraulic]===0 ? 0 : Math.max(0,gap+a*u);
      }
    }
    // The two blades share the displacement equally. Negative motion
    // denotes contact, never a through-intersection of the skins.
    for(let i=0;i<=nx;i++) {
      const x=25*i/nx, flex=.5*Math.max(0,1-x/11)**2;
      const blend=1-T.MathUtils.smoothstep(x,0,2.5);
      for(let j=0;j<ring;j++) {
        const k=j<=nz ? j : ring-1-j, v=i*ring+j;
        let lift=a>0 ? flex*local[k]! : bend[v]!*Math.max(0,gap);
        let dz=a>0 ? blend*shift[k]! : 0;
        // The outside of the cane rounds over the side of the channel.
        // Only the inside edge has a corner at either end of the slit.
        if(a>0 && j<=nz && (k===1 || k===nz-1)) {
          lift=flex*local[k===1 ? 2 : nz-2]!*.7;
          dz+=(k===1 ? -.385 : .385)*blend;
        }
        positions.setY(v,xyz[v*3+1]!+lift);
        positions.setZ(v,xyz[v*3+2]!+dz);
      }
    }
    positions.needsUpdate = true;
    updateNormals();
  }
  // Read the moving outer skin, including the skew tip and the thickness
  // of the scrape. Outside the rails, the two lips meet each other.
  function surface(x:number,z?:number) {
    const u=clamp(x/25*nx,0,nx),i=Math.min(nx-1,Math.floor(u));
    const section=(j:number)=>{
      if (z===undefined) return positions.getY(j+nz/2);
      if(z<positions.getZ(j) || z>positions.getZ(j+nz)) return 0;
      let a=j,b=j+nz;
      while(b-a>1) {
        const mid=(a+b)>>>1;
        if(positions.getZ(mid)>z) b=mid;
        else a=mid;
      }
      const w=positions.getZ(b)-positions.getZ(a);
      return mix(positions.getY(a),positions.getY(b),w>0?(z-positions.getZ(a))/w:0);
    };
    return mix(section(i*ring),section((i+1)*ring),u-i);
  }
  return Object.assign(open,{surface});
}

function interpolate(profile: Point[], x: number) {
  for (let i = 1; i < profile.length; i++) {
    const [a, r] = profile[i - 1]!, [b, s] = profile[i]!;
    if (x <= b && b > a) return mix(r, s, clamp((x - a) / (b - a), 0, 1));
  }
  return profile[profile.length - 1]![1];
}

/** Compression only in the palette and glyph length. Values enter in Pa
 * and m³/s. Vanishing flows have no direction and draw no arrow. */
function arrow(parent: T.Group, at: XYZ, angle: number, extent: number, axial = false, upstream = false) {
  const ink = new T.MeshBasicMaterial({toneMapped:false});
  const group = new T.Group();
  group.position.set(...at);
  group.rotation.x = angle;
  if (axial) group.rotation.z = -pi / 2;
  parent.add(group);
  const glyph = mesh(group, new T.LatheGeometry([
    [0,0],[.024,0],[.024,.76],[.083,.76],[0,1],
  ].map(([r,y]) => new T.Vector2(r,y)),16),ink);
  return (flow: number) => {
    const length = extent * strength(flow * 1e5,100);
    const width = Math.min(1.64*length,Math.sqrt(extent * length));
    glyph.visible = length > 0;
    glyph.position.y = (flow < 0 ? length : 0) - (upstream ? length : 0);
    glyph.rotation.z = flow < 0 ? pi : 0;
    glyph.scale.set(width,length,width);
    ink.color.copy(flow < 0 ? inward : outward);
  };
}

function cutaway(parent: T.Group, original: Point[], outside: Point[], series: number[][],
  wood: T.Material, silver:T.Material, gold:T.Material, cast?: Point[]) {
  let bore = original;
  const radius = (x: number) => interpolate(bore,x);
  const length = bore[bore.length - 1]![0];
  const fixed: Patches = new Map();
  const edge = new T.MeshStandardMaterial({map:grain(0x593426,.53),roughness:.72,side:T.DoubleSide});
  const leather = new T.MeshStandardMaterial({color:0xc49662,roughness:.83});
  const inside = new T.MeshStandardMaterial({color:0x1e1311,roughness:.69,side:T.DoubleSide});
  const shell = outside.slice(1,-1);
  const start=shell[0]![0];
  const wall=(x:number)=>interpolate(shell,x);
  const channels=series.map(([at,d,l],i)=>({
    x:at!*1000,half:d!*500,h:l!*1000,side:i===9 ? 1 : -1,
  }));
  // The lathed half already owns each rim, including its end walls.
  // Give the sawn inlays just their exposed face instead of overlapping
  // the rim with the side walls and end caps of a second solid.
  const inlay=(w:number,h:number,x:number,y:number,z:number)=>
    new T.PlaneGeometry(w,h).translate(x,y,z);

  // Saw through the instrument along x. Leave a window in each cut face
  // for every chimney. Fold the ports into the drawing plane, putting
  // the second B-flat on the far side of its almost coincident partner.
  add(fixed,wood,lathe(outside,80,true));
  function section(parts:Patches,a:number,b:number,side:number) {
    if(b<=a) return;
    const cut=new T.Shape();
    cut.moveTo(a,radius(a));
    cut.lineTo(a,wall(a));
    for(const [x,r] of shell) if(x>a && x<b)cut.lineTo(x,r);
    cut.lineTo(b,wall(b));
    cut.lineTo(b,radius(b));
    for(const [x,r] of bore.slice().reverse())if(x>a && x<b)cut.lineTo(x,r);
    cut.closePath();
    const face=new T.ShapeGeometry(cut);
    const {uv,position}=face.attributes;
    for(let i=0;i<position!.count;i++)uv!.setXY(i,position!.getY(i)/39,position!.getX(i)/134);
    add(parts,edge,face.scale(1,side,1));
  }
  // The two profiles coincide from the staple exit onwards (checked
  // by the packer). Share the entire lower bore, lids and pressure mesh.
  const joint=original.find(([x])=>Math.abs(x-72)<.001)?.[0];
  if (joint===undefined || joint<=start || channels.some(({x,half})=>x-half<joint))
    throw new Error("Invalid staple joint");
  const inlets=(cast ? [original,cast] : [original]).map(profile=>{
    const group=new T.Group(), parts:Patches=new Map();
    parent.add(group);
    bore=profile;
    for(const side of [-1,1]){
      section(parts,start,joint,side);
      for (const [lo,hi,d,m] of [[0,7,.36,leather],[7,25,.64,leather],[25,joint,.56,gold]] as const) {
        // Split the inlet walls at the narrowing in the cast. Ignore
        // sub-micron differences at seams rounded to f32 in the file.
        let a:number=lo;
        for (const b of [...profile.map(([x])=>x).filter(x=>x>lo+.0001 && x<hi-.0001),hi]) {
          const slope=side*(radius(b)-radius(a))/(b-a);
          // Keep the back and edges visible on orbit. Omit the two
          // internal x caps at each joint between adjacent segments.
          const strip=new T.BoxGeometry(b-a,d,.61);
          const indices=Array.from(strip.index!.array);
          if (a!==0) indices.splice(6,6);
          if (b!==joint) indices.splice(0,6);
          strip.setIndex(indices);
          add(parts,m,strip
            .applyMatrix4(new T.Matrix4().makeShear(slope,0,0,0,0,0))
            .translate((a+b)/2,side*(radius(a)+radius(b)+d)/2,0));
          a=b;
        }
      }
    }
    assemble(group,parts);
    return group;
  });
  bore=original;
  for(const side of [-1,1]){
    let a=joint;
    for(const port of channels)if(port.side===side){
      section(fixed,a,port.x-port.half,side);
      a=port.x+port.half;
    }
    section(fixed,a,length,side);
    add(fixed,inside,new T.BoxGeometry(29,2,.67).translate(54.5,side*3.3,0));
    add(fixed,leather,inlay(28,1.31,54.5,side*3.45,.39));
    for(const x of [292,553]){
      const mid=(wall(x)+radius(x))/2;
      add(fixed,inside,new T.BoxGeometry(18,1.28,.29).translate(x,side*mid,.02));
      add(fixed,leather,new T.BoxGeometry(17,.73,.34).translate(x,side*mid,.04));
    }
  }
  const wrap=new T.MeshStandardMaterial({color:0x591a26,roughness:.73});
  add(fixed,wrap,lathe([[20,1.56],[21,2.11],[39.5,2.73],[40,2.51]],24,true));
  for(let x=21;x<40;x+=.41) {
    const r=1.98+.036*(x-21);
    add(fixed,wrap,new T.BoxGeometry(.37,2*r,.62).translate(x,0,-.37));
  }
  for(const [x,d] of bands) {
    const r=wall(x);
    add(fixed,silver,lathe([[x-d/2,r-.53],[x-d/2,r+.48],[x+d/2,r+.48],[x+d/2,r-.53]],48,true));
    for(const side of [-1,1])add(fixed,silver,inlay(d,2.22,x,side*(r-.63),.36));
  }

  // The gold sleeve spans the shortest length given in the card.
  // Counterbores, leather seats and lid travel are illustrative.
  const caps:Patches=new Map();
  const travel=channels.map(({x,half,h,side},i)=>{
    const r=radius(x), surface=Math.max(r+h,wall(x)+.48);
    const size=half+(i<3 ? 3.4 : 1.61);
    const tube=(profile:Point[])=>new T.LatheGeometry(profile.map(([y,r])=>new T.Vector2(r,y)),36,pi/2,pi);
    // A rolled seat meets the pad on a ring, never across a duplicate
    // flat annulus. The inner wall runs uninterrupted to the seat.
    const channel=tube([[r,half],[surface-.06,half],[surface,half+.34],[surface-.06,half+.78],
      [surface-.23,half+.96],[surface-.73,half+.98],[r,half+.56]]);
    add(fixed,inside,channel.scale(1,side,1).translate(x,0,0));
    for(const sign of [-1,1]){
      add(fixed,gold,inlay(.58,h,x+sign*(half+.29),side*(r+h/2),.215));
      add(fixed,silver,inlay(.93,.49,x+sign*(half+.465),side*(surface-.305),.345));
    }
    const seat=(g:T.BufferGeometry)=>g.rotateZ(side>0 ? 0 : pi).translate(x,side*surface,0);
    add(caps,leather,seat(new T.CylinderGeometry(size-.36,size-.5,.87,36).translate(0,.435,0)));
    add(caps,silver,seat(new T.LatheGeometry([[0,.7],[size-.31,.7],[size,.97],[size,1.83],[size-.35,2.23],
      [size*.6,2.61],[0,2.68]].map(([r,y])=>new T.Vector2(r,y)),36)));
    return side*Math.max(1,.5*half); // as far as the solver lets the cup rise
  });
  // Two draws instead of 46. Only translation changes, so keep normals,
  // indices and UVs static. Always start from the seated positions.
  const lids=Array.from(caps,([material,pieces])=>{
    const g=mergeGeometries(pieces);
    const position=g.getAttribute("position");
    const offsets=[0];
    for (const part of pieces) {
      offsets.push(offsets.at(-1)!+part.getAttribute("position").count);
      part.dispose();
    }
    const seated=Float32Array.from({length:position.count},(_,i)=>position.getY(i));
    const previous=new Float32Array(holes).fill(NaN);
    mesh(parent,g,material).frustumCulled=false;
    return (sample:Float32Array)=>{
      let changed=false;
      for(let i=0;i<holes;i++) {
        const lift=sample[pads+i]!;
        if (previous[i]===lift) continue;
        previous[i]=lift;
        changed=true;
        const dy=lift*travel[i]!;
        for(let j=offsets[i]!;j<offsets[i+1]!;j++)position.setY(j,seated[j]!+dy);
      }
      if (changed)position.needsUpdate=true;
    };
  });
  const baseline=95, amplitude=56;
  const tick=new T.MeshBasicMaterial({color:0xaac6c5,toneMapped:false});
  add(fixed,tick,wire(.24,[0,baseline,.33],[length,baseline,.33]));
  for(let x=0;x<=length;x+=100) {
    add(fixed,tick,wire(.38,[x,baseline-3.3,.51],[x,baseline+3.3,.51]));
  }
  assemble(parent,fixed);

  // One-dimensional pressure is constant across a plane section. Reuse
  // the same signed field for a second, displaced plot above the bore.
  // partita.rs selects the nearest pressure node on its 304-cell grid.
  const probes = Array.from({length:stations},(_,i)=>length*Math.round(304*i/(stations-1))/304);
  // A single indexed mesh traces the two pressure extremes in the selected
  // aperture. These bounds can occur at different times at each station.
  const peaks = new T.BufferGeometry();
  const edges = new T.BufferAttribute(new Float32Array(4*stations*3),3);
  const faces: number[] = [];
  for (let i=1;i<stations;i++) for (const edge of [0,2]) {
    const j=4*i+edge;
    faces.push(j-4,j-3,j,j-3,j+1,j);
  }
  peaks.setAttribute("position",edges);
  peaks.setIndex(faces);
  const limits=mesh(parent,peaks,new T.MeshBasicMaterial({
    color:0x97b3d7,side:T.DoubleSide,toneMapped:false,
  }));
  limits.frustumCulled=false;
  limits.visible=false;
  const cursor=new T.MeshBasicMaterial({color:0xff8599,toneMapped:false});
  const ring=mesh(parent,new T.TorusGeometry(1,.07,8,40).rotateY(pi/2),cursor);
  const point=mesh(parent,new T.SphereGeometry(2.9,12,8),cursor);
  const edgeY=(p:number)=>baseline+amplitude*Math.sign(p)*strength(p/100,300);
  let bounds: Float32Array | undefined;
  function locate(tap:number, sample:Float32Array, window?:Float32Array) {
    const x=probes[tap]!;
    ring.scale.setScalar(Math.max(4,radius(x)+1));
    ring.position.x=x;
    point.position.set(x,edgeY(sample[pressure+tap]!),2);
    limits.visible=!!window;
    if (!window || (bounds?.buffer===window.buffer && bounds.byteOffset===window.byteOffset)) return;
    bounds=window;
    for(let j=0;j<stations;j++){
      let low=Infinity, high=-Infinity;
      // DBR2 retains all 132 fields here, while the scene only copies
      // the leading fields needed for the instantaneous geometry.
      for(let k=pressure+j;k<window.length;k+=132){
        low=Math.min(low,window[k]!);
        high=Math.max(high,window[k]!);
      }
      // Share the inner edge where the two strokes meet at silence.
      const lo=edgeY(low), hi=edgeY(high), inset=Math.min(.59,(hi-lo)/2);
      edges.setXYZ(4*j,probes[j]!,lo-.59,-.6);
      edges.setXYZ(4*j+1,probes[j]!,lo+inset,-.6);
      edges.setXYZ(4*j+2,probes[j]!,hi-inset,-.6);
      edges.setXYZ(4*j+3,probes[j]!,hi+.59,-.6);
    }
    edges.needsUpdate=true;
  }
  const xs = Array.from(new Set([...original,...(cast ?? [])].map(([x])=>x).concat(probes))).sort((a,b)=>a-b);
  const spans = xs.map(x=>{
    const lo = Math.max(0,probes.findIndex(q=>q>=x)-1);
    return {x,lo,weight:(x-probes[lo]!)/(probes[lo+1]!-probes[lo]!)};
  });
  // Reserve a station between each sample pair for its zero crossing.
  // Without a vertex there a sign reversal makes the two plot triangles
  // overlap, incorrectly painting both colours beyond the pressure node.
  const size = 2*xs.length-1, steps=20, strip=steps+1, stride=strip+4;
  const coords = new T.BufferAttribute(new Float32Array(size*stride*3),3);
  const colors = new T.BufferAttribute(new Float32Array(size*stride*3),3);
  const triangles: number[] = [];
  for (let i=1; i<size; i++) {
    for(let j=0;j<stride-1;j++){
      if(j===steps || j===strip+1)continue;
      const a=i*stride+j;
      triangles.push(a-stride,a-stride+1,a, a-stride+1,a+1,a);
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position",coords);
  g.setAttribute("color",colors);
  g.setIndex(triangles);
  const field = mesh(parent,g,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,toneMapped:false}));
  field.frustumCulled = false;
  // White beads distinguish the individual pressure samples from the
  // interpolated section, without a separate draw call for each bead.
  const markers=mergeGeometries(probes.map(x=>new T.SphereGeometry(1.13,8,6).translate(x,0,1.12)));
  const points=markers.attributes.position!, ref=points.clone();
  mesh(parent,markers,new T.MeshBasicMaterial({color:0xfff2d8,toneMapped:false})).frustumCulled=false;
  const ink = new T.Color();
  const arc=Array.from({length:strip},(_,j)=>{
    const angle=pi*j/steps;
    return {y:Math.cos(angle),z:-Math.sin(angle),shade:.24+.76*Math.sin(angle)};
  });
  function mark(i:number,x:number,p:number) {
    const r = radius(x), scale = strength(p/100,300);
    ink.copy(neutral).lerp(p<0?inward:outward,scale);
    for(let j=0;j<strip;j++){
      const {y,z,shade}=arc[j]!;
      coords.setXYZ(i+j,x,y*r,z*r);
      colors.setXYZ(i+j,ink.r*shade,ink.g*shade,ink.b*shade);
    }
    const edge=edgeY(p);
    const k=i+strip;
    coords.setXYZ(k,x,baseline,0);
    coords.setXYZ(k+1,x,edge,0);
    coords.setXYZ(k+2,x,edge-.72,.42);
    coords.setXYZ(k+3,x,edge+.72,.42);
    colors.setXYZ(k,ink.r*.065,ink.g*.065,ink.b*.065);
    colors.setXYZ(k+1,ink.r*.66,ink.g*.66,ink.b*.66);
    for(let j=2;j<4;j++)colors.setXYZ(k+j,ink.r*1.24,ink.g*1.24,ink.b*1.24);
  }
  return (sample: Float32Array, tap:number, window:Float32Array|undefined, soaked:boolean) => {
    bore=soaked && cast ? cast : original;
    inlets[0]!.visible=bore===original;
    if (inlets[1]) inlets[1].visible=bore===cast;
    locate(tap,sample,window);
    for (const lift of lids) lift(sample);
    let prev = 0;
    for (let i=0; i<spans.length; i++) {
      const {x,lo,weight} = spans[i]!;
      const p = mix(sample[pressure+lo]!,sample[pressure+lo+1]!,weight);
      if (i) {
        const f=prev*p<0 ? prev/(prev-p) : .5;
        mark(stride*(2*i-1),mix(xs[i-1]!,x,f),prev*p<0 ? 0 : mix(prev,p,f));
      }
      mark(2*i*stride,x,p);
      prev=p;
    }
    const count=points.count/probes.length;
    for(let j=0;j<probes.length;j++){
      const p=sample[pressure+j]!;
      const edge=edgeY(p);
      for(let k=j*count;k<(j+1)*count;k++)points.setY(k,ref.getY(k)+edge);
    }
    colors.needsUpdate=coords.needsUpdate=points.needsUpdate=true;
  };
}

// Fit the decorative ferrules clear of the 304 and 539 mm chimneys.
const bands = [[64,.8],[282,1],[290,3.4],[294,.9],[298,.7],
  [547,1],[551,3.5],[556,.8],[636,1.1],[639,2.7]] as const;

// Assumed supported grip in the shared hand frame, mm. X follows
// the tube, Z points through the crowns. The right thumb locates the
// lower hand on its rest. All nine other digits meet moving keys.
// Shoulders and elbows are those of a standing player whose oboe hangs
// 45 degrees below the level (stand() in anatomy/standingPlayer.ts).
const palms: HandPlacement[] = [
  {wrist:[213,113,-30],shoulder:[76.4,190,-205.8],elbow:[495.8,293,-312.8],
    origins:[[-24,-17,12],[-31,-39,57],[-9,-35,60],[13,-37,57],[34,-35,52]],
    twists:[-2.5,-.1,-.04,.1,.21]},
  {wrist:[347,-112,-38],shoulder:[76.4,-190,-205.8],elbow:[629.8,-292,-320.8],
    origins:[[-22,18,12],[-34,38,62],[-12,33,65],[10,36,62],[31,33,57]],
    twists:[2.5,-.12,-.12,-.02,.09]},
];

const stance={droop:pi/4,bow:.21}; // the oboe below the level, the head bowed to it, rad
const restAt:XYZ=[362,0,-21.03]; // underside of the curved thumb cushion, mm
const hover=.0003; // gap under a waiting little finger, m
const oralAt=45; // nine presses of five readings, then the tongue, the jaw, the lips and the breath
function keyHands(model:T.Group, keys:ReturnType<typeof keywork>) {
  const player=new T.Group();
  player.rotation.x=-pi/2;
  model.add(player);
  const cuffs=new T.Group();
  let paint:ReturnType<typeof drawButtons> | undefined;
  const place=(hole:number)=>{
      const key=keys[hole]!, pin=key.button, pivot=pin.parent!;
      // Include the actual lateral arc of the rotating cup as well as
      // its radial travel. A fingertip can leave the crown completely.
      const p=pin.position.clone().applyQuaternion(pivot.quaternion).add(pivot.position);
      const tilt=pivot.rotation.x+(pin===key.pin?key.angle:0);
      return {at:[p.x,-p.z,p.y] as XYZ,tilt};
  };
  // The solver moves the pads of the G sharp, E flat and low C keys without
  // a finger force. The little finger that owns such a key rides it while
  // it is away from rest, and shows no load of its own there. The C sharp
  // hole opens with the solved low key beside the C.
  function littleFinger(i:number,row:Float32Array,sample:Float32Array):ButtonContact {
    const j=5*i, solved={...place(fingerPorts[i]!),advance:row[j]!,stroke:row[j+1]!,
      force:row[j+2]!,tension:row[j+3]!,resistance:row[j+4]!};
    if(solved.force>0) return solved;
    const lift=(hole:number)=>sample[pads+hole]!;
    const travels:[number,number][]=i===6 ? [[11,lift(11)]] :
      [[17,lift(17)],[20,lift(19)],[18,1-lift(18)]];
    let [hole,travel]=travels[0]!;
    for(const [k,t] of travels) if(t>travel) [hole,travel]=[k,t];
    // Home is the solved key on the left, the low C on the right.
    const home=i===6 ? solved : {...place(18),advance:-hover,stroke:0,force:0,tension:0,resistance:0};
    const s=Math.min(1,Math.max(0,travel)*4);
    if(s===0) return home;
    const key=place(hole), gap=(home.stroke-home.advance)*(1-s);
    return {at:key.at.map((x,k)=>mix(home.at[k]!,x,s)) as XYZ,tilt:mix(home.tilt,key.tilt,s),
      advance:-gap,stroke:0,force:0,tension:0,resistance:0};
  }
  return (row:Float32Array|undefined, cut:boolean, sample:Float32Array, clothed=false)=>{
    player.visible=!!row;
    if(!row) return;
    if(!paint) {
      paint=drawButtons(player,palms,handEnvelope);
      // Past the cuff the close view shows a sleeve that fades before the
      // elbow. The whole player brings the complete ones.
      for(const own of player.children) if(own instanceof T.Mesh) own.visible=false;
      player.add(cuffs);
      for(const palm of palms) {
        const [wrist,shoulder,guide]=[palm.wrist,palm.shoulder,palm.elbow].map(p=>vector(...p)) as [T.Vector3,T.Vector3,T.Vector3];
        const {elbow}=armPose(wrist,shoulder,guide), cloth=new Surface(cuffs,.86,true,false,0xffffff,2600);
        cloth.begin();suitSleeve(cloth,wrist,elbow,shoulder,vector(1,0,0),true);cloth.finish();
      }
    }
    cuffs.visible=!clothed;
    const contacts=fingerPorts.map((hole,i):ButtonContact=>{
      if(i===6 || i===7) return littleFinger(i,row,sample);
      const j=5*i;
      return {...place(hole),advance:row[j]!,stroke:row[j+1]!,force:row[j+2]!,
        tension:row[j+3]!,resistance:row[j+4]!};
    });
    const { force, depth }=thumbRest(row);
    const rest={at:restAt,tilt:0,advance:depth,stroke:0,force,tension:0,resistance:0};
    paint([contacts[8]!,...contacts.slice(0,3),contacts[6]!,
      rest,...contacts.slice(3,6),contacts[7]!],cut);
  };
}

// These are sight lines from the physical source centres to the capsule.
// Width and colour show signed outlet flow at the displayed instant. The
// receiver itself sums pressure with flight times and bell directivity.
function listeningPaths(model: T.Group, geometry: PickupGeometry, end: number,
  silver: T.Material, brass: T.Material) {
  const group = new T.Group(), mic = new T.Group();
  model.add(group);
  group.visible = false;
  group.add(mic);
  const charcoal = new T.MeshStandardMaterial({color:0x1d2d33,roughness:.44,metalness:.66});
  const parts: Patches = new Map();
  // The capsule is at the origin, with the connector along the local +x axis.
  add(parts,charcoal,lathe([[0,0],[0,8.5],[1,9],[22,9],[24,10],[92,10],[94,8],[101,8],[101,0]],48));
  for(let i=0;i<10;i++)add(parts,silver,lathe([[2*i,9.1],[2*i+.8,9.1]],32));
  for(const x of [20,26,84,88])
    add(parts,brass,lathe([[x,9.2],[x+.5,10.3],[x+1.7,10.3],[x+2,9.2]],40));
  add(parts,silver,lathe([[95,8.2],[103,8.2],[105,6],[105,0]],36));
  add(parts,charcoal,wire(2.8,[104,0,0],[125,0,0],[147,-9,0],[151,-30,0],[146,-48,0]));
  assemble(mic,parts);
  const ring = mesh(mic,new T.TorusGeometry(18,1.1,8,64),
    new T.MeshBasicMaterial({color:0x89f1db,toneMapped:false}));
  ring.rotation.y=.25;
  const points = geometry.outlets.map(([x,y,z]) => vector(x!*1000,z!*1000,y!*1000));
  points.push(vector(end,0,0));
  // Keep one ordinary, dynamic mesh like the pressure section. Introducing
  // instances only after the instrument has already drawn would switch
  // attribute ownership on the first change of view in FrankenThreeD.
  const tube = new T.CylinderGeometry(1,1,1,6,1,true);
  const unit = tube.getAttribute("position");
  const paths = mergeGeometries(points.map(() => tube));
  tube.dispose();
  const vertices = paths.getAttribute("position");
  const colors = new T.BufferAttribute(new Float32Array(vertices.count*3),3);
  paths.setAttribute("color", colors);
  const rays = mesh(group,paths,new T.MeshBasicMaterial({
    transparent:true,opacity:.84,toneMapped:false,depthWrite:false,vertexColors:true,
  }));
  rays.frustumCulled=false;
  const vertex = vector(0,0,0);
  const poses = points.map(() => new T.Object3D());
  const centre = vector(end*.60,0,0);
  const colour = new T.Color();
  const idle = new T.Color(0x597679);
  let position=-1;
  return (selected: number, sample: Float32Array) => {
    group.visible = selected>=0;
    if (!group.visible) return;
    if (selected!==position) {
      const [x,z]=geometry.seats[selected]!;
      mic.position.set(end+x!*1000,z!*1000,0);
      mic.quaternion.setFromUnitVectors(vector(1,0,0),mic.position.clone().sub(centre).normalize());
      position=selected;
      points.forEach((source,i)=>{
        const pose=poses[i]!, line=mic.position.clone().sub(source);
        pose.position.lerpVectors(source,mic.position,.5);
        pose.scale.y=line.length();
        pose.quaternion.setFromUnitVectors(vector(0,1,0),line.normalize());
      });
    }
    poses.forEach((pose,i)=>{
      const q=sample[i===holes?4:flows+i]!;
      const level=strength(q*1e5,80);
      pose.scale.x=pose.scale.z=.36+1.25*level;
      pose.updateMatrix();
      colour.copy(idle).lerp(q<0?inward:outward,Math.sqrt(level));
      for(let j=0;j<unit.count;j++){
        vertex.fromBufferAttribute(unit,j).applyMatrix4(pose.matrix);
        const k=i*unit.count+j;
        vertices.setXYZ(k,vertex.x,vertex.y,vertex.z);
        colors.setXYZ(k,colour.r,colour.g,colour.b);
      }
    });
    vertices.needsUpdate=true;
    colors.needsUpdate=true;
  };
}

type PlayerSection = (model:T.Group, surface:(x:number,z?:number)=>number) =>
  (view:string, sensors?:Float32Array, cage?:boolean, person?:import("./anatomy/valve").Face)=>void;
function instrument(scene: T.Group, geometry: Geometry, player?:PlayerSection) {
  const body = new T.Group(), keyGroup = new T.Group(), field = new T.Group();
  const reed = new T.Group(), ports = new T.Group(), flow = new T.Group();
  const model = new T.Group();
  scene.add(model);
  model.scale.setScalar(.001);
  model.add(body,keyGroup,field,reed,ports,flow);
  const bore: Point[] = geometry.bore.map(row => [row[0]!*1000, row[1]!*500]);
  const end = bore[bore.length-1]![0], rim = bore[bore.length-1]![1];
  const silver = new T.MeshStandardMaterial({color:0xe2eaf4,metalness:.98,roughness:.195});
  const bronze = new T.MeshStandardMaterial({color:0xc7ac82,metalness:.96,roughness:.26});
  const gold = new T.MeshStandardMaterial({color:0xd6a251,metalness:.91,roughness:.25});
  const microphones=geometry.listening && listeningPaths(model,geometry.listening,end,silver,bronze);
  const wood = grenadilla();
  const lining = new T.MeshPhysicalMaterial({color:0x170d0b,roughness:.58,specularIntensity:.14});
  const thread = new T.MeshStandardMaterial({color:0x570d1d,roughness:.82});
  const silk = new T.MeshStandardMaterial({map:grain(0x661323,.32,true),roughness:.5});
  const cork = new T.MeshStandardMaterial({map:grain(0x925627,.71),roughness:.89});
  const parts: Patches = new Map();
  const classic = new T.Group(), foil = new T.Group();
  reed.add(classic, foil);
  const open = cane(classic), openFoil = geometry.foil ? cane(foil,geometry.foil) : undefined;
  const showPlayer=player?.(model,(x,z)=>
    (foil.visible && openFoil ? openFoil : open).surface(x,z));
  foil.visible = false;
  add(parts,gold,lathe([[24.7,1.45],[25,1.87],[42,2.63],[48,2.82],
    [48.35,3],[48.48,2.93],[48.48,interpolate(bore,48.48)],[25,interpolate(bore,25)],[24.7,1.45]]));
  const winding:Point[] = [[21,1.78],[21.66,1.94],[24,1.93],[31,2.21],[39.5,2.73],[40,2.64]];
  // The cork owns the exposed shoulder. Meet the winding on one ring
  // without two opposed annuli at the same depth.
  add(parts,thread,lathe([[21,1.59],...winding]));
  add(parts,cork,lathe([winding.at(-1)!,[40,3.07],[40.16,3.23],[48,3.23],[48.4,2.88]]));
  class Winding extends T.Curve<T.Vector3> {
    constructor() {super()}
    override getPoint(t:number,to=new T.Vector3()) {
      const x=21.13+t*18.73, phase=2*pi*61*t;
      const r=interpolate(winding,x)+.03+.014*Math.sin(phase*2.39);
      return to.set(x,r*Math.cos(phase),r*Math.sin(phase));
    }
  }
  add(parts,silk,new T.TubeGeometry(new Winding(),2048,.157,8));
  // An elliptical brass tie and a tucked pair of twisted wire tails.
  for(const x of [14.39,14.65,14.91]) {
    add(parts,gold,new T.TorusGeometry(2.36,.105,12,64)
      .rotateY(pi/2).scale(1,.71,1).rotateZ(-.027).translate(x,0,0));
  }
  for(const phase of [0,pi]) {
    const twist:XYZ[]=[];
    for(let i=0;i<=36;i++) {
      const x=i/36, t=phase+x*7*pi;
      twist.push([14.71+3.27*x,.115*Math.sin(t)+.22,2.34-.33*x+.115*Math.cos(t)]);
    }
    add(parts,gold,wire(.088,...twist));
  }
  for(const sign of [-1,1]) {
    const path:XYZ[]=[];
    for(let i=0;i<=18;i++) {
      const x=21.22+i*.31, a=.95+sign*.089*i, r=interpolate(winding,x)+.2;
      path.push([x,r*Math.cos(a),r*Math.sin(a)]);
    }
    add(parts,silk,wire(.137,...path));
  }
  assemble(reed,parts);
  // A turned finial around the projecting staple, tenons and concave bell.
  const stock = turning.trim().split("\n").slice(1).map((line):Point => {
    const [x,r] = line.split("\t").map(Number);
    // Match the rounded Float32 bore station at the rim.
    return [x! >= 647 ? end + (x! - 648) : x!, r!];
  });
  const outside: Point[] = [[48,3.1],...stock,[end,rim]];
  const layout=portLayout(geometry.holes,outside);
  // The turned blank before drilling, fitting rings or installing keys.
  // Partition at every change of slope on either surface. Each interval
  // is exactly the difference of two frusta in the authored profile.
  const sections = [...new Set([...outside, ...bore].map(([x]) => x).filter(x => x >= 48 && x <= end))]
    .sort((a, b) => a - b);
  let blankVolume = 0;
  for (let i = 1; i < sections.length; i++) {
    const x = sections[i - 1]!, y = sections[i]!;
    const frustum = (profile: Point[]) => {
      const a = interpolate(profile, x), b = interpolate(profile, y);
      return Math.PI * (y - x) * (a * a + a * b + b * b) / 3;
    };
    blankVolume += (frustum(stock) - frustum(bore)) * 1e-9;
  }
  const rings = Array.from({length: stations}, (_, i) => {
    const x = end * Math.round(304 * i / (stations - 1)) / 304;
    if (x < 48) return;
    return {x, inner: interpolate(bore, x) / 1000, outer: interpolate(stock, x) / 1000};
  });
  const {shell,lumen,walls}=drilled(layout,outside,bore);
  add(parts,wood,shell);
  add(parts,wood,lathe(outside.slice(0,2),112));
  add(parts,wood,lathe(outside.slice(-2),112));
  add(parts,lining,lumen);
  add(parts,lining,walls);
  for (const [x,d] of bands) {
    const r=interpolate(outside,x)+.43;
    const beads: Point[] = d<2 ? [] : [
      [x-d*.28,r+.055],[x-d*.21,r-.06],[x-d*.14,r],[x+d*.14,r],
      [x+d*.21,r-.06],[x+d*.28,r+.055],
    ];
    add(parts,silver,lathe([[x-d/2,r-1],[x-d/2,r-.16],[x-d*.36,r],...beads,
      [x+d*.36,r],[x+d/2,r-.16],[x+d/2,r-1]],112));
  }
  assemble(body,parts);
  const keys = keywork(keyGroup,layout,silver,bronze);
  const playKeys=keyHands(model,keys);
  let dressed:ReturnType<typeof import("./anatomy/standingPlayer").standingPlayer> | undefined;
  let face:import("./anatomy/valve").Face | undefined;
  // The head, coat and legs are a separate download. It comes in a quiet moment, on a phone when it is first asked for.
  let fetched=false;
  const figure=()=>Promise.all([import("./anatomy/standingPlayer"),import("./anatomy/embouchure")]);
  async function dress() {
    if(dressed) return dressed;
    const [{standingPlayer},{lowerFace}]=await figure();
    const at=([x,y,z]:readonly number[])=>vector(x!,z!,-y!);
    dressed??=standingPlayer(model,{mouth:vector(2,0,0),away:vector(1,0,0),top:vector(0,1,0),...stance},
      [at(palms[0]!.wrist),at(palms[1]!.wrist)],[vector(1,0,0),vector(1,0,0)],
      (x,z)=>Math.abs(z)<3.6 ? (foil.visible && openFoil ? openFoil : open).surface(Math.max(x+2,.1),z) : 0,
      {tip:vector(0,0,0),under:vector(0,-1,0),half:open.surface(.1,0)});
    face??={build:lowerFace,head:dressed.portrait,bow:stance.droop-stance.bow};
    return dressed;
  }
  /** The next step towards a player who is there before being asked for, or none if all is built. */
  function ahead():Promise<unknown> | undefined {
    if(!fetched) return figure().then(()=>{fetched=true});
    if(!dressed) return dress();
    return dressed.prepare() ? Promise.resolve() : undefined;
  }
  const plumes = keys.map(({x,seat,angle}) =>
    arrow(ports,[x,(seat+6)*Math.cos(angle),(seat+6)*Math.sin(angle)],angle,73));
  const register=new T.Group();
  model.add(register);
  const octaveFlow=keys.slice(0,3).map(({x,seat,angle})=>
    arrow(register,[x,(seat+5.5)*Math.cos(angle),(seat+5.5)*Math.sin(angle)],angle,18));
  const bell = arrow(ports,[end+2,0,0],0,73,true);
  const jet = arrow(flow,[-4.92,.04,0],0,3.82,true,true);
  // A hairline at the lip distinguishes contact from the few microns
  // of adjacent air that cannot be resolved at ordinary screen scale.
  const contact=mesh(flow,new T.CylinderGeometry(.024,.024,1,16).rotateX(pi/2),
    new T.MeshBasicMaterial({color:0xff6e82,toneMapped:false}));
  const paint = cutaway(field,bore,outside,geometry.holes,wood,silver,gold,
    geometry.soaked?.map(row=>[row[0]!*1000,row[1]!*500]));
  // Use the same geometry and kinematic nodes. Only the foil needs
  // another surface. Leave pressure colours, annotations and arrows alone.
  // One alloy, with different tooling on polished cups, the turned
  // barrel and freshly cut edges. Preserve the shadow inside the reed.
  const finish = new T.MeshStandardMaterial({color:0xffd67e,metalness:.98,roughness:.265,side:T.DoubleSide});
  const polished=finish.clone(), satin=finish.clone();
  polished.roughness=.185;
  satin.roughness=.42;
  const leaf = finish.clone();
  leaf.vertexColors=true;
  leaf.roughness=.32;
  const fittings = new Map<T.Mesh,T.Material>();
  for (const group of [body,keyGroup,reed,field]) group.traverse((m)=>{
    if (m instanceof T.Mesh && m.material instanceof T.MeshStandardMaterial)
      fittings.set(m,m.material);
  });
  let cut=0;
  function exchange(next:number) {
    if (next===cut) return;
    cut=next;
    foil.visible=next===3;
    classic.visible=!foil.visible;
    for (const [m,original] of fittings) {
      const metal = original===silver ? polished : original.vertexColors ? leaf :
        original===wood || original===gold || original===bronze ? finish : satin;
      m.material = next===0 ? original : metal;
    }
  }
  function update(view: string, sample: Float32Array, last: Float32Array, change: boolean, tip=false,
    tap=0, window?:Float32Array, soaked=false, contacts?:Float32Array, anatomy=false) {
    const mouth = view==="mouth", chest = view==="chest", whole = view==="whole";
    microphones?.(view==="sound" ? tap : -1,sample);
    body.visible = keyGroup.visible = view !== "bore" && view !== "reed" && !mouth && !chest;
    field.visible = view === "bore";
    ports.visible = view === "vents";
    register.visible = view === "octave";
    reed.visible = view !== "bore" && !chest;
    flow.visible = view === "reed";
    if (reed.visible && (change || sample[2] !== last[2] || sample[hydraulic]!==last[hydraulic] ||
      sample[openWidth]!==last[openWidth] || sample[spread]!==last[spread]))
      (foil.visible && openFoil ? openFoil : open)(sample);
    if (flow.visible) {
      jet(sample[3]!);
      for (const mark of flow.children) if (mark!==contact) mark.visible=!tip;
      const closed=sample[spread]!>0 ? 1-sample[openWidth]! : sample[2]!<=0 ? 1 : 0;
      contact.visible=closed>0;
      contact.position.set(-.025,0,2.8*(closed-1));
      contact.scale.z=5.6*closed;
    }
    if (ports.visible) bell(sample[4]!);
    if (keyGroup.visible) keys.forEach(({lift},i) => {
      lift(sample[pads+i]!);
      if (ports.visible) plumes[i]!(sample[flows+i]!);
      if (register.visible && i<3) octaveFlow[i]!(sample[flows+i]!);
    });
    // The close-up of the lips is the same person: the coat and the hands stay on, and a finer face takes the head's place.
    const person=whole || view==="lips";
    playKeys(view==="hands" || person && dressed ? contacts : undefined,anatomy && !(view==="lips"),sample,person);
    if(dressed) {
      dressed.root.visible=person;
      const air=contacts?.subarray(oralAt);
      if(person && air) dressed.pose([air[10]!*1e6,air[11]!*1e6,air[12]!*1000],whole && anatomy,[1000*air[1]!,air[3]!,1000*(air[17]??0)]);
    }
    showPlayer?.(view,view==="lips" ? contacts?.subarray(oralAt) : contacts,anatomy,face);
    if (field.visible && (change || sample.some((v,i)=>i>=pads && v!==last[i])))
      paint(sample,tap,window,soaked);
  }
  return {model,keys,update,dress,ahead,exchange,alloy:[finish,polished,satin,leaf],blankVolume,rings};
}

/** Reflection cards for WebGL. On WebGPU a panorama here
 * would force native node draws and disable the cinematic jitter. */
function softboxes() {
  const w = 768, h = 384, data = new Uint16Array(4*w*h);
  for (let y=0; y<h; y++) for (let x=0; x<w; x++) {
    const u = x/w, v = y/h;
    // Strip banks, white silk, narrow gold reflectors and black flags.
    // Dark gaps are as important as the lights on a polished turned part.
    const stripe=(a:number,b:number,r:number,s:number)=>
      Math.abs(u-a)<r && Math.abs(v-b)<s ? 1-.34*(v-b)/s : 0;
    const top=3.4*stripe(.47,.857,.27,.026)+3.1*stripe(.47,.815,.27,.006);
    const warm=4.3*stripe(.126,.58,.021,.25)+7.5*stripe(.160,.58,.005,.25)+
      1.3*stripe(.78,.306,.14,.018)+4.1*stripe(.823,.57,.009,.19);
    const cool=5.6*stripe(.611,.595,.038,.183)+4.7*stripe(.673,.595,.007,.183)+
      2.5*stripe(.36,.31,.041,.12)+5*stripe(.958,.538,.004,.21);
    const fill=.125+.038*(1-v)**2;
    const k=4*(y*w+x);
    data[k]=T.DataUtils.toHalfFloat(fill+top+warm+.72*cool);
    data[k+1]=T.DataUtils.toHalfFloat(fill+top+.82*warm+.89*cool);
    data[k+2]=T.DataUtils.toHalfFloat(fill+top+.61*warm+cool);
    data[k+3]=T.DataUtils.toHalfFloat(1);
  }
  const hdr = new T.DataTexture(data,w,h,T.RGBAFormat,T.HalfFloatType);
  hdr.mapping = T.EquirectangularReflectionMapping;
  hdr.colorSpace = T.LinearSRGBColorSpace;
  hdr.minFilter = hdr.magFilter = T.LinearFilter;
  hdr.needsUpdate = true;
  return hdr;
}

/** An out-of-focus photographic set. The brass pendants and curved timber
 * bays are illustrative scenery, independent of the acoustic receiver. */
function auditorium() {
  const w=896,h=560;
  const texels=new Uint8Array(4*w*h);
  let seed=871;
  const gauss=(v:number)=>Math.exp(-v*v);
  for(let j=0;j<h;j++)for(let i=0;i<w;i++) {
    const u=i/w-.5,v=j/h-.5, a=2*pi*u;
    const rim=v-.066+.083*Math.cos(a);
    const rib=.5+.5*Math.sin(51*a+.47*Math.cos(a*6));
    const glow=gauss((u+.18)/.48)*gauss((v-.02)/.32);
    const wood=(.27+.45*rib+.28*Math.sin(a*13)**2)*gauss((v-.05)/.39);
    const trim=gauss((rim-.17)/.013)+.42*gauss((rim-.21)/.01)+.32*gauss((rim+.27)/.021);
    let light=0,ice=0;
    for (const lamp of [-.425,-.278,-.135,0,.135,.278,.425]) {
      const dx=u-lamp;
      if(Math.abs(dx)>.15)continue;
      const dy=rim-.042;
      const flare=gauss(dx/.036)*gauss(dy/.125);
      const lens=gauss(dx/.011)*gauss(dy/.036);
      const pools=gauss(dx/.072)*gauss(dy/.27);
      light+=pools*13+flare*31+lens*82;
      ice+=gauss((dx-.054)/.026)*gauss((rim-.218)/.116)*19;
    }
    const vignette=Math.max(.07,1-1.28*(u*u+1.7*v*v));
    const noise=(seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296;
    const k=4*(j*w+i);
    texels[k]=6+(5*glow+11*wood+13*trim+light)*vignette+noise;
    texels[k+1]=9+(10*glow+9*wood+8*trim+.66*light+.55*ice)*vignette+noise;
    texels[k+2]=13+(17*glow+9*wood+4*trim+.33*light+ice)*vignette+noise;
    texels[k+3]=255;
  }
  const map=new T.DataTexture(texels,w,h);
  map.minFilter=map.magFilter=T.LinearFilter;
  map.colorSpace=T.SRGBColorSpace;
  map.needsUpdate=true;
  // This is already an exposed sRGB plate. Keep its shadow detail
  // independent of the filmic curve on the foreground metal and wood.
  return new T.MeshBasicMaterial({map,toneMapped:false});
}

function studio(scene: T.Scene) {
  scene.background = new T.Color(0x091319);
  const stage = new T.Group();
  scene.add(stage);
  const key = new T.DirectionalLight(0xffead1,1.32);
  key.position.set(-.6,1.3,.62);
  key.target.position.x = .32;
  key.castShadow = true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-.41,right:.41,bottom:-.41,top:.41,near:.3,far:2.8});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.bias = -.00008;
  key.shadow.normalBias = .00025;
  key.shadow.radius = 4;
  const rim = new T.DirectionalLight(0x99ceff,1.82);
  rim.position.set(.42,.06,-.9);
  const kicker = new T.DirectionalLight(0xffbd80,.49);
  kicker.position.set(.18,-.28,.74);
  const bounce = new T.HemisphereLight(0xe4efff,0x805a3c,.14);
  stage.add(key,key.target,rim,kicker,bounce);
  const fabric = new T.PlaneGeometry(4,4,96,96);
  const dye = new T.BufferAttribute(new Float32Array(fabric.attributes.position!.count*3),3);
  for (let i=0; i<dye.count; i++) {
    const x = fabric.attributes.position!.getX(i), y = fabric.attributes.position!.getY(i);
    const spot = Math.exp(-9*(x+.16)**2-23*(y-.13)**2);
    const window = Math.exp(-67*(x-.16)**2-13*(y+.16)**2);
    dye.setXYZ(i,.0007+.004*spot+.004*window,.001+.009*spot+.002*window,.002+.015*spot+.001*window);
  }
  fabric.setAttribute("color",dye);
  const floor = mesh(stage,fabric,new T.MeshLambertMaterial({vertexColors:true,emissive:0x050708}));
  floor.name = "backdrop";
  floor.castShadow = false;
  floor.rotation.x = -pi/2;
  floor.position.set(.324,-.039,0);
  const plate=auditorium(),concert=mesh(stage,new T.PlaneGeometry(1,1),plate);
  concert.name="concert";
  return {stage,key,floor,plate,concert};
}

// Fit the projected envelope of the specimen including perspective at both
// ends. In camera coordinates, |x - centre| <= (distance - z) * slope.
// Intersect the corresponding bounds so the rim and the arrow tail both
// clear a narrow phone viewport, without stretching the instrument.
function fit(stage:T.Group, camera:T.PerspectiveCamera, detail:boolean) {
  const tan=Math.tan(T.MathUtils.degToRad(camera.fov/2));
  const w=.90*camera.aspect*tan,h=.86*tan;
  let left=Infinity,right=-Infinity,low=Infinity,high=-Infinity;
  function include(x:number,y:number,z:number) {
    const p=vector(x,y,z).multiplyScalar(.001).applyQuaternion(stage.quaternion).add(stage.position);
    left=Math.min(left,p.x-w*p.z);
    right=Math.max(right,p.x+w*p.z);
    low=Math.min(low,p.y-h*p.z);
    high=Math.max(high,p.y+h*p.z);
  }
  const rings:Point[]=detail ?
    [[-8.74,.12],[-5.62,.37],[15,2.48],[21,2.23],[40,3.23],[48.4,3.23]] :
    [[0,3.55],[56,13.3],[76,20],[163,25],[317,31],[424,27],[586,22],[641,25.86],[648,21.3]];
  for(const [x,r] of rings)for(let i=0;i<24;i++)include(x,r*Math.cos(pi*i/12),r*Math.sin(pi*i/12));
  if(detail)for(const y of [-.47,.47])for(const z of [-3.55,3.55])include(0,y,z);
  stage.position.x-=(left+right)/2;
  stage.position.y-=(low+high)/2;
  const distance=Math.max((right-left)/(2*w),(high-low)/(2*h));
  if(detail)stage.position.y+=.14*distance*tan;
  return distance;
}

// Rotate the whole photographic set into view space, so orbit and pan retain
// the same screen axes even in the diagonal full-length composition.
type FocusPort = ReturnType<typeof keywork>[number];
function frame(stage: T.Group, camera: T.PerspectiveCamera, controls: OrbitControls, view: string,
  focus?: FocusPort, tip=false, inside=false, mic?:number[], rest=false) {
  const aspect = camera.aspect;
  if (view==="sound" && mic) {
    const right=Math.max(.71,.648+mic[0]!+.17);
    const top=mic[1]!+.16;
    const centre=vector(right*.5,(top-.07)*.5,0);
    stage.getObjectByName("concert")!.visible=true;
    stage.getObjectByName("backdrop")!.visible=false;
    stage.rotation.set(.40,-.18,-.045);
    stage.position.copy(centre).negate().applyQuaternion(stage.quaternion);
    camera.fov=30;
    const reach=Math.max(top+.096,(right+.12)/aspect)/2;
    controls.target.set(0,0,0);
    camera.position.set(0,0,reach/Math.tan(T.MathUtils.degToRad(15))+.085);
    camera.zoom=1;
    camera.updateProjectionMatrix();
    controls.update();
    return;
  }
  if (view==="lips") {
    const centre=inside ? vector(.016,0,0) : vector(.008,.004,0);
    stage.getObjectByName("concert")!.visible=true;
    stage.getObjectByName("backdrop")!.visible=false;
    // The head upright on the screen, as in the whole view.
    stage.quaternion.setFromAxisAngle(vector(0,0,1),-stance.droop)
      .premultiply(new T.Quaternion().setFromAxisAngle(vector(0,1,0),inside ? -.58 : -.97))
      .premultiply(new T.Quaternion().setFromAxisAngle(vector(1,0,0),.13));
    stage.position.copy(centre).negate().applyQuaternion(stage.quaternion);
    camera.fov=30;
    const reach=inside ? Math.max(.014,.027/aspect) : Math.max(.047,.066/aspect);
    controls.target.set(0,0,0);
    camera.position.set(0,0,reach/Math.tan(T.MathUtils.degToRad(15)));
    camera.zoom=1;
    camera.updateProjectionMatrix();
    controls.update();
    return;
  }
  if (view==="whole") {
    // From the crown to below the elbows and the bell, a little to the player's right. The body stands upright on the screen.
    const {droop}=stance,yaw=-.66;
    stage.getObjectByName("concert")!.visible=true;
    stage.getObjectByName("backdrop")!.visible=false;
    stage.quaternion.setFromAxisAngle(vector(0,0,1),-droop)
      .premultiply(new T.Quaternion().setFromAxisAngle(vector(0,1,0),yaw))
      .premultiply(new T.Quaternion().setFromAxisAngle(vector(1,0,0),.05));
    const forward=.13,rise=-.165;
    stage.position.set(forward*Math.cos(droop)-rise*Math.sin(droop),forward*Math.sin(droop)+rise*Math.cos(droop),0)
      .negate().applyQuaternion(stage.quaternion);
    camera.fov=30;
    const reach=Math.max(.385,.36/aspect);
    controls.target.set(0,0,0);
    camera.position.set(0,0,reach/Math.tan(T.MathUtils.degToRad(15)));
    camera.zoom=1;
    camera.updateProjectionMatrix();
    controls.update();
    return;
  }
  if (view==="mouth" || view==="chest") {
    const lungs=view==="chest";
    const centre=lungs ? vector(-.01,-.157,0) : inside ? vector(.0003,-.0015,0) : vector(-.001,-.001,0);
    const span=lungs ? .366 : inside ? .018 : .055;
    const height=lungs ? .392 : inside ? .010 : .032;
    stage.getObjectByName("concert")!.visible=true;
    stage.getObjectByName("backdrop")!.visible=false;
    stage.rotation.set(lungs ? .20 : .04,lungs ? -1.32 : inside ? -.13 : -.09,0);
    stage.position.copy(centre).negate().applyQuaternion(stage.quaternion);
    camera.fov=30;
    const reach=Math.max(height,span/aspect)/2;
    controls.target.set(0,0,0);
    camera.position.set(0,0,reach/Math.tan(T.MathUtils.degToRad(15))+(lungs ? .070 : .001));
    camera.zoom=1;
    camera.updateProjectionMatrix();
    controls.update();
    return;
  }
  const detail = view === "reed", whole = view === "instrument", hands = view === "hands";
  // The touch of a long lever can be 27 cm from its cup. Frame the
  // player's end at rest so the whole stroke stays visible on replay.
  const button = rest ? vector(restAt[0],restAt[2],-restAt[1]).multiplyScalar(.001) : hands && focus
    ? focus.button.position.clone().add(focus.button.parent!.position).multiplyScalar(.001)
    : undefined;
  // Retain a natural perspective through very wide desktop windows.
  camera.fov=Math.min(detail ? 52 : 35,T.MathUtils.radToDeg(2*Math.atan((detail ? .46 : .57)/aspect)));
  const oct = view==="octave", joint = view==="keys", close = !!focus || oct || joint;
  const angle = hands ? -.14 : close ? (oct ? -.18 : -.36) :
    whole ? -.89*Math.atan(1/aspect) : detail ? -.24-.25*clamp((1.65-aspect)/.65,0,1) : -.48*Math.atan(1/aspect);
  const look = (focus?.angle??0)+(oct ? .81 : .61);
  // Look across the supporting thumb to see the contact with the rest.
  const eye = (rest ? vector(.80,-.38,.62) : button ? (button.y<0 ? vector(-.84,-.46,.39) :
      vector(-.22,.48,button.x<.29 ? .93 : -.93)) :
    focus ? vector(-.36,Math.cos(look),Math.sin(look)) :
    hands ? vector(.18,1,.29) : oct ? vector(.142,.69,1) : joint ? vector(.53,1,.21) :
    whole ? vector(.64,.87,-.415) : detail ? vector(-.86,.16,.42) :
      view === "bore" ? vector(.18,.35,1) : vector(.21,.32,1)).normalize();
  const floor = stage.getObjectByName("backdrop")!;
  const normal = detail ? eye : vector(0,eye.y,eye.z).normalize();
  floor.quaternion.setFromUnitVectors(vector(0,0,1),normal);
  floor.position.copy(normal).multiplyScalar(detail ? -.058 : -.042);
  if(!detail)floor.position.x = .324;
  const across = vector(1,0,0).projectOnPlane(eye).normalize();
  const up = eye.clone().cross(across);
  stage.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(across,up,eye)).invert();
  stage.quaternion.premultiply(new T.Quaternion().setFromAxisAngle(vector(0,0,1),angle));
  const span = button ? .086 : hands ? .335 : focus ? .036 : oct ? .08 : joint ? .162 :
    detail ? .0188 : whole ? .648 : view === "bore" ? .66 : .72;
  const mid = hands ? .28 : focus ? focus.x/1000 : oct ? .101 : joint ? .327 :
    detail ? .006 : view === "vents" ? .354 : .324;
  const halfHeight = button ? .026 : hands ? .077 : close ? (focus ? .01 : oct ? .022 : .025) : detail ? .0036 : whole ? .036 : .075;
  const projected = span*Math.sqrt(1-eye.x**2)/2;
  const reach = Math.max((projected*Math.cos(angle)+ (close ? .003 : detail ? .001 : .019))/aspect,
    projected*Math.abs(Math.sin(angle))+halfHeight);
  let dist = Math.hypot(reach/Math.tan(T.MathUtils.degToRad(camera.fov/2)),span*eye.x/2);
  const offset = eye.x*(span/2)**2 / (dist/2 + Math.hypot(dist/2,eye.x*span/2));
  const centre=button ?? (focus ? vector(mid,focus.seat*.001*Math.cos(focus.angle),focus.seat*.001*Math.sin(focus.angle)) :
    vector(mid+offset,oct ? .011 : close ? .009 : view === "bore" ? .061 : view==="vents" ? .024 : 0,0));
  stage.position.copy(centre).negate().applyQuaternion(stage.quaternion);
  if((whole && !close) || detail)dist=fit(stage,camera,detail);
  if(detail && tip) {
    // Look straight into the channel. Only the reed is visible here.
    // Omit the axial jet arrow to expose the gap behind it.
    stage.quaternion.setFromAxisAngle(vector(0,1,0),pi/2);
    stage.position.set(0,0,0);
    floor.quaternion.setFromUnitVectors(vector(0,0,1),vector(-1,0,0));
    floor.position.set(.058,0,0);
    dist=.010 / (2*aspect*Math.tan(T.MathUtils.degToRad(camera.fov/2)));
    dist=Math.max(.0091,dist);
  }
  const concert=stage.getObjectByName("concert")!;
  concert.visible=(whole || hands) && !close;
  floor.visible=!concert.visible;
  controls.target.set(0,0,0);
  camera.position.set(0,0,dist);
  camera.zoom = 1;
  camera.updateProjectionMatrix();
  controls.update();
}

// Keep the defocused lights behind the entire specimen, even on a tight
// orbit around the bell. Only the background follows the camera.
function followCamera(stage:T.Group, camera:T.PerspectiveCamera, target:T.Vector3, concert:T.Object3D, scratch:T.Vector3) {
  if(!concert.visible)return;
  const d=target.distanceTo(camera.position)+.86;
  const h=2*d*Math.tan(T.MathUtils.degToRad(camera.fov/2));
  const lead=camera.getWorldDirection(scratch);
  concert.scale.set(h*Math.max(1.6,camera.aspect)*1.25,h*1.25,1);
  const inverse=concert.quaternion.copy(stage.quaternion).invert();
  concert.position.set(-.09*h*lead.x,-.06*h*lead.y,-d).applyQuaternion(camera.quaternion)
    .add(camera.position).sub(stage.position).applyQuaternion(inverse);
  inverse.multiply(camera.quaternion);
}

type WebGPU = Pick<T.WebGLRenderer, "setDrawingBufferSize" | "shadowMap" | "dispose"> & {
  backend: {device: GPUDevice};
  init(): Promise<void>;
  renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>;
  info: { f3d: { visualPreset: {name:string}; idle: {reason:string} } };
  onDeviceLost:(info:{message:string})=>void;
};
type Factory = {
  probeWebGLHost():Promise<unknown>;
  createWebGPURendererClass(three:typeof import("three/webgpu"), options:Record<string,unknown>):
    new(options:T.WebGLRendererParameters)=>WebGPU;
};
const [loadRenderer] = Object.values(import.meta.glob<Factory>("../../../../franken_threed/tools/ingest/three_renderer.mjs"));
const cinematic = "FrankenThreeD · WebGPU · Cinematic";

async function webgpu(canvas: HTMLCanvasElement) {
  if (!loadRenderer) throw new Error("FrankenThreeD module missing");
  const {probeWebGLHost,createWebGPURendererClass} = await loadRenderer();
  const firstAdapter = await probeWebGLHost();
  if (!firstAdapter) throw new Error("WebGPU adapter unavailable");
  const Renderer = createWebGPURendererClass(await import("three/webgpu"),{
    firstAdapter, maxDraws:256, visualPreset:"cinematic", visualStaging:"none", autoIbl:"studio-softbox",
    agxLook:"punchy", idleRefine:true, idleMaxSamples:16,
  });
  const source=document.createElement("canvas");
  const renderer = new Renderer({canvas:source,antialias:true});
  try {
    await renderer.init();
    return {renderer, resolve:film(renderer.backend.device,source,canvas)};
  } catch (error) {
    renderer.dispose();
    throw error;
  }
}

export async function createOboeStage(canvas: HTMLCanvasElement, geometry: Geometry,
  player?:PlayerSection, idle?:Float32Array) {
  const invalid = (bore:number[][]) => bore.length<2 ||
    bore[0]![0]!==0 || Math.abs(bore.at(-1)![0]!-.648)>1e-6 ||
    bore.some((row,i)=>!row.every(Number.isFinite) || !(row[1]!>0) ||
      !(row[0]!>(i ? bore[i-1]![0]! : -1)));
  if (geometry.holes.length!==holes || invalid(geometry.bore) || (geometry.soaked && invalid(geometry.soaked)) ||
      geometry.holes.some(row=>!row.every(Number.isFinite) ||
        !(row[0]!>0 && row[0]!<.648 && row[1]!>0 && row[2]!>0))) {
    throw new Error("Invalid oboe geometry");
  }
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(35,1,.0005,6);
  const {stage,key,floor,concert,plate} = studio(scene);
  const {model,keys,update,dress,ahead,exchange,alloy,blankVolume,rings} = instrument(stage,geometry,player);
  // FrankenThreeD keeps prepared draws on the scene. Swapping the skin,
  // ribs and blade section on one scene made WebKit rebuild them on
  // every return and blocked audio delivery. Only the empty roots differ.
  // The live keyboard prewarms these roots. The recital can also use
  // the low-latency view with the same geometry, controls and probe row.
  const liveViews = idle ? ["hands","mouth","lips","chest"] : [];
  const roots = new Map(liveViews.map(name=>[name,scene.clone(false)] as const));
  function sceneFor(name:string) {
    const root=roots.get(name) ?? scene;
    if (stage.parent!==root) root.add(stage);
    return root;
  }
  const sample = new Float32Array(spread+1), last = sample.slice().fill(NaN);
  let view = "instrument", drawn = "", backend = "", width = 0, height = 0;
  let renderer: T.WebGLRenderer | WebGPU, controls: OrbitControls;
  const label=canvas.ownerDocument.getElementById("renderer");
  const choice=label && canvas.getContext("webgl2",{antialias:true})
    ? recitalRenderer(canvas,label,!!(navigator.gpu && loadRenderer),cinematic) : undefined;
  const fast="WebGL 2 · Fast", studioShadow=key.shadow, quickShadow=studioShadow.clone();
  let gl:T.WebGLRenderer|undefined, native:Awaited<ReturnType<typeof webgpu>>|undefined;
  let cards:ReturnType<typeof softboxes>|undefined, nextStudio:boolean|undefined;
  let resolve: ReturnType<typeof film> | undefined, density=0;
  let busy = false, pending = false, disposed = false, restoring = false, settle = 0;
  let framing = false, bound = false;
  let framingId = 0, tip=false;
  let station=0, aperture:Float32Array|undefined, probeChanged=false;
  let contacts:Float32Array|undefined, anatomy=false;
  let variant = "", presented = "";
  const cut = () => variant === "foil" ? 3 : variant === "gold" ? 2 : 0;
  let focus: FocusPort | undefined;
  let atRest=false;
  const listeners = new AbortController();
  const signal = listeners.signal;
  function announce(name: string) {
    backend = name;
    canvas.dataset.renderer = name;
    canvas.dispatchEvent(new CustomEvent("oboe-renderer",{bubbles:true,detail:name}));
  }
  function reframe() {
    // A render already in flight may still show another key or the
    // previous camera. Only label the new framing once it has presented.
    framingId++;
    canvas.setAttribute("aria-busy","true");
    canvas.removeAttribute("data-ready");
    framing=true;
    frame(stage,camera,controls,view,focus,tip,anatomy,geometry.listening?.seats[station],atRest);
    framing=false;
  }
  function reset() {
    // Home and double-click restore the pose around the selected key.
    // A new selection (including the full instrument) comes from draw().
    reframe();
    request();
  }

  function zoom(factor:number) {
    if(disposed || !Number.isFinite(factor) || factor<=0)return;
    const offset=camera.position.clone().sub(controls.target);
    camera.position.copy(controls.target).add(offset.setLength(
      clamp(offset.length()/factor,controls.minDistance,controls.maxDistance)));
    controls.update();
  }
  const point=new T.Vector3(), anchor=new T.Vector3(), eye=new T.Vector3();
  function axisPoint(xMetres:number) {
    model.localToWorld(point.set(1000*xMetres,0,0)).project(camera);
    return {x:width*(point.x+1)/2,y:height*(1-point.y)/2,
      visible:bound && !disposed && view==="instrument" &&
        Math.abs(point.x)<1 && Math.abs(point.y)<1 && Math.abs(point.z)<1};
  }
  function portPoint(index:number) {
    const key=keys[index];
    if(disposed || !bound || !key || view==="reed" || view==="bore")
      return {x:0,y:0,visible:false};
    key.pin.getWorldPosition(point);
    // Suppress the overlay when a ray to the key passes through the
    // wooden joint. This tests the local cylinder, not other keywork.
    model.worldToLocal(anchor.copy(point));
    model.worldToLocal(eye.copy(camera.position)).sub(anchor);
    const t=clamp(-(eye.y*anchor.y+eye.z*anchor.z)/(eye.y**2+eye.z**2 || 1),0,1);
    const nearest=anchor.addScaledVector(eye,t);
    const hidden=nearest.x>48 && nearest.x<648 && Math.hypot(nearest.y,nearest.z)<key.body;
    point.project(camera);
    return {x:width*(point.x+1)/2,y:height*(1-point.y)/2,
      visible:!hidden && Math.abs(point.x)<1 && Math.abs(point.y)<1 && Math.abs(point.z)<1};
  }
  function resize() {
    const w = canvas.clientWidth || 640, h = canvas.clientHeight || 400;
    const dpr=clamp(window.devicePixelRatio,1,4);
    if (w===width && h===height && dpr===density) return;
    const reframing=w!==width || h!==height;
    density=dpr;
    width=w;
    height=h;
    // Resolve the entire footprint of each display pixel on the same GPU,
    // including during playback. Keep the HDR targets within their budget.
    const scale = Math.min(resolve ? Math.max(2.25,1.5*dpr) : Math.max(2,dpr),
      Math.sqrt((w<600 ? 1_850_000 : 2_850_000)/(w*h)),4096/Math.max(w,h));
    if (resolve) {
      const output=Math.min(dpr,scale);
      const display=choice?.film ?? canvas;
      if(display.width!==Math.round(w*output)) display.width=Math.round(w*output);
      if(display.height!==Math.round(h*output)) display.height=Math.round(h*output);
    }
    renderer.setDrawingBufferSize(w,h,scale);
    camera.aspect=w/h;
    if(reframing) reframe();
  }
  function connect() {
    controls = new OrbitControls(camera,canvas);
    controls.minDistance = .009;
    controls.maxDistance = 4;
    controls.zoomToCursor = true;
    controls.listenToKeyEvents(canvas);
    // Keep vertical page scrolling over the canvas. Wheel zoom requires
    // focus or a brief intentional hover, never a passing scroll.
    canvas.style.touchAction = "pan-y";
    canvas.tabIndex = 0;
    let entered = Infinity;
    canvas.addEventListener("pointerenter",e=>{entered=e.timeStamp},{signal});
    canvas.addEventListener("wheel",e=>{
      if (e.metaKey || (canvas!==document.activeElement && e.timeStamp-entered<300)) e.stopImmediatePropagation();
    },{capture:true,passive:true,signal});
    canvas.addEventListener("dblclick",reset,{signal});
    canvas.addEventListener("keydown",e=>{
      if (e.key==="Home") {e.preventDefault();reset()}
    },{signal});
    controls.addEventListener("change",()=>{if (!framing) request()});
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=T.PCFShadowMap;
    width=height=0;
    resize();
  }
  let exposures=0;
  async function present(active:typeof renderer, refine=false) {
    followCamera(stage,camera,controls.target,concert,eye);
    if ("renderAsync" in active) {
      await active.renderAsync(sceneFor(view),camera);
      if (disposed || renderer!==active) return;
      const {visualPreset,idle}=active.info.f3d;
      // Keep the film history independent of the renderer's GI sweep.
      // It can take hundreds of frames to relight every probe. Average
      // only the last eight jittered exposures of an unchanged pose.
      if (idle.reason!=="converged-reuse") {
        resolve?.(refine ? "refine" : "fresh");
        exposures=refine ? exposures+1 : 1;
      }
      canvas.dataset.preset=visualPreset.name;
      canvas.dataset.idle=idle.reason;
      canvas.dataset.samples=String(exposures);
      if (canvas.dataset.preset!=="cinematic") throw new Error("Cinematic preset unavailable");
    } else active.render(scene,camera);
    if (choice && renderer===active && !disposed) {
      const studio="renderAsync" in active;
      choice.show(studio);
      const name=studio?cinematic:fast;
      if(backend!==name) announce(name);
    }
  }
  let resizePending=false;
  // The next frame, not this one: resizing inside the notice changes the layout it reports.
  const observer = new ResizeObserver(()=>{requestAnimationFrame(()=>{
    if (!restoring && !disposed) {resizePending=true;request()}
  })});
  window.addEventListener("resize",()=>{resizePending=true;request()},{signal});
  const stillPasses=12;
  function request(tail=stillPasses) {
    if (!bound || disposed || restoring) return;
    window.clearTimeout(settle);
    if (busy) {pending=true;return}
    busy=true;
    // Only change clip space and shadow targets between submitted frames.
    if(nextStudio!==undefined) {
      selectRenderer(nextStudio);
      nextStudio=undefined;
    }
    if (resizePending) {resizePending=false;resize()}
    const target=view, active=renderer, shot=framingId;
    exchange(cut());
    update(target,sample,last,drawn!==target || presented!==variant || probeChanged,tip,station,aperture,variant==="soaked",contacts,anatomy);
    probeChanged=false;
    presented=variant;
    last.set(sample);
    drawn=target;
    present(active,tail<7).then(()=>{
      if (disposed || restoring || renderer!==active) return;
      if (view===target && shot===framingId) {
        canvas.dataset.view=canvas.dataset.ready=target;
        canvas.dataset.variant=presented;
        canvas.removeAttribute("aria-busy");
        canvas.dispatchEvent(new Event("oboe-frame",{bubbles:true}));
      }
      busy=false;
      if (pending) {pending=false;request()}
      // Bound any still-frame work even if the renderer has more GI
      // probes to light. New audio or camera input cancels this tail.
      else if (tail && "renderAsync" in active && canvas.dataset.idle!=="converged-reuse") {
        settle=window.setTimeout(()=>{
          if (!document.hidden && canvas.clientWidth) request(tail-1);
        },tail===stillPasses?100:16);
      }
    }).catch(error=>{
      if (!disposed && !restoring && renderer===active) recover(error);
    });
  }
  function selectRenderer(studio:boolean) {
    renderer=studio ? native!.renderer : gl!;
    resolve=studio ? native!.resolve : undefined;
    sceneFor("instrument");
    scene.environment=studio ? null : cards!;
    if(studio)plate.color.setScalar(1);
    else plate.color.setRGB(1.7,2.1,2.55);
    (floor.material as T.MeshLambertMaterial).emissive.set(studio?0x050708:0x141d22);
    key.shadow=studio?studioShadow:quickShadow;
    camera.coordinateSystem=key.shadow.camera.coordinateSystem=
      studio?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem;
    key.shadow.camera.updateProjectionMatrix();
    camera.updateProjectionMatrix();
    if(!studio) {
      delete canvas.dataset.samples;
      canvas.dataset.preset=canvas.dataset.idle="none";
    }
    exposures=0;
    density=0;
    resizePending=true;
  }
  function fastView(error?: unknown) {
    if(error!==undefined) {
      console.warn("Oboe renderer fallback",error);
      canvas.dataset.reason=String(error);
    }
    observer.disconnect();
    controls?.dispose();
    renderer?.dispose();
    // A canvas which has actually hosted WebGPU cannot change context
    // type. Keep an untouched one (no WebGPU adapter) in place.
    let context=canvas.getContext("webgl2",{antialias:true});
    if (!context) {
      const fresh=canvas.cloneNode(false) as HTMLCanvasElement;
      context=fresh.getContext("webgl2",{antialias:true});
      if (!context) throw new Error("WebGL 2 unavailable");
      canvas.replaceWith(fresh);
      canvas=fresh;
    }
    gl=new T.WebGLRenderer({canvas,context,antialias:true});
    gl.toneMapping=T.ACESFilmicToneMapping;
    gl.toneMappingExposure=.89;
    // Keep a dark interval between the strip reflections on polished keys.
    cards=softboxes();
    scene.environmentIntensity=.38;
    selectRenderer(false);
    canvas.addEventListener("webglcontextlost",e=>{
      e.preventDefault();
      if(renderer!==gl)return;
      restoring=true;
      announce("Restoring WebGL…");
    },{signal});
    canvas.addEventListener("webglcontextrestored",()=>{
      if(renderer!==gl)return;
      restoring=busy=pending=false;
      announce(fast);
      request();
    },{signal});
    connect();
    announce(fast);
    observer.observe(canvas);
  }
  function retireStudio(error:unknown) {
    if(disposed)return;
    choice?.unavailable();
    const failed=native?.renderer;
    native=undefined;
    canvas.dataset.reason=String(error);
    if(failed && renderer===failed){
      nextStudio=false;
      restoring=busy=pending=false;
      request();
    }
    failed?.dispose();
  }
  async function changeView(studio:boolean) {
    if(!choice || disposed)return;
    if(studio && !native) {
      try {
        const result=await webgpu(choice.film);
        if(disposed){result.renderer.dispose();return}
        native=result;
        result.renderer.shadowMap.enabled=true;
        result.renderer.shadowMap.type=T.PCFShadowMap;
        result.renderer.onDeviceLost=info=>{
          if(native===result) retireStudio(info.message);
        };
      } catch(error){retireStudio(error);return}
    }
    nextStudio=studio;
    request();
  }
  function watch(gpu: WebGPU) {
    gpu.onDeviceLost=info=>{
      if (!disposed && renderer===gpu && !restoring) recover(info.message,true);
    };
  }
  async function recover(error: unknown, lost=false) {
    if(choice && native?.renderer===renderer){retireStudio(error);return}
    restoring=true;
    announce("Restoring the view…");
    try {
      if (lost) {
        renderer.dispose();
        const {renderer:next,resolve:presentFrame}=await webgpu(canvas);
        if (disposed) {next.dispose();return}
        renderer=next;
        resolve=presentFrame;
        watch(next);
        next.shadowMap.enabled=true;
        next.shadowMap.type=T.PCFShadowMap;
        width=0;
        resize();
        await present(next);
        announce(cinematic);
      } else if ("renderAsync" in renderer) fastView(error);
      else throw error;
    } catch (failure) {
      if (disposed) return;
      if ("renderAsync" in renderer && lost) {
        try {fastView(failure)} catch {announce("3D unavailable");return}
      } else {announce("3D unavailable");return}
    }
    restoring=busy=pending=false;
    request();
  }
  // Building the player, and opening that body, each hold the picture for a moment. Do it while nothing moves,
  // one step at a time. A phone does it when it is asked for.
  let stirred=0, warmed=false;
  function foresee() {
    if(disposed || matchMedia("(pointer:coarse)").matches) return;
    const quiet=window.requestIdleCallback ?? ((f:()=>void)=>window.setTimeout(f,400));
    quiet(()=>{
      if(disposed) return;
      if(!bound || busy || performance.now()-stirred<700) window.setTimeout(foresee,1200);
      else {
        const step=ahead();
        if(step) step.then(foresee,()=>{/* A click asks again and says so. */});
        else if(!warmed) {warmed=true;void dress().then(who=>gl?.compileAsync(who.root,camera,scene))}
      }
    },{timeout:5000});
  }
  function dispose() {
    if (disposed) return;
    disposed=true;
    window.clearTimeout(settle);
    observer.disconnect();
    listeners.abort();
    controls?.dispose();
    choice?.show(false);
    resolve=undefined;
    if(native && renderer!==native.renderer) native.renderer.dispose();
    if(gl && gl!==renderer) gl.dispose();
    renderer?.dispose();
    gl?.forceContextLoss();
    (key.shadow===studioShadow ? quickShadow : studioShadow).dispose();
    exchange(0);
    const materials=new Set<T.Material>(alloy);
    stage.traverse(obj=>{
      if (obj instanceof T.InstancedMesh) obj.dispose();
      if (obj instanceof T.Mesh) {
        obj.geometry.dispose();
        // The hand has a welded nail border but two material groups.
        if (Array.isArray(obj.material)) for (const m of obj.material) materials.add(m);
        else materials.add(obj.material);
      }
      if (obj instanceof T.DirectionalLight) obj.shadow.dispose();
    });
    for (const mat of materials) {
      if (mat instanceof T.MeshBasicMaterial || mat instanceof T.MeshStandardMaterial) mat.map?.dispose();
      if (mat instanceof T.MeshStandardMaterial) {
        mat.normalMap?.dispose();
        mat.roughnessMap?.dispose();
      }
      mat.dispose();
    }
    cards?.dispose();
  }
  // Warm the shader pipelines behind the busy state. The resize observer
  // cannot announce a ready view until a real probe has been supplied.
  canvas.setAttribute("aria-busy","true");
  restoring=true;
  if (choice) {
    fastView();
    choice.bind(changeView);
  } else try {
    ({renderer,resolve}=await webgpu(canvas));
    connect();
    // Prepare the contact views on the private canvas using the solver's
    // resting pose. The public canvas never shows a rehearsal frame.
    if (idle) {
      for (const name of liveViews) {
        const rest=name==="hands" ? idle.subarray(119,164) : idle.subarray(164);
        update(name,idle.subarray(0,sample.length),last,true,false,0,undefined,true,rest);
        await renderer.renderAsync(sceneFor(name),camera);
      }
    }
    update(view,sample,last,true);
    await present(renderer);
    watch(renderer);
    announce(cinematic);
  } catch (error) {
    try {fastView(error)} catch (failure) {dispose();throw failure}
  }
  observer.observe(canvas);
  restoring=false;
  window.setTimeout(foresee,2500);
  return {
    get backend(){return backend},
    blankVolume, rings,
    draw(name:string, probe:Float32Array, next:string,
      {tap=0, window, port=-1, inside=false, rest=false}: {tap?:number; window?:Float32Array; port?:number; inside?:boolean; rest?:boolean} = {}) {
      if (disposed) return;
      const count=probe.length>=sample.length ? sample.length : hydraulic;
      const row=probe.length===count ? probe : probe.subarray(0,count);
      if (row.length!==count || !row.every(Number.isFinite)) throw new Error("Invalid oboe probe row");
      const pinch=name==="mouth" || name==="lips", zoom=pinch && inside!==anatomy;
      const moved=name==="sound" && station!==tap;
      if(name==="hands" || pinch || name==="chest" || name==="whole") {
        const hand=name==="hands", whole=name==="whole" || name==="lips";
        const grip=hand ? probe.subarray(119,119+oralAt) : probe.subarray(whole ? 119 : 119+oralAt);
        const oral=grip.length-(whole ? oralAt : 0);
        if((hand ? grip.length!==oralAt : oral!==16 && oral!==18 && oral!==22) || !grip.every(Number.isFinite))
          throw new Error("Missing contact readings");
        if(inside!==anatomy || !contacts || contacts.length!==grip.length || grip.some((x,i)=>x!==contacts![i])) {
          contacts=grip.slice();
          anatomy=inside;
          probeChanged=true;
        }
      }
      const switched=variant!==next;
      if (station!==tap || aperture?.buffer!==window?.buffer || aperture?.byteOffset!==window?.byteOffset) {
        station=tap;
        aperture=window;
        probeChanged=true;
      }
      if (switched) {
        // An old asynchronous frame cannot reveal a new material. Keep
        // the visitor's orbit and zoom while the new geometry is drawn.
        variant=next;
        framingId++;
        canvas.setAttribute("aria-busy","true");
        canvas.removeAttribute("data-ready");
      }
      if((name==="whole" || name==="lips") && view!==name)
        dress().then(()=>{if(!disposed && view===name){probeChanged=true;request();foresee()}},
          error=>console.warn("The player could not be loaded.",error));
      // The previous pose may still be a reed close-up while a new
      // page loads. Frame the requested key together with the new view.
      const key = name==="reed" || name==="bore" ? undefined : keys[port];
      if (view!==name || focus!==key || atRest!==rest || zoom || moved) {
        atRest=rest;
        focus=key;
        view=name;
        reframe();
      } else if (!probeChanged && !switched && drawn===view && presented===variant && (count>hydraulic || sample[spread]===0) && row.every((v,i)=>v===sample[i])) return;
      if(count===hydraulic)sample.fill(0,hydraulic);
      sample.set(row);
      bound=true;
      stirred=performance.now();
      request();
    },
    tip(on:boolean) {
      tip=on;
      reset();
    },
    reset,zoom,portPoint,axisPoint,dispose,
  };
}
