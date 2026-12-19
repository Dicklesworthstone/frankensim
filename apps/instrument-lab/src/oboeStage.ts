/** One display frame is one row of the performance. The scene has no note, clock,
 * oscillator, or independent key schedule. Dimensions enter and leave in SI.
 * The drafting helpers work in millimetres along the specimen's +x axis. */
import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

type Geometry = { bore: number[][]; holes: number[][] };
type Point = [number, number];
type XYZ = [number, number, number];
type Patches = Map<T.Material, T.BufferGeometry[]>;
const vector = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
const pi = Math.PI;
const holes = 23, stations = 64, pads = 5, flows = pads + holes, pressure = flows + holes;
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

function ball(x: number, y: number, z: number, rx: number, ry = rx, rz = rx) {
  return new T.SphereGeometry(1, 24, 14).scale(rx, ry, rz).translate(x, y, z);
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

// The reed-blade derivation card supplies the 7.1 → 5.2 mm width, 11 mm
// scrape, 0.06 → 0.48 → 0.58 mm wall and 4.4 mm crown radius. Only the
// mid-slit separation is solved. Bend, edge taper and symmetry are a loft
// illustrating that coordinate, not independent modal measurements.
function cane(parent: T.Group) {
  const material = new T.MeshStandardMaterial({ map: grain(0xecaf59, .22), roughness: .59, side: T.DoubleSide });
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
    const wall = .06 + .42 * T.MathUtils.smoothstep(x, 0, 4) + .1 * T.MathUtils.smoothstep(x, 4, 11);
    const crown = 4.4 - Math.sqrt(4.4 ** 2 - 2.6 ** 2);
    const height = mix(crown * t, 1.2, sleeve);
    for (let k = 0; k < ring; k++) {
      const outer = k <= nz, u = (outer ? k : ring - k - 1) * 2 / nz - 1;
      const arc = Math.sqrt(1 - u * u);
      const skin = outer ? wall * (.7 + .3 * arc) : 0;
      xyz.push(x, height * arc + skin * mix(1, arc, sleeve), u * (halfWidth - (outer ? 0 : sleeve * wall)));
      bend.push(.5 * (1 - t) ** 2 * arc * (1 + shoulder*u*u));
      uv.push(.5 * (u + 1), i / nx);
      if (i === nx) continue;
      const a = i * ring + k, b = i * ring + (k + 1) % ring;
      indexes.push(a, b, a + ring, b, b + ring, a + ring);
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
  material.vertexColors = true;
  g.setAttribute("color",occlusion);
  g.setAttribute("position", positions);
  g.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
  g.computeVertexNormals();
  mesh(parent, g, material);
  mesh(parent, g, material).scale.y = -1;
  return (gap: number) => {
    // Negative displacement is compliant contact. Preserve the signed
    // value in the probe but never pass one cane surface through the other.
    const opening = Math.max(0,gap) * 1000;
    for (let i = 0; i < bend.length; i++) positions.setY(i, xyz[3 * i + 1]! + bend[i]! * opening);
    positions.needsUpdate = true;
    g.computeVertexNormals();
  };
}

function interpolate(profile: Point[], x: number) {
  for (let i = 1; i < profile.length; i++) {
    const [a, r] = profile[i - 1]!, [b, s] = profile[i]!;
    if (x <= b) return mix(r, s, clamp((x - a) / (b - a), 0, 1));
  }
  return profile[profile.length - 1]![1];
}

/** A turned exterior and illustrative hardware. The table specifies no
 * azimuths, outside radii, pivot arms or pad travel. The paired B-flat
 * holes have separate seats staggered around the same circumference. */
function keywork(parent: T.Group, series: number[][], outside: Point[], silver: T.Material, alloy: T.Material) {
  const fixed: Patches = new Map();
  const pad = new T.MeshStandardMaterial({color: 0x8c6746, roughness: .8});
  const black = new T.MeshStandardMaterial({color: 0x050403, roughness: .75});
  const sockets = [-.50,.35,-.14, .79,-.72,.10, -.73,.04,-.62,.62, .08,-.72,.05,.71,.08,-.72,.03,.72,.05,-.6,.1,-.48,.14];
  // Long nickel pivot rods, shouldered hinge tubes, needle springs and
  // slotted post heads across the upper and lower key stacks.
  for (const [start, end, side, posts] of [
    [71,278,-1,7], [95,283,1,7], [158,267,1.35,4],
    [293,539,-1,9], [294,517,1,8], [297,443,-1.35,5], [528,605,1,3],
  ] as const) {
    const point = (x: number): XYZ => [x, 8.3, side * (interpolate(outside, x) + 1.5)];
    add(fixed, alloy, wire(.84, point(start), point(end)));
    for (let i = 0; i < posts; i++) {
      const step = (end - start) / (posts - 1), x = start + i * step;
      const [, y, z] = point(x);
      add(fixed, silver, wire(1.2, [x,y*.52,z*.49], [x,y,z]));
      add(fixed, silver, ball(x,y,z,2,2.25,2.05));
      add(fixed, alloy, ball(x,y+1.96,z,1,.6,1));
      add(fixed, black, wire(.15, [x-.78,y+2.47,z-.31], [x+.78,y+2.47,z+.31]));
      if (i === posts - 1) continue;
      add(fixed, silver, wire(1.59, point(x+2), point(x+step-2)));
      for (const s of [2.8,step-2.8]) add(fixed, silver, ball(...point(x+s),.7,1.85,1.85));
      add(fixed, alloy, wire(.26, [x,y-1.8,z], [x+step-3,y-.85,z]));
    }
  }
  // Spatulas, thumb rest, long C/B/B-flat couplers and regulating screws.
  // Stationary hardware provides context for the 23 animated pad cups.
  for (const [x, side, reach] of [[128,1,20],[220,-1,23],[249,1,20],[262,1,23],[274,1,26],
    [258,-1,20],[269,-1,24],[381,1,20],[394,1,23],[420,-1,22],[433,-1,26],[446,-1,22]] as const) {
    const z = side*reach;
    add(fixed, silver, wire(1.48, [x+7,8,side*14],[x+6,11,z-side*3],[x,15,z]));
    add(fixed, silver, ball(0,0,0,7.4,1.62,3.75).rotateY(-side*.28).translate(x-3,15,z));
  }
  add(fixed,silver,wire(2.9,[361,-12,0],[361,-18,0],[367,-19,0]));
  add(fixed,silver,ball(367,-19,0,5,1.9,9));
  add(fixed,black,ball(367,-20,0,4.6,1.6,8.6));
  for(const [x,span,side] of [[79,62,-1],[107,47,1],[141,61,-1],[175,58,1],
    [197,42,-1],[235,38,-1],[240,79,1],[308,47,-1],[317,67,1],[365,70,-1],
    [402,96,1],[432,105,-1],[488,98,1]] as const) {
    const z = (i:number)=>side*(interpolate(outside,i)+1.5);
    const end = x+span;
    add(fixed,silver,wire(1.3,[x,8,z(x)],[x+5,12,z(x)*.79],
      [x+13,13,z(x)*.75],[end-9,13,z(end)*.75],[end-3,12,z(end)*.81],[end,8,z(end)]));
    add(fixed,silver,ball(x+10,13,z(x)*.76,3.3,1.4,2.4));
    add(fixed,alloy,new T.CylinderGeometry(1.3,1.3,1.5,20).translate(x+10,14.4,z(x)*.76));
    add(fixed,black,wire(.16,[x+9,15.14,z(x)*.76-.35],[x+11,15.14,z(x)*.76+.35]));
  }
  const keys = series.map((row, i) => {
    const x = row[0]! * 1000, r = row[1]! * 500, angle = sockets[i]!;
    const size = Math.max(2.43, r + 1.65);
    const body = interpolate(outside,x), seat = body + .76;
    const mount = new T.Group();
    mount.position.x = x;
    mount.rotation.x = angle;
    parent.add(mount);
    const pin = new T.Group(), side = angle < 0 || i===21 ? -1 : 1;
    const arm = side * (body + 1.5) * Math.cos(angle) - 8.3 * Math.sin(angle);
    const pivot = 8.3 * Math.cos(angle) + side * (body + 1.5) * Math.sin(angle);
    pin.position.set(0,pivot,arm);
    mount.add(pin);
    // Seats are circular rims around the actual bore diameters.
    const lip = new T.CylinderGeometry(r+.9,r+1.2,1.65,36).translate(0,seat-.87,0);
    const throat = new T.CylinderGeometry(r,r,.13,36).translate(0,seat,0);
    for (const piece of [lip,throat]) piece.rotateX(angle).translate(x,0,0);
    add(fixed, alloy, lip);
    add(fixed, black, throat);
    const mobile: Patches = new Map();
    const level = seat - pivot;
    const cup = (m:T.Material, g:T.BufferGeometry) => add(mobile,m,g.translate(0,level,-arm));
    cup(pad, new T.CylinderGeometry(size-.45,size-.72,.88,40).translate(0,.45,0));
    cup(silver, new T.CylinderGeometry(size-.18,size,1.15,40).translate(0,1.27,0));
    cup(silver, ball(0,1.76,0,size,.9,size));
    cup(silver, new T.TorusGeometry(size-.58,.43,8,40).rotateX(pi/2).translate(0,1.99,0));
    const main = [5,7,10,12,14,16,18].includes(i);
    if (main) {
      cup(silver, ball(0,2.68,0,5.8,.95,5.8));
      cup(silver, new T.TorusGeometry(5.22,.5,12,40).rotateX(pi/2).translate(0,3.1,0));
      cup(alloy, new T.TorusGeometry(2.15,.39,10,32).rotateX(pi/2).translate(0,3.54,0));
      cup(black, ball(0,3.58,0,1.81,.19,1.81));
    }
    add(mobile,silver,wire(i < 3 ? .94 : 1.38,[0,0,0],[0,level+1,-arm*.53],[0,level+1.58,-arm*.88]));
    add(mobile,silver,ball(0,0,0,2.8,1.87,1.87));
    assemble(pin,mobile);
    return {pin,angle,x,seat,rotation: Math.atan2(Math.min(3.9,.7*r+.65),Math.abs(arm)) * Math.sign(arm)};
  });
  assemble(parent,fixed);
  return keys;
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

function cutaway(parent: T.Group, bore: Point[], outside: Point[], series: number[][],
  wood: T.Material, silver:T.Material, gold:T.Material) {
  const radius = (x: number) => interpolate(bore,x);
  const length = bore[bore.length - 1]![0];
  // Solid rear half, two section faces and the exposed air. Include every
  // change of slope even if it falls between the 64 axial probes.
  mesh(parent, lathe(outside,64,true), wood);
  const edge = new T.MeshStandardMaterial({map:grain(0x654133,.33),roughness:.72,side:T.DoubleSide});
  const cut = new T.Shape();
  const start = outside[0]![0];
  cut.moveTo(start,radius(start));
  for (const [x,r] of outside) cut.lineTo(x,r);
  for (const [x,r] of bore.slice().reverse()) if (x >= start) cut.lineTo(x,r);
  cut.closePath();
  const face = new T.ShapeGeometry(cut);
  mesh(parent,face,edge);
  mesh(parent,face,edge).scale.y = -1;
  const fixed: Patches = new Map();
  // Fold the tone-hole chimneys into the cut plane, separating the
  // overlapping B-flat pair. The sleeved portion is the shortest length
  // in the card. The counterbore out to the wood surface is illustrative.
  const inside = new T.MeshStandardMaterial({color:0x060608,roughness:.76});
  const lids = series.map(([at,d,l],i)=>{
    const x = at!*1000, width = d!*1000, h = l!*1000, r = radius(x);
    const side = i===9 ? 1 : -1;
    const surface = Math.max(r+h,interpolate(outside,x));
    const c = side*(surface+r)/2;
    add(fixed,inside,new T.BoxGeometry(width,surface-r,.15).translate(x,c,.16));
    for (const sign of [-1,1]) add(fixed,gold,new T.BoxGeometry(.51,h,.25)
      .translate(x+sign*(width/2+.25),side*(r+h/2),.17));
    const cap = mesh(parent,ball(0,0,0,width/2+1.8,1.37,width/2+1.8),silver);
    cap.position.x = x;
    return (v:number) => {cap.position.y = side*(surface+1.37+Math.min(3.9,.35*width+.65)*v)};
  });
  // Staple and binding in longitudinal section.
  for(const side of [-1,1]){
    for (const [x,w,d,m] of [[34,28,1.02,gold],[20,11,.82,edge]] as const) {
      const slope = side*(radius(x+w/2)-radius(x-w/2))/w;
      add(fixed,m,new T.BoxGeometry(w,d,.56).rotateZ(Math.atan(slope)).translate(x,side*(radius(x)+d/2),0));
    }
    for (const x of [64,290,551,639]) {
      add(fixed,silver,new T.BoxGeometry(2,interpolate(outside,x)-radius(x),.3)
        .translate(x,side*(radius(x)+interpolate(outside,x))/2,.04));
    }
  }
  assemble(parent,fixed);

  const tick = new T.MeshBasicMaterial({color:0x88a4ad});
  const baseline = 57;
  mesh(parent,wire(.28,[0,baseline,0],[length,baseline,0]),tick);
  for (let x=0; x<=length; x+=100) mesh(parent,wire(.42,[x,baseline-2,0],[x,baseline+2,0]),tick);

  // One-dimensional pressure is constant across a plane section. Reuse
  // the same signed field for a second, displaced plot above the bore.
  // partita.rs selects the nearest pressure node on its 304-cell grid.
  const probes = Array.from({length:stations},(_,i)=>length*Math.round(304*i/(stations-1))/304);
  const xs = Array.from(new Set([...bore.map(row=>row[0]),...probes])).sort((a,b)=>a-b);
  const spans = xs.map(x=>{
    const lo = Math.max(0,probes.findIndex(q=>q>=x)-1);
    return {x,lo,weight:(x-probes[lo]!)/(probes[lo+1]!-probes[lo]!)};
  });
  // Reserve a station between each sample pair for its zero crossing.
  // Without a vertex there a sign reversal makes the two plot triangles
  // overlap, incorrectly painting both colours beyond the pressure node.
  const size = 2*xs.length-1;
  const coords = new T.BufferAttribute(new Float32Array(size*12),3);
  const colors = new T.BufferAttribute(new Float32Array(size*12),3);
  const triangles: number[] = [];
  for (let i=1; i<size; i++) {
    for (const a of [4*i,4*i+2]) triangles.push(a-4,a-3,a, a-3,a+1,a);
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position",coords);
  g.setAttribute("color",colors);
  g.setIndex(triangles);
  const field = mesh(parent,g,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,toneMapped:false}));
  field.frustumCulled = false;
  const ink = new T.Color();
  function mark(i:number,x:number,p:number) {
    const r = radius(x), scale = strength(p/100,300);
    coords.setXYZ(i,x,r,0);
    coords.setXYZ(i+1,x,-r,0);
    coords.setXYZ(i+2,x,baseline,0);
    coords.setXYZ(i+3,x,baseline+27*Math.sign(p)*scale,0);
    ink.copy(neutral).lerp(p<0?inward:outward,scale);
    for(let j=0; j<4; j++) colors.setXYZ(i+j,ink.r,ink.g,ink.b);
  }
  return (sample: Float32Array) => {
    lids.forEach((lift,i)=>lift(sample[pads+i]!));
    let prev = 0;
    for (let i=0; i<spans.length; i++) {
      const {x,lo,weight} = spans[i]!;
      const p = mix(sample[pressure+lo]!,sample[pressure+lo+1]!,weight);
      if (i) {
        const f=prev*p<0 ? prev/(prev-p) : .5;
        mark(8*i-4,mix(xs[i-1]!,x,f),prev*p<0 ? 0 : mix(prev,p,f));
      }
      mark(8*i,x,p);
      prev=p;
    }
    colors.needsUpdate = coords.needsUpdate = true;
  };
}

function instrument(scene: T.Group, geometry: Geometry) {
  const body = new T.Group(), keyGroup = new T.Group(), field = new T.Group();
  const reed = new T.Group(), ports = new T.Group(), flow = new T.Group();
  const model = new T.Group();
  scene.add(model);
  model.scale.setScalar(.001);
  model.add(body,keyGroup,field,reed,ports,flow);
  const bore: Point[] = geometry.bore.map(row => [row[0]!*1000, row[1]!*500]);
  const end = bore[bore.length-1]![0], rim = bore[bore.length-1]![1];
  const silver = new T.MeshStandardMaterial({color:0xf2efe9,metalness:.98,roughness:.185});
  const alloy = new T.MeshStandardMaterial({color:0xc1afa0,metalness:.88,roughness:.32});
  const gold = new T.MeshStandardMaterial({color:0xd6a251,metalness:.91,roughness:.25});
  const wood = new T.MeshPhysicalMaterial({map:grain(0x0e0b0c,.58),roughness:.3,clearcoat:.17,clearcoatRoughness:.18});
  const lining = new T.MeshStandardMaterial({color:0x1a0c07,roughness:.76});
  const thread = new T.MeshStandardMaterial({map:grain(0x78232e,.27,true),roughness:.74});
  const parts: Patches = new Map();
  const open = cane(reed);
  add(parts,gold,lathe([[24.7,1.45],[25,1.87],[42,2.63],[48,2.82],[48.35,3],[51,3]]));
  const winding:Point[] = [[18,2.19],[18.5,2.42],[23,2.21],[25,2.17],[36.8,2.91],[37,2.67]];
  add(parts,thread,lathe([[18,1.55],...winding,[37,2.26]]));
  for (let i=0; i<41; i++) {
    const x=18.12+i*.46;
    add(parts,thread,new T.TorusGeometry(interpolate(winding,x),.084,8,48)
      .rotateY(pi/2).rotateZ(-.023).translate(x,0,0));
  }
  for (const [x,r] of [[18,2.12],[19,2.47],[34,2.83],[37,2.83],[38,2.54]] as const) {
    add(parts,gold,new T.TorusGeometry(r,.16,8,40).rotateY(pi/2).translate(x,0,0));
  }
  assemble(reed,parts);
  // A turned finial around the projecting staple, tenons and concave bell.
  const outside: Point[] = [[48,3.1],[48,8.6],[48.4,9.5],[49.6,9.8],[51,9.5],[52,10.6],
    [54,12.6],[56,13.3],[59,13.3],[62,12.55],[63,11.94],[65,11.94],[66,12.1],[69,11.85],
    [120,11.5],[260,12.1],[284,12.45],[290,12.8],[295,12.8],[300,12.45],
    [405,13.3],[488,14.15],[530,14.78],[547,15.46],[552,15.63],[555,15.58],
    [572,15.93],[589,16.53],[604,17.28],[615,18.29],[622,19.48],[627,21.04],
    [631,23.42],[633,24.62],[635,25.18],[638,25.77],[641,25.86],[643,25.52],
    [645,24.6],[end-1,22.84],[end,21.3],[end,rim]];
  add(parts,wood,lathe(outside,128));
  add(parts,lining,lathe([...bore].reverse().filter(([x])=>x>=48),128));
  for (const [x,d] of [[64,.8],[282,1],[290,3.4],[294,.9],[301,.7],
    [545,1],[551,3.5],[556,.8],[636,1.1],[639,2.7]] as const) {
    const r=interpolate(outside,x)+.43;
    add(parts,silver,lathe([[x-d/2,r-1],[x-d/2,r-.16],[x-d*.36,r],[x+d*.36,r],[x+d/2,r-.16],[x+d/2,r-1]]));
  }
  assemble(body,parts);
  const keys = keywork(keyGroup,geometry.holes,outside,silver,alloy);
  const plumes = keys.map(({x,seat,angle}) =>
    arrow(ports,[x,(seat+6)*Math.cos(angle),(seat+6)*Math.sin(angle)],angle,73));
  const bell = arrow(ports,[end+2,0,0],0,73,true);
  const jet = arrow(flow,[-4,0,0],0,5.4,true,true);
  const paint = cutaway(field,bore,outside,geometry.holes,wood,silver,gold);
  return (view: string, sample: Float32Array, last: Float32Array, change: boolean) => {
    body.visible = keyGroup.visible = view !== "bore" && view !== "reed";
    field.visible = view === "bore";
    ports.visible = view === "vents";
    reed.visible = view !== "bore";
    flow.visible = view === "reed";
    if (reed.visible && (change || sample[2] !== last[2])) open(sample[2]!);
    if (flow.visible) jet(sample[3]!);
    if (ports.visible) bell(sample[4]!);
    if (keyGroup.visible) keys.forEach(({pin,rotation},i) => {
      pin.rotation.x = rotation*sample[pads+i]!;
      if (ports.visible) plumes[i]!(sample[flows+i]!);
    });
    if (field.visible && (change || sample.some((v,i)=>i>=pads && v!==last[i]))) paint(sample);
  };
}

/** Long photographic strip lights in a dark studio keep the contours of
 * the nickel hardware readable through an orbit, including on WebGL. */
function softboxes() {
  const w = 256, h = 128, data = new Float32Array(4*w*h);
  for (let y=0; y<h; y++) for (let x=0; x<w; x++) {
    const u = x/w, v = y/h;
    const top = v>.73 && v<.79 ? 2.2 : .036;
    const warm = u>.12 && u<.19 && v>.16 && v<.76 ? 3.8 : .018;
    const cool = u>.60 && u<.72 && v>.53 && v<.61 ? 3.2 : .016;
    data.set([top+warm+.6*cool,top+.86*warm+.87*cool,top+.62*warm+cool,1],4*(y*w+x));
  }
  const hdr = new T.DataTexture(data,w,h,T.RGBAFormat,T.FloatType);
  hdr.mapping = T.EquirectangularReflectionMapping;
  hdr.minFilter = hdr.magFilter = T.LinearFilter;
  hdr.needsUpdate = true;
  return hdr;
}

function studio(scene: T.Scene) {
  scene.background = new T.Color(0x142932);
  scene.environment = softboxes();
  const stage = new T.Group();
  scene.add(stage);
  const key = new T.DirectionalLight(0xffebd5,2);
  key.position.set(-.15,1.3,.64);
  key.target.position.x = .32;
  key.castShadow = true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-.41,right:.41,bottom:-.41,top:.41,near:.3,far:2.8});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.bias = -.00008;
  key.shadow.normalBias = .00025;
  const rim = new T.DirectionalLight(0xd9efff,2.2);
  rim.position.set(.7,.25,-.9);
  const bounce = new T.HemisphereLight(0xd1e8ff,0x836047,.28);
  stage.add(key,key.target,rim,bounce);
  const fabric = new T.PlaneGeometry(4,4,96,96);
  const dye = new T.BufferAttribute(new Float32Array(fabric.attributes.position!.count*3),3);
  for (let i=0; i<dye.count; i++) {
    const x = fabric.attributes.position!.getX(i), y = fabric.attributes.position!.getY(i);
    const spot = Math.exp(-7*(x+.13)**2-29*(y-.11)**2);
    dye.setXYZ(i,.001+.003*spot,.003+.024*spot,.007+.032*spot);
  }
  fabric.setAttribute("color",dye);
  const floor = mesh(stage,fabric,new T.MeshLambertMaterial({vertexColors:true,emissive:0x08121a}));
  floor.name = "backdrop";
  floor.castShadow = false;
  floor.rotation.x = -pi/2;
  floor.position.set(.324,-.039,0);
  return stage;
}

// Rotate the whole photographic set into view space, so orbit and pan retain
// the same screen axes even in the diagonal full-length composition.
function frame(stage: T.Group, camera: T.PerspectiveCamera, controls: OrbitControls, view: string) {
  const aspect = camera.aspect;
  const detail = view === "reed", whole = view === "instrument";
  const angle = whole ? -.85*Math.atan(1/aspect) : detail ? -.24 : -.48*Math.atan(1/aspect);
  const eye = (whole ? vector(.71,.73,.36) : detail ? vector(-.81,.026,.55) :
    view === "bore" ? vector(.02,.24,1) : vector(.21,.32,1)).normalize();
  const floor = stage.getObjectByName("backdrop")!;
  const normal = vector(0,eye.y,eye.z).normalize();
  floor.quaternion.setFromUnitVectors(vector(0,0,1),normal);
  floor.position.copy(normal).multiplyScalar(-.042).x = .324;
  const across = vector(1,0,0).projectOnPlane(eye).normalize();
  const up = eye.clone().cross(across);
  stage.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(across,up,eye)).invert();
  stage.quaternion.premultiply(new T.Quaternion().setFromAxisAngle(vector(0,0,1),angle));
  const span = detail ? .021 : whole ? .648 : view === "bore" ? .66 : .72;
  const mid = detail ? .005 : view === "vents" ? .354 : .324;
  const halfHeight = detail ? .0036 : whole ? .036 : .075;
  const projected = span*Math.sqrt(1-eye.x**2)/2;
  const reach = Math.max((projected*Math.cos(angle)+ (detail ? .001 : .019))/aspect,
    projected*Math.abs(Math.sin(angle))+halfHeight);
  const dist = Math.hypot(reach/Math.tan(T.MathUtils.degToRad(camera.fov/2)),span*eye.x/2);
  const offset = eye.x*(span/2)**2 / (dist/2 + Math.hypot(dist/2,eye.x*span/2));
  stage.position.set(-mid-offset,view === "bore" || view === "vents" ? -.024 : 0,0).applyQuaternion(stage.quaternion);
  controls.target.set(0,0,0);
  camera.position.set(0,0,dist);
  camera.zoom = 1;
  camera.updateProjectionMatrix();
  controls.update();
}

type WebGPU = Pick<T.WebGLRenderer, "setDrawingBufferSize" | "shadowMap" | "dispose"> & {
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
    firstAdapter, maxDraws:256, visualPreset:"cinematic", visualStaging:"none", autoIbl:"none",
    agxLook:"punchy", idleRefine:true, idleMaxSamples:16,
  });
  const renderer = new Renderer({canvas,antialias:true});
  try {
    await renderer.init();
    return renderer;
  } catch (error) {
    renderer.dispose();
    throw error;
  }
}

export async function createOboeStage(canvas: HTMLCanvasElement, geometry: Geometry) {
  if (geometry.holes.length!==holes || geometry.bore.length<2 ||
      geometry.bore[0]![0]!==0 || Math.abs(geometry.bore.at(-1)![0]!-.648)>1e-6 ||
      geometry.bore.some((row,i)=>!row.every(Number.isFinite) || !(row[1]!>0) ||
        !(row[0]!>(i ? geometry.bore[i-1]![0]! : -1))) ||
      geometry.holes.some(row=>!row.every(Number.isFinite) ||
        !(row[0]!>0 && row[0]!<.648 && row[1]!>0 && row[2]!>0))) {
    throw new Error("Invalid oboe geometry");
  }
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(35,1,.0005,6);
  const stage = studio(scene), update = instrument(stage,geometry);
  const sample = new Float32Array(pressure+stations), last = sample.slice().fill(NaN);
  let view = "instrument", drawn = "", backend = "", width = 0, height = 0;
  let renderer: T.WebGLRenderer | WebGPU, controls: OrbitControls;
  let busy = false, pending = false, disposed = false, restoring = false, settle = 0;
  let framing = false, bound = false;
  const listeners = new AbortController();
  const signal = listeners.signal;
  function announce(name: string) {
    backend = name;
    canvas.dataset.renderer = name;
    canvas.dispatchEvent(new CustomEvent("oboe-renderer",{bubbles:true,detail:name}));
  }
  function reframe() {
    framing=true;
    frame(stage,camera,controls,view);
    framing=false;
  }
  function reset() {
    reframe();
    request();
  }
  function resize() {
    const w = canvas.clientWidth || 640, h = canvas.clientHeight || 400;
    if (w===width && h===height) return;
    width=w;
    height=h;
    const scale = Math.min(clamp(window.devicePixelRatio,2,3),Math.sqrt(2_850_000/(w*h)));
    renderer.setDrawingBufferSize(w,h,scale);
    camera.aspect=w/h;
    reframe();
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
  async function present(active:typeof renderer) {
    if ("renderAsync" in active) {
      await active.renderAsync(scene,camera);
      if (disposed || renderer!==active) return;
      canvas.dataset.preset=active.info.f3d.visualPreset.name;
      canvas.dataset.idle=active.info.f3d.idle.reason;
      if (canvas.dataset.preset!=="cinematic") throw new Error("Cinematic preset unavailable");
    } else active.render(scene,camera);
  }
  const observer = new ResizeObserver(()=>{
    if (!restoring && !disposed) {resize();request()}
  });
  function request(tail=18) {
    if (!bound || disposed || restoring) return;
    window.clearTimeout(settle);
    if (busy) {pending=true;return}
    busy=true;
    const target=view, active=renderer;
    update(target,sample,last,drawn!==target);
    last.set(sample);
    drawn=target;
    present(active).then(()=>{
      if (disposed || restoring || renderer!==active) return;
      if (view===target) {
        canvas.dataset.view=canvas.dataset.ready=target;
        canvas.removeAttribute("aria-busy");
      }
      busy=false;
      if (pending) {pending=false;request()}
      // Bound any still-frame work even if the renderer has more GI
      // probes to light. New audio or camera input cancels this tail.
      else if (tail && "renderAsync" in active && canvas.dataset.idle!=="converged-reuse") {
        settle=window.setTimeout(()=>request(tail-1),tail===18?100:16);
      }
    }).catch(error=>{
      if (!disposed && !restoring && renderer===active) recover(error);
    });
  }
  function fallback(error: unknown) {
    console.warn("Oboe renderer fallback",error);
    observer.disconnect();
    controls?.dispose();
    renderer?.dispose();
    canvas.dataset.reason=String(error);
    canvas.dataset.preset=canvas.dataset.idle="none";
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
    const gl=new T.WebGLRenderer({canvas,context,antialias:true});
    renderer=gl;
    gl.toneMapping=T.AgXToneMapping;
    gl.toneMappingExposure=1.1;
    canvas.addEventListener("webglcontextlost",e=>{
      e.preventDefault();
      restoring=true;
      announce("Restoring WebGL…");
    },{signal});
    canvas.addEventListener("webglcontextrestored",()=>{
      restoring=busy=pending=false;
      announce("WebGL 2");
      request();
    },{signal});
    connect();
    announce("WebGL 2");
    observer.observe(canvas);
  }
  function watch(gpu: WebGPU) {
    gpu.onDeviceLost=info=>{
      if (!disposed && renderer===gpu && !restoring) recover(info.message,true);
    };
  }
  async function recover(error: unknown, lost=false) {
    restoring=true;
    announce("Restoring the view…");
    try {
      if (lost) {
        renderer.dispose();
        const next=await webgpu(canvas);
        if (disposed) {next.dispose();return}
        renderer=next;
        watch(next);
        next.shadowMap.enabled=true;
        next.shadowMap.type=T.PCFShadowMap;
        width=0;
        resize();
        await present(next);
        announce(cinematic);
      } else if ("renderAsync" in renderer) fallback(error);
      else throw error;
    } catch (failure) {
      if (disposed) return;
      if ("renderAsync" in renderer && lost) {
        try {fallback(failure)} catch {announce("3D unavailable");return}
      } else {announce("3D unavailable");return}
    }
    restoring=busy=pending=false;
    request();
  }
  function dispose() {
    if (disposed) return;
    disposed=true;
    window.clearTimeout(settle);
    observer.disconnect();
    listeners.abort();
    controls?.dispose();
    renderer?.dispose();
    if (renderer instanceof T.WebGLRenderer) renderer.forceContextLoss();
    const materials=new Set<T.Material>();
    scene.traverse(obj=>{
      if (obj instanceof T.Mesh) {obj.geometry.dispose();materials.add(obj.material)}
      if (obj instanceof T.DirectionalLight) obj.shadow.dispose();
    });
    for (const mat of materials) {
      if (mat instanceof T.MeshStandardMaterial) mat.map?.dispose();
      mat.dispose();
    }
    scene.environment?.dispose();
  }
  // Warm the shader pipelines behind the busy state. The resize observer
  // cannot announce a ready view until a real probe has been supplied.
  canvas.setAttribute("aria-busy","true");
  restoring=true;
  try {
    renderer=await webgpu(canvas);
    connect();
    update(view,sample,last,true);
    await present(renderer);
    watch(renderer);
    announce(cinematic);
  } catch (error) {
    try {fallback(error)} catch (failure) {dispose();throw failure}
  }
  observer.observe(canvas);
  restoring=false;
  return {
    get backend(){return backend},
    draw(name:string, probe:Float32Array) {
      if (disposed) return;
      if (probe.length!==sample.length || !probe.every(Number.isFinite)) throw new Error("Invalid oboe probe row");
      if (view!==name) {
        view=name;
        canvas.setAttribute("aria-busy","true");
        reframe();
      } else if (drawn===view && probe.every((v,i)=>v===sample[i])) return;
      sample.set(probe);
      bound=true;
      request();
    },
    reset,dispose,
  };
}
