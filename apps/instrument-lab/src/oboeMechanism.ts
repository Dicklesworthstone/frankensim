/**
 * Optical construction of the Conservatoire mechanism, in millimetres.
 * The bore profile, port positions, diameters and shortest chimney lengths
 * are specimen data. Azimuths and hardware are an artist's reconstruction
 * based on the Greenwald key diagram and close-ups of Lorée keywork. Each
 * motion has exactly one driver, the port lift in the saved solver row.
 */
import * as T from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import pad from "../../../data/anatomy/human/flexion_pad.json" with { type: "json" };

// Quasi-static normal balance on the rest. Project the weight of a
// 690 g wooden instrument held at 45° onto the key axis. Eight presses
// add to that load, the opposing left thumb takes some of it. The grip
// supplies the balancing couple. No strap or reaction at the mouth.
export function thumbRest(row: Float32Array, offset = 0) {
  let normal = 0.690 * 9.80665 * Math.SQRT1_2;
  for (let i = 0; i < 9; i++) normal += (i === 8 ? -1 : 1) * row[offset + 5*i + 2]!;
  const force = Math.max(0, normal);
  // Fully relaxed fs_biomech::flexion pad. Invert F = k d + c d³
  // with the triple-angle identity, including the unloaded limit.
  const k = pad[0]!, c = pad[2]!, r = Math.sqrt(k / (3*c));
  const depth = 2*r * Math.sinh(Math.asinh(3*force / (2*r*k)) / 3);
  return { force, depth };
}

type Profile = [number,number][];
type XYZ = [number,number,number];
type Batch = Map<T.Material,T.BufferGeometry[]>;
type Loft = [number,number,number,number,number];
const {PI, cos, sin, asin, hypot} = Math;
const tau=2*PI;
const lerp=T.MathUtils.lerp;
const vec=(p:XYZ)=>new T.Vector3(...p);

function radius(profile:Profile,x:number) {
  for(let j=1;j<profile.length;j++) {
    const [a,r]=profile[j-1]!, [b,s]=profile[j]!;
    if (x<=b && b>a) return lerp(r,s,Math.max(0,(x-a)/(b-a)));
  }
  return profile.at(-1)![1];
}

// Each seat has a radial drill axis. Two independent windows are needed at
// B-flat: neither moving one down the bore nor merging the holes is valid.
const sockets=[.24,-.26,.18,-.42,-.32,.02,.56,.04,-.61,.61,.02,.70,.04,-.26,.01,-.63,
  .06,.70,-.01,-.63,.18,-.52,-.52];
export function portLayout(holes:number[][],outside:Profile) {
  return holes.map((row,i)=>{
    const x=row[0]!*1000, r=row[1]!*500;
    const angle=sockets[i]!, body=radius(outside,x);
    const seat=body+(i<3 ? 1.33 : .54);
    return {x,r,angle,body,seat,chimney:row[2]!*1000};
  });
}
type Port=ReturnType<typeof portLayout>[number];

function surface(pos:number[],uv:number[],idx:number[],normals?:number[]) {
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(pos,3));
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.setIndex(idx);
  if(normals) g.setAttribute("normal",new T.Float32BufferAttribute(normals,3));
  else g.computeVertexNormals();
  return g;
}

/**
 * Unroll the turned shell and the tapered bore in x, azimuth. Bridge
 * rectangular windows in those charts to the exact cylinder intersections
 * and stitch the two rims. Thus a raised cup exposes a drilled channel,
 * including when inspected from the bell. There are no painted-on holes.
 */
export function drilled(ports:Port[],outside:Profile,bore:Profile) {
  const n=112, da=tau/n;
  const a=outside[0]![0], b=outside.at(-1)![0];
  const stock=outside.slice(1,-1);
  const xs=new Set([...stock,...bore].map(p=>p[0]).filter(x=>x>=a && x<=b));
  const cuts=ports.map(({x,angle,r})=>{
    const w=r+1.3;
    xs.add(x-w).add(x+w);
    for(let i=-5;i<=5;i++)xs.add(x+w*i/6);
    const center=Math.round((angle+PI)/da);
    const k=Math.ceil(asin(r/radius(bore,x-r))/da)+2;
    return {x,r,angle,left:x-w,right:x+w,lo:center-k,hi:center+k};
  });
  const stations=Array.from(xs).sort((u,v)=>u-v);
  const inner:number[][]=[], outer:number[][]=[];
  function tube(profile:Profile,inside:boolean,edges:number[][]) {
    const pos:number[]=[],normals:number[]=[],uv:number[]=[],idx:number[]=[];
    function vertex(x:number,t:number) {
      const r=radius(profile,x), d=(radius(profile,x+.02)-radius(profile,x-.02))/.04;
      const scale=(inside ? -1 : 1)/hypot(1,d);
      normals.push(-d*scale,cos(t)*scale,sin(t)*scale);
      uv.push(t/tau+.5,x/172);
      pos.push(x,r*cos(t),r*sin(t));
      return pos.length/3-1;
    }
    for (const x of stations) for (let j=0;j<=n;j++) vertex(x,j*da-PI);
    for(let i=0;i<stations.length-1;i++){
      const x=(stations[i]!+stations[i+1]!)/2;
      const omit=cuts.filter(c=>x>c.left && x<c.right);
      for(let j=0;j<n;j++){
        if(omit.some(c=>j>=c.lo && j<c.hi)) continue;
        const v=i*(n+1)+j;
        idx.push(v,v+1,v+n+1,v+1,v+n+2,v+n+1);
      }
    }
    for(const {x,r,angle,left,right,lo,hi} of cuts) {
      const i0=stations.indexOf(left), i1=stations.indexOf(right);
      const rectangle:number[]=[],rim:number[]=[],path:number[]=[];
      function corner(i:number,j:number) {
        rectangle.push(i*(n+1)+j);
        const phi=Math.atan2((j*da-PI-angle)*radius(bore,x),stations[i]!-x);
        const s=x+r*cos(phi);
        const t=angle+asin(r*sin(phi)/radius(profile,s));
        const id=vertex(s,t);
        rim.push(id);
        path.push(pos[3*id]!,pos[3*id+1]!,pos[3*id+2]!);
      }
      for(let i=i0;i<i1;i++)corner(i,lo);
      for(let j=lo;j<hi;j++)corner(i1,j);
      for(let i=i1;i>i0;i--)corner(i,hi);
      for(let j=hi;j>lo;j--)corner(i0,j);
      edges.push(path);
      for(let i=0;i<rim.length;i++) {
        const k=(i+1)%rim.length;
        idx.push(rectangle[i]!,rim[i]!,rectangle[k]!, rim[i]!,rim[k]!,rectangle[k]!);
      }
    }
    if(inside) idx.reverse();
    return surface(pos,uv,idx,normals);
  }
  const shell=tube(stock,false,outer), lumen=tube(bore,true,inner);
  const wall:number[]=[],uv:number[]=[],idx:number[]=[];
  outer.forEach((rim,j)=>{
    const base=wall.length/3, count=rim.length/3;
    for (let i=0;i<count;i++) {
      for (const path of [rim,inner[j]!]) {
        wall.push(path[i*3]!,path[i*3+1]!,path[i*3+2]!);
        uv.push(i/count,path===rim ? 0 : 1);
      }
      const u=base+2*i,v=base+2*((i+1)%count);
      idx.push(u,u+1,v,v,u+1,v+1);
    }
  });
  return {shell,lumen,walls:surface(wall,uv,idx)};
}

function add(batch:Batch,m:T.Material,g:T.BufferGeometry) {
  if(!batch.has(m))batch.set(m,[]);
  batch.get(m)!.push(g);
}
function join(parent:T.Group,batch:Batch) {
  for(const [m,parts] of batch) {
    const piece=new T.Mesh(mergeGeometries(parts),m);
    piece.castShadow=piece.receiveShadow=true;
    parent.add(piece);
    parts.forEach(g=>g.dispose());
  }
}

// Profiles are axial position then radius. Lathe about +Y, then the
// occasional turn to a horizontal pivot shaft is explicit at the call site.
function turn(profile:Profile,segments=36) {
  return new T.LatheGeometry(profile.map(([h,r])=>new T.Vector2(r,h)),segments);
}
function spindle(x:number,y:number,z:number,length:number,r:number) {
  return turn([[0,0],[0,r*.85],[.12,r],[length-.12,r],[length,r*.85],[length,0]],20)
    .rotateZ(-PI/2).translate(x,y,z);
}
function sphere(x:number,y:number,z:number,rx:number,ry=rx,rz=rx) {
  return new T.SphereGeometry(1,24,16).scale(rx,ry,rz).translate(x,y,z);
}

// A chased arm has a narrow waist and a broad fillet where it meets
// its pivot and cup. Loft elliptical sections normal to a bent centreline.
function chase(...nodes:Loft[]) {
  const pos:number[]=[],uv:number[]=[],idx:number[]=[];
  const rail=new T.CatmullRomCurve3(nodes.map(([x,y,z])=>new T.Vector3(x,y,z)));
  const length=(nodes.length-1)*7, ring=18;
  const normal=new T.Vector3(0,1,0), lateral=new T.Vector3();
  for(let i=0;i<=length;i++){
    const t=i/length, p=rail.getPoint(t), d=rail.getTangent(t);
    if(!i && Math.abs(d.y)>.98)normal.set(0,0,1);
    lateral.crossVectors(d,normal).normalize();
    normal.crossVectors(lateral,d).normalize();
    const k=Math.min(nodes.length-2,Math.floor(i/7)), f=i/7-k;
    const width=(lane:3|4)=>{
      const a=nodes[Math.max(0,k-1)]![lane], b=nodes[k]![lane], c=nodes[k+1]![lane];
      const d=nodes[Math.min(nodes.length-1,k+2)]![lane];
      return lerp(b,c,f*f*(3-2*f))+.5*f*(1-f)*((1-f)*(c-a)-f*(d-b));
    };
    const w=width(3), h=width(4);
    for(let j=0;j<ring;j++) {
      const a=tau*j/ring;
      const q=p.clone().addScaledVector(normal,h*cos(a)).addScaledVector(lateral,w*sin(a));
      pos.push(q.x,q.y,q.z);
      uv.push(j/ring,t);
      if(i===length)continue;
      const u=i*ring+j,v=i*ring+(j+1)%ring;
      idx.push(u,v,u+ring,v,v+ring,u+ring);
    }
  }
  // Round both ends of the casting where a broad shoulder meets the
  // narrower hinge tube. The far lip is visible at grazing incidence.
  for(const end of [0,1]){
    const center=rail.getPoint(end), outward=rail.getTangent(end).multiplyScalar(end ? 1 : -1);
    const lip=end*length*ring, node=end ? nodes[nodes.length-1]! : nodes[0]!;
    const depth=.86*Math.min(node[3],node[4]);
    let previous=lip;
    for(const phi of [.57,1.12,PI/2]){
      const first=pos.length/3;
      for(let j=0;j<ring;j++){
        const p=new T.Vector3().fromArray(pos,(lip+j)*3).lerp(center,1-cos(phi))
          .addScaledVector(outward,depth*sin(phi));
        pos.push(p.x,p.y,p.z);
        uv.push(j/ring,end);
        const k=(j+1)%ring;
        const a=end ? previous : first, b=end ? first : previous;
        idx.push(a+j,a+k,b+j,a+k,b+k,b+j);
      }
      previous=first;
    }
  }
  return surface(pos,uv,idx);
}

function screw(parts:Batch,m:T.Material,groove:T.Material,x:number,y:number,z:number,r:number) {
  const cap=turn([[0,0],[0,r],[.47,r],[.66,.82*r],[.73,.38*r],[.73,0]],24);
  add(parts,m,cap.translate(x,y,z));
  add(parts,groove,new T.BoxGeometry(1.66*r,.095,.27).rotateY(.3*x).translate(x,y+.708,z));
}

// At either tenon, couplers carry the motion to a separate axle. This
// is a visual linkage only. The air model owns the state of every seat.
const axles=[
  {start:67, end:137, h:10, z:11.6, left:[85,113], right:[89,116]},
  {start:144,end:282, h:11.4,z:11.8,left:[163,192,223,259],right:[176,196,220,257]},
  {start:295,end:443, h:11.8,z:12.6,left:[312,343,377,413],right:[330,373,414]},
  {start:450,end:547, h:10.8,z:14.4,left:[478,523],right:[483,514]},
  {start:559,end:606, h:11.3,z:16.5,left:[],right:[]},
];
const bearing=[-1,1,-1,1,1,-1,-1,-1,1,-1,-1,-1,-1,1,-1,1,-1,-1,-1,1,-1,1,1];
const rings=[5,7,10,12,14,16,18];

export function keywork(parent:T.Group,ports:Port[],silver:T.Material,bronze:T.Material) {
  const fixed:Batch=new Map();
  const black=new T.MeshStandardMaterial({color:0x120e0b,roughness:.58});
  const steel=new T.MeshStandardMaterial({color:0x554d45,roughness:.29,metalness:.87});
  const leather=new T.MeshStandardMaterial({color:0xd1ad78,roughness:.84});
  const velvet=new T.MeshStandardMaterial({color:0x631a15,roughness:.89});

  // Pillars with turned feet, spring holes, regulation nuts and screws.
  for(const {start,end,h,z,left,right} of axles)for(const side of [-1,1]){
    if(start===559 && side<0)continue;
    const w=side*z, points=[start,...(side<0 ? left : right),end];
    add(fixed,steel,spindle(start-2.63,h,w,end-start+5.26,.95));
    for(let j=0;j<points.length;j++) {
      const x=points[j]!, length=(points[j+1]??end)-x;
      const stem=turn([[-6,1.76],[-5.5,2.23],[-4.35,2.6],[-3.84,2.6],[-3.55,1.83],
        [-3.22,1.57],[-2.72,1.48],[-2.17,1.57],[-1.55,1.9]],24);
      add(fixed,bronze,stem.rotateX(Math.atan2(w,h)).translate(x,h,w));
      add(fixed,bronze,sphere(x,h,w,2.32,2.41,2.41));
      if(j===0 || j===points.length-1) {
        add(fixed,silver,spindle(x+(j===0 ? -2.74 : 1.96),h,w,.78,1.32));
      } else {
        screw(fixed,bronze,black,x,h+2.06,w,1.06);
      }
      if(length<5)continue;
      const barrel=turn([[2.1,1],[2.1,1.56],[2.27,1.58],[2.38,1.72],[2.72,1.72],[2.86,1.58],
        [length-2.86,1.58],[length-2.72,1.72],[length-2.38,1.72],[length-2.27,1.58],[length-2.1,1.56],
        [length-2.1,1]],24);
      add(fixed,silver,barrel.rotateZ(-PI/2).translate(x,h,w));
      if(length<16)continue;
      const a=x+.74*length;
      const spring=new T.CatmullRomCurve3([vec([x,h-.46,w+side*2.1]),
        vec([a-5,h-.92,w+side*2.36]),vec([a,h-2.34,w+side*1.64])]);
      add(fixed,steel,new T.TubeGeometry(spring,10,.23,8));
      add(fixed,silver,sphere(a,h-1.58,w+side*1.16,.73,1.15,1));
      add(fixed,steel,spindle(x+.55*length,h,w,.29,1.62));
    }
  }

  // Secondary stacks carry the trill keys and the pinky keys past
  // neighbouring cups. A brass rocker stop sits on each long bridge.
  for(const [start,end,z,h] of [[118,176,16,8.4],[168,273,-16.3,9.3],
    [232,282,16.5,9.8],[296,421,17.5,10.3],[316,435,-17.1,10.1],
    [409,541,10.6,15.3],[530,576,18.1,7.7]] as const) {
    add(fixed,silver,spindle(start,h,z,end-start,1.48));
    const s=Math.sign(z);
    for(const x of [start,end]) {
      add(fixed,bronze,sphere(x,h,z,2.1));
      add(fixed,silver,chase([x,h,z,1.6,1.6],[x,h-1,z-2*s,1.32,1.15],[x,h*.68,z*.48,1.75,1.35]));
    }
    const a=start+7,b=end-6;
    add(fixed,silver,chase([a,h,z,2.06,1.1],[a+4,h+3,z-1.8*s,1.52,.97],
      [a+(b-a)*.51,h+3.4,z-1.71*s,1.16,.85],[b-4,h+2.72,z-1.8*s,1.4,.95],[b,h,z,2.12,1.23]));
    add(fixed,bronze,sphere(a+6,h+3,z-s*1.75,2.29,1.29,2.18));
    screw(fixed,silver,black,a+6,h+3.98,z-s*1.75,1.4);
  }

  // Under the joint the thumb rest holds a curved ebony cushion.
  add(fixed,silver,chase([354,-11,0,4,1.81],[354,-17,0,3,1.6],
    [357,-19.3,0,4,1.5],[361,-19,0,8,1.15],[365,-18,0,7.3,1]));
  add(fixed,black,sphere(362,-19.83,0,5,1.2,8.2));

  // Each tuple denotes the end of a spatula carried by that key's
  // rotating sleeve. Some of the low keys travel on long coupler rods.
  const touches=new Map<number,XYZ>([
    [0,[158,9,-20]],[1,[165,-9,15]],[2,[171,-17,-1]],[3,[195,14,21]],
    [6,[223,13,-21]],[9,[247,14,-23]],[11,[256,17,-19]],[13,[326,16,21]],
    [15,[300,16,21]],[17,[421,15,-21]],[19,[417,14,25]],[20,[399,18,21]],
    [21,[273,18,-21]],[22,[317,19,28]],
  ]);
  const keys=ports.map(({x,r,angle,seat,body,chimney},i)=>{
    const axle=axles.find(a=>a.start<=x && x<=a.end)!;
    const side=bearing[i]!, y=axle.h, z=side*axle.z;
    const pivot=new T.Group();
    pivot.position.set(x,y,z);
    parent.add(pivot);
    const moving:Batch=new Map();
    const s=sin(angle),c=cos(angle);
    const cy=seat*c-y,cz=seat*s-z;
    const radial=cy*c+cz*s, tangent=cz*c-cy*s;
    const octave=i<3, finger=rings.includes(i);
    const size=octave ? 3.83 : finger ? Math.max(5.67,r+1.6) : Math.max(3.39,r+1.27);
    const travel=octave ? 1.47 : Math.min(3.9,.7*r+.65);
    function seatPiece(m:T.Material,g:T.BufferGeometry) {
      add(fixed,m,g.translate(0,seat,0).rotateX(angle).translate(x,0,0));
    }
    function carried(m:T.Material,g:T.BufferGeometry) {
      add(moving,m,g.translate(0,seat,0).rotateX(angle).translate(0,-y,-z));
    }
    // The three tiny register ports each have a brass well and a drilled
    // liner. Their acoustic constriction is much shorter than the body wall.
    if(octave) {
      seatPiece(bronze,turn([[-3,r],[-3,3.2],[-1.43,4.19],[-.96,4.22],[-.77,3.99],
        [-.77,2.82],[-1.07,2.62],[-1.07,r],[-3,r]],48));
      seatPiece(steel,turn([[-1.12,r],[-1.12,2.77],[-.74,2.74],[-.67,2.55],[-.67,1.39],[-.68,r]]));
      seatPiece(bronze,turn([[-chimney,r],[-chimney,1.78],[-.23,1.7],[-.04,1.56],[0,r],[-chimney,r]],40));
      for(const sign of [-1,1])seatPiece(black,sphere(sign*2.23,-.68,0,.235,.09,.235));
    } else {
      seatPiece(black,turn([[-2.6,r],[-2.6,r+1.23],[-.67,r+.92],[-.27,r+.85],[-.07,r+.71],
        [0,r+.36],[-.06,r],[-2.6,r]],48));
      seatPiece(steel,turn([[-.49,r+.83],[-.24,r+.88],[-.17,r+.81]]));
    }
    // The pad touches the rolled seat along a ring at zero lift.
    carried(octave ? velvet : leather,turn([[0,0],[0,size-.81],[.17,size-.45],[.98,size-.39],[.99,0]]));
    // Roll the edge, recess the shoulder and crown the back in the same
    // turning. A second disk on top would fight the cup when viewed edge-on.
    carried(silver,turn([[.66,0],[.66,size-.42],[.78,size-.04],[1,size],[1.61,size],
      [1.8,size-.12],[1.94,size-.39],[1.99,size-.6],[1.93,size-.76],
      [2.02,size-.94],[2.23,size*.46],[2.31,size*.21],[2.32,0]],64));
    if(finger) {
      const well=i===5 ? 1.6 : i===18 ? 2.6 : i===14 ? .87 : 1.21;
      carried(silver,turn([[1.99,well],[1.99,size-.76],[2.32,size-.23],[2.65,size-.36],
        [2.95,size-.76],[3.08,size-1.28],[3.09,size-2.25],[2.81,well+.41],[2.74,well],[2,well]],64));
      carried(black,turn([[2.28,0],[2.28,well+.15],[2.56,well],[2.54,0]]));
      carried(silver,new T.TorusGeometry(well+.24,.157,8,36).rotateX(PI/2).translate(0,2.75,0));
    }
    // A shaped, rising silver key arm ends in a wide silver heel on the
    // cup. It turns on the same shaft as the button, pad and touch.
    const dy=cy+1.62*c, dz=cz+1.62*s;
    const center=Math.sign(dz);
    const offset=octave ? 4.15 : (i%3-1)*2.12;
    const lift=Math.max(3.6,body-y+3.06);
    add(moving,silver,spindle(offset-2.21,0,0,4.42,1.8));
    const reach=1-Math.min(.77,(size-.72)/hypot(dy,dz));
    add(moving,silver,chase([offset,0,0,2.27,1.25],[offset*.88,lift*.84,dz*.25,1.58,1.05],
      [offset*.37,lift,dz*.46,1.18,.86],[0,dy*reach+.87,dz*reach,1.72,.84],
      [0,dy*.87,dz*.87,1.31,.62]));
    if(!finger) add(moving,silver,chase([0,dy*.78,dz*.76,1.37,.73],
      [0,dy+.59*c,dz+.59*s,1.08,.52],[0,dy+.68*c,dz+center*.54,.27,.12]));
    const touch=touches.get(i);
    const button = new T.Object3D();
    let relay:((lift:number)=>void)|undefined;
    if(touch) {
      const [tx,ty,tz]=touch;
      const u=tx-x,v=ty-y,w=tz-z,lead=Math.sign(u), hand=Math.sign(tz);
      // Follow the face of the spatula through the actual sleeve arc.
      // The thumb meets the underside, the little fingers the top face.
      button.position.set(u-lead,v+(ty<0 ? -1.25 : 1.25),w);
      // On the three solved indirect keys the finger and pad have
      // equal throws, but different moment arms. A shared rotation
      // would more than double the little fingers' displacement.
      const coupled=i===2||i===20||i===21;
      const carrier=coupled?new T.Group():pivot;
      const lever:Batch=coupled?new Map():moving;
      carrier.add(button);
      if(coupled){
        carrier.position.copy(pivot.position);
        parent.add(carrier);
        const h=button.position.y, length=hypot(h,w), start=asin(h/length);
        relay=fraction=>{
          carrier.rotation.x=-Math.sign(w)*(asin((h+travel*fraction)/length)-start);
        };
      }
      const start=Math.abs(u)>24 ? u-lead*15 : lead*3;
      if(Math.abs(start)>4) {
        const rise=i===22 ? 4 : -1.86;
        const out=i===22 ? -4.1 : side*(i===21 ? 5.73 : 3.63);
        add(lever,silver,chase([offset,0,0,1.53,1.21],[lead*6,rise,out,1.13,.96],
          [start*.44,rise,out,1.08,.92],[start,rise,out,1.16,.98],[start+lead,0,0,1.37,1.04]));
      }
      const high=ty<0 ? -3 : v+1;
      add(lever,silver,chase([start,0,0,1.52,1.14],[start+lead*4,high*.67,w*.5,1.67,.93],
        [u-6*lead,v-.62,w-2.1*hand,1.65,.92],[u-lead,v,w,3.74,1.25],
        [u+3*lead,v+.47,w+hand,3.94,1.08],[u+6*lead,v+1.32,w+1.52*hand,2.78,.82],
        [u+7*lead,v+1.65,w+1.75*hand,.13,.14]));
      if(coupled) join(carrier,lever);
    }
    join(pivot,moving);
    const pin=new T.Object3D();
    pin.position.set(0,cy+c*(finger ? 3.1 : 2.4),cz+s*(finger ? 3.1 : 2.4));
    pivot.add(pin);
    const arm=hypot(radial,tangent), rest=asin(radial/arm);
    return {x,seat,angle,body,pin,button:touch ? button : pin,lift:(fraction:number)=>{
      pivot.rotation.x=-Math.sign(tangent)*(asin((radial+travel*fraction)/arm)-rest);
      relay?.(fraction);
    }};
  });
  join(parent,fixed);
  return keys;
}
