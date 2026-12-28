// Articulated player. The same bone chain carries the outer skin, the
// soft pads and each of the cutaway layers. No note clock lives here.
import * as T from "three";
import { Vector3 as V } from "three";
import type { DigitChain, Hand, Posture } from "./celloAnatomy";
import { makeHandView } from "./anatomy/hand.js";
import human from "../../../data/anatomy/human/hand.json" with {type:"json"};

export type Layer="skin"|"tendons"|"bones";
type Ring=[centre:V,width:number,depth?:number,shade?:number,opacity?:number];
const axis=(a:V,b:V)=>b.clone().sub(a).normalize();
const between=(a:V,b:V,t:number)=>a.clone().lerp(b,t);
const offset=(a:V,d:V,t:number)=>a.clone().addScaledVector(d,t);
const cross=(a:V,b:V)=>new V().crossVectors(a,b).normalize();
const pi=Math.PI;
// Share the angular samples of each cross section. A thumb's seam
// rotates with the posture, so cache only the zero-phase sections.
const circles=new Map<number,Float64Array>();
function circle(sides:number,phase:number){
  const known=phase===0&&circles.get(sides);
  if(known)return known;
  const pairs=new Float64Array(2*sides);
  for(let j=0;j<sides;j++){
    const t=phase+2*pi*j/sides;
    pairs[2*j]=Math.cos(t);pairs[2*j+1]=Math.sin(t);
  }
  if(phase===0)circles.set(sides,pairs);
  return pairs;
}
const colors=new Map<number,T.Color>();
function pigment(hex:number){
  let c=colors.get(hex);
  if(!c)colors.set(hex,c=new T.Color(hex));
  return c;
}

// One dynamic mesh per material. Keep the GPU buffers across seeks.
// Centred differences follow the deformed surface, including changes
// in radius and the flattened patch at a loaded fingertip.
export class Surface {
  private readonly capacity:number;
  private readonly xyz:Float32Array;
  private readonly rgb:Float32Array;
  private readonly channels:number;
  private readonly normals:Float32Array;
  private readonly indices:Uint32Array; // three.js swaps a 16-bit list for its own copy on WebGPU
  private readonly geo=new T.BufferGeometry();
  private readonly mesh:T.Mesh;
  private vertices=0;
  private count=0;
  private readonly point=new V();
  private readonly n=new V();
  private readonly u=new V();
  private readonly v=new V();
  constructor(parent:T.Group,roughness:number,fade=false,castShadow=true,color=0xffffff,capacity=40000){
    this.capacity=capacity;
    this.xyz=new Float32Array(3*capacity);
    this.normals=new Float32Array(3*capacity);
    this.indices=new Uint32Array(6*capacity);
    this.channels=fade ? 4 : 3;
    this.rgb=new Float32Array(this.channels*this.capacity);
    this.geo.setAttribute("color",new T.BufferAttribute(this.rgb,this.channels).setUsage(T.DynamicDrawUsage));
    for(const [key,data] of [["position",this.xyz],["normal",this.normals]] as const)
      this.geo.setAttribute(key,new T.BufferAttribute(data,3).setUsage(T.DynamicDrawUsage));
    this.geo.setIndex(new T.BufferAttribute(this.indices,1).setUsage(T.DynamicDrawUsage));
    this.geo.setDrawRange(0,0);
    const mesh=new T.Mesh(this.geo,new T.MeshStandardMaterial({
      color,roughness,vertexColors:true,side:T.DoubleSide,transparent:fade,alphaTest:fade ? .01 : 0
    }));
    this.mesh=mesh;
    mesh.visible=false; // No triangles until the first finished pose.
    mesh.frustumCulled=false;
    mesh.castShadow=castShadow;
    mesh.receiveShadow=true;
    parent.add(mesh);
  }
  begin(){this.vertices=this.count=0;}
  mark(){return {v:this.vertices,k:this.count};}
  vertex(p:V,shade:number,flush=0,color=SKIN) {
    if(this.vertices>=this.capacity)throw new RangeError("Palm surface budget");
    const index=this.vertices++, i=3*index;
    p.toArray(this.xyz,i);
    const c=pigment(color);
    this.rgb[i]=c.r*shade*(1+.12*flush);
    this.rgb[i+1]=c.g*shade*(1-.24*flush);
    this.rgb[i+2]=c.b*shade*(1-.05*flush);
    return index;
  }
  at(index:number){return new V().fromArray(this.xyz,3*index);}
  // Join two oriented loops. Omit the panels that open onto the thumb.
  join(a:number[],b:number[],reverse=false,hole?:number) {
    const m=a.length;
    if(this.count+6*m>this.indices.length)throw new RangeError("Hand index budget");
    for(let j=0;j<m;j++){
      if(hole!==undefined && (j-hole+m)%m<6)continue;
      const u=reverse ? (j+1)%m : j, v=reverse ? j : (j+1)%m;
      const k=this.count;
      this.indices[k]=a[u]!;this.indices[k+1]=a[v]!;this.indices[k+2]=b[u]!;
      this.indices[k+3]=b[u]!;this.indices[k+4]=a[v]!;this.indices[k+5]=b[v]!;
      this.count+=6;
    }
  }
  // Relax the knuckle and web vertices within the control cage only.
  // The finger joints, nails and contact surfaces stay exactly in place.
  smooth(start:{v:number;k:number},end:number){
    const {xyz:p,normals:n,indices:f}=this;
    const first=start.v*3,last=end*3;
    const add=(a:number,b:number,c:number)=>{
      for(let j=0;j<3;j++)n[a+j]=n[a+j]!+p[b+j]!+p[c+j]!-2*p[a+j]!;
    };
    for(let step=0;step<2;step++){
      n.fill(0,first,last);
      for(let k=start.k;k<this.count;k+=3){
        const a=f[k]!*3,b=f[k+1]!*3,c=f[k+2]!*3;
        if(a<last)add(a,b,c);
        if(b<last)add(b,c,a);
        if(c<last)add(c,a,b);
      }
      for(let j=first;j<last;j++)p[j]=p[j]!+.025*n[j]!;
    }
    n.fill(0,first,3*this.vertices);
    const {u,v,point}=this;
    for(let k=start.k;k<this.count;k+=3){
      const a=f[k]!*3,b=f[k+1]!*3,c=f[k+2]!*3;
      point.fromArray(p,a);
      u.fromArray(p,b).sub(point).cross(v.fromArray(p,c).sub(point));
      for(let i=0;i<3;i++){
        const j=f[k+i]!*3;
        n[j]=n[j]!+u.x;n[j+1]=n[j+1]!+u.y;n[j+2]=n[j+2]!+u.z;
      }
    }
    for(let j=first;j<3*this.vertices;j+=3)u.fromArray(n,j).normalize().toArray(n,j);
  }
  finish(){
    // A separate skin surface can occupy both hands. Avoid submitting
    // empty draws for cutaway layers, including in the shadow pass.
    this.mesh.visible=this.count>0;
    this.geo.setDrawRange(0,this.count);
    if(!this.count)return;
    for(const key of ["position","normal","color"]){
      const attr=this.geo.getAttribute(key) as T.BufferAttribute;
      attr.clearUpdateRanges();
      if(this.vertices)attr.addUpdateRange(0,attr.itemSize*this.vertices);
      attr.needsUpdate=true;
    }
    const index=this.geo.index!;
    index.clearUpdateRanges();
    if(this.count)index.addUpdateRange(0,this.count);
    index.needsUpdate=true;
  }

  tube(rings:Ring[],side:V,color:number,sides=16,press?:DigitChain,phase=0){
    const start=this.vertices,c=pigment(color);
    if(start+rings.length*sides>this.capacity ||
       this.count+6*(rings.length-1)*sides>this.indices.length)throw new RangeError("Hand surface budget");
    const {point,n,u,v}=this,section=circle(sides,phase);
    const skin=press&&color===SKIN;
    const contact=press&&!press.cane?press.contact.dot(press.normal):0;
    for(let i=0;i<rings.length;i++){
      const [p,w,h=w,shade=1,opacity=1]=rings[i]!;
      n.subVectors(rings[Math.min(i+1,rings.length-1)]![0],rings[Math.max(0,i-1)]![0]).normalize();
      u.copy(side).addScaledVector(n,-side.dot(n)).normalize();
      v.crossVectors(n,u);
      const edge=skin?Math.max(0,1-Math.abs(i-5)/3)+Math.max(0,1-Math.abs(i-13)/3):0;
      for(let j=0;j<sides;j++){
        const co=section[2*j]!,si=section[2*j+1]!;
        point.copy(p).addScaledVector(u,w*co).addScaledVector(v,h*si);
        let light=shade;
        let flush=0;
        if(skin){
          const inner=Math.max(0,-si),outer=Math.max(0,si);
          // The pad is fuller on the palm side. Dorsally the two
          // heads flank the extensor hood and redden over the joint.
          point.addScaledVector(v,h*(.045*edge*outer-.076*(1-edge)*inner*inner))
            .addScaledVector(u,w*.037*edge*co);
          flush=.70*edge+.12*si+.28*inner;
          light*=(1+.07*si-.054*Math.abs(co))*(1-.12*edge*inner);
        }
        if(press?.cane){
          // The bearing is on the middle phalanx. Preserve the curl
          // around the cane, relieving only skin inside the cylinder.
          const {centre,axis,radius}=press.cane;
          const x=point.x-centre.x,z=point.z-centre.z;
          const y=point.y-centre.y;
          const projection=x*axis.z-z*axis.x;
          const distance=Math.hypot(y,projection);
          const move=radius-distance;
          if(move>0 && distance>1e-7){
            point.x+=axis.z*projection*move/distance;
            point.y+=y*move/distance;
            point.z-=axis.x*projection*move/distance;
            light*=1+.12*Math.min(1,press.probe.force/6);
          }
        }else if(press && (color===FAT || i>=rings.length-8)){
          // A very shallow groove across the compressed pulp, bulging
          // sideways as the skin tightens over the underlying fat.
          const z=point.dot(press.normal)-contact;
          const patch=Math.max(0,Math.min(1,(z+.005)/.005));
          point.addScaledVector(u,.28*press.probe.depth*patch*co);
          if(z>-.001)point.addScaledVector(press.normal,
            -Math.max(0,z)-.00015*patch*patch*co*co);
          light*=1+.18*patch*Math.min(1,press.probe.force/5);
        }
        const jColor=this.channels*this.vertices, k=3*this.vertices++;
        this.xyz[k]=point.x;this.xyz[k+1]=point.y;this.xyz[k+2]=point.z;
        this.rgb[jColor]=c.r*light*(1+.12*flush);
        this.rgb[jColor+1]=c.g*light*(1-.24*flush);
        this.rgb[jColor+2]=c.b*light*(1-.05*flush);
        if(this.channels===4)this.rgb[jColor+3]=opacity;
      }
    }
    for(let i=0;i<rings.length;i++){
      const row=start+i*sides;
      for(let j=0;j<sides;j++){
        const a=row+j,b=row+(j+1)%sides,prev=row+(j+sides-1)%sides;
        if(i<rings.length-1){
          const k=this.count;
          this.indices[k]=a;this.indices[k+1]=b;this.indices[k+2]=a+sides;
          this.indices[k+3]=b;this.indices[k+4]=b+sides;this.indices[k+5]=a+sides;
          this.count+=6;
        }
        const r=i ? a-sides : a, s=i===rings.length-1 ? a : a+sides;
        u.fromArray(this.xyz,b*3).sub(point.fromArray(this.xyz,prev*3));
        v.fromArray(this.xyz,s*3).sub(point.fromArray(this.xyz,r*3));
        n.crossVectors(u,v).normalize().toArray(this.normals,3*a);
      }
    }
    return start;
  }
  // The nail bed follows the dorsal surface of the distal phalanx.
  // Sample the actual pad so a change of angle or load cannot detach
  // the corners. Roll the rim back under the paronychial folds.
  nail(skin:Surface,first:number,phase:number,cut=0) {
    const sides=16, start=this.vertices;
    // Ring, angular half-width, plate height, colour at the free edge.
    const rows=[
      [16.1,.21,-.00016,.70],[16.42,.52,.00019,.82],
      [16.94,.64,.00029,.94],[17.55,.69,.00033,1.02],
      [18.35,.72,.00037,1.],[19.08,.76,.00038,1.02],
      [19.67,.72,.00032,1.08],[19.91,.62,.00025,1.30],
      [20.05,.50,-.00013,1.23]
    ] as const;
    if(start+rows.length*sides>this.capacity ||
       this.count+6*(rows.length-1)*(sides-1)>this.indices.length)
      throw new RangeError("Nail surface budget");
    const c=pigment(NAIL), {point,u,v,n}=this;
    for(let i=0;i<rows.length;i++){
      const [row,arc,h,glow]=rows[i]!;
      const low=Math.floor(row)-cut, t=row-cut-low;
      for(let j=0;j<sides;j++){
        const w=2*j/(sides-1)-1;
        const at=20*((.5*pi+w*arc-phase)/(2*pi)+2);
        const col=Math.floor(at), fraction=at-col;
        const index=first+low*20+col%20, next=first+low*20+(col+1)%20;
        const a=skin.at(index), b=skin.at(next);
        point.copy(a).lerp(b,fraction);
        u.subVectors(b,a);
        v.copy(skin.at(index+20)).lerp(skin.at(next+20),fraction).sub(point);
        n.crossVectors(u,v).normalize();
        point.addScaledVector(v,t).addScaledVector(n,h-.00048*w**8);
        const k=this.vertices++;
        point.toArray(this.xyz,3*k);
        n.toArray(this.normals,3*k);
        const light=glow*(1-.09*w*w);
        this.rgb[3*k]=c.r*light;
        this.rgb[3*k+1]=c.g*light*(i>=7 ? 1.28 : 1);
        this.rgb[3*k+2]=c.b*light*(i>=7 ? 1.23 : 1);
        if(i && j){
          const p=k-1-sides;
          this.indices[this.count++]=p;this.indices[this.count++]=p+1;
          this.indices[this.count++]=k-1;this.indices[this.count++]=k-1;
          this.indices[this.count++]=p+1;this.indices[this.count++]=k;
        }
      }
    }
  }
  oval(a:V,b:V,side:V,w:number,h:number,color:number,n=14) {
    const rings:Ring[]=[];
    for(let i=0;i<=10;i++){
      const t=pi*i/10, r=Math.max(.002,Math.sin(t));
      rings.push([between(a,b,(1-Math.cos(t))/2),w*r,h*r]);
    }
    this.tube(rings,side,color,n);
  }
}

const SKIN=0xbd7659,NAIL=0xe4a299,BONE=0xefdcb6,CARTILAGE=0xb6cdc7;
const FAT=0xe9a343,LIGAMENT=0xe4af76;
const DRESS=0x1e2b3c,CUFF=0xe1dacc;
const TENDONS=[0xd85036,0xe69446,0x56c5bd,0xd895ab];

function bend(a:V,b:V,c:V,r:number,run:number):Ring[]{
  const u=offset(b,axis(b,a),run),v=offset(b,axis(b,c),run);
  return [0,.24,.4,.5,.6,.76,1].map(t=>{
    const p=between(between(u,b,t),between(b,v,t),t);
    const cap=Math.sin(pi*t);
    return [p,r*(.95+.09*cap),r*(.93+.07*cap), t===.5 ? .84 : .96];
  });
}

function finger(s:Surface,nails:Surface,c:DigitChain,thumb:boolean,phase:number,opposed:boolean,distal=false) {
  const {origin:a,pip:b,dip:d,tip:e,radius:r}=c;
  const side=cross(c.across,c.normal);
  const mid=Math.min(b.distanceTo(d)*.46,opposed ? .009 : .013);
  const rings:Ring[]=[
    [between(a,b,opposed ? .67 : thumb ? .55 : .34),r*(thumb ? 1.39 : 1.02),r*(thumb ? 1.2 : 1.06),.93],
    [between(a,b,opposed ? .75 : thumb ? .65 : .52),r*(thumb ? 1.18 : .95),r*(thumb ? 1.1 : .98)],
    ...bend(a,b,d,r,mid),
    [between(b,d,.5),r*.89,r*.88],
    ...bend(b,d,e,r*.86,.0065),
    [between(d,e,.45),.79*r,.80*r],[between(d,e,.56),.8*r,.77*r],
    [between(d,e,.69),.78*r,.72*r],[between(d,e,.79),.70*r,.63*r],
    [between(d,e,.88),.56*r,.52*r],[between(d,e,.96),.36*r,.31*r],
    [e,.00003,.00003]
  ];
  // The dissection leaves the last phalanx covered. Close the cut
  // under the nail fold. Keep the exact loaded tip and nail bed.
  const cut=distal?14:0;
  if(distal)rings[cut]=[between(d,e,.09),.28*r,.28*r,.72];
  const first=s.tube(distal?rings.slice(cut):rings,side,SKIN,20,c,phase);
  nails.nail(s,first,phase,cut);
  return first;
}

export function palm(hand:Hand){
  const {digits,wrist}=hand;
  const a=digits[0]!.origin,d=digits[3]!.origin;
  const across=axis(a,d);
  const centre=between(digits[1]!.origin,digits[2]!.origin,.5);
  const forward=axis(wrist,centre);
  const dorsal=cross(forward,across);
  if(dorsal.dot(digits[1]!.normal)>0)dorsal.negate();
  return {centre,across,forward,dorsal};
}

// A single skin runs from the forearm into the five fingers. Each
// adjacent pair shares four edges in the web. Twenty edges on the
// radial side of the palm turn down into the thumb metacarpal.
function handSkin(s:Surface,nails:Surface,hand:Hand) {
  const {digits,wrist,elbow}=hand;
  const {centre,across,forward,dorsal}=palm(hand);
  const start=s.mark();
  const left=cross(forward,across).dot(dorsal)>0;
  const ringSize=56;
  const rims:number[][]=[];
  const edges=[0,8,14,20,28];
  const digitLoops=digits.map(()=>new Array<number>(20));
  const dirs=digits.map(f=>axis(f.origin,f.pip));
  const sides=digits.map(f=>cross(f.across,f.normal));
  const tops=dirs.map((d,i)=>cross(d,sides[i]!));
  if(!left)for(const d of sides)d.negate();
  const loop=(i:number,a:number,index:number)=>{
    digitLoops[i]![(left ? a+20 : 30-a)%20]=index;
  };
  const cut=left ? -12 : -14;
  const addRim=(rim:number[],open=false)=>{
    if(rims.length)s.join(rims[rims.length-1]!,rim,left,open ? cut : undefined);
    rims.push(rim);
  };
  // Radii of the forearm and hand. Blend the wrist frame into the
  // metacarpal arch rather than attaching a separate palm at the cuff.
  const arm=axis(elbow,wrist);
  const arc=across.clone().addScaledVector(forward,-forward.dot(across)).normalize();
  const controls=[
    [-.86,.039,.036],[-.62,.040,.035],[-.51,.036,.031],[-.45,.034,.029],
    [-.36,.031,.026],[-.25,.027,.022],[-.14,.025,.019],[-.07,.025,.018],
    [0,.026,.018],[.12,.029,.018],[.28,.032,.0195],[.46,.036,.0195],
    [.62,.039,.017],[.74,.040,.016]
  ] as const;
  for(const [t,w,h] of controls){
    const a=t<0 ? between(wrist,elbow,-t) : between(wrist,centre,t);
    const tangent=between(arm,forward,T.MathUtils.smoothstep(t,-.17,.32)).normalize();
    const lateral=arc.clone().addScaledVector(tangent,-tangent.dot(arc)).normalize();
    const outer=cross(tangent,lateral);
    if(!left)outer.negate();
    const ring=[];
    for(let j=0;j<ringSize;j++){
      const theta=j*2*pi/ringSize,u=-Math.cos(theta),v=Math.sin(theta);
      const arch=Math.max(0,t)*(.004-.008*u*u);
      const roll=Math.max(0,-v)*Math.max(0,-u)*Math.max(0,Math.sin(4.0*t));
      // Model the low relief over the dorsal tendons from carpus
      // to knuckles. The channels deepen with extensor recruitment.
      let relief=0;
      if(v>0 && t>0){
        const swell=Math.sin(pi*t);
        for(const finger of digits.slice(0,4)){
          const x=finger.origin.clone().sub(centre).dot(arc)*(.42+.58*t);
          const d=(w*u-x)/.0035;
          relief+=swell*(.42+finger.probe.pulls[2]/(finger.probe.pulls[2]+1))*Math.exp(-d*d);
        }
      }
      const p=offset(a,lateral,w*u).addScaledVector(outer,h*v+arch-.006*roll+.0013*relief*v);
      const glow=1+.055*v-.04*u*u+.04*roll+.045*relief;
      ring.push(s.vertex(p,glow,.46*roll-.18*relief));
    }
    addRim(ring,t>0 && t<=.62);
  }

  // Each metacarpal has an individual dorsal rise over the head of
  // the bone. The volar pads run further into the webs as we curl.
  for(let k=0;k<4;k++){
    const ring=[];
    for(let j=0;j<ringSize;j++){
      const h=j<=28 ? j : 56-j;
      const i=h<=8 ? 0 : h<=14 ? 1 : h<=20 ? 2 : 3;
      const a=(i===0 ? 10 : 8)-(h-edges[i]!);
      const v=j<=28 ? 1 : -1;
      const split=i<3 && a===2;
      const at=(id:number,angle:number)=>{
        const f=digits[id]!;
        const u=Math.cos(angle*pi/10),b=v*Math.sin(angle*pi/10);
        const d=dirs[id]!;
        const r=f.radius;
        const length=f.origin.distanceTo(f.pip);
        const mid=between(forward,d,[.09,.28,.62,.90][k]!).normalize();
        const top=between(dorsal,tops[id]!,[.14,.23,.6,.9][k]!).normalize();
        const span=between(arc,sides[id]!,[.18,.38,.53,.78][k]!).normalize();
        const p=offset(f.origin,mid,[-.015,-.006,.001,.175*length][k]!);
        const w=k===3 ? 1.09 : 1.17;
        const tend=Math.min(1,f.probe.pulls[2]/5);
        const y=k===3 ? 1.07*b : (v>0 ? 1.3+.095*tend : 1.42)*v*Math.pow(Math.abs(b),.46);
        return p.addScaledVector(span,r*u*w).addScaledVector(top,r*y);
      };
      let p=at(i,a);
      if(split){
        p.lerp(at(i+1,8),.5);
        if(k===3)p.addScaledVector(dirs[i]!,.0016);
      }
      if(k<=1)p.lerp(s.at(rims[rims.length-1]![j]!).addScaledVector(forward,.009),k ? .17 : .48);
      const shade=(v>0 ? 1.04 : .96)*(split ? .88 : 1);
      const idx=s.vertex(p,shade,.21+.35*Math.sin(pi*k/3));
      if(k===3){
        loop(i,v*a,idx);
        if(split)loop(i+1,v*8,idx);
      }
      ring.push(idx);
    }
    addRim(ring);
  }
  for(let i=0;i<3;i++){
    const top=s.at(digitLoops[i]![left ? 2 : 8]!);
    const low=s.at(digitLoops[i]![left ? 18 : 12]!);
    for(let j=-1;j<=1;j++){
      const p=between(low,top,.5+.25*j).addScaledVector(dirs[i]!,.0018*(.5+j*j));
      const idx=s.vertex(p,.65+.055*j,.38);
      loop(i,j,idx);
      loop(i+1,10-j,idx);
    }
  }
  const rim=(r:number,j:number)=>rims[r]![(j+ringSize)%ringSize]!;
  const hole=[];
  for(let j=cut;j<cut+6;j++)hole.push(rim(8,j));
  for(let r=8;r<12;r++)hole.push(rim(r,cut+6));
  for(let j=cut+6;j>cut;j--)hole.push(rim(12,j));
  for(let r=12;r>8;r--)hole.push(rim(r,cut));
  if(left)hole.reverse();
  const thumb=digits[4]!;
  const bulb=between(thumb.origin,thumb.pip,left ? .29 : .43);
  const tangent=cross(thumb.across,thumb.normal);
  // Fit the rotation of the first thumb ring to the whole thenar
  // boundary. A single corner flips when the thumb crosses the palm.
  let cos=0,sin=0;
  for(let j=0;j<hole.length;j++){
    const q=s.at(hole[j]!).sub(bulb);
    const x=q.dot(tangent),y=q.dot(tops[4]!);
    cos+=x*Math.cos(j*pi/10)+y*Math.sin(j*pi/10);
    sin+=y*Math.cos(j*pi/10)-x*Math.sin(j*pi/10);
  }
  const angle=Math.atan2(sin,cos);
  // Rotate the sampling direction continuously. Changing which ring
  // vertex is sewn to the palm would make the web pop during a shift.
  const base=hole.map((index,j)=>{
    const t=j*pi/10+angle;
    const p=offset(bulb,tangent,Math.cos(t)*.016)
      .addScaledVector(tops[4]!,.015*Math.sin(t)).lerp(s.at(index),.31);
    const idx=s.vertex(p,.95,.26);
    digitLoops[4]![j]=idx;
    return idx;
  });
  s.join(hole,base);
  const end=s.mark();
  for(let i=0;i<5;i++){
    const first=finger(s,nails,digits[i]!,i===4,i===4 ? angle : 0,i===4 && !left);
    s.join(digitLoops[i]!,Array.from({length:20},(_,j)=>first+j));
  }
  s.smooth(start,end.v);
}

// A tapered shaft terminating at paired articular surfaces. The last
// phalanx ends inside the compressible pad.
function bone(s:Surface,a:V,b:V,side:V,r:number){
  const at=(t:number)=>between(a,b,t);
  s.tube([
    [at(.015),.01*r],[at(.04),1.12*r,r],[at(.092),1.25*r,1.04*r],
    [at(.2),r,.94*r],[at(.38),.77*r,.8*r],[at(.65),.72*r,.8*r],
    [at(.83),.92*r],[at(.91),1.20*r,1.05*r],[at(.965),1.05*r,r],[at(.99),.01*r]
  ],side,BONE,12);
}

function joint(s:Surface,a:V,b:V,c:V,side:V,r:number) {
  const u=axis(a,b),v=axis(b,c);
  s.oval(offset(b,side,-1.25*r),offset(b,side,1.25*r),u,.84*r,.89*r,CARTILAGE,10);
  for(const sign of [-1,1]){
    const centre=offset(b,side,r*sign);
    s.tube([[offset(centre,u,-1.65*r),r*.13],[centre,r*.21],[offset(centre,v,1.45*r),r*.13]],
      side,LIGAMENT,8);
  }
}

// An articulated player can supply its distal bone ends and hinge axes.
// The bearing normal alone does not define either for an opposed thumb.
export function anatomyLayer(s:Surface,hand:Hand,tendons:boolean,
                             links?:readonly {side:V;end:V}[],pads?:Surface,hinge?:V) {
  const {digits,wrist,elbow}=hand;
  const {across,dorsal,centre}=palm(hand);
  const wristAxis=axis(elbow,wrist);
  for(const sign of [-1,1]){
    const outer=offset(elbow,hinge??across,sign*.013);
    const radial=sign<0;
    const inner=offset(wrist,across,sign*(radial ? .010 : .014));
    const u=axis(outer,inner);
    // Flare the radius into the scaphoid and lunate. On the ulnar
    // side the articular disc spans the interval to the triquetrum.
    const width=radial ? .0125 : .007;
    const r=radial ? .0062 : .0058;
    // The radial head stays at the lateral epicondyle while its distal
    // end sweeps about the ulna. Bow the shafts apart during pronation.
    const bow=hinge?cross(wristAxis,hinge):undefined;
    const shaft=(t:number,w:number,h=w):Ring=>{
      const centre=between(outer,inner,t);
      if(bow)centre.addScaledVector(bow,sign*.009*Math.sin(pi*t));
      return [centre,w,h];
    };
    s.tube([shaft(.002,r*.12),shaft(.024,r*1.4),shaft(.095,r*1.12),
      shaft(.28,r),shaft(.55,r*.88),shaft(.79,r),shaft(.91,.78*width,r*1.15),
      shaft(.967,width,.009),shaft(.983,width,.0085),shaft(.991,width*.19,r*.18)],
      across,BONE,18);
    s.oval(offset(inner,u,-.005),offset(inner,u,radial?.0004:.0016),
      across,width*.95,.008,CARTILAGE,16);
    const styloid=offset(inner,across,sign*width*.79);
    s.oval(offset(styloid,u,-.016),offset(styloid,u,radial?.005:.002),
      dorsal,.0037,.0038,BONE,12);
    s.tube([[offset(styloid,u,-.004),.0014],[styloid,.0018],
      [offset(styloid,axis(wrist,centre),.011),.0013]],across,LIGAMENT,8);
  }
  // The proximal row includes the small palmar pisiform.
  for(let i=0;i<8;i++){
    const q=offset(between(wrist,centre,i<4 ? .062 : .22),across,((i%4)-1.5)*.012);
    if(i===3)q.addScaledVector(dorsal,-.008).addScaledVector(across,-.004);
    if(i===4){
      // The trapezium projects towards the palm under the thumb.
      s.oval(offset(q,dorsal,.006),hand.saddle,across,.0087,.008,BONE,12);
      continue;
    }
    const w=i===3?.005:i===1||i===6?.008:.007;
    const bias=i===0||i===7?.32:-.11;
    const line=axis(wrist,centre).addScaledVector(across,bias).normalize();
    s.tube([[-1,.06],[-.85,.78],[-.57,1],[.34,1.03],[.78,.82],[1,.12]].map(
      ([t,r])=>[offset(q,line,t!*w),r!*w,r!*w*.92]),across,BONE,14);
  }
  digits.forEach((c,i)=>{
    const {origin:a,pip:b,dip:d,tip:e,radius:r,probe}=c;
    const side=links?.[i]?.side??cross(c.across,c.normal);
    const thumb=i===4;
    const root=offset(between(wrist,centre,.23),across,(thumb ? -1.65 : i-1.5)*.012);
    const end=links?.[i]?.end??offset(e,axis(d,e),-.72*r);
    if(!thumb)bone(s,root,a,side,r*.43);
    bone(s,a,b,side,r*(thumb ? .55 : .49));
    bone(s,b,d,side,r*.42);
    bone(s,d,end,side,r*.32);
    joint(s,root,a,b,side,r*.51);
    joint(s,a,b,d,side,r*.47);
    joint(s,b,d,end,side,r*.39);
    if(!tendons)return;
    // A guide is on the flexing bones, even when the pad faces the
    // neck. The four pulls are the solved drives in fs-biomech. A
    // branching drive colours all its slips with the same total pull.
    const v1=cross(side,axis(a,b)), v2=cross(side,axis(b,d)), v3=cross(side,axis(d,end));
    const bisect=(u:V,v:V)=>between(u,v,.5).normalize();
    const volar=bisect(c.normal,v1), pip=bisect(v1,v2), dip=bisect(v2,v3);
    const canal=offset(wrist,across,(thumb ? -2.25 : i-1.5)*.006);
    const guide=(p:V,n:V,h:number,y=0)=>offset(offset(p,n,h*r),side,y*r);
    const first=(t:number,h:number,y=0)=>guide(between(a,b,t),v1,h,y);
    const second=(t:number,h:number,y=0)=>guide(between(b,d,t),v2,h,y);
    const third=(t:number,h:number)=>guide(between(d,end,t),v3,h);
    const forearm=(h:number)=>{
      const start=offset(offset(canal,wristAxis,-.126),dorsal,h*1.4);
      if(!pads)return [start,offset(canal,dorsal,h),offset(root,dorsal,h*.9)];
      const back=dorsal.clone().projectOnPlane(wristAxis).normalize();
      const centre=offset(wrist,wristAxis,-.15);
      // Slip under the muscle belly instead of crossing its surface
      // when the hand inclines relative to the radius and ulna.
      return [offset(offset(centre,back,Math.sign(h)*.016),across,(i-1.5)*.002),
        offset(offset(canal,wristAxis,-.046),back,h*1.19),
        offset(canal,dorsal,h),offset(root,dorsal,h*.9)];
    };
    function band(j:number,w:number,h:number,points:V[]){
      const pull=probe.pulls[j]!, shade=.64+1.45*pull/(pull+3);
      const path:Ring[]=[];
      const add=(x:V,k=1)=>path.push([x,r*w*k,r*h,shade]);
      add(points[0]!);
      for(let k=1;k<points.length-1;k++){
        // Round the wrap locally. Limit both tangents to keep a
        // tight turn over even a short, deeply flexed distal link.
        const p=points[k]!,prev=points[k-1]!,next=points[k+1]!;
        const run=Math.min(.85*r,.38*p.distanceTo(prev),.38*p.distanceTo(next));
        const u=offset(p,axis(p,prev),run),v=offset(p,axis(p,next),run);
        add(u);add(between(p,between(u,v,.5),.5));add(v);
      }
      add(points.at(-1)!,1.23);
      s.tube(path,side,TENDONS[j]!,8);
    }
    const base=guide(a,volar,.69), hood=guide(a,volar,-.78);
    // Profundus (pollicis longus on the thumb) inserts at the base
    // of the terminal phalanx. The short thumb flexor and opponens
    // arise in the thenar eminence and never span the IP joint.
    band(0,.17,.105,[...forearm(-.010),base,first(.43,.56),guide(b,pip,.68),
      second(.52,.56),guide(d,dip,.6),third(.22,.35)]);
    if(thumb){
      band(1,.18,.115,[offset(root,dorsal,-.013),guide(a,volar,.83,.25),
        first(.61,.66,.29),guide(b,pip,.6,.31),second(.12,.34,.29)]);
      band(3,.25,.16,[offset(root,dorsal,-.009),guide(a,volar,.51,-.44),
        first(.36,.42,-.49),first(.81,.18,-.47)]);
      band(2,.19,.074,[...forearm(.012),hood,first(.5,-.61),
        guide(b,pip,-.73),second(.53,-.5),guide(d,dip,-.58),third(.18,-.36)]);
    }else{
      const split=first(.34,.78),join=guide(d,dip,-.58);
      band(1,.21,.09,[...forearm(-.0125),guide(a,volar,.91),split]);
      // The superficialis divides at Camper's chiasm. The extensor
      // hood has a central slip and two lateral bands which reunite
      // over the DIP. The intrinsic joins it from the palmar side.
      band(2,.24,.078,[...forearm(.012),hood,first(.48,-.53),
        guide(b,pip,-.73),second(.16,-.39)]);
      for(const sign of [-1,1]){
        band(1,.095,.07,[split,first(.56,.59,.27*sign),guide(b,pip,.48,.42*sign),
          second(.21,.34,.37*sign),second(.48,.17,.29*sign)]);
        band(2,.1,.058,[hood,first(.26,-.38,.43*sign),guide(b,pip,-.3,.54*sign),
          second(.5,-.38,.35*sign),join]);
      }
      band(2,.17,.075,[second(.76,-.51),join,third(.21,-.35)]);
      band(3,.14,.09,[offset(root,dorsal,-.005),guide(a,volar,.31,-.67),
        first(.15,-.12,-.59),first(.26,-.38,-.43)]);
      // A2 and A4 hold the flexors against the shafts. Leave the
      // dorsal hood exposed, including through the pulley windows.
      for(const [p,q,t,w,h] of [[a,b,.37,.34,.91],[b,d,.58,.17,.7]] as const){
        const along=axis(p,q),n=cross(side,along);
        s.tube(Array.from({length:11},(_,k):Ring=>{
          const angle=pi*(k/10-.5);
          return [guide(between(p,q,t),n,h*Math.cos(angle),.37*Math.sin(angle)),w*r,.04*r];
        }),along,LIGAMENT,6);
      }
    }
    // Keep the distal fat visible in the tendon dissection. Flatten
    // its contact patch by the same indentation as the skin.
    if(c.cane){
      // The load sits on a continuous volar pad along the middle
      // link. Its indentation is measured at the actual bearing
      // station, which can be well away from the centre of the bone.
      const from=c.cane.pad, toward=axis(from,c.contact);
      const depth=from.distanceTo(c.contact);
      const patch=(p:V,t:number,w:number):Ring=>[offset(p,toward,t*depth),w*r,w*depth*.79];
      s.tube([patch(b,.35,.06),patch(between(b,from,.29),.42,.53),
        patch(between(b,from,.71),.46,.69),patch(from,.47,.73),
        patch(between(from,d,.52),.45,.64),patch(between(from,d,.84),.39,.43),
        patch(d,.28,.06)],side,FAT,18,c);
      if(pads){finger(pads,pads,c,thumb,0,false,true);return}
      const pulp=(t:number,w:number):Ring=>[
        offset(between(d,e,t),v3,.27*w*r),w*r,.89*w*r];
      s.tube([pulp(.09,.08),pulp(.34,.44),pulp(.66,.61),pulp(.8,.52),
        pulp(.945,.31),pulp(1,.01)],side,FAT,16,c);
      return;
    }
    if(pads){finger(pads,pads,c,thumb,0,false,true);return}
    const pad=offset(c.contact,c.normal,-.006);
    s.tube([[offset(pad,c.normal,-.006),.0001],[offset(pad,c.normal,-.004),r*.48],
      [pad,r*.69],[offset(pad,c.normal,.003),r*.65],[offset(c.contact,c.normal,-.0002),r*.37],[c.contact,.0001]],
      side,FAT,14,c);
  });
}

// Show the intrinsic bellies in the spaces between the moving metacarpals.
// These are anatomical landmarks. Unlike the four coloured paths per
// digit, they carry no independent force estimate. The thumb's first
// link in DigitChain is MC1, the other four start at the MCP joints.
// Attachments after StatPearls NBK536922, NBK546603 and NBK546622.
function palmStudy(s:Surface,hand:Hand){
  const {digits,wrist,saddle}=hand;
  const {across,dorsal,centre}=palm(hand);
  const thumb=digits[4]!;
  const base=(i:number)=>offset(between(wrist,centre,.23),across,(i-1.5)*.012);
  const shaft=(i:number,t:number)=>i<0?between(saddle,thumb.pip,t):
    between(base(i),digits[i]!.origin,t);
  const fibres=(a:V,b:V,c:V,side:V,w:number,h:number,color:number)=>{
    const row=(t:number,r:number,shade:number):Ring=>[
      between(between(a,b,t),between(b,c,t),t),r*w,r*h,shade];
    s.tube([row(0,.07,.66),row(.13,.59,.89),row(.32,.93,1),row(.5,1,.96),
      row(.68,.82,1),row(.81,.54,1.14),row(.94,.20,1.33),row(1,.06,.94)],side,color,14);
  };
  for(let i=0;i<4;i++){
    // Four bipennate dorsal interossei. The two middle insertions
    // flank the long finger. The outer ones draw index and ring away.
    const digit=digits[i<2?i:i-1]!,sign=i<2?-1:1;
    const end=offset(between(digit.origin,digit.pip,.11),across,sign*.0058);
    const cleft=(t:number,u:number)=>between(shaft(i-1,t),shaft(i,t),u);
    const width=axis(shaft(i-1,.52),shaft(i,.52));
    const span=Math.min(i===0?.031:.018,shaft(i-1,.52).distanceTo(shaft(i,.52)));
    const seam=offset(cleft(.73,.5),dorsal,.002);
    for(const side of [-1,1]){
      const start=cleft(.05,.5+side*.41);
      const mid=offset(cleft(.53,.5+side*.19),dorsal,.001);
      fibres(start,mid,between(seam,end,.67),width,span*.235,i===0?.007:.0056,
        side<0?0xa53d33:0xc25843);
    }
    const tip=offset(between(digit.origin,digit.pip,.22),across,sign*.0047);
    s.tube([[offset(cleft(.34,.5),dorsal,.003),.00055],
      [offset(seam,dorsal,.002),.0017,.00088],[end,.0014,.0008],
      [offset(tip,dorsal,.002),.00072]],width,0xf0c499,8);
  }
  // The thenar and hypothenar eminences follow opposite borders of
  // the carpal tunnel, leaving the finger flexors visible between them.
  const heel=(i:number)=>offset(base(i),dorsal,-.010);
  const thenar=offset(shaft(-1,.5),across,-.007);
  fibres(heel(0),thenar,shaft(-1,.86),across,.008,.0055,0xb24236);
  fibres(heel(.5),offset(thenar,dorsal,-.012),between(thumb.pip,thumb.dip,.12),
    across,.0084,.006,0xcb5845);
  fibres(heel(3),offset(shaft(3,.42),dorsal,-.009),shaft(3,.86),across,.006,.005,0xbd4938);
  const pinky=digits[3]!;
  fibres(heel(3),offset(shaft(3,.62),across,.010),
    offset(between(pinky.origin,pinky.pip,.11),across,.005),across,.006,.0068,0xa93a30);
}

// A partial dissection in the actual moving wrist frame. Shapes and
// attachments are illustrative. Only the digit tendons in anatomyLayer
// carry simulated tensions. The straps here are passive landmarks.
export function wristFrame(hand:Hand){
  const {wrist,elbow}=hand;
  const {forward,across,dorsal}=palm(hand);
  const shaft=axis(wrist,elbow);
  const width=across.clone().projectOnPlane(shaft).normalize();
  const back=cross(shaft,width);
  if(back.dot(dorsal)<0)back.negate();
  const arm=(mm:number,x:number,y:number)=>offset(offset(offset(wrist,shaft,.001*mm),
    width,.001*x),back,.001*y);
  const handAt=(mm:number,x:number,y:number)=>offset(offset(offset(wrist,forward,.001*mm),
    across,.001*x),dorsal,.001*y);
  const roof=(a:number)=>arm(15-6*Math.sin(a),24*Math.sin(a),4+13*Math.cos(a));
  const ligament=handAt(13,-7,8.6);
  // Signed sagittal angle of the reconstructed hand. Remove sideways
  // deviation before reporting extension (dorsal) or flexion (palmar).
  const extension=Math.atan2(forward.dot(back),-forward.dot(shaft))*180/pi;
  return {arm,handAt,roof,ligament,extension,shaft,width,back,forward};
}

function armStudy(s:Surface,hand:Hand,tendons:boolean){
  const {arm,handAt,roof,ligament,shaft,width,back,forward}=wristFrame(hand);

  // The radiocarpal and intercarpal ligaments meet at the triquetrum.
  // Keep their V visible between the paths of the digital extensors.
  const strap=(points:V[],side:V,w:number,color=LIGAMENT)=>
    s.tube(points.map((p,i)=>[p,w*(i===0||i===points.length-1 ? .66 : 1),.00065,
      .72+.28*Math.sin(pi*i/(points.length-1))]),side,color,10);
  const apex=handAt(6,9,6);
  strap([arm(9,-12,7),arm(4,-6,9.4),handAt(3,2,9),apex],forward,.0031);
  strap([apex,handAt(10,1,9),ligament,handAt(9,-18,6)],forward,.0027);
  if(!tendons)return;

  // Long muscle bellies narrow into tendons before reaching the wrist.
  // Leave a window over the carpus on the extensor side. The radial
  // pair reach MC2/3, the ulnar extensor ends on MC5. Opposite them
  // the ulnar flexor seats on the pisiform.
  function belly(x:number,y:number,start:number,w:number,root:number,colour:number){
    const ring=(t:number,r:number,l=1):Ring=>[
      arm(start+(244-start)*t,x*(1-t)+root*t,y*(1-.58*t)+Math.sign(y)*6*Math.sin(t*pi)),
      .001*w*r,.00078*w*r,l];
    // Blend the fascia into the tendon. Break the smooth highlight
    // along the muscle with shallow, converging longitudinal fibres.
    const wall=[ring(0,.12,1.5),ring(.07,.24,1.14),ring(.18,.43,.9),
      ring(.35,.72),ring(.54,.96),ring(.66,1),ring(.81,.88,.89),
      ring(.93,.55,.82),ring(1,.16,.63)];
    s.tube(wall,width,colour,24);
    for(const f of [-.56,-.23,.13,.49]){
      const face=Math.sign(y)*Math.sqrt(1-f*f);
      const fibres=wall.slice(1,-1).map(([p,w,h],i):Ring=>{
        const strand=.00034*Math.sin((i+1)*pi/8);
        return [offset(offset(p,width,w*f),back,h!*face),strand,.62*strand,.78+.25*Math.abs(f)];
      });
      s.tube(fibres,width,0xe6825c,5);
    }
  }
  for(const sign of [-1,1]){
    belly(0,sign*14,83,13,-11*sign,0xa83e34);
    belly(8,sign*13,106,9,4,0xbb4936);
  }
  for(const [x,y,start,insert,root] of [
    [-19,10,63,-18,-19],[-13,13,48,-6,-13],[19,9,57,18,-3],
    [-18,-10,55,-18,7],[19,-8,33,13,19]
  ] as const){
    const d=Math.sign(y);
    belly(x,y,start,8,root,x>0?0xc75940:0xb84532);
    const end=x>0&&y<0?handAt(6,13,-10):handAt(24,insert,6*d);
    strap([arm(start+24,x+(root-x)*24/(244-start),y+d*2),arm(start+10,x,y+d),arm(start,x,y),
      arm(23,x,y),arm(8,x,y),handAt(3,x,10*d),end],width,.0021,0xf6dfb6);
  }
  // Oblique extensor retinaculum and the roof of the carpal tunnel.
  const arch=(d:number)=>Array.from({length:17},(_,i)=>{
    const a=pi*(i/16-.5);
    return d>0?roof(a):
      handAt(12,21*Math.sin(a),-8-9*Math.cos(a));
  });
  const dorsal=arch(1);
  strap(dorsal,shaft,.0068,0xd7a775);
  for(const shift of [-.0048,-.002,.0015,.0045]){
    strap(dorsal.map(p=>offset(offset(p,shaft,shift),back,.00057)),shaft,.00044,0xf5d8a6);
  }
  strap(arch(-1),forward,.0072,0xe9bb8a);
}

// Carry the study back to the moving shoulder girdle. As in the wind
// study, the elbow plane defines the condyles. The wrist is free to
// pronate without spinning the upper arm. All landmarks are in metres.
function upperArm(s:Surface,hand:Hand,left:boolean,tendons:boolean){
  const {shoulder,elbow,wrist}=hand;
  const arm=axis(shoulder,elbow),fore=axis(elbow,wrist);
  const hinge=cross(arm,fore).multiplyScalar(left?1:-1);
  const front=fore.clone().projectOnPlane(arm).normalize();
  const at=(t:number,f=0,m=0)=>between(shoulder,elbow,t)
    .addScaledVector(front,f*.001).addScaledVector(hinge,m*.001);
  const head=(m:number)=>at(.982,0,m);
  s.tube([[at(-.067),.001],[at(-.05),.016],[at(0),.023,.022],
    [at(.055),.019,.017],[at(.15),.013],[at(.42),.011],[at(.71),.0095],
    [at(.88),.014,.011],[at(.945),.029,.014],[at(.978),.024,.013],[at(1),.001]],
    hinge,BONE,22);
  s.oval(at(-.018,0,8),at(0,0,24),arm,.019,.019,CARTILAGE);
  for(const k of [-1,1]){
    s.oval(head(k*2),head(k*25),arm,.014,.014,CARTILAGE);
    s.tube([[at(.92,0,k*21),.002],[head(k*24),.004],
      [offset(offset(elbow,fore,.026),hinge,k*.014),.0025]],front,LIGAMENT,9);
  }
  const tip=at(1,-16,10);
  s.oval(at(.956,-17,11),offset(offset(elbow,fore,.036),hinge,.013),
    hinge,.012,.009,BONE,14);
  if(!tendons)return hinge;

  // Deltoid, the two anterior flexors and the triceps. The biceps
  // follows the radial tuberosity; the triceps ends on the olecranon.
  // Thickness follows bend geometrically. No inferred upper-arm force.
  const bend=1-arm.dot(fore);
  const tendon=(a:V,b:V,c:V,r:number)=>
    s.tube([[a,r],[b,r*.74],[c,r*.55]],hinge,0xf3d9b4,10);
  const radius=offset(offset(elbow,fore,.043),hinge,-.010);
  const ulna=offset(offset(elbow,fore,.032),hinge,.013);
  s.oval(at(.28,8,6),at(.96,17,8),hinge,.019,.012,0xa4392b,18);
  tendon(at(.81,16,9),at(.94,19,8),ulna,.006);
  const r=.019+.003*bend;
  const distal=at(.865-.046*bend,24,-3);
  s.tube([[at(.1,18,-5),.004],[at(.23,18,-4),.012,.009],[at(.39,22,-4),r,.82*r],
    [at(.55,24,-4),r*1.1,.89*r],[at(.7-.041*bend,25,-3),r*.77,r*.61],
    [distal,.005,.004]],hinge,0xcd5441,24);
  tendon(at(.04,14,-3),at(.1,18,-5),at(.24,20,-4),.004);
  tendon(distal,at(.91,23,-4),radius,.005);
  for(const k of [-1,1]){
    const end=at(.86,-21,8*k);
    s.oval(at(k<0?.14:.02,-14,6*k),end,hinge,.015,.018-.002*bend,
      k<0?0xac3a32:0x962e2b,20);
    tendon(at(.72,-23,10*k),end,tip,.008);
  }
  s.tube([[at(-.099,0,-7),.003],[at(-.059,0,-10),.029,.032],
    [at(.03,0,-14),.036,.047],[at(.16,2,-21),.028,.041],
    [at(.29,3,-23),.017,.028],[at(.46,3,-11),.003]],hinge,0xc75341,24);
  return hinge;
}

function clavicles(s:Surface,thorax:Surface,pose:Posture,up:V){
  const a=pose.left.shoulder,b=pose.right.shoulder;
  const lateral=axis(a,b),anterior=cross(up,lateral);
  const sternum=between(a,b,.5).addScaledVector(anterior,.086).addScaledVector(up,-.019);
  // Let the first ribs recede below the study. The costal cartilages
  // meet the manubrium and sternal body, never the shoulder caps.
  const mid=(h:number)=>offset(offset(sternum,up,h),anterior,-.17*h);
  thorax.tube([[mid(.008),.012,.006,.83,.72],[sternum,.026,.009,.8,.74],
    [mid(-.033),.018,.007,.76,.58],[mid(-.05),.013,.006,.73,.5],
    [mid(-.085),.014,.006,.7,.26],[mid(-.127),.013,.005,.65,0]],
    lateral,BONE,20);
  for(const end of [a,b]){
    const side=axis(sternum,end).dot(lateral)<0?-1:1;
    for(let i=0;i<5;i++){
      const rib:Ring[]=[];
      const depth=.073+i*.006;
      const radius=.064+.076*Math.sin(.36*i);
      for(let j=0;j<=24;j++){
        const t=j/24,angle=.19+t*(pi-.37);
        const h=-.015-.027*i+.032*t-.012*Math.sin(pi*t);
        const edge=i<2?.014:.009;
        const width=radius*Math.sin(angle)+(edge-.19*radius)*Math.max(0,1-6*t);
        const p=mid(h).addScaledVector(lateral,side*width)
          .addScaledVector(anterior,depth*(Math.cos(angle)-1));
        const r=(i===0?.008:.0068)*(.72+.28*Math.sin(angle));
        const fade=1-T.MathUtils.smoothstep(t,.75,1);
        rib.push([p,r,.004,.7+.1*Math.cos(angle),(.49-.112*i)*(1-.5*t)*fade]);
      }
      thorax.tube(rib.slice(0,6),up,CARTILAGE,10);
      thorax.tube(rib.slice(5),up,BONE,10);
    }
    const at=(t:number,f:number,h:number)=>between(sternum,end,t)
      .addScaledVector(anterior,f*.001).addScaledVector(up,h*.001);
    s.tube([[at(.065,0,0),.005],[at(.115,3,1),.011],[at(.29,13,5),.008],
      [at(.56,8,14),.0065],[at(.8,-7,31),.008],[at(.91,0,40),.011,.008],
      [at(.98,0,43),.005]],up,BONE,18);
    // Shallow triangular scapular blade behind the ribs. Its spine
    // widens toward the acromion above the glenoid (NBK538319).
    const blade=(t:number,f:number,h:number,w:number):Ring=>
      [at(t,f,h),.001*w,.0034];
    const edge=axis(at(.47,-81,13),at(.89,-26,0));
    s.tube([blade(.69,-103,-119,2),blade(.69,-103,-112,9),blade(.69,-98,-89,18),
      blade(.69,-86,-48,32),blade(.69,-72,-21,43),blade(.68,-64,-4,49),
      blade(.66,-64,9,42),blade(.58,-81,19,18),blade(.54,-87,26,3)],edge,BONE,22);
    s.tube([[at(.76,-45,-20),.008],[at(.845,-31,-1),.016,.009],
      [at(.9,-16,5),.011,.008]],up,BONE,16);
    s.oval(at(.86,-23,2),at(.926,-12,1),up,.015,.011,CARTILAGE);
    s.tube([[at(.77,-42,8),.005],[at(.8,-24,24),.0065],
      [at(.85,-6,23),.006],[at(.87,9,21),.003]],up,BONE,12);
    s.tube([[at(.57,-83,-40),.002],[at(.72,-67,-6),.012,.019],
      [at(.84,-47,27),.009,.018],[at(.94,-20,44),.009,.012],[at(.98,2,43),.007]],
      up,BONE,16);
  }
}

export function sleeve(s:Surface,hand:Hand){
  const {wrist:w,elbow:e,shoulder:a}=hand;
  const armAxis=axis(e,w);
  const seam=cross(axis(e,a),armAxis);
  const at=(t:number)=>between(w,e,t);
  // Rolled tailored sleeve and woven cuff.
  const cuff=(t:number,r:number,shade=1):Ring=>[at(t),r,r*.94,shade];
  s.tube([
    cuff(.458,.031,.25),cuff(.455,.038,.68),cuff(.46,.039),cuff(.472,.0395),
    cuff(.475,.0392,.78),cuff(.48,.0396),cuff(.58,.043),cuff(.59,.0435,.73)
  ],seam,CUFF,24);
  const stud=offset(at(.501),seam,.040);
  s.oval(offset(stud,seam,-.002),offset(stud,seam,.0025),armAxis,.0039,.0039,0xb79359);
  s.tube([
    cuff(.536,.041,.34),cuff(.532,.047),cuff(.545,.0485),cuff(.563,.048),
    cuff(.568,.047,.55),cuff(.582,.048),cuff(.625,.05),cuff(.639,.049,.79),
    cuff(.7,.05),cuff(.737,.051),cuff(.77,.049,.64),cuff(.8,.051),
    ...bend(w,e,a,.052,.048),
    // Let the viewer see through the upper sleeve where the arm
    // study ends. Keep the elbow, cuff and wrist opaque.
    [between(e,a,.28),.051,.053,1,.88],[between(e,a,.54),.056,.059,.86,.43],
    [between(e,a,.76),.064,.066,.68,.09],[between(e,a,.92),.066,.067,.52,0],
    [a,.062,.061,.32,0]
  ],seam,DRESS,24);
}

// The shared hand surface takes millimetre joint centres, thumb first.
// Keep the actual flexion plane of each thumb as it travels around the
// neck or under the leather. Neither contact is a horizontal key.
const mm=(point:V)=>point.clone().multiplyScalar(1000);
const nailCards=human.digits.map((digit,i)=>{
  const bone=digit.link_mm.map(x=>x/1000);
  bone[15]=digit.nail_mm.thickness/1000;
  bone[17]=digit.pad_mm/1000;
  bone[18]=i?human.callus_m.left_finger:human.callus_m.left_thumb;
  bone[19]=human.callus_m.right;
  return bone;
});

type DigitSurface=Parameters<ReturnType<typeof makeHandView>>[0]["poses"][number]["contour"];

type SurfaceOptions=Parameters<typeof makeHandView>[1];
function seatedSkin(group:T.Group,contours?:DigitSurface[],options?:SurfaceOptions){
  group.name="Hand surface";
  group.scale.setScalar(.001);
  const draw=makeHandView(group,options);
  for(const mesh of group.children)
    if(mesh instanceof T.Mesh && mesh.material.transparent)mesh.castShadow=false;
  return (pose:Posture)=>{
    const hands=[pose.left,pose.right];
    const arms=hands.map(({wrist,elbow,shoulder})=>({
      wrist:mm(wrist),elbow:mm(elbow),shoulder:mm(shoulder)
    }));
    const poses=hands.flatMap(({digits},i)=>[4,0,1,2,3].map((j,d)=>{
      const ray=digits[j]!, {probe}=ray;
      return {id:5*i+d,d,left:i===0,bone:nailCards[d]!,
        joints:[ray.origin,ray.pip,ray.dip,ray.tip].map(q=>mm(q).toArray()),
        along:ray.across.toArray(),bend:ray.normal.clone().negate().toArray(),
        // A measured nail can extend nearly to the last hinge. Use
        // the curled grip's short collar to keep the skin from folding
        // back over the DIP. Preserve the unmeasured open-hand mesh.
        opposed:false,shortNail:true,palmDown:!contours?.[d],contour:contours?.[d],
        // Project in the actual support frames below, only once. The
        // fingers bearing on the middle link have unloaded fingertips.
        localContact:true,active:!ray.cane&&probe.force>0,
        pressure:probe.force,indent:ray.cane?0:1000*probe.depth,nailBend:0,
        deep:probe.pulls[0],shallow:probe.pulls[1],ligament:0};
    }));
    // Flatten the pulp along the solved normal on the fingerboard.
    // On the bow the middle links wrap a cylinder, leaving the distal
    // tips free. Fit the same surface under the nails and the skin.
    const point=new V(),delta=new V();
    const pads=hands.map(({digits})=>digits.map(ray=>{
      const cane=ray.cane;
      const face=cane ? axis(ray.contact,cane.centre) : ray.normal;
      return {face,at:mm(ray.contact),radius:1000*ray.radius,
        tangent:cane&&cross(face,cane.axis),r:1000*(cane?.radius??0)};
    }));
    // A thumb and a ring finger oppose one another across just 10 mm
    // of leather. Applying both contact planes to every nearby point
    // would shear the ring finger through the stick.
    function conform(vertices:number[]|Float32Array){
      for(let i=0;i<vertices.length;i+=3){
        point.fromArray(vertices,i);
        let nearest,dist=15*15;
        for(const pad of pads[i<vertices.length/2?0:1]!){
          const d=point.distanceToSquared(pad.at);
          if(d<dist){nearest=pad;dist=d}
        }
        if(!nearest)continue;
        const {face,at,tangent,radius,r}=nearest;
        const depth=delta.subVectors(point,at).dot(face);
        if(depth<=0)continue;
        if(tangent){
          // A chord between two points on a curved stick would cut
          // through it. Seat the load-bearing face in the tangent
          // plane. The flanks roll off onto the cylinder.
          const over=Math.max(0,Math.abs(delta.dot(tangent))-r*.8);
          const move=depth-over*over/(2*r);
          if(move>0 && depth<2*r)point.addScaledVector(face,-move);
        }else if(dist<2.25*radius*radius){
          point.addScaledVector(face,-depth);
        }
        point.toArray(vertices,i);
      }
    }
    draw({poses,arms,conform},false);
  };
}

export function seatedHands(parent:T.Group,contours?:DigitSurface[],options?:SurfaceOptions,studyUp?:V){
  return hands(parent,"Cellist",false,0xffffff,group=>seatedSkin(group,contours,options),studyUp);
}

export function hands(parent:T.Group,name="Cellist",castSleeveShadow=true,clothColor=0xffffff,
                      surface?:(group:T.Group)=>(pose:Posture)=>void,studyUp?:V){
  const group=new T.Group();
  group.name=name;
  // The renderer may inspect the scene before a posture is available.
  // In particular the shared skin is still missing its vertex buffers.
  group.visible=false;
  parent.add(group);
  const tissue=new Surface(group,.61);
  const nacre=new Surface(group,.34);
  const cloth=new Surface(group,.91,true,castSleeveShadow,clothColor);
  const ribs=studyUp&&new Surface(group,.73,true,false,0xffffff,3000);
  const skin=new T.Group();
  group.add(skin);
  const drawSkin=surface?.(skin);
  let last:Posture|undefined, mode:Layer|undefined;
  return (posture:Posture|undefined,layer:Layer)=>{
    group.visible=!!posture;
    if(!posture || (posture===last && layer===mode))return;
    last=posture;
    mode=layer;
    tissue.begin(); nacre.begin(); cloth.begin(); ribs?.begin();
    skin.visible=layer==="skin" && !!drawSkin;
    if(studyUp&&ribs&&layer!=="skin")clavicles(nacre,ribs,posture,studyUp);
    if(skin.visible)drawSkin!(posture);
    else for(const hand of [posture.left,posture.right]){
      if(layer==="skin")handSkin(tissue,nacre,hand);
      else {
        const hinge=studyUp&&upperArm(nacre,hand,hand===posture.left,layer==="tendons");
        anatomyLayer(tissue,hand,layer==="tendons",undefined,studyUp?nacre:undefined,hinge);
      }
      if(studyUp&&layer!=="skin"){
        armStudy(nacre,hand,layer==="tendons");
        if(layer==="tendons")palmStudy(nacre,hand);
      }
      else sleeve(cloth,hand);
    }
    tissue.finish();nacre.finish();cloth.finish();ribs?.finish();
  };
}
