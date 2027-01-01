// The instrument in millimetres: +x forwards to the bell, +y up along the pistons, +z to the player's right.
// Every tube is drawn along the centre line that the solve uses. The bends are placed so that the air's path
// from the cup to the bell has the solver's length, inside the outer size of the specimen
// data/instruments/geometry/trumpet-bach-strad37-authored-v1. Braces, caps, springs and the pinky hook are drawn only.
import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {makerPlate} from "../organ/makerPlate.ts";

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const {PI,sin,cos,hypot,max,min,abs}=Math;
export type Station=[x:number,r:number];
/** Ducts of the described device in mm: the chain from the cup to the bell, whole and by the parts between the valves, the side loops, the airway.
 *  `slit` is the opening between the lips: its half width, and how far each edge closes in at the ends (0 for straight edges), going as `power` of the way there.
 *  `flaps` is what moves there: how wide it is, and where the upper one's hinge lies, along the breath and across it. */
export type Bore={chain:Station[];parts:Station[][];cuts:number[];loops:[Station[],Station[],Station[]];tract:Station[];stroke:number;total:number;
  slit:{free:number;sag:number;power:number};flaps:{width:number;hinge:[x:number,y:number]}};

/** Read the device description that also builds the solver. */
export function readBore(text:string):Bore{
  const ducts=new Map<string,Station[]>();
  let open:Station[]=[],order:string[]=[],stroke=16.5,slit:Bore["slit"]={free:6,sag:.5,power:1.25},flaps:Bore["flaps"]={width:12,hinge:[0,4]};
  for(const line of text.split("\n")){
    const w=line.split("#")[0]!.trim().split(/\s+/);
    if(w[0]==="duct"){open=[];ducts.set(w[1]!,open);}
    else if(w[0]==="at")open.push([1000*Number(w[1]),1000*Number(w[2])]);
    else if(w[0]==="chain")order=w.slice(1);
    else if(w[0]==="divert"){
      stroke=1000*Number(w[3]);
      // Half of the bore through the piston belongs to the way in, half to the way out.
      const through=ducts.get(w[1]!)!,half=500*Number(w[5]??0),a=through[0]!,b=through.at(-1)!;
      if(half){through.unshift([a[0]-half,a[1]]);through.push([b[0]+half,b[1]]);}
    }
    else if(w[0]==="flaps"){slit={free:500*Number(w[1]),sag:500*Number(w[9]??0),power:Number(w[10]??2)};flaps={width:1000*Number(w[1]),hinge:[1000*Number(w[3]),1000*Number(w[4])]};}
  }
  // The stations of the chain count on from the cup through every duct.
  const parts=order.map(n=>ducts.get(n)!),chain=parts.flat();
  const cuts=parts.slice(1).map((next,i)=>.5*(parts[i]!.at(-1)![0]+next[0]![0]));
  return{chain,parts,cuts,loops:[1,2,3].map(k=>ducts.get("loop"+k)!) as Bore["loops"],tract:ducts.get("tract")!,stroke,total:chain.at(-1)![0],slit,flaps};
}
export function radiusAt(st:Station[],x:number){
  let i=1;
  while(i<st.length-1&&st[i]![0]<x)i++;
  const [x0,r0]=st[i-1]!,[x1,r1]=st[i]!;
  return x1>x0?r0+(r1-r0)*T.MathUtils.clamp((x-x0)/(x1-x0),0,1):r1;
}

/** The same stations joined by a monotone curve, for the eye: equal to the solver's cones at every station, without their kinks. */
export function smoothRadius(st:Station[]){
  const q:Station[]=[];
  for(const [x,r] of st)if(!q.length||x>q.at(-1)![0]+1e-6)q.push([x,r]);else q.at(-1)![1]=(q.at(-1)![1]+r)/2;
  const n=q.length,d=q.slice(1).map(([x,r],i)=>(r-q[i]![1])/(x-q[i]![0])),m=q.map((_,i)=>{
    if(!i||i===n-1)return i?d[n-2]!:d[0]!;
    const a=d[i-1]!,b=d[i]!,h0=q[i]![0]-q[i-1]![0],h1=q[i+1]![0]-q[i]![0],w1=2*h1+h0,w2=h1+2*h0;
    return a*b<=0?0:(w1+w2)/(w1/a+w2/b);
  });
  return(x:number)=>{
    let i=1;while(i<n-1&&q[i]![0]<x)i++;
    const [x0,r0]=q[i-1]!,[x1,r1]=q[i]!,h=x1-x0,t=T.MathUtils.clamp((x-x0)/h,0,1),u=1-t;
    return r0*(1+2*t)*u*u+m[i-1]!*h*t*u*u+r1*t*t*(3-2*t)-m[i]!*h*t*t*u;
  };
}

export type Place={at:V;along:V;normal:V;side:V};
export type Line={length:number;place(s:number):Place};
type Piece={length:number;place(s:number):Place};
const straight=(a:V,b:V,side:V):Piece=>{
  const along=b.clone().sub(a),length=along.length();along.normalize();
  return{length,place:s=>({at:a.clone().addScaledVector(along,s),along:along.clone(),side:side.clone(),normal:side.clone().cross(along)})};
};
/** Half a circle that starts at `from` going along `along` and comes back on the other side of `centre`. */
const bow=(from:V,centre:V,along:V):Piece=>{
  const u=from.clone().sub(centre),R=u.length();u.normalize();
  const side=along.clone().cross(u).normalize();
  return{length:PI*R,place(s){
    const a=s/R,t=along.clone().multiplyScalar(cos(a)).addScaledVector(u,-sin(a));
    return{at:centre.clone().addScaledVector(u,R*cos(a)).addScaledVector(along,R*sin(a)),along:t,side:side.clone(),normal:side.clone().cross(t)};
  }};
};
function chainOf(pieces:Piece[]):Line{
  const length=pieces.reduce((a,p)=>a+p.length,0);
  return{length,place(s){
    let k=0;
    while(k<pieces.length-1&&s>pieces[k]!.length){s-=pieces[k]!.length;k++;}
    return pieces[k]!.place(s);
  }};
}

// Where the casings stand and how the two long loops lean outwards past them. The leadpipe passes them 0.7 to 0.9 mm off, the bell
// 0.9 to 2 mm: where it passes the third valve it is already 20 mm wide.
export const CASING={x:[235,260,285] as const,radius:9.9,low:-50,high:80};
const REAR=225,FRONT=REAR+66,RIM=540;
const LEAD=v(0,49,17),STEM=v(0,55.5,-21);
/** Height of the lower leg of each valve slide, so low that the collar of the upper one clears the tube above it, and how far the two
 * long ones stand to the left. */
const LOW=-40.5,ASIDE=-1;
export const BUTTON={rest:113,radius:8.4,thickness:3.4};

export type Layout={air:Line;loops:Line[];slideBow:number;bellBow:number;rim:number;inlet:number;outlet:number};
export function layout(bore:Bore):Layout{
  const inlet=bore.cuts[0]!,outlet=bore.cuts[2]!,x=v(1,0,0),back=v(-1,0,0);
  const R1=LEAD.length()/2,R2=STEM.length()/2;
  // The four unknown ends follow from the air's length on either side of the valves.
  const front=(inlet-PI*R1+FRONT)/2,rear=(REAR+RIM+PI*R2-(bore.total-outlet))/2;
  const s1=x.clone().cross(LEAD).normalize(),s2=back.clone().cross(STEM).normalize().negate();
  const at=(px:number,p:V)=>v(px,p.y,p.z),flat=(px:number)=>v(px,0,0);
  const air=chainOf([
    straight(at(0,LEAD),at(front,LEAD),s1),
    bow(at(front,LEAD),at(front,LEAD.clone().multiplyScalar(.5)),x),
    straight(flat(front),flat(FRONT),s1),
    straight(flat(FRONT),flat(REAR),s1),
    straight(flat(REAR),flat(rear),s2),
    bow(flat(rear),at(rear,STEM.clone().multiplyScalar(.5)),back),
    straight(at(rear,STEM),at(RIM,STEM),s2),
  ]);
  // First slide towards the player and third slide forwards, both on the left; the short second one to the right.
  const loop=(i:number,out:V,low:V)=>{
    const L=bore.loops[i]!.at(-1)![0]+1.8,R=13,leg=(L-PI*R)/2,top=low.clone().add(v(0,2*R,0)),reach=out.clone().multiplyScalar(leg);
    const side=out.clone().cross(v(0,-1,0)).normalize();
    return chainOf([straight(low,low.clone().add(reach),side),bow(low.clone().add(reach),low.clone().add(reach).add(v(0,R,0)),out),
      straight(top.clone().add(reach),top,side)]);
  };
  const [a,b,c]=CASING.x,k=CASING.radius;
  const loops=[loop(0,v(-1,0,0),v(a-6,LOW,ASIDE)),loop(1,v(0,0,1),v(b,LOW,k-1)),loop(2,v(1,0,0),v(c+6,LOW,ASIDE))];
  return{air,loops,slideBow:front,bellBow:rear,rim:RIM,inlet,outlet};
}

/** Where a tube gets its rings: every `pitch` mm, and closer in a bow, so that no step turns it by more than 4.3 degrees. */
function stations(line:Line,from:number,to:number,pitch:number){
  const n=max(2,Math.ceil((to-from)/pitch)),S=[from],along=(s:number)=>line.place(min(line.length,max(0,s))).along;
  for(let i=0;i<n;i++){
    const a=from+(to-from)*i/n,b=from+(to-from)*(i+1)/n,k=max(1,Math.ceil(along(a).angleTo(along(b))/.075));
    for(let j=1;j<=k;j++)S.push(a+(b-a)*j/k);
  }
  return S;
}

/** A tube wall along a line. `s` runs along the bore and is kept on every vertex, so that a solved field can colour it.
 *  With `open` only one half is drawn: +1 the half against the line's side vector, -1 the half along it. */
export function sweep(line:Line,from:number,to:number,radius:(s:number)=>number,{around=40,pitch=3,open=0,offset=0,inward=false}:
    {around?:number;pitch?:number;open?:0|1|-1;offset?:number;inward?:boolean}={}){
  const at=stations(line,from,to,pitch),n=at.length-1,P:number[]=[],N:number[]=[],S:number[]=[],UV:number[]=[],I:number[]=[];
  const m=open?around/2:around,h=.05;
  for(let i=0;i<=n;i++){
    const s=at[i]!,p=line.place(min(line.length,max(0,s))),r=radius(s);
    const slope=(radius(min(to,s+h))-radius(max(from,s-h)))/(min(to,s+h)-max(from,s-h));
    for(let j=0;j<=m;j++){
      const a=open?-open*PI*j/m:2*PI*j/m,c=cos(a),q=sin(a);
      const d=p.normal.clone().multiplyScalar(c).addScaledVector(p.side,q);
      const w=p.at.clone().addScaledVector(d,r),o=d.addScaledVector(p.along,-slope).normalize().multiplyScalar(inward?-1:1);
      P.push(w.x,w.y,w.z);N.push(o.x,o.y,o.z);S.push(s+offset);UV.push(s*.004,j/m);
      if(i<n&&j<m){
        const k=i*(m+1)+j,l=k+m+1,turn=(open===1)!==inward;
        if(turn)I.push(k,l,k+1,k+1,l,l+1);else I.push(k,k+1,l,k+1,l+1,l);
      }
    }
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(P,3));
  g.setAttribute("normal",new T.Float32BufferAttribute(N,3));
  g.setAttribute("uv",new T.Float32BufferAttribute(UV,2));
  g.setAttribute("station",new T.Float32BufferAttribute(S,1));
  g.setIndex(I);
  return g;
}

/** Which half of a cut tube stays when the player's left is taken away. */
const kept=(line:Line)=>line.place(0).side.z>.3?-1:1;
/** The cut faces of a tube wall: two ribbons between its inside and its outside. */
function lips(line:Line,from:number,to:number,inside:(s:number)=>number,outside:(s:number)=>number,pitch=3){
  const at=stations(line,from,to,pitch),n=at.length-1,P:number[]=[],N:number[]=[],S:number[]=[],I:number[]=[],open=kept(line);
  for(const edge of [1,-1])for(let i=0;i<=n;i++){
    const s=at[i]!,p=line.place(min(line.length,max(0,s))),k=P.length/3;
    for(const r of [inside(s),outside(s)]){
      const w=p.at.clone().addScaledVector(p.normal,edge*r),o=p.side.clone().multiplyScalar(open);
      P.push(w.x,w.y,w.z);N.push(o.x,o.y,o.z);S.push(s);
    }
    if(i<n)I.push(k,k+1,k+2,k+1,k+3,k+2);
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(P,3));g.setAttribute("normal",new T.Float32BufferAttribute(N,3));
  g.setAttribute("station",new T.Float32BufferAttribute(S,1));g.setIndex(I);
  return g;
}

/** Turned parts: a profile of [distance along the axis, radius] around the line `axis` through `at`. */
export function turned(profile:readonly(readonly[number,number])[],at:V,axis:V,around=56,smooth=true,half=false){
  // Round the profile's corners a little, as a lathe and a buffing wheel do, and keep its ends.
  let pts=profile.map(([x,r])=>[x,r] as [number,number]);
  if(smooth)for(let k=0;k<2;k++)pts=pts.flatMap((p,i)=>{
    if(!i||i===pts.length-1)return[p];
    const a=pts[i-1]!,b=pts[i+1]!,mix=(q:[number,number])=>[p[0]+.25*(q[0]-p[0]),p[1]+.25*(q[1]-p[1])] as [number,number];
    return[mix(a),mix(b)];
  });
  const points=pts.map(([x,r])=>new T.Vector2(r,x));
  let g:T.BufferGeometry=new T.LatheGeometry(points,half?around/2:around,half?-PI/2:0,half?PI:2*PI);
  if(!smooth){g=g.toNonIndexed();g.computeVertexNormals();}
  g.applyQuaternion(new T.Quaternion().setFromUnitVectors(v(0,1,0),axis.clone().normalize()));
  g.translate(at.x,at.y,at.z);
  g.deleteAttribute("uv");
  return g;
}
const rod=(a:V,b:V,r:number,around=20)=>{
  const d=b.clone().sub(a),L=d.length(),e=min(r*.45,L/4);
  return turned([[0,0],[0,r-e],[e*.3,r-e*.3],[e,r],[L-e,r],[L-e*.3,r-e*.3],[L,r-e],[L,0]],a,d,around);
};
const strip=(g:T.BufferGeometry)=>{for(const n of Object.keys(g.attributes))if(n!=="position"&&n!=="normal")g.deleteAttribute(n);return g.index?g.toNonIndexed():g;};

/** Outer wall of the brass: 0.5 mm on the bell and leadpipe, a little more on the slides and ferrules. */
const WALL=.55;

export type Finish="silver"|"gold";
export function finishes(finish:Finish){
  const gold=finish==="gold";
  const metal=(color:number,roughness:number,metalness=1)=>new T.MeshPhysicalMaterial({color,roughness,metalness,side:T.DoubleSide,
    clearcoat:gold?.15:.35,clearcoatRoughness:.12});
  return{
    body:metal(gold?0xf2b84b:0xd9dadc,gold?.17:.145),
    trim:metal(gold?0xe7a93c:0xc6c9ce,gold?.24:.21),
    piston:metal(gold?0xf0bf66:0xb7bcc0,.27),
    wash:metal(0xf3c45e,.26),
    // Yellow brass where the wall is cut; gold all the way through on the gold one.
    section:new T.MeshStandardMaterial({color:gold?0xffc65a:0xe0a84e,roughness:.42,metalness:.55,side:T.DoubleSide}),
    pearl:new T.MeshPhysicalMaterial({color:0xf4efe6,roughness:.18,metalness:0,clearcoat:1,clearcoatRoughness:.05,iridescence:.75,iridescenceIOR:1.35,
      iridescenceThicknessRange:[160,420]}),
    cork:new T.MeshStandardMaterial({color:0xa9764b,roughness:.92}),
    felt:new T.MeshStandardMaterial({color:0x7b1420,roughness:.97}),
  };
}

/** The maker's mark is cut into the bell where a maker's name stands, on the player's left. */
function engraving(){
  const c=document.createElement("canvas");c.width=2048;c.height=1024;
  const g=c.getContext("2d")!;
  g.fillStyle="#8080ff";g.fillRect(0,0,2048,1024);
  // First how deep the metal is cut, white where it was removed. The slopes become the normal map.
  const h=document.createElement("canvas");h.width=2048;h.height=1024;
  const q=h.getContext("2d")!;
  q.fillStyle="#000";q.fillRect(0,0,2048,1024);
  q.strokeStyle=q.fillStyle="#fff";q.textAlign="center";q.textBaseline="middle";
  q.font="italic 700 250px Georgia, serif";q.fillText("FrankenSim",1024,470);
  q.font="600 74px Georgia, serif";q.fillText("S O L V E D   F R O M   P H Y S I C S",1024,690);
  q.lineWidth=9;
  for(const s of [-1,1]){
    q.beginPath();q.moveTo(1024+s*70,820);
    for(let i=0;i<=60;i++){const t=i/60;q.lineTo(1024+s*(70+610*t),820+46*sin(5.2*PI*t)*(1-t));}
    q.stroke();
    q.beginPath();q.moveTo(1024+s*70,248);
    for(let i=0;i<=60;i++){const t=i/60;q.lineTo(1024+s*(70+610*t),248-40*sin(5.2*PI*t)*(1-t));}
    q.stroke();
  }
  const d=q.getImageData(0,0,2048,1024).data,out=g.getImageData(0,0,2048,1024),a=(x:number,y:number)=>1-d[4*(min(1023,max(0,y))*2048+min(2047,max(0,x)))]!/255;
  for(let y=0;y<1024;y++)for(let x=0;x<2048;x++){
    const dx=a(x+2,y)-a(x-2,y),dy=a(x,y+2)-a(x,y-2),k=4*(y*2048+x);
    out.data[k]=128-88*dx;out.data[k+1]=128+88*dy;out.data[k+2]=255;out.data[k+3]=a(x,y)<.995||abs(dx)+abs(dy)>.004?255:0;
  }
  g.putImageData(out,0,0);
  // The strokes themselves are the mask. Four copies a little apart make its edge soft, because Safari's canvas has no filters.
  const k=document.createElement("canvas");k.width=2048;k.height=1024;
  const m=k.getContext("2d")!;m.fillRect(0,0,2048,1024);m.globalCompositeOperation="lighter";m.globalAlpha=.25;
  for(const x of [-1.2,1.2])for(const y of [-1.2,1.2])m.drawImage(h,x,y);
  const normal=new T.CanvasTexture(c),alpha=new T.CanvasTexture(k);
  for(const t of [normal,alpha]){t.anisotropy=8;t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
  return{normal,alpha};
}

/** The bell's motion at one instant, in mm as drawn: along the axis towards the rim, and outwards, at places counted in mm back from the rim (falling). */
export type Flex={from:readonly number[];along:ArrayLike<number>;out:ArrayLike<number>};
export type Trumpet={
  root:T.Group;layout:Layout;bore:Bore;
  /** Bend the bell and what is soldered to it. Undefined puts it back at rest. */
  flex(move?:Flex):void;
  /** Travel of each piston, 0 up to 1 down. */
  press(down:readonly[number,number,number]):void;
  /** Paint the inner wall from a pressure at each bore distance (mm). Undefined hides the cut. */
  cut(open:boolean):void;
  paint(chain:(s:number)=>T.Color,loops:((s:number)=>T.Color)[]):void;
  buttons:V[];
  /** Middle of the ring on the third slide, for the left ring finger. */
  ring:V;
  dispose():void;
};

/** Length of the mouthpiece and where its shank enters the receiver, mm. */
const PIECE={length:87.5,shank:66};
/** The mouthpiece on the x axis with its rim at 0: the turned outside, and the two faces of a cut through the axis that look towards -z. */
export function mouthpiece(bore:Bore){
  const {length:cup,shank}=PIECE,inner=smoothRadius(bore.chain),rimR=inner(0);
  const blank:[number,number][]=[[.35,rimR+.04],[0,rimR+.6],[-.75,rimR+1.8],[-.9,rimR+2.9],[-.55,rimR+4.2],[.4,rimR+4.95],[2.2,rimR+5.1],[3.6,rimR+4.7],[5,rimR+3.6],[7,rimR+2.5],[11,rimR+1.1],
    [15,rimR-.9],[18,rimR-2.7],[20.5,rimR-3.6],[22.5,rimR-3.7],[24,rimR-3.1],[26,rimR-3.2],[29,5.1],[36,4.55],[48,4.7],[shank,5.15],[cup,4.95],[cup,radiusAt(bore.chain,cup)]];
  const profile=new T.Shape(),cone=Array.from({length:2*cup+1},(_,i):Station=>[i/2,inner(i/2)]);
  blank.forEach(([x,r],i)=>i?profile.lineTo(x,r):profile.moveTo(x,r));[...cone].reverse().forEach(([x,r])=>profile.lineTo(x,r));
  const face=new T.ShapeGeometry(profile),faces=[face,face.clone().scale(1,-1,1)];
  for(const g of faces){const q=g.getAttribute("normal");for(let i=0;i<q.count;i++)q.setXYZ(i,0,0,-1);}
  return{blank,faces,cone,rim:rimR};
}

export function trumpet(bore:Bore,finish:Finish):Trumpet{
  const root=new T.Group(),L=layout(bore),m=finishes(finish),whole=new T.Group(),half=new T.Group(),always=new T.Group();
  root.name="Trumpet";root.add(whole,half,always);half.visible=false;
  const mesh=(parent:T.Object3D,parts:T.BufferGeometry[],material:T.Material,name:string)=>{
    const g=parts.length>1?mergeGeometries(parts.map(strip))!:parts[0]!,o=new T.Mesh(g,material);
    o.name=name;o.castShadow=o.receiveShadow=true;parent.add(o);
    return o;
  };
  const inner=smoothRadius(bore.chain),outer=(s:number)=>inner(s)+WALL;
  const {shank}=PIECE;
  const air=L.air,bellStart=L.outlet;

  // --- Tubes. The mouthpiece is turned from thick stock; the leadpipe begins inside the receiver.
  const tubes=(open:0|1|-1)=>[
    sweep(air,shank+12,L.inlet,s=>max(outer(s),6.2),{open}),
    ...L.loops.map((l,i)=>sweep(l,0,l.length,()=>bore.loops[i]![0]![1]+WALL+.1,{open:open&&kept(l),around:32})),
  ];
  mesh(whole,tubes(0),m.body,"Tubing");
  mesh(half,tubes(kept(air)),m.body,"Tubing, cut");
  const flare=(open:0|1|-1)=>[sweep(air,bellStart,bore.total-.6,outer,{open,pitch:2.2,around:64})];
  const bells=[mesh(whole,flare(0),m.body,"Bell"),mesh(half,flare(kept(air)),m.body,"Bell, cut")];
  // The bell's tube starts where the first casing is nearest. Beside that line the round casing falls away, so the tube runs on into it.
  const tail=(cutIt:boolean)=>turned([[5,outer(L.outlet)],[CASING.x[0]-REAR,outer(L.outlet)]],v(),v(-1,0,0),64,true,cutIt);
  mesh(whole,[tail(false).translate(CASING.x[0],0,0)],m.body,"Bell, into the casing");
  mesh(half,[tail(true).rotateX(Math.atan2(STEM.z,STEM.y)).translate(CASING.x[0],0,0)],m.body,"Bell, into the casing, cut");
  // The bore's own surface, seen from inside: on it the solved pressure is painted.
  const liner=(open:0|1|-1)=>[sweep(air,0,L.inlet,inner,{open,inward:true,pitch:2}),sweep(air,L.outlet,bore.total-.4,inner,{open,inward:true,pitch:2,around:64})];
  const wet=new T.MeshPhysicalMaterial({color:0xffffff,vertexColors:true,roughness:.34,metalness:.25,side:T.DoubleSide});
  const lining=liner(kept(air)).map((g,i)=>mesh(half,[g],wet,"Bore "+i));
  const loops=L.loops.map((l,i)=>mesh(half,[sweep(l,0,l.length,()=>bore.loops[i]![0]![1],{open:kept(l),inward:true,pitch:2,around:32})],wet,"Slide "+(i+1)+", inside"));
  for(const o of [...lining,...loops]){
    const count=o.geometry.getAttribute("position").count;
    o.geometry.setAttribute("color",new T.Float32BufferAttribute(new Float32Array(3*count).fill(.5),3));
    o.castShadow=false;
  }
  const wall=(i:number)=>()=>bore.loops[i]![0]![1];
  mesh(half,[lips(air,0,L.inlet,inner,s=>s<87.5?inner(s)+.02:max(outer(s),6.2)),
    ...L.loops.map((l,i)=>lips(l,0,l.length,wall(i),()=>wall(i)()+WALL+.1))],m.section,"Section");
  bells.push(lining[1]!,mesh(half,[lips(air,bellStart,bore.total-.6,inner,outer,2)],m.section,"Bell, section"));
  // The bell's inside is seen from the front in the whole view too.
  bells.push(mesh(whole,[sweep(air,bore.total-150,bore.total-.4,inner,{inward:true,pitch:2,around:64})],m.body,"Bell, inside"));
  const rim=air.place(bore.total),wire=1.15;
  const bead=new T.TorusGeometry(inner(bore.total)+wire*.7,wire,18,128);bead.rotateY(PI/2);bead.translate(rim.at.x-wire*.4,rim.at.y,rim.at.z);
  bells.push(mesh(always,[bead],m.body,"Bell rim"));

  // --- Mouthpiece: the outside is a turned blank, the inside is the described cup, throat and backbore.
  const lead=LEAD,axis=v(1,0,0),{blank,faces}=mouthpiece(bore);
  mesh(whole,[turned(blank,v(0,lead.y,lead.z),axis,80)],m.trim,"Mouthpiece");
  // Cut in the plane of the leadpipe and its bow, which leans to the right, so that the halves of the piece, the pipe and the bore meet.
  const lean=(g:T.BufferGeometry)=>g.rotateX(Math.atan2(lead.z,lead.y)).translate(0,lead.y,lead.z);
  mesh(half,[lean(turned(blank,v(),axis,80,true,true))],m.trim,"Mouthpiece, cut");
  mesh(half,faces.map(lean),m.section,"Mouthpiece, section");
  const bowl=turned(Array.from({length:61},(_,i):[number,number]=>[i/2,inner(i/2)]),v(0,lead.y,lead.z),axis,96);
  mesh(whole,[bowl],m.wash,"Cup");
  const receiver:[number,number][]=[[shank-1,5.5],[shank-1,7],[shank,7.4],[shank+4,7.45],[shank+5,6.9],[shank+20,6.75],[shank+21,7.25],[shank+24,7.25],[shank+25,6.7],[shank+34,6.55],[shank+36,6.2]];
  mesh(whole,[turned(receiver,v(0,lead.y,lead.z),axis,64)],m.trim,"Receiver");
  mesh(half,[lean(turned(receiver,v(),axis,64,true,true))],m.trim,"Receiver, cut");

  // --- Ferrules where one tube slips over another, and the end crooks of the slides.
  const A=L.slideBow,ferrules=(cutIt:boolean)=>{
    const collar=(line:Line,s:number,r:number,len=9)=>sweep(line,s-len/2,s+len/2,q=>r+.55*(1-((q-s)/(len/2))**6),{pitch:.6,around:40,open:cutIt?kept(line):0});
    return[
    collar(air,A-112,6.75,13),collar(air,A-4,6.75,10),collar(air,A+PI*LEAD.length()/2+4,6.75,10),collar(air,L.inlet-30,6.75,12),
    collar(air,L.outlet+34,outer(L.outlet+34)+.4,10),collar(air,L.outlet+(REAR-L.bellBow)-4,outer(L.outlet+100)+.35,8),
    ...L.loops.flatMap((l,i)=>i===1?[collar(l,3,6.8,6),collar(l,l.length-3,6.8,6)]
      :[collar(l,8,6.8,10),collar(l,l.length-8,6.8,10),collar(l,l.length/2-PI*6.5-6,6.8,9),collar(l,l.length/2+PI*6.5+6,6.8,9)]),
    ];
  };
  mesh(whole,ferrules(false),m.trim,"Ferrules");mesh(half,ferrules(true),m.trim,"Ferrules, cut");

  // --- Casings with their caps. In the cut view the near half is taken away to show the pistons.
  const {x:cx,radius:cr,low,high}=CASING,casing=(cutIt:boolean)=>cx.flatMap(x=>{
    const wallOuter=new T.CylinderGeometry(cr,cr,high-low,56,1,true,cutIt?-PI/2:0,cutIt?PI:2*PI);
    const wallInner=new T.CylinderGeometry(cr-1.1,cr-1.1,high-low,56,1,true,cutIt?-PI/2:0,cutIt?PI:2*PI);
    for(const g of [wallOuter,wallInner])g.translate(x,(high+low)/2,0);
    return[wallOuter,wallInner];
  });
  mesh(whole,casing(false),m.body,"Casings");mesh(half,casing(true),m.body,"Casings, cut");
  const caps=(x:number)=>{
    const knurl=(y:number,h:number,r:number)=>{
      const g=new T.CylinderGeometry(r,r,h,96,1,true),p=g.getAttribute("position");
      for(let i=0;i<p.count;i++){const k=(i%97)%2?1:.975;p.setX(i,p.getX(i)*k);p.setZ(i,p.getZ(i)*k);}
      const f=g.toNonIndexed();f.computeVertexNormals();f.translate(x,y,0);
      return f;
    };
    return[
      turned([[high-1,cr],[high-.5,cr+.9],[high+4,cr+.95],[high+5,cr+.3],[high+7,cr-1.2],[high+8.2,cr-4.5],[high+8.6,3.4]],v(x,0,0),v(0,1,0)),
      knurl(high+1.8,3.6,cr+1.05),
      turned([[low-9,0],[low-9,4.2],[low-8,5.2],[low-6.6,cr-1.2],[low-5,cr+.4],[low+.6,cr+.95],[low+1.4,cr]],v(x,0,0),v(0,1,0)),
      knurl(low-2.2,3.6,cr+1.05),
    ];
  };
  mesh(always,cx.flatMap(caps),m.trim,"Valve caps");
  // Short knuckles join the casings to one another and to the loops.
  const knuckle=(a:V,b:V)=>rod(a,b,6.9,36);
  const flange=(x:number,dir:number)=>[LOW,LOW+26].map(y=>turned([[6.2,6.6],[6.9,8.1],[8.6,8.1],[10.4,7.4],[12.4,6.5]],v(x,y,ASIDE),v(dir,0,0),48));
  mesh(always,[knuckle(v(cx[0]+cr-1,0,0),v(cx[1]-cr+1,0,0)),knuckle(v(cx[1]+cr-1,0,0),v(cx[2]-cr+1,0,0)),
    ...flange(cx[0],-1),...flange(cx[2],1),...[LOW,LOW+26].map(y=>turned([[cr-1.4,6.6],[cr-.6,8],[cr+.6,8],[cr+2,7],[cr+3,6.5]],v(cx[1],y,0),v(0,0,1),48))],m.trim,"Knuckles");

  // --- Pistons, stems and finger buttons move together. The two holes that the solver opens are drawn in the wall.
  const moving=cx.map((x,i)=>{
    const g=new T.Group();g.position.set(x,0,0);g.name="Piston "+(i+1);root.add(g);
    const stem=turned([[70,cr-1.6],[71,3.1],[72,2.35],[BUTTON.rest-4.2,2.35],[BUTTON.rest-4,3.6]],v(),v(0,1,0),32);
    const cap=turned([[BUTTON.rest-4,3.6],[BUTTON.rest-3.6,BUTTON.radius-.7],[BUTTON.rest-2.9,BUTTON.radius],[BUTTON.rest-1.2,BUTTON.radius],[BUTTON.rest-.5,BUTTON.radius-.5],[BUTTON.rest-.35,BUTTON.radius-1.4]],v(),v(0,1,0),56);
    mesh(g,[stem,cap],m.trim,"Stem");
    const pearl=turned([[BUTTON.rest-.45,BUTTON.radius-1.3],[BUTTON.rest-.2,BUTTON.radius-1.6],[BUTTON.rest-.55,BUTTON.radius-4],[BUTTON.rest-.75,0]],v(),v(0,1,0),56);
    mesh(g,[pearl],m.pearl,"Pearl");
    mesh(g,[turned([[BUTTON.rest-6.2,0],[BUTTON.rest-6.2,5.4],[BUTTON.rest-4.1,5.4],[BUTTON.rest-4.1,0]],v(),v(0,1,0),32)],m.felt,"Felt");
    const barrel=new T.Group();g.add(barrel);barrel.name="Barrel";
    mesh(barrel,[turned([[-32,0],[-32,cr-1.6],[-31.6,cr-1.25],[69.6,cr-1.25],[70,cr-1.6]],v(),v(0,1,0),56)],m.piston,"Piston");
    const dark=new T.MeshStandardMaterial({color:0x140f0c,roughness:.8,polygonOffset:true,polygonOffsetFactor:-2,polygonOffsetUnits:-2});
    // Straight passage at the height of the tubes when up; the pair to the loop stands one stroke higher. Each mouth is bent round the
    // piston in steps of half a millimetre: wider triangles would cut below its surface.
    const mouths:T.BufferGeometry[]=[];
    for(const [y,turn] of [[0,0],[0,PI],[bore.stroke,0],[bore.stroke,PI],[bore.stroke+LOW,-PI/2],[bore.stroke+LOW+26,-PI/2]] as [number,number][]){
      const disc=new T.RingGeometry(0,bore.loops[i]![0]![1],48,12),p=disc.getAttribute("position"),n=disc.getAttribute("normal"),R=cr-1.2;
      for(let k=0;k<p.count;k++){const a=p.getX(k)/R;p.setXYZ(k,R*sin(a),p.getY(k),R*cos(a));n.setXYZ(k,sin(a),0,cos(a));}
      disc.rotateY(PI/2-turn);disc.translate(0,y,0);mouths.push(disc);
    }
    mesh(barrel,mouths,dark,"Ports");
    barrel.visible=false;
    return{group:g,barrel};
  });

  // --- What the hands use, and what ties the two long tubes together.
  const tube=(points:V[],r:number,closed=false,n=90)=>new T.TubeGeometry(new T.CatmullRomCurve3(points,closed),n,r,14,closed);
  const ring=(centre:V,normal:V,R:number,r:number)=>{
    const g=new T.TorusGeometry(R,r,16,72);
    g.applyQuaternion(new T.Quaternion().setFromUnitVectors(v(0,0,1),normal.clone().normalize()));g.translate(centre.x,centre.y,centre.z);
    return g;
  };
  /** A bent rod with round ends. */
  const hook=(points:V[],r:number)=>[tube(points,r),...[points[0]!,points.at(-1)!].map(p=>new T.SphereGeometry(r,14,10).translate(p.x,p.y,p.z))];
  const tip=cx[2]+6+(L.loops[2]!.length-PI*13)/2,loop=v(cx[2]+27,LOW+13,ASIDE-18.4),saddle=v(cx[0]-57,LOW+38.5,ASIDE-11.5);
  mesh(always,[
    // Ring for the left ring finger on the third slide. On the first, an open saddle for the thumb stands beside the bell's tube; it is
    // free, because this player never moves that slide.
    ring(loop,v(1,0,0),10.8,1.35),...[LOW,LOW+26].map(y=>{
      const p=v(loop.x,y,ASIDE),d=loop.clone().sub(p),far=d.length()-10.8;d.normalize();
      return rod(p.clone().addScaledVector(d,bore.loops[2]![0]![1]+.3),p.clone().addScaledVector(d,far),1.6);
    }),
    ...hook([[-11.5,17],[-11.5,9],[-8.3,2.4],[0,0],[8.3,2.4],[11.5,9],[11.5,17]].map(([x,y])=>saddle.clone().add(v(x,y,0))),1.5),
    tube([v(saddle.x,LOW+26,ASIDE-5.6),v(saddle.x,LOW+29,ASIDE-9.6),v(saddle.x,saddle.y,saddle.z)],1.9),
    // Hook for the right little finger, on the leadpipe ahead of the third valve.
    ...hook([v(cx[2]+17,lead.y+6.6,lead.z),v(cx[2]+20,lead.y+15,lead.z+1),v(cx[2]+30,lead.y+21,lead.z+2),v(cx[2]+41,lead.y+17.5,lead.z+3),v(cx[2]+44,lead.y+9.5,lead.z+3)],1.7),
  ],m.trim,"Finger rests");
  // A brace runs from the middle line of one tube towards that of the other, so that it meets both at right angles. Its ends reach
  // .35 mm into walls of .55 mm: less would leave a gap beside a round rod, and more would show inside the cut tube.
  type Pipe={at:V;out:(x:number)=>number};
  const pipe:Pipe={at:lead,out:x=>max(outer(x),6.2)},horn:Pipe={at:STEM,out:x=>outer(bore.total-(RIM-x))};
  const slide:Pipe={at:v(),out:x=>outer(L.slideBow+PI*lead.length()/2+L.slideBow-x)},back:Pipe={at:v(),out:x=>outer(L.outlet+REAR-x)};
  const between=(x:number,p:Pipe,q:Pipe,sunk:number)=>{
    const d=q.at.clone().sub(p.at).normalize();
    return{a:p.at.clone().addScaledVector(d,p.out(x)-sunk).setX(x),b:q.at.clone().addScaledVector(d,sunk-q.out(x)).setX(x)};
  };
  // A round foot bent to the tube it is soldered on: every point goes down with the wall under it, and the surface leans with it.
  const foot=(p:V,to:V,{out}:Pipe)=>{
    const d=to.clone().sub(p).normalize(),side=v(1,0,0).cross(d),g=turned([[-.3,4.6],[.1,4.6],[.55,4.2],[.9,2.6],[2.2,1.75]],p,d,48);
    const P=g.getAttribute("position"),N=g.getAttribute("normal"),q=v(),n=v();
    for(let i=0;i<P.count;i++){
      q.fromBufferAttribute(P,i);n.fromBufferAttribute(N,i);
      const y=q.clone().sub(p).dot(side),r=out(q.x),s=Math.sqrt(r*r-y*y),lean=n.dot(d);
      n.x-=lean*r*(out(q.x+.5)-out(q.x-.5))/s;n.addScaledVector(side,lean*y/s).normalize();q.addScaledVector(d,s-out(p.x));
      P.setXYZ(i,q.x,q.y,q.z);N.setXYZ(i,n.x,n.y,n.z);
    }
    return g;
  };
  const brace=(x:number)=>{
    const{a,b}=between(x,pipe,horn,0),mid=a.clone().lerp(b,.5);
    return{a,b,o:mesh(always,[rod(a,b,1.65),foot(a,b,pipe),foot(b,a,horn),turned([[-2.4,1.6],[-1.6,2.5],[0,2.9],[1.6,2.5],[2.4,1.6]],mid,b.clone().sub(a),28)],m.trim,"Brace")};
  };
  const stay=between(L.bellBow+42,back,horn,.35);
  const struts=[brace(152),brace(372),{...stay,o:mesh(always,[rod(stay.a,stay.b,1.6)],m.trim,"Brace")}];
  // The tuning slide's brace holds the maker's plate, the same on both faces. Decoration: the solve knows nothing of it.
  {
    const{a:low,b:high}=between(L.slideBow-60,slide,pipe,.35),up=high.clone().sub(low).normalize(),ahead=v(1,0,0);
    const plate=new T.Group(),face=makerPlate(),back=face.clone();back.rotation.y=PI;plate.add(face,back);plate.name="Maker's plate";
    for(const side of plate.children)side.scale.set(58,58,26);
    plate.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(ahead,up,ahead.clone().cross(up)));plate.position.copy(low).lerp(high,.5);
    // The enamel lies .001 above its silver bed, too little to keep the two apart from across the trumpet.
    plate.traverse(o=>{o.castShadow=o.receiveShadow=true;if(o instanceof T.Mesh&&(o.material as T.MeshStandardMaterial).map)o.position.z+=.004;});always.add(plate);
    mesh(always,[rod(low,plate.position.clone().addScaledVector(up,-9.6),1.6),rod(plate.position.clone().addScaledVector(up,9.6),high,1.6)],m.trim,"Slide brace");
  }
  // Water keys on the main and the third slide. A nipple on the outermost line of the bow lets the water out. A cork in a cup shuts it, on a
  // lever that turns on a pin between two posts behind the bow. `u` points from the bow's centre to the tube along which the lever lies.
  const spit=(centre:V,u:V,R:number,r:number,turn:number)=>{
    const side=v(1,0,0).cross(u),n=u.clone().multiplyScalar(cos(turn)).add(v(sin(turn),0,0)),hole=centre.clone().addScaledVector(n,R+r);
    const back=(x:number,h:number,s=0)=>centre.clone().addScaledVector(u,R+h).addScaledVector(side,s).add(v(-x,0,0));
    mesh(always,[
      turned([[-.5,2.3],[1.2,2.3],[2.2,2.2]],hole,n,32),turned([[2.9,2.7],[3,3.1],[4.2,3.1],[4.9,2.3],[5,0]],hole,n,32),
      ...hook([hole.clone().addScaledVector(n,4.6),back(5,9.7),back(17,9.3),back(25,9.6),back(31,10.6)],1.15),
      turned([[-.7,0],[-.7,2.6],[0,3.1],[.7,2.6],[.7,0]],back(31,10.8),u,32),
      rod(back(17,9.3,-3.8),back(17,9.3,3.8),.8,16),...[-2.5,2.5].map(s=>rod(back(17,Math.sqrt(r*r-s*s)-.4,s),back(17,10.4,s),.95,16)),
    ],m.trim,"Water key");
    mesh(always,[turned([[1.9,0],[1.9,2.6],[3.4,2.6]],hole,n,32)],m.cork,"Cork");
  };
  spit(lead.clone().multiplyScalar(.5).setX(L.slideBow),lead.clone().normalize().negate(),lead.length()/2,slide.out(L.slideBow),.33);
  spit(v(tip,LOW+13,ASIDE),v(0,-1,0),13,bore.loops[2]![0]![1]+WALL+.1,.5);

  // --- The maker's mark, laid 0.05 mm over the left flank of the flare.
  const mark=(()=>{
    const from=bore.total-118,to=bore.total-34,n=48,k=40,P:number[]=[],N:number[]=[],U:number[]=[],I:number[]=[];
    for(let i=0;i<=n;i++)for(let j=0;j<=k;j++){
      const s=from+(to-from)*i/n,p=air.place(s),r=outer(s)+.05,slope=(outer(s+.5)-outer(s-.5));
      const span=20/r,a=PI/2+span*(2*j/k-1),d=v(0,-cos(a),-sin(a)),w=p.at.clone().addScaledVector(d,r),o=d.clone().addScaledVector(p.along,-slope).normalize();
      P.push(w.x,w.y,w.z);N.push(o.x,o.y,o.z);U.push(1-i/n,j/k);
      if(i<n&&j<k){const q=i*(k+1)+j,l=q+k+1;I.push(q,l,q+1,q+1,l,l+1);}
    }
    const g=new T.BufferGeometry();
    g.setAttribute("position",new T.Float32BufferAttribute(P,3));g.setAttribute("normal",new T.Float32BufferAttribute(N,3));
    g.setAttribute("uv",new T.Float32BufferAttribute(U,2));g.setIndex(I);
    const metal=m.body.clone(),cut=engraving();metal.normalMap=cut.normal;metal.normalScale.set(1.2,1.2);metal.alphaMap=cut.alpha;metal.transparent=true;metal.depthWrite=false;
    metal.color.multiplyScalar(.34);metal.roughness=.5;metal.clearcoat=0;
    metal.polygonOffset=true;metal.polygonOffsetFactor=-2;metal.polygonOffsetUnits=-2;
    const o=new T.Mesh(g,metal);o.name="Maker's mark";o.receiveShadow=true;whole.add(o);
    return o;
  })();
  bells.push(mark);

  // --- The bell's own motion. The solved shell ends where the bow begins and rests there on the bow's spring: from there on the
  // movement fades evenly to the valves, as it does along a spring. A brace is held at the leadpipe and follows the bell at its other end.
  const soft=[...bells.map(o=>({o,strut:undefined as {a:V;b:V}|undefined})),...struts.map(({o,a,b})=>({o,strut:{a,b}}))].map(({o,strut})=>{
    const g=o.geometry,p=g.getAttribute("position") as T.BufferAttribute,n=g.getAttribute("normal") as T.BufferAttribute,s=g.getAttribute("station");
    const back=Float32Array.from({length:p.count},(_,i)=>max(0,s?bore.total-s.getX(i):RIM-p.getX(i)));
    return{o,strut,p,n,back,rest:Float32Array.from(p.array),facing:Float32Array.from(n.array),moved:false};
  });
  const flex=(move?:Flex)=>{
    const from=move?.from??[],last=from.length-1,reach=from[0]??0,free=bore.total-L.outlet-reach;
    // Slopes at the solver's places, so that the drawn metal bends without facets between them.
    const slope=(q:ArrayLike<number>)=>from.map((_,i)=>{const a=max(0,i-1),b=min(last,i+1);return(q[b]!-q[a]!)/(from[a]!-from[b]!);});
    const da=move?slope(move.along):[],dr=move?slope(move.out):[];
    const at=(q:ArrayLike<number>,d:readonly number[],i:number,t:number,h:number)=>{
      const u=1-t;return u*u*(1+2*t)*q[i]!+t*t*(3-2*t)*q[i+1]!+h*t*u*(u*d[i]!-t*d[i+1]!);
    };
    const find=(b:number)=>{let i=0,j=last;while(j-i>1){const k=(i+j)>>1;if(from[k]!>=b)i=k;else j=k;}return i;};
    for(const q of soft){
      if(!move&&!q.moved||move&&!q.o.parent!.visible)continue;
      const P=q.p.array,N=q.n.array,R=q.rest,F=q.facing;q.moved=!!move;q.p.needsUpdate=q.n.needsUpdate=true;
      if(!move){P.set(R);N.set(F);continue;}
      let seen=NaN,x=0,r=0,ex=0,er=0;
      const read=(b:number)=>{
        seen=b;
        if(b>reach){x=move.along[0]!*max(0,1-(b-reach)/free);r=ex=er=0;return;}
        const i=find(b),h=from[i]!-from[i+1]!,t=min(1,(from[i]!-b)/h);
        x=at(move.along,da,i,t,h);r=at(move.out,dr,i,t,h);ex=da[i]!*(1-t)+da[i+1]!*t;er=dr[i]!*(1-t)+dr[i+1]!*t;
      };
      if(q.strut){
        // A straight rod whose far end is carried along: it leans, and its surface leans with it.
        const{a,b}=q.strut,d=b.clone().sub(a),L2=d.lengthSq(),radial=v(0,b.y-STEM.y,b.z-STEM.z).normalize();
        read(RIM-b.x);const go=radial.multiplyScalar(r).add(v(x,0,0));
        for(let i=0;i<P.length;i+=3){
          const u=min(1,max(0,((R[i]!-a.x)*d.x+(R[i+1]!-a.y)*d.y+(R[i+2]!-a.z)*d.z)/L2)),k=(F[i]!*go.x+F[i+1]!*go.y+F[i+2]!*go.z)/L2;
          P[i]=R[i]!+u*go.x;P[i+1]=R[i+1]!+u*go.y;P[i+2]=R[i+2]!+u*go.z;
          const nx=F[i]!-k*d.x,ny=F[i+1]!-k*d.y,nz=F[i+2]!-k*d.z,l=1/hypot(nx,ny,nz);
          N[i]=nx*l;N[i+1]=ny*l;N[i+2]=nz*l;
        }
        continue;
      }
      for(let i=0,k=0;i<P.length;i+=3,k++){
        const b=q.back[k]!;if(b!==seen)read(b);
        const y=R[i+1]!-STEM.y,z=R[i+2]!-STEM.z,l=hypot(y,z)||1,ey=y/l,ez=z/l,wide=max(.2,1+ex);
        P[i]=R[i]!+x;P[i+1]=R[i+1]!+r*ey;P[i+2]=R[i+2]!+r*ez;
        const nx=F[i]!-er*(F[i+1]!*ey+F[i+2]!*ez),ny=wide*F[i+1]!,nz=wide*F[i+2]!,m=1/hypot(nx,ny,nz);
        N[i]=nx*m;N[i+1]=ny*m;N[i+2]=nz*m;
      }
    }
  };

  const colour=(o:T.Mesh,at:(s:number)=>T.Color)=>{
    const c=o.geometry.getAttribute("color") as T.BufferAttribute,s=o.geometry.getAttribute("station"),out=c.array;
    let last=NaN,q=at(0);
    for(let i=0;i<c.count;i++){
      const u=s.getX(i);
      if(u!==last){q=at(u);last=u;}
      out[3*i]=q.r;out[3*i+1]=q.g;out[3*i+2]=q.b;
    }
    c.needsUpdate=true;
  };
  const press=(down:readonly[number,number,number])=>moving.forEach((p,i)=>{p.group.position.y=-bore.stroke*down[i]!;});
  return{root,layout:L,bore,press,flex,
    cut(open){whole.visible=!open;half.visible=open;for(const p of moving)p.barrel.visible=open;},
    paint(chain,sides){lining.forEach(o=>colour(o,chain));loops.forEach((o,i)=>colour(o,sides[i]!));},
    buttons:cx.map(x=>v(x,BUTTON.rest-.5,0)),ring:loop,
    dispose(){
      const seen=new Set<T.Material>();
      root.traverse(o=>{if(o instanceof T.Mesh){o.geometry.dispose();seen.add(o.material as T.Material);}});
      for(const q of seen){const p=q as T.MeshPhysicalMaterial;p.map?.dispose();p.normalMap?.dispose();p.alphaMap?.dispose();q.dispose();}
    }};
}
export const mouth=()=>v(0,LEAD.y,LEAD.z);
export const spread=(a:V,b:V)=>hypot(a.x-b.x,a.y-b.y,a.z-b.z);
