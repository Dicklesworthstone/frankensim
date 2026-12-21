import * as T from "three";
import rig from "./toscaPalm.json" with {type:"json"};

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);

const dir=(a:V,b:V)=>b.clone().sub(a).normalize();
const shift=(a:V,b:V,t:number)=>a.clone().addScaledVector(b,t);
const cross=(a:V,b:V)=>v().crossVectors(a,b).normalize();
const clamp=T.MathUtils.clamp;
const X=v(1);
const color=(hex:number)=>new T.Color(hex);
// One cage from the forearm to the tips. Catmull-Clark shares the
// vertices at each web, including the saddle at the base of the thumb.
// Build the stencils once. Only positions change as the player moves.
type Faces=number[][];
function refine(count:number,faces:Faces){
  const weights:number[]=[],src:number[]=[],ends:number[]=[];
  const next:Faces=[],edges:number[][]=[],byPair=new Map<number,number>();
  const stars=Array.from({length:count},()=>[] as number[]);
  function add(index:number,weight:number){src.push(index);weights.push(weight);}
  function finish(){ends.push(src.length);}
  const first=count+faces.length;
  for(const [j,f] of faces.entries()){
    const loop=f.map((a,i)=>{
      const b=f[(i+1)%f.length]!;
      const key=Math.min(a,b)*count+Math.max(a,b);
      let id=byPair.get(key);
      if(id===undefined){
        id=edges.length;byPair.set(key,id);edges.push([a,b]);
      }
      edges[id]!.push(count+j);
      stars[a]!.push(b,count+j);
      return first+id;
    });
    f.forEach((a,i)=>next.push([a,loop[i]!,count+j,loop[(i+f.length-1)%f.length]!]));
  }
  for(const s of stars){
    const n=s.length/2;
    if(!n)throw Error("Disconnected skin vertex");
    add(ends.length,1-2/n);
    for(const j of s)add(j,1/(n*n));
    finish();
  }
  for(const f of faces){for(const i of f)add(i,1/f.length);finish();}
  for(const e of edges){
    if(e.length!==4)throw Error("Open hand seam");
    for(const j of e)add(j,.25);
    finish();
  }
  // Faces are evaluated first, then the stationary and edge stencils.
  const indices=new Uint32Array(src),w=new Float32Array(weights);
  const end=new Uint32Array(ends);
  function apply(input:Float32Array,output:Float32Array){
    for(let k=0;k<end.length;k++){
      const i=k<faces.length?k+count:k<first?k-faces.length:k;
      let x=0,y=0,z=0;
      for(let p=i?end[i-1]!:0;p<end[i]!;p++){
        const j=indices[p]!*3,buf=j<count*3?input:output;
        const scale=w[p]!;
        x+=scale*buf[j]!;y+=scale*buf[j+1]!;z+=scale*buf[j+2]!;
      }
      output[3*i]=x;output[3*i+1]=y;output[3*i+2]=z;
    }
  }
  return {next,apply,size:end.length*3};
}

// Texture coordinates in the unloaded skin. The small shear separates
// the thumb from the palm in the projection. Keep creases in material
// coordinates so a bend opens them without sliding along the finger.
const grain=4;
const texX=(x:number,z:number)=>grain*(x+.31*z+103);
const texY=(y:number,z:number)=>grain*(y-.08*z+73);
function dermis(){
  const w=704,h=1024,n=w*h;
  const height=new Float32Array(n),bytes=new Uint8Array(n*4),pigment=new Uint8Array(n*4);
  let state=1789;
  const rand=()=>(state=Math.imul(state,1664525)+1013904223>>>0)/4294967296;
  const dye=Float32Array.from({length:64*64},()=>rand()-.5);
  function field(x:number,y:number){
    const i=Math.floor(x),j=Math.floor(y),u=x-i,v=y-j;
    const s=(dx:number,dy:number)=>dye[(((j+dy)&63)<<6)+((i+dx)&63)]!;
    const f=u*u*(3-2*u),g=v*v*(3-2*v);
    return (1-g)*((1-f)*s(0,0)+f*s(1,0))+g*((1-f)*s(0,1)+f*s(1,1));
  }
  for(let j=0,k=0;j<h;j++)for(let i=0;i<w;i++,k++){
    const pore=rand()-.5,t=field(i/33,j/33)+.58*field(i/9,j/9)+.31*field(i/4,j/4);
    height[k]=.68*pore+.35*t;
    pigment[4*k]=240+10*t+6*pore;
    pigment[4*k+1]=Math.min(255,233+34*t+11*pore);
    pigment[4*k+2]=Math.min(255,232+28*t+9*pore);
    pigment[4*k+3]=255;
  }
  // A few interrupted transverse folds around each joint. Align each
  // fan to the extensor side of its own phalanx in the rest mesh.
  for(let id=6;id<rest.length;id++){
    const {anchor:p,along:t,back}=rest[id]!;
    const k=id%3,center=shift(p,back,k===0?9:7);
    const x=texX(center.x,center.z),y=texY(center.y,center.z);
    const a=Math.atan2(t.x+.31*t.z,t.y-.08*t.z);
    const c=Math.cos(a)/grain,s=Math.sin(a)/grain,r=[11,8,7][k]!;
    const lines=Array.from({length:k===1?6:4},(_,j)=>({
      offset:(j-(k===1?2.5:1.5))*1.25+.52*rand(),depth:.3+rand()*.67,
      curve:.054*(rand()-.62),slope:.23*(rand()-.5),phase:rand()*6
    }));
    const b=Math.ceil(grain*r*1.6);
    for(let j=Math.max(0,Math.floor(y)-b);j<Math.min(h,y+b);j++){
      for(let i=Math.max(0,Math.floor(x)-b);i<Math.min(w,x+b);i++){
        const u=(i-x)*c-(j-y)*s,v=(i-x)*s+(j-y)*c;
        const fade=Math.max(0,1-(u*u+v*v)/(r*r));
        if(!fade)continue;
        const idx=j*w+i;
        let groove=0;
        for(const line of lines){
          const d=v-line.offset-u*(line.slope+u*line.curve)-.16*Math.sin(u*1.3+line.phase);
          groove+=line.depth*Math.max(0,1-2.7*Math.abs(d));
        }
        height[idx]=height[idx]!-groove*fade*2.7;
        for(let ch=0;ch<3;ch++){
          const pos=4*idx+ch;
          pigment[pos]=pigment[pos]!-fade*((ch?24:5)+groove*56);
        }
      }
    }
  }
  for(let k=w;k<n-w;k++){
    bytes[4*k]=clamp(128+60*(height[k-1]!-height[k+1]!),0,255);
    bytes[4*k+1]=clamp(128+60*(height[k-w]!-height[k+w]!),0,255);
    bytes[4*k+2]=250;bytes[4*k+3]=255;
  }
  function wrap(data:Uint8Array<ArrayBuffer>){
    const map=new T.DataTexture(data,w,h);
    map.generateMipmaps=map.needsUpdate=true;
    map.magFilter=T.LinearFilter;map.minFilter=T.LinearMipmapLinearFilter;
    return map;
  }
  const material=new T.MeshStandardMaterial({vertexColors:true,roughness:.59,map:wrap(pigment),
    normalMap:wrap(bytes),normalScale:new T.Vector2(.36,.36)});
  return {material,w,h};
}

type Flanks={shift:number;minus:number;plus:number};
type RingFace={center:V;axis:V};
type FrontRing=RingFace & {rim:number;gap:number;bare?:boolean};
type ThumbSeat={ring:V;button:V;out:V;along:V;span:number;rise:number;rim:number;face:RingFace;gap:number};
export type Contact={center:V;normal:V;depth:number;bulge:number;id:number;flanks?:Flanks;thumb?:ThumbSeat;ring?:FrontRing;columns?:Float32Array};
export type Chain={bones:V[];width:V;radius:number;touch:Contact};
export const radii=[8.1,8.45,7.95,6.7,9.6] as const;
// The two index rolls are projections along the instrument axis.
// Each pair of extended touches faces the sides of the same cushion.
// Millimetres. Rest clearance and stop match Digit::step and STROKE.
export const indexBanks=[
  {digit:1,hole:16,roll:10,minus:20,plus:21},
  {digit:4,hole:8,roll:11,minus:17,plus:12}
] as const;
type Bank=typeof indexBanks[number];
const hover=1.4;
export const sideFace=(lift:number)=>radii[0]+hover+2.2*lift;
export function indexRoll(bank:Bank,player:Float32Array,lifts:Float32Array):Flanks{
  const k=12*bank.roll;
  const sign=(id:number)=>id===bank.minus?-1:1;
  const direction=T.MathUtils.lerp(sign(player[k+9]!),sign(player[k+8]!),player[k+10]!);
  const shift=direction*(hover+1000*player[k]!);
  return {shift,minus:sideFace(lifts[bank.minus-1]!)+shift,plus:sideFace(lifts[bank.plus-1]!)-shift};
}

// Closed ring centre line and wire thickness in instrument.mechanism.
export const wireRadius=1.04,wireOffset=1.35,closedCrest=1.5+wireRadius;
// One-based hole for each primary coordinate. Hole 11 has no ring.
export const primaryHoles=[18,16,14,11,8,6,5];
export function ringFace({arm,point}:{arm:T.Group;point:V}):RingFace{
  return {center:point.clone().applyQuaternion(arm.quaternion).add(arm.position),
    axis:v(0,0,1).applyQuaternion(arm.quaternion)};
}
export function registerTouch(offset:number,lift:number){
  const tip=v(140+offset,3,-20.6);
  return shift(tip,v(0,tip.y,tip.z).normalize(),-2.2*lift);
}

// A single thumb bridges two independently loaded surfaces. Reconstruct
// the roll from their relative heights, including compression of each
// cushion. Use the free gaps at the contact sites, not acoustic lift.
export function thumbRoll(hole:V,button:V,rim:number,player:Float32Array,face:RingFace):Contact{
  const out=v(0,hole.y,hole.z).normalize();
  const ring=shift(hole,out,closedCrest+1000*player[145]!);
  const gap=1000*player[235]!;
  const top=shift(button,out,2.2+gap);
  const along=top.clone().sub(ring),rise=along.dot(out);
  along.addScaledVector(out,-rise);
  const span=along.length();
  along.normalize();
  const thickness=(k:number)=>radii[4]-1000*(player[k+6]!+player[k+7]!);
  const a=thickness(0),b=thickness(9*12),depth=(a+b)*.5;
  const normal=shift(out,along,-(rise+b-a)/span).normalize();
  const center=ring.clone().lerp(top,.5).addScaledVector(normal,depth);
  return {center,normal,depth,bulge:500*(player[144]!+player[234]!),id:0,
    thumb:{ring,button,out,along,span,rise,rim,face,gap:1000*player[145]!}};
}

// The hinge lifts one side of the ring above the mean clearance.
// Stay outside its tilted crest, feathering beyond the outer edge.
function fitCrest(xyz:Float32Array,k:number,q:V,out:V,move:number,face:RingFace,wire:number){
  q.fromArray(xyz,k).addScaledVector(out,move).sub(face.center);
  const z=q.dot(face.axis);
  const radial=Math.sqrt(Math.max(0,q.lengthSq()-z*z));
  const edge=1-T.MathUtils.smoothstep(radial,wire+wireRadius,wire+2*wireRadius);
  const correction=edge*Math.max(0,wireRadius-z);
  xyz[k]=xyz[k]!+out.x*move+face.axis.x*correction;
  xyz[k+1]=xyz[k+1]!+out.y*move+face.axis.y*correction;
  xyz[k+2]=xyz[k+2]!+out.z*move+face.axis.z*correction;
}

// Local millimetres. The grasp already includes the mean clearance.
// Unwrap the eight edge samples clockwise from the bellward direction
// looking into the hole. Interpolate only the departure from the mean,
// tapering it to zero at the centre where no seat contact was measured.
function relief(columns:Float32Array|undefined,x:number,y:number,wire:number,gap:number){
  if(!columns || !x && !y)return 0;
  const a=Math.atan2(y,x)*4/Math.PI;
  const i=Math.floor(a),u=a-i;
  const lo=columns[3*(i&7)+2]!,hi=columns[3*((i+1)&7)+2]!;
  return (1000*(lo+u*(hi-lo))-gap)*Math.min(1,Math.sqrt(x*x+y*y)/wire);
}

// Project the palmar surface only. Hold the ring patch flat and round
// towards the lever. Apply the same boundary to skin and exposed pulp.
export function seatThumb(xyz:Float32Array,indices:number[],contact:Contact){
  const {ring,out,along,span,rise,rim,button,face}=contact.thumb!;
  const side=cross(out,along),q=v(),wire=rim+wireOffset;
  const gap=contact.thumb!.gap;
  const fit=1-T.MathUtils.smoothstep(gap,0,wire);
  for(const k of indices){
    q.fromArray(xyz,k).sub(ring);
    const u=q.dot(along),w=q.dot(side),h=q.dot(out);
    const d=Math.hypot(w,u-clamp(u,0,span));
    if(d>radii[4])continue;
    const blend=T.MathUtils.smoothstep(u,wire,span);
    const offset=relief(contact.columns,q.x,q.z*out.y-q.y*out.z,wire,gap);
    // A tangent to the 5 by 4.1 mm elliptical button at half height
    // bounds its curved shoulders even when the thumb rolls away.
    q.fromArray(xyz,k).sub(button);
    const rho2=(q.x/5)**2+((q.y*out.z-q.z*out.y)/4.1)**2;
    const key=rise+Math.min(0,.55-2.2*rho2);
    const target=Math.max(rise*blend+(1-blend)*fit*offset,key);
    // Fade out through the side walls in the rolling thumb's own frame.
    const palmar=-q.fromArray(xyz,k).sub(contact.center).dot(contact.normal);
    const weight=(1-T.MathUtils.smoothstep(d,wire,radii[4]))*
      T.MathUtils.smoothstep(palmar,0,.5*contact.depth)*
      (1-T.MathUtils.smoothstep(h-target,rim,contact.depth));
    fitCrest(xyz,k,q,out,(target-h)*weight,face,wire);
  }
}
// The fingertip approaches along the chimney axis. The ring pivots on
// a different axis and several rings can be held down by one bridge.
// Seat the pad sector by sector, then keep the high edge of
// the moving metal outside it. Both corrections leave the index's
// independent axial stroke intact.
export function seatRing(xyz:Float32Array,indices:number[],digit:Chain){
  const {center,depth,normal,ring}=digit.touch;
  if(!ring)return;
  const q=v(),wire=ring.rim+(ring.bare?0:wireOffset);
  // Fit the solver's contact patch progressively over the last ring
  // radius of approach. A single sector can touch before appreciable
  // compression of the whole pad.
  const fit=1-T.MathUtils.smoothstep(ring.gap,0,wire);
  for(const k of indices){
    q.fromArray(xyz,k).sub(center);
    const d=q.dot(normal);
    if(d>=0)continue;
    // Anchor the patch to the hole even as an index rolls sideways.
    const x=xyz[k]!-ring.center.x,y=q.z*normal.y-q.y*normal.z;
    const radius=Math.sqrt(x*x+y*y);
    if(radius>=wire+2*wireRadius)continue;
    const weight=fit*T.MathUtils.smoothstep(-d,0,.55*depth)*
      (1-T.MathUtils.smoothstep(radius,wire,wire+2*wireRadius));
    const offset=relief(digit.touch.columns,x,y,wire,ring.gap);
    const move=(offset-depth-d)*weight;
    if(ring.bare){
      // Hole 11 has a recessed ebonite seat and no moving wire.
      const dz=Math.max(move,-depth-d-ring.gap);
      xyz[k+1]=xyz[k+1]!+normal.y*dz;
      xyz[k+2]=xyz[k+2]!+normal.z*dz;
    }else fitCrest(xyz,k,q,normal,move,ring,wire);
  }
}

export type Palm={side:number;wrist:V;across:V;back:V;long:V;digits:Chain[]};

// Match the end of a rigid three-link chain to the cushion. For a given
// PIP bend the coupled DIP bend determines the length of the chord. Solve
// for that bend, then rotate the whole chain into its flexion plane.
export function grasp(left:boolean,offset:number,contacts:Contact[],player:Float32Array):Palm{
  const s=left?1:-1;
  const base=v((left?204:305)+offset,s*(left?71:65),13);
  const across=X.clone(),back=v(0,s,.35).normalize(),long=v(0,-.35*s,1).normalize();
  const wrist=shift(shift(base,long,-91),back,5);
  wrist.x+=left?1:4;
  const digits=contacts.map((touch,k)=>{
    const thumb=k===4;
    const root=thumb?shift(shift(shift(wrist,across,-22),long,33),back,-14):
      shift(shift(shift(base,across,[-27,-5,15,33][k]!),long,[0,4,1,-7][k]!),back,[-3,1,0,-6][k]!);
    const [a,b,c]=[[40,25,18],[43,27,19],[41,25,17],[33,20,15],[40,34,25]][k]!;
    const chord=dir(root,touch.center);
    const distal=touch.id<0?0:player[12*touch.id+5]!;
    const ratio=thumb?.49:clamp(.64+distal,.5,.8);
    const reach=root.distanceTo(touch.center);
    let lo=0,hi=thumb?1.45:1.91;
    for(let i=0;i<18;i++){
      const t=(lo+hi)*.5;
      const x=a!+b!*Math.cos(t)+c!*Math.cos((1+ratio)*t);
      const y=b!*Math.sin(t)+c!*Math.sin((1+ratio)*t);
      if(x*x+y*y>reach*reach)lo=t;else hi=t;
    }
    const arch=thumb?v(-.86,-.27*s,-1):v((k-1)*.064,.14*s,1);
    arch.addScaledVector(chord,-arch.dot(chord)).normalize();
    const width=cross(arch,chord).multiplyScalar(s);
    const t=lo;
    const angle=Math.atan2(b!*Math.sin(t)+c!*Math.sin((1+ratio)*t),
      a!+b!*Math.cos(t)+c!*Math.cos((1+ratio)*t));
    const step=(at:V,d:number,u:number)=>shift(shift(at,chord,d*Math.cos(u)),arch,d*Math.sin(u));
    const pip=step(root,a!,angle),dip=step(pip,b!,angle-t);
    const end=step(dip,c!,angle-t*(1+ratio));
    return {bones:[root,pip,dip,end],width,radius:radii[k]!,touch};
  });
  return {side:s,wrist,across,back,long,digits};
}

// Rest coordinates in the CC0 MakeHuman hand use +x toward the little
// finger, +y along the palm and +z toward the back. See performer.md.
// Each record contains x, y, z, sRGB, then (bone, weight) pairs.
// Rotate the cross-section without stretching it along either short
// axis. The longitudinal scale fits the performer's segment lengths.
const rest=rig.bind.map(([p,q],i)=>{
  const anchor=v().fromArray(p!),end=v().fromArray(q!);
  const along=dir(anchor,end);
  // The thumbnail faces radially, almost at right angles to the others.
  const width=cross(along,i>=18?v(-1,0,.23):v(0,0,1));
  return {anchor,along,width,back:cross(width,along),length:end.distanceTo(anchor)};
});
const count=rig.vertices.length;
const limb=(palm:Palm,x:number,y:number,z:number)=>palm.wrist.clone()
  .addScaledVector(palm.across,x).addScaledVector(palm.long,y).addScaledVector(palm.back,z);
export function carpus(palm:Palm,j:number){
  // The mesh rig pairs its metacarpals at two common skin anchors.
  // Fan them from separate seats along the distal carpal row instead.
  const {anchor}=rest[j+2]!;
  return limb(palm,[-13,-2,9,19][j]!,anchor.y,anchor.z);
}

function skeleton(){
  const matrices=rest.map(()=>new T.Matrix4());
  const src=new T.Matrix4(),dst=new T.Matrix4();
  function bone(i:number,a:V,b:V,width:V,side:number,scale:number,tip=0){
    const basis=rest[i]!,axis=dir(a,b);
    const normal=cross(axis,width).multiplyScalar(side);
    const length=(a.distanceTo(b)+tip)/basis.length;
    const across=cross(normal,axis).multiplyScalar(side*scale);
    src.makeBasis(basis.width,basis.along,basis.back).transpose();
    dst.makeBasis(across,axis.multiplyScalar(length),normal.multiplyScalar(scale));
    const transform=matrices[i]!.multiplyMatrices(dst,src);
    const shift=basis.anchor.clone().applyMatrix4(transform);
    transform.setPosition(a.clone().sub(shift));
  }
  return (palm:Palm)=>{
    const {long,wrist,back,across,side,digits}=palm;
    // Two wrist bones, four metacarpals, three links per digit. The
    // thumb has a separate opposition axis at its metacarpal base.
    matrices[0]!.makeBasis(across,long,back).setPosition(wrist);
    matrices[1]!.copy(matrices[0]!);
    for(let j=0;j<4;j++)bone(2+j,carpus(palm,j),digits[j]!.bones[0]!,across,side,1);
    for(const [j,d] of digits.entries()){
      for(let i=0;i<3;i++){
        const size=i===2?[1.15,1.19,1.16,1.11,1.16][j]!:j===4?1.06:i===0?1.1:1.075;
        bone(6+3*j+i,d.bones[i]!,d.bones[i+1]!,d.width,side,size,i===2?d.radius:0);
      }
    }
    return matrices;
  };
}

// Flex the forearm below the carpus. Its local y axis points from the
// elbow to the hand. The same frame carries the sleeve and the cutaway.
export function forearm(palm:Palm){
  const {wrist,back,long,across,side}=palm;
  const y=long.clone().multiplyScalar(.76).addScaledVector(back,-.65)
    .addScaledVector(across,side*.23).normalize();
  const x=shift(across,y,-across.dot(y)).normalize();
  const z=cross(x,y).multiplyScalar(-side);
  return new T.Matrix4().makeBasis(x,y,z).setPosition(shift(wrist,back,-7));
}

// Tailored cuff around the oval wrist, continuing into a folded coat
// sleeve. The forearm cut is hidden inside the coat even viewed end-on.
function tailoring(){
  const ivory=0xe9e2d9,ink=0x222434;
  const cloth=new T.MeshStandardMaterial({vertexColors:true,roughness:.85,transparent:true});
  const points:number[]=[],rgb:number[]=[],index:number[]=[];
  const n=64;
  function section(rows:number[][],hex:number){
    const tint=color(hex);
    for(const [i,row] of rows.entries()){
      const [d=0,w=0,h=0,shade=1]=row;
      for(let j=0;j<n;j++){
        const a=j*2*Math.PI/n;
        const fold=hex===ink?Math.min(1,(d-26)/44)*
          (1.6*Math.sin(a*6+d*.021)+.8*Math.sin(a*11-d*.026)):0;
        const k=points.length/3,l=j===n-1?k-n+1:k+1;
        points.push((w+fold)*Math.cos(a),-d+.045*w*Math.cos(a),(h+fold)*Math.sin(a)-.19*d);
        const alpha=1-T.MathUtils.smoothstep(d,68,218);
        rgb.push(tint.r*shade,tint.g*shade,tint.b*shade,alpha);
        if(i)index.push(k-n,l-n,k,k,l-n,l);
      }
    }
  }
  section([[17,21,16,.27],[14,27,22,.72],[14,28,23],[15,28.4,23.4],
    [16,28.4,23.4,.8],[16.5,28.4,23.4],[25,29,24],[31,30,25,.71],[56,31,26,.4]],ivory);
  const coat=[[40,28,24,.35],[31,32,28,.55],[30,34,30,1.5],[31,35,31],[34,35,31,.7],
    [35,35,31],[48,36,32],[60,37,33]];
  for(let d=68;d<=224;d+=8){
    const r=36+.04*d+1.45*Math.sin(.084*d);
    coat.push([d,r,r-3]);
  }
  section(coat,ink);
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(points,3));
  g.setAttribute("color",new T.Float32BufferAttribute(rgb,4));
  g.setIndex(index);g.computeVertexNormals();
  const sleeve=new T.Mesh(g,cloth);
  sleeve.receiveShadow=true;
  sleeve.layers.set(1);
  return [sleeve,sleeve.clone()];
}

// Fit the *subdivided* pad to the contact plane. A constraint applied
// only to the coarse cage leaves a visible gap after smoothing. Work
// in normal and tangent coordinates so a roll can change the plane.
function cushion(xyz:Float32Array,indices:number[],digit:Chain){
  if(digit.touch.thumb)return seatThumb(xyz,indices,digit.touch);
  const {center:c,normal:n,depth,bulge,flanks}=digit.touch;
  const radius=digit.radius;
  let low=Infinity;
  for(const k of indices){
    const x=xyz[k]!-c.x,y=xyz[k+1]!-c.y,z=xyz[k+2]!-c.z;
    const d=x*n.x+y*n.y+z*n.z;
    if(x*x+y*y+z*z-d*d<.2*radius*radius)low=Math.min(low,d);
  }
  if(!Number.isFinite(low))return;
  const adjust=clamp(-depth-low,-4,4);
  const patch=clamp((radius-depth)/radius,0,.4);
  for(const k of indices){
    const x=xyz[k]!-c.x,y=xyz[k+1]!-c.y,z=xyz[k+2]!-c.z;
    const d=x*n.x+y*n.y+z*n.z;
    const r2=(x*x+y*y+z*z-d*d)/(radius*radius);
    const blend=clamp((1.8-r2)/1.6,0,1)*clamp(-d*2/radius,0,1);
    const push=Math.max(-depth-d,(adjust-radius*patch*clamp(1-r2/.57,0,1))*blend);
    const wide=blend*bulge/radius;
    xyz[k]=xyz[k]!+wide*(x-d*n.x)+push*n.x;
    xyz[k+1]=xyz[k+1]!+wide*(y-d*n.y)+push*n.y;
    xyz[k+2]=xyz[k+2]!+wide*(z-d*n.z)+push*n.z;
  }
  if(!flanks)return;
  // Seat the lateral skin independently of the tone-hole surface.
  // The shaft direction is orthogonal to the radial hole normal, so
  // this fit cannot lift a loaded pad off its primary ring.
  let minus=0,plus=0;
  for(const k of indices){
    const y=xyz[k+1]!-c.y,z=xyz[k+2]!-c.z;
    if(y*y+z*z>.22*radius*radius)continue;
    const x=xyz[k]!-c.x;
    minus=Math.max(minus,-x);plus=Math.max(plus,x);
  }
  for(const k of indices){
    const x=xyz[k]!-c.x,y=xyz[k+1]!-c.y,z=xyz[k+2]!-c.z;
    const span=x<0?minus:plus,limit=x<0?flanks.minus:flanks.plus;
    const r2=(y*y+z*z)/(radius*radius);
    const w=1-T.MathUtils.smoothstep(r2,.22,1.65);
    const reach=Math.abs(x)*(1+w*(radius/Math.max(1,span)-1));
    xyz[k]=c.x+Math.sign(x)*Math.min(reach,limit+Math.max(0,r2-1)*radius);
  }
}

// Build both mirrored hand topologies once. A nail uses the same vertices
// as its surrounding cuticle but has a different finish. There is only
// one surface at their boundary, so they cannot separate or z-fight.
export function tissue(group:T.Group,fine=true){
  const {material,w,h}=dermis();
  const mesh=new T.Mesh(new T.BufferGeometry(),material);
  mesh.name="Hand skin";
  const nails=new T.Mesh(new T.BufferGeometry(),new T.MeshStandardMaterial({
    vertexColors:true,roughness:.31
  }));
  for(const m of [mesh,nails]){
    m.frustumCulled=false;m.layers.set(1);
    m.castShadow=m.receiveShadow=true;group.add(m);
  }
  const sleeves=tailoring();
  group.add(...sleeves);
  const faces=rig.faces.concat(rig.faces.map(face=>face.slice().reverse()));
  for(let j=rig.faces.length;j<faces.length;j++){
    const f=faces[j]!;
    for(let i=0;i<f.length;i++)f[i]=f[i]!+count;
  }
  const nailSet=new Set(rig.nails);
  const a=refine(2*count,faces),b=fine?refine(a.size/3,a.next):a;
  const temp=new Float32Array(fine?a.size:0);
  function subdivide(src:Float32Array,dst:Float32Array){
    if(fine){a.apply(src,temp);b.apply(temp,dst);}
    else a.apply(src,dst);
  }
  const points=new Float32Array(6*count),xyz=new Float32Array(b.size);
  const paint=new Float32Array(points.length),rgb=new Float32Array(xyz.length);
  const tint=new T.Color(),distal=Array.from({length:10},()=>[] as number[]);
  const markers=new Float32Array(points.length);
  for(const [i,p] of rig.vertices.entries()){
    tint.setHex(p[3]!);
    for(let k=4;k<p.length;k+=2){
      const id=p[k]!;
      if(id>=8&&(id-8)%3===0){
        for(const side of [0,1]){
          const j=3*(i+side*count);
          markers[j]=p[k+1]!;
          markers[j+1]=p[k+1]!*((id-8)/3+5*side);
        }
      }
    }
    tint.toArray(paint,3*i);tint.toArray(paint,3*(i+count));
    points.set(p.slice(0,3),3*i);points.set(p.slice(0,3),3*(i+count));
  }
  // Carry the distal weights to the limit mesh once for pad contact.
  subdivide(markers,xyz);
  for(let i=0;i<xyz.length;i+=3)if(xyz[i]!>.4)
    distal[Math.round(xyz[i+1]!/xyz[i]!)]!.push(i);
  subdivide(paint,rgb);subdivide(points,xyz);
  const skin:number[]=[],plates:number[]=[],mapping=new Map<number,number>();
  const ids:number[]=[];
  let cursor=0;
  for(const [i,face] of faces.entries()){
    const nail=nailSet.has(i%rig.faces.length);
    const end=cursor+face.length*(fine?4:1);
    for(;cursor<end;cursor++){
      const f=b.next[cursor]!;
      for(const j of [0,1,2,0,2,3]){
        const n=f[j]!;
        ids.push(n);
        if(nail){
          if(!mapping.has(n))mapping.set(n,mapping.size);
          plates.push(mapping.get(n)!);
        }else skin.push(n);
      }
    }
  }
  // The free edge can come close to the raised ring as the thumb
  // turns. Keep the plate and the shared cuticle on the distal bone.
  distal[4]=distal[4]!.filter(k=>!mapping.has(k/3));
  const geom=mesh.geometry;
  const position=new T.BufferAttribute(xyz,3).setUsage(T.DynamicDrawUsage);
  geom.setAttribute("position",position);
  geom.setIndex(skin);nails.geometry.setIndex(plates);
  const uv=new Float32Array(xyz.length*2/3);
  for(let i=0;i<xyz.length;i+=3){
    const off=i/3*2;
    uv[off]=texX(xyz[i]!,xyz[i+2]!)/w;
    uv[off+1]=texY(xyz[i+1]!,xyz[i+2]!)/h;
  }
  geom.setAttribute("uv",new T.BufferAttribute(uv,2));
  geom.setAttribute("color",new T.BufferAttribute(rgb,3));
  const platePos=new T.BufferAttribute(new Float32Array(mapping.size*3),3).setUsage(T.DynamicDrawUsage);
  const plateNormals=new T.BufferAttribute(new Float32Array(mapping.size*3),3).setUsage(T.DynamicDrawUsage);
  const pink=new T.BufferAttribute(new Float32Array(mapping.size*3),3);
  nails.geometry.setAttribute("position",platePos);
  nails.geometry.setAttribute("normal",plateNormals);
  nails.geometry.setAttribute("color",pink);
  // Measure along the actual plate. The pale free edge follows the
  // rounded tip independently of nail length or lighting.
  const ends=[8,11,14,17,20].map(i=>({...rest[i]!,min:Infinity,max:-Infinity}));
  const pt=v();
  const beds=Array.from(mapping,([i,k])=>{
    pt.fromArray(xyz,3*i);
    const bed=ends.reduce((best,b)=>pt.distanceToSquared(b.anchor)<pt.distanceToSquared(best.anchor)?b:best);
    const d=pt.sub(bed.anchor).dot(bed.along);
    bed.min=Math.min(bed.min,d);bed.max=Math.max(bed.max,d);
    return {i,k,bed,d};
  });
  const ivory=color(0xffe9d4),rose=color(0xf7aa9e);
  for(const {i,k,bed,d} of beds){
    const t=(d-bed.min)/(bed.max-bed.min);
    const c=tint.fromArray(rgb,3*i).lerp(rose,.48);
    c.lerp(ivory,clamp((t-.86)*7,0,.77)+clamp((.19-t)*2,0,.36));
    pink.setXYZ(k,c.r,c.g,c.b);
  }
  const indices=new Uint32Array(ids),normals=new Float32Array(b.size);
  const normal=new T.BufferAttribute(normals,3).setUsage(T.DynamicDrawUsage);
  geom.setAttribute("normal",normal);
  // Area-weighted normals on a fixed triangle list. Accumulate straight
  // into the upload buffer without vector round trips per triangle.
  function smooth(){
    normals.fill(0);
    for(let i=0;i<indices.length;i+=3){
      const a=3*indices[i]!,b=3*indices[i+1]!,c=3*indices[i+2]!;
      const dx=xyz[b]!-xyz[a]!,dy=xyz[b+1]!-xyz[a+1]!,dz=xyz[b+2]!-xyz[a+2]!;
      const u=xyz[c]!-xyz[a]!,v=xyz[c+1]!-xyz[a+1]!,w=xyz[c+2]!-xyz[a+2]!;
      const x=dy*w-dz*v,y=dz*u-dx*w,z=dx*v-dy*u;
      for(let j=0;j<3;j++){
        const k=j===0?a:j===1?b:c;
        normals[k]=normals[k]!+x;normals[k+1]=normals[k+1]!+y;normals[k+2]=normals[k+2]!+z;
      }
    }
    for(let i=0;i<normals.length;i+=3){
      const x=normals[i]!,y=normals[i+1]!,z=normals[i+2]!,d=1/(Math.sqrt(x*x+y*y+z*z)||1);
      normals[i]=x*d;normals[i+1]=y*d;normals[i+2]=z*d;
    }
    normal.needsUpdate=true;
  }
  const bind=skeleton();
  const fingers:Chain[]=[];
  const local=v();
  function hand(palm:Palm){
    const transforms=bind(palm);
    const side=palm.side===1?0:1,start=side*3*count;
    const frame=forearm(palm);
    const sleeve=sleeves[side]!;
    if(sleeve.matrixAutoUpdate){
      sleeve.matrix.copy(frame).scale(v(-palm.side,1,1));
      sleeve.matrixAutoUpdate=false;sleeve.matrixWorldNeedsUpdate=true;
    }
    for(let i=0;i<count;i++){
      const p=rig.vertices[i]!,x=p[0]!,y=p[1]!,z=p[2]!;
      let dx=0,dy=0,dz=0;
      for(let j=4;j<p.length;j+=2){
        const m=transforms[p[j]!]!.elements,u=p[j+1]!;
        dx+=u*(m[0]*x+m[4]*y+m[8]*z+m[12]);
        dy+=u*(m[1]*x+m[5]*y+m[9]*z+m[13]);
        dz+=u*(m[2]*x+m[6]*y+m[10]*z+m[14]);
      }
      if(y<8){
        local.set(x,y,z+7).applyMatrix4(frame);
        const u=clamp((8-y)/22,0,1),t=u*u*(3-2*u);
        dx+=(local.x-dx)*t;dy+=(local.y-dy)*t;dz+=(local.z-dz)*t;
      }
      const k=start+3*i;
      points[k]=dx;points[k+1]=dy;points[k+2]=dz;
    }
    for(let j=0;j<5;j++)fingers[side*5+j]=palm.digits[j]!;
  }
  function update(enabled:boolean){
    mesh.visible=nails.visible=enabled;
    for(const sleeve of sleeves)sleeve.visible=enabled;
    if(!enabled)return;
    subdivide(points,xyz);
    for(const [i,d] of fingers.entries()){
      cushion(xyz,distal[i]!,d);
      if(d.touch.ring)seatRing(xyz,distal[i]!,d);
    }
    position.needsUpdate=true;smooth();
    for(const [i,k] of mapping){
      platePos.copyAt(k,position,i);plateNormals.copyAt(k,normal,i);
    }
    platePos.needsUpdate=plateNormals.needsUpdate=true;
  }
  return {hand,update};
}
