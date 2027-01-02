// A kinematic portrait in the same frame as the two arms. The form is
// illustrative. No head or fabric dynamics enter a contact force.
import * as T from "three";
import {Surface} from "../celloHands";
import {packedNormals} from "../packedNormals";
import {thinHair,type Scalp} from "./hairline";
import {shortHairs} from "./shortHairs";
import {fold as ridge} from "./wornTrouser";
import study from "../../../../data/anatomy/human/study-head.tsv?raw";

const V=T.Vector3;
type Vec=T.Vector3;
const {sin,cos,exp,hypot,atan2,PI,abs}=Math;
const {smoothstep:step,lerp}=T.MathUtils;

export type Seat={
  left:Vec;right:Vec;up:Vec;
  jaw:Vec;crown:Vec;look:Vec;
  bearing:{point:Vec;normal:Vec};
  /** An upright player's coat hangs straight, is lit to its hem, and ends this far above the shoulders' level [mm, negative].
   *  Without it the coat leans over a raised knee and is lost in the shade of an instrument. */
  hem?:number;
  /** Where the collar sits, towards the player's right [mm]. By default it leans 29 mm towards a raised left shoulder. */
  throat?:number;
  /** A collar that follows a head carried to one side: how far it runs towards the player's right per mm of height,
   *  and how much lower its front edge lies than its back [mm]. The head then turns on that collar, the bow tie lies
   *  on the shirt and the back of the coat hangs from the shoulder blades. By default the collar stands straight and level. */
  collar?:{lean:number;drop:number};
  /** Where the drawn column of the neck ends in the frame of the head [mm behind and above its origin]. By default at the skull.
   *  A head that is opened shows its own first vertebrae and takes the column up below them. */
  column?:[number,number];
  /** Let the hair begin flat and sparse on the skin. By default it ends in the thick lip of the sculpture. */
  hairline?:boolean;
  /** Finish the head for a close view: colour both lips and, with `hairline`, draw single short hairs along the edge
   *  of the hair, in the brows and on the eyelids. */
  closeUp?:boolean;
  /** Lay the coat in the folds of a player who sits with both arms forward. By default it hangs almost smooth. */
  worn?:boolean;
  /** The same fixed portrait, prepared away from the animation thread. */
  portrait?:ReturnType<typeof castPortrait>;
};
type Shoulders={left:{shoulder:Vec;elbow:Vec};right:{shoulder:Vec;elbow:Vec}};

type Values=number[]|Float32Array;
function surface(parent:T.Group,name:string,p:Values,c:Values,faces:number[]|Uint32Array|Uint16Array,roughness:number,normals?:Values){
  const g=new T.BufferGeometry();
  const attribute=(a:Values)=>new T.BufferAttribute(Array.isArray(a)?Float32Array.from(a):a,3);
  g.setAttribute("position",attribute(p));
  g.setAttribute("color",attribute(c));
  g.setIndex(Array.isArray(faces)?faces:new T.BufferAttribute(faces,1));
  if(normals)g.setAttribute("normal",attribute(normals));
  const refresh=normals?undefined:packedNormals(g);
  refresh?.();
  const m=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness,side:T.DoubleSide}));
  m.castShadow=m.receiveShadow=true;
  m.name=name;
  parent.add(m);
  return {mesh:m,refresh};
}

const WAIST=60;
/** Sideways run of the collar at a height above the shoulders [mm]. */
export const run=(z:number,lean=0)=>lean*Math.max(0,z-WAIST);

const SKIN=new T.Color(0xcd967c),LIP=new T.Color(0xa9665a);
/** Half the width of the mouth, and the heights of the upper and lower borders of the lips from the middle outwards, read
 *  where the profile of the sculpture turns out of the skin around them [mm, in its own frame]. */
const MOUTH=28,UPPER=[198.3,199.5,198.7,196.6,193.7,189.4],LOWER=[180.8,180.9,181.4,182.7,185.2,188.8];
/** The scan has red paint under its lower lip only. Take that off, and colour both lips as far as their own borders. */
function paintLips(color:T.Color,x:number,y:number,z:number){
  const out=Math.abs(x)/MOUTH;
  if(out>1.15||y>-100||z<174||z>206)return;
  const paint=step(color.r/Math.max(1e-4,color.g),2.6,4.2);
  // The sculpted shade in the parting of the lips stays.
  const shade=lerp(Math.min(1,color.r/SKIN.r),.55+.45*step(189-z,.4,3.2),paint);
  color.lerp(new T.Color().copy(SKIN),paint);
  const k=Math.min(4.999,5*out),i=Math.floor(k),border=(h:number[])=>lerp(h[i]!,h[i+1]!,k-i);
  const inside=step(border(UPPER)-z,-1,1.4)*step(z-border(LOWER),-1,1.4)*(1-step(out,.93,1.08));
  color.lerp(LIP.clone().multiplyScalar(shade*(z>189?.92:1)),inside);
}

const chin=new V(.021,-.112,.151);
function orientation({crown,look}:Seat){
  // Local left, posterior, superior. Fit the jaw patch, then rotate
  // about that point rather than about the centre of the head.
  const up=crown.clone().normalize(),left=up.clone().cross(look).normalize();
  const back=up.clone().cross(left);
  return new T.Matrix4().makeBasis(left,back,up);
}

/** Send the source once from the owning page. Worker builds can discard
 * the inline study and need neither a second fetch nor the scene graph. */
export function portraitInput(seat:Seat){
  const {jaw,throat,collar,hairline,closeUp}=seat;
  const {right,front,up,origin}=shoulders(seat);
  const frame=new T.Matrix4().makeBasis(right,front,up).setPosition(origin);
  return {source:study,jaw:jaw.toArray(),rotation:orientation(seat).toArray(),
    frame:frame.toArray(),throat,collar,hairline,closeUp};
}

/** Pure geometry, shared by the synchronous and background paths. */
export function castPortrait(input:ReturnType<typeof portraitInput>){
  const {source,throat=-29,collar,hairline,closeUp}=input;
  const jaw=new V().fromArray(input.jaw),frame=new T.Matrix4().fromArray(input.frame);
  const rotation=new T.Matrix4().fromArray(input.rotation),up=new V().setFromMatrixColumn(rotation,2);
  const rows=source.trimEnd().split("\n");
  const cells:string[][]=[],data=(i:number)=>cells[i]??=rows[i]!.split("\t");
  const start=rows.findIndex(r=>r.startsWith("vertices\t"))+1;
  const end=start+Number(data(start-1)[1]);
  const p:number[]=[],c:number[]=[],faces:number[]=[],wash:number[]=[];
  const color=new T.Color();
  const neckFrame=frame.clone().invert(),point=new V();
  for(let i=start;i<end;i++){
    const [x,y,z,rgb]=data(i);
    const h=Number(z)*.0001;
    point.set(Number(x)*.0001,Number(y)*.0001,h).sub(chin).applyMatrix4(rotation).add(jaw);
    // Bend the lower neck into the collar, leaving the jaw fixed.
    if(h<.166){
      const t=(1-step(h,.108,.166))*step(Number(y),-880,-640);
      point.applyMatrix4(neckFrame);
      const z=lerp(point.z,.096+(h-.093)*1.53,t),middle=.001*(throat+run(1000*z,collar?.lean));
      const a=Math.atan2(point.x-middle-.003,point.y+.009);
      point.x=lerp(point.x,middle+.053*sin(a),t);
      // A collar that slopes to the front stands off the nape.
      point.y=lerp(point.y,.008+(collar&&cos(a)<0?.045:.054)*cos(a),t);
      point.z=z;
      point.applyMatrix4(frame);
    }
    point.toArray(p,p.length);
    color.setHex(parseInt(rgb!,16));
    if(closeUp)paintLips(color,.1*Number(x),.1*Number(y),.1*Number(z));
    color.toArray(c,c.length);
    // Trim the neutral cast where the neck opens to the muscle layer.
    // Keep the underside of the jaw over the chin rest.
    const ink=.19+.81*color.r;
    const edge=step(h,.13,.185);
    wash.push(.51*ink,.52*ink,.46*ink,edge);
  }
  for(let i=end+1;i<rows.length;i++){
    const f=data(i);
    faces.push(Number(f[0]),Number(f[1]),Number(f[2]));
  }
  // The cast of the neck ends above the foot of the collar, and in front its cut edge showed. Draw that edge down inside.
  const foot=(i:number)=>Number(data(start+i)[2])<1100,sides=new Map<string,number>();
  for(let k=0;k<faces.length;k+=3)for(let s=0;s<3;s++){
    const i=faces[k+s]!,j=faces[k+(s+1)%3]!;
    if(!foot(i)||!foot(j))continue;
    const e=Math.min(i,j)+","+Math.max(i,j);
    sides.set(e,(sides.get(e)??0)+1);
  }
  const rim=new Set([...sides].filter(([,n])=>n===1).flatMap(([e])=>e.split(",").map(Number)));
  if(collar)lower(rim);
  else for(const i of rim){
    point.fromArray(p,3*i).applyMatrix4(neckFrame);
    point.z=Math.min(point.z,.074);
    point.applyMatrix4(frame).toArray(p,3*i);
  }
  // A collar that slopes shows more of the throat. Stretch the skin down evenly all round,
  // each height by the cut's own height on that side, so that nothing folds over above the cloth.
  function lower(rim:Set<number>){
    const high=.135,cast=(i:number)=>Number(data(start+i)[2])*.0001;
    const side=(i:number)=>{
      point.fromArray(p,3*i).applyMatrix4(neckFrame);
      return Math.atan2(point.x-.001*(throat+run(1000*point.z,collar!.lean)),point.y-.008);
    };
    const cut=[...rim].map(i=>{const a=side(i);return {a,z:point.z,h:cast(i)}}).sort((m,n)=>m.a-n.a);
    const turn=2*Math.PI,first=cut[0]!,last=cut.at(-1)!;
    cut.unshift({...last,a:last.a-turn});cut.push({...first,a:first.a+turn});
    for(let i=0;i<end-start;i++){
      const h=cast(i);
      if(h>=high)continue;
      const a=side(i),k=Math.max(1,cut.findIndex(q=>q.a>=a)),m=cut[k-1]!,n=cut[k]!;
      const f=(a-m.a)/Math.max(1e-9,n.a-m.a),z=point.z;
      point.z-=(lerp(m.z,n.z,f)-.074)*(1-step(h,lerp(m.h,n.h,f),high));
      point.x+=.001*(run(1000*point.z,collar!.lean)-run(1000*z,collar!.lean));
      point.applyMatrix4(frame).toArray(p,3*i);
    }
  }
  if(collar)settle();
  // Drawn down so far, some of the long triangles of the neck turn over and leave a crease. Even the skin out between its
  // neighbours. After the first eight passes every second one goes back, or the neck would lose girth (Taubin, SIGGRAPH 1995).
  function settle(){
    const next=new Map<number,Set<number>>(),edge=new Map<number,Set<number>>(),share=new Map<number,number>(),work=[...rim];
    const reach=Float64Array.from({length:end-start},(_,i)=>1-step(Number(data(start+i)[2])*.0001,.13,.15));
    for(let k=0;k<faces.length;k+=3)if(reach[faces[k]!]!>0||reach[faces[k+1]!]!>0||reach[faces[k+2]!]!>0)for(let s=0;s<3;s++){
      const i=faces[k+s]!,near=next.get(i)??new Set<number>();
      next.set(i,near.add(faces[k+(s+1)%3]!).add(faces[k+(s+2)%3]!));
    }
    // The cut edge stays at its height and evens out along itself.
    for(const i of rim){share.set(i,1);edge.set(i,new Set())}
    for(const [e,n] of sides)if(n===1){const [i,j]=e.split(",").map(Number) as [number,number];edge.get(i)!.add(j);edge.get(j)!.add(i)}
    while(work.length)for(const j of next.get(work.pop()!)!)if(!share.has(j)&&reach[j]!>0){share.set(j,reach[j]!);work.push(j)}
    const moving=[...share].map(([i,w])=>({i,w,near:[...edge.get(i)??next.get(i)!]})),to=new Float64Array(3*moving.length);
    for(let pass=0;pass<60;pass++){
      moving.forEach(({i,w,near},m)=>{
        for(let k=0;k<3;k++){
          let sum=0;
          for(const j of near)sum+=p[3*j+k]!;
          to[3*m+k]=p[3*i+k]!+w*(pass>7&&pass%2?-.53:.5)*(sum/near.length-p[3*i+k]!);
        }
      });
      moving.forEach(({i},m)=>{for(let k=0;k<3;k++)p[3*i+k]=to[3*m+k]!});
    }
  }
  let normals:number[]|undefined,short:ReturnType<typeof shortHairs>|undefined;
  if(hairline){
    const ears:number[]=[],above:number[]=[];
    for(let i=start;i<end;i++){
      const [x,y,z]=data(i).slice(0,3).map(q=>.1*Number(q)) as [number,number,number],up=step(z,248,262);
      ears.push(step(abs(x),lerp(70,76,up),lerp(74,79,up))*step(y,-56,-51)*(1-step(y,-13,-7))*step(z,203,208)*(1-step(z,266,271)));
      above.push(step(abs(x),62,68)*step(y,-66,-56)*(1-step(y,-4,8))*up);
    }
    const scalp:Partial<Scalp>={};
    normals=thinHair(p,c,wash,faces,ears,above,closeUp?scalp:undefined);
    if(closeUp){
      const brow=(i:number)=>Number(data(start+i)[2])>2700;
      short=shortHairs(p,c,normals,faces,ears,scalp as Scalp,brow,up);
    }
  }
  const floats=(a:number[])=>Float32Array.from(a);
  const index=(a:number[])=>a.some(x=>x>=65535)?Uint32Array.from(a):Uint16Array.from(a);
  return {p:floats(p),c:floats(c),faces:index(faces),wash:floats(wash),normals:normals&&floats(normals),
    short:short&&{p:floats(short.p),n:floats(short.n),c:floats(short.c),faces:index(short.faces)}};
}

function portrait(parent:T.Group,seat:Seat){
  const {p,c,faces,wash,normals,short}=seat.portrait??castPortrait(portraitInput(seat));
  const {mesh:face}=surface(parent,"Portrait",p,c,faces,.59,normals);
  if(short){
    // A child of the face, so that it is hidden with it.
    const {mesh:hairs}=surface(face as unknown as T.Group,"Short hairs",short.p,short.c,short.faces,.5,short.n);
    hairs.castShadow=false;
  }
  const head=new T.BufferGeometry();
  for(const key of ["position","normal"])head.setAttribute(key,face.geometry.getAttribute(key));
  head.setIndex(face.geometry.index);
  head.setAttribute("color",new T.BufferAttribute(wash,4));
  const outline=new T.Mesh(head,new T.MeshStandardMaterial({
    roughness:.84,vertexColors:true,alphaTest:.11
  }));
  outline.name="Jaw and head contour";
  parent.add(outline);
  const {jaw}=seat,rotation=orientation(seat);
  const landmark=(x:number,y:number,z:number)=>
    new V(x,y,z).multiplyScalar(.001).sub(chin).applyMatrix4(rotation).add(jaw);
  return {face,outline,landmark};
}

function shoulders(seat:Seat){
  const right=seat.right.clone().sub(seat.left).normalize();
  const front=seat.up.clone().cross(right).normalize();
  const up=right.clone().cross(front);
  const origin=seat.left.clone().lerp(seat.right,.5);
  return {right,front,up,origin};
}

export function playerTorso(parent:T.Group,seat:Seat){
  const root=new T.Group();
  parent.add(root);
  root.name="Shoulder study";
  // Cut flat panels in the chest frame, in mm. A raised shoulder lifts
  // the outside of the jacket but leaves the collar on the neck.
  const {right,front,up,origin}=shoulders(seat);
  const {face,outline,landmark}=portrait(root,seat);
  const drawStudy=girdle(root,origin,right,front,up,seat.up,landmark,seat.column);
  let dress:ReturnType<typeof tailor>|undefined;
  return (pose?:Shoulders,layer:"skin"|"bones"|"tendons"="skin")=>{
    root.visible=!!pose;
    if(!pose)return;
    face.visible=layer==="skin";
    outline.visible=!face.visible;
    if(face.visible)dress??=tailor(root,seat,origin,right,front,up);
    dress?.(face.visible?pose:undefined);
    drawStudy(face.visible?undefined:pose,layer==="tendons");
  };
}

// Attach the neck to the same head landmarks used by the outer surface.
// Origins and insertions follow NBK532881 (sternocleidomastoid), NBK518994
// (trapezius) and NBK525991 (pectoralis). Thickness, curvature and the
// exposed extent are illustrative. Loads are only available in the hands.
function girdle(root:T.Group,origin:Vec,right:Vec,front:Vec,up:Vec,vertical:Vec,
                head:(x:number,y:number,z:number)=>Vec,column:[number,number]=[2,177]){
  const bones=new T.Group();
  root.add(bones);
  const s=new Surface(bones,.66,true,false,0xffffff,1950);
  const tissue=new Surface(root,.61,false,true,0xffffff,3600);
  const at=(x:number,y:number,z:number)=>origin.clone()
    .addScaledVector(right,x*.001).addScaledVector(front,y*.001).addScaledVector(up,z*.001);
  const between=(a:Vec,b:Vec,t:number)=>a.clone().lerp(b,t);
  const ivory=0xead4b5,disc=0x8fb5b8;
  const atlas=head(0,...column);
  const spine=(t:number)=>between(at(-11,-53,22),atlas,t)
    .addScaledVector(front,.026*sin(PI*t));
  const hyoid=head(0,-59,129);
  {
    s.begin();
    // Recess the column behind the anterior neck. The transverse
    // processes run laterally, the spinous processes posteriorly.
    for(let j=-5;j<7;j++){
      const t=j/7,point=(f:number)=>j<0?at(-11,-53+1.7*j,22+24*(j+f)):spine(t+f/7);
      const a=point(0),b=point(.79),p=point(.4);
      const w=.016-.00055*j,alpha=.8*step(j,-6,-2);
      const base=(h:number)=>p.clone().addScaledVector(front,-h);
      s.tube([[a,w,.012,.73,alpha],[point(.18),w*.89,.01,.65,alpha],
        [point(.62),w*.91,.01,.74,alpha],[b,w,.013,.81,alpha]],right,ivory,14);
      if(j<6)s.tube([[b,w*.94,.011,.7,alpha],[point(1),w*.94,.011,.68,alpha]],right,disc,14);
      s.tube([[base(.007),w*.9,.009,.8,alpha],[base(.021),w*.72,.008,.6,alpha],
        [base(.043).addScaledVector(up,-.009),.003,.004,.77,alpha]],right,ivory,10);
      for(const k of [-1,1])s.tube([[base(.012),.009,.009,.55,alpha],
        [base(.016).addScaledVector(right,k*(w+.012)),.004,.004,.8,alpha]],up,ivory,9);
    }
    // The hyoid turns with the jaw. Its greater horns run posteriorly.
    for(const side of [-1,1])s.tube([[hyoid,.004],[head(-side*12,-57,130),.004],
      [head(-side*17,-48,131),.0025],[head(-side*18,-31,134),.002]],up,ivory,10);
    s.finish();
  }
  return (pose:Shoulders|undefined,muscle:boolean)=>{
    bones.visible=!!pose;
    tissue.begin();
    if(!pose||!muscle){tissue.finish();return}
    const lateral=pose.right.shoulder.clone().sub(pose.left.shoulder).normalize();
    const anterior=vertical.clone().cross(lateral).normalize();
    const sternum=between(pose.left.shoulder,pose.right.shoulder,.5)
      .addScaledVector(anterior,.086).addScaledVector(vertical,-.019);
    for(const side of [-1,1]){
      const {shoulder,elbow}=side<0?pose.left:pose.right;
      const clavicle=(f:number)=>between(sternum,shoulder,f)
        .addScaledVector(vertical,.044*f*f).addScaledVector(anterior,.013*sin(2*PI*f));
      const mastoid=head(-side*59,-18,199);
      // Deep to the long strap, the anterior and middle scalenes
      // spread from the first rib onto the transverse processes
      // (NBK544222). Match the same ellipse drawn in clavicles().
      for(const middle of [true,false]){
        const t=middle?.59:.39;
        const arc=.19+t*(PI-.37),z=-.015+.032*t-.012*sin(PI*t);
        const rib=sternum.clone().addScaledVector(lateral,side*.064*sin(arc))
          .addScaledVector(vertical,z).addScaledVector(anterior,.073*(cos(arc)-1)-.17*z);
        for(const j of (middle?[0,2,4,6]:[1,2,3,4])){
          const upper=spine((j+.4)/7).addScaledVector(right,side*(.028-.00055*j))
            .addScaledVector(front,middle?-.018:-.010);
          const swell=between(rib,upper,.29).addScaledVector(right,side*.006);
          tissue.tube([[rib,.006,.004,.69],[swell,.011,.009,.83],
            [between(swell,upper,.63),.009,.007,.79],[upper,.004,.003,.54]],
            right,middle?0x90342a:0xab4333,10);
        }
      }
      // The sternohyoid sits either side of midline (NBK539726).
      const low=sternum.clone().addScaledVector(lateral,side*.013).addScaledVector(anterior,-.008);
      const high=head(-side*8,-57,129);
      tissue.tube([[low,.008,.003,.67],[between(low,high,.3),.009,.005,.89],
        [between(low,high,.72),.008,.005,.82],[high,.006,.002,.66]],lateral,0xac4d3a,12);
      // Two separated heads become a continuous strap under the ear.
      for(const lower of [true,false]){
        const base=clavicle(lower?.093:.27);
        const along=(t:number)=>between(base,mastoid,t)
          .addScaledVector(right,side*(lower?.009:.017)*sin(PI*t))
          .addScaledVector(front,.006*sin(PI*t));
        const end=lower?.17:.12;
        tissue.tube([[base,.004,.003,.77],[along(end),lower?.004:.012,.004,.9]],
          right,ivory,12);
        tissue.tube([[along(end-.02),lower?.004:.011,.003,.89],
          [along(.33),.013,.007,.91],[along(.63),.014,.008,1],
          [along(.89),.009,.005,.87],[mastoid,.005,.003,.8]],
          right,lower?0xaa4837:0x97362e,18);
      }
      // The upper trapezius descends to the lateral clavicle. Blend
      // the middle fibres into the scapular spine as the arm rises.
      for(let j=0;j<5;j++){
        const u=j/4;
        const from=between(head(-side*19,37,201),at(-9,-99,-57),u);
        const end=clavicle(.84+.10*sin(PI*u)-.16*u)
          .addScaledVector(front,-.006-.057*u).addScaledVector(up,-.019*u);
        const along=(t:number)=>between(from,end,t)
          .addScaledVector(up,-.043*(1-u)*sin(PI*t))
          .addScaledVector(front,-.024*sin(PI*t));
        tissue.tube([[from,.017,.003,.48],[along(.25),.029,.009,.67],
          [along(.53),.026,.011,.89],[along(.78),.018,.009,.96],
          [end,.012,.004,.75]],up,j%2?0xa14838:0x92372d,14);
      }
      // Fan into the moving humerus. The superior fibres follow
      // the clavicle, the lower ones come off the costal cartilages.
      for(let j=0;j<8;j++){
        const f=j/7;
        const start=j<2?clavicle(.38-.22*j).addScaledVector(up,-.008)
          :sternum.clone().addScaledVector(lateral,side*.019).addScaledVector(vertical,-.021*(j-1))
            .addScaledVector(anterior,.004*(j-1));
        const end=between(shoulder,elbow,.29-.13*f).addScaledVector(front,.016);
        const along=(t:number)=>between(start,end,t)
          .addScaledVector(front,(.025+.016*f)*sin(PI*t))
          .addScaledVector(up,-.011*sin(PI*t));
        const a=1-.41*f*f;
        tissue.tube([[start,.009,.003,.66*a],[along(.16),.015,.007,.83*a],
          [along(.4),.014,.011,.98*a],[along(.67),.012,.009,.94*a],
          [along(.84),.006,.005,.77*a]],up,j%2?0xab4939:0x963c31,14);
        tissue.tube([[along(.82),.006,.004,.86*a],[end,.0035,.002,.74]],up,ivory,10);
      }
    }
    tissue.finish();
  };
}

function tailor(root:T.Group,seat:Seat,origin:Vec,right:Vec,front:Vec,up:Vec){
  const p:number[]=[],c:number[]=[],faces:number[]=[],weights:number[]=[];
  const point=new V(),color=new T.Color(),relative=new V();
  const {point:contact,normal}=seat.bearing;
  const n=normal.clone().normalize(),upright=seat.hem!==undefined,hem=seat.hem??-690,collar=seat.throat??-29;
  function vertex(x:number,y:number,z:number,tint:number,shade=1){
    if(seat.collar){
      const near=1-step(abs(x-collar),75,185);
      x+=near*run(z,seat.collar.lean);
      z-=near*seat.collar.drop*step(z,-60,100)*step(y,-60,95);
    }
    // The rib cage turns under the fixed neck. Draw the material over
    // the raised clavicle up to the tangent at the support footprint.
    const lean=upright?0:Math.min(0,z)*(.12+.25*(1-step(z,-422,-39)));
    point.copy(origin).addScaledVector(right,.001*(x+lean)).addScaledVector(front,.001*y).addScaledVector(up,.001*z);
    relative.copy(point).sub(contact);
    const d=relative.dot(n),r=relative.addScaledVector(n,-d).length();
    const lift=step(y,0,53)*step(z,-42,43)*(1-step(r,.017,.113));
    const excess=d+.00009+.7*r*r;
    point.addScaledVector(n,-excess*lift-Math.max(0,excess)*(1-lift)*(1-step(r,.057,.11)));
    point.toArray(p,p.length);
    const fade=upright?1:step(z,-475,-188);
    color.setHex(tint).multiplyScalar(shade*fade).toArray(c,c.length);
    weights.push(Math.sign(x)*step(abs(x),56,163)*step(z,-204,-36)*(1-lift));
  }
  function panel(n:number,m:number,fn:(u:number,v:number)=>void,reverse=false){
    const offset=p.length/3;
    for(let i=0;i<=n;i++)for(let j=0;j<=m;j++){
      fn(i/n,j/m);
      if(!i||!j)continue;
      const d=offset+i*(m+1)+j,a=d-m-2;
      if(reverse)faces.push(a,d,d-1,a,a+1,d);
      else faces.push(a,d-1,d,a,d,a+1);
    }
  }
  const wool=0x192629,satin=0x131c20,linen=0xeee3cc;
  // Half sections from waist to clavicle.
  const cuts=[
    [-690,190,127],[-388,168,109],[-265,166,104],[-181,172,103],[-126,180,106],
    [-64,187,104],[-31,195,103],[19,209,102],[49,206,100],[67,186,97],
    [79,149,90],[97,99,82],[128,76,72]
  ];
  // A smooth curve through the sections that stays between each pair of them, so that the outline has no corners.
  const slopes=[1,2].map(k=>{
    const rise=cuts.slice(1).map((b,i)=>(b[k]!-cuts[i]![k]!)/(b[0]!-cuts[i]![0]!));
    return cuts.map((_,i)=>{const a=rise[i-1]??rise[0]!,b=rise[i]??a;return a*b>0?2*a*b/(a+b):0;});
  });
  function at(z:number,k:number){
    const i=cuts.findIndex(r=>r[0]!>=z);
    if(i<=0)return cuts[i===0?0:cuts.length-1]![k]!;
    const a=cuts[i-1]!,b=cuts[i]!,d=b[0]!-a[0]!,t=(z-a[0]!)/d,s=1-t,m=slopes[k-1]!;
    return s*s*((1+2*t)*a[k]!+t*d*m[i-1]!)+t*t*((1+2*s)*b[k]!-s*d*m[i]!);
  }
  function fold(x:number,z:number){
    const t=z+x*.33;
    const flank=step(abs(x),57,148);
    const crease=(1-step(z,-180,-45))*step(z,-450,-240);
    return flank*(1.2*sin(t*.037)*sin(x*.04-z*.052)+1.6*sin(z*.066+x*.031)
      +crease*3.4*sin(.06*(t+.0018*x*x)));
  }
  // Across the back the cloth hangs from the shoulder blades and is taken in
  // at the waist. Its folds run down to the hem, not across the spine.
  function back(x:number,z:number){
    const blades=9*step(z,-250,-90)*(1-step(z,-60,60)),waist=11*step(z,-520,-350)*(1-step(z,-330,-170));
    const drape=step(-z,150,560)*(2.6*sin(x*.071+.4)+1.3*sin(x*.127-z*.004));
    return waist-blades+drape*step(abs(x),6,40);
  }
  // Folds of a seated player's coat, in mm along the outward normal; a runs from the front (0) to the spine (PI). Seated, the
  // front of the trunk is shorter than the cloth, which gathers at the waist. Each arm draws folds from its armhole, the raised
  // one longer ones. From the shoulder blades the cloth hangs down to the seat and breaks there. Drawn, not solved.
  function gathers(side:number,a:number,z:number){
    const s=150*a,wave=sin(.019*z+2.1*a+1.3*side)+.6*sin(.011*z-3.3*a+2*side);
    let h=5.4*step(a,.3,.85)*(1-step(a,1.8,2.7))*exp(-(((z+392)/92)**2))*ridge(2*PI*(z+.3*s)/(46+14*a)+.8*wave+1.9*side);
    for(const front of [true,false]){
      const q=s-(front?176:296),d=z+95,r=hypot(q,d),reach=front?(side<0?260:180):220;
      h+=(front?4.6:4.2)*step(r,18,62)*(1-step(r,.4*reach,reach))*step(-d,-30,25)*ridge(6.3*atan2(q,-d)+.5*wave+side);
    }
    h+=step(a,1.8,2.5)*step(-z,150,400)*3.4*ridge(2*PI*s/82+.006*z+.6*wave+side);
    h+=step(a,1.4,2.2)*(4.6*exp(-(((z+546)/13)**2))-5*exp(-(((z+521+6*sin(5*a))/9)**2)));
    // The seam down the spine is stiff, and the shoulders are padded.
    return h*step(PI-a,.01,.22)*(1-step(z,-62,-14));
  }
  function bib(z:number){return 57*step(z,-221,65)}
  function depth(x:number,z:number){
    return at(z,2)*Math.pow(Math.max(0,1-(abs(x)/at(z,1))**2.4),.47);
  }
  function throat(z:number){return collar*step(z,-40,130)}
  // Over a turned-down collar the coat's edge curves away to the side of the neck,
  // and the shirt front lies under the leaves of the collar.
  function edge(z:number){return seat.collar?lerp(bib(z),.96*at(z,1),step(z,82,127)):bib(z)}
  function leaf(z:number){return (z>100?78-15*(z-100)/42:78+.52*(100-z))+1.2}
  function under(x:number,z:number,y:number){
    if(!seat.collar)return y;
    const r=leaf(z)-1.5;
    return Math.min(y,8+Math.sqrt(Math.max(0,r*r-(throat(z)+x-collar)**2)));
  }
  for(const side of [-1,1]){
    panel(seat.worn?168:92,seat.worn?96:64,(u,v)=>{
      const z=lerp(hem,127,1-(1-u)**(seat.worn?1.25:1.6)),w=at(z,1),s=edge(z);
      const a=lerp(Math.asin(s/w),PI,v);
      const x=side*w*sin(a),y=cos(a),behind=seat.collar?step(-y,-.25,.35):0;
      const f=lerp(fold(x,z),back(x,z)*step(-y,.1,.8),behind);
      const seam=1-.22*(1-step(abs(x),1,5));
      if(seat.worn){
        const h=gathers(side,a,z);
        vertex(throat(z)+x+side*h*sin(a),Math.sign(y)*depth(x,z)+back(x,z)*step(-y,.1,.8)*behind+h*y,z,wool,
          seam*(.94+.024*Math.max(-6,Math.min(h,5))-.1*step(z,-92,46)*step(abs(x),120,185)));
        return;
      }
      vertex(throat(z)+x,Math.sign(y)*depth(x,z)+f,z,wool,seam*(.94+.046*f-.1*step(z,-92,46)*step(abs(x),120,185)));
    },side<0);
    // A turned-over satin facing. Pull the notch towards the sleeve.
    panel(102,20,(u,v)=>{
      const z=lerp(-258,105,u);
      const notch=1-.33*step(z,2,23)*(1-step(z,23,27));
      const w=(14+64*step(z,-258,6)-53*step(z,28,105))*notch*(seat.collar?1-.94*step(z,80,105):1);
      // Towards the neck it comes down onto the edge of the wool.
      const lay=seat.collar?1-.93*step(z,40,98):1;
      const x=side*(edge(z)-4*lay+w*v),a=seat.worn?Math.asin(Math.min(1,abs(x)/at(z,1))):0,h=seat.worn?gathers(side,a,z):0;
      vertex(throat(z)+x+side*h*sin(a),depth(x,z)+(4+6*sin(v*PI))*lay+(seat.worn?h*cos(a):(1-.5*lay)*fold(x,z)),z,satin,
        .7+.33*sin(PI*v)+.38*step(v,.94,1));
    },side>0);
  }
  // Pleated shirt and collar, the two ends folded down into the lapel.
  panel(48,48,(u,v)=>{
    const z=lerp(-245,110,u),x=(v*2-1)*(edge(z)+1);
    const pleat=step(abs(x),9,13);
    vertex(throat(z)+x,under(x,z,depth(x,z)+1.5+.7*cos(x*.79)*pleat),z,linen,
      (.85+.08*cos(x*.79)*pleat)*(.8+.2*step(abs(x),8,11))*(1-.48*step(z,27,69)));
  });
  for(const z of [-222,-102,-54,-6,42]){
    const coat=z<-200,r=coat?10:5;
    panel(10,24,(u,v)=>{
      const a=2*PI*v,b=(u-.5)*PI,x=r*cos(b)*sin(a)+(coat?6:0);
      const h=z+r*cos(b)*cos(a);
      vertex(throat(z)+x,depth(x,h)+(coat?10:3)+3*sin(b),h,
        !coat&&u>.45&&u<.71?0xa88d5d:0x090e12,.82+.18*sin(b));
    });
  }
  panel(16,84,(u,v)=>{
    const a=lerp(-PI,PI,v),r=lerp(78,63,u);
    vertex(collar+r*sin(a),8+r*cos(a),100+u*42,linen,.65+.3*u);
  });
  for(const s of [-1,1]){
    // A turned-down collar runs round to the nape over the band that carries it, longest at its two points.
    if(seat.collar)panel(18,72,(u,v)=>{
      const a=lerp(.07+.33*u,PI,v),z=lerp(142.5,lerp(69,115,step(v,-.04,.36)),u);
      const r=leaf(z)+3.2*sin(PI*Math.min(1,u*1.15))+1.6*u;
      vertex(collar+s*r*sin(a),8+r*cos(a),z,linen,.9+.1*step(u,0,.2)-.12*(1-step(u,0,.06)));
    },s<0);
    else panel(16,24,(u,v)=>{
      const x=lerp(9+21*u,63-8*u,v);
      const z=lerp(132-7*v,53+53*v,u);
      vertex(throat(z)+s*x,depth(x,z)+5+4*sin(v*PI),z,linen,.93+.07*v);
    },s<0);
    panel(32,28,(u,v)=>{
      const x=seat.collar?5+50*u:12+43*u,z=87+(2*v-1)*(12+16*u);
      const y=seat.collar?depth(x,87)+17+6*sin(PI*u)+cos(4*PI*v)*(3+u-u*u)-.1*x:119+6*sin(PI*u)+cos(4*PI*v)*(5-u*3)-.18*x;
      vertex(collar+5+s*x,y,z,0x10161b,.8+.3*sin(v*2*PI));
    },s<0);
  }
  // The knot is a rounded cushion where the tie shows from the side, else its front alone.
  if(seat.collar)panel(18,32,(u,v)=>{
    const h=2*u-1,a=2*PI*v,k=Math.sqrt(1-h**8),round=(q:number,e:number)=>Math.sign(q)*abs(q)**e;
    vertex(collar+5+12.5*k*round(sin(a),.6),depth(0,87)+18+k*10*round(cos(a),.75),87+14*h,0x111c21);
  });
  else panel(18,16,(u,v)=>{
    const x=2*v-1,h=2*u-1;
    vertex(collar+5+12*x,124+6*(1-x*x)-3*h*h,87+14*h,0x111c21);
  });
  const {mesh:jacket,refresh}=surface(root,"Evening coat",p,c,faces,seat.collar?.95:.73);
  const attr=jacket.geometry.getAttribute("position");
  const dl=new V(),dr=new V();
  return (pose?:Shoulders)=>{
    jacket.visible=!!pose;
    if(!pose)return;
    if(point.subVectors(pose.left.shoulder,seat.left).equals(dl)
      &&point.subVectors(pose.right.shoulder,seat.right).equals(dr))return;
    dl.subVectors(pose.left.shoulder,seat.left);
    dr.subVectors(pose.right.shoulder,seat.right);
    for(let i=0;i<weights.length;i++){
      const w=weights[i]!;
      if(w===0)continue;
      point.fromArray(p,3*i).addScaledVector(w>0?dr:dl,abs(w));
      attr.setXYZ(i,point.x,point.y,point.z);
    }
    attr.needsUpdate=true;
    refresh!();
  };
}
