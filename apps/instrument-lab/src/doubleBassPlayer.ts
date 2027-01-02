import { Group, Vector3 as V, Box3, MeshStandardMaterial, MathUtils } from "three";
import { seatedPlayer } from "./anatomy/seated";
import { liveHands, type FreeDigits } from "./celloLiveHands";
import { anatomy, type Mount, type Posture } from "./celloAnatomy";
import { seatedHands, type Layer } from "./celloHands";
import { oxford } from "./steinwayOxford";
import adult from "../../../data/anatomy/human/arm.json" with {type:"json"};
import { findAt, type Body, type Frame, type Pass, type XYZ } from "./doubleBassRecital";

const height=adult.stature_mm*.001;
const upper=height*adult.upper_arm_fraction,lower=height*adult.forearm_fraction;
const up=new V(0,1,0);
// Wide stance with the torso turned towards the bow arm. Metres in
// the instrument's frame. The head and suit are kinematic studies.
const left=new V(.064,.465,-.367),right=new V(-.284,.409,-.291);
const centre=left.clone().lerp(right,.5);

// Kinematic swivel of the two sleeves around the upper bout. Stay
// outside the rib with the drawing elbow. The other arm reaches over
// the shoulder of the instrument into thumb position. Solve backwards
// from the measured wrist, preserving both anatomical segment lengths.
function around(wrist:V,side:boolean){
  if(side){
    const up=MathUtils.smoothstep(wrist.y,.16,.55);
    const over=MathUtils.smoothstep(wrist.y,-.156,.026);
    const pole=new V(.105+.088*over,.247-.29*up,-.018-.032*over-.201*up);
    const elbow=wrist.clone().add(pole.clone().setLength(lower));
    // As the hand comes off the high stops, lift the elbow clear of
    // the rim before bringing the shoulder back behind the neck.
    const around=MathUtils.smoothstep(wrist.y,.04,.163);
    const x=.118-.038*around-elbow.x;
    const radius=Math.sqrt(Math.max(0,upper**2-x*x));
    const angle=.049+1.35*around+.92*MathUtils.smoothstep(wrist.y,.334,.591);
    const shoulder=elbow.add(new V(x,radius*Math.cos(angle),-radius*Math.sin(angle)));
    return {pole,shoulder,fromWrist:true};
  }
  const out=-wrist.x;
  const dx=MathUtils.clamp(out-Math.max(.363,.252+.43*out),-.24,.24);
  // At the frog on the bass string the wrist dips behind the crown.
  // Bring the elbow forward to keep the whole cuff outside the rib.
  const room=Math.min(.189,Math.sqrt(Math.max(0,lower**2-dx**2-.138**2)));
  const dz=MathUtils.clamp(.135-wrist.z,-room,room);
  const dy=Math.sqrt(Math.max(0,lower**2-dx**2-dz**2));
  return {pole:new V(dx,dy,dz),shoulder:new V(-.357,.355,-.122),fromWrist:true};
}

function mount(body:Body):Mount {
  const start=new V(...body.posture.origin);
  const along=new V(...body.posture.basis[1]!);
  const out=new V(...body.posture.basis[2]!);
  const heel=(body.heel-start.y)/along.y;
  return {
    reverse:false,upper,lower,
    arm:around,
    thumb(station,side){
      const s=station-.02;
      const u=MathUtils.clamp(s/.95,0,1);
      const j=(1-u)*(body.sections.length-1),i=Math.min(body.sections.length-2,Math.floor(j));
      const a=body.sections[i]!,b=body.sections[i+1]!;
      const width=MathUtils.lerp(a[1],b[1],j-i);
      const flat=MathUtils.lerp(a[3],b[3],j-i);
      const high=MathUtils.smoothstep(s,heel-.17,heel-.065);
      const angle=high*Math.PI/2+(1-high)*(.33+.68*MathUtils.smoothstep(side,-.012,.012));
      const pad=start.clone().addScaledVector(along,s);
      const drop=(pad.z+flat)/out.z;
      pad.x=.5*width*Math.sin(angle);
      pad.addScaledVector(out,-drop-(.04+.01*s/heel)*Math.cos(angle)+.005*high);
      const face=out.clone().multiplyScalar(Math.cos(angle)).add(new V(-Math.sin(angle),0,0));
      return {pad,face,rest:new V(1,0,0).addScaledVector(out,-1.4+.4*high)};
    }
  };
}

// The passing pad and the line use the fixed transverse axes of this
// string. The bow can be rolling across an entirely different string.
export function shift(base:V,body:Body,lane:number,along:number,up:number){
  const angle=body.cards.grip[6+lane]!,x=Math.cos(angle),y=Math.sin(angle);
  return base.add(new V(-x*along+y*up,0,y*along+x*up));
}
const point=([x,y,z]:XYZ)=>new V(x,z,-y);
export function site(body:Body,lane:number,station:number){
  return point(body.bridge[lane]!).lerp(point(body.nut[lane]!),station/body.wires[lane]!.length);
}

function bowFinger(body:Body,f:Frame){
  if(f.transfer!==undefined)return f.transfer;
  const notes=body.notes;
  if(!notes?.length)return 0;
  const i=findAt(notes,f.time,n=>n[0]);
  let weight=0;
  for(let k=Math.max(0,i-1);k<=Math.min(i+1,notes.length-1);k++){
    const [a,b,,mark]=notes[k]!;
    if(mark==="*")weight=Math.max(weight,MathUtils.smoothstep(f.time,a-.14,a)*
      (1-MathUtils.smoothstep(f.time,b,b+.15)));
  }
  return weight;
}

function passing(body:Body,f:Frame):FreeDigits|undefined{
  const away=bowFinger(body,f);
  const near=body.free?.filter(([at])=>f.time>at-.102&&f.time<at+.118);
  if(!away&&!near?.length)return;
  const {pose:p,meter:m}=f;
  const used=(i:number)=>!!(p[8+10*i]!&p[7]!)&&p[8+10*i+5]!>.08;
  const radius=1.7*body.cards.finger[17]!;
  const free:FreeDigits={mask:0,targets:new Map(),away};
  for(const [at,lane,want,mark,goal] of near??[]){
    free.mask|=1<<lane;
    // A stop in the preceding group can still be on its way up.
    const i=[0,1,2,3].filter(d=>!used(d)&&!free.targets.has(d))
      .sort((a,b)=>Math.abs(a-want)-Math.abs(b-want))[0];
    if(i===undefined)continue;
    const j=132+6*lane;
    const t=f.time-at,active=p[j]!==0||p[j+1]!==0;
    const weight=MathUtils.smoothstep(t,-.102,0)*(1-MathUtils.smoothstep(t,.037,.118));
    const resting=mark==="!"?0:t<0?-.009:.009;
    const x=active?p[j]!:resting;
    const up=active?p[j+1]!-radius:.0015+.009*(1-weight);
    const tip=shift(site(body,lane,active?m[16*lane+12]!:goal),body,lane,x,up);
    const force=Math.hypot(p[j+4]!,p[j+5]!);
    const depth=force?Math.max(0,radius-Math.hypot(p[j]!-p[j+2]!,p[j+1]!-p[j+3]!)):0;
    free.targets.set(i,{tip,weight,force,depth});
  }
  return free;
}

/** Follow a group of impacts, retaining the same centre for every
 * finger in a chord. Ease back out to the bow hand between groups. */
export function focusPass(body:Body,f:Frame,rest:V){
  const finger=bowFinger(body,f);
  if(finger)return rest.clone().lerp(site(body,0,f.meter[12]!),finger);
  const group=body.free?.filter(([t])=>Math.abs(t-f.time)<.315);
  if(!group?.length)return rest;
  const gap=(p:Pass)=>Math.abs(p[0]-f.time);
  const first=group.reduce((a,b)=>gap(a)<gap(b)?a:b);
  const chord=group.filter(p=>Math.abs(p[0]-first[0])<.010);
  const centre=chord.reduce((sum,[,i,,,s])=>sum.add(site(body,i,s)),new V()).multiplyScalar(1/chord.length);
  return centre.lerp(rest,MathUtils.smoothstep(gap(first),.112,.315));
}

export function joints(body:Body){
  const target=mount(body);
  // The four tracks widen by 48 mm from nut to bridge. Follow the
  // finger that reaches farthest across, even under a held chord.
  const spread=body.nut[0]![0]-body.bridge[0]![0];
  // An open stroke reaches 102 mm. Fold the index out in the last
  // 49 mm of the transfer, or earlier on a short stop (see passing).
  const recover=liveHands({...body,pluck:{finger:body.cards.finger,at:body.cards.pluck,from:.135,mount:target}});
  return (f:Frame)=>{
    const p=f.hand;
    const far=Math.max(p[84]!,p[85]!,p[86]!,p[87]!);
    const across=MathUtils.clamp(far/(1.5*body.spacing),0,1);
    const follow=across*(.5*body.spacing+spread*(p[28]!+.10)/body.board);
    const g=recover(p,passing(body,f),-follow);
    g.left.slice(0,4).forEach((d,i)=>{
      const j=116+4*i;
      d.pulls=[f.pose[j]!,f.pose[j+1]!,f.pose[j+2]!,f.pose[j+3]!];
    });
    f.gesture=g;
    return anatomy(g,target);
  };
}

export function player(stage:Group,body:Body){
  const person=new Group();
  stage.add(person);
  const hands=seatedHands(person,undefined,{fullSleeve:true,softWeb:true,bentElbow:true},up);
  const knees:V[]=[],shins:V[]=[];
  const shoes=new Group();
  person.add(shoes);
  const bronze=new MeshStandardMaterial({color:0x835823,metalness:.82,roughness:.45});
  for(const s of [1,-1]){
    const shoe=new Group();
    shoes.add(shoe);
    oxford(shoe,{bronze},-s);
    const hip=centre.clone().addScaledVector(left.clone().sub(right).normalize(),.075*s).addScaledVector(up,-.3*height);
    const ankle=hip.clone().add(new V(.113*s,0,s===1?-.061:-.101));
    ankle.y=body.pin[1]+.072;
    const axis=ankle.clone().sub(hip),dist=axis.length();
    const a=.232*height,b=.247*height,d=(dist*dist+a*a-b*b)/(2*dist);
    const bend=new V(1.5*s,0,s===1?-.8:-.3);
    axis.normalize();
    bend.addScaledVector(axis,-bend.dot(axis)).normalize();
    const thigh=axis.multiplyScalar(d).addScaledVector(bend,Math.sqrt(Math.max(0,a*a-d*d)));
    knees.push(thigh);shins.push(ankle.clone().sub(hip).sub(thigh));
    shoe.rotation.y=Math.PI+s*.42-.15;
    shoe.position.set(ankle.x,body.pin[1]-new Box3().setFromObject(shoe).min.y,ankle.z);
  }
  const suit=seatedPlayer(person,{left,right,up,throat:52,collar:{lean:.17,drop:32},
    jaw:centre.clone().add(new V(-.054,.117,.092)),crown:new V(-.06,.98,.08),look:new V(.22,-.37,.91),
    knees:knees as [V,V],shins:shins as [V,V],worn:true,hem:-.67*1000,hairline:true,closeUp:true,
    bearing:{point:new V(0,.05,-.22),normal:new V(0,0,1)}});
  return (pose:Posture|undefined,layer:Layer,torso:boolean)=>{
    person.visible=!!pose;
    if(!pose)return;
    hands(pose,layer);
    shoes.visible=torso&&layer==="skin";
    suit(torso?pose:undefined,pose.left.digits[1]!.origin.clone().lerp(pose.frog,.34),layer);
  };
}
