// Inside the player: the mouth cut through the middle with the lips in the cup, the chest, and the bones and tendons of both
// hands. The surfaces come from the lab's shared adult. What moves them is the player's body of the solved take (`BODY` in
// take.ts), the lips' own motion and the pressures on both sides of them.
import * as T from "three";
import human from "../../../../data/anatomy/human/hand.json" with {type:"json"};
import type {Ray} from "../anatomy/handEnvelope";
import {makeHandView} from "../anatomy/hand.js";
import {openHead,THROAT} from "../anatomy/openHead";
import {jawDrop,rimSeal} from "../anatomy/rimSeal";
import {quickNormals,softNormals} from "../anatomy/softNormals";
import {voiceBox} from "../anatomy/standingPlayer";
import {armStudy,chest,oralFrame,Part} from "../windAnatomy";
import {finishes,mouthpiece,turned,type Bore,type Finish} from "./model";
import {BODY} from "./take";

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const {PI,max}=Math;
/** The lips as the solve has them now (mm), the flow between them (cm³/s) and the pressures in the mouth and in the cup (Pa). */
export type Lips={out:number;gap:number;jet:number;mouth:number;cup:number};
/** Places that carry a name, in the frame of each picture's root. */
export const NAMES={
  mouth:[["Tongue",v(-52,-6,0),0,0],["Hard palate",v(-44,21,0),0,0],["Upper lip",v(-3.2,6.4,0),34,-92],["Lower lip",v(-3.2,-6.4,0),30,104],["Cup",v(9,-2,0),58,-70],["Jawbone",v(-13,-28,0),0,0]],
  chest:[["Windpipe",v(8,-58,0),92,-34],["Right lung",v(24,-104,72),-168,-34],["Left lung",v(24,-104,-72),146,-34],["Diaphragm",v(44,-242,12),0,52]],
} as const;
export type Tint=(pressure:number,out:T.Color)=>T.Color;

// The lips are pressed 7.4 mm thick between the front teeth and the rim. The jaw is 3.4 mm higher than at rest. The slit's
// width and the curve of its edges are the solver's, from the card of the take (`Bore.slit`).
const TEETH=7.4,CLOSED=3.4;
/** How far the jaw has turned from its place at rest [rad], positive closing. */
const closing=(b:Float32Array)=>CLOSED/95-b[BODY.jaw]!;

/** Mouth, teeth, tongue, lips and the front of the mouthpiece in section. Breath runs towards +x; the rim is at 0. */
export function airway(bore:Bore,finish:Finish){
  const root=new T.Group();root.name="Mouth in section";
  const frame=oralFrame(4);frame.root.position.set(-1.2,0,0);root.add(frame.root);
  // The shared sections are extruded face by face: shade them as the round tissue they stand for, with a sharp cut.
  const tongue=frame.root.children.at(-1) as T.Mesh,parts:T.Mesh[]=[];
  frame.root.traverse(o=>{if(o instanceof T.Mesh&&o!==tongue)parts.push(o);});
  for(const o of parts)softNormals(o.geometry);
  const shadeTongue=softNormals(tongue.geometry);
  const seal=rimSeal(root,{inside:bore.chain[0]![1],outside:13.6,teeth:TEETH,...bore.slit});
  // The half of the mouthpiece on the far side of the cut.
  let metal=finishes(finish);
  const piece=new T.Group(),{blank,faces,cone}=mouthpiece(bore),x=v(1,0,0);
  piece.rotation.x=PI;root.add(piece);
  const mesh=(g:T.BufferGeometry,m:T.Material,name:string)=>{const o=new T.Mesh(g,m);o.name=name;o.castShadow=o.receiveShadow=true;piece.add(o);return o;};
  const outside=mesh(turned(blank,v(),x,96,true,true),metal.trim,"Mouthpiece, half"),section=faces.map(f=>mesh(f,metal.section,"Mouthpiece, section"));
  const lining=new T.MeshPhysicalMaterial({color:0xffffff,roughness:.42,metalness:.15,side:T.DoubleSide,clearcoat:.3});
  mesh(turned(cone.map(([s,r])=>[s,r-.02] as const),v(),x,96,false,true),lining,"Cup, half").castShadow=false;
  // The jet between the lips: as thick as the slit where it leaves them, as bright as its flow.
  const REACH=24,STEPS=16,spread=new T.BufferAttribute(new Float32Array(6*(STEPS+1)),3).setUsage(T.DynamicDrawUsage),glow=new Float32Array(8*(STEPS+1)),strip:number[]=[];
  for(let i=0;i<=STEPS;i++){
    const a=(1-i/STEPS)**1.4;glow.set([1,.86,.6,a,1,.86,.6,a],8*i);
    if(i<STEPS)strip.push(2*i,2*i+1,2*i+2,2*i+1,2*i+3,2*i+2);
  }
  const plume=new T.BufferGeometry();plume.setAttribute("position",spread);plume.setAttribute("color",new T.BufferAttribute(glow,4));plume.setIndex(strip);
  const light=new T.MeshBasicMaterial({vertexColors:true,transparent:true,depthWrite:false,side:T.DoubleSide,toneMapped:false}),jet=new T.Mesh(plume,light);
  jet.name="Jet";jet.position.z=.06;jet.frustumCulled=false;jet.renderOrder=3;root.add(jet);
  // Air of the mouth: one flat sheet behind the tissue, so that its colour shows wherever nothing stands in front of it.
  const sheet=new T.Shape([[-7,-24],[-7,26],[-30,30],[-90,30],[-90,-46],[-40,-34]].map(([a,b])=>new T.Vector2(a,b)));
  const breath=new T.MeshBasicMaterial({color:0xffffff,side:T.DoubleSide,toneMapped:false}),air=new T.Mesh(new T.ShapeGeometry(sheet),breath);
  air.name="Air of the mouth";air.position.z=-15.4;root.add(air);
  let gap=NaN,drop=NaN,flow=NaN,shown="";
  return{root,
    /** The mouthpiece in the metal of the trumpet that is heard. */
    plate(next:Finish){
      const old=metal;metal=finishes(next);outside.material=metal.trim;for(const o of section)o.material=metal.section;
      for(const m of Object.values(old))m.dispose();
    },
    pose(b:Float32Array,q:Lips,tint:Tint){
      let moved=false;
      const fall=jawDrop(b[BODY.jaw]!);
      frame.jaw.rotation.z=closing(b);
      if(!(Math.abs(b[BODY.blade]!-gap)<.004&&Math.abs(fall-drop)<.01)){gap=b[BODY.blade]!;drop=fall;frame.blade(gap,drop-CLOSED);shadeTongue();moved=true;}
      if(seal(q.out,q.gap,fall,b[BODY.corners]!)||Math.abs(q.jet-flow)>2){
        flow=q.jet;jet.visible=q.gap>.004&&flow>1;light.opacity=Math.min(1,flow/420);
        for(let i=0;i<=STEPS;i++){
          const s=i/STEPS,h=max(0,q.gap)+1.5*s**1.3;
          spread.setXYZ(2*i,q.out+REACH*s,h,0);spread.setXYZ(2*i+1,q.out+REACH*s,-h,0);
        }
        spread.needsUpdate=true;moved=true;
      }
      const colours=`${(q.mouth/80).toFixed(0)},${(q.cup/80).toFixed(0)}`;
      if(colours!==shown){shown=colours;tint(q.mouth,breath.color);tint(q.cup,lining.color);moved=true;}
      return moved;
    }};
}

/** The chest, its two lungs and the diaphragm at the volumes the breath has left. */
export function lungs(){
  const {root,poseMl}=chest();
  root.rotation.set(0,0,0);root.position.set(0,150,0);
  root.traverse(o=>{if(o instanceof T.Mesh)quickNormals(o.geometry);});
  return{root,pose:(b:Float32Array)=>poseMl(b[BODY.left]!,b[BODY.right]!,b[BODY.descent]!)};
}

/** An arm in the trumpet's frame. `span` runs across the wrist from the thumb's side to the little finger's. */
export type Arm={wrist:V;elbow:V;shoulder:V;span:V};
/** The player's body with the clothes and the skin off and the head cut through the middle: one breath from the lungs through the voice box and
 *  over the tongue to the lips. `skin` is the closed head in metres, `look` and `crown` its axes, `joint` half way between the shoulders.
 *  The lungs, the diaphragm, the tongue and the jaw stand where the solve has them. The rest is drawn from common anatomy. */
export function opened(parent:T.Group,skin:T.Mesh,{mouth,look,crown,joint,front,up,arms}:{mouth:V;look:V;crown:V;joint:V;front:V;up:V;arms:readonly[Arm,Arm]}){
  const root=new T.Group(),right=front.clone().cross(up);root.name="Opened body";parent.add(root);
  // Without the front of the rib cage, so that the lungs are seen.
  const trunk=chest(false,false);root.add(trunk.root);
  const {position,quaternion}=trunk.root;
  position.copy(joint).addScaledVector(front,32).addScaledVector(up,56);quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(front,up,right));
  const back=quaternion.clone().invert(),into=(p:V)=>p.clone().sub(position).applyQuaternion(back);
  const drawn=new Part();
  for(const [i,{wrist,elbow,shoulder,span}] of arms.entries())armStudy(drawn,i?1:-1,into(shoulder),into(elbow),into(wrist),span.clone().applyQuaternion(back));
  const throat=(l:number,c:number)=>into(mouth.clone().addScaledVector(look,l).addScaledVector(crown,c)),low=v(0,3,0),top=throat(THROAT[0]+1.5,THROAT[1]-7);
  const pipe=(t:number)=>low.clone().lerp(top,t);
  drawn.cord([v(0,-20,0),low,pipe(.35),pipe(.7),top,throat(...THROAT)].map(p=>p.toArray()),8.8,0xb96955);
  voiceBox(drawn,pipe,front.clone().applyQuaternion(back));drawn.build(trunk.root);
  // The tip of the tongue closes against the ridge behind the upper teeth.
  const at=(x:number,y:number)=>mouth.clone().addScaledVector(look,x).addScaledVector(crown,y);
  const head=openHead(root,skin,{mouth,look,crown,right,tip:at(-13,12),under:crown.clone().multiplyScalar(-.94).addScaledVector(look,-.34),half:0});
  root.traverse(o=>{if(o instanceof T.Mesh)quickNormals(o.geometry);});
  const inChest=(x:number,y:number,z:number)=>v(x,y,z).applyQuaternion(quaternion).add(position);
  const names:[string,V,number,number][]=[["Lungs",inChest(-8,-172,48),-108,0],["Diaphragm",inChest(44,-242,12),0,52],
    ["Windpipe",inChest(9,-40,0),92,0],["Voice box",pipe(.5).applyQuaternion(quaternion).add(position),66,0],["Tongue",at(-44,4),-120,0],["Lips",at(0,0),40,-70]];
  let gap=NaN,jaw=NaN;
  return{root,names,
    /** At the body `b` of the solved take. True if the picture changed. */
    pose(b:Float32Array){
      let moved=trunk.poseMl(b[BODY.left]!,b[BODY.right]!,b[BODY.descent]!);
      const clear=b[BODY.blade]!,turn=closing(b);
      if(!(Math.abs(clear-gap)<.02&&Math.abs(turn-jaw)<4e-4)){gap=clear;jaw=turn;head.pose(gap,jaw);moved=true;}
      return moved;
    }};
}

/** One hand as the x-ray needs it: rays with joints in the trumpet's frame, its wrist and its elbow. */
export type Limb=Arm&{rays:Ray[]};
type Pull={press:number;flexor:number;extensor:number};
const cards=human.digits.map((d,i)=>{
  const bone=d.link_mm.map(q=>q/1000);
  bone[15]=d.nail_mm.thickness/1000;bone[17]=d.pad_mm/1000;bone[18]=i?human.callus_m.left_finger:human.callus_m.left_thumb;bone[19]=human.callus_m.right;
  return bone;
});
/** Bones, tendons and pads of both hands, left first. `pulls` are the solved forces of the right index, middle and ring finger, N. */
export function xray(){
  const root=new T.Group();root.name="Bones and tendons";
  const draw=makeHandView(root),cuffs=root.children.filter(o=>o instanceof T.Mesh&&(o.material as T.Material).alphaTest>0);
  return{root,
    /** `bare` leaves the sleeves off. */
    pose(left:Limb,right:Limb,pulls:Pull[],bare=false){
      for(const o of cuffs)o.visible=!bare;
      const poses=[left,right].flatMap((limb,h)=>limb.rays.map((r,d)=>{
        const p=h&&d&&d<4?pulls[d-1]!:{press:0,flexor:0,extensor:0};
        return{id:5*h+d,d,left:!h,bone:cards[d]!,joints:r.joints.map(q=>q.toArray()),along:r.across.toArray(),bend:r.normal.clone().negate().toArray(),
          opposed:false,shortNail:true,localContact:true,active:p.press>.05,pressure:p.press,indent:0,nailBend:0,
          // The shared drawing turns a tendon fully red at 15 N. A valve finger pulls up to three times that.
          // One tendon carries the whole pull in the solve: the deep flexor.
          deep:p.flexor/3,shallow:0,ligament:max(0,p.extensor)/1000};
      }));
      draw({poses,arms:[left,right].map(({wrist,elbow,shoulder})=>({wrist,elbow,shoulder,closeUp:true}))},true);
      for(const o of root.children)if(o instanceof T.Mesh)o.frustumCulled=false;
    }};
}
