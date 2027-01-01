// The trumpeter: the instrument lab's shared adult, standing, whose left hand carries the trumpet by its casings,
// whose right hand works the three buttons and whose lips meet the mouthpiece. The buttons travel as the solve moves the
// pistons and the finger pads stay on them. Posture for a picture: the bones have their lengths and the pads their places.
// Frame: the trumpet's own, millimetres, +x to the bell, +y up, +z to the player's right.
import * as T from "three";
import adult from "../../../../data/anatomy/human/arm.json" with {type:"json"};
import {closeOn,graspingHand,mirrored,opposing,pads,reachFor,reaching,shirtCuff,workingHand,type Solid} from "../anatomy/graspingArm";
import {seatedPlayer} from "../anatomy/seated";
import {keepWhole} from "../anatomy/shortHairs";
import {wornSleeve} from "../anatomy/wornSleeve";
import type {Ray} from "../anatomy/handEnvelope";
import {COLUMN} from "../anatomy/openHead";
import {Surface} from "../celloHands";
import {opened,type Limb} from "./anatomy";
import {CASING,mouth,type Trumpet} from "./model";

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const {hypot}=Math;
const RIM={inside:8.6,outside:13.6},BREADTH=190,TALL=adult.stature_mm;

/** A place for a hand: its wrist, and the frame that carries hand coordinates (across, along the palm, out of its back) into the trumpet's. */
type Seat={at:V;turn:T.Quaternion};
/** `fingers` and `back` are the directions of the palm and of the back of the hand; the first is kept exactly. */
function seat(at:V,fingers:V,back:V):Seat{
  const y=fingers.clone().normalize(),z=back.clone().addScaledVector(y,-back.dot(y)).normalize();
  return{at,turn:new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(y.clone().cross(z),y,z))};
}
const into=(s:Seat,p:V)=>p.clone().sub(s.at).applyQuaternion(s.turn.clone().invert());
const turnInto=(s:Seat,d:V)=>d.clone().applyQuaternion(s.turn.clone().invert());

// The right hand stands over the buttons, a little ahead of the elbow. The left lies along the casings, thumb uppermost.
const RIGHT=seat(v(244,116,145),v(.28,.02,-.96),v(.05,1,.03));
const LEFT=seat(v(207,-72,-37),v(.707,.707,.05),v(.02,.05,-1));

/** The three casings as one body with round ends: what the left hand closes on, in the trumpet's frame. */
const casings:Solid=(()=>{
  const [a,,b]=CASING.x,off=(p:V)=>v(p.x-T.MathUtils.clamp(p.x,a,b),0,p.z);
  return{distance:p=>{const d=off(p);return hypot(d.x,d.z)-CASING.radius-.3;},
    out:p=>{const d=off(p);return d.lengthSq()>1e-9?d.normalize():v(0,0,p.z<0?-1:1);}};
})();

export type Player={root:T.Group;
  /** The hands alone, the whole player, or the body without clothes, skin and hands, which `breathe` fills. */
  pose(travel:readonly[number,number,number],show:"hands"|"body"|"inside"):void;
  /** Build the opened body, hidden, before `breathe` needs it. Undefined if it is there already. */
  open():T.Group|undefined;
  /** Bring the opened body to the player's body `b` of the solved take (`BODY` in take.ts). True if the picture changed. */
  breathe(b:Float32Array):boolean;
  /** Draw no single hair thinner than half a pixel, which is `pixel` wide at the face [mm]. */
  fine(pixel:number):void;
  /** The places of the opened body that carry a name, once it has been opened. */
  readonly names:readonly[string,V,number,number][];
  /** Both hands at a travel of the three buttons, as joints in the trumpet's frame: left first. */
  limbs(travel:readonly[number,number,number]):[Limb,Limb];dispose():void};
export function player(horn:Trumpet):Player{
  const root=new T.Group();root.name="Player";
  const m=mouth();

  // --- Right hand. Index, middle and ring finger on the buttons, the thumb between the first two casings under the
  // leadpipe, the little finger on the hook.
  const {stroke}=horn.bore,down=v(0,-1,0);
  const on=(d:number,target:V,press:V)=>reaching(d,into(RIGHT,target.clone().addScaledVector(press,-pads[d]!)),turnInto(RIGHT,press));
  const button=(i:number,u:number)=>on(i+1,horn.buttons[i]!.clone().add(v(0,-stroke*u,1.5)),down);
  const thumbAt=v(247.5,37,CASING.radius+1.2),thumbPress=v(0,.25,-1).normalize();
  const rest=[opposing(into(RIGHT,thumbAt),turnInto(RIGHT,thumbPress)),button(0,0),button(1,0),button(2,0),on(4,v(CASING.x[2]+30,m.y+23,m.z+2),v(-.1,-1,-.25).normalize())];
  const joint=v(-95,-196,0).add(m);                                     // half way between the shoulders
  const armR=reachFor(RIGHT.at,joint.clone().add(v(0,0,BREADTH)),v(40,-330,430));
  const right=workingHand(root,false,rest,[0,1,2].map(i=>({d:i+1,at:(u:number)=>button(i,u)})),into(RIGHT,armR.elbow));
  right.group.position.copy(RIGHT.at);right.group.quaternion.copy(RIGHT.turn);

  // --- Left hand: a right hand's grasp of the mirrored casings, mirrored back.
  const flip=(p:V)=>v(-p.x,p.y,p.z);
  const held:Solid={distance:p=>casings.distance(flip(p).applyQuaternion(LEFT.turn).add(LEFT.at)),
    out:p=>flip(turnInto(LEFT,casings.out(flip(p).applyQuaternion(LEFT.turn).add(LEFT.at))))};
  // The thumb lies across the bell's tube behind the first casing, tip down on the far side. The ring finger goes through the ring on
  // the third slide.
  const closed=closeOn(held,[.24,.22,.16,.20],flip(into(LEFT,v(CASING.x[0]-26,3,35))),flip(turnInto(LEFT,v(0,-1,-.3))));
  closed.rays[3]=reaching(3,flip(into(LEFT,horn.ring.clone().add(v(4,0,0)))));
  const grasp=mirrored(closed);
  const armL=reachFor(LEFT.at,joint.clone().add(v(0,0,-BREADTH)),v(10,-420,-220));
  const left=graspingHand(root,true);
  left.group.position.copy(LEFT.at);left.group.quaternion.copy(LEFT.turn);
  left.pose(grasp,into(LEFT,armL.elbow));

  // --- Sleeves, then the rest of the body in metres.
  const sleeves:T.Object3D[]=[];
  for(const [arm,s] of [[armR,RIGHT],[armL,LEFT]] as const){
    const sleeve=new T.Group(),span=v(1,0,0).applyQuaternion(s.turn);root.add(sleeve);sleeves.push(sleeve);
    const cuff=new Surface(sleeve,.86,false,true,0xffffff,1000);
    cuff.begin();shirtCuff(cuff,arm.wrist,arm.elbow,span);cuff.finish();
    wornSleeve(sleeve,{...arm,span,up:v(0,1,0),seed:s===LEFT?2.1:.6});
  }
  const person=new T.Group();person.scale.setScalar(1000);root.add(person);
  const metres=(p:V)=>p.clone().multiplyScalar(.001),up=v(-.06,1,0).normalize();
  const knee=v(.03,-.232*TALL*.001,0),shin=v(-.05,-.247*TALL*.001,0);
  const body=seatedPlayer(person,{left:metres(joint).add(v(0,0,-.001*BREADTH)),right:metres(joint).add(v(0,0,.001*BREADTH)),up,
    jaw:metres(m).add(v(-.0265,-.0385,-.021)),crown:v(-.02,.98,0),look:v(1,-.02,0),
    // From the lips to the frame of the sculpted head: the neck's column ends under the opened head's own vertebrae.
    column:[-138.5-COLUMN[0],189.5+COLUMN[1]],
    knees:[knee.clone().add(v(.02,0,-.02)),knee.clone().add(v(0,0,.02))],shins:[shin,shin.clone()],
    bearing:{point:metres(joint).add(v(0,0,2)),normal:v(1,0,0)},hem:-690,worn:true,collar:{lean:0,drop:22},hairline:true,closeUp:true});
  const strands=person.getObjectByName("Short hairs") as Parameters<typeof keepWhole>[0],hairs=keepWhole(strands);
  // Any glossier, and single hairs that lie along the line of sight glint white in the lamp behind the player.
  strands.material.roughness=.85;
  const shape={left:{shoulder:metres(armL.shoulder),elbow:metres(armL.elbow)},right:{shoulder:metres(armR.shoulder),elbow:metres(armR.elbow)}};
  body(shape);
  // The rim presses the lips back; inside the cup they bulge a little, and outside the skin folds round the brass.
  let portrait!:T.Mesh,bust:T.Object3D|undefined;
  person.traverse(o=>{
    if(o.name==="Jaw and head contour")bust=o;
    if(o.name!=="Portrait"||!(o instanceof T.Mesh))return;
    portrait=o;
    const p=o.geometry.getAttribute("position") as T.BufferAttribute,n=o.geometry.getAttribute("normal") as T.BufferAttribute,given=n.clone();
    const away=(i:number)=>hypot(1000*p.getY(i)-m.y,1000*p.getZ(i)-m.z);
    for(let i=0;i<p.count;i++){
      const x=1000*p.getX(i)-m.x,far=away(i);
      if(far>30||x<-30)continue;
      const most=far<RIM.inside?2.4-2.6*(far/RIM.inside)**4:far<RIM.outside?-.2:-.2+.75*(far-RIM.outside);
      if(x>most)p.setX(i,.001*(m.x+most));
    }
    p.needsUpdate=true;o.geometry.computeVertexNormals();
    // Away from the mouth nothing has moved, and the hair keeps the shading it came with.
    for(let i=0;i<p.count;i++)if(away(i)>36||1000*p.getX(i)<m.x-36)n.setXYZ(i,given.getX(i),given.getY(i),given.getZ(i));
  });
  const out=(s:Seat,r:Ray):Ray=>{
    const turn=(d:V)=>d.clone().applyQuaternion(s.turn);
    return{...r,joints:r.joints.map(q=>turn(q).add(s.at)) as Ray["joints"],across:turn(r.across),normal:turn(r.normal)};
  };
  // Across the wrist from the thumb to the little finger: the right hand's own first axis, the left hand's turned round.
  const span=(s:Seat,way:number)=>v(way,0,0).applyQuaternion(s.turn);
  const holding:Limb={rays:grasp.rays.map(r=>out(LEFT,r)),wrist:LEFT.at,elbow:armL.elbow,shoulder:armL.shoulder,span:span(LEFT,-1)};
  const playing:Omit<Limb,"rays">={wrist:RIGHT.at,elbow:armR.elbow,shoulder:armR.shoulder,span:span(RIGHT,1)};
  let bare=false,within:ReturnType<typeof opened>|undefined;
  const open=()=>{
    if(within)return;
    const side=v(0,0,1),crown=v(-.02,.98,0).normalize();
    within=opened(root,portrait,{mouth:m,look:crown.clone().cross(side),crown,joint,front:up.clone().cross(side),up,arms:[holding,playing]});
    within.root.visible=bare;return within.root;
  };
  return{root,open,
    pose(travel,show){
      const inside=show==="inside",whole=show!=="hands";
      if(!inside)right.pose(travel);
      if(person.visible!==whole)person.visible=whole;
      if(inside===bare)return;
      bare=inside;body(shape,undefined,inside?"bones":"skin");if(inside&&bust)bust.visible=false;
      for(const o of [right.group,left.group,...sleeves])o.visible=!inside;
      if(within)within.root.visible=inside;
    },
    breathe(b){const made=!!open();return within!.pose(b)||made;},
    fine(pixel){hairs(.0005*pixel);},
    get names(){return within?.names??[];},
    limbs(travel){
      const rays=[rest[0]!,...[0,1,2].map(i=>button(i,travel[i]!)),rest[4]!];
      return[holding,{...playing,rays:rays.map(r=>out(RIGHT,r))}];
    },
    dispose(){root.traverse(o=>{if(o instanceof T.Mesh){o.geometry.dispose();for(const q of [o.material].flat())(q as T.Material).dispose();}});}};
}
