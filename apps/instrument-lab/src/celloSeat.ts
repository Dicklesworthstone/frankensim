// The seated cellist. The solver holds the instrument on tissue at three
// places (player_supports in tools/cello_shell.py): the two lower ribs and
// the upper back. The drawn knees and chest meet the wood there, and the
// feet stand on the floor of the hall. Trunk, thigh and shank scale with the
// same adult as the arms. The clothes, the head and the chair are drawn only.
// Metres in the instrument frame: x to the player's left, y up, z out of the
// front plate.
import * as T from "three";
import {mergeVertices} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import adult from "../../../data/anatomy/human/arm.json" with {type:"json"};
import {seatedPlayer} from "./anatomy/seated";
import {keepWhole} from "./anatomy/shortHairs";
import {SHOULDERS,type Posture} from "./celloAnatomy";
import type {Layer} from "./celloHands";
import {oxford} from "./steinwayOxford";

type V=T.Vector3;
const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const height=adult.stature_mm*.001;
const THIGH=.232*height,SHANK=.247*height,HIP=.075;
/** Centres of the solver's two knee circles on the lower ribs. */
const RIB=v(.214,-.355,-.061);
/** Half the width of the thigh in cloth just above the knee. */
const CLOTH=.069;
const LEAN=.03;
/** Height of the instrument's origin above the floor on the usual length of endpin. */
export const STAND=.88;
/** Along the seated player's spine. */
export const UPRIGHT=v(0,Math.cos(LEAN),Math.sin(LEAN));

function tube(parent:T.Object3D,points:V[],radius:number,material:T.Material){
  const path=new T.CatmullRomCurve3(points,false,"centripetal");
  const bar=new T.Mesh(new T.TubeGeometry(path,8*points.length,radius,16,false),material);
  bar.castShadow=bar.receiveShadow=true;
  parent.add(bar);
}

// An upholstered panel. x runs across, y through it, z along it. Round every
// edge, fill the cushion towards its middle, then bend it about z.
function pad(parent:T.Object3D,place:T.Matrix4,width:number,depth:number,thick:number,bow:number,material:T.Material){
  const box=new T.BoxGeometry(width,thick,depth,36,8,30),round=.46*thick,corner=2.1*round;
  box.deleteAttribute("uv");box.deleteAttribute("normal");
  const g=mergeVertices(box,1e-6),at=g.getAttribute("position"),p=v(),core=v();
  const inner=v(width/2-corner,thick/2-round,depth/2-corner),outer=inner.clone().negate();
  for(let i=0;i<at.count;i++){
    p.fromBufferAttribute(at,i);
    // Wide corners in plan, a tight roll at the piping.
    core.copy(p).clamp(outer,inner);
    p.sub(core);
    const plan=Math.hypot(p.x,p.z),edge=Math.min(1,plan/corner);
    if(plan>corner){p.x*=corner/plan;p.z*=corner/plan}
    p.y=Math.sign(p.y)*Math.min(Math.abs(p.y),round*Math.sqrt(1-edge**4));
    p.add(core);
    const u=2*p.x/width,w=2*p.z/depth;
    p.y+=Math.sign(p.y)*.18*thick*Math.max(0,1-u**4)*Math.max(0,1-w**4)+bow*u*u;
    at.setXYZ(i,p.x,p.y,p.z);
  }
  g.applyMatrix4(place);
  g.computeVertexNormals();
  const panel=new T.Mesh(g,material);
  panel.castShadow=panel.receiveShadow=true;
  parent.add(panel);
}

/** Orchestra chair in metres, player facing +Z. */
export function chair(parent:T.Object3D,floor:number,top:number,front:number,
    hide:T.Material=new T.MeshPhysicalMaterial({color:0x1b1517,roughness:.5,sheen:.25})){
  const steel=new T.MeshPhysicalMaterial({color:0x17181a,metalness:.72,roughness:.34,clearcoat:.5,clearcoatRoughness:.3});
  const back=front-.42,half=.205,tread=floor+.011;
  pad(parent,new T.Matrix4().makeRotationX(.035).setPosition(0,top-.027,front-.21),.45,.43,.054,.004,hide);
  pad(parent,new T.Matrix4().makeRotationX(1.42).setPosition(0,top+.30,back-.052),.42,.20,.034,.030,hide);
  for(const s of [-1,1]){
    tube(parent,[v(s*(half+.02),tread,front+.012),v(s*half,top-.064,front-.05)],.011,steel);
    // The back leg runs up in one piece and carries the back rest.
    tube(parent,[v(s*(half+.012),tread,back-.085),v(s*half,top-.09,back+.012),v(s*half,top+.03,back-.004),
      v(s*(half-.008),top+.36,back-.073)],.011,steel);
    tube(parent,[v(s*half,top-.062,front-.05),v(s*half,top-.062,back+.006)],.009,steel);
    for(const z of [front+.012,back-.085]){
      const foot=new T.Mesh(new T.CylinderGeometry(.0145,.0155,.022,20),hide);
      foot.position.set(s*(half+(z>back?.02:.012)),floor+.0112,z);
      parent.add(foot);
    }
  }
  for(const z of [front-.05,back+.006])tube(parent,[v(-half,top-.062,z),v(half,top-.062,z)],.009,steel);
}

/** Whether the player's back stands in front of what the camera looks at.
 * Beside the player it does not, however near the camera is. */
export function behindPlayer(camera:V,target:V){
  return camera.z-target.z<-Math.max(.4,.6*camera.distanceTo(target));
}

/** A cellist behind the instrument whose arms are the solver's. Returns the
 * drawing for one posture, hidden without one. `pixel` is the size of a
 * pixel at the player [m]. */
export function cellist(parent:T.Object3D,floor:number){
  const root=new T.Group();
  root.name="Seated cellist";
  root.visible=false;
  parent.add(root);
  const right=v(-1,0,0),up=UPRIGHT,front=up.clone().cross(right);
  const [left,other]=[1,-1].map(s=>v(s*SHOULDERS.x,SHOULDERS.y,SHOULDERS.z)) as [V,V];
  const mid=left.clone().lerp(other,.5);
  const offset=(x:number,y:number,z:number)=>v().addScaledVector(right,x).addScaledVector(front,y).addScaledVector(up,z);
  const hips=mid.clone().addScaledVector(up,-.3*height);

  // Hidden with the clothes when the page looks under the skin.
  const outer=new T.Group();
  root.add(outer);
  const shoes=[1,-1].map(s=>{const g=new T.Group();outer.add(g);oxford(g,{bronze:new T.MeshStandardMaterial({color:0x8a6a3c,metalness:.8,roughness:.4})},-s);return g;});
  const sole=-new T.Box3().setFromObject(shoes[0]!).min.y,ANKLE=.072;
  const knees:V[]=[],shins:V[]=[];
  for(const [i,s] of [1,-1].entries()){
    // Player's left first. The shank stands upright on the shoe. Turn the
    // thigh out until its cloth rests on the rim of the lower bout.
    const hip=hips.clone().add(v(s*HIP,0,0)),drop=hip.y-(floor+ANKLE+SHANK);
    const run=Math.sqrt(THIGH**2-drop**2);
    let turn=.6;
    for(let k=0;k<24;k++){
      const reach=RIB.z-hip.z+CLOTH*Math.sin(turn);
      turn=Math.atan((RIB.x-HIP+CLOTH*Math.cos(turn))/reach);
    }
    const knee=hip.clone().add(v(s*run*Math.sin(turn),-drop,run*Math.cos(turn)));
    const shoe=shoes[i]!;
    shoe.rotation.y=s*(.36*turn)+Math.PI;
    shoe.position.set(knee.x,floor+sole,knee.z).add(v(0,0,.006).applyQuaternion(shoe.quaternion));
    knees.push(knee.clone().sub(hip));
    shins.push(v(0,-SHANK,0));
  }
  chair(outer,floor,hips.y-.099,hips.z+.10);
  // The scroll passes the left ear. The head looks along the string
  // over the player's left hand.
  const sit=seatedPlayer(root,{left,right:other,up,throat:50,collar:{lean:.3,drop:38},hairline:true,closeUp:true,
    jaw:mid.clone().add(offset(.050,.104,.147)),crown:offset(.10,.02,.99),look:offset(-.14,.92,-.36),
    knees:knees as [V,V],shins:shins as [V,V],worn:true,
    bearing:{point:mid.clone().addScaledVector(right,2),normal:front},hem:-590});
  const focus=v();
  const hairs=keepWhole(root.getObjectByName("Short hairs") as Parameters<typeof keepWhole>[0]);
  return (pose?:Posture,layer:Layer="skin",pixel=0)=>{
    root.visible=!!pose;
    if(!pose)return;
    outer.visible=layer==="skin";
    hairs(.5*pixel);
    focus.copy(pose.left.digits[1]!.origin).lerp(pose.frog,.35);
    sit(pose,focus,layer);
  };
}
