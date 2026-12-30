// Kinematic seated study. Vectors are in metres. Knee directions are
// posture inputs. Torso, thigh and shank scale with the same adult as
// the arms (Hall, Basic Biomechanics, Appendix D, source in arm.json).
// The drape is illustrative and supplies no reaction to the instrument.
import * as T from "three";
import adult from "../../../../data/anatomy/human/arm.json" with {type:"json"};
import {playerTorso,run,type Seat} from "./playerTorso";
import {wornTrouser} from "./wornTrouser";

const height=adult.stature_mm*.001;
const {PI,sin,cos}=Math;
const {lerp,smoothstep}=T.MathUtils;
type Vec=T.Vector3;

// Round the knee in the plane of flexion. Interpolate the width
// independently of the depth so the shin tapers below the calf.
function trousers(parent:T.Group,hip:Vec,direction:Vec,up:Vec,shin?:Vec){
  const thigh=direction.clone().normalize(),side=up.clone().cross(thigh).normalize();
  const knee=hip.clone().addScaledVector(thigh,.232*height);
  const down=shin?.clone().normalize()??up.clone().negate(),axis=thigh.clone().cross(down).normalize();
  const bend=thigh.angleTo(down),radius=.085,run=radius*Math.tan(bend*.5);
  const start=knee.clone().addScaledVector(thigh,-run);
  const center=start.clone().addScaledVector(axis.clone().cross(thigh),radius);
  const p:number[]=[],rgb:number[]=[],faces:number[]=[];
  const tint=new T.Color(0x1c292f),across=new T.Vector3(),point=new T.Vector3();
  const level=hip.dot(up);
  const n=48;
  function section(at:Vec,tangent:Vec,width:number,depth:number,fold:number){
    across.crossVectors(tangent,side);
    const offset=p.length/3;
    for(let j=0;j<n;j++){
      const a=2*PI*j/n,c=cos(a),s=sin(a);
      const gather=fold*sin(3*a+at.dot(thigh)*130+at.dot(up)*83);
      const seam=Math.abs(s)<.04;
      const f=1+.014*cos(7*a)+gather+.009*cos(13*a);
      point.copy(at).addScaledVector(side,c*width*f).addScaledVector(across,s*depth*f);
      point.toArray(p,p.length);
      const k=(seam?.48:.88+.1*cos(4*a)+gather)*(.14+.86*smoothstep(point.dot(up)-level,-.35,-.07));
      rgb.push(k*tint.r,k*tint.g,k*tint.b);
      if(!offset)continue;
      const b=offset+j,d=offset+(j+1)%n;
      faces.push(b-n,d-n,b,d-n,d,b);
    }
  }
  for(let i=0;i<=32;i++){
    const t=i/32;
    section(hip.clone().lerp(start,t),thigh,lerp(.106,.069,t),lerp(.099,.077,t),.019*sin(t*PI));
  }
  for(let i=1;i<=24;i++){
    const a=bend*i/24;
    const at=start.clone().sub(center).applyAxisAngle(axis,a).add(center);
    section(at,thigh.clone().applyAxisAngle(axis,a),.069,.077,.026*sin(i*PI/24));
  }
  for(let i=1;i<=36;i++){
    const t=i/36,calf=.007*sin(PI*t);
    const at=knee.clone().addScaledVector(down,lerp(run,.247*height,t));
    section(at,down,lerp(.069,.05,t)+calf,lerp(.077,.049,t)+calf,.028);
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(p,3));
  g.setAttribute("color",new T.Float32BufferAttribute(rgb,3));
  g.setIndex(faces);
  g.computeVertexNormals();
  const cloth=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness:.83}));
  cloth.castShadow=cloth.receiveShadow=true;
  parent.add(cloth);
}

/** `shins` point from each knee to its ankle. Without them the shins hang straight down. `worn` lays the trousers in folds. */
export function seatedPlayer(parent:T.Group,seat:Seat & {knees:[Vec,Vec];shins?:[Vec,Vec];worn?:boolean}){
  const group=new T.Group();
  parent.add(group);
  const mid=seat.left.clone().lerp(seat.right,.5);
  const half=seat.right.clone().sub(mid),right=half.clone().normalize();
  const up=seat.up.clone().normalize();
  const upright=seat.hem!==undefined,wide=upright?.075:.09;
  const hips=mid.clone().addScaledVector(up,-.3*height).addScaledVector(right,upright?0:-.033);
  const legs=new T.Group();
  group.add(legs);
  for(const [i,k] of seat.knees.entries()){
    const out=right.clone().multiplyScalar(i===0?-1:1),hip=hips.clone().addScaledVector(out,wide);
    if(seat.worn){
      const knee=hip.clone().addScaledVector(k.clone().normalize(),.232*height),down=seat.shins?.[i]?.clone().normalize()??up.clone().negate();
      wornTrouser(legs,{hip,knee,ankle:knee.clone().addScaledVector(down,.247*height),up,out,seed:2.3*i+.7});
    }else trousers(legs,hip,k,up,seat.shins?.[i]);
  }
  // The upper body leans towards the raised knee. Let the shoulder
  // panels follow the two actual joint centres under the sleeves.
  if(!upright)half.applyAxisAngle(right.clone().cross(up),.225);
  const suit=playerTorso(group,{...seat,left:mid.clone().sub(half),right:mid.clone().add(half)});
  // A small share of the change in sight line reaches the head.
  // Pivot at the neck, with the lower attachment inside the collar.
  const head=group.getObjectByName("Portrait");
  const {throat=0,collar}=seat;
  const pivot=mid.clone().addScaledVector(up,collar?.115:.14).addScaledVector(right,collar?.001*(throat+run(115,collar.lean)):-.05);
  const rest=seat.look.clone().normalize(),line=new T.Vector3(),straight=new T.Quaternion();
  // Under the skin only the shoulder girdle, ribs and neck are drawn.
  return (pose?:Parameters<typeof suit>[0],focus?:Vec,layer:Parameters<typeof suit>[1]="skin")=>{
    group.visible=!!pose;
    legs.visible=layer==="skin";
    if(pose)suit(pose,layer);
    if(head&&focus){
      line.subVectors(focus,pivot).normalize();
      head.quaternion.setFromUnitVectors(rest,line).slerp(straight,.59);
      head.position.copy(pivot).applyQuaternion(head.quaternion).negate().add(pivot);
    }
  };
}
