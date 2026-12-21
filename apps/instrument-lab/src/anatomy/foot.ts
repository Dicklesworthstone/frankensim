// Surface anatomy for a foot borne on the heel. SI units, Y up,
// anterior towards -Z, lateral towards +X on the right. Radii describe
// an estimated adult envelope. These contours exert no extra forces.
import {MathUtils, Vector3} from "three";

const bell=(x:number)=>Math.exp(-x*x);
const ramp=MathUtils.smoothstep;

/** Relief in the moving tibial frame, centred at the ankle mortise.
 * The lateral malleolus sits lower and farther back than the medial one.
 * Flanking hollows distinguish the calcaneal tendon from the two bones.
 * Call after fairing the junction, so the prominences follow the bones
 * during plantarflexion instead of moving with a ring of the instep.
 * Returns a fractional tint at the folds and bony landmarks. */
export function ankleContour(p:Vector3,right:boolean,contraction:number){
  const {x,y,z}=p;
  if(y<-.055||y>.235||z<-.079)return 0;
  const side=right?1:-1,lateral=x*side>0;
  const flank=ramp(Math.abs(x),.009,.025);
  const prominence=flank*bell((y-(lateral?-.007:.004))/.015)
    *bell((z-(lateral?.006:-.002))/.014);
  const hollow=flank*bell((y-.026)/.032)*bell((z-.016)/.021);
  const back=ramp(z,.004,.028)*bell((y-.045)/.074);
  const cord=bell(x/.008);
  const front=ramp(-z,.012,.029)*bell((y-.024)/.092);
  const dorsiflexor=front*bell((x*side+.004-.095*y)/.006);
  const fold=front*bell((y+.006-x*side*.14)/.0028);
  p.x+=Math.sign(x)*(.0065*prominence-.0028*hollow-.002*back*flank);
  p.z+=back*((.0032+.0015*contraction)*cord-.0023*(1-cord))
    -.0021*dorsiflexor+.0011*fold;
  return .28*prominence+.16*hollow+.38*fold;
}

/** Dorsal extensor paths diverge across the metatarsals from the
 * retinaculum. Use the player's actual head locations, including the
 * shorter lateral rays. No effect on the loaded plantar surface. */
export function dorsalContours(heads:readonly Vector3[]){
  return (p:Vector3,dorsal:number)=>{
    const z=-p.z;
    if(z<.05||z>.21||dorsal<=0)return 0;
    const weight=dorsal*dorsal*ramp(z,.05,.085);
    let relief=0,fold=0;
    for(const [i,q] of heads.entries()){
      const t=(z-.05)/(-q.z-.05);
      const x=MathUtils.lerp((i-2)*.005,q.x,t);
      const at=(p.x-x)/(i===0?.004:.003);
      const end=1-ramp(t,.82,1.1);
      relief+=end*bell(at)*(i===0?.00185:.0012);
      const joint=bell((z+q.z)/.011)*bell(at*.42);
      relief+=.0017*joint;
      fold+=joint;
    }
    p.y+=weight*relief;
    return weight*fold;
  };
}

/** Line of the phalanges through each joint. Hermite interpolation
 * rounds the transition in the skin while keeping every joint centre.
 * Continue the last axis through the tip rather than lifting all the
 * distal pads to the height of the flexed proximal joint. */
export function toeAxis(joints:readonly Vector3[]){
  const last=joints.length-1;
  const length=[0];
  for(let i=1;i<=last;i++)length.push(length[i-1]!+joints[i]!.distanceTo(joints[i-1]!));
  const tangent=joints.map((_,i)=>{
    const a=Math.max(0,i-1),b=Math.min(last,i+1);
    return joints[b]!.clone().sub(joints[a]!).divideScalar(length[b]!-length[a]!);
  });
  return (s:number)=>{
    const d=s*length[last]!;
    if(s>=1)return joints[last]!.clone().addScaledVector(tangent[last]!,d-length[last]!);
    let i=0;
    while(i<last-1&&d>length[i+1]!)i++;
    const h=length[i+1]!-length[i]!,t=(d-length[i]!)/h;
    return joints[i]!.clone().lerp(joints[i+1]!,t*t*(3-2*t))
      .addScaledVector(tangent[i]!,h*t*(1-t)**2)
      .addScaledVector(tangent[i+1]!,h*t*t*(t-1));
  };
}
