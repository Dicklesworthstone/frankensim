// Surface anatomy for a foot borne on the heel. SI units, Y up,
// anterior towards -Z, lateral towards +X on the right. Radii describe
// an estimated adult envelope. These contours exert no extra forces.
import {MathUtils, Vector3} from "three";
import forefoot from "../../../../data/anatomy/human/forefoot.json" with {type:"json"};

const bell=(x:number)=>Math.exp(-x*x);
const ramp=MathUtils.smoothstep;

/** Metatarsal bases, heads and successive interphalangeal pivots to
 * the bony tip. The lever owns the ball position. The bones keep their
 * lengths under heel rotation and share pivots with skin and tendon. */
export function metatarsalRays(ball:number,right:boolean){
  const side=right?1:-1,space=forefoot.joint_space_mm*.001;
  const local=(p:number[])=>new Vector3(side*p[0]!,p[1]!,-p[2]!).multiplyScalar(.001);
  return forefoot.rays.map(ray=>{
    const tail=local(ray.base_mm),head=local(ray.head_mm);
    head.z-=ball;
    const points=[head],yaw=side*MathUtils.degToRad(ray.yaw_deg);
    for(const [i,length] of ray.phalanx_mm.entries()){
      const a=MathUtils.degToRad(ray.pitch_deg[i]!);
      const axis=new Vector3(Math.sin(yaw)*Math.cos(a),Math.sin(a),-Math.cos(yaw)*Math.cos(a));
      points.push(points[i]!.clone().addScaledVector(axis,length*.001*forefoot.length_scale+space));
    }
    return {tail,head,points,space,r:ray.bone_radius_mm*.001,padRadius:ray.pad_radius_mm*.001};
  });
}

/** Relief in the moving tibial frame, centred at the ankle mortise.
 * The lateral malleolus sits lower and farther back than the medial one.
 * Flanking hollows distinguish the calcaneal tendon from the two bones.
 * Call after fairing the junction, so the prominences follow the bones
 * during plantarflexion instead of moving with a ring of the instep.
 * Returns a fractional tint at the folds and bony landmarks. */
export function ankleContour(p:Vector3,right:boolean,contraction:number){
  const {x,y,z}=p;
  if(y<-.055||y>.38||z<-.079)return 0;
  const side=right?1:-1,lateral=x*side>0;
  const flank=ramp(Math.abs(x),.009,.025);
  const prominence=flank*bell((y-(lateral?-.008:.004))/.014)
    *bell((z-(lateral?.006:-.002))/.012);
  const hollow=flank*bell((y-.021)/.029)*bell((z-.016)/.019);
  const back=ramp(z,.004,.028)*bell((y-.045)/.074);
  const cord=bell(x/.008);
  const anterior=ramp(-z,.012,.029)*(1-ramp(-z,.044,.078));
  const front=anterior*bell((y-.024)/.092);
  const dorsiflexor=front*bell((x*side+.004-.095*y)/.006);
  const level=y+.006-x*side*.14+z*.075;
  const fold=front*(bell(level/.0038)+.54*bell((level-.009)/.0024));
  // Tibial crest, the muscle just lateral to it, and the two bellies
  // of gastrocnemius. The medial belly extends farther distally.
  const shin=anterior*ramp(y,.02,.105)*(1-ramp(y,.27,.365));
  const ridge=bell((x*side+.007)/.009);
  const calf=bell((y-(lateral?.26:.22))/.083);
  const belly=ramp(z,.015,.047)*calf*bell((Math.abs(x)-.019)/.017);
  p.x+=Math.sign(x)*(.008*prominence-.004*hollow-.002*back*flank
    +.003*calf*flank*(lateral?.53:1));
  p.z+=back*((.0032+.0015*contraction)*cord-.0023*(1-cord))
    -.0021*dorsiflexor+.0011*fold+(.0034+.001*contraction)*belly
    -shin*(.0026*ridge+.0038*bell((x*side-.013)/.012));
  return .32*prominence+.43*hollow+.58*fold+.068*shin*(1-ridge);
}

/** Dorsal extensor paths diverge across the metatarsals from the
 * retinaculum. Use the player's actual head locations, including the
 * shorter lateral rays. No effect on the loaded plantar surface. */
export function dorsalContours(heads:readonly Vector3[]){
  return (p:Vector3,dorsal:number)=>{
    const z=-p.z;
    if(z<.05||z>.21||dorsal<=0)return 0;
    const weight=dorsal*dorsal*ramp(z,.05,.085)*(1-ramp(z,.189,.21));
    let relief=0,fold=0;
    for(const [i,q] of heads.entries()){
      const t=(z-.05)/(-q.z-.05);
      const x=MathUtils.lerp((i-2)*.005,q.x,t);
      const at=(p.x-x)/(i===0?.004:.003);
      const end=1-ramp(t,.90,1.08);
      relief+=end*bell(at)*(i===0?.00185:.0012);
      // Between rays the thin dorsal layer dips either side of the
      // extensor cord. Keep those furrows away from the ball and sole.
      const trough=bell((Math.abs(at)-1.58)/.91)*end;
      relief-=.00044*trough;
      const joint=bell((z+q.z)/.011)*bell(at*.42);
      relief+=.0023*joint;
      fold+=joint+.45*trough;
    }
    p.y+=weight*relief;
    return weight*fold;
  };
}

/** Dorsal relief of the toe. Place the joint folds by arc length on
 * the flexed chain, not halfway down every toe. Only one IP joint
 * on the hallux. The two smaller phalanges of each other toe share
 * a low mound, with a shallow secondary crease before the nail bed.
 * Coordinates are the axial fraction and unit cross-section. */
export function toeDorsum(points:readonly Vector3[],radius:number){
  const lengths=points.slice(1).map((p,i)=>p.distanceTo(points[i]!));
  const length=lengths.reduce((a,b)=>a+b,0);
  const hallux=lengths.length===2;
  const first=lengths[0]!/length,last=1-lengths.at(-1)!/length;
  const edge=1.041,bed=hallux?.30:.207;
  const start=edge-bed;
  return {edge,bed,relief(s:number,u:number,d:number){
    const top=Math.max(0,d)**2;
    const crease=(s-first-.032*u*u+.013*u)*length;
    const bend=(s-last-.018*u*u-.006*u)*length;
    const joint=bell(crease/.0054)+(hallux?0:.53*bell(bend/.0038));
    const fold=bell(crease/.00099)+.62*bell((crease-.0026)/.00082)
      +(hallux?0:.47*bell((bend+.0011)/.00091));
    // Proximal and lateral folds surround the recessed nail plate.
    const root=(s-start-.07*u*u)*length;
    const side=(Math.abs(u)-.68)*radius;
    const rim=bell(root/.0014)*bell(u/.62)
      +bell(side/.0013)*ramp(root,-.001,.003)*(1-ramp(s,.975,edge));
    const groove=bell((root-.0013)/.00068)*bell(u/.62);
    const height=top*(.00105*joint-.00079*fold+.00066*rim-.0003*groove);
    const tint=top*(.27*fold+.23*groove+.11*rim);
    return {height,tint,joint};
  }};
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
