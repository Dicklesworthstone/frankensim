import { MathUtils, Vector3 as V } from "three";
import type { Digit, Gesture } from "./celloPlayer.ts";
import type { Assembly } from "./celloLiveStage.ts";
import { anatomy, SPLAY, type Mount } from "./celloAnatomy.ts";

const {clamp,lerp,smoothstep}=MathUtils;
const point=([x,y,z]:[number,number,number])=>new V(x,z,-y);
type Support=Pick<Assembly,"posture"|"nut"|"bridge"|"board"|"spacing"|"radii"|"slope"|"hair"> &
  {pluck?:Assembly["pluck"] & {from?:number;mount?:Mount};wires:{length:number}[],fingerTensions?:boolean};

/** A free finger can pass across or strike a second wire while both
 * hands remain in position. The targets are the unloaded ends of the
 * digits, in the instrument frame. Keep their forces off the bow hand. */
export type FreeDigits={
  mask:number;
  /** A separate indication of the bow hand leaving its grip if a stop
   * limits the player's reach along the string. */
  away?:number;
  targets:Map<number,{tip:V;weight:number;force:number;depth:number}>;
};

// The real-time flexor works in a local section of the fingerboard.
// Mount its distal tangent and loaded pad in the seated player's frame.
// The full lengths include tissue. Close the first two links at the DIP
// without stretching them, allowing the tip to turn at full extension.
function bend([a,b,c]:Gesture["card"]["bones"][number],reach:number,down:number,tip:number):Digit["angles"] {
  const d=Math.hypot(reach,down), phi=Math.atan2(down,reach);
  // At a compact reach the projected tangent can demand a backwards
  // DIP or an overfolded PIP. Bound it by the limiting triangles with
  // links two and three straight, or with a 110 degree middle joint.
  const turn=(end:number,base2:number)=>Math.acos(clamp((d*d+end*end-base2)/(2*d*end),-1,1));
  const straight=turn(b+c,a*a);
  const folded=turn(c,a*a+b*b+2*a*b*Math.cos(110*Math.PI/180));
  tip=clamp(tip,phi+Math.max(straight,folded),phi+turn(c,(a+b)**2));
  const x=reach-c*Math.cos(tip), y=down-c*Math.sin(tip);
  const pip=Math.acos(clamp((x*x+y*y-a*a-b*b)/(2*a*b),-1,1));
  const mcp=Math.atan2(y,x)-Math.atan2(b*Math.sin(pip),a+b*Math.cos(pip));
  return [mcp,pip,tip-pip-mcp];
}

// The flexor reports the resting pad coordinate. The wave path also
// includes the rocking of the wrist. Read that displacement back from
// the speaking length so it follows the actual depth, phase and attack.
export function stoppingMotion(board:number,p:Float32Array) {
  let moment=0, load=0;
  const offsets=Array.from({length:4},(_,i)=>{
    const k=36+10*i, mask=p[k]! & p[35]!;
    if(!mask || p[k+5]!<.96 || !(p[k+6]!>0))return;
    let sum=0,count=0;
    for(let j=0;j<4;j++)if(mask & (1<<j)){
      const shift=board*(1-p[7*j]!)-p[k+1]!;
      // The old reflection can still be in flight when a new digit
      // lands. Wrist::at permits 6 mm, plus 0.5 mm placement tolerance.
      if(Math.abs(shift)<=.0065){sum+=shift;count++;}
    }
    if(!count)return;
    const delta=sum/count;
    moment+=delta*p[k+6]!;
    load+=p[k+6]!;
    return delta;
  });
  return {roll:load ? moment/load : 0,offsets};
}

/** Mount the worklet's pose in the same coordinates as a CEL1 frame.
 * Nothing here drives the audio. Both load cells, the two thumbs and
 * all four contacts on the handle come directly from the grip solve. */
export function liveHands(body:Support){
  const card=body.posture, origin=new V(...card.origin);
  const basis=card.basis.map(t=>new V(...t));
  const nut=body.nut.map(point), bridge=body.bridge.map(point);
  const wire=(i:number,t:number)=>nut[i]!.clone().lerp(bridge[i]!,t);
  const carry=body.pluck&&plucking(body.pluck);
  return (p:Float32Array,free?:FreeDigits,palmShift=0):Gesture=>{
    function grip(k:number):Digit {
      return {angles:[p[k]!,p[k+1]!,p[k+2]!],depth:p[k+3]!,force:p[k+4]!,
        pulls:[p[k+5]!,p[k+6]!,p[k+7]!,p[k+8]!],yaw:0,travel:0,mask:0};
    }
    // The anchor translates the whole knuckle arch. Each finger can
    // spread and cross strings independently, including a shared stop.
    const station=p[28]!+.0675;
    const {roll,offsets}=stoppingMotion(body.board,p);
    const side=-(p[84]!+p[85]!+p[86]!+p[87]!)/8+palmShift;
    const left=card.knuckles.map(([u,s,h],i):Digit=>{
      const k=36+i*10, x=p[k+1]!, t=(x+(offsets[i]??roll))/body.board;
      const lane=clamp(1.5-p[84+i]!/body.spacing,0,3), j=Math.min(2,Math.floor(lane));
      const at=wire(j,t).lerp(wire(j+1,t),lane-j).sub(origin);
      const r=lerp(body.radii[j]!,body.radii[j+1]!,lane-j);
      let across=u+side-at.dot(basis[0]!), along=at.dot(basis[1]!)-station-roll-s;
      const travel=p[k+5]!*body.slope*x;
      let depth=p[k+8]!+p[k+9]!,force=p[k+6]!;
      let down=h-at.dot(basis[2]!)-r+travel+depth-p[148+i]!;
      const target=free?.targets.get(i);
      if(target){
        const dest=target.tip.clone().sub(origin),w=target.weight;
        across=lerp(across,u+side-dest.dot(basis[0]!),w);
        along=lerp(along,dest.dot(basis[1]!)-station-roll-s,w);
        down=lerp(down,h-dest.dot(basis[2]!),w);
        depth=lerp(depth,target.depth,w);
        force=lerp(force,target.force,w);
      }
      const tip=p[k+2]!+p[k+3]!+p[k+4]!;
      const j0=152+4*i;
      const pulls:Digit["pulls"]=body.fingerTensions
        ? [p[j0]!,p[j0+1]!,p[j0+2]!,p[j0+3]!]
        : [p[k+7]!,0,0,0];
      return {angles:bend(card.bones[i]!,Math.hypot(across,along),down,tip),
        depth,travel,force,pulls,mask:p[k]!,yaw:Math.atan2(along,across)};
    });
    left.push(grip(92));
    const right=[101,110,119,128,137].map(grip);

    // The ribbon is a common tangent of the round string sections.
    // In a crossing it pivots on the crown, through each double stop.
    const points=body.wires.map(({length},i)=>wire(i,1-p[4]!/length));
    const passPoints=free?.away?body.wires.map(({length},i)=>wire(i,1-p[4+7*i]!/length)):points;
    function tangent(i:number){
      const a=points[i]!,b=points[i+1]!, dx=b.x-a.x,dz=a.z-b.z;
      return Math.atan2(dz,dx)-Math.asin((body.radii[i+1]!-body.radii[i]!)/Math.hypot(dx,dz));
    }
    const a=tangent(0),b=tangent(1),c=tangent(2);
    const arc=[a+(a-b)/2,a,(a+b)/2,b,(b+c)/2,c,c+(c-b)/2];
    const crossing=clamp(2*p[33]!,0,6), j=Math.min(5,Math.floor(crossing));
    const angle=lerp(arc[j]!,arc[j+1]!,crossing-j);
    const stick=new V(Math.cos(angle),0,-Math.sin(angle)), out=new V(-stick.z,0,stick.x);
    const centre=points.reduce((sum,q)=>sum.add(q),new V()).multiplyScalar(.25);
    const height=Math.max(...points.map((q,i)=>q.dot(out)+body.radii[i]!));
    // A bow in flight turns about the thumb and lifts its free end.
    const near=body.hair===0, flight=near?80:152, way=near?1:-1;
    const suspended=p[flight]!>=0;
    // The hand lets go before the string is free. The hair stays down until
    // the last tenth of a newton has gone. A bow held at the other end is
    // drawn by its own stage, which lifts it at once.
    const load=near?0:p.subarray(76,84).reduce((sum,force)=>sum+Math.max(0,force),0);
    const tilt=suspended?p[flight+1]!:0;
    const lift=suspended?p[flight]!:(p[147]!>0 || p[34] ? 0 : .004*clamp(1-10*load,0,1));
    // For a reversed mount the origin is at the handle (hair offset 0).
    // Lift is measured at the wire. The grip instead rotates about the
    // opposing thumb, only a short distance from the frog.
    const lever=card.thumbAt??0;
    const frog=centre.clone().addScaledVector(stick,p[3]!-body.hair)
      .addScaledVector(out,height-centre.dot(out)+(suspended?-lever*Math.sin(tilt):lift));
    if(tilt)frog.addScaledVector(stick,way*lever*(Math.cos(tilt)-1));
    const gesture={card:{...card,duration:0,step:0,stride:p.length},
      frog:frog.toArray(),angle:angle+way*tilt,lift,side,station,roll,
      pressure:p[147]!,intention:p[146]!,left,right};
    carry?.(gesture,p,passPoints,stick,out,free);
    return gesture;
  };
}

// The bow hand plucks with its index finger, in the pose the finger has in
// the solver, and keeps the bow in the others. Its way there and back
// follows the place the solver reports. At the string the end of the finger
// follows the solved path of the pad. The solver waits for the return
// between two plucks and gives no path for it, so that part is only drawn.
function plucking({finger,at,from=.0885,mount}:NonNullable<Support["pluck"]>){
  const [a,b,c,azimuth]=finger.slice(21) as [number,number,number,number];
  const flexed=[-a,a-b,b-c], open=Math.abs(azimuth)-Math.atan(SPLAY[0]!);
  const pad=1.7*finger[17]!, ready=[-.012,.012];
  let over=ready;
  return (g:Gesture,p:Float32Array,points:V[],stick:V,out:V,free?:FreeDigits)=>{
    const away=Math.max(free?.away??0,smoothstep(p[4]!,from,at-.0005));
    if(!away){over=ready;return;}
    const index=g.right[0]!;
    index.angles=index.angles.map((x,j)=>lerp(x,flexed[j]!,away)) as Digit["angles"];
    index.yaw=away*open;
    index.depth*=1-away;
    let lane=clamp(p[33]!,0,3), force=0, passing=false;
    for(let i=0;i<4;i++){
      if((free?.mask??0)&(1<<i))continue;
      const [along,up,,,f,h]=p.subarray(156+6*i,162+6*i) as unknown as number[];
      if(!along&&!up || passing&&Math.hypot(f!,h!)<force)continue;
      passing=true;
      lane=i;
      force=Math.hypot(f!,h!);
      over=[along!,up!];
    }
    if(!passing)over=over.map((x,j)=>lerp(x,ready[j]!,.35));
    index.force=lerp(index.force,force,away);
    const j=Math.min(2,Math.floor(lane));
    const target=points[j]!.clone().lerp(points[j+1]!,lane-j)
      .addScaledVector(stick,-over[0]!).addScaledVector(out,over[1]!-pad);
    const tip=anatomy(g,mount).right.digits[0]!.tip;
    g.frog=target.sub(tip).multiplyScalar(away).add(new V(...g.frog)).toArray();
  };
}
