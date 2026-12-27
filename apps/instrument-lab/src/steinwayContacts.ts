// Fingering and pressure measurements also drive the keyboard and
// graphs when no 3D surface is available.
import limits from "../../../data/anatomy/human/pressing_hand.json" with {type:"json"};
import type {Bearing} from "./steinwaySkin";
import {black,clamp,course,type Frame,type Model} from "./steinwayTrace";

type Palette=Model["meta"];
const rad=Math.PI/180;

export const pitch=(digit:number)=>["thumb","index","middle","ring","little"][Math.abs(digit)-1]!;
export const handName=(digit:number)=>(digit<0?"Left ":"Right ")+pitch(digit);

// MIDI gives key addresses, not a wrist pose. Use one common wrist for
// all reachable contacts of a hand. Fit over the stroke (including the
// return), not independently at each sample. All distances here are mm.
type Target={digit:number;x:number;z:number;key:number};
const spread=[-39,-7,-1,3,9].map(x=>x*rad);
const curl=[18,47,53,53,44].map(x=>x*rad);
const rise=[3,5,6,5,4];

function placement(meta:Palette,notes:Target[]){
  let a=0,h=0,b=0;
  const targets=notes.map(n=>{
    const k=Math.abs(n.digit)-1,s=Math.sign(n.digit);
    const [x,y,z]=meta.root[k] as [number,number,number];
    const [p,q,r]=meta.length[k] as [number,number,number];
    const t=k?[.09,.79,1.29]:[-.02,.35,.62];
    const along=p*Math.cos(t[0]!)+q*Math.cos(t[1]!)+r*Math.cos(t[2]!);
    const down=p*Math.sin(t[0]!)+q*Math.sin(t[1]!)+r*Math.sin(t[2]!);
    const top=meta.pulp[k]!+(black(n.key)?12:0);
    a+=s*n.x-x-along*Math.sin(spread[k]!);
    b+=n.z-z-along*Math.cos(spread[k]!);
    h+=top+down-y;
    const angle=limits[k]!,max=rad*angle[11]!,end=max*(1+meta.bend[k]!);
    const folded=Math.hypot(p+q*Math.cos(max)+r*Math.cos(end),q*Math.sin(max)+r*Math.sin(end));
    return {x,y,z,k,X:s*n.x,Z:n.z,top,along,down,low:folded,high:p+q+r,
            minYaw:rad*angle[8]!,maxYaw:rad*angle[9]!};
  });
  const count=targets.length;
  const home=[a/count,h/count,b/count,0];
  function cost(pose:number[]){
    const [x,y,z,arc]=pose as [number,number,number,number];
    const r=arc/meta.wristArc,cos=Math.cos(r),sin=Math.sin(r);
    let loss=.27*arc*arc+1.5*(y-home[1]!)**2;
    for(const t of targets){
      const u=(t.X-x)*cos-(t.Z-z)*sin-t.x;
      const w=(t.X-x)*sin+(t.Z-z)*cos-t.z;
      const v=y+t.y-t.top;
      const l=Math.hypot(u,w),yaw=Math.atan2(u,w);
      const short=Math.max(0,t.low+1-Math.hypot(l,v));
      const long=Math.max(0,Math.hypot(l,v+13)-t.high+1);
      const twist=yaw-clamp(yaw,t.minYaw,t.maxYaw);
      loss+=(l-t.along)**2+.45*(v-t.down)**2+950*(yaw-spread[t.k]!)**2+
        120*(short**2+long**2)+2e5*twist**2;
    }
    return loss;
  }
  // Bounded coordinate search with movement regularised towards the
  // relaxed fan. No time stepping or force inference in the renderer.
  let pose=home,score=cost(home);
  const bounds=[[-750,750],[26,86],[-102,38],[-.55*meta.wristArc,.55*meta.wristArc]];
  for(let step=12;step>.15;step*=.5){
    for(let sweep=0;sweep<3;sweep++)for(let j=0;j<4;j++){
      const centre=pose[j]!,limit=bounds[j]!;
      for(const delta of [-step,step]){
        const p=pose.slice();p[j]=clamp(centre+delta,limit[0]!,limit[1]!);
        const value=cost(p);
        if(value<score){pose=p;score=value;}
      }
    }
  }
  const turn=pose[3]!/meta.wristArc,c=Math.cos(turn),d=Math.sin(turn);
  const fits=targets.every(t=>{
    const x=t.X-pose[0]!,z=t.Z-pose[2]!,u=x*c-z*d-t.x,w=x*d+z*c-t.z;
    const v=pose[1]!+t.y-t.top,yaw=Math.atan2(u,w);
    return yaw>=t.minYaw-.03&&yaw<=t.maxYaw+.03&&Math.hypot(u,w,v)>=t.low&&
      Math.hypot(u,w,v+12)<=t.high;
  });
  return {pose,score,fits};
}

export function chooseDigit(model:Model,key:number,held:Map<number,number>,stations?:number[][]){
  const side=key<60?-1:1;
  const target=(midi:number,digit:number)=>({key:midi,digit,
    x:model.course[(midi-21)*course]!,
    z:stations?.[Number(black(midi))]?.[Math.abs(digit)-1]??(black(midi)?69:20)});
  const neighbours=Array.from(held,([midi,digit])=>target(midi,digit))
    .filter(t=>t.key!==key&&Math.sign(t.digit)===side);
  // Without look-ahead, start in an open octave position. Leave the
  // thumb free on raised keys. The next event is fitted to the fingers
  // already holding keys, without delaying the first attack.
  if(!neighbours.length){
    const position=Math.round((key%12)*4/12);
    const k=side>0?1+position:5-position;
    return side*(black(key)?clamp(k,2,4):k);
  }
  let finger=side*2,best=Infinity;
  for(let k=1;k<=5;k++){
    const next=target(key,k*side);
    if(neighbours.some(t=>(t.key-key)*(t.digit-next.digit)<=0))continue;
    const {score,fits}=placement(model.meta,[...neighbours,next]);
    // Prefer spacing near one white key per adjacent pair. Assigning a
    // little finger to a close third often strands the rest of the hand
    // on the wrong side of an incoming fourth or fifth. Penalise spent
    // span symmetrically for descending and ascending intervals.
    let span=0;
    for(const t of neighbours){
      const steps=Math.abs(next.digit-t.digit);
      const free=Math.max(1,Math.abs(next.x-t.x)/27);
      span+=(steps-free)**2;
    }
    const cost=score+520*span+(fits?0:1e6)+(k===1&&black(key)?700:0);
    if(cost<best){best=cost;finger=next.digit;}
  }
  return finger;
}

export function touchPosture(meta:Palette,f:Frame){
  for(const hand of [0,1]){
    const s=hand?1:-1;
    const contacts=Array.from(f.contacting.values()).filter(({note})=>Math.sign(note.digit)===s);
    if(!contacts.length)continue;
    const placed:Target[]=[];
    let best:number[]=[];
    for(const {note} of contacts){
      const {pose,fits}=placement(meta,[...placed,note]);
      // A controller can send an unreachable stretch or more than ten
      // simultaneous keys. Keep those keys sounding and show only the
      // compatible contacts, starting with the one under inspection.
      if(placed.length&&(!fits||placed.some(t=>(note.digit-t.digit)*(note.key-t.key)<0))){
        f.contacting.delete(note.digit);
        continue;
      }
      placed.push(note);best=pose;
    }
    f.palm.set(best,4*hand);
    const y=best[1]!,z=best[2]!,turn=best[3]!/meta.wristArc;
    // Free fingers share a fan with their occupied neighbours. A wide
    // abduction of the index or little finger should not leave the next
    // finger pointing across it. Interpolate the change from rest across
    // the dorsal web, keeping the independently opposed thumb separate.
    const yaw=spread.slice();
    for(const t of placed){
      const k=Math.abs(t.digit)-1,root=meta.root[k]!;
      const u=s*t.x-best[0]!,w=t.z-z;
      yaw[k]=Math.atan2(u*Math.cos(turn)-w*Math.sin(turn)-root[0]!,
                        u*Math.sin(turn)+w*Math.cos(turn)-root[2]!);
    }
    const occupied=(i:number)=>f.contacting.has(s*(i+1));
    for(let i=1;i<5;i++){
      if(occupied(i))continue;
      let a=i-1,b=i+1;
      while(a>0&&!occupied(a))a--;
      while(b<5&&!occupied(b))b++;
      const deflection=(j:number)=>j===0||j===5?0:yaw[j]!-spread[j]!;
      const swing=((b-i)*deflection(a)+(i-a)*deflection(b))/(b-a);
      const lo=rad*limits[i]![8]!,hi=rad*limits[i]![9]!;
      yaw[i]=clamp(spread[i]!+swing,lo,hi);
    }
    if(!occupied(0))yaw[0]=Math.min(yaw[0]!,yaw[1]!-.38);
    for(let i=0;i<5;i++){
      const [a,b,c]=meta.length[i]!,q=curl[i]!,last=q*(1+meta.bend[i]!);
      const dx=a!+b!*Math.cos(q)+c!*Math.cos(last),down=b!*Math.sin(q)+c!*Math.sin(last);
      const length=Math.hypot(dx,down),anchor=meta.root[i]!;
      let reach=length,drop=0;
      for(let j=0;j<3;j++){
        const along=z+anchor[2]!*Math.cos(turn)-anchor[0]!*Math.sin(turn)+reach*Math.cos(turn+yaw[i]!);
        const t=clamp((along-32)/20,0,1);
        drop=y+anchor[1]!-meta.pulp[i]!-rise[i]!-12*(t*t*(3-2*t));
        reach=Math.sqrt(Math.max(1,length*length-drop*drop));
      }
      const pitch=Math.asin(clamp(drop/length,-.99,.99))-Math.atan2(down,dx);
      f.angles.set([yaw[i]!,pitch,q],hand*15+3*i);
    }
  }
}

// The press solves area, not outline. The skin, exposed pulp and
// contact section share this equal-area ellipse in the lever plane.
export function padBearing(key:number,u:Float32Array):Bearing|undefined{
  if(!(u[4]!>0&&u[7]!>0))return;
  const area=u[7]!/Math.PI;
  const width=Math.min(Math.sqrt(area),black(key)?.005225:.01131);
  return {width,length:area/width,skin:u[5]!,pulp:u[6]!};
}
