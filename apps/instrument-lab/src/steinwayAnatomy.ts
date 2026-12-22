// Anonymous pianist. The prescribed free motion and the loaded poses use
// the same rigid links and palm frame as steinway_posture.py. Dimensions
// of the hand are carried in the recital, not inferred from the note name.
import * as T from "three";
import {Surface,sleeve,anatomyLayer,type Layer} from "./celloHands";
import {armPose} from "./anatomy/arm.js";
import {handEnvelope,type Ray} from "./anatomy/handEnvelope";
import limits from "../../../data/anatomy/human/pressing_hand.json" with {type:"json"};
import adult from "../../../data/anatomy/human/arm.json" with {type:"json"};
import {handTendons,skinRoll,type Bearing} from "./steinwaySkin";
import type {Hand, DigitChain} from "./celloAnatomy";
import {v} from "./steinwayCraft";
import {angle,black,keyClearance,leverTop,touchShade} from "./steinwayAction";
import type {Course} from "./steinwayHarp";
import {clamp,course,type Frame,type Model} from "./steinwayTrace";

export type {Layer};
type Palette=Model["meta"];
const rad=Math.PI/180;

// At a loaded pad follow the 2 kHz contact sample, even between two
// frames of the free-hand trajectory. Invert the PIP/DIP coupling on
// the shortening branch so the motion cannot lengthen a bone.
function close(a:number,b:number,c:number,ratio:number,max:number,x:number,h:number,z:number){
  const length=Math.hypot(x,h,z);
  let lo=0,hi=max,theta=0,dx=0,dy=0;
  for(let k=0;k<20;k++){
    theta=(lo+hi)*.5;
    const last=theta*(1+ratio);
    dx=a+b*Math.cos(theta)+c*Math.cos(last);
    dy=b*Math.sin(theta)+c*Math.sin(last);
    if(Math.hypot(dx,dy)>length)lo=theta;else hi=theta;
  }
  return [Math.atan2(x,z),Math.atan2(h,Math.hypot(x,z))-Math.atan2(dy,dx),theta] as const;
}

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
        drop=y+anchor[1]!-meta.pulp[i]!-rise[i]!-12*T.MathUtils.smoothstep(along,32,52);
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

function palm(meta:Palette,f:Frame,hand:number){
  const s=hand===0?-1:1;
  const a=f.palm[hand*4]!,h=f.palm[hand*4+1]!,b=f.palm[hand*4+2]!;
  const r=f.palm[hand*4+3]!/meta.wristArc,c=Math.cos(r),d=Math.sin(r);
  function move(x:number,y:number,z:number){
    return v(.001*s*(a+x*c+z*d),.001*(h+y),-.001*(b+z*c-x*d));
  }
  const wrist=move(0,-2,-78);
  function joint(k:number){
    const digit=s*(k+1),index=15*hand+k*3;
    const anchor=meta.root[k]!;
    const root=move(anchor[0]!,anchor[1]!,anchor[2]!);
    const lengths=meta.length[k]!,ratio=meta.bend[k]!,pad=meta.pulp[k]!;
    const press=f.contacting.get(digit);
    let yaw=f.angles[index]!,p=f.angles[index+1]!,q=f.angles[index+2]!;
    let depth=0;
    const normal=v(0,-1,0);
    const edge=press?undefined:f.edge.get(digit);
    const target=press??edge;
    if(target){
      const {u,note}=target;
      // Solve the endpoint in its own wrist frame before interpolating
      // the free joint angles. The wrist may already be moving away.
      const base=edge?.palm??f.palm,offset=hand*4;
      const turn=base[offset+3]!/meta.wristArc,cos=Math.cos(turn),sin=Math.sin(turn);
      const x=note.x*s-base[offset]!;
      const roll=angle(u[2]!);
      const z=note.z+(246-note.z)*(1-Math.cos(roll))-(black(note.key)?12:0)*Math.sin(roll)-base[offset+2]!;
      const y=(black(note.key)?12:0)+pad-1000*u[0]!;
      [yaw,p,q]=close(lengths[0]!,lengths[1]!,lengths[2]!,ratio,rad*(k?105:72),
        x*cos-z*sin-anchor[0]!,base[offset+1]!+anchor[1]!-y,x*sin+z*cos-anchor[2]!);
      if(edge){
        yaw+=edge.mix*(edge.free[0]!-yaw);
        p+=edge.mix*(edge.free[1]!-p);
        q+=edge.mix*(edge.free[2]!-q);
      }else{
        depth=u[5]!+u[6]!;
        normal.applyAxisAngle(v(1,0,0),roll);
      }
    }
    const along=v(s*Math.sin(r+yaw),0,-Math.cos(r+yaw));
    const side=v(s*Math.cos(r+yaw),0,Math.sin(r+yaw));
    const angles:[number,number,number]=[p,q,q*ratio];
    const turn=[p,p+q,p+q*(1+ratio)];
    const points=[root];
    for(let i=0;i<3;i++){
      const r=.001*lengths[i]!;
      const x=points[i]!.clone().addScaledVector(along,r*Math.cos(turn[i]!));
      x.y-=r*Math.sin(turn[i]!);points.push(x);
    }
    const pip=points[1]!,dip=points[2]!,centre=points[3]!;
    if(!k){
      // Opposition rotates the thumb about the saddle-to-pad line.
      // The z reflection between mm and stage coordinates reverses roll.
      const axis=centre.clone().sub(root).normalize();
      const roll=-s*clamp(.60+.54*(yaw+.65),.18,.98);
      for(const x of [pip,dip])x.sub(root).applyAxisAngle(axis,roll).add(root);
      side.applyAxisAngle(axis,roll);
    }
    // The last link ends at the inner face of the pulp. The shared
    // skin surface ends one pad radius beyond that bony landmark.
    const tip=centre.clone().addScaledVector(centre.clone().sub(dip).normalize(),.001*pad);
    const contact=centre.clone().addScaledVector(normal,.001*pad-depth);
    if(press&&press.u[4]!>0){
      contact.x=.001*press.note.x;
      const z=.001*press.note.z;
      contact.y=leverTop(press.note.key,z,press.u[2]!);
      contact.z=-.246+(.246-z)*Math.cos(angle(press.u[2]!))+(black(press.note.key)?.012:0)*Math.sin(angle(press.u[2]!));
    }
    const u=press?.u;
    const chain:DigitChain={
      origin:root,pip,dip,tip,contact,normal,across:side,radius:.001*meta.radii[k]![1]!,
      probe:{angles,depth,force:u?.[4]??0,pulls:[u?.[8]??0,0,u?.[9]??0,0],
             yaw,travel:u?.[0]??0,mask:(u?.[4]??0)>0?1:0}
    };
    const bearing=press&&padBearing(press.note.key,press.u);
    return {chain,centre,bearing};
  }
  const rays=[1,2,3,4,0].map(joint);
  return {wrist,axis:v(s*d,0,-c),digits:rays.map(x=>x.chain),centres:rays.map(x=>x.centre),
    bearings:rays.map(x=>x.bearing),saddle:rays[4]!.chain.origin};
}

// Kinematic shoulders share a lateral weight shift. The shared adult
// arm uses millimetres, with the elbow guided down and out to the side.
function arm(p:ReturnType<typeof palm>,shoulder:T.Vector3,s:number):Hand{
  const {wrist,digits,saddle}=p;
  const anchor=wrist.clone().multiplyScalar(1000);
  const guide=anchor.clone().addScaledVector(p.axis,-267).add(v(s*55,-180,0));
  const {elbow}=armPose(anchor,shoulder.clone().multiplyScalar(1000),guide);
  elbow.multiplyScalar(.001);
  return {digits,saddle,wrist,elbow,shoulder};
}

function visibleHands(f:Frame){
  let left=!f.controls,right=!f.controls;
  for(const digit of f.contacting.keys()){
    if(digit<0)left=true;else right=true;
  }
  return [left,right];
}
export function playerPose(meta:Palette,f:Frame){
  const a=palm(meta,f,0),b=palm(meta,f,1);
  const [l,r]=visibleHands(f);
  let shift=(a.wrist.x+b.wrist.x)*.35,z=.395;
  const xL=a.wrist.x+.182,xR=b.wrist.x-.182;
  if(f.controls){
    // Shift across the bench for the outer octaves, then lean forward
    // if the span needs it. Don't constrain the active arm by a hidden
    // wrist at the origin. Keep both segment lengths from the arm card.
    shift=l&&r?(xL+xR)*.5:l?xL:xR;
    const reach=.001*adult.stature_mm*(adult.upper_arm_fraction+adult.forearm_fraction)-.003;
    for(const [p,x,visible] of [[a,xL,l],[b,xR,r]] as const)if(visible){
      const extent=reach**2-(x-shift)**2-(p.wrist.y-.306)**2;
      z=Math.min(z,p.wrist.z+Math.sqrt(Math.max(0,extent)));
    }
  }
  const left=arm(a,v(l?shift-.182:a.wrist.x,.306,l?z:.395),-1);
  const right=arm(b,v(r?shift+.182:b.wrist.x,.306,r?z:.395),1);
  return {left,right,centres:[a.centres,b.centres],bearings:[a.bearings,b.bearings]};
}

export function pianist(parent:T.Group,meta:Palette,keys:Course[]) {
  const group=new T.Group();
  group.name="Pianist";
  parent.add(group);
  const inside=new T.Group();
  group.add(inside);
  const tissue=new Surface(inside,.56),nails=new Surface(inside,.31);
  const cloth=new Surface(inside,.91,true);
  // Light the dissection from within the action. The hands still shade
  // the keys and one can see the contact patch under each loaded pad.
  inside.traverse(o=>o.receiveShadow=false);
  // The shared skin's frame is millimetres with Z up. It expects the
  // thumb first. Use the same joint centres as the two cutaway layers.
  const shared=new T.Group();
  const skin=[new T.Group(),new T.Group()];
  shared.add(...skin);
  const handsView=skin.map((g,i)=>handEnvelope(g,i===0,meta.pulp));
  const suit=new Surface(shared,.84);
  const clearance=keyClearance(keys);
  const shades=new T.Group();group.add(shades);
  const shadow=touchShade(shades,keys,meta.pulp);
  group.add(shared);
  shared.scale.setScalar(.001);
  shared.rotation.x=-Math.PI/2;
  function place(pose:ReturnType<typeof playerPose>,f:Frame){
    const mm=(p:T.Vector3)=>v(1000*p.x,-1000*p.z,1000*p.y);
    const hands=[pose.left,pose.right],shown=visibleHands(f);
    const fit=clearance(f);
    suit.begin();
    function bind(index:number,k:number,d:number):Ray{
      const digits=hands[index]!.digits;
      const c=digits[k]!,n=c.normal;
      const depth=1000*c.probe.depth;
      const active=c.probe.mask!==0;
      const support=active?(x:number,y:number)=>1000*c.contact.y-((x-1000*c.contact.x)*n.x-(y+1000*c.contact.z)*n.z)/n.y:undefined;
      const patch=pose.bearings[index]![k];
      // Match the whole bearing to the moving face, even when the pad
      // overhangs the near edge of a raised key. Otherwise the clearance
      // map can move the centre *off* that edge in a deep stroke.
      const pulp=patch&&support?(x:number,y:number,z:number,volar:number)=>{
        const dx=(.001*x-c.contact.x)/patch.width;
        const dy=(.001*y+c.contact.z)/(patch.length*n.y);
        const r2=dx*dx+dy*dy;
        const weight=T.MathUtils.smoothstep(volar,.05,.56)*(1-T.MathUtils.smoothstep(r2,1,2.56));
        const surface=support(x,y);
        const face=surface+Math.min(0,1-r2)*depth/n.y;
        return z+(face-z)*weight*(1-T.MathUtils.smoothstep(z-surface,2,6));
      }:undefined;
      return {joints:[mm(c.origin),mm(c.pip),mm(c.dip),mm(pose.centres[index]![k]!)],
        across:mm(c.across).normalize(),roll:skinRoll(c,k),pad:meta.pulp[d]!,pulp,normal:mm(n).normalize()};
    }
    for(const [index,{digits,wrist,elbow}] of hands.entries()){
      skin[index]!.visible=!!shown[index];
      if(!shown[index])continue;
      const start=mm(wrist),end=mm(elbow);
      const rays=[4,0,1,2,3].map((k,d)=>bind(index,k,d));
      handsView[index]!(start,end,rays,fit);
      const span=mm(digits[3]!.origin).sub(mm(digits[0]!.origin)).normalize();
      const along=end.clone().sub(start).normalize();
      const at=(t:number)=>start.clone().addScaledVector(along,t);
      // Keep each sweep monotone. A U-turn reverses the transverse frame
      // and can pull the white cuff across the exposed side of the wrist.
      suit.tube([[at(54),1,1,.3],[at(34),25,19,.42],[at(27),27,21,.71],
        [at(26),31,24,.91]],span,0xd7cfb7,48);
      suit.tube([[at(26),31,24,.91],
        [at(27),32,25],[at(29),32,25],[at(30),31.7,24.8,.79],[at(31),32,25],
        [at(56),35,27]],span,0xd7cfb7,48);
      suit.tube([[at(45),33,24,.38],[at(45.4),34,26,.72],[at(46),37,29],[at(48),38,30],
        [at(54),38,30],[at(57),37.5,30,.91],[at(70),39,31],[at(98),43,36],
        [at(123),46,40],[at(172),48,44],[end,51,47]],span,0x192629,48);
    }
    suit.finish();
    shadow(f,pose.centres.filter((_,i)=>shown[i]));
  }
  let sample=-1,mode:Layer|undefined,observed:Float32Array|undefined;
  let pose:ReturnType<typeof playerPose>|undefined;
  function update(f:Frame,layer:Layer,visible:boolean){
    group.visible=visible;
    const pad=f.controls?f.contacting.get(f.note.digit)?.u:undefined;
    if(!visible||(f.sample===sample&&layer===mode&&observed===pad))return;
    sample=f.sample;mode=layer;observed=pad;
    pose=playerPose(meta,f);
    shared.visible=shades.visible=layer==="skin";
    inside.visible=!shared.visible;
    if(shared.visible){place(pose,f);return;}
    tissue.begin();nails.begin();cloth.begin();
    const shown=visibleHands(f);
    for(const [i,hand] of [pose.left,pose.right].entries()){
      if(!shown[i])continue;
      const centres=pose.centres[i]!;
      anatomyLayer(tissue,hand,false,hand.digits.map((c,j)=>({side:c.across,end:centres[j]!})));
      if(layer==="tendons")handTendons(nails,hand,centres,i?1:-1,meta.radii,meta.pulp,pose.bearings[i]!);
      sleeve(cloth,hand);
    }
    tissue.finish();nails.finish();cloth.finish();
  }
  function digit(which:number){
    if(!pose||!group.visible)return;
    const hand=which<0?pose.left:pose.right;
    return hand.digits[(Math.abs(which)+3)%5];
  }
  return {update,digit};
}
