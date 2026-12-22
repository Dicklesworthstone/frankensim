// Free motion between real contacts in Play by hand. Both the worklet
// and the viewer evaluate these paths at the worklet's sample number.
// Sampled joint deflections and the measured sweep take precedence.
import {boardPoint,wireY,wireZ,crownZ,knuckle,restingTip,spanAt} from "./guitar-posture.js";
import {PIN,RATE,approach} from "./guitar-engine.js";

const {min,max,hypot,ceil}=Math;
// Frames needed to let the last loaded contact relax after release.
export const RECOVERY=.020*RATE;
const unit=t=>min(1,max(0,t));
const ease=t=>t*t*t*(10+t*(-15+6*t));
// A brush needs a long pickup across the fan. Accelerate for the
// first quarter and brake for the last, at constant speed in between.
// Integrate the cubic velocity ramps. Peak speed is 4/3 of the mean.
const ramp=t=>t*t*t*(1-.5*t)/3;
const glide=t=>t<.25?ramp(4*t):t>.75?1-ramp(4*(1-t)):(4*t-.5)/3;
const mix=(a,b,u)=>a.map((x,i)=>x+(b[i]-x)*u);
const distance=(a,b)=>hypot(...a.map((x,i)=>x-b[i]));
// Duration for a smooth reach. Peak speed is 1.875 times mean speed.
// The peak speeds here (mm/s) are player assumptions.
const travel=(mm,speed)=>ceil(1.875*RATE*mm/speed);
const lift=(a,b)=>a&&b?12:5;

function fretting(shape,wires){
  const targets=[],pins=[];
  for(const seat of shape.seats){
    const [,,s,f,d]=seat;
    const point=boardPoint(seat,wires);
    if(f){
      pins[d]=[s,point[2]];
      const w=wires[s],x=-1000*spanAt(f,w);
      point[2]+=wireZ(w,x,0)-crownZ(x)-500*w[7];
    }else{
      // The contact motor takes over at the unloaded pad clearance.
      point[2]+=3.5;
      pins[d]=[s,point[2]];
    }
    targets[d]=point;
  }
  return {wrist:shape.wrist,targets,pins};
}

export function leftAt(change,t,section){
  while(change.previous&&t<change.since)change=change.previous;
  const {from,to,start,on}=change;
  if(t>=on)return to;
  // The fret reaction vanishes before the string recovers its full
  // height. Follow that moving endpoint during a quiet release.
  if(t<start&&from.pins){
    if(!section)return from;
    const targets=from.targets.map(([x,y],d)=>{
      const [s,z]=from.pins[d];
      return [x,y,z+1000*section[PIN+s]];
    });
    return {wrist:from.wrist,targets};
  }
  const u=unit((t-start)/(on-start)),p=ease(u);
  const wrist=mix(from.wrist,to.wrist,p),targets=[],mobile=[];
  for(let d=1;d<=4;d++){
    const a=from.targets[d],b=to.targets[d];
    if(!a&&!b)continue;
    const rest=w=>restingTip(knuckle(w,true,d),d,true);
    const tip=mix(a||rest(from.wrist),b||rest(to.wrist),p);
    mobile[d]=(1-p)*(from.mobile?.[d]??(a?0:1))+p*(b?0:1);
    tip[2]+=16*(u*(1-u))**2*lift(a,b);
    targets[d]=tip;
  }
  return {wrist,targets,mobile};
}

export function shift(plan,shape,wires,t,clear){
  return transfer(plan,fretting(shape,wires),t,clear);
}

// Free only the fingers on the released course. The other stops keep
// their positions, including when several keys rise in one block.
export function withdraw(plan,s,t,clear){
  const {targets,pins,wrist}=plan.change.to;
  const to={targets:targets.slice(),pins:pins.slice(),wrist};
  for(let d=1;d<=4;d++)if(pins[d]?.[0]===s){
    delete to.targets[d];
    delete to.pins[d];
  }
  transfer(plan,to,t,clear);
}

function transfer(plan,to,t,clear){
  // When a note is already known at sample zero the player can start
  // in position. A later first note must travel from the waiting pose.
  const from=plan.change?leftAt(plan.change,t):{wrist:t&&plan.wrist?plan.wrist:to.wrist,targets:[]};
  const mm=distance(from.wrist.slice(0,2),to.wrist.slice(0,2));
  let duration=travel(mm,2700);
  for(let d=1;d<=4;d++){
    const a=from.targets[d],b=to.targets[d];
    if((a||b)&&!(a&&b&&distance(a,b)===0)){
      const p=a||restingTip(knuckle(from.wrist,true,d),d,true);
      const q=b||restingTip(knuckle(to.wrist,true,d),d,true);
      // Bound each component of the actual path. In addition to the
      // straight reach the finger arcs clear of the wire. The derivative
      // of 16 u² (1-u)² peaks at 16/(3 sqrt(3)) in absolute value.
      const vertical=1.875*Math.abs(p[2]-q[2])+16/(3*Math.sqrt(3))*lift(a,b);
      const speed=hypot(1.875*(p[0]-q[0]),1.875*(p[1]-q[1]),vertical);
      // Assume at least 24 ms to reverse a reaching finger.
      duration=max(duration,ceil(RATE*speed/2980),.024*RATE);
    }
  }
  const start=max(t,clear),on=start+duration;
  plan.change={from,to,start,on,since:t,previous:before(plan.change,t,t,"since")};
  return on;
}

// The hand reaches the first string at the requested brushing speed.
// After the last release it slows, opens the finger, and comes back
// above the strings without striking them a second time.
export function rightAt(plan,t,sweepY){
  let a=plan.arm;
  while(a?.previous&&t<a.start)a=a.previous;
  if(!a)return plan.home;
  const {start,on,off,from,to,speed}=a;
  if(t<on){
    const u=unit((t-start)/(on-start));
    const v=mix(from,to,speed?glide(u):ease(u));
    const wind=min(1080,on-start),p=unit(1-(on-t)/wind);
    v[1]-=speed*wind*p**3*(1-p)*(4-3*p);
    return v;
  }
  if(!speed)return to;
  const stop=1560;
  const u=unit((t-off)/stop);
  const y=sweepY??(a.first+speed*(min(t,off)-on+stop*(u-u**3+.5*u**4)));
  const end=[to[0],to[1]+y-a.first];
  return t<=off+stop?end:mix(end,a.home,ease(unit((t-off-stop)/8500)));
}

// Move the pad then curl past the free edge. Coordinates are relative
// to the moving hand so the other digits follow it as a unit.
const poised=[[-40,8,18],[-14,31,18],[0,42,17],[15,53,18],[41,55,33]];
export function fingerAt(track,t,d){
  const rest=poised[d];
  while(track?.previous&&t<track.start)track=track.previous;
  if(!track)return rest;
  const {start,on,off,from,touch,leave,dir}=track;
  if(t<on){
    const u=unit((t-start)/(on-start));
    const tip=mix(from,touch,track.brush?glide(u):ease(u));
    if(!track.plant)tip[2]+=16*(u*(1-u))**2*min(6,(on-start)/430);
    return tip;
  }
  if(track.plant&&t<=off)return mix(touch,track.press,ease(unit(min(t-on,off-t)/(.020*RATE))));
  if(t<=off)return mix(touch,leave,(t-on)/max(1,off-on));
  const u=unit((t-off)/3600),roll=6.75*u*(1-u)**2;
  const tip=mix(leave,rest,ease(u));
  tip[1]+=dir*roll*7;
  tip[2]+=roll*8;
  return tip;
}

// A worklet can receive a command a few frames before it takes effect.
// Keep the outgoing trajectory for those frames and for the short
// release recovery. A new key can arrive while the old pad is rising.
function before(track,start,now,key="start"){
  const earliest=now-RECOVERY;
  if(start<=earliest)return null;
  while(track&&track[key]>=start)track=track.previous;
  let p=track;
  while(p&&p[key]>earliest)p=p.previous;
  if(p)p.previous=null;
  return track;
}

export function release(plan,t,now=t){
  const from=rightAt(plan,t);
  let a=plan.arm;
  while(a?.previous&&t<a.start)a=a.previous;
  // Muting midway through a brush lifts the finger. The wrist still
  // has to come back from the far side of the fan.
  const to=a?.home??from;
  plan.home=to;
  const previous=before(plan.arm,t,now);
  plan.arm=distance(from,to)>.01||previous?
    {start:t,on:t+8500,from,to,speed:0,home:to,returning:true,previous}:null;
  plan.fingers.forEach((_,d)=>retract(plan,d,t,now));
}

export function retract(plan,d,t,now){
  const p=plan.fingers[d];
  if(!p||p.off<=t)return;
  const leave=fingerAt(p,t,d);
  plan.fingers[d]={start:t,on:t,off:t,from:leave,leave,touch:leave,dir:0,previous:before(p,t,now)};
}

// A measured separation starts the last part of a rest stroke. Keep
// the wrist, carry the pulp to the near side of the next wire and
// return along its normal. Loaded motion comes from the contact port.
export function settle(plan,wires,{s,params},t,now){
  const d=params[0],x=1000*params[8],angle=params[11];
  const [r,v]=rightAt(plan,t),from=fingerAt(plan.fingers[d],t,d);
  const press=[r-x,wireY(s,-x,wires.length)-v,wireZ(wires[s],-x,params[9])];
  const touch=press.slice();
  approach(touch,angle,.0035);
  approach(press,angle,-params[6]);
  const on=t+max(360,travel(distance(from,touch),1350)),off=on+Math.round(params[7]*RATE);
  return plan.fingers[d]={start:t,on,off,from,touch,press,leave:touch,s,dir:0,plant:true,angle,
    previous:before(plan.fingers[d],t,now)};
}

export function reach(plan,move,wires,digits,t,ready,palmClear,now=t){
  const {direction,d,wrist,x,params}=move;
  const [s,last,velocity]=direction?params:[move.s,move.s,0];
  const y=wireY(s,-x,wires.length),first=y-4*direction;
  const to=[wrist[2],wrist[3]+(direction?first:0)];
  const speed=direction*velocity*1000/RATE;
  const same=!direction&&plan.arm&&!plan.arm.speed&&!plan.arm.returning&&distance(plan.arm.to,to)<.01;
  // Adjacent p-i-m-a contacts can be simultaneous. The palm cannot
  // reach for a distant bass until the previous nail has let go.
  const depart=same?t:max(t,palmClear);
  const from=rightAt(plan,depart);
  const transit=same?0:travel(distance(from,to),2700);
  const previous=plan.fingers[d];
  const touch=[to[0]-x,first-to[1],wireZ(wires[s],-x,direction?0:params[9])];
  const leave=touch.slice();
  let duration;
  if(direction){
    touch[2]-=move.depth;
    leave[2]=wireZ(wires[last],-x,0)-move.depth;
    const across=(digits[d][13]*1000+move.depth*Math.sin(.57))/Math.cos(.57);
    duration=ceil((wireY(last,-x,wires.length)+direction*across-first)/speed);
  }else{
    const angle=params[7],depth=params[6]*1000,lap=digits[d][13]*1000;
    approach(touch,angle,plan.approach);
    leave[1]+=depth*Math.sin(angle)+(d?-lap:lap)*Math.cos(angle);
    leave[2]+=lap*Math.abs(Math.sin(angle))-depth*Math.cos(angle);
    duration=ceil(.79*(.0135+.65*params[6])*RATE);
  }
  const start=direction?depart:previous?max(t,min(ready,previous.off)):t;
  const origin=fingerAt(previous,start,d);
  // During the wind-up the wrist and fingertip can move the same
  // way. Bound their combined excursion in the instrument frame too.
  const place=(p,w)=>[p[0]-w[0],p[1]+w[1],p[2]];
  // The reverse component of p³(1−p)(4−3p) in rightAt peaks at
  // p = .4 with derivative .512. Leave speed for that backswing.
  const span=max(distance(from,to),distance(place(origin,from),place(touch,to)));
  const brush=ceil(4/3*RATE*span/max(1000,2680-.512*Math.abs(speed)*RATE));
  const on=direction?max(ready,depart+max(brush,1380,travel(distance(origin,touch),2150))):
    max(ready,depart+transit,start+max(520,travel(distance(origin,touch),2150)),same?plan.arm.on:0);
  const off=on+duration;
  if(!same)plan.arm={start:depart,on,off,from,to,speed,first,home:move.home,previous:before(plan.arm,depart,now)};
  plan.fingers[d]={start,on,off,touch,leave,s,brush:!!direction,angle:params[direction?10:7],dir:direction||(d?-1:1),
    from:origin,previous:before(previous,start,now)};
  return on;
}
