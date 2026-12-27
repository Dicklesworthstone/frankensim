// One sample clock and event dispatch for the offline and browser solves.
import {contact,stationAt,brace,crownZ,palmMount,rollWindow,fretScale,wristAt,knuckle,landing,nextWire} from "./guitar-posture.js";
export const RATE = 48000, CAPACITY=10, INTERVAL = RATE;
// Both audio routes have the same fixed scale. Probe rows stay in Pa.
export const PA_FULL_SCALE = 2;
export const LEAD=685, HAMMER_LEAD=48, PULL_LEAD=425;
export const LIFT=480; // Samples from the end mark to the free wire, including early lifts.
export const onset=e=>e[0]-(e[10]>0?HAMMER_LEAD:e[10]<0?PULL_LEAD:LEAD);
export const STUDIO=22+10*CAPACITY, HALL=STUDIO+1;
export const FINGERS = HALL+1, TIP = 12, STOP = FINGERS + 10 * TIP;
export const SWEEP=STOP+2*CAPACITY, COVER=SWEEP+3, PULL=COVER+CAPACITY, SHIFT=PULL+CAPACITY, STRIDE=SHIFT+CAPACITY;
export const HARMONICS=48, SURFACE=CAPACITY*2*HARMONICS, PIN=SURFACE+10*TIP;
export const PALM=PIN+CAPACITY, DEPARTURE=PALM+1, RECOIL=DEPARTURE+9*TIP, SECTION=RECOIL+5;
const builds=["wood","bridge","gold"];
export const variants = [...builds,...builds.map(s=>"ten-"+s)];
export const baseName=name=>name.startsWith("ten-")?name.slice(4):name;
export const stringName=s=>s<6?6-s:s+1;
export const order=count=>Array.from({length:count},(_,j)=>j<count-6?count-1-j:j+6-count);
export function instrument(a,version){
  const {ten,...six}=a;
  if(!version.startsWith("ten-"))return six;
  if(!ten)throw Error("Missing ten-string instrument");
  return {...six,...ten};
}
// Pack the actual concert card on the main thread. The worklet needs
// only the wire and digit geometry alongside it to plan live gestures.
export function liveAssembly(a,name){
  const {concert}=name==="gold"?a.gold:a.wood;
  const bank={wires:concert,concert,packed:cards(a,name,true)};
  return {wood:bank,gold:bank,player:{digits:a.player.digits,approach:a.player.approach}};
}
function commands(a,name){
  return a.commands??gestures(a.player,name==="bridge",name==="gold"?a.gold.wires:a.wood.wires);
}
// The replay and the page worker use the same score and soundbox. Pack
// the chosen room once, without cloning the other instruments, the drawing
// geometry or the arrays of impulse responses across the worker boundary.
export function replayAssembly(a,name){
  const {wires}=name==="gold"?a.gold:a.wood;
  const bank={wires,packed:cards(a,name)};
  return {wood:bank,gold:bank,player:{samples:a.player.samples},commands:commands(a,name)};
}
export function cards(a, name, live=false) {
  const b = name === "gold" ? a.gold : a.wood;
  if(b.packed instanceof Float64Array)return b.packed;
  const n=b.wires.length;
  if(b.scale!==undefined&&b.scale!==fretScale)throw Error("Fret scale differs from the fitted neck");
  const width=(b.axial?3:2)*n;
  const wires=live?b.concert:b.wires;
  if(n<6||n>CAPACITY||wires?.length!==n||wires.some(w=>w.length!==10)||b.modes.length!==96||
     b.modes.some(m=>m.length!==4+width))throw Error("Wrong bridge layout");
  const pad=Array(CAPACITY-n).fill(0);
  const torsion=b.torsion??Array(n).fill(0);
  if(torsion.length!==n)throw Error("Wrong torsion card");
  const axial=b.axial??Array(n).fill(0);
  if(axial.length!==n)throw Error("Wrong axial card");
  const longitudinal=b.longitudinal??Array(n).fill(0);
  if(longitudinal.length!==n)throw Error("Wrong longitudinal card");
  const winding=b.winding??Array(n).fill(0);
  if(winding.length!==n)throw Error("Wrong winding card");
  const project=w=>[...w.slice(0,n),...pad,...w.slice(n,2*n),...pad,
    ...(b.axial?w.slice(2*n):Array(n).fill(0)),...pad];
  const modes=b.modes.flatMap(m=>[...m.slice(0,2),...project(m.slice(2,2+width)),...m.slice(2+width)]);
  const {rays,basis,taps,reflected,early}=b.arrivals;
  const matrix=(m,rows,cols)=>m?.length===rows&&m.every(row=>row.length===cols);
  if(!matrix(rays,3,193)||!matrix(basis,8,width)||!matrix(taps,1440,3)||early?.length!==48||
     !matrix(reflected?.basis,6,width)||reflected.window.length!==85||!matrix(reflected.poles,2,192)||
     reflected.paths.length!==2||!matrix(reflected.paths[0],6,3328)||!matrix(reflected.paths[1],6,7136))
    throw Error("Wrong pressure layout");
  const drive=rows=>rows.flatMap(project);
  return new Float64Array([...wires.flat(),...Array(10*pad.length).fill(0),
    ...modes,...a.player.digits.flat(),a.player.nailDensity??0,a.player.nailFriction??0,...rays.flat(),...drive(basis),...taps.flat(),
    ...drive(reflected.basis),...reflected.window,...reflected.poles.flat(),...reflected.paths.flat(2),
    ...torsion,...pad,...axial,...pad,...longitudinal,...pad,...winding,...pad,b.running??0,
    b.routed?1:0,...wires.map(w=>w[0]-fretScale),...pad,a.player.supportRate??0,a.player.approach??0]);
}

// Stroke starts on the unloaded side of the wire. Project the motor
// clearance (m) onto the same local normal as Finger::strike.
export function approach(tip,angle,gap=0){
  tip[1]-=1000*gap*Math.sin(angle);
  tip[2]+=1000*gap*Math.cos(angle);
}

// A stroke describes motor motion. Contact loads, endpoint transfers
// and the edge release itself belong to the Rust port.
export function stroke(p,near=false,slant=1){
  const {d,angles,yaw}=p;
  const dir=d===0?1:-1;
  return [d,...angles,yaw,d===0?1.3:1.,
    (d===0?2.36:2.18),dir*slant*(0.87+0.17*Math.cos(angles[2])+(near?.1:0))];
}
export function cue(bank,s,kind,params) {
  return bank.box_touch(s,kind,...params);
}

// A stronger left-hand accent asks for a longer, quicker free stroke.
// The loaded digit can land on the crown before that stroke finishes.
export function hammer(depth){
  const effort=Math.min(2.1,Math.max(.4,depth));
  return [.002+.0006*effort,.0064-.0016*effort];
}

// Distance the stopping finger tries to roll, in metres. The pulp
// and the tension on each side of the fret determine the actual slip.
export function draw(d,depth){
  return (1.8+depth*.82)*[0,.89,.96,1,.92][d]/1000;
}

// The fingertip starts above the wire. The score marks the intended
// end of the note. Actual first touch depends on the moving wire.
export function plants(player){
  return (player.plants??[]).map(([i,n,depth])=>{
    const e=player.events[i],on=e[3]-LEAD;
    return {e,on,off:on+n,depth};
  });
}

// A written rest stroke keeps its own nail angle. Follow through at
// the same station, using the live player's pad and string geometry.
export function rests(player,near,wires){
  return (player.rests??[]).map(([i,f,on,n])=>{
    const e=player.events[i],d=e[6],s=nextWire(e[1],d,wires.length);
    const x=stationAt(e[5],d,near),base=knuckle(wristAt(player,on),false,d,near);
    const hand=s!=null&&landing(player.digits,wires,d,s,f,x,base,n/RATE);
    if(!hand)throw Error("Rest stroke out of reach at "+on/RATE);
    return {e,on,off:on+n,s,params:hand.params};
  });
}

function gestures(player,near,wires){
  const list=[],hammers=new Map(),ties=new Set(),last=[];
  const {step,knots}=player.wrist;
  for(let i=0;i*step<player.samples;i++){
    list.push([i*step,6,-1,brace(player.digits,knots[i],wires.length)]);
  }
  for(const e of player.events){
    const [t,s,f,,depth,x,d,, ,id,change,slant]=e;
    if(change){
      const prev=last[s];
      ties.add(prev);
      if(change>0)hammers.set(id,depth);
      else {
        const finger=player.seats[prev[9]][4];
        list.push([t-PULL_LEAD,3,s,[finger,0,0,0,0,0,draw(finger,depth)]]);
      }
    }else{
      // A repeated pitch can keep its left-hand stop through the
      // attack. Only the incoming pad damps it in that case.
      const prev=last[s];
      if(prev&&prev[2]===f&&prev[3]===t)ties.add(prev);
      const pose=contact(player,t,e,false,near,wires);
      const arm=stroke(pose,near,slant);
      arm[6]*=depth/1000;
      list.push([t-LEAD,5,s,[...arm,stationAt(x,d,near)/1000,f,pose.roll]]);
    }
    last[s]=e;
  }
  for(const {e,on,off,depth} of plants(player)){
    const [,s,f,,,x,d]=e;
    const {angles,yaw,roll}=contact(player,on,e,false,near,wires);
    list.push([on,10,s,[d,...angles,yaw,1.,depth/1000,(off-on)/RATE,stationAt(x,d,near)/1000,f,roll]]);
    ties.add(e);
  }
  for(const {s,on,params} of rests(player,near,wires))list.push([on,11,s,params]);
  for(const [t,n,station,,clearance] of player.covers){
    const mount=palmMount(station,near,wires,clearance);
    list.push([t,8,-1,[...mount.guide(),n,rollWindow]]);
    for(let s=0;s<wires.length;s++){
      const [x,,z]=mount.cross(s);
      list.push([t,7,s,[x/1000,(z-crownZ(-x))/1000,n]]);
    }
  }
  // A turning point is an extremum of unloaded pad travel. Split each
  // half stroke into short ramps. Rust resolves grip and slip at 48 kHz.
  for(const [s,points] of player.rock??[]){
    for(let i=1;i<points.length;i++){
      const [t,x]=points[i-1],[end,y]=points[i];
      const n=Math.ceil((end-t)/(end-t<=960?48:480));
      let at=t;
      for(let j=1;j<=n;j++){
        const u=j/n,next=t+Math.round((end-t)*u);
        list.push([at,9,s,[(x+(y-x)*u*u*(3-2*u))/1000,next-at]]);
        at=next;
      }
    }
  }
  const lifts=new Map();
  for(const e of player.events){
    const [t,s,f,off,,,,,,id]=e;
    const covered=player.covers.some(([on,n,,approach=0])=>off>=on+approach&&off<on+n);
    if(ties.has(e))continue;
    if(f&&player.lifts?.[s]&&player.seats[id][1]===off){
      // The yielding pad damps the line at its moving end. Keep the
      // end of the flight fixed, including on the approach to a leap.
      // Leave time for the last attack and any sideways gesture.
      let start=Math.max(t+2250,off+LIFT-player.lifts[s]);
      for(const [wire,points] of player.rock??[]){
        if(wire===s&&points[0][0]>=t&&points[0][0]<off)
          start=Math.max(start,points.at(-1)[0]+48);
      }
      lifts.set(id,off+LIFT-Math.min(start,off));
    // The palm may already be bearing on the wire. Keep the gradual
    // lift of the other hand, but don't also add the stopping patch.
    }else if(!covered)list.push([off,0,s]);
  }
  player.seats.forEach((seat,id)=>{
    const [on,off,s,f,d,inset]=seat;
    const {angles,yaw,roll}=contact(player,on,seat,true,false,wires);
    const hit=hammers.has(id);
    const travel=hit?hammer(hammers.get(id)):[.0025,0];
    const params=[d,...angles,yaw,1.68,...travel,inset/1000,f,roll];
    list.push([on-(hit?HAMMER_LEAD:0),hit?4:2,s,params]);
    const duration=lifts.get(id);
    if(duration)list.push([off+LIFT-duration,1,s,[d,duration]]);
    else list.push([off,1,s,[d]]);
  });
  return list.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
}

export class Guitar {
  constructor(module, assembly, name, live=false) {
    const b = this.b = new WebAssembly.Instance(module).exports;
    const card = cards(assembly, name, live);
    this.count=assembly.wood.wires.length;
    if (card.length !== b.box_card_length() || b.box_channels() !== STRIDE) throw Error("Wrong soundbox ABI");
    const pointer = b.box_card();
    new Float64Array(b.memory.buffer, pointer, card.length).set(card);
    if (!b.box_prepare(this.count)) throw Error("Invalid soundbox");
    this.state = new Float64Array(b.memory.buffer, b.box_state(), b.box_count());
    this.row = new Float32Array(b.memory.buffer, b.box_output(), 128 * STRIDE);
    if(b.box_section_size()!==SECTION)throw Error("Wrong wire section size");
    this.section=new Float32Array(b.memory.buffer,b.box_section(128),SECTION);
    this.sample = this.cursor = 0;
    this.events=live?[]:commands(assembly,name);
    if(!live&&assembly.commands&&this.events.some((e,i)=>i&&e[0]<this.events[i-1][0]))
      throw Error("Guitar commands out of sample order");
  }
  save() {
    if (!this.b.box_checkpoint(false)) throw Error("Cannot save");
    return this.state.slice();
  }
  seek(sample, values) {
    if (this.state.length !== values.length) throw Error("Wrong checkpoint size");
    this.state.set(values);
    if (!this.b.box_checkpoint(true)) throw Error("Invalid checkpoint");
    this.sample = sample;
    // Seeking must retain every command on this sample, in motor order.
    let lo=0,hi=this.events.length;
    while(lo<hi){
      const mid=Math.floor((lo+hi)/2);
      if(this.events[mid][0]<sample)lo=mid+1;
      else hi=mid;
    }
    this.cursor=lo;
  }
  solve(count, visit, capture) {
    const end = this.sample + count;
    while (this.sample < end) {
      while (this.events[this.cursor]?.[0] === this.sample) {
        const [,cmd,s,args] = this.events[this.cursor++];
        if(cmd===9){
          if(!this.b.box_glide(s,...args))throw Error("Finger travel outside the contact patch");
        }else if(cmd===8){
          if(!this.b.box_reach(...args))throw Error("Unreachable wrist at "+this.sample);
        }else if(cmd===7){
          if(!this.b.box_cover(s,...args))throw Error("Invalid palm contact at "+this.sample);
        }else if(cmd===6){
          if(!this.b.box_brace(...args))throw Error("Unsupported grip at "+this.sample);
        }else if(!cmd)this.b.box_stop(s);
        else if(!cue(this.b,s,cmd===11?8:cmd===10?6:cmd===1&&args.length>1?7:[0,4,1,3,2,0][cmd],args)){
          throw Error("Unplayable at "+this.sample/RATE+" s on string "+stringName(s)+" gesture "+cmd+" "+args);
        }
      }
      const n = Math.min(128, end-this.sample, (this.events[this.cursor]?.[0] ?? end)-this.sample);
      const watch=capture?capture(this.sample,n):-1;
      if(watch>=0&&watch<n)this.b.box_section(watch);
      if (n <= 0 || !this.b.box_render(n)) throw Error("Outside contact domain at " + this.sample);
      visit(this.sample, this.row, n,watch);
      this.sample += n;
    }
  }
}
