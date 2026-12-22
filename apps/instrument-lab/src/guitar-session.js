// Same sample clock for the two hands. Notes start only after the
// fretting hand seats. Between strokes the instrument keeps evolving.
import {Guitar,RATE,STRIDE,LIFT,stringName,hammer,draw} from "./guitar-engine.js";
import {shift,reach,release,retract,withdraw,settle} from "./guitar-gesture.js";
import {homeWrist} from "./guitar-posture.js";

const SEAT=739;
const WINDUP=.05*RATE;
const CONTACT_LEAD=.034*RATE;
// Same free stroke duration as Finger::strike. The escape itself
// still comes from the contact law, independently of this allowance.
const strokeEnd=e=>e.time+Math.ceil((.0135+.65*e.params[6])*RATE);

export class Session {
  constructor(module,assembly,build){
    this.guitar=new Guitar(module,assembly,build,true);
    this.now=0;
    this.queue=[];
    this.release=new Float64Array(this.guitar.count);
    this.ready=0;
    this.depart=0;
    this.rollUntil=0;
    this.openAt=0;
    this.digits=new Int8Array(this.guitar.count);
    this.busy=new Float64Array(4);
    this.playing=Array(4).fill(null);
    this.last=[];
    this.pulls=new Map();
    this.wires=(build==="gold"?assembly.gold:assembly.wood).concert;
    this.models=assembly.player.digits;
    this.plan={home:[build==="bridge"?50.1:104,-25+5.6*(this.wires.length-6)],fingers:[],
               wrist:homeWrist(this.wires.length),approach:assembly.player.approach};
    this.changed=true;
  }
  add(time,op,s,params,track,arm){
    const q=this.queue;
    let i=q.length;
    while(i>0&&q[i-1].time>time)i--;
    const event={time,op,s,params,track,arm};
    q.splice(i,0,event);
    return event;
  }
  dispatch(e){
    const {b}=this.guitar;
    const {s,params}=e;
    switch(e.op){
      case "finger": return b.box_touch(s,...params);
      case "touch":
        this.node={s,d:params[0],off:this.now+Math.ceil(params[7]*RATE)};
        return b.box_touch(s,9,...params);
      case "relax":
        if(this.grip===params.id){
          shift(this.plan,params,this.wires,this.now,this.now);
          this.changed=true;
        }
        return true;
      case "brace": return b.box_brace(...params);
      case "raise":
        b.box_lift_wrist();
        for(let d=0;d<4;d++)if(this.playing[d]?.arm)this.playing[d]=null;
        return true;
      case "stop":
      case "damp":
        if(this.node?.s===s)this.node=null;
        if(params&&this.digits[s]){
          // A slur may have left a lower finger behind this one.
          // Clear it first so a key-up cannot create a pull-off.
          if(this.anchor?.[0]===s){
            if(!b.box_touch(s,4,this.anchor[1]))return false;
            this.anchor=null;
          }
          if(!b.box_touch(s,7,this.digits[s],params))return false;
          this.openAt=Math.max(this.openAt,this.now+params);
          this.digits[s]=0;
          this.grip=null;
          if(this.plan.slur?.s===s)this.plan.slur=null;
          withdraw(this.plan,s,this.now,this.openAt);
          this.changed=true;
        }else b.box_stop(s);
        this.pull(s);
        for(let d=0;d<4;d++)if(this.playing[d]?.s===s)this.playing[d]=null;
        return true;
      case "pull": this.pull(s,params);return true;
      case "silence":
        this.node=null;
        this.playing.fill(null);
        b.box_lift_wrist();
        for(let i=0;i<this.guitar.count;i++){b.box_stop(i);this.pull(i);}
        return true;
      case "lift":
        if(!this.digits[s])return true;
        if(!b.box_touch(s,4,this.digits[s]))return false;
        this.openAt=Math.max(this.openAt,this.now+LIFT);
        this.digits[s]=0;
        return true;
      case "seat":
        if(!b.box_touch(s,1,...params))return false;
        this.digits[s]=params[0];
        return true;
      case "return":
        this.follow(params,params.params[0],e.time);
        return true;
      case "land": {
        // The target string may have changed fret while the hand
        // was approaching. If so, come clear without a forced re-seat.
        if(!b.box_touch(s,8,...params)){
          const d=params[0];
          if(this.plan.fingers[d]===e.track){
            retract(this.plan,d,e.time,this.now);
            this.busy[d]=e.time;
            this.changed=true;
          }
        }
        return true;
      }
      case "sweep":
        this.playing[params[3]]=e;
        return b.box_sweep(...params);
      case "pluck": {
        const d=params[0];
        if(e===this.cycle?.prepared){
          this.plan.repeat={s,d,id:this.cycle.id,time:e.time,x:1000*params[8],depth:e.depth,angle:params[7]};
          this.changed=true;
          this.release[s]=e.time+3520;
          this.cycle.prepared=null;
          this.cycle.due=e.time+this.cycle.period;
        }
        this.last[s]=e;
        this.playing[params[0]]=e;
        b.box_lift_wrist();
        return b.box_touch(s,0,...params);
      }
    }
    return false;
  }
  // The actuator travels on the same 48 kHz clock as the finger.
  // Controls arrive at arbitrary times. At 1 kHz advance the unloaded
  // position toward its target and apply that load to the current wire.
  pull(s,params){
    let p=this.pulls.get(s);
    if(!p){
      if(!params||!params.bend&&!params.vibrato&&!params.rock&&!params.squeeze)return;
      p={tension:this.wires[s][1],pad:0,travel:0};
      this.pulls.set(s,p);
    }
    p.target=params;
  }
  adjust(){
    for(const [s,p] of this.pulls){
      const {bend=0,vibrato=0,squeeze=0,rock=0}=p.target??{};
      const cycle=Math.sin(2*Math.PI*5.5*this.now/RATE);
      const t=this.wires[s][1]*(1+bend+vibrato*cycle);
      p.tension=approach(p.tension,t);
      p.pad=approach(p.pad,squeeze);
      if(rock||p.travel){
        p.travel=approach(p.travel,rock*cycle);
        if(!this.guitar.b.box_glide(s,p.travel,48))throw Error("Outside finger travel range");
      }
      if(!this.guitar.b.box_pull(s,p.tension,p.pad))throw Error("Outside string load range");
      if(!vibrato&&!rock&&!p.travel&&p.tension===this.wires[s][1]&&!p.pad)this.pulls.delete(s);
    }
  }
  // A lower finger can stay planted through successive hammer-ons
  // and pull-offs. Free it before taking another position.
  unpin(t){
    if(!this.anchor)return;
    const [s,d]=this.anchor;
    this.add(t,"finger",s,[4,d]);
    this.anchor=null;
  }
  connect({shape,join,move},t){
    const {s,from,origin,rising}=join;
    const old=origin?.[4]??0;
    if(this.grip!==from||this.digits[s]!==old||!this.release[s]||
       this.now<this.ready||this.queue.some(c=>c.s===s&&c.op==="pluck"))return false;
    const next=shape.stops.find(p=>p[0]===s)?.slice(1);
    const start=Math.max(t,...this.busy);
    const anchored=next&&this.anchor?.[0]===s&&this.anchor[1]===next[0]&&this.anchor[2]===next[9];
    if(anchored)this.anchor=null;
    else this.unpin(start);
    // Hold the outgoing fingertip on the string while the new finger
    // arrives below it. Its free flight only starts after the roll.
    const target=origin?{...shape,seats:[...shape.seats,origin]}:shape;
    const at=anchored||!next?start:shift(this.plan,target,this.wires,start,start);
    this.queue=this.queue.filter(c=>c.s!==s||c.op!=="damp"&&c.op!=="return");
    if(this.last[s]?.rest?.after)this.last[s].rest=null;
    this.add(at,"brace",0,shape.support);
    let end=at;
    if(next&&!anchored){
      if(rising)[next[6],next[7]]=hammer(move.depth);
      this.add(at,"finger",s,[rising?2:1,...next]);
      end+=rising?624:SEAT;
    }
    if(rising&&old)this.anchor=[s,old,shape.anchor[3]];
    const onset=rising?at:end;
    if(!rising){
      this.add(end,"finger",s,[3,old,0,0,0,0,0,draw(old,move.depth)]);
      end+=480;
      this.add(end,"finger",s,[4,old]);
      this.add(end,"relax",s,shape);
    }
    this.grip=shape.id;
    this.digits[s]=next?.[0]??0;
    this.plan.slur={s,rising,onset,end,d:rising?next[0]:old,id:move.id};
    this.rollUntil=this.depart=this.ready=end;
    this.release[s]=end+1152;
    return true;
  }
  quiet(s){
    // A panic can fall between the two fingers. Let the grip finish
    // quietly without a fresh hammer or a pending lateral draw.
    if(s==null||this.plan.slur?.s===s)this.plan.slur=null;
    this.queue=this.queue.filter(c=>{
      if(c.op!=="finger"||s!=null&&c.s!==s)return true;
      if(c.params[0]===2)c.params[0]=1;
      return c.params[0]!==3;
    });
  }
  // Plan just the next rotation. It can still be withdrawn until
  // contact, even if the preceding bass and treble are ringing.
  cancelCycle(t){
    const prepared=this.cycle?.prepared;
    if(prepared){
      this.queue=this.queue.filter(e=>e!==prepared);
      const d=prepared.params[0];
      if(this.plan.fingers[d]===prepared.track){
        retract(this.plan,d,t,this.now);
        this.busy[d]=Math.max(t,prepared.busy);
      }
    }
    this.cycle=null;
  }
  cycleAt(t,cycle){
    if(cycle&&this.cycle?.s===cycle.s&&this.cycle.id===cycle.id){
      // A stream of aftertouch or pedal messages must not restart
      // the clock on every packet. Finish a reach already underway.
      const c=this.cycle;
      if(!c.prepared)c.due=Math.max(t,c.due+cycle.period-c.period);
      c.moves=cycle.moves;c.period=cycle.period;
      return;
    }
    this.cancelCycle(t);
    if(!cycle||!this.release[cycle.s])return;
    const {s,period,moves}=cycle;
    const prev=this.queue.findLast(e=>e.op==="pluck"&&e.s===s)??this.last[s];
    const i=moves.findIndex(m=>m.d===prev?.params[0]);
    const due=Math.max(t+WINDUP,(prev?.time??t)+period,this.ready);
    this.cycle={s,period,moves,id:cycle.id,index:(i+1)%moves.length,due};
  }
  rotate(){
    const c=this.cycle,m=c.moves[c.index];
    c.index=(c.index+1)%c.moves.length;
    const busy=this.busy[m.d];
    const at=this.place(m,this.now,c.due);
    c.prepared=this.add(at,"pluck",m.s,m.params,this.plan.fingers[m.d]);
    c.prepared.busy=busy;
    c.prepared.depth=m.depth;
    c.due=Infinity;
    this.busy[m.d]=at+1184;
    this.changed=true;
  }
  clearAt(s){
    let until=0;
    for(let track of this.plan.fingers){
      while(track){
        if(track.plant&&track.s===s)until=Math.max(until,track.off);
        if(track.start<=this.now)break;
        track=track.previous;
      }
    }
    return until;
  }
  place(move,t,due=t){
    // A pad already damping this wire must leave it before a new
    // attack, even when the incoming digit is a different one.
    if(!move.direction)due=Math.max(due,this.clearAt(move.s));
    return reach(this.plan,move,this.wires,this.models,t,Math.max(due,this.ready,this.busy[move.d]),
      Math.max(...this.busy),this.now);
  }
  follow(e,d,at){
    const {rest,track}=e;
    if(!rest||this.plan.fingers[d]!==track||this.plan.arm!==e.wrist)return;
    const {s,params,after}=rest;
    if(after){
      // A delayed return earns no reservation. Recheck the wrist,
      // digit and ownership of this note at the instant of departure.
      if(this.last[s]!==e||!this.release[s]||this.cycle?.s===s)return;
      if(at==null){
        this.add(track.off+after,"return",s,e);
        return;
      }
    }
    // Leave the partner of a chord alone. A second hand position, a
    // strum or a prepared attack has priority over follow-through.
    if(!after&&this.last[s]&&track.off-this.last[s].time<.060*RATE||
      this.queue.some(q=>q.op==="sweep"||q.op==="silence"||
        q.s===s&&["pluck","touch","finger","stop","lift","seat","damp"].includes(q.op)))return;
    const path=settle(this.plan,this.wires,rest,at??track.off,this.now);
    this.busy[d]=path.off;
    this.add(path.on,"land",s,params,path);
    this.changed=true;
  }
  command(e,stamp=this.now){
    let t=Math.max(this.now,Math.floor(stamp));
    this.changed=true;
    if(e.cycle!==undefined)return this.cycleAt(t,e.cycle);
    if(this.cycle){
      const {s}=this.cycle;
      if(e.hush||e.up===s||e.move?.direction||e.move?.s===s||
         e.shape&&!e.keep?.includes(s))this.cancelCycle(t);
    }
    if(e.shape)this.midi=e.shape.name==="MIDI";
    if(e.hush||e.hard)this.quiet(e.up);
    if(e.join){
      this.plan.lastLink=e.move.id;
      if(this.connect(e,Math.max(t,this.depart)))return;
    }
    if(e.hush){
      this.depart=this.rollUntil;
      this.queue=this.queue.filter(c=>["seat","lift","brace","finger","relax"].includes(c.op));
      this.add(t,"silence");
      // Mute follows the port resets. Their pending note-offs were
      // flushed above. Once any committed transfer has landed, let go
      // of every MIDI stop, including the lower finger of a slur.
      // The on-screen player keeps the selected chord under the hand.
      if(this.midi)for(let s=0;s<this.digits.length;s++){
        if(this.digits[s]||this.queue.some(c=>c.op==="seat"&&c.s===s))
          this.add(Math.max(t,this.ready),"damp",s,LIFT);
      }
      release(this.plan,t,this.now);
      this.busy.fill(t);
      this.release.fill(0);
      return;
    }
    // A MIDI key can arrive while the preceding nail is still under
    // load. Let the stroke run to the end of its prescribed travel
    // before moving a stop out from under it. Do not queue a backlog of
    // keystrokes. A panic or an unplug can still interrupt immediately.
    let seated;
    if(e.keep&&e.shape.id!==this.grip){
      for(const prior of this.playing)if(prior&&!prior.arm&&!e.keep.includes(prior.s)){
        this.depart=Math.max(this.depart,strokeEnd(prior));
      }
      // The first stroke of a new grip is committed once the fretting
      // finger has landed. Preserve only that imminent attack, never
      // a future reach or a whole series of taps.
      seated=this.queue.find(c=>c.op==="pluck"&&this.digits[c.s]&&
        (c.time<this.depart||(!e.keep.length&&this.now>=this.ready-SEAT&&c.time===this.ready)));
      if(seated)this.depart=Math.max(this.depart,strokeEnd(seated));
    }
    if(!e.hard)t=Math.max(t,this.depart);
    if(e.pull){
      this.add(t,"pull",e.pull.s,e.pull);
      return;
    }
    if(e.up!=null&&e.hard){
      this.queue=this.queue.filter(c=>c.s!==e.up||!["touch","pluck","damp","pull","return","land"].includes(c.op));
      this.add(t,"stop",e.up);
      // Panic and unplug must silence even a nail already in motion.
      // Complete a committed finger transfer before lifting its stop.
      if(e.lift)this.add(Math.max(t,this.ready),"damp",e.up,LIFT);
      this.release[e.up]=0;
      return;
    }
    const shape=e.shape;
    if(shape&&shape.id!==this.grip){
      this.unpin(t);
      this.plan.slur=null;
      // Abandon any preparations that haven't actually happened.
      // Keep the old termination long enough for the pad to mute it.
      const keep=e.keep??[];
      if(keep.length){
        // A held chord tone keeps its string, digit and contact. A
        // previous note may still be on the way down. Preserve the
        // corresponding preparation as well as the scheduled stroke.
        this.queue=this.queue.filter(c=>c===seated||c.op==="silence"||c.op==="finger"||
          keep.includes(c.s)&&c.op!=="brace"&&c.op!=="relax");
        for(let i=0;i<this.guitar.count;i++)if(!keep.includes(i)){
          // The upcoming pluck may cancel a pending key-up, never
          // this stop. Otherwise a nail can let go on a lifted fret.
          this.add(t,"stop",i);
          this.release[i]=0;
        }
      }else{
        // A committed finger transfer owns the string until the pad
        // rolls clear. Keep its commands in their original time order.
        this.queue=this.queue.filter(c=>c.op==="finger"||c===seated);
        this.busy.fill(0);this.release.fill(0);
        this.add(t,"silence");
        release(this.plan,t,this.now);
      }
      let planting=Math.max(t,this.openAt);
      for(let i=0;i<this.guitar.count;i++){
        if(this.digits[i]&&!keep.includes(i)){
          this.add(t,"lift",i);
          planting=Math.max(planting,t+LIFT);
        }
      }
      const open=planting;
      planting=shift(this.plan,shape,this.wires,t,planting);
      this.add(planting,"brace",0,shape.support);
      for(const [s,...params] of shape.stops)if(!keep.includes(s))this.add(planting,"seat",s,params);
      // An open course only has to clear the previous fret. The hand
      // can complete its free flight while the other hand plucks.
      this.ready=shape.stops.length?planting+SEAT:shape.touch?planting:open;
      this.grip=shape.id;
    }
    const m=e.move;
    if(m){
      this.plan.slur=null;
      const {d,s,params}=m;
      if(this.plan.arm?.speed){
        this.queue=this.queue.filter(c=>c.op!=="sweep");
        this.add(t,"raise");
        const arm=this.plan.arm;
        if(t<arm.start){
          this.plan.arm=arm.previous;
          const digit=arm.speed>0?0:1;
          this.plan.fingers[digit]=this.plan.fingers[digit]?.previous;
        }else release(this.plan,t,this.now);
      }
      let ready=t;
      if(m.touch){
        // One supporting finger. A repeated key can catch it on
        // approach or under load. Cancel an unplayed pair together,
        // or reverse the active pad and wait for it to come clear.
        this.queue=this.queue.filter(c=>c.s!==s||!["touch","pluck"].includes(c.op));
        if(this.node?.s===s&&this.node.off>t){
          this.add(t,"finger",s,[4,this.node.d]);
          ready=Math.min(this.node.off,t+.050*RATE);
        }
        ready=Math.max(ready,this.ready)+CONTACT_LEAD;
      }
      const at=this.place(m,t,ready);
      if(m.direction){
        // On reversal a stroke in flight can be lifted early.
        this.queue=this.queue.filter(c=>c.op!=="damp");
        this.add(at,"sweep",params[1],params,this.plan.fingers[d],this.plan.arm);
        this.release.fill(0);
      }else{
        this.queue=this.queue.filter(c=>!(c.s===s&&c.op==="damp"));
        if(m.touch)this.add(at-CONTACT_LEAD,"touch",s,m.touch.params);
        const attack=this.add(at,"pluck",s,params,this.plan.fingers[d]);
        if(m.rest){attack.rest=m.rest;attack.wrist=this.plan.arm;}
        this.busy[d]=at+1184;
        this.release[s]=at+3520;
      }
    }else if(e.up!=null&&this.release[e.up]){
      this.add(Math.max(t+(e.dwell??0),this.release[e.up],this.clearAt(e.up)),"damp",e.up,e.lift);
      this.release[e.up]=0;
    }
  }
  render(n,accept,capture){
    const {b,row}=this.guitar;
    const end=this.now+n;
    while(this.now<end){
      let event=this.queue[0];
      while(event&&event.time<=this.now){
        if(!this.dispatch(event))throw Error(event.op+" failed on string "+stringName(event.s));
        this.queue.shift();
        event=this.queue[0];
      }
      const windup=this.cycle?this.cycle.due-WINDUP:Infinity;
      if(windup<=this.now){this.rotate();continue;}
      if(this.pulls.size&&this.now%48===0)this.adjust();
      const count=Math.min(this.pulls.size?48-this.now%48:128,end-this.now,Math.min(event?.time??end,windup)-this.now);
      if(capture)capture(this.now,count,b);
      if(!b.box_render(count))throw Error("String contact left the model at sample "+this.now);
      // Only the stroke is prescribed. Follow-through starts at the
      // actual nail escape, on the last course in a brush.
      for(let d=0;d<4;d++){
        const e=this.playing[d];
        if(!e)continue;
        for(let j=0;j<count;j++)if(row[j*STRIDE+31+10*e.s]){
          e.track.off=this.now+j;
          if(e.arm)e.arm.off=e.track.off;
          this.follow(e,d);
          this.playing[d]=null;
          this.changed=true;
          break;
        }
      }
      accept(this.now,row,count);
      this.now+=count;
    }
  }
}

function approach(current,target){
  return Math.abs(target-current)<1e-9?target:current+(target-current)*.18;
}
