// Same sample clock for the two hands. Notes start only after the
// fretting hand seats. Between strokes the instrument keeps evolving.
import {Guitar,RATE,STRIDE,stringName} from "./guitar-engine.js";
import {shift,reach,release} from "./guitar-gesture.js";

const SEAT=739;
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
    this.openAt=0;
    this.digits=new Int8Array(this.guitar.count);
    this.busy=new Float64Array(4);
    this.playing=Array(4).fill(null);
    this.pulls=new Map();
    this.wires=(build==="gold"?assembly.gold:assembly.wood).concert;
    this.models=assembly.player.digits;
    this.plan={home:[build==="bridge"?50.1:104,-25+5.6*(this.wires.length-6)],fingers:[]};
  }
  add(time,op,s,params,track,arm){
    const q=this.queue;
    let i=q.length;
    while(i>0&&q[i-1].time>time)i--;
    q.splice(i,0,{time,op,s,params,track,arm});
  }
  dispatch(e){
    const {b}=this.guitar;
    const {s,params}=e;
    switch(e.op){
      case "brace": return b.box_brace(...params);
      case "raise":
        b.box_lift_wrist();
        for(let d=0;d<4;d++)if(this.playing[d]?.arm)this.playing[d]=null;
        return true;
      case "stop":
      case "damp":
        b.box_stop(s);
        this.pull(s);
        for(let d=0;d<4;d++)if(this.playing[d]?.s===s)this.playing[d]=null;
        return true;
      case "pull": this.pull(s,params);return true;
      case "silence":
        this.playing.fill(null);
        b.box_lift_wrist();
        for(let i=0;i<this.guitar.count;i++){b.box_stop(i);this.pull(i);}
        return true;
      case "lift":
        if(!this.digits[s])return true;
        if(!b.box_touch(s,4,this.digits[s]))return false;
        this.openAt=this.now+480;
        this.digits[s]=0;
        return true;
      case "seat":
        if(!b.box_touch(s,1,...params))return false;
        this.digits[s]=params[0];
        return true;
      case "sweep":
        this.playing[params[3]]=e;
        return b.box_sweep(...params);
      case "pluck":
        this.playing[params[0]]=e;
        b.box_lift_wrist();
        return b.box_touch(s,0,...params);
    }
    return false;
  }
  // The actuator travels on the same 48 kHz clock as the finger.
  // Controls arrive at arbitrary times. At 1 kHz advance the unloaded
  // position toward its target and apply that load to the current wire.
  pull(s,params){
    let p=this.pulls.get(s);
    if(!p){
      if(!params||!params.bend&&!params.vibrato&&!params.squeeze)return;
      p={tension:this.wires[s][1],pad:0};
      this.pulls.set(s,p);
    }
    p.target=params;
  }
  adjust(){
    for(const [s,p] of this.pulls){
      const {bend=0,vibrato=0,squeeze=0}=p.target??{};
      const tremor=vibrato*Math.sin(2*Math.PI*5.5*this.now/RATE);
      const t=this.wires[s][1]*(1+bend+tremor);
      p.tension=approach(p.tension,t);
      p.pad=approach(p.pad,squeeze);
      if(!this.guitar.b.box_pull(s,p.tension,p.pad))throw Error("Outside string load range");
      if(!vibrato&&p.tension===this.wires[s][1]&&!p.pad)this.pulls.delete(s);
    }
  }
  command(e,stamp=this.now){
    let t=Math.max(this.now,Math.floor(stamp));
    this.changed=true;
    if(e.hush){
      this.depart=0;
      this.queue=this.queue.filter(c=>c.op==="seat"||c.op==="lift"||c.op==="brace");
      this.add(t,"silence");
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
      this.queue=this.queue.filter(c=>c.s!==e.up||!["pluck","damp","pull"].includes(c.op));
      this.add(t,"stop",e.up);
      this.release[e.up]=0;
      return;
    }
    const shape=e.shape;
    if(shape&&shape.id!==this.grip){
      // Abandon any preparations that haven't actually happened.
      // Keep the old termination long enough for the pad to mute it.
      const keep=e.keep??[];
      if(keep.length){
        // A held chord tone keeps its string, digit and contact. A
        // previous note may still be on the way down. Preserve the
        // corresponding preparation as well as the scheduled stroke.
        this.queue=this.queue.filter(c=>c===seated||c.op==="silence"||keep.includes(c.s)&&c.op!=="brace");
        for(let i=0;i<this.guitar.count;i++)if(!keep.includes(i)){
          // The upcoming pluck may cancel a pending key-up, never
          // this stop. Otherwise a nail can let go on a lifted fret.
          this.add(t,"stop",i);
          this.release[i]=0;
        }
      }else{
        this.queue.length=0;
        if(seated)this.queue.push(seated);
        this.busy.fill(0);this.release.fill(0);
        this.add(t,"silence");
        release(this.plan,t,this.now);
      }
      let planting=Math.max(t,this.openAt);
      for(let i=0;i<this.guitar.count;i++){
        if(this.digits[i]&&!keep.includes(i)){
          this.add(t,"lift",i);
          planting=Math.max(planting,t+480);
        }
      }
      const open=planting;
      planting=shift(this.plan,shape,this.wires,t,planting);
      this.add(planting,"brace",0,shape.support);
      for(const [s,...params] of shape.stops)if(!keep.includes(s))this.add(planting,"seat",s,params);
      // An open course only has to clear the previous fret. The hand
      // can complete its free flight while the other hand plucks.
      this.ready=shape.stops.length?planting+SEAT:open;
      this.grip=shape.id;
    }
    const m=e.move;
    if(m){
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
      const at=reach(this.plan,m,this.wires,this.models,t,Math.max(t,this.ready,this.busy[d]),Math.max(...this.busy),this.now);
      if(m.direction){
        // On reversal a stroke in flight can be lifted early.
        this.queue=this.queue.filter(c=>c.op!=="damp");
        this.add(at,"sweep",params[1],params,this.plan.fingers[d],this.plan.arm);
        this.release.fill(0);
      }else{
        this.queue=this.queue.filter(c=>!(c.s===s&&c.op==="damp"));
        this.add(at,"pluck",s,params,this.plan.fingers[d]);
        this.busy[d]=at+1184;
        this.release[s]=at+3520;
      }
    }else if(e.up!=null&&this.release[e.up]){
      this.add(Math.max(t+(e.dwell??0),this.release[e.up]),"damp",e.up);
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
      if(this.pulls.size&&this.now%48===0)this.adjust();
      const count=Math.min(this.pulls.size?48-this.now%48:128,end-this.now,(event?event.time:end)-this.now);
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
