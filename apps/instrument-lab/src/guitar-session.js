// Same sample clock for the two hands. Notes start only after the
// fretting hand seats. Between strokes the instrument keeps evolving.
import {Guitar,STRIDE,stringName} from "./guitar-engine.js";
import {shift,reach,release} from "./guitar-gesture.js";

export class Session {
  constructor(module,assembly,build){
    this.guitar=new Guitar(module,assembly,build,true);
    this.now=0;
    this.queue=[];
    this.release=new Float64Array(this.guitar.count);
    this.ready=0;
    this.openAt=0;
    this.digits=new Int8Array(this.guitar.count);
    this.busy=new Float64Array(4);
    this.playing=Array(4).fill(null);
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
      case "damp": b.box_stop(s);return true;
      case "silence":
        this.playing.fill(null);
        b.box_lift_wrist();
        for(let i=0;i<this.guitar.count;i++)b.box_stop(i);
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
  command(e,stamp=this.now){
    const t=Math.max(this.now,Math.floor(stamp));
    this.changed=true;
    if(e.hush){
      this.queue=this.queue.filter(c=>c.op==="seat"||c.op==="lift"||c.op==="brace");
      this.add(t,"silence");
      release(this.plan,t);
      this.busy.fill(t);
      this.release.fill(0);
      return;
    }
    const shape=e.shape;
    if(shape&&shape.id!==this.grip){
      // Abandon any preparations that haven't actually happened.
      // Keep the old termination long enough for the pad to mute it.
      this.queue.length=0;
      this.busy.fill(0);this.release.fill(0);
      this.add(t,"silence");
      release(this.plan,t);
      let planting=Math.max(t,this.openAt);
      for(let i=0;i<this.guitar.count;i++){
        if(this.digits[i]){
          this.add(t,"lift",i);
          planting=t+480;
        }
      }
      planting=shift(this.plan,shape,this.wires,t,planting);
      this.add(planting,"brace",0,shape.support);
      for(const [s,...params] of shape.stops)this.add(planting,"seat",s,params);
      this.ready=planting+(shape.stops.length?739:0);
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
        }else release(this.plan,t);
      }
      const at=reach(this.plan,m,this.wires,this.models,t,Math.max(t,this.ready,this.busy[d]),Math.max(...this.busy));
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
      this.add(Math.max(t,this.release[e.up]),"damp",e.up);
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
      const count=Math.min(128,end-this.now,(event?event.time:end)-this.now);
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
