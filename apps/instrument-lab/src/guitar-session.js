// Same sample clock for the two hands. Notes start only after the
// fretting hand seats. Between strokes the instrument keeps evolving.
import {Guitar,stringName} from "./guitar-engine.js";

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
  }
  add(time,op,s,params){
    const q=this.queue;
    let i=q.length;
    while(i>0&&q[i-1].time>time)i--;
    q.splice(i,0,{time,op,s,params});
  }
  dispatch(e){
    const {b}=this.guitar;
    const {s,params}=e;
    switch(e.op){
      case "brace": return b.box_brace(...params);
      case "damp": b.box_stop(s);return true;
      case "silence":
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
      case "sweep": return b.box_sweep(...params);
      case "pluck":
        b.box_lift_wrist();
        return b.box_touch(s,0,...params);
    }
    return false;
  }
  command(e,stamp=this.now){
    const t=Math.max(this.now,Math.floor(stamp));
    if(e.hush){
      this.queue=this.queue.filter(c=>c.op==="seat"||c.op==="lift"||c.op==="brace");
      this.add(t,"silence");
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
      let planting=Math.max(t,this.openAt);
      for(let i=0;i<this.guitar.count;i++){
        if(this.digits[i]){
          this.add(t,"lift",i);
          planting=t+480;
        }
      }
      this.add(planting,"brace",0,shape.support);
      for(const [s,...params] of shape.stops)this.add(planting,"seat",s,params);
      this.ready=planting+(shape.stops.length?739:0);
      this.grip=shape.id;
    }
    const m=e.move;
    if(m){
      const {d,s,params}=m;
      const at=Math.max(t,this.ready,this.busy[d]);
      if(m.direction){
        // On reversal a stroke in flight can be lifted early.
        this.queue=this.queue.filter(c=>c.op!=="sweep"&&c.op!=="damp"&&c.op!=="pluck");
        this.add(at,"sweep",0,params);
        this.release.fill(0);
        this.busy.fill(at+576);
      }else{
        this.queue=this.queue.filter(c=>!(c.s===s&&c.op==="damp"));
        this.add(at,"pluck",s,params);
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
      accept(this.now,row,count);
      this.now+=count;
    }
  }
}
