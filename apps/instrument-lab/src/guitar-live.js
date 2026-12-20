// AudioWorklet. One shared soundbox for all keyboard and touch voices.
import {Guitar, STRIDE} from "./guitar-engine.js";
class Live extends AudioWorkletProcessor {
  constructor({processorOptions:m}) {
    super();
    this.bank=new Guitar(m.module,m.assembly,m.name);
    this.probes=new Float32Array(STRIDE*768);
    this.listener=m.listener;
    this.used=0;
    this.port.onmessage=({data:e})=>{
      const b=this.bank.b;
      if(e.close)this.closed=true;
      else if(e.listener!=null)this.listener=e.listener;
      else if(e.down) {
        if(!b.box_play(e.s,e.f,e.x,e.depth,e.s<3?0:1))this.port.postMessage({error:"Outside hand range"});
      } else b.box_stop(e.s);
    };
  }
  process(_,[[out]]) {
    if(this.closed)return false;
    const {b,row}=this.bank;
    if(!b.box_render(out.length)){
      this.port.postMessage({error:"Contact exceeded the model. Reopen Play by hand."});
      return false;
    }
    for(let i=0;i<out.length;i++)out[i]=row[i*STRIDE+this.listener];
    this.probes.set(row,this.used*STRIDE);
    this.used+=out.length;
    if(this.used===768){
      this.port.postMessage({frame:currentFrame+out.length-this.used,probes:this.probes});
      this.used=0;
    }
    return true;
  }
}
registerProcessor("nylon",Live);
