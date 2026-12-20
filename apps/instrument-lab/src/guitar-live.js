// One physical bank shared by all strings. The render quantum is a
// transport detail. Seating, release and stroke reversal can all split it.
import {STRIDE,PA_FULL_SCALE} from "./guitar-engine.js";
import {Session} from "./guitar-session.js";
const PACKET=512;
class Live extends AudioWorkletProcessor {
  constructor({processorOptions:m}) {
    super();
    this.session=new Session(m.module,m.assembly,m.name);
    this.origin=null;
    this.listener=m.listener;
    this.heap=Array.from({length:6},()=>new Float32Array(STRIDE*PACKET));
    this.packet=this.heap.pop();
    this.used=0;
    this.capture=(t,count,b)=>{
      if(this.used+count>=PACKET)b.box_section(PACKET-1-this.used);
    };
    this.write=(t,row,count)=>{
      for(let i=0;i<count;i++)this.out[this.written++]=row[i*STRIDE+this.listener]/PA_FULL_SCALE;
      let offset=0;
      while(offset<count){
        const n=Math.min(count-offset,PACKET-this.used);
        this.packet.set(row.subarray(offset*STRIDE,(offset+n)*STRIDE),this.used*STRIDE);
        this.used+=n;offset+=n;
        if(this.used===PACKET){
          // A busy canvas may drop a strip of telemetry. It can never
          // queue unbounded copies or hold up audio.
          if(this.heap.length){
            const probes=this.packet;
            const plan=this.session.changed?this.session.plan:null;
            this.port.postMessage({frame:t+offset-PACKET,probes,plan,section:this.session.guitar.section.slice()},[probes.buffer]);
            this.session.changed=false;
            this.packet=this.heap.pop();
          }
          this.used=0;
        }
      }
    };
    this.port.onmessage=({data:e})=>{
      if(e.close)this.closed=true;
      else if(e.returned)this.heap.push(e.returned);
      else if(e.listener!=null)this.listener=e.listener;
      else this.session.command(e,e.frame-(this.origin??currentFrame));
    };
  }
  process(_,[[out]]) {
    if(this.closed)return false;
    this.origin??=currentFrame;
    this.out=out;this.written=0;
    try { this.session.render(out.length,this.write,this.capture); }
    catch(e){this.port.postMessage({error:String(e)});return false;}
    return true;
  }
}
registerProcessor("nylon",Live);
