// One physical bank shared by all strings. The render quantum is a
// transport detail. Seating, release and stroke reversal can all split it.
import {STRIDE,SECTION,PA_FULL_SCALE} from "./guitar-engine.js";
import {Session} from "./guitar-session.js";
import {PACKET,ROW_AT,SECTION_AT,copyTraces} from "./guitar-pages.js";
class Live extends AudioWorkletProcessor {
  constructor({processorOptions:m}) {
    super();
    this.session=new Session(m.module,m.assembly,m.name);
    this.origin=null;
    this.listener=m.listener;
    // About 5.6 MiB. Absorb half a second of rendering delay
    // without throwing away pressure samples during a busy frame.
    this.heap=Array.from({length:48},()=>new Float32Array(SECTION_AT+SECTION));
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
        copyTraces(this.packet,this.used,row,offset,n);
        this.used+=n;offset+=n;
        if(this.used===PACKET){
          // A busy canvas may drop a strip of telemetry. It can never
          // queue unbounded copies or hold up audio.
          if(this.heap.length){
            const probes=this.packet;
            const plan=this.session.changed?this.session.plan:null;
            probes.set(row.subarray((offset-1)*STRIDE,offset*STRIDE),ROW_AT);
            probes.set(this.session.guitar.section,SECTION_AT);
            this.port.postMessage({frame:t+offset-PACKET,probes,plan},[probes.buffer]);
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
