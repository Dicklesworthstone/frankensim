// One persistent jet, air column and receiver per key, including the release.
class OrganBank extends AudioWorkletProcessor {
  constructor({processorOptions:{module,pipes}}){
    super();
    const e=this.engine=new WebAssembly.Instance(module).exports;
    if(sampleRate!==48000)throw Error("Organ requires a 48 kHz clock");
    for(const [id,card] of pipes){
      new Float64Array(e.memory.buffer,e.buffer(0),13).set(card);
      if(!e.add_pipe(id))throw Error("Invalid organ pipe "+id);
    }
    this.samples=new Float32Array(e.memory.buffer,e.buffer(1),128);
    this.probes=new Float32Array(e.memory.buffer,e.buffer(2),18*pipes.length);
    this.sleeping=true;
    // Both edges of a tap can arrive before the first quantum. Give the
    // valve time to open. A held finger takes priority over a short tap.
    this.strokes=new Map();
    this.releasing=new Set();
    this.next=0;
    this.port.onmessage=({data:[i,down]})=>{
      if(i<0){
        for(const k of this.strokes.keys())this.release(k);
      }else if(down){
        if(this.strokes.size===4&&!this.strokes.has(i)){
          if(!this.releasing.size)return;
          this.release(this.releasing.values().next().value);
        }
        this.releasing.delete(i);
        this.strokes.set(i,currentFrame+3456); // 72 ms at 48 kHz
        e.press(i,true);
      }else if(currentFrame<this.strokes.get(i))this.releasing.add(i);
      else this.release(i);
      this.sleeping=false;
    };
  }
  release(i){
    this.engine.press(i,false);
    this.releasing.delete(i);
    this.strokes.delete(i);
  }
  process(_,outputs){
    if(this.sleeping)return true;
    if(this.releasing.size){
      for(const i of this.releasing)if(currentFrame>=this.strokes.get(i))this.release(i);
    }
    const channel=outputs[0][0];
    for(let start=0;start<channel.length;start+=128){
      const n=Math.min(128,channel.length-start);
      if(!this.engine.render(n))throw Error("Non-finite pipe pressure");
      for(let j=0;j<n;j++)channel[start+j]=this.samples[j]/2;
    }
    if(currentFrame>=this.next){
      this.next=currentFrame+1536;
      this.port.postMessage(this.probes);
      this.sleeping=this.strokes.size===0;
      for(let i=0;i<this.probes.length;i+=18)if(this.probes[i]){
        this.sleeping=false;
        break;
      }
    }
    return true;
  }
}
registerProcessor("organ-bank",OrganBank);
