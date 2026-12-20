// One persistent jet, air column and receiver per pipe, including the release.
class OrganBank extends AudioWorkletProcessor {
  constructor({processorOptions:{module,pipes,limit,stops}}){
    super();
    const e=this.engine=new WebAssembly.Instance(module).exports;
    if(sampleRate!==48000)throw Error("Organ requires a 48 kHz clock");
    for(const [id,card] of pipes){
      new Float64Array(e.memory.buffer,e.buffer(0),13).set(card);
      if(!e.add_pipe(id))throw Error("Invalid organ pipe "+id);
    }
    this.samples=new Float32Array(e.memory.buffer,e.buffer(1),128);
    this.probes=new Float32Array(e.memory.buffer,e.buffer(2),18*pipes.length);
    // postMessage clones the entire backing buffer, including any unrelated WASM memory.
    this.probeSnapshot=new Float32Array(this.probes.length);
    this.wind=new Float32Array(e.memory.buffer,e.buffer(4),3);
    this.low=Infinity;this.high=-Infinity;
    this.shared=false;
    this.windRevision=0;
    this.stops=stops;
    this.compass=pipes.length/4;
    this.layer=pipes.length/2;
    this.sleeping=true;
    this.idle=false;
    // Both edges of a tap can arrive before the first quantum. Give the
    // valve time to open. A held finger takes priority over a short tap.
    this.strokes=new Map();
    this.releasing=new Set();
    this.openAfter=new Float64Array(this.layer);
    this.waiting=new Set();
    this.next=0;
    this.port.onmessage=({data:[i,down,option]})=>{
      if(i===-3){
        const division=option;
        this.stops[division]=down;
        // Move only this stop's pallets, including on held keys. Never
        // reset the wind, the underlying pipes or their release tails.
        for(const k of this.strokes.keys()){
          if(this.division(k)===division&&!this.waiting.has(k))e.press(k+this.layer,down);
        }
      }else if(i===-2){
        this.shared=down;
        this.windRevision=option;
        e.shared_wind(down);
        this.low=Infinity;this.high=-Infinity;
      }else if(i<0){
        for(const k of this.strokes.keys())this.release(k);
      }else if(down){
        if(this.strokes.size===limit&&!this.strokes.has(i)){
          if(!this.releasing.size)return;
          this.release(this.releasing.values().next().value);
        }
        if(this.releasing.has(i))this.release(i);
        if(currentFrame<this.openAfter[i]){
          // Reserve the key until the valve closes, even if both edges
          // arrived between quanta. Release all can still cancel it.
          this.strokes.set(i,Infinity);
          this.waiting.add(i);
        }else this.open(i);
      }else if(currentFrame<this.strokes.get(i))this.releasing.add(i);
      else this.release(i);
      this.sleeping=false;
      this.idle=false;
    };
  }
  division(i){return i<this.compass?0:1;}
  open(i){
    this.strokes.set(i,currentFrame+3456); // 72 ms at 48 kHz
    this.engine.press(i,true);
    if(this.stops[this.division(i)])this.engine.press(i+this.layer,true);
  }
  release(i){
    // Pipe::advance closes the pallet over 10.5 ms at 48 kHz. Without
    // a rendered release the next lift starts from full pressure.
    if(!this.waiting.delete(i))this.openAfter[i]=currentFrame+504;
    this.engine.press(i,false);
    this.engine.press(i+this.layer,false);
    this.releasing.delete(i);
    this.strokes.delete(i);
  }
  process(_,outputs){
    if(this.sleeping)return true;
    if(this.waiting.size){
      for(const i of this.waiting)if(currentFrame>=this.openAfter[i]){
        this.waiting.delete(i);
        this.open(i);
      }
    }
    if(this.releasing.size){
      for(const i of this.releasing)if(currentFrame>=this.strokes.get(i))this.release(i);
    }
    const channel=outputs[0][0];
    for(let start=0;start<channel.length;start+=128){
      const n=Math.min(128,channel.length-start);
      if(!this.engine.render(n))throw Error("Non-finite pipe pressure");
      this.low=Math.min(this.low,this.wind[0]);
      this.high=Math.max(this.high,this.wind[1]);
      for(let j=0;j<n;j++)channel[start+j]=this.samples[j]/2;
    }
    if(currentFrame>=this.next){
      this.next=currentFrame+1536;
      // Send the last silent pipe snapshot once. The shared trunk can
      // still be ringing, so keep the meter moving without waking 3D.
      if(!this.idle||this.shared){
        if(!this.idle)this.probeSnapshot.set(this.probes);
        this.port.postMessage({probes:this.idle?undefined:this.probeSnapshot,
          low:this.shared?this.low:0,high:this.shared?this.high:0,
          flow:this.wind[2],shared:this.shared,windRevision:this.windRevision});
      }
      this.idle=this.strokes.size===0;
      for(let i=0;i<this.probes.length;i+=18)if(this.probes[i]){
        this.idle=false;
        break;
      }
      this.sleeping=this.idle&&Math.max(Math.abs(this.low),Math.abs(this.high))<.01;
      this.low=Infinity;this.high=-Infinity;
    }
    return true;
  }
}
registerProcessor("organ-bank",OrganBank);
