// No WASM compilation, solver steps or UI messages on the critical
// input path. A short prefill protects note starts from worker jitter.
class FluteOutput extends AudioWorkletProcessor {
  constructor({processorOptions:{blocks,ring}}){
    super();
    this.queue=new Array(blocks);
    this.prefill=blocks/2;
    this.front=0;
    this.count=0;
    this.offset=0;
    this.running=false;
    this.missed=0;
    if(ring){
      this.shared=new Int32Array(ring,0,1);
      for(let i=0;i<blocks;i++)this.queue[i]=new Float32Array(ring,4+i*3804,951);
      return;
    }
    this.port.onmessage=event=>{
      this.source=event.data;
      this.source.onmessage=({data})=>{
        this.queue[(this.front+this.count)%this.queue.length]=data;
        this.count++;
        if(this.count>=this.prefill||data[950])this.running=true;
      };
    };
  }
  process(_,outputs){
    const [left,right]=outputs[0];
    if(this.shared){
      this.count=Atomics.load(this.shared,0);
      if(this.count>=this.prefill)this.running=true;
    }
    for(let i=0;i<left.length&&this.running;){
      if(!this.count){
        this.running=false;
        this.port.postMessage({missed:++this.missed});
        break;
      }
      const packet=this.queue[this.front];
      const end=Math.min(left.length,i+128-this.offset);
      for(;i<end;i++){
        const j=this.offset++;
        left[i]=packet[j*2];right[i]=packet[j*2+1];
        for(let k=0;k<4;k++)outputs[k+1][0][i]=packet[256+k*128+j];
      }
      if(this.offset===128){
        this.offset=0;
        this.front=(this.front+1)%this.queue.length;
        this.count--;
        if(packet[949])this.port.postMessage(packet.slice(768));
        if(packet[950])this.running=this.count>=this.prefill;
        if(this.shared)Atomics.sub(this.shared,0,1);
        else this.source.postMessage(packet,[packet.buffer]);
      }
    }
    return true;
  }
}
registerProcessor('flute-output',FluteOutput);
