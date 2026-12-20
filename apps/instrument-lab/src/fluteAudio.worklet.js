import { LiveVoice, packetSize } from './flutePlayer.mjs';

// On capable devices render only when the audio graph asks. Otherwise
// consume the identical packets from a worker with a short prefill.
class FluteOutput extends AudioWorkletProcessor {
  constructor({processorOptions:{blocks,ring,module,card}}){
    super();
    this.queue=new Array(blocks);
    this.prefill=blocks/2;
    this.front=0;
    this.count=0;
    this.offset=0;
    this.running=false;
    this.missed=0;
    if(module){
      this.voice=new LiveVoice(module,card);
      this.queue[0]=new Float32Array(packetSize);
      this.snapshot=this.queue[0].subarray(768);
      this.port.onmessage=({data})=>{
        this.voice.play(data);
        if(!this.voice.resting)this.running=true;
      };
      return;
    }
    if(ring){
      this.shared=new Int32Array(ring,0,2);
      for(let i=0;i<blocks;i++)this.queue[i]=new Float32Array(ring,8+i*4*packetSize,packetSize);
      return;
    }
    this.port.onmessage=event=>{
      this.source=event.data;
      this.source.onmessage=({data})=>{
        this.queue[(this.front+this.count)%this.queue.length]=data;
        this.count++;
      };
    };
  }
  process(_,outputs){
    const left=outputs[0][0],right=outputs[0][1];
    if(this.shared)this.count=Atomics.load(this.shared,0);
    if(!this.voice&&!this.running&&this.count){
      // After an underrun the worker may reach rest before a full
      // prefill. Drain the published tail, including the last exposure.
      const last=(this.front+this.count-1)%this.queue.length;
      this.running=this.count>=this.prefill||!!this.queue[last][950];
    }
    for(let i=0;i<left.length&&this.running;){
      if(this.voice&&!this.offset){
        this.voice.fill(this.queue[0]);
        this.count=1;
      }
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
        if(packet[949])this.port.postMessage(this.snapshot||packet.slice(768));
        if(this.voice){
          this.running=!this.voice.resting;
          continue;
        }
        if(packet[950])this.running=this.count>=this.prefill;
        if(this.shared){
          Atomics.sub(this.shared,0,1);
          // Ask for a refill every two blocks. No interval timers to
          // throttle and no audio buffers copied on the shared path.
          if(this.front%2===0)Atomics.notify(this.shared,0,1);
        }else this.source.postMessage(packet,[packet.buffer]);
      }
    }
    return true;
  }
}
registerProcessor('flute-output',FluteOutput);
