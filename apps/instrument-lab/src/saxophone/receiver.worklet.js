import {Driver,packet,ears,quantum} from "./liveDriver";
// The worklet either advances the model here or consumes a bounded FIFO
// of already solved frames on devices with less CPU headroom.
// The speaker and float WAV use the very same pressure / 5 Pa.
class Receiver extends AudioWorkletProcessor {
  constructor({processorOptions:setup}){
    super();
    if(sampleRate!==48000)throw Error("The wind receiver needs a 48 kHz context.");
    this.fifo=[];
    // A device callback can drain several quanta before giving the
    // worker another turn. Leave extra room for the two ear filters.
    this.minimum=setup?.stereo?16:6;
    this.capacity=this.minimum;
    this.frame=0;
    this.next=0;
    this.waiting=true;
    this.starved=0;
    this.healthy=0;
    this.display=24;
    this.pool=[];
    if(setup?.module){
      this.direct=new Driver(new WebAssembly.Instance(setup.module).exports,setup.body,setup.chart,setup.paths);
      this.field=setup.field;
      this.timer=typeof performance==="object"?()=>performance.now():()=>Date.now();
    }
    this.port.onmessage=({data})=>{
      if(data.input){
        this.input=data.input;
        this.input.onmessage=e=>this.fifo.push(e.data);
        this.input.postMessage(this.capacity);
        this.port.postMessage({ready:true});
      }
      if(data.seen){
        this.display++;
        if(this.direct&&this.pool.length<24)this.pool.push(data.seen);
      }
      if(data.act&&this.direct)this.direct.input(data.act);
      if(data.type==="field")this.field=data.enabled;
      if(data.record){
        this.record=data.record;this.size=0;
      }
      if(data.finish)this.done();
      if(data.stop){
        this.done();
        this.stopped=true;
        this.input?.close();
      }
    };
    if(this.direct)this.port.postMessage({ready:true});
  }
  done(){
    if(!this.record)return;
    this.port.postMessage({saved:this.record,size:this.size},[this.record.buffer]);
    this.record=null;
  }
  process(_in,outputs){
    if(this.stopped)return false;
    const [out,right]=outputs[0];
    if(!out)return true;
    let cursor=0;
    while(cursor<out.length){
      const q=this.fifo;
      if(this.direct){
        if(!q.length){
          if(!this.direct.active)break;
          const data=this.pool.pop()??new Float32Array(packet);
          const start=this.timer();
          this.direct.render(data,this.field);
          q.push({data,field:this.field,cost:this.timer()-start,
            note:this.direct.note,final:!this.direct.active});
        }
      }else if(this.waiting){
        if(q.length<this.capacity-1&&!q.at(-1)?.final)break;
        this.waiting=false;
      }
      if(!q.length){
        this.starved++;this.waiting=true;this.healthy=0;
        if(this.capacity<this.minimum+6){this.capacity+=2;this.input.postMessage(2);}
        break;
      }
      const block=q[0],n=Math.min(128-this.next,out.length-cursor);
      if(right){
        for(let j=0;j<n;j++){
          out[cursor+j]=block.data[ears+this.next+j]/5;
          right[cursor+j]=block.data[ears+quantum+this.next+j]/5;
        }
      }else for(let j=0;j<n;j++)out[cursor+j]=block.data[this.next+j]/5;
      this.next+=n;cursor+=n;
      if(this.next===128){
        q.shift();this.next=0;
        if(!this.direct){
          if(this.capacity>this.minimum&&++this.healthy>1500&&q.length>=this.minimum-1){
            this.capacity--;this.healthy=0;
          }else this.input.postMessage(1);
        }
        if(block.final)this.waiting=true;
        // Bound the amount of work a suspended or busy display can owe.
        // A stale picture must never block or silence the receiver.
        // A final state may borrow a slot so a release always arrives.
        // Repay that debt before posting any more ordinary pictures.
        if(this.display>0||block.final){
          this.display--;
          block.frame=this.frame+cursor;block.missed=this.starved;
          block.clock=currentFrame;
          this.port.postMessage(block,[block.data.buffer]);
        }else if(this.direct)this.pool.push(block.data);
      }
    }
    if(this.record){
      const n=Math.min(out.length,(this.record.length-this.size)/(right?2:1));
      if(right){
        for(let j=0;j<n;j++){
          this.record[this.size++]=out[j];
          this.record[this.size++]=right[j];
        }
      }else{
        this.record.set(out.subarray(0,n),this.size);this.size+=n;
      }
      if(this.size===this.record.length)this.done();
    }
    this.frame+=out.length;
    return true;
  }
}
registerProcessor("flaring-duct-receiver",Receiver);
