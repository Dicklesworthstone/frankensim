// The recital is a single continuous solve. Its four-second files are
// transport boundaries, never attack triggers. Only Web Audio measures
// audible time. GPU latency, seeking a plot and prefetching do not advance it.
import {RATE,clamp,readAsset,readPage,type Mic,type Model,type Page} from "./steinwayTrace";

class Cache<T> {
  private items=new Map<number,{pending:Promise<T>;data?:T}>();
  constructor(private load:(index:number)=>Promise<T>,private capacity=5){}
  get(index:number){return this.items.get(index)?.data;}
  request(index:number){
    const prev=this.items.get(index);
    if(prev){
      this.items.delete(index);
      this.items.set(index,prev);
      return prev.pending;
    }
    const pending=this.load(index);
    const item:{pending:Promise<T>;data?:T}={pending};
    this.items.set(index,item);
    pending.then(data=>{item.data=data;},()=>{
      if(this.items.get(index)===item)this.items.delete(index);
    });
    while(this.items.size>this.capacity)this.items.delete(this.items.keys().next().value!);
    return pending;
  }
}

export type Loop={from:number;to:number};
type Segment={node:AudioBufferSourceNode;start:number;stop:number;from:number;to:number};
let context:AudioContext|undefined;
export function output(){
  return context??=new AudioContext({sampleRate:RATE,latencyHint:"interactive"});
}

export class Recital {
  readonly pages:Cache<Page>;
  private sound:Cache<AudioBuffer>;
  private chain:Segment[]=[];
  private timer=0;
  private epoch=0;
  private paused=0;
  private origin=0;
  private slow=false;
  private extending=false;
  private draining=false;
  private destination?:GainNode;
  private level=.8;
  playing=false;
  buffering=false;
  rate=1;
  loop?:Loop;
  constructor(readonly model:Model,readonly mic:Mic,private change:()=>void,private fail:(e:unknown)=>void,previous?:Recital){
    this.pages=previous?.model===model?previous.pages:new Cache(i=>readPage(model,i));
    const files=model.files[mic];
    if(!files || files.length!==model.files.pages.length)throw new Error("Listening position unavailable");
    this.sound=new Cache(async i=>{
      const data=await (await readAsset(files[i]!)).arrayBuffer();
      const buffer=await output().decodeAudioData(data);
      const count=Math.min(this.size,this.end-i*this.size);
      if(buffer.sampleRate!==RATE || buffer.length!==count || buffer.numberOfChannels!==(mic==="direct"?1:2))
        throw new Error("The audio and performance clocks disagree");
      return buffer;
    },6);
  }
  get size(){return this.model.meta.page;}
  get end(){return this.model.meta.samples;}
  get volume(){return this.level;}
  set volume(f:number){
    this.level=clamp(f,0,1);
    this.destination?.gain.setTargetAtTime(this.level,output().currentTime,.008);
  }
  private wrap(s:number){
    const loop=this.loop;
    if(loop && s>=loop.to)return loop.from+(s-loop.to)%(loop.to-loop.from);
    return clamp(s,0,this.end-1);
  }
  position(){
    if(!this.playing || this.buffering)return this.paused;
    if(this.slow)return this.wrap(Math.floor(this.paused+(performance.now()-this.origin)*RATE*this.rate/1000));
    const ctx=output();
    const now=ctx.currentTime;
    // Use the audio presented to the listener when the device exposes it.
    const stamp=ctx.getOutputTimestamp?.();
    const t=stamp?.contextTime && stamp.performanceTime ?
      clamp(stamp.contextTime+(performance.now()-stamp.performanceTime)*.001,now-.25,now):now;
    while(this.chain.length>1 && this.chain[1]!.start<=t){
      this.chain.shift()!.node.disconnect();
    }
    const part=this.chain[0];
    return part?clamp(part.from+Math.floor((t-part.start)*RATE),part.from,part.to-1):this.paused;
  }
  index(s:number){return Math.floor(clamp(s,0,this.end-1)/this.size);}
  async ready(s:number){
    const i=this.index(s);
    const [page]=await Promise.all([this.pages.request(i),this.sound.request(i)]);
    return page;
  }
  // Includes the preceding page in an analysis window at a seam. A
  // missing packet is unknown, unlike silence outside the movement.
  pressure(start:number,length:number,channel=0){
    const samples=new Float32Array(length);
    let i=Math.max(0,-start);
    while(i<length && start+i<this.end){
      const ix=this.index(start+i),packet=this.sound.get(ix);
      if(!packet)return;
      const src=packet.getChannelData(Math.min(channel,packet.numberOfChannels-1));
      const a=start+i-ix*this.size;
      const n=Math.min(length-i,src.length-a);
      for(let j=0;j<n;j++)samples[i+j]=src[a+j]!*this.model.meta.pa;
      i+=n;
    }
    return samples;
  }
  private stop(){
    ++this.epoch;
    clearInterval(this.timer);
    this.playing=this.slow=this.extending=this.buffering=this.draining=false;
    for(const part of this.chain){part.node.stop();part.node.disconnect();}
    this.chain=[];
    this.destination?.disconnect();
    this.destination=undefined;
  }
  pause(){
    this.paused=this.position();this.stop();this.change();
  }
  dispose(){this.stop();}
  seek(s:number,play=this.playing){
    this.stop();
    this.paused=clamp(Math.round(s),0,this.end-1);
    if(this.loop && (this.paused<this.loop.from||this.paused>=this.loop.to))this.loop=undefined;
    if(play)this.play();
    else this.change();
  }
  play(){
    if(this.playing)return;
    if(this.paused===this.end-1)this.paused=this.loop?.from??0;
    const id=++this.epoch;
    this.playing=true;
    this.slow=this.rate!==1;
    this.origin=performance.now();
    if(!this.slow){
      this.buffering=true;
      const ctx=output();
      this.destination=ctx.createGain();
      this.destination.gain.value=this.level;
      this.destination.connect(ctx.destination);
      ctx.resume().then(()=>this.extend(id),e=>this.error(id,e));
    }
    this.timer=window.setInterval(()=>{
      if(this.slow){
        if(!this.loop && this.position()===this.end-1)this.pause();
      }else if(this.draining){
        if(this.position()===this.end-1)this.pause();
      }else if(!this.extending && this.destination && output().state==="running")void this.extend(id);
    },90);
    this.change();
  }
  private error(id:number,error:unknown){
    if(this.epoch!==id)return;
    this.pause();
    this.fail(error);
  }
  private async extend(id:number){
    if(id!==this.epoch||this.extending||this.draining)return;
    this.extending=true;
    const ctx=output();
    try{
      // Keep running in a background tab too. Never couple scheduling
      // to requestAnimationFrame or to the availability of the 3D data.
      this.position();
      while(id===this.epoch && this.chain.length<12){
        const prev=this.chain.at(-1);
        if(prev && prev.stop-ctx.currentTime>6)break;
        const from=prev?this.wrap(prev.to):this.paused;
        const i=this.index(from);
        const to=Math.min((i+1)*this.size,this.loop?.to??this.end);
        const buffer=await this.sound.request(i);
        if(id!==this.epoch)return;
        const node=ctx.createBufferSource();
        node.buffer=buffer;
        node.connect(this.destination!);
        const start=prev && prev.stop>=ctx.currentTime ? prev.stop : Math.ceil((ctx.currentTime+.035)*RATE)/RATE;
        const duration=(to-from)/RATE;
        node.start(start,(from-i*this.size)/RATE,duration);
        this.chain.push({node,start,stop:start+duration,from,to});
        if(this.buffering){this.buffering=false;this.change();}
        if(!this.loop && to===this.end){this.draining=true;break;}
      }
    }catch(e){this.error(id,e);}
    finally{if(id===this.epoch)this.extending=false;}
  }
}
