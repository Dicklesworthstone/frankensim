// The recital is a single continuous solve. Its four-second files are
// transport boundaries, never attack triggers. Only Web Audio measures
// audible time. GPU latency, seeking a plot and prefetching do not advance it.
import {RATE,clamp,insist,readAsset,readPage,type Mic,type Model,type Page} from "./steinwayTrace";

type Item<T>={pending:Promise<T>;data?:T;stop:AbortController;asked:number};
class Cache<T> {
  private items=new Map<number,Item<T>>();
  // How long the last one took to come, in seconds.
  lag=0;
  constructor(private name:string,private load:(index:number,signal:AbortSignal)=>Promise<T>,private capacity=5){}
  private drop(index:number,item:Item<T>){
    if(this.items.get(index)===item)this.items.delete(index);
    if(item.data!==undefined)return;
    this.lag=Math.max(this.lag,(performance.now()-item.asked)/1000);
    item.stop.abort();
  }
  get waiting(){return [...this.items.values()].some(item=>item.data===undefined);}
  // On a line slower than the motion, the music overtakes its pictures.
  // Those would only take the line from the sound that comes next.
  // After a jump back the same is true of those far ahead.
  overtaken(index:number,last=Infinity){
    for(const [i,item] of this.items)if((i<index||i>last)&&item.data===undefined)this.drop(i,item);
  }
  get(index:number){return this.items.get(index)?.data;}
  request(index:number){
    const prev=this.items.get(index);
    if(prev){
      this.items.delete(index);
      this.items.set(index,prev);
      return prev.pending;
    }
    const stop=new AbortController(),pending=insist(this.name,()=>this.load(index,stop.signal),stop.signal);
    const item:Item<T>={pending,stop,asked:performance.now()};
    this.items.set(index,item);
    pending.then(data=>{item.data=data;this.lag=(performance.now()-item.asked)/1000;},()=>{
      if(this.items.get(index)===item)this.items.delete(index);
    });
    while(this.items.size>this.capacity){
      const [oldest,gone]=this.items.entries().next().value!;
      this.drop(oldest,gone);
    }
    return pending;
  }
}

// The pressure that drives a loudspeaker to its full scale, in pascals. One
// number for both pianos and every listening position: what is softer at a
// place stays softer. The recital's loudest instant is 8.1 Pa, on the bench;
// its files are written at 32 Pa.
export const FULL_SCALE=9;
export type Loop={from:number;to:number};
type Segment={node:AudioBufferSourceNode;start:number;stop:number;from:number;to:number};
let context:AudioContext|undefined;
export function output(){
  // With its ring switch off an iPhone silences what a page computes, and
  // still plays music. The recital and the keyboard are music.
  const {audioSession}=navigator as Navigator&{audioSession?:{type:string}};
  try{if(audioSession?.type==="auto")audioSession.type="playback";}catch{/* The browser keeps its own choice. */}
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
  private asked=-1;
  private heard=-1;
  private destination?:GainNode;
  private level=.8;
  playing=false;
  buffering=false;
  // The scheduled sound has run out before the next page of it arrived.
  dry=false;
  // A call or a locked phone has stopped the device's clock.
  halted=false;
  rate=1;
  loop?:Loop;
  constructor(readonly model:Model,readonly mic:Mic,private change:()=>void,private fail:(e:unknown)=>void,previous?:Recital){
    this.pages=previous?.model===model?previous.pages:new Cache("The picture",(i,signal)=>readPage(model,i,signal));
    const files=model.files[mic];
    if(!files || files.length!==model.files.pages.length)throw new Error("Listening position unavailable");
    this.sound=new Cache("The sound",async(i,signal)=>{
      const data=await (await readAsset(files[i]!,"high",signal)).arrayBuffer();
      const buffer=await output().decodeAudioData(data);
      const count=Math.min(this.size,this.end-i*this.size);
      if(buffer.sampleRate!==RATE || buffer.length!==count || buffer.numberOfChannels!==(mic==="direct"?1:2))
        throw new Error("The audio and performance clocks disagree");
      return buffer;
    },6);
  }
  get size(){return this.model.meta.page;}
  get end(){return this.model.meta.samples;}
  private get gain(){return this.level*this.model.meta.pa/FULL_SCALE;}
  get volume(){return this.level;}
  set volume(f:number){
    this.level=clamp(f,0,1);
    this.destination?.gain.setTargetAtTime(this.gain,output().currentTime,.008);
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
  listen(s:number){return this.sound.request(this.index(s));}
  // The next picture to load while the music plays, -1 for none now. On a
  // line slower than the pictures two at once would share it, and neither
  // would come in time. So one is loaded after the other, and always the
  // first that will still be needed when it is here.
  ahead(s:number,hold=false){
    if(!this.playing||this.slow||this.loop)return;
    if(hold)return -1;
    const i=this.index(s);
    this.pages.overtaken(i,this.index(s+(this.pages.lag+3)*RATE)+1);
    // One that failed is asked for again only on the next page.
    if(i!==this.heard){this.heard=i;this.asked=-1;}
    if(this.pages.waiting)return -1;
    const here=s+this.pages.lag*RATE,late=this.pages.get(i)||this.index(here+.5*RATE)!==i;
    const next=late?Math.max(i+1,this.index(here+3*RATE)):i;
    if(next===this.asked||next*this.size>=this.end)return -1;
    return this.asked=next;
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
    this.playing=this.slow=this.extending=this.buffering=this.draining=this.dry=this.halted=false;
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
    this.asked=-1;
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
      this.destination.gain.value=this.gain;
      this.destination.connect(ctx.destination);
      ctx.resume().then(()=>this.extend(id),e=>this.error(id,e));
    }
    this.timer=window.setInterval(()=>{
      if(this.slow){
        if(!this.loop && this.position()===this.end-1)this.pause();
      }else if(this.draining){
        if(this.position()===this.end-1)this.pause();
      }else if(!this.extending && this.destination && output().state==="running")void this.extend(id);
      if(this.playing && !this.slow){
        const {state,currentTime}=output(),halted=!this.buffering&&state!=="running";
        const dry=!this.draining && !!this.chain.length && this.chain.at(-1)!.stop<=currentTime;
        if(halted!==this.halted||dry!==this.dry){this.halted=halted;this.dry=dry;this.change();}
      }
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
