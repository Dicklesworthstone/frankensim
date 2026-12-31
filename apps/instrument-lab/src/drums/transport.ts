// The audible clock. Every piece of the set is its own solve, so its sound is its own source here.
// All of them start on one sample of one context; muting one is the listener's choice, not a new take.
import {RATE,clamp,type Sounds,type Take} from "./trace";
import type {Piece} from "./set";
import {playAsMusic} from "../live/liveAudio";

let context:AudioContext|undefined,stopped=()=>{},unused=0;
export function output(){
  if(!context){
    playAsMusic();
    const c=context=new AudioContext({sampleRate:RATE,latencyHint:"interactive"});
    // A phone call, Siri or another program can take the device away. The clock then stands still.
    c.onstatechange=()=>{if(c===context&&c.state!=="running")stopped();};
  }
  return context;
}
/** Settles when the sound device runs. Some never start, and never say so. A page that is busy with its picture misses
 * many of these looks, so ten of them are counted, not ten seconds. */
export async function running(c:AudioContext,press="Play"){
  let timer=0,looks=0;
  const dead=new Promise<never>((_,refuse)=>{timer=window.setInterval(()=>{
    if(c.state!=="running"&&++looks===10)refuse(Error(`The sound does not start. Press “${press}” to try again.`));
  },1000);});
  try{await Promise.race([c.resume(),dead]);}finally{clearInterval(timer);}
}
export type Loop={from:number;to:number};
type Voice={source:AudioBufferSourceNode;gain:GainNode};

export class Transport{
  private voices:Voice[]=[];
  private readonly faders=new Map<Piece,GainNode>();
  private master!:GainNode;
  private began=0;
  private from=0;
  private at=0;
  private wall=0;
  private timer=0;
  private epoch=0;
  private seating=0;
  private speed=1;
  private level=.85;
  private muted=false;
  playing=false;
  loop?:Loop;
  readonly silent=new Set<Piece>();
  /** `sounds` are the take's pieces as they are heard from `place`. */
  constructor(readonly take:Take,public sounds:Sounds,public place:number,private readonly change:()=>void,private readonly fail:(e:unknown)=>void){
    this.connect();
  }
  /** The way to the speakers, through the device that is open now. */
  private connect(){
    const c=output();
    this.master=c.createGain();this.master.gain.value=this.muted?0:this.level;this.master.connect(c.destination);
    for(const piece of this.sounds.keys()){
      const g=c.createGain();g.gain.value=this.silent.has(piece)?0:1;g.connect(this.master);this.faders.set(piece,g);
    }
  }
  get end(){return this.take.meta.samples;}
  get rate(){return this.speed;}
  set rate(r:number){
    const p=this.position(),on=this.playing;
    this.halt();this.speed=r;this.at=p;
    if(on)this.play();else this.change();
  }
  get volume(){return this.level;}
  set volume(v:number){this.level=clamp(v,0,1);this.fade();}
  get mute(){return this.muted;}
  set mute(m:boolean){this.muted=m;this.fade();this.change();}
  private fade(){this.master.gain.setTargetAtTime(this.muted?0:this.level,this.master.context.currentTime,.008);}
  hush(piece:Piece,off:boolean){
    if(off)this.silent.add(piece);else this.silent.delete(piece);
    this.faders.get(piece)?.gain.setTargetAtTime(off?0:1,this.master.context.currentTime,.006);
    this.change();
  }
  private wrap(s:number){
    const l=this.loop;
    return l&&s>=l.to?l.from+(s-l.from)%(l.to-l.from):clamp(s,0,this.end-1);
  }
  /** The sample the listener hears now; fractional in slow motion. */
  position(){
    if(!this.playing)return this.at;
    if(this.speed!==1)return this.wrap(this.at+(performance.now()-this.wall)*RATE*this.speed/1000);
    const c=output(),stamp=c.getOutputTimestamp?.();
    const t=stamp?.contextTime&&stamp.performanceTime?
      clamp(stamp.contextTime+(performance.now()-stamp.performanceTime)/1000,c.currentTime-.25,c.currentTime):c.currentTime;
    return this.wrap(this.from+Math.max(0,t-this.began)*RATE);
  }
  private halt(){
    ++this.epoch;clearInterval(this.timer);this.playing=false;
    for(const {source,gain} of this.voices){source.onended=null;source.stop();gain.disconnect();}
    this.voices=[];
    // An open device costs a phone its battery and can keep another program's music waiting. Play wakes it.
    clearTimeout(unused);unused=window.setTimeout(()=>{void context?.suspend();},30000);
  }
  pause(){this.at=this.position();this.halt();this.change();}
  seek(s:number){
    const on=this.playing;
    this.halt();this.at=clamp(s,0,this.end-1);
    if(this.loop&&(this.at<this.loop.from||this.at>=this.loop.to))this.loop=undefined;
    // Drawn to the end, the music has ended. Play would begin again from the start.
    if(on&&(this.loop||this.at<this.end-2))this.play();else this.change();
  }
  setLoop(l?:Loop){
    const on=this.playing,p=this.position();
    this.halt();this.loop=l;this.at=l&&(p<l.from||p>=l.to)?l.from:p;
    if(on)this.play();else this.change();
  }
  private finish(){this.at=this.end-1;this.halt();this.change();}
  /** Start every piece at one moment of the context, `from` samples into the take. */
  private launch(when:number,from:number){
    const c=output(),id=this.epoch;
    this.voices=[...this.sounds].map(([piece,buffer])=>{
      const source=c.createBufferSource(),gain=c.createGain();
      source.buffer=buffer;source.connect(gain);gain.connect(this.faders.get(piece)!);
      if(this.loop){source.loop=true;source.loopStart=this.loop.from/RATE;source.loopEnd=this.loop.to/RATE;}
      source.start(when,from/RATE);
      return{source,gain};
    });
    const first=this.voices[0]?.source;
    if(first)first.onended=()=>{if(id===this.epoch)this.finish();};
  }
  /** Listen from another place. The performance goes on: the new pair takes over at the same sample, within a tenth of a second. */
  async sit(place:number){
    const id=++this.seating;
    if(place===this.place)return;
    let sounds:Sounds;
    try{sounds=await this.take.hear(place);}
    catch(e){if(id!==this.seating)return;throw e;} // another place was chosen meanwhile
    if(id!==this.seating)return;
    this.place=place;this.sounds=sounds;
    const old=this.voices;
    if(old.length){
      const c=output(),when=c.currentTime+.06,over=when+.03;
      this.launch(when,this.wrap(this.from+(when-this.began)*RATE));
      for(const {gain:{gain}} of this.voices){gain.setValueAtTime(0,c.currentTime);gain.setValueAtTime(0,when);gain.linearRampToValueAtTime(1,over);}
      for(const {source,gain:{gain}} of old){source.onended=null;gain.setValueAtTime(1,when);gain.linearRampToValueAtTime(0,over);source.stop(over+.01);}
    }
    this.change();
  }
  play(){
    if(this.playing)return;
    if(this.at>=this.end-2)this.at=this.loop?.from??0;
    const id=++this.epoch;
    this.playing=true;this.wall=performance.now();
    if(this.speed===1){
      const c=output();
      clearTimeout(unused);
      if(this.master.context!==c)this.connect(); // the device before this one never started
      // The context's clock stands still until the device runs, and the drawn position with it. Scheduled now, the sound
      // does not have to wait for the page, which may be busy building its picture.
      this.from=this.at;this.began=c.currentTime+.03;
      this.launch(this.began,this.from);
      stopped=()=>{if(id===this.epoch&&this.playing){this.pause();this.fail(Error("The sound was interrupted. Press Play to go on."));}};
      running(c).catch(e=>{
        if(id!==this.epoch)return;
        this.halt();
        if(c===context){context=undefined;c.close().catch(()=>{});}
        this.fail(e);this.change();
      });
    }else this.timer=window.setInterval(()=>{if(!this.loop&&this.position()>=this.end-2)this.finish();},60);
    this.change();
  }
  dispose(){++this.seating;this.halt();this.master.disconnect();}
}
