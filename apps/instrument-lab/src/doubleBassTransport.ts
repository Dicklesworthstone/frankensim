import { Pages, bytes, movement, pageAt, type Take } from "./doubleBassRecital";

type Segment={node:AudioBufferSourceNode;when:number;until:number;from:number;to:number};
const clamp=(t:number,a:number,b:number)=>Math.min(b,Math.max(a,t));

/** FLAC pages contain contiguous PCM sample intervals. Schedule on the
 * device clock, never concatenate at a timer tick or a paint callback.
 * Seeking, looping and changing a seat all go through the same cursor. */
export class Transport {
  private decoder?:OfflineAudioContext;
  private audio=new Pages(7,async url=>{
    const raw=await bytes(url);
    this.decoder??=new OfflineAudioContext(2,1,48000);
    const buffer=await this.decoder.decodeAudioData(raw);
    if(buffer.sampleRate!==48000||buffer.duration!==this.take.page)
      throw Error("Invalid listening interval");
    return buffer;
  });
  private clock?:AudioContext;
  private pieces:Segment[]=[];
  private generation=0;
  private scheduled=false;
  private cursor=0;
  private timer?:number;
  private range?:[number,number];
  private speed=1;
  seat="pair";
  playing=false;
  loading=false;
  constructor(public take:Take,private paint:()=>void,private failed:(reason:unknown)=>void){}

  get loop(){return this.range;}
  get rate(){return this.speed;}
  get time(){
    const now=this.clock?.currentTime??0;
    for(let j=this.pieces.length-1;j>=0;j--){
      const a=this.pieces[j]!;
      if(a.when<=now)return clamp(a.from+this.speed*(now-a.when),a.from,a.to);
    }
    return this.cursor;
  }

  sound(i:number){
    const name=this.take.files[this.seat]?.[i];
    return name?this.audio.get(name):undefined;
  }
  async nearby(i:number){
    const name=this.take.files[this.seat]?.[i];
    if(name)return this.audio.load(name);
  }
  async prepare(t:Take,seat:string,time:number){
    const i=pageAt(t,time),url=t.files[seat]?.[i];
    if(!url)throw Error("That seat is unavailable");
    const [buffer]=await Promise.all([this.audio.load(url),movement(t,i)]);
    return buffer;
  }
  private stop(){
    this.generation++;
    this.cursor=this.time;
    this.scheduled=false;
    for(const p of this.pieces){
      p.node.stop();
      p.node.disconnect();
    }
    this.pieces=[];
    clearInterval(this.timer);
    this.loading=false;
  }
  pause(){
    this.stop();
    this.playing=false;
    this.paint();
  }
  play(){
    if(this.playing)return;
    if(this.cursor>=this.take.seconds)this.cursor=0;
    if(this.range&&(this.cursor<this.range[0]||this.cursor>=this.range[1]))this.cursor=this.range[0];
    this.playing=true;
    this.start();
  }
  seek(time:number){
    this.stop();
    this.cursor=clamp(time,0,this.take.seconds);
    if(this.range&&(time<this.range[0]||time>=this.range[1]))this.range=undefined;
    if(this.playing&&this.cursor<this.take.seconds)this.start();
    else {
      this.playing=false;
      const id=this.generation;
      this.prepare(this.take,this.seat,this.cursor).then(()=>{
        if(id===this.generation)this.paint();
      }).catch(e=>{if(id===this.generation)this.failed(e);});
      this.paint();
    }
  }
  change(take:Take,seat:string){
    this.take=take;
    this.seat=seat;
    this.seek(this.time);
  }
  tempo(speed:number){
    this.stop();
    this.speed=speed;
    if(this.playing)this.start();
    else this.paint();
  }
  repeat(range?:[number,number]){
    this.range=range;
    this.seek(range?range[0]:this.time);
  }
  private start(){
    const id=this.generation;
    this.loading=true;
    this.paint();
    try{
      const clock=this.clock??=new AudioContext({sampleRate:48000,latencyHint:"playback"});
      void clock.resume().then(()=>{
        if(id!==this.generation)return;
        this.timer=window.setInterval(()=>this.pump(),120);
        this.pump();
      }).catch(e=>this.fail(id,e));
    }catch(e){this.fail(id,e);}
  }
  private fail(id:number,e:unknown){
    if(id!==this.generation)return;
    this.pause();
    this.failed(e);
  }
  private pump(){
    if(!this.playing||this.scheduled)return;
    const id=this.generation, clock=this.clock!, now=clock.currentTime;
    while(this.pieces.length>1&&this.pieces[1]!.when<=now){
      this.pieces.shift()!.node.disconnect();
    }
    const prev=this.pieces.at(-1);
    if(prev&&prev.until>now+4.5)return;
    let at=prev?.to??this.cursor;
    if(this.range&&at>=this.range[1])at=this.range[0];
    if(at>=this.take.seconds){
      if(!prev||prev.until<=now)this.pause();
      return;
    }
    const from=at, page=pageAt(this.take,from), begin=page*this.take.page;
    const to=Math.min(begin+this.take.page,this.range?.[1]??this.take.seconds);
    this.scheduled=true;
    // Keep the resolved buffer through a slow pose download. Other
    // (now superseded) seeks can fill the entire audio cache meanwhile.
    this.prepare(this.take,this.seat,from).then(buffer=>{
      if(id!==this.generation)return;
      const node=clock.createBufferSource();
      node.buffer=buffer;
      node.playbackRate.value=this.speed;
      node.connect(clock.destination);
      const when=prev&&prev.until>=clock.currentTime?prev.until:clock.currentTime+.02;
      const until=when+(to-from)/this.speed;
      node.start(when,from-begin,to-from);
      this.pieces.push({node,when,until,from,to});
      this.scheduled=false;
      this.loading=false;
      this.paint();
      this.pump();
    }).catch(e=>this.fail(id,e));
  }
}
