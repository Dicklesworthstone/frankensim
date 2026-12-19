import type {Recording} from "./studyArchive.ts";
import {fullScalePa} from "./take.ts";

const rate=48000;
const samples=(t:number)=>Math.round(t*rate);

// The stereo player shows its left channel in the scope. Solo buttons
// address the measured channels in that same interleaved packet.
export const capsule=(ear:number)=>ear===0?0:ear<0?-1:ear-1;

// A single copy per channel. Choose the source once per packet, outside
// the sample loop. There is no conversion between physical listeners.
export function copyPressure(out:Float32Array,offset:number,src:Float32Array,
  channel:number,first:number,n:number){
  if(![first,offset,n].every(Number.isSafeInteger)||![-1,0,1].includes(channel))
    throw Error("Invalid receiver interval");
  const stride=channel<0?1:2;
  let read=first*stride+Math.max(0,channel);
  if(n<1||first<0||offset<0||offset+n>out.length||read+(n-1)*stride>=src.length)
    throw Error("Incomplete receiver interval");
  for(let j=offset;j<offset+n;j++,read+=stride)out[j]=src[read]!/fullScalePa;
}

export function listen(ctx:AudioContext,a:Recording,ear:number,at:number,repeat:number[]|null,
  finish:()=>void,onError:(reason:unknown)=>void,onWait:(slow:boolean)=>void){
  const begin=samples(at),end=repeat?samples(repeat[1]!):a.count;
  const restart=repeat?samples(repeat[0]!):0;
  let index=begin,stopped=false,waiting=false,complete=false;
  let cursor=0,zero=0,origin=begin;
  const scheduled=new Set<AudioBufferSourceNode>();
  let starved=false;
  function report(value:boolean){
    if(starved===value)return;
    starved=value;
    onWait(value);
  }
  function position(){
    if(!zero)return origin/rate;
    const current=origin+Math.max(0,Math.min(cursor,samples(ctx.currentTime))-zero);
    return (repeat&&current>=end?restart+(current-end)%(end-restart):current)/rate;
  }
  function stop(){
    stopped=true;clearInterval(timer);report(false);
    for(const node of scheduled){node.onended=null;node.stop();node.disconnect();}
    scheduled.clear();
  }
  // Build one native loop rotated to the exact cursor. No recurring
  // allocations, scheduling gaps, or fractional offsets on a bar repeat.
  // For normal playback each buffer starts exactly one second after
  // the preceding one, including when the first sample is mid-page.
  async function buffer(){
    const n=repeat?end-restart:Math.min(rate,end-index);
    if(n<=0||index<restart||index>=end||end>a.count)throw Error("Empty audio interval");
    const out=ctx.createBuffer(ear===0?2:1,n,rate);
    let source=index;
    for(let write=0;write<n;){
      const k=Math.floor(source/rate),first=source%rate;
      const count=Math.min(n-write,rate-first,end-source);
      if(!a.hasAudio(k,ear)){
        if(cursor<=samples(ctx.currentTime))report(true);
        await a.receiver(k,ear);
        if(stopped)return;
      }
      const input=ear<0?a.mic:ear>2?a.seatAt(k,ear):a.pairAt(k);
      if(!input)throw Error("Missing receiver at "+k);
      for(let i=0;i<out.numberOfChannels;i++)
        copyPressure(out.getChannelData(i),write,input,ear===0?i:ear>2?-1:capsule(ear),ear<0?source:first,count);
      write+=count;source+=count;
      if(source===end)source=restart;
    }
    return out;
  }
  async function pump(){
    if(stopped||complete)return;
    // A request started during lookahead may outlast the scheduled sound.
    // The timer must keep checking the device clock while it is in flight.
    if(waiting){
      if(cursor<=samples(ctx.currentTime))report(true);
      return;
    }
    waiting=true;
    try{
      while(!stopped&&cursor-samples(ctx.currentTime)<rate*1.6){
        const block=await buffer();
        if(!block||stopped)return;
        const node=ctx.createBufferSource();
        node.buffer=block;
        node.loop=!!repeat;
        node.connect(ctx.destination);
        node.onended=()=>{
          scheduled.delete(node);node.disconnect();
          if(!stopped&&complete&&!scheduled.size)finish();
        };
        const now=samples(ctx.currentTime);
        if(!zero||cursor<now){
          // Choose a binary-exact time (375 frames = 1/128 s). At a
          // fractional frame Chromium can interpolate every sample of an
          // otherwise on-grid buffer, even at unity playback rate.
          origin=index;cursor=zero=Math.ceil((now+256)/375)*375;
        }
        node.start(cursor/rate);
        report(false);
        scheduled.add(node);
        index+=block.length;
        cursor=repeat?Infinity:cursor+block.length;
        if(repeat||index===end){complete=true;clearInterval(timer);break;}
      }
    }catch(reason){if(!stopped)onError(reason);}
    finally{waiting=false;}
  }
  const timer=window.setInterval(()=>void pump(),120);
  queueMicrotask(()=>void pump());
  return {position,stop};
}
