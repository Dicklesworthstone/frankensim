import type {Recording} from "./studyArchive.ts";
import {fullScalePa} from "./take.ts";

const rate=48000;
const samples=(t:number)=>Math.round(t*rate);

// Immutable one-second buffers, including the short last second. Timeline
// arithmetic stays in integer audio frames. A loop can span two buffers or
// begin inside one. No fades, time correction or resampling on page joins.
export function listen(ctx:AudioContext,a:Recording,ear:number,at:number,repeat:number[]|null,
  finish:()=>void,onError:(reason:unknown)=>void,onWait:(slow:boolean)=>void){
  const begin=samples(at),end=repeat?samples(repeat[1]!):a.count;
  const restart=repeat?samples(repeat[0]!):0;
  let index=begin,stopped=false,waiting=false,complete=false;
  let cursor=0,zero=0,origin=begin;
  const scheduled=new Set<AudioBufferSourceNode>();
  const cache=new Map<number,AudioBuffer>();
  function position(){
    if(!zero)return origin/rate;
    const current=origin+Math.max(0,Math.min(cursor,samples(ctx.currentTime))-zero);
    return (repeat&&current>=end?restart+(current-end)%(end-restart):current)/rate;
  }
  function stop(){
    stopped=true;clearInterval(timer);
    for(const node of scheduled){node.onended=null;node.stop();node.disconnect();}
    scheduled.clear();cache.clear();
  }
  function buffer(k:number){
    const old=cache.get(k);
    if(old)return old;
    const n=Math.min(rate,a.count-k*rate);
    const out=ctx.createBuffer(ear===0?2:1,n,rate);
    for(let i=0;i<out.numberOfChannels;i++){
      const channel=out.getChannelData(i);
      for(let j=0;j<n;j++)channel[j]=a.pressure(k*rate+j,ear===0?i:-1)/fullScalePa;
    }
    if(cache.size>=4)cache.delete(cache.keys().next().value!);
    cache.set(k,out);
    return out;
  }
  async function pump(){
    if(waiting||stopped||complete)return;
    waiting=true;
    try{
      while(!stopped&&cursor-samples(ctx.currentTime)<rate*1.6){
        const k=Math.floor(index/rate);
        if(!a.hasAudio(k,ear)){
          if(cursor<=samples(ctx.currentTime))onWait(true);
          if(ear===0)await a.stereo(k);else await a.page(k);
          if(stopped)return;
        }
        const block=buffer(k);
        const node=ctx.createBufferSource();
        const offset=index-k*rate,length=Math.min(end-index,block.length-offset);
        if(length<=0)throw Error("Empty audio interval");
        node.buffer=block;
        node.connect(ctx.destination);
        node.onended=()=>{
          scheduled.delete(node);node.disconnect();
          if(!stopped&&complete&&!scheduled.size)finish();
        };
        const now=samples(ctx.currentTime);
        if(!zero||cursor<now){
          // A slow network can exhaust the lookahead. Resume at precisely
          // the first missing source frame when verified data arrives.
          // Choose a binary-exact time (375 frames = 1/128 s). At a
          // fractional frame Chromium can interpolate every sample of an
          // otherwise on-grid buffer, even at unity playback rate.
          origin=index;cursor=zero=Math.ceil((now+256)/375)*375;
        }
        node.start(cursor/rate,offset/rate,length/rate);
        onWait(false);
        scheduled.add(node);
        cursor+=length;index+=length;
        if(index===end){
          if(!repeat){complete=true;clearInterval(timer);break;}
          index=restart;
        }
      }
    }catch(reason){if(!stopped)onError(reason);}
    finally{waiting=false;}
  }
  const timer=window.setInterval(()=>void pump(),120);
  queueMicrotask(()=>void pump());
  return {position,stop};
}
