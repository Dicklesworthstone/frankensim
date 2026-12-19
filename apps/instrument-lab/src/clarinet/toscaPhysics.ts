import { readGeometry, magnitude, KEYS, HOLES, RATE } from "./engine";
import engineUrl from "./wind.wasm?url";

// One isolated, unplayed column for the two experiments. No pulse
// response or map sample can be sent to the audio output.
type ProbeEngine={
  memory:WebAssembly.Memory;
  wind_init(flags:number,distance:number):number;
  wind_minimum_rest():number;
  wind_pulse(mask:number,start:boolean):number;
  wind_sources():number;
  wind_field():number;
};
type Load=(name:string)=>Promise<ArrayBuffer>;
export type Chunk={start:number;end:number;from:number;to:number;begin:number;stop:number;bursts:number[];
  signals:Record<string,string>;probe:string;work:number[]};
export type Data={files:Record<string,string>;flags:number;sealed:boolean;maps:string[];reels:string[];
  touches:number[];peaks:Record<string,string>;chunks:Chunk[];observer:number[]|null};
export const vent=1<<23;
export const binHz=3*RATE/32768;
export const mapWidth=201,mapHeight=86;

export function fingers(row:Float32Array) {
  let mask=0;
  for(let i=0;i<HOLES;i++){
    const lift=row[KEYS+i]!;
    if(lift>0 && lift<1)return undefined;
    if(lift===1)mask|=1<<i;
  }
  return mask;
}

function decode(bytes:ArrayBuffer) {
  const words=new Float32Array(bytes), mask=new Uint32Array(bytes);
  const addresses:number[]=[];
  let index=0;
  while(index<mask.length){
    addresses.push(index);
    const m=mask[index++]!;
    if(m>>>26)throw Error("Invalid pressure mask");
    for(let j=0;j<26;j++)if(m & (1<<j))index+=384;
  }
  if(index!==mask.length)throw Error("Short radiation packet");
  return (k:number, out:Float32Array)=>{
    if(addresses[k]===undefined)throw Error("Missing pressure frame");
    let base=addresses[k]!;
    const bits=mask[base++]!;
    out.fill(0);
    for(let j=0;j<26;j++)if(bits&(1<<j)){
      for(let i=0;i<384;i++)out[i*26+j]=words[base++]!;
    }
  };
}

export async function laboratory(engineHash:string, load:Load, frames:number, ready:()=>void, url=engineUrl) {
  const response=await fetch(url), bytes=await response.arrayBuffer();
  const hex=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
  if(hex!==engineHash)throw Error("Different column in the probe lab");
  const wasm=await WebAssembly.compile(bytes);
  const engines=new Map<number,ProbeEngine>();
  function get(flags:number){
    let api=engines.get(flags);
    if(!api){
      api=new WebAssembly.Instance(wasm,{}).exports as unknown as ProbeEngine;
      if(!api.wind_init(flags,.5))throw Error("Cannot load this air column");
      engines.set(flags,api);
    }
    return api;
  }
  const spectra=new Map<string,Promise<Float64Array>>();
  function responseFor(flags:number,mask:number) {
    const key=flags+"/"+mask;
    let task=spectra.get(key);
    if(!task){
      task=(async()=>{
        // One dedicated instance per active scan prevents a rapidly
        // changing fingering from resuming somebody else's pulse.
        const api=new WebAssembly.Instance(wasm,{}).exports as unknown as ProbeEngine;
        if(!api.wind_init(flags,.5))throw Error("Cannot load pulse column");
        const response=new Float32Array(32768);
        for(let i=0;i<response.length;i+=1024) {
          const ptr=api.wind_pulse(mask,i===0);
          if(!ptr)throw Error("Pulse refused");
          response.set(new Float32Array(api.memory.buffer,ptr,1024),i);
          if(i%4096===3072)await new Promise<void>(resolve=>setTimeout(resolve,0));
        }
        return magnitude(response,false);
      })();
      if(spectra.size>=28)spectra.delete(spectra.keys().next().value!);
      spectra.set(key,task);
      task.catch(()=>{if(spectra.get(key)===task)spectra.delete(key);});
    }
    return task;
  }

  let chunk="", data:ReturnType<typeof decode>|undefined;
  let latest="", failure="";
  const cache=new Map<string,Promise<ReturnType<typeof decode>>>();
  function packet(id:string){
    if(!cache.has(id)){
      if(cache.size>=4)cache.delete(cache.keys().next().value!);
      const request=load(id).then(decode);
      cache.set(id,request);
      request.catch(()=>{if(cache.get(id)===request)cache.delete(id);});
    }
    return cache.get(id)!;
  }
  const tiles=Math.ceil(frames/384000);
  function field(take:Data,frame:number,slow:number,sample:number) {
    const at=Math.floor(frame/4000);
    const tile=slow<0?Math.floor(at/96):tiles+slow;
    const id=take.maps[tile]!;
    if(id!==chunk || !data){
      if(latest!==id){
        latest=id;failure="";
        packet(id).then(result=>{
          if(id===latest){chunk=id;data=result;ready();}
        }).catch(()=>{if(id===latest){failure="Map unavailable · select Wavefront to retry";ready();}});
      }
      return failure||"Reading source histories…";
    }
    latest=id;
    const api=get(take.flags);
    const address=api.wind_sources();
    if(!address)throw Error("No source buffer");
    data(slow<0?at%96:sample,new Float32Array(api.memory.buffer,address,26*384));
    const p=api.wind_field();
    if(!p)throw Error("No wavefront");
    return new Float32Array(api.memory.buffer,p,2*mapWidth*mapHeight);
  }
  function geometry(t:Data){
    const api=new WebAssembly.Instance(wasm,{}).exports as unknown as ProbeEngine;
    const profile=readGeometry(api,t.flags,t.observer?.length??0);
    if(t.observer && !profile.layout.slice(-t.observer.length).every((x,i)=>x===t.observer![i]))
      throw Error("Different gold observer in the solver");
    engines.set(t.flags,api);
    return profile;
  }
  // An explicit revisit retries a failed fetch. Never retry on every frame.
  function retryMap(){if(failure){failure="";latest="";}}
  return {wasm,field,responseFor,geometry,retryMap};
}
export type Lab=Awaited<ReturnType<typeof laboratory>>;
