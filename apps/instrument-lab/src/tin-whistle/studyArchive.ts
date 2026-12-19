import {type Note} from "./jig.ts";
import {verify} from "./archive.ts";

type FileRef={sha:string;path:string;length:number};
export type Body="concert"|"clare"|"cool"|"sweep";
import {meshBytes} from "./meshBytes.ts";

type Stock={card:string;rho:number;E:number;nu:number};
type Wall={aurum:boolean;grams:number;balance:number;headG:number;tubeG:number;
  free:number;nose:number;socket:{area:number};area:number;ringHz:number;head:Stock;tube:Stock};
type Chunk={state:FileRef;pair:FileRef|null;pressure:string;fields:string};
type Manifest={
  id:string;body:Body;digest:string;n:number;notes:Note[];geometry:number[];peakPa:number;
  source:{key:string;solver:string;commands:string;wall:Wall};
  room:null|{first:number;images:number;peak:number};
  head:FileRef;meshTag:string;wasm:FileRef;overview:FileRef;near:string;rays:FileRef[];pages:Chunk[];
};
declare const __AIR_BOOK__:Record<string,Manifest>;
declare const __AIR_ROOT__:string;
export const book=(body:Body,gold=false)=>{
  const b=__AIR_BOOK__[(gold?"gold-":"")+body]!;
  if(!b||b.source.wall.aurum!==gold||b.body!==body)throw Error("Wrong material");
  return b;
};
// Apply the same local load to the two cross sections. This diagnostic
// uses the active pressure field, not the pressure in the alternate take.
export function wallAt(g:Float32Array,wall:Wall,probe:number,pa:number){
  const x=g[8]!*probe/110;
  const region=x<g[27]!?"head":x<g[27]!+g[13]!?"socket":"tube";
  const area=region==="head"?wall.nose:region==="tube"?wall.free:wall.socket.area;
  return {region,nm:pa*area*g[9]!*5e8};
}

export async function readBound(file:FileRef,digest:string,raw:ArrayBuffer){
  await verify({sha256:file.sha,bytes:file.length,url:file.path},raw);
  if(new TextDecoder().decode(new Uint8Array(raw,0,68))!=="AIR1"+digest)
    throw Error("This field belongs to another performance");
  return raw.slice(68);
}
async function load(file:FileRef,digest:string){
  if(file.path.endsWith(".bin")){
    // Bound both the headers and the streamed body. Otherwise a stalled
    // request can keep every instrument control disabled indefinitely.
    const signal=AbortSignal.timeout(90000);
    let response=await fetch(__AIR_ROOT__+file.path,{signal});
    if(!response.ok)response=await fetch(__AIR_ROOT__+file.path,{signal,cache:"reload"});
    if(!response.ok||!response.body)throw Error("Missing pressure data "+response.status);
    const body=response.body.pipeThrough(new DecompressionStream("gzip"));
    return readBound(file,digest,await new Response(body).arrayBuffer());
  }
  const script=document.createElement("script") as HTMLScriptElement & {payload?:string};
  script.src=__AIR_ROOT__+file.path;
  const encoded=await new Promise<string>((ok,no)=>{
    script.onload=()=>script.payload?ok(script.payload):no(Error("Empty archive"));
    script.onerror=()=>no(Error("Missing "+file.path));
    document.head.append(script);
  }).finally(()=>{script.payload=undefined;script.remove();});
  const input=atob(encoded),packed=new Uint8Array(input.length);
  for(let j=0;j<input.length;j++)packed[j]=input.charCodeAt(j);
  const stream=new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
  return readBound(file,digest,await new Response(stream).arrayBuffer());
}
const models=new Map<string,Promise<ArrayBuffer>>();
export function loadHead(b:Manifest){
  if(!models.has(b.meshTag))models.set(b.meshTag,load(b.head,b.meshTag).then(async bytes=>{
    const data=meshBytes(bytes,true);
    await verify({bytes:data.byteLength,url:b.head.path,sha256:b.meshTag},data);
    return data;
  }));
  return models.get(b.meshTag)!;
}

type Result={rows:Float32Array;mic:Float32Array;rms:Float32Array};
type Task={accept:(r:Result)=>void;fail:(reason:Error)=>void};
let worker:Worker,serial=0,engine:Promise<WebAssembly.Module>|undefined;
let workerFailure:Error|undefined;
const jobs=new Map<number,Task>();
export function useWorker(w:Worker){
  worker=w;
  worker.onmessage=({data})=>{
    const entry=jobs.get(data.job);
    if(!entry)return;
    jobs.delete(data.job);
    if(data.error)entry.fail(Error(data.error));else entry.accept(data);
  };
  function failed(message:string){
    workerFailure=Error(message||"Pressure worker unavailable");
    for(const j of jobs.values())j.fail(workerFailure);
    jobs.clear();
  }
  worker.onerror=e=>failed(e.message);
  worker.onmessageerror=()=>failed("Unreadable pressure worker response");
}
async function solve(b:Manifest,k:number){
  const p=b.pages[k]!;
  engine??=load(b.wasm,b.source.solver).then(bytes=>WebAssembly.compile(bytes));
  const [raw,wasm]=await Promise.all([load(p.state,b.digest),engine]);
  if(workerFailure)throw workerFailure;
  const job=serial++,n=Math.min(375,b.n-k*375);
  return new Promise<Result>((accept,fail)=>{
    jobs.set(job,{accept,fail});
    try{
      worker.postMessage({raw,job,n,wasm,fields:p.fields,pressure:p.pressure,key:b.digest,card:b.near},[raw]);
    }catch(e){jobs.delete(job);fail(e);}
  });
}

// The archived score groups repeated attacks under "cut". At tick four
// of the attack the finger has settled but the shortest flick is still
// held. A closed normally open hole means a strike, even on a repeat.
export function performedGesture(n:Note,summary:Float32Array){
  if(n.gesture!=="cut"||!n.mask)return n.gesture;
  const lower=Math.floor(Math.log2(n.mask));
  return summary[(n.start+4)*8+1+lower]!<.5?"strike":"cut";
}

export async function openTake(b:Manifest){
  const data=new Float32Array(await load(b.overview,b.digest));
  const count=b.n*128;
  if(data.length!==b.n*14+(b.room?0:count))throw Error("Incompatible overview");
  const summary=data.subarray(0,b.n*8),watts=data.subarray(b.n*8,b.n*14);
  const mic=b.room?new Float32Array(count):data.subarray(b.n*14);
  // Pressure lives in a contiguous array, even after the much larger
  // microscope rows are evicted. Remember which seconds have been verified.
  const verified=new Uint8Array(b.pages.length);
  const history=new Map<number,Result>();
  const arcs=new Map<number,Float32Array>();
  const ears=new Map<number,Float32Array>();
  const pending=new Map<string,Promise<void>>();
  // Cache a small moving window of 6 kHz rows. The audio and high
  // resolution field come from the same independently verified second.
  async function once(key:string,create:()=>Promise<void>){
    let task=pending.get(key);
    if(!task){
      task=create().finally(()=>pending.delete(key));
      pending.set(key,task);
    }
    return task;
  }
  let visible=0;
  function keep<T>(map:Map<number,T>,k:number,r:T,max=5){
    map.set(k,r);
    if(map.size<=max)return;
    // A slow request from a previous seek must not evict the current
    // frame or either side of a scope, even while playback is paused.
    for(const old of map.keys())if(Math.abs(old-visible)>1){map.delete(old);break;}
  }
  const valid=(k:number)=>k>=0&&k<b.pages.length;
  function page(k:number){
    if(!valid(k)||history.has(k))return Promise.resolve();
    return once("f"+k,async()=>{
      const info=await solve(b,k);
      mic.set(info.mic,k*48000);
      verified[k]=1;
      keep(history,k,info);
    });
  }
  function stereo(k:number){
    if(!valid(k)||!b.room||ears.has(k))return Promise.resolve();
    return once("s"+k,async()=>{
      const pair=new Float32Array(await load(b.pages[k]!.pair!,b.digest));
      if(pair.length!==2*Math.min(48000,count-48000*k))throw Error("Stereo clock mismatch");
      keep(ears,k,pair,7);
    });
  }
  function radiation(k:number){
    if(!valid(k)||!b.room||arcs.has(k))return Promise.resolve();
    return once("r"+k,async()=>{
      const a=new Float32Array(await load(b.rays[k]!,b.digest));
      if(a.length!==Math.min(375,b.n-k*375)*17*17)throw Error("Wavefront clock mismatch");
      keep(arcs,k,a,4);
    });
  }
  function sample(frame:number){
    const t=Math.max(0,Math.min(b.n*16-1,Math.round(frame)));
    return history.get(Math.floor(t/6000))?.rows.subarray(t%6000*166,(t%6000+1)*166);
  }
  function pressure(j:number,side:number){
    if(j<0||j>=count)return 0;
    if(!b.room)return mic[j]!;
    if(side<0)return verified[Math.floor(j/48000)]?mic[j]!:NaN;
    const pair=ears.get(Math.floor(j/48000));
    return pair?pair[2*(j%48000)+side]!:NaN;
  }
  function ray(frame:number,j:number){
    if(frame<0||frame>=b.n*16||!b.room)return 0;
    const k=Math.floor(frame/6000);
    return arcs.get(k)?.[(Math.min(375,b.n-k*375)+frame%6000)*17+j]??NaN;
  }
  return {...b,id:b.body,g:Float32Array.from(b.geometry),count,summary,watts,mic,
    page,stereo,radiation,ray,pressure,sample,duration:count/48000,
    focus:(k:number)=>{visible=k;},
    inFlight:(k:number,side:number,space:boolean)=>pending.has("f"+k)||
      (side>=0&&pending.has("s"+k))||(space&&pending.has("r"+k)),
    hasPage:(k:number)=>!valid(k)||history.has(k),
    pairAt:(k:number)=>ears.get(k),
    hasAudio:(k:number,side:number)=>!valid(k)||!b.room||(side>=0?ears.has(k):verified[k]===1),
    hasRays:(k:number)=>!valid(k)||arcs.has(k),
    rms:(k:number,i:number)=>history.get(Math.floor(k/375))?.rms[k%375*111+i]??0,
    polar:(k:number,i:number)=>arcs.get(Math.floor(k/375))?.[17*(k%375)+i]??0};
}
export type Recording=Awaited<ReturnType<typeof openTake>>;
