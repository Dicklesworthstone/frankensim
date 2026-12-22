import {type Note} from "./jig.ts";
import {verify} from "./archive.ts";
import {crossing} from "./microscope.ts";
import {reply,type Gesture,type Trial} from "./rehearsal.ts";

type FileRef={sha:string;path:string;length:number};
export type Body="concert"|"clare"|"cool"|"sweep";
import {meshBytes} from "./meshBytes.ts";
import {poseWidth} from "../windBoundary.ts";

type Stock={card:string;rho:number;E:number;nu:number};
type Wall={aurum:boolean;grams:number;balance:number;headG:number;tubeG:number;
  free:number;nose:number;socket:{area:number};area:number;ringHz:number;head:Stock;tube:Stock};
type Chunk={state:FileRef;pair:FileRef|null;pressure:string;fields:string;motion:string;detail:string;seats:FileRef[]};
type Manifest={
  events:number[][];
  id:string;body:Body;digest:string;n:number;notes:Note[];geometry:number[];peakPa:number;
  source:{key:string;solver:string;commands:string;wall:Wall};
  room:null|{first:number;images:number;peak:number;room:[number[],number[],number,number]};
  head:FileRef;meshTag:string;wasm:FileRef;observer:FileRef;overview:FileRef;near:string;rays:FileRef[];pages:Chunk[];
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

type Result={rows:Float32Array;mic:Float32Array;rms:Float32Array;motion:Float32Array;rig:number[][]};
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
import type {Stroke} from "./rollExperiment.ts";
export async function tryRoll(b:Recording,roll:Stroke){
  const note=b.notes.find(n=>n.bar===1);
  if(!note||!engine)throw Error("Opening roll unavailable");
  const [wasm,...packets]=await Promise.all([engine,load(b.pages[1]!.state,b.digest),load(b.pages[2]!.state,b.digest)]);
  if(workerFailure)throw workerFailure;
  const job=serial++;
  return new Promise<Pick<Result,"mic"|"rows">>((accept,fail)=>{
    jobs.set(job,{accept,fail});
    try{worker.postMessage({job,roll,wasm,packets,note,card:b.near},packets);}
    catch(e){jobs.delete(job);fail(e);}
  });
}
let observer:Promise<WebAssembly.Module>|undefined;
function sensorFor(b:Manifest){
  if(b.observer.sha===b.wasm.sha)return solver(b);
  return observer??=load(b.observer,b.source.solver).then(bytes=>WebAssembly.compile(bytes));
}
export async function tryBreath(b:Recording,gesture:Gesture,second:boolean){
  if(!engine)throw Error("Instrument unavailable");
  const note=gesture.bar?reply(b.notes,gesture.bar):undefined;
  const i=note?Math.floor(note.start/375):0;
  const [wasm,sensor,...packets]=await Promise.all([engine,sensorFor(b),
    ...(note?[i-1,i].map(k=>load(b.pages[k]!.state,b.digest)):[])]);
  if(workerFailure)throw workerFailure;
  const job=serial++;
  return new Promise<Trial>((accept,fail)=>{
    jobs.set(job,{accept:r=>{
      if("detail" in r&&"inputs" in r&&"frequencies" in r&&"start" in r&&"release" in r&&
        "motion" in r&&r.rig&&r.motion.length===r.mic.length/8*poseWidth)accept(r as Trial);
      else fail(Error("Incomplete breath trial"));
    },fail});
    try{worker.postMessage({job,gesture,second,wasm,observer:sensor,packets,note,card:b.near},packets);}
    catch(e){jobs.delete(job);fail(e);}
  });
}
export function solver(b:Manifest){
  return engine??=load(b.wasm,b.source.solver).then(bytes=>WebAssembly.compile(bytes))
    .catch(e=>{engine=undefined;throw e;});
}
async function solve(b:Manifest,k:number,detail=false){
  const p=b.pages[k]!;
  const [raw,wasm,sensor]=await Promise.all([load(p.state,b.digest),solver(b),detail?sensorFor(b):undefined]);
  if(workerFailure)throw workerFailure;
  const job=serial++,n=Math.min(375,b.n-k*375);
  return new Promise<Result>((accept,fail)=>{
    jobs.set(job,{accept,fail});
    try{
      worker.postMessage({raw,job,n,wasm,fields:p.fields,motion:p.motion,pressure:p.pressure,key:b.digest,card:b.near,
        observer:sensor,detail:p.detail},[raw]);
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
  const seats=new Map<number,Float32Array>();
  // At most a single second of 48 kHz fields per instrument. Only
  // explicit inspection pays for it, never audio streaming or startup.
  let detail:Float32Array|undefined,second=-1,requested=-1;
  // Across a step from one second to the next keep only the neighbour's
  // scope samples. Never keep a second full 32 MB observer page.
  let border:Float32Array|undefined,borderStart=0;
  function keepBorder(rows:Float32Array,k:number,current:number){
    const n=Math.min(192,rows.length/166),offset=k<current?rows.length/166-n:0;
    borderStart=k*48000+offset;
    border=rows.slice(offset*166,(offset+n)*166);
  }
  function microscope(k:number){
    if(!valid(k))return Promise.reject(Error("Invalid microscope second"));
    requested=k;
    if(second===k)return Promise.resolve();
    return once("d"+k,async()=>{
      const result=await solve(b,k,true);
      if(requested===k){
        if(detail&&Math.abs(second-k)===1)keepBorder(detail,second,k);
        else border=undefined;
        second=k;detail=result.rows;
      }
    });
  }
  function instant(index:number){
    if(index<0||index>=count)return;
    if(Math.floor(index/48000)!==second){
      const offset=(index-borderStart)*166;
      return border&&offset>=0&&offset<border.length?border.subarray(offset,offset+166):undefined;
    }
    const pos=(index%48000)*166;
    return detail?.subarray(pos,pos+166);
  }
  async function nextCrossing(start:number,direction:number){
    const edge=b.geometry[26]!,current=second;
    if(!detail||Math.floor(start/48000)!==current)return -1;
    const found=crossing(instant,edge,start,direction,count);
    const other=current+direction;
    if(found>=0||!valid(other))return found;
    const neighbour=await solve(b,other,true);
    if(current!==second||current!==requested)return -1;
    keepBorder(neighbour.rows,other,current);
    // Include the pair that straddles the boundary. The event belongs
    // to the first sample on the new side, even if that is sample zero.
    const boundary=Math.max(current,other)*48000;
    const read=(i:number)=>{
      if(Math.floor(i/48000)!==other)return instant(i);
      const p=i%48000*166;
      return neighbour.rows.subarray(p,p+166);
    };
    return crossing(read,edge,direction>0?boundary-1:Math.min(start,boundary+1),direction,count);
  }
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
  const seatKey=(k:number,ear:number)=>Math.floor(k/4)*3+ear-3;
  function seatAt(k:number,ear:number){
    return seats.get(seatKey(k,ear))?.subarray((k%4)*48000,(k%4+1)*48000);
  }
  function receiver(k:number,ear:number){
    if(!valid(k)||!b.room)return Promise.resolve();
    if(ear<0)return page(k);
    if(ear<=2)return stereo(k);
    const key=seatKey(k,ear);
    if(seats.has(key))return Promise.resolve();
    return once("a"+key,async()=>{
      const file=b.pages[k]!.seats[ear-3]!;
      const signal=new Float32Array(await load(file,b.digest));
      if(signal.length!==Math.min(192000,count-192000*Math.floor(k/4)))throw Error("Seat clock mismatch");
      seats.set(key,signal);
      // Stay within one four-second group of the displayed position.
      for(const old of seats.keys())
        if(seats.size>5&&Math.floor(old/3)!==Math.floor(visible/4)&&old!==key)seats.delete(old);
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
  function player(frame:number){
    const t=Math.max(0,Math.min(b.n*16-1,Math.round(frame)));
    const second=history.get(Math.floor(t/6000)),offset=t%6000*poseWidth;
    if(second?.rig)return {rig:second.rig,pose:second.motion.subarray(offset,offset+poseWidth)};
  }
  function pressure(j:number,side:number){
    if(j<0||j>=count)return 0;
    if(!b.room)return mic[j]!;
    if(side<0)return verified[Math.floor(j/48000)]?mic[j]!:NaN;
    if(side>=2)return seats.get(seatKey(Math.floor(j/48000),side+1))?.[j%192000]??NaN;
    const pair=ears.get(Math.floor(j/48000));
    return pair?pair[2*(j%48000)+side]!:NaN;
  }
  function ray(frame:number,j:number){
    if(frame<0||frame>=b.n*16||!b.room)return 0;
    const k=Math.floor(frame/6000);
    return arcs.get(k)?.[(Math.min(375,b.n-k*375)+frame%6000)*17+j]??NaN;
  }
  return {...b,id:b.body,g:Float32Array.from(b.geometry),count,summary,watts,mic,
    page,stereo,radiation,ray,pressure,sample,player,microscope,instant,nextCrossing,
    hasDetail:(k:number)=>second===k,receiver,seatAt,duration:count/48000,
    focus:(k:number)=>{visible=k;},
    inFlight:(k:number,side:number,space:boolean)=>pending.has("f"+k)||
      (side>=0&&pending.has(side>2?"a"+seatKey(k,side):"s"+k))||(space&&pending.has("r"+k)),
    hasPage:(k:number)=>!valid(k)||history.has(k),
    pairAt:(k:number)=>ears.get(k),
    hasAudio:(k:number,ear:number)=>!valid(k)||!b.room||
      (ear>2?seats.has(seatKey(k,ear)):ear>=0?ears.has(k):verified[k]===1),
    hasRays:(k:number)=>!valid(k)||arcs.has(k),
    rms:(k:number,i:number)=>history.get(Math.floor(k/375))?.rms[k%375*111+i]??0,
    polar:(k:number,i:number)=>arcs.get(Math.floor(k/375))?.[17*(k%375)+i]??0};
}
export type Recording=Awaited<ReturnType<typeof openTake>>;
