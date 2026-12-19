import {type Note} from "./jig.ts";
import {verify} from "./archive.ts";

type FileRef={sha:string;path:string;length:number};
export type Body="concert"|"clare"|"cool"|"sweep";
type Manifest={
  id:Body;digest:string;n:number;notes:Note[];geometry:number[];
  source:{key:string;solver:string;commands:string};
  room:null|{first:number;images:number;peak:number};
  head:FileRef;mic:FileRef;fields:FileRef;energy:FileRef;pair:FileRef[];pages:FileRef[];
};
declare const __AIR_BOOK__:Record<Body,Manifest>;
declare const __AIR_ROOT__:string;
export const book=(id:Body)=>__AIR_BOOK__[id];

export async function readBound(file:FileRef,digest:string,raw:ArrayBuffer){
  await verify({sha256:file.sha,bytes:file.length,url:file.path},raw);
  if(new TextDecoder().decode(new Uint8Array(raw,0,68))!=="AIR1"+digest)
    throw Error("This field belongs to another performance");
  return raw.slice(68);
}
async function load(file:FileRef,digest:string){
  if(file.path.endsWith(".bin")){
    let response=await fetch(__AIR_ROOT__+file.path);
    if(!response.ok)response=await fetch(__AIR_ROOT__+file.path,{cache:"reload"});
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
export function loadHead(id:Body){
  const b=book(id);
  return load(b.head,b.digest);
}
export async function openTake(id:Body,onChecked?:(bytes:number)=>void) {
  const b=book(id);
  const fetchArray=async(f:FileRef)=>{
    const data=new Float32Array(await load(f,b.digest));
    onChecked?.(f.length);
    return data;
  };
  const [mic,fields,energy,pair]=await Promise.all([fetchArray(b.mic),fetchArray(b.fields),
    fetchArray(b.energy),Promise.all(b.pair.map(fetchArray))]);
  const count=b.n*128;
  if(!mic||!fields||!energy||mic.length!==count||fields.length!==b.n*166||
    energy.length!==b.n*150||pair.length!==(b.room?2:0)||pair.some(a=>a.length!==count))
    throw Error("Incompatible clock");
  for(let j=0;j<b.n;j++)if(mic[j*128]!==fields[j*166+164])throw Error("Wrong listener");
  const cache=new Map<number,Float32Array>();
  const pending=new Map<number,Promise<void>>();
  const rms=energy.subarray(0,b.n*111),watts=energy.subarray(b.n*111,b.n*117);
  const polar=energy.subarray(b.n*117,b.n*134),edge=energy.subarray(b.n*134);
  for(let j=0;j<b.n;j++)if(edge[j*16]!==fields[j*166+10])throw Error("Wrong edge trace");
  const sample=(frame:number)=>{
    const k=Math.max(0,Math.min(b.n*16-1,Math.round(frame)));
    const page=cache.get(Math.floor(k/6000));
    if(page) return page.subarray(k%6000*166,(k%6000+1)*166);
    if(k%16===0)return fields.subarray(k/16*166,(k/16+1)*166);
    return undefined;
  };
  function page(k:number):Promise<void>{
    if(cache.has(k)||k<0||k>=b.pages.length)return Promise.resolve();
    const existing=pending.get(k);
    if(existing)return existing;
    const task=fetchArray(b.pages[k]!).then(a=>{
      const rows=Math.min(6000,b.n*16-k*6000);
      if(a.length!==rows*(b.room?183:166))throw Error("Truncated microscope");
      for(let i=0;i<rows;i++){
        if(a[166*i+164]!==mic[(k*6000+i)*8])throw Error("Microphone mismatch");
        if(a[166*i+10]!==edge[k*6000+i])throw Error("Edge force mismatch");
      }
      cache.set(k,a);
      if(cache.size>5)cache.delete(cache.keys().next().value!);
    }).finally(()=>pending.delete(k));
    pending.set(k,task);
    return task;
  }
  function ray(frame:number,j:number){
    if(frame<0||frame>=b.n*16||!b.room)return 0;
    const k=Math.floor(frame/6000);
    const data=cache.get(k);
    return data?.[Math.min(6000,b.n*16-k*6000)*166+17*(frame%6000)+j]??NaN;
  }
  return {...b,g:Float32Array.from(b.geometry),count,mic,pair,fields,polar,rms,watts,edge,sample,page,ray,
    hasPage:(k:number)=>cache.has(k),
    duration:count/48000,
    // The two files are consecutive halves of the interleaved pair.
    pressure:(j:number,side:number)=>{
      if(j<0||j>=count)return 0;
      if(side<0||!pair.length)return mic[j]!;
      const offset=j*2+side;
      return pair[Number(offset>=count)]![offset%count]!;
    }};
}
export type Recording=Awaited<ReturnType<typeof openTake>>;
