import {arrivingFlac} from "../arrivingSound";

type Card = [number,number,number,number,number,number,number,number,number,number,number,number,number];
export interface Take {
  take:string; keys:string[]; count:number; rate:number; kelvin:number;
  stock?:"gold"|"tin";
  sheet?:{card:string;density:number;young:number;proof?:number;loss:number};
  walls?:Record<string,{peakM:number;kg:number;hoopPa:number;basePa:number}>;
  levels?:Record<string,{rmsPa:number;peakPa:number}>;
  bars:number[];
  scales:number[]; fields:string; audio:Record<string,string>;
  bank:Record<string,[Card,number]>;
  events:Record<string,number[]>;
  positions:Record<string,[number,number,number]>;
  capped:string[];
  episodes:Record<string,[number,number,string]>;
}
export type Instrument=Pick<Take,"keys"|"bank"|"positions"|"capped"|"rate">;
// Follow the foot via the continuously drawn 4′ flute. At the cadence
// the stopped 8′ closes while the pedalboard still has one note to play.
export const keyPipe=(k:string)=>+k>=256&&+k<384?String(+k+384):k;
declare const __ORGAN__:Record<string,{meta:string;overview:string;audio:Record<string,string>;rms:Record<string,number>}>;
// The live keyboard shares keyPipe but has no recording manifest.
const recordings:typeof __ORGAN__=typeof __ORGAN__==="undefined"?{}:__ORGAN__;
export function compare(room:string){
  const baseline=recordings.tin!.rms[room]!,gold=recordings.gold!.rms[room]!;
  return {baseline,gold,db:20*Math.log10(gold/baseline)};
}

const hex=(data:ArrayBuffer)=>Array.from(new Uint8Array(data),x=>x.toString(16).padStart(2,"0")).join("");
// WebKit may fetch an entire FLAC again after a link preload. Consume
// the actual opening requests once, with the same cancellation scope.
export const opening=(window as Window & {
  organOpening?:{controller:AbortController;files:Map<string,Promise<Response>>}
}).organOpening;
async function request(url:string, init:RequestInit) {
  const pending=opening?.files.get(url);
  if(pending)opening!.files.delete(url);
  const res=await (pending??fetch(url,init));
  if(!res.ok) throw Error("Missing " + url);
  return res;
}
async function verified(url:string, digest:string, signal?:AbortSignal) {
  const data=await (await request(url,{signal})).arrayBuffer();
  if(hex(await crypto.subtle.digest("SHA-256",data))!==digest) throw Error("Mismatched "+url);
  return data;
}

// Playback needs the first seconds of the recording but the whole overview,
// so the overview may go first. whole(buffer) tells whether the digest was right.
export async function listen(id:string,room:string,signal:AbortSignal) {
  const file=await request("./"+id+"/"+room+".flac",{signal,priority:"low"});
  const buffer=await arrivingFlac(file,recordings[id]!.audio[room]!);
  signal.throwIfAborted();
  const channels=["chamber","direct"].includes(room)?1:2;
  if(buffer.numberOfChannels!==channels || buffer.length!==8736000 || buffer.sampleRate!==48000)
    throw Error("Wrong microphone clock");
  return buffer;
}

export interface Episode {
  key:string;a:number;b:number;i:number;take:Take;at:(f:number,c:number)=>number;
  counterpart?:Float32Array|null;
}
async function inspect(id:string,take:Take,i:number):Promise<Episode>{
  const key=take.keys[i]!, [a,b,digest]=take.episodes[key]!;
  const columns=take.sheet?88:71, header=32+4*columns;
  const page=await verified("./"+id+"/p"+key+".bin",digest);
  const stream=new Blob([page]).stream().pipeThrough(new DecompressionStream("gzip"));
  const x=await new Response(stream).arrayBuffer();
  if(hex(x.slice(0,32))!==take.take || x.byteLength!==header+2*columns*(b-a))
    throw Error("Wrong inspection data");
  const scales=new Float32Array(x,32,columns);
  const rows=new Int16Array(x,header);
  return {key,a,b,i,take,at:(frame,col)=>{
    if(frame<a||frame>=b)return 0;
    return rows[(frame-a)*columns+col]!/32767*scales[col]!;
  }};
}

// A comparison needs just the other mid-wall probe for this attack.
// Never switch the playing buffer or the primary scene to get it.
export async function compareWall(ep:Episode){
  const id=ep.take.stock==="gold"?"tin":"gold";
  const meta=await verified("./"+id+"/take.json",recordings[id]!.meta);
  const other:Take=JSON.parse(new TextDecoder().decode(meta));
  const [a,b]=other.episodes[ep.key]!;
  if(other.stock!==id||other.keys[ep.i]!==ep.key||a!==ep.a||b!==ep.b||other.rate!==ep.take.rate)
    throw Error("Wall probes do not match");
  const reference=await inspect(id,other,ep.i);
  return Float32Array.from({length:b-a},(_,k)=>reference.at(a+k,79));
}

export async function performanceData(id:string,init:(t:Take)=>void,signal:AbortSignal) {
  const root="./"+id+"/";
  const index=recordings[id]!;
  const [take,decoded]=await Promise.all([
    verified(root+"take.json",index.meta,signal).then(meta=>{
      const t:Take=JSON.parse(new TextDecoder().decode(meta));
      signal.throwIfAborted();
      init(t);
      return t;
    }),
    verified(root+"overview.bin",index.overview,signal).then(raw=>
      new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer())
  ]);
  const frames=take.count*100/take.rate;
  const groups=frames/8, entries=take.keys.length*groups, base=32+entries*4;
  if(hex(decoded.slice(0,32))!==take.take || decoded.byteLength<base+8*34 ||
      (decoded.byteLength-base)%(8*34)!==0)
    throw Error("Probes belong to another performance");
  const offsets=new Uint32Array(decoded,32,entries);
  const field=new Int8Array(decoded,base);
  function sample(offset:number,col:number){
    const v=field[offset+col]!/127;
    return v*Math.abs(v)*take.scales[col]!;
  }
  const pages=new Map<number,Episode>();
  let frame=-1;
  return {
    take,
    async episode(i:number) {
      const saved=pages.get(i);
      if(saved)return saved;
      const episode=await inspect(id,take,i);
      if(pages.size>=4)pages.delete(pages.keys().next().value!);
      pages.set(i,episode);
      return episode;
    },
    seek(seconds:number) {frame=Math.min(frames-1,Math.floor(100*seconds+1e-9)-1);},
    read(i:number,col:number,row=frame) {
      if(row<0||row>=frames)return 0;
      const offset=offsets[i*groups+(row>>3)]!;
      if(!offset)return 0;
      return sample(offset+(row&7)*34,col);
    },
    forEachFlow(i:number,count:number,add:(k:number,q:number,p:number)=>void) {
      // Missing pages contribute eight zero flows. Decode populated pages in row order.
      const limit=Math.min(count,frames+1);
      for(let first=1;first<limit;first+=8){
        let offset=offsets[i*groups+((first-1)>>3)]!;
        if(!offset)continue;
        const end=Math.min(first+8,limit);
        for(let k=first;k<end;k++,offset+=34){
          const q=sample(offset,2);
          if(q)add(k,q,sample(offset,0));
        }
      }
    },
  };
}

type Data=Awaited<ReturnType<typeof performanceData>>;
const draws=new WeakMap<Data,ReturnType<typeof measureWind>>();
export function wind(data:Data){
  let saved=draws.get(data);
  if(!saved){saved=measureWind(data);draws.set(data,saved);}
  return saved;
}

function measureWind({take,forEachFlow}:Data){
  // Frame zero is rest. The first overview sample is the END of the
  // first 10 ms. Sum supply flow, not the oscillating aperture velocity.
  const count=take.count/480+1;
  const voices=Array.from({length:3},()=>new Float64Array(count));
  const total=new Float64Array(count),watts=new Float64Array(count);
  const held:number[][]=[],entrances:number[][]=[];
  take.keys.forEach((key,i)=>{
    const d=Math.floor(+key/128)%3;
    const line=voices[d]!;
    forEachFlow(i,count,(k,q,p)=>{
      line[k]!+=1000*q;
      total[k]!+=1000*q;
      watts[k]!+=q*p;
    });
    if(+key>=384)return;
    const pipe=keyPipe(key);
    const source=pipe===key?i:take.keys.indexOf(pipe);
    const notes=take.events[pipe]!;
    for(let j=0;j<notes.length;j+=2){
      const k=Math.floor(notes[j]!/480);
      (entrances[k]??=[]).push(source);
      // A second division must hold through the entire comparison.
      for(let f=k+1;f*480+2400<=notes[j+1]!;f++)(held[f]??=[]).push(d);
    }
  });
  let start=-1,pipe=-1,rise=0;
  entrances.forEach((ids,k)=>{
    const delta=total[k+5]!-total[k]!;
    if(delta<=rise)return;
    // When a foot and finger arrive together, follow the division that
    // actually adds the most wind, independent of the pipe ordering.
    const increase=(i:number)=>{
      const row=voices[Math.floor(+take.keys[i]!/128)%3]!;
      return row[k+5]!-row[k]!;
    };
    const i=ids.filter(i=>held[k]?.some(d=>d!==Math.floor(+take.keys[i]!/128)%3))
      .sort((a,b)=>increase(b)-increase(a))[0];
    if(i!==undefined){start=k;pipe=i;rise=delta;}
  });
  return {voices,total,watts,start,pipe,rise};
}
