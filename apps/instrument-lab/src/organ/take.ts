type Card = [number,number,number,number,number,number,number,number,number,number,number,number,number];
export interface Take {
  take:string; keys:string[]; count:number; rate:number; kelvin:number;
  stock?:"gold";
  sheet?:{card:string;density:number;young:number;proof:number;loss:number};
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
declare const __ORGAN__:Record<string,{meta:string;overview:string;audio:Record<string,string>;rms:Record<string,number>}>;
export function compare(room:string){
  const baseline=__ORGAN__.warm!.rms[room]!,gold=__ORGAN__.gold!.rms[room]!;
  return {baseline,gold,db:20*Math.log10(gold/baseline)};
}

const hex=(data:ArrayBuffer)=>Array.from(new Uint8Array(data),x=>x.toString(16).padStart(2,"0")).join("");
// WebKit may fetch an entire FLAC again after a link preload. Consume
// the actual opening requests once, with the same cancellation scope.
export const opening=(window as Window & {
  organOpening?:{controller:AbortController;files:Map<string,Promise<Response>>}
}).organOpening;
async function verified(url:string, digest:string, signal?:AbortSignal) {
  const pending=opening?.files.get(url);
  if(pending)opening!.files.delete(url);
  const res=await (pending??fetch(url,{signal}));
  if(!res.ok) throw Error("Missing " + url);
  const data=await res.arrayBuffer();
  if(hex(await crypto.subtle.digest("SHA-256",data))!==digest) throw Error("Mismatched "+url);
  return data;
}

export async function listen(id:string,ctx:AudioContext,room:string,signal:AbortSignal) {
  const bytes=await verified("./"+id+"/"+room+".flac",__ORGAN__[id]!.audio[room]!,signal);
  signal.throwIfAborted();
  const buffer=await ctx.decodeAudioData(bytes);
  const channels=["chamber","direct"].includes(room)?1:2;
  if(buffer.numberOfChannels!==channels || buffer.length!==8736000 || buffer.sampleRate!==48000)
    throw Error("Wrong microphone clock");
  return buffer;
}

export async function performanceData(id:string,init:(t:Take)=>void,signal:AbortSignal) {
  const root="./"+id+"/";
  const index=__ORGAN__[id]!;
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
  const columns=take.sheet?88:71, header=32+4*columns;
  const pages=new Map<number,{key:string;a:number;b:number;i:number;take:Take;at:(f:number,c:number)=>number}>();
  let frame=-1;
  return {
    take,
    async episode(i:number) {
      const saved=pages.get(i);
      if(saved)return saved;
      const key=take.keys[i]!, [a,b,digest]=take.episodes[key]!;
      const page=await verified(root+"p"+key+".bin",digest);
      const stream=new Blob([page]).stream().pipeThrough(new DecompressionStream("gzip"));
      const x=await new Response(stream).arrayBuffer();
      if(hex(x.slice(0,32))!==take.take || x.byteLength!==header+2*columns*(b-a))
        throw Error("Wrong inspection data");
      const scales=new Float32Array(x,32,columns);
      const rows=new Int16Array(x,header);
      const episode={key,a,b,i,take,at:(frame:number,col:number)=>{
        if(frame<a||frame>=b)return 0;
        return rows[(frame-a)*columns+col]!/32767*scales[col]!;
      }};
      if(pages.size>=4)pages.delete(pages.keys().next().value!);
      pages.set(i,episode);
      return episode;
    },
    seek(seconds:number) {frame=Math.min(frames-1,Math.floor(100*seconds+1e-9)-1);},
    read(i:number,col:number,row=frame) {
      if(row<0||row>=frames)return 0;
      const offset=offsets[i*groups+(row>>3)]!;
      if(!offset)return 0;
      const v=field[offset+(row&7)*34+col]!/127;
      return v*Math.abs(v)*take.scales[col]!;
    },
  };
}
export type Episode=Awaited<ReturnType<Awaited<ReturnType<typeof performanceData>>["episode"]>>;
