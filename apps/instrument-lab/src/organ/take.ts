type Card = [number,number,number,number,number,number,number,number,number,number,number,number,number];
export interface Take {
  take:string; keys:string[]; count:number; rate:number; kelvin:number;
  bars:number[];
  scales:number[]; fields:string; audio:Record<string,string>;
  bank:Record<string,[Card,number]>;
  events:Record<string,number[]>;
  positions:Record<string,[number,number,number]>;
  capped:string[];
  episodes:Record<string,[number,number,string]>;
}
declare const __ORGAN__:Record<string,string>;

const hex=(data:ArrayBuffer)=>Array.from(new Uint8Array(data),x=>x.toString(16).padStart(2,"0")).join("");
async function verified(url:string, digest:string) {
  const res=await fetch(url);
  if(!res.ok) throw Error("Missing " + url);
  const data=await res.arrayBuffer();
  if(hex(await crypto.subtle.digest("SHA-256",data))!==digest) throw Error("Mismatched "+url);
  return data;
}

export async function performanceData(id:string) {
  const root="./"+id+"/";
  const meta=await verified(root+"take.json",__ORGAN__[id]!);
  const take:Take=JSON.parse(new TextDecoder().decode(meta));
  const raw=await verified(root+"fields.bin",take.fields);
  const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
  const decoded=await new Response(stream).arrayBuffer();
  const frames=take.count*100/take.rate;
  if(hex(decoded.slice(0,32))!==take.take || decoded.byteLength!==32+34*frames*take.keys.length)
    throw Error("Probes belong to another performance");
  const field=new Int8Array(decoded,32);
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
      if(hex(x.slice(0,32))!==take.take || x.byteLength!==316+142*(b-a))
        throw Error("Wrong inspection data");
      const scales=new Float32Array(x,32,71);
      const rows=new Int16Array(x,316);
      const episode={key,a,b,i,take,at:(frame:number,col:number)=>{
        if(frame<a||frame>=b)return 0;
        return rows[(frame-a)*71+col]!/32767*scales[col]!;
      }};
      if(pages.size>=4)pages.delete(pages.keys().next().value!);
      pages.set(i,episode);
      return episode;
    },
    seek(seconds:number) {frame=Math.min(frames-1,Math.floor(100*seconds+1e-9)-1);},
    read(i:number,col:number,row=frame) {
      if(row<0||row>=frames)return 0;
      const v=field[(i*frames+row)*34+col]!/127;
      return v*Math.abs(v)*take.scales[col]!;
    },
    async listen(ctx:AudioContext, room:string) {
      const bytes=await verified(root+room+".flac",take.audio[room]!);
      const buffer=await ctx.decodeAudioData(bytes);
      const channels=["chamber","direct"].includes(room)?1:2;
      if(buffer.numberOfChannels!==channels || buffer.length!==take.count || buffer.sampleRate!==take.rate)
        throw Error("Wrong microphone clock");
      return buffer;
    },
  };
}
export type Episode=Awaited<ReturnType<Awaited<ReturnType<typeof performanceData>>["episode"]>>;
