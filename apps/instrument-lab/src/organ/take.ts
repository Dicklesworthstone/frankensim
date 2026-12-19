type Card = [number,number,number,number,number,number,number,number,number,number,number,number,number];
export interface Take {
  take:string; keys:string[]; count:number; rate:number; kelvin:number;
  scales:number[]; fields:string; audio:Record<string,string>;
  bank:Record<string,[Card,number]>;
  events:Record<string,number[]>;
  positions:Record<string,[number,number,number]>;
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
  let frame=-1;
  return {
    take,
    seek(seconds:number) {frame=Math.min(frames-1,Math.floor(100*seconds+1e-9)-1);},
    read(i:number,col:number) {
      if(frame<0)return 0;
      const v=field[(i*frames+frame)*34+col]!/127;
      return v*Math.abs(v)*take.scales[col]!;
    },
    async listen(ctx:AudioContext, room:string) {
      const bytes=await verified(root+room+".flac",take.audio[room]!);
      const buffer=await ctx.decodeAudioData(bytes);
      if(buffer.numberOfChannels!==1 || buffer.length!==take.count || buffer.sampleRate!==take.rate)
        throw Error("Wrong microphone clock");
      return buffer;
    },
  };
}
