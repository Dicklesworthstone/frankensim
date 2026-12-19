import {rate,tick,type Note} from "./jig.ts";
import {columns,headerLength,fullScalePa,type Variant} from "./take.ts";

export type Asset = {url:string; sha256:string; bytes:number};
export type Program = {
  notes:Note[]; ticks:number; card:string; solver:string; commands:string;
  heads:Asset; breath:Asset; ambient:Asset;
};
export type Take = {
  geometry:Float32Array; pcm:Float32Array; fields:Float32Array; variant:Variant; digest:string;
};

export async function verify(asset:Asset, bytes:ArrayBuffer) {
  if(bytes.byteLength!==asset.bytes) throw Error("Incomplete performance data");
  const hash=await crypto.subtle.digest("SHA-256",bytes);
  const hex=Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,"0")).join("");
  if(hex!==asset.sha256) throw Error("Performance digest mismatch");
  return bytes;
}

export async function unpack(asset:Asset) {
  const response=await fetch(asset.url);
  if(!response.ok || !response.body) throw Error("Missing performance data");
  const stream=response.body.pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

export async function decode(program:Program,variant:Variant,bytes:ArrayBuffer):Promise<Take> {
  const id=program[variant];
  await verify(id,bytes);
  const length=program.ticks*tick;
  if(bytes.byteLength!==(headerLength+length+program.ticks*columns)*4)
    throw Error("Inconsistent take length");
  const geometry=new Float32Array(bytes,0,headerLength);
  if(![2,rate,tick,8,columns,110,24,6].every((x,i)=>geometry[i]===x))
    throw Error("Unsupported header");
  const pcm=new Float32Array(bytes,4*headerLength,length);
  const fields=new Float32Array(bytes,4*(headerLength+length));
  for(let i=0;i<program.ticks;i++) {
    if(pcm[i*tick]!==fields[i*columns+164]) throw Error("Microphone and probes disagree");
  }
  for(let i=0;i<length;i++) pcm[i]=pcm[i]!/fullScalePa;
  return {geometry,pcm,fields,variant,digest:id.sha256};
}
