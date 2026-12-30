/** Read the performance's signed probes and bind them to the display. */
import { portWork, type PlateModes } from "./plateMotion.ts";
import type { Air } from "./acousticProbes.ts";
import { peakFrequency, pressureLines } from "./pressureSpectrum.ts";
export { secondMoment, alongGrain, plateVelocity, type PlateModes } from "./plateMotion.ts";
export { paths, pressureGrid, type Air } from "./acousticProbes.ts";

// PWR1 stores the mean watts over each 48-sample interval. One watt
// sustained for one millisecond contributes one millijoule of work.
export async function readPower(buffer:ArrayBuffer,take:ArrayBuffer,ms:number){
  const header=36;
  if(!Number.isSafeInteger(ms) || ms<=0 || buffer.byteLength!==header+16*ms ||
     new DataView(buffer).getUint32(0)!==0x50575231)throw new Error("Invalid bridge power");
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",take));
  const stored=new Uint8Array(buffer,4,32);
  if(digest.some((b,i)=>b!==stored[i]))throw new Error("Bridge power belongs to another performance");
  const watts=new Float32Array(buffer,header);
  // C G D A in the solver, D G C A in the scene. Three scene samples per record.
  const sample=portWork(watts,[2,1,0,3],.001,144);
  return (at:number,windowMs:number)=>sample(Math.floor(at/3),windowMs);
}

export type BridgePower=ReturnType<Awaited<ReturnType<typeof readPower>>>;

/** plates: how many nodes the drawn top and back have. */
export async function readModes(buffer:ArrayBuffer,take:ArrayBuffer,seconds:number,plates:number[]):Promise<PlateModes>{
  const view=new DataView(buffer);
  const start=8+view.getUint32(4,true);
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,start-8)));
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",take));
  if(Array.from(digest,v=>v.toString(16).padStart(2,"0")).join("")!==meta.take)
    throw new Error("The plates belong to another performance");
  const {sizes,hz,rate,count}=meta;
  const nodes=sizes[0]+sizes[1];
  if(view.getUint32(0)!==0x504c5631 || start%4 || sizes.length!==2 ||
    sizes[0]!==plates[0] || sizes[1]!==plates[1] || hz.length!==16 ||
    !hz.every((f:number)=>f>0 && f<rate/2) || rate!==1500 || count!==Math.ceil(seconds*rate-1e-6) ||
    buffer.byteLength!==start+hz.length*(count+nodes*4))throw new Error("Invalid plate motion");
  const shapes=new Float32Array(buffer,start,nodes*hz.length);
  if(!shapes.every(Number.isFinite))throw new Error("Invalid shell projection");
  return {sizes,hz,rate,count,shapes,codes:new Int8Array(buffer,start+shapes.byteLength)};
}

const fingerprints=new WeakMap<ArrayBuffer,Promise<ArrayBuffer>>();
export async function readAir(buffer:ArrayBuffer, take:ArrayBuffer, seconds:number, first=0):Promise<Air> {
  const view = new DataView(buffer);
  const size = view.getUint32(4,true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,size)));
  const {rate,count,gap,speed,scales} = meta;
  let hash=fingerprints.get(take);
  if(!hash){
    hash=crypto.subtle.digest("SHA-256",take);
    fingerprints.set(take,hash);
  }
  const digest = new Uint8Array(await hash);
  if (Array.from(digest, v=>v.toString(16).padStart(2,"0")).join("") !== meta.take)
    throw new Error("The air field belongs to another performance");
  const shell = view.getUint32(0)===0x41434633;
  if ((!shell && view.getUint32(0)!==0x41434632) || rate !== 12000 || count!==Math.round(seconds*rate) ||
      (meta.first ?? 0)!==first ||
      !(speed>300 && speed<360) || scales.length!==(shell ? 11 : 5) ||
      !scales.every((s:number)=>s>0 && Number.isFinite(s)) || buffer.byteLength!==8+size+count*(shell ? 7 : 5))
    throw new Error("Inconsistent acoustic probes");
  const codes = new Int8Array(buffer,8+size);
  function unpack(k:number) {
    const data = new Float32Array(shell && k<8 ? count/2 : count);
    for (let i=0;i<data.length;i++) {
      const row=shell ? (k<8 ? 14*i : 14*(i>>1)+3*(i&1)) : 5*i;
      const x = codes[row+k]!/127;
      data[i] = x*Math.abs(x)*scales[k];
    }
    return data;
  }
  if (shell) {
    const {angles,openings}=meta;
    if (count%2 || angles?.length!==7 || !angles.every((v:number,i:number)=>
        Number.isFinite(v) && (i===0 || v>angles[i-1])) || angles[0]>-74 || angles[6]<74 ||
        openings?.length!==2 || !openings.every((p:number[])=>p.length===4 && p.every(Number.isFinite) &&
          Math.abs(p[1]!)<.1 && p[3]!>0 && p[3]!<1))
      throw new Error("Inconsistent shell field");
    return {rate,count,speed,angles,openings,first,sampleStride:2,radius:1,rays:[0,1,2,3,4,5,6].map(unpack),
      plug:unpack(7),positions:[8,9,10].map(unpack)};
  }
  if (!(gap>0 && gap<.1)) throw new Error("Inconsistent bridge spacing");
  return {rate,count,gap,speed,direct:unpack(0),disc:unpack(1),positions:[2,3,4].map(unpack)};
}

// A centred 85.3 ms observation at 12 kHz, also while paused or seeking.
export const fftSize=1024;
const measure=pressureLines(fftSize,fftSize/2);
export function spectrum(air:Air, index:number, listener:number) {
  return measure(air.positions[listener]!,index-fftSize/2);
}

export function strongest(amps:Float32Array, rate:number) {
  return peakFrequency(amps,rate/fftSize,5,Math.floor(5000*fftSize/rate),.0001);
}
