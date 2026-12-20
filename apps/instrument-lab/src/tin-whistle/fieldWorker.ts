import {instrument} from "./take.ts";
import {resume} from "./checkpoint.ts";
import {rollExperiment} from "./rollExperiment.ts";
import {rehearse} from "./rehearsal.ts";
import {microscopePage} from "./microscope.ts";
import {verify} from "./archive.ts";

let wasm:WebAssembly.Module|undefined;
const players=new Map<string,ReturnType<typeof instrument>>();
self.onmessage=async({data})=>{
  const {job,key,card,raw,n,fields,pressure}=data;
  try{
    if(data.wasm)wasm=data.wasm;
    if(data.gesture){
      const trial=rehearse(data.wasm,data.observer,card,data.gesture,data.second,data.packets,data.note);
      const {mic,rows,rms,inputs,frequencies,detail}=trial;
      self.postMessage({job,...trial},{transfer:[mic.buffer,rows.buffer,rms.buffer,inputs.buffer,
        frequencies.buffer,detail.buffer,trial.motion.buffer]});
      return;
    }
    if(data.roll){
      const {mic,rows}=rollExperiment(data.wasm,card,data.packets,data.note,data.roll);
      self.postMessage({job,rows,mic},{transfer:[mic.buffer,rows.buffer]});
      return;
    }
    if(data.observer){
      const {mic,rows}=microscopePage(data.observer,card,new Uint8Array(raw),n);
      const check=(bytes:ArrayBuffer,sha256:string)=>verify({sha256,url:key,bytes:bytes.byteLength},bytes);
      await Promise.all([check(mic.buffer,pressure),check(rows.buffer,data.detail)]);
      self.postMessage({job,rows},{transfer:[rows.buffer]});
      return;
    }
    let voice=players.get(key);
    if(!voice){
      voice=instrument(wasm!,card,"breath");
      if(players.size>=3)players.delete(players.keys().next().value!);
      players.set(key,voice);
    }
    const {mic,rows,motion}=resume(voice,new Uint8Array(raw),n);
    const check=(bytes:ArrayBuffer,sha256:string)=>verify({sha256,url:key,bytes:bytes.byteLength},bytes);
    await Promise.all([check(mic.buffer,pressure),check(rows.buffer,fields),check(motion.buffer,data.motion)]);
    const rms=new Float32Array(n*111);
    for(let j=0;j<n;j++)for(let i=0;i<111;i++){
      let sum=0;
      for(let t=0;t<16;t++)sum+=rows[(16*j+t)*166+16+i]!**2;
      rms[j*111+i]=Math.sqrt(sum/16);
    }
    self.postMessage({job,mic,rows,rms,motion,rig:voice.body?.rig},
      {transfer:[mic.buffer,rows.buffer,rms.buffer,motion.buffer]});
  }catch(error){self.postMessage({job,error:String(error)});}
};
