import {gunzip,named} from "../arrivingParts";
import {readPlayer} from "../celloPlayer";
import type {HandStudy} from "../violinHands";
import type {Setup} from "./replay";
import worklet from "../violin.worklet.js?url&no-inline";

type Desk=Setup & {
  hand:HandStudy;grip:number[];crossing:number[];suspension:number[];travel:number[];
  cardBytes:number;frames:number;modes:number;omitted:number;ringFrames:number
};
declare const __VIOLA_LIVE__:{
  setup:string;model:string;wasm:string;rest:string;digest:string;duration:number;
  phrase:[number,number,number,number][]
};
const files=__VIOLA_LIVE__;
const asset=(name:string)=>named("../"+name);
export const setup=asset(files.setup).then(b=>JSON.parse(new TextDecoder().decode(b)) as Desk);
export async function rest(){
  // A single at-rest pose before the first stroke. Live motion comes
  // exclusively from the force processor once it starts.
  const bytes=await gunzip(await asset(files.rest));
  return (await readPlayer(bytes.buffer as ArrayBuffer,{count:3*files.duration,player:files.digest})).at(0);
}
export const phrase=files.phrase;
type Instrument={module:WebAssembly.Module;data:ArrayBuffer};
let stock:Promise<Instrument>|undefined;
export function prepare(){
  return stock??=Promise.all([asset(files.wasm).then(b=>WebAssembly.compile(b)),asset(files.model)])
    .then(([module,data])=>({module,data})).catch(e=>{stock=undefined;throw e});
}

type Events={
  status:(state:"ready"|"opening"|"resume"|"error",why?:string)=>void;
  state:(packet:Float32Array|undefined)=>void;
  hit:(serial:number,index:number)=>void;
};
export function audioDesk(events:Events){
  let context:AudioContext|undefined,unit:AudioWorkletNode|undefined;
  let waiting:object[]=[];
  function clear(){
    const old=context;
    context=undefined;
    waiting=[];
    if(unit){
      unit.port.close();
      unit.disconnect();
      unit=undefined;
    }
    if(old&&old.state!=="closed")void old.close().catch(()=>{});
  }
  function lost(e:unknown,ctx?:AudioContext){
    if(ctx&&ctx!==context)return;
    clear();
    events.status("error",e instanceof Error?e.message:String(e));
  }
  async function wire(ctx:AudioContext){
    if(!ctx.audioWorklet||ctx.sampleRate!==48000)throw Error("Use a browser with 48 kHz Web Audio");
    const [desk,{module,data}]=await Promise.all([setup,prepare(),ctx.audioWorklet.addModule(worklet)]);
    if(ctx!==context)return;
    const {grip,crossing,suspension,ringFrames,frames,cardBytes,travel}=desk;
    if(data.byteLength!==cardBytes+16*4*frames)throw Error("Incomplete receiver");
    const card=new Uint8Array(data,0,cardBytes);
    const processor=new AudioWorkletNode(ctx,"moving-contact",{
      numberOfInputs:0,numberOfOutputs:8,outputChannelCount:Array(8).fill(1),
      processorOptions:{module,card,grip,crossing,suspension,ringFrames,travel}
    });
    // The worklet emits forces in newtons. Sum the eight stereo pressure
    // responses (Pa/N) at the pair. Same fixed 2 Pa full scale as the recital.
    const mix=ctx.createGain(),kernels=new Float32Array(data,cardBytes);
    mix.gain.value=.5;
    for(let i=0;i<8;i++){
      const path=ctx.createConvolver(),ir=ctx.createBuffer(2,frames,48000);
      path.normalize=false;
      for(let c=0;c<2;c++){
        const offset=(2*i+c)*frames;
        ir.copyToChannel(kernels.subarray(offset,offset+frames),c);
      }
      path.buffer=ir;
      processor.connect(path,i);
      path.connect(mix);
    }
    mix.connect(ctx.destination);
    const timer=setTimeout(()=>lost(Error("The bow did not start"),ctx),12000);
    processor.onprocessorerror=()=>{
      clearTimeout(timer);
      lost(Error("The audio processor stopped"),ctx);
    };
    processor.port.onmessage=({data:m})=>{
      if(context!==ctx)return;
      if(m==="ready"){
        clearTimeout(timer);
        unit=processor;
        for(const event of waiting)processor.port.postMessage(event);
        waiting=[];
        events.status(ctx.state==="running"?"ready":"resume");
      }else if(m==="fault")lost(Error("The mechanical solve stopped"),ctx);
      else if(m==="sleep")events.state(undefined);
      else if(m.type==="phraseStep")events.hit(m.serial,m.index);
      else if(m instanceof Float32Array){
        // One reusable packet. A slow or absent display never holds up sound.
        try{events.state(m)}finally{processor.port.postMessage(m,[m.buffer])}
      }
    };
  }
  function enable(){
    try{
      if(context?.state==="closed")clear();
      if(!context){
        const ctx=context=new AudioContext({sampleRate:48000,latencyHint:"interactive"});
        events.status("opening");
        ctx.onstatechange=()=>{
          if(ctx!==context)return;
          if(ctx.state==="closed")lost(Error("Audio closed"),ctx);
          else if(unit)events.status(ctx.state==="running"?"ready":"resume");
        };
        void wire(ctx).catch(e=>lost(e,ctx));
      }
      const ctx=context;
      if(ctx.state!=="running")void ctx.resume().catch(e=>lost(e,ctx));
      return true;
    }catch(e){lost(e);return false}
  }
  function send(command:object){
    if(unit)unit.port.postMessage(command);
    else if(context){
      // Retain the initial key-down *and* key-up when loading. The
      // processor times the release from contact, even for a quick tap.
      if(waiting.length>=256)lost(Error("Too many gestures before start"));
      else waiting.push(command);
    }
  }
  function stop(){
    waiting=[];
    if(unit)unit.port.postMessage({type:"stop"});
  }
  return {enable,send,stop,close:clear,awake:()=>context?.state==="running"};
}
