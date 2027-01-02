import processor from "./doubleBassLive.worklet.js?url&no-inline";
import {bytes} from "./doubleBassRecital";

export type Finish="wood"|"gold";
type Gear={setup:string;card:string;left:string;right:string};
type Settings={
  rate:number;gold:boolean;scalePa:number;frames:number;loss:number;modes:number;
  setup:[string,...number[]][];call:[number,string,...number[]][];
};
declare const __DB_LIVE__:{wasm:string;wood:Gear;gold:Gear};
const sources=__DB_LIVE__;

let binary:Promise<WebAssembly.Module>|undefined;
const stock=new Map<Finish,ReturnType<typeof load>>();
async function load(key:Finish){
  const kit=sources[key];
  binary??=bytes(sources.wasm).then(b=>WebAssembly.compile(b)).catch(e=>{binary=undefined;throw e;});
  const [module,data,raw,left,right]=await Promise.all([
    binary,bytes(kit.card),bytes(kit.setup),bytes(kit.left),bytes(kit.right)
  ]);
  const s:Settings=JSON.parse(new TextDecoder().decode(raw));
  if(s.rate!==48000||s.gold!==(key==="gold")||s.scalePa!==2||!(s.loss<3e-6)||
     !(s.frames>0&&s.frames<=48000*12)||data.byteLength!==8*(90+10*s.modes)||
     left.byteLength!==s.frames*32||right.byteLength!==left.byteLength)throw Error("Incomplete assembly");
  return {module,card:new Uint8Array(data),s,pressure:[new Float32Array(left),new Float32Array(right)]};
}

export function prepare(key:Finish){
  if(!stock.has(key))stock.set(key,load(key).catch(e=>{stock.delete(key);throw e;}));
  return stock.get(key)!;
}

export type State="idle"|"loading"|"ready"|"resume"|"failed";
type Listener={
  state:(s:State,message?:string)=>void;
  sample:(packet?:Float32Array)=>void;
  ended:()=>void;
  saved:(sound:Blob,controls:Blob,seconds:number)=>void;
};

function stereo(samples:Float32Array<ArrayBuffer>,count:number){
  const h=new DataView(new ArrayBuffer(56));
  const word=(i:number,x:number)=>h.setUint32(i,x,true);
  const text=(i:number,s:string)=>[...s].forEach((c,k)=>h.setUint8(i+k,c.charCodeAt(0)));
  text(0,"RIFF");word(4,48+count*4);text(8,"WAVEfmt ");word(16,16);
  h.setUint16(20,3,true);h.setUint16(22,2,true);
  word(24,48000);word(28,384000);h.setUint16(32,8,true);h.setUint16(34,32,true);
  text(36,"fact");word(40,4);word(44,count/2);text(48,"data");word(52,count*4);
  return new Blob([h,samples.subarray(0,count)],{type:"audio/wav"});
}

export function desk(events:Listener){
  let ctx:AudioContext|undefined, unit:AudioWorkletNode|undefined,recorder:AudioWorkletNode|undefined;
  let timer=0,started=false,last=0;
  function close(){
    const context=ctx;
    clearTimeout(timer);
    ctx=undefined;
    started=false;
    last=0;
    recorder?.port.close();
    recorder=undefined;
    if(unit){
      unit.port.postMessage({type:"close"});
      unit.port.close();
      unit.disconnect();
      unit=undefined;
    }
    if(context&&context.state!=="closed")void context.close().catch(()=>{});
    events.sample();
  }
  function fail(context:AudioContext|undefined,error:unknown){
    if(context!==ctx)return;
    close();
    events.state("failed",error instanceof Error?error.message:String(error));
  }
  function state(context:AudioContext){
    if(context!==ctx)return;
    if(context.state==="closed")fail(context,Error("Audio closed"));
    else if(started)events.state(context.state==="running"?"ready":"resume");
  }
  async function mount(context:AudioContext,key:Finish,damp:boolean,log:boolean){
    if(!context.audioWorklet||context.sampleRate!==48000)
      throw Error("This instrument needs Web Audio at 48 kHz");
    const [{module,card,s,pressure}]=await Promise.all([prepare(key),context.audioWorklet.addModule(processor)]);
    if(context!==ctx)return;
    const node=unit=new AudioWorkletNode(context,"tensioned-spans",{
      numberOfInputs:0,numberOfOutputs:8,outputChannelCount:Array(8).fill(1),
      processorOptions:{module,card,setup:s.setup,call:s.call,damp,log}
    });
    let ready=false,armed=!log,running=false;
    const history:object[]=[];
    function startClock(){
      if(!ready||!armed||!running||context!==ctx)return;
      started=true;
      clearTimeout(timer);
      state(context);
    }
    node.onprocessorerror=()=>fail(context,Error("Audio processor stopped"));
    node.port.onmessage=({data})=>{
      if(ctx!==context)return;
      if(data instanceof Float32Array){
        // The stage can retain the copy across any number of repaints.
        const frame=data.slice();
        node.port.postMessage(data,[data.buffer]);
        events.sample(frame);
      }else if(data==="ready"){
        ready=true;
        startClock();
      }else if(data.event){
        history.push(data);
      }else if(data==="sleep")events.sample();
      else if(data==="ended")events.ended();
      else fail(context,Error(data==="overload"?"Too many gestures":"The mechanical solve stopped"));
    };
    // The eight independent forces act on both ears. Each path already
    // includes the mounted instrument, propagation and room. Leave the
    // Pa/N values alone and use the same fixed 2 Pa scale as the recital.
    const sum=context.createGain();
    sum.gain.value=1/s.scalePa;
    for(let i=0;i<8;i++){
      const ir=context.createBuffer(2,s.frames,s.rate),ear=context.createConvolver();
      pressure.forEach((bank,j)=>ir.copyToChannel(bank.subarray(i*s.frames,(i+1)*s.frames),j));
      ear.normalize=false;
      ear.buffer=ir;
      node.connect(ear,i);
      ear.connect(sum);
    }
    if(log){
      const tap=recorder=new AudioWorkletNode(context,"front-pair",{outputChannelCount:[2]});
      tap.onprocessorerror=()=>fail(context,Error("Recorder stopped"));
      tap.port.onmessage=({data})=>{
        if(context!==ctx)return;
        if(data==="armed"){armed=true;startClock();return;}
        const {samples,start,count}=data;
        node.port.postMessage({type:"end-log"});
        const log={assembly:sources[key],wasm:sources.wasm,damp,start,frames:count/2,rate:s.rate,history};
        events.saved(stereo(samples,count),new Blob([JSON.stringify(log)],{type:"application/json"}),count/96000);
        history.length=0;
        recorder=undefined;
      };
      sum.connect(tap);tap.connect(context.destination);
      const storage=new Float32Array(2*48000*60);
      tap.port.postMessage(storage,[storage.buffer]);
    }else sum.connect(context.destination);
    // Build the IR partitions under a suspended clock. Some hosts start
    // rendering as soon as the context is constructed, even if no node
    // reaches the output yet. Preparation must not steal an audio block.
    await context.resume();
    running=true;
    startClock();
  }
  function start(key:Finish,damp:boolean,fresh=false,log=false){
    try{
      if(fresh||ctx?.state==="closed")close();
      if(!ctx){
        const context=ctx=new AudioContext({sampleRate:48000,latencyHint:key==="gold"?"balanced":"interactive"});
        events.state("loading");
        context.onstatechange=()=>state(context);
        timer=window.setTimeout(()=>fail(context,Error("Audio took too long to start")),30000);
        void context.suspend().then(()=>{
          if(context===ctx)return mount(context,key,damp,log);
        }).catch(e=>fail(context,e));
        return;
      }
      const context=ctx;
      if(!started)return;
      if(context.state!=="running")void context.resume().catch(e=>fail(context,e));
      else if(started)state(context);
    }catch(e){fail(ctx,e);}
  }
  function send(command:object,stamp=performance.now()){
    if(!started||!ctx||!unit)return;
    // Convert an input event to a frame once. Split inside the worklet
    // at that frame. A late event uses the very next available sample.
    const age=performance.now()-stamp;
    const at=Math.max(last,Math.round(48000*ctx.currentTime+48*(6-Math.max(0,Math.min(6,age)))));
    last=at;
    unit.port.postMessage({...command,at});
  }
  return {start,close,send,finish:()=>recorder?.port.postMessage("save")};
}
