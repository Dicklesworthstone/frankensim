import source from "./celloLive.worklet.js?raw";
import type { Assembly } from "./celloLiveStage";
import type { Bow, Request } from "./celloLiveKeys";
import { fetchFile, insist } from "./insist";

declare const __CELLO_LIVE__: {wood:Assembly; gold:Assembly; wasm:string};
export const instruments=__CELLO_LIVE__;

// BWV 1010, bars 1–2. Milliseconds, string from the bass, written pitch.
// The same player chooses its shifts, contacts and changes of pressure.
export const opening=[
  [80,0,39],[1220,3,63],[1820,3,58],[2205,2,55],
  [2595,3,58],[2865,2,51],[3205,2,55],[3540,1,46],
  [4155,0,39],[4665,3,63],[5075,3,58],[5365,2,55],
  [5705,3,58],[5980,2,51],[6330,2,55],[6595,1,46]
] as const;
const changes=new Set([80,1220,2595,3205,4155,4665,5705,6330]);

/** A line that drops or falls silent is asked again until it is back. */
const resource=(url:string,signal:AbortSignal,came?:(bytes:number)=>void)=>
  insist(()=>fetchFile(url,signal,undefined,came),signal);

export async function connect(ctx:AudioContext,body:Assembly,signal:AbortSignal,
    receive:(event:Float32Array|"sleep"|{step:number}|{bones:Float64Array})=>void,fail:()=>void,
    came:(share:number)=>void) {
  if(ctx.sampleRate!==48000 || !ctx.audioWorklet)throw Error("Use HTTPS and a browser with 48 kHz AudioWorklet support");
  const url=URL.createObjectURL(new Blob([source],{type:"text/javascript"}));
  const [module,card,grip,sound]=await Promise.all([
    resource(instruments.wasm,signal).then(bytes=>WebAssembly.compile(bytes)),
    resource(body.card,signal),resource(body.grip,signal),
    // The hall is by far the largest file.
    resource(body.room,signal,bytes=>came(bytes/(64*body.samples))),
    ctx.audioWorklet.addModule(url).finally(()=>URL.revokeObjectURL(url)),
  ]);
  signal.throwIfAborted();
  const paths=new Float32Array(sound);
  if(paths.length!==16*body.samples)throw Error("Incomplete receiver");
  const unit=new AudioWorkletNode(ctx,"castelbarco",{
    numberOfInputs:0,numberOfOutputs:8,outputChannelCount:Array(8).fill(1),
    processorOptions:{module,card,grip,effusivity:body.effusivity,guides:body.guides},
  });
  const mix=ctx.createGain();
  mix.gain.value=1/body.scalePa;
  // Linear response to one newton at each bridge port. Disable the
  // browser's default energy normalization before assigning the kernel.
  for(let i=0;i<8;i++){
    const kernel=ctx.createBuffer(2,body.samples,body.rate);
    for(let ear=0;ear<2;ear++){
      const start=(ear*8+i)*body.samples;
      kernel.copyToChannel(paths.subarray(start,start+body.samples),ear);
    }
    const receiver=ctx.createConvolver();
    receiver.normalize=false;
    receiver.buffer=kernel;
    unit.connect(receiver,i);
    receiver.connect(mix);
  }
  const analyser=ctx.createAnalyser();
  analyser.fftSize=2048;
  analyser.smoothingTimeConstant=.58;
  mix.connect(analyser);
  mix.connect(ctx.destination);
  const p=Float32Array.from(body.idle);
  await new Promise<void>((resolve,reject)=>{
    const error=()=>reject(Error("The audio thread could not start the instrument"));
    unit.onprocessorerror=error;
    signal.addEventListener("abort",()=>{unit.port.postMessage({type:"close"});error();},{once:true});
    unit.port.onmessage=({data})=>{
      if(signal.aborted)return;
      if(data==="ready"){ unit.onprocessorerror=fail;resolve(); }
      else if(data==="fault")fail();
      else if(data instanceof Float32Array){
        p.set(data);
        unit.port.postMessage(data,[data.buffer]);
        receive(p);
      }else receive(data);
    };
  });
  const when=(stamp:number)=>Math.round(ctx.currentTime*ctx.sampleRate+48*Math.max(0,6+stamp-performance.now()));
  return {
    analyser,
    gesture(request:Request,stamp:number){
      unit.port.postMessage({type:"gesture",frame:when(stamp),request});
    },
    stop(){ unit.port.postMessage({type:"stop"}); },
    adjust(bow:Bow){ unit.port.postMessage({type:"adjust",bow}); },
    play(bow:Bow){
      const events=opening.map(([time,wire,note],step)=>({
        frame:48*time,step,request:{
          voices:[{wire,id:step+1,stop:note-body.tuning[wire]!,speed:bow.speed,
            load:bow.force,station:bow.station,vibrato:bow.vibrato,articulation:bow.articulation,rate:bow.rate}],
          solo:true,detached:changes.has(time),finger:bow.finger,release:[0,0,0,0],
        },
      }));
      events.push({frame:48*7195,step:-1,request:{
        voices:[],solo:true,detached:true,finger:bow.finger,release:[0,0,0,0],
      }});
      unit.port.postMessage({type:"phrase",frame:when(performance.now()),events});
    },
  };
}
