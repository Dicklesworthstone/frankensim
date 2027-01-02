import {Driver,packet,type Act,type Wind} from "./liveDriver";
import type {Kind} from "./take";

type Request={type:"init";channel:MessagePort;wasm:ArrayBuffer;body:Kind;chart:Map<number,number>;paths?:ArrayBuffer}
  |{type:"play";act:Act}|{type:"field";enabled:boolean}|{type:"buffer"};
let output:MessagePort,voice:Driver,credits=0,field=false,failed=false;
let buffer:()=>void;

function problem(reason:unknown){
  failed=true;
  self.postMessage({error:reason instanceof Error?reason.message:"Could not start the air column."});
}

// Only the receiver can grant credit. No timers, extrapolation of the
// pressure signal or render-thread round trip in this loop.
function fill(){
  if(failed||!voice)return;
  try{
    while(credits&&voice.active){
      const data=new Float32Array(packet);
      credits--;
      const start=performance.now();
      voice.render(data,field);
      const cost=performance.now()-start;
      output.postMessage({data,field,cost,note:voice.note,final:!voice.active},[data.buffer]);
    }
  }catch(e){problem(e);}
}
async function setup(r:Extract<Request,{type:"init"}>){
  output=r.channel;
  output.onmessage=({data})=>{credits+=data;fill();};
  const wasm=await WebAssembly.instantiate(r.wasm,{});
  const wind=wasm.instance.exports as unknown as Wind;
  // Compile hot loops before the first real note. Throw away this voice
  // and every state it owns, including the receiver delay lines.
  const practice=new Driver(wind,r.body,r.chart,r.paths),scratch=new Float32Array(packet);
  practice.input({time:0,strike:true,next:{
    note:67,velocity:.6,pressure:0,bend:0,timbre:0,expression:1,modulation:0,soft:0,
    air:1,jaw:0,vibrato:0,
  }});
  for(let i=0;i<36;i++)practice.render(scratch,true);
  const start=performance.now();
  for(let i=0;i<72;i++)practice.render(scratch,true);
  // On a fast device the same solver can run in the audio callback.
  // Leave one third of the deadline for the mixer and other work.
  const ms=(performance.now()-start)/72;
  // Some browsers can clone a module here but not into the worklet.
  // Finish preparing a fresh worker before accepting the first key.
  buffer=()=>{
    voice=new Driver(wind,r.body,r.chart,r.paths);
    self.postMessage({ready:true,ms});
  };
  if(ms<128/72){
    try{self.postMessage({ready:true,module:wasm.module,ms});return;}catch{/* No module cloning. */}
  }
  buffer();
}

self.onmessage=(event:MessageEvent<Request>)=>{
  const r=event.data;
  if(r.type==="init")void setup(r).catch(problem);
  else if(r.type==="field")field=r.enabled;
  else if(r.type==="buffer"){
    try{buffer();}catch(e){problem(e);}
  }
  else if(!failed&&voice){
    try{voice.input(r.act);fill();}catch(e){problem(e);}
  }
};
