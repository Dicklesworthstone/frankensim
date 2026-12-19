import './flute.css';
import './fluteLive.css';
import type { Exposure, FluteGeometry } from './fluteTrace';
import { stage } from './fluteStage';
import { gallery } from './fluteRoom';
import worklet from './fluteAudio.worklet.js?url';

declare const __FLUTE_INSTRUMENT__:{
  device:number[];
  geometry:FluteGeometry;
  positions:{pads:number[];attack:number[];sustain:number[]}[];
};
declare const __FLUTE_WASM__:string;

const card=__FLUTE_INSTRUMENT__, geo=card.geometry;
const el=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const status=el('state'), keyboard=el('keyboard'), bench=el('stage');
const breath=el<HTMLInputElement>('breath'),vibrato=el<HTMLInputElement>('vibrato');
const room=el<HTMLButtonElement>('room');
const set=(button:HTMLElement,on:boolean)=>button.setAttribute('aria-pressed',String(on));
const noteNames=['D','D♯','E','F','F♯','G','G♯','A','A♯','B','C','C♯','D'];
const codes='AWSDRFTGYHJIK';
const keys=Array.from(keyboard.querySelectorAll('button'));
const held=new Map<string,number>();
let high=false,shift=false,key=0,firstTap=0;
const base=()=>high!==shift?74:62;
function note(index:number){
  return noteNames[index]!+Math.floor((base()+index)/12-1);
}

let worker:Worker|undefined, context:AudioContext|undefined, wet:GainNode|undefined;
let ready=false,failed=false;
function problem(message:string){
  failed=true;
  worker?.terminate();
  if(context?.state!=='closed')void context?.close();
  status.textContent=message;
  status.classList.add('error');
  keyboard.setAttribute('aria-disabled','true');
  keys.forEach(k=>k.disabled=true);
}

const neutral=card.positions[7]!;
let frame:Exposure={
  index:0,pressure:0,reach:neutral.attack[1]!,height:neutral.attack[2]!,
  span:neutral.attack[3]!,offset:neutral.attack[4]!,speed:0,keys:neutral.pads,
  wave:Array(129).fill(0),rms:Array(129).fill(0),flow:Array(18).fill(0),
  eta:[0],intake:0,velocity:null,q:[],drive:[],jet:Array(13).fill(0),jetPeak:0,
};
let draw:Awaited<ReturnType<typeof stage>>|undefined, view=0,vent=6,painting=false;
let latest:Float32Array|null=null;
function repaint(reset=false){
  draw?.(frame,view,vent,reset,1,undefined,undefined,geo.metal.card,0,true,true,frame.pressure>0);
}
function exposure(){
  painting=false;
  const v=latest;
  if(!v)return;
  const jet=Array.from(v.subarray(150,163));
  frame={...frame,index:v[181]!,pressure:v[0]!,reach:v[1]!,height:v[2]!,span:v[3]!,
    offset:v[4]!,speed:Math.sqrt(2*v[0]!/geo.gas[0]!),keys:Array.from(v.subarray(5,21)),
    wave:Array.from(v.subarray(21,150)),jet,jetPeak:Math.max(...jet.map(Math.abs)),
    flow:Array.from(v.subarray(163,181))};
  el('pressure').textContent=Math.round(frame.pressure)+' Pa';
  repaint();
}

const views=Array.from(document.querySelectorAll<HTMLButtonElement>('#lenses button'));
views.forEach((button,i)=>button.onclick=()=>{
  view=i;
  views.forEach((b,j)=>set(b,i===j));
  repaint(true);
});
bench.addEventListener('inspect',event=>{
  const index=(event as CustomEvent<number>).detail;
  if(index>=0&&index<16){vent=index;repaint();}
});
el('home').onclick=()=>repaint(true);

function send(pitch=key){
  if(ready&&!failed)worker!.postMessage({key:pitch,breath:breath.valueAsNumber/100,vibrato:vibrato.valueAsNumber/100});
}
function display(){
  const index=Array.from(held.values()).at(-1);
  const next=index===undefined?0:base()+index;
  el('note').textContent=index===undefined?'—':note(index);
  document.body.classList.toggle('sounding',!!next);
  keys.forEach((button,i)=>{
    set(button,index===i);
    button.querySelector('span')!.textContent=note(i);
    button.setAttribute('aria-label',note(i)+' · '+codes[i]);
  });
  set(el('low'),base()===62);
  set(el('upper'),base()===74);
  if(next!==key){
    key=next;
    if(!ready&&next)firstTap=next;
    send();
  }
}
async function connect(){
  if(!isSecureContext||!window.AudioWorkletNode||!window.WebAssembly)
    throw Error('Open over HTTPS in a browser with Web Audio and Wasm.');
  const ctx=context=new AudioContext({sampleRate:48000,latencyHint:'interactive'});
  if(ctx.sampleRate!==48000)throw Error('This flute needs a 48 kHz audio context.');
  const [module]=await Promise.all([
    fetch(__FLUTE_WASM__).then(async response=>{
      if(!response.ok)throw Error('Cannot load the flute engine. Reload to retry.');
      return WebAssembly.compile(await response.arrayBuffer());
    }),
    ctx.audioWorklet.addModule(worklet),
  ]);
  const blocks=12;
  const ring=window.crossOriginIsolated&&typeof SharedArrayBuffer==='function'
    ?new SharedArrayBuffer(4*(1+951*blocks)):undefined;
  status.dataset.transport=ring?'shared':'port';
  const output=new AudioWorkletNode(ctx,'flute-output',{
    processorOptions:{blocks,ring},
    numberOfInputs:0,numberOfOutputs:5,outputChannelCount:[2,1,1,1,1],
  });
  output.onprocessorerror=()=>problem('Audio engine stopped. Reload to retry.');
  output.port.onmessage=({data})=>{
    if(data.missed){
      status.dataset.underruns=String(data.missed);
      status.textContent='Audio interrupted · close busy tabs to free CPU';
      return;
    }
    latest=data;
    if(!painting){painting=true;requestAnimationFrame(exposure);}
  };
  output.connect(ctx.destination,0);
  wet=gallery(ctx,output,geo);
  wet.gain.value=room.getAttribute('aria-pressed')==='true'?1:0;
  worker=new Worker(new URL('./fluteWorker.mjs',import.meta.url),{type:'module'});
  worker.onerror=()=>problem('Cannot run the flute engine. Reload to retry.');
  worker.onmessage=()=>{
    ready=true;
    status.textContent='Live · Wasm';
    status.dataset.ready='true';
    if(firstTap&&!key)send(firstTap);
    send();
  };
  if(ring)worker.postMessage({module,card,blocks,ring});
  else{
    const {port1,port2}=new MessageChannel();
    output.port.postMessage(port1,[port1]);
    worker.postMessage({module,card,blocks,port:port2},[port2]);
  }
}
function wake(){
  if(!failed&&context?.state!=='running')void context?.resume().catch(()=>problem('Enable audio and reload to play.'));
}
function press(id:string,index:number){
  if(failed)return;
  wake();
  held.delete(id);
  held.set(id,index);
  display();
}
function release(id:string){
  if(held.delete(id))display();
}
function releaseAll(){
  firstTap=0;
  held.clear();
  shift=false;
  display();
}
room.onclick=()=>{
  const on=room.getAttribute('aria-pressed')!=='true';
  set(room,on);
  if(wet&&context)wet.gain.setTargetAtTime(Number(on),context.currentTime,.015);
};
for(const slider of [breath,vibrato]){
  slider.oninput=()=>{
    el(slider.id+'-value').textContent=slider.value+'%';
    send();
  };
}
el('low').onclick=()=>{high=false;display();};
el('upper').onclick=()=>{high=true;display();};
const indexAt=(target:Element|null)=>keys.indexOf(target?.closest('button') as HTMLButtonElement);
keyboard.onpointerdown=e=>{
  const i=indexAt(e.target as Element);
  if(i<0||e.button!==0||failed)return;
  e.preventDefault();
  keyboard.setPointerCapture(e.pointerId);
  press('p'+e.pointerId,i);
};
keyboard.onpointermove=e=>{
  if(!keyboard.hasPointerCapture(e.pointerId))return;
  const i=indexAt(document.elementFromPoint(e.clientX,e.clientY)),id='p'+e.pointerId;
  if(i<0)release(id);
  else if(held.get(id)!==i)press(id,i);
};
keyboard.onpointerup=keyboard.onpointercancel=keyboard.onlostpointercapture=e=>release('p'+e.pointerId);
keyboard.oncontextmenu=e=>e.preventDefault();
function targetKey(e:KeyboardEvent){
  if(e.code==='Space'||e.code==='Enter')return indexAt(e.target as Element);
  return e.code.startsWith('Key')?codes.indexOf(e.code.slice(3)):-1;
}
window.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey)return;
  if(e.key==='Shift'){shift=true;display();return;}
  const i=targetKey(e);
  if(i<0)return;
  e.preventDefault();
  if(!e.repeat)press(e.code,i);
});
window.addEventListener('keyup',e=>{
  if(e.key==='Shift'){shift=e.shiftKey;display();}
  release(e.code);
});
window.addEventListener('blur',releaseAll);
window.addEventListener('pagehide',releaseAll);
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseAll();});
keys.forEach((k,i)=>{
  k.querySelector('kbd')!.textContent=codes[i]!;
  // Assistive technology can activate a button without a keydown.
  k.onclick=e=>{
    if(e.detail!==0||held.has('Enter')||held.has('Space'))return;
    const id='tap'+i;
    press(id,i);
    setTimeout(()=>release(id),280);
  };
});
display();
connect().catch(e=>problem(e.message));
stage(bench,geo,frame).then(scene=>{draw=scene;repaint(true);}).catch(()=>{
  el('scene-error').textContent='3D unavailable here. The keyboard still works.';
});
