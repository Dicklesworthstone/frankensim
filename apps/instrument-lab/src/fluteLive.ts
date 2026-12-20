import './flute.css';
import './fluteLive.css';
import type { Exposure, FluteGeometry } from './fluteTrace';
import { stage } from './fluteStage';
import { gallery } from './fluteRoom';
import worklet from './fluteAudio.worklet.js?worker&url';

declare const __FLUTE_INSTRUMENT__:{
  packetSize:number;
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
type Finger={index:number; pitch?:number; breath?:number; x?:number; y?:number};
const held=new Map<string,Finger>();
let high=false,shift=false,key=0,shown=0,selected=-1;
let lastLift='';
let active:Finger|undefined;
const base=()=>active?.pitch!==undefined?(active.pitch>74?74:62):high!==shift?74:62;
function note(index:number){
  return noteNames[index]!+Math.floor((base()+index)/12-1);
}

let worker:Worker|undefined, context:AudioContext|undefined, wet:GainNode|undefined;
let ready=false,failed=false;
let input:Worker|MessagePort;
let pending:Int32Array|undefined;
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
const player=el<HTMLDetailsElement>('player');
const loads=['left','right'].flatMap(hand=>{
  const names=['Index','Middle','Ring','Little'];
  if(hand==='left')names.unshift('Thumb');
  return names.map(name=>{
    const cell=document.createElement('span'),force=document.createElement('b');
    force.textContent='—';
    cell.append(name,force);
    el(hand+'-loads').append(cell);
    return force;
  });
});
function showPlayer(){
  if(!player.open||!latest)return;
  // The exposure starts after the 768 audio samples in a packet.
  const v=latest;
  loads.forEach((cell,i)=>{
    const force=v[183+i]!;
    cell.textContent=force.toFixed(2);
    cell.style.setProperty('--load',Math.min(100,100*force)+'%');
  });
  const mm=(m:number)=>(1000*m).toFixed(2);
  el('lip-size').textContent=mm(v[2]!)+' × '+mm(v[3]!)+' mm';
  el('lip-reach').textContent=mm(v[1]!)+' mm';
}
player.ontoggle=showPlayer;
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
  showPlayer();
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

let articulation='auto';
const touches=Array.from(document.querySelectorAll<HTMLButtonElement>('#articulation button'));
for(const touch of touches)touch.onclick=()=>{
  articulation=touch.value;
  for(const button of touches)set(button,button===touch);
  el('technique').textContent=articulation==='legato'?'Quick taps share one breath.':
    articulation==='tongued'?'Each change gets a fresh attack.':'Overlap notes to slur.';
  if(!key)send(); // End a pending legato hold when leaving that mode.
};
function send(overlap=false,style=articulation,restrike=false){
  const level=active?.breath??breath.valueAsNumber;
  if(ready&&!failed){
    if(pending)Atomics.add(pending,1,1);
    input.postMessage({key,breath:level/100,vibrato:vibrato.valueAsNumber/100,overlap,articulation:style,restrike});
  }
  el('breath-value').textContent=level+'%';
}
function display(action:'change'|'press'|'stop'='change'){
  const previous=active;
  active=undefined;
  for(const finger of held.values())active=finger;
  const next=active?(active.pitch??base()+active.index):0;
  const index=next?next-base():-1;
  if(next!==key||active!==previous||action==='stop'){
    const overlap=!!key&&!!next;
    const restrike=action==='press'&&next===key;
    key=next;
    send(overlap,action==='stop'?'auto':articulation,restrike);
    el('note').textContent=index===-1?'—':note(index);
    document.body.classList.toggle('sounding',!!next);
  }
  if(shown!==base()){
    shown=base();
    keys.forEach((button,i)=>{
      button.querySelector('span')!.textContent=note(i);
      button.setAttribute('aria-label',note(i)+' · '+codes[i]);
      set(button,index===i);
    });
    set(el('low'),shown===62);
    set(el('upper'),shown===74);
  }else if(selected!==index){
    if(selected>=0)set(keys[selected]!,false);
    if(index>=0)set(keys[index]!,true);
  }
  selected=index;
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
  // The fallback absorbs worker scheduling gaps during camera and
  // gallery changes. Direct playback never enters this queue.
  const blocks=12;
  const ring=window.crossOriginIsolated&&typeof SharedArrayBuffer==='function'
    ?new SharedArrayBuffer(4*(2+card.packetSize*blocks)):undefined;
  const channel=ring?undefined:new MessageChannel();
  const url=new URL(location.href),mode=url.searchParams.get('audio');
  const engine=worker=new Worker(new URL('./fluteWorker.mjs',import.meta.url),{type:'module'});
  const direct=await new Promise<boolean>((resolve,reject)=>{
    engine.onerror=()=>reject(Error('Cannot run the flute engine. Reload to retry.'));
    engine.onmessage=({data})=>resolve(data==='direct');
    const config={module,card,blocks,ring,mode};
    if(channel)engine.postMessage({...config,port:channel.port2},[channel.port2]);
    else engine.postMessage(config);
  });
  status.dataset.transport=direct?'direct':ring?'shared':'port';
  const output=new AudioWorkletNode(ctx,'flute-output',{
    processorOptions:direct?{module,card,blocks:1}:{blocks,ring},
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
  if(direct){
    channel?.port1.close();
    engine.terminate();
    input=output.port;
  }else{
    engine.onerror=()=>problem('Cannot run the flute engine. Reload to retry.');
    if(channel)output.port.postMessage(channel.port1,[channel.port1]);
    if(ring)pending=new Int32Array(ring,0,2);
    input=engine;
  }
  const switcher=el<HTMLAnchorElement>('audio-mode');
  url.searchParams.set('audio',direct?'buffered':'direct');
  switcher.href=url.href;
  switcher.textContent=direct?'Use a safety buffer':'Try direct sound';
  ready=true;
  status.textContent=direct?'Live · Direct':'Live · Buffered';
  status.dataset.ready='true';
  // Only a finger still down can start a note after Wasm loads.
  send();
}
function wake(){
  if(!failed&&context?.state!=='running')void context?.resume().catch(()=>problem('Enable audio and reload to play.'));
}
function press(id:string,index:number,finger:Finger={index}){
  if(failed)return;
  wake();
  // Send one command on a repeated pitch. A separate release would
  // let the buffered worker play ahead before seeing the second tap.
  const slide=held.get(id)===finger;
  lastLift='';
  held.delete(id);
  held.set(id,finger);
  display(slide?'change':'press');
}
function release(id:string){
  if(!held.delete(id))return;
  if(!held.size)lastLift=id;
  display();
}
function releaseAll(){
  lastLift='';
  held.clear();
  shift=false;
  display('stop');
}
room.onclick=()=>{
  const on=room.getAttribute('aria-pressed')!=='true';
  set(room,on);
  if(wet&&context)wet.gain.setTargetAtTime(Number(on),context.currentTime,.015);
};
for(const slider of [breath,vibrato]){
  slider.oninput=()=>{
    if(slider===breath&&active)active.breath=undefined;
    el(slider.id+'-value').textContent=slider.value+'%';
    send();
  };
}
el('low').onclick=()=>{high=false;display();};
el('upper').onclick=()=>{high=true;display();};
// MIDI notes are absolute. Return to the selected computer register
// when the last MIDI key is released. Never prompt on page load.
const midi=el<HTMLButtonElement>('midi'),midiStatus=el('midi-status');
midi.hidden=!navigator.requestMIDIAccess;
let access:MIDIAccess|undefined;
const midiPort=(id:string)=>'m/'+encodeURIComponent(id)+'/';
function liftChannel(prefix:string){
  const wasHeld=held.size>0;
  for(const id of held.keys())if(id.startsWith(prefix))held.delete(id);
  // A different channel's all-notes-off cannot cut a pending slur.
  if(!held.size&&(wasHeld||lastLift.startsWith(prefix))){
    lastLift='';
    display('stop');
  }else display();
}
function message(e:MIDIMessageEvent){
  const input=e.target as MIDIInput;
  if(!e.data||document.hidden||!access||access.inputs.get(input.id)!==input)return;
  const [command=0,pitch=0,value=0]=e.data,type=command&240;
  const channel=midiPort(input.id)+(command&15)+'/';
  const id=channel+pitch;
  const level=86+Math.round(24*value/127);
  if(type===144&&value){
    if(pitch>=62&&pitch<=86)press(id,0,{index:0,pitch,breath:level});
  }else if(type===128||type===144)release(id);
  else if(type===176){
    if(pitch===120||pitch===123)liftChannel(channel);
    if(pitch===2||pitch===11){
      for(const [name,finger] of held){
        if(!name.startsWith(channel))continue;
        finger.breath=level;
        if(active===finger)send();
      }
    }
  }
}
function inputs(){
  if(!access)return;
  access.inputs.forEach(input=>{input.onmidimessage=message;});
  midiStatus.textContent=access.inputs.size?'D4 – D6 · Velocity or breath (CC2 / CC11)':'Waiting for a MIDI keyboard…';
}
midi.onclick=async()=>{
  if(access){
    access.onstatechange=null;
    access.inputs.forEach(input=>{input.onmidimessage=null;});
    access=undefined;
    liftChannel('m/');
    set(midi,false);
    midiStatus.textContent='';
    return;
  }
  midi.disabled=true;
  wake();
  try{
    access=await navigator.requestMIDIAccess();
    access.onstatechange=({port})=>{
      if(port?.type==='input'&&port.state==='disconnected')liftChannel(midiPort(port.id));
      inputs();
    };
    set(midi,true);
    inputs();
  }catch{
    midiStatus.textContent='MIDI unavailable. You can still play the on-screen keys.';
  }finally{midi.disabled=false;}
};
const indexAt=(target:Element|null)=>keys.indexOf(target?.closest('button') as HTMLButtonElement);
function pressPointer(e:PointerEvent){
  const i=indexAt(e.target as Element);
  if(i<0||e.button!==0||failed)return;
  e.preventDefault();
  keyboard.setPointerCapture(e.pointerId);
  press('p'+e.pointerId,i,{index:i,x:e.clientX,y:e.clientY});
}
keyboard.onpointerdown=pressPointer;
keyboard.onpointermove=e=>{
  // With a second button down, both primary transitions arrive as moves.
  if(e.pointerType!=='touch'){
    if(!(e.buttons&1)){
      // The browser only ends capture automatically on the last button.
      // Let a new primary press hit the key underneath the pointer.
      if(keyboard.hasPointerCapture(e.pointerId))keyboard.releasePointerCapture(e.pointerId);
      return release('p'+e.pointerId);
    }
    if(e.button===0&&e.buttons>1)return pressPointer(e);
  }
  if(!keyboard.hasPointerCapture(e.pointerId))return;
  const id='p'+e.pointerId,finger=held.get(id);
  if(!finger)return;
  // Vertical motion changes the jet, even beyond a key's edge. Ignore
  // small sideways tremors and gaps between keys during a glissando.
  const dy=finger.y!-e.clientY;
  const delta=Math.sign(dy)*Math.round(Math.max(0,Math.abs(dy)-4)/5);
  const level=delta?Math.min(110,Math.max(86,breath.valueAsNumber+delta)):undefined;
  const changed=finger.breath!==level;
  finger.breath=level;
  if(Math.abs(e.clientX-finger.x!)>4){
    const i=indexAt(document.elementFromPoint(e.clientX,e.clientY));
    if(i>=0&&i!==finger.index){
      finger.index=i;
      finger.x=e.clientX;
      press(id,i,finger);
      return;
    }
  }
  if(changed&&active===finger)send();
};
keyboard.onpointerup=keyboard.onpointercancel=keyboard.onlostpointercapture=e=>release('p'+e.pointerId);
keyboard.oncontextmenu=e=>e.preventDefault();
// The two Enter keys activate the same button but have independent keyups.
const activationCodes=['Space','Enter','NumpadEnter'];
// Blurring the window silences every note, but a physical key can
// still be repeating when focus comes back on a different button.
const playingKeys=new Set<string>();
function targetKey(e:KeyboardEvent){
  if(activationCodes.includes(e.code))return indexAt(e.target as Element);
  return e.code.startsWith('Key')?codes.indexOf(e.code.slice(3)):-1;
}
window.addEventListener('keydown',e=>{
  if(e.repeat&&playingKeys.has(e.code)){e.preventDefault();return;}
  if(!e.repeat)playingKeys.delete(e.code); // Key-up may have gone to another window.
  if(e.ctrlKey||e.altKey||e.metaKey)return;
  if(e.key==='Shift'){shift=true;display();return;}
  const i=targetKey(e);
  if(i<0)return;
  e.preventDefault();
  if(!e.repeat){
    playingKeys.add(e.code);
    press(e.code,i);
  }
});
window.addEventListener('keyup',e=>{
  if(e.key==='Shift'){shift=e.shiftKey;display();}
  if(playingKeys.delete(e.code))e.preventDefault();
  release(e.code);
});
window.addEventListener('blur',releaseAll);
window.addEventListener('pagehide',releaseAll);
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseAll();});
keys.forEach((k,i)=>{
  k.querySelector('kbd')!.textContent=codes[i]!;
  // Assistive technology can activate a button without a keydown.
  k.onclick=e=>{
    // Ignore a duplicate activation only on the button already held.
    if(e.detail!==0||activationCodes.some(code=>held.get(code)?.index===i))return;
    const id='tap'+i,finger={index:i};
    press(id,i,finger);
    setTimeout(()=>{if(held.get(id)===finger)release(id);},280);
  };
});
display();
connect().catch(e=>problem(e.message));
stage(bench,geo,frame).then(scene=>{draw=scene;repaint(true);}).catch(()=>{
  el('scene-error').textContent='3D unavailable here. The keyboard still works.';
});
