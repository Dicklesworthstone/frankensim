import "./live.css";
// Include the control styles in the console sheet so loading the optional
// stage needs just its script, with no blocking stylesheet request.
import "../recitalRenderer.css";
import processor from "./live-worklet.js?url&no-inline";
import type {Instrument} from "./take";
import type {stage} from "./stage";
import {LiveMidiInput} from "../live/midiInput";
import {MidiGestures} from "../live/midiGestures";
import {playAsMusic} from "../live/liveAudio";

declare const __LIVE_BANK__:Instrument & {playable:string[]};
declare const __LIVE_WASM__:string;
const organ=__LIVE_BANK__,ids=organ.playable;
const pipes=ids.map(k=>[+k,organ.bank[k]![0]]);
const el=(id:string)=>document.getElementById(id)!;
const status=el("status"),board=el("board"),pedals=el("pedals");
const bassKey=el("bassKey"),chordKeys=el("chordKeys");
const limit=5,compass=ids.length/4;
const stops=[true,true],stopButtons=[el("treble"),el("flute")];
let ranks=[1,2,4,5];
const notes=["C","D♭","D","E♭","E","F","F♯","G","A♭","A","B♭","B"];
const name=(i:number)=>notes[+ids[i]!%128%12]!+(Math.floor(+ids[i]!%128/12)-1);
const upper="AWSEDFTGYHUJKOL",lower="Z X CV B N M, .";
const code=(c:string)=>c===","?"Comma":c==="."?"Period":"Key"+c;
const bindings=new Map<string,number>();
const held=new Map<string,number>(),pressed=new Set<string>();
const index=organ.keys.map(k=>ids.indexOf(k));
let selected=0,played=false,paused=false,lens:"organ"|"keys"="organ";
// A picked pipe can belong to a rank outside the playable compass. Its
// camera label follows the case index, while the graph follows the last key.
let framed:number|undefined;
let probes=new Float32Array(ids.length*18);
let scene:Awaited<ReturnType<typeof stage>>|undefined;
let scheduled=false,signed=false;
function wake(){
  if(!scheduled){
    scheduled=true;
    requestAnimationFrame(t=>{
      scheduled=false;
      scene?.draw(t/1000,(i,c)=>index[i]!<0?0:probes[18*index[i]!+c-7]!,
        signed,-1,framed??organ.keys.indexOf(ids[selected]!),lens,0,"live",
        {take:"live"},undefined,pressed,ranks);
    });
  }
}
function frame(i:number){
  framed=i;
  lens="organ";el("organ").dataset.lens=lens;
  scene?.framePipe(i,lens);
}
function view(next:"keys"|"organ"){
  framed=undefined;
  lens=next;el("organ").dataset.lens=lens;
  scene?.home(lens==="keys"?6:0,lens);
}
async function gallery(){
  const {stage}=await import("./stage");
  scene=await stage(el("organ") as HTMLCanvasElement,organ,el("renderer"),frame,
    rank=>{
      if(rank===1||rank===2)range(rank===1?0:compass);
      if(rank===4||rank===5)stopButtons[rank-4]!.click();
    },wake);
  el("field").removeAttribute("disabled");
  el("whole").onclick=()=>view("organ");
  el("keys").onclick=()=>view("keys");
  el("field").onclick=()=>{
    signed=!signed;
    el("field").setAttribute("aria-pressed",String(signed));
    if(signed){
      view("organ");
      // Frame the division once. The camera stays still through scales
      // even when alternate pedal notes fall on opposite towers.
      scene!.home(selected<compass?2:8);
    }else if(lens==="organ"&&framed===undefined)view("organ");
    scene!.refresh();
  };
  el("lip").onclick=()=>frame(organ.keys.indexOf(ids[selected]!));
  el("maker").onclick=()=>{
    if(lens!=="organ")view("organ");
    framed=undefined;scene!.maker(lens);
  };
  el("camera").hidden=false;
  wake();
}
void gallery().catch(()=>{
  el("organ").style.display="none";
  el("renderer").textContent="3D unavailable";
});

function pressure(){
  const p=18*selected;
  el("probe").textContent=name(selected);
  el("rms").textContent=paused||keys[0]!.disabled?"— Pa RMS":probes[p]!.toFixed(1)+" Pa RMS";
  el("end").textContent=selected<compass?"Open top":"Stopper";
  let path="";
  for(let j=0;j<=16;j++){
    path+=(j?"L":"M")+(1+298*j/16)+" "+(53-52*probes[p+1+j]!/300).toFixed(2);
  }
  el("profile").setAttribute("d",path);
  wake();
}
const shared=el("shared");
const lows=new Float32Array(64),highs=new Float32Array(64);
// Each x stays in its slot. Each y travels with its Float32 sample.
const windX=Array.from({length:64},(_,i)=>(i*300/63).toFixed(1)+" ");
const windY=(sample:number)=>(21-sample*.25).toFixed(2);
const lowY=new Array<string>(64).fill(windY(0)),highY=lowY.slice();
let linked=false,windRevision=0;
function supply(low:number,high:number,flow:number){
  // Retain the extrema across audio blocks. A dip can be shorter than
  // the ~32 ms between messages from the audio thread.
  lows.copyWithin(0,1);highs.copyWithin(0,1);
  lows[63]=low;highs[63]=high;
  lowY.shift();lowY.push(windY(lows[63]!));
  highY.shift();highY.push(windY(highs[63]!));
  el("draw").textContent=(flow*1000).toFixed(2)+" L/s";
  drawHistory();
}
function drawHistory(){
  let top="",bottom="";
  for(let i=0;i<64;i++){
    top+=(i?"L":"M")+windX[i]!+highY[i]!;
    bottom="L"+windX[i]!+lowY[i]!+bottom;
  }
  el("swing").setAttribute("d",top+bottom+"Z");
  el("chest").textContent=linked?"Min "+(240+Math.min(...lows)).toFixed(1)+" Pa":"240 Pa";
}
function resetWind(){
  lows.fill(0);highs.fill(0);
  lowY.fill(windY(0));highY.fill(windY(0));
  if(paused||keys[0]!.disabled){
    el("swing").removeAttribute("d");
    el("draw").textContent="— L/s";
    el("chest").textContent="— Pa";
  }else drawHistory();
}
let context:AudioContext,voice:AudioWorkletNode;
function failed(error:unknown){
  console.error(error);
  if(voice)voice.port.onmessage=null;
  releaseAll();
  if(context)context.onstatechange=null;
  if(context&&context.state!=="closed")void context.close().catch(console.error);
  for(const key of keys)key.disabled=true;
  for(const button of stopButtons)button.setAttribute("disabled","");
  shared.setAttribute("disabled","");
  probes.fill(0);
  pressure();
  resetWind();
  el("notes").textContent="No audio";
  status.textContent="Audio unavailable";
  el("playHelp").textContent="Check your connection and reload the console. Playback requires a browser with WebAssembly, AudioWorklet and 48 kHz audio support.";
  el("release").textContent="Reload console";
  el("release").onclick=()=>location.reload();
}
async function prepare(){
  playAsMusic();
  context=new AudioContext({sampleRate:48000,latencyHint:"interactive"});
  if(context.sampleRate!==48000)throw Error("Requires a 48 kHz audio context");
  const [module]=await Promise.all([
    fetch(__LIVE_WASM__).then(async r=>{
      if(!r.ok)throw Error("Pipe solver download failed (HTTP "+r.status+")");
      return WebAssembly.compile(await r.arrayBuffer());
    }),
    context.audioWorklet.addModule(processor),
  ]);
  const engine=new WebAssembly.Instance(module).exports as {
    memory:WebAssembly.Memory;chamber():number;buffer(i:number):number;
  };
  const n=engine.chamber();
  if(n!==57600)throw Error("Invalid room impulse");
  const room=context.createBuffer(2,n,context.sampleRate);
  for(let i=0;i<2;i++)room.copyToChannel(
    new Float32Array(engine.memory.buffer,engine.buffer(3)+4*n*i,n),i);
  const receiver=context.createConvolver();
  receiver.normalize=false;
  receiver.buffer=room;
  voice=new AudioWorkletNode(context,"organ-bank",{numberOfInputs:0,numberOfOutputs:1,
    outputChannelCount:[1],processorOptions:{module,pipes,limit,stops}});
  voice.onprocessorerror=failed;
  voice.port.onmessage=({data})=>{
    if(paused)return;
    if(data.probes){probes=data.probes;pressure();}
    if(data.windRevision===windRevision)supply(data.low,data.high,data.flow);
  };
  shared.onclick=()=>{
    linked=!linked;
    shared.setAttribute("aria-pressed",String(linked));
    resetWind();
    // A queued report from two toggles ago has the same shared flag.
    voice.port.postMessage([-2,linked,++windRevision]);
  };
  shared.removeAttribute("disabled");
  stopButtons.forEach((button,d)=>{
    button.onclick=()=>{
      stops[d]=!stops[d];
      voice.port.postMessage([-3,stops[d],d]);
      button.setAttribute("aria-pressed",String(stops[d]));
      ranks=[1,2,4,5].filter(r=>r<4||stops[r-4]);
      scene?.refresh();
      wake();
    };
    button.removeAttribute("disabled");
  });
  voice.connect(receiver).connect(context.destination);
  context.onstatechange=()=>{
    if(context.state==="closed"){failed(Error("Audio context closed"));return;}
    // An initial gesture may be required to start the clock. Once playing,
    // don't present a frozen worklet snapshot as live during an interruption.
    const stopped=context.state!=="running";
    if(!played||paused===stopped)return;
    paused=stopped;
    if(paused)probes.fill(0);
    else el("draw").textContent="0.00 L/s";
    resetWind();
    display();
  };
  keys.forEach(k=>k.disabled=false);
  pressure();
  el("notes").textContent="Ready";
  suggestChord();
}

function display(){
  el("notes").textContent=Array.from(pressed,k=>name(ids.indexOf(k))).join(" · ")||
    (paused?"Play to resume":"Ready");
  status.textContent=paused?"Audio paused":pressed.size?pressed.size+" of "+limit+" held":"Ready to play";
  pressure();
}
function suggestChord(){
  status.textContent="Try "+bassKey.textContent+" + "+chordKeys.textContent;
}
function range(base:number){
  const manual=base===0?upper:lower,pedal=base===0?lower:upper;
  bindings.clear();
  keys.forEach((key,i)=>{
    const c=(i<compass?manual:pedal)[i%compass]!;
    if(c!==" "){
      bindings.set(code(c),i);
      key.setAttribute("aria-keyshortcuts",c);
    }else key.removeAttribute("aria-keyshortcuts");
    key.setAttribute("aria-label",name(i)+(c===" "?"":" · "+c));
    key.lastChild!.textContent=c;
  });
  // Keep the bass on pedal C3 and the triad on manual C4, E4 and G4.
  el("manualRoot").textContent=manual.charAt(0);
  el("pedalRoot").textContent=pedal.charAt(0);
  bassKey.textContent=pedal.charAt(0);
  chordKeys.textContent=[0,4,7].map(i=>manual.charAt(i)).join(" ");
  // Remapping must preserve the last pipe's decay and any startup error.
  if(!played){
    selected=base;
    pressure();
    if(!keys[0]?.disabled)suggestChord();
  }
  el("manual").setAttribute("aria-pressed",String(!base));
  el("pedal").setAttribute("aria-pressed",String(!!base));
}
function release(source:string){
  const i=held.get(source);
  if(i===undefined)return;
  held.delete(source);
  if(!Array.from(held.values()).includes(i)){
    pressed.delete(ids[i]!);
    voice.port.postMessage([i,false]);
    keys[i]!.setAttribute("aria-pressed","false");
    if(i===selected&&held.size){
      selected=Array.from(held.values()).at(-1)!;
      // Follow a released mouth only if it was the one in view.
      if(framed===organ.keys.indexOf(ids[i]!))frame(organ.keys.indexOf(ids[selected]!));
    }
    display();
  }
}
function press(source:string,i:number){
  if(keys[0]!.disabled)return;
  const key=ids[i]!;
  if(held.get(source)===i)return;
  release(source);
  if(context.state!=="running")void context.resume().catch(failed);
  if(!pressed.has(key)){
    if(pressed.size===limit){status.textContent="Release a key first";return;}
    pressed.add(key);
    voice.port.postMessage([i,true]);
    keys[i]!.setAttribute("aria-pressed","true");
  }
  held.set(source,i);
  played=true;
  selected=i;
  if(framed!==undefined)frame(organ.keys.indexOf(key));
  display();
}
const fingers=new Set<number>();
function releaseAll(){
  fingers.clear();
  for(const source of held.keys())release(source);
  voice?.port.postMessage([-1,false]);
}
el("release").onclick=releaseAll;
el("manual").onclick=()=>range(0);
el("pedal").onclick=()=>range(compass);
// Browsers can omit clicks for every finger in a multi-touch gesture,
// even the first one. Remember the overlap until the next primary touch,
// since all the keys may lift before the finger on a control does.
let multiTouch=false;
window.addEventListener("pointerdown",e=>{
  if(e.pointerType==="touch")multiTouch=!e.isPrimary;
},true);
for(const button of document.querySelectorAll<HTMLButtonElement>("#camera button,.meter button,.controls button")){
  let tapped:number|undefined;
  button.onpointerdown=()=>{tapped=undefined;};
  button.onpointerup=e=>{
    if(e.pointerType!=="touch"||!multiTouch)return;
    tapped=e.pointerId;
    // Touch capture keeps pointerup on the button even after a slide off.
    if(button.contains(document.elementFromPoint(e.clientX,e.clientY)))button.click();
  };
  // Suppress a matching native click on engines that do emit both.
  button.addEventListener("click",e=>{
    if(e instanceof PointerEvent&&e.pointerType==="touch"&&e.pointerId===tapped)
      e.stopImmediatePropagation();
  },true);
}
window.addEventListener("blur",releaseAll);
window.addEventListener("pagehide",releaseAll);
document.addEventListener("visibilitychange",()=>{if(document.hidden)releaseAll();});
// A physical key can outlive its note (Escape, Release all or a sixth
// note refused). Keep its repeats out of whichever control takes focus.
const noteKeys=new Set<string>();
window.addEventListener("keydown",e=>{
  const button=(e.key===" "||e.key==="Enter")&&e.target instanceof HTMLButtonElement
    ?e.target:undefined;
  if(e.repeat){
    // Native Enter repeats would cycle stops and cameras under a held key.
    if(button||noteKeys.has(e.code))e.preventDefault();
    return;
  }
  const focused=button?keys.indexOf(button):-1;
  // A previous key-up may have happened outside the window.
  noteKeys.delete(e.code);
  if(focused<0&&(e.altKey||e.ctrlKey||e.metaKey))return;
  if(e.code==="Escape")releaseAll();
  if(e.code==="Digit1"||e.code==="Digit2")range(e.code==="Digit1"?0:compass);
  if(e.code==="Digit3"||e.code==="Digit4")stopButtons[e.code==="Digit3"?0:1]!.click();
  const j=focused>=0?focused:bindings.get(e.code);
  if(j!==undefined){e.preventDefault();noteKeys.add(e.code);press(e.code,j);}
});
window.addEventListener("keyup",e=>{
  if(noteKeys.delete(e.code))e.preventDefault();
  release(e.code);
});
const keys=ids.slice(0,2*compass).map((_,j)=>{
  const row=j<compass?board:pedals;
  const note=j%compass;
  const key=document.createElement("button");
  const sharp=lower[note]===" ";
  key.classList.toggle("sharp",sharp);
  key.disabled=true;
  key.style.left=lower.slice(0,note).replaceAll(" ","").length*100/9+"%";
  key.innerHTML="<span>"+name(j)+"</span><kbd></kbd>";
  key.setAttribute("aria-pressed","false");
  let tapTimer:number|undefined;
  key.onclick=e=>{
    if(e.detail!==0)return;
    const source="tap"+j;
    window.clearTimeout(tapTimer);
    // A second activation is a new stroke. Only lift this contact, so a
    // physical finger on the same note can keep its valve open.
    release(source);
    press(source,j);
    tapTimer=window.setTimeout(()=>release(source),450);
  };
  key.onpointerdown=e=>{if(e.button===0)startPointer(row,e,j);};
  row.append(key);
  return key;
});
function startPointer(row:HTMLElement,e:PointerEvent,j:number){
  e.preventDefault();
  row.setPointerCapture(e.pointerId);
  fingers.add(e.pointerId);
  press("p"+e.pointerId,j);
}
function liftPointer(e:PointerEvent){
  if(fingers.delete(e.pointerId))release("p"+e.pointerId);
}
for(const row of [board,pedals]){
  row.onpointermove=e=>{
    // With another button down, both edges of the primary button arrive
    // as pointermove. Only a fresh press may start a new stroke.
    const active=fingers.has(e.pointerId);
    if(!active&&(e.button!==0||e.buttons<=1))return;
    if(e.pointerType!=="touch"&&(e.buttons&1)===0)return liftPointer(e);
    const button=document.elementFromPoint(e.clientX,e.clientY)?.closest("button");
    const j=button?keys.indexOf(button):-1;
    if(j<0)release("p"+e.pointerId);
    else if(!active)startPointer(row,e,j);
    else press("p"+e.pointerId,j);
  };
  row.onlostpointercapture=row.onpointerup=row.onpointercancel=liftPointer;
  row.oncontextmenu=e=>e.preventDefault();
}
range(0);
void prepare().catch(failed);

// A MIDI keyboard plays the same valves. An organ key only opens its pipe's
// pallet, so key velocity changes nothing here. A note the manual has plays the
// manual; the pedal takes the notes below it.
const byNote=new Map<number,number>();
for(let j=2*compass-1;j>=0;--j)byNote.set(+ids[j]!%128,j);
const lowest=Math.min(...byNote.keys()),highest=Math.max(...byNote.keys());
const pitch=(n:number)=>notes[n%12]!+(Math.floor(n/12)-1);
const midiState=el("midiState"),midiButton=el("liveMidi");
const midiDevice=el("midiDevice") as HTMLSelectElement;
let midiOn=false,midiMessage="";
const gestures=new MidiGestures(g=>{
  if(g.kind==="release")release("m"+g.channel+"/"+g.note);
  // Like the keys: nothing before the pipes are ready or after audio failed.
  if(g.kind!=="press"||keys[0]!.disabled)return;
  const j=byNote.get(g.note);
  if(j===undefined){
    status.textContent=pitch(g.note)+" has no pipe here: "+pitch(lowest)+" to "+pitch(highest);
    return;
  }
  // Browsers start sound only after a click or tap; a MIDI note is not one.
  if(context.state!=="running"&&!navigator.userActivation?.hasBeenActive){
    midiState.textContent="Click or tap the page once to start the sound";
    return;
  }
  midiState.textContent=midiMessage;
  press("m"+g.channel+"/"+g.note,j);
});
const midi=new LiveMidiInput({
  onMessage(){},
  onExpression:m=>gestures.accept(m),
  onReset:()=>gestures.reset(),
  onState(s){
    midiOn=s.status!=="disconnected"&&s.status!=="error";
    midiButton.setAttribute("aria-pressed",String(midiOn));
    // Never suggest that another controller took over on unplug.
    midiDevice.replaceChildren(...s.inputs.map(({id,name},i)=>new Option(
      s.inputs.some(other=>other.name===name&&other.id!==id)?i+1+" · "+name:name,id)));
    if(s.selectedId!==null&&!s.inputs.some(input=>input.id===s.selectedId)){
      const absent=new Option("Disconnected",s.selectedId);
      absent.disabled=true;
      midiDevice.add(absent);
    }
    midiDevice.value=s.selectedId??"";
    midiDevice.hidden=!midiOn||s.inputs.length<2;
    midiMessage=s.status==="disconnected"?"":s.message;
    midiState.textContent=midiMessage;
  },
});
midiDevice.onchange=()=>midi.select(midiDevice.value);
el("midiLine").hidden=typeof navigator.requestMIDIAccess!=="function";
midiButton.onclick=()=>{
  // This click is the gesture that lets later MIDI notes start the sound.
  if(context&&context.state==="suspended")void context.resume().catch(failed);
  if(midiOn)midi.disconnect();
  else void midi.connect();
};
// A returning player whose browser already allowed MIDI plays without a click.
void midi.connectIfAllowed();
