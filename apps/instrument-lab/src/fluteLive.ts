import './flute.css';
import './fluteLive.css';
import type { Exposure, FluteGeometry } from './fluteTrace';
import { handView } from './fluteControls';
import type { stage } from './fluteStage';
import { gallery } from './fluteRoom';
import { fluteBreath, fluteExpression, tongueRelease } from './fluteMidi';
import { monophonicMidi, type Held } from './live/monophonicMidi';
import { listenToMidi } from './live/midiPorts';
import { midiPermission } from './live/midiInput';
import { playAsMusic } from './live/liveAudio';
import worklet from './fluteAudio.worklet.js?worker&url';

declare const __FLUTE_INSTRUMENT__:{
  packetSize:number;
  first:number;
  posture:number[];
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
const hold=el<HTMLButtonElement>('hold');
const brush=el<HTMLButtonElement>('brush');
const tongue=el<HTMLButtonElement>('tongue');
const strokes=new Set<string>();
const pace=el<HTMLInputElement>('strokes');
let localRate=0;
const supply=el<HTMLInputElement>('supply'),closure=el<HTMLInputElement>('closure');
const reach=el<HTMLInputElement>('reach'),aim=el<HTMLInputElement>('aim');
const set=(button:HTMLElement,on:boolean)=>button.setAttribute('aria-pressed',String(on));
const noteNames=['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'];
const banks=[59,62,74,84];
const register=['foot','low','upper','top'].map(id=>el(id));
let codes='';
const keys=Array.from(keyboard.querySelectorAll('button'));
// Local fingers hold a slot in the switchable row. MIDI is absolute.
type Finger=Held & {bank?:number; breath?:number; vibrato?:number; rate?:number; x?:number; y?:number};
const held=new Map<string,Finger>();
let bank=1,shift=false,key=0,shown=0,selected=-1;
let lastLift='',activeId='';
let active:Finger|undefined;
function base(){
  if(active?.read)return active.note<62?59:active.note>86?84:active.note>74?74:62;
  return active?.bank??banks[shift?(bank<2?bank+1:bank-1):bank]!;
}
function note(index:number){
  const pitch=base()+index;
  return noteNames[pitch%12]!+Math.floor(pitch/12-1);
}

let worker:Worker|undefined, context:AudioContext|undefined, wet:GainNode|undefined;
let ready=false,failed=false,unlocking=false,deferred=false;
let input:Worker|MessagePort;
let pending:Int32Array|undefined;
function problem(message:string){
  failed=true;
  silenceMidi(true);
  midi.disabled=true;
  worker?.terminate();
  if(context?.state!=='closed')void context?.close();
  status.textContent=message;
  status.classList.add('error');
  keyboard.setAttribute('aria-disabled','true');
  keys.forEach(k=>k.disabled=true);
}

const neutral=card.positions[69-card.first]!;
let frame:Exposure={
  index:0,pressure:0,reach:neutral.attack[1]!,height:neutral.attack[2]!,
  span:neutral.attack[3]!,offset:neutral.attack[4]!,speed:0,keys:neutral.pads,
  wave:Array(129).fill(0),rms:Array(129).fill(0),flow:Array(18).fill(0),
  eta:[0],intake:0,velocity:null,q:[],drive:[],jet:Array(13).fill(0),jetPeak:0,
};
let draw:Awaited<ReturnType<typeof stage>>|undefined, view=0,vent=6,painting=false;
let latest:Float32Array|null=null;
const player=el<HTMLDetailsElement>('player');
const phrasing=el<HTMLDetailsElement>('phrasing');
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
  if(!latest)return;
  // The exposure starts after the 768 audio samples in a packet.
  const v=latest;
  if(phrasing.open){
    el('upstream').textContent=Math.round(v[242]!)+' Pa';
    el('downstream').textContent=Math.round(v[243]!)+' Pa';
    el('contact').textContent=v[246]!.toFixed(3)+' N';
  }
  if(!player.open)return;
  loads.forEach((cell,i)=>{
    const force=v[183+i]!;
    cell.textContent=force.toFixed(2);
    cell.style.setProperty('--load',Math.min(100,100*force)+'%');
  });
  const mm=(m:number)=>(1000*m).toFixed(2);
  el('lip-size').textContent=mm(v[2]!)+' × '+mm(v[3]!)+' mm';
  el('lip-reach').textContent=mm(v[1]!)+' mm';
}
player.ontoggle=phrasing.ontoggle=showPlayer;
const grip=handView(()=>{followReach();repaint();});
function followReach(){
  if(!latest||!grip.active||grip.region)return;
  if(latest[260])vent=12;
  else if(latest[259])vent=11;
  else if(latest[258])vent=10;
}
const initial=new Float32Array(card.posture);
function repaint(reset=false){
  grip.show(view<2);
  const hands=grip.active?{state:latest?.subarray(192,258)??initial,
    travel:latest?.subarray(258,261),cut:grip.cut,region:grip.region}:undefined;
  draw?.(frame,view,vent,reset,1,undefined,undefined,geo.metal.card,0,!hands,true,frame.pressure>0,
    undefined,undefined,hands);
}
function exposure(){
  painting=false;
  const v=latest;
  if(!v)return;
  const jet=Array.from(v.subarray(150,163));
  frame={...frame,index:v[181]!,pressure:v[0]!,reach:v[1]!,height:v[2]!,span:v[3]!,
    offset:v[4]!,speed:Math.sqrt(2*v[0]!/geo.gas[0]!),keys:Array.from(v.subarray(5,21)),
    wave:Array.from(v.subarray(21,150)),jet,jetPeak:Math.max(...jet.map(Math.abs)),
    flow:Array.from(v.subarray(163,181)),intake:v[248]!*1000};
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
  if(index>=0&&index<16){vent=index;if(grip.active&&view===0)views[1]!.click();else repaint();}
});
el('home').onclick=()=>repaint(true);

let articulation='auto';
const touches=Array.from(document.querySelectorAll<HTMLButtonElement>('#articulation button'));
function showTechnique(){
  const pedal=articulation==='auto'&&active?.read?.().legato;
  const text=pedal?'MIDI legato · tap to slur.':
    articulation==='legato'?'Quick taps share one breath.':
    articulation==='tongued'?'Each change gets a fresh attack.':'Overlap notes to slur.';
  if(el('technique').textContent!==text)el('technique').textContent=text;
}
for(const touch of touches)touch.onclick=()=>{
  articulation=touch.value;
  for(const button of touches)set(button,button===touch);
  showTechnique();
  if(!key)send(); // End a pending legato hold when leaving that mode.
};
let expression:ReturnType<typeof fluteExpression>|undefined;
let localWind:ReturnType<typeof fluteBreath>|undefined;
const trim=(x:number)=>Math.min(1,Math.max(-1,x));
function send(overlap=false,style=articulation,restrike=false,releaseMs=44){
  expression=active?.read?fluteExpression(active.read()):undefined;
  const wind=active&&!active.read?localWind:undefined;
  const level=active?.breath??expression?.level??wind?.support??breath.valueAsNumber;
  const depth=active?.vibrato??expression?.vibrato??vibrato.valueAsNumber/100;
  const air=(expression?.air??wind?.air??1)*supply.valueAsNumber/100;
  const strokeRate=active?.rate??expression?.strokeRate??localRate;
  pace.value=String(strokeRate);
  el('strokes-value').textContent=strokeRate?+strokeRate.toFixed(1)+'/s':'Off';
  const bend=trim((expression?.bend??0)-reach.valueAsNumber/6.5);
  const roll=trim((expression?.roll??0)+aim.valueAsNumber/14);
  // resume() can lose the race with a newly opened controller. Keep
  // only the current fingering, never a queue of taps to play later.
  deferred=!!active&&context?.state!=='running';
  if(ready&&!failed&&!deferred){
    const soft=brush.getAttribute('aria-pressed')==='true';
    if(pending)Atomics.add(pending,1,1);
    input.postMessage({key,breath:level/100,vibrato:depth,overlap,articulation:style,restrike,
      bend,roll,air,releaseMs,strokeRate,brush:soft?1:expression?.brush,
      tongue:strokes.size?(soft?'da':'ta'):undefined});
  }
  el('breath-value').textContent=Math.round(level*air)+'%';
  el('vibrato-value').textContent=Math.round(depth*100)+'%';
  showGesture(reach);
}
function display(action:'change'|'press'|'stop'='change',release?:number){
  const previous=active;
  active=undefined;
  for(const [id,finger] of held){active=finger;activeId=id;}
  showTechnique();
  if(active)lastLift='';
  else if(previous&&action!=='stop')lastLift=activeId;
  const next=active?(active.read?active.note:base()+active.note):0;
  const index=next?next-base():-1;
  if(next!==key||active!==previous||action==='stop'){
    const overlap=!!key&&!!next;
    const restrike=action==='press'&&next===key;
    key=next;
    // Read the pedal on both sides of a join, including the key-up
    // before a short gap. An explicit Tongued setting takes priority.
    const legato=articulation==='auto'&&(active??previous)?.read?.().legato;
    send(overlap,action==='stop'?'auto':legato?'legato':articulation,restrike,
      previous?.read?tongueRelease(release):closure.valueAsNumber);
    el('midi-playing').textContent=active?.device?'Playing · '+active.device:'';
    el('note').textContent=index===-1?'—':note(index);
    document.body.classList.toggle('sounding',!!next);
  }
  if(shown!==base()){
    shown=base();
    keyboard.setAttribute('aria-label','Playable keys from '+note(0)+' to '+note(12));
    codes='';
    let white=0;
    keys.forEach((button,i)=>{
      // The lower typing row follows the eight white keys. Place a
      // sharp between its neighbours on both rows, even across B–C.
      const sharp=note(i).includes('♯');
      button.classList.toggle('sharp',sharp);
      button.style.setProperty('--slot',String(white));
      codes+=sharp?'WERTYUI'[white-1]!:'ASDFGHJK'[white++]!;
      button.querySelector('span')!.textContent=note(i);
      button.querySelector('kbd')!.textContent=codes[i]!;
      button.setAttribute('aria-label',note(i)+' · '+codes[i]);
      set(button,index===i);
    });
    register.forEach((button,i)=>set(button,banks[i]===shown));
  }else if(selected!==index){
    if(selected>=0)set(keys[selected]!,false);
    if(index>=0)set(keys[index]!,true);
  }
  selected=index;
}
async function connect(){
  if(!isSecureContext||!window.AudioWorkletNode||!window.WebAssembly)
    throw Error('Open over HTTPS in a browser with Web Audio and Wasm.');
  playAsMusic();
  const ctx=context=new AudioContext({sampleRate:48000,latencyHint:'interactive'});
  ctx.onstatechange=()=>{
    enable.hidden=!subscription||ctx.state==='running'||failed;
    if(ctx.state==='running'&&deferred)send();
  };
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
    const moved=!latest||latest[258]!==data[258]||latest[259]!==data[259]||latest[260]!==data[260];
    latest=data;
    if(moved)followReach();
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
  if(failed||!context||context.state==='running')return;
  unlocking=true;
  void context.resume().then(()=>{
    unlocking=false;
    if(deferred&&context?.state==='running')send();
  },()=>problem('Enable audio and reload to play.'));
}
function press(id:string,index:number,finger:Finger={note:index}){
  if(failed)return;
  wake();
  // Send one command on a repeated pitch. A separate release would
  // let the buffered worker play ahead before seeing the second tap.
  const slide=held.get(id)===finger;
  // A local key follows the row the player can see, including while
  // a MIDI note is showing a different register. Leave older keys alone.
  if(!slide&&(active?.read||active?.bank!==undefined))finger.bank=shown;
  held.delete('hold');
  held.delete(id);
  held.set(id,finger);
  display(slide?'change':'press');
}
function release(id:string,sustain=true){
  const finger=held.get(id);
  if(!held.delete(id))return;
  // A local latch is one held finger. MIDI pedals have their own
  // channel and device lifetimes. A cancellation never starts a hold.
  if(sustain&&finger&&!held.size&&ready&&!deferred&&hold.getAttribute('aria-pressed')==='true')
    held.set('hold',finger);
  display();
}
function releaseAll(){
  silenceMidi(false);
  lastLift='';
  held.clear();
  strokes.clear();
  set(tongue,false);
  set(hold,false);
  shift=false;
  display('stop');
}
room.onclick=()=>{
  const on=room.getAttribute('aria-pressed')!=='true';
  set(room,on);
  if(wet&&context)wet.gain.setTargetAtTime(Number(on),context.currentTime,.015);
};
hold.onclick=()=>{
  const on=hold.getAttribute('aria-pressed')!=='true';
  set(hold,on);
  if(!on)release('hold',false);
};
brush.onclick=()=>{
  set(brush,brush.getAttribute('aria-pressed')!=='true');
  if(active)send();
};
pace.oninput=()=>{
  if(active?.read)active.rate=pace.valueAsNumber;
  else localRate=pace.valueAsNumber;
  send();
};
// The tongue has its own owners. Releasing one touch must not lift
// another or disturb finger priority, the pedal or an auto-legato gap.
function stroke(id:string,down:boolean){
  const activeBefore=!!strokes.size;
  if(down)strokes.add(id);
  else strokes.delete(id);
  if(activeBefore===!!strokes.size)return;
  set(tongue,!!strokes.size);
  if(key)send();
}
tongue.onpointerdown=e=>{
  if(e.button!==0)return;
  e.preventDefault();
  tongue.setPointerCapture(e.pointerId);
  stroke('p'+e.pointerId,true);
};
tongue.onpointerup=tongue.onpointercancel=tongue.onlostpointercapture=e=>stroke('p'+e.pointerId,false);
tongue.onpointermove=e=>{
  if(e.pointerType!=='touch'&&!(e.buttons&1))stroke('p'+e.pointerId,false);
};
tongue.oncontextmenu=e=>e.preventDefault();
tongue.onclick=e=>{
  // An assistive activation without a corresponding down/up pair.
  if(e.detail||strokes.size)return;
  stroke('tap',true);
  stroke('tap',false);
};
const adjustments=[supply,reach,aim,closure];
function showGesture(slider:HTMLInputElement){
  // Show the requested excursion for the active fingering. The solved
  // distance in millimetres also includes the player and MIDI wheel.
  const value=slider===reach&&key&&key<70?
    Number((slider.valueAsNumber*4.3/6.5).toFixed(1)):slider.value;
  el(slider.id+'-value').textContent=value+(slider===closure?' ms':'%');
}
for(const slider of adjustments)slider.oninput=()=>{
  showGesture(slider);
  if(slider!==closure&&active)send();
};
el('neutral').onclick=()=>{
  set(brush,false);
  localRate=0;
  if(active?.read)active.rate=0;
  strokes.clear();
  set(tongue,false);
  for(const slider of adjustments){
    slider.value=slider.defaultValue;
    showGesture(slider);
  }
  send();
};
for(const slider of [breath,vibrato]){
  slider.oninput=()=>{
    if(slider===breath&&active)active.breath=active.read||localWind?breath.valueAsNumber:undefined;
    if(slider===vibrato&&active?.read)active.vibrato=vibrato.valueAsNumber/100;
    el(slider.id+'-value').textContent=slider.value+'%';
    send();
  };
}
function changeBank(index:number,transpose:boolean){
  bank=index;
  shift=transpose;
  for(const finger of held.values())if(!finger.read)delete finger.bank;
  display();
}
// An explicit register choice ends the temporary Shift transpose.
register.forEach((button,i)=>{button.onclick=()=>changeBank(i,false);});
// Ask only on the MIDI button. A returning player can have permission
// before the browser allows sound. Never replay notes from that interval.
const midi=el<HTMLButtonElement>('midi'),midiStatus=el('midi-status');
const enable=el<HTMLButtonElement>('midi-enable');
let subscription:ReturnType<typeof listenToMidi>|undefined;
let manual=false,resetting=false;
let inputs='';
let breathOverrideReleased=false;
const attach=monophonicMidi(held,{
  omniAccessories:true,cancelZone:true,
  // With no MIDI key the last connected breath strip can accompany
  // typing or touch. A MIDI key always reads its own channel and zone.
  lastBreath(value){
    localWind=value===undefined?undefined:fluteBreath(value);
    if(active&&!active.read){
      active.breath=undefined;
      if(!resetting)send();
    }
  },
  breathChanged(finger:Finger){
    if(finger===active&&finger.breath!==undefined)breathOverrideReleased=true;
    finger.breath=undefined;
  },
  available(){
    if(failed||document.hidden)return false;
    if(!ready){midiStatus.textContent='Flute loading. Play again when ready.';return false;}
    if(context?.state!=='running'&&!unlocking){enable.hidden=false;return false;}
    midiStatus.textContent=inputs;
    return true;
  },
  supports:note=>note>=card.first&&note<card.first+card.positions.length,
  outside:name=>{midiStatus.textContent=name+' · This flute plays B3 to C7.';},
  changed(restrike,release,stop){
    const takeover=breathOverrideReleased;
    breathOverrideReleased=false;
    if(resetting)return;
    const previous=active;
    if(stop&&!held.size&&(previous?.read||lastLift.startsWith(stop))){
      lastLift='';
      display('stop');
      return;
    }
    // The last press wins, even if two devices play the same note.
    // Returning to a held finger is not a new press.
    const press=previous&&held.has(activeId)&&Array.from(held.values()).at(-1)!==previous;
    display(restrike||press?'press':'change',release);
    if(previous!==active||!active?.read||!expression)return;
    const u=fluteExpression(active.read());
    if(u.level!==expression.level)active.breath=undefined;
    if(u.vibrato!==expression.vibrato)active.vibrato=undefined;
    if(u.strokeRate!==expression.strokeRate)active.rate=undefined;
    if(takeover||u.level!==expression.level||u.vibrato!==expression.vibrato||u.strokeRate!==expression.strokeRate||
       u.bend!==expression.bend||u.roll!==expression.roll||u.air!==expression.air)send();
  },
});
function silenceMidi(disconnect:boolean){
  resetting=true;
  if(disconnect){
    subscription?.dispose();
    subscription=undefined;
    set(midi,false);
    midiStatus.textContent='';
    enable.hidden=true;
  }else subscription?.reset();
  resetting=false;
}
function startMidi(){
  set(midi,true);
  subscription=listenToMidi(attach,(text,denied)=>{
    inputs=midiStatus.textContent=text;
    enable.hidden=!!denied||context?.state==='running';
    if(denied){
      subscription=undefined;
      set(midi,false);
    }
  });
}
enable.onclick=wake;
midi.onclick=()=>{
  manual=true;
  if(!subscription){
    wake();
    startMidi();
    return;
  }
  silenceMidi(true);
  if(active&&!active.read)send();
  if(!held.size&&(active?.read||lastLift.startsWith('m/'))){
    lastLift='';
    display('stop');
  }else display();
};
midi.hidden=typeof navigator.requestMIDIAccess!=='function';
if(midi.hidden)midiStatus.textContent='Web MIDI is unavailable here. Play with keys or touch.';
else void midiPermission().then(state=>{
  if(state==='granted'&&!manual&&!failed)startMidi();
});
const indexAt=(target:Element|null)=>keys.indexOf(target?.closest('button') as HTMLButtonElement);
function pressPointer(e:PointerEvent){
  const i=indexAt(e.target as Element);
  if(i<0||e.button!==0||failed)return;
  e.preventDefault();
  keyboard.setPointerCapture(e.pointerId);
  press('p'+e.pointerId,i,{note:i,x:e.clientX,y:e.clientY});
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
    if(i>=0&&i!==finger.note){
      finger.note=i;
      finger.x=e.clientX;
      press(id,i,finger);
      return;
    }
  }
  if(changed&&active===finger)send();
};
keyboard.onpointerup=e=>release('p'+e.pointerId);
keyboard.onpointercancel=keyboard.onlostpointercapture=e=>release('p'+e.pointerId,false);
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
  if(e.code==='Escape'){releaseAll();return;}
  if(e.ctrlKey||e.altKey||e.metaKey)return;
  if(e.key==='Shift'){if(!e.repeat)changeBank(bank,true);return;}
  if(e.code==='BracketLeft'||e.code==='BracketRight'){
    e.preventDefault();
    if(!e.repeat)changeBank(Math.max(0,Math.min(3,banks.indexOf(shown)+(e.code==='BracketLeft'?-1:1))),false);
    return;
  }
  if(e.code==='KeyV'||(e.target===tongue&&activationCodes.includes(e.code))){
    e.preventDefault();
    if(!e.repeat){
      playingKeys.add(e.code);
      stroke(e.code,true);
    }
    return;
  }
  const i=targetKey(e);
  if(i<0)return;
  e.preventDefault();
  if(!e.repeat){
    playingKeys.add(e.code);
    press(e.code,i);
  }
});
window.addEventListener('keyup',e=>{
  if(e.key==='Shift')changeBank(bank,e.shiftKey);
  if(playingKeys.delete(e.code))e.preventDefault();
  stroke(e.code,false);
  release(e.code);
});
window.addEventListener('blur',releaseAll);
window.addEventListener('pagehide',releaseAll);
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseAll();});
keys.forEach((k,i)=>{
  // Assistive technology can activate a button without a keydown.
  k.onclick=e=>{
    // Ignore a duplicate activation only on the button already held.
    if(e.detail!==0||activationCodes.some(code=>held.get(code)?.note===i))return;
    const id='tap'+i,finger={note:i};
    press(id,i,finger);
    setTimeout(()=>{if(held.get(id)===finger)release(id);},280);
  };
});
display();
connect().catch(e=>problem(e.message));
import('./fluteStage').then(({stage})=>stage(bench,geo,frame)).then(scene=>{draw=scene;repaint(true);}).catch(()=>{
  el('renderer').textContent='';
  el('scene-error').textContent='3D unavailable here. The keyboard still works.';
});
