// Play it yourself. Keys, mouse, touch and MIDI become gestures for the live trumpeter, whose Worker (liveWind.ts) runs
// FrankenSim's engine. The bell's sound goes through the measured answer of the same church as the recital's.
import {createLiveAudioContext,createLiveSink} from "../live/liveAudio";
import {createRingSink,mayShare} from "../live/ringSink";
import {midiPermission} from "../live/midiInput";
import {listenToMidi} from "../live/midiPorts";
import {monophonicMidi,type Held} from "../live/monophonicMidi";
import {NOTES,RATE,valvesOf} from "./livePlayer";
import {LiveTake,placesOf} from "./liveTake";
import type {FromWind,Gesture,ToWind} from "./liveWind";
import type {Bore} from "./model";
import {listed} from "./plots";
import {nameOf,type Take} from "./take";

export type Setup={
  bore:Bore;
  /** The solved take of the same trumpet: its bell is the engine's. */
  like:Take;
  card:string;module:WebAssembly.Module;
  /** Air in which every pressure travels at one speed. */
  linear:boolean;
  /** The church's answer at a seat, left and right after one another. */
  room:(seat:string)=>Promise<Float32Array<ArrayBuffer>>;seat:string;
  /** Ends it, at any time. */
  signal:AbortSignal;
  /** Keys, status line, how fast it solves, MIDI button and its line, sliders and the choice of how notes begin. */
  keys:HTMLElement;status:HTMLElement;load:HTMLElement;midi:HTMLButtonElement;midiStatus:HTMLElement;
  breath:HTMLInputElement;vibrato:HTMLInputElement;start:HTMLSelectElement;
  report:(message:string)=>void;
  /** Codes of the computer's keys that are down already. They sound as soon as the engine does. */
  keysDown:ReadonlySet<string>;
};
export type Live=Awaited<ReturnType<typeof playLive>>;

const isBlack=(note:number)=>[1,3,6,8,10].includes(note%12);
// Two rows of the computer's keys lie like a piano's: the lower ones from E3 to G4, the upper ones from A4 to B♭5.
const CODES=["KeyZ","KeyX","KeyD","KeyC","KeyF","KeyV","KeyG","KeyB","KeyN","KeyJ","KeyM","KeyK","Comma","Period","Semicolon","Slash",
  "Digit1","KeyQ","Digit2","KeyW","KeyE","Digit4","KeyR","Digit5","KeyT","KeyY","Digit7","KeyU","Digit8","KeyI","Digit9"];
const CAPS:Record<string,string>={Comma:",",Period:".",Semicolon:";",Slash:"/"};
const cap=(code:string)=>CAPS[code]??code.replace(/^Key|^Digit/,"");
/** What a browser knows of the letters printed on this keyboard. Only some of them tell. */
type Printed={getLayoutMap():Promise<{get(code:string):string|undefined}>};
const clamp=(x:number,a=0,b=1)=>Math.max(a,Math.min(b,x));

/** With its ring switch off an iPhone silences what a page computes, and still plays music. This is music, like the piece. */
function asMusic(){
  const {audioSession}=navigator as Navigator&{audioSession?:{type:string}};
  try{if(audioSession?.type==="auto")audioSession.type="playback";}catch{/* The browser keeps its own choice. */}
}

// --- What is held down, and what a controller says ------------------------------------------------------------------------------
/** The trumpet that is open now, as a controller sees it. */
type Desk={
  available():boolean;says(text:string,aloud?:boolean):void;
  changed(attack?:boolean,release?:number,cancel?:string,stamp?:number,pressed?:boolean):void;
  /** Its button connects, or disconnects. */
  plug(denied?:boolean):void;
};
let desk:Desk|undefined,ports:ReturnType<typeof listenToMidi>|undefined;
/** The visitor has disconnected MIDI. It stays so when another trumpet opens. */
let unplugged=false;
/** What the browser last said of the inputs. */
let inputs="";
const held=new Map<string,Held>();
/** One for the life of the page: with another trumpet in hand the wheels and pedals of a controller are still where they were. */
const attach=monophonicMidi(held,{
  omniAccessories:true,cancelZone:true,
  available:()=>desk?.available()??false,
  supports:note=>NOTES.includes(note),
  outside(name,note){desk?.says(`${nameOf(note)} is outside E3 to B♭5 · ${name}`);},
  changed(...how){desk?.changed(...how);},
});
function connect(){
  if(ports)return;
  ports=listenToMidi(attach,(message,denied)=>{
    inputs=message;desk?.says(message);
    if(denied){ports?.dispose();ports=undefined;desk?.plug(true);}
  });
  desk?.plug();
}

export async function playLive(o:Setup){
  asMusic();
  const context=createLiveAudioContext(),worker=new Worker(new URL("./liveWind.ts",import.meta.url),{type:"module"});
  const send=(data:ToWind,transfer:Transferable[]=[])=>worker.postMessage(data,transfer);
  const lights=new Map<number,HTMLButtonElement>();
  let take:LiveTake|undefined,sink:{dispose():void}|undefined,ready=false,done=false,failed=false,asleep=true;
  let clock={frame:0,time:0,load:0,slowest_ms:0,queue_ms:0,gaps:0},sounding=-1,lit=-1,frozen=-1;
  let pending:{key:Held;until:number;up:boolean}|undefined;
  const told={strength:-1,bend:0,vibrato:0,open:0,air:1};
  /** The line about MIDI. The name of a note that is played is not read aloud, everything else is. */
  const midiSays=(text:string,aloud=true)=>{o.midiStatus.ariaLive=aloud?"polite":"off";o.midiStatus.textContent=text;};
  // One room at a time. A new seat fades in while the old one rings out.
  const inlet=context.createGain();
  let room:{answer:ConvolverNode;out:GainNode}|undefined,seats=0,seat=o.seat;

  function fail(error:unknown){
    if(done||failed)return;
    failed=true;close(true);
    o.status.textContent="The live trumpet stopped";o.load.textContent="";
    o.report((error instanceof Error?error.message:String(error))+". Choose Play it yourself to try again.");
  }
  async function sit(next:string){
    const mine=++seats,both=await o.room(next);if(done||failed||mine!==seats)return;
    const n=both.length/2,buffer=context.createBuffer(2,n,RATE);
    buffer.copyToChannel(both.subarray(0,n),0);buffer.copyToChannel(both.subarray(n),1);
    const answer=new ConvolverNode(context,{disableNormalization:true,buffer}),out=context.createGain(),now=context.currentTime;
    inlet.connect(answer).connect(out).connect(context.destination);
    const old=room;room={answer,out};seat=next;
    if(!old)return;
    out.gain.setValueAtTime(0,now);out.gain.linearRampToValueAtTime(1,now+.03);
    old.out.gain.setValueAtTime(1,now);old.out.gain.linearRampToValueAtTime(0,now+.03);
    setTimeout(()=>{inlet.disconnect(old.answer);old.answer.disconnect();old.out.disconnect();},80);
  }

  /** Ask for sound. A device may refuse until a finger is lifted, and some never start and never say so: after ten looks at it, a second
   *  apart, nobody waits any longer. A finger that is still down does not count: its end may be what starts it. */
  let looks=0,looking=0;
  const touched=()=>[...held.keys()].some(id=>id.startsWith("p"));
  function wake(){
    if(done||failed||context.state==="running")return;
    void context.resume().then(catchUp,fail);
    looking||=window.setInterval(()=>{
      if(context.state==="running"){clearInterval(looking);looking=looks=0;}
      else if(!touched()&&++looks===10)fail(Error("The sound does not start"));
    },1000);
  }
  const greet=()=>{o.status.textContent=context.state==="running"?"Ready":"Press or touch a key to start the sound";};

  // --- What the player is asked to do -----------------------------------------------------------------------------------------
  /** A key's own moment on the audio clock. An event's time and the page's clock count alike. */
  const moment=(stamp?:number)=>context.currentTime+Math.min(0,(stamp??performance.now())-performance.now())/1000;
  const gesture=(g:Gesture,stamp?:number)=>send({gesture:g,time:moment(stamp)});
  function wish(key?:Held){
    const m=key?.read?.();
    if(!m)return{strength:o.breath.valueAsNumber,bend:0,vibrato:o.vibrato.valueAsNumber,open:0,air:1};
    const push=m.breath??clamp(m.velocity+.5*m.pressure*(1-m.velocity)-.25*m.soft);
    // A strength of 0 is still the softest note. Someone who stops blowing, or pulls the pedal back to nothing, wants no note: the last
    // eighth of the way takes the breath itself away.
    return{strength:clamp(push*m.expression),bend:clamp(m.bend/2,-1,1),vibrato:clamp(Math.max(o.vibrato.valueAsNumber,m.modulation)),open:1.5e-5*clamp(m.timbre,-1,1),
      air:clamp(8*Math.min(m.breath??1,m.expression))};
  }
  /** Tell the player only what has changed. */
  function shape(key?:Held,stamp?:number){
    const w=wish(key);
    for(const k of ["strength","bend","vibrato","open","air"] as const)if(Math.abs(w[k]-told[k])>1e-6*(k==="open"?1e-3:1)){told[k]=w[k];gesture({[k]:w[k]} as Gesture,stamp);}
  }
  function attack(key:Held,stamp?:number,again=false){
    shape(key,stamp);
    const tongued=again||o.start.value==="tongue"&&!key.read?.().legato;
    gesture({press:{note:key.note,strength:told.strength,tongued}},stamp);
    sounding=key.note;thaw();
  }
  function thaw(){frozen=-1;take?.go();}
  function release(stamp?:number){
    if(sounding<0)return;
    sounding=-1;gesture({release:true},stamp);
  }
  function light(note:number){
    if(note===lit)return;
    lights.get(lit)?.setAttribute("aria-pressed","false");lights.get(note)?.setAttribute("aria-pressed","true");lit=note;
  }
  /** Settle after every change of the keys: the newest one held sounds. */
  function changed(_attack=false,_release?:number,cancel?:string,stamp?:number,pressed=false){
    if(done||failed)return;
    const key=[...held.values()].at(-1);
    if(cancel&&pending&&![...held.values()].includes(pending.key))pending=undefined;
    light(key?.note??-1);
    if(key?.device)midiSays(`${nameOf(key.note)} · ${key.device}`,false);
    if(!ready||context.state!=="running"){
      // A tap can end while the engine still loads, or start the sound only by its end. The last one is kept for half a second after it,
      // never an old row of them.
      if(key)pending={key,until:Infinity,up:false};else if(pending&&!pending.up){pending.up=true;pending.until=performance.now()+500;}
      return;
    }
    if(!key){release(stamp);return;}
    if(key.note!==sounding)attack(key,stamp);
    else if(pressed)attack(key,stamp,true);
    else shape(key,stamp);
  }
  function catchUp(){
    if(!ready||context.state!=="running")return;
    const p=pending;pending=undefined;
    if(held.size)changed(true);
    else if(p&&p.up&&performance.now()<p.until){attack(p.key);setTimeout(()=>{if(!held.size)release();},180);light(p.key.note);setTimeout(()=>{if(!held.size)light(-1);},180);}
  }
  function press(id:string,note:number,stamp?:number){
    if(done||failed||!NOTES.includes(note)||held.get(id)?.note===note)return;
    held.delete(id);held.set(id,{note});
    wake();
    changed(true,undefined,undefined,stamp,true);
  }
  function lift(id:string,stamp?:number){if(held.delete(id))changed(false,undefined,undefined,stamp);}
  /** The tongue starts the held note again. */
  function tongue(stamp?:number){const key=[...held.values()].at(-1);if(key&&ready&&context.state==="running")attack(key,stamp,true);}
  /** Every key is let go. What the pedals and wheels of a controller say stays: they are still where they were. */
  function rest(){
    pending=undefined;attach.clear();light(-1);release();
  }

  // --- MIDI -------------------------------------------------------------------------------------------------------------------
  const mine:Desk=desk={
    available(){
      if(done||failed||document.hidden||document.querySelector("dialog[open]"))return false;
      if(context.state==="running")return true;
      midiSays("Press a key on this page once to allow sound.");return false;
    },
    says:midiSays,changed,
    plug(denied){o.midi.textContent=denied?"Try MIDI again":ports?"Disconnect MIDI":"Connect MIDI";},
  };
  const supported=typeof navigator.requestMIDIAccess==="function";
  o.midi.hidden=!supported;mine.plug();
  midiSays(!supported?"This browser has no MIDI. Play with keys or touch.":ports?inputs:"");
  o.midi.onclick=()=>{
    unplugged=!!ports;
    if(!ports){connect();return;}
    ports.dispose();ports=undefined;mine.plug();midiSays("");
  };
  if(supported&&!ports&&!unplugged)void midiPermission().then(p=>{if(!unplugged&&p==="granted")connect();});

  // --- Keys on the page -------------------------------------------------------------------------------------------------------
  /** Fingers that hold a key while the arrows move the keys away under them. Each keeps its note until it is lifted. */
  const fixed=new Set<string>();
  o.keys.onscroll=()=>{for(const id of held.keys())if(id.startsWith("p"))fixed.add(id);};
  o.keys.replaceChildren();
  let whites=0;
  NOTES.forEach((note,i)=>{
    const b=document.createElement("button"),black=isBlack(note),down=[...valvesOf(note)].sort();
    b.type="button";b.className=black?"black":"white";b.style.setProperty("--at",String(whites));if(!black)whites++;
    b.innerHTML=`<span></span><small></small>`;b.firstElementChild!.textContent=black?"":nameOf(note);b.lastElementChild!.textContent=cap(CODES[i]!);
    b.setAttribute("aria-pressed","false");b.setAttribute("aria-label",`${nameOf(note)}, ${down.length?`valve${down.length>1?"s":""} ${listed(down)}`:"no valve"}`);
    b.dataset.note=String(note);
    b.setAttribute("aria-keyshortcuts",cap(CODES[i]!));
    b.onpointerdown=e=>{if(e.button)return;e.preventDefault();b.setPointerCapture(e.pointerId);fixed.delete("p"+e.pointerId);press("p"+e.pointerId,note,e.timeStamp);};
    b.onpointermove=e=>{
      const id="p"+e.pointerId;if(!held.has(id)||fixed.has(id))return;
      const over=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLElement>("[data-note]");
      if(over&&o.keys.contains(over))press(id,Number(over.dataset.note),e.timeStamp);
    };
    // Where a touch may start sound only when it ends, its end does so.
    b.onpointerup=e=>{wake();lift("p"+e.pointerId,e.timeStamp);};
    b.onpointercancel=b.onlostpointercapture=e=>lift("p"+e.pointerId);
    // A screen reader or a switch presses without a pointer: a short note.
    b.onclick=e=>{if(e.detail===0&&!held.has("focus")){const id="a"+e.timeStamp;press(id,note);setTimeout(()=>lift(id),350);}};
    o.keys.append(b);lights.set(note,b);
  });
  o.keys.style.setProperty("--whites",String(whites));
  /** The letter on a key of the page is the one printed on this keyboard at that place. The names of `CODES` are those of a US one: a
   *  browser that knows better says so now, and in any other the first press does. */
  const letter=(code:string,s:string|undefined)=>{
    const note=NOTES[CODES.indexOf(code)],b=note===undefined?undefined:lights.get(note);
    if(b&&s&&s.trim().length===1){const big=s.toUpperCase(),one=big.length===1?big:s;b.lastElementChild!.textContent=one;b.setAttribute("aria-keyshortcuts",one);}
  };
  void (navigator as Navigator&{keyboard?:Printed}).keyboard?.getLayoutMap?.().then(m=>{for(const c of CODES)letter(c,m.get(c));},()=>{});
  // A long touch or a press with Ctrl would open the browser's menu over the keys, and the end of the press might never be told.
  o.keys.oncontextmenu=e=>e.preventDefault();
  const busy=(e:KeyboardEvent)=>e.ctrlKey||e.altKey||e.metaKey||!!document.querySelector("dialog[open]");
  /** Nothing will tell when the keys that are down now are let go. So they are let go at once. */
  const drop=(stamp:number)=>{let n=0;for(const id of ["focus",...CODES.map(c=>"k"+c)])if(held.delete(id))n++;if(n)changed(false,undefined,undefined,stamp);};
  // An open menu of the Mac takes the keyboard for itself.
  const onMenu=(e:PointerEvent)=>{if(e.target instanceof HTMLSelectElement)drop(e.timeStamp);};
  const onKey=(e:KeyboardEvent)=>{
    const focused=e.target instanceof HTMLElement?e.target.closest<HTMLElement>("[data-note]"):null,push=e.key==="Enter"||e.key===" ";
    if(e.type==="keyup"){
      if(push&&held.has("focus")){e.preventDefault();lift("focus",e.timeStamp);}
      lift("k"+e.code,e.timeStamp);return;
    }
    // Nor does macOS tell of another key that is let go while Command is down.
    if(e.key==="Meta")drop(e.timeStamp);
    if(busy(e))return;
    if(e.key==="Escape"){rest();return;}
    if(push&&focused&&o.keys.contains(focused)){e.preventDefault();if(!e.repeat)press("focus",Number(focused.dataset.note),e.timeStamp);return;}
    // A menu that was just used keeps the focus. Space and the arrows stay its own, and the note keys play.
    if(e.target instanceof HTMLSelectElement&&!CODES.includes(e.code))return;
    if(e.key===" "&&!(e.target instanceof HTMLButtonElement)&&!(e.target instanceof HTMLInputElement&&e.target.type==="checkbox")){
      e.preventDefault();e.stopImmediatePropagation();if(!e.repeat)tongue(e.timeStamp);return;
    }
    const i=CODES.indexOf(e.code);if(i<0)return;
    if(!e.shiftKey&&!e.getModifierState("CapsLock"))letter(e.code,e.key);
    e.preventDefault();if(!e.repeat)press("k"+e.code,NOTES[i]!,e.timeStamp);
  };
  const hidden=()=>{if(document.hidden)rest();};
  const adjust=()=>{if(ready&&!done)shape([...held.values()].at(-1));};
  addEventListener("keydown",onKey,{capture:true});addEventListener("keyup",onKey,{capture:true});addEventListener("blur",rest);addEventListener("pointerdown",onMenu,{capture:true});
  document.addEventListener("visibilitychange",hidden);
  o.breath.addEventListener("input",adjust);o.vibrato.addEventListener("input",adjust);

  // --- The engine ---------------------------------------------------------------------------------------------------------------
  worker.onerror=e=>fail(Error(e.message||"The engine could not start"));
  worker.onmessage=({data}:MessageEvent<FromWind>)=>{
    if(done||failed)return;
    if("failed" in data)fail(Error(data.failed));
    else if("ready" in data){
      const {nodes,places}=placesOf(o.bore,data.ready.places),walls=o.card.match(/^wall /gm)?.length??0;
      take=new LiveTake(places,o.like,walls);ready=true;
      send({watch:{nodes,walls}},[nodes.buffer]);
      greet();
      catchUp();
    }
    else if("seen" in data)take?.add(data.seen);
    else if("played" in data){const {note,frame}=data.played;if(note===undefined)take?.stop(frame);else take?.note(nameOf(note),frame);}
    else if("clock" in data){
      clock=data.clock;asleep=false;
      const {load,gaps,queue_ms}=clock;
      // Nothing is claimed before the first blocks are timed. A screen reader would read every change of the status line aloud, and this
      // changes while a note sounds: it has a place of its own.
      if(load>1)o.load.textContent="· this device is too slow to play without gaps";
      else if(load>.01)o.load.textContent=`· solves ${(1/load).toFixed(1)}× faster than it sounds${gaps?` · ${gaps} ${gaps===1?"gap":"gaps"}, now ${queue_ms.toFixed(0)} ms ahead`:""}`;
    }else if("asleep" in data)asleep=true;
  };
  context.onstatechange=()=>{if(done||failed)return;if(ready)greet();if(context.state==="running")catchUp();else rest();};
  for(const code of o.keysDown){const i=CODES.indexOf(code);if(i>=0)press("k"+code,NOTES[i]!);}

  function close(keepKeys=false){
    done=!keepKeys;light(-1);clearInterval(looking);
    // Another trumpet may have the keys already.
    if(desk===mine){desk=undefined;attach.clear();o.midi.onclick=o.keys.onscroll=null;}
    removeEventListener("keydown",onKey,{capture:true});removeEventListener("keyup",onKey,{capture:true});removeEventListener("blur",rest);removeEventListener("pointerdown",onMenu,{capture:true});
    document.removeEventListener("visibilitychange",hidden);
    o.breath.removeEventListener("input",adjust);o.vibrato.removeEventListener("input",adjust);
    for(const b of lights.values())b.disabled=true;
    sink?.dispose();worker.terminate();context.onstatechange=null;
    if(context.state!=="closed")void context.close();
  }

  try{
    void context.resume().catch(()=>{});
    const engine={module:o.module,card:o.card,linear:o.linear};
    let start=()=>{};
    o.signal.addEventListener("abort",()=>close(),{once:true});
    const made=mayShare()?createRingSink(context,inlet).then(s=>{sink=s;start=()=>send({start:{...engine,sink:s.memory}});}):
      createLiveSink(context,{channels:1,destination:inlet,levelEveryQuanta:2}).then(s=>{sink=s;start=()=>{const port=s.createProducerPort();send({start:{...engine,sink:port}},[port]);};});
    await Promise.all([sit(o.seat),made]);
    if(done){sink?.dispose();throw Error("Closed");}
    start();
  }catch(e){fail(e);throw e;}

  return{
    get take(){return take;},get failed(){return failed;},
    /** Whether anything moves. */
    get moving(){return ready&&!asleep&&frozen<0;},
    get frozen(){return frozen>=0;},
    /** Engine frame that is heard now, or the one held still. */
    get frame(){
      if(!take)return 0;
      // An engine at rest has no clock: everything it has solved has been heard.
      const now=asleep?take.end-1:clock.frame+(context.currentTime-clock.time-(context.outputLatency||0))*RATE;
      return frozen>=0?frozen:Math.max(0,Math.min(take.end-1,now));
    },
    /** Hold the picture still at an engine frame that is still kept. The next note lets it run again. */
    freeze(frame:number){if(!take)return;take.hold();frozen=Math.max(take.oldest,Math.min(take.end-1,Math.round(frame)));},
    get oldest(){return take?.oldest??0;},
    thaw,
    /** The seat that is heard. It stays when the answer of the next one does not load. */
    get seat(){return seat;},
    sit,rest,tongue,
  };
}
