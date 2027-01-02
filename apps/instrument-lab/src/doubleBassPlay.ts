import {desk,prepare,type Finish,type State} from "./doubleBassLiveAudio";
import {decision,last,plan,tuning,type Technique} from "./doubleBassFingering";
import {frame,movement,names,pitch,readTake,toHand,type Frame,type Take} from "./doubleBassRecital";
import type {Layer} from "./celloHands";
import type {Lens,Stage} from "./doubleBassStage";
import {midiPermission} from "./live/midiInput";
import {listenToMidi} from "./live/midiPorts";
import {monophonicMidi,type Held} from "./live/monophonicMidi";

const id=<T extends HTMLElement=HTMLElement>(name:string)=>document.getElementById(name) as T;
const button=(name:string)=>id<HTMLButtonElement>(name);
const select=(name:string)=>id<HTMLSelectElement>(name);
const slider=(name:string)=>id<HTMLInputElement>(name).valueAsNumber;
const items=(q:string)=>Array.from(document.querySelectorAll<HTMLButtonElement>(q));
const active=(e:HTMLElement,on:boolean)=>e.setAttribute("aria-pressed",String(on));
const enabled=(name:string)=>button(name).getAttribute("aria-pressed")==="true";
function show(name:string,value:string){
  const e=id(name);
  if(e.textContent!==value)e.textContent=value;
}

const starter=button("start"), keyboard=id("keyboard"),held=new Map<string,Held>();
const pointers=new Set<number>(),keys=new Map<number,HTMLButtonElement>();
let material:Finish="wood",body:Take|undefined;
let rig:Stage|undefined,rest:Frame|undefined,lastFrame:Frame|undefined;
let building:Promise<Stage>|undefined;
let engine:State="idle",phrase=""; // name of the active demonstration
let damped=false,waiting=false;
let recording=false,stopAfter=false,played=false;
function record(on:boolean){
  recording=on;
  active(button("record"),on);
  show("record",on?"Finish take":"Record · 60 s");
  button("record").disabled=on&&engine!=="ready";
  for(const b of items("[data-take],#open,#damp"))b.disabled=on;
  button("call").disabled=on&&(engine!=="ready"||damped||played);
}
function markPlayed(){
  if(recording){
    played=true;
    button("call").disabled=true;
  }
}
function save(idName:string,blob:Blob){
  const e=id<HTMLAnchorElement>(idName);
  if(e.href)URL.revokeObjectURL(e.href);
  e.href=URL.createObjectURL(blob);
  e.hidden=false;
}
let previous:ReturnType<typeof plan>,octave=0;
const nameOf=(n:number)=>pitch(Math.round(n));

function technique():Technique{
  return {
    kind:Number(select("stroke").value),pairs:enabled("pair"),glide:enabled("slide"),
    bow:slider("bow")*.001,weight:slider("weight")*.01,station:slider("station")*.001,
    vibrato:slider("vibrato")*.01,hz:slider("hz"),rate:slider("rate")
  };
}

function settings(){
  for(const [key,text] of Object.entries({
    bow:slider("bow")+" mm/s",weight:slider("weight")+"%",station:slider("station")+" mm",
    vibrato:slider("vibrato")+"%",hz:slider("hz").toFixed(1)+" Hz",rate:slider("rate").toFixed(1)+" /s"
  })){
    const value=document.querySelector('output[for="'+key+'"]')!;
    value.textContent=text;
    id(key).setAttribute("aria-valuetext",text);
  }
}
settings();

const rows=names.map(name=>{
  const cell=document.createElement("div"),amount=document.createElement("b");
  cell.append(name,amount,document.createElement("i"));
  id("loads").append(cell);
  return {cell,amount};
});
function gauges(f?:Frame){
  let heat=0,weight=0,passing=0;
  rows.forEach(({cell,amount},i)=>{
    const k=i*16,m=f?.meter;
    const normal=m?m[k]!+m[k+1]!:0;
    const touch=m?Math.hypot(m[k+6]!,m[k+7]!):0;
    heat=Math.max(heat,m?.[k+10]??0);
    weight+=normal;
    passing+=touch;
    const load=normal+touch;
    amount.textContent=load.toFixed(2)+" N";
    cell.style.setProperty("--load",Math.min(100,load*10)+"%");
  });
  const j=(f?.primary??0)*16;
  show("speed",f?Math.round(1000*f.meter[j+13]!)+" mm/s":"0 mm/s");
  show("point",f?(1000*f.meter[j+12]!).toFixed(1)+" mm":"— mm");
  show("heat",heat.toFixed(1)+" K");
  show("touch",passing>0?"Fingertip":weight>0?"Hair on string":f?"Free":"At rest");
}

function draw(packet?:Float32Array){
  if(!packet){
    lastFrame=undefined;
    gauges();
    if(rest)rig?.move(rest,false);
    return;
  }
  if(engine!=="ready")return;
  const meter=packet.subarray(156,236),pose=packet.subarray(0,156);
  let primary=Math.min(3,Math.max(0,Math.round(pose[5]!))),largest=0;
  for(let i=0;i<4;i++){
    const k=i*16,strength=meter[k]!+meter[k+1]!+Math.hypot(meter[k+6]!,meter[k+7]!);
    if(strength>largest){primary=i;largest=strength;}
  }
  const bits=packet[236]!,time=packet[237]!/48000;
  const f:Frame={time,pose,meter,bits,primary,hand:toHand(pose,meter),transfer:packet[239]!,
    page:0,step:0,edges:Uint16Array.of(bits),record:packet.subarray(0,236)};
  lastFrame=f;
  rig?.move(f,true);
  gauges(f);
  if(phrase){
    const call=phrase==="call";
    const note=call?body?.notes.find(([a,b])=>time>=a&&time<b):undefined;
    const down=note?.[4].map(([i,n])=>tuning[i]!+n)??(!call&&time<.35?[28]:[]);
    highlight(down);
    show("lead",down.length?down.map(nameOf).join(" + "):"Listen to the decay");
  }
}

function lens(next:Lens){
  rig?.view(next);
  for(const e of items("[data-lens]"))active(e,e.dataset.lens===next);
}
function tissue(){
  const layer=select("tissue").value;
  rig?.setCast(layer!=="off",layer==="off"?"skin":layer as Layer);
}
function unavailable(e:unknown){
  console.warn("Instrument view",e);
  show("notice","3D unavailable · keys and sound still work");
  id("notice").hidden=false;
}
const take=(key:Finish)=>readTake(key).then(async t=>{
  await movement(t,0);
  const still=frame(t,0);
  if(!still)throw Error("No rest pose");
  return {body:t,still};
});
let revision=0;
async function choose(key:Finish){
  const rev=++revision;
  material=key;
  for(const e of items("[data-take]"))active(e,e.dataset.take===key);
  show("notice","Carving the bass…");
  id("notice").hidden=false;
  void prepare(key).then(({s})=>{
    if(rev!==revision)return;
    show("method","Every attack sets the same "+s.modes.toLocaleString("en-US")+" coupled modes in motion as the recital. Two contacts per string run at 96 kHz. The bow and hand pictures follow the live forces. The eight bridge forces drive "+(s.frames/48000)+" seconds of the front pair’s pressure responses. Each path leaves under three parts per million of squared impulse energy outside that window. The live player lets the strings settle for up to 12 seconds. The recital keeps integrating through every rest.");
  },()=>{if(rev===revision)show("method","Start sound to retry loading the instrument.");});
  const [stage,selected]=await Promise.all([import("./doubleBassStage"),take(key)]);
  if(rev!==revision)return;
  body=selected.body;
  rest=selected.still;
  // The recital only provides a resting pose and the labels for the call.
  // Live gestures have their own clock, unrelated to the 590-second score.
  const view={...body,notes:[],free:[]};
  building??=stage.stage(id<HTMLCanvasElement>("stage"),id("renderer"),view,rest,unavailable)
    .catch(e=>{building=undefined;throw e;});
  rig=await building;
  if(rev!==revision)return;
  rig.material(view);
  tissue();
  lens((items("[data-lens][aria-pressed=true]")[0]?.dataset.lens??"body") as Lens);
  rig.move(lastFrame??rest,!!lastFrame);
  id("notice").hidden=true;
}
for(const e of items("[data-lens]"))e.onclick=()=>lens(e.dataset.lens as Lens);
button("home").onclick=()=>lens(rig?.lens??"body");
button("in").onclick=()=>rig?.zoom(.8);
button("out").onclick=()=>rig?.zoom(1.25);
select("tissue").onchange=tissue;
gauges();

function highlight(notes=Array.from(held.values(),k=>k.note)){
  for(const [n,e] of keys){
    const down=notes.includes(n);
    if((e.getAttribute("aria-pressed")==="true")!==down)active(e,down);
  }
}
function demo(next=""){
  phrase=next;
  for(const e of items(".examples button"))active(e,e.id===next);
  if(!next){
    highlight();
    show("lead","Open strings");
    show("mode","Front row · stereo");
  }else{
    show("mode",next==="call"?"I · Emptiness":"Open E · "+(next==="open"?"4 seconds":"160 ms"));
    show("lead","Preparing the player");
  }
}

function update(pressed=false,release?:number,cancel=false,time?:number){
  if(phrase){
    if(!held.size)return;
    demo();
    waiting=false;
  }
  const t=technique(),p=plan(held,t,previous);
  highlight();
  show("device",p?.lead.device??"");
  show("lead",p?p.strings.map(([i,n])=>nameOf(tuning[i]!+n)).join(" + "):"Open strings");
  show("mode",p?p.strings.map(([i])=>names[i]).join(" + ")+" · "+(p.kind===7?"Pizzicato":"Arco"):"Front row · stereo");
  if(engine!=="ready")return;
  if(p)markPlayed();
  if(previous||p)sound.send(decision(p,previous,t,pressed,release,cancel),time);
  previous=p;
}

function releaseAll(){
  pointers.clear();
  listen.clear();
  previous=undefined;
  demo();
  waiting=false;
  show("device","");
  sound.send({type:"panic"});
}

const sound=desk({
  sample:draw,
  ended:()=>demo(),
  saved(audio,controls,duration){
    save("wav",audio);
    save("log",controls);
    show("wav",duration.toFixed(1)+" s WAV");
    record(false);
    if(stopAfter)stop();
  },
  state(next,message){
    const before=engine;
    engine=next;
    const status=id("state");
    starter.dataset.state=status.dataset.state=next;
    starter.disabled=next==="loading";
    starter.textContent=({idle:"Enable sound",loading:"Preparing…",ready:"Sound on · Stop",failed:"Retry sound",resume:"Resume sound"})[next];
    if(next==="ready"){
      if(recording&&before!==next)record(true);
      status.textContent=damped?"Fingers damp after 160 ms":"Hold a key to draw the bow";
      if(waiting){
        waiting=false;
        sound.send({type:phrase==="call"?"call":"test"});
      }else if(before!==next&&held.size)update(true);
    }else if(next==="loading")status.textContent="Mounting the strings…";
    else{
      if(next==="resume"&&recording)record(true);
      if(next==="failed")record(false);
      releaseAll();
      draw();
      status.textContent=message??(next==="resume"?"Audio paused":"Hold a key to draw the bow");
    }
  }
});

function stop(){
  releaseAll();
  sound.close();
  engine="idle";
  stopAfter=false;
  record(false);
  starter.disabled=false;
  starter.dataset.state=id("state").dataset.state=engine;
  starter.textContent="Enable sound";
  show("state","Hold a key to draw the bow");
}
starter.onclick=()=>{
  if(engine==="ready"&&recording){
    stopAfter=true;
    sound.finish();
  }else if(engine==="ready")stop();
  else sound.start(material,damped);
};
button("record").onclick=()=>{
  if(recording){sound.finish();return;}
  releaseAll();
  stopAfter=false;
  played=false;
  sound.start(material,damped,true,true);
  if(engine==="loading")record(true);
};
for(const e of items("[data-take]")){
  e.onclick=()=>{
    const key=e.dataset.take as Finish;
    if(key===material)return;
    const awake=engine==="ready"||engine==="loading"||engine==="resume";
    stop();
    body=undefined;
    void choose(key).catch(unavailable);
    if(awake)sound.start(key,damped);
  };
}
for(const e of items(".examples button"))e.onclick=()=>{
  const playing=phrase===e.id;
  releaseAll();
  if(playing)return;
  damped=e.id==="damp";
  demo(e.id);
  if(recording){
    markPlayed();
    sound.send({type:"call"});
    return;
  }
  waiting=true;
  sound.start(material,damped,true);
};
button("panic").onclick=releaseAll;
for(const control of items("#pair,#slide"))control.onclick=()=>{
  active(control,!enabled(control.id));
  update();
};
select("stroke").onchange=()=>update();
id("motion").oninput=()=>{settings();update();};

let midi:ReturnType<typeof listenToMidi>|undefined;
const listen=monophonicMidi(held,{
  available(){
    if(engine!=="ready"&&engine!=="loading"){
      show("device","Enable sound before playing MIDI.");
      return false;
    }
    return true;
  },
  supports:n=>n>=tuning[0]!&&n<=last,
  outside:(device,n)=>show("device",device+" · "+pitch(n)+" lies outside E1–B5"),
  changed(_attack,release,cancel,time,pressed){
    update(pressed,release,!!cancel,time);
  },
  cancelZone:true
});
function connect(){
  if(midi)return;
  midi=listenToMidi(listen,(label,denied)=>{
    show("ports",label);
    if(denied){
      midi?.dispose();
      midi=undefined;
      button("midi").textContent="Retry MIDI";
    }else button("midi").textContent="Disconnect MIDI";
  });
}
if(typeof navigator.requestMIDIAccess==="function"){
  button("midi").onclick=()=>{
    if(midi){
      midi.dispose();
      midi=undefined;
      show("ports","MIDI disconnected");
      button("midi").textContent="Connect MIDI";
    }else{
      if(engine!=="ready")sound.start(material,damped);
      connect();
    }
  };
  void midiPermission().then(permission=>{if(permission==="granted")connect();});
}else{
  button("midi").hidden=true;
  show("ports","MIDI unavailable here. Use keys or touch.");
}

const letters=["A","S","E","D","R","F","T","G","H","U","J","I","K","L","P",";","[","'","]","\\"];
const punctuation:Record<string,string>={";":"Semicolon","[":"BracketLeft","'":"Quote","]":"BracketRight","\\":"Backslash"};
const codes=letters.map(c=>punctuation[c]??"Key"+c);
function press(token:string,n:number,time:number){
  if(held.get(token)?.note===n)return;
  held.delete(token);
  // Give a typing finger the same neutral controls as velocity 64.
  // A different key underneath may still receive MPE pressure or lift.
  held.set(token,{note:n,read:()=>({velocity:64/127,modulation:0,pressure:0,bend:0,
    timbre:0,soft:0,expression:1})});
  if(engine!=="loading"&&engine!=="ready")sound.start(material,damped);
  update(true,undefined,false,time);
}
function lift(token:string,time:number){
  if(held.delete(token))update(false,undefined,false,time);
}
function layout(){
  const base=28+octave*12,top=base+letters.length-1;
  const count=letters.filter((_,j)=>!pitch(j+base).match(/[♯♭]/)).length;
  const white=100/count;
  let k=0;
  keys.clear();
  keyboard.replaceChildren();
  letters.forEach((letter,i)=>{
    const n=base+i,key=document.createElement("button"),text=pitch(n);
    const dark=/[♯♭]/.test(text);
    const code=document.createElement("small"),note=document.createElement("b");
    const name=document.createElement("span");
    name.textContent=text.at(-1)!;
    note.append(text.slice(0,-1),name);
    code.textContent=letter;
    key.append(note,code);
    key.className="note"+(dark?" black":"");
    key.setAttribute("aria-label",text);
    key.style.width=(dark?.64:1)*white+"%";
    key.style.left=(k-(dark?.32:0))*white+"%";
    if(!dark)k++;
    active(key,false);
    keys.set(n,key);
    key.dataset.note=String(n);
    key.onpointerdown=e=>{
      if(e.button!==0)return;
      e.preventDefault();
      key.setPointerCapture(e.pointerId);
      pointers.add(e.pointerId);
      press("p"+e.pointerId,n,e.timeStamp);
    };
    key.onpointermove=e=>{
      if(!pointers.has(e.pointerId))return;
      const target=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLButtonElement>(".note");
      if(target)press("p"+e.pointerId,Number(target.dataset.note),e.timeStamp);
    };
    key.onpointerup=key.onpointercancel=key.onlostpointercapture=e=>{
      if(pointers.delete(e.pointerId))lift("p"+e.pointerId,e.timeStamp);
    };
    key.oncontextmenu=e=>e.preventDefault();
    key.onclick=e=>{
      if(e.detail!==0)return;
      const clickId="activate"+(++pressId);
      press(clickId,n,e.timeStamp);
      window.setTimeout(()=>lift(clickId,performance.now()),380);
    };
    keyboard.append(key);
  });
  show("range",pitch(base)+" – "+pitch(top));
  button("lower").disabled=octave===0;
  button("higher").disabled=top===last;
  highlight();
}
let pressId=0;
function shift(delta:number){
  const next=octave+delta;
  if(next<0||next>3)return;
  for(const pointer of pointers)held.delete("p"+pointer);
  pointers.clear();
  octave=next;
  layout();
  update();
}
button("lower").onclick=()=>shift(-1);
button("higher").onclick=()=>shift(1);
layout();

window.addEventListener("keydown",e=>{
  if(e.ctrlKey||e.altKey||e.metaKey)return;
  const target=e.target as HTMLElement;
  if(e.code==="Escape"){
    if(!e.repeat)releaseAll();
    return;
  }
  const activation=["Space","Enter","NumpadEnter"].includes(e.code);
  if(!activation&&target.matches("textarea,[contenteditable=true]"))return;
  const i=codes.indexOf(e.code);
  const n=activation?Number(target.closest<HTMLElement>(".note")?.dataset.note):i>=0?28+12*octave+i:0;
  const move=e.code==="KeyZ"?-1:e.code==="KeyX"?1:0;
  if(!n&&!move)return;
  e.preventDefault();
  if(e.repeat)return;
  if(move)shift(move);
  else press("k"+e.code,n,e.timeStamp);
});
window.addEventListener("keyup",e=>{
  const token="k"+e.code;
  if(held.has(token)){e.preventDefault();lift(token,e.timeStamp);}
});
window.addEventListener("blur",releaseAll);
document.addEventListener("visibilitychange",()=>{if(document.hidden)releaseAll();});
window.addEventListener("pagehide",()=>{stop();midi?.dispose();midi=undefined;});
window.addEventListener("pageshow",e=>{
  if(!e.persisted||button("midi").hidden)return;
  show("ports","Keys and touch are available.");
  button("midi").textContent="Connect MIDI";
  void midiPermission().then(permission=>{if(permission==="granted")connect();});
});
void choose(material).catch(unavailable);
