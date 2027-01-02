import "./live.css";
import {liveHand} from "../violinHands";
import {bowGesture,bowStroke,midiPermission,connect} from "../violinMidi";
import type {Expression} from "../live/monophonicMidi";
import {button,byId,pressed,select} from "./score";
import {catalog,clamp,colors,type Frame} from "./replay";
import type {Stage,Look} from "./stage";
import {audioDesk,prepare,rest,setup,phrase} from "./liveAudio";
import {OPEN,LIMIT,name,fingers,place,study,supports,type Stop} from "./fingers";

const starter=button("starter"),midi=button("midi"),answer=button("answer"),glide=button("glide");
const canvas=byId<HTMLCanvasElement>("model"),lanes=byId("lanes"),message=byId("status");
const head=select("head"),stroke=select("stroke"),tissue=select("tissue");
const sliders=["draw","weight","depth","pulse","station"].map(id=>byId<HTMLInputElement>(id));
const read=(i:number)=>sliders[i]!.valueAsNumber;
const pose=new Float32Array(168);
const look:Look={focus:"full",layer:"skin",markers:true,wire:false,mode:-1,gain:1,arrows:false};
let view:"body"|"player"="body",camera:Stage|undefined;
let frame:Frame|undefined,stageId=0,moving=false,probe=false,slide=false,portChange=0;
let arm:ReturnType<typeof liveHand>|undefined,desk:Awaited<typeof setup>|undefined;
let serial=0,demo:ReturnType<typeof study>|undefined,playing:Stop|undefined;
let keyboard:ReturnType<typeof connect>|undefined,expression:Expression|undefined;
function display(id:string,text:string){
  const el=byId(id);
  if(el.textContent!==text)el.textContent=text;
}
function show(){
  stageId=0;
  if(document.hidden||!arm||!desk)return;
  if(probe){
    const row=new Float32Array(10);
    let temp=0,speed=0,pressure=0,biggest=-1;
    for(let i=0;i<4;i++){
      const base=7*i;
      row[2+i]=pose[base]!;
      row[6+i]=pose[base+2]!;
      pressure+=pose[base+2]!;
      if(pose[base+2]!>biggest){
        biggest=pose[base+2]!;
        speed=pose[base+1]!;
      }
      temp=Math.max(temp,pose[base+5]!);
    }
    display("force",(pose[76]!+pose[77]!).toFixed(2)+" N");
    display("speed",speed.toFixed(2)+" m/s");
    display("where",(1000*pose[4]!).toFixed(1)+" mm");
    display("heat",temp.toFixed(1)+" K");
    display("response",pressure>.005?"Hand · "+pressure.toFixed(2)+" N":pose[80]!>0?"Bow in flight":"Strings ringing");
    frame={ms:performance.now(),gesture:arm(pose),distance:pose[4]!,row};
    probe=false;
  }
  if(camera&&frame){
    try{camera.draw(view,desk,look,frame,undefined,moving)}
    catch(e){camera=undefined;unavailable(e)}
  }
}
function refresh(){
  if(!stageId&&!document.hidden)stageId=requestAnimationFrame(show);
}
function unavailable(e:unknown){
  console.warn(e);
  display("loading","3D unavailable · sound and controls still work");
  byId("loading").hidden=false;
}
async function start(){
  catalog.shell="../"+catalog.shell;
  desk=await setup;
  arm=liveHand(desk.hand);
  display("about","The body feeds "+desk.modes+" coupled modes back into four moving spans at 96 kHz. "+
    "The live strings twist against a fixed bridge seat. The offline recital allows the strings to roll in their grooves. "+
    "Eight force outputs radiate through the first "+desk.frames/48000+" seconds of the room’s stereo responses. "+
    "The four bow and finger controls set actions. The readings under the viola come from the solver.");
  const [stage,gesture]=await Promise.all([import("./stage").then(m=>m.stage(canvas,byId("renderer"),desk!,refresh)),rest()]);
  camera=stage;
  if(!frame)frame={ms:0,row:Float32Array.of(0,0,1,1,1,1,0,0,0,0),gesture};
  byId("loading").hidden=true;
  new ResizeObserver(()=>{stage.resize();refresh()}).observe(canvas);
  refresh();
}
const sound=audioDesk({
  state(packet){
    moving=!!packet;
    probe=moving;
    if(packet)pose.set(packet.subarray(0,168));
    else {
      for(const [id,text] of Object.entries({force:"0.00 N",speed:"0.00 m/s",where:"— mm",heat:"0.0 K",response:"Bow at rest"}))
        display(id,text);
    }
    refresh();
  },
  hit(id,index){
    if(!demo||demo.serial!==id)return;
    const note=demo.notes[index];
    if(!note)finish();
    else playing=note.midi?note:undefined;
    light();
  },
  status(state,why){
    if(state==="error")cancel();
    starter.disabled=state==="ready"||state==="opening";
    starter.textContent={opening:"Starting…",ready:"Audio on",resume:"Resume audio",error:"Try again"}[state];
    message.textContent={opening:"Preparing the bow and the hall…",ready:"Ready · overlap notes for a slur.",
      resume:"Resume audio to play.",error:why??"Unable to start"}[state];
  }
});
const hand=fingers(sound.send,useMidi=>{
  const rest={level:read(0)/100,pressure:read(1)/100,vibrato:read(2)/100};
  const m=useMidi?expression:undefined;
  const gesture=m?bowGesture(rest,m):undefined;
  const wheel=gesture?.station;
  const station=wheel?clamp(wheel*OPEN_SCALE,.020,.048):read(4)<20?0:read(4)/1000;
  return {type:"controls",...bowStroke(stroke.value,read(3),m),...gesture??rest,station};
});
const OPEN_SCALE=.375/.328;
function finish(){
  demo=undefined;playing=undefined;
  answer.textContent="▷ Try Brahms";
  pressed(answer,false);
}
function cancel(){
  hand.held.clear();
  keyboard?.reset();
  expression=undefined;
  sound.stop();
  finish();light();
}
function options(){
  const labels=[(.13+.47*read(0)/100).toFixed(2)+" m/s",read(1)+"%",read(2)+"%",read(3)+"/s",
    read(4)<20?"Auto":read(4)+" mm"];
  sliders.forEach((s,i)=>{
    s.parentElement!.querySelector("output")!.textContent=labels[i]!;
    s.setAttribute("aria-valuetext",labels[i]!);
  });
  byId("frequency").hidden=stroke.value!=="tremolo";
  sound.send(hand.control());
}
for(const s of sliders)s.oninput=options;
stroke.onchange=options;
button("reset").onclick=()=>{
  for(const s of sliders)s.value=s.defaultValue;
  stroke.selectedIndex=head.selectedIndex=0;
  slide=false;pressed(glide,false);
  lanes.classList.remove("upper");pressed(button("higher"),false);
  options();
};
answer.onclick=()=>{
  const end=!!demo;
  cancel();
  if(end||!sound.enable())return;
  demo=study(phrase,++serial);
  options();sound.send(demo);
  pressed(answer,true);
  answer.textContent="□ Stop phrase";
};
starter.onclick=sound.enable;
button("mute").onclick=cancel;
glide.onclick=()=>{slide=!slide;pressed(glide,slide)};
button("higher").onclick=()=>pressed(button("higher"),lanes.classList.toggle("upper"));
const cameras=Array.from(document.querySelectorAll<HTMLButtonElement>("[data-camera]"));
for(const b of cameras)b.onclick=()=>{
  const focus=b.dataset.camera!;
  view=focus==="body"||focus==="bow"?"body":"player";
  look.focus=focus==="body"?"full":focus;
  tissue.hidden=view==="body";
  for(const other of cameras)pressed(other,other===b);
  camera?.reset();refresh();
};
tissue.onchange=()=>{look.layer=tissue.value as Look["layer"];refresh()};
button("contact").onclick=()=>{look.markers=!look.markers;pressed(button("contact"),look.markers);refresh()};
const [plus,minus,home]=document.querySelectorAll<HTMLButtonElement>("#zoom button");
plus!.onclick=()=>camera?.zoom(.79);
minus!.onclick=()=>camera?.zoom(1/.79);
home!.onclick=()=>camera?.reset();

function press(id:string,m:Stop,pitch?:number,again?:string){
  if(demo){sound.stop();finish()}
  if(!sound.enable())return;
  hand.press(id,m,pitch,again);
  light();
}
function lift(id:string,interrupted=false,releaseFrames=0){
  hand.lift(id,interrupted,releaseFrames);
  light();
}
function startMidi(){
  if(keyboard)return;
  ++portChange;
  midi.textContent="Disconnect MIDI";
  keyboard=connect({
    available:()=>{
      if(!sound.awake())message.textContent="Enable audio before using a MIDI controller.";
      return sound.awake();
    },
    supports,
    outside:(device,note)=>{message.textContent=device+" · "+name(note)+" is outside C3–E♭6."},
    bow(m,_device,change){
      expression=m;
      if(!change&&hand.top()?.id.startsWith("midi/"))sound.send(hand.control());
    },
    press(id,pitch,bend,again){
      const prefer=head.value==="auto"?(again?hand.held.get(again)?.string:undefined):Number(head.value);
      press(id,place(pitch+bend,prefer),pitch,again);
    },
    bend(id,semitones){
      const old=hand.held.get(id);
      if(!old)return;
      const next=place(old.pitch+semitones,old.string);
      if(next.string!==old.string||next.stop!==old.stop){hand.bend(id,next);light()}
    },
    lift
  },(text,denied)=>{
    display("ports","MIDI · "+text);
    if(denied)unplug();
  });
}
function unplug(){
  ++portChange;
  keyboard?.dispose();
  keyboard=undefined;
  midi.textContent="Connect MIDI";
}
midi.onclick=()=>{
  if(keyboard){unplug();display("ports","MIDI disconnected")}
  else{sound.enable();startMidi()}
};
function reconnect(){
  const before=portChange;
  void midiPermission().then(p=>{if(before===portChange&&p==="granted")startMidi()});
}
const keys=["zxcvbnm,./","asdfghjkl;'","qwertyuiop[]","1234567890-="];
const typing=new Map<string,Stop>();
const buttons=new Map<number,HTMLButtonElement>();
const buttonId=(p:Stop)=>100*p.string+Math.round(p.stop);
const letters=["zxcvbnm","asdfghjkl","qwertyuiop",""];
const symbols=[["Comma","Period","Slash"],["Semicolon","Quote"],["BracketLeft","BracketRight"],
  [..."1234567890"].map(s=>"Digit"+s).concat("Minus","Equal")];
function light(){
  const top=playing??hand.top();
  const id=top?buttonId(top):-1;
  const on=new Set(Array.from(hand.held.values(),buttonId));
  for(const [k,b] of buttons){
    if((b.getAttribute("aria-pressed")==="true")!==(k===id))pressed(b,k===id);
    b.classList.toggle("held",on.has(k));
  }
  const key=byId("keyName");
  key.textContent=top?name(OPEN[top.string]!+top.stop):"—";
  key.style.color=top?colors[top.string]!:"";
}
for(let i=3;i>=0;i--){
  const lane=document.createElement("div");
  lane.className="strings";
  lane.style.setProperty("--wire",colors[i]!);
  const codes=[...letters[i]!].map(s=>"Key"+s.toUpperCase()).concat(symbols[i]!);
  for(let j=0;j<=LIMIT;j++){
    const b=document.createElement("button"),stop={string:i,stop:j};
    const note=name(OPEN[i]!+j);
    b.textContent=note;
    b.dataset.string=String(i);b.dataset.stop=String(j);
    pressed(b,false);
    b.setAttribute("aria-label",note+" on the "+name(OPEN[i]!)+" string");
    const key=keys[i]![j];
    if(key){
      typing.set(codes[j]!,stop);
      const hint=document.createElement("kbd");
      hint.textContent=key.toUpperCase();b.append(hint);
    }
    b.onkeydown=e=>{
      if(e.code!=="Enter"&&e.code!=="Space")return;
      e.preventDefault();
      if(!e.repeat)press("focus/"+e.code,stop);
    };
    b.onblur=()=>{for(const id of ["focus/Enter","focus/Space"])if(hand.held.has(id))lift(id,true)};
    buttons.set(buttonId(stop),b);
    lane.append(b);
  }
  lanes.append(lane);
}
function locate(e:PointerEvent):Stop|undefined{
  const b=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLButtonElement>("[data-string]");
  if(!b)return;
  const box=b.getBoundingClientRect(),bias=slide?(e.clientX-box.left)/box.width-.5:0;
  return {string:Number(b.dataset.string),stop:clamp(Number(b.dataset.stop)+bias,0,LIMIT)};
}
const pointer=(e:PointerEvent)=>"touch/"+e.pointerId;
lanes.onpointerdown=e=>{
  if(e.button!==0)return;
  const k=locate(e);
  if(!k)return;
  e.preventDefault();
  lanes.setPointerCapture(e.pointerId);
  press(pointer(e),k);
};
lanes.onpointermove=e=>{
  const id=pointer(e),old=hand.held.get(id);
  if(!old)return;
  const k=locate(e);
  if(k&&(k.string!==old.string||k.stop!==old.stop)){hand.bend(id,k);light()}
};
lanes.onpointerup=e=>lift(pointer(e));
lanes.onpointercancel=lanes.onlostpointercapture=e=>{if(hand.held.has(pointer(e)))lift(pointer(e),true)};
lanes.oncontextmenu=e=>e.preventDefault();
window.addEventListener("keydown",e=>{
  if(e.code==="Escape"){cancel();return}
  if(e.metaKey||e.altKey||e.ctrlKey||e.isComposing)return;
  const k=typing.get(e.code);
  if(k){e.preventDefault();if(!e.repeat)press(e.code,k)}
});
window.addEventListener("keyup",e=>{
  for(const id of [e.code,"focus/"+e.code])if(hand.held.has(id))lift(id);
});
window.addEventListener("blur",cancel);
document.addEventListener("visibilitychange",()=>{if(document.hidden)cancel();else refresh()});
window.addEventListener("pagehide",()=>{cancel();unplug();sound.close()});
window.addEventListener("pageshow",e=>{
  if(e.persisted){starter.disabled=false;starter.textContent="Enable audio";reconnect();refresh()}
});
options();reconnect();
void start().catch(unavailable);
if(!(navigator as Navigator&{connection?:{saveData:boolean}}).connection?.saveData)void prepare().catch(()=>{});
