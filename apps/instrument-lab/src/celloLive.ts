import "./celloLive.css";
import { listenToMidi } from "./live/midiPorts.ts";
import { midiPermission } from "./live/midiInput.ts";
import { playAsMusic } from "./live/liveAudio";
import { LineError, onLine, program } from "./insist";
import { CelloKeys, reach, pitchName as note, type Request, type Bow } from "./celloLiveKeys";
import { instruments, connect, opening } from "./celloLiveAudio";
import type { liveStage } from "./celloLiveStage";
import type { Layer } from "./celloHands";

const $=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const pressed=(b:HTMLElement,on:boolean)=>b.setAttribute("aria-pressed",String(on));
const enable=$("enable"),play=$("play"),board=$("board"),status=$("status");
const model=$<HTMLCanvasElement>("model");
const bow:Bow={speed:.40,force:1,vibrato:.35,station:59,finger:1,articulation:"auto",rate:9};
let body=instruments.wood;
const tuning=body.tuning.slice();
let stage:Awaited<ReturnType<typeof liveStage>>|undefined;
let view="body";
let layer:Layer="skin", thumb=false, undrawn=false;
let ctx:AudioContext|undefined, player:Awaited<ReturnType<typeof connect>>|undefined;
let session:AbortController|undefined, midi:ReturnType<typeof listenToMidi>|undefined;
let phrase=false, loading=false;
let bones:Float64Array|undefined, probes:Float32Array|undefined;
const touches=new Map<number,{token:string;x:number}>();
const heldKeys=new Map<string,string>();
let pendingActivation:string|undefined;
const playing=()=>!!player && ctx?.state==="running";
const keys=new CelloKeys(tuning,bow,update);
const hint="Hold a note or press a letter to play. Slide along a string to bend.";
const codes="Z S X D C V G B H N J M Q 2 W 3 E R 5 T 6 Y 7 U I 9 O 0 P [ = ] ; ' /".split(" ");
const places:Record<string,string>={
  BracketLeft:"[",BracketRight:"]",Equal:"=",Semicolon:";",Quote:"'",Slash:"/",Comma:",",Period:".",
};
// Go by the letter on the key, as the board shows it, on any keyboard. Digits
// may need Shift, and other alphabets have none of the letters: go by the place.
function typed(e:KeyboardEvent){
  const code=e.code||e.key, sign=e.key.toUpperCase();
  return !code.startsWith("Digit") && (codes.includes(sign) || sign==="," || sign===".") ? sign :
    places[code] ?? code.replace(/^(Digit|Key)/,"").toUpperCase();
}
const buttons:HTMLButtonElement[][]=[];
function message(text:string,error=false){
  status.textContent=text;
  status.classList.toggle("error",error);
}
function show(request?:Request){
  for(const row of buttons)for(const b of row)if(b.classList.contains("down")){
    b.classList.remove("down");
    pressed(b,false);
  }
  const notes=[];
  for(const {wire,stop} of request?.voices??[]){
    const b=buttons[wire]![Math.round(stop)]!;
    b.classList.add("down");
    pressed(b,true);
    notes.push(note(tuning[wire]!+Math.round(stop)));
  }
  $("notes").textContent=notes.join(" + ") || (playing() ? "Listening" : "Ready");
}
function example(on:boolean){
  phrase=on;
  pressed(play,on);
  play.textContent=on ? "■   Stop Bach" : "▶   Play Bach";
}
function update(request:Request,stamp:number){
  if(phrase){
    if(!request.voices.length)return;
    example(false);
    message(hint);
  }
  if(playing()){
    player!.gesture(request,stamp);
    show(request);
  }
}
function release(){
  touches.clear();
  heldKeys.clear();
  pendingActivation=undefined;
  example(false);
  keys.clear();
  player?.stop();
  show();
  if(playing())message(hint);
}
function close(){
  session?.abort();
  session=undefined;
  if(ctx)void ctx.close().catch(()=>{});
  ctx=player=undefined;
  loading=false;
  release();
  enable.classList.remove("ready");
  enable.textContent="Enable sound";
  idle();
}
function receive(data:Parameters<typeof connect>[3] extends (e:infer E)=>void ? E : never){
  if(data==="sleep"){
    if(playing())idle(body.samples/body.rate);
    return;
  }
  if(data instanceof Float32Array){
    if(playing()){probes=data;ringUntil=0;refresh();}
  }else if("bones" in data)bones=data.bones;
  else if(phrase){
    const item=opening[data.step];
    if(!item){example(false);show();message(hint);return;}
    const [,wire,key]=item;
    show({voices:[{id:data.step,wire,stop:key-tuning[wire]!,speed:bow.speed,load:bow.force,
      station:bow.station,vibrato:bow.vibrato,articulation:bow.articulation,rate:bow.rate}],solo:true,finger:bow.finger,release:[]});
  }
}
function liftActivation(id:string){
  window.setTimeout(()=>keys.lift(id,performance.now()),350);
}
function ready(){
  enable.classList.add("ready");
  enable.textContent="Sound on";
  if(phrase){
    message("BWV 1010 · Bars 1–2. Play a note to take over.");
    player!.play(bow);
  }else{
    message(hint);
    keys.send(performance.now());
    if(pendingActivation!==undefined){
      liftActivation(pendingActivation);
      pendingActivation=undefined;
    }
  }
}
function paused(){
  release();
  idle();
  enable.classList.remove("ready");
  enable.textContent="Resume sound";
  message("Sound paused. Tap to resume.");
}
const waiting=()=>message("Loading the strings and the hall."+
  (keys.held.size || pendingActivation!==undefined ? " Keep the note held." : ""));
onLine(lost=>{
  if(!loading)return;
  if(lost)message("The connection was lost. Trying again…");
  else waiting();
});
async function start(){
  // Browsers take the lift of a finger for leave to sound, not its touch.
  // What a touch has begun waits for that leave.
  if(loading){ctx?.resume().catch(()=>{});return;}
  if(playing()){if(phrase)ready();return;}
  const current=session??=new AbortController();
  function failed(reason:string){
    if(session!==current)return;
    close();
    // A new upload replaces every file of a page that is still open.
    message(reason.startsWith("Missing ") ? "This page has been updated since. Reload it to go on." :
      reason+". Select Retry sound.",true);
    enable.textContent="Retry sound";
  }
  try{
    loading=true;
    enable.textContent="Starting…";
    waiting();
    if(!ctx){
      playAsMusic();
      ctx=new AudioContext({sampleRate:48000,latencyHint:"interactive"});
      ctx.onstatechange=()=>{
        if(session!==current || !ctx || loading || !player)return;
        if(ctx.state!=="running")paused();
        else if(!enable.classList.contains("ready"))ready();
      };
    }
    // Start inside the activation event. While coefficients load, keep
    // only the current held state, never replay a backlog of attacks.
    const resumed=ctx.resume();
    const [unit]=await Promise.all([
      player??connect(ctx,body,current.signal,receive,()=>failed("Instrument stopped"),share=>{
        if(session===current && loading)enable.textContent="Loading "+Math.min(99,Math.round(100*share))+" %";
      }),resumed,
    ]);
    if(session!==current)return;
    player=unit;
    loading=false;
    if(ctx.state==="running")ready();
    else paused();
  }catch(err){
    failed(err instanceof Error ? err.message : "Audio could not start");
  }
}
enable.onclick=()=>{if(!playing())void start();};
play.onclick=()=>{
  const was=phrase;
  release();
  if(!was){example(true);void start();}
};
$("stop").onclick=release;
window.addEventListener("blur",release);
document.addEventListener("visibilitychange",()=>{if(document.hidden)release();});
window.addEventListener("pagehide",()=>{close();disconnect();message(hint);});
window.addEventListener("pointerup",()=>{if(loading)void start();});

function buildBoard(){
  board.replaceChildren();
  $("tuning").textContent=tuning.map(note).join(" ")+" / "+body.modes+" modes";
  for(let wire=3;wire>=0;wire--){
    const row=document.createElement("div");
    row.className="wire";
    row.style.setProperty("--gauge",(2.5-wire*.5)+"px");
    buttons[wire]=[];
    for(let stop=0;stop<=reach;stop++){
      const pitch=tuning[wire]!+stop;
      const b=document.createElement("button");
      b.dataset.wire=String(wire);
      b.dataset.stop=String(stop);
      b.textContent=note(pitch);
      if(b.textContent.includes("♭"))b.className="flat";
      b.setAttribute("aria-label",b.textContent+" on "+note(tuning[wire]!)+" string");
      pressed(b,false);
      if(keys.fingering(pitch)[0]===wire){
        const key=document.createElement("kbd");
        key.textContent=codes[pitch-tuning[0]!]!;
        b.append(key);
      }
      b.onpointerdown=e=>{
        if(e.button!==0)return;
        e.preventDefault();
        const id="pointer/"+e.pointerId;
        b.setPointerCapture(e.pointerId);
        touches.set(e.pointerId,{token:id,x:e.clientX});
        keys.press(id,pitch,e.timeStamp,wire,false,e.pointerType==="pen" ? e.pressure : undefined);
        void start();
      };
      b.onpointermove=e=>{
        const t=touches.get(e.pointerId);
        if(!t)return;
        const first=buttons[wire]![0]!.getBoundingClientRect(),last=buttons[wire]![reach]!.getBoundingClientRect();
        // Keep the pressed pitch when only pen pressure changes, even
        // when the initial contact was near the edge of the button.
        const x=stop+reach*(e.clientX-t.x)/(last.left-first.left);
        keys.slide(t.token,tuning[wire]!+Math.max(0,Math.min(reach,x)),e.timeStamp,
          e.pointerType==="pen" ? e.pressure : undefined);
      };
      b.onpointerup=b.onpointercancel=b.onlostpointercapture=(e:PointerEvent)=>{
        const t=touches.get(e.pointerId);
        if(!t)return;
        touches.delete(e.pointerId);
        keys.lift(t.token,e.timeStamp,e.type!=="pointerup");
      };
      // Assistive activation has no matching pointer or key release.
      b.onclick=e=>{
        if(e.detail!==0 || [...heldKeys.values()].includes(b.id))return;
        const id="activate/"+e.timeStamp;
        // The first download can take longer than the whole note.
        // Keep just the newest activation until audio is running.
        if(pendingActivation!==undefined)keys.lift(pendingActivation,e.timeStamp);
        keys.press(id,pitch,e.timeStamp,wire);
        if(playing())liftActivation(id);
        else pendingActivation=id;
        void start();
      };
      b.id="s"+wire+"-"+stop;
      buttons[wire]!.push(b);
      row.append(b);
    }
    board.append(row);
  }
}
board.oncontextmenu=e=>e.preventDefault();
window.addEventListener("keydown",e=>{
  if(e.key==="Escape"){release();return;}
  if(e.key==="Meta")liftKeys();
  if(e.ctrlKey||e.metaKey||e.altKey||e.isComposing)return;
  const name=typed(e);
  if(name===","||name==="."){
    const at=strokes.findIndex(b=>b.dataset.stroke===bow.articulation);
    if(!e.repeat)strokeKey((at+(name==="." ? 1 : strokes.length-1))%strokes.length);
    return;
  }
  const code=e.code||e.key;
  const b=e.target instanceof HTMLButtonElement && board.contains(e.target) &&
      ["Enter","NumpadEnter","Space"].includes(code) ? e.target : undefined;
  const key=codes.indexOf(name);
  if(!b && key<0)return;
  // Firefox opens its search with ' and /, which gold has no notes for.
  e.preventDefault();
  if(e.repeat||heldKeys.has(code)||(!b && key>tuning[3]!+reach-tuning[0]!))return;
  heldKeys.set(code,b?.id??"");
  const wire=b ? Number(b.dataset.wire) : undefined;
  const pitch=b ? tuning[wire!]!+Number(b.dataset.stop) : tuning[0]!+key;
  keys.press("key/"+code,pitch,e.timeStamp,wire,e.shiftKey);
  void start();
});
// A Mac does not tell of a key lifted while Command is down, and no browser of
// one lifted while its menu is open.
function liftKeys(){
  for(const code of heldKeys.keys())keys.lift("key/"+code,performance.now());
  heldKeys.clear();
}
window.addEventListener("contextmenu",liftKeys);
window.addEventListener("keyup",e=>{
  const code=e.code||e.key;
  if(!heldKeys.delete(code))return;
  e.preventDefault();
  keys.lift("key/"+code,e.timeStamp);
});

function choose(name:string,change:(value:string)=>void){
  const group=document.querySelectorAll<HTMLButtonElement>("[data-"+name+"]");
  for(const b of group)b.onclick=()=>{
    for(const tab of group)pressed(tab,b===tab);
    change(b.dataset[name]!);
  };
}
choose("kind",kind=>{
  const next=kind==="gold" ? instruments.gold : instruments.wood;
  if(next===body)return;
  const active=!!ctx;
  close();
  body=next;
  tuning.splice(0,4,...body.tuning);
  stage?.finish(body===instruments.gold,body.radii);
  buildBoard();
  loadMeters();
  message(hint);
  if(active)void start();
});
choose("solo",mode=>{keys.solo=mode==="yes";keys.send(performance.now());});
choose("stroke",mode=>{
  bow.articulation=mode as Bow["articulation"];
  $("control-rate").parentElement!.hidden=mode!=="tremolo";
  $("stroke-hint").textContent=document.querySelector<HTMLButtonElement>("[data-stroke='"+mode+"']")!.title;
  if(phrase)player?.adjust(bow);
});
// The keys below the lowest string choose a stroke, as the keyboards of
// sampled instruments do, in the order of the buttons.
const strokes=[...document.querySelectorAll<HTMLButtonElement>("[data-stroke]")];
const strokeKeys=strokes.map((b,i)=>{
  const key=document.createElement("kbd");
  key.textContent=note(tuning[0]!-12+i);
  key.hidden=true;
  b.append(key);
  return key;
});
function strokeKey(i:number){
  const b=strokes[i];
  b?.click();
  return b?.firstChild!.textContent!;
}
choose("view",name=>{
  if(undrawn)void draw();
  view=name;
  thumb=false;
  pressed($("thumb"),false);
  $("layers").hidden=name!=="fingers" && name!=="grip";
  stage?.view(name);
});
choose("layer",mode=>{
  layer=mode as Layer;
  stage?.layer(layer);
});
$("thumb").onclick=()=>{
  thumb=!thumb;
  pressed($("thumb"),thumb);
  stage?.view(view,thumb);
};

for(const [id,label,min,max,step,unit] of [
  ["speed","Draw",0,.6,.01," m/s"],["force","Bow weight",.5,1.5,.01,"×"],
  ["station","From bridge",43,88,1," mm"],["vibrato","Vibrato",0,1,.01,"%"],
  ["finger","Finger effort",.2,2,.01," N"],["rate","Tremolo",5,13,.5,"/s"]
] as const){
  const row=document.createElement("label"),slider=document.createElement("input");
  const output=document.createElement("output");
  row.textContent=label;
  row.hidden=id==="rate";
  Object.assign(slider,{id:"control-"+id,type:"range",min,max,step,value:bow[id]});
  output.htmlFor.add(slider.id);
  const read=()=>{
    bow[id]=slider.valueAsNumber;
    output.value=(unit==="%" ? Math.round(100*bow[id]) : bow[id].toFixed(unit===" mm" ? 0 : id==="rate" ? 1 : 2))+unit;
  };
  slider.oninput=e=>{
    read();
    if(phrase)player?.adjust(bow);
    else keys.send(e.timeStamp);
  };
  read();
  row.append(slider,output);
  $("sliders").append(row);
}

const connectButton=$("connect");
let permissionCheck=0;
// Every note names its device. That is for the eye alone.
function device(text:string,live:"off"|"polite"){
  const line=$("devices");
  line.setAttribute("aria-live",live);
  if(line.textContent!==text)line.textContent=text;
}
function report(text:string,fail=false){
  device(text,"polite");
  if(fail){midi?.dispose();midi=undefined;}
  pressed(connectButton,!!midi);
  connectButton.textContent=midi ? "Disconnect MIDI" : "Connect MIDI";
  for(const key of strokeKeys)key.hidden=!midi;
}
function disconnect(){
  permissionCheck++;
  midi?.dispose();
  midi=undefined;
  report("MIDI 1.0 and MPE");
}
function listen(){
  permissionCheck++;
  // Another page may be playing the same keyboard while this one is hidden.
  midi=listenToMidi((id,name)=>keys.input(id,name,()=>!document.hidden && (playing() || loading),
    text=>{if(!document.hidden)device(text,"off");},strokeKey),report);
  pressed(connectButton,true);
  connectButton.textContent="Disconnect MIDI";
}
connectButton.onclick=()=>{
  if(midi)disconnect();
  else{listen();if(!playing())void start();}
};
function auto(){
  const check=++permissionCheck;
  if(typeof navigator.requestMIDIAccess!=="function"){
    connectButton.hidden=true;
    report("No Web MIDI here. Use keys or touch.");
  }else void midiPermission().then(state=>{
    if(check===permissionCheck && state==="granted" && !midi)listen();
  });
}
auto();
window.addEventListener("pageshow",e=>{if(e.persisted)auto();});

const trace=$<HTMLCanvasElement>("trace"),joints=$<HTMLCanvasElement>("joints");
const levels=new Uint8Array(1024);
const bars:HTMLElement[]=[],values:HTMLElement[]=[];
let drawing=0,ringUntil=0,ringFrame=0;
function loadMeters(){
  const panel=$("loads");
  panel.replaceChildren();
  bars.length=values.length=0;
  for(const key of tuning){
    const name=document.createElement("span");
    name.textContent=note(key);
    panel.append(name);
    for(let i=0;i<2;i++){
      const track=document.createElement("i"),fill=document.createElement("b");
      bars.push(fill);
      track.append(fill);
      panel.append(track);
    }
    const value=document.createElement("span");
    values.push(value);
    panel.append(value);
  }
  refresh();
}
function paper(canvas:HTMLCanvasElement){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  const ratio=Math.min(2,devicePixelRatio);
  if(canvas.width!==Math.round(ratio*w) || canvas.height!==Math.round(ratio*h)){
    canvas.width=Math.round(ratio*w);
    canvas.height=Math.round(ratio*h);
  }
  const c=canvas.getContext("2d")!;
  c.setTransform(ratio,0,0,ratio,0,0);
  c.clearRect(0,0,w,h);
  return {c,w,h};
}
function spectrum(){
  if(ringFrame){cancelAnimationFrame(ringFrame);ringFrame=0;}
  const {c,w,h}=paper(trace);
  c.fillStyle="#344846";
  c.fillRect(0,h-2,w,1);
  if(!player || !ctx || !playing())return;
  // A passive receiver can keep ringing after the moving strings rest.
  // Continue reading the real microphone without redrawing the model.
  if(!probes){
    if(ctx.currentTime>=ringUntil)return;
    ringFrame=requestAnimationFrame(spectrum);
  }
  player.analyser.getByteFrequencyData(levels);
  c.fillStyle="#79e3ca";
  const count=Math.round(4000*player.analyser.fftSize/body.rate);
  for(let i=1;i<count;i+=2){
    const high=(h-2)*Math.max(levels[i]!,levels[i+1]!)/255;
    c.fillRect(w*i/count,h-2-high,Math.max(1,2*w/count-.7),high);
  }
}
function fingers(){
  const {c,w,h}=paper(joints);
  c.textAlign="center";
  c.font='11px "JetBrains Mono",monospace';
  const scale=Math.min(w/320,h/88);
  for(let i=0;i<4;i++){
    const x=w*(i+.5)/4,k=36+10*i;
    c.fillStyle="#afbfbb";
    c.fillText(["Index","Middle","Ring","Little"][i]!,x,11);
    if(!probes || !bones){c.fillText("—",x,h*.55);continue;}
    const force=probes[k+6]!;
    let u=x-28*scale,v=h*.45,q=0;
    c.strokeStyle=force>.05 ? "#ffbf72" : "#7d8886";
    c.lineWidth=4*scale;
    c.lineCap="round";
    for(let j=0;j<3;j++){
      q+=probes[k+2+j]!;
      c.beginPath();
      c.moveTo(u,v);
      u+=bones[3*i+j]!*scale*Math.cos(q);
      v+=bones[3*i+j]!*scale*Math.sin(q);
      c.lineTo(u,v);
      c.stroke();
      c.fillStyle=j===2 && force>.05 ? "#79e3ca" : "#eee3cf";
      c.beginPath();
      c.arc(u,v,(j===2 ? 4.5 : 2.5)*scale,0,2*Math.PI);
      c.fill();
    }
    c.fillText(force.toFixed(2)+" N",x,h-3);
  }
}
function idle(tail=0){
  ringUntil=ctx && tail ? ctx.currentTime+tail : 0;
  probes=undefined;
  refresh();
}
let plucking=false,strongest=0;
function refresh(){
  // Queue the pose on the same animation tick as the meters. The audio
  // thread may deliver several packets before that tick. Show the latest.
  stage?.update(probes);
  if(drawing)return;
  drawing=requestAnimationFrame(()=>{
    drawing=0;
    const p=probes;
    let total=0,heat=0,pluck=0;
    for(let i=0;i<4;i++){
      let load=0;
      const finger=p ? Math.hypot(p[160+6*i]!,p[161+6*i]!) : 0;
      pluck=Math.max(pluck,finger);
      for(let j=2*i;j<2*i+2;j++){
        const f=p?.[76+j]??0;
        load+=f;
        bars[j]!.style.transform="scaleX("+Math.min(1,f/3)+")";
      }
      total+=load;
      values[i]!.textContent=load.toFixed(2)+" N";
      heat=Math.max(heat,p?.[7*i+5]??0);
      const stop=p && p[7*i]!>0 ? Math.round(-12*Math.log2(p[7*i]!)) : 0;
      buttons[i]!.forEach((b,j)=>b.classList.toggle("sounding",load+finger>.001 && j===stop));
    }
    $("bearing").textContent=total.toFixed(2)+" N";
    const grip=p??body.idle;
    $("opposing").textContent=grip[96]!.toFixed(2)+" N";
    $("support").textContent=grip[141]!.toFixed(2)+" N";
    $("pressing").textContent=grip[105]!.toFixed(2)+" N";
    $("heat").textContent=heat.toFixed(1)+" K";
    // A pluck can span two packets. Show its strongest pull.
    if(pluck){
      strongest=plucking ? Math.max(strongest,pluck) : pluck;
      $("pluck").textContent=strongest.toFixed(1)+" N";
    }
    plucking=pluck>0;
    $("station").textContent=p ? (1000*p[4]!).toFixed(1)+" mm" : "—";
    $("draw").textContent=(p?.[1]??0).toFixed(3)+" m/s";
    fingers();
    spectrum();
  });
}

buildBoard();
loadMeters();
window.addEventListener("resize",refresh);
async function draw(){
  const line=$("picture");
  undrawn=false;
  line.textContent="Building the cello…";
  try{
    const {liveStage}=await program(()=>import("./celloLiveStage"));
    const next=await liveStage(model,instruments.wood);
    stage=next;
    next.finish(body===instruments.gold,body.radii);
    next.view(view,thumb);
    next.layer(layer);
    next.update(probes);
    line.hidden=true;
  }catch(err){
    undrawn=err instanceof LineError;
    line.textContent=undrawn ? "The picture did not arrive. You can play. Choose a view to try again." :
      "3D unavailable. You can still play.";
    console.warn("Cello view",err);
  }
}
void draw();
