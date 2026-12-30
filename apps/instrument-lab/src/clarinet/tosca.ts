import "./tosca.css";
import { keyboard, type Rehearsal } from "./toscaLive";
import { oral, perimeter, probes, travel } from "./toscaLive.worklet.js";
import alloyUrl from "./wind-alloy.wasm?url";
import playerUrl from "./wind-grip.wasm?url&no-inline";
import { NODES, WIDTH, STRIDE, RATE, LIP, readGeometry, type Geometry } from "./engine";
import type { stage, Surface } from "./toscaStage";
import { microscopeBench } from "./toscaReed";
import { playAsMusic } from "../live/liveAudio";
import { insistOn, LineError, onLine, program, sha256 } from "../insist";
import { timelineKeys } from "../handling";
import { fingers, laboratory, type Lab, type Data, type Chunk, vent } from "./toscaPhysics";
import { airway, contactHistory, gauges, history, pitch, plot, resonances, soundscape, soundscapeStatus, span, workPlot, workStart, type Frame } from "./toscaPlots";

declare const __TOSCA__: {
  captures:number[];exposure:number;strip:number;
  rehearsal:Rehearsal;
  score:{frame:number;end:number;written:string;concert:string;attack:string;index:number}[];
  frames:number;rate:number;width:number;interval:number;burst:number;starts:number[];takes:Data[];engineHash:string;alloyHash:string;page:number;openingFrames:number;
};
// Vite substitutes the full performance manifest at each use of the define.
const performanceData=__TOSCA__;
const {score,frames,rate,width,interval,burst,starts,takes,engineHash,alloyHash,page,openingFrames}=performanceData;
const duration=frames/rate, rows=Math.ceil(frames/interval);
const get=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const seek=get<HTMLInputElement>("seek"), play=get<HTMLButtonElement>("play"), listener=get<HTMLSelectElement>("mic");
const slow=get<HTMLButtonElement>("slow"), moment=get<HTMLSelectElement>("moment"),phase=get<HTMLInputElement>("phase");
const hold=get<HTMLButtonElement>("hold"), experiment=get<HTMLButtonElement>("vent");
// The options and their status line are hidden while the visitor plays.
const tell=(text:string)=>get(playingLive?"liveStatus":"status").textContent=text;
const frame=window.frameElement as HTMLIFrameElement|null;
const query=new URLSearchParams(location.search),playingLive=query.has("play");
let releaseKeys:(()=>void)|undefined,liveRow:Float32Array|undefined,blowing=false;
const link=get<HTMLAnchorElement>("performLive");
if(playingLive){
  document.body.classList.add("playingLive");
  get("studio").hidden=false;
  link.textContent="← Back to the performance";
  document.title="Play the clarinet · FrankenSim";
  document.querySelector("h1")!.textContent="Play the clarinet";
  document.querySelector(".eyebrow")!.textContent="Tosca  /  Live instrument";
}
link.href=(playingLive?"?":"?play")+(query.has("embed")?"&embed":"");
const press=(b:HTMLElement,value:boolean)=>b.setAttribute("aria-pressed",String(value));
const time=(seconds:number)=>Math.floor(seconds/60)+":"+String(Math.floor(seconds%60)).padStart(2,"0");
const views=["body","keys","tip","section","flow","wave","response","spectrum","player","work"];
const moments=["Opening","The break","High A","Reattack","Soft entry","Last note"];
const initialControls=document.querySelectorAll<HTMLButtonElement|HTMLSelectElement|HTMLInputElement>(
  "#mic, [data-air], [data-view], #home, #loop, #seek, #prev, #next, #blade, #bar");
initialControls.forEach(control=>control.disabled=true);
const mark=(n:string)=>n.replace("#","♯").replace("b","♭");
moment.disabled=true;
if(frame && new URLSearchParams(location.search).has("embed")){
  document.body.classList.add("embed");
  const main=document.querySelector("main")!;
  new ResizeObserver(()=>{frame.style.height=Math.ceil(main.getBoundingClientRect().height)+"px";}).observe(main);
}

async function load(id:string,signal?:AbortSignal){
  const check=async(bytes:ArrayBuffer)=>{
    if(await sha256(bytes)!==id)throw Error("Pressure data changed");
    return bytes;
  };
  const inline=document.getElementById(id);
  if(!inline)return insistOn("./"+id+".f32",check,signal);
  const raw=atob(inline.textContent!);
  const a=new Uint8Array(raw.length);
  for(let k=0;k<a.length;k++)a[k]=raw.charCodeAt(k);
  return check(a.buffer);
}
// Current, upcoming and recently heard pages. The limits apply across
// every material and microphone, including the moving receiver. A page
// that falls out before it has arrived is no longer downloaded.
function cache<T>(capacity:number) {
  const entries=new Map<string,{value:Promise<T>;line:AbortController}>();
  return (key:string,create:(signal:AbortSignal)=>Promise<T>)=>{
    let entry=entries.get(key);
    if(entry)entries.delete(key);
    else{
      if(entries.size>=capacity){
        const [oldest,{line}]=entries.entries().next().value!;
        entries.delete(oldest);line.abort();
      }
      const line=new AbortController(),made={line,value:create(line.signal)};
      made.value.catch(()=>{if(entries.get(key)===made)entries.delete(key);});
      entry=made;
    }
    entries.set(key,entry);
    return entry.value;
  };
}
async function unpack(id:string,signal?:AbortSignal){
  const input=await load(id,signal);
  const stream=new Blob([input]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Float32Array(await new Response(stream).arrayBuffer());
}
async function probeData(chunk:Chunk,signal:AbortSignal){
  const data=await unpack(chunk.probe,signal);
  let cursor=0;
  const next=(n:number)=>{
    const array=data.subarray(cursor,cursor+n);
    cursor+=n;
    return array;
  };
  const fields:Float32Array[]=[];
  for(let i=chunk.begin;i<chunk.stop;i++)fields[i]=next(width);
  const count=(chunk.to-chunk.from)/STRIDE;
  const action=next(count*5),sweep=next(count*3),power=next(count*4);
  for(const m of chunk.bursts)for(let i=0;i<burst;i++)fields[rows+m*burst+i]=next(width);
  if(cursor!==data.length)throw Error("Incomplete field page");
  let log:Float64Array|undefined;
  const work=()=>log??=contactHistory(power,chunk.work);
  return {fields,action,sweep,work,from:chunk.from};
}
async function listen(c:Chunk,key:string,signal:AbortSignal){
  const names=key==="salon"?["left","right"]:key==="holes"?["broad","bell"]:[key];
  const signals=await Promise.all(names.map(async k=>new Float32Array(await load(c.signals[k]!,signal))));
  const length=c.end-c.start;
  if(signals.some((p,i)=>p.length!==(names[i]==="right"?length:c.to-c.from)))
    throw Error("Incomplete microphone page");
  if(key==="holes"){
    const bell=signals.pop()!;
    for(let j=0;j<bell.length;j++)signals[0]![j]=signals[0]![j]!-bell[j]!;
  }
  const audio=new AudioBuffer({length,numberOfChannels:signals.length,sampleRate:rate});
  for(const [i,p] of signals.entries()){
    const pcm=audio.getChannelData(i),base=i===0?c.start-c.from:0;
    for(let j=0;j<length;j++)pcm[j]=p[j+base]!/20;
  }
  return {audio,signal:signals[0]!};
}
const fields=cache<Awaited<ReturnType<typeof probeData>>>(5);
const sounds=cache<Awaited<ReturnType<typeof listen>>>(5);
const reels=cache<Float32Array>(3);
const bench=microscopeBench({
  config:performanceData, decode:id=>reels(id,signal=>unpack(id,signal)),
  page:async(index,key,f)=>{
    const c=takes[index]!.chunks[pageAt(f)]!;
    const {audio}=await sounds(c.probe+key,signal=>listen(c,key,signal));
    return {audio,start:c.start};
  },
  context:()=>{unlock();frame?.dispatchEvent(new Event("studio-play"));return ctx!;},
});
get("blade").onclick=()=>{
  manual();pause();microscope(false);
  bench.open(profile,takes[air]!.reels,air,mic,Math.round(paused*rate));
};
get("wide").onclick=()=>{
  press(get("wide"),document.body.classList.toggle("panorama"));
  invalidate();
};
const charts=cache<Float32Array>(36);
const pageAt=(f:number)=>f<openingFrames?0:1+Math.floor(f/page);
const numberAt=(seconds:number)=>pageAt(Math.min(frames-1,Math.max(0,Math.round(seconds*rate))));
async function readPage(index:number,key:string,n:number){
  const t=takes[index]!,chunk=t.chunks[n]!,peak=t.peaks[key]!;
  const [probes,sound,chart]=await Promise.all([
    fields(chunk.probe,signal=>probeData(chunk,signal)),
    sounds(chunk.probe+key,signal=>listen(chunk,key,signal)),
    charts(peak,async signal=>new Float32Array(await load(peak,signal)))]);
  return {index,key,n,chunk,probes,sound,chart};
}
type Page=Awaited<ReturnType<typeof readPage>>;
let active:Page,readings:Page["probes"],heard:Page["sound"];
function mount(data:Page){
  active=data;readings=data.probes;heard=data.sound;
  invalidate();
}
const models=cache<{profile:Geometry;lab:Lab}>(6);
let regular:Promise<Lab>,metal:Promise<Lab>|undefined;
const alloy=()=>metal??=laboratory(alloyHash,load,frames,invalidate,alloyUrl)
  .catch(e=>{metal=undefined;throw e;});
function modelFor(t:Data){
  return models(String(t.flags),async()=>{
    const lab=await (t.observer?alloy():regular);
    const profile=lab.geometry(t);
    const digest=await crypto.subtle.digest("SHA-256",profile.layout.slice().buffer);
    const shape=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,"0")).join("");
    if(t.files.layout!==shape)throw Error("Geometry does not match the performance");
    return {lab,profile};
  });
}
let scene:Awaited<ReturnType<typeof stage>>|undefined, lab:Lab, profile:Geometry;
let ctx:AudioContext|undefined,voice:AudioBufferSourceNode|undefined;
let paused=0,slowStart=0,frozen=false,held=false,pending=0,again=false,burstIndex=0;
let air=0,mic="salon",view="body", detail="full", selectedHole=23,station=50,labels=true,part="sum";
let raised=true,tilt=-9,unroll=false,source=true;
let magnify=false,arrows=true;
let hands=true,anatomy=false;
let plane:Surface|undefined;
const waterfall=()=>view==="section" && unroll && frozen && !!scene;
let point={x:.38,y:.5},dirty=true;
let scheduled=false;
function wake(){
  if(!scheduled){scheduled=true;requestAnimationFrame(tick);}
}
function invalidate(){dirty=true;wake();}
const phrases=[0,10.58,17.88,30.9,38.2,45.9,54.5,63,72.1,duration];
const phraseNames=["Dolcissimo","Sostenendo","Ascent","Return","Crescendo","Stentate","Piano","Con slancio","Rallentando"];
const phraseAt=(s:number)=>Math.min(phrases.length-2,phrases.filter(v=>v<=s).length-1);
let loopStart=0,loopEnd=duration;
let speed=1;
let average=1;
let watchFrom=-1,watchClock=0;
function watch(on:boolean){
  watchFrom=on?currentProbe():-1;
  watchClock=performance.now();wake();
  const b=get("watch");
  if(b){b.textContent=on?"Freeze":"Follow 1/200×";press(b,on);}
}
type Segment={data:Page;node:AudioBufferSourceNode;time:number;at:number;until:number};
let live:Segment|undefined,queued:Segment|undefined,stopTime:number|undefined;
let resumeSeek=false,inspectSeek=false,leap=false,seekFrom:number|undefined;
// Follow stays cancellable while the next pressure page is loading.
const advancingProbes=()=>watchFrom>=0 && seekFrom===undefined;
// The controls can change independently while pressure pages are in flight.
// Only air and mic describe the buffers currently audible.
let wantedAir=air,wantedMic=mic;
const guideAction=(playing:boolean)=>playing?"Pause guide":"Resume guide";
function transport(playing:boolean){
  play.setAttribute("aria-label",playing?"Pause":"Play");
  play.querySelector("path")!.setAttribute("d",playing?"M5 4H10V20H5ZM14 4H19V20H14Z":"M6 3L21 12L6 21Z");
  // The new score page may still be loading, so paint() can be suspended.
  const stop=document.getElementById("pauseGuide");
  if(stop)stop.textContent=guideAction(playing);
}
function positionAt(s:Segment,time:number){
  return Math.min(s.until,s.at+Math.max(0,time-s.time)*s.node.playbackRate.value);
}
function now(){
  if(!live||!ctx)return paused;
  const t=ctx.currentTime;
  return positionAt(queued && t>=queued.time?queued:live,t);
}
function disconnect(s:Segment|undefined){
  if(!s)return;
  s.node.onended=null;s.node.stop();s.node.disconnect();
}
function pause(){
  watch(false);
  paused=now();
  // The audio clock may have crossed a page or a repeat before either
  // paint() or the old source's ended event has installed its probes.
  if(queued && active!==queued.data && queued.data.n===numberAt(paused))mount(queued.data);
  resumeSeek=leap=false;
  disconnect(live);disconnect(queued);
  live=queued=voice=undefined;
  transport(false);
  invalidate();
}
// An optional listening aid for the spectrogram. One continuous filter
// across page joins. Disconnected completely on leaving this view.
let band:BiquadFilterNode|undefined, centre=900;
function isolate(on:boolean){
  if(on && !band){
    unlock();
    band=ctx!.createBiquadFilter();band.type="bandpass";
    band.frequency.value=centre;band.Q.value=6;
    band.connect(ctx!.destination);
  }else if(!on && band){
    band.disconnect();band=undefined;
  }else return;
  for(const s of [live,queued])if(s){
    s.node.disconnect();s.node.connect(band??ctx!.destination);
  }
  invalidate();
}
function segment(data:Page,at:number,time:number){
  const node=ctx!.createBufferSource();
  const until=Math.min(data.chunk.end/rate,stopTime??(again?loopEnd:duration));
  node.buffer=data.sound.audio;
  node.playbackRate.value=speed;
  node.connect(band??ctx!.destination);
  const s:Segment={data,node,time,at,until};
  node.onended=()=>{
    if(live!==s)return;
    node.disconnect();
    if(queued){
      live=queued;queued=undefined;voice=live.node;
      mount(live.data);prepare(live);
    }else{
      const next=following(s);
      pause();
      paused=stopTime?3.72:s.until;
      if(next!==undefined)void move(next,true);
    }
  };
  // Schedule against the audio clock. A late fetch pauses at the seam
  // and resumes at the first unheard sample. Never skip over a slow page.
  const offset=(Math.round(at*rate)-data.chunk.start)/rate;
  if(Math.round(until*rate)===data.chunk.end)node.start(time,offset);
  else node.start(time,offset,(Math.round(until*rate)-Math.round(at*rate))/rate);
  return s;
}
function following(s:Segment){
  if(stopTime && s.until===stopTime)return;
  if(!stopTime && again && s.until===loopEnd)return loopStart;
  if(s.until<duration)return s.until;
}
function segmentEnd(s:Segment){
  return (Math.round(s.time*rate)+Math.round((s.until-s.at)*rate/s.node.playbackRate.value))/rate;
}
function prepare(s:Segment){
  const next=following(s);
  if(next===undefined)return;
  const end=segmentEnd(s);
  // Switching Loop off and back on can leave two reads for the same
  // continuation in flight. Only one may schedule the next source.
  const current=()=>live===s && !queued && following(s)===next;
  void readPage(air,mic,numberAt(next)).then(data=>{
    if(current() && s.node.context.currentTime<end)queued=segment(data,next,end);
  }).catch(e=>{if(current())tell("Next passage unavailable. "+String(e));});
}
function loopPhrase(t:number){
  const i=phraseAt(t);
  loopStart=phrases[i]!;loopEnd=phrases[i+1]!;
}
function setLoop(on:boolean){
  const next=live && following(live);
  again=on;press(get("loop"),on);
  stopTime=undefined;
  if(!live)return;
  if(on){
    loopPhrase(now());
    // The phrase can end inside either of the two scheduled buffers.
    // Keep the note playing right up to the repeat, even during a fetch.
    const tail=live.until>=loopEnd?live:queued;
    if(tail && tail.until>loopEnd){
      tail.until=loopEnd;
      tail.node.stop(segmentEnd(tail));
    }
  }
  // The audio clock can pass the queued start before the old source's
  // ended event reaches the main thread. Keep an audible continuation.
  if(next!==following(live) && (!queued || queued.time>queued.node.context.currentTime)){
    disconnect(queued);
    queued=undefined;
    prepare(live);
  }
}
// One 1/128-second tick is exactly representable in binary and contains
// 375 frames at 48 kHz. Switch the old and new sources on the same frame.
const nextTick=(clock:AudioContext)=>(Math.ceil(clock.currentTime*128)+1)/128;
function handoff(){
  if(!live||!ctx)return;
  const tick=nextTick(ctx);
  // At slow speeds the final half-sample can span several clock frames.
  // Switch on the incoming page when the outgoing offset rounds to its end.
  const ends=(s:Segment)=>Math.round(positionAt(s,tick)*rate)>=Math.round(s.until*rate);
  const prior=queued && ends(live)?queued:live;
  if(ends(prior))return;
  const when=Math.max(tick,prior.time);
  return {data:prior.data,when,at:positionAt(prior,when)};
}
function retire(when:number){
  for(const part of [live,queued])if(part){
    part.node.onended=()=>part.node.disconnect();
    // A later stop() would override an earlier scheduled loop cut.
    if(when<segmentEnd(part))part.node.stop(when);
  }
  live=queued=voice=undefined;
}
function playPage(when:number){
  paused=Math.round(paused*rate)/rate;
  live=segment(active,paused,when);
  voice=live.node;
  prepare(live);wake();
  transport(true);
}
function start(stopAt?:number,when?:number){
  if(!ctx||!heard)return;
  watch(false);
  if(paused>=duration){void move(0,true);return;}
  // A receiver or reed can still be loading even without a seek. Defer
  // a new start, but let an already playing voice reach its switch point.
  if(seekFrom!==undefined || wantedAir!==air || wantedMic!==mic){
    resumeSeek=true;leap=stopAt!==undefined;
    transport(true);invalidate();return;
  }
  if(stopAt!==undefined && paused>=stopAt){
    void move(3.72,false);return;
  }
  if(active.n!==numberAt(paused)){void move(paused,true);return;}
  if(buttonGold.getAttribute("aria-busy")!=="true")status();
  frame?.dispatchEvent(new Event("studio-play"));
  if(again && !stopAt)loopPhrase(paused);
  stopTime=stopAt;
  playPage(when??nextTick(ctx));
}
function microscope(on:boolean){
  if(on && !readings)return;
  if(on){
    manual();
    const t=starts[moment.selectedIndex]!/rate;
    microscope(false);
    void move(t,false,true);
    return;
  }
  if(frozen)paused=(starts[burstIndex]!+phase.valueAsNumber*STRIDE)/rate;
  const showing=waterfall();
  frozen=held=inspectSeek=false;
  if(showing)updateTools();
  hold.textContent="Freeze";
  press(slow,false);hold.hidden=phase.hidden=true;
  slow.textContent="Slow motion";
  get("info").textContent="Follow 30 milliseconds of the performance at 1/200 speed, in silence.";
  invalidate();
}
function jump(t:number){
  const playing=!!voice||resumeSeek;
  microscope(false);
  void move(Math.min(duration,Math.max(0,t)),playing);
}
function unlock(){
  if(!ctx){
    playAsMusic();
    const device=ctx=new AudioContext({sampleRate:rate,latencyHint:"interactive"});
    // A call or an alarm takes the device away and may not give it back.
    device.onstatechange=()=>{
      if(device.state==="running"||!voice)return;
      pause();tell("The sound was interrupted. Press play to go on.");
    };
  }
  void ctx.resume().catch(()=>{pause();tell("Audio was blocked. "+(playingLive?"Play a note":"Press play")+" to retry.");});
}
play.onclick=()=>{
  if(voice||resumeSeek){pause();return;}
  microscope(false);unlock();start();
};
// A drag crosses many pages of 6 MB. The cursor follows the hand and only
// the page where it rests is fetched.
let resting=0;
seek.oninput=()=>{
  const t=seek.valueAsNumber;
  if(numberAt(t)===active?.n){jump(t);return;}
  const playing=!!voice||resumeSeek;
  microscope(false);
  void move(t,playing,false,false,150);
};
timelineKeys(seek,1,()=>play.click());
get("home").onclick=()=>jump(0);
function step(n:-1|1){
  const frame=frozen?starts[burstIndex]!+phase.valueAsNumber*STRIDE:Math.round(now()*rate);
  const i=score.filter(s=>s.frame<=frame).length-1;
  // In a breath or the final decay, i is already the previous note.
  const target=n<0 && i>=0 && frame>=score[i]!.end ? i : i+n;
  jump((score[target]?.frame??(n>0?frames:0))/rate);
}
get("prev").onclick=()=>step(-1);get("next").onclick=()=>step(1);
get("speed").onchange=()=>{
  speed=Number(get<HTMLSelectElement>("speed").value);
  // Keep playing the resident take while a new receiver or reed loads.
  const next=handoff();
  if(!next)return;
  paused=next.at;
  retire(next.when);
  if(active!==next.data)mount(next.data);
  playPage(next.when);
};
get("loop").onclick=()=>{manual();setLoop(!again);};
frame?.addEventListener("studio-pause",suspend);
function suspend(){
  releaseKeys?.();
  bench.suspend();
  pause();inspectSeek=false;
  if(frozen&&!held){held=true;hold.textContent="Resume";}
}
new IntersectionObserver(([entry])=>{if(!entry?.isIntersecting)suspend();}).observe(get("play").closest("main")!);
document.addEventListener("visibilitychange",()=>{if(document.hidden)suspend();});
window.addEventListener("pagehide",suspend);
starts.forEach((f,i)=>moment.add(new Option(moments[i]+" · "+(f/rate).toFixed(2)+" s")));
moment.onchange=()=>microscope(true);
slow.onclick=()=>microscope(!frozen);
phase.oninput=()=>{held=true;hold.textContent="Resume";invalidate();};
hold.onclick=()=>{
  held=!held;hold.textContent=held?"Resume":"Freeze";
  slowStart=performance.now()-phase.valueAsNumber/.03;wake();
};
function button(parent:string,label:string,click:()=>void){
  const b=document.createElement("button");
  b.textContent=label;b.onclick=click;get(parent).append(b);
  return b;
}
const phrasesUI=phraseNames.map((name,i)=>{
  const b=button("phrases",name,()=>jump(phrases[i]!));
  const id=document.createElement("b");id.textContent=String(i+1).padStart(2,"0");b.prepend(id);return b;
});

const buttonGold=get<HTMLButtonElement>("gold");
const alloyNames=["Hollow","Uncut","Thin solid"];
let previous=0,beforeVent=0;
function status(){
  tell(air>=3?"14K gold · "+alloyNames[air-3]+" reed":air===2?"Vent sealed · warm air · the score stays unchanged":mic==="moving"?"MIPCAT trajectory · direct sound":mic==="salon"?"Stereo · 18 cm pair":"Direct sound · mono");
}
function pendingState(value:boolean){
  buttonGold.setAttribute("aria-busy",String(value));
  if(value)tell("Loading performance…");
}
onLine(lost=>{
  if(playingLive){
    if(!releaseKeys)tell(lost?"The connection was lost. Opening goes on as soon as it is back.":"Opening the instrument…");
  }else if(lost)tell("The connection was lost. Loading goes on as soon as it is back.");
  else if(!active)tell("Opening the performance…");
  else if(buttonGold.getAttribute("aria-busy")==="true")tell("Loading performance…");
  else status();
});
function failed(ticket:number,e:unknown){
  if(ticket!==pending)return;
  wantedAir=air;wantedMic=mic;
  if(seekFrom!==undefined){watch(false);paused=seekFrom;seekFrom=undefined;invalidate();}
  pendingState(false);resumeSeek=inspectSeek=leap=false;
  transport(!!voice);
  listener.value=mic;tell("Couldn’t load that selection. Try again. "+String(e));
}
async function move(t:number,playing:boolean,inspect=false,audition=false,rest=0){
  if(!active)return false;
  pause();
  // An interior page end belongs to the next page. Keep the exact end
  // of the piece so Play knows to restart after a failed seek.
  const {start,end}=active.chunk;
  const last=end===frames?duration:(end-1)/rate;
  seekFrom??=Math.max(start/rate,Math.min(paused,last));
  // Commit the cursor before the fetch. A second contact, note step or
  // material switch must start from the position the listener just chose.
  // paint() waits for the matching pressure page before reading its probes.
  paused=t;
  seek.valueAsNumber=t;
  get("time").textContent=time(t);
  resumeSeek=playing && t<duration;
  inspectSeek=inspect;leap=audition;
  transport(resumeSeek);
  if(!rest)return loadSelection();
  // Whatever is still on its way belongs to a place already passed.
  pending++;pendingState(true);
  clearTimeout(resting);
  resting=window.setTimeout(()=>void loadSelection(),rest);
  return false;
}
function choose(index:number,position=wantedMic,audition=false){
  wantedAir=index;wantedMic=position;
  if(audition){
    microscope(false);point.x=-1;
    return move(2.1,true,false,true);
  }
  return loadSelection();
}
async function loadSelection(){
  clearTimeout(resting);
  const ticket=++pending,index=wantedAir,position=wantedMic,take=takes[index]!;
  try{
    if(active && index===air && position===mic && seekFrom!==undefined){
      const n=numberAt(paused);
      if(n!==active.n){
        pendingState(true);
        const page=await readPage(index,position,n);
        if(ticket!==pending)return false;
        mount(page);
      }
      finishSeek();
      return true;
    }
    pendingState(true);
    // Load the page that will be audible at the switch, which can differ
    // from the one playing now. Recheck after each asynchronous read.
    const destination=()=>numberAt(handoff()?.at??now());
    let [data,model]=await Promise.all([readPage(index,position,destination()),modelFor(take)]);
    let next=handoff();
    while(ticket===pending){
      if(live && !next){
        // The last samples finish before the next safe switch. Let the
        // player reach its natural stop (or the preview's return cue).
        const tail=live.node;
        await new Promise(resolve=>tail.addEventListener("ended",resolve,{once:true}));
      }else{
        const n=numberAt(next?.at??now());
        if(data.n===n)break;
        data=await readPage(index,position,n);
      }
      next=handoff();
    }
    if(ticket!==pending)return false;
    const playing=!!voice || resumeSeek;
    const previewEnd=voice?stopTime:undefined;
    resumeSeek=false;
    if(next){
      paused=next.at;
      retire(next.when);
    }
    if(index>=3 && air<3 && !(air===2 && beforeVent===index))previous=air;
    if(index===2 && air!==2 && !(air>=3 && previous===2))beforeVent=air;
    if(profile!==model.profile && (air>=3||index>=3))scene?.material(model.profile,index>=3);
    profile=model.profile;lab=model.lab;
    mount(data);air=index;mic=position;listener.value=mic;
    press(experiment,air===2);press(buttonGold,air>=3);
    get("alloy").hidden=get("compareCuts").hidden=air<3;
    buttonGold.querySelector("b")!.textContent=air>=3?(previous===2?"Return to the sealed vent":previous===1?"Return to dry air":"Return to the original clarinet"):"What if the entire clarinet were made of 14K gold?";
    document.querySelectorAll<HTMLElement>("[data-cut]").forEach(b=>press(b,air===Number(b.dataset.cut)));
    if(take.observer)describeGold(take.observer);
    if(air===2 || air>3)manual();
    guide.disabled=air===2 || air>3;
    experiment.querySelector("b")!.textContent=air===2?(beforeVent>=3?"Return to the 14K clarinet":beforeVent===1?"Return to dry air":"Open the register vent again"):air===0?"What if the vent stayed shut?":"Hear the warm original with its vent shut";
    document.querySelectorAll<HTMLElement>("[data-air]").forEach(b=>press(b,air===Number(b.dataset.air)));
    play.disabled=slow.disabled=moment.disabled=experiment.disabled=buttonGold.disabled=false;
    resumeSeek=playing;
    finishSeek(next?.when,previewEnd);
    return true;
  }catch(e){failed(ticket,e);return false;}
}
function finishSeek(when?:number,previewEnd?:number){
  const playNow=resumeSeek,inspect=inspectSeek,short=leap;
  // Time spent waiting for probes must not advance the slow-motion clock.
  if(seekFrom!==undefined && watchFrom>=0)watchClock=performance.now();
  resumeSeek=inspectSeek=leap=false;seekFrom=undefined;
  pendingState(false);status();
  listener.value=mic;
  if(inspect){
    burstIndex=moment.selectedIndex;
    frozen=true;
    if(view==="section")updateTools();
    phase.valueAsNumber=0;slowStart=performance.now();
    press(slow,true);hold.hidden=phase.hidden=false;slow.textContent="Return to score";
  }else if(playNow && paused<duration)start(short?4.21:previewEnd,when);
  else transport(!!voice);
  invalidate();
}
buttonGold.onclick=()=>void choose(wantedAir>=3?(air>=3?previous:air):3);
document.querySelectorAll<HTMLButtonElement>("[data-cut]").forEach(b=>b.onclick=()=>void choose(Number(b.dataset.cut)));
get("compare").onclick=()=>{
  manual();microscope(false);
  if(again){again=false;press(get("loop"),false);}
  unlock();void move(18,true);
};
function describeGold(card:number[]){
  const cut=air-3;
  get("cutDescription").textContent=[
    "Thin gold skins and ribs keep the high A singing. The hollow reed matches the original stiffness with just 0.52 g in motion.",
    "Nearly 15 times as stiff. Even at a 425 µm minimum gap you hear little more than air. Keep the volume fixed when switching back.",
    "The thinner reed has similar stiffness and 4.9 times the mass. The first C♯ sounds flat at 526 Hz. The second C♯ starts high, drops to about 207 Hz around 9.3 s and jumps back up near 10.3 s. At 22 s the high A falls to 317 Hz. Try C♯ again at 41.4 s."
  ][cut]!;
  get("bladeMass").textContent=(card[7]!*1000).toFixed(2)+" g";
  get("freeMode").textContent=Math.round(card[6]!)+" Hz";
  get("gauge").textContent=(profile.blade[0]!.thickness[0]!*1e6).toFixed(1)+" µm";
  get("cross").className="cut"+cut;
}
listener.onchange=()=>void choose(wantedAir,listener.value);
experiment.onclick=()=>void choose(wantedAir===2?(air===2?beforeVent:air):2);
document.querySelectorAll<HTMLButtonElement>("[data-air]").forEach(b=>b.onclick=()=>void choose(Number(b.dataset.air)));

const chapters=[
  ["The first breath","Listen for the sound to grow out of the air. The player sets pressure, lips and fingers. The reed still has to start oscillating.",2.12,"Tap a key for a close-up. The fine line above the instrument follows pressure at 153 locations inside the bore."],
  ["Crossing the break","At the first leap, many fingers close while a tiny vent opens near the mouthpiece. Follow the register pad, then compare the other keys.",3.18,"Pick any hole to centre the camera. Gold marks your selection. Mint bars show how far each hole has opened. Mechanism shapes are estimates."],
  ["A valve that sings","Increasing the pressure drop can close the reed and reduce the flow. The loop shows how the moving reed takes different paths as it opens and shuts.",22.08,"Tap the reed to step through contact. Pink arrows show the facing pushing the reed away. Amber shows air entering and cyan shows reversal. Lengths scale with the square root of force or flow. The mint trail spans up to 15 readings. Motion is enlarged six times. A negative gap means compression."],
  ["Inside a standing wave","The air compresses most at a pressure antinode. Move the tap from the mouthpiece toward the first open hole and compare several cycles in slow motion.",2.67,"The white trace and colours show signed pressure. Amber is compression and cyan is rarefaction. Tap the bore to move the probe. Unroll 30 ms to look for persistent quiet spots. Arrows scale with the square root of flow, amber toward the bell. Branches alternate sides to separate nearby holes."],
  ["More than the bell","Air can leave one open hole while entering another. Choose a hole and compare the direction with the bell. Then switch between the two isolated microphones.",18.55,"Disk area measures absolute volume flow. Amber goes out and cyan comes in. The arrows show signed flow along each outlet axis. Arrow lengths and flux bars use a square root scale. The last bar represents the bell."],
  ["Waves meet in the air","A microphone receives each outlet after a different flight time. Isolate the holes, then the bell. Where the signs differ, adding the waves can make the sound weaker.",22.08,"Tap the relief to read pressure. Find cancellation freezes an opposing pair when present. The clarinet is lifted above its footprint. This plane excludes walls and limits frequency to 1.4 kHz. The map omits each source within 4 cm of its centre. Relief shows signed pressure, compressed above 80 mPa and limited to ±1.5 Pa. The sum below always uses both sources."],
  ["Why a twelfth?","A tube closed at one end favours odd multiples of its lowest pitch. At the leap, the vent drains the lowest mode near a pressure node of the third. Hear the same notes twice.",3.72,"Both play buttons use the warm original. Only the vent changes. The thicker curve follows the pad. The crosshair tracks the sounding note until you move it."],
  ["The second voice","Look for a low line and its multiples. Compare the high entrance with the same passage on a sealed instrument. Which lines move together?",42.52,"One second of the left or mono microphone. Time moves to the right. Frequency rises on a logarithmic axis. Tap a stripe, then Solo band to listen through a bandpass. Only your listening changes. Dotted guides mark multiples of the measured bore pitch."],
  ["The player’s airway","A raised tongue helps the high G speak cleanly. Compare the narrow passage in Ee just before the note with the wider Aw shape as it sounds. Tap a section to measure its area and pressure.",46.51,"Ee and Aw have 44 sections. Mid and High use 40 sections from an MRI study of saxophonists. Short tube describes the measurement setup for Mid on both opening C♯s and High on the lower A entries. During a 35 ms change the diagram shows the shape with more weight in the mouth pressure calculation. Colour and the white line show fluctuations up to ±600 Pa. The gold rule marks the reed. The lower traces span −3 to +5.5 kPa."],
  ["Where the breath goes","The bore gives energy back to the player during part of a cycle. Find a dip below zero, then try the longer average. Which way does energy flow over many cycles?",46.55,"Power is pressure times volume flow. Tap a trace to freeze it. The cursor marks the same instant in all four plots. Each step spans eight audio samples. Work adds up from the opening breath."],
] as const;

// Direct the cameras at events in the part. This list never sets the
// sound, finger positions or any of the colours on the instrument.
const cuts=[
  [0,"body","full","Dolcissimo","The first breath starts below the break. Follow the little pad behind the barrel as the melody climbs."],
  [2.62,"keys","full","A tiny opening","Most fingers close and lengthen the air column. Opening the register vent lets a higher mode speak."],
  [7.8,"section","full","Air in motion","Watch the long column return to a shorter vibrating length at the low F♯. The white line is pressure at one instant."],
  [12.5,"body","head","Under the slur","The tongue can lightly touch the blade to separate two notes while the player keeps blowing."],
  [17.25,"flow","full","A rising line","On the way up, open holes shorten the working tube. Watch where the largest volume flow moves."],
  [21.55,"wave","full","Out into the room","Cyan and amber are opposite pressure changes. The bell and every open hole send their own waves into this slice of air."],
  [25.35,"body","bell","The sound left behind","At the end of this phrase the reed falls still. Reflections can still reach the stereo pair after the direct sound ends."],
  [30.8,"body","full","A second beginning","The opening returns with a quicker pulse. Listen for the small turn just before the line settles."],
  [36.2,"player","full","Two air columns","The air in the player’s mouth also moves. The vibrating reed feels the pressure difference between mouth and bore."],
  [41.75,"spectrum","full","Overtones","Watch the bright horizontal lines move together. Each touch of the tongue interrupts the stack."],
  [45.35,"tip","full","One breath, three Gs","The tie carries the G across the bar. Listen for the pause, then one fresh attack and two brushes of the reed."],
  [47.46,"work","full","What keeps it singing?","The tongue interrupts the reed again. Watch the power at the bore alternate in sign. Even a fast return of energy can leave a small net gain over a cycle."],
  [49.35,"body","full","Letting go","Listen for the pressure to ease, then the silence before the last ascent."],
  [54.62,"keys","full","One fingering","The first repeated notes use the same keys. Watch the lift stay steady while the tongue and breath separate the attacks."],
  [58.75,"section","full","At the lip of the bell","Pressure can be small at a wide opening even when air is moving through it."],
  [62.8,"flow","full","Con slancio","Follow the changing outlets through the climb and the rapid descent."],
  [68.57,"body","head","One last turn","The clarinet returns to the lower part of the tune. The score and pressure estimate give two ways to follow it."],
  [72,"body","full","Rallentando","The broad final note grows from a small pickup. Listen past the release for the last arrivals in the room."]
] as const;
const guide=get<HTMLButtonElement>("tour");
let guided=false,cue=-1;
function direct(t:number){
  const index=cuts.filter(([start])=>t>=start).length-1;
  if(cue===index || index<0)return;
  cue=index;
  const [,id,camera,title,description]=cuts[index]!;
  detail=camera;selectedHole=23;labels=arrows=true;part="sum";
  select(id);
  get("part").textContent="Listening guide · "+(index+1);
  get("question").textContent=title;
  get("answer").textContent=description;
  get("hint").textContent="The guide follows the score. Choose any view to take over.";
}
function touring(on:boolean){
  guided=on;cue=-1;
  press(guide,on);
  guide.textContent=on?"End guide":"Guided performance";
  if(on){
    if(innerWidth<=860)document.querySelector(".workbench")!.scrollIntoView({block:"start"});
    microscope(false);
    setLoop(false);
    if(!voice){unlock();start();}
    direct(now());
  }else select(view);
}
guide.onclick=()=>touring(!guided);
function manual(){if(guided)touring(false);}

function inspectProbe(i:number){
  manual();
  pause();
  jump(Math.min(frames-STRIDE,Math.max(0,i*STRIDE))/rate);
}
function currentProbe(){
  const f=frozen?starts[moment.selectedIndex]!+phase.valueAsNumber*STRIDE:Math.round(now()*rate);
  return Math.floor(Math.min(frames-1,f)/STRIDE);
}
function touch(direction:number){
  if(!readings)return;
  const {touches}=takes[air]!;
  if(!touches.length)return;
  const k=currentProbe();
  const i=direction>0?touches.find(t=>t>k)??touches[0]!:touches.filter(t=>t<k).at(-1)??touches.at(-1)!;
  inspectProbe(i);
}
// Every choice makes the row anew. Keep the keyboard where it was.
function updateTools(){
  const tools=get("tools"),at=document.activeElement;
  const name=at instanceof HTMLButtonElement&&tools.contains(at)?at.textContent:undefined;
  fillTools(tools);
  if(name)Array.from(tools.querySelectorAll("button")).find(b=>b.textContent===name)?.focus({preventScroll:true});
}
function fillTools(tools:HTMLElement){
  tools.replaceChildren();
  if(guided){configure();
    button("tools","Explore this view",manual);
    const stop=button("tools",guideAction(!!voice||resumeSeek),()=>{if(voice||resumeSeek)pause();else{unlock();start();}});
    stop.id="pauseGuide";return;}
  const option=(name:string,selected:boolean,fn:()=>void)=>{
    const b=button("tools",name,()=>{fn();updateTools();invalidate();});
    press(b,selected);
  };
  const slider=(name:string,max:number,at:number,update:(n:number)=>void)=>{
    const l=document.createElement("label"),s=document.createElement("input");
    l.textContent=name;s.type="range";s.min="0";s.max=String(max);s.valueAsNumber=at;
    s.oninput=()=>{update(s.valueAsNumber);invalidate();configure();};
    l.append(s);tools.append(l);
  };
  if(view==="body")for(const [id,title] of [["full","Full instrument"],["head","Mouthpiece"],["bell","Bell"]] as const)
    option(title,detail===id,()=>detail=id);
  // The section's hole selector only drives the concert's chimney gauge.
  if(view==="keys" || view==="flow" || (view==="section" && !playingLive && !waterfall())){
    const list=document.createElement("select");list.setAttribute("aria-label","Inspect a tone hole");
    for(let j=23;j>=0;j--){
      const hole=profile.holes[j]!;
      list.add(new Option((j===23?"Register vent":"Hole "+(j+1))+" · Ø "+(2000*hole.radius).toFixed(1)+" mm",String(j)));
    }
    list.value=String(selectedHole);
    list.onchange=()=>{selectedHole=Number(list.value);invalidate();configure();};
    tools.append(list);
  }
  if(view==="section"){
    slider("Pressure tap",152,station,n=>station=n);
    if(scene&&!playingLive)option("Unroll 30 ms",waterfall(),()=>{
      unroll=!waterfall();
      if(unroll&&!frozen)nearestSweep();
    });
    if(waterfall())option("Magnify 5 ms",magnify,()=>magnify=!magnify);
  }
  if(scene && !waterfall() && ["tip","section","flow"].includes(view))
    option(view==="tip"?"Force & flow":view==="section"?"Pressure & flow":"Flow arrows",arrows,()=>arrows=!arrows);
  // The remaining tools use concert pages, including the isolated receivers
  // in Outlets. The live worklet supplies only the close and room signals.
  if(playingLive){
    if(scene && ["body","keys","tip"].includes(view)){
      option("Player",hands,()=>{
        hands=!hands;
        if(!hands && ["left","right","mouth","chest"].includes(detail))detail="full";
      });
      if(hands && view==="body"){
        option("Left hand",detail==="left",()=>detail="left");
        option("Right hand",detail==="right",()=>detail="right");
        option("Embouchure",detail==="mouth",()=>detail="mouth");
        option("Breathing",detail==="chest",()=>detail="chest");
      }
      if(hands && view!=="tip" && (view!=="body" || (detail!=="mouth" && detail!=="chest")))
        option("Anatomy",anatomy,()=>anatomy=!anatomy);
    }
    option("Annotations",labels,()=>labels=!labels);
    configure();return;
  }
  if(view==="wave"){
    option("Relief",raised,()=>raised=!raised);
    if(raised){
      slider("Slant",36,tilt+18,n=>tilt=n-18);
      if(scene){
        option("Instrument",source,()=>source=!source);
        for(const [id,title] of [["side","Side"],["axis","Axis"],["null","Find cancellation"]] as const)
          button("tools",title,()=>{
            if(!plane || priorPlane<0)return;
            if(id==="null"){
              if(frozen&&!held)hold.click();
              if(voice){pause();paused=priorPlane/rate;}
            }
            scene?.listen(id);
          }).dataset.pin=id;
      }
    }
  }
  if(view==="wave")for(const [id,title] of [["sum","Together"],["holes","Holes"],["bell","Bell"]] as const)
    option(title,part===id,()=>part=id);
  if(view==="flow"||view==="spectrum")for(const [id,title] of [["broad","Side mic"],["holes","Holes alone"],["bell","Bell alone"]] as const)
    button("tools",title,()=>void choose(wantedAir,id));
  if(view==="spectrum"){
    option("Solo band · listening only",!!band,()=>isolate(!band));
    const label=document.createElement("small");label.id="centre";
    label.textContent=centre+" Hz · Q 6 · tap a band";tools.append(label);
  }
  if(view==="response"){
    button("tools","▶ Play the leap",()=>{unlock();void choose(0,wantedMic,true);});
    button("tools","▶ Play it sealed",()=>{unlock();void choose(2,wantedMic,true);});
    button("tools","Follow pitch",()=>{point.x=-1;invalidate();});
  }
  if(view==="work"){
    button("tools","‹ Touch",()=>void touch(-1));
    button("tools","Touch ›",()=>void touch(1));
    button("tools","−1 probe",()=>inspectProbe(currentProbe()-1));
    button("tools","+1 probe",()=>inspectProbe(currentProbe()+1));
    const follow=button("tools",watchFrom>=0?"Freeze":"Follow 1/200×",()=>{
      if(watchFrom>=0)watch(false);
      else{inspectProbe(currentProbe());watch(true);}
    });
    follow.id="watch";press(follow,watchFrom>=0);
    for(const [n,name] of [[1,"Instant"],[6,"1 ms"],[144,"24 ms"]] as const)
      option(name,average===n,()=>average=n);
  }
  if(view==="player"){
    for(const [title,t] of [["Before G",46.51],["G attack",46.59],["A crest",22.35]] as const){
      button("tools",title,()=>{microscope(false);void move(t,false);});
    }
  }
  if(view==="player"||view==="tip")button("tools",view==="tip"?"Inside the player":"Back to the reed",()=>select(view==="tip"?"player":"tip"));
  if(view==="tip"||view==="work")button("tools","Last touch · 48 kHz",()=>get("blade").click());
  if(view==="tip"||view==="section"||view==="wave"||view==="player")button("tools","Slow motion",()=>{
    if(frozen){microscope(false);return;}
    nearestSweep();
  });
  if(views.indexOf(view)<5||view==="wave"&&raised&&scene)option("Annotations",labels,()=>labels=!labels);
  configure();
}
function nearestSweep(){
  const t=now();
  moment.selectedIndex=starts.reduce((j,f,i)=>Math.abs(t-f/rate)<Math.abs(t-starts[j]!/rate)?i:j,0);
  microscope(true);
}
function stageLayout(){
  const spatial=view==="wave" && raised && !!scene && !!plane;
  const chart=views.indexOf(view)>=5 && !spatial;
  for(const k of ["viewport","map"])get(k).hidden=chart;
  document.querySelector<HTMLElement>(".zoom")!.hidden=chart;
  document.querySelector<HTMLElement>(".note")!.hidden=chart||spatial||waterfall();
  get("lab").hidden=!chart;
}
function configure(){
  const roll=waterfall();
  if(view==="section"){
    get("hint").textContent=roll?
      "Time runs toward you. Tap to freeze. Each division spans 1 ms or eight bore cells. Height and colour show ±2.6 kPa. Look for low RMS pressure over several cycles. The loop pairs tap pressure with the nearest flow probe. Watch the gold dot as the flow reverses. Magnify shows the 5 ms containing the cursor.":chapters[3]![3];
  }
  stageLayout();
  scene?.select(roll?"history":view,selectedHole,station,detail,labels,tilt*.03,source,arrows,
    !playingLive||!hands?0:anatomy?2:1);
  if(playingLive && view==="tip")get("guide").textContent="Reed travel ×6 · hold a note, vary breath";
  if(playingLive){
    const guide=get("touchGuide");
    guide.dataset.hand??=guide.textContent!;
    const section=view==="body" && hands?detail:"";
    guide.textContent=section==="mouth"
      ?"Hold a note and tap Space. Replay the stroke to see the tongue meet the reed. Move Rest gap to watch the jaw carry the lower teeth and change lip pressure."
      :section==="chest"
      ?"Play Tosca live. Watch the diaphragm rise as the reserve falls, then descend as the player takes air. The first intake comes between two Gs around 17.5 s."
      :guide.dataset.hand;
  }
}
function select(id:string){
  if(!profile)return;
  watch(false);
  plane=undefined;
  if(id==="wave")lab.retryMap();
  if(id==="response" && !curves)scan="";
  if(id!=="spectrum" || guided)isolate(false);
  if(view==="player")get("lab").removeAttribute("aria-label");
  view=id;invalidate();point={x:view==="response"?-1:.5,y:.42};
  const i=views.indexOf(view),[title,text,,hint]=chapters[i]!;
  document.querySelectorAll<HTMLElement>("[data-view]").forEach(b=>press(b,b.dataset.view===view));
  get("part").textContent="Study "+(i+1)+" / "+views.length;
  get("question").textContent=title;get("answer").textContent=text;get("hint").textContent=hint;
  chapterUI.forEach((b,j)=>b.setAttribute("aria-current",String(j===i)));
  updateTools();
}
document.querySelectorAll<HTMLElement>("[data-view]").forEach(b=>b.onclick=()=>{manual();select(b.dataset.view!);});
const chapterUI=chapters.map(([title,text,t],i)=>{
  const b=button("chapters","",()=>{
    if(!readings)return;
    manual();select(views[i]!);
    if(i===8){microscope(false);void move(t,false);}
    else if(i===2 || i===3 || i===5){moment.selectedIndex=i===3?0:2;microscope(true);}
    else jump(t);
    document.querySelector(".workbench")!.scrollIntoView({block:"start"});
  });
  const label=document.createElement("small");label.textContent=time(t)+"  ·  "+["Opening","Register key","Reed","Pressure","Flow","Wavefront","Resonance","Spectrum","Airway","Power"][i];
  const name=document.createElement("b");name.textContent=title;
  b.append(label,name,document.createTextNode(text.split(/(?<=\D)\. /)[0]!.replace(/\.$/,"")+"."));
  return b;
});
get("lab").onpointerdown=get("lab").onpointermove=e=>{
  const r=get("lab").getBoundingClientRect();point={x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height};invalidate();
  if(view==="spectrum" && (e.type==="pointerdown"||e.buttons===1)){
    const unit=Math.max(0,Math.min(1,(e.clientY-r.top-70)/(r.height-120)));
    centre=Math.round(100*40**(1-unit));
    if(band)band.frequency.setTargetAtTime(centre,ctx!.currentTime,.01);
    if(get("centre"))get("centre").textContent=centre+" Hz · Q 6 · tap a band";
  }
  if(view==="work" && e.type==="pointerdown" && readings){
    const idx=Math.round((e.clientX-r.left-18)*(span-1)/(r.width-36));
    inspectProbe(workStart(currentProbe(),frames/STRIDE)+Math.max(0,Math.min(span-1,idx)));
  }
};
const traceLayer=document.createElement("canvas");
let envelope=new Float32Array(0), previousSignal:Float32Array|undefined;
// Groups of attacks between printed bar lines, starting at rehearsal
// 11. A tie across a bar carries the old note. The diagram spaces
// note heads equally, leaving performed durations to the roll above it.
const bar=get<HTMLSelectElement>("bar");
const bars=[0,9,13,20,28,30,41,45,47,53,54,59,61,70,74];
const directions=["Dolcissimo","Sostenendo","Legato","Crescendo","Tenuto","Rubando",
  "Rit.","Crescendo","Stentate","Diminuendo","Piano","Allargando","Sostenendo","Affrett.","Rall."];
bars.forEach((_,i)=>bar.add(new Option((i+1)+" · "+directions[i])));
bar.onchange=()=>{manual();jump(score[bars[bar.selectedIndex]!]!.frame/rate);};
let staffKey="",staffStart=0,staffCount=0,staffStep=0,staffLeft=0;
let nextScoreChange=0;
get("staff").onclick=e=>{
  if(!staffCount)return;
  const j=Math.round((e.offsetX-staffLeft)/staffStep);
  if(j>=0&&j<staffCount){manual();jump(score[staffStart+j]!.frame/rate);}
};
function staff(f:number){
  let k=score.length-1,i=bars.length-1;
  while(k>0 && score[k]!.frame>f)k--;
  while(i>0 && bars[i]!>k)i--;
  const note=score[k]!;
  const sounding=note.frame<=f && f<note.end;
  nextScoreChange=f<note.frame?note.frame:sounding?note.end:(score[k+1]?.frame??frames);
  const canvas=get("staff"),key=[k,sounding,canvas.clientWidth,devicePixelRatio].join("/");
  // A failed bar jump rolls back to the same cached staff drawing.
  if(bar.selectedIndex!==i)bar.selectedIndex=i;
  if(staffKey===key)return;
  staffKey=key;
  get("stroke").textContent=sounding?note.attack+"  /  down a minor third":"Written → concert";
  get("transpose").textContent=mark(note.written)+"  →  "+mark(note.concert);
  const {g,w}=plot("staff");
  const start=bars[i]!,count=(bars[i+1]??score.length)-start;
  const dx=Math.min(98,(w-12)/count),x=(j:number)=>w/2+(j-(count-1)/2)*dx;
  const y=(p:number)=>55-(7*(p-4))*3.6;
  const first=Math.max(0,x(0)-dx*.55-24),last=Math.min(w,x(count-1)+dx*.55+24);
  staffStart=start;staffCount=count;staffStep=dx;staffLeft=x(0);
  g.fillStyle="#cba48c68";
  for(let j=0;j<5;j++)g.fillRect(first,y(4)-j*7.2,last-first,.8);
  g.fillRect(last-1,y(4)-28.8,1,29);
  g.textAlign="center";
  for(let j=0;j<count;j++){
    const row=score[start+j]!,a=row.written;
    const dy="CDEFGAB".indexOf(a[0]!)-2+7*(Number(a.at(-1))-4);
    const u=x(j),v=y(4)-3.6*dy,grace=row.attack==="grace",highlight=sounding&&start+j===k;
    const ink=highlight?"#ffe5a1":start+j<k?"#b59a85":"#a9d8d5";
    if(highlight){
      const glow=g.createRadialGradient(u,v,0,u,v,25);
      glow.addColorStop(0,"#fca44388");glow.addColorStop(1,"#ed955400");
      g.fillStyle=glow;g.fillRect(u-25,v-25,50,50);
    }
    g.fillStyle=ink;
    for(let extra=10;extra<=dy;extra+=2)g.fillRect(u-9,55-3.6*extra,18,1);
    g.beginPath();g.ellipse(u,v,grace?3.6:5.3,grace?2.4:3.45,-.36,0,Math.PI*2);g.fill();
    if(row.attack==="tenuto")g.fillRect(u-5,v-8,10,1.3);
    if(a.length>2){g.font="15px Georgia";g.fillText(a.includes("#")?"♯":"♭",u-9,v+3);}
    if(dx>26||highlight){g.font="11px Jet,monospace";g.fillText(mark(a),u,75);}
  }
}
function timeline(f:number){
  staff(f);
  const {w,h,g}=plot("roll");
  const n=Math.ceil(w);
  const d=g.getTransform().a;
  if(previousSignal!==active.chart||envelope.length!==n||traceLayer.height!==g.canvas.height||traceLayer.width!==g.canvas.width){
    previousSignal=active.chart;envelope=new Float32Array(n);
    for(let i=0;i<n;i++){
      let peak=0;
      for(let j=Math.floor(i*active.chart.length/n);j<Math.ceil((i+1)*active.chart.length/n);j++)peak=Math.max(peak,active.chart[j]!);
      envelope[i]=peak;
    }
    traceLayer.width=g.canvas.width;traceLayer.height=g.canvas.height;
    const ctx=traceLayer.getContext("2d")!;
    ctx.scale(d,d);
    for(let i=0;i<n;i++){
      const a=Math.min(1,envelope[i]!/3)*h*.22;
      ctx.fillStyle="#9b8279";
      ctx.fillRect(i,.23*h-a,.9,Math.max(.6,2*a));
      ctx.fillStyle="#ffc97c";
      ctx.fillRect(i,.73*h-a,.9,Math.max(.6,2*a));
    }
  }
  const x=w*f/frames,split=Math.round(x*d),end=traceLayer.width,y=Math.floor(traceLayer.height/2);
  if(split>0)g.drawImage(traceLayer,0,y,split,y,0,0,split/d,y/d);
  if(split<end)g.drawImage(traceLayer,split,0,end-split,y,split/d,0,(end-split)/d,y/d);
  for(const t of phrases){g.fillStyle="#f4d9ad26";g.fillRect(w*t/duration,0,1,h);}
  let current="—",written="";
  for(const note of score){
    const active=f>=note.frame&&f<note.end;
    if(active){current=mark(note.concert);written=mark(note.written);}
    const semitone=Number(note.concert.at(-1))*12+"C D EF G A B".indexOf(note.concert[0]!)+Number(note.concert.includes("#"));
    const y=h*.94-(semitone-54)*h*.028;
    g.fillStyle=active?"#ffefc8":note.frame<f?"#ecb571":"#83b4b5";
    g.fillRect(w*note.frame/frames,y-1.6,Math.max(1,(note.end-note.frame)*w/frames-1.5),active?5:3);
  }
  g.fillStyle="#ffeba4";g.fillRect(Math.min(w-2,x),0,2,h);
  get("concert").textContent=current;
  get("notation").textContent=written?written+" in A · "+current+" concert":"Rest";
  const i=phraseAt(f/rate);
  phrasesUI.forEach((b,j)=>{
    if(i===j && b.getAttribute("aria-current")!=="true"){
      const strip=get("phrases");
      strip.scrollLeft+=b.getBoundingClientRect().left-strip.getBoundingClientRect().left-(strip.clientWidth-b.clientWidth)/2;
    }
    if(b.getAttribute('aria-current')!==String(i===j))b.setAttribute('aria-current',String(i===j));
  });
}

let prior=-1,priorPlane=-1,scan="",curves:Float64Array[]|undefined;
function paint(){
  if(playingLive){
    if(liveRow)void scene?.draw(liveRow,blowing).catch(noGraphics);
    return;
  }
  if(!readings)return;
  if(advancingProbes()){
    const i=watchFrom+Math.floor((performance.now()-watchClock)*rate/(STRIDE*200000));
    // Let the transport finish after the last probe. The read cursor
    // below still points inside the final block of eight samples.
    paused=Math.min(i*STRIDE,frames)/rate;
    if(paused===duration)watch(false);
  }
  const m=moment.selectedIndex;
  const at=Math.min(frames-1,Math.max(0,Math.round(now()*rate)));
  const n=pageAt(at);
  if(n!==active.n && !frozen){
    if(queued?.data.n===n)mount(queued.data);
    else if(live?.data.n===n)mount(live.data);
    else if(advancingProbes()){
      void move(at/rate,false);
      watch(true);
      return;
    }else return;
  }
  if(guided)direct(at/rate);
  const offset=held?phase.valueAsNumber:Math.floor((performance.now()-slowStart)*.03)%burst;
  const display=view==="wave"?Math.floor(at/4000)*4000:at;
  const i=frozen?rows+m*burst+offset:Math.floor(display/interval);
  const f=frozen?starts[m]!+offset*STRIDE:view==="work"?at-at%STRIDE:i*interval;
  const row=readings.fields[i]!;
  const bucket=frozen?f:Math.floor(f/4000)*4000;
  const spatial=view==="wave" && raised && !!scene;
  if(spatial && (priorPlane!==bucket||dirty)){
    const map=lab.field(takes[air]!,f,frozen?m:-1,offset);
    plane=typeof map==="string"?undefined:{kind:"wave",map,part};
    priorPlane=bucket;
    stageLayout();
    if(!plane)soundscapeStatus(String(map));
    for(const button of document.querySelectorAll<HTMLButtonElement>("#tools [data-pin]"))
      button.disabled=!plane;
  }
  const count=magnify?Math.round(.005*RATE/STRIDE):burst;
  if(views.indexOf(view)<5 || (spatial && plane)){
    if(view==="tip")scene?.sweep(readings.fields,i,frozen?offset+1:1);
    const surface:Surface|undefined=waterfall()?
      {kind:"history",rows:readings.fields,first:rows+m*burst,count,sample:offset,origin:Math.floor(offset/count)*count}:
      spatial?plane:undefined;
    void scene?.draw(row,!!voice||(frozen&&!held),surface).catch(noGraphics);
  }
  // The score can change within a single 12 Hz wave map or 48 Hz field.
  if(!dirty && prior===f && (frozen || at<nextScoreChange))return;
  const changed=dirty;
  prior=f;dirty=false;
  const t=(frozen?f:at)/rate;
  seek.valueAsNumber=t;get("time").textContent=time(t);
  timeline(frozen?f:at);
  if(frozen){
    phase.valueAsNumber=offset;
    get("info").textContent="Silent · 1/200 × · "+(f/rate).toFixed(5)+" s · "+(offset+1)+" / "+burst;
  }
  const b:Frame={...readings,f,row,signal:heard.signal,profile,take:takes[air]!,view,hole:selectedHole,
    station,moment:frozen?m:-1,sample:offset,start:rows+m*burst,interval};
  const freq=pitch(b);
  get("actual").textContent=freq?Math.round(freq)+" Hz · bore":"";
  gauges(b,waterfall()?count:0);
  if(air>=3){
    const card=takes[air]!.observer!;
    let displacement=0;
    for(let i=0;i<153;i++)displacement=Math.max(displacement,Math.abs(row[13+i]!*card[i+8]!));
    get("wall").textContent=(displacement*1e12).toFixed(1)+" pm";
  }
  if(view==="work")workPlot(b,readings.work(),average);
  if(view==="spectrum")history(b,point,band?centre:0);
  if(view==="player")airway(b,point);
  if(view==="wave" && !spatial){
    if(priorPlane!==bucket||changed){
      if(soundscape(b,lab,part,point,raised,tilt))priorPlane=bucket;
      else priorPlane=-1;
    }
  }
  if(view==="response"){
    const mask=fingers(row), key=b.take.flags+"/"+String(mask);
    if(key!==scan){
      scan=key;curves=undefined;
      if(mask!==undefined)void Promise.all([mask&~vent,mask|vent].map(word=>lab.responseFor(b.take.flags,word)))
        .then(s=>{if(scan===key){curves=s;invalidate();}})
        .catch(e=>{if(scan===key && view==="response")tell("Bore scan unavailable. Select Resonance to retry. "+String(e));});
    }
    resonances(b,curves,point);
  }
}
function tick(){
  scheduled=false;paint();
  if(voice || (frozen&&!held) || advancingProbes())wake();
}
function noGraphics(e:unknown){
  scene=undefined;
  if(profile){updateTools();invalidate();}
  const viewport=get("viewport");
  viewport.parentElement!.classList.add("no3d");
  viewport.removeAttribute("tabindex");
  viewport.removeAttribute("aria-label");
  const late=e instanceof LineError;
  viewport.dataset.why=late?"The 3D view did not arrive. Reload the page to try again."
    :playingLive?"3D unavailable here. The keys still play.":"3D unavailable · try Wavefront or Power";
  get("renderer").textContent=late?"3D view missing · audio and probes only":"3D unavailable · audio and probes only";
  console.error(e);
}
async function open(){
  if(rate!==RATE||width!==WIDTH)throw Error("Unexpected probe layout");
  regular=laboratory(engineHash,load,frames,invalidate);
  const first=playingLive?Promise.resolve(undefined):readPage(0,"salon",0);
  void first.catch(()=>{});
  const model=await modelFor(takes[0]!);
  profile=model.profile;lab=model.lab;
  select("body");
  const opening=program(()=>import("./toscaStage")).then(({stage})=>stage(profile,wake,(kind,i)=>{
    manual();
    if(playingLive && (kind==="tip"||kind==="history"))return;
    if(kind==="tip"){get("blade").click();return;}
    if(kind==="history"){
      phase.valueAsNumber=Math.floor(i/NODES);
      station=i%NODES;held=true;hold.textContent="Resume";
      updateTools();invalidate();return;
    }
    if(kind==="section")station=i;
    else selectedHole=i;
    select(kind);
  })).then(async result=>{
    scene=result;updateTools();invalidate();
    if(air>=3)scene.material(profile,true);
    const preview=await first.catch(()=>undefined);
    if(preview && view==="body" && !readings)await result.draw(preview.probes.fields[0]!);
  }).catch(noGraphics);
  const resize=new ResizeObserver(()=>{invalidate();});
  resize.observe(get("roll"));resize.observe(get("lab"));resize.observe(get("sensor0"));resize.observe(get("staff"));
  wake();
  if(playingLive){
    document.querySelectorAll<HTMLButtonElement>("[data-view]").forEach(b=>{
      b.hidden=views.indexOf(b.dataset.view!)>=5;
      b.disabled=b.hidden;
    });
    const wasm=await insistOn(playerUrl,file=>WebAssembly.compile(file));
    const api=new WebAssembly.Instance(wasm,{}).exports as unknown as Parameters<typeof readGeometry>[0]&{
      wind_player:(effort:number)=>number;
      wind_fingering:(i:number)=>number;
      wind_block:(pads:number,pressure:number,gap:number,tongue:number)=>number;
    };
    const flags=takes[0]!.flags;
    const layout=readGeometry(api,flags).layout;
    if(layout.length!==profile.layout.length||layout.some((x,i)=>x!==profile.layout[i]))
      throw Error("Player and clarinet geometry disagree");
    // Resting hands and unblown reed, before the first user gesture.
    if(!api.wind_player(.75))throw Error("Cannot initialise the player");
    const block=api.wind_block(api.wind_fingering(9),0,.0004,0);
    if(!block)throw Error("Cannot sound the instrument");
    get("movement").hidden=false;
    liveRow=new Float32Array(probes);
    liveRow.set(new Float32Array(api.memory.buffer,block+4*(128+15*WIDTH),WIDTH));
    liveRow.set(new Float32Array(api.memory.buffer,api.wind_player(.75),travel-WIDTH),WIDTH);
    liveRow[travel]=liveRow[travel+1]=liveRow[2]!;
    const digit=get<HTMLSelectElement>("digit");
    for(const name of ["Left thumb","Left index","Left middle","Left ring","Right index",
      "Right middle","Right ring","Left little","Right little","Register roll","Throat keys","Side keys"])
      digit.add(new Option(name));
    digit.selectedIndex=1;
    const rim=get<HTMLCanvasElement>("rimChart").getContext("2d")!;
    const section=get<HTMLDetailsElement>("padSection");
    const summary=get("closedSectors"),details=get("padDetails");
    let sector=0;
    const columns=Array.from({length:8},(_,i)=>{
      const button=document.createElement("button"),bar=document.createElement("i");
      button.append(bar,String(i+1));
      button.onclick=()=>{sector=i;inspect(liveRow!);};
      get("padColumns").append(button);
      return {button,bar};
    });
    section.ontoggle=()=>inspect(liveRow!);
    function padView(row:Float32Array,edge:number){
      const start=perimeter+24*digit.selectedIndex;
      let closed=0,depth=.007;
      for(let i=0;i<8;i++){
        const k=start+3*i;
        if(row[k+2]!<1e-14)closed++;
        depth=Math.max(depth,row[k]!+row[k+1]!+row[k+2]!);
      }
      const text=closed+" / 8 seated";
      if(summary.textContent!==text)summary.textContent=text;
      if(!section.open)return;
      // Each stack runs from the backing out to the seat. One common
      // scale per pose keeps the oblique landing and tissue ratios intact.
      const scale=92/depth;
      for(const [i,{bar,button}] of columns.entries()){
        const k=start+3*i,deep=row[k]!,face=deep+row[k+1]!,gap=row[k+2]!;
        bar.style.setProperty("--bone",(scale*deep).toFixed(2)+"px");
        bar.style.setProperty("--face",(scale*face).toFixed(2)+"px");
        bar.style.setProperty("--edge",(scale*(face+gap)).toFixed(2)+"px");
        const seated=gap<1e-14;
        button.classList.toggle("seated",seated);
        button.setAttribute("aria-label","Sector "+(i+1)+(seated?", seated":", open"));
        button.setAttribute("aria-pressed",String(i===sector));
      }
      const k=start+3*sector,force=row[edge+2+sector]!*1000;
      details.textContent="Sector "+(sector+1)+" · "+Math.round(force)+" mN · "+
        Math.round(row[k+2]!*1e6)+" µm gap · Fat "+(row[k]!*1000).toFixed(2)+
        " mm · Skin "+(row[k+1]!*1000).toFixed(2)+" mm";
    }
    function inspect(row:Float32Array){
      const k=WIDTH+12*digit.selectedIndex;
      const mm=(i:number)=>(1000*row[k+i]!).toFixed(2);
      const intake=row.at(-3)!*1000;
      const recovery=-row[WIDTH+268]!*1000;
      get("airNow").textContent="Lung reserve "+(row[WIDTH+267]!*1000).toFixed(2)+" L · "+
        (intake>0?"In "+intake.toFixed(2)+" L/s":row[0]!>0?"Blowing "+(row[0]!/1000).toFixed(2)+" kPa":
          recovery>=.005?"Recovering "+recovery.toFixed(2)+" L/s":"At rest")+
        " · Tongue "+Math.round(row[WIDTH+274]!*1000)+" mN";
      get("biteNow").textContent="Jaw "+(row[oral+1]!*180/Math.PI).toFixed(3)+"° · "+
        "Upper lip "+row[oral+2]!.toFixed(2)+" N · Lower lip "+row[oral+3]!.toFixed(2)+" N · "+
        "Incisors "+Math.round(row[oral+6]!*1000)+" / "+Math.round(row[oral+7]!*1000)+" mN";
      get("loadNow").textContent=intake>0
        ?"Inhaling beside the reed · "+intake.toFixed(2)+" L/s"
        :"Contact "+row[k+1]!.toFixed(2)+" N · Flexor "+row[k+2]!.toFixed(2)+" N";
      get("pulpNow").textContent="Compression · Skin "+mm(6)+" mm · Fat pad "+mm(7)+" mm";
      const edge=WIDTH+144+10*digit.selectedIndex;
      padView(row,edge);
      let peak=0;
      rim.clearRect(0,0,104,104);
      for(let i=0;i<8;i++){
        const angle=i*Math.PI/4,f=row[edge+2+i]!;
        peak=Math.max(peak,f);
        rim.beginPath();rim.arc(52,52,34,angle-.35,angle+.35);
        rim.lineWidth=9+Math.min(19,100*f);
        rim.strokeStyle=section.open && sector===i?"#91e5d5":f>0?"#ffbd6e":"#564e53";rim.stroke();
      }
      get("rimNow").textContent="Rim · "+Math.round(1e6*row[edge+1]!)+" µm mean gap · "+
        (1000*row[edge]!).toFixed(2)+" mm spread · "+Math.round(peak*1000)+" mN strongest sector";
      get("reedNow").textContent="Gap "+Math.round(row[2]!*1e6)+" µm · Rest "+
        Math.round(row[LIP+1]!*1e6)+" µm · Reed support "+row[LIP]!.toFixed(2)+" N · Tissue Δ "+
        Math.round(-row[WIDTH+265]!*1e6)+" µm";
    }
    digit.onchange=()=>inspect(liveRow!);
    inspect(liveRow);
    wake();
    get("liveStatus").textContent="Hold any note to begin";
    releaseKeys=keyboard(wasm,flags,score,performanceData.rehearsal,()=>{
      unlock();frame?.dispatchEvent(new Event("studio-play"));return ctx!;
    },(row,on)=>{
      blowing=on;liveRow=row;
      inspect(row);
      // The live transport already selects its sample on animation frames.
      paint();
    },()=>{
      manual();hands=true;detail="mouth";select("body");
      get("strokeReplay").focus({preventScroll:true});
      get("viewport").scrollIntoView({block:"center"});
    });
    return;
  }
  await first;
  if(!await choose(0,"salon"))return;
  initialControls.forEach(control=>control.disabled=false);
  // The metal shader uses the same pipeline. Compile the solver and
  // read the alternate geometry only after the opening becomes usable.
  void opening.then(()=>modelFor(takes[3]!)).catch(()=>{});
}
void open().catch(e=>{
  tell((playingLive?"Cannot load the wind model. ":"Unable to open the performance. ")+String(e)+" ");
  button(playingLive?"liveStatus":"status","Retry",()=>location.reload());
});
