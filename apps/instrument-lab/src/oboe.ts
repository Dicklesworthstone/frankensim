import "./oboe.css";
import { createOboeStage } from "./oboeStage";

type Note = [number, number, number, number, number, boolean];
type Index = {
  rate:number; fs:number; step:number; seconds:number; rooms:string[];
  notes:Note[]; dances:[string,number][];
  geometry:{bore:number[][]; holes:number[][]};
  takes:{gas:string; key:string; pages:string[]; pitches:(number|null)[][]}[];
};
declare const __OBOE__: Index;
const performanceData = __OBOE__;
const {rate,step,seconds,notes,dances,takes,geometry} = performanceData;
const width = 115, audioWidth = rate * performanceData.rooms.length, stride = audioWidth + 298*width;
const el = <T extends HTMLElement = HTMLElement>(id:string) => document.getElementById(id) as T;
const play=el<HTMLButtonElement>("play"), seek=el<HTMLInputElement>("seek");
const venue=el<HTMLSelectElement>("room");
const focusScore=el<HTMLButtonElement>("focus");
const scrub=el<HTMLInputElement>("scrub"), slow=el<HTMLButtonElement>("slow");
const canvas=el<HTMLCanvasElement>("oboe"), plot=el<HTMLCanvasElement>("plot");
const roll=el<HTMLCanvasElement>("roll"), notice=el("notice");
const warning=notice.textContent!;
const stamp=(time:number)=>Math.floor(time/60)+":"+String(Math.floor(time)%60).padStart(2,"0");
const buttons=(name:string)=>Array.from(document.querySelectorAll<HTMLButtonElement>("[data-"+name+"]"));
const pressed=(button:HTMLElement,yes:boolean)=>button.setAttribute("aria-pressed",String(yes));
const names=["C","C♯","D","E♭","E","F","F♯","G","G♯","A","B♭","B"];
const pitchName=(midi:number)=>names[midi%12]+String(Math.floor(midi/12)-1);
const labels:Record<string,string[]>={
  instrument:["The instrument","Follow the silver pads down the cone. The first open hole helps set the length of the vibrating air column."],
  reed:["The double reed","Look between the cane tips. The slit narrows as the pressure drops across it. On contact the flow can stop."],
  bore:["Pressure in the bore","A wave travels down the cone and returns. Amber marks compression, cyan rarefaction. Ticks are 100 mm apart."],
  vents:["The vent lattice","The small register vents change which resonance speaks. Amber arrows point out of the bore, cyan arrows point in."],
};

let gas=0, room=0, view="instrument", position=0, token=0;
let stage:Awaited<ReturnType<typeof createOboeStage>>|undefined;
let context:AudioContext|undefined, playing=false, waiting=false;
let epoch=0, queuedTo=0, nextPage=0, fetching=false;
let inspecting=false, sliceStart=0, slowFrame=0, looping=false;
const active=new Set<AudioBufferSourceNode>();
const cache=new Map<string,Promise<Float32Array>>();
let display:Float32Array|undefined, onPage=-1;
const pageAt=(t:number)=>Math.min(Math.floor(t/step),Math.ceil(seconds/step)-1);

async function fetchPage(hash:string,page:number) {
  const response=await fetch("./"+hash+".bin");
  if(!response.ok) throw Error("Missing performance data");
  const bytes=await response.arrayBuffer();
  const digest=await crypto.subtle.digest("SHA-256",bytes);
  const hex=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,"0")).join("");
  if(hex!==hash) throw Error("Take verification failed");
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const values=new Float32Array(await new Response(stream).arrayBuffer());
  if(values.length!==Math.min(step,seconds-page*step)*stride || !values.every(Number.isFinite))
    throw Error("Damaged performance data");
  return values;
}
function load(page:number) {
  const hash=takes[gas]!.pages[page]!;
  if(!cache.has(hash)){
    if(cache.size>=5) cache.delete(cache.keys().next().value!);
    cache.set(hash,fetchPage(hash,page).catch(e=>{cache.delete(hash);throw e}));
  }
  return cache.get(hash)!;
}
function now(){
  return playing ? Math.min(queuedTo, Math.max(position,context!.currentTime-epoch)) : position;
}
function stop(){
  position=now(); token++;
  playing=waiting=fetching=false;
  for(const node of active) node.stop();
  active.clear();
  play.setAttribute("aria-label","Play");
  el("icon").setAttribute("d","M6 3L21 12L6 21Z");
}
function fail(e:unknown){
  stop();
  notice.textContent=String(e)+" · Playback stopped. Press play to retry.";
  el("load").textContent="Performance unavailable";
}
function enqueue(data:Float32Array,index:number) {
  const ctx=context!;
  const frames=rate*data.length/stride;
  const buffer=ctx.createBuffer(1,frames,rate), samples=buffer.getChannelData(0);
  for(let i=0;i<frames;i++){
    samples[i]=data[room*rate+i+Math.floor(i/rate)*(stride-rate)]!/performanceData.fs;
  }
  const node=ctx.createBufferSource();
  node.buffer=buffer;
  node.connect(ctx.destination);
  active.add(node);
  node.onended=()=>{node.disconnect();active.delete(node)};
  const offset=Math.max(0,position-index*step);
  node.start(epoch+index*step+offset,offset);
  queuedTo=index*step+frames/rate;
  nextPage=index+1;
}
// Queue from the audio clock. A network stall freezes both the score and
// the field at the end of the last complete page, then resumes at that sample.
async function ahead(){
  if(!playing || fetching || queuedTo>=seconds || queuedTo-now()>step+1) return;
  const own=token, page=nextPage;
  fetching=true;
  try{
    const data=await load(page);
    if(own!==token) return;
    if(context!.currentTime>=epoch+queuedTo){
      position=queuedTo;
      epoch=context!.currentTime+0.04-position;
    }
    enqueue(data,page);
    fetching=false;
  } catch(e){if(own===token) fail(e)}
}
async function start(at:number,run:boolean) {
  stop();
  const own=token;
  position=Math.max(0,Math.min(at,seconds));
  inspecting=looping=false;
  scrub.hidden=true;
  slow.textContent="Inspect at 1/100 speed";
  pressed(slow,false);
  const page=pageAt(position);
  waiting=run;
  notice.textContent=warning;
  el("load").textContent="Loading performance…";
  seek.value=String(position);
  if(run){
    play.setAttribute("aria-label","Pause");
    el("icon").setAttribute("d","M5 4H10V20H5ZM14 4H19V20H14Z");
  }
  try {
    if(run){
      context??=new AudioContext({sampleRate:rate});
      await context.resume();
      if(own!==token)return;
    }
    const data=await load(page);
    if(own!==token)return;
    display=data; onPage=page;
    el("load").textContent="";
    if(run && position<seconds){
      epoch=context!.currentTime+0.055-position;
      playing=true; waiting=false;
      enqueue(data,page);
      void ahead();
    } else stop();
    paint();
  } catch(e){if(own===token)fail(e)}
}
function choose(name:string){
  view=name;
  buttons("view").forEach(b=>pressed(b,b.dataset.view===name));
  const [topic,caption]=labels[name]!;
  el("topic").textContent=topic!;
  el("caption").textContent=caption!;
  paint();
}
const estimates=takes.map(take=>take.pitches.map(series=>series.map((f,i)=>f===null ? null :
  1200*Math.log2(f/440)-100*(notes[i]![2]-69))));
let misses=estimates[gas]![room]!;
function summarize(){
  misses=estimates[gas]![room]!;
  const large=misses.filter(x=>x!==null && Math.abs(x)>150).length;
  const unknown=misses.filter(x=>x===null).length;
  el("jump").toggleAttribute("disabled",!large);
  el("comparison").textContent=venue.options[room]!.text+" · "+large+" of "+misses.length+" mic estimates differ by over 150 cents · "+unknown+" unclear";
  el("credit").textContent="fs-wind-live · 288 kHz · "+takes[gas]!.key.slice(0,16);
}
function drawing(c:HTMLCanvasElement){
  const scale=Math.min(2,devicePixelRatio);
  const w=c.clientWidth, h=c.clientHeight;
  if(c.width!==Math.round(w*scale)||c.height!==Math.round(h*scale)){
    c.width=Math.round(w*scale); c.height=Math.round(h*scale);
  }
  const ctx=c.getContext("2d")!;
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  return {ctx,w,h};
}
function trace(data:Float32Array,offset:number) {
  const {ctx,w,h}=drawing(plot);
  const sample=(i:number,j:number)=>data[offset+i*width+j]!;
  let shut=0;
  for(let i=0;i<240;i++) if(sample(i,2)<=0){
    ctx.fillStyle="#bf58251b";
    ctx.fillRect(w*i/240,0,w/240,h);
    shut++;
  }
  for(const j of [2,1]){
    const centre=h*(j===2?.38:.75);
    ctx.fillStyle="#c7ceca";ctx.fillRect(0,centre,w,1);
    ctx.strokeStyle=j===2?"#a04d28":"#086c82";
    ctx.beginPath();
    for(let i=0;i<240;i++){
      const value=sample(i,j)*(j===2?750:0.22/30000);
      ctx.lineTo(w*i/239,centre-h*value);
    }
    ctx.stroke();
  }
  el("contact").textContent=Math.round(100*shut/240)+"% shut";
  if(inspecting){
    ctx.fillStyle="#163541";
    ctx.fillRect(w*slowFrame/240,0,1,h);
  }
}
let closeUp=false;
function timeline(t:number){
  const {ctx,w,h}=drawing(roll);
  const span=closeUp?Math.min(seconds,w<490?4:8):seconds;
  if(!dragging){
    const a=Math.max(0,Math.min(seconds-span,t-span/3));
    seek.min=String(a);
    seek.max=String(a+span);
    seek.value=String(t);
  }
  const left=Number(seek.min);
  const x=(f:number)=>(f/rate-left)*w/span;
  const scale=w/(rate*span);
  let label="Rest";
  for(const [i,n] of notes.entries()){
    const [frame,len,pitch]=n;
    if(x(frame+len)<0)continue;
    if(x(frame)>w)break;
    const active=frame<=t*rate && frame+len>t*rate;
    const y=h-(pitch-60)*h/35;
    if(closeUp && active){
      ctx.fillStyle="#eddccb";
      ctx.fillRect(x(frame),0,len*scale,h);
    }
    ctx.fillStyle=frame<=t*rate?"#a14825":"#496d75";
    ctx.fillRect(x(frame),y,Math.max(1,len*scale-(closeUp?1:0)),3);
    if(closeUp && len*scale>=22){
      ctx.font="10px monospace";
      ctx.fillText(pitchName(pitch),x(frame)+1,y>13?y-3:y+13);
    }
    const cents=misses[i]!;
    if(cents!==null && Math.abs(cents)>150){
      ctx.fillStyle="#b65328"; ctx.fillRect(x(frame),h-4,2,4);
    }
    if(active){
      const hz=takes[gas]!.pitches[room]![i];
      label=(n[3]?"Bar "+n[3]:"Pickup")+" · "+(w>=310?"Score ":"")+pitchName(pitch)+" · Mic "+(hz?Math.round(hz)+" Hz":"—");
    }
  }
  for(const [,f] of dances){
    ctx.fillStyle="#a8b4ae";
    ctx.fillRect(x(f),0,1,h);
  }
  ctx.fillStyle="#122b35";
  ctx.fillRect(Math.min(w-2,x(t*rate)),0,2,h);
  if(!dragging)el("clock").textContent=stamp(t);
  el("note").textContent=label;
  const movement=dances.filter(d=>d[1]<=t*rate).length-1;
  buttons("dance").forEach((b,i)=>pressed(b,i===movement));
}
function zoomScore(on:boolean){
  closeUp=on;
  pressed(focusScore,on);
  focusScore.textContent=on?"Full":"Phrase";
  focusScore.setAttribute("aria-label",on?"Show the full score":"Zoom the score to the current phrase");
  paint();
}
let dragging=false, lastT=-1, loadingPage=-1;
function paint(){
  if(!stage || !display) return;
  const time=Math.min(now(),seconds-1/rate);
  const page=pageAt(time);
  if(onPage!==page){
    const own=token;
    if(loadingPage===page)return;
    loadingPage=page;
    load(page).then(data=>{
      if(own!==token || page!==pageAt(now()))return;
      display=data;onPage=page;paint();
    }).catch(e=>{if(own===token)fail(e)}).finally(()=>{loadingPage=-1});
    return;
  }
  const second=Math.floor(time), index=Math.floor((time-second)*60);
  const base=(second-page*step)*stride+audioWidth;
  // Row 30 and row 230 belong to both clocks (0.500 and 0.51666…).
  const row=inspecting?30+slowFrame:index<=30?index:index===31?230:index+238;
  const stampTime=inspecting?second+0.5+slowFrame/12000:second+index/60;
  const p=display.subarray(base+row*width,base+(row+1)*width);
  stage.draw(view,p);
  el("slit").textContent=Math.round(p[2]!*1e6)+" µm";
  el("pressure").textContent=(p[1]!/1000).toFixed(2)+" kPa";
  el("flow").textContent=(Math.round(p[3]!*1e7)/10).toFixed(1)+" mL/s";
  el("pads").textContent=p.subarray(5,28).filter(v=>v>=0.5).length+" / 23";
  el("stamp").textContent=stampTime.toFixed(4)+" s";
  el("slice").textContent=stamp(second)+".500";
  trace(display,base+30*width);
  if(!playing || closeUp || Math.abs(time-lastT)>.06){
    timeline(inspecting?stampTime:time);
    lastT=time;
  }
}
function loop(){
  if(playing){
    if(now()>=seconds) {stop();paint()}
    else paint();
  } else if(looping){
    slowFrame=Math.floor((performance.now()-sliceStart)*0.12)%240;
    scrub.value=String(slowFrame);
    paint();
  }
  requestAnimationFrame(loop);
}
function toggle(){
  if(playing || waiting) {stop();el("load").textContent="";paint()}
  else void start(position>=seconds?0:position,true);
}
function init(){
  el("total").textContent=stamp(seconds);
  seek.max=String(seconds);
  focusScore.onclick=()=>zoomScore(!closeUp);
  const passages:[string,number,number,string][]=[
    ["Allemande · First breath",0,9,"reed"],
    ["Allemande · The leap to high A",180,185,"bore"],
    ["Corrente · The rising scale",189,212,"vents"],
    ["Sarabande · The long F",321,362,"reed"],
    ["Bourrée · The opening pickup",483,536,"instrument"],
    ["Bourrée · The final release",569,618,"bore"],
  ];
  for(const [title,at,source,camera] of passages){
    if(at>=seconds)continue;
    const row=document.createElement("div"), titleEl=document.createElement("span");
    titleEl.textContent=title;
    const listen=document.createElement("button"), reference=document.createElement("a");
    listen.textContent="▶ "+stamp(at);
    listen.setAttribute("aria-label","Play "+title);
    listen.onclick=()=>{
      choose(camera);
      zoomScore(true);
      void start(at,true);
      play.focus({preventScroll:true});
      canvas.parentElement?.scrollIntoView({block:"start"});
    };
    reference.href="https://www.youtube.com/watch?v=yBP2V7-Uuw8&t="+source+"s";
    reference.textContent="Park "+stamp(source)+" ↗";
    reference.setAttribute("aria-label","Open Park’s performance of "+title);
    reference.target="_blank";
    reference.rel="noopener noreferrer";
    row.append(titleEl,listen,reference);
    el("passages").append(row);
  }
  dances.forEach(([name,frame],i)=>{
    const b=document.createElement("button");
    b.dataset.dance=String(i);
    b.innerHTML="<i>"+["I","II","III","IV"][i]+"</i>"+name;
    b.onclick=()=>void start(frame/rate,playing||waiting);
    el("dances").append(b);
  });
  buttons("view").forEach(b=>b.onclick=()=>choose(b.dataset.view!));
  venue.selectedIndex=room;
  venue.onchange=()=>{
    room=venue.selectedIndex;
    summarize();
    if(inspecting) paint();
    else void start(now(),playing||waiting);
  };
  buttons("gas").forEach((b,i)=>b.onclick=()=>{
    if(gas===i)return;
    const run=playing||waiting;
    stop();
    gas=i; onPage=-1; display=undefined;
    buttons("gas").forEach((v,j)=>pressed(v,j===gas));
    summarize();
    void start(position,run);
  });
  summarize();
  el("jump").onclick=()=>{
    const from=now()+0.45;
    const points=notes.filter((_,i)=>Math.abs(misses[i]??0)>150);
    const target=points.find(n=>n[0]/rate>from)??points[0];
    if(target)void start(target[0]/rate-0.4,true);
  };
  el("reset").onclick=()=>stage?.reset();
  play.onclick=toggle;
  seek.onpointerdown=()=>{dragging=true};
  seek.onpointerup=seek.onpointercancel=()=>{dragging=false};
  seek.oninput=()=>{dragging=true;el("clock").textContent=stamp(seek.valueAsNumber)};
  seek.onchange=()=>{dragging=false;void start(seek.valueAsNumber,playing||waiting)};
  slow.onclick=()=>{
    if(inspecting){void start(position,false);return}
    stop();
    // The first 500 ms cover only preparation behind the tongue.
    if(position<1 && onPage===0)position=1;
    inspecting=looping=true; sliceStart=performance.now();
    scrub.hidden=false;
    slow.textContent="Return to performance";
    pressed(slow,true);
    if(view==="instrument")choose("reed");
  };
  scrub.oninput=()=>{looping=false;slowFrame=scrub.valueAsNumber;paint()};
  window.addEventListener("keydown",e=>{
    if(e.code==="Space" && !e.repeat && !play.disabled && !(e.target instanceof HTMLButtonElement || e.target instanceof HTMLInputElement || e.target===venue)){
      e.preventDefault(); toggle();
    }
  });
  window.addEventListener("resize",paint);
  window.addEventListener("pagehide",()=>{stop();looping=false});
  canvas.parentElement!.addEventListener("oboe-renderer",e=>{el("renderer").textContent=(e as CustomEvent<string>).detail});
  choose(view);
}
init();
createOboeStage(canvas,geometry).then(async result=>{
  stage=result;
  // Begin with the instrument at rest. Playback always starts on the
  // selected sample, including all preparation before the first note.
  await start(position,false);
  play.disabled=false;
  setInterval(()=>void ahead(),150);
  requestAnimationFrame(loop);
}).catch(e=>{
  el("load").textContent="3D view unavailable · "+String(e);
  notice.textContent="Check WebGPU or WebGL 2 support.";
});
