import "./performance.css";
import {rate,tick,ticksPerSecond} from "./jig.ts";
import {columns,type Variant} from "./take.ts";
import {decode,verify,unpack,type Take,type Program} from "./archive.ts";
import {stage} from "./recitalStage.ts";
import type {View as CameraView} from "./model.ts";
type View=Exclude<CameraView,"radiation">;

declare const __WHISTLE__:Program;
const program=__WHISTLE__;
const {notes,ticks}=program;
const byId=(id:string)=>document.getElementById(id)!;
const put=(id:string,s:string)=>{
  const el=byId(id);
  if(el.textContent!==s) el.textContent=s;
};
const buttons=(attribute:string)=>Array.from(document.querySelectorAll<HTMLButtonElement>("["+attribute+"]"));
const play=byId("play") as HTMLButtonElement;
const seek=byId("seek") as HTMLInputElement;
const score=byId("score") as HTMLCanvasElement;
const ports=Array.from({length:6},()=>{
  const mark=document.createElement("span"),dot=document.createElement("i");
  mark.append(dot); byId("ports").append(mark); return dot;
});
const times=(t:number)=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
const describe={
  whistle:"Clare D · drag to rotate",
  holes:"Copper marks coverage · flow out in mL/s",
  edge:"Jet centre line · 5.3 mm from exit to edge",
  column:"Bore pressure · blue −1 kPa / dark 0 / gold +1 kPa",
};
const cache=new Map<Variant,Promise<Take>>();
function load(v:Variant) {
  if(!cache.has(v)) cache.set(v,unpack(program[v]).then(b=>decode(program,v,b)).catch(e=>{
    cache.delete(v); throw e;
  }));
  return cache.get(v)!;
}

let current:Take|undefined;
let scene:Awaited<ReturnType<typeof stage>>|undefined;
let view:View="whistle";
let clock:AudioContext|undefined;
let source:AudioBufferSourceNode|undefined;
let origin=0,offset=0,last=-1,requestId=0,intent=0;
let wanted:Variant="breath";
const buffers=new WeakMap<Take,AudioBuffer>();
const total=ticks*tick;
seek.max=String(ticks-1);
put("length",times(total/rate));
const parts=notes.filter(n=>n.beat===0 && (n.bar===0 || n.bar%8===1));
byId("sections").style.gridTemplateColumns=parts.map((n,i)=>((parts[i+1]?.start??ticks)-n.start)+"fr").join(" ");
const chapters=parts.map((n,i)=>{
  const b=document.createElement("button");
  b.textContent=i?n.part+(i%2?"":"′"):"♪";
  b.setAttribute("aria-label",i?"Go to bar "+n.bar:"Restart");
  b.title=i?"Bar "+n.bar:"Call";
  b.onclick=()=>move(n.start*tick);
  byId("sections").append(b);
  return b;
});

function paintScore() {
  const g=score.getContext("2d")!;
  const scale=Math.min(devicePixelRatio,2);
  const w=score.width=Math.round(score.clientWidth*scale);
  const h=score.height=Math.round(score.clientHeight*scale);
  const pitches=["F♯5","G5","A5","B5","D6","E6","F♯6","G6","A6","B6"];
  for(const n of notes) {
    g.fillStyle=n.part.startsWith("B")?"#f6cb88":"#8cdcc7";
    g.fillRect(w*n.start/ticks,(9-pitches.indexOf(n.name))*h/10,
      Math.max(1,w*(n.end-n.start)/ticks-.4*scale),.09*h);
  }
}
new ResizeObserver(paintScore).observe(score);
function now() {
  if(!source || !clock) return offset;
  const t=clock.getOutputTimestamp?.().contextTime;
  const audible=t && t<=clock.currentTime?t:clock.currentTime;
  return Math.min(total-1,offset+Math.max(0,Math.floor((audible-origin)*rate)));
}
function update(force=false) {
  const frame=Math.floor(now()/tick);
  if(!current || (!force && frame===last)) return;
  last=frame;
  const row=current.fields.subarray(frame*columns,(frame+1)*columns);
  const note=notes.find(n=>frame>=n.start && frame<n.end);
  seek.value=String(frame);
  byId("line").style.left=100*frame/ticks+"%";
  put("frame",String(frame));
  put("position",times(frame/ticksPerSecond));
  put("pitch",note?.name??"—");
  put("gesture",note?.gesture??"rest");
  put("drive",row[0]!.toFixed(0));
  put("speed",row[2]!.toFixed(1));
  const edge=view==="edge";
  put("probe",edge?"Jet tip":"Dipole");
  const value=row[edge?7:10]!*1000;
  put("value",Math.abs(value)<.005?"0.00":value.toFixed(2));
  put("unit",edge?"mm":"mN");
  for(const [j,dot] of ports.entries()) {
    const i=5-j,opening=row[152+i]!;
    dot.style.transform="scale("+Math.sqrt(Math.max(0,1-opening))+")";
    const q=Math.round(row[158+i]!*1e6);
    dot.parentElement!.title="Hole "+(i+1)+" · "+Math.round(100*opening)+"% open · "+q+" mL/s";
  }
  put("legend",describe[view]);
  for(const [i,b] of chapters.entries()) {
    const active=frame>=parts[i]!.start && frame<(parts[i+1]?.start??ticks);
    if(b.getAttribute("aria-current")!==String(active)) b.setAttribute("aria-current",String(active));
  }
  scene?.show(view,row);
  byId("stage").dataset.frame=String(frame);
}
function animate() {
  if(!source) return;
  update();
  requestId=requestAnimationFrame(animate);
}
function icon(playing:boolean) {
  play.setAttribute("aria-label",playing?"Pause":"Play");
  play.querySelector("path")!.setAttribute("d",playing?"M5 4h5v16H5zM14 4h5v16h-5z":"M6 3L21 12 6 21Z");
}
function pause() {
  intent++;
  if(!source) return;
  offset=now();
  cancelAnimationFrame(requestId);
  source.onended=null;
  source.stop();
  source.disconnect();
  source=undefined;
  icon(false);
  update(true);
}
function begin() {
  if(!clock || !current || source) return;
  const node=clock.createBufferSource();
  let buffer=buffers.get(current);
  if(!buffer) {
    buffer=clock.createBuffer(1,total,rate);
    buffer.getChannelData(0).set(current.pcm);
    buffers.set(current,buffer);
  }
  node.buffer=buffer;
  node.connect(clock.destination);
  node.onended=()=>{
    if(source!==node) return;
    source=undefined; node.disconnect(); icon(false);
    cancelAnimationFrame(requestId); offset=0; update(true);
  };
  window.frameElement?.dispatchEvent(new Event("studio-play"));
  origin=clock.currentTime;
  node.start(origin,offset/rate);
  source=node;
  icon(true);
  animate();
}
async function start() {
  if(!current) return;
  const ticket=++intent;
  try {
    clock??=new AudioContext({sampleRate:rate});
    await clock.resume();
    if(intent===ticket) begin();
  } catch(e) { put("status","Playback failed. "+String(e)); }
}
function move(sample:number) {
  const resume=!!source;
  pause();
  offset=Math.max(0,Math.min(total-1,sample));
  update(true);
  if(resume) begin();
}
play.onclick=()=>source?pause():void start();
window.frameElement?.addEventListener("studio-pause",pause);
if(window.frameElement) {
  const frame=window.frameElement as HTMLElement;
  new ResizeObserver(()=>{frame.style.height=document.querySelector("main")!.offsetHeight+"px";})
    .observe(document.querySelector("main")!);
}
window.addEventListener("pagehide",pause);
seek.oninput=()=>move(Number(seek.value)*tick);
byId("prev").onclick=()=>{pause();move((Math.floor(offset/tick)-1)*tick);};
byId("next").onclick=()=>{pause();move((Math.floor(offset/tick)+1)*tick);};
byId("in").onclick=()=>scene?.adjust(1.25);
byId("out").onclick=()=>scene?.adjust(.8);
byId("reset").onclick=()=>scene?.adjust(0);
function choose(next:View) {
  view=next;
  for(const b of buttons("data-view")) b.setAttribute("aria-pressed",String(b.dataset.view===view));
  update(true);
}
for(const b of buttons("data-view")) b.onclick=()=>choose(b.dataset.view as View);
for(const [id,name,gesture] of [["low","G5","slur"],["high","G6","slur"],["roll","G6","roll"]] as const) {
  const n=notes.find(n=>n.name===name && n.gesture===gesture)!;
  byId(id).onclick=()=>{
    pause();
    choose(id==="roll"?"holes":"column");
    move((n.start+(id==="roll"?53:Math.floor((n.end-n.start)*.55)))*tick);
  };
}
async function select(v:Variant) {
  wanted=v;
  put("status",v==="ambient"?"Loading the dry-air solve…":"Loading the warm-air solve…");
  try {
    const take=await load(v);
    if(v!==wanted) return;
    const playing=!!source;
    if(playing) pause();
    current=take;
    for(const button of buttons("data-air")) button.setAttribute("aria-pressed",String(button.dataset.air===v));
    byId("stage").dataset.take=take.digest;
    put("identity","SHA-256 · geometry, microphone and probes · "+take.digest);
    update(true);
    if(playing) begin();
    play.disabled=false;
    put("status","");
    if(v==="breath" && !(navigator as Navigator & {connection?:{saveData?:boolean}}).connection?.saveData)
      void load("ambient").catch(()=>{}); // retry on demand
  } catch(e) {
    if(v===wanted) put("status",String(e)+". Select the air setting to retry.");
  }
}
for(const b of buttons("data-air")) b.onclick=()=>void select(b.dataset.air as Variant);
async function openStudio() {
  const head=unpack(program.heads).then(b=>verify(program.heads,b));
  const [data,take]=await Promise.all([head,load("breath")]);
  scene=await stage(byId("stage"),byId("renderer"),take.geometry,data);
  update(true);
  document.body.dataset.ready="true";
}
void select("breath");
void openStudio().catch(e=>{
  console.error(e);
  put("renderer","3D unavailable · "+String(e));
});
