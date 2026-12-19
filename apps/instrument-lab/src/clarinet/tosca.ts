import "./tosca.css";
import { Engine, FLOW, KEYS, WIDTH, STRIDE, RATE, HOLES } from "./engine";
import { stage } from "./toscaStage";

type Take={flags:number;files:Record<string,string>};
declare const __TOSCA__: {
  score:{frame:number;end:number;written:string;concert:string;attack:string}[];
  frames:number;rate:number;width:number;interval:number;burst:number;starts:number[];takes:Take[];
};
const {score,frames,rate,width,interval,burst,starts,takes}=__TOSCA__;
const duration=frames/rate, rows=Math.ceil(frames/interval);
const get=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const seek=get<HTMLInputElement>("seek"), play=get<HTMLButtonElement>("play");
const slow=get<HTMLButtonElement>("slow"), moment=get<HTMLSelectElement>("moment");
const tell=(text:string)=>get("status").textContent=text;
const frame=window.frameElement as HTMLIFrameElement|null;
get("moment").toggleAttribute("disabled",true);
if(frame && new URLSearchParams(location.search).has("embed")){
  document.body.classList.add("embed");
  const main=document.querySelector("main")!;
  new ResizeObserver(()=>{frame.style.height=Math.ceil(main.getBoundingClientRect().height)+"px";}).observe(main);
}

async function digest(bytes:BufferSource) {
  const sum=await crypto.subtle.digest("SHA-256",bytes);
  return [...new Uint8Array(sum)].map(x=>x.toString(16).padStart(2,"0")).join("");
}
async function read(take:Take,key:string,count:number) {
  const id=take.files[key]!;
  const inline=document.getElementById(id);
  let bytes:ArrayBuffer;
  if(inline) {
    const raw=atob(inline.textContent!);
    const a=new Uint8Array(raw.length);
    for(let k=0;k<a.length;k++) a[k]=raw.charCodeAt(k);
    bytes=a.buffer;
  } else {
    const response=await fetch("./"+id+".f32");
    if(!response.ok)throw Error("Missing "+key);
    bytes=await response.arrayBuffer();
  }
  if(bytes.byteLength!==4*count || await digest(bytes)!==id)throw Error("Mismatched "+key);
  return new Float32Array(bytes);
}
const probes=async (take:Take)=>{
  const [field,sweep]=await Promise.all([
    read(take,"field",(rows+starts.length*burst)*width),read(take,"sweep",frames/STRIDE*3)]);
  return {samples:Array.from({length:field.length/width},(_,k)=>field.subarray(k*width,(k+1)*width)),sweep};
};
async function listen(take:Take,mic:string) {
  const pressure=await read(take,mic,frames);
  const audio=new AudioBuffer({length:frames,numberOfChannels:1,sampleRate:rate});
  const pcm=audio.getChannelData(0);
  for(let i=0;i<frames;i++) pcm[i]=pressure[i]!/20;
  return audio;
}
function cached<T>(load:()=>Promise<T>) {
  let task:Promise<T>|undefined;
  return ()=>task??=load().catch(error=>{task=undefined;throw error;});
}
const library=takes.map(t=>({fields:cached(()=>probes(t)),
  recital:cached(()=>listen(t,"recital")), broad:cached(()=>listen(t,"broad"))}));
type Fields=Awaited<ReturnType<typeof probes>>;
let readings:Fields, audio:AudioBuffer, draw:Awaited<ReturnType<typeof stage>>|undefined;
let ctx:AudioContext|undefined, voice:AudioBufferSourceNode|undefined;
let paused=0, origin=0, slowStart=0, frozen=false, pending=0;
let air=0, mic:"recital"|"broad"="recital";
const now=()=>voice?Math.min(duration,ctx!.currentTime-origin):paused;
function pause() {
  paused=now();
  if(voice) {voice.onended=null;voice.stop();voice.disconnect();voice=undefined;}
  play.setAttribute("aria-label","Play");
  play.querySelector("path")!.setAttribute("d","M6 3L21 12L6 21Z");
}
function start() {
  if(!ctx || !audio)return;
  frame?.dispatchEvent(new Event("studio-play"));
  if(paused>=duration)paused=0;
  voice=ctx.createBufferSource();
  voice.buffer=audio;
  voice.connect(ctx.destination);
  origin=ctx.currentTime-paused;
  voice.onended=()=>{pause();paused=duration;};
  voice.start(0,paused);
  play.setAttribute("aria-label","Pause");
  play.querySelector("path")!.setAttribute("d","M5 4H10V20H5ZM14 4H19V20H14Z");
}
function microscope(on:boolean) {
  frozen=on;
  slow.setAttribute("aria-pressed",String(on));
  slow.textContent=on?"Exit slow motion":"Slow motion";
  if(on){pause();slowStart=performance.now();}
  else get("info").textContent="Select slow motion to follow 30 milliseconds of the solve in silence.";
}
function jump(t:number) {
  const playing=!!voice;
  pause();microscope(false);paused=t;
  if(playing && t<duration) start();
}
play.onclick=()=>{
  if(voice){pause();return;}
  microscope(false);
  ctx??=new AudioContext({sampleRate:rate});
  void ctx.resume().catch(()=>{pause();tell("Audio was blocked. Press play to retry.");});
  start();
};
seek.oninput=()=>jump(seek.valueAsNumber);
get("home").onclick=()=>jump(0);
frame?.addEventListener("studio-pause",pause);
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
window.addEventListener("pagehide",pause);
const moments=["Opening","The break","High A","Reattack","Soft entry","Last note"];
starts.forEach((f,i)=>moment.add(new Option(moments[i]+" · "+(f/rate).toFixed(2)+" s")));
moment.onchange=()=>microscope(true);
slow.onclick=()=>microscope(!frozen);

function buttons() {
  for(const b of document.querySelectorAll<HTMLButtonElement>("[data-air],[data-mic]"))
    b.setAttribute("aria-pressed",String(b.dataset.air===String(air)||b.dataset.mic===mic));
}
async function choose(next:number,listener:typeof mic) {
  const ticket=++pending, target=library[next]!;
  tell("Checking the performance…");
  try {
    const [fields,buffer]=await Promise.all([target.fields(),target[listener]()]);
    if(ticket!==pending)return;
    const playing=!!voice;
    pause();
    readings=fields;audio=buffer;air=next;mic=listener;buttons();
    play.disabled=slow.disabled=moment.disabled=false;
    if(playing)start();
    tell("");
    paint();
  } catch(e) {
    if(ticket===pending)tell("Could not verify this take. "+String(e));
  }
}
document.querySelectorAll<HTMLButtonElement>("[data-air]").forEach(b=>{
  b.onclick=()=>void choose(Number(b.dataset.air),mic);
});
document.querySelectorAll<HTMLButtonElement>("[data-mic]").forEach(b=>{
  b.onclick=()=>void choose(air,b.dataset.mic as typeof mic);
});

// Fixed physical axes for both takes. No peak rescaling between frames.
function plot(id:string) {
  const canvas=get<HTMLCanvasElement>(id), g=canvas.getContext("2d")!;
  const w=canvas.clientWidth,h=canvas.clientHeight,d=devicePixelRatio;
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  }
  g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);
  g.fillStyle="#ffffff12";
  for(let k=1;k<4;k++)g.fillRect(0,h*k/4,w,1);
  return {g,w,h};
}
function timeline(f:number,sounding:boolean) {
  const {g,w,h}=plot("roll");
  let current="—";
  for(let i=0;i<score.length;i++){
    const note=score[i]!,next=note.end;
    const active=f>=note.frame && f<next && sounding;
    if(active)current=note.concert.replace("#","♯");
    const n=note.concert, x=note.frame*w/frames;
    const semitone="C D EF G A B".indexOf(n[0]!)+Number(n.includes("#"))+12*Number(n.at(-1));
    const y=h-9-(semitone-54)*(h-18)/15;
    g.fillStyle=active?"#fff4d4":note.frame<=f?"#e7b260":"#82a1a6";
    g.fillRect(x,y-2,Math.max(1,(next-note.frame)*w/frames-1.5),active?6:3.5);
  }
  g.fillStyle="#ffdc98";g.fillRect(Math.min(w-2,w*f/frames),0,2,h);
  get("concert").textContent=current;
}

function graphs(row:Float32Array,f:number) {
  const {sweep}=readings, last=Math.floor(f/STRIDE);
  const reed=plot("reed"), loop=plot("loop"),bars=plot("bars");
  const cyan="#8ce3d8",gold="#f4c987";
  for(const [graph,phase] of [[reed,false],[loop,true]] as const){
    const {w,h,g}=graph;
    g.lineWidth=1.6;g.strokeStyle=phase?gold:cyan;g.beginPath();
    let x=0,y=0;
    for(let j=Math.max(0,last-72);j<=last;j++){
      x=4+(w-8)*(phase?sweep[j*3]!/6000:1-(last-j)/72);
      y=h-5-(h-10)*(phase?sweep[j*3+1]!/.00021:sweep[j*3+2]!/.00045);
      g.lineTo(x,y);
    }
    g.stroke();g.beginPath();g.arc(x,y,3,0,Math.PI*2);g.fillStyle="#ffeed5";g.fill();
  }
  const {g,w,h}=bars, step=w/25;
  let open=0;
  for(let k=0;k<=HOLES;k++){
    const flow=k===HOLES?row[11]!:row[FLOW+k]!;
    const x=(k+.5)*step;
    if(k<HOLES){
      const lift=row[KEYS+k]!;
      if(lift>.5) open++;
      g.beginPath();g.arc(x,5,3,0,Math.PI*2);
      g.strokeStyle="#93adb4";g.stroke();
      g.fillStyle="rgba(140,227,216,"+lift+")";g.fill();
    }
    g.fillStyle=flow>=0?gold:cyan;
    g.fillRect(x-step*.32,h*.55,step*.64,-Math.sign(flow)*42*Math.sqrt(Math.abs(flow)/.0016));
  }
  g.fillStyle="#829195";g.fillRect(0,h*.55,w,1);
  get("gap").textContent=(row[2]!*1e6).toFixed(0)+" µm";
  get("jet").textContent=(row[4]!*1e6).toFixed(0)+" mL/s";
  get("flow").textContent=open+" open";
}

let previous:Float32Array|undefined;
function paint() {
  if(!readings)return;
  const m=moment.selectedIndex;
  const at=Math.min(frames-1,Math.max(0,Math.round(now()*rate)));
  const offset=Math.floor((performance.now()-slowStart)*.03)%burst;
  const index=frozen?rows+m*burst+offset:Math.floor(at/interval);
  const f=frozen?starts[m]!+offset*STRIDE:index*interval, row=readings.samples[index]!;
  if(previous!==row){
    const t=(frozen?f:at)/rate;
    seek.valueAsNumber=t;
    get("time").textContent=Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
    timeline(f,row[0]!>1000);
    graphs(row,f);
    if(frozen)get("info").textContent="Silent · 1/200 speed · "+(f/rate).toFixed(5)+" s · sample "+(offset+1)+" / "+burst;
    previous=row;
  }
  void draw?.(row).catch(e=>{draw=undefined;tell("3D unavailable. "+String(e));});
}
function tick(){paint();requestAnimationFrame(tick);}
async function open() {
  if(rate!==RATE||width!==WIDTH)throw Error("Unexpected probe layout");
  const player=await Engine.load();
  const profile=player.configure({flags:takes[0]!.flags,opening:.0004,pressure:0,follow:false});
  const shape=await digest(profile.layout.slice().buffer);
  if(!takes.every(t=>t.files.layout===shape))throw Error("Geometry does not match the performance");
  void stage(profile).then(update=>{draw=update;}).catch(e=>{
    get("renderer").textContent="3D unavailable · audio and probes only";console.error(e);
  });
  new ResizeObserver(()=>{previous=undefined;}).observe(get("roll"));
  tick();
  await choose(0,"recital");
  if(readings){
    // Warm the alternate solve in the background. No second AudioContext.
    for(const source of library) for(const load of [source.fields,source.broad,source.recital])
      void load().catch(()=>{ /* a manual selection can retry */ });
  }
}
void open().catch(e=>tell("Unable to open the performance. "+String(e)));
