import "./recitalRenderer.css"; // Keep the lazy stage free of stylesheet round trips.
import type {start} from "./violinStage";
import type {Layer} from "./celloHands";
import type {Gesture} from "./celloPlayer";
import {barEnd,catalog,field,recording,palette,names,transferTime,volumeFlow,type Field,type Cycle,type Meta} from "./violinReplay";
import {bandInspector,compareD,exchange,places,plan,score,scopes,tour} from "./violinLessons";
import {resonances,powerText} from "./violinRadiation";
import {timelineKeys} from "./handling";
import {LineError,onLine,program} from "./insist";
type Take=Field & {player:HTMLAudioElement;variant:number;mic:number};
const el=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const setup=el<HTMLSelectElement>("setup"), jump=el<HTMLSelectElement>("jump");
const scrub=el<HTMLInputElement>("time"), play=el<HTMLButtonElement>("play");
const stagePlay=el<HTMLButtonElement>("stagePlay");
const canvas=el<HTMLCanvasElement>("model"), status=el("status");
const seek=el<HTMLCanvasElement>("envelope"), trace=el<HTMLCanvasElement>("trace");
const buttons=Array.from(document.querySelectorAll<HTMLButtonElement>("#views button"));
const mode=el<HTMLSelectElement>("mode");
const partial=el<HTMLSelectElement>("partial"),map=resonances();
const bands=bandInspector();
const seat=el<HTMLSelectElement>("seat"),speed=el<HTMLSelectElement>("speed");
const compareBar=el<HTMLInputElement>("compareBar");
const woodLoop=el<HTMLButtonElement>("playWood"),goldLoop=el<HTMLButtonElement>("playGold");
const measureNo=el<HTMLSelectElement>("measureNo"),span=el<HTMLSelectElement>("span");
const pin=Array.from(document.querySelectorAll<HTMLButtonElement>("#pin button"));
const digit=el<HTMLSelectElement>("whichFinger");
const pulls=["#ff8767","#ffbd72","#6ddac1","#edafc2"].map(ink=>{
  const span=document.createElement("span"),label=document.createTextNode(""),load=document.createElement("b");
  span.style.setProperty("--ink",ink);
  span.append(label,load);el("tension").append(span);
  return {span,label,load};
});
function inspectPad(g:Gesture,left:boolean){
  const hand=left?g.left:g.right;
  // The supporting thumb carries the combined reaction. Compare the
  // other four unless the listener explicitly requests the thumb.
  let id=Number(digit.value);
  if(id<0){
    id=0;
    for(let i=1;i<4;i++)if(hand[i]!.force>hand[id]!.force)id=i;
  }
  const f=hand[id]!,thumb=id===4;
  const site=left?thumb?"Neck":names.filter((_,i)=>f.mask&(1<<i)).join("+"):"Bow";
  el("padSite").textContent=digit.options[id+1]!.text+" · "+(f.force>0&&site?site+" ":"")+f.force.toFixed(2)+" N";
  el("indentation").textContent=(f.depth*1000).toFixed(2)+" mm";
  el("joints").textContent=thumb?"CMC · MCP · IP":"MCP · PIP · DIP";
  el("flexion").textContent=f.angles.map(a=>Math.round(a*180/Math.PI)+"°").join(" · ");
  const labels=thumb?["FPL","FPB","EPL","OP"]:["FDP","FDS","ED","Lumb."];
  const muscles=thumb?["Flexor pollicis longus","Flexor pollicis brevis","Extensor pollicis longus","Opponens pollicis"]:
    ["Flexor digitorum profundus","Flexor digitorum superficialis","Extensor digitorum","Lumbrical"];
  pulls.forEach(({span,label,load},i)=>{
    const t=f.pulls[i]!;
    span.title=muscles[i]!;
    span.style.setProperty("--pull",String(Math.min(1,t/30)));
    label.data=labels[i]!;
    load.textContent=t.toFixed(1)+" N";
  });
  return digit.value==="-1"&&f.force===0?undefined:id;
}
const pressed=(id:string)=>el(id).getAttribute("aria-pressed")==="true";
const press=(id:string,on:boolean)=>el(id).setAttribute("aria-pressed",String(on));
const gold=el<HTMLButtonElement>("gold");
const bandMaterial=el<HTMLButtonElement>("bandMaterial");
const query=new URLSearchParams(location.search);
const primary=catalog[3]&&query.get("matched")!=="1"?3:catalog[1]?1:0;
const initialVariant=catalog[2]&&query.get("gold")==="1"?2:primary;
const matchedWood=()=>setup.selectedIndex===0?0:1;
const fields=new Map<number,Field>();
const tracks=new Map<number,HTMLAudioElement>();
let closed=false;
let swapping=false;
const views=[
  ["Guarneri del Gesù  ·  1743","Il Cannone","Follow the bow as it rolls across the strings. Each meter shows the force the hair applies to one string.","Bow force · N"],
  ["Hair and rosin","Stick & slip","Each edge can let go separately. Find a slip, step back one probe and compare the two curves. The dots follow the string carrying the most load.","Rosin rise · °C"],
  ["12 lowest modes","The soundboard","Where does the air move? Try mode 4 and find the peak flow in this bar. Compare the two openings with the moving plates. The sound keeps every mode.","Bridge power · mW"],
  ["Beneath the spruce","Bar & post","The bass bar runs under the low strings. The short post couples the plates. Mint arrows show power entering the bridge, amber arrows show power returning to the strings.","Bridge power · mW"],
  ["281 nodes · 440 triangles","The bridge","Arrows pull apart in stretch and point together in compression. Open Cycle study, pin a triangle and switch materials to compare the same patch.","Bridge power · mW"],
  ["The left hand","Speaking length","A shorter length between finger and bridge raises the note. Watch a stop rock along the string during vibrato.","Speaking length · mm"],
  ["128 directions","Where sound goes","Longer rays carry more power. A gold dot marks the strongest direction. Turn the violin or choose a single resonance to see where its sound travels. Open Cycle study to follow a wave.","Bridge power · mW"],
  ["From low to high","Resonances","One row per body mode, one column per 10 ms. Click a band to see how that mode radiates in space. The complete instrument stays audible.","Bridge power · mW"],
  ["Two hands · one bow","The player","Follow the tendons beneath the band at the wrist, the extensor retinaculum. A ring marks each loaded fingertip. G·1 means index finger on G. Select either close-up to follow a hand.","Bow force · N"],
  ["Pressure and leverage","Bow grip","Compare the index and little finger at opposite ends of a stroke. Farther from the frog the hand needs more torque to apply the same pressure.","Bow force · N"],
  ["Skin · tendon · bone","Left hand","Watch a new finger land before its neighbour lifts. One pad can stop two strings at once. Rocking the hand varies their pitch together.","Bow force · N"],
];
const chapters:[number,string][]=[[1,"Opening"],[17,"Slur"],[60,"Double stop"],[85,"Runs"],
  [89,"Arpeggio I"],[133,"D major"],[197,"Rolled chord"],[201,"Arpeggio II"],
  [209,"D minor"],[249,"Reprise"],[257,"Cadence"]];
let take:Take, stage:Awaited<ReturnType<typeof start>>|undefined, view=0, raf=0;
let layer:Layer="tendons";
let initial=true,stoppedProbe=-1;
let pendingStudy:{index:number;offset:number}|undefined;
let audition:{time:number;window:number;offset:number}|undefined;
const phase=el<HTMLInputElement>("phase"),moments=el<HTMLSelectElement>("moments");
const direction=el<HTMLSelectElement>("direction");
type Patch={start:number;variant:number;id:number;vertical:boolean;values:Float64Array;low:number;high:number};
let patch:Patch|undefined,previousPatch:Patch|undefined;
function showPatch(cycle:Cycle,id:number){
  if(!stage)return;
  const vertical=direction.selectedIndex===1,start=cycle.start,variant=take.variant;
  const same=patch&&patch.start===start&&patch.id===id&&patch.vertical===vertical&&
    (patch.variant===3)===(variant===3);
  if(!patch||!same||patch.variant!==variant){
    previousPatch=same?patch:undefined;
    patch={start,variant,id,vertical,...stage.history(take,cycle,id,vertical)};
    el("patchName").textContent="Triangle "+(id+1);
    for(const [key,label,v] of [["stretch","Stretch",patch.values[patch.high]!],
        ["squeeze","Compression",patch.values[patch.low]!]] as const){
      const button=el<HTMLButtonElement>(key);
      button.disabled=key==="stretch"?v<=0:v>=0;
      button.textContent=button.disabled?"No "+label.toLowerCase():label+" "+v.toFixed(3)+" µε";
    }
  }
  const {values,low,high}=patch,n=sample-cycle.start;
  el("localStrain").textContent=values[n]!.toFixed(3)+" µε";
  const other=previousPatch;
  el("overlay").hidden=!other;
  if(other)el("overlay").textContent="Grey · "+["Wound E","Solid E","14K gold"][other.variant]+
    " · "+other.values[n]!.toFixed(3)+" µε";
  const both=other&&pressed("overlay");
  const c=el<HTMLCanvasElement>("history").getContext("2d")!;
  const width=Math.max(480,2*c.canvas.clientWidth);
  if(c.canvas.width!==width)c.canvas.width=width;
  const w=c.canvas.width,h=c.canvas.height,dx=w/(values.length-1);
  const peak=Math.max(Math.abs(values[low]!),Math.abs(values[high]!),1e-8,
    both?Math.abs(other.values[other.low]!):0,both?Math.abs(other.values[other.high]!):0);
  const scale=.46*h/peak;
  c.clearRect(0,0,w,h);
  c.fillStyle="#ffffff47";c.fillRect(0,h/2,w,1);
  for(let i=1;i<8;i++)c.fillRect(i*w/8,0,1,h);
  const gradient=c.createLinearGradient(0,0,0,h);
  gradient.addColorStop(.5,"#ffbb70");gradient.addColorStop(.5,"#80efe7");
  function line(trace:Float64Array,ink:CanvasGradient|string){
    c.beginPath();
    for(let i=0;i<trace.length;i++)c.lineTo(i*dx,h/2-scale*trace[i]!);
    c.strokeStyle=ink;c.lineWidth=2.5;c.stroke();
  }
  if(both)line(other.values,"#bcc2ccae");
  line(values,gradient);
  c.fillStyle="#fff";c.fillRect(n*dx-1.5,0,3,h);
}
function highlightStudy(index:number){
  for(const b of document.querySelectorAll<HTMLButtonElement>("#comparisons button"))
    b.setAttribute("aria-pressed",String(Number(b.dataset.window)===index));
}
function cancelStudy(){
  if(!pendingStudy)return;
  pendingStudy=undefined;
  el("scene").removeAttribute("aria-busy");
  if(take.scope.cycle)moments.selectedIndex=take.scope.cycle.index;
}
function leaveCycle(){
  cancelStudy();
  if(!take?.scope.cycle)return;
  stopSlow();
  take.scope.cycle=undefined;
  patch=previousPatch=undefined;
  stoppedProbe=Math.round(stoppedProbe/16);
  el("cyclePanel").hidden=true;
  highlightStudy(-1);
  press("focusCycle",false);if(view===6)chooseView(6);
  el("slow").textContent="Slow motion";
}
function showCycle(cycle:Cycle){
  if(view===7)chooseView(1,false);
  take.scope.cycle=cycle;
  press("focusCycle",true);el("cyclePanel").hidden=false;
  el("slow").textContent="1/400×";
  moments.selectedIndex=cycle.index;
  highlightStudy(cycle.index);
  if(view===6)chooseView(6,false);
}
async function study(index:number,offset=960){
  halt();stopSlow();
  const intent=pendingStudy={index,offset};
  el("scene").setAttribute("aria-busy","true");
  try{
    const cycle=await take.scope.magnify(index);
    if(intent!==pendingStudy||closed)return;
    showCycle(cycle);
    seekTo((cycle.start+intent.offset)/96000);
  }catch(e){
    if(intent===pendingStudy&&!closed){cancelStudy();paint(true);failed(e)}
  }
}
function moving(on:boolean){
  press("slow",on);press("crawl",on);
  el("crawl").textContent=on?"Pause":"Run 1/400×";
}
let selected=-1,bar=1,loopAt=1,slowTime=0,last=0,sample=-1;
let lesson:(bar:number)=>void=()=>{};
const lines=Array.from("GDAE",key=>{
  const line=document.createElement("div");line.className="string";
  const label=document.createElement("b");label.textContent=key;
  const rail=document.createElement("div");rail.className="rail";
  const fill=document.createElement("div");rail.append(fill);
  const number=document.createElement("output");
  line.append(label,rail,number);el("strings").append(line);
  return {line,fill,number};
});
const time=(t:number)=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");

// Paused exploration needs verified probes, not a complete FLAC.
// The same audio element holds the requested offset until metadata lands.
// Never let a stale request set the active seat or clock.
const prepared=new WeakSet<HTMLAudioElement>();
const sourced=new WeakSet<HTMLAudioElement>();
const reading=new WeakMap<HTMLAudioElement,{stop:AbortController;done:Promise<void>}>();
// The player to start as soon as its recording is there.
let wanted:HTMLAudioElement|undefined;
const sounding=()=>!take.player.paused||wanted===take.player;
function halt(){wanted=undefined;take.player.pause()}

// One line of text. A lost line comes first, then a sound that stands still.
let note="Checking the performance…",lost=false,standing=false;
function tell(){
  const text=lost?"The connection was lost. Loading goes on as soon as it is back.":
    standing?"Waiting for the sound…":note||"96 kHz · Offline simulation · Timeline shows bow force";
  if(status.textContent!==text)status.textContent=text;
}
function say(text=""){note=text;tell()}
onLine(gone=>{lost=gone;tell()});

// A recording that plays can stand: for a moment on a slow line, for good on a
// lost one. Browsers do not all ask again when the line is back, so open it
// again after eight seconds without a byte. Count the looks and not the time,
// which goes on while a computer sleeps.
let heard=-1,still=0,quiet=0;
function attend(){
  if(!take)return;
  const {player}=take,t=player.currentTime;
  if(player.paused||player.ended||t!==heard)still=quiet=0;
  else{still++;quiet++}
  heard=t;
  if(standing!==still>1){standing=still>1;tell()}
  if(quiet>=16)reopen();
}
function reopen(){
  const {player}=take;
  quiet=0;wanted=player;
  reading.get(player)?.stop.abort();
  reading.delete(player);prepared.delete(player);sourced.delete(player);
  arm();
}
setInterval(attend,500);
addEventListener("online",()=>{if(standing)reopen()});

function prepare({variant,mic,meta,player}:Take){
  if(prepared.has(player))return Promise.resolve();
  const pending=reading.get(player);
  if(pending)return pending.done;
  const stop=new AbortController();
  const done=recording(variant,mic,meta,player,stop.signal,()=>{
    if(stop.signal.aborted||closed)return;
    sourced.add(player);
    if(player===wanted)player.play().catch(refused);
    if(player===take.player){
      symbol();
      play.disabled=stagePlay.disabled=false;
      play.setAttribute("aria-busy","false");
    }
  }).then(()=>{
    stop.signal.throwIfAborted();
    prepared.add(player);
    // A streamed recording can lose its connection long after it started.
    // Reopen it at the same place and go on.
    player.onerror=()=>{
      if(player===take.player&&!player.paused)wanted=player;
      prepared.delete(player);if(player===take.player)arm();
    };
    if(player===wanted){
      wanted=undefined;
      if(player.paused)player.play().catch(refused);
    }
  }).catch(e=>{
    if(!stop.signal.aborted){
      const url=player.src,at=player.currentTime;
      player.onerror=player.onloadedmetadata=null;
      player.removeAttribute("src");player.load();if(url)URL.revokeObjectURL(url);
      if(at)player.currentTime=at;
    }
    throw e;
  }).finally(()=>{
    // Another request may have taken the place of this one.
    if(reading.get(player)?.stop!==stop)return;
    reading.delete(player);sourced.delete(player);
  });
  reading.set(player,{stop,done});
  return done;
}
function arm(){
  const {player}=take,ready=prepared.has(player);
  // A sound that is on its way again can still be stopped.
  play.disabled=stagePlay.disabled=!ready&&!sourced.has(player)&&wanted!==player;
  if(play.disabled)stagePlay.textContent="Loading audio…";
  play.setAttribute("aria-busy",String(play.disabled));
  el<HTMLButtonElement>("hear").disabled=woodLoop.disabled=goldLoop.disabled=!ready||swapping;
  if(ready){
    if(!swapping)say();
    return;
  }
  say("Loading audio · explore the violin while you wait");
  if(play.disabled)play.setAttribute("aria-label","Loading audio");
  else symbol();
  const mine=prepare(take);
  void mine.then(()=>{
    if(closed||player!==take.player)return;
    if(stoppedProbe>=0)player.currentTime=stoppedProbe/take.scope.rate;
    if(!player.paused)stoppedProbe=-1;
    player.playbackRate=Number(speed.value);
    symbol();arm();
  }).catch(e=>{
    if(closed||player!==take.player||reading.has(player))return;
    console.error(e);
    wanted=undefined;
    play.disabled=stagePlay.disabled=false;play.setAttribute("aria-busy","false");
    stagePlay.textContent="Retry audio";
    play.setAttribute("aria-label","Retry audio");
    say("The sound did not arrive. Press Play to try again.");
  });
}
function release(player:HTMLAudioElement){
  reading.get(player)?.stop.abort();
  prepared.delete(player);
  const url=player.src;
  player.onplay=player.onpause=player.onended=player.onseeked=player.onerror=player.onprogress=player.ontimeupdate=null;
  player.pause();player.removeAttribute("src");player.load();if(url)URL.revokeObjectURL(url);
}
function draw(meta:Meta){
  const label=el("renderer"),again=el<HTMLButtonElement>("redraw");
  again.hidden=true;label.textContent="Preparing violin…";
  program(()=>import("./violinStage")).then(({start})=>start(canvas,meta,label,()=>paint(true))).then(model=>{
    if(closed){model.dispose();return}
    stage=model;paint(true);
  }).catch(e=>{
    console.error(e);
    const late=e instanceof LineError;
    label.textContent=late?"The 3D view did not arrive.":"3D unavailable · audio and probes active";
    again.hidden=!late;again.onclick=()=>draw(meta);
  });
}
async function load(i:number,mic:number):Promise<Take>{
  const key=i*3+mic;
  let player=tracks.get(key);
  if(!player){
    player=new Audio();
    attach(player);
    // Safari lets this element start later, outside the tap, if it was
    // loaded inside it. Nothing may be awaited before this line.
    player.load();
  }
  let f=fields.get(i);
  if(!f){
    f=await field(i,()=>{if(take?.variant===i)paint(true)},failed,bar);
    // Two choices can have asked for it.
    const first=fields.get(i);
    if(first){f.scope.dispose();f.detail.dispose();f.hands?.dispose();f=first}
    fields.set(i,f);
  }
  f.detail.focus((bar-1)>>1);
  if(take&&i!==take.variant)f.scope.focus(transferTime(take.meta,f.meta,
    sample<0?take.player.currentTime:sample/take.scope.rate,take.scope.cycle?.index));
  if(!take){f.scope.focus(0);draw(f.meta)}
  return {...f,player,variant:i,mic};
}
function remember({variant,mic,player}:Take){
  const key=variant*3+mic;
  tracks.delete(key);tracks.set(key,player);
  if(tracks.size>2){
    const oldest=tracks.keys().next().value!;
    release(tracks.get(oldest)!);tracks.delete(oldest);
  }
}
function attach(player:HTMLAudioElement){
  player.preservesPitch=false;
  player.onplay=player.onpause=player.onended=()=>{
    if(player!==take?.player)return;
    window.frameElement?.dispatchEvent(new Event(player.paused?"studio-pause":"studio-play"));
    symbol();paint(true);
  };
  player.onseeked=()=>{if(player===take?.player)paint(true)};
  player.onprogress=()=>{if(player===take?.player)quiet=0};
  // No frame is drawn in a hidden tab, and the music goes on.
  player.ontimeupdate=()=>{if(document.hidden&&player===take?.player)turned(player.currentTime)};
}

function symbol(){
  const paused=!sounding();
  stagePlay.textContent=paused?"▶︎ Play Chaconne":"Ⅱ Pause";
  play.setAttribute("aria-label",paused?"Play":"Pause");
  el("glyph").setAttribute("d",paused?"M7 4v20l17-10z":"M6 4h6v20H6zM16 4h6v20h-6z");
  comparisonLabels();
}
function comparisonLabels(){
  const live=take&&sounding()&&pressed("loop");
  woodLoop.textContent=live&&take.variant!==2?"Pause wood":"Loop wood";
  goldLoop.textContent=live&&take.variant===2?"Pause gold":"Loop gold";
}
let plotted=-1;
function compareEnergy(){
  if(el("experiment").hidden||plotted===bar*2+matchedWood())return;
  plotted=bar*2+matchedWood();
  const wood=catalog[matchedWood()]!.energy,metal=catalog[2]!.energy;
  const c=el<HTMLCanvasElement>("energy").getContext("2d")!;
  // Keep the cursor and a one-bar peak visible even on a narrow phone.
  const target=Math.max(1,Math.round(c.canvas.clientWidth*2));
  if(target!==c.canvas.width)c.canvas.width=target;
  const {width:w,height:h}=c.canvas;
  const low=Math.floor(Math.log10(Math.min(...wood,...metal))),high=Math.ceil(Math.log10(Math.max(...wood,...metal)));
  const x=(i:number)=>4+(w-8)*i/(wood.length-1);
  const y=(log:number)=>6+(h-12)*(high-log)/(high-low);
  compareBar.value=String(bar);
  c.clearRect(0,0,w,h);
  c.fillStyle="#94adad55";
  for(let k=low;k<=high;k++)c.fillRect(0,y(k),w,1);
  for(const [values,ink] of [[wood,"#79dbc8"],[metal,"#ffda8b"]] as const){
    c.strokeStyle=ink;c.lineWidth=3;c.beginPath();
    values.forEach((v,i)=>c.lineTo(x(i),y(Math.log10(v))));
    c.stroke();
  }
  c.fillStyle="#fff";c.fillRect(x(bar-1)-1,0,3,h);
  const a=wood[bar-1]!,b=metal[bar-1]!;
  el("pair").textContent="Bar "+bar+" · Wood ("+(matchedWood()?"solid":"wound")+" E) "+a.toPrecision(3)+
    " mJ · Gold "+b.toPrecision(3)+" mJ · "+(10*Math.log10(b/a)).toFixed(1)+" dB relative to wood";
}
function plot(){
  const g=seek.getContext("2d")!,{width:w,height:h}=seek;
  g.clearRect(0,0,w,h);
  g.fillStyle=take.meta.material?"#dfb76a":"#7fb5ae";
  for(let k=0;k<w;k+=4){
    const load=take.envelope[k/4]!;
    const size=Math.max(2,h*Math.tanh(load/1.8));
    g.fillRect(k,(h-size)/2,3,size);
  }
}
function showSlip(i:number){
  const g=trace.getContext("2d")!,w=trace.width,h=trace.height;
  g.clearRect(0,0,w,h);g.fillStyle="#506464";g.fillRect(0,h/2,w,1);
  g.beginPath();let peak=0;
  for(let j=0;j<96;j++){
    const x=take.slip[96*i+j]!/127;
    const v=x*Math.abs(x)*take.meta.slipPeak;
    peak=Math.max(peak,Math.abs(v));
    g.lineTo(j*w/95,h/2-.47*h*Math.tanh(v/4));
  }
  g.strokeStyle="#ffc37e";g.lineWidth=2.6;g.stroke();
  el("peak").textContent=peak.toFixed(2)+" peak";
}
// The end of a short listen, or of the bar in a loop. True if the music turned.
function turned(t:number){
  const {player,scope,meta}=take;
  if(audition&&(player.ended||(!player.paused&&player.currentTime>=audition.time+.5))){
    const {time,window,offset}=audition;
    audition=undefined;halt();
    if(window>=0)void study(window,offset);
    else seekTo(time);
    return true;
  }
  if(!scope.cycle&&!audition&&pressed("loop")&&t>=barEnd(meta,loopAt)/1000){
    const {ended}=player;
    seekTo(meta.bars[loopAt-1]!/1000,false);
    if(ended)playTake();
    return true;
  }
  return false;
}
function paint(force=false){
  if(!take||pendingStudy)return;
  const slow=pressed("slow"),paused=take.player.paused;
  if(view===1&&(!paused||slow||!force))el("explain").textContent="Amber · bridge side     Blue · nut side";
  const {cycle,rate}=take.scope;
  const clock=slow?slowTime:paused&&stoppedProbe>=0?stoppedProbe/rate:take.player.currentTime;
  const preview=initial&&!slow&&paused&&clock===0;
  const duration=take.meta.samples/take.meta.rate,t=preview?.19:Math.min(duration,clock);
  const at=Math.min(Math.floor(t*rate+1e-5),Math.floor(duration*rate)-1);
  if(turned(t))return;
  if(force || at!==sample){
    const next=take.meta.bars.findIndex(n=>n>1000*t+1e-5);
    bar=next<0?take.meta.bars.length-1:Math.max(1,next);
    take.scope.focus(t);
    const page=take.detail.focus((bar-1)>>1);
    const gesture=view>=8?take.hands?.at(1000*t):undefined;
    if(!page||(view>=8&&!gesture)){
      // Don't label the previous frame with a new sample or bar while
      // a random seek is in flight. The page callback resumes painting.
      el("scene").setAttribute("aria-busy","true");
      // Keep the requested time for stepping or entering Cycle study
      // while the previous image is hidden. Page callbacks force a draw.
      sample=at;
      return;
    }
    if(take.frames!==page.frames)Object.assign(take,page);
    el("scene").removeAttribute("aria-busy");
    sample=at;
    const i=Math.min(Math.floor(t*100+1e-6)-take.first,take.frames.length/30-1);
    const base=take.frames.subarray(i*30,i*30+30);
    const pose=cycle?.pose(sample,base);
    const row=pose?.row??base;
    const weights=row.subarray(6,10);
    const state=take.scope.contact(at);
    const k=selected>=0?selected:view===1&&state&&state.owner>=0?state.owner:weights.indexOf(Math.max(...weights));
    // Resonances uses a 2D plot. The other cameras share the playable stage.
    // A phone takes the graphics away from a page that draws in the background.
    const result=view===7||document.hidden?undefined:stage?.show(take,row,view>=8?view-1:view,Number(view===6?partial.value:mode.value),{
      layer,gesture,digit:gesture&&view>=9?inspectPad(gesture,view===10):undefined,
      string:k,arrows:pressed("forces"),wire:pressed("mesh"),axes:pressed("axes"),isolate:pressed("isolate"),
      gain:pressed("bend")?100:0,sample,frame:i,playing:!force&&!paused&&!cycle&&!take.player.seeking,coordinates:pose?.q});
    if(result){
      if(view===6)el("explain").textContent=cycle?"Direct pressure · 1–3.6 m · enlarged violin":result.air.sum>0?
        powerText(result.air.sum)+" · strongest ray "+(result.air.high/result.air.sum).toFixed(2)+"× mean":"No radiated power";
      const s=result.strain;
      if(s&&view<2)el("strain").textContent=Math.abs(s.peak).toFixed(1)+" µε  ↗";
      if(s&&view===4){
        el("explain").textContent=(s.locked?"Pinned":"Peak")+" · triangle "+(s.id+1)+" · "+
          s.value.toFixed(2)+" / "+s.other.toFixed(2)+" µε";
        el("pinPeak").textContent=s.locked?"Follow peak":"Pin peak";
        el("patch").hidden=!s.locked;
        if(cycle&&s.locked)showPatch(cycle,s.id);
        else patch=previousPatch=undefined;
      }
    }
    el("bar").textContent=preview?"Preview · 190 ms":"Bar "+bar;el("now").textContent=time(clock);
    scrub.value=String(clock);el("cursor").style.left=(100*clock/duration)+"%";
    scrub.setAttribute("aria-valuetext",time(t)+", bar "+bar);
    measureNo.value=String(bar);lesson(bar);
    compareEnergy();
    score(take,bar,t,row[1]!,k,pressed("draw"));
    if(view===7)map.update(take,i,bar,Number(partial.value));
    if(gesture){
      el("explain").textContent=view===8?"Bow "+gesture.pressure.toFixed(2)+" N · Lift "+(gesture.lift*1000).toFixed(1)+" mm":
        view===9?"Aim "+gesture.intention.toFixed(2)+" N · Hair "+gesture.pressure.toFixed(2)+" N":
        "Hand shift "+(gesture.station*1000).toFixed(1)+" mm · Rock "+(gesture.roll*1000).toFixed(2)+" mm";
    }
    scopes(take,sample,k,take.mic,view,Number(span.value));
    if(cycle){
      phase.value=String(sample-cycle.start);
      exchange(take,sample,k);
      bands(take,k,take.mic);
    }
    lines.forEach(({line,fill,number},k)=>{
      const length=Math.hypot(...take.meta.bridge[k]!.map((x,j)=>x-take.meta.nut[k]![j]!));
      const force=view===0||view>=8;
      const value=force?row[6+k]!:view===1?row[14+k]!:view===5?1000*length*row[2+k]!:1000*row[10+k]!;
      number.textContent=value.toFixed(view===1?1:2);
      line.style.color=palette[k]!;
      fill.style.background=!force&&view>=2&&view!==5?(value<0?"var(--amber)":"var(--cool)"):palette[k]!;
      const ratio=view===5?value/340:Math.tanh(Math.abs(value)/(force?1.2:view===1?30:4));
      fill.style.transform="scaleX("+ratio+")";
    });
    if(view===2){
      const {air,wood,total}=volumeFlow(take.meta,row,Number(mode.value));
      for(const [id,v] of [["airflow",air],["wallflow",wood],["netflow",total]] as const){
        el(id).textContent=v.toFixed(2)+" mL/s";
        el(id).style.color=v<0?"var(--cool)":"var(--amber)";
      }
    }
    if(view===1){
      showSlip(i);
      const share=take.scope.read(sample,11),words=["lift","grip","slip"];
      el("grip").textContent=!state?"…":state.owner<0?"Bow lifted":
        names[state.owner]+" · Bridge "+(share*100).toFixed(0)+"% "+words[state.near]+" · Nut "+words[state.far];
      el<HTMLButtonElement>("release").disabled=!state;
      el<HTMLButtonElement>("cross").disabled=!state;
    }
  }
  if((slow||!take.player.paused)&&!raf&&!document.hidden)raf=requestAnimationFrame(now=>{
    raf=0;
    if(pressed("slow")){
      const live=take.scope.cycle;
      slowTime=Math.min(duration,slowTime+(now-last)/(live?400000:100000));
      if(live&&slowTime*96000>=live.end)slowTime=(live.start+(slowTime*96000-live.start)%3840)/96000;
      if(slowTime===duration)stopSlow();
    }
    last=now;paint();
  });
}
function chooseView(i:number,redraw=true){
  if(i>=8&&!take.hands)i=0;
  if(i===7)leaveCycle();
  view=i;buttons.forEach((b,k)=>b.setAttribute("aria-pressed",String(i===k)));
  ["label","title","description","measure"].forEach((id,j)=>el(id).textContent=views[i]![j]!);
  if(take.meta.material){
    if(i===0){
      el("label").textContent="Material experiment · 14K";
      el("title").textContent="Il Cannone in gold";
      el("description").textContent="The plates alone weigh "+take.meta.plateKg!.toFixed(2)+" kg. Follow the same chord on heavier strings. The A and E positions now need a finger to reach their usual pitches.";
    }
    if(i===3)el("label").textContent="Beneath the gold plate";
  }
  if(i===0&&take.meta.graduation){
    el("label").textContent="Guarneri outline · Lighter plates";
    el("description").textContent="Follow the bow as it rolls across the strings. The plates use densities and thickness ranges from the 1704 Betts Stradivari. Try Matched · solid E for the original build and a different bowing.";
  }
  el("cross").hidden=el("release").hidden=el("sliding").hidden=i!==1;
  el("hear").hidden=i!==1&&i!==4&&i!==5;
  el("compareD").hidden=i!==5||!take.meta.unisons?.length;
  el("breath").hidden=el("scale").hidden=i!==2;
  el("angle").hidden=i!==0;el("inset").hidden=i>1;
  el("anatomy").hidden=i<8;
  stagePlay.hidden=i!==8;
  el("loads").hidden=i>=9;el("digit").hidden=i<9;
  el("axes").hidden=el("isolate").hidden=el("bend").hidden=i!==4;el("mesh").hidden=i!==4&&i!==2;
  el("pinPeak").hidden=i!==4;
  el("patch").hidden=true;
  if(i===6&&take.scope.cycle){
    el("title").textContent="Pressure waves";
    el("label").textContent="48 directions · outgoing field";
    el("description").textContent="Run at 1/400 speed. Orange crests compress the air, blue troughs rarefy it. Each ring marks another metre out to 3 m. The last edge is at 3.6 m. The hall reflections are absent here.";
  }
  partial.hidden=i<6||i>7||!!take.scope.cycle;el("waterfall").hidden=i!==7;
  el("forces").hidden=i>=5;
  el("forces").textContent=i===2?"Velocity arrows":i===3?"Power flow":i===4?"Load vectors":"Forces & stops";
  el("explain").textContent=[matchMedia("(pointer: coarse)").matches?"Swipe ↔ to turn · Pinch to zoom":"Drag to turn · Wheel to zoom · Right drag to pan",
    "Amber · bridge side     Blue · nut side","Orange · outward     Mint · inward",
    "Mint · into bridge     Amber · back to string","","Coloured dots mark stopped strings","",
    "Select a band to inspect its radiation"][i]??"";
  if(redraw)paint(true);
}
function playbackClock(){
  const {player}=take;
  // After the last frame WebKit can replace duration with the next
  // seek target and stick there. Reopen the already verified blob
  // for an explicit seek. Native play() rewinds safely on its own.
  if(player.ended&&navigator.vendor.startsWith("Apple")){
    player.load();
    player.playbackRate=Number(speed.value);
  }
  return player;
}
function stopSlow(){
  if(pressed("slow")){
    moving(false);stoppedProbe=Math.floor(slowTime*take.scope.rate+1e-5);playbackClock().currentTime=slowTime;
  }
}
function seekTo(t:number,restart=true){
  if(!take)return;
  audition=undefined;
  initial=false;
  if(view===1)el("explain").textContent="Amber · bridge side     Blue · nut side";
  const target=Math.min(Math.max(0,t),take.meta.samples/take.meta.rate);
  cancelStudy();
  const cycle=take.scope.cycle, n=Math.round(target*96000);
  if(cycle&&(n<cycle.start||n>=cycle.end))leaveCycle();
  stoppedProbe=take.player.paused?Math.round(target*take.scope.rate):-1;
  if(pressed("slow"))slowTime=target;
  else playbackClock().currentTime=target;
  if(restart){
    const next=take.meta.bars.findIndex(n=>n>1000*target+1e-5);
    loopAt=next<0?take.meta.bars.length-1:Math.max(1,next);
  }
  paint(true);
}
function failed(e:unknown){say("This part of the performance did not arrive.");console.error(e)}
// A pause or another source can take the place of a request to play, and a
// source that fails is reported by arm(). Only a refusal is worth a word.
function refused(e:unknown){
  if(e instanceof DOMException&&e.name==="NotAllowedError")say("Press Play to go on.");
  symbol();
}
function playTake(){
  leaveCycle();stopSlow();initial=false;stoppedProbe=-1;
  const {player}=take;
  if(!prepared.has(player))wanted=player;
  else if(!swapping)say();
  player.play().catch(refused);
}
function modes(menu:HTMLSelectElement,frequencies:number[]){
  const previous=menu.selectedIndex;
  menu.length=1;
  frequencies.forEach((hz,i)=>menu.add(new Option("Mode "+(i+1)+" · "+hz.toFixed(1)+" Hz",String(i))));
  menu.selectedIndex=previous<menu.length?previous:0;
}
function timeline(meta:Meta){
  const duration=meta.samples/meta.rate;
  el("end").textContent=" / "+time(duration);
  scrub.max=String(duration);scrub.disabled=false;
  moments.replaceChildren();
  meta.cycles.forEach(([b,n],i)=>{
    const name=n>=meta.bars[b]!*96?"After lift":"Bar "+b;
    moments.add(new Option(name+" · "+time(n/96000)+"."+String(Math.floor(n/96)%1000).padStart(3,"0"),String(i)));
  });
  jump.replaceChildren(new Option("Passages",""));
  el("chapters").replaceChildren();
  for(const [b,name] of chapters){
    if(b>=meta.bars.length)continue;
    const t=meta.bars[b-1]!/1000;
    jump.add(new Option(b+" · "+name,String(t)));
    if([1,89,133,209].includes(b)){
      const btn=document.createElement("button");btn.style.left=100*t/duration+"%";
      btn.textContent=name;btn.onclick=()=>seekTo(t);el("chapters").append(btn);
    }
  }
}
function select(next:Take,cycle?:Cycle){
  const {variant:i,mic,meta}=next;
  const changed=take?.meta!==meta;
  const clock=pressed("slow")?slowTime:stoppedProbe>=0?stoppedProbe/take.scope.rate:take?.player.currentTime??0;
  const t=cycle&&pendingStudy?(cycle.start+pendingStudy.offset)/96000:
    take?transferTime(take.meta,meta,clock,cycle?.index):0;
  cancelStudy();
  if(!take||take.meta.concert!==meta.concert)timeline(meta);
  const playing=take&&sounding();
  if(take)take.scope.cycle=undefined;
  next.scope.cycle=cycle;
  if(take)halt();
  take=next;
  remember(next);
  seat.selectedIndex=mic;
  const metal=i===2;
  setup.value=String(metal?matchedWood():i);
  places(meta).forEach((name,i)=>{
    const distance=Math.hypot(...meta.source.map((x,j)=>meta.seats[i]![j]!-x));
    seat.options[i]!.text=name+" · "+distance.toFixed(1)+" m";
  });
  el("pressureLabel").textContent=mic===0&&meta.front?"Pressure · left mic":"Sound pressure";
  if(meta.concert)el("bowPlace").textContent=(1000*meta.station[0]!).toFixed(0);
  if(meta.platform){
    el("pickup").textContent="Two omnidirectional microphones stand half a metre apart and 2.4 m from the bridge, in a hall with the published size of the Great Hall of Mechanics Hall in Worcester, Massachusetts.";
    el("others").textContent="The places on the floor and in the balcony each";
  }
  press("gold",metal);
  el("alloy").hidden=!metal;
  if(catalog[2]){
    const grid=el("comparison");
    const rows=["Violin","Hz","mJ","Pa"];
    catalog.slice(0,3).forEach((entry,j)=>rows.push(["Wound","Solid","14K gold"][j]!,entry.lowest.toFixed(1),
      (1000*entry.joules).toFixed(2),entry.peaks[mic]!.toFixed(3)));
    grid.replaceChildren(...rows.map(value=>{
      const cell=document.createElement("span");cell.textContent=value;return cell;
    }));
    el("goldMethod").hidden=false;
    if(metal)el("experiment").hidden=false;
    if(meta.concert)el("experiment").hidden=true;
  }
  el("wallLabel").textContent=metal?"Gold":"Wood";
  setup.parentElement!.hidden=metal;
  if(changed){
    for(const b of buttons.slice(8))b.hidden=!take.hands;
    el("fingerLesson").hidden=!take.hands;
    modes(mode,meta.hz);modes(partial,meta.frequencies);
    if(metal){
      el("metalData").textContent=meta.modes+" modes · "+meta.frequencies[0]!.toFixed(1)+" Hz lowest · "+
        (1000*meta.radiated).toFixed(2)+" mJ radiated";
      el("stress").textContent=meta.stressMPa!.map(v=>Math.round(v)).join(" / ")+" MPa";
    }
  }
  compareD(take.meta,(index,k)=>{
    pin[k+1]!.click();
    chooseView(5);
    void study(index);
    canvas.scrollIntoView({block:"center"});
  });
  take.player.playbackRate=Number(speed.value);
  if(cycle)showCycle(cycle);
  if(changed)chooseView(view,false);
  if(cycle||!initial)seekTo(t,false);else paint(true);
  plot();symbol();
  plan(meta,mic);
  arm();
  if(playing)playTake();
}
function available(){
  seat.disabled=false;setup.disabled=catalog.length<2||take.variant===2;
  seat.selectedIndex=take.mic;
  if(take.variant!==2)setup.value=String(take.variant);
  gold.disabled=false;press("gold",take.variant===2);
  bandMaterial.disabled=false;
  bandMaterial.textContent=take.variant===2?"14K gold → Wood":"Wood → 14K gold";
  gold.removeAttribute("aria-busy");
  el("action").textContent=take.variant===2?"Return to the wood violin":"What if the entire violin were made of 14K gold?";
  if(prepared.has(take.player))say();
}
// A phone that saves data loads nothing but the source before play(). Hand
// the clock over four seconds after the source is known, not never.
async function soon(next:Take){
  let looks=0,timer=0;
  const known=new Promise<void>(resolve=>{
    timer=window.setInterval(()=>{if(sourced.has(next.player)&&++looks===8)resolve()},500);
  });
  try{await Promise.race([prepare(next),known])}finally{clearInterval(timer)}
}
// The violin that plays carries on until the next one can sound. Until then
// another choice, or the present one again, takes the place of this one.
let turn=0,aim=0,arriving:Take|undefined;
async function change(i:number,mic:number,playAfter=false){
  const mine=++turn,left=()=>closed||mine!==turn;
  const forget=(t?:Take)=>{if(t&&tracks.get(t.variant*3+t.mic)!==t.player)release(t.player)};
  forget(arriving);arriving=undefined;
  if(i===take.variant&&mic===take.mic){
    swapping=false;available();arm();
    return;
  }
  const held=document.activeElement;
  swapping=true;aim=i;
  bandMaterial.disabled=woodLoop.disabled=goldLoop.disabled=true;
  gold.setAttribute("aria-busy","true");
  const message=i===2?"Loading the gold violin…":mic===take.mic?"Loading the wood violin…":"Moving to another seat…";
  say(message);el("action").textContent=message+" Cancel";
  let next:Take|undefined;
  try{
    // Keep playback running during a cold read. Sample the clock at
    // handoff, so seeking or pausing during that read is respected.
    next=await load(i,mic);
    if(left()){forget(next);return}
    arriving=next;
    // The two materials have different mode counts. Resolve the right
    // 40 ms window before switching the clock, even if the user steps
    // or selects another window while the new recording loads.
    let cycle:Cycle|undefined,ready=false;
    while(!left()){
      // A loop or an active handoff must keep the old clock running until
      // the new player can actually sound. Paused browsing needn't wait.
      if(!ready&&(playAfter||sounding())){
        await soon(next);ready=true;
        continue;
      }
      const active=take.scope.cycle;
      const index=pendingStudy?.index??active?.index;
      if(index===undefined)break;
      const loaded=take.variant===i&&active?.index===index?active:await next.scope.magnify(index);
      if(index===(pendingStudy?.index??take.scope.cycle?.index)){cycle=loaded;break}
    }
    if(left()){forget(next);return}
    arriving=undefined;
    select(next,cycle);available();
  }catch(e){
    // The choice that took over has let go of this one.
    if(left())return;
    arriving=undefined;forget(next);
    available();failed(e);
  }
  swapping=false;
  woodLoop.disabled=goldLoop.disabled=el<HTMLButtonElement>("hear").disabled=!prepared.has(take.player);
  // A button that was out of use for a moment has lost the keyboard.
  if(document.activeElement===document.body&&held instanceof HTMLElement)held.focus({preventScroll:true});
}
async function main(){
  // These numbers follow the music. Nobody wants each of them read out. The
  // one at the frequency slider changes only when asked.
  for(const o of document.querySelectorAll("output:not(#bin)"))o.setAttribute("aria-live","off");
  const info=el<HTMLDialogElement>("info");
  el("about").onclick=()=>info.showModal();el("close").onclick=()=>info.close();
  if(catalog[3]){
    setup.add(new Option("Concert · solid E","3"));
    el("reading").hidden=false;
    el("graduation").textContent=(catalog[3].plates==="Betts"?
      "The outline is Guarneri’s. Plate thickness ranges and densities come from CT scans of the 1704 Betts Stradivari. ":"")+
      "The cavity includes air modes through "+catalog[3].cavityHz!/1000+" kHz.";
  }
  // Enter the studio directly. The stream opens at the current bar and
  // Safari gets its play() call from the first tap on Play Chaconne.
  setup.value=String(initialVariant===2?1:initialVariant);
  bandMaterial.hidden=gold.hidden=!catalog[2];
  bandMaterial.onclick=()=>gold.click();
  el("return").onclick=()=>{
    chooseView(5);pin[3]!.click();seekTo(0);
    canvas.scrollIntoView({block:"center"});
  };
  const first=await load(initialVariant,0);
  const {meta}=first;
  // Select the camera before requesting the opening frame. The
  // close-ups and the instrument-only view remain directly linkable.
  const lens=query.get("view")??(meta.concert?"player":"violin");
  if(first.hands)view=lens==="player"?8:lens==="grip"?9:lens==="hand"?10:0;
  lesson=tour(meta,(b,v)=>{chooseView(v);seekTo(take.meta.bars[b-1]!/1000);canvas.scrollIntoView({block:"center"})});
  el("calibration").textContent=" of "+meta.scale+" Pa at full scale";
  for(let i=1;i<meta.bars.length;i++)measureNo.add(new Option("Bar "+i,String(i)));
  el("compareD").onclick=()=>el("unison").scrollIntoView({block:"center"});
  select(first);
  el("focusCycle").onclick=()=>{
    if(take.scope.cycle){leaveCycle();paint(true);return}
    const now=sample*16;
    const {cycles}=take.meta;
    const nearest=cycles.reduce((j,[,n],i)=>Math.abs(n-now)<Math.abs(cycles[j]![1]-now)?i:j,0);
    void study(nearest);
  };
  el("resume").onclick=()=>{leaveCycle();paint(true)};
  moments.onchange=()=>void study(moments.selectedIndex);
  const point=(v:number)=>{
    const offset=Math.min(3839,Math.max(0,Math.round(v)));
    // A final slider event can arrive after the window menu changes but
    // before its bytes arrive. Keep it on the newly requested window.
    if(pendingStudy){pendingStudy.offset=offset;return}
    const c=take.scope.cycle;
    if(!c)return;
    stopSlow();seekTo((c.start+offset)/96000);
  };
  phase.oninput=()=>point(Number(phase.value));
  el("pinPeak").onclick=()=>{stage?.pinPeak();paint(true)};
  direction.onchange=()=>paint(true);
  el("stretch").onclick=()=>{if(patch)point(patch.high)};
  el("squeeze").onclick=()=>{if(patch)point(patch.low)};
  for(const id of ["exchange","history"])el(id).onclick=e=>{
    const rect=el(id).getBoundingClientRect();point((e.clientX-rect.left)*3839/rect.width);
  };
  el("crawl").onclick=()=>el("slow").click();
  el("earlier").onclick=()=>el("prev").click();
  el("later").onclick=()=>el("next").click();
  partial.onchange=()=>paint(true);
  el("overtones").onclick=e=>{
    const hit=map.hit(e);
    if(hit){
      partial.value=String(hit.mode);
      seekTo(hit.time);chooseView(6);
    }
  };
  mode.onchange=()=>paint(true);
  el("breath").onclick=()=>{
    halt();stopSlow();
    leaveCycle();
    const start=Math.ceil(take.meta.bars[bar-1]!/10),end=Math.ceil(barEnd(take.meta,bar)/10);
    let best=start,peak=-1;
    for(let i=start;i<end;i++){
      const j=i-take.first;
      const row=take.frames.subarray(j*30,j*30+30);
      const value=Math.abs(volumeFlow(take.meta,row,Number(mode.value)).air);
      if(value>peak){peak=value;best=i}
    }
    seekTo(best/100);
  };
  scrub.oninput=()=>seekTo(Number(scrub.value));
  timelineKeys(scrub,1,()=>play.click());
  // Say the bar as well.
  for(const type of ["keydown","input","focus"])scrub.addEventListener(type,()=>
    scrub.setAttribute("aria-valuetext",time(Number(scrub.value))+", bar "+bar));
  jump.onchange=()=>{if(jump.value)seekTo(Number(jump.value));jump.selectedIndex=0};
  buttons.forEach((b,i)=>b.onclick=()=>chooseView(i));
  digit.onchange=()=>paint(true);
  const layers=document.querySelectorAll<HTMLButtonElement>("#anatomy button");
  for(const b of layers)b.onclick=()=>{
    layer=b.dataset.layer as Layer;
    for(const other of layers)other.setAttribute("aria-pressed",String(other===b));
    paint(true);
  };
  pin.forEach((b,i)=>b.onclick=()=>{
    selected=i-1;
    pin.forEach((button,j)=>button.setAttribute("aria-pressed",String(j===i)));
    paint(true);
  });
  el("inset").onclick=()=>chooseView(4);
  span.onchange=()=>paint(true);
  speed.onchange=()=>take.player.playbackRate=Number(speed.value);
  el("loop").onclick=()=>{press("loop",!pressed("loop"));loopAt=bar;comparisonLabels()};
  el("slow").onclick=()=>{
    if(pressed("slow"))stopSlow();
    else{
      halt();initial=false;slowTime=sample/take.scope.rate;last=performance.now();moving(true);
    }
    paint(true);
  };
  el("release").onclick=()=>{
    const target=take.scope.nextRelease(sample);
    halt();stopSlow();
    if(target===undefined){el("explain").textContent=take.scope.cycle?"No later release in this window":"No grip-to-slip transition in the next second";return}
    seekTo(target/take.scope.rate);
    el("explain").textContent="At release · Step back to compare";
  };
  el("cross").onclick=()=>{
    const swap=take.scope.nextCrossing(sample);
    halt();stopSlow();
    if(!swap){el("explain").textContent=take.scope.cycle?"No later crossing in this window":"No crossing in the next four seconds";return}
    seekTo(swap.at/take.scope.rate);
    el("explain").textContent="Most load moves from "+names[swap.from]+" to "+names[swap.to];
  };
  el("hear").onclick=()=>{
    const time=sample/take.scope.rate,window=take.scope.cycle?moments.selectedIndex:-1,offset=Number(phase.value);
    stopSlow();halt();leaveCycle();
    seekTo(Math.max(0,time-.5));
    audition={time,window,offset};
    playTake();
  };
  for(const id of ["bend","mesh","forces","expand","axes","isolate","overlay"])el(id).onclick=()=>{
    press(id,!pressed(id));paint(true);
  };
  el("closer").onclick=()=>stage?.zoom(.76);el("farther").onclick=()=>stage?.zoom(1.3);
  for(const b of document.querySelectorAll<HTMLButtonElement>("[data-focus]"))
    b.onclick=()=>stage?.reset(view,b.dataset.focus);
  el("home").onclick=()=>stage?.reset();
  const goto=(b:number)=>seekTo(take.meta.bars[Math.max(0,Math.min(b-1,take.meta.bars.length-2))]!/1000);
  measureNo.onchange=()=>goto(Number(measureNo.value));
  const openingBar=Number(query.get("bar"));
  if(Number.isInteger(openingBar)&&openingBar>1&&openingBar<meta.bars.length)goto(openingBar);
  if(catalog[2])new ResizeObserver(()=>{
    plotted=-1;compareEnergy();
  }).observe(el("energy"));
  compareBar.oninput=()=>{leaveCycle();goto(Number(compareBar.value))};
  for(const button of [woodLoop,goldLoop])button.onclick=async()=>{
    const target=button===woodLoop?matchedWood():2;
    if(target===take.variant&&sounding()&&pressed("loop")){
      halt();symbol();return;
    }
    const b=bar;
    halt();stopSlow();leaveCycle();
    if(target!==take.variant)await change(target,take.mic,true);
    if(target!==take.variant||document.hidden)return;
    press("loop",true);goto(b);playTake();
  };
  el("previous").onclick=()=>goto(bar-1);el("following").onclick=()=>goto(bar+1);
  for(const id of ["notes","draw"])el(id).onclick=()=>{
    press("notes",id==="notes");press("draw",id==="draw");
    el("voices").setAttribute("aria-label",id==="draw"?"Bow position and load by string. Click to seek.":"Performed notes by string. Click to seek.");
    paint(true);
  };
  el("voices").onclick=e=>{
    const rect=el("voices").getBoundingClientRect();
    const width=el<HTMLCanvasElement>("voices").width;
    const pad=pressed("draw")?101:57;
    const u=Math.min(1,Math.max(0,((e.clientX-rect.left)/rect.width*width-pad)/(width-pad-3)));
    seekTo(((1-u)*take.meta.bars[bar-1]!+u*barEnd(take.meta,bar))/1000);
  };
  for(const [id,d] of [["prev",-1],["next",1]] as const){
    el(id).onclick=()=>{
      halt();stopSlow();
      if(pendingStudy)point(pendingStudy.offset+d);
      else if(take.scope.cycle)point(sample+d-take.scope.cycle.start);
      else seekTo((sample+d)/6000);
    };
  }
  stagePlay.onclick=play.onclick=()=>{
    const {player}=take,ready=prepared.has(player);
    audition=undefined;
    if(sounding()){halt();symbol();if(!ready)arm()}
    else if(ready||sourced.has(player))playTake();
    // The sound failed for good. Try it again and play.
    else{wanted=player;arm()}
  };
  const pause=()=>{audition=undefined;stopSlow();halt()};
  // The music goes on in a hidden tab and behind a locked screen.
  document.addEventListener("visibilitychange",()=>{if(document.hidden)stopSlow();else paint(true)});
  window.addEventListener("pagehide",e=>{
    pause();if(e.persisted)return;
    stage?.dispose();
    closed=true;
    for(const f of fields.values()){f.scope.dispose();f.detail.dispose();f.hands?.dispose()}
    for(const player of tracks.values())release(player);
  });
  if(window.frameElement){
    const parent=window.frameElement as HTMLElement;
    // Explorer fits the iframe to main. Using the frame's own viewport
    // for the expanded stage then feeds its height back into itself.
    const host=window.parent;
    const fit=()=>document.documentElement.style.setProperty("--screen",host.innerHeight+"px");
    fit();
    host.addEventListener("resize",fit);
    window.addEventListener("pagehide",e=>{if(!e.persisted)host.removeEventListener("resize",fit)});
    new ResizeObserver(()=>{parent.style.height=document.querySelector("main")!.offsetHeight+"px"}).observe(document.querySelector("main")!);
    new IntersectionObserver(entries=>{if(!entries[0]?.isIntersecting)pause()}).observe(canvas);
    parent.addEventListener("studio-pause",pause);
  }
  document.addEventListener("keydown",e=>{
    if(e.target!==document.body||info.open||e.ctrlKey||e.altKey||e.metaKey)return;
    if(e.code==="Space"){e.preventDefault();if(!e.repeat)play.click()}
    if(e.key==="Home"){e.preventDefault();stage?.reset()}
    if(e.key==="ArrowRight")goto(bar+1);
    if(e.key==="ArrowLeft")goto(bar-1);
  });
  // Two choices in a row add up. The 14K button takes back one that is on its way.
  setup.onchange=()=>void change(Number(setup.value),seat.selectedIndex);
  seat.onchange=()=>void change(swapping?aim:take.variant,seat.selectedIndex);
  gold.onclick=()=>void(swapping?change(take.variant,take.mic):change(take.variant===2?matchedWood():2,take.mic));
  available();
}
main().catch(e=>{
  failed(e);
  el("renderer").textContent="The violin couldn’t open.";
  stagePlay.hidden=stagePlay.disabled=false;
  stagePlay.textContent="Retry";
  stagePlay.onclick=()=>location.reload();
});
