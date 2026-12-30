import "./style.css";
import type {stage} from "./stage";
import { performanceData, listen, compare, compareWall, opening, wind, keyPipe, type Take } from "./take";
import {bankOf,colours,liveFrame,names,pitch,soundingRanks,stopIds,stops,type Lens} from "./controls";
import {waterfall} from "./spectrum";
import {readings} from "./readings";
import {phrase} from "./phrase";
import {openPerformance} from "../openPerformance";
import {arrived,held,here,known,soon,voice,whole,type Voice} from "../arrivingSound";
import {playAsMusic} from "../live/liveAudio";
import {closeStudy,inMotion,lessons,motion,openStudy,paintStrip,reversal,samples,shift,stopMotion} from "./clock";

type Data=Awaited<ReturnType<typeof performanceData>>;
const el=(s:string)=>document.getElementById(s)!;
const play=el("play") as HTMLButtonElement;
const seek=el("seek") as HTMLInputElement;
const air=el("air") as HTMLSelectElement;
const room=el("room") as HTMLSelectElement;
const gold=el("gold") as HTMLButtonElement;
air.value=new URLSearchParams(location.search).get("gold")==="1"?"gold":"tin";
const voices=Array.from(document.querySelectorAll<HTMLButtonElement>("#voices button"));
const roll=el("roll") as HTMLCanvasElement;
const pretty=(s:number)=>Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
let lens:Lens="organ", selected=0, request=0;
// A live close-up freezes on Pause until the listener opens a sampled attack.
let following=false;
const tabs=Array.from(document.querySelectorAll<HTMLButtonElement>("[data-lens]"));
const studying=()=>lens!=="organ"&&lens!=="keys"&&lens!=="wind"&&lens!=="spectrum";
const graph=el("spectrum") as HTMLCanvasElement;
const recital=el("recital");
const page=document.querySelector("main")!;
const host=window.frameElement as HTMLIFrameElement|null;
if(host&&new URLSearchParams(location.search).has("embed")){
  page.classList.add("embedded");
  const fit=()=>{
    const height=page.classList.contains("recital")?
      Math.max(380,host.ownerDocument.documentElement.clientHeight-70):page.getBoundingClientRect().height;
    host.style.height=Math.ceil(height)+"px";
  };
  new ResizeObserver(fit).observe(page);
  new MutationObserver(fit).observe(page,{attributes:true,attributeFilter:["class"]});
}
function expand(on:boolean){
  page.classList.toggle("recital",on);
  recital.setAttribute("aria-pressed",String(on));
  recital.title=on?"Return to the studio":"Expand for listening";
  recital.setAttribute("aria-label",recital.title);
  recital.querySelector("path")!.setAttribute("d",on?
    "M9 3V9H3 M21 9H15V3 M15 21V15H21 M3 15H9V21":"M3 9V3H9 M15 3H21V9 M21 15V21H15 M9 21H3V15");
  if(on&&studying())void view("organ");
  page.scrollIntoView({block:"start"});
}
recital.onclick=()=>expand(!page.classList.contains("recital"));
const chart=waterfall(graph,t=>jump(t));
const traces=readings(jump,shift,wake);
const keyboardScore=phrase(async(i,t)=>{
  if(loadingTake())return;
  await ctx.resume();
  if(loadingTake()||(lens!=="keys"&&lens!=="wind"))return;
  pause();clearRepeat();pin(i);offset=Math.max(0,t-.09);
  if(["loft","direct","nave","chamber"].includes(room.value))begin();
  else {room.value="loft";resume=true;await select();}
});
let data:Data, scene:Awaited<ReturnType<typeof stage>>|undefined, focus=1, signed=false;
let ctx:AudioContext, node:Voice|undefined, buffer:AudioBuffer;
let offset=0, start=0, ticket=0, last=-1, duration=182;
let row=0;
const rankFor=(d:number)=>d+3*(row===2&&d!==0?0:row);
let pinned=-1;
const rank=el("rank") as HTMLButtonElement;
const shares=colours.map((colour,d)=>{
  const bar=document.createElement("span");
  bar.style.background=colour;
  bar.title=["Right hand","Left hand","Pedal"][d]!;
  el("shares").append(bar);
  return bar;
});
let loadedAir="", loadedRoom="";
// Screen readers speak this line, so the same words are not written again.
const message=(s:string)=>{if(el("status").textContent!==s)el("status").textContent=s;};
let repeat:{a:number;b:number}|undefined;
const again=el("again");
const bars=el("bars") as HTMLSelectElement;
function barAt(seconds:number){
  const ticks=data.take.bars;
  let j=ticks.length-1;
  while(j>0&&ticks[j]!>seconds*data.take.rate+.00001)j--;
  return j;
}
function goToBar(index:number){
  if(loadingTake())return;
  const at=data.take.bars[index];
  if(at!==undefined)jump(at/data.take.rate);
}
bars.onchange=()=>goToBar(bars.selectedIndex);
function stepBar(delta:number){
  if(!loadingTake())goToBar(barAt(position())+delta);
}
el("prevBar").onclick=()=>stepBar(-1);
el("nextBar").onclick=()=>stepBar(1);
function position(at=ctx?.currentTime){
  if(!node)return offset;
  const current=offset+Math.max(0,at-start);
  if(repeat&&current>=repeat.b)return repeat.a+(current-repeat.a)%(repeat.b-repeat.a);
  return Math.min(duration,current);
}
function clearRepeat(){
  repeat=undefined;
  again.setAttribute("aria-pressed","false");
  again.textContent="Loop 4 bars";
}
again.onclick=()=>{
  if(!data||loadingTake())return;
  const running=!!node;
  pause();
  if(repeat)clearRepeat();
  else {
    const bars=data.take.bars;
    const b=Math.min(barAt(offset),bars.length-4);
    repeat={a:bars[b]!/48000,b:(bars[b+4]??data.take.count)/48000};
    offset=repeat.a;
    again.setAttribute("aria-pressed","true");again.textContent="Bars "+(b+1)+"–"+(b+4)+" ↻";
  }
  if(running)begin();
};

function score(t:Take) {
  roll.width=Math.round(roll.clientWidth*2);roll.height=roll.clientHeight*2;
  const c=roll.getContext("2d")!, h=roll.height/3;
  for(let rank=0;rank<3;rank++) {
    const keys=t.keys.filter(k=>Math.floor(+k/128)===rank);
    const min=+keys[0]!, range=+keys.at(-1)!-min;
    c.fillStyle=colours[rank]!;
    for(const k of keys){
      const notes=t.events[keyPipe(k)]!;
      for(let j=0;j<notes.length;j+=2)
        c.fillRect(roll.width*notes[j]!/t.count,h*(rank+1)-5-(h-7)*(+k-min)/range,
          Math.max(1,(notes[j+1]!-notes[j]!)*roll.width/t.count-.4),3);
    }
  }
}

function inspect(t:number) {
  const {take,read}=data;
  const best=[-1,-1,-1], level=[0,0,0], next=[Infinity,Infinity,Infinity];
  const pulled=following?soundingRanks(loadedRoom):undefined;
  const ranks=voices.map((_,d)=>{
    const wanted=rankFor(d);
    return pulled&&!pulled.includes(wanted)?pulled.find(r=>r%3===d):wanted;
  });
  // A released pipe can ring louder than a new one with a flowing jet.
  // When the rank is silent, inspect its next attack or its last pipe.
  const followFlow=lens==="jet"&&following;
  take.keys.forEach((k,i)=>{
    const bank=Math.floor(+k/128);
    const d=bank%3;
    if(bank!==ranks[d])return;
    const p=followFlow?read(i,2):read(i,7);
    if(p>level[d]!) {level[d]=p;best[d]=i;}
    else if(!level[d]) {
      const events=take.events[k]!;
      const at=events.find((f,j)=>j%2===0 && f>=t*take.rate);
      const distance=at===undefined?take.count-events.at(-1)!+take.count:at-t*take.rate;
      if(distance<next[d]!){next[d]=distance;best[d]=i;}
    }
  });
  voices.forEach((btn,d)=>{
    btn.querySelector("b")!.textContent=level[d]!>0?pitch(take.keys[best[d]!]!):"–";
    const rms=best[d]===-1?0:read(best[d]!,7);
    btn.style.setProperty("--pct",Math.min(100,rms/3)+"%");
    btn.setAttribute("aria-pressed",String(focus===d));
  });
  // During a rest in the preferred part, follow a sounding part. Return
  // automatically when the chosen hand or pedal enters again.
  let tracked=focus;
  if(following&&!level[focus]){
    const peak=Math.max(...level);
    if(peak)tracked=level.indexOf(peak);
    else if(best[focus]===-1)tracked=best.findIndex(i=>i>=0);
  }
  const i=pinned>=0?pinned:best[tracked]!, key=take.keys[i]!, colour=colours[tracked]!;
  selected=i;
  el("focus").textContent=following?names[bankOf(key)]!+" · "+pitch(key):studying()?"Inspect a voice":"Follow a voice";
  const [l,r,,slit,reach,lip]=take.bank[key]![0];
  const v=(j:number)=>read(i,j);
  el("note").textContent=pitch(key);
  el("far").textContent=take.capped.includes(key)?"Stopper":"Open end";
  el("size").textContent=Math.round(1000*l)+" mm × Ø "+(r*2000).toFixed(1)+" mm";
  el("step").textContent=(Math.floor(t*100+1e-9)/100).toFixed(2)+" s";
  el("wind").textContent=v(0).toFixed(0)+" Pa";
  if(lens==="wind"){
    const {voices,total,watts}=wind(data);
    const k=Math.floor(t*100+1e-9),flow=total[k]!;
    el("demand").textContent=flow.toFixed(2)+" L/s";
    el("draw").textContent="This pipe "+(1000*v(2)).toFixed(2)+" L/s";
    el("inputPower").textContent=watts[k]!.toFixed(2)+" W";
    shares.forEach((bar,d)=>bar.style.width=(flow?100*voices[d]![k]!/flow:0)+"%");
  }
  const mN=v(5)*1000;
  el("force").textContent=Math.abs(mN)<.1?(mN*1000).toFixed(1)+" µN":mN.toFixed(1)+" mN";
  el("speed").textContent=v(1).toFixed(1)+" m/s";
  el("mouth").textContent=(v(3)*1000).toFixed(2)+" L/s";
  el("end").textContent=(v(4)*1000).toFixed(2)+" L/s";
  el("rms").textContent=v(7).toFixed(1)+" Pa";
  const mm=Math.ceil(4*(.45*slit+.08748866*reach)*1000);
  el("neg").textContent="−"+mm;el("pos").textContent="+"+mm;
  el("lip").setAttribute("d","M"+(40+lip*36000/mm)+" 20l6 -8h-12Z");
  let jet="", wave="M97 58";
  for(let j=0;j<9;j++)jet+=(j?"L":"M")+(40+v(j+25)*36000/mm)+" "+(96-j*9.5);
  for(let j=0;j<17;j++)wave+="L"+(97+12.5*j)+" "+(58-v(8+j)*38/500);
  el("jet").setAttribute("d",jet);
  el("wave").setAttribute("d",wave+"L297 58");
  el("wave").setAttribute("fill",colour);
  for(const id of ["jet","wave"])el(id).setAttribute("stroke",colour);
  el("note").style.setProperty("--tint",colour);
}
// The two performances share the key schedule. Compare the same window
// of the last chord before release, including the trip to the loft.
const weatherAt=(p:number)=>(loadedAir==="warm"||loadedAir==="cold")&&lens==="spectrum"&&loadedRoom==="loft"&&p>=174.4&&p<177.5;
let weather=false;
let scheduled=false;
function wake(){
  if(!scheduled){scheduled=true;requestAnimationFrame(draw);}
}
// Paused studies are static. Coalesce scrubs, resize and orbit events
// and run continuously only while one of the two clocks advances.
for(const action of ["click","input","change","resize"])
  window.addEventListener(action,wake,{passive:true,capture:true});
function draw(){
  scheduled=false;
  const p=position();
  if(data){
    const frame=Math.floor(p*100+1e-9);
    if(last!==frame) {
      data.seek(p);inspect(p);last=frame;
      el("elapsed").textContent=pretty(p);
      const bar=barAt(p);
      if(bars.selectedIndex!==bar)bars.selectedIndex=bar;
      el("needle").style.left=100*p/duration+"%";seek.value=String(p);
    }
    const moment=following?liveFrame(data,lens,selected,frame):motion();
    if(lens==="keys"||lens==="wind")keyboardScore(data.take,p);
    if(!studying()||moment)traces(data,p,selected,buffer,!!node||inMotion(),lens==="wind",moment);
    if(weather!==weatherAt(p)){weather=!weather;setLesson();}
    if(lens==="spectrum"){
      const cold=loadedAir==="cold",other=weather?sounds.get(cold?"warmloft":"coldloft"):undefined;
      chart(buffer,node?Math.floor(p*50)/50:p,known(buffer),other&&here(other,p+.1)?other:undefined,cold);
    }
    // The microphone trace reaches up to 2 s ahead. Draw it again, and the
    // spectrum, when that part of the recording is there.
    if(!node)arrived(buffer,p+2)?.then(wake,()=>{});
    // Spectrum and the probes-only fallback never submit a 3D frame.
    if(lens==="spectrum"||page.classList.contains("no3d")){
      const canvas=el("organ");
      if((!studying()||moment)&&canvas.getAttribute("aria-busy")==="true"){
        canvas.dataset.shown=data.take.take;
        canvas.setAttribute("aria-busy","false");
      }
    }
    else if(!studying()||moment)scene?.draw(p,data.read,signed,pinned,selected,lens,row,loadedRoom,data.take,moment);
  }
  if(node||inMotion())wake();
}
function studyButton(){
  el("shell").textContent=node?"Follow standing waves":"Compare wall motion";
  el("study").hidden=following&&!!node;
  el("study").textContent=node?"Follow the air jet ↗":"Inspect an attack on this pipe ↗";
}
// Ends the wait for a part of a new recording: after a pause it can join at
// once, and after a jump another part is needed.
let moved=()=>{};
function pause() {
  offset=position();
  if(node){node.onended=null;node.stop();node.disconnect();node=undefined;}
  moved();
  studyButton();
  play.disabled=loadingTake();
  play.setAttribute("aria-label","Play");
  play.querySelector("path")!.setAttribute("d","M8 4L28 16 8 28Z");
}
function startSource() {
  const source=voice(ctx,buffer);
  if(repeat){source.loop=true;source.loopStart=repeat.a;source.loopEnd=repeat.b;}
  source.connect(ctx.destination);
  // Join two unprocessed takes on the same audio clock, including the
  // wrap of a bar loop. Leave the old source alone until its replacement
  // is ready. View changes never enter this path.
  const previous=node,when=soon(ctx);
  offset=position(when);
  start=when;
  source.onended=()=>{if(node===source){pause();offset=duration;wake();}};
  source.start(start,offset);node=source;
  if(previous){previous.onended=null;previous.stop(when);}
}
function begin() {
  if(node)return;
  // Its download broke off. Fetch it again and go on from here.
  if(!sounds.has(loadedAir+loadedRoom)){resume=true;void select();return;}
  if(offset>=duration)offset=0;
  if(window.frameElement)window.frameElement.dispatchEvent(new Event("studio-play"));
  startSource();
  if(held(ctx))message(opens);
  else if(!loading)describe();
  // Keep the chosen lens and invalidate any outstanding attack fetch.
  if(studying()&&!following)void view(lens);
  else studyButton();
  play.disabled=false;
  wake();
  play.setAttribute("aria-label","Pause");
  play.querySelector("path")!.setAttribute("d","M6 5h7v22H6ZM19 5h7v22h-7Z");
}
function jump(t:number){
  if(studying()&&!following)void view("organ");
  const resume=!!node;
  pause();offset=t;
  wake();
  if(repeat&&(t<repeat.a||t>=repeat.b))clearRepeat();
  if(resume && t<duration)begin();
}
const takes=new Map<string,Data>();
const sounds=new Map<string,AudioBuffer>();
let loading:AbortController|undefined;
// The current buffer can still be playing during a material download.
// Pause stays available, but don't start a new audition on the old take.
const loadingTake=()=>!data || loading!==undefined;
let rendering:Promise<void>|undefined;
function prepare(t:Take) {
  rendering??=import("./stage").then(({stage})=>
    stage(el("organ") as HTMLCanvasElement,t,el("gpu"),i=>{if(lens==="organ"||lens==="wind")pin(i);},hearStop,wake))
    .then(s=>{scene=s;wake();})
    .catch(e=>{
      console.error(e);
      el("gpu").textContent="3D unavailable · probes only";
      page.classList.add("no3d");
      el("no3d").hidden=false;
      wake();
    });
}
/** Keeps the two last used and returns the one that had to go. */
function remember<T>(cache:Map<string,T>,key:string,item:T){
  cache.delete(key);
  const oldest=cache.size>=2?cache.keys().next().value!:"",gone=cache.get(oldest);
  cache.delete(oldest);
  cache.set(key,item);
  return gone;
}
// What fetches each recording, so that one nobody needs any more stops.
const lines=new WeakMap<AudioBuffer,AbortController>();
function showMetal(t:Take){
  const on=t.stock==="gold";
  gold.setAttribute("aria-pressed",String(on));
  gold.querySelector("b")!.textContent=on?"Switch all 164 pipe barrels to tin":
    "Switch all 164 pipe barrels to 14K gold";
  gold.title="Keep this instant and listen to "+(on?"tin":"14K gold")+" at 20 °C";
  el("alloy").hidden=!t.sheet;
  if(!t.sheet||!t.walls)return;
  const walls=Object.values(t.walls);
  const total=walls.reduce((s,w)=>s+w.kg,0);
  const bound=Math.max(...walls.map(w=>w.hoopPa+w.basePa));
  const {gold:pressure,baseline,db}=compare(loadedRoom);
  el("stock").textContent=on?"14K gold":"Tin";
  el("weight").textContent=total.toFixed(1)+" kg";
  el("change").textContent=(db>0?"+":"")+db.toFixed(4)+" dB";
  el("limits").textContent="Across the movement here, RMS pressure is "+
    (baseline*1000).toFixed(3)+" mPa for tin and "+(pressure*1000).toFixed(3)+" mPa for gold. "+
    "Both use 2 Pa full scale. This compares level alone. For the selected metal the largest "+
    "change in radius in the sampled attacks is "+(1e9*Math.max(...walls.map(w=>w.peakM))).toFixed(2)+
    " nm. Weight stress plus peak hoop stress stays below "+Math.ceil(bound/1000)+" kPa."+
    (t.sheet.proof?" The alloy’s proof stress is "+t.sheet.proof/1e6+" MPa.":" No yield check for tin.");
}
let resume=false;
const opens="Opening recording…";
function describe(){
  message(data.take.keys.length+" pipes · 48 kHz · "+(buffer.numberOfChannels===2?"Stereo":"Mono")+
    " · "+air.selectedOptions[0]!.textContent);
}
// The audio clock stands still while a jump or a bar loop waits for its part
// of the recording, and when a call or another app takes the sound away.
function awaitSound(){
  const still=!!node&&ctx.state!=="running";
  if(still&&!held(ctx)){
    stopPlayback();
    if(!loading)message("The sound was interrupted. Press Play to go on.");
    return;
  }
  if(loading)return;
  if(still)message(opens);
  else if(el("status").textContent===opens)describe();
}
function lost(key:string,sound:AudioBuffer,e:unknown){
  if(sounds.get(key)===sound)sounds.delete(key);
  if(buffer!==sound)return;
  console.error(e);
  stopPlayback();
  message("The recording did not arrive whole. Press Play to try again.");
}
async function select() {
  const id=++ticket, temp=air.value, mic=room.value, key=temp+mic;
  loading?.abort();
  const line=loading=id===1&&opening?opening.controller:new AbortController();
  const {signal}=line;
  request++;
  if(node)resume=true;
  // Leave a playing source running during a material download. Read
  // its clock just before the switch, including any intervening loop.
  const continuous=!!node && mic===loadedRoom;
  if(!continuous)pause();
  gold.disabled=true;
  play.disabled=!node;
  el("retry").hidden=true;
  message("Checking audio and measurements…");
  try {
    if(!ctx){playAsMusic();ctx=new AudioContext({sampleRate:48000});ctx.onstatechange=awaitSound;}
    const [next,sound]=await Promise.all([takes.get(temp)??performanceData(temp,prepare,signal),
      sounds.get(key)??listen(temp,mic,signal)]);
    if(id!==ticket)return;
    // Keep the old take playing until the new one has arrived up to this
    // place. A bar loop needs only its bars.
    while(continuous&&node){
      const coming=arrived(sound,repeat?repeat.b:position()+3);
      if(!coming)break;
      await Promise.race([coming,new Promise<void>(resolve=>{moved=resolve;})]);
      if(id!==ticket)return;
    }
    if(!sounds.has(key)){
      lines.set(sound,line);
      whole(sound)?.catch(e=>lost(key,sound,e));
    }
    if(continuous)resume=false;
    const canvas=el("organ");
    if(next.take.take!==canvas.dataset.take){
      canvas.dataset.take=next.take.take;
      canvas.setAttribute("aria-busy","true");
      delete canvas.dataset.ready;
      delete canvas.dataset.shown;
    }
    remember(takes,temp,next);
    const gone=remember(sounds,key,sound);
    if(gone)lines.get(gone)?.abort();
    data=next;buffer=sound;loadedAir=temp;loadedRoom=mic;
    if(continuous&&node)startSource();
    showMetal(next.take);
    duration=sound.duration;seek.max=String(duration);el("duration").textContent=pretty(duration);
    el("digest").textContent=data.take.take.slice(0,16);
    describe();
    score(data.take);last=-1;scene?.refresh();wake();
    if(!samples.options.length) {
      next.take.bars.forEach((_,j)=>bars.add(new Option("Bar "+(j+1),String(j+1))));
      for(const k of data.take.keys) {
        const d=Math.floor(+k/128);
        samples.add(new Option(names[d]+" · "+pitch(k),k));
      }
    }
    if(studying()&&!following){
      const current=motion();
      const moving=inMotion();
      const opened=view(lens,current?.episode.i??selected,current?.frame,current?.layer);
      const seq=request;
      await opened;
      if(id!==ticket)return;
      if(moving&&seq===request&&motion()&&!document.hidden)el("slow").click();
    }
    else setLesson();
    gold.disabled=play.disabled=false;
    if(resume)begin();
  } catch(e) {
    if(id!==ticket)return;
    line.abort();
    console.error(e);message("Could not verify this take. Check the connection and try again.");
    if(loadedAir){
      air.value=loadedAir;room.value=loadedRoom;
      gold.disabled=play.disabled=false;
      if(!following&&!motion()&&studying())void view("organ");
    }else el("retry").hidden=false;
  } finally {
    if(id===ticket){loading=undefined;resume=false;}
  }
}

play.onclick=async()=>{
  if(node){resume=false;pause();return;}
  // Queue the source on the audio clock in this gesture. WebKit may
  // resolve resume() after the next click has started a material load.
  // That click must already see a playing source and leave Pause usable.
  const waking=ctx.resume();
  begin();
  const started=node;
  try {await waking;}
  catch(e){
    if(node!==started)return;
    stopPlayback();
    console.error(e);
    message("Audio could not start. Press Play to try again.");
  }
};
function stopPlayback(){
  resume=false;pause();stopMotion();wake();
}
host?.addEventListener("studio-pause",stopPlayback);
window.addEventListener("pagehide",stopPlayback);
document.addEventListener("visibilitychange",()=>{if(document.hidden)stopPlayback();});
if(host)new IntersectionObserver(entries=>{
  if(!entries[0]?.isIntersecting)stopPlayback();
}).observe(page);
window.addEventListener("keydown",e=>{
  if(e.code==="Escape"&&page.classList.contains("recital"))expand(false);
  if(e.code==="Space" && !e.repeat && !/INPUT|SELECT|BUTTON|SUMMARY/.test((e.target as Element).tagName)) {
    e.preventDefault();play.click();
  }
});
seek.oninput=()=>jump(+seek.value);
function step(delta:number) {
  resume=false;
  pause();
  offset=Math.max(0,Math.min(duration,(Math.floor(offset*100+1e-9)+delta)/100));
  if(repeat&&(offset<repeat.a||offset>=repeat.b))clearRepeat();
}
el("back").onclick=()=>step(-1);
el("next").onclick=()=>step(1);
room.onchange=select;
air.onchange=select;
gold.onclick=()=>{
  if(gold.disabled)return;
  air.value=loadedAir==="gold"?"tin":"gold";
  void select();
};
el("shell").onclick=()=>{
  if(loadingTake()||!data.take.sheet)return;
  const i=motion()?.episode.i??(pinned>=0?pinned:data.take.keys.indexOf("307"));
  void view("bore",i,motion()?.frame,3);
  el("lenses").scrollIntoView({block:"nearest"});
};
voices.forEach((btn,d)=>{
  btn.style.setProperty("--tint",colours[d]!);
  btn.onclick=()=>{
    focus=d;last=-1;
    if(row===2&&d!==0)row=0;
    selectRank();
  };
});
document.querySelectorAll<HTMLButtonElement>("[data-at]").forEach(b=>b.onclick=()=>jump(+b.dataset.at!));
function pin(i:number) {
  pinned=i;last=-1;scene?.refresh();
  scene?.follow(i);
  el("pin").hidden=studying()||lens==="spectrum"||(lens==="keys"&&i<0);
  el("focusPipe").hidden=el("attack").hidden=el("unpin").hidden=i<0;
  const label=el("pin").querySelector("span")!;
  if(i<0){label.textContent="Tap a pipe to follow it";return;}
  const key=+data.take.keys[i]!;
  row=Math.floor(key/384);focus=Math.floor(key/128)%3;
  label.textContent=names[Math.floor(key/128)]+" · "+pitch(String(key));
  updateRank();
}
el("focusPipe").onclick=()=>{if(pinned>=0)scene?.framePipe(pinned);};
el("attack").onclick=()=>{
  if(pinned<0)return;
  const list=data.take.events[data.take.keys[pinned]!]!;
  const now=(position()+.101)*data.take.rate;
  const next=list.find((frame,j)=>j%2===0 && frame>now)??list[0]!;
  jump(Math.max(0,next/data.take.rate-.1));
};
el("unpin").onclick=()=>pin(-1);
const nextRow=()=>(row+1)%(focus===0?3:2);
function updateRank(){
  rank.setAttribute("aria-pressed",String(row!==0));
  rank.textContent=stops[rankFor(focus)]+" · switch to "+stops[focus+3*nextRow()];
}
function selectRank(){
  const current=motion();
  // A stop change in the microscope follows the selected key, even if
  // an entirely different note is sounding on the performance clock.
  updateRank();
  if(!data)return;
  if(following){pin(-1);setLesson();return;}
  const key=pinned>=0?+data.take.keys[pinned]!:undefined;
  if(studying()&&key!==undefined&&Math.floor(key/128)%3===focus){
    const partner=data.take.keys.indexOf(String(128*rankFor(focus)+key%128));
    if(partner>=0){
      void view(lens,partner,current?.frame,current?.layer);
      return;
    }
  }
  pin(-1);
  inspect(position());
  if(studying())void view(lens,selected,-1,current?.layer);
  else if(lens==="organ")scene?.home([1,2,3,4,5,8,9][rankFor(focus)]);
}
rank.onclick=()=>{row=nextRow();last=-1;selectRank();};
el("home").onclick=()=>{pin(-1);void view("organ");scene?.home();};
el("maker").onclick=()=>scene?.maker();
el("field").onclick=()=>{
  signed=!signed;
  el("field").setAttribute("aria-pressed",String(signed));
  el("field").textContent=signed?"Show voice colours":"Show signed pressure";
  el("key").textContent=signed?"Blue − / red + · Pa":"Colour · bore RMS";
  scene?.refresh();
};
new ResizeObserver(()=>{if(data)score(data.take);}).observe(roll);
const setLesson=()=>{
  let [q,body,action]=lessons[lens];
  const stopped=rankFor(focus)===2;
  if(lens==="organ"&&room.value==="trio")action="Bring back the two stops";
  if(lens==="keys"&&room.value==="pedal")action="Hear all seven ranks";
  if(lens==="wind"&&data){
    const {start,rise,pipe}=wind(data);
    if(pipe>=0){
      const key=data.take.keys[pipe]!;
      const on=data.take.events[key]!.find((f,j)=>j%2===0&&Math.floor(f/480)===start)!;
      body+=" At "+(on/data.take.rate).toFixed(3)+" s, "+names[bankOf(key)]+" "+
        pitch(key)+" enters. The total rises by "+rise.toFixed(2)+" L/s.";
    }
  }
  if(lens==="spectrum"&&room.value==="octaves")action="Isolate 8′";
  if(lens==="spectrum"&&["right","larigot"].includes(room.value)){
    q="Can one key give you a fifth?";
    body="A right-hand key opens three pipes. Listen for the highest one. Its frequency is six times the written pitch, a fifth above the 2′ pipe. At the first B♭ the Larigot sounds F.";
    action=room.value==="right"?"Isolate the Larigot":"All three right-hand stops";
  }
  if(weatherAt(position())){
    q="How far does the chord fall?";
    body="Cool the air from 20 °C to 0 °C. With fixed lengths, the speed of sound predicts a drop of about 3.5%. "+
      (sounds.has(loadedAir==="cold"?"warmloft":"coldloft")?
        "The dashed gold line shows the other temperature at the same instant.":
        "Switch temperature to add the other take as a dashed gold line.");
    action=loadedAir==="warm"?"Cool to 0 °C":"Return to 20 °C";
  }
  if(lens==="bore"&&stopped){
    q="Where does the air stop?";
    body="The stopper prevents flow through the top. Pressure swings widest near that closed end. The arrows show local particle velocity just inside the bore.";
    action="Compare open pipes";
  }
  if(lens==="air"&&stopped)action="Compare open pipes";
  const layer=motion()?.layer??0;
  if(lens==="bore"&&layer===3){
    q="How far does "+(data.take.stock==="gold"?"14K gold":"tin")+" move?";
    body="Jump to Widest and Narrowest to see the largest changes of radius halfway up the selected pipe. The dots follow the wall relative to the dashed lines. Both pipes use the same magnification. Step one sample at a time and watch the pressure reverse.";
  }else if(lens==="bore"&&layer>0){
    q=layer===1?"Which way does the wave travel?":"What comes back from the end?";
    body="Pressure and axial velocity give an estimate of the two travelling waves. Compare the sign of the reflection at an open end and at a stopper. Returning waves overlap the next outgoing wave.";
  }
  if(lens==="air"&&layer>0){
    q=layer===1?"What does the mouth radiate?":"What does the open end radiate?";
    body="One source at a time, with the pipe still operating normally. Switch back to the sum to see where the waves reinforce or cancel each other.";
  }
  if(lens==="jet"&&layer>0){
    q="How fast does the sheet spread?";
    body="Each curve marks a fixed fraction of local centre speed in the assumed jet profile. Wider air sheets slow down as they rise. The crossing of the centreline alone does not turn the sound on or off.";
  }
  if(lens==="work"&&layer===4){
    q="Does a burst of turbulence drive the note?";
    body="Gold adds energy to the air at the mouth. Blue takes it away. The dial spans 2 ms. Compare the burst with the jet drive on the traces below. The lip RMS fraction estimates how much random pressure remains when different parts of the lip fluctuate independently.";
    action="Find strongest burst";
  }else if(lens==="work"&&layer===3){
    q="Why does the trace make a loop?";
    body="Mouth pressure rises up the dial. Inward flow increases to the right. The white bead is now. The last 24 ms fade behind it. The two can peak at different times. Gold and blue follow measured power into and out of the bore.";
  }else if(lens==="work"&&layer>0){
    q="Does the pipe gain energy overall?";
    body="Clockwise from the top, the dial looks back "+(layer===1?10:24)+" ms. Short blue intervals can sit inside a window with positive average power. The energy counter integrates the sampled exchange since this attack window began.";
  }
  if(following){
    if(lens==="jet"){
      q="Where does the jet meet the lip?";
      body="Follow the centre of the air sheet from the slit to the lip. Nine points trace how the jet bends. When this voice takes a breath, the view follows another flowing jet.";
    }else if(lens==="bore"){
      q="Where does the pressure swing?";
      body="One key opens several pipes. Compare the pressure along two of them at the same instant. Blue is below atmospheric pressure and gold is above.";
    }else if(lens==="work"){
      q="Which way does energy flow?";
      body="Read clockwise from the top into the past 0.96 s of this pipe. Gold marks power into the bore and blue marks power returned to the mouth. Each bar shows one instant.";
    }else{
      q="Which openings move the air?";
      body="Gold points out of the pipe and blue points in. A stopped pipe can only radiate through its mouth. The microphone below picks up the sound after it travels through the air.";
    }
    body+=" The view follows the music in 10 ms steps. Pause to inspect an attack at 48 kHz.";
    action="Next view →";
  }
  el("question").textContent=q;el("explain").textContent=body;
  el("try").textContent=action;
};
function layers(){
  const controls=el("layers"),m=motion();
  const choices=m?.lens==="jet"?["Jet sheet","Speed profile"]:
    m?.lens==="bore"?["Pressure","Outbound","Returning",...(m.episode.take.sheet?["Wall motion"]:[])]:
    m?.lens==="work"?["2 ms","10 ms","24 ms","Phase","Turbulence"]:
    m?.lens==="air"&&!m.episode.take.capped.includes(m.episode.key)?["Sum","Mouth","Top"]:[];
  controls.hidden=!choices.length;
  el("excursion").hidden=m?.lens!=="bore"||m.layer!==3||!m.episode.take.sheet;
  if(!m)return;
  if(m.layer>=choices.length)m.layer=0;
  if(!choices.length)return;
  controls.replaceChildren(...choices.map((text,i)=>{
    const button=document.createElement("button");
    button.textContent=text;
    button.setAttribute("aria-pressed",String(i===m.layer));
    button.onclick=()=>{m.layer=i;layers();paintStrip();scene?.refresh();setLesson();};
    return button;
  }));
  if(lens==="work")el("key").textContent=m.layer===4?"Turbulence · 2 ms":m.layer===3?"Flow →   Pressure ↑":"Bore exchange · "+choices[m.layer];
  if(lens==="air")el("key").textContent="Direct wave · "+choices[m.layer];
  if(lens==="bore"){
    const ep=m.episode;
    if(m.layer===3&&ep.counterpart===undefined){
      void compareWall(ep).then(samples=>{ep.counterpart=samples;},()=>{ep.counterpart=null;}).then(wake);
    }
    const peak=Math.max(...[m.episode,m.companion].map(ep=>ep?.take.walls?.[ep.key]?.peakM??0));
    el("key").textContent=m.layer===3?"Wall scale · ±"+(peak*1e9).toPrecision(3)+" nm":"Blue −  0  + Gold · 460 Pa";
  }
}
async function view(next:Lens,i=motion()?.episode.i??selected,frame=motion()?.frame,layer=0) {
  if(!data)return;
  const seq=++request;
  lens=next;
  closeStudy();
  following=studying()&&(!!node||resume);
  const demo=studying()&&!following;
  studyButton();
  if(studying()&&page.classList.contains("recital"))expand(false);
  el("layers").hidden=true;
  el("excursion").hidden=true;
  graph.hidden=next!=="spectrum";
  el("phrase").hidden=next!=="keys"&&next!=="wind";
  el("supply").hidden=next!=="wind";
  el("knobHint").hidden=next!=="keys";
  last=-1;
  el("response").hidden=true;
  el("voices").classList.toggle("compact",demo);
  const canvas=el("organ");
  canvas.dataset.lens=next;
  canvas.setAttribute("aria-busy","true");
  tabs.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.lens===next)));
  el("loop").hidden=!demo;
  document.querySelector<HTMLElement>(".probe")!.hidden=demo;
  el("pin").hidden=next!=="organ"&&next!=="keys";
  el("field").hidden=next!=="organ";
  el("maker").hidden=next!=="organ";
  el("home").hidden=studying();
  el("key").textContent=demo?
    ({jet:"25 jet sites · SI geometry",bore:"Blue −  0  + Gold · 460 Pa",work:"Bore exchange · 2 ms",air:"Direct wave · 2 sources"} as Record<string,string>)[next]!:
    lens==="keys"?"Key commands":lens==="wind"?"Key → jet · L/s":signed?"Blue − / red + · Pa":"Colour · bore RMS";
  scene?.refresh();
  wake();
  // Navigation only changes presentation. The resident whole-score
  // fields are already on the audio clock, including across bar loops.
  if(following){
    pin(-1);
    el("key").textContent=({jet:"Jet centre · 9 sites",bore:"Blue −  0  + Gold · 460 Pa",
      work:"Bore power · 0.96 s",air:"Flow · L/s"} as Record<string,string>)[next]!;
    setLesson();
    return;
  }
  if(!demo){
    if(next==="keys"||next==="spectrum")pin(-1);
    el("pin").hidden=next==="spectrum"||next==="keys";
    setLesson();
    if(scene&&canvas.dataset.ready===next&&canvas.dataset.shown===data.take.take)
      canvas.setAttribute("aria-busy","false");
    return;
  }
  pin(i);setLesson();inspect(position());
  const take=data.take,k=take.keys[i]!;
  const pair=take.keys.indexOf(String(+k%384+(row===0?384:0)));
  if(lens==="air"&&take.capped.includes(k))el("key").textContent="Direct wave · mouth alone";
  el("loop").setAttribute("aria-busy","true");
  el("when").textContent="Loading…";
  try {
    const [ep,partner]=await Promise.all([data.episode(i),pair<0||next!=="bore"?undefined:data.episode(pair)]);
    if(seq!==request)return;
    if(partner&&(ep.a!==partner.a||ep.b!==partner.b))throw Error("Manual clocks disagree");
    openStudy(next,ep,partner,frame,layer);
    wake();
    layers();setLesson();
    el("loop").setAttribute("aria-busy","false");
    scene?.refresh();
  }catch{
    if(seq!==request)return;
    message("Attack data could not be verified. Returning to the organ.");
    void view("organ");
  }
}
tabs.forEach(b=>b.onclick=()=>{
  void view(b.dataset.lens as Lens);
  if(studying()&&innerWidth<=600)el("lenses").scrollIntoView({block:"start"});
});
samples.onchange=()=>void view(lens,data.take.keys.indexOf(samples.value),-1,motion()?.layer);
el("plus").onclick=()=>scene?.zoom(.78);
el("minus").onclick=()=>scene?.zoom(1.28);
el("reset").onclick=()=>scene?.reset();
el("study").onclick=()=>void view(following?lens:"jet",selected,-1);
el("leadIn").onclick=async()=>{
  if(loadingTake())return;
  await ctx.resume();
  if(loadingTake()||lens!=="wind")return;
  pause();clearRepeat();
  offset=Math.max(0,offset-1.5);
  begin();
};
el("hear").onclick=async()=>{
  const episode=motion()?.episode;
  if(!episode||loadingTake())return;
  await ctx.resume();
  if(loadingTake()||episode!==motion()?.episode)return;
  clearRepeat();
  jump(Math.max(0,episode.a/48000-.7));
  if(!["loft","nave","direct","chamber"].includes(room.value)){
    room.value="loft";resume=true;await select();
  }else begin();
};
el("try").onclick=async()=>{
  if(!data||loadingTake())return;
  if(following){
    void view(lens==="jet"?"bore":lens==="bore"?"work":lens==="work"?"air":"jet");
    return;
  }
  if(lens==="wind"){
    const {pipe,start}=wind(data);
    if(pipe<0)return;
    pause();clearRepeat();pin(pipe);
    jump((start+5)/100);
    scene?.home();
    return;
  }
  const current=motion();
  if(lens==="work"&&current?.layer===4){
    const ep=current.episode;
    let peak=ep.a;
    for(let f=ep.a+1;f<ep.b;f++)if(Math.abs(ep.at(f,11))>Math.abs(ep.at(peak,11)))peak=f;
    shift(peak);return;
  }
  if(lens==="jet"||lens==="work"){reversal();return;}
  if(weatherAt(position())){
    pause();
    air.value=loadedAir==="warm"?"cold":"warm";
    await select();return;
  }
  if(studying()){
    const first=bankOf(motion()?.episode.key??"0")===2?"191":"307";
    void view(lens,data.take.keys.indexOf(first),-1,motion()?.layer);return;
  }
  const mic=lens==="keys"?"pedal":lens==="organ"?"trio":"octaves";
  if(lens==="spectrum"&&["right","larigot"].includes(room.value))
    room.value=room.value==="right"?"larigot":"right";
  else room.value=room.value===mic?(lens==="spectrum"?"foundation":"loft"):mic;
  // Waking a clock that waits for a recording takes a moment. Stop first.
  pause();await ctx.resume();resume=true;await select();
};
async function experiment(action:string,listen=false){
  if(!data||loadingTake())return;
  resume=false;pause();clearRepeat();pin(-1);
  if(listen)page.scrollIntoView({block:"start"});
  if(action==="wind"||action==="burst"){
    const target=action==="wind"?"wind":"work";
    await view(target,data.take.keys.indexOf("191"),-1,target==="work"?4:0);
    if(lens===target)el("try").click();
    return;
  }
  if(action==="bore"||action==="jet"){
    const idx=data.take.keys.indexOf(action==="bore"?"307":"191");
    await view(action,idx,-1);
    if(lens===action&&action==="jet"){
      el("layers").querySelectorAll("button")[1]?.click();
      reversal();
    }
    return;
  }
  const ice=action==="ice";
  if(ice&&data.take.sheet)air.value="warm";
  room.value=ice?"loft":"right";
  offset=ice?174.6:data.take.bars[2]!/48000;
  if(!ice){focus=0;row=0;updateRank();}
  await view("spectrum");
  if(!ice){
    if(listen)await ctx.resume();
    again.click();
    resume=listen;
  }
  await select();
}
const experiments=Array.from(document.querySelectorAll<HTMLButtonElement>("[data-lab]"));
experiments.forEach(b=>b.onclick=()=>void experiment(b.dataset.lab!,true));
function linkedExperiment(){
  const name=location.hash.slice(1);
  if(experiments.some(b=>b.dataset.lab===name))void experiment(name);
}
document.querySelectorAll<HTMLButtonElement>("[data-guide]").forEach(b=>b.onclick=async()=>{
  if(!data||loadingTake())return;
  const which=b.dataset.guide!;
  await ctx.resume();
  document.querySelector("main")!.scrollIntoView({block:"start"});
  pin(-1);void view("keys");pause();clearRepeat();
  // Follow the part named by the guide, even after a different stop was
  // inspected. Only the 4′ flute speaks on the final pedal E-flat.
  const [time,part,bank]=({left:[0,1,0],right:[6,0,0],pedal:[3.05,2,0],
    loft:[167,2,1]} as Record<string,[number,number,number]>)[which]!;
  offset=time;focus=part;row=bank;updateRank();
  room.value=which;resume=true;await select();scene?.home(6);
});
async function hearStop(index:number){
  if(loadingTake()||lens!=="keys")return;
  const stop=stopIds[index]!;
  room.value=room.value===stop?"loft":stop;
  focus=index%3;row=Math.floor(index/3);
  selectRank();
  pause();await ctx.resume();resume=true;await select();
}
draw();
async function startStudio(){
  await select();
  if(!data||loadingTake())return;
  await rendering;
  if(!node&&lens==="organ"&&!offset)linkedExperiment();
}
void openPerformance("From the organ loft",
  "Hear three voices on two manuals and pedals. Follow the wind through the pipes or listen to each part on its own.", "20").then(()=>{
  window.addEventListener("hashchange",linkedExperiment);
  el("retry").onclick=startStudio;
  void startStudio();
});
