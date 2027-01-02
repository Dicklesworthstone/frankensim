import "./studio.css";
import {icon} from "./icons";
import {timelineKeys} from "../handling";
import {stage,type Frame,type Study} from "./stage";
import {playhead,duration,SR,samples,at,probes,read,versions,figures,figureAt,type Take,type Kind,type Seat} from "./take";
import {fields,aperture,type View} from "./views";
import {digits,ports,score,noteAt,nameOf,writtenName,clamp,lastBefore,slit,skew} from "./card";
import {context,titles,ribbon,signals,time} from "./charts";
import {part,nearest} from "./part";
import {liveConsole} from "./live";
import type {Stream} from "./stream";

const $=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const button=(id:string)=>$<HTMLButtonElement>(id);
const canvas=(id:string)=>$<HTMLCanvasElement>(id);
function write(el:HTMLElement,value:string){if(el.textContent!==value)el.textContent=value;}
function show(e:unknown){console.warn(e);message=e instanceof Error?e.message:"Unable to load the take";wake();}
let raf=0,lastTick=-1,lastRibbon=-1,dirty=true,selected=-1,pristine=true;
let rate=1,clock=0,last=0,slow=false,loop=0,message="",view:View="portrait";
let field:ReturnType<typeof fields>|undefined;
let model:ReturnType<typeof stage>|undefined;
let kind:Kind="brass",seat:Seat="front";
let previous:Take|undefined;
const row=new Float32Array(330);
const seek=$<HTMLInputElement>("seek"),lens=$<HTMLSelectElement>("frame");
const angle=$<HTMLSelectElement>("angle"),inside=button("inside");
let section=false;
function pose(){
  selected=-1;
  inside.setAttribute("aria-pressed",String(section));
  model?.musician(view==="player"?angle.value as Study:undefined,section);
  changed();
}
const player=playhead(changed,show);
const live=liveConsole(player.context,wake);
function wake(){if(!raf)raf=requestAnimationFrame(tick);}
function changed(){dirty=true;model?.refresh();wake();}
function select(){
  retry();
  void player.select(kind,seat).then(()=>{
    if(!player.loading&&player.set){
      kind=player.set.manifest.kind;seat=player.seat;
      $<HTMLSelectElement>("seat").value=seat;
    }
    changed();
  });
}
function position(){return slow?clock:player.now();}
function go(t:number,followFigure=false){
  pristine=false;
  if(slow){clock=clamp(t,0,duration);last=performance.now();}
  player.seek(t,followFigure&&loop===2);
  if(!player.looping)loop=0;
  changed();
}
function stop(){
  if(slow){slow=false;player.seek(clock);}
  player.play(false);
}
function play(){
  pristine=false;retry();
  if(slow||player.wanted)stop();
  else{
    // Retry the controls the listener chose, including before the
    // first successful download. Both clocks need that same take.
    if(!player.set&&!player.loading)select();
    if(rate<.1){
      slow=true;clock=player.now()>=duration?0:player.now();last=performance.now();wake();
    }else player.play(true);
  }
  changed();
}
function speed(next:number){
  const running=player.wanted||slow;
  stop();rate=next;player.rate(rate<.1?1:rate);
  $<HTMLSelectElement>("rate").value=String(rate).replace(/^0\./,".");
  if(running)play();
}
function jump(next:boolean){
  const t=position();
  const n=next?score.find(n=>n.start>t+.006):lastBefore(t-.016);
  go(n?.start??(next?0:score.at(-1)!.start));
}
function step(n:number){stop();go(position()+n/SR);}
const tipView=()=>view==="portrait"&&lens.value==="tip";
function frame(next:Frame){
  lens.value=next;
  $("readout").hidden=!tipView();
  model?.frame(next);changed();
}
function switchTo(next:View){
  if(next==="air"||next==="reed"||next==="bore")retry();
  selected=-1;view=next;
  live.setField(next==="air");
  const flat=next!=="portrait"&&next!=="bore"&&next!=="player";
  lens.parentElement!.hidden=next==="player";
  lens.querySelector<HTMLOptionElement>('[value="tip"]')!.hidden=next!=="portrait";
  $("study").hidden=inside.hidden=next!=="player";
  $("readout").hidden=next!=="player";
  pose();
  $("camera").inert=flat;
  $("scene").inert=flat;
  $("renderer").inert=flat;
  $("renderer").hidden=flat;
  $("gestureHelp").hidden=flat;
  for(const b of document.querySelectorAll<HTMLElement>("button[data-view]"))
    b.setAttribute("aria-pressed",String(b.dataset.view===view));
  if(view==="portrait"||view==="bore")frame("portrait");
  changed();
}
function inspect(id:number){
  if(view==="player"&&digits.includes(id)){
    selected=selected===id?-1:id;changed();return;
  }
  if(view!=="portrait")switchTo("portrait");
  selected=selected===id?-1:id;
  if(selected>=0)frame(id===0||id===3?"neck":id<14?"upper":id<19?"lower":id<22?"bow":"bell");
  else frame("portrait");
  changed();
}
const pads=[...digits.slice(0,6),0].map(id=>{
  const b=document.createElement("button");
  b.title=ports[id]!.label+" · inspect";b.setAttribute("aria-label",b.title);
  b.onclick=()=>inspect(id);$("keys").appendChild(b);return b;
});
const notes=$("phase").querySelector("span")!;
const playText=$("play").querySelector("span")!,playIcon=$("play").querySelector("i")!;
const inspectText=$("inspect").querySelector("span")!;
const figure=$("figure").querySelector("b")!,phrase=$("figure").querySelector("span")!;
const picker=$<HTMLSelectElement>("jump");
const titleOf=(group:string)=>titles[group.charCodeAt(0)-65]!;
for(const f of figures){
  picker.add(new Option(f.group+"  ·  "+titleOf(f.group)+"  ·  "+time(f.start),f.group));
}
picker.selectedIndex=0;
picker.onchange=()=>{
  const target=figures.find(f=>f.group===picker.value);
  picker.selectedIndex=0; // Allow a second jump to the same figure.
  if(target)go(target.from,true);
};
const notation=$<HTMLSelectElement>("part"),strip=canvas("ribbon");
let heads:ReturnType<typeof part>=[];
function scoreMode(){
  const enabled=notation.value!=="wave";
  $("timeline").toggleAttribute("data-part",enabled);
  $("notation").toggleAttribute("data-part",enabled);
  $("notation").dataset.key=notation.value==="written"?"B♭":"C";
  write($("notation").querySelector("span")!,enabled?notation.value==="written"?"B♭ part":"Concert":"Score");
  strip.setAttribute("aria-label",enabled?"Saxophone part. Use Previous and Next to select a note.":"Waveform and concert pitches");
  heads=[];$("hover").hidden=true;changed();
}
notation.onchange=scoreMode;
const inlet=probes("tip",changed,show),outlets=probes("air",changed,show);
const column=probes("column",changed,show);
function retry(){
  message="";inlet.retry();outlets.retry();column.retry();
}
function ahead(t:number){
  const region=player.looping,next=t+.8*rate;
  if(region&&next>=region[1])return region[0];
  return Math.min(next,duration);
}

function study(r:Float32Array){
  const pending=model?.playerState();
  if(pending)return pending;
  if(!r[79])return "Waiting for the first breath";
  const mm=(m:number)=>(m*1000).toFixed(2)+" mm";
  const force=(n:number)=>Math.round(n*1000)+" mN";
  if(selected>=0){
    const i=digits.indexOf(selected),j=24+5*i;
    const k=i===8?"Thumb":i===6?"Left little":i===7?"Right little":ports[selected]!.label;
    return k+" · "+force(r[j+2]!)+" · "+r[j+3]!.toFixed(1)+" N tendon · "+mm(r[j+1]!)+" travel";
  }
  if(angle.value==="mouth")
    return "Tongue "+mm(r[70]!)+" · Lower lip "+force(r[74]!);
  if(angle.value==="body"||angle.value==="chest"){
    const flow=r[86]!*1e6;
    return ((r[79]!+r[80]!)*1000).toFixed(2)+" L · "+(flow<0?"In ":"Out ")+
      Math.abs(flow).toFixed(0)+" mL/s · "+mm(r[81]!);
  }
  if(angle.value==="octave")
    return "Thumb "+force(r[66]!)+" · Neck "+mm(.001*r[0]!)+" · Body "+mm(.001*r[3]!);
  let n=0,f=0;
  for(let i=0;i<9;i++){
    if(angle.value==="leftHand"&&[3,4,5,7].includes(i)||angle.value==="rightHand"&&[0,1,2,6,8].includes(i))continue;
    const x=r[26+i*5]!;
    if(x>.001)n++;
    f+=x;
  }
  return n+" contact"+(n===1?"":"s")+" · "+f.toFixed(2)+" N · Tap a key";
}

function display(data:Take|Stream,t:number,now:number,running:boolean){
  const recital="manifest" in data;
  const next=recital&&running?ahead(t):undefined;
  const fine=recital?inlet.get(data,t,next):data.tip;
  // Only someone studying a wave needs the 48 kHz column. Keep the
  // ordinary overview visible and labelled while a new page arrives.
  const studying=recital&&view==="bore"&&(!running||slow);
  const profile=studying?column.get(data,t,next):undefined;
  if(recital){
    at(row,data.overview,t);
    const sample=clamp(Math.round(t*SR),0,samples-1);
    if(profile)for(let k=0;k<229;k++)row[89+k]=read(profile,k,sample);
    if(fine)for(let k=0;k<9;k++)row[318+k]=read(fine,k,sample);
  }else row.set(data.row);
  const opening=row[321]!;
  const midi=recital?noteAt(t)?.midi:data.note;
  const cue=recital&&!midi?score.find(n=>n.start>t):undefined;
  write(notes,!recital?"Live · concert":pristine?"Opening fingering":midi?"Score · concert":"Score · rest");
  write($("note"),midi?nameOf(midi):"—");
  write($("hz"),midi?(440*Math.pow(2,(midi-69)/12)).toFixed(1)+" Hz":
    !recital?"Play a key":cue?"Next "+nameOf(cue.midi):"Release");
  write($("written"),midi?"Written "+writtenName(midi):!recital?"A♭3 – E6":!cue?"Room decay":
    rate<.1?((cue.start-t)*1000).toFixed(1)+" ms to entry":"Written "+writtenName(cue.midi));
  write($("breath"),(row[320]!*.001).toFixed(2)+" kPa");
  write($("gap"),!fine?"…":1000*opening<=-skew?"Closed":Math.max(0,1000*opening).toFixed(3)+" mm");
  if(tipView()){
    const {area,span}=slit(1000*opening);
    write($("readout"),fine?"Slit "+area.toFixed(3)+" mm² · "+span.toFixed(2)+" mm open":"Loading reed samples…");
  }
  for(const [j,b] of pads.entries()){
    const open=j===6?row[0]!+row[3]!:row[digits[j]!]!;
    b.style.backgroundColor="rgba(130,222,196,"+clamp(1-open).toFixed(2)+")";
    b.style.borderColor=open<.5?"#82dec4":"";
    b.setAttribute("aria-pressed",String(selected===(j===6?0:digits[j])));
  }
  if(dirty||now-lastTick>30||!running){
    signals(canvas("pressure"),canvas("opening"),data,t,fine);
    lastTick=now;
  }
  const stamp=recital?position():0,staff=notation.value!=="wave";
  if(recital&&(dirty||previous!==data||(!running&&lastRibbon!==stamp)||
      (staff?noteAt(stamp)!==noteAt(lastRibbon)||figureAt(stamp)!==figureAt(lastRibbon):Math.abs(stamp-lastRibbon)>.065))){
    if(staff){
      const page=heads[0]?.event;
      heads=part(strip,stamp,notation.value==="written",player.looping);
      if(page!==heads[0]?.event)$("hover").hidden=true;
    }
    else ribbon(strip,data,stamp,player.looping);
    previous=data;lastRibbon=stamp;
  }
  field?.prepare(view,row,!recital);
  if(recital&&dirty)write(inspectText,view==="air"&&field?.active.air===3?"Find an intake":
    view==="bore"?"Follow a wave":
    tipView()?(data.manifest.closures?.length?"Next tip closure":"Next reed contact"):
    view==="reed"?(field?.active.reed===2?"Next tongue contact":"Next reed contact"):"Inspect an attack");
  if(view==="portrait"||view==="bore"||view==="player")
    model?.draw(row,opening,(recital?data.manifest.kind:data.kind)==="gold",running);
  const air=view==="air"?(recital?outlets.get(data,t,next):data.air):undefined;
  field?.draw(view,row,t,data,fine,air,player.buffer,studying?profile??null:undefined);
  const overlay=canvas("overlay");
  if(tipView()){
    if(fine)aperture(overlay,1000*opening);
    else context(overlay);
  }
  if(view==="player"){
    write($("readout"),study(row));
    write($("hint"),angle.value==="chest"?"Total lung volume, air exchange and diaphragm travel.":
      angle.value==="mouth"?"Clearance at the tongue and lower lip load.":
      section?"Flexors and joint restraints move the keys.":"Choose Inside to see the joints and tendons.");
    if(selected<0){if(dirty)context(overlay);return;}
  }
  if(selected>=0&&model){
    const p=ports[selected]!,q=model.project(view==="player"?
      model.model.buttons[digits.indexOf(selected)]!.at:model.model.touches[selected]!);
    const {g,w,h}=context(overlay);
    const left=q.x>w*.53,edge=q.x+(left?-1:1)*Math.min(w*.23,115);
    const y=clamp(q.y-43,35,h-8);
    g.strokeStyle="#9ee6d4";g.fillStyle="#a1f5df";g.lineWidth=1.4;
    g.beginPath();g.arc(q.x,q.y,7,0,2*Math.PI);g.stroke();
    g.beginPath();g.moveTo(q.x,q.y);g.lineTo(edge,y);g.lineTo(edge+(left?-70:70),y);g.stroke();
    g.textAlign=left?"right":"left";g.font="600 13px Inter";
    g.fillText(view==="player"&&selected===0?"Octave":p.label,edge,y-8);
    if(view==="player")return;
    write($("hint"),p.label+" · "+(Math.max(1,p.r/2)*row[selected]!).toFixed(2)+" mm lift");
  }else if(dirty){
    if(view==="portrait"&&!tipView())context(overlay);
    write($("hint"),view==="bore"&&field?field.hint():
      tipView()?"One edge shuts first. At centre closure, air can still pass on the other side.":
      view==="spectrum"?"Drag in the plot to measure a frequency. Tap a band to reset.":
      view==="air"?"Compare the direct waves from the holes and the bell.":
      view==="reed"&&recital?"Step one sample with the two arrows beside speed.":"");
  }
}

function tick(now:number){
  raf=0;
  for(const b of document.querySelectorAll<HTMLElement>("[data-kind]"))
    b.setAttribute("aria-pressed",String(b.dataset.kind===(live.active?live.stream.kind:player.set?.manifest.kind??kind)));
  if(live.active){
    write($("status"),"");
    display(live.stream,live.stream.time,now,!live.stream.idle);
    dirty=false;
    return;
  }
  if(slow&&!player.set){
    // Hold a slow-motion request at its starting sample while loading.
    // If the first take failed, leave the play button ready to retry.
    last=now;
    if(!player.loading)slow=false;
  }else if(slow){
    clock+=Math.max(0,now-last)*rate*.001;last=now;
    const region=player.looping;
    if(region&&clock>=region[1])clock=region[0]+(clock-region[0])%(region[1]-region[0]);
    if(clock>=duration){clock=duration;stop();}
  }
  const running=slow||player.playing,t=position(),set=player.set;
  button("inspect").disabled=!set;
  write($("status"),message||(player.loading?(set?"Changing take…":"Preparing the recital…"):
    rate<.1?"Silent slow motion · "+Math.round(t*SR).toLocaleString()+" samples":""));
  icon(playIcon,slow||player.wanted?"pause":"play");
  const passage=figureAt(t);
  write(playText,player.wanted||slow?"Pause":rate<.1?"Slow motion":t>=duration?"Replay":
    t===passage.from?"Play from "+passage.group:t>0?"Resume":"Play recital");
  write($("time"),time(t));
  const {group}=passage;
  if(figure.textContent!==group){
    write(figure,group);write(phrase,titleOf(group));
    picker.setAttribute("aria-label","Jump to a figure. Current figure "+group+", "+titleOf(group));
  }
  seek.value=String(Math.round(SR*t));$("cursor").style.left=t*100/duration+"%";
  const repeat=button("loop"),label=["Repeat everything","Repeat this figure","Turn looping off"][loop]!;
  if(repeat.title!==label){
    repeat.setAttribute("aria-pressed",String(loop!==0));
    repeat.title=label;
    repeat.setAttribute("aria-label",label);
    write(repeat.querySelector("span")!,["Loop","Whole","Figure"][loop]!);
  }
  if(set)display(set,pristine?.216:t,now,running);
  else model?.draw(row,.0006,false,false);
  dirty=false;
  if(running)wake();
}
button("play").onclick=play;
for(const b of document.querySelectorAll<HTMLButtonElement>("[data-view]"))
  b.onclick=()=>switchTo(b.dataset.view as View);
$("modes").hidden=!versions.wasm;
function mode(on:boolean){
  if(on===live.active)return;
  stop();
  document.querySelector("main")!.toggleAttribute("data-live",on);
  button("recital").setAttribute("aria-pressed",String(!on));
  button("live").setAttribute("aria-pressed",String(on));
  for(const id of ["performer","devices","console"])$(id).hidden=!on;
  if(on)live.open(player.set?.manifest.kind??kind);
  else live.close();
  changed();
}
button("recital").onclick=()=>mode(false);
button("live").onclick=()=>mode(true);
button("restart").onclick=()=>go(0);
button("prev").onclick=()=>jump(false);button("next").onclick=()=>jump(true);
button("step").onclick=()=>step(1);button("stepback").onclick=()=>step(-1);
button("loop").onclick=()=>{
  if(slow)player.seek(clock);
  loop=(loop+1)%3;player.loop((["off","all","figure"] as const)[loop]!);
  if(slow)clock=player.now();
};
$("rate").onchange=e=>speed(+((e.target as HTMLSelectElement).value));
$("seat").onchange=e=>{seat=(e.target as HTMLSelectElement).value as Seat;select();};
for(const b of document.querySelectorAll<HTMLButtonElement>("[data-kind]")){
  b.onclick=()=>{
    const next=b.dataset.kind as Kind;
    if(live.active){if(next!==live.stream.kind){live.open(next);changed();}return;}
    kind=next;select();
  };
}
lens.onchange=()=>{selected=-1;frame(lens.value as Frame);};
angle.onchange=()=>{
  if(angle.value==="mouth"||angle.value==="chest")section=true;
  if(angle.value==="body")section=false;
  pose();
};
inside.onclick=()=>{section=!section;pose();};
button("home").onclick=()=>{
  selected=-1;
  if(view==="player"){model?.frame(angle.value as Study);changed();}
  else frame("portrait");
};
button("plus").onclick=()=>model?.move(1.26,0,0);
button("minus").onclick=()=>model?.move(1/1.26,0,0);
button("inspect").onclick=()=>{
  stop();
  retry();
  const data=player.set;
  if(view==="bore"&&data){
    const i=Math.round(position()*SR),fronts=data.manifest.fronts;
    const pulse=fronts.find(k=>k>i)??fronts[0];
    if(pulse!==undefined){go(pulse/SR);speed(.0025);return;}
  }
  if(view==="air"&&field?.active.air===3&&data){
    // Find the next actual inspiration in the respiratory probes.
    const p=data.overview,from=Math.floor(position()*125);
    let first=-1;
    const drawing=(i:number)=>read(p,85,i)>0&&read(p,86,i)<-1e-6;
    for(let i=1;i<p.rows;i++){
      if(!drawing(i)||drawing(i-1))continue;
      if(first<0)first=i;
      if(i>from){first=i;break;}
    }
    if(first>=0){go((first+8)/125);speed(.04);}
    return;
  }
  if((view==="reed"||tipView())&&data){
    const frame=Math.round(position()*SR);
    const {closures,tongue,lay}=data.manifest;
    const events=tipView()?(closures?.length?closures:lay):field?.active.reed===2?tongue:lay;
    const next=events.find(i=>i>frame)??events[0];
    if(next!==undefined){go(next/SR);speed(.0025);return;}
  }
  const n=score.find(n=>n.start>position()+.001)??score[0]!;
  const sample=player.set?.manifest.lay.find(i=>i>=SR*n.start&&i<SR*n.end);
  go((sample??SR*n.start)/SR);
  switchTo("reed");speed(.0025);
};
timelineKeys(seek,SR,play);
seek.oninput=()=>go(seek.valueAsNumber/SR);
seek.onpointermove=e=>{
  const rect=seek.getBoundingClientRect(),x=clamp(e.clientX-rect.x,0,rect.width);
  const t=x*duration/rect.width,n=noteAt(t),h=$("hover");
  h.hidden=false;write(h,time(t)+(n?" · "+nameOf(n.midi):""));h.style.left=clamp(x,52,rect.width-52)+"px";
};
seek.onpointerleave=()=>{$("hover").hidden=true;};
strip.onclick=e=>{
  const n=nearest(heads,e.offsetX);
  if(n)go(n.start,true);
};
strip.onpointermove=e=>{
  if(e.pointerType==="touch")return;
  const n=nearest(heads,e.offsetX);
  if(!n)return;
  const h=$("hover");
  write(h,time(n.start)+" · "+nameOf(n.midi)+" · Written "+writtenName(n.midi));
  h.style.left=clamp(e.offsetX,92,strip.clientWidth-92)+"px";h.hidden=false;
};
strip.onpointerleave=()=>{$("hover").hidden=true;};
button("about").onclick=button("method").onclick=()=>{
  live.allOff();$<HTMLDialogElement>("details").showModal();
};
button("screen").hidden=!document.fullscreenEnabled;
button("screen").onclick=()=>void (document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()).catch(show);
document.addEventListener("keydown",e=>{
  if(live.active||e.ctrlKey||e.metaKey||e.altKey||e.defaultPrevented||$<HTMLDialogElement>("details").open)return;
  if(e.target instanceof HTMLElement&&e.target.closest("input,select,button,a"))return;
  if(e.key===" "){e.preventDefault();if(!e.repeat)play();}
  else if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();jump(e.key==="ArrowRight");}
});
window.addEventListener("resize",changed);
void document.fonts.ready.then(changed);
select();
try{
  model=stage(canvas("scene"),$("renderer"),wake,inspect);
  field=fields(model,canvas("overlay"),changed);
}
catch(e){console.warn(e);write($("renderer"),"3D unavailable · pressure traces only");}
// The listening guide links to a figure and, optionally, its most
// useful view. A direct visit always starts paused.
const [cue,focus,notationMode]=location.hash.slice(1).split("/");
const entry=figures.find(f=>cue==="figure-"+f.group);
if(entry){
  go(entry.from);
  if(notationMode==="written"||notationMode==="concert")notation.value=notationMode;
  for(const b of document.querySelectorAll<HTMLButtonElement>("button[data-view]"))
    if(b.dataset.view===focus)b.click();
}
scoreMode();
