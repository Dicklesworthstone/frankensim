import {start} from "./violinStage";
import {barEnd,catalog,field,recording,palette,names,volumeFlow,type Field} from "./violinReplay";
import {compareD,exchange,plan,score,scopes,tour} from "./violinLessons";
import {resonances,powerText} from "./violinRadiation";
type Take=Field & {player:HTMLAudioElement;seats:HTMLAudioElement[]};
const el=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const setup=el<HTMLSelectElement>("setup"), jump=el<HTMLSelectElement>("jump");
const scrub=el<HTMLInputElement>("time"), play=el<HTMLButtonElement>("play");
const canvas=el<HTMLCanvasElement>("model"), status=el("status"),save=el<HTMLAnchorElement>("save");
const seek=el<HTMLCanvasElement>("envelope"), trace=el<HTMLCanvasElement>("trace");
const buttons=Array.from(document.querySelectorAll<HTMLButtonElement>("#views button"));
const mode=el<HTMLSelectElement>("mode");
const partial=el<HTMLSelectElement>("partial"),map=resonances();
const seat=el<HTMLSelectElement>("seat"),speed=el<HTMLSelectElement>("speed");
const measureNo=el<HTMLSelectElement>("measureNo"),span=el<HTMLSelectElement>("span");
const pin=Array.from(document.querySelectorAll<HTMLButtonElement>("#pin button"));
const pressed=(id:string)=>el(id).getAttribute("aria-pressed")==="true";
const press=(id:string,on:boolean)=>el(id).setAttribute("aria-pressed",String(on));
const takes:Take[]=[];
// Preserve the exporter indices. A single study only has the wound E.
const primary=catalog.length===2?1:0;
const views=[
  ["Guarneri del Gesù  ·  1743","Il Cannone","Follow the bow as it rolls across the strings. Each meter shows the force the hair applies to one string.","Bow force · N"],
  ["Hair and rosin","Stick & slip","Each edge can let go separately. Find a slip, step back one probe and compare the two curves. The dots follow the string carrying the most load.","Rosin rise · °C"],
  ["12 lowest modes","The soundboard","Where does the air move? Try mode 4 and find the peak flow in this bar. Compare the two openings with the moving wood. The sound keeps every mode.","Bridge power · mW"],
  ["Beneath the spruce","Bar & post","The bass bar runs under the low strings. The short post couples the plates. Mint arrows show power entering the bridge, amber arrows show power returning to the strings.","Bridge power · mW"],
  ["281 nodes · 440 triangles","The bridge","Click a triangle to follow its principal strain. Click again to follow the peak. Orange stretches, cyan compresses.","Bridge power · mW"],
  ["The left hand","Speaking length","A shorter length between finger and bridge raises the note. Watch a stop rock along the string during vibrato.","Speaking length · mm"],
  ["128 directions","Where sound goes","Longer rays carry more power. A gold dot marks the strongest direction. Turn the violin or choose a single resonance to see where its sound travels. Open Cycle study to follow a wave.","Bridge power · mW"],
  ["From low to high","Resonances","One row per body mode, one column per 10 ms. Click a band to see how that mode radiates in space. The complete instrument stays audible.","Bridge power · mW"],
];
const chapters:[number,string][]=[[1,"Opening"],[85,"Runs"],[89,"Arpeggio I"],[133,"D major"],
  [201,"Arpeggio II"],[209,"D minor"],[249,"Reprise"],[257,"Cadence"]];
let take:Take, stage:Awaited<ReturnType<typeof start>>|undefined, view=0, raf=0;
let initial=true,stoppedProbe=-1,request=0;
let audition:{time:number;window:number;offset:number}|undefined;
const phase=el<HTMLInputElement>("phase"),moments=el<HTMLSelectElement>("moments");
function highlightStudy(index:number){
  for(const b of document.querySelectorAll<HTMLButtonElement>("#comparisons button"))
    b.setAttribute("aria-pressed",String(Number(b.dataset.window)===index));
}
function leaveCycle(){
  request++;
  if(!take?.scope.cycle)return;
  stopSlow();
  take.scope.cycle=undefined;
  stoppedProbe=Math.round(stoppedProbe/16);
  el("cyclePanel").hidden=true;
  highlightStudy(-1);
  press("focusCycle",false);if(view===6)chooseView(6);
  el("slow").textContent="Slow motion";
}
async function study(index:number,offset=960){
  take.player.pause();stopSlow();
  const id=++request;
  try{
    const cycle=await take.scope.magnify(index);
    if(id!==request)return;
    if(view===7)chooseView(1);
    take.scope.cycle=cycle;
    press("focusCycle",true);el("cyclePanel").hidden=false;
    el("slow").textContent="1/400×";
    moments.value=String(index);
    highlightStudy(index);
    seekTo((cycle.start+offset)/96000);
    if(view===6)chooseView(6);
  }catch(e){if(id===request)failed(e)}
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

async function load(i:number){
  const f=await field(i,()=>{if(take?.meta===f.meta)paint(true)},failed);
  if(i===primary){
    f.scope.focus(0);
    void start(canvas,f.meta,el("renderer"),()=>paint(true)).then(model=>{
      stage=model;paint(true);
    }).catch(e=>{
      console.error(e);el("renderer").textContent="3D unavailable · audio and probes active";
    });
  }
  const player=await recording(i,0,f.meta);
  attach(player);
  takes[i]={...f,player,seats:[player]};
}
function attach(player:HTMLAudioElement){
  player.preservesPitch=false;
  player.onplay=player.onpause=player.onended=()=>{
    if(player!==take?.player)return;
    window.frameElement?.dispatchEvent(new Event(player.paused?"studio-pause":"studio-play"));
    symbol();paint(true);
  };
  player.onseeked=()=>{if(player===take?.player)paint(true)};
}

function symbol(){
  const paused=take.player.paused;
  play.setAttribute("aria-label",paused?"Play":"Pause");
  el("glyph").setAttribute("d",paused?"M7 4v20l17-10z":"M6 4h6v20H6zM16 4h6v20h-6z");
}
function plot(){
  const g=seek.getContext("2d")!,{width:w,height:h}=seek;
  const {frames}=take;
  g.clearRect(0,0,w,h);
  g.fillStyle="#7fb5ae";
  for(let k=0;k<w;k+=4){
    let load=0;
    const end=Math.ceil((k+4)*frames.length/(30*w));
    for(let j=Math.floor(k*frames.length/(30*w));j<end;j++){
      const at=30*j+6;
      load=Math.max(load,frames[at]!+frames[at+1]!+frames[at+2]!+frames[at+3]!);
    }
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
function paint(force=false){
  if(!take)return;
  const slow=pressed("slow"),paused=take.player.paused;
  if(view===1&&(!paused||slow||!force))el("explain").textContent="Amber · bridge side     Blue · nut side";
  const {cycle,rate}=take.scope;
  if(audition&&(take.player.ended||(!paused&&take.player.currentTime>=audition.time+.5))){
    const {time,window,offset}=audition;
    audition=undefined;take.player.pause();
    if(window>=0)void study(window,offset);
    else seekTo(time);
    return;
  }
  const clock=slow?slowTime:paused&&stoppedProbe>=0?stoppedProbe/rate:take.player.currentTime;
  const preview=initial&&!slow&&paused&&clock===0;
  const duration=take.meta.samples/take.meta.rate,t=preview?.19:Math.min(duration,clock);
  const i=Math.min(Math.floor(t*100+1e-6),take.frames.length/30-1);
  const at=Math.min(Math.floor(t*rate+1e-5),Math.floor(duration*rate)-1);
  if(!cycle&&!audition&&pressed("loop")&&t>=barEnd(take.meta,loopAt)/1000){
    const ended=take.player.ended;
    seekTo(take.meta.bars[loopAt-1]!/1000,false);
    if(ended)playTake();
    return;
  }
  if(force || at!==sample){
    sample=at;
    take.scope.focus(t);
    const base=take.frames.subarray(i*30,i*30+30);
    const pose=cycle?.pose(sample,base);
    const row=pose?.row??base;
    const weights=row.subarray(6,10);
    const state=take.scope.contact(at);
    const k=selected>=0?selected:view===1&&state&&state.owner>=0?state.owner:weights.indexOf(Math.max(...weights));
    const result=view===7?undefined:stage?.show(take,row,view,Number(view===6?partial.value:mode.value),{
      string:k,arrows:pressed("forces"),wire:pressed("mesh"),gain:pressed("bend")?100:0,sample,frame:i,coordinates:pose?.q});
    if(result){
      if(view===6)el("explain").textContent=cycle?"Direct pressure · 1–3.6 m · enlarged violin":result.air.sum>0?
        powerText(result.air.sum)+" · strongest ray "+(result.air.high/result.air.sum).toFixed(2)+"× mean":"No radiated power";
      el("strain").textContent=Math.abs(result.peak).toFixed(1)+" µε  ↗";
      if(view===4)el("explain").textContent=(result.locked?"Pinned":"Peak")+" · triangle "+(result.id+1)+" · "+result.value.toFixed(2)+" µε";
    }
    const next=take.meta.bars.findIndex(n=>n>1000*t+1e-5);
    bar=next<0?take.meta.bars.length-1:Math.max(1,next);
    el("bar").textContent=preview?"Preview · 190 ms":"Bar "+bar;el("now").textContent=time(clock);
    scrub.value=String(clock);el("cursor").style.left=(100*clock/duration)+"%";
    scrub.setAttribute("aria-valuetext",time(t)+", bar "+bar);
    measureNo.value=String(bar);lesson(bar);
    score(take,bar,t,row[1]!,k,pressed("draw"));
    if(view===7)map.update(take,i,bar,Number(partial.value));
    scopes(take,sample,k,seat.selectedIndex,view,Number(span.value));
    if(cycle){
      phase.value=String(sample-cycle.start);
      exchange(take,sample,k);
    }
    lines.forEach(({line,fill,number},k)=>{
      const length=Math.hypot(...take.meta.bridge[k]!.map((x,j)=>x-take.meta.nut[k]![j]!));
      const value=view===0?row[6+k]!:view===1?row[14+k]!:view===5?1000*length*row[2+k]!:1000*row[10+k]!;
      number.textContent=value.toFixed(view===1?1:2);
      line.style.color=palette[k]!;
      fill.style.background=view>=2&&view!==5?(value<0?"var(--amber)":"var(--cool)"):palette[k]!;
      const ratio=view===5?value/340:Math.tanh(Math.abs(value)/(view===0?1.2:view===1?30:4));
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
function chooseView(i:number){
  if(i===7)leaveCycle();
  view=i;buttons.forEach((b,k)=>b.setAttribute("aria-pressed",String(i===k)));
  ["label","title","description","measure"].forEach((id,j)=>el(id).textContent=views[i]![j]!);
  el("cross").hidden=el("release").hidden=el("sliding").hidden=i!==1;
  el("hear").hidden=i!==1&&i!==5;
  el("compareD").hidden=i!==5||!take.meta.unisons?.length;
  el("breath").hidden=el("scale").hidden=i!==2;
  el("angle").hidden=i!==0;el("inset").hidden=i>1;
  el("bend").hidden=i!==4;el("mesh").hidden=i!==4&&i!==2;
  if(i===6&&take.scope.cycle){
    el("title").textContent="Pressure waves";
    el("label").textContent="48 directions · outgoing field";
    el("description").textContent="Run at 1/400 speed. Orange crests compress the air, blue troughs rarefy it. Each ring marks another metre out to 3 m. The last edge is at 3.6 m. The hall reflections are absent here.";
  }
  partial.hidden=i<6||!!take.scope.cycle;el("waterfall").hidden=i!==7;
  el("forces").hidden=i>=5;
  el("forces").textContent=i===2?"Velocity arrows":i===3?"Power flow":i===4?"Load vectors":"Forces & stops";
  el("explain").textContent=[matchMedia("(pointer: coarse)").matches?"Drag to turn · Pinch to zoom":"Drag to turn · Wheel to zoom · Right drag to pan",
    "Amber · bridge side     Blue · nut side","Orange · outward     Mint · inward",
    "Mint · into bridge     Amber · back to string","","Coloured dots mark stopped strings","",
    "Select a band to inspect its radiation"][i]!;
  paint(true);
}
function stopSlow(){
  if(pressed("slow")){
    moving(false);stoppedProbe=Math.floor(slowTime*take.scope.rate+1e-5);take.player.currentTime=slowTime;
  }
}
function seekTo(t:number,restart=true){
  if(!take)return;
  audition=undefined;
  initial=false;
  if(view===1)el("explain").textContent="Amber · bridge side     Blue · nut side";
  const target=Math.min(Math.max(0,t),take.meta.samples/take.meta.rate);
  request++;
  const cycle=take.scope.cycle, n=Math.round(target*96000);
  if(cycle&&(n<cycle.start||n>=cycle.end))leaveCycle();
  stoppedProbe=take.player.paused?Math.round(target*take.scope.rate):-1;
  if(pressed("slow"))slowTime=target;
  else take.player.currentTime=target;
  if(restart){
    const next=take.meta.bars.findIndex(n=>n>1000*target+1e-5);
    loopAt=next<0?take.meta.bars.length-1:Math.max(1,next);
  }
  paint(true);
}
function failed(e:unknown){status.textContent=String(e);console.error(e)}
function playTake(){leaveCycle();stopSlow();initial=false;stoppedProbe=-1;take.player.play().catch(failed)}
function select(i:number){
  const studyIndex=take?.scope.cycle?moments.selectedIndex:-1,offset=Number(phase.value);
  leaveCycle();
  const t=pressed("slow")?slowTime:stoppedProbe>=0?stoppedProbe/6000:take?.player.currentTime??0, playing=take && !take.player.paused;
  take?.player.pause();
  take=takes[i]!;take.player=take.seats[seat.selectedIndex]!;
  compareD(take.meta,(index,k)=>{
    pin[k+1]!.click();
    chooseView(5);
    void study(index);
    canvas.scrollIntoView({block:"center"});
  });
  take.player.playbackRate=Number(speed.value);
  if(!initial)seekTo(t);else paint(true);
  plot();symbol();
  plan(take.meta,seat.selectedIndex);
  save.href=take.player.src;save.download="Chaconne-"+(i?"steel":"wound")+["","-gallery","-box"][seat.selectedIndex]+".flac";save.hidden=false;
  if(studyIndex>=0)void study(studyIndex,offset);
  if(playing)playTake();
}
async function main(){
  const info=el<HTMLDialogElement>("info");
  el("about").onclick=()=>info.showModal();el("close").onclick=()=>info.close();
  setup.selectedIndex=primary;
  await load(primary);
  const {meta}=takes[primary]!,duration=meta.samples/meta.rate;
  lesson=tour(meta,(b,v)=>{chooseView(v);seekTo(meta.bars[b-1]!/1000);canvas.scrollIntoView({block:"center"})});
  el("calibration").textContent=String(meta.scale);
  for(let i=1;i<meta.bars.length;i++)measureNo.add(new Option("Bar "+i,String(i)));
  meta.cycles.forEach(([b,n],i)=>{
    const name=n>=meta.bars[b]!*96?"After lift":"Bar "+b;
    moments.add(new Option(name+" · "+time(n/96000)+"."+String(Math.floor(n/96)%1000).padStart(3,"0"),String(i)));
  });
  el("compareD").onclick=()=>el("unison").scrollIntoView({block:"center"});
  select(primary);chooseView(0);
  el("focusCycle").onclick=()=>{
    if(take.scope.cycle){leaveCycle();paint(true);return}
    const now=sample*16;
    const nearest=meta.cycles.reduce((j,[,n],i)=>Math.abs(n-now)<Math.abs(meta.cycles[j]![1]-now)?i:j,0);
    void study(nearest);
  };
  el("resume").onclick=()=>{leaveCycle();paint(true)};
  moments.onchange=()=>void study(moments.selectedIndex);
  const point=(v:number)=>{
    const c=take.scope.cycle;
    if(!c)return;
    stopSlow();seekTo((c.start+Math.min(3839,Math.max(0,Math.round(v))))/96000);
  };
  phase.oninput=()=>point(Number(phase.value));
  el("exchange").onclick=e=>{const rect=el("exchange").getBoundingClientRect();point((e.clientX-rect.left)*3839/rect.width)};
  el("crawl").onclick=()=>el("slow").click();
  el("earlier").onclick=()=>el("prev").click();
  el("later").onclick=()=>el("next").click();
  meta.hz.forEach((hz,i)=>mode.add(new Option("Mode "+(i+1)+" · "+hz.toFixed(1)+" Hz",String(i))));
  meta.frequencies.forEach((hz,i)=>partial.add(new Option("Mode "+(i+1)+" · "+hz.toFixed(1)+" Hz",String(i))));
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
    take.player.pause();stopSlow();
    leaveCycle();
    const start=Math.ceil(meta.bars[bar-1]!/10),end=Math.ceil(barEnd(meta,bar)/10);
    let best=start,peak=-1;
    for(let i=start;i<end;i++){
      const row=take.frames.subarray(i*30,i*30+30);
      const value=Math.abs(volumeFlow(take.meta,row,Number(mode.value)).air);
      if(value>peak){peak=value;best=i}
    }
    seekTo(best/100);
  };
  el("end").textContent=" / "+time(duration);
  scrub.max=String(duration);scrub.disabled=play.disabled=false;
  scrub.oninput=()=>seekTo(Number(scrub.value));
  jump.add(new Option("Passages",""));
  for(const [b,name] of chapters){
    if(b>=meta.bars.length)continue;
    const t=meta.bars[b-1]!/1000;
    jump.add(new Option(b+" · "+name,String(t)));
    if([1,89,133,209].includes(b)){
      const btn=document.createElement("button");btn.style.left=100*t/duration+"%";
      btn.textContent=name;btn.onclick=()=>seekTo(t);el("chapters").append(btn);
    }
  }
  jump.onchange=()=>{if(jump.value)seekTo(Number(jump.value));jump.selectedIndex=0};
  buttons.forEach((b,i)=>b.onclick=()=>chooseView(i));
  pin.forEach((b,i)=>b.onclick=()=>{
    selected=i-1;
    pin.forEach((button,j)=>button.setAttribute("aria-pressed",String(j===i)));
    paint(true);
  });
  el("inset").onclick=()=>chooseView(4);
  span.onchange=()=>paint(true);
  speed.onchange=()=>take.player.playbackRate=Number(speed.value);
  el("loop").onclick=()=>{press("loop",!pressed("loop"));loopAt=bar};
  el("slow").onclick=()=>{
    if(pressed("slow"))stopSlow();
    else{
      take.player.pause();initial=false;slowTime=sample/take.scope.rate;last=performance.now();moving(true);
    }
    paint(true);
  };
  el("release").onclick=()=>{
    const target=take.scope.nextRelease(sample);
    take.player.pause();stopSlow();
    if(target===undefined){el("explain").textContent=take.scope.cycle?"No later release in this window":"No grip-to-slip transition in the next second";return}
    seekTo(target/take.scope.rate);
    el("explain").textContent="At release · Step back to compare";
  };
  el("cross").onclick=()=>{
    const swap=take.scope.nextCrossing(sample);
    take.player.pause();stopSlow();
    if(!swap){el("explain").textContent=take.scope.cycle?"No later crossing in this window":"No crossing in the next four seconds";return}
    seekTo(swap.at/take.scope.rate);
    el("explain").textContent="Most load moves from "+names[swap.from]+" to "+names[swap.to];
  };
  el("hear").onclick=()=>{
    const time=sample/take.scope.rate,window=take.scope.cycle?moments.selectedIndex:-1,offset=Number(phase.value);
    stopSlow();take.player.pause();leaveCycle();
    seekTo(Math.max(0,time-.5));
    audition={time,window,offset};
    playTake();
  };
  for(const id of ["bend","mesh","forces","expand"])el(id).onclick=()=>{
    press(id,!pressed(id));paint(true);
  };
  el("closer").onclick=()=>stage?.zoom(.76);el("farther").onclick=()=>stage?.zoom(1.3);
  for(const b of document.querySelectorAll<HTMLButtonElement>("[data-focus]"))
    b.onclick=()=>stage?.reset(view,b.dataset.focus);
  el("home").onclick=()=>stage?.reset();
  const goto=(b:number)=>seekTo(meta.bars[Math.max(0,Math.min(b-1,meta.bars.length-2))]!/1000);
  measureNo.onchange=()=>goto(Number(measureNo.value));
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
    seekTo(((1-u)*meta.bars[bar-1]!+u*barEnd(meta,bar))/1000);
  };
  for(const [id,d] of [["prev",-1],["next",1]] as const){
    el(id).onclick=()=>{
      take.player.pause();stopSlow();
      if(take.scope.cycle)point(sample+d-take.scope.cycle.start);
      else seekTo((sample+d)/6000);
    };
  }
  play.onclick=()=>{audition=undefined;take.player.paused?playTake():take.player.pause()};
  const pause=()=>{audition=undefined;stopSlow();take.player.pause()};
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();else paint(true)});
  window.addEventListener("pagehide",e=>{
    pause();if(e.persisted)return;
    stage?.dispose();
    for(const t of takes){if(!t)continue;t.scope.dispose();for(const p of t.seats)URL.revokeObjectURL(p.src)}
  });
  if(window.frameElement){
    const parent=window.frameElement as HTMLElement;
    new ResizeObserver(()=>{parent.style.height=document.querySelector("main")!.offsetHeight+"px"}).observe(document.querySelector("main")!);
    new IntersectionObserver(entries=>{if(!entries[0]?.isIntersecting)pause()}).observe(canvas);
    parent.addEventListener("studio-pause",pause);
  }
  document.addEventListener("keydown",e=>{
    if(e.code==="Space" && e.target===document.body && !info.open){e.preventDefault();play.click()}
    if(e.key==="Home"&&e.target===document.body){e.preventDefault();stage?.reset()}
    if(e.target===document.body&&!info.open&&e.key==="ArrowRight")goto(bar+1);
    if(e.target===document.body&&!info.open&&e.key==="ArrowLeft")goto(bar-1);
  });
  status.textContent=catalog.length===1?"Single take · 96 kHz":"96 kHz · Loading alternate E string…";
  if(catalog.length===2){
    await load(1-primary);setup.disabled=false;
    setup.onchange=()=>select(setup.selectedIndex);
  }
  status.textContent="Loading the hall microphones…";
  for(const s of [1,2])for(const [i,t] of takes.entries()){
    const audio=await recording(i,s,t.meta);attach(audio);t.seats.push(audio);
  }
  seat.disabled=false;seat.onchange=()=>select(setup.selectedIndex);
  status.textContent="96 kHz · Offline simulation · Timeline shows bow force";
}
main().catch(failed);
