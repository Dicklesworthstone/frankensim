import "./study.css";
import {hall} from "./hall.ts";
import {inspector,overlays} from "./inspector.ts";
import {workshop} from "./workshop.ts";
import {breathLab} from "./breathLab.ts";
import {playable} from "./playable.ts";
import {playerLesson} from "./playerLesson.ts";
import type {stage,Inset} from "./recitalStage.ts";
import {labels} from "./annotations.ts";
import {openTake,loadHead,book,useWorker,performedGesture,type Body,type Recording} from "./studyArchive.ts";
import FieldWorker from "./fieldWorker.ts?worker&inline";
import {listen,capsule} from "./listening.ts";
import {instruction,cameraFor,type Lens} from "./lessons.ts";
import {scoreView} from "./scoreView.ts";
import {playAsMusic} from "../live/liveAudio.ts";
import {onLine,program} from "../insist.ts";
import {timelineKeys} from "../handling.ts";
useWorker(new FieldWorker());
import {clamp} from "./observatory.ts";

const el=(id:string)=>document.getElementById(id)!;
const select=(id:string)=>el(id) as HTMLSelectElement;
const btn=(id:string)=>el(id) as HTMLButtonElement;
const write=(id:string,text:string)=>{if(el(id).textContent!==text)el(id).textContent=text;};
const toggle=(id:string,inUse:boolean)=>el(id).setAttribute("aria-pressed",String(inUse));
const driver=select("instrument"),receiver=select("listener"),bar=select("bar");
const seek=el("seek") as HTMLInputElement;
const roll=el("roll") as HTMLCanvasElement;
const views=Array.from(document.querySelectorAll<HTMLButtonElement>("[data-view]"));
const clock=(t:number)=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
let a:Recording|undefined,scene:Awaited<ReturnType<typeof stage>>|undefined;
let teacher:ReturnType<typeof instruction>,score:ReturnType<typeof scoreView>;
let locate=(fraction:number)=>fraction;
let lens:Lens="whistle",frame=0,guide=true,loop=false,slow=false,wide=false;
let time=0,from=0,stamp=0,saved=0,cue=true;
hall(el("hall") as HTMLCanvasElement);
let sample=0,microJob="";
const controls=overlays();
const anatomy=playerLesson(schedule,t=>{stop();jump(t);});
const jetView=()=>lens==="edge"||lens==="work";
const inspection=inspector(controls,schedule,i=>scene?.frameAt(i),(index,play)=>{
  if(!a||loading||bad)return;
  stop();jump(index/48000);
  if(play)start();
},ear=>{receiver.value=String(ear);receiver.dispatchEvent(new Event("change"));},()=>scene?.adjust(0));
let ctx:AudioContext|undefined,source:ReturnType<typeof listen>|undefined;
const context=()=>{
  if(ctx)return ctx;
  playAsMusic();
  const made=ctx=new AudioContext({sampleRate:48000});
  // A call or an alarm takes the speaker away. The live whistle says so itself.
  made.onstatechange=()=>{
    if(made.state!=="running"&&source)silent("The sound was interrupted. Press Play to go on.");
  };
  return made;
};
const lab=workshop(context);
const breath=breathLab(context,schedule);
const live=playable(context,()=>{
  if(a)schedule();
  else void choose("concert",query.has("gold"));
});
// The instrument needs its solver and its mesh. It does not wait for the
// recital, and it still plays when the recital cannot be had.
btn("play-live").onclick=()=>{
  pausePlayback();
  const metal=a?gold:query.has("gold"),b=a??book("concert",metal);
  void live.open(b,prepareScene(metal).then(s=>{
    if(!a)s?.resizeBody(Float32Array.from(b.geometry));
    return s;
  }));
};
btn("play-live").disabled=false;
btn("breathe").onclick=()=>{
  if(!a||!scene||loading||bad)return;
  pausePlayback();breath.open(a,scene);
};
btn("shape").onclick=()=>{
  if(!a?.room||loading||bad)return;
  pausePlayback();lab.open(a);
};
let loading=false,bad=false,waiting="",requestId=0;
let gold=false,intent=0,scrubTimer=0,resumeDrag=false;
let loopEnd=0,loopStart=0;
const side=()=>a?.room?Number(receiver.value):-1;
const position=()=>{
  if(source)return source.position();
  if(slow)return from+Math.max(0,performance.now()-stamp)/(jetView()?400000:200000);
  return time;
};
function stop(){
  // Before the first take is attached, time can already be the requested
  // bar. There is no previous transport to stop or clamp in that case.
  if(a)time=Math.min(position(),a.duration);
  source?.stop();source=undefined;
  slow=false;
  btn("play").classList.remove("active");
  write("play","Play");btn("play").setAttribute("aria-label","Play");toggle("crawl",false);
}
// The dialogs look after their own controls, and the live whistle's door
// stays open.
const desk=()=>Array.from(document.querySelectorAll<HTMLButtonElement>("main :is(button,select,input)"))
  .filter(b=>b.id!=="play-live");
const why=(reason:unknown)=>reason instanceof Error?reason.message:String(reason);
/** There is no performance to show. */
function error(reason:unknown){
  bad=true;intent++;stop();
  for(const b of desk())b.disabled=true;
  write("retry","Reload studio");btn("retry").hidden=btn("retry").disabled=false;
  write("status","The performance could not be opened. "+why(reason));
  document.body.dataset.ready="error";
  el("stage").setAttribute("aria-busy","false");write("loadingText","Load failed");
  write("context","Check the message below the studio.");
}
// One file that cannot be had costs its own second of the performance and
// not the studio. Ask for it again on request, and reload the page if that
// did not help.
let offline=false,asked=false,missing="";
function miss(reason:unknown,key=""){
  if(!a){error(reason);return;}
  // Redrawing the same instant does not ask again by itself.
  missing=key;
  stop();
  write("retry",asked?"Reload studio":"Try again");btn("retry").hidden=false;
  write("status","This part could not be loaded. "+why(reason));
}
function calm(){
  missing="";btn("retry").hidden=true;
  if(!offline)write("status","");
}
function silent(message:string){stop();schedule();write("status",message);}
btn("retry").onclick=()=>{
  if(bad||asked){location.reload();return;}
  asked=true;calm();waiting=microJob="";schedule();
};
onLine(lost=>{
  offline=lost;
  const opening=live.active()&&el("live").dataset.status==="loading";
  write(opening?"live-help":"status",lost?"The connection was lost. Loading goes on as soon as it is back.":
    opening?"Starting the 48 kHz air column…":loading?"Checking the performance and its field recordings…":"");
});
function schedule(){
  if(requestId)return;
  requestId=requestAnimationFrame(()=>{requestId=0;render();});
}
const inset:Inset=(...args)=>{
  if(live.active())return;
  if(breath.active())return breath.inset(...args);
  if(lens==="player")return;
  if(a&&teacher)labels(a,frame,teacher.probe(),guide,lens==="work",controls,sample,side())(...args);
};
function render(){
  if(!a||bad||breath.active()||live.active())return;
  time=clamp(position(),0,a.duration);
  if(slow&&time>=a.duration)stop();
  const t=cue?.075:time;
  const fine=jetView()&&!source;
  const index=clamp(Math.round(t*48000),0,a.count-1);
  const exact=fine?Math.floor(index/8):clamp(Math.round(t*6000),0,a.n*16-1);
  const second=Math.floor(exact/6000);
  a.focus(second);
  const span=lens==="spectrum"?4300:lens==="player"?3000:110;
  const left=exact%6000<span,right=exact%6000>=6000-span||!!source||slow;
  const key=[a.digest,second,lens,side(),left,right].join(":");
  const available=a.hasPage(second)&&a.hasAudio(second,side())&&(lens!=="space"||a.hasRays(second));
  const detail=fine&&a.hasDetail(second)?a.instant(index):undefined;
  const rawKey=a.digest+":"+second;
  if(missing&&missing!==key)calm();
  if(fine&&!detail&&microJob!==rawKey&&!missing){
    const current=a;
    microJob=rawKey;
    void a.microscope(second).then(()=>{
      if(microJob===rawKey)microJob="";
      if(a===current)schedule();
    }).catch(e=>{
      if(microJob===rawKey){microJob="";if(a===current&&jetView()&&!source)miss(e,key);}
    });
  }
  if(!missing&&(waiting!==key||(!available&&!a.inFlight(second,side(),lens==="space")))){
    waiting=key;
    const current=a,ear=side(),space=lens==="space";
    for(const i of [second,...left?[second-1]:[],...right?[second+1]:[]]){
      void prepare(current,i,ear,space).then(()=>{
        if(a!==current)return;
        if(waiting===key&&i===second)asked=false;
        schedule();
      }).catch(e=>{
        // Abandoned seeks and speculative lookahead cannot invalidate
        // verified audio. Retry a failed neighbour when it becomes current.
        if(a===current&&waiting===key&&i===second)miss(e,key);
      });
    }
  }
  // Follow the requested cursor immediately using the verified score.
  // Do not pair an old field with the new score while a page is pending.
  document.body.toggleAttribute("data-solving",!available);
  const k=Math.floor(exact/16);
  let current=a.notes.length-1;
  while(current>0&&a.notes[current]!.start>k)current--;
  const note=a.notes[current]!;
  const currentBar=String(score.barAt(t));
  if(bar.value!==currentBar)bar.value=currentBar;
  write("symbol",a.id==="sweep"?"G":k>=note.end?"—":note.name);
  write("gesture",a.id==="sweep"?"fixed":k>=note.end?"rest":performedGesture(note,a.summary));
  write("clock",clock(time>=a.duration?Math.round(a.duration):time)+" / "+clock(Math.round(a.duration)));
  if(!scrubTimer)seek.value=String(Math.round(time*6000));
  locate=score.draw(t,note,side());
  if(!available){
    if(slow){from=time=fine?index/48000:exact/6000;stamp=performance.now()+16;}
    write("precise","Solving field…");
    if(source||slow)schedule();
    return;
  }
  frame=exact;
  const row=detail??a.sample(frame)!;
  sample=detail?index:8*frame;
  if(fine&&!detail&&slow){from=time=index/48000;stamp=performance.now()+16;}
  document.body.dataset.sample=String(sample);
  document.body.dataset.precision=detail?"48000":"6000";
  write("precise",fine&&!detail?"Resolving jet…":cue?"Preview · 75 ms":(sample/48).toFixed(3)+" ms");
  write("resolution",detail?"48 kHz":"6 kHz");
  if(lens==="player")anatomy.draw(frame);
  else teacher.draw(frame,k,capsule(side()),sample,detail,controls.partials);
  inspection.draw(a,sample,row,side(),teacher.probe(),!!detail);
  const camera=cameraFor(lens);
  const player=camera==="holes"?a.player(frame):undefined;
  const region=lens==="player"?anatomy.view():{region:"grip" as const,hole:teacher.focus().hole};
  scene?.show(camera,row,controls.width,camera==="column"&&controls.relief?
    age=>age>exact?undefined:a?.sample(exact-age):undefined,
    player?{...player,...region,labels:guide&&lens==="player"}:undefined);
  document.body.dataset.frame=String(frame);
  if(source||slow)schedule();
}
function start(){
  if(!a||bad||loading)return;
  if(time>=a.duration)time=0;
  try{
    ctx=context();
    if(ctx.sampleRate!==48000)return silent("This audio device did not accept 48 kHz.");
    void ctx.resume().catch(()=>{if(source===session)silent("The browser held the sound back. Press Play again.");});
  }catch(e){silent("The sound could not start. "+why(e));return;}
  cue=false;calm();
  if(loop&&(time>=loopEnd||time<loopStart))time=loopStart;
  window.frameElement?.dispatchEvent(new Event("studio-play"));
  btn("play").setAttribute("aria-label","Pause");
  const session=listen(ctx,a,side(),time,loop?[loopStart,loopEnd]:null,()=>{
    stop();time=a?.duration??0;schedule();
  },miss,starved=>{if(!loading&&!offline)write("status",starved?"Waiting for verified audio…":"");});
  source=session;
  btn("play").classList.add("active");write("play","Pause");schedule();
}
function play(){
  if(!a||bad)return;
  if(loading){if(source)pausePlayback();return;}
  // Commit the last audio frame before exposing the paused controls.
  // An immediate A/B switch must see the same cursor as the microscope.
  if(source){stop();render();return;}
  stop();start();
}
function unloop(){loop=false;toggle("loop",false);}
function jump(t:number){
  if(!a||loading||bad)return;
  const resume=!!source;
  stop();cue=false;waiting="";
  calm();unloop();
  time=clamp(t,0,a.duration);
  if(resume)start();
  schedule();
}
function show(next:Lens){
  if(slow){from=time=position();stamp=performance.now();}
  if(next!==lens)scene?.invalidate();
  lens=next;
  inspection.show(next);
  write("crawl",jetView()?"▷ 1/400":"▷ 1/200");
  teacher.show(lens);
  if(lens==="player"&&a)anatomy.controls(a);
  for(const b of views){
    if(b.dataset.view==="whistle")b.textContent=a?.id==="sweep"?"Octaves":"Whistle";
    b.setAttribute("aria-pressed",String(b.dataset.view===(lens==="sweep"?"whistle":lens)));
  }
  if(a?.id==="sweep")hint("Choose Octaves, then Rising and Falling. At almost the same pressure, count the blue bulges.");
  else hint({
    whistle:"Two calls, then a jig in 6/8. Open Player to follow the breath between the calls.",
    player:"Choose a region and jump to a contact or intake. Use 1/200 to slow the motion, or press . to advance one sample.",
    holes:"Pick a finger below the graph to check its flow. Choose Player → Pad to inspect the seal.",
    column:"Try Head, then Tube. Gold stiffens the head but the thin gold tube flexes more than brass. Each pair of bars shares a scale.",
    edge:"Pause, then choose Next crossing. Step back one sample to see which side of the lip the jet was on.",
    work:"Watch the dipole arrow reverse. The sign of work also depends on the direction of the flow.",
    space:"Use 1/200 to follow a pulse. The whistle inside the ring is enlarged to show its orientation.",
    spectrum:"Trace a gold ridge with the pointer. Compare its frequency on the D and the shorter E♭.",
    sweep:"Try the same pressure on both branches.",
  }[lens]);
  schedule();
}
function barJump(i:number){
  if(!a||!score)return;
  const n=score.bars[clamp(i,0,score.bars.length-1)]!;
  jump(n.start/375);
}
function step(direction:number){
  if(!a||loading||bad)return;
  const rate=jetView()?48000:6000;
  const start=Math.min(a.duration*rate-1,Math.round((cue?.075:position())*rate));
  stop();unloop();cue=false;
  time=clamp(start+direction,0,a.duration*rate-1)/rate;schedule();
}
function hint(s:string){write("hint",s);}
function describe(r:Recording){
  const mm=(j:number)=>r.g[j]!*1000;
  write("dimensions","Davies’s Clare D dimensions "+(r.id==="clare"?"at full size":"scaled to 94.39%")+
    ". The bore runs "+mm(8).toFixed(1)+" mm from window centre to foot. The gap to the labium is "+
    mm(19).toFixed(2)+" mm. The exit height is "+mm(17).toFixed(2)+" mm.");
  write("digest",r.digest);
  write("acoustics",r.room?"The stereo pair spans 17 cm on the player’s side, centred 50 cm from the window. Each ear receives a direct field and "+
    r.room.images.toLocaleString("en-US")+" image paths in a "+r.room.room[0].join(" × ")+
    " m hall. The first reflection arrives "+(1000*r.room.first).toFixed(1)+
    " ms after the wave crosses the one-metre surface. The near mic is at the midpoint in free air. Three more mics lie one metre from the window, at broadside and 48.6° toward each end.":"The breath study uses the near microphone alone.");
}
// Keep the last pair hot for immediate A/B comparisons. Shared head
// geometry and the WebAssembly module are loaded just once per size.
const records=new Map<string,Promise<Recording>>();
function record(m:ReturnType<typeof book>){
  let value=records.get(m.digest);
  if(!value){
    value=openTake(m);
    records.set(m.digest,value);
    void value.catch(()=>{if(records.get(m.digest)===value)records.delete(m.digest);});
    for(const digest of records.keys()){
      if(records.size<=2)break;
      if(digest!==a?.digest&&digest!==m.digest)records.delete(digest);
    }
  }
  return value;
}
async function prepare(r:Recording,i:number,ear:number,space:boolean){
  await Promise.all([r.page(i),ear>=0?r.receiver(i,ear):null,space?r.radiation(i):null]);
}
function metalInfo(r:Recording){
  const w=r.source.wall;
  const g=(v:number)=>v.toFixed(1)+" g";
  const normal=book(r.id,false).source.wall,other=book(r.id,true).source.wall;
  document.body.dataset.gold=String(gold);toggle("material",gold);
  write("material-action",gold?"Return to the brass whistle and polymer head":"What if the entire whistle were made of 14K gold?");
  write("stock",gold?"14K yellow gold":"Brass & polymer");
  write("mass",g(w.grams)+"  ·  "+(other.grams/normal.grams).toFixed(1)+"× the mass in gold");
  write("result",gold?"Balance moves "+(normal.balance-other.balance).toFixed(1)+" mm toward the mouth. Try Bore.":
    "Same fingers, same breath. The walls flex differently.");
  const start=r.g[27]!+r.g[13]!-r.g[14]!;
  const beam=el("balance").style;
  beam.setProperty("--fulcrum",100*(w.balance*.001-start)/(r.g[8]!-start)+"%");
  beam.setProperty("--head-length",100*r.g[14]!/(r.g[8]!-start)+"%");
  write("moment","Balance  ·  "+w.balance.toFixed(1)+" mm from window");
  write("metal-detail","The model puts "+g(w.headG)+" in the head and "+g(w.tubeG)+" in the tube. "+
    "Switching to gold brings the balance point "+(normal.balance-other.balance).toFixed(1)+" mm closer to the mouth. "+
    "At 1 kPa the free tube expands radially by about "+(w.free*r.g[9]!*5e11).toFixed(2)+" nm. "+
    "The material switch keeps the same score, six covers and pressure commands.");
}
let savedBody:Body="concert",savedSide="0";
let drawing:Promise<typeof scene>|undefined;
function prepareScene(aurum:boolean){
  const original=book("clare");
  return drawing??=(async()=>{
    let parts;
    try{parts=await Promise.all([program(()=>import("./recitalStage.ts")),loadHead(original)]);}
    catch{
      // The download failed and not the graphics. The next change of
      // whistle, or opening the live one, asks again.
      drawing=undefined;
      write("renderer","The 3D view did not arrive · traces active");
      return undefined;
    }
    try{
      const next=await parts[0].stage(el("stage"),el("renderer"),Float32Array.from(original.geometry),parts[1],inset,aurum);
      // The recording or even a material change may finish before the mesh.
      if(a){
        next.resizeBody(a.g);
        next.metal(gold);
        btn("breathe").disabled=loading||bad;
        schedule();
      }
      return scene=next;
    }catch{
      write("renderer","3D unavailable · traces active");
      return undefined;
    }
  })();
}
// Everything on the desk that this take has a use for.
function unlock(){
  const sweep=a?.id==="sweep";
  for(const b of desk())b.disabled=false;
  btn("breathe").disabled=!scene;
  for(const b of [driver,receiver,bar,btn("before"),btn("after"),...views.filter(v=>v.dataset.view==="space")])b.disabled=sweep;
  loading=false;
  document.body.dataset.ready="yes";
  el("stage").setAttribute("aria-busy","false");
}
async function choose(id:Body,aurum=gold){
  if(loading||bad)return;
  commitDrag();
  const sweep=id==="sweep",entering=sweep&&a?.id!=="sweep",leaving=!sweep&&a?.id==="sweep";
  if(entering&&a){savedBody=a.id;savedSide=receiver.value;saved=position();}
  if(entering||leaving){stop();unloop();cue=false;}
  const token=++intent;
  loading=true;bad=false;
  const m=book(id,aurum);
  // Prime the requested bar's actual checkpoint on a cold link. Later
  // changes of body or material must follow the player's current time.
  if(!a&&!sweep&&query.has("bar")&&!query.has("breath")){
    const requested=query.get("bar");
    const first=m.notes.find(n=>n.bar>0&&String(n.bar)===requested);
    if(first){time=(first.downbeat??first.start)/375;cue=false;}
  }
  const ear=sweep?-1:Number(leaving?savedSide:receiver.value);
  document.body.dataset.ready="loading";
  calm();
  if(!offline)write("status","Checking the performance and its field recordings…");
  // A disabled control drops the keyboard's place. Give it back afterwards.
  const place=document.activeElement;
  const settle=()=>{
    unlock();
    if(document.activeElement===document.body&&place instanceof HTMLElement)place.focus({preventScroll:true});
  };
  for(const b of desk())b.disabled=true;
  // The current take remains audible while loading. Pause must still work.
  btn("play").disabled=!source;
  try{
    const progress=el("progress") as HTMLProgressElement;
    el("stage").setAttribute("aria-busy","true");
    progress.value=0;write("loadingText",aurum?"Solving gold…":"Preparing…");
    void prepareScene(aurum);
    const loaded=record(m).then(async r=>{
      // The old recording keeps playing while the target loads. Prime
      // both sides of a boundary so the change cannot land on stale data.
      const t=entering?0:leaving?saved:position();
      const s=Math.min(Math.floor(t),r.pages.length-1);
      const space=lens==="space"&&!sweep;
      const tasks=[prepare(r,s,ear,space)];
      if(source||t-s>.28)tasks.push(prepare(r,s+1,ear,space));
      if(s>0&&t-s<.72)tasks.push(prepare(r,s-1,ear,space));
      if(source&&loop)tasks.push(prepare(r,Math.floor(loopStart),ear,space));
      await Promise.all(tasks);
      return r;
    });
    const r=await loaded;
    if(bad)return;
    const resume=!!source&&token===intent;
    const wasSlow=slow;
    stop();
    if(entering)time=0;
    if(leaving)time=saved;
    const s=Math.min(Math.floor(time),r.pages.length-1);
    if(!r.hasPage(s)||!r.hasAudio(s,ear))await prepare(r,s,ear,lens==="space"&&!sweep);
    if(bad)return;
    if(a?.geometry[8]!==m.geometry[8])scene?.resizeBody(r.g);
    scene?.metal(aurum);
    a=r;gold=aurum;waiting="";
    records.delete(m.digest);records.set(m.digest,loaded);
    while(records.size>2)records.delete(records.keys().next().value!);
    progress.value=100;
    score=scoreView(a,el("wave") as HTMLCanvasElement,roll);
    bar.replaceChildren(...score.bars.map(n=>new Option(n.bar?"Bar "+n.bar:sweep?"Sweep":"Call",String(n.bar))));
    teacher=instruction(a,jump,schedule,teacher?.focus());
    seek.max=String(a.n*16-1);
    show(sweep&&entering?"sweep":lens==="sweep"&&!sweep?"whistle":lens);
    write("sweep",sweep?"Return to the jig":"One breath, two octaves ↗");
    for(const id of ["turn","height","call","shape","rest"])el(id).hidden=sweep;
    if(sweep){
      receiver.value="-1";driver.value="concert";
      hint("Try Rising and Falling. The pressure is almost identical. Count the bulges in blue, then press Play.");
    }else{
      receiver.value=String(ear);driver.value=id;
      if(id==="cool")hint("The fingers and breath commands are unchanged. Can you hear the tuning shift?");
      else if(id==="clare")hint("The tube and windway are longer. Listen to the same run one semitone lower.");
    }
    describe(r);metalInfo(r);
    document.body.dataset.body=id;
    settle();calm();
    render();
    if(resume&&token===intent)start();
    else if(wasSlow&&token===intent){from=time;stamp=performance.now();slow=true;toggle("crawl",true);schedule();}
  }catch(e){
    if(!a){loading=false;error(e);return;}
    // The take that was playing is still whole. Go back to it.
    settle();
    driver.value=a.id==="sweep"?"concert":a.id;
    write("status","That performance could not be loaded, so this one stays. "+why(e));
    schedule();
  }
}
// Start the counterfactual only on explicit interest. A speculative
// network failure must never stop a verified take already playing.
async function primeMetal(){
  const current=a;
  if(!current||loading||bad)return;
  const r=await record(book(current.id,!gold));
  if(current!==a||loading)return;
  const s=Math.min(Math.floor(position()),r.pages.length-1);
  await prepare(r,s,side(),lens==="space");
}
btn("material").onpointerenter=btn("material").onfocus=()=>{void primeMetal().catch(()=>{});};
btn("material").onclick=()=>{if(a)void choose(a.id,!gold);};
btn("sweep").onclick=()=>void choose(a?.id==="sweep"?savedBody:"sweep");
driver.onchange=()=>void choose(driver.value as Body);
receiver.onchange=()=>{
  const active=!!source;
  stop();waiting="";
  if(active)start();
  schedule();
};
btn("loop").onclick=()=>{
  if(!a)return;
  const active=!!source;stop();
  loop=!loop;toggle("loop",loop);
  const barIndex=score.barAt(time);
  loopStart=score.bars[barIndex]!.start/375;
  loopEnd=(score.bars[barIndex+1]?.start??a.n)/375;
  if(active)start();
};
bar.onchange=()=>barJump(Number(bar.value));
btn("before").onclick=()=>barJump(score.barAt(position())-1);
btn("after").onclick=()=>barJump(score.barAt(position())+1);
btn("play").onclick=play;
btn("back").onclick=()=>step(-1);
btn("next").onclick=()=>step(1);
btn("crawl").onclick=()=>{
  const moving=slow;
  const t=cue?frame/6000:position();
  stop();unloop();cue=false;time=t;
  if(!moving){
    if(time>=a!.duration)time=0;
    from=time;stamp=performance.now();slow=true;toggle("crawl",true);
  }
  schedule();
};
// A pointer drag can traverse all 58 checkpoints in a fraction of a
// second. Coalesce intermediate requests and commit on release.
function commitDrag(){
  if(!scrubTimer)return;
  clearTimeout(scrubTimer);scrubTimer=0;
  const playAgain=resumeDrag;resumeDrag=false;
  jump(+seek.value/6000);
  if(playAgain&&!source)start();
}
seek.oninput=()=>{
  resumeDrag||=!!source;
  stop();
  clearTimeout(scrubTimer);
  scrubTimer=window.setTimeout(commitDrag,90);
};
seek.onchange=commitDrag;
timelineKeys(seek,6000,()=>{commitDrag();play();});
roll.onclick=e=>jump(locate((e.clientX-roll.getBoundingClientRect().left)/roll.clientWidth));
for(const b of views)b.onclick=()=>{
  const next=b.dataset.view as Lens;
  show(a?.id==="sweep"&&next==="whistle"?"sweep":next);
};
btn("call").onclick=()=>{show("whistle");jump(0);hint("Listen for the intake between the two calls.");};
btn("turn").onclick=()=>{
  show("holes");jump((score.bars[1]!.start+42)/375);
  hint("Follow L3 and R1 through the cut and strike. Use −1 and +1 to inspect the finger motion.");
};
btn("height").onclick=()=>{
  show("spectrum");barJump(19);
  hint("Listen for G–B–A in the middle of the run. Follow the short rise back to B in the spectrum.");
};
btn("rest").onclick=()=>{
  if(!a?.room||loading||bad)return;
  const rest=score.nextRest(position());
  if(!rest)return;
  show("whistle");jump(rest.at/375);
  const entry=rest.entry==="A5"?"Listen for three As on one breath.":
    rest.entry==="A6"?"Listen for the quick intake and the separate high A.":
    rest.entry==="G6"?"Hear the catch between the two high Gs.":
    rest.entry==="C7"?"Watch the index lift over a closed middle finger for the forked C. Listen for B just below it.":
    rest.entry==="G5"?"Hear the quick intake before returning to G.":"Watch the pressure rise just before the high B.";
  hint("Bar "+rest.bar+" · "+rest.ms+" ms rest. "+entry);
};
btn("guide").onclick=()=>{guide=!guide;toggle("guide",guide);schedule();};
btn("plus").onclick=()=>scene?.adjust(1.22);
btn("minus").onclick=()=>scene?.adjust(1/1.22);
btn("reset").onclick=()=>inspection.fly(0);
btn("expand").onclick=()=>{
  wide=!wide;document.body.classList.toggle("wide",wide);toggle("expand",wide);
  write("expand",wide?"Restore":"Expand");schedule();
};
window.addEventListener("keydown",e=>{
  if(lab.active()||breath.active()||live.active())return;
  if(e.metaKey||e.altKey||e.ctrlKey||bad||(e.repeat&&e.code==="Space"))return;
  if(e.code==="Space"&&!(e.target as HTMLElement)?.matches("button,select,input,summary,a")){
    e.preventDefault();play();
  }
  if(e.key==="."||e.key===",")step(e.key==="."?1:-1);
});
function pausePlayback(){
  lab.close();breath.close();live.close();
  intent++;resumeDrag=false;stop();
  if(loading)btn("play").disabled=true;
  schedule();
}
window.addEventListener("pagehide",pausePlayback);
const host=window.frameElement as HTMLElement|null;
if(host){
  host.title="Maid on the Green · E♭ and D tin whistles with live air and force traces";
  host.addEventListener("studio-pause",pausePlayback);
  const main=document.querySelector("main")!;
  new ResizeObserver(()=>{
    host.style.height=Math.ceil(main.getBoundingClientRect().height+2)+"px";
  }).observe(main);
}
new ResizeObserver(schedule).observe(el("stage"));
window.addEventListener("resize",schedule);
const query=new URLSearchParams(location.search);
if(query.has("live")){
  // The direct instrument loads only the solver and the mesh. No performance
  // page, audio file or score checkpoint is needed to make the first sound.
  const aurum=query.has("gold");
  void live.open(book("clare",aurum),prepareScene(aurum));
}else void choose("concert",query.has("gold")).then(async ()=>{
  if(query.has("breath"))await drawing;
  if(!bad&&a&&scene&&query.has("breath")){
    const value=query.get("breath");
    breath.open(a,scene,value==="26"?26:value==="58"?58:0);
  }else if(!bad&&a&&query.has("player")){
    anatomy.select(query.get("player")!);
    show("player");
  }
});
