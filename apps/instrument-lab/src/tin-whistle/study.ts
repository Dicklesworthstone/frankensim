import "./study.css";
import {stage,type Inset} from "./recitalStage.ts";
import {labels} from "./annotations.ts";
import {openTake,loadHead,book,type Body,type Recording} from "./studyArchive.ts";
import {instruction,cameraFor,type Lens} from "./lessons.ts";
import {scoreView} from "./scoreView.ts";
import {fullScalePa} from "./take.ts";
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
let lens:Lens="whistle",frame=0,k=0,guide=true,loop=false,slow=false,wide=false;
let time=0,zero=0,from=0,stamp=0,saved=0,cue=true;
let ctx:AudioContext|undefined,source:AudioBufferSourceNode|undefined,buffer:AudioBuffer|undefined;
let loading=false,bad=false,waiting="",requestId=0,barIndex=0;
let fetching=false,needed:number[]=[];
let intent=0;
async function fieldQueue(){
  if(fetching)return;
  fetching=true;
  try{
    while(needed.length&&a&&!bad){
      const current:Recording=a;
      const index=needed.shift()!;
      try{await current.page(index);}
      catch(reason){if(current===a&&!loading)throw reason;}
      if(current===a)schedule();
    }
  }catch(reason){error(reason);}
  finally{fetching=false;}
}
let loopEnd=0,loopStart=0;
const side=()=>a?.room?Number(receiver.value):-1;
const position=()=>{
  if(source&&ctx){
    const t=from+Math.max(0,ctx.currentTime-zero);
    return loop&&t>=loopEnd?loopStart+(t-loopEnd)%(loopEnd-loopStart):t;
  }
  if(slow)return from+Math.max(0,performance.now()-stamp)/200000;
  return time;
};
function stop(){
  time=Math.min(position(),a?.duration??0);
  if(source){source.onended=null;source.stop();source.disconnect();source=undefined;}
  slow=false;
  btn("play").classList.remove("active");
  write("play","Play");btn("play").setAttribute("aria-label","Play");toggle("crawl",false);
}
function error(reason:unknown){
  bad=true;stop();
  write("status","Playback stopped. "+(reason instanceof Error?reason.message:String(reason)));
  document.body.dataset.ready="error";btn("play").disabled=true;
  el("stage").setAttribute("aria-busy","false");write("loadingText","Load failed");
  write("context","Check the message below the studio.");
}
function schedule(){
  if(requestId)return;
  requestId=requestAnimationFrame(()=>{requestId=0;render();});
}
const inset:Inset=(...args)=>{
  if(a&&teacher)labels(a,frame,teacher.probe(),guide,lens==="work")(...args);
};
function render(){
  if(!a||loading||bad)return;
  time=clamp(position(),0,a.duration);
  if(slow&&time>=a.duration)stop();
  const t=cue?.075:time;
  const exact=clamp(Math.round(t*6000),0,a.n*16-1);
  const second=Math.floor(exact/6000);
  // The overview needs the fingers at the command clock, plus the complete
  // edge trace and microphones. Reserve the 166-channel stream for the
  // microscope, paused frames and views that actually use those channels.
  const overview=!!source&&(lens==="whistle"||lens==="spectrum"||lens==="sweep");
  const left=exact%6000<110,right=exact%6000>=5928||!!source||slow;
  const key=[a.id,second,overview,left,right].join(":");
  if(waiting!==key){
    waiting=key;
    needed=overview?[]:[second,...left?[second-1]:[],...right?[second+1]:[]];
    void fieldQueue();
  }
  const available=a.hasPage(second);
  // When a seek outruns a page, the packet's first complete row remains
  // valid. Freeze microscopic stepping until the requested row is present.
  if(!available&&slow){from=time=exact/6000;stamp=performance.now()+16;}
  frame=available&&!overview?exact:Math.floor(exact/16)*16;
  k=Math.floor(frame/16);
  const row=a.sample(frame)!;
  let current=a.notes.length-1;
  while(current>0&&a.notes[current]!.start>k)current--;
  const note=a.notes[current]!;
  barIndex=note.bar;
  bar.value=String(note.bar);
  write("symbol",a.id==="sweep"?"G":k>=note.end?"—":note.name);
  write("gesture",a.id==="sweep"?"fixed":k>=note.end?"rest":note.gesture);
  write("precise",cue?"Preview · 75 ms":!available&&!overview?"Loading field…":(frame/6).toFixed(3)+" ms");
  write("clock",clock(time>=a.duration?Math.round(a.duration):time)+" / "+clock(Math.round(a.duration)));
  seek.value=String(Math.round(time*6000));
  locate=score.draw(t,note,side()===0);
  teacher.draw(frame,k,side());
  scene?.show(cameraFor(lens),row);
  document.body.dataset.frame=String(frame);
  if(source||slow)schedule();
}
function start(){
  if(!a||bad||loading)return;
  if(time>=a.duration)time=0;
  ctx??=new AudioContext({sampleRate:48000});
  if(ctx.sampleRate!==48000)return error("This audio device did not accept 48 kHz.");
  void ctx.resume().catch(error);
  cue=false;
  if(!buffer){
    const channels=side()===0?2:1;
    buffer=ctx.createBuffer(channels,a.count,48000);
    for(let h=0;h<channels;h++){
      const channel=buffer.getChannelData(h);
      const receiver=channels===1?-1:h;
      for(let j=0;j<a.count;j++)channel[j]=a.pressure(j,receiver)/fullScalePa;
    }
  }
  const b=ctx.createBufferSource();
  b.buffer=buffer;
  b.connect(ctx.destination);
  b.onended=()=>{
    if(source!==b)return;
    source=undefined;time=a?.duration??0;b.disconnect();stop();schedule();
  };
  if(loop){
    if(time>=loopEnd||time<loopStart)time=loopStart;
    b.loop=true;b.loopStart=loopStart;b.loopEnd=loopEnd;
  }
  window.frameElement?.dispatchEvent(new Event("studio-play"));
  btn("play").setAttribute("aria-label","Pause");
  from=time;zero=ctx.currentTime;
  b.start(zero,time);source=b;
  btn("play").classList.add("active");write("play","Pause");schedule();
}
function play(){
  if(!a||loading||bad)return;
  if(source){stop();schedule();return;}
  stop();start();
}
function unloop(){loop=false;toggle("loop",false);}
function jump(t:number,keep=false){
  if(!a||loading||bad)return;
  const resume=!!source;
  stop();cue=false;
  if(!keep)unloop();
  time=clamp(t,0,a.duration);
  if(resume)start();
  schedule();
}
function show(next:Lens){
  lens=next;
  teacher.show(lens);
  for(const b of views){
    if(b.dataset.view==="whistle")b.textContent=a?.id==="sweep"?"Octaves":"Whistle";
    b.setAttribute("aria-pressed",String(b.dataset.view===(lens==="sweep"?"whistle":lens)));
  }
  if(a?.id==="sweep")hint("Choose Octaves, then Rising and Falling. At almost the same pressure, count the blue bulges.");
  else hint({
    whistle:"Two calls, then a jig in 6/8. Listen for the little catch in the first long G.",
    holes:"A filled disc means a hole is shut. Pick a finger on the graph to check its flow.",
    column:"Point along the profile. A pressure node stays quiet while the air on each side changes sign.",
    edge:"Pause and use 1/200 to see a bend travel from the windway to the edge.",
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
  const start=cue?frame:Math.round(position()*6000);
  stop();unloop();cue=false;
  time=clamp(start+direction,0,a.n*16-1)/6000;schedule();
}
function hint(s:string){write("hint",s);}
function describe(r:Recording){
  const mm=(j:number)=>r.g[j]!*1000;
  write("dimensions","Davies’s Clare D dimensions "+(r.id==="clare"?"at full size":"scaled to 94.39%")+
    ". The bore runs "+mm(8).toFixed(1)+" mm from window centre to foot. The gap to the labium is "+
    mm(19).toFixed(2)+" mm. The exit height is "+mm(17).toFixed(2)+" mm.");
  write("digest",r.digest);
  write("acoustics",r.room?"The stereo pair spans 17 cm on the player’s side, centred 50 cm from the window. Each ear receives a direct field and "+
    r.room.images.toLocaleString("en-US")+" image paths in a 7.2 × 10.8 × 4.5 m room. Switch to free air for a single microphone at the midpoint.":"The breath study uses the near microphone alone.");
}
async function choose(id:Body){
  if(loading)return;
  const resume=!!source;
  stop();unloop();
  const token=++intent;
  if(id==="sweep"){saved=time;time=0;cue=false;}
  else if(a?.id==="sweep"){time=saved;cue=false;}
  loading=true;bad=false;waiting="";buffer=undefined;needed=[];
  document.body.dataset.ready="loading";
  write("status","Checking the performance and its field recordings…");
  for(const b of document.querySelectorAll("button,select,input"))b.setAttribute("disabled","");
  try{
    const m=book(id);
    const second=Math.min(Math.floor(time),m.pages.length-1);
    const total=[m.head,m.mic,m.fields,m.energy,...m.pair,m.pages[second]!].reduce((n,f)=>n+f.length,0);
    const progress=el("progress") as HTMLProgressElement;
    el("stage").setAttribute("aria-busy","true");
    let done=0;
    function checked(bytes:number){
      if(!loading||bad||token!==intent)return;
      const percent=Math.round(100*(done+=bytes)/total);
      progress.value=percent;
      write("loadingText","Verified "+percent+"%");
    }
    checked(0);
    const head=loadHead(id).then(async data=>{
      checked(m.head.length);
      const geometry=Float32Array.from(m.geometry);
      if(!scene){
        try{scene=await stage(el("stage"),el("renderer"),geometry,data,inset);}
        catch{write("renderer","3D unavailable · traces active");}
      }else if(a?.geometry[8]!==m.geometry[8])scene.replace(geometry,data);
    });
    const [r]=await Promise.all([openTake(id,checked),head]);
    await r.page(second);
    el("stage").setAttribute("aria-busy","false");
    a=r;
    score=scoreView(a,el("wave") as HTMLCanvasElement,roll);
    bar.replaceChildren(...score.bars.map(n=>new Option(n.bar?"Bar "+n.bar:id==="sweep"?"Sweep":"Call",String(n.bar))));
    teacher=instruction(a,jump,schedule);
    seek.max=String(a.n*16-1);
    const sweep=id==="sweep";
    show(sweep?"sweep":lens==="sweep"?"whistle":lens);
    write("sweep",sweep?"Return to the jig":"One breath, two octaves ↗");
    for(const b of document.querySelectorAll("button,select,input"))b.removeAttribute("disabled");
    for(const b of [driver,receiver,bar,btn("before"),btn("after"),...views.filter(v=>v.dataset.view==="space")])b.disabled=sweep;
    for(const id of ["turn","height","call"])el(id).hidden=sweep;
    if(sweep){
      receiver.value="-1";driver.value="concert";
      hint("Try Rising and Falling. The pressure is almost identical. Count the bulges in blue, then press Play.");
    }else{
      driver.value=id;
      hint(id==="cool"?"The fingers and breath commands are unchanged. Can you hear the tuning shift?":
        id==="clare"?"The tube and windway are longer. Listen to the same run one semitone lower.":
        "Two calls, then a jig in 6/8. Listen for the little catch in the first long G.");
    }
    describe(r);
    write("status","");loading=false;
    document.body.dataset.ready="yes";
    document.body.dataset.body=id;
    render();
    if(resume&&!sweep&&token===intent)start();
  }catch(e){loading=false;error(e);}
}
let savedBody:Body="concert",savedSide="0";
btn("sweep").onclick=()=>{
  if(a?.id==="sweep"){receiver.value=savedSide;void choose(savedBody);}
  else if(a){savedBody=a.id;savedSide=receiver.value;void choose("sweep");}
};
driver.onchange=()=>void choose(driver.value as Body);
receiver.onchange=()=>{
  const active=!!source;
  stop();buffer=undefined;
  if(active)start();
  schedule();
};
btn("loop").onclick=()=>{
  if(!a)return;
  const active=!!source;stop();
  loop=!loop;toggle("loop",loop);
  loopStart=score.bars[barIndex]!.start/375;
  loopEnd=(score.bars[barIndex+1]?.start??a.n)/375;
  if(active)start();
};
bar.onchange=()=>barJump(Number(bar.value));
btn("before").onclick=()=>barJump(barIndex-1);
btn("after").onclick=()=>barJump(barIndex+1);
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
seek.oninput=()=>jump(+seek.value/6000);
roll.onclick=e=>jump(locate((e.clientX-roll.getBoundingClientRect().left)/roll.clientWidth));
for(const b of views)b.onclick=()=>{
  const next=b.dataset.view as Lens;
  show(a?.id==="sweep"&&next==="whistle"?"sweep":next);
};
btn("call").onclick=()=>{show("whistle");jump(0);hint("Listen to the silence between the call and the pickup.");};
btn("turn").onclick=()=>{
  show("holes");jump((score.bars[1]!.start+42)/375);
  hint("Follow L3 and R1 through the cut and strike. Use −1 and +1 to inspect the finger motion.");
};
btn("height").onclick=()=>{
  show("spectrum");barJump(19);
  hint("The high B opens almost the entire pipe. Watch the ridge descend, then flick upwards.");
};
btn("guide").onclick=()=>{guide=!guide;toggle("guide",guide);schedule();};
btn("plus").onclick=()=>scene?.adjust(1.22);
btn("minus").onclick=()=>scene?.adjust(1/1.22);
btn("reset").onclick=()=>scene?.adjust(0);
btn("expand").onclick=()=>{
  wide=!wide;document.body.classList.toggle("wide",wide);toggle("expand",wide);
  write("expand",wide?"Restore":"Expand");schedule();
};
window.addEventListener("keydown",e=>{
  if(e.metaKey||e.altKey||e.ctrlKey||loading||bad)return;
  if(e.code==="Space"&&!(e.target as HTMLElement)?.matches("button,select,input,summary,a")){
    e.preventDefault();play();
  }
  if(e.key==="."||e.key===",")step(e.key==="."?1:-1);
});
const pauseFromOutside=()=>{intent++;stop();schedule();};
window.addEventListener("pagehide",pauseFromOutside);
const host=window.frameElement as HTMLElement|null;
if(host){
  host.title="Maid on the Green · E♭ and D tin whistles with live air and force traces";
  host.addEventListener("studio-pause",pauseFromOutside);
  const main=document.querySelector("main")!;
  new ResizeObserver(()=>{
    host.style.height=Math.ceil(main.getBoundingClientRect().height+2)+"px";
  }).observe(main);
}
new ResizeObserver(schedule).observe(el("stage"));
window.addEventListener("resize",schedule);
void choose("concert");
