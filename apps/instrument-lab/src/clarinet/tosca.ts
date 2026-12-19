import "./tosca.css";
import { Engine, WIDTH, STRIDE, RATE, type Geometry } from "./engine";
import { stage } from "./toscaStage";
import { fingers, laboratory, type Lab, type Data, vent } from "./toscaPhysics";
import { airway, contactHistory, gauges, history, pitch, plot, resonances, soundscape, span, workPlot, workStart, type Frame } from "./toscaPlots";

declare const __TOSCA__: {
  score:{frame:number;end:number;written:string;concert:string;attack:string}[];
  frames:number;rate:number;width:number;interval:number;burst:number;starts:number[];takes:Data[];engineHash:string;
};
const {score,frames,rate,width,interval,burst,starts,takes,engineHash}=__TOSCA__;
const duration=frames/rate, rows=Math.ceil(frames/interval);
const get=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const seek=get<HTMLInputElement>("seek"), play=get<HTMLButtonElement>("play"), listener=get<HTMLSelectElement>("mic");
const slow=get<HTMLButtonElement>("slow"), moment=get<HTMLSelectElement>("moment"),phase=get<HTMLInputElement>("phase");
const hold=get<HTMLButtonElement>("hold"), experiment=get<HTMLButtonElement>("vent");
const tell=(text:string)=>get("status").textContent=text;
const frame=window.frameElement as HTMLIFrameElement|null;
const press=(b:HTMLElement,value:boolean)=>b.setAttribute("aria-pressed",String(value));
const time=(seconds:number)=>Math.floor(seconds/60)+":"+String(Math.floor(seconds%60)).padStart(2,"0");
const views=["body","keys","tip","section","flow","wave","response","spectrum","player","work"];
const moments=["Opening","The break","High A","Reattack","Soft entry","Last note"];
const mark=(n:string)=>n.replace("#","♯").replace("b","♭");
moment.disabled=true;
if(frame && new URLSearchParams(location.search).has("embed")){
  document.body.classList.add("embed");
  const main=document.querySelector("main")!;
  new ResizeObserver(()=>{frame.style.height=Math.ceil(main.getBoundingClientRect().height)+"px";}).observe(main);
}

async function load(id:string){
  const inline=document.getElementById(id);
  let bytes:ArrayBuffer;
  if(inline){
    const raw=atob(inline.textContent!);
    const a=new Uint8Array(raw.length);
    for(let k=0;k<a.length;k++)a[k]=raw.charCodeAt(k);
    bytes=a.buffer;
  }else{
    const response=await fetch("./"+id+".f32");
    if(!response.ok)throw Error("Missing pressure data");
    bytes=await response.arrayBuffer();
  }
  const sum=await crypto.subtle.digest("SHA-256",bytes);
  const hex=Array.from(new Uint8Array(sum),x=>x.toString(16).padStart(2,"0")).join("");
  if(hex!==id)throw Error("Pressure data changed");
  return bytes;
}
async function read(t:Data,key:string,n:number){
  const data=await load(t.files[key]!);
  if(data.byteLength!==4*n)throw Error("Incomplete "+key);
  return new Float32Array(data);
}
async function probes(t:Data){
  const [field,sweep,action]=await Promise.all([read(t,"field",(rows+starts.length*burst)*width),
    read(t,"sweep",frames/STRIDE*3),read(t,"action",frames/STRIDE*5)]);
  let log:ReturnType<typeof contactHistory>|undefined;
  const contacts=()=>log??=contactHistory(action,sweep);
  return {fields:Array.from({length:field.length/width},(_,k)=>field.subarray(k*width,(k+1)*width)),sweep,action,contacts};
}
async function listen(t:Data,key:string){
  const names=key==="salon"?["left","right"]:key==="holes"?["broad","bell"]:[key];
  const signals=await Promise.all(names.map(k=>read(t,k,frames)));
  if(key==="holes"){
    const bell=signals.pop()!;
    for(let j=0;j<frames;j++)signals[0]![j]=signals[0]![j]!-bell[j]!;
  }
  const audio=new AudioBuffer({length:frames,numberOfChannels:signals.length,sampleRate:rate});
  for(const [i,p] of signals.entries()){
    const pcm=audio.getChannelData(i);
    for(let j=0;j<frames;j++)pcm[j]=p[j]!/20;
  }
  return {audio,signal:signals[0]!};
}
function cached<T>(fn:()=>Promise<T>){
  let p:Promise<T>|undefined;
  return ()=>p??=fn().catch(e=>{p=undefined;throw e;});
}
const library=takes.map(t=>({fields:cached(()=>probes(t)),room:cached(()=>listen(t,"salon"))}));
let readings:Awaited<ReturnType<typeof probes>>, heard:Awaited<ReturnType<typeof listen>>;
let scene:Awaited<ReturnType<typeof stage>>|undefined, lab:Lab, profile:Geometry;
let ctx:AudioContext|undefined,voice:AudioBufferSourceNode|undefined;
let paused=0,origin=0,slowStart=0,frozen=false,held=false,pending=0,again=false;
let air=0,mic="salon",view="body", detail="full", selectedHole=23,station=50,labels=true,part="sum";
let point={x:.38,y:.5},dirty=true;
const phrases=[0,10.58,17.95,30.9,38.2,45.9,54.5,63,72.15,duration];
const phraseNames=["Dolcissimo","Sostenendo","Ascent","Return","Crescendo","Stentate","Piano","Con slancio","Rallentando"];
const phraseAt=(s:number)=>Math.min(phrases.length-2,phrases.filter(v=>v<=s).length-1);
let loopStart=0,loopEnd=duration;
let speed=1;
let average=1;
let watchFrom=-1,watchClock=0;
function watch(on:boolean){
  watchFrom=on?currentProbe():-1;
  watchClock=performance.now();
  const b=get("watch");
  if(b){b.textContent=on?"Freeze":"Follow 1/200×";press(b,on);}
}
function now(){
  if(!voice)return paused;
  const t=(ctx!.currentTime-origin)*speed;
  return again && t>=loopEnd?loopStart+(t-loopStart)%(loopEnd-loopStart):Math.min(duration,t);
}
function pause(){
  watch(false);
  paused=now();
  if(voice){voice.onended=null;voice.stop();voice.disconnect();voice=undefined;}
  play.setAttribute("aria-label","Play");
  play.querySelector("path")!.setAttribute("d","M6 3L21 12L6 21Z");
  dirty=true;
}
function start(stopAt?:number){
  if(!ctx||!heard)return;
  watch(false);
  frame?.dispatchEvent(new Event("studio-play"));
  if(paused>=duration)paused=0;
  voice=ctx.createBufferSource();
  voice.buffer=heard.audio;
  if(again && !stopAt){
    const i=phraseAt(paused);
    loopStart=phrases[i]!;loopEnd=phrases[i+1]!;
    voice.loop=true;voice.loopStart=loopStart;voice.loopEnd=loopEnd;
  }
  voice.playbackRate.value=speed;
  voice.connect(ctx.destination);origin=ctx.currentTime-paused/speed;
  voice.onended=()=>{pause();paused=stopAt?3.72:duration;};
  if(stopAt)voice.start(0,paused,stopAt-paused);
  else voice.start(0,paused);
  play.setAttribute("aria-label","Pause");
  play.querySelector("path")!.setAttribute("d","M5 4H10V20H5ZM14 4H19V20H14Z");
}
function microscope(on:boolean){
  if(on && !readings)return;
  if(on)manual();
  if(on){
    pause();
    paused=starts[moment.selectedIndex]!/rate;
    phase.valueAsNumber=0;slowStart=performance.now();
  }
  frozen=on;held=false;hold.textContent="Freeze";
  press(slow,on);hold.hidden=phase.hidden=!on;
  slow.textContent=on?"Return to score":"Slow motion";
  if(!on)get("info").textContent="Follow 30 milliseconds of the performance at 1/200 speed, in silence.";
  dirty=true;
}
function jump(t:number){
  const playing=!!voice;
  pause();microscope(false);paused=Math.min(duration,Math.max(0,t));
  if(playing && paused<duration)start();
}
function unlock(){
  ctx??=new AudioContext({sampleRate:rate});
  void ctx.resume().catch(()=>{pause();tell("Audio was blocked. Press play to retry.");});
}
play.onclick=()=>{
  if(voice){pause();return;}
  microscope(false);unlock();start();
};
seek.oninput=()=>jump(seek.valueAsNumber);
get("home").onclick=()=>jump(0);
function step(n:number){
  const i=score.filter(s=>s.frame<=Math.round(now()*rate)).length-1;
  jump((score[i+n]?.frame??(n>0?frames:0))/rate);
}
get("prev").onclick=()=>step(-1);get("next").onclick=()=>step(1);
get("speed").onchange=()=>{
  const playing=!!voice;pause();speed=Number(get<HTMLSelectElement>("speed").value);if(playing)start();
};
get("loop").onclick=()=>{
  manual();
  const playing=!!voice;pause();again=!again;press(get("loop"),again);if(playing)start();
};
frame?.addEventListener("studio-pause",pause);
if(frame)new IntersectionObserver(([entry])=>{if(!entry?.isIntersecting)pause();}).observe(get("play").closest("main")!);
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
window.addEventListener("pagehide",pause);
starts.forEach((f,i)=>moment.add(new Option(moments[i]+" · "+(f/rate).toFixed(2)+" s")));
moment.onchange=()=>microscope(true);
slow.onclick=()=>microscope(!frozen);
phase.oninput=()=>{held=true;hold.textContent="Resume";dirty=true;};
hold.onclick=()=>{
  held=!held;hold.textContent=held?"Resume":"Freeze";
  slowStart=performance.now()-phase.valueAsNumber/.03;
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

async function choose(index:number,position:string,audition=false){
  const ticket=++pending, entry=library[index]!;
  tell("Loading the new listener and probes…");
  try{
    const [next,sound]=await Promise.all([entry.fields(),position==="salon"?entry.room():listen(takes[index]!,position)]);
    if(ticket!==pending)return;
    const playing=!!voice;pause();
    readings=next;heard=sound;air=index;mic=position;listener.value=mic;
    press(experiment,air===2);
    if(air===2)manual();
    guide.disabled=air===2;
    experiment.querySelector("b")!.textContent=air===2?"Open the register vent again":"What if the vent stayed shut?";
    document.querySelectorAll<HTMLElement>("[data-air]").forEach(b=>press(b,air===Number(b.dataset.air)));
    tell(air===2?"Vent sealed · warm air · the score stays unchanged":mic==="moving"?"MIPCAT trajectory · direct sound":mic==="salon"?"Stereo · 18 cm pair":"Direct sound · mono");
    play.disabled=slow.disabled=moment.disabled=experiment.disabled=false;
    if(audition && view==="response"){
      microscope(false);paused=2.1;point.x=-1;start(4.21);
    }else if(playing)start();
    dirty=true;paint();
  }catch(e){if(ticket===pending){listener.value=mic;tell("Cannot verify this performance. "+String(e));}}
}
listener.onchange=()=>void choose(air,listener.value);
experiment.onclick=()=>void choose(air===2?0:2,mic);
document.querySelectorAll<HTMLButtonElement>("[data-air]").forEach(b=>b.onclick=()=>void choose(Number(b.dataset.air),mic));

const chapters=[
  ["The first breath","Listen for the sound to grow out of the air. The player sets pressure, lips and fingers. The reed still has to start oscillating.",2.12,"Choose a close-up, then drag to turn the instrument. The bell points downstream, to the right."],
  ["Crossing the break","At the first leap, many fingers close while a tiny vent opens near the mouthpiece. Follow the register pad, then compare the other keys.",3.18,"Pick any hole to centre the camera. Gold marks your selection. Mint bars show how far each hole has opened. Mechanism shapes are estimates."],
  ["A valve that sings","Increasing the pressure drop can close the reed and reduce the flow. The loop shows how the moving reed takes different paths as it opens and shuts.",22.08,"Try slow motion. Orange strokes mark lay reactions in proportion to the square root of force. The surface shows six times the motion. The plots use the true gap."],
  ["Inside a standing wave","The air compresses most at a pressure antinode. Move the tap from the mouthpiece toward the first open hole and compare several cycles in slow motion.",2.67,"The white trace and colours show signed pressure. Amber is compression and cyan is rarefaction. The branches alternate sides to separate nearby holes."],
  ["More than the bell","Air can leave one open hole while entering another. Choose a hole and compare the direction with the bell. Then switch between the two isolated microphones.",18.55,"Disk area measures absolute volume flow. Amber goes out and cyan comes in. The flux bars use a square root scale. The last bar represents the bell."],
  ["Waves meet in the air","A microphone receives each outlet after a different flight time. Isolate the holes, then the bell. Where the signs differ, adding the waves can make the sound weaker.",22.08,"Move the crosshair to read pressure. This plane excludes walls and limits frequency to 1.4 kHz. The map omits each source within 4 cm of its centre. The two rings locate the fixed microphones."],
  ["Why a twelfth?","A tube closed at one end favours odd multiples of its lowest pitch. At the leap, the vent drains the lowest mode near a pressure node of the third. Hear the same notes twice.",3.72,"The peaks show how strongly each bore resists a pulse of flow. The thicker line follows the pad. The crosshair tracks the sounding note until you move it."],
  ["The second voice","Look for a low line and its multiples. Compare the high entrance with the same passage on a sealed instrument. Which lines move together?",42.52,"One second of the left or mono microphone. Time moves to the right. Frequency rises on a logarithmic axis. Warmer colours mark larger pressure amplitudes. The white line follows playback."],
  ["The player’s airway","The air on the player’s side of the reed vibrates too. Point inside the airway to read local pressure. In slow motion, watch one crest travel across the rows.",2.67,"The Aw model has 44 sections. Their widths show equivalent diameters. Colour and the white curve show fluctuations about the breath, ±500 Pa. The gold rule marks the reed. In real time the traces below show mouth and bore pressure from −3 to +4 kPa."],
  ["Where the breath goes","The bore gives energy back to the player during part of a cycle. Find a dip below zero, then try the longer average. Which way does energy flow over many cycles?",46.49,"Power is pressure times volume flow. Tap a trace to freeze it. The cursor marks the same instant in all four plots. Each step spans eight audio samples. Work adds up from the opening breath."],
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
  [45.75,"tip","full","Three more touches","The player brushes the reed on one breath. The loop plots jet flow against pressure drop during each cycle."],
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
  detail=camera;selectedHole=23;labels=true;part="sum";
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
    if(again){again=false;press(get("loop"),false);pause();}
    if(paused>=duration)paused=0;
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
  const {touches}=readings.contacts();
  if(!touches.length)return;
  const k=currentProbe();
  const i=direction>0?touches.find(t=>t>k)??touches[0]!:touches.filter(t=>t<k).at(-1)??touches.at(-1)!;
  inspectProbe(i);
}
function updateTools(){
  const tools=get("tools");tools.replaceChildren();
  if(guided){configure();
    button("tools","Explore this view",manual);
    const stop=button("tools","Pause guide",()=>{if(voice)pause();else{unlock();start();}});
    stop.id="pauseGuide";return;}
  const option=(name:string,selected:boolean,fn:()=>void)=>{
    const b=button("tools",name,()=>{fn();updateTools();dirty=true;});
    press(b,selected);
  };
  const slider=(name:string,max:number,at:number,update:(n:number)=>void)=>{
    const l=document.createElement("label"),s=document.createElement("input");
    l.textContent=name;s.type="range";s.min="0";s.max=String(max);s.valueAsNumber=at;
    s.oninput=()=>{update(s.valueAsNumber);dirty=true;configure();};
    l.append(s);tools.append(l);
  };
  if(view==="body")for(const [id,title] of [["full","Full instrument"],["head","Mouthpiece"],["bell","Bell"]] as const)
    option(title,detail===id,()=>detail=id);
  if(["keys","flow","section"].includes(view)){
    const list=document.createElement("select");list.setAttribute("aria-label","Inspect a tone hole");
    for(let j=23;j>=0;j--){
      const hole=profile.holes[j]!;
      list.add(new Option((j===23?"Register vent":"Hole "+(j+1))+" · Ø "+(2000*hole.radius).toFixed(1)+" mm",String(j)));
    }
    list.value=String(selectedHole);
    list.onchange=()=>{selectedHole=Number(list.value);dirty=true;configure();};
    tools.append(list);
  }
  if(view==="section")slider("Pressure tap",152,station,n=>station=n);
  if(view==="wave")for(const [id,title] of [["sum","Together"],["holes","Holes"],["bell","Bell"]] as const)
    option(title,part===id,()=>part=id);
  if(view==="flow"||view==="spectrum")for(const [id,title] of [["broad","Side mic"],["holes","Holes alone"],["bell","Bell alone"]] as const)
    button("tools",title,()=>void choose(air,id));
  if(view==="response"){
    button("tools","▶ Play the leap",()=>{unlock();void choose(0,mic,true);});
    button("tools","▶ Play it sealed",()=>{unlock();void choose(2,mic,true);});
    button("tools","Follow pitch",()=>{point.x=-1;dirty=true;});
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
  if(view==="player"||view==="tip")button("tools",view==="tip"?"Inside the player":"Back to the reed",()=>select(view==="tip"?"player":"tip"));
  if(view==="tip"||view==="section"||view==="wave"||view==="player")button("tools","Slow motion",()=>{
    if(frozen){microscope(false);return;}
    const t=now();
    moment.selectedIndex=starts.reduce((j,f,i)=>Math.abs(t-f/rate)<Math.abs(t-starts[j]!/rate)?i:j,0);
    microscope(true);
  });
  if(views.indexOf(view)<5)option("Annotations",labels,()=>labels=!labels);
  configure();
}
function configure(){scene?.select(view,selectedHole,station,detail,labels);}
function select(id:string){
  if(!profile)return;
  watch(false);
  view=id;dirty=true;point={x:view==="response"?-1:.5,y:.42};
  const i=views.indexOf(view),[title,text,,hint]=chapters[i]!;
  document.querySelectorAll<HTMLElement>("[data-view]").forEach(b=>press(b,b.dataset.view===view));
  for(const k of ["viewport","map"])get(k).hidden=i>=5;
  for(const k of [".note",".zoom"])document.querySelector<HTMLElement>(k)!.hidden=i>=5;
  get("lab").hidden=i<5;
  get("part").textContent="Study "+(i+1)+" / "+views.length;
  get("question").textContent=title;get("answer").textContent=text;get("hint").textContent=hint;
  chapterUI.forEach((b,j)=>b.setAttribute("aria-current",String(j===i)));
  updateTools();
}
document.querySelectorAll<HTMLElement>("[data-view]").forEach(b=>b.onclick=()=>{manual();select(b.dataset.view!);});
const chapterUI=chapters.map(([title,text,t],i)=>{
  const b=button("chapters","",()=>{
    if(!readings)return;
    manual();select(views[i]!);jump(t);
    if(i===2 || i===3 || i===5 || i===8){moment.selectedIndex=i===3||i===8?0:2;microscope(true);}
    document.querySelector(".workbench")!.scrollIntoView({block:"start"});
  });
  const label=document.createElement("small");label.textContent=time(t)+"  ·  "+["Opening","Register key","Reed","Pressure","Flow","Wavefront","Resonance","Spectrum","Airway","Power"][i];
  const name=document.createElement("b");name.textContent=title;
  b.append(label,name,document.createTextNode(text.split(/(?<=\D)\. /)[0]!.replace(/\.$/,"")+"."));
  return b;
});
get("lab").onpointerdown=get("lab").onpointermove=e=>{
  const r=get("lab").getBoundingClientRect();point={x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height};dirty=true;
  if(view==="work" && e.type==="pointerdown" && readings){
    const idx=Math.round((e.clientX-r.left-18)*(span-1)/(r.width-36));
    inspectProbe(workStart(currentProbe(),frames/STRIDE)+Math.max(0,Math.min(span-1,idx)));
  }
};
let envelope=new Float32Array(0), previousSignal:Float32Array|undefined;
function timeline(f:number){
  const {w,h,g}=plot("roll");
  const n=Math.ceil(w);
  if(previousSignal!==heard.signal||envelope.length!==n){
    previousSignal=heard.signal;envelope=new Float32Array(n);
    for(let i=0;i<n;i++){
      let peak=0;
      for(let j=Math.floor(i*frames/n);j<Math.floor((i+1)*frames/n);j++)peak=Math.max(peak,Math.abs(heard.signal[j]!));
      envelope[i]=peak;
    }
  }
  const x=w*f/frames;
  for(let i=0;i<n;i++){
    const a=Math.min(1,envelope[i]!/3)*h*.22;
    g.fillStyle=i<x?"#ffc97c":"#9b8279";
    g.fillRect(i,.23*h-a,.9,Math.max(.6,2*a));
  }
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
    b.setAttribute("aria-current",String(i===j));
  });
}

let prior=-1,priorPlane=-1,scan="",curves:Float64Array[]|undefined;
function paint(){
  if(!readings)return;
  if(watchFrom>=0){
    const i=watchFrom+Math.floor((performance.now()-watchClock)*rate/(STRIDE*200000));
    paused=Math.min(i*STRIDE,frames-STRIDE)/rate;
    if(i*STRIDE>=frames-STRIDE)watch(false);
  }
  const m=moment.selectedIndex;
  const at=Math.min(frames-1,Math.max(0,Math.round(now()*rate)));
  if(guided)direct(at/rate);
  const offset=held?phase.valueAsNumber:Math.floor((performance.now()-slowStart)*.03)%burst;
  const display=view==="wave"?Math.floor(at/4000)*4000:at;
  const i=frozen?rows+m*burst+offset:Math.floor(display/interval);
  const f=frozen?starts[m]!+offset*STRIDE:view==="work"?at-at%STRIDE:i*interval;
  const row=readings.fields[i]!;
  const diagnostic=views.indexOf(view)>=5;
  if(!diagnostic)void scene?.draw(row).catch(e=>{scene=undefined;tell("3D unavailable. "+String(e));});
  if(!dirty && prior===f)return;
  const changed=dirty;
  prior=f;dirty=false;
  const t=(frozen?f:at)/rate;
  seek.valueAsNumber=t;get("time").textContent=time(t);
  if(guided)get("pauseGuide").textContent=voice?"Pause guide":"Resume guide";
  timeline(frozen?f:at);
  if(frozen){
    phase.valueAsNumber=offset;
    get("info").textContent="Silent · 1/200 × · "+(f/rate).toFixed(5)+" s · "+(offset+1)+" / "+burst;
  }
  const b:Frame={...readings,f,row,signal:heard.signal,profile,take:takes[air]!,view,hole:selectedHole,
    station,moment:frozen?m:-1,sample:offset,start:rows+m*burst,interval};
  const freq=pitch(b);
  get("actual").textContent=freq?Math.round(freq)+" Hz · bore":"";
  gauges(b);
  if(view==="work")workPlot(b,readings.contacts().work,average);
  if(view==="spectrum")history(b,point);
  if(view==="player")airway(b,point);
  if(view==="wave"){
    const bucket=frozen?f:Math.floor(f/4000)*4000;
    if(priorPlane!==bucket||changed){
      if(soundscape(b,lab,part,point))priorPlane=bucket;
      else {priorPlane=-1;dirty=true;}
    }
  }
  if(view==="response"){
    const mask=fingers(row), key=b.take.flags+"/"+String(mask);
    if(key!==scan){
      scan=key;curves=undefined;
      if(mask!==undefined)void Promise.all([mask&~vent,mask|vent].map(word=>lab.responseFor(b.take.flags,word)))
        .then(s=>{if(scan===key){curves=s;dirty=true;}})
        .catch(e=>tell("Bore scan unavailable. "+String(e)));
    }
    resonances(b,curves,point);
  }
}
function tick(){paint();requestAnimationFrame(tick);}
async function open(){
  if(rate!==RATE||width!==WIDTH)throw Error("Unexpected probe layout");
  const first=Promise.all([library[0]!.fields(),library[0]!.room()]);
  void first.catch(()=>{});
  const player=await Engine.load();
  profile=player.configure({flags:takes[0]!.flags,opening:.0004,pressure:0,follow:false});
  const digest=await crypto.subtle.digest("SHA-256",profile.layout.slice().buffer);
  const shape=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,"0")).join("");
  if(!takes.every(t=>t.files.layout===shape))throw Error("Geometry does not match the performance");
  lab=await laboratory(engineHash,load,frames);
  select("body");
  const opening=stage(profile).then(async result=>{
    scene=result;configure();
    const preview=await library[0]!.fields();
    if(view==="body" && !readings)await result.draw(preview.fields[0]!);
  }).catch(e=>{
    get("renderer").textContent="3D unavailable · audio and probes only";console.error(e);
  });
  const resize=new ResizeObserver(()=>{dirty=true;});
  resize.observe(get("roll"));resize.observe(get("lab"));resize.observe(get("sensor0"));
  tick();
  await first;
  // Give the stage a head start through shader compilation. Sound and
  // the other studies should still open on a stalled graphics driver.
  await Promise.race([opening,new Promise(resolve=>setTimeout(resolve,2800))]);
  await choose(0,"salon");
  // Load the other solves on demand, keeping the current one audible
  // and its probes in place until the replacement has passed its hashes.
}
void open().catch(e=>tell("Unable to open the performance. "+String(e)));
