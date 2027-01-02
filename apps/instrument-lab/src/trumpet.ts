import "./trumpet.css";
import {openPerformance} from "./openPerformance";
import {readBore,type Bore} from "./trumpet/model";
import {Outdated,Pages,bytes,written,BODY,DRIVE,PHRASES,REST,TIP,type Source,type Take,type Vibration} from "./trumpet/take";
import type {Live} from "./trumpet/live";
import * as plot from "./trumpet/plots";
import type {Focus,Frame,stage} from "./trumpet/stage";
import {notes as recorded} from "../../../data/instruments/measured-tones/trumpet-bach37-iowa.json";

const el=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const btn=(id:string)=>el<HTMLButtonElement>(id),pick=(id:string)=>el<HTMLSelectElement>(id),box=(id:string)=>el<HTMLInputElement>(id),sheet=(id:string)=>el<HTMLCanvasElement>(id);
const press=(b:HTMLElement,on:boolean)=>b.setAttribute("aria-pressed",String(on));
const put=(id:string,s:string)=>{const e=el(id);if(e.textContent!==s)e.textContent=s;};
const RATE=48000;

type View="trumpet"|"player"|"chest"|"mouth"|"lips"|"hands"|"valves"|"wave"|"slots"|"colour"|"wall"|"air"|"power";
/** `instead`: what a view says in the gold trumpet or in the other air, where its own line would not be true. */
const VIEWS:Record<View,{title:string;hint:string;instead?:Partial<Record<string,string>>;solid?:Focus}>={
  trumpet:{title:"Trumpet",hint:"With the valves up, the air runs through 1.38 m of tube.",solid:"whole"},
  player:{title:"Player",hint:"Lips, breath, tongue and three fingers. Each finger moves with its valve.",solid:"player"},
  hands:{title:"Hands",hint:"The right hand plays the valves. The left hand holds the trumpet.",solid:"hands"},
  chest:{title:"Lungs",hint:"Muscles round the ribs and belly press the air out. The diaphragm sinks when the player breathes in.",solid:"chest"},
  mouth:{title:"Mouth",hint:"The tongue holds the breath back behind the teeth. A note starts when it lets go.",solid:"mouth"},
  lips:{title:"Lips",hint:"One opening for each vibration. Slow the piece down to follow it. The opening and the travel are solved, the shape of the lips is drawn."},
  valves:{title:"Valves",hint:"A pressed piston sends the air round an extra loop. Colour shows the pressure.",solid:"valves"},
  wave:{title:"Pressure along the tube",hint:"Crests run faster than troughs, so the front is still sharp at the bell.",
    instead:{linear:"In this air crests run no faster than troughs, so nothing sharpens the front on its way."}},
  slots:{title:"Resonances",hint:"The tube answers at these pitches. The lips choose which one sounds."},
  colour:{title:"Tone",hint:"The bell keeps the low harmonics in and lets the high ones out."},
  wall:{title:"Metal of the bell",hint:"The sound inside shakes the bell on its braces. It moves most when the note meets the pitch of the metal."},
  air:{title:"Air in front of the bell",hint:"Low harmonics spread in every direction. High ones leave as a beam. This is open air without the church, and the colour leaves out how the sound weakens with distance."},
  power:{title:"Where the breath goes",hint:"Almost all of the breath is spent at the lips and in the tube. Very little leaves as sound. When a note stops, the tube gives back what it had stored."},
};
/** Moments worth watching, each with the view and the speed that show it best. In the gold trumpet or the other air some of them show something else. */
interface Moment{at:number;end:number;view:View;speed:number;name:string;text:string;instead?:Partial<Record<string,string>>}
const MOMENTS:Moment[]=[
  {at:.86,end:1.3,view:"mouth",speed:20,name:"The tongue lets go",text:"The breath already presses behind the tongue. The tip drops, air rushes over it and the lips start to swing."},
  {at:4.655,end:5.06,view:"slots",speed:20,name:"Four notes, no valve",text:"F, B♭, D and F in a third of a second, and no valve moves. The lips climb from the third resonance of the open tube to the sixth."},
  {at:6.35,end:7.62,view:"wave",speed:1,name:"A front grows steep",text:"The crests of this loud B♭ run faster than its troughs. The front is steeper at the bell than at the mouthpiece, and a steep front sounds bright.",
    instead:{linear:"In this imaginary air crests and troughs run equally fast. The front is no steeper at the bell than at the mouthpiece, and the B♭ loses its edge."}},
  {at:7.75,end:8.94,view:"slots",speed:1,name:"The first trill",text:"One finger plays it. The first valve slides the whole ladder of resonances down a tone and back, and the lips stay on the fifth rung."},
  {at:9.7,end:9.72,view:"lips",speed:400,name:"One puff of air",text:"On this D the lips open and shut 587 times a second. Slowed 400 times, one puff takes two thirds of a second."},
  {at:20.75,end:21.65,view:"wall",speed:1,name:"The bell joins in",text:"This D sounds at 587 Hz, and the bell rings by itself at 590 Hz. No note of another pitch moves the rim as far.",
    instead:{gold:"The gold bell rings by itself at 398 Hz. This D sounds at 587 Hz and moves the rim about a ninth as far as it moves the brass one."}},
  {at:39.5,end:42.1,view:"chest",speed:1,name:"Air for the climb",text:"After almost 12 seconds of rest the player draws in 1.8 litres in half a second. The lungs hold 4 litres when the tune goes on."},
  {at:43.4,end:44.55,view:"air",speed:1,name:"A beam of high harmonics",text:"The low harmonics of this F spread to every side. The high ones leave straight ahead, so the note sounds darker from the side."},
  {at:75.1,end:79.3,view:"power",speed:1,name:"What leaves as sound",text:"The lungs push for almost four seconds to hold the last note. About a twentieth of that work leaves as sound, and the rest ends as warmth at the lips and in the tube.",
    instead:{linear:"In this imaginary air about 3 percent of the work of the last note leaves as sound. Real air sends out almost twice as much, because its steep fronts are full of the high harmonics that the bell lets out."}},
];
// Metres from the bell, and radians off the way it points: across the church and 8 degrees towards the floor.
const SEATS:Record<string,{name:string;r:number;angle:number}>={front:{name:"Close by",r:1.81,angle:.659},beside:{name:"To the side",r:1.53,angle:1.797},first:{name:"In front",r:4.23,angle:.259},third:{name:"In the nave",r:10.0,angle:1.395}};
const MODELS:Record<string,string>={
  silver:"Brass, solved in air that behaves as air does. The silver plating is drawn.",
  gold:"The same trumpet in solid 14-karat gold. Bell, pistons and fingers are solved again with the heavier metal.",
  linear:"The same lips, breath and fingers in imaginary air where every pressure travels at one speed. The brightness of the loud notes goes.",
};
const files=(import.meta.env as Record<string,unknown>).TRUMPET_FILES as Record<string,string>|undefined;
const load=async<T>(name:string)=>JSON.parse(new TextDecoder().decode(await bytes("./"+name,files?.[name]))) as T;

const audio=new Audio();audio.preload="auto";
let bore:Bore,slots:plot.Slots,lobes:plot.Lobes,scene:Awaited<ReturnType<typeof stage>>|undefined;
let model="silver",view:View="trumpet",cursor=0,shown=-1,phrase=0;
let divisor=1,slowFrom=0,slowAt=0,loop=false,ready=false,wanted=false,edition=0,stamp=0,lastPages=-1,leadTo=-1;
/** The sound did not load. Play then asks for it again. */
let lost=false;
/** It has been asked for and is on its way. */
const awaited=()=>wanted&&!lost;
const kept=new Map<string,Pages>();
const pages=()=>kept.get(model);
/** Someone plays: the views read the engine that runs, not a stored take. */
let playsLive=false,live:Live|undefined,session=0,heldAt=0,pieceAt=0;
/** Ends the live trumpet, also one that is still being opened. */
let ending:AbortController|undefined;
/** Where the picture stood, and at what speed, before "Hear this moment" played what leads to it. It returns there. */
let origin:{at:number;speed:number}|undefined;
/** Counts what moves the cursor or the sound. An answer that comes after something newer is dropped. */
let act=0;
const source=():Source|undefined=>playsLive?live?.take:pages();

const say=(s:string)=>put("notice",s);
let outdated=false,offered=false;
const fail=(e:unknown)=>{console.error(e);outdated||=e instanceof Outdated;say(e instanceof Error?e.message:String(e));btn("retry").hidden=offered=false;showPlay();};
/** The sound did not come, or broke off. If it was playing, it goes on from there once it has loaded. */
const mute=(e:unknown)=>{wanted||=playing();lost=true;ready=false;audio.pause();fail(e);refresh();};
/** The program that draws in three dimensions did not arrive. A browser may remember that, so a new page has to ask for it. */
let unloaded=false;
const MISSING="The picture in three dimensions did not load.";
/** A page of the take is late. It is asked for again by itself, and the notice goes when what stands at the cursor is there. */
const LATE="Part of the picture has not arrived yet. The page keeps asking for it.";
const late=(e:unknown)=>{if(e instanceof Outdated){fail(e);return;}console.warn(e);if(!el("notice").textContent)say(LATE);setTimeout(refresh,REST+100);};
const came=()=>{const p=pages();if(el("notice").textContent===LATE&&p?.controls(cursor)&&(playing()||awaited()||p.history(TIP.gap,Math.round(cursor),1)))say("");};
/** A part of the player is built when it is first looked at. The page says so in one picture and builds in the next, so that a tap is answered at once. */
const BUILDING="Building this view…";
const refresh=()=>{shown=-1;};
/** The take a view is compared with. The metal of the bell is compared with the other metal, everything else with the other air. */
const other=()=>model!=="silver"?"silver":view==="wall"?"gold":"linear";
const COMPARED:readonly View[]=["wave","colour","wall"];
const NAMES:Record<string,string>={silver:"Brass",gold:"14K gold",linear:"Brass, air that cannot steepen"};
const metal=(id:string)=>id==="gold"?"#f2b84b":"#cfd5de";
const finish=()=>model==="gold"?"gold" as const:"silver" as const;
/** The recorded trumpet's note at this pitch. The recordings run from C4 to B5; outside them, and while nothing sounds, there is nothing to show. */
const SILENT:plot.Recorded={mf:[],ff:[]};
const realNote=(hz:number)=>(recorded as Record<string,plot.Recorded>)[Math.round(69+12*Math.log2(hz/440))]??SILENT;
/** What a view is compared with, in words. */
const against=()=>model==="linear"?"real air":other()==="linear"?"air that cannot steepen":model==="gold"?"brass":"14K gold";
function nameCompare(){put("compareName","Compare with "+against());}

async function takeOf(id:string):Promise<Pages>{
  const have=kept.get(id);if(have)return have;
  const take=await load<Take>(id+"/index.json");
  if(take.id!==id||take.rate!==RATE||take.sample.fields.length!==6||!take.score.length)throw Error("This take does not fit the page");
  const p=new Pages(`./${id}/`,take,late,came);kept.set(id,p);return p;
}

// --- Time ---------------------------------------------------------------------------------------------------------------------
const total=()=>Math.round((pages()?.take.seconds??80.6)*RATE);
const clock=(t:number)=>`${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,"0")}`;
const playing=()=>!audio.paused;
function progress(){
  cursor=Math.max(0,Math.min(total()-1,Math.round(cursor)));
  const t=cursor/RATE,s=box("seek");s.valueAsNumber=cursor;
  s.setAttribute("aria-valuetext",clock(t));
  const now=Math.max(0,PHRASES.filter(p=>t>=p.at).length-1);
  if(!loop&&now!==phrase){phrase=now;pick("cue").selectedIndex=now;}
  const html=`${clock(t)} <span>/ ${clock(total()/RATE)}</span>`;if(el("clock").innerHTML!==html)el("clock").innerHTML=html;
  put("sample",`${(t*1000).toFixed(2)} ms · sample ${cursor.toLocaleString("en-US")}`);
  put("phraseName",t>PHRASES[3]!.end&&t<PHRASES[4]!.at?"The organ plays alone":PHRASES[phrase]!.name);
}
function setSpeed(n:number){
  divisor=n;pick("speed").value=String(n);leadTo=-1;origin=undefined;
  if(n>1){audio.pause();slowFrom=cursor;slowAt=performance.now();}
  showPlay();
}
let slowRun=false;
/** Something plays, or will as soon as its sound has arrived. */
const going=()=>playing()||divisor>1&&slowRun||awaited();
function showPlay(){
  const on=going();
  for(const b of [btn("begin"),btn("play")]){
    b.setAttribute("aria-label",on?"Pause":"Play");
    b.querySelector("path")!.setAttribute("d",on?"M6 4h4.4v16H6zM13.6 4H18v16h-4.4z":"M7 4l13 8-13 8z");
  }
}
function seekTo(frame:number,still=false){
  act++;if(still){audio.pause();slowRun=false;wanted=false;}
  cursor=frame;leadTo=-1;origin=undefined;refresh();progress();slowFrom=cursor;slowAt=performance.now();
  if(ready)audio.currentTime=cursor/RATE;
  showPlay();
}
/** Stand at an instant that was looked for. A phrase that repeats would pull the cursor back into itself, so outside it the repeating ends. */
function stand(frame:number){
  seekTo(frame,true);const q=PHRASES[phrase]!;
  if(loop&&(cursor<q.at*RATE||cursor>q.end*RATE)){loop=false;press(btn("loop"),false);progress();}
}
/** What was played to its end stands there. After "Hear this moment" the picture is back where it was, at the speed it had. */
function close(end:number){
  const q=origin;seekTo(q?.at??end,true);
  if(!q){giveBack();return;}
  if(q.speed!==divisor)setSpeed(q.speed);
  if(own===q.speed)own=0;
}
/** A browser may allow sound only inside the press itself, and the press came while the sound was still on its way. */
const PRESS="The sound is ready. Press play.";
function start(){
  act++;if(cursor>=total()-2)seekTo(0);
  if(divisor>1){slowRun=true;slowFrom=cursor;slowAt=performance.now();showPlay();return;}
  // After a sound that did not load, play tries again.
  if(!ready){wanted=true;if(lost)btn("retry").click();else showPlay();return;}
  if(Math.abs(audio.currentTime*RATE-cursor)>1)audio.currentTime=cursor/RATE;
  const mine=edition;
  audio.play().catch(e=>{if(e.name==="AbortError"||mine!==edition)return;if(e.name==="NotAllowedError"){say(PRESS);showPlay();}else fail(e);});
}
/** The end of a moment, or of a phrase that repeats. A hidden tab draws nothing while its sound goes on, so the sound's own clock asks as well. */
function turnBack(){
  if(playsLive||!playing()||audio.seeking)return;
  const end=leadTo>=0?leadTo:loop?PHRASES[phrase]!.end*RATE:Infinity,left=end-audio.currentTime*RATE;
  // That clock ticks four times a second, and a quarter of a second reaches into the next note.
  if(left>0){if(document.hidden&&left<.4*RATE)setTimeout(turnBack,left/RATE*1000);return;}
  if(leadTo>=0)close(leadTo);else seekTo(PHRASES[phrase]!.at*RATE);
}
/** The sound should run and stands, or has not come at all: for a moment on a slow line, for good on a lost one. The page says so, and
 *  the picture stands with the sound. Safari does not ask again by itself when the line is back, so after a while Try again is offered. */
const WAIT="Waiting for the sound…";
let heard=-1,heardAt=0,stalled=false;
function attend(ms:number){
  const t=audio.currentTime,due=!playsLive&&!lost&&(playing()||!ready);
  if(!due||t!==heard){heard=t;heardAt=ms;}
  const now=ms-heardAt>(ready?1000:3000);
  if(now!==stalled){stalled=now;refresh();}
  if(now){if(!el("notice").textContent)say(WAIT);if(ms-heardAt>8000&&btn("retry").hidden){offered=true;btn("retry").hidden=false;}return;}
  if(el("notice").textContent===WAIT)say("");
  if(offered){offered=false;btn("retry").hidden=!unloaded;}
}
const words=(m:Moment)=>m.instead?.[pick("model").value]??m.text;
/** The speed that stood before a moment brought its own, or 0. It returns when the moment ends or is left. */
let own=0;
function giveBack(){
  const n=own,go=slowRun;own=0;if(!n||n===divisor)return;
  setSpeed(n);if(go){if(n===1)slowRun=false;start();}
}
/** Its words over the picture, its name in the list. */
function tell(m:Moment){put("hint",words(m));pick("guide").value=String(MOMENTS.indexOf(m));btn("again").ariaLabel="This moment again";}
/** One of the moments: its view, its speed, its place, and its words. It stops at its end. */
function visit(m:Moment){
  stop();loop=false;press(btn("loop"),false);change(m.view);own||=divisor;setSpeed(m.speed);seekTo(Math.round(m.at*RATE),true);tell(m);
  leadTo=Math.round(m.end*RATE);start();
  const {top,bottom}=el("scene").getBoundingClientRect();
  if(top<0||bottom>innerHeight)document.querySelector(".stage")!.scrollIntoView({block:"start",behavior:glide()});
}
function stop(){act++;wanted=false;slowRun=false;audio.pause();showPlay();refresh();}

/** Load what `model` and the seat ask for. The picture and the sound stay on the same instant. */
async function open(){
  act++;const mine=++edition,seat=pick("seat").value,id=pick("model").value,go=playing()||wanted;
  btn("retry").hidden=!unloaded;say(unloaded?MISSING:"");wanted=go&&!playsLive;ready=lost=false;audio.pause();showPlay();
  try{
    const p=await takeOf(id);if(mine!==edition)return;
    if(model!==id){const was=finish();model=id;if(finish()!==was){plot.plate(finish());el("pistons").dataset.metal=finish();scene?.build(bore,finish());}}
    el("caption").textContent=MODELS[id]!;nameCompare();
    if(pick("guide").value)put("hint",words(MOMENTS[Number(pick("guide").value)]!));else remark();
    p.want(cursor,false);refresh();progress();
    const sha=p.take.audio[seat],file=`${id}/${seat}.mp4`;
    // The public server checks the file against its digest before it answers a range.
    const url=location.hostname==="frankensim.org"?`./listen/${sha}/${file}`:`./${file}`;
    audio.onloadedmetadata=()=>{
      if(mine!==edition)return;
      if(Math.abs(audio.duration-p.take.seconds)>.05){mute(Error("The sound does not fit this take"));return;}
      // A jump to where the sound already stands would make it load twice.
      ready=true;btn("begin").disabled=btn("play").disabled=false;if(cursor)audio.currentTime=cursor/RATE;
      if(wanted){wanted=false;start();}else foresee();
    };
    audio.onerror=async()=>{
      if(mine!==edition)return;
      // A media element does not say why. A server that holds another build no longer knows the file, or knows it by another digest.
      const answer=await fetch(url,{headers:{Range:"bytes=0-0"}}).then(r=>r.status,()=>0);if(mine!==edition)return;
      mute(answer===404||answer===409?new Outdated(CHANGED):Error("The sound could not be loaded"));
    };
    audio.src=url;
    if(box("compare").checked)void takeOf(other()).then(refresh).catch(fail);
  }catch(e){if(mine===edition)mute(e);}
}

// --- Play it yourself ---------------------------------------------------------------------------------------------------------
const CARD:Record<string,string>={silver:"device.txt",gold:"gold.txt",linear:"device.txt"};
/** The same trumpet's card for the engine: two steps a sample where the piece takes four, so that a block is solved well inside its
 *  2.67 ms. Over 144 held notes of the piece that moves pitch by 0.5 cents at most, level by 0.2 dB and the partials by 1.6 dB rms.
 *  The two records left out choose between ways of stepping that only the piece's own solver has.
 *  The bell keeps its three lowest shapes. Brass has no more than three. Gold has seven, and over 12 held notes the four left out
 *  move the pitch by 0.3 cents at most and the partials by 0.1 dB rms. */
const liveCard=(text:string)=>{
  let walls=0;
  return text.replace(/^(?:boundary|flapstep) .*\n/gm,"").replace(/^substeps .*/m,"substeps 2").replace(/^wall .*\n/gm,line=>walls++<3?line:"");
};
function showMode(){
  press(btn("toPiece"),!playsLive);press(btn("toLive"),playsLive);
  el("transport").hidden=playsLive;el("live").hidden=!playsLive;document.querySelector("main")!.classList.toggle("live",playsLive);
  for(const id of ["closing","valve","hear"])el(id).hidden=playsLive;
  change(view);
}
function leaveLive(){
  if(!playsLive)return;
  session++;ending?.abort();ending=live=undefined;playsLive=false;cursor=pieceAt;showMode();
  if(el("notice").textContent===OPENING)say("");
  if(ready)audio.currentTime=cursor/RATE;
  // Another trumpet may have been chosen that has not come yet. The piece asks for it itself.
  if(pick("model").value!==model)void open();
}
const glide=():ScrollBehavior=>matchMedia("(prefers-reduced-motion:reduce)").matches?"auto":"smooth";
/** To the foot of the window, so that they are in sight with as much of the picture above them as there is room for. The page has just
 *  become shorter or longer, and a browser may still put its own scroll right a frame later: so once now and once after that. Not a
 *  glide, which such a correction stops halfway. */
const bring=(id:"live"|"keys"|"transport")=>{
  const show=()=>el(id).scrollIntoView({block:"end"});
  show();requestAnimationFrame(()=>requestAnimationFrame(show));
};
/** The computer's keys that are down. One can go down while the engine is still on its way, or stay down while another trumpet is
 *  chosen: it sounds as soon as that one is ready, if it is still held then. */
const keysDown=new Set<string>();
addEventListener("keydown",e=>{
  if(e.key==="Meta"||e.key==="Escape")keysDown.clear();
  else if(!e.repeat&&!e.ctrlKey&&!e.altKey&&!e.metaKey)keysDown.add(e.code);
},{capture:true});
addEventListener("keyup",e=>keysDown.delete(e.code),{capture:true});
addEventListener("blur",()=>keysDown.clear());
/** The picture says it too: on a phone the line about the engine lies below the keys. */
const OPENING="Opening the playable trumpet…",CHANGED="The page has changed since it was opened";
/** What the engine needs to become one of the trumpets. */
async function parts(id:string){
  const [{take},{playLive},module,card]=await Promise.all([takeOf(id),import("./trumpet/live"),
    bytes("./engine.wasm",files?.["engine.wasm"]).then(b=>WebAssembly.compile(b)),bytes("./"+CARD[id],files?.[CARD[id]!]).then(b=>liveCard(new TextDecoder().decode(b)))]);
  return{like:take,playLive,module,card,linear:id==="linear",room:async(seat:string)=>new Float32Array(await bytes(`./room-${seat}.f32`,files?.[`room-${seat}.f32`]))};
}
/** Say why nothing can be played. A browser does not tell a program that is no longer there from a lost line. So the page asks for its own:
 *  if the server does not know that either, it holds another build, and only opening the page again helps. */
function without(e:unknown,text:string){
  if(e instanceof Outdated){fail(e);return;}
  console.error(e);say(text);const now=session;
  void fetch(import.meta.url,{method:"HEAD",cache:"no-store"}).then(r=>{if(r.status===404&&now===session)fail(new Outdated(CHANGED));},()=>{});
}
/** Open the engine for the chosen trumpet. Called by a click, so that sound is allowed. A trumpet that is being played goes on until
 *  everything for the next one is here. */
async function goLive(){
  const mine=++session,id=pick("model").value,before=live,board=el("keys");
  stop();if(!before)ending?.abort();
  if(!playsLive){pieceAt=cursor;playsLive=true;put("liveStatus","");put("liveLoad","");showMode();}
  say(OPENING);
  try{
    const all=await parts(id);if(mine!==session)return;
    const left=before&&board.scrollLeft;
    ending?.abort();const own=ending=new AbortController();live=undefined;board.ariaBusy="true";
    if(model!==id)void open();
    say(OPENING);
    const seat=pick("liveSeat").value,made=await all.playLive({...all,bore,seat,signal:own.signal,keys:board,status:el("liveStatus"),load:el("liveLoad"),midi:btn("midi"),midiStatus:el("midiStatus"),
      breath:box("liveBreath"),vibrato:box("liveVibrato"),start:pick("liveStart"),keysDown,report:s=>{if(ending===own){leaveLive();without(Error(s),s);}}});
    if(mine!==session)return;
    live=made;refresh();
    // Another seat may have been chosen while the engine opened.
    if(pick("liveSeat").value!==seat)moveSeat();
    board.scrollLeft=left??7*board.scrollWidth/18;
  }catch(e){
    if(mine!==session)return;
    if(before&&live===before&&!before.failed){pick("model").value=model;without(e,"That trumpet did not load. You still play the one before it.");}
    else{leaveLive();without(e,`The playable trumpet did not ${e instanceof TypeError?"arrive":`open (${e instanceof Error?e.message:e})`}. "Play it yourself" tries again.`);}
  }
}
const STAYED="That seat did not load. You still hear the one before it.";
/** Move the live listener. If the new seat does not load, the old one goes on sounding and the menu returns to it. */
function moveSeat(){
  const l=live,asked=pick("liveSeat").value;refresh();if(!l)return;
  l.sit(asked).then(()=>{if(el("notice").textContent===STAYED)say("");},e=>{
    if(l!==live||pick("liveSeat").value!==asked)return;
    pick("liveSeat").value=l.seat;refresh();
    if(e instanceof Outdated)fail(e);else{console.warn(e);say(STAYED);}
  });
}
/** Stop the picture where it is, or let it run again. */
function hold(on:boolean){
  if(!live?.take)return;
  // Early in the playing there are fewer seconds to step back through.
  if(on){live.rest();heldAt=live.frame;live.freeze(heldAt);const b=box("back");b.min=Math.max(-4.9,Math.min(0,Math.ceil((live.oldest-heldAt)/RATE*100)/100)).toFixed(2);b.value="0";}else live.thaw();
  refresh();
}

// --- Views --------------------------------------------------------------------------------------------------------------------
const flat=(v:View)=>!VIEWS[v].solid||!scene;
/** The browser has said whether it can draw in three dimensions. */
let asked=false;
/** The box that changes what a view shows, and what the view says while it is ticked. */
const TICKED:Partial<Record<View,[id:string,line:string]>>={
  trumpet:["shake",`The bell shakes with the sound inside it. Its motion is drawn ${plot.SWELL.toLocaleString("en-US")} times too large.`],
  player:["inside","One breath, from the lungs past the tongue to the lips."],
  hands:["bones","Red tendons pull a finger down and hold the valve. The blue-green ones lift the finger again."],
  wave:["ways","The bell turns the low harmonics back, and they hold the note. The high ones leave."],
  colour:["real","Yellow marks: the same note of a real Bach 37 in a room without echo, from mezzo-forte to fortissimo."],
};
/** The line under the view's name. */
function remark(){
  const {hint,instead,solid}=VIEWS[view],[id,line]=TICKED[view]??[];
  put("hint",solid&&!scene&&asked?`This view ${unloaded?"did not load":"needs WebGL or WebGPU"}. Lips and the views from Tube to Power work without it.`:
    playsLive&&view==="lips"?"One opening for each vibration. Hold still to step through it.":
    id&&line&&(!solid||scene)&&box(id).checked?line:instead?.[pick("model").value]??hint);
}
/** No moment is chosen any more: the words over the picture are the view's own, and Again means the phrase. */
function plain(){pick("guide").value="";btn("again").ariaLabel="This phrase again";remark();}
function change(next:View){
  view=next;refresh();plain();
  for(const b of document.querySelectorAll<HTMLButtonElement>("[data-view]")){
    press(b,b.dataset.view===next);if(b.dataset.view!==next)continue;
    // On a phone the row of views is wider than the screen.
    const row=b.parentElement!,r=row.getBoundingClientRect(),q=b.getBoundingClientRect();
    if(q.left<r.left||q.right>r.right)row.scrollBy({left:q.left+q.width/2-r.left-r.width/2,behavior:glide()});
  }
  const {title,solid}=VIEWS[next],two=flat(next);
  put("lens",title);
  for(const id of ["space","still"])el(id).style.visibility=two?"hidden":"visible";el("renderStatus").hidden=!solid||asked&&two;
  pick("frame").hidden=next!=="trumpet"||two;
  for(const id of ["reset","turn"])el(id).hidden=two;
  el("cutLabel").hidden=el("shakeLabel").hidden=next!=="trumpet"||two;el("nameLabel").hidden=two;el("waysLabel").hidden=next!=="wave";el("realLabel").hidden=next!=="colour";
  el("boneLabel").hidden=next!=="hands"||two;el("insideLabel").hidden=next!=="player"||two;
  offerMoment();
  el("forceLabel").hidden=next!=="lips";el("compareLabel").hidden=!COMPARED.includes(next)||playsLive;
  nameCompare();if(box("compare").checked&&COMPARED.includes(next)&&bore)void takeOf(other()).then(refresh).catch(fail);
  if(solid&&scene){scene.reset(next==="trumpet"?pick("frame").value as Focus:next==="hands"&&box("bones").checked?"bones":next==="player"&&box("inside").checked?"inside":solid);}
}

/** The views that show the player's body beside its course in time, and the event each can jump to. The whole player is one of them when opened. */
type Limbs="chest"|"mouth"|"hands"|"player";
const limb=(q:View):q is Limbs=>q==="chest"||q==="mouth"||q==="hands"||q==="player"&&box("inside").checked;
const nextBreath=(p:Pages,t:number)=>p.bodyEdge(BODY.in,60,t);
const MOMENT:Record<Limbs,{what:string;find:(p:Pages,t:number)=>number|undefined}>={
  chest:{what:"breath",find:nextBreath},player:{what:"breath",find:nextBreath},
  mouth:{what:"tongue stroke",find:(p,t)=>p.bodyEdge(BODY.blade,.6,t)},
  hands:{what:"press",find:(p,t)=>{const all=[0,1,2].map(i=>p.bodyEdge(BODY.finger+6*i+1,.6,t)).filter(x=>x!==undefined);return all.length?Math.min(...all):undefined;}},
};
const offerMoment=()=>{el("moment").hidden=!limb(view)||playsLive;if(limb(view))put("moment","Next "+MOMENT[view].what);};
const FINGERS=[["Index","#ffb15c"],["Middle","#ff7d5e"],["Ring","#c79bff"]] as const;
/** What the body does around the cursor, drawn beside the solid view. Tops are the largest values in the piece, rounded up. While the keys play, nothing lies ahead of the cursor. */
function bodyCourses(p:Source,which:Limbs,t:number){
  const half=which==="chest"?4:which==="player"?2:which==="mouth"?.25:.4,from=playsLive?-2*half:-half,to=playsLive?0:half;
  const at=(k:number,gain=1)=>p.bodyTrace(k,t+from,t+to,241)?.map(x=>x*gain);
  const one=(name:string,unit:string,digits:number,top:number,color:string,k:number,gain=1):plot.Course=>({name,unit,digits,top,lines:[{color,data:at(k,gain)??new Float32Array(241)}]});
  const each=(name:string,unit:string,digits:number,top:number,column:number):plot.Course=>({name,unit,digits,top,
    lines:FINGERS.map(([,color],i)=>({color,data:at(BODY.finger+6*i+column)??new Float32Array(241)}))});
  const gap=()=>one("Gap over the tongue","mm",1,6,plot.ink.flesh,BODY.blade);
  const pressure=():plot.Course=>({name:"Pressure in the lungs",unit:"kPa",digits:1,top:24,
    lines:[{color:plot.ink.high,data:Float32Array.from({length:241},(_,i)=>(p.controls(Math.max(0,(t+from+(to-from)*i/240)*RATE))?.[DRIVE.lungs]??0)/1000)}]});
  if(which==="chest"||which==="player"){
    const both=at(BODY.left,.001),other=at(BODY.right,.001);
    if(both&&other)both.forEach((x,i)=>{both[i]=x+other[i]!;});
    // What goes out is the rate at which the lungs empty, in litres a minute: 18 at most in a note, 270 for a breath let go in a rest. The lips chop the flow itself up at the pitch of the note,
    // and a picture taken now and then would catch it at any point of that.
    // Read over a thirtieth of a second in either view, so that both show the same height.
    const n=Math.round(8/(to-from)),gone=both?.map((_,i)=>{const k=Math.max(n,i);return Math.max(0,both[k-n]!-both[k]!)*240/(n*(to-from))*60;});
    const held:plot.Course={name:"Air in the lungs",unit:"l",digits:2,top:4.4,lines:[{color:plot.ink.low,data:both??new Float32Array(241)}]};
    const out:plot.Course={name:"Air going out",unit:"l/min",digits:0,top:19,lines:[{color:plot.ink.flow,data:gone??new Float32Array(241)}]};
    return{from,to,rows:which==="player"?[held,pressure(),gap(),out]:
      [held,{...one("Push of the muscles","kPa",1,22,plot.ink.flesh,BODY.muscle,.001),low:-4.8},one("Air breathed in","l/s",1,7.5,plot.ink.low,BODY.in,.001),out]};
  }
  if(which==="mouth")return{from,to,rows:[gap(),one("Tongue against the ridge","N",2,2,plot.ink.brass,BODY.press),pressure()]};
  return{from,to,rows:[each("Pistons down","mm",1,17,1),each("Pads on the buttons","N",1,17,2),each("Pull of the flexor tendons","N",0,85,3),each("Pull of the extensor tendons","N",0,40,4)]};
}

/** The three valves now, 0 up to 1 down. */
const pistons=(d:Float32Array)=>[d[DRIVE.p1]!,d[DRIVE.p2]!,d[DRIVE.p3]!] as [number,number,number];
const fingering=(p:readonly number[])=>p.map((x,i)=>x>.5?String(i+1):"").join("")||"0";
const ORDINAL=["","first","second","third","fourth","fifth","sixth","seventh","eighth","ninth","tenth","eleventh","twelfth"];

/** Pressure on the wall as a function of the distance along each part, for the solid views. */
function field(take:Take,v:Vibration,phase:number):Frame["field"]{
  const lists=["chain","loop1","loop2","loop3"].map(n=>take.places.map(([part,x],i)=>({part,x,i})).filter(p=>p.part===n).map(p=>({x:p.x,p:v.air(phase,p.i)})));
  const at=(q:{x:number;p:number}[])=>(s:number)=>{
    let a=0,b=q.length-1;while(b-a>1){const m=(a+b)>>1;if(q[m]!.x<=s)a=m;else b=m;}
    const u=Math.max(0,Math.min(1,(s-q[a]!.x)/(q[b]!.x-q[a]!.x)));return q[a]!.p*(1-u)+q[b]!.p*u;
  };
  return{chain:at(lists[0]!),loops:[at(lists[1]!),at(lists[2]!),at(lists[3]!)],scale:Math.max(1500,.62*v.peak)};
}
/** The solved motion of the bell at the solver's own places, enlarged, for the solid view. */
function shaken({bell}:Take,v:Vibration,phase:number):NonNullable<Frame["bell"]>{
  const now=bell.modes.map((_,m)=>v.bell(phase,m)*plot.SWELL/1000);
  const sum=(of:"along"|"out")=>bell.from_rim.map((_,i)=>bell.modes.reduce((a,q,m)=>a+now[m]!*q[of][i]!,0));
  return{from:bell.from_rim,along:sum("along"),out:sum("out")};
}
function fingerNames(c:CanvasRenderingContext2D,x:number,y:number){
  c.font="12px 'Inter Variable',sans-serif";c.textBaseline="middle";c.textAlign="left";
  FINGERS.forEach(([name,color],i)=>{c.fillStyle=color;c.fillRect(x+i*84,y-2,10,3);c.fillText(name,x+15+i*84,y);});
}
function solidLabels(c:CanvasRenderingContext2D,w:number,h:number,p:readonly number[]){
  if(!scene?.layout||!box("names").checked)return;
  const l=scene.layout,at=(s:number)=>l.air.place(s).at,total=bore.total;
  const state=(u:number)=>u>.98?"down":u<.02?"up":Math.round(100*u)+" %";
  const list:[string,ReturnType<typeof at>,number,number][]=view==="valves"?
    [0,1,2].map(i=>[`${["First","Second","Third"][i]}: ${state(p[i]!)}`,at(bore.cuts[2-i]!).clone().setY(114-bore.stroke*p[i]!),0,-30-2*bore.stroke*p[i]!]):
    view==="trumpet"&&pick("frame").value==="whole"?[["Mouthpiece",at(8),0,-46],["Leadpipe",at(108),0,-46],["Tuning slide",at(l.slideBow+66),0,46],["Valves",at(bore.cuts[1]!).clone().setY(114-bore.stroke*p[1]!),0,-32],["Bell",at(total-52),0,-86]]:limb(view)&&view!=="hands"?scene.names(view):[];
  c.font="12px 'Inter Variable',sans-serif";c.textAlign="center";c.textBaseline="middle";
  // Three valves stand 25 mm apart: their names are spread sideways, in the order the eye meets them.
  if(view==="valves"){
    const order=list.map((q,i)=>({i,x:scene!.project(q[1]).x})).sort((a,b)=>a.x-b.x);
    order.forEach((q,k)=>{list[q.i]![2]=order[1]!.x+(k-1)*108-q.x;});
  }
  const placed:{x:number;y:number;wide:number}[]=[],caption=el("headline"),side=caption.offsetLeft+caption.offsetWidth+14,below=caption.offsetTop+caption.offsetHeight+20;
  for(const [name,point,dx,dy] of list){
    const q=scene.project(point);if(!q.front)continue;
    const wide=c.measureText(name).width/2+8,x=Math.max(wide,Math.min(w-wide,q.x+dx));
    const top=x-wide<side?below:20;
    let y=Math.max(top,Math.min(h-16,q.y+dy));
    // On a narrow screen a name would cover its neighbour: it moves further out, or back past it where the picture ends.
    const covered=()=>placed.some(b=>Math.abs(b.x-x)<b.wide+wide-8&&Math.abs(b.y-y)<18);
    for(const step of dy>0?[20,-20]:[-20,20])while(covered()&&(step>0?y<h-16:y>top))y=Math.max(top,Math.min(h-16,y+step));
    placed.push({x,y,wide});
    if(dx||dy){
      // The line ends beside the name when it comes from the side.
      const flatLine=Math.abs(x-q.x)>wide+6&&Math.abs(y-q.y)<70,ex=flatLine?x+(q.x>x?wide:-wide):x,ey=flatLine?y:y+(y<q.y?9:-9);
      c.strokeStyle="rgba(243,234,216,.55)";c.lineWidth=1;c.beginPath();c.moveTo(q.x,q.y);c.lineTo(ex,ey);c.stroke();
      c.beginPath();c.arc(q.x,q.y,2.4,0,2*Math.PI);c.fillStyle=plot.ink.brass;c.fill();
    }
    c.shadowColor="#120d15";c.shadowBlur=6;c.fillStyle=plot.ink.text;c.fillText(name,x,y);c.shadowBlur=0;
  }
}

/** Width of the curves beside a picture: a third of a wide window, and more of the low one of a phone on its side. Elsewhere they stand below it. */
const column=(w:number,h:number)=>w>=700?Math.min(330,.32*w):h<plot.SLIM?Math.min(260,.42*w):0;
/** A picture in words, for who does not see it. Its numbers are given while it stands still: a text that follows the sound could not be read. */
function describe(told:(()=>string)|undefined,still:boolean){
  const c=sheet("ink"),words=told?VIEWS[view].title+(still?": "+told():`. ${playsLive?"Hold still":"Pause"} to read its numbers.`):"";
  if((c.getAttribute("aria-label")??"")===words)return;
  c.setAttribute("aria-label",words);c.ariaHidden=words?null:"true";
}
/** At full speed a vibration is far too fast for a screen, so it is shown like a stroboscope would, slower than one a second. */
function draw(ms:number){
  requestAnimationFrame(draw);attend(ms);
  const p=source();if(!p)return;
  if(playsLive){
    cursor=live!.frame;
    if(el("keys").ariaBusy==="true"){el("keys").ariaBusy="false";if(el("notice").textContent===OPENING)say("");}
    if(box("back").hidden===live!.frozen){box("back").hidden=!live!.frozen;press(btn("freeze"),live!.frozen);}
  }else if(divisor>1&&slowRun){
    cursor=slowFrom+(ms-slowAt)/1000*RATE/divisor;
    const end=loop?PHRASES[phrase]!.end*RATE:leadTo>=0?leadTo:total()-1;
    if(cursor>=end){if(loop)seekTo(PHRASES[phrase]!.at*RATE);else close(end);}
  }else if(playing()&&!audio.seeking){
    cursor=audio.currentTime*RATE;turnBack();
  }
  const strobe=playsLive?live!.moving:playing()&&!stalled,redraw=scene?.needsDraw()&&!flat(view);
  if(!strobe&&Math.round(cursor)===shown&&lastPages===revision()&&!redraw)return;
  if(strobe&&ms-stamp<1000/60-2)return;
  stamp=ms;lastPages=revision();if(!playsLive)progress();shown=cursor;
  // The curve of the lungs' pressure reaches back past the cursor, after a jump into a page before the first one that is there.
  if(view==="power"||view==="player"&&box("inside").checked)p.want(Math.max(0,cursor-4*RATE),false);
  // The lips' own samples are many times larger than the rest of the picture. While the sound plays or is awaited it gets the whole line,
  // and the stored vibration is drawn.
  const fine=!strobe;p.want(cursor,fine&&(playsLive||!playing()&&!awaited()));
  const compare=box("compare").checked&&COMPARED.includes(view)&&!playsLive?kept.get(other()):undefined;compare?.want(cursor,false);
  const d=p.controls(cursor),v=p.vibration(cursor),shell=document.querySelector<HTMLElement>(".shell")!;
  shell.ariaBusy=String(!d||!v);
  if(!d||!v)return;
  const take=p.take,phase=strobe?ms*.0007:(cursor-v.start)/v.period,down=pistons(d),key=fingering(down);
  // At full speed the lips follow the same strobe as the tube; standing still they are the solver's own sample.
  const exact=fine?p.history(TIP.gap,cursor,1):undefined;
  const tip=(k:number)=>exact?p.history(k,cursor,1)![0]!:v.tip(phase,k);
  const lips:plot.Lips={out:tip(TIP.out),gap:tip(TIP.gap),mouth:tip(TIP.mouth),cup:tip(TIP.cup),jet:tip(TIP.jet),tongue:d[DRIVE.tongue]!/1.2e-4};
  // Standing still, the last 15 ms of the solve tell whether the lips swing; at full speed the stored vibration does.
  const recent=fine?p.history(TIP.gap,Math.round(cursor),720):undefined,swing=recent??Float32Array.from({length:24},(_,i)=>v.tip(i/24,TIP.gap));
  let hi=-9,lo=9;for(const g of swing){hi=Math.max(hi,g);lo=Math.min(lo,g);}
  const sounding=hi-lo>.03&&(!!recent||v.peak>150),t=cursor/RATE,note=take.score.find(n=>t>=n[0]&&t<n[1]+.02);
  aside(p,d,v,phase,lips,down,key,sounding,fine,note);
  const inner=limb(view);if(inner)p.wantBody();
  const [c,w,h]=plot.pen(sheet("ink")),seat=pick(playsLive?"liveSeat":"seat").value,body=inner?p.body(cursor):undefined,traced=inner&&(view!=="hands"||box("bones").checked),panel=traced?column(w,h):0,legend=view==="hands"?20:0,floor=traced&&!panel?Math.min(158,.38*h)+legend:0;
  // The title and its line end before the column of curves.
  const beside=view==="lips"?column(w,h):panel,room=beside?`${Math.min(560,Math.floor(w-beside-36))}px`:"",title=el("headline").style;
  if(title.maxWidth!==room)title.maxWidth=room;
  let told:(()=>string)|undefined;
  const player=view==="player"?inner?"inside":"body":view==="hands"?box("bones").checked&&body?"bones":"hands":view==="mouth"||view==="chest"?view:"none";
  if(!flat(view)){
    if(!el("notice").textContent&&scene!.lacks({player,body})){say(BUILDING);refresh();return;}
    scene!.draw({pistons:down,field:field(take,v,phase),bell:view==="trumpet"&&box("shake").checked?shaken(take,v,phase):undefined,body,lips,covered:panel,below:floor,above:floor||view==="player"&&inner?58:0,player,still:!strobe},view==="valves"||view==="trumpet"&&box("cut").checked);
  }
  if(el("notice").textContent===BUILDING&&(flat(view)||!scene!.lacks({player,body})))say("");
  if(panel&&body&&limb(view)){
    const {from,to,rows}=bodyCourses(p,view,t);
    const shade=c.createLinearGradient(w-panel-26,0,w-panel,0);shade.addColorStop(0,"rgba(23,18,26,0)");shade.addColorStop(1,"rgba(23,18,26,.96)");c.fillStyle=shade;c.fillRect(w-panel-26,0,panel+26,h);
    const low=legend;
    told=plot.courses(c,{x:w-panel+18,y:14+low,w:panel-40,h:h-46-low},rows,from,to);
    if(view==="hands")fingerNames(c,w-panel+18,14);
  }
  if(floor&&body&&limb(view)){
    // A narrow screen has room for two of the curves, under the picture.
    const {from,to,rows}=bodyCourses(p,view,t),shade=c.createLinearGradient(0,h-floor-22,0,h-floor);
    shade.addColorStop(0,"rgba(23,18,26,0)");shade.addColorStop(1,"rgba(23,18,26,.96)");c.fillStyle=shade;c.fillRect(0,h-floor-22,w,floor+22);
    if(view==="hands")fingerNames(c,14,h-floor-12);
    told=plot.courses(c,{x:14,y:h-floor-12+legend,w:w-28,h:floor-20-legend},(view==="chest"||view==="player"?[0,1]:[0,2]).map(i=>rows[i]!),from,to);
  }
  // The title and its line stand on a dark veil where the picture behind them is light.
  const veiled=(width:number)=>{
    const tall=h<plot.SLIM?52:104,veil=c.createLinearGradient(0,0,0,tall);veil.addColorStop(0,"rgba(23,18,26,.94)");veil.addColorStop(.62,"rgba(23,18,26,.8)");veil.addColorStop(1,"rgba(23,18,26,0)");
    c.fillStyle=veil;c.fillRect(0,0,width,tall);
  };
  if(!flat(view)){if(view==="mouth"||view==="valves"||view==="hands"&&panel)veiled(w-panel);solidLabels(c,w-panel,h-floor,down);}
  else if(view==="lips"){
    lipsView(c,w,h,p,lips,v,phase,fine,()=>veiled(w));
    told=()=>`${Math.max(0,2*lips.gap).toFixed(2)} mm between the lips, ${plot.kpa(lips.mouth)} behind them and ${plot.kpa(lips.cup)} in the cup. ${Math.round(lips.jet*.06)||0} litres a minute run through.`;
  }
  else if(view==="wave"){const r=plot.route(take,bore,down);told=plot.tubeView(c,w,h,r,v,phase,compare?.vibration(cursor),against(),box("ways").checked&&sounding?plot.bothWays(r,v,RATE/v.period):undefined);}
  else if(view==="air"){const leaves=plot.airView(c,w,h,v,take,lobes,bore,phase,Object.entries(SEATS).map(([id,s])=>({...s,on:id===seat})));told=sounding?leaves:()=>"No note sounds.";}
  else if(view==="slots")told=plot.slotView(c,w,h,slots,slots.z[key]?key:"0",v,take,Math.sqrt(d[DRIVE.stiffness]!/d[DRIVE.mass]!)/(2*Math.PI),sounding);
  else if(view==="colour")told=plot.colourView(c,w,h,v,take,lobes,sounding,compare?.vibration(cursor),against(),box("real").checked?sounding?realNote(RATE/v.period):SILENT:undefined);
  else if(view==="wall"){
    const wall=(q:Source|undefined,name:string,color:string):plot.Wall|undefined=>{const u=q?.vibration(cursor);return q&&u?{take:q.take,v:u,name,color}:undefined;};
    // Two airs round the same metal are told apart by colour and by name.
    const same=metal(other())===metal(model);
    told=plot.wallView(c,w,h,bore,wall(p,NAMES[model]!,metal(model))!,phase,sounding,wall(compare,same?"Brass, real air":NAMES[other()]!,same?plot.ink.ghost:metal(other())));
  }
  else if(view==="power"){
    const past=new Float32Array(160);for(let i=0;i<160;i++){const q=cursor-(159-i)*RATE/40;past[i]=q>0?p.controls(q)?.[DRIVE.lungs]??0:0;}
    // The lungs at the time of the vibration that is counted, which lies up to 40 ms before the cursor: on a falling breath that is a lot.
    const then=p.controls(v.start+v.period/2)?.[DRIVE.lungs]??d[DRIVE.lungs]!;
    told=plot.powerView(c,w,h,sounding?plot.budget(v,take,lobes,then,bore):undefined,d,past);
  }
  describe(told,!strobe&&(playsLive||divisor===1||!slowRun));
  if(playsLive)return;
  const [r,rw,rh]=plot.pen(sheet("roll"));
  plot.rollView(r,rw,rh,take,t,PHRASES,{line:"#d9cab0",now:"#691c2a",past:"#b98f86",next:"#a8741a",text:"#6f5c58"});
}
const revision=()=>playsLive?live?.take?.revision??0:[...kept.values()].reduce((a,p)=>a+p.revision,0);

function strips(p:Source,v:Vibration,span:number):plot.Trace[]|undefined{
  const n=Math.max(64,Math.round(span*v.period)),gap=p.history(TIP.gap,Math.round(cursor),n),cup=p.history(TIP.cup,Math.round(cursor),n);
  if(!gap||!cup)return;
  return[{name:"Opening between the lips",unit:"mm",color:plot.ink.flesh,data:gap.map(g=>Math.max(0,2*g)),fill:true,digits:2,rest:[0,.4]},{name:"Pressure in the cup",unit:"kPa",color:plot.ink.high,data:cup.map(x=>x/1000),digits:2,rest:[-.1,.1]}];
}
/** The same two traces from the stored vibration, for full speed. */
function strobed(v:Vibration,phase:number,span:number):plot.Trace[]{
  const n=180,at=(k:number,f:(x:number)=>number)=>Float32Array.from({length:n},(_,i)=>f(v.tip(phase-span*(1-i/(n-1)),k)));
  return[{name:"Opening between the lips",unit:"mm",color:plot.ink.flesh,data:at(TIP.gap,g=>Math.max(0,2*g)),fill:true,digits:2,rest:[0,.4]},{name:"Pressure in the cup",unit:"kPa",color:plot.ink.high,data:at(TIP.cup,x=>x/1000),digits:2,rest:[-.1,.1]}];
}
function lipsView(c:CanvasRenderingContext2D,w:number,h:number,p:Source,q:plot.Lips,v:Vibration,phase:number,fine:boolean,veil:()=>void){
  const side=column(w,h),wide=side>0,low=wide?0:130,top=h<plot.SLIM?20:84;
  plot.lipSection(c,bore,q,{x:0,y:0,w:w-side,h:h-low},wide?10.5:9.5,box("force").checked);veil();
  const span=3,s:plot.Trace[]=(fine?strips(p,v,span):undefined)??strobed(v,phase,span);
  const jet=fine?p.history(TIP.jet,Math.round(cursor),Math.max(64,Math.round(span*v.period))):undefined;
  s.push({name:"Air through the lips",unit:"l/min",color:plot.ink.flow,data:(jet??Float32Array.from({length:180},(_,i)=>v.tip(phase-span*(1-i/179),TIP.jet))).map(x=>x*.06),digits:0,rest:[0,2]});
  if(wide)plot.traces(c,{x:w-side+18,y:top,w:side-44,h:h-32-top},s,span*v.period/48);
  else plot.traces(c,{x:16,y:h-low+8,w:w-32,h:low-24},s.slice(0,2),span*v.period/48);
}
function aside(p:Source,d:Float32Array,v:Vibration,phase:number,q:plot.Lips,down:number[],key:string,sounding:boolean,fine:boolean,note:Take["score"][number]|undefined){
  // The name is the written note's, and the cents say how far the lips are from it.
  const hz=RATE/v.period,now=cursor/RATE,last=note??p.take.score.filter(m=>now>=m[0]).at(-1);
  const name=last?last[2].replace("'","").replace("b","♭"):plot.pitchName(hz).name,cents=Math.round(1200*Math.log2(hz/written(name)));
  // Lips that are starting, running down or in the middle of a trill have no pitch to compare.
  const edge=note?Math.min(.06,.3*(note[1]-note[0])):0,steady=note&&note[1]-note[0]>.12&&now>note[0]+edge&&now<note[1]-edge;
  put("noteName",sounding?name:"Rest");
  put("noteHz",sounding&&steady?`${hz.toFixed(1)} Hz  ${cents>=0?"+":"−"}${Math.abs(cents)} cents`:"");
  put("gap",Math.max(0,2*q.gap).toFixed(2));put("jet",String(Math.round(q.jet*.06)||0));
  // A filled window hides this panel on a narrow screen; a sheet without a size has nothing to draw on.
  const shown=sheet("detail").clientWidth>0,[c,w,h]=plot.pen(sheet("detail"));if(shown)plot.lipSection(c,bore,q,{x:0,y:0,w,h},4.2,false);
  const [t,tw,th]=plot.pen(sheet("trace"));if(shown)plot.traces(t,{x:2,y:2,w:tw-10,h:th-14},(fine||!sounding?strips(p,v,3):undefined)??strobed(v,phase,3),3*v.period/48);
  [...el("pistons").querySelectorAll("b")].forEach((b,i)=>{b.style.transform=`translateY(${(20*down[i]!).toFixed(2)}px)`;b.parentElement!.classList.toggle("down",down[i]!>.5);});
  const pressed=key==="0"?"No valve down":`Valve${key.length>1?"s":""} ${plot.listed([...key])} down`;
  if(el("pistons").ariaLabel!==pressed)el("pistons").ariaLabel=pressed;
  if(!sounding){
    const chest=playsLive?p.body(cursor):undefined,air=chest?(chest[BODY.left]!+chest[BODY.right]!)/1000:Infinity;
    put("lock",!note?"The lips are at rest.":q.tongue<.1?"The tongue holds the breath back.":air<.3?"The lungs are empty. The player breathes in when you let go of the key.":"The lips are not swinging.");
    return;
  }
  const tube=slots.z[key]?key:"0",on=plot.under(plot.peaks(slots,tube),hz),rung=on&&plot.rungOf(on.hz,tube);
  put("lock",`The lips ${rung?`sound the ${ORDINAL[rung]??`${rung}th`} resonance`:"are between two resonances"} ${key==="0"?"of the open tube":"with valve"+(key.length>1?"s ":" ")+plot.listed([...key])+" down"}.`);
}

// --- Start --------------------------------------------------------------------------------------------------------------------
async function prepare(){
  try{
    const {stage}=await import("./trumpet/stage"),made=await stage(sheet("space"),sheet("still"),el("renderStatus"));
    if(made){made.build(bore,finish());scene=made;(window as unknown as {trumpet?:unknown}).trumpet=made;}
  }catch(e){console.warn("Trumpet view",e);unloaded=true;say(MISSING);btn("retry").hidden=false;}
  asked=true;if(!scene)el("renderStatus").textContent="";
  // A moment may have been chosen before the picture was ready.
  const chosen=pick("guide").value;change(view);if(chosen)tell(MOMENTS[Number(chosen)]!);
  foresee();
}
/** Once the page is idle and silent, build what the views of the player need. A phone builds it when it is asked for. */
function foresee(){
  if(!scene||!ready||matchMedia("(pointer:coarse)").matches)return;
  const quiet=window.requestIdleCallback??((f:()=>void)=>setTimeout(f,400));
  quiet(()=>{if(!playing()&&scene?.foresee())foresee();},{timeout:5000});
}
function wire(){
  const modal=el<HTMLDialogElement>("method");
  btn("about").onclick=()=>{modal.showModal();modal.scrollTop=0;};btn("draft").onclick=()=>{modal.showModal();el("draftNote").scrollIntoView();};btn("close").onclick=()=>modal.close();
  // A press beside the box closes it; one between its paragraphs, or a selection that ends outside, does not.
  const beside=(e:MouseEvent)=>{const r=modal.getBoundingClientRect();return e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom;};
  let out=false;modal.onpointerdown=e=>{out=beside(e);};modal.onclick=e=>{if(out&&beside(e))modal.close();};
  // As in Safari, a button or a box that the mouse has pressed does not keep the focus: the space bar goes on playing.
  addEventListener("click",e=>{
    if((e as PointerEvent).pointerType==="mouse")requestAnimationFrame(()=>{
      const a=document.activeElement;if((a instanceof HTMLButtonElement||a instanceof HTMLInputElement&&a.type==="checkbox")&&!a.closest("dialog"))a.blur();
    });
  });
  // Nor does a menu that the mouse has opened, once something is chosen from it.
  let byMouse=false;
  // An open menu keeps the keys to itself, also the news that one was let go.
  addEventListener("pointerdown",e=>{const menu=e.target instanceof HTMLSelectElement;byMouse=menu&&e.pointerType==="mouse";if(menu)keysDown.clear();},{capture:true});
  addEventListener("change",e=>{if(byMouse&&e.target instanceof HTMLSelectElement)e.target.blur();byMouse=false;});
  btn("retry").onclick=()=>{if(!bore||outdated||unloaded)location.reload();else void open();};
  // Another view leaves the moment: it no longer ends where the moment ends.
  for(const b of document.querySelectorAll<HTMLButtonElement>("[data-view]"))b.onclick=()=>{if(!origin)leadTo=-1;change(b.dataset.view as View);};
  pick("seat").onchange=()=>void open();
  pick("model").onchange=()=>{if(playsLive)void goLive();else void open();};
  const playable=import.meta.env.DEV||!!files?.["engine.wasm"];
  el("modes").hidden=el("liveNote").hidden=!playable;
  btn("toLive").onclick=()=>{if(!playsLive){void goLive();el("live").focus({preventScroll:true});bring(matchMedia("(max-width:760px)").matches?"keys":"live");}};btn("toPiece").onclick=()=>{leaveLive();bring("transport");};
  pick("liveSeat").onchange=moveSeat;
  // At the touch: a second finger makes no click while the first holds a key.
  const touched=(id:string,act:(stamp:number)=>void)=>{btn(id).onpointerdown=e=>{if(!e.button)act(e.timeStamp);};btn(id).onclick=e=>{if(!e.detail)act(e.timeStamp);};};
  touched("liveTongue",stamp=>live?.tongue(stamp));touched("freeze",()=>hold(!live?.frozen));
  box("back").oninput=()=>{live?.freeze(heldAt+box("back").valueAsNumber*RATE);refresh();};
  const slide=(by:number)=>{const b=el("keys");b.scrollBy({left:by*b.clientWidth*7/8,behavior:glide()});};
  touched("lower",()=>slide(-1));touched("higher",()=>slide(1));
  pick("frame").onchange=()=>{scene?.reset(pick("frame").value as Focus);refresh();};
  btn("reset").onclick=()=>{scene?.reset();refresh();};btn("turn").onclick=()=>{scene?.turn();refresh();};
  for(const id of ["cut","names","force"])box(id).onchange=refresh;
  for(const id of ["ways","real","shake"])box(id).onchange=()=>{remark();refresh();};
  box("inside").onchange=()=>{remark();offerMoment();scene?.reset(box("inside").checked?"inside":"player");refresh();};
  box("bones").onchange=()=>{remark();scene?.reset(box("bones").checked?"bones":"hands");refresh();};
  /** A search that ran to the end of the piece says so, for as long as it takes to read. */
  const none=(what:string)=>{const s=`The piece has no further ${what}.`;say(s);setTimeout(()=>{if(el("notice").textContent===s)say("");},4000);};
  btn("moment").onclick=()=>{
    const p=pages();if(!p?.body(cursor)||!limb(view))return;
    const {find,what}=MOMENT[view],at=find(p,cursor/RATE);if(at===undefined){none(what);return;}
    stop();plain();stand(Math.round(at*RATE));
  };
  box("compare").onchange=()=>{refresh();if(box("compare").checked)void takeOf(other()).then(refresh).catch(fail);};
  btn("expand").onclick=()=>{
    const on=document.querySelector("main")!.classList.toggle("large");press(btn("expand"),on);
    // What stands behind the picture then is out of sight, and out of reach of the Tab key.
    for(const e of document.querySelectorAll<HTMLElement>("header,.heading,footer"))e.inert=on;
  };
  btn("begin").onclick=btn("play").onclick=()=>{if(playsLive){leaveLive();start();}else if(going()||slowRun)stop();else{if(leadTo<0){giveBack();plain();}start();}};
  audio.onplay=audio.onpause=()=>{
    // A media key or a headset knows only the sound. It stays silent under someone who plays, and slowed down it means the picture.
    if(playing()&&(playsLive||divisor>1)){audio.pause();if(!playsLive)btn("play").click();}
    if(playing()&&el("notice").textContent===PRESS)say("");showPlay();refresh();
  };
  audio.ontimeupdate=turnBack;
  audio.onended=()=>{if(loop&&!playsLive){seekTo(PHRASES[phrase]!.at*RATE);start();}else seekTo(0,true);};
  const line=box("seek");let byPointer=false;
  line.oninput=()=>{loop=false;press(btn("loop"),false);seekTo(line.valueAsNumber);giveBack();plain();};
  // Reached with the Tab key, the line of time takes the arrows, and the music goes on. After a click on it they still step by a sample.
  // (Safari gives it no focus with a click: the click is over when the button goes up. Another window or tab in front takes no focus from it.)
  line.onpointerdown=()=>{byPointer=true;};
  const away=()=>{if(document.activeElement!==line)byPointer=false;};
  line.onblur=away;addEventListener("pointerup",away);
  line.onkeydown=e=>{
    if(byPointer||playsLive||e.ctrlKey||e.altKey||e.metaKey)return;
    const s={ArrowRight:5,ArrowUp:5,ArrowLeft:-5,ArrowDown:-5,PageUp:30,PageDown:-30}[e.key];if(!s)return;
    e.preventDefault();e.stopPropagation();line.valueAsNumber=cursor+(e.shiftKey?Math.sign(s):s)*RATE;line.dispatchEvent(new Event("input"));
  };
  for(const [i,q] of PHRASES.entries())pick("cue").add(new Option(`${clock(q.at)}  ${q.name}`,String(i)));
  pick("cue").onchange=()=>{phrase=pick("cue").selectedIndex;plain();seekTo(PHRASES[phrase]!.at*RATE);giveBack();};
  for(const [i,m] of MOMENTS.entries())pick("guide").add(new Option(m.name,String(i)));
  const chosen=()=>MOMENTS[Number(pick("guide").value||-1)];
  pick("guide").onchange=()=>{const m=chosen();if(m)visit(m);};
  // The menu of phrases follows the piece, and a menu does not tell when its own entry is chosen once more.
  btn("again").onclick=()=>{const m=chosen();if(m){visit(m);return;}seekTo(PHRASES[phrase]!.at*RATE);giveBack();if(!going())start();};
  btn("loop").onclick=()=>{loop=!loop;if(loop){leadTo=-1;plain();}press(btn("loop"),loop);const q=PHRASES[phrase]!;if(loop&&(cursor<q.at*RATE||cursor>q.end*RATE))seekTo(q.at*RATE);giveBack();};
  pick("speed").onchange=()=>{
    // The end stays: a moment looked at more slowly is still that moment.
    const speed=Number(pick("speed").value),go=playing()||slowRun,end=leadTo,at=origin?.at;
    own=0;setSpeed(speed);leadTo=end;if(at!==undefined)origin={at,speed};
    if(go){if(speed===1)slowRun=false;start();}
  };
  // A second on, the words of a moment no longer say what is seen.
  const step=(n:number)=>{stand(Math.round(cursor)+n);if(Math.abs(n)>1)plain();};
  btn("minus").onclick=()=>step(-1);btn("plus").onclick=()=>step(1);
  const jump=(find:Promise<number|undefined>,what:string)=>{const mine=act;find.then(n=>{if(mine!==act)return;if(n===undefined)none(what);else stand(n);}).catch(fail);};
  btn("closing").onclick=()=>{stop();const p=pages();if(p){change("lips");jump(p.edge(Math.round(cursor),true),"closing of the lips");}};
  btn("valve").onclick=()=>{stop();const p=pages();if(p){change("valves");jump(p.valve(Math.round(cursor)),"valve change");}};
  btn("hear").onclick=()=>{
    const at=origin?.at??Math.round(cursor),speed=origin?.speed??divisor;
    if(divisor>1){own||=divisor;setSpeed(1);}
    seekTo(Math.max(0,at-1.5*RATE),true);origin={at,speed};leadTo=at+.3*RATE;start();
  };
  addEventListener("keydown",e=>{
    // With one of these keys down it is the browser's own: an arrow then goes back a page.
    if(e.ctrlKey||e.altKey||e.metaKey)return;
    if(e.key==="Escape"&&!modal.open&&btn("expand").ariaPressed==="true"){btn("expand").click();return;}
    if(modal.open||e.target instanceof HTMLSelectElement||e.target instanceof HTMLInputElement&&e.target.type!=="checkbox"&&e.target.id!=="seek")return;
    if(playsLive){
      // The keys play (trumpet/live.ts). The arrows move a picture that is held still, by as little as the engine kept.
      if(live?.frozen&&(e.key==="ArrowLeft"||e.key==="ArrowRight")){
        e.preventDefault();const b=box("back");
        b.valueAsNumber+=(e.key==="ArrowRight"?1:-1)*(e.shiftKey?0.1:Number(b.step));live.freeze(heldAt+b.valueAsNumber*RATE);refresh();
      }
      return;
    }
    // The space bar presses a button or ticks a box that has the focus. The line of time has no use for it.
    if(e.key===" "&&!(e.target instanceof HTMLButtonElement||e.target instanceof HTMLInputElement&&e.target.type==="checkbox")){e.preventDefault();if(!e.repeat)btn("play").click();}
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();step((e.key==="ArrowRight"?1:-1)*(e.shiftKey?RATE:1));}
  });
  new ResizeObserver(refresh).observe(el("scene"));
}
async function main(){
  // A page that is loaded again finds its menus as they were left. The piece starts at its own speed.
  pick("speed").value="1";wire();change("trumpet");
  // A plot on a canvas does not wait for a font, so it is drawn again with it.
  void document.fonts.load("12px 'Inter Variable'","♭♯").then(refresh);
  const opened=openPerformance("Trumpet Voluntary","Two simulated lips, 1.38 m of tube and a church. Watch one vibration at a four-hundredth of its speed.","12"),cover=document.querySelector(".performance-cover");
  await opened;
  // The button that was pressed is gone with the cover. Whoever goes by keyboard or by ear goes on from the title.
  if(cover&&document.activeElement===document.body){const title=document.querySelector("h1")!;title.tabIndex=-1;title.focus({preventScroll:true});}
  const [device,s,l]=await Promise.all([bytes("./device.txt",files?.["device.txt"]),load<plot.Slots>("slots.json"),load<plot.Lobes>("lobes.json")]);
  bore=readBore(new TextDecoder().decode(device));slots=s;lobes=l;
  btn("toLive").disabled=false;void prepare();
  const go=open();requestAnimationFrame(draw);await go;
}
main().catch(fail);
