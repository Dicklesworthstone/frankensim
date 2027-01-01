import "../steinway.css";
import "./drums.css";
import {Transport,output} from "./transport";
import {load,clamp,patterns,patternPeak,RATE,type Motion,type Stroke,type Take} from "./trace";
import {airTones,skinTones} from "./air";
import {stage,type Presentation,type Framing,type Stage} from "./stage";
import {bearing,rehearsal,Sticks} from "./sticks";
import {preparationMs,pressBoard,type Load} from "../anatomy/impactDrive";
import type {Detail,Player,Study} from "./player";
import {brightness,byId,choose,clock,fadePlot,fades,graph,impactPlot,names,readingPlot,score,spectrum,strikePlot,surface,tint,underPlot,unit,waveform,write} from "./plots";
import type {DrumSet,Piece} from "./set";
import type {Camera} from "three";
import {early,methodText} from "./words";
import {LiveSet,airs,closeness,levels,liveNames,pads,second,stations,strainer,type Atmosphere,type GridStrike,type Hit,type Impact,type Station} from "./live";
import {hasHeads,type Articulation,type Drum} from "./technique";
import {compareHeads,compareLoads,drawTone,matchedBands,mismatch,toneOf,type Tone} from "./tone";

type View="set"|"player"|"head"|"strike"|"wires"|"air"|"pedal"|"energy"|"spectrum";
type Feature={id:string;who:string;title:string;about:string;link:[string,string];first:Piece};
const works:Feature[]=[
  {id:"half-time-shuffle",who:"Drum kit",title:"The half-time shuffle",about:"Kick, snare, hi-hat and toms, after Bernard Purdie",link:["https://www.youtube.com/watch?v=TW39i3ux28I&t=272s","Listen to Purdie play it ↗"],first:"snare"},
  {id:"bach-timpani",who:"Two kettledrums",title:"Bach’s Christmas Oratorio, the opening",about:"The timpani alone, bars 1 to 33",link:["https://www.youtube.com/watch?v=7dtiCWAkaQA&t=36s","Hear the full orchestra ↗"],first:"kettle-high"},
  {id:"martillo",who:"Bongos",title:"The martillo",about:"The traditional pattern, slow and then in double time",link:["https://www.youtube.com/watch?v=ciUPB6K5mfI&t=169s","Hear the martillo ↗"],first:"bongo-macho"},
];
/** A build names the performances that have been solved. Without it, as in development, all are listed. */
const solved=(import.meta.env.VITE_DRUM_FEATURES as string|undefined)?.split(",");
const features=works.filter(f=>!solved||solved.includes(f.id)),waiting=works.filter(f=>!features.includes(f));
/** A build without the engine has performances only. */
const playable=import.meta.env.VITE_LIVE_VERSION!=="none";
// The instrument can be served on its own, or opened without fetching a performance.
const query=new URLSearchParams(location.search),requested=query.get("live");
const practice=playable&&(!features.length||requested!==null);
const initial:Station=requested==="bongos"||requested==="timpani"?requested:"kit";
const views:Record<View,[string,string,string,string]>={
  set:["Set","The whole set","One player","Enlarge the motion of the drumheads to see the waves. The hi-hat stays at actual scale so its rims meet as the pedal closes. Orange moves towards the player, blue away. Silence a drum above to hear the rest. The bass drum, the snare and the toms hear one another: the sound of each shakes the others, so the snare’s wires buzz along and the toms hum between their strokes."],
  player:["Player","The approach","Hands at work","Follow a hand from its lift to the instant the surface takes the load. Change layers to see how the tendons turn the bones. The graph covers the last part of the approach."],
  head:["Head","Stick to surface","How it moves","Choose one pattern to see which parts of the surface rise together. The numbered shapes are the building blocks used to store this performance."],
  strike:["Strike","The first milliseconds","Inside one stroke","The stick is on the surface for a few thousandths of a second. The wave it starts runs to the rim and back, and it is the returning wave that throws the stick off. Step one sample at a time."],
  wires:["Wires","Under the snare","Twenty steel coils","Each time the lower head meets the wires, the force rises on the graph. The performance stores the motion of the head and the total force. The coils mark their resting positions."],
  air:["Air","Inside the shell","The trapped air","The struck head pushes the air, and the air pushes the other head. Follow the pressure inside: it couples the two within a thousandth of a second."],
  pedal:["Pedal","Foot to cymbals","A closing pair","The foot pulls the upper cymbal down onto the lower one. Pressed hard, the pair ticks. Pressed lightly, the edges chatter. Released, both ring."],
  energy:["Energy","Where the stroke goes","Energy in the drum","The stick pays energy in at once. The surfaces then give it to the air as sound and turn the rest into heat."],
  spectrum:["Spectrum","At the microphones","Inside the sound","Each peak is one frequency in a third of a second of sound, in decibels relative to 1 Pa. A kettledrum sings in patterns of two, four and six lobes, with frequencies near 2 : 3 : 4. The first stroke, on the kettle in D, shows them: the figures above begin with 1, about 1.5 and about 2. Head view shows each pattern alone."],
};
/** What the player holds, and a drum's name inside a sentence. */
const tool=(p:Piece)=>p==="kick"?"beater":/^bongo/.test(p)?"finger":"stick";
const said=(p:Piece)=>names[p][0]!.toLowerCase()+names[p].slice(1);
/** The lesson beside a view, in the terms of the drum it shows: a kettle and a bongo have no second head. */
function lessonFor(v:View,p:Piece,gold=false,rim=false){
  if(v==="strike"&&rim)return "A rimshot: the stick lies across the drum. The tip lands on the head, and about a quarter of a millisecond later the shaft lands on the steel hoop. The hoop stops the stick’s swing, the tip leaves early, and the bent stick shakes against both. That is the crack of a backbeat.";
  if(gold&&/^kettle/.test(p)){
    if(v==="head")return "Gold weighs almost ten times as much as the plastic film. The player tightens it to bring the two-lobe motion close to its old pitch. Compare the four-lobe motion on both heads.";
    if(v==="spectrum")return "A strong motion of the head can be faint at the microphone. Opposite lobes push and pull the air at the same time. Try the other listening position, then compare the patterns in Head view.";
  }
  if(gold&&/^bongo/.test(p)&&(v==="head"||v==="spectrum"))return "Gold weighs almost ten times as much as this plastic film, and the player tunes it to the same note. Most strokes stay on the heavy film longer and start far less of the sound above 700 Hz, so the note is darker and purer.";
  if(gold&&v==="head")return p==="hihat"?"Both cymbals are now solid 14K gold. The same pair of discs is heavier and less stiff. Watch where the moving rims meet as the foot closes them.":
    p==="ride"||p==="crash"||p==="splash"?"The cymbal keeps its shape and thickness. Gold replaces the bronze from the bell to the rim. Compare how the waves travel across the heavier plate.":
    "Both heads have their usual thickness, but the gold weighs nearly ten times as much as the plastic film. The player tightens them to bring the note back up. Listen to how the other tones change.";
  if(gold&&v==="wires")return "The wire and the film it bears on are both gold. The graph shows the total force between them. The coils mark their resting positions.";
  if(v==="set"&&/^(kettle|bongo)/.test(p))return "Both skins move as they were solved, enlarged so that the eye can follow. Orange moves towards the player, blue away. Silence a drum above to hear the other alone: their pressures add.";
  if(v==="strike"){
    if(/^bongo/.test(p))return "A finger is soft, so it stays on the skin for several thousandths of a second. The wave it starts runs to the rim and back, and the returning wave throws the finger off. Step one sample at a time.";
    if(/^kettle/.test(p))return "A thin leather over hard wood is how the timpani of Bach’s time were struck. The leather gives only a little, so the force rises quickly and the stick itself is heard at the start of each note. Step one sample at a time.";
  }
  if(v==="air"){
    if(/^bongo/.test(p))return "The shell is open below. As the skin sinks it pushes air out of the lower mouth, so the two ends sound against each other and partly cancel. That is why a small open drum can sing on its lowest note.";
    if(/^kettle/.test(p))return "The bowl is closed. A shape that pushes the whole skin down has to squeeze the air, and it dies quickly. A shape that sinks on one side while the other rises only moves the air across, and it carries the note.";
  }
  if(gold&&v==="energy"&&p==="hihat")return "This gold turns about 0.6 % of a wave’s energy into heat with every swing, many times what bronze loses. The sound that the fast, short waves send into the air is computed. What empties a hi-hat at once is the foot: the pressed edges rub and knock the motion out of each other.";
  if(v==="energy"&&/^(hihat|crash|ride|splash)$/.test(p))return "Bronze loses little inside itself, so a free cymbal rings on. What the metal itself takes is an estimate put into the solve; the sound that its fast, short waves send into the air is computed. What empties a hi-hat at once is the foot: the pressed edges rub and knock the motion out of each other.";
  if(v==="spectrum"&&/^bongo/.test(p))return "Each peak is one frequency in a third of a second of sound, in decibels relative to 1 Pa. The open note of the large drum is almost a pure tone: one peak near 300 Hz, with all others far below it. The small drum adds a clear second tone near 730 Hz, on some strokes almost as loud as its first.";
  if(gold&&v==="spectrum"&&!/^kettle/.test(p))return "Each peak is one frequency in a third of a second of sound, in decibels relative to 1 Pa. In gold the kick rings on and holds the bottom. The snare has a note here: a knock near 200 Hz, with a hundredth of its power above 1 kHz. The plastic drum has a quarter of it there.";
  if(v==="spectrum"&&!/^kettle/.test(p))return "Each peak is one frequency in a third of a second of sound, in decibels relative to 1 Pa. The kick holds the bottom and the tom sings one note above it. The snare’s wires and the cymbals have no note: they spread each stroke over thousands of weak partials, far up to the right.";
  return views[v][3].replace(/\bstick\b/g,tool(p));
}
const symbols:Record<View,string>={
  player:"M4 12V7a1.5 1.5 0 0 1 3 0v5-8a1.5 1.5 0 0 1 3 0v8-9a1.5 1.5 0 0 1 3 0v9-7a1.5 1.5 0 0 1 3 0v9l2-3q3-2 3 1l-4 7q-1 3-7 3t-6-6Z",
  set:"M3 12q5-3 9 0M12 8q5-3 9 0M5 14v6h6v-6M14 10v9h6v-9",head:"M3 9q9-7 18 0t-18 0m0 0v6q9 8 18 0V9",strike:"M20 3 9 13m-6 4q9-6 18 0M8 12l3 3",
  wires:"M3 6h18M3 10h18M3 14h18M3 18h18",air:"M4 5h16v14H4ZM8 9q2 3 0 6m4-7q2 4 0 8m4-7q2 3 0 6",pedal:"M3 7q9-4 18 0M3 10q9 4 18 0M12 12v5m-5 4 11-4",
  energy:"M13 2 4 14h7l-1 8 10-13h-8Z",spectrum:"M3 13v-2m4 6V7m5 15V2m5 16V6m4 9V9"};
const framing:Record<Piece,Framing>={kick:"kick",snare:"snare","tom-12":"toms","tom-14":"toms",hihat:"hihat",crash:"cymbals",ride:"cymbals",splash:"cymbals","kettle-low":"timpani","kettle-high":"timpani","bongo-macho":"bongos","bongo-hembra":"bongos"};
const base:string=import.meta.env.VITE_DRUM_TAKES??`${import.meta.env.BASE_URL}data/drums/`;
/** What the drums of a piece are made of. A build names the pieces that were solved in gold too. */
const madeOf:Record<string,string>={"half-time-shuffle":"Film, steel and bronze","bach-timpani":"Plastic film",martillo:"Plastic film"};
const golden=new Set<string>((import.meta.env.VITE_DRUM_EDITIONS??"").split(",").filter(Boolean));

const button=(id:string)=>byId<HTMLButtonElement>(id),input=(id:string)=>byId<HTMLInputElement>(id),select=(id:string)=>byId<HTMLSelectElement>(id);
const pressed=(e:HTMLElement,on:boolean)=>{const s=String(on);if(e.getAttribute("aria-pressed")!==s)e.setAttribute("aria-pressed",s);};
const still=window.matchMedia("(prefers-reduced-motion: reduce)");

let transport:Transport|undefined;
/** The first take as sound alone, until its motion has arrived too. Only Play, mute and the volume know of it. */
let ahead:Transport|undefined,drawnAtRest:unknown,share=0;
const heard=()=>transport??ahead;
let scene:Stage|undefined,sticks:Sticks|undefined,sticksFor:DrumSet|undefined;
let feature=features[0]??works[0]!,edition="",view:View="set",piece:Piece="snare",chosen=false,picked:Stroke|undefined,gain=60,tick=0,loading=false,error="";
let shape:number|typeof patterns[number]=-1;
let measured:{stroke:Stroke;order:number;hz?:number}|undefined;
let headScale:Text|undefined,airScale:Text|undefined,scalesWritten=0;
/** A view of one drum has colours that follow its sound, and the legend says where they end now. In the set every drum
 * keeps one scale of its own for the whole piece, so no single number holds for all of them. */
const oneDrum=()=>view!=="set"&&view!=="player";
function writeScales(mo:Motion,sample:number,skin?:number){
  const [air,speed]=mo.ends(sample);
  if(headScale)headScale.data="towards the player · "+(oneDrum()?"now ±"+unit(skin??speed,"m/s"):"each drum on its own scale");
  if(airScale)airScale.data=`denser than the room’s · now ±${unit(air,"Pa")}`;
}
let plotted:{from:number;count:number}|null=null,rounds=0,seat=0;
let arrows=true,grid=false,contact=true,strikeGain=1,hatGain=1,caption=()=>{};
const studyingHat=()=>piece==="hihat"&&(view==="head"||view==="energy"||view==="strike");
const magnification=()=>view==="player"||view==="pedal"?1:studyingHat()?hatGain:view==="strike"?strikeGain:gain;
/** The player's body arrives after the first picture; the music does not wait for it. */
let player:Player|undefined,company=true,awaited=false,missing=false;
function fetchPlayer(){
  if(player||awaited)return;
  awaited=true;
  void import("./player").then(m=>{player=new m.Player();missing=false;},e=>{missing=true;console.error("The player's body did not load",e);})
    .finally(()=>{awaited=false;if(view==="player")tools();invalidate();});
}
const study:Study={detail:"both",layer:"skin"};
const focus:Record<Station,Framing>={kit:"hands",timpani:"mallets",bongos:"palms"};
const detailName:Record<Detail,string>={figure:"Full figure",both:"Both hands",left:"Left hand",right:"Right hand",foot:"Kick foot",hat:"Hi-hat foot"};
const portrait:Record<Station,Framing>={kit:"drummer",timpani:"timpanist",bongos:"bongosero"};
const featureStation=():Station=>feature.id==="martillo"?"bongos":feature.id==="bach-timpani"?"timpani":"kit";
/** Where the Set view can look from. A performance opens on the first one. */
const vantages:Record<Station,[Framing,string][]>={
  kit:[["drummer","The player"],["seat","From the seat"],["set","The whole room"]],
  timpani:[["timpani","The drums"],["timpanist","The player"],["set","The whole room"]],
  bongos:[["bongos","The drums"],["bongosero","The player"],["set","The whole room"]]};
const vantage:Record<Station,Framing>={kit:"drummer",timpani:"timpani",bongos:"bongos"};
let liveView:"set"|"player"|"wires"|"pedal"="set";
const feet=()=>study.detail==="foot"||study.detail==="hat";
const framingFor=(station:Station):Framing=>study.detail==="figure"?portrait[station]:study.detail==="both"?focus[station]:
  station==="bongos"&&study.detail==="left"?"thumb":station==="bongos"&&study.detail==="right"?"fingers":study.detail;
const track=()=>study.detail==="left"||study.detail==="right"?sticks?.centre(study.detail):undefined;
const cache=new Map<string,Promise<Take>>();
const viewButtons=new Map<View,HTMLButtonElement>();

function fail(e:unknown){
  error=e instanceof Error?e.message:String(e);
  const target=practice?"what":"state";
  byId(target).classList.add("error");write(target,error);console.error(e);
  if(again&&!practice){
    const b=document.createElement("button");b.textContent="Try again";b.onclick=again;byId("state").append(" ",b);
  }
}
/** What could not be fetched can be asked for again. */
let again:(()=>void)|undefined;
/** The visitor went on. Without a whole take to play, the message stays until one has arrived. */
function settle(){
  if(!error||again&&!transport)return;
  again=undefined;error="";byId("state").classList.remove("error");
}
/** The connection came back while the live drums were played. */
let returned=false;
/** The transport that is fetching the sound at another place. */
let fetching:Transport|undefined;
/** A close look slows the music by itself, and stops it. What is played next goes on at the speed that was chosen before. */
let usual:number|undefined;
/** The sample at which the close look under way stops, whatever is chosen meanwhile. */
let until:number|undefined;
function pace(t:Transport,rate:number){t.rate=rate;select("speed").value=String(rate).replace(/^0\./,".");}
function look(t:Transport,rate:number){usual??=t.rate;t.pause();t.setLoop(undefined);pace(t,rate);}
function looked(t:Transport){until=undefined;if(usual!==undefined){pace(t,usual);usual=undefined;}}
/** Whether the last thing used was a pointer. A button chosen with it does not keep the space bar for itself. */
let pointed=false;
function invalidate(){if(!tick)tick=requestAnimationFrame(()=>{tick=0;paint();});}

const take=()=>transport?.take,motion=():Motion|undefined=>take()?.motions.get(piece);
/** The latest stroke on any drum, or the first of all before anything is struck. */
function latest(sample:number){
  let found:Stroke|undefined,at=-1;
  for(const m of take()!.motions.values()){const n=m.last(sample);if(n>=0&&m.starts[n]!>at){at=m.starts[n]!;found=m.strokes[n];}}
  return found??take()!.meta.strokes[0];
}
/** While the whole set plays, its graph stays with one drum for most of a second, long enough to be read. */
let followed:Piece|undefined,followedSince=0;
function legible(sample:number,s:Stroke|undefined){
  if(!s||picked||!transport!.playing){followed=undefined;return s;}
  const held=followed&&take()!.motions.get(followed);
  if(held&&performance.now()-followedSince<800&&held.last(sample)>=0)return held.strokes[held.last(sample)];
  if(followed!==s.piece){followed=s.piece;followedSince=performance.now();}
  return s;
}
/** The stroke being studied: the chosen one, or the latest on this piece. A view of the whole set has no piece of its own. */
function current(sample:number){
  if((view==="set"||view==="spectrum")&&take())return picked??latest(sample);
  if(view==="player"&&take()){
    if(picked)return picked;
    const strokes=forDetail();
    const next=strokes.findIndex(s=>Math.round(s.t*RATE)>sample);
    if(next<0)return strokes.at(-1);
    if(!next||strokes[next]!.t*RATE-sample<preparationMs*48&&sample-strokes[next-1]!.t*RATE>720)return strokes[next];
    return strokes[next-1];
  }
  const m=motion();
  if(!m)return undefined;
  if(picked?.piece===piece)return picked;
  return m.strokes[Math.max(0,m.last(sample))];
}

function forDetail(){
  if(study.detail==="figure")return take()!.meta.strokes;
  return take()!.meta.strokes.filter(s=>study.detail==="both"?s.limb!=="foot":
    study.detail==="hat"?s.piece==="hihat":study.detail==="left"?s.limb==="left"||s.limb==="thumb":s.limb===study.detail);
}

const offer=(pause:boolean)=>{
  button("go").querySelector("use")!.setAttribute("href",pause?"#pause":"#play");
  button("go").setAttribute("aria-label",pause?"Pause":"Play");
};
const opening=()=>(ahead?ahead.playing?"Playing · picture":"Ready to play · picture":eager?"Opening the take, then it plays…":"Opening the take…")+(share?` ${share} %`:"");
function report(){
  const t=heard();
  if(!t)return;
  offer(t.playing||eager);
  pressed(button("loop"),!!t.loop);pressed(button("mute"),t.mute);
  for(const b of byId("stems").children)pressed(b as HTMLElement,!t.silent.has((b as HTMLElement).dataset.piece as Piece));
  if(!error)write("state",loading?opening():fetching===t?"Fetching the sound at this place…":t.rate!==1?"Silent slow motion":t.loop?"Looping":t.playing?"Playing":"Ready");
  invalidate();
}

/** Settles when the first performance's files are all on their way, or after a third of a second without word of them. */
let asked=()=>{};
/** The piece that is being fetched, and whether it is to play as soon as it is here. */
let soon:Feature|undefined,eager=false;
const underway=new Promise<void>(done=>{asked=done;setTimeout(done,practice?0:330);});
async function open(next:Feature,metal=edition){
  if(!golden.has(next.id+metal))metal="";
  if(live)leave();
  // The live station can open before the first performance has downloaded.
  let since=0,went=false;
  if(!transport){
    if(ahead&&loading&&next===feature)return;
    if(ahead&&next===feature){since=ahead.position();went=ahead.playing;}
    ahead?.dispose();ahead=undefined;feature=next;playbackControls();offer(false);
  }
  const id=++rounds,key=next.id+metal;
  soon=next;eager=false;
  loading=true;error="";again=undefined;share=0;byId("state").classList.remove("error");write("state",opening());
  try{
    if(!cache.has(key)){
      const p=load(`${base}${key}/`,output,seat,(a,b)=>{if(id===rounds&&loading&&!error){share=Math.round(100*a/b);write("state",opening());}},asked);
      cache.set(key,p);p.then(t=>t.moves).catch(()=>{asked();if(cache.get(key)===p)cache.delete(key);});
    }
    const loaded=await cache.get(key)!,wanted=()=>Math.min(seat,loaded.meta.places.length-1);
    let place=wanted(),sounds=await loaded.hear(place);
    if(id!==rounds)return;
    if(loaded.meta.id!==next.id||loaded.meta.gold!==!!metal){
      cache.delete(key);throw Error("The downloaded take belongs to a different performance or material.");
    }
    const seated=()=>{const t=new Transport(loaded,sounds,place,report,fail);t.volume=volume;if(muted)t.mute=true;return t;};
    if(!transport){
      // Nothing plays yet, so nothing has to go on: the sound can start, and the picture joins it wherever it is by then.
      ahead=seated();introduce(next,ahead);playbackControls();
      if(since)ahead.seek(since);
      if(went&&!live)ahead.play();else report();
    }
    await loaded.moves;
    // Another place may have been taken meanwhile, in the edition that still plays.
    while(place!==wanted()){place=wanted();sounds=await loaded.hear(place);}
    if(id!==rounds)return;
    // The music went on while the other edition loaded, so its place is read now, not when it was asked for.
    // Retain the two editions at this station for comparison. An hour
    // of changing stations should not pin every stem and every probe.
    for(const saved of cache.keys())if(saved!==next.id&&saved!==next.id+"-gold")cache.delete(saved);
    const old=transport,same=feature===next&&old,at=same?old.position():0,on=!!old?.playing;
    const early=ahead;
    transport=early??seated();ahead=undefined;
    if(old){transport.rate=same?old.rate:1;select("speed").value=String(transport.rate).replace(/^0\./,".");}
    if(same){
      for(const p of same.silent)if(loaded.motions.has(p))transport.hush(p,true);
      if(same.loop&&same.loop.to<=transport.end)transport.setLoop(same.loop);
    }
    old?.dispose();
    feature=next;edition=metal;picked=undefined;
    if(!same){shape=-1;usual=until=undefined;}
    else adaptShape(piece);
    if(feet()&&featureStation()!=="kit")study.detail="both";
    if(!loaded.motions.has(piece)){piece=next.first;chosen=false;}
    if(!allowed(view))view="set";
    if(!early)transport.seek(at);
    introduce(next,transport);stems();if(on&&same||eager&&!live)transport.play();
  }catch(e){if(id===rounds){again=()=>void open(next,metal);fail(e);}}
  finally{
    if(id===rounds){
      loading=eager=false;soon=undefined;
      const both=golden.has(feature.id+"-gold");
      select("edition").replaceChildren(new Option(madeOf[feature.id]!,""),...both?[new Option("14K gold","-gold")]:[]);
      select("edition").value=edition;byId("metal").hidden=!both;
      playbackControls();tools();report();
    }
  }
}

/** What the page says about a performance. The take's header is enough for it, so it stands there with the first sound. */
function introduce(f:Feature,t:Transport){
  input("seek").max=String(t.end-1);
  write("duration","/ "+clock(t.end));write("who",f.who);write("what",f.title);
  const m=t.take.meta;
  select("seat").replaceChildren(...m.places.map((name,k)=>new Option(name,String(k))));select("seat").value=String(t.place);origin(t);
  const a=byId<HTMLAnchorElement>("reference");a.hidden=!f.link[0];a.href=f.link[0]||"#";a.textContent=f.link[1];
  byId("roll").classList.toggle("tall",m.pieces.length>3);
  // The key under the strokes names what this piece has: who strikes, and what the pale bar stands for.
  const entry=(text:string,color:string)=>{const s=document.createElement("span");s.textContent=text;s.style.setProperty("--dot",color);return s;};
  const entries=(["left","right","thumb","foot"] as const).filter(l=>m.strokes.some(s=>s.limb===l))
    .map(l=>entry({left:"Left hand",right:"Right hand",thumb:"Left thumb",foot:"Foot"}[l],tint[l]));
  if(m.forces.some(p=>p.n<0))entries.push(entry(m.pieces.some(p=>p.piece==="hihat")?"Hi-hat pedal down":"Left hand resting","#416063"));
  const key=document.querySelector("#score .key")!;
  for(const s of key.querySelectorAll("span"))s.remove();
  key.prepend(...entries);
}

function playbackControls(){
  for(const control of document.querySelectorAll<HTMLButtonElement|HTMLInputElement|HTMLSelectElement>(
    ":is(#recital,#score,#views) :is(button,input,select):not(#mute,#volume,#state button)"))control.disabled=!(control.id==="go"?heard():transport);
}

function origin({take:{meta:m},place}:Transport){
  write("provenance",`${m.strokes.length} strokes · ${m.pieces.length} separate solutions · 48 kHz · full scale ${m.full_scale_pa[place]!.toFixed(1)} Pa`);
}

function stems(){
  byId("stems").replaceChildren(...transport!.take.meta.pieces.map(p=>{
    const b=document.createElement("button");
    b.dataset.piece=p.piece;b.textContent=names[p.piece];b.title=`Sound ${said(p.piece)} on or off. Double-click to hear it alone.`;
    b.onclick=()=>transport!.hush(p.piece,!transport!.silent.has(p.piece));
    b.ondblclick=()=>{
      const t=transport!,alone=t.take.meta.pieces.every(q=>q.piece===p.piece||t.silent.has(q.piece));
      for(const q of t.take.meta.pieces)t.hush(q.piece,!alone&&q.piece!==p.piece);
    };
    return b;
  }));
  byId("features").querySelectorAll("button").forEach((b,i)=>pressed(b,features[i]===feature));
}

const hollow=(p:Piece)=>!/hihat|crash|ride|splash/.test(p);
// Numbered storage modes belong to one recording of one drum. A
// geometric pattern can follow the same stroke across materials or heads.
function adaptShape(p:Piece){
  if(typeof shape==="number"||!hollow(p))shape=-1;
}
/** A drum can ring in a take without a stroke of its own. */
const hasStroke=(p:Piece)=>!!take()?.meta.strokes.some(s=>s.piece===p);
function shows(v:View,p:Piece){
  if(v==="strike"&&!hasStroke(p))return false;
  if(v==="wires")return p==="snare";
  if(v==="pedal")return p==="hihat";
  return v!=="air"||hollow(p);
}
const allowed=(v:View)=>!!take()?.meta.pieces.some(h=>shows(v,h.piece));
function change(v:View){
  if(!transport||live)return;
  if(v==="player"&&picked&&!forDetail().includes(picked))picked=undefined;
  view=v;shape=-1;
  if(v==="player")fetchPlayer();
  if(!shows(v,piece))piece=take()!.meta.pieces.find(h=>shows(v,h.piece))!.piece;
  // A drum still waiting for its first stroke has nothing to show. Unless the visitor asked for it, open on the one struck last.
  const sample=transport.position();
  if(!chosen&&motion()!.last(sample)<0){
    const heard=take()!.meta.strokes.filter(s=>s.t*RATE<=sample&&shows(v,s.piece)).at(-1);
    if(heard)piece=heard.piece;
  }
  if(v!=="player"&&picked?.piece!==piece)picked=undefined;
  tools();invalidate();
}
function shot():Framing{
  if(view==="player")return framingFor(featureStation());
  if(view==="set"||view==="spectrum")return vantage[featureStation()];
  if(view==="wires")return "wires";
  if(view==="pedal")return "pedal";
  if(view==="strike"||view==="head"){
    if(piece==="kick")return "batter";
    if(piece==="tom-12"||piece==="tom-14"||piece==="kettle-low"||piece==="kettle-high"||piece==="bongo-macho"||piece==="bongo-hembra")return piece;
  }
  return framing[piece];
}

/** Remembers which control of a panel the keyboard was on, and returns to its successor once the panel is built anew. */
function keepPlace(box:HTMLElement){
  const at=document.activeElement as HTMLElement|null;
  if(pointed||!at||!box.contains(at))return ()=>{};
  const {id,tagName,textContent}=at,label=at.getAttribute("aria-label");
  return ()=>{[...box.querySelectorAll<HTMLElement>("button,select,input")]
    .find(b=>id?b.id===id:b.tagName===tagName&&(label?b.getAttribute("aria-label")===label:b.textContent===textContent))?.focus({preventScroll:true});};
}
function bodyTools(parent:HTMLElement,station:Station,playing=false){
  const add=(label:string,active:boolean,fn:()=>void)=>{
    const b=document.createElement("button");b.type="button";b.textContent=label;pressed(b,active);
    b.onclick=()=>{fn();picked=undefined;if(playing)refresh();else tools();invalidate();};return b;
  };
  function refresh(){
    const regain=keepPlace(parent);
    const parts=document.createElement("div"),layers=document.createElement("div");
    parts.className=layers.className="bodyTools";
    if(playing){
      parts.append(add("Set",liveView==="set",()=>{liveView="set";}));
      if(station==="kit")parts.append(
        add("Under the snare",liveView==="wires",()=>{liveView="wires";}),
        add("Hi-hat rims",liveView==="pedal",()=>{liveView="pedal";}));
    }
    const showPlayer=!playing||liveView==="player";
    for(const d of Object.keys(detailName) as Detail[]){
      if((d==="hat"||d==="foot")&&station!=="kit")continue;
      parts.append(add(detailName[d],showPlayer&&study.detail===d,()=>{study.detail=d;if(playing)liveView="player";}));
    }
    for(const l of ["skin","tendons","bones"] as const)
      layers.append(add(l[0]!.toUpperCase()+l.slice(1),study.layer===l,()=>{study.layer=l;}));
    parent.replaceChildren(parts);
    if(showPlayer&&study.detail!=="figure")parent.append(layers);
    regain();
  }
  refresh();
}

function tools(){
  write("hint",live?"Strike a drum · Drag beside it to turn":"Drag to turn · Shift to pan");
  if(!transport)return;
  for(const [k,b] of viewButtons){b.hidden=!allowed(k);b.disabled=!!live;pressed(b,k===view);}
  const m=transport.take.meta,[,label,plain]=views[view],title=m.gold&&view==="wires"?"Twenty gold coils":plain;
  // A bongo is met by a finger, the bass drum by its beater.
  write("section",label.replace("Stick",tool(piece).replace(/^./,a=>a.toUpperCase())));write("probe",view==="head"||view==="strike"||view==="air"||view==="energy"?`${title}: ${said(piece)}`:title);
  write("lesson",hasStroke(piece)||view!=="head"&&view!=="air"&&view!=="energy"?lessonFor(view,piece,m.gold):
    "Nobody strikes this drum here. It rings because the others shake the air around it.");
  const box=byId("switches"),regain=keepPlace(box);box.replaceChildren();
  const add=(name:string,fn:()=>void,on?:boolean)=>{const b=document.createElement("button");b.textContent=name;b.onclick=fn;if(on!==undefined)pressed(b,on);box.append(b);return b;};
  if(view==="set"){
    const station=featureStation(),from=document.createElement("div");
    from.className="bodyTools";from.setAttribute("role","group");from.setAttribute("aria-label","Look at");
    for(const [framing,name] of vantages[station])from.append(add(name,()=>{
      vantage[station]=framing;
      if(name==="The player"&&!company){company=true;fetchPlayer();}
      tools();invalidate();
    },vantage[station]===framing));
    box.append(from);
  }
  if(view==="head"||view==="strike"||view==="air"||view==="energy")for(const p of m.pieces)if(shows(view,p.piece))
    add(names[p.piece],()=>{piece=p.piece;chosen=true;picked=undefined;adaptShape(piece);tools();invalidate();},piece===p.piece);
  if(view==="head"){
    const mo=motion()!,list=document.createElement("select"),at=current(transport.position()),share=mo.shares(at?mo.starts[at.n]!:0);
    list.setAttribute("aria-label","Shape of motion");list.add(new Option("All shapes together","-1"));
    if(hollow(piece))for(const p of patterns)list.add(new Option(p.name,p.name));
    for(let k=0;k<Math.min(12,mo.head.rank);k++)list.add(new Option(`Shape ${k+1} · ${(100*share[k]!).toFixed(share[k]!<.1?1:0)} %`,String(k)));
    list.value=typeof shape==="number"?String(shape):shape.name;
    list.onchange=()=>{shape=patterns.find(p=>p.name===list.value)??Number(list.value);invalidate();};box.append(list);
    add("Motion arrows",()=>{arrows=!arrows;tools();invalidate();},arrows);
    add("Sampling grid",()=>{grid=!grid;tools();invalidate();},grid);
  }
  if(view==="strike"){
    add("Contact force",()=>{contact=!contact;tools();invalidate();},contact);
    add("Show peak",()=>{
      const t=transport!,s=current(t.position());
      if(!s)return;
      t.pause();looked(t);picked=s;contact=true;t.seek(motion()!.impact(s.n,t.position()).peakFrame);tools();invalidate();
    });
  }
  if(view==="player"){
    bodyTools(box,featureStation());
    write("probe",study.detail==="both"?"Hands at work":detailName[study.detail]);
    write("lesson",study.detail==="figure"?"Watch the shoulders turn and the arms reach. Drag to see the other side. Choose a hand or foot to see its tendons and bones.":
      study.detail==="hat"?"The left foot pulls the two cymbals together. Read the force on the rod alongside the contact between the cymbals. The ankle follows the pedal.":
      study.detail==="foot"?"The ball of the foot compresses against the pedal. A quarter of the beater’s travel is felt at the foot. The graph follows the beater until it reaches the film.":
      featureStation()==="bongos"?"The left thumb rests on the small head to shorten its ring. The fingertips land a few milliseconds apart. The right hand answers near the rim. Watch the approach, then inspect the contact.":
      "The fingers close against the thumb and turn the shaft. The tip outruns the hand. Watch the approach, then inspect the contact to see how the stroke ends.");
    const approach=add("Watch approach",()=>{
      const t=transport!,s=current(t.position());if(!s)return;
      look(t,.04);
      const first=t.take.motions.get(s.piece)!.gestures[s.n]!.first;
      goTo(first,false,preparationMs*48);until=Math.round(first.t*RATE);t.play();
    });
    approach.id="approach";approach.hidden=study.detail==="hat";
  }else if(view!=="spectrum"&&view!=="pedal"){
    const l=document.createElement("label"),r=document.createElement("input"),o=document.createElement("output");
    const size=magnification();
    r.type="range";r.min="0";r.max="3";r.step=".02";r.value=String(Math.log10(size));
    const say=(n:number)=>{o.textContent=n.toFixed(0)+"×";r.setAttribute("aria-valuetext",o.textContent);};
    say(size);
    r.oninput=()=>{
      const n=10**Number(r.value);
      if(studyingHat())hatGain=n;else if(view==="strike")strikeGain=n;else gain=n;
      say(n);invalidate();
    };
    l.append(studyingHat()?"Enlarge motion":view==="strike"?"Enlarge head":view==="set"&&featureStation()==="kit"?"Enlarge heads":"Enlarge",r,o);box.append(l);
  }
  if(view!=="spectrum"&&view!=="player"){
    add("Show player",()=>{company=!company;if(company)fetchPlayer();tools();invalidate();},company);
  }
  regain();
  byId("spectrum").hidden=view!=="spectrum";
  byId("stage").style.visibility=view==="spectrum"?"hidden":"visible";
  byId("hint").hidden=view==="spectrum";
  for(const id of ["minus","plus","home","renderer"])byId(id).hidden=view==="spectrum";
  const mo=motion(),scale=(low:string,{bar}:typeof skinTones,high:Text)=>{const s=document.createElement("span"),i=document.createElement("i");i.style.background=bar;s.append(low,i,high);return s;};
  const lines:(string|HTMLElement)[]=[];
  if(view==="player"&&missing)lines.push("The player’s body did not load. Reload the page to see it.");
  else if(view==="player")lines.push(study.detail==="figure"?"Full figure":detailName[study.detail]+" · "+study.layer);
  else if(view==="spectrum")lines.push("dB re 1 Pa · Hz · the left of the two points");
  else{
    headScale=document.createTextNode("towards the player");airScale=view==="air"&&mo?document.createTextNode(""):undefined;
    if(airScale)lines.push(scale("Air: thinner",airTones,airScale));
    if(mo&&transport)writeScales(mo,transport.position());
    lines.push(scale(view==="air"?"Skin: away":"away",skinTones,headScale));
    if(view==="strike"&&contact)lines.push("Tip force · dashed line to peak");
    if(view==="head"&&grid)lines.push("Every third ring and spoke");
  }
  // A device may still be rendering the previous view when a new one is selected.
  let shown=false;
  const show=()=>{if(!shown&&show===caption){byId("legend").replaceChildren(...lines);shown=true;}};
  caption=show;
  if(view==="spectrum"||!scene)caption();
}

/** Name, value and, where a graph has several lines, the colour of its line. */
function facts(rows:[string,string,string?][]){
  const box=byId("metrics");
  while(box.children.length>rows.length)box.lastElementChild!.remove();
  while(box.children.length<rows.length){const d=document.createElement("div");d.append(document.createElement("dt"),document.createElement("dd"));box.append(d);}
  rows.forEach(([k,v,color=""],i)=>{const [a,b]=box.children[i]!.children as unknown as [HTMLElement,HTMLElement];a.style.color=color;if(a.textContent!==k)a.textContent=k;if(b.textContent!==v)b.textContent=v;});
}

function indentation(sole:Load):[string,string]{
  return ["Sole compression",(sole.motion[0]!+sole.motion[1]!).toFixed(2)+" mm"];
}
function airPlot(mo:Motion,sample:number,stroke:[string,string][]=[]){
  plotted=underPlot(mo,sample);
  write("plotName","Pressure just under the skin");write("plotValue",unit(mo.under(sample),"Pa"));facts(stroke);
}
function energyPlot(mo:Motion,sample:number){
  plotted=readingPlot(mo,3,"J",sample,1.2);
  const e=(k:number)=>mo.reading(2+k,sample);
  write("plotName","Energy in the surfaces");write("plotValue",unit(e(1),"J"));
  // Only the losses the solver books for this surface: a cymbal's own fading is one estimate, not booked by kind.
  const kept:[string,number][]=[["Radiated so far",e(2)],["Turned to heat in it",e(3)],["Other damping",e(4)]];
  facts([["Moving",unit(e(0),"J")],...kept.filter(([,x])=>x>0).map(([k,x]):[string,string]=>[k,unit(x,"J")])]);
}
function readout(sample:number){
  const t=transport!,found=current(sample),s=view==="set"?legible(sample,found):found,mo=s?t.take.motions.get(s.piece):motion();
  plotted=null;
  if(!mo||!s&&(view==="player"||hasStroke(piece))){surface("plot");facts([]);return;}
  if(!s){if(view==="air")airPlot(mo,sample);else energyPlot(mo,sample);return;}
  const hit=mo.impact(s.n,sample),{first,second,third,start,force:f}=hit,peak=unit(hit.peak,"N");
  const peakName=third?"Peak at any pad":second?"Peak at either pad":"Peak force";
  const delay=(p:Stroke)=>((mo.starts[p.n]!-start)*1000/RATE).toFixed(2);
  const stroke:[string,string][]=[["Arrives at",s.v.toFixed(2)+" m/s"],[peakName,peak],
    [second?"Contact span":"In contact",first.contact_ms.toFixed(2)+" ms"],
    second&&third?["After first pad",delay(second)+" / "+delay(third)+" ms"]:
    second?["Between pads",delay(second)+" ms"]:["Impulse",unit(first.impulse_ns,"N s")]];
  if(view==="strike")write("lesson",second?
    (third?"Three fingertips land in one sweep.":"Two fingertips land in succession.")+
    " The circles mark each landing. From the first contact, the arrow and graph show the strongest pad force at each instant.":
    lessonFor(view,piece,t.take.meta.gold,s.rim!==undefined));
  if(s.rim!==undefined)stroke.splice(1,0,["Shaft off the hoop",(1000*Math.max(0,s.rim)).toFixed(2)+" mm"]);
  if(view==="head"&&/^kettle/.test(piece)){
    if(typeof shape==="number")write("lesson",lessonFor(view,piece,t.take.meta.gold));
    else{
      if(measured?.stroke!==s||measured.order!==shape.order)measured={stroke:s,order:shape.order,hz:patternPeak(mo,s,shape)};
      stroke.unshift(["Motion peak",measured.hz?`${measured.hz.toFixed(1)} Hz`:"—"]);
      write("lesson","The motion peak follows this pattern along the line of the strike for a quarter second after contact. Compare two and four lobes. The sound still includes the whole drum.");
    }
  }
  if(view==="player"){
    if(study.detail==="hat"){
      plotted=readingPlot(mo,0,"N",sample);
      write("plotName","Contact between cymbals");write("plotValue",unit(mo.reading(0,sample),"N"));
      const sole=pressBoard(bearing(t.take,"hihat",sample/RATE));
      facts([["Foot on the rod",unit(sole.support,"N")],indentation(sole),["Tendon pull",unit(sole.pulls[0]![0],"N")],["Between cymbals",unit(mo.reading(0,sample),"N")]]);
      return;
    }
    const drive=rehearsal(hit),ms=(start-sample)/48,after=Math.max(0,-ms);
    const n=preparationMs+1,end=drive.end,now=ms>0?drive.at(ms):end;
    const what=s.limb==="foot"?"Beater":s.limb==="thumb"?"Thumb":s.limb==="left"?"Left hand":"Right hand";
    write("plotName",what+" · "+said(s.piece));
    write("plotValue",unit(now.speed,"m/s"));
    graph("plot",n,[{value:i=>drive.at(preparationMs-i).speed,color:"#edc28a",label:"speed"}],"m/s",
      clamp(1-ms/preparationMs,0,1),[`−${preparationMs} ms`,"Launch"]);
    plotted={from:start-preparationMs*48,count:preparationMs*48};
    const lift:[string,string]=["Travel to launch",end.travel.toFixed(1)+" mm"];
    const force:[string,string]=s.limb==="foot"?["Foot on board",unit(now.support,"N")]:
      drive.kind==="thumb"||drive.kind==="finger"||drive.kind==="pair"||drive.kind==="triple"?["Flexor pull",unit(now.pulls[drive.kind==="thumb"?0:drive.kind==="finger"?1:2]![0],"N")]:
      ["Thumb on shaft",unit(now.support,"N")];
    facts([s.limb==="foot"?indentation(now):lift,force,["Speed at launch",unit(first.v,"m/s")],
      f>0||after>0&&after<=first.contact_ms?[second?"Strongest pad force":"On the surface",unit(f,"N")]:[second?peakName:"Peak on the surface",peak]]);
  }else if(view==="wires"||view==="pedal"){
    plotted=readingPlot(mo,0,"N",sample);
    write("plotName",view==="wires"?"Force of the wires on the head":"Force between the cymbals");write("plotValue",unit(mo.reading(0,sample),"N"));
    facts(view==="pedal"?[["Foot pulls with",unit(bearing(t.take,piece,sample/RATE),"N")],...stroke.slice(0,3)]:stroke);
  }else if(view==="air"){
    airPlot(mo,sample,stroke);
  }else if(view==="energy")energyPlot(mo,sample);
  else{
    plotted=strikePlot(mo,first,sample);
    const t=third?"three fingers":second?"two fingers":s.limb==="thumb"?"thumb":tool(s.piece);
    write("plotName",t[0]!.toUpperCase()+t.slice(1)+" on "+said(s.piece));write("plotValue",unit(f,"N"));facts(stroke);
  }
}

/** The set with nobody playing yet: the tools wait in the hands. */
const atRest=(station:Station)=>(set:DrumSet,eye:Camera)=>{
  if(sticksFor!==set){sticks=new Sticks(set);sticksFor=set;}
  if(known){known=undefined;set.clearSurfaces();}
  sticks!.take(null);sticks!.station=station;sticks!.show(null,0,true);attend(set,0,eye);
};
/** The first take while its motion is still on the way: the clock, the wave and the score follow the sound. */
function overture(t:Transport){
  const sample=t.position(),there=player??scene;
  write("time",clock(sample));input("seek").value=String(Math.floor(sample));
  waveform(t,sample);score(t,sample);
  if(!t.playing||drawnAtRest!==there){
    drawnAtRest=there;
    scene?.frame({framing:vantage[featureStation()],gold:t.take.meta.gold&&featureStation(),sectioned:null,follow:undefined},false,atRest(featureStation()));
  }
  if(t.playing)invalidate();
}
let last=-1;
function paint(){
  if(live){paintLive(live);return;}
  if(practice){
    scene?.frame({framing:viewpoint[initial],gold:false,sectioned:null,follow:undefined},false,atRest(initial));
    return;
  }
  const t=transport;
  if(!t){if(ahead)overture(ahead);return;}
  let sample=t.position();
  const meta=t.take.meta;
  // A magnified stroke stops at a meaningful sample. The speed chosen before it is back then, in the menu too,
  // and Play resumes from there. Choosing a view never pauses playback.
  if(t.playing&&until!==undefined&&sample>=until){const stop=until;t.pause();looked(t);t.seek(stop);sample=t.position();}
  write("time",clock(sample));write("sample",Math.floor(sample).toLocaleString("en-US"));
  const seek=input("seek"),told=clock(sample);
  if(!seek.matches(":active"))seek.value=String(Math.floor(sample));
  if(seek.getAttribute("aria-valuetext")!==told)seek.setAttribute("aria-valuetext",told);
  waveform(t,sample);score(t,sample,picked);
  const s=current(sample);write("strike",s?`${meta.strokes.indexOf(s)+1} / ${meta.strokes.length}`:"");
  // Numbers a person reads change ten times a second; the drawing moves with the screen.
  if(!t.playing||performance.now()-last>95){
    last=performance.now();
    if(view==="spectrum"){
      // The four strongest peaks from the lowest up, each as a multiple of the lowest.
      const top=spectrum(t,sample).sort((a,b)=>b.pa-a.pa).slice(0,fades.length).sort((a,b)=>a.hz-b.hz);
      plotted=null;fadePlot(t,sample,top);
      write("plotName","How the strongest peaks fade");write("plotValue","");
      facts(top.map((p,i)=>[(p.hz/top[0]!.hz).toFixed(2)+" ×",p.hz.toFixed(1)+" Hz",fades[i]!]));
    }else readout(sample);
  }
  // Behind the spectrum nobody sees the set.
  if(view!=="spectrum")scene?.frame({framing:shot(),gold:meta.gold&&featureStation(),sectioned:view==="air"?piece:null,follow:view==="player"?track:undefined},t.playing&&!still.matches,dress);
  if(t.playing)invalidate();
}

/** Put one moment of the solve on the set. */
function dress(set:DrumSet,eye:Camera){
  const t=transport!,sample=t.position();
  const frame:Presentation={caption};
  if(sticksFor!==set){sticks=new Sticks(set);sticksFor=set;sticks.take(t.take);known=t.take;}
  if(known!==t.take){sticks!.take(t.take);known=t.take;set.clearSurfaces();}
  const enlarge=magnification();
  for(const [p,m] of t.take.motions){
    const selected=p===piece&&view==="head"?shape:-1;
    const one=typeof selected==="number"?selected:-1;
    const under=set.lower[p];
    // The short pedal stroke is larger than the vibrations. Enlarging it
    // with the drumheads would drive the upper plate through the lower one.
    const field=m.displacement(sample,p==="hihat"&&!studyingHat()?1:enlarge,one);
    if(typeof selected!=="number")field.forEach(selected.isolate);
    set.faces[p].move(field[0]!,1);if(under&&field[1])under.move(field[1],1);
    if(p==="hihat")set.seatHat(field[0]);
    const speed=m.velocity(sample,one);
    const near=p===piece&&oneDrum();
    let limit=near?m.ends(sample)[1]:m.fastest/2;
    if(typeof selected!=="number"){
      // The strongest blow in the whole piece can swamp a single pattern.
      // Report the current colour and arrow scale. Travel keeps its own gain.
      limit=0;
      for(const face of speed){
        selected.isolate(face);
        for(const v of face)limit=Math.max(limit,Math.abs(v));
      }
    }
    // Ten times a second, like the other numbers.
    if(near&&(!t.playing||performance.now()-scalesWritten>95)){scalesWritten=performance.now();writeScales(m,sample,limit);}
    const k=limit?1/limit:0;
    set.faces[p].colour(speed[0]!,k,t.playing);if(under&&speed[1])under.colour(speed[1],k,t.playing);
    if(p===piece&&view==="head"&&(arrows||grid))frame.field={face:set.faces[p],grid,speed:arrows?speed[0]:undefined,scale:k};
    if(p===piece&&view==="strike"&&contact){
      const s=current(sample);
      if(s){
        const {first,second,third,force,peak}=m.impact(s.n,sample);
        const points=second?(third?[first,second,third]:[first,second]):[first];
        frame.field={face:set.faces[p],tip:{points,fraction:peak>0?clamp(force/peak,0,1):0}};
      }
    }
    if(view==="air"&&p===piece){
      // White is the room's own pressure.
      const {air}=set.vessels[p]!;
      air.hold(m.head.air.waves,m.meridians);air.paint(m.air(sample),m.ends(sample)[0],t.playing);
    }
  }
  sticks!.show(t.take,sample,enlarge===1);
  attend(set,sample,eye);
  return frame;
}
let known:Take|LiveSet|undefined;
function attend(set:DrumSet,sample:number,eye:Camera){
  const detail=live?liveView==="player":view==="player";
  if(company||detail||live)player?.show(set,sticks!,sample,eye,detail?study:undefined);else player?.hide();
}

// --- playing the set
let live:LiveSet|undefined,touch=1,padBar:HTMLElement|undefined,desk:HTMLElement|undefined;
const volumeSetting=()=>(input("volume").valueAsNumber/100)**1.6;
let volume=volumeSetting(),muted=false;
const liveLevel=()=>muted?0:1.6*volume;
let stroke:Articulation="single",rollSpeed=12,midiWanted:boolean|undefined;
type Capture={tone:Tone;pressure:Float32Array;gold:boolean;atmosphere:Atmosphere;hit:Hit;wholeHand:boolean;above:boolean;wire?:number;setting?:number;tension?:number;pull?:readonly [number,number];dials?:readonly [number,number];load:number|undefined;rate:number};
const kHz=(hz:number)=>`${hz/1000} kHz`;
const samples=new Map<Piece,Capture[]>();
const repeatable=new Map<Station,Hit>();
// Compare the same piece on the same spatial grid, even after a station change.
const kitTrials=new Map<string,Capture[]>();
let fastCymbals=false;
const struck=new Map<string,number>();
/** What holds the second limb down: the key, or the fingers and the mouse by their number. */
const holding=new Set<string|number>();
/** The keys and pointers that a stroke, a roll or a thumb hangs on now. */
const down=new Set<string>();
const viewpoint:Record<Station,Framing>={kit:"seat",timpani:"timpani",bongos:"bongos"};
const pointerId=(id:number)=>"p/"+id;
const keyId=(e:KeyboardEvent)=>"k/"+(e.code||letter(e));
function techniqueBar(l:LiveSet){
  const bar=document.createElement("div"),options=document.createElement("div"),rate=document.createElement("label");
  bar.id="technique";options.setAttribute("role","group");options.setAttribute("aria-label","Stroke pattern");
  const speed=document.createElement("input"),out=document.createElement("output");
  Object.assign(speed,{type:"range",id:"rollSpeed",min:5,max:17,step:.5,value:rollSpeed});
  out.htmlFor.add(speed.id);
  const update=()=>{rollSpeed=l.panel.rate=speed.valueAsNumber;out.value=rollSpeed+" / s";l.schedule();};
  speed.oninput=update;update();
  rate.append("Roll ",speed,out);
  const choose=(s:Articulation)=>{
    stroke=s;l.select(s);
    for(const b of options.querySelectorAll("button"))pressed(b,b.dataset.stroke===s);
    rate.hidden=s!=="roll";
  };
  for(const [s,tip] of [
    ["single","One stroke. Hold Shift with a key or a pad to accent it."],
    ["flam","A soft grace stroke leads the accent by 32 ms."],
    ["double","Two strokes from one hand, 64 ms apart."],
    ["roll","Hold to alternate hands. Release to let the last stroke ring."],
  ] as const){
    const b=document.createElement("button");b.dataset.stroke=s;b.title=tip;
    b.textContent=s[0]!.toUpperCase()+s.slice(1);b.onclick=()=>choose(s);options.append(b);
  }
  choose(stroke);
  const connect=document.createElement("button");
  connect.id="drumMidi";connect.hidden=typeof navigator.requestMIDIAccess!=="function";
  connect.onclick=()=>{midiWanted=l.linked?false:undefined;l.connect();};
  const sound=document.createElement("div");
  sound.append(button("mute"),input("volume"));
  bar.append(options,rate,sound,connect);return bar;
}

/** Sit down at one of the three stations; each solves only its own drums. */
function perform(station:Station,fill:Atmosphere=1,gold=live?.station===station&&live.gold){
  const at=document.activeElement as HTMLElement|null;
  const held=!pointed&&at&&[document.getElementById("technique"),padBar,desk].some(box=>box?.contains(at))?{id:at.id,text:at.textContent}:undefined;
  heard()?.pause();
  if(!practice)settle();
  else if(error){error="";byId("what").classList.remove("error");write("what","Choose an instrument");}
  const l:LiveSet=new LiveSet(station,()=>{if(live===l){report();preparing();}},invalidate,text=>{if(live===l)write("midi",text);},fill,gold);
  if(live){l.inherit(live);leave(true);}
  live=l;
  document.body.classList.add("live");pressed(button("perform"),true);
  if(station!=="kit"&&(liveView==="wires"||liveView==="pedal"))liveView="set";
  if(feet()&&station!=="kit")study.detail="both";
  button("perform").textContent=practice?"Stop playing":"Back to the music";
  padBar=document.createElement("div");padBar.id="pads";
  const tabs=document.createElement("div");tabs.className="stations";padBar.append(tabs);
  for(const s of Object.keys(stations) as Station[]){
    const b=document.createElement("button");b.textContent=stations[s];pressed(b,s===station);
    b.onclick=()=>{if(live?.station!==s)perform(s);else if(live.problems.size)perform(s,live.atmosphere);};tabs.append(b);
  }
  const key=(label:string,k:string,fn:(e:PointerEvent)=>void)=>{
    const b=document.createElement("button"),cap=document.createElement("kbd");
    cap.textContent=k.toUpperCase();b.append(label,cap);b.dataset.key=k;
    b.setAttribute("aria-keyshortcuts",k.toUpperCase());
    b.onpointerdown=e=>{if(e.button)return;e.preventDefault();b.setPointerCapture(e.pointerId);fn(e);};
    b.onlostpointercapture=e=>release(e.pointerId);
    // A click without a pointer: Enter or Space on the focused pad, or a screen reader.
    b.onclick=e=>{if(!e.detail)fn(e as PointerEvent);};padBar!.append(b);
  };
  for(const p of pads[station])key(p.label,p.key,e=>{
    const id=e.type==="pointerdown"?pointerId(e.pointerId):"activate";
    hit(p.key,force(e)*(e.shiftKey?1.5:1),id,e.timeStamp);
    if(id==="activate")l.release(id);
  });
  key(station==="kit"?second[station].label:"Damp", "o",e=>{if(second[station].held&&e.type==="pointerdown")hold(e.pointerId);else rest(!live!.away);});
  const label=document.createElement("label"),range=document.createElement("input");
  range.type="range";range.min=".25";range.max="1.8";range.step=".05";range.value=String(touch);range.oninput=()=>{touch=Number(range.value);};
  label.append("Stroke ",range);padBar.append(label);
  const pressure=document.createElement("label"),bear=document.createElement("input"),out=document.createElement("output");
  const top=station==="kit"?80:second[station].force;
  Object.assign(bear,{id:"handForce",type:"range",min:0,max:top,step:station==="bongos"?.1:top/100,value:station==="kit"?top:0});
  out.id="handForceOut";out.htmlFor.add(bear.id);bear.oninput=()=>l.press(bear.valueAsNumber);
  if(station==="kit"){
    const wires=document.createElement("button");
    wires.id="snareWires";wires.title="Switch the snare between two assemblies from rest. The rest of the kit keeps playing.";
    const show=()=>{wires.textContent=l.panel.wires?"Snare wires on":"Snare wires off";pressed(wires,l.panel.wires);};
    wires.onclick=()=>{l.wires(!l.panel.wires);input("wirePull").disabled=!l.panel.wires;show();};
    show();padBar.append(wires);
    const speed=document.createElement("button");
    speed.id="fastCymbals";speed.textContent="Faster cymbals";
    speed.title="Restart just the hi-hat and ride with less to solve: the hi-hat on a coarser grid, the ride without its waves above 9 kHz. Their tone changes.";
    const choose=(on:boolean)=>{l.fastCymbals=fastCymbals=on;pressed(speed,on);};
    speed.onclick=()=>choose(!l.fastCymbals);
    choose(fastCymbals);padBar.append(speed);
    const solid=document.createElement("button");
    solid.id="goldKit";solid.textContent="14K gold";pressed(solid,l.gold);
    solid.title="Change the heads, snare wires and cymbals together. Keep the same dimensions, and tune the heavier heads to the same notes at the lugs.";
    solid.hidden=!l.canCast;
    solid.onclick=()=>perform(station,1,!l.gold);
    padBar.append(solid);
  }else{
    const label=document.createElement("label"),target=document.createElement("select");
    target.id="dampHead";
    const kettles=station==="timpani";
    if(!kettles){
      const sweep=document.createElement("button");
      sweep.id="bongoSweep";sweep.textContent="Three fingers";sweep.hidden=true;
      sweep.title="Strike both bongos with three fingertips instead of one. The thumb and two-finger pads stay the same.";
      sweep.onclick=()=>l.toggleSweep();
      padBar.append(sweep);
    }
    for(const [key,text] of [["both","Both drums"],["left",kettles?"Left kettle":"Macho"],["right",kettles?"Right kettle":"Hembra"]] as const){
      const option=new Option(text,key);
      target.add(option);
    }
    target.value=l.panel.damping;
    // After a pointer choice the next A, D or O should play immediately.
    // Keep keyboard focus for someone stepping through the list with arrows.
    let point=false;
    target.onpointerdown=()=>{point=true;};
    target.onkeydown=()=>{point=false;};
    target.onchange=()=>{
      l.damp(target.value==="left"?"left":target.value==="right"?"right":"both");
      if(point)target.blur();
    };
    label.append("Damp ",target);padBar.append(label);
    const ear=document.createElement("button");
    ear.id="fromAbove";ear.textContent="Listen from above";
    ear.title="Hear each drum from straight above the middle of its head, as far away as before. Strike the same place again and compare. Both drums restart.";
    pressed(ear,l.above);
    ear.onclick=()=>{l.above=!l.above;pressed(ear,l.above);};
    padBar.append(ear);
    if(!kettles){
      const hand=document.createElement("button");
      hand.id="wholeHand";hand.textContent="Damp with whole hand";
      hand.title="Four fingers and the edge of the palm rest on the head. Switch it off to leave only the thumb on the small drum and two fingers on the large one, keep the same pressure and strike again. Both drums restart.";
      pressed(hand,l.wholeHand);
      hand.onclick=()=>{l.wholeHand=!l.wholeHand;pressed(hand,l.wholeHand);};
      padBar.append(hand);
    }
  }
  pressure.append(station==="kit"?"Foot pressure ":"Steady hand pressure ",bear,out);padBar.append(pressure);
  desk=document.createElement("div");desk.id="desk";
  const mine=document.createElement("div"),title=document.createElement("h3"),note=document.createElement("p"),midi=document.createElement("p");
  mine.className="small";mine.textContent="Your turn";title.textContent=stations[station]+(gold?(station==="kit"?" · 14K gold":" · 14K gold heads"):"");note.id="ready";midi.id="midi";
  midi.textContent="MIDI 1.0 and MPE · all inputs";
  const guide=document.createElement("details"),summary=document.createElement("summary"),tips=document.createElement("p");
  summary.textContent="Touch, pedals and MIDI";
  tips.textContent=(station==="kit"?"General MIDI plays the kit. Try 49 for the crash and 55 for the smaller splash. CC 4 moves the pedal. O opens or closes the hi-hat. The kick pedal strikes just above centre.":
    (station==="bongos"?"Try 60 and 61 for the two drums. Hold A or 62 to leave the thumb on the macho, then tap S or 64 with two fingertips 2 ms apart.":"A and D play their own kettles. Neighbouring notes alternate drums.")+
    " Press harder after a strike to rest a hand on that head. Choose a drum or both under Damp. Hold O for a touch or use Hand pressure to keep the hand there."+
    (station==="timpani"?" The thumb and index keep the mallet. The other three fingers settle on the head under 5 N. Try damping A while playing D.":"")+` This set plays ${levels[station]} times louder than the drum kit, all its drums alike.`)+
    " Shift accents a stroke. Select Roll and hold a key or pad. A flam leads with a soft grace stroke. A double uses one hand twice. CC 92 sets the roll speed, CC 68 selects doubles, sustain holds a roll, and CC 74 moves from centre to edge. Bend moves around the head. The head moves at true scale. Orange marks motion outwards, blue inwards. The peak in newtons comes from the contact solve.";
  guide.append(summary,tips);
  if(station==="kit"){const note=document.createElement("p");note.id="lowerMotion";guide.append(note);}
  if(station==="bongos"){const note=document.createElement("p");note.id="handModels";guide.append(note);}
  const pose=document.createElement("div"),played=document.createElement("output");
  pose.id="liveView";bodyTools(pose,station,true);played.id="liveStroke";played.setAttribute("aria-live","off");
  const contact=document.createElement("output");contact.id="bearing";contact.setAttribute("aria-live","off");
  desk.append(mine,title,note,midi,pose,played,contact,guide);
  if(station!=="bongos")desk.append(tuningControls(l));
  if(station==="kit")desk.append(kitTuning(l));
  hear(station,l);
  if(station!=="kit")atmosphere(station,l,padBar);
  desk.append(timing(l),compared(station));
  byId("workspace").before(techniqueBar(l));byId("workspace").after(padBar);byId("panel").append(desk);
  view="set";tools();preparing();cover();
  if(held)(held.id?document.getElementById(held.id):[...document.querySelectorAll<HTMLElement>("#technique button,#pads button,#desk button")]
    .find(b=>b.textContent===held.text))?.focus({preventScroll:true});
  void l.start(liveLevel()).then(preparing).catch(e=>{if(live===l){fail(e);leave();}});
  if(midiWanted!==false)l.autoConnect();
}
const timingTitle=(station:Station)=>station==="kit"?"Solver rates and device speed":"Can this device keep up?";
/** Describe the running workers, including time lost after the samples leave them. */
function timing(l:LiveSet){
  const box=document.createElement("details"),title=document.createElement("summary");
  const note=document.createElement("p"),table=document.createElement("table");
  box.id="timing";title.textContent=timingTitle(l.station);
  note.textContent="At 1× the solver takes one second to produce a second of sound. Higher is faster. Lost sound counts audio that arrived late or was skipped since each piece started."+
    (l.station==="kit"?" Faster cymbals uses fewer grid points on the hi-hat at either rate, and leaves out the ride’s waves above 9 kHz.":"");
  table.innerHTML="<tr><th>Piece<th>Solve rate<th>Lost sound</tr>";
  const rows=l.timing().map(({piece})=>{
    const row=table.insertRow();
    row.insertCell().textContent=liveNames[piece];
    return {rate:row.insertCell(),lost:row.insertCell()};
  });
  const refresh=()=>l.timing().forEach(({rate,lostMs},i)=>{
    const row=rows[i]!;
    const speed=rate===undefined?"—":rate.toFixed(2)+"×";
    const missed=lostMs===undefined?"—":lostMs===0?"0 ms":lostMs<.1?"<0.1 ms":lostMs.toFixed(1)+" ms";
    if(row.rate.textContent!==speed)row.rate.textContent=speed;
    if(row.lost.textContent!==missed)row.lost.textContent=missed;
  });
  box.ontoggle=()=>{l.onTiming=box.open?refresh:undefined;if(box.open)refresh();};
  box.append(title);
  if(l.station==="kit"){
    const advice=document.createElement("p"),rates=document.createElement("div");
    advice.textContent="The snare starts at 16 kHz and the hi-hat at 24 kHz. Raise either minimum and strike again to compare on the same grid. Only those pieces restart. The ride always takes the 48 kHz its short waves need. Turn either off if you hear gaps.";
    rates.className="bodyTools";
    for(const [group,name,piece] of [["snare","Snare","snare"],["cymbals","Hi-hat","hihat"]] as const){
      const b=document.createElement("button");
      b.id=group+"48";b.textContent=name+" · 48 kHz";
      const show=()=>pressed(b,l.minimumRate(piece)===48000);
      b.onclick=()=>{l.toggleRate(group);show();};
      show();rates.append(b);
    }
    box.append(advice,rates);
  }
  box.append(note,table);
  const display=document.createElement("button"),help=document.createElement("p");
  const show=()=>{
    display.hidden=help.hidden=!scene?.canSwitch;
    display.textContent=scene?.studio?"Use WebGL 2":"Return to Studio";
    help.textContent=scene?.studio?"If you hear gaps above 1×, try WebGL 2. It can draw the same instruments faster.":"WebGL 2 is on. Switch back to Studio for richer lighting.";
  };
  display.onclick=async()=>{
    display.disabled=true;
    try{
      if(!scene||!await scene.switchView()){help.textContent="Let the picture finish moving, then try again.";return;}
      write("renderer",scene.canvas.dataset.renderer!);show();
    }catch{help.textContent="WebGL 2 is unavailable here. Studio is still in use.";}
    finally{display.disabled=false;}
  };
  box.addEventListener("toggle",show);show();box.append(help,display);
  return box;
}
/** What playing in real time costs: the same stroke solved both ways, for each piece of the station. */
function compared(station:Station){
  const box=document.createElement("details"),title=document.createElement("summary"),text=document.createElement("p"),table=document.createElement("table");
  box.id="comparison";title.textContent="How much does the live grid change the sound?";
  text.textContent="These reference figures come from an earlier solver build. For your own settings, strike a drum and choose “Compare the same strike”. One stroke was solved for 0.4 seconds (the ride for 0.1) on the standard live grid and on a finer grid"+(station==="kit"?", using film, steel and bronze with Faster cymbals off and the ride’s fuller model, the snare wires on and the hi-hat open.":", using plastic heads in ordinary air.")+
    " Positive values mean louder or higher on the live grid. Peak shows how far the strongest nearby tone shifted (100 cents per semitone). Bands are octave centres within 4 dB. Bands more than 40 dB below the loudest are left out.";
  table.innerHTML="<tr><th>Piece<th>Level<br>dB<th>Peak<br>cents<th>Bands<br>Hz</tr>";
  const signed=(n:number,digits=0)=>(n>0?"+":n<0?"−":"")+Math.abs(n).toFixed(digits);
  for(const c of closeness(station)){
    const row=table.insertRow();
    row.insertCell().textContent=liveNames[c.piece];
    row.insertCell().textContent=signed(c.levelDb,1);
    row.insertCell().textContent=signed(c.cents);
    row.insertCell().textContent=matchedBands(c.bandsDb);
  }
  box.append(title,text,table);
  return box;
}
const wireLabel=(pull:number)=>pull?"wires at "+pull.toFixed(1)+" N":"wires off";
const pullLabel=(pair?:readonly [number,number])=>pair?` · ${Math.round(pair[0])} / ${Math.round(pair[1])} N/m`:"";
let tuneDrum:Drum="tom-12";
function kitTuning(l:LiveSet){
  const box=document.createElement("details"),title=document.createElement("summary"),note=document.createElement("p");
  box.id="kitTuning";box.hidden=true;title.textContent="Tune the two heads";
  note.textContent="The starting tensions give the notes at the lugs that a session drummer published for drums of these sizes. Change one head and strike again. Only this drum starts over. Tensions are shown in struck / opposite order.";
  const drum=document.createElement("select"),reset=document.createElement("button");
  drum.id="tuneDrum";drum.setAttribute("aria-label","Drum to tune");
  for(const p of ["kick","snare","tom-12","tom-14"] as const)drum.add(new Option(liveNames[p],p));
  drum.value=tuneDrum;reset.type="button";reset.textContent="Restore both";
  box.append(title,note,drum,reset);
  const controls=(["Struck head","Opposite head"] as const).map((name,i)=>{
    const line=document.createElement("label"),slider=document.createElement("input"),out=document.createElement("output");
    Object.assign(slider,{id:"tuneHead"+i,type:"range",min:50,max:200,step:1});
    slider.setAttribute("aria-label",name+" tension");out.htmlFor.add(slider.id);
    const show=()=>{
      const n=slider.valueAsNumber;
      const tension=l.tensions(tuneDrum,i===0?[n,100]:[100,n])![i]!;
      out.textContent=`${slider.value}% · ${Math.round(tension)} N/m`;
      slider.setAttribute("aria-valuetext",out.textContent);
    };
    slider.oninput=show;
    slider.onchange=()=>l.tuneHeads(tuneDrum,controls[0]!.slider.valueAsNumber,controls[1]!.slider.valueAsNumber);
    line.append(name,slider,out);box.append(line);return {slider,show};
  });
  const show=()=>controls.forEach(({slider,show},i)=>{
    slider.value=String(l.dials(tuneDrum)[i]);show();
  });
  let pointing=false;
  drum.onpointerdown=()=>{pointing=true;};drum.onkeydown=()=>{pointing=false;};
  drum.onchange=()=>{tuneDrum=drum.value as Drum;show();if(pointing)drum.blur();};
  reset.onclick=()=>{l.tuneHeads(tuneDrum,100,100);show();};
  show();return box;
}
/** A new equilibrium for the chosen drum only. */
function tuningControls(l:LiveSet){
  const box=document.createElement("details"),title=document.createElement("summary"),note=document.createElement("p");
  box.id="tuning";
  if(l.station==="kit"){
    title.textContent="Adjust the snare wires";
    note.textContent="The strainer pulls the twenty wires taut, and that pull presses them against the lower head. Each wire starts at 5 N. Each change restarts the snare. Try the same stroke twice. Near the rim, a harder pull makes the sound brighter. Nearer the middle this playable snare hardly shows it: a finer grid gives 2 to 3 dB there between 3 and 8 N.";
    const label=document.createElement("label"),slider=document.createElement("input"),out=document.createElement("output");
    Object.assign(slider,{id:"wirePull",type:"range",min:strainer.min,max:strainer.max,step:.5,value:l.wireSetting,disabled:!l.panel.wires});
    slider.setAttribute("aria-label","Pull on each snare wire");
    out.htmlFor.add(slider.id);
    const show=()=>{out.textContent=wireLabel(slider.valueAsNumber);slider.setAttribute("aria-valuetext",out.textContent);};
    slider.oninput=show;slider.onchange=()=>{show();l.wirePull=slider.valueAsNumber;};
    label.append("Pull on each wire",slider,out);box.append(title,note,label);show();
    return box;
  }
  title.textContent="Tune the kettles";
  note.textContent="Change the pull on either head, then strike again. Only that kettle starts over. The sliders run between the two tensions for this material. The graph shows the pitches that result.";
  box.append(title,note);
  for(const p of ["kettle-low","kettle-high"] as const){
    const label=document.createElement("label"),slider=document.createElement("input"),out=document.createElement("output");
    Object.assign(slider,{id:"tune-"+p,type:"range",min:0,max:100,step:1,value:l.setting(p)});
    slider.setAttribute("aria-label",liveNames[p]+" tension");
    out.htmlFor.add(slider.id);
    const show=()=>{
      out.textContent=l.range.tension(slider.valueAsNumber)+" N/m";
      slider.setAttribute("aria-valuetext",out.textContent);
    };
    slider.oninput=show;slider.onchange=()=>{show();l.tune(p,slider.valueAsNumber);};
    label.append(liveNames[p],slider,out);box.append(label);show();
  }
  return box;
}
/** The gas in and around the vessels is the visitor's to thin or thicken. Another gas is another solve from rest. */
function atmosphere(station:Station,l:LiveSet,bar:HTMLElement){
  const metal=document.createElement("button");
  metal.id="goldHeads";metal.textContent="14K gold heads";pressed(metal,l.gold);
  metal.title="Switch both heads between plastic and 14K gold. The drums start again at rest.";
  metal.onclick=()=>perform(station,l.atmosphere,!l.gold);bar.append(metal);
  if(station==="timpani"){
    const change=document.createElement("button"),medium=document.createElement("p");
    const helium=l.atmosphere==="helium";
    change.id="helium";change.textContent=helium?"Back to air · 1 atm":"Try helium · 1 atm";
    change.onclick=()=>perform(station,helium?1:"helium");
    medium.id="medium";bar.append(change);desk!.append(medium);
  }
  if(l.atmosphere==="helium")return;
  const label=document.createElement("label"),range=document.createElement("input"),out=document.createElement("output"),say=()=>{out.textContent=`${airs[Number(range.value)]} atm`;range.setAttribute("aria-valuetext",out.textContent);};
  range.type="range";range.min="0";range.max=String(airs.length-1);range.step="1";range.value=String(airs.indexOf(l.atmosphere));range.id="airPressure";range.setAttribute("aria-label","Air pressure");
  range.oninput=say;range.onchange=()=>perform(station,airs[Number(range.value)]);say();
  label.append("Air pressure ",range,out);bar.append(label);
}
/** Use the same completed capture as Replay. The player can step through
 * the impact without slowing the actual instrument or moving its clock. */
function inspectImpact(){
  const box=document.createElement("details"),title=document.createElement("summary");
  const canvas=document.createElement("canvas"),note=document.createElement("p");
  const bar=document.createElement("div"),play=document.createElement("button"),step=document.createElement("input");
  box.id="impact";box.hidden=true;canvas.width=640;canvas.height=352;
  canvas.setAttribute("aria-label","Surface velocity at each node, peak contact force and kinetic energy over time");
  play.type="button";step.type="range";step.min="0";step.setAttribute("aria-label","Time after the strike");
  bar.append(play,step);box.append(title,canvas,bar,note);
  let timer:number|undefined;
  const pause=()=>{clearInterval(timer);timer=undefined;play.textContent="Slow motion";};
  function show(hit:Hit,impact?:Impact){
    pause();box.hidden=!impact;
    if(!impact)return;
    const {count,stepMs}=impact.burst,{draw,peak}=impactPlot(canvas,impact,hit);
    title.textContent=`${liveNames[hit.piece]} · the first ${count*stepMs} ms`;
    note.textContent=`White rings mark the strikes. Orange moves out, blue moves in. Each bar shows peak force over ${stepMs} ms. The line tracks the struck instrument’s kinetic energy at each interval’s end, excluding the striker. Slow motion stretches time 400 times.`;
    let fresh=true;
    const frame=(k:number)=>{
      step.valueAsNumber=k;
      if(box.open)step.setAttribute("aria-valuetext",draw(k));
    };
    box.ontoggle=()=>{if(box.open)frame(step.valueAsNumber);else pause();};
    step.max=String(count-1);step.oninput=()=>{pause();fresh=false;frame(step.valueAsNumber);};
    play.onclick=()=>{
      if(timer!==undefined){pause();return;}
      if(fresh||step.valueAsNumber===count-1)frame(0);
      fresh=false;
      play.textContent="Pause";
      timer=window.setInterval(()=>{
        if(!box.isConnected||!box.open){pause();return;}
        frame(step.valueAsNumber+1);
        if(step.valueAsNumber===count-1)pause();
      },400*stepMs);
    };
    frame(peak);
  }
  return {box,show};
}
/** Pressure measured at the same receiver for both trials. */
function bandTable(rows:[string,Float32Array][]){
  const table=document.createElement("table");
  table.className="bands";
  table.innerHTML="<caption>First 250 ms · share of power above 30 Hz</caption><thead><tr><th>Stroke<th>Centre<th>&gt;1 kHz<th>&gt;4 kHz</thead>";
  const body=table.createTBody(),percent=(x:number)=>x<.05?"<0.05%":x.toFixed(1)+"%";
  for(const [label,pressure] of rows){
    const b=brightness(pressure);
    if(!b)continue;
    const row=body.insertRow();
    for(const value of [label,Math.round(b.centroid)+" Hz",percent(b.above1),percent(b.above4)])
      row.insertCell().textContent=value;
  }
  return table;
}
/** Repeat one impact from rest, without earlier ringing or live playback gaps. */
function gridTrial(l:LiveSet,listen:(label:string,samples:Float32Array)=>HTMLButtonElement){
  const box=document.createElement("details"),title=document.createElement("summary"),note=document.createElement("p");
  const action=document.createElement("button"),status=document.createElement("p"),result=document.createElement("div");
  box.id="gridTrial";box.hidden=true;title.textContent="Compare the same strike";
  status.role="status";action.type="button";
  const pedal=document.createElement("label"),keep=document.createElement("input");
  keep.type="checkbox";
  const choice=document.createElement("select");
  choice.setAttribute("aria-label","What to compare");
  box.append(title,choice,pedal,note,action,status,result);
  let worker:Worker|undefined,timer=0,preferred="",shown:Piece|undefined;
  function stop(message:string){
    if(worker){worker.onmessage=worker.onerror=null;worker.terminate();worker=undefined;}
    clearTimeout(timer);status.textContent=message;action.textContent="Solve both";
  }
  function clear(){box.hidden=true;stop("");result.replaceChildren();}
  l.clearTrial=p=>{if(p===undefined||p===shown)clear();};
  l.stopGrid=()=>{if(worker)stop("Stopped.");};
  function show(hit:Hit,load:number|undefined){
    clear();box.hidden=false;
    const {piece}=hit;shown=piece;
    const options=l.trials(piece);
    choice.replaceChildren(...options.map(o=>new Option(o.title,o.mode)));
    if(options.some(o=>o.mode===preferred))choice.value=preferred;
    choice.hidden=options.length===1;
    const selected=()=>options[choice.selectedIndex]!,allowed=()=>selected().minutes??2;
    const hat=piece==="hihat",hand=l.station!=="kit",held=load??0;
    keep.checked=held>0;
    pedal.hidden=!keep.checked;
    pedal.replaceChildren(keep,` Keep the ${hand?"hand":"pedal"} at ${unit(held,"N")}`);
    const name=piece==="snare"?"Snare · "+wireLabel(l.wirePull):liveNames[piece];
    const pull=l.setting(piece);
    const medium=l.station==="kit"?(l.gold?" · 14K gold":"")+(l.canTune?pullLabel(l.tensions(piece)):""):` · ${l.gold?"14K gold":"plastic"} · ${l.atmosphere==="helium"?"helium":l.atmosphere+" atm air"}`+(pull===undefined?"":` · ${l.range.tension(pull)} N/m`);
    const describe=()=>{
      stop("");result.replaceChildren();
      const start=hat?(keep.checked?"Both pairs settle under that load before the strike.":
        load===undefined?"The pedal moved, so both pairs start open.":"Both pairs start open."):
        !hand?"Both start at rest.":keep.checked?"Both heads take the same hand pressure before the strike.":
        load===undefined?"The hand moved, so both start free.":"Both start without hand pressure.";
      note.textContent=`${name}${medium} · ${impactSpeed(hit)}. ${start} ${selected().note} Allow up to ${allowed()} minutes. A new stroke stops the test.`;
    };
    choice.onchange=()=>{preferred=choice.value;describe();};
    keep.onchange=describe;describe();
    action.onclick=()=>{
      if(worker){stop("Stopped.");return;}
      l.clearPhrase?.();
      const trial=selected();
      try{worker=l.compare(hit,keep.checked?held:0,trial);}catch(e){stop(String(e));return;}
      result.replaceChildren();action.textContent="Stop comparison";status.textContent="Starting…";
      const minutes=allowed();
      timer=window.setTimeout(()=>stop(`Stopped after ${minutes} minutes on this device.`),60000*minutes);
      worker.onerror=e=>stop(e.message||"Could not start the comparison.");
      worker.onmessage=({data:m})=>{
        const label=trial.labels[m.grid];
        if(m.type==="building")status.textContent=`Preparing · ${label}…`;
        if(m.type==="solving")status.textContent=`Solving · ${label} · ${Math.round(m.at/240)}%`;
        if(m.type==="error")stop(m.message);
        if(m.type!=="trial")return;
        const [a,b]=m.results as [GridStrike,GridStrike];
        const [first,other]=trial.mode==="clock"?[kHz(a.rate),kHz(b.rate)]:trial.labels;
        const summary=(g:GridStrike)=>`${g.points} points · ${g.rate/1000} kHz · ${g.peak.toFixed(1)} N peak`;
        const energy=(g:GridStrike)=>g.samples.reduce((sum,x)=>sum+x*x,0);
        const delta=Math.round(100*Math.log10(energy(b)/energy(a)))/10+0; // + 0: never "-0.0"
        stop(Number.isFinite(delta)?`${other} vs ${first} · ${delta>0?"+":""}${delta.toFixed(1)} dB over the first half second at the same gain.`:"No level ratio for a silent stroke.");
        const sizes=document.createElement("p"),buttons=document.createElement("div");
        sizes.append(`${first} · ${summary(a)}`,document.createElement("br"),`${other} · ${summary(b)}`);
        buttons.className="bodyTools replays";
        buttons.append(listen(first,a.samples),listen(other,b.samples));
        result.append(sizes,bandTable([[first,a.samples],[other,b.samples]]),buttons);
      };
    };
  }
  return {box,show};
}
/** A fresh solve of the player's commands, outside the live deadline. */
function together(l:LiveSet,listen:(label:string,samples:Float32Array)=>HTMLButtonElement){
  const box=document.createElement("details"),title=document.createElement("summary");
  const note=document.createElement("p"),status=document.createElement("p"),bar=document.createElement("div");
  const action=document.createElement("button");
  box.id="kitReplay";title.textContent="Hear your last strokes together";
  const changes=l.station==="kit"?"The hi-hat follows your foot, even when you play just the pedal.":
    "The heads take the last half second of hand pressure before the first strike, then follow your playing.";
  note.textContent=`Hear up to 24 strikes from the last two seconds of playing on this setup. ${changes} Earlier ringing is left out. Listen through half a second of decay. A new strike stops the calculation.`;
  bar.className="bodyTools replays";status.role="status";
  const idle="Solve last strokes";action.textContent=idle;
  const compare=document.createElement("button");
  compare.type="button";
  const finer=document.createElement("button");
  finer.textContent="Solve on finer grids";finer.type="button";
  bar.append(action);box.append(title,note,bar,status);
  let worker:Worker|undefined,timer=0;
  function stop(message:string){
    if(worker){worker.onmessage=worker.onerror=null;worker.terminate();worker=undefined;}
    clearTimeout(timer);action.textContent=idle;finer.disabled=compare.disabled=false;status.textContent=message;
  }
  l.clearPhrase=()=>{
    if(worker||bar.childElementCount>1||status.textContent){
      stop("");bar.replaceChildren(action);finer.onclick=compare.onclick=null;box.replaceChildren(title,note,bar,status);
    }
  };
  function solve(take:ReturnType<LiveSet["phrase"]>,baseline?:Float32Array,refine=false){
    try{
      const trial=take.trial;
      worker=l.solvePhrase(refine?take.finer:baseline&&trial?trial.request:take.live);
      action.textContent="Stop";finer.disabled=compare.disabled=true;status.textContent="Starting…";
      timer=window.setTimeout(()=>stop("Stopped after two minutes on this device."),120000);
      worker.onerror=e=>stop(e.message||"Could not solve these strokes.");
      worker.onmessage=({data:m})=>{
        if(m.type==="solving")status.textContent="Solving "+liveNames[m.piece==="snare-off"?"snare":m.piece as Piece]+"…";
        if(m.type==="error")stop(m.message);
        if(m.type==="phrase"){
          const count=take.count?`${take.count} ${take.count===1?"strike":"strikes"}`:"Pedal only";
          if(!baseline){
            const rate=trial?` Hi-hat set to ${kHz(trial.from)}. Compare ${kHz(trial.to)} on the same grids.`:"";
            stop(`${count} · live grids · 48 kHz.${rate} Finer grids also restore the full clock and air settings. Allow up to two minutes.`);
            bar.append(listen(trial?kHz(trial.from)+" solve":"live grids",m.samples));
            if(trial){
              compare.textContent=trial.to===48000?"Double the cymbal rate":"Compare cymbals at 24 kHz";
              bar.append(compare);compare.onclick=()=>solve(take,m.samples);
            }
            bar.append(finer);finer.onclick=()=>solve(take,m.samples,true);
          }else{
            const rates=refine?undefined:trial;
            const change=rates?`Hi-hat set to ${kHz(rates.to)}.`:"Finer grids, same inputs.";
            stop(`${count} · ${change} Both versions play at 48 kHz.`);
            const button=refine?finer:compare;
            button.onclick=null;bar.replaceChild(listen(rates?kHz(rates.to)+" solve":"finer grids",m.samples),button);
            const at=refine&&take.count?0:trial?.at??0;
            const bands=bandTable([[rates?kHz(rates.from):"Live",baseline.subarray(at)],[rates?kHz(rates.to):"Finer",m.samples.subarray(at)]]);
            const interval=!take.count?"250 ms from the last pedal move":refine?"first 250 ms on each grid":"250 ms from the first pedal move or hi-hat strike";
            bands.caption!.textContent=`Mix · ${interval} · power above 30 Hz`;
            box.append(bands);
          }
        }
      };
    }catch(e){stop(String(e));}
  }
  action.onclick=()=>{
    if(worker){stop("Stopped.");return;}
    l.clearPhrase?.();l.stopGrid?.();
    try{solve(l.phrase());}catch(e){stop(String(e));}
  };
  return box;
}
/** The tones of the latest stroke, from its first half second. */
function hear(station:Station,l:LiveSet){
  const canvas=document.createElement("canvas"),text=document.createElement("p");
  canvas.id="tone";canvas.hidden=true;canvas.setAttribute("aria-label","Spectrum of the latest stroke");
  // Turned on its side, a phone gives the graph another width.
  let drawn=()=>{};
  new ResizeObserver(()=>drawn()).observe(canvas);
  text.textContent=l.gold&&station==="kit"?"The heads, snare wires and cymbals are 14K gold. They keep the same thickness, and the heads are tuned to the same notes at the lugs. The shells, stands and sticks stay as they were. Strike the same point on both kits to compare."
    :l.gold?"The gold heads have the same thickness as the plastic ones. They weigh nearly ten times as much and are tuned tighter. Strike the same drum on both materials to compare."
    :station==="kit"?"Strike the snare with S. Switch off the wires and strike again to compare the first half second of each sound."
    :station==="timpani"?"The head has to move the gas inside and around the kettle. Strike the same drum in air and in helium to see how its pitches change. Then listen from straight above the drum: the note goes, and a thud is left."
    :"A film carries the air it moves. Strike, change the air pressure, strike again, and watch the tones shift against each other. Heard from straight above, the drum loses most of its second tone.";
  const review=document.createElement("div");
  review.className="bodyTools replays";review.id="replayStrike";
  const listen=(label:string,pressure:Float32Array)=>{
    const b=document.createElement("button");b.type="button";
    b.textContent=`Replay ${label} · ${(pressure.length/RATE).toFixed(2)} s`;
    b.title="Hear the entire solved stroke at the current volume.";
    pressed(b,false);
    b.onclick=()=>{
      l.replay(pressure,()=>pressed(b,false));
      pressed(b,true);
    };
    return b;
  };
  const impact=inspectImpact(),again=document.createElement("button");
  again.type="button";again.id="repeatStroke";
  again.title="Strike the same point at the same speed using the current instrument and pressure.";
  const offer=(hit?:Hit,match=false)=>{
    again.hidden=!hit;
    if(!hit)return;
    repeatable.set(station,hit);
    again.disabled=!l.has(hit.piece);
    again.textContent=`${match?"Match earlier strike":"Strike again"} · ${liveNames[hit.piece]} · ${impactSpeed(hit)}`;
    again.onclick=()=>l.again(hit);
  };
  offer(repeatable.get(station));
  const bands=document.createElement("div"),trial=gridTrial(l,listen);
  desk!.append(again,impact.box,canvas,text,bands,review,trial.box);
  desk!.append(together(l,listen));
  bands.hidden=true;
  l.heard=(hit,pressure,load,snapshot)=>{
    const p=hit.piece,show=l.latest===hit;
    if(show){impact.show(hit,snapshot);offer(hit);trial.show(hit,load);}
    const plate=!hollow(p),hat=p==="hihat";
    const tone=plate?toneOf(pressure,200,16000,240,RATE,false):
      station==="timpani"?toneOf(pressure,70,700):station==="kit"?toneOf(pressure,30,800):toneOf(pressure,150,3000);
    const wire=p==="snare"?l.wirePull:undefined;
    // A late result is still a valid reference for its own instrument.
    const setting=l.setting(p),tension=setting===undefined?undefined:l.range.tension(setting);
    const pull=l.canTune?l.tensions(p):undefined,dials=pull&&hasHeads(p)?l.dials(p):undefined;
    const rate=l.solverRate(p);
    const now={tone,pressure,gold:l.gold,atmosphere:l.atmosphere,hit,wholeHand:l.wholeHand,above:l.above,load,setting,tension,wire,pull,dials,rate};
    let before:Capture|undefined;
    if(station!=="kit"){
      const past=samples.get(p)??[];
      // A release during the take must not displace a steady reference.
      if(load!==undefined)before=compareHeads(past,now);
      samples.set(p,past);
    }else{
      const key=p+":"+l.spacing(p),past=kitTrials.get(key)??[];
      before=compareLoads(past,now,t=>t.wire??t.load,t=>t.gold,t=>t.dials,t=>t.rate);
      kitTrials.set(key,past);
    }
    if(!show)return;
    const reason=before&&mismatch(before,now,hat?"pedal":"assembly");
    if(reason&&before){
      if(hat||before.load!==undefined&&before.load===load)offer(before.hit,true);
      before=undefined;
    }
    canvas.hidden=false;
    drawn=()=>drawTone(canvas,tone,before?.tone);
    const root=tone.peaks[0],heads=before&&before.gold!==l.gold;
    const alloys=heads&&station==="kit";
    const material=(gold:boolean)=>gold?"14K gold":plate?"bronze":wire?"film and steel":"film";
    const tuned=before&&before.setting!==setting;
    const handChanged=before&&before.wholeHand!==l.wholeHand;
    const moved=station!=="kit"&&before&&before.above!==l.above,ear=(above:boolean)=>above?"straight above":"in front";
    const damper=(whole:boolean)=>whole?"whole hand":p==="bongo-macho"?"thumb":"two fingers";
    const changed=dials&&before?.dials?(dials[0]!==before.dials[0]?0:dials[1]!==before.dials[1]?1:undefined):undefined;
    const dial=(pair:readonly [number,number])=>Math.round(pair[changed!])+" N/m";
    drawn();
    const rateChange=station==="kit"&&before&&before.rate!==rate?before:undefined;
    const label=rateChange?kHz(rate):moved?ear(l.above):handChanged?damper(l.wholeHand):changed!==undefined?dial(pull!):alloys?material(l.gold):hat?(load===undefined?"moving":unit(load,"N")):wire!==undefined?wireLabel(wire):station==="kit"?"strike":tuned?`${tension} N/m`:heads?(l.gold?"14K gold":"plastic"):
      l.atmosphere==="helium"?"helium":`${l.atmosphere} atm`;
    review.replaceChildren(listen(label,pressure));
    const otherWires=wireLabel(before?.wire??0);
    const otherGas=before?.atmosphere==="helium"?"helium":before?.atmosphere===1?"1 atm air":`${before?.atmosphere} atm air`;
    const other=rateChange?kHz(rateChange.rate):moved?ear(!l.above):handChanged?damper(!l.wholeHand):changed!==undefined?dial(before!.pull!):alloys?material(!l.gold):hat&&before?unit(before.load!,"N"):p==="snare"?otherWires:tuned?`${before!.tension} N/m`:heads?(before?.gold?"14K gold":"plastic"):otherGas;
    if(before)review.append(listen(other,before.pressure));
    bands.hidden=!plate&&p!=="snare";
    if(!bands.hidden)bands.replaceChildren(bandTable(before?[[label,pressure],[other,before.pressure]]:[[label,pressure]]));
    const clockNote=rateChange?`Blue shows the same strike at ${other} on the same grid.`:"";
    if(plate){
      const note=reason||clockNote||(alloys?`Blue shows the same strike on ${other}.`:hat?(load===undefined?"The pedal moved. Try a steady load.":before?
        `Blue shows the same strike at ${other}.`:"Change foot pressure, then strike again to compare."):
        "Strike near the edge and then near the bell. Watch the centre of the spectrum move.");
      const grid=hat||p==="ride"?(l.fastCymbals?" · faster grid":" · standard grid"):"";
      text.textContent=`${names[p]}${grid} · ${kHz(rate)} steps · ${note}`;return;
    }
    const gas=l.atmosphere==="helium"?"helium at 1 atm":`air at ${l.atmosphere} atm`;
    const name=station==="kit"?(wire!==undefined?"Snare · "+wireLabel(wire)+" · "+kHz(rate)+" steps":names[p])+pullLabel(pull):`${liveNames[p]}${tension===undefined?"":" · "+tension+" N/m"} · ${l.gold?"14K gold":"plastic"} · ${gas}${l.above?" · heard from straight above":""}`;
    const ratios=root&&tone.peaks.length>1?", 1 : "+tone.peaks.slice(1).map(q=>(q.hz/root.hz).toFixed(2)).join(" : "):"";
    let hint="";
    if(reason)hint=" "+reason;
    else if(clockNote)hint=" "+clockNote;
    else if(load===undefined)hint=" The hand pressure changed during this strike. Hold it steady to compare.";
    else if(moved)hint=l.above?" Blue shows the same strike heard from in front. What is missing here comes from parts of the head that move against each other: straight above the drum they cancel.":
      " Blue shows the same strike heard from straight above, where parts of the head that move against each other cancel.";
    else if(handChanged)hint=load?` Blue shows the same strike damped with the ${other} at ${unit(load,"N")}.`:" Set a steady hand pressure, then compare the two grips.";
    else if(changed!==undefined)hint=` Blue shows the same stroke with the ${changed===0?"struck":"opposite"} head at ${other}.`;
    else if(alloys)hint=` Blue shows the same stroke on ${other}, tuned to the same notes at the lugs.`;
    else if(before)hint=p==="snare"?` Blue shows the same strike with ${otherWires}.`:tuned?
      ` Blue shows the same stroke at ${before.tension} N/m.`:heads?
      ` Blue shows the same stroke on ${before.gold?"14K gold":"plastic"}${before.tension===undefined?"":" at "+before.tension+" N/m"} in the same gas.`:
      ` Blue shows your last stroke in ${before.atmosphere===1?"ordinary air":otherGas}.`;
    else if(station!=="kit"&&l.atmosphere===1)hint=(station==="timpani"?" Now try helium":" Now change the air pressure")+(l.above?", or listen from in front, and strike again.":", or listen from above, and strike again.");
    text.textContent=name+(root?` · ${root.hz.toFixed(0)} Hz${ratios}.`:" · No distinct peaks.")+hint;
  };
}
/** What lies behind the enlarged picture is out of the keyboard's reach too. */
function cover(){
  const on=document.body.classList.contains("wide");
  for(const e of document.querySelectorAll<HTMLElement>("header,.mast,#features,.settings,#views,#panel,#score,#technique,footer"))e.inert=on;
}
/** Stop playing. `replaced`: another set takes over at once, so the picture keeps its size. */
function leave(replaced=false){
  const l=live;
  if(l&&midiWanted!==false)midiWanted=l.authorized?true:undefined;
  document.querySelector("#recital .tempo")!.append(button("mute"),input("volume"));
  live=undefined;l?.dispose();padBar?.remove();desk?.remove();document.getElementById("technique")?.remove();padBar=desk=undefined;struck.clear();holding.clear();down.clear();
  document.body.classList.remove("live");pressed(button("perform"),false);tools();report();
  button("perform").innerHTML='<svg><use href="#sticks"/></svg> Play the drums';
  if(practice){
    if(!replaced&&document.body.classList.contains("wide"))button("wide").click();
    invalidate();
  }
}
/** Back to the music. A take that could not be fetched is asked for again, if the connection has returned meanwhile. */
function back(){
  leave();
  if(returned&&!transport)again?.();
  returned=false;
}
/** A pen or a finger that reports pressure strikes harder when it presses harder. */
const force=(e:PointerEvent)=>e.pointerType!=="mouse"&&e.pressure>0?.5+e.pressure:1;
function preparing(){
  if(!live||!padBar)return;
  const hit=repeatable.get(live.station);
  if(hit)button("repeatStroke").disabled=!live.has(hit.piece);
  const connect=button("drumMidi");
  pressed(connect,live.linked);write("drumMidi",live.linked?"Disconnect MIDI":"Connect MIDI");
  const bear=input("handForce"),force=live.manual;
  if(bear.valueAsNumber!==force)bear.value=String(force);
  write("handForceOut",unit(force,"N"));bear.setAttribute("aria-valuetext",unit(force,"N"));
  if(live.station==="kit"){
    button("goldKit").hidden=!live.canCast;
    byId("kitTuning").hidden=!live.canTune;
    const hat=!live.has("hihat")?"":live.lowerHat?"Both cymbals follow the solve. Orange moves toward the player and blue moves away."
      :"The upper cymbal follows the solve. The picture estimates the lower rim from the upper one.";
    const rows=live.wireRows;
    const snare=!live.has("snare")||!live.panel.wires?"":rows
      ?`The snare’s 20 wires share ${rows} ${rows===1?"row":"rows"} of motion on the lower head’s grid.`
      :"On this engine the wires affect the sound but stay still in the picture.";
    write("lowerMotion",[hat,snare].filter(Boolean).join(" "));
  }
  if(live.station==="bongos"){
    const sweep=button("bongoSweep");
    sweep.hidden=!live.canSpread;pressed(sweep,live.three);
    write("handModels",live.handModels+(live.wholeHand?" The resting hand covers four fingers and the edge of the palm.":" The thumb rests on the small drum, two fingers on the large one.")+" Hold Damp or set steady pressure to seat the hand.");
  }
  const gas=live.medium;
  if(gas)write("medium",`${live.atmosphere==="helium"?"Helium":"Air"} at ${gas.pressurePa/101325} atm · ${gas.densityKgM3.toFixed(3)} kg/m³ · sound speed ${gas.soundSpeedMps.toFixed(0)} m/s`);
  const bad=[...live.problems.keys()].map(p=>liveNames[p]),slow=live.slow;
  const cymbals=slow.includes(names.hihat)||slow.includes(names.ride);
  const high=cymbals&&live.minimumRate("hihat")===48000&&(live.fastCymbals||slow.includes(names.hihat))||slow.includes(names.snare)&&live.minimumRate("snare")===48000;
  const preparing=live.prepared+live.problems.size<live.count;
  write("ready",[preparing?`Preparing the drums: ${live.prepared} of ${live.count}. Play the ones that are lit.`:
    live.prepared?"Play with the keys, the mouse, a finger on the drum, or a MIDI pad. Every stroke is solved as you play it.":"The instruments could not start.",
    live.growing.length?`A fuller model is still being built: ${live.growing.join(", ")}. The lighter one plays until then.`:"",
    live.kept.length?`The fuller model needs a faster or less busy device, so the lighter one stays: ${live.kept.join(", ")}.`:"",
    bad.length?`Not playing: ${bad.join(", ")}. Press “${stations[live.station]}” to try again.`:"",slow.length?`Too much for this computer just now, so the sound had gaps: ${slow.join(", ")}.`:"",
    high?`Try turning off 48 kHz under “${timingTitle(live.station)}”.`:cymbals&&!live.fastCymbals?"Try Faster cymbals below the kit.":
      slow.length&&scene?.studio?`Try WebGL 2 under “${timingTitle(live.station)}”`:""].filter(Boolean).join(" "));
  for(const b of padBar.querySelectorAll<HTMLButtonElement>("button[data-key]")){
    const k=b.dataset.key!,p=pads[live.station].find(q=>q.key===k);
    b.disabled=p?!live.has(p.piece):live.station==="kit"?!live.has("hihat"):!live.prepared;
    if(k==="o")pressed(b,live.away);
    b.classList.toggle("hit",performance.now()-(struck.get(k)??-1e9)<130||(k==="o"&&live.away));
  }
}
/** The letter on the key as labelled, or on a keyboard of another script the one in that place. */
const letter=(e:KeyboardEvent)=>/^[a-z]$/i.test(e.key)||!e.code.startsWith("Key")?e.key.toLowerCase():e.code.slice(3).toLowerCase();
function hit(k:string,g:number,id:string,stamp:number){
  const p=live&&pads[live.station].find(q=>q.key===k);
  if(!p||!live)return false;
  if(id!=="activate")down.add(id);
  if(live.strike(id,{...p,speed:p.speed*touch*g},stamp)){struck.set(k,performance.now());setTimeout(preparing,140);}
  preparing();return true;
}
/** The second limb: `on` moves it away from its rest (hi-hat open, hand on the heads). A hand lifts with the key. */
function rest(on:boolean){if(live&&live.away!==on){live.toggle();preparing();}}
function hold(by:string|number){holding.add(by);live?.hold(true);}
/** The hand lifts when the last finger or key that holds it lets go. */
function release(by:string|number){
  const id=typeof by==="number"?pointerId(by):by;
  down.delete(id);live?.release(id);
  if(holding.delete(by)&&!holding.size)live?.hold(false);
}
function impactSpeed(hit:Hit){
  if(hit.others?.length===2)return "Middle, index, ring · "+[hit,...hit.others].map(p=>p.v.toFixed(2)).join(" / ")+" m/s";
  return hit.v.toFixed(2)+" m/s"+(hit.others?.length?" · two pads":"");
}
function paintLive(l:LiveSet){
  const h=l.latest,joules=h&&l.kinetic(h);
  if(h)write("liveStroke",`${h.limb==="thumb"?"Thumb":h.limb==="foot"?"Foot":h.limb==="left"?"Left hand":"Right hand"} · ${liveNames[h.piece]} · ${impactSpeed(h)}`
    +(h.peakN?` · ${unit(h.peakN,"N")} peak`:"")+(joules===undefined?"":" · "+(unit(joules,"J")==="0 J"?"at rest again":unit(joules,"J")+" of motion now")));
  else write("liveStroke","");
  const loads=l.station==="timpani"?["kettle-low","kettle-high"] as const:l.station==="bongos"?["bongo-macho","bongo-hembra"] as const:["hihat"] as const;
  write("bearing",loads.map(p=>(p==="hihat"?"Pedal":liveNames[p])+" · "+unit(l.loadOn(p),"N")).join("    /    "));
  const framing=liveView==="set"?viewpoint[l.station]:liveView==="player"?framingFor(l.station):liveView;
  scene?.frame({framing,gold:l.gold&&l.station,sectioned:null,follow:liveView==="player"?track:undefined},l.moving&&!still.matches,(set,eye)=>{
    if(sticksFor!==set){sticks=new Sticks(set);sticksFor=set;}
    if(known!==l){known=l;set.clearSurfaces();}
    l.dress(set);sticks!.follow(l);attend(set,0,eye);
  });
  if(l.moving)invalidate();
}

function goTo(s:Stroke,play=false,lead=0){
  const t=transport!,m=t.take.motions.get(s.piece)!;
  // A score click can name a stroke outside the selected view. Inspect
  // the actual hit instead of reading a cavity, wires or pedal it lacks.
  if(!shows(view,s.piece))view="strike";
  if(piece!==s.piece)adaptShape(s.piece);
  picked=play?undefined:s;piece=s.piece;chosen=true;
  if(view==="player"&&!forDetail().includes(s))study.detail=s.limb==="foot"?"foot":s.limb==="thumb"?"left":s.limb;
  t.seek(Math.max(0,m.starts[s.n]!-lead));
  if(play)t.play();
  tools();invalidate();
}
function neighbour(step:number){
  const t=transport!,sample=t.position(),s=current(sample);
  const list=view==="player"?forDetail():t.take.meta.strokes.filter(h=>shows(view,h.piece));
  if(!list.length)return;
  if(t.playing)t.pause();
  looked(t);
  goTo(list[clamp((s?list.indexOf(s):-1)+step,0,list.length-1)]!);
}
function step(n:number){const t=transport!;if(t.playing)t.pause();looked(t);t.seek(Math.round(t.position())+n);}

function instruments(){
  document.body.classList.add("practice");
  write("who","Play live");write("what","Choose an instrument");
  const bar=byId("features");bar.setAttribute("aria-label","Play an instrument");
  for(const [s,tip] of [["kit","Kick, snare, toms and four cymbals"],["timpani","Tune two kettles and damp by hand"],["bongos","Strike with fingers and thumb"]] as const){
    const b=document.createElement("button"),name=document.createElement("b"),hint=document.createElement("span");
    name.textContent=stations[s];hint.textContent=tip;b.append(name,hint);b.onclick=()=>perform(s);
    bar.append(b);
  }
  write("provenance","This device solves each strike. The output rate is 48 kHz.");
  if(features.length){const a=byId<HTMLAnchorElement>("reference");a.href=location.pathname;a.textContent="See the performances";}
  byId("what").setAttribute("role","status");
}
function wire(){
  if(practice)instruments();
  else byId("features").replaceChildren(...features.map(f=>{
    const b=document.createElement("button"),h=document.createElement("b"),s=document.createElement("span");
    h.textContent=f.title;s.textContent=f.about;b.append(h,s);b.onclick=()=>void open(f);return b;
  }),...waiting.map(f=>{
    const b=document.createElement("button"),h=document.createElement("b"),s=document.createElement("span");
    h.textContent=f.title;s.textContent="Still being solved";b.append(h,s);b.disabled=true;return b;
  }));
  byId("views").replaceChildren(...(Object.keys(views) as View[]).map(k=>{
    const b=document.createElement("button");
    b.innerHTML=`<svg viewBox="0 0 24 24"><path d="${symbols[k]}"/></svg> ${views[k][0]}`;b.onclick=()=>change(k);viewButtons.set(k,b);return b;
  }));
  select("edition").onchange=()=>void open(feature,select("edition").value);
  select("seat").onchange=()=>{
    const t=transport,place=Number(select("seat").value),here=()=>t===transport&&seat===place;
    seat=place;
    if(!t)return;
    settle();fetching=place===t.place?undefined:t;report();
    // The sound goes on where it was heard before until the other place has arrived, and if it does not arrive.
    t.sit(place).then(()=>{if(here()){fetching=undefined;origin(t);report();}},e=>{
      if(!here())return;
      fetching=undefined;seat=t.place;select("seat").value=String(seat);fail(e);
    });
  };
  const t=()=>transport!;
  button("go").onclick=()=>{
    if(live)leave();
    picked=undefined;
    const h=heard();
    if(!h)return;
    if(h.playing){h.pause();looked(h);return;}
    if(soon&&soon!==feature){
      // Another piece is on its way, and Play is meant for that one. The device is woken now, while a press allows it.
      eager=!eager;output().resume().catch(()=>{});report();return;
    }
    settle();
    looked(h);
    h.play();
  };
  button("restart").onclick=()=>{picked=undefined;looked(t());t().seek(0);};
  input("seek").oninput=()=>{picked=undefined;looked(t());t().seek(Number(input("seek").value));};
  select("speed").onchange=()=>{usual=until=undefined;t().rate=Number(select("speed").value);};
  button("mute").onclick=()=>{
    muted=!muted;pressed(button("mute"),muted);
    const h=heard();if(h)h.mute=muted;
    if(live)live.volume=liveLevel();
  };
  input("volume").oninput=()=>{
    volume=volumeSetting();
    const h=heard();if(h)h.volume=volume;
    if(live)live.volume=liveLevel();
  };
  button("loop").onclick=()=>{
    if(t().loop){t().setLoop(undefined);return;}
    const p=t().position(),from=clamp(p-RATE*.3,0,Math.max(0,t().end-2*RATE));
    t().setLoop({from:Math.round(from),to:Math.round(Math.min(t().end,from+2*RATE))});
  };
  button("prev").onclick=()=>neighbour(-1);button("next").onclick=()=>neighbour(1);
  button("less").onclick=()=>step(-1);button("more").onclick=()=>step(1);
  button("inspect").onclick=()=>{
    const s=current(t().position());
    if(!s)return;
    view="strike";look(t(),.0025);goTo(s,false,96);until=Math.round(s.t*RATE)+t().take.meta.touch_frames-1;t().play();
  };
  button("lead").onclick=()=>{const s=current(t().position());if(!s)return;usual=until=undefined;t().pause();pace(t(),1);goTo(s,true,RATE*.6);};
  byId("roll").onclick=e=>{const s=transport&&choose(e);if(s){t().pause();looked(t());goTo(s);}};
  byId("plot").onclick=e=>{if(plotted){t().pause();looked(t());t().seek(plotted.from+e.offsetX/byId("plot").clientWidth*plotted.count);}};
  button("minus").onclick=()=>scene?.zoom(1.2);button("plus").onclick=()=>scene?.zoom(1/1.2);button("home").onclick=()=>scene?.reset();
  button("wide").onclick=()=>{pressed(button("wide"),document.body.classList.toggle("wide"));cover();invalidate();};
  button("guide").onclick=()=>byId<HTMLDialogElement>("method").showModal();
  if(practice){
    const model=document.createElement("p"),limits=document.createElement("p");
    model.textContent="Choose where and how hard to strike. A hand or foot model supplies the launch speed. A WebAssembly solver follows the contact, the moving heads or plates and the air. The picture shows surface motion at true scale. The player’s return is illustrated.";
    limits.textContent="The live grids and time steps can miss high frequencies. Some kit parameters were fitted to recordings. Finger masses and landing times are estimates. Open the grid comparison after a strike to see what changes on a finer grid.";
    byId("methodText").append(model,limits);
  }else byId("methodText").innerHTML=(waiting.length||!playable?early(waiting.map(f=>f.title),playable):"")+methodText+
    `<h4>Inside the player</h4>
    <p>The Player view traces the last ${preparationMs} ms before launch. With a stick, four fingers close against the thumb and their forces turn the shaft. A bare finger has its own flexor and extensor. At the kick pedal, the skin and fat under the ball of the foot bear against the moving board. Change layers to see these structures.</p>
    <p>In Play the drums, velocity and touch set motor effort. The surface receives the resulting speed, interpolated between movements calculated in the shared fs-biomech model. The work is prepared ahead of time so the key can sound promptly. The live display shows the end of the approach and illustrates the rebound.</p>
    <p>In a performance the score gives the launch speed. The player's effort is worked out backwards through the same movements. The recorded contact and rebound come from the surface solve. The return between strokes, gaze, clothing and position of the body are drawn. The anatomical proportions are those of the lab’s study player. Muscle commands, grip, pedal leverage and tissue properties are estimates, not measurements of the performers.</p>`;
  button("perform").hidden=!playable;
  button("perform").onclick=()=>{if(live)back();else if(practice)perform(initial);else perform(featureStation(),1,featureStation()!=="kit"&&!!transport?.take.meta.gold);};
  byId("stage").addEventListener("lostpointercapture",e=>release(e.pointerId));
  for(const type of ["pointerup","pointercancel"] as const)addEventListener(type,e=>release(e.pointerId));
  /** Everything that is held lets go, or only the keys. What was set on the panel or stands on a MIDI pedal stays. */
  const lift=(keys=false)=>{for(const by of [...down,...holding])if(!keys||typeof by==="string"&&by.startsWith("k/"))release(by);};
  // A Mac never tells of a key that is let go while Command is down.
  addEventListener("keyup",e=>{if(e.key==="Meta")lift(true);else release(keyId(e));});
  addEventListener("blur",()=>lift());
  document.addEventListener("visibilitychange",()=>{if(document.hidden)lift();});
  addEventListener("pagehide",()=>{if(live)leave();});
  byId("stage").addEventListener("pointerdown",e=>{
    if(!live||!scene||e.button||e.shiftKey)return;
    const at=scene.pick(e.clientX,e.clientY);
    if(!at||!live.has(at.piece))return;
    e.stopPropagation();e.preventDefault();
    byId("stage").setPointerCapture(e.pointerId);down.add(pointerId(e.pointerId));
    live.strike(pointerId(e.pointerId),{piece:at.piece,u:at.x,v:at.y,speed:live.firm(at.piece)*touch*force(e),exact:true},e.timeStamp);
  },{capture:true});
  addEventListener("pointerdown",()=>{pointed=true;},{capture:true});
  addEventListener("keydown",e=>{if(e.key==="Tab"||(e.target as HTMLElement).tagName==="SELECT")pointed=false;},{capture:true});
  // After a choice by pointer the keys belong to the music again, not to the menu.
  addEventListener("change",e=>{if(pointed&&e.target instanceof HTMLSelectElement)e.target.blur();});
  // The connection came back. Under someone who plays the drums it waits until they return to the music.
  addEventListener("online",()=>{if(transport)return;if(live)returned=true;else again?.();});
  addEventListener("keydown",e=>{
    const el=e.target as HTMLElement;
    if(!heard()&&!live||e.metaKey||e.ctrlKey||e.altKey||/^(SELECT|TEXTAREA)$/.test(el.tagName)||byId<HTMLDialogElement>("method").open)return;
    if(e.code==="Escape"&&document.body.classList.contains("wide")){
      if(!e.repeat)button("wide").click();
      return;
    }
    if(live){
      const pad=el.closest?.<HTMLButtonElement>("#pads button[data-key]");
      const activation=pad&&(e.code==="Space"||e.key==="Enter");
      if(activation)e.preventDefault();
      if(e.repeat||activation&&pad.disabled)return;
      const k=activation?pad.dataset.key!:letter(e);
      if(k==="o"){e.preventDefault();if(second[live.station].held)hold(keyId(e));else rest(!live.away);}
      else if(k==="escape")back();
      else if(hit(k,e.shiftKey?1.5:1,keyId(e),e.timeStamp))e.preventDefault();
      return;
    }
    if(e.code==="Space"){
      // Someone who came to a button with the keyboard presses that button.
      if(!pointed&&el.closest?.("button,a[href],summary,input:not([type=range])"))return;
      e.preventDefault();
      if(e.repeat)return;
      if(pointed)el.blur?.();
      button("go").click();
    }
    else if(transport&&(e.code==="ArrowLeft"||e.code==="ArrowRight")){
      if(el instanceof HTMLInputElement&&el.id!=="seek")return;
      e.preventDefault();const d=e.code==="ArrowLeft"?-1:1;
      if(e.shiftKey)neighbour(d);
      else if(el.id==="seek"&&!pointed){picked=undefined;looked(transport);transport.seek(transport.position()+d*RATE);} // the timeline itself, by keyboard: a second
      else step(d);
    }
  });
  new ResizeObserver(invalidate).observe(byId("workspace"));
}

wire();
playbackControls();
if(!practice){
  const start=features.find(f=>f.id===query.get("play"))??features[0]!;
  piece=start.first;
  void open(start);
}
// The first view shows the player, whose body is asked for as soon as the music has been.
void underway.then(fetchPlayer);
void stage(byId("stage"),s=>{
  write("loading",s);
  if(!s&&scene)write("renderer",scene.canvas.dataset.renderer??""); // after a lost device it may be another one
},query.has("webgl"),underway).then(s=>{
  scene=s;write("renderer",s.canvas.dataset.renderer??"");write("loading","");invalidate();
}).catch(e=>{console.error(e);write("loading","3D could not start. The sound and the graphs are available.");});
