import "./guitar.css";
import {RATE,STRIDE,INTERVAL} from "./guitar-engine.js";
import {read,Transport,channels} from "./guitar-transport.js";
import {makeStage} from "./guitar-stage.js";
import {score,probes} from "./guitar-plots.js";

const $=s=>document.getElementById(s);
const press=(id,on)=>$(id).setAttribute("aria-pressed",String(on));
const title=(id,s)=>{if($(id).textContent!==s)$(id).textContent=s;};
const pitch=n=>["C","C♯","D","E♭","E","F","F♯","G","G♯","A","B♭","B"][n%12]+(Math.floor(n/12)-1);
const elapsed=t=>Math.floor(t/(60*RATE))+":"+String(Math.floor(t/RATE)%60).padStart(2,"0");
const views={
  whole:["The instrument","Six strings, one body","Watch the quiet strings. A pluck moves the bridge beneath all six, so even a string the player missed can pick up energy."],
  release:["The attack","Over the edge","The nail bends as it pushes. Its curve shortens the reach of the tip. Catch a release, then step back one sample to see the last load on the string."],
  plate:["The soundboard","The bridge gives back","Gold and teal mark opposite motions of the top. Below zero, power flows back from the saddle into the selected string. Turn on Motion to lift the surface."],
  inside:["The cutaway","A diagonal in the fan","Eleven supports stiffen the top. Look across the hole at the long diagonal. It ties the two sides together at different distances from the bridge. The deeper bars support the back."],
  modes:["Plate and air","Where the top bends","Pick one of the first sixteen shapes. Opposite colours move in opposite directions. The shape is fixed, while the bars show how much energy the player puts into each mode."],
  air:["The cavity","A breath of air","When the plates squeeze the air, the plug in the soundhole accelerates. The trace pairs pressure vertically with outward air speed horizontally. A loop means they peak at different times."],
  spectrum:["The listener","The spectrum","A window on the last 85 ms of pressure. Switch from studio to either side of the guitar. The same moving surfaces reach each ear along different paths."]
};
function locate(list,t,lead=0){
  let lo=0,hi=list.length;
  while(lo<hi){
    const mid=(lo+hi)>>>1,e=list[mid];
    if(e[0]-(e[7]?0:lead)<=t)lo=mid+1;
    else hi=mid;
  }
  return lo-1;
}
const empty=(i)=>[-1,i,0,-1,0,120,0,0,0];
let transport,stage,assembly,player,voices;
let view="whole",selected=4,follow=true,motion=false,mesh=false,mode=0;
let bar=0,scheduled=false,loading=true,preview=null;
const hand=Array.from({length:6},(_,s)=>empty(s)),strings=[],keys=[],codes=["KeyA","KeyS","KeyD","KeyF","KeyG","KeyH"];
const active=new Map();
function fail(e){
  transport?.stop();
  $("error").hidden=false;
  title("error",e.message||String(e));
  title("play","Play");
  console.error(e);
}
function redraw(){
  if(scheduled)return;
  scheduled=true;
  requestAnimationFrame(render);
}
function render(){
  scheduled=false;
  const tr=transport;
  if(!tr||loading)return;
  const manual=tr.manual;
  const t=manual?tr.liveTime:tr.current();
  const off=(t%8192)*STRIDE;
  const row=manual?tr.history.subarray(off,off+STRIDE):tr.pages.row(t);
  if(tr.playing)redraw();
  if(!row)return;
  const e=player.events;
  const hands=manual?hand:voices.map((list,i)=>list[locate(list,t,550)]||empty(i));
  if(!manual&&follow){
    const k=locate(e,t,550);
    selected=e[Math.max(0,k)]?.[1]??4;
  }
  if(!manual){
    bar=Math.max(0,locate(player.bars,t+550));
    $("seek").value=t;
    $("bars").value=String(bar);
    $("marker").style.left=100*t/tr.limit+"%";
    $("time").firstChild.textContent=elapsed(t)+" ";
    title("play",tr.playing?"Pause":t>=tr.limit-1?"Replay":"Play");
  }
  const gold=tr.name==="gold";
  const card=gold?assembly.gold:assembly.wood;
  const d={t,at:tr.at,row,hands,s:selected,view,mode,field:motion,mesh,card,build:tr.name,
    moving:tr.playing||manual,manual,ear:tr.ear};
  const captions={
    whole:(gold?"14K gold · −8va":tr.name==="bridge"?"Sul ponticello":"Spruce · rosewood")+
      (motion?"  /  motion ×6":""),
    release:"Nail section  ·  string "+(6-selected)+"  /  sample "+t.toLocaleString("en-US"),
    inside:"Top braces  ·  11     /     Back bars  ·  4",
    air:"Hole  ·  Ø 87 mm     /     Air  ·  13.04 L",
    modes:"Mode "+(mode+1)+"  ·  "+(card.modes[mode][0]/(2*Math.PI)).toFixed(1)+" Hz  /  basis",
    plate:"Top  ·  16 modes  /  ±8 µm"+(motion?"  /  relief":""),
    spectrum:"Pressure · dB re 1 Pa  /  11.72 Hz bins"
  };
  title("caption",captions[view]);
  for(let s=0;s<6;s++){
    const n=player.tuning[s]-(gold?12:0);
    const sounding=hands[s][3]>t;
    const f=sounding?hands[s][2]:0;
    const button=strings[s];
    button.setAttribute("aria-pressed",String(selected===s));
    button.style.setProperty("--activity",Math.min(100,14*Math.log1p(1e6*row[22+s*10+7]))+"%");
    button.firstChild.textContent=pitch(n+f);
    button.lastChild.textContent=sounding?"f"+f:"S"+(6-s);
    if(manual)keys[s].lastChild.textContent=pitch(n+Number($("fret").value));
  }
  probes(d);
  stage?.render(d);
  const event=hands[selected];
  const message=manual?"Playing by hand · A S D F G H":tr.name==="gold"?"14K gold · solid wires tuned one octave down":
    tr.name==="bridge"?"Right hand at 40% of the original distance":"Nylon trebles · wound basses · drop D";
  const gesture=event[7]?"Left-hand slur":event[0]<0?"":("pima"[event[6]]+" · "+event[5].toFixed(1)+" mm from saddle");
  title("status",message+"   /   String "+(6-selected)+(gesture?" · "+gesture:""));
  if(preview!==null&&tr.playing&&t>=preview){
    const target=preview;preview=null;
    tr.move(target,false).catch(fail);
  }
}

function show(name){
  view=name;
  for(const b of document.querySelectorAll("[data-view]"))b.setAttribute("aria-pressed",String(b.dataset.view===view));
  const [sub,lens,lead]=views[view];
  const index=Object.keys(views).indexOf(view)+1;
  title("tag","0"+index+"   /   "+sub);
  title("lens",lens);title("lead",lead);
  const graph=["release","spectrum"].includes(view);
  $("plot").hidden=!graph;$("renderer").hidden=$("stageTools").hidden=graph;
  $("mode").hidden=view!=="modes";
  $("mesh").hidden=!["whole","plate","modes"].includes(view);
  $("field").hidden=!["whole","plate"].includes(view);
  for(const id of ["full","body","neck"])$(id).hidden=view!=="whole";
  $("layers").hidden=transport?.manual&&graph;
  if(stage&&!graph)stage.frame(view==="whole"?"full":view);
  redraw();
}
function lock(disabled){
  for(const id of ["play","prev","next","rate","loop","seek","bars","ear","before","after","catch","manual","build"])
    $(id).disabled=disabled;
}
function select(s,auto){
  selected=s;follow=auto;press("follow",auto);redraw();
}
function barStart(i){return Math.max(0,player.bars[i][0]-1600);}
function loopAt(i){
  return [barStart(i),player.bars[i+1]?barStart(i+1):player.samples];
}
function go(t,play=transport.playing){
  preview=null;
  if(transport.loop){
    const i=Math.max(0,locate(player.bars,t+1600));
    transport.loop=loopAt(i);
    t=Math.max(t,transport.loop[0]);
  }
  transport.move(t,play).catch(fail);
  redraw();
}
function toBar(i){
  const n=Math.max(0,Math.min(player.bars.length-1,i));
  go(barStart(n));
}
async function change(){
  loading=true;lock(true);
  title("status","Loading physical checkpoints…");
  try{
    await transport.load($("build").value);
    const card=transport.name==="gold"?assembly.gold:assembly.wood;
    $("mode").replaceChildren(...card.modes.slice(0,16).map(([w],i)=>new Option((i+1)+" · "+(w/(2*Math.PI)).toFixed(1)+" Hz",String(i))));
    $("mode").value=String(mode);
    loading=false;lock(false);redraw();
  } catch(e){fail(e);$("build").disabled=false;}
}
async function catchRelease(){
  const tr=transport,now=tr.current();
  tr.stop();tr.loop=null;press("loop",false);
  const token=tr.revision;
  const list=player.events.filter(e=>!e[7]&&(follow||e[1]===selected));
  const event=list.find(e=>e[0]>now+80)??list[0];
  const [t,s]=event;
  title("status","Finding the next free edge…");
  await tr.warm(t);
  await tr.pages.request(Math.floor((t-550)/INTERVAL));
  if(token!==tr.revision)return;
  for(let sample=t-550;sample<t+200;sample++){
    if(tr.at(sample,22+10*s+9)===1){
      select(s,false);
      tr.t=sample;show("release");return;
    }
  }
  throw Error("No edge crossing on this stroke");
}
function pluck(id,s){
  const tr=transport;
  if(!tr.live||active.has(id))return;
  active.set(id,s);
  const f=Number($("fret").value),depth=Number($("depth").value)/1000;
  const x=Number($("point").value)*(tr.name==="bridge"?.4:1)/1000;
  tr.live.port.postMessage({s,f,depth,x,down:true});
  hand[s]=[tr.liveTime+550,s,f,Infinity,depth*1000,x*1000,s<3?0:1,0,0];
  keys[s].classList.add("held");
  if(follow)selected=s;
}
function release(id){
  const s=active.get(id);
  if(s==null)return;
  active.delete(id);
  if([...active.values()].includes(s))return;
  transport.live?.port.postMessage({s,down:false});
  hand[s][3]=transport.liveTime;
  keys[s].classList.remove("held");
}
function allUp(){for(const id of active.keys())release(id);}
async function manual(){
  const on=!transport.manual;
  $("manual").disabled=true;
  allUp();
  try{
    await transport.hand(on);
    $("pad").hidden=!on;$("piece").hidden=on;
    for(const id of ["prev","bars","next","loop","rate","before","after","step","catch"])$(id).hidden=on;
    $("build").disabled=on;
    title("manual",on?"Back to score":"Play by hand");press("manual",on);
    show(view);
  }catch(e){await transport.hand(false);fail(e);}
  finally{$("manual").disabled=false;}
}
function setup(){
  const tr=transport;
  for(const [i,[,part,n,kind]] of player.bars.entries())$("bars").add(new Option(part+" · "+n+"  "+kind,String(i)));
  $("seek").max=player.samples-1;
  let seeking;
  $("seek").oninput=()=>{
    if(seeking===undefined)seeking=tr.playing;
    tr.stop();tr.t=Number($("seek").value);
    $("marker").style.left=100*tr.t/tr.limit+"%";
    $("time").firstChild.textContent=elapsed(tr.t)+" ";
    redraw();
  };
  $("seek").onchange=()=>{go(Number($("seek").value),seeking);seeking=undefined;};
  $("prev").onclick=()=>toBar(bar-1);$("next").onclick=()=>toBar(bar+1);
  $("bars").onchange=()=>toBar(Number($("bars").value));
  $("play").onclick=()=>go(tr.current()>=tr.limit-1?0:tr.t,!tr.playing);
  $("loop").onclick=()=>{
    tr.loop=tr.loop?null:loopAt(bar);
    press("loop",!!tr.loop);
    go(tr.loop?tr.loop[0]:tr.current());
  };
  $("rate").onchange=()=>{
    const t=tr.current(),playing=tr.playing;
    tr.stop();tr.rate=Number($("rate").value);go(t,playing);
  };
  $("ear").onchange=()=>{
    tr.ear=channels[Number($("ear").value)];
    if(tr.manual)tr.live?.port.postMessage({listener:tr.ear});
    else go(tr.current());
  };
  $("build").onchange=()=>change();
  $("before").onclick=()=>go(tr.current()-Number($("step").value),false);
  $("after").onclick=()=>go(tr.current()+Number($("step").value),false);
  $("catch").onclick=()=>catchRelease().catch(fail);
  $("follow").onclick=()=>select(selected,!follow);
  $("field").onclick=()=>{motion=!motion;press("field",motion);redraw();};
  $("mesh").onclick=()=>{mesh=!mesh;press("mesh",mesh);redraw();};
  $("mode").onchange=()=>{mode=Number($("mode").value);redraw();};
  for(const id of ["full","body","neck"])$(id).onclick=()=>stage?.frame(id);
  for(const b of document.querySelectorAll("[data-view]"))b.onclick=()=>show(b.dataset.view);
  for(let i=0;i<6;i++){
    const s=document.createElement("button"),k=document.createElement("button");
    s.append("–",document.createElement("span"));s.title="Inspect string "+(6-i);
    s.onclick=()=>select(i,false);
    k.append(codes[i].slice(3),document.createElement("span"));
    k.setAttribute("aria-label","Pluck string "+(6-i));
    k.onpointerdown=e=>{e.preventDefault();k.setPointerCapture(e.pointerId);pluck(e.pointerId,i);};
    k.onlostpointercapture=k.onpointercancel=k.onpointerup=e=>release(e.pointerId);
    k.onkeydown=e=>{if(["Space","Enter"].includes(e.code)){e.preventDefault();pluck(e.code,i);}};
    $("strings").append(s);$("keys").append(k);strings.push(s);keys.push(k);
  }
  $("manual").onclick=manual;
  for(const [id,out,unit] of [["fret","fretNumber",""],["depth","stroke"," mm"],["point","mm"," mm"]]){
    $(id).oninput=()=>{title(out,$(id).value+unit);redraw();};
  }
  window.addEventListener("blur",allUp);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)allUp();});
  window.addEventListener("keydown",e=>{
    if(e.repeat||e.altKey||e.metaKey||e.ctrlKey||$("notes").open)return;
    if(tr.manual){
      if(codes.includes(e.code)){e.preventDefault();pluck(e.code,codes.indexOf(e.code));}
      if(["ArrowLeft","ArrowRight"].includes(e.code)&&!e.target.matches("select,input")){
        e.preventDefault();
        $("fret").value=Number($("fret").value)+(e.code==="ArrowLeft"?-1:1);
        $("fret").dispatchEvent(new Event("input"));
      }
    }else if(e.code==="Space"&&!e.target.matches("select,input,button")){
      e.preventDefault();$("play").click();
    }
  });
  window.addEventListener("keyup",e=>release(e.code));
  new ResizeObserver(()=>{score($("roll"),player);redraw();}).observe($("scrub"));
  show("whole");
}

async function start(){
  lock(true);
  $("about").onclick=()=>$("notes").showModal();
  const [bytes,module]=await Promise.all([read("assembly.json"),read("guitar.wasm").then(b=>WebAssembly.compile(b))]);
  assembly=JSON.parse(new TextDecoder().decode(bytes));
  player=assembly.player;
  voices=player.tuning.map((_,i)=>player.events.filter(e=>e[1]===i));
  transport=new Transport(module,assembly,redraw,fail);
  setup();
  const loadingSound=change();
  makeStage($("model"),assembly,fail).then(s=>{
    stage=s;
    if(view!=="whole"&&!$("model").hidden&&!(view==="spectrum"||view==="release"))stage.frame(view);
    redraw();
  }).catch(e=>{
    title("renderer","3D unavailable · "+e.message);
    console.error(e);
  });
  await loadingSound;
}
start().catch(fail);
