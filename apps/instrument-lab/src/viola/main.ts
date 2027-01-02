import "./style.css";
import {catalog,archive,metadata,clamp,headAt,positions,timecode,type Version,type Take} from "./replay";
import {button,byId,select,pressed,scroll} from "./score";
import {dashboard,initial} from "./desk";
import {scope,sonogram,hall} from "./scopes";
import type {View,Stage,Statistics} from "./stage";

const audio=document.querySelector("audio")!,play=button("play"),seek=byId<HTMLInputElement>("seek");
const stageCanvas=byId<HTMLCanvasElement>("model"),chart=byId<HTMLCanvasElement>("diagram");
const seats=select("seat"),rate=select("rate"),status=byId("readout"),loading=byId("loading");
const tabs=[...document.querySelectorAll<HTMLButtonElement>("[data-view]")];
const go=(t:number)=>{status.textContent="";return t};
const graph=(v:View)=>v==="strings"||v==="air"||v==="spectrum";
const inspect=(v:View)=>v==="strings"||v==="modes"||v==="bridge"||v==="air";
function issue(e:unknown){
  console.error(e);
  status.textContent=e instanceof Error?e.message:String(e);
}
async function init(){
  byId("live").hidden=!catalog.live;
  const initialVersion:Version=location.hash==="#gold"&&catalog.takes.gold?"gold":"wood";
  const first=await metadata(initialVersion);
  let m=first,version:Version=initialVersion,view:View="body",look=initial(),seat=0,span=24,band=6000;
  let arc=archive(first,refresh,issue),stage:Stage|undefined;
  let speed=1,id=0,transition=0,dirty=false,target=0,sample=0,slow=0,last=0,slowStart=0;
  let loop:[number,number]|undefined,listen:{start:number;end:number;returnTo:number}|undefined;
  let renderProblem="",staged=false;
  const data=new Map<Version,Take>([[version,first]]);
  const book=scroll(first,t=>seekTo(t),refresh);
  const dash=dashboard(()=>({view,look,arc,span,band}),refresh,(k,x)=>{if(k==="band")band=x;else span=x});
  const spectrum=sonogram();
  const clock=()=>sample/m.rate;
  const toSample=(t:number)=>clamp(Math.round(t*m.rate),0,m.rate*m.seconds-1);
  const at=(t:number)=>m.heads[headAt(m,t)]!;
  function refresh(){
    dirty=true;
    if(!id)id=requestAnimationFrame(render);
  }
  function schedule(){if(!id)id=requestAnimationFrame(render)}
  function message(s:string){
    loading.hidden=!s;
    if(s&&loading.textContent!==s)loading.textContent=s;
  }
  function showPlay(){
    const running=!audio.paused&&!audio.ended;
    play.querySelector("path")!.setAttribute("d",running?"M5 3h5v18H5zM14 3h5v18h-5z":"M5 3v18l16-9Z");
    play.querySelector("span")!.textContent=running?"Pause":"Play";
    play.setAttribute("aria-label",running?"Pause":"Play");
    refresh();
  }
  function render(now:number){
    id=0;
    if(document.hidden)return;
    const moving=!!slow||!audio.paused;
    const fps=slow?60:view==="player"?30:graph(view)?25:45;
    if(!dirty&&now-last<1000/fps){if(moving)schedule();return}
    last=now;dirty=false;
    if(slow){
      sample=toSample((slowStart+Math.round((now-slow)*m.rate/400000))/m.rate);
      if(sample===m.rate*m.seconds-1)freeze();
    }else if(!audio.paused&&!audio.seeking&&audio.readyState>=1){
      target=audio.currentTime;
      if(listen&&target>=listen.end){const back=listen.returnTo;audio.pause();seekTo(back,false)}
      else if(!listen&&loop&&target>=loop[1])seekTo(loop[0],false);
      else sample=toSample(target);
    }
    const t=clock(),analysing=inspect(view),needsBasis=view==="modes"||view==="bridge";
    arc.window(t,analysing,needsBasis,moving,view==="spectrum");
    if(document.activeElement!==seek||!seek.matches(":active"))seek.value=String(t);
    book.score(t);
    book.timeline(m,loop);
    byId("micros").textContent=t.toFixed(6)+" s";
    const frame=arc.frame(t),tr=arc.trace(sample);
    let stats:Statistics|undefined;
    if(!frame||analysing&&!tr||needsBasis&&!arc.basis()||view==="spectrum"&&!arc.spectrum(t,seat)){
      message("Reading the performance…");
    }else{
      if(tr&&analysing){
        const row=frame.row.slice();
        for(let i=0;i<24;i++)row[24+i]=tr.at(sample,tr.scale.length-24+i);
        frame.row=row;
      }
      message("");
      if(view==="strings")scope(chart,arc,sample,span);
      else if(view==="air")hall(chart,arc,frame,seat,ear);
      else if(view==="spectrum")spectrum(chart,arc,t,seat,band);
      else if(stage){
        try{stats=stage.draw(view,m,look,frame,arc.basis(),moving)}
        catch(e){renderProblem="3D unavailable · sound and measurements work";issue(e);stage=undefined}
      }
      if(!graph(view)&&!stage)message(renderProblem||"Carving the viola…");
      dash.update(frame,sample,seat,stats);
    }
    if(moving)schedule();
  }
  function latch(t:number){
    const bar=at(t)[1]-1;
    loop=[m.bars[bar]!/1000,m.bars[bar+1]!/1000];
  }
  function freeze(){
    slow=0;
    pressed(button("slow"),false);
    button("slow").textContent="▷ 1/400×";
    if(!audio.paused)audio.pause();
    listen=undefined;
  }
  function seekTo(t:number,reanchor=true){
    if(slow)freeze();
    listen=undefined;
    sample=toSample(t);
    target=clock();
    if(reanchor&&loop&&(target<loop[0]||target>=loop[1]))latch(target);
    if(audio.readyState>=1)audio.currentTime=target;
    refresh();
  }
  function run(){
    if(slow){freeze();seekTo(clock())}
    if(clock()>=m.seconds-.003||audio.ended)seekTo(loop?.[0]??0);
    status.textContent="";
    audio.playbackRate=speed;
    if(audio.readyState>=1&&Math.abs(audio.currentTime-target)>.08)audio.currentTime=target;
    void audio.play().catch(e=>{
      if((e as Error).name!=="AbortError")issue(e);
      showPlay();
    });
  }
  function toggle(){
    if(audio.paused)run();
    else{sample=toSample(audio.currentTime);target=clock();listen=undefined;audio.pause()}
  }
  function attach(t:number,resume:boolean){
    sample=toSample(t);
    target=clock();listen=undefined;
    audio.src=m.mics[seat]!;
    audio.defaultPlaybackRate=speed;
    audio.load();
    if(resume)run();
    refresh();
  }
  function ear(i:number){
    if(i===seat||!m.mics[i])return;
    const running=!audio.paused;
    freeze();
    seat=i;seats.value=String(i);attach(clock(),running);
  }
  async function swap(next:Version){
    const ticket=++transition;
    const key=next===version?"wood":next;
    status.textContent="Opening the other performance…";
    try{
      const take=data.get(key)??await metadata(key);
      if(ticket!==transition)return;
      data.set(key,take);
      const running=!audio.paused;
      freeze();arc.dispose();staged=false;
      version=key;m=take;arc=archive(m,refresh,issue);
      attach(go(clock()),running);
      buttons();
    }catch(e){if(ticket===transition)issue(e)}
  }
  function buttons(){
    pressed(button("gold"),version==="gold");
    pressed(button("damper"),version==="damped");
    button("gold").innerHTML=version==="gold"?"Return to wood":"<b>14K</b> Hear the gold viola";
    button("damper").textContent=version==="damped"?"Release the C string":"Damp the C string";
    byId("material").textContent=m.gold?"14K gold · PX0314":"Cassavetti · 1727";
    byId("credit").textContent=m.gold?
      "14K gold · new body and wires, tuned G2–D3–A3–E4. The player shifts to keep the written pitch.":
      version==="damped"?"A second take with the unused C string damped by the hand.":"Viola alone · piano interludes are silent.";
    for(const tab of tabs)pressed(tab,view===tab.dataset.view);
    byId("inspect").hidden=!inspect(view);
    chart.hidden=!graph(view);stageCanvas.hidden=graph(view);
    chart.onclick=null;
    byId("renderer").hidden=byId("zoom").hidden=graph(view);
    byId("desk").dataset.view=view;
    dash.choices();
    if(!graph(view)&&!staged)stage?.resize();
    staged=!graph(view);
    refresh();
  }
  function perspective(v:View){
    if(v===view)return;
    if(slow&&!inspect(v)){freeze();seekTo(clock())}
    look=initial();view=v;
    buttons();
  }

  audio.onloadedmetadata=()=>{
    audio.currentTime=target;audio.playbackRate=speed;refresh();
  };
  audio.onseeked=refresh;
  audio.onplay=showPlay;audio.onpause=showPlay;
  audio.onended=()=>{
    if(loop){seekTo(loop[0]);run()}
    else{target=m.seconds;sample=toSample(target);showPlay()}
  };
  audio.onerror=()=>{status.textContent="Audio could not load. Press Play to retry.";showPlay()};
  play.onclick=()=>{if(audio.error)attach(clock(),true);else toggle()};
  seek.oninput=()=>seekTo(Number(seek.value));
  seats.replaceChildren(...m.mics.map((_,i)=>new Option(positions[i]!,String(i))));
  seats.onchange=()=>ear(Number(seats.value));
  rate.onchange=()=>{speed=Number(rate.value);audio.playbackRate=speed};
  button("loop").onclick=()=>{
    if(loop)loop=undefined;
    else latch(clock());
    pressed(button("loop"),!!loop);
    refresh();
  };
  for(const tab of tabs)tab.onclick=()=>perspective(tab.dataset.view as View);
  button("gold").hidden=!catalog.takes.gold;button("gold").onclick=()=>void swap("gold");
  button("damper").hidden=!catalog.takes.damped;button("damper").onclick=()=>void swap("damped");
  button("expand").onclick=()=>{
    const on=byId("desk").classList.toggle("wide");
    pressed(button("expand"),on);
    document.documentElement.classList.toggle("theater",on);resize();
  };
  const [plus,minus,reset]=byId("zoom").querySelectorAll("button");
  plus!.onclick=()=>stage?.zoom(.79);
  minus!.onclick=()=>stage?.zoom(1/.79);
  reset!.onclick=()=>stage?.reset();
  button("before").onclick=()=>{freeze();seekTo((sample-1)/m.rate)};
  button("after").onclick=()=>{freeze();seekTo((sample+1)/m.rate)};
  button("slow").onclick=()=>{
    if(slow){freeze();seekTo(clock());return}
    freeze();slowStart=sample;slow=performance.now();
    pressed(button("slow"),true);button("slow").textContent="Pause · 1/400×";refresh();
  };
  button("event").onclick=()=>{
    freeze();
    const index=m.notes.findIndex(([a,,k],j)=>a>clock()*1000+20&&j>0&&m.notes[j-1]![2]!==k);
    seekTo((m.notes[index<0?1:index]![0]-12)/1000);
  };
  button("hear").onclick=()=>{
    freeze();
    const back=clock(),start=Math.max(0,back-.46);
    seekTo(start,false);listen={start,end:Math.min(m.seconds,back+.54),returnTo:back};run();
  };
  window.addEventListener("keydown",e=>{
    if(e.key==="Escape"&&byId("desk").classList.contains("wide"))button("expand").click();
    if(e.ctrlKey||e.metaKey||e.altKey||byId<HTMLDialogElement>("score").open||
       (e.target instanceof HTMLElement&&e.target.matches("input,button,select,a,[role=button]")))return;
    if(e.code==="Space"){e.preventDefault();if(!e.repeat)toggle()}
    if(e.key==="ArrowRight"||e.key==="ArrowLeft"){
      e.preventDefault();seekTo(clock()+(e.key==="ArrowLeft"?-5:5));
    }
  });
  function resize(){stage?.resize();refresh()}
  new ResizeObserver(resize).observe(stageCanvas.parentElement!);
  document.addEventListener("visibilitychange",()=>{
    if(document.hidden&&slow){freeze();seekTo(clock())}
    else refresh();
  });
  const chapters:[number,string,string][]=[
    [5,"First entry","The C grows into a leap across the strings."],
    [26,"Up an octave","The player takes the high route through the falling run."],
    [40,"Two calls","A rising phrase returns with more weight."],
    [79,"From low C","Three quick grace notes launch a leap up the strings."],
    [125,"At the heel","A shift up the neck reaches C♯6."],
    [147,"Two strings","Pairs alternate with the open D, then the open G."],
    [206,"The line returns","The opening gesture reappears in the lower register."],
    [231,"Last breath","The last three Cs fade into the hall."]
  ];
  for(const [bar,title,detail] of chapters){
    const start=m.heads.find(h=>h[1]===bar&&h[7])![0]/1000;
    const b=document.createElement("button");
    b.innerHTML="<small>"+timecode(start)+" &nbsp; / &nbsp; Bar "+bar+"</small><b>"+title+"</b><span>"+detail+"</span>";
    b.onclick=()=>{
      seekTo(start-.12);run();
      byId("desk").scrollIntoView({block:"start"});
    };
    byId("chapters").append(b);
  }
  buttons();
  attach(13.65,false);
  play.disabled=false;
  try{
    const module=await import("./stage");
    stage=await module.stage(stageCanvas,byId("renderer"),m,refresh);
    refresh();
  }catch(e){
    renderProblem="3D unavailable · sound and measurements work";
    issue(e);refresh();
  }
}
void init().catch(e=>{issue(e);loading.textContent="The performance could not load. Reload to retry."});
