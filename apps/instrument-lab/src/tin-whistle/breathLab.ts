import {tryBreath,type Recording} from "./studyArchive.ts";
import {arrivals,articulations,type Articulation,type Gesture,type Trial} from "./rehearsal.ts";
import {breathPlot,compareBores,hzText,type Pair} from "./breathPlot.ts";
import {playTrial,present} from "./workshop.ts";
import {labels} from "./annotations.ts";
import {overlays} from "./inspector.ts";
import {clamp} from "./observatory.ts";
import type {Inset,stage} from "./recitalStage.ts";
import {columns} from "./take.ts";
import {poseWidth} from "../windBoundary.ts";

type Cut="column"|"edge"|"holes"|"mouth";
type Scene=Awaited<ReturnType<typeof stage>>;
const get=(id:string)=>document.getElementById(id)!;
const button=(id:string)=>get(id) as HTMLButtonElement;
const input=(id:string)=>get(id) as HTMLInputElement;
const press=(b:HTMLElement,value:boolean)=>{
  if(b.getAttribute("aria-pressed")!==String(value))b.setAttribute("aria-pressed",String(value));
};
const put=(id:string,s:string)=>{if(get(id).textContent!==s)get(id).textContent=s;};
const strokes:Record<Articulation,[string,string,Cut]>={
  extend:["Shape tongue","Deepen the tongue stroke or hold it longer. Keep both finger movements.","edge"],
  tongue:["Tongue only","Keep the original tongue stroke and hold the B fingering. Listen for a break without a pitch turn.","mouth"],
  fingers:["Fingers only","Leave the tongue down. Strike with the left middle finger, then lift the index finger for a cut.","holes"],
  strike:["Strike","Tap the open hole with the left middle finger. Watch L2 close and listen for the dip.","holes"],
  cut:["Cut","Lift the left index finger briefly. Watch L1 open and listen for the upward flick.","holes"],
  slur:["Slur","Keep the tongue down and the B fingering still. Can the breath alone separate the notes?","holes"],
};

function fields(a:Recording,t:Trial){
  const at=(rows:Float32Array,i:number)=>i>=0&&i*columns<rows.length?
    rows.subarray(i*columns,(i+1)*columns):undefined;
  function player(i:number){
    if(t.rig&&i>=0&&i*poseWidth<t.motion.length)
      return {rig:t.rig,pose:t.motion.subarray(i*poseWidth,(i+1)*poseWidth)};
  }
  return {...a,player,sample:(i:number)=>at(t.rows,i),instant:(j:number)=>at(t.detail,j-t.start),
    rms:(k:number,i:number)=>t.rms[k*111+i]!};
}

export function breathLab(context:()=>AudioContext,restore:()=>void){
  const dialog=get("breath-lab") as HTMLDialogElement,show=present(dialog);
  const dock=get("air-section"),body=get("stage"),ink=get("trace");
  const drive=input("drive"),hold=input("hold"),depth=input("depth"),time=input("inspect-time");
  const chart=get("paths") as HTMLCanvasElement,plot=breathPlot(chart);
  const phrases=dialog.querySelectorAll<HTMLButtonElement>("[data-phrase]");
  const cuts=dialog.querySelectorAll<HTMLButtonElement>("[data-cut]");
  const timing=dialog.querySelector<HTMLElement>(".timing")!;
  const pads=document.createElement("div");
  pads.className="cluster lab-pads";pads.setAttribute("role","group");
  pads.setAttribute("aria-label","Inspect the fingers");
  let pad=0;
  for(const [i,label] of [[0,"Grip"],[2,"L2 · Strike"],[1,"L1 · Cut"]] as const){
    const b=document.createElement("button");
    b.textContent=label;b.dataset.pad=String(i);
    b.onclick=()=>{pad=i;draw();};
    pads.append(b);
  }
  dock.after(pads);
  const choices=document.createElement("div");
  choices.className="articulations";
  choices.setAttribute("role","group");choices.setAttribute("aria-label","Articulation for B");
  timing.before(choices);
  let articulation:Articulation="extend";
  for(const kind of articulations){
    const b=document.createElement("button");
    b.textContent=strokes[kind][0];b.dataset.articulation=kind;
    b.onclick=()=>{
      if(kind===articulation)return;
      articulation=kind;pad=kind==="strike"?2:kind==="cut"?1:0;
      select(1);change(strokes[kind][2]);update();
    };
    choices.append(b);
  }
  const controls=overlays();
  controls.nodes=true;
  let a:Recording,scene:Scene,bar:Gesture["bar"]=0,cut:Cut="column";
  let pair:Pair|undefined,views:Recording[]=[];
  let j=0,which:0|1=0,zoom=false,serial=0,timer=0,frame=0,busy=false;
  let voice:ReturnType<typeof playTrial>|undefined;
  let pending:(()=>Promise<void>)|undefined;
  let marks:ReturnType<typeof arrivals>=[];
  let point=-1;
  const active=()=>dialog.open;
  const inset:Inset=(...args)=>{
    if(!pair)return;
    if(cut==="column"){
      compareBores(pair,Math.floor(j/128),a.g[8]!*1000,marks[point]?.col)(...args);
    }else labels(views[which]!,Math.floor(j/8),0,true,false,controls,j,-1)(...args);
  };
  function draw(){
    if(!pair||!active())return;
    const t=pair[which],v=views[which]!;
    const detail=v.instant(j),step=Math.floor(j/8);
    const row=detail??v.sample(step)!;
    const body=cut==="holes"||cut==="mouth"?v.player(step):undefined;
    pads.hidden=cut!=="holes"||!body;
    if(!pads.hidden)for(const b of pads.querySelectorAll("button"))press(b,Number(b.dataset.pad)===pad);
    time.value=String(j);
    time.setAttribute("aria-valuetext",(j/48).toFixed(3)+" milliseconds");
    put("at-sample",(j/48).toFixed(3)+" ms · "+(detail?"48":"6")+" kHz"+(body&&detail?" · body 6 kHz":""));
    dialog.dataset.sample=String(j);
    dialog.dataset.branch=which?"B":"A";
    if(point>=0){
      const marker=marks[point]!,offset=(j-pair[0].start)*columns+marker.col;
      if(offset>=0&&offset<pair[0].detail.length){
        const delta=pair[1].detail[offset]!-pair[0].detail[offset]!;
        put("arrival-info","B − A here is "+(delta===0?"0":delta.toExponential(3))+" Pa. Step back once from a marker to check equality.");
      }else clearPoint();
    }
    const k=Math.floor(j/128);
    const tip=(row[7]!-a.g[26]!)*1000;
    const title=cut==="mouth"&&body?"Tongue gap "+body.pose[83]!.toFixed(2)+" mm² · Contact "+body.pose[86]!.toFixed(2)+" N":
      cut==="edge"?"Jet tip "+Math.abs(tip).toFixed(3)+" mm "+(tip<0?"below":"above")+" the blade. Deflection starts at the windway axis.":
      cut==="holes"?[5,4].map(h=>"L"+(6-h)+" "+Math.round(row[152+h]!*100)+"% open · "+
        (row[158+h]!*1e6).toFixed(1)+" mL/s").join(" · "):
      "Compare A and B below. Drag the surface to follow a crest.";
    put("field-key",(which?"B":"A")+" · Drive "+Math.round(t.inputs[k*2]!)+" Pa · Inlet "+
      Math.round(row[0]!)+" Pa · "+title);
    plot.draw(pair,j,zoom,cut==="holes"&&bar?"fingers":cut==="mouth"&&body?"mouth":"air");
    scene.show(cut==="mouth"?"holes":cut,row,true,cut==="column"?age=>{
      const s=j-age*8;
      return s%8===0?v.sample(s/8):v.instant(s);
    }:undefined,body?{...body,region:cut==="mouth"?"mouth":pad?"pad":"grip",hole:pad||2,labels:true}:undefined);
  }
  function halt(){
    cancelAnimationFrame(frame);
    voice?.stop();voice=undefined;
    for(const id of ["hear-a","hear-b","drift"])press(button(id),false);
    button("quiet").disabled=true;
  }
  function select(i:0|1){
    which=i;
    press(button("inspect-a"),!which);press(button("inspect-b"),!!which);
  }
  function focus(on:boolean){
    zoom=on;press(button("detail"),on);
    if(!pair)return;
    time.min=String(on?pair[0].start:0);
    time.max=String(on?pair[0].start+pair[0].detail.length/columns-1:pair[0].mic.length-8);
  }
  function locate(index:number){
    if(!pair)return;
    const t=pair[0];
    j=clamp(Math.round(index),0,t.mic.length-1);
    if(j<t.start||j>=t.start+t.detail.length/columns){
      if(zoom)focus(false);
      j-=j%8;
    }
    draw();
  }
  function goto(index:number){halt();locate(index);}
  function later(){
    if(!pair)return;
    goto((pair[0].release+(bar?32:172))*128);
  }
  // Land on the measured constriction or lift. The edge of the motor
  // command is too early to see the loaded pad clear the rim.
  function inspect(t:Trial){
    if(articulation==="strike"||articulation==="cut"||articulation==="tongue"){
      let best=-Infinity,at=t.start;
      for(let i=t.start/8;i<(t.start+t.detail.length/columns)/8;i++){
        const v=articulation==="tongue"?-t.motion[i*poseWidth+83]!:
          articulation==="strike"?-t.rows[i*columns+156]!:t.rows[i*columns+157]!;
        if(v>best){best=v;at=i*8;}
      }
      locate(at);
    }else if(bar)locate((t.release+4)*128);else later();
  }
  function play(i:0|1){
    if(!pair)return;
    halt();select(i);clearPoint();focus(false);
    try{
      voice=playTrial(context(),pair[i].mic,error=>{
        halt();
        if(error)put("verdict",String(error));else later();
      });
      press(button(i?"hear-b":"hear-a"),true);button("quiet").disabled=false;
      const advance=()=>{
        if(!voice)return;
        locate(voice.sample());frame=requestAnimationFrame(advance);
      };
      advance();
    }catch(error){halt();put("verdict",String(error));}
  }
  function change(next:Cut){
    cut=next;
    for(const b of cuts)press(b,b.dataset.cut===cut);
    scene.adjust(0);draw();
  }
  function step(d:number){
    if(!pair)return;
    const start=pair[0].start,end=start+pair[0].detail.length/columns;
    const fine=d>0?j>=start&&j<end:j>start&&j<=end;
    goto(j+d*(fine?1:8));
  }
  function outcome(takes:Pair){
    const [a,b]=takes;
    if(!bar){
      const k=a.release+172,x=a.frequencies[k]!,y=b.frequencies[k]!;
      const verdict=!x||!y?"No clear period on at least one path":
        Math.max(x,y)>1.5*Math.min(x,y)?"Two registers persist":"The notes converge";
      return verdict+" · "+hzText(x)+" and "+hzText(y)+" at "+Math.round(k/.375)+" ms";
    }
    const i=a.mic.findIndex((x,n)=>x!==b.mic[n]);
    if(i<0)return "Every microphone sample matches. Try a longer or deeper closure.";
    const k=a.release+4;
    return "10.7 ms into the reply · A "+hzText(a.frequencies[k]!)+" · B "+hzText(b.frequencies[k]!);
  }
  function clearPoint(){
    point=-1;
    put("arrival-info","Time from the first changed gesture to each probe’s first unequal reading. "+
      (marks.length&&!marks.some(m=>m.col===0)?"Inlet pressure stays identical. ":"")+"Even inaudible differences count.");
    for(const b of get("arrival-buttons").children)press(b as HTMLElement,false);
  }
  function markers(takes:Pair){
    marks=bar?arrivals(...takes):[];
    get("arrivals").hidden=!marks.length;
    const buttons=get("arrival-buttons");
    buttons.replaceChildren();
    for(const [i,mark] of marks.entries()){
      const b=document.createElement("button");
      const name=mark.col===0?"Inlet":mark.col===56?Math.round(a.g[8]!*1000*40/110)+" mm":mark.col===126?"Foot":"Mic";
      b.textContent=name+
        " · "+(mark.elapsed/48).toFixed(3)+" ms";
      b.onclick=()=>{
        clearPoint();change(mark.col===0?"edge":"column");
        point=i;press(b,true);focus(true);goto(mark.sample);
      };
      buttons.append(b);
    }
    clearPoint();
  }
  function lock(value:boolean){
    dialog.setAttribute("aria-busy",String(value));
    for(const b of dialog.querySelectorAll<HTMLButtonElement>(".lab-desk button"))b.disabled=value;
    time.disabled=value;button("quiet").disabled=true;
  }
  // Coalesce rapid slider edits. Keep at most one pair in the worker,
  // discard abandoned results, and never audition a stale pressure trace.
  async function pump(){
    if(busy||!pending)return;
    const run=pending;pending=undefined;busy=true;
    try{await run();}finally{busy=false;void pump();}
  }
  function update(){
    const id=++serial;
    halt();clearTimeout(timer);pending=undefined;pair=undefined;views=[];
    get("arrivals").hidden=true;marks=[];point=-1;
    lock(true);plot.clear();
    pads.hidden=true;choices.hidden=!bar;timing.hidden=articulation!=="extend";
    for(const b of choices.querySelectorAll("button"))press(b,b.dataset.articulation===articulation);
    drive.disabled=!!bar;depth.disabled=!hold.valueAsNumber;
    for(const b of phrases){
      b.hidden=!a.room&&b.dataset.phrase!=="0";
      press(b,Number(b.dataset.phrase)===bar);
    }
    for(const slider of [drive,hold,depth]){
      const value=slider===drive?(bar?"score":drive.value+" Pa"):slider===hold?
        (hold.valueAsNumber/.375).toFixed(1)+" ms":depth.value+"%";
      slider.setAttribute("aria-valuetext",value);
      dialog.querySelector("output[for="+slider.id+"]")!.textContent=value;
    }
    put("question",bar===26?"How does a forked C fall to B?":bar?"What separates two high Bs?":"One drive, two notes?");
    put("challenge",bar?"A plays the score into bar "+(bar+1)+". B keeps the same breath. "+strokes[articulation][1]:
      "Start gently at 230 Pa or firmly at 1,000 Pa. Hold three holes open and meet at the same drive. Can you still hear where each note began?");
    put("hear-a",bar?"▶ A · Score":"▶ A · Gentle");
    put("hear-b",bar?"▶ B · "+(articulation==="extend"?"Edited":strokes[articulation][0]):"▶ B · Firm");
    put("release",bar?"Reply":hold.valueAsNumber?"Release":"600 ms");
    put("try-next",bar?"A narrows the passage for "+(bar===26?"48.0":"42.7")+" ms and starts to release 16 ms early. Choose Mouth for the gap under load or Fingers for the two holes. A gap in the Hz trace means no clear period.":
      "Try 560 Pa, then 680 Pa with a 32 ms closure on both paths. Compare when each jet settles. A gap in the Hz trace means no clear period.");
    put("verdict","Solving both air columns…");put("field-key","");put("at-sample","");
    const gesture={bar,articulation,pressure:drive.valueAsNumber,width:hold.valueAsNumber,closure:depth.valueAsNumber};
    timer=window.setTimeout(()=>{
      pending=async()=>{
        try{
          const trials=await Promise.all([tryBreath(a,gesture,false),tryBreath(a,gesture,true)]);
          if(id!==serial)return;
          pair=trials;views=pair.map(t=>fields(a,t));
          markers(pair);lock(false);focus(!!bar);
          put("verdict",outcome(pair));
          inspect(pair[1]);
        }catch(e){
          if(id!==serial)return;
          pair=undefined;lock(true);put("verdict","Could not solve. "+String(e));
        }
      };
      void pump();
    },110);
  }
  function choose(next:Gesture["bar"]){
    bar=next;articulation="extend";pad=0;select(bar?1:0);change(bar?"edge":"column");
    hold.value=bar?"20":"0";depth.value="100";drive.value="560";update();
  }
  for(const b of phrases)b.onclick=()=>choose(Number(b.dataset.phrase) as Gesture["bar"]);
  for(const b of cuts)b.onclick=()=>change(b.dataset.cut as Cut);
  for(const slider of [drive,hold,depth])slider.oninput=update;
  button("inspect-a").onclick=()=>{halt();select(0);draw();};
  button("inspect-b").onclick=()=>{halt();select(1);draw();};
  button("hear-a").onclick=()=>play(0);button("hear-b").onclick=()=>play(1);
  button("quiet").onclick=halt;
  button("release").onclick=()=>{clearPoint();if(pair)goto(pair[0].release*128);};
  button("settle").onclick=later;
  button("detail").onclick=()=>{
    if(!pair)return;
    halt();focus(!zoom);
    if(zoom&&!views[0]!.instant(j))locate(pair[0].release*128);else draw();
  };
  button("earlier").onclick=()=>step(-1);button("later").onclick=()=>step(1);
  button("drift").onclick=()=>{
    if(!pair)return;
    const playing=button("drift").getAttribute("aria-pressed")==="true";
    halt();if(playing)return;
    const from=j,start=performance.now();
    press(button("drift"),true);button("quiet").disabled=false;
    const advance=()=>{
      if(!pair)return;
      const next=from+(performance.now()-start)*48/400;
      locate(next);
      if(next>=pair[0].mic.length-1)halt();else frame=requestAnimationFrame(advance);
    };
    frame=requestAnimationFrame(advance);
  };
  chart.onclick=e=>{if(pair)goto(plot.index(e.clientX));};
  time.oninput=()=>goto(time.valueAsNumber);
  time.onkeydown=e=>{
    if(["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)){
      e.preventDefault();step(e.key==="ArrowLeft"||e.key==="ArrowDown"?-1:1);
    }
  };
  new ResizeObserver(()=>{plot.clear();draw();}).observe(chart);
  function close(){
    if(!active())return;
    serial++;pending=undefined;clearTimeout(timer);halt();pair=undefined;views=[];
    get("hall").after(body,ink);
    dialog.close();restore();
  }
  button("leave-lab").onclick=close;dialog.oncancel=close;
  return {active,close,inset,open(record:Recording,stage:Scene,phrase:Gesture["bar"]=0){
    a=record;scene=stage;
    put("specimen",(record.source.wall.aurum?"14K gold":"Brass")+" · "+
      (record.id==="clare"?"D":record.id==="cool"?"E♭ dry":"E♭ warm")+" · Near mic");
    dock.append(body,ink);show();choose(phrase);
  }};
}
