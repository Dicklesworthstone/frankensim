import {pitch,scope,gold,mint,blue,rose,clamp,paper,energyPlot,directivity,climbPlot} from "./observatory.ts";
import {shape,orbit,waterfall,fingers} from "./atlas.ts";
import {book,wallAt,type Recording} from "./studyArchive.ts";
import type {View} from "./model.ts";
import {seatNames} from "./inspector.ts";

export type Lens=Exclude<View,"radiation">|"work"|"space"|"spectrum"|"sweep"|"player";
type Channel=[string,number,number,string,string,number];
type Lesson={title:string;description:string;scale:string;signals:Channel[]};
const sound:Channel=["Sound pressure",-1,1000,"mPa",blue,2];
const wind:Channel=["Windway inlet",0,1,"Pa",gold,1];
const drive:Channel=["Edge force",10,1000,"mN",mint,1];
const jet:Channel=["Jet tip",7,1000,"mm",gold,2];
const local:Channel=["Bore pressure",16,1,"Pa",gold,1];
const lessons:Record<Lens,Lesson>={
  player:{title:"Anatomy",scale:"Model",description:"",signals:[]},
  whistle:{title:"How breath becomes a note",scale:"Live traces",
    description:"The player blows into a narrow windway. The jet swings across a sharp edge and pushes air in the window. Follow one push from the mouth to the listener.",
    signals:[wind,drive,sound]},
  holes:{title:"A roll in six fingers",scale:"800 ms",
    description:"An upper finger lifts for a cut. A lower one taps for a strike. The two interruptions divide a single long note. Read from the left index finger down to the right ring finger.",
    signals:[["Flow at hole 4",160,1e6,"mL/s",mint,1]]},
  edge:{title:"The edge feeds back",scale:"12 ms",
    description:"Sound in the bore nudges the jet sideways. That bend travels to the labium and changes the force on the window. The loop below pairs the jet tip with the returning flow.",
    signals:[jet]},
  column:{title:"Where pressure barely changes",scale:"111 points",
    description:"Drag the pressure surface. Each ridge tracks a crest along the bore. Time runs from the back towards you. Find a quiet stripe, then probe it below. The blue envelope spans 2.67 ms.",
    signals:[local]},
  work:{title:"Who pushes whom?",scale:"24 ms",
    description:"Force times air velocity gives power. Green adds energy to the window air. Orange takes it away. The edge can do both during a cycle. Vortices only take energy away.",
    signals:[["Vortex work",11,1000,"mW",rose,3]]},
  space:{title:"Where does the sound go?",scale:"24 ms",
    description:"Try Broadside, then Foot side on the same high note. Waves leaving the window, holes and foot can reinforce or cancel. The line points to the selected one-metre microphone.",
    signals:[sound]},
  spectrum:{title:"The colour of a note",scale:"1.38 s",
    description:"A moving ridge is a changing pitch. Fainter parallel ridges are overtones. A short vertical streak can reveal a tongue or finger attack. Point at a frequency to measure it.",
    signals:[sound]},
  sweep:{title:"One breath, two octaves",scale:"9 seconds",
    description:"Hold three holes open. Raise the breath pressure, then ease back. The note jumps up and stays high past the pressure where it first jumped. Compare the two passes near 559 Pa at the windway.",
    signals:[wind]},
};
export const cameraFor=(lens:Lens):View=>lens==="player"?"holes":lens==="work"?"edge":lens==="space"?"radiation":lens==="spectrum"?"whistle":lens==="sweep"?"column":lens;
const get=(id:string)=>document.getElementById(id)!;
export function instruction(a:Recording,seek:(time:number)=>void,change:()=>void,
  focus={probe:38,hole:4}){
  const diagram=get("diagram") as HTMLCanvasElement;
  const actions=get("actions");
  const heat=waterfall(a);
  const stock=[book(a.id).source.wall,book(a.id,true).source.wall];
  const flex=Array.from(get("flexure").querySelectorAll(".flex-row"),el=>({
    bar:el.querySelector("i")!,value:el.querySelector("output")!,
  }));
  function flexure(k:number){
    const pa=a.rms(k,probe);
    const local=stock.map(w=>wallAt(a.g,w,probe,pa));
    const region=local[0]!.region,largest=Math.max(...local.map(r=>r.nm));
    get("region").textContent="At the "+region;
    get("ordinary").textContent=region==="head"?"Polymer":region==="socket"?"Both layers":"Brass";
    flex.forEach(({bar,value},i)=>{
      const nm=local[i]!.nm;
      bar.style.width=(largest?100*nm/largest:0)+"%";
      value.textContent=nm.toFixed(3)+" nm";
    });
  }
  let lens:Lens="whistle",probe=focus.probe,pick=-1,hole=focus.hole;
  const rows=Array.from({length:3},()=>{
    const root=document.createElement("div");root.className="scope";
    root.innerHTML='<div class="name"><span></span><output></output></div><div class="signal"><canvas></canvas></div><div class="scale"><span></span><span></span></div>';
    return {root,canvas:root.querySelector("canvas")!,name:root.querySelector(".name span")!,
      value:root.querySelector("output")!,caption:root.querySelector(".scale span")!,unit:root.querySelector(".scale span:last-child")!};
  });
  get("scopes").replaceChildren(...rows.map(r=>r.root));
  function button(title:string,action:()=>void){
    const b=document.createElement("button");b.textContent=title;b.onclick=action;actions.append(b);return b;
  }
  function show(next:Lens){
    lens=next;
    const lesson=lessons[lens];
    get("measure").hidden=next==="whistle";
    get("flexure").hidden=next!=="column";
    get("chapter").textContent=({whistle:"01 · Air",player:"Anatomy · Player",holes:"02 · Articulation",edge:"03 · Feedback",column:"04 · Resonance",work:"05 · Energy",space:"06 · Direction",spectrum:"07 · Sound",sweep:"Experiment · Memory"})[lens];
    get("lesson").textContent=lesson.title;
    get("span").textContent=lesson.scale;
    get("explain").textContent=lesson.description;
    actions.replaceChildren();
    if(next==="sweep"){
      button("Rising →",()=>seek(731/375));
      button("← Falling",()=>seek(2176/375));
      // Leave a short audible lead-in on both sides of the transition.
      button("Before jump ↑",()=>seek(2.28));
      button("Before jump ↓",()=>seek(6.06));
    }
    if(next==="column"){
      for(const [label,index] of [["Head",2],["Socket",7],["Tube",38]] as const)
        button(label,()=>{probe=index;change();});
    }
    if(next==="holes")for(let i=1;i<=6;i++){
      const b=button((i<=3?"L":"R")+(1+(i-1)%3),()=>{hole=i;show("holes");change();});
      b.setAttribute("aria-pressed",String(i===hole));
    }
    rows.forEach((r,j)=>{r.root.hidden=j>=lesson.signals.length;});
    diagram.style.cursor=next==="spectrum"||next==="column"?"crosshair":"default";
  }
  diagram.onpointermove=diagram.onpointerdown=e=>{
    const rect=diagram.getBoundingClientRect();
    if(lens==="spectrum")pick=clamp((e.clientY-rect.top-28)/(rect.height-53));
    else if(lens==="column")probe=Math.round(clamp((e.clientX-rect.left-12)/(rect.width-26))*110);
    else return;
    change();
  };
  diagram.onpointerleave=()=>{if(pick>=0){pick=-1;change();}};
  function draw(frame:number,k:number,side:number,j:number,detail?:Float32Array,partials=false){
    if(lens==="edge")get("span").textContent=detail?"3 ms":"12 ms";
    const p=paper(diagram);
    const listener=side<0?"Near mic":side>=2?seatNames[side-2]!+" · 1 m":side?"Right mic":"Left mic";
    switch(lens){
      case "sweep":climbPlot(p,a,k);break;
      case "holes":fingers(p,a,k);break;
      case "column":shape(p,a,k,frame,probe);flexure(k);break;
      case "edge":orbit(p,a,frame,detail?j:undefined);break;
      case "work":energyPlot(p,a,k);break;
      case "space":directivity(p,a,k,side);break;
      case "spectrum":heat(p,j,side,pick,partials);break;
    }
    const row=detail??a.sample(frame);
    // Pitch is measured at the instrument, independently of the hall.
    // A cold seek can straddle two checkpoints. Wait for the whole lag window.
    const measure=lens==="whistle"||lens==="sweep";
    const ready=a.hasAudio(Math.floor((j-432)/48000),-1)&&a.hasAudio(Math.floor((j+541)/48000),-1);
    const hz=measure&&ready?pitch(a.mic,j):0;
    const reading=hz?Math.round(hz)+" Hz":"No stable pitch";
    const tags:Record<Lens,string>={
      player:"Anatomy",
      whistle:"Near mic  ·  "+(ready?reading:"…")+"  ·  drag to rotate",
      edge:detail?"Jet · step 20.83 µs":"Jet · step 166.67 µs",
      column:"Pressure  ·  blue −1 kPa   gold +1 kPa",
      work:"Force arrows · 9 px/mN, capped",
      holes:"Flow out in mL/s  ·  area open below",
      space:"Free field  ·  ±0.4 Pa  ·  6 kHz",
      spectrum:listener+"  ·  −75 to 0 dB",
      sweep:(row?row[0]!.toFixed(1)+" Pa  ·  ":"")+reading,
    };
    get("context").textContent=tags[lens];
    for(const [i,[name,index,factor,unit,color,digits]] of lessons[lens].signals.entries()){
      const r=rows[i]!;
      const id=lens==="column"?16+probe:lens==="holes"?164-hole:index;
      const slow=id===0;
      const half=slow?90:id===-1?576:72;
      const values=Array.from({length:2*half+1},(_,v)=>{
        const d=v-half;
        if(id===-1)return factor*a.pressure(j+d,side);
        if(slow){
          // The surrounding 480 ms use the packet overview. Its first
          // sample can differ from the selected instant during an attack.
          return factor*(d===0&&row?row[0]!:a.summary[8*clamp(k+d,0,a.n-1)]!);
        }
        const sample=detail?a.instant(j+d):a.sample(frame+d);
        if(!sample)return NaN;
        return factor*sample[id]!*(lens==="work"?sample[6]!/(a.g[19]!*a.g[20]!):1);
      });
      let max=1e-5;
      for(const v of values)if(Number.isFinite(v))max=Math.max(max,Math.abs(v));
      const limit=slow?Math.max(1500,Math.ceil(max/100)*100):Math.max(.001,Math.ceil(max*10)/10);
      r.value.style.color=color;
      r.value.textContent=Number.isFinite(values[half])?values[half]!.toFixed(digits)+" "+unit:"…";
      r.name.textContent=lens==="holes"?"Flow at hole "+hole:name;
      r.caption.textContent=slow?"480 ms · breath":id===-1?"24 ms · "+listener:detail?"3 ms · 48 kHz":"24 ms · 6 kHz";
      r.unit.textContent="±"+Number(limit.toFixed(3))+" "+unit;
      scope(r.canvas,values,color,limit);
    }
  }
  return {show,draw,probe:()=>probe,focus:()=>({probe,hole})};
}
