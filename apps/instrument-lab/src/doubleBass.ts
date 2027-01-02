import {catalogue,contactPage,findAt,frame,margin,materialNames,movement,names,pageAt,pitch,readTake,seatNames,timeLabel,
  type Frame,type Take} from "./doubleBassRecital";
import {Transport} from "./doubleBassTransport";
import {stage,type Stage,type Lens} from "./doubleBassStage";
import type {Layer} from "./celloHands";
import {fields,type Settings} from "./doubleBassFields";
import {Probes} from "./doubleBassProbes";
import {powerChart,powerViews,spectrumChart,fit,detail,quantities} from "./doubleBassCharts";

const id=<T extends HTMLElement=HTMLElement>(key:string)=>document.getElementById(key) as T;
const select=(k:string)=>id<HTMLSelectElement>(k);
const play=id<HTMLButtonElement>("play"),pos=id<HTMLInputElement>("position");
const caption=id("phrase"),info=id("info");
const ctx=(k:string)=>id<HTMLCanvasElement>(k).getContext("2d")!;
const hour=ctx("wave"),history=ctx("history"),strip=ctx("strip");
const views:Record<string,[Lens,string,Partial<Record<Lens,string>>]>={
  instrument:["body","A fingering changes the length of wire that can ring. Follow the amber trace to see how firmly the hair bears on it.",
    {full:"Full",body:"Body",scroll:"Scroll",back:"Back",badge:"Tailpiece"}],
  player:["full","The moving hand sets the length of each note. Look for the shift during the opening A, before the first stopped note sounds.",
    {full:"Stance",fingers:"Fingers",frog:"Grip",contact:"Hair"}],
  contact:["contact","Two strips of hair cross each string. Pause and step one 96 kHz sample to see one edge start to slip while the other still holds.",
    {contact:"Hair",frog:"Grip",pluck:"Pluck",bridge:"Notches"}],
  bridge:["bridge","Click a triangle to follow its largest principal strain. Amber shows extension, cyan compression. Flex magnifies the motion alone.",
    {bridge:"Bridge",body:"Body",contact:"Bow"}],
  modes:["table","These 32 modes move both plates. Play to see 24 ms RMS speed. Pause for the direction at one instant. Colour follows the current peak.",
    {table:"Table",back:"Back",body:"In the hall"}],
  power:["power","Positive work moves into the bridge. A negative excursion returns energy to the wire, even on a string the bow never touches.",{}],
  cut:["cut","The long bar stiffens the bass side of the table. The soundpost on the other side carries motion across to the back.",
    {cut:"Inside",back:"Outside",bridge:"Bridge"}],
  air:["waves","Touch the wave to measure its pressure. The arcs mark metres from the bass. F-holes isolates the two openings as one forward source.",
    {waves:"Oblique",above:"Overhead"}],
  spectrum:["body","Frequency runs up the chart. A brighter ridge means more pressure at your seat. Touch the chart to read one frequency band.",{}],
};

function buttons(where:string,key:string,choices:Record<string,string>,current:string,action:(k:string)=>void){
  id(where).replaceChildren(...Object.entries(choices).map(([k,name])=>{
    const b=document.createElement("button");
    b.dataset[key]=k;b.textContent=name;
    b.setAttribute("aria-pressed",String(k===current));
    b.onclick=()=>action(k);
    return b;
  }));
}
function active(key:string,value:string){
  document.querySelectorAll<HTMLButtonElement>("[data-"+key+"]").forEach(b=>{
    b.setAttribute("aria-pressed",String(b.dataset[key]===value));
  });
}
function pressed(key:string,on:boolean){id(key).setAttribute("aria-pressed",String(on));}

const size=fit;
function wave(t:Take,time:number,range?:[number,number]){
  const dim=size(hour);if(!dim)return;
  const {w,h}=dim,progress=time*w/t.seconds;
  if(range){
    hour.fillStyle="#e5b47725";
    hour.fillRect(w*range[0]/t.seconds,0,w*(range[1]-range[0])/t.seconds,h);
  }
  for(let x=0;x<w;x+=2){
    const a=Math.floor(t.peaks.length*x/w),b=Math.floor(t.peaks.length*(x+2)/w);
    let v=t.peaks[a]!;
    for(let i=a+1;i<b&&i<t.peaks.length;i++)v=Math.max(v,t.peaks[i]!);
    const height=Math.min(h,1+Math.sqrt(v)*h*1.45);
    hour.fillStyle=x<=progress?"#ffc376":"#82908a";
    hour.fillRect(x,(h-height)/2,1.25,height);
  }
  for(const [k,,p] of t.phrases){
    if(p>t.seconds)break;
    const movement=k===18||k===29;
    hour.fillStyle=movement?"#d2ded6b0":"#ffffff69";
    hour.fillRect(p*w/t.seconds,0,1,movement?h:4);
  }
  hour.fillStyle="#ffde9e";hour.fillRect(progress,0,1.8,h);
}

function scope(f:Frame,lane:number,view:string){
  id("probe-rate").textContent="200 Hz";
  id("unit").textContent="1 s · 5 ms steps";
  id("small").textContent="String contact";
  if(!id("strip-key").firstElementChild)id("strip-key").innerHTML="<i></i>Stick <i></i>Slip <i></i>Lift";
  const offset=16*lane;
  const support=view==="bridge",hand=view==="player";
  function sample(k:number){
    const row=k<0?f.preceding:f.record;
    if(!row)return 0;
    const at=k*236+156+(k<0?row.length:0);
    return support?Math.hypot(row[at+64+lane]!,row[at+68+lane]!):
      hand?row[at+offset+13]!:row[at+offset]!+row[at+offset+1]!;
  }
  const dim=size(history),j=Math.floor(f.step/480);
  if(dim){
    const {w,h}=dim;
    const mid=hand?h/2:h-2;
    const n=200;
    let peak=hand?.38:1.5;
    for(let k=j-n;k<=j;k++)peak=Math.max(peak,Math.abs(sample(k)));
    history.fillStyle="#7f928c33";
    for(let r=0;r<=8;r++)history.fillRect(Math.round(w*r/8),0,1,h);
    for(let r=0;r<=2;r++)history.fillRect(0,Math.round((h-2)*r/2),w,1);
    const tint=history.createLinearGradient(0,0,0,h);
    tint.addColorStop(0,"#ffbd6e54");tint.addColorStop(1,"#ffc77904");
    history.beginPath();history.moveTo(0,mid);
    for(let k=0;k<=n;k++){
      const at=j-n+k,y=sample(at)/peak;
      history.lineTo(k*w/n,mid-y*(mid-4));
    }
    history.strokeStyle="#ffc779";history.lineWidth=1.7;history.stroke();
    history.lineTo(w,mid);history.closePath();history.fillStyle=tint;history.fill();
  }
  const chart=size(strip),colors=["#3b4846","#8fe1c4","#ffc779","#e69674"];
  const state=(j:number,k:number)=>{
    const v=j<0?f.left?.at(j):j>=f.edges.length?f.right?.[j-f.edges.length]:f.edges[j];
    return v===undefined?-1:(v>>>(4*lane+2*k))&3;
  };
  if(chart){
    const {w,h}=chart,span=2304,start=f.step-span/2;
    strip.font="11px Menlo, monospace";
    for(let edge=0;edge<2;edge++){
      const y=edge*h*.52;
      strip.fillStyle="#aebbb6";strip.fillText(edge?"Board":"Bridge",0,y+16);
      let last=-1,x=0;
      for(let k=0;k<=span;k++){
        const t=start+k,next=k===span?-1:state(t,edge);
        if(last!==next){
          const end=55+(w-55)*k/span;
          if(last>=0){
            strip.fillStyle=colors[last]!;
            strip.fillRect(x,y+4,end-x+.24,h*.32);
          }
          last=next;x=end;
        }
      }
    }
    strip.fillStyle="#fff";strip.fillRect((55+w)/2-.75,0,1.5,h);
  }
  const word=["Lift","Stick","Slip","Slip"];
  const line=word[state(f.step,0)]+" · "+word[state(f.step,1)];
  id("touch").textContent=line;
  id("readout").textContent=names[lane]!;
  id("gauge").textContent=support?"Bridge reaction":hand?"Draw speed":"Bow force";
  id("value").textContent=sample(j).toFixed(hand?3:2)+(hand?" m/s":" N");
  id("sample").textContent="24 ms · 96 kHz";
}
function issue(e:unknown){
  console.error(e);
  info.textContent=e instanceof Error?e.message:"The requested view is unavailable.";
}

async function start(){
  let key="wood",take=await readTake(key),stageView:Stage|undefined;
  let view="instrument",pinned=-1,layer:Layer="skin",busy=0,lens:Lens="body";
  let painted=-1,raf=0,slow=0,cursor=0,stamp=0;
  const t=new Transport(take,()=>paint(true),issue);
  const diagram=ctx("diagram"),panel=id("field-tools");
  const settings:Settings={view,solo:-1,vectors:true,wire:true,bending:false,phase:true,holes:false,relief:true,chosen:6,
    lane:3,marks:true,axes:false,loads:true,distance:2};
  let fieldView:ReturnType<typeof fields>|undefined;
  let power=0,meter=0,hover=-1,queued=false;
  function refresh(){
    if(!queued){
      queued=true;
      requestAnimationFrame(()=>{queued=false;paint(true);});
    }
  }
  const bank=new Probes(refresh,issue),spectrum=spectrumChart(refresh,issue);
  diagram.canvas.onpointermove=e=>{
    if(view==="spectrum"){hover=e.clientY-diagram.canvas.getBoundingClientRect().top;refresh();}
  };
  diagram.canvas.onpointerleave=()=>{hover=-1;refresh();};
  const group=select("phrases"),seat=select("seat");
  function phrase(s:number){return findAt(take.phrases,s,r=>r[2]);}
  function sync(){
    document.getElementById("state")!.setAttribute("href",t.playing?"#icon-pause":"#icon-play");
    play.setAttribute("aria-label",t.playing?"Pause sonata":"Play sonata");
    play.setAttribute("aria-busy",String(t.loading));
    pressed("loop",!!t.loop);pressed("slow",!!slow);
  }
  function tick(){raf=0;paint(false);}
  let edgeRequest="";
  function paint(force:boolean){
    const s=slow?cursor:t.time,now=Math.floor(s*200);
    if(t.playing&&!raf)raf=requestAnimationFrame(tick);
    if(!force&&now===painted)return;
    painted=now;
    const f=frame(take,s);
    const n=phrase(s),[i,title]=take.phrases[n]!;
    const j=take.notes[findAt(take.notes,s,r=>r[0])]!;
    const sound=s>=j[0]&&s<j[1]?j[4].map(([lane,fret])=>pitch(take.tuning[lane]!+fret)).join(" + "):"";
    const current=(i<18?"I · Emptiness":i<29?"II · Anger":"III · Scream");
    if(caption.textContent!==title)caption.textContent=title;
    id("mode").textContent=current;
    group.value=String(n);
    id("clock").textContent=timeLabel(s);
    pos.value=String(s);
    if(force)sync();
    wave(take,s,t.loop);
    if(f){
      const zone=f.step<1152?0:f.step<96000?1:f.step>f.edges.length-1152?3:2;
      const request=key+"/"+f.page+"/"+zone;
      if(request!==edgeRequest){
        edgeRequest=request;
        margin(take,s,()=>{if(!t.playing)paint(true);},issue);
      }
      const lane=pinned>=0?pinned:f.primary;
      settings.lane=lane;
      bank.begin();
      const moving=t.playing||!!slow;
      if(view==="power")powerChart(diagram,take,f,bank,t.playing,lane,power);
      else if(view==="spectrum")spectrum(diagram,t,f,hover);
      else{
        scope(f,lane,view);
        if(take.fields&&view==="contact"){
          const trace=bank.contact(take,f,t.playing);
          if(trace)detail(trace,lane,meter);
        }
      }
      fieldView?.(take,settings,f,bank,moving,t.playing);
      id("waiting").hidden=!bank.missing;
      if(bank.missing)id("waiting").textContent=bank.error?"Measurement unavailable":"Reading measurements…";
      info.textContent=(sound?sound+"  ·  ":"")+s.toFixed(5)+" s  ·  "+take.modes.toLocaleString()+" modes";
      if(!diagram.canvas.hidden)return;
      stageView?.move(f,moving);
    }
  }
  function stopSlow(){
    if(!slow)return;
    cancelAnimationFrame(slow);slow=0;
    t.seek(cursor);
    sync();
  }
  function seek(at:number){stopSlow();t.seek(at);}
  function travel(direction:number){
    const p=take.phrases[phrase(slow?cursor:t.time)+direction];
    seek(p?p[2]:direction>0?take.seconds:0);
  }
  function toggle(){stopSlow();if(t.playing)t.pause();else t.play();sync();}
  function options(){
    panel.replaceChildren();
    function choose(title:string,options:string[],index:number,pick:(k:number)=>void){
      const sel=document.createElement("select");
      sel.setAttribute("aria-label",title);
      for(const [j,name] of options.entries())sel.add(new Option(name,String(j)));
      sel.value=String(index);
      sel.onchange=()=>{pick(+sel.value);refresh();};
      panel.append(sel);
    }
    function flag(key:string,text:string,current:boolean,change:(b:boolean)=>void){
      const button=document.createElement("button");
      button.textContent=text;button.id=key;
      panel.append(button);
      pressed(key,current);
      button.onclick=()=>{change(current=!current);pressed(key,current);refresh();};
    }
    if(view==="contact"){
      const why=()=>{id("finding").textContent=meter===6
        ?"Next change finds a touch or release. Amber shows the sideways pull, blue the normal force. The hand pose updates every 5 ms."
        :views.contact![1];};
      choose("Probe",quantities,meter,i=>{meter=i;why();});
      why();
    }
    if(view==="contact"||view==="cut")flag("marks","Labels",settings.marks,v=>{settings.marks=v;});
    if(view==="modes"&&take.fields){
      const picks=take.fields.hz.map((hz,j)=>String(j+1).padStart(2,"0")+" · "+hz.toFixed(2)+" Hz");
      choose("Plate mode",["All 32 modes",...picks],settings.solo+1,j=>{settings.solo=j-1;});
      flag("vectors","Vectors",settings.vectors,v=>{settings.vectors=v;});
    }
    if(view==="air"&&take.fields){
      const picks=take.fields.angles.map(x=>x===0?"Straight ahead":Math.abs(x)+"° "+(x<0?"left":"right"));
      if(!settings.holes)choose("Azimuth",picks,settings.chosen,j=>{settings.chosen=j;});
      flag("holes","F-holes",settings.holes,v=>{settings.holes=v;options();});
      flag("relief","Relief",settings.relief,v=>{settings.relief=v;});
    }
    if(view==="bridge"&&lens==="bridge"){
      flag("loads","Forces",settings.loads,v=>{settings.loads=v;});
      flag("strain","Strain",settings.phase,v=>{settings.phase=v;options();});
      if(settings.phase){
        flag("wire","Mesh",settings.wire,v=>{settings.wire=v;});
        flag("flex","Flex ×450",settings.bending,v=>{settings.bending=v;});
        flag("axes","Axes",settings.axes,v=>{settings.axes=v;});
      }
    }
    if(view==="power"){
      const describe=()=>{id("finding").textContent=[
        views.power![1],
        "The bow does work on the wire. Sliding turns some into heat. A plucking finger can add energy too. The bridge exchanges power with the body.",
        "The dot traces 120 ms at the selected notch. In the shaded quadrants force and velocity have the same sign. Lateral power goes into the bridge."
      ][power]!;};
      choose("Power view",powerViews,power,i=>{power=i;describe();});
      describe();
    }
    panel.hidden=!panel.childElementCount;
  }
  function look(name:string){
    view=name;
    settings.view=view;
    id("studio").dataset.panel=view;
    bank.retry();
    const plot=view==="power"||view==="spectrum";
    id("stage").style.visibility=plot?"hidden":"";
    diagram.canvas.hidden=!plot;
    id("strings").hidden=view==="spectrum";
    id("inspect").hidden=view==="spectrum";
    id("observation").textContent=view==="power"?"Power flow":view==="spectrum"?"Receiver pressure":"Live measurements";
    const [home,note,choices]=views[name]!;
    lens=home;
    id("tissues").hidden=view!=="player"&&view!=="contact";
    id("finding").textContent=note;
    options();
    active("view",name);
    buttons("lenses","lens",choices,lens,k=>{
      lens=k as Lens;active("lens",lens);options();stageView?.view(lens);paint(true);
    });
    stageView?.setCast(view==="player"||view==="contact",layer);
    stageView?.view(lens);
    paint(true);
  }
  buttons("tissues","layer",{skin:"Skin",tendons:"Tendons",bones:"Bones"},layer,k=>{
    layer=k as Layer;active("layer",layer);stageView?.setCast(true,layer);
  });
  async function switchTo(next:string,place:string){
    const request=++busy;
    stopSlow();
    id("material").setAttribute("aria-busy","true");
    try{
      const nextTake=key===next?take:await readTake(next);
      if(!nextTake.seats.includes(place))place="pair";
      await t.prepare(nextTake,place,t.time);
      if(request!==busy)return;
      if(nextTake!==take)stageView?.material(nextTake);
      key=next;take=nextTake;
      options();
      t.change(take,place);
      seat.value=place;
      active("take",key);
      paint(true);
    }catch(e){if(request===busy){seat.value=t.seat;issue(e);}}
    finally{if(request===busy)id("material").setAttribute("aria-busy","false");}
  }
  buttons("material","take",Object.fromEntries(Object.keys(catalogue.takes).map(k=>[k,materialNames[k]!])),key,k=>void switchTo(k,t.seat));
  for(const k of take.seats)seat.add(new Option(seatNames[k],k));
  seat.onchange=()=>void switchTo(key,seat.value);
  for(const [i,name,start] of take.phrases){
    if(start>=take.seconds)break;
    group.add(new Option(String(i).padStart(2,"0")+"   "+name,String(i-1)));
  }
  group.onchange=()=>seek(take.phrases[Number(group.value)]![2]);
  pos.max=String(take.seconds);
  pos.oninput=()=>seek(pos.valueAsNumber);
  id("length").textContent=timeLabel(take.seconds);
  id("loop").onclick=()=>{
    stopSlow();
    const n=phrase(t.time);
    t.repeat(t.loop?undefined:[n?take.phrases[n]![2]:0,Math.min(take.seconds,take.phrases[n+1]?.[2]??take.seconds)]);
    sync();
  };
  id("next").onclick=()=>travel(1);id("prev").onclick=()=>travel(-1);
  select("speed").onchange=()=>{stopSlow();t.tempo(+select("speed").value);};
  document.querySelectorAll<HTMLButtonElement>("[data-view]").forEach(b=>b.onclick=()=>look(b.dataset.view!));
  document.querySelectorAll<HTMLButtonElement>("[data-string]").forEach(b=>b.onclick=()=>{
    pinned=Number(b.dataset.string);active("string",String(pinned));paint(true);
  });
  const step=(k:number)=>{stopSlow();t.pause();seek((Math.round(t.time*96000)+k)/96000);};
  id("minus").onclick=()=>step(-1);
  id("plus").onclick=()=>step(1);
  let search=0;
  async function nextChange(task:number){
    stopSlow();t.pause();
    const now=frame(take,t.time);
    if(!now)return;
    const lane=pinned<0?now.primary:pinned,bit=4*lane;
    const start=t.time,initial=take,selected=pinned;
    if(view==="contact"&&meter===6&&take.fields){
      const tick=now.page*take.page*96000+now.step;
      const at=take.fields.contacts[lane]!.find(v=>v>tick);
      if(at!==undefined)seek(at/96000);
      else info.textContent="No further finger pass on "+names[lane]+".";
      return;
    }
    for(let i=now.page;i<take.files.edge!.length;i++){
      const bits=await contactPage(take,i);
      if(task!==search||slow||t.playing||take!==initial||t.time!==start||selected!==pinned)return;
      for(let j=i===now.page?now.step+1:0;j<bits.length;j++){
        if(((bits[j]!^now.bits)>>bit)&15){seek(i*take.page+j/96000);return;}
      }
    }
    await movement(initial,now.page);
    if(take===initial&&start===t.time)info.textContent="No further change on this string.";
  }
  id("next-change").onclick=()=>void nextChange(++search).catch(issue);
  id("slow").onclick=()=>{
    if(slow){stopSlow();return;}
    t.pause();cursor=t.time;stamp=performance.now();
    function slide(now:number){
      const next=Math.min(take.seconds,cursor+Math.min(200,now-stamp)/400000);
      stamp=now;
      if(frame(take,next))cursor=next;
      else void movement(take,pageAt(take,next)).catch(e=>{stopSlow();issue(e);});
      if(cursor===take.seconds){stopSlow();return;}
      slow=requestAnimationFrame(slide);paint(true);
    }
    slow=requestAnimationFrame(slide);sync();
  };
  id("wide").onclick=()=>{
    const wide=document.body.classList.toggle("wide");
    pressed("wide",wide);
  };
  id("home").onclick=()=>stageView?.view(lens);
  id("in").onclick=()=>stageView?.zoom(.78);
  id("out").onclick=()=>stageView?.zoom(1/.78);
  id("read").onclick=()=>{document.querySelector("details")!.open=true;};
  const guides:[number,string,string,string,number,number][]=[
    [.323,"The first catch","contact","One edge slips while the other grips the A. Step through a release at 96,000 samples per second.",3,0],
    [228.91,"A tremolo turns","power","The low B joins its octave. Find the energy that travels back into a string.",1,4],
    [358.405,"Off the string","contact","The right index catches the low E. Choose Next change to find the instant it lets go.",0,6],
    [385.82,"After the cry","modes","Change plates on the low E or choose a single resonance from the list.",0,4],
    [462.385,"Two hands","contact","A free finger plucks the open B as the bow sustains the upper voice.",1,6],
    [546.615,"Three fingers","contact","Watch the B, E and A hit the fingerboard in quick succession over the low E.",2,6],
  ];
  for(const [second,title,page,why,lane,probe] of guides){
    const button=document.createElement("button");
    const when=document.createElement("span"),heading=document.createElement("strong"),note=document.createElement("p");
    heading.textContent=title;note.textContent=why;when.textContent=timeLabel(second)+"  ↗";
    button.append(when,heading,note);
    button.onclick=()=>{
      stopSlow();t.pause();seek(second);
      pinned=lane;meter=probe;active("string",String(lane));look(page);
      if(probe===6)id("lenses").querySelector<HTMLButtonElement>("[data-lens=pluck]")?.click();
      id("studio").scrollIntoView({block:"center"});
    };
    id("landmarks").append(button);
  }
  document.addEventListener("keydown",e=>{
    if(e.code==="Escape"&&document.body.classList.contains("wide"))id("wide").click();
    if(e.target instanceof Element&&e.target.closest("button,input,select,summary,a,[role=button]"))return;
    if(e.code==="Space"&&!e.repeat){e.preventDefault();toggle();}
    if(e.key==="Home")stageView?.view(lens);
    if(e.key==="ArrowRight")step(1);
    if(e.key==="ArrowLeft")step(-1);
  });
  new ResizeObserver(()=>paint(true)).observe(id("studio"));
  look("instrument");
  const first=take;
  await movement(first,0);
  play.onclick=toggle;play.disabled=false;
  void t.prepare(take,t.seat,0).catch(issue);
  const model=await stage(id<HTMLCanvasElement>("stage"),id("renderer"),first,frame(first,0)!,issue);
  stageView=model;
  fieldView=fields(model,refresh);
  model.material(take);
  model.setCast(view==="player"||view==="contact",layer);
  model.view(lens);
  id("notice").hidden=true;
  paint(true);
}

start().catch(e=>{id("notice").textContent="Could not open this view";issue(e);});
