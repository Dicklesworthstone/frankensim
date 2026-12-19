import {tryRoll,type Recording} from "./studyArchive.ts";
import type {Stroke} from "./rollExperiment.ts";
import {copyPressure} from "./listening.ts";
import {gold,mint,milk,muted,paper,trace} from "./observatory.ts";
import {columns} from "./take.ts";

type Trial=Awaited<ReturnType<typeof tryRoll>>;

export function present(dialog:HTMLDialogElement){
  // Explorer grows the frame to the full height of the score. A native
  // modal centres in that frame, often above the visible part of the page.
  const host=window.frameElement;
  function reveal(){
    if(!host||!dialog.open)return;
    const outer=host.ownerDocument.defaultView!;
    let top=0;
    for(const bar of host.ownerDocument.querySelectorAll("header.site,nav.tabs")){
      const style=outer.getComputedStyle(bar);
      if(style.position==="sticky"||style.position==="fixed")
        top=Math.max(top,(parseFloat(style.top)||0)+bar.getBoundingClientRect().height);
    }
    const available=outer.innerHeight-top;
    dialog.style.maxHeight="min(94dvh, "+Math.max(120,available-20)+"px)";
    const box=dialog.getBoundingClientRect();
    const y=host.getBoundingClientRect().top+box.top;
    if(y<top+6||y+box.height>outer.innerHeight-6)
      outer.scrollBy({top:y-top-(available-box.height)/2,behavior:"instant"});
  }
  if(host){
    new ResizeObserver(reveal).observe(dialog);
    // The host sets the frame's height after the new score layout is
    // measured. Its second resize moves the modal even at a fixed height.
    window.addEventListener("resize",reveal);
    const outer=host.ownerDocument.defaultView!;
    const detach=()=>outer.removeEventListener("resize",reveal);
    dialog.addEventListener("close",detach);
    window.addEventListener("pagehide",detach);
  }
  return ()=>{
    dialog.showModal();reveal();
    host?.ownerDocument.defaultView?.addEventListener("resize",reveal);
  };
}

export function playTrial(ctx:AudioContext,mic:Float32Array,done:(error?:unknown)=>void){
  if(ctx.sampleRate!==48000)throw Error("The audio device must accept 48 kHz.");
  const b=ctx.createBuffer(1,mic.length,48000);
  copyPressure(b.getChannelData(0),0,mic,-1,0,mic.length);
  const node=ctx.createBufferSource();node.buffer=b;node.connect(ctx.destination);
  window.frameElement?.dispatchEvent(new Event("studio-play"));
  const start=(Math.ceil(ctx.currentTime*128)+2)/128;
  let live=true;
  node.onended=()=>{if(live)done();};
  node.start(start);
  void ctx.resume().catch(e=>{if(live)done(e);});
  return {sample:()=>Math.max(0,Math.floor((ctx.currentTime-start)*48000)),
    stop(){live=false;node.onended=null;node.stop();node.disconnect();}};
}

// All times in the chart are relative to the restored checkpoint, in
// control ticks. Show both solutions on the same axes even at low levels.
export function workshop(context:()=>AudioContext){
  const get=(id:string)=>document.getElementById(id)!;
  const dialog=get("workshop") as HTMLDialogElement;
  const show=present(dialog);
  const canvas=get("comparison") as HTMLCanvasElement;
  const message=get("difference");
  const button=(id:string)=>get(id) as HTMLButtonElement;
  const original=button("as-played"),edit=button("as-edited"),end=button("silence");
  const modes=dialog.querySelectorAll<HTMLButtonElement>("[data-mode]");
  const slider=(id:string)=>get(id) as HTMLInputElement;
  const cut=slider("cut"),strike=slider("strike"),width=slider("width");
  let mode:Stroke["mode"]="straight";
  let a:Recording,first=0,length=0,revision=0,timer=0,frame=0;
  let baseline:Promise<Trial>|undefined,before:Trial|undefined,after:Trial|undefined;
  let voice:ReturnType<typeof playTrial>|undefined;
  function draw(cursor=-1){
    if(!dialog.open)return;
    const p=paper(canvas),{w,h,line,label}=p;
    if(!before||!after)return;
    const x=(i:number)=>54+(w-68)*i/length;
    const height=h*.155;
    for(const [y,name] of [[.25,"L3"],[.5,"R1"],[.74,"Mic"]] as const){
      label(name,10,h*y-height*.5,milk);
      line(x(0),h*y,x(length),h*y);
    }
    label("open ↑",9,13,muted);
    label("G",x(0),13,milk);
    label("0 ms",x(0),h-11);
    label(Math.round(length/0.375)+" ms",x(length),h-11,muted,"right");
    for(let ms=100;ms<length/.375;ms+=100){
      const t=x(ms*.375);line(t,8,t,h-21);
      if(w>410&&ms+60<length/.375)label(ms+"",t,h-11,muted,"center");
    }
    // Retain the largest excursion of either sign in each 128-sample
    // bin. No downsampled signal is ever sent to the speaker.
    let peak=0;
    for(const data of [before,after])for(let i=first*128;i<(first+length)*128;i++)
      peak=Math.max(peak,Math.abs(data.mic[i]!));
    label("±"+peak.toFixed(2)+" Pa",x(length),h*.51+10,muted,"right");
    for(const data of [before,after]){
      const base=data===before,color=base?gold:mint;
      for(const [col,y] of [[155,.25],[154,.5]] as const)
        trace(p,length,i=>[x(i),h*y-height*data.rows[(first+i)*columns+col]!],color,base?4:1.8);
      for(let i=0;i<length&&peak>0;i++){
        let lo=0,hi=0;
        for(let k=(first+i)*128;k<(first+i+1)*128;k++){
          lo=Math.min(lo,data.mic[k]!);hi=Math.max(hi,data.mic[k]!);
        }
        line(x(i),h*.74-height*lo/peak,x(i),h*.74-height*hi/peak,color+"b8",base?2.3:1.3);
      }
    }
    if(cursor>=first&&cursor<first+length)line(x(cursor-first),4,x(cursor-first),h-18,milk,2);
  }
  function stop(){
    cancelAnimationFrame(frame);
    voice?.stop();voice=undefined;
    end.disabled=true;original.removeAttribute("aria-pressed");edit.removeAttribute("aria-pressed");
    draw();
  }
  function audition(take:Trial|undefined,trigger:HTMLButtonElement){
    if(!dialog.open||!take)return;
    stop();
    try{
      voice=playTrial(context(),take.mic,e=>{stop();if(e)message.textContent=String(e);});
      end.disabled=false;trigger.setAttribute("aria-pressed","true");
      const animate=()=>{
        if(!voice)return;
        draw(voice.sample()/128);frame=requestAnimationFrame(animate);
      };
      animate();
    }catch(e){stop();message.textContent=String(e);}
  }
  function update(){
    const token=++revision;
    clearTimeout(timer);after=undefined;stop();
    original.disabled=edit.disabled=true;
    for(const b of modes)b.setAttribute("aria-pressed",String(b.dataset.mode===mode));
    cut.disabled=mode==="straight"||mode==="tap";
    strike.disabled=mode==="straight"||mode==="lift";
    width.disabled=mode==="straight";
    for(const input of [cut,strike,width]){
      const ticks=input===width?input.valueAsNumber:Math.round(length*input.valueAsNumber/100);
      const value=(ticks/.375).toFixed(1)+" ms";
      input.setAttribute("aria-valuetext",value);
      dialog.querySelector("output[for="+input.id+"]")!.textContent=value;
    }
    message.textContent="Solving the air column…";
    timer=window.setTimeout(async()=>{
      const stroke={mode,cut:cut.valueAsNumber,strike:strike.valueAsNumber,width:width.valueAsNumber};
      try{
        baseline??=tryRoll(a,{...stroke,mode:"written"});
        const pair=await Promise.all([baseline,tryRoll(a,stroke)]);
        if(token!==revision)return;
        [before,after]=pair;
        const changed=after.mic.findIndex((v,i)=>v!==pair[0].mic[i]);
        message.textContent=changed<0?"The microphone samples match exactly.":
          "The first change reaches the mic "+((changed-first*128)/48).toFixed(2)+" ms into G.";
        original.disabled=edit.disabled=false;draw();
      }catch(e){
        if(token!==revision)return;
        baseline=undefined;message.textContent="Could not solve this roll. "+String(e);
      }
    },90);
  }
  for(const b of modes)b.onclick=()=>{mode=b.dataset.mode as Stroke["mode"];update();};
  for(const input of [cut,strike,width])input.oninput=update;
  original.onclick=()=>audition(before,original);edit.onclick=()=>audition(after,edit);
  end.onclick=stop;
  function close(){
    revision++;clearTimeout(timer);before=after=baseline=undefined;
    stop();if(dialog.open)dialog.close();
  }
  button("done").onclick=close;
  dialog.oncancel=close;
  new ResizeObserver(()=>{if(!voice)draw();}).observe(canvas);
  return {close,active:()=>dialog.open,open(record:Recording){
    a=record;
    const note=a.notes.find(n=>n.bar===1)!;
    first=note.start-375;length=note.end-note.start;
    show();update();
  }};
}
