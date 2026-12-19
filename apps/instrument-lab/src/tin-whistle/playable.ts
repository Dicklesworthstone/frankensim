import processor from "./playable.worklet.js?raw";
import {fullScalePa,instrument} from "./take.ts";
import {book,solver} from "./studyArchive.ts";
import {present} from "./workshop.ts";
import {paper,pitch,mint,trace} from "./observatory.ts";
import type {stage} from "./recitalStage.ts";
import "./playable.css";

type Scene=Awaited<ReturnType<typeof stage>>;
type View="holes"|"edge"|"column";
const get=(id:string)=>document.getElementById(id)!;
const rows=[
  ["high-keys","QWERTY",["D6","E6","F♯6","G6","A6","B6"]],
  ["low-keys","ASDFGHJK",["D5","E5","F♯5","G5","A5","B5","C♯6","D6"]]
] as const;
const transposed:Record<string,string>={D:"E♭",E:"F","F♯":"G",G:"A♭",A:"B♭",B:"C","C♯":"D"};

export function playable(context:()=>AudioContext,restore:()=>void){
  const dialog=get("live") as HTMLDialogElement,show=present(dialog);
  const pressure=get("live-pressure") as HTMLInputElement;
  const keyboard=get("live-keys"),scope=get("live-wave") as HTMLCanvasElement;
  const help=get("live-help"),reading=get("live-reading");
  const holes=Array.from({length:6},()=>get("live-holes").appendChild(document.createElement("i")));
  const shortcuts=new Map<string,HTMLButtonElement>();
  const held=new Map<string,HTMLButtonElement>();
  let node:AudioWorkletNode|undefined,loaded:Promise<void>|undefined;
  let scene:Scene|undefined,view:View="holes",epoch=0,raf=0;
  let packet:Float32Array|undefined;
  const active=()=>dialog.open;
  const selected=()=>Array.from(held.values()).at(-1);
  const send=(type:string)=>node?.port.postMessage({type});
  function draw(){
    raf=0;
    if(!active()||!packet)return;
    const row=packet.subarray(1024);
    const hz=pitch(packet.subarray(0,1024),432);
    const label=selected()?.dataset.note;
    reading.textContent=(label?label+"  ·  ":"")+Math.round(row[0]!)+" Pa  ·  "+row[2]!.toFixed(1)+" m/s";
    get("live-pitch").textContent=hz?Math.round(hz)+" Hz":"— Hz";
    // Solver port zero is nearest the foot. Show the head on the left.
    holes.forEach((h,i)=>h.style.setProperty("--open",String(row[157-i]!)));
    const pen=paper(scope);
    pen.line(0,pen.h/2,pen.w,pen.h/2,"#335860");
    trace(pen,1024,i=>[i*pen.w/1023,pen.h*(.5-.48*packet![i]!/fullScalePa)],mint);
    scene?.show(view,row,true);
  }
  function schedule(){
    if(!raf)raf=requestAnimationFrame(draw);
  }
  function change(){
    const key=selected();
    for(const b of shortcuts.values())b.setAttribute("aria-pressed",String(b===key));
    if(key)node?.port.postMessage({type:"on",index:Number(key.dataset.index)});
    else send("off");
  }
  function silence(){
    if(held.size){held.clear();change();}
  }
  function disconnect(){
    silence();send("end");
    if(node){
      node.port.onmessage=null;node.onprocessorerror=null;
      node.disconnect();node.port.close();node=undefined;
    }
  }
  function close(){
    if(!active())return;
    ++epoch;disconnect();packet=undefined;
    cancelAnimationFrame(raf);raf=0;
    get("hall").after(get("stage"),get("trace"));
    get("context").after(get("renderer"));
    scene?.invalidate();scene=undefined;
    dialog.close();restore();
  }
  function problem(message:string){
    disconnect();
    help.textContent=message;
    dialog.dataset.status="error";
    reading.textContent="Audio paused";
  }
  function hold(id:string,b?:HTMLButtonElement){
    if(!active()||!node||held.get(id)===b)return;
    if(b){
      const current=epoch;
      if(context().state!=="running")void context().resume().catch(()=>{
        if(current===epoch)problem("Audio is blocked. Allow sound and reopen the player.");
      });
    }
    const before=selected();
    held.delete(id);
    if(b)held.set(id,b);
    if(selected()!==before)change();
  }
  function keyAt(e:PointerEvent){
    const target=document.elementFromPoint(e.clientX,e.clientY);
    const button=target?.closest<HTMLButtonElement>("#live-keys button");
    // Crossing the gutter between pads is still a slur. Leaving the
    // keyboard entirely releases the breath even under pointer capture.
    if(button)return button;
    if(keyboard.contains(target))return held.get(String(e.pointerId));
  }
  keyboard.onpointerdown=e=>{
    const b=keyAt(e);
    if(!b||e.button!==0)return;
    e.preventDefault();keyboard.setPointerCapture(e.pointerId);
    hold(String(e.pointerId),b);
  };
  keyboard.onpointermove=e=>{
    if(keyboard.hasPointerCapture(e.pointerId))hold(String(e.pointerId),keyAt(e)??undefined);
  };
  keyboard.onpointerup=keyboard.onpointercancel=keyboard.onlostpointercapture=e=>hold(String(e.pointerId));
  window.addEventListener("keydown",e=>{
    if(!active()||e.defaultPrevented||e.metaKey||e.ctrlKey||e.altKey)return;
    if((e.code==="ArrowUp"||e.code==="ArrowDown")&&e.target!==pressure){
      e.preventDefault();
      pressure.stepUp(e.code==="ArrowUp"?2:-2);
      pressure.dispatchEvent(new Event("input"));
      return;
    }
    const b=shortcuts.get(e.code);
    const space=e.code==="Space"&&(held.size>0||!(e.target as HTMLElement)?.matches("button:focus-visible"));
    if(!b&&e.code!=="KeyC"&&!space)return;
    e.preventDefault();
    if(!e.repeat){
      if(b)hold(e.code,b);
      else send(space?"tongue":"cut");
    }
  });
  window.addEventListener("keyup",e=>{if(held.has(e.code))hold(e.code)});
  window.addEventListener("blur",silence);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)silence()});
  get("live-exit").onclick=close;
  dialog.oncancel=close;
  get("live-cut").onclick=()=>send("cut");
  get("live-tongue").onclick=()=>send("tongue");
  pressure.oninput=()=>{
    get("effort").textContent=pressure.value+"%";
    node?.port.postMessage({type:"breath",value:pressure.valueAsNumber/100});
  };
  const views=dialog.querySelectorAll<HTMLButtonElement>("[data-live-view]");
  for(const b of views)b.onclick=()=>{
    view=b.dataset.liveView as View;
    for(const v of views)v.setAttribute("aria-pressed",String(v===b));
    scene?.adjust(0);schedule();
  };
  function loadProcessor(ctx:AudioContext){
    const url=URL.createObjectURL(new Blob([processor],{type:"text/javascript"}));
    return ctx.audioWorklet.addModule(url).finally(()=>URL.revokeObjectURL(url));
  }
  async function open(b:ReturnType<typeof book>,drawing:Promise<Scene|undefined>){
    if(active())return;
    const current=++epoch,eb=b.body!=="clare";
    get("live-card").textContent=(eb?"E♭":"D")+" · "+(b.source.wall.aurum?"14K gold":"Brass")+" · Near mic";
    reading.textContent="Preparing…";get("live-pitch").textContent="— Hz";
    help.textContent="Starting the 48 kHz air column…";
    dialog.dataset.status="loading";
    shortcuts.clear();
    for(const [id] of rows)get(id).replaceChildren();
    get("live-scene").append(get("stage"),get("trace"));
    dialog.append(get("renderer"));
    show();
    void drawing.then(s=>{
      if(current!==epoch)return;
      if(!s)get("renderer").textContent="3D unavailable · audio and measurements remain active";
      scene=s;scene?.invalidate();scene?.frameAt(0);schedule();
    });
    try{
      const ctx=context();
      if(!ctx.audioWorklet||ctx.sampleRate!==48000)throw Error("A secure page with 48 kHz AudioWorklet support is required.");
      loaded??=loadProcessor(ctx).catch(e=>{loaded=undefined;throw e});
      const [module]=await Promise.all([solver(b),loaded]);
      if(current!==epoch)return;
      const voice=instrument(module,b.near,"breath");
      const idle=voice.step({mask:0,pa:0,tongue:0});
      packet=new Float32Array(1024+166);
      packet.set(idle.subarray(128,128+166),1024);
      for(const [id,codes,notes] of rows)notes.forEach((note,j)=>{
        const index=voice.keys.findIndex(k=>k.name===note);
        if(index<0)throw Error("Missing fingering "+note);
        const name=note.slice(0,-1),octave=Number(note.at(-1))+(eb&&name==="B"?1:0);
        const title=(eb?transposed[name]!:name)+octave;
        const button=document.createElement("button");
        button.type="button";button.dataset.note=title;button.dataset.index=String(index);
        const key=document.createElement("kbd");key.textContent=codes[j]!;
        button.append(key,title);
        button.setAttribute("aria-label",title+" · "+codes[j]);
        button.setAttribute("aria-pressed","false");
        // Keyboard and assistive technology activation of a focused pad.
        button.onclick=e=>{
          if(e.detail!==0||!node)return;
          const token="tap-"+e.timeStamp;
          hold(token,button);setTimeout(()=>hold(token),320);
        };
        shortcuts.set("Key"+codes[j],button);get(id).append(button);
      });
      node=new AudioWorkletNode(ctx,"whistle-player",{numberOfInputs:0,numberOfOutputs:1,
        outputChannelCount:[1],processorOptions:{module,card:new TextEncoder().encode(b.near),
          edge:voice.edge,turbulence:voice.turbulence,fullScale:fullScalePa}});
      node.port.onmessage=e=>{packet=e.data;schedule()};
      node.onprocessorerror=()=>problem("The air column stopped. Close and reopen to restart.");
      node.connect(ctx.destination);
      pressure.dispatchEvent(new Event("input"));
      dialog.dataset.status="ready";
      help.textContent="Hold a key or touch a note. Try A S D F G F D S.";
      schedule();
    }catch(e){
      if(epoch===current)problem(e instanceof Error?e.message:"Could not start live audio.");
    }
  }
  return {open,active,close};
}
