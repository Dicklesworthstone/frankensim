import source from "./toscaLive.worklet.js?raw";

type Note={index:number;concert:string};
export type Rehearsal={support:number[];seats:Record<string,number[]>};
const letters="ASDFGHQWERTY";

// The same compiled module and lip settings as the solo. Only gestures
// cross from the page into the worker. No score clock or sound buffers.
export function keyboard(wasm:WebAssembly.Module,flags:number,chart:Note[],settings:Rehearsal,
    context:()=>AudioContext,probe:(row:Float32Array,playing:boolean)=>void){
  const notes=Object.keys(settings.seats).map(concert=>chart.find(n=>n.concert===concert)!);
  const bed=document.getElementById("keybed")!,status=document.getElementById("liveStatus")!;
  const breath=document.getElementById("breath") as HTMLInputElement;
  const label=document.getElementById("fingering")!,attack=document.getElementById("retouch")!;
  const held=new Map<string,number>();
  let selected=-1,ready=false,node:AudioWorkletNode|undefined,late=0;
  let first=-1;
  let worker:Worker|undefined,starting=false;
  const url=URL.createObjectURL(new Blob([source],{type:"text/javascript"}));
  const name=(i:number)=>notes[i]!.concert.replace("#","♯");
  function update(touch=false){
    selected=Array.from(held.values()).at(-1)??-1;
    label.textContent=selected<0?"—":name(selected);
    for(const [i,b] of keys.entries())b.setAttribute("aria-pressed",String(i===selected));
    if(ready)worker!.postMessage({note:selected,breath:breath.valueAsNumber,touch});
    else if(selected>=0)first=selected;
  }
  function release(){
    first=-1;
    if(!held.size)return;
    held.clear();update();
  }
  function fail(){
    ready=false;release();
    node?.disconnect();worker?.terminate();
    status.textContent="Live audio stopped. Reload in a browser with AudioWorklet and WebAssembly.";
  }
  async function start(){
    const ctx=context();
    if(starting)return;
    starting=true;
    status.textContent="Preparing the reed…";
    try{
      if(ctx.sampleRate!==48000)throw Error("Expected a 48 kHz context");
      await ctx.audioWorklet.addModule(url);
      const bridge=new MessageChannel();
      node=new AudioWorkletNode(ctx,"tosca-air",{numberOfInputs:0,outputChannelCount:[1]});
      node.port.onmessage=({data})=>{
        if(data==="late"){
          status.textContent="Audio buffer ran dry "+(++late)+"×. Try a lighter view or close other tabs.";
        }else probe(data,selected>=0);
      };
      node.onprocessorerror=fail;
      node.port.postMessage(bridge.port1,[bridge.port1]);
      node.connect(ctx.destination);
      worker=new Worker(url,{type:"module"});
      worker.onerror=fail;
      worker.onmessage=()=>{
        ready=true;
        status.textContent="Live · 48 kHz · direct microphone";
        // A first tap can finish during module startup. The initial
        // render fills the short queue before the pending release.
        if(first>=0 && selected<0)worker!.postMessage({note:first,breath:breath.valueAsNumber});
        first=-1;
        update();
      };
      worker.postMessage({wasm,flags,notes,...settings,port:bridge.port2},[bridge.port2]);
    }catch{fail();}
  }
  function press(id:string,i:number){
    if(i<0 || held.get(id)===i)return;
    if(!held.size)void start();
    held.delete(id);held.set(id,i);update();
  }
  function lift(id:string){
    if(held.delete(id))update();
  }
  const keys=notes.map((_,i)=>{
    const key=document.createElement("button"),letter=letters[i]!;
    key.dataset.note=String(i);
    key.setAttribute("aria-keyshortcuts",letter);
    key.innerHTML="<kbd>"+letter+"</kbd><b>"+name(i)+"</b>";
    key.onpointerdown=e=>{
      if(e.button!==0)return;
      e.preventDefault();key.setPointerCapture(e.pointerId);
      press(String(e.pointerId),i);
    };
    key.onpointermove=e=>{
      if(!held.has(String(e.pointerId)))return;
      const target=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLButtonElement>("[data-note]");
      if(target)press(String(e.pointerId),Number(target.dataset.note));
    };
    key.onlostpointercapture=key.onpointercancel=key.onpointerup=e=>lift(String(e.pointerId));
    key.oncontextmenu=e=>e.preventDefault();
    key.onclick=e=>{
      if(e.detail!==0)return;
      const id="accessible"+i;
      if(held.has(id))lift(id);else press(id,i);
    };
    return key;
  });
  bed.append(...keys.slice(6),...keys.slice(0,6));
  document.addEventListener("keydown",e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.isComposing)return;
    if(e.code==="Escape"){release();return;}
    if(e.code==="Space" && selected>=0){
      e.preventDefault();if(!e.repeat)update(true);return;
    }
    const i=letters.indexOf(e.key.toUpperCase());
    if(i>=0&&e.key.length===1){
      e.preventDefault();if(!e.repeat)press(e.code,i);
    }
  });
  document.addEventListener("keyup",e=>lift(e.code));
  attack.onclick=()=>{if(selected>=0)update(true);};
  breath.oninput=()=>{
    document.getElementById("breathValue")!.textContent=(breath.valueAsNumber/1000).toFixed(2)+" kPa";
    if(selected>=0)update();
  };
  window.addEventListener("blur",release);
  update();
  return release;
}
