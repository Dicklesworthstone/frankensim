import {listenToMidi} from "../live/midiPorts";
import {monophonicMidi,type Held} from "../live/monophonicMidi";
import {fingerings,nameOf,clamp} from "./card";
import {check,versions,SR,type Kind} from "./take";
import {Stream,type Block} from "./stream";
import type {Act,Touch} from "./liveDriver";
import receiver from "./receiver.worklet.js?worker&url";

const $=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const button=(id:string)=>$<HTMLButtonElement>(id);
const effort=$<HTMLInputElement>("effort"),bite=$<HTMLInputElement>("bite"),vibrato=$<HTMLInputElement>("vibrato");
const record=button("record"),retry=button("retry"),wav=$<HTMLAnchorElement>("wav");
const panel=$("keyboard"),status=$("connection");
const receiverMode=$<HTMLSelectElement>("listener");
$("roomInfo").hidden=$("monitor").hidden=!versions.room;
const labels="AZSXCFVGBNJMK,L.Q2W3ER5T6Y7UI9O0P";
const code=(s:string)=>s===","?"Comma":s==="."?"Period":(Number.isInteger(+s)?"Digit":"Key")+s;

// IEEE float WAV preserves even the least significant bits that reached
// the worklet output. The capture never passes through a microphone.
function save(samples:Float32Array<ArrayBuffer>,size:number,channels:number){
  if(!size)return;
  const h=new DataView(new ArrayBuffer(56));
  const tag=(i:number,s:string)=>{for(let k=0;k<s.length;k++)h.setUint8(i+k,s.charCodeAt(k));};
  const num=(i:number,n:number)=>h.setUint32(i,n,true);
  tag(0,"RIFF");num(4,48+4*size);tag(8,"WAVEfmt ");num(16,16);
  h.setUint16(20,3,true);h.setUint16(22,channels,true);num(24,SR);num(28,SR*4*channels);
  h.setUint16(32,4*channels,true);h.setUint16(34,32,true);
  tag(36,"fact");num(40,4);num(44,size/channels);tag(48,"data");num(52,4*size);
  if(wav.href)URL.revokeObjectURL(wav.href);
  wav.href=URL.createObjectURL(new Blob([h,samples.subarray(0,size)],{type:"audio/wav"}));
  wav.title=(size/(channels*SR)).toFixed(2)+" seconds · "+(channels===2?"stereo":"mono")+" · 48 kHz float";
  wav.hidden=false;
}

export function liveConsole(context:()=>AudioContext,wake:()=>void){
  const held=new Map<string,Held>(),keys=new Map<number,HTMLButtonElement>(),typing=new Map<string,number>();
  const down=new Set<number>();
  const last=()=>Array.from(held.values()).at(-1);
  let ready=false,active=false,field=false,epoch=0,serial=0,recording=false,failed=false;
  let current=new Stream("brass"),air:number|undefined;
  let worker:Worker|undefined,node:AudioWorkletNode|undefined;
  let cached:Promise<ArrayBuffer>|undefined,installed:Promise<void>|undefined;
  let paths:Promise<ArrayBuffer>|undefined;
  let ports:ReturnType<typeof listenToMidi>|undefined;

  function state(){
    const connected=active&&ready;
    const sounding=connected&&context().state==="running";
    retry.hidden=!active||sounding;
    record.disabled=!sounding&&!recording;
    panel.setAttribute("aria-busy",String(!ready&&!failed));
    panel.inert=failed;
    panel.setAttribute("aria-disabled",String(failed));
    if(connected)status.textContent=sounding?(current.missed?"Audio late · "+current.missed:"48 kHz"):"Audio paused";
    if(!connected||sounding)return;
    retry.textContent="Resume";
  }
  function lights(){
    const pressed=new Set(Array.from(held.values(),k=>k.note));
    for(const [n,b] of keys){
      const v=String(pressed.has(n));
      if(b.getAttribute("aria-pressed")!==v)b.setAttribute("aria-pressed",v);
      b.classList.toggle("singing",ready&&n===current.note);
    }
  }
  function play(strike=false,repeat=false,release?:number,time=performance.now(),cancel=false){
    lights();
    if(!ready||!active)return;
    const key=last();
    let next:Touch|undefined;
    if(key){
      const controls=key.read?.();
      next={note:key.note,velocity:.64,expression:1,timbre:0,bend:0,soft:0,pressure:0,modulation:0,
        breath:air,...controls,air:effort.valueAsNumber/100,jaw:bite.valueAsNumber/100,
        vibrato:vibrato.valueAsNumber/100};
    }
    const act:Act={time,next,release,strike,repeat,cancel};
    (worker??node?.port)?.postMessage({type:"play",act});
  }

  const attach=monophonicMidi(held,{
    available:()=>active&&!failed&&!document.hidden,
    supports:n=>keys.has(n),
    outside:(name,n)=>{message(name+" · "+nameOf(n)+" is outside A♭3–E6");},
    changed:(repeat,release,cancel,time,pressed)=>play(pressed,repeat,release,time,!!cancel),
    omniAccessories:true,cancelZone:true,
    lastBreath(v){air=v;if(last()?.device==="local")play();},
  });
  function connect(){
    ports?.dispose();
    ports=listenToMidi(attach,(label,denied,devices)=>{
      const names=$("ports");
      names.title=label;
      names.textContent=denied?(typeof navigator.requestMIDIAccess==="function"?"No access":"Unavailable"):
        devices?.length===0&&label.startsWith("Plug")?"Listening on all channels":label;
      button("reconnect").hidden=!denied||typeof navigator.requestMIDIAccess!=="function";
    });
  }
  button("reconnect").onclick=connect;
  let clearMessage=0;
  function message(s:string){
    window.clearTimeout(clearMessage);
    status.textContent=s;
    clearMessage=window.setTimeout(()=>{if(active&&ready)state();},2300);
  }
  function capturing(next:boolean){
    recording=next;
    receiverMode.disabled=next;
    record.setAttribute("aria-pressed",String(next));
    record.querySelector("span")!.textContent=next?"Stop":"Record";
    for(const b of document.querySelectorAll<HTMLButtonElement>("[data-kind]"))b.disabled=next;
  }
  record.onclick=()=>{
    if(recording)node?.port.postMessage({finish:true});
    else if(ready&&node){
      const samples=new Float32Array(SR*90*(current.stereo?2:1));
      node.port.postMessage({record:samples},[samples.buffer]);
      capturing(true);
    }
  };
  function detach(){
    ready=false;
    // A suspended or replaced receiver cannot deliver its last frame.
    // Keep held fingers across a body change, clear the old sounding key.
    lights();
    if(node){
      node.port.postMessage({stop:true});
      node.disconnect();
      node=undefined;
    }
    capturing(false);
    worker?.terminate();worker=undefined;
  }
  function reset(){
    down.clear();attach.clear();
    lights();
  }
  function fail(e:unknown){
    console.warn(e);
    failed=true;
    ++epoch;detach();reset();
    current=new Stream(current.kind);wake();
    status.textContent="Live audio unavailable";status.title=e instanceof Error?e.message:"";
    retry.textContent="Try again";state();
  }

  async function init(){
    const id=++epoch;
    failed=false;
    detach();
    const c=context();
    const stereo=!!versions.room&&receiverMode.value==="room";
    const channels=stereo?2:1;
    current=new Stream(current.kind,stereo);
    status.textContent=stereo?"Preparing room…":"Preparing…";status.title="";
    state();retry.hidden=true;
    try{
      if(c.sampleRate!==SR||!c.audioWorklet)throw Error("48 kHz AudioWorklet required.");
      const resume=c.resume();
      const program=cached??=check(versions.wasm!,"wasm");
      const sink=installed??=c.audioWorklet.addModule(receiver);
      program.catch(()=>{if(cached===program)cached=undefined;});
      sink.catch(()=>{if(installed===sink)installed=undefined;});
      const response=stereo?(paths??=check(versions.room!,"f32")):undefined;
      response?.catch(()=>{if(paths===response)paths=undefined;});
      const [bytes,impulses]=await Promise.all([program,response,sink,resume]);
      if(id!==epoch)return;
      const w=worker=new Worker(new URL("./blower.ts",import.meta.url),{type:"module"});
      const channel=new MessageChannel();
      function start(module?:WebAssembly.Module){
        const n=node=new AudioWorkletNode(c,"flaring-duct-receiver",{
          numberOfInputs:0,numberOfOutputs:1,outputChannelCount:[channels],
          processorOptions:module?{module,chart:fingerings,body:current.kind,field,paths:impulses}:{stereo},
        });
        n.onprocessorerror=e=>{if(id===epoch)fail(e);};
        n.port.onmessage=({data})=>{
          if(data.saved){
            save(data.saved,data.size,channels);
            if(id===epoch){capturing(false);state();}
            return;
          }
          if(id!==epoch)return;
          if(data.ready){
            ready=true;state();
            if(held.size)play(true);
            wake();return;
          }
          const b=data as Block;
          const note=current.note,missed=current.missed;
          current.append(b);
          n.port.postMessage({seen:b.data},[b.data.buffer as ArrayBuffer]);
          if(note!==current.note)lights();
          if(missed!==current.missed)state();
          wake();
        };
        if(module){w.terminate();worker=undefined;channel.port1.close();}
        else n.port.postMessage({input:channel.port1},[channel.port1]);
        n.connect(c.destination);
      }
      w.onerror=e=>{if(id===epoch)fail(e);};
      w.onmessage=({data})=>{
        if(id!==epoch)return;
        if(data.error){fail(Error(data.error));return;}
        if(data.ready){
          try{
            if(data.module){
              try{start(data.module);}catch{w.postMessage({type:"buffer"});}
            }else start();
          }catch(e){fail(e);return;}
        }
      };
      w.postMessage({type:"init",channel:channel.port2,wasm:bytes,body:current.kind,chart:fingerings,
        paths:impulses},[channel.port2]);
      w.postMessage({type:"field",enabled:field});
    }catch(e){if(id===epoch)fail(e);}
  }
  function allOff(){
    if(!active)return;
    reset();
    if(ready)play(false,false,undefined,performance.now(),true);
  }
  function audioState(){
    if(!active||!ready)return;
    if(context().state!=="running"){
      failed=true;
      reset();++epoch;detach();
      current=new Stream(current.kind);
      status.textContent="Audio paused";retry.textContent="Resume";wake();
    }
    state();
  }
  function open(kind:Kind){
    if(!active){
      active=true;
      context().addEventListener("statechange",audioState);
      connect();
    }
    current.kind=kind;void init();
  }
  function close(){
    if(!active)return;
    active=false;++epoch;
    context().removeEventListener("statechange",audioState);
    detach();reset();
    ports?.dispose();ports=undefined;air=undefined;
  }
  retry.onclick=()=>{if(active)void init();};
  receiverMode.onchange=()=>{if(active&&!recording)void init();};
  button("panic").onclick=allOff;
  function press(id:string,n:number,t:number,velocity=.64){
    if(!active||failed||!keys.has(n))return;
    if(ready&&context().state!=="running")void context().resume().catch(fail);
    const repeat=held.get(id)?.note===n;
    held.delete(id);
    const read=()=>({velocity,pressure:0,bend:0,timbre:0,expression:1,modulation:0,soft:0,breath:air});
    held.set(id,{note:n,read,device:"local"});
    play(true,repeat,undefined,t);
  }
  function release(id:string,t:number){
    const old=last();
    if(!held.delete(id))return;
    if(old!==last())play(false,false,.5,t);else lights();
  }

  let whites=.5;
  for(const [i,s] of [...labels].entries()){
    const n=i+56,black=[1,3,6,8,10].includes(n%12),name=nameOf(n);
    const b=document.createElement("button"),label=document.createElement("span");
    b.className=black?"accidental":"natural";b.dataset.key=String(n);
    b.style.setProperty("--pos",String(whites));
    b.style.setProperty("--small",String(n>=72?whites-9.5:whites));
    if(n<72)b.classList.add("lower");
    if(black)b.style.transform="translateX(-50%)";else whites++;
    b.textContent=s;label.textContent=name;b.append(label);
    b.title=name+" · "+s;b.setAttribute("aria-label",name+", "+s);
    b.setAttribute("aria-pressed","false");
    b.onclick=e=>{
      if(e.detail||!active)return;
      const contact="activate/"+ ++serial;
      press(contact,n,e.timeStamp);
      setTimeout(()=>release(contact,performance.now()),240);
    };
    panel.appendChild(b);
    keys.set(n,b);typing.set(code(s),n);
  }
  const hit=(el:EventTarget|null)=>el instanceof Element?Number(el.closest<HTMLElement>("button[data-key]")?.dataset.key):NaN;
  panel.onpointerdown=e=>{
    const n=hit(e.target);
    if(!active||e.button!==0||!keys.has(n))return;
    e.preventDefault();
    panel.setPointerCapture(e.pointerId);down.add(e.pointerId);
    press("touch/"+e.pointerId,n,e.timeStamp,e.pointerType==="pen"?clamp(e.pressure,.3,1):.64);
  };
  panel.onpointermove=e=>{
    if(!down.has(e.pointerId))return;
    const n=hit(document.elementFromPoint(e.clientX,e.clientY)),id="touch/"+e.pointerId;
    if(keys.has(n)&&held.get(id)?.note!==n)press(id,n,e.timeStamp);
  };
  panel.onpointerup=panel.onpointercancel=panel.onlostpointercapture=e=>{
    if(down.delete(e.pointerId))release("touch/"+e.pointerId,e.timeStamp);
  };
  panel.oncontextmenu=e=>e.preventDefault();

  document.addEventListener("keydown",e=>{
    if(!active||e.defaultPrevented||e.ctrlKey||e.metaKey||e.altKey||$<HTMLDialogElement>("details").open)return;
    if(e.key==="Escape"){e.preventDefault();allOff();return;}
    const token="type/"+e.code;
    if(held.has(token)){e.preventDefault();return;}
    if(e.target!==receiverMode&&e.target instanceof HTMLElement&&e.target.closest("input:not([type=range]),select,textarea,[contenteditable]"))return;
    const n=e.key===" "||e.key==="Enter"?hit(e.target):typing.get(e.code);
    if(n==null||!keys.has(n))return;
    e.preventDefault();
    if(!e.repeat)press(token,n,e.timeStamp,e.shiftKey?.92:.64);
  });
  document.addEventListener("keyup",e=>{
    const token="type/"+e.code;
    if(held.has(token)){e.preventDefault();release(token,e.timeStamp);}
  });
  window.addEventListener("blur",allOff);
  window.addEventListener("pagehide",allOff);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)allOff();});
  function adjust(){
    for(const input of [effort,bite,vibrato]){
      const value=input.valueAsNumber;
      input.parentElement!.querySelector("output")!.textContent=(value>0&&input===bite?"+":"")+value+"%";
    }
    if(active&&held.size)play();
  }
  for(const input of [effort,bite,vibrato])input.oninput=adjust;
  button("neutral").onclick=()=>{
    for(const input of [effort,bite,vibrato])input.value=input.defaultValue;
    adjust();
  };
  adjust();
  return {open,close,allOff,setField(next:boolean){field=next;(worker??node?.port)?.postMessage({type:"field",enabled:field});},
    get stream(){return current;},get active(){return active;}};
}
