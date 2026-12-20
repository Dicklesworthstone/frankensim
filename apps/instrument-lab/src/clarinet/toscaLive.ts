import source from "./toscaLive.worklet.js?raw";
import extra from "./toscaKeys.json";

type Note={index:number;concert:string};
export type Rehearsal={support:number[];seats:Record<string,number[]>};
const letters="ASDFGHQWERTY";
const pitches="C C# D D# E F F# G G# A A# B".split(" ");
const midiNumber=({concert}:Note)=>12*(Number(concert.at(-1))+1)+pitches.indexOf(concert.slice(0,-1));

// Live player build of the solo's wind solver. Only gestures
// cross from the page to the voice. No score clock or sound buffers.
export function keyboard(wasm:WebAssembly.Module,flags:number,chart:Note[],settings:Rehearsal,
    context:()=>AudioContext,probe:(row:Float32Array,playing:boolean)=>void){
  // Keep the solo's twelve shortcuts. The additional fingerings use the
  // same 7 breath knots. Lip gaps (µm) and extra open keys (one-based)
  // were fitted by playing scales on this 4C / Forestone setup.
  const notes:Note[]=[...Object.keys(settings.seats).map(concert=>chart.find(n=>n.concert===concert)!),...extra];
  const byMidi=new Map(notes.map((n,i)=>[midiNumber(n),i]));
  const bed=document.getElementById("keybed")!,status=document.getElementById("liveStatus")!;
  const breath=document.getElementById("breath") as HTMLInputElement;
  const label=document.getElementById("fingering")!,attack=document.getElementById("retouch")!;
  const room=document.getElementById("room") as HTMLInputElement;
  const held=new Map<string,{i:number;pressure?:number}>();
  let selected=-1,node:AudioWorkletNode|undefined,late=0;
  let starting=false,failed=false,wet:GainNode|undefined,dry:GainNode|undefined;
  const url=URL.createObjectURL(new Blob([source],{type:"text/javascript"}));
  const worker=new Worker(url,{type:"module"}),bridge=new MessageChannel();
  const config={wasm,flags,notes,...settings};
  const switcher=document.getElementById("latency") as HTMLAnchorElement;
  const route=new URL(location.href);
  const mode=route.searchParams.get("audio");
  type Gesture={note:number;breath:number;touch:boolean}|{waver:boolean}|{grip:number}|{lipTrim:number};
  const pending:Gesture[]=[];
  let send=(gesture:Gesture)=>{pending.push(gesture);};
  const name=(i:number)=>notes[i]!.concert.replace("A#","B♭").replace("#","♯");
  const shortcuts=new Map<string,number>();
  const keys=new Map<number,HTMLButtonElement>();
  function highlight(){
    for(const [i,b] of keys){
      const pressed=String(i===selected);
      if(b.getAttribute("aria-pressed")!==pressed)b.setAttribute("aria-pressed",pressed);
    }
  }
  function update(touch=false){
    const current=Array.from(held.values()).at(-1);
    selected=current?.i??-1;
    label.textContent=selected<0?"—":name(selected);
    highlight();
    const pressure=Math.min(current?.pressure??breath.valueAsNumber,notes[selected]?.concert==="A#5"?2350:3000);
    document.getElementById("breathValue")!.textContent=(pressure/1000).toFixed(2)+" kPa";
    if(!failed)send({note:selected,breath:pressure,touch});
  }
  function release(){
    if(!held.size)return;
    held.clear();update();
  }
  function fail(){
    failed=true;release();
    node?.disconnect();worker.terminate();
    status.textContent="Live audio stopped. Reload in a browser with AudioWorklet and WebAssembly.";
  }
  // Prepare the instrument and compute the room impulse before the first
  // gesture. The browser audio device itself opens on a user action.
  const prepared=new Promise<{impulse?:Float32Array;direct:boolean}>(resolve=>{
    worker.onerror=()=>{fail();resolve({direct:false});};
    worker.onmessage=({data})=>resolve(data);
    worker.postMessage({...config,mode:mode==="direct"||mode==="buffered"?mode:"auto",port:bridge.port2},[bridge.port2]);
  });
  function mix(){
    const amount=room.valueAsNumber/100;
    document.getElementById("roomValue")!.textContent=room.value+"%";
    if(!wet||!dry)return;
    const t=wet.context.currentTime;
    // Separate close and room microphone faders. No compressor or AGC.
    wet.gain.setTargetAtTime(amount,t,.012);
    dry.gain.setTargetAtTime(1-amount,t,.012);
  }
  room.oninput=mix;
  const grip=document.getElementById("grip") as HTMLInputElement;
  grip.oninput=()=>{
    document.getElementById("gripValue")!.textContent=grip.value+"%";
    send({grip:grip.valueAsNumber/100});
  };
  const trim=document.getElementById("lipTrim") as HTMLInputElement;
  trim.oninput=()=>{
    const lipTrim=trim.valueAsNumber;
    document.getElementById("lipValue")!.textContent=(lipTrim>0?"+":"")+lipTrim+" µm";
    send({lipTrim});
  };
  async function start(){
    if(failed)return;
    const ctx=context();
    if(starting)return;
    starting=true;
    status.textContent="Preparing the reed…";
    try{
      if(ctx.sampleRate!==48000)throw Error("Expected a 48 kHz context");
      const [{direct,impulse}]=await Promise.all([prepared,ctx.audioWorklet.addModule(url)]);
      if(failed)return;
      URL.revokeObjectURL(url);
      route.searchParams.set("audio",direct?"buffered":"direct");
      switcher.href=route.href;
      switcher.textContent=direct?"Use buffer":"Try direct";
      switcher.title=direct?"Reload with extra buffering if the sound breaks up":"Reload with synthesis on the audio thread for lower latency";
      switcher.hidden=false;
      const voice=node=new AudioWorkletNode(ctx,direct?"tosca-reed":"tosca-air",{
        processorOptions:direct?config:undefined,numberOfInputs:0,numberOfOutputs:2,outputChannelCount:[1,1]
      });
      node.port.onmessage=({data})=>{
        if(data==="late"){
          status.textContent="Audio buffer ran dry "+(++late)+"×. Try a lighter view or close other tabs.";
        }else probe(data,selected>=0);
      };
      node.onprocessorerror=fail;
      if(direct){
        worker.terminate();
        bridge.port1.close();
        send=gesture=>voice.port.postMessage(gesture);
      }else{
        node.port.postMessage(bridge.port1,[bridge.port1]);
        send=gesture=>worker.postMessage(gesture);
      }
      for(const gesture of pending)send(gesture);
      pending.length=0;
      dry=ctx.createGain();
      node.connect(dry,0).connect(ctx.destination);
      if(impulse){
        const n=impulse.length/2,ir=ctx.createBuffer(2,n,ctx.sampleRate);
        for(let i=0;i<2;i++)ir.getChannelData(i).set(impulse.subarray(i*n,(i+1)*n));
        const space=ctx.createConvolver();
        space.normalize=false;space.buffer=ir;
        wet=ctx.createGain();
        wet.gain.value=room.valueAsNumber/100;
        dry.gain.value=1-wet.gain.value;
        node.connect(space,1).connect(wet).connect(ctx.destination);
      }else{room.disabled=true;room.value="0";mix();}
      status.textContent=direct?"Live · 48 kHz · Direct":"Live · 48 kHz · Buffered";
    }catch{fail();}
  }
  function press(id:string,i:number,pressure?:number){
    if(failed||i<0||held.get(id)?.i===i)return;
    if(!held.size)void start().catch(fail);
    held.delete(id);held.set(id,{i,pressure});update();
  }
  function lift(id:string){
    const active=held.get(id)?.i===selected;
    if(held.delete(id)&&active)update();
  }
  function add(i:number,letter:string){
    const key=document.createElement("button");
    shortcuts.set(letter,i);keys.set(i,key);
    key.dataset.note=String(i);
    key.setAttribute("aria-keyshortcuts",letter);
    key.innerHTML="<kbd>"+letter+"</kbd><b>"+name(i)+"</b>";
    key.onpointerdown=e=>{
      if(e.button!==0)return;
      e.preventDefault();key.setPointerCapture(e.pointerId);
      press(String(e.pointerId),i);
    };
    key.onpointermove=e=>{
      const id=String(e.pointerId);
      if(!held.has(id))return;
      const target=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLButtonElement>("[data-note]");
      if(target)press(id,Number(target.dataset.note));
    };
    key.onlostpointercapture=key.onpointercancel=key.onpointerup=e=>lift(String(e.pointerId));
    key.oncontextmenu=e=>e.preventDefault();
    key.onclick=e=>{
      if(e.detail!==0)return;
      const id="accessible"+i;
      if(held.has(id))lift(id);else press(id,i);
    };
    bed.append(key);
    return key;
  }
  const ranges=Array.from(document.querySelectorAll<HTMLButtonElement>("#ranges button"));
  const vibrato=document.getElementById("vibrato")!;
  vibrato.onclick=()=>{
    const waver=vibrato.getAttribute("aria-pressed")!=="true";
    vibrato.setAttribute("aria-pressed",String(waver));
    send({waver});
  };
  const guide=document.getElementById("keyGuide")!,opening=guide.innerHTML;
  function layout(bank:number){
    release();
    for(const [i,b] of ranges.entries())b.setAttribute("aria-pressed",String(i===bank));
    keys.clear();shortcuts.clear();bed.replaceChildren();
    bed.classList.toggle("piano",bank!==0);
    bed.classList.toggle("high",bank===3);
    const limits=[[66,81],[50,62],[60,72],[69,82]][bank]!;
    const lo=limits[0]!,hi=limits[1]!;
    document.getElementById("extent")!.textContent=name(byMidi.get(lo)!)+" – "+name(byMidi.get(hi)!);
    if(!bank){
      for(let i=0;i<12;i++){const k=(i+6)%12;add(k,letters[k]!);}
      guide.innerHTML=opening;
    }else{
      let column=0;
      for(let pitch=lo;pitch<=hi;pitch++){
        const i=byMidi.get(pitch)!,black=notes[i]!.concert.includes("#");
        const key=add(i,black?"WERTYUIO"[column-1]!:"ASDFGHJK"[column]!);
        key.classList.toggle("sharp",black);
        key.style.gridColumn=String(black?column:++column);
      }
      guide.textContent="Slide or overlap keys to slur. Use 1–3 for ranges, 0 for Tosca. ↑ ↓ shape breath.";
    }
    highlight();
  }
  ranges.forEach((b,i)=>b.onclick=()=>layout(i));layout(0);
  document.addEventListener("keydown",e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.isComposing)return;
    if(e.code==="Escape"){release();return;}
    if(e.key.toUpperCase()==="V"){if(!e.repeat)vibrato.click();return;}
    if(selected>=0 && (e.key==="ArrowUp"||e.key==="ArrowDown") &&
        !(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement ||
          e.target===document.getElementById("viewport"))){
      e.preventDefault();
      breath.valueAsNumber+=e.key==="ArrowUp"?50:-50;
      breath.dispatchEvent(new Event("input"));
      return;
    }
    if(e.code==="Space" && selected>=0){
      e.preventDefault();if(!e.repeat)update(true);return;
    }
    if(/^[0-3]$/.test(e.key)){if(!e.repeat)layout(Number(e.key));return;}
    const i=shortcuts.get(e.key.toUpperCase());
    if(i!==undefined){
      e.preventDefault();if(!e.repeat)press(e.code||e.key.toUpperCase(),i);
    }
  });
  document.addEventListener("keyup",e=>lift(e.code||e.key.toUpperCase()));
  attack.onclick=()=>{if(selected>=0)update(true);};
  breath.oninput=()=>{
    for(const input of held.values())input.pressure=undefined;
    update();
  };
  // MIDI permission is requested only on an explicit click. Velocity is
  // breath pressure. CC2 or CC11 can shape the sustained note.
  const midi=document.getElementById("midi") as HTMLButtonElement;
  const info=document.getElementById("midiStatus")!;
  midi.hidden=!navigator.requestMIDIAccess;
  let access:MIDIAccess|undefined;
  function message(e:MIDIMessageEvent){
    if(!e.data||document.hidden)return;
    const [command=0,key=0,value=0]=e.data,type=command&240;
    const channel="midi/"+(e.target as MIDIInput).id+"/"+(command&15)+"/";
    const id=channel+key,pressure=2100+Math.round(value*900/127);
    if(type===144&&value){
      const i=byMidi.get(key);
      if(i!==undefined)press(id,i,pressure);
    }else if(type===128||type===144)lift(id);
    else if(type===176){
      for(const [k,n] of held){
        if(!k.startsWith(channel))continue;
        if(key===2||key===11)n.pressure=pressure;
        if(key===120||key===123)held.delete(k);
      }
      if(key===2||key===11||key===120||key===123)update();
    }
  }
  function inputs(){
    if(!access)return;
    access.inputs.forEach(i=>{i.onmidimessage=message;});
    info.textContent=access.inputs.size?"MIDI · D3 to B♭5 · velocity or breath (CC2)":"Connect a MIDI input to play.";
  }
  midi.onclick=async()=>{
    if(access){
      access.onstatechange=null;
      access.inputs.forEach(i=>{i.onmidimessage=null;});
      access=undefined;release();info.hidden=true;
      midi.setAttribute("aria-pressed","false");return;
    }
    midi.disabled=true;info.hidden=false;
    try{
      void start().catch(fail);
      access=await navigator.requestMIDIAccess();
      access.onstatechange=e=>{
        const port=e.port;
        if(port?.state==="disconnected"){
          for(const id of held.keys())if(id.startsWith("midi/"+port.id+"/"))lift(id);
        }
        inputs();
      };
      midi.setAttribute("aria-pressed","true");inputs();
    }catch{info.textContent="MIDI unavailable. The on-screen keys still work.";}
    finally{midi.disabled=false;}
  };
  window.addEventListener("blur",release);
  return release;
}
