import source from "./toscaLive.worklet.js?raw";
import { gestures, type Gesture } from "./toscaLive.worklet.js";
import extra from "./toscaKeys.json";
import { MotionCapture } from "./motionCapture";
import { WIDTH } from "./engine";
import { midiPermission } from "../live/midiInput";
import { listenToMidi } from "../live/midiPorts";
import { toscaMidi, type HeldNote } from "./toscaMidi";

type Note={index:number;concert:string};
export type Rehearsal={support:number[];seats:Record<string,number[]>;total:number;events:Record<string,number>[]};
const letters="ASDFGHQWERTY";
const pitches="C C# D D# E F F# G G# A A# B".split(" ");
const midiNumber=({concert}:Note)=>12*(Number(concert.at(-1))+1)+pitches.indexOf(concert.slice(0,-1));

// Live player build of the solo's wind solver. Only gestures
// cross from the page to the voice. The solver owns the score clock.
export function keyboard(wasm:WebAssembly.Module,flags:number,chart:(Note & {frame:number;end:number})[],settings:Rehearsal,
    context:()=>AudioContext,probe:(row:Float32Array,playing:boolean)=>void){
  // Keep the solo's twelve shortcuts. The additional fingerings use the
  // same 7 breath knots. Lip gaps (µm) and extra open keys (one-based)
  // were fitted by playing scales on this 4C / Forestone setup.
  const notes:Note[]=[...Object.keys(settings.seats).map(concert=>chart.find(n=>n.concert===concert)!),...extra];
  const byMidi=new Map(notes.map((n,i)=>[midiNumber(n),i]));
  const bed=document.getElementById("keybed")!,status=document.getElementById("liveStatus")!;
  const poses=new MotionCapture(WIDTH);
  const review=document.getElementById("strokeReplay") as HTMLButtonElement;
  const scrub=document.getElementById("strokeSample") as HTMLInputElement;
  const stamp=document.getElementById("strokeClock")!;
  const digit=document.getElementById("digit") as HTMLSelectElement;
  const first=document.getElementById("firstLoad") as HTMLButtonElement;
  const back=document.getElementById("loadBack") as HTMLButtonElement;
  const next=document.getElementById("loadNext") as HTMLButtonElement;
  const resume=document.getElementById("loadLive") as HTMLButtonElement;
  const elapsed=document.getElementById("loadTime")!;
  let onset=0;
  let clip:readonly Float32Array[]=[],startReplay=0,pinned=false;
  let lastPose:Float32Array|undefined,lastAudio:Float32Array|undefined,requested=false;
  function present(){
    if(!requested){requested=true;requestAnimationFrame(display);}
  }
  function live(){
    clip=[];pinned=false;review.textContent="Last touch ×⅛";
    onset=0;elapsed.textContent="Live";
    back.disabled=next.disabled=resume.disabled=true;
    review.setAttribute("aria-pressed","false");
    scrub.hidden=stamp.hidden=true;lastPose=undefined;present();
  }
  function inspect(rows:readonly Float32Array[],index?:number){
    clip=rows;
    if(clip.length<2){live();return;}
    review.textContent="Back to live";review.setAttribute("aria-pressed","true");
    scrub.hidden=stamp.hidden=false;scrub.max=String(clip.length-1);
    onset=index??0;pinned=index!==undefined;
    scrub.valueAsNumber=onset;
    resume.disabled=false;
    startReplay=performance.now();present();
  }
  review.onclick=()=>{
    if(clip.length)live();else inspect(poses.snapshot());
  };
  const refreshLoad=()=>{first.disabled=!poses.loading(digit.selectedIndex);};
  digit.addEventListener("change",()=>{
    refreshLoad();
    // Keep the frame fixed when comparing fingers at the same instant.
    if(clip.length){pinned=true;present();}
  });
  first.onclick=()=>{
    const load=poses.loading(digit.selectedIndex);
    if(load)inspect(load.rows,load.onset);
  };
  resume.onclick=live;
  back.onclick=()=>{scrub.stepDown();pinned=true;present();};
  next.onclick=()=>{scrub.stepUp();pinned=true;present();};
  scrub.oninput=()=>{pinned=true;present();};
  function display(){
    requested=false;
    if(!node)return;
    const ctx=node.context as AudioContext;
    const end=ctx.currentTime;
    const time=ctx.getOutputTimestamp?.().contextTime;
    const t=time && time<=end && end-time<.1 ? time : end;
    const data=poses.at(t);
    if(!data)return;
    if(data.at(-4)!<end && t<end && ctx.state==="running" && end-data.at(-4)!<.1)present();
    if(review.disabled && poses.ready)review.disabled=false;
    refreshLoad();
    if(performing && data.at(-1)===run){
      const frame=data.at(-2)!;
      if(frame<0)scoreMode(false);
      else{
        const sounding=chart.find(n=>frame>=n.frame && frame<n.end);
        const key=sounding?byMidi.get(midiNumber(sounding))!:-1;
        if(key!==selected){selected=key;label.textContent=key<0?"—":name(key);highlight();}
        const text="Stop · "+(frame/48000).toFixed(1)+" s";
        if(perform.textContent!==text)perform.textContent=text;
      }
    }
    let pose=data;
    if(clip.length){
      if(scrub.max!==String(clip.length-1))scrub.max=String(clip.length-1);
      if(!pinned){
        scrub.valueAsNumber=Math.min(clip.length-1,Math.floor((performance.now()-startReplay)*48/(128*8)));
        if(scrub.valueAsNumber===clip.length-1 && !poses.recording)pinned=true;
        else present();
      }
      pose=clip[scrub.valueAsNumber]!;
      back.disabled=scrub.valueAsNumber===0;
      next.disabled=scrub.valueAsNumber===clip.length-1;
      const ms=(pose.at(-4)!-clip[onset]!.at(-4)!)*1000;
      elapsed.textContent=(ms>0?"+":"")+ms.toFixed(1)+" ms";
      stamp.textContent=(onset?"From load · ":"Replay · ")+elapsed.textContent;
    }else{
      // Search only the interval since the previous audio timestamp,
      // never the previous display selection. No accumulated delay.
      pose=poses.crossing(lastAudio,data);
      if(pose!==data)present();
    }
    lastAudio=data;
    if(lastPose!==pose){lastPose=pose;probe(pose,performing||selected>=0||!!clip.length);}
  }
  const breath=document.getElementById("breath") as HTMLInputElement;
  const grip=document.getElementById("grip") as HTMLInputElement;
  const trim=document.getElementById("lipTrim") as HTMLInputElement;
  const gripValue=document.getElementById("gripValue")!;
  const lipValue=document.getElementById("lipValue")!;
  const label=document.getElementById("fingering")!,attack=document.getElementById("retouch")!;
  const room=document.getElementById("room") as HTMLInputElement;
  const held=new Map<string,HeldNote>();
  const midi=document.getElementById("midi") as HTMLButtonElement;
  const arm=document.getElementById("midiArm") as HTMLButtonElement;
  const info=document.getElementById("midiStatus")!;
  const help=document.getElementById("midiHelp")!;
  let bus:ReturnType<typeof listenToMidi>|undefined,devices="",chosen=false;
  const perform=document.getElementById("performScore") as HTMLButtonElement;
  const vibrato=document.getElementById("vibrato") as HTMLButtonElement;
  let performing=false,run=0;
  let selected=-1,node:AudioWorkletNode|undefined,late=0;
  let starting=false,failed=false,wet:GainNode|undefined,dry:GainNode|undefined;
  const url=URL.createObjectURL(new Blob([source],{type:"text/javascript"}));
  const worker=new Worker(url,{type:"module"}),bridge=new MessageChannel();
  const config={wasm,flags,notes,...settings};
  const switcher=document.getElementById("latency") as HTMLAnchorElement;
  const route=new URL(location.href);
  const mode=route.searchParams.get("audio");
  // Before the audio clock starts there is no time axis to replay.
  // Keep current controls, then start only the still-held key or score.
  // Use the same bounded representation if the worker falls behind.
  const pending=new Map<string,Gesture>();
  function remember(g:Gesture){
    const id="grip" in g?"grip":"lipTrim" in g?"lipTrim":"waver" in g?"waver":"playing";
    pending.delete(id);pending.set(id,g);
  }
  let send=remember;
  const name=(i:number)=>notes[i]!.concert.replace("A#","B♭").replace("#","♯");
  const shortcuts=new Map<string,number>();
  const keys=new Map<number,HTMLButtonElement>();
  function highlight(){
    for(const [i,b] of keys){
      const pressed=String(i===selected);
      if(b.getAttribute("aria-pressed")!==pressed)b.setAttribute("aria-pressed",pressed);
    }
  }
  function scoreMode(on:boolean){
    performing=on;
    perform.textContent=on?"Stop solo":"Play Tosca live";
    perform.setAttribute("aria-pressed",String(on));
    breath.disabled=vibrato.disabled=on;
    attack.toggleAttribute("disabled",on);
    selected=-1;label.textContent="—";highlight();
  }
  const controller=toscaMidi(held,byMidi,{
    ready(){
      if(failed||document.hidden)return false;
      if(!starting){
        info.textContent="Tap Start MIDI or play an on-screen key first.";
        return false;
      }
      if(clip.length && !onset)live();
      return true;
    },
    outside(name,note){info.textContent=name+" · Note "+note+" outside D3–B♭5 (50–82).";},
    changed:update
  });
  let lastTrim=0,lastWave=0,lastGrip=grip.valueAsNumber/100;
  function expression(){
    const key=Array.from(held.values()).at(-1)?.midi;
    const manual=grip.valueAsNumber/100;
    const playing=key?controller.shape(key,manual):undefined;
    const effort=playing?.grip??manual;
    if(effort!==lastGrip){
      gripValue.textContent=Math.round(effort*100)+"%";
      send({grip:effort});lastGrip=effort;
    }
    const lipTrim=Math.max(-30,Math.min(30,trim.valueAsNumber+(playing?.trim??0)));
    const waver=vibrato.getAttribute("aria-pressed")==="true"?1:playing?.waver??0;
    if(lipTrim!==lastTrim){
      const display=Math.round(lipTrim);
      lipValue.textContent=(display>0?"+":"")+display+" µm";
      send({lipTrim});lastTrim=lipTrim;
    }
    if(waver!==lastWave){send({waver});lastWave=waver;}
    if(bus){
      const text=playing?playing.source+" · Vibrato "+Math.round(waver*100)+"%":devices;
      if(info.textContent!==text)info.textContent=text;
    }
    return playing;
  }
  function update(touch=false,release?:number){
    if(touch && clip.length && !onset)live();
    if(performing){
      if(!held.size)return;
      scoreMode(false);
    }
    const current=Array.from(held.values()).at(-1);
    selected=current?.i??-1;
    const text=selected<0?"—":name(selected);
    if(label.textContent!==text){label.textContent=text;highlight();}
    const pressure=Math.min(expression()?.breath??breath.valueAsNumber,notes[selected]?.concert==="A#5"?2350:3000);
    const value=document.getElementById("breathValue")!,reading=(pressure/1000).toFixed(2)+" kPa";
    if(value.textContent!==reading)value.textContent=reading;
    if(!failed)send({note:selected,breath:pressure,touch,release});
  }
  function release(){
    if(!held.size && !performing)return;
    if(performing)scoreMode(false);
    controller.clear();update();
  }
  function fail(){
    if(failed)return;
    failed=true;release();pending.clear();
    disconnect();midi.disabled=true;
    send=()=>{};
    perform.disabled=true;
    for(const key of keys.values())key.disabled=true;
    if(node)node.port.onmessage=null;
    node?.disconnect();worker.terminate();
    status.textContent="Live audio stopped. Reload in a browser with AudioWorklet and WebAssembly.";
  }
  // Prepare the instrument and compute the room impulse before the first
  // gesture. The browser audio device itself opens on a user action.
  const prepared=new Promise<{impulse?:Float32Array;direct:boolean;shared?:ArrayBufferLike}>(resolve=>{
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
  grip.oninput=()=>{expression();};
  trim.oninput=()=>{expression();};
  async function start(){
    if(failed)return;
    const ctx=context();
    if(starting)return;
    starting=true;arm.hidden=true;
    if(bus)info.textContent=devices;
    status.textContent="Preparing the reed…";
    try{
      if(ctx.sampleRate!==48000)throw Error("Expected a 48 kHz context");
      const [{direct,impulse,shared}]=await Promise.all([prepared,ctx.audioWorklet.addModule(url)]);
      if(failed)return;
      URL.revokeObjectURL(url);
      route.searchParams.set("audio",direct?"buffered":"direct");
      switcher.href=route.href;
      switcher.textContent=direct?"Use buffer":"Try direct";
      switcher.title=direct?"Reload with extra buffering if the sound breaks up":"Reload with synthesis on the audio thread for lower latency";
      switcher.hidden=false;
      const voice=node=new AudioWorkletNode(ctx,direct?"tosca-reed":"tosca-air",{
        processorOptions:direct?config:{shared},numberOfInputs:0,numberOfOutputs:2,outputChannelCount:[1,1]
      });
      const commands=shared?gestures(shared):undefined;
      node.port.onmessage=({data})=>{
        if(data==="late"){
          status.textContent="Audio buffer ran dry "+(++late)+"×. Try a lighter view or close other tabs.";
        }else{
          poses.push(data);present();
        }
      };
      node.onprocessorerror=fail;
      if(direct){
        worker.terminate();
        bridge.port1.close();
        send=gesture=>voice.port.postMessage(gesture);
      }else{
        if(shared)bridge.port1.close();
        else node.port.postMessage(bridge.port1,[bridge.port1]);
        if(commands){
          // Never wait on the UI or audio thread. During saturation,
          // retain the latest intent (especially note-off) for each
          // control, in order. New events cannot pass an older retry.
          let retry=false;
          const flush=()=>{
            retry=false;
            for(const [id,g] of pending){
              if(!commands.send(g)){
                retry=true;setTimeout(flush,5);break;
              }
              pending.delete(id);
            }
            if(!failed)worker.postMessage(null);
          };
          send=g=>{remember(g);if(!retry)flush();};
        }else send=g=>worker.postMessage(g);
      }
      const initial=Array.from(pending.values());
      pending.clear();
      for(const gesture of initial)if(!("note" in gesture && gesture.note<0))send(gesture);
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
  function press(id:string,i:number){
    if(failed||i<0||held.get(id)?.i===i)return;
    if(clip.length && !onset)live();
    if(!held.size)void start().catch(fail);
    held.delete(id);held.set(id,{i});update();
  }
  function lift(id:string){
    const active=Array.from(held.keys()).at(-1)===id;
    if(held.delete(id)&&active)update();
  }
  function add(i:number,letter:string){
    const key=document.createElement("button");
    key.disabled=failed;
    shortcuts.set(letter,i);keys.set(i,key);
    key.dataset.note=String(i);
    key.setAttribute("aria-keyshortcuts",letter);
    key.innerHTML="<kbd>"+letter+"</kbd><b>"+name(i)+"</b>";
    function pressPointer(e:PointerEvent){
      if(e.button!==0)return;
      e.preventDefault();key.setPointerCapture(e.pointerId);
      press(String(e.pointerId),i);
    }
    key.onpointerdown=pressPointer;
    key.onpointermove=e=>{
      const id=String(e.pointerId);
      // With another button held, the primary button changes on pointermove.
      if(e.pointerType!=="touch"){
        if(!(e.buttons&1)){
          // A new primary press must target the key under the pointer.
          if(key.hasPointerCapture(e.pointerId))key.releasePointerCapture(e.pointerId);
          return lift(id);
        }
        if(e.button===0&&e.buttons>1)return pressPointer(e);
      }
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
  perform.disabled=false;
  perform.onclick=()=>{
    if(clip.length)live();
    if(performing){release();return;}
    layout(0);
    void start().catch(fail);
    scoreMode(true);
    send({perform:++run});
  };
  vibrato.onclick=()=>{
    const waver=vibrato.getAttribute("aria-pressed")!=="true";
    vibrato.setAttribute("aria-pressed",String(waver));
    expression();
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
    if(e.repeat && held.has(e.code)){e.preventDefault();return;}
    // Focused note buttons are momentary keys. Reserve synthetic click
    // toggles for assistive activation, not Enter's native auto-repeat.
    if(e.target instanceof HTMLButtonElement && bed.contains(e.target) &&
        (e.key==="Enter" || e.code==="Space")){
      e.preventDefault();
      if(!e.repeat)press(e.code||e.key.toUpperCase(),Number(e.target.dataset.note));
      return;
    }
    if(e.key.toUpperCase()==="V"){if(!e.repeat)vibrato.click();return;}
    if(!performing && selected>=0 && (e.key==="ArrowUp"||e.key==="ArrowDown") &&
        !(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement ||
          e.target===document.getElementById("viewport"))){
      e.preventDefault();
      breath.valueAsNumber+=e.key==="ArrowUp"?50:-50;
      breath.dispatchEvent(new Event("input"));
      return;
    }
    if(e.code==="Space" && !performing && selected>=0){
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
    for(const {midi:key} of held.values())if(key)key.manual=breath.valueAsNumber;
    update();
  };
  function disconnect(){
    // Remove all inputs at once so disposing several controllers cannot
    // briefly sound a note from another one on the way out.
    const current=Array.from(held.values()).at(-1);
    for(const [id,note] of held)if(note.midi)held.delete(id);
    bus?.dispose();bus=undefined;
    if(current?.midi)update();
    midi.setAttribute("aria-pressed","false");
    arm.hidden=info.hidden=help.hidden=true;
  }
  function connect(){
    midi.setAttribute("aria-pressed","true");
    info.hidden=help.hidden=false;
    arm.hidden=starting;
    bus=listenToMidi(controller.attach,(text,denied)=>{
      devices=text;
      if(denied){disconnect();info.hidden=false;}
      info.textContent=text;
      if(!denied)expression();
    });
  }
  arm.onclick=()=>{void start().catch(fail);};
  midi.hidden=typeof navigator.requestMIDIAccess!=="function";
  if(midi.hidden){
    info.hidden=false;
    info.textContent="Web MIDI unavailable here. Play with keys, mouse or touch.";
  }else{
    // A MIDI message cannot unlock the browser's audio context. Only a
    // visitor gesture can start the voice or request a new MIDI grant.
    void midiPermission().then(state=>{
      if(state==="granted" && !chosen && !failed)connect();
    }).catch(()=>{
      if(chosen||failed)return;
      disconnect();info.hidden=false;
      info.textContent="Tap MIDI to connect a controller.";
    });
    midi.onclick=()=>{
      chosen=true;
      if(bus)disconnect();
      else{void start().catch(fail);connect();}
    };
  }
  window.addEventListener("blur",release);
  return release;
}
