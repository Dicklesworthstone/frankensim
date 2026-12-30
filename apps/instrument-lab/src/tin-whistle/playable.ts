import processor from "./playable.worklet.js?raw";
import liveDevice from "../coveredDuct.wasm?url";
import {fullScalePa,instrument} from "./take.ts";
import type {book} from "./studyArchive.ts";
import {liveGrip,liveCard,ornament} from "./liveFingers.ts";
import {present} from "./workshop.ts";
import {paper,pitch,mint,trace} from "./observatory.ts";
import type {stage} from "./recitalStage.ts";
import {poseWidth} from "../windBoundary.ts";
import type {Region} from "../windAnatomy.ts";
import {contactForce,digitAt,digitName} from "../windContacts.ts";
import {listenToMidi} from "../live/midiPorts.ts";
import {midiPermission} from "../live/midiInput.ts";
import type {Held} from "../live/monophonicMidi.ts";
import {controller,fingering,gesture,midiName} from "./controller.ts";
import {liveArticulation} from "./liveArticulation.ts";
import {insistOn} from "../insist.ts";
import "./playable.css";

type Scene=Awaited<ReturnType<typeof stage>>;
type View="holes"|"edge"|"column"|"strokes"|Exclude<Region,"grip">;
const attacks={
  auto:"Overlap to slur. Repeat a key to tongue it.",
  link:"Keep the air moving until all keys are up.",
  soft:"Brush the tongue close to the palate.",
  tongue:"Close the air with the tongue, then let go.",
};
type Attack=keyof typeof attacks;
const get=(id:string)=>document.getElementById(id)!;
const rows=[
  ["high-shades","23567",["E♭6","F6","A♭6","B♭6","C7"]],
  ["high-keys","QWERTYUO",["D6","E6","F♯6","G6","A6","B6","C♯7","D7"]],
  ["low-shades","ZXVBN",["E♭5","F5","A♭5","B♭5","C6"]],
  ["low-keys","ASDFGHJK",["D5","E5","F♯5","G5","A5","B5","C♯6","D6"]]
] as const;
const transposed:Record<string,string>={D:"E♭","E♭":"E",E:"F",F:"F♯","F♯":"G",G:"A♭","A♭":"A",A:"B♭","B♭":"B",B:"C",C:"C♯","C♯":"D"};

// Live play needs pads that cover the holes. The published recital was
// solved on an earlier device without them, so don't take the recital's.
let compiled:Promise<WebAssembly.Module>|undefined;
function solver(){
  return compiled??=insistOn(liveDevice,bytes=>WebAssembly.compile(bytes))
    .catch(e=>{compiled=undefined;throw e;});
}

export function playable(context:()=>AudioContext,restore:()=>void){
  const dialog=get("live") as HTMLDialogElement,show=present(dialog);
  const pressure=get("live-pressure") as HTMLInputElement;
  const roll=get("live-roll") as HTMLInputElement;
  const vibrato=get("live-vibrato");
  let pulsate=false;
  const keyboard=get("live-keys"),scope=get("live-wave") as HTMLCanvasElement;
  const help=get("live-help"),reading=get("live-reading");
  // Messages are read out. The readings that follow every breath are not.
  const tell=(message:string)=>{help.ariaLive="polite";help.textContent=message;};
  const labels=get("live-labels");
  const lens=get("live-strokes") as HTMLCanvasElement,follow=get("live-follow") as HTMLButtonElement;
  const strokes=liveArticulation(lens,follow);
  const modes=dialog.querySelectorAll<HTMLButtonElement>("[data-attack]");
  let attack:Attack="auto";
  for(const button of modes)button.onclick=()=>{
    attack=button.dataset.attack as Attack;
    for(const b of modes)b.setAttribute("aria-pressed",String(b===button));
    get("live-technique").textContent=attacks[attack];
  };
  let hole=4;
  const holes=digitAt.map((_,i)=>{
    const b=document.createElement("button");
    b.type="button";b.disabled=true;
    b.setAttribute("aria-label","Inspect hole "+(i+1));
    b.onclick=()=>{hole=i+1;showView("pad");};
    get("live-holes").append(b);
    return b;
  });
  const shortcuts=new Map<string,HTMLButtonElement>();
  const byName=new Map<string,HTMLButtonElement>();
  type Key=Held&{key?:HTMLButtonElement};
  const held=new Map<string,Key>();
  let sounding:Key|undefined;
  let keys:ReturnType<typeof instrument>["keys"]=[];
  const connect=get("live-connect") as HTMLButtonElement,layout=get("live-layout");
  const wheel=get("live-wheel") as HTMLSelectElement;
  const audio=get("live-audio"),devices=get("live-midi");
  const hint="Hold a key or touch a note. Try A S D F G F D S.";
  let midi:ReturnType<typeof listenToMidi>|undefined,air:number|undefined;
  let forgetAudio=()=>{};
  let node:AudioWorkletNode|undefined,loaded:Promise<void>|undefined;
  let scene:Scene|undefined,view:View="holes",epoch=0,raf=0;
  let packet:Float32Array|undefined;
  let rig:number[][]|undefined;
  const active=()=>dialog.open;
  const selected=()=>Array.from(held.values()).at(-1);
  // Map MIDI event times to the same clock as touch and keyboard.
  // Two quanta of headroom preserve the spacing of tightly grouped
  // messages. Late events go to the next available sample in order.
  let midiTime:number|undefined,lastFrame=0;
  function send(type:string,message:object={}){
    if(!node)return;
    const now=performance.now(),ctx=node.context;
    const offset=midiTime===undefined?0:Math.min(0,(midiTime-now)*.001);
    const frame=Math.max(lastFrame,Math.round(ctx.currentTime*ctx.sampleRate+Math.max(0,256+offset*ctx.sampleRate)));
    lastFrame=frame;
    node.port.postMessage({type,frame,...message});
  }
  function tongue(){send("tongue",{attack});}
  function resume(){
    const current=epoch,ctx=context();
    if(ctx.state!=="running")void ctx.resume().catch(()=>{
      if(current===epoch&&node)problem("Audio is blocked. Allow sound and reopen the player.");
    });
  }
  audio.onclick=resume;
  function inhale(){
    // Drawing breath may be the visitor's first gesture on a direct
    // link. Start the audio clock here just as we do on the first key.
    if(!active()||!node)return;
    resume();
    send("inhale");
  }
  function describe(){
    const k=selected();
    const input=k?.device?k.device+" · "+midiName(k.note)+" → "+k.key!.dataset.note:"";
    const breath=air===undefined?"":"Breath "+Math.round(100*air)+"%";
    const grip=k?.key?controls(k):null;
    const pulse=grip?.vibrato?"Vibrato · "+(grip.pad<0?"breath":rig?
      digitName(digitAt[5-grip.pad]!,rig):"hole "+(6-grip.pad)):"";
    const text=[input,breath,pulse].filter(Boolean).join(" · ")||hint;
    if(help.textContent===text)return;
    help.ariaLive="off";help.textContent=text;
  }
  function draw(){
    raf=0;
    if(!active()||!packet||!node)return;
    const row=packet.subarray(1024,1190),pose=packet.subarray(1190,1190+poseWidth);
    const hz=pitch(packet.subarray(0,1024),432);
    const label=selected()?.key?.dataset.note;
    const incoming=pose[96]!;
    const effort=incoming>1?"In "+(incoming<100?Math.round(incoming)+" mL/s":(incoming/1000).toFixed(1)+" L/s")
      :Math.round(row[0]!)+" Pa";
    const volume=rig?((pose[128]!+pose[129]!)/1000).toFixed(2)+" L":"";
    const digit=digitAt[hole-1]!,at=8*digit;
    function detail(){
      if(!rig)return effort+" · "+row[2]!.toFixed(1)+" m/s";
      switch(view){
        case "pad":return digitName(digit,rig)+" · "+contactForce(pose[at+3]!)+" · "+pose[at+1]!.toFixed(2)+" mm pressed";
        case "joints":return digitName(digit,rig)+" · Flex "+pose[at+4]!.toFixed(1)+" · Ext "+pose[at+5]!.toFixed(1)+" N";
        case "balance":return "Thumbs "+contactForce(pose[3]!)+" / "+contactForce(pose[75]!);
        case "seal":return "Lips "+contactForce(pose[90]!)+" / "+contactForce(pose[82]!);
        case "mouth":return (pose[86]!>0?"Tongue "+contactForce(pose[86]!):"Tongue clear")+" · "+effort;
        case "chest":return volume+" · "+pose[133]!.toFixed(1)+" mm · "+effort;
        default:return effort+" · "+row[2]!.toFixed(1)+" m/s · "+volume;
      }
    }
    if(audio.hidden){
      reading.textContent=(label?label+" · ":"")+detail();
      get("live-pitch").textContent=hz?Math.round(hz)+" Hz":"— Hz";
    }
    // Solver port zero is nearest the foot. Show the head on the left.
    holes.forEach((h,i)=>{
      const opening=row[157-i]!;
      // The solver reports an area fraction. Match the dark area of
      // the disk even for a slight lift of the pad.
      h.style.setProperty("--radius",100*Math.sqrt(opening)+"%");
      const name=rig?digitName(digitAt[i]!,rig):"Hole "+(i+1);
      const text=name+" · "+Math.round(opening*100)+"% open · Inspect pad";
      if(h.title!==text){h.title=text;h.setAttribute("aria-label",text);}
    });
    const pen=paper(scope);
    pen.line(0,pen.h/2,pen.w,pen.h/2,"#335860");
    trace(pen,1024,i=>[i*pen.w/1023,pen.h*(.5-.48*packet![i]!/fullScalePa)],mint);
    if(view==="strokes")strokes.draw();
    else if(view==="edge"||view==="column")scene?.show(view,row,true);
    else scene?.show("holes",row,true,undefined,rig?{rig,pose,region:view==="holes"?"grip":view,
      hole,labels:labels.getAttribute("aria-pressed")==="true"}:undefined);
  }
  function schedule(){
    if(!raf)raf=requestAnimationFrame(draw);
  }
  function controls(current:Key){
    const index=Number(current.key!.dataset.index);
    const x=current.read?.();
    const move=x?gesture(x,keys[index]!.name):undefined;
    const demand=pressure.valueAsNumber/100*(move?.effort??1);
    const tilt=roll.valueAsNumber/100+(move?.roll??0);
    const grip=liveGrip(keys,index,Math.max(-1,Math.min(1,tilt)),
      Math.min(1.2,Math.max(0,demand))*(air??1),x?.velocity);
    const depth=wheel.value==="vibrato"?x?.modulation??0:0;
    return {...grip,vibrato:Math.max(depth,x?.tremolo??0,pulsate ? .9 : 0)};
  }
  function effort(){
    const current=selected();
    if(!current)return;
    send("breath",controls(current));
  }
  function techniques(key?:HTMLButtonElement){
    const shape=key?ornament(keys[Number(key.dataset.index)]!.name):"roll";
    const labels=shape==="cran"?
      [["Cut","Lift the right middle finger"],["Foot","Lift the right ring finger"],["Cran","Three cuts on the same breath"]]:
      shape==="pats"?
      [["Pat","Strike with the left middle finger"],["Tap","Strike with the left index finger"],["Double","Play both strikes"]]:
      [shape==="flick"?["Flick","Partly lift the left ring finger"]:["Cut","Lift a finger and land it again"],
        ["Tap","Strike a hole with a fingertip"],["Roll","Cut, return to the note, then tap"]];
    ["live-cut","live-tap","live-ornament"].forEach((id,i)=>{
      const button=get(id),[name,title]=labels[i]!;
      if(button.title===title)return;
      button.title=title!;
      button.querySelector("span")!.textContent=wheel.options[i]!.textContent=name!;
    });
  }
  function change(pressed=false,release?:number){
    const current=selected(),key=current?.key;
    if(current===sounding){effort();describe();return;}
    const repeated=key&&sounding?.key?.dataset.index===key.dataset.index;
    sounding=current;
    techniques(key);
    for(const b of shortcuts.values())b.setAttribute("aria-pressed",String(b===key));
    if(current&&key){
      // A previous key uncovered by a release is joined on the same
      // air column. A repeated press has its own tongue unless tied.
      const x=current.read?.();
      const stroke=!pressed||x?.legato?"link":attack==="auto"&&repeated?"tongue":attack;
      send("on",{index:Number(key.dataset.index),velocity:x?.velocity,attack:stroke,...controls(current)});
    }else send("off",{velocity:release});
    describe();
  }
  function silence(){
    pulsate=false;
    vibrato.setAttribute("aria-pressed","false");
    if(held.size){held.clear();change();}
    midi?.reset();
    send("silence");
    lastFrame=0;
    if(node)describe();
  }
  function centre(){
    roll.value="0";roll.dispatchEvent(new Event("input"));
  }
  get("live-reset").onclick=()=>{silence();centre();};
  function disconnect(){
    forgetAudio();
    silence();send("end");
    midi?.dispose();midi=undefined;
    air=undefined;connect.disabled=true;layout.hidden=audio.hidden=true;
    for(const b of holes)b.disabled=true;
    for(const b of shortcuts.values())b.disabled=true;
    get("live-pitch").textContent="— Hz";
    if(node){
      node.port.onmessage=null;node.onprocessorerror=null;
      node.disconnect();node.port.close();node=undefined;
    }
  }
  function close(){
    if(!active())return;
    ++epoch;disconnect();packet=undefined;rig=undefined;
    cancelAnimationFrame(raf);raf=0;
    get("hall").after(get("stage"),get("trace"));
    get("context").after(get("renderer"));
    scene?.invalidate();scene=undefined;
    dialog.close();restore();
  }
  function problem(message:string){
    disconnect();
    tell(message);
    dialog.dataset.status="error";
    reading.textContent="Audio paused";
  }
  function hold(id:string,b?:HTMLButtonElement){
    if(!active()||!node||held.get(id)?.key===b)return;
    if(b)resume();
    held.delete(id);
    if(b)held.set(id,{key:b,note:Number(b.dataset.index)});
    change(!!b);
  }
  function keyAt(e:PointerEvent){
    const target=document.elementFromPoint(e.clientX,e.clientY);
    const button=target?.closest<HTMLButtonElement>("#live-keys button");
    // Crossing the gutter between pads is still a slur. Leaving the
    // keyboard entirely releases the breath even under pointer capture.
    if(button)return button;
    if(keyboard.contains(target))return held.get(String(e.pointerId))?.key;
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
  keyboard.onpointercancel=keyboard.onlostpointercapture=e=>hold(String(e.pointerId));
  keyboard.onpointerup=e=>{
    hold(String(e.pointerId));
    // A finger's touch counts as a tap only once it lifts.
    if(active()&&node)resume();
  };
  window.addEventListener("keydown",e=>{
    if(!active()||e.defaultPrevented||e.metaKey||e.ctrlKey||e.altKey)return;
    // Keep native selection and keyboard focus. A wheel assignment
    // shouldn't swallow the next note or ornament on the typing keys.
    if(e.target===wheel&&!/^(Key|Digit)/.test(e.code)&&!(e.code==="Space"&&held.size))return;
    if(e.code==="Enter"||e.code==="NumpadEnter"||e.code==="Space"){
      const pad=(e.target as HTMLElement)?.closest<HTMLButtonElement>("#live-keys button");
      if(pad||held.has(e.code)){
        e.preventDefault();
        if(pad&&!e.repeat)hold(e.code,pad);
        return;
      }
    }
    if(e.target!==pressure&&e.target!==roll&&(e.code==="ArrowLeft"||e.code==="ArrowRight"||e.code==="Home")){
      e.preventDefault();
      if(e.code==="Home")centre();
      else {roll.stepUp(e.code==="ArrowRight"?5:-5);roll.dispatchEvent(new Event("input"));}
      return;
    }
    if((e.code==="ArrowUp"||e.code==="ArrowDown")&&e.target!==pressure&&e.target!==roll){
      e.preventDefault();
      pressure.stepUp(e.code==="ArrowUp"?2:-2);
      pressure.dispatchEvent(new Event("input"));
      return;
    }
    const b=shortcuts.get(e.code);
    if(e.code==="KeyI"||e.code==="KeyL"||e.code==="KeyP"||e.code==="KeyM"){
      e.preventDefault();
      if(!e.repeat){
        if(e.code==="KeyI")inhale();
        else if(e.code==="KeyM")vibrato.click();
        else send(e.code==="KeyL"?"tap":"roll");
      }
      return;
    }
    const space=e.code==="Space"&&(held.size>0||!(e.target as HTMLElement)?.matches("button:focus-visible"));
    if(!b&&e.code!=="KeyC"&&!space)return;
    e.preventDefault();
    if(!e.repeat){
      if(b)hold(e.code,b);
      else if(space)tongue();
      else send("cut");
    }
  });
  window.addEventListener("keyup",e=>{if(held.has(e.code)){e.preventDefault();hold(e.code);}});
  window.addEventListener("blur",silence);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)silence()});
  get("live-exit").onclick=close;
  dialog.oncancel=close;
  get("live-cut").onclick=()=>send("cut");
  get("live-tap").onclick=()=>send("tap");
  get("live-ornament").onclick=()=>send("roll");
  get("live-tongue").onclick=tongue;
  get("live-inhale").onclick=inhale;
  vibrato.onclick=()=>{
    pulsate=!pulsate;
    vibrato.setAttribute("aria-pressed",String(pulsate));
    effort();describe();
  };
  wheel.onchange=()=>{effort();describe();};
  pressure.oninput=()=>{
    get("effort").textContent=pressure.value+"%";
    effort();
  };
  roll.oninput=()=>{
    get("roll-value").textContent=(roll.valueAsNumber>0?"+":"")+roll.value+"%";
    effort();
  };
  roll.ondblclick=centre;
  const views=dialog.querySelectorAll<HTMLButtonElement>("[data-live-view]");
  function showView(next:View){
    view=next;
    for(const v of views)v.setAttribute("aria-pressed",String(v.dataset.liveView===view));
    holes.forEach((h,i)=>h.setAttribute("aria-pressed",String((view==="pad"||view==="joints")&&i+1===hole)));
    lens.hidden=view!=="strokes";
    reading.hidden=view==="strokes";
    labels.hidden=view==="column"||view==="edge"||view==="strokes";
    if(lens.hidden)follow.hidden=true;
    scene?.adjust(0);schedule();
  }
  for(const b of views)b.onclick=()=>showView(b.dataset.liveView as View);
  labels.onclick=()=>{
    labels.setAttribute("aria-pressed",String(labels.getAttribute("aria-pressed")!=="true"));
    if(labels.getAttribute("aria-pressed")==="true")scene?.adjust(0);
    schedule();
  };
  function loadProcessor(ctx:AudioContext){
    const url=URL.createObjectURL(new Blob([processor],{type:"text/javascript"}));
    return ctx.audioWorklet.addModule(url).finally(()=>URL.revokeObjectURL(url));
  }
  function setupMidi(ctx:AudioContext,eb:boolean,current:number){
    const available=typeof navigator.requestMIDIAccess==="function";
    const valid=()=>current===epoch&&active()&&!!node;
    const white=()=>layout.getAttribute("aria-pressed")==="true";
    const range=()=>{
      get("live-range").textContent=!available?"":white()?"C3 or C5 · white keys":(eb?"E♭5–E♭7":"D5–D7")+" · also two octaves lower";
    };
    connect.hidden=get("live-expression").hidden=get("live-map").hidden=!available;
    connect.disabled=false;connect.textContent="Connect MIDI";
    layout.hidden=true;
    layout.onclick=()=>{
      midi?.reset();
      layout.setAttribute("aria-pressed",String(!white()));
      range();describe();
    };
    range();
    if(!available){devices.textContent="Unavailable here. Use keys or touch.";return;}
    devices.textContent="All inputs · all channels · MPE";
    function start(){
      if(!valid()||midi)return;
      const attach=controller(held,eb,{
        available:valid,white,
        outside:(name,note)=>{
          tell(name+" · "+midiName(note)+(white()?" · Use a white key":" · Outside this scale."));
        },
        change:(pressed,release)=>{
          const k=selected();
          if(k&&!k.key)k.key=byName.get(fingering(k.note,eb,white())!)!;
          change(pressed,release);
        },
        breath:value=>{air=value;describe();effort();},
        wheel:()=>{
          if(wheel.value==="tongue")tongue();
          else if(wheel.value!=="vibrato")send(wheel.value);
        }
      });
      connect.disabled=true;
      midi=listenToMidi((id,name)=>{
        const input=attach(id,name);
        return {
          accept(message,time){
            if(!valid()||document.hidden)return;
            if(ctx.state!=="running"&&message.kind==="noteon"){
              tell("Choose Enable sound, then play your note again.");
              return;
            }
            midiTime=Number.isFinite(time)?time:undefined;
            try{input.accept(message,time);}finally{midiTime=undefined;}
          },
          reset:input.reset
        };
      },(message,denied)=>{
        if(!valid())return;
        devices.textContent=message;
        connect.disabled=false;
        if(denied){
          midi?.dispose();midi=undefined;
          connect.textContent="Retry MIDI";layout.hidden=true;
        }else {
          connect.textContent="Disconnect";layout.hidden=false;
        }
      });
    }
    let manual=false;
    connect.onclick=()=>{
      if(!valid())return;
      manual=true;
      if(midi){
        midi.dispose();midi=undefined;
        devices.textContent="Disconnected";layout.hidden=true;
        connect.textContent="Connect MIDI";describe();
      }else {resume();start();}
    };
    // Permission can resolve after an explicit click, a close or a new visit.
    void midiPermission().then(state=>{if(state==="granted"&&!manual)start();});
  }
  async function open(b:ReturnType<typeof book>,drawing:Promise<Scene|undefined>){
    if(active())return;
    const current=++epoch,eb=b.body!=="clare";
    get("live-card").textContent=(eb?"E♭":"D")+" · "+(b.source.wall.aurum?"14K gold":"Brass")+" · Near mic";
    reading.textContent="Preparing…";get("live-pitch").textContent="— Hz";
    tell("Starting the 48 kHz air column…");
    devices.textContent="Preparing…";
    connect.disabled=true;layout.hidden=audio.hidden=true;
    get("live-range").textContent="";
    dialog.dataset.status="loading";
    strokes.reset();
    lastFrame=0;
    shortcuts.clear();byName.clear();
    for(const [id] of rows)get(id).replaceChildren();
    get("live-scene").append(get("stage"),get("trace"),get("renderer"));
    show();
    void drawing.then(s=>{
      if(current!==epoch)return;
      if(!s)get("renderer").textContent="3D unavailable · audio and measurements remain active";
      scene=s;scene?.invalidate();scene?.frameAt(0);schedule();
    });
    try{
      const ctx=context();
      if(navigator.userActivation?.isActive)resume();
      if(!ctx.audioWorklet||ctx.sampleRate!==48000)throw Error("A secure page with 48 kHz AudioWorklet support is required.");
      loaded??=loadProcessor(ctx).catch(e=>{loaded=undefined;throw e});
      const [module]=await Promise.all([solver(),loaded]);
      if(current!==epoch)return;
      const card=liveCard(b.near);
      const voice=instrument(module,card,"breath");
      keys=voice.keys;
      const idle=voice.step({mask:0,pa:0,tongue:0});
      rig=voice.body?.rig;
      packet=new Float32Array(1190+(rig?poseWidth:0));
      packet.set(idle.subarray(128+15*166,128+16*166),1024);
      if(voice.body)packet.set(voice.body.pose.subarray(15*poseWidth),1190);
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
        const code=codes[j]!;
        shortcuts.set((/\d/.test(code)?"Digit":"Key")+code,button);get(id).append(button);
        byName.set(note,button);
      });
      node=new AudioWorkletNode(ctx,"whistle-player",{numberOfInputs:0,numberOfOutputs:1,
        outputChannelCount:[1],processorOptions:{module,card:new TextEncoder().encode(card),
          edge:voice.edge,turbulence:voice.turbulence,fullScale:fullScalePa,body:voice.body?.options,history:true}});
      node.port.onmessage=e=>{
        if(current!==epoch)return;
        const message:Float32Array=e.data;
        strokes.ingest(message);
        packet=message;
        schedule();
      };
      node.onprocessorerror=()=>problem("The air column stopped. Close and reopen to restart.");
      node.connect(ctx.destination);
      const state=()=>{
        audio.hidden=ctx.state==="running";
        if(!audio.hidden){
          silence();reading.textContent="Audio paused";
          get("live-pitch").textContent="— Hz";
        }else schedule();
      };
      ctx.addEventListener("statechange",state);
      forgetAudio=()=>ctx.removeEventListener("statechange",state);
      state();setupMidi(ctx,eb,current);
      for(const b of holes)b.disabled=!rig;
      showView(view);
      pressure.dispatchEvent(new Event("input"));
      dialog.dataset.status="ready";
      tell(hint);
      schedule();
    }catch(e){
      if(epoch===current)problem(e instanceof Error?e.message:"Could not start live audio.");
    }
  }
  return {open,active,close};
}
