// A visitor supplies post-escapement velocity. The real-time solver has
// no finger or key displacement state. Illuminate held keys, never borrow
// a recital gesture or project the small board onto the recital basis.
import {LivePianoClient,midiVelocityToMS,type PianoSnapshot} from "./live/pianoClient";
import {output} from "./steinwayAudio";
import {black} from "./steinwayAction";
import {bars,byId,metrics,write} from "./steinwayPlots";
import {clamp,keyName,type Frame} from "./steinwayTrace";

export function livePiano(base:Frame,stations:number,update:(f:Frame)=>void){
  const host=byId("keyboard");
  const events=new AbortController(),{signal}=events;
  host.innerHTML=`<div class="choices">
    <label>Hammer <input aria-label="Hammer speed" id="hammer" type="range" min="0.3" max="4.5" step="0.1" value="2.6"><output id="speedMS">2.6 m/s</output></label>
    <button id="sustain">Sustain</button><button id="soft">Una corda</button><button id="middle">Sostenuto</button>
    <button id="midi">Connect MIDI</button><button id="allOff">Release all</button><span id="liveState" role="status">Starting engine…</span>
    </div><div class="pianoScroll"><div class="keys"></div></div>
    <p>Play A W S E D F T G Y H U J K from middle C. Z and X move an octave. Hold Space for sustain or Shift for a silent key. Swipe across the keys to glide.</p>`;
  const keyboard=host.querySelector<HTMLElement>(".keys")!;
  const scroll=keyboard.parentElement!;
  const keys=new Map<number,HTMLButtonElement>();
  const pressed=new Map<string,number>();
  const codes="awsedftgyhujk";
  const pedalMap=new Map<string,[string,number]>();
  let client:LivePianoClient|undefined;
  let access:MIDIAccess|undefined,octave=60,underruns=0,info:PianoSnapshot|undefined;
  const ctx=output();
  const gain=ctx.createGain();gain.gain.value=.7;gain.connect(ctx.destination);
  const frame:Frame={...base,live:new Map(),key:new Map(),hammer:new Map(),contacting:new Map(),
    wire:new Map(),energy:new Float32Array(88),ledger:new Float32Array(19),foot:new Float32Array(11),
    blow:undefined,press:undefined,sample:0};
  const show=(s:string)=>{if(!signal.aborted)write("liveState",s);};
  const error=(e:unknown)=>show(e instanceof Error?e.message:String(e));
  const speed=byId<HTMLInputElement>("hammer");
  speed.oninput=()=>write("speedMS",Number(speed.value).toFixed(1)+" m/s");
  function up(id:string){
    const note=pressed.get(id);
    if(note===undefined)return;
    pressed.delete(id);
    if(![...pressed.values()].includes(note)){
      client?.noteOff(note);keys.get(note)!.classList.remove("down");
    }
  }
  function down(id:string,note:number,silent=false,v=Number(speed.value)){
    if(!client||!keys.has(note))return;
    up(id);
    if(ctx.state==="suspended")void ctx.resume().catch(error);
    const overlap=[...pressed.values()].includes(note);
    pressed.set(id,note);
    if(!overlap){
      if(silent)client.silentKeyDown(note);else client.noteOn(note,v);
      keys.get(note)!.classList.add("down");
    }
  }
  const ped=["sustain","middle","soft"] as const;
  function pedals(){
    for(const key of ped){
      const value=Math.max(0,...Array.from(pedalMap.values(),([k,v])=>k===key?v:0));
      byId(key).setAttribute("aria-pressed",String(value>.01));
      if(key==="sustain")client?.sustain(value);
      else if(key==="middle")client?.sostenuto(value>=.5);
      else client?.unaCorda(value>=.5);
    }
  }
  function off(prefix=""){
    for(const id of pressed.keys())if(id.startsWith(prefix))up(id);
    for(const key of pedalMap.keys())if(key.startsWith(prefix))pedalMap.delete(key);
    pedals();if(!prefix)client?.allNotesOff();
  }
  for(const key of ped)byId(key).onclick=()=>{
    if(!pedalMap.delete(key))pedalMap.set(key,[key,1]);pedals();
  };
  byId("allOff").onclick=()=>off();
  let white=0;
  for(let k=21;k<=108;k++){
    const b=document.createElement("button"),sharp=black(k);
    b.dataset.key=String(k);b.title=keyName(k);b.setAttribute("aria-label",b.title);
    b.style.left=(white-(sharp?.285:0))*100/52+"%";
    b.style.width=(sharp?.57:1)*100/52+"%";
    if(sharp)b.className="ebony";else white++;
    if(k%12===0)b.textContent=b.title;
    keyboard.append(b);keys.set(k,b);
  }
  scroll.scrollLeft=(keyboard.offsetWidth-scroll.offsetWidth)/2;
  function point(e:PointerEvent){
    const b=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLElement>("[data-key]");
    const id="p"+e.pointerId,key=Number(b?.dataset.key);
    if(pressed.get(id)===key)return;
    up(id);if(b&&keyboard.contains(b))down(id,key,e.shiftKey);
  }
  keyboard.onpointerdown=e=>{e.preventDefault();keyboard.setPointerCapture(e.pointerId);point(e);};
  keyboard.onpointermove=e=>{if(keyboard.hasPointerCapture(e.pointerId))point(e);};
  keyboard.onlostpointercapture=keyboard.onpointercancel=keyboard.onpointerup=e=>up("p"+e.pointerId);
  function input(e:KeyboardEvent){
    const id=e.code,hold=e.type==="keydown";
    if(!hold){
      up(id);if(pedalMap.delete(id))pedals();
      return;
    }
    if(e.altKey||e.metaKey||e.ctrlKey||byId<HTMLDialogElement>("method").open)return;
    const key=id.startsWith("Key")?codes.indexOf(id.slice(3).toLowerCase()):-1;
    if(key<0&&!["Space","KeyX","KeyZ"].includes(id)&&!((e.target as HTMLElement).dataset.key&&id==="Enter"))return;
    e.preventDefault();if(e.repeat)return;
    if(id==="Space"){pedalMap.set(id,["sustain",1]);pedals();}
    else if(key>=0)down(id,octave+key,e.shiftKey);
    else if(id==="Enter")down(id,Number((e.target as HTMLElement).dataset.key),e.shiftKey);
    else{off();octave=clamp(octave+(id==="KeyX"?12:-12),24,96);show("A plays "+keyName(octave));}
  }
  window.addEventListener("keydown",input,{signal});window.addEventListener("keyup",input,{signal});
  window.addEventListener("blur",()=>off(),{signal});
  document.addEventListener("visibilitychange",()=>{if(document.hidden)off();},{signal});
  const connected=new Set<MIDIInput>();
  function sync(){
    for(const port of connected)if(port.state==="disconnected"||!access?.inputs.has(port.id)){
      off("m:"+port.id+"/");port.onmidimessage=null;connected.delete(port);
    }
    access?.inputs.forEach(port=>{
      if(connected.has(port)||port.state==="disconnected")return;
      connected.add(port);
      port.onmidimessage=e=>{
        if(!e.data||e.data.length<3)return;
        const cmd=e.data[0]!&240,num=e.data[1]!,v=e.data[2]!;
        const prefix="m:"+port.id+"/"+(e.data[0]!&15)+"/",id=prefix+num;
        if(cmd===144&&v)down(id,num,false,midiVelocityToMS(v));
        else if(cmd===128||cmd===144)up(id);
        else if(cmd===176){
          if(num===120||num===123){off(prefix);return;}
          const k=num===64?"sustain":num===66?"middle":num===67?"soft":undefined;
          if(!k)return;
          if(v)pedalMap.set(prefix+k,[k,v/127]);else pedalMap.delete(prefix+k);
          pedals();
        }
      };
    });
    show(connected.size+" MIDI inputs");
  }
  byId("midi").onclick=async()=>{
    if(!navigator.requestMIDIAccess){show("Web MIDI unavailable in this browser");return;}
    try{
      const m=await navigator.requestMIDIAccess({sysex:false});
      if(signal.aborted)return;
      access=m;m.onstatechange=sync;sync();
    }catch(e){error(e);}
  };
  function receive(s:PianoSnapshot){
    info=s;
    frame.sample=s.renderedFrames;
    frame.ledger=s.raw.subarray(0,19);
    frame.energy.fill(0);frame.live!.clear();frame.wire.clear();
    for(const k of s.keys){
      frame.live!.set(k.midi,k);frame.energy[k.midi-21]=k.relativeEnergyJ;
      if(k.stringShapeM.length===stations)frame.wire.set(k.midi,{y:k.stringShapeM,bridge:k.bridgeDisplacementM});
    }
    update(frame);
  }
  function draw(){
    bars("Energy by key",frame.live!.size+" sounding",frame.energy);
    metrics(["Moving strings",String(info?.dynamicStrings??0)],["Modes",String(info?.dynamicModes??0)],
      ["Stored",((info?.ledger.storedJ??0)*1000).toFixed(2)+" mJ"],["Underruns",String(underruns)]);
  }
  update(frame);
  void ctx.resume().then(()=>LivePianoClient.create(ctx,{
    destination:gain,baseUrl:new URL("./live",location.href).href,fullScalePa:32,snapshotHz:20,targetMs:70
  })).then(c=>{
    if(signal.aborted){c.dispose();return;}
    client=c;c.onSnapshot(receive);c.onError(error);
    c.onStats(s=>{underruns=s.underruns;});
    pedals();show("Ready · "+c.info.boardCoordinates+" board coordinates");
  }).catch(error);
  function dispose(){
    events.abort();off();
    if(access)access.onstatechange=null;
    for(const port of connected)port.onmidimessage=null;
    client?.dispose();gain.disconnect();host.replaceChildren();
  }
  return {dispose,draw};
}
