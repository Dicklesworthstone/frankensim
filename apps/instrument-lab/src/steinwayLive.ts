// Each live attack drives one digit through let-off. Never borrow a
// recital gesture or project the small board onto the recital basis.
import {LivePianoClient,type PianoSnapshot,type PianoArticulation} from "./live/pianoClient";
import type {PianoInput} from "./steinwayMidi";
import {output} from "./steinwayAudio";
import {black} from "./steinwayAction";
import {bars,byId,metrics,write} from "./steinwayPlots";
import {clamp,keyName,type Frame} from "./steinwayTrace";

declare const __STEINWAY_LIVE__:string;
const liveBase=typeof __STEINWAY_LIVE__==="string"?__STEINWAY_LIVE__:"./live";

export function livePiano(base:Frame,stations:number,midi:PianoInput,update:(f:Frame)=>void){
  const host=byId("keyboard");
  const events=new AbortController(),{signal}=events;
  host.innerHTML=`<div class="choices">
    <label>Touch <input aria-label="Touch strength" id="hammer" type="range" min="0.1" max="4.5" step="0.1" value="2.6"><output id="speedMS">58%</output></label>
    <label hidden>Finger <select id="digit"><option value="1">Thumb</option><option value="2" selected>Index</option><option value="3">Middle</option><option value="4">Ring</option><option value="5">Little</option></select></label>
    <label hidden>Articulation <select id="articulation"><option value="natural">Natural</option><option value="legato">Legato</option><option value="detached">Detached</option></select></label>
    <button id="silent" aria-pressed="false">Silent key</button>
    <div class="damper"><button id="sustain">Sustain</button>
    <input type="range" id="travel" aria-label="Sustain pedal travel" min="0" max="127" value="0"></div>
    <button id="soft">Una corda</button><button id="middle">Sostenuto</button>
    <button id="midi">Connect MIDI</button><button id="allOff">Release all</button><span id="liveState" role="status">Starting engine…</span>
    </div><div class="keyTray"><div class="pianoScroll"><div class="keys"></div></div>
    <input id="keyRange" type="range" min="0" value="0" aria-label="Scroll the keyboard" hidden></div>
    <p class="controllers"><span id="midiState" role="status"></span> <span id="gesture"></span></p>
    <p id="touchReadout" hidden>Choose a finger and play to measure its stroke.</p>
    <p id="articulationHelp" hidden>Legato starts on the key and lifts gently. Detached lands from above and lifts quickly. You control the length of each note. MIDI CC 68 selects legato for new notes. Release velocity overrides the lift speed.</p>
    <p>Play A W S E D F T G Y H U J K from middle C. Z and X move an octave. Hold Space for sustain or Shift for a silent key. Drag the pedal slider for half-pedalling. Swipe across the keys to glide.</p>`;
  const keyboard=host.querySelector<HTMLElement>(".keys")!;
  const scroll=keyboard.parentElement!;
  const keys=new Map<number,HTMLButtonElement>();
  const pressed=new Map<string,number>();
  const waiting=new Map<number,{silent:boolean;speed:number;digit:number;style:PianoArticulation}>();
  // The last physical attack owns the key's return, even when multiple
  // devices hold it. A later controller change cannot alter that attack.
  const strokes=new Map<number,PianoArticulation>();
  const codes="awsedftgyhujk";
  const pedalMap=new Map<string,[string,number]>();
  let client:LivePianoClient|undefined;
  let octave=60,underruns=0,info:PianoSnapshot|undefined;
  const ctx=output();
  // The worker fills in 128-frame quanta. Count actual playout, so a
  // suspended tab cannot appear to have earned a shorter buffer.
  const quantum=128000/ctx.sampleRate;
  let ahead=Math.ceil(24/quantum),lost=0,played=0,clean=0;
  const minimum=Math.ceil(13/quantum),maximum=Math.floor(80/quantum);
  const gain=ctx.createGain();gain.gain.value=.7;gain.connect(ctx.destination);
  const frame:Frame={...base,live:new Map(),key:new Map(),hammer:new Map(),contacting:new Map(),edge:new Map(),
    wire:new Map(),energy:new Float32Array(88),ledger:new Float32Array(19),foot:new Float32Array(11),
    controls:{lastKey:60,soft:false,middle:false},blow:undefined,press:undefined,guides:undefined,sample:0};
  const show=(s:string)=>{if(!signal.aborted)write("liveState",s);};
  const error=(e:unknown)=>show(e instanceof Error?e.message:String(e));
  const speed=byId<HTMLInputElement>("hammer");
  const digit=byId<HTMLSelectElement>("digit");
  digit.onchange=()=>digit.blur();
  const articulation=byId<HTMLSelectElement>("articulation");
  articulation.onchange=()=>articulation.blur();
  speed.oninput=()=>write("speedMS",Math.round(Number(speed.value)*100/4.5)+"%");
  const quiet=byId("silent");
  const silent=()=>quiet.getAttribute("aria-pressed")==="true";
  quiet.onclick=()=>quiet.setAttribute("aria-pressed",String(!silent()));
  function up(id:string,release=0){
    const note=pressed.get(id);
    if(note===undefined)return;
    pressed.delete(id);
    if(![...pressed.values()].includes(note)){
      waiting.delete(note);
      const style=strokes.get(note);
      strokes.delete(note);
      const lift=style==="legato"?1:style==="detached"?127:0;
      client?.noteOff(note,release||lift);keys.get(note)!.classList.remove("down");
    }
  }
  function strike(note:number,silent:boolean,v:number,style:PianoArticulation,finger=Number(digit.value)){
    frame.controls!.lastKey=note;
    // A key still held when the worklet starts belongs to this chord.
    // Never replay taps released while the engine was loading.
    if(!client){waiting.set(note,{silent,speed:v,digit:finger,style});return;}
    const attack=client.info.articulation&&!silent?style:"natural";
    strokes.set(note,attack);
    if(silent)client.silentKeyDown(note);
    else if(client.info.fingerAction)client.pressKey(note,finger,v,attack);
    else client.noteOn(note,v);
  }
  function down(id:string,note:number,silent=false,v=Number(speed.value),repeat=false,legato=false){
    if(!keys.has(note))return;
    if(pressed.get(id)!==note)up(id);
    if(ctx.state==="suspended")void ctx.resume().catch(error);
    const overlap=[...pressed.values()].includes(note);
    pressed.set(id,note);
    if(!overlap||repeat&&!silent){
      const style=legato||articulation.value==="legato"?"legato":articulation.value==="detached"?"detached":"natural";
      strike(note,silent,v,style);
      keys.get(note)!.classList.add("down");
    }
  }
  const ped=["sustain","middle","soft"] as const;
  const travel=byId<HTMLInputElement>("travel");
  const sent=new Map<string,number>();
  function pedals(){
    for(const key of ped){
      const value=Math.max(0,...Array.from(pedalMap.values(),([k,v])=>k===key?v:0));
      byId(key).setAttribute("aria-pressed",String(key==="sustain"?value>0:value>=.5));
      if(key==="sustain"){
        travel.value=String(Math.round(value*127));
        travel.setAttribute("aria-valuetext",Math.round(value*100)+"%");
      }
      // Only the rising edge of sostenuto catches held keys. A change
      // to a different pedal must never capture another set of dampers.
      const position=key==="sustain"?value:Number(value>=.5);
      if(key==="sustain")frame.foot[2]=.018*position;
      else frame.controls![key]=!!position;
      if(!client||sent.get(key)===position)continue;
      sent.set(key,position);
      if(key==="sustain")client.sustain(value);
      else if(key==="middle")client.sostenuto(value>=.5);
      else client.unaCorda(value>=.5);
    }
  }
  travel.oninput=()=>{
    if(Number(travel.value))pedalMap.set("sustain",["sustain",Number(travel.value)/127]);
    else pedalMap.delete("sustain");
    pedals();
  };
  function off(prefix=""){
    if(!prefix)midi.reset();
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
  // A drag on the keys is a glissando. Keep the whole compass reachable
  // on touchscreens even if the browser hides its horizontal scrollbar.
  const range=byId<HTMLInputElement>("keyRange");
  function extent(){
    const max=scroll.scrollWidth-scroll.clientWidth;
    range.hidden=max<=0;range.max=String(max);
    range.value=String(scroll.scrollLeft);
  }
  scroll.scrollLeft=(keyboard.offsetWidth-scroll.clientWidth)/2;
  range.oninput=()=>{scroll.scrollLeft=Number(range.value);};
  scroll.onscroll=()=>{range.value=String(scroll.scrollLeft);};
  const bounds=new ResizeObserver(extent);
  bounds.observe(scroll);extent();
  function point(e:PointerEvent){
    const b=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLElement>("[data-key]");
    const id="p"+e.pointerId,key=Number(b?.dataset.key);
    if(pressed.get(id)===key)return;
    up(id);if(b&&keyboard.contains(b))down(id,key,e.shiftKey||silent());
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
    if(e.target===digit||e.target===articulation)return;
    const key=id.startsWith("Key")?codes.indexOf(id.slice(3).toLowerCase()):-1;
    const focused=e.target instanceof HTMLElement?e.target.dataset.key:undefined;
    if(key<0&&!["Space","KeyX","KeyZ"].includes(id)&&!(focused&&(id==="Enter"||id==="NumpadEnter")))return;
    e.preventDefault();if(e.repeat)return;
    if(id==="Space"){pedalMap.set(id,["sustain",1]);pedals();}
    else if(key>=0)down(id,octave+key,e.shiftKey||silent());
    else if(id==="Enter"||id==="NumpadEnter")down(id,Number(focused),e.shiftKey||silent());
    else{
      off("Key");
      octave=clamp(octave+(id==="KeyX"?12:-12),12,96);
      show(octave===12?"H U J K play A0 A♯0 B0 C1":"A plays "+keyName(octave));
    }
  }
  window.addEventListener("keydown",input,{signal});window.addEventListener("keyup",input,{signal});
  window.addEventListener("blur",()=>off(),{signal});
  document.addEventListener("visibilitychange",()=>{if(document.hidden)off();},{signal});
  const connect=byId<HTMLButtonElement>("midi");
  connect.hidden=!midi.available;
  connect.onclick=midi.toggle;
  midi.bind({
    press:(id,note,silent,v,legato)=>down(id,note,silent,v,true,legato),
    release:up,off,
    pedal(id,key,value){
      if(value)pedalMap.set(id,[key,value]);else pedalMap.delete(id);
      pedals();
    },
    state(message,active){
      connect.textContent=active?"Disconnect MIDI":"Connect MIDI";
      write("midiState",message);write("gesture","");
    },
    monitor:message=>write("gesture",message)
  });
  function receive(s:PianoSnapshot){
    info=s;
    frame.sample=s.renderedFrames;
    frame.guides=s.guides;
    frame.dips=s.dips;
    const t=s.touch;
    write("touchReadout",t?
      keyName(t.midi)+" · "+digit.options[t.digit-1]!.text+" · "+
      (t.approachMS===undefined?"":t.articulation+" · "+t.approachMS.toFixed(2)+" m/s at contact · ")+
      (t.elapsedS*1000).toFixed(1)+" ms to let-off · "+
      t.hammerMS.toFixed(2)+" m/s hammer · "+(t.compressionM*1000).toFixed(2)+" mm pad compression · "+
      t.normalN.toFixed(1)+" N on key · "+t.flexorN.toFixed(1)+" N flexor · "+t.extensorN.toFixed(1)+" N extensor":
      "Choose a finger and play to measure its stroke.");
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
  const resonance=byId<HTMLSelectElement>("resonance").value;
  void ctx.resume().then(()=>LivePianoClient.create(ctx,{
    destination:gain,baseUrl:new URL(liveBase,location.href).href,fullScalePa:32,snapshotHz:20,
    targetMs:ahead*quantum,...(resonance==="bass"?{boardCoordinates:0,silentBankHz:80}:
      {boardCoordinates:"auto" as const,adaptiveResonance:resonance==="auto"})
  })).then(c=>{
    if(signal.aborted){c.dispose();return;}
    client=c;c.onSnapshot(receive);c.onError(error);
    // Keep older tabs with cached worker code playable.
    // Direct strikes have no finger or tendon measurements.
    for(const el of [digit.parentElement!,byId("touchReadout"),byId("fingerMethod")])
      el.hidden=!c.info.fingerAction;
    for(const el of [articulation.parentElement!,byId("articulationHelp")])
      el.hidden=!c.info.articulation;
    c.onStats(s=>{
      underruns=s.underruns;
      const missing=s.underrunFrames-lost,elapsed=s.playedFrames-played;
      lost=s.underrunFrames;played=s.playedFrames;
      let target=ahead;
      if(missing>0){
        // Catch the next burst without accumulating seconds of lag on
        // a slow device. The shared governor handles persistent load.
        target=Math.min(maximum,ahead+clamp(1+Math.ceil(missing/128),2,5));
        clean=0;
      }else if(elapsed<0||missing<0||s.load>=.75)clean=0;
      else if((clean+=elapsed)>=4*ctx.sampleRate){
        target=Math.max(minimum,ahead-1);
        clean=3*ctx.sampleRate;
      }
      if(ahead!==target){
        ahead=target;
        c.setTargetMs(ahead*quantum);
      }
    });
    pedals();
    for(const [note,held] of waiting)strike(note,held.silent,held.speed,held.style,held.digit);
    const response=c.info.silentBankHz;
    waiting.clear();show("Ready · "+c.info.boardCoordinates+" board coordinates"+
      (response===undefined?"":" · Resonance to "+response+" Hz"));
  }).catch(error);
  function dispose(){
    events.abort();bounds.disconnect();off();midi.bind();
    client?.dispose();gain.disconnect();host.replaceChildren();
  }
  return {dispose,draw};
}
