// Each live attack drives one digit through let-off. Never borrow a
// recital gesture or project the small board onto the recital basis.
import {LivePianoClient,midiVelocityToMS,type PianoSnapshot,type PianoArticulation,type PianoTouch} from "./live/pianoClient";
import type {PianoInput} from "./steinwayMidi";
import {output} from "./steinwayAudio";
import concertScale from "../engine-piano/data/model-d-concert.csv?raw";
import concertPads from "../../../data/instruments/descriptions/piano/concert-dampers.txt?raw";
import {bars,byId,metrics,strokePlot,write} from "./steinwayPlots";
import {chooseDigit,touchPosture} from "./steinwayContacts";
import {black,clamp,course,keyName,RATE,type Frame,type Model} from "./steinwayTrace";

declare const __STEINWAY_LIVE__:string;
declare const __STEINWAY_BOARD__:boolean;
declare const __STEINWAY_FIELD__:boolean;
const liveBase=typeof __STEINWAY_LIVE__==="string"?__STEINWAY_LIVE__:"./live";

// Steps are accepted on an adaptive clock. Never use array index as time.
function attackAt(a:Float32Array,time:number){
  let lo=0,hi=a.length/12-1;
  while(hi-lo>1){
    const m=(hi+lo)>>>1;
    if(a[12*m]!>time)hi=m;else lo=m;
  }
  lo*=12;hi*=12;
  const t=clamp((time-a[lo]!)/Math.max(1e-12,a[hi]!-a[lo]!),0,1);
  return a.slice(lo+1,lo+12).map((x,i)=>x+t*(a[hi+1+i]!-x));
}

export function livePiano(base:Frame,model:Model,midi:PianoInput,update:(f:Frame)=>void){
  const stations=model.meta.stations;
  const host=byId("keyboard");
  const events=new AbortController(),{signal}=events;
  host.innerHTML=`<div class="choices">
    <label>Touch <input aria-label="Touch strength" id="hammer" type="range" min="20" max="112" step="1" value="65"><output id="speedMS" aria-live="off">1.36 m/s</output></label>
    <label hidden>Finger <select id="digit"><option value="0" selected>Auto</option><option value="1">Thumb</option><option value="2">Index</option><option value="3">Middle</option><option value="4">Ring</option><option value="5">Little</option></select></label>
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
    <p>Play <span id="playLetters">A W S E D F T G Y H U J K</span> from middle C. <span id="octaveLetters">Z and X</span> move an octave. Hold Space for sustain or Shift for a silent key. Drag the pedal slider for half-pedalling. Swipe across the keys to glide.</p>`;
  const keyboard=host.querySelector<HTMLElement>(".keys")!;
  const scroll=keyboard.parentElement!;
  const keys=new Map<number,HTMLButtonElement>();
  const pressed=new Map<string,number>();
  const waiting=new Map<number,{silent:boolean;speed:number;digit:number;style:PianoArticulation}>();
  // The last physical attack owns the key's return, even when multiple
  // devices hold it. A later controller change cannot alter that attack.
  const strokes=new Map<number,PianoArticulation>();
  const assigned=new Map<number,number>();
  const codes="awsedftgyhujk";
  const pedalMap=new Map<string,[string,number]>();
  let client:LivePianoClient|undefined;
  let octave=60,underruns=0,info:PianoSnapshot|undefined;
  const ctx=output();
  // The worker fills in 128-frame quanta. Count actual playout, so a
  // suspended tab cannot appear to have earned a shorter buffer.
  const quantum=128000/ctx.sampleRate;
  let ahead=Math.ceil(24/quantum),lost=0,played=0,clean=0;
  const minimum=Math.ceil(16/quantum),maximum=Math.floor(80/quantum);
  const gain=ctx.createGain();gain.gain.value=.7;gain.connect(ctx.destination);
  const frame:Frame={...base,live:new Map(),key:new Map(),hammer:new Map(),contacting:new Map(),edge:new Map(),
    palm:new Float32Array(8),angles:new Float32Array(30),
    wire:new Map(),energy:new Float32Array(88),ledger:new Float32Array(19),foot:new Float32Array(11),
    controls:{lastKey:60,soft:false,middle:false},blow:undefined,press:undefined,guides:undefined,sample:0};
  const show=(s:string)=>{if(!signal.aborted)write("liveState",s);};
  const error=(e:unknown)=>show(e instanceof Error?e.message:String(e));
  // The computer's keys play by their place, so a French or German keyboard has other letters there. Some browsers tell which.
  let printed=(code:string)=>code.slice(3);
  const letters=(from=0)=>[...codes].slice(from).map(c=>printed("Key"+c.toUpperCase())).join(" ");
  void (navigator as Navigator&{keyboard?:{getLayoutMap?():Promise<{get(code:string):string|undefined}>}}).keyboard?.getLayoutMap?.().then(map=>{
    if(signal.aborted)return;
    printed=code=>{const s=map.get(code)?.trim().toUpperCase()??"";return s.length===1?s:code.slice(3);};
    write("playLetters",letters());write("octaveLetters",printed("KeyZ")+" and "+printed("KeyX"));
  },()=>{});
  const speed=byId<HTMLInputElement>("hammer");
  const digit=byId<HTMLSelectElement>("digit");
  digit.onchange=()=>digit.blur();
  const articulation=byId<HTMLSelectElement>("articulation");
  articulation.onchange=()=>articulation.blur();
  let instrument:PianoTouch|undefined;
  let inspecting=false,scan:number|undefined;
  const follow=document.createElement("button"),time=document.createElement("input");
  follow.textContent="Follow key";
  time.type="range";time.min="0";time.max="1000";time.value="1000";
  time.id="attackTime";time.setAttribute("aria-label","From finger contact to let-off");
  const scrub=document.createElement("label");
  scrub.append("Attack",time);
  function observe(){
    const t=instrument;
    frame.key.clear();frame.contacting.clear();frame.touchTime=undefined;
    const history=t?.attack;
    const available=!!history&&history.length>=24;
    time.disabled=!available;follow.disabled=scan===undefined;
    if(!inspecting)return;
    const elapsed=scan===undefined||!available||!t?undefined:t.elapsedS*scan;
    // Scrubbing a past attack isolates that key. In real time keep
    // every held contact at the worker's common sample, latest first.
    const all=elapsed===undefined&&info?.contacts?info.contacts:t?[t]:[];
    frame.touchTime=elapsed;
    for(let j=all.length-1;j>=0;j--){
      const p=all[j]!,key=p.midi;
      const u=elapsed===undefined?p.contact:attackAt(history!,elapsed);
      if(u?.length!==11)continue;
      const note={id:-1,key,digit:(key<60?-1:1)*p.digit,bar:0,
        x:model.course[(key-21)*course]!,z:p.depthM*1000,speed:p.hammerMS,
        peak:p.normalN,kinetic:0,work:0,jacobian:0,start:0,launch:p.elapsedS*RATE,
        leave:Infinity,off:Infinity,end:Infinity};
      frame.key.set(key,{note,u});
      if(!frame.contacting.size)frame.note=note;
      if(!frame.contacting.has(note.digit))frame.contacting.set(note.digit,{note,u});
    }
    if(frame.contacting.size)touchPosture(model.meta,frame);
  }
  function examine(ratio?:number){
    if(!inspecting)return;
    scan=ratio===undefined?undefined:clamp(ratio,0,1);
    time.value=String((scan??1)*1000);
    observe();update(frame);
  }
  time.oninput=()=>examine(time.valueAsNumber/1000);
  follow.onclick=()=>examine();
  function inspect(enabled:boolean){
    if(inspecting!==enabled){
      inspecting=enabled;scan=undefined;time.value="1000";
      observe();
    }
    if(enabled)byId("switches").append(scrub,follow);
  }
  // The slider runs over MIDI velocities, so a step sounds alike anywhere
  // on it. It starts at the median blow of the recital, 1.3 m/s.
  const touch=()=>midiVelocityToMS(Number(speed.value));
  speed.oninput=()=>write("speedMS",touch().toFixed(2)+" m/s");
  const quiet=byId("silent");
  const silent=()=>quiet.getAttribute("aria-pressed")==="true";
  quiet.onclick=()=>quiet.setAttribute("aria-pressed",String(!silent()));
  function up(id:string,release=0){
    const note=pressed.get(id);
    if(note===undefined)return;
    pressed.delete(id);
    if(![...pressed.values()].includes(note)){
      waiting.delete(note);
      assigned.delete(note);
      if(note===frame.controls!.lastKey&&pressed.size)
        frame.controls!.lastKey=Array.from(pressed.values()).at(-1)!;
      const style=strokes.get(note);
      strokes.delete(note);
      const lift=style==="legato"?1:style==="detached"?127:0;
      client?.noteOff(note,release||lift);keys.get(note)!.classList.remove("down");
    }
  }
  function strike(note:number,silent:boolean,v:number,style:PianoArticulation,finger=Number(digit.value)){
    frame.controls!.lastKey=note;
    const which=finger?(note<60?-1:1)*finger:chooseDigit(model,note,assigned,client?.info.touchStationsMm);
    if(silent)assigned.delete(note);
    else assigned.set(note,which);
    finger=Math.abs(which);
    // A key still held when the worklet starts belongs to this chord.
    // Never replay taps released while the engine was loading.
    if(!client){waiting.set(note,{silent,speed:v,digit:finger,style});return;}
    const attack=client.info.articulation&&!silent?style:"natural";
    strokes.set(note,attack);
    if(silent)client.silentKeyDown(note);
    else if(client.info.fingerAction)client.strikeKey(note,finger,v,attack);
    else client.noteOn(note,v);
  }
  function down(id:string,note:number,silent=false,v=touch(),repeat=false,legato=false){
    if(!keys.has(note))return;
    if(pressed.get(id)!==note)up(id);
    // Safari calls the state after a phone call "interrupted".
    if(ctx.state!=="running")void ctx.resume().catch(error);
    const overlap=[...pressed.values()].includes(note);
    pressed.set(id,note);
    if(!overlap||repeat&&!silent){
      const style=legato||articulation.value==="legato"?"legato":articulation.value==="detached"?"detached":"natural";
      strike(note,silent,v,style);
      keys.get(note)!.classList.add("down");
      if(!id.startsWith("p")&&!hasPointer())reveal(note);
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
  // Never slide the keys under a held finger. Use the scroll element
  // directly so that a remote MIDI key cannot scroll the whole page.
  function hasPointer(){
    return Array.from(pressed.keys()).some(id=>/^p\d+$/.test(id));
  }
  let manualScroll=false;
  function reveal(note:number){
    manualScroll=false;
    const key=keys.get(note);
    if(!key||scroll.scrollWidth<=scroll.clientWidth)return;
    const x=key.offsetLeft,w=key.offsetWidth;
    if(x<scroll.scrollLeft-1||x+w>scroll.scrollLeft+scroll.clientWidth+1)
      scroll.scrollLeft=x+(w-scroll.clientWidth)/2;
  }
  function extent(){
    const max=scroll.scrollWidth-scroll.clientWidth;
    range.hidden=max<=0;range.max=String(max);
    range.value=String(scroll.scrollLeft);
  }
  scroll.scrollLeft=(keyboard.offsetWidth-scroll.clientWidth)/2;
  range.oninput=()=>{
    // Layout can change between pressing the enlarge button and the
    // next ResizeObserver call. Interpret the slider in the new span.
    const fraction=Number(range.value)/Math.max(1,Number(range.max));
    manualScroll=true;
    scroll.scrollLeft=fraction*(scroll.scrollWidth-scroll.clientWidth);
    extent();
  };
  scroll.onscroll=()=>{range.value=String(scroll.scrollLeft);};
  const bounds=new ResizeObserver(()=>{
    if(!manualScroll&&!hasPointer())reveal(frame.controls!.lastKey);
    extent();
  });
  bounds.observe(scroll);extent();
  function point(e:PointerEvent){
    const b=document.elementFromPoint(e.clientX,e.clientY)?.closest<HTMLElement>("[data-key]");
    const id="p"+e.pointerId,key=Number(b?.dataset.key);
    if(pressed.get(id)===key)return;
    up(id);if(b&&keyboard.contains(b))down(id,key,e.shiftKey||silent());
  }
  keyboard.oncontextmenu=e=>e.preventDefault();
  // A screen reader presses a key without any pointer.
  let lift=0;
  keyboard.onclick=e=>{
    const key=Number((e.target as HTMLElement).dataset.key);
    if(e.detail||!key)return;
    clearTimeout(lift);up("reader");down("reader",key,silent());
    lift=window.setTimeout(()=>up("reader"),600);
  };
  keyboard.onpointerdown=e=>{e.preventDefault();if(e.button||e.ctrlKey)return;keyboard.setPointerCapture(e.pointerId);point(e);};
  keyboard.onpointermove=e=>{if(keyboard.hasPointerCapture(e.pointerId))point(e);};
  keyboard.onlostpointercapture=keyboard.onpointercancel=keyboard.onpointerup=e=>up("p"+e.pointerId);
  function input(e:KeyboardEvent){
    const id=e.code,hold=e.type==="keydown";
    if(!hold){
      // A Mac never reports a letter released while Command is down.
      if(e.key==="Meta")off("Key");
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
      if(!hasPointer())reveal(octave+6);
      show(octave===12?letters(9)+" play A0 A♯0 B0 C1":printed("KeyA")+" plays "+keyName(octave));
    }
  }
  window.addEventListener("keydown",input,{signal});window.addEventListener("keyup",input,{signal});
  // Another window takes the computer's keyboard and mouse. MIDI keys and
  // pedals still arrive, and a held one must not count as released.
  window.addEventListener("blur",()=>{for(const id of ["Key","Space","Enter","NumpadEnter","p"])off(id);},{signal});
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
    // The worker transfers a history only on a new attack. Subsequent
    // snapshots carry just the current pad. Retire it on release-all.
    if(!t||t.attack||t.midi!==instrument?.midi||t.digit!==instrument?.digit){
      scan=undefined;time.value="1000";
    }else t.attack=instrument?.attack;
    instrument=t;
    observe();
    write("touchReadout",t?
      keyName(t.midi)+" · "+digit.options[t.digit]!.text+" · "+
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
    if(inspecting){
      const u=frame.contacting.get(frame.note.digit)?.u;
      strokePlot(instrument?.attack,scan);
      const mm=(i:number)=>u?(Math.round(100000*u[i]!)/100).toFixed(2)+" mm":"—";
      metrics(["Key travel",mm(2)],["Contact",u?u[4]!.toFixed(2)+" N":"—"],
        ["Skin",mm(5)],["Pulp",mm(6)]);
      return;
    }
    bars("Energy by key",frame.live!.size+" sounding",frame.energy);
    metrics(["Moving strings",String(info?.dynamicStrings??0)],["Modes",String(info?.dynamicModes??0)],
      ["Stored",((info?.ledger.storedJ??0)*1000).toFixed(2)+" mJ"],["Underruns",String(underruns)]);
  }
  update(frame);
  const resonance=byId<HTMLSelectElement>("resonance").value;
  const concert=byId<HTMLSelectElement>("voicing").value==="concert";
  const extended=concert&&typeof __STEINWAY_BOARD__==="boolean"&&__STEINWAY_BOARD__;
  // The concert voice has two sets of files: a board of 76 coordinates, struck
  // with the recital's own felt, and one of 48, struck with RT-0425's.
  async function board(light=resonance==="full"){
    if(extended){
      const load=async(file:string)=>{
        const data=await fetch(liveBase+"/piano/boards/"+file+".bin",{signal});
        if(!data.ok)throw Error("Unable to load "+file+" ("+data.status+")");
        return data.arrayBuffer();
      };
      const field=typeof __STEINWAY_FIELD__==="boolean"&&__STEINWAY_FIELD__;
      const end=light?"-light":"";
      const [boardBytes,fieldBytes]=await Promise.all([load("concert"+end),field?load("hall"+end):undefined]);
      // The seat in the hall is 4.3 m away. Ten notes at the fastest blow the
      // engine takes, repeated with the pedal down, reach 13.8 Pa there: 16 Pa
      // is full scale. The other voices are heard from nearer by.
      if(fieldBytes)gain.gain.value=2;
      // The engine accepts a hall only at the two points it was solved for.
      return {boardBytes,...(fieldBytes?{fieldBytes,receiversM:Array.from(new Float64Array(fieldBytes,72,6)) as
        unknown as readonly [number,number,number,number,number,number]}:{}),
        voicedFelt:!light,publishedFelt:light,silentBankHz:resonance==="full"?600:80};
    }
    return resonance==="full"?{boardCoordinates:"auto" as const}:{boardCoordinates:0,silentBankHz:80};
  }
  void Promise.all([ctx.resume(),board()]).then(async([,options])=>{
    if(signal.aborted)return;
    const start=(changed:Partial<typeof options>={})=>LivePianoClient.create(ctx,{
    destination:gain,baseUrl:new URL(liveBase,location.href).href,fullScalePa:32,snapshotHz:20,
    // On a busy computer a Worker is left waiting longer than the sound in hand.
    audioThread:true,
    // Two points at the rim, without a room. A hall field brings its own
    // two points and includes the direct path once.
    ...(concert?{receiversM:[1.82,.17,.53,1.82,.75,.53] as const,
      publishedFelt:true,scaleCsv:concertScale,allowEmbeddedFallback:!extended,
      // The recital's own damper pads. With the pedal up every resting
      // string lies under its pad and takes energy from the bridge.
      damperSpecification:concertPads,
      // Allow a pedalled four-note chord to ring under both hands.
      courseModeBudget:96,reserveVoices:extended?14:10}:{}),
    targetMs:ahead*quantum,...options,...changed
    });
    const c=await start();
    // Keep the board of 76 where the engine's own speed test holds the floor
    // asked for above, 14 keys of 96 modes. In blind tests on nine held chords
    // it sounded like a real piano with room for 14 keys (72 of 100), the board
    // of 48 with room for 21 did not (36). A Worker waits for its turn on a busy
    // computer and needs more in hand: there Automatic asks for 24 keys. Eight
    // held-chord passages of Op. 58 rang 2278 modes at most.
    const worker=resonance==="auto"&&!c.limit?.thread;
    const holds=worker?(c.limit?.modes??0)>=24*96:!c.limit?.short;
    if(resonance==="full"||!extended||signal.aborted||holds)return c;
    c.dispose();
    return start(await board(true));
  }).then(c=>{
    if(!c)return;
    if(signal.aborted){c.dispose();return;}
    client=c;c.onSnapshot(receive);c.onError(error);
    byId("view-touch").hidden=!c.info.touchProbe;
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
        // a slow device. Nothing else answers a load that stays too high.
        target=Math.min(maximum,ahead+clamp(1+Math.ceil(missing/128),2,5));
        clean=0;
      }else if(s.voices>=6&&s.load>.60){
        // The accumulated strings take the damper load together on
        // pedal release. Keep four more quanta in hand for that step.
        target=Math.min(maximum,Math.max(target,Math.ceil(24/quantum)+4));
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
    waiting.clear();show("Ready · "+(c.info.outputChannels===2?"Concert stereo":"Classic mono")+
      (c.info.fieldFrames?" · Audience row in the recital hall":"")+
      " · "+c.info.boardCoordinates+" board coordinates"+
      (response===undefined?"":" · Resonance to "+response+" Hz")+
      (c.limit?" · "+c.info.courseModeBudget+" modes per key":""));
  }).catch(error);
  function dispose(){
    events.abort();bounds.disconnect();off();midi.bind();
    client?.dispose();gain.disconnect();host.replaceChildren();
  }
  return {dispose,draw,inspect,examine,hasTouch:()=>!!client?.info.touchProbe};
}
