import "./cello.css";
import "./recitalRenderer.css"; // Keep the lazy stage free of stylesheet round trips.
import { openPerformance, saveTransfer } from "./openPerformance";
import { decodeStroke, listeningPositions, peak, scope, visibleRange } from "./celloTrace";
import { readPlayer, type Gesture } from "./celloPlayer";
import type { Layer } from "./celloHands";
import { hairScope } from "./celloHair";
import { assets } from "./celloAssets";
import { decodePrelude, readContacts, scoreStrip, verifyRecording, type Recording } from "./celloPrelude";
import { readAir, readModes, readPower, secondMoment, type Air, type PlateModes } from "./celloAcoustics";
import { frequencyAt, spectralView } from "./celloSpectrum";

const el = <E extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as E;
const status = el("status"), play = el<HTMLButtonElement>("play"), loop = el("loop");
const seek = el<HTMLInputElement>("seek"), rate = el<HTMLSelectElement>("rate");
const guide=el<HTMLSelectElement>("guide"), replay=el<HTMLButtonElement>("replay-passage");
const pressed = (button: HTMLElement, state: boolean) => button.setAttribute("aria-pressed", String(state));
// Replacing the text node between pointerdown and pointerup can cancel
// a click in WebKit. Keep the hit target stable through animation frames.
function buttonLabel(button: HTMLElement, label: string) {
  const text = button.firstChild;
  if (text instanceof Text) {
    if (text.data !== label) text.data = label;
  } else button.textContent = label;
}
function signed(x: number, places: number) {
  const magnitude = Math.abs(x).toFixed(places);
  return Number(magnitude) === 0 ? magnitude : (x < 0 ? "−" : "+") + magnitude;
}
const frame = window.frameElement as HTMLIFrameElement | null;
if (frame && new URLSearchParams(location.search).has("embed")) {
  document.documentElement.classList.add("embedded");
  const main = document.querySelector("main")!;
  new ResizeObserver(() => {
    frame.style.height = Math.ceil(main.getBoundingClientRect().height) + "px";
  }).observe(main);
}
const params = new URLSearchParams(location.search);
if (location.pathname.startsWith("/cello/")) {
  const back=document.querySelector<HTMLAnchorElement>("header a")!;
  back.href="/";
  back.textContent="← FrankenSim";
  back.setAttribute("aria-label","FrankenSim home");
}
if (location.pathname.startsWith("/instrument-tests/cello/")) {
  const back=document.querySelector<HTMLAnchorElement>("header a")!;
  back.href="../#/f/cello";
  back.textContent="← Instruments";
  back.setAttribute("aria-label","Back to Instrument Explorer");
}
const music = !params.has("stroke");
const materialButton=el<HTMLButtonElement>("material");
const bowButton=el<HTMLButtonElement>("shared-bow");
type Edition = "wood" | "gold" | "shared";
let edition:Edition=music && params.has("gold") ? "gold" :
  music && params.get("bow")==="shared" ? "shared" : "wood";
const otherMaterial=()=>edition==="gold" ? "wood" : "gold";
const takePath=(key:Edition)=>"./cello-performance/"+(key==="wood" ? "" : key+"/");
// A build without a gold take opens the gold studio beside this page.
const goldAvailable=!!assets[takePath("gold")+"cello-bridge.bin"];
const visitGold=()=>location.assign("./gold/?gold=1");
if(edition==="gold" && !goldAvailable){
  edition="wood";
  visitGold();
}
const bridgePath=(metal:boolean)=>metal ? takePath("gold")+"cello-bridge.bin" : "./cello-bridge.bin";
// The standalone Explorer build publishes time-local sections. Development
// and older Lab builds can still open the original single-file exports.
declare const __CELLO_PAGES__: Record<Edition,{step:number;urls:string[];compressed:string;byteLength:number;edges?:string;box:string;
  player?:{compressed:string;byteLength:number}}>;
const pages=typeof __CELLO_PAGES__==="undefined" ? undefined : __CELLO_PAGES__;
const hint = music
  ? "Jump to a bar or drag through the Prelude. Auto follows the bow. Pick a string to keep watching it ring."
  : "Loop the note and switch to Centre to hear the bridge motion cancel. Select a string to follow its reaction.";
el("switch").onclick = () => {
  if (music) params.set("stroke","1"); else params.delete("stroke");
  location.replace(location.pathname+"?"+params);
};
el("stroke-notes").hidden = music;
el("music-notes").hidden = !music;
if (music) {
  el("sample-unit").textContent = "Probe";
  el("back").setAttribute("aria-label","Previous probe");
  el("next").setAttribute("aria-label","Next probe");
  document.title = "Bach · Cello Suite No. 4, Prelude · FrankenSim";
  status.textContent = "Loading the Prelude and force traces…";
  play.textContent = "Loading";
  el("time").textContent = "0:00";
} else {
  el("composer").textContent = "Single stroke  ·  48 kHz";
  el("piece").textContent = "Open D₃";
  el("switch").textContent = "Bach · Prelude";
}
function clock(seconds:number) {
  return Math.floor(seconds/60)+":"+String(Math.floor(seconds%60)).padStart(2,"0");
}

async function start() {
  if (music) await openPerformance("Cello · Prelude in E-flat",
    "Listen to Bach’s Fourth Suite and follow the bow as it crosses from string to string.", "38");
  const sharedAvailable=!!assets[takePath("shared")+"cello-contacts.bin"];
  if(!sharedAvailable && edition==="shared")edition="wood";
  async function load(path: string, signal?:AbortSignal) {
    const url = path.startsWith("./assets/pressure-") ? path : assets[path];
    if (!url) throw new Error("Missing studio asset "+path);
    const response = await fetch(url,{signal});
    if (!response.ok) throw new Error("Missing cello trace");
    return response.arrayBuffer();
  }
  async function performanceBytes(key:Edition) {
    const entry=pages?.[key];
    if(!entry || typeof DecompressionStream==="undefined")
      return load(takePath(key)+"cello-prelude.bin");
    return inflate(entry.compressed,entry.byteLength,key);
  }
  async function inflate(url:string,length:number,key:Edition) {
    const response=await fetch(url,{priority:key===edition ? "high" : "low"});
    if(!response.ok || !response.body)throw new Error("Missing performance");
    // Inflate straight into the immutable probe store. Avoid retaining both
    // a complete compressed response and the expanded 23 MB take on mobile.
    const reader=response.body.pipeThrough(new DecompressionStream("gzip")).getReader();
    const out=new Uint8Array(length);
    let offset=0;
    for(;;){
      const {done,value}=await reader.read();
      if(done)break;
      if(offset+value.length>out.length){
        await reader.cancel();
        throw new Error("Oversize performance");
      }
      out.set(value,offset);
      offset+=value.length;
    }
    if(offset!==out.length)throw new Error("Incomplete performance");
    return out.buffer;
  }
  async function prepare(key:Edition) {
    const [bytes,loads]=await Promise.all([performanceBytes(key),
      key==="shared" ? load(takePath(key)+"cello-contacts.bin") : undefined]);
    const next=decodePrelude(bytes,true);
    if (next.material || key!=="wood") {
      if (next.material!==(key==="gold" ? "gold-14k-px0314" : "wood") || !next.modes ||
          Boolean(next.sharedBowOffsetsM)!==(key==="shared"))
        throw new Error("Mismatched material");
    }
    const packet=pages?.[key].player;
    const [contacts,player]=await Promise.all([
      loads && readContacts(loads,bytes,next),
      next.player && (packet && typeof DecompressionStream!=="undefined" ?
        inflate(packet.compressed,packet.byteLength,key) : load(takePath(key)+"cello-player.bin"))
        .then(data=>readPlayer(data,next)) || undefined
    ]);
    return [bytes,next,contacts,player] as const;
  }
  // Share one in-flight request per instrument. Retain compressed media
  // and compact probes only. Failed or interrupted fetches remain retryable.
  const takes=new Map<Edition,ReturnType<typeof prepare>>();
  function loadPerformance(key:Edition){
    let task=takes.get(key);
    if(!task){
      task=prepare(key);
      takes.set(key,task);
      task.catch(()=>takes.delete(key));
    }
    return task;
  }
  // Microphones 0, 1 and 2 are single capsules, heard with both ears. The
  // pair feeds one capsule to each ear and stands either side of number 1.
  const pairOfMics=3;
  let listener=2, wanted=2;
  const recordingOf=(mic:number):Recording=>mic===pairOfMics ? "cello-pair.mp3" :
    mic===1 ? "cello-centre.flac" : "cello-prelude.mp3";
  // A paused comparison needs the mechanics immediately, but no recording.
  // Fetch each one when it is first wanted and hold the verified bytes once.
  const recordings=new Map<string,Blob>();
  const loading=new Map<string,Promise<void>>();
  const recorded=(key:Edition,mic=listener)=>recordings.get(key+"/"+recordingOf(mic));
  function loadRecording(key:Edition,mic=listener) {
    const file=recordingOf(mic), id=key+"/"+file;
    if(recordings.has(id))return Promise.resolve();
    const running=loading.get(id);
    if(running)return running;
    const task=Promise.all([loadPerformance(key),load(takePath(key)+file)]).then(async ([[,owner],bytes])=>{
      // The build boxes the lossless recording in MP4 and passes the box's digest.
      const box=file.endsWith(".flac") ? pages?.[key].box : undefined;
      await verifyRecording(box ? {...owner,audio:{[file]:box}} : owner,file,bytes);
      recordings.set(id,new Blob([bytes],{type:box ? "audio/mp4" : file.endsWith(".flac") ? "audio/flac" : "audio/mpeg"}));
    }).finally(()=>loading.delete(id));
    loading.set(id,task);
    return task;
  }
  const bridges=new Map<boolean,Promise<ArrayBuffer>>();
  function bridgeFor(key:Edition){
    const metal=key==="gold";
    let task=bridges.get(metal);
    if(!task){
      task=load(bridgePath(metal));
      bridges.set(metal,task);
      task.catch(()=>bridges.delete(metal));
    }
    return task;
  }
  let [raw,prelude,contacts,performer] = await (music ? loadPerformance(edition) :
    [await load("./cello-stroke.bin"),undefined,undefined,undefined] as const);
  let take = prelude ?? decodeStroke(raw);
  let positions = "at" in take ? take.positions :
    await listeningPositions(raw,take,await load("./cello-rocking.bin"));
  el("materials").hidden=!prelude?.material;
  const score = prelude && scoreStrip(prelude.notes, jump);
  el("score").hidden = el("follow").hidden = !music;
  if(prelude?.paired){
    // Start with the pair, where the take has one.
    listener=wanted=pairOfMics;
    for(const button of document.querySelectorAll<HTMLButtonElement>("[data-listener]")){
      const mic=Number(button.dataset.listener);
      if(mic===pairOfMics)button.hidden=false;
      pressed(button,mic===pairOfMics);
    }
  }
  const gains: GainNode[] = [];
  const visual=document.querySelector<HTMLElement>(".visual")!;
  const wide=el("wide");
  wide.onclick=()=>{
    const expanded=visual.classList.toggle("wide");
    pressed(wide,expanded);
    wide.title=expanded ? "Restore side panel" : "Wide view";
  };
  const fieldStatus=el("field-status"), slow=el("inspect"), pair=el("rocking");
  if (music) pair.textContent="F-holes only";
  const isolate=el("isolate"), tune=el<HTMLInputElement>("tune");
  const graph=el<HTMLCanvasElement>("spectrum");
  let air:Air|undefined, chart:ReturnType<typeof spectralView>|undefined;
  let lens="whole", rocking=false, scanning=false, solo=false, band=440;
  const mode=el<HTMLSelectElement>("mode"),glyphs=el("glyphs");
  el("modes-view").hidden=!music;
  mode.onchange=()=>paint();
  glyphs.onclick=()=>{pressed(glyphs,glyphs.getAttribute("aria-pressed")!=="true");paint();};
  let modes:PlateModes|undefined,loadingModes:ArrayBuffer|undefined;
  async function motionData(){
    if(!music || modes || loadingModes===raw)return;
    const owner=loadingModes=raw;
    const duration=take.count/take.rate;
    mode.disabled=true;
    el("mode-status").textContent="Loading shell velocities…";
    try{
      const field=await readModes(await load(takePath(edition)+"cello-modes.bin"),owner,duration,(await scene).plateNodes);
      if(owner!==raw)return;
      const pick=mode.value;
      mode.replaceChildren(new Option("All 16 modes","-1"),
        ...field.hz.map((f,i)=>new Option((i+1)+" · "+f.toFixed(1)+" Hz",String(i))));
      mode.value=pick;
      modes=field;
      mode.disabled=false;
      el("mode-status").textContent="";
      if(lens==="modes")paint();
    }catch(error){
      if(owner===raw)el("mode-status").textContent="Plate data unavailable. Select Modes to retry.";
      console.error(error);
    }finally{if(loadingModes===owner)loadingModes=undefined;}
  }
  const windowMs=el<HTMLSelectElement>("power-window"),powerStatus=el("power-status");
  el("power-view").hidden=!prelude?.ribbon;
  windowMs.onchange=()=>paint();
  let power:Awaited<ReturnType<typeof readPower>>|undefined,loadingPower:ArrayBuffer|undefined;
  async function powerData(){
    if(power || loadingPower===raw)return;
    const owner=loadingPower=raw, ms=take.count/3;
    powerStatus.textContent="Loading bridge power…";
    try {
      const next=await readPower(await load(takePath(edition)+"cello-power.bin"),owner,ms);
      if(owner!==raw)return;
      power=next;
      powerStatus.textContent="";
      if(lens==="power")paint();
    } catch(error){
      if(owner===raw)powerStatus.textContent="Power unavailable. Select Power to retry.";
      console.error(error);
    } finally { if(loadingPower===owner)loadingPower=undefined; }
  }
  let stress=true;
  el("bridge-preview").onclick=()=>{
    stress=true;
    pressed(el("stress"),true);
    document.querySelector<HTMLButtonElement>('[data-view="bridge"]')!.click();
    el("instrument").focus({preventScroll:true});
  };
  let dry:GainNode|undefined, wet:GainNode|undefined, filter:BiquadFilterNode|undefined;
  const scene = Promise.all([import("./celloStage"),bridgeFor(edition)])
    .then(([{celloStage},bytes])=>celloStage(el("instrument"),take,bytes));
  let stage: Awaited<typeof scene> | undefined;
  const digit=el<HTMLSelectElement>("digit");
  el("player-view").hidden=el("anatomy-notes").hidden=!performer;
  el("bow-path").hidden=!!performer;
  let playerView="both", tissue:Layer="skin";
  const fingers=["index","middle","ring","little","thumb"];
  const tendons=["#ff8767","#ffbd72","#6ddac1","#edafc2"].map(ink=>{
    const row=document.createElement("span"),label=document.createTextNode(""),value=document.createElement("b");
    row.style.setProperty("--ink",ink);
    row.append(label,value);
    document.querySelector(".finger-loads")!.append(row);
    return {row,label,value};
  });
  function showDigit(g:Gesture){
    const right=digit.value ? digit.value[0]==="r" : playerView==="grip";
    const hand=right ? g.right : g.left;
    const id=digit.value ? Number(digit.value[1]) :
      hand.slice(0,4).reduce((max,f,i)=>f.force>hand[max]!.force ? i : max,0);
    const f=hand[id]!;
    el("digit-name").textContent=(right ? "Right " : "Left ")+fingers[id];
    el("bearing-site").textContent=!f.force ? "Lifted" : right ? "Bow" :
      id===4 ? "Neck" : prelude!.padStrings(f.mask);
    el("pad-force").textContent=f.force.toFixed(2)+" N";
    el("indent").textContent=(f.depth*1000).toFixed(2)+" mm";
    const label=id===4 ? ["FPL","FPB","EPL","OP"] : ["FDP","FDS","ED","Lumbrical"];
    el("touch-context").textContent=f.angles.map(a=>Math.round(a*180/Math.PI)+"°").join(" · ");
    el("touch-context").title=id===4 ? "Thumb flexion · CMC, MCP, IP" : "Finger flexion · MCP, PIP, DIP";
    const titles=id===4 ? ["Flexor pollicis longus","Flexor pollicis brevis","Extensor pollicis longus","Opponens pollicis"] :
      ["Flexor digitorum profundus","Flexor digitorum superficialis","Extensor digitorum","Lumbrical"];
    tendons.forEach(({row,label:name,value},i)=>{
      const load=f.pulls[i]!;
      row.style.setProperty("--pull",Math.min(100,100*load/30)+"%");
      row.title=titles[i]+" · 0–30 N";
      name.data=label[i]!;
      value.textContent=load.toFixed(1)+" N";
    });
    return digit.value || f.force ? f : undefined;
  }
  function focusHand(){
    stage?.focusPlayer(playerView,tissue,digit.value.endsWith("4"));
  }
  function chooseHand(view:string){
    playerView=view;
    for(const b of document.querySelectorAll<HTMLButtonElement>("[data-hand]"))
      pressed(b,b.dataset.hand===view);
    focusHand();
    paint();
  }
  for(const b of document.querySelectorAll<HTMLButtonElement>("[data-hand]"))b.onclick=()=>{
    digit.value="";
    chooseHand(b.dataset.hand!);
  };
  for(const b of document.querySelectorAll<HTMLButtonElement>("[data-tissue]"))b.onclick=()=>{
    tissue=b.dataset.tissue as Layer;
    for(const other of document.querySelectorAll<HTMLButtonElement>("[data-tissue]"))pressed(other,b===other);
    focusHand();
    explain();
  };
  digit.onchange=()=>chooseHand(!digit.value ? playerView : digit.value[0]==="l" ? "fingers" : "grip");
  scene.then(ready => {
    stage = ready;
    focusHand();
    stage.view(lens,stress);
    if (air) stage.attach(air);
    el("scene-error").textContent = "";
    paint();
  }).catch(error => {
    console.error(error);
    el("scene-error").textContent = "3D view unavailable. The audio and force traces are still active.";
    for (const b of document.querySelectorAll<HTMLButtonElement>("[data-view]:not([data-view=spectrum])"))
      b.disabled=true;
  });
  const pull = scope(el("pull"),"#ffbf72",false,take.rate), link = scope(el("link"),"#6ddac1",false,take.rate);
  const thermal = scope(el("link"),"#ff9969",false,take.rate);
  const sound = scope(el("sound"),"#a7c6ff",false,take.rate), wave = scope(el("wave"),"#ffbf72",true);
  const amplitude=(row:Float32Array)=>prelude ? prelude.peak(row) : peak(row);
  let bowPeak = amplitude(take.traction), linkPeaks = take.links.map(amplitude);
  const resultant=el("resultant"),phase=el("phase");
  for(const b of [resultant,phase])b.onclick=()=>{pressed(b,b.getAttribute("aria-pressed")!=="true");paint();};
  const totalPeaks=()=>ribbon?.resultant ?? linkPeaks;
  const quantity=el<HTMLSelectElement>("quantity");
  quantity.hidden=!prelude;
  let ribbon=prelude?.ribbon ? prelude : undefined;
  let both=totalPeaks();
  for(const node of document.querySelectorAll<HTMLElement>("[data-ribbon]"))
    node.hidden=!ribbon;
  if(prelude && !ribbon) el("single-contact").hidden=false;
  const strings = document.querySelectorAll<HTMLButtonElement>("[data-string]");
  const strokeStringNames=["D₃","G₂","C₂","A₃"];
  const crossing=el<HTMLSelectElement>("crossing");
  const edgeLift=el<HTMLButtonElement>("edge-lift");
  const leadIn=el<HTMLButtonElement>("lead-in");
  const bowDetail=el<HTMLButtonElement>("bow-detail");
  bowDetail.hidden=!music;
  const loads=document.querySelectorAll<HTMLElement>("#loads span");
  const hair=hairScope(i=>go(i,true),paint);
  function attachHair(){
    const key=edition, url=pages?.[key]?.edges, length=take.count*16;
    hair.attach(ribbon,()=>url && typeof DecompressionStream!=="undefined"
      ? inflate(url,length,key) : load(takePath(key)+"cello-edges.bin"));
  }
  attachHair();
  function describeMaterial(){
    if(!prelude) return;
    const gold=edition==="gold";
    bowButton.hidden=!sharedAvailable || gold;
    pressed(bowButton,!!contacts);
    el("handoff").hidden=!contacts;
    edgeLift.hidden=!contacts?.crossings.some(c=>c.edge!==undefined);
    if(contacts && !crossing.options.length){
      const piece=prelude;
      crossing.replaceChildren(new Option("Find a crossing",""));
      const late=document.createElement("optgroup"),other=document.createElement("optgroup");
      late.label="Late lift";
      other.label="Other crossings";
      for(const {ms,from,to,target,last,edge} of contacts.crossings){
        const note=piece.at(ms*3);
        const names=[from,to].map(i=>piece.stringNames[i]![0]).join(" → ");
        const list=last>=(ms+12)*3 ? late : other;
        const label=clock(ms/1000)+" · Bar "+note.bar+" · "+names;
        list.append(new Option(edge===undefined ? label : label+" · edge",String(target)));
      }
      crossing.append(late,other);
    }
    for (const button of strings) {
      const i=Number(button.dataset.string);
      button.textContent=prelude.stringNames[i]!;
    }
    el("specimen").textContent=gold ? "14K yellow gold" : contacts ? "Wood · Shared bow" : "Wood";
    // The exporter uses 85% full scale for the peak across the three mics.
    el("mode-count").textContent=prelude.modes
      ? prelude.modes+" modes · Peak "+(.85*prelude.scalePa).toFixed(2)+" Pa" : "";
    el("comparison").textContent=gold
      ? "Au585 · Top string tuned to E₃ and stopped higher. Same mic gain as wood."
      : contacts ? "One ribbon loads both strings until the departing string lets go."
      : "Same passage and mic gain for each comparison.";
    el("material-action").textContent=gold ? "Return to wood" : goldAvailable ? "Try a 14K gold cello" : "Visit the 14K gold cello";
    materialButton.title=gold ? "Return to the wooden cello" : "What if the entire cello were made out of gold?";
    if(goldAvailable)pressed(materialButton,gold); else materialButton.removeAttribute("aria-pressed");
    el("gold-here").hidden=!goldAvailable;
    el("gold-next-door").hidden=goldAvailable;
    document.documentElement.dataset.material=gold ? "gold" : "wood";
  }
  describeMaterial();
  el("reaction-heading").hidden=!!prelude;
  let velocityPeaks=prelude?.velocities.map(amplitude);
  let normalPeaks=ribbon?.normalLinks.map(amplitude);
  let temperaturePeak=ribbon && Math.max(...ribbon.rise.map(amplitude),...ribbon.bridgeRise.map(amplitude));
  const thermalView=()=>quantity.value==="heat" || quantity.value==="near";
  let reactions=prelude ? [...take.links,...prelude.normalLinks] : take.links;
  quantity.onchange=()=>{
    resultant.hidden=!ribbon || quantity.value==="normal";
    const labels:Record<string,string>={
      velocity:"Notch velocity along the bow direction in millimetres per second",
      force:"Signed bridge reaction parallel to the hair in newtons",
      normal:"Signed bridge reaction perpendicular to the hair in newtons",
      heat:"Fingerboard side of the ribbon, rosin temperature above ambient in degrees Celsius",
      near:"Bridge side of the ribbon, rosin temperature above ambient in degrees Celsius",
    };
    el("link").setAttribute("aria-label",labels[quantity.value]!);
    quantity.closest(".bridge")!.classList.toggle("warm",thermalView());
    explain();
    paint();
  };
  let pressurePeak = Math.max(...positions.map(amplitude));
  let string = 0, sample = 0, looping = false;
  const preview=el("preview");
  // The air probes have four samples per Prelude force reading. Retain
  // their subframes while inspecting, including when motion is paused.
  let airTime:number|undefined;
  let context: AudioContext | undefined, buffer: AudioBuffer | undefined;
  let player:HTMLAudioElement|undefined, stream:MediaElementAudioSourceNode|undefined, routed="";
  let streamSplit:ChannelSplitterNode|undefined;
  let source:AudioBufferSourceNode|HTMLAudioElement|undefined,origin=0,started=0,speed=1;
  let animation = 0;
  let follow = music;
  el("follow").onclick = () => { follow = true; paint(); };
  function level(i:number) {
    return (listener===pairOfMics ? i>=pairOfMics : listener===i) ? prelude?.micGain ?? 1 : 0;
  }
  const lessons:Record<string,string>={
    power:"Amber flows into the body. Blue returns to the string. Each plot shows the last 144 ms on a shared scale. Pause and try 1 ms to catch reversals.",
    modes:"The lowest 16 modes drive this view. Select one to see its nodes. Rotate for the back plate. Playback shows 24 ms RMS speed. Slow motion reveals direction. Colours and arrows scale to the current peak across both plates.",
    whole:music ? "Amber shows bow pull. Mint follows the selected string’s bridge reaction. Resultant combines the two axes. The ribbons trace 24 ms of force. Try Modes to see the plates vibrate."
      : "Amber shows the bow pulling the D string. Mint marks the selected string’s reaction. Drag to rotate or try Slow motion to catch a slip.",
    bridge:"Amber shows the pull of the bow. Green shows the bridge pushing back on the selected string. Try slow motion to catch a slip.",
    inside:"The top is lifted away. String forces rock the bridge, pressing one foot into the plate as the other lifts. The arrows show the estimated changes in load.",
    air:music
      ? "Gold shows compression and blue shows rarefaction in slow motion. Try F-holes only to see where the air inside the cello joins the wave."
      : "Sound takes 2.91 ms to reach the microphones. Use Slow motion to see compression in gold and rarefaction in blue. Try Foot pair only to find the quiet line.",
    spectrum:"Gold bands show the strongest frequencies. Move the line and choose Solo band to hear a narrow range. The traces stay unfiltered.",
  };
  const network=(navigator as Navigator & {connection?:{saveData?:boolean;effectiveType?:string}}).connection;
  const preload=pages && !saveTransfer && !network?.effectiveType?.includes("2g");
  const sections=new Map<string,{task:Promise<Air>; controller:AbortController}>();
  const airView=()=>lens==="air" || lens==="spectrum";
  const airFrame=()=>Math.min(Math.round(take.count*12000/take.rate)-1,
    Math.round((airTime ?? sample/take.rate)*12000));
  function section(key:Edition,frame:number){
    const entry=music && pages?.[key];
    if(!entry)return {url:music ? takePath(key)+"cello-air-prelude.bin" : "./cello-performance/cello-air-stroke.bin",
      seconds:take.count/take.rate,first:0};
    const page=Math.floor(frame/entry.step);
    const first=Math.max(0,page*entry.step-13200);
    const end=Math.min(take.count*4,(page+1)*entry.step+13200);
    return {url:entry.urls[page]!,seconds:(end-first)/12000,first};
  }
  function probesFor(owner:ArrayBuffer,part:ReturnType<typeof section>){
    const {url,first,seconds}=part;
    const hit=sections.get(url);
    if(hit){
      sections.delete(url);
      sections.set(url,hit);
      return hit.task;
    }
    // Bound outstanding seeks as well as decoded sections on mobile.
    while(sections.size>=4){
      const oldest=sections.keys().next().value!;
      sections.get(oldest)!.controller.abort();
      sections.delete(oldest);
    }
    const controller=new AbortController();
    const task=load(url,controller.signal).then(data=>readAir(data,owner,seconds,first));
    sections.set(url,{task,controller});
    task.catch(()=>{if(sections.get(url)?.task===task)sections.delete(url);});
    return task;
  }
  let currentSection="",requested="",ahead="";
  function preloadComparison(){
    if(!preload || !goldAvailable)return;
    const key=otherMaterial(), part=section(key,airFrame());
    void takes.get(key)?.then(([bytes])=>{
      if(key!==edition && part.url===section(key,airFrame()).url)void probesFor(bytes,part);
    }).catch(()=>{});
  }
  function displayAir(next:Air|undefined,url:string){
    air=next;
    currentSection=requested=url;
    ahead="";
    chart=air && spectralView(graph,air);
    if(air)stage?.attach(air);
    fieldStatus.hidden=true;
  }
  async function acousticData(part:ReturnType<typeof section>) {
    requested=part.url;
    fieldStatus.textContent="Loading acoustic probes…";
    fieldStatus.hidden=false;
    try {
      const next=await probesFor(raw,part);
      if(requested!==part.url || !airView())return;
      displayAir(next,part.url);
      paint();
    } catch (error) {
      if(requested!==part.url || !airView())return;
      console.error(error);
      fieldStatus.textContent="Acoustic probes unavailable. Select this view again to retry.";
    }
  }
  function mix() {
    pressed(isolate,solo);
    if (!context || !filter || !dry || !wet) return;
    const now=context.currentTime;
    filter.frequency.setTargetAtTime(band*speed,now,.012);
    dry.gain.setTargetAtTime(solo ? 0 : 1,now,.008);
    wet.gain.setTargetAtTime(solo ? 1 : 0,now,.008);
  }
  function tuneBand() {
    band=frequencyAt(tune.valueAsNumber/1000);
    const text=Math.round(band)+" Hz";
    el("band").textContent=text;
    tune.setAttribute("aria-valuetext",text);
    mix();
  }
  tune.oninput=()=>{ tuneBand(); paint(); };
  tuneBand();
  isolate.onclick=()=>{ solo=!solo; mix(); };
  const pick=(e:PointerEvent)=>{
    if (!chart) return;
    tune.value=String(Math.round(1000*chart.fraction(e.clientY)));
    tuneBand(); paint();
  };
  graph.onpointerdown=e=>{graph.setPointerCapture(e.pointerId);pick(e);};
  graph.onpointermove=e=>{if (graph.hasPointerCapture(e.pointerId)) pick(e);};
  pair.onclick=()=>{ rocking=!rocking; pressed(pair,rocking); paint(); };
  const relief=el("relief");
  relief.onclick=()=>{pressed(relief,relief.getAttribute("aria-pressed")!=="true");paint();};
  el("stress").onclick=()=>{
    stress=!stress;
    pressed(el("stress"),stress);
    changeLens("bridge");
    paint();
  };
  for(const button of [el("elements"),el("flex"),el("motion-vectors")]){
    button.onclick=()=>{
      pressed(button,button.getAttribute("aria-pressed")!=="true");
      paint();
    };
  }
  function explain() {
    if(lens==="player"){
      el("explain").textContent=tissue==="tendons" ?
        "Red and gold trace the flexors. Mint marks the extensor. Watch the four bars brighten under load. Each spans 0–30 N." :
        tissue==="bones" ? "The angles follow the three joints from the base to the tip. The ivory bones keep their lengths as the ligaments wrap around each joint." :
        "Watch a fingertip flatten as the string meets the board. Pick a finger to follow its force, pad compression and three joint angles.";
      return;
    }
    const stringsVisible=lens!=="air" && lens!=="spectrum" && lens!=="modes" && lens!=="power";
    el("explain").textContent=prelude && stringsVisible && thermalView()
      ? "Orange shows warm rosin. Partial means one side grips while the other slips. One edge means only one side touches the string."
      : prelude && stringsVisible && quantity.value==="normal"
      ? "The bow presses into the string as it pulls across it. Green shows the bridge reaction perpendicular to the hair."
      : lens==="bridge" && stress
      ? "Click a triangle to track stress. Arrows show displacement relative to the largest movement. Pause or use Slow motion to separate tension from compression."
      : lessons[lens]!;
  }
  function changeLens(name:string) {
    lens=name;
    visual.dataset.lens=lens;
    visual.dataset.stress=lens==="bridge" && stress ? "on" : "off";
    explain();
    if (lens!=="spectrum" && solo) { solo=false; mix(); }
    if (scanning && lens==="spectrum") pause();
    fieldStatus.hidden=true;
    stage?.view(name,stress);
    if(name==="modes")void motionData();
    if(name==="power")void powerData();
    requested=currentSection;
  }
  function paint() {
    hair.draw(sample);
    const gesture=performer?.at(1000*sample/take.rate);
    const tracked=gesture && lens==="player" ? showDigit(gesture) : undefined;
    const note = prelude?.at(sample);
    if (note) {
      score!(note,sample);
      if (follow) string = note.string;
      pressed(el("follow"),follow);
      for (const button of strings) pressed(button,Number(button.dataset.string) === string);
    }
    const at=prelude?.inspect(sample) ?? sample;
    const bow = take.traction[at]!;
    const normal=quantity.value==="normal" ? ribbon : undefined;
    const forces=normal ? normal.normalLinks : take.links;
    const force=forces[string]![at]!;
    const combined=!!ribbon && lens==="whole" && !normal && resultant.getAttribute("aria-pressed")==="true";
    const maxForce=(combined ? both : normal ? normalPeaks! : linkPeaks)[string]!;
    seek.value = String(sample);
    el("time").textContent = music ? clock(sample/take.rate)+" / "+clock(take.count/take.rate)
      : ((sample+1)/take.rate).toFixed(3) + " s";
    if (note) seek.setAttribute("aria-valuetext","Bar "+note.bar+", "+clock(sample/take.rate));
    el("sample").textContent = (sample+1).toLocaleString("en-US");
    buttonLabel(el("contact"),take.contact(sample));
    el("normal").textContent = take.load[at]!.toFixed(2) + " N";
    el("station").textContent = note ? (1000*note.station).toFixed(0)+" mm" : "—";
    const shares=contacts?.shares(sample);
    if(shares && prelude){
      const piece=prelude;
      loads.forEach(node=>{
        const share=shares[Number(node.dataset.wire)]!;
        node.style.setProperty("--load",share*100+"%");
        node.classList.toggle("pressed",share>0);
        const percent=share===0 ? "—" : share<.005 ? "<1%" : share<1 && share>.995 ? ">99%" :
          Math.round(100*share)+"%";
        node.textContent=piece.stringNames[Number(node.dataset.wire)]+" "+percent;
      });
    }
    const bearing=el("bearing");
    bearing.hidden=!ribbon?.bridgeShare;
    if (ribbon?.bridgeShare) {
      const loaded=take.load[at]!>0;
      const share=Math.round(100*ribbon.bridgeShare[at]!);
      bearing.classList.toggle("loaded",loaded);
      bearing.style.setProperty("--share",share+"%");
      el("balance").textContent=loaded ? share+"% / "+(100-share)+"%" : "—";
    }
    const slip=quantity.value==="near" && ribbon?.bridgeSlip ? ribbon.bridgeSlip : take.slip;
    el("slip").textContent = signed(slip[at]!,2) + " m/s";
    el("traction").textContent = signed(bow,3) + " N";
    const velocity=quantity.value==="velocity" ? prelude : undefined;
    const heat=thermalView() ? ribbon : undefined;
    const rows=heat ? (quantity.value==="near" ? heat.bridgeRise : heat.rise) : velocity ? velocity.velocities : forces;
    el("reaction").textContent = heat ? signed(rows[string]![at]!,1)+" °C" : velocity
      ? signed(rows[string]![at]!*1000,2)+" mm/s" : signed(force,4) + " N";
    const mic=listener===pairOfMics ? 1 : listener;
    const signal = positions[mic]!;
    el("pressure").textContent = signed(signal[sample]! * 1000,2) + " mPa";
    pull(take.traction,bowPeak,at);
    if (heat) thermal(rows[string]!,temperaturePeak!,at,true);
    else link(rows[string]!,velocity ? velocityPeaks![string]! : maxForce,at);
    sound(signal,pressurePeak,sample);
    wave(signal,pressurePeak,sample);
    const {start,n} = visibleRange(take.load.length,at,take.rate);
    const rmsWindow = (data:Float32Array) => {
      let sum = 0;
      for (let i=start; i<start+n; i++) sum += data[i]!**2;
      return Math.sqrt(sum/n);
    };
    const levels=rows.map(rmsWindow);
    const loudest = heat ? temperaturePeak! : Math.max(...levels) || 1;
    for (const button of strings) {
      const rms = levels[Number(button.dataset.string)]!;
      button.style.setProperty("--level", (100*rms/loudest)+"%");
      button.title = (heat ? rms.toFixed(1)+" °C above ambient" :
        (1000*rms).toFixed(2)+(velocity ? " mm/s" : " mN"))+" RMS over 24 ms";
    }
    const frame=airFrame();
    let index=0;
    if(airView()){
      const part=section(edition,frame);
      if(part.url!==requested){
        if(part.url===currentSection){requested=currentSection;fieldStatus.hidden=true;}
        else void acousticData(part);
      }
      if(air)index=frame-(air.first ?? 0);
      if(currentSection===part.url && music && pages && ahead!==part.url){
        ahead=part.url;
        const step=pages[edition].step;
        const future=(Math.floor(frame/step)+1)*step;
        if(future<take.count*4)void probesFor(raw,section(edition,future));
        else if(looping)void probesFor(raw,section(edition,0));
        preloadComparison();
      }
      if(lens==="spectrum" && currentSection===part.url)chart?.draw(index,mic,band);
    }
    const average=(lens==="whole" || (lens==="bridge" && stress)) && source;
    const flow=lens==="power" ? power?.(sample,Number(windowMs.value)) : undefined;
    if(lens==="power"){
      const net=el("net-power");
      net.textContent=!flow ? "—" : flow.net && Math.abs(flow.net)<.1
        ? signed(1000*flow.net,1)+" µW" : signed(flow.net,2)+" mW";
      net.style.color=flow?.net ? (flow.net>0 ? "#ffca73" : "#72e2ff") : "";
      el("bridge-work").textContent=flow ? flow.work.toFixed(2)+" / "+flow.total.toFixed(1)+" mJ" : "—";
    }
    if(!airView() || currentSection===requested)stage?.update(take.position(sample),!take.load[at],
      {links:reactions.map(row=>row[at]!),index,time:sample/take.rate,live:Boolean(source),pair:rocking,shares,gesture,tracked,
       edge:hair.tag(),modes:lens==="modes" ? modes : undefined,solo:Number(mode.value),glyphs:glyphs.getAttribute("aria-pressed")==="true",
       signal:{at,string,stringName:(prelude?.stringNames ?? strokeStringNames)[string]!,
         power:flow && { ...flow, names:prelude!.stringNames },
         normal:!!normal,resultant:combined,phase:phase.getAttribute("aria-pressed")==="true",rate:take.rate,traction:take.traction,
         slip,parallel:take.links,perpendicular:ribbon?.normalLinks,
         contact:take.contact(sample),bowPeak,linkPeak:maxForce,levels:rows===forces ? levels : forces.map(rmsWindow)},
       rise:heat ? rows.map(row=>row[at]!) : undefined, bridgeSide:quantity.value==="near",
       mean:average ? reactions.map(row=>row.subarray(start,start+n).reduce((sum,x)=>sum+x,0)/n) : undefined,
       moment:average ? secondMoment(reactions,start,n) : undefined},note);
    buttonLabel(slow,scanning ? "Pause motion" : "Slow motion");
    pressed(slow,scanning);
    el("distance").textContent=scanning ? "Silent · 1/400×" : lens==="air"
      ? (source ? "1 ms RMS · direct" : "Instant · direct") : take.contact(sample);
    buttonLabel(play,source ? "Pause" : music && loading.has(edition) ? "Loading" :
      sample === take.count-1 ? "Replay" : "Play");
    const playing = String(Boolean(source));
    leadIn.disabled=play.disabled;
    if (play.dataset.playing !== playing) play.dataset.playing = playing;
  }

  let request = 0;
  function pause() {
    request++;
    scanning=false;
    cancelAnimationFrame(animation);
    if (source) {
      // A slow or suspended animation frame can trail the audio clock.
      sample=playbackSample();
      source.onended = null;
      if(source instanceof HTMLMediaElement)source.pause();
      else {source.stop();source.disconnect();}
      source = undefined;
    }
  }
  slow.onclick=()=>{
    preview.hidden=true;
    if (scanning) { pause(); paint(); return; }
    pause();
    // At the ends, start in the first sustained stroke rather than
    // spending half a minute crossing the Prelude's silent lead-in.
    if (!sample || sample===take.count-1) {
      sample=Math.round(.2*take.rate);
      airTime=undefined;
    }
    scanning=true;
    const start=performance.now(), from=airTime ?? sample/take.rate;
    function advance(now:number) {
      if (!scanning) return;
      airTime=from+Math.max(0,now-start)/400000;
      sample=Math.min(take.count-1,Math.round(airTime*take.rate));
      if (sample===take.count-1) scanning=false;
      paint();
      if (scanning) animation=requestAnimationFrame(advance);
    }
    advance(start);
  };
  function playbackSample() {
    if (!context) return sample;
    if(source instanceof HTMLMediaElement){
      if(source.readyState<1)return origin;
      return Math.min(take.count-1,Math.floor(source.currentTime*take.rate+1e-5));
    }
    const now = context.getOutputTimestamp?.().contextTime || context.currentTime;
    const elapsed = Math.max(0,now-started);
    const i = origin + Math.floor(elapsed * speed * take.rate);
    return looping ? i % take.count : Math.min(i,take.count-1);
  }
  function tick() {
    if (!source) return;
    sample=playbackSample();
    paint();
    animation = requestAnimationFrame(tick);
  }
  // The audio element gets its file as soon as the recording is in. WebKit
  // starts a file that it first sees at the press of Play .4 s later.
  function cue() {
    const recording=recorded(edition), key=edition+"/"+recordingOf(listener);
    if(!recording || source || player?.dataset.track===key)return;
    if(!player){
      const made=player=new Audio();
      made.preload="auto";
      // The browser stops and restarts this element by itself, for a media
      // key, unplugged headphones or another program. The page goes along.
      made.onpause=()=>{
        if(source!==made || !made.paused || made.ended)return;
        pause();
        paint();
      };
      made.onplay=()=>{
        if(source || made.paused)return;
        made.pause();
        if(!play.disabled)play.click();
      };
    }
    const old=player.src;
    player.src=URL.createObjectURL(recording);
    if(old)URL.revokeObjectURL(old);
    player.dataset.track=key;
  }
  function run() {
    if (!context || (!buffer && !music)) return;
    if (music && !recorded(edition)) { void readyAudio(edition); return; }
    airTime=undefined;
    // A material switch can reuse the graph with a different Pa per code.
    gains.forEach((gain,i)=>{
      gain.gain.cancelScheduledValues(gain.context.currentTime);
      gain.gain.value=level(i);
    });
    origin = sample;
    const ended=()=>{
      pause();
      sample = take.count-1;
      paint();
    };
    if(music){
      // A single media clock follows the selected, hash-verified recording.
      // The browser streams from the compressed blob. Never materialize 279 s
      // of three-channel PCM, or a second copy during a material swap.
      cue();
      if(!player)return;
      if(!stream){
        stream=context.createMediaElementSource(player);
        streamSplit=context.createChannelSplitter(2);
      }
      const key=edition+"/"+recordingOf(listener);
      if(routed!==key){
        routed=key;
        stream.disconnect();
        streamSplit!.disconnect();
        if(listener===1)stream.connect(gains[1]!);
        else {
          const [first,second]=listener===pairOfMics ? [pairOfMics,pairOfMics+1] : [0,2];
          stream.connect(streamSplit!);
          streamSplit!.connect(gains[first]!,0);
          streamSplit!.connect(gains[second]!,1);
        }
      }
      source=player;
      player.onended=ended;
      player.loop=looping;
      player.preservesPitch=false;
      player.defaultPlaybackRate=player.playbackRate=speed;
      player.currentTime=origin/take.rate;
      const ticket=++request;
      const check=()=>{
        if(ticket!==request)return;
        if(Math.abs(player!.duration-take.count/take.rate)>.08){
          pause();paint();status.textContent="Mismatched Prelude clocks";return;
        }
        player!.currentTime=origin/take.rate;
      };
      player.onloadedmetadata=check;
      if(player.readyState>0)check();
      if(ticket!==request)return;
      void player.play().catch(error=>{
        if(ticket!==request)return;
        console.error(error);
        pause();paint();status.textContent="Playback unavailable. Press Play to retry.";
      });
    }else{
      source=context.createBufferSource();
      source.buffer=buffer!;
      source.playbackRate.value=speed;
      source.loop=looping;
      source.onended=ended;
      const split=context.createChannelSplitter(buffer!.numberOfChannels);
      source.connect(split);
      gains.forEach((gain,i)=>split.connect(gain,i));
      started=context.currentTime+256/context.sampleRate;
      source.start(started,origin/take.rate);
    }
    tick();
  }
  function readyAudio(key:Edition) {
    const mic=listener;
    const ready=()=>{
      play.disabled=leadIn.disabled=guide.disabled=replay.disabled=false;
      buttonLabel(play,sample===take.count-1 ? "Replay" : "Play");
      cue();
    };
    if(!music)return;
    if(recorded(key)){
      // Another microphone's recording may still be on its way.
      if(key===edition && !source)ready();
      return;
    }
    play.disabled=leadIn.disabled=guide.disabled=replay.disabled=true;
    buttonLabel(play,"Loading");
    return loadRecording(key).catch(()=>{
      if(key===edition && mic===listener)status.textContent="Could not load audio. Press Play to retry.";
    }).finally(()=>{
      if(key===edition && recordingOf(mic)===recordingOf(listener))ready();
    });
  }
  play.onclick = async () => {
    if (source) { pause(); paint(); return; }
    if(music && !recorded(edition)){void readyAudio(edition);return;}
    if (scanning) pause();
    try {
      const ticket = ++request;
      frame?.dispatchEvent(new Event("studio-play"));
      context ??= new AudioContext();
      play.disabled=leadIn.disabled=guide.disabled=replay.disabled=materialButton.disabled=bowButton.disabled=true;
      const resumeAudio=context.resume();
      if (!gains.length) {
        if(!music)buffer = context.createBuffer(positions.length,take.count,take.rate);
        // A single gain for all microphones preserves level differences.
        const scale = .8 / pressurePeak;
        dry=context.createGain();
        wet=context.createGain();
        filter=context.createBiquadFilter();
        filter.type="bandpass";
        filter.Q.value=4;
        filter.frequency.value=band*speed;
        dry.gain.value=solo ? 0 : 1;
        wet.gain.value=solo ? 1 : 0;
        dry.connect(context.destination);
        filter.connect(wet).connect(context.destination);
        const ears=context.createChannelMerger(2);
        ears.connect(dry);
        ears.connect(filter);
        for (let i=0; i<positions.length; i++) {
          if (!music) buffer!.getChannelData(i).set(positions[i]!.map(p=>p*scale));
          const gain = context.createGain();
          gain.connect(ears,0,0);
          gain.connect(ears,0,1);
          gains.push(gain);
        }
        for (const ear of music ? [0,1] : []) {
          const gain = context.createGain();
          gain.connect(ears,0,ear);
          gains.push(gain);
        }
      }
      if (ticket !== request) { status.textContent = hint; return; }
      if (!preview.hidden || sample === take.count-1) sample = 0;
      preview.hidden=true;
      status.textContent = hint;
      run();
      if(preload && goldAvailable && prelude?.material)void loadRecording(otherMaterial()).catch(()=>{});
      await resumeAudio;
    } catch (error) {
      console.error(error);
      pause();
      status.textContent = "Playback unavailable. Check browser audio permissions or drag through the waveform.";
    } finally { play.disabled=leadIn.disabled=guide.disabled=replay.disabled=false; materialButton.disabled=bowButton.disabled=!prelude?.material; }
  };
  materialButton.onclick=()=>goldAvailable ? switchTake(otherMaterial(),materialButton) : visitGold();
  bowButton.onclick=()=>switchTake(contacts ? "wood" : "shared",bowButton);
  async function switchTake(key:Edition,button:HTMLButtonElement){
    if(!prelude || button.disabled) return;
    const playing=!!source, focused=document.activeElement===button;
    pause();
    const ticket=request;
    const bench=document.querySelector<HTMLElement>(".bench")!;
    guide.inert=el("handoff").inert=bench.inert=materialButton.disabled=bowButton.disabled=true;
    button.setAttribute("aria-busy","true");
    el("comparison").textContent="Loading "+(key==="shared" ? "the shared bow" : "the "+key+" cello")+" at "+clock(sample/take.rate)+"…";
    try {
      // Keep the current take intact until all requested views can switch together.
      const [[bytes,next,probe,actor],bridge]=await Promise.all([
        loadPerformance(key),bridgeFor(key),scene.catch(()=>undefined),
        playing ? loadRecording(key) : undefined]);
      // The score strip and 3D geometry survive a switch. Refuse a take
      // that would put their stops or probe positions on the wrong wire.
      // The metals differ in thickness, never in length.
      const wires=prelude.spans;
      if (!next.material || next.count!==take.count || next.bowDistance!==prelude.bowDistance ||
          !!actor!==!!performer ||
          next.spans.some(([length,,station],i)=>
            length!==wires[i]![0] || station!==wires[i]![2]) ||
          JSON.stringify(next.nut)!==JSON.stringify(prelude.nut) ||
          JSON.stringify(next.notes)!==JSON.stringify(prelude.notes))
        throw new Error("Mismatched Prelude geometry or score");
      const part=airView() ? section(key,airFrame()) : undefined;
      const probes=part ? await probesFor(bytes,part) : undefined;
      if((edition==="gold")!==(key==="gold"))stage?.material(key==="gold",bridge,next.spans);
      edition=key;
      performer=actor;
      contacts=probe;
      raw=bytes;
      take=prelude=ribbon=next;
      attachHair();
      play.disabled=false;
      void readyAudio(key);
      power=undefined;
      if(lens==="power")void powerData();
      modes=undefined;
      if(lens==="modes")void motionData();
      positions=next.positions;
      displayAir(probes,part?.url ?? "");
      reactions=[...next.links,...next.normalLinks];
      bowPeak=amplitude(next.traction);
      linkPeaks=next.links.map(amplitude);
      both=totalPeaks();
      velocityPeaks=next.velocities.map(amplitude);
      normalPeaks=next.normalLinks.map(amplitude);
      temperaturePeak=Math.max(...next.rise.map(amplitude),...next.bridgeRise.map(amplitude));
      pressurePeak=Math.max(...positions.map(amplitude));
      describeMaterial();
      if(key==="gold") params.set("gold","1"); else params.delete("gold");
      if(key==="shared")params.set("bow","shared"); else params.delete("bow");
      history.replaceState(null,"",location.pathname+"?"+params+location.hash);
      status.textContent=hint;
    } catch(error) {
      console.error(error);
      describeMaterial();
      el("comparison").textContent="Could not load the comparison. Try again.";
    } finally {
      button.removeAttribute("aria-busy");
      guide.inert=false;
      el("handoff").inert=bench.inert=materialButton.disabled=bowButton.disabled=false;
      if(focused && document.activeElement===document.body) button.focus({preventScroll:true});
      if(playing && ticket===request) run(); else paint();
    }
  }
  // The music goes on through the old microphone until the new one's
  // recording is here. The last microphone pressed wins.
  async function listen(mic:number){
    wanted=mic;
    while(music && source && !recorded(edition,mic)){
      try { await loadRecording(edition,mic); }
      catch(error){
        console.error(error);
        if(wanted!==mic)return;
        wanted=listener;
        for(const button of document.querySelectorAll<HTMLButtonElement>("[data-listener]"))
          pressed(button,Number(button.dataset.listener)===listener);
        status.textContent="Could not load this microphone. Press it again to retry.";
        return;
      }
      if(wanted!==mic)return;
    }
    const changeTrack=!!source && music && recordingOf(listener)!==recordingOf(mic);
    if(changeTrack)pause();
    listener=mic;
    for (const [i,gain] of gains.entries())
      gain.gain.setTargetAtTime(level(i),gain.context.currentTime,.004);
    if(changeTrack)run();
    else if(!source)void readyAudio(edition);
    paint();
  }
  function selectedCrossing(requireEdge=false){
    if(!contacts?.crossings.length)return;
    if(!crossing.value){
      const hits=requireEdge ? contacts.crossings.filter(c=>c.edge!==undefined) : contacts.crossings;
      const next=hits.find(c=>c.target>=sample) ?? hits[0];
      if(!next)return;
      crossing.value=String(next.target);
      edgeLift.disabled=next.edge===undefined;
    }
    return contacts.crossings.find(c=>c.target===Number(crossing.value));
  }
  function inspectCrossing(i:number){
    go(i);
    if(lens==="whole" && bowDetail.getAttribute("aria-pressed")!=="true")
      void scene.then(()=>{if(lens==="whole" && contacts)bowDetail.click();}).catch(()=>{});
  }
  crossing.onchange=()=>{
    edgeLift.disabled=!!crossing.value && selectedCrossing()?.edge===undefined;
    if(crossing.value)inspectCrossing(Number(crossing.value));
  };
  edgeLift.onclick=()=>{
    const edge=selectedCrossing(true)?.edge;
    if(edge!==undefined)inspectCrossing(edge);
  };
  el("last-touch").onclick=()=>{
    const hit=selectedCrossing();
    if(hit)inspectCrossing(hit.last);
  };
  leadIn.onclick=()=>{
    const hit=selectedCrossing();
    if(!hit || play.disabled)return;
    go(hit.target-take.rate);
    play.click();
  };
  function go(i: number, fromHair=false) {
    preview.hidden=true;
    pause();
    if(!fromHair)hair.reset();
    airTime=undefined;
    sample = Math.min(take.count-1,Math.max(0,i));
    paint();
  }
  seek.max = String(take.count-1);
  function jump(i:number) {
    const playing = !!source;
    go(i);
    if (playing) run();
  }
  // Use score landmarks, so the same invitation works with either
  // reading, all three instruments and any duration of the fermata.
  const place=prelude?.room && "platform" in prelude.room ? "hall" : "room";
  const passages = new Map<number,[string,string]>([
    [1, ["whole","The bow leaps from the lowest string to the highest. Watch the C string keep ringing after the bow leaves it."]],
    [49, ["air","Listen through the rest. The map shows the direct wave. The microphones also hear the "+place+"."]],
    [61, ["spectrum","Follow the bright bands as the fingers alternate F♯ and G. The higher bands make the pitch change easier to see."]],
    [81, ["power","Follow the G and D notches. One finger holds B♭ while another taps E♭ and lifts to let the open D ring."]],
    [90, ["whole","Watch the stopped notes descend from high D. Each jump to another string changes the angle of the bow."]],
    [91, ["inside","The bow rolls from E♭ and B♭ up to G and E♭. Watch the two feet of the bridge rock the top plate."]],
  ]);
  const invitation=el("listen-note");
  guide.hidden=!prelude;
  guide.onchange=replay.onclick=()=>{
    const bar=Number(guide.value), passage=passages.get(bar);
    invitation.hidden=!passage;
    if(!prelude || !passage)return;
    const [view,description]=passage;
    invitation.querySelector("p")!.textContent="Bar "+bar+" · "+description;
    const start=prelude.notes.find(n=>n[4]===bar)![0];
    go(3*Math.max(0,start-80));
    follow=true;
    document.querySelector<HTMLButtonElement>('[data-view="'+view+'"]')!.click();
    if(view==="whole")el("body").click();
    if(!play.disabled)play.click();
    if(!frame && visual.getBoundingClientRect().bottom>innerHeight)
      invitation.scrollIntoView({block:"start"});
  };
  el("dismiss-passage").onclick=()=>{
    invitation.hidden=true;
    guide.value="";
    guide.focus({preventScroll:true});
  };
  let resume = false;
  seek.oninput = () => {
    resume ||= Boolean(source);
    go(seek.valueAsNumber);
  };
  seek.onchange = () => {
    if (resume && !source) run();
    resume = false;
  };
  el("back").onclick = () => go(sample-1);
  el("next").onclick = () => go(sample+1);
  el("contact").onclick = () => {
    const state = take.contact(sample);
    let i = sample+1;
    while (i < take.count && take.contact(i) === state) i++;
    go(i === take.count ? 0 : i);
  };
  loop.onclick = () => {
    // Rebase the clock when leaving a loop after one or more wraps.
    // The audio source already keeps its position within the loop.
    if (!music && source && context && looping && context.currentTime>=started) {
      origin=playbackSample();
      started=context.getOutputTimestamp?.().contextTime || context.currentTime;
    }
    looping = !looping;
    pressed(loop,looping);
    if (source) source.loop = looping;
  };
  rate.onchange = () => {
    const playing=!!source;
    if (playing) pause();
    speed = Number(rate.value);
    mix();
    if (playing) run();
  };
  for (const group of ["view","string","listener"]) {
    const choices = document.querySelectorAll<HTMLButtonElement>("[data-"+group+"]");
    for (const button of choices) button.onclick = () => {
      for (const item of choices) pressed(item,item.dataset[group] === button.dataset[group]);
      if (group === "view") changeLens(button.dataset.view!);
      else if (group === "listener") {
        void listen(Number(button.dataset.listener));
      }
      else { follow = false; string = Number(button.dataset.string); }
      paint();
    };
  }
  const stop = () => { resume = false; pause(); paint(); };
  frame?.addEventListener("studio-pause", stop);
  window.addEventListener("pagehide", stop);
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  if (frame) new IntersectionObserver(entries => {
    if (!entries[0]?.isIntersecting) stop();
  }).observe(document.querySelector(".bench")!);
  const resizeCharts=new ResizeObserver(paint);
  for(const chart of [el("wave"),el("pull"),graph])resizeCharts.observe(chart);
  changeLens(lens);
  // Preview the first sustained stroke at the same instant as Slow
  // motion. Play still includes the lead-in unless the user has sought.
  go(music ? Math.round(.2*take.rate) : 0);
  preview.hidden=!music;
  const initial=contacts?.crossings.find(c=>c.ms===Number(params.get("crossing")));
  if(initial){
    crossing.value=String(initial.target);
    edgeLift.disabled=initial.edge===undefined;
    inspectCrossing(params.get("edge")==="1" ? initial.edge ?? initial.target : initial.target);
  }
  play.disabled = seek.disabled = false;
  guide.disabled=false;
  materialButton.disabled=bowButton.disabled=!prelude?.material;
  status.textContent = hint;
  const audible=Promise.resolve(readyAudio(edition));
  if(prelude?.material && goldAvailable){
    const warm=()=>{const other=otherMaterial();void Promise.all([loadPerformance(other),bridgeFor(other)]).catch(()=>{});};
    materialButton.addEventListener("pointerenter",warm,{once:true});
    materialButton.addEventListener("focus",warm,{once:true});
    if(pages && !network?.saveData){
      // After playback or a seek, the opening section may no longer
      // cover the playhead. Fetch on intent without streaming the entire
      // pressure field for listeners who stay in the instrument view.
      const pressure=document.querySelector<HTMLButtonElement>('[data-view="air"]')!;
      const warmPressure=()=>{void probesFor(raw,section(edition,airFrame()));};
      pressure.addEventListener("pointerenter",warmPressure);
      pressure.addEventListener("focus",warmPressure);
      warmPressure();
    }
    // The other cello is another 15 MB. Fetched beside this recording, it
    // kept Play waiting for both.
    if(preload)void audible.then(()=>{warm();preloadComparison();});
    // Let the initial frame paint, then start warming the Pressure shaders.
    void scene.then(ready=>requestAnimationFrame(()=>window.setTimeout(()=>{
      void ready.prepareComparison().catch(error=>console.warn("Precompilation skipped",error));
    },0))).catch(()=>{});
  }
}

start().catch(error => {
  console.error(error);
  status.textContent = "Could not load the cello recording and force traces. Reload to retry.";
});
