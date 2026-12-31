import "./cello.css";
import "./recitalRenderer.css"; // Keep the lazy stage free of stylesheet round trips.
import { openPerformance, saveTransfer } from "./openPerformance";
import { decodeStroke, envelope, listeningPositions, peak, scope, visibleRange } from "./celloTrace";
import { readPlayer, type Gesture } from "./celloPlayer";
import type { Layer } from "./celloHands";
import { hairScope } from "./celloHair";
import { assets } from "./celloAssets";
import { open, soundPart, soundRate } from "./celloParts";
import { fetched, gunzip, haste, named, outdated, search, type Owner } from "./arrivingParts";
import { program } from "./insist";
import { playAsMusic } from "./live/liveAudio";
import { reel, tape, type Reel, type Tape } from "./partSound";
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
// The hosted build publishes time-local sections, each named by its digest.
// Development can still open the original single-file exports. take and player
// are the digests of the files that the opening and the parts put together.
// The sound of every microphone has parts of its own.
declare const __CELLO_PAGES__: Record<Edition,{scalePa:number;step:number;urls:string[];take:string;player?:string;
  opening:string;parts:string[];edges?:string;sound:string[][]}>;
const pages=typeof __CELLO_PAGES__==="undefined" ? undefined : __CELLO_PAGES__;
// Every recording has its own scale, and the loudest take of the page fills
// the range. One gain per pascal for all of them keeps their differences.
const fullScalePa=pages ? Math.max(...Object.values(pages).map(page=>page.scalePa)) : 4;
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
  status.textContent = "Loading the Prelude and force traces…";
  play.textContent = "Loading";
  el("time").textContent = "0:00";
} else {
  el("composer").textContent = "Single stroke  ·  48 kHz";
  el("piece").textContent = "Open D₃";
  el("switch").textContent = "Bach · Prelude";
  el("mic-distance").textContent = "1 metre";
}
function clock(seconds:number) {
  return Math.floor(seconds/60)+":"+String(Math.floor(seconds%60)).padStart(2,"0");
}
const unarrived=(error:unknown,what="This moment")=>
  outdated(error) ? "This page has been updated since. Reload it to go on." : what+" has not arrived. Trying again…";

/** The place for messages is below the studio. One that matters stays in sight. */
function say(text:string){
  status.textContent=text;
  status.toggleAttribute("data-alert",!!text && text!==hint);
}

async function start() {
  if (music) await openPerformance((goldAvailable ? "Gold cello" : "Cello")+" · Prelude in E-flat",
    (goldAvailable ? "Listen to Bach’s Fourth Suite on a cello of 14-karat gold, beside the same instrument in wood. " :
      "Listen to Bach’s Fourth Suite and follow the bow as it crosses from string to string. ")+
    "The rest arrives as it plays, about "+(goldAvailable ? 24 : 35)+" MB for the whole piece.", "2");
  // The take on show, by its bytes or their digest, and the probe on show.
  // The first picture is of the first sustained stroke.
  let raw:Owner="", sample=music ? 600 : 0;
  const sharedAvailable=!!assets[takePath("shared")+"cello-contacts.bin"];
  if(!sharedAvailable && edition==="shared")edition="wood";
  // Whoever presses Play at once needs the first seconds of sound as soon as
  // the first picture. The page starts with the last microphone of the list.
  const overture=music ? pages?.[edition].sound.at(-1)![0] : undefined;
  let early=overture ? named(overture,{priority:"high",silence:10000}).catch(()=>undefined) : undefined;
  async function soundOf(url:string,...how:Parameters<typeof haste>){
    if(url===overture && early){
      const bytes=await early;
      early=undefined;
      if(bytes)return bytes;
    }
    return named(url,haste(...how));
  }
  async function load(path: string, signal?:AbortSignal) {
    const url = path.startsWith("./assets/pressure-") ? path : assets[path];
    if (!url) throw new Error("Missing studio asset "+path);
    return fetched(url,{signal});
  }
  async function prepare(key:Edition) {
    const entry=pages?.[key], hosted=entry && typeof DecompressionStream!=="undefined";
    // Late probes of a take that is not on show change nothing here.
    const coming=hosted ? await open(entry.opening,entry.parts,key===edition,error=>{
      if(raw===entry.take)arrived(error);
      else if(!raw && error)say(unarrived(error,"The performance"));
    }) : undefined;
    const whole=coming ? undefined : await load(takePath(key)+"cello-prelude.bin");
    const next=coming?.piece ?? decodePrelude(whole!,true);
    const owner:Owner=coming ? entry!.take : whole!;
    if (next.material || key!=="wood") {
      if (next.material!==(key==="gold" ? "gold-14k-px0314" : "wood") || !next.modes ||
          Boolean(next.sharedBowOffsetsM)!==(key==="shared"))
        throw new Error("Mismatched material");
    }
    const loads=key!=="shared" ? undefined : coming ? coming.contacts : await load(takePath(key)+"cello-contacts.bin");
    if(key==="shared" && !loads)throw new Error("Missing bow contacts");
    const [contacts,player]=await Promise.all([
      loads && readContacts(loads,owner,next,coming?.crossings),
      next.player ? coming ? readPlayer(coming.player!,next,entry!.player) :
        load(takePath(key)+"cello-player.bin").then(data=>readPlayer(data,next)) : undefined
    ]);
    // Nothing can be drawn before the probes of this very moment are here. The
    // first take is waited for. Another one is not, when the line is broken.
    await coming?.arrive(sample,key===edition);
    return [owner,next,contacts,player,coming] as const;
  }
  // Share one in-flight request per instrument. Retain compact probes only.
  // Failed or interrupted fetches remain retryable.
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
  /** An original export holds the whole recording. Development plays it. */
  async function wholeRecording(key:Edition,file:Recording){
    const [bytes,[,owner]]=await Promise.all([load(takePath(key)+file),loadPerformance(key)]);
    await verifyRecording(owner,file,bytes);
    return bytes;
  }
  // The sound plays on the clock of the audio graph, and the picture follows
  // that clock. Nothing decodes the whole recording at once.
  const tapes=new Map<string,Tape>();
  function tapeOf(key:Edition,mic=listener){
    const id=key+"/"+mic;
    let made=tapes.get(id);
    if(!made){
      const parts=pages?.[key].sound[mic], length=take.count*soundRate/take.rate;
      made=parts ? tape(length,soundRate,soundPart,(i,...how)=>soundOf(parts[i]!,...how),unheard) :
        tape(length,soundRate,Math.ceil(length/soundPart)*soundPart,()=>wholeRecording(key,recordingOf(mic)),unheard);
      tapes.set(id,made);
    }
    return made;
  }
  function unheard(error?:unknown){
    if(!error)return;
    console.warn("Part of the sound did not arrive. Asking again.",error);
    if(outdated(error))say(unarrived(error));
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
  const stroke=music ? undefined : await load("./cello-stroke.bin");
  let [owner,prelude,contacts,performer,coming] = stroke ?
    [stroke,undefined,undefined,undefined,undefined] as const : await loadPerformance(edition);
  raw=owner;
  let take = prelude ?? decodeStroke(stroke!);
  let positions = "at" in take ? take.positions :
    await listeningPositions(stroke!,take,await load("./cello-rocking.bin"));
  let envelopes=prelude?.envelopes ?? positions.map(row=>envelope(row,row.length,1,[0]));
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
  let modes:PlateModes|undefined,loadingModes:Owner|undefined;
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
  let power:Awaited<ReturnType<typeof readPower>>|undefined,loadingPower:Owner|undefined;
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
  const scene = program(()=>Promise.all([import("./celloStage"),bridgeFor(edition)]))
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
    el("scene-error").textContent = "3D view unavailable. Reload to try again. The audio and force traces are still active.";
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
  const late=(probe:number)=>coming?.late(probe);
  const hair=hairScope(i=>go(i,true),paint);
  function attachHair(){
    const key=edition, url=pages?.[key]?.edges;
    hair.attach(ribbon,async()=>url && typeof DecompressionStream!=="undefined"
      ? (await gunzip(await named(url))).buffer : load(takePath(key)+"cello-edges.bin"),late);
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
  let string = 0, looping = false;
  const preview=el("preview");
  // The air probes have four samples per Prelude force reading. Retain
  // their subframes while inspecting, including when motion is paused.
  let airTime:number|undefined;
  let context: AudioContext | undefined, buffer: AudioBuffer | undefined;
  // Where the recording of each microphone enters the graph.
  let inputs:AudioNode[]=[];
  let source:AudioBufferSourceNode|Reel|undefined,origin=0,started=0,speed=Number(rate.value);
  let animation = 0;
  let follow = music;
  el("follow").onclick = () => { follow = true; paint(); };
  function level(i:number) {
    if(listener===pairOfMics ? i<pairOfMics : listener!==i)return 0;
    return prelude?.material ? prelude.scalePa/fullScalePa : 1;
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
  function probesFor(owner:Owner,part:ReturnType<typeof section>){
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
  // After a jump the probes of the new moment may still be on their way. The
  // score and the clock go there at once. The last picture stays, dimmed.
  let missing=false, ample=false, saying=0;
  // While another take is on its way, whether the music is to go on with it.
  let change:{playing:boolean}|undefined;
  const arriving=el("arriving");
  function arrived(error?:unknown){
    if(error)console.warn("Part of the performance did not arrive. Asking again.",error);
    if(!missing)return;
    if(!error)paint();
    // Said once, however often it is asked for again.
    else if(arriving.textContent!==unarrived(error))arriving.textContent=unarrived(error);
  }
  function hold(now:boolean){
    if(missing===now)return;
    missing=now;
    clearTimeout(saying);
    arriving.textContent="";
    if(now)saying=window.setTimeout(()=>{arriving.textContent||="This moment is still arriving…";},250);
    arriving.hidden=!now;
    document.documentElement.toggleAttribute("data-arriving",now);
  }
  function transport(){
    buttonLabel(slow,scanning ? "Pause motion" : "Slow motion");
    pressed(slow,scanning);
    buttonLabel(play,source ? "Pause" : sample===take.count-1 ? "Replay" : "Play");
    const playing = String(Boolean(source));
    leadIn.disabled=play.disabled;
    if (play.dataset.playing !== playing) {
      play.dataset.playing = playing;
      if (navigator.mediaSession) navigator.mediaSession.playbackState=source ? "playing" : "paused";
    }
  }
  function paint() {
    const note = prelude?.at(sample);
    if (note) {
      score!(note,sample);
      if (follow) string = note.string;
      pressed(el("follow"),follow);
      for (const button of strings) pressed(button,Number(button.dataset.string) === string);
    }
    seek.value = String(sample);
    el("time").textContent = music ? clock(sample/take.rate)+" / "+clock(take.count/take.rate)
      : ((sample+1)/take.rate).toFixed(3) + " s";
    if (note) seek.setAttribute("aria-valuetext","Bar "+note.bar+", "+clock(sample/take.rate));
    el("sample").textContent = (sample+1).toLocaleString("en-US");
    // The probes have no pair. The microphone between its two stands for it.
    const mic=listener===pairOfMics ? 1 : listener;
    el("between").hidden=listener===mic;
    wave(envelopes[mic]!,pressurePeak,sample,false,take.count);
    // Half a minute ahead. The rest too for a visitor who can spare it.
    // While another take is on its way, the line belongs to that one.
    if(!change)coming?.follow(sample,ample ? take.count/take.rate : 30,ample || looping);
    hold(!!prelude && !prelude.here(sample));
    if(missing){
      hair.draw(sample,false);
      transport();
      return;
    }
    hair.draw(sample);
    const gesture=performer?.at(1000*sample/take.rate);
    const tracked=gesture && lens==="player" ? showDigit(gesture) : undefined;
    const at=prelude?.inspect(sample) ?? sample;
    const bow = take.traction[at]!;
    const normal=quantity.value==="normal" ? ribbon : undefined;
    const forces=normal ? normal.normalLinks : take.links;
    const force=forces[string]![at]!;
    const combined=!!ribbon && lens==="whole" && !normal && resultant.getAttribute("aria-pressed")==="true";
    const maxForce=(combined ? both : normal ? normalPeaks! : linkPeaks)[string]!;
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
    const signal = positions[mic]!;
    el("pressure").textContent = signed(signal[sample]! * 1000,2) + " mPa";
    pull(take.traction,bowPeak,at);
    if (heat) thermal(rows[string]!,temperaturePeak!,at,true);
    else link(rows[string]!,velocity ? velocityPeaks![string]! : maxForce,at);
    sound(signal,pressurePeak,sample);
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
       bearing:prelude?.bearingAt(sample),
       edge:hair.tag(),modes:lens==="modes" ? modes : undefined,solo:Number(mode.value),glyphs:glyphs.getAttribute("aria-pressed")==="true",
       signal:{at,string,stringName:(prelude?.stringNames ?? strokeStringNames)[string]!,
         power:flow && { ...flow, names:prelude!.stringNames },
         normal:!!normal,resultant:combined,phase:phase.getAttribute("aria-pressed")==="true",rate:take.rate,traction:take.traction,
         slip,parallel:take.links,perpendicular:ribbon?.normalLinks,
         contact:take.contact(sample),bowPeak,linkPeak:maxForce,levels:rows===forces ? levels : forces.map(rmsWindow)},
       rise:heat ? rows.map(row=>row[at]!) : undefined, bridgeSide:quantity.value==="near",
       mean:average ? reactions.map(row=>row.subarray(start,start+n).reduce((sum,x)=>sum+x,0)/n) : undefined,
       moment:average ? secondMoment(reactions,start,n) : undefined},note);
    el("distance").textContent=scanning ? "Silent · 1/400×" : lens==="air"
      ? (source ? "1 ms RMS · direct" : "Instant · direct") : take.contact(sample);
    transport();
  }

  let request = 0;
  const unready="The sound is still arriving…";
  function pause() {
    request++;
    scanning=false;
    cancelAnimationFrame(animation);
    if (source) {
      // A slow or suspended animation frame can trail the audio clock.
      sample=playbackSample();
      if("onended" in source){
        source.onended=null;
        source.disconnect();
      }
      source.stop();
      source=undefined;
      if(status.textContent===unready)say("");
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
    if (!context || !source) return sample;
    // What leaves the loudspeaker now, not what is computed now.
    const now = context.getOutputTimestamp?.().contextTime || context.currentTime;
    if("at" in source)return Math.min(take.count-1,Math.floor(source.at(now)*take.rate/soundRate+1e-5));
    const elapsed = Math.max(0,now-started);
    const i = origin + Math.floor(elapsed * speed * take.rate);
    return looping ? i % take.count : Math.min(i,take.count-1);
  }
  function tick() {
    if (!source || !context) return;
    sample=playbackSample();
    if("dry" in source){
      const dry=source.dry(context.currentTime)>.7;
      if(dry && [hint,""].includes(status.textContent!))say(unready);
      else if(!dry && status.textContent===unready)say("");
    }
    paint();
    animation = requestAnimationFrame(tick);
  }
  // Fetch the sound of the moment on show, so that Play can answer at once.
  // Dragging through the piece passes many moments. Only the last one counts.
  let resting=0;
  function cue() {
    clearTimeout(resting);
    if(!music || source)return;
    only(tapeOf(edition)).cue(sample*soundRate/take.rate);
  }
  /** What the other recordings still wanted is not wanted any more. */
  function only(tape:Tape){
    for(const other of tapes.values())if(other!==tape)other.rest();
    return tape;
  }
  const interrupted="The sound was interrupted. Press Play to go on.";
  let starting=0;
  function openSound(){
    if(!context){
      playAsMusic();
      const opened=context=new AudioContext({sampleRate:soundRate});
      // A call or another device can take the sound away.
      opened.onstatechange=()=>{
        if(!source || context!==opened || opened.state==="running")return;
        pause();
        paint();
        say(interrupted);
      };
      opened.addEventListener("error",()=>{if(context===opened)close(interrupted);});
    }
    return context;
  }
  /** A device that fails takes the audio graph with it. The next Play builds
   * another one. */
  function close(text:string){
    clearInterval(starting);
    pause();
    paint();
    const old=context;
    context=undefined;
    gains.length=0;
    inputs=[];
    old?.close().catch(()=>{});
    say(text);
  }
  function run() {
    if (!context || (!buffer && !music)) return;
    request++;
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
      source=reel(context,inputs[listener]!,only(tapeOf(edition)),{
        from:origin*soundRate/take.rate,speed,loop:looping,
        // Whoever can spare it gets the rest, too, before a line can fail.
        reach:()=>ample || looping ? take.count/take.rate : 30,
        ended,
        failed(error){
          console.error(error);
          pause();
          paint();
          say("Could not read the sound. Press Play to retry.");
        },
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
  function unplayable(error:unknown){
    console.error(error);
    close("Playback unavailable. Check browser audio permissions or drag through the waveform.");
  }
  play.onclick = () => {
    if (source) { pause(); paint(); return; }
    if (scanning) pause();
    try {
      frame?.dispatchEvent(new Event("studio-play"));
      const opened=context=openSound();
      opened.resume().catch(error=>{if(context===opened)unplayable(error);});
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
        inputs=[0,1,2,pairOfMics].map(mic=>{
          // The pair has a channel for each ear. Of the original exports, one
          // holds the microphones 0 and 2 as its two channels.
          const ears=mic===pairOfMics ? [mic,mic+1] : !pages && mic===0 ? [0] : !pages && mic===2 ? [,2] : undefined;
          if(!ears || !music)return gains[mic]!;
          const split=opened.createChannelSplitter(2);
          ears.forEach((gain,channel)=>split.connect(gains[gain!]!,channel));
          return split;
        });
      }
      if (!preview.hidden || sample === take.count-1) sample = 0;
      preview.hidden=true;
      say(hint);
      // Whoever listens wants the rest, too, unless on a metered line.
      ample=!!preload;
      run();
      // Some devices never start, and never say so. While the 3D view loads,
      // a slow page misses many of these looks, which then count as one.
      clearInterval(starting);
      let looks=0;
      starting=window.setInterval(()=>{
        if(!source || context!==opened || opened.state==="running")clearInterval(starting);
        else if(++looks===10)close("The sound does not start. Press Play to try again.");
      },1000);
    } catch (error) { unplayable(error); }
  };
  // The keys on a keyboard or a headset, in browsers that offer them to sound
  // without a media element.
  for(const action of ["play","pause"] as const)
    navigator.mediaSession?.setActionHandler(action,()=>{
      if(change)change.playing=action==="play";
      else if(!!source!==(action==="play"))play.click();
    });
  materialButton.onclick=()=>goldAvailable ? switchTake(otherMaterial(),materialButton) : visitGold();
  bowButton.onclick=()=>switchTake(contacts ? "wood" : "shared",bowButton);
  async function switchTake(key:Edition,button:HTMLButtonElement){
    if(!prelude || button.disabled) return;
    const playing=!!source, focused=document.activeElement===button;
    const metal=(edition==="gold")!==(key==="gold");
    change={playing};
    pause();
    const ticket=request;
    const bench=document.querySelector<HTMLElement>(".bench")!;
    guide.inert=el("handoff").inert=bench.inert=materialButton.disabled=bowButton.disabled=true;
    button.setAttribute("aria-busy","true");
    // The line belongs to the new take.
    coming?.rest();
    if(playing)only(tapeOf(key));
    el("comparison").textContent="Loading "+(key==="shared" ? "the shared bow" : "the "+key+" cello")+" at "+clock(sample/take.rate)+"…";
    try {
      // Keep the current take intact until all requested views can switch together.
      const [[bytes,next,probe,actor,parts],bridge]=await Promise.all([
        loadPerformance(key).then(async take=>{
          await take[4]?.arrive(sample,false);
          return take;
        }),
        bridgeFor(key),
        // Only another metal waits for the scene, and not on a line that is silent.
        metal && !stage ? Promise.race([scene.catch(()=>undefined),
          new Promise((_,fail)=>setTimeout(()=>fail(new Error("The scene did not arrive")),30000))]) : undefined,
        playing ? tapeOf(key).late(sample*soundRate/take.rate,false) : undefined]);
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
      if(metal)stage?.material(key==="gold",bridge,next.spans);
      edition=key;
      performer=actor;
      contacts=probe;
      raw=bytes;
      coming?.rest();
      coming=parts;
      envelopes=next.envelopes;
      take=prelude=ribbon=next;
      attachHair();
      cue();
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
      for(const name of ["gold","wood","bow"])params.delete(name);
      if(key==="gold")params.set("gold","1");
      if(key==="shared")params.set("bow","shared");
      // The gold studio opens with gold unless it is told otherwise.
      if(key==="wood" && goldAvailable)params.set("wood","1");
      history.replaceState(null,"",location.pathname+(String(params) && "?"+params)+location.hash);
      say(hint);
    } catch(error) {
      console.error(error);
      describeMaterial();
      el("comparison").textContent=outdated(error) ? unarrived(error) : "Could not load the comparison. Try again.";
    } finally {
      button.removeAttribute("aria-busy");
      guide.inert=false;
      el("handoff").inert=bench.inert=materialButton.disabled=bowButton.disabled=false;
      if(focused && document.activeElement===document.body) button.focus({preventScroll:true});
      const goes=change?.playing;
      change=undefined;
      if(!goes || ticket!==request || source)paint();
      else if(playing)run();
      else play.click();
    }
  }
  // The music goes on through the old microphone until the sound of the new
  // one is here, and passes to it without a gap. The last one pressed wins.
  const deaf="Could not load this microphone. Press it again to retry.";
  async function listen(mic:number){
    wanted=mic;
    try{
      while(source && "pass" in source && mic!==listener){
        // Where the music will be when it passes over.
        const other=tapeOf(edition,mic), next=source.at(context!.currentTime+.1);
        const wait=other.late(next,false);
        await (wait ?? other.part(context!,Math.floor(Math.min(next,other.length-1)/other.size)));
        if(wanted!==mic)return;
        if(!wait)break;
      }
    }catch(error){
      console.error(error);
      if(wanted!==mic)return;
      wanted=listener;
      for(const button of document.querySelectorAll<HTMLButtonElement>("[data-listener]"))
        pressed(button,Number(button.dataset.listener)===listener);
      say(outdated(error) ? unarrived(error) : deaf);
      return;
    }
    let closing=0;
    if(source && "pass" in source && mic!==listener){
      source=source.pass(inputs[mic]!,only(tapeOf(edition,mic)));
      closing=.1;
    }
    listener=mic;
    if(status.textContent===deaf)say(hint);
    for (const [i,gain] of gains.entries()){
      const now=gain.context.currentTime;
      gain.gain.cancelScheduledValues(now);
      gain.gain.setTargetAtTime(level(i),now+(level(i) ? 0 : closing),.004);
    }
    cue();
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
    clearTimeout(resting);
    resting=window.setTimeout(cue,200);
  }
  seek.max = String(take.count-1);
  function jump(i:number) {
    const playing = !!source;
    go(i);
    if (playing) run();
  }
  // One step of the slider is one probe, a third of a millisecond. From the
  // keyboard it goes by five seconds, or half a minute.
  seek.onkeydown=e=>{
    const steps=({ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1,PageUp:6,PageDown:-6} as Record<string,number>)[e.key];
    if(!steps || e.ctrlKey || e.altKey || e.metaKey)return;
    e.preventDefault();
    jump(sample+Math.round(steps*(music ? 5*take.rate : take.count/100)));
  };
  // Use score landmarks, so the same invitation works with either
  // reading, all three instruments and any duration of the fermata.
  const place=prelude?.room && "platform" in prelude.room ? "hall" : "room";
  const passages = new Map<number,[string,string]>([
    [1, ["whole","The bow leaps from the lowest string to the highest. Watch the C string keep ringing after the bow leaves it."]],
    [49, ["air","Listen through the rest. The map shows the direct wave. The microphones also hear the "+place+"."]],
    [61, ["spectrum","Follow the bright bands as the fingers alternate F♯ and G. The higher bands make the pitch change easier to see."]],
    [81, ["power",place==="hall" ? "Follow the C and G notches while the bow takes both strings. B♭ sounds below, and a trill turns between E♭ and D above it."
      : "Follow the G and D notches. One finger holds B♭ while another taps E♭ and lifts to let the open D ring."]],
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
  el("contact").onclick = async () => {
    if(missing)return;
    const from=sample, owner=take, state=take.contact(from);
    const i=await search(from+1,take.count,i=>owner.contact(i)!==state,late,()=>take===owner && sample===from);
    if(i!==undefined)go(i === take.count ? 0 : i);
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
  // The recital plays on behind another page or a locked screen. Motion without
  // sound does not, nor does a studio inside somebody else's page.
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && (frame || !music || scanning)) stop();
  });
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
  say(hint);
  cue();
  const audible=Promise.resolve(music ? tapeOf(edition).late(0) : undefined);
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
    // The other cello waits until the first seconds of this one can sound.
    if(preload)void audible.then(()=>{warm();preloadComparison();});
    // Let the initial frame paint, then start warming the Pressure shaders.
    void scene.then(ready=>requestAnimationFrame(()=>window.setTimeout(()=>{
      void ready.prepareComparison().catch(error=>console.warn("Precompilation skipped",error));
    },0))).catch(()=>{});
  }
}

start().catch(error => {
  console.error(error);
  play.textContent="Play";
  el("scene-error").textContent="";
  say(outdated(error) ? unarrived(error) : "Could not load the cello recording and force traces. Reload to retry.");
});
