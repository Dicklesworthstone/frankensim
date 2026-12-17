import "./studio.css";
import { CAPTURE, Engine, LIP, notes, RATE, STRIDE, type Breath, type Gesture, type Outlet, type Player } from "./engine";
import takes from "../../../../data/instruments/descriptions/clarinet/performances/mozart-blowing.tsv?raw";
import motion from "../../../../data/instruments/descriptions/clarinet/performances/mozart-stand.tsv?raw";
import observations from "../../../../data/instruments/descriptions/clarinet/performances/mozart-mouthpiece.tsv?raw";
import { Dynamics, Probes, get } from "./probes";
import { Stage } from "./stage";
import { FieldView } from "./field";

const button=(id:string)=>get<HTMLButtonElement>(id);
const slider=(id:string)=>get<HTMLInputElement>(id);
const select=(id:string)=>get<HTMLSelectElement>(id);
const controls=Array.from(document.querySelectorAll<HTMLInputElement>("#options input"));
const banks=["first","second"].map(reg=>notes.filter(n=>n.register===reg).sort((a,b)=>a.order-b.order));
const reduced=matchMedia("(prefers-reduced-motion: reduce)");
function settings():Player {
  return {
    flags:controls.reduce((n,box)=>box.checked===box.hasAttribute("data-enable")?n|Number(box.dataset.flag):n,
      Number(select("body").value)|Number(select("mouthpiece").value)|Number(select("pull").value)|
      Number(select("voicing").value)|Number(select("reed").value)|Number(select("cups").value)),
    pressure:slider("pressure").valueAsNumber,
    opening:slider("opening").valueAsNumber/1000,
    follow:slider("follow").checked,
  };
}
function controlLabels() {
  if(!slider("pressure").disabled)
    get("pressureValue").textContent=(slider("pressure").valueAsNumber/1000).toFixed(2)+" kPa";
  get("openingValue").textContent=slider("opening").valueAsNumber.toFixed(2)+" mm";
  button("relax").setAttribute("aria-pressed",String(slider("opening").valueAsNumber===0.50));
}
function pressed(id:string,key:string,value:string) {
  for(const b of get(id).querySelectorAll("button")) b.setAttribute("aria-pressed",String(b.dataset[key]===value));
}

// A short authored breath and fingering study. Each event is a pad mask
// change or a release. The generated pressure trace determines the pitch.
function study():Gesture[] {
  const rows=[
    [0,3,1],[2,1,.97],[3,2,1],[5,2,1.02],[6,3,1.02],[5,1,1],[3,3,.98],
    [2,1,.96],[0,2,1],[3,2,1.02],[6,2,1.02],[7,2,1.04],[9,3,1.06],[7,1,1.01],
    [6,2,1],[5,2,.99],[3,2,1],[2,2,.96],[0,5,.95],
  ] as const;
  const result:Gesture[]=[];
  let frame=0;
  rows.forEach(([index,beats,scale],i)=>{
    result.push({index,frame,scale,slur:i%4!==0});
    frame+=beats*11520;
  });
  result.push({index:-1,frame});
  return result;
}

const recordings=import.meta.glob<string>("../../../../data/instruments/descriptions/clarinet/performances/mozart-lab-*-stand.flac",
  {eager:true,query:"?url",import:"default"});
function mozart(player:string) {
  const recording=recordings[`../../../../data/instruments/descriptions/clarinet/performances/mozart-lab-${player.toLowerCase()}-stand.flac`];
  const row=takes.split(/\r?\n/).find(line=>line.startsWith(player+"\t"));
  if(!row||!recording) throw Error("Missing performance for player "+player);
  const [,origin,starts,intervals,samples,lip,pose]=row.split("\t");
  const stand=motion.split(/\r?\n/).find(line=>line.startsWith(player+"\t"))?.split("\t");
  if(!stand || stand[1]!==origin || stand.length!==4) throw Error("Missing stand motion for player "+player);
  const frame=(ms:string)=>Math.round((Number(ms)-Number(origin))*RATE/1000);
  const breath:Breath={
    axial:stand[2]!.split(" ").map(x=>Number(x)/10000),
    front:stand[3]!.split(" ").map(x=>Number(x)/10000),
    pressure:samples!.split(" ").map(Number),
    lip:lip!.split(" ").map(Number),
    contacts:intervals!.split(" ").map(pair=>{
      const [a,b]=pair.split("-");
      return [frame(a!),frame(b!)];
    }),
  };
  const tilt=pose!.split(" ").map(x=>Number(x)/10);
  if(![breath.pressure,breath.lip,breath.axial,breath.front,tilt].every(x=>x.length===tilt.length && x.every(Number.isFinite)))
    throw Error("Incomplete player gesture");
  const duration=(breath.pressure.length-1)*RATE/40;
  const measured=observations.split(/\r?\n/).find(line=>line.startsWith(player+"\t"))?.split("\t");
  const lab=measured?.slice(2).map(column=>column.split(" ").map(Number));
  if(measured?.[1]!==origin || lab?.length!==3 ||
      lab.some(x=>x.length!==breath.pressure.length-1 || !x.every(v=>Number.isFinite(v)&&v>=0)))
    throw Error("Misaligned pressure observations");
  const events:Gesture[]=starts!.split(" ").map((event,i)=>{
    const [at,key]=event.split(":");
    const index=notes.findIndex(n=>n.written===key);
    if(index<0) throw Error("Unknown fingering "+key);
    // Set the first fingering before the player begins blowing.
    return {index,frame:i?frame(at!):0};
  });
  events.push({index:-1,frame:duration});
  return {events,breath,duration,tilt,lab,recording};
}

function drawBreath(canvas:HTMLCanvasElement, take:ReturnType<typeof mozart>, frame?:number) {
  const ctx=canvas.getContext("2d")!;
  const {width:w,height:h}=canvas, {pressure,contacts}=take.breath;
  const x=(t:number)=>w*t/take.duration;
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle=frame===undefined?"#246458":"#d3f6dc";
  ctx.lineWidth=3;
  ctx.beginPath();
  for(let i=0;i<pressure.length;i++) ctx.lineTo(w*i/(pressure.length-1),h-12-pressure[i]!*(h-15)/4000);
  ctx.stroke();
  ctx.fillStyle=frame===undefined?"#a76024":"#ffc985";
  for(const [on,off] of contacts) ctx.fillRect(x(on),h-6,Math.max(4,x(off-on)),6);
  if(frame!==undefined) ctx.fillRect(x(frame)-2,0,4,h);
}

// Approximate visual reads of Li et al. (JASA 139, 2016, Figs 4 and 5).
// Player D, written C5. Milliseconds relative to tongue release, kPa of
// mouth drive. Only control points are transcribed, never radiated audio.
const strokes:Record<string,[number,number][]>={
  normal:[[-300,0],[-150,.3],[-100,.8],[-50,1.35],[0,2.2],[30,2.6],
    [55,3.15],[80,3.2],[150,3.12],[200,3.18],[450,3.23],[900,3.28],
    [1400,3.15],[1700,2.9],[1800,2.5],[1900,1.45],[2010,.45],[2100,0]],
  accent:[[-180,0],[-100,.25],[-70,.55],[-40,1.4],[-10,2.7],[0,2.85],
    [20,3.3],[45,3.8],[70,3.9],[200,3.77],[500,3.5],[850,3.14],
    [1150,2.35],[1400,1.65],[1550,1.4],[1650,.7],[1800,0]],
  sfz:[[-180,0],[-100,.18],[-65,.42],[-40,1],[-15,2.45],[0,3.2],
    [20,4],[45,4.4],[70,4.3],[120,3.65],[165,3.2],[200,3.05],
    [360,2.5],[650,1.92],[980,1.66],[1350,1.45],[1450,.67],[1600,.16],[1800,0]],
  staccato:[[-235,0],[-150,.55],[-100,1.25],[-60,2.1],[-30,2.9],[0,3.25],
    [20,3.38],[50,3.18],[100,2.46],[155,1.8],[200,1.65],[300,1.4],[415,.94],[555,0]],
};

const keys=get("keys"), info=get<HTMLDialogElement>("notes");
button("about").onclick=()=>info.showModal();
controlLabels();

async function boot() {
  const engine=await Engine.load();
  let profile=engine.configure(settings());
  const probes=new Probes();
  const stage=new Stage(get("scene"),get("labels"),profile);
  const field=new FieldView(get("field"),value=>{
    select("space").value=value;
    listen();
  },(x,z)=>{
    if(!engine.move(x/100,z/100)) {
      get("interaction").textContent="Move farther from the bell and keys";
      return false;
    }
    get("spot").textContent="Spot mic · "+Math.round(Math.hypot(x,z))+" cm";
    get("interaction").textContent="Tap or use arrows to move the mic";
    if(preview) {
      Object.assign(intro,engine.demo(current));
      capture=intro.capture;
    }
    return true;
  });
  const intro=engine.demo(3);
  let capture=intro.capture;
  let preview=true, current=3, register=0, gate=false, latch=false, sequence="";
  let saving=false;
  const sensor=get<HTMLMeterElement>("sensor");
  const players=Array.from(get("takes").querySelectorAll("button"),button=>({
    button, id:button.dataset.player!, canvas:button.querySelector("canvas")!,
    take:mozart(button.dataset.player!),
  }));
  let takeStart:number|undefined;
  let dynamics:Dynamics|undefined;
  let reference=false;
  function hear(real:boolean) {
    reference=real;
    pressed("listen","hear",real?"stand":"model");
    engine.hearRecording(real);
    get("comparison").dataset.recording=String(real);
    get("comparison").textContent=real?
      "Mozart uses the stand recording. B returns to the model. The picture and WAV remain simulated.":
      "B switches sound during Mozart. The picture and WAV always follow the model.";
  }
  for(const b of get("listen").querySelectorAll("button")) b.onclick=()=>hear(b.dataset.hear==="stand");
  engine.unavailable=()=>{
    hear(false);
    get("comparison").textContent="Could not load the recording. Playing the model.";
  };
  window.addEventListener("resize",()=>dynamics?.draw());
  let speed="live", start=performance.now(), lastRead=0, lastDraw=0, previewRead=true;
  const tracking=()=>speed==="live" || speed==="cycle";
  let cycleFrame:number|undefined;
  const held=new Map<string,number>();
  let touch:number|undefined;
  let invert=0;
  function playingHint() {
    get("tip").textContent=register===1?
      "For A5 and B♭5, try “Aw” (X) or Raised (Z) before the attack.":
      "Concert pitches on the keys. Space plays the selected note. Escape stops.";
  }
  const manual=()=>gate && !sequence && (latch || held.size>0 || touch!==undefined);
  let mic=false, airway=false, spectrum=false;
  let path:Outlet="sum";
  function isolate(outlet:Outlet) {
    path=outlet;
    engine.isolate(path);
    pressed("outlets","outlet",path);
  }
  for(const b of get("outlets").querySelectorAll("button")) b.onclick=()=>isolate(b.dataset.outlet as Outlet);
  for(const b of get("signals").querySelectorAll("button")) b.onclick=()=>{
    mic=b.dataset.signal==="mic";
    airway=b.dataset.signal==="airway";
    spectrum=b.dataset.signal==="spectrum";
    if(!spectrum)engine.cancelScan();
    get("outlets").hidden=!mic;
    get("polarity").hidden=mic||spectrum;
    get("spectral-key").hidden=!spectrum;
    get("line").dataset.spectrum=String(spectrum);
    if(!mic) isolate("sum");
    pressed("signals","signal",b.dataset.signal!);
    get("left").textContent=spectrum?"0 Hz":mic?"−16 ms":airway?"Glottis":"Reed";
    get("right").textContent=spectrum?"4 kHz":mic?"Now":airway?"Lips":"Bell";
    get("line").setAttribute("aria-label",spectrum?"Microphone spectrum and reedless input impedance up to 4 kHz":
      mic?"Microphone pressure over 16 milliseconds":
      airway?"Pressure relative to the blowing drive, with the upper airway radius outlined in white":
      "Signed pressure in pascals from mouthpiece to bell");
  };
  get("loading").hidden=true;
  for(const id of ["hold","study","reset"]) button(id).disabled=false;
  const selected=()=>{
    const name=notes[current]!;
    get("written").textContent=invert?"Modified · "+name.concert+" fingering":"Written "+name.written+" · Concert "+name.concert;
    button("vent").disabled=!manual();
    button("vent").setAttribute("aria-pressed",String(!!((engine.fingering(current)^invert)&(1<<23))));
    for(const key of keys.querySelectorAll("button")){
      const on=Number(key.dataset.note)===current;
      key.classList.toggle("selected",on);
      key.classList.toggle("down",on&&gate);
      key.setAttribute("aria-pressed",String(on&&gate));
    }
    button("hold").setAttribute("aria-pressed",String(latch));
    button("hold").textContent=latch?"Release":"Hold note";
    button("tongue").disabled=!gate;
    const etude=sequence==="study";
    button("study").classList.toggle("playing",etude);
    button("study").querySelector("span")!.textContent=etude?"Stop étude":"Play étude";
    slider("pressure").disabled=players.some(p=>p.id===sequence);
    sensor.hidden=!slider("pressure").disabled;
    controlLabels();
    for(const {id,button,canvas,take} of players) {
      const active=sequence===id;
      button.setAttribute("aria-pressed",String(active));
      button.querySelector("span")!.textContent=(active?"Stop · ":"Player ")+id;
      if(!active || takeStart===undefined) drawBreath(canvas,take,active?0:undefined);
    }
  };
  const shortcuts=new Map<string,number>();
  function keyboard() {
    const bank=banks[register]!;
    let natural=0,altered=0;
    shortcuts.clear();
    keys.dataset.register=String(register);
    keys.style.setProperty("--count",String(bank.length));
    keys.replaceChildren();
    playingHint();
    pressed("register","reg",String(register));
    bank.forEach(n=>{
      const i=n.index;
      const accidental=/[♭♯]/.test(n.concert);
      const letter=(accidental?"qweryuio"[altered++]:"asdfghjkl;'"[natural++])!;
      shortcuts.set(letter,i);
      const key=document.createElement("button");
      key.dataset.note=String(i);
      key.classList.toggle("accidental",accidental);
      key.setAttribute("aria-label","Concert "+n.concert+", written "+n.written);
      key.setAttribute("aria-keyshortcuts",letter);
      key.title="Written "+n.written+" · Press "+letter.toUpperCase();
      key.append(n.concert);
      const hint=document.createElement("kbd");
      hint.textContent=letter.toUpperCase();
      key.append(hint);
      key.onclick=e=>{
        if(e.detail===0) {
          if (latch && gate && i===current) stop();
          else { latch=true; note(i); }
        }
      };
      keys.append(key);
    });
    selected();
  }
  function inspect(mode:string) {
    if(mode==="attack") {
      const release=preview?intro.release:engine.history.articulation;
      if(!release) return;
      capture=release;
    } else if(mode==="live" || mode==="cycle") {
      if(preview)capture=intro.capture;
    } else if(tracking() || (mode==="slow" && capture.release!==undefined)) {
      capture=preview?intro.capture:engine.history.capture(cycleFrame??engine.frame());
    }
    if(mode==="freeze") slider("scrub").value=String(tracking()&&!preview ? CAPTURE-1 :
      speed==="cycle"?(cycleFrame===undefined?CAPTURE-1:cycleFrame/STRIDE):indexAt(performance.now()));
    cycleFrame=undefined;
    speed=mode;
    field.inspect(!tracking());
    if(!field.canvas.hidden)fieldHint();
    slider("scrub").hidden=mode!=="freeze";
    pressed("speeds","speed",mode);
    start=performance.now();
  }
  function fieldHint() {
    get("interaction").textContent=!tracking()?"Tap to probe · Arrows move 1 cm":
      field.canvas.clientWidth<590?"Tap to place a mic":"Tap to place a mic · Point to compare pressures";
  }
  function indexAt(now:number) {
    if(speed==="freeze") return slider("scrub").valueAsNumber;
    return reduced.matches && preview && speed==="live" ? 0 :
      Math.floor((now-start)/1000*RATE/(STRIDE*120))%CAPTURE;
  }
  function render(now:number) {
    requestAnimationFrame(render);
    if(now-lastDraw<1000/60-1 || document.hidden) return;
    lastDraw=now;
    const clock=engine.frame(), live=!preview && tracking();
    const turn=Math.max(0,now-start)/2000%1;
    const cycle=speed==="cycle"?engine.history.cycle(clock,turn,preview?capture:undefined):undefined;
    cycleFrame=cycle?.frame;
    const frame=live?(cycleFrame??clock):clock;
    const i=speed==="cycle" && preview ? (cycle?cycle.frame/STRIDE:CAPTURE-1) : Math.max(0,indexAt(now));
    const s=live ? engine.history.at(frame) : capture.trace[i]!;
    const wave=!mic?undefined:live?engine.waveform(frame):engine.waveform(i*STRIDE,capture);
    const player=takeStart===undefined?undefined:players.find(p=>p.id===sequence);
    const elapsed=Math.max(0,clock-(takeStart??clock));
    const j=Math.floor(elapsed*40/RATE);
    const tilt=player?.take.tilt[j];
    if(field.canvas.hidden) stage.render(s,undefined,live&&!reduced.matches?tilt:undefined);
    else {
      const map=engine.field(live?frame:i*STRIDE,live?undefined:capture);
      stage.render(s,field.draw(profile,s,map,path,select("space").value,stage.hasModel));
    }
    const plot=spectrum?engine.spectrum(s,live?frame:i*STRIDE,live?undefined:capture):undefined;
    probes.paint(s,profile,airway,wave,plot);
    if(player) {
      drawBreath(player.canvas,player.take,elapsed);
      dynamics?.draw(elapsed);
    }
    const mode=get("mode");
    const ms=capture.release===undefined?0:(i-capture.release)*STRIDE*1000/RATE;
    const timing=(ms>0?"+":"")+ms.toFixed(1)+" ms";
    mode.textContent=reference && !sensor.hidden?"Recording · Model view":
      speed==="cycle" && cycle?(preview?"Preview · ":"")+"Cycle · "+cycle.degrees+"°":
      speed==="cycle" && preview?"Preview · No steady cycle":
      !tracking() && capture.release!==undefined ?
      (speed==="freeze"?"Frozen · ":"Tongue ×1/120 · ")+timing :
      speed==="freeze"?"Frozen frame":speed==="slow"?"Replay · 1/120 speed":
      preview?(reduced.matches?"Silent preview":"Silent preview · 1/120 speed"):gate?"Live · 48 kHz":"At rest";
    // Never carry the preview's frequency into the first live attack.
    if(previewRead===preview && now-lastRead<90) return;
    previewRead=preview;
    lastRead=now;
    if(!sensor.hidden) {
      sensor.value=engine.history.at(frame)[0]!;
      get("pressureValue").textContent=(sensor.value/1000).toFixed(2)+" kPa";
      if(player && tilt!==undefined) {
        const offset=player.take.breath.lip[j]!;
        const actual=engine.history.at(clock)[LIP+1]!*1e6;
        const request=slider("opening").valueAsNumber*1000+offset;
        const limited=request<profile.gestureFloor*1e6 || request>650;
        const motion=slider("follow").checked?"Rest gap "+Math.round(actual)+" µm"+(limited?" · limited":""):"Fixed lip";
        get("tip").textContent=motion+" · Tilt "+tilt.toFixed(1)+"° from vertical";
      }
    }
    get("pitch").textContent=preview?intro.pitch:engine.history.pitch(clock);
    mode.dataset.active=String(gate);
    button("attack").disabled=!preview && !engine.history.articulation;
    button("save").disabled=saving || engine.history.count===0;
  }
  function stop() {
    finishPhrase();
    if(takeStart!==undefined)playingHint();
    invert=0;
    engine.stop();
    gate=latch=false;sequence="";takeStart=undefined;held.clear();touch=undefined;
    pressed("phrases","stroke","");
    selected();
  }
  function release() {
    if(!latch && !sequence && touch===undefined) {
      const previous=Array.from(held.values()).at(-1);
      if(previous===undefined) engine.release();
      else if(previous!==current) note(previous);
    }
  }
  engine.failed=err=>{
    stop();
    get("tip").textContent=err instanceof Error?err.message:"Could not start audio";
  };
  function finishPhrase() {
    engine.observed=undefined;
    if(takeStart!==undefined)dynamics?.finish();
  }
  engine.played=(index,at)=>{
    if(index<0) {stop();return;}
    if(slider("pressure").disabled && takeStart===undefined) {
      takeStart=at;
      engine.observed=packet=>dynamics!.observe(packet);
    }
    current=index; selected();
  };
  function note(i:number,changes=0) {
    finishPhrase();
    if(takeStart!==undefined)playingHint();
    invert=changes;
    const slur=gate && !sequence;
    pressed("phrases","stroke","");
    current=i;gate=true;sequence="";takeStart=undefined;preview=false;
    if(!tracking()) inspect("live");
    selected();
    engine.start([{index:i,frame:0,slur,invert}]).catch(engine.failed);
  }
  function toggle(i:number) {
    if(manual()) note(current,invert^(1<<i));
  }
  stage.onPad=i=>{if(tracking())toggle(i);};
  button("vent").onclick=()=>toggle(23);
  function hit(target:EventTarget|null) {
    const key=target instanceof Element?target.closest<HTMLButtonElement>("button[data-note]"):null;
    if(key) return Number(key.dataset.note);
    return -1;
  }
  keys.onpointerdown=e=>{
    const i=hit(e.target);
    if(i<0||touch!==undefined||e.button!==0) return;
    e.preventDefault();
    keys.setPointerCapture(e.pointerId);touch=e.pointerId;
    note(i);
  };
  keys.onpointermove=e=>{
    if(e.pointerId!==touch) return;
    const i=hit(document.elementFromPoint(e.clientX,e.clientY));
    if(i>=0 && i!==current) note(i);
  };
  keys.onlostpointercapture=e=>{
    if(e.pointerId===touch){touch=undefined;release();}
  };
  window.addEventListener("keydown",e=>{
    if(info.open || e.ctrlKey||e.altKey||e.metaKey) return;
    if(e.key==="Escape"){stop();return;}
    if(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    const letter=e.key.toLowerCase();
    if(letter==="b" && slider("pressure").disabled) {
      if(!e.repeat)hear(!reference);
      return;
    }
    if(letter==="z" || letter==="x") {
      if(!e.repeat) {
        const voicing=select("voicing");
        const target=letter==="z"?"16":"1024";
        voicing.value=voicing.value===target?"0":target;
        change();
      }
      return;
    }
    if(letter==="v" && !e.repeat) {toggle(23);return;}
    if(letter==="t" && gate) {
      if(!e.repeat) engine.tongue();
      return;
    }
    if(letter===" " && e.target instanceof HTMLButtonElement) return;
    const index=letter===" "?current:shortcuts.get(letter);
    if(index===undefined) return;
    e.preventDefault();
    if(e.repeat) return;
    held.set(e.code,index);
    note(index);
  });
  window.addEventListener("keyup",e=>{ if(held.delete(e.code)) release(); });
  window.addEventListener("blur",stop);
  document.addEventListener("visibilitychange",()=>{ if(document.hidden) stop(); });
  button("hold").onclick=()=>{
    if(latch) stop();
    else {latch=true; note(current);}
  };
  button("tongue").onclick=()=>engine.tongue();
  button("relax").onclick=()=>{
    const c=slider("opening");
    c.value=c.valueAsNumber===.50?"0.40":"0.50";
    controlLabels();
    if(preview) change();
    else engine.player(settings());
  };
  button("study").onclick=()=>{
    if(sequence==="study") {stop();return;}
    stop();preview=false;gate=true;sequence="study";
    if(!tracking())inspect("live");
    const events=study();
    register=0;current=events[0]!.index;keyboard();
    engine.start(events).catch(engine.failed);
  };
  function chooseExcerpt() {
    if(players.some(p=>p.id===sequence)) stop();
    dynamics=undefined;get("envelope").hidden=true;
    const excerpt=select("excerpt").value;
    for(const p of players) {
      p.button.hidden=p.id==="10" && excerpt.endsWith("2");
      if(!p.button.hidden)p.take=mozart(p.id+excerpt);
    }
    selected();
  }
  select("excerpt").onchange=chooseExcerpt;
  for(const player of players) {
    const {button,id}=player;
    button.disabled=false;
    button.onclick=()=>{
      const {take}=player;
      if(sequence===id){stop();return;}
      stop();preview=false;gate=true;sequence=id;
      if(!tracking())inspect("live");
      register=1;current=take.events[0]!.index;keyboard();
      const chart=dynamics=new Dynamics(id,take.lab);
      hear(reference);
      engine.start(take.events,take.breath,take.recording).then(()=>{
        if(dynamics!==chart)return;
        engine.standBuffer(take.recording,chart.side.length).then(buffer=>{
          if(dynamics===chart)chart.compare(buffer);
        },()=>{if(dynamics===chart)chart.compare();});
      },engine.failed);
    };
  }
  for(const b of get("phrases").querySelectorAll("button")) b.onclick=()=>{
    if(b.getAttribute("aria-pressed")==="true"){stop();return;}
    stop();preview=false;gate=true;
    if(!tracking())inspect("live");
    const stroke=b.dataset.stroke!, curve=strokes[stroke]!;
    selected();pressed("phrases","stroke",stroke);
    const frame=Math.round((curve.at(-1)![0]-curve[0]![0])*RATE/1000);
    engine.start([{index:current,frame:0,curve,staccato:stroke==="staccato"},{index:-1,frame}]).catch(engine.failed);
  };
  for(const b of get("register").querySelectorAll("button")) b.onclick=()=>{
    const reg=Number(b.dataset.reg);
    if(reg===register) return;
    const sustain=latch;
    if(!sustain)stop();
    register=reg;
    const mask=engine.fingering(current)^(1<<23);
    const bank=banks[reg]!;
    current=(bank.find(n=>engine.fingering(n.index)===mask)??bank.at(-1)!).index;
    keyboard();
    if(sustain) note(current);
    else if(preview) change();
  };
  for(const id of ["pressure","opening"]) slider(id).oninput=()=>{
    controlLabels();engine.player(settings());
  };
  slider("follow").onchange=()=>engine.player(settings());
  function change() {
    const bite=slider("bite");
    bite.disabled=!(Number(select("reed").value)&8192);
    if(bite.disabled)bite.checked=false;
    for(const c of controls) if(c.dataset.flag==="2" || c.dataset.flag==="512") {
      c.disabled=!!(Number(select("reed").value)&8192);
      if(c.disabled)c.checked=true;
    }
    profile=engine.configure(settings());stage.replace(profile);
    slider("opening").min=profile.minimumRest.toFixed(2);
    controlLabels();
    showArea();
    if(!gate)preview=true;
    if(preview) {
      const next=engine.demo(current);
      Object.assign(intro,next);
      capture=capture.release===undefined?intro.capture:intro.release;
    } else if(!tracking()) {
      inspect("live");
    }
  }
  function showArea() {
    get("area").textContent=(profile.reedArea*1e6).toFixed(1)+" mm²";
    get("projection").textContent=(profile.tongueProjection*100).toFixed(1)+"%";
  }
  showArea();
  for(const control of [select("body"),select("mouthpiece"),select("pull"),select("voicing"),select("reed"),select("cups"),...controls]) control.onchange=change;
  button("labSet").onclick=()=>{
    select("body").value="8388608";
    select("mouthpiece").value="33554432";
    select("reed").value="67117056";
    select("pull").value="0";
    select("voicing").value="16";
    slider("opening").value="0.40";
    slider("follow").checked=true;
    select("space").value="camera";
    listen();
    select("cups").selectedIndex=0;
    controls.forEach(c=>c.checked=c.defaultChecked);
    change();
  };
  function listen() {
    const position=select("space").value;
    engine.listen(position);
    dynamics?.draw();
    button("save").title=position==="room"?"Save the take in the stereo room":
      position==="camera"?"Save the model at the estimated stand position":
      position==="spot"?"Save the spot mic track, including position changes":
      position==="side"?"Save the take from the side mic":"Save the take from the axial mic";
  }
  select("space").onchange=listen;
  listen();
  function monitor() {
    const db=slider("gain").valueAsNumber;
    get("gainValue").textContent=(db>0?"+":"")+db+" dB";
    engine.level(db);
  }
  slider("gain").oninput=monitor;
  monitor();
  for(const id of ["pressure","opening"]) slider(id).onchange=()=>{ if(preview) change(); };
  for(const b of get("views").querySelectorAll("button")) b.onclick=()=>{
    const view=b.dataset.view!;
    pressed("views","view",view);
    const sound=view==="field";
    stage.setView(view);
    field.canvas.hidden=!sound;
    get("scene").tabIndex=sound?-1:0;
    if(sound) {
      fieldHint();
      get("signals").querySelector<HTMLButtonElement>('[data-signal="mic"]')!.click();
    } else {
      if(button("in").disabled)get("interaction").textContent="2D bore view · WebGL unavailable";
    }
  };
  for(const b of get("speeds").querySelectorAll("button")) b.onclick=()=>inspect(b.dataset.speed!);
  button("in").onclick=()=>stage.magnify(1.25);
  button("out").onclick=()=>stage.magnify(.8);
  button("home").onclick=()=>stage.home();
  button("reset").onclick=()=>{
    stop();preview=true;register=0;current=3;
    hear(false);dynamics=undefined;get("envelope").hidden=true;
    slider("opening").min="0.30";
    for(const c of [slider("pressure"),slider("opening"),slider("gain")]) c.value=c.defaultValue;
    slider("follow").checked=slider("follow").defaultChecked;
    monitor();
    controls.forEach(c=>c.checked=c.defaultChecked);
    isolate("sum");
    field.reset();engine.move(.35,.35);get("spot").textContent="Spot mic · 49 cm";
    for(const id of ["body","mouthpiece","pull","voicing","reed","space","cups","excerpt"]) select(id).selectedIndex=0;
    chooseExcerpt();
    listen();
    change();engine.reset();inspect("live");
    if(field.canvas.hidden)stage.home();
    controlLabels();keyboard();
  };
  button("save").onclick=async()=>{
    if(saving)return;
    saving=true;
    try {
      const link=document.createElement("a");
      link.download=select("space").value==="room"?"FrankenSim-Clarinet-Stereo.wav":
        select("space").value==="camera"?"FrankenSim-Clarinet-Stand.wav":
        select("space").value==="spot"?"FrankenSim-Clarinet-Spot.wav":
        select("space").value==="side"?"FrankenSim-Clarinet-Side.wav":"FrankenSim-Clarinet.wav";
      if(path!=="sum") link.download=link.download.replace(".wav","-"+path+".wav");
      link.href=URL.createObjectURL(await engine.recording());
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),5000);
    } catch {
      get("tip").textContent="Could not export audio. The take is still available.";
    } finally {saving=false;}
  };
  keyboard();requestAnimationFrame(render);
}
boot().catch(error=>{
  get("loading").hidden=false;
  get("loading").textContent="The instrument could not start. "+String(error);
  console.error(error);
});
