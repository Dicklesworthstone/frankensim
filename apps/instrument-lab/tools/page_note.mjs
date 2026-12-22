// Record single notes from a public instrument page, with the page's own engine and settings, in silence.
//
//   node tools/page_note.mjs URL OUTDIR NOTE [NOTE ...] [--velocity 80] [--hold 3] [--tail 1.5] [--rest 2] [--pace 1]
//     [--press "Play live"]
//
// The page runs in a headless browser. Its audio context is replaced by an offline one that moves forward in short steps, so no
// sample is lost on a busy computer and nothing reaches a speaker. Notes arrive on the page's MIDI input. An engine that runs
// beside the audio clock keeps only a little sound ready, so one long step can empty it and leave silence inside a note. The
// note is then played again in shorter steps, and after that with longer waits (--pace, seconds waited per second of sound).
// Each note becomes a 48 kHz float WAV, and notes.json records the page, the browser, the SHA-256 of every program file the
// page loaded, and which of those files hold a WebAssembly engine.
import {createHash} from "node:crypto";
import {mkdirSync,writeFileSync} from "node:fs";
import {join} from "node:path";
import {parseArgs} from "node:util";
import {silenceSpeakers} from "../tests/silent-speakers.mjs";

const {values,positionals:[url,out,...notes]}=parseArgs({allowPositionals:true,options:Object.fromEntries(
  Object.entries({velocity:"80",hold:"3",tail:"1.5",rest:"2",pace:"1",press:""}).map(([k,v])=>[k,{type:"string",default:v}]))});
const {press,...times}=values,number=Object.fromEntries(Object.entries(times).map(([k,v])=>[k,Number(v)]));
const NAMES={C:0,D:2,E:4,F:5,G:7,A:9,B:11};
const midi=name=>{
  const m=/^([A-G])([#b]?)(-?\d)$/.exec(name);
  if(!m)throw Error("not a note: "+name);
  return 12*(Number(m[3])+1)+NAMES[m[1]]+({"#":1,b:-1}[m[2]]??0);
};
if(!url||!out||!notes.length)throw Error("usage: node tools/page_note.mjs URL OUTDIR NOTE [NOTE ...]");
notes.forEach(midi);

function offlinePage(pace){
  const STEP=4096;
  let stride=STEP;
  const port=Object.assign(new EventTarget(),{id:"keys",name:"Keys",manufacturer:"",type:"input",version:"1",
    state:"connected",connection:"closed",async open(){this.connection="open";return this},async close(){return this}});
  const access=Object.assign(new EventTarget(),{inputs:new Map([["keys",port]]),outputs:new Map(),sysexEnabled:false});
  port.listening=()=>port.heard||!!port.onmidimessage;
  const listen=port.addEventListener;
  port.addEventListener=function(type,...rest){
    if(type==="midimessage")this.heard=true;
    return listen.call(this,type,...rest);
  };
  Object.defineProperty(navigator,"requestMIDIAccess",{configurable:true,value:async()=>access});
  const query=navigator.permissions.query.bind(navigator.permissions);
  navigator.permissions.query=d=>d.name==="midi"?Promise.resolve(Object.assign(new EventTarget(),{state:"granted"})):query(d);
  const send=(...bytes)=>{
    const event=Object.assign(new Event("midimessage"),{data:Uint8Array.from(bytes)});
    port.onmidimessage?.(event);
    port.dispatchEvent(event);
  };
  const contexts=[],connect=AudioNode.prototype.connect,disconnect=AudioNode.prototype.disconnect;
  const target=node=>node instanceof AudioDestinationNode&&node.context.tap||node;
  AudioNode.prototype.connect=function(node,...rest){
    connect.call(this,target(node),...rest);
    return node;
  };
  AudioNode.prototype.disconnect=function(node,...rest){
    return node===undefined?disconnect.call(this):disconnect.call(this,target(node),...rest);
  };
  const pause=OfflineAudioContext.prototype.suspend,go=OfflineAudioContext.prototype.resume;
  window.AudioContext=function(options){
    const rate=options?.sampleRate??48000,c=new OfflineAudioContext(2,600*rate,rate);
    const tap=c.createGain(),split=c.createChannelSplitter(2),ears=[0,1].map(()=>new AnalyserNode(c,{fftSize:STEP}));
    tap.channelCount=2;tap.channelCountMode="explicit";
    connect.call(tap,c.destination);
    connect.call(tap,split);
    ears.forEach((e,i)=>{connect.call(split,e,i);connect.call(e,c.destination)});
    let state="suspended";
    const turn=next=>{if(state!==next){state=next;const e=new Event("statechange");c.dispatchEvent(e)}};
    Object.defineProperties(c,{tap:{value:tap},state:{get:()=>state},baseLatency:{value:0},outputLatency:{value:0}});
    c.blocks=[];
    c.resume=async()=>turn("running");
    c.suspend=async()=>turn("suspended");
    c.close=async()=>turn("closed");
    c.getOutputTimestamp=()=>({contextTime:c.currentTime,performanceTime:performance.now()});
    const arm=frame=>pause.call(c,frame/rate).then(async()=>{
      if(frame%STEP===0)c.blocks.push(ears.map(e=>{const x=new Float32Array(STEP);e.getFloatTimeDomainData(x);return x}));
      arm(frame+stride);
      await new Promise(r=>setTimeout(r,1000*pace*stride/rate));
      while(state==="suspended")await new Promise(r=>setTimeout(r,20));
      if(state==="running")go.call(c);
    });
    arm(stride);
    setTimeout(()=>{turn("running");c.startRendering().catch(()=>{})});
    contexts.push(c);
    return c;
  };
  const live=()=>contexts.findLast(c=>c.state!=="closed");
  const peak=blocks=>{let m=0;for(const b of blocks)for(const x of b)for(const v of x)m=Math.max(m,Math.abs(v));return m};
  const clock=async(blocks,done=()=>false)=>{
    const c=live(),end=c.blocks.length+blocks,limit=performance.now()+60000+blocks*STEP/48000*1000*20*pace;
    while(c.blocks.length<end&&!done(c)){
      if(performance.now()>limit)throw Error("the page's audio clock stopped");
      await new Promise(r=>setTimeout(r,20));
    }
  };
  const seconds=s=>Math.ceil(s*48000/STEP);
  // Samples of exact silence, in runs of 64 or more, between the first sound and the key's release.
  const missing=blocks=>{
    let started=false,run=0,lost=0;
    for(const [left,right] of blocks)for(let i=0;i<STEP;i++){
      if(left[i]||right[i]){if(run>=64)lost+=run;started=true;run=0}
      else if(started)run++;
    }
    return lost+(run>=64?run:0);
  };
  window.pageNote={
    gentler(){if(stride>256)stride/=4;else pace*=2;return {stride,pace}},
    listening:()=>port.listening(),
    // The first notes start the engine, which may take a while to load. They are not recorded.
    async start(key,velocity){
      send(0x90,key,velocity);
      for(let t=0;!live()&&t<100;t++)await new Promise(r=>setTimeout(r,20));
      const from=live()?.blocks.length;
      if(live())await clock(seconds(3),c=>c.blocks.length>from&&peak(c.blocks.slice(-1))>1e-4);
      const sounded=!!live()&&peak(live().blocks.slice(from))>1e-4;
      send(0x80,key,0);
      if(live())await clock(seconds(1));
      return sounded;
    },
    async note(key,velocity,hold,tail,rest){
      await clock(seconds(rest));
      const c=live(),from=c.blocks.length;
      send(0x90,key,velocity);
      await clock(seconds(hold));
      const lost=missing(c.blocks.slice(from));
      send(0x80,key,0);
      await clock(seconds(tail));
      if(lost)return {lost};
      const blocks=c.blocks.slice(from),pcm=new Float32Array(2*STEP*blocks.length);
      blocks.forEach((b,n)=>b.forEach((x,ch)=>x.forEach((v,i)=>{pcm[2*(n*STEP+i)+ch]=v})));
      let text="";
      const bytes=new Uint8Array(pcm.buffer);
      for(let i=0;i<bytes.length;i+=32768)text+=String.fromCharCode(...bytes.subarray(i,i+32768));
      return {rate:c.sampleRate,peak:peak(blocks),before:peak(c.blocks.slice(from-1,from)),pcm:btoa(text)};
    },
  };
}

const wav=(pcm,rate)=>{
  const head=Buffer.alloc(44);
  head.write("RIFF",0);head.writeUInt32LE(36+pcm.length,4);head.write("WAVEfmt ",8);head.writeUInt32LE(16,16);
  head.writeUInt16LE(3,20);head.writeUInt16LE(2,22);head.writeUInt32LE(rate,24);head.writeUInt32LE(rate*8,28);
  head.writeUInt16LE(8,32);head.writeUInt16LE(32,34);head.write("data",36);head.writeUInt32LE(pcm.length,40);
  return Buffer.concat([head,pcm]);
};
const sha=bytes=>createHash("sha256").update(bytes).digest("hex");

const playwright=await import(process.env.PLAYWRIGHT_MODULE||"playwright");
const browser=await (playwright.chromium??playwright.default.chromium).launch({channel:"chromium",args:["--mute-audio"]});
try{
  const context=await browser.newContext({viewport:{width:1280,height:900},
    userAgent:"Mozilla/5.0 Chrome/"+browser.version()+" frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const page=await context.newPage(),files={},engines={},reading=[],errors=[];
  page.on("crash",()=>errors.push("the page crashed"));
  page.on("response",r=>{
    if(!r.ok()||!["document","script","fetch","xhr","other"].includes(r.request().resourceType()))return;
    const path=new URL(r.url()).pathname;
    reading.push(r.body().then(b=>{
      const engine=b.subarray(0,4).equals(Buffer.from("\0asm"))||b.includes("AGFzbQEAAAAB"); // as a file, or as base64 text
      if(engine)engines[path]=sha(b);
      if(engine||/\.(js|mjs)$/.test(path))files[path]=sha(b);
    },()=>{}));
  });
  page.on("pageerror",e=>errors.push(String(e)));
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(offlinePage,number.pace);
  await page.goto(url,{waitUntil:"load"});
  await page.waitForLoadState("networkidle",{timeout:20000}).catch(()=>{}); // a button may do nothing until its data has arrived
  await page.keyboard.press("Shift"); // counts as the visitor's first action, which browsers want before a page makes sound
  if(press)await page.getByRole("button",{name:press,exact:true}).click();
  for(let i=0;i<60&&!await page.evaluate(()=>pageNote.listening());i++){
    const connect=page.getByRole("button",{name:/midi|keyboard/i}).first();
    if(i%10===5&&await connect.isVisible())await connect.click();
    await page.waitForTimeout(500);
  }
  if(!await page.evaluate(()=>pageNote.listening()))throw Error("the page did not open its MIDI input");
  for(let i=0;!await page.evaluate(([k,v])=>pageNote.start(k,v),[midi(notes[0]),number.velocity]);i++){
    if(i===12)throw Error("the page made no sound; page errors: "+(errors.join("; ")||"none"));
    const sound=page.getByRole("button",{name:/(enable|start|resume|retry).*(sound|audio|midi)/i}).and(page.locator(":visible")).first();
    if(await sound.count())await sound.click({timeout:5000}).catch(()=>{});
  }
  mkdirSync(out,{recursive:true});
  const rows=[];
  for(const note of notes){
    let r;
    while((r=await page.evaluate(a=>pageNote.note(...a),[midi(note),number.velocity,number.hold,number.tail,number.rest])).lost){
      if(number.pace>=32)throw Error(note+": the page's engine cannot keep up; "+r.lost+" samples are missing");
      Object.assign(number,await page.evaluate(()=>pageNote.gentler()));
      console.log(note,r.lost,"samples missing; playing it again in steps of",number.stride,"at pace",number.pace);
    }
    if(r.peak<1e-5){
      rows.push({note,silent:true});
      console.log(note,"no sound: the page does not play this note");
      continue;
    }
    const bytes=wav(Buffer.from(r.pcm,"base64"),r.rate),file=join(out,note.replace("#","s")+".wav");
    writeFileSync(file,bytes);
    rows.push({note,velocity:number.velocity,hold_s:number.hold,step:number.stride??4096,pace:number.pace,file,sha256:sha(bytes),peak:r.peak,peak_before:r.before});
    console.log(note,"peak",r.peak.toFixed(4),"before",r.before.toFixed(5));
  }
  await Promise.all(reading);
  writeFileSync(join(out,"notes.json"),JSON.stringify({page:page.url(),recorded_utc:new Date().toISOString().slice(0,19)+"Z",
    browser:"Chromium "+browser.version(),engines:Object.fromEntries(Object.entries(engines).sort()),
    programs:Object.fromEntries(Object.entries(files).sort()),page_errors:errors,notes:rows},null,1)+"\n");
}finally{
  await browser.close();
}
