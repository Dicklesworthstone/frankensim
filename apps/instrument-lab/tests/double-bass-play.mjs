// node tests/double-bass-play.mjs URL chromium|webkit
import {createRequire} from "node:module";
import assert from "node:assert/strict";
import {silenceSpeakers} from "./silent-speakers.mjs";

const [root,engine="chromium"]=process.argv.slice(2);
const url=new URL("play/",root);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH??"playwright");
const browser=await pw[engine].launch(engine==="chromium"
  ?{channel:"chromium",args:["--mute-audio","--renderer-process-limit=2","--num-raster-threads=2"]}:{});
try{
  const p=await browser.newPage({viewport:{width:1280,height:812},hasTouch:true,
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const errors=[];
  p.on("pageerror",e=>errors.push(e.message));
  p.setDefaultTimeout(25000);
  await p.addInitScript(silenceSpeakers);
  await p.addInitScript(()=>{
    const hub=new EventTarget(),inputs=hub.inputs=new Map();
    function insert(id){
      const port=new EventTarget();
      Object.assign(port,{id,name:id,state:"connected",type:"input",connection:"closed",
        async open(){port.connection="open";return port;},
        async close(){port.connection="closed";return port;}});
      inputs.set(id,port);
      hub.dispatchEvent(new Event("statechange"));
    }
    function unplug(id){
      inputs.get(id).state="disconnected";
      inputs.delete(id);
      hub.dispatchEvent(new Event("statechange"));
    }
    function send(id,...messages){
      const p=inputs.get(id);
      for(const bytes of messages){
        const msg=new Event("midimessage");
        Object.assign(msg,{data:new Uint8Array(bytes)});
        p.dispatchEvent(msg);
      }
    }
    insert("Manual");
    window.io={insert,unplug,send};
    Object.defineProperty(navigator,"requestMIDIAccess",{value:async()=>hub});
    const orig=MessagePort.prototype.postMessage;
    window.events=[];
    MessagePort.prototype.postMessage=function(g,...args){
      if(g?.type==="stroke")window.events.push(g);
      return orig.call(this,g,...args);
    };
  });
  const tap=s=>p.locator(s).click();
  const state=name=>p.waitForSelector('#state[data-state="'+name+'"]');
  const lead=name=>p.waitForFunction(n=>document.getElementById("lead")?.textContent===n,name);
  const sounding=()=>p.waitForFunction(()=>document.querySelector("#touch")?.textContent==="Hair on string");
  const send=(...packets)=>p.evaluate(a=>window.io.send("Manual",...a),packets);
  await p.goto(url.href);
  await p.waitForSelector("#notice",{state:"hidden"});
  // Interrupt startup, then keep only the still-held key on retry.
  await p.evaluate(()=>{
    const Base=window.AudioContext;
    window.AudioContext=class extends Base{
      constructor(options){
        super(options);
        window.context=this;
        const load=this.audioWorklet.addModule.bind(this.audioWorklet);
        this.audioWorklet.addModule=async(...args)=>{
          if(window.fail)throw Error("No audio module");
          if(window.park)await new Promise(r=>{window.staged=r;});
          return load(...args);
        };
      }
    };
    window.fail=true;
  });
  await tap("#start");await state("failed");
  await p.evaluate(()=>{window.fail=false;window.park=true;});
  await tap("#start");await state("loading");
  await p.waitForFunction(()=>!!window.staged);
  await p.keyboard.press("a");
  await p.keyboard.down("s");
  await p.evaluate(()=>{window.park=false;window.staged();});
  await state("ready");await lead("F1");await sounding();
  assert.deepEqual(await p.evaluate(()=>window.events.map(g=>g.key)),["29/"]);
  console.log("Recovered audio and loaded only the held stop");
  await p.keyboard.up("s");
  await tap("#panic");
  await p.locator('[data-note="28"]').focus();
  for(const key of ["Enter","NumpadEnter","Space"]){
    await p.keyboard.down(key);await p.keyboard.down(key);
    await lead("E1");
    await tap('[data-lens="fingers"]');
    await p.keyboard.down("g");await lead("B1");
    await p.keyboard.up("g");await lead("E1");
    await p.keyboard.up(key);await lead("Open strings");
    await p.locator('[data-note="28"]').focus();
  }
  await p.keyboard.down("a");
  await tap("#pair");
  await p.keyboard.down("g");await lead("B1 + E1");
  await p.keyboard.up("a");await lead("B1");
  await p.keyboard.up("g");
  await tap("#pair");
  await tap("#midi");
  await p.waitForFunction(()=>document.querySelector("#ports").textContent.includes("Manual"));
  await send([0x90,45,64],[0xe0,0,0]);await lead("G2");
  await p.evaluate(()=>window.io.insert("Second"));
  await p.waitForFunction(()=>document.querySelector("#ports").textContent.includes("Second"));
  await p.evaluate(()=>window.io.send("Second",[0x90,37,92]));
  await lead("C♯2");
  await send([0xb0,123,0]);await lead("C♯2");
  await p.evaluate(()=>window.io.unplug("Second"));await lead("Open strings");
  await send([0xb0,121,0],[0x91,45,80],[0x92,40,80],[0xb2,123,0]);await lead("A2");
  await send([0xb1,64,90],[0x81,45,34]);await lead("A2");
  await send([0xb1,64,0]);await lead("Open strings");
  await tap("#panic");
  await tap('[data-lens="full"]');
  await tap("#record");await state("ready");
  await tap("#call");await sounding();
  await p.waitForTimeout(1000);
  await tap("#record");
  await p.waitForSelector("#wav:visible");
  const capture=await p.evaluate(async()=>{
    const signal=AbortSignal.timeout(3000);
    const wav=await (await fetch(document.querySelector("#wav").href,{signal})).arrayBuffer();
    const log=await (await fetch(document.querySelector("#log").href,{signal})).json();
    const a=new Float32Array(wav,56);
    return [a.length,log.frames,log.history.some(m=>m.event.type==="call"),
      a.every(Number.isFinite),a.reduce((v,x)=>Math.max(v,Math.abs(x)),0)];
  });
  assert.equal(capture[0],capture[1]*2);
  assert(capture[2]&&capture[3]&&capture[4]>.001);
  // A controller or an OS audio interruption can suspend a live take.
  // The demonstration needs an untouched mechanism, even after resume.
  await tap("#record");await state("ready");
  await p.keyboard.down("d");await sounding();await p.keyboard.up("d");
  await p.evaluate(()=>window.context.suspend());
  await state("resume");
  assert(await p.locator("#record").isDisabled());
  await tap("#start");await state("ready");
  assert(await p.locator("#call").isDisabled());
  await tap("#record");
  await p.waitForSelector('#record[aria-pressed="false"]');
  await tap("#damp");await state("ready");await lead("Listen to the decay");
  await tap("#open");await state("ready");await lead("Listen to the decay");
  await tap("[data-take=gold]");await state("ready");
  await p.keyboard.down("s");await sounding();await p.keyboard.up("s");
  await p.setViewportSize({width:360,height:785});
  assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),360);
  await p.locator('[data-note="40"]').tap();
  await p.waitForFunction(()=>window.events.some(g=>g.key==="40/"));
  await p.keyboard.press("x");await p.keyboard.press("x");await p.keyboard.press("x");
  assert.equal(await p.locator("[data-note]").last().getAttribute("data-note"),"83");
  await tap("#start");await state("idle");
  assert.deepEqual(errors,[]);
  console.log("OK",engine,"startup, playing, cancellation, MIDI, recording, trials, gold, touch",capture);
}finally{await browser.close();}
