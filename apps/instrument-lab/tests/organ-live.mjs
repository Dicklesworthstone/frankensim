// node tests/organ-live.mjs OUTPUT_PARENT chromium|webkit OUTPUT_PREFIX [public URL]
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {writeFileSync} from "node:fs";
import {preview} from "vite";
import {silenceSpeakers} from "./silent-speakers.mjs";
const [outDir,engine,prefix,url]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const phone=engine==="webkit";
const server=url?null:await preview({configFile:false,publicDir:false,logLevel:"error",
  build:{outDir},preview:{host:"127.0.0.1",port:0,open:false}});
let browser;
try{
  browser=await pw[engine].launch({headless:true,executablePath:phone?process.env.WEBKIT_BIN:process.env.CHROME_BIN,
    args:phone?[]:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal","--renderer-process-limit=1"]});
  const page=await browser.newPage({viewport:phone?{width:390,height:844}:{width:1320,height:910},
    hasTouch:true,userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const errors=[],downloads=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",req=>downloads.push(req.url()));
  page.on("response",r=>{if(r.status()>=400)console.log(r.status(),new URL(r.url()).pathname);});
  page.on("console",m=>{if(["error","warning"].includes(m.type()))console.log(m.text().slice(0,190));});
  // WebKit has no --mute-audio: keep the speakers silent before the page or the taps below connect.
  await page.addInitScript(silenceSpeakers);
  // Record the real post-room left channel. Silence only the test sink.
  // Collect on the audio thread so screenshots cannot interrupt the capture.
  await page.addInitScript(()=>{
    window.coverage=new Set();
    const text=CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText=function(label,...args){
      if(typeof label==="string"&&label.includes("′ · "))window.pipeLabel=label;
      return text.call(this,label,...args);
    };
    if(window.GPUDevice){
      const make=GPUDevice.prototype.createTexture;
      GPUDevice.prototype.createTexture=function(desc){
        const tex=make.call(this,desc);
        if(tex.width>=300&&tex.height>=200)coverage.add(tex.format+"×"+tex.sampleCount);
        return tex;
      };
    }
    const add=Worklet.prototype.addModule,connect=AudioNode.prototype.connect;
    const tap=new Blob([`class Probe extends AudioWorkletProcessor{
      process(inputs){
        const x=inputs[0][0];
        if(x)this.port.postMessage(x);
        return true;
      }
    }
    registerProcessor("probe",Probe)`],{type:"text/javascript"});
    Worklet.prototype.addModule=async function(...args){
      await add.call(this,URL.createObjectURL(tap));
      return add.apply(this,args);
    };
    window.samples=[];
    window.dry=[];
    window.AudioWorkletNode=class extends AudioWorkletNode{
      constructor(...args){
        super(...args);
        if(args[1]==="organ-bank"){
          window.bank=args[2].processorOptions;
          this.port.addEventListener("message",e=>{
            window.report=e.data;
            window.tapFlow?.push(e.data.flow);
          });
        }
      }
    };
    AudioNode.prototype.connect=function(target,...args){
      if(target instanceof ConvolverNode && this instanceof AudioWorkletNode){
        const probe=new AudioWorkletNode(this.context,"probe");
        probe.port.onmessage=({data})=>{if(dry.length||data.some(Boolean))dry.push(...data);};
        connect.call(this,probe);
        connect.call(probe,this.context.destination);
        window.probe=probe;
      }
      if(target===this.context.destination && this instanceof ConvolverNode){
        const rec=new AudioWorkletNode(this.context,"probe");
        rec.port.onmessage=({data})=>{if(samples.length<48000*25)samples.push(...data);};
        connect.call(rec,target);
        window.rec=rec;
        return connect.call(this,rec);
      }
      return connect.call(this,target,...args);
    };
  });
  // One MIDI keyboard whose permission the browser reports as already granted,
  // so the console connects at load without a click, as for a returning player.
  await page.addInitScript(()=>{
    const input=Object.assign(new EventTarget(),{id:"k1",name:"Test keyboard",state:"connected",
      connection:"closed",async open(){this.connection="open";return this;}});
    const access=Object.assign(new EventTarget(),{inputs:new Map([[input.id,input]]),outputs:new Map()});
    navigator.requestMIDIAccess=async()=>access;
    const permissions=navigator.permissions,query=permissions?.query.bind(permissions);
    Object.defineProperty(navigator,"permissions",{configurable:true,value:{query:d=>d?.name==="midi"
      ?Promise.resolve({state:"granted"}):query?query(d):Promise.reject(new TypeError("unsupported"))}});
    window.midiSend=data=>{
      const e=new Event("midimessage");
      Object.defineProperty(e,"data",{value:new Uint8Array(data)});
      input.dispatchEvent(e);
    };
    window.midiUnplug=()=>{input.state="disconnected";access.dispatchEvent(new Event("statechange"));};
  });
  page.setDefaultTimeout(30000);
  await page.goto(url||"http://127.0.0.1:"+server.httpServer.address().port+"/organ/play/");
  await page.waitForSelector("#board button:enabled");
  await page.waitForSelector('#organ[data-ready="organ"]');
  const shot=s=>page.screenshot({path:prefix+s+".png"});
  const held=()=>page.locator('#board [aria-pressed="true"]').count();
  const down=async chars=>{for(const c of chars)await page.keyboard.down(c);};
  const up=async chars=>{for(const c of chars)await page.keyboard.up(c);};
  console.log(await page.textContent("#renderer"));
  const targets=await page.evaluate(()=>[...coverage]);
  console.log("Render targets",targets.join(", "));
  if((await page.textContent("#renderer")).includes("WebGPU")){
    // G3. A colour resolve alone cannot prevent depth fighting on close metalwork.
    assert.ok(targets.includes("rgba16float×4"));
    assert.ok(targets.includes("depth32float×4"));
  }
  await page.keyboard.press("2");
  assert.equal(await page.innerText("#status"),"Try A + Z C B");
  assert.match(await page.innerText("#playHelp"),/Hold A for bass and play Z C B above it/);
  assert.match(await page.innerText("#windHelp"),/Hold Z and add a low A/);
  await page.keyboard.press("1");
  assert.equal(await page.innerText("#status"),"Try Z + A D G");
  // G5. The first key opens two real pipes. Keep the browser tap live
  // through a stop change to detect restarts of the foundation pipe.
  await down("a");
  await page.waitForFunction(()=>dry.length>=24000);
  assert.deepEqual(await page.evaluate(()=>[report.probes.length,report.probes.buffer.byteLength]),
    [60*18,60*18*4],"only the 60 pipe snapshots cross the audio port");
  await page.keyboard.press("3");
  assert.equal(await page.getAttribute("#treble","aria-pressed"),"false");
  await page.waitForFunction(()=>dry.length>=48000);
  assert.ok(await page.evaluate(()=>dry.slice(39000,48000).some(v=>Math.abs(v)>.001)),
    "foundation fell silent while retiring the 2′");
  // G5. Verify the first 500 ms of C4 against an independent instance
  // of the same binary. Only the fixed 2 Pa full scale precedes the room.
  assert.equal(await page.evaluate(()=>{
    probe.port.onmessage=null;
    const e=new WebAssembly.Instance(bank.module).exports;
    if(bank.pipes.length!==60)throw Error("Expected four ranks");
    for(const [i,id] of [188,572].entries()){
      const [key,card]=bank.pipes[i*30];
      new Float64Array(e.memory.buffer,e.buffer(0),13).set(card);
      if(id!==key||!e.add_pipe(id))throw Error("Expected C4 and its 2′");
      e.press(i,true);
    }
    const y=new Float32Array(e.memory.buffer,e.buffer(1),128);
    // The probe discards entire silent quanta while waiting for the key,
    // including any whole blocks of flight time to the microphone.
    for(let j=0,skipped=0;j<24000;){
      if(!e.render(128))throw Error("Invalid reference pressure");
      if(!j&&!y.some(Boolean)&&skipped++<4)continue;
      for(let i=0;i<128&&j+i<24000;i++)if(dry[j+i]!==y[i]/2)return j+i;
      j+=128;
    }
    return -1;
  }),-1,"first differing pressure sample");
  console.log("C4 with 2′ matched 24000 dry solver samples");
  assert.equal(await held(),1);
  await page.keyboard.press("3");
  await down("dg");
  await page.waitForFunction(()=>parseFloat(document.querySelector("#rms").textContent)>10);
  assert.equal(await held(),3);
  await shot("chord");
  // Inspect C2 outside the playable compass. Releasing either an unrelated
  // key or the one under the probe must leave the picked mouth in view.
  let picked;
  if(!phone){
    const box=await page.locator("#organ").boundingBox();
    await page.mouse.click(box.x+box.width*.5,box.y+box.height*.34);
    await page.waitForSelector('#organ[data-framing^="-"]');
    await page.waitForFunction(()=>window.pipeLabel==="Pedal 8′ · C2");
    picked=await page.getAttribute("#organ","data-framing");
    assert.equal(await page.innerText("#probe"),"G4");
    await up("a");
    assert.equal(await page.getAttribute("#organ","data-framing"),picked);
    await up("g");
    assert.equal(await page.innerText("#probe"),"E4");
    assert.equal(await page.getAttribute("#organ","data-framing"),picked);
    await page.click("#whole");
    await down("ag");
  }
  await page.click("#keys");
  await page.waitForSelector('#organ[data-ready="keys"]');
  await shot("keys");
  await page.click("#field");
  await page.waitForSelector('#organ[data-ready="organ"][data-framing="2"]');
  assert.equal(await held(),3);
  assert.equal(await page.getAttribute("#field","aria-pressed"),"true");
  await shot("pressure");
  await page.click("#field");
  await page.waitForFunction(()=>samples.length>48000);
  await up("adg");
  await page.keyboard.press("2");
  assert.equal(await page.innerText("#probe"),"G4","remapping lost the last release");
  await page.keyboard.press("1");
  for(const c of "asdfghjk"){await down(c);await page.waitForTimeout(155);await up(c);}
  await page.click("#shared");
  assert.equal(await page.getAttribute("#shared","aria-pressed"),"true");
  await page.keyboard.press("2");
  await down("a");await page.keyboard.press("1");await down("dgh");
  await page.waitForFunction(()=>parseFloat(document.querySelector("#draw").textContent)>0.1 &&
    parseFloat(document.querySelector("#chest").textContent.split(" ")[1])<240);
  await page.waitForTimeout(260);
  await shot("wind");
  console.log("Shared wind",await page.innerText("#chest"),await page.innerText("#draw"));
  // Reset synchronously even if both switches precede the next report.
  assert.equal(await page.evaluate(()=>{
    const toggle=document.getElementById("shared");
    toggle.click();toggle.click();
    return document.getElementById("chest").textContent;
  }),"Min 240.0 Pa");
  await page.waitForTimeout(340);
  await page.click("#lip");
  await page.waitForSelector('#organ[data-framing^="-"][data-ready="organ"]');
  await shot("lip");
  await page.click("#shared");
  await page.waitForFunction(()=>document.querySelector("#chest").textContent==="240 Pa");
  assert.equal(await held(),3); // the fourth key is on the other manual
  assert.ok(parseFloat(await page.innerText("#rms"))>1);
  await up("adgh");
  // The trunk keeps ringing after the last pipe parks. The band must
  // continue to follow the measured extrema without more 3D snapshots.
  await page.click("#shared");
  await page.waitForTimeout(1350);
  await page.waitForFunction(()=>window.report?.shared&&!report.probes);
  const tail=await page.getAttribute("#swing","d");
  await page.waitForFunction(d=>document.querySelector("#swing").getAttribute("d")!==d,tail);
  assert.equal(await page.innerText("#rms"),"0.0 Pa RMS");
  await page.click("#shared");
  const data=await page.evaluate(()=>{
    const pcm=new Int16Array(samples.map(v=>Math.max(-32768,Math.min(32767,32768*v))));
    const bytes=new Uint8Array(pcm.buffer);
    let raw="";
    for(let j=0;j<bytes.length;j+=16000)raw+=String.fromCharCode(...bytes.subarray(j,j+16000));
    return {pcm:btoa(raw),peak:samples.reduce((p,v)=>Math.max(p,Math.abs(v)),0),
      scroll:document.documentElement.scrollWidth-innerWidth};
  });
  const pcm=Buffer.from(data.pcm,"base64");
  writeFileSync(prefix+".raw",pcm);
  assert.equal(data.scroll,0);
  assert.ok(data.peak>.01 && data.peak<1);
  console.log(pcm.length/2,"samples, peak",data.peak);
  assert.ok(!downloads.some(u=>/\.(flac|bin|wav)|take\.json/.test(u)));
  const rect=await page.locator("#board").boundingBox();
  const foot=await page.locator("#pedals").boundingBox();
  if(phone)assert.ok(foot.y+foot.height<=page.viewportSize().height,"pedals below fold");
  const x=i=>rect.x+(i+.5)*rect.width/9,y=rect.y+.8*rect.height;
  await down("a");await page.mouse.move(x(0),y);await page.mouse.down();
  await up("a");assert.equal(await held(),1);
  await page.mouse.move(x(2),y);
  assert.equal(await page.locator('#board [aria-pressed="true"] span').textContent(),"E4");
  await page.mouse.up();assert.equal(await held(),0);
  // Releasing the playing button while another stays down can arrive as
  // pointermove. A secondary-only drag must neither sustain nor play notes.
  const canvas=await page.locator("#organ").boundingBox();
  for(const button of ["right","middle"]){
    // WebKit keeps the camera's pointer capture through a partial release.
    // A fresh primary press over the manual must reach the key below it.
    await page.mouse.move(canvas.x+canvas.width/2,canvas.y+canvas.height/2);
    await page.mouse.down();
    await page.mouse.move(canvas.x+canvas.width/2+12,canvas.y+canvas.height/2);
    await page.mouse.down({button});
    await page.mouse.up();
    await page.mouse.move(x(0),y);
    assert.equal(await held(),0);
    await page.mouse.down();
    assert.equal(await page.innerText("#notes"),"C4",`camera kept capture with ${button} held`);
    await page.mouse.up({button});
    await page.mouse.up();
    assert.equal(await held(),0);
    await page.mouse.down();
    await page.mouse.down({button});
    assert.equal(await held(),1);
    await page.waitForFunction(()=>parseFloat(document.querySelector("#draw").textContent)>0.1);
    await page.mouse.up();
    assert.equal(await held(),0,`C4 stuck with ${button} held`);
    await page.mouse.move(x(2),y);
    assert.equal(await held(),0,`${button} drag played E4`);
    await page.waitForFunction(()=>document.querySelector("#draw").textContent==="0.00 L/s");
    // A fresh primary press is also a pointermove in this state.
    await page.mouse.down();
    assert.equal(await page.innerText("#notes"),"E4");
    await page.waitForFunction(()=>parseFloat(document.querySelector("#draw").textContent)>0.1);
    await page.mouse.up({button});
    assert.equal(await held(),1);
    await page.mouse.up();
    assert.equal(await held(),0);
  }
  await page.waitForTimeout(1600);
  await page.evaluate(()=>{samples.length=0;});
  await page.touchscreen.tap(x(1),y);assert.equal(await held(),0);
  await page.waitForFunction(()=>samples.some(v=>Math.abs(v)>.001));
  await down("wety");
  assert.equal((await page.locator("#board").boundingBox()).y,rect.y);
  await up("wety");
  const bass=()=>page.locator('#pedals [aria-pressed="true"]').count();
  await down("zadgkh");assert.equal(await held(),4);assert.equal(await bass(),1);
  assert.equal(await page.innerText("#notes"),"C3 · C4 · E4 · G4 · C5");
  await page.keyboard.press("4");
  assert.equal(await page.getAttribute("#flute","aria-pressed"),"false");
  await page.keyboard.press("Escape");assert.equal(await held(),0);assert.equal(await bass(),0);
  await up("zadgkh");
  await page.click("#flute");
  await down("z");
  await page.keyboard.press("2");
  await down("as");await up("z");assert.equal(await bass(),2);
  await page.keyboard.press("1");await up("as");assert.equal(await bass(),0);
  await page.mouse.move(x(0),y);await page.mouse.down();
  await page.mouse.move(x(1),foot.y+.8*foot.height);
  assert.equal(await held(),0);assert.equal(await bass(),1);
  await page.mouse.up();assert.equal(await bass(),0);
  // G3. A third finger can change a stop or release a touch chord.
  // A single touchscreen.tap() never exercises a non-primary contact.
  if(engine==="chromium"){
    const cdp=await page.context().newCDPSession(page);
    const touch=(type,...touchPoints)=>cdp.send("Input.dispatchTouchEvent",{type,touchPoints});
    const chord=[{id:1,x:x(0),y},{id:2,x:x(2),y}];
    const control=async selector=>{
      const box=await page.locator(selector).boundingBox();
      return {id:3,x:box.x+box.width/2,y:box.y+box.height/2};
    };
    const stop=await control("#treble"),release=await control("#release");
    await touch("touchStart",...chord);
    assert.equal(await page.innerText("#notes"),"C4 · E4");
    const tap=async finger=>{
      await touch("touchStart",...chord,finger);
      await touch("touchEnd",finger);
    };
    await tap(stop);
    assert.equal(await page.getAttribute("#treble","aria-pressed"),"false");
    await tap(stop);
    assert.equal(await page.getAttribute("#treble","aria-pressed"),"true");
    assert.equal(await held(),2);
    // The porcelain 2′ knob must stay under the fingertip even if a
    // different finger slides from C4 to G4. Two canvas touches orbit.
    await tap(await control("#keys"));
    await page.waitForSelector('#organ[data-ready="keys"]');
    const box=await page.locator("#organ").boundingBox();
    const knob={id:3,x:box.x+.324*box.width,y:box.y+.19*box.height};
    const other={id:4,x:box.x+.6*box.width,y:box.y+.5*box.height};
    await touch("touchStart",...chord,knob);
    await touch("touchStart",...chord,knob,other);
    await touch("touchEnd",other);
    await touch("touchEnd",knob);
    assert.equal(await page.getAttribute("#treble","aria-pressed"),"true");
    await touch("touchStart",...chord,knob);
    chord[0].x=x(4);
    await touch("touchMove",...chord,knob);
    await touch("touchEnd",knob);
    assert.equal(await page.getAttribute("#treble","aria-pressed"),"false");
    assert.equal(await page.innerText("#notes"),"E4 · G4");
    await tap(stop);
    // Two mouse buttons share one pointer. Neither release order should
    // count as a tap on the stop, even if the mouse never moves.
    await page.mouse.move(knob.x,knob.y);
    for(const button of ["right","middle"]){
      for(const last of [button,"left"]){
        await page.mouse.down();
        await page.mouse.down({button});
        await page.mouse.up({button:last==="left"?button:"left"});
        await page.mouse.up({button:last});
        assert.equal(await page.getAttribute("#treble","aria-pressed"),"true",
          `stop changed on ${last} release`);
      }
    }
    // Keep simultaneous mouse and touch input separate. Neither release
    // order may throw or turn the overlap into a stop change.
    await page.mouse.move(other.x,other.y);
    await page.mouse.down();
    await touch("touchStart",...chord,knob);
    await page.mouse.up();
    await touch("touchEnd",knob);
    await touch("touchStart",...chord,knob);
    await page.mouse.down();
    await touch("touchEnd",knob);
    await page.mouse.up();
    assert.deepEqual(errors,[]);
    assert.equal(await page.getAttribute("#treble","aria-pressed"),"true");
    // Losing capture ends a drag even if the mouse button stays down.
    await page.locator("#organ").evaluate(canvas=>{
      canvas.addEventListener("gotpointercapture",e=>canvas.releasePointerCapture(e.pointerId),{once:true});
    });
    await page.mouse.down();
    await page.mouse.move(other.x+1,other.y);
    await page.mouse.move(other.x+2,other.y);
    await tap(knob);
    await page.mouse.up();
    assert.deepEqual(errors,[]);
    assert.equal(await page.getAttribute("#treble","aria-pressed"),"false");
    assert.equal(await page.innerText("#notes"),"E4 · G4");
    await tap(stop);
    // A contact that began on the console cannot select a pipe in the
    // pressure view opened by a different finger.
    const field=await control("#field");
    const pipe={id:4,x:box.x+box.width*.5+4,y:box.y+box.height*.34};
    await touch("touchStart",...chord,pipe);
    await touch("touchStart",...chord,pipe,field);
    await touch("touchEnd",field);
    await page.waitForSelector('#organ[data-ready="organ"][data-framing="2"]');
    await touch("touchEnd",pipe);
    assert.equal(await page.getAttribute("#organ","data-framing"),"2");
    await tap(field);
    // The first contact is on C2. Four pixels of jitter end on its neighbour.
    const shifted={...pipe,x:pipe.x+4};
    await touch("touchStart",...chord,pipe);
    await touch("touchMove",...chord,shifted);
    await touch("touchEnd",shifted);
    assert.equal(await page.getAttribute("#organ","data-framing"),picked);
    assert.equal(await page.innerText("#notes"),"E4 · G4");
    await tap(await control("#whole"));
    await tap(release);
    assert.equal(await held(),0);
    await touch("touchEnd");
    // The control can land first and lift either before or after the keys.
    await touch("touchStart",release);
    await touch("touchStart",release,...chord);
    assert.equal(await held(),2);
    await touch("touchEnd",release);
    assert.equal(await held(),0);
    await touch("touchEnd");
    await touch("touchStart",stop);
    await touch("touchStart",stop,...chord);
    for(const key of chord)await touch("touchEnd",key);
    await touch("touchEnd",stop);
    assert.equal(await page.getAttribute("#treble","aria-pressed"),"false");
    await page.touchscreen.tap(stop.x,stop.y);
    assert.equal(await page.getAttribute("#treble","aria-pressed"),"true");
    await cdp.detach();
  }
  const c4=page.locator("#board button").first();
  // A camera change moves focus inside the page. Only key-up should
  // release this pipe. Repeating Enter must not flip the new control.
  for(const key of ["Space","Enter","NumpadEnter"]){
    await c4.focus();
    await page.keyboard.down(key);
    await page.click("#field");
    await page.keyboard.down(key);
    assert.equal(await c4.getAttribute("aria-pressed"),"true");
    await page.waitForFunction(()=>parseFloat(document.querySelector("#rms").textContent)>1);
    await page.keyboard.up(key);
    assert.equal(await held(),0);
    assert.equal(await page.getAttribute("#field","aria-pressed"),"true");
    await page.click("#field");
  }
  // A cancelled or refused note must still consume its key's repeats.
  // A fresh press on the same stop should then work normally.
  const treble=page.locator("#treble");
  for(const key of ["Space","Enter","NumpadEnter"]){
    if(key==="NumpadEnter")await down("sdfgh");
    await c4.focus();
    await page.keyboard.down(key);
    if(key==="Space")await page.click("#release");
    if(key==="Enter")await page.keyboard.press("Escape");
    assert.equal(await c4.getAttribute("aria-pressed"),"false");
    assert.equal(await held(),key==="NumpadEnter"?5:0);
    await treble.focus();
    await page.keyboard.down(key);
    await page.keyboard.up(key);
    assert.equal(await treble.getAttribute("aria-pressed"),"true");
    // A new physical press activates the stop exactly once, even if held.
    await page.keyboard.down(key);
    await page.keyboard.down(key);
    await page.keyboard.up(key);
    assert.equal(await treble.getAttribute("aria-pressed"),"false");
    await page.keyboard.press(key);
    if(key==="NumpadEnter")await up("sdfgh");
  }
  // A second accessible activation owns its full tap after Release all.
  assert.equal(await c4.evaluate(async key=>{
    const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    key.click();await wait(250);
    document.querySelector("#release").click();
    key.click();await wait(300);
    return key.getAttribute("aria-pressed");
  }),"true");
  // G3. Repeat before the tap expires. The air supply must fall and
  // recover, unless a separate physical contact still holds this note.
  const repeat=async()=>{
    await c4.evaluate(key=>{window.tapFlow=[];key.click();});
    await page.waitForFunction(()=>tapFlow.length>=6);
    return page.evaluate(()=>{
      const flow=window.tapFlow;
      delete window.tapFlow;
      return Math.min(...flow)/flow.at(-1);
    });
  };
  assert.ok(await repeat()<.90,"two taps merged into one continuous note");
  await down("a");
  assert.ok(await repeat()>.99,"button repeat interrupted the physical key");
  await up("a");
  await page.waitForSelector('#board [aria-pressed="true"]',{state:"detached"});
  // G2. The highest manual key also speaks D7. Exercise the shipped
  // card and the WASM admission checks before measuring the frequency.
  const trebleHz=await page.evaluate(()=>{
    const [id,card]=bank.pipes[44];
    const e=new WebAssembly.Instance(bank.module).exports;
    const spec=new Float64Array(e.memory.buffer,e.buffer(0),13);
    if(id!==586||card[12]!==8)throw Error("Expected eight substeps at D7");
    spec.set(card);
    spec[8]=240;
    if(e.add_pipe(id))throw Error("2′ accepted the wrong supply");
    spec.set(card);
    spec[12]=2;
    if(e.add_pipe(id))throw Error("D7 accepted an unstable time step");
    spec.set(card);
    if(!e.add_pipe(id))throw Error("D7 rejected");
    e.press(0,true);
    const y=new Float32Array(e.memory.buffer,e.buffer(1),128);
    let last=0,crossings=0;
    for(let j=0;j<24000;j+=128){
      const n=Math.min(128,24000-j);
      if(!e.render(n))throw Error("Invalid D7 pressure");
      for(let i=0;i<n;i++){
        if(j+i>=12000&&last<=0&&y[i]>0)crossings++;
        last=y[i];
      }
    }
    return 4*crossings;
  });
  assert.ok(Math.abs(trebleHz-2350)<12,`D7 measured ${trebleHz} Hz`);
  // G3. A second key can disturb an existing pipe only via the supply.
  // Compare the first pipe's internal pressure, never the mixed audio.
  const coupled=await page.evaluate(()=>{
    function heldPipe(shared,second){
      const e=new WebAssembly.Instance(bank.module).exports;
      for(const [id,card] of [bank.pipes[0],bank.pipes[second??15]]){
        new Float64Array(e.memory.buffer,e.buffer(0),13).set(card);
        if(!e.add_pipe(id))throw Error("Pipe rejected");
      }
      const bore=new Float32Array(e.memory.buffer,e.buffer(2),18);
      e.shared_wind(shared);
      e.press(0,true);
      const trace=[];
      for(let j=0;j<180;j++){
        if(j===150&&second!==undefined)e.press(1,true);
        if(!e.render(128))throw Error("Invalid pressure");
        trace.push(bore[9]);
      }
      return trace;
    }
    return [[false,15],[true,15],[true,30],[true,45]].map(([shared,second])=>{
      const a=heldPipe(shared),b=heldPipe(shared,second);
      return a.findIndex((v,i)=>v!==b[i]);
    });
  });
  assert.equal(coupled[0],-1);
  assert.ok(coupled[1]>=150 && coupled[1]<155);
  assert.equal(coupled[2],-1,"2′ supply must be isolated");
  assert.ok(coupled[3]>=150 && coupled[3]<155,"4′ flute must draw from the chest");
  // Phones and tablets must fit five accidentals and the longer wind
  // readout. Measure layout independently of scrolling to the switch.
  const viewport=page.viewportSize();
  const top=()=>page.locator("#board").evaluate(e=>e.offsetTop);
  await down("wetyu");
  for(const [width,height] of [[320,568],[390,320],[740,360],[1024,768]]){
    await page.setViewportSize({width,height});
    const before=await top();
    await page.click("#shared");
    await page.waitForFunction(()=>document.querySelector("#chest").textContent.startsWith("Min "));
    assert.equal(await held(),5,`lost chord at ${width}px`);
    assert.ok(await page.isVisible('header a[href="../"]'),`missing recital link at ${width}px`);
    assert.equal(await top(),before,`keyboard moved at ${width}px`);
    assert.ok(await page.evaluate(()=>{
      const right=s=>document.querySelector(s).getBoundingClientRect().right;
      const notes=document.querySelector("#notes");
      return notes.scrollWidth<=notes.clientWidth && right("#chest")<=right(".meter") &&
        right("#release")<=right("#board");
    }),`clipped console at ${width}px`);
    await page.click("#shared");
  }
  await up("wetyu");
  await page.setViewportSize(viewport);
  console.log("Testing MIDI input");
  // Connected at load with no click; one input needs no choice of device.
  assert.equal(await page.getAttribute("#liveMidi","aria-pressed"),"true");
  assert.equal(await page.innerText("#midiState"),"Connected to Test keyboard.");
  assert.equal(await page.isVisible("#midiDevice"),false);
  const midi=data=>page.evaluate(d=>midiSend(d),data);
  const pedalsHeld=()=>page.locator('#pedals [aria-pressed="true"]').count();
  // A note the manual has plays the manual; the pedal takes those below it.
  await midi([0x90,60,100]);
  await midi([0x90,48,30]);
  assert.equal(await held(),1);
  assert.equal(await pedalsHeld(),1);
  assert.equal(await page.innerText("#status"),"2 of 5 held");
  await midi([0x90,35,90]);
  assert.equal(await page.innerText("#status"),"B1 has no pipe here: C3 to D5");
  // Note off, and note on at velocity 0, both close the valve.
  await midi([0x80,60,64]);
  await midi([0x90,48,0]);
  assert.equal(await held(),0);
  assert.equal(await pedalsHeld(),0);
  // All Notes Off lifts every note this input holds.
  await midi([0x90,62,80]);
  await midi([0x90,64,80]);
  assert.equal(await held(),2);
  await midi([0xb0,123,0]);
  assert.equal(await held(),0);
  // The button disconnects and connects again.
  await page.click("#liveMidi");
  assert.equal(await page.getAttribute("#liveMidi","aria-pressed"),"false");
  await midi([0x90,67,80]);
  assert.equal(await held(),0);
  await page.click("#liveMidi");
  await page.waitForFunction(()=>document.querySelector("#midiState").textContent.startsWith("Connected"));
  // Unplugging releases its notes and waits for the same keyboard.
  await midi([0x90,67,80]);
  assert.equal(await held(),1);
  await page.evaluate(()=>midiUnplug());
  await page.waitForFunction(()=>!document.querySelector('#board [aria-pressed="true"]'));
  assert.match(await page.innerText("#midiState"),/reconnect/);
  if(!url){
    console.log("Testing audio suspension, shutdown and local asset failures");
    // Suspend the real audio clock with a chord sounding. Key releases
    // and wind switches still arrive while the worklet is stopped.
    await down("ag");
    await page.waitForFunction(()=>parseFloat(document.querySelector("#draw").textContent)>0.1);
    await page.evaluate(()=>window.rec.context.suspend());
    await page.waitForFunction(()=>document.querySelector("#status").textContent==="Audio paused");
    assert.equal(await held(),2);
    await up("ag");
    await page.click("#shared");
    assert.equal(await held(),0);
    assert.equal(await page.innerText("#status"),"Audio paused");
    assert.equal(await page.innerText("#rms"),"— Pa RMS");
    assert.equal(await page.innerText("#draw"),"— L/s");
    assert.equal(await page.innerText("#chest"),"— Pa");
    assert.equal(await page.getAttribute("#swing","d"),null);
    await down("z");
    await page.waitForFunction(()=>rec.context.state==="running" &&
      parseFloat(document.querySelector("#rms").textContent)>1 &&
      parseFloat(document.querySelector("#draw").textContent)>0.1);
    assert.equal(await page.innerText("#status"),"1 of 5 held");
    assert.equal(await page.innerText("#probe"),"C3");
    await up("z");
    await down("ag");
    await page.waitForFunction(()=>parseFloat(document.querySelector("#draw").textContent)>0.1);
    await page.evaluate(()=>window.rec.context.close());
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("unavailable"));
    assert.equal(await held(),0);
    assert.equal(await page.innerText("#draw"),"— L/s");
    assert.equal(await page.innerText("#chest"),"— Pa");
    await up("ag");
    const missing=route=>route.fulfill({status:404,body:"Missing asset"});
    const retry=page.getByRole("button",{name:"Reload console"});
    // Each failed load has the same status. Wait for a new document
    // before checking it or installing the next one-shot route.
    const reload=control=>Promise.all([page.waitForEvent("domcontentloaded"),control.click()]);
    // Hidden help can still return its full text via innerText.
    await page.setViewportSize({width:740,height:360});
    for(const fail of [route=>route.abort(),missing]){
      await page.route("**/*.wasm",fail,{times:1});
      await reload(retry);
      await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("unavailable"));
      await page.keyboard.press("2");
      assert.match(await page.innerText("#status"),/Audio unavailable/);
      assert.ok(await page.isVisible("#playHelp"));
      assert.match(await page.innerText("#playHelp"),/WebAssembly/);
      assert.equal(await page.locator("#board button:enabled").count(),0);
    }
    await page.route("**/organ-play-*.js",missing,{times:1});
    await reload(retry);
    await page.waitForSelector("#load-error");
    assert.equal(await page.locator("button:enabled").count(),0);
    await page.route("**/stage-*.js",missing,{times:1});
    await reload(page.getByRole("link",{name:"Reload console"}));
    await page.waitForSelector("#board button:enabled");
    await page.waitForFunction(()=>document.querySelector("#renderer").textContent==="3D unavailable");
    assert.equal(await page.isVisible("nav"),false);
    assert.equal(await page.isDisabled("#field"),true);
    await down("a");
    await page.waitForFunction(()=>samples.some(x=>Math.abs(x)>.001));
    await up("a");
  }
  assert.deepEqual(errors,[]);
  console.log("Keyboard, shared contact, slide, touch and release passed");
}finally{await browser?.close();await server?.close();}
