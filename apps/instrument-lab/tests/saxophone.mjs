// Run on a fresh Playwright page against a staged or deployed studio.
// The analyser listens upstream of the silence gate, including on WebKit.
import assert from "node:assert/strict";
import {silenceSpeakers} from "./silent-speakers.mjs";

// Run with the same WASM bytes as the browser. A separated attack on
// written F♯ after F used to stay in the lower mode around 686 Hz.
export async function exercisePalm(wasm) {
  const {Driver,packet}=await import("../src/saxophone/liveDriver.ts");
  const chart=new Map([[87,0xd7adf5],[88,0xd7adf7],[56,0]]);
  const module=await WebAssembly.compile(wasm);
  for(const stock of ["brass","gold"]){
    const wind=new WebAssembly.Instance(module).exports;
    const player=new Driver(wind,stock,chart),out=new Float32Array(packet);
    let time=0;
    for(const note of [87,88,56]){
      const next={note,velocity:.64,expression:1,pressure:0,timbre:0,bend:0,soft:0,
        modulation:0,air:1,jaw:0,vibrato:0};
      player.input({time,next,strike:true});
      let x=0,y=0,power=0;
      for(let i=0;i<120;i++){
        if(i===88)player.input({time,release:.4});
        player.render(out,false);
        if(i>=52&&i<84)for(let j=0;j<128;j++){
          const a=2*Math.PI*1318.51*(128*i+j)/48000;
          x+=out[j]*Math.cos(a);y+=out[j]*Math.sin(a);power+=out[j]**2;
        }
        time+=128/48;
      }
      if(note===88)assert(2*Math.hypot(x,y)/4096>.12,stock+" high E failed to speak");
      if(note===56)assert(Math.sqrt(power/4096)>.20,stock+" low A flat failed after the leap");
    }
    // A single tap gets time to speak. A burst of taps must not make
    // a later held note wait for all their minimum durations.
    const push=(note,blocks)=>{
      const next=note?{note,velocity:.64,expression:1,pressure:0,timbre:0,bend:0,
        soft:0,modulation:0,air:1,jaw:0,vibrato:0}:undefined;
      player.input({time,next,strike:!!note});
      for(let i=0;i<blocks;i++){player.render(out,false);time+=128/48;}
    };
    for(let i=0;i<12;i++){push(87,2);push(undefined,4);}
    push(88,2);
    assert.equal(player.note,88,"A held note arrived behind earlier tap releases");
    push(undefined,1);
    assert.equal(player.note,88,"The final tap must get time to speak");
  }
}

export async function exercise(page, url) {
  const errors = [];
  const noteError = e => errors.push(e.message);
  page.on("pageerror", noteError);
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(() => {
    const original = AudioBufferSourceNode.prototype.start;
    window.starts = [];
    AudioBufferSourceNode.prototype.start = function(...args) {
      const meter = this.context.createAnalyser();
      meter.fftSize = 2048;
      this.connect(meter);
      window.starts.push({meter, offset:args[1], rate:this.buffer.sampleRate,
        bounds:this.loop?[this.loopStart,this.loopEnd]:null});
      return original.apply(this, args);
    };
    window.level = () => {
      const a = window.starts.at(-1)?.meter;
      if (!a) return 0;
      const x = new Float32Array(a.fftSize);
      a.getFloatTimeDomainData(x);
      return Math.max(...x);
    };
  });
  await page.goto(url, {waitUntil:"domcontentloaded", timeout:30000});
  const draw = () => page.evaluate(() => new Promise(r => requestAnimationFrame(() => r())));
  async function click(id) {
    await page.locator(id).click({timeout:8000});
    await draw();
  }
  async function settle() {
    await draw();
    await page.waitForFunction(() => {
      const gap = document.querySelector("#gap").textContent;
      return !document.querySelector("#status").textContent && (gap === "Closed" || gap.endsWith("mm"));
    }, null, {timeout:20000});
  }
  const value = () => page.locator("#seek").evaluate(el => el.valueAsNumber);
  const seek = frame => page.locator("#seek").evaluate((el, i) => {
    el.valueAsNumber = i;
    el.dispatchEvent(new Event("input", {bubbles:true}));
  }, frame);
  await settle();
  assert(await page.evaluate(() => window.speakersSilenced));
  assert.equal(await page.locator("#note").textContent(), "C5");
  const first = await page.evaluate(() => performance.now());
  await seek(1041600);
  await click("#play");
  await page.waitForFunction(() => window.level() > .001);
  const start = await value();
  for (const id of ["player", "reed", "air", "spectrum", "bore", "portrait"]) {
    await click('[data-view="' + id + '"]');
    await page.waitForFunction(id => document.querySelector("main").dataset.view === id, id);
    if (id === "player") {
      const read = fragment => page.waitForFunction(needle =>
        document.querySelector("#readout").textContent.includes(needle), fragment, {timeout:20000});
      await read("contact");
      await click("#keys button:first-child");
      await read("tendon");
      await click("#inside");
      await page.locator("#angle").selectOption("mouth");
      await read("Lower lip");
      await page.locator("#angle").selectOption("chest");
      await read("mL/s");
    } else if (id === "bore") {
      for (const variable of ["flow", "power", "wall", "pressure"]) {
        await page.locator("#meter").selectOption(variable);
        await draw();
        assert.equal(await page.locator("#meter").inputValue(), variable);
      }
    } else if (id !== "portrait") {
      const layers = page.locator("#layers button");
      await layers.last().click();
      await draw();
      assert.equal(await layers.last().getAttribute("aria-pressed"), "true");
      await layers.first().click();
    }
  }
  assert((await value()) > start);
  assert.deepEqual(await page.evaluate(() => window.starts.map(x => x.rate)), [48000]);
  await click("#play");
  const paused = await value();
  await page.waitForTimeout(90);
  assert.equal(await value(), paused);
  await click("#step");
  assert.equal(await value(), paused + 1);
  await click("#stepback");
  assert.equal(await value(), paused);
  await seek(1041600);
  await page.evaluate(() => {
    for (const k of ["shut", "brass", "gold"]) document.querySelector('[data-kind="' + k + '"]').click();
  });
  await settle();
  assert.equal(await page.locator('[data-kind="gold"]').getAttribute("aria-pressed"), "true");
  assert.equal(await value(), 1041600);
  await page.locator("#seat").selectOption("keys");
  await settle();
  assert.equal(await value(), 1041600);
  await click("#loop");
  await click("#loop");
  await click("#play");
  await page.waitForFunction(() => window.starts.length > 1 && window.level() > .001);
  await click("#play");
  assert.equal(await page.locator("#loop span").textContent(), "Figure");
  await click("#restart");
  assert.equal(await page.locator("#loop").getAttribute("aria-pressed"), "false");
  await click("[data-view=air]");
  await click("#layers button:last-child");
  const intakes = [];
  for (let i = 0; i < 6; i++) {
    await click("#inspect");
    intakes.push(await value());
  }
  assert.equal(intakes[0], intakes[5]);
  assert.equal(new Set(intakes).size, 5);
  await click("[data-view=portrait]");
  await click("#restart");
  await page.locator("#rate").selectOption("1");
  await settle();
  const frame=page.locator("#frame"),slit=page.locator("#readout");
  await frame.selectOption("tip");
  await draw();
  assert.match(await slit.textContent(),/6\.000 mm² · 10\.00 mm open/);
  await click("#inspect");
  const closing=await value();
  assert(closing>0&&closing<48000);
  assert.equal(await frame.inputValue(),"tip");
  assert.equal(await page.locator("#rate").inputValue(),".0025");
  // The centre has just closed. The high side is still passing air.
  const width=async()=>parseFloat((await slit.textContent()).split(" · ")[1]);
  assert((await width())>0&&(await width())<=5);
  await click("#stepback");
  assert((await width())>=5);
  await click("#step");
  assert.equal(await value(),closing);
  await click("#home");
  assert(!(await slit.isVisible()));
  await click("#restart");
  await click("#inspect");
  assert.equal(await page.locator("#rate").inputValue(), ".0025");
  const contact = await value();
  assert(contact > 0 && contact < 48000);
  await click("#layers button:last-child");
  await click("#inspect");
  assert((await value()) > contact);
  await seek(contact);
  await click("#play");
  await page.waitForTimeout(220);
  assert((await value()) > contact);
  assert.equal(await page.evaluate(() => window.starts.length), 2);
  await click("#play");
  // A wave begins at the inlet, then moves down the tube. The old
  // 8 ms snapshot could stand still through several complete cycles.
  await click("#restart");
  await click("[data-view=bore]");
  await click("#inspect");
  const front=await value();
  assert(front>0&&front<contact);
  const probe=page.locator("#station");
  await probe.press("Home");
  const pressure=async()=>{
    await draw();
    await page.waitForFunction(()=>document.querySelector("#station")
      .getAttribute("aria-valuetext")?.includes("48 kHz"));
    return parseFloat((await probe.getAttribute("aria-valuetext")).split(" · ")[1]);
  };
  const onset=await pressure();
  assert(Math.abs(onset)>=99);
  await click("#step");
  assert.notEqual(await pressure(),onset);
  await click("#stepback");
  assert.equal(await pressure(),onset);
  await probe.press("End");
  assert(Math.abs(await pressure())<5);
  assert.equal(await value(),front);
  await page.locator("#rate").selectOption("1");
  await click("#method");
  assert(await page.locator("#details").isVisible());
  await page.keyboard.press("Escape");
  // No spare air at this join. A fixed preview used to repeat the
  // last C in G before H and include most of the following B in G.
  const jump=page.locator("#jump");
  await jump.selectOption("G");
  await click("#loop");
  await click("#loop");
  await click("#play");
  const bounds=()=>page.evaluate(()=>window.starts.at(-1).bounds);
  assert.deepEqual(await bounds(),[11.758,14.180]);
  await jump.selectOption("H");
  assert.deepEqual(await bounds(),[14.180,16.495]);
  await click("#play");
  await jump.selectOption("H");
  await draw();
  assert.equal(await value(),680640);
  assert.equal(await page.locator("#figure b").textContent(),"H");
  // The first B in J is a written C sharp across the octave. Jump to
  // its actual head on the one-figure mobile page while looping.
  await page.setViewportSize({width:375,height:812});
  await jump.selectOption("J");
  await page.selectOption("#part","written");
  await draw();
  await page.locator("#ribbon").click({position:{x:55,y:23}});
  await draw();
  assert.equal(await value(),21394*48);
  assert.equal(await page.locator("#written").textContent(),"Written C♯6");
  await page.selectOption("#part","concert");
  await draw();
  assert.equal(await page.locator("#note").textContent(),"B5");
  await page.selectOption("#part","wave");
  assert.equal(await value(),21394*48);
  assert.equal(await page.locator("#loop span").textContent(),"Figure");
  page.off("pageerror", noteError);
  assert.deepEqual(errors, []);
  return {firstDrawMs:Math.round(first), contact, paused};
}

export async function exerciseRetry(page,url) {
  await page.addInitScript(silenceSpeakers);
  const requests=[];
  await page.route("**/takes/*.flac",async route=>{
    requests.push(route.request().url());
    if(requests.length<=4)await route.fulfill({status:404,body:""});
    else await route.continue();
  });
  const missed=async attempt=>{
    const response=page.waitForResponse(r=>r.url().endsWith(".flac")&&r.status()===404);
    await attempt();
    await response;
    await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>done())));
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("Could not load"));
  };
  await missed(()=>page.goto(url,{waitUntil:"domcontentloaded"}));
  await missed(()=>page.locator("[data-kind=gold]").click());
  await missed(()=>page.locator("#seat").selectOption("keys"));
  await page.locator("#rate").selectOption(".0025");
  await missed(()=>page.locator("#play").click());
  assert.equal(await page.locator("#seek").inputValue(),"0");
  assert.equal(await page.locator("#play span").textContent(),"Slow motion");
  await page.locator("#rate").selectOption("1");
  await page.locator("#play").click();
  await page.waitForFunction(()=>document.querySelector("#seek").valueAsNumber>4800);
  assert.equal(new Set(requests).size,3);
  assert.equal(requests[3],requests[2]);
  assert.equal(requests[4],requests[2]);
  assert.equal(await page.locator("[data-kind=gold]").getAttribute("aria-pressed"),"true");
  assert.equal(await page.locator("#seat").inputValue(),"keys");
  return requests.length;
}

export async function exerciseLive(page,url) {
  const errors=[];
  const noteError=e=>errors.push(e.message);
  page.on("pageerror",noteError);
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(()=>{
    // Hold display acknowledgements without touching the audio path.
    // The receiver may overdraw its window only for the last sample.
    window.AudioWorkletNode=class extends AudioWorkletNode{
      constructor(...args){
        super(...args);
        if(window.sink)return;
        const send=this.port.postMessage.bind(this.port),pending=[];
        const count=event=>{if(event.data.final)sink.ends++;};
        const sink=window.sink={context:this.context,ends:0,pending,blocked:false,resume(){
          this.port.removeEventListener("message",count);
          this.blocked=false;
          for(const args of pending.splice(0))send(...args);
          this.port.postMessage=send;
        },port:this.port};
        this.port.postMessage=(...args)=>{
          if(sink.blocked&&args[0].seen)pending.push(args);
          else send(...args);
        };
        this.port.addEventListener("message",count);
      }
    };
    const access=Object.assign(new EventTarget(),{inputs:new Map()});
    Object.defineProperty(navigator,"requestMIDIAccess",{value:async options=>{
      if(options.sysex!==false)throw Error("Unexpected MIDI request");
      return access;
    }});
    window.plug=(id,name)=>{
      if(name)access.inputs.set(id,Object.assign(new EventTarget(),{
        name,id,state:"connected",connection:"closed",
        async open(){this.connection="open";return this;},
      }));
      else access.inputs.delete(id);
      access.dispatchEvent(new Event("statechange"));
    };
    window.send=(id,...bytes)=>access.inputs.get(id).dispatchEvent(
      Object.assign(new Event("midimessage"),{data:Uint8Array.from(bytes)}));
    window.plug("a","Keys");
    const load=window.fetch;
    window.fetch=async (...args)=>{
      const response=await load(...args);
      if(response.url.endsWith(".wasm")&&response.ok)window.wasm=response.clone().arrayBuffer();
      if(response.url.endsWith(".f32")&&response.ok)window.paths=response.clone().arrayBuffer();
      return response;
    };
  });
  await page.goto(url,{waitUntil:"domcontentloaded",timeout:30000});
  const down=k=>page.keyboard.down(k);
  const up=k=>page.keyboard.up(k);
  const click=id=>page.locator(id).click({timeout:7000});
  const note=n=>page.waitForFunction(n=>document.querySelector("#note").textContent===n,n,{timeout:5000});
  const ready=()=>page.waitForFunction(()=>!document.querySelector("#record").disabled,null,{timeout:15000});
  const key=n=>'[data-key="'+n+'"]';
  const send=(...args)=>page.evaluate(a=>window.send(...a),args);
  await click("#live");
  await ready();
  assert(await page.evaluate(()=>window.speakersSilenced));
  assert.equal(await page.locator("#keyboard button").count(),33);
  await page.locator("#vibrato").evaluate(e=>{e.value=0;e.dispatchEvent(new Event("input"));});
  await click("#record");
  await down("c");
  await note("C4");
  await page.waitForTimeout(300);
  await up("c");
  await note("—");
  await click("#record");
  await page.locator("#wav").waitFor({state:"visible"});
  // Independent solve of a concert C from rest. Compare the file written
  // by the audio thread, including the closed tongue and the first wave.
  const verify=channels=>page.evaluate(async channels=>{
    const file=await (await fetch(document.querySelector("#wav").href)).arrayBuffer();
    const audio=new Float32Array(file,56);
    const header=new DataView(file);
    if(header.getUint16(22,true)!==channels||header.getUint16(32,true)!==4*channels||
        header.getUint32(44,true)*channels!==audio.length||header.getUint32(52,true)!==audio.byteLength)
      throw Error("WAV channel count or length");
    const {instance:{exports:e}}=await WebAssembly.instantiate(await window.wasm,{});
    if(!e.valve_init(0))throw Error("No player");
    if(channels===2){
      const paths=await window.paths;
      const ptr=e.valve_paths(paths.byteLength/200);
      if(!ptr)throw Error("Path allocation");
      new Uint8Array(e.memory.buffer,ptr,paths.byteLength).set(new Uint8Array(paths));
      if(!e.valve_listen())throw Error("Receiver refused room");
    }
    const expected=new Float32Array(9600*channels);
    const release=Math.round(48*1550/90);
    for(let i=0;i<9600;){
      // Deliberately split on an unrelated boundary.
      const n=Math.min(83,(i<release?release:9600)-i);
      if(!e.valve_gesture(0xd00000,1550*(1+.19*(.64-.62)),(560+13*(.64-.62))*1e-6,
         .04,i<release?.258:0,0,.25+.53*.64,20,.45))throw Error("Gesture refused");
      const ptr=e.valve_span(n,1);
      if(!ptr)throw Error("Span refused");
      const y=new Float32Array(e.memory.buffer,ptr,channels===2?5066:n);
      for(let j=0;j<n;j++,i++){
        if(channels===1)expected[i]=y[j]/5;
        else{
          expected[2*i]=y[4810+j]/5;
          expected[2*i+1]=y[4938+j]/5;
        }
      }
    }
    if(channels===2&&!expected.some((x,i)=>!(i%2)&&Math.abs(x-expected[i+1])>.005))
      throw Error("No separation between the two ears");
    const sound=x=>Math.abs(x)>.01;
    const offset=audio.findIndex(sound)-expected.findIndex(sound);
    return offset>=0&&!(offset%channels)&&expected.some(sound)?expected.findIndex((x,i)=>x!==audio[i+offset]):-2;
  },channels);
  const match=await verify(1);
  assert.equal(match,-1,"First mismatch in 200 ms of unedited mono pressure");
  await page.waitForFunction(()=>window.sink.ends===1);
  await page.evaluate(()=>{window.sink.blocked=true;});
  for(const [key,count] of [["v",2],["b",3]]){
    await down(key);
    await page.waitForTimeout(125);
    await up(key);
    await page.waitForFunction(n=>window.sink.ends===n,count);
  }
  const held=await page.evaluate(()=>{
    const n=window.sink.pending.length;
    window.sink.resume();
    return n;
  });
  assert(held>1&&held<=26,"24 display packets plus the two releases");
  await page.locator(key(69)).focus();
  await down("Enter");
  await note("A4");
  await down("Enter");
  await click("#plus");
  await down("q");
  await note("C5");
  await up("q");
  await note("A4");
  await up("Enter");
  await note("—");
  await down("v");
  await note("D4");
  await send("a",0x91,71,83);
  await note("B4");
  await send("a",0xb1,64,127);
  await send("a",0x81,71,0);
  await send("a",0xb3,123,0);
  await note("B4");
  await send("a",0xb1,64,0);
  await note("D4");
  await page.evaluate(()=>window.plug("air","Breath"));
  await page.waitForFunction(()=>document.querySelector("#ports").textContent.includes("Breath"));
  await send("air",0xb4,2,0);
  await page.waitForFunction(()=>document.querySelector("#breath").textContent==="0.00 kPa");
  await page.evaluate(()=>window.plug("air"));
  await page.waitForFunction(()=>parseFloat(document.querySelector("#breath").textContent)>1);
  await send("a",0x92,77,90);
  await note("F5");
  await page.evaluate(()=>window.plug("a"));
  await note("D4");
  for(const v of ["player","reed","air","bore","spectrum","portrait"]){
    await click("[data-view="+v+"]");
    await note("D4");
    if(v==="player")await page.waitForFunction(()=>document.querySelector("#readout").textContent.includes("contact"));
    if(v==="bore")assert(await page.locator("#meter option[value=wall]").isDisabled());
    if(v==="air")assert.equal(await page.locator("#layers button").count(),3);
  }
  await page.keyboard.press("Escape");
  await up("v");
  await note("—");
  // An interrupted receiver cannot send another packet to clear
  // the last sounding light. The next session starts at rest.
  for(const interrupt of ["suspend","leave"]){
    await down("v");
    await note("D4");
    assert.equal(await page.locator("#keyboard .singing").count(),1);
    if(interrupt==="suspend"){
      await page.evaluate(()=>window.sink.context.suspend());
      await page.locator("#retry").waitFor({state:"visible"});
      await up("v");
      await click("#retry");
    }else{
      await click("#recital");
      await up("v");
      await click("#live");
    }
    await ready();
    await note("—");
    assert.equal(await page.locator("#keyboard .singing").count(),0);
  }
  for(const k of ["gold","shut","brass"]){
    await click("[data-kind="+k+"]");
    await ready();
    await down("q");
    await note("C5");
    await up("q");
    await note("—");
  }
  let stereo;
  if(await page.locator("#monitor").isVisible()){
    const before=await page.locator("#wav").getAttribute("href");
    await page.locator("#listener").selectOption("room");
    await ready();
    await click("#record");
    assert(await page.locator("#listener").isDisabled());
    await down("c");
    await note("C4");
    await page.waitForTimeout(330);
    await up("c");
    await note("—");
    await click("#record");
    await page.waitForFunction(prev=>document.querySelector("#wav").href!==prev,before);
    stereo=await verify(2);
    assert.equal(stereo,-1,"First mismatch in 200 ms of stereo pressure");
    await page.locator("#listener").selectOption("direct");
    await ready();
    await page.locator("#listener").focus();
    await down("c");
    await note("C4");
    await up("c");
    await note("—");
  }
  await click("#recital");
  assert(await page.locator("#play").isVisible());
  page.off("pageerror",noteError);
  assert.deepEqual(errors,[]);
  return {match,stereo,keys:33};
}
