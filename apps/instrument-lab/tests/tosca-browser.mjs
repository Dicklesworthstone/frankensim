// node tests/tosca-browser.mjs <served Tosca URL> <chromium|webkit>
// G3. Hold the real pressure responses until Play has been pressed.
// The first scheduled buffer must be the requested mono receiver.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { silenceSpeakers } from "./silent-speakers.mjs";

const [url,engine="chromium",scope]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const browser=await pw[engine].launch(engine==="chromium"?
  {channel:"chromium",args:["--mute-audio","--disable-audio-output","--renderer-process-limit=1"]}:{});
try {
  for(const seek of scope==="live"?[]:[false,true]){
    const page=await browser.newPage({userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
    await page.addInitScript(silenceSpeakers);
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.goto(url);
    assert.equal(await page.evaluate(()=>window.speakersSilenced),true);
    await page.waitForSelector("#play:enabled");
    await page.evaluate(()=>{
      window.scheduled=[];
      const start=AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start=function(...args){
        if(window.pauseAtJoin){
          window.pauseAtJoin=false;
          this.addEventListener("ended",()=>document.querySelector("#play").click(),{capture:true,once:true});
        }
        window.scheduled.push({channels:this.buffer.numberOfChannels,frames:this.buffer.length,
          time:args[0],offset:args[1],duration:args[2],speed:this.playbackRate.value});
        return start.apply(this,args);
      };
    });
    const scrub=seconds=>page.locator("#seek").evaluate((input,t)=>{
      input.valueAsNumber=t;input.dispatchEvent(new Event("input"));
    },seconds);
    let gate=Promise.withResolvers();
    try {
      await page.route("**/*.f32",async route=>{await gate.promise;await route.continue();});
      await page.selectOption("#mic","axis");
      if(seek)await scrub(3.72);
      await page.click("#play");
      assert.deepEqual(await page.evaluate(()=>window.scheduled),[]);
    } finally { gate.resolve(); }
    await page.waitForFunction(()=>window.scheduled.length>0);
    assert.equal(await page.evaluate(()=>window.scheduled[0].channels),1);
    assert.equal(await page.locator("#mic").inputValue(),"axis");
    // G3. Inspect a playing frame, before the idle refinement can hide a
    // resolution drop. WebGPU resolves to the screen, WebGL uses MSAA.
    await page.waitForSelector(".stage.lit #viewport canvas");
    const frame=await page.locator("#viewport canvas").evaluate(canvas=>{
      const label=document.querySelector("#renderer");
      return {backend:label.textContent,details:label.title,
        width:canvas.width,height:canvas.height,w:canvas.clientWidth,h:canvas.clientHeight};
    });
    assert(frame.width>=frame.w && frame.height>=frame.h);
    if(frame.backend.includes("FrankenThreeD")){
      assert.deepEqual([frame.width,frame.height],[frame.w,frame.h]); // DPR 1
      assert.match(frame.details,/100% scale/);
      assert.match(frame.details,/reversed Z/);
      // A native material can silently bypass cinematic jitter and the
      // shadow cascades even when the named preset stays the same.
      assert.match(frame.details,/studio-softbox/);
      assert.match(frame.details,/specular AA/);
      assert.doesNotMatch(frame.details,/node-frame/);
    }else assert.match(frame.backend,/WebGL 2/);
    console.log(engine,frame.backend,frame.width,frame.height);
    if(seek){
      await page.click("#blade");
      await page.selectOption("#event",{index:3});
      await page.waitForSelector("#liftOff:enabled");
      await page.click("#liftOff");
      const clock=page.locator("#substep");
      const before=Number(await clock.inputValue());
      assert.match(await clock.getAttribute("aria-valuetext"),/tip in contact/);
      await page.click("#more");
      assert.equal(Number(await clock.inputValue()),before+1);
      assert.match(await clock.getAttribute("aria-valuetext"),/tip free/);
      await page.click("#approach");
      await page.waitForSelector("#contextTrace i:visible");
      const phrase=await page.evaluate(()=>window.scheduled.at(-1));
      assert.equal(phrase.channels,1);
      assert.equal(phrase.duration,1.95);
      assert.equal(Math.round(phrase.offset*48000),(22080-16000-1100)*48);
      await page.selectOption("#event",{index:0});
      await page.waitForSelector("#substep:enabled");
      assert.equal(await page.isVisible("#contextTrace"),false);
      assert.equal(await page.isDisabled("#liftOff"),true);
      await page.click("#leaveScope");
      await page.selectOption("#bar",{index:8});
      await page.waitForFunction(()=>document.querySelector("#bar").selectedIndex===8 &&
        document.querySelector("#seek").valueAsNumber===45.35 &&
        document.querySelector("#stroke").textContent.startsWith("tie") &&
        document.querySelector("#gold").getAttribute("aria-busy")==="false" &&
        document.querySelector("#transpose").textContent==="B♭5  →  G5");
      assert.equal(await page.textContent("#transpose"),"B♭5  →  G5");
      console.log(engine,"last contact → free, one audio frame. Bar 9 verified");

      // G3. Hold the high A on a noninitial 5 ms slice. Reframing must
      // preserve the probe and a tap must return the full sweep index.
      const view=id=>page.click('[data-view="'+id+'"]');
      const tool=name=>page.getByRole("button",{name,exact:true}).first().click();
      const reading=async text=>{
        const value=await page.waitForFunction(text=>{
          const label=document.querySelector("#viewport").getAttribute("aria-description");
          return label?.includes(text) && label;
        },text);
        return value.jsonValue();
      };
      await page.selectOption("#moment",{index:2});
      await page.waitForSelector("#hold:visible");
      await page.locator("#phase").evaluate(input=>{
        input.value="52";input.dispatchEvent(new Event("input"));
      });
      await view("flow");
      assert.equal(await page.locator("#tools button").filter({hasText:/^(Side mic|Holes alone|Bell alone)$/}).count(),3);
      await view("section");
      assert.equal(await page.locator("#tools select").count(),1);
      await tool("Unroll 30 ms");
      const full=await reading("30 ms window");
      // G1. Independent Hann peak on the last 192 inlet samples at
      // 22.088667 s in the Dolce performance is 875.0 Hz.
      assert.match(await page.textContent("#actual"),/^875 Hz · bore$/);
      await tool("Magnify 5 ms");
      const zoom=await reading("5 ms window");
      assert.equal(zoom.split(". RMS")[0],full.split(". RMS")[0]);
      assert.match(zoom,/\+8\.667 ms/);
      assert.match(await page.textContent("#label2"),/^Flow at \d+ mm$/);
      const viewport=page.locator("#viewport");
      // Pick on the far side of the crest. Its near face spans the
      // current sample even when a tap changes the axial station.
      const position=await viewport.evaluate(el=>({x:el.clientWidth*.42,y:el.clientHeight*.44}));
      await viewport.click({position});
      await page.waitForFunction(()=>document.querySelector("#phase").value!=="52");
      const sample=Number(await page.inputValue("#phase"));
      assert(sample>=30 && sample<60);
      const at="+"+(sample/6).toFixed(3)+" ms";
      await reading(at);
      await tool("Magnify 5 ms");
      assert((await reading("30 ms window")).includes(at));
      // Five samples later both sources reinforce at the side pin.
      // Check the two independent pressures before moving the pin. They
      // are wind_field's for this take's ports.f32 and incident.f32.
      await page.locator("#phase").evaluate(input=>{
        input.value="57";input.dispatchEvent(new Event("input"));
      });
      await view("wave");
      const side=await reading("reinforce");
      assert.match(side,/Holes \+370\.4 +Bell \+61\.6/);
      await tool("Find cancellation");
      const cancel=await reading("% cancelled");
      const [,holes,bell,sum]=cancel.match(/Holes ([+-]?[\d.]+) +Bell ([+-]?[\d.]+) +Sum ([+-]?[\d.]+)/);
      assert(Number(holes)*Number(bell)<0);
      assert(Math.abs(Number(holes)+Number(bell)-Number(sum))<.151);
      await tool("Bell");
      await reading("/  "+bell+" mPa");
      assert.equal(Number(await page.inputValue("#phase")),57);
      console.log(engine,"5 ms picking, full sweep, opposing pressures and bell isolation",sample,holes,bell,sum);
      await view("player");
      await page.selectOption("#moment",{index:1});
      await page.waitForFunction(()=>document.querySelector("#lab").ariaLabel?.startsWith("Mid · short tube"));
      // G3. The second C sharp is on the next audio page. A stale
      // microscope reading would also say Mid, so check both sides.
      const seekTo=async (seconds,notation,vowel)=>{
        await scrub(seconds);
        await page.waitForFunction(([t,text,shape])=>document.querySelector("#seek").valueAsNumber===t &&
          document.querySelector("#gold").getAttribute("aria-busy")==="false" &&
          document.querySelector("#notation").textContent===text &&
          document.querySelector("#lab").ariaLabel?.startsWith(shape),[seconds,notation,vowel]);
      };
      await seekTo(7.999,"F5 in A · D5 concert","Aw");
      await seekTo(8.025,"E5 in A · C♯5 concert","Mid · short tube");
      // This release falls between two regular field samples.
      await seekTo(30.461,"A5 in A · F♯5 concert","Aw");
      await seekTo(30.462,"Rest","Aw");
      await page.click("#prev");
      await page.waitForFunction(()=>document.querySelector("#stroke").textContent.startsWith("tenuto"));
      assert.equal(await page.inputValue("#seek"),"27.885");
      await page.click("#prev");
      await page.waitForFunction(()=>document.querySelector("#stroke").textContent.startsWith("slur"));
      assert.equal(await page.inputValue("#seek"),"26.305");

      // A file that is not there fails the jump and leaves the old staff in
      // place. Restore its bar selector too, so the same destination can be
      // selected again.
      const failedJump=async (seconds,bar)=>{
        const missing=route=>route.fulfill({status:404});
        await page.route("**/*.f32",missing);
        try {
          await page.selectOption("#bar",{index:12});
          await page.waitForFunction(t=>document.querySelector("#status").textContent.includes("Couldn’t load") &&
            document.querySelector("#seek").valueAsNumber===t,seconds);
          assert.equal(await page.locator("#bar").evaluate(b=>b.selectedIndex),bar);
        } finally { await page.unroute("**/*.f32",missing); }
      };
      await failedJump(26.305,4);
      // A lost line is no failure. The music asked for at 60 s starts by
      // itself when the line is back.
      const offline=route=>route.abort();
      await page.route("**/*.f32",offline);
      let queued;
      try {
        await scrub(60);
        await page.click("#play");
        await page.waitForFunction(()=>document.querySelector("#status").textContent.startsWith("The connection was lost"));
        assert.equal(await page.inputValue("#seek"),"60");
        queued=await page.evaluate(()=>window.scheduled.length);
      } finally { await page.unroute("**/*.f32",offline); }
      await page.waitForFunction(i=>window.scheduled.length>i,queued);
      assert.doesNotMatch(await page.textContent("#status"),/lost|Loading/);
      await page.click("#play");
      // A drag across the piece fetches the page where it rests, not the
      // nine pages of 6 MB on its way.
      const drag=new Set(),fetched=r=>{if(r.url().endsWith(".f32"))drag.add(r.url());};
      await scrub(1);
      await page.waitForSelector('#gold[aria-busy="false"]',{state:"attached"});
      page.on("request",fetched);
      await page.locator("#seek").evaluate(input=>{
        for(let t=2;t<=43;t++){input.valueAsNumber=t;input.dispatchEvent(new Event("input"));}
      });
      await page.waitForSelector('#gold[aria-busy="false"]',{state:"attached"});
      page.off("request",fetched);
      assert.equal(await page.inputValue("#seek"),"43");
      assert(drag.size<=10,"A drag fetched "+drag.size+" files");
      // Seconds, not the slider's milliseconds, and the time is spoken.
      await page.focus("#seek");
      await page.keyboard.press("ArrowRight");
      await page.keyboard.press("PageDown");
      assert.equal(await page.inputValue("#seek"),"34");
      assert.equal(await page.getAttribute("#seek","aria-valuetext"),"0:34");
      await page.keyboard.press("Space");
      await page.waitForSelector('#play[aria-label="Pause"]');
      await page.keyboard.press("Space");
      await page.waitForSelector('#play[aria-label="Play"]');
      await page.waitForSelector('#gold[aria-busy="false"]',{state:"attached"});
      // Two fingers zoom and do not turn, and the letting go is no tap.
      await view("body");
      const zooms=await page.locator("#viewport").evaluate(async area=>{
        const at=(id,x,y)=>({pointerId:id,pointerType:"touch",clientX:x,clientY:y,bubbles:true,buttons:1});
        const send=(type,...a)=>area.dispatchEvent(new PointerEvent(type,at(...a)));
        const capture=area.setPointerCapture;
        area.setPointerCapture=()=>{};
        const box=area.getBoundingClientRect(),x=box.x+box.width/2,y=box.y+box.height/2;
        const before=document.querySelector('[aria-pressed=true][data-view]').dataset.view;
        send("pointerdown",91,x-40,y);send("pointerdown",92,x+40,y);
        const alone=typeof area.onpointermove;
        send("pointermove",91,x-120,y);send("pointermove",92,x+120,y);
        send("pointerup",91,x-120,y);send("pointerup",92,x+120,y);
        area.setPointerCapture=capture;
        return {alone,before,after:document.querySelector('[aria-pressed=true][data-view]').dataset.view};
      });
      assert.deepEqual(zooms,{alone:"object",before:"body",after:"body"});
      await view("player");
      console.log(engine,"lost line, drag ("+drag.size+" files), keys and two fingers");
      // The slider rounds the last probe to 82.400. Inspect the first
      // start after Play, since the queued page also has offset zero.
      const replay=async ()=>{
        const index=await page.evaluate(()=>window.scheduled.length);
        await page.click("#play");
        await page.waitForFunction(i=>window.scheduled.length>i,index);
        const first=await page.evaluate(i=>window.scheduled[i],index);
        assert.equal(first.frames,5*48000);
        assert.equal(first.offset,0);
        await page.waitForFunction(()=>{
          const t=document.querySelector("#seek").valueAsNumber;
          return t>0 && t<5 && document.querySelector("#play").ariaLabel==="Pause";
        });
        await page.click("#play");
      };
      await seekTo(82.4,"Rest","Aw");
      await failedJump(82.4,14);
      await replay();
      // Pause must also cancel silent Follow while its next page is in flight.
      await seekTo(71.999,"F5 in A · D5 concert","Aw");
      await view("work");
      gate=Promise.withResolvers();
      try {
        await page.click("#watch");
        await page.waitForSelector('#gold[aria-busy="true"]',{state:"attached"});
        await page.click("#play");
        await page.click('#play[aria-label="Pause"]');
      } finally { gate.resolve(); }
      await page.waitForSelector('#gold[aria-busy="false"]',{state:"attached"});
      assert.equal(await page.getAttribute("#watch","aria-pressed"),"false");
      assert.equal(await page.getAttribute("#play","aria-label"),"Play");
      await view("player");
      await seekTo(82.399,"Rest","Aw");
      await view("work");
      await page.click("#watch");
      await page.waitForFunction(()=>document.querySelector("#watch").getAttribute("aria-pressed")==="false" &&
        document.querySelector("#seek").valueAsNumber===82.4);
      await replay();
      await view("player");
      for(const [label,vowel] of [["Before G","Ee"],["G attack","Aw"],["A crest","High"]]){
        await tool(label);
        await page.waitForFunction(v=>document.querySelector("#lab").ariaLabel?.startsWith(v),vowel);
        assert.equal(await page.getAttribute("#play","aria-label"),"Play");
      }
    }else{
      // The guide takes over a bounded audition without replaying the leap.
      await page.click('[data-view="response"]');
      await page.getByRole("button",{name:/Play the leap/}).click();
      await page.waitForSelector('#gold[aria-busy="false"]',{state:"attached"});
      const clip=await page.evaluate(()=>window.scheduled.length-1);
      await page.click("#tour");
      await page.waitForFunction(()=>document.querySelector("#seek").valueAsNumber>4.21 ||
        document.querySelector("#play").ariaLabel==="Play");
      const [leap,next]=await page.evaluate(i=>window.scheduled.slice(i,i+2),clip);
      assert.equal(leap.offset,2.1);
      assert.equal(next?.offset,4.21);
      assert.equal(Math.round((next.time-leap.time)*48000),Math.round(leap.duration*48000));
      assert.equal(await page.getAttribute("#play","aria-label"),"Pause");
      // Pause before the guide can draw the destination or rebuild its tools.
      gate=Promise.withResolvers();
      try {
        await page.locator("#phrases button").filter({hasText:"Piano"}).click();
        await page.waitForSelector('#gold[aria-busy="true"]',{state:"attached"});
        await page.click("#pauseGuide");
        assert.equal(await page.getAttribute("#play","aria-label"),"Play");
        assert.equal(await page.textContent("#pauseGuide"),"Resume guide");
      } finally { gate.resolve(); }
      // The Piano cue falls in the breath at the end of bar 10.
      await page.waitForFunction(()=>document.querySelector("#bar").selectedIndex===9 &&
        document.querySelector("#seek").valueAsNumber===54.5);
      assert.equal(await page.textContent("#pauseGuide"),"Resume guide");
      // Pause at the first repeat, before the player has processed the
      // outgoing source's ended event. Both score pages are resident.
      await scrub(62.55);
      await page.waitForSelector('#gold[aria-busy="false"]',{state:"attached"});
      await page.click("#loop");
      await page.evaluate(()=>{window.pauseAtJoin=true;});
      await page.click("#play");
      await page.waitForFunction(()=>{
        const t=document.querySelector("#seek").valueAsNumber;
        return document.querySelector("#play").ariaLabel==="Play" &&
          document.querySelector("#bar").selectedIndex===9 && t>=54.5 && t<55;
      },null,{timeout:3000});
      await page.click("#loop");
      // Switch Loop both ways while the replacement mic is loading.
      // The repeat and the continuation must start on the same sample.
      await scrub(60.8);
      await page.waitForSelector('#gold[aria-busy="false"]',{state:"attached"});
      await page.click("#play");
      gate=Promise.withResolvers();
      try {
        await page.selectOption("#mic","broad");
        const toggle=async offset=>{
          await page.click("#loop");
          await page.waitForFunction(t=>window.scheduled.at(-1)?.offset===t,offset,{timeout:3000});
          return page.evaluate(()=>window.scheduled.at(-1).time);
        };
        const repeat=await toggle(54.5-48);
        assert.equal(await toggle(63-56),repeat);
        assert.equal(await toggle(54.5-48),repeat);
        // Halve the speed before the receiver arrives. The resident note
        // must continue and the next repeat must move to the new time.
        const mark=await page.evaluate(()=>window.scheduled.length);
        await page.selectOption("#speed",".5");
        await page.waitForFunction(i=>window.scheduled.length>=i+2,mark,{timeout:3000});
        const [slower,returning]=await page.evaluate(i=>window.scheduled.slice(i,i+2),mark);
        assert.equal(slower.speed,.5);
        assert.equal(returning.offset,54.5-48);
        assert.equal(Math.round((returning.time-slower.time)*48000),Math.round((repeat-slower.time)*96000));
        await page.click("#tour");
        await page.waitForFunction(()=>document.querySelector("#seek").valueAsNumber>63.05,null,{timeout:6500});
        assert.equal(await page.getAttribute("#loop","aria-pressed"),"false");
      } finally { gate.resolve(); }
      await page.waitForSelector('#gold[aria-busy="false"]',{state:"attached"});
      assert.equal(await page.inputValue("#mic"),"broad");
    }
    assert.deepEqual(errors,[]);
    console.log(engine,seek?"seek then play":"immediate play","mono");
    await page.close();
  }
  // Live Outlets shares the same stage, but must never load concert pages.
  const live=await browser.newPage({userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await live.addInitScript(silenceSpeakers);
  // Supply MIDI events without requesting access to the host's devices.
  await live.addInitScript(()=>{
    const port=(id,name)=>Object.assign(new EventTarget(),{id,name,type:"input",
      state:"connected",connection:"closed",async open(){this.connection="open";return this;}});
    const input=port("test/port","Piano"),air=port("air","Breath box");
    const access=Object.assign(new EventTarget(),{inputs:new Map([[input.id,input],[air.id,air]])});
    const event=(target,type,data)=>target.dispatchEvent(Object.assign(new Event(type),data));
    const send=(device,bytes)=>event(device,"midimessage",{data:new Uint8Array(bytes)});
    window.grants=0;
    Object.defineProperty(navigator,"permissions",{value:{query:async()=>({state:location.hash==="#auto"?"granted":"prompt"})}});
    Object.defineProperty(navigator,"requestMIDIAccess",{value:()=>{
      window.grants++;
      if(window.rejectOnce){window.rejectOnce=false;throw new DOMException("Denied","SecurityError");}
      return Promise.resolve(access);
    }});
    window.playA=(velocity=90)=>send(input,[144,69,velocity]);
    window.control=(...bytes)=>send(access.inputs.get(input.id),bytes);
    window.breathe=value=>send(air,[176,2,value]);
    window.replacePort=()=>{
      const fresh=port(input.id,"Replacement");
      access.inputs.set(input.id,fresh);
      event(access,"statechange",{port:fresh});
    };
    window.disconnectPort=type=>{
      if(type==="input")access.inputs.clear();
      event(access,"statechange",{port:{id:input.id,type,state:"disconnected"}});
    };
  });
  const downloads=[];
  live.on("request",r=>{if(new URL(r.url()).pathname.endsWith(".f32"))downloads.push(r.url());});
  await live.goto(new URL("?play&audio=buffered",url).href);
  assert.equal(await live.evaluate(()=>window.speakersSilenced),true);
  await live.waitForSelector(".stage.lit #viewport canvas");
  await live.click('[data-view="flow"]');
  await live.selectOption("#tools select","3");
  const tools=live.locator("#tools");
  assert.equal(await tools.getByRole("button",{name:/^(Side mic|Holes alone|Bell alone)$/}).count(),0);
  await tools.getByRole("button",{name:"Flow arrows"}).click();
  await live.click('[data-view="section"]');
  assert.equal(await tools.locator("select").count(),0);
  await tools.getByLabel("Pressure tap").fill("87");
  // More gestures than fit in the worker queue before the first key.
  // The current setting and the first held note must both survive.
  await live.evaluate(()=>{
    const grip=document.querySelector("#grip");
    for(let i=0;i<176;i++){
      grip.value=String(i%100);
      grip.dispatchEvent(new Event("input"));
    }
  });
  await live.locator('#keybed [data-note="2"]').focus();
  await live.keyboard.down("Enter");
  await live.waitForFunction(()=>/Buffered|ran dry/.test(document.querySelector("#liveStatus").textContent));
  assert.equal(await live.textContent("#fingering"),"A4");
  await live.keyboard.up("Enter");
  assert.equal(await live.textContent("#fingering"),"—");
  // Unplugging an unrelated output or switching off MIDI must not
  // silence the underlying keyboard note or let the old device re-enter.
  assert.equal(await live.evaluate(()=>window.grants),0);
  await live.click("#midi");
  await live.getByText("Piano · Breath box",{exact:true}).waitFor();
  await live.keyboard.down("a");
  if(await live.evaluate(()=>crossOriginIsolated)){
    // G4. The main thread can be busy longer than all 12 manual pages
    // combined. Hold an actual note across that paint, on the audio clock.
    await live.waitForTimeout(130);
    await live.evaluate(()=>{
      const start=performance.now();
      while(performance.now()-start<240){ /* deliberate main-thread stall */ }
    });
    await live.waitForTimeout(250);
    assert.match(await live.textContent("#liveStatus"),/Buffered/);
  }
  await live.evaluate(()=>window.playA());
  assert.equal(await live.textContent("#fingering"),"A4");
  await live.evaluate(()=>window.playA(127));
  assert.equal(await live.textContent("#breathValue"),"3.00 kPa");
  assert.equal(await live.textContent("#gripValue"),"83%");
  await live.selectOption("#digit",{index:0});
  await live.click("#padSection summary");
  await live.click("#firstLoad");
  const readTime=ms=>live.waitForFunction(t=>document.querySelector("#loadTime").textContent===t,ms);
  await readTime("0.0 ms");
  await live.click("#loadBack");
  await readTime("-2.7 ms");
  await live.click("#loadNext");
  await readTime("0.0 ms");
  await live.click("#padColumns button:nth-child(5)");
  assert.match(await live.textContent("#padDetails"),/^Sector 5 · \d+ mN · \d+ µm gap · Fat [\d.]+ mm · Skin [\d.]+ mm$/);
  await live.click("#loadNext");
  await readTime("+2.7 ms");
  await live.evaluate(()=>window.playA(127));
  assert.equal(await live.textContent("#loadTime"),"+2.7 ms");
  await live.click("#loadLive");
  await readTime("Live");
  await live.click("#padSection summary");
  // Brush an already held note. Check the full-rate peak separately
  // from the strongest complete pose of the jaw, tongue and reed.
  const stroke=async(key,name)=>{
    await live.keyboard.press(key);
    assert.equal(await live.getAttribute("#articulation [aria-pressed=true]","data-stroke"),name);
  };
  await stroke("5","portato");
  await live.click("#retouch");
  await live.waitForFunction(()=>{
    const [load,ms]=document.querySelector("#tongueContact").textContent.split(" · ").map(parseFloat);
    return load>1 && load<100 && ms>10 && ms<48;
  });
  await live.click("#tonguePeak");
  await live.waitForFunction(()=>{
    const measured=parseFloat(document.querySelector("#tongueContact").textContent);
    const load=Number(/Strongest pose · ([\d.]+) mN/.exec(document.querySelector("#traceNote").textContent)?.[1]);
    const visible=Number(/Tongue (\d+) mN/.exec(document.querySelector("#airNow").textContent)?.[1]);
    return measured>=load && load>1 && Math.abs(load-visible)<=.55;
  });
  assert.match(await live.textContent("#biteNow"),/Upper lip [\d.]+ N · Lower lip [\d.]+ N · Incisors \d+ \/ \d+ mN/);
  assert.match(await live.textContent("#strokeClock"),/From touch/);
  const trace=live.locator("#strokeTrace");
  await trace.click({position:{x:(await trace.boundingBox()).width*.25,y:27}});
  await live.waitForFunction(()=>document.querySelector("#strokeClock").textContent.startsWith("From touch · -"));
  assert.match(await live.textContent("#airNow"),/Tongue 0 mN/);
  assert.equal(await live.textContent("#fingering"),"A4");
  await live.click("#strokeReplay");
  await readTime("Live");
  await stroke("6","staccato");
  await live.evaluate(()=>window.control(0xb0,68,127));
  assert.match(await live.textContent("#midiStatus"),/Legato/);
  await live.evaluate(()=>window.control(0xb0,68,0));
  assert.doesNotMatch(await live.textContent("#midiStatus"),/Legato/);
  await stroke("4","legato");
  await live.evaluate(()=>window.disconnectPort("output"));
  assert.equal(await live.textContent("#fingering"),"A4");
  await live.evaluate(()=>{window.breathe(0);window.control(0xd0,127);window.control(0xe0,0,96);});
  assert.equal(await live.textContent("#breathValue"),"2.40 kPa");
  assert.equal(await live.textContent("#lipValue"),"-15 µm");
  await live.evaluate(()=>{window.control(0xb0,64,127);window.playA(0);});
  assert.equal(await live.textContent("#fingering"),"A4");
  await live.evaluate(()=>window.replacePort());
  await live.waitForFunction(()=>document.querySelector("#midiStatus").textContent.includes("Replacement"));
  await live.evaluate(()=>window.playA(127));
  assert.equal(await live.textContent("#fingering"),"F♯4");
  assert.equal(await live.textContent("#lipValue"),"0 µm");
  assert.equal(await live.textContent("#gripValue"),"75%");
  await live.evaluate(()=>window.control(0x91,69,65));
  assert.match(await live.textContent("#midiStatus"),/Replacement · Ch 2/);
  assert.equal(await live.textContent("#breathValue"),"2.10 kPa");
  await live.click("#midi");
  assert.equal(await live.textContent("#fingering"),"F♯4");
  await live.click("#midi");
  await live.evaluate(()=>{window.control(0x90,69,90);window.disconnectPort("input");window.playA();});
  assert.equal(await live.textContent("#fingering"),"F♯4");
  await live.keyboard.up("a");
  assert.equal(await live.textContent("#fingering"),"—");
  await live.waitForFunction(()=>/5\.00 L · At rest/.test(document.querySelector("#airNow").textContent));
  assert.deepEqual(downloads,[]);
  await live.goto(new URL("?play&audio=direct&test=grant#auto",url).href);
  await live.getByText("Piano · Breath box",{exact:true}).waitFor();
  assert.equal(await live.evaluate(()=>window.grants),1);
  await live.evaluate(()=>window.playA());
  assert.match(await live.textContent("#midiStatus"),/Tap Start MIDI/);
  assert.equal(await live.textContent("#fingering"),"—");
  await live.click("#midiArm");
  await live.evaluate(()=>window.playA());
  assert.equal(await live.textContent("#fingering"),"A4");
  await live.keyboard.press("Escape");
  assert.equal(await live.textContent("#fingering"),"—");
  await live.click("#midi");
  await live.evaluate(()=>{window.rejectOnce=true;});
  await live.click("#midi");
  assert.match(await live.textContent("#midiStatus"),/denied/);
  await live.click("#midi");
  assert.equal(await live.evaluate(()=>window.grants),3,"retry immediately after a synchronous refusal");
  assert.deepEqual(downloads,[]);
  console.log(engine,"live outlet and bore controls, no concert downloads");
  await live.close();
} finally { await browser.close(); }
