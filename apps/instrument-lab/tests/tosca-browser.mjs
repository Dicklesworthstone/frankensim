// node tests/tosca-browser.mjs <served Tosca URL> <chromium|webkit>
// G3. Hold the real pressure responses until Play has been pressed.
// The first scheduled buffer must be the requested mono receiver.
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const [url,engine="chromium"]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const browser=await pw[engine].launch(engine==="chromium"?
  {channel:"chromium",args:["--mute-audio","--renderer-process-limit=1"]}:{});
try {
  for(const seek of [false,true]){
    const page=await browser.newPage({userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.goto(url);
    await page.waitForSelector("#play:enabled");
    await page.evaluate(()=>{
      window.channels=[];
      const start=AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start=function(...args){
        window.channels.push(this.buffer.numberOfChannels);
        window.latest={channels:this.buffer.numberOfChannels,offset:args[1],duration:args[2]};
        return start.apply(this,args);
      };
    });
    const {promise:gate,resolve:release}=Promise.withResolvers();
    try {
      await page.route("**/*.f32",async route=>{await gate;await route.continue();});
      await page.selectOption("#mic","axis");
      if(seek)await page.locator("#seek").evaluate(input=>{
        input.value="3.72";input.dispatchEvent(new Event("input"));
      });
      await page.click("#play");
      assert.deepEqual(await page.evaluate(()=>window.channels),[]);
    } finally { release(); }
    await page.waitForFunction(()=>window.channels.length>0);
    assert.equal(await page.evaluate(()=>window.channels[0]),1);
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
      const phrase=await page.evaluate(()=>window.latest);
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
      // Six samples later both sources reinforce at the side pin.
      // Check the two independent pressures before moving the pin.
      await page.locator("#phase").evaluate(input=>{
        input.value="58";input.dispatchEvent(new Event("input"));
      });
      await view("wave");
      const side=await reading("reinforce");
      assert.match(side,/Holes \+7\.6 +Bell \+56\.8/);
      await tool("Find cancellation");
      const cancel=await reading("% cancelled");
      const [,holes,bell,sum]=cancel.match(/Holes ([+-]?[\d.]+) +Bell ([+-]?[\d.]+) +Sum ([+-]?[\d.]+)/);
      assert(Number(holes)*Number(bell)<0);
      assert(Math.abs(Number(holes)+Number(bell)-Number(sum))<.151);
      await tool("Bell");
      await reading("/  "+bell+" mPa");
      assert.equal(Number(await page.inputValue("#phase")),58);
      console.log(engine,"5 ms picking, full sweep, opposing pressures and bell isolation",sample,holes,bell,sum);
      await view("player");
      await page.selectOption("#moment",{index:1});
      await page.waitForFunction(()=>document.querySelector("#lab").ariaLabel?.startsWith("Mid · short tube"));
      // G3. The second C sharp is on the next audio page. A stale
      // microscope reading would also say Mid, so check both sides.
      const seekTo=async (seconds,notation,vowel)=>{
        await page.locator("#seek").evaluate((input,t)=>{
          input.valueAsNumber=t;input.dispatchEvent(new Event("input"));
        },seconds);
        await page.waitForFunction(([text,shape])=>document.querySelector("#notation").textContent===text &&
          document.querySelector("#lab").ariaLabel?.startsWith(shape),[notation,vowel]);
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

      // A failed jump leaves the old staff in place. Restore its bar
      // selector too, so the same destination can be selected again.
      const offline=route=>route.abort();
      await page.route("**/*.f32",offline);
      try {
        await page.selectOption("#bar",{index:12});
        await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("Couldn’t load") &&
          document.querySelector("#seek").valueAsNumber===26.305);
        assert.equal(await page.locator("#bar").evaluate(b=>b.selectedIndex),4);
      } finally { await page.unroute("**/*.f32",offline); }
      for(const [label,vowel] of [["Before G","Ee"],["G attack","Aw"],["A crest","High"]]){
        await tool(label);
        await page.waitForFunction(v=>document.querySelector("#lab").ariaLabel?.startsWith(v),vowel);
        assert.equal(await page.getAttribute("#play","aria-label"),"Play");
      }
    }
    assert.deepEqual(errors,[]);
    console.log(engine,seek?"seek then play":"immediate play","mono");
    await page.close();
  }
  // Live Outlets shares the same stage, but must never load concert pages.
  const live=await browser.newPage({userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const downloads=[];
  live.on("request",r=>{if(new URL(r.url()).pathname.endsWith(".f32"))downloads.push(r.url());});
  await live.goto(new URL("?play",url).href);
  await live.waitForSelector(".stage.lit #viewport canvas");
  await live.click('[data-view="flow"]');
  await live.selectOption("#tools select","3");
  const tools=live.locator("#tools");
  assert.equal(await tools.getByRole("button",{name:/^(Side mic|Holes alone|Bell alone)$/}).count(),0);
  await tools.getByRole("button",{name:"Flow arrows"}).click();
  await live.click('[data-view="section"]');
  assert.equal(await tools.locator("select").count(),0);
  await tools.getByLabel("Pressure tap").fill("87");
  assert.deepEqual(downloads,[]);
  console.log(engine,"live outlet and bore controls, no concert downloads");
  await live.close();
} finally { await browser.close(); }
