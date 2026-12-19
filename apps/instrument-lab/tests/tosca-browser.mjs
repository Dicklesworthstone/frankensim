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
        document.querySelector("#seek").valueAsNumber===46.05 &&
        document.querySelector("#gold").getAttribute("aria-busy")==="false" &&
        document.querySelector("#transpose").textContent==="B♭5  →  G5");
      assert.equal(await page.textContent("#transpose"),"B♭5  →  G5");
      console.log(engine,"last contact → free, one audio frame. Bar 9 verified");
    }
    assert.deepEqual(errors,[]);
    console.log(engine,seek?"seek then play":"immediate play","mono");
    await page.close();
  }
} finally { await browser.close(); }
