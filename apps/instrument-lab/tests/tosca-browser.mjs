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
    assert.deepEqual(errors,[]);
    console.log(engine,seek?"seek then play":"immediate play","mono");
    await page.close();
  }
} finally { await browser.close(); }
