// G3 · node tests/drum-kit-browser.mjs SITE_ROOT chromium|webkit [SHOT_PREFIX]
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {resolve} from "node:path";
import {preview} from "vite";
import {silenceSpeakers} from "./silent-speakers.mjs";

const [root,engine,prefix]=process.argv.slice(2);
const phone=engine==="webkit";
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const server=await preview({configFile:false,appType:"mpa",build:{outDir:resolve(root)},preview:{host:"127.0.0.1",port:0}});
let browser;
try{
  browser=await pw[engine].launch(phone?{}:{args:["--mute-audio","--renderer-process-limit=1","--num-raster-threads=1"]});
  const page=await browser.newPage({viewport:phone?{width:390,height:844}:{width:1280,height:860},hasTouch:phone,
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await page.addInitScript(()=>{
    window.Worker=class extends Worker{
      constructor(...args){
        super(...args);
        this.addEventListener("message",({data})=>{if(data.type==="take")window.take=data.samples;});
      }
    };
    const play=AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start=function(...args){
      const b=this.buffer, samples=b.getChannelData(0);
      window.played=[b.sampleRate,b.numberOfChannels,b.length,
        samples.every((x,i)=>x===window.take[i]),samples.some(x=>Math.abs(x)>1e-4)];
      return play.apply(this,args);
    };
    // Measure the signal before the zero-gain speaker gate.
    const connect=AudioNode.prototype.connect;
    AudioNode.prototype.connect=function(node,...args){
      if(this instanceof AudioWorkletNode){
        window.meter=this.context.createAnalyser();
        connect.call(this,window.meter);
      }
      return connect.call(this,node,...args);
    };
  });
  await page.addInitScript(silenceSpeakers);
  const errors=[],live=new Set();
  page.on("pageerror",e=>errors.push(e.message));
  page.on("response",r=>{if(!r.ok())errors.push([r.url(),r.status()]);});
  page.on("request",r=>{if(r.url().includes("/live/"))live.add(r.url());});
  const shot=async name=>{if(prefix)await page.screenshot({path:prefix+"-"+name+".png",fullPage:true});};
  await page.goto("http://127.0.0.1:"+server.httpServer.address().port+"/drum-kit/");
  const start=page.locator(".kit-start"),stop=page.getByRole("button",{name:"Stop kit"});
  await start.waitFor();
  await page.evaluate(()=>document.fonts.ready);
  assert.equal(live.size,0);
  await shot("ready");
  if(phone)await page.click('[data-detail="light"]');
  await start.click();
  await stop.click();
  assert.ok(await start.isEnabled());
  const t=Date.now();
  await start.click();
  await page.waitForFunction(()=>document.querySelector(".kit-overlay").hidden &&
    !document.querySelector(".kit-controls [role=status]").innerText.includes("rack tom"));
  console.log(engine,"rack tom ready in",Date.now()-t,"ms",await page.innerText(".kit-controls [role=status]"));
  const canvas=page.locator(".kit-canvas");
  if(phone){
    const {width,height}=await canvas.boundingBox();
    await canvas.tap({position:{x:width*.5,y:height*470/1150}});
  }else await page.keyboard.press("t");
  await page.waitForFunction(()=>{
    const a=new Float32Array(meter.fftSize);
    meter.getFloatTimeDomainData(a);
    return a.some(v=>Math.abs(v)>1e-4);
  });
  await page.waitForSelector(".kit-readout:not([hidden])");
  assert.match(await page.innerText(".kit-readout"),/Rack tom.*energy/s);
  await shot("stroke");
  const replay=page.locator(".kit-replay");
  await replay.click();
  assert.match(await replay.innerText(),/rack tom/);
  assert.deepEqual(await page.evaluate(()=>window.played),[48000,1,24000,true,true]);
  await page.waitForFunction(()=>document.querySelector(".kit-hud").textContent,null,{timeout:120000});
  const hud=await page.innerText(".kit-hud");
  console.log(engine,"all voices in",Date.now()-t,"ms",hud);
  assert.equal(await page.locator(".kit-hud b").count(),8,hud);
  assert.doesNotMatch(hud,/stopped:/);
  assert.equal(new Set([...live].map(u=>u.split("/live/")[1].split("/")[0])).size,1);
  assert.ok([...live].some(u=>u.endsWith("/kit/engine_bg.wasm")));
  await page.evaluate(()=>{window.played=null;});
  if(phone){
    const {width,height}=await canvas.boundingBox();
    await canvas.tap({position:{x:width*.245,y:height*700/1150}});
  }else await page.locator(".kit-key").filter({hasText:"Snare"}).click();
  await replay.click();
  assert.match(await replay.innerText(),/snare with wires on/);
  assert.deepEqual(await page.evaluate(()=>window.played),[48000,1,24000,true,true]);
  console.log(engine,"tom and wired snare replays match all 24,000 samples each");
  await page.click('[data-force="0"]');
  assert.equal(await page.getByLabel("Hi-hat pedal force in newtons").inputValue(),"0");
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await stop.click();
  assert.ok(await replay.isDisabled());
  assert.ok(await page.getByLabel("Kit playback scale").isEnabled());
  await page.waitForFunction(()=>meter.context.state==="suspended");
  assert.deepEqual(errors,[]);
}finally{
  await browser?.close();
  await server.close();
}
