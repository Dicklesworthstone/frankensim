// PLAYWRIGHT_PATH=/path/to/playwright node tests/double-bass-browser.mjs URL chromium
import {createRequire} from "node:module";
import assert from "node:assert/strict";
import {silenceSpeakers} from "./silent-speakers.mjs";

const [url, engine="chromium"] = process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH??"playwright");
const browser=await pw[engine].launch(engine==="chromium"
  ?{channel:"chromium",args:["--mute-audio","--renderer-process-limit=2","--num-raster-threads=2"]}:{});
try{
  const p=await browser.newPage({viewport:{width:1380,height:864},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  p.setDefaultTimeout(30000);
  const errors=[];
  p.on("pageerror",e=>errors.push(e.message));
  p.on("console",m=>{if(m.type()==="error")errors.push(m.text().slice(0,180));});
  p.on("response",r=>{if(r.status()>=400)errors.push(r.status()+" "+r.url());});
  p.on("requestfailed",r=>errors.push(r.url()+" "+r.failure()?.errorText));
  await p.addInitScript(silenceSpeakers);
  await p.addInitScript(()=>{
    window.heard=[];
    const start=AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start=function(when,offset,duration){
      const b=this.buffer;
      if(b&&b.duration===5){
        let peak=0;
        for(const x of b.getChannelData(0))peak=Math.max(peak,Math.abs(x));
        window.heard.push({peak,channels:b.numberOfChannels,rate:b.sampleRate,when,offset,duration});
      }
      return start.apply(this,arguments);
    };
  });
  const tap=q=>p.locator(q).click();
  const choose=(id,v)=>p.locator("#"+id).selectOption(v);
  const cursor=()=>p.locator("#position").evaluate(e=>e.valueAsNumber);
  const go=t=>p.locator("#position").evaluate((e,t)=>{
    e.value=String(t);
    e.dispatchEvent(new Event("input"));
  },t);
  await p.goto(url);
  await p.waitForSelector("#notice",{state:"hidden"});
  console.log("Rendered",await p.locator("#renderer").textContent(),Math.round(await p.evaluate(()=>performance.now())),"ms");
  assert.equal(await p.locator("#phrases option").count(),43);
  await tap("#next");await tap("#next");
  assert.equal(await p.locator("#phrases").inputValue(),"2");
  await tap("#prev");assert.equal(await p.locator("#phrases").inputValue(),"1");
  await go(4.64);
  await tap("#play");
  await p.waitForFunction(()=>document.querySelector("#position").valueAsNumber>5.1);
  const [a,b]=await p.evaluate(()=>window.heard);
  assert.equal(a.channels,2);assert.equal(a.rate,48000);
  assert.ok(a.peak>0&&a.peak<1);
  assert.ok(Math.abs(a.when+a.duration-b.when)<1/48000);
  const height=()=>p.locator(".viewport").evaluate(e=>e.clientHeight);
  const initial=await height();
  for(const v of await p.locator("[data-view]").evaluateAll(nodes=>nodes.map(b=>b.dataset.view))){
    await tap('[data-view="'+v+'"]');
    assert.equal(await height(),initial,"Stage height on "+v);
    assert.equal(await p.locator("#play").getAttribute("aria-label"),"Pause sonata");
  }
  const first=await cursor();
  await choose("seat","desk");
  await p.waitForFunction(()=>window.heard.some(r=>r.channels===1&&r.peak>0));
  await tap('[data-take="gold"]');
  await p.waitForSelector('[data-take="gold"][aria-pressed="true"]');
  assert.ok(await cursor()>=first);
  await tap('[data-view="player"]');
  for(const part of ["tendons","bones","skin"])await tap('[data-layer="'+part+'"]');
  await tap("#play");
  await go(.46);
  await p.waitForFunction(()=>document.querySelector("#info").textContent.includes("0.46000"));
  await tap("#plus");
  assert.match(await p.locator("#info").textContent(),/0\.46001/);
  await tap("#next-change");
  await p.waitForFunction(()=>!document.querySelector("#info").textContent.includes("0.46001"));
  await p.getByRole("button",{name:/Two hands/}).click();
  await p.waitForFunction(()=>document.querySelector("#info").textContent.includes("462.385")&&
    document.querySelector("#gauge").textContent==="Pad force"&&
    document.querySelector("#probe-rate").textContent==="96 kHz");
  assert.notEqual(parseFloat(await p.locator("#value").innerText()),0);
  await tap("#next-change");
  await p.waitForFunction(()=>document.querySelector("#info").textContent.includes("462.39"));
  await p.waitForFunction(()=>parseFloat(document.querySelector("#value").innerText)===0);
  await tap("#minus");
  await p.waitForFunction(()=>parseFloat(document.querySelector("#value").innerText)!==0);
  await choose("phrases","28");
  await tap("#loop");assert.equal(await p.locator("#loop").getAttribute("aria-pressed"),"true");
  // Hold the final pose while other seeks complete. The final sound
  // should outlive its LRU slot. Drop the first request for it too.
  await p.evaluate(()=>{
    const original=window.fetch;
    window.attempts=0;
    window.fetch=async(url,...args)=>{
      if(String(url).includes("-desk117-")&&!window.attempts++)throw new TypeError("Interrupted");
      const r=await original(url,...args);
      if(String(url).includes("-hand117-"))await new Promise(done=>{window.arrive=done;});
      return r;
    };
  });
  for(let i=61;i<70;i++)await go(i*5+.2);
  await go(589.7);
  await tap("#play");
  await p.waitForFunction(()=>window.arrive&&window.attempts>=2);
  await p.evaluate(()=>window.arrive());
  await p.waitForFunction(()=>document.querySelector("#play").getAttribute("aria-label")==="Play sonata");
  assert.equal(await cursor(),590,JSON.stringify({errors,info:await p.locator("#info").textContent(),
    scheduled:await p.evaluate(()=>window.heard.slice(-2))}));
  await tap("#play");
  await p.waitForFunction(()=>document.querySelector("#position").valueAsNumber<4);
  await tap("#play");
  await p.locator("#about summary").click();
  for(const width of [1440,924,770,390,320]){
    await p.setViewportSize({width,height:814});
    assert.ok(await p.evaluate(()=>{
      if(document.documentElement.scrollWidth>innerWidth+1)return false;
      return [...document.querySelectorAll("a")].every(a=>{
        if(a.offsetWidth===0)return true;
        a.scrollIntoView({block:"center",behavior:"instant"});
        return [...a.getClientRects()].every(r=>a.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2)));
      });
    }),"Reach links at "+width);
  }
  assert.deepEqual(errors,[]);
  console.log("OK",engine,"adjacent FLAC pages",a,b);
}finally{await browser.close();}
