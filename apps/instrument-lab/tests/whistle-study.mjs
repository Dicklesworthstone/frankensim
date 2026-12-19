// node tests/whistle-study.mjs <site-root or URL> <chromium|webkit|fallback> <fresh screenshot prefix>
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {createServer} from "node:http";
import {createReadStream,existsSync} from "node:fs";
import {extname,resolve,sep} from "node:path";
import {once} from "node:events";

const [dir,engine,prefix]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const phone=engine==="webkit";
const server=createServer((req,res)=>{
  const name=new URL(req.url,"http://localhost").pathname;
  const path=resolve(dir,"."+(name==="/"?"/index.html":name));
  if(!path.startsWith(resolve(dir)+sep)||!existsSync(path))return res.writeHead(404).end();
  const types={".js":"text/javascript",".css":"text/css",".html":"text/html"};
  res.setHeader("Content-Type",types[extname(path)]||"application/octet-stream");
  const file=createReadStream(path);
  file.on("error",()=>res.destroy());
  res.on("close",()=>file.destroy());
  file.pipe(res);
});
const remote=dir.startsWith("https://");
if(!remote){server.listen(0,"127.0.0.1");await once(server,"listening");}
const url=remote?dir:"http://127.0.0.1:"+server.address().port+"/";
const expected=engine==="fallback"?"webgl2":"franken_threed";
let browser;
try{
  browser=await (phone?pw.webkit:pw.chromium).launch({headless:true,...phone?{}:{
    channel:"chromium",args:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal","--renderer-process-limit=1"]}});
  const page=await browser.newPage({viewport:phone?{width:390,height:844}:{width:1360,height:965},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const errors=[],transfers=[];
  page.on("request",r=>{if(/\/part\d+-.*\.bin$/.test(r.url()))transfers.push(r.url());});
  page.on("pageerror",e=>{errors.push(e.message);console.error(e.message);});
  page.on("console",m=>{if(m.type()==="error")console.log(m.text().slice(0,240));});
  await page.addInitScript(fallback=>{
    if(fallback)Object.defineProperty(navigator,"gpu",{value:undefined});
    window.played=[];
    const connect=AudioNode.prototype.connect,start=AudioBufferSourceNode.prototype.start;
    AudioNode.prototype.connect=function(target,...args){
      if(this instanceof AudioBufferSourceNode && target===this.context.destination){
        this.direct=true;
        const silent=this.context.createGain();silent.gain.value=0;
        connect.call(silent,target);return connect.call(this,silent);
      }
      return connect.call(this,target,...args);
    };
    AudioBufferSourceNode.prototype.start=function(...args){
      const b=this.buffer;
      const entry={rate:b.sampleRate,channels:b.numberOfChannels,n:b.length,
        direct:this.direct,pitch:this.playbackRate.value,offset:args[1]??0,start:args[0],
        body:document.body.dataset.body,gold:document.body.dataset.gold,loop:this.loop,
        listener:document.getElementById("listener").value};
      window.played.push(entry);
      Promise.all(Array.from({length:b.numberOfChannels},async(_,i)=>{
        const sum=await crypto.subtle.digest("SHA-256",b.getChannelData(i));
        return Array.from(new Uint8Array(sum),v=>v.toString(16).padStart(2,"0")).join("");
      })).then(v=>entry.sha=v);
      return start.apply(this,args);
    };
  },engine==="fallback");
  const ready=id=>page.waitForSelector('body[data-ready="yes"][data-body="'+id+'"]',{timeout:100000});
  const click=id=>page.locator("#"+id).click();
  const lens=view=>page.locator('[data-view="'+view+'"]').click();
  async function shot(id){
    await page.waitForFunction(()=>document.getElementById("precise").textContent.includes("ms"));
    await page.waitForTimeout(420);
    assert.equal(await page.locator("#stage canvas").getAttribute("data-renderer"),expected);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    await page.screenshot({path:prefix+"-"+id+".png",fullPage:true});
  }
  await page.goto(url,{waitUntil:"domcontentloaded",timeout:90000});
  await ready("concert");
  await shot("call");
  await click("play");
  await page.waitForFunction(()=>Number(document.body.dataset.frame)>13000);
  assert.equal(await page.locator("#progress").evaluate(p=>p.value),100);
  const seconds=await page.evaluate(()=>Math.floor(+document.body.dataset.frame/6000));
  assert.ok(transfers.length<=seconds+2,"No eager archive or duplicate checkpoint transfers");
  await click("play");
  const at=async()=>Number(await page.locator("body").getAttribute("data-frame"));
  const before=await at();
  async function switchTo(id,gold){
    await click("material");await ready(id);
    assert.equal(await page.locator("#material").getAttribute("aria-pressed"),String(gold));
    assert.match(await page.innerText("#stock"),gold?/14K/:/Brass/);
  }
  await switchTo("concert",true);
  assert.equal(await at(),before);
  assert.match(await page.innerText("#mass"),/111\.2 g/);
  await shot("gold");
  // Audition both physical capsules separately at the same score frame.
  // The mono channels must be the two unmodified halves of the stereo pair.
  for(const listener of ["0","1","2","-1"]){
    await click("call");await page.selectOption("#listener",listener);
    const count=await page.evaluate(()=>window.played.length);
    await click("play");
    await page.waitForFunction(n=>window.played[n]?.sha,count);
    await click("play");
    const packet=await page.evaluate(n=>window.played[n],count);
    assert.equal(packet.listener,listener);
    assert.equal(packet.channels,listener==="0"?2:1);
    if(listener==="0")await page.evaluate(v=>{window.pair=v;},packet.sha);
    else if(listener!=="-1")assert.equal(packet.sha[0],await page.evaluate(i=>window.pair[i],Number(listener)-1));
  }
  await page.selectOption("#listener","0");
  await click("turn");await shot("fingers");
  for(const l of ["edge","work","column","space","spectrum"]){
    await lens(l);await shot(l);
    if(l==="column"){
      for(const [i,name] of ["head","socket","tube"].entries()){
        await page.locator("#actions button").nth(i).click();
        await page.waitForFunction(n=>document.getElementById("region").textContent==="At the "+n,name);
        const [ordinary,gold]=await page.locator("#flexure output").evaluateAll(
          group=>group.map(e=>Number.parseFloat(e.textContent)));
        assert.ok(name==="tube"?gold>ordinary:ordinary>gold,"Unexpected compliance at "+name);
        if(i===0){
          await switchTo("concert",false);
          assert.equal(await page.innerText("#region"),"At the head");
          await switchTo("concert",true);
        }
      }
    }
  }
  const f=await at();
  await click("next");await page.waitForFunction(k=>Number(document.body.dataset.frame)===k,f+1);
  await click("back");await page.waitForFunction(k=>Number(document.body.dataset.frame)===k,f);
  await click("crawl");await page.waitForTimeout(500);await click("crawl");
  assert.ok((await at())>f);
  // A cold seek may not have drawn the target bar by the time Loop is
  // pressed. Do all three actions before the next animation callback.
  await page.evaluate(()=>{
    for(const id of ["height","loop","play"])document.getElementById(id).click();
  });
  await page.waitForFunction(()=>document.getElementById("bar").value==="19");
  await page.waitForTimeout(550);
  await switchTo("concert",false);
  assert.equal(await page.locator("#loop").getAttribute("aria-pressed"),"true");
  assert.equal(await page.locator("#play").getAttribute("aria-label"),"Pause");
  await page.waitForTimeout(1400);await click("play");
  assert.equal(await page.locator("#bar").inputValue(),"19");
  await page.selectOption("#listener","-1");
  await click("play");await page.waitForTimeout(300);await click("play");
  await page.selectOption("#listener","0");
  for(const id of ["cool","clare"]){
    await page.selectOption("#instrument",id);await ready(id);
    await click("play");await page.waitForTimeout(250);await click("play");
    await shot(id);
    await switchTo(id,true);
    await switchTo(id,false);
  }
  // Both the intact and cutaway surfaces for both tunings used to exceed
  // the WebGPU history budget and silently leave us testing another path.
  for(const id of ["clare","concert","clare"]){
    await page.selectOption("#instrument",id);await ready(id);
    for(const view of ["whistle","edge","column"]){
      await lens(view);
      await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
      assert.equal(await page.locator("#stage canvas").getAttribute("data-renderer"),expected);
    }
  }
  await click("sweep");await ready("sweep");
  await switchTo("sweep",true);
  for(const [j,hz] of [[0,860],[1,1657]]){
    await page.locator("#actions button").nth(j).click();
    await shot("sweep"+j);
    const v=await page.locator("#context").textContent();
    console.log(v);
    assert.ok(Math.abs(Number(v.match(/(\d+) Hz/)[1])-hz)<25);
  }
  await switchTo("sweep",false);
  await click("sweep");await ready("clare");
  // Seek across the entire piece faster than the device can replay it.
  const count=transfers.length;
  await page.evaluate(()=>{
    const seek=document.getElementById("seek");
    for(let i=0;i<=54;i++){
      seek.value=String(i*6000+1200);
      seek.dispatchEvent(new Event("input"));
    }
    seek.dispatchEvent(new Event("change"));
  });
  await page.waitForFunction(()=>Number(document.body.dataset.frame)===325200);
  assert.ok(transfers.length-count<=3,"Scrubbing must coalesce");
  await page.waitForFunction(()=>window.played.every(e=>e.sha));
  const events=await page.evaluate(()=>window.played);
  console.log(events.length,"buffers",transfers.length,"checkpoints");
  assert.ok(events.length>=6);
  assert.ok(events.every(e=>e.rate===48000&&e.pitch===1&&e.n>0&&(e.loop||e.n<=48000)&&e.direct&&
    e.offset===0&&Number.isInteger(e.start*128)));
  assert.equal(events.filter(e=>e.loop&&e.gold==="true").length,1,"Use a native loop across pages");
  assert.equal(events[1].start-events[0].start,1);
  assert.equal(events[2].start-events[1].start,1);
  for(const gold of ["true","false"])assert.ok(events.some(e=>e.loop&&e.gold===gold));
  assert.ok(events.some(e=>e.channels===1));
  assert.ok(new Set(events.map(e=>e.sha[0])).size>=4);
  assert.deepEqual(errors,[]);
  if(!remote&&!phone){
    const waitAt=frame=>page.waitForFunction(j=>+document.body.dataset.frame===j,frame);
    const seekTo=frame=>page.evaluate(j=>{
      const s=document.getElementById("seek");s.value=String(j);
      s.dispatchEvent(new Event("input"));s.dispatchEvent(new Event("change"));
    },frame);
    // Keep requests in flight until the user has changed their mind.
    // No arbitrary network timing assumptions about the test machine.
    async function hold(pattern,breakPage=false){
      const gate=Promise.withResolvers(),done=Promise.withResolvers();
      const handler=async route=>{
        await gate.promise;
        if(breakPage)await route.fulfill({body:"truncated"});
        else await route.continue();
        done.resolve();
      };
      await page.route(pattern,handler);
      return {hit:page.waitForRequest(pattern,{timeout:12000}),release:async()=>{
        gate.resolve();await done.promise;await page.unroute(pattern,handler);
      }};
    }
    await page.reload({waitUntil:"domcontentloaded"});await ready("concert");
    const late=await hold("**/concert/ears1-*.bin");
    await click("play");await late.hit;
    await page.waitForFunction(()=>document.getElementById("status").textContent.includes("Waiting"));
    // The score stops at the first unplayed sample. The microscope
    // deliberately withholds that instant until its receiver is present.
    await page.waitForFunction(()=>document.getElementById("seek").value==="6000");
    assert.equal(await page.inputValue("#seek"),"6000");
    assert.equal(await page.isVisible("#scopes"),false);
    await late.release();
    await page.waitForFunction(()=>+document.body.dataset.frame>6500);
    assert.equal(await page.innerText("#status"),"");
    const gold=await hold("**/gold-concert/overview-*.bin");
    await page.evaluate(()=>document.getElementById("material").click());
    await gold.hit;
    assert.equal(await page.locator("#play").isEnabled(),true);
    await click("play");
    await gold.release();
    await ready("concert");
    assert.equal(await page.getAttribute("#material","aria-pressed"),"true");
    assert.equal(await page.getAttribute("#play","aria-label"),"Play");
    const abandoned=await hold("**/gold-concert/part41-*.bin",true);
    await seekTo(41*6000+900);await abandoned.hit;
    await page.waitForSelector("body[data-solving]");
    assert.equal(await page.innerText("#clock"),"0:41 / 0:58");
    assert.equal(await page.isVisible("#scopes"),false);
    await seekTo(4379*16);await waitAt(4379*16);
    await abandoned.release();
    assert.equal(await page.textContent("#gesture"),"strike");
    await seekTo(4329*16);await waitAt(4329*16);
    assert.equal(await page.textContent("#gesture"),"cut");
    assert.equal(await page.isVisible("#scopes"),true);
    assert.equal(await page.getAttribute("body","data-ready"),"yes");
    console.log("PASS delayed receiver, pause in gold switch, stale seek, articulation");
    await page.route("**/part0-*.bin",async r=>{
      const reply=await r.fetch();
      const z=await import("node:zlib"),raw=z.gunzipSync(await reply.body());
      raw[85]^=1;
      await r.fulfill({response:reply,body:z.gzipSync(raw)});
    });
    await page.reload({waitUntil:"domcontentloaded"});
    await page.waitForSelector("body[data-ready=error]");
    assert.match(await page.locator("#status").textContent(),/digest/);
    assert.equal(await page.locator("#play").isDisabled(),true);
    await page.unroute("**/part0-*.bin");
    await click("retry");await ready("concert");
    assert.equal(await page.locator("#play").isEnabled(),true);
    assert.deepEqual(errors,[]);
  }
  console.log("PASS",engine,expected);
}finally{await browser?.close();server.close();}
