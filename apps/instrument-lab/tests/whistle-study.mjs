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
        direct:this.direct,pitch:this.playbackRate.value,offset:args[1],loop:this.loop};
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
    await page.waitForTimeout(360);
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
  assert.equal(transfers.length,1,"Do not stream the microscope to play the jig");
  await click("play");
  await click("turn");await shot("fingers");
  for(const l of ["edge","work","column","space","spectrum"]){
    await lens(l);await shot(l);
  }
  const at=async()=>Number(await page.locator("body").getAttribute("data-frame"));
  const f=await at();
  await click("next");await page.waitForFunction(k=>Number(document.body.dataset.frame)===k,f+1);
  await click("back");await page.waitForFunction(k=>Number(document.body.dataset.frame)===k,f);
  await click("crawl");await page.waitForTimeout(500);await click("crawl");
  assert.ok((await at())>f);
  await click("height");
  await click("loop");await click("play");
  await page.waitForTimeout(1400);await click("play");
  assert.equal(await page.locator("#bar").inputValue(),"19");
  await page.selectOption("#listener","-1");
  await click("play");await page.waitForTimeout(300);await click("play");
  await page.selectOption("#listener","0");
  for(const id of ["cool","clare"]){
    await page.selectOption("#instrument",id);await ready(id);
    await click("play");await page.waitForTimeout(250);await click("play");
    await shot(id);
  }
  await click("sweep");await ready("sweep");
  for(const [j,hz] of [[0,860],[1,1657]]){
    await page.locator("#actions button").nth(j).click();
    await shot("sweep"+j);
    const v=await page.locator("#context").textContent();
    console.log(v);
    assert.ok(Math.abs(Number(v.match(/(\d+) Hz/)[1])-hz)<25);
  }
  await click("sweep");await ready("clare");
  await page.waitForFunction(()=>window.played.every(e=>e.sha));
  const events=await page.evaluate(()=>window.played);
  console.log(JSON.stringify(events));
  assert.equal(events.length,5);
  assert.ok(events.every(e=>e.rate===48000&&e.pitch===1&&e.n===2763648&&e.direct));
  assert.ok(events[1].loop&&events[2].channels===1);
  assert.equal(new Set(events.map(e=>e.sha[0])).size,4);
  assert.deepEqual(errors,[]);
  if(!remote&&!phone){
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
  }
  console.log("PASS",engine,expected);
}finally{await browser?.close();server.close();}
