// node tests/whistle-browser.mjs <site-root or URL> <chromium|webkit> <new shot prefix>
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {createServer} from "node:http";
import {createReadStream,existsSync} from "node:fs";
import {extname,resolve,sep} from "node:path";
const [dir,engine,prefix]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const phone=engine==="webkit";
const types={".js":"text/javascript",".css":"text/css",".html":"text/html",".woff2":"font/woff2",".svg":"image/svg+xml"};
const server=createServer((req,res)=>{
  const name=new URL(req.url,"http://localhost").pathname;
  const path=resolve(dir,"."+(name==="/"?"/index.html":name));
  if(!path.startsWith(resolve(dir)+sep)||!existsSync(path)) return res.writeHead(404).end();
  res.setHeader("Content-Type",types[extname(path)]||"application/octet-stream");
  createReadStream(path).pipe(res);
});
const remote=dir.startsWith("https://");
if(!remote) await new Promise(done=>server.listen(0,"127.0.0.1",done));
let browser;
try {
  browser=await pw[engine].launch({headless:true,...(phone?{}:{channel:"chromium",
    args:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal","--renderer-process-limit=1"]})});
  const page=await browser.newPage({viewport:phone?{width:390,height:844}:{width:1320,height:910},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  page.on("console",m=>{if(["error","warning"].includes(m.type()))console.log(m.text().slice(0,380));});
  const errors=[];
  page.on("pageerror",err=>{errors.push(err.message);console.error(err.message);});
  await page.addInitScript(()=>{
    // Inspect the entire buffer presented to the destination. Route test
    // playback to a silent sink on the test machine.
    window.starts=[];
    const connect=AudioNode.prototype.connect,start=AudioBufferSourceNode.prototype.start;
    AudioNode.prototype.connect=function(target,...args){
      if(this instanceof AudioBufferSourceNode && target===this.context.destination) {
        this.direct=true;
        const mute=this.context.createGain(); mute.gain.value=0;
        connect.call(mute,target);
        return connect.call(this,mute);
      }
      return connect.call(this,target,...args);
    };
    AudioBufferSourceNode.prototype.start=function(...args) {
      const item={offset:args[1],direct:this.direct,rate:this.buffer.sampleRate,
        samples:this.buffer.length,speed:this.playbackRate.value,channels:this.buffer.numberOfChannels};
      window.starts.push(item);
      crypto.subtle.digest("SHA-256",this.buffer.getChannelData(0)).then(d=>{
        item.hash=Array.from(new Uint8Array(d),v=>v.toString(16).padStart(2,"0")).join("");
      });
      return start.apply(this,args);
    };
  });
  const at=Date.now();
  await page.goto(remote?dir:"http://127.0.0.1:"+server.address().port+"/");
  await page.waitForFunction(()=>document.body.dataset.ready || document.querySelector("#renderer").textContent.includes("unavailable"),null,{timeout:45000});
  const renderer=await page.locator("#renderer").innerText();
  console.log(engine,browser.version(),renderer,"ready ms",Date.now()-at);
  const shot=async id=>{
    await page.waitForTimeout(480);
    await page.screenshot({path:prefix+"-"+id+".png",fullPage:true});
  };
  await shot("whistle");
  await page.click("#play");
  await page.waitForFunction(()=>Number(document.querySelector("#frame").textContent)>25);
  await page.click("#play");
  await page.click("#roll");
  await page.click("#play");
  await page.waitForTimeout(130);
  await page.click("#play");
  await shot("holes");
  for(const view of ["column","edge"]) {
    await page.click('[data-view="'+view+'"]');
    await shot(view);
  }
  const frame=()=>page.locator("#frame").innerText().then(Number);
  const t=await frame();
  await page.click("#prev"); assert.equal(await frame(),t-1);
  await page.click("#next"); assert.equal(await frame(),t);
  for(const value of ["ambient","breath"]) {
    const begin=Date.now();
    await page.click('[data-air="'+value+'"]');
    await page.waitForSelector('[data-air="'+value+'"][aria-pressed=true]');
    assert.equal(await frame(),t);
    console.log(value,"switch ms",Date.now()-begin);
  }
  for(const id of ["low","high"]) {
    await page.click("#"+id);
    assert.equal(await page.locator("#pitch").innerText(),id==="low"?"G5":"G6");
    await shot(id);
    await page.click("#play");
    await page.waitForTimeout(180);
    await page.click("#play");
  }
  await page.click("#play");
  await page.click('[data-air="ambient"]');
  await page.waitForTimeout(250);
  await page.click("#play");
  const starts=await page.evaluate(()=>window.starts);
  console.log("playback",JSON.stringify(starts));
  assert.ok(starts.length>=6 && starts.every(x=>x.rate===48000 && x.direct && x.speed===1 && x.channels===1 && x.hash));
  assert.equal(starts[0].offset,0);
  assert.notEqual(starts[0].hash,starts.at(-1).hash);
  assert.equal(await page.evaluate(()=>document.body.scrollWidth<=innerWidth),true);
  assert.deepEqual(errors,[]);
  if(!phone) assert.match(renderer,/FrankenThreeD/);
} finally {
  await browser?.close();
  server.close();
}
