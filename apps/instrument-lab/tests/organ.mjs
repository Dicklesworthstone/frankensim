// node tests/organ.mjs <staged directory> <chromium|webkit> <new screenshot prefix> [public URL]
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {createServer} from "node:http";
import {createReadStream,existsSync} from "node:fs";
import {extname,resolve,sep} from "node:path";
import {createHash} from "node:crypto";
import {execFileSync} from "node:child_process";

const [dir,engine,prefix,url]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const phone=engine==="webkit";
const types={".js":"text/javascript",".css":"text/css",".html":"text/html",".woff2":"font/woff2",".flac":"audio/flac"};
const server=createServer((req,res)=>{
  const name=new URL(req.url,"http://localhost").pathname;
  const path=resolve(dir,"."+(name==="/"?"/index.html":name));
  if(!path.startsWith(resolve(dir)+sep)||!existsSync(path)) return res.writeHead(404).end();
  res.setHeader("Content-Type",types[extname(path)]||"application/octet-stream");
  createReadStream(path).pipe(res);
});
if(!url)await new Promise(done=>server.listen(0,"127.0.0.1",done));
let browser;
try {
  browser=await pw[engine].launch({headless:true,executablePath:phone?process.env.WEBKIT_BIN:process.env.CHROME_BIN,
    args:phone?[]:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal","--renderer-process-limit=1"]});
  const page=await browser.newPage({viewport:phone?{width:390,height:844}:{width:1320,height:910},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const errors=[];
  page.on("console",m=>{if(["error","warning"].includes(m.type()))console.log(m.text().slice(0,240));});
  page.on("pageerror",err=>{errors.push(err.message);console.error(err.message);});
  await page.addInitScript(()=>{
    // Hash every sample sent directly to the destination. Silence only
    // the test sink to leave the host's audio state untouched.
    window.starts=[];
    const connect=AudioNode.prototype.connect,start=AudioBufferSourceNode.prototype.start;
    AudioNode.prototype.connect=function(target,...args) {
      if(this instanceof AudioBufferSourceNode && target===this.context.destination) {
        this.direct=true;
        const mute=this.context.createGain();mute.gain.value=0;
        connect.call(mute,target);
        return connect.call(this,mute);
      }
      return connect.call(this,target,...args);
    };
    AudioBufferSourceNode.prototype.start=function(...args) {
      const item={offset:args[1],direct:this.direct,rate:this.buffer.sampleRate,
        samples:this.buffer.length,speed:this.playbackRate.value,channels:this.buffer.numberOfChannels};
      window.starts.push(item);
      const channel=this.buffer.getChannelData(0);
      // Positive PCM can decode with either 32767 or 32768 as the divisor.
      // At these peaks both round-trip exactly at the original precision.
      const pcm=new Int16Array(channel.length);
      for(let i=0;i<channel.length;i++)pcm[i]=Math.round(channel[i]*32768);
      crypto.subtle.digest("SHA-256",pcm).then(d=>{
        item.hash=Array.from(new Uint8Array(d),v=>v.toString(16).padStart(2,"0")).join("");
      });
      return start.apply(this,args);
    };
  });
  const at=Date.now();
  await page.goto(url||"http://127.0.0.1:"+server.address().port+"/");
  await page.waitForFunction(()=>!document.querySelector("#gpu").textContent.startsWith("Starting") ||
    document.querySelector("#status").textContent.includes("Could not"));
  const renderer=await page.innerText("#gpu");
  console.log(engine,browser.version(),renderer,await page.innerText("#status"),"ready ms",Date.now()-at);
  const shot=async id=>{
    await page.waitForTimeout(450);
    await page.screenshot({path:prefix+"-"+id+".png",fullPage:true});
  };
  await page.click("#play");
  await page.waitForFunction(()=>Number(document.querySelector("#seek").value)>.2);
  await page.click("#play");
  await page.click('[data-at="21"]');
  await page.locator("#seek").evaluate(el=>{el.value="21.15";el.dispatchEvent(new Event("input"));});
  await shot("organ");
  assert.equal(await page.innerText("#step"),"21.15 s");
  await page.click("#next");
  await page.waitForFunction(()=>document.querySelector("#step").textContent==="21.16 s");
  await page.click("#back");
  await page.waitForFunction(()=>document.querySelector("#step").textContent==="21.15 s");
  await page.click("#rank");
  await shot("octave");
  assert.equal(await page.getAttribute("#rank","aria-pressed"),"true");
  await page.click("#voices button:last-child");
  await page.click("#field");
  await shot("pedal");
  await page.click("#home");
  await page.waitForTimeout(240);
  const rect=await page.locator("#organ").boundingBox();
  // A sight line can pass between neighbouring pipes.
  for(const u of [.51,.49,.52,.48,.55,.45,.56,.46]){
    await page.mouse.click(rect.x+rect.width*u,rect.y+rect.height*.634);
    if(await page.isVisible("#attack"))break;
  }
  assert.ok(await page.isVisible("#attack"));
  const locked=await page.innerText("#pin span");
  await page.click("#attack");
  await page.waitForFunction(()=>document.querySelector("#step").textContent!=="21.15 s");
  assert.equal(await page.innerText("#pin span"),locked);
  await page.click("#unpin");
  await page.click('[data-at="21"]');
  await page.click("#play");
  const warm=await page.textContent("#digest");
  for(const [field,id] of [["room","direct"],["room","chamber"],["air","cold"],["air","warm"]]) {
    if(field==="air" && !existsSync(resolve(dir,"cold"))) continue;
    const before=await page.evaluate(()=>starts.length);
    const now=Date.now();
    await page.selectOption("#"+field,id);
    await page.waitForFunction(n=>starts.length>n && starts.at(-1).hash,before);
    const actual=await page.textContent("#digest");
    assert.ok(warm && actual);
    assert.equal(actual===warm,id!=="cold",id+" "+actual);
    console.log(id,"switch and hash ms",Date.now()-now);
  }
  await page.click("#play");
  await page.click('[data-at="167"]');
  await page.waitForFunction(()=>document.querySelector("#step").textContent==="167.00 s");
  const starts=await page.evaluate(()=>window.starts);
  console.log("starts",starts.map(s=>[s.offset,s.hash?.slice(0,12)]));
  const paths=["warm/nave","warm/nave","warm/direct","warm/chamber","cold/chamber","warm/chamber"];
  for(const [i,s] of starts.entries()) {
    assert.ok(s.direct && s.rate===48000 && s.samples===8736000 && s.speed===1 && s.channels===1);
    const bytes=execFileSync("ffmpeg",["-nostdin","-v","error","-threads","1","-i",resolve(dir,paths[i]+".flac"),
      "-f","s16le","-"],{maxBuffer:40000000});
    assert.equal(s.hash,createHash("sha256").update(bytes).digest("hex"),paths[i]);
  }
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.match(renderer,/WebGPU|WebGL 2 fallback/);
  assert.deepEqual(errors,[]);
  if(!url){
    // A swapped field file must leave playback unavailable.
    await page.route("**/warm/fields.bin",route=>route.fulfill({path:resolve(dir,"cold/fields.bin")}));
    await page.reload();
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("Could not verify"));
    assert.ok(await page.isDisabled("#play"));
  }
} finally {await browser?.close();server.close();}
