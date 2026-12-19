// Usage: node tests/oboe.mjs SITE_DIR TAKE_DIR CHROMIUM_OR_WEBKIT NEW_SCREENSHOT_PREFIX
// Set PLAYWRIGHT_MODULE to the installed Playwright entry point if needed.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import http from "node:http";
import { resolve,extname } from "node:path";
import { gunzipSync } from "node:zlib";
const [, ,root,folder,engine,prefix]=process.argv;
const {chromium,webkit}=await import(process.env.PLAYWRIGHT_MODULE || "playwright");
const index=JSON.parse(readFileSync(resolve(folder,"pages/index.json")));
let swap=false;
const server=http.createServer((req,res)=>{
  const pathname=new URL(req.url,"http://localhost").pathname;
  const file=resolve(root,"."+ (pathname==="/" ? "/index.html" : pathname));
  if(!file.startsWith(resolve(root)+"/")) return res.writeHead(403).end();
  try {
    const bad=swap && file.endsWith(".bin");
    const data=readFileSync(bad?resolve(root,index.takes[1].pages[0]+".bin"):file);
    const mime={".js":"text/javascript",".css":"text/css",".html":"text/html",".woff2":"font/woff2"};
    res.writeHead(200,{"Content-Type":mime[extname(file)] || "application/octet-stream"});
    res.end(data);
  } catch {res.writeHead(404).end()}
});
await new Promise(r=>server.listen(0,"127.0.0.1",r));
const browser=engine==="webkit"?await webkit.launch():await chromium.launch({
  executablePath:chromium.executablePath(),args:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal","--renderer-process-limit=1"]});
try {
  const page=await browser.newPage({viewport:{width:1360,height:960},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  page.setDefaultTimeout(16000);
  const errors=[];
  page.on("pageerror",e=>{errors.push(e.message);console.log(e.message)});
  await page.addInitScript(()=>{
    // Observe buffers scheduled on the real graph. Keep the speaker silent.
    window.buffers=[];
    window.rendered=[];
    const start=AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start=function(...args){
      const ctx=this.context;
      window.buffers.push({args,samples:this.buffer.getChannelData(0).slice()});
      this.disconnect();
      if(!window.tap){
        const tap=window.tap=ctx.createScriptProcessor(2048,1,1);
        tap.onaudioprocess=event=>{
          if(window.rendered.length<64)window.rendered.push(event.inputBuffer.getChannelData(0).slice());
          event.outputBuffer.getChannelData(0).fill(0);
        };
        tap.connect(ctx.destination);
      }
      this.connect(window.tap);
      return start.apply(this,args);
    };
  });
  await page.goto("http://127.0.0.1:"+server.address().port+"/");
  await page.waitForSelector('#oboe[data-ready="instrument"]');
  const snap=async name=>{
    assert(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    if(prefix) await page.screenshot({path:prefix+"-"+name+".png"});
  };
  await snap("initial");
  console.log(engine,await page.textContent("#renderer"));
  await page.click("#play");
  await page.waitForFunction(()=>window.buffers.length>=2 && parseFloat(document.querySelector("#stamp").textContent)>1);
  const [a,b]=await page.evaluate(()=>buffers.map(x=>x.args));
  assert(Math.abs(b[0]-a[0]-4)<1e-6);
  const hash=index.takes[0].pages[0];
  const raw=gunzipSync(readFileSync(resolve(root,hash+".bin")));
  const played=await page.evaluate(()=>Array.from(buffers[0].samples.slice(40000,42000)));
  assert.deepEqual(played,Array.from({length:2000},(_,i)=>Math.fround(raw.readFloatLE((i+40000)*4)/20)));
  await page.waitForFunction(()=>rendered.some(block=>block.some(x=>Math.abs(x)>0.001)));
  // The graph may start on any output quantum. Match a complete sounding
  // block in the first scheduled source without assuming an output latency.
  assert(await page.evaluate(()=>{
    const block=rendered.find(x=>x.some(y=>Math.abs(y)>.001));
    const wave=buffers[0].samples;
    const anchor=block.findIndex(x=>Math.abs(x)>.001);
    for(let i=anchor;i<wave.length;i++){
      if(wave[i]===block[anchor] && block.every((v,j)=>v===wave[i-anchor+j]))return true;
    }
    return false;
  }),"Rendered samples differ from the verified page");
  await page.click("#slow");
  await page.waitForSelector('#oboe[data-ready="reed"]');
  await page.locator("#scrub").fill("53");
  await page.click("#focus");
  assert.equal(await page.textContent("#focus"),"Full");
  const measured=parseFloat(await page.textContent("#stamp"));
  const sec=Math.floor(measured);
  assert(Math.abs(measured-sec-.5-53/12000)<.00006);
  const gap=raw.readFloatLE((sec*(96000+298*115)+96000+83*115+2)*4);
  assert.equal(await page.textContent("#slit"),(gap*1e6).toFixed(0)+" µm");
  await snap("slit");
  await page.selectOption("#room",{index:1});
  assert.equal(await page.textContent("#slit"),(gap*1e6).toFixed(0)+" µm");
  const flags=index.takes[0].pitches[1].filter((f,i)=>f && Math.abs(1200*Math.log2(f/440)-100*(index.notes[i][2]-69))>150);
  assert((await page.textContent("#comparison")).startsWith("Small club · "+flags.length+" of "));
  for(const view of ["vents","bore","instrument"]){
    await page.click('[data-view="'+view+'"]');
    await page.waitForSelector('#oboe[data-ready="'+view+'"]');
    if(view!=="instrument")await snap(view);
  }
  await page.click("#slow");
  const firstClub=await page.evaluate(()=>buffers.length);
  await page.click("#play");
  await page.waitForFunction(i=>buffers.length>i,firstClub);
  const club=await page.evaluate(i=>Array.from(buffers[i].samples.slice(52000,54000)),firstClub);
  assert.deepEqual(club,Array.from({length:2000},(_,i)=>Math.fround(raw.readFloatLE((96000+298*115+48000+4000+i)*4)/20)));
  await page.click("#play");
  await page.click('[data-dance="3"]');
  await page.waitForFunction(t=>Math.abs(parseFloat(document.querySelector("#stamp").textContent)-t)<.02,index.dances[3][1]/48000);
  await page.click('[data-gas="1"]');
  await page.waitForFunction(()=>!document.querySelector("#load").textContent);
  const firstDry=await page.evaluate(()=>buffers.length);
  await page.click("#play");
  await page.waitForFunction(i=>buffers.length>i,firstDry);
  await page.click("#play");
  await page.setViewportSize({width:390,height:844});
  await page.click('[data-view="vents"]');
  await page.waitForSelector('#oboe[data-ready="vents"]');
  await snap("narrow");
  await page.click("#focus");
  assert.equal(await page.getAttribute("#seek","min"),"0");
  const cues=page.locator("#passages button");
  if(index.seconds===578)assert.equal(await cues.count(),6);
  await cues.first().click();
  await page.waitForSelector('#oboe[data-ready="reed"]');
  await page.waitForFunction(()=>document.querySelector("#play").getAttribute("aria-label")==="Pause"
    && parseFloat(document.querySelector("#stamp").textContent)<4);
  await page.click("#play");
  if(await page.isEnabled("#jump")){
    await page.click("#jump");
    await page.waitForFunction(()=>document.querySelector("#play").getAttribute("aria-label")==="Pause");
    await page.click("#play");
  }
  swap=true;
  await page.reload();
  await page.waitForFunction(()=>document.querySelector("#notice").textContent.includes("verification failed"));
  assert.equal(await page.evaluate(()=>buffers.length),0);
  assert.deepEqual(errors,[]);
  console.log("PASS both rooms' PCM, clock continuity, microscope, four views, seek, swap, narrow layout, mismatched page refused");
} finally {
  await browser.close();
  server.close();
}
