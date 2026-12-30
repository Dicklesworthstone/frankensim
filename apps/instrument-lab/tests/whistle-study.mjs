// node tests/whistle-study.mjs <site-root or URL> <chromium|webkit|fallback> <fresh screenshot prefix>
import assert from "node:assert/strict";
import {silenceSpeakers} from "./silent-speakers.mjs";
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
  if(name==="/embed"){
    res.setHeader("Content-Type","text/html");
    return res.end(`<!doctype html><link rel="icon" href="data:,"><style>
      body{margin:0}nav{position:sticky;top:0;height:108px;background:black;z-index:1}
      iframe{display:block;width:100%;border:0;margin:250px 0 100vh}
      </style><nav class="tabs">Studio</nav><iframe id="tin-whistle-studio" src="/"></iframe>`);
  }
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
let expected="webgl2";
let browser;
try{
  browser=await (phone?pw.webkit:pw.chromium).launch({headless:true,...phone?{}:{
    channel:"chromium",args:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal","--renderer-process-limit=1"]}});
  const page=await browser.newPage({viewport:phone?{width:390,height:844}:{width:1360,height:965},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await page.addInitScript(silenceSpeakers);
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
      }
      return connect.call(this,target,...args);
    };
    AudioBufferSourceNode.prototype.start=function(...args){
      window.speaker=this.context;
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
  const lens=view=>page.locator('button[data-view="'+view+'"]').click();
  async function shot(id){
    await page.waitForFunction(()=>{
      const {lens,precision}=document.body.dataset;
      const camera=({work:"edge",spectrum:"whistle",space:"radiation",sweep:"column",player:"holes"})[lens]??lens;
      const canvas=document.querySelector("#stage canvas");
      return canvas?.dataset.coverage==="8"&&canvas.dataset.camera===camera&&
        getComputedStyle(canvas).visibility==="visible"&&
        (camera!=="edge"||precision==="48000")&&
        document.getElementById("precise").textContent.includes("ms");
    });
    assert.equal(await page.locator("#stage canvas").getAttribute("data-renderer"),expected);
    // A detached WebGPU target can present an empty bitmap even after
    // the last projection. Check the resolved instrument without labels.
    if(["call","gold","mouth","upper","foot"].includes(id)){
      const stats=await page.locator("#stage canvas").evaluate(canvas=>{
        const {width:w,height:h}=canvas;
        const rgba=canvas.getContext("2d").getImageData(0,0,w,h).data;
        let solid=0,edge=0;
        for(let i=3;i<rgba.length;i+=4){
          if(rgba[i]>240)solid++;
          else if(rgba[i]>16)edge++;
        }
        return {solid,edge,scale:w/canvas.clientWidth,pixels:w*h};
      });
      assert.ok(stats.scale>=1.99&&stats.pixels<=3604000,JSON.stringify(stats));
      assert.ok(stats.solid>stats.pixels*.01&&stats.edge>100,JSON.stringify(stats));
    }
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    await page.screenshot({path:prefix+"-"+id+".png",fullPage:true});
  }
  await page.goto(url,{waitUntil:"domcontentloaded",timeout:90000});
  await ready("concert");
  console.log(engine,browser.version(),"ready ms, resource bytes",await page.evaluate(()=>[
    Math.round(performance.now()),performance.getEntriesByType("resource").reduce((n,r)=>n+r.encodedBodySize,0)
  ]));
  await shot("call");
  // The page opens in the fast picture. The label under it changes to the other.
  const cinematic=async()=>{
    if(engine==="fallback")return;
    await page.locator("#renderer.recital-choice").press("Enter");
    await page.waitForSelector('#stage canvas[data-renderer="franken_threed"]',{timeout:60000});
    expected="franken_threed";
  };
  await cinematic();
  await shot("call");
  const density=await page.locator("#stage canvas").evaluate(c=>c.width/c.clientWidth);
  assert.ok(density>=1.99,"Spatial samples at the default viewport");
  await click("play");
  await page.waitForFunction(()=>Number(document.body.dataset.frame)>13000);
  assert.equal(await page.locator("#progress").evaluate(p=>p.value),100);
  const seconds=await page.evaluate(()=>Math.floor(+document.body.dataset.frame/6000));
  assert.ok(transfers.length<=seconds+2,"No eager archive or duplicate checkpoint transfers");
  await click("play");
  const at=async()=>Number(await page.locator("body").getAttribute("data-frame"));
  const waitAt=frame=>page.waitForFunction(j=>+document.body.dataset.frame===j,frame);
  const seekTo=frame=>page.evaluate(j=>{
    const s=document.getElementById("seek");s.value=String(j);
    s.dispatchEvent(new Event("input"));s.dispatchEvent(new Event("change"));
  },frame);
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
  for(const [i,name] of ["mouth","upper","foot","whole"].entries()){
    await page.locator("[data-pose]").nth((i+1)%4).click();
    await shot(name);
  }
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
  const saved=await at();
  await click("shape");
  await page.waitForSelector("#as-edited:enabled");
  assert.equal(await page.isDisabled("#cut"),true);
  assert.match(await page.textContent("#difference"),/first change/);
  for(const mode of ["tap","lift","pair"]){
    await page.locator('[data-mode="'+mode+'"]').click();
    assert.equal(await page.isDisabled("#strike"),mode==="lift");
    assert.equal(await page.isDisabled("#cut"),mode==="tap");
  }
  await page.locator("#cut").press("Home");
  await page.locator("#width").press("End");
  await page.waitForSelector("#as-edited:enabled");
  assert.equal(await page.evaluate(()=>{const d=document.querySelector("dialog");return d.scrollWidth<=d.clientWidth;}),true);
  await page.locator("#workshop").screenshot({path:prefix+"-roll.png"});
  const versions=await page.evaluate(()=>window.played.length);
  await click("as-played");await click("as-edited");
  await page.waitForFunction(i=>window.played[i]?.sha&&window.played[i+1]?.sha,versions);
  const duo=await page.evaluate(i=>window.played.slice(i),versions);
  assert.equal(duo.length,2);
  assert.ok(duo.every(e=>e.n===96000&&e.channels===1&&!e.loop&&e.pitch===1&&e.direct&&
    e.rate===48000&&e.offset===0&&Number.isInteger(e.start*128)));
  assert.notDeepEqual(duo[0].sha,duo[1].sha);
  await click("done");assert.equal(await at(),saved);
  assert.equal(await page.inputValue("#listener"),"0");
  assert.equal(await page.isDisabled("#silence"),true);
  await lens("player");
  await shot("player");
  for(const region of ["grip","joints","pad","balance","mouth","seal","chest"]){
    await page.locator('[data-region="'+region+'"]').click();
    if(region==="pad")await page.locator("[data-finger='6']").click();
    const old=await at();
    await click("body-moment");
    await page.waitForFunction(i=>+document.body.dataset.frame!==i,old);
    await shot("body-"+region);
    const values=await page.locator("#physiology output").allTextContents();
    assert.equal(values.length,6);
    assert.ok(values.every(v=>v.length&&!/undefined|NaN|Infinity/.test(v)));
    if(region==="mouth")assert.match(await page.innerText("#context"),/touching/);
    if(region==="chest")assert.match(await page.innerText("#context"),/^In /);
    if(["grip","joints","pad"].includes(region)){
      assert.match(await page.innerText("#context"),/touching/);
      assert.ok(parseFloat(values[4].replace(/^</,""))>0,"Contact displayed as zero");
    }
  }
  // Suction precedes appreciable corner flow between the opening calls.
  // The jump should take us to peak inflow, not peak effort.
  await page.locator('button[data-region="seal"]').click();
  await seekTo(5800);await waitAt(5800);
  assert.equal(await page.innerText("#context"),"Tongue clear");
  assert.equal(await page.locator("#physiology output").last().textContent(),"<1 mL/s");
  await click("body-moment");await waitAt(6705);
  assert.equal(await page.innerText("#context"),"Drawing breath");
  assert.ok(parseFloat(await page.locator("#physiology output").last().textContent())>100);
  console.log("PASS eight body views and event seeks");
  for(const l of ["edge","work","column","space","spectrum"]){
    await lens(l);await shot(l);
    if(l==="edge"){
      // The desktop side view includes the sloping floor to the left
      // of the windway. Read the resolved canvas beneath the labels.
      if(!phone){
        const bands=await page.locator("#stage canvas").evaluate(canvas=>{
          const {width:w,height:h}=canvas;
          const scale=Math.min(w/14,h/10);
          const rgb=canvas.getContext("2d").getImageData(0,0,w,h).data;
          let worst=0;
          for(let i=0;i<24;i++){
            const depth=1.75+i*.045;
            const y=Math.round(h/2+scale*depth);
            // Stay within the flat face as it recedes from the cut.
            const left=Math.round(w/2+scale*(depth-10.95));
            const right=Math.round(w/2+scale*(depth-9.62));
            if(left<0||right>=w||y>=h)throw Error("Pocket outside the frame");
            let jumps=0,last=NaN;
            for(let x=left;x<right;x++){
              const k=4*(w*y+x);
              const value=(rgb[k]+2*rgb[k+1]+rgb[k+2])/4;
              if(Math.abs(last-value)>5)jumps++;
              last=value;
            }
            worst=Math.max(worst,jumps);
          }
          return worst;
        });
        console.log("Pocket brightness jumps per row",bands);
        assert.ok(bands<=4,"Repeated bands on the pocket floor");
      }
      const sample=j=>page.waitForFunction(n=>+document.body.dataset.sample===n&&
        document.body.dataset.precision==="48000",j);
      const forward=page.locator("#events button").nth(1);
      const previous=page.locator("#events button").first();
      // Independently measured in the uninterrupted gold-concert solve.
      // One crossing is the last sample of a packet, the other the first.
      for(const [second,before,hit,after] of [
        [42,2015977,2015999,2016029],[2,95986,96000,96014]
      ]){
        await page.evaluate(t=>{
          const s=document.getElementById("seek");s.value=String(t*6000-1);
          s.dispatchEvent(new Event("input"));s.dispatchEvent(new Event("change"));
        },second);
        await sample(second*48000-8);
        await forward.click();await sample(hit);
        await forward.click();await sample(after);
        await click("back");await sample(after-1);
        await previous.click();await sample(hit);
        await previous.click();await sample(before);
        assert.match(await page.textContent("#finding"),/Crossed 0/);
      }
      await page.locator("#tools button").filter({hasText:"Phase"}).click();
      await shot("phase");
    }
    if(l==="space"){
      for(let j=0;j<3;j++){
        await page.locator("#tools button").nth(j).click();
        await page.waitForFunction(i=>document.getElementById("listener").value===String(i)&&
          !document.body.hasAttribute("data-solving")&&
          document.querySelectorAll("#tools button")[i-3].getAttribute("aria-pressed")==="true",j+3);
        assert.equal(await page.locator("#tools button").nth(j).getAttribute("aria-pressed"),"true");
      }
      await shot("seat");await page.selectOption("#listener","0");
    }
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
  await click("call");
  for(const [bar,ms] of [[8,51],[9,184],[12,56],[16,51],[17,179],[19,221],[20,88],[24,51],
    [26,176],[28,109],[32,59],[33,184],[37,184],[40,59],[41,181],[44,59],[45,195],[48,59],
    [51,184],[52,104],[56,59],[57,181],[58,176],[60,115],[8,51]]){
    await click("rest");
    assert.match(await page.innerText("#hint"),new RegExp("Bar "+bar+" · "+ms+" ms"));
    if([9,17,33,37,41,45,57].includes(bar))assert.match(await page.innerText("#hint"),/two high Gs/);
    if([20,28,52,60].includes(bar))assert.match(await page.innerText("#hint"),/separate high A/);
    if(bar===26)assert.match(await page.innerText("#hint"),/forked C/);
    if(bar===58)assert.match(await page.innerText("#hint"),/high B/);
  }
  // The bar selector and a cold player link must land on the same score tick.
  const bar12Start=4255;
  for(const [bar,start,end] of [[12,bar12Start,4295],[44,14514,14559]]){
    await page.selectOption("#bar",String(bar));
    await waitAt(start*16);
    assert.equal(await page.innerText("#symbol"),"F♯5");
    await seekTo(end*16);await waitAt(end*16);
    assert.equal(await page.textContent("#gesture"),"rest");
    assert.equal(await page.innerText("#symbol"),"—");
  }
  await shot("rest");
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
  // Count completed 3D copies, including after a material change. The
  // score and the labels can keep moving over a frozen instrument.
  await lens("player");
  await page.locator("button[data-region=player]").click();
  await page.waitForSelector("#stage canvas[data-region=player]",{timeout:8000}).catch(async e=>{
    console.log("Player stall",await page.evaluate(()=>[Object.assign({},document.body.dataset),
      Object.assign({},document.querySelector("#stage canvas").dataset),document.getElementById("status").textContent]));
    await page.screenshot({path:prefix+"-stall.png",fullPage:true});
    throw e;
  });
  const motion=await page.locator("#stage canvas").evaluate(async canvas=>{
    const frames=new Set(),start=performance.now();
    const observer=new MutationObserver(()=>frames.add(document.body.dataset.frame));
    observer.observe(canvas,{attributes:true,attributeFilter:["data-camera"]});
    await new Promise(resolve=>setTimeout(resolve,1400));
    observer.disconnect();
    return {distinct:frames.size,ms:Math.round(performance.now()-start)};
  });
  console.log("Player frames",motion);
  assert.ok(motion.distinct>1,"The player froze during a looping high phrase");
  await click("play");
  await page.waitForSelector('#stage canvas[data-region=player][data-coverage="8"]');
  await lens("spectrum");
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
    await page.waitForFunction(k=>Number(document.body.dataset.frame)===k,
      [731,2176][j]*16);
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
  const events=await page.evaluate(i=>window.played.filter((_,k)=>k!==i&&k!==i+1),versions);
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
    // The second A in bar 12 uses the tongue. The third lifts the
    // index. The B in bar 27 strikes from below. A stale reply from
    // second 41 must not change the readout after a seek.
    await seekTo(4432*16);await waitAt(4432*16);
    await abandoned.release();
    assert.equal(await page.textContent("#gesture"),"cut");
    await seekTo(4376*16);await waitAt(4376*16);
    assert.equal(await page.textContent("#gesture"),"tongue");
    await seekTo(9088*16);await waitAt(9088*16);
    assert.equal(await page.textContent("#gesture"),"strike");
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
  if(!remote){
    // What goes wrong on a train: the line drops, one file is missing, a
    // call takes the speaker. Each costs its own moment and not the studio.
    await page.goto(url,{waitUntil:"domcontentloaded"});await ready("concert");
    const says=text=>page.waitForFunction(t=>document.getElementById("status").textContent.includes(t),text);
    const second=n=>"**/concert/part"+n+"-*.bin";
    await page.route(second(20),r=>r.abort());
    await seekTo(20*6000+900);await says("connection was lost");
    assert.equal(await page.isEnabled("#play"),true);
    await page.unroute(second(20));
    await waitAt(20*6000+900);
    assert.equal(await page.innerText("#status"),"");
    let requests=0;
    await page.route(second(30),r=>{requests++;return r.fulfill({status:404});});
    await seekTo(30*6000+900);await says("could not be loaded");
    const asked=requests;
    await page.evaluate(()=>dispatchEvent(new Event("resize")));
    await page.waitForTimeout(500);
    assert.equal(requests,asked,"A missing file must not be asked for again on every redraw");
    assert.equal(await page.getAttribute("body","data-ready"),"yes");
    await seekTo(10*6000+900);await waitAt(10*6000+900);
    assert.equal(await page.innerText("#status"),"");
    assert.equal(await page.isVisible("#retry"),false);
    await seekTo(30*6000+900);await says("could not be loaded");
    await page.unroute(second(30));
    await click("retry");await waitAt(30*6000+900);
    // The performance that plays survives one that cannot be had.
    await page.route("**/gold-concert/overview-*.bin",r=>r.fulfill({status:404}));
    await page.focus("#material");await page.keyboard.press("Enter");
    await says("this one stays");
    assert.equal(await page.getAttribute("#material","aria-pressed"),"false");
    assert.equal(await page.evaluate(()=>document.activeElement.id),"material");
    await page.unroute("**/gold-concert/overview-*.bin");
    await page.focus("#seek");await page.keyboard.press("ArrowRight");await waitAt(31*6000+900);
    assert.equal(await page.getAttribute("#seek","aria-valuetext"),"0:31");
    await page.keyboard.press("PageDown");await waitAt(21*6000+900);
    await page.keyboard.press("Space");
    await page.waitForFunction(()=>+document.body.dataset.frame>21*6000+1500);
    await page.evaluate(()=>window.speaker.suspend());await says("interrupted");
    assert.equal(await page.getAttribute("#play","aria-label"),"Play");
    const rest=await at();
    await page.keyboard.press("Space");
    await page.waitForFunction(j=>+document.body.dataset.frame>j+600,rest);
    assert.equal(await page.innerText("#status"),"");
    await page.keyboard.press("Space");
    assert.equal(await page.getAttribute("#play","aria-label"),"Play");
    assert.deepEqual(errors,[]);
    console.log("PASS lost line, missing files, keys and an interruption");
  }
  // Replay the short, independently checked near-mic solves on the same
  // canvas. Hash what is actually submitted, including every ring-down.
  await page.goto(url+"?breath",{waitUntil:"domcontentloaded"});
  await ready("concert");
  const trialReady=()=>page.waitForSelector("#hear-b:enabled",{timeout:25000});
  await trialReady();
  const resting=await at(),lab=page.locator("#breath-lab");
  // The lab covers the label. Change the picture outside and come back.
  await click("leave-lab");await cinematic();
  await click("breathe");await trialReady();
  const canvas=await page.locator("#stage canvas").elementHandle();
  const compare=async(bar,hashes)=>{
    if(bar)await page.locator(`[data-phrase="${bar}"]`).click();
    await trialReady();
    if(bar)assert.match(await page.innerText("#question"),bar===26?/forked C fall to B/:/two high Bs/);
    assert.equal(await lab.evaluate(d=>d.scrollWidth<=d.clientWidth),true);
    await page.waitForTimeout(220);
    await lab.screenshot({path:prefix+"-breath"+bar+".png"});
    for(const [i,letter] of ["a","b"].entries()){
      const n=await page.evaluate(()=>window.played.length);
      await click("hear-"+letter);
      await page.waitForFunction(n=>window.played[n]?.sha,n);
      const event=await page.evaluate(n=>window.played[n],n);
      assert.ok(event.direct&&!event.loop&&event.rate===48000&&event.pitch===1&&event.offset===0);
      assert.equal(event.n,bar?96000:76800);
      assert.deepEqual(event.sha,[hashes[i]]);
      assert.equal(await lab.getAttribute("data-branch"),letter.toUpperCase());
    }
    await click("quiet");await click("release");
    const j=Number(await lab.getAttribute("data-sample"));
    await click("later");assert.equal(Number(await lab.getAttribute("data-sample")),j+1);
    await click("earlier");assert.equal(Number(await lab.getAttribute("data-sample")),j);
    await click("inspect-a");await click("inspect-b");
    assert.equal(Number(await lab.getAttribute("data-sample")),j);
    assert.match(await page.innerText("#at-sample"),/48 kHz/);
    if(bar){
      for(const [i,delay] of (bar===26?[8,19,40,78]:[4,16,37,78]).entries()){
        await page.locator("#arrival-buttons button").nth(i).click();
        assert.equal(Number(await lab.getAttribute("data-sample")),j-20*128+delay);
        const delta=Number((await page.innerText("#arrival-info")).match(/is (\S+) Pa/)?.[1]);
        assert.ok(Number.isFinite(delta)&&delta!==0);
        await click("earlier");
        assert.match(await page.innerText("#arrival-info"),/is 0 Pa/);
      }
      await click("release");
    }
    await click("drift");await page.waitForFunction(j=>+document.querySelector("#breath-lab").dataset.sample>j,j);
    await click("drift");
    for(const view of ["edge","holes","mouth","column"]){
      await page.locator(`[data-cut="${view}"]`).click();
      if(view==="mouth"){
        await click("release");
        assert.match(await page.innerText("#field-key"),/Tongue gap/);
        if(bar){
          assert.match(await page.innerText("#field-key"),/gap 0\.00 mm²/);
          await click("inspect-a");
          assert.ok((await page.innerText("#field-key")).includes(bar===26?"gap 109.82 mm²":"gap 109.84 mm²"));
          await click("inspect-b");
        }
      }
    }
    assert.equal(await canvas.getAttribute("data-renderer"),expected);
  };
  assert.match(await page.innerText("#verdict"),/863 Hz and 1656 Hz/);
  await compare(0,["af8c69f552862a7816663250045ac6a49ed58e1a8634db0c2fed9cb42f4bbc32",
    "f6afd0bf4ba7f4356afd32b2042f89307ce2cc73217c71eb0cb70c11dafff666"]);
  await page.locator("#drive").press("Home");await trialReady();
  assert.match(await page.innerText("#verdict"),/converge/);
  await compare(26,["e29e425a7bf32080bcbcfb7ccec3750c8c8e6509d66bed174fd8d2e33fe44642",
    "6a49d2c52c445e3a38e9a0f39ff7a2925b4cf3fd29eb3ffe3942ac3a0fa93a21"]);
  await page.locator("#depth").press("Home");await trialReady();
  assert.match(await page.innerText("#verdict"),/Every microphone sample matches/);
  assert.equal(await page.isVisible("#arrivals"),false);
  await compare(58,["d1b45f278dafee9188766f4164021e7f30230888344fe0438a8909f6119f1f14",
    "fa2cee0a35837d599b932dc9ea91b5a230a7ddc52321e65ce40997c4d45972df"]);
  await click("leave-lab");assert.equal(await at(),resting);
  assert.equal(await canvas.evaluate(c=>c===document.querySelector(".bench #stage canvas")),true);
  await click("breathe");await page.locator("#hold").press("End");
  await page.keyboard.press("Escape");await lab.waitFor({state:"hidden"});
  await click("play");await page.waitForFunction(()=>+document.body.dataset.frame>500);await click("play");
  assert.deepEqual(errors,[]);
  console.log("PASS breath lab, six exact buffers, both clocks and shared 3D stage");
  await page.goto(url+"?bar=12&player=mouth",{waitUntil:"domcontentloaded"});
  await ready("concert");await waitAt(bar12Start*16);
  assert.equal(await page.getAttribute("body","data-lens"),"player");
  await page.locator('[data-region="mouth"][aria-pressed="true"]').waitFor();
  assert.equal(await page.locator("#bar").inputValue(),"12");
  assert.equal(await page.innerText("#symbol"),"F♯5");
  assert.equal(await page.getAttribute("#play","aria-label"),"Play");
  // Open from below the fold. In Explorer the frame is the height of
  // the whole study, so centring within the frame can hide Roll behind
  // the sticky family tabs even though the button is visible to the child.
  if(!remote||new URL(url).hostname==="frankensim.org"){
    await page.goto(new URL(remote?"/instrument-tests/#/f/tin-whistle/studio":"/embed",url).href,
      {waitUntil:"domcontentloaded"});
    const embedded=page.frameLocator("#tin-whistle-studio");
    await embedded.locator("body[data-ready=yes]").waitFor({timeout:60000});
    const shape=embedded.locator("#shape");
    await shape.evaluate(b=>b.scrollIntoView({block:"center",behavior:"instant"}));
    await shape.click();
    await embedded.locator("#as-edited:enabled").waitFor();
    const fits=()=>page.waitForFunction(()=>{
      const frame=document.querySelector("#tin-whistle-studio");
      const box=frame.contentDocument.querySelector("#workshop").getBoundingClientRect();
      const y=frame.getBoundingClientRect().top+box.top;
      return box.height>0&&y>=document.querySelector("nav.tabs").getBoundingClientRect().bottom-1&&
        y+box.height<=innerHeight+1;
    },null,{timeout:6000});
    await fits();
    await embedded.locator('[data-mode="pair"]').click();
    await embedded.locator("#as-edited:enabled").waitFor();
    await page.screenshot({path:prefix+"-embedded.png"});
    await page.setViewportSize({width:320,height:568});
    await fits();
    await embedded.locator('[data-mode="lift"]').click();
    await embedded.locator("#as-edited:enabled").waitFor();
    await fits();
    await embedded.locator("#done").click();
    await embedded.locator("#workshop").waitFor({state:"hidden"});
    assert.deepEqual(errors,[]);
    console.log("PASS embedded workshop");
  }
  console.log("PASS",engine,expected);
}finally{await browser?.close();server.close();}
