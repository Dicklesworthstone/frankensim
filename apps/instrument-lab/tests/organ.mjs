// node tests/organ.mjs <staged directory> <chromium|webkit> <new screenshot prefix> [public URL]
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {createServer} from "node:http";
import {createReadStream,existsSync,readFileSync} from "node:fs";
import {extname,resolve,sep} from "node:path";
import {createHash} from "node:crypto";
import {execFileSync} from "node:child_process";
import {silenceSpeakers} from "./silent-speakers.mjs";

const [dir,engine,prefix,url]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const phone=engine==="webkit";
const types={".js":"text/javascript",".css":"text/css",".html":"text/html",".woff2":"font/woff2",".flac":"audio/flac"};
// The first 4 MB of these files arrive, the rest never does.
const stuck=new Set(),dropped=[];
const server=createServer((req,res)=>{
  const name=new URL(req.url,"http://localhost").pathname;
  const path=resolve(dir,"."+(name==="/"?"/index.html":name));
  if(!path.startsWith(resolve(dir)+sep)||!existsSync(path)) return res.writeHead(404).end();
  res.setHeader("Content-Type",types[extname(path)]||"application/octet-stream");
  if(stuck.has(name)){
    res.on("close",()=>dropped.push(name));
    return createReadStream(path,{end:4e6}).pipe(res,{end:false});
  }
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
  // WebKit has no --mute-audio, and the live console is not a buffer source.
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(()=>{
    // Hash every sample sent directly to the destination. Silence only
    // the test sink to leave the host's audio state untouched.
    window.starts=[];
    window.stops=0;
    const stop=AudioBufferSourceNode.prototype.stop;
    AudioBufferSourceNode.prototype.stop=function(...args){
      window.stops++;
      return stop.apply(this,args);
    };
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
      window.audioClock=this.context;
      const item={when:args[0],offset:args[1],direct:this.direct,rate:this.buffer.sampleRate,
        repeat:this.loop,from:this.loopStart,to:this.loopEnd,
        samples:this.buffer.length,speed:this.playbackRate.value,channels:this.buffer.numberOfChannels};
      window.starts.push(item);
      const channels=Array.from({length:item.channels},(_,i)=>this.buffer.getChannelData(i));
      // Positive PCM can decode with either 32767 or 32768 as the divisor.
      // At these peaks both round-trip exactly at the original precision.
      const pcm=new Int16Array(item.samples*item.channels);
      for(let i=0;i<item.samples;i++)for(let k=0;k<item.channels;k++)
        pcm[i*item.channels+k]=Math.round(channels[k][i]*32768);
      // A recording still arriving plays in pieces, the last of them from the
      // whole buffer. One that goes on where the piece before it ends on the
      // audio clock belongs to the same press of the button.
      const last=window.starts.at(-2);
      item.head=!last||last.samples===8736000||item.when!==last.when+last.samples/last.rate;
      if(item.samples<8736000)item.begins=Array.from(pcm.subarray(0,4800*item.channels));
      crypto.subtle.digest("SHA-256",pcm).then(d=>{
        item.hash=Array.from(new Uint8Array(d),v=>v.toString(16).padStart(2,"0")).join("");
      });
      return start.apply(this,args);
    };
  });
  const at=Date.now();
  const base=url||"http://127.0.0.1:"+server.address().port+"/";
  async function visit(query=""){
    await page.goto(base+query);
    if(phone)await page.getByRole("button",{name:/Load performance .* MB/}).click();
  }
  await visit();
  await page.waitForFunction(()=>!document.querySelector("#gpu").textContent.startsWith("Starting") ||
    document.querySelector("#status").textContent.includes("Could not"));
  const renderer=await page.innerText("#gpu");
  assert.ok(await page.evaluate(()=>{
    const controls=document.querySelector(".deck").getBoundingClientRect();
    return controls.top>=0 && controls.bottom<=innerHeight &&
      controls.bottom<=document.querySelector("#lenses").getBoundingClientRect().top;
  }),"Playback and bar selection should be visible above the views");
  console.log(engine,browser.version(),renderer,await page.innerText("#status"),"ready ms",Date.now()-at);
  const shot=async id=>{
    await page.waitForSelector('#organ[aria-busy="false"]');
    await page.waitForTimeout(230);
    await page.screenshot({path:prefix+"-"+id+".png",fullPage:true});
  };
  await page.click("#play");
  await page.waitForFunction(()=>Number(document.querySelector("#seek").value)>.2);
  await page.click("#play");
  await page.click('[data-at="21"]');
  await page.locator("#seek").evaluate(el=>{el.value="21.15";el.dispatchEvent(new Event("input"));});
  await shot("organ");
  assert.equal(await page.innerText("#step"),"21.15 s");
  const switcher=page.locator("#gpu.recital-choice");
  if(await switcher.count()&&await page.evaluate(async()=>!!await navigator.gpu?.requestAdapter())){
    const starts=await page.evaluate(()=>window.starts.length);
    await switcher.press("Enter");
    await page.waitForSelector(".recital-film:visible");
    assert.match(await switcher.innerText(),/WebGPU/);
    await page.click('[data-lens="spectrum"]');
    await page.waitForSelector('#organ[aria-busy="false"]');
    assert.equal(await page.locator(".recital-film").isVisible(),false);
    assert.equal(await switcher.isVisible(),false);
    await page.click('[data-lens="organ"]');
    await page.waitForSelector(".recital-film:visible");
    await switcher.press("Space");
    await page.waitForSelector(".recital-film",{state:"detached"});
    assert.equal(await switcher.innerText(),renderer);
    assert.equal(await page.innerText("#step"),"21.15 s");
    assert.equal(await page.evaluate(()=>window.starts.length),starts);
  }
  await page.click("#maker");
  await page.waitForSelector('#organ[data-framing="10"]');
  await shot("maker");
  assert.equal(await page.innerText("#step"),"21.15 s");
  assert.equal(await page.getAttribute("#maker","aria-pressed"),"true");
  await page.click("#home");
  await page.click("#recital");
  await page.waitForFunction(()=>document.querySelector("#organ").clientWidth>innerWidth*.95);
  await shot("recital");
  await page.keyboard.press("Escape");
  await page.waitForSelector(".inspector:visible");
  assert.equal(await page.getAttribute("#recital","aria-pressed"),"false");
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
  for(const [u,v] of [[.51,.33],[.50,.26],[.52,.39],[.48,.415],[.50,.385]]){
    await page.mouse.click(rect.x+rect.width*u,rect.y+rect.height*v);
    if(await page.isVisible("#attack"))break;
  }
  assert.ok(await page.isVisible("#attack"));
  const locked=await page.innerText("#pin span");
  await page.click("#focusPipe");
  await shot("lip");
  await page.click("#attack");
  await page.waitForFunction(()=>document.querySelector("#step").textContent!=="21.15 s");
  assert.equal(await page.innerText("#pin span"),locked);
  await page.click("#unpin");
  await page.click('[data-at="21"]');
  await page.click("#play");
  const meta=id=>JSON.parse(readFileSync(resolve(dir,id,"take.json"),"utf8"));
  const gold=meta("gold"),original=meta("warm"),tin=meta("tin");
  const warm=original.take.slice(0,16);
  assert.equal(await page.textContent("#digest"),tin.take.slice(0,16));
  const rest=["nave","pedal","right","left","foundation","octaves","larigot","flute",
    "stop0","stop1","stop2","stop3","stop4","trio","loft"];
  const changes=[["room","direct"],["room","chamber"],["air","warm"],["room","direct"],["room","chamber"],["air","cold"],
    ...["direct",...rest].map(id=>["room",id]),["air","warm"],...rest.map(id=>["room",id])];
  for(const [field,id] of changes) {
    // Count new recordings. The old one can add a piece while it plays on.
    const before=await page.evaluate(()=>starts.filter(s=>s.head).length);
    const now=Date.now();
    await page.selectOption("#"+field,id);
    await page.waitForFunction(n=>starts.filter(s=>s.head)[n]?.hash,before);
    const actual=await page.textContent("#digest");
    assert.equal(actual,meta(await page.inputValue("#air")).take.slice(0,16),id+" "+actual);
    console.log(id,"switch and hash ms",Date.now()-now);
  }
  await page.click("#play");
  await page.click('[data-at="167"]');
  await page.waitForFunction(()=>document.querySelector("#step").textContent==="167.00 s");
  const pieces=await page.evaluate(()=>window.starts);
  const starts=pieces.filter(s=>s.head);
  console.log("starts",starts.map(s=>[s.offset,s.samples,s.hash?.slice(0,12)]),"in",pieces.length,"pieces");
  const paths=["tin/loft","tin/loft","tin/direct","tin/chamber","warm/chamber","warm/direct","warm/chamber",
    ...["chamber","direct",...rest].map(id=>"cold/"+id),
    ...["loft",...rest].map(id=>"warm/"+id)];
  assert.equal(starts.length,paths.length);
  // The whole recording, or pieces of it that follow each other without a gap.
  function match(path,...parts) {
    const bytes=execFileSync("ffmpeg",["-nostdin","-v","error","-threads","1","-i",resolve(dir,path+".flac"),
      "-f","s16le","-"],{maxBuffer:40000000});
    const channels=/direct|chamber/.test(path)?1:2,size=2*channels;
    assert.equal(bytes.length,8736000*size);
    let from,first;
    for(const s of parts){
      assert.ok(s.direct && s.rate===48000 && s.speed===1);
      assert.equal(s.channels,channels);
      if(s.samples===8736000){
        if(from!==undefined)assert.equal(Math.round(s.offset*48000)*size,from,path);
        from=0;
      }else from??=bytes.indexOf(Buffer.from(Int16Array.from(s.begins).buffer));
      assert.ok(from>=0 && from%size===0,path);
      first??=from/size;
      const to=from+s.samples*size;
      assert.equal(s.hash,createHash("sha256").update(bytes.subarray(from,to)).digest("hex"),path);
      from=to;
    }
    // The frame of the recording that the first part begins with.
    return first;
  }
  starts.forEach((s,i)=>{
    const at=pieces.indexOf(s),next=starts[i+1];
    match(paths[i],...pieces.slice(at,next?pieces.indexOf(next):undefined));
  });
  console.log("Matched",new Set(paths).size,"distinct recordings across both air temperatures");
  await page.click('[data-at="21"]');
  await page.click("#voices button:first-child");
  await page.click('[data-lens="spectrum"]');
  await shot("spectrum");
  const rowTime=await page.locator("#spectrum").evaluate(canvas=>{
    const r=canvas.getBoundingClientRect();
    const top=Math.round(canvas.clientHeight*.56),height=canvas.clientHeight-33-top;
    const tap=new MouseEvent("click",{clientY:Math.round(r.top+top+.515*height)});
    const row=Math.floor(100*(tap.clientY-r.top-top)/height);
    canvas.dispatchEvent(tap);
    return (2100-row*3)/100;
  });
  await page.waitForFunction(t=>+document.querySelector("#seek").value===t,rowTime);
  await page.click('[data-lens="wind"]');
  // G3. The opening E-flat and the natural notes that follow must occupy
  // the same space. Resizing the stage also resets the listener's orbit.
  await page.waitForSelector('#organ[data-ready="wind"][aria-busy=false]');
  const windFrame=async seconds=>{
    await page.locator("#seek").evaluate((el,t)=>{
      el.value=String(t);el.dispatchEvent(new Event("input"));
    },seconds);
    await page.waitForFunction(t=>parseFloat(document.querySelector("#step").textContent)===t,seconds);
    return page.evaluate(()=>({
      notes:Array.from(document.querySelectorAll("#voices b"),b=>b.textContent).join(" "),
      heights:["#organ","#voices"].map(s=>document.querySelector(s).getBoundingClientRect().height)
    }));
  };
  const flat=await windFrame(.4),natural=await windFrame(3);
  assert.match(flat.notes,/♭/);
  assert.doesNotMatch(natural.notes,/[♭♯]/);
  assert.deepEqual(natural.heights,flat.heights,"Wind must keep its framing when the pitch labels change");
  await page.click("#try");
  await page.waitForFunction(()=>document.querySelector("#organ").dataset.ready==="wind"&&
    parseFloat(document.querySelector("#demand").textContent)>0);
  await shot("wind");
  const wind=async()=>page.evaluate(()=>({
    flow:parseFloat(document.querySelector("#demand").textContent),
    watts:parseFloat(document.querySelector("#inputPower").textContent),
    time:parseFloat(document.querySelector("#step").textContent),
    bars:Array.from(document.querySelectorAll("#shares span"),span=>parseFloat(span.style.width))
  }));
  const peak=await wind();
  assert.ok(peak.bars.filter(x=>x>0).length>=2);
  assert.ok(Math.abs(peak.bars.reduce((a,b)=>a+b)-100)<.01);
  assert.ok(peak.watts>0 && peak.watts<=.36*peak.flow+.01);
  for(let j=0;j<5;j++)await page.click("#back");
  await page.waitForFunction(t=>Math.abs(parseFloat(document.querySelector("#step").textContent)-t)<.001,peak.time-.05);
  const before=await wind();
  const rise=+(await page.textContent("#explain")).match(/rises by ([.\d]+) L\/s/)[1];
  assert.ok(rise>0&&Math.abs(peak.flow-before.flow-rise)<.016);
  await page.click("#leadIn");
  await page.waitForSelector('#play[aria-label="Pause"]');
  assert.ok(Math.abs((await page.evaluate(()=>window.starts.at(-1).offset))-Math.max(0,before.time-1.5))<.001);
  await page.click("#play");
  await page.click('[data-lens="organ"]');
  await page.click('[data-at="21"]');
  const ready=async()=>{
    await page.waitForSelector("#loop[aria-busy=false]");
    await page.waitForSelector('#organ[aria-busy=false]');
  };
  // G3. Cross a bar-loop boundary and change every lens on ONE source.
  // The presented pipe frame must follow Web Audio, even after a slow GPU frame.
  await page.click("#again");
  const bars=JSON.parse(readFileSync(resolve(dir,"warm/take.json"),"utf8")).bars;
  const end=bars[Number(await page.inputValue("#bars"))+3]/48000;
  await page.locator("#seek").evaluate((el,t)=>{
    el.value=String(t);el.dispatchEvent(new Event("input"));
  },end-.9);
  await page.click("#play");
  // A loop can play a copy of its bars. This is where in the piece it begins.
  const copied=async()=>{
    await page.waitForFunction(()=>starts.at(-1).repeat&&starts.at(-1).lead===undefined);
    await page.evaluate(end=>{const s=starts.at(-1);s.lead=end-s.to;},end);
  };
  await copied();
  const transport=()=>page.evaluate(()=>[starts.length,stops,document.querySelector("#play").getAttribute("aria-label"),
    document.querySelector("#again").getAttribute("aria-pressed"),audioClock.state]);
  const running=await transport();
  assert.deepEqual(running.slice(2),["Pause","true","running"]);
  const live=async lens=>{
    await page.waitForSelector('#organ[data-ready="'+lens+'"][data-tick][aria-busy=false]');
    const tick=await page.getAttribute("#organ","data-tick");
    await page.waitForFunction(previous=>{
      const {tick,pipe}=document.querySelector("#organ").dataset;
      const {from,to,when,offset,lead}=starts.at(-1);
      const expected=lead+from+(audioClock.currentTime-when+offset-from)%(to-from);
      return pipe&&tick!==previous&&Math.abs(+tick/100-expected)<.15&&
        Math.abs(parseFloat(document.querySelector("#step").textContent)-expected)<.15;
    },tick);
    assert.ok(await page.isHidden("#loop"));
  };
  const downloads=[];
  const record=req=>downloads.push(req.url());
  page.on("request",record);
  for(const lens of ["jet","bore","work","air","spectrum","wind","keys","organ"]){
    await page.click('[data-lens="'+lens+'"]');
    assert.deepEqual(await transport(),running,lens);
    if(["jet","bore","work","air"].includes(lens)){
      await live(lens);
      await shot("live-"+lens);
    }else if(lens==="spectrum")await page.waitForSelector("#spectrum:visible");
    else await page.waitForSelector('#organ[data-ready="'+lens+'"][aria-busy=false]');
  }
  await page.click("#maker");
  await page.waitForSelector('#maker[aria-pressed="true"]');
  assert.deepEqual(await transport(),running);
  await page.click("#maker");
  await page.waitForSelector('#organ[data-framing="0"]');
  assert.deepEqual(await transport(),running);
  await page.evaluate(()=>{
    for(const name of ["air","work","jet","organ","bore","jet"])
      document.querySelector('[data-lens="'+name+'"]').click();
  });
  await live("jet");
  assert.deepEqual(await transport(),running);
  page.off("request",record);
  assert.deepEqual(downloads.filter(url=>/\.(bin|flac)($|\?)/.test(url)),[]);
  assert.ok(await page.evaluate(()=>audioClock.currentTime-starts.at(-1).when>.9));
  console.log("All 8 views plus rapid switches on one uninterrupted looping source");
  await page.click("#play");
  await page.click("#study");
  await ready();
  await page.click("#play");
  await copied();
  await live("jet");
  await page.click("#play");
  await page.click("#again");
  await page.click('[data-lens="organ"]');
  await page.click('[data-at="21"]');
  for(const lens of ["keys","jet","bore","work","air"]){
    await page.click('[data-lens="'+lens+'"]');
    if(lens!=="keys")await ready();
    await shot(lens);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),lens);
    if(lens==="keys"){
      const keybed=page.locator("#organ");
      const box=await keybed.boundingBox();
      const knob={x:box.width*(phone?.236:.312),y:box.height*(phone?.225:.198)};
      for(const stop of ["stop4","loft"]){
        await keybed.click({position:knob});
        await page.waitForSelector('#play[aria-label="Pause"]:enabled');
        assert.equal(await page.inputValue("#room"),stop);
        await page.click("#play");
        if(stop==="stop4")await shot("solo");
      }
      await page.click('[data-at="21"]');
      await page.click("#again");
      await page.click("#play");
      await page.waitForFunction(()=>window.starts.at(-1).repeat);
      await page.click("#play");
      const loop=await page.evaluate(()=>window.starts.at(-1));
      assert.equal(loop.offset,loop.from);
      assert.ok(loop.to-loop.from>10 && loop.to-loop.from<14);
      await page.click("#again");
      await page.click('[data-at="21"]');
      continue;
    }
    if(lens==="bore"){
      await page.click("#arrivals button:first-child");
      const first=await page.inputValue("#sampletime");
      await page.click("#arrivals button:last-child");
      await page.waitForFunction(n=>document.querySelector("#sampletime").value!==n,first);
      console.log("bore",await page.innerText("#delay"));
    }
    if(lens==="work"){
      await page.click('#layers button:text-is("Phase")');
      await shot("phase");
    }
    await page.click("#layers button:last-child");
    await shot(lens+"-layer");
    assert.equal(await page.getAttribute("#layers button:last-child","aria-pressed"),"true");
    const n=+await page.inputValue("#sampletime");
    await page.click("#after");
    await page.waitForFunction(n=>+document.querySelector("#sampletime").value===n+1,n);
    await page.click("#prev");
    await page.waitForFunction(n=>+document.querySelector("#sampletime").value===n,n);
    await page.click("#try");
    if(lens==="work"){
      assert.match(await page.innerText("#traceLabel"),/Turbulence/);
      await shot("burst");
    }
    if(lens==="air"||lens==="bore"){
      await ready();
      assert.equal(await page.inputValue("#sample"),"307");
      await shot(lens+"-closed");
      await page.click("#try");
      await ready();
      assert.equal(await page.inputValue("#sample"),"191");
    }else await page.waitForFunction(n=>+document.querySelector("#sampletime").value!==n,n);
  }
  await page.click("#slow");
  const beforeMotion=await page.inputValue("#sampletime");
  await page.waitForFunction(v=>document.querySelector("#sampletime").value!==v,beforeMotion);
  await page.click("#slow");
  await page.selectOption("#sample","838");
  await ready();
  assert.equal(await page.inputValue("#sample"),"838");
  await page.click("#layers button:last-child");
  const sample=await page.inputValue("#sampletime");
  await page.selectOption("#air","cold");
  await page.waitForFunction(w=>document.querySelector("#digest").textContent!==w,warm);
  await ready();
  assert.equal(await page.inputValue("#sampletime"),sample);
  assert.equal(await page.getAttribute("#layers button:last-child","aria-pressed"),"true");
  await page.click("#hear");
  await page.waitForSelector('#play[aria-label="Pause"]');
  await page.click("#play");
  assert.equal(await page.getAttribute('[data-lens="organ"]',"aria-pressed"),"true");
  await page.click('[data-guide="loft"]');
  await page.waitForSelector('#play[aria-label="Pause"]');
  await page.waitForSelector('#voices button:last-child[aria-pressed="true"]');
  assert.match(await page.innerText("#rank"),/^4′/);
  await page.click("#play");
  await page.click('[data-guide="right"]');
  await page.waitForSelector('#play[aria-label="Pause"]');
  await page.waitForSelector('#voices button:first-child[aria-pressed="true"]');
  assert.match(await page.innerText("#rank"),/^8′/);
  assert.equal(await page.inputValue("#room"),"right");
  await page.click("#play");
  await page.locator("main > details:last-child summary").click();
  await page.click('[data-lab="quint"]');
  await page.waitForSelector('#play[aria-label="Pause"]');
  assert.equal(await page.inputValue("#room"),"right");
  assert.match(await page.innerText("#again"),/3–6/);
  for(const id of ["larigot","right"]){
    await page.click("#try");
    await page.waitForSelector('#play[aria-label="Pause"]');
    assert.equal(await page.inputValue("#room"),id);
  }
  await page.click('[data-lab="ice"]');
  await page.waitForSelector("#play:enabled");
  await shot("cadence");
  assert.equal(await page.inputValue("#room"),"loft");
  assert.equal(await page.inputValue("#seek"),"174.6");
  for(const temp of ["warm","cold"]){
    await page.click("#try");
    await page.waitForSelector("#play:enabled");
    assert.equal(await page.inputValue("#air"),temp);
    assert.equal(await page.inputValue("#seek"),"174.6");
  }
  await shot("weather");
  await page.evaluate(()=>location.hash="wind");
  await page.waitForSelector('[data-lens="wind"][aria-pressed=true]');
  await page.waitForFunction(()=>parseFloat(document.querySelector("#demand").textContent)>0);
  await page.evaluate(()=>location.hash="burst");
  await page.waitForSelector('[data-lens="work"][aria-pressed=true]');
  await ready();
  assert.match(await page.innerText("#traceLabel"),/Turbulence/);
  await page.evaluate(()=>location.hash="bore");
  await page.waitForSelector("#response:visible");
  await ready();
  const pressures=await page.innerText("#arrivals");
  const gaps=await page.innerText("#startGaps");
  const times=text=>Array.from(text.matchAll(/([\d.]+) ms/g),m=>Number(m[1]));
  function difference(text){
    const [a,b]=times(text);
    return Math.abs(a-b);
  }
  assert.ok(Math.abs(times(gaps)[1]-difference(pressures))<.016);
  await page.click("#jetStarts");
  assert.match(await page.innerText("#quantity"),/L\/s/);
  assert.ok(Math.abs(times(gaps)[0]-difference(await page.innerText("#arrivals")))<.016);
  assert.notEqual(await page.innerText("#arrivals"),pressures);
  await page.click("#arrivals button:first-child");
  await shot("jet-starts");
  await page.click("#boreStarts");
  assert.equal(await page.innerText("#arrivals"),pressures);
  assert.equal(await page.inputValue("#sample"),"307");
  assert.equal(await page.getAttribute("#play","aria-label"),"Play");
  await page.click('[data-lens="organ"]');
  await page.click("#plus");
  await page.click("#reset");
  assert.match(renderer,/WebGPU|WebGL 2 · Fast/);
  const shown=async take=>{
    await page.waitForSelector('#gold[aria-pressed="'+(take.stock==="gold")+'"]:enabled');
    await page.waitForFunction(hash=>{
      const c=document.querySelector("#organ");
      return c.dataset.shown===hash&&c.getAttribute("aria-busy")==="false";
    },take.take);
    assert.equal(await page.isVisible("#alloy"),!!take.sheet);
    assert.equal(await page.textContent("#digest"),take.take.slice(0,16));
  };
  await page.selectOption("#air","warm");
  await shown(original);
  await page.selectOption("#bars","7");
  await page.click("#prevBar");
  await page.waitForFunction(()=>document.querySelector("#bars").value==="6");
  await page.click("#nextBar");
  await page.waitForFunction(()=>document.querySelector("#bars").value==="7");
  await page.evaluate(()=>{for(let i=0;i<3;i++)document.querySelector("#nextBar").click();});
  await page.waitForFunction(()=>document.querySelector("#bars").value==="10");
  await page.selectOption("#bars","7");
  await page.click("#again");
  const loopSwitch=async (act,take,id)=>{
    const before=await page.evaluate(()=>starts.filter(s=>s.head).length);
    await act();
    await page.waitForFunction(n=>starts.filter(s=>s.head)[n]?.hash,before);
    await shown(take);
    const s=await page.evaluate(()=>starts.at(-1));
    // The whole recording repeats its bars, or a copy that holds these bars
    // while the rest of it still arrives.
    const base=match((take.stock??"warm")+"/"+id,s);
    const frame=t=>base+Math.round(t*48000*1e4)/1e4;
    assert.ok(s.repeat);
    assert.equal(frame(s.from),gold.bars[6]);
    assert.equal(frame(s.to),gold.bars[10]);
    assert.ok(s.offset>=s.from&&s.offset<s.to);
    assert.ok(base+s.samples>gold.bars[10]);
    await page.evaluate(t=>{starts.at(-1).lead=t;},base/48000);
  };
  await loopSwitch(()=>page.click("#play"),original,"loft");
  for(const take of [gold,tin])await loopSwitch(()=>page.click("#gold"),take,"loft");
  assert.equal(await page.innerText("#stock"),"Tin");
  const playing=await transport();
  await page.click("#shell");
  await live("bore");
  await page.click('[data-lens="organ"]');
  assert.deepEqual(await transport(),playing);
  for(const id of [...rest.filter(k=>k!=="loft"),"loft"]){
    await loopSwitch(()=>page.selectOption("#room",id),tin,id);
  }
  console.log("Matched all",Object.keys(tin.audio).length,"tin recordings");
  await loopSwitch(()=>page.click("#gold"),gold,"loft");
  assert.match(await page.innerText("#weight"),/\d+\.\d kg/);
  await shot("gold");
  for(const id of Object.keys(gold.audio).filter(k=>k!=="loft")){
    await loopSwitch(()=>page.selectOption("#room",id),gold,id);
    if(id==="larigot"){
      const solo=await transport();
      await page.click('[data-lens="bore"]');
      await live("bore");
      assert.equal(Math.floor(Number(await page.getAttribute("#organ","data-pipe"))/128),6);
      await page.click('[data-lens="organ"]');
      assert.deepEqual(await transport(),solo);
    }
  }
  console.log("Matched all",Object.keys(gold.audio).length,"gold recordings inside a four-bar loop");
  await page.click("#play");
  await page.click("#again");
  await page.selectOption("#room","loft");
  await page.waitForSelector("#gold:enabled");
  await page.click("#home");
  await page.click("#shell");
  await ready();
  assert.equal(await page.inputValue("#sample"),"307");
  assert.equal(await page.innerText("#layers button[aria-pressed=true]"),"Wall motion");
  await page.evaluate(()=>window.scrollTo(0,0));
  for(const id of ["inward","outward"]){
    // Keep the plots below the fold. Scrolling to them would trigger
    // a redraw and hide stale measurements in a paused study.
    await page.locator("#"+id).evaluate(button=>button.click());
    await page.waitForFunction(plus=>{
      const measured=document.querySelector("#metrics div:last-child").textContent;
      return parseFloat(measured.slice(6))*(plus?1:-1)>0;
    },id==="outward");
    const displacement=await page.locator(".plots output").nth(1).textContent();
    const inspector=await page.locator("#metrics div:last-child").textContent();
    assert.match(displacement,/ nm$/);
    assert.ok(Math.abs(parseFloat(displacement)-parseFloat(inspector.slice(6)))<.006);
  }
  await shot("walls");
  const wallFrame=await page.inputValue("#sampletime");
  const paired=async metal=>{
    await page.waitForFunction(m=>document.querySelector("#readHelp").textContent.includes("dashed "+m),metal);
    return parseFloat((await page.innerText("#readHelp")).match(/reads ([-.\d]+) nm/)[1]);
  };
  const tinValue=await paired("tin");
  const midWall=async()=>parseFloat(await page.locator(".plots output").nth(1).textContent());
  const goldValue=await midWall();
  assert.notEqual(tinValue,goldValue);
  await page.click("#gold");
  await shown(tin);
  await ready();
  assert.equal(await page.inputValue("#sampletime"),wallFrame);
  assert.equal(await paired("14K gold"),goldValue);
  assert.equal(await midWall(),tinValue);
  await shot("tin-wall");
  await page.selectOption("#air","warm");
  await shown(original);
  await ready();
  assert.equal(await page.inputValue("#sampletime"),wallFrame);
  assert.equal(await page.locator("#layers button").count(),3);
  await page.click("#gold");
  await shown(gold);
  await page.click("#shell");
  await ready();
  assert.equal(await page.inputValue("#sampletime"),wallFrame);
  await page.click("#after");
  await page.waitForFunction(f=>+document.querySelector("#sampletime").value===+f+1,wallFrame);
  await page.click("#try");
  await ready();
  assert.equal(await page.innerText("#layers button[aria-pressed=true]"),"Wall motion");
  await page.click("#inward");
  await shot("open");
  await page.selectOption("#sample","840");
  await ready();
  const frame=+await page.inputValue("#sampletime");
  await page.click("#rank");
  await ready();
  assert.equal(await page.inputValue("#sample"),"72");
  assert.equal(await page.innerText("#layers button[aria-pressed=true]"),"Wall motion");
  assert.equal(+await page.inputValue("#sampletime"),frame);
  await page.evaluate(()=>{for(let i=0;i<7;i++)document.querySelector("#after").click();});
  await page.waitForFunction(f=>+document.querySelector("#sampletime").value===f+7,frame);
  for(const lens of ["jet","work","air","keys","wind","spectrum","organ"]){
    await page.click('[data-lens="'+lens+'"]');
    if(["jet","work","air"].includes(lens))await ready();
    await shot("gold-"+lens);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),lens);
  }
  await visit("?gold=1");
  await shown(gold);
  await page.selectOption("#air","cold");
  await shown(meta("cold"));
  assert.deepEqual(errors,[]);
  if(!url){
    // A slow material change must still allow a pause. Hold the real
    // request, then let it finish and check that it cannot restart audio.
    let release;
    const held=new Promise(resolve=>{release=resolve;});
    await page.route("**/gold/loft.flac",async route=>{await held;await route.continue();});
    await visit();
    await shown(tin);
    const pending=page.waitForRequest("**/gold/loft.flac");
    // Switch before the first resume() promise can settle. Use a real
    // Play gesture and the same suspended context the page starts with.
    await page.evaluate(()=>document.querySelector("#play").addEventListener("click",()=>{
      document.querySelector("#gold").click();
    },{once:true}));
    await page.click("#play");
    await pending;
    try {
      assert.ok(await page.isEnabled("#play"));
      await page.waitForFunction(()=>starts.length && audioClock.currentTime>starts[0].when+.1);
      await page.click("#play");
    } finally {release();}
    await shown(gold);
    assert.equal(await page.getAttribute("#play","aria-label"),"Play");
    assert.equal(await page.evaluate(()=>starts.filter(s=>s.head).length),1);
    await page.unroute("**/gold/loft.flac");
    await page.selectOption("#air","cold");
    await shown(meta("cold"));
    // An attack from another temperature must never light a different instrument.
    await page.route("**/cold/p*.bin",route=>{
      const name=new URL(route.request().url()).pathname.split("/").pop();
      return route.fulfill({path:resolve(dir,"warm",name)});
    });
    await page.click("#voices button:last-child");
    await page.click("#study");
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("Attack data could not"));
    assert.equal(await page.getAttribute('[data-lens="organ"]',"aria-pressed"),"true");
    // A swapped field file must leave playback unavailable.
    await page.route("**/tin/overview.bin",route=>route.fulfill({path:resolve(dir,"gold/overview.bin")}));
    await visit();
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("Could not verify"));
    assert.ok(await page.isDisabled("#play"));
    await page.route("**/gold/overview.bin",route=>route.fulfill({path:resolve(dir,"tin/overview.bin")}));
    await visit("?gold=1");
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("Could not verify"));
    assert.ok(await page.isDisabled("#play"));
    await page.unroute("**/gold/overview.bin");
    await page.click("#retry");
    await shown(gold);
    // A swapped recording can begin. Its digest stops it, and Play asks for it again.
    await page.unroute("**/tin/overview.bin");
    await page.route("**/tin/loft.flac",route=>route.fulfill({path:resolve(dir,"gold/loft.flac")}));
    await visit();
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("did not arrive whole"));
    assert.equal(await page.getAttribute("#play","aria-label"),"Play");
    await page.unroute("**/tin/loft.flac");
    await page.click("#play");
    await page.waitForFunction(()=>starts.length&&audioClock.currentTime>starts.at(-1).when+.1);
    assert.doesNotMatch(await page.innerText("#status"),/did not arrive/);
    // A call takes the sound away. Play goes on from the same place.
    await page.evaluate(()=>audioClock.suspend());
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("interrupted"));
    assert.equal(await page.getAttribute("#play","aria-label"),"Play");
    const rest=+await page.inputValue("#seek");
    await page.click("#play");
    await page.waitForFunction(t=>+document.querySelector("#seek").value>t+.3,rest);
    assert.ok(+await page.inputValue("#seek")<rest+5);
    assert.doesNotMatch(await page.innerText("#status"),/interrupted/);
    // The nave is only partly here. Its bars loop all the same, and it stops
    // downloading once two other rooms have been chosen after it.
    stuck.add("/tin/nave.flac");
    const seat=async name=>{
      await page.selectOption("#room",name);
      await page.waitForFunction(()=>!document.querySelector("#gold").disabled);
      assert.equal(await page.getAttribute("#play","aria-label"),"Pause");
    };
    await seat("nave");
    await page.click("#again");
    await page.waitForFunction(()=>starts.at(-1).repeat&&audioClock.currentTime>starts.at(-1).when+.1);
    assert.doesNotMatch(await page.innerText("#status"),/Opening/);
    await seat("chamber");
    assert.deepEqual(dropped,[]);
    await seat("direct");
    for(let i=0;i<50&&!dropped.length;i++)await page.waitForTimeout(100);
    assert.deepEqual(dropped,["/tin/nave.flac"]);
    // The gold take never arrives as far as this place, so tin plays on. A
    // pause ends the wait, and Play is free again.
    stuck.add("/gold/direct.flac");
    await page.locator("#seek").evaluate(el=>{el.value="165";el.dispatchEvent(new Event("input"));});
    await page.waitForFunction(()=>+document.querySelector("#seek").value>165.2);
    const asked=page.waitForResponse("**/gold/direct.flac");
    await page.click("#gold");
    await asked;
    await page.waitForTimeout(1500);
    assert.equal(await page.isDisabled("#gold"),true);
    assert.equal(await page.getAttribute("#play","aria-label"),"Pause");
    await page.click("#play");
    await shown(gold);
    assert.equal(await page.isEnabled("#play"),true);
    assert.equal(await page.getAttribute("#play","aria-label"),"Play");
    assert.deepEqual(errors,[]);
  }
} finally {await browser?.close();server.close();}
