// G3. Use a built studio over HTTP so every edition, decoder, worklet
// and drawing surface runs on its actual production path.
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {silenceSpeakers} from "./silent-speakers.mjs";

const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const url=process.argv[2];
assert.ok(url,"Pass a piano studio URL");
const browser=await chromium.launch({executablePath:process.env.CHROME,
  args:["--mute-audio","--renderer-process-limit=1","--enable-unsafe-webgpu","--use-angle=metal"]});
try {
  const page=await browser.newPage({viewport:{width:1100,height:850},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const errors=[];
  await page.addInitScript(silenceSpeakers);
  page.on("pageerror",e=>errors.push(e.message));
  page.on("response",r=>{if(r.status()>=400)errors.push(r.url()+" "+r.status());});
  const click=id=>page.click("#"+id);
  const sample=async()=>Number(await page.innerText("#sample"));
  const ready=()=>page.waitForFunction(()=>document.querySelector("#state").textContent==="Ready");
  const painted=(lens,expected)=>page.waitForFunction(([l,n])=>{
    const c=document.querySelector("#stage canvas").dataset;
    return c.ready===l&&c.sample===document.querySelector("#sample").textContent&&
      (n===undefined||Number(c.sample)===n);
  },[lens,expected]);
  const options=id=>page.locator("#"+id+" option").evaluateAll(items=>items.map(i=>i.value));
  await page.goto(url);
  await ready();await painted("grand");
  await click("inspect");
  await page.waitForFunction(()=>Number(document.querySelector("#sample").textContent)>0);
  await painted("action");
  const peak=await sample();
  assert.ok(peak>0);
  assert.match(await page.innerText("#metrics"),/Peak load\s+[1-9][\d.]* N/);
  await click("more");await painted("action",peak+1);
  await click("less");await painted("action",peak);
  // A single compression can occur twice. Check that both sides of the
  // hysteresis loop select the right direction of hammer travel.
  const tool=name=>page.getByRole("button",{name,exact:true}).click();
  await tool("Felt loop");
  await page.waitForFunction(()=>document.querySelector("#metrics").textContent.includes("Crown speed"));
  const plot=await page.locator("#plot").boundingBox();
  for(const [y,sign] of [[.1,-1],[.9,1]]){
    await page.mouse.click(plot.x+plot.width*.63,plot.y+plot.height*y);
    await page.waitForFunction(([s,d])=>d*(Number(document.querySelector("#sample").textContent)-s)>0,[peak,sign]);
    await painted("action");
    const speed=/Crown speed\s+(-?[\d.]+) m\/s/.exec(await page.innerText("#metrics"));
    assert.ok(speed&&Number(speed[1])*sign<0,"selected the wrong side of the felt loop");
  }
  await tool("Peak");await painted("action",peak);
  await tool("Bridge");
  await page.waitForFunction(()=>document.querySelector("#plotName").textContent==="Elastic power");
  assert.match(await page.innerText("#metrics"),/Peak magnitude\s+0*\.?0*[1-9][\d.]* W/);
  // Hold the instant constant while changing fingers. A free digit
  // must not inherit the striking finger's pressure or force trace.
  await click("view-touch");await painted("touch",peak);
  assert.equal((await options("finger")).length,11);
  await tool("Pad close-up");
  await page.waitForFunction(()=>document.querySelector("#metrics").textContent.includes(" kPa"));
  await painted("touch",peak);
  const contact=await page.innerText("#metrics");
  const area=Number(/Contact area\s+([\d.]+) mm²/i.exec(contact)?.[1]);
  const pressure=Number(/Mean pressure\s+([\d.]+) kPa/i.exec(contact)?.[1]);
  const load=Number.parseFloat(await page.innerText("#plotValue"));
  // G0. Recover the actual force from independently rounded readouts.
  assert.ok(area>0&&pressure>0&&Math.abs(area*pressure/1000-load)<.051+.00005*(area+pressure),contact);
  await page.selectOption("#finger","-2");
  await page.waitForFunction(()=>document.querySelector("#legend").textContent==="Left index · Lifted");
  assert.equal(await page.innerText("#plotName"),"Finger lifted");
  assert.equal(Number.parseFloat(await page.innerText("#plotValue")),0);
  assert.match(await page.innerText("#metrics"),/Mean pressure\s+—/i);
  await tool("Whole hand");
  await page.waitForFunction(()=>document.querySelector("#metrics").textContent.includes("Key travel"));
  await painted("touch",peak);
  await page.selectOption("#finger","5");
  await page.waitForFunction(()=>document.querySelector("#legend").textContent==="Right little · G5");
  assert.ok(Number.parseFloat(await page.innerText("#plotValue"))>0);
  await click("view-hands");await painted("hands",peak);
  assert.equal(await page.inputValue("#finger"),"5");
  await page.selectOption("#finger","");
  await click("view-room");await painted("room");
  const seats=await options("mic"),editions=await options("edition");
  assert.ok(seats.includes("direct")&&seats.includes("hall"));
  for(const mic of seats){
    await page.selectOption("#mic",mic);await ready();
    assert.equal(await sample(),peak,"listener change moved the strike");
    await page.waitForFunction(()=>document.querySelector("#metrics").textContent.includes(" Pa"));
  }
  await click("view-pedal");
  for(const edition of [...editions,"grand"]){
    if(await page.inputValue("#edition")!==edition)await page.selectOption("#edition",edition);
    await ready();await painted("pedal");
    assert.equal(await sample(),peak);
    assert.equal(await page.inputValue("#edition"),edition);
    if(edition==="dry")assert.match(await page.innerText("#metrics"),/Pedal dip\s+0\.00 mm/);
  }
  await click("nextBar");
  await page.waitForFunction(n=>Number(document.querySelector("#sample").textContent)>n,peak);
  await painted("pedal");
  assert.ok(await sample()>peak);
  assert.deepEqual((await options("bar")).map(Number),
    Array.from({length:205},(_,i)=>i).filter(i=>i!==90&&i!==91));
  // The left hand finishes bar 26 after the right hand starts 27.
  // Neither this overlap nor the pickup should send the counter back.
  for(const n of [2821920,2825760]){
    await page.locator("#seek").evaluate((e,s)=>{
      e.value=String(s);e.dispatchEvent(new Event("input"));e.dispatchEvent(new Event("change"));
    },n);
    await painted("pedal",n);
    assert.equal(await page.inputValue("#bar"),"27");
  }
  const mark=await sample();
  // Hold one note across startup. A second tap released before the
  // worker starts must not be played as part of that chord.
  let release;
  const start=new Promise(resolve=>{release=resolve;});
  const worker="**/live-*/piano/worker.js";
  await page.route(worker,async route=>{await start;await route.continue();},{times:1});
  const requested=page.waitForRequest(worker);
  await click("perform");
  const base=new URL(".", (await requested).url());
  assert.match(base.pathname,/\/assets\/live-[0-9a-f]{20}\/piano\/$/);
  const binary=page.waitForResponse(new URL("engine_bg.wasm",base).href);
  await page.keyboard.down("a");
  await page.keyboard.press("d");
  assert.deepEqual(await page.locator(".keys .down").evaluateAll(keys=>keys.map(k=>k.dataset.key)),["60"]);
  release();
  await page.waitForFunction(()=>document.querySelector("#liveState")?.textContent.includes("Ready"));
  assert.ok((await binary).ok());
  await page.waitForFunction(()=>/Moving strings\s*[1-9]/.test(document.querySelector("#metrics").innerText));
  await page.keyboard.up("a");
  await page.setViewportSize({width:390,height:840});
  await click("wide");
  // Glissando owns direct drags on the keys. The range must still reach
  // both ends of the keyboard when its native scrollbar is hidden.
  for(const [arrow,key] of [["Home",21],["End",108]]){
    await page.locator("#keyRange").press(arrow);
    const box=await page.locator('[data-key="'+key+'"]').boundingBox();
    assert.ok(box&&box.x>=0&&box.x+box.width<=390&&box.y>=0&&box.y+box.height<=840);
  }
  await click("wide");await click("perform");await painted("grand");
  await click("wide");
  const stage=await page.locator("#stage").boundingBox(),deck=await page.locator(".deck").boundingBox();
  assert.ok(stage&&deck&&stage.height>700&&Math.abs(stage.y+stage.height-deck.y)<2,
    "enlarged scene should fill the space above transport");
  await click("wide");await page.setViewportSize({width:1100,height:850});
  assert.equal(await sample(),mark,"live keyboard changed the score position");
  // The preceding motion page and audio block are needed for analysis
  // across the seam. A page number passed as a sample only fetches page 0.
  const neighbor=Promise.all(["p143","direct143"].map(key=>page.waitForResponse(r=>
    r.url().includes("/grand/"+key+"-")&&r.ok())));
  const last=await page.locator("#seek").evaluate(e=>{
    e.value=String(Number(e.max)-24000);
    e.dispatchEvent(new Event("input"));e.dispatchEvent(new Event("change"));
    return Number(e.max);
  });
  await neighbor;
  await page.waitForFunction(n=>Number(document.querySelector("#sample").textContent)===n,last-24000);
  await click("go");
  await page.waitForFunction(n=>Number(document.querySelector("#sample").textContent)===n,last);
  await ready();await painted("grand");
  assert.equal(last,27813599);assert.deepEqual(errors,[]);
  console.log({renderer:await page.innerText("#renderer"),peak,seats,editions,mark,last});
} finally {await browser.close();}
