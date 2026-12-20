// G3. Use a built studio over HTTP so every edition, decoder, worklet
// and drawing surface runs on its actual production path.
import assert from "node:assert/strict";
import {createRequire} from "node:module";

const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const url=process.argv[2];
assert.ok(url,"Pass a piano studio URL");
const browser=await chromium.launch({executablePath:process.env.CHROME,
  args:["--mute-audio","--renderer-process-limit=1","--enable-unsafe-webgpu","--use-angle=metal"]});
try {
  const page=await browser.newPage({viewport:{width:1100,height:850},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const errors=[];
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
  const mark=await sample();assert.ok(mark>peak);
  await click("perform");
  await page.waitForFunction(()=>document.querySelector("#liveState")?.textContent.includes("Ready"));
  await page.keyboard.down("a");
  await page.waitForFunction(()=>/Moving strings\s*[1-9]/.test(document.querySelector("#metrics").innerText));
  await page.keyboard.up("a");await click("perform");await painted("grand");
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
