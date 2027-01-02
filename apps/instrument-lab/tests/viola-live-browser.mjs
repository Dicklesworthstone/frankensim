// node tests/viola-live-browser.mjs URL chromium|webkit [screenshot prefix]
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {silenceSpeakers} from "./silent-speakers.mjs";
const [url,engine="chromium",file]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const phone=engine==="webkit";
const browser=await pw[engine].launch({args:phone?[]:["--mute-audio","--use-angle=metal","--num-raster-threads=2"]});
try{
  const page=await browser.newPage({
    viewport:phone?{width:390,height:844}:{width:1370,height:965},isMobile:phone,hasTouch:true,
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"
  });
  const errors=[];
  page.setDefaultTimeout(15000);
  page.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
  page.on("response",r=>{if(r.status()>=400)errors.push(r.url())});
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(()=>{
    // Tap the physical response before the muted speaker. Keep the actual
    // worklet, room, browser audio clock and port listeners all in the loop.
    const connect=AudioNode.prototype.connect;
    AudioNode.prototype.connect=function(to,...args){
      if(this instanceof GainNode&&to===this.context.destination){
        window.probe=this.context.createAnalyser();
        window.probe.fftSize=8192;
        connect.call(this,window.probe);
      }
      return connect.call(this,to,...args);
    };
    window.rms=()=>{
      const samples=new Float32Array(8192);
      window.probe?.getFloatTimeDomainData(samples);
      return Math.sqrt(samples.reduce((s,x)=>s+x*x,0)/samples.length);
    };
    const inputs=new Map(["Keys","Pads"].map(name=>[name,Object.assign(new EventTarget(),{id:name,name,
      state:"connected",connection:"closed",async open(){this.connection="open";return this}})]));
    const access=Object.assign(new EventTarget(),{inputs,outputs:new Map()});
    Object.defineProperty(navigator,"requestMIDIAccess",{value:async()=>access});
    Object.defineProperty(navigator,"permissions",{value:{query:async()=>({state:"granted"})}});
    window.send=(name,...args)=>inputs.get(name).dispatchEvent(
      Object.assign(new Event("midimessage"),{data:Uint8Array.from(args)}));
    window.removePort=name=>{inputs.get(name).state="disconnected";access.dispatchEvent(new Event("statechange"))};
  });
  const snap=async name=>{
    const state=await page.evaluate(()=>[...["starter","keyName","force","speed","response","ports","status","renderer"]
      .map(id=>document.getElementById(id).textContent),window.rms(),document.documentElement.scrollWidth-innerWidth]);
    console.log(name,JSON.stringify(state));
    assert(state.at(-1) <= 1,"Horizontal overflow");
    if(file)await page.screenshot({path:file+"-"+name+".jpg",quality:90});
  };
  const click=s=>page.locator(s).click();
  const note=s=>page.waitForFunction(s=>document.getElementById("keyName").textContent===s,s);
  const midi=(...a)=>page.evaluate(args=>window.send(...args),a);
  await page.goto(url,{waitUntil:"domcontentloaded",timeout:45000});
  await page.waitForFunction(()=>document.getElementById("ports").textContent.includes("Pads"));
  // Make the first sound with a short tap during startup.
  await page.keyboard.press("z");
  await page.waitForFunction(()=>window.rms()>.00005);
  await page.locator("#loading").waitFor({state:"hidden"});
  await note("—");
  await page.keyboard.down("a");
  await note("G3");
  await page.waitForFunction(()=>parseFloat(document.getElementById("force").textContent)>.04);
  await page.waitForTimeout(400);
  await snap("open");
  assert(await page.evaluate(()=>window.rms()>.0001));
  await page.keyboard.up("a");
  await midi("Keys",0x90,60,80);
  await note("C4");
  await midi("Keys",0xe0,127,127);
  await note("D4");
  await midi("Pads",0x91,69,72);
  await note("A4");
  await midi("Keys",0xe0,0,64);
  await note("A4");
  await page.evaluate(()=>window.removePort("Pads"));
  await note("C4");
  await midi("Keys",0xb0,64,127);
  await midi("Keys",0x80,60,64);
  await page.keyboard.down("w");
  await note("E♭4");
  await page.keyboard.up("w");
  await note("C4");
  await midi("Keys",0xb0,64,0);
  await note("—");
  await click('[data-camera="left"]');
  await page.locator("#tissue").selectOption("tendons");
  await page.locator("#stroke").selectOption("spiccato");
  await click("#answer");
  await note("C4");
  await page.waitForTimeout(360);
  await snap("left");
  await page.keyboard.press("Escape");
  await note("—");
  await click('[data-camera="full"]');
  await page.locator("#tissue").selectOption("skin");
  await page.locator("#stroke").selectOption("legato");
  const pad=j=>page.locator('[data-string="2"][data-stop="'+j+'"]');
  await pad(1).scrollIntoViewIfNeeded();
  const centre=async j=>{
    const {x,y,width,height}=await pad(j).boundingBox();
    return [x+width/2,y+height/2];
  };
  await page.mouse.move(...await centre(1));
  await page.mouse.down();
  await note("E♭4");
  await page.mouse.move(...await centre(6),{steps:4});
  await note("A♭4");
  await page.waitForTimeout(460);
  await snap("player");
  await page.mouse.up();
  await note("—");
  await page.waitForTimeout(1400);
  assert(await page.evaluate(()=>window.rms()<.002));
  assert.deepEqual(errors,[]);
}finally{await browser.close()}
