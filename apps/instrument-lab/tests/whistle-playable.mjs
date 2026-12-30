// node tests/whistle-playable.mjs <built site directory or https://.../> chromium|webkit <screenshot prefix>
import assert from "node:assert/strict";
import {silenceSpeakers} from "./silent-speakers.mjs";
import {createServer} from "node:http";
import {createRequire} from "node:module";
import {createReadStream,existsSync} from "node:fs";
import {resolve,sep,extname} from "node:path";
import {once} from "node:events";

const [dir,engine,prefix]=process.argv.slice(2);
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const server=createServer((req,res)=>{
  const name=new URL(req.url,"http://localhost").pathname;
  const path=resolve(dir,"."+(name==="/"?"/index.html":name));
  if(!path.startsWith(resolve(dir)+sep)||!existsSync(path))return res.writeHead(404).end();
  res.setHeader("Content-Type",({".js":"text/javascript",".html":"text/html",".css":"text/css"})[extname(path)]||"application/octet-stream");
  createReadStream(path).on("error",()=>res.destroy()).pipe(res);
});
const remote=dir.startsWith("https://");
if(!remote){server.listen(0,"127.0.0.1");await once(server,"listening")}
const url=remote?dir:"http://127.0.0.1:"+server.address().port+"/";
const phone=engine==="webkit";
let browser;
try{
  browser=await pw[engine].launch({headless:true,...phone?{}:{channel:"chromium",args:["--mute-audio","--enable-unsafe-webgpu","--use-angle=metal"]}});
  const page=await browser.newPage({hasTouch:true,viewport:phone?{width:390,height:844}:{width:1360,height:960},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await page.addInitScript(silenceSpeakers);
  const errors=[],assets=[];
  page.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
  page.on("request",r=>{if(r.url().includes("/air/"))assets.push(r.url())});
  // Inject port events, never audio. Only the worklet can produce the
  // sound checked below. Leave WebKit on its own capability path.
  if(!phone)await page.addInitScript(()=>{
    const bus=new EventTarget();
    bus.inputs=new Map();
    window.requests=0;
    window.permission="prompt";
    const query=navigator.permissions.query.bind(navigator.permissions);
    navigator.permissions.query=descriptor=>descriptor.name==="midi"?
      Promise.resolve({state:window.permission}):query(descriptor);
    navigator.requestMIDIAccess=async ({sysex})=>{
      if(sysex!==false)throw Error("Unexpected exclusive access");
      window.requests++;
      if(window.permission==="denied")throw new DOMException("denied","NotAllowedError");
      window.permission="granted";
      return bus;
    };
    window.plug=(id,connected=true)=>{
      if(connected){
        const p=Object.assign(new EventTarget(),{id,name:id,state:"connected",connection:"closed",
          async open(){this.connection="open";return this}});
        bus.inputs.set(id,p);
      }else bus.inputs.delete(id);
      bus.dispatchEvent(new Event("statechange"));
    };
    window.sendBytes=(id,...messages)=>{
      for(const data of messages)bus.inputs.get(id).dispatchEvent(
        Object.assign(new Event("midimessage"),{data:Uint8Array.from(data)}));
    };
    window.plug("Keys");
  });
  // Inspect real audio at the destination, with a silent physical output.
  await page.addInitScript(()=>{
    const connect=AudioNode.prototype.connect;
    window.buffers=0;
    AudioNode.prototype.connect=function(dest,...args){
      if(dest===this.context.destination){
        if(this instanceof AudioBufferSourceNode)window.buffers++;
        if(this instanceof AudioWorkletNode){
          const a=window.meter=this.context.createAnalyser();
          window.level=0;
          window.track=()=>window.strokes={frames:0,slot:Infinity,load:0,lift:0,land:1,intake:0,cuts:[]};
          window.track();
          this.port.addEventListener("message",({data})=>{
            window.pose=data.subarray(1190,1334);
            const track=window.strokes;
            if(data.length!==2744)throw Error("Missing live articulation");
            for(let i=0;i<data[1334];i++){
              const j=1336+i*11;
              track.frames++;
              const bit=4*(data[j+5]>.8)+2*(data[j+6]>.8)+(data[j+7]>.8);
              if(track.cuts.length<18&&bit!==(track.cuts.at(-1)??0))track.cuts.push(bit);
              track.slot=Math.min(track.slot,data[j+1]);
              track.lift=Math.max(track.lift,data[j+4]);
              if(track.lift>.8)track.land=Math.min(track.land,data[j+5]);
              track.load=Math.max(track.load,data[j+9]);
              if(data[j+10]>track.intake){
                track.intake=data[j+10];track.inlet=data[j];
              }
            }
            for(let i=0;i<1024;i++)window.level=Math.max(window.level,Math.abs(data[i]));
          });
          connect.call(a,dest);
          return connect.call(this,a);
        }
      }
      return connect.call(this,dest,...args);
    };
    window.amplitude=()=>{
      const a=new Float32Array(window.meter.fftSize);
      window.meter.getFloatTimeDomainData(a);
      return Math.max(...a.map(Math.abs));
    };
  });
  await page.goto(url+"?live");
  const ready=async()=>{
    await page.waitForSelector('#live[data-status="ready"], #live[data-status="error"]',{timeout:60000});
    assert.equal(await page.getAttribute("#live","data-status"),"ready",await page.textContent("#live-help"));
  };
  const check=async(note,low,high)=>{
    await page.waitForFunction(([note,low,high])=>{
      const pitch=parseFloat(document.querySelector("#live-pitch").textContent);
      return document.querySelector("#live-keys [aria-pressed=true]")?.dataset.note===note &&
        pitch>low&&pitch<high&&window.amplitude()>.001;
    },[note,low,high],{timeout:6000});
    console.log(note,await page.textContent("#live-reading"),await page.textContent("#live-pitch"));
  };
  const off=()=>page.waitForFunction(()=>!document.querySelector("#live-keys [aria-pressed=true]")&&window.amplitude()<.0001);
  await ready();
  assert.equal(await page.evaluate(()=>window.speakersSilenced),true);
  await page.waitForSelector("#live-scene #stage canvas[data-camera=holes]");
  assert.equal(await page.evaluate(()=>document.querySelector("#live").scrollWidth>document.querySelector("#live").clientWidth+1),false);
  // Start with room for a breath. A long performance can trigger an
  // automatic refill, after which the player refuses another full draw.
  await page.click("#live-inhale");
  await page.waitForFunction(()=>window.strokes.intake>1000);
  assert.equal(await page.evaluate(()=>window.strokes.inlet),0);
  await page.waitForFunction(()=>window.pose[96]===0);
  await page.keyboard.down("a");await check("D5",550,630);
  await page.keyboard.down("f");await check("G5",730,830);
  await page.keyboard.press("ArrowUp");
  assert.equal(await page.inputValue("#live-pressure"),"102");
  await page.keyboard.press("ArrowDown");
  assert.equal(await page.inputValue("#live-pressure"),"100");
  await page.keyboard.press("c");await page.keyboard.press("Space");
  await page.screenshot({path:prefix+"-held.png"});
  // The six selectors run from the head to the foot. G vents the
  // lower hand while leaving the upper pads on their rims.
  const fingers=page.locator("#live-holes button");
  assert.equal(await fingers.count(),6);
  await fingers.nth(0).click();
  await page.waitForSelector('#live-scene canvas[data-region="pad"][data-hole="1"]');
  await page.waitForFunction(()=>window.pose[11]>0&&document.querySelector("#live-reading").textContent.includes("Left index"));
  await check("G5",730,830);
  await fingers.nth(5).click();
  await page.waitForFunction(()=>window.pose[59]===0&&document.querySelector("#live-reading").textContent.includes("Right ring"));
  const pad=page.locator('#live-scene canvas[data-region="pad"][data-hole="6"]');
  await pad.waitFor({state:"visible"});
  assert.ok(await pad.evaluate(c=>{
    const rgba=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
    let pixels=0;
    for(let i=3;i<rgba.length;i+=4)if(rgba[i]>200)pixels++;
    return pixels>c.width*c.height*.05;
  }),"Right ring pad view must have a visible surface beneath the labels");
  await page.screenshot({path:prefix+"-pad.png"});
  await page.click("#live-labels");
  assert.equal(await page.getAttribute("#live-labels","aria-pressed"),"false");
  await page.click("#live-labels");
  await page.locator("[data-live-view=balance]").click();
  await page.waitForSelector('#live-scene canvas[data-region="balance"]');
  await check("G5",730,830);
  await page.keyboard.up("f");await check("D5",550,630);
  await page.keyboard.up("a");await off();
  await page.keyboard.down("z");await check("E♭5",600,646);
  await page.keyboard.press("ArrowLeft");
  assert.equal(await page.inputValue("#live-roll"),"-5");
  await page.keyboard.press("Home");
  assert.equal(await page.inputValue("#live-roll"),"0");
  await page.screenshot({path:prefix+"-shade.png"});
  await page.keyboard.up("z");await off();
  await page.keyboard.down("5");await check("A♭6",1590,1735);
  await page.keyboard.up("5");await off();
  await page.keyboard.down("o");await check("D7",2240,2460);
  assert.match(await page.textContent("#live-cut"),/Flick/);
  await page.keyboard.up("o");await off();
  // Read contacts in the actual processor, including between paints.
  await page.click("[data-live-view=strokes]");
  const lens=page.locator("#live-strokes");
  await lens.waitFor({state:"visible"});
  await page.keyboard.down("q");await check("D6",1110,1240);
  assert.match(await page.textContent("#live-ornament"),/Cran/);
  await page.evaluate(()=>window.track());
  await page.keyboard.press("p");
  await page.waitForFunction(()=>window.strokes.frames>1690);
  assert.deepEqual(await page.evaluate(()=>window.strokes.cuts),[4,0,2,0,1,0]);
  assert.equal(await page.evaluate(()=>window.pose[143]),1);
  await page.keyboard.up("q");await off();
  await page.keyboard.down("f");await check("G5",730,830);
  assert.match(await page.textContent("#live-ornament"),/Roll/);
  await page.evaluate(()=>window.track());
  await page.keyboard.press("p");
  await page.waitForFunction(()=>window.strokes.lift>.8&&window.strokes.land<.2);
  await page.waitForFunction(()=>window.pose[140]>.95&&window.pose[141]<.05);
  await page.keyboard.press("m");
  assert.equal(await page.getAttribute("#live-vibrato","aria-pressed"),"true");
  assert.match(await page.textContent("#live-help"),/Vibrato · Right middle/);
  await page.evaluate(()=>window.track());
  await page.waitForFunction(()=>window.strokes.cuts.join().includes("7,5,7,5,7"));
  assert.equal(await page.evaluate(()=>window.strokes.load),0);
  await page.click("#live-vibrato");
  assert.equal(await page.getAttribute("#live-vibrato","aria-pressed"),"false");
  for(const mode of ["soft","tongue","link"]){
    await page.click("[data-attack="+mode+"]");
    await page.evaluate(()=>window.track());
    await page.keyboard.down("g");await check("A5",820,935);
    await page.waitForFunction(()=>window.strokes.frames>=768);
    const {slot,load}=await page.evaluate(()=>window.strokes);
    if(mode==="link")assert.ok(slot>109&&load===0);
    if(mode==="soft")assert.ok(slot>0&&slot<10&&load===0);
    if(mode==="tongue")assert.ok(slot===0&&load>0);
    await page.keyboard.up("g");await check("G5",730,830);
  }
  await page.click("[data-attack=auto]");
  await page.keyboard.press("p");
  await page.waitForFunction(()=>window.strokes.land<.2);
  await lens.click();
  const cursor=async()=>Number(await lens.getAttribute("aria-valuenow"));
  const at=await cursor();
  assert.ok(at>0&&at<11999);
  await lens.press("ArrowLeft");assert.equal(await cursor(),at-1);
  await lens.press("Shift+ArrowRight");assert.equal(await cursor(),at+59);
  await page.keyboard.up("f");await off();
  assert.equal(await cursor(),at+59);
  await page.screenshot({path:prefix+"-strokes.png"});
  await page.click("#live-follow");assert.equal(await cursor(),11999);
  console.log("PASS tap after cut, light and firm tongue, slur, pin, step and resume");
  for(const view of ["player","joints","seal","mouth","chest"]){
    await page.locator("[data-live-view="+view+"]").click();
    await page.waitForSelector('#live-scene canvas[data-region="'+view+'"]');
    if(view==="joints"||view==="mouth")await page.screenshot({path:prefix+"-"+view+".png"});
  }
  if(phone)assert.match(await page.textContent("#live-midi"),/Unavailable/);
  else {
    assert.equal(await page.evaluate(()=>window.requests),0);
    await page.evaluate(()=>window.permission="denied");
    await page.click("#live-connect");
    await page.waitForFunction(()=>document.querySelector("#live-midi").textContent.includes("denied"));
    await page.keyboard.down("f");await check("G5",730,830);
    await page.keyboard.up("f");await off();
    await page.evaluate(()=>{window.permission="prompt";window.plug("Pads");});
    await page.click("#live-connect");
    await page.waitForFunction(()=>document.querySelector("#live-midi").textContent==="Keys · Pads");
    assert.equal(await page.evaluate(()=>window.requests),2);
    await page.evaluate(()=>window.sendBytes("Keys",[0x91,79,64]));
    await check("G5",730,830);
    for(const value of [127,0]){
      await page.evaluate(v=>{
        window.track();
        window.sendBytes("Keys",[0xb1,68,v],[0x91,79,64]);
      },value);
      await page.waitForFunction(()=>window.strokes.frames>=1024);
      const {slot,load}=await page.evaluate(()=>window.strokes);
      if(value)assert.ok(slot>109&&load===0,"CC68 keeps the tongue clear");
      else assert.ok(slot===0&&load>0,"repeated MIDI attack seals");
    }
    await page.evaluate(()=>window.sendBytes("Keys",[0x81,79,0]));await off();
    await page.evaluate(()=>window.sendBytes("Keys",[0x91,75,64]));
    await check("E♭5",600,646);
    assert.match(await page.textContent("#live-help"),/Ch 2 · E♭5 → E♭5/);
    await page.waitForFunction(()=>window.pose[138]>.05&&window.pose[138]<.6);
    const half=await page.evaluate(()=>window.pose[138]);
    await page.evaluate(()=>window.sendBytes("Keys",[0xe1,127,127]));
    await page.waitForFunction(h=>window.pose[138]>h+.05,half);
    await page.evaluate(()=>window.sendBytes("Keys",[0xe1,0,64],[0xb1,74,0]));
    await page.waitForFunction(h=>window.pose[138]<h-.04,half);
    await page.evaluate(()=>window.sendBytes("Keys",[0xb1,74,64],[0xb1,11,0]));
    await page.waitForFunction(()=>window.pose[134]<1&&window.amplitude()<.0001);
    await page.evaluate(()=>window.sendBytes("Keys",[0xb1,11,127]));
    await check("E♭5",600,646);
    await page.evaluate(()=>window.sendBytes("Keys",[0x81,75,64]));await off();
    await page.evaluate(()=>window.meter.context.suspend());
    await page.waitForSelector("#live-audio:visible");
    await page.evaluate(()=>window.sendBytes("Keys",[0x91,79,64]));
    assert.match(await page.textContent("#live-help"),/Enable sound/);
    await page.click("#live-audio");
    await page.waitForSelector("#live-audio",{state:"hidden"});
    await off();
    await page.evaluate(()=>window.sendBytes("Keys",[0x91,79,65],[0xb0,64,127],[0x81,79,82]));
    await check("G5",730,830);
    assert.match(await page.textContent("#live-help"),/Keys · Ch 2 · G5/);
    await page.evaluate(()=>window.sendBytes("Pads",[0x9f,57,66]));
    await check("A5",820,935);
    await page.evaluate(()=>window.plug("Pads",false));
    await check("G5",730,830);
    await page.evaluate(()=>window.sendBytes("Keys",[0xb0,64,0]));
    await off();
    // Independently plugged pedals and a breath controller. Removing the
    // pedal must uncover a held key and removing the strip must restore air.
    await page.evaluate(()=>{window.plug("Pedal");window.plug("Breath");});
    await page.waitForFunction(()=>document.querySelector("#live-midi").textContent==="Keys · Pedal · Breath");
    await page.evaluate(()=>{
      window.sendBytes("Keys",[0x90,50,63]);
      window.sendBytes("Pedal",[0xb5,66,127]);
      window.sendBytes("Keys",[0x90,50,0],[0x90,55,64]);
    });
    await check("G5",730,830);
    await page.evaluate(()=>window.sendBytes("Keys",[0x90,55,0]));
    await check("D5",550,630);
    // A pedalboard on channel 6 changes the air supporting this key,
    // even though a sostenuto catch is holding it on channel 1.
    await page.evaluate(()=>window.sendBytes("Pedal",[0xb5,11,0]));
    await page.waitForFunction(()=>window.pose[134]<1&&window.amplitude()<.0001);
    await page.evaluate(()=>window.sendBytes("Pedal",[0xb5,11,127]));
    await check("D5",550,630);
    await page.evaluate(()=>window.sendBytes("Breath",[0xb0,2,0]));
    await page.waitForFunction(()=>window.pose[134]<1&&window.amplitude()<.0001);
    assert.match(await page.textContent("#live-help"),/Breath 0%/);
    await page.evaluate(()=>window.plug("Breath",false));
    await check("D5",550,630);
    await page.evaluate(()=>window.plug("Pedal",false));await off();
    await page.click("#live-layout");
    await page.evaluate(()=>window.sendBytes("Keys",[0x90,48,64]));
    await check("D5",550,630);
    assert.match(await page.textContent("#live-help"),/C3 → D5/);
    await page.selectOption("#live-wheel","roll");
    assert.equal(await page.textContent("#live-wheel option:checked"),"Cran");
    await page.evaluate(()=>{window.track();window.sendBytes("Keys",[0xb0,1,64],[0xb0,1,127]);});
    await page.waitForFunction(()=>window.strokes.frames>1690);
    assert.deepEqual(await page.evaluate(()=>window.strokes.cuts),[4,0,2,0,1,0]);
    assert.equal(await page.evaluate(()=>window.strokes.load),0);
    await page.selectOption("#live-wheel","tongue");
    await page.evaluate(()=>{window.track();window.sendBytes("Keys",[0xb0,1,0],[0xb0,1,127]);});
    await page.waitForFunction(()=>window.strokes.load>0);
    await page.selectOption("#live-wheel","vibrato");
    await page.evaluate(()=>window.sendBytes("Keys",[0xb0,1,0],[0x90,53,64]));
    await check("G5",730,830);
    await page.evaluate(()=>{window.track();window.sendBytes("Keys",[0xb0,1,127]);});
    await page.waitForFunction(()=>window.strokes.cuts.join().includes("7,5,7,5,7"));
    await page.evaluate(()=>window.sendBytes("Keys",[0xb0,1,0]));
    await page.selectOption("#live-wheel","cut");
    await page.evaluate(()=>{window.track();window.sendBytes("Keys",[0xb0,92,127]);});
    await page.waitForFunction(()=>window.strokes.cuts.join().includes("7,5,7,5,7"));
    await page.evaluate(()=>window.sendBytes("Keys",[0xb0,92,0],[0x80,53,0]));
    await check("D5",550,630);
    await page.focus("#live-wheel");
    await page.keyboard.down("f");await check("G5",730,830);
    await page.keyboard.up("f");await check("D5",550,630);
    assert.equal(await page.inputValue("#live-wheel"),"cut");
    console.log("PASS shared MIDI wheel, cran, tongue and sustained vibrato through CC1 and CC92");
    await page.click("#live-layout");await off();
    await page.evaluate(()=>window.sendBytes("Keys",[0x90,38,64]));
    await check("D5",550,630);
    await page.click("#live-reset");await off();
    await page.evaluate(()=>window.sendBytes("Keys",[0x90,50,63]));
    await check("D5",550,630);
    await page.evaluate(()=>window.plug("Keys",false));await off();
    console.log("PASS opt-in and retry, alternate layouts, independent keys, sustain, breath, sostenuto, hot plug and reset");
  }
  for(const key of ["Enter","NumpadEnter","Space"]){
    await page.locator("#low-keys button").nth(3).focus();
    await page.keyboard.down(key);await check("G5",730,830);
    await page.locator("[data-live-view=holes]").click();
    await page.keyboard.down(key);
    await page.waitForTimeout(380);await check("G5",730,830);
    await page.keyboard.up(key);await off();
  }
  await page.keyboard.down("r");await check("G6",1450,1690);
  await page.locator("[data-live-view=edge]").click();
  await page.waitForSelector("#live-scene canvas[data-camera=edge]");
  await page.keyboard.up("r");await off();
  await page.keyboard.down("y");await check("B6",1850,2100);
  await page.keyboard.up("y");await off();
  const xy=async n=>{
    const b=await page.locator('#low-keys button').nth(n).boundingBox();
    return [b.x+b.width/2,b.y+b.height/2];
  };
  await page.mouse.move(...await xy(1));await page.mouse.down();await check("E5",620,700);
  const [x,y]=await xy(1);
  await page.mouse.move((x+(await xy(2))[0])/2,y);
  await check("E5",620,700);
  await page.mouse.move(...await xy(4));await check("A5",820,935);
  await page.mouse.up();await off();
  await page.evaluate(()=>{window.level=0});
  await page.touchscreen.tap(...await xy(2));
  await page.waitForFunction(()=>window.level>.01);
  await off();
  if(engine==="chromium"){
    // A second finger takes the melody. Lifting it uncovers the held note.
    const cdp=await page.context().newCDPSession(page);
    const point=async id=>{
      const [x,y]=await xy(id);
      return {id,x,y};
    };
    const touch=(type,...touchPoints)=>cdp.send("Input.dispatchTouchEvent",{type,touchPoints});
    const first=await point(1),next=await point(3);
    await touch("touchStart",first);await check("E5",620,700);
    await touch("touchStart",first,next);await check("G5",730,830);
    await touch("touchEnd",next);await check("E5",620,700);
    await touch("touchCancel");await off();
    await cdp.detach();
    console.log("PASS held touch, second finger and cancellation");
  }
  await page.keyboard.down("d");await check("F♯5",680,770);
  await page.evaluate(()=>window.dispatchEvent(new Event("blur")));await off();await page.keyboard.up("d");
  assert.equal(await page.evaluate(()=>window.buffers),0);
  assert.equal(assets.filter(x=>!x.match(/\/(mesh|device)-/)).length,0,JSON.stringify(assets));
  console.log("PASS live inputs, no playback buffers, only device and mesh",assets.length);
  await page.keyboard.press("Escape");
  await page.waitForSelector("body[data-ready=yes]",{timeout:90000});
  await page.click("#play-live");await ready();
  if(!phone){
    await page.evaluate(()=>window.plug("Keys"));
    await page.waitForFunction(()=>document.querySelector("#live-midi").textContent==="Keys");
    assert.equal(await page.evaluate(()=>window.requests),3);
    await page.evaluate(()=>window.sendBytes("Keys",[0x91,80,64]));
    await check("A♭5",775,900);
    await page.click("#live-connect");await off();
    await page.evaluate(()=>window.sendBytes("Keys",[0x91,80,64]));await off();
  }
  await page.keyboard.down("f");await check("A♭5",775,900);
  await page.click("#live-exit");await page.keyboard.up("f");
  await page.waitForSelector(".bench #stage canvas");
  assert.deepEqual(errors,[]);
  console.log("PASS return to score, E flat and exit during held note");
  if(!remote){
    // The instrument opens and sounds while the recital is still on its
    // way, and also when the recital cannot be had.
    const recital="**/air/concert/overview-*.bin",gate=Promise.withResolvers();
    await page.route(recital,async r=>{await gate.promise;await r.fulfill({status:404});});
    await page.goto(url);
    await page.click("#play-live");await ready();
    await page.keyboard.down("f");await check("A♭5",775,900);
    gate.resolve();
    await page.waitForSelector("body[data-ready=error]");
    await check("A♭5",775,900);
    await page.keyboard.up("f");await off();
    await page.waitForSelector("#live-scene #stage canvas[data-camera=holes]");
    await page.click("#live-exit");
    assert.match(await page.textContent("#status"),/could not be opened/);
    assert.equal(await page.isEnabled("#play-live"),true);
    // A phone on its side reaches every key without scrolling.
    await page.setViewportSize({width:844,height:390});
    await page.click("#play-live");await ready();
    const below=await page.evaluate(()=>[...document.querySelectorAll("#live-keys button")]
      .filter(b=>b.offsetParent&&b.getBoundingClientRect().bottom>innerHeight).length);
    await page.screenshot({path:prefix+"-landscape.png"});
    assert.equal(below,0,"Keys below the screen");
    assert.equal(await page.evaluate(()=>document.querySelector("#live").scrollWidth>document.querySelector("#live").clientWidth+1),false);
    console.log("PASS live whistle without the recital, and on its side");
  }
}finally{await browser?.close();server.close()}
