// node tests/whistle-playable.mjs <built site directory or https://.../> chromium|webkit <screenshot prefix>
import assert from "node:assert/strict";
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
  const errors=[],assets=[];
  page.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
  page.on("request",r=>{if(r.url().includes("/air/"))assets.push(r.url())});
  // Inject port events, never audio. Only the worklet can produce the
  // sound checked below. Leave WebKit on its own capability path.
  if(!phone)await page.addInitScript(()=>{
    const bus=new EventTarget();
    bus.inputs=new Map();
    navigator.requestMIDIAccess=async ({sysex})=>{
      if(sysex!==false)throw Error("Unexpected exclusive access");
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
        const mute=this.context.createGain();mute.gain.value=0;
        connect.call(mute,dest);
        if(this instanceof AudioWorkletNode){
          const a=window.meter=this.context.createAnalyser();
          window.level=0;
          this.port.addEventListener("message",({data})=>{
            window.pose=data.subarray(1190);
            for(let i=0;i<1024;i++)window.level=Math.max(window.level,Math.abs(data[i]));
          });
          connect.call(a,mute);
          return connect.call(this,a);
        }
        return connect.call(this,mute);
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
  await page.waitForSelector("#live-scene #stage canvas[data-camera=holes]");
  assert.equal(await page.evaluate(()=>document.querySelector("#live").scrollWidth>document.querySelector("#live").clientWidth+1),false);
  await page.keyboard.down("a");await check("D5",550,630);
  await page.keyboard.down("f");await check("G5",730,830);
  await page.keyboard.press("ArrowUp");
  assert.equal(await page.inputValue("#live-pressure"),"102");
  await page.keyboard.press("ArrowDown");
  assert.equal(await page.inputValue("#live-pressure"),"100");
  await page.keyboard.press("c");await page.keyboard.press("Space");
  await page.screenshot({path:prefix+"-held.png"});
  await page.keyboard.up("f");await check("D5",550,630);
  await page.keyboard.up("a");await off();
  for(const view of ["joints","mouth","chest"]){
    await page.locator("[data-live-view="+view+"]").click();
    await page.waitForSelector('#live-scene canvas[data-region="'+view+'"]');
  }
  await page.click("#live-inhale");
  await page.waitForFunction(()=>window.pose?.[96]>0);
  assert.equal(await page.evaluate(()=>window.pose[134]),0);
  if(phone)assert.match(await page.textContent("#live-midi"),/Unavailable/);
  else {
    await page.evaluate(()=>window.plug("Pads"));
    await page.waitForFunction(()=>document.querySelector("#live-midi").textContent==="Keys · Pads");
    await page.evaluate(()=>window.sendBytes("Keys",[0x91,79,65],[0xb0,64,127],[0x81,79,82]));
    await check("G5",730,830);
    await page.evaluate(()=>window.sendBytes("Pads",[0x9f,57,66]));
    await check("A5",820,935);
    await page.evaluate(()=>window.plug("Pads",false));
    await check("G5",730,830);
    await page.evaluate(()=>window.sendBytes("Keys",[0xb0,64,0]));
    await off();
    await page.evaluate(()=>window.sendBytes("Keys",[0x90,50,63]));
    await check("D5",550,630);
    await page.evaluate(()=>window.plug("Keys",false));await off();
    console.log("PASS two MIDI event inputs, sustain, hot plug and held-note removal");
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
  await page.keyboard.down("f");await check("A♭5",775,900);
  await page.click("#live-exit");await page.keyboard.up("f");
  await page.waitForSelector(".bench #stage canvas");
  assert.deepEqual(errors,[]);
  console.log("PASS return to score, E flat and exit during held note");
}finally{await browser?.close();server.close()}
