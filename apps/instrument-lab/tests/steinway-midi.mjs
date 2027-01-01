// G3. Inject Web MIDI packets, then observe the actual commands sent to
// the piano worker and the moving strings returned by the Wasm engine.
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {silenceSpeakers} from "./silent-speakers.mjs";
import {midiVelocityToMS} from "../public/live/piano/client.js";

const [url,engine="chromium",permission="granted",action="direct",resonance]=process.argv.slice(2);
assert.ok(action==="finger"||action==="direct");
const driven=action==="finger";
const {chromium,webkit}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const browser=engine==="webkit"?await webkit.launch({executablePath:process.env.WEBKIT}):
  await chromium.launch({executablePath:process.env.CHROME,args:["--mute-audio","--renderer-process-limit=1"]});
async function exercise(){
  const page=await browser.newPage({viewport:{width:390,height:840},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(mode=>{
    const access=Object.assign(new EventTarget(),{inputs:new Map()});
    function plug(id){
      const input=Object.assign(new EventTarget(),{id,name:id,state:"connected",connection:"closed",
        async open(){this.connection="open";return this;}});
      access.inputs.set(id,input);access.dispatchEvent(new Event("statechange"));
      return input;
    }
    const first=plug("Keys");
    window.requests=[];
    Object.defineProperty(navigator,"permissions",{value:{query:async()=>({state:mode})}});
    Object.defineProperty(navigator,"requestMIDIAccess",{value:mode==="unavailable"?undefined:options=>{
      window.requests.push(options);
      if(mode==="prompt"&&window.requests.length===1)throw new Error("denied");
      return Promise.resolve(access);
    }});
    window.plug=plug;
    window.send=(id,packets)=>{
      const port=id==="stale"?first:access.inputs.get(id);
      for(const data of packets)port.dispatchEvent(Object.assign(new Event("midimessage"),{data:Uint8Array.from(data)}));
    };
    window.commands=[];
    // The engine runs in a Worker or behind an audio worklet's port (live/piano/host.js).
    for(const thread of [Worker,MessagePort]){
      const post=thread.prototype.postMessage;
      thread.prototype.postMessage=function(message,...args){
        if(message.type==="cmd")window.commands.push([message.name,...message.args]);
        return post.call(this,message,...args);
      };
    }
  },permission);
  const send=(id,...packets)=>page.evaluate(([id,p])=>window.send(id,p),[id,packets]);
  const last=()=>page.evaluate(()=>window.commands.findLast(([name])=>name!=="setTargetMs"));
  const down=()=>page.locator(".keys .down").evaluateAll(ks=>ks.map(k=>Number(k.dataset.key)));
  const wait=(id,text)=>page.waitForFunction(([id,s])=>document.getElementById(id)?.textContent.includes(s),[id,text]);
  await page.goto(url);
  await wait("state","Ready");
  assert.ok(await page.evaluate(()=>window.speakersSilenced));
  if(resonance){
    await page.click("#guide");
    await page.selectOption("#resonance",resonance);
    await page.click("#method button[aria-label='Close']");
  }
  if(permission==="granted"){
    await send("Keys",[0x90,57,90]);
    await wait("perform","Tap for MIDI");
  }else assert.deepEqual(await page.evaluate(()=>window.requests),[]);
  await page.click("#perform");
  await wait("liveState","Ready");
  if(resonance){
    const hz=/Resonance to (\d+) Hz/.exec(await page.innerText("#liveState"));
    assert.ok(hz,"the engine must report the active band");
    const allowed=resonance==="full"?[600]:resonance==="bass"?[80]:[80,160,300,600];
    assert.ok(allowed.includes(Number(hz[1])));
  }
  assert.equal(await page.isVisible("#digit"),driven);
  assert.equal(await page.isVisible("#touchReadout"),driven);
  assert.equal(await page.isVisible("#articulation"),driven);
  assert.ok(await page.locator(".keys").evaluate(el=>{
    const rect=el.getBoundingClientRect();
    return rect.height>0&&rect.top>=0&&rect.bottom<=innerHeight;
  }),"playable keys should be visible when entering live mode on a phone");
  if(permission==="unavailable"){
    await wait("midiState","unavailable");
    assert.ok(await page.isHidden("#midi"));
    await page.keyboard.down("a");
    assert.deepEqual(await last(),driven?["strikeKey",60,1,midiVelocityToMS(65),0]:["noteOn",60,midiVelocityToMS(65)]);
    if(driven)await wait("touchReadout","C4 · Thumb");
    await page.keyboard.up("a");
    for(let i=0;i<5;i++)await page.keyboard.press("z");
    await page.keyboard.down("a");assert.deepEqual(await down(),[]);await page.keyboard.up("a");
    for(const [i,key] of [..."hujk"].entries()){
      await page.keyboard.down(key);assert.deepEqual(await down(),[21+i]);
      await page.keyboard.up(key);
    }
    for(let i=0;i<8;i++)await page.keyboard.press("x");
    await page.keyboard.down("k");assert.deepEqual(await down(),[108]);await page.keyboard.up("k");
    await page.click("#soft");assert.deepEqual(await last(),["unaCorda",true]);
    await page.click("#allOff");assert.deepEqual(await down(),[]);
    assert.deepEqual(errors,[]);
    console.log(engine,"no Web MIDI, keyboard and pedals passed");
    return;
  }
  if(permission==="prompt"){
    await page.click("#midi");await wait("midiState","denied");
    await page.click("#midi");
  }
  await wait("midiState","Keys");
  assert.deepEqual(await page.evaluate(()=>window.requests),Array(permission==="granted"?1:2).fill({sysex:false}));
  assert.deepEqual(await down(),[]);
  await page.evaluate(()=>{window.plug("Pedals");});await wait("midiState","Pedals");
  await send("Keys",[0x90,20,127],[0x90,109,127]);
  assert.deepEqual(await down(),[]);
  if(driven){
    // CC 68 belongs to the zone manager on this device. Switching
    // it off before note-off must preserve the release of this stroke.
    await send("Keys",[0xb0,68,64],[0x91,60,127]);
    assert.deepEqual(await last(),["strikeKey",60,1,8,1]);
    await wait("touchReadout","legato · 0.00 m/s at contact");
    await send("Keys",[0xb0,68,0],[0x91,60,0]);
    assert.deepEqual(await last(),["noteOff",60,1]);
    await page.selectOption("#articulation","detached");
    await send("Keys",[0x91,62,127]);
    assert.deepEqual(await last(),["strikeKey",62,2,8,2]);
    await wait("touchReadout","detached · 0.75 m/s at contact");
    await page.selectOption("#articulation","natural");
    await send("Keys",[0x81,62,0]);
    assert.deepEqual(await last(),["noteOff",62,127]);
    await send("Keys",[0xb1,68,127],[0x91,64,127],[0x81,64,34]);
    assert.deepEqual(await last(),["noteOff",64,34]);
    await send("Keys",[0xb1,121,0]);
    assert.deepEqual(await down(),[]);
  }
  await send("Keys",[0xb0,11,64],[0xb0,43,17],[0x91,60,127]);
  const blow=8*((64*128+17)/16383);
  assert.deepEqual(await last(),driven?["strikeKey",60,1,blow,0]:["noteOn",60,blow]);
  if(driven)await wait("touchReadout","C4 · Thumb");
  await page.waitForFunction(()=>/Moving strings\s*[1-9]/.test(document.querySelector("#metrics").innerText));
  await send("Keys",[0xb1,101,0],[0xb1,100,0],[0xb1,6,12],[0xe1,0,96]);
  await wait("gesture","C4 bend 6.00");
  await send("Keys",[0xd1,127]);await wait("gesture","C4 pressure 100%");
  await send("Keys",[0xb1,74,64]);await wait("gesture","C4 timbre 50%");
  await send("Keys",[0xb0,101,0],[0xb0,100,6],[0xb0,6,0],[0xe1,0,96]);
  await wait("gesture","bend 1.00");
  await send("Pedals",[0xb0,66,127],[0xb0,64,48]);
  assert.deepEqual(await last(),["sustain",48/127]);
  // Keep a physical key and a different controller's two pedals held
  // during every camera transition. The recital must stay paused.
  const camera=name=>page.locator("#views,#switches").getByRole("button",{name,exact:true}).click();
  assert.equal(await page.locator("#views button:visible").count(),driven?6:5);
  if(driven){
    await camera("Touch");
    await wait("legend","C4");
    await wait("plotValue","peak");
    const slider=page.locator("#attackTime");
    assert.ok(await slider.isEnabled());
    await slider.evaluate(el=>{
      el.value="500";
      el.dispatchEvent(new Event("input",{bubbles:true}));
    });
    await wait("legend","ms");
    const data=await page.innerText("#metrics");
    assert.ok(Number(/Contact\s+([\d.]+) N/.exec(data)?.[1])>0,data);
    await camera("Bones");await camera("Pad close-up");
    assert.equal(await slider.inputValue(),"500");
    await camera("Follow key");
    await wait("plotValue","peak");
    assert.deepEqual(await down(),[60]);
    // The engine sees two more strikes on top of a held note. Look for
    // simultaneous solver contacts, then two lifts under the pedals.
    await send("Keys",[0x92,64,90],[0x93,67,91]);
    await wait("legend","3 of 3 contacts");
    assert.deepEqual(await down(),[60,64,67]);
    await send("Keys",[0x82,64,58],[0x83,67,71]);
    await wait("legend","C4");
    await page.waitForFunction(()=>!document.querySelector("#legend").innerText.includes("contacts"));
    assert.deepEqual(await down(),[60]);
    assert.ok(!await page.locator("#stage canvas").getAttribute("data-error"));
  }
  await camera("Grand");
  await camera("Action");await wait("legend","Following C4");
  await camera("Hammer close-up");await camera("Jack close-up");
  await camera("Lock key");await send("Keys",[0x92,64,80]);
  await wait("legend","Locked on C4");
  assert.deepEqual(await down(),[60,64]);
  await camera("Follow keys");await wait("legend","Following E4");
  await camera("Strings");await camera("Strike point");await wait("legend","Following E4");
  await send("Keys",[0x82,64,0]);
  await camera("Pedals");await camera("Keyboard");
  assert.deepEqual(await down(),[60]);
  assert.equal(await page.inputValue("#travel"),"48");
  assert.equal(await page.getAttribute("#middle","aria-pressed"),"true");
  assert.deepEqual(await last(),["noteOff",64,0]);
  await page.keyboard.down("a");await send("Keys",[0x99,67,90]);
  await page.evaluate(()=>{window.plug("Keys");});
  await send("stale",[0x90,72,90]);
  assert.deepEqual(await down(),[60]);
  assert.equal(await page.inputValue("#travel"),"48");
  if(driven){
    await page.selectOption("#digit","5");
    await page.locator("#digit").blur();
  }
  await send("Keys",[0x9f,108,100]);await page.keyboard.press("x");await page.keyboard.up("a");
  assert.deepEqual(await down(),[108]);
  if(driven)await wait("touchReadout","C8 · Little");
  await send("Keys",[0x8f,108,34]);await wait("gesture","release 34");
  assert.deepEqual(await last(),["noteOff",108,34]);
  await send("Pedals",[0xb0,121,0]);
  assert.equal(await page.inputValue("#travel"),"0");
  assert.equal(await page.getAttribute("#middle","aria-pressed"),"false");
  await send("Keys",[0x90,21,127],[0x90,108,127],[0xb0,64,127],[0xb0,120,0]);
  assert.deepEqual(await down(),[]);assert.equal(await page.inputValue("#travel"),"0");
  await page.click("#midi");await send("Keys",[0x90,21,127]);assert.deepEqual(await down(),[]);
  await page.click("#silent");await page.keyboard.down("a");
  assert.deepEqual(await last(),["silentKeyDown",72]);
  await page.keyboard.up("a");
  await page.locator("#travel").press("End");assert.deepEqual(await last(),["sustain",1]);
  await page.click("#allOff");assert.equal(await page.inputValue("#travel"),"0");
  await page.click("#perform");
  assert.equal(await page.locator("#views button:visible").count(),10);
  assert.equal(await page.getAttribute("#view-grand","aria-pressed"),"true");
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  console.log(engine,permission,"controller, pedals, held keys, MPE, hotplug and silent key passed");
}
try{await exercise();}finally{await browser.close();}
