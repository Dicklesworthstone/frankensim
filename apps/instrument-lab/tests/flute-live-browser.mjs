// G3/G5. node tests/flute-live-browser.mjs <play URL>. Tap the actual
// worklet's dry stereo output upstream of the silent speaker gate.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { silenceSpeakers } from './silent-speakers.mjs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { Flutist, packetSize } from '../src/flutePlayer.mjs';

const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||'playwright');
const browser=await chromium.launch({executablePath:process.env.CHROME,
  args:['--mute-audio','--renderer-process-limit=1','--enable-unsafe-webgpu','--use-angle=metal']});
try{
  const page=await browser.newPage({hasTouch:true,viewport:{width:1240,height:840},
    userAgent:'frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)'});
  const errors=[],files=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(/\.(flac|mp3|wav|bin)(\?|$)/.test(r.url()))files.push(r.url());});
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(()=>{
    const input=Object.assign(new EventTarget(),{id:'a',name:'Keys',state:'connected',
      connection:'closed',async open(){this.connection='open';return this;}});
    const access=Object.assign(new EventTarget(),{inputs:new Map([[input.id,input]])});
    Object.defineProperty(navigator,'permissions',{value:{query:async()=>({state:'prompt'})}});
    Object.defineProperty(navigator,'requestMIDIAccess',{value:async()=>access});
    window.midi=(...bytes)=>input.dispatchEvent(Object.assign(new Event('midimessage'),{data:new Uint8Array(bytes)}));
    // A main-thread ScriptProcessor can drop a whole callback while
    // shaders compile. Observe the exact frames on the audio clock.
    const add=Worklet.prototype.addModule,connect=AudioNode.prototype.connect;
    window.samples=[];
    Worklet.prototype.addModule=async function(url,options){
      await add.call(this,url,options);
      const tap=URL.createObjectURL(new Blob([`
        registerProcessor('capture',class extends AudioWorkletProcessor {
          process([[l,r]]){
            if(l&&r)this.port.postMessage([l,r]);
            return true;
          }
        });
      `],{type:'text/javascript'}));
      await add.call(this,tap);
      URL.revokeObjectURL(tap);
    };
    AudioWorkletNode.prototype.connect=function(dest,...args){
      if(dest===this.context.destination){
        const tap=new AudioWorkletNode(this.context,'capture');
        connect.call(this,tap,0);
        connect.call(tap,dest);
        window.playback=this.context;
        tap.port.onmessage=({data:[l,r]})=>{
          for(let i=0;i<l.length;i++){
            if(samples.length||Math.max(Math.abs(l[i]),Math.abs(r[i]))>=2**-126)samples.push(l[i],r[i]);
          }
        };
      }
      return connect.call(this,dest,...args);
    };
  });
  // A tap that ended before the column loaded must not play over
  // the first live note. Hold the actual Wasm response for this tap.
  let load;
  const gate=new Promise(resolve=>{load=resolve;});
  await page.route('**/flute-*.wasm',async route=>{await gate;await route.continue();});
  const wasm=page.waitForResponse(r=>/\/flute-[a-f0-9]+\.wasm$/.test(r.url()));
  await page.goto(process.argv[2],{waitUntil:'domcontentloaded'});
  await page.keyboard.down('s');
  assert.equal(await page.textContent('#note'),'E4');
  await page.keyboard.up('s');
  assert.equal(await page.textContent('#note'),'—');
  load();
  await page.waitForSelector('#state[data-ready]');
  await page.waitForFunction(()=>playback.currentTime>.25);
  assert.equal(await page.evaluate(()=>samples.length),0,'replayed a released key on startup');
  await page.keyboard.down('g');
  const transport=await page.getAttribute('#state','data-transport');
  console.log('transport',transport);
  const forced=new URL(process.argv[2]).searchParams.get('audio');
  if(forced==='direct')assert.equal(transport,'direct');
  if(forced==='buffered')assert.equal(transport,await page.evaluate(()=>crossOriginIsolated?'shared':'port'));
  const count=128*375;
  await page.waitForFunction(n=>samples.length>=2*n,count);
  const captured=await page.evaluate(n=>samples.slice(0,2*n),count);
  const card=JSON.parse(execFileSync('python3',[fileURLToPath(new URL('../tools/flute_live.py',import.meta.url))]));
  const p=new Flutist(new WebAssembly.Module(await (await wasm).body()),card);
  p.gesture(69,1,.5);
  // The audio thread flushes subnormal pressures to zero, so the first
  // frames of an onset are silence there. Count from the first normal one.
  const flush=x=>Math.abs(x)<2**-126?0:x;
  const expected=[];
  while(expected.length<captured.length){
    p.render(128,false);
    for(let i=0;i<p.audio.length;i+=2){
      const l=flush(p.audio[i]),r=flush(p.audio[i+1]);
      if(expected.length||l||r)expected.push(l,r);
    }
    assert.ok(p.time<96000,'silent engine');
  }
  const mismatch=captured.findIndex((x,i)=>flush(x)!==expected[i]);
  assert.equal(mismatch,-1,'first differing interleaved sample '+mismatch);
  await page.evaluate(()=>document.querySelector('#player').open=true);
  await page.waitForFunction(()=>parseFloat(document.querySelector('#left-loads b').textContent)>0&&
    parseFloat(document.querySelector('#lip-size').textContent)>0);
  assert.equal(await page.locator('.hands b').count(),9);
  await page.getByRole('button',{name:'Hands',exact:true}).click();
  // The right ring finger operates F sharp. G lifts it even while
  // the keyboard shortcut for F sharp stays held.
  const contact=pressed=>page.waitForFunction(expected=>{
    const force=parseFloat(document.querySelectorAll('#right-loads b')[2].textContent);
    return expected ? force>0 : force===0;
  },pressed);
  await page.keyboard.down('r');
  await contact(true);
  await page.keyboard.down('f');
  await contact(false);
  await page.getByRole('button',{name:'Anatomy',exact:true}).click();
  await page.keyboard.up('f');
  await contact(true);
  await page.keyboard.up('r');
  await page.getByRole('button',{name:'Anatomy',exact:true}).click();
  assert.equal(await page.textContent('#scene-error'),'');
  await page.evaluate(()=>document.querySelector('#player').open=false);
  for(const view of ['Keys','Jet','Bore','Flute']){
    const n=await page.evaluate(()=>samples.length);
    await page.getByRole('button',{name:view,exact:true}).click();
    await page.waitForFunction(n=>samples.length>n+12000&&parseInt(document.querySelector('#pressure').textContent)>0,n);
    assert.equal(await page.textContent('#note'),'A4');
  }
  // Changing the next stroke leaves the held key sounding. Both
  // overlapping and released keys still follow last-finger priority.
  const style=page.locator('#articulation [aria-pressed=true]');
  assert.equal(await style.textContent(),'Auto');
  for(const name of ['Legato','Tongued','Auto']){
    await page.getByRole('button',{name,exact:true}).click();
    assert.equal(await style.textContent(),name);
    assert.equal(await page.textContent('#note'),'A4');
    await page.keyboard.down('s');
    assert.equal(await page.textContent('#note'),'E4');
    await page.keyboard.up('s');
    assert.equal(await page.textContent('#note'),'A4');
  }
  await page.keyboard.down('Shift');
  assert.equal(await page.textContent('#note'),'A5');
  await page.keyboard.up('Shift');
  await page.keyboard.up('g');
  await page.waitForFunction(()=>document.querySelector('#pressure').textContent==='0 Pa');
  // Holding a note while moving focus must not activate the gallery
  // on Enter repeat or Space release. A fresh press still works.
  const room=page.locator('#room');
  // Focusing another browsing context also blurs the window and
  // releases the sounding note while the physical key is still down.
  const focusFrame=await page.evaluateHandle(()=>{
    const frame=document.createElement('iframe');
    frame.style.cssText='position:fixed;width:1px;height:1px;pointer-events:none';
    return document.body.appendChild(frame);
  });
  for(const blur of [false,true])for(const code of ['Enter','NumpadEnter','Space']){
    const before=await room.getAttribute('aria-pressed');
    await page.locator('#keyboard button').nth(7).focus();
    await page.keyboard.down(code);
    assert.equal(await page.textContent('#note'),'A4');
    if(blur)await focusFrame.evaluate(frame=>frame.contentWindow.focus());
    await room.focus();
    await page.keyboard.down(code);
    assert.equal(await page.textContent('#note'),blur?'—':'A4');
    await page.keyboard.up(code);
    assert.equal(await page.textContent('#note'),'—');
    assert.equal(await room.getAttribute('aria-pressed'),before);
    await page.keyboard.press(code);
    assert.notEqual(await room.getAttribute('aria-pressed'),before);
    await page.keyboard.press(code);
  }
  const key=await page.locator('#keyboard button').nth(7).boundingBox();
  const x=key.x+key.width/2,y=key.y+key.height-14;
  await page.mouse.move(x,y);
  await page.mouse.down();
  await page.mouse.move(x,y-45);
  assert.equal(await page.textContent('#breath-value'),'108%');
  await page.mouse.move(x+key.width,y);
  assert.equal(await page.textContent('#note'),'B4');
  await page.mouse.up();
  assert.equal(await page.textContent('#breath-value'),'100%');
  // A primary release while the middle button is down must immediately
  // return to the held D. A new primary press can start another stroke.
  await page.keyboard.down('a');
  await page.mouse.move(x,y);
  await page.mouse.down();
  await page.mouse.down({button:'middle'});
  assert.equal(await page.textContent('#note'),'A4');
  await page.mouse.up();
  assert.equal(await page.textContent('#note'),'D4');
  await page.mouse.move(x+key.width,y);
  assert.equal(await page.textContent('#note'),'D4');
  await page.mouse.down();
  assert.equal(await page.textContent('#note'),'B4');
  await page.mouse.up();
  await page.mouse.up({button:'middle'});
  assert.equal(await page.textContent('#note'),'D4');
  await page.keyboard.up('a');
  assert.equal(await page.textContent('#note'),'—');
  await page.setViewportSize({width:390,height:818});
  await page.click('#upper');
  await page.locator('#keyboard button').nth(2).tap();
  await page.waitForFunction(()=>parseInt(document.querySelector('#pressure').textContent)>0);
  await page.waitForFunction(()=>document.querySelector('#pressure').textContent==='0 Pa');
  // A single touch can leave one note held while the player adjusts
  // the jet. Cutting off the breath keeps the fingering in place.
  await page.click('#phrasing summary');
  await page.click('#brush');
  assert.equal(await page.getAttribute('#brush','aria-pressed'),'true');
  await page.click('#hold');
  await page.locator('#keyboard button').nth(7).tap();
  await page.waitForFunction(()=>parseInt(document.querySelector('#pressure').textContent)>0);
  assert.equal(await page.textContent('#note'),'A5');
  for(const id of ['reach','aim','closure','supply']){
    await page.locator('#'+id).press('Home');
  }
  assert.equal(await page.textContent('#reach-value'),'-6.5%');
  assert.equal(await page.textContent('#aim-value'),'-14%');
  assert.equal(await page.textContent('#closure-value'),'24 ms');
  await page.waitForFunction(()=>document.querySelector('#pressure').textContent==='0 Pa');
  assert.equal(await page.textContent('#note'),'A5');
  await page.click('#low');
  await page.locator('#keyboard button').nth(7).tap();
  assert.equal(await page.textContent('#note'),'A4');
  assert.equal(await page.textContent('#reach-value'),'-4.3%');
  await page.click('#upper');
  await page.locator('#keyboard button').nth(7).tap();
  assert.equal(await page.textContent('#reach-value'),'-6.5%');
  await page.click('#neutral');
  assert.equal(await page.getAttribute('#brush','aria-pressed'),'false');
  await page.waitForFunction(()=>parseInt(document.querySelector('#pressure').textContent)>0);
  // Hold V over a latched A. The second owner keeps the tongue down
  // after key-up. No key strike is needed to restart the air.
  await page.keyboard.down('v');
  await page.waitForFunction(()=>parseFloat(document.querySelector('#contact').textContent)>0&&
    parseInt(document.querySelector('#upstream').textContent)>0&&document.querySelector('#downstream').textContent==='0 Pa');
  await page.hover('#tongue');
  await page.mouse.down();
  await page.keyboard.up('v');
  assert.equal(await page.getAttribute('#tongue','aria-pressed'),'true');
  await page.mouse.up();
  await page.waitForFunction(()=>parseInt(document.querySelector('#pressure').textContent)>0);
  assert.equal(await page.textContent('#note'),'A5');
  await page.keyboard.down('v');
  await page.keyboard.press('Escape');
  await page.keyboard.up('v');
  assert.equal(await page.getAttribute('#tongue','aria-pressed'),'false');
  assert.equal(await page.getAttribute('#hold','aria-pressed'),'false');
  assert.equal(await page.textContent('#note'),'—');
  await page.click('#phrasing summary');
  // Assistive activations have no keyup. A repeated E must outlast the
  // first 280 ms tap, then return to any note held on the focused key.
  await page.locator('#keyboard button').nth(7).focus();
  for(const code of [null,'Space','Enter','NumpadEnter']){
    if(code)await page.keyboard.down(code);
    const resting=code?'A5':'—';
    assert.equal(await page.textContent('#note'),resting);
    const duringRepeat=await page.locator('#keyboard button').nth(2).evaluate(key=>new Promise(resolve=>{
      key.click();
      setTimeout(()=>key.click(),160);
      setTimeout(()=>resolve(document.querySelector('#note').textContent),340);
    }));
    assert.equal(duringRepeat,'E5',`repeating E5 over ${code??'silence'}`);
    await page.waitForFunction(()=>document.querySelector('#note').textContent!=='E5');
    assert.equal(await page.textContent('#note'),resting,`after E5 releases over ${code??'silence'}`);
    if(code)await page.keyboard.up(code);
    assert.equal(await page.textContent('#note'),'—');
  }
  // The port can be ready before the audio clock. A stale D must
  // not sound when the visitor is already holding A on channel 2.
  await page.evaluate(async()=>{
    await playback.suspend();
    playback.resume=()=>new Promise(resolve=>{window.resume=()=>resolve(AudioContext.prototype.resume.call(playback));});
  });
  await page.click('#midi');
  await page.waitForFunction(()=>document.querySelector('#midi-status').textContent==='Keys');
  await page.evaluate(()=>{midi(0x90,62,127);midi(0x80,62,80);midi(0x91,81,127);});
  assert.equal(await page.textContent('#note'),'A5');
  assert.match(await page.textContent('#midi-playing'),/Keys · Ch 2/);
  await page.evaluate(()=>resume());
  await page.waitForFunction(()=>parseInt(document.querySelector('#pressure').textContent)>0);
  await page.click('#articulation [value=auto]');
  await page.evaluate(()=>midi(0xb0,68,127));
  assert.match(await page.textContent('#technique'),/MIDI legato/);
  await page.evaluate(()=>midi(0xb0,92,127));
  assert.equal(await page.textContent('#strokes-value'),'8/s');
  await page.evaluate(()=>midi(0xb0,92,0));
  assert.equal(await page.textContent('#strokes-value'),'Off');
  await page.keyboard.down('v');
  await page.waitForFunction(()=>document.querySelector('#pressure').textContent==='0 Pa');
  assert.equal(await page.textContent('#note'),'A5');
  await page.keyboard.up('v');
  await page.waitForFunction(()=>parseInt(document.querySelector('#pressure').textContent)>0);
  await page.click('#articulation [value=tongued]');
  assert.doesNotMatch(await page.textContent('#technique'),/legato/);
  await page.click('#articulation [value=auto]');
  await page.evaluate(()=>midi(0xb0,68,0));
  assert.doesNotMatch(await page.textContent('#technique'),/legato/);
  await page.evaluate(()=>{midi(0xb0,66,127);midi(0x81,81,127);midi(0x92,79,60);midi(0x92,79,0);});
  assert.equal(await page.textContent('#note'),'A5');
  await page.evaluate(()=>midi(0xb0,66,0));
  assert.equal(await page.textContent('#note'),'—');
  await page.waitForFunction(()=>document.querySelector('#pressure').textContent==='0 Pa');
  // Stop the whole MPE zone, including a sustained member playing
  // repeated strokes. A panic on a sibling must leave it alone.
  await page.evaluate(()=>{
    midi(0xb0,92,127);midi(0xb0,64,127);
    midi(0x91,81,100);midi(0x81,81,64);midi(0xb2,120,0);
  });
  assert.equal(await page.textContent('#note'),'A5');
  await page.evaluate(()=>midi(0xb0,120,0));
  assert.equal(await page.textContent('#note'),'—');
  await page.evaluate(()=>midi(0xb0,121,0));
  // Range changes follow the labels, including a local press while
  // absolute MIDI is showing a different row. An out-of-range note
  // leaves the current fingering alone.
  await page.evaluate(()=>midi(0x9f,59,92));
  assert.equal(await page.textContent('#note'),'B3');
  assert.equal(await page.getAttribute('#foot','aria-pressed'),'true');
  assert.equal(await page.locator('#keyboard .sharp').count(),5);
  await page.keyboard.down('e');
  assert.equal(await page.textContent('#note'),'C♯4');
  await page.keyboard.up('e');
  assert.equal(await page.textContent('#note'),'B3');
  await page.evaluate(()=>{midi(0x90,96,96);midi(0x90,97,124);});
  assert.equal(await page.textContent('#note'),'C7');
  assert.match(await page.textContent('#midi-status'),/B3 to C7/);
  assert.equal(await page.getAttribute('#top','aria-pressed'),'true');
  await page.evaluate(()=>{midi(0x80,96,0);midi(0x8f,59,0);});
  assert.equal(await page.textContent('#note'),'—');
  await page.click('#top');
  await page.keyboard.down('u');
  assert.equal(await page.textContent('#note'),'A♯6');
  await page.keyboard.up('u');
  await page.keyboard.down('Shift');
  await page.click('#foot');
  assert.equal(await page.getAttribute('#foot','aria-pressed'),'true');
  await page.keyboard.up('Shift');
  await page.click('#top');
  await page.keyboard.press('[');
  assert.equal(await page.getAttribute('#upper','aria-pressed'),'true');
  // A player with only a breath controller uses typing for the keys.
  await page.evaluate(()=>midi(0xbf,2,0));
  await page.keyboard.down('g');
  assert.equal(await page.textContent('#breath-value'),'0%');
  await page.evaluate(()=>midi(0xbf,2,127));
  assert.equal(await page.textContent('#breath-value'),'110%');
  await page.waitForFunction(()=>parseInt(document.querySelector('#pressure').textContent)>0);
  await page.evaluate(()=>midi(0xbf,2,0));
  await page.waitForFunction(()=>document.querySelector('#pressure').textContent==='0 Pa');
  await page.click('#midi');
  assert.notEqual(await page.textContent('#breath-value'),'0%');
  await page.keyboard.up('g');
  assert.equal(await page.getAttribute('#state','data-underruns'),'0');
  // A short tail after a stall cannot reach the usual six-block prefill.
  // Run the actual worklet with one published terminal block.
  if(transport==='shared'){
    const final=await page.evaluate(async size=>{
      const ring=new SharedArrayBuffer(8+12*4*size);
      const packet=new Float32Array(ring,8,size);
      packet[949]=128;packet[950]=1;packet[951]=.5;
      Atomics.store(new Int32Array(ring,0,2),0,1);
      const tail=new AudioWorkletNode(playback,'flute-output',{
        processorOptions:{blocks:12,ring},numberOfInputs:0,
        numberOfOutputs:5,outputChannelCount:[2,1,1,1,1],
      });
      const snapshot=new Promise(resolve=>{tail.port.onmessage=({data})=>resolve(data);});
      tail.connect(playback.destination,0);
      const frame=await Promise.race([snapshot,new Promise(resolve=>setTimeout(resolve,2000))]);
      tail.disconnect();
      return frame&&[frame[181],frame[183]];
    },packetSize);
    assert.deepEqual(final,[128,.5]);
  }
  assert.deepEqual([files,errors],[[],[]]);
  console.log(count,'exact stereo frames, four views, register, priority, slide, touch, no queue underruns or recordings',
    await page.evaluate(()=>playback.playbackStats?.toJSON?.()??'device statistics unavailable'));
}finally{await browser.close()}
