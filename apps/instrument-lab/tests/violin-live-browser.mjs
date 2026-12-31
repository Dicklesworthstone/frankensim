// node tests/violin-live-browser.mjs SITE_ROOT|URL chromium|webkit OUTPUT_PREFIX
// SITE_ROOT holds violin/live/index.html. Two MIDI keyboards play the real page and solver.
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {preview} from 'vite'
import {silenceSpeakers} from './silent-speakers.mjs'
const [site,engine,prefix]=process.argv.slice(2)
const url=/^https?:/.test(site)?site:null
const pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||'playwright')
const phone=engine==='webkit'
const server=url?null:await preview({configFile:false,publicDir:false,logLevel:'error',
  build:{outDir:site},preview:{host:'127.0.0.1',port:0,open:false}})
let browser
try{
  browser=await pw[engine].launch({headless:true,executablePath:phone?process.env.WEBKIT_BIN:process.env.CHROME_BIN,
    args:phone?[]:['--mute-audio',...process.env.VIOLIN_METAL?['--enable-unsafe-webgpu','--use-angle=metal']:[]]})
  const page=await browser.newPage({viewport:phone?{width:390,height:844}:{width:1320,height:910},hasTouch:true,
    isMobile:phone,deviceScaleFactor:phone?3:1,
    userAgent:'frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)'})
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.addInitScript(silenceSpeakers)
  if(process.env.VIOLIN_WEBGL)await page.addInitScript(()=>Object.defineProperty(navigator,'gpu',{value:undefined}))
  await page.addInitScript(fake=>{
    // Read the stereo mix ahead of the silenced speaker.
    window.contexts=0
    window.AudioContext=class extends AudioContext{constructor(...a){super(...a);window.contexts++}}
    const connect=AudioNode.prototype.connect
    AudioNode.prototype.connect=function(target,...rest){
      if(this instanceof ChannelMergerNode&&target===this.context.destination){
        window.mix=new AnalyserNode(this.context,{fftSize:16384})
        connect.call(this,window.mix)
      }
      return connect.call(this,target,...rest)
    }
    window.level=()=>{
      const x=new Float32Array(16384);mix.getFloatTimeDomainData(x)
      return Math.sqrt(x.reduce((s,v)=>s+v*v,0)/x.length)
    }
    // The strongest period near a pitch, by normalised autocorrelation.
    window.pitchNear=hz=>{
      const x=new Float32Array(16384);mix.getFloatTimeDomainData(x)
      let best=0,at=0
      for(let lag=Math.floor(48000/hz/1.09);lag<=48000/hz*1.09;lag+=1/8){
        const k=Math.floor(lag),f=lag-k
        let xy=0,yy=0,xx=0
        for(let i=0;i<14000;i++){
          const y=x[i+k]*(1-f)+x[i+k+1]*f
          xy+=x[i]*y;yy+=y*y;xx+=x[i]*x[i]
        }
        const r=xy/Math.sqrt(xx*yy)
        if(r>best){best=r;at=lag}
      }
      return {hz:48000/at,r:best}
    }
    if(!fake)return
    const inputs=new Map(['Keys','Pads'].map(name=>[name,Object.assign(new EventTarget(),{id:name,name,
      state:'connected',connection:'closed',async open(){this.connection='open';return this}})]))
    const access=Object.assign(new EventTarget(),{inputs,outputs:new Map()})
    const fresh=location.hash==='#first-play'
    window.requests=0
    navigator.requestMIDIAccess=async()=>{
      window.requests++
      if(fresh&&window.requests===1)throw new DOMException('Declined','NotAllowedError')
      return access
    }
    Object.defineProperty(navigator,'permissions',{configurable:true,value:{query:async()=>({state:fresh?'prompt':'granted'})}})
    window.midi=(name,...bytes)=>inputs.get(name).dispatchEvent(
      Object.assign(new Event('midimessage'),{data:Uint8Array.from(bytes)}))
    window.pullCable=name=>{inputs.get(name).state='disconnected';access.dispatchEvent(new Event('statechange'))}
    // Playwright's evaluate counts as a click. Send the first note from the page itself.
    if(fresh)return
    const early=setInterval(()=>{
      const ports=document.querySelector('#ports')?.textContent
      if(ports!=='MIDI · Keys · Pads')return
      clearInterval(early)
      const touched=navigator.userActivation.hasBeenActive
      window.midi('Keys',0x90,69,90)
      window.first={ports,touched,contexts:window.contexts,button:document.querySelector('#midi').textContent,
        message:document.querySelector('#message').textContent,heard:document.querySelector('#heard').textContent}
      window.midi('Keys',0x80,69,0)
    },20)
  },!phone)
  page.setDefaultTimeout(20000)
  await page.goto(url||'http://127.0.0.1:'+server.httpServer.address().port+'/violin/live/')
  const text=id=>page.innerText(id)
  const settle=ms=>page.waitForTimeout(ms),lost=route=>route.abort()
  const wide=()=>page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)
  const loadAt=loaded=>page.waitForFunction(loaded=>{
    const n=parseFloat(document.querySelector('#load').textContent)
    return loaded?n>.12:n===0
  },loaded)
  const heldStrokes=async()=>{
    if(process.env.VIOLIN_METAL){
      await page.waitForSelector('#instrument[data-ready]',{timeout:55000})
      assert.equal(await page.getAttribute('#angles [aria-pressed=true]','data-view'),'7')
      assert.equal(await page.getAttribute('#tissue [aria-pressed=true]','data-layer'),'tendons')
      if(phone){
        const buffer=await page.getAttribute('#instrument','data-buffer')
        const [w,h]=buffer.split('×').map(Number)
        assert(w*h<=900000&&w>350&&h>300,buffer)
        const keys=await page.locator('#melody').boundingBox()
        assert(keys.y<(await page.locator('#controls').boundingBox()).y)
        const surface=await page.locator('#instrument').boundingBox()
        assert(keys.y+keys.height-surface.y<page.viewportSize().height)
        assert.equal(await page.locator('#instrument').evaluate(c=>getComputedStyle(c).touchAction),'pan-y')
      }
      await page.keyboard.down('KeyX')
      await page.waitForFunction(()=>document.querySelector('.handStudies button:last-child b')?.textContent==='G·1')
      // A few leader lines and a label on a transparent panel are
      // insufficient. Both hands occupy a substantial part of the crop.
      const crops=()=>page.locator('.handStudies canvas').evaluateAll(images=>images.map(c=>{
        const pixels=c.getContext('2d').getImageData(0,0,c.width,c.height).data
        let solid=0
        for(let i=3;i<pixels.length;i+=4)if(pixels[i]>128)solid++
        return solid>c.width*c.height*.2
      }))
      assert.deepEqual(await crops(),[true,true])
      for(const [n,view] of [[1,9],[0,8]]){
        const panel=page.locator('.handStudies button').nth(n)
        if(phone)await panel.tap()
        else await panel.click()
        assert.equal(await page.getAttribute('#angles [aria-pressed=true]','data-view'),String(view))
        assert.equal(await text('#heard'),'A3')
        await page.click('[data-view="7"]')
      }
      await page.keyboard.up('KeyX')
      await loadAt(false)
      if(phone&&process.env.VIOLIN_WEBGL){
        // After the final D, four fingers damp the strings. Sleep then
        // returns to the frog in one frame, outside the old wrist crop.
        await page.tap('#tour')
        assert.equal(await page.getAttribute('#tour','aria-pressed'),'true')
        await page.waitForFunction(()=>document.querySelector('#tour').getAttribute('aria-pressed')==='false')
        await page.waitForFunction(()=>document.querySelector('.handStudies button:last-child b').textContent.includes('E·4'))
        await page.waitForFunction(()=>document.querySelector('.handStudies button:last-child b').textContent==='Free')
        assert.deepEqual(await crops(),[true,true])
      }
    }
    for(const kind of ['detache','martele','staccato','tremolo','portato']){
      await page.click('[data-stroke='+kind+']')
      await page.keyboard.down('KeyN')
      await loadAt(true)
      const note=await text('#heard')
      assert.equal(note,'E4')
      if(kind==='tremolo'){
        assert(await page.isVisible('#tremoloRate'))
        await page.press('#tremoloRate','End')
        assert.equal(await page.getAttribute('#tremoloRate','aria-valuetext'),'13 strokes per second')
      }
      // A new selection is for the next note. It can't interrupt a held draw.
      await page.click('[data-stroke=legato]')
      assert(await page.isHidden('#tremoloRate'))
      if(kind==='detache'||kind==='tremolo'||kind==='portato'){
        await settle(690)
        assert(parseFloat(await text('#load'))>.12)
      }else await loadAt(false)
      assert.equal(await text('#heard'),note)
      await page.keyboard.up('KeyN')
      await loadAt(false)
    }
    if(phone)await page.click('[data-stroke=spiccato]')
    else await page.evaluate(()=>{
      midi('Pads',0x90,54,127)
      midi('Pads',0x80,54,0)
    })
    assert.equal(await page.getAttribute('[data-stroke=spiccato]','aria-pressed'),'true')
    if(phone)await page.keyboard.down('KeyN')
    else await page.evaluate(()=>midi('Keys',0x90,64,85))
    // A complete bounce can fall between animation frames. The trace
    // retains the load while the held finger and lifted bow settle.
    await page.waitForFunction(()=>document.querySelector('#rebound').textContent==='Rebounded'
      &&parseFloat(document.querySelector('#onHair').textContent)>0)
    assert.equal(await text('#heard'),'E4')
    assert(parseFloat(await text('#impact'))>.1)
    assert(parseFloat(await text('#dwell'))>0)
    assert(parseFloat(await text('#airPeak'))>0)
    await loadAt(false)
    await page.locator('#flightStudy').screenshot({path:prefix+'-bounce.png'})
    if(phone)await page.keyboard.up('KeyN')
    else await page.evaluate(()=>midi('Keys',0x80,64,0))
    await page.click('[data-stroke=staccato]')
    assert(await page.isHidden('#flightStudy'))
    await page.click('#example')
    await loadAt(true)
    await page.screenshot({path:prefix+'-stroke.png'})
    await page.keyboard.press('Escape')
    assert.equal(await text('#heard'),'—')
    await loadAt(false)
    await page.click('#tour')
    await page.waitForFunction(()=>document.getElementById('nowBowing').textContent.includes('Détaché'))
    await loadAt(true)
    assert.equal(await page.getAttribute('#tour','aria-pressed'),'true')
    assert(!await wide())
    if(phone)await page.keyboard.down('KeyZ')
    else await page.evaluate(()=>midi('Keys',0x90,55,90))
    assert.equal(await text('#heard'),'G3')
    assert.equal(await page.getAttribute('#tour','aria-pressed'),'false')
    assert(await page.isHidden('#nowBowing'))
    assert.equal(await page.getAttribute('[data-stroke=staccato]','aria-pressed'),'true')
    await loadAt(false)
    if(phone)await page.keyboard.up('KeyZ')
    else await page.evaluate(()=>midi('Keys',0x80,55,0))
    await page.click('#reset')
    assert.equal(await page.getAttribute('[data-stroke=legato]','aria-pressed'),'true')
    assert.equal(await page.inputValue('#tremoloRate'),'8')
  }
  if(phone){
    // This engine has no Web MIDI. The page must not offer it, and must still play.
    assert.equal(await page.isHidden('#midi'),true)
    assert.equal(await page.isHidden('#midiHelp'),true)
    assert.equal(await page.isVisible('#noMidi'),true)
    // A phone asks for the acoustic paths with the first sound, not on
    // arrival. A line that is down is waited out. A tap from before the
    // wait does not sound after it.
    await settle(1500)
    assert.equal(await page.evaluate(()=>performance.getEntriesByType('resource').filter(r=>/\/model-/.test(r.name)).length),0)
    await page.route('**/model-*.bin',lost)
    await page.tap('#melody button[data-midi="57"]')
    await page.waitForFunction(()=>document.querySelector('#message').textContent.startsWith('The connection was lost'))
    await page.unroute('**/model-*.bin',lost)
    await page.waitForFunction(()=>document.querySelector('#start').textContent==='Sound on')
    assert.match(await text('#message'),/Hold a note/)
    await settle(400)
    // A tap can start and finish between two force readouts. The
    // analyser keeps 341 ms of the actual output, including the attack.
    assert.equal(await page.evaluate(()=>level()),0)
    await page.tap('#melody button[data-midi="57"]')
    await page.waitForFunction(()=>level()>1e-4)
    await loadAt(false)
    await page.keyboard.down('KeyB')
    await settle(900)
    assert(await page.evaluate(()=>level())>1e-4)
    // A Mac does not report the key-up of a letter while Command is down.
    await page.keyboard.down('Meta')
    await loadAt(false)
    await page.keyboard.up('Meta')
    await page.keyboard.up('KeyB')
    assert.equal(await page.locator('output:not([aria-live=off])').count(),0)
    await heldStrokes()
    // The 3D code did not arrive. The same button asks for it again, and
    // the picture lets a thumb scroll the page.
    const second=await browser.newPage({viewport:{width:844,height:390},hasTouch:true,isMobile:true})
    second.setDefaultTimeout(60000)
    second.on('pageerror',e=>errors.push(e.message))
    await second.route('**/stage-*.js',lost)
    await second.goto(page.url())
    await second.tap('[data-view="0"]')
    await second.waitForFunction(()=>document.querySelector('#renderState').textContent.startsWith('The 3D view did not arrive'))
    await second.unroute('**/stage-*.js',lost)
    await second.tap('[data-view="0"]')
    await second.waitForSelector('#instrument[data-ready]')
    for(const id of ['#instrument','#picture'])
      assert.equal(await second.locator(id).evaluate(e=>getComputedStyle(e).touchAction),'pan-y')
    await second.screenshot({path:prefix+'-side.png'})
    await second.close()
  }else{
    const midi=(...a)=>page.evaluate(a=>window.midi(...a),a)
    const pitch=async hz=>{
      await settle(850)
      const heard=await page.evaluate(hz=>pitchNear(hz),hz)
      console.log('expected',hz.toFixed(1),'heard',heard.hz.toFixed(1),'r',heard.r.toFixed(3),await text('#where'))
      assert(heard.r>.9&&Math.abs(1200*Math.log2(heard.hz/hz))<25,JSON.stringify(heard))
    }
    const equal=n=>440*2**((n-69)/12)
    // Connected at load without a click. No sound can start until the visitor touches the page.
    await settle(1000)
    assert.deepEqual(await page.evaluate(()=>window.first),{ports:'MIDI · Keys · Pads',touched:false,contexts:0,
      button:'Disconnect MIDI',message:'Click or tap the page once so the browser allows sound, then play.',heard:'—'})
    await page.click('h1')
    await page.waitForFunction(()=>document.querySelector('#start').textContent==='Sound on')
    await page.screenshot({path:prefix+'-ready.png'})
    // Hold the wrist still to read pitch.
    await page.evaluate(()=>{const v=document.querySelector('#vibrato');v.value=0;v.oninput()})
    await midi('Keys',0x90,69,90)
    assert.equal(await text('#heard'),'A4')
    await pitch(equal(69))
    await page.screenshot({path:prefix+'-playing.png'})
    // G3. A second controller chooses the next physical stroke. Its
    // keys do not steal a sustained note, even between attack and lift.
    assert(await page.isVisible('#articulation[data-midi]'))
    for(const [i,stroke] of ['legato','detache','martele','staccato','portato','tremolo','spiccato'].entries()){
      await midi('Pads',0x91,48+i,88)
      await midi('Pads',0x81,48+i,19)
      assert.equal(await page.getAttribute('[data-stroke='+stroke+']','aria-pressed'),'true')
      assert.equal(await text('#heard'),'A4')
    }
    await midi('Pads',0x90,48,96)
    await midi('Pads',0x90,48,0)
    await loadAt(true)
    // Read the actual contact point returned by the solver. A centred
    // MPE slide yields to the hand again without reattacking the A.
    const station=mm=>page.waitForFunction(mm=>
      Math.abs(parseFloat(document.querySelector('#distance').value)-mm)<.4,mm)
    await page.press('#contactPoint','End')
    assert.equal(await page.getAttribute('#autoContact','aria-pressed'),'false')
    await station(42)
    await midi('Keys',0xb0,74,127)
    await station(20)
    await midi('Keys',0xb0,74,64)
    await station(42)
    await page.click('#autoContact')
    await page.waitForFunction(()=>parseFloat(document.querySelector('#distance').value)<32)
    assert.equal(await text('#heard'),'A4')
    assert.equal(await page.getAttribute('#autoContact','aria-pressed'),'true')
    // CC 11 can park the arm without releasing the finger. Restore
    // expression on the same key through the shared MIDI listener.
    await midi('Keys',0xb0,11,0)
    await page.waitForFunction(()=>document.querySelector('#speed').textContent==='0.00 m/s')
    assert.equal(await text('#heard'),'A4')
    await midi('Keys',0xb0,11,127)
    await page.waitForFunction(()=>parseFloat(document.querySelector('#speed').textContent)>.1)
    await pitch(equal(69))
    // The wheel slides the finger, and below the open string takes the next string down.
    await midi('Keys',0xe0,127,127)
    await pitch(equal(71))
    assert.match(await text('#where'),/A4 STRING · 2\.0 ST/i)
    await midi('Keys',0xe0,0,0)
    await pitch(equal(67))
    assert.match(await text('#where'),/D4 STRING · 5\.0 ST/i)
    await midi('Keys',0xe0,0,64)
    await midi('Keys',0x80,69,0)
    assert.equal(await text('#heard'),'—')
    // Pedal and velocity. Let the last loud note die away in the strings and room.
    await settle(2500)
    await midi('Keys',0xb0,64,127)
    await midi('Keys',0x90,64,12)
    await midi('Keys',0x80,64,0)
    await settle(1200)
    assert.equal(await text('#heard'),'E4')
    const soft=await page.evaluate(()=>level())
    await midi('Keys',0x90,64,127)
    await settle(1200)
    const loud=await page.evaluate(()=>level())
    console.log('velocity 12 to 127:',(20*Math.log10(loud/soft)).toFixed(1),'dB')
    assert(loud>3*soft)
    await midi('Keys',0x80,64,0)
    assert.equal(await text('#heard'),'E4')
    await midi('Keys',0xb0,64,0)
    assert.equal(await text('#heard'),'—')
    // An MPE member bends forty-eight semitones at full travel. Its
    // controller sends each note's pressure ahead of the note.
    await midi('Pads',0xd1,0)
    await midi('Pads',0x91,69,90)
    await midi('Pads',0xe1,8192/48&127,64+(8192/48>>7))
    await pitch(equal(70))
    await midi('Pads',0x81,69,0)
    await midi('Pads',0xe1,0,64)
    await loadAt(false)
    await heldStrokes()
    // Borrow the bow by typing while a second controller works the pedal.
    await page.click('[data-stroke=staccato]')
    await midi('Keys',0xb0,68,127)
    await midi('Keys',0x90,64,85)
    await loadAt(true)
    assert.match(await text('#performer'),/Keys · Ch 1 · Legato/)
    await settle(680)
    assert(parseFloat(await text('#load'))>.12,'CC 68 sustains the stroke')
    await page.keyboard.down('KeyB')
    assert(await page.isHidden('#performer'))
    await midi('Keys',0xd0,90)
    assert(await page.isHidden('#performer'))
    await page.keyboard.up('KeyB')
    assert.match(await text('#performer'),/Keys · Ch 1 · Legato/)
    await midi('Keys',0xb0,121,0)
    assert.equal(await text('#performer'),'Keys · Ch 1')
    await midi('Keys',0x80,64,0)
    assert(await page.isHidden('#performer'))
    // The shared CC 92 request overrides the selected short stop. Count
    // actual changes of direction in the solved probes, even during a bend.
    await midi('Keys',0xb0,92,64)
    await midi('Keys',0xd1,0)
    await midi('Keys',0x91,64,90)
    await loadAt(true)
    assert.match(await text('#performer'),/Keys · Ch 2 · Tremolo 9\.0\/s/)
    await midi('Keys',0xb1,92,127)
    await midi('Keys',0xe1,0,65)
    assert.match(await text('#performer'),/Tremolo 13\.0\/s/)
    const turns=await page.evaluate(async()=>{
      const directions=new Set()
      for(let i=0;i<42;i++){
        const label=document.querySelector('#bowWay').textContent
        if(label.startsWith('To '))directions.add(label)
        if(directions.size===2)break
        await new Promise(res=>setTimeout(res,25))
      }
      return Array.from(directions).sort()
    })
    assert.deepEqual(turns,['To frog','To tip'])
    await midi('Keys',0xb0,123,0)
    assert.equal(await text('#heard'),'—')
    await midi('Keys',0xb1,121,0)
    await midi('Keys',0xb0,92,0)
    await loadAt(false)
    await page.click('#reset')
    // Two controllers share the hand. Unplugging one leaves the other playing.
    await page.click('#showKeys')
    assert(await page.isHidden('#articulation'))
    await midi('Keys',0x90,62,80)
    await midi('Pads',0x91,69,80)
    assert.equal(await text('#heard'),'D4 · A4')
    await settle(500)
    await page.evaluate(()=>pullCable('Pads'))
    assert.equal(await text('#heard'),'D4')
    assert.equal(await text('#ports'),'MIDI · Keys')
    await midi('Keys',0x90,40,80)
    assert.match(await text('#message'),/E2 is outside/)
    await page.click('#stop')
    assert.equal(await text('#heard'),'—')
    // Touch returns to the sliders. Then disconnect.
    await page.click('#midi')
    assert.equal(await text('#midi'),'Connect MIDI')
    await midi('Keys',0x90,62,80)
    assert.equal(await text('#heard'),'—')
    await page.setViewportSize({width:390,height:844})
    await page.screenshot({path:prefix+'-narrow.png'})
    // The first note must not surprise a player with a MIDI prompt.
    // An explicit connection can be declined, then retried.
    await page.goto(page.url().split('#')[0]+'#first-play')
    await page.reload()
    assert.equal(await page.evaluate(()=>requests),0)
    await page.keyboard.down('KeyX')
    await loadAt(true)
    assert.equal(await page.evaluate(()=>requests),0)
    assert.equal(await text('#heard'),'A3')
    await page.keyboard.up('KeyX')
    await page.click('#midi')
    await page.waitForFunction(()=>document.querySelector('#ports').textContent.includes('denied'))
    await page.keyboard.press('KeyZ')
    assert.equal(await page.evaluate(()=>requests),1)
    await page.click('#midi')
    await page.waitForFunction(()=>document.querySelector('#ports').textContent==='MIDI · Keys · Pads')
    await midi('Keys',0x90,62,80)
    assert.equal(await text('#heard'),'D4')
    await page.click('#midi')
    assert.equal(await text('#heard'),'—')
    await page.keyboard.press('KeyZ')
    assert.equal(await page.evaluate(()=>requests),2)
  }
  await page.click('#showKeys')
  await page.click('#solo')
  assert(await page.isVisible('#articulation'))
  await page.click('[data-stroke=legato]')
  await page.locator('#keys').scrollIntoViewIfNeeded()
  // Each natural has a playable part past the sharps, including both
  // sides of the B4/C5 split on a narrow screen.
  const targets=await page.locator('#keys button').evaluateAll(keys=>keys.map(b=>{
    const r=b.getBoundingClientRect()
    const pick=document.elementFromPoint(r.x+.5*r.width,r.y+.8*r.height)
    return Number(pick?.closest('button')?.dataset.midi)
  }))
  assert.deepEqual(targets,Array.from({length:34},(_,i)=>55+i))
  await page.keyboard.down('BracketRight')
  assert.equal(await text('#heard'),'D6')
  await page.keyboard.down('Backslash')
  assert.equal(await text('#heard'),'E6')
  await loadAt(true)
  await settle(860)
  const high=await page.evaluate(()=>pitchNear(440*2**(19/12)))
  console.log('E6',high)
  assert(high.r>.9&&Math.abs(1200*Math.log2(high.hz/440)-1900)<25)
  await page.keyboard.up('Backslash')
  assert.equal(await text('#heard'),'D6')
  await page.keyboard.up('BracketRight')
  await page.screenshot({path:prefix+'-compass.png'})
  await page.click('#showStrings')
  assert(await page.isVisible('#articulation'))
  await page.click('#chords')
  assert(await page.isHidden('#articulation'))
  assert.equal(await wide(),false,'the page scrolls sideways')
  await page.screenshot({path:prefix+'-end.png'})
  assert.deepEqual(errors,[])
  console.log(engine,browser.version(),'ok')
}finally{
  await browser?.close()
  await server?.close()
}
