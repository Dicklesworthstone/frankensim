// VIOLIN_LIVE_PAGE=... node --test tests/violin-live.test.mjs
// G0/G3/G5 on the shipping WebAssembly instance and its actual physical cards.
import {readFileSync} from 'node:fs'
import {dirname,resolve} from 'node:path'
import {test as run} from 'node:test'
import {runInNewContext} from 'node:vm'
import assert from 'node:assert/strict'
import {Group,Vector3} from 'three'
import {Surface,anatomyLayer,seatedHands,wristFrame} from '../src/celloHands.ts'
import nails from '../../../data/anatomy/human/fingernails.json' with {type:'json'}
import {liveHand,violinist,stance} from '../src/violinHands.ts'
import {decodeMidiExpression} from '../src/live/midiInput.ts'
import {bowGesture,bowStroke,violinHands} from '../src/violinMidi.ts'

const path=process.env.VIOLIN_LIVE_PAGE
const test=(name,body)=>run(name,{skip:path?false:'Set VIOLIN_LIVE_PAGE to a built Play-Violin.html'},body)
const html=path&&readFileSync(path,'utf8')
function bytes(id,page=html){
  // The hosted page names a file beside it. A saved page carries the bytes.
  const tag=page.match(new RegExp('<script id="'+id+'" type="application/octet-stream"(?: data-src="([^"]+)")?>([^<]*)</script>'))
  assert(tag)
  if(!tag[1])return Buffer.from(tag[2],'base64')
  return readFileSync(resolve(dirname(page===html?path:process.env.VIOLIN_REFERENCE_PAGE),tag[1]))
}
const module=path&&new WebAssembly.Module(bytes('wasm'))
const model=path&&bytes('model')
const cardBytes=path&&model.length-16*48000*4
function violin(held=true){
  const v=new WebAssembly.Instance(module).exports
  new Uint8Array(v.memory.buffer,v.card(),cardBytes).set(model.subarray(0,cardBytes))
  assert(v.init(cardBytes))
  if(held){
    const {grip,crossing,suspension}=JSON.parse(html.split("data-setup='")[1].split("'")[0])
    new Float64Array(v.memory.buffer,v.card(),grip.length).set(grip)
    assert(v.grasp(grip.length*8,1))
    assert(v.anticipate_grip())
    assert(v.recruit())
    assert(v.crossing_speed(...crossing))
    if(suspension)assert(v.suspension(...suspension))
  }
  v.controls(.58,0,1)
  const block=new Float32Array(v.memory.buffer,v.buffer(),1080)
  const times=[]
  function play(count,quantum=128){
    const out=Array.from({length:8},()=>new Float32Array(count))
    for(let j=0;j<count;j+=quantum){
      const n=Math.min(quantum,count-j)
      const begin=performance.now()
      assert(v.render(n))
      times.push(performance.now()-begin)
      for(let i=0;i<8;i++)out[i].set(block.subarray(135*i,135*i+n),j)
    }
    return out
  }
  return {v,play,times,block}
}
const rms=a=>Math.sqrt(a.reduce((s,x)=>s+x*x,0)/a.length)

test('G0 a single suspended line excites only its two physical ports',()=>{
  const v=new WebAssembly.Instance(module).exports
  // A bare lab wire on a flexible support. One oblique mode couples the
  // axes. Leave the other six ports disconnected, including at the sensor.
  const data=new Float64Array([
    1,.32,0,.01,.1,1e-5,1100,2,
    .7,.009,.003,1200,36,90,7e9,2e6,24,48,
    .32,45,.002,2e-5,0,0,.026,1500,1.2,10,0,.055,0,0,.998,.997,.989,.13,
    1950,12,1,0,0,0,.2,0,0,0
  ])
  new Float64Array(v.memory.buffer,v.card(),data.length).set(data)
  assert(v.init(data.byteLength))
  const block=new Float32Array(v.memory.buffer,v.buffer(),1080)
  v.note(3,0,1,false)
  assert(v.render(128))
  assert(block.every(x=>x===0))
  v.note(0,0,1,false)
  const energy=new Float64Array(8)
  for(let n=0;n<84;n++){
    assert(v.render(128))
    for(let i=0;i<8;i++){
      const q=block.subarray(135*i,135*i+128)
      assert(q.every(Number.isFinite))
      energy[i]+=rms(q)**2
    }
  }
  assert(energy[0]>0&&energy[4]>0)
  for(const i of [1,2,3,5,6,7])assert.equal(energy[i],0)
})

test('G0 refuse unresolved or incomplete assemblies without replaying the last block',()=>{
  const {v,play,block}=violin(false)
  v.note(0,0,1,false)
  play(4608)
  assert(block.some(x=>x!==0))
  const card=new Float64Array(v.memory.buffer,v.card(),cardBytes/8)
  for(const [i,x] of [[0,0],[0,1.5],[0,5],[1,NaN],[4,0],[9,-1],[12,1e200],[13,1.2],[17,513],[19,-1],[20,2],[21,1e250],[30,.1],[31,-1],[32,1.01],[90,0],[91,-1]]){
    const saved=card[i]
    card[i]=x
    assert(!v.init(cardBytes),'field '+i)
    assert(!v.render(128))
    assert(block.every(x=>x===0))
    card[i]=saved
  }
  for(const length of [0,cardBytes-1,cardBytes-8,v.capacity()+8])assert(!v.init(length))
  assert(v.init(cardBytes))
  assert(v.render(128))
  assert(block.every(x=>x===0))
})

function processor(page=html,ringFrames,held=true,mounted=true){
  // Run the embedded worklet and solver on a deterministic audio clock.
  const binary=page===html?module:new WebAssembly.Module(bytes('wasm',page))
  const input=page===html?model:bytes('model',page)
  let Processor
  runInNewContext(page.split('<script id="worklet" type="text/plain">')[1].split('</script>')[0],{
    sampleRate:48000,AudioWorkletProcessor:class {port={postMessage(){}}},
    registerProcessor:(_,type)=>{Processor=type}
  })
  const {grip,crossing,suspension,ringFrames:budget}=held?JSON.parse(page.split("data-setup='")[1].split("'")[0]):{}
  ringFrames??=budget
  const p=new Processor({processorOptions:{module:binary,card:input.subarray(0,-16*48000*4),ringFrames,grip,crossing,suspension:mounted?suspension:undefined}})
  const outputs=Array.from({length:8},()=>[new Float32Array(128)])
  const send=data=>p.port.onmessage({data})
  const advance=n=>{for(let i=0;i<n;i++)assert(p.process([],outputs))}
  send({type:'controls',level:.58,vibrato:0,pressure:1})
  return {p,send,advance,outputs,room:input.subarray(-16*48000*4)}
}

// Supply a saved, self-contained page to compare both releases on the
// same audio clock without embedding a control performance in production.
if(process.env.VIOLIN_REFERENCE_PAGE)test('G5 without the new grip the reference phrase retains every force sample and room coefficient',()=>{
  const baseline=processor(readFileSync(process.env.VIOLIN_REFERENCE_PAGE,'utf8'),0,false)
  const current=processor(html,0,false)
  assert(current.room.equals(baseline.room),'room transfer changed')
  const notes=runInNewContext(html.split('const exercise=')[1].split('function finishPhrase')[0],
    {roots:[55,62,69,76]})
  assert(notes.length>0)
  for(const host of [baseline,current]){
    host.send({type:'player',firmness:1})
    host.send({type:'controls',level:.58,vibrato:.64,pressure:1})
    host.send({type:'phrase',serial:1,notes})
  }
  const frames=notes.reduce((total,n)=>total+n.frames,0)+96000
  let peak=0
  for(let i=0;i<frames;i+=128){
    for(const host of [baseline,current]){
      for(const [output] of host.outputs)output.fill(0)
      host.advance(1)
    }
    for(let k=0;k<8;k++){
      const a=baseline.outputs[k][0],b=current.outputs[k][0]
      assert(Buffer.from(a.buffer).equals(Buffer.from(b.buffer)), 'port '+k+' at frame '+i)
      for(const f of b)peak=Math.max(peak,Math.abs(f))
    }
  }
  assert(Number.isFinite(peak)&&peak>0)
})

test('G5 a spring mounting at rest leaves an ordinary held draw unchanged',()=>{
  const hosts=[processor(html,undefined,true,false),processor()]
  let peak=0
  for(const host of hosts){
    host.send({type:'player',firmness:1})
    host.send({type:'note',string:1,stop:2,effort:1,solo:true})
  }
  for(let i=0;i<150;i++){
    for(const host of hosts)host.advance(1)
    const [a,b]=hosts
    assert(Buffer.from(a.p.output.buffer,a.p.output.byteOffset,a.p.output.byteLength).equals(
      Buffer.from(b.p.output.buffer,b.p.output.byteOffset,b.p.output.byteLength)))
    peak=Math.max(peak,b.p.output[4*135+135+128])
  }
  assert(peak>0)
})

test('G3 a tap over a held key reaches the string before it returns',()=>{
  const {p,send,advance}=processor()
  for(const slide of [false,true]){
    const g={type:'note',string:0,stop:0,effort:1,slide}
    const tap=()=>{
      send({...g,stop:2,attack:true})
      send({...g,restore:true})
    }
    send(g)
    advance(40)
    tap()
    advance(20)
    assert(Math.abs(p.output[128]-2**(-2/12))<.001,'A3 speaking length')
    advance(20)
    assert(Math.abs(p.output[128]-1)<.001,'open G3 restored')
    tap()
    send({...g,effort:0})
    advance(40)
    assert.equal(p.output[130],0,'released G must not start again')
    send(g)
    send({...g,effort:0,interrupted:true})
    advance(10)
    assert.equal(p.output[130],0,'a cancelled touch must not bow the string')
  }
})

test('G3 striking the held key again brakes the bow without lifting the stop',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const a={type:'note',string:0,stop:2,effort:1,solo:true}
  send(a)
  advance(180)
  const speed=()=>p.output[129]
  const before=speed()
  assert(Math.abs(before)>.2)
  // The same key can arrive again with the pedal and Slide both on.
  send({...a,attack:true,restrike:true,slide:true})
  let minimum=Infinity
  for(let i=0;i<45;i++){
    advance(1)
    minimum=Math.min(minimum,Math.abs(speed()))
    assert.equal(p.v.landed(),1)
    assert(Math.abs(p.output[128]-2**(-2/12))<.001)
  }
  assert(minimum<.06,'bow did not brake, minimum '+minimum)
  assert(before*speed()<0,'the new stroke must use the other direction here')
})

test('G0 grip prediction requires a mounted handle at rest',()=>{
  const {v}=violin(false)
  assert.equal(v.anticipate_grip(),0)
  assert.equal(v.crossing_speed(2,.04),0)
  const {v:held}=violin()
  for(const bad of [[0,.04],[NaN,.04],[Infinity,.04],[2,-1],[2,NaN]])
    assert.equal(held.crossing_speed(...bad),0)
  held.musician(1)
  held.melody(0,0,false,false)
  assert.equal(held.anticipate_grip(),0)
  assert.equal(held.crossing_speed(2,.04),0)
})

test('G3 a long lever slows the wrist on the way back from the top string',()=>{
  const {v,play,block}=violin()
  const {grip,crossing:[speed,reach]}=JSON.parse(html.split("data-setup='")[1].split("'")[0])
  const step=Math.max(...[6,7,8].map(i=>Math.abs(grip[i+1]-grip[i])))
  const lane=()=>new Float32Array(v.memory.buffer,v.pose(),48)[5]
  v.musician(1)
  const across=string=>{
    v.melody(string,0,false,false)
    let frames=0
    while(v.landed()!==(1<<string)&&frames<12000){
      const before=lane(),x=block[131]
      play(48)
      // The outermost contact can be further away than bridge centre.
      // The crossing part of the centre motion must still fit the limit.
      const sweep=Math.abs(lane()-before)*step*(Math.min(block[131],x)+reach)
      assert(sweep<=speed*.001+1e-6,'swept '+sweep+' m in a millisecond')
      frames+=48
    }
    assert.equal(v.landed(),1<<string)
    return frames
  }
  const near=across(3)
  play(38400)
  assert(block[131]>.3,'the bow must have drawn away from the handle')
  assert(across(0)>near)
})

test('G3 the dissection fits both live hands and colours only the loaded tendon paths',()=>{
  const {hand}=JSON.parse(html.split("data-setup='")[1].split("'")[0])
  const neck=readFileSync(new URL('../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/neck-sections.tsv',import.meta.url),'utf8')
    .trim().split('\n').slice(2).map(row=>{
      const r=row.split('\t').map(Number)
      return [r[0],(r[4]+r[5])/2,(r[5]-r[4])/2,-r[7],-r[6]]
    })
  const finger=liveHand(hand),mount=violinist(neck)
  const scene=new Group(),skin=new Surface(scene,.61)
  const surface=seatedHands(scene,nails.digits.map(nail=>{
    const r=nail.jointWidth/2
    return {radii:[1.05*r,r,.82*r,.71*r],nail}
  }),{fullSleeve:true,closeSkin:true},stance.up)
  const {color,position,normal}=scene.children[0].geometry.attributes
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const draw=pose=>{
    skin.begin()
    for(const hand of [pose.left,pose.right])anatomyLayer(skin,hand,true)
    const n=3*skin.mark().v
    assert(position.array.subarray(0,n).every(Number.isFinite))
    assert(normal.array.subarray(0,n).every(Number.isFinite))
    return color.array.slice(0,n)
  }
  for(const [string,stop] of [[0,2],[3,12]]){
    send({type:'note',string,stop,effort:1,solo:true,slide:false})
    let packet
    p.port.postMessage=x=>{if(x?.length>=168)packet=x}
    p.countdown=120*128
    advance(120)
    const frame=finger(packet)
    const pose=mount(frame)
    // At both extremes keep the loaded pads on the oblique strings
    // and the little finger on the tilted cane, even after a cutaway.
    surface(pose,'bones')
    surface(pose,'tendons')
    const [,detail,sleeve,ribs]=scene.getObjectByName('Cellist').children
    assert(!sleeve.visible)
    assert(ribs.visible)
    const {arm,ligament,extension}=wristFrame(pose.right)
    assert(Math.abs(extension)<90)
    assert(arm(255,0,0).distanceTo(pose.right.elbow)<1e-8)
    assert(ligament.distanceTo(pose.right.wrist)<.025)
    const tips=detail.geometry.attributes.position
    const point=new Vector3()
    for(const pad of pose.left.digits.filter(d=>d.probe.mask&&d.probe.force>0)){
      let gap=Infinity
      for(let j=0;j<tips.updateRanges[0].count/3;j++)
        gap=Math.min(gap,point.fromBufferAttribute(tips,j).distanceTo(pad.contact))
      assert(gap<.0002,'exposed fingertip misses the loaded string by '+gap+' m')
    }
    surface(pose,'skin')
    assert(!ribs.visible)
    const [flesh,,coat]=scene.getObjectByName('Hand surface').children
    assert(!coat.material.transparent)
    const vertex=new Vector3(),points3d=flesh.geometry.attributes.position
    for(const arm of [pose.left,pose.right]){
      assert(Math.abs(arm.elbow.distanceTo(arm.wrist)-.255)<1e-8)
      assert(Math.abs(arm.elbow.distanceTo(arm.shoulder)-.302)<1e-8)
      for(const d of arm.digits){
        if(d.cane||!d.probe.force)continue
        const pad=flesh.worldToLocal(d.contact.clone())
        let gap=Infinity
        for(let j=0;j<points3d.count;j++)
          gap=Math.min(gap,vertex.fromBufferAttribute(points3d,j).distanceTo(pad))
        assert(gap<.001,'skin misses the loaded contact by '+gap+' mm')
      }
    }
    const i=pose.left.digits.slice(0,4).findIndex(d=>d.probe.force>0&&(d.probe.mask&(1<<string)))
    assert(i>=0)
    const pulls=pose.left.digits[i].probe.pulls
    assert.deepEqual(pulls,[...packet.slice(152+4*i,156+4*i)])
    assert.equal(pulls[0],packet[43+10*i])
    assert(pulls[0]>0&&pulls[1]>0&&pulls[3]>0)
    const before=draw(pose)
    const points=position.array.slice(0,before.length)
    for(const d of pose.right.digits.filter(d=>d.cane)){
      if(d.probe.force>0)assert(Math.abs(d.contact.distanceTo(d.cane.centre)-d.cane.radius)<1e-6)
    }
    const thumb=pose.right.digits[4].probe
    assert(thumb.force>0&&thumb.pulls.some(t=>t>0))
    thumb.pulls.fill(0)
    const after=draw(pose)
    assert.deepEqual(points,position.array.subarray(0,points.length))
    assert(after.every((t,i)=>t<=before[i])&&after.some((t,i)=>t<before[i]))
    p.packet=packet
  }
})

test('G3 preparing a catch changes the grip before it loads the string',()=>{
  const thumb=stroke=>{
    const {p,send,advance}=processor()
    send({type:'player',firmness:1})
    send({type:'controls',level:.58,vibrato:0,pressure:1,stroke})
    send({type:'note',string:3,stop:9,effort:1,solo:true,slide:false})
    const hand=new Float32Array(p.v.memory.buffer,p.v.limbs(),68)
    for(let i=0;i<6;i++){
      advance(1)
      assert.equal(p.v.bowed(),0)
      assert.equal(p.v.landed(),0)
      assert.equal(hand[62],0,'no requested bearing load in flight')
      assert.equal(hand[63],0,'no applied bearing load in flight')
    }
    // At the frog the little finger unloads and the opposing thumb follows.
    return hand[8+5*9+4]
  }
  assert(thumb('martele')<thumb('legato'))
})

test('G3 the same line can continue, turn, catch, pulse or stop under the fingers',()=>{
  for(const stroke of ['legato','detache','martele','staccato','portato']){
    const {p,send,advance}=processor()
    send({type:'player',firmness:1})
    send({type:'controls',level:.58,vibrato:0,pressure:1,stroke})
    const key={type:'note',string:1,effort:1,solo:true}
    const speed=()=>p.output[135+129], load=()=>p.output[135+130]
    send({...key,stop:2})
    advance(7)
    while(!p.v.landed()&&p.clock<4800)advance(1)
    assert.equal(p.v.landed(),2)
    advance(6)
    if(stroke==='martele')assert(Math.abs(speed())<.02&&load()>.75,'preload before drawing')
    advance(37)
    const start=speed()
    assert(Math.abs(start)>.25,stroke+' failed to draw')
    advance(67)
    if(stroke==='staccato')assert(load()<.002,'a held finger must let the bow unload')
    else assert(load()>.2)
    send({...key,stop:4,attack:true,slide:true})
    advance(54)
    assert.equal(p.v.landed(),2)
    assert(Math.abs(speed())>.25,stroke+' did not speak on the second note')
    if(stroke==='legato'||stroke==='staccato'||stroke==='portato')assert(speed()*start>0,stroke)
    else assert(speed()*start<0,stroke)
    // Keeping a key down while bending its pitch must not fire a second bite.
    const before=speed()
    send({...key,stop:4.1,slide:true,motion:true})
    advance(7)
    if(stroke!=='staccato')assert(speed()*before>0&&Math.abs(speed())>.2,stroke)
    advance(190)
    if(stroke==='martele'||stroke==='staccato')assert(load()<.002)
    else assert(load()>.2)
  }
})

test('G5 a tapped accent gets the same catch and release in 0, 1, 83 or 128 frames',()=>{
  function tap(sizes){
    const {p,send}=processor()
    send({type:'player',firmness:1})
    send({type:'controls',level:.58,vibrato:0,pressure:1,stroke:'martele'})
    const key={type:'note',string:3,stop:9,effort:1,solo:true}
    send(key)
    send({...key,effort:0})
    const out=Array.from({length:8},()=>new Float32Array(16384))
    let release
    for(let i=0,j=0;i<out[0].length;j++){
      const end=Math.min(i+sizes[j%sizes.length],out[0].length)
      const clock=p.clock
      assert(p.process([],out.map(x=>[x.subarray(i,end)])))
      assert.equal(p.clock-clock,end-i)
      if(!p.running)release??=p.until-p.ringFrames
      i=end
    }
    assert(release>=2880+1152 && release<14000,'release at '+release)
    assert(rms(out[3])>.01)
    return {out,release}
  }
  assert.deepEqual(tap([0,1,83,128]),tap([128]))
})

test('G3 portato renews the hand pressure on a repeated note without lifting',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  send({type:'controls',level:.58,vibrato:0,pressure:1,stroke:'portato'})
  const key={type:'note',string:1,stop:3,effort:1,solo:true}
  send(key)
  advance(103)
  const before=p.output[135+129]
  const weight=p.output[135+130]
  send({...key,restrike:true})
  const load=[]
  for(let i=0;i<85;i++){
    advance(1)
    assert.equal(p.v.landed(),2)
    assert(p.output[135+129]*before>0,'the arm kept moving in the same direction')
    load.push(p.output[135+130])
  }
  // Portato lightens a continuing bow, then leans back in.
  const low=Math.min(...load.slice(0,24))
  assert(Math.min(...load)>.12,'hair lost contact during the check')
  assert(low<.9*Math.min(weight,load.at(-1)),[weight,low,load.at(-1)].join(','))
})

test('G3 tremolo turns the bow over a seated finger through a bend and stops on lift',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const controls={type:'controls',level:.58,vibrato:0,pressure:1,stroke:'tremolo'}
  send(controls)
  const key={type:'note',string:1,stop:2,effort:1,solo:true}
  send(key)
  const turns=[]
  let last=0
  for(let i=0;i<390;i++){
    if(i===112)send({...key,stop:2.25,slide:true,motion:true})
    if(i===183)send({...controls,stroke:'legato'})
    advance(1)
    if(i<30)continue
    assert.equal(p.v.landed(),2)
    const speed=p.output[135+129]
    if(Math.abs(speed)<.12)continue
    if(speed*last<0)turns.push(p.clock)
    last=speed
  }
  assert(turns.length>=7&&turns.length<=8,turns.join(','))
  for(let i=1;i<turns.length;i++)assert(Math.abs(turns[i]-turns[i-1]-6000)<700,turns.join(','))
  // A fresh connected key ends tremolo. No delayed turn can arrive
  // under the slur, while the instrument rings or on a later attack.
  send({...key,stop:4,attack:true})
  advance(32)
  const forward=p.output[135+129]
  advance(48)
  assert(p.output[135+129]*forward>0)
  send({...key,effort:0})
  advance(106)
  assert.equal(p.running,0)
  assert.equal(p.v.bowed(),0)
})

test('G3 a finished short bow gives the next slurred group a new draw',()=>{
  for(const stroke of ['martele','staccato']){
    const {p,send,advance}=processor()
    send({type:'player',firmness:1})
    const key={type:'note',string:1,effort:1,solo:true}
    const bow={type:'controls',level:.58,vibrato:0,pressure:1,stroke}
    send(bow)
    send({...key,stop:2})
    advance(300)
    assert.equal(p.v.bowed(),0)
    send({...bow,stroke:'legato'})
    send({...key,stop:4,attack:true,slide:true})
    advance(104)
    const speed=p.output[135+129]
    assert(Math.abs(speed)>.1,stroke)
    send({...key,stop:5,attack:true})
    advance(44)
    assert(p.output[135+129]*speed>0,stroke)
    assert.equal(p.v.landed(),2)
  }
})

test('G3 changing tremolo speed finishes the part of the stroke still to travel',()=>{
  function firstFastTurn(change){
    const {p,send,advance}=processor()
    send({type:'player',firmness:1})
    const command=rate=>send({type:'controls',level:.58,vibrato:0,pressure:1,stroke:'tremolo',rate})
    command(5)
    send({type:'note',string:1,stop:0,effort:1,solo:true})
    const turns=[]
    let last=0
    for(let i=0;i<300;i++){
      if(i===change)command(13)
      advance(1)
      const speed=p.output[135+129]
      if(Math.abs(speed)<.09)continue
      if(speed*last<0)turns.push(p.clock)
      last=speed
    }
    assert.equal(p.v.tremolo_rate(0),0)
    assert.equal(p.v.tremolo_rate(NaN),0)
    assert.equal(p.v.tremolo_rate(14),0)
    const [a,b,c,d]=turns
    assert(b<change*128&&c>change*128,turns.join(','))
    assert(Math.abs((b-a)-48000/5)<300,turns.join(','))
    assert(Math.abs((d-c)-48000/13)<300,turns.join(','))
    return c
  }
  // Compare two commands within the same stroke to cancel the lag
  // between muscle drive and bow reversal. A restart would shift the
  // next turn by all 28 blocks. Retaining phase saves 5/13 of them.
  const delta=firstFastTurn(203)-firstFastTurn(175)
  assert(Math.abs(delta-28*128*(1-5/13))<300,String(delta))
})

test('G3 spiccato lands once per strike, rebounds and leaves the pad seated',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const controls={type:'controls',level:.58,vibrato:.64,pressure:1,stroke:'spiccato'}
  send(controls)
  const note={type:'note',string:1,stop:2,solo:true,effort:1,attack:true}
  const j=5*135+128
  const normal=()=>p.output[j]+p.output[j+1]
  const drop=()=>{
    send(note)
    let air=false,landed=false,up=false,draw=0,sweep=0
    for(let t=0;t<160;t++){
      advance(1)
      const gap=p.v.clearance()
      if(!landed&&gap>0){
        air=true
        if(normal()===0)sweep=p.output[135+129]
        assert(p.v.crossing_m()>0&&Number.isFinite(p.v.inclination()))
        assert.equal(p.v.landed(),0)
      }
      if(p.v.landed()){
        assert(air&&!up)
        assert.equal(p.v.landed(),2)
        landed=true
      }
      if(normal()>0){
        assert(!up)
        draw+=normal()*p.output[135+129]
      }
      if(landed&&gap>0&&normal()===0)up=true
    }
    assert(up&&Math.abs(draw)>.1)
    assert(Math.abs(sweep)>.015&&sweep*draw>0,'draw into contact in the direction of the stroke')
    assert.equal(p.v.bowed(),0)
    assert.equal(normal(),0)
    assert(p.output[135+128]<.94,'the finger must stay on D')
    assert.equal(p.v.suspension(.0053,.001,.03,.06,770,8),0,'remounting in flight')
    return draw
  }
  const first=drop()
  send({...note,attack:false,stop:2.4,motion:true,slide:true})
  advance(35)
  assert.equal(normal(),0,'bending must not throw again')
  assert(first*drop()<0)
  send({...controls,stroke:'legato'})
  send({...note,stop:0,string:0})
  advance(95)
  assert.equal(p.v.landed(),1)
  assert(p.v.clearance()<0&&p.output[4*135+128]+p.output[4*135+129]>0)
})

for(const stroke of ['tremolo','spiccato'])test('G5 '+stroke+' keeps the same bridge forces across audio callback sizes',()=>{
  const draw=sizes=>{
    const {p,send}=processor()
    send({type:'player',firmness:1})
    send({type:'controls',level:.58,vibrato:.6,pressure:1,stroke})
    send({type:'note',string:0,stop:4,effort:1,solo:true})
    const out=Array.from({length:8},()=>new Float32Array(25800))
    for(let i=0,j=0;i<out[0].length;j++){
      const end=Math.min(i+sizes[j%sizes.length],out[0].length)
      assert(p.process([],out.map(x=>[x.subarray(i,end)])))
      i=end
    }
    assert(rms(out[0])>.01)
    return out
  }
  assert.deepEqual(draw([1,83,256,33,127]),draw([128]))
})

test('G0 a tap on another string finishes before the held melody key returns',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const g={type:'note',string:0,stop:2,effort:1,solo:true}
  const d={...g,string:1,stop:0}
  send(g)
  advance(48)
  send(d)
  send({...g,restore:true})
  advance(16)
  assert.equal(p.v.bowed(),2)
  advance(38)
  assert.equal(p.v.bowed(),1)
  assert(Math.abs(p.output[128]-2**(-2/12))<.001)
  send(d)
  send({...g,restore:true})
  send({...g,effort:0})
  advance(70)
  assert.equal(p.v.bowed(),0)
  assert.equal(p.running,0)
})

test('G3 a returning key cannot take the velocity from a short MIDI accent',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const bow={level:.98,pressure:1.25,vibrato:0,stroke:'martele'}
  const key={type:'note',string:1,stop:0,effort:1,solo:true,bow}
  send(key)
  const quiet={...key,string:0,restore:true,bow:{...bow,level:0,pressure:.6,stroke:'legato'}}
  send(quiet)
  send({...quiet,stop:2,motion:true,restore:false})
  advance(29)
  assert.equal(p.stroke,'martele')
  assert.equal(p.v.bowed(),2)
  assert(Math.abs(p.output[135+129])>.35,'accent lost the fast draw')
  advance(40)
  assert.equal(p.stroke,'legato')
  assert.equal(p.v.landed(),1)
  assert(Math.abs(p.output[128]-2**(-2/12))<.001)
  send({...key,string:0,effort:0,releaseFrames:1440})
  advance(11)
  assert.equal(p.v.bowed(),1)
  advance(1)
  assert.equal(p.v.bowed(),0)
})

test('G3 a slurred finger substitution keeps the string stopped in either direction',()=>{
  const {v,play,block}=violin()
  v.musician(1)
  v.melody(0,2,false,false)
  play(4608)
  for(const next of [4,2,1,2,3,4]){
    v.melody(0,next,false,true)
    for(let j=0;j<32;j++){
      assert(v.render(64))
      assert(block[128]<.95,'briefly opened the string')
      assert(block[129]>0 && block[130]>.1,'lifted or reversed the bow')
    }
    assert(Math.abs(block[128]-2**(-next/12))<.001)
  }
})

test('G3 a new fingertip settles before joining the wrist vibrato',()=>{
  const {v,play,block}=violin()
  v.musician(1)
  v.controls(.58,1,1)
  v.melody(0,2,false,false)
  play(14400)
  v.melody(0,4,false,true)
  let landed=0,range=0
  for(let i=0;i<320;i++){
    assert(v.render(48))
    if(!v.landed())continue
    landed++
    const displacement=Math.abs(block[128]-2**(-4/12))
    if(landed<=12)assert(displacement<.0001,'inherited the previous pad’s roll')
    range=Math.max(range,displacement)
  }
  assert(landed>260&&range>.004)
})

test('G3 a slur across strings waits for the new finger in both directions',()=>{
  for(const [a,b,stop] of [[0,1,2],[2,1,4],[1,2,5]]){
    const {v,play,block}=violin()
    v.musician(1)
    v.melody(a,stop,false,false)
    play(4800)
    v.note(a,0,0,false)
    v.melody(b,stop,false,true)
    const k=135*b+128
    let sounding=false
    for(let j=0;j<60;j++){
      assert(v.render(48))
      if(v.bowed()&(1<<b)){
        assert(Math.abs(block[k]-2**(-stop/12))<.001,'bowed before the stop arrived')
        sounding=true
      }
    }
    assert(sounding && block[k+2]>.1)
  }
})

test('G3 reversing a substitution or a shift must not bow an open string',()=>{
  for(const [start,turn,ms] of [[4,2,20],[2,4,16],[1,11,24]]){
    const {v,play,block}=violin()
    v.musician(1)
    v.melody(0,start,false,false)
    play(4800)
    v.melody(0,turn,false,true)
    play(48*ms)
    v.melody(0,start,false,true)
    for(let j=0;j<100;j++){
      assert(v.render(48))
      if(v.bowed())assert(block[128]<.95)
      else assert.equal(turn,11,'lifted during a substitution')
    }
    assert.equal(v.bowed(),1)
    assert(Math.abs(block[128]-2**(-start/12))<.001)
  }
})

test('G0 a tapped slide gets 60 ms at the new stop before returning',()=>{
  const {p,send,advance}=processor()
  const key={type:'note',string:0,stop:1,effort:1,solo:true,slide:true}
  send({type:'player',firmness:1})
  send(key)
  advance(80)
  send({...key,stop:6,attack:true})
  send({...key,restore:true})
  let samples=0
  for(let j=0;j<60;j++){
    advance(1)
    if(p.v.bowed() && Math.abs(p.output[128]-2**(-6/12))<.001)samples+=128
  }
  assert(samples>=2880)
  assert(Math.abs(p.output[128]-2**(-1/12))<.001)
})

test('G3 seven strokes study loads each written string and lets the last D ring without a rebow',()=>{
  const notes=runInNewContext(html.split('const soloStudy=')[1].split('const exercise=')[0],
    {roots:[55,62,69,76]})
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  send({type:'phrase',serial:1,notes})
  const loaded=new Set(),kinds=new Set(),pairs=new Set()
  const end=notes.reduce((frames,n)=>frames+n.frames,0)
  let finalDraw
  while(p.clock<end){
    advance(1)
    const i=p.step-1,note=notes[i]
    if(!note?.midi||!(p.v.landed()&(1<<note.string)))continue
    const j=135*(4+note.string)+128
    if(p.output[j]+p.output[j+1]<=.05)continue
    loaded.add(i)
    kinds.add(p.activeStroke)
    if(note.pair){
      const other=note.pair.string,k=135*(4+other)+128
      if((p.v.landed()&(1<<other))&&p.output[k]+p.output[k+1]>.05)pairs.add(i)
    }
    const speed=p.output[note.string*135+129]
    if(i===notes.length-1&&Math.abs(speed)>.05){
      finalDraw??=Math.sign(speed)
      assert.equal(Math.sign(speed),finalDraw)
    }
  }
  advance(1)
  assert.equal(loaded.size,notes.filter(n=>n.midi).length)
  assert.equal(pairs.size,4,'the hair bears on both strings in every double stop')
  assert.deepEqual(kinds,new Set([0,1,2,3,4,5,6]))
  assert(finalDraw)
  assert.equal(p.running,0)
})

test('G0 exercise runs on the audio clock and stop cancels future notes',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const note={string:0,stop:2,midi:57,frames:3920,effort:1,solo:true}
  const notes=[note,{...note,midi:0,frames:1800},{...note,string:2,midi:71}]
  const events=[]
  p.port.postMessage=m=>{if(m.type==='phraseStep')events.push([m.index,p.clock])}
  send({type:'phrase',serial:1,notes})
  advance(30)
  assert.equal(p.v.bowed(),1)
  advance(1)
  assert.deepEqual(events,[[0,0],[1,3920]])
  assert.equal(p.v.bowed(),0)
  send({type:'stop'})
  advance(23)
  assert.equal(p.v.bowed(),0)
  assert.equal(p.running,0)
  assert.equal(events.length,2)
})

test('G0 the edge meters include contact before a mid-block lift',()=>{
  const {p,send,advance}=processor(),{v,block,play}=violin()
  const note={string:0,stop:2,midi:57,frames:3920,effort:1,solo:true}
  let reading
  p.port.postMessage=m=>{if(m.length)reading=m}
  send({type:'player',firmness:1})
  send({type:'phrase',serial:3,notes:[note]})
  advance(30)
  send(reading)
  advance(1)
  assert.equal(reading[34],0,'the hand lifted after 80 frames')
  assert(v.ring_down(p.ringFrames))
  assert(v.rest_after(3*48000,.15))
  assert(v.let_go(165*48,190*48))
  v.musician(1)
  v.melody(0,2,false,false)
  play(3920)
  // The band still bears on G as it recoils. Use the actual reactions
  // either side of the lift, even when the commanded load is zero.
  const edge=135*4+128
  const before=block.slice(edge,edge+2)
  v.note(0,0,0,false)
  play(48)
  for(let k=0;k<2;k++){
    const expected=(before[k]*80+block[edge+k]*48)/128
    assert(before[k]>0 && block[edge+k]>0)
    assert(expected>0 && Math.abs(reading[76+k]-expected)<1e-6)
  }
  assert.equal(reading[78],1,'G had contact during this block')
})

test('G3 a spare pad catches a ringing open D without taking the bow off E',()=>{
  const d={type:'note',string:1,stop:0,effort:1,solo:true,attack:true,
    bow:{stroke:'legato',level:.58,pressure:1,vibrato:.64,station:0}}
  const e={...d,string:3,stop:12}
  function cross(delayed=false){
    const host=processor(),{send,advance,p}=host
    if(delayed)assert(p.v.let_go(2*48000,190*48))
    send({type:'player',firmness:1})
    send(d);advance(118)
    send({...d,effort:0});send(e)
    advance(132);p.v.pose()
    assert.equal(p.v.landed(),8)
    if(delayed)assert.equal(p.pose[24],0)
    else{
      assert.equal(p.pose[18],2,'middle finger on D')
      assert(p.pose[24]>.04&&p.pose[23]<.96,'load without seating')
    }
    return host
  }
  // Compare the same 48 kHz support force after the finger lifts. Move
  // just the reach later than the measurement for the ringing control.
  function tail({p,advance,outputs}){
    let energy=0
    for(let k=132;k<420;k++){
      advance(1)
      assert.equal(p.v.landed(),8)
      assert.equal(p.output[5*135+128],0,'no bow pressure on D')
      if(k>280)for(const f of outputs[1][0])energy+=f*f
    }
    p.v.pose()
    assert.equal(p.pose[18],0,'spare finger clear of D')
    assert(p.pose[43]>.96,'E still stopped')
    return energy
  }
  const caught=tail(cross()),free=tail(cross(true))
  assert(caught>0&&caught<free/5,{caught,free})
  for(const solo of [true,false]){
    const {p,send,advance}=cross()
    send({...e,effort:0});send({...d,solo})
    if(!solo)send({...d,solo,string:2,stop:3})
    advance(65);p.v.pose()
    assert.equal(p.v.landed(),solo?2:6)
    assert.equal(p.pose[18],0,'a return to open D cancels the touch')
    assert(p.output[5*135+128]>0)
  }
})

test('G5 two seconds of strokes and tendon pulls survive a delayed display packet',()=>{
  const {p,send,advance}=processor()
  let reading
  p.port.postMessage=m=>{if(m.length)reading=m}
  send({type:'player',firmness:1})
  send({type:'controls',level:.58,vibrato:0,pressure:1,stroke:'tremolo'})
  send({type:'note',string:1,stop:2,effort:1,solo:true})
  const actual=[]
  const forces=[]
  for(let i=0;i<400;i++){
    advance(1)
    if(i===399)send(reading)
    advance(1)
    actual.push(p.output[135+129],p.output[135+130])
    forces.push(...new Float32Array(p.v.memory.buffer,p.v.limbs(),84).slice(68))
  }
  const trace=reading.subarray(168,918),i=reading[79]
  assert.equal(trace.length,750)
  assert.deepEqual([...trace.slice(i),...trace.slice(0,i)],actual.slice(-750))
  const history=()=>{
    const j=reading[1159],ring=reading.slice(1160)
    return [...ring.slice(j),...ring.slice(0,j)]
  }
  assert.deepEqual(history(),forces.slice(-16*375))
  send({type:'note',string:1,stop:2,effort:0,solo:true})
  advance(380)
  send(reading)
  advance(20)
  const released=history()
  assert(released.some((f,i)=>i%16===2&&f>1),'missing extension on release')
  assert(released.slice(-16).every(t=>t<.01))
  advance(600)
  send(reading)
  advance(20)
  assert.deepEqual(history(),released)
})

test('G5 the last bounce retains measured forces and clearance even if display misses contact',()=>{
  const {p,send,advance}=processor()
  let reading
  p.port.postMessage=m=>{if(m.length)reading=m}
  send({type:'player',firmness:1})
  send({type:'controls',level:.58,vibrato:0,pressure:1,stroke:'spiccato'})
  send({type:'note',string:1,stop:2,effort:1,solo:true})
  const observed=[],base=5*135+128
  for(let i=0;i<220;i++){
    advance(1)
    if(p.v.clearance()>=0)observed.push(Math.fround(p.v.clearance()),Math.fround(p.output[base]+p.output[base+1]))
  }
  assert(observed.length>=240)
  assert(observed.some((f,j)=>j%2&&f>.1))
  send(reading)
  advance(1)
  assert.equal(reading[918],120)
  assert.deepEqual([...reading.slice(919,1159)],observed.slice(0,240))
})

test('G5 phrase forces agree through a short rest inside one host quantum',()=>{
  const {p,send}=processor(),{v,play}=violin()
  const next={string:0,stop:2,midi:57,frames:3007,effort:1,solo:true}
  send({type:'phrase',serial:2,notes:[next,{...next,midi:0,frames:18},next]})
  const outputs=Array.from({length:8},()=>[new Float32Array(4096)])
  assert(p.process([],outputs))
  v.note(0,2,1,false)
  const a=play(3007)
  v.note(0,0,0,false)
  const rest=play(18)
  v.note(0,2,1,false)
  const b=play(4096-3025)
  for(let i=0;i<8;i++)
    assert.deepEqual(outputs[i][0],Float32Array.from([...a[i],...rest[i],...b[i]]))
})

test('G5 reinitializing the bank preserves already mapped worklet views',()=>{
  const {v,block}=violin(false)
  for(let k=0;k<5;k++){
    assert(v.init(cardBytes))
    assert.equal(block.buffer,v.memory.buffer)
    assert.equal(block.length,1080)
  }
})

test('G0 a quick high stop waits for the shift and gets a full stroke, unless cancelled',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const note={type:'note',string:3,stop:12,effort:1,slide:false}
  send(note)
  send({...note,effort:0})
  advance(5)
  assert.equal(p.v.bowed(),0)
  assert.equal(p.output[405+128],1)
  let strokes=0
  for(let i=0;i<70;i++){
    advance(1)
    if(p.v.bowed()===8)strokes++
  }
  assert(strokes>=23 && strokes<=25,'60 ms from landing to within one audio block')
  assert.equal(p.v.bowed(),0)
  send({...note,stop:1})
  send({...note,effort:0,interrupted:true})
  advance(45)
  assert.equal(p.output[405+130],0)
})

test('G3 pad pressure changes both tissue layers, joint torque and the returned waves',()=>{
  function touch(firmness){
    const {v,play,block}=violin()
    v.musician(firmness)
    v.note(0,2,1,0)
    play(48)
    assert.equal(block[128],1)
    assert.equal(v.bowed(),0)
    play(4200)
    const finger=new Float32Array(v.memory.buffer,v.pose(),48).slice(8,18)
    assert.equal(finger[0],1)
    assert.equal(finger[5],1)
    assert.equal(v.bowed(),1)
    assert(Math.abs(block[128]-2**(-2/12))<.001)
    const force=play(1200)[0]
    v.note(0,0,0,0)
    play(48)
    assert(block[128]<.91,'loaded fingertip cannot vanish in one millisecond')
    play(3000)
    assert(block[128]>.999 && v.bowed()===0)
    return {finger,force}
  }
  const light=touch(.2),firm=touch(1.8)
  for(const i of [2,3,4,6,7,8,9])assert(firm.finger[i]>light.finger[i])
  assert.notDeepEqual(light.force,firm.force)
})

test('G3 changing only bow load changes arm speed through the string reaction',()=>{
  function stroke(pressure){
    const {v,block,play}=violin()
    v.musician(1)
    v.controls(.58,0,pressure)
    v.note(0,0,1,0)
    play(960)
    return block[129]
  }
  assert(stroke(.55)>stroke(1.4))
})

test('G3 the middle string carries a roll across the two neighbouring pairs',()=>{
  const {v,block}=violin()
  v.musician(1)
  for(let i=0;i<3;i++)v.note(i,i===1?3:0,1,0)
  let started=false,alone=0
  for(let j=0;j<100;j++){
    assert(v.render(128))
    const mask=v.bowed()
    if(mask===3)started=true
    if(!started)continue
    assert(mask&2,'lost the common D string')
    assert(block[135+128]<.9,'lifted the F stop')
    if(mask===2){
      const at=5*135+128
      if(block[at]+block[at+1]>0)alone++
    }
  }
  assert.equal(v.bowed(),6)
  assert(alone>0,'no measured D contact between the pairs')
})

test('G0 one arm rolls four strings, splits a wide stretch and can stop a fifth',()=>{
  function chord(stops){
    const {v,block}=violin()
    v.musician(.2)
    stops.forEach((x,i)=>v.note(i,x,1,0))
    const sequence=new Set()
    for(let j=0;j<140;j++){
      assert(v.render(128))
      const p=new Float32Array(v.memory.buffer,v.pose(),48)
      if(v.bowed())sequence.add(v.bowed())
      for(let i=1;i<4;i++){
        for(const k of [129,131,132])assert.equal(block[k],block[135*i+k])
      }
      const [s,e,w]=p.subarray(2,5)
      assert(Math.abs(.302*Math.cos(s)+.255*Math.cos(s+e)-(block[131]-.195))<.0001)
      assert(Math.abs(.302*Math.sin(s)+.255*Math.sin(s+e)-.287)<.0001)
      assert(Math.abs(s+e+w-1.9)<1e-6)
    }
    return {sequence:[...sequence],pose:new Float32Array(v.memory.buffer,v.pose(),48)}
  }
  assert.deepEqual(chord([0,0,0,0]).sequence,[3,2,6,4,12])
  assert.deepEqual(chord([1,12]).sequence,[1,2])
  const fifth=chord([2,2])
  assert.deepEqual(fifth.sequence,[3])
  assert.equal(fifth.pose[8],3)
  // The little finger must clear the outer lane even at the lightest setting.
  assert.deepEqual(chord([0,0,0,7]).sequence,[3,2,6,4,12])
})

test('G3 the same four tendons carry a single stop and a fifth, then lift the pad',()=>{
  function press(count){
    const {v,play}=violin()
    v.musician(1)
    for(let i=0;i<count;i++)v.note(i,2,1,0)
    play(9600)
    assert.equal(v.recruit(),0,'cannot replace a loaded digit')
    const read=()=>new Float32Array(v.memory.buffer,v.limbs(),84).slice(68,72)
    const down=read()
    assert(down[0]>0&&down[1]>0&&down[3]>0)
    for(let i=0;i<count;i++)v.note(i,2,0,0)
    let peak=0
    for(let i=0;i<160;i++){
      assert(v.render(128))
      peak=Math.max(peak,read()[2])
    }
    assert(peak>down[2]&&peak>.01,'extensor takes up slack')
    assert(read().every(t=>t>=0&&t<.01))
    return down
  }
  const one=press(1),pair=press(2)
  for(const j of [0,1,3])assert(pair[j]>one[j])
})

test('G5 same gestures, including stops and vibrato, across block boundaries',()=>{
  function phrase(n,firmness){
    const {v,play}=violin()
    v.musician(firmness)
    v.controls(.6,.4,1)
    v.note(2,0,1,0)
    const attack=play(13001,n)
    v.note(2,3,1,1)
    v.note(1,4,1,0)
    return [attack,play(21000,n)]
  }
  for(const firmness of [0,1])assert.deepEqual(phrase(128,firmness),phrase(83,firmness))
})

test('G0 vibrato on a fractional stop stays on the fingerboard',()=>{
  const {v,block}=violin()
  const stop=.05,center=2**(-stop/12)
  v.controls(.58,1,1)
  v.note(0,stop,1,1)
  let min=1,max=0
  for(let i=0;i<240;i++){
    assert(v.render(128))
    if(i<100)continue
    min=Math.min(min,block[128])
    max=Math.max(max,block[128])
  }
  assert(max<=1,'vibrato passed the nut')
  assert(min<center&&max>center,'the finger must still oscillate around the stop')
})

test('G3 the stop outlasts the draw, yields to another key and lifts in a rest',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const key={type:'note',solo:true,string:0,stop:3,effort:1}
  const release={...key,effort:0}
  send(key)
  advance(132)
  const length=p.output[128]
  assert(Math.abs(length-2**(-3/12))<.001)
  send(release)
  advance(36)
  assert.equal(p.running,0)
  assert.equal(p.output[130],0,'bow off')
  assert(Math.abs(p.output[128]-length)<.001,'pad still seated')
  send({...key,stop:5})
  advance(54)
  assert(Math.abs(p.output[128]-2**(-5/12))<.001,'new stop')
  assert(p.output[130]>.1,'new draw')
  send(release)
  advance(180)
  assert.equal(p.output[128],1,'finger released the string')
  assert.equal(p.output[130],0)
})

test('G3 free G loses its residual normal force before the room is left alone',()=>{
  const {ringFrames}=JSON.parse(html.split("data-setup='")[1].split("'")[0])
  assert(ringFrames>96000&&ringFrames%128===0)
  const {p,send,outputs,advance}=processor(html,ringFrames)
  send({type:'player',firmness:1})
  const g={type:'note',solo:true,string:0,stop:0,effort:1}
  send(g)
  advance(350)
  send({...g,effort:0})
  advance(750)
  const twoSeconds=rms(outputs[4][0])
  assert(twoSeconds>.001,'the open string still rings at the old cut')
  advance(ringFrames/128-750-24)
  let peak=0
  for(let i=0;i<24;i++){
    advance(1)
    for(const [port] of outputs)for(const x of port)peak=Math.max(peak,Math.abs(x))
  }
  assert(peak<.002&&peak<twoSeconds/50,'residual '+peak+' N')
  assert(p.v.ring_down(0),'solver did not sleep')
})

test('G0 resting, ringing, sleeping and restarting a shared bridge',()=>{
  const {v,play}=violin()
  assert(!v.render(0)&&!v.render(129))
  assert(play(128).every(a=>rms(a)===0))
  v.note(0,0,1,0)
  const notes=play(30000)
  assert(rms(notes[0])>.01)
  for(const a of notes.slice(1))assert(rms(a)>1e-6)
  v.note(0,0,0,0)
  const tail=play(97000)[0]
  assert(rms(tail.subarray(0,4000))>.0001)
  assert.equal(rms(tail.subarray(-512)),0)
  v.note(3,0,1,0)
  assert(rms(play(20000)[3])>.01)
})

test('G3 a short lift reseats the bow before the next stop on G',()=>{
  const {v,play}=violin()
  v.controls(.58,.64,1)
  for(const stop of [0,2,4,5]){
    v.note(0,stop,1,0)
    const normal=play(24576)[4]
    // A 28 ms lift previously left the follower in flight. The next
    // catch drove the normal notch above 12 N for a 2.3 N hand.
    const peak=normal.reduce((m,x)=>Math.max(m,Math.abs(x)),0)
    assert(peak>1&&peak<4,'normal bridge reaction '+peak+' N')
    v.note(0,stop,0,0)
    play(1344)
  }
})

test('G5 sleep and reattack do not depend on the last block size',()=>{
  const phrase=(n,firmness)=>{
    const {v,play}=violin()
    v.musician(firmness)
    v.note(0,0,1,0)
    const first=play(15001,n)[0]
    v.note(0,0,0,0)
    const release=play(96128,n)[0]
    assert(release.subarray(96000).every(x=>x===0),'sound after two seconds')
    v.note(0,0,1,0)
    const next=play(512,n)[0]
    assert(next.every((x,i)=>x===first[i]),'hand clock did not restart')
    return release
  }
  for(const firmness of [0,1])assert.deepEqual(phrase(83,firmness),phrase(128,firmness))
})

test('G0 only the loaded string reports contact at the two edges',()=>{
  const {v,block}=violin()
  v.musician(1)
  v.melody(1,2,false,false)
  let near=0,far=0
  for(let j=0;j<220;j++){
    assert(v.render(128))
    for(let i=0;i<4;i++){
      const start=135*(4+i)+128
      const [a,b]=block.subarray(start,start+2)
      assert(a>=0&&b>=0)
      if(i===1){near+=a;far+=b}
      else assert.equal(a+b,0)
    }
  }
  assert(far>near&&near>0,'tilted hair should load the fingerboard side more')
})

function checkFundamental(a,midi){
  const f=440*2**((midi-69)/12)
  // Scan the neighborhood to allow pitch flattening under the bow.
  const amp=hz=>{
    let x=0,y=0
    for(let j=0;j<a.length;j++){
      const w=2*Math.PI*j*hz/48000
      x+=a[j]*Math.sin(w)
      y+=a[j]*Math.cos(w)
    }
    return 2*Math.hypot(x,y)/a.length
  }
  let peak=0
  for(let h=Math.floor(.97*f);h<=1.03*f;h++)peak=Math.max(peak,amp(h))
  assert(peak>.18*rms(a),'MIDI '+midi+' fundamental ratio '+peak/rms(a))
}

test('G3 fundamental in each open and stopped bridge reaction',()=>{
  for(const [i,midi] of [55,62,69,76].entries())for(const s of [0,3,7,12]){
    const {v,play}=violin()
    v.note(i,s,1,0)
    checkFundamental(play(31200)[i].subarray(7200),midi+s)
  }
})

test('G3 crossing back onto G at speed keeps the lower register',()=>{
  const {v,play}=violin()
  v.musician(1)
  v.controls(.58,.64,1)
  const roots=[55,62,69,76]
  const up=[55,57,59,60,62,64,66,67,69,71,72,74,76,78,79]
  let prev=-1
  for(const midi of [...up,...up.slice(0,-1).reverse()]){
    const i=roots.findLastIndex(n=>n<=midi)
    if(prev>=0&&i!==prev)v.note(prev,0,0,false)
    v.melody(i,midi-roots[i],false,prev>=0)
    checkFundamental(play(6480)[i].subarray(2000),midi)
    prev=i
  }
})

test('G0 four active strings, repeated turns, pressure and travel',t=>{
  const {v,play,block,times}=violin()
  for(let i=0;i<4;i++)v.note(i,i,1,0)
  const initial=play(6000)
  assert(initial.every(a=>rms(a)>.001))
  const direction=Math.sign(block[129])
  let turned=false
  for(let j=0;j<100;j++){
    v.controls(j/100,.5,.65+.65*j/100)
    const a=play(4800)
    assert(a.every(b=>Number.isFinite(rms(b))))
    if(Math.sign(block[129])!==direction)turned=true
    let load=0
    for(let i=0;i<4;i++)load+=block[135*i+130]
    assert(load<=2.300001,'total bow load '+load+' N')
    assert(block[131]>=.054&&block[131]<=.596&&block[133]>0)
  }
  assert(turned)
  times.sort((a,b)=>a-b)
  t.diagnostic(JSON.stringify({blocks:times.length,p99_ms:times[Math.floor(times.length*.99)],
    max_ms:times.at(-1),over_budget:times.filter(ms=>ms>128/48).length}))
})

test('G3 a bend carries one seated fingertip to the new pitch, and CC 74 moves the contact point',()=>{
  const {p,send,advance,outputs}=processor()
  send({type:'player',firmness:1})
  const note={type:'note',string:1,effort:1,solo:true}
  send({...note,stop:2,slide:false})
  advance(150)
  assert.equal(p.v.landed(),2)
  for(let k=1;k<=40;k++){
    send({...note,stop:2+k/20,slide:true})
    advance(3)
    assert.equal(p.v.landed(),2,'the finger left the string at '+k)
  }
  advance(80)
  const heard=new Float32Array(200*128)
  for(let j=0;j<200;j++){advance(1);heard.set(outputs[1][0],j*128)}
  checkFundamental(heard,66)
  const contact=()=>p.output[135+132]
  for(const [station,lo,hi] of [[.02,.0199,.0205],[.042,.0415,.0421],[0,.022,.031]]){
    send({type:'controls',level:.58,vibrato:0,pressure:1,station})
    advance(160)
    assert(contact()>lo&&contact()<hi,station+' gave '+contact())
  }
})

test('G3 a held note can stop and resume under continuous MIDI control',()=>{
  for(const human of [true,false])for(const control of ['expression','breath']){
    const {p,advance,send}=processor()
    if(human)send({type:'player',firmness:1})
    const move=value=>send({type:'controls',...bowGesture({level:.58,pressure:1,vibrato:0},
      {velocity:64/127,bend:0,pressure:0,modulation:0,expression:1,timbre:0,soft:0,[control]:value})})
    move(1)
    send({type:'note',string:1,stop:2,effort:1,solo:true})
    const speed=()=>Math.abs(p.output[135+129])
    advance(110)
    assert(speed()>.1)
    move(0)
    advance(240)
    assert(speed()<.001,[human,control,speed()].join(','))
    assert.equal(p.running,2)
    if(human)assert.equal(p.v.landed(),2)
    move(1)
    advance(100)
    assert(speed()>.1)
    assert(Math.abs(p.output[135+128]-2**(-2/12))<.001)
  }
})

test('G3 the hardest key is at least 12 dB above the softest, and both keep the note',()=>{
  const rest={level:.58,pressure:1,vibrato:0}
  const keys={pressure:0,bend:0,timbre:0,expression:1,modulation:0,soft:0}
  for(const [string,root] of [55,62,69,76].entries())for(const stop of [2,9]){
    const power=[1,127].map(velocity=>{
      const {send,advance,outputs}=processor()
      send({type:'player',firmness:1})
      send({type:'controls',...bowGesture(rest,{...keys,velocity:velocity/127})})
      send({type:'note',string,stop,effort:1,solo:true,slide:false})
      advance(260)
      const side=new Float32Array(300*128)
      let total=0
      for(let j=0;j<300;j++){
        advance(1)
        side.set(outputs[string][0],j*128)
        for(const [port] of outputs)total+=rms(port)**2
      }
      checkFundamental(side,root+stop)
      return total
    })
    const range=10*Math.log10(power[1]/power[0])
    assert(range>12,'GDAE'[string]+' stop '+stop+' gave '+range+' dB')
  }
})

run('G3 MPE bow rate follows the player. All off ends notes and keeps the bend range.',()=>{
  const strikes=[],strokes=[]
  const hands=violinHands({
    available:()=>true,outside:assert.fail,
    bow:m=>strokes.push(bowStroke('staccato',8,m)),
    press:(_id,note,bend,again)=>strikes.push({note,bend,again}),
    bend(){},lift(){}
  })
  const keyboard=hands('k','Keys'), pedal=hands('p','Pedal')
  const send=(input,...bytes)=>input.accept(decodeMidiExpression(bytes),0)
  send(pedal,0xb0,92,1)
  send(keyboard,0x91,62,64)
  assert.deepEqual(strokes.at(-1),{stroke:'tremolo',rate:5})
  send(keyboard,0xb1,92,64)
  assert.deepEqual(strokes.at(-1),{stroke:'tremolo',rate:9})
  send(pedal,0xb0,92,127)
  assert.deepEqual(strokes.at(-1),{stroke:'tremolo',rate:13})
  send(keyboard,0xb0,68,127)
  assert.equal(strokes.at(-1).stroke,'legato')
  pedal.reset()
  send(keyboard,0xb0,68,0)
  assert.deepEqual(strokes.at(-1),{stroke:'tremolo',rate:9})
  send(keyboard,0xb1,121,0)
  assert.deepEqual(strokes.at(-1),{stroke:'staccato',rate:8})
  for(const [cc,value] of [[101,0],[100,0],[6,12]])send(keyboard,0xb1,cc,value)
  assert.equal(strikes.length,1)
  hands.clear()
  send(keyboard,0xe1,0,96)
  send(keyboard,0x91,62,64)
  assert.deepEqual(strikes[1],{note:62,bend:6,again:undefined})
})

run('G0 a manager ends its own MPE zone without cutting the other hand or controller',()=>{
  const lifted=[]
  const hands=violinHands({
    available:()=>true,outside:assert.fail,bow(){},bend(){},press(){},
    lift:(id,cancelled)=>lifted.push([id.split('#')[1],cancelled])
  })
  const keys=hands('k/1','Keys'),other=hands('k','Other')
  const send=(input,...bytes)=>input.accept(decodeMidiExpression(bytes),0)
  for(const [cc,n] of [[101,0],[100,6],[6,2]])send(keys,0xb0,cc,n)
  send(keys,0x91,62,77)
  send(other,0x91,62,77)
  send(keys,0x93,70,77)
  send(keys,0x92,65,77)
  send(keys,0xb0,64,127)
  send(keys,0x81,62,64)
  send(keys,0xb0,120,0)
  assert.deepEqual(lifted,[['1',true],['4',true]])
  send(keys,0x83,70,64)
  send(other,0xb0,123,0)
  assert.deepEqual(lifted.slice(2),[['3',false],['2',true]])
})

run('G0 MIDI packets become ordered fingers, bends and bow gestures',()=>{
  const log=[],bows=[],outside=[],lifts=[]
  const attach=violinHands({
    available:()=>true,outside:(device,note)=>outside.push(device+' '+note),
    bow:m=>bows.push(m),
    press:(id,note,bend,again)=>log.push(['press',id.split('#')[1],note,bend,again?.split('#')[1]]),
    bend:(id,semitones)=>log.push(['bend',id.split('#')[1],semitones]),
    lift:(id,cancelled,frames)=>{lifts.push(frames);log.push(['lift',id.split('#')[1],cancelled])}
  })
  const port=name=>{
    const input=attach(name,name)
    return Object.assign((...bytes)=>{
      log.length=0
      const message=decodeMidiExpression(bytes)
      if(message)input.accept(message,0)
      return log.filter(x=>x[0]!=='bend'||x[2]!==0)
    },{reset(){log.length=0;input.reset();return log.slice()}})
  }
  const a=port('A'),b=port('B')
  assert.deepEqual(a(0x90,62,64),[['press','1',62,0,undefined]])
  a(0xb0,68,127)
  assert.equal(bows.at(-1).legato,true)
  a(0xb0,68,0)
  assert(!bows.at(-1).legato)
  // B is an MPE controller: it sends the note's pressure ahead of the note.
  b(0xd1,0)
  assert.deepEqual(b(0x91,69,64),[['press','2',69,0,undefined]])
  // Two semitones on an ordinary channel, forty-eight on an MPE member.
  assert.deepEqual(a(0xe0,0,96),[['bend','1',1]])
  assert.deepEqual(b(0xe1,0,65),[['bend','1',1],['bend','2',.75]])
  assert.deepEqual(a(0x90,54,90),[])
  assert.deepEqual(a(0x90,89,90),[])
  assert.deepEqual(outside,['A 54','A 89'])
  // A repeated key under the pedal is a new stroke with the same string.
  a(0xe0,0,64);b(0xe1,0,64);a(0xb0,64,127)
  assert.deepEqual(a(0x80,62,64),[])
  assert.deepEqual(a(0x90,62,64),[['press','3',62,0,'1']])
  assert.deepEqual(a(0x80,62,64),[])
  assert.deepEqual(a(0xb0,64,0),[['lift','3',false]])
  assert.deepEqual(b.reset(),[['lift','2',true]])
  assert.equal(lifts.at(-1),0)
  for(const [pedal,speed,frames] of [[0,127,0],[0,0,1440],[32,127,726]]){
    a(0xb0,64,pedal)
    a(0x90,62,70)
    a(0x80,62,speed)
    assert.equal(lifts.at(-1),frames)
  }

  const rest={level:.58,pressure:1,vibrato:.64}
  const m={velocity:64/127,pressure:0,bend:0,timbre:0,expression:1,modulation:0,soft:0}
  assert.deepEqual(bowGesture(rest,m),{...rest,station:0})
  const speed=x=>bowGesture(rest,{...m,...x}).level
  assert(speed({velocity:1/127})<.02&&speed({velocity:1})>.99)
  assert.equal(speed({breath:0}),0)
  assert.equal(speed({breath:1,velocity:.1}),1)
  assert.equal(speed({expression:.5}),.29)
  assert.equal(bowGesture(rest,{...m,breath:0}).speed,0)
  assert.equal(bowGesture(rest,{...m,expression:0}).speed,0)
  assert(Math.abs(bowGesture(rest,{...m,expression:.5}).speed-(.075/2+.13+.47*rest.level)/2)<1e-15)
  assert.equal(bowGesture(rest,{...m,pressure:1}).pressure,1.5)
  assert.equal(bowGesture(rest,{...m,soft:1}).pressure,.65)
  assert.equal(bowGesture(rest,{...m,modulation:1}).vibrato,1)
  assert.equal(bowGesture(rest,{...m,velocity:1}).pressure>1.29,true)
  assert.equal(bowGesture(rest,{...m,breath:0}).pressure,.6)
  // Rounding must not carry either end outside the solver's own range.
  for(const [timbre,mm] of [[1,20],[-1,42]]){
    const {station}=bowGesture(rest,{...m,timbre})
    assert(station>=.02&&station<=.042&&Math.abs(1000*station-mm)<1e-9,timbre+' gave '+station)
  }
})
