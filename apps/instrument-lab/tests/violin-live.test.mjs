// VIOLIN_LIVE_PAGE=... node --test tests/violin-live.test.mjs
// G0/G3/G5 on the shipping WebAssembly instance and its actual physical cards.
import {readFileSync} from 'node:fs'
import {test as run} from 'node:test'
import {runInNewContext} from 'node:vm'
import assert from 'node:assert/strict'

const path=process.env.VIOLIN_LIVE_PAGE
const test=(name,body)=>run(name,{skip:path?false:'Set VIOLIN_LIVE_PAGE to a built Play-Violin.html'},body)
const html=path&&readFileSync(path,'utf8')
function bytes(id){
  const tag='<script id="'+id+'" type="application/octet-stream">'
  const begin=html.indexOf(tag)
  assert(begin>=0)
  return Buffer.from(html.slice(begin+tag.length,html.indexOf('</script>',begin)),'base64')
}
const module=path&&new WebAssembly.Module(bytes('wasm'))
const model=path&&bytes('model')
function violin(){
  const v=new WebAssembly.Instance(module).exports
  new Uint8Array(v.memory.buffer,v.card(),14560).set(model.subarray(0,14560))
  v.init()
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

function processor(){
  // Run the embedded worklet and solver on a deterministic audio clock.
  let Processor
  runInNewContext(html.split('<script id="worklet" type="text/plain">')[1].split('</script>')[0],{
    sampleRate:48000,AudioWorkletProcessor:class {port={postMessage(){}}},
    registerProcessor:(_,type)=>{Processor=type}
  })
  const p=new Processor({processorOptions:{module,card:model.subarray(0,14560)}})
  const outputs=Array.from({length:8},()=>[new Float32Array(128)])
  const send=data=>p.port.onmessage({data})
  const advance=n=>{for(let i=0;i<n;i++)assert(p.process([],outputs))}
  send({type:'controls',level:.58,vibrato:0,pressure:1})
  return {p,send,advance}
}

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

test('G0 exercise runs on the audio clock and stop cancels future notes',()=>{
  const {p,send,advance}=processor()
  send({type:'player',firmness:1})
  const note={string:0,stop:2,midi:57,frames:3920,effort:1,solo:true}
  const notes=[note,{...note,midi:0,frames:1800},{...note,string:2,midi:71}]
  send({type:'phrase',serial:1,notes})
  advance(31)
  assert.equal(p.v.bowed(),1)
  advance(1)
  assert.equal(p.v.bowed(),0)
  send({type:'stop'})
  advance(23)
  assert.equal(p.v.bowed(),0)
  assert.equal(p.running,0)
})

test('G5 reinitializing the bank preserves already mapped worklet views',()=>{
  const {v,block}=violin()
  for(let k=0;k<5;k++){
    v.init()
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
  assert.deepEqual(chord([0,0,0,0]).sequence,[3,6,12])
  assert.deepEqual(chord([1,12]).sequence,[1,2])
  const fifth=chord([2,2])
  assert.deepEqual(fifth.sequence,[3])
  assert.equal(fifth.pose[8],3)
  // The little finger must clear the outer lane even at the lightest setting.
  assert.deepEqual(chord([0,0,0,7]).sequence,[3,6,12])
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
  const phrase=n=>{
    const {v,play}=violin()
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
  assert.deepEqual(phrase(83),phrase(128))
})

test('G3 fundamental in each open and stopped bridge reaction',()=>{
  for(const [i,midi] of [55,62,69,76].entries())for(const s of [0,3,7,12]){
    const {v,play}=violin()
    v.note(i,s,1,0)
    const a=play(31200)[i].subarray(7200)
    const f=440*2**((midi+s-69)/12)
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
    assert(peak>.18*rms(a),'string '+i+' stop '+s+' fundamental ratio '+peak/rms(a))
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
