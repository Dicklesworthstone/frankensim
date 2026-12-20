// VIOLIN_LIVE_PAGE=... node --test tests/violin-live.test.mjs
// G0/G3/G5 on the shipping WebAssembly instance and its actual physical cards.
import {readFileSync} from 'node:fs'
import {test as run} from 'node:test'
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
  new Uint8Array(v.memory.buffer,v.card(),8864).set(model.subarray(0,8864))
  v.init()
  v.controls(.58,0,1)
  const block=new Float32Array(v.memory.buffer,v.buffer(),540)
  const times=[]
  function play(count,quantum=128){
    const out=Array.from({length:4},()=>new Float32Array(count))
    for(let j=0;j<count;j+=quantum){
      const n=Math.min(quantum,count-j)
      const begin=performance.now()
      assert(v.render(n))
      times.push(performance.now()-begin)
      for(let i=0;i<4;i++)out[i].set(block.subarray(135*i,135*i+n),j)
    }
    return out
  }
  return {v,play,times,block}
}
const rms=a=>Math.sqrt(a.reduce((s,x)=>s+x*x,0)/a.length)

test('G5 same gestures, including stops and vibrato, across block boundaries',()=>{
  function phrase(n){
    const {v,play}=violin()
    v.controls(.6,.4,1)
    v.note(2,0,1,0)
    const attack=play(13001,n)
    v.note(2,3,1,1)
    v.note(1,4,1,0)
    return [attack,play(21000,n)]
  }
  assert.deepEqual(phrase(128),phrase(83))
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
    assert(block[131]>=.054&&block[131]<=.596&&block[133]>0)
  }
  assert(turned)
  times.sort((a,b)=>a-b)
  t.diagnostic(JSON.stringify({blocks:times.length,p99_ms:times[Math.floor(times.length*.99)],
    max_ms:times.at(-1),over_budget:times.filter(ms=>ms>128/48).length}))
})
