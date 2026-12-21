// CELLO_LIVE_DIR=... node --experimental-strip-types --test tests/cello-live.test.mjs
import {test} from "node:test"
import assert from "node:assert/strict"
import {readFileSync,readdirSync} from "node:fs"
import {runInNewContext} from "node:vm"
import {CelloKeys} from "../src/celloLiveKeys.ts"
import {decodeMidiExpression} from "../src/live/midiInput.ts"

const bow={speed:.40,force:1,station:59,vibrato:.35,finger:1,articulation:"auto"}
function keyboard(articulation="auto"){
  const requests=[]
  const keys=new CelloKeys([36,43,50,57],{...bow,articulation},(r,t)=>requests.push({...r,t}))
  const input=id=>{
    const port=keys.input(id,id,()=>true,()=>{})
    return {reset:port.reset,send(...bytes){
      const m=decodeMidiExpression(bytes)
      assert.ok(m)
      port.accept(m,123.25)
      return requests.at(-1)
    }}
  }
  return {keys,input,last:()=>requests.at(-1)}
}

test("G0 MPE, per-note pressure and 14-bit controls move the player",()=>{
  const {input}=keyboard(),{send}=input("keys")
  send(0xe1,0,65)
  const first=send(0x91,50,127)
  assert.equal(first.t,123.25)
  assert.equal(first.voices[0].stop,.75)
  send(0xb1,101,0);send(0xb1,100,0)
  assert.equal(send(0xb1,6,12).voices[0].stop,12/64)
  assert.equal(send(0xd1,127).voices[0].load,1.5)
  assert.equal(send(0xa1,50,0).voices[0].load,1)
  assert.equal(send(0xb1,74,0).voices[0].station,81)
  send(0xb0,2,64)
  const drawn=send(0xb0,34,1).voices[0].speed
  assert.ok(Math.abs(drawn-.40*1.2*8193/16383)<1e-12)
  assert.equal(send(0xb1,11,0).voices[0].speed,0)
  assert.equal(send(0xb1,1,127).voices[0].vibrato,1)
  const reset=send(0xb1,121,0).voices[0]
  assert.deepEqual([reset.stop,reset.load,reset.station,reset.vibrato],[0,1,59,.35])
  assert.equal(reset.speed,drawn)
  assert.equal(send(0x91,50,0).voices.length,0)
  send(0xb0,101,0);send(0xb0,100,6);send(0xb0,6,0)
  send(0xe1,0,96)
  assert.equal(send(0x91,50,70).voices[0].stop,1)
})

test("G3 Stop releases the pedal but keeps a connected device's zone and bend range",()=>{
  const {input,keys,last}=keyboard(),{send}=input("mpe")
  send(0xb0,101,0);send(0xb0,100,6);send(0xb0,6,1)
  send(0xb1,101,0);send(0xb1,100,0);send(0xb1,6,4)
  send(0xb0,64,127)
  send(0x91,50,90)
  assert.equal(send(0x81,50,0).voices.length,1)
  keys.clear()
  assert.equal(last().voices.length,0)
  send(0xe1,0,96)
  assert.equal(send(0x91,50,90).voices[0].stop,2)
  assert.equal(send(0x81,50,0).voices.length,0)
  send(0xe2,0,96)
  assert.equal(send(0x92,50,90).voices[0].stop,1)
})

test("G3 two keyboards, an auxiliary pedal and distinct lift times",()=>{
  const {input,last,keys}=keyboard()
  const a=input("a"),b=input("b"),pedal=input("pedals")
  keys.solo=false
  a.send(0x90,39,90)
  // A member's pre-note bend must not slide the note held on another device.
  assert.equal(b.send(0xe0,0,96).voices[0].stop,3)
  assert.equal(b.send(0x90,57,90).voices[1].stop,1)
  assert.equal(pedal.send(0xb0,67,127).voices[0].load,.65)
  pedal.send(0xb0,66,127)
  a.send(0x80,39,0)
  b.send(0x80,57,127)
  assert.equal(a.send(0x90,50,90).voices.length,3)
  assert.equal(a.send(0x80,50,64).voices.length,2)
  b.reset()
  assert.equal(last().voices.length,1)
  pedal.send(0xb0,64,64)
  assert.equal(pedal.send(0xb0,66,0).voices.length,1)
  const half=pedal.send(0xb0,64,32)
  assert.equal(half.voices.length,0)
  assert.equal(half.release[0],Math.round(48*(24+100*32/127)))
  a.send(0x90,39,90)
  assert.equal(a.send(0x80,39,127).release[0],Math.round(4800*32/127))
  for(const cc of [120,123]){
    a.send(0x91,50,90)
    assert.equal(a.send(0xb0,cc,0).voices.length,0)
  }
})

test("G3 CC 68 samples a member, zone manager or auxiliary pedal only at attack",()=>{
  const {input}=keyboard("martele")
  const a=input("keys"),b=input("second"),pedal=input("pedal")
  const style=r=>r.voices[0].articulation
  b.send(0x90,42,55)
  b.send(0xb0,68,127)
  assert.equal(style(a.send(0x91,51,90)),"martele")
  assert.equal(style(a.send(0xb1,68,64)),"martele")
  assert.equal(style(a.send(0x91,53,90)),"auto")
  assert.equal(style(a.send(0xb1,68,0)),"auto")
  a.send(0xb0,68,127)
  assert.equal(style(a.send(0x91,55,90)),"auto")
  a.send(0xb0,121,0)
  assert.equal(style(a.send(0x91,57,90)),"martele")
  pedal.send(0xb0,68,127)
  assert.equal(style(a.send(0x91,59,90)),"auto")
  pedal.reset()
  assert.equal(style(a.send(0x91,61,90)),"martele")
})

const dir=process.env.CELLO_LIVE_DIR
const page={skip:dir?false:"Set CELLO_LIVE_DIR to a built cello/play directory"}
function instrument(kind){
  const assets=dir+"/assets/"
  const bytes=s=>readFileSync(assets+readdirSync(assets).find(n=>!n.startsWith(".") && n.endsWith("-"+s)))
  // Shielded PX0314 substrate in W √s/(m² K), as exported by cello_live.
  return {module:new WebAssembly.Module(bytes("spans.wasm")),card:Uint8Array.from(bytes(kind+".card")).buffer,
    grip:Uint8Array.from(bytes(kind+".grip")).buffer,
    effusivity:kind==="gold" ? 1711.7506577500517 : undefined}
}
// Only supply the browser's block clock and message port. Exercise the
// actual processor, card, moving hand, feedback loop and 8 force channels.
function worklet(processorOptions){
  const clock={sampleRate:48000,currentFrame:0,
    AudioWorkletProcessor:class{port={postMessage(){}}},
    registerProcessor(name,C){assert.equal(name,"castelbarco");clock.unit=new C({processorOptions})}}
  runInNewContext(readFileSync(new URL("../src/celloLive.worklet.js",import.meta.url),"utf8"),clock)
  return {v:clock.unit.v,send:data=>clock.unit.port.onmessage({data}),render(n){
    const outs=Array.from({length:8},()=>[new Float32Array(n)])
    assert.equal(clock.unit.process([],outs),true)
    clock.currentFrame+=n
    return outs.map(([samples])=>samples)
  }}
}
test("G0 only a reachable grip can be mounted, once, before the attack",page,()=>{
  const data=instrument("wood")
  const prepare=()=>{
    const v=new WebAssembly.Instance(data.module).exports
    new Uint8Array(v.memory.buffer,v.card(),data.card.byteLength).set(new Uint8Array(data.card))
    assert.ok(v.init(data.card.byteLength))
    v.musician(1)
    new Uint8Array(v.memory.buffer,v.card(),data.grip.byteLength).set(new Uint8Array(data.grip))
    return v
  }
  const v=prepare(), n=data.grip.byteLength
  const grip=new Float64Array(v.memory.buffer,v.card(),n/8)
  assert.equal(v.grasp(n-8,0),0)
  assert.equal(v.grasp(n,2),0)
  for(const [j,bad] of [[1,NaN],[10,1],[11,-.001],[12,0],[34,0],[36,Infinity]]){
    const old=grip[j]
    grip[j]=bad
    assert.equal(v.grasp(n,0),0,"invalid field "+j)
    grip[j]=old
  }
  assert.ok(v.grasp(n,0))
  assert.equal(v.grasp(n,1),0)
  const other=prepare()
  other.melody(1,0,false,false)
  assert.equal(other.grasp(n,0),0)
  assert.ok(prepare().grasp(n,1))
  const tip=prepare(), geometry=new Float64Array(tip.memory.buffer,tip.card(),n/8)
  geometry[30]=geometry[31]=0
  assert.ok(tip.grasp(n,1))
  const little=new Float32Array(tip.memory.buffer,tip.limbs(),68).subarray(44,53)
  assert.ok(little[4]>0 && little.every(Number.isFinite))
})

test("G1 finger reactions and weight balance the thumb and bearing through a stroke",page,()=>{
  const data=instrument("wood"),{v}=worklet(data)
  const card=new Float64Array(data.grip)
  const hand=()=>new Float32Array(v.memory.buffer,v.limbs(),68).slice()
  const initial=hand()
  v.melody(0,3,false,false)
  assert.ok(v.draw(.4,.35,1))
  assert.ok(v.station(.059))
  function advance(n){for(;n>0;n-=128)assert.ok(v.render(Math.min(n,128)))}
  // Mutating the host's transfer buffer cannot change the mounted hand.
  new Float64Array(v.memory.buffer,v.card(),card.length).fill(NaN)
  let pressing=0,lag=0
  for(let ms=0;ms<500;ms+=5){
    advance(240)
    const h=hand()
    assert.ok(h.every(Number.isFinite))
    const normal=h[21]+h[30]+h[39]+h[48]+card[0]*Math.cos(card[6])
    assert.ok(Math.abs(normal-h[57]-h[63])<4e-6)
    if(h[63]>.1){
      pressing++
      assert.ok(h[12]>initial[12] && h[57]>0)
      assert.ok(h[20]>0 && h[22]+h[23]>0)
      assert.equal(h[67],0)
      lag=Math.max(lag,Math.abs(h[62]-h[63]))
    }
  }
  assert.ok(pressing>60 && lag>.05)
  v.note(0,3,0,false)
  advance(6*48000)
  assert.deepEqual(hand(),initial)
})
test("G2 the gold upper string speaks both stops of the first slur",page,()=>{
  const unit=worklet(instrument("gold"))
  // The unshielded contact whistled near 10 kHz and 4.5 kHz here.
  // Check the force on the bridge before any filtering by the body.
  for(const [ms,wire,stop] of [[80,0,3],[1220,3,11],[1820,3,6]]){
    const voice={...bow,id:ms,wire,stop,load:bow.force}
    unit.send({type:"gesture",frame:48*ms,request:{voices:[voice],solo:true,
      detached:ms!==1820,finger:1,release:[0,0,0,0]}})
  }
  const force=unit.render(48*2180)[3]
  for(const [a,b,hz] of [[1500,1800,311],[2030,2180,233]]){
    const segment=force.subarray(48*a,48*b)
    let re=0,im=0,power=0
    for(const [i,f] of segment.entries()){
      const phase=2*Math.PI*i*hz/48000
      re+=f*Math.cos(phase)
      im+=f*Math.sin(phase)
      power+=f*f
    }
    assert.ok(2*(re*re+im*im)>.1*segment.length*power,hz+" Hz fundamental")
  }
})
function sendTap(unit){
  const {keys,last}=keyboard()
  const send=frame=>unit.send({type:"gesture",frame,request:last()})
  keys.press("held",39,0);send(37)
  keys.press("tap",46,1);send(7231)
  keys.lift("tap",2);send(7249)
  keys.lift("held",3);send(15377)
}

test("G3 détaché reverses at every repeated attack, including near the end of the hair",page,()=>{
  for(const kind of ["wood","gold"]){
    const unit=worklet(instrument(kind)),{send}=keyboard("detache").input("keys")
    const probes=new Float32Array(unit.v.memory.buffer,unit.v.buffer(),8*135)
    for(let j=0;j<10;j++){
      unit.send({type:"gesture",frame:0,request:send(0x90,53,95)})
      unit.render(226*48)
      // Position is measured from the tip. The mounted player picks
      // the bow up near the frog, so the first stroke runs toward zero.
      const speed=probes[135*2+129]
      assert.ok(speed*(j%2 ? 1 : -1)>.12,kind+" draw "+j+" at "+speed)
      assert.equal(unit.v.landed(),4)
    }
  }
})

test("G3 a staccato group clears the hair between bites on both materials",page,()=>{
  for(const kind of ["wood","gold"]){
    const {v,send,render}=worklet(instrument(kind))
    const loads=new Float32Array(v.memory.buffer,v.limbs(),68)
    const probe=new Float32Array(v.memory.buffer,v.buffer(),8*135)
    const signs=new Set()
    for(let i=0;i<10;i++){
      const voice={...bow,wire:2,id:i,stop:3,articulation:"staccato",load:1}
      send({type:"gesture",frame:0,request:{voices:[voice],solo:true,
        detached:true,finger:1,release:[0,0,0,0]}})
      render(100*48)
      v.limbs()
      assert.ok(loads[63]>.1,kind+" attack "+i)
      signs.add(Math.sign(probe[2*135+129]))
      render(126*48)
      v.limbs()
      assert.equal(loads[63],0,kind+" separation "+i)
      assert.equal(v.landed(),0,"the bow has lifted")
      const p=new Float32Array(v.memory.buffer,v.pose(),48)
      assert.ok([8,18,28,38].some(k=>p[k]===4 && p[k+5]>.96 && p[k+6]>0),
        "the finger stays down")
    }
    assert.deepEqual(signs,new Set([-1,1]))
  }
})

test("G3 a staccato held at one tick of expression can still start moving",page,()=>{
  const {v,render,send}=worklet(instrument("wood"))
  const keys=keyboard("staccato").input("keyboard")
  keys.send(0xb0,11,0)
  keys.send(0xb0,43,1)
  const request=keys.send(0x90,36,95)
  assert.ok(request.voices[0].speed>0 && request.voices[0].speed<.0001)
  send({type:"gesture",frame:0,request})
  render(3840)
  send({type:"gesture",frame:3840,request:keys.send(0xb0,11,127)})
  render(1200)
  const out=new Float32Array(v.memory.buffer,v.buffer(),8*135)
  assert.equal(v.landed(),1)
  assert.ok(out[129]<-.08)
})

test("G5 two early taps make two draws and keep their own release times",page,()=>{
  for(const kind of ["auto","martele","staccato"]){
    const unit=worklet(instrument("wood")),{send}=keyboard(kind).input("keys")
    const probes=new Float32Array(unit.v.memory.buffer,unit.v.buffer(),8*135)
    for(const [frame,op] of [[0,0x90],[34,0x80],[550,0x90],[715,0x80]])
      unit.send({type:"gesture",frame,request:send(op,53,127)})
    let n=0
    while(!unit.v.landed() && n<9600){unit.render(1);n++}
    assert.equal(unit.v.landed(),4)
    const duration=2880+(kind==="martele" ? 1152 : kind==="staccato" ? 432 : 0)
    // The retake is requested just after a 12 kHz hand step. The
    // earliest new contact is the next one, four output samples on.
    for(const [sign,frames] of [[-1,duration],[kind==="staccato" ? -1 : 1,duration+4]]){
      for(let left=frames;left>0;left-=83)unit.render(Math.min(left,83))
      const speed=probes[135*2+129]
      assert.ok(sign*speed>.035,kind+" draw "+sign+" at "+speed)
      assert.equal(unit.v.landed(),4)
    }
    unit.render(1)
    assert.equal(unit.v.landed(),0,kind+" released")
  }
})
test("G5 a released tap lifts exactly 60 ms after the first seated sample",page,()=>{
  const unit=worklet(instrument("gold"))
  const {keys,last}=keyboard()
  keys.press("tap",39,0)
  unit.send({type:"gesture",frame:0,request:last()})
  keys.lift("tap",1)
  unit.send({type:"gesture",frame:12,request:last()})
  let n=0
  while(!unit.v.landed() && n<9600){unit.render(1);n++}
  assert.equal(unit.v.landed(),1)
  for(let i=0;i<2880;i+=96)unit.render(96)
  assert.equal(unit.v.landed(),1)
  unit.render(1)
  assert.equal(unit.v.landed(),0)
})
test("G5 a tapped stop seats before returning to the held note, on any block clock",page,()=>{
  const data=instrument("wood"),run=sizes=>{
    const unit=worklet(data)
    sendTap(unit)
    const all=Array.from({length:8},()=>new Float32Array(114000))
    for(let t=0,i=0;t<114000;i++){
      const n=Math.min(sizes[i%sizes.length],114000-t)
      unit.render(n).forEach((b,j)=>all[j].set(b,t))
      t+=n
    }
    return all
  }
  const regular=run([128]),odd=run([0,1,83,127,128])
  assert.ok(regular[1].slice(8500,11000).some(x=>Math.abs(x)>.01))
  for(let j=0;j<8;j++)
    assert.equal(regular[j].findIndex((x,i)=>x!==odd[j][i]),-1,"first differing sample on port "+j)
})
test("G3 a controller disconnect cancels only its own pending tap",page,()=>{
  const {input,last}=keyboard(),a=input("a"),b=input("b")
  const unit=worklet(instrument("wood"))
  const deliver=()=>unit.send({type:"gesture",frame:0,request:last()})
  a.send(0x90,39,95);deliver()
  unit.render(83)
  a.send(0x80,39,127);deliver()
  b.reset();deliver()
  for(let i=0;i<120 && !unit.v.landed();i++)unit.render(64)
  assert.equal(unit.v.landed(),1)
  a.reset();deliver()
  unit.render(5)
  assert.equal(unit.v.landed(),0)
})
test("G3 a new note lifts the resting hand and sounds without a reset",page,()=>{
  for(const material of ["wood","gold"]){
    const {v,render,send}=worklet(instrument(material))
    const keys=keyboard().input("keys")
    const play=(op,n)=>send({type:"gesture",frame:0,request:keys.send(op,n,127)})
    const pose=()=>new Float32Array(v.memory.buffer,v.pose(),48)
    play(0x90,39)
    render(18000)
    play(0x80,39)
    render(28201)
    assert.equal(v.bowed(),0)
    for(let i=0;i<4;i++)assert.equal(pose()[14+10*i],0)
    render(12989)
    const p=pose()
    for(let i=0;i<4;i++){
      assert.equal(p[8+10*i],1<<i)
      assert.ok(p[14+10*i]>0 && p[13+10*i]<1)
    }
    play(0x90,55)
    const response=render(14400)
    assert.equal(v.landed(),4)
    assert.ok(response[2].subarray(-4800).some(x=>Math.abs(x)>.05))
  }
})
test("G5 the worklet sends a held note and zero breath directly to the physical arm",page,()=>{
  const data=instrument("wood"),unit=worklet(data)
  const {send}=keyboard().input("keyboard")
  const first=send(0x90,39,95)
  unit.send({type:"gesture",frame:0,request:first})
  unit.send({type:"gesture",frame:7777,request:send(0xb0,2,0)})
  const v=new WebAssembly.Instance(data.module).exports
  new Uint8Array(v.memory.buffer,v.card(),data.card.byteLength).set(new Uint8Array(data.card))
  assert.ok(v.init(data.card.byteLength))
  v.musician(1)
  new Uint8Array(v.memory.buffer,v.card(),data.grip.byteLength).set(new Uint8Array(data.grip))
  assert.ok(v.grasp(data.grip.byteLength,0))
  v.pad_twist(true)
  v.melody(0,3,false,false)
  assert.ok(v.station(.059))
  assert.ok(v.draw(.4*(.4+.8*95/127),.35,1))
  const force=new Float32Array(v.memory.buffer,v.buffer(),8*135)
  for(let t=0;t<24000;){
    if(t===7777)assert.ok(v.draw(0,.35,1))
    const n=Math.min(83,(t<7777 ? 7777 : 24000)-t)
    assert.ok(v.render(n))
    const out=unit.render(n)
    for(let i=0;i<8;i++)assert.deepEqual(out[i],force.subarray(i*135,i*135+n))
    t+=n
  }
  assert.equal(unit.v.landed(),1)
  assert.ok(Math.abs(force[129])<.001)
})
