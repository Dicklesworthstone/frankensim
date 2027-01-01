// CELLO_LIVE_DIR=... node --experimental-strip-types --test tests/cello-live.test.mjs
import {test} from "node:test"
import assert from "node:assert/strict"
import {readFileSync,readdirSync} from "node:fs"
import {runInNewContext} from "node:vm"
import {CelloKeys} from "../src/celloLiveKeys.ts"
import {liveHands,stoppingMotion} from "../src/celloLiveHands.ts"
import {anatomy} from "../src/celloAnatomy.ts"
import {decodeMidiExpression} from "../src/live/midiInput.ts"

const bow={speed:.40,force:1,station:59,vibrato:.35,finger:1,articulation:"auto",rate:9}
function keyboard(articulation="auto",tuning=[36,43,50,57]){
  const requests=[]
  const keys=new CelloKeys(tuning,{...bow,articulation},(r,t)=>requests.push({...r,t}))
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
  assert.ok(Math.abs(drawn-.40*8193/16383)<1e-12)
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

test("G0 An ordinary keyboard on channel 2 slides a finger by two semitones",()=>{
  const {input}=keyboard(),{send}=input("keys")
  send(0x91,50,90)
  // A second key before the first is let go: slurred, on the same channel.
  const slurred=send(0x91,52,90).voices[0]
  assert.equal(slurred.stop,2)
  send(0x81,50,64)
  assert.equal(send(0xe1,0,96).voices[0].stop,3)
  assert.equal(send(0xe1,0,0).voices[0].stop,0)
})

test("G0 The keys below the lowest string choose the stroke of the next note and play nothing",()=>{
  const sent=[],said=[],hold={...bow}
  const keys=new CelloKeys([36,43,50,57],hold,r=>sent.push(r))
  const names=["auto","detache","martele","staccato","portato","spiccato","tremolo","pizzicato"]
  const port=keys.input("keys","Keys",()=>true,text=>said.push(text),key=>{
    if(names[key])hold.articulation=names[key]
    return names[key]
  })
  const send=(...bytes)=>{port.accept(decodeMidiExpression(bytes),0);return sent.at(-1).voices.map(v=>[v.stop,v.articulation])}
  assert.deepEqual(send(0x91,50,90),[[0,"auto"]])
  assert.deepEqual(send(0x91,31,90),[[0,"auto"]],"the held note keeps the stroke it was struck with")
  assert.equal(said.at(-1),"Keys · Ch 2 · pizzicato")
  assert.deepEqual(send(0x81,31,64),[[0,"auto"]])
  assert.deepEqual(send(0x91,52,90),[[2,"pizzicato"]])
  assert.deepEqual(send(0x91,29,90),[[2,"pizzicato"]])
  assert.deepEqual(send(0x91,53,90),[[3,"spiccato"]])
  // The octave has twelve keys, the page eight strokes. The rest are only out of reach.
  send(0x91,32,90)
  assert.equal(said.at(-1),"Keys · Ch 2 · A♭1 is outside C2 to B♭4")
  send(0x91,23,90)
  assert.equal(said.at(-1),"Keys · Ch 2 · B0 is outside C2 to B♭4")
  assert.equal(hold.articulation,"spiccato")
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

test("G3 Stop leaves the controls where they stand on the device",()=>{
  const {input,keys}=keyboard(),{send}=input("keys")
  for(const [control,value] of [[1,96],[11,64],[2,50],[92,60]])send(0xb0,control,value)
  const [before]=send(0x90,50,90).voices
  send(0x80,50,0)
  keys.clear()
  const [after]=send(0x90,50,90).voices
  assert.equal(after.articulation,"tremolo")
  assert.deepEqual({...after,id:0},{...before,id:0})
})

test("G3 two keyboards, an auxiliary pedal and distinct lift times",()=>{
  const {input,last,keys}=keyboard()
  const a=input("a"),b=input("b"),pedal=input("pedals")
  keys.solo=false
  a.send(0x90,39,90)
  // A member's pre-note bend must not slide the note held on another device.
  assert.equal(b.send(0xe0,0,96).voices[0].stop,3)
  assert.equal(b.send(0x90,57,90).voices[1].stop,1)
  assert.equal(pedal.send(0xb0,67,127).voices[0].load,.65*(.75+.25*90/127))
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
test("G3 CC 92 varies the rate on a held stroke, CC 68 takes the next note",()=>{
  const {input,last}=keyboard("portato")
  const a=input("keys"),b=input("second"),pedal=input("pedals")
  b.send(0x90,43,60)
  b.send(0xb0,92,127)
  const voice=()=>last().voices[0]
  a.send(0x91,51,90)
  assert.equal(voice().articulation,"portato")
  pedal.send(0xb0,92,1)
  assert.equal(voice().articulation,"portato")
  a.send(0x91,53,90)
  assert.equal(voice().articulation,"tremolo")
  assert.equal(voice().rate,5)
  const strike=voice().id
  a.send(0xb1,92,127)
  assert.equal(voice().id,strike)
  assert.equal(voice().rate,13)
  a.send(0xb1,121,0)
  assert.equal(voice().rate,5)
  pedal.send(0xb0,68,127)
  a.send(0x91,55,90)
  assert.equal(voice().articulation,"auto")
  pedal.reset()
  a.send(0x91,52,90)
  assert.equal(voice().articulation,"portato")
  assert.equal(voice().rate,9)
})

test("G3 a plucked note stays plucked under the legato pedal and the tremolo wheel",()=>{
  const {input,last}=keyboard("pizzicato")
  const a=input("keys")
  for(const [control,note] of [[92,51],[68,53]]){
    a.send(0xb0,control,127)
    a.send(0x91,note,90)
    assert.equal(last().voices[0].articulation,"pizzicato")
  }
})

const page={skip:dir?false:"Set CELLO_LIVE_DIR to a built cello/play directory"}
// The page carries the gold strings' groove stiffness (N/m) and their heat
// uptake (W √s/(m² K)) beside the card, as cello_live exported them.
function carried(name){
  const assets=dir+"/assets/"
  const script=readdirSync(assets).filter(n=>n.startsWith("cello-live-")&&n.endsWith(".js"))
    .map(n=>readFileSync(assets+n,"utf8")).join("")
  const found=script.split(name+":").slice(1).map(s=>/^\[?(\d[\d.,e+]*)/.exec(s)?.[1]).filter(Boolean)
  assert.equal(found.length,1,name)
  return found[0].split(",").filter(Boolean).map(Number)
}
function instrument(kind){
  const assets=dir+"/assets/"
  const bytes=s=>readFileSync(assets+readdirSync(assets).find(n=>!n.startsWith(".") && n.endsWith("-"+s)))
  const body={module:new WebAssembly.Module(bytes("spans.wasm")),card:Uint8Array.from(bytes(kind+".card")).buffer,
    grip:Uint8Array.from(bytes(kind+".grip")).buffer}
  return kind==="gold" ? {...body,guides:carried("guides"),effusivity:carried("effusivity")[0]} : body
}
// The whole assembly as the page holds it, with the seated hand's measures.
function assembly(kind){
  const assets=dir+"/assets/"
  const script=readdirSync(assets).filter(n=>n.startsWith("cello-live-")&&n.endsWith(".js"))
    .map(n=>readFileSync(assets+n,"utf8")).find(s=>s.includes("{wood:{"))
  const from=script.indexOf("{wood:{")
  let depth=0,to=from
  do{depth+=script[to]==="{" ? 1 : script[to]==="}" ? -1 : 0;to++}while(depth)
  return JSON.parse(runInNewContext("JSON.stringify("+script.slice(from,to)+")",{}))[kind]
}
// Only supply the browser's block clock and message port. Exercise the
// actual processor, card, moving hand, feedback loop and 8 force channels.
function worklet(processorOptions){
  let packet
  const clock={sampleRate:48000,currentFrame:0,
    AudioWorkletProcessor:class{port={postMessage(data){if(data.length===180)packet=data}}},
    registerProcessor(name,C){assert.equal(name,"castelbarco");clock.unit=new C({processorOptions})}}
  runInNewContext(readFileSync(new URL("../src/celloLive.worklet.js",import.meta.url),"utf8"),clock)
  return {v:clock.unit.v,pose:()=>packet,send:data=>clock.unit.port.onmessage({data}),render(n){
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
    new Uint8Array(v.memory.buffer,v.card(),304).set(new Uint8Array(data.grip,0,304))
    return v
  }
  const v=prepare(), n=304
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
function checkFundamental(segment,hz){
  let re=0,im=0,power=0
  for(const [i,f] of segment.entries()){
    const phase=2*Math.PI*i*hz/48000
    re+=f*Math.cos(phase)
    im+=f*Math.sin(phase)
    power+=f*f
  }
  assert.ok(2*(re*re+im*im)>.1*segment.length*power,hz+" Hz fundamental")
}

test("G3 the seated hand rocks by the displacement of the actual reflecting end",page,()=>{
  const data=instrument("wood"), board=new Float64Array(data.card)[1]
  for(const depth of [0,.35]){
    const u=worklet(data), request=keyboard().input("keys").send(0x90,70,95)
    request.voices[0].vibrato=depth
    u.send({type:"gesture",frame:0,request})
    u.render(48*390)
    const motion=[]
    for(let i=0;i<15;i++){
      u.send(u.pose())
      u.render(1600)
      const p=u.pose(), {roll,offsets}=stoppingMotion(board,p)
      const id=offsets.findIndex(x=>x!==undefined)
      assert.ok(id>=0 && p[36+id*10]===8)
      assert.ok(Math.abs(p[37+id*10]+roll-board*(1-p[21]))<1e-7)
      motion.push(roll)
    }
    const range=Math.max(...motion)-Math.min(...motion)
    assert.ok(depth ? range>.001 : range<1e-6,"wrist excursion "+range)
  }
})

test("G2 MIDI attacks reach the top of the wooden board and both retuned wires",page,()=>{
  for(const [kind,key,velocity,wire] of [
    ["wood",69,64,3],["wood",70,127,3],["gold",50,127,1],["gold",52,1,2],["gold",59,64,2],
  ]){
    const u=worklet(instrument(kind))
    const {keys,input,last}=keyboard("auto",[36,43,50,kind==="gold"?52:57])
    const request=input("keys").send(0x90,key,velocity)
    assert.equal(request.voices[0].wire,wire)
    u.send({type:"gesture",frame:0,request})
    checkFundamental(u.render(48*740)[wire].subarray(48*460),440*2**((key-69)/12))
    if(key===52){
      keys.press("open",52,1,3)
      assert.equal(last().voices[0].wire,3,"the open E is still available")
    }
  }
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
    checkFundamental(force.subarray(48*a,48*b),hz)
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

test("G3 the C and G strings let go once in each period",page,()=>{
  // Too light a bow for its speed and place slips twice (Schelleng 1973).
  // The second fall of the bridge force is a clear fraction of the first.
  for(const kind of ["wood","gold"]){
    let twice=0,all=0
    for(const velocity of [64,112]){
      const unit=worklet(instrument(kind)),{send}=keyboard().input("keys")
      for(let note=36;note<50;note++){
        unit.send({type:"gesture",frame:0,request:send(0x90,note,velocity)})
        unit.render(300*48)
        const force=unit.render(620*48)[note<43 ? 0 : 1],per=48000/(440*2**((note-69)/12)),w=19
        unit.send({type:"gesture",frame:0,request:send(0x80,note,64)})
        unit.render(280*48)
        let d=force.slice(w).map((x,i)=>x-force[i])
        if(d.reduce((sum,x)=>sum+x**3,0)<0)d=d.map(x=>-x)
        for(let p=0;(p+1)*per<d.length;p++){
          const c=d.slice(Math.floor(p*per),Math.floor((p+1)*per)),n=c.length
          let at=0,second=0
          c.forEach((x,i)=>{if(x>c[at])at=i})
          c.forEach((x,i)=>{const gap=Math.abs(i-at);if(Math.min(gap,n-gap)>=.13*n)second=Math.max(second,x)})
          all++;if(second>.45*c[at])twice++
        }
      }
    }
    assert.ok(twice/all<.08,kind+": "+(100*twice/all).toFixed(1)+" % of the periods have two releases")
  }
})

test("G3 lifting a second key from the same stop is no new attack",page,()=>{
  const {v,send,render}=worklet(instrument("wood"))
  const probes=new Float32Array(v.memory.buffer,v.buffer(),8*135), draw=()=>probes[135*2+129]
  const voice=id=>({id,wire:2,stop:3,speed:.28,load:1,station:59,vibrato:0,articulation:"auto",rate:9})
  const play=(id,frame)=>send({type:"gesture",frame,request:{voices:[voice(id)],solo:true,finger:1,release:[0,0,0,0]}})
  play(1,0)
  render(24000)
  assert.ok(draw()<-.2)
  play(2,24000)
  render(24000)
  assert.ok(draw()>.2,"the second key strikes the note again")
  play(1,48000)
  for(let i=0;i<50;i++){
    render(128)
    assert.ok(draw()>.15,"the bow goes on: "+draw())
  }
})

test("G3 portato relieves and reloads a moving bow without releasing the stop",page,()=>{
  for(const kind of ["wood","gold"]){
    const {v,send,render}=worklet(instrument(kind))
    const key=keyboard("portato").input("keys")
    const read=ms=>{
      render(48*ms)
      assert.equal(v.landed(),4)
      const speed=new Float32Array(v.memory.buffer,v.buffer(),1080)[2*135+129]
      assert.ok(speed<-.01,"the bow keeps moving toward the tip")
      return new Float32Array(v.memory.buffer,v.limbs(),68)[63]
    }
    const strike=()=>send({type:"gesture",frame:0,request:key.send(0x90,53,95)})
    strike()
    let before=read(226)
    for(let i=1;i<4;i++){
      strike()
      const trough=read(30),after=read(196)
      assert.ok(trough>0 && trough<.7*Math.min(before,after),kind+" pulse "+i)
      before=after
    }
  }
})

test("G3 a held tremolo turns the loaded arm, with no note retriggers",page,()=>{
  for(const kind of ["wood","gold"]){
    const {v,send,render}=worklet(instrument(kind))
    const key=keyboard().input("keys")
    key.send(0xb0,92,1)
    send({type:"gesture",frame:0,request:key.send(0x91,53,95)})
    let last=0
    const turns=[]
    const probes=new Float32Array(v.memory.buffer,v.buffer(),1080)
    for(let ms=0;ms<2100;ms+=5){
      if(ms===1000)send({type:"gesture",frame:48000,request:key.send(0xb0,92,127)})
      render(240)
      if(ms<100)continue
      assert.equal(v.landed(),4)
      const speed=probes[129],x=probes[131]
      assert.ok(x>.085 && x<.525)
      if(speed*last<0)turns.push(ms)
      if(speed!==0)last=speed
    }
    assert.equal(turns.filter(t=>t<1000).length,4)
    assert.ok(turns.filter(t=>t>=1000).length>=13)
    send({type:"gesture",frame:0,request:key.send(0x81,53,127)})
    render(4800)
    assert.equal(v.bowed(),0)
    assert.ok(Math.abs(probes[129])<.001)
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

test("G3 spiccato throws the hair off the string between strokes, by its own reaction",page,()=>{
  for(const kind of ["wood","gold"]){
    const {v,send,render}=worklet(instrument(kind))
    const loads=new Float32Array(v.memory.buffer,v.limbs(),68)
    const probe=new Float32Array(v.memory.buffer,v.buffer(),8*135)
    for(const [wire,strokes] of [[1,6],[3,6]])for(let i=0;i<strokes;i++){
      const voice={...bow,wire,id:10*wire+i,stop:3,articulation:"spiccato",load:1}
      send({type:"gesture",frame:0,request:{voices:[voice],solo:true,
        detached:true,finger:1,release:[0,0,0,0]}})
      let peak=0,touching=0,left=0
      for(let ms=0;ms<230;ms+=2){
        render(96)
        const normal=probe[(4+wire)*135+128]+probe[(4+wire)*135+129]
        peak=Math.max(peak,normal)
        if(normal>.05)touching+=2
        // Only the strings, the hair and the stick can send it up again.
        if(touching && v.clearance()>.0003)left++
      }
      const name=kind+" wire "+wire+" stroke "+i
      assert.ok(peak>.5,name+" lands with "+peak+" N")
      assert.ok(touching>10 && touching<150,name+" touches for "+touching+" ms")
      assert.ok(left>10,name+" leaves the string")
      const speed=probe[135*wire+129]
      assert.ok(speed*(i%2 ? 1 : -1)>0,name+" alternates")
    }
    v.limbs()
    assert.ok(Number.isFinite(loads[63]))
  }
})

test("G3 a finger left behind shortens the ring of the string it has played",page,()=>{
  for(const kind of ["wood","gold"]){
    // One note on the low string, then one on the top string without a shift
    // of the hand, and one on the third string, where the hand has to move.
    // The same playing without the finger is the comparison. What remains
    // in both includes the motion that the new note sends over the bridge.
    for(const [wire,stop] of [[3,3],[2,10]]){
      const left=stays=>{
        const {v,send,render}=worklet(instrument(kind))
        if(!stays)assert.ok(v.trail(.42,0))
        const say=voice=>send({type:"gesture",frame:0,request:{voices:[{...bow,speed:.3,load:1.5,...voice}],
          solo:true,detached:false,finger:1,release:[0,0,0,0]}})
        const force=ms=>{
          const x=[]
          for(let i=0;i<ms;i+=2)x.push(...render(96)[0])
          const mean=x.reduce((a,b)=>a+b,0)/x.length
          return Math.sqrt(x.reduce((a,b)=>a+(b-mean)**2,0)/x.length)
        }
        say({id:1,wire:0,stop:3,speed:.5})
        force(570)
        say({id:2,wire,stop})
        force(400)
        return force(100)
      }
      const resting=left(true),free=left(false)
      assert.ok(free>.01 && resting<.6*free,kind+" to wire "+wire+": "+resting+" N, "+free+" N without the finger")
    }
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
  for(const kind of ["auto","martele","staccato","portato","tremolo"]){
    const unit=worklet(instrument("wood")),{send}=keyboard(kind).input("keys")
    const probes=new Float32Array(unit.v.memory.buffer,unit.v.buffer(),8*135)
    for(const [frame,op] of [[0,0x90],[34,0x80],[550,0x90],[715,0x80]])
      unit.send({type:"gesture",frame,request:send(op,53,127)})
    let n=0
    while(!unit.v.landed() && n<9600){unit.render(1);n++}
    assert.equal(unit.v.landed(),4)
    const duration=2880+({martele:1152,staccato:432,portato:864}[kind]??0)
    // The retake is requested just after a 12 kHz hand step. The
    // earliest new contact is the next one, four output samples on.
    for(const [sign,frames] of [[-1,duration],[["staccato","portato"].includes(kind) ? -1 : 1,duration+4]]){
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
function compareClocks(events,check){
  const data=instrument("wood"),run=sizes=>{
    const unit=worklet(data)
    events(unit)
    const all=Array.from({length:8},()=>new Float32Array(114000))
    for(let t=0,i=0;t<114000;i++){
      const n=Math.min(sizes[i%sizes.length],114000-t)
      unit.render(n).forEach((b,j)=>all[j].set(b,t))
      t+=n
    }
    return all
  }
  const regular=run([128]),odd=run([0,1,83,127,128])
  check(regular)
  for(let j=0;j<8;j++)
    assert.equal(regular[j].findIndex((x,i)=>x!==odd[j][i]),-1,"first differing sample on port "+j)
}
test("G5 a tapped stop seats before returning to the held note, on any block clock",page,()=>{
  compareClocks(sendTap,all=>assert.ok(all[1].slice(8500,11000).some(x=>Math.abs(x)>.01)))
})
test("G5 changing tremolo rate, sliding and resuming a slur respect the sample clock",page,()=>{
  compareClocks(unit=>{
    const a=keyboard().input("tremolo")
    const event=(frame,...bytes)=>unit.send({type:"gesture",frame,request:a.send(...bytes)})
    event(3,0xb0,92,30)
    event(41,0x91,53,98)
    event(12253,0xb0,92,127)
    event(18007,0xe1,16,64)
    event(36052,0x91,55,97)
    event(53889,0xb0,68,127)
    event(54291,0x91,54,95)
    event(96083,0xb0,123,0)
  },out=>assert.ok(out[2].slice(76000,90000).some(x=>Math.abs(x)>.01)))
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
// Six numbers for each string: the middle of the pad and the pulled string,
// along the bow toward the hand and away from the strings (m), and the pull (N).
const plucked=v=>new Float32Array(v.memory.buffer,v.pluck(),24)
test("G3 a plucked string slips off the finger by its own pull, and no hair touches it",page,()=>{
  // F3 on the wooden body has a test of its own below.
  for(const kind of ["wood","gold"])for(const [note,velocity] of [[38,60],[46,95],[kind==="gold"?53:55,95],[60,127]]){
    const {v,send,render}=worklet(instrument(kind))
    const key=keyboard("pizzicato",[36,43,50,kind==="gold"?52:57]).input("keys")
    const hair=new Float32Array(v.memory.buffer,v.buffer(),8*135)
    const request=key.send(0x90,note,velocity),i=request.voices[0].wire
    send({type:"gesture",frame:0,request})
    let pull=0,aside=0,touched=0,left=-1
    const forces=[]
    for(let ms=0;ms<900;ms++){
      const out=render(48)
      forces.push(out[i].slice())
      const [,,x,y,f,g]=plucked(v).subarray(6*i,6*i+6)
      const force=Math.hypot(f,g)
      if(force>0){
        touched++
        assert.ok(left<0,"the string is caught again")
        pull=Math.max(pull,force)
        aside=Math.max(aside,Math.hypot(x,y))
      }else if(touched&&left<0)left=ms
      for(let j=0;j<8;j++)assert.equal(hair[(4+(j>>1))*135+128+(j&1)],0,"no force on the hair")
    }
    const name=kind+" note "+note+": "+[pull,1000*aside,touched,left].map(x=>x.toFixed(2))
    assert.ok(pull>.3&&pull<8,name)
    assert.ok(aside>2e-4&&aside<.007,name)
    assert.ok(touched>=5&&touched<60&&left>0&&left<450,name)
    assert.equal(v.landed(),1<<i,name)
    const free=Float32Array.from(forces.slice(left+40,left+240).flatMap(x=>[...x]))
    checkFundamental(free,440*2**((note-69)/12))
  }
})
test("G3 the wooden body takes the fundamental of a plucked F3 and gives some of it back",page,()=>{
  // The wolf of a cello. The string is the same on both bodies; the heavy
  // golden one hardly moves at 175 Hz and leaves the note to the string's own
  // loss: what the card takes from it at the stop, once a period. (The return
  // behind the bridge is another piece of string's.)
  const hz=440*2**((53-69)/12),n=Math.round(6*48000/hz)
  const course=kind=>{
    const body=instrument(kind),{v,send,render}=worklet(body)
    const key=keyboard("pizzicato",[36,43,50,kind==="gold"?52:57]).input("keys")
    const request=key.send(0x90,53,95),i=request.voices[0].wire
    assert.equal(i,2)
    const row=new Float64Array(body.card,8*(18+18*i),18),own=-20*Math.log10(row[16])*hz
    send({type:"gesture",frame:0,request})
    let left=-1,touched=false
    const force=[]
    for(let ms=0;ms<450;ms++){
      force.push(...render(48)[i])
      const [,,,,f,g]=plucked(v).subarray(6*i,6*i+6)
      if(Math.hypot(f,g)>0)touched=true
      else if(touched&&left<0)left=ms
    }
    return [10,120,220].map(ms=>{
      let re=0,im=0
      for(let k=0;k<n;k++){
        const f=force[48*(left+ms)+k]*(1-Math.cos(2*Math.PI*k/n)),phase=2*Math.PI*k*hz/48000
        re+=f*Math.cos(phase)
        im+=f*Math.sin(phase)
      }
      return 10*Math.log10(re*re+im*im)+own*(ms-10)/1000
    })
  }
  const wood=course("wood"),gold=course("gold")
  assert.ok(wood[0]-wood[1]>6&&wood[2]-wood[1]>2,"wood "+wood.map(x=>x.toFixed(1)))
  assert.ok(Math.abs(gold[0]-gold[1])<2&&Math.abs(gold[0]-gold[2])<2,"gold "+gold.map(x=>x.toFixed(1)))
})
test("G3 a finger comes back before it plucks the same string again",page,()=>{
  const {v,send,render}=worklet(instrument("wood")),key=keyboard("pizzicato").input("keys")
  const strike=()=>send({type:"gesture",frame:0,request:key.send(0x90,53,95)})
  strike()
  const passes=[]
  let asked=false
  for(let ms=0;ms<900;ms++){
    render(48)
    const near=plucked(v).subarray(12,14).some(x=>x!==0)
    if(near&&passes.at(-1)?.[1]!==ms-1)passes.push([ms,ms])
    else if(near)passes.at(-1)[1]=ms
    if(near&&!asked){asked=true;strike()}
  }
  assert.equal(passes.length,2)
  const [[a,b],[c]]=passes
  assert.ok(c-b>=b-a-1,"the way back takes as long as the pull")
})
test("G3 a short tap waits for the hand that comes from the end of the bow",page,()=>{
  const {v,send,render}=worklet(instrument("wood"))
  const bowed=keyboard("auto").input("keys"),key=keyboard("pizzicato").input("keys")
  send({type:"gesture",frame:0,request:bowed.send(0x90,53,95)})
  const arm=()=>new Float32Array(v.memory.buffer,v.buffer(),1080)[131]
  for(let ms=0;ms<3000&&(ms<200||arm()>.12);ms+=5)render(240)
  send({type:"gesture",frame:0,request:bowed.send(0x80,53,0)})
  render(4800)
  send({type:"gesture",frame:0,request:key.send(0x90,55,95)})
  render(960)
  send({type:"gesture",frame:0,request:key.send(0x80,55,0)})
  let pull=0
  for(let ms=0;ms<800;ms++){
    render(48)
    pull=Math.max(pull,Math.hypot(...plucked(v).subarray(16,18)))
  }
  assert.ok(pull>.3,"plucked with "+pull+" N")
})
test("G1 the drawn index finger is where the solver has its pad, on all four strings",page,()=>{
  const body=assembly("wood"),mount=liveHands(body)
  const [r,at]=[1.7*body.pluck.finger[17],body.pluck.at]
  const point=([x,y,z])=>[x,z,-y]
  for(const note of [38,46,53,60]){
    const {send,render,pose}=worklet(instrument("wood")),key=keyboard("pizzicato").input("keys")
    const request=key.send(0x90,note,95),i=request.voices[0].wire
    send({type:"gesture",frame:0,request})
    let seen=0
    // A packet every 5 ms, so that several fall into one pull.
    for(let ms=0;ms<400;ms+=5){
      if(pose())send(pose())
      render(240)
      const p=pose()
      if(!p||!(p[156+6*i]||p[157+6*i]))continue
      seen++
      const g=mount(p),{right,stick,out}=anatomy(g)
      const [nut,end]=[body.nut[i],body.bridge[i]].map(point)
      const t=1-at/body.wires[i].length
      const string=nut.map((x,j)=>x+(end[j]-x)*t)
      const pad=right.digits[0].tip.toArray().map((x,j)=>x-string[j])
      const along=-pad.reduce((s,x,j)=>s+x*stick.toArray()[j],0)
      const up=pad.reduce((s,x,j)=>s+x*out.toArray()[j],0)+r
      assert.ok(Math.hypot(along-p[156+6*i],up-p[157+6*i])<1e-6,note+" at "+ms+" ms")
      for(const digit of [...g.left,...g.right])assert.ok(digit.angles.every(Number.isFinite))
    }
    assert.ok(seen,"the finger was seen on string "+i)
  }
})
test("G3 the hair is drawn on the string until its force has gone",page,()=>{
  const mount=liveHands(assembly("wood"))
  let early=0,left=0
  // In the blocks of a browser. The page sees the hand every 13 of them, and
  // as soon as a key is let go.
  for(let wait=0;wait<13;wait++){
    const {render,send,pose}=worklet(instrument("wood")),key=keyboard("detache").input("keys")
    send({type:"gesture",frame:0,request:key.send(0x90,50,95)})
    render(19200)
    for(let i=0;i<110;i++){
      if(i===wait)send({type:"gesture",frame:0,request:key.send(0x80,50,0)})
      if(pose())send(pose())
      render(128)
      const p=pose()
      if(!p||p[147]>0||p[34])continue
      const force=p.subarray(76,84).reduce((a,b)=>a+Math.max(0,b),0)
      left=mount(p).lift
      if(force<=.1)continue
      early++
      assert.equal(left,0,force.toFixed(2)+" N under hair drawn "+1000*left+" mm up")
    }
    assert.equal(left,.004,"the hair ends clear of the string")
  }
  assert.ok(early,"the hand let go before the string was free")
})
test("G2 the hall behind the player is the one in which both ears hear the cello",page,()=>{
  const assets=dir+"/assets/"
  for(const kind of ["wood","gold"]){
    const {hall,samples,rate,room}=assembly(kind)
    const bytes=readFileSync(assets+readdirSync(assets).find(n=>room.endsWith(n)))
    const response=new Float32Array(Uint8Array.from(bytes).buffer)
    assert.equal(response.length,2*8*samples)
    for(let ear=0;ear<2;ear++){
      // Force at the bridge, pressure at the ear. The plates and the corpus
      // reach toward the listener, so sound leaves them a little nearer.
      const heard=new Float64Array(2400)
      for(let port=0;port<8;port++)for(let i=0;i<heard.length;i++)heard[i]+=Math.abs(response[(8*ear+port)*samples+i])
      const first=343*heard.findIndex(x=>x>.02*Math.max(...heard))/rate
      const straight=Math.hypot(...hall.pair[ear])
      assert.ok(first>straight-.3&&first<straight+.05,`${kind}, ear ${ear}: ${first.toFixed(2)} of ${straight.toFixed(2)} m`)
    }
    // The player sits inside, on the platform, and the ears are in front.
    const [x,z,y]=hall.source,[x0,x1,z0,z1]=hall.platform,[across,length,height]=hall.size
    assert.ok(x0<x&&x<x1&&z0<z&&z<z1&&0<y&&y<height)
    for(const [dx,dz,dy] of hall.pair)assert.ok(x+dx>0&&x+dx<across&&dz>0&&z+dz<length&&y+dy<height)
  }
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
  assert.ok(v.twist_cycles())
  v.musician(1)
  new Uint8Array(v.memory.buffer,v.card(),304).set(new Uint8Array(data.grip,0,304))
  assert.ok(v.grasp(304,0))
  v.pad_twist(true)
  v.melody(0,3,false,false)
  // On the lowest string farther from the bridge, slower and heavier.
  assert.ok(v.station(59*1.35/1000))
  assert.ok(v.draw(.4*(.2+.8*95/127)*.6,.35,1))
  assert.ok(v.bearing(0,(.75+.25*95/127)*1.5))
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
