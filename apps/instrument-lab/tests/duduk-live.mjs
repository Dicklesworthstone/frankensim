// G3/G5 · node tests/duduk-live.mjs path/to/wind.wasm [path/to/low/index.json]
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Articulation} from '../src/dudukArticulation.ts'
import {windGesture} from '../src/dudukMidi.ts'

const {instance:{exports:s}}=await WebAssembly.instantiate(readFileSync(process.argv[2]))
const chart=process.argv[3]?JSON.parse(readFileSync(process.argv[3],'utf8')).chart:{
  52:[0,.166,177,1,.47],53:[512,.038,195,.278,.51],57:[896,.178,181,1,.47],
  58:[960,.038,188,.333,.47],67:[514,.226,170,1,.47]
}
function reset(){
  assert.equal(s.duduk_open(),128)
  for(let i=0;i<42;i++)assert.ok(s.duduk_play(0,0,300,0,0,1))
}
const sample=ptr=>new Float32Array(s.memory.buffer,ptr,3*128+102+140+41)
const args=[896,1854,224,.046,.169,1, .7,0,0]
function play(split){
  reset()
  const blocks=[]
  for(let i=0;i<74;i++){
    const edges=split?[1,37,103,128]:[128]
    args[4]=i<8||i>=55&&i<61?.169:0
    if(i===44)args[6]=.97
    let start=0
    for(const end of edges){
      if(split){
        if(start>0)assert.equal(s.duduk_rest(.5),0)
        assert.equal(s.duduk_span(start,start,...args),0)
        assert.equal(s.duduk_span(start+1,end,...args),0)
        assert.equal(s.duduk_span(start,129,...args),0)
        assert.equal(s.duduk_span(start,end,...args.slice(0,-1),NaN),0)
      }
      const ptr=s.duduk_span(start,end,...args)
      assert.ok(ptr)
      if(end===128)blocks.push(sample(ptr).slice())
      start=end
    }
  }
  return blocks
}
const whole=play(false)
args[6]=.7
assert.deepEqual(play(true),whole)

// Send a timestamped pair of reattacks, a pressure change at the second
// attack, a slur and a refill. Count actual tongue contacts and compare
// air on either side of the posterior seal from the solved observations.
reset()
const line=new Articulation()
const a={...windGesture(chart[57],.5,0),key:57,bridle:300,repeat:false,releaseFrames:4096,slur:true,refill:false}
const b={...a,...windGesture(chart[58],.5,0),key:58}
const events=[[0,a],[390.5,{...a,repeat:true}],[602.5,{...a,repeat:true}],[603,{...a,pressure:1860}],
  [894,b],[1213,a],[1480,{...a,refill:true}],[2825,{...a,key:-1,pressure:0}]]
const contacts=[],requests=[],sealed=[]
let pressing=false,asked=false
function stroke(p,frame){
  const ask=p[133]>0,down=p[91]>.02
  if(ask&&!asked)requests.push(frame/48)
  if(down&&!pressing)contacts.push(frame/48)
  asked=ask
  pressing=down
  assert.ok(p[128]>=0&&p[91]>=0&&p[91]*p[128]===0)
  assert.ok(Math.abs((p[134]+p[135])*1000+p[97]-5000)<.5)
}
function checkStrokes(expected){
  assert.equal(requests.length,expected.length)
  assert.equal(contacts.length,expected.length)
  for(const [i,at] of expected.entries()){
    assert.ok(Math.abs(requests[i]-at)<128/48)
    // Several milliseconds of free travel, then contact inside the stroke.
    assert.ok(contacts[i]>requests[i]&&contacts[i]-requests[i]<16)
  }
}
for(let frame=0;frame<155000;frame+=128){
  while(events.length&&events[0][0]*48<frame+128){
    const [when,goal]=events.shift()
    line.enqueue(goal,when)
  }
  if(!line.active)break
  const v=sample(line.block(s)),p=v.subarray(384+102)
  stroke(p,frame)
  if(p[94]===1)sealed.push([p[92],p[95],p[96],Math.max(...v.subarray(0,128).map(Math.abs))])
}
assert.equal(events.length,0)
assert.equal(line.active,false)
checkStrokes([0,390.5,602.5])
assert.ok(sealed.length>80&&sealed.every(p=>p[1]===0))
assert.ok(sealed.at(-1)[0]<sealed[0][0]&&sealed.some(p=>p[2]>0))
assert.ok(sealed.every(p=>p[3]>1e-4))
console.log('74 split blocks matched, tongue contacts (ms)',contacts,'sealed blocks',sealed.length)

// A cold tap normally needs time to speak. A second key arriving in
// that window must get its own stroke on time, even when MIDI delivered
// the two taps and a stream of pressure messages in one task.
reset()
const taps=new Articulation(),up=Object.freeze({...a,key:-1,pressure:0})
taps.enqueue(a,0)
for(let i=1;i<69;i++)taps.enqueue({...a,pressure:a.pressure+i},i)
taps.enqueue(up,70)
taps.enqueue(b,111.375)
taps.enqueue({...b,key:-1,pressure:0},140)
taps.enqueue(a,212)
taps.enqueue(up,225)
let loudest=0
pressing=asked=false
contacts.length=requests.length=0
for(let frame=0;taps.active&&frame<34000;frame+=128){
  const out=sample(taps.block(s))
  stroke(out.subarray(384+102),frame)
  loudest=Math.max(loudest,...out.subarray(0,128).map(Math.abs))
}
assert.equal(taps.active,false)
assert.ok(loudest>.005)
checkStrokes([0,111.375,212])
console.log('detached taps (ms)',requests,'contact (ms)',contacts)

// A real pause between live keys is enough to recover. No sound from
// the idle interval should be queued in front of the next attack.
assert.equal(s.duduk_rest(NaN),0)
assert.equal(s.duduk_rest(8.01),0)
taps.enqueue(a,12100)
const returnStroke=sample(taps.block(s)).subarray(384+102)
assert.ok(returnStroke[133]>0)
assert.ok(returnStroke[134]+returnStroke[135]>4.99)
assert.equal(s.duduk_rest(.05),0)

// Lift the extension and two pads in one breath. Measure the actual
// apertures, including the mechanical delay of the thumb key.
reset()
const phrase=new Articulation(),opened=[]
const low={...a,...windGesture(chart[52],.5,0),key:52}
const changes=[[0,low],[320,a],[720,up],[796,a],[940,up]]
let energy=0,count=0
for(let frame=0;frame<1300*48;frame+=128){
  while(changes.length&&changes[0][0]*48<frame+128){
    const [at,goal]=changes.shift()
    phrase.enqueue(goal,at)
  }
  if(!phrase.active)break
  const out=sample(phrase.block(s))
  const t=frame/48
  if(t>=320&&t<440){
    assert.equal(out[486+91],0)
    for(const finger of [9,8,7])if(out[401+finger]>.4)opened[finger]??=t-320
  }
  // The release consumed most of the air in 76 ms. The next short
  // A must speak before key-up, even though the old tail is active.
  if(t>=796+100&&t<940){
    for(const x of out.subarray(0,128))energy+=x*x
    count+=128
  }
}
assert.ok(opened[9]>0&&opened[9]<opened[8]&&opened[8]+5<opened[7]&&opened[7]<50)
assert.ok(Math.sqrt(energy/count)>.018)
assert.equal(phrase.active,false)
console.log('E–A aperture crossings (ms)',opened.slice(7).reverse(),'second A RMS',Math.sqrt(energy/count))

// G3. Low E, the partly opened key and an upper fingering. Check sound
// at the receiver, including the first 150 ms of the quietest attack.
for(const key of [52,53,67]){
  const levels=[]
  for(const velocity of [1/127,.5,1]){
    reset()
    const player=new Articulation()
    const touch={velocity,bend:0,modulation:0,pressure:0,timbre:0,expression:1,soft:0}
    player.enqueue({...a,key,...windGesture(chart[key],.5,0,touch)},0)
    let onset=0,steady=0
    for(let i=0;i<210;i++){
      const x=sample(player.block(s))
      if(i>=56&&i<130)continue
      for(const y of x.subarray(0,128)){
        if(i<56)onset+=y*y
        else steady+=y*y
      }
    }
    assert.ok(onset>steady*.01&&steady>0,`late or silent attack on ${key} at ${velocity}`)
    levels.push(10*Math.log10(steady/(80*128)))
  }
  assert.ok(levels[0]<levels[1]&&levels[1]<levels[2]&&levels[2]-levels[0]>8,
    `velocity response on ${key} in dBFS was ${levels}`)
}

// The finger stays on A. Change the depth mid-stroke, let the tip
// withdraw, then stop the repetition exactly on its fourth pulse.
reset()
const repeated=new Articulation()
const rolls=[[0,1],[207,.75],[600,0],[796,1],[996,-1]]
contacts.length=requests.length=0
pressing=asked=false
for(let frame=0;frame<1480*48;frame+=128){
  while(rolls.length&&rolls[0][0]*48<frame+128){
    const [at,tremolo]=rolls.shift()
    repeated.enqueue(tremolo<0?up:{...a,tremolo},at)
  }
  if(!repeated.active)break
  stroke(sample(repeated.block(s)).subarray(486),frame)
}
assert.equal(repeated.active,false)
checkStrokes([0,200,400,796])
console.log('repeated contacts (ms)',contacts)
