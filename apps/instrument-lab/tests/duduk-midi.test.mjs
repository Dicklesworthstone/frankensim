import test from 'node:test'
import assert from 'node:assert/strict'
import {decodeMidiExpression} from '../src/live/midiInput.ts'
import {monophonicMidi} from '../src/live/monophonicMidi.ts'
import {shortcuts,windGesture} from '../src/dudukMidi.ts'

// G3. Deliver whole MIDI 1.0 packets through the shared input decoder.
function player(){
  const held=new Map(), events=[], outside=[]
  const current=()=>Array.from(held.values()).at(-1)
  const attach=monophonicMidi(held,{
    omniAccessories:true,cancelZone:true,
    available:()=>true, supports:n=>n>=52&&n<=69,
    outside:(name,note)=>outside.push([name,note]),
    changed:(repeat,release,cancel,time,pressed)=>events.push({note:current()?.note,repeat,release,cancel,time,pressed})
  })
  const port=name=>{
    const input=attach(name,name)
    return Object.assign((...bytes)=>{
      const message=decodeMidiExpression(bytes)
      if(message)input.accept(message,events.length*12.375)
    },{reset:input.reset})
  }
  return {port,current,events,outside,held,expression:()=>current().read()}
}

test('All 18 keys are distinct and recital shortcuts stay on the same notes',()=>{
  assert.equal(shortcuts.length,18)
  assert.equal(new Set(shortcuts).size,18)
  assert.equal([52,54,55,57,58,59,60,61,62,64,66,67,69].map(n=>shortcuts[n-52]).join(''),'asdfghjklzxcv')
})

test('CC92 follows the playing member, an accessory and controller reset',()=>{
  const p=player(),key=p.port('MPE'),foot=p.port('pedal')
  const depth=()=>windGesture([896,.178,181,1,.47],.5,0,p.expression()).tremolo
  key(0x91,57,64)
  assert.equal(depth(),0)
  key(0xb2,92,127)
  assert.equal(depth(),0)
  key(0xb1,92,61)
  assert.equal(depth(),61/127)
  foot(0xb4,92,127)
  assert.equal(depth(),1)
  foot.reset()
  assert.equal(depth(),61/127)
  key(0xb1,121,0)
  assert.equal(depth(),0)
})

test('CC68 follows a member across attacks, controller reset and pedal disconnect',()=>{
  const p=player(),a=p.port('MPE'),b=p.port('foot')
  a(0x91,57,68)
  b(0xb0,68,63)
  assert.ok(!p.expression().legato)
  b(0xb0,68,64)
  assert.ok(p.expression().legato)
  assert.equal(p.events.at(-1).pressed,false)
  a(0x92,57,84)
  assert.equal(p.events.at(-1).time,3*12.375)
  assert.equal(p.events.at(-1).pressed,true)
  assert.ok(p.expression().legato)
  b(0xb0,121,0)
  assert.ok(!p.expression().legato)
  b(0xb0,68,127);b.reset()
  assert.ok(!p.expression().legato)
})

test('Two keyboards, a touch and a repeated note keep independent lifetimes',()=>{
  const p=player(), a=p.port('A'), b=p.port('A/B')
  p.held.set('pointer',{note:58})
  a(0x90,57,80); b(0x9f,57,64); b(0x9f,57,72)
  assert.ok(p.events.at(-1).repeat)
  assert.equal(p.current().device,'A/B · Ch 16')
  const strikes=p.events.length
  a(0x90,70,100); a(0x90,57,128)
  assert.deepEqual(p.outside,[['A',70]])
  assert.equal(p.events.length,strikes)
  assert.equal(p.expression().velocity,72/127)
  b.reset()
  assert.equal(p.expression().velocity,80/127)
  a(0x90,57,0)
  assert.deepEqual(p.current(),{note:58})
})

test('MPE member controls stay on that voice, range and manager gestures combine',()=>{
  const p=player(), a=p.port('MPE')
  a(0xe1,0,65); a(0xb1,74,96); a(0xd1,60); a(0x91,53,65)
  assert.equal(p.expression().bend,.75)
  assert.equal(p.expression().timbre,.5)
  a(0x92,64,120); a(0xe0,0,96)
  assert.equal(p.expression().bend,1)
  assert.equal(p.expression().pressure,0)
  a(0xa1,53,40); a(0x82,64,32)
  assert.equal(p.expression().pressure,40/127)
  assert.equal(p.expression().bend,1.75)
  a(0xb1,101,0); a(0xb1,100,0); a(0xb1,6,3); a(0xb1,38,50)
  assert.equal(p.expression().bend,1+3.5/64)
  a(0xb1,121,0)
  assert.equal(p.expression().pressure,0)
  assert.equal(p.expression().timbre,0)
  assert.equal(p.expression().bend,1)
  a(0xb0,101,0); a(0xb0,100,6); a(0xb0,6,0)
  assert.equal(p.expression().bend,0)
})

test('An auxiliary controller can catch notes, let go gradually, and unplug',()=>{
  const p=player(), a=p.port('keys'), b=p.port('pedals')
  a(0x91,52,100); b(0xb0,66,127); a(0x81,52,22)
  a(0x91,60,100); a(0x81,60,80)
  assert.equal(p.current().note,52)
  b(0xb0,64,64); b(0xb0,66,0)
  assert.equal(p.current().note,52)
  b(0xb0,64,31)
  assert.equal(p.events.at(-1).release,22/127*(1-62/127))
  assert.equal(p.held.size,0)
  a(0x91,56,100); b(0xb0,64,127); a(0x81,56,60); b.reset()
  assert.equal(p.held.size,0)
  for(const cc of [120,123]){
    a(0x91,56,100); a(0x92,57,111); b(0xb0,64,127)
    a(0x82,57,30); a(0xb2,cc,0)
    assert.equal(p.current().note,56)
    a(0xb1,cc,0)
    assert.equal(p.held.size,0)
  }
})

test('A partly lifted pad changes the attack without changing the sustained air',()=>{
  const open=windGesture([960,0,269,1,.51],.5,0)
  const shaded=windGesture([960,0,269,.315,.51],.5,0)
  assert.equal(shaded.pressure,open.pressure)
  assert.ok(shaded.push>0&&shaded.push<open.push)
  assert.equal(windGesture([960,0,269,.315,.51],.69,0).push,0)
})

test('A separate breath controller speaks across channels without bending the keyboard',()=>{
  const p=player(),keyboard=p.port('keys'),box=p.port('breath')
  keyboard(0x93,57,98)
  box(0xbb,2,84);box(0xbb,34,29);box(0xeb,0,96)
  assert.equal(p.expression().breath,(84*128+29)/16383)
  assert.equal(p.expression().bend,0)
  box(0xbb,64,127);keyboard(0x83,57,44)
  assert.equal(p.current().note,57)
  box.reset()
  assert.equal(p.held.size,0)
})

test('Panic on a zone manager clears its sounding members and resumes another input',()=>{
  const p=player(),a=p.port('MPE'),b=p.port('keys')
  b(0x90,52,88)
  a(0x91,64,75);a(0x92,67,82)
  a(0xb0,64,127);a(0x81,64,0)
  assert.equal(p.held.size,3)
  a(0xb0,120,0)
  assert.equal(p.held.size,1)
  assert.equal(p.current().note,52)
})

test('Controller pairs act on the breath, lips, tongue and partly raised pad',()=>{
  const p=player(), a=p.port('keys'), b=p.port('breath')
  const pose=[960,.018,225,.301,.5], goal=()=>windGesture(pose,.5,0,p.expression())
  a(0x90,58,1)
  const gentle=goal()
  a(0x90,58,127)
  assert.ok(goal().tongue>gentle.tongue&&goal().pressure>gentle.pressure)
  assert.ok(goal().gap>gentle.gap&&goal().shade>gentle.shade)
  b(0xb0,2,80); b(0xb0,34,55); b(0xb0,11,99); b(0xb0,43,18)
  a(0xb0,1,64); a(0xb0,33,127)
  assert.equal(p.expression().breath,(80*128+55)/16383)
  assert.equal(p.expression().expression,(99*128+18)/16383)
  assert.equal(goal().modulation,(64*128+127)/16383)
  const normal=goal()
  a(0xb0,67,127)
  assert.ok(goal().pressure<normal.pressure)
  a(0xe0,127,127); a(0xb0,74,127)
  assert.ok(goal().lip>normal.lip&&goal().shade>normal.shade&&goal().gap>normal.gap)
  assert.equal(goal().mask,960)
  b(0xb0,2,0)
  assert.equal(goal().pressure,0)
  b.reset()
  assert.ok(goal().pressure>0)
  a(0xb0,11,0)
  assert.equal(goal().pressure,0)
})
