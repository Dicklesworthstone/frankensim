// BASS_PLAY_SITE=... node --test tests/double-bass-live.test.mjs
import assert from "node:assert/strict";
import {test} from "node:test";
import {readFileSync} from "node:fs";
import {resolve} from "node:path";
import vm from "node:vm";
import {plan,decision,tuning} from "../src/doubleBassFingering.ts";
import {decodeMidiExpression} from "../src/live/midiInput.ts";
import {monophonicMidi} from "../src/live/monophonicMidi.ts";

const kit={kind:1,pairs:true,glide:false,rate:8,bow:.174,weight:1,station:.091,vibrato:.38,hz:5.5};
function play(){
  const held=new Map(),events=[];
  let prev;
  const port=monophonicMidi(held,{
    available:()=>true,supports:n=>n>=28&&n<=83,outside:()=>{},
    changed(_a,v,c,time,press){
      const p=plan(held,kit,prev);
      if(p||prev)events.push({...decision(p,prev,kit,press,v,!!c),at:time});
      prev=p;
    }
  })("desk","Manual");
  return {events,send:(frame,...bytes)=>port.accept(decodeMidiExpression(bytes),frame)};
}

test("one feasible sounding length for each key, two only within reach",()=>{
  for(let note=28;note<=83;note++){
    const p=plan(new Map([["a",{note}]]),kit);
    const [[lane,fret]]=p.strings;
    assert.equal(fret+tuning[lane],note);
    assert(fret>=0&&fret<=38);
    assert(p.station>=.014&&p.station<=.102*2**(-fret/24));
    assert(1.06*2**(-fret/12)-p.station>=.091-1e-12);
  }
  const {send,events}=play();
  send(0,0x90,27,100);
  assert.equal(events.length,0);
  send(0,0x90,28,100);send(0,0x90,35,64);
  assert.equal(events.at(-1).mask,3);
  send(0,0x90,83,64);
  assert.equal(events.at(-1).mask,8);
});

test("a bend below A uses E, continuously varying controls keep the stroke",()=>{
  const {send,events}=play();
  send(0,0x90,45,64);
  send(465,0xe0,0,0);
  assert.equal(events.at(-1).strings[0][0],2);
  assert.equal(events.at(-1).strings[0][1],3);
  send(3210,0xe0,0,32);
  assert(events.at(-1).slide);
  send(3407,0xa0,45,115);
  assert(events.at(-1).strings[0][2]>1);
  send(3507,0xb0,74,127);
  assert(events.at(-1).station>=.014&&events.at(-1).station<.016);
  send(3510,0xb0,74,0);
  const a=events.at(-1);
  assert(Math.abs(a.station-.102*2**(-a.strings[0][1]/24))<1e-12);
  send(4406,0xb0,11,0);
  assert(events.at(-1).control&&events.at(-1).draw[0]===0);
  send(4411,0x80,45,0);
  assert.equal(events.at(-1).release,1440);
});

const root=process.env.BASS_PLAY_SITE;
const packaged=(name,fn)=>test(name,{skip:root?false:"Set BASS_PLAY_SITE for a built site"},fn);
function load(name){
  const file=f=>readFileSync(resolve(root,"double-bass",f));
  const page=file("play/index.html").toString();
  const js=file(page.match(/assets\/double-bass-play-[\w-]+\.js/)[0]).toString();
  const get=prefix=>file(js.match(new RegExp(prefix+"[a-f0-9]{20}\\.\\w+"))[0]);
  const source=file("assets/"+js.match(/doubleBassLive\.worklet-[\w-]+\.js/)[0]);
  const module=new WebAssembly.Module(get("sliding-spans-"));
  const settings=JSON.parse(get(name+"-setup-"));
  const card=get(name+"-model-");
  let Desk;
  class Base{
    port={postMessage:packet=>{
      if(packet instanceof Float32Array)this.port.onmessage({data:packet});
      if(packet==="fault")throw Error("failed step");
    }};
  }
  const clock=vm.createContext({sampleRate:48000,currentFrame:0,WebAssembly,Float32Array,
    AudioWorkletProcessor:Base,registerProcessor:(id,w)=>{if(id==="tensioned-spans")Desk=w;}});
  vm.runInContext(source.toString(),clock);
  return (events,n,blocks,damp=false)=>{
    clock.currentFrame=0;
    const unit=new Desk({processorOptions:{...settings,module,card,damp}});
    for(const data of events)unit.port.onmessage({data:structuredClone(data)});
    const raw=new Float32Array(n*8);
    let k=0;
    while(clock.currentFrame<n){
      const m=Math.min(n-clock.currentFrame,blocks[k++%blocks.length]);
      const outputs=Array.from({length:8},()=>[new Float32Array(m)]);
      assert(unit.process([],outputs));
      outputs.forEach(([a],i)=>raw.set(a,n*i+clock.currentFrame));
      clock.currentFrame+=m;
    }
    assert(raw.every(Number.isFinite));
    return raw;
  };
}

packaged("a rapid pair of strokes survives irregular callbacks and a control during release",()=>{
  const {send,events}=play();
  send(0,0x90,45,90);send(510,0x80,45,60);
  send(1529,0x90,45,88);send(2301,0x80,45,60);
  send(2557,0xb0,1,87);
  const render=load("wood"),n=24000;
  const a=render(events,n,[128]),b=render(events,n,[0,1,83,128,191,512]);
  assert(Buffer.from(a.buffer).equals(Buffer.from(b.buffer)));
  const single=render(events.slice(0,2),n,[128]);
  const active=(x,y)=>x.some((v,i)=>Math.abs(v-y[i])>.05);
  assert(active(a.subarray(3*n,4*n),single.subarray(3*n,4*n)));
});

packaged("a bend of the returning note cannot swallow the grace note",()=>{
  const {send,events}=play();
  send(0,0x90,28,80);
  send(11000,0x91,57,96);
  send(11300,0x81,57,113);
  send(11410,0xe0,127,127);
  assert(events[2].restore&&events[3].slide);
  const render=load("wood"),n=54000;
  const a=render(events,n,[128]),b=render(events.slice(0,3),n,[128]);
  // The wheel acts after the upper contact has spoken and released.
  assert(a.every((v,i)=>i%n>=14500||v===b[i]));
  assert(a.some((v,i)=>i%n>21000&&Math.abs(v-b[i])>.01));
});

packaged("two independent E pulls agree up to the touch, then diverge",()=>{
  const render=load("wood"),n=48000;
  const a=render([{type:"test",at:0}],n,[128]);
  const b=render([{type:"test",at:0}],n,[128],true);
  assert(a.some(x=>Math.abs(x)>.01));
  assert(a.every((v,i)=>i%n>=.51*n||v===b[i]));
  assert(a.some((v,i)=>Math.abs(v-b[i])>.01));
});

packaged("the actual gold card steps every action of the opening",()=>{
  const render=load("gold");
  const a=render([{type:"call",at:0}],240128,[128]);
  assert(a.some(x=>Math.abs(x)>.01));
});
