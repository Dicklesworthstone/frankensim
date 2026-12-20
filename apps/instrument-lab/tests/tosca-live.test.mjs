import {readFileSync} from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";
import {instrument,probes} from "../src/clarinet/toscaLive.worklet.js";
import {warm, seats, support, score, width, rate} from "../tools/tosca.mjs";

const wasm=new WebAssembly.Module(readFileSync(process.env.TOSCA_PLAYER_WASM??new URL("../src/clarinet/wind-grip.wasm",import.meta.url)));
const notes=Array.from(seats.keys(),k=>score.find(n=>n.concert===k)).concat(
  JSON.parse(readFileSync(new URL("../src/clarinet/toscaKeys.json",import.meta.url),"utf8")));
const make=()=>instrument({wasm,flags:warm,notes,seats:Object.fromEntries(seats),support});
const page=new Float32Array(512+probes);
const hz=[370,392,440,466,494,554,587,659,698,740,784,880];

// G2. Search across registers, including the very first part of the sound.
// No score data or frequencies are passed to the engine.
function strongest(x){
  let best=0,peak=0;
  for(let f=140;f<=980;f+=4){
    const c=2*Math.cos(2*Math.PI*f/rate);
    let a=0,b=0;
    for(let i=0;i<x.length;i++){
      const t=x[i]*(1-Math.cos(2*Math.PI*i/x.length))+c*a-b;
      b=a;a=t;
    }
    const power=a*a+b*b-c*a*b;
    if(power>peak){peak=power;best=f;}
  }
  return best;
}
test("G2 · each live fingering speaks from rest and through a connected scale",()=>{
  for(const slur of [false,true]){
    let voice=make();
    for(const [note,target] of hz.entries()){
      if(!slur)voice=make();
      voice.play({note,breath:2400});
      const samples=new Float32Array(512*30);
      for(let i=0;i<samples.length;i+=512){
        assert.equal(voice.render(page.buffer),false);
        samples.set(page.subarray(0,512),i);
      }
      assert.ok(samples.every(s=>Math.abs(s)<1));
      for(const x of [samples.subarray(1300,5000),samples.subarray(5300)]){
        const measured=strongest(x);
        assert.ok(Math.abs(measured-target)<10,notes[note].concert+" sounded at "+measured);
      }
    }
    voice.play({note:-1});
    let count=0;
    while(voice.active() && count++<50)voice.render(page.buffer);
    assert.ok(!voice.active());
    assert.ok(page.subarray(0,512).every(x=>Math.abs(x)<1e-5));
  }
});

test("G2 · D3 to B♭5 and register jumps through the live two-mic path",()=>{
  const voice=make(),room=voice.room();
  assert.ok(room.length>2*rate/10 && room.every(Number.isFinite));
  assert.notDeepEqual(room.subarray(0,room.length/2),room.subarray(room.length/2));
  const block=new Float32Array(2*256+probes),audio=new Float32Array(256*36);
  const pitches="C C# D D# E F F# G G# A A# B".split(" ");
  for(const midi of [...Array.from({length:33},(_,i)=>50+i),57,79,59,73,62,73,69,81,50]){
    const concert=pitches[midi%12]+(Math.floor(midi/12)-1);
    const note=notes.findIndex(n=>n.concert===concert);
    assert.ok(note>=0,concert);
    voice.play({note,breath:3000});
    for(let i=0;i<audio.length;i+=256){
      assert.equal(voice.render(block.buffer,256,true),false);
      audio.set(block.subarray(0,256),i);
    }
    assert.ok(block.every(Number.isFinite));
    assert.ok(block.subarray(256,512).some(s=>s!==0));
    const hz=strongest(audio.subarray(4800));
    assert.ok(Math.abs(hz-440*2**((midi-69)/12))<12,concert+" sounded at "+hz);
  }
});

test("G3 · a quick tap speaks and buffered and direct synthesis are sample-identical",()=>{
  const a=make(),b=make(),chunk=new Float32Array(256+probes),stereo=new Float32Array(1024+probes);
  for(const voice of [a,b]){
    voice.play({note:0,breath:2400});
    voice.play({note:-1});
  }
  let peak=0;
  for(let k=0;k<52 && a.active();k++){
    a.render(stereo.buffer,512,true);
    for(let i=0;i<512;i+=128){
      b.render(chunk,128,true,i===384);
      assert.deepEqual(stereo.subarray(i,i+128),chunk.subarray(0,128));
      assert.deepEqual(stereo.subarray(512+i,640+i),chunk.subarray(128,256));
    }
    assert.deepEqual(stereo.subarray(1024),chunk.subarray(256));
    for(const value of stereo.subarray(0,512))peak=Math.max(peak,Math.abs(value));
  }
  assert.ok(peak>.005 && !a.active() && !b.active());
});
