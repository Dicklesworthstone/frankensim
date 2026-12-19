import {readFileSync} from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";
import {instrument} from "../src/clarinet/toscaLive.worklet.js";
import {warm, seats, support, score, width, rate} from "../tools/tosca.mjs";

const wasm=new WebAssembly.Module(readFileSync(new URL("../src/clarinet/wind.wasm",import.meta.url)));
const notes=Array.from(seats.keys(),k=>score.find(n=>n.concert===k));
const make=()=>instrument({wasm,flags:warm,notes,seats:Object.fromEntries(seats),support});
const page=new Float32Array(512+width);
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
