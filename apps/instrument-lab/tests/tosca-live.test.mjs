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
  const chart=new WebAssembly.Instance(wasm,{}).exports;
  assert.ok(chart.wind_init(warm,.5));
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
    // All 24 mechanisms must actually reach the requested fingering.
    const {index,vent}=notes[note];
    const mask=chart.wind_fingering(index)|(vent?1<<(vent-1):0);
    for(let i=0;i<24;i++)assert.ok(Math.abs(block[512+166+i]-((mask>>i)&1))<1e-5,
      concert+" did not seat or lift hole "+(i+1));
    const hz=strongest(audio.subarray(4800));
    assert.ok(Math.abs(hz-440*2**((midi-69)/12))<12,concert+" sounded at "+hz);
  }
});

test("G3 · thumb rolls, compression and loss of seal under reduced effort",()=>{
  const voice=make(),frame=new Float32Array(128+probes);
  const row=frame.subarray(128),hand=row.subarray(width);
  const play=n=>{for(let i=0;i<n;i++)voice.render(frame,128);};
  voice.play({note:2,breath:2400}); // A4, all closed except the register vent
  play(1);
  assert.equal(hand[1],0);
  assert.equal(row[183],1);
  play(2);
  assert.ok(row[183]>0 && row[183]<1 && row[189]>0 && row[189]<1);
  assert.notEqual(row[183],row[166]);
  play(25);
  assert.equal(row[183],0);
  assert.equal(row[189],1);
  assert.ok(hand[9*12+1]>0 && hand[1]>.3 && hand[1]<2);
  assert.ok(hand[2]>hand[1] && hand[6]>0 && hand[7]>hand[6]);
  assert.ok(Math.abs(hand[0]-hand[6]-hand[7])<1e-6);
  assert.ok(row[422]>0 && row[423]>.0004 && row[423]<.00065);
  voice.play({grip:0});
  play(30);
  assert.equal(hand[1],0);
  assert.equal(hand[7],0);
  assert.ok(row[183]>0 && row[166]===1 && row[189]===0);
  voice.play({grip:.75});
  play(30);
  assert.ok(row[183]===0 && row[166]===0 && row[189]===1);
  const normal=row[422];
  voice.play({lipTrim:30});
  play(43);
  assert.ok(row[423]>.00047 && row[422]<normal);
  voice.play({lipTrim:-30});
  play(43);
  assert.ok(row[423]<.00043 && row[422]>normal);
  assert.ok(row[183]===0 && row[166]===0 && row[189]===1);
});

test("G3 · one little finger must unload and cross before pressing its next paddle",()=>{
  const voice=make(),frame=new Float32Array(128+probes);
  const little=frame.subarray(128+width+8*12);
  let previous=1;
  for(const [concert,id] of [["D3",1],["E3",2],["F#3",4],["D3",1]]){
    voice.play({note:notes.findIndex(n=>n.concert===concert),breath:2400});
    let crossed=false;
    for(let i=0;i<16;i++){
      voice.render(frame,128);
      if(little[10]>0 && little[10]<1){
        assert.equal(little[9],previous);
        assert.equal(little[8],id);
        assert.equal(little[1],0);
        crossed=true;
      }
    }
    assert.equal(crossed,previous!==id);
    assert.ok(little[8]===id && little[10]===1 && little[1]>0);
    previous=id;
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
