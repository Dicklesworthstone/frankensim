import {readFileSync,readdirSync} from "node:fs";
import {join} from "node:path";
import {test} from "node:test";
import {runInNewContext} from "node:vm";
import assert from "node:assert/strict";
import {fingers,place,study,supports} from "../src/viola/fingers.ts";

test("string choice follows a held stop and a borrowed bow returns to the bent note",()=>{
  assert(supports(48)&&supports(87)&&!supports(47)&&!supports(88));
  assert.deepEqual(place(48,-1),{string:0,stop:0});
  assert.deepEqual(place(72,2),{string:2,stop:10});
  assert.deepEqual(place(90,1),{string:3,stop:18});
  const calls=[],hand=fingers(m=>calls.push(m),controller=>({controller}));
  hand.press("midi/1",place(60));
  hand.press("touch/1",place(77));
  hand.bend("midi/1",place(65));
  assert.equal(calls.length,2);
  hand.lift("touch/1");
  assert.deepEqual(calls[2],{type:"note",string:2,stop:3,effort:1,solo:true,bow:{controller:true},
    interrupted:false,restore:true});
  hand.lift("midi/1",true);
  assert.equal(calls[3].interrupted,true);
  assert.equal(calls[3].effort,0);
});
test("a gap within an audio block survives scheduling on the audio clock",()=>{
  const {notes}=study([[200,323,1,1],[325,568,1,2]],7);
  assert.deepEqual(notes.map(n=>[n.frames,n.midi]),[[5904,56],[96,0],[11664,57]]);
});
const site=process.env.VIOLA_SITE;
test("a real worklet block rings at the open D period in the bridge force", {
  skip:site?false:"VIOLA_SITE points to a built site with viola/play/"
},()=>{
  const file=(dir,re)=>{
    const at=join(site,"viola",dir);
    const match=readdirSync(at).filter(s=>re.test(s));
    assert.equal(match.length,1);
    return readFileSync(join(at,match[0]));
  };
  let Worklet;
  runInNewContext(String(file("assets",/^violin\.worklet-.*\.js$/)),{
    registerProcessor:(_,p)=>Worklet=p,sampleRate:48000,AudioWorkletProcessor:class{port={postMessage(){}}}
  });
  const data=JSON.parse(file("",/^desk-.*\.json$/));
  const module=new WebAssembly.Module(file("",/^spans-.*\.wasm$/));
  const card=file("",/^ports-.*\.bin$/).subarray(0,data.cardBytes);
  const player=new Worklet({processorOptions:{...data,module,card}});
  const outputs=Array.from({length:8},()=>[new Float32Array(128)]);
  player.port.onmessage({data:{type:"controls",level:.47,vibrato:0,pressure:1}});
  player.port.onmessage({data:{type:"note",solo:true,string:2,stop:0,effort:1}});
  const x=new Float32Array(128*224);
  for(let i=0;i<x.length;i+=128){
    assert(player.process([],outputs));
    x.set(outputs[2][0],i);
  }
  // Search all lags from E4 to C4. No oscillator or frequency command
  // enters the runtime, only the coefficients and the choice of wire.
  let low=Infinity,period;
  for(let j=145;j<=183;j++){
    let d=0;
    for(let k=9600;k<x.length;k++)d+=(x[k]-x[k-j])**2;
    if(d<low){low=d;period=j}
  }
  assert(x.some(y=>Math.abs(y)>.01));
  assert(Math.abs(48000/period-442*2**(-7/12))<3);
});
