// Offline control tests. whistle-playable.mjs exercises the real browser graph.
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {centre,observe,ratio,specimen} from "../src/tin-whistle/concert.ts";
import {instrument,fullScalePa} from "../src/tin-whistle/take.ts";
import {pitch} from "../src/tin-whistle/observatory.ts";
import {assembly,inventory,loadWall} from "../tools/whistle-wall.mjs";

const read=path=>readFileSync(new URL(path,import.meta.url));
const source=read("../src/tin-whistle/playable.worklet.js").toString();
const module=new WebAssembly.Module(read("../src/tin-whistle/aeroacoustic.wasm"));
const template=read("../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim").toString();
const tones=["D5","E5","F♯5","G5","A5","B5","C♯6","D6","E6","F♯6","G6","A6","B6"];
const steps=[0,2,4,5,7,9,11,12,14,16,17,19,21];

function player(body,gold){
  const text=specimen(template,body==="clare"?1:ratio,true);
  const {geometry}=instrument(module,text,"breath");
  const wall=assembly(geometry,inventory(text,geometry),gold);
  const near=observe(loadWall(text,wall.area,body==="cool"),centre);
  const {keys,edge,turbulence}=instrument(module,near,"breath");
  const packets=[];
  // Supply the host interface only. Use the production device and processor.
  let Player;
  runInNewContext(source,{
    sampleRate:48000,
    AudioWorkletProcessor:class {
      port={postMessage:packet=>packets.push(packet.slice())};
    },
    registerProcessor:(name,processor)=>{
      assert.equal(name,"whistle-player");
      Player=processor;
    }
  });
  const p=new Player({processorOptions:{module,card:new TextEncoder().encode(near),
    edge,turbulence,fullScale:fullScalePa}});
  const send=(type,name)=>p.port.onmessage({data:{type,index:keys.findIndex(k=>k.name===name)}});
  function run(blocks){
    const pcm=new Float32Array(128*blocks);
    for(let i=0;i<blocks;i++){
      const block=pcm.subarray(i*128,(i+1)*128);
      assert.equal(p.process([],[[block]]),true);
    }
    return pcm;
  }
  return {packets,send,run};
}

test("all 78 detached attacks speak in register at default effort",()=>{
  for(const body of ["clare","concert","cool"])for(const gold of [false,true]){
    const {send,run,packets}=player(body,gold);
    for(const [i,note] of tones.entries()){
      send("on",note);
      const pcm=run(80);
      const nominal=440*2**((5+steps[i])/12)/(body==="clare"?1:ratio);
      for(const at of [3200,8000]){
        const hz=pitch(pcm,at);
        assert.ok(Math.abs(hz/nominal-1)<.06,[body,gold,note,at,hz].join(" "));
      }
      send("off");run(65);
      packets.length=0;
    }
  }
});

test("one-quantum tap produces raw live pressure, rings down and goes idle",()=>{
  const {send,run,packets}=player("clare",false);
  assert.ok(run(4).every(v=>v===0));
  send("on","B6");send("off");
  const pcm=run(280);
  assert.ok(pitch(pcm,3200)>1850);
  assert.equal(packets.length,35);
  for(const [j,packet] of packets.entries()){
    assert.equal(packet.length,1190);
    for(let i=0;i<1024;i++)
      assert.equal(pcm[1024*j+i],Math.fround(packet[i]/fullScalePa));
    if(j<34)assert.equal(packet[1024+164],packet[1016]);
  }
  assert.ok(run(8).every(v=>v===0));
  assert.equal(packets.length,35);
});
