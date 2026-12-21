// Offline control tests. whistle-playable.mjs exercises the real browser graph.
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {centre,observe,ratio,specimen} from "../src/tin-whistle/concert.ts";
import {instrument,fullScalePa,columns} from "../src/tin-whistle/take.ts";
import {pitch} from "../src/tin-whistle/observatory.ts";
import {assembly,inventory,loadWall} from "../tools/whistle-wall.mjs";
import {deviceBytes} from "../tools/whistle-microscope.mjs";
import {controller,fingering} from "../src/tin-whistle/controller.ts";
import {decodeMidiExpression} from "../src/live/midiInput.ts";
import {anatomy} from "../src/windAnatomy.ts";
import {Vector3} from "three";
import adult from "../../../data/anatomy/human/airway.json" with {type:"json"};

const read=path=>readFileSync(new URL(path,import.meta.url));
const source=read("../src/tin-whistle/playable.worklet.js").toString();
const raw=read("../src/tin-whistle/aeroacoustic.wasm");
const legacy=new WebAssembly.Module(raw);
const physical=new WebAssembly.Module(deviceBytes(raw,read("../src/windContact.wasm")));
const template=read("../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim").toString();
const tones=["D5","E5","F♯5","G5","A5","B5","C♯6","D6","E6","F♯6","G6","A6","B6"];
const steps=[0,2,4,5,7,9,11,12,14,16,17,19,21];

test("G5 · inspect a running supply from a checkpoint without changing the pressure or feedback",()=>{
  const module=new WebAssembly.Module(deviceBytes(raw,read("../src/windContact.wasm"),true));
  const live=instrument(physical,template,"breath");
  const rows=new Float32Array(128*columns);
  let frames=0;
  const detailed=instrument(module,template,"breath",(i,row)=>{
    assert.equal(i,frames++);
    rows.set(row,i*columns);
  });
  const commands=live.keys.map(({mask,pressurePa})=>({mask,pa:pressurePa,tongue:0}));
  for(let k=0;k<64;k++)live.step(commands[0]);
  detailed.restore(live.snapshot());
  let peak=0;
  for(let k=0;k<96;k++){
    const command=commands[Math.floor(k/32)];
    const packet=live.step(command);
    frames=0;
    const observed=detailed.step(command);
    assert.equal(frames,128);
    assert.deepEqual(observed.subarray(0,128),packet.subarray(0,128));
    assert.deepEqual(detailed.body.pose,live.body.pose);
    for(let j=0;j<128;j++){
      assert.equal(rows[j*columns+columns-2],packet[j]);
      peak=Math.max(peak,Math.abs(packet[j]));
      if(j%8===0){
        const at=128+j/8*columns;
        assert.deepEqual(rows.subarray(j*columns,(j+1)*columns),packet.subarray(at,at+columns));
      }
    }
  }
  assert.ok(peak>0);
});

function player(body,gold,module=physical){
  const text=specimen(template,body==="clare"?1:ratio,true);
  const {geometry}=instrument(module,text,"breath");
  const wall=assembly(geometry,inventory(text,geometry),gold);
  const near=observe(loadWall(text,wall.area,body==="cool",wall),centre);
  const {keys,edge,turbulence,body:boundary}=instrument(module,near,"breath");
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
    edge,turbulence,fullScale:fullScalePa,body:boundary?.options}});
  const send=(type,name,extra)=>p.port.onmessage({data:{type,index:keys.findIndex(k=>k.name===name),...extra}});
  function run(blocks){
    const pcm=new Float32Array(128*blocks);
    for(let i=0;i<blocks;i++){
      const block=pcm.subarray(i*128,(i+1)*128);
      assert.equal(p.process([],[[block]]),true);
    }
    return pcm;
  }
  return {packets,send,run,geometry,rig:boundary?.rig};
}

for(const module of [physical,legacy])test((module===physical?"Contact":"Fixed")+" · all 78 detached attacks speak in register at default effort",()=>{
  for(const body of ["clare","concert","cool"])for(const gold of [false,true]){
    const {send,run,packets}=player(body,gold,module);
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

for(const module of [physical,legacy])test((module===physical?"Contact":"Fixed")+" · one-quantum tap produces raw live pressure, rings down and goes idle",()=>{
  const {send,run,packets}=player("clare",false,module);
  assert.ok(run(4).every(v=>v===0));
  send("on","B6");send("off");
  const pcm=run(280);
  assert.ok(pitch(pcm,3200)>1850);
  assert.equal(packets.length,35);
  for(const [j,packet] of packets.entries()){
    assert.equal(packet.length,module===physical?1334:1190);
    if(module===physical){
      const pose=packet.subarray(1190);
      assert.equal(pose[134],packet[1024]);
      assert.deepEqual(Array.from(pose.slice(138)),Array.from(packet.slice(1024+152,1024+158)));
    }
    for(let i=0;i<1024;i++)
      assert.equal(pcm[1024*j+i],Math.fround(packet[i]/fullScalePa));
    if(j<34)assert.equal(packet[1024+164],packet[1016]);
  }
  assert.ok(run(8).every(v=>v===0));
  assert.equal(packets.length,35);
});

test("G3 · refill, interrupted intake, slur, cut and tongue act on the same player",()=>{
  const {send,run,packets}=player("concert",false);
  const pose=()=>packets.at(-1).subarray(1190);
  const volume=()=>pose()[128]+pose()[129];
  send("inhale");run(64);
  assert.ok(volume()>4000&&pose()[96]>0&&pose()[84]>0&&pose()[134]===0);
  const full=volume();
  send("on","G5");run(112);
  assert.ok(volume()<full&&pose()[96]===0&&pose()[93]>0);
  assert.deepEqual([...pose().slice(138)],[1,1,1,0,0,0]);
  send("cut");run(8);
  assert.ok(pose()[141]>0);
  send("on","A5");run(32);
  assert.deepEqual([...pose().slice(138)],[1,1,1,1,0,0]);
  send("tongue");run(8);
  assert.ok(pose()[83]<100);
  run(48);assert.ok(pose()[83]>109);
  send("off");run(530);assert.ok(run(8).every(x=>x===0));
});

test("G3 · a breath requested during the tap is kept, a full chest never restarts a draw",()=>{
  const {send,run,packets}=player("concert",false);
  const poses=()=>packets.map(b=>b.subarray(1190));
  send("on","D5");send("off");send("inhale");run(280);
  assert.ok(poses().some(p=>p[96]>0));
  for(let i=0;i<3;i++){send("inhale");run(250);}
  const last=poses().at(-1);
  assert.ok(last[128]+last[129]>=4750);
  packets.length=0;
  send("inhale");run(250);
  assert.ok(poses().every(p=>p[96]<1));
});

test("G1 · each lung encloses the solver volume plus its residual share throughout a breath",()=>{
  const {send,run,packets,geometry,rig}=player("clare",false);
  const model=anatomy(geometry,rig);
  send("inhale");run(128);send("on","A6");run(1040);
  for(const packet of [packets[0],packets[15],packets.at(-1)]){
    const pose=packet.subarray(1190);
    model.pose({rig,pose,region:"chest",hole:4,labels:false});
    for(const [i,name] of ["Left lung","Right lung"].entries()){
      // Sum signed tetrahedra independently of the surface projection.
      const {attributes:{position},index}=model.root.getObjectByName(name).geometry;
      const a=new Vector3(),b=new Vector3(),c=new Vector3();
      let volume=0;
      for(let j=0;j<index.count;j+=3){
        a.fromBufferAttribute(position,index.getX(j));
        b.fromBufferAttribute(position,index.getX(j+1));
        c.fromBufferAttribute(position,index.getX(j+2));
        volume+=a.dot(b.cross(c))/6000;
      }
      const fraction=i===0?adult.left_fraction:1-adult.left_fraction;
      assert.ok(Math.abs(Math.abs(volume)-pose[128+i]-adult.residual_m3*1e6*fraction)<.01,name);
    }
  }
});

test("G3 · MIDI maps both keyboards and zones to effort, pads and release on a single air column",()=>{
  for(const eb of [false,true])for(const octave of [0,-24])
    assert.deepEqual(steps.map(s=>fingering(74+s+octave+Number(eb),eb)),tones);
  const {send,run,packets}=player("clare",false);
  const pose=()=>packets.at(-1).subarray(1190);
  let current,air=1;
  const midi=controller("test",false,{
    press(id,note,velocity,effort){current=effort;send("on",note,{velocity});},
    release(id,velocity){current=undefined;send("off",undefined,{velocity});},
    update(){if(current)send("breath",undefined,{value:air*current()});},
    breath(value){air=value??1;},cut(){send("cut");}
  });
  const feed=(...bytes)=>bytes.forEach(b=>midi.accept(decodeMidiExpression(b),0));
  feed([0x91,75,100]);assert.equal(current,undefined);
  feed([0x91,79,64]);run(80);
  const original=current();
  assert.deepEqual([...pose().slice(138)],[1,1,1,0,0,0]);
  feed([0xa1,80,127]);
  assert.equal(current(),original);
  const pressure=pose()[134];
  feed([0xd1,80],[0xe1,32,66],[0xb1,74,94]);run(40);
  assert.ok(pose()[134]>pressure);
  feed([0xb0,1,127]);run(8);assert.ok(pose()[141]>0);
  feed([0xb0,64,127],[0x81,79,96],[0xb0,2,68],[0xb0,34,82]);run(64);
  assert.equal(air,(68*128+82)/16383);
  assert.ok(pose()[134]>40&&pose()[134]<pressure*.7);
  feed([0xb0,64,0]);run(144);assert.equal(current,undefined);
  assert.ok(pose()[134]<1);
  feed([0xbf,101,0],[0xbf,100,6],[0xbf,6,7],[0x9e,50,120],[0xbf,66,127],[0x9e,50,0]);
  assert.ok(current);
  feed([0xbf,121,0]);assert.equal(current,undefined);
  feed([0x90,50,120],[0xb0,64,127],[0x90,50,0],[0xb0,123,0]);
  assert.equal(current,undefined);
  feed([0x91,50,64]);midi.reset();assert.equal(current,undefined);
});
