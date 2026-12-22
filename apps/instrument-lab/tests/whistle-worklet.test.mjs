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
import {controller,fingering,gesture} from "../src/tin-whistle/controller.ts";
import {liveGrip,liveCard} from "../src/tin-whistle/liveFingers.ts";
import {decodeMidiExpression} from "../src/live/midiInput.ts";
import {anatomy} from "../src/windAnatomy.ts";
import {Vector3} from "three";
import adult from "../../../data/anatomy/human/airway.json" with {type:"json"};

const read=path=>readFileSync(new URL(path,import.meta.url));
const source=read("../src/tin-whistle/playable.worklet.js").toString();
const raw=read("../src/tin-whistle/aeroacoustic.wasm");
const legacy=new WebAssembly.Module(raw);
const physical=new WebAssembly.Module(deviceBytes(raw,read("../src/windContact.wasm")));
const live=new WebAssembly.Module(read("../src/coveredDuct.wasm"));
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

function player(body,gold,module=physical,history=false){
  const text=specimen(template,body==="clare"?1:ratio,true);
  const {geometry}=instrument(module,text,"breath");
  const wall=assembly(geometry,inventory(text,geometry),gold);
  const card=observe(loadWall(text,wall.area,body==="cool",wall),centre);
  const near=module===live?liveCard(card):card;
  const {keys,edge,turbulence,body:boundary}=instrument(module,near,"breath");
  const packets=[];
  // Supply the host interface only. Use the production device and processor.
  let Player;
  runInNewContext(source,{
    sampleRate:48000,
    AudioWorkletProcessor:class {
      port={postMessage:packet=>packets.push(new Float32Array(packet))};
    },
    registerProcessor:(name,processor)=>{
      assert.equal(name,"whistle-player");
      Player=processor;
    }
  });
  const p=new Player({processorOptions:{module,card:new TextEncoder().encode(near),
    edge,turbulence,fullScale:fullScalePa,body:boundary?.options,history}});
  const send=(type,name,extra)=>{
    const index=keys.findIndex(k=>k.name===name);
    const grip=module===live&&index>=0?liveGrip(keys,index,extra?.roll??0,extra?.value??1,extra?.velocity):{};
    p.port.onmessage({data:{type,index,...extra,...grip}});
  };
  function run(blocks,sizes=[128]){
    const pcm=new Float32Array(128*blocks);
    for(let i=0,at=0;at<pcm.length;i++){
      const block=pcm.subarray(at,at+sizes[i%sizes.length]);
      assert.equal(p.process([],[[block]]),true);
      at+=block.length;
    }
    return pcm;
  }
  return {packets,send,run,geometry,rig:boundary?.rig};
}

test("G5 · off-grid tongue and pad strokes survive split callbacks in the sound and 6 kHz history",()=>{
  function play(sizes){
    const {send,run,packets}=player("concert",false,live,true);
    send("on","G5",{frame:177});
    send("roll",undefined,{frame:7219});
    send("tongue",undefined,{frame:4099});
    send("off",undefined,{frame:14603});
    const pcm=run(152,sizes);
    // The first quantum was idle. The history samples the first frame
    // of each group of eight and records the corresponding peak in Pa.
    assert.equal(packets[0][1335],16);
    const history=packets.flatMap(p=>Array.from({length:p[1334]},(_,i)=>p.subarray(1336+i*11,1347+i*11)));
    const after=(frame,n)=>history.slice(Math.ceil((frame-128)/8),Math.ceil((frame-128)/8)+n);
    assert.ok(after(4099,220).some(row=>row[9]>0));
    assert.ok(after(7219,190).some(row=>row[4]>.5));
    assert.ok(after(7219+36*128,190).some(row=>row[5]<.5));
    history.forEach((row,j)=>{
      const i=8*(j%128),packet=packets[Math.floor(j/128)];
      assert.equal(row[8],Math.max(...packet.subarray(i,i+8).map(Math.abs)));
    });
    return {pcm,packets};
  }
  assert.deepEqual(play([83,0,1,7,145,128,261]),play([128]));
});

test("G3 · continuous chromatic run, wide slurs and fractional cover at the player and bore",()=>{
  const {send,run,packets}=player("clare",false,live);
  for(const i of [...Array.from({length:25},(_,i)=>i),14,0,5,22,12,23,2]){
    const name=fingering(74+i,false);
    send("on",name);
    const pcm=run(80),hz=pitch(pcm,8000);
    assert.ok(Math.abs(hz/(440*2**((5+i)/12))-1)<.03,[name,hz].join(" "));
    const p=packets.at(-1),opening=[...p.slice(1190+138)];
    assert.deepEqual(opening,[...p.slice(1024+152,1024+158)]);
    if(name==="E♭5")assert.ok(opening[0]>.05&&opening[0]<.4);
  }
});

test("G3 · soft MIDI attacks keep the fork and top D speaking, firm attacks change the air and sound",()=>{
  for(const i of [0,10,16,24]){
    const name=fingering(74+i,false);
    const [soft,firm]=[1/127,1].map(velocity=>{
      const {send,run,packets}=player("clare",false,live);
      const {effort}=gesture({velocity,soft:0,expression:1,bend:0,timbre:0,pressure:0},name);
      send("on",name,{velocity,value:effort});
      const pcm=run(90);
      for(const ms of [96,165,211]){
        const hz=pitch(pcm,ms*48);
        assert.ok(Math.abs(hz/(440*2**((5+i)/12))-1)<.03,[name,velocity,ms,hz].join(" "));
      }
      const power=pcm.subarray(4800,10080).reduce((sum,x)=>sum+x*x,0);
      return {power,inlet:packets.at(-1)[1024]};
    });
    assert.ok(firm.inlet>soft.inlet&&firm.power>soft.power,name);
  }
});

test("G3 · quiet half-hole taps speak before the player lets go on a cold tube",()=>{
  for(const i of [1,6])for(const gold of [false,true]){
    const name=fingering(74+i,false),velocity=1/127;
    const {effort}=gesture({velocity,soft:0,expression:1,bend:0,timbre:0,pressure:0},name);
    const {send,run,packets}=player("cool",gold,live);
    send("on",name,{velocity,value:effort});
    send("off",undefined,{frame:128});
    const pcm=run(24),hz=pitch(pcm,54*48);
    const cents=1200*Math.log2(hz*ratio/440)-100*(5+i);
    assert.ok(Math.abs(cents)<100,[name,gold,hz,cents].join(" "));
    const hole=1190+138+(i===1?0:3);
    if(i===1)assert.ok(packets[0][hole]>packets[2][hole]);
    assert.ok(packets[2][hole]>0&&packets[2][hole]<.5);
  }
});

test("G3 · soft slurs change register without closing the tongue",()=>{
  for(const [body,from,to,attack] of [
    ["concert",4,21,"link"],["concert",2,14,undefined],
    ["clare",9,20,undefined],["clare",11,20,"link"],["cool",1,12,"link"],
    ["cool",19,8,"link"]
  ]){
    const {send,run,packets}=player(body,false,live,true);
    const play=i=>{
      const name=fingering(74+i,false),velocity=1/127;
      const {effort}=gesture({velocity,soft:0,expression:1,bend:0,timbre:0,pressure:0},name);
      send("on",name,{velocity,value:effort,attack});
    };
    play(from);
    run(76);
    packets.length=0;
    play(to);
    const pcm=run(72),target=440*2**((5+to)/12)/(body==="clare"?1:ratio);
    for(const ms of [65,96,165]){
      const hz=pitch(pcm,ms*48);
      // Allow the pitch shift of the unheated bore on a shaded descent.
      const bound=body==="cool"&&to===8?.05:.04;
      assert.ok(Math.abs(hz/target-1)<bound,[from,to,ms,hz].join(" "));
    }
    assert.ok(packets.length>0);
    for(const p of packets){
      for(let row=0;row<p[1334];row++)assert.equal(p[1336+11*row+9],0);
    }
  }
});

test("G3 · shading a vented D closes the index, a cut on a fork lifts the ring",()=>{
  const {send,run,packets}=player("clare",false,live);
  const apertures=()=>packets.at(-1).slice(1190+138);
  send("on","D6");run(80);
  assert.deepEqual([...apertures()],[0,0,0,0,0,1]);
  send("breath","D6",{roll:.5});
  const hz=pitch(run(80),8000);
  assert.ok(hz>1210&&hz<1310);
  assert.ok(apertures()[0]>0&&apertures()[0]<1&&apertures()[5]===0);
  for(const name of ["C6","D7"]){
    send("on",name);run(80);
    assert.equal(apertures()[3],0);
    send("cut");run(8);
    assert.ok(apertures()[3]>0);
    run(64);assert.equal(apertures()[3],0);
  }
});

test("G3 · a cran on either D lifts three different pads without touching the tongue or register vent",()=>{
  for(const [name,base] of [["D5",587.33],["D6",1174.66]]){
    const {send,run,packets}=player("clare",false,live,true);
    send("on",name);run(96);
    packets.length=0;
    send("roll",undefined,{frame:96*128+47});
    const pcm=run(104,[27,203,8,123]);
    const moves=[];
    let previous=0;
    for(const p of packets)for(let k=0;k<p[1334];k++){
      const row=p.subarray(1336+11*k,1347+11*k);
      assert.ok(row[1]>109&&row[9]===0);
      assert.equal(row[2],Number(name==="D6"));
      assert.equal(row[3]+row[4],0);
      const bit=4*(row[5]>.8)+2*(row[6]>.8)+(row[7]>.8);
      if(previous!==bit)moves.push(bit);
      previous=bit;
    }
    assert.deepEqual(moves,[4,0,2,0,1,0]);
    assert.ok(Math.abs(1200*Math.log2(pitch(pcm,11000)/base))<60);
    // Change keys before the last cut. Its R3 must not open on a
    // subsequent note from the same breath.
    send("roll");run(16);send("on","D5");run(64);
    assert.ok(packets.slice(-3).every(p=>p[1190+138]===0));
  }
});

test("G3 · vibrato moves the second open finger or pulses the breath without a tongue stroke",()=>{
  for(const [name,pad] of [["G5",1],["A5",2],["D5",-1],["C♯7",-1]]){
    const {send,run,packets}=player("clare",false,live,true);
    send("on",name);run(104);
    packets.length=0;
    send("breath",name,{frame:104*128+41,vibrato:1});
    const pcm=run(152,[33,121,9,207]);
    const rows=packets.flatMap(p=>Array.from({length:p[1334]},(_,k)=>p.subarray(1336+k*11,1347+k*11)));
    const opened=rows[0].slice(2,8);
    for(const row of rows){
      assert.ok(row[1]>109&&row[9]===0);
      for(let i=0;i<6;i++)if(i!==pad)assert.equal(row[7-i],opened[5-i]);
    }
    for(const cycle of [0,75]){
      const dip=cycle+35,rest=cycle+69;
      if(pad>=0){
        assert.ok(rows[dip*16][7-pad]<.25&&rows[rest*16][7-pad]>.98);
        assert.ok(pitch(pcm,128*dip)<pitch(pcm,128*rest)-3);
      }else{
        assert.ok(rows[dip*16][0]<.96*rows[rest*16][0]);
      }
    }
    send("breath",name,{vibrato:0});run(96);
    assert.deepEqual(packets.at(-1).slice(1190+138,1190+144),opened.reverse());
  }
});

test("G3 · a quiet top fork keeps its register after a short flick and a full strike",()=>{
  for(const [body,gold] of [["cool",false],["clare",true]]){
    const {send,run,packets}=player(body,gold,live,true);
    send("on","D7",{velocity:1/127,value:.94});run(96);
    packets.length=0;
    send("roll");
    const wave=run(120);
    const open=(p,i)=>Array.from({length:p[1334]},(_,j)=>p[1336+11*j+i+2]);
    const peak=Math.max(...packets.flatMap(p=>open(p,2)));
    assert.ok(peak>.2&&peak<.75);
    assert.equal(Math.min(...packets.flatMap(p=>open(p,0))),0);
    assert.ok(pitch(wave,12000)>2200);
  }
});

test("G3 · a breath strip can refill the player and reattack high C without releasing the key",()=>{
  const {send,run,packets}=player("clare",false,live);
  const pose=()=>packets.at(-1).slice(1190);
  const air=()=>pose()[128]+pose()[129];
  send("on","C7");run(112);
  send("breath","C7",{value:0});run(16);
  assert.equal(pose()[96],0);
  const before=air();
  run(80);
  assert.ok(air()>before&&pose()[96]>0&&pose()[134]===0);
  assert.ok(pose()[143]>0&&pose()[143]<1);
  send("breath","C7",{value:1});
  const hz=pitch(run(96),9000);
  assert.ok(hz>2000&&hz<2160);
  assert.equal(pose()[96],0);
});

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
  const {send,run,packets}=player("clare",false,live);
  const pose=()=>packets.at(-1).subarray(1190);
  const held=new Map();
  let sounding,air=1,white=true;
  const current=()=>sounding&&gesture(sounding.read(),fingering(sounding.note,false,white)).effort;
  function update(){
    if(!sounding)return;
    const name=fingering(sounding.note,false,white);
    const {roll,effort}=gesture(sounding.read(),name);
    send("breath",name,{roll,value:air*effort});
  }
  const midi=controller(held,false,{
    white:()=>white,available:()=>true,outside(){},
    change(pressed,release){
      const key=Array.from(held.values()).at(-1);
      if(sounding===key)return update();
      sounding=key;
      if(!key)return send("off",undefined,{velocity:release});
      const name=fingering(key.note,false,white);
      const x=key.read(),{roll,effort}=gesture(x,name);
      send("on",name,{
        velocity:x.velocity,attack:!pressed||x.legato?"link":"auto",roll,value:air*effort});
    },
    breath(value){air=value??1;update();},wheel(){send("cut");}
  })("test","Keys");
  const feed=(...bytes)=>bytes.forEach(b=>midi.accept(decodeMidiExpression(b),0));
  feed([0x91,75,100],[0x81,75,0]);assert.equal(current(),undefined);
  white=false;
  assert.equal(fingering(75,false),"E♭5");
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
  feed([0xb0,64,0]);run(144);assert.equal(current(),undefined);
  assert.ok(pose()[134]<1);
  feed([0xbf,101,0],[0xbf,100,6],[0xbf,6,7],[0x9e,50,120],[0xbf,66,127],[0x9e,50,0]);
  assert.ok(current());
  feed([0xbf,121,0]);assert.equal(current(),undefined);
  feed([0x90,50,120],[0xb0,64,127],[0x90,50,0],[0xb0,123,0]);
  assert.equal(current(),undefined);
  feed([0x91,50,64]);midi.reset();assert.equal(current(),undefined);
});
