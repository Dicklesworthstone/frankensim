// node --test tests/whistle-air.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {plan,ratio,specimen,observe,centre} from "../src/tin-whistle/concert.ts";
import {mouthPressure} from "../src/tin-whistle/piper.ts";
import {instrument,solve} from "../src/tin-whistle/take.ts";
import {pitch} from "../src/tin-whistle/observatory.ts";
import {coordinates} from "../src/tin-whistle/wavefront.ts";
import {readBound,performedGesture} from "../src/tin-whistle/studyArchive.ts";
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";
import {headField} from "../src/tin-whistle/head.mjs";
import {validatePage} from "../tools/whistle-check.mjs";
import {jetSheet,pressureRelief} from "../src/tin-whistle/model.ts";
import {crossing} from "../src/tin-whistle/microscope.ts";

const read=f=>readFileSync(new URL(f,import.meta.url));
const template=read("../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim").toString();
const wasm=new WebAssembly.Module(read("../src/tin-whistle/aeroacoustic.wasm"));
const card=specimen(template,ratio,true);
const voice=(text=card)=>instrument(wasm,observe(text,centre),"breath");
const sha=b=>createHash("sha256").update(b).digest("hex");
const {keys,geometry:g}=voice();
const {notes,controls}=plan(keys,"jig",ratio);

test("the 4 ms surface preserves the station order, sign and time of all 25 slices",()=>{
  const v=voice(),samples=[];
  for(const c of controls.slice(0,26)){
    const packet=v.step(c);
    for(let i=128;i<packet.length;i+=166)samples.unshift(packet.slice(i,i+166));
  }
  const length=g[8]*1000;
  const {mesh,update}=pressureRelief(length);
  assert.equal(mesh.visible,false);
  update(age=>samples[age]);
  assert.equal(mesh.visible,true);
  const pos=mesh.geometry.getAttribute("position"),rgb=mesh.geometry.getAttribute("color");
  assert.equal(pos.count,25*111);
  assert.equal(mesh.geometry.index.count,24*110*6);
  let positive=false,negative=false;
  for(let t=0;t<=24;t++)for(let i=0;i<111;i++){
    const p=samples[t][16+i],j=t*111+i;
    assert.ok(Math.abs(pos.getX(j)-i*length/110)<.00002);
    assert.ok(Math.abs(pos.getZ(j)+.34*t/24)<1e-6);
    const pa=(pos.getY(j)-.147-.275*t/24)*1000/.052;
    assert.ok(Math.abs(pa-Math.max(-1000,Math.min(1000,p)))<.001);
    if(p>100){positive=true;assert.ok(rgb.getX(j)>rgb.getZ(j));}
    if(p< -100){negative=true;assert.ok(rgb.getX(j)<rgb.getZ(j));}
  }
  assert.ok(positive&&negative);
  const checkNormals=()=>{
    const reference=mesh.geometry.clone();
    reference.computeVertexNormals();
    const bytes=geometry=>new Uint8Array(geometry.getAttribute("normal").array.buffer);
    assert.deepEqual(bytes(mesh.geometry),bytes(reference));
  };
  checkNormals();
  update(age=>samples[age+1]);
  checkNormals();
  update(age=>age===23?undefined:samples[age]);
  assert.equal(mesh.visible,false);
  update(age=>samples[age]);update();
  assert.equal(mesh.visible,false);
});

test("cutaway keeps all jet stations, slot depth and the measured edge width on both instruments",()=>{
  const master=voice(specimen(template,1,true)).geometry;
  const sheet=jetSheet(master),pos=sheet.mesh.geometry.getAttribute("position");
  for(const scale of [1,ratio]){
    const device=voice(specimen(template,scale,true));
    const {fields}=solve(device,controls.slice(0,32));
    const row=fields.subarray(31*166),g=device.geometry;
    sheet.update(row,scale);
    assert.ok(row[5]>0&&row[165]>0);
    const near=(a,b)=>assert.ok(Math.abs(a-b)<2e-5,a+" vs "+b);
    for(let j=0;j<25;j++){
      const k=j*11,centre=1000*(g[25]-g[26]+row[127+j]);
      near(pos.getX(k+5)*scale,1000*g[19]*(j/24-.5));
      near(pos.getZ(k)*scale,-500*g[20]);
      near(pos.getY(k+5)*scale,centre);
      const radius=450*g[17]+.08748866*1000*g[19]*j/24;
      near(pos.getY(k+1)*scale,centre-radius);
      near(pos.getY(k+9)*scale,centre+radius);
    }
    near(500*g[17]*.9+.08748866*1000*g[19],1000*row[165]);
  }
});

test("a crossing belongs to the new side even at the first sample of a page",()=>{
  const below=Float32Array.of(0,0,0,0,0,1,0,-1);
  const above=Float32Array.of(0,0,0,0,0,1,0,1);
  const read=i=>i<48000?below:above;
  assert.equal(crossing(read,0,47999,1,96000),48000);
  assert.equal(crossing(read,0,48001,-1,96000),48000);
  assert.equal(crossing(i=>i===48000?undefined:read(i),0,47999,1,96000),-1);
  assert.equal(crossing(i=>i<48000?below:new Float32Array(8),0,47999,1,48001),-1);
});

test("scaled card moves flue and fluid together and preserves the pocket floor",()=>{
  const d=voice(specimen(template,1,true)).geometry;
  for(let j=8;j<52;j++)assert.ok(Math.abs((j===23?1:ratio)*d[j]-g[j])<1e-7);
  const f=headField(card);
  for(let i=0;i<72;i++){
    const x=ratio*(-10.4+i*.1);
    // At the upstream point the sloping pocket floor is still above
    // 2 mm. Probe both sides of the floor there as well as the roof.
    assert.ok(f(x,3.65*ratio,0)>0 && f(x,2.60*ratio,0)<0 && f(x,2.2*ratio,0)>0);
    assert.equal(f(x,2*ratio,0)>0,i!==0);
  }
  assert.throws(()=>specimen(template,.86,true));
  assert.throws(()=>specimen(template.replace("3.796mm","3.1mm"),1,true));
  assert.throws(()=>observe(template,[0,0,NaN]));
});

test("the player anticipates the turn and deliberately changes the second circuit",()=>{
  assert.equal(notes.length,366);assert.equal(controls.length,21591);
  assert.ok(notes.every((n,i)=>n.end>n.start && (!i||n.start>=notes[i-1].end)));
  assert.ok(controls.every(c=>c.mask>=0&&c.mask<64&&Number.isFinite(c.pa)&&c.pa>=0));
  assert.equal(sha(JSON.stringify(controls)),"da16b0ddb4731c59d2c53f6808d8d135b5eb1941dafe34443900852b5e636e81");
  assert.ok(controls.every(c=>c.tongue>=0&&c.tongue<=1));
  const gaps=notes.slice(1).map((n,i)=>[n.bar,n.beat,n.start-notes[i].end]).filter(row=>row[2]);
  assert.deepEqual(gaps,[[0,3,448],[1,0,70],[8,3,9],[12,1,17],[16,3,9],
    [19,0,83],[24,3,9],[26,5,72],[32,3,12],[40,3,12],[44,1,16],
    [48,3,12],[56,3,12],[58,5,66],[64,3,12]]);
  const line=bar=>notes.filter(n=>n.bar===bar).map(n=>n.name);
  for(const bar of [12,44]){
    assert.deepEqual(line(bar).slice(0,4),["F♯5","A5","A5","A5"]);
    const [f,a]=notes.filter(n=>n.bar===bar);
    assert.equal(f.beat,0);
    assert.ok(controls.slice(f.end,a.start).every(c=>c.pa===0));
  }
  assert.deepEqual(line(45).slice(0,3),["G6","D6","G6"]);
  assert.deepEqual(line(52).slice(-4),["G6","F♯6","G6","A6"]);
  assert.deepEqual(line(64).slice(-2),["G5","B5"]);
  const passing=notes.filter(n=>n.name==="C♯6");
  assert.deepEqual(passing.map(n=>n.bar),[4,8,12,16,24,32,36,40,44,48,56]);
  for(const n of passing)assert.ok(controls.slice(n.start+2,n.end-2).every(c=>c.mask===63));
  for(const bar of [19,26,58]){
    const b=notes.find(n=>n.bar===bar&&n.name==="B6");
    const prep=controls.slice(b.start-18,b.start);
    assert.ok(prep.every(c=>c.tongue>.9&&c.mask===15&&c.pa>0));
    assert.equal(controls[b.start+6].mask,31);
  }
  for(const bar of [26,58]){
    const repeat=notes.find(n=>n.bar===bar&&n.name==="B6");
    assert.equal(controls.slice(repeat.end-16,repeat.end).filter(c=>c.tongue>.95).length,bar===26?14:13);
    assert.equal(controls[repeat.end+2].mask,15);
    assert.equal(controls[repeat.end+6].mask,31);
  }
  const first=notes[2];
  assert.equal(first.start,697);
  assert.deepEqual(controls.slice(first.start,first.end-2).map(c=>c.mask)
    .filter((m,i,a)=>m!==a[i-1]),[3,7,15,7,3,7]);
  assert.ok(controls.slice(-375).every(c=>c.pa===0));
  assert.ok(controls.some(c=>c.pa>1000));
  assert.equal(mouthPressure(350,0,11.84,1.132),0);
  const open=[1,4,12,40,110].map(v=>mouthPressure(350,v,11.84,1.132));
  assert.ok(open.every((p,i)=>p<350 && (i===0||p>open[i-1])));
});

test("the near mic sounds the low replies and high turns, and the valves distinguish cuts from strikes",()=>{
  const end=controls.length;
  const {fields,pcm}=solve(voice(),controls);
  // B5 and B6 have the same open holes. A correct mask alone used
  // to hide a drop into the low register between G6 and A6.
  const hz=n=>pitch(pcm,Math.round((n.start+n.end)/2+3)*128);
  const turns=notes.filter(n=>n.beat===2.625);
  assert.deepEqual(turns.map(n=>n.bar),[19,21,27,29,51,53,59,61]);
  for(const n of turns){
    const i=notes.indexOf(n);
    assert.deepEqual(notes.slice(i-1,i+2).map(t=>t.name),["G6","B6","A6"]);
    assert.ok(hz(n)>1950&&hz(n)<2200,"high turn, bar "+n.bar+" at "+hz(n)+" Hz");
  }
  for(const bar of [12,44]){
    const f=notes.find(n=>n.bar===bar);
    assert.ok(hz(f)>760&&hz(f)<810,"low reply, bar "+bar+" at "+hz(f)+" Hz");
  }
  const summary=new Float32Array(end*8);
  for(let i=0;i<end;i++)summary.set(fields.subarray(166*i+152,166*i+158),8*i+1);
  const strikes=[];
  for(const n of notes.filter(n=>n.gesture==="cut"&&n.start<end)){
    const gesture=performedGesture(n,summary);
    const mask=controls[n.start+4].mask;
    assert.equal(gesture,mask<n.mask?"strike":"cut");
    if(gesture==="strike")strikes.push([n.bar,n.beat]);
  }
  assert.deepEqual(strikes,[[12,3],[44,3]]);
});

test("invalid receiver ranges fail before opening a solve or writing a ray",()=>{
  const command=fileURLToPath(new URL("../tools/whistle-performance.mjs",import.meta.url));
  for(const args of [["0","NaN"],["2","2.5"],["2","2"],["-1"],["18","20"],["probes","1"]]){
    const result=spawnSync(process.execPath,[command,command,"concert",...args],{encoding:"utf8"});
    assert.equal(result.status,1);
    assert.match(result.stderr,/Error: Invalid range/);
  }
});

test("same fingers and nearly the same pressure, different histories and octaves",()=>{
  const {controls:sweep}=plan(keys,"climb",ratio);
  assert.deepEqual([...new Set(sweep.map(c=>c.mask))],[7]);
  const {pcm,fields}=solve(voice(),sweep);
  assert.ok(Math.abs(fields[731*166]-fields[2176*166])<.35);
  const up=pitch(pcm,731*128),down=pitch(pcm,2176*128);
  assert.ok(up>820&&up<900&&down/up>1.84&&down/up<2.1);
  assert.equal(pitch(new Float32Array(4096),2048),0);
  const constant=solve(voice(),sweep.slice(0,850).map(c=>({...c,pa:250})));
  assert.ok(pitch(constant.pcm,731*128)<1000);
});

test("early window refuses corrupt traces, stale energy and a swapped receiver",()=>{
  const v=voice(),a=new Float32Array(166*16*32),live=new Float32Array(166*32);
  const mic=new Float32Array(128*32),rms=new Float32Array(111*32);
  for(let i=0;i<32;i++){
    const packet=v.step(controls[i]);
    a.set(packet.subarray(128),i*166*16);live.set(packet.subarray(128,294),i*166);
    mic.set(packet.subarray(0,128),128*i);
    for(let j=0;j<111;j++){
      let sum=0;
      for(let t=0;t<16;t++)sum+=packet[128+166*t+j+16]**2;
      rms[i*111+j]=Math.sqrt(sum/16);
    }
  }
  const stats=new Float32Array(6*32);
  const check=b=>validatePage({first:0,a:b,g,stats,live,mic,rms,dry:false});
  check(a.slice());
  assert.ok(stats.some((v,k)=>k%6===2&&v<0));
  for(const [j,value] of [[11,NaN],[164,2],[151,-1],[14,1],[152,2],[17,55]]){
    const b=a.slice();b[166*423+j]=value;assert.throws(()=>check(b));
  }
  assert.throws(()=>check(a.slice(166)));
  assert.throws(()=>check(new Float32Array(a.length)));
});

test("the free field begins at one metre with the correct delay and axial orientation",()=>{
  assert.equal(coordinates(.999,0),undefined);
  assert.deepEqual(coordinates(1,0),{r:1,j:15,u:1,i:0,v:0});
  assert.equal(coordinates(-1,0).j,0);
  const p=coordinates(0,2);
  assert.equal(p.j,8);assert.equal(p.r,2);
  assert.ok(Math.abs((p.i+p.v)/6000-.002913)<.00001);
});

test("digest, take tag and length fail independently",async()=>{
  const tag=sha(card),data=Uint8Array.from(Buffer.from("AIR1"+tag+"abcd"));
  const f={length:data.length,path:"fixture",sha:sha(data)};
  assert.equal((await readBound(f,tag,data.buffer)).byteLength,4);
  await assert.rejects(readBound(f,sha(template),data.buffer),/another/);
  await assert.rejects(readBound(f,tag,data.buffer.slice(4)),/Incomplete/);
  data[69]^=1;
  await assert.rejects(readBound(f,tag,data.buffer),/digest/);
});
