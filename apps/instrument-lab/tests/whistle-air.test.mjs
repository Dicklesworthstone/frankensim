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

const read=f=>readFileSync(new URL(f,import.meta.url));
const template=read("../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim").toString();
const wasm=new WebAssembly.Module(read("../src/tin-whistle/aeroacoustic.wasm"));
const card=specimen(template,ratio,true);
const voice=(text=card)=>instrument(wasm,observe(text,centre),"breath");
const sha=b=>createHash("sha256").update(b).digest("hex");
const {keys,geometry:g}=voice();
const {notes,controls}=plan(keys,"jig",ratio);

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
  assert.equal(notes.length,347);assert.equal(controls.length,21591);
  assert.ok(notes.every((n,i)=>n.end>n.start && (!i||n.start>=notes[i-1].end)));
  assert.ok(controls.every(c=>c.mask>=0&&c.mask<64&&Number.isFinite(c.pa)&&c.pa>=0));
  assert.equal(sha(JSON.stringify(controls)),"e0c490a81fda9b387f38263b670af21d90addbc1d0f1391b29bdee2f2f220a5b");
  const first=notes[2];
  assert.equal(first.start,697);
  assert.deepEqual([...new Set(controls.slice(first.start,first.end).map(c=>c.mask))].slice(0,3),[7,15,3]);
  assert.ok(controls.slice(-375).every(c=>c.pa===0));
  assert.ok(controls.some(c=>c.pa>1000));
  assert.equal(mouthPressure(350,0,11.84,1.132),0);
  const open=[1,4,12,40,110].map(v=>mouthPressure(350,v,11.84,1.132));
  assert.ok(open.every((p,i)=>p<350 && (i===0||p>open[i-1])));
});

test("repeat names follow actual valve movement, including the five lower strikes",()=>{
  const {fields}=solve(voice(),controls.slice(0,12100));
  const summary=new Float32Array(12100*8);
  for(let i=0;i<12100;i++)summary.set(fields.subarray(166*i+152,166*i+158),8*i+1);
  const strikes=[];
  for(const n of notes.filter(n=>n.gesture==="cut"&&n.start<12060)){
    const gesture=performedGesture(n,summary);
    const mask=controls[n.start+4].mask;
    assert.equal(gesture,mask<n.mask?"strike":"cut");
    if(gesture==="strike")strikes.push([n.bar,n.beat]);
  }
  assert.deepEqual(strikes,[[12,3],[12,4],[13,2],[25,2],[36,3]]);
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
