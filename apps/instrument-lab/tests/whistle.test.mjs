// Run with node --test tests/whistle.test.mjs from instrument-lab (Node 24+).
import assert from "node:assert/strict";
import {test} from "node:test";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {headField} from "../src/tin-whistle/head.mjs";
import {score,player,rate,tick} from "../src/tin-whistle/jig.ts";
import {columns,instrument,performanceCard,solve} from "../src/tin-whistle/take.ts";
import {decode} from "../src/tin-whistle/archive.ts";

const read=name=>readFileSync(new URL(name,import.meta.url));
const original=read("../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim").toString();
const card=performanceCard(original);
const module=new WebAssembly.Module(process.env.AEROACOUSTIC_WASM
  ? readFileSync(process.env.AEROACOUSTIC_WASM) : read("../src/tin-whistle/aeroacoustic.wasm"));
const voice=(v="breath",text=card)=>instrument(module,text,v);
const {keys,geometry}=voice();
const notes=score(keys), commands=player(notes);
const hash=bytes=>createHash("sha256").update(new Uint8Array(bytes)).digest("hex");

test("G0 · refuse a missing observer and a refused description allocation",()=>{
  const bare=new WebAssembly.Module(read("../src/tin-whistle/aeroacoustic.wasm"));
  assert.throws(()=>instrument(bare,card,"breath",()=>{}),/full-rate observer/);
  assert.throws(()=>instrument(bare,"","breath"),/description size/);
});

// First strong peak in the normalized difference correlation. The search
// range is the same for all notes. Never fold a bad octave into a good one.
function frequency(a,start,end) {
  function correlation(lag) {
    let prod=0,energy=0;
    for(let i=start;i<end-lag;i++) {
      const u=a[i],v=a[i+lag];
      prod+=u*v; energy+=u*u+v*v;
    }
    return energy>1e-12?2*prod/energy:0;
  }
  let left=correlation(10),peak=correlation(11);
  for(let i=11;i<128;i++) {
    const right=correlation(i+1);
    if(peak>.82 && peak>left && peak>=right)
      return rate/(i+.5*(left-right)/(left+right-2*peak));
    left=peak; peak=right;
  }
  throw Error("No periodic pressure");
}

const midi={"F♯5":78,G5:79,A5:81,B5:83,D6:86,E6:88,"F♯6":90,G6:91,A6:93,B6:95};
function tuning(pcm,note) {
  const {start,end,name}=note,d=end-start;
  const hz=frequency(pcm,(start+Math.floor(d/3))*tick,(end-Math.floor(d/10))*tick);
  return 1200*Math.log2(hz/440)-100*(midi[name]-69);
}

test("pitch check rejects silence and keeps octave errors",()=>{
  assert.throws(()=>frequency(new Float32Array(4000),0,4000),/No periodic/);
  for(const octave of [-1,0,1]) {
    const a=Float32Array.from({length:8192},(_,i)=>Math.sin(2*Math.PI*880*2**octave*i/rate));
    assert.ok(Math.abs(tuning(a,{start:0,end:64,name:"A5"})-1200*octave)<2);
  }
});

test("the display card has an open slot, window, bevel and pocket with a solid floor",()=>{
  const f=headField(card);
  assert.ok(f(-18,3.8,0)>0 && f(-18,2,0)<0 && f(0,7,0)>0 && f(0,6,5)<0);
  assert.ok(f(6,6,0)>0 && f(6,4.3,0)<0 && f(-5,1,0)>0);
  for(let j=0;j<80;j++) assert.ok(f(-10.65+j*.1,2.65,0)<0,"channel floor");
  const leaky=headField(card.replace("0 1 0 2.35mm","0 1 0 3.056mm"));
  assert.ok(leaky(-5,2.65,0)>0);
  assert.throws(()=>headField(card.replace("blend-intersect 1.5mm","unsupported 1.5mm")));
  assert.throws(()=>performanceCard(card));
});

test("64 complete bars, explicit movement through the roll and connected high B",()=>{
  assert.equal(notes.length,334);
  assert.equal(commands.length,21535);
  for(let bar=1;bar<=64;bar++)
    assert.equal(notes.filter(n=>n.bar===bar).reduce((s,n)=>s+n.end-n.start,0),320);
  assert.deepEqual([680,733,789].map(i=>commands[i].mask),[7,15,3]);
  const b=notes.filter(n=>n.name==="B6");
  assert.equal(b.length,10);
  for(const n of b) assert.ok(commands[n.start-1].pa>950);
  assert.ok(commands.slice(-375).every(c=>c.pa===0));
});

test("the receiver has no feedback and the display pitch cannot steer a sample",()=>{
  const play=text=>solve(voice("breath",text),commands.slice(0,900));
  const a=play(card), b=play(original), c=play(card.replaceAll(/:reference-hz [\d.]+Hz/g,":reference-hz 111Hz"));
  assert.equal(hash(a.pcm.buffer),hash(c.pcm.buffer));
  assert.notEqual(hash(a.pcm.buffer),hash(b.pcm.buffer));
  for(let j=0;j<a.fields.length;j++) if(j%columns!==164)
    assert.equal(a.fields[j],b.fields[j]);
});

test("the same B after held air and after a breath retains two different histories",()=>{
  const i=notes.find(n=>n.name==="B6").start;
  const controls=commands.slice(i-150,i+30);
  const legato=solve(voice(),controls);
  const after=solve(voice(),controls.map((c,j)=>j>=118 && j<150?{...c,pa:0}:c));
  assert.ok(legato.fields[150*columns]>900 && after.fields[150*columns]<300);
  assert.notEqual(hash(legato.pcm.slice(-20*tick).buffer),hash(after.pcm.slice(-20*tick).buffer));
});

function checkPorts(t,dry) {
  const [nu,rho]=dry?[1.511e-5,1.204]:[1.655e-5,1.132];
  const area=geometry[19]*geometry[20];
  const visc=4*nu*rho*(geometry[21]+.43*Math.sqrt(area))/(area/Math.PI);
  let max=0,work=0;
  for(let i=0;i<t.length;i+=columns) {
    const q=t[i+6];
    const residual=t[i+9]+t[i+10]+t[i+11]+t[i+12]+t[i+13]-visc*q-t[i+14];
    assert.ok(Math.abs(residual)<5e-9,"plug force balance at "+i/columns);
    assert.ok(t[i+11]*q<=0,"vortex injects power");
    work+=t[i+11]*q/area;
    assert.equal(t[i+7],t[i+151]);
    for(let j=0;j<6;j++) {
      const open=t[i+152+j];
      assert.ok(open>=0 && open<=1);
      if(!open) assert.ok(t[i+158+j]===0);
      max=Math.max(max,Math.abs(t[i+158+j]));
    }
  }
  assert.ok(work<0 && max>0);
}
test("both complete solves, radiated pitches, cooling, work signs and replay",async()=>{
  const warm=solve(voice(),commands),dry=solve(voice("ambient"),commands);
  const again=solve(voice(),commands);
  for(const key of ["fields","pcm"]) assert.equal(hash(warm[key].buffer),hash(again[key].buffer));
  assert.equal(warm.pcm.length,2756480);
  assert.equal(warm.fields.length,21535*166);
  for(const [take,isDry] of [[warm,false],[dry,true]]) {
    checkPorts(take.fields,isDry);
    assert.ok(take.pcm.slice(-1000).every(p=>Math.abs(p)<1e-6));
  }
  const wrong=warm.fields.slice();
  wrong[100*columns+10]+=.001;
  assert.throws(()=>checkPorts(wrong,false),/balance/);
  const shifts=[];
  for(const note of notes) {
    const a=tuning(warm.pcm,note), b=tuning(dry.pcm,note);
    assert.ok(Math.abs(a)<40,JSON.stringify({note,a}));
    assert.ok(Math.abs(b)<75,JSON.stringify({note,b}));
    shifts.push(b-a);
  }
  const median=shifts.sort((a,b)=>a-b)[167];
  assert.ok(median< -15 && median> -60,"dry bore should lower pitch");
  console.log("334/334 centres, dry shift median cents",median);

  const bytes=(t,f)=>Buffer.concat([geometry,t.pcm,f.fields].map(a=>Buffer.from(a.buffer))).buffer;
  const raw=bytes(warm,warm);
  const spec={ticks:commands.length,breath:{sha256:hash(raw),bytes:raw.byteLength}};
  await assert.rejects(decode(spec,"breath",bytes(warm,dry)),/digest/);
  await assert.rejects(decode(spec,"breath",raw.slice(0,-4)),/Incomplete/);
  const malformed=raw.slice(0);
  new Float32Array(malformed)[1]=44100;
  await assert.rejects(decode({...spec,breath:{...spec.breath,sha256:hash(malformed)}},"breath",malformed),/header/);
  const decoded=await decode(spec,"breath",raw);
  for(let i=0;i<warm.pcm.length;i++) assert.equal(decoded.pcm[i],Math.fround(warm.pcm[i]/2.5));
  console.log("playback sha256",hash(decoded.pcm.slice().buffer));
});
