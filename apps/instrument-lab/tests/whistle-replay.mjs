// node tests/whistle-replay.mjs SOLVES WEB_LIBRARY
// Exercise precisely the worker's decoder, including the last partial page.
// Walk backwards so a missed restore cannot pass by natural continuation.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {resolve} from "node:path";
import {gunzipSync} from "node:zlib";
import {readBound} from "../src/tin-whistle/studyArchive.ts";
import {instrument} from "../src/tin-whistle/take.ts";
import {resume} from "../src/tin-whistle/checkpoint.ts";
import {rollExperiment} from "../src/tin-whistle/rollExperiment.ts";

const [solves,library]=process.argv.slice(2);
const read=file=>readFileSync(resolve(library,file));
const hash=b=>createHash("sha256").update(b).digest("hex");
const records=JSON.parse(read("library.json"));
assert.equal(Object.keys(records).length,8);
import {microscopePage} from "../src/tin-whistle/microscope.ts";
let pages=0,frames=0;
async function unpack(file,binding){
  const bytes=gunzipSync(read(file.path),{maxOutputLength:file.length});
  return readBound(file,binding,Uint8Array.from(bytes).buffer);
}
for(const [key,b] of Object.entries(records)){
  const original=f=>readFileSync(resolve(solves,key,f));
  const wasm=await WebAssembly.compile(await unpack(b.wasm,b.source.solver));
  const voice=instrument(wasm,b.near,"breath");
  const observer=await WebAssembly.compile(await unpack(b.observer,b.source.solver));
  const seats=b.room?[4,10,16].map(ray=>original("ray"+ray)):[];
  const mic=original("direct"),commands=original("commands.json");
  assert.equal(hash(commands),b.source.commands);
  const steps=JSON.parse(commands);
  assert.equal(steps.length,b.n);
  assert.equal(b.pages.length,Math.ceil(b.n/375));
  assert.equal(hash(mic),b.source.pcm);
  if(b.room){
    const note=b.notes.find(n=>n.bar===1);
    const packets=await Promise.all([1,2].map(i=>unpack(b.pages[i].state,b.digest)));
    const run=(mode,cut=27,strike=64,width=8)=>
      rollExperiment(wasm,b.near,packets,note,{mode,cut,strike,width});
    const written=run("written"),first=note.start-375,end=note.end-375;
    assert.ok(Buffer.from(written.mic.buffer,0,end*512).equals(mic.subarray(375*512,note.end*512)),key+" unedited mic");
    assert.ok(Buffer.from(written.rows.buffer,0,end*664).equals(original("frames").subarray(375*664,note.end*664)),key+" unedited fields");
    for(const mode of ["straight","lift","tap","pair"]){
      const other=run(mode,10,85,16);
      assert.deepEqual(other.mic.subarray(0,first*128),written.mic.subarray(0,first*128));
      assert.ok(other.mic.subarray(first*128,end*128).some((p,i)=>p!==written.mic[first*128+i]));
      for(let i=0;i<750;i++)assert.equal(other.rows[i*166],written.rows[i*166],key+" breath");
      const open=(at,h)=>other.rows[(first+Math.round((end-first)*at)+6)*166+h]>.5;
      assert.equal(open(.10,155),mode==="lift"||mode==="pair");
      assert.equal(open(.85,154),mode!=="tap"&&mode!=="pair");
    }
    assert.throws(()=>run("bogus"),/Finger timing/);
    assert.throws(()=>run("pair",43),/Finger timing/);
    assert.throws(()=>run("pair",42,55,17),/Finger timing/);
    console.log(key,"roll exact through tick",note.end,"and 4 interventions");
  }
  for(let k=b.pages.length-1;k>=0;k--){
    const p=b.pages[k],n=Math.min(375,b.n-375*k);
    const packet=Buffer.from(await unpack(p.state,b.digest));
    const first=packet.readUInt32LE();
    for(let j=0;j<n;j++){
      const offset=first+17*j,c=steps[k*375+j];
      assert.equal(packet[offset],c.mask);
      assert.equal(packet.readDoubleLE(offset+1),c.pa);
      assert.equal(packet.readDoubleLE(offset+9),c.tongue);
    }
    const result=resume(voice,packet,n);
    const audio=Buffer.from(result.mic.buffer),rows=Buffer.from(result.rows.buffer);
    assert.equal(hash(audio),p.pressure);
    assert.equal(hash(rows),p.fields);
    assert.ok(audio.equals(mic.subarray(k*192000,(k+1)*192000)),key+" microphone "+k);
    assert.ok(rows.equals(original("page"+k)),key+" probes "+k);
    const raw=microscopePage(observer,b.near,packet,n);
    assert.equal(hash(Buffer.from(raw.rows.buffer)),p.detail);
    assert.ok(Buffer.from(raw.mic.buffer).equals(audio));
    for(let i=0;i<n*16;i++)for(let j=0;j<166;j++){
      if(!Object.is(raw.rows[i*8*166+j],result.rows[i*166+j]))assert.fail("Wrong phase");
    }
    assert.equal(p.seats.length,seats.length);
    for(let i=0;i<p.seats.length;i++){
      const offset=k%4*192000;
      const file=Buffer.from(await unpack(p.seats[i],b.digest));
      assert.ok(file.subarray(offset,offset+192000).equals(seats[i].subarray(k*192000,(k+1)*192000)));
    }
    pages++;
    frames+=n*16;
  }
  console.log(key,b.pages.length,"verified seconds including final fraction");
}
console.log(pages,"pages",frames,"probe rows matched exactly,",frames*8,"full-rate readings");
