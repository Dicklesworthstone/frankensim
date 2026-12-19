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

const [solves,library]=process.argv.slice(2);
const read=file=>readFileSync(resolve(library,file));
const hash=b=>createHash("sha256").update(b).digest("hex");
const records=JSON.parse(read("library.json"));
assert.equal(Object.keys(records).length,8);
let pages=0,frames=0;
async function unpack(file,binding){
  const bytes=gunzipSync(read(file.path),{maxOutputLength:file.length});
  return readBound(file,binding,Uint8Array.from(bytes).buffer);
}
for(const [key,b] of Object.entries(records)){
  const original=f=>readFileSync(resolve(solves,key,f));
  const wasm=await WebAssembly.compile(await unpack(b.wasm,b.source.solver));
  const voice=instrument(wasm,b.near,"breath");
  const mic=original("direct"),commands=original("commands.json");
  assert.equal(hash(commands),b.source.commands);
  const steps=JSON.parse(commands);
  assert.equal(steps.length,b.n);
  assert.equal(b.pages.length,Math.ceil(b.n/375));
  assert.equal(hash(mic),b.source.pcm);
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
    pages++;
    frames+=n*16;
  }
  console.log(key,b.pages.length,"verified seconds including final fraction");
}
console.log(pages,"pages",frames,"probe rows matched exactly");
