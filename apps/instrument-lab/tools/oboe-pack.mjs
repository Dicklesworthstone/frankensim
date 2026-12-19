// Keep the signed SI probes and the pressure samples together when seeking.
// Input files live in a private take directory. Only the pages go on the web.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { openSync, closeSync, readSync, readFileSync, writeFileSync, statSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { gzipSync } from "node:zlib";
import assert from "node:assert/strict";
import {concertPitches} from "./oboe-pitch.mjs";

const [folder, receiver] = process.argv.slice(2).map(path => resolve(path));
const rate = 48000, step = 4, fs = 20, fields = 298 * 115;
const rooms = ["recital", "club"];
const secondBytes = 4 * (rate*6 + fields);
const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const read = (fd, length) => {
  const b = Buffer.alloc(length);
  let offset = 0;
  while (offset < length) {
    const n = readSync(fd,b,offset,length-offset);
    assert(n, "Short take");
    offset += n;
  }
  return b;
};
const dir = resolve(folder,"pages");
const score = JSON.parse(readFileSync(resolve(folder,"score.json"),"utf8"));
const controls = readFileSync(resolve(folder,"gestures"));
assert.equal(score.controls,sha(controls));
assert.equal(score.score,sha(readFileSync(new URL("../../../data/instruments/phrases/bwv1013.tsv",import.meta.url))));
let t = 0;
const changes = [];
for(const row of controls.toString().trim().split("\n")) {
  const [frames,mask] = row.split(" ").map(Number);
  if(changes.at(-1)?.mask !== mask) changes.push({t,mask});
  t += frames;
}
assert.equal(t,score.seconds * rate);
const times = Array.from({length:rate},(_,i)=>i).filter(i => i%800===0 || (i>=24000 && i<24960 && i%4===0));
mkdirSync(dir);
let geometry;
const takes = [];
for(const [id,gas] of ["breath","dry"].entries()) {
  const file = resolve(folder,gas+".dbr"), flux = file+".flux";
  assert.equal(statSync(file).size,420+score.seconds*secondBytes);
  assert.equal(statSync(flux).size,score.seconds*rate*24*4);
  const raw = openSync(file,"r"), sources = openSync(flux,"r");
  const header = read(raw,420);
  assert.equal(header.subarray(0,4).toString(),"DBR1");
  assert.deepEqual([...header.subarray(4,8)],[id,17,23,64]);
  let offset=8;
  const rows=(n,m)=>Array.from({length:n},()=>Array.from({length:m},()=>header.readFloatLE((offset+=4)-4)));
  const card = {bore:rows(17,2),holes:rows(23,3)};
  geometry ??= card;
  assert.deepEqual(geometry,card);
  // Recompute from the actual volume histories, never import a separate track.
  const microphones = rooms.map(name=>{
    const path=file+"."+name+".f32";
    execFileSync(receiver,[name,flux,path],{stdio:"inherit",timeout:600000});
    assert.equal(statSync(path).size,score.seconds*rate*4);
    return path;
  });
  const audio = microphones.map(path=>openSync(path,"r"));
  const take = createHash("sha256").update(header).update(controls).update(JSON.stringify({rooms,...score}));
  const pages = [];
  let change = 0;
  for(let start=0; start<score.seconds; start+=step) {
    const content = [];
    for(let s=start;s<Math.min(score.seconds,start+step);s++) {
      const a=read(raw,secondBytes), b=read(sources,rate*24*4);
      take.update(a).update(b);
      const probe=a.subarray(6*rate*4);
      // The display taps precede the 121-tap symmetric sampling aperture by
      // 60 internal steps (10 frames). Reject unrelated source streams.
      let energy=0, error=0;
      for(const [j,i] of times.entries()){
        const field=k=>probe.readFloatLE(4*(j*115+k));
        const frame=s*rate+i;
        while(changes[change+1]?.t<=frame) change++;
        const {t,mask}=changes[change];
        for(let k=0;k<24;k++){
          if(k<23 && frame-t>=480) assert.equal(field(5+k),(mask>>k)&1,"Score / pad mismatch");
          const q=field(k===23?4:28+k);
          const sampled=b.readFloatLE(4*((i+10)*24+k));
          energy+=q*q;
          error+=(q-sampled)**2;
        }
      }
      assert(error<0.04*energy+1e-16,"Source / field mismatch at second "+s);
      for(const fd of audio){
        const p=read(fd,rate*4);
        assert(new Float32Array(p.buffer,p.byteOffset,rate).every(x=>Math.abs(x)<fs),"Pressure outside fixed playback range");
        take.update(p);
        content.push(p);
      }
      content.push(probe);
    }
    const bytes=gzipSync(Buffer.concat(content),{level:3});
    const hash=sha(bytes);
    writeFileSync(resolve(dir,hash+".bin"),bytes,{flag:"wx"});
    pages.push(hash);
  }
  [raw,sources,...audio].forEach(fd=>closeSync(fd));
  const pitches=microphones.map(path=>{
    const pcm=readFileSync(path);
    return concertPitches(new Float32Array(pcm.buffer,pcm.byteOffset,rate*score.seconds),score.notes);
  });
  takes.push({gas,key:take.digest("hex"),pages,pitches});
}
writeFileSync(resolve(dir,"index.json"),JSON.stringify({rate,step,fs,rooms,geometry,takes,...score}),{flag:"wx"});
