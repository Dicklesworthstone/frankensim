// Build the isolated /organ/ player. Only digest-bound exports can be included.
import {build} from "vite";
import {fileURLToPath} from "node:url";
import {dirname,resolve} from "node:path";
import {createHash} from "node:crypto";
import {execFileSync} from "node:child_process";
import {gunzipSync,gzipSync} from "node:zlib";
import {readFileSync,writeFileSync,mkdirSync,copyFileSync} from "node:fs";
import assert from "node:assert/strict";
import {buildConsole,shareImages} from "./organ_live_build.mjs";

const root=fileURLToPath(new URL("../",import.meta.url));
const [outDir,warm,cold,gold,tin,wasm]=process.argv.slice(2).map(f=>resolve(f));
assert.ok(outDir && warm && cold && gold && tin, "Expected output plus warm, cold, gold and tin export directories");
const digest=b=>createHash("sha256").update(b).digest("hex");
const index={};
const files=[];
// Compare the decoded PCM at the same pressure calibration in each
// position. No need to keep two decoded stereo performances in memory
// just to show the result on a phone.
function rms(name,input) {
  // Decode the bytes just verified. Reading the new file back while the
  // volume flushes the preceding pressure maps can stall the decoder.
  const pcm=execFileSync("ffmpeg",["-v","error","-nostdin","-threads","1","-i","pipe:0",
    "-f","s16le","-"],{input,maxBuffer:36_000_000,timeout:30000});
  assert.ok(pcm.length===8736000*(/direct|chamber/.test(name)?2:4));
  let total=0;
  for(let j=0;j<pcm.length;j+=2)total+=pcm.readInt16LE(j)**2;
  return Math.sqrt(2*total/pcm.length)/16384;
}
mkdirSync(outDir,{recursive:true});
let first;
// The jet can retain its last displacement after the air stops. Intern
// identical 80 ms blocks, silent or not. A lookup stays O(1), even on
// random seeks through the 3 million pressure and jet profiles.
function pack(field,count) {
  const bytes=8*34, entries=count*18200/8;
  const offsets=Buffer.alloc(4*entries);
  const zero=Buffer.alloc(bytes);
  const rows=[zero], known=new Map([[zero.toString("latin1"),0]]);
  for(let k=0;k<entries;k++){
    const row=field.subarray(32+k*bytes,32+(k+1)*bytes);
    const key=row.toString("latin1");
    let offset=known.get(key);
    if(offset===undefined){
      offset=rows.length*bytes;
      known.set(key,offset);
      rows.push(row);
    }
    offsets.writeUInt32LE(offset,4*k);
  }
  const data=Buffer.concat([field.subarray(0,32),offsets,...rows]);
  const base=32+offsets.length;
  for(let k=0;k<entries;k++){
    const off=base+data.readUInt32LE(32+4*k);
    const p=32+k*bytes;
    assert.ok(data.subarray(off,off+bytes).equals(field.subarray(p,p+bytes)));
  }
  console.error("Overview",field.length,"to",data.length,"bytes");
  return gzipSync(data,{level:5});
}
for(const [id,dir] of Object.entries({warm,cold,gold,tin})) {
  const bytes=readFileSync(resolve(dir,"take.json"));
  const take=JSON.parse(bytes);
  assert.ok(take.complete && take.rate===48000 && take.count===8736000 &&
    take.kelvin===(id==="cold"?273.15:293.15) && take.keys.length===164);
  const metal=id==="gold"||id==="tin";
  assert.equal(take.stock,metal?id:undefined);
  assert.equal(!!take.sheet,metal);
  if(metal)assert.equal(take.sheet.loss,.001);
  if(id==="gold")assert.ok(take.sheet.card==="gold-14k-px0314" && take.sheet.density===13600 &&
      take.sheet.young===80e9 && take.sheet.poisson===.35 && take.sheet.proof>0);
  if(id==="tin")assert.ok(take.sheet.card==="tin-pure-nbs-c447" && take.sheet.density===7300 &&
      take.sheet.young===50e9 && take.sheet.poisson===.36);
  assert.ok(take.bars.length===59 && take.bars[0]===0 && take.bars.every((f,j)=>!j||f>take.bars[j-1]));
  const build={keys:take.keys,events:take.events,positions:take.positions,capped:take.capped,bars:take.bars,
    windows:take.keys.map(key=>take.episodes[key].slice(0,2)),
    cards:take.keys.map(key=> {
      const card=take.bank[key][0].slice();
      assert.equal(card[9],take.kelvin);
      card[9]=null;
      return card;
    })};
  if(first) assert.deepEqual(build,first);
  first=build;
  const dest=resolve(outDir,id);
  mkdirSync(dest,{recursive:true});
  index[id]={meta:digest(bytes),audio:take.audio,rms:{}};
  assert.equal(take.scalePa,2);
  writeFileSync(resolve(dest,"take.json"),bytes);
  files.push(id+"/take.json");
  for(const key of take.keys) {
    const rank=Math.floor(+key/128);
    assert.ok(rank<=6 && rank>=0 && take.capped.includes(key)===(rank===2));
    const strokes=take.events[key],base=take.events[+key%384];
    if(key==="679" && strokes.length!==base.length){
      // The stopped pedal sits out just the final E-flat.
      assert.deepEqual(strokes.slice(0,-2),base);
      assert.equal(strokes.at(-2),8297280);
      assert.ok(strokes.at(-1)>strokes.at(-2) && strokes.at(-1)<take.count);
    }else assert.deepEqual(strokes,base);
    const [a,b,sha]=take.episodes[key];
    const file="p"+key+".bin";
    const bytes=readFileSync(resolve(dir,file));
    assert.equal(digest(bytes),sha);
    const page=gunzipSync(bytes);
    const columns=metal?88:71;
    assert.equal(page.length,32+columns*(4+(b-a)*2));
    if(metal) {
      const s=take.walls[key];
      assert.ok(s.peakM>0 && s.kg>0 && Number.isFinite(s.basePa+s.hoopPa));
      if(id==="gold")assert.ok(s.basePa+s.hoopPa<take.sheet.proof);
      assert.equal(page.readFloatLE(32+71*4),s.peakM);
    }
    assert.equal(page.subarray(0,32).toString("hex"),take.take);
    assert.ok(take.events[key].some((f,j)=>j%2===0 && f>=a && f<b));
    writeFileSync(resolve(dest,file),bytes);
    files.push(id+"/"+file);
  }
  for(const name of ["direct","chamber","nave","loft","right","left","pedal","foundation","octaves",
    "flute","larigot","trio","stop0","stop1","stop2","stop3","stop4","fields"]) {
    const file=name+(name==="fields"?".bin":".flac");
    const data=readFileSync(resolve(dir,file));
    if(name==="fields") {
      assert.equal(digest(data),take.fields);
      const field=gunzipSync(data);
      assert.equal(field.length,32+take.keys.length*18200*34);
      assert.equal(field.subarray(0,32).toString("hex"),take.take);
      const sparse=pack(field,take.keys.length);
      index[id].overview=digest(sparse);
      writeFileSync(resolve(dest,"overview.bin"),sparse);
      files.push(id+"/overview.bin");
    } else assert.equal(digest(data),take.audio[name]);
    writeFileSync(resolve(dest,file),data);
    if(name!=="fields" && id!=="cold")index[id].rms[name]=rms(name,data);
    files.push(id+"/"+file);
  }
}
for(const room in index.tin.audio)assert.notEqual(index.tin.audio[room],index.gold.audio[room],room);
const {output}=await build({
  root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  define:{__ORGAN__:JSON.stringify(index)},
  build:{write:false,outDir,emptyOutDir:false,rollupOptions:{input:resolve(root,"organ.html")}},
});
assert.ok(output.some(o=>o.type==="chunk" && Object.keys(o.modules)
  .some(f=>f.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))),"franken_threed missing");
// The standalone studio and Explorer use the same static document. Give the
// social crawlers absolute, content-addressed URLs before any scripts run.
let page=output.find(o=>o.fileName==="organ.html")?.source;
assert.equal(typeof page,"string");
const cards=shareImages(outDir);
files.push(...cards.values());
for(const [src,file] of cards){
  assert.ok(page.includes("https://frankensim.org/organ/"+src));
  page=page.replace(src,file);
}
for(const o of output) {
  const name=o.fileName==="organ.html"?"index.html":o.fileName;
  files.push(name);
  const file=resolve(outDir,name);
  mkdirSync(dirname(file),{recursive:true});
  writeFileSync(file,o.fileName==="organ.html"?page:o.type==="chunk"?o.code:o.source);
}
copyFileSync(resolve(root,"../../../franken_threed/LICENSE"),resolve(outDir,"LICENSE.txt"));
if(wasm)files.push(...await buildConsole(outDir,warm,wasm,cards));
console.log(JSON.stringify([...files,"LICENSE.txt"]));
