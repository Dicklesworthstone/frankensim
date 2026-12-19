// Build the isolated /organ/ player. Only digest-bound exports can be included.
import {build} from "vite";
import {fileURLToPath} from "node:url";
import {dirname,resolve} from "node:path";
import {createHash} from "node:crypto";
import {gunzipSync} from "node:zlib";
import {readFileSync,writeFileSync,mkdirSync,copyFileSync} from "node:fs";
import assert from "node:assert/strict";

const root=fileURLToPath(new URL("../",import.meta.url));
const [outDir,warm,cold]=process.argv.slice(2).map(f=>resolve(f));
assert.ok(outDir && warm && cold, "Expected output, warm and cold export directories");
const digest=b=>createHash("sha256").update(b).digest("hex");
const index={};
const files=[];
mkdirSync(outDir,{recursive:true});
let first;
for(const [id,dir] of Object.entries({warm,cold})) {
  const bytes=readFileSync(resolve(dir,"take.json"));
  const take=JSON.parse(bytes);
  assert.ok(take.complete && take.rate===48000 && take.count===8736000 &&
    take.kelvin===(id==="warm"?293.15:273.15) && take.keys.length===164);
  assert.ok(take.bars.length===59 && take.bars[0]===0 && take.bars.every((f,j)=>!j||f>take.bars[j-1]));
  const build={keys:take.keys,events:take.events,positions:take.positions,capped:take.capped,bars:take.bars,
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
  index[id]=digest(bytes);
  writeFileSync(resolve(dest,"take.json"),bytes);
  files.push(id+"/take.json");
  for(const key of take.keys) {
    const rank=Math.floor(+key/128);
    assert.ok(rank<=6 && rank>=0 && take.capped.includes(key)===(rank===2));
    assert.deepEqual(take.events[key],take.events[+key%384]);
    const [a,b,sha]=take.episodes[key];
    const file="p"+key+".bin";
    const bytes=readFileSync(resolve(dir,file));
    assert.equal(digest(bytes),sha);
    const page=gunzipSync(bytes);
    assert.equal(page.length,316+(b-a)*142);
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
    } else assert.equal(digest(data),take.audio[name]);
    writeFileSync(resolve(dest,file),data);
    files.push(id+"/"+file);
  }
}
assert.ok(index.warm);
const {output}=await build({
  root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  define:{__ORGAN__:JSON.stringify(index)},
  build:{write:false,outDir,emptyOutDir:false,rollupOptions:{input:resolve(root,"organ.html")}},
});
assert.ok(output.some(o=>o.type==="chunk" && Object.keys(o.modules)
  .some(f=>f.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))),"franken_threed missing");
for(const o of output) {
  const name=o.fileName==="organ.html"?"index.html":o.fileName;
  files.push(name);
  const file=resolve(outDir,name);
  mkdirSync(dirname(file),{recursive:true});
  writeFileSync(file,o.type==="chunk"?o.code:o.source);
}
copyFileSync(resolve(root,"../../../franken_threed/LICENSE"),resolve(outDir,"LICENSE.txt"));
console.log(JSON.stringify([...files,"LICENSE.txt"]));
