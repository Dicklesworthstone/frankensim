// node tools/build-double-bass.mjs NEW_SITE WOOD [GOLD [DAMPED]]
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync, gunzipSync } from "node:zlib";
import { build } from "vite";

const root=fileURLToPath(new URL("../",import.meta.url));
const [site,...sources]=process.argv.slice(2);
assert(site&&sources.length&&sources.length<=3,"Expected a fresh site path and solved pages");
const outDir=resolve(site,"double-bass");
mkdirSync(resolve(site),{recursive:true});
mkdirSync(outDir);
function put(name,data){
  assert(data.length<25*1024*1024,"Oversize file "+name);
  writeFileSync(resolve(outDir,name),data,{flag:"wx"});
  return name;
}
const named=(stem,ext,data)=>put(stem+"-"+createHash("sha256").update(data).digest("hex").slice(0,20)+"."+ext,data);
const shell=named("johannsson","pak",gzipSync(readFileSync(resolve(root,
  "../../data/instruments/geometry/double-bass-johannsson-shell/bass-h19-s2d.tsv"))));
let common;
const takes={};
for(const [index,path] of sources.entries()){
  const key=["wood","gold","quiet"][index];
  const read=f=>readFileSync(resolve(path,f));
  const t=JSON.parse(read("index.json"));
  assert.equal(t.gold,key==="gold");
  assert.equal(t.rate,48000);
  assert.equal(t.phrases.length,43);
  assert(t.seconds>0&&t.seconds%t.page===0);
  const clock=[t.seconds,t.page,t.seats,t.notes,t.plucks,t.tuning,t.scalePa];
  common??=clock;
  assert.deepEqual(clock,common,"Programmes or seats differ");
  const pages=(kind,ext,bytes)=>Array.from({length:t.seconds/t.page},(_,i)=>{
    const name=kind+i;
    const file=read(name+"."+ext);
    if(ext==="gz")assert.equal(gunzipSync(file).length,bytes*t.page);
    else assert.equal(file.toString("ascii",0,4),"fLaC");
    return named(key+"-"+name,ext==="gz"?"pak":ext,file);
  });
  t.files={hand:pages("hand","gz",200*236*4),edge:pages("edge","gz",96000*2)};
  for(const seat of t.seats)t.files[seat]=pages(seat,"flac");
  takes[key]=named(key,"json",Buffer.from(JSON.stringify(t)));
}
put("favicon.svg",readFileSync(resolve(root,"public/favicon.svg")));
await build({
  root,publicDir:false,configFile:false,base:"./",
  define:{__DB_RECITAL__:JSON.stringify({takes,shell})},
  build:{outDir,emptyOutDir:false,target:"es2022",reportCompressedSize:false,
    rollupOptions:{input:resolve(root,"double-bass.html")}}
});
put("index.html",readFileSync(resolve(outDir,"double-bass.html")));
writeFileSync(resolve(site,"_headers"),[
  "/double-bass/*",
  "  X-Content-Type-Options: nosniff",
  "  Referrer-Policy: strict-origin-when-cross-origin",
  "  Permissions-Policy: microphone=(), camera=()",
  "/double-bass/assets/*",
  "  Cache-Control: public, max-age=31536000, immutable",
  ""
].join("\n"),{flag:"wx"});
console.log("Double bass",outDir,takes);
