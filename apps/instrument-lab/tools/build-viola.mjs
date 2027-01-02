// node tools/build-viola.mjs NEW_SITE WOOD_PAGES [GOLD_PAGES [DAMPED_PAGES]] [--live SETUP_DIR WASM]
// Only solver outputs and the three printed pages enter the site.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync, gunzipSync } from "node:zlib";
import { build } from "vite";
import { shareTags } from "../cloudflare/studios.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const data = resolve(root, "../../data/instruments");
const [site,...sources] = process.argv.slice(2);
const flag = sources.indexOf("--live");
const live = flag<0 ? null : sources.splice(flag);
if(live)assert.equal(live.length,3,"--live needs a model directory and fs_sliding_spans.wasm");
assert(site && sources.length > 0 && sources.length <= 3, "Specify a new site directory and the solved takes");
const outDir = resolve(site,"viola");
mkdirSync(resolve(site), {recursive:true});
mkdirSync(outDir);
const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const put = (file, bytes) => {
  assert(bytes.length < 25*1024*1024, "Oversize asset " + file);
  writeFileSync(resolve(outDir,file),bytes,{flag:"wx"});
};
const named = (stem, ext, bytes) => {
  const name = stem+"-"+sha(bytes).slice(0,ext==="mp3"?64:20)+"."+ext;
  put(name,bytes);
  return name;
};
const takes = {};
const shell = named("cassavetti","pak",gzipSync(readFileSync(resolve(data,
  "geometry/viola-cassavetti-1727-shell/shell-assembly-h6.5.tsv"))));
const pages = [1,2,3].map(i=>named("simrock-"+i,"png",readFileSync(resolve(data,
  "phrases/brahms120-1/page-"+i+".png"))));

let clock, instrument;
for(const [index,path] of sources.entries()){
  const read = file => readFileSync(resolve(path,file));
  const key = ["wood","gold","damped"][index];
  const take = JSON.parse(read("index.json"));
  assert.equal(take.gold,key==="gold");
  assert.equal(take.rate,96000);
  assert.equal(take.seconds,519);
  assert.equal(take.bars.length,237);
  assert.equal(take.stride,48);
  assert.equal(take.step,16);
  assert([1,3].includes(take.mics.length));
  const pitches = take.notes.map(([a,b,i,n])=>[a,b,take.tuning[i]+n]);
  clock ??= [take.bars,pitches,take.mics.length];
  assert.deepEqual([take.bars,pitches,take.mics.length],clock,"Different score or listening positions");
  const count = Math.ceil(take.seconds/take.chunk);
  const bin = (name, hash) => {
    const bytes = read(name+".pak");
    assert.equal(sha(gunzipSync(bytes)),hash,"Stale "+name);
    return named(key+"-"+name,"pak",bytes);
  };
  const parts = (field,prefix) => {
    assert.equal(field.length,count);
    return field.map((hash,i)=>bin(prefix+i,hash));
  };
  take.files = {motion:parts(take.motion,"motion"), player:parts(take.player,"hands"),
    traces:parts(take.traces,"trace"), bands:parts(take.bands,"bands"), modes:bin("modes",take.modes)};
  take.mics = take.mics.map((file,i)=>named(key+"-ear"+i,"mp3",read(file)));
  if(!index&&live){
    const setup = readFileSync(resolve(live[1],"setup.json"));
    const options = JSON.parse(setup);
    const material = readFileSync(resolve(live[1],"model.bin"));
    const wasm = readFileSync(resolve(live[2]));
    assert(WebAssembly.validate(wasm));
    assert.deepEqual(options.tuning,take.tuning);
    assert.deepEqual(options.bridge,take.bridge);
    assert.equal(material.length,options.cardBytes+8*2*options.frames*4);
    instrument = {
      setup:named("desk","json",setup),model:named("ports","bin",material),
      wasm:named("spans","wasm",wasm),rest:take.files.player[0],digest:take.player[0],
      duration:1000*take.chunk,phrase:take.notes.filter(n=>n[0]<take.bars[8])
    };
  }
  takes[key] = named(key,"json",Buffer.from(JSON.stringify(take)));
}
put("favicon.svg",readFileSync(resolve(root,"public/favicon.svg")));
const share = file => readFileSync(resolve(root,"share/viola",file));
const card = JSON.parse(share("meta.json"));
for(const kind of ["opengraph","twitter"]){
  card[kind] = named(kind+"-image","png",share(kind+"-image.png"));
}
const catalog = {takes,pages,shell,live:!!live};
const playCard = {...card,title:"Play the viola · FrankenSim",
  description:"Bow a simulated viola in real time with your fingers, keyboard or MIDI controller."};
const input = [resolve(root,"viola.html")];
if(live)input.push(resolve(root,"viola-play.html"));
await build({
  root, publicDir:false, configFile:false, base:"./",
  plugins:[{name:"viola-card",transformIndexHtml(html,ctx){
    const playing = ctx.filename.endsWith("viola-play.html");
    const tagged = html.replace(/<meta name="description"[^>]*>/,playing ?
      shareTags("viola",playCard,"play/") : shareTags("viola",card));
    return playing ? tagged.replaceAll('"./assets/','"../assets/') : tagged;
  }}],
  define: { __VIOLA__: JSON.stringify(catalog), __VIOLA_LIVE__: JSON.stringify(instrument??null) },
  build:{outDir, emptyOutDir:false, target:"es2022", reportCompressedSize:false,
    rollupOptions:{input}}
});
assert(readdirSync(resolve(outDir,"assets")).some(name=>name.startsWith("three_renderer-")),
  "The studio requires the adjacent franken_threed renderer");
put("index.html",readFileSync(resolve(outDir,"viola.html")));
if(live){
  mkdirSync(resolve(outDir,"play"));
  const page = readFileSync(resolve(outDir,"viola-play.html"),"utf8");
  assert(!page.includes('"./assets/'));
  put("play/index.html",Buffer.from(page));
}
writeFileSync(resolve(site,".assetsignore"),"**/._*\n**/.DS_Store\n._*\n.DS_Store\n",{flag:"wx"});
writeFileSync(resolve(site,"_headers"),[
  "/viola/*",
  "  X-Content-Type-Options: nosniff",
  "  Referrer-Policy: strict-origin-when-cross-origin",
  "  Permissions-Policy: microphone=(), camera=()",
  "/viola/assets/*",
  "  Cache-Control: public, max-age=31536000, immutable",
  ""
].join("\n"),{flag:"wx"});
console.log("Viola",outDir,takes);
