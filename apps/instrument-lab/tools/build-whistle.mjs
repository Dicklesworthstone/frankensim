// node tools/build-whistle.mjs OUT publishes the reviewed performance.
// Add --control for the earlier free-field experiment from a fresh solve.
import {build} from "vite";
import {fileURLToPath} from "node:url";
import {dirname,resolve} from "node:path";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {gzipSync} from "node:zlib";
import {heads} from "../src/tin-whistle/head.mjs";
import {instrument,performanceCard,solve} from "../src/tin-whistle/take.ts";
import {score,player} from "../src/tin-whistle/jig.ts";

if(!process.argv[2]||process.argv.length>4||(process.argv[3]&&process.argv[3]!=="--control"))
  throw Error("Usage: node tools/build-whistle.mjs OUT [--control]");
if(process.argv[3]==="--control")await original();
else await import("./whistle-bundle.mjs");

async function original(){
const root=fileURLToPath(new URL("../",import.meta.url));
const outDir=resolve(process.argv[2]);
const files=[];
function emit(name,data) {
  const path=resolve(outDir,name);
  mkdirSync(dirname(path),{recursive:true});
  writeFileSync(path,data);
  files.push(name);
}
const hash=data=>createHash("sha256").update(data).digest("hex");
function asset(kind,data) {
  const sha256=hash(data);
  const url="assets/"+kind+"-"+sha256+".bin";
  const zipped=gzipSync(data,{level:3});
  if(zipped.length>=25*1024*1024) throw Error("Worker asset too large");
  emit(url,zipped);
  return {url:"./"+url,sha256,bytes:data.length};
}
const card=performanceCard(readFileSync(resolve(root,
  "../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim"),"utf8"));
const wasm=readFileSync(resolve(root,"src/tin-whistle/aeroacoustic.wasm"));
const module=new WebAssembly.Module(wasm);
const source=instrument(module,card,"breath");
const notes=score(source.keys);
const commands=player(notes);
const program={
  notes,ticks:commands.length,card:hash(card),solver:hash(wasm),
  commands:hash(JSON.stringify(commands)),heads:asset("head",heads(card,source.geometry)),
};
for(const variant of ["breath","ambient"]) {
  const device=variant==="breath"?source:instrument(module,card,variant);
  const {pcm,fields}=solve(device,commands);
  program[variant]=asset(variant,Buffer.concat([device.geometry,pcm,fields].map(
    a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength))));
}
const bundle=await build({
  root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  define:{__WHISTLE__:JSON.stringify(program)},
  build:{outDir,target:"es2022",emptyOutDir:false,write:false,
    rollupOptions:{input:resolve(root,"whistle.html")}},
});
if(!bundle.output.some(o=>o.type==="chunk" &&
    Object.keys(o.modules).some(p=>p.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
  throw Error("Missing franken_threed sibling renderer");
for(const item of bundle.output) emit(item.fileName==="whistle.html"?"index.html":item.fileName,
  item.type==="chunk"?item.code:item.source);
emit("franken_threed-LICENSE.txt",readFileSync(resolve(root,"../../../franken_threed/LICENSE")));
emit("favicon.svg",readFileSync(resolve(root,"public/favicon.svg")));
console.log(JSON.stringify(files));
}
