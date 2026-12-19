// One directory per export. Keep the comparison tap and the stage on the
// same audio clock, even on hosts with a per-asset size limit.
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
import { readFileSync, mkdirSync, writeFileSync, copyFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";

const root = fileURLToPath(new URL("../",import.meta.url));
const folder = process.argv.includes("--folder");
const portable = folder || process.argv.includes("--portable");
const family = process.argv.find(a=>a.startsWith("--explorer="))?.slice("--explorer=".length);
const [out, wound, solid] = process.argv.slice(2).filter(arg=>!arg.startsWith("--"));
if(family && (portable||!solid))throw Error("Explorer requires both complete takes and separate assets");
const digest = data => createHash("sha256").update(data).digest("hex");
const geo = resolve(root,"../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026");
const shell = digest(readFileSync(resolve(geo,"shell-assembly-h6.tsv")));
const score = digest(readFileSync(resolve(root,"../../data/instruments/phrases/bwv1004.tsv")));
const site = family?resolve(out,"violin"):resolve(out);
const embedded = [];
const emitted = new Set();
mkdirSync(resolve(site,"assets"),{recursive:true});
function asset(data) {
  const sha = digest(data), url = "./assets/"+sha+(folder?".js":".bin");
  if(emitted.has(sha))return {url,sha};
  emitted.add(sha);
  // A local folder can open on file: without fetching sibling binary
  // URLs. Let the browser parse just the requested pages, even offline.
  const content=folder?'document.currentScript.payload="'+data.toString("base64")+'";':data;
  writeFileSync(resolve(site,url),content,{flag:"wx"});
  if(portable&&!folder)embedded.push({sha,data});
  return {url,sha};
}
function chunks(data, size, zip=false){
  const blocks=[];
  for(let start=0;start<data.length;start+=size){
    const part=data.subarray(start,start+size);
    blocks.push(zip?{...asset(gzipSync(part,{level:3})),length:part.length}:asset(part));
  }
  return blocks;
}
let first;
const catalog = (solid ? [wound,solid] : [wound]).map((folder,i)=>{
  const audio=readFileSync(resolve(folder,"take.flac")), bytes=readFileSync(resolve(folder,"field.bin"));
  const offset=8+bytes.readUInt32LE(4);
  const m=JSON.parse(bytes.toString("utf8",8,offset));
  const gallery=readFileSync(resolve(folder,"gallery.flac")),scope=readFileSync(resolve(folder,"scope.bin"));
  const box=readFileSync(resolve(folder,"box.flac")),cycles=readFileSync(resolve(folder,"cycles.bin"));
  const windowBytes=(3840*(44+m.modes)+4608*48)*4;
  if(bytes.toString("ascii",0,4)!=="VIO5" || digest(box)!==m.box || digest(cycles)!==m.windows ||
     m.seats.length!==3 || m.limits.length!==15 || cycles.length!==windowBytes*m.cycles.length ||
     m.cycles.some(([bar,n])=>n<0 || n%3840 || n+3840>m.samples || n/96<m.bars[bar-1] ||
       (n+3840>m.bars[bar]*96 && !(bar===257 && n>=m.bars[257]*96))) ||
     m.board!==true || m.volume?.holes?.length!==2 || digest(audio)!==m.audio || digest(gallery)!==m.gallery ||
     scope.toString("hex",0,32)!==digest(bytes) || scope.length!==32+m.samples/16*16 ||
     m.geometry!==shell || m.score!==score || m.steel!==Boolean(i) || m.rate!==96000 ||
     (solid && m.bars.length!==258) || m.samples!==96*(m.bars.at(-1)+5000) ||
     bytes.length!==offset+m.vertices*48+m.nodes*m.modes*12+m.modes*m.directions.length*4+
       (216+2*m.modes)*Math.ceil(m.samples/960))
    throw Error("Invalid or mismatched violin performance");
  if(first && (first.basis!==m.basis || first.order!==m.order || first.drive===m.drive ||
     first.scale!==m.scale || first.box===m.box || first.gallery===m.gallery || JSON.stringify(first.cycles)!==JSON.stringify(m.cycles) || first.contacts===m.contacts ||
     JSON.stringify(first.notes)!==JSON.stringify(m.notes) ||
     !first.hands || m.hands!==first.hands || first.audio===m.audio || first.ports===m.ports ||
     JSON.stringify(first.bars)!==JSON.stringify(m.bars))) throw Error("Incompatible comparison");
  first=m;
  return {field:chunks(bytes,12<<20,true),hash:digest(bytes),
    blocks:[chunks(audio,16<<20),chunks(gallery,16<<20),chunks(box,16<<20)],audio:m.audio,gallery:m.gallery,box:m.box,
    cycles:chunks(cycles,windowBytes,true),pages:chunks(scope.subarray(32),6000*16*8,true)};
});
const bundle = await build({root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  define:{__VIOLIN__:JSON.stringify(catalog)},
  build:{outDir:site,emptyOutDir:false,write:false,assetsInlineLimit:portable?1000000:4096,rollupOptions:{input:resolve(root,"violin.html"),
    output:portable?{codeSplitting:false}:undefined}}});
if (!bundle.output.some(o=>o.type==="chunk" && Object.keys(o.modules).some(p=>p.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
  throw Error("Missing FrankenThreeD renderer");
for(const o of bundle.output) {
  const path=resolve(site,o.fileName==="violin.html"?"index.html":o.fileName);
  mkdirSync(dirname(path),{recursive:true});
  writeFileSync(path,o.type==="chunk"?o.code:o.source,{flag:"wx"});
}
copyFileSync(resolve(root,"../../../franken_threed/LICENSE"),resolve(site,"franken_threed-LICENSE.txt"));
if(portable){
  const js=bundle.output.filter(o=>o.type==="chunk");
  const css=bundle.output.filter(o=>o.fileName.endsWith(".css"));
  if(js.length!==1 || css.length!==1)throw Error("Expected a single self-contained viewer");
  const path=resolve(site,"Chaconne.html");
  const page=readFileSync(resolve(site,"index.html"),"utf8")
    .replace(/<script [^>]*src="[^"]+"[^>]*><\/script>/g,"")
    .replace(/<link [^>]*href="[^"]+\.css"[^>]*>/g,()=>"<style>"+css[0].source+"</style>")
    .split("</body>")[0];
  writeFileSync(path,page,{flag:"wx"});
  for(const {sha,data} of embedded){
    writeFileSync(path,'<script type="application/octet-stream" id="'+sha+'">'+data.toString("base64")+"</script>\n",{flag:"a"});
  }
  const code=js[0].code.replace(/<\/script/gi,"<\\/script");
  writeFileSync(path,'<script type="module">'+code+"</script></body></html>",{flag:"a"});
}
if(family){
  // Stage only the family document and studio. Consume the public
  // document from the Explorer build, never the private lab dataset.
  const doc=JSON.parse(readFileSync(resolve(family),"utf8"));
  if(doc.id!=="violin")throw Error("Expected the Explorer violin document");
  doc.studio={label:"Chaconne",heading:"Violin in motion",height:1570,
    title:"Bach’s Chaconne on Il Cannone, with bow, bridge and hall probes"};
  mkdirSync(resolve(out,"data/family"),{recursive:true});
  writeFileSync(resolve(out,"data/family/violin.json"),JSON.stringify(doc),{flag:"wx"});
}
console.log("Built",site,catalog.length,"take(s)");
