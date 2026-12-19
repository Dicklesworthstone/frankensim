// One directory per export. Keep the comparison tap and the stage on the
// same audio clock, even on hosts with a per-asset size limit.
import { createHash } from "node:crypto";
import { readFileSync, mkdirSync, writeFileSync, copyFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";

const root = fileURLToPath(new URL("../",import.meta.url));
const portable = process.argv.includes("--portable");
const [out, wound, solid] = process.argv.slice(2).filter(arg=>arg!=="--portable");
const digest = data => createHash("sha256").update(data).digest("hex");
const geo = resolve(root,"../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026");
const shell = digest(readFileSync(resolve(geo,"shell-assembly-h6.tsv")));
const score = digest(readFileSync(resolve(root,"../../data/instruments/phrases/bwv1004.tsv")));
const site = resolve(out);
const embedded = [];
mkdirSync(resolve(site,"assets"),{recursive:true});
function asset(data) {
  const sha = digest(data), url = "./assets/"+sha+".bin";
  writeFileSync(resolve(site,url),data,{flag:"wx"});
  if(portable)embedded.push({sha,data});
  return {url,sha};
}
let first;
const catalog = (solid ? [wound,solid] : [wound]).map((folder,i)=>{
  const audio=readFileSync(resolve(folder,"take.flac")), bytes=readFileSync(resolve(folder,"field.bin"));
  const offset=8+bytes.readUInt32LE(4);
  const m=JSON.parse(bytes.toString("utf8",8,offset));
  if(bytes.toString("ascii",0,4)!=="VIO1" || digest(audio)!==m.audio ||
     m.geometry!==shell || m.score!==score || m.steel!==Boolean(i) || m.rate!==96000 ||
     (solid && m.bars.length!==258) || m.samples!==96*(m.bars.at(-1)+1800) ||
     bytes.length!==offset+m.vertices*48+216*Math.ceil(m.samples/960))
    throw Error("Invalid or mismatched violin performance");
  if(first && (first.basis!==m.basis || first.order!==m.order || first.drive===m.drive ||
     !first.hands || m.hands!==first.hands || first.audio===m.audio || first.ports===m.ports ||
     JSON.stringify(first.bars)!==JSON.stringify(m.bars))) throw Error("Incompatible comparison");
  first=m;
  const blocks=[], size=16<<20;
  for(let start=0;start<audio.length;start+=size) blocks.push(asset(audio.subarray(start,start+size)));
  return {field:asset(bytes),blocks,audio:m.audio};
});
const bundle = await build({root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  define:{__VIOLIN__:JSON.stringify(catalog)},
  build:{outDir:site,emptyOutDir:false,write:false,rollupOptions:{input:resolve(root,"violin.html"),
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
console.log("Built",site,catalog.length,"take(s)");
