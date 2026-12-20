// Standalone route. Supply a fresh output directory. No reference recordings
// or rendered audio enter it. Content key covers model, solver and states.
import {build} from "vite";
import {createHash} from "node:crypto";
import {mkdirSync,readFileSync,writeFileSync,copyFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {resolve} from "node:path";
import {Guitar,variants,INTERVAL,instrument,baseName} from "../src/guitar-engine.js";

const root=fileURLToPath(new URL("../",import.meta.url));
const [json,wasm,takes,site]=process.argv.slice(2);
const outDir=resolve(site);
const files={"assembly.json":json,"guitar.wasm":wasm};
const a=JSON.parse(readFileSync(json)), mod=new WebAssembly.Module(readFileSync(wasm));
const hash=createHash("sha256");
for(const name of variants) {
  const file=files[name+".bin"]=resolve(takes,name+".bin");
  const bytes=readFileSync(file);
  const bank=new Guitar(mod,instrument(a,name),baseName(name));
  if(bytes.length!==bank.state.byteLength*Math.ceil(a.player.samples/INTERVAL))
    throw Error("Incomplete "+name+" solve");
  // Verify state identity on both sides of the first attack.
  bank.solve(3*INTERVAL,()=>{});
  if(!Buffer.from(bank.save().buffer).equals(bytes.subarray(3*bank.state.byteLength,4*bank.state.byteLength)))
    throw Error("Solve does not match inputs for "+name);
}
for(const file of Object.values(files))hash.update(readFileSync(file));
const key="solve-"+hash.digest("hex").slice(0,16);
mkdirSync(outDir);
mkdirSync(resolve(outDir,key));
for(const [title,file] of Object.entries(files))copyFileSync(file,resolve(outDir,key,title));
await build({configFile:false,root,base:"./",publicDir:false,
  define:{__GUITAR_BASE__:JSON.stringify("./"+key+"/")},
  build:{outDir,emptyOutDir:false,rolldownOptions:{input:resolve(root,"guitar.html")}}});
// The two link previews show the WebGPU body view and 856 samples of
// studio pressure at 2.134 s. Crawlers need absolute URLs in the HTML.
for(const name of ["classical-guitar-v1.jpg","classical-guitar-wide-v1.jpg"]){
  copyFileSync(resolve(root,"share/classical-guitar",name),resolve(outDir,"assets",name));
}
writeFileSync(resolve(outDir,"index.html"),readFileSync(resolve(outDir,"guitar.html")),{flag:"wx"});
