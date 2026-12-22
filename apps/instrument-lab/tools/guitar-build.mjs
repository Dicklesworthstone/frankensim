// Standalone route. Supply a fresh output directory. No reference recordings
// or rendered audio enter it. Content key covers model, solver and states.
import {build} from "vite";
import {createHash} from "node:crypto";
import {gzipSync} from "node:zlib";
import {mkdirSync,readFileSync,writeFileSync,copyFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {resolve} from "node:path";
import {Guitar,variants,INTERVAL,instrument,baseName} from "../src/guitar-engine.js";

const root=fileURLToPath(new URL("../",import.meta.url));
const [json,wasm,takes,site]=process.argv.slice(2);
const outDir=resolve(site);
const files={"assembly.json":readFileSync(json),"guitar.wasm":readFileSync(wasm)};
const a=JSON.parse(files["assembly.json"]), mod=new WebAssembly.Module(files["guitar.wasm"]);
const hash=createHash("sha256");
const pack=8,groups={};
for(const name of variants) {
  const bytes=readFileSync(resolve(takes,name+".bin"));
  const bank=new Guitar(mod,instrument(a,name),baseName(name));
  if(bytes.length!==bank.state.byteLength*Math.ceil(a.player.samples/INTERVAL))
    throw Error("Incomplete "+name+" solve");
  // Verify state identity on both sides of the first attack.
  bank.solve(3*INTERVAL,()=>{});
  if(!Buffer.from(bank.save().buffer).equals(bytes.subarray(3*bank.state.byteLength,4*bank.state.byteLength)))
    throw Error("Solve does not match inputs for "+name);
  // Keep the full bank for replay. Serve independently decodable
  // groups so a late attack needs no preceding samples over the wire.
  files[name+".bin"]=gzipSync(bytes);
  const stride=bank.state.byteLength;
  for(let i=0;i*stride<bytes.length;i+=pack)
    groups[name+"."+pack+"."+i+".bin"]=gzipSync(bytes.subarray(i*stride,(i+pack)*stride));
  // Resolve joint angles once. Different JS engines can disagree by
  // an ulp in trigonometry, enough to change a sample after contact.
  files[name+".json"]=JSON.stringify(bank.events);
}
for(const bytes of Object.values(files))hash.update(bytes);
const key="solve-"+hash.digest("hex").slice(0,16);
Object.assign(files,groups);
// Keep the complete, content-addressed assembly available. A browser
// only needs the room paths for the body it is actually playing.
for(const [prefix,plan] of [["",a],["ten-",a.ten]]){
  for(const body of ["wood","gold"]){
    const bank=plan[body],file=prefix+body+".room.json";
    files[file]=JSON.stringify(bank.arrivals);
    bank.arrivals=file;
  }
}
files["instruments.json"]=JSON.stringify(a);
mkdirSync(outDir);
mkdirSync(resolve(outDir,key));
for(const [title,bytes] of Object.entries(files))writeFileSync(resolve(outDir,key,title),bytes,{flag:"wx"});
await build({configFile:false,root,base:"./",publicDir:false,
  define:{__GUITAR_BASE__:JSON.stringify("./"+key+"/"),__GUITAR_PACK__:String(pack)},
  build:{outDir,emptyOutDir:false,rolldownOptions:{input:resolve(root,"guitar.html")}}});
// The two link previews show the WebGPU body view and 856 samples of
// studio pressure at 2.134 s. Crawlers need absolute URLs in the HTML.
for(const name of ["classical-guitar-v2.jpg","classical-guitar-wide-v2.jpg"]){
  copyFileSync(resolve(root,"share/classical-guitar",name),resolve(outDir,"assets",name));
}
writeFileSync(resolve(outDir,"index.html"),readFileSync(resolve(outDir,"guitar.html")),{flag:"wx"});
