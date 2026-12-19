// Build only the instrument-tests embed. Don't touch the rest of the Lab
// or include assets from a previous build in the Worker upload.
import { build } from "vite";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { accessSync, copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
const root = fileURLToPath(new URL("../",import.meta.url));
const outDir = resolve(process.argv[2]);
const sibling = resolve(root,"../../..","franken_threed");
for (const name of ["cello-stroke.bin","cello-rocking.bin","cello-bridge.bin"])
  accessSync(resolve(root,"src",name));
for (const name of ["cello-prelude.bin","cello-prelude.mp3","cello-centre.flac","cello-air-stroke.bin","cello-air-prelude.bin","cello-modes.bin","cello-power.bin"])
  accessSync(resolve(root,"src/cello-performance",name));
for (const folder of ["gold","shared"])
  for (const name of ["cello-prelude.bin","cello-prelude.mp3","cello-centre.flac","cello-air-prelude.bin","cello-modes.bin","cello-power.bin",
                      folder==="gold" ? "cello-bridge.bin" : "cello-contacts.bin"])
    accessSync(resolve(root,"src/cello-performance",folder,name));
// Keep the original signed samples and scales. Include the extra second
// on either side used by Spectrum, plus the centred FFT and travel delays.
const pages=[];
function emit(name,bytes){
  const hash=createHash("sha256").update(bytes).digest("hex").slice(0,20);
  const file="assets/"+name+"-"+hash+".bin";
  writeFileSync(resolve(outDir,file),bytes);
  pages.push(file);
  return "./"+file;
}
mkdirSync(resolve(outDir,"assets"),{recursive:true});
const pageIndex={};
for(const folder of ["","gold","shared"]){
  const source=readFileSync(resolve(root,"src/cello-performance",folder,"cello-air-prelude.bin"));
  const base=8+source.readUInt32LE(4);
  const meta=JSON.parse(source.toString("utf8",8,base));
  if(source.toString("ascii",0,4)!=="ACF3" || meta.rate!==12000 ||
     meta.count%2 || source.length!==base+7*meta.count)throw new Error("Invalid ACF3 export");
  const step=4*meta.rate, pad=13200, urls=[];
  const take=readFileSync(resolve(root,"src/cello-performance",folder,"cello-prelude.bin"));
  if(createHash("sha256").update(take).digest("hex")!==meta.take)
    throw new Error("Pressure grid does not match the performance");
  // The CDN serves octet-stream without compression. Preserve the original
  // byte order and hash, including for older browsers using the raw asset.
  const compressed=emit("probes",gzipSync(take));
  for(let at=0;at<meta.count;at+=step){
    const first=Math.max(0,at-pad), end=Math.min(meta.count,at+step+pad);
    const header=Buffer.from(JSON.stringify({...meta,first,count:end-first}));
    const bytes=Buffer.concat([source.subarray(0,8),header,source.subarray(base+first*7,base+end*7)]);
    bytes.writeUInt32LE(header.length,4);
    urls.push(emit("pressure",bytes));
  }
  pageIndex[folder || "wood"]={step,urls,compressed,byteLength:take.byteLength};
}
const bundle = await build({
  root, configFile: false, publicDir: false, base: "./", logLevel: "warn",
  define:{__CELLO_PAGES__:JSON.stringify(pageIndex)},
  build: {
    outDir, emptyOutDir: false, write: false,
    rollupOptions: {input: resolve(root,"cello.html")},
  },
});
const output = bundle.output;
if (!output.some(o => o.type === "chunk" &&
    Object.keys(o.modules).some(path => path.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
  throw new Error("Missing franken_threed sibling renderer");
const files = output.map(item => {
  // /cello/ works both on a local static host and with Worker HTML redirects.
  const name = item.fileName === "cello.html" ? "index.html" : item.fileName;
  const path = resolve(outDir,name);
  mkdirSync(dirname(path),{recursive:true});
  writeFileSync(path,item.type === "chunk" ? item.code : item.source);
  return name;
});
copyFileSync(resolve(sibling,"LICENSE"),resolve(outDir,"franken_threed-LICENSE.txt"));
copyFileSync(resolve(root,"public/favicon.svg"),resolve(outDir,"favicon.svg"));
console.log(JSON.stringify([...files,...pages,"franken_threed-LICENSE.txt","favicon.svg"]));
