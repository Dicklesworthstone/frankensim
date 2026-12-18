// Build only the instrument-tests embed. Don't touch the rest of the Lab
// or include assets from a previous build in the Worker upload.
import { build } from "vite";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { accessSync, copyFileSync, mkdirSync, writeFileSync } from "node:fs";
const root = fileURLToPath(new URL("../",import.meta.url));
const outDir = resolve(process.argv[2]);
const sibling = resolve(root,"../../..","franken_threed");
for (const name of ["cello-stroke.bin","cello-rocking.bin","cello-bridge.bin"])
  accessSync(resolve(root,"src",name));
for (const name of ["cello-prelude.bin","cello-prelude.mp3","cello-centre.flac","cello-air-stroke.bin","cello-air-prelude.bin","cello-modes.bin","cello-power.bin"])
  accessSync(resolve(root,"src/cello-performance",name));
for (const name of ["cello-prelude.bin","cello-prelude.mp3","cello-centre.flac","cello-air-prelude.bin","cello-bridge.bin","cello-modes.bin","cello-power.bin"])
  accessSync(resolve(root,"src/cello-performance/gold",name));
const bundle = await build({
  root, configFile: false, publicDir: false, base: "./", logLevel: "warn",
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
console.log(JSON.stringify([...files,"franken_threed-LICENSE.txt","favicon.svg"]));
