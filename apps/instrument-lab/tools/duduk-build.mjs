// Build only the duduk, using a fresh output directory and three complete
// solver exports. A change of recording or probe pages changes the manifest.
import { build } from "vite"
import { constants, copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { createHash } from "node:crypto"
import { dirname, resolve, join } from "node:path"
import { fileURLToPath } from "node:url"
import { packPage } from "./duduk-pack.mjs"

const root=resolve(dirname(fileURLToPath(import.meta.url)),"..")
const [out,wasm,...sets]=process.argv.slice(2)
if(sets.length!==3||!wasm||!out||existsSync(out))throw Error("Expected a new output directory, WASM, low, A and gold export directories")
const hash=path=>createHash("sha256").update(readFileSync(path)).digest("hex")
const copy=(source,dest)=>copyFileSync(source,dest,constants.COPYFILE_EXCL|constants.COPYFILE_FICLONE)
const score=hash(resolve(root,"../../data/instruments/phrases/duduk.tsv"))
const bundles={}
for(const [i,id] of ["low","a","gold"].entries()){
  const path=join(sets[i],"index.json")
  const take=JSON.parse(readFileSync(path))
  if(take.instrument!==id||take.scoreHash!==score||take.seconds!==424||take.pages.length!==212||
    take.score.length!==31||take.playerWidth!==140||take.fingerContacts?.length!==10||
    !take.tongueContacts?.length)
    throw Error("Stale score or incomplete export "+id)
  bundles[id]=hash(path)
}
await build({root,configFile:false,base:"./",publicDir:false,
  define:{"import.meta.env.DUDUK_SETS":JSON.stringify(bundles),"import.meta.env.DUDUK_WASM":JSON.stringify(hash(wasm))},
  build:{outDir:resolve(out),target:"es2022",emptyOutDir:false,rollupOptions:{input:join(root,"duduk.html")}}})
copy(join(out,"duduk.html"),join(out,"index.html"))
if(resolve(out).endsWith("/duduk"))writeFileSync(join(out,"../_headers"),
  "/duduk/*\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n",{flag:"wx"})
copy(wasm,join(out,"wind.wasm"))
for(const [i,id] of ["low","a","gold"].entries()){
  const dest=join(out,id)
  mkdirSync(dest)
  const m=JSON.parse(readFileSync(join(sets[i],"index.json")))
  for(const [filename,sha] of [["index.json",bundles[id]],...m.pages.map((digest,j)=>[j+".bin",digest]),
    ...["centre","reed","foot","direct","audience"].map(s=>[s+".flac",m.audio[s]])]){
    const source=join(sets[i],filename)
    if(hash(source)!==sha)throw Error("Mismatched "+id+"/"+filename)
    if(filename.endsWith(".bin"))
      writeFileSync(join(dest,filename.replace("bin","pack")),await packPage(readFileSync(source)),{flag:"wx"})
    else copy(source,join(dest,filename))
  }
}
const method=resolve(root,"../../data/instruments/phrases/duduk.md")
if(existsSync(method))copy(method,join(out,"method.md"))
const image=join(root,"share/duduk/duduk.jpg")
if(existsSync(image))copy(image,join(out,"duduk.jpg"))
