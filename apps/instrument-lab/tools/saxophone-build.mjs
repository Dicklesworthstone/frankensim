// A self-contained Vite build at /saxophone/. No other studio's files
// are served from this worker. Each performance names its own content.
import {build} from "vite";
import {createHash} from "node:crypto";
import {existsSync,readFileSync,copyFileSync,mkdirSync,writeFileSync,constants} from "node:fs";
import {dirname,join,resolve} from "node:path";
import {fileURLToPath} from "node:url";

const root=resolve(dirname(fileURLToPath(import.meta.url)),"..");
const [output,takes,engine,room]=process.argv.slice(2);
if(!output||!takes||existsSync(output))throw Error("Usage: saxophone-build.mjs NEW_DIR/saxophone PACKED_TAKES [WASM [PATHS]]");
const out=resolve(output);
const hash=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
const copy=(a,b)=>copyFileSync(a,b,constants.COPYFILE_EXCL|constants.COPYFILE_FICLONE);
const versions={},files=[];
for(const k of ["brass","gold","shut"]){
  const dir=join(takes,k),manifest=join(dir,"take.json");
  const m=JSON.parse(readFileSync(manifest,"utf8"));
  if(m.kind!==k||m.seconds!==44||m.rate!==48000||
      hash(join(root,"tools/saxophone.py"))!==m.player||
      hash(join(root,"../../data/instruments/phrases/saxophone-mercutio.tsv"))!==m.score)
    throw Error("Wrong take for "+k);
  versions[k]=hash(manifest);
  files.push([manifest,versions[k]+".json"]);
  function file(name,sha){
    const source=join(dir,name);
    if(hash(source)!==sha)throw Error("Stale page "+source);
    files.push([source,sha+name.slice(name.lastIndexOf("."))]);
  }
  for(const [seat,sha] of Object.entries(m.audio))file(seat+".flac",sha);
  for(const p of ["overview","air","tip","column"])m[p].files.forEach((sha,i)=>file(p+i+".gzbin",sha));
}
if(engine){
  versions.wasm=hash(engine);files.push([engine,versions.wasm+".wasm"]);
  if(room){
    versions.room=hash(room);files.push([room,versions.room+".f32"]);
  }
}
await build({root,configFile:false,base:"./",publicDir:false,define:{"import.meta.env.SAX_TAKES":JSON.stringify(versions)},
  build:{target:"es2022",outDir:out,emptyOutDir:false,rollupOptions:{input:join(root,"saxophone.html")}}});
copy(join(out,"saxophone.html"),join(out,"index.html"));
mkdirSync(join(out,"takes"));
for(const [src,file] of files){
  const dest=join(out,"takes",file);
  if(!existsSync(dest))copy(src,dest);
}
const note=join(root,"../../data/instruments/phrases/saxophone-mercutio.md");
if(existsSync(note))copy(note,join(out,"method.md"));
const image=join(root,"share/saxophone/mercutio.jpg");
if(existsSync(image))copy(image,join(out,"mercutio.jpg"));
writeFileSync(join(out,"../_headers"),"/saxophone/takes/*\n  Cache-Control: public, max-age=31536000, immutable\n",{flag:"wx"});
