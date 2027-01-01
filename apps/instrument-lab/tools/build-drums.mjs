// node tools/build-drums.mjs FRESH_DIRECTORY KIT_ENGINE TAKES
// KIT_ENGINE holds engine.js and engine_bg.wasm from one build of crates/fs-surface-live, or is "-" for a page of
// performances without live playing. TAKES holds one folder per performance, as tools/pack_drums.py writes them.
// A performance without a folder is left off the page. Set TAKES to "-" for just the live instruments.
import {execFileSync} from "node:child_process";
import {createHash} from "node:crypto";
import {constants,copyFileSync,existsSync,mkdirSync,readdirSync,readFileSync,writeFileSync} from "node:fs";
import {dirname,join,resolve} from "node:path";
import {fileURLToPath} from "node:url";
import {build} from "vite";
import {shareTags} from "../cloudflare/studios.mjs";
import {build as buildCards} from "./studios-build.mjs";

const [out,engine,takes]=process.argv.slice(2);
if(!out||!engine||!takes)throw Error("Usage: node tools/build-drums.mjs FRESH_DIRECTORY KIT_ENGINE TAKES");
const root=resolve(dirname(fileURLToPath(import.meta.url)),"..");
const sha=bytes=>createHash("sha256").update(bytes).digest("hex");
const key=files=>sha(JSON.stringify([...files].map(([name,bytes])=>[name,sha(bytes)]))).slice(0,16);

const live=new Map(),playable=engine!=="-",liveOnly=takes==="-";
if(liveOnly&&!playable)throw Error("A live-only page needs a kit engine.");
if(playable){
for(const file of ["mix-worklet.js","lane.js","gas-sources.js","kit/levels.js","kit/worker.js"])
  live.set(file,readFileSync(join(root,"public/live",file)));
for(const file of ["engine.js","engine_bg.wasm"])
  live.set("kit/"+file,readFileSync(join(engine,file)));
for(const way of ["fromDescription","fromCards"])if(!live.get("kit/engine.js").toString().includes(way))
  throw Error("This engine lacks "+way+". Build fs-surface-live again.");
}

const works=["half-time-shuffle","bach-timpani","martillo"],editions=["","-gold"];
const packed=new Map(),features=[],metals=[];
if(!liveOnly)for(const work of works)for(const metal of editions){
  const id=work+metal,from=join(takes,id);
  if(!existsSync(from))continue;
  const meta=JSON.parse(readFileSync(join(from,"take.json"),"utf8"));
  if(meta.id!==work||meta.gold!==!!metal)throw Error(`${id} holds the take ${meta.id}${meta.gold?" in gold":""}.`);
  const wanted=new Set(["take.json",...meta.pieces.flatMap(p=>[p.view,...p.audio])]);
  for(const file of readdirSync(from).filter(name=>!name.startsWith(".")).sort()){
    if(!wanted.delete(file))throw Error(`${id} holds a file its take does not name: ${file}`);
    packed.set(`${id}/${file}`,readFileSync(join(from,file)));
  }
  if(wanted.size)throw Error(`${id} lacks ${[...wanted].join(", ")}`);
  if(metal)metals.push(id);else features.push(work);
}
if(!liveOnly&&!features.length)throw Error("No finished take in "+takes);

mkdirSync(out);
const card=!liveOnly&&buildCards(out,["drums"]).drums;
function place(file,put){
  const dest=join(out,file);
  mkdirSync(dirname(dest),{recursive:true});put(dest);
}
const emit=(file,data)=>place(file,dest=>writeFileSync(dest,data,{flag:"wx"}));
// The takes are 100 MB. On a disk that can share blocks between files, a build adds nothing for them. Node 26 cannot
// ask macOS for that (COPYFILE_FICLONE_FORCE: ENOSYS) and writes a full copy; `cp -c` can.
const share=(file,from)=>place(file,dest=>process.platform==="darwin"?execFileSync("/bin/cp",["-c",from,dest]):
  copyFileSync(from,dest,constants.COPYFILE_EXCL|constants.COPYFILE_FICLONE));
emit(".assetsignore","**/._*\n**/.DS_Store\n._*\n.DS_Store\n/cards.json\n");
const version=playable?key(live):"none",solved="takes/"+key(packed)+"/";
for(const [file,bytes] of live)emit(`drums/live/${version}/${file}`,bytes);
for(const file of packed.keys())share("drums/"+solved+file,join(takes,file));
const bundle=await build({
  root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  plugins:[{name:"drums-card",transformIndexHtml(html){
    if(liveOnly)return html.replace(/<meta name="description"[^>]*>/,'<meta name="description" content="Play a session kit, timpani and bongos. Each strike is solved in your browser.">');
    if(!playable)html=html.replace("listener, take the sound apart drum by drum, and play the set.","listener and take the sound apart drum by drum.");
    if(!card)return html;
    // The card brings its own address and description.
    return html.replace(/<link rel="canonical"[^>]*>\n/,"").replace(/<meta name="description"[^>]*>\n/,"")
      .replace("</head>",shareTags("drums",card)+"\n</head>");
  }}],
  define:{
    "import.meta.env.VITE_LIVE_VERSION":JSON.stringify(version),
    "import.meta.env.VITE_DRUM_TAKES":JSON.stringify("./"+solved),
    "import.meta.env.VITE_DRUM_FEATURES":JSON.stringify(features.join(",")),
    "import.meta.env.VITE_DRUM_EDITIONS":JSON.stringify(metals.join(",")),
  },
  build:{write:false,rollupOptions:{input:join(root,"drums.html")}}
});
for(const item of bundle.output)
  emit("drums/"+(item.fileName==="drums.html"?"index.html":item.fileName),
    item.type==="chunk"?item.code:item.source);
// The two policies let the page share memory between the engines' Workers and the sound thread (public/live/lane.js).
emit("_headers",`/drums/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
/drums/
  Cache-Control: no-cache
/drums/assets/*
  Cache-Control: public, max-age=31536000, immutable
/drums/live/*
  Cache-Control: public, max-age=31536000, immutable
/drums/takes/*
  Cache-Control: public, max-age=31536000, immutable
`);
console.log("Drums",join(out,"drums"),liveOnly?"live instruments only":`with ${features.concat(metals).join(", ")}; share card: ${card?"yes":"not yet"}`);
