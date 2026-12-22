// node tools/build-drum-kit.mjs FRESH_DIRECTORY KIT_ENGINE
// Supply engine.js, engine_bg.wasm and engine_levels.json from one measured build.
import {createHash} from "node:crypto";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {dirname,join,resolve} from "node:path";
import {fileURLToPath} from "node:url";
import {build} from "vite";
import {shareTags} from "../cloudflare/studios.mjs";
import {build as buildCards} from "./studios-build.mjs";

const [out,engine]=process.argv.slice(2);
if(!out||!engine)throw Error("Usage: node tools/build-drum-kit.mjs FRESH_DIRECTORY KIT_ENGINE");
const root=resolve(dirname(fileURLToPath(import.meta.url)),"..");
const sha=bytes=>createHash("sha256").update(bytes).digest("hex");
const live=new Map();
for(const file of ["mix-worklet.js","lane.js","gas-sources.js","kit/levels.js","kit/worker.js"])
  live.set(file,readFileSync(join(root,"public/live",file)));
for(const file of ["engine.js","engine_bg.wasm","engine_levels.json"])
  live.set("kit/"+file,readFileSync(join(engine,file)));
const levels=JSON.parse(live.get("kit/engine_levels.json").toString());
if(levels.wasmSha256!==sha(live.get("kit/engine_bg.wasm"))||levels.snarePreloadSettled!==true)
  throw Error("Measure the settled kit with this exact WebAssembly build first.");
for(const piece of ["kick","snare","snare-off","tom-12","tom-14","hihat-closed","crash","ride"])
  if(!(levels.pieces?.[piece]?.[levels.reference]?.level>0))throw Error("Missing reference level for "+piece);

// A tab can first start the kit long after it loaded the page.
const version=sha(JSON.stringify([...live].map(([name,bytes])=>[name,sha(bytes)]))).slice(0,16);
mkdirSync(out);
const card=buildCards(out,["drum-kit"])["drum-kit"];
if(!card)throw Error("Missing drum kit share images or words.");
function emit(file,data){
  const dest=join(out,file);
  mkdirSync(dirname(dest),{recursive:true});
  writeFileSync(dest,data,{flag:"wx"});
}
emit(".assetsignore","**/._*\n**/.DS_Store\n._*\n.DS_Store\n/cards.json\n");
for(const [file,bytes] of live)emit("drum-kit/live/"+version+"/"+file,bytes);
const bundle=await build({
  root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  plugins:[{name:"drum-kit-card",transformIndexHtml(html){
    return html.replace("</head>",shareTags("drum-kit",card)+"\n</head>");
  }}],
  define:{"import.meta.env.VITE_LIVE_VERSION":JSON.stringify(version)},
  build:{write:false,rollupOptions:{input:join(root,"drum-kit.html")}}
});
for(const item of bundle.output)
  emit("drum-kit/"+(item.fileName==="drum-kit.html"?"index.html":item.fileName),
    item.type==="chunk"?item.code:item.source);
emit("_headers",`/drum-kit/
  Cache-Control: no-cache
/drum-kit/assets/*
  Cache-Control: public, max-age=31536000, immutable
/drum-kit/live/*
  Cache-Control: public, max-age=31536000, immutable
`);
console.log("Drum kit",join(out,"drum-kit"),"live/"+version);
