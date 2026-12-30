// Build the recital in the cello Worker's /cello/ directory. The playable
// page builds separately under /cello/play/. Both use the same share art.
// "build-cello.mjs OUT gold" builds the gold studio for /cello/gold/ from the
// same page. Its takes are older, so share/cello/gold.json names the body they
// were solved on and what the page says of them.
import { build } from "vite";
import { shareTags } from "../cloudflare/studios.mjs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
const root = fileURLToPath(new URL("../",import.meta.url));
const outDir = resolve(process.argv[2]);
const studio = process.argv[3]==="gold";
const sibling = resolve(root,"../../..","franken_threed");
const performanceDir=resolve(process.env.CELLO_PERFORMANCE_DIR ?? resolve(root,"src/cello-performance"));
// Keep the original signed samples and scales. Include the extra second
// on either side used by Spectrum, plus the centred FFT and travel delays.
const pages=[];
function emit(name,bytes,ext="bin",draft=undefined){
  const hash=createHash("sha256").update(bytes).digest("hex").slice(0,20);
  const file="assets/"+name+"-"+hash+"."+ext;
  if(draft)renameSync(draft,resolve(outDir,file));
  else writeFileSync(resolve(outDir,file),bytes);
  pages.push(file);
  return "./"+file;
}
mkdirSync(resolve(outDir,"assets"),{recursive:true});
const share = file => readFileSync(resolve(root,"share/cello",file));
const card = JSON.parse(share("meta.json"));
const own = studio ? JSON.parse(share("gold.json")) : undefined;
// Say what holds for the studio's own takes. A passage that has moved or changed
// in the page stops the build: it has to be read again for this studio too.
function restate(page){
  for(const {at,through,say} of own.passages){
    const from=page.indexOf(at), last=through ? page.indexOf(through,from) : from;
    if(from<0 || last<0 || page.indexOf(at,from+1)>=0)throw new Error("gold.json does not match the page at: "+at);
    page=page.slice(0,from)+say+page.slice(last+(through ?? at).length);
  }
  return page;
}
if(studio){
  restate(readFileSync(resolve(root,"cello.html"),"utf8"));
  Object.assign(card,own.card);
}
for (const kind of ["opengraph","twitter"]) {
  card[kind]=emit(kind+"-image",share(kind+"-image.png"),"png").slice(2);
}
const pageIndex={};
const assets={};
function asset(path,file){
  const [name,ext]=path.split("/").at(-1).split(".");
  assets["./"+path]=emit(name,readFileSync(file),ext);
}
// WebKit takes the place of a late jump for the end of a bare FLAC file: after
// a jump to 281 of 288 s the piece ended there for good. In an MP4 box the same
// frames play on. Nothing is encoded again: every frame must come out as it went in.
function boxFlac(file,digest){
  const flac=readFileSync(file);
  if(digest && createHash("sha256").update(flac).digest("hex")!==digest)
    throw new Error(file+" belongs to another performance");
  const draft=resolve(outDir,"assets/draft.mp4");
  execFileSync("ffmpeg",["-nostdin","-v","error","-y","-i",file,"-map","0:a","-c:a","copy",
    "-fflags","+bitexact","-movflags","+faststart",draft]);
  const boxed=readFileSync(draft);
  let frames=4, last=false;
  while(!last){
    last=flac[frames]>127;
    frames+=4+flac.readUIntBE(frames+1,3);
  }
  for(let at=0;at<boxed.length;at+=boxed.readUInt32BE(at))
    if(boxed.toString("latin1",at+4,at+8)==="mdat" &&
       boxed.subarray(at+8,at+boxed.readUInt32BE(at)).equals(flac.subarray(frames)))return [boxed,draft];
  throw new Error("The box does not hold the frames of "+file);
}
for(const name of ["cello-stroke.bin","cello-rocking.bin","cello-bridge.bin","cello-performance/cello-air-stroke.bin"])
  asset(name,studio && name==="cello-bridge.bin" ? resolve(performanceDir,name) : resolve(root,"src",name));
let score;
// Without a gold take the page links to the gold studio at ./gold/.
for(const folder of ["","gold","shared"].filter(f=>f!=="gold" || existsSync(resolve(performanceDir,f)))){
  const dir=resolve(performanceDir,folder);
  const prefix="cello-performance/"+(folder ? folder+"/" : "");
  const source=readFileSync(resolve(dir,"cello-air-prelude.bin"));
  const base=8+source.readUInt32LE(4);
  const meta=JSON.parse(source.toString("utf8",8,base));
  if(source.toString("ascii",0,4)!=="ACF3" || meta.rate!==12000 ||
     meta.count%2 || source.length!==base+7*meta.count)throw new Error("Invalid ACF3 export");
  const step=4*meta.rate, pad=13200, urls=[];
  const take=readFileSync(resolve(dir,"cello-prelude.bin"));
  const header=JSON.parse(take.toString("utf8",8,8+take.readUInt32LE(4)));
  // Fingerings can differ, but a switch must keep the playhead and
  // every available camera, including the two hands.
  const timeline=JSON.stringify([header.count,header.notes,!!header.player]);
  score??=timeline;
  if(score!==timeline)throw new Error("Incompatible Prelude scores or missing player on one take");
  let edges,player;
  if(header.player){
    const data=readFileSync(resolve(dir,"cello-player.bin"));
    if(data.toString("ascii",0,4)!=="CEL1" || createHash("sha256").update(data).digest("hex")!==header.player)
      throw new Error("Hands do not match the performance");
    player={compressed:emit("hands",gzipSync(data)),byteLength:data.length};
    assets["./"+prefix+"cello-player.bin"]=emit("cello-player",data);
  }
  if(header.edges){
    const bytes=readFileSync(resolve(dir,"cello-edges.bin"));
    if(bytes.length!==header.count*16 || createHash("sha256").update(bytes).digest("hex")!==header.edges)
      throw new Error("Bow history does not match the performance");
    edges=emit("edges",gzipSync(bytes));
    assets["./"+prefix+"cello-edges.bin"]=emit("cello-edges",bytes);
  }
  for(const name of [...(header.audio?.["cello-pair.mp3"] ? ["cello-pair.mp3"] : []),"cello-prelude.mp3","cello-modes.bin","cello-power.bin",
      ...(folder==="gold" ? ["cello-bridge.bin"] : folder==="shared" ? ["cello-contacts.bin"] : [])])
    asset(prefix+name,resolve(dir,name));
  const [boxed,draft]=boxFlac(resolve(dir,"cello-centre.flac"),header.audio?.["cello-centre.flac"]);
  assets["./"+prefix+"cello-centre.flac"]=emit("cello-centre",boxed,"mp4",draft);
  assets["./"+prefix+"cello-prelude.bin"]=emit("cello-prelude",take);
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
  pageIndex[folder || "wood"]={step,urls,compressed,byteLength:take.byteLength,edges,player,
    box:createHash("sha256").update(boxed).digest("hex")};
}
const bundle = await build({
  root, configFile: false, publicDir: false, base: "./", logLevel: "warn",
  define:{__CELLO_PAGES__:JSON.stringify(pageIndex)},
  plugins:[{
    name:"cello-performance",
    enforce:"pre",
    resolveId(id,importer){
      if(studio && id.includes("/shell-assembly-"))return resolve(dirname(importer),dirname(id),own.shell)+"?raw";
    },
    load(id){
      if(id===resolve(root,"src/celloAssets.ts"))return "export const assets="+JSON.stringify(assets);
    },
  }],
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
  let content=item.type === "chunk" ? item.code : item.source;
  if (name==="index.html") {
    content=String(content).replace(/<meta name="description"[^>]*>/,shareTags("cello",card,studio ? "gold/" : ""))
      .replace(/<title>[^<]*<\/title>/,"<title>"+card.title+"</title>");
    if(studio)content=restate(content);
  }
  writeFileSync(path,content);
  return name;
});
copyFileSync(resolve(sibling,"LICENSE"),resolve(outDir,"franken_threed-LICENSE.txt"));
copyFileSync(resolve(root,"public/favicon.svg"),resolve(outDir,"favicon.svg"));
console.log(JSON.stringify([...files,...pages,"franken_threed-LICENSE.txt","favicon.svg"]));
