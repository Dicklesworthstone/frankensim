// Build the recital in the cello Worker's /cello/ directory. The playable
// page builds separately under /cello/play/. Both use the same share art.
// "build-cello.mjs OUT gold" builds the gold studio for /cello/gold/ from the
// same page. Its takes are older, so share/cello/gold.json names the body they
// were solved on and what the page says of them.
import { build } from "vite";
import { shareTags } from "../cloudflare/studios.mjs";
import { pack, soundPart, soundRate, unpack } from "../src/celloParts.ts";
import { FlacReader } from "../src/flac.ts";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { execFile, execFileSync } from "node:child_process";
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
const sha256=bytes=>createHash("sha256").update(bytes).digest("hex");
function emit(name,bytes,ext="bin",draft=undefined){
  const file="assets/"+name+"-"+sha256(bytes).slice(0,20)+"."+ext;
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
  // The address of the image as seen from /cello/.
  card[kind]=(studio ? "gold/" : "")+emit(kind+"-image",share(kind+"-image.png"),"png").slice(2);
}
const pageIndex={};
const assets={};
function asset(path,file){
  const [name,ext]=path.split("/").at(-1).split(".");
  assets["./"+path]=emit(name,readFileSync(file),ext);
}
/** All samples of a recording, a frame of all channels after the other. */
function samplesOf(file,count,channels){
  const raw=execFileSync("ffmpeg",["-nostdin","-v","error","-i",file,"-f","s16le","-"],{maxBuffer:2**28});
  if(raw.length!==2*channels*count)throw new Error("Unexpected length of "+file);
  return new Int16Array(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length));
}
// The page fetches the sound in parts, as it does the picture. Each is a FLAC
// file of its own that ends in the first sample of the next one, from which
// playing at a lower speed is interpolated. Another decoder has to give back
// every sample.
async function soundParts(name,samples,channels){
  const step=channels*soundPart, parts=Array.from({length:Math.ceil(samples.length/step)},(_,i)=>
    samples.subarray(i*step,(i+1)*step+channels)), drafts=[];
  async function encode(i){
    const draft=resolve(outDir,"assets/draft-"+name+"-"+i+".flac"), part=parts[i];
    await new Promise((done,fail)=>{
      const job=execFile("ffmpeg",["-v","error","-y","-f","s16le","-ar",soundRate,"-ac",channels,"-i","-",
        "-c:a","flac","-compression_level","12","-metadata_header_padding","0",
        "-fflags","+bitexact","-flags:a","+bitexact",draft].map(String),error=>error ? fail(error) : done());
      job.stdin.end(Buffer.from(part.buffer,part.byteOffset,part.byteLength));
    });
    const bytes=readFileSync(draft), reader=new FlacReader((heard,count,at)=>{
      for(let k=0;k<count;k++)for(let c=0;c<channels;c++)
        if(heard[c][k]!==part[(at+k)*channels+c])throw new Error(name+" does not decode to its samples");
    });
    reader.push(bytes);
    reader.end();
    if(reader.rate!==soundRate || reader.known*channels!==part.length)throw new Error("Incomplete part of "+name);
    drafts[i]=[bytes,draft];
  }
  await Promise.all([0,1,2,3].map(async lane=>{for(let i=lane;i<parts.length;i+=4)await encode(i);}));
  return drafts.map(([bytes,draft])=>emit("sound",bytes,"flac",draft));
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
  if(sha256(take)!==meta.take)throw new Error("Pressure grid does not match the performance");
  const file=name=>readFileSync(resolve(dir,name));
  const player=header.player && file("cello-player.bin"), edges=header.edges && file("cello-edges.bin");
  const contacts=folder==="shared" ? file("cello-contacts.bin") : undefined;
  // The page draws while its take is still arriving. What it puts together
  // from the opening and the parts must be the files of the solver.
  const hosted=await pack(take,meta.take,{player,edges,contacts});
  const whole=unpack(hosted.opening);
  hosted.parts.forEach((part,i)=>whole.put(i,part));
  if(!take.equals(new Uint8Array(whole.take)) || player && !player.equals(new Uint8Array(whole.player)))
    throw new Error("The parts do not give back the performance");
  // Browsers that cannot unpack them load the original files.
  for(const [name,bytes] of [["cello-prelude",take],["cello-player",player],["cello-edges",edges],["cello-contacts",contacts]])
    if(bytes)assets["./"+prefix+name+".bin"]=emit(name,bytes);
  for(const name of ["cello-modes.bin","cello-power.bin",...(folder==="gold" ? ["cello-bridge.bin"] : [])])
    asset(prefix+name,resolve(dir,name));
  // The four choices of the page: 45° left, centre, 45° right and the pair.
  // The first and the third are the two channels of one export.
  const sound=[], frames=header.count*soundRate/header.rate;
  for(const [name,channels] of [["cello-prelude.mp3",2],["cello-centre.flac",1],["cello-pair.mp3",2]]){
    if(name==="cello-pair.mp3" && !header.audio?.[name])continue;
    if(header.material && sha256(file(name))!==header.audio?.[name])throw new Error(name+" belongs to another performance");
    const samples=samplesOf(resolve(dir,name),frames,channels);
    if(name==="cello-prelude.mp3")for(const side of [0,1])
      sound[2*side]=await soundParts("sound",samples.filter((_,i)=>i%2===side),1);
    else sound[channels===1 ? 1 : 3]=await soundParts("sound",samples,channels);
  }
  for(let at=0;at<meta.count;at+=step){
    const first=Math.max(0,at-pad), end=Math.min(meta.count,at+step+pad);
    const header=Buffer.from(JSON.stringify({...meta,first,count:end-first}));
    const bytes=Buffer.concat([source.subarray(0,8),header,source.subarray(base+first*7,base+end*7)]);
    bytes.writeUInt32LE(header.length,4);
    urls.push(emit("pressure",bytes));
  }
  pageIndex[folder || "wood"]={scalePa:header.scalePa,step,urls,take:meta.take,player:header.player,sound,
    edges:edges && emit("edges",gzipSync(edges)),
    opening:emit("opening",gzipSync(hosted.opening)),parts:hosted.parts.map(part=>emit("part",gzipSync(part)))};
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
