// Standalone assets Worker. Only original simulated pressure and solved
// fields enter the release. Build into a fresh directory, one file at a time.
import {createHash} from "node:crypto";
import {readFileSync,mkdirSync,readdirSync,writeFileSync} from "node:fs";
import {gzipSync} from "node:zlib";
import {resolve,dirname,join} from "node:path";
import {fileURLToPath,pathToFileURL} from "node:url";
import {build} from "vite";
import {shareTags} from "../cloudflare/studios.mjs";
import {header,splitModel} from "./steinway-packets.mjs";

const root=resolve(dirname(fileURLToPath(import.meta.url)),"..");
const [target,...sources]=process.argv.slice(2);
if(!target||!sources.length||sources.length>3)
  throw Error("Usage: node tools/build-steinway.mjs OUTPUT GRAND [DRY] [GOLD]");
const out=resolve(target);
mkdirSync(out);
// Shared macOS volumes add AppleDouble metadata beside every asset.
writeFileSync(join(out,".assetsignore"),"**/._*\n**/.DS_Store\n._*\n.DS_Store\n**/.AppleDouble/**\n",{flag:"wx"});
const site=join(out,"piano");
mkdirSync(site);
const hash=a=>createHash("sha256").update(a).digest("hex").slice(0,20);
let bytes=0,count=0;
const folders=new Set([site]);
function emit(name,data){
  if(data.length>24*1024**2)throw Error("Asset too large for a page: "+name);
  const folder=dirname(join(site,name));
  if(!folders.has(folder)){mkdirSync(folder,{recursive:true});folders.add(folder);}
  writeFileSync(join(site,name),data,{flag:"wx"});
  bytes+=data.length;count++;return "./"+name;
}
const editions={};
let identity,strikes;
for(const [i,dir] of sources.entries()){
  const files=new Set(readdirSync(dir));
  const data=readFileSync(join(dir,"model.d274"));
  const meta=header(data),kind=meta.kind;
  const notes=meta.fields.ticks[1]/5;
  if(!["grand","dry","gold"].includes(kind)||(i===0)!==(kind==="grand")||editions[kind]||meta.hz!==48000||meta.samples!==27813600||!(notes>4800)||meta.page<=0)
    throw Error("Expected a complete Op. 58 performance for "+kind);
  const first=8+data.readUInt32LE(4);
  const times=data.subarray(first+meta.fields.ticks[0],first+meta.fields.ticks[0]+notes*20);
  const clock=[meta.pa,meta.page,meta.samples].join("/"),played=hash(times);
  if(identity&&identity!==clock)throw Error("Mismatched pressure scale or length");
  identity=clock;strikes??=played;
  if(played!==strikes)console.log(kind,"plays another performance than the first edition: the page text must say so");
  const pack=(key,b)=>{
    const payload=gzipSync(b,{level:6});
    return emit(kind+"/"+key+"-"+hash(payload)+".bin",payload);
  };
  const {score,board}=splitModel(data);
  const entry={model:pack("model",score),board:pack("board",board),pages:[]};
  const tracks=["direct","hall","bench","row"].filter(k=>k==="direct"||files.has(k+"0.flac"));
  for(const k of tracks)entry[k]=[];
  for(let j=0,lo=0;lo<meta.samples;j++,lo+=meta.page){
    const page=readFileSync(join(dir,"p"+j+".d274"));
    const h=header(page),n=Math.min(meta.page,meta.samples-lo);
    if(h.start>lo||h.stop<lo+n||h.fields.ledger[1]!==19*(h.end-h.first))
      throw Error("Incomplete physical fields at "+lo);
    entry.pages.push(pack("p"+j,page));
    for(const k of tracks){
      const file=k+j+".flac";
      const a=readFileSync(join(dir,file));
      // FLAC STREAMINFO encodes rate (20 bits), channels - 1 (3),
      // bit depth - 1 (5), and the total number of samples (36).
      const block=a.readBigUInt64BE(18);
      if(a.toString("ascii",0,4)!=="fLaC"||(a[4]&127)!==0||Number(block>>44n)!==meta.hz||
        Number((block>>41n)&7n)!==(k==="direct"?0:1)||Number(block&0xfffffffffn)!==n)
        throw Error("Invalid FLAC clock or channels in "+file);
      entry[k].push(emit(kind+"/"+k+j+"-"+hash(a)+".flac",a));
    }
  }
  editions[kind]=entry;
  console.log(kind,notes,"strikes",entry.pages.length,"pages",tracks.join(", "),clock);
}
// One immutable address per compatible set. A tab opened before a
// deployment may first turn on the keyboard hours later. Keep both the
// worker's relative imports and wasm-bindgen's module URL in that set.
const engine=process.env.FSIM_LIVE_PIANO_ENGINE;
const concertBoard=process.env.FSIM_LIVE_PIANO_BOARD;
const field=process.env.FSIM_LIVE_PIANO_FIELD;
const lightBoard=process.env.FSIM_LIVE_PIANO_LIGHT_BOARD;
const lightField=process.env.FSIM_LIVE_PIANO_LIGHT_FIELD;
if(field&&!concertBoard)throw Error("A live field requires its matching soundboard");
if(concertBoard&&(!lightBoard||!field!==!lightField))
  throw Error("The concert voice needs its light board, and a field for both or neither");
const liveFiles=["sink-worklet.js","gas-sources.js","piano/worker.js","piano/engine.js",
  "piano/engine_bg.wasm","piano/boards.js","piano/engine-factory.js",
  "piano/host.js","piano/audio-thread.js","piano/worklet-scope.js",
  ...[48,64,96,128].map(n=>"piano/boards/model-d-board-2400-r"+n+".bin")];
const live=liveFiles.map(path=>{
  const from=engine&&(path==="piano/engine.js"||path==="piano/engine_bg.wasm")
    ? join(engine,path.slice(6)):join(root,"public/live",path);
  return [path,readFileSync(from)];
});
// Two sets: the board the page opens with, and a light one for slower computers.
if(concertBoard)for(const [boardFile,fieldFile,size,end,felt] of
  [[concertBoard,field,76,"",{voicedFelt:true}],[lightBoard,lightField,48,"-light",{publishedFelt:true}]]){
  const board=readFileSync(boardFile);
  if(board.toString("ascii",0,8)!=="FSLPBRD1"||board.readUInt32LE(8)!==size||
     board.readUInt32LE(12)!==88||!engine)
    throw Error("Concert keyboard needs a "+size+"-coordinate normal board and its live engine");
  live.push(["piano/boards/concert"+end+".bin",board]);
  // The engine leaves the published string losses, without a word, when the
  // scale describes other wires than its own.
  const {createPianoEngine}=await import(pathToFileURL(join(root,"public/live/piano/engine-factory.js")).href);
  const {initSync,PianoEngine}=await import(pathToFileURL(join(engine,"engine.js")).href);
  initSync({module:readFileSync(join(engine,"engine_bg.wasm"))});
  const probe=createPianoEngine(PianoEngine,48000,{boardBytes:board,...felt,receiversM:[1.82,.17,.53,1.82,.75,.53],
    scaleCsv:readFileSync(join(root,"engine-piano/data/model-d-concert.csv"),"utf8")});
  const {stringDamping}=JSON.parse(probe.info());
  probe.free();
  if(stringDamping!=="rt0425")throw Error("The live engine plays this scale with the string loss "+stringDamping);
  if(fieldFile){
    const data=readFileSync(fieldFile);
    const r=board.readUInt32LE(8);
    if(data.toString("ascii",0,8)!=="FSFIELD1"||data.readUInt32LE(8)!==r||
       !createHash("sha256").update(board).digest().equals(data.subarray(16,48))||
       data.length!==48+8*(9+r+r*data.readUInt32LE(12))||data.readDoubleLE(48)!==48000)
      throw Error("The keyboard field must match the signed board modes and clock");
    live.push(["piano/boards/hall"+end+".bin",data]);
  }
}
const address="assets/live-"+hash(Buffer.from(JSON.stringify(live.map(([path,bytes])=>[path,hash(bytes)]))));
for(const [path,bytes] of live)emit(address+"/"+path,bytes);
const share=join(root,"share","piano");
const card=JSON.parse(readFileSync(join(share,"meta.json"),"utf8"));
for(const [kind,height] of [["opengraph",630],["twitter",600]]){
  const png=readFileSync(join(share,kind+"-image.png"));
  if(png.toString("hex",0,8)!=="89504e470d0a1a0a"||png.readUInt32BE(16)!==1200||png.readUInt32BE(20)!==height)
    throw Error("Incorrect piano share image: "+kind);
  card[kind]=kind+"-image-"+hash(png).slice(0,12)+".png";
  emit(card[kind],png);
}
const bundle=await build({
  root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  plugins:[{name:"piano-card",transformIndexHtml(html){
    return html.replace(/<link rel="canonical"[^>]*>\s*<meta name="description"[^>]*>/,shareTags("piano",card));
  }}],
  define:{__STEINWAY__:JSON.stringify(editions),__STEINWAY_LIVE__:JSON.stringify("./"+address),
    __STEINWAY_BOARD__:JSON.stringify(!!concertBoard),__STEINWAY_FIELD__:JSON.stringify(!!field)},
  build:{emptyOutDir:false,write:false,rollupOptions:{input:join(root,"steinway.html")}}
});
for(const it of bundle.output){
  const file=it.fileName==="steinway.html"?"index.html":it.fileName;
  emit(file,Buffer.from(it.type==="chunk"?it.code:it.source));
}
writeFileSync(join(out,"_headers"),`/piano/
  Cache-Control: no-cache
/piano/*.wasm
  Content-Type: application/wasm
/piano/assets/*
  Cache-Control: public, max-age=31536000, immutable
`+Object.keys(editions).map(k=>"/piano/"+k+"/*\n  Cache-Control: public, max-age=31536000, immutable\n").join(""),{flag:"wx"});
console.log(count,"piano assets",bytes,"bytes",site);
