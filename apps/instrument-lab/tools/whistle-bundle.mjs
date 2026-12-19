// node tools/whistle-bundle.mjs pack SOLVES LIBRARY
// node tools/whistle-bundle.mjs page LIBRARY NEW_PREVIEW
// file: previews use classic scripts as a transport. Each individual payload
// is independently compressed and validated, including lazy microscope pages.
import {build} from "vite";
import {fileURLToPath} from "node:url";
import {resolve,dirname,relative} from "node:path";
import {existsSync,readFileSync,writeFileSync,mkdirSync} from "node:fs";
import {tmpdir} from "node:os";
import {createHash} from "node:crypto";
import {gzipSync,gunzipSync} from "node:zlib";
import {heads} from "../src/tin-whistle/head.mjs";
import {validatePage,assertIdentity} from "./whistle-check.mjs";

const root=fileURLToPath(new URL("../",import.meta.url));
const publish=process.argv[1].endsWith("build-whistle.mjs");
const reviewed="3a305023ea2de6ae75f7c3b9866fefb2fa087fe4b175cf27deb4ffc324a409cf";
const cache=resolve(process.env.BIG_SCRATCH||tmpdir(),"frankensim-whistle",reviewed);
const [mode,input,output,transport="local"]=publish?
  ["page",process.env.WHISTLE_LIBRARY||cache,process.argv[2],"web"]:process.argv.slice(2);
if(publish&&!existsSync(resolve(input,"library.json")))
  throw Error("Missing reviewed whistle performance. Set WHISTLE_LIBRARY or follow data/instruments/phrases/maid-on-the-green.md to regenerate it.");
if(!["pack","page"].includes(mode)||!input||!output)throw Error("Expected pack|page INPUT OUTPUT");
const dest=resolve(output);
mkdirSync(dest,{recursive:Boolean(publish)});
const emitted=[];
const read=f=>readFileSync(resolve(input,f));
const emit=(f,b)=>{
  const file=resolve(dest,f);
  mkdirSync(dirname(file),{recursive:true});
  try{writeFileSync(file,b,{flag:"wx"});}
  catch(e){
    if(e.code!=="EEXIST"||hash(readFileSync(file))!==hash(b))throw e;
  }
  emitted.push(f);
};
const hash=b=>createHash("sha256").update(b).digest("hex");
const floats=b=>new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
const bytes=a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength);
const json=b=>JSON.parse(b.toString("utf8"));

function pack(id) {
  const get=f=>read(id+"/"+f);
  const src=json(get("source.json"));
  assertIdentity(id,src,hash(readFileSync(resolve(root,"src/tin-whistle/aeroacoustic.wasm"))));
  function checked(f,sha){
    const b=get(f);
    if(hash(b)!==sha) throw Error("Source mismatch "+id+"/"+f);
    return b;
  }
  const card=checked("body.fsim",src.card).toString();
  const notes=json(checked("notes.json",src.score));
  const geometry=checked("geometry",src.geometry);
  const g=floats(geometry);
  const frames=checked("frames",src.frames);
  const envelope=checked("envelope",src.envelope);
  const n=src.steps;
  const direct=checked("direct",src.pcm);
  if(g.length!==52||frames.length!==n*664||envelope.length!==n*444||direct.length!==n*512)
    throw Error("Wrong clock or layout");
  const live=floats(frames),mic=floats(direct);
  const room=id==="sweep"?null:json(get("timber.json"));
  if(room && room.key!==src.key)throw Error("Mixed listener");
  const stereo=room?checked("timber",room.pressure):null;
  if(stereo && (stereo.length!==n*1024||!floats(stereo).every(x=>Math.abs(x)<2.5)))
    throw Error("Bad pair");
  const digest=hash(Buffer.concat([geometry,direct,frames,envelope,...stereo?[stereo]:[]]));
  function asset(tag,data) {
    const raw=Buffer.concat([Buffer.from("AIR1"+digest),data]);
    const sha=hash(raw);
    const zipped=gzipSync(raw,{level:2});
    if(transport==="web"){
      const path=id+"/"+tag+"-"+sha+".bin";
      if(zipped.length>=25*1024*1024)throw Error("Split "+tag);
      emit(path,zipped);
      return {sha,length:raw.length,path};
    }
    const script='document.currentScript.payload="'+zipped.toString("base64")+'";';
    if(script.length>=25*1024*1024)throw Error("Split "+tag);
    emit(id+"/"+tag+"-"+sha+".js",script);
    return {sha,length:raw.length,path:id+"/"+tag+"-"+sha+".js"};
  }
  // Retain signed samples at the full probe clock for the expanding field.
  const boundary=new Float32Array(room?n*16*17:0);
  if(room)for(let j=0;j<17;j++){
    const [key,sha]=get("ray"+(j+2)+".id").toString().split(" ");
    if(key!==src.key)throw Error("Wrong surface");
    const ray=floats(checked("ray"+(j+2),sha));
    for(let t=0;t<n*16;t++)boundary[17*t+j]=ray[t*8];
  }
  const pages=[],h=createHash("sha256");
  const rms=floats(envelope);
  const stats=new Float32Array(n*6);
  // Keep the visible oscilloscope at 6 kHz throughout normal playback.
  // Streaming all 166 channels is reserved for close study.
  const edge=new Float32Array(n*16);
  for(let first=0;first<n;first+=375){
    const index=first/375;
    const data=get("page"+index);
    const a=floats(data);
    validatePage({a,first,live,mic,rms,g,stats,dry:id==="cool"});
    for(let j=0;j<a.length/166;j++)edge[first*16+j]=a[j*166+10];
    const surface=boundary.subarray(first*16*17,(first+375)*16*17);
    pages.push(asset("part"+index,Buffer.concat([data,bytes(surface)])));
    for(let j=164;j<a.length;j+=166)a[j]=0;
    h.update(data);
  }
  if(h.digest("hex")!==src.fields)throw Error("Microscope fields do not belong to this performance");
  const polar=new Float32Array(n*17);
  if(room){
    for(let j=0;j<17;j++){
      const file="ray"+(2+j);
      const [key,sha]=get(file+".id").toString().split(" ");
      if(key!==src.key)throw Error("Mixed surface");
      const ray=floats(checked(file,sha));
      if(ray.length!==mic.length||!ray.every(Number.isFinite))throw Error("Invalid ray");
      for(let i=0;i<n;i++){
        let e=0;
        for(let k=i*128;k<(i+1)*128;k++)e+=ray[k]**2;
        polar[i*17+j]=Math.sqrt(e/128);
      }
    }
  }
  const result={id,digest,n,notes,room,pages,geometry:[...g],source:src,
    head:asset("mesh",heads(card,g)),mic:asset("near",direct),
    fields:asset("view",frames),energy:asset("energy",Buffer.concat([envelope,bytes(stats),bytes(polar),bytes(edge)])),
    pair:stereo?Array.from({length:2},(_,k)=>asset("pair"+k,stereo.subarray(k*n*512,(k+1)*n*512))):[]};
  console.log(id,digest,pages.length,"pages");
  return result;
}
if(mode==="pack"){
  const records=Object.fromEntries(["concert","clare","cool","sweep"].map(id=>[id,pack(id)]));
  if(records.concert.source.commands!==records.cool.source.commands)throw Error("Player changed with gas");
  if(records.concert.source.score!==records.clare.source.score)throw Error("Player schedule changed with body");
  emit("library.json",JSON.stringify(records));
}else{
  const manifest=read("library.json");
  // Bind notes, geometry, receiver layout and every file digest to the
  // heard edition. No implicit substitution of a newer laboratory take.
  if(transport==="web" && hash(manifest)!==reviewed)
    throw Error("Unrecognised performance archive");
  const library=json(manifest);
  const path=transport==="web"?"./assets/air/":relative(dest,resolve(input)).replaceAll("\\","/")+"/";
  if(transport==="web")for(const take of Object.values(library)){
    for(const file of [take.head,take.mic,take.fields,take.energy,...take.pair,...take.pages]){
      if(!file.path.endsWith(".bin"))throw Error("Expected a binary pressure archive");
      const packed=read(file.path);
      const bytes=gunzipSync(packed,{maxOutputLength:file.length});
      if(bytes.length!==file.length||hash(bytes)!==file.sha||bytes.subarray(4,68).toString()!==take.digest)
        throw Error("Wrong archive for "+file.path);
      emit("assets/air/"+file.path,packed);
    }
  }
  const result=await build({root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
    define:{__AIR_BOOK__:JSON.stringify(library),__AIR_ROOT__:JSON.stringify(path)},
    build:{outDir:dest,write:false,emptyOutDir:false,assetsInlineLimit:100000,
      target:"es2022",modulePreload:false,rolldownOptions:{input:resolve(root,"air-study.html"),
        output:{codeSplitting:false,format:"iife"}}}});
  if(!result.output.some(item=>item.type==="chunk" && Object.keys(item.modules)
      .some(f=>f.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
    throw Error("Renderer not included");
  for(const item of result.output){
    if(item.fileName==="air-study.html"){
      const html=String(item.source).replace('type="module"','defer').replaceAll(' crossorigin','');
      emit("index.html",html);
    }else emit(item.fileName,item.type==="chunk"?item.code:item.source);
  }
  emit("franken_threed-LICENSE.txt",readFileSync(resolve(root,"../../../franken_threed/LICENSE")));
  if(publish)console.log(JSON.stringify(emitted));
}
