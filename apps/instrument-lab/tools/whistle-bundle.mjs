// node tools/whistle-bundle.mjs pack SOLVES LIBRARY
// node tools/whistle-bundle.mjs page LIBRARY NEW_PREVIEW
// node tools/whistle-bundle.mjs fetch https://frankensim.org/tin-whistle/ NEW_LIBRARY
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
import {meshBytes} from "../src/tin-whistle/meshBytes.ts";
import {instrument} from "../src/tin-whistle/take.ts";
import {resume} from "../src/tin-whistle/checkpoint.ts";
import {poseWidth} from "../src/windBoundary.ts";
import {playingDevice} from "./whistle-microscope.mjs";
import {playingCard} from "../src/tin-whistle/liveFingers.ts";
import {sharePage} from "./whistle-share.mjs";
import {microscopePage} from "../src/tin-whistle/microscope.ts";
import {assembly,inventory,loadWall} from "./whistle-wall.mjs";
import {specimen,ratio,observe,centre} from "../src/tin-whistle/concert.ts";

const root=fileURLToPath(new URL("../",import.meta.url));
const publish=process.argv[1].endsWith("build-whistle.mjs");
// Edition 24. Blind listeners preferred it to edition 25 (maid-on-the-green.md, Measurements and listening).
const reviewed="5fd78ee221cadd717d967fd15af73b9a227547b04e29b34340822381aed4b059";
const cache=resolve(process.env.BIG_SCRATCH||tmpdir(),"frankensim-whistle",reviewed);
const [mode,input,output,transport="local"]=publish?
  ["page",process.env.WHISTLE_LIBRARY||cache,process.argv[2],"web"]:process.argv.slice(2);
if(publish&&!existsSync(resolve(input,"library.json")))
  throw Error("Missing reviewed whistle performance. Copy it from the published page with tools/whistle-bundle.mjs fetch, then set WHISTLE_LIBRARY.");
if(!["pack","page","fetch"].includes(mode)||!input||!output||!["web","local"].includes(transport)||process.argv.length>6)
  throw Error("Expected pack|page|fetch INPUT OUTPUT [local|web]");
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
const floats=b=>{
  if(b.byteLength%4)throw Error("Incomplete float");
  return new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
};
const bytes=a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength);
const json=b=>JSON.parse(b.toString("utf8"));
const files=take=>[take.head,take.wasm,take.observer,take.overview,...take.rays,
  ...take.pages.flatMap(p=>[p.state,...p.seats,...p.pair?[p.pair]:[]])];

const common=new Map();
const wasm=mode==="pack"?playingDevice():null;
const template=readFileSync(resolve(root,"../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim"),"utf8");
const bodies=["concert","clare","cool","sweep"];
const device=wasm?new WebAssembly.Module(wasm):null;
function pack(id) {
  const gold=id.startsWith("gold-"),body=gold?id.slice(5):id;
  const get=f=>read(id+"/"+f);
  const src=json(get("source.json"));
  const size=body==="clare"?1:ratio;
  assertIdentity(id,src,hash(wasm));
  if(src.scale!==size)throw Error("Wrong body scale");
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
  const base=playingCard(specimen(template,size,true));
  const wall=assembly(g,inventory(base,g),gold);
  if(JSON.stringify(wall)!==JSON.stringify(src.wall)||card!==loadWall(base,wall.area,body==="cool",wall))
    throw Error("Wrong wall, medium or solid");
  const near=get("near.fsim").toString();
  if(near!==observe(card,centre))throw Error("Wrong observer");
  const voice=instrument(device,near,"breath");
  if(!bytes(voice.geometry).equals(geometry))throw Error("Wrong device geometry");
  const room=body==="sweep"?null:json(get("atrium.json"));
  if(room && room.key!==src.key)throw Error("Mixed listener");
  const stereo=room?checked("atrium",room.pressure):null;
  if(stereo && (stereo.length!==n*1024||!floats(stereo).every(x=>Math.abs(x)<2.5)))
    throw Error("Bad pair");
  const digest=hash(Buffer.concat([geometry,direct,frames,envelope,...stereo?[stereo]:[]]));
  function asset(tag,data,binding=digest) {
    const raw=Buffer.concat([Buffer.from("AIR1"+binding),data]);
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
  // Fill the boundary and the polar RMS in one pass over each checked ray.
  const pages=[],h=createHash("sha256"),motion=createHash("sha256");
  const rms=floats(envelope);
  const stats=new Float32Array(n*6);
  const commands=json(checked("commands.json",src.commands));
  // Index the first loaded sector and the peaks of actual tongue contact
  // and incoming flow. The study can jump straight to these short events
  // even if no neighbouring page is decoded.
  const events=Array.from({length:8},()=>[]);
  const last=new Float64Array(8);
  if(commands.length!==n)throw Error("Player clock changed");
  const summary=new Float32Array(n*8);
  let peakPa=0;
  for(let first=0;first<n;first+=375){
    const index=first/375;
    const data=get("page"+index),a=floats(data);
    validatePage({a,first,live,mic,rms,g,stats,dry:body==="cool"});
    const ticks=Math.min(375,n-first);
    const mem=get("state"+index),offset=4+mem.length;
    const state=Buffer.alloc(offset+17*ticks);
    state.writeUInt32LE(offset);mem.copy(state,4);
    for(let j=0;j<ticks;j++){
      const t=first+j,c=commands[t],pos=offset+17*j;
      state[pos]=c.mask;state.writeDoubleLE(c.pa,pos+1);state.writeDoubleLE(c.tongue,pos+9);
      summary[t*8]=live[t*166];
      for(let i=0;i<6;i++)summary[t*8+i+1]=live[t*166+i+152];
      let power=0;
      for(let k=0;k<128;k++)power+=mic[t*128+k]**2;
      summary[t*8+7]=Math.sqrt(power/128);
    }
    for(let j=0;j<a.length;j+=166)for(let p=16;p<127;p++)peakPa=Math.max(peakPa,Math.abs(a[j+p]));
    // A digest of the payload alone would bless a stale checkpoint.
    // Reconstruct it before serialising, including the final partial page.
    const livePressure=direct.subarray(first*512,(first+ticks)*512);
    const replay=resume(voice,state,ticks);
    motion.update(replay.motion);
    for(let j=0;j<ticks*16;j++){
      const at=j*poseWidth;
      if(replay.motion[at+134]!==a[166*j])throw Error("Upstream pressure disagrees");
      for(let h=0;h<6;h++)if(replay.motion[at+138+h]!==a[166*j+152+h])throw Error("Finger port disagrees");
      for(const [i,k] of [96,86,10,18,26,42,50,58].entries()){
        const value=replay.motion[at+k],previous=last[i];
        const track=events[i];
        if(value>0){
          if(previous===0)track.push(16*first+j);
          else if(i<2&&value>previous)track[track.length-1]=16*first+j;
        }
        last[i]=i<2&&value>0?Math.max(value,previous):value;
      }
    }
    if(!bytes(replay.mic).equals(livePressure)||!bytes(replay.rows).equals(data))
      throw Error("Checkpoint disagrees with solve "+id+"/"+index);
    const full=microscopePage(device,near,state,ticks);
    if(!bytes(full.mic).equals(livePressure)||!full.rows.every(Number.isFinite))
      throw Error("48 kHz telemetry disagrees with the real instrument");
    for(let i=0;i<ticks*16;i++){
      for(let j=0;j<166;j++)if(!Object.is(full.rows[i*8*166+j],a[i*166+j]))
        throw Error("Different 6 kHz field in 48 kHz observer");
    }
    const pressure=hash(livePressure);
    const pair=stereo?asset("ears"+index,stereo.subarray(first*1024,(first+ticks)*1024)):null;
    pages.push({state:asset("part"+index,state),pressure,fields:hash(data),motion:hash(replay.motion),pair,
      detail:hash(bytes(full.rows)),seats:[]});
    for(let j=164;j<a.length;j+=166)a[j]=0;
    h.update(data);
  }
  if(motion.digest("hex")!==src.motion)throw Error("Body replay disagrees with solve "+id);
  if(h.digest("hex")!==src.fields)throw Error("Microscope fields do not belong to this performance");
  const polar=new Float32Array(n*17);
  if(room){
    for(let j=0;j<17;j++){
      const file="ray"+(2+j);
      const [key,sha]=get(file+".id").toString().split(" ");
      if(key!==src.key)throw Error("Mixed surface");
      const ray=floats(checked(file,sha));
      if(ray.length!==mic.length||!ray.every(Number.isFinite))throw Error("Invalid ray");
      // Three direct, unfiltered seats. Pack four adjacent seconds per
      // file to reduce request overhead. No extra download until selected.
      if([2,8,14].includes(j)){
        if(!ray.every(x=>Math.abs(x)<2.5))throw Error("Seat exceeds full scale");
        for(let k=0;k<pages.length;k+=4){
          const file=asset("seat"+j+"-"+k,bytes(ray.subarray(k*48000,(k+4)*48000)));
          for(const p of pages.slice(k,k+4))p.seats.push(file);
        }
      }
      for(let t=0;t<n*16;t++)boundary[17*t+j]=ray[t*8];
      for(let i=0;i<n;i++){
        let e=0;
        for(let k=i*128;k<(i+1)*128;k++)e+=ray[k]**2;
        polar[i*17+j]=Math.sqrt(e/128);
      }
    }
  }
  if(gold&&wall.hoopRatio*peakPa>=wall.tube.proof)throw Error("Exceeded hoop proof stress");
  if(!common.has(size)){
    const mesh=heads(base,g),meshTag=hash(mesh);
    const compressed=meshBytes(Uint8Array.from(mesh).buffer,false);
    if(hash(new Uint8Array(meshBytes(compressed.slice(0),true)))!==meshTag)throw Error("Lossy mesh");
    common.set(size,{meshTag,head:asset("mesh",new Uint8Array(compressed),meshTag)});
  }
  if(!common.has("device"))common.set("device",asset("device",wasm,src.solver));
  const rays=room?pages.map((_,j)=>asset("rays"+j,Buffer.concat([
    bytes(polar.subarray(j*375*17,(j+1)*375*17)),bytes(boundary.subarray(j*6000*17,(j+1)*6000*17))]))):[];
  const overview=asset("overview",Buffer.concat([bytes(summary),bytes(stats),...room?[]:[direct]]));
  console.log(id,digest,pages.length,"pages");
  return {id,body,digest,n,notes,room,pages,events,geometry:[...g],source:src,...common.get(size),
    wasm:common.get("device"),observer:common.get("device"),near,overview,rays,peakPa};
}
if(mode==="pack"){
  const records={};
  for(const body of bodies){
    const first=records[body]=pack(body),gold=records["gold-"+body]=pack("gold-"+body);
    for(const key of ["commands","score","solver","geometry"])
      if(first.source[key]!==gold.source[key])throw Error("Gold comparison changed "+key);
    if(first.source.fields===gold.source.fields||first.source.pcm===gold.source.pcm)
      throw Error("No wall response");
  }
  if(records.concert.source.commands!==records.cool.source.commands)throw Error("Player changed with gas");
  if(records.concert.source.score!==records.clare.source.score)throw Error("Player schedule changed with body");
  emit("library.json",JSON.stringify(records));
}else if(mode==="fetch"){
  // The published page serves its whole library. The page step checks each file.
  const get=async f=>{
    const r=await fetch(new URL("assets/air/"+f,input),{signal:AbortSignal.timeout(120000),
      headers:{"User-Agent":"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"}});
    if(!r.ok)throw Error(f+" "+r.status);
    return Buffer.from(await r.arrayBuffer());
  };
  const manifest=await get("library.json");
  if(hash(manifest)!==reviewed)throw Error("Unrecognised performance archive");
  emit("library.json",manifest);
  const names=[...new Set(Object.values(json(manifest)).flatMap(files).map(f=>f.path))];
  await Promise.all(Array.from({length:6},async()=>{
    for(let f;f=names.pop();)emit(f,await get(f));
  }));
}else{
  const manifest=read("library.json");
  // Bind notes, geometry, receiver layout and every file digest to the
  // replay-checked edition. No implicit substitution of a newer laboratory take.
  if(transport==="web" && hash(manifest)!==reviewed)
    throw Error("Unrecognised performance archive");
  const library=json(manifest);
  const path=transport==="web"?"./assets/air/":relative(dest,resolve(input)).replaceAll("\\","/")+"/";
  if(transport==="web")emit("assets/air/library.json",manifest);
  for(const take of Object.values(library)){
    for(const file of files(take)){
      if(transport==="local"){
        if(!file.path.endsWith(".js")||!existsSync(resolve(input,file.path)))
          throw Error("Expected local script archive for "+file.path);
        continue;
      }
      if(emitted.includes("assets/air/"+file.path))continue;
      const binding=file===take.head?take.meshTag:
        file===take.wasm||file===take.observer?take.source.solver:take.digest;
      if(!file.path.endsWith(".bin"))throw Error("Expected a binary pressure archive");
      const packed=read(file.path);
      const bytes=gunzipSync(packed,{maxOutputLength:file.length});
      if(bytes.length!==file.length||hash(bytes)!==file.sha||bytes.subarray(0,68).toString()!=="AIR1"+binding)
        throw Error("Wrong archive for "+file.path);
      emit("assets/air/"+file.path,packed);
    }
  }
  const result=await build({root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
    define:{__AIR_BOOK__:JSON.stringify(library),__AIR_ROOT__:JSON.stringify(path)},
    build:{outDir:dest,write:false,emptyOutDir:false,
      // A file: preview can't fetch the live instrument, so inline it there.
      assetsInlineLimit:(path,bytes)=>bytes.length<100000||
        (transport==="local"&&path.endsWith("/coveredDuct.wasm")),
      target:"es2022",modulePreload:false,rolldownOptions:{input:resolve(root,"air-study.html"),
        output:transport==="web"?undefined:{codeSplitting:false,format:"iife"}}}});
  if(!result.output.some(item=>item.type==="chunk" && Object.keys(item.modules)
      .some(f=>f.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
    throw Error("Renderer not included");
  for(const item of result.output){
    if(item.fileName==="air-study.html"){
      const html=String(item.source);
      emit("index.html",transport==="web"?sharePage(html,emit):
        html.replace('type="module"','defer').replaceAll(' crossorigin',''));
    }else emit(item.fileName,item.type==="chunk"?item.code:item.source);
  }
  emit("franken_threed-LICENSE.txt",readFileSync(resolve(root,"../../../franken_threed/LICENSE")));
  if(publish)console.log(JSON.stringify(emitted));
}
