// Usage: node tools/tosca-build.mjs warm-dir ambient-dir new-site-dir
import { deflateSync } from "node:zlib";
import { build } from "vite";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { score, warm, ambient, frames, rate, interval, starts, burst, width,
  parentFor, engineHash, alloyHash, gold, solid, thin, hash, captures, exposure, strip } from "./tosca.mjs";

const root=fileURLToPath(new URL("../",import.meta.url));
const read=(folder,file)=>readFileSync(resolve(folder,file));

export function verify(take, flags, receipt, parent) {
  const {signature:sourceDigest}=take; // Public hash of the player, score and engine.
  if(take.flags!==flags || sourceDigest!==parentFor(flags) || take.frames!==frames ||
    take.rate!==rate || receipt.room!=="salon" || receipt.channels!==2 || receipt.parent!==parent)
    throw Error("Stale or mixed wind performance");
}

// Each packet carries the raw 48 kHz histories needed by wind_field.
// The observer has a 49-frame delay. Supply the window ending at f+49 so
// that the projected plane and the bore section share a physical time.
// Zero channels consume only a bit. All others retain every float.
export function packets(ports, incident, ticks) {
  const history=384, words=new Float32Array(ticks.length*(1+26*history));
  let at=0;
  for(const f of ticks){
    const slot=at++;
    for(let j=0;j<26;j++){
      const start=at;
      let active=false;
      for(let k=f+50-history;k<=f+49;k++){
        const q=k<0?0:j===25?incident[k]:ports[25*k+j];
        if(!Number.isFinite(q))throw Error("Missing outlet pressure history");
        if(q!==0)active=true;
        words[at++]=q;
      }
      if(!active)at=start;
      else new Uint32Array(words.buffer,4*slot,1)[0]|=1<<j;
    }
  }
  return words.slice(0,at);
}

function mapPackets(readChecked, store){
  const floats=key=>{
    const b=readChecked(key);
    return new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
  };
  const ports=floats("ports"), incident=floats("incident"), handles=[];
  // 12 maps per second at play speed. An eight-second tile is under 4 MB.
  const ticks=Array.from({length:Math.ceil(frames/4000)},(_,i)=>i*4000);
  for(let i=0;i<ticks.length;i+=96)handles.push(store(packets(ports,incident,ticks.slice(i,i+96))));
  for(const f of starts)handles.push(store(packets(ports,incident,
    Array.from({length:burst},(_,i)=>f+i*8))));
  return handles;
}

// The buffers sent to speakers have no repeated frames. Only the plotted
// histories overlap, so random seeks have valid pressure and FFT windows.
// Keep the previous 2.5 s of 48 Hz fields and a small context at 6 kHz.
export const page=8*rate,opening=5*rate;
export function bounds(start) {
  const end=Math.min(frames,start===0?opening:start===opening?page:start+page);
  return {start,end,from:Math.max(0,start-30000),to:Math.min(frames,end+24000),
    begin:Math.max(0,start/interval-119),stop:Math.ceil(end/interval)};
}

function pages(checked,pair,store){
  const floats=key=>{
    const b=checked(key);
    return new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
  };
  const field=floats("field"),action=floats("action"),sweep=floats("sweep");
  const power=floats("power"), film=floats("film"), size=exposure*strip;
  if(power.length!==frames/8*4 || film.length!==captures.length*size)
    throw Error("Incomplete sample-clock capture");
  const reels=captures.map((_,i)=>store(deflateSync(film.subarray(i*size,(i+1)*size),{level:2})));
  const tracks={left:new Float32Array(frames),right:new Float32Array(frames),
    broad:floats("broad"),axis:floats("axis"),moving:floats("moving"),bell:floats("bell")};
  const holes=new Float32Array(frames);
  for(let i=0;i<frames;i++){
    tracks.left[i]=pair[2*i];tracks.right[i]=pair[2*i+1];
    holes[i]=tracks.broad[i]-tracks.bell[i];
  }
  const peaks={};
  for(const [name,x] of Object.entries({...tracks,holes})){
    if(name==="right")continue;
    const envelope=new Float32Array(2060);
    for(let i=0;i<frames;i++){
      const k=Math.floor(i/1920);
      envelope[k]=Math.max(envelope[k],Math.abs(x[i]));
    }
    peaks[name==="left"?"salon":name]=store(envelope);
  }
  const rows=Math.ceil(frames/interval);
  const work=[0,0,0,0],touches=[],chunks=[];
  let cursor=0;
  for(let start=0;start<frames;start=bounds(start).end){
    const b=bounds(start),{from,to,begin,stop,end}=b;
    // Four prefixes to resume the signed work integral without reading
    // or replaying the whole score. Same arithmetic as the Power view.
    for(;cursor<from/8;cursor++)
      for(let j=0;j<4;j++)work[j]+=power[4*cursor+j]/6000;
    for(let k=start/8;k<end/8;k++)
      if(action[5*k+3]!==0 && (k===0||action[5*k-2]===0))touches.push(k);
    const signals={};
    for(const [name,x] of Object.entries(tracks))
      signals[name]=store(name==="right"?x.subarray(start,end):x.subarray(from,to));
    const probes=[field.subarray(begin*width,stop*width),action.subarray(from/8*5,to/8*5),sweep.subarray(from/8*3,to/8*3)];
    probes.push(power.subarray(from/8*4,to/8*4));
    const bursts=[];
    for(const [i,f] of starts.entries()){
      if(f<start||f>=end)continue;
      if(f+burst*8>end)throw Error("Split slow-motion capture");
      bursts.push(i);
      probes.push(field.subarray((rows+i*burst)*width,(rows+i*burst+burst)*width));
    }
    const raw=Buffer.concat(probes.map(x=>Buffer.from(x.buffer,x.byteOffset,x.byteLength)));
    // Keep the probes byte-exact even in the very quiet solid-metal take.
    chunks.push({...b,bursts,signals,work:work.slice(),probe:store(deflateSync(raw,{level:2}))});
  }
  return {peaks,touches,chunks,reels};
}

async function publishLocal(warmDir,dryDir,outDir) {
  const data=new Map();
  const store = array=>{
    const b=Buffer.from(array.buffer,array.byteOffset,array.byteLength);
    const id=hash(b); data.set(id,b); return id;
  };
  function take(folder,flags,sealed,parent,pressure) {
    const bytes=read(folder,"take.json"), record=JSON.parse(bytes);
    const room=JSON.parse(read(folder,"salon.json"));
    verify(record,flags,room,hash(bytes));
    if(record.engineHash!==(flags>=2**30?alloyHash:engineHash) || record.sealed!==sealed ||
      room.parent!==parent || room.pressure!==pressure)
      throw Error("Unreviewed performance or observer");
    const files={...record.files};
    const checked=name=>{
      const b=read(folder,name+".f32");
      if(hash(b)!==files[name])throw Error("Mismatched "+name);
      return b;
    };
    const raw=read(folder,"salon.f32");
    if(raw.byteLength!==frames*8 || hash(raw)!==pressure)throw Error("Mismatched stereo pressure");
    const pair=new Float32Array(raw.buffer,raw.byteOffset,frames*2);
    const maps=mapPackets(checked, store);
    const stream=pages(checked,pair,store);
    const layout=checked("layout");
    const observer=flags>=2**30?Array.from(new Float32Array(layout.buffer,layout.byteOffset+layout.length-161*4,161)):null;
    return {flags,sealed,files,maps,observer,...stream};
  }
  // The third complete performance has the same controls, with the
  // register vent mechanically sealed for the entire piece.
  const takes=[
    take(warmDir,warm,false,"7bf9a87e04b0fef4a5cbb41e930bc70c0b84a04d7758539bd5a8b3f76c47374c","58904ee73f46c1925c9aeddc50cf212963e6d52157de6ddc1e06a0aadc874551"),
    take(dryDir,ambient,false,"f50f0f4a24e27e4a79dfe0b32e976b59f98a78642ec20a3140ba984e0ba79fa5","9c5d6c59aeb155e498ae17870f474a3e617313bd7bc70684ed8ec259116fc3d5"),
    take(resolve(warmDir,"sealed"),warm,true,"18c6f7a3783a6932088687a4fdd79bc171dda27f7babe87a24d64671ea148dfc","c6847d2545dd3451881472e1f1c45f7b3e25df2bee86eed286ab1673e2491c6d"),
    take(resolve(warmDir,"cell"),gold,false,"db888242028389de82a6ccc4eda7d207fec72aadabbbbd29da35c402e6b2f12f","54d9b43bb59615fc9c23d6093e7d515676860a5e6c5d29a0b45aa8435cf19cec"),
    take(resolve(warmDir,"plate"),solid,false,"e7f96f95bdae6b6b49877916d743dfb471e6038b7fd3d0f36fec93515bdbb558","5c874472e73c5ef5faf3a831fdde0a3b69c0a9f3860921ce79ba8aec28fc2685"),
    take(resolve(warmDir,"foil"),thin,false,"8507b0fbf004f846099db9b23f9aff1cb0908054f1a500b3615ff07920641cbe","41648ddbda7aca1b5c38150c6eb71988741a44f95187c18a1a95b7827b4b338c"),
  ];
  if(!takes.slice(0,3).every(t=>t.files.layout===takes[0].files.layout)) throw Error("Geometry changed");
  // Leave the breaths blank instead of extending a score bar to the
  // start of the next phrase. All solves use the same player gestures.
  const probes=read(warmDir,"field.f32");
  if(hash(probes)!==takes[0].files.field)throw Error("Stale pressure");
  const chart=score.map((n,i)=>{
    let end=score[i+1]?.frame??frames;
    for(let f=n.frame;f<end;f+=interval)
      if(probes.readFloatLE(Math.floor(f/interval)*width*4)<1000){end=f;break;}
    return {...n,end};
  });
  const config={engineHash,alloyHash,page,openingFrames:opening,score:chart,frames,rate,interval,starts,burst,width,takes,captures,exposure,strip};
  const result=await build({
    root,configFile:false,publicDir:false,base:"./",logLevel:"error",
    define:{__TOSCA__:JSON.stringify(config)},
    build:{emptyOutDir:false,write:false,assetsInlineLimit:1_000_000,target:"es2022",
      rollupOptions:{input:resolve(root,"tosca.html"),output:{codeSplitting:false}}}
  });
  if(!result.output.some(item=>item.type==="chunk" &&
    Object.keys(item.modules).some(p=>p.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
    throw Error("Missing FrankenThreeD renderer");
  mkdirSync(outDir,{recursive:true});
  const files=[];
  function emit(name,content) {
    const path=resolve(outDir,name);
    files.push(name);
    if(existsSync(path) && readFileSync(path).equals(Buffer.from(content)))return;
    mkdirSync(dirname(path),{recursive:true});
    writeFileSync(path,content,{flag:"wx"});
  }
  for(const item of result.output)
    emit(item.fileName==="tosca.html"?"index.html":item.fileName,item.type==="chunk"?item.code:item.source);
  for(const [id,blob] of data) emit(id+".f32",blob);
  emit("franken_threed-LICENSE.txt",read(root,"../../../franken_threed/LICENSE"));
  console.log(JSON.stringify(files));
}
if(process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url)
  await publishLocal(...process.argv.slice(2));
