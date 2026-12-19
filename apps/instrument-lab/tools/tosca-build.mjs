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
    take(warmDir,warm,false,"203c10f87f511b1ee6782bd726f56c08b731156a1e324b59076fd96e66143144","080c8249d1ce2b5dbf73607b4e04b950fea97a8c150d96352e146eeda6872b59"),
    take(dryDir,ambient,false,"2ea9bbb8f8c0e1248d46cb77f3a538e5e35cc1daaaad435f1ddc06ce8540f941","8166298e509631439d88ea851807f07a46655e8245c3280d2283cfe2c63f3dea"),
    take(resolve(warmDir,"sealed"),warm,true,"10a0187b8b4ea1cb32da890450bfee878782afc896567cbca91660c8da46a0e9","67c2f25761ed4f4eb496c128701bff3c1f9a1195f803a8d9d37144878b229658"),
    take(resolve(warmDir,"cell"),gold,false,"d3e063ae46abb53904ac25584d18b19db340003e417dd58b9a9a01024de15d21","df358b9c986c338548df2c24ce3ee6f24d4d50d560d597620dfc0ec80e222543"),
    take(resolve(warmDir,"plate"),solid,false,"0d814c9ea0f5db3e17523314e29938aa4a04c4e9941d24f800b12475e8420eab","68129548237ac61fed2b8618386324850760c44d1d434d1c6b1ac535c1473004"),
    take(resolve(warmDir,"foil"),thin,false,"8f3d408edc63956d614d90aaac4ea2bcc5ad2c3135edc3049858430e661f5702","fffb038ddc2225b475d95860876324f97b710c36a81c567bea0057212847556c"),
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
