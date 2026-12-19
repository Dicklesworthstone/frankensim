// Usage: node tools/tosca-build.mjs warm-dir ambient-dir new-site-dir
import { deflateSync } from "node:zlib";
import { build } from "vite";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { score, support, seats, warm, ambient, frames, rate, interval, starts, burst, width,
  parentFor, engineHash, alloyHash, gold, solid, thin, hash, captures, exposure, strip } from "./tosca.mjs";

const root=fileURLToPath(new URL("../",import.meta.url));
const read=(folder,file)=>readFileSync(resolve(folder,file));

// Share crawlers read the initial HTML. Keep the canonical link stable and
// give each illustration a fresh URL only when its bytes change.
export function sharePage(html,emit){
  const url="https://frankensim.org/clarinet/";
  const title="Puccini’s Tosca · Clarinet in 3D | FrankenSim";
  const description="Hear “E lucevan le stelle” on a simulated clarinet. Watch the reed in slow motion, follow pressure waves through the bore and try a clarinet made of 14K gold.";
  const alt="Puccini’s Tosca, E lucevan le stelle. A blackwood clarinet and golden waves above Rome at night, with a waveform from the simulated performance.";
  function card(name,height){
    const png=read(resolve(root,"share/clarinet"),name+".png");
    if(png.length<33 || png.toString("hex",0,8)!=="89504e470d0a1a0a" ||
      png.toString("ascii",12,16)!=="IHDR" || png.readUInt32BE(16)!==1200 || png.readUInt32BE(20)!==height)
      throw Error(`Expected a 1200×${height} PNG for ${name}`);
    const file=name+"-"+hash(png).slice(0,12)+".png";
    emit(file,png);
    return url+file;
  }
  if(!html.includes("</head>"))throw Error("Missing Tosca page head");
  return html.replace("</head>",`<link rel="canonical" href="${url}">
<meta name="description" content="${description}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="FrankenSim">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:image" content="${card("opengraph-image",630)}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${title}">
<meta name="twitter:description" content="${description}">
<meta name="twitter:image" content="${card("twitter-image",600)}">
<meta name="twitter:image:alt" content="${alt}">
</head>`);
}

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
    const slot=at++, first=f+50-history, last=f+49;
    for(let j=0;j<26;j++){
      const start=at, source=j===25?incident:ports;
      const stride=j===25?1:25, column=j===25?0:j;
      let active=false;
      let k=first;
      for(;k<0&&k<=last;k++)words[at++]=0;
      for(;k<=last;k++){
        const q=source[stride*k+column];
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
    take(warmDir,warm,false,"06d2d80a7c7119396ef51fe688f64c9e69f3985aeece7ca18e923f2d12a5ae6b","66d986af41ba397280a11412a1df94091afb878a8cbea39f0c6aac7c32480575"),
    take(dryDir,ambient,false,"06370919c882f35c9258e6c4387d83fef042da1e9feafa29c324c57a20620150","68a90801b04e69cc1790a119c27e003b3c86455b911cc3b2525fc90c4de85b4b"),
    take(resolve(warmDir,"sealed"),warm,true,"5c8fbf5e1fa5a2c29abf5010adb28e110bcc59714239b9820d5eb760cbcb5418","b78794c475c9791147e0e22a44c792c054c84ac8f2b22d9d79e732b2130abfaa"),
    take(resolve(warmDir,"cell"),gold,false,"45d6fba5fbe1c50981aebd394bccc730b2963251a54d64361e4a5c3be91ffa41","3a19b82a927e9c3a7ed59262ee1f9dc920a7c0ad27ffb3ad75734899421c6bff"),
    take(resolve(warmDir,"plate"),solid,false,"4011491f16ad6a1c47df752ea56fe0180ef546bf932f7110c4a3a854046f276b","ba9a8d43761a956f86c7682d0436c22630792b4d6b7d1c2cfa2645e855cc0519"),
    take(resolve(warmDir,"foil"),thin,false,"94f73ba90f9e284a8f8297c65c4f31807044f86771494319c08f4161a93781c5","a6c8de960a581bab65a3ffcbdd4634e54315e775143bffef5ba353b37eec34f3"),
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
  const config={rehearsal:{support,seats:Object.fromEntries(seats)},engineHash,alloyHash,page,openingFrames:opening,score:chart,frames,rate,interval,starts,burst,width,takes,captures,exposure,strip};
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
  for(const item of result.output){
    if(item.fileName==="tosca.html")emit("index.html",sharePage(String(item.source),emit));
    else emit(item.fileName,item.type==="chunk"?item.code:item.source);
  }
  for(const [id,blob] of data) emit(id+".f32",blob);
  emit("franken_threed-LICENSE.txt",read(root,"../../../franken_threed/LICENSE"));
  console.log(JSON.stringify(files));
}
if(process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url)
  await publishLocal(...process.argv.slice(2));
