// Usage: node tools/tosca-build.mjs warm-dir ambient-dir new-site-dir
import { build } from "vite";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { score, warm, ambient, frames, rate, interval, starts, burst, width,
  signature as expectedDigest, engineHash, hash } from "./tosca.mjs";

const root=fileURLToPath(new URL("../",import.meta.url));
const read=(folder,file)=>readFileSync(resolve(folder,file));

export function verify(take, flags, receipt, parent) {
  const {signature:sourceDigest}=take; // Public hash of the player, score and engine.
  if(take.flags!==flags || sourceDigest!==expectedDigest || take.frames!==frames ||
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
    if(record.engineHash!==engineHash || record.sealed!==sealed ||
      room.parent!==parent || room.pressure!==pressure)
      throw Error("Unreviewed performance or observer");
    const files={...record.files};
    const checked=name=>{
      const b=read(folder,name+".f32");
      if(hash(b)!==files[name])throw Error("Mismatched "+name);
      return b;
    };
    for(const name of ["broad","axis","bell","moving","field","sweep","action"])data.set(files[name],checked(name));
    const raw=read(folder,"salon.f32");
    if(raw.byteLength!==frames*8 || hash(raw)!==pressure)throw Error("Mismatched stereo pressure");
    const pair=new Float32Array(raw.buffer,raw.byteOffset,frames*2);
    for(const [i,key] of ["left","right"].entries())
      files[key]=store(Float32Array.from({length:frames},(_,j)=>pair[2*j+i]));
    const maps=mapPackets(checked, store);
    return {flags,sealed,files,maps};
  }
  // The third complete performance has the same controls, with the
  // register vent mechanically sealed for the entire piece.
  const takes=[
    take(warmDir,warm,false,"91aacb4f093123bff288134fd745912738a4f7157e5d19525f74639bcf706ee4","7d783ee061d20389cc881add61155f560006ec97c4e7369b65f0e1b46a526ef2"),
    take(dryDir,ambient,false,"d56886b65f07eeb47962ed7ec5a3ae87646313abb2148b2c9269162044bfb415","4f92d6c7fe9be859e2c86241564800c2f9ce450c42d274ba13d553c388ef6ab9"),
    take(resolve(warmDir,"sealed"),warm,true,"8cad53d73d62c16caf024756b9111289e26d6801b54a58e32a94bc11396b50d3","6d4b6d8f400c5514417d9a7801dbd0d8232772b37d0e154d5629bb29660e5b41")];
  if(!takes.every(t=>t.files.layout===takes[0].files.layout)) throw Error("Geometry changed");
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
  const config={engineHash,score:chart,frames,rate,interval,starts,burst,width,takes};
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
