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
    take.rate!==rate || receipt.room!=="recital" || receipt.parent!==parent)
    throw Error("Stale or mixed wind performance");
}

async function publishLocal(warmDir,dryDir,outDir) {
  const data=new Map();
  function take(folder,flags,parent,pressure) {
    const bytes=read(folder,"take.json"), record=JSON.parse(bytes);
    const room=JSON.parse(read(folder,"recital.json"));
    verify(record,flags,room,hash(bytes));
    if(record.engineHash!==engineHash || room.parent!==parent || room.pressure!==pressure)
      throw Error("Unreviewed performance or observer");
    const files={...record.files,recital:room.pressure};
    for(const name of ["recital","broad","field","sweep"]) {
      const blob=read(folder,name+".f32");
      if(hash(blob)!==files[name]) throw Error("Mismatched "+name);
      data.set(files[name],blob);
    }
    return {flags,files};
  }
  // Pin the two performances heard together, including every source
  // and field hash in take.json and the separate exterior result.
  const takes=[take(warmDir,warm,
    "b0a79aded4ac3552d5c88642a669f373399ac61bfa44ba5f36ba28be369b8aeb",
    "15196cd09d26400f8efbff8602557a89ab460fb3f46724e093bf51ca224e55f7"),
    take(dryDir,ambient,
    "534dcdb666619193ea1d32230b079981bd17e7f388d6b114b5c0d60983d1880f",
    "0aea23948622daf1baf87b575e4b846e329365e567330f7aecf64e457eed053d")];
  if(takes[0].files.layout!==takes[1].files.layout) throw Error("Geometry changed");
  // Leave the breaths blank instead of extending a score bar to the
  // start of the next phrase. Both solves use the same player gestures.
  const probes=read(warmDir,"field.f32");
  if(hash(probes)!==takes[0].files.field)throw Error("Stale pressure");
  const chart=score.map((n,i)=>{
    let end=score[i+1]?.frame??frames;
    for(let f=n.frame;f<end;f+=interval)
      if(probes.readFloatLE(Math.floor(f/interval)*width*4)<1000){end=f;break;}
    return {...n,end};
  });
  const config={score:chart,frames,rate,interval,starts,burst,width,takes};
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
