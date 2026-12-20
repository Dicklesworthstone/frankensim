// node tools/organ_live_build.mjs ORGAN_DIR WARM_EXPORT fs_jet_bank_live.wasm
// Standalone so rebuilding the console never needs to repack the recital.
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {dirname,resolve} from "node:path";
import {fileURLToPath} from "node:url";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {build} from "vite";

const root=fileURLToPath(new URL("../",import.meta.url));
export function shareImages(parent){
  mkdirSync(resolve(parent,"share"),{recursive:true});
  const cards=new Map();
  for(const [name,height] of [["opengraph-image",630],["twitter-image",600]]){
    const png=readFileSync(resolve(root,"share/organ",name+".png"));
    assert.equal(png.toString("hex",0,8),"89504e470d0a1a0a");
    assert.equal(png.readUInt32BE(16),1200);
    assert.equal(png.readUInt32BE(20),height);
    const file="share/"+name+"-"+createHash("sha256").update(png).digest("hex").slice(0,16)+".png";
    writeFileSync(resolve(parent,file),png);
    cards.set("share/"+name+".png",file);
  }
  return cards;
}
export async function buildConsole(parent,warm,wasm,cards=shareImages(parent)){
  const outDir=resolve(parent,"play");
  const bytes=readFileSync(wasm);
  const module=new WebAssembly.Module(bytes);
  assert.equal(WebAssembly.Module.imports(module).length,0);
  const {keys,bank,positions,capped,rate,kelvin,stock}=JSON.parse(readFileSync(resolve(warm,"take.json")));
  assert.ok(rate===48000 && kelvin===293.15 && !stock && keys.length===164);
  const engine=new WebAssembly.Instance(module).exports;
  // Both manuals of the drawing remain visible. Only wire the playable
  // compass to the solver. No recording, note times or fields in this build.
  // Two foundations, then their optional ranks in matching key order.
  const playable=[188,304,572,688].flatMap(base=>Array.from({length:15},(_,i)=>String(base+i)));
  for(const key of playable){
    const card=bank[key][0];
    assert.equal(card.length,13);
    new Float64Array(engine.memory.buffer,engine.buffer(0),13).set(card);
    assert.ok(engine.add_pipe(+key),key);
  }
  assert.equal(engine.chamber(),57600);
  const name="organ-"+createHash("sha256").update(bytes).digest("hex").slice(0,16)+".wasm";
  const {output}=await build({root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
    define:{__LIVE_BANK__:JSON.stringify({keys,bank,positions,capped,rate,playable}),__LIVE_WASM__:JSON.stringify("./"+name)},
    build:{write:false,outDir,emptyOutDir:false,rollupOptions:{input:resolve(root,"organ-play.html")}}});
  mkdirSync(outDir,{recursive:true});
  writeFileSync(resolve(outDir,name),bytes);
  const files=["play/"+name];
  for(const item of output){
    const file=item.fileName==="organ-play.html"?"index.html":item.fileName;
    mkdirSync(dirname(resolve(outDir,file)),{recursive:true});
    let content=item.type==="chunk"?item.code:item.source;
    if(file==="index.html"){
      for(const [src,file] of cards)content=content.replace(src,file);
    }
    writeFileSync(resolve(outDir,file),content);
    files.push("play/"+file);
  }
  return files;
}
if(resolve(process.argv[1])===fileURLToPath(import.meta.url))
  console.log(JSON.stringify(await buildConsole(...process.argv.slice(2))));
