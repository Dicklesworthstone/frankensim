// node tools/build-cello-live.mjs <new directory> <fs_sliding_spans.wasm> <cards>
// The page accepts mechanical coefficients and unit force responses only.
import { build } from "vite";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { shareTags } from "../cloudflare/studios.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const [out, binary, cards] = process.argv.slice(2);
if (!out || !binary || !cards) throw Error("Expected output directory, WASM module and coefficient directory");
const files = new Map();
function asset(name, bytes) {
  const hash = createHash("sha256").update(bytes).digest("hex").slice(0,16);
  const path = "assets/"+hash+"-"+name;
  files.set(path,bytes);
  return "./"+path;
}
const bytes = readFileSync(binary);
const module = new WebAssembly.Module(bytes);
function instrument(kind) {
  const read = ext => readFileSync(resolve(cards,kind+"."+ext));
  const card = read("card"), room = read("room"), data = JSON.parse(read("json"));
  const v = new WebAssembly.Instance(module).exports;
  if (card.length>v.capacity()) throw Error("Card exceeds WASM capacity");
  new Uint8Array(v.memory.buffer,v.card(),card.length).set(card);
  const admitted=kind==="gold" ? data.effusivity>0 && data.guides?.length===4 &&
                                  v.init_rolling(card.length,data.effusivity,...data.guides)
                              : data.effusivity===undefined && v.init(card.length);
  if (!admitted || !v.twist_cycles() || data.rate!==48000 || room.length!==2*8*data.samples*4 ||
      card.length!==(90+10*data.modes)*8 || !(data.scalePa>0))
    throw Error("Incompatible "+kind+" mechanical card or receiver");
  v.musician(1);
  v.pad_twist(true);
  const grip = Float64Array.from(data.grip);
  if (grip.length!==38 || !grip.every(Number.isFinite)) throw Error("Invalid player card");
  new Float64Array(v.memory.buffer,v.card(),grip.length).set(grip);
  if (!v.grasp(grip.byteLength,0) || !v.suspension(...data.suspension) ||
      v.articulation(6)!==0 || v.articulation(0)!==0) throw Error("Unreachable grip");
  const hold = Float64Array.from([...grip,...data.suspension,...data.pluck.finger,data.pluck.at]);
  // Draw the same balanced idle posture before audio permission.
  const idle = new Float32Array(180);
  idle[152]=-1;
  idle[3]=card.readDoubleLE(8*8)-.122;
  idle[4]=card.readDoubleLE(8*(18+6));
  idle.set(new Float32Array(v.memory.buffer,v.pose(),48),28);
  idle.set(new Float32Array(v.memory.buffer,v.limbs(),68),84);
  if (!v.station(.043) || !v.station(.088) || !v.bearing(3,1) || !v.draw?.(0,0,1))
    throw Error("Build the shared solver with long-span support");
  if (hold.length!==72 || !hold.every(Number.isFinite)) throw Error("Invalid plucking finger");
  new Float64Array(v.memory.buffer,v.card(),27).set(data.pluck.finger);
  if (!v.pluck_with(216,data.pluck.at) || v.articulation(7)!==0 || v.articulation(0)!==0)
    throw Error("Unreachable plucking place");
  const wires=Array.from({length:4},(_,i)=>{
    const value = column => card.readDoubleLE(8*(18+18*i+column));
    return {length:value(0),offset:value(10),tail:value(11),sleeve:value(12),mass:value(13)};
  });
  return {...data,wires,hair:card.readDoubleLE(8*8),card:asset(kind+".card",card),room:asset(kind+".room",room),
    grip:asset(kind+".grip",Buffer.from(hold.buffer)),idle:[...idle],
    board:card.readDoubleLE(8),spacing:card.readDoubleLE(16),slope:card.readDoubleLE(24)};
}
const wood=instrument("wood"), gold=instrument("gold");
if(!wood.hall)throw Error("The cards do not say in which hall they were heard");
for(const key of ["nut","bridge","hair","posture","idle","board","spacing","slope","pluck","hall"])
  if(JSON.stringify(wood[key])!==JSON.stringify(gold[key]))throw Error("Need a separate mesh for "+key);
// A heavier sleeve of the same volume fits the same mesh.
for(const [i,{mass,...span}] of wood.wires.entries()){
  const {mass:other,...matching}=gold.wires[i];
  if(JSON.stringify(span)!==JSON.stringify(matching) || Math.abs(mass/8500-other/13600)>1e-14)
    throw Error("Wire geometry differs");
}
const live={wood,gold,wasm:asset("spans.wasm",bytes)};
const share = file => readFileSync(resolve(root,"share/cello",file));
const card = JSON.parse(share("meta.json"));
for (const kind of ["opengraph","twitter"]) {
  const file=kind+"-image.png";
  card[kind]=asset(file,share(file)).slice(2);
}
const bundle=await build({
  root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  define:{__CELLO_LIVE__:JSON.stringify(live)},
  build:{outDir:resolve(out),emptyOutDir:false,write:false,
    rollupOptions:{input:resolve(root,"cello-live.html")}},
});
if(!bundle.output.some(o=>o.type==="chunk" && Object.keys(o.modules)
    .some(path=>path.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
  throw Error("Missing franken_threed sibling renderer");
for(const item of bundle.output){
  if(item.fileName==="cello-live.html"){
    const html=String(item.source);
    card.title=html.match(/<title>([^<]+)<\/title>/)[1];
    card.description=html.match(/<meta name="description" content="([^"]+)"/)[1];
    files.set("index.html",html.replace(/<meta name="description"[^>]*>/,shareTags("cello/play",card)));
  }else files.set(item.fileName,item.type==="chunk" ? item.code : item.source);
}
files.set("franken_threed-LICENSE.txt",readFileSync(resolve(root,"../../../franken_threed/LICENSE")));
files.set("favicon.svg",readFileSync(resolve(root,"public/favicon.svg")));
for(const [path,contents] of files){
  const file=resolve(out,path);
  mkdirSync(dirname(file),{recursive:true});
  writeFileSync(file,contents,{flag:"wx"});
}
console.log(JSON.stringify([...files.keys()]));
