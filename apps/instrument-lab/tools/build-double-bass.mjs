// node tools/build-double-bass.mjs NEW_SITE WOOD [GOLD [DAMPED]] [--play WASM WOOD_DESK GOLD_DESK]
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync, gunzipSync } from "node:zlib";
import { build } from "vite";
import { shareTags } from "../cloudflare/studios.mjs";

const root=fileURLToPath(new URL("../",import.meta.url));
const [site,...sources]=process.argv.slice(2);
const interactive=sources.includes("--play")?sources.splice(sources.indexOf("--play")+1):null;
if(interactive)assert.equal(sources.pop(),"--play");
assert(site&&sources.length&&sources.length<=3,"Expected a fresh site path and solved pages");
const outDir=resolve(site,"double-bass");
mkdirSync(resolve(site),{recursive:true});
mkdirSync(outDir);
function put(name,data){
  assert(data.length<25*1024*1024,"Oversize file "+name);
  writeFileSync(resolve(outDir,name),data,{flag:"wx"});
  return name;
}
const named=(stem,ext,data)=>put(stem+"-"+createHash("sha256").update(data).digest("hex").slice(0,20)+"."+ext,data);
const geometry=gunzipSync(readFileSync(resolve(sources[0],"shell.gz")));
const shell=named("johannsson","pak",gzipSync(geometry));
let common;
const takes={};
const input=[resolve(root,"double-bass.html")];
const live={};
if(interactive){
  assert.equal(interactive.length,3);
  assert(sources.length>=2);
  const bytes=readFileSync(resolve(interactive[0]));
  assert(WebAssembly.validate(bytes));
  live.wasm=named("sliding-spans","wasm",bytes);
  input.push(resolve(root,"double-bass-play.html"));
}
for(const [index,path] of sources.entries()){
  const key=["wood","gold","quiet"][index];
  const read=f=>readFileSync(resolve(path,f));
  assert(geometry.equals(gunzipSync(read("shell.gz"))),"Different geometry at "+path);
  const t=JSON.parse(read("index.json"));
  assert.equal(t.gold,key==="gold");
  assert.equal(t.rate,48000);
  assert.equal(t.phrases.length,43);
  assert(t.seconds>0&&t.seconds%t.page===0);
  const clock=[t.seconds,t.page,t.seats,t.notes,t.plucks,t.free,t.tuning,t.scalePa];
  common??=clock;
  assert.deepEqual(clock,common,"Programmes or seats differ");
  const pages=(kind,ext,bytes)=>Array.from({length:t.seconds/t.page},(_,i)=>{
    const name=kind+i;
    const file=read(name+"."+ext);
    if(ext==="gz")assert.equal(gunzipSync(file).length,bytes*t.page);
    else assert.equal(file.toString("ascii",0,4),"fLaC");
    return named(key+"-"+name,ext==="gz"?"pak":ext,file);
  });
  t.files={hand:pages("hand","gz",200*236*4),edge:pages("edge","gz",96000*2)};
  for(const seat of t.seats)t.files[seat]=pages(seat,"flac");
  if(existsSync(resolve(path,"body.json"))){
    const m=t.fields=JSON.parse(read("body.json"));
    const {tiles,contacts}=JSON.parse(read("contact.json"));
    assert.equal(contacts.length,4);
    for(const changes of contacts){
      assert.equal(changes.length%2,0);
      assert(changes.every((tick,i)=>tick>=0&&tick<t.seconds*96000&&(i===0||changes[i-1]<tick)));
    }
    Object.assign(m,{tiles,contacts});
    assert.equal(m.modes,t.modes);
    assert.equal(m.hz.length,32);
    assert.equal(m.angles.length,13);
    const section=(kind,id,bytes)=>{
      const file=read(kind+id+".gz");
      assert.equal(gunzipSync(file).length,bytes,kind+id);
      return named(key+"-"+kind+id,"pak",file);
    };
    for(const [kind,size] of Object.entries({
      plates:(m.plates[0]+m.plates[1])*m.hz.length*4, bridge:m.nodes*m.modes*12,
      radiation:m.flexRate*t.seconds*4
    }))t.files[kind]=[section(kind,"",size)];
    for(const [kind,size] of Object.entries({
      flex:m.modes*(4+t.page*m.flexRate*2), motion:m.hz.length*(4+2*(t.page+.024)*m.plateRate),
      air:(m.angles.length+1)*(4+2*(t.page+.080)*m.airRate),
      power:20*4000*t.page,load:80*4000*t.page
    }))t.files[kind]=t.files.hand.map((_,i)=>section(kind,i,Math.round(size)));
    t.files.detail=m.tiles.map(([a,b],i)=>section("detail",i,(b-a)*80*4));
  }
  takes[key]=named(key,"json",Buffer.from(JSON.stringify(t)));
  if(interactive&&index<2){
    const get=f=>readFileSync(resolve(interactive[index+1],f));
    const settings=get("setup.json"),setup=JSON.parse(settings),card=get("mechanics.card");
    for(const field of ["rate","modes","scalePa","gold"])assert.equal(setup[field],t[field],field);
    assert.equal(card.length,8*(18+4*18+10*t.modes));
    assert(setup.frames>0&&setup.loss>=0&&setup.loss<3e-6);
    assert.equal(setup.call.at(-1)[1],"end");
    const ear=side=>{
      const bins=get(side+".bin");
      assert.equal(bins.length,8*4*setup.frames);
      return named(key+"-"+side,"bin",bins);
    };
    live[key]={setup:named(key+"-setup","json",settings),card:named(key+"-model","bin",card),
      left:ear("left"),right:ear("right")};
  }
}
put("favicon.svg",readFileSync(resolve(root,"public/favicon.svg")));
const cover=file=>readFileSync(resolve(root,"share/double-bass",file));
const card={
  ...JSON.parse(cover("meta.json")),
  opengraph:named("opengraph-image","png",cover("opengraph-image.png")),
  twitter:named("twitter-image","png",cover("twitter-image.png"))
};
await build({
  root,publicDir:false,configFile:false,base:"./",
  plugins:[{name:"double-bass-pages",transformIndexHtml(html,ctx){
    const play=ctx.filename.endsWith("double-bass-play.html");
    const raw=interactive?html:html.replace('<a class="sibling" href="./play/">Play live ↗</a>',"");
    const tags=shareTags("double-bass",play?{...card,...card.live}:card,play?"play/":"");
    const result=raw.replace(/<meta name="description"[^>]*>\s*<link rel="canonical"[^>]*>/,tags);
    assert.notEqual(result,raw,"Missing metadata in "+ctx.filename);
    return result;
  }}],
  define:{__DB_RECITAL__:JSON.stringify({takes,shell}),__DB_LIVE__:JSON.stringify(live)},
  build:{outDir,emptyOutDir:false,target:"es2022",reportCompressedSize:false,
    rollupOptions:{input}}
});
put("index.html",readFileSync(resolve(outDir,"double-bass.html")));
if(interactive){
  mkdirSync(resolve(outDir,"play"));
  put("play/index.html",readFileSync(resolve(outDir,"double-bass-play.html")));
}
writeFileSync(resolve(site,"_headers"),[
  "/double-bass/*",
  "  X-Content-Type-Options: nosniff",
  "  Referrer-Policy: strict-origin-when-cross-origin",
  "  Permissions-Policy: microphone=(), camera=()",
  "/double-bass/assets/*",
  "  Cache-Control: public, max-age=31536000, immutable",
  ""
].join("\n"),{flag:"wx"});
console.log("Double bass",outDir,takes);
