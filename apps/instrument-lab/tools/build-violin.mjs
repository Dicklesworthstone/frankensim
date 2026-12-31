// One directory per export. Keep the comparison tap and the stage on the
// same audio clock, even on hosts with a per-asset size limit.
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
import { readFileSync, mkdirSync, writeFileSync, copyFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";
import { shareTags } from "../cloudflare/studios.mjs";

const root = fileURLToPath(new URL("../",import.meta.url));
const folder = process.argv.includes("--folder");
const portable = folder || process.argv.includes("--portable");
const family = process.argv.find(a=>a.startsWith("--explorer="))?.slice("--explorer=".length);
// The catalogue of the takes that are already public. Build only the page around them.
const published = process.argv.find(a=>a.startsWith("--published="))?.slice("--published=".length);
const [out, wound, solid, alloy, concert] = process.argv.slice(2).filter(arg=>!arg.startsWith("--"));
if(family && (portable||!solid))throw Error("Explorer requires both complete takes and separate assets");
if(published && (portable||family||wound))throw Error("A published catalogue names its own takes");
const digest = data => createHash("sha256").update(data).digest("hex");
const geo = resolve(root,"../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026");
const shell = digest(readFileSync(resolve(geo,"shell-assembly-h6.tsv")));
const score = digest(readFileSync(resolve(root,"../../data/instruments/phrases/bwv1004.tsv")));
const site = family||published?resolve(out,"violin"):resolve(out);
const embedded = [];
const emitted = new Set();
mkdirSync(resolve(site,"assets"),{recursive:true});
function asset(data) {
  const sha = digest(data), url = "./assets/"+sha+(folder?".js":".bin");
  if(emitted.has(sha))return {url,sha};
  emitted.add(sha);
  // A local folder can open on file: without fetching sibling binary
  // URLs. Let the browser parse just the requested pages, even offline.
  const content=folder?'document.currentScript.payload="'+data.toString("base64")+'";':data;
  writeFileSync(resolve(site,url),content,{flag:"wx"});
  if(portable&&!folder)embedded.push({sha,data});
  return {url,sha};
}
function chunks(data, size, zip=false){
  const blocks=[];
  for(let start=0;start<data.length;start+=size){
    const part=data.subarray(start,start+size);
    blocks.push(zip?{...asset(gzipSync(part,{level:3})),length:part.length}:{...asset(part),size:part.length});
  }
  return blocks;
}
// Keep each hand page independently readable by the shared CEL1 reader.
// Include the first frame of the next page for interpolation across a cut.
function playerPages(folder,m){
  if(!m.player)return;
  const data=readFileSync(resolve(folder,"player.bin"));
  if(!m.concert||data.toString("ascii",0,4)!=="CEL1"||digest(data)!==m.player)
    throw Error("Hands belong to another take");
  const base=8+data.readUInt32LE(4),card=JSON.parse(data.toString("utf8",8,base));
  const {step,stride,duration}=card,ms=12000,parts=[];
  if(step!==5||stride!==112||duration*96!==m.samples||
     data.length!==base+2*stride*(1+Math.ceil(duration/step)))
    throw Error("Invalid player clock");
  for(let t=0;t<duration;t+=ms){
    const end=Math.min(duration,t+ms);
    const header=Buffer.from(JSON.stringify({...card,duration:end-t}));
    const prefix=Buffer.from(data.subarray(0,8));
    prefix.writeUInt32LE(header.length,4);
    const rows=data.subarray(base+2*stride*(t/step),base+2*stride*(Math.ceil(end/step)+1));
    const page=Buffer.concat([prefix,header,rows]);
    parts.push({...asset(gzipSync(page,{level:3})),length:page.length,player:digest(page)});
  }
  return {hash:m.player,ms,parts};
}
// WebKit can end a raw FLAC at a late seek, even with a SEEKTABLE. Ask
// FFmpeg for a timed container and ship only its index. The media payload
// must be the very same frames as the downloadable FLAC, byte for byte.
function seekIndex(folder,name,flac){
  const file=resolve(tmpdir(),"violin-"+digest(flac)+".m4a");
  if(!existsSync(file))execFileSync("ffmpeg",["-nostdin","-n","-loglevel","error","-threads","1",
    "-i",resolve(folder,name+".flac"),"-map","0:a:0","-c:a","copy","-strict","-2",
    "-movflags","+faststart","-f","mp4",file],{timeout:120000});
  const movie=readFileSync(file);
  let skip=4;
  for(;;){
    const last=flac[skip]&128;
    skip+=4+flac.readUIntBE(skip+1,3);
    if(last)break;
  }
  const offset=movie.length-(flac.length-skip);
  if(skip>=flac.length||offset<8||movie.toString("ascii",offset-4,offset)!=="mdat"||
     movie.readUInt32BE(offset-8)!==movie.length-offset+8||
     !movie.subarray(offset).equals(flac.subarray(skip)))
    throw Error("Mismatched violin seek index for "+name);
  return {skip,header:{...asset(movie.subarray(0,offset)),size:offset}};
}
// Keep only static shapes, a load envelope and the score in the initial
// download. Group the time-major arrays in pairs of bars. A 10 ms window
// straddling a page boundary belongs to both, including the free decay.
function split(bytes,m,offset){
  const n=Math.ceil(m.samples/960),r=m.modes;
  const frame=offset+m.vertices*48;
  const bridge=frame+n*120,q=bridge+m.nodes*r*12,slip=q+n*r;
  const directions=slip+n*96,levels=directions+m.directions.length*r*4;
  const peaks=Buffer.alloc(475*4);
  for(let k=0;k<475;k++){
    let peak=0;
    for(let j=Math.floor(k*n/475);j<Math.ceil((k+1)*n/475);j++){
      const a=frame+j*120+24;
      peak=Math.max(peak,bytes.readFloatLE(a)+bytes.readFloatLE(a+4)+bytes.readFloatLE(a+8)+bytes.readFloatLE(a+12));
    }
    peaks.writeFloatLE(peak,4*k);
  }
  // The normal load gives no bow plane during a lift. Carry between the
  // nearest loaded frames across page boundaries. These two display bytes
  // never change a contact flag, a force, the hand path or the recording.
  const carry=Buffer.alloc(2*n);
  let last=-1,previous=0;
  for(let j=0;j<=n;j++){
    let sum=0,moment=0;
    if(j<n){
      for(let k=0;k<4;k++){
        const load=bytes.readFloatLE(frame+j*120+24+k*4);
        sum+=load;moment+=load*k;
      }
      if(!sum)continue;
    }
    const next=sum?moment/sum:previous;
    for(let i=last+1;i<j;i++){
      const u=(i-last)/(j-last);
      const centre=last<0?next:previous+(next-previous)*u*u*(3-2*u);
      const gap=Math.min(last<0?Infinity:i-last,j===n?Infinity:j-i);
      carry[2*i]=Math.round(85*centre);
      carry[2*i+1]=Math.min(10,gap);
    }
    previous=next;last=j;
  }
  const scene=Buffer.concat([bytes.subarray(0,frame),bytes.subarray(bridge,q),bytes.subarray(directions,levels),peaks,carry]);
  const detail=[];
  for(let b=0;b<m.bars.length-1;b+=2){
    const from=Math.floor(m.bars[b]/10),to=b+2>=m.bars.length-1?n:Math.ceil(m.bars[b+2]/10);
    const region=(origin,width)=>bytes.subarray(origin+from*width,origin+to*width);
    const part=Buffer.concat([region(frame,120),region(q,r),region(slip,96),region(levels,r)]);
    detail.push({...asset(gzipSync(part,{level:3})),length:part.length});
  }
  // Reconstruct per-bar energy from the same window means used for
  // Resonances. Split a straddling window by duration, including the
  // last partial window and free decay. mW × seconds gives mJ.
  const energy=Array(m.bars.length-1).fill(0);
  for(let j=0,b=0;j<n;j++){
    let watts=0;
    for(let k=0;k<r;k++)watts+=m.watts[k]*(bytes[levels+j*r+k]/255)**4;
    const end=Math.min((j+1)*10,m.samples/96);
    for(let t=j*10;t<end;){
      if(b+1<energy.length && t>=m.bars[b+1])b++;
      const stop=b+1===energy.length?end:Math.min(end,m.bars[b+1]);
      energy[b]+=(stop-t)*watts;
      t=stop;
    }
  }
  if(!energy.every(v=>v>0)||!(Math.abs(energy.reduce((a,b)=>a+b,0)/(1000*m.radiated)-1)<.01))
    throw Error("Bar energies do not reproduce radiated work");
  return {field:{...asset(gzipSync(scene,{level:3})),length:scene.length},detail,energy};
}
const wood=[55,62,69,76],gold=[55,62,64,66];
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const voices=m=>m.notes.map(([a,b,k,stop])=>[a,b,k,(m.tuning??wood)[k]+stop]);
function concertLine(study,concert){
  const line=voices(study).map(v=>v[3]);
  if(!concert.player)return line;
  // Bach writes out the first figure, then gives chords. The new
  // player continues bass, middle, top, middle across the first sign.
  // Preserve the open-D figures, the unison and four-string sweeps.
  const at=bar=>study.notes.findIndex(([a])=>a>=study.bars[bar-1]);
  const first=at(89),end=at(121);
  if(first<0||end-first!==32*24)throw Error("Missing first arpeggio");
  for(let j=first;j<end;j+=4){
    const [mid,low,again,high]=line.slice(j,j+4);
    if(low<mid&&mid===again&&mid<high)line.splice(j,4,low,mid,high,mid);
  }
  // The earlier recital starts directly on F sharp. The new player
  // brushes open A with D before the stop on A and the change of pair.
  if(concert.notes.length===line.length+3){
    const j=at(197),[bass,fifth,third,high]=concert.notes.slice(j,j+4);
    const a=concert.bars[196],b=bass[1],c=fifth[1],z=high[1];
    if(!same(line.slice(j,j+3),[62,78,86])||!(a<c&&c<b&&b<z)||
       !same([bass,fifth,third,high],[[a,b,1,0],[a,c,2,0],[c,z,2,9],[b,z,3,10]]))
      throw Error("Invalid open fifth in bar 197");
    line.splice(j+1,0,69);
  }
  // At both closing Ds the stopped G and the open D share one bow.
  // Check the actual strings and their common duration as well as pitch.
  if(!same(line.slice(-2),[62,62]))throw Error("Missing written cadence");
  for(const i of [-4,-2]){
    const [a,b]=concert.notes.at(i);
    if(!(a<b)||!same(concert.notes.at(i),[a,b,0,7])||!same(concert.notes.at(i+1),[a,b,1,0]))
      throw Error("Missing G/D unison");
  }
  line.push(62,62);
  return line;
}
let first,steel;
const catalog = published ? JSON.parse(readFileSync(published,"utf8")) : [wound,solid,alloy,concert].filter(Boolean).map((folder,i)=>{
  const audio=readFileSync(resolve(folder,"take.flac")), bytes=readFileSync(resolve(folder,"field.bin"));
  const offset=8+bytes.readUInt32LE(4);
  const m=JSON.parse(bytes.toString("utf8",8,offset));
  const graduated=i===3&&!!m.graduation;
  if(m.graduation&&(!graduated||!m.recoil||m.graduation.scan!==shell||
    m.geometry!==digest(readFileSync(resolve(folder,"plates.tsv")))||m.geometry===shell||
    m.basis===steel.basis))throw Error("Mismatched graduated shell");
  const gallery=readFileSync(resolve(folder,"gallery.flac")),scope=readFileSync(resolve(folder,"scope.bin"));
  const box=readFileSync(resolve(folder,"box.flac")),cycles=readFileSync(resolve(folder,"cycles.bin"));
  const windowBytes=(3840*(44+m.modes)+4608*48)*4;
  if(bytes.toString("ascii",0,4)!=="VIO5" || digest(box)!==m.box || digest(cycles)!==m.windows ||
     m.seats.length!==3 || m.limits.length!==15 || cycles.length!==windowBytes*m.cycles.length ||
     m.cycles.some(([bar,n])=>n<0 || n%3840 || n+3840>m.samples || n/96<m.bars[bar-1] ||
       (n+3840>m.bars[bar]*96 && !(bar===257 && n>=m.bars[257]*96))) ||
     m.board!==true || m.volume?.holes?.length!==2 || digest(audio)!==m.audio || digest(gallery)!==m.gallery ||
     scope.toString("hex",0,32)!==digest(bytes) || scope.length!==32+m.samples/16*16 ||
     (!graduated&&m.geometry!==shell) || m.score!==score || m.steel!==(i===1||i===3) || m.rate!==96000 ||
     !!m.concert!==(i===3) || (i===3 ? !["ortf","pair"].includes(m.front) : !!m.front || !!m.sleeve) ||
     (i===2 ? m.material!=="gold-14k-px0314" || !same(m.tuning,gold) ||
       m.stressMPa?.length!==4 || !m.stressMPa.every(p=>p>0&&p<m.proofMPa) ||
       !(m.plateKg>0&&m.density>0) : m.material || !same(m.tuning??wood,wood)) ||
     (solid && m.bars.length!==258) || m.samples!==96*(m.bars.at(-1)+5000) ||
     bytes.length!==offset+m.vertices*48+m.nodes*m.modes*12+m.modes*m.directions.length*4+
       (216+2*m.modes)*Math.ceil(m.samples/960))
    throw Error("Invalid or mismatched violin performance");
  if(first && ((!graduated&&first.basis!==m.basis) || ["order","scale","nut","bridge",
    "directions","hull","vertices","nodes","hair"].some(k=>!same(first[k],m[k])) ||
    // The recital has a hall of its own. The matched takes share a room.
    (m.platform ? i!==3 : ["room","source"].some(k=>!same(first[k],m[k])) ||
      !same(first.seats.slice(i===3?1:0),m.seats.slice(i===3?1:0))) ||
    ["drive","box","gallery","contacts","audio","ports"].some(k=>first[k]===m[k]) ||
    (i!==3 && (!same(first.bars,m.bars)||!same(first.cycles,m.cycles)||!same(voices(first),voices(m)))) ||
    !m.hands || !first.hands ||
    (i===1 ? m.hands!==first.hands : m.hands===first.hands)))
    throw Error("Incompatible comparison");
  // The recital player uses a closer station than the matched pair.
  // The earlier Concert controls played at the matched station.
  if(i===1)steel=m;
  if(i===3 && (!same(m.radii,steel.radii) ||
    ![.020,.028].some(d=>same(m.station,Array(4).fill(d))) && (m.player||!same(m.station,steel.station)) ||
    m.bridgeSections!==digest(readFileSync(resolve(geo,"bridge-sections.tsv"))) ||
    m.bridgeSilhouette!==digest(readFileSync(resolve(geo,"bridge-silhouette.tsv"))) ||
    m.cavityHz!==(graduated?6200:5000) || m.modes<=steel.modes || m.frequencies.length!==m.modes ||
    m.sleeve?.string!==0 || !(m.sleeve.distance>0 && m.sleeve.distance<.055 && m.sleeve.mass>0) ||
    m.capsules?.length!==2 || !same(m.seats[0],m.capsules[0].point) ||
    ((audio.readUInt8(20)>>1)&7)!==1 ||
    ["drive","hands","box","gallery","contacts","audio","ports","windows"].some(k=>steel[k]===m[k]) ||
    !same(concertLine(steel,m),voices(m).map(v=>v[3])) ||
    !same(steel.cycles.map(c=>c[0]),m.cycles.map(c=>c[0]))))
    throw Error("Incompatible concert reading");
  first=m;
  return {...split(bytes,m,offset),hands:playerPages(folder,m),lowest:m.hz[0],joules:m.radiated,peaks:m.limits.slice(12),
    ...(m.concert?{cavityHz:m.cavityHz,plates:graduated?"Betts":"Guarneri"}:{}),
    seek:[seekIndex(folder,"take",audio),seekIndex(folder,"gallery",gallery),seekIndex(folder,"box",box)],
    blocks:[chunks(audio,16<<20),chunks(gallery,16<<20),chunks(box,16<<20)],audio:m.audio,gallery:m.gallery,box:m.box,
    cycles:chunks(cycles,windowBytes,true),pages:chunks(scope.subarray(32),6000*16*8,true)};
});
const bundle = await build({root,configFile:false,publicDir:false,base:"./",logLevel:"warn",
  define:{__VIOLIN__:JSON.stringify(catalog)},
  build:{outDir:site,emptyOutDir:false,write:false,assetsInlineLimit:portable?1000000:4096,rollupOptions:{input:resolve(root,"violin.html"),
    output:portable?{codeSplitting:false}:undefined}}});
if (!bundle.output.some(o=>o.type==="chunk" && Object.keys(o.modules).some(p=>p.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))))
  throw Error("Missing FrankenThreeD renderer");
for(const o of bundle.output) {
  const path=resolve(site,o.fileName==="violin.html"?"index.html":o.fileName);
  mkdirSync(dirname(path),{recursive:true});
  let content=o.type==="chunk"?o.code:o.source;
  if(published && o.fileName==="violin.html"){
    const card=JSON.parse(readFileSync(resolve(root,"share/violin/meta.json"),"utf8"));
    for(const kind of ["opengraph","twitter"])
      card[kind]=kind+"-image-"+digest(readFileSync(resolve(root,"share/violin",kind+"-image.png"))).slice(0,12)+".png";
    content=String(content).replace("</head>",()=>shareTags("violin",card)+"\n</head>");
  }
  writeFileSync(path,content,{flag:"wx"});
}
writeFileSync(resolve(site,"catalog.json"),JSON.stringify(catalog),{flag:"wx"});
copyFileSync(resolve(root,"../../../franken_threed/LICENSE"),resolve(site,"franken_threed-LICENSE.txt"));
if(portable){
  const js=bundle.output.filter(o=>o.type==="chunk");
  const css=bundle.output.filter(o=>o.fileName.endsWith(".css"));
  if(js.length!==1 || css.length!==1)throw Error("Expected a single self-contained viewer");
  const path=resolve(site,"Chaconne.html");
  const page=readFileSync(resolve(site,"index.html"),"utf8")
    .replace(/<script [^>]*src="[^"]+"[^>]*><\/script>/g,"")
    .replace(/<link [^>]*href="[^"]+\.css"[^>]*>/g,()=>"<style>"+css[0].source+"</style>")
    .split("</body>")[0];
  writeFileSync(path,page,{flag:"wx"});
  for(const {sha,data} of embedded){
    writeFileSync(path,'<script type="application/octet-stream" id="'+sha+'">'+data.toString("base64")+"</script>\n",{flag:"a"});
  }
  const code=js[0].code.replace(/<\/script/gi,"<\\/script");
  writeFileSync(path,'<script type="module">'+code+"</script></body></html>",{flag:"a"});
}
if(family){
  // Stage only the family document and studio. Consume the public
  // document from the Explorer build, never the private lab dataset.
  const doc=JSON.parse(readFileSync(resolve(family),"utf8"));
  if(doc.id!=="violin")throw Error("Expected the Explorer violin document");
  doc.studio={label:"Chaconne",heading:"Violin in motion",height:1570,
    title:alloy?"Bach’s Chaconne on Il Cannone in wood and 14K gold":"Bach’s Chaconne on Il Cannone, with bow, bridge and hall probes"};
  mkdirSync(resolve(out,"data/family"),{recursive:true});
  writeFileSync(resolve(out,"data/family/violin.json"),JSON.stringify(doc),{flag:"wx"});
}
console.log("Built",site,catalog.length,"take(s)");
