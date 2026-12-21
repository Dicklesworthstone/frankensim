// Authoring only, from instrument-lab with Node 24+, Chromium/WebGPU and the
// franken_threed and frankensim_website siblings. Use an empty output directory.
// python3 tin-whistle-share/fonts.py "$OUT"  # fonttools + brotli
// node share/violin/render.mjs ~/frankensim-labs/violin-chaconne/partita-hall "$OUT"
// The take is the matched wound E input to tools/build-violin.mjs.
// For the live portrait pass the self-contained /violin/live/index.html instead.
// OG_PROJECT may point to another Next/React/sharp project. PLAYWRIGHT_PATH
// may point at an external node_modules/playwright, CHROME_BIN at Chromium.
import {createRequire} from "node:module";
import {readFileSync, writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
import {build} from "vite";
import {Cycle} from "../../src/violinReplay.ts";
import {silenceSpeakers} from "../../tests/silent-speakers.mjs";

const [take,fonts,out=fonts]=process.argv.slice(2);
if(!fonts)throw Error("Usage: node share/violin/render.mjs TAKE FONT_DIRECTORY [OUTPUT_DIRECTORY]");
const root=resolve(import.meta.dirname,"../..");
const geometry=resolve(root,"../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026");
const web=createRequire(resolve(process.env.OG_PROJECT||resolve(root,"../../../frankensim_website"),"package.json"));
const {ImageResponse}=web("next/og");
const {createElement:h}=web("react");
const sharp=web("sharp");
sharp.concurrency(1);
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");

// The same VIO5 offsets and window stride as the player build. Keep the hand
// position on its 10 ms clock and take the loads from this exact cycle sample.
function opening(){
  const field=readFileSync(resolve(take,"field.bin")),cycles=readFileSync(resolve(take,"cycles.bin"));
  const sha=b=>createHash("sha256").update(b).digest("hex");
  assert.equal(sha(field),"aecb174cb2a0070b2a3fbdb8a1c2605289f0f8b5c01b8faeb76d645d0efc47cc");
  const offset=8+field.readUInt32LE(4),meta=JSON.parse(field.subarray(8,offset));
  assert.equal(sha(cycles),meta.windows);
  assert.equal(sha(readFileSync(resolve(geometry,"shell-assembly-h6.tsv"))),meta.geometry);
  assert.equal(sha(readFileSync(resolve(root,"../../data/instruments/phrases/bwv1004.tsv"))),meta.score);
  // First 40 ms cycle study. At 180 ms the bow has rolled onto D and A.
  const size=3840*(44+meta.modes)+4608*48;
  const cycle=new Cycle(meta,0,new Float32Array(cycles.buffer,cycles.byteOffset,size));
  const n=cycle.start+1920,frame=Math.floor(n/960),start=offset+48*meta.vertices;
  const hand=Float32Array.from({length:30},(_,k)=>field.readFloatLE(start+120*frame+4*k));
  const {row,q}=cycle.pose(n,hand);
  assert.ok(row[7]>0&&row[8]>0);
  const bridge=start+120*Math.ceil(meta.samples/960);
  return {cycle,n,pose:{meta,row:[...row],q:[...q],frame,bridge:field.subarray(bridge,bridge+12*meta.modes*meta.nodes)}};
}
// A stopped E4 on D, drawn by the shared arm. Read the pose and the
// tangential force at that same bridge notch from the playable Wasm.
function liveStroke(){
  const page=readFileSync(take,"utf8");
  const bytes=id=>Buffer.from(page.split('<script id="'+id+'" type="application/octet-stream">')[1].split("</script>")[0],"base64");
  const meta=JSON.parse(page.split("data-setup='")[1].split("'")[0]);
  const v=new WebAssembly.Instance(new WebAssembly.Module(bytes("wasm"))).exports;
  new Uint8Array(v.memory.buffer,v.card(),meta.cardBytes).set(bytes("model").subarray(0,meta.cardBytes));
  assert.ok(v.init(meta.cardBytes));
  v.musician(1);
  v.controls(.58,0,1);
  v.articulation(1);
  v.melody(1,2,false,false);
  const block=new Float32Array(v.memory.buffer,v.buffer(),1080);
  const n=72*128-1,force=new Float32Array(n+257);
  const row=new Float32Array(79);
  for(let i=0;i<force.length;i+=128){
    assert.ok(v.render(128));
    force.set(block.subarray(135,135+128),i);
    if(i+127!==n)continue;
    for(let s=0;s<4;s++)row.set(block.subarray(135*s+128,135*s+135),7*s);
    row.set(new Float32Array(v.memory.buffer,v.pose(),48),28);
    assert.ok((v.landed()&2)&&(row[34]&2));
    row[78]=block[135*5+128]+block[135*5+129]>0?2:0;
  }
  const scale=Math.max(...force.map(Math.abs));
  assert.ok(scale>0&&Number.isFinite(scale));
  return {n,force:force.map(f=>f/scale),pose:{meta,row:[...row]}};
}
const interactive=take.endsWith(".html");
const {cycle,n,pose,force}=interactive?liveStroke():opening();

// Expose the stage's instrument factory only in the in-memory still build.
// The viewer and this portrait share the geometry, luthier textures and pose.
async function bundle(){
  const stage=resolve(root,"src/violinStage.ts");
  const {output}=await build({root,configFile:false,publicDir:false,logLevel:"warn",
    plugins:[{name:"portrait",enforce:"pre",transform(code,id){
      if(id===stage)return code+`
        import * as web from "three/webgpu";
        import {createWebGPURendererClass} from "../../../../franken_threed/tools/ingest/three_renderer.mjs";
        window.tools={T,violin,galleryLight,web,createWebGPURendererClass};
      `;
    }}],build:{write:false,rollupOptions:{input:stage,output:{codeSplitting:false}}}});
  return output;
}

async function photograph({meta,row,q,frame,shots}){
  const {T,violin,galleryLight,web,createWebGPURendererClass}=window.tools;
  const {group,pose,live}=violin(meta);
  if(meta.cardBytes)live(new Float32Array(row),1,2,true);
  else{
    const bridge=new Float32Array(await (await fetch("/bridge")).arrayBuffer());
    pose({meta,bridge,first:frame,scope:{},carry:[]},new Float32Array(row),0,-1,
      {arrows:false,gain:1,wire:false,frame:0,coordinates:q});
  }
  const scene=new T.Scene();
  scene.add(group);
  scene.environment=galleryLight();
  // Keep the cavity dark and separate the fine wires from the polished
  // bow fittings under the portrait lights. Leave all wire gauges intact.
  group.traverseVisible(o=>{
    const color=o.material?.color?.getHex();
    if(color===0x100806)o.material=new T.MeshBasicMaterial({color:0x291110,side:T.DoubleSide});
    if(color===0xd4c5ad){
      if(o.geometry instanceof T.CylinderGeometry){
        o.material=o.material.clone();
        o.material.metalness=.34;
        o.material.color.setHex(0xffedd0);
      }else{
        o.material.metalness=.84;
        o.material.roughness=.22;
      }
    }
    if(color===0x100e0e)Object.assign(o.material,{roughness:.42,clearcoat:.1});
    if(color===0x782810)Object.assign(o.material,{roughness:.25,clearcoat:.8,clearcoatRoughness:.13});
  });
  scene.environmentIntensity=.34;
  scene.add(new T.HemisphereLight(0xfff7ed,0xffc39e,.65));
  let key;
  for(const [x,y,z,color,power] of [
    [-.71,-.32,.74,0xffeace,3.75],[.86,.28,.45,0xd7f0ff,1.9],
    [.12,.42,-.7,0xffbd6b,2.1],[.27,.86,.18,0xffecd2,.72]
  ]){
    const light=new T.DirectionalLight(color,power);
    light.position.set(x,y,z);
    if(x<0){
      key=light;
      light.castShadow=true;
      Object.assign(light.shadow.camera,{left:-.36,right:.36,top:.36,bottom:-.36,near:.01,far:2});
      light.shadow.mapSize.set(2048,2048);
      light.shadow.bias=-.00008;
    }
    scene.add(light);
  }
  const canvas=document.createElement("canvas");
  document.body.append(canvas);
  const gpu=navigator.gpu,adapter=await gpu.requestAdapter();
  if(!adapter)throw Error("WebGPU required");
  const Renderer=createWebGPURendererClass(web,{visualPreset:"parity",maxDraws:512,firstAdapter:{gpu,adapter}});
  const renderer=new Renderer({canvas,alpha:true,antialias:true});
  await renderer.init();
  renderer.toneMapping=T.ACESFilmicToneMapping;
  renderer.toneMappingExposure=1.21;
  renderer.shadowMap.enabled=true;
  const plates=[],scale=2,samples=16;
  for(const [height,x,y,distance,span,tilt,px,py] of shots){
    renderer.setDrawingBufferSize(720,height,scale);
    const camera=new T.PerspectiveCamera(2*Math.atan(span/(2*distance))*180/Math.PI,1200/height,.02,4);
    const centre=new T.Vector3(0,-.106,.035);
    camera.position.copy(centre).addScaledVector(new T.Vector3(x,y,1).normalize(),distance);
    camera.lookAt(centre);
    camera.rotateZ(tilt*Math.PI/180);
    camera.updateMatrixWorld();
    const result=document.createElement("canvas");
    result.width=canvas.width;
    result.height=canvas.height;
    const ctx=result.getContext("2d",{willReadFrequently:true});
    const sum=new Float32Array(result.width*result.height*4);
    const pixels=ctx.createImageData(result.width,result.height);
    // Integrate a disk of key light directions and subpixel camera offsets
    // at twice print size. Weight by coverage at the hair and string edges.
    for(let i=0;i<samples;i++){
      const a=i*2.39996, r=.225*Math.sqrt((i+.5)/samples);
      key.position.set(-.71+Math.sin(a)*r,-.32+Math.cos(a)*r,.74);
      const dx=((i+.5)/samples-.5)/scale,dy=(((i*5)%samples+.5)/samples-.5)/scale;
      camera.setViewOffset(1200,height,600-px+dx,height/2-py+dy,720,height);
      await new Promise(requestAnimationFrame);
      await renderer.renderAsync(scene,camera);
      ctx.globalCompositeOperation="copy";
      ctx.drawImage(canvas,0,0);
      const {data}=ctx.getImageData(0,0,result.width,result.height);
      for(let j=0;j<data.length;j+=4){
        const alpha=data[j+3];
        for(let c=j;c<j+3;c++)sum[c]+=data[c]**2*alpha;
        sum[j+3]+=alpha;
      }
    }
    for(let j=0;j<sum.length;j+=4){
      const alpha=sum[j+3];
      if(alpha)for(let c=j;c<j+3;c++)pixels.data[c]=Math.sqrt(sum[c]/alpha);
      pixels.data[j+3]=alpha/samples;
    }
    ctx.putImageData(pixels,0,0);
    plates.push(result.toDataURL().split(",")[1]);
  }
  renderer.dispose();
  return plates;
}

async function pictures(shots){
  const files=await bundle();
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN,
    args:["--mute-audio","--enable-unsafe-webgpu","--renderer-process-limit=1","--num-raster-threads=2",
      ...(process.platform==="darwin"?["--use-angle=metal"]:[])]});
  try{
    const page=await browser.newPage({viewport:{width:1200,height:630},
      userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
    await page.addInitScript(silenceSpeakers);
    page.on("pageerror",e=>console.error(e));
    // Serve the in-memory bundle directly through Playwright. No listening socket.
    await page.route("**/*",route=>{
      const path=new URL(route.request().url()).pathname.slice(1);
      if(!path)return route.fulfill({contentType:"text/html",
        body:'<!doctype html><script type="module" src="/'+files.find(f=>f.isEntry).fileName+'"></script>'});
      if(path==="bridge")return route.fulfill({body:pose.bridge});
      const file=files.find(f=>f.fileName===path);
      if(!file)return route.abort();
      return file.type==="chunk"?route.fulfill({contentType:"text/javascript",body:file.code})
        :route.fulfill({body:Buffer.from(file.source)});
    });
    await page.goto("https://portrait.invalid/");
    const {meta,row,q,frame}=pose;
    const data=await page.evaluate(photograph,{meta,row,q,frame,shots});
    return data.map(b=>Buffer.from(b,"base64"));
  }finally{await browser.close()}
}
// Height, sight line (x,y,1), distance and vertical span in metres, roll
// in degrees, then the projected bridge centre. Reframe for the wider card.
const shots=interactive?[
  [630,-.125,-.802,.79,.39,-43,306,321],
  [600,-.125,-.802,.79,.39,-43,306,307]
]:[
  [630,.344,-.873,.77,.367,-49,320,326],
  [600,.35,-.867,.80,.372,-50.5,319,312]
];
const plates=await pictures(shots);

const faces=["fraunces-normal","fraunces-italic","inter-normal"].map(name=>
  ({name,data:readFileSync(resolve(fonts,name+".ttf"))}));
const [roman,italic,sans]=faces.map(f=>f.name);
const ivory="#fff1d8",gold="#ffcb7d",aqua="#8eebe0";
const line=(d,stroke,strokeWidth,opacity=1)=>h("path",{d,stroke,strokeWidth,opacity,fill:"none"});
const coord=(x,y)=>x.toFixed(2)+" "+y.toFixed(2);

// A time sequence of the player's 48 far-field rays. Each ring advances
// ten samples and 4 cm, from 1 to 3.6 m. Exaggerate pressure radially and
// colour by mean sign. This is a polar plot, independent of camera scale.
// On the live card the rings instead unwrap consecutive 128-sample blocks
// of the D-string bridge force, oldest first, normalized to the peak.
function pressure(x,y){
  const paths=[];
  for(let j=0;j<=65;j++){
    const radius=1+.04*j;
    let total=0;
    const p=Array.from({length:48},(_,k)=>{
      const a=Math.PI*k/24+.38;
      const value=interactive?force[n-128*66+1+128*j+Math.floor(k*128/48)]:cycle.pressure(n+10*j,k,radius);
      total+=value;
      const length=radius*129+(interactive?30:radius*535)*value;
      return [x+Math.sin(a)*length,y-Math.cos(a)*length];
    });
    let d="M"+coord(...p[0]);
    for(let k=0;k<48;k++){
      const [a,b,c,e]=[47,48,49,50].map(i=>p[(k+i)%48]);
      d+="C"+coord(b[0]+(c[0]-a[0])/6,b[1]+(c[1]-a[1])/6)+" "+
        coord(c[0]-(e[0]-b[0])/6,c[1]-(e[1]-b[1])/6)+" "+coord(...c);
    }
    paths.push(line(d+"Z",total>0?gold:aqua,j%10 ? .82 : 1.45,j%10 ? .41 : .8));
  }
  return paths;
}

// Sideways velocity at the D notch (16 + string index). Gold marks
// the bow pose in this 5 ms window, sampled at the native 96 kHz.
function signal(){
  // Live audio blocks deliver the bridge forces at 48 kHz (10 ms).
  const y=interactive?i=>41-36*force[n+i-240]:i=>41-568*cycle.read(n+i-240,17);
  const d="M"+Array.from({length:481},(_,i)=>coord(28+i*.8,y(i))).join("L");
  return [
    line("M7 41H433",aqua,1,.33),line(d,aqua,2.6),
    h("path",{d:"M3 41l5 -5 5 5 -5 5z M423 41l5 -5 5 5 -5 5z",fill:gold}),
    h("circle",{cx:220,cy:y(240),r:6,fill:gold,stroke:"#112528",strokeWidth:2})
  ];
}

// The two apertures on the specimen scan, in tenths of a millimetre.
const runs=readFileSync(resolve(geometry,"top-plate-fholes-0p1mm.tsv"),"utf8");
const holes=[];
for(const side of [1,2]){
  const alpha=Buffer.alloc(640*744);
  for(const run of runs.trim().split("\n").slice(2)){
    const [id,z,x0,x1]=run.split("\t").map(Number);
    if(id!==side)continue;
    const pos=Math.round((-66.05-z)*10)*640+(id===1?640:0);
    alpha.fill(255,pos+Math.round(x0*10),pos+Math.round(x1*10));
  }
  const glyph=await sharp({create:{width:640,height:744,channels:3,background:gold}})
    .joinChannel(alpha,{raw:{width:640,height:744,channels:1}}).png().toBuffer();
  const mask=await sharp(glyph).resize(104,120).png().toBuffer();
  holes.push("data:image/png;base64,"+mask.toString("base64"));
}

function cover([height,,,,,,x,y],plate){
  const wide=height===600;
  const mid=905;
  const box=(x,y,w,ht)=>({display:"flex",position:"absolute",left:x*2,top:y*2,width:w*2,height:ht*2});
  const shade=background=>h("div",{style:{...box(0,0,1200,height),background}});
  const svg=(x,y,w,ht,...paths)=>h("svg",{style:box(x,y,w,ht),width:w*2,height:ht*2,viewBox:"0 0 "+w+" "+ht,fill:"none"},...paths);
  const text=(value,y,fontFamily,size,color,tracking=0)=>h("div",{style:{...box(mid-320,y,640,size*1.4),
    fontFamily,fontSize:size*2,lineHeight:1,letterSpacing:tracking*2,justifyContent:"center",color}},value);
  return h("div",{style:{display:"flex",position:"relative",width:2400,height:height*2,overflow:"hidden",backgroundColor:"#050e16"}},
    shade("radial-gradient(ellipse 900px 680px at 27% 49%,#147879 0%,#0b4f57 47%,rgba(10,31,43,0) 100%)"),
    svg(0,0,1200,height,...pressure(x,y)),
    shade("linear-gradient(90deg,rgba(5,12,19,0.57) 0%,rgba(5,12,19,0.05) 22%,rgba(5,12,19,0.18) 43%,#030c13 58%,#050a10 100%)"),
    shade("radial-gradient(ellipse 890px 830px at 80% 40%,rgba(16,63,87,0.55),rgba(14,29,51,0) 95%)"),
    shade("radial-gradient(ellipse 830px 580px at 18% 21%,rgba(255,165,56,0.33),rgba(244,164,72,0) 100%)"),
    shade("linear-gradient(0deg,rgba(4,8,16,.57),rgba(5,9,15,0) 28%,rgba(5,9,15,0) 80%,rgba(4,8,16,.32))"),
    h("img",{src:"data:image/png;base64,"+plate.toString("base64"),width:1440,height:height*2,style:box(0,0,720,height)}),
    h("img",{src:holes[0],width:104,height:120,style:box(mid-161,wide?41:46,52,60)}),
    h("img",{src:holes[1],width:104,height:120,style:box(mid+109,wide?41:46,52,60)}),
    text("FRANKENSIM",wide?57:62,sans,25,ivory,4.8),
    text(interactive?"LIVE VIOLIN":"J. S. BACH  ·  BWV 1004",wide?148:159,sans,27,aqua,4.4),
    text(interactive?"Play":"Chaconne",(wide?176:189)-(interactive?5:0),roman,126,ivory,-5),
    text(interactive?"Il Cannone":"in D minor",(wide?290:304)+(interactive?7:0),italic,84,gold,-.5),
    svg(mid-220,wide?398:420,440,82,...signal()),
    text(interactive?"MIDI  ·  Keys  ·  Touch":"Solo violin  ·  Il Cannone",wide?492:520,roman,39,ivory)
  );
}

for(const [i,shot] of shots.entries()){
  const height=shot[0];
  const response=new ImageResponse(cover(shot,plates[i]),{width:2400,height:2*height,fonts:faces});
  const png=await sharp(Buffer.from(await response.arrayBuffer())).resize(1200,height)
    .removeAlpha().png({compressionLevel:9,adaptiveFiltering:true}).toBuffer();
  const path=resolve(out,height===630?"opengraph-image.png":"twitter-image.png");
  assert.ok(png.length>30000 && png.readUInt32BE(16)===1200 && png.readUInt32BE(20)===height);
  writeFileSync(path,png,{flag:"wx"});
  console.log(path,png.length);
}
