// Authoring only. Regular builds use the two reviewed PNGs in this directory.
import {createRequire} from "node:module";
import {readFileSync,writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {createHash} from "node:crypto";
import {gunzipSync} from "node:zlib";
import {build} from "vite";
import {readBound} from "../src/tin-whistle/studyArchive.ts";
import {columns} from "../src/tin-whistle/take.ts";
import {microscopePage} from "../src/tin-whistle/microscope.ts";
import {meshBytes} from "../src/tin-whistle/meshBytes.ts";

const here=import.meta.dirname;
const [archive,fonts,out]=process.argv.slice(2);
const require=createRequire(import.meta.url);
const web=createRequire(resolve(process.env.OG_PROJECT||resolve(here,"../../../../frankensim_website"),"package.json"));
const {ImageResponse}=web("next/og");
const {createElement:h}=web("react");
const {chromium}=require(process.env.PLAYWRIGHT_PATH||"playwright");
const font=(name,path)=>({name,data:readFileSync(resolve(fonts,path))});
const faces=[font("Display","fraunces-normal.ttf"),font("Italic","fraunces-italic.ttf"),
  font("Sans","inter-normal.ttf"),
  font("Mono",resolve(here,"../node_modules/@fontsource/jetbrains-mono/files/jetbrains-mono-latin-500-normal.woff"))];
const sha=bytes=>createHash("sha256").update(bytes).digest("hex");

async function artwork(){
  const b=JSON.parse(readFileSync(resolve(archive,"library.json"),"utf8")).concert;
  const unpack=(f,id)=>readBound(f,id,Uint8Array.from(gunzipSync(readFileSync(resolve(archive,f.path)))).buffer);
  const head=meshBytes(await unpack(b.head,b.meshTag),true);
  const wasm=await WebAssembly.compile(await unpack(b.observer,b.source.solver));
  const page=b.pages[2];
  const {rows}=microscopePage(wasm,b.near,new Uint8Array(await unpack(page.state,b.digest)),375);
  if(sha(rows)!==page.detail||sha(new Uint8Array(head))!==b.meshTag)throw Error("Unexpected cover source");
  const first=4320; // 90 ms into the 48 kHz page
  const row=Array.from(rows.subarray(first*columns,(first+1)*columns));
  const profiles=Array.from({length:49},(_,j)=>{
    const start=(first+j)*columns+16;
    return Array.from(rows.subarray(start,start+111));
  });
  const result=await build({root:here,configFile:false,publicDir:false,logLevel:"error",
    build:{write:false,target:"es2022",rolldownOptions:{input:resolve(here,"portrait.mjs"),
      output:{codeSplitting:false,format:"iife"}}}});
  const browser=await chromium.launch({channel:"chromium",args:["--mute-audio","--use-angle=metal"]});
  try{
    const page=await browser.newPage();
    await page.route("http://localhost/**",route=>route.fulfill(route.request().url().endsWith("/mesh")?
      {body:Buffer.from(head)}:{body:"<!doctype html>",contentType:"text/html"}));
    await page.goto("http://localhost/");
    await page.addScriptTag({content:result.output.find(item=>item.type==="chunk").code});
    return await page.evaluate(data=>window.paint(data),{profiles,geometry:b.geometry,row});
  }finally{await browser.close();}
}

const plate=await artwork();
function cover(height){
  const top=(630-height)/2;
  const text=(value,x,y,fontFamily,fontSize,color,tracking=0)=>h("div",{style:{
    display:"flex",position:"absolute",left:x,top:y-top,fontFamily,fontSize,
    letterSpacing:tracking,color,lineHeight:1}},value);
  const mint="#88efdb",paper="#fff6df",amber="#ffc773";
  return h("div",{style:{display:"flex",position:"relative",height,width:1200,overflow:"hidden"}},
    h("img",{src:plate,width:1200,height:630,style:{position:"absolute",left:0,top:-top}}),
    h("svg",{width:55,height:42,viewBox:"0 0 55 42",style:{position:"absolute",left:72,top:74-top}},
      h("path",{d:"M0 21 H12 L18 3 L26 39 L34 10 L39 21 H55",fill:"none",stroke:mint,strokeWidth:3})),
    text("FRANKENSIM",145,83,"Mono",25,mint,4),
    text("The",66,153,"Display",128,paper,-7),
    text("Tin",288,153,"Display",128,paper,-7),
    text("Whistle",60,267,"Italic",155,amber,-8),
    text("How breath becomes a note",76,464,"Sans",32,paper,-1)
  );
}
for(const [name,height] of [["opengraph",630],["twitter",600]]){
  const res=new ImageResponse(cover(height),{width:1200,height,fonts:faces});
  const image=Buffer.from(await res.arrayBuffer());
  if(image.length<30000||image.readUInt32BE(16)!==1200||image.readUInt32BE(20)!==height)
    throw Error("Share rendering failed");
  writeFileSync(resolve(out,name+".png"),image,{flag:"wx"});
  console.log(name,1200,height,image.length,sha(image));
}
