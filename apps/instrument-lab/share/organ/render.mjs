// Authoring only. See cloudflare/organ.jsonc to build the player first.
// From instrument-lab with Playwright available and OG_PROJECT pointing at Next + React:
// uv run --no-project --with fonttools --with brotli python tin-whistle-share/fonts.py FRESH_DIR
// node share/organ/render.mjs STAGED_PLAYER FRESH_DIR
import {createRequire} from "node:module";
import {readFileSync,writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {execFileSync} from "node:child_process";
import {preview} from "vite";
import assert from "node:assert/strict";

const [studio,out]=process.argv.slice(2);
const root=resolve(import.meta.dirname,"../..");
const web=createRequire(resolve(process.env.OG_PROJECT||resolve(root,"../../../frankensim_website"),"package.json"));
const {ImageResponse}=web("next/og");
const {createElement:h}=web("react");
const sharp=web("sharp");
sharp.concurrency(1);
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const font=(name,path)=>({name,data:readFileSync(resolve(out,path))});
const faces=[font("Display","fraunces-normal.ttf"),font("Italic","fraunces-italic.ttf"),
  font("Sans","inter-normal.ttf"),
  font("Mono",resolve(root,"node_modules/@fontsource/jetbrains-mono/files/jetbrains-mono-latin-500-normal.woff"))];
const seconds=6.88;

// Frame the central tower using only the studio's own controls. Leave the
// WebGPU canvas visible while hiding interaction labels and navigation.
async function portrait(){
  const server=await preview({root,configFile:false,publicDir:false,build:{outDir:resolve(studio)},
    preview:{host:"127.0.0.1",port:0,open:false}});
  let browser;
  try{
    browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN,
      args:["--mute-audio","--enable-unsafe-webgpu","--renderer-process-limit=1",
        ...(process.platform==="darwin"?["--use-angle=metal"]:[])]});
    const page=await browser.newPage({viewport:{width:1200,height:630},
      userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
    await page.goto(server.resolvedUrls.local[0]);
    await page.waitForSelector("#play:enabled");
    await page.waitForFunction(()=>document.querySelector("#gpu").innerText.includes("WebGPU"));
    await page.addStyleTag({content:`body *{visibility:hidden!important} article:after{display:none!important}
      article{position:fixed!important;inset:0!important;width:1200px!important;height:630px!important;min-height:0!important}
      #organ[aria-busy="false"]{visibility:visible!important}`});
    await page.waitForSelector('#organ[aria-busy="false"]');
    const click=id=>page.locator("#"+id).evaluate(el=>el.click());
    await click("home");
    await page.locator("#seek").evaluate((el,t)=>{
      el.value=t;
      el.dispatchEvent(new Event("input"));
    },seconds);
    async function drag(button,x,y){
      await page.mouse.move(600,300);
      await page.mouse.down({button});
      await page.mouse.move(x,y);
      await page.mouse.up({button});
    }
    await drag("left",648,278);
    await click("plus");
    await click("plus");
    await drag("right",600,478);
    await page.mouse.move(0,0);
    await page.waitForFunction(()=>document.querySelector("#step").textContent==="6.88 s");
    await page.waitForTimeout(850); // let the still frame converge
    return "data:image/png;base64,"+(await page.screenshot()).toString("base64");
  }finally{await browser?.close();await server.close();}
}

const plate=await portrait();
// Draw the same 400 samples from each voice's left loft microphone.
// Each trace has its own vertical scale and tapers into the baseline at the ends.
const waves=["right","left","pedal"].map((part,row)=>{
  const samples=execFileSync("ffmpeg",["-nostdin","-v","error","-threads","1","-ss",String(seconds),
    "-i",resolve(studio,"tin",part+".flac"),"-t","0.016","-af","pan=mono|c0=c0","-f","s16le","-"],{timeout:30000});
  return curve(samples,row);
});

function curve(pcm,row){
  const values=Array.from({length:400},(_,i)=>pcm.readInt16LE(i*2));
  const scale=21/Math.max(...values.map(Math.abs));
  return "M"+values.map((v,i)=>{
    const y=48+(17*(row-1)-v*scale)*Math.min(1,i/55,(399-i)/55);
    return (5+i*388/399).toFixed(1)+" "+y.toFixed(1);
  }).join("L");
}

function cover(height){
  const top=(630-height)/2;
  const box=(left,y,width,hgt)=>({display:"flex",position:"absolute",left,top:y-top,width,height:hgt});
  const block=background=>h("div",{style:{...box(0,0,1200,630),background}});
  const text=(value,x,y,fontFamily,fontSize,color,tracking=0)=>h("div",{style:{
    display:"flex",position:"absolute",left:x,top:y-top,fontFamily,fontSize,
    letterSpacing:tracking,color,lineHeight:1}},value);
  const svg=(x,y,w,ht,...children)=>h("svg",{width:w,height:ht,viewBox:"0 0 "+w+" "+ht,
    style:box(x,y,w,ht),fill:"none"},...children);
  const line=(d,stroke,strokeWidth=1,opacity=1)=>h("path",{d,stroke,strokeWidth,opacity,fill:"none"});
  const gold="#ffcd7b",paper="#fff4df",mint="#86edda";
  // Fan of gilt hairlines centered on the crest, framed like a concert programme.
  let rays="";
  for(let j=-34;j<=34;j++){
    const theta=j*Math.PI/72;
    const a=172+12*Math.cos(theta),b=Math.min((204-top)/Math.cos(theta),a+(j%4===0?112:j%2===0?78:53));
    const xy=r=>[893+r*Math.sin(theta),232-r*Math.cos(theta)].map(v=>v.toFixed(1)).join(" ");
    rays+="M"+xy(a)+"L"+xy(b);
  }
  return h("div",{style:{display:"flex",position:"relative",height,width:1200,
      overflow:"hidden",backgroundColor:"#050f1b"}},
    h("img",{src:plate,width:1200,height:630,style:box(264,0,1200,630)}),
    block("linear-gradient(90deg,#061324 0%,#061324 26%,rgba(6,19,36,0.94) 35%,rgba(6,19,36,0.7) 44%,rgba(6,19,36,0.1) 61%,rgba(6,19,36,0) 70%)"),
    block("linear-gradient(0deg,rgba(1,7,18,0.46) 0%,rgba(1,7,18,0) 14%,rgba(1,7,18,0) 77%,rgba(1,7,18,0.32) 100%)"),
    block("radial-gradient(ellipse 380px 305px at 74% 14%,rgba(255,185,81,0.27) 0%,rgba(252,160,65,0) 95%)"),
    block("radial-gradient(ellipse 426px 414px at 8% 45%,rgba(19,92,120,0.35) 0%,rgba(10,62,83,0) 98%)"),
    svg(0,0,1200,630,
      line(rays,"#ffdf90",1,.42)),
    svg(0,top,1200,height,
      line(`M23 54V23H54M1146 23H1177V54M23 ${height-54}v31H54M1146 ${height-23}H1177v-31`,gold,2),
      line(`M23 54V${height-54}M54 23H1146M1177 54V${height-54}M54 ${height-23}H1146`,gold,1,.43),
      line(`M15 35H35V15M1185 35H1165V15M15 ${height-35}H35v20M1185 ${height-35}H1165v20`,gold,1.5)),
    svg(79,65,52,45,h("path",{fill:gold,d:"M1 43V18L7 14V43ZM12 43V11L18 7V43ZM23 43V4L29 0V43ZM34 43V7L40 11V43ZM45 43V14L51 18V43Z"})),
    text("FRANKENSIM",149,77,"Sans",24,paper,5),
    text("Pipe",68,122,"Display",148,paper,-4),
    text("Organ",72,249,"Italic",150,gold,-6),
    text("J. S. Bach",79,430,"Display",39,paper,.1),
    svg(262,439,20,20,h("path",{fill:gold,d:"M10 1L15 10L10 19L5 10Z"})),
    text("BWV 525",313,436,"Mono",31,paper,2),
    svg(76,483,398,96,
      line("M1 48H397",paper,1,.27),
      line(waves[0],"#c5aeff",2.2,.98),
      line(waves[1],mint,2.25),
      line(waves[2],gold,2.25))
  );
}

for(const [name,height] of [["opengraph-image",630],["twitter-image",600]]){
  const res=new ImageResponse(cover(height),{width:1200,height,fonts:faces});
  // Lossless row filtering keeps both previews below a megabyte.
  const pixels=sharp(Buffer.from(await res.arrayBuffer()));
  const png=await pixels.png({compressionLevel:9,adaptiveFiltering:true}).toBuffer();
  assert.deepEqual(await sharp(png).raw().toBuffer(),await pixels.raw().toBuffer());
  assert.ok(png.length>30000&&png.readUInt32BE(16)===1200&&png.readUInt32BE(20)===height);
  writeFileSync(resolve(out,name+".png"),png,{flag:"wx"});
}
