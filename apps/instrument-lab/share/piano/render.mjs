// From instrument-lab, node share/piano/render.mjs URL FRESH_DIRECTORY
// Use the same 3D stage, music and browser as a visitor. Freeze the opening
// G and plot the two pressure channels at the rim. No external image assets.
import {createRequire} from "node:module";
import {mkdirSync,writeFileSync} from "node:fs";
import {join} from "node:path";
import {silenceSpeakers} from "../../tests/silent-speakers.mjs";

const [url,out]=process.argv.slice(2);
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
mkdirSync(out);
const browser=await chromium.launch({executablePath:process.env.CHROME,
  args:["--mute-audio","--renderer-process-limit=1","--enable-unsafe-webgpu","--use-angle=metal"]});
try{
  const page=await browser.newPage({viewport:{width:1200,height:630},deviceScaleFactor:2});
  await page.addInitScript(silenceSpeakers);
  await page.goto(url);
  const ready=lens=>page.waitForFunction(name=>document.querySelector("#stage canvas").dataset.ready===name,lens);
  await ready("grand");
  await page.click("#inspect");
  await ready("action");
  const peak=Number(await page.getAttribute("#stage canvas","data-sample"));
  await page.click("#view-grand");
  await ready("grand");
  await page.addStyleTag({content:`
    html{scrollbar-gutter:auto;overflow:hidden}
    body{margin:0;padding:0;overflow:hidden;background:#080e15}
    body>*:not(#stage,#cover){display:none!important}
    #stage{position:fixed;inset:0;left:205px;width:1260px;height:658px}
    #stage canvas{width:100%;height:100%;display:block}
    #cover{position:fixed;inset:0;pointer-events:none;color:#ffefd1;
      background:linear-gradient(90deg,#060e19 0%,#091321fa 19%,#091321ee 30%,#08101d00 61%),
                 linear-gradient(0deg,#060f20b5,transparent 38%,transparent 75%,#060f2055)}
    #cover>*{position:absolute;left:65px;line-height:1}
    #cover header{top:57px;display:flex;align-items:center;gap:15px;color:#ffd290;
      font:600 20px/1.1 "Avenir Next",sans-serif;letter-spacing:5px}
    #cover svg{width:26px;height:26px;stroke-linecap:butt}
    #cover h1{top:153px;margin:0;font:normal 135px/1.08 "Baskerville",Georgia,serif;
      color:#fff3dd;letter-spacing:-4px;left:59px}
    #cover em{top:308px;font:italic 48px/1.12 Baskerville,Georgia,serif;color:#ffe0ac}
    #cover small{top:389px;font:500 20px/1.3 "Avenir Next",sans-serif;letter-spacing:4px;color:#ffdb9a}
    #cover canvas{top:468px;width:397px;height:95px}
  `});
  await page.evaluate(async sample=>{
    const stage=document.querySelector("#stage");
    document.body.append(stage);
    const cover=document.createElement("div");
    cover.id="cover";
    cover.innerHTML=`<header>FRANKENSIM</header>
      <h1>Chopin</h1><em>Piano Sonata No. 3</em><small>B MINOR  ·  OP. 58</small><canvas width="794" height="190"></canvas>`;
    cover.querySelector("header").prepend(document.querySelector(".brand svg").cloneNode(true));
    document.body.append(cover);
    const src=performance.getEntriesByType("resource").find(e=>e.name.includes("/grand/hall0-"));
    const ctx=new OfflineAudioContext(2,1,48000);
    const buffer=await ctx.decodeAudioData(await (await fetch(src.name)).arrayBuffer());
    const p=cover.querySelector("canvas").getContext("2d");
    const lines=[0,1].map(ch=>buffer.getChannelData(ch).subarray(sample,sample+2160));
    const level=Math.max(...lines.flatMap(y=>Array.from(y,Math.abs)));
    if(!(level>0))throw Error("No measured pressure at the first stroke");
    for(const [i,y] of lines.entries()){
      p.beginPath();p.strokeStyle=i?"#ffcf88":"#68d3de";p.lineWidth=2.1;
      p.globalAlpha=i?.9:.68;
      for(let k=0;k<y.length;k++)p.lineTo(794*k/y.length,95-88*y[k]/level);
      p.stroke();
    }
    await document.fonts.ready;
  },peak);
  await page.mouse.move(800,320);
  await page.mouse.wheel(0,37);
  await page.waitForTimeout(950);
  for(const [name,height] of [["opengraph",630],["twitter",600]]){
    const png=await page.screenshot({clip:{x:0,y:(630-height)/2,width:1200,height},scale:"css"});
    writeFileSync(join(out,name+"-image.png"),png,{flag:"wx"});
  }
}finally{await browser.close();}
