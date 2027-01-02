// Run from instrument-lab with the new site served locally.
// node share/double-bass/render.mjs http://127.0.0.1:8000/double-bass/ WOOD_PAGES NEW_FOLDER
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {gunzipSync} from "node:zlib";
import {silenceSpeakers} from "../../tests/silent-speakers.mjs";

const [url,pages,out]=process.argv.slice(2);
assert(out&&["127.0.0.1","localhost"].includes(new URL(url).hostname));
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
// A short history at every angle in the Pressure view. Each trace uses
// its own physical calibration, then all share one vertical scale.
const t=.92,source=name=>readFileSync(resolve(pages,name));
const {angles,airRate}=JSON.parse(source("body.json"));
const {page}=JSON.parse(source("index.json"));
const block=gunzipSync(source("air0.gz"));
const n=(page+.080)*airRate;
assert.equal(block.length,(angles.length+1)*(4+2*n));
const traces=angles.map((_,i)=>{
  const scale=block.readFloatLE(4*i);
  const end=i*n+Math.round((t+.040)*airRate);
  return Array.from({length:306},(_,k)=>{
    const sample=block.readInt16LE(4*(angles.length+1)+2*(end-305+k));
    return sample*Math.abs(sample)*scale;
  });
});
const peak=Math.max(...traces.flat().map(Math.abs));
assert(angles.length===13&&peak>0&&Number.isFinite(peak));
mkdirSync(out);
const browser=await chromium.launch({channel:"chromium",args:["--mute-audio","--renderer-process-limit=2","--num-raster-threads=2"]});
try{
  const p=await browser.newPage({viewport:{width:1200,height:630},deviceScaleFactor:2,
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await p.addInitScript(silenceSpeakers);
  await p.goto(url);
  await p.locator("#play:enabled").waitFor();
  await p.locator("#notice").waitFor({state:"hidden"});
  await p.locator("#position").evaluate((el,t)=>{
    el.value=String(t);
    el.dispatchEvent(new Event("input"));
  },t);
  const rect=await p.locator("#stage").boundingBox();
  const x=rect.x+.48*rect.width,y=rect.y+.34*rect.height;
  await p.mouse.move(x,y);
  await p.mouse.down();
  await p.mouse.move(x-.013*rect.height,y-.042*rect.height,{steps:4});
  await p.mouse.up();
  await p.addStyleTag({content:`
    html,body {overflow:hidden;background:#101c1a}
    main,header {visibility:hidden}
    #stage {visibility:visible;position:fixed;inset:calc(50vh - 540px) auto auto 419px;
      width:876px;height:1080px;transform:rotate(15deg)}
    .print {position:fixed;inset:0;color:#f9f2e0;
      background:linear-gradient(90deg,#091411 1%,#0c1917fc 30%,#0c1917d1 40%,#0c191700 59%),
        radial-gradient(ellipse 72% 106% at 71% 49%,transparent 22%,#091413b3 89%)}
    .print .mark {display:flex;align-items:center;gap:13px;font-size:29px;letter-spacing:-1.1px;font-weight:560;
      position:absolute;left:65px;top:47px}
    .print .mark svg {width:40px;height:40px;stroke:var(--accent);stroke-width:2.25;fill:none}
    .print h1 {font:500 148px/.82 var(--serif);letter-spacing:-7px;position:absolute;left:58px;top:125px}
    .print i {color:#ffcc85;display:block;font-size:1.17em;letter-spacing:-8px;opacity:1;margin:-3px 0 0 20px;font-style:italic}
    .print .line {position:absolute;left:68px;top:407px;font:500 28px/1.32 var(--serif);letter-spacing:-.3px}
    .print strong {display:block;font:normal 17px/1.76 var(--mono);color:#ffcb84;letter-spacing:3.4px}
    .print .sound {width:480px;height:116px;position:absolute;left:51px;top:calc(50vh + 168px)}
  `});
  await p.evaluate(({traces,peak})=>{
    const card=document.createElement("article");
    card.className="print";
    card.innerHTML='<div class="mark"><svg viewBox="0 0 34 34"><use href="#instrument-mark"/></svg>FrankenSim</div>'+
      '<h1>Double<i>bass</i></h1><div class="line"><strong>ANDRÉS MARTÍN</strong>Sonata for Solo Double Bass</div>'+
      '<svg class="sound" viewBox="0 0 480 116" fill="none"></svg>';
    traces.forEach((samples,i)=>{
      const path=document.createElementNS("http://www.w3.org/2000/svg","path");
      const row=samples.map((x,j)=>[18+1.35*j+3.2*i,76-3.4*i-32*x/peak]);
      path.setAttribute("d","M"+row.map(x=>x.join(",")).join("L"));
      path.setAttribute("stroke",i>7?"#ffcb83":"#91f2ce");
      path.setAttribute("stroke-width",i===0||i===12?"1.7":".95");
      path.setAttribute("opacity",i===0||i===12?".98":".64");
      card.lastElementChild.append(path);
    });
    document.body.append(card);
    return document.fonts.ready.then(()=>true);
  },{traces,peak});
  for(const [name,height] of [["opengraph",630],["twitter",600]]){
    await p.setViewportSize({width:1200,height});
    await p.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done()))));
    const png=await p.screenshot({scale:"css"});
    assert(png.length>120000&&png.readUInt32BE(16)===1200&&png.readUInt32BE(20)===height);
    writeFileSync(resolve(out,name+"-image.png"),png,{flag:"wx"});
  }
}finally{await browser.close()}
