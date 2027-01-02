// Use the playing page and its own paged pressure samples. No network resources.
// node share/viola/render.mjs http://127.0.0.1:9077/wood1/viola/ PAGE_DATA NEW_FOLDER
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {resolve} from "node:path";
import {silenceSpeakers} from "../../tests/silent-speakers.mjs";

const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH||"playwright");
const [url,take,out]=process.argv.slice(2);
assert(out&&["127.0.0.1","localhost"].includes(new URL(url).hostname));
const source=file=>readFileSync(resolve(take,file));
const meta=JSON.parse(source("index.json"));
const second=14.65;
const i=Math.floor(second/meta.chunk);
const trace=gunzipSync(source("trace"+i+".pak"));
const ticks=meta.rate*meta.chunk,frames=ticks/meta.step;
const offset=Math.round((second-i*meta.chunk)*meta.rate/meta.step);
const samples=[17,18].map(ch=>Array.from({length:248},(_,j)=>
  trace.readInt16LE(ticks+2*(ch*frames+offset-124+j))*meta.scales[i][ch]));
const peak=Math.max(...samples.flat().map(Math.abs));
assert(peak>0&&Number.isFinite(peak));
mkdirSync(out);
const browser=await chromium.launch({args:["--mute-audio","--use-angle=metal","--renderer-process-limit=2","--num-raster-threads=2"]});
try{
  const p=await browser.newPage({deviceScaleFactor:2,viewport:{width:1200,height:630},
    userAgent:"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"});
  await p.addInitScript(silenceSpeakers);
  await p.goto(url,{waitUntil:"domcontentloaded"});
  await p.locator("#play:enabled").waitFor();
  await p.locator("#seek").evaluate((el,s)=>{el.value=String(s);el.dispatchEvent(new Event("input"))},second);
  await p.locator("#loading").waitFor({state:"hidden"});
  await p.addStyleTag({content:`
  body{overflow:hidden;background:radial-gradient(ellipse 72% 120% at 73% 45%,#5a402e,#162021 59%,#0d1415)}
  main{visibility:hidden}
  .stage{visibility:visible;position:fixed;left:330px;top:calc(50vh - 438px);width:1300px;height:768px;
    background:none;z-index:1;pointer-events:none}
  .stage>*:not(#model){display:none}
  .engraving{position:fixed;inset:0;z-index:2;
    background:linear-gradient(90deg,#0b1415a6,#0b141505 49%,transparent 58%)}
  .engraving h1{font:530 174px/1 var(--title);letter-spacing:-7px;color:#fff4df;position:absolute;left:61px;top:134px}
  .engraving .composer{font:500 20px var(--mono);color:#f6be7d;letter-spacing:3px}
  .engraving .work{position:absolute;left:67px;top:335px}
  .engraving h2{font:453 38px/1.3 var(--title);letter-spacing:-1.3px;margin-top:9px}
  .engraving i{color:#c4d2ce;font:italic 490 28px/1.4 var(--title)}
  .engraving b{position:absolute;top:53px;left:68px;font:550 29px var(--title);letter-spacing:-1.1px}
  .engraving svg{position:absolute;bottom:4.6%;left:65px;width:434px;height:103px}
  `});
  await p.evaluate(({samples,peak})=>{
    const div=document.createElement("div");
    div.className="engraving";
    div.innerHTML='<b>FrankenSim</b><h1>Viola<span>.</span></h1><div class="work">'+
      '<div class="composer">BRAHMS · OP. 120 NO. 1</div><h2>Sonata in F minor</h2><i>I. Allegro appassionato</i></div>'+
      '<svg viewBox="0 0 500 108" fill="none">'+samples.map((row,i)=>
        '<polyline points="'+row.map((x,j)=>(4+2*j)+','+(32+i*44+x/peak*27)).join(" ")+'" stroke="'+
        ["#ffbd71","#7de2ce"][i]+'" stroke-width="1.7" stroke-opacity=".94"/>').join("")+'</svg>';
    document.body.append(div);
    return document.fonts.ready.then(()=>true);
  },{samples,peak});
  for(const [kind,height] of [["opengraph",630],["twitter",600]]){
    await p.setViewportSize({width:1200,height});
    await p.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done()))));
    assert.equal(await p.locator("#pitch").textContent(),"C4");
    const png=await p.screenshot({scale:"css"});
    assert(png.length>120000&&png.readUInt32BE(16)===1200&&png.readUInt32BE(20)===height);
    writeFileSync(resolve(out,kind+"-image.png"),png,{flag:"wx"});
  }
}finally{await browser.close()}
