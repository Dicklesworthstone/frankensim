// Set WHISTLE_SITE to a built directory or HTTPS URL to test the published document too.
import assert from "node:assert/strict";
import {test} from "node:test";
import {readFileSync} from "node:fs";
import {resolve} from "node:path";
import {createHash} from "node:crypto";
import {sharePage} from "../tools/whistle-share.mjs";
import worker from "../cloudflare/tin-whistle.mjs";

const base="https://frankensim.org/tin-whistle/";
async function inspect(html,read){
  const head=html.split("</head>")[0];
  function one(regex){
    const hits=Array.from(head.matchAll(regex));
    assert.equal(hits.length,1,String(regex));
    return hits[0][1];
  }
  const meta=name=>one(new RegExp('<meta '+(name.startsWith("og:")?"property":"name")+
    '="'+name+'" content="([^"]+)">',"g"));
  assert.equal(one(/<link rel="canonical" href="([^"]+)">/g),base);
  assert.equal(meta("og:url"),base);
  assert.equal(meta("og:type"),"website");
  assert.equal(meta("og:site_name"),"FrankenSim");
  assert.match(meta("og:title"),/Tin Whistle/);
  assert.match(meta("description"),/Maid on the Green/);
  assert.equal(meta("og:description"),meta("description"));
  assert.equal(meta("twitter:description"),meta("description"));
  assert.equal(meta("twitter:title"),meta("og:title"));
  assert.equal(meta("twitter:card"),"summary_large_image");
  assert.equal(meta("og:image:type"),"image/png");
  assert.equal(meta("og:image:width"),"1200");
  assert.equal(meta("og:image:height"),"630");
  for(const [tag,name,height] of [["og","opengraph",630],["twitter","twitter",600]]){
    const src=meta(tag+":image");
    assert.match(meta(tag+":image:alt"),/brass whistle/);
    assert.ok(src.startsWith(base+"share/"+name+"-"));
    const png=await read(src.slice(base.length));
    const hash=createHash("sha256").update(png).digest("hex");
    assert.equal(src,base+"share/"+name+"-"+hash.slice(0,16)+".png");
    assert.equal(png.readUInt32BE(16),1200);
    assert.equal(png.readUInt32BE(20),height);
    assert.ok(png.equals(readFileSync(new URL("../tin-whistle-share/"+name+".png",import.meta.url))));
  }
}

test("raw whistle HTML exposes a single canonical and two content-addressed cards",async()=>{
  const page=readFileSync(new URL("../air-study.html",import.meta.url),"utf8");
  const emitted=new Map();
  const result=sharePage(page,(path,data)=>emitted.set(path,data));
  assert.equal(emitted.size,2);
  assert.equal(result.split("</head>")[1],page.split("</head>")[1]);
  await inspect(result,path=>emitted.get(path));
  assert.throws(()=>sharePage(result,()=>assert.fail("duplicate emission")),/head/);
});

const site=process.env.WHISTLE_SITE;
test("the bare alias preserves flag, bar and campaign parameters",async()=>{
  assert.equal((await worker.fetch(new Request("https://elsewhere.invalid/tin-whistle"))).status,404);
  for(const query of ["","?gold","?breath=26","?gold&utm_source=a%2Fb&x=1&x=2"]){
    const request=new Request(base.slice(0,-1)+query);
    const response=await worker.fetch(request);
    assert.equal(response.status,307);
    assert.equal(response.headers.get("location"),base+query);
    if(site===base){
      const live=await fetch(request,{redirect:"manual",signal:AbortSignal.timeout(15000),
        headers:{"User-Agent":"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"}});
      assert.equal(live.status,307);
      assert.equal(live.headers.get("location"),base+query);
    }
  }
});

if(site===base)test("lookalike paths keep the current site's missing-page response",async()=>{
  async function missing(path){
    const response=await fetch(new URL(path,base),{redirect:"error",signal:AbortSignal.timeout(15000),
      headers:{"User-Agent":"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"}});
    assert.equal(response.status,404);
    return createHash("sha256").update(await response.text()).digest("hex");
  }
  assert.equal(await missing("/tin-whistle-missing-route/check"),await missing("/missing-route/check"));
});

if(site)test("standalone visualization serves the actual HTML and both reviewed PNGs",async()=>{
  async function read(path){
    if(!site.startsWith("https:"))return readFileSync(resolve(site,path||"index.html"));
    const response=await fetch(new URL(path,site),{redirect:"error",signal:AbortSignal.timeout(30000),
      headers:{"User-Agent":"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"}});
    assert.equal(response.status,200);
    assert.equal(response.headers.get("content-type")?.split(";")[0],path?"image/png":"text/html");
    return Buffer.from(await response.arrayBuffer());
  }
  const html=(await read("")).toString();
  assert.match(html,/src="\.\/assets\/air-study-[\w-]+\.js"/);
  await inspect(html,read);
});
