// ORGAN_SITE can be a staged organ directory or https://frankensim.org/organ/
import assert from "node:assert/strict";
import {test} from "node:test";
import {readFileSync} from "node:fs";
import {resolve} from "node:path";
import {createHash} from "node:crypto";
import worker from "../cloudflare/organ.mjs";

const base="https://frankensim.org/organ/";
test("The bare organ URL keeps the performance selection and leaves adjacent routes alone",()=>{
  const request=new Request("https://frankensim.org/organ?gold=1&bar=3");
  const result=worker.fetch(request,{});
  assert.equal(result.status,308);
  assert.equal(result.headers.get("location"),base+"?gold=1&bar=3");
  const env={ASSETS:{fetch:()=>"organ"},SITE:{fetch:()=>"site"}};
  assert.equal(worker.fetch(new Request(base+"?gold=1"),env),"organ");
  assert.equal(worker.fetch(new Request(base+"share/cover.png"),env),"organ");
  assert.equal(worker.fetch(new Request("https://frankensim.org/organization"),env),"site");
});

const site=process.env.ORGAN_SITE;
test("The initial player HTML advertises both reviewed, fingerprinted cards",{skip:!site},async()=>{
  async function read(file,type){
    if(site!==base)return readFileSync(resolve(site,file||"index.html"));
    const response=await fetch(base+file,{redirect:"error",signal:AbortSignal.timeout(20000),
      headers:{"User-Agent":"frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"}});
    assert.equal(response.status,200);
    assert.equal(response.headers.get("content-type")?.split(";")[0],type);
    return Buffer.from(await response.arrayBuffer());
  }
  const head=(await read("","text/html")).toString().split("</head>")[0];
  assert.ok(head.includes('<link rel="canonical" href="'+base+'">'));
  const meta=name=>{
    const field=name.startsWith("og:")?"property":"name";
    const tags=[...head.matchAll(new RegExp('<meta '+field+'="'+name+'" content="([^"]+)">',"g"))];
    assert.equal(tags.length,1,name);
    return tags[0][1];
  };
  assert.equal(meta("og:url"),base);
  assert.equal(meta("og:image:type"),"image/png");
  assert.equal(meta("og:image:width"),"1200");
  assert.equal(meta("og:image:height"),"630");
  assert.equal(meta("twitter:card"),"summary_large_image");
  for(const [tag,name,height] of [["og","opengraph-image",630],["twitter","twitter-image",600]]){
    assert.match(meta(tag+":title"),/Pipe Organ.*BWV 525/);
    assert.match(meta(tag+":image:alt"),/pipe organ/);
    const expected=readFileSync(new URL("../share/organ/"+name+".png",import.meta.url));
    const digest=createHash("sha256").update(expected).digest("hex").slice(0,16);
    const file="share/"+name+"-"+digest+".png";
    assert.equal(meta(tag+":image"),base+file);
    const png=await read(file,"image/png");
    assert.equal(png.readUInt32BE(16),1200);
    assert.equal(png.readUInt32BE(20),height);
    assert.ok(png.equals(expected),name);
  }
});
