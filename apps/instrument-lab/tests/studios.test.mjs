import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {existsSync,mkdtempSync,readFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import worker,{shareTags} from "../cloudflare/studios.mjs";
import {build} from "../tools/studios-build.mjs";

const site="https://frankensim.org";
const seen=[];
const bind=name=>({fetch:async request=>{seen.push([name,new URL(request.url).pathname]);return new Response(name);}});
const env={SITE:bind("site"),EXPLORER:bind("explorer"),ASSETS:bind("assets")};
const get=path=>worker.fetch(new Request(site+path),env);

test("every old studio page opens the instrument's own address and keeps its query",async()=>{
  for(const name of ["violin","oboe","cello","flute","organ","harpsichord","tin-whistle"])
    for(const page of ["/","/?embed","","/index.html?play&embed"]){
      const response=await get(`/instrument-tests/${name}${page}`);
      assert.equal(response.status,307);
      assert.equal(response.headers.get("location"),`${site}/${name}/${page.replace(/^\/?(index\.html)?/,"")}`);
    }
});

test("files at the old address still reach the Explorer, for pages already open",async()=>{
  for(const path of ["/instrument-tests/flute/assets/flute.js","/instrument-tests/violin/listening/","/instrument-tests/organs"]){
    assert.equal(await (await get(path)).text(),"explorer");
    assert.deepEqual(seen.at(-1),["explorer",path]);
  }
});

test("the dedicated address reads the Explorer's files, its own cards, and nothing that only looks alike",async()=>{
  for(const name of ["oboe","flute","harpsichord"])
    assert.equal((await get(`/${name}?gold`)).headers.get("location"),`${site}/${name}/?gold`);
  await get("/cello/assets/cello.js");
  assert.deepEqual(seen.at(-1),["explorer","/instrument-tests/cello/assets/cello.js"]);
  await get("/violin/opengraph-image-0123456789ab.png");
  assert.deepEqual(seen.at(-1),["assets","/violin/opengraph-image-0123456789ab.png"]);
  for(const path of ["/violins","/cello-suite/","/flute/"]){
    await get(path);
    assert.deepEqual(seen.at(-1),["site",path]);
  }
  assert.equal((await worker.fetch(new Request("https://example.com/violin/"),env)).status,404);
});

test("an Explorer redirect inside a studio stays at the dedicated address",async()=>{
  const moved={...env,EXPLORER:{fetch:()=>new Response(null,{status:307,headers:{location:"/instrument-tests/violin/listening/"}})}};
  const response=await worker.fetch(new Request(site+"/violin/listening"),moved);
  assert.equal(response.headers.get("location"),site+"/violin/listening/");
});

test("the violin, oboe and cello each have both cards at their exact sizes",()=>{
  const out=mkdtempSync(join(tmpdir(),"studios-"));
  const cards=build(out);
  assert.deepEqual(Object.keys(cards),["violin","oboe","cello"]);
  for(const [name,card] of Object.entries(cards))
    for(const kind of ["opengraph","twitter"]){
      assert.match(card[kind],new RegExp(`^${kind}-image-[0-9a-f]{12}\\.png$`));
      assert.ok(existsSync(join(out,name,card[kind])));
    }
});

test("a fresh build keeps the first oboe images reachable without advertising them",()=>{
  const out=mkdtempSync(join(tmpdir(),"studios-"));
  const {oboe}=build(out,["oboe"]);
  for(const [kind,hash] of [["opengraph","b0953e37e40c"],["twitter","f0cefcca26c2"]]){
    const previous=`${kind}-image-${hash}.png`;
    const png=readFileSync(join(out,"oboe",previous));
    assert.equal(createHash("sha256").update(png).digest("hex").slice(0,12),hash);
    assert.notEqual(oboe[kind],previous);
  }
});

test("share tags name the dedicated address and escape the card's text",()=>{
  assert.equal(shareTags("oboe"),`<link rel="canonical" href="${site}/oboe/">`);
  const tags=shareTags("oboe",{title:'A "reed" & bore',description:"d",imageAlt:"a",opengraph:"opengraph-image-1.png",twitter:"twitter-image-2.png"});
  assert.ok(tags.includes(`property="og:image" content="${site}/oboe/opengraph-image-1.png"`));
  assert.ok(tags.includes(`name="twitter:image" content="${site}/oboe/twitter-image-2.png"`));
  assert.ok(tags.includes("A &quot;reed&quot; &amp; bore"));
});

test("the playable oboe is read from its own page and shares the recital's images",async()=>{
  await get("/oboe/oboe-live");
  assert.ok(seen.some(([from,path])=>from==="explorer" && path==="/instrument-tests/oboe/oboe-live"));
  const {oboe}=build(mkdtempSync(join(tmpdir(),"studios-")),["oboe"]);
  assert.notEqual(oboe.live.title,oboe.title);
  const tags=shareTags("oboe",{...oboe,...oboe.live},"oboe-live");
  assert.ok(tags.includes(`<link rel="canonical" href="${site}/oboe/oboe-live">`));
  assert.ok(tags.includes(`property="og:url" content="${site}/oboe/oboe-live"`));
  assert.ok(tags.includes(`property="og:title" content="${oboe.live.title}"`));
  assert.ok(tags.includes(`property="og:image" content="${site}/oboe/${oboe.opengraph}"`));
});
