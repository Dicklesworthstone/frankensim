import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {existsSync,mkdtempSync,readFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import worker,{shareTags} from "../cloudflare/studios.mjs";
import drumKit from "../cloudflare/drum-kit.mjs";
import trombone from "../cloudflare/trombone.mjs";
import cello from "../cloudflare/cello.mjs";
import violin from "../cloudflare/violin.mjs";
import {build} from "../tools/studios-build.mjs";

const site="https://frankensim.org";
const seen=[];
const bind=name=>({fetch:async request=>{seen.push([name,new URL(request.url).pathname]);return new Response(name);}});
const env={SITE:bind("site"),EXPLORER:bind("explorer"),ASSETS:bind("assets")};
const get=path=>worker.fetch(new Request(site+path),env);

test("the trombone forwards Explorer documents and keeps the selected study",async()=>{
  const open=path=>trombone.fetch(new Request(site+path),env);
  const query="?play=1&view=slide";
  for(const suffix of ["","/","/index.html"]){
    const response=await open("/instrument-tests/trombone"+suffix+query);
    assert.equal(response.status,307);
    assert.equal(response.headers.get("location"),site+"/trombone/"+query);
  }
  for(const [path,owner] of [["/trombone/","assets"],["/trombone/part.bin","assets"],
    ["/trombones","site"],["/instrument-tests/trombones","explorer"],["/instrument-tests/trombone/part.bin","explorer"]])
    assert.equal(await (await open(path)).text(),owner);
});

test("the drum kit owns its directory and redirects only old page URLs",async()=>{
  const kit=path=>drumKit.fetch(new Request(site+path),env);
  for(const page of ["/drum-kit","/instrument-tests/drum-kit","/instrument-tests/drum-kit/","/instrument-tests/drum-kit/index.html"]){
    const response=await kit(page+"?play&embed");
    assert.equal(response.status,307);
    assert.equal(response.headers.get("location"),site+"/drum-kit/?play&embed");
  }
  for(const [path,owner] of [["/drum-kit/","assets"],["/drum-kit/live/kit/worker.js","assets"],
    ["/drum-kits","site"],["/instrument-tests/drum-kit/assets/old.js","explorer"],["/instrument-tests/drum-kits","explorer"]])
    assert.equal(await (await kit(path)).text(),owner);
  assert.equal((await drumKit.fetch(new Request("https://example.com/drum-kit/"),env)).status,404);
});

test("the cello keeps its playable page and its gold studio apart from older recitals",async()=>{
  const held={fetch:async request=>/old\.bin$/.test(request.url) ? new Response("",{status:404}) : new Response("assets")};
  const at=path=>cello.fetch(new Request(site+path),{ASSETS:held,STUDIOS:bind("studios")});
  for(const page of ["/cello/gold","/cello/play"]){
    const response=await at(page+"?gold=1");
    assert.equal(response.status,308);
    assert.equal(response.headers.get("location"),site+page+"/?gold=1");
  }
  for(const [path,owner] of [["/cello/gold/?gold=1","assets"],["/cello/gold/assets/gone.bin","assets"],
    ["/cello/play/","assets"],["/cello/assets/pressure-gold-studio.bin","assets"],
    ["/cello/assets/pressure-old.bin","studios"],["/cello/golden/","studios"]])
    assert.equal(await (await at(path)).text(),owner);
});

test("the violin's page reads its takes, cards and listening room where they were published",async()=>{
  const at=path=>violin.fetch(new Request(site+path),{STUDIOS:{fetch:request=>worker.fetch(request,env)}});
  for(const [path,owner,file] of [
    ["/violin/assets/0123.bin","explorer","/instrument-tests/violin/assets/0123.bin"],
    ["/violin/listening/","explorer","/instrument-tests/violin/listening/"],
    ["/violin/twitter-image-0123456789ab.png","assets","/violin/twitter-image-0123456789ab.png"]]){
    assert.equal(await (await at(path)).text(),owner);
    assert.deepEqual(seen.at(-1),[owner,file]);
  }
});

test("every old studio page opens the instrument's own address and keeps its query",async()=>{
  for(const name of ["violin","oboe","cello","flute","organ","harpsichord","tin-whistle","classical-guitar"])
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

test("a recording stored in parts reads as one seekable file",async()=>{
  // Cloudflare's stream of a declared length. The count is checked below instead.
  globalThis.FixedLengthStream??=class{constructor(){return new TransformStream();}};
  const bytes=Uint8Array.from({length:5000},(_,i)=>(i*i+7*i)%251);
  const files=new Map(),names=[];
  for(const [from,to] of [[0,2048],[2048,4096],[4096,5000]]){
    const part=bytes.subarray(from,to),sha=createHash("sha256").update(part).digest("hex");
    files.set(`/instrument-tests/violin/assets/${sha}.bin`,part);names.push([sha,part.length]);
  }
  const store={...env,EXPLORER:{fetch:async request=>{
    const part=files.get(new URL(request.url).pathname);
    // Uneven chunks, so a cut can fall inside one or between two.
    return part?new Response(new ReadableStream({start(out){
      for(let i=0;i<part.length;i+=300)out.enqueue(part.slice(i,i+300));
      out.close();
    }})):new Response(null,{status:404});
  }}};
  const ask=(list,range,method="GET")=>worker.fetch(new Request(`${site}/violin/assets/joined/${list}`,
    {method,headers:range?{range}:{}}),store);
  const whole=names.map(([sha,n])=>`${sha}-0-${n}`).join()+".flac";
  for(const [range,from,to] of [[undefined,0,5000],["bytes=0-",0,5000],["bytes=0-41",0,42],["bytes=2047-2048",2047,2049],
    ["bytes=300-599",300,600],["bytes=1000-4500",1000,4501],["bytes=4999-9999",4999,5000],["bytes=-10",4990,5000]]){
    const response=await ask(whole,range);
    assert.equal(response.status,range?206:200,range);
    assert.equal(response.headers.get("content-type"),"audio/flac");
    if(range)assert.equal(response.headers.get("content-range"),`bytes ${from}-${to-1}/5000`);
    assert.deepEqual(new Uint8Array(await response.arrayBuffer()),bytes.slice(from,to),range);
  }
  // The container for WebKit leaves the head of the first part out.
  const [[a,n],...rest]=names;
  const tail=await ask([`${a}-90-${n}`,...rest.map(([sha,m])=>`${sha}-0-${m}`)].join()+".mp4","bytes=1950-2000");
  assert.equal(tail.headers.get("content-range"),"bytes 1950-2000/4910");
  assert.deepEqual(new Uint8Array(await tail.arrayBuffer()),bytes.slice(2040,2091));
  const past=await ask(whole,"bytes=5000-");
  assert.equal(past.status,416);
  assert.equal(past.headers.get("content-range"),"bytes */5000");
  assert.equal((await ask(whole,undefined,"HEAD")).headers.get("content-length"),"5000");
  assert.equal((await ask("0".repeat(64)+"-0-9.flac")).status,404);
  assert.equal((await ask(`${a}-9-9.flac`)).status,400);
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
