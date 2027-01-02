import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import worker from "../cloudflare/viola.mjs";

const root="https://frankensim.org";
const bytes=Uint8Array.from({length:256},(_,i)=>i);
const hash=createHash("sha256").update(bytes).digest("hex");
const path="/viola/wood-ear0-"+hash+".mp3";
const asset={ASSETS:{fetch:async request=>{
  assert.equal(request.headers.has("Range"),false);
  return new Response(bytes);
}}};
const read=(file,options)=>worker.fetch(new Request(root+file,options),asset);

test("directory and Explorer links keep the query and stay in the viola studio",async()=>{
  for(const src of ["/viola","/instrument-tests/viola","/instrument-tests/viola/"]){
    const result=await read(src+"?bar=5");
    assert.equal(result.status,308);
    assert.equal(result.headers.get("location"),root+"/viola/?bar=5");
  }
  assert.equal((await read("/violas/")).status,404);
  for(const src of ["/viola/play","/viola/viola-play","/viola/viola-play.html"]){
    const result=await read(src+"?midi");
    assert.equal(result.status,308);
    assert.equal(result.headers.get("location"),root+"/viola/play/?midi");
  }
});

test("a last-minute seek works even when the static host returns the entire performance",async()=>{
  const end=await read(path,{headers:{Range:"bytes=-3"}});
  assert.equal(end.status,206);
  assert.equal(end.headers.get("content-range"),"bytes 253-255/256");
  assert.equal(end.headers.get("content-type"),"audio/mpeg");
  assert.deepEqual([...new Uint8Array(await end.arrayBuffer())],[253,254,255]);
  assert.equal((await read(path,{headers:{Range:"bytes=256-"}})).status,416);
  assert.equal((await read(path.replace(hash,"0".repeat(64)))).status,409);
});
