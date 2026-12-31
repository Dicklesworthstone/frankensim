// The performance's clock on a sound device that never starts, at the end of the music and after a long pause; files that share a slow line; the
// foot that lets go. Bundled in memory: nothing is written, nothing sounds.
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {dirname,resolve} from "node:path";
import {fileURLToPath} from "node:url";
import {rolldown} from "rolldown";

const at=name=>JSON.stringify(fileURLToPath(new URL(`../src/drums/${name}.ts`,import.meta.url)));
const bundle=await rolldown({input:"entry",logLevel:"silent",
  transform:{define:{"import.meta.env.BASE_URL":'"/"',"import.meta.env.VITE_LIVE_VERSION":'""'}},plugins:[{name:"entry",
  resolveId:(id,from)=>id==="entry"?id:id.endsWith("?raw")?resolve(dirname(from),id):null,
  load:id=>id.endsWith("?raw")?"export default "+JSON.stringify(readFileSync(id.slice(0,-4),"utf8")):id==="entry"?`export {Transport} from ${at("transport")};export {watched} from ${at("trace")};export {bearing} from ${at("sticks")};`:null}]});
const {output:[{code}]}=await bundle.generate({format:"esm"});
globalThis.window=globalThis;

/** A device whose clock runs only when it is told to. */
const devices=[];
class Device{
  state="suspended";currentTime=0;woken=0;started=[];destination={};
  constructor(){devices.push(this);}
  answers=()=>new Promise(()=>{});
  resume(){++this.woken;return this.answers();}
  suspend(){this.state="suspended";this.onstatechange?.();return Promise.resolve();}
  close(){this.state="closed";this.onstatechange?.();return Promise.resolve();}
  createGain(){return {context:this,gain:{value:1,setTargetAtTime(){}},connect(){},disconnect(){}};}
  createBufferSource(){const s={connect(){},start:(when,from)=>{this.started.push(from);},stop(){}};return s;}
}
globalThis.AudioContext=Device;
const {Transport,watched,bearing}=await import("data:text/javascript;base64,"+Buffer.from(code).toString("base64"));
const end=48000*60;
const seated=()=>{
  const said=[],t=new Transport({meta:{samples:end}},new Map([["snare",{}],["kick",{}]]),0,()=>{},e=>said.push(e.message));
  return {t,said};
};
const settled=()=>new Promise(done=>setImmediate(done));

test("a sound device that never starts is given up after ten looks, and the next Play opens another",async c=>{
  c.mock.timers.enable({apis:["setInterval","setTimeout"]});
  const {t,said}=seated();t.seek(96000);t.hush("kick",true);t.play();
  const first=devices.at(-1);
  c.mock.timers.tick(9500);await settled();
  assert.equal(t.playing,true);assert.deepEqual(said,[]);
  c.mock.timers.tick(1000);await settled();
  assert.equal(t.playing,false);assert.equal(first.state,"closed");
  assert.match(said[0],/does not start.*Play/);assert.equal(said.length,1);
  assert.equal(t.position(),96000);
  const count=devices.length;
  t.play();
  const second=devices.at(-1);
  assert.equal(devices.length,count+1);assert.deepEqual(second.started,[2,2]);
  // This one takes its time, and is not given up.
  c.mock.timers.tick(7000);second.state="running";c.mock.timers.tick(20000);await settled();
  assert.equal(t.playing,true);assert.equal(said.length,1);
  t.pause();
});

test("drawn to its end while it plays, the music has ended and does not begin again",c=>{
  c.mock.timers.enable({apis:["setInterval","setTimeout"]});
  const {t}=seated();t.play();
  const device=devices.at(-1),before=device.started.length;
  t.seek(end-1);
  assert.equal(t.playing,false);assert.equal(t.position(),end-1);assert.equal(device.started.length,before);
  t.play();assert.equal(device.started.at(-1),0); // Play itself starts over
  t.seek(48000);assert.equal(t.playing,true);assert.equal(device.started.at(-1),1);
  t.setLoop({from:end-96000,to:end});t.seek(end-1);
  assert.equal(t.playing,true); // a loop that reaches the end goes round
  t.pause();
});

test("half a minute after a pause the device sleeps, and Play wakes it",c=>{
  c.mock.timers.enable({apis:["setInterval","setTimeout"]});
  const {t,said}=seated();t.play();
  const device=devices.at(-1);device.state="running";
  c.mock.timers.tick(60000);assert.equal(device.state,"running");
  t.pause();c.mock.timers.tick(29000);assert.equal(device.state,"running");
  c.mock.timers.tick(2000);assert.equal(device.state,"suspended");
  const woken=device.woken;t.play();
  assert.equal(device.woken,woken+1);assert.equal(t.playing,true);assert.deepEqual(said,[]);
  t.pause();
});

test("a file that waits its turn on a slow line lives as long as any other arrives, and none waits for ever",async c=>{
  c.mock.timers.enable({apis:["setTimeout"]});
  let clock=0;const real=performance.now;performance.now=()=>clock;
  const pass=async ms=>{for(let i=0;i<ms/1000;i++){clock+=1000;c.mock.timers.tick(1000);await settled();}};
  const ended={};let feed;
  globalThis.fetch=(url,{signal})=>new Promise((answer,refuse)=>{
    signal.addEventListener("abort",()=>{ended[url]=clock;refuse(Error("aborted"));});
    if(url==="music")answer(new Response(new ReadableStream({start(to){feed=to;}})));
  });
  try{
    const music=await watched("music"),reader=music.body.getReader(),waiting=watched("motion").catch(e=>e);
    for(let i=0;i<5;i++){await pass(15000);feed.enqueue(new Uint8Array(8));await reader.read();}
    assert.deepEqual(ended,{});
    await pass(19000);assert.deepEqual(ended,{});
    await pass(2000);assert.match((await waiting).message,/aborted/);
    assert.ok(ended.motion-75000>=20000&&ended.motion-75000<=21000);assert.ok("music" in ended);
  }finally{performance.now=real;}
});

test("an opened hi-hat's foot presses nothing: the score counts its force upwards",()=>{
  const take={meta:{forces:[{piece:"hihat",t:1,n:-60,ramp:.02},{piece:"bongo-macho",t:1.5,n:-5,ramp:.01},{piece:"hihat",t:2,n:12,ramp:.02}]}};
  assert.equal(bearing(take,"hihat",.5),0);
  assert.equal(bearing(take,"hihat",1.5),60);
  assert.ok(Math.abs(bearing(take,"hihat",2.01)-24)<1e-9); // half way from -60 to 12
  assert.equal(bearing(take,"hihat",2.5),0);
  assert.equal(bearing(take,"bongo-macho",2.5),5);
});
