// The parts of a long record: how they are folded for the line, checked, and
// asked for in the order a visitor needs them. No record here is musical.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
import test from "node:test";
import { arrival, digestOf, fold, gunzip, named, search, supply, unfold } from "../src/arrivingParts.ts";

const settle=async()=>{for(let i=0;i<20;i++)await Promise.resolve();};

test("G0 folding a tide gauge's rows and unfolding them gives back every byte",()=>{
  // Three gauges, 16-bit, read every six minutes: slow tides, one of them wrapping past the end of the range.
  const rows=500, wide=new Uint8Array(rows*3*2), numbers=new DataView(wide.buffer);
  for(let i=0;i<rows;i++)for(let j=0;j<3;j++)
    numbers.setInt16(2*(3*i+j),Math.round(30000*Math.sin(i/79+j)+4000*(j===2 ? 1 : 0))<<16>>16,true);
  const folded=fold(wide,3,true), back=new Uint8Array(wide.length);
  unfold(folded,back,3,true);
  assert.deepEqual(back,wide);
  assert.ok(gzipSync(folded).length<.7*gzipSync(wide).length,"differences by column are shorter on the line");
  const narrow=Uint8Array.from({length:7*40},(_,i)=>i*37), again=new Uint8Array(narrow.length);
  unfold(fold(narrow,7),again,7);
  assert.deepEqual(again,narrow);
});

test("G0 rows that are cut short are refused",()=>{
  assert.throws(()=>fold(new Uint8Array(11),3),/Incomplete rows/);
  assert.throws(()=>unfold(new Uint8Array(6),new Uint8Array(12),3),/Incomplete rows/);
  assert.throws(()=>unfold(new Uint8Array(6),new Uint8Array(6),2,true),/Incomplete rows/);
});

test("G0 a hosted file must be the one that its name promises",async t=>{
  const bytes=gzipSync(Buffer.from("high water 14:32")), sha=createHash("sha256").update(bytes).digest("hex");
  const answers=new Map([["./assets/gauge-"+sha.slice(0,20)+".bin",200],["./assets/gauge-"+"0".repeat(20)+".bin",200]]);
  t.mock.method(globalThis,"fetch",async url=>answers.has(url) ? new Response(bytes) : new Response(null,{status:404}));
  const [right,wrong]=[...answers.keys()];
  assert.equal(Buffer.from(await gunzip(await named(right))).toString(),"high water 14:32");
  await assert.rejects(named(wrong),/Damaged/);
  await assert.rejects(named("./assets/gauge-none.bin"),error=>error.cause===404);
  assert.equal(await digestOf(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length)),sha);
});

test("G4 a damaged copy that the browser kept is fetched once more",async t=>{
  const text=Buffer.from("springs 18:07"), sha=createHash("sha256").update(text).digest("hex").slice(0,20), asked=[];
  t.mock.method(globalThis,"fetch",async(_,{cache})=>{
    asked.push(cache);
    return new Response(cache==="reload" ? text : "spr");
  });
  assert.equal(Buffer.from(await named("./assets/tide-"+sha+".bin")).toString(),text.toString());
  assert.deepEqual(asked,[undefined,"reload"]);
});

test("G4 the opening file is waited for until the line is back, unless it is gone",async t=>{
  t.mock.timers.enable({apis:["setTimeout"]});
  const file=new TextEncoder().encode("tide gauge"), url="./opening-"+(await digestOf(file.buffer)).slice(0,20)+".bin";
  let answer=()=>{throw new TypeError("offline");}, asked=0;
  t.mock.method(globalThis,"fetch",async()=>{asked++;return answer();});
  const heard=[], coming=arrival(url,true,error=>heard.push(error?.message));
  for(const pause of [500,1000,2000,4000,8000,8000]){
    await settle();
    t.mock.timers.tick(pause);
  }
  assert.equal(asked,7);
  assert.deepEqual(heard,Array(6).fill("offline"));
  await settle();
  answer=()=>new Response(file);
  t.mock.timers.tick(8000);
  assert.deepEqual(new Uint8Array(await coming),file);
  // Who will not wait hears of it at once, and nobody waits for a file that is gone.
  answer=()=>{throw new TypeError("offline");};
  await assert.rejects(arrival(url,false,()=>{}),/offline/);
  answer=()=>new Response("",{status:404});
  await assert.rejects(arrival(url,true,()=>{}),error=>error.cause===404);
  const before=asked;
  t.mock.timers.tick(60000);
  await settle();
  assert.equal(asked,before,"and nothing is asked for any more");
});

test("G4 a line that falls silent is given up, a slow one is not",async t=>{
  const text=Buffer.from("low water 20:51"), sha=createHash("sha256").update(text).digest("hex").slice(0,20);
  t.mock.timers.enable({apis:["setTimeout"]});
  let pause=40;
  t.mock.method(globalThis,"fetch",async(_,{signal})=>new Response(new ReadableStream({
    async start(line){
      signal.addEventListener("abort",()=>line.error(signal.reason));
      for(const letter of text){
        await new Promise(done=>setTimeout(done,pause));
        if(signal.aborted)return;
        line.enqueue(Uint8Array.of(letter));
      }
      line.close();
    }})));
  /** Fetch it while the clock is turned by hand, 10 ms at a time. */
  const ask=async()=>{
    let over=false;
    const file=named("./assets/tide-"+sha+".bin",{priority:"low",silence:50}).finally(()=>{over=true;});
    file.catch(()=>{});
    for(let i=0;i<100 && !over;i++){
      await new Promise(done=>setImmediate(done));
      t.mock.timers.tick(10);
    }
    return file;
  };
  // Fifteen letters take longer together than the silence that is allowed.
  assert.equal(Buffer.from(await ask()).toString(),text.toString());
  pause=60;
  await assert.rejects(ask(),{name:"AbortError"});
});

/** A supply whose deliveries the test makes by hand. */
function hand(count,lanes){
  const asked=[], open=new Map(), heard=[];
  const parts=supply(count,(part,urgent,signal)=>new Promise((done,fail)=>{
    asked.push(part);
    signal.addEventListener("abort",()=>{open.delete(part);fail(signal.reason);});
    open.set(part,{done:()=>{open.delete(part);done();},fail:e=>{open.delete(part);fail(e);},urgent});
  }),(part,error)=>heard.push([part,error?.message]),lanes);
  return {parts,asked,open,heard};
}

test("G3 the parts that are needed next come first, few at a time",async()=>{
  const {parts,asked,open}=hand(12,2);
  parts.want(3,9);
  assert.deepEqual(asked,[3,4],"two lanes");
  open.get(3).done();
  await settle();
  assert.deepEqual(asked,[3,4,5]);
  // A visitor who jumps ahead does not wait for what was asked before.
  const wait=parts.late(10);
  assert.ok(asked.includes(10));
  assert.equal(open.get(10).urgent,true);
  open.get(10).done();
  await wait;
  assert.equal(parts.late(10),undefined);
  assert.equal(parts.late(3),undefined);
});

test("G3 dragging through a record asks for little of what it passes",async()=>{
  const {parts,asked,open}=hand(60,2);
  for(let at=0;at<50;at++)parts.want(at,at+6);
  assert.ok(asked.length<=4,"only the first wishes found free lanes");
  while(open.size){[...open.values()][0].done();await settle();}
  assert.deepEqual(asked.slice(-7).sort((a,b)=>a-b),[49,50,51,52,53,54,55],"then the place where the drag ended");
  assert.ok(!asked.includes(30));
});

test("G3 after several jumps only the last place is waited for, and the line is free for it",async t=>{
  t.mock.timers.enable({apis:["setTimeout"]});
  const {parts,asked,open,heard}=hand(60,2), gone=[];
  for(const place of [5,15,25,35,45,54]){
    parts.want(place,place+5);
    gone.push(parts.late(place));
    t.mock.timers.tick(100);
  }
  assert.ok(asked.length<=4,"places that are passed quickly call nothing off: "+asked);
  assert.ok(!asked.includes(54),"others fill the lanes");
  for(const wait of gone.slice(0,-1))await wait;
  // Not one of the others has arrived. A slow line would share itself out.
  t.mock.timers.tick(50);
  assert.deepEqual([...open.keys()],[54,55]);
  await settle();
  assert.deepEqual(heard,[],"what is called off is no failure");
  open.get(54).done();
  await gone.at(-1);
  // Going on from there keeps what is on its way. So does a wish for more.
  parts.want(55,59);
  parts.want(55,99);
  t.mock.timers.tick(500);
  assert.ok(open.has(55) && open.has(56));
  const calm=hand(20,2);
  calm.parts.want(0,19);
  for(let i=0;i<6;i++){calm.open.get(i).done();await settle();}
  calm.parts.want(1,19);
  t.mock.timers.tick(500);
  assert.deepEqual([...calm.open.keys()],[6,7],"music that plays on calls nothing off");
  assert.deepEqual(calm.asked,[0,1,2,3,4,5,6,7],"and asks for nothing twice");
  // Two that wait at the same place: the newest comes first.
  const same=hand(9,1);
  same.parts.late(1);same.parts.late(2);same.parts.late(6);same.parts.late(7);
  same.open.get(1).done();
  await settle();
  assert.deepEqual(same.asked,[1,2,7]);
  // Nobody wants anything any more.
  same.parts.rest();
  assert.equal(same.open.size,0);
  await settle();
  assert.deepEqual(same.asked,[1,2,7]);
  assert.deepEqual(same.heard,[[1,undefined]]);
  // The same part is wanted again at once.
  same.parts.late(2);
  assert.ok(same.open.has(2));
  await settle();
  assert.ok(same.open.has(2));
});

test("G3 past the end a loop goes on from the start",async()=>{
  const {parts,asked,open}=hand(5,5);
  parts.want(3,6);
  assert.deepEqual(asked,[3,4,0,1]);
  for(const part of [...open.values()])part.done();
  await settle();
  parts.want(0,99);
  assert.deepEqual(asked,[3,4,0,1,2],"nothing is asked for twice");
});

test("G4 a broken line is asked again, soon after it is back",async t=>{
  t.mock.timers.enable({apis:["setTimeout"]});
  const {parts,asked,open,heard}=hand(4,1);
  const wait=parts.late(2);
  for(let i=0;i<9;i++){
    open.get(2).fail(Error("offline"));
    await settle();
    assert.equal(open.size,0,"it leaves the line some time");
    t.mock.timers.tick(8000);
    assert.ok(open.has(2),"never more than eight seconds");
  }
  assert.equal(heard.length,9);
  assert.equal(heard[0][1],"offline");
  open.get(2).done();
  await wait;
  // After the recovery a new failure waits half a second again.
  parts.want(3,3);
  open.get(3).fail(Error("offline"));
  await settle();
  t.mock.timers.tick(499);
  assert.equal(open.size,0);
  t.mock.timers.tick(1);
  assert.deepEqual(asked.slice(-1),[3]);
  assert.ok(open.has(3));
});

test("G4 a browser that says the line is back ends the pause",async t=>{
  t.mock.timers.enable({apis:["setTimeout"]});
  const told=[];
  globalThis.addEventListener=(name,act)=>told.push([name,act]);
  t.after(()=>{delete globalThis.addEventListener;});
  const {parts,open}=hand(4,1);
  parts.late(2);
  for(let i=0;i<5;i++){
    open.get(2).fail(Error("offline"));
    await settle();
    assert.equal(open.size,0);
    if(i<4)t.mock.timers.tick(8000);
  }
  assert.deepEqual(told.map(x=>x[0]),["online"]);
  told[0][1]();
  assert.ok(open.has(2));
});

test("G4 parts that fail together cost one pause",async t=>{
  t.mock.timers.enable({apis:["setTimeout"]});
  const {parts,open}=hand(9,2);
  parts.want(0,8);
  parts.late(5);parts.late(6);
  assert.equal(open.size,4);
  for(const pause of [500,1000,2000]){
    for(const part of [...open.values()]){part.fail(Error("offline"));await settle();}
    t.mock.timers.tick(pause-1);
    assert.equal(open.size,0);
    t.mock.timers.tick(1);
    assert.equal(open.size,4);
  }
});

test("G4 a file that is gone is not asked for again and again",async t=>{
  t.mock.timers.enable({apis:["setTimeout"]});
  const {parts,asked,open,heard}=hand(4,1);
  parts.late(2);
  open.get(2).fail(Error("Missing",{cause:404}));
  await settle();
  t.mock.timers.tick(60000);
  assert.deepEqual(asked,[2]);
  assert.equal(heard.length,1);
  parts.late(2);
  assert.deepEqual(asked,[2,2],"but a visitor who asks again gets another try");
  // Nor when others arrive around it.
  const other=hand(12,2);
  other.parts.want(0,11);
  for(let i=0;i<30 && other.open.size;i++){
    const [part,call]=[...other.open][0];
    if(part===1)call.fail(Error("Missing",{cause:404}));
    else call.done();
    await settle();
  }
  assert.deepEqual(other.asked,[0,1,2,3,4,5,6,7,8,9,10,11]);
});

test("G4 who will not wait for a broken line hears of the failure at once",async t=>{
  t.mock.timers.enable({apis:["setTimeout"]});
  const {parts,open}=hand(4,1);
  let patient="waiting";
  parts.late(1).then(()=>{patient="here";});
  open.get(1).fail(Error("offline"));
  await settle();
  // Pressing a button ends the pause after a failure.
  const hasty=parts.late(1,false);
  assert.ok(open.has(1));
  open.get(1).fail(Error("still offline"));
  await assert.rejects(hasty,/still offline/);
  assert.equal(patient,"waiting");
  t.mock.timers.tick(1000);
  open.get(1).done();
  await settle();
  assert.equal(patient,"here");
  // Another part that fails meanwhile is not what this caller waits for.
  const two=hand(9,2), own=two.parts.late(7,false);
  two.parts.late(8);
  two.open.get(8).fail(Error("offline"));
  await settle();
  two.open.get(7).done();
  await own;
});

test("G4 a jump does not serve out the pause of a failure elsewhere",async t=>{
  t.mock.timers.enable({apis:["setTimeout"]});
  const {parts,open}=hand(9,2);
  parts.want(0,1);
  for(const part of [...open.values()])part.fail(Error("offline"));
  await settle();
  parts.want(6,7);
  assert.deepEqual([...open.keys()],[6,7]);
});

test("G3 a search waits for the parts it has to read, and stops when nobody wants it",async()=>{
  const {parts,open}=hand(4,1), high=i=>i===17, late=i=>parts.late(Math.floor(i/5));
  let wanted=true;
  const found=search(2,20,high,late,()=>wanted);
  for(const part of [0,1,2,3]){open.get(part).done();await settle();}
  assert.equal(await found,17);
  assert.equal(await search(2,20,()=>false,late,()=>wanted),20,"the end, if nothing passes");
  const other=hand(4,1), gone=search(2,20,high,i=>other.parts.late(Math.floor(i/5)),()=>wanted);
  wanted=false;
  other.open.get(0).done();
  assert.equal(await gone,undefined);
});
