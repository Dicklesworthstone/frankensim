// A recording that plays in parts on the clock of an audio graph. The clock
// here is turned by hand, and the graph only writes down what would sound.
import assert from "node:assert/strict";
import test from "node:test";
import { reel, tape } from "../src/partSound.ts";

const rate=48000, size=5*rate;
const settle=async()=>{for(let i=0;i<30;i++)await Promise.resolve();};

/** What an AudioContext promises of buffer sources, as far as reel() uses it. */
class Graph {
  currentTime=0;
  sampleRate=rate;
  sources=[];
  gates=[];
  constructor(length){this.length=length;}
  createGain(){
    const set=(...x)=>gate.curve.push(x), gate={curve:[],connected:false,
      connect(){gate.connected=true;},disconnect(){gate.connected=false;},
      gain:{setValueAtTime:(...x)=>set("set",...x),linearRampToValueAtTime:(...x)=>set("ramp",...x),
        setTargetAtTime:(...x)=>set("target",...x),cancelScheduledValues:(...x)=>set("cancel",...x)}};
    this.gates.push(gate);
    return gate;
  }
  createBufferSource(){
    const graph=this, node={playbackRate:{value:1},onended:null,end:Infinity,rung:false,connect(){},disconnect(){},
      start(when,offset,duration){Object.assign(node,{when,offset,duration});node.end=when+duration/node.playbackRate.value;},
      stop(when=graph.currentTime){node.end=Math.min(node.end,when);}};
    this.sources.push(node);
    return node;
  }
  async decodeAudioData(bytes){
    const [part]=new Uint32Array(bytes);
    return {part,sampleRate:rate,length:Math.min(size+1,this.length-part*size)};
  }
  /** Turn the clock on, telling every source that ends on the way. */
  async run(t,seconds){
    for(const goal=this.currentTime+seconds;this.currentTime<goal;){
      this.currentTime=Math.min(goal,this.currentTime+.25);
      for(const node of this.sources)if(!node.rung && node.end<=this.currentTime){node.rung=true;node.onended?.();}
      t.mock.timers.tick(250);
      await settle();
    }
  }
  /** The sample of the recording that this moment plays, counted from the parts. */
  heard(time){
    const node=this.sources.filter(n=>n.when<=time && time<n.end).at(-1);
    return node && node.buffer.part*size+(node.offset+(time-node.when)*node.playbackRate.value)*rate;
  }
}
function studio(t,{length=23*rate,arrive=()=>true}={}){
  t.mock.timers.enable({apis:["setInterval","setTimeout"]});
  const graph=new Graph(length), asked=[], errors=[], calls={ended:0,failed:0}, held=[];
  const sound=tape(length,rate,size,async part=>{
    asked.push(part);
    if(!arrive(part))await new Promise(done=>held.push(done));
    return Uint32Array.of(part).buffer;
  },error=>errors.push(error));
  const start=options=>reel(graph,{},sound,{from:0,reach:()=>10,ended:()=>calls.ended++,failed:()=>calls.failed++,...options});
  return {graph,sound,asked,errors,calls,held,start};
}

test("G0 every sample sounds once, at its place on the clock, across all joins",async t=>{
  const {graph,calls,start}=studio(t), played=start();
  await settle();
  while(graph.currentTime<24){
    await graph.run(t,.5);
    // A listener hears what a loudspeaker's latency ago was computed.
    const time=graph.currentTime-.3, heard=graph.heard(time);
    if(heard!==undefined)assert.equal(Math.round(played.at(time)),Math.round(heard));
  }
  assert.equal(graph.sources.length,5);
  for(const [i,node] of graph.sources.entries()){
    assert.ok(Number.isInteger(node.when*128),"a start between two samples would be interpolated");
    if(i)assert.equal(node.when,graph.sources[i-1].when+5,"no gap and no overlap");
    assert.equal(node.offset,0);
  }
  assert.equal(calls.ended,1);
  assert.equal(calls.failed,0);
  assert.deepEqual(graph.gates[0].curve,[],"nothing touches the level of parts that join");
});

test("G0 a start in the middle, and at a lower speed, keeps the same clock",async t=>{
  const {graph,start}=studio(t);
  for(const [from,speed] of [[7.1234*rate,1],[4.9*rate,.5],[12*rate,.125]]){
    const played=start({from,speed}), before=graph.sources.length;
    await settle();
    const node=graph.sources[before], sounds=node.buffer.part*size+node.offset*rate;
    assert.ok(from-sounds>=0 && from-sounds<=375,"at most a tick early");
    // Whoever chose a place finds it again, also in the first moments.
    for(const time of [0,node.when,node.when+(from-sounds)/rate/speed/2])assert.equal(played.at(time),from);
    await graph.run(t,3);
    for(const back of [0,.4,1.3])
      assert.equal(Math.round(played.at(graph.currentTime-back)),Math.round(graph.heard(graph.currentTime-back)));
    assert.equal(node.playbackRate.value,speed);
    // Two more joins stand on the clock, however slowly it reads the parts.
    for(const [i,next] of graph.sources.slice(before+1).entries()){
      const last=graph.sources[before+i];
      assert.equal(next.when,last.when+last.duration/speed);
    }
    // Cutting into sounding music would click.
    assert.deepEqual(graph.gates.at(-1).curve.map(x=>x[0]),["set","ramp"]);
    played.stop();
    assert.equal(graph.gates.at(-1).curve.at(-1)[0],"target");
    await graph.run(t,.25);
    assert.equal(graph.heard(graph.currentTime),undefined,"silent after stop");
  }
});

test("G3 a loop goes round without a pause, and leaving it stops at the next end",async t=>{
  const {graph,calls,start}=studio(t,{length:12*rate}), played=start({from:9*rate,loop:true});
  await settle();
  await graph.run(t,11);
  const wrap=graph.sources.find((n,i)=>i && n.buffer.part===0);
  assert.equal(wrap.when,graph.sources[graph.sources.indexOf(wrap)-1].when+2,"the last part is two seconds long");
  assert.equal(played.loop,true);
  assert.equal(calls.ended,0);
  assert.equal(Math.round(played.at(wrap.when+.001)),48,"the place of the start holds in the first round only");
  // Parts of the next round stand on the clock already.
  played.loop=false;
  await graph.run(t,12);
  assert.equal(calls.ended,1);
  assert.equal(graph.sources.filter(n=>n.buffer.part===2 && n.rung).length,2,"the first round and the one that was playing");
  const last=graph.sources.filter(n=>n.onended && n.rung).at(-1);
  assert.equal(last.buffer.part,2);
});

test("G3 a loop that is asked for in the last part still goes round",async t=>{
  const {graph,calls,start}=studio(t,{length:12*rate}), played=start({from:10.5*rate});
  await settle();
  await graph.run(t,.5);
  played.loop=true;
  await settle();
  await graph.run(t,3);
  assert.equal(calls.ended,0);
  assert.equal(graph.sources.at(-2).buffer.part,0);
  assert.ok(played.at(graph.currentTime)<3*rate);
});

test("G3 while a part is late the clock of the music stands, then all of it sounds",async t=>{
  let line=false;
  const {graph,held,calls,start}=studio(t,{arrive:part=>part<1 || line}), played=start();
  await settle();
  await graph.run(t,9);
  // The music before the gap ends in the middle of a note. That would click.
  const [gate]=graph.gates, end=graph.sources[0].end;
  assert.deepEqual(gate.curve.map(x=>x.slice(0,3)),[["target",0,end-1/128]]);
  assert.equal(played.at(graph.currentTime),size,"waits before the first sample that is missing");
  assert.ok(Math.abs(played.dry(graph.currentTime)-(9-graph.sources[0].end))<1e-9);
  line=true;
  held.forEach(done=>done());
  await settle();
  await graph.run(t,1);
  assert.equal(played.dry(graph.currentTime),0);
  const next=graph.sources[1];
  assert.ok(next.when>9 && next.when<9.3);
  assert.equal(next.offset,0,"nothing is skipped");
  assert.deepEqual(gate.curve.slice(1),[["set",0,next.when],["ramp",1,next.when+1/128]]);
  assert.equal(Math.round(played.at(9.5)),Math.round(graph.heard(9.5)));
  await graph.run(t,30);
  assert.equal(calls.ended,1);
});

test("G3 a part that comes just in time joins without a mark",async t=>{
  let line=false;
  const {graph,held,start}=studio(t,{arrive:part=>part<1 || line}), played=start();
  await settle();
  const [first]=graph.sources;
  while(graph.currentTime<first.end-.3)await graph.run(t,.05);
  assert.deepEqual(graph.gates[0].curve.map(x=>x[0]),["target"]);
  line=true;
  held.forEach(done=>done());
  await settle();
  assert.equal(graph.sources[1].when,first.end);
  assert.deepEqual(graph.gates[0].curve.slice(1),[["cancel",first.end-1/128]]);
  await graph.run(t,1);
  assert.equal(Math.round(played.at(graph.currentTime)),Math.round(graph.heard(graph.currentTime)));
});

test("G3 only what comes next is fetched, and nothing after another choice",async t=>{
  const {graph,sound,asked,start}=studio(t,{length:60*rate});
  sound.cue(31*rate);
  await settle();
  assert.deepEqual(asked,[6,7]);
  assert.equal(sound.late(31*rate),undefined);
  assert.ok(sound.late(39.5*rate),"the next two seconds belong to it");
  await settle();
  const played=start({from:31*rate});
  await settle();
  await graph.run(t,1);
  assert.ok(!asked.includes(11) && !asked.includes(0),"ten seconds ahead of the last join");
  played.stop();
  sound.rest();
  const before=asked.length;
  await graph.run(t,20);
  assert.equal(asked.length,before);
  // Near the end nothing wraps round to the start.
  start({from:57*rate,reach:()=>60});
  await settle();
  await graph.run(t,1);
  assert.ok(!asked.includes(0));
});

test("G4 sound that cannot be read is said once, and the next press tries again",async t=>{
  const {graph,calls,start}=studio(t), decode=graph.decodeAudioData;
  graph.decodeAudioData=async()=>{throw Error("not audio");};
  start();
  await settle();
  await graph.run(t,2);
  assert.equal(calls.failed,1);
  graph.decodeAudioData=async()=>({sampleRate:44100,length:size+1});
  start();
  await settle();
  assert.equal(calls.failed,2,"another rate would put every sample at another time");
  graph.decodeAudioData=decode;
  start();
  await settle();
  await graph.run(t,1);
  assert.equal(calls.failed,2);
  assert.ok(graph.heard(graph.currentTime)>0);
});

test("G4 a part that cannot be read later ends all sound with the message",async t=>{
  const {graph,calls,start}=studio(t), decode=graph.decodeAudioData;
  const played=start();
  await settle();
  graph.decodeAudioData=async()=>{throw Error("not audio");};
  await graph.run(t,3);
  assert.equal(calls.failed,1);
  assert.equal(graph.heard(graph.currentTime+.1),undefined,"a second press must not sound over it");
  played.stop();
  graph.decodeAudioData=decode;
  assert.equal(calls.failed,1);
});

test("G3 another recording of the same performance takes over at the very sample",async t=>{
  const {graph,sound,calls,start}=studio(t), first=start({from:3.1*rate});
  await settle();
  await graph.run(t,1);
  const old=graph.sources.length, other=tape(sound.length,rate,size,async part=>Uint32Array.of(part).buffer,()=>{});
  await other.part(graph,0);
  const now=graph.currentTime, second=first.pass({},other);
  // What a loudspeaker's latency ago was computed still comes from the old one.
  assert.equal(second.at(now-.2),first.at(now-.2));
  await settle();
  const next=graph.sources[old], [before,after]=graph.gates;
  assert.ok(next.when>now && next.when<now+.07);
  assert.ok(Number.isInteger(next.when*128));
  assert.equal((next.offset*rate),first.at(next.when),"no sample is left out or heard twice");
  for(const time of [now-.2,now,next.when-.001,next.when,next.when+.3])
    assert.equal(Math.round(second.at(time)),Math.round((graph.sources[0].offset+time-graph.sources[0].when)*rate));
  // The old one closes as the new one opens, at the same moment.
  assert.deepEqual(before.curve.at(-1).slice(0,3),["target",0,next.when]);
  assert.deepEqual(after.curve[0],["set",0,next.when]);
  assert.ok(graph.sources[0].end>next.when && graph.sources[0].end<next.when+.02);
  await graph.run(t,25);
  assert.deepEqual(calls,{ended:1,failed:0});
  assert.equal(Math.round(second.at(graph.currentTime)),sound.length);
});

test("G4 a part that somebody withdraws is asked for again",async t=>{
  let line=false;
  const {graph,sound,calls,held,start}=studio(t,{arrive:part=>part===0 || line});
  start();
  await settle();
  await graph.run(t,2);
  // Another choice on the page cleared the queue, and the music goes on.
  sound.rest();
  await settle();
  assert.equal(calls.failed,0);
  assert.equal(graph.sources.length,1);
  line=true;
  for(const done of held.splice(0))done();
  await graph.run(t,2);
  assert.deepEqual(graph.sources.map(node=>node.buffer.part),[0,1,2]);
  assert.deepEqual(calls,{ended:0,failed:0});
});

test("G3 a loop that is left while its start is on the way ends there",async t=>{
  let line=false;
  const {graph,calls,start}=studio(t,{length:12*rate,arrive:part=>part===2 || line});
  const played=start({from:11*rate,loop:true});
  await settle();
  await graph.run(t,3);
  assert.ok(played.dry(graph.currentTime)>1);
  assert.equal(calls.ended,0);
  played.loop=false;
  assert.equal(calls.ended,1);
  line=true;
  await graph.run(t,2);
  assert.equal(graph.sources.length,1);
});

test("G4 a stop while the first part is on its way starts nothing",async t=>{
  let line=false;
  const {graph,held,calls,start}=studio(t,{arrive:()=>line}), played=start({from:7*rate});
  await settle();
  played.stop();
  played.stop();
  line=true;
  held.forEach(done=>done());
  await settle();
  await graph.run(t,3);
  assert.equal(graph.sources.length,0);
  assert.equal(graph.gates[0].connected,false);
  assert.deepEqual(calls,{ended:0,failed:0});
});

test("G0 parts that begin between two ticks are refused",()=>{
  assert.throws(()=>tape(10*rate,rate,5*rate+1,async()=>new ArrayBuffer(0),()=>{}),/ticks/);
});
