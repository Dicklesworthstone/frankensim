// node tests/whistle-replay.mjs SOLVES WEB_LIBRARY
// Exercise precisely the worker's decoder, including the last partial page.
// Walk backwards so a missed restore cannot pass by natural continuation.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {resolve} from "node:path";
import {gunzipSync} from "node:zlib";
import {readBound} from "../src/tin-whistle/studyArchive.ts";
import {instrument} from "../src/tin-whistle/take.ts";
import {poseWidth} from "../src/windBoundary.ts";
import {resume} from "../src/tin-whistle/checkpoint.ts";
import {rollExperiment} from "../src/tin-whistle/rollExperiment.ts";
import {rehearse,reply,arrivals} from "../src/tin-whistle/rehearsal.ts";

// Check the period readout against an independent Fourier peak from
// the held microphone pressure. No expected frequency enters a solve.
function peak(mic){
  let best=0,frequency=0;
  for(let hz=500;hz<=2400;hz+=5){
    let x=0,y=0;
    for(let i=0;i<9600;i++){
      const angle=i*(2*Math.PI*hz/48000),p=mic[48000+i];
      x+=p*Math.cos(angle);y+=p*Math.sin(angle);
    }
    const energy=x*x+y*y;
    if(energy>best){best=energy;frequency=hz;}
  }
  return frequency;
}

const [solves,library]=process.argv.slice(2);
const read=file=>readFileSync(resolve(library,file));
const hash=b=>createHash("sha256").update(b).digest("hex");
const records=JSON.parse(read("library.json"));
assert.equal(Object.keys(records).length,8);
import {microscopePage} from "../src/tin-whistle/microscope.ts";
let pages=0,frames=0;
async function unpack(file,binding){
  const bytes=gunzipSync(read(file.path),{maxOutputLength:file.length});
  return readBound(file,binding,Uint8Array.from(bytes).buffer);
}
for(const [key,b] of Object.entries(records)){
  const original=f=>readFileSync(resolve(solves,key,f));
  const wasm=await WebAssembly.compile(await unpack(b.wasm,b.source.solver));
  const voice=instrument(wasm,b.near,"breath");
  const observer=await WebAssembly.compile(await unpack(b.observer,b.source.solver));
  const seats=b.room?[4,10,16].map(ray=>original("ray"+ray)):[];
  const mic=original("direct"),commands=original("commands.json");
  assert.equal(hash(commands),b.source.commands);
  const steps=JSON.parse(commands);
  assert.equal(steps.length,b.n);
  assert.equal(b.pages.length,Math.ceil(b.n/375));
  assert.equal(hash(mic),b.source.pcm);
  if(b.room){
    // G3 · read the achieved apertures independently of the six command
    // bits. A rapid ornament must still leave room for the written note.
    const apertures=original("frames");
    assert.equal(b.notes.length,367);
    const draws=b.events[0];
    assert.equal(draws.length,26,"Two preparatory breaths and twenty-four catches");
    for(const bar of [9,17,33,37,41,45,57]){
      const [first,answer]=b.notes.filter(n=>n.bar===bar);
      assert.deepEqual([first.name,answer.name],["G6","G6"]);
      assert.ok(draws.some(j=>j>=16*first.end&&j<16*answer.start),key+" draw in bar "+bar);
    }
    const at=(bar,beat)=>b.notes.find(n=>n.bar===bar&&n.beat===beat);
    const sounding=(n,col)=>Array.from({length:22},(_,k)=>apertures.readFloatLE(4*((n.start-8+k)*166+col)));
    const touched=n=>b.events[1].some(j=>j>=16*(n.start-16)&&j<16*(n.start+3));
    for(const bar of [1,5,9,13,22,30,33,37,41,45,54,62]){
      const repeats=[9,33,37,41,45].includes(bar);
      assert.deepEqual([at(bar,3).name,at(bar,4).name],["E6",repeats?"E6":"G5"]);
    }
    for(const bar of [2,6,10,14,23,31,34,38,42,46,55,63]){
      // The downbeat crosses D to B on one breath. A second D to B
      // in the same bar closes the tongue and interrupts the inlet.
      for(const beat of [0,4]){
        const n=at(bar,beat);
        assert.equal(n.name,"B5");
        assert.equal(touched(n),beat===4,key+" tongue in bar "+bar);
        assert.equal(Math.min(...sounding(n,0))===0,beat===4,key+" jet in bar "+bar);
      }
    }
    for(const bar of [12,44]){
      const second=at(bar,2),third=at(bar,3);
      assert.ok(touched(second)&&!touched(third));
      assert.equal(sounding(second,0)[8]===0,bar===44,"Later tongue release in the second strain");
      assert.ok(Math.max(...sounding(second,157))<.1&&Math.max(...sounding(third,157))>.9);
      assert.ok(Math.max(...sounding(third,156))<.1,"The middle finger must stay down for the cut");
    }
    assert.equal(touched(at(21,0)),false,key+" slur into B");
    for(const bar of [26,50,58]){
      const a=at(bar,3);
      assert.equal(a.name,"A6");
      assert.ok(touched(a)&&Math.min(...sounding(a,0))===0,key+" separate A in "+bar);
    }
    for(const bar of [26,58]){
      const pickup=at(bar,5),fork=bar===26;
      assert.equal(pickup.name,fork?"C7":"B6");
      // Inspect the loaded hand after the pickup and before the strike
      // into B. The two holes must exchange roles for the whole interval.
      for(let k=pickup.start+10;k<pickup.start+30;k++){
        const open=h=>apertures.readFloatLE(4*(k*166+h));
        assert.ok(open(fork?157:156)>.9&&open(fork?156:157)<.1,key+" pickup in "+bar);
      }
    }
    for(const note of b.notes){
      let hit=false;
      for(let k=note.start;k<note.end&&!hit;k++){
        let mask=0;
        for(let h=0;h<6;h++)if(apertures.readFloatLE(4*(k*166+152+h))>.5)mask|=1<<h;
        hit=mask===note.mask;
      }
      assert.ok(hit,key+" missed "+note.name+" in bar "+note.bar);
    }
    const trial=(g,second,packets,note)=>rehearse(wasm,observer,b.near,g,second,packets,note);
    const held={bar:0,pressure:560,width:0,closure:100};
    assert.throws(()=>trial({...held,width:21},true),/gesture/);
    assert.throws(()=>trial({...held,pressure:NaN},false),/gesture/);
    assert.throws(()=>trial({...held,articulation:"strike"},true),/gesture/);
    const [soft,firm]=[false,true].map(high=>trial(held,high));
    assert.deepEqual(soft.inputs.subarray(410),firm.inputs.subarray(410));
    const frequencies=[soft,firm].map(t=>{
      const inlet={concert:552.7405395507812,clare:550.8148803710938,cool:552.6810302734375}[b.body];
      assert.equal(t.inputs[397*2],560);
      assert.equal(t.motion[397*16*poseWidth+134],inlet);
      assert.equal(t.rows[397*16*166],inlet);
      const hz=peak(t.mic);
      assert.ok(Math.abs(hz-t.frequencies[397])<6,key+" microphone spectrum");
      return hz;
    });
    assert.ok(frequencies[1]>frequencies[0]*1.8&&frequencies[1]<frequencies[0]*2.1);
    for(const high of [false,true]){
      const t=trial({...held,pressure:260},high);
      assert.ok(t.frequencies[397]>700&&t.frequencies[397]<900,key+" soft counterexample");
    }
    for(const bar of [26,58]){
      const note=reply(b.notes,bar),second=Math.floor(note.start/375);
      const packets=await Promise.all([second-1,second].map(i=>unpack(b.pages[i].state,b.digest)));
      const g={...held,bar,width:20};
      const [a,c]=[false,true].map(edit=>trial(g,edit,packets,note));
      const first=375*(second-1),length=note.end-first,at=a.release-g.width;
      assert.ok(Buffer.from(a.mic.buffer,0,length*512).equals(mic.subarray(first*512,note.end*512)));
      assert.ok(Buffer.from(a.rows.buffer,0,length*16*664).equals(
        Buffer.concat([original("page"+(second-1)),original("page"+second)]).subarray(0,length*16*664)));
      assert.deepEqual(a.mic.subarray(0,at*128),c.mic.subarray(0,at*128));
      assert.deepEqual(arrivals(a,a),[]);
      const marks=arrivals(a,c);
      assert.equal(marks[3].sample,c.mic.findIndex((v,i)=>v!==a.mic[i]));
      // The muscle updates at 4 kHz. The first pressure response waits
      // for its next tick, even when the motor command is already present.
      assert.equal(marks[0].elapsed,bar===26?8:4);
      for(const [j,m] of marks.entries()){
        if(j)assert.ok(m.elapsed>marks[j-1].elapsed);
        const index=(m.sample-a.start)*166+m.col;
        assert.equal(a.detail[index-166],c.detail[index-166]);
        assert.notEqual(a.detail[index],c.detail[index]);
      }
      if(b.body==="concert"){
        const brass=key==="concert";
        const times=bar===26?[8,19,40,brass?78:80]:[4,16,37,brass?78:79];
        assert.deepEqual(marks.map(m=>m.elapsed),times);
      }
      const mid=(a.release-3)*16*poseWidth;
      assert.ok(a.motion[mid+83]>0&&a.motion[mid+86]===0);
      assert.ok(c.motion[mid+83]===0&&c.motion[mid+86]>0);
      assert.ok(c.mic.subarray(at*128).some((x,j)=>x!==a.mic[at*128+j]));
      for(let i=0;i<750;i++){
        assert.equal(c.inputs[i*2],a.inputs[i*2]);
        assert.equal(c.inputs[i*2+1],i>=at&&i<a.release?1:a.inputs[i*2+1]);
        for(let h=152;h<158;h++)assert.equal(c.rows[i*16*166+h],a.rows[i*16*166+h]);
      }
      // The extended closure suppresses the A lead-in. At 10.7 ms
      // the local period already differs. The first answer settles on
      // a forked C, the second on B.
      const early={
        concert:[[1995,2283],[1989,key==="concert"?2261:2265]],
        clare:[[1866,2174],[1908,2160]],
        cool:[[1943,2229],[1950,2206]],
      }[b.body][bar===26?0:1];
      for(const [i,t] of [a,c].entries()){
        const hz=t.frequencies[t.release+4];
        assert.ok(Math.abs(hz-early[i])<3,key+" onset "+bar);
        assert.ok(t.frequencies[t.release+40]>1950,key+" recovered upper register");
      }
      assert.ok(Math.abs(c.frequencies[c.release+40]-a.frequencies[a.release+40])<10,key+" recovery");
      assert.throws(()=>trial(g,true,packets.slice(1),note),/Incomplete/);
      // G3. Isolate the two fingers and the tongue in a running phrase.
      // Verify loaded gap and vent areas, independent of the note labels.
      assert.throws(()=>trial({...g,articulation:"unknown"},true,packets,note),/gesture/);
      for(const articulation of ["tongue","fingers","strike","cut","slur"]){
        const t=trial({...g,articulation},true,packets,note);
        const onset=t.release-(articulation==="tongue"?7:bar===26?24:22);
        const changed=arrivals(a,t);
        const heard=t.mic.findIndex((x,i)=>x!==a.mic[i]);
        assert.ok(heard>=onset*128&&heard<t.release*128);
        assert.equal(changed.find(m=>m.col===164).sample,heard);
        assert.equal(changed.some(m=>m.col===0),articulation!=="tongue");
        assert.deepEqual(t.motion.subarray(0,onset*16*poseWidth),a.motion.subarray(0,onset*16*poseWidth));
        let gap=Infinity,lift=0,tap=1;
        for(let i=0;i<t.fingers.length;i++){
          assert.equal(t.inputs[2*i],a.inputs[2*i]);
          if(Math.abs(i-t.release)>24){
            assert.equal(t.inputs[2*i+1],a.inputs[2*i+1]);
            assert.equal(t.fingers[i],a.fingers[i]);
          }
          if(Math.abs(i-t.release)<24){
            gap=Math.min(gap,t.motion[i*16*poseWidth+83]);
            lift=Math.max(lift,t.rows[i*16*166+157]);
            tap=Math.min(tap,t.rows[i*16*166+156]);
          }
        }
        assert.equal(gap<10,articulation==="tongue");
        assert.equal(lift>.9,articulation==="fingers"||articulation==="cut");
        assert.equal(tap<.1,articulation==="fingers"||articulation==="strike");
        assert.ok(Math.abs(t.frequencies[t.release+40]-a.frequencies[a.release+40])<10,key+" "+articulation);
      }
    }
    console.log(key,"held peaks",frequencies,"and both replies verified");
    const note=b.notes.find(n=>n.bar===1);
    const packets=await Promise.all([1,2].map(i=>unpack(b.pages[i].state,b.digest)));
    const run=(mode,cut=27,strike=64,width=8)=>
      rollExperiment(wasm,b.near,packets,note,{mode,cut,strike,width});
    const written=run("written"),first=note.start-375,end=note.end-375;
    assert.ok(Buffer.from(written.mic.buffer,0,end*512).equals(mic.subarray(375*512,note.end*512)),key+" unedited mic");
    assert.ok(Buffer.from(written.rows.buffer,0,end*664).equals(original("frames").subarray(375*664,note.end*664)),key+" unedited fields");
    for(const mode of ["straight","lift","tap","pair"]){
      const other=run(mode,10,85,16);
      assert.deepEqual(other.mic.subarray(0,first*128),written.mic.subarray(0,first*128));
      assert.ok(other.mic.subarray(first*128,end*128).some((p,i)=>p!==written.mic[first*128+i]));
      for(let i=0;i<750;i++)assert.equal(other.rows[i*166],written.rows[i*166],key+" breath");
      const open=(at,h)=>other.rows[(first+Math.round((end-first)*at)+6)*166+h]>.5;
      assert.equal(open(.10,155),mode==="lift"||mode==="pair");
      assert.equal(open(.85,154),mode!=="tap"&&mode!=="pair");
    }
    assert.throws(()=>run("bogus"),/Finger timing/);
    assert.throws(()=>run("pair",43),/Finger timing/);
    assert.throws(()=>run("pair",42,55,17),/Finger timing/);
    console.log(key,"roll exact through tick",note.end,"and 4 interventions");
  }
  for(let k=b.pages.length-1;k>=0;k--){
    const p=b.pages[k],n=Math.min(375,b.n-375*k);
    const packet=Buffer.from(await unpack(p.state,b.digest));
    const first=packet.readUInt32LE();
    for(let j=0;j<n;j++){
      const offset=first+17*j,c=steps[k*375+j];
      assert.equal(packet[offset],c.mask);
      assert.equal(packet.readDoubleLE(offset+1),c.pa);
      assert.equal(packet.readDoubleLE(offset+9),c.tongue);
    }
    const result=resume(voice,packet,n);
    const audio=Buffer.from(result.mic.buffer),rows=Buffer.from(result.rows.buffer);
    assert.equal(hash(audio),p.pressure);
    assert.equal(hash(rows),p.fields);
    assert.equal(hash(result.motion),p.motion);
    for(let i=0;i<n*16;i++){
      const m=i*poseWidth,v=result.motion;
      assert.equal(v[m+134],result.rows[i*166]);
      if(v[m+86]>0)assert.equal(v[m+83],0,"Contact requires a closed slot");
      if(v[m+96]>0)assert.ok(v[m+83]>0&&v[m+87]>0&&v[m+134]===0,"Intake needs both gaps open");
      assert.ok(v[m+128]>=0&&v[m+129]>=0&&v[m+128]+v[m+129]<=5000.001,"Chest volume");
    }
    assert.ok(audio.equals(mic.subarray(k*192000,(k+1)*192000)),key+" microphone "+k);
    assert.ok(rows.equals(original("page"+k)),key+" probes "+k);
    const raw=microscopePage(observer,b.near,packet,n);
    assert.equal(hash(Buffer.from(raw.rows.buffer)),p.detail);
    assert.ok(Buffer.from(raw.mic.buffer).equals(audio));
    for(let i=0;i<n*16;i++)for(let j=0;j<166;j++){
      if(!Object.is(raw.rows[i*8*166+j],result.rows[i*166+j]))assert.fail("Wrong phase");
    }
    assert.equal(p.seats.length,seats.length);
    for(let i=0;i<p.seats.length;i++){
      const offset=k%4*192000;
      const file=Buffer.from(await unpack(p.seats[i],b.digest));
      assert.ok(file.subarray(offset,offset+192000).equals(seats[i].subarray(k*192000,(k+1)*192000)));
    }
    pages++;
    frames+=n*16;
  }
  console.log(key,b.pages.length,"verified seconds including final fraction");
}
console.log(pages,"pages",frames,"probe rows matched exactly,",frames*8,"full-rate readings");
