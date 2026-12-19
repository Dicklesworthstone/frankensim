import assert from "node:assert/strict";
import test from "node:test";
import { ambient, controls, frames, hash, rate, score, signature, solve, warm, width } from "../tools/tosca.mjs";
import { packets, verify } from "../tools/tosca-build.mjs";

function run(flags,notes=score,sealed=false) {
  const length=rate*4, signal=new Float32Array(length);
  let attack;
  solve({flags,length,notes,sealed,observe(t,row){
    signal.set(row.subarray(0,128),t);
    if(t===Math.floor(3.32*rate/128)*128)
      attack=row.slice(128,128+width*16);
  }});
  return {signal,attack};
}

// Estimate period in the radiated signal without a note-dependent lag
// window. Require the first strong recurrence, including short octaves.
function hz(a) {
  const corr=[];
  for(let lag=0;lag<361;lag++){
    let ab=0,aa=0,bb=0;
    for(let k=361;k<a.length;k++){
      const x=a[k],y=a[k-lag];
      ab+=x*y;aa+=x*x;bb+=y*y;
    }
    corr.push(aa*bb>0 ? ab/Math.sqrt(aa*bb):0);
  }
  for(let j=22;j<360;j++)
    if(corr[j]>.93 && corr[j]>corr[j-1] && corr[j]>=corr[j+1]){
      const d=(corr[j+1]-corr[j-1])/(2*(2*corr[j]-corr[j+1]-corr[j-1]));
      return rate/(j+d);
    }
  return 0;
}

test("G1/G3/G5 · opening fifth, two pasts, gas perturbation and bit replay",()=>{
  const a=run(warm), b=run(ambient);
  assert.equal(hash(a.signal),hash(run(warm).signal));
  const other=run(warm,[{...score[0],index:score[9].index},...score.slice(1)]);
  assert.notEqual(hash(other.attack),hash(a.attack));
  const first=s=>hz(s.signal.subarray(2.6*rate,3*rate));
  const second=s=>hz(s.signal.subarray(3.6*rate,4*rate));
  assert.ok(Math.abs(first(a)-369.994)<10 && Math.abs(second(a)-554.365)<16);
  assert.ok(Math.abs(second(other)-second(a))<1);
  const blocked=run(warm,score,true);
  assert.equal(hash(a.signal.subarray(0,3308*48)),hash(blocked.signal.subarray(0,3308*48)));
  const ratio=second(a)/second(blocked);
  assert.ok(ratio>2.9 && ratio<3.1,String(ratio));
  const change=1200*Math.log2(first(b)/first(a));
  assert.ok(change < -5 && change > -35,String(change));
  assert.equal(hz(new Float32Array(2048)),0);
  assert.ok(hz(Float32Array.from({length:2048},(_,j)=>Math.sin(j*740*2*Math.PI/rate)))>730);
});

test("G0 · tied B flat, breath, grace notes and tongue release keep their clock",()=>{
  assert.equal(score.length,75);
  const events=controls(score,240);
  const at=ms=>events.filter(e=>e.at<=ms*48).at(-1);
  assert.equal(at(16900).tongue,0);
  assert.equal(at(17500).p,0);
  assert.ok(at(17944).tongue>0);
  assert.equal(at(17945).tongue,0);
  assert.deepEqual(score.slice(24,27).map(n=>n.concert),["G5","A5","G5"]);
  assert.equal(at(23575).index,score[25].index);
  assert.equal(at(82400).q,0);
});

test("G3 · refuse a different room parent, air card or probe clock",()=>{
  const take={flags:warm,signature,frames,rate};
  const room={room:"salon",channels:2,parent:"one"};
  verify(take,warm,room,"one");
  assert.throws(()=>verify(take,warm,{...room,channels:1},"one"));
  assert.throws(()=>verify(take,warm,room,"two"));
  assert.throws(()=>verify(take,ambient,room,"one"));
  for(const change of [{rate:44100},{frames:frames-1},{signature:"old"}])
    assert.throws(()=>verify({...take,...change},warm,room,"one"));
});

test("G0 · radiation packet preserves the padded history and observer delay",()=>{
  const ports=new Float32Array(51*25),incident=new Float32Array(51);
  ports[23]=1;ports[49*25+23]=-2;incident[50]=3;
  const data=packets(ports,incident,[0,1]);
  const masks=new Uint32Array(data.buffer);
  assert.equal(masks[0],1<<23);
  assert.equal(data[334],0);assert.equal(data[335],1);assert.equal(data[384],-2);
  assert.equal(masks[385],(1<<23)|(1<<25));
  assert.equal(data.at(-1),3);
  assert.throws(()=>packets(ports,incident,[2]),/Missing/);
});
