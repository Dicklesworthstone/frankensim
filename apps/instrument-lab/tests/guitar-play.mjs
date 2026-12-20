// node apps/instrument-lab/tests/guitar-play.mjs assembly.json guitar.wasm
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {Guitar,STRIDE,FINGERS,HARMONICS,STOP,RATE,SURFACE,TIP} from "../src/guitar-engine.js";
import {at,moment,solvePage} from "../src/guitar-pages.js";
import {grasp,motion} from "../src/guitar-technique.js";
import {Session} from "../src/guitar-session.js";

const a=JSON.parse(readFileSync(process.argv[2]));
const module=new WebAssembly.Module(readFileSync(process.argv[3]));
const {digits}=a.player;

test("G1. Integrating a wire section over the fingertip recovers the measured deflection",()=>{
  const b=new Guitar(module,a,"wood");
  const [t,s,,,,,digit]=a.player.events[0];
  b.solve(t-150,()=>{});
  b.solve(1,()=>{},()=>0);
  const x=b.section[SURFACE+(5+digit)*TIP+1];
  assert.ok(x>.01);
  const length=.65*2**(-b.row[STOP+s]/12);
  for(let axis=0;axis<2;axis++){
    let sum=0;
    for(let i=0;i<HARMONICS;i++){
      const k=(i+1)*Math.PI/length;
      const half=.00115*k;
      sum+=b.section[(s*2+axis)*HARMONICS+i]*Math.sin(k*x)*Math.sin(half)/half;
    }
    assert.ok(Math.abs(sum)>1e-6);
    assert.ok(Math.abs(sum-b.row[22+10*s+axis])<1e-8);
  }
});

test("G5. Seek during contact, including a random single sample and the first release",()=>{
  const b=new Guitar(module,a,"wood"),direct=new Guitar(module,a,"wood");
  const base=Math.floor(a.player.events[0][0]/RATE)*RATE;
  b.solve(base,()=>{});
  direct.seek(base,b.save());
  const page=solvePage(b,RATE);
  let release;
  const samples=new Float32Array(STRIDE*RATE);
  direct.solve(RATE,(t,r,n)=>{
    samples.set(r.subarray(0,n*STRIDE),(t-base)*STRIDE);
    for(let j=0;j<n;j++)for(let s=0;s<6;s++)if(r[j*STRIDE+31+10*s])release??=t+j;
  });
  assert.ok(release);
  assert.deepEqual(b.save(),direct.save());
  for(const t of [base+3,base+12561,release-1,release,release+1,base+RATE-1]){
    const k=(t-base)*STRIDE;
    assert.deepEqual(moment(b,page,t,false).row,samples.subarray(k,k+STRIDE));
    assert.equal(at(page,t,82),samples[k+82]);
  }
});

function strum(name,chunk){
  const b=new Session(module,a,name);
  const heard=[],edges=[],force=[];
  let active=0;
  for(const [chord,direction] of [["G",1],["G",-1],["C",1],["D",-1]]){
    const shape=grasp(digits,chord);
    const move=motion(digits,shape,5,105,1.4,direction,.91);
    b.command({shape,move},b.now+93);
    const end=b.now+6743;
    while(b.now<end)b.render(Math.min(chunk,end-b.now),(t,row,n)=>{
      for(let j=0;j<n;j++){
        const k=j*STRIDE;
        heard.push(row[k+82]);
        if(!row[k+FINGERS+1])continue;
        const s=row[k+FINGERS+2],wire=k+22+10*s;
        if(row[wire+2]>0)active++;
        if(row[wire+9]){
          edges.push(s);
          assert.equal(row[k+STOP+s],shape.frets[s]);
          assert.ok(row[wire+7]>0);
          force.push(active);
          active=0;
        }
      }
    });
  }
  assert.deepEqual(edges,[0,1,2,3,4,5,5,4,3,2,1,0,1,2,3,4,5,5,4,3,2,1,0]);
  assert.ok(force.every(n=>n>0)&&new Set(force).size>3);
  return Float32Array.from(heard);
}
test("G3/G5. One loaded digit crosses a moving chord in either direction at any block size",()=>{
  const take=strum("wood",128);
  assert.deepEqual(take,strum("wood",53));
  assert.notDeepEqual(take,strum("gold",128));
});
