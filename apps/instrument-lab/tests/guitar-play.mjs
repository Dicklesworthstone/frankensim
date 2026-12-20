// node apps/instrument-lab/tests/guitar-play.mjs assembly.json guitar.wasm
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {Guitar,STRIDE,FINGERS,HARMONICS,STOP,RATE,SURFACE,TIP,STUDIO,HALL,SWEEP,COVER,PALM,instrument,order} from "../src/guitar-engine.js";
import {at,moment,solvePage} from "../src/guitar-pages.js";
import {grasp,motion} from "../src/guitar-technique.js";
import {movements} from "../src/guitar-movement.js";
import {articulate,contact,wireY} from "../src/guitar-posture.js";
import {Session} from "../src/guitar-session.js";

const a=JSON.parse(readFileSync(process.argv[2]));
const module=new WebAssembly.Module(readFileSync(process.argv[3]));
const {digits}=a.player;

test("G1. Finger deflection under load agrees with kinematics, including thumb opposition",()=>{
  const bank=new Guitar(module,a,"wood");
  const poseAt=movements(a);
  const used=new Set();
  const b=a.player.events[0][0];
  bank.solve(b-1000,()=>{});
  for(let index=0;index<100;index++){
    bank.solve(44,()=>{});
    const t=bank.sample;
    // A score event can split the block. Retrieve the exact last sample.
    bank.solve(1,()=>{},()=>0);
    const row=bank.row.subarray(0,STRIDE);
    const hands=poseAt({t,card:a.wood,build:"wood",section:bank.section,row});
    for(const p of hands.poses){
      for(let i=0;i<3;i++){
        const length=Math.hypot(...p.joints[i+1].map((x,j)=>x-p.joints[i][j]));
        assert.ok(Math.abs(length-digits[p.d][i]*1000)<1e-7);
      }
      if(!p.active)continue;
      if(p.id===0){
        const load=hands.poses.slice(1,5).reduce((sum,d)=>sum+d.pressure,0);
        const vertical=p.pressure/Math.hypot(1,row[p.k+10]);
        assert.ok(Math.abs(load-vertical)<1e-5 && p.indent>0);
        used.add(0);
        continue;
      }
      const event=p.left?
        a.player.seats.find(([start,end,s,,d])=>s===p.s&&d===p.d&&start<=t&&end>t):
        a.player.events.find(([when,s,,,,,d])=>s===p.s&&d===p.d&&Math.abs(when-t)<750);
      assert.ok(event);
      const mount=contact(a.player,event[0],event,p.left,false,a.wood.wires);
      const u=mount.joints[0],v=mount.joints[3];
      // Symmetric perturbation of the actual articulated links,
      // independent of the Rust Jacobian used at this contact.
      const tip=h=>articulate(u,v,p.d,p.left,p.bone,mount.roll,
        p.flexion.map(x=>x*h)).joints[3];
      const hi=tip(.001),lo=tip(-.001);
      for(let axis=0;axis<2;axis++){
        const actual=(hi[2-axis]-lo[2-axis])/2;
        assert.ok(Math.abs(actual-row[p.k+8+axis])<1e-7);
      }
      used.add(p.id);
    }
  }
  assert.ok(used.has(0)&&used.has(5)&&[...used].some(i=>i>0&&i<5)&&[...used].some(i=>i>5));
});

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
    assert.equal(at(page,t,STUDIO),samples[k+STUDIO]);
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
        heard.push(row[k+STUDIO]);
        if(!row[k+SWEEP+1])continue;
        const s=row[k+SWEEP+2],wire=k+22+10*s;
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

test("G3/G5. The closing hand lands across the fan, replays in contact and holds without radiating DC",()=>{
  const ten=instrument(a,"ten-wood");
  const bank=new Guitar(module,ten,"wood"),replay=new Guitar(module,ten,"wood");
  const [on]=ten.player.covers.at(-1);
  // Begin at rest just before the last grip, including both attacks.
  bank.seek(ten.player.seats.at(-2)[0]-2400,bank.save());
  bank.solve(on+24*48-bank.sample,()=>{});
  replay.seek(bank.sample,bank.save());
  const step=b=>b.solve(1,()=>{},()=>0);
  step(bank);
  assert.ok(bank.section[PALM]>0);
  const loads=bank.row.subarray(COVER,COVER+bank.count);
  assert.ok(loads.some(f=>f>0)&&loads.some(f=>f===0));
  const t=on+40*48;
  bank.solve(t-bank.sample,()=>{});
  replay.solve(t-replay.sample,()=>{});
  step(bank);step(replay);
  assert.deepEqual(bank.save(),replay.save());
  assert.deepEqual(bank.section,replay.section);
  assert.deepEqual(bank.row.subarray(0,STRIDE),replay.row.subarray(0,STRIDE));
  const {palm}=movements(ten)({t,card:ten.wood,build:"wood",section:bank.section,row:bank.row});
  assert.equal(palm.gap,0);
  for(const [s,c] of palm.contacts.entries()){
    assert.ok(c.load>0&&c.indent>0);
    assert.equal(c.load,loads[s]);
    assert.ok(Math.abs(c.y-wireY(s,c.x,bank.count))<1e-6);
  }
  // Pressure may ring out. A held static deflection cannot radiate.
  let peak=0;
  bank.solve(ten.player.samples-bank.sample,(start,r,n)=>{
    for(let j=Math.max(0,ten.player.samples-RATE/2-start);j<n;j++){
      const k=j*STRIDE;
      for(const c of [0,1,2,STUDIO,HALL])peak=Math.max(peak,Math.abs(r[k+c]));
      assert.ok(r[k+COVER]>0);
    }
  });
  assert.ok(peak<.001,"residual pressure "+peak+" Pa");
});
test("G3/G5. One loaded digit crosses a moving chord in either direction at any block size",()=>{
  const take=strum("wood",128);
  assert.deepEqual(take,strum("wood",53));
  assert.notDeepEqual(take,strum("gold",128));
});

test("G0/G3. The extended register is reachable, re-entrant and coupled even when unplayed",()=>{
  const ten=instrument(a,"ten-wood"),w=ten.wood.wires;
  const lanes=order(w.length);
  assert.deepEqual(lanes.map(i=>ten.player.tuning[i]),[42,44,46,36,38,45,50,55,59,64]);
  for(const s of lanes){
    assert.ok(Math.abs(ten.stations[s]*1000-wireY(s,0,10))<1e-9);
    for(const f of [1,5,12]){
      const shape=grasp(digits,"Open",f,s,w);
      assert.equal(shape.frets[s],f);
      motion(digits,shape,s,55,1.4,0,1,w);
    }
  }
  for(const e of ten.player.events){
    if(e[7])continue;
    for(const near of [false,true])
      assert.ok(contact(ten.player,e[0],e,false,near,w).error<.01,"missed stroke at "+e[0]/RATE);
  }
  const b=new Session(module,ten,"wood");
  const shape=grasp(digits,"Open",0,5,w);
  b.command({shape,move:motion(digits,shape,0,120,1.4,0,1,w)});
  b.render(8720,()=>{});
  b.render(1,(_t,row)=>{
    for(const s of [6,7,8,9])assert.ok(row[29+10*s]>0);
  });
  for(const direction of [1,-1]){
    b.command({move:motion(digits,shape,0,90,1.4,direction,1,w)});
    const edges=[];
    b.render(8531,(_t,row,n)=>{
      for(let j=0;j<n;j++)for(const s of lanes)if(row[j*STRIDE+31+10*s])edges.push(s);
    });
    assert.deepEqual(edges,direction===1?lanes:lanes.slice().reverse());
  }
});
