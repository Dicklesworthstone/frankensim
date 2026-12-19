import assert from "node:assert/strict";
import test from "node:test";
import {Vector3} from "three";
import {flex} from "../src/violinBridge.ts";
import {barEnd,Cycle,Probes,unpackContact,releases,volumeFlow} from "../src/violinReplay.ts";
import {rose} from "../src/violinRadiation.ts";

test("G0. Only the last bar's plots include the unbowed response",()=>{
  const m={bars:[0,2600,6000],samples:11*96000,rate:96000};
  assert.equal(barEnd(m,1),2600);
  assert.equal(barEnd(m,2),11000);
  assert.equal(m.bars[2],6000);
});

test("G0. One solver step keeps phase, power sign and pressure flight together",()=>{
  const m={cycles:[[2,96000]],modes:1};
  const base=3840*45,raw=new Float32Array(base+48*4608);
  const n=123,i=45*n;
  raw[i+1]=2;raw[i+16]=-.5;raw[i+5]=4;raw[i+20]=.125;
  raw[i+28]=-2;raw[i+40]=1;raw[i+44]=3;
  raw[base+48*(768+n)+9]=-4;
  const c=new Cycle(m,0,raw);
  assert.ok(Number.isNaN(c.read(c.start-1,0)));
  assert.ok(Number.isNaN(c.read(c.end,0)));
  const {row,q}=c.pose(c.start+n,new Float32Array(30));
  assert.deepEqual([row[6],row[10],row[18],q[0]],[1,-.5,-2,3]);
  assert.equal(c.pressure(c.start+n,9,1),-4);
  const r=1+343*300/96000;
  assert.ok(Math.abs(c.pressure(c.start+n+300,9,r)+4/r)<1e-10);
  assert.equal(c.pressure(c.start+n+300,8,r),0);
  assert.throws(()=>new Cycle(m,0,raw.subarray(0,base)),/window/);
});

test("G1. An affine displacement has the same principal strain at any display gain",()=>{
  const points=[new Vector3(1,0,0),new Vector3(3,0,1),new Vector3(2,0,4)];
  const bridge=flex(points,[0,1,2]);
  const field={meta:{modes:1,nodes:3,qscale:[1e-6]},q:new Int8Array([127,-127])};
  for(const [ux,uz,shear,expected] of [[3,0,0,3],[0,-5,0,-5],[3,-3,4,5]]){
    // Shell components are (x,-z,y). Include a rigid translation and spin.
    field.bridge=points.flatMap(({x,z})=>[2+ux*x+(shear-2)*z,5-uz*z-(shear+2)*x,1]);
    for(const gain of [0,100]){
      const strain=bridge.update(field,0,gain,true).value;
      assert.ok(Math.abs(Math.abs(strain)-Math.abs(expected))<1e-10);
      if(!shear)assert.ok(Math.abs(bridge.update(field,1,gain,false).value+expected)<1e-10);
    }
  }
});

test("G0. Grip gives way on the same ribbon, never across a lift or a change of string",()=>{
  const [lift,grip,near,far,other]=[0,37,38,41,54].map(unpackContact);
  assert.deepEqual(near,{owner:1,near:2,far:1});
  assert.ok(releases(grip,near)&&releases(grip,far));
  assert.ok(!releases(lift,near)&&!releases(near,grip)&&!releases(grip,other));
});

test("G0. Crossing search distinguishes a lift, a reattack and a new string",()=>{
  const probes=new Probes();
  const raw=new Float32Array(3840*44+4608*48);
  [37,0,37,38,0,53].forEach((tag,i)=>raw[44*i+15]=tag);
  probes.cycle=new Cycle({cycles:[[1,0]],modes:0},0,raw);
  assert.deepEqual(probes.nextCrossing(0),{from:1,to:2,at:5});
  assert.equal(probes.nextCrossing(5),undefined);
  assert.equal(probes.nextRelease(0),3);
});

test("G1. A closed volume cancels signed flow even with unequal apertures",()=>{
  const meta={volume:{holes:[{flow:[.02,.04]},{flow:[.03,.05]}],
    top:[-.02,.01],back:[-.02,.02],rib:[-.01,0]}};
  const row=new Float32Array(30);
  row.set([.5,-.25],18);
  const a=volumeFlow(meta,row,0),b=volumeFlow(meta,row,1),c=volumeFlow(meta,row,-1);
  assert.equal(a.total,0);
  assert.equal(b.total,-30000);
  assert.equal(c.total,a.total+b.total);
});

test("G0. Directional power averages to the sum of individual modal powers",()=>{
  const meta={modes:2,watts:[.001,.003],directions:[[1,0,0],[0,1,0],[0,0,1],[-1,-1,-1]],
    hull:[[0,1,2],[0,3,1],[1,3,2],[0,2,3]]};
  const plot=rose(meta);
  const f={meta,levels:[255,255,0,0],directivity:[4,0,0,2,0,1,0,1]};
  plot.update(f,0,-1);
  assert.deepEqual(plot.reading(),{sum:4,high:6,focus:1});
  plot.update(f,0,0);
  assert.deepEqual(plot.reading(),{sum:1,high:4,focus:0});
  plot.update(f,1,-1);
  assert.equal(plot.group.visible,false);
});
