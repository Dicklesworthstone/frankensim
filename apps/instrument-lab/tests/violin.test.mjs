import assert from "node:assert/strict";
import test from "node:test";
import {Vector3} from "three";
import {flex} from "../src/violinBridge.ts";
import {unpackContact,releases,volumeFlow} from "../src/violinReplay.ts";
import {rose} from "../src/violinRadiation.ts";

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
