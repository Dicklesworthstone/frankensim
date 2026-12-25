import assert from "node:assert/strict";
import { test } from "node:test";
import { Vector3 } from "three";
import { meshedPlate, outlineOf } from "../src/meshedPlate.ts";

// A washer cut from sheet: known volume, one hole, both windings.
function washer(turns,inner=.01,outer=.03,rings=4) {
  const points=[],faces=[];
  for(let j=0;j<=rings;j++)for(let i=0;i<turns;i++){
    const r=inner+(outer-inner)*j/rings,a=2*Math.PI*i/turns;
    points.push(new Vector3(r*Math.cos(a),.2,r*Math.sin(a)));
  }
  for(let j=0;j<rings;j++)for(let i=0;i<turns;i++){
    const k=(i+1)%turns,a=j*turns+i,b=j*turns+k,c=a+turns,d=b+turns;
    faces.push(a,c,b,b,c,d);
  }
  return {points,faces};
}
function volume(g) {
  const p=g.getAttribute("position"),ix=g.index.array;let sum=0;
  const at=k=>new Vector3().fromBufferAttribute(p,ix[k]).sub(new Vector3(0,.2,0));
  for(let k=0;k<ix.length;k+=3)sum+=at(k).dot(at(k+1).cross(at(k+2)))/6;
  return sum;
}

test("G0. A meshed plate closes round its outline and its holes", () => {
  const {points,faces}=washer(90);
  for(const f of [faces,faces.toReversed()]){
    assert.deepEqual(outlineOf(f).map(l=>l.length),[90,90]);
    const g=meshedPlate(points,f,()=>.004,{round:.0003}),ix=g.index.array,edges=new Set();
    for(let k=0;k<ix.length;k+=3)for(let j=0;j<3;j++){
      const key=ix[k+j]+","+ix[k+(j+1)%3];
      assert.ok(!edges.has(key),"an edge is used twice in one direction");edges.add(key);
    }
    for(const e of edges)assert.ok(edges.has(e.split(",").reverse().join(",")),"the surface is open");
    // Outward faces give a positive volume. The rounding takes under 1 %.
    const sheet=.004*Math.PI*(.03**2-.01**2)*Math.sin(2*Math.PI/90)/(2*Math.PI/90);
    assert.ok(volume(g)<sheet && volume(g)>.99*sheet,String(volume(g)/sheet));
    const p=g.getAttribute("position");let far=0,near=1;
    for(let i=0;i<p.count;i++){const r=Math.hypot(p.getX(i),p.getZ(i));far=Math.max(far,r);near=Math.min(near,r);}
    assert.ok(Math.abs(far-.03)<1e-7 && Math.abs(near-.01)<1e-7);
  }
});

test("G3. Thickness follows the nodes, and an open sheet is refused", () => {
  const {points,faces}=washer(60),taper=k=>.002+.1*(points[k].x+.03);
  const g=meshedPlate(points,faces,taper),p=g.getAttribute("position"),n=points.length;
  for(let k=0;k<n;k++)assert.ok(Math.abs(p.getY(k)-p.getY(n+k)-taper(k))<1e-7);
  assert.throws(()=>outlineOf([0,1,2,0,3,4,1,0,5]),/open edge|undefined/);
});
