import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { Vector3 } from "three";
import { fairPlate, meshedPlate, outlineOf } from "../src/meshedPlate.ts";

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

test("G3. A stepped outline is drawn fair, within the distance allowed", () => {
  // A disc read off a raster: whole square cells of .75 mm, each cut in two.
  const cell=.00075,points=[],faces=[],node=new Map();
  const at=(i,j)=>{
    const key=i+","+j;
    if(!node.has(key)){node.set(key,points.length);points.push(new Vector3(i*cell,.2,j*cell));}
    return node.get(key);
  };
  for(let i=-14;i<14;i++)for(let j=-14;j<14;j++)
    if(Math.hypot(i+.5,j+.5)*cell<.0095){
      const a=at(i,j),b=at(i+1,j),c=at(i+1,j+1),d=at(i,j+1);
      faces.push(a,b,c,a,c,d);
    }
  const area=(p,f)=>f.reduce((sum,_,k)=>k%3 ? sum : sum+((p[f[k+1]].x-p[f[k]].x)*(p[f[k+2]].z-p[f[k]].z)
    -(p[f[k+1]].z-p[f[k]].z)*(p[f[k+2]].x-p[f[k]].x))/2,0);
  const turns=(p,line)=>line.reduce((sum,k,i)=>{
    const a=p[line.at(i-1)],b=p[k],c=p[line[(i+1)%line.length]];
    const t=Math.atan2((b.x-a.x)*(c.z-b.z)-(b.z-a.z)*(c.x-b.x),(b.x-a.x)*(c.x-b.x)+(b.z-a.z)*(c.z-b.z));
    return sum+Math.abs(t)*180/Math.PI;
  },0);
  const held=new Set([at(0,-13),at(1,-13)]),within=.00055;
  const {points:p,faces:f,element,between}=fairPlate(points,faces,{within,spacing:.0004,held});
  const [before]=outlineOf(faces),[line]=outlineOf(f);
  // The staircase turns through more than four whole circles, a disc through one.
  assert.ok(turns(points,before)>1500 && turns(p,line)<500,turns(points,before)+" "+turns(p,line));
  assert.ok(Math.abs(area(p,f)/area(points,faces)-1)<.02);
  between.forEach(([a,b,t],k)=>{
    const from=points[a].clone().lerp(points[b],t),d=from.distanceTo(p[k]);
    assert.ok(d<=within*(1+1e-9));
    if(held.has(k) || !line.includes(k))assert.equal(d,0);
  });
  // No triangle is folded over, though whole corners were cut off.
  assert.equal(element.length,f.length/3);
  const way=Math.sign(area(points,faces.slice(0,3)));
  element.forEach((_,k)=>assert.ok(way*area(p,f.slice(3*k,3*k+3))>0,"triangle "+k));
  // Before anything moves, every solved triangle is there as a fan.
  const fan=fairPlate(points,faces,{within:0,spacing:.0004}),share=new Float64Array(faces.length/3);
  assert.ok(fan.element.length>share.length);
  fan.element.forEach((i,k)=>{share[i]+=area(fan.points,fan.faces.slice(3*k,3*k+3));});
  share.forEach((s,i)=>assert.ok(Math.abs(s-area(points,faces.slice(3*i,3*i+3)))<1e-15));
  // Without a distance and without cuts it is the solved mesh itself.
  const same=fairPlate(points,faces,{within:0,spacing:Infinity});
  assert.deepEqual([same.points,same.faces],[points,faces]);
});

test("G3. The gold cello's bridge is drawn fair however the numbers round", () => {
  // Once, on a difference in the last digit, two triangles changed places for
  // ever, and only Firefox hung. Here that happens at the third angle: then
  // this test does not end. Its soles stay where the solver has them.
  const file=new URL("../../../data/instruments/geometry/cello-castelbarco-1697-shell/shell-assembly-h12.5-outline-r24-bem.tsv",import.meta.url);
  const rows=readFileSync(file,"utf8").split("\n").map(row=>row.split("\t")),points=[],faces=[],held=new Set();
  let part;
  rows.forEach((row,i)=>{
    if(row[0]==="component")part=row[1];
    if(row[0]==="tie" && row[2]==="bridge")rows[i+2].join(" ").split(/\s+/).slice(1).forEach(k=>held.add(+k));
    if(part==="bridge" && row[0]==="node")points.push(new Vector3(+row[1],+row[3],-row[2]));
    if(part==="bridge" && row[0]==="tri")faces.push(+row[1],+row[2],+row[3]);
  });
  assert.deepEqual([points.length,faces.length/3,held.size],[463,723,8]);
  const twice=(p,[a,b,c])=>(p[b].x-p[a].x)*(p[c].z-p[a].z)-(p[b].z-p[a].z)*(p[c].x-p[a].x);
  for(let turn=0;turn<12;turn++){
    const c=Math.cos(turn*.0137),s=Math.sin(turn*.0137);
    const turned=points.map(p=>new Vector3(c*p.x-s*p.z,p.y,s*p.x+c*p.z)),way=Math.sign(twice(turned,faces));
    const fair=fairPlate(turned,faces,{within:.00055,spacing:.001,held});
    held.forEach(k=>assert.ok(fair.points[k].equals(turned[k])));
    // A sliver under a tenth of a square millimetre may stay folded.
    fair.element.forEach((_,k)=>assert.ok(way*twice(fair.points,fair.faces.slice(3*k,3*k+3))/2>-1e-7));
  }
});

test("G3. Thickness follows the nodes, and an open sheet is refused", () => {
  const {points,faces}=washer(60),taper=k=>.002+.1*(points[k].x+.03);
  const g=meshedPlate(points,faces,taper),p=g.getAttribute("position"),n=points.length;
  for(let k=0;k<n;k++)assert.ok(Math.abs(p.getY(k)-p.getY(n+k)-taper(k))<1e-7);
  assert.throws(()=>outlineOf([0,1,2,0,3,4,1,0,5]),/open edge|undefined/);
});
