import assert from "node:assert/strict";
import {test} from "node:test";
import {Vector3} from "three";
import {metatarsalRays,toeAxis,toeDorsum} from "../src/anatomy/foot.ts";

// G0. Independent projected lengths in millimetres from Table/Fig 3,
// https://www.jcdr.net/ReadXMLFile.aspx?id=10589. Include articular gaps
// only after scaling the bone, and measure along the flexed chain.
test("two hallux phalanges and twelve lesser phalanges share the skin pivots",()=>{
  const foot=metatarsalRays(.185,true);
  const lengths=[[28,22.5],[26.3,11.1,6.9],[24.6,9.7,6.3],[22.8,7.6,5.6],[21.3,5.8,5.2]];
  assert.equal(foot.length,5);
  for(const [i,{points,head}] of foot.entries()){
    const bones=lengths[i]!,axis=toeAxis(points);
    const span=bones.reduce((d,l)=>d+l*1.065+1.25,0);
    assert.equal(points.length,bones.length+1);
    let arc=0;
    assert.ok(axis(0).distanceTo(head)<1e-12);
    for(const [j,l] of bones.entries()){
      const d=points[j]!.distanceTo(points[j+1]!)*1000;
      assert.ok(Math.abs(d-(l*1.065+1.25))<1e-9);
      arc+=d;
      assert.ok(axis(arc/span).distanceTo(points[j+1]!)<1e-12);
    }
    assert.ok(axis(1.1).y<axis(1).y);
  }
});

// G3. Moving the support translates each head, joint and toe by the
// same amount. The lateral side changes sign on the opposite foot.
test("opposite feet have mirrored arches and keep the lever's ball station",()=>{
  const r=metatarsalRays(.182,true),l=metatarsalRays(.187,false);
  assert.equal(r[1]!.head.z,-.182);
  for(const [i,ray] of r.entries()){
    for(const [j,p] of ray.points.entries()){
      const q=l[i]!.points[j]!;
      assert.ok(q.distanceTo(new Vector3(-p.x,p.y,p.z-.005))<1e-12);
    }
    if(i)assert.ok(ray.points.at(-1)!.z>r[i-1]!.points.at(-1)!.z);
  }
});

// G0. No displacement of the loaded pad. The first crease moves with
// the IP joint, including when the bone proportions change.
test("dorsal folds follow the phalanges and leave the sole alone",()=>{
  for(const {points,padRadius} of metatarsalRays(.185,true)){
    const {relief}=toeDorsum(points,padRadius);
    const arc=points.slice(1).map((p,j)=>p.distanceTo(points[j]!));
    const s=arc[0]!/arc.reduce((a,b)=>a+b);
    assert.ok(relief(s,0,1).height<relief(s-.044,0,1).height);
    for(let i=0;i<=112;i++){
      assert.equal(Math.abs(relief(.01*i,.6,-.8).height),0);
    }
  }
});
