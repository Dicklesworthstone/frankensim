// node --test tests/whistle-wall.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {assembly,inventory,jacket,loadWall,stock,strain} from "../tools/whistle-wall.mjs";
import {instrument,solve} from "../src/tin-whistle/take.ts";
import {centre,observe,plan,ratio,specimen} from "../src/tin-whistle/concert.ts";
import {resume} from "../src/tin-whistle/checkpoint.ts";
import {meshBytes} from "../src/tin-whistle/meshBytes.ts";
import {wallAt} from "../src/tin-whistle/studyArchive.ts";
import {capsule,copyPressure} from "../src/tin-whistle/listening.ts";
import {Vector3} from "three";
import {tube} from "../src/tin-whistle/model.ts";

const read=f=>readFileSync(new URL(f,import.meta.url));
const template=read("../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim").toString();
const wasm=new WebAssembly.Module(read("../src/tin-whistle/aeroacoustic.wasm"));
const body=specimen(template,ratio,true);
const player=card=>instrument(wasm,observe(card,centre),"breath");
const {geometry:g,keys}=player(body);
const volume=inventory(body,g);
const normal=assembly(g,volume,false),gold=assembly(g,volume,true);
const near=(x,y,tol=1.e-10)=>assert.ok(Math.abs(x/y-1)<tol,x+" versus "+y);

test("Lamé cylinder and a bonded sleeve with identical stock agree at any seam",()=>{
  const m=stock("gold");
  assert.equal(m.card,"gold-14k-px0314");
  assert.equal(m.rho,13600);
  for(const b of [5.1,5.8,7.4]){
    const j=jacket(m,m,5,b,8);
    near(j.area,2*((64+25)/(64-25)+m.nu)/m.E);
    near(strain(m,5,b,1,j.p,b),strain(m,b,8,j.p,0,b));
    near(j.p,25/(64-25)*(64/(b*b)-1));
  }
  assert.throws(()=>strain(m,4,4,1,0,4));
  assert.throws(()=>loadWall(body,-1,false));
  assert.throws(()=>loadWall("",0,true));
});

test("all six holes, socket and solid head contribute to the mass and first moment",()=>{
  for(const spacing of [NaN,0,-1,Infinity])assert.throws(()=>inventory(body,g,spacing),/spacing/);
  const fine=inventory(body,g,.1);
  near(fine.head,volume.head,.001);
  near(fine.headX,volume.headX,.01);
  const full=Math.PI*(g[10]**2-g[9]**2)*(g[8]-g[27])*1e9;
  assert.ok(volume.tube<full&&volume.tube>.93*full);
  assert.equal(gold.head.card,gold.tube.card);
  assert.notEqual(normal.head.card,normal.tube.card);
  near(gold.grams,(volume.head+volume.tube)*.0136);
  near(gold.balance,(volume.headX*volume.head+volume.tubeX*volume.tube)/(volume.head+volume.tube));
  near(gold.grams/normal.grams,3.73,.004);
  near(normal.balance-gold.balance,53,.002);
  assert.ok(gold.free>normal.free&&gold.nose<normal.nose);
  assert.ok(gold.ringHz>60000&&gold.hoopRatio*1000<gold.tube.proof);
});

test("the radial probe resolves both sides of the sleeve and keeps the pressure fixed",()=>{
  for(const i of [0,3,4,13,14,110]){
    const a=wallAt(g,normal,i,1000),b=wallAt(g,gold,i,1000);
    assert.equal(a.region,i<4?"head":i<14?"socket":"tube");
    assert.equal(a.region,b.region);
    assert.ok(i<14?a.nm>b.nm:b.nm>a.nm);
    near(a.nm,2*wallAt(g,normal,i,500).nm);
    near(b.nm,(i<14?gold.nose:gold.free)*g[9]*5e11);
  }
});

test("identical hands, air outside and geometry, independent solutions in both temperatures",()=>{
  const controls=plan(keys,"jig",ratio).controls.slice(0,165);
  for(const cold of [false,true]){
    const takes=[normal,gold].map(w=>{
      const text=loadWall(body,w.area,cold);
      const outside=s=>s.match(/\(medium "exterior"[^()]+\)/)[0];
      assert.equal(outside(text),outside(body));
      const v=player(text);
      assert.deepEqual(v.geometry,g);
      const {pcm,fields}=solve(v,controls);
      assert.ok(pcm.some(x=>Math.abs(x)>.01));
      return {pcm,fields};
    });
    assert.notDeepEqual(takes[0].pcm,takes[1].pcm);
    assert.notDeepEqual(takes[0].fields,takes[1].fields);
  }
});

test("restoring a short packet restarts both jet noise and all 166 field columns",()=>{
  const v=player(loadWall(body,gold.area,false));
  const commands=plan(keys,"jig",ratio).controls;
  for(const c of commands.slice(0,100))v.step(c);
  const saved=v.snapshot(),n=9,offset=saved.length+4;
  const buf=Buffer.alloc(offset+17*n);
  buf.writeUInt32LE(offset);
  buf.set(saved,4);
  const blocks=commands.slice(100,100+n).map((c,j)=>{
    const i=offset+17*j;
    buf[i]=c.mask;buf.writeDoubleLE(c.pa,i+1);buf.writeDoubleLE(c.tongue,i+9);
    return v.step(c).slice();
  });
  const {mic,rows}=resume(v,buf,n);
  for(let j=0;j<n;j++){
    assert.deepEqual(mic.subarray(j*128,(j+1)*128),blocks[j].subarray(0,128));
    assert.deepEqual(rows.subarray(j*2656,(j+1)*2656),blocks[j].subarray(128));
  }
  assert.throws(()=>resume(v,buf.subarray(1),n));
  assert.throws(()=>resume(v,buf,n-1));
  assert.throws(()=>v.restore(saved.subarray(1)));
});

test("stereo, both solo capsules and the near mic use one pressure calibration",()=>{
  const pair=Float32Array.of(0,1,-.67,1.9,-.42,-1.6);
  const expected=channel=>Float32Array.of(0,pair[2+channel]/2.5,pair[4+channel]/2.5);
  for(const id of [0,1,2]){
    const out=new Float32Array(3);
    copyPressure(out,1,pair,capsule(id),1,2);
    assert.deepEqual(out,expected(id===2?1:0));
  }
  const out=new Float32Array(3);
  copyPressure(out,0,pair,capsule(-1),2,3);
  assert.deepEqual(out,pair.slice(2,5).map(v=>v/2.5));
  assert.throws(()=>copyPressure(out,0,pair,1,2,2));
  assert.throws(()=>copyPressure(out,0,pair,2,0,1));
  assert.throws(()=>copyPressure(out,0,pair,0,NaN,1));
});

test("drills, both rims and cut edges face their specified material normals",()=>{
  for(const section of [false,true]){
    const mesh=tube(g,section);
    const {position,normal}=mesh.attributes;
    const a=new Vector3(),b=new Vector3(),c=new Vector3(),n=new Vector3();
    for(let i=0;i<mesh.index.count;i+=3){
      const [u,v,w]=[0,1,2].map(k=>mesh.index.getX(i+k));
      a.fromBufferAttribute(position,u);
      b.fromBufferAttribute(position,v).sub(a);
      c.fromBufferAttribute(position,w).sub(a);
      const face=b.cross(c);
      for(const j of [u,v,w])if(!(face.dot(n.fromBufferAttribute(normal,j))>0))
        assert.fail("Inverted or flat triangle "+i/3+" in "+(section?"section":"shell"));
    }
    mesh.dispose();
  }
});

test("mesh predictors preserve signed zeros, arbitrary floats and decreasing indices",()=>{
  const part=[9,3,0x80000000,1,2,3,0xffffffff,0,42,51,62,2,0,1];
  const data=Uint32Array.from([...part,...part]);
  const wires=meshBytes(data.buffer.slice(0),false);
  assert.notDeepEqual(new Uint32Array(wires),data);
  assert.deepEqual(new Uint32Array(meshBytes(wires,true)),data);
  assert.throws(()=>meshBytes(wires.slice(0,-4),false));
});
