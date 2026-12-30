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
import {LinearMipmapLinearFilter,RepeatWrapping,TangentSpaceNormalMap,Vector3} from "three";
import {model,tube} from "../src/tin-whistle/model.ts";
import {heads} from "../src/tin-whistle/head.mjs";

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

test("the drilled strips meet the long rails, returns, end rings and section without open edges",()=>{
  for(const stock of [g,player(specimen(template,1,true)).geometry])for(const section of [false,true]){
    const mesh=tube(stock,section),{position:p}=mesh.attributes;
    // Coincident positions can have different UVs, normals or materials.
    // Round only for matching (10 nm in the millimetre drawing).
    const ids=new Map(),open=new Set();
    const id=Array.from({length:p.count},(_,i)=>{
      const key=[p.getX(i),p.getY(i),p.getZ(i)].map(v=>Math.round(v*1e5)).join(",");
      if(!ids.has(key))ids.set(key,ids.size);
      return ids.get(key);
    });
    const {array}=mesh.index;
    assert.equal(array.BYTES_PER_ELEMENT,2);
    for(let i=0;i<array.length;i+=3)for(let j=0;j<3;j++){
      const a=id[array[i+j]],b=id[array[i+(j+1)%3]];
      if(!open.delete(b*p.count+a))open.add(a*p.count+b);
    }
    assert.equal(open.size,0);
    mesh.dispose();
  }
});

test("the socket owns the buried wall and stop while the bore and section stay full length",()=>{
  for(const stock of [g,player(specimen(template,1,true)).geometry])for(const section of [false,true]){
    const stop=1000*stock[27],shoulder=stop+1000*stock[13],foot=1000*stock[8];
    const mesh=tube(stock,section,true);
    const {position:p,normal:n,uv}=mesh.attributes;
    let rails=0,ends=0;
    for(const {start,count,materialIndex:surface} of mesh.groups){
      let lo=Infinity,hi=-Infinity;
      for(let i=start;i<start+count;i++){
        const j=mesh.index.getX(i),x=p.getX(j);
        lo=Math.min(lo,x);hi=Math.max(hi,x);
        if(n.getX(j)===-1&&Math.abs(x-stop)<.001)assert.fail("Duplicate stop face");
        if(n.getX(j)===1&&Math.abs(x-foot)<.001)ends++;
        if(surface===0&&n.getZ(j)===1&&Math.abs(x-stop)<.001)rails++;
        if(surface===1){
          near(uv.getX(j),x/(2000*Math.PI*stock[10]),1e-6);
          const angle=uv.getY(j)*2*Math.PI;
          if(Math.abs(Math.sin(angle)-n.getZ(j))>1e-6||Math.abs(Math.cos(angle)-n.getY(j))>1e-6)
            assert.fail("Polish does not follow the circumference");
        }
      }
      if(surface===1||surface===2){
        near(lo,surface===1?shoulder:stop,1e-6);
        near(hi,foot,1e-6);
      }
    }
    assert.deepEqual(mesh.groups.map(s=>s.materialIndex),[0,2,1,0]);
    assert.equal(rails>0,section);
    assert.ok(ends>0);
    mesh.dispose();
  }
});

test("polishing six outer lips preserves the bore and joins each drill tangentially",()=>{
  const mesh=tube(g,false),{position:p,normal:n}=mesh.attributes;
  const mm=i=>1000*g[i],ri=mm(9),ro=mm(10),round=(ro-ri)*.36;
  const point=new Vector3(),normal=new Vector3();
  let i=0;
  for(let h=5;h>=0;h--){
    const centre=mm(28+4*h),r=mm(29+4*h);
    for(let arc=0;arc<=96;arc++)for(const sign of [-1,1]){
      const theta=Math.PI*arc/96,dx=-Math.cos(theta),dz=sign*Math.sin(theta);
      for(let j=-1;j<=8;j++,i++){
        point.fromBufferAttribute(p,i);
        normal.fromBufferAttribute(n,i);
        const {x,y,z}=point;
        const radius=Math.hypot(x-centre,z);
        if(j===-1){
          near(radius,r,.00001);
          near(Math.hypot(y,z),ri,.000001);
        }else{
          const depth=Math.sqrt(ro*ro-z*z)-y;
          near(Math.hypot(r+round-radius,round-depth),round,.0002);
          assert.ok(y>0&&depth>=-1e-6&&depth<=round+1e-6);
        }
        near(normal.length(),1,.000001);
        if(j<=0)near(-dx*normal.x-dz*normal.z,1,.000001);
        if(j===8)near((y*normal.y+z*normal.z)/ro,1,.000001);
      }
    }
  }
  mesh.dispose();
});

test("the median cut and the ramp meet along a sharp, continuous edge",()=>{
  const d=specimen(template,1,true),geometry=player(d).geometry;
  const mesh=heads(d,geometry);
  const offset=8+4*(mesh.readUInt32LE(0)+mesh.readUInt32LE(4));
  const length=mesh.readUInt32LE(offset),indices=mesh.readUInt32LE(offset+4);
  assert.equal(offset+8+4*(length+indices),mesh.length);
  const points=new Float32Array(mesh.buffer,mesh.byteOffset+offset+8,length);
  const edges=new Map();
  // Sample the middle of the blade, away from its tip and outer curve.
  // Flat cap and 25-degree ramp need independent lighting at the exact
  // same position. A single shared normal rounds off this crease.
  const slope=Math.tan(geometry[23]),start=500*geometry[19];
  for(let i=0;i<length;i+=3){
    const x=points[i],y=points[i+1],z=points[i+2];
    if(x<start+1||x>start+6||Math.abs(z)>.001)continue;
    const error=Math.abs(y-1000*geometry[25]-(x-start)*slope);
    if(error>.015)continue;
    const key=[x,y,z].join(",");
    edges.set(key,(edges.get(key)??0)+1);
  }
  assert.ok([...edges.values()].filter(n=>n>=2).length>=45);

  // Inspect the real surface nets in both views, including the milled
  // pocket that previously showed bands under the moving reflection.
  const body=model(geometry,mesh.buffer.slice(mesh.byteOffset,mesh.byteOffset+mesh.length),true);
  for(const view of body.group.children){
    const [head,tube]=view.children;
    const {position:p,uv,normal:n}=head.geometry.attributes;
    const {roughnessMap:lookup}=head.material;
    let pocket=0,collar=0;
    for(let i=0;i<p.count;i++){
      const x=p.getX(i),y=p.getY(i),z=p.getZ(i);
      if(x> -5&&x< -4.5&&Math.abs(y+6.1+1.05625*(x+start))<.025&&z<-.1&&z> -4){
        assert.equal(uv.getX(i),0);
        near(n.getX(i),1.05625/Math.hypot(1.05625,1),1e-6);
        pocket++;
      }
      if(x>20&&x<21&&Math.hypot(y,z)>8.49&&z<-.1){
        assert.equal(uv.getX(i),1);
        collar++;
      }
    }
    assert.ok(pocket>200&&collar>200);
    const [,barrel,lining]=tube.material;
    assert.equal(barrel.normalMapType,TangentSpaceNormalMap);
    assert.deepEqual(barrel.normalScale.toArray(),[1,1]);
    for(const map of [barrel.normalMap,barrel.roughnessMap]){
      assert.equal(map.generateMipmaps,true);
      assert.equal(map.minFilter,LinearMipmapLinearFilter);
      assert.equal(map.wrapS,RepeatWrapping);
      assert.equal(map.wrapT,RepeatWrapping);
    }
    for(const gold of [true,false]){
      body.material(gold);
      const k=head.material.roughness/255;
      assert.ok(k*lookup.image.data[1]>.65&&k*lookup.image.data.at(-3)<.25);
      assert.ok(lining.roughness>.65&&barrel.roughness<.30);
    }
  }
});

test("mesh packing preserves signed zeros, arbitrary floats and leaping indices",()=>{
  const data=Uint32Array.from([
    9,3,0x80000000,1,2,3,0xffffffff,0,42,51,62,2,0,1,
    12,6,0,0x7fffffff,0xff800000,0x80000000,0x80000001,0x7f800000,1,0xffffffff,0x3f800000,0xbf800000,0,0,
    0xffffffff,0,0x80000000,0x7fffffff,3,4]);
  const wires=meshBytes(data.buffer.slice(0),false);
  assert.notDeepEqual(new Uint32Array(wires),data);
  assert.deepEqual(new Uint32Array(meshBytes(wires,true)),data);
  assert.throws(()=>meshBytes(wires.slice(0,-4),false));
});
