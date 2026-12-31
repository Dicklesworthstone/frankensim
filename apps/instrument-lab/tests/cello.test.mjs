import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import { decodeStroke, listeningPositions, peak } from "../src/celloTrace.ts";
import { decodePrelude, readContacts, readEdges, verifyRecording } from "../src/celloPrelude.ts";
import { readPlayer } from "../src/celloPlayer.ts";
import { pack, unpack } from "../src/celloParts.ts";
import { anatomy } from "../src/celloAnatomy.ts";
import { seatedHands } from "../src/celloHands.ts";
import { forceRibbon, phaseWindow } from "../src/forcePlate.ts";
import { varnishes } from "../src/luthier.ts";
import { BufferGeometry, Group, Vector3, Triangle, Ray, Box3, Float32BufferAttribute, IcosahedronGeometry, Mesh, MeshStandardMaterial } from "three";
import { mergeVertices } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { thinHair } from "../src/anatomy/hairline.ts";
import { keepWhole, shortHairs } from "../src/anatomy/shortHairs.ts";
import { bridgePixels, bridgeVectors, fieldMap } from "../src/celloRadiation.ts";
import { readAir, readModes, readPower, plateVelocity, pressureGrid, alongGrain, secondMoment, fftSize, spectrum, strongest } from "../src/celloAcoustics.ts";

const bytes = readFileSync(new URL("../src/cello-stroke.bin", import.meta.url));
const take = decodeStroke(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
// Run a second native take with its matching air probes, without swapping Lab assets.
const performanceDir=process.env.CELLO_PERFORMANCE_DIR ??
  fileURLToPath(new URL("../src/cello-performance/",import.meta.url));

test("Spruce and maple share the wear pattern but keep distinct pigment and relief",async()=>{
  const [front,back]=await varnishes();
  assert.ok(front.roughnessMap && front.roughnessMap===back.roughnessMap);
  assert.equal(front.clearcoatRoughnessMap,back.roughnessMap);
  for(const field of ["map","normalMap"]){
    const a=front[field].image.data,b=back[field].image.data;
    assert.equal(a.length,1536*1024*4);
    assert.equal(b.length,a.length);
    assert.notEqual(Buffer.compare(a,b),0);
  }
});

test("G1. Bridge section interpolates signed stresses before colouring and preserves apertures",()=>{
  const points=[new Vector3(-1,0,0),new Vector3(1,0,0),new Vector3(0,0,2)];
  const draw=bridgePixels(points,[0,1,2],9,9);
  const uv=new Float32BufferAttribute([0,0,1,0,.5,0],2);
  const texture=fieldMap(false,false,true);
  const image=new Uint8ClampedArray(9*9*4);
  draw(uv,texture,image);
  assert.equal(image[3],0);
  assert.equal(image[4*40+3],255);
  const centre=texture.image.width/2*4;
  assert.deepEqual([...image.slice(160,164)],[...texture.image.data.slice(centre,centre+4)]);
  assert.ok(image[4*58+2]>image[4*58]);
  assert.ok(image[4*60+2]<image[4*60]);
});

test("G3. Both bridge skins reverse their arrows on load reversal and go quiet at rest",()=>{
  const parent=new Group(), draw=bridgeVectors(parent,[new Vector3()],()=>.006);
  const arrows=parent.children[0],p=arrows.geometry.getAttribute("position");
  for(const sign of [1,-1]){
    draw(true,new Float64Array([sign*2e-7,sign*1e-7]),0,Math.hypot(2e-7,1e-7));
    for(const tip of [6,13]){
      assert.ok(sign*p.getX(tip)>0 && sign*p.getZ(tip)<0);
      assert.ok(Math.abs(Math.hypot(p.getX(tip),p.getZ(tip))-.009)<1e-8);
    }
    const normal=i=>new Vector3().subVectors(new Vector3().fromBufferAttribute(p,i+1),
      new Vector3().fromBufferAttribute(p,i)).cross(new Vector3().subVectors(
      new Vector3().fromBufferAttribute(p,i+2),new Vector3().fromBufferAttribute(p,i))).y;
    assert.ok(normal(0)<0 && normal(7)>0);
  }
  draw(true,new Float64Array(2),0,0);
  assert.equal(arrows.visible,false);
});

test("G3. Phase plots use only the last 24 ms on either probe clock", () => {
  for(const rate of [3000,48000]){
    const n=rate*.024,x=new Float32Array(n+2),y=new Float32Array(n+2);
    x[0]=9; x[1]=-2; y[n]=3; y[n+1]=11;
    assert.deepEqual(phaseWindow(x,y,n,rate),{start:1,spanX:2,spanY:3});
    assert.deepEqual(phaseWindow(x,y,0,rate),{start:0,spanX:9,spanY:0});
  }
});

test("G3. Spatial traces use recorded signed samples after a seek, including a quiet release", () => {
  for(const rate of [3000,48000]){
    const group=new Group(), trace=forceRibbon(group,"#ffb333",rate);
    const n=.024*rate, values=new Float32Array(n+2);
    const write=i=>trace(values,i,new Vector3(2,1,0),new Vector3(3,0,0),new Vector3(0,1,0),.001,4);
    const mesh=group.children[0], p=mesh.geometry.getAttribute("position");
    values[0]=4; values[1]=.25; values[n]=-.125; values[n+1]=3;
    write(n+1);
    assert.equal(p.getY(1),2);
    write(n);
    assert.equal(p.getY(1),.875);
    assert.equal(p.getY(4*n-3),1.25);
    assert.equal(p.getX(4*n-3),5);
    assert.ok(mesh.material.opacity<1);
    write(1);
    assert.equal(p.getY(5),2);
    assert.equal(p.getX(4*n-3),p.getX(5));
    values.fill(0);write(n);
    assert.equal(mesh.visible,false);
  }
});

test("G3. The reaction history traces both signed components in one frame",()=>{
  const parent=new Group(),draw=forceRibbon(parent,"#ffffff",3000);
  const x=new Float32Array([0,3]), y=new Float32Array([0,-4]);
  draw(x,1,new Vector3(),new Vector3(0,1,0),new Vector3(1,0,0),.001,5,
    {values:y,axis:new Vector3(0,0,-1)});
  const p=parent.children[0].geometry.getAttribute("position");
  assert.ok(Math.abs(p.getX(1)-.6)<1e-6 && Math.abs(p.getZ(1)-.8)<1e-6);
});

test("G3. Signed plate velocities cancel before RMS and solo uses the same clock",()=>{
  const m={count:2,rate:1500,hz:[80,120],shapes:new Float32Array([1,1,1,-1]),
    codes:new Int8Array([2,-2,-3,3])};
  const out=new Float32Array(2);
  plateVelocity(m,0,false,-1,out);
  assert.deepEqual([...out],[0,8]);
  plateVelocity(m,1/1500,false,0,out);
  assert.deepEqual([...out],[-9,-9]);
  plateVelocity(m,0,true,-1,out);
  assert.equal(out[0],0);
  assert.ok(Math.abs(out[1]-Math.sqrt((8**2+18**2)/2))<1e-6);
  // Shapes from a neighbouring mesh must not draw a still plate.
  assert.throws(()=>plateVelocity(m,0,true,-1,new Float32Array(3)),/another mesh/);
});

test("G3. Signed notch power follows the playing clock, including seeks and crossings",async()=>{
  const take=new Uint8Array([7,4,1]).buffer;
  const bytes=new ArrayBuffer(36+16*3);
  new DataView(bytes).setUint32(0,0x50575231);
  new Uint8Array(bytes,4,32).set(createHash("sha256").update(new Uint8Array(take)).digest());
  new Float32Array(bytes,36).set([1,2,-3,4, -1,-2,3,0, 0,0,0,-1]);
  const flow=await readPower(bytes,take,3);
  assert.deepEqual(flow(2,24).values,[-3000,2000,1000,4000]);
  assert.equal(flow(3,1).net,0);
  assert.deepEqual(flow(5,24).values,[0,0,0,2000]);
  assert.equal(flow(8,1).work,3);
  assert.equal(flow(0,1).total,3);
  assert.equal(flow(2,1).work,4);
  assert.equal(flow(3,1).traces[0].at(-2),-3000);
  await assert.rejects(readPower(bytes,take,4),/Invalid bridge/);
  await assert.rejects(readPower(bytes,new ArrayBuffer(1),3),/another performance/);
});

test("G3. Both plates share the playing clock and use the selected material's modes",async()=>{
  const file=(folder,name)=>{
    const b=readFileSync(join(performanceDir,folder,name+".bin"));
    return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
  };
  const raw=file("","cello-prelude"),duration=decodePrelude(raw).count/3000;
  const gold=file("gold","cello-modes"),plates=[3196,3164];
  await assert.rejects(readModes(gold,raw,duration,plates),/another performance/);
  await assert.rejects(readModes(file("","cello-modes"),raw,duration,[3143,3112]),/Invalid plate motion/);
  const wood=await readModes(file("","cello-modes"),raw,duration,plates);
  const metal=await readModes(gold,file("gold","cello-prelude"),duration,plates);
  assert.notDeepEqual(wood.hz,metal.hz);
  for(const m of [wood,metal]){
    assert.equal(m.hz.length,16);
    assert.deepEqual(m.sizes,plates);
    const out=new Float32Array(6360);
    plateVelocity(m,.2,false,-1,out);
    const expected=out.slice();
    for(const side of [out.slice(0,3196),out.slice(3196)])assert.ok(peak(side)>0);
    plateVelocity(m,duration,true,-1,out);
    assert.ok(out.every(x=>Number.isFinite(x)&&x>=0));
    plateVelocity(m,.2,false,-1,out);
    assert.deepEqual(out,expected);
  }
});

test("G1. The pressure front travels at the model sound speed and spreads as 1/r", () => {
  const direct = new Float32Array(64);
  direct[0] = 1;
  const air = { direct, disc:new Float32Array(64), gap:.07, rate:12000, speed:343.2239 };
  const radius = air.speed*12/air.rate;
  const grid = pressureGrid(air,[radius,2*radius],[0]);
  assert.deepEqual([...grid(11,false,false)],[0,0]);
  assert.ok(Math.abs(grid(12,false,false)[0]*radius-1)<1e-6);
  assert.ok(Math.abs(grid(24,false,false)[1]*radius-.5)<1e-6);
  assert.ok(Math.abs(grid(23,true,false)[0]*radius-1/Math.sqrt(12))<1e-6);
});

test("G3. The D3 rocking field cancels on axis and reverses across the bridge", async () => {
  const bin = readFileSync(new URL("../src/cello-performance/cello-air-stroke.bin",import.meta.url));
  const data = bin.buffer.slice(bin.byteOffset,bin.byteOffset+bin.byteLength);
  const air = await readAir(data,bytes,take.count/take.rate);
  const grid = pressureGrid(air,[1],[-Math.PI/4,0,Math.PI/4]);
  let max=0, sum=0, error=0;
  for (let i=0;i<air.count;i+=7) {
    const [left,centre,right] = grid(i,false,true);
    assert.ok(Math.abs(centre)<1e-8 && Math.abs(left+right)<1e-8);
    max=Math.max(max,Math.abs(right));
    const side=(air.positions[2][i]-air.positions[0][i])/2;
    error+=(right-side)**2;
    sum+=side**2;
  }
  assert.ok(max>.005);
  assert.ok(error/sum<.1, "six-point disc estimate should track the dense quadrature");
  await assert.rejects(readAir(data,bytes.subarray(1),take.count/take.rate),/another performance/);
});

test("G1. The spectrum recovers sinusoidal pressure amplitude, frequency and microphone direction", () => {
  const rate=12000, count=2*fftSize;
  const centre=Float32Array.from({length:count},(_,i)=>.3*Math.sin(2*Math.PI*24*i/fftSize));
  const air={rate,count,positions:[new Float32Array(count),centre,centre.map(x=>x*2)]};
  const a=spectrum(air,fftSize,1);
  assert.ok(Math.abs(a[24]-.3)<1e-6);
  assert.ok(Math.abs(strongest(a,rate)-24*rate/fftSize)<1e-5);
  assert.equal(strongest(spectrum(air,fftSize,0),rate),0);
  assert.ok(Math.abs(spectrum(air,fftSize,2)[24]-.6)<1e-6);
});

test("G3. Stress includes cancellation between strings over the entire RMS interval", () => {
  const links = [[0,1,2],[0,-1,-2],[0,0,0],[0,0,0]].map(x=>new Float32Array(x));
  const moment = secondMoment(links,1,2);
  const basis = new Float32Array([1,1,0,0, 2,1,0,0]);
  assert.equal(alongGrain(basis,0,[],moment),0);
  assert.equal(alongGrain(basis,4,[2,-2,0,0]),-2);
  assert.equal(alongGrain(basis,4,[],moment),Math.sqrt(2.5));
  const both=[...links,...links];
  const diagonal=new Float32Array([1,0,0,0,-1,0,0,0]);
  assert.equal(alongGrain(diagonal,0,[],secondMoment(both,1,2)),0);
  assert.equal(alongGrain(diagonal,0,[1,0,0,0,3,0,0,0]),2);
});

test("G3. The Prelude follows the score, keeps the bass ringing and rolls the last chord", () => {
  const packed = readFileSync(join(performanceDir,"cello-prelude.bin"));
  const data = packed.buffer.slice(packed.byteOffset,packed.byteOffset+packed.byteLength);
  const music = decodePrelude(data);
  assert.deepEqual(Array.from(new Set(music.notes.map(n=>n[4]))),Array.from({length:91},(_,i)=>i+1));
  if(music.reading==="recital") {
    assert.equal(music.notes.length,826+21+11+14);
    const lastTurn=music.notes.filter(n=>n[4]===90);
    assert.deepEqual(lastTurn.slice(0,16).map(n=>n[3]),[62,63,62,63,62,63,62,63,62,63,62,63,62,63,62,58]);
    assert.ok(music.edges);
  } else assert.equal(music.notes.length,826+2*8);
  assert.equal(music.ribbon,["BWV8","BWV9"].includes(packed.toString("ascii",0,4)));
  assert.equal(!!music.bridgeShare,packed.toString("ascii",0,4)==="BWV9");
  if (music.ribbon) checkRibbon(music);
  else {
    assert.deepEqual(music.normalLinks,[]);
    assert.deepEqual(music.rise,[]);
    assert.equal(music.bridgeSlip,undefined);
  }
  assert.equal(music.velocities.length,4);
  for (const [i,v] of music.velocities.entries()) {
    assert.ok(peak(v)>0 && v.some(x=>x!==0));
    for (const other of music.velocities.slice(0,i))
      assert.ok(v.some((x,j)=>Math.abs(x-other[j])>1e-5),"two notches share one motion");
  }
  // The hair lies on the string before the draw. Its sound then crosses
  // the 2.2 m to each microphone, a little over 6 ms.
  const touched=music.load.findIndex(x=>x>0);
  assert.ok(touched>0);
  assert.ok(music.positions.every(data=>data.subarray(0,touched+16).every(x=>x===0)),
    "silence before first contact, without premature body or room response");
  assert.equal(music.at(3*150).label,"E♭₂");
  const second=music.notes[1][0];
  assert.equal(music.at(3*(second+100)).label,"E♭₄");
  assert.equal(music.at(3*(second+100)).string,3);
  assert.ok(music.links[2].slice(3*(second+60),3*(second+150)).some(x=>Math.abs(x)>.001));
  assert.ok(music.positions[1].some((p,i)=>Math.abs(p-(music.positions[0][i]+music.positions[2][i])/2)>.01),
    "centre has an independent radiation path");
  const end = music.notes.find(n=>n[4]===91)[0];
  assert.equal(music.at(3*(end+60)).crossing,.5);
  const roll=music.reading==="recital"?1200:210;
  assert.equal(music.notes.find(n=>n[4]===91 && n[2]===3)[0]-end,roll);
  assert.equal(music.at(3*(end+roll+10)).crossing,2.5);
  assert.equal(music.at(3*(end+2000)).crossing,2.5);
  assert.equal(music.contact(music.count-1),"Released");
  assert.ok(music.positions[2].some((x,i)=>Math.abs(x-music.positions[0][i])>.001));
  assert.throws(()=>decodePrelude(data.slice(0,-1)),/Incomplete/);
});

function checkRibbon(music) {
  const bar=n=>music.notes.filter(row=>row[4]===n).map(row=>row[3]);
  assert.deepEqual(bar(29),[46,64,60,55,60,52,55,48]);
  assert.deepEqual(bar(32),[53,60,56,52,53,44,48,41]);
  assert.deepEqual(bar(35),[41,58,56,52,53,44,48,41]);
  assert.equal(new Set(music.nut.map(p=>p[2])).size,1);
  assert.ok(music.nut.every((p,i)=>Math.abs(p[0])<=.011 && p[1]>0 &&
    Math.abs(music.spans[i][0]*music.spans[i][2]-.690)<.001));
  const second=music.notes[1][0];
  const bass=music.rise[2], treble=music.rise[3];
  assert.ok(bass.subarray(0,240).every(x=>x===0));
  // The weight comes over to the next string while the bass still ends.
  assert.ok(treble.subarray(0,3*(second-55)).every(x=>x===0));
  const warm=Math.max(...bass.subarray(240,3*second));
  assert.ok(warm>0 && bass[3*(second+100)]>0 && bass[3*(second+100)]<warm);
  assert.ok(music.normalLinks[2].subarray(240,3*second).some(x=>Math.abs(x)>.1));
  for (const rise of [...music.rise,...music.bridgeRise]) assert.ok(rise.every(x=>x>=0 && Number.isFinite(x)));
  const share=music.bridgeShare;
  if (share) {
    assert.ok(share.every(x=>x>=0 && x<=1));
    const lifted=share.findIndex((x,i)=>(x===0 || x===1) && music.load[i]>0);
    assert.ok(lifted>=0);
    assert.equal(music.contact(lifted),"One edge");
  }
  const partial = music.load.findIndex((load,i)=>load>0 && (!share || share[i]>0 && share[i]<1)
    && Boolean(music.slip[i])!==Boolean(music.bridgeSlip[i]));
  assert.ok(partial>=0);
  assert.equal(music.contact(partial),"Partial");
  assert.ok(bass.subarray(240,3*second).some((x,i)=>Math.abs(x-music.bridgeRise[2][240+i])>.5));
  assert.ok(music.transfers.length>0);
  for (const t of music.transfers) {
    const a=music.at(3*(t-24)), mid=music.at(3*(t-6)), b=music.at(3*(t+12));
    assert.equal(mid.stops.length,2);
    // One bow can carry a slur past the strings between.
    assert.ok([1,2,3].includes(Math.abs(a.crossing-b.crossing)));
    assert.ok(Math.abs(mid.crossing-(a.crossing+b.crossing)/2)<1e-8);
  }
}

test("G3. The solved fingers follow their own take through seeks, shifts and double stops",async t=>{
  const scene=new Group(),draw=seatedHands(scene,undefined,{softWeb:true});
  // A renderer can inspect the concert stage before a player page arrives.
  scene.traverseVisible(node=>assert.ok(!node.isMesh,"unposed hand in the draw list"));
  const skin=scene.getObjectByName("Hand surface").children[0];
  const triangle=new Triangle(),point=new Vector3();
  function surfaceGap(contact){
    const q=skin.worldToLocal(contact.clone());
    const {index,attributes:{position}}=skin.geometry;
    let gap=Infinity;
    for(let i=0;i<index.count;i+=3){
      triangle.a.fromBufferAttribute(position,index.getX(i));
      if(triangle.a.distanceToSquared(q)>16**2)continue;
      triangle.b.fromBufferAttribute(position,index.getX(i+1));
      triangle.c.fromBufferAttribute(position,index.getX(i+2));
      gap=Math.min(gap,triangle.closestPointToPoint(q,point).distanceTo(q));
    }
    return gap;
  }
  for(const folder of ["","gold","shared"]){
    const read=name=>{
      const b=readFileSync(join(performanceDir,folder,name));
      return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
    };
    const piece=decodePrelude(read("cello-prelude.bin"),true);
    if(!piece.player && !folder)return t.skip("Archived performance without a player");
    const data=read("cello-player.bin");
    const player=await readPlayer(data,piece);
    await assert.rejects(readPlayer(data,{...piece,player:"0".repeat(64)}),/another performance/);
    await assert.rejects(readPlayer(data,{...piece,count:piece.count-3}),/clock/);
    const end=player.card.duration;
    assert.deepEqual(player.at(end),player.at(end+10));
    assert.throws(()=>player.at(NaN),/time/);
    // A seek onto a stored frame must not borrow a future string.
    // Between frames the departing pad can still move the string.
    const raw=new DataView(data), base=8+raw.getUint32(4,true);
    const {stride,step}=player.card;
    for(let i=0;i<4;i++){
      const mask=row=>raw.getInt16(base+2*(row*stride+10+i*12+11),true);
      for(let row=1;row*step<=end;row++){
        const before=mask(row-1),after=mask(row);
        if(before===after)continue;
        const ms=row*step;
        assert.equal(player.at(ms-step).left[i].mask,before);
        assert.equal(player.at(ms).left[i].mask,after);
        if(!before || !after){
          const nearLift=player.at(before ? ms-1 : ms-step+1).left[i];
          assert.equal(nearLift.mask,nearLift.force || nearLift.travel ? before || after : 0);
        }
      }
    }
    for(const [i,[start,stop,wire]] of piece.played.entries()){
      const digit=piece.fingering[i];
      if(!digit)continue;
      let pressed=false;
      for(let ms=start;ms<stop && !pressed;ms+=player.card.step){
        const finger=player.at(ms).left[digit-1];
        pressed=finger.force>0 && !!(finger.mask & (1<<wire));
      }
      assert.ok(pressed,`${folder||"wood"} stopped note ${i} at ${start} ms`);
    }
    // A pause in the notation is not a command to lift the fingers.
    // They stay until the hand sets off for its next note.
    const rest=piece.played.find(([,,,m,bar])=>bar===49 && m===37)[1]+20;
    assert.deepEqual(piece.at(3*rest).stops,[]);
    const held=player.at(rest).left.slice(0,4);
    assert.deepEqual(held.map(f=>f.mask),[1,2,4,8]);
    assert.ok(held.every(f=>f.force>0 && f.travel>0));
    if(folder==="gold"){
      const turn=piece.played.find(([,,,m,bar])=>bar===61 && m===52)[1]+500;
      const middle=player.at(turn).left[1];
      assert.equal(middle.mask,8);
      assert.ok(middle.force>0 && middle.travel>0);
    }
    // Seek backwards and between 200 Hz frames. The display must never
    // stretch a bone to make the hand reach the string or the cane.
    // Compare to the guide-arm solver's joint centres on disk.
    const arm=readFileSync(new URL("../../../data/anatomy/human/upper_limb.rs",import.meta.url),"utf8");
    const upper=Number(/\bupper:\s*([\d.]+)/.exec(arm)[1]);
    const forearm=Number(/\bforearm:\s*([\d.]+)/.exec(arm)[1]);
    for(const ms of [end,54000.5,200,end/2,2205,0]){
      const gesture=player.at(ms), pose=anatomy(gesture);
      draw(pose,"skin");
      scene.updateMatrixWorld();
      for(const hand of [pose.left,pose.right]){
        assert.ok(Math.abs(hand.shoulder.distanceTo(hand.elbow)-upper)<1e-9);
        assert.ok(Math.abs(hand.elbow.distanceTo(hand.wrist)-forearm)<1e-9);
        assert.equal(hand.digits.length,5);
        // Opposing grips share a narrow piece of leather. Check the
        // triangles at each loaded pad, including the middle links.
        for(const d of hand.digits)if(d.probe.force>0){
          const mm=surfaceGap(d.contact);
          assert.ok(mm<.25,`${folder} at ${ms} ms, contact misses skin by ${mm} mm`);
        }
        for(const [i,{origin,pip,dip,tip}] of hand.digits.entries()){
          const joints=[origin,pip,dip,tip];
          for(let j=0;j<3;j++)
            assert.ok(Math.abs(joints[j].distanceTo(joints[j+1])-gesture.card.bones[i][j])<1e-9);
        }
      }
    }
  }
});

test("G3. The skin sewn between thumb and index loses its fold in both hands",async()=>{
  const bytes=name=>{
    const b=readFileSync(join(performanceDir,name));
    return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
  };
  const player=await readPlayer(bytes("cello-player.bin"),decodePrelude(bytes("cello-prelude.bin"),true));
  // Length in mm of the skin's edges, between the thumb's saddle and the
  // knuckle of the index, over which the surface turns back on itself.
  function folded(options,ms){
    const scene=new Group(),draw=seatedHands(scene,undefined,options),pose=anatomy(player.at(ms));
    draw(pose,"skin");
    const {index:{array:f},attributes:{position:{array:p}}}=scene.getObjectByName("Hand surface").children[0].geometry;
    const at=i=>new Vector3().fromArray(p,3*i),n=p.length/3;
    return [pose.left,pose.right].map((hand,side)=>{
      const seat=hand.digits[4].origin.clone().multiplyScalar(1000),knuckle=hand.digits[0].origin.clone().multiplyScalar(1000);
      const web=seat.clone().lerp(knuckle,.55),edges=new Map();
      let length=0;
      for(let k=0;k<f.length;k+=3){
        if((f[k]>=n/2)!==(side===1) || at(f[k]).distanceTo(web)>26)continue;
        const [a,b,c]=[0,1,2].map(j=>at(f[k+j])),face=b.clone().sub(a).cross(c.clone().sub(a)).normalize();
        for(let j=0;j<3;j++){
          const u=f[k+j],w=f[k+(j+1)%3],key=Math.min(u,w)*n+Math.max(u,w),other=edges.get(key);
          if(other && other.dot(face)<Math.cos(100*Math.PI/180))length+=at(u).distanceTo(at(w));
          edges.set(key,face);
        }
      }
      return length;
    });
  }
  for(const ms of [14300,89000,178000]){
    const plain=folded({},ms),sewn=folded({softWeb:true},ms);
    plain.forEach((mm,side)=>assert.ok(sewn[side]<.4*mm,
      `${ms} ms, ${side?"bow":"left"} hand: ${sewn[side]} mm of fold, ${mm} mm without the seam`));
  }
});

test("G0. The gold studio restates every passage of the page that holds only for the hall recital",()=>{
  const read=path=>readFileSync(new URL(path,import.meta.url),"utf8");
  const {passages,shell}=JSON.parse(read("../share/cello/gold.json"));
  let page=read("../cello.html");
  for(const {at,through,say} of passages){
    assert.equal(page.split(at).length,2,at);
    const from=page.indexOf(at),last=through ? page.indexOf(through,from) : from;
    assert.ok(last>=0,through);
    page=page.slice(0,from)+say+page.slice(last+(through ?? at).length);
  }
  const said=page.replace(/<details id="gold-next-door"[\s\S]*?<\/details>/,"");
  for(const word of [/\bhall\b/i,/Worcester/,/2\.4 m/,/5,180/,/2,868/,/four corners/])assert.doesNotMatch(said,word);
  assert.match(said,/723 triangular elements/);
  assert.match(read("../../../data/instruments/geometry/cello-castelbarco-1697-shell/"+shell),
    /\ncomponent\tbridge\tmaple\t[\d.]+\t1\t463\t723\t/);
});

test("G3. The cellist's bent elbows stand inside their sleeves, whose cloth never runs back over itself",async()=>{
  const bytes=name=>{
    const b=readFileSync(join(performanceDir,name));
    return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
  };
  const player=await readPlayer(bytes("cello-player.bin"),decodePrelude(bytes("cello-prelude.bin"),true));
  const scene=new Group(),draw=seatedHands(scene,undefined,{fullSleeve:true,softWeb:true,bentElbow:true});
  const a=new Vector3(),b=new Vector3(),c=new Vector3(),n=new Vector3(),around=64,cuff=26;
  for(const ms of [14300,89000,178000]){
    const pose=anatomy(player.at(ms));
    draw(pose,"skin");
    for(const [side,name] of ["left","right"].entries()){
      const [wrist,elbow,shoulder]=["wrist","elbow","shoulder"].map(k=>pose[name][k].clone().multiplyScalar(1000));
      const at=(i,q=new Vector3())=>q.fromBufferAttribute(p,i);
      // The cloth is the only surface of the hands that reaches the shoulder.
      let p,f;
      for(const {geometry:g} of scene.getObjectByName("Hand surface").children){
        p=g.attributes.position;f=g.index?.array;
        if(Array.from({length:p.count},(_,i)=>i).some(i=>at(i,a).distanceTo(shoulder)<80))break;
      }
      const first=side*p.count/2,last=first+p.count/2;
      // The solid angle of the closed sleeve: one full turn round a point
      // inside the cloth, none round a point outside.
      const turns=point=>{
        let sum=0;
        for(let k=0;k<f.length;k+=3){
          if(f[k]<first||f[k]>=last)continue;
          at(f[k],a).sub(point);at(f[k+1],b).sub(point);at(f[k+2],c).sub(point);
          const x=a.length(),y=b.length(),z=c.length();
          sum+=2*Math.atan2(a.dot(n.crossVectors(b,c)),x*y*z+a.dot(b)*z+b.dot(c)*x+c.dot(a)*y);
        }
        return sum/(4*Math.PI);
      };
      // The ulna ends past the joint, on the outside of the bend, and the
      // two condyles stand to its sides.
      const fore=elbow.clone().sub(wrist).normalize(),upper=shoulder.clone().sub(elbow).normalize();
      const out=fore.clone().sub(upper).normalize(),across=fore.clone().cross(upper).normalize();
      let gap=Infinity;
      for(const [past,beside] of [[0,0],[20,0],[0,30],[0,-30]]){
        const point=elbow.clone().addScaledVector(out,past).addScaledVector(across,beside);
        assert.ok(Math.abs(turns(point)-1)<.01,
          `${ms} ms, ${name} arm: ${past} mm past the joint and ${beside} mm beside it lies outside the sleeve`);
        for(let i=first;i<last;i++)gap=Math.min(gap,at(i,a).distanceTo(point));
      }
      assert.ok(gap>3,`${ms} ms, ${name} arm: the cloth comes within ${gap.toFixed(1)} mm of the elbow`);
      // Behind the cuff every ring lies ahead of the one before it.
      let before;
      for(let i=first+cuff*around;i<last-around;i+=around){
        const centre=new Vector3(),facing=new Vector3();
        for(let j=0;j<around;j++)centre.add(at(i+j,a));
        centre.divideScalar(around);
        for(let j=0;j<around;j++)facing.add(n.crossVectors(at(i+j,a).sub(centre),at(i+(j+1)%around,b).sub(centre)));
        facing.normalize();
        if(before){
          const step=centre.clone().sub(before.centre),way=before.way??Math.sign(step.dot(facing));
          assert.ok(way*step.dot(facing)>0,`${ms} ms, ${name} arm: ring ${(i-first)/around} runs ${(-way*step.dot(facing)).toFixed(1)} mm back`);
          before={centre,way};
        }else before={centre};
      }
    }
  }
});

test("G3. The cellist's neck stands in the shirt collar and no skin folds over above it",async()=>{
  // The scan of the head is a raw import, which only the page's bundler reads.
  const {createServer}=await import("vite");
  const server=await createServer({root:fileURLToPath(new URL("..",import.meta.url)),configFile:false,appType:"custom",
    logLevel:"error",optimizeDeps:{noDiscovery:true,include:[]},server:{middlewareMode:true,hmr:false,ws:false,watch:null}});
  try {
    const {cellist,UPRIGHT}=await server.ssrLoadModule("/src/celloSeat.ts"),three=await server.ssrLoadModule("three");
    const read=name=>{
      const b=readFileSync(join(performanceDir,name));
      return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
    };
    const player=await readPlayer(read("cello-player.bin"),decodePrelude(read("cello-prelude.bin"),true));
    const scene=new three.Group(),draw=cellist(scene,-.88);
    // Every point in the frame of the chest: right, front, up [m].
    const right=new Vector3(-1,0,0),front=UPRIGHT.clone().cross(right),q=new Vector3();
    const points=(name,pick=()=>true)=>{
      const mesh=scene.getObjectByName(name),{position,color}=mesh.geometry.attributes,out=[];
      for(let i=0;i<position.count;i++)if(pick(color.getY(i))){
        q.fromBufferAttribute(position,i).applyMatrix4(mesh.matrixWorld);
        out.push(new Vector3(q.dot(right),q.dot(front),q.dot(UPRIGHT)));
      }
      return out;
    };
    const face=new Triangle(),ray=new Ray(),normal=new Vector3(),out=new Vector3(),hit=new Vector3();
    for(const ms of [14300,89000,178000]){
      draw(anatomy(player.at(ms)),"skin");
      scene.updateMatrixWorld(true);
      const skin=points("Portrait"),index=scene.getObjectByName("Portrait").geometry.index.array,neck=[];
      // The collar is the highest linen, a ring round the neck that slopes to the front.
      const linen=points("Evening coat",light=>light>.5),top=Math.max(...linen.map(p=>p.z));
      const ring=linen.filter(p=>p.z>top-.08),axis=new Box3().setFromPoints(ring).getCenter(new Vector3());
      // Skin that folds over just above the cloth shows as a light speck on the throat.
      let folded=0;
      for(let k=0;k<index.length;k+=3){
        face.set(skin[index[k]],skin[index[k+1]],skin[index[k+2]]);
        face.getMidpoint(out).sub(axis);
        if(out.z<-.03||out.z>.05||Math.hypot(out.x,out.y)>.085)continue;
        neck.push(face.clone());
        if(out.z<-.008||out.z>.022)continue;
        out.z=0;
        if(face.getNormal(normal).dot(out.normalize())<.35)folded++;
      }
      assert.ok(neck.length>200&&folded===0,`${ms} ms: ${folded} faces of the throat fold over above the collar`);
      for(let side=0;side<12;side++){
        const a=side*Math.PI/6,edge=ring.filter(p=>{
          const x=p.x-axis.x,y=p.y-axis.y,far=Math.hypot(x,y);
          return far<.095&&(x*Math.sin(a)+y*Math.cos(a))/far>.99;
        }).reduce((m,p)=>p.z>m.z?p:m);
        ray.origin.set(axis.x,axis.y,edge.z-.002);
        ray.direction.subVectors(edge,axis).setZ(0).normalize();
        let reach=0;
        for(const f of neck)if(ray.intersectTriangle(f.a,f.b,f.c,false,hit))reach=Math.max(reach,hit.distanceTo(ray.origin));
        const gap=1000*(Math.hypot(edge.x-axis.x,edge.y-axis.y)-reach);
        assert.ok(reach>.03&&gap>0&&gap<20,`${ms} ms, ${30*side} degrees from the front: ${gap.toFixed(1)} mm between skin and collar`);
      }
    }
  } finally { await server.close(); }
});

/** A bald ball with a cap of hair a centimetre thick, and an ear just under the edge of the cap. */
function cappedBall(){
  const R=.09,EDGE=1.2,EAR=1.35;
  const ball=new IcosahedronGeometry(1,14);
  ball.deleteAttribute("normal");
  ball.deleteAttribute("uv");
  const {attributes:{position},index}=mergeVertices(ball,1e-6),count=position.count,q=new Vector3();
  const at=i=>q.fromBufferAttribute(position,i),angle=i=>Math.acos(Math.min(1,at(i).z));
  const p=[],c=[],faces=[...index.array],ears=[],shell=new Map();
  const add=(i,radius,tone,ear)=>{p.push(...at(i).multiplyScalar(radius));c.push(...tone);ears.push(ear)};
  for(let i=0;i<count;i++)add(i,R,[.8,.6,.5],+(at(i).distanceTo(new Vector3(Math.sin(EAR),0,Math.cos(EAR)))<.15));
  for(let k=0;k<index.count;k+=3){
    const t=[...index.array.slice(k,k+3)];
    if(t.some(i=>angle(i)>EDGE))continue;
    for(const i of t)if(!shell.has(i)){
      shell.set(i,p.length/3);
      add(i,R+.002+.008*Math.min(1,(EDGE-angle(i))/.03),[.2,.12,.08],0);
    }
    faces.push(...t.map(i=>shell.get(i)));
  }
  return {p,c,faces,ears,hair:new Set(shell.values()),R,EDGE,EAR};
}

test("G3. Sculpted hair comes down to the scalp, its roots show in the skin and the skin stays closed",()=>{
  const {p,c,faces,ears,hair,R,EDGE}=cappedBall(),old=p.length/3,was=p.slice();
  const far=(i,a=p)=>Math.hypot(a[3*i],a[3*i+1],a[3*i+2]);
  // The steepest rise of the hair over the skin along any side.
  const steepest=()=>{
    let most=0;
    for(let k=0;k<faces.length;k+=3)if(hair.has(faces[k]))for(let j=0;j<3;j++){
      const a=faces[k+j],b=faces[k+(j+1)%3],up=Math.abs(far(a)-far(b));
      most=Math.max(most,up/Math.sqrt(Math.hypot(...[0,1,2].map(m=>p[3*a+m]-p[3*b+m]))**2-up*up));
    }
    return most;
  };
  const step=steepest();
  const zeros=n=>Array(n).fill(0),normals=thinHair(p,c,zeros(4*old),faces,ears,zeros(old));
  assert.ok(steepest()<.7*step,`the hair still ends in a step, slope ${step.toFixed(2)} and now ${steepest().toFixed(2)}`);
  const sides=new Map();
  for(let k=0;k<faces.length;k+=3)if(!hair.has(faces[k]))for(let j=0;j<3;j++){
    const side=[faces[k+j],faces[k+(j+1)%3]].sort((a,b)=>a-b).join();
    sides.set(side,(sides.get(side)??0)+1);
  }
  assert.ok(p.length/3>2*old&&[...sides.values()].every(n=>n===2),"the skin has a gap or a doubled face");
  for(let i=0;i<p.length/3;i++){
    const down=R*(Math.acos(p[3*i+2]/far(i))-EDGE),green=c[3*i+1];
    assert.ok(Math.abs(Math.hypot(...normals.slice(3*i,3*i+3))-1)<1e-6);
    if(hair.has(i)){
      if(down>-.002)assert.ok(far(i)-R>0&&far(i)-R<.002,`the edge of the hair stands ${(1000*(far(i)-R)).toFixed(1)} mm off`);
      if(down<-.03)assert.deepEqual(p.slice(3*i,3*i+3),was.slice(3*i,3*i+3));
    }else{
      // No facet of the ball lies more than .12 mm under its surface.
      assert.ok(far(i)<R+1e-7&&far(i)>R-.00012);
      if(ears[i]===1)assert.ok(Math.abs(green-.6)<1e-9,"hair on the ear");
      else if(ears[i]===0&&down>0&&down<.002)assert.ok(green<.25,`bare skin at the edge of the hair: ${green}`);
      else if(down>.035)assert.ok(Math.abs(green-.6)<1e-6);
    }
  }
});

test("G3. Short hairs root in the scalp along the edge of the hair, lie on the head and leave the ear free",()=>{
  const zeros=n=>Array(n).fill(0),plain=cappedBall(),{p,c,faces,ears,hair,R,EDGE,EAR}=cappedBall(),old=p.length/3,scalp={};
  const normals=thinHair(p,c,zeros(4*old),faces,ears,zeros(old),scalp);
  // Asking for the scalp changes nothing of the head itself.
  assert.deepEqual(thinHair(plain.p,plain.c,zeros(4*old),plain.faces,plain.ears,zeros(old)),normals);
  assert.deepEqual([plain.p,plain.c,plain.faces],[p,c,faces]);
  const before=[p,c,normals].map(a=>a.slice()),up=new Vector3(0,0,1);
  const grow=()=>shortHairs(p,c,normals,faces,ears,scalp,()=>false,up),out=grow();
  assert.deepEqual([p,c,normals],before,"with no brow and no lid the head stays as it was");
  assert.deepEqual(grow(),out,"the same head grows the same hairs");
  // The middle of each pair of points, hair by hair.
  const going=new Set(),strands=[];
  for(let k=0;k<out.faces.length;k+=6)going.add(out.faces[k+2]);
  for(let i=0;i<out.p.length/3;i+=2){
    const at=new Vector3(...[0,1,2].map(q=>.5*(out.p[3*i+q]+out.p[3*i+3+q])));
    if(!going.has(i))strands.push([]);
    strands.at(-1).push(at);
  }
  assert.ok(strands.length>2000&&out.p.every(Number.isFinite)&&out.n.every(Number.isFinite)&&out.c.every(q=>q>=0&&q<1));
  const place=(side)=>new Vector3(side*Math.sin(EAR),0,Math.cos(EAR)),count={ear:0,other:0,edge:0,far:0};
  let rise=0,whole=0;
  for(const s of strands){
    const root=s[0],away=root.length()-R,angle=Math.acos(root.z/root.length()),way=root.clone().normalize();
    assert.ok(away>-.0004&&away<.0105,`a hair starts ${(1000*away).toFixed(2)} mm from the skin`);
    if(way.distanceTo(place(1))<.14)count.ear++;
    if(way.distanceTo(place(-1))<.14)count.other++;
    if(Math.abs(R*(angle-EDGE))<.006)count.edge++;
    if(R*(angle-EDGE)>.03)count.far++;
    let long=0;
    for(let j=0;j<s.length;j++){
      // Over the ridge where the thinned hair meets the cap a hair passes a little above it.
      const high=s[j].length()-R;
      assert.ok(high>-.0004&&high<.0115,`a hair runs ${(1000*high).toFixed(2)} mm from the skin`);
      if(j)long+=s[j].distanceTo(s[j-1]);
    }
    assert.ok(long<.026,`a hair is ${(1000*long).toFixed(1)} mm long`);
    if(s.length>2){whole++;if(s.at(-1).z>root.z)rise++}
  }
  assert.ok(count.other>20&&count.ear===0,`${count.ear} hairs root on the ear and ${count.other} at the same place on the other side`);
  assert.ok(count.edge>.3*strands.length&&count.far===0,`${count.edge} of ${strands.length} hairs root at the edge, ${count.far} far below it`);
  assert.ok(rise>.97*whole,`${whole-rise} of ${whole} hairs lie away from the tied hair`);
});

test("G3. A hair finer than half a pixel is drawn that wide and as much fainter, and comes back as it was",()=>{
  // Two hairs of one piece each, the second half as wide at its end.
  const own=[0,0,0,.00027,0,0, 0,.01,0,.00027,.01,0, .1,.2,.3,.1,.20027,.3, .11,.2,.3,.11,.200135,.3];
  const mesh=new Mesh(new BufferGeometry().setAttribute("position",new Float32BufferAttribute(own,3)),new MeshStandardMaterial());
  const at=mesh.geometry.getAttribute("position"),first=Array.from(at.array),shown=keepWhole(mesh);
  const pairs=a=>Array.from({length:a.length/6},(_,i)=>{
    const p=new Vector3().fromArray(a,6*i),q=new Vector3().fromArray(a,6*i+3);
    return {wide:p.distanceTo(q),middle:p.lerp(q,.5)};
  });
  const was=pairs(first);
  for(const least of [.0003,.0011,.004,.0008]){
    shown(least);
    const now=pairs(at.array);
    assert.ok(now[0].wide>=least&&now[0].wide<1.21*least,`${now[0].wide} m for ${least} m`);
    now.forEach((q,i)=>{
      assert.ok(Math.abs(q.wide*mesh.material.opacity/was[i].wide-1)<1e-3,"a hair covers more or less than before");
      assert.ok(q.middle.distanceTo(was[i].middle)<1e-7,"a hair moved");
    });
  }
  for(const near of [.0001,0]){
    shown(near);
    assert.deepEqual(Array.from(at.array),first);
    assert.equal(mesh.material.opacity,1);
  }
});

test("G3. Hair grip, slip and lift agree on the two probe clocks",async()=>{
  for(const folder of ["","gold","shared"]){
    const bytes=name=>{
      const b=readFileSync(join(performanceDir,folder,name));
      return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
    };
    const piece=decodePrelude(bytes("cello-prelude.bin"),true);
    if(!piece.ribbon)continue;
    assert.equal(piece.edgeStates(0),0);
    const edge=piece.transfers.flatMap(ms=>Array.from({length:216},(_,i)=>3*ms-72+i));
    assert.ok(edge.some(i=>piece.edgeStates(i)===5));
    assert.ok(edge.some(i=>[6,9].includes(piece.edgeStates(i))));
    if(piece.bridgeShare)assert.ok(edge.some(i=>[1,2,4,8].includes(piece.edgeStates(i))));
    if(!piece.edges)continue;
    const raw=bytes("cello-edges.bin");
    const tags=await readEdges(raw,piece);
    if(piece.bearing) {
      assert.ok(piece.bearing.length>100);
      for(const [index,wire] of piece.bearing) {
        assert.equal(piece.bearingAt(index),wire);
        assert.notEqual(piece.bearingAt(index-1),wire);
        assert.equal(tags[16*index]>>4,wire);
      }
    }
    assert.ok(tags.some((tag,i)=>i%16 && tag!==tags[i-i%16]));
    assert.equal(tags.find(t=>t!==0)>>4,1);
    await assert.rejects(readEdges(raw.slice(16),piece),/Incomplete/);
    tags[1]=0x15;
    await assert.rejects(readEdges(raw,piece),/another performance/);
    tags[0]=0x15;
    await assert.rejects(readEdges(raw,{...piece,edges:createHash("sha256").update(tags).digest("hex")}),/out of step/);
  }
});

test("G3. Seeking through compact probes preserves both force histories and absolute microphone time",()=>{
  for(const folder of ["","gold"]){
    const bytes=readFileSync(join(performanceDir,folder,"cello-prelude.bin"));
    const raw=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
    const full=decodePrelude(raw), compact=decodePrelude(raw,true);
    const rows=t=>[t.traction,t.load,t.slip,...t.links,...t.normalLinks,...t.velocities,
      ...t.rise,...t.bridgeRise,t.bridgeSlip,t.bridgeShare].filter(Boolean);
    const all=rows(full), local=rows(compact);
    assert.ok(compact.load.length<full.count);
    assert.deepEqual(compact.resultant,full.resultant);
    assert.deepEqual(compact.positions,full.positions);
    local.forEach((row,i)=>assert.equal(compact.peak(row),peak(all[i])));
    for(const sample of [0,72,2999,3000,3071,3072,440012,full.count-1,full.count-72,11999,11]){
      const at=compact.inspect(sample);
      const before=Math.min(sample,71),after=Math.min(full.count-sample,36);
      local.forEach((row,i)=>assert.deepEqual(row.subarray(at-before,at+after),
        all[i].subarray(sample-before,sample+after)));
      assert.equal(compact.contact(sample),full.contact(sample));
      assert.equal(compact.position(sample),full.position(sample));
    }
    if(!full.material)break;
  }
});

test("G3. A performance that arrives in parts draws each moment as the whole one does",async()=>{
  const file=(name,folder)=>new Uint8Array(readFileSync(join(performanceDir,folder,name)));
  for(const folder of ["","shared"]){
    const take=file("cello-prelude.bin",folder), player=file("cello-player.bin",folder);
    const digest=createHash("sha256").update(take).digest("hex");
    const contacts=folder ? file("cello-contacts.bin",folder) : undefined;
    const {opening,parts}=await pack(take,digest,{player,contacts}), hosted=unpack(opening);
    const whole=decodePrelude(take.slice().buffer,true), piece=decodePrelude(hosted.take,true,hosted.outline);
    // The score, the bow and the outline of the sound are there at once.
    assert.deepEqual(piece.notes,whole.notes);
    assert.deepEqual(piece.envelopes,whole.envelopes);
    assert.deepEqual(piece.resultant,whole.resultant);
    for(const sample of [0,440012,whole.count-1])assert.equal(piece.at(sample).station,whole.at(sample).station);
    assert.equal(piece.here(0),false);
    const rows=t=>[t.traction,t.load,t.slip,...t.links,...t.normalLinks,...t.velocities,
      ...t.rise,...t.bridgeRise,t.bridgeSlip,t.bridgeShare].filter(Boolean);
    const same=sample=>{
      const at=piece.inspect(sample), there=whole.inspect(sample);
      const before=Math.min(sample,71), after=Math.min(whole.count-sample,36);
      rows(piece).forEach((row,i)=>assert.deepEqual(row.subarray(at-before,at+after),
        rows(whole)[i].subarray(there-before,there+after)));
      piece.positions.forEach((row,i)=>assert.deepEqual(row.subarray(sample-before,sample+after),
        whole.positions[i].subarray(sample-before,sample+after)));
      assert.equal(piece.contact(sample),whole.contact(sample));
    };
    rows(piece).forEach((row,i)=>assert.equal(piece.peak(row),whole.peak(rows(whole)[i])));
    // In the order of a visitor who jumps about. A moment needs what lies
    // 24 ms on either side of it. Looking too early must not spoil the picture.
    const arrive=part=>piece.admit(...hosted.put(part,parts[part]));
    const jump=29*15000;
    piece.inspect(jump+5000);
    arrive(29);
    same(jump+5000);
    assert.equal(piece.here(jump+71),false);
    assert.equal(piece.here(jump+72),true);
    assert.equal(piece.here(jump+15000-73),true);
    assert.equal(piece.here(jump+15000-72),false);
    same(jump+72);same(jump+15000-73);
    // The hands go on to the row that the next part begins with.
    const row=8+new DataView(player.buffer,player.byteOffset).getUint32(4,true)+30*1000*224;
    assert.equal(Buffer.compare(new Uint8Array(hosted.player,row,224),player.subarray(row,row+224)),0);
    arrive(28);
    assert.equal(piece.here(jump),true);
    same(jump);same(jump-15000+72);
    arrive(parts.length-1);
    assert.equal(piece.here(whole.count-1),true);
    same(whole.count-1);
    assert.throws(()=>hosted.put(3,parts[3].subarray(1)),/Incomplete part/);
    parts.forEach((_,i)=>arrive(i));
    assert.equal(Buffer.compare(new Uint8Array(hosted.take),take),0);
    assert.equal(Buffer.compare(new Uint8Array(hosted.player),player),0);
    assert.equal(contacts ? Buffer.compare(new Uint8Array(hosted.contacts),contacts) : hosted.contacts,contacts ? 0 : undefined);
    if(contacts){
      const bound=await readContacts(contacts.slice().buffer,digest,whole);
      assert.ok(bound.crossings.length>10);
      assert.deepEqual(hosted.crossings,JSON.parse(JSON.stringify(bound.crossings)));
    }
  }
});

test("G3. Shared bow carries a string past the hand transfer and releases it on the probe clock",async t=>{
  const file=(name,folder="shared")=>{
    const bytes=readFileSync(join(performanceDir,folder,name));
    return bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
  };
  const wood=file("cello-prelude.bin","");
  const original=decodePrelude(wood,true);
  if(!original.material && process.env.CELLO_PERFORMANCE_DIR)return t.skip("Archived take");
  const raw=file("cello-prelude.bin"), music=decodePrelude(raw,true);
  assert.deepEqual(music.notes,original.notes);
  assert.deepEqual(music.transfers,original.transfers);
  assert.deepEqual(music.room,original.room);
  assert.equal(music.micGain/music.scalePa,original.micGain/original.scalePa);
  const loads=file("cello-contacts.bin");
  await assert.rejects(readContacts(loads,wood,music),/another performance/);
  const {shares,crossings}=await readContacts(loads,raw,music);
  assert.deepEqual(shares(0),[0,0,0,0]);
  assert.deepEqual(shares(music.count-1),[0,0,0,0]);
  assert.ok(crossings.length>0 && crossings.some(c=>c.last>=(c.ms+12)*3));
  assert.equal(crossings.some(c=>c.edge!==undefined),!!music.bridgeShare);
  for(const {from,to,target,last,edge} of crossings){
    const pair=shares(target);
    assert.ok(pair[from]>0 && pair[to]>0);
    assert.equal(pair[from]+pair[to],1);
    assert.ok(shares(last)[from]>0);
    assert.equal(shares(last+1)[from],0);
    if(edge!==undefined){
      assert.ok(shares(edge)[from]>0 && shares(edge)[to]>0);
      assert.equal(music.contact(edge),"One edge");
      const fraction=music.bridgeShare[music.inspect(edge)];
      assert.ok(fraction===0 || fraction===1);
    }
  }
  const sample=music.notes[0][0]*3;
  assert.equal(original.at(sample).bowOffset,0);
  assert.equal(music.at(sample).bowOffset,music.sharedBowOffsetsM[music.notes[0][2]]);
  assert.deepEqual(Object.keys(music.audio).sort(),Object.keys(original.audio).sort());
  for(const name of Object.keys(music.audio)){
    await verifyRecording(music,name,file(name));
    await assert.rejects(verifyRecording(music,name,file(name,"")),/another performance/);
  }
  await readModes(file("cello-modes.bin"),raw,music.count/music.rate,[3196,3164]);
  await readAir(file("cello-air-prelude.bin"),raw,music.count/music.rate);
  await readPower(file("cello-power.bin"),raw,music.count/3);
});

test("G3. Changing material preserves the score but changes fingering, forces and pressure", async t => {
  const read=(...path)=>{
    const b=readFileSync(join(performanceDir,...path));
    return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
  };
  const raw=read("cello-prelude.bin"), wood=decodePrelude(raw);
  if (!wood.material && process.env.CELLO_PERFORMANCE_DIR)
    return t.skip("Archived take predates the material comparison");
  const other=read("gold","cello-prelude.bin"), gold=decodePrelude(other);
  assert.equal(wood.material,"wood");
  assert.equal(gold.material,"gold-14k-px0314");
  assert.deepEqual(gold.notes,wood.notes);
  // The slots stay where they are. Each metal is drawn to its own thickness.
  const slots=take=>take.spans.map(([length,,station])=>[length,station]);
  assert.deepEqual(slots(gold),slots(wood));
  assert.ok(gold.spans.every(([,r],i)=>r>0 && r<wood.spans[i][1]));
  assert.deepEqual(gold.nut,wood.nut);
  assert.equal(gold.bowDistance,wood.bowDistance);
  assert.equal(gold.count,wood.count);
  // A pascal at the mic must give the same level after decoding either file.
  assert.notEqual(gold.scalePa,wood.scalePa);
  assert.equal(gold.micGain/gold.scalePa,wood.micGain/wood.scalePa);
  assert.ok(Math.max(gold.micGain,wood.micGain)*.85<1);
  assert.deepEqual(gold.tuning,[36,43,50,52]);
  assert.deepEqual(wood.stringNames,["D₃","G₂","C₂","A₃"]);
  assert.deepEqual(gold.stringNames,["D₃","G₂","C₂","E₃"]);
  // Either cello can be heard at the same microphones.
  assert.equal(gold.paired,wood.paired);
  assert.deepEqual(Object.keys(gold.audio).sort(),Object.keys(wood.audio).sort());
  for (const file of Object.keys(wood.audio)) {
    const timber=read(file), metal=read("gold",file);
    await verifyRecording(wood,file,timber);
    await verifyRecording(gold,file,metal);
    await assert.rejects(verifyRecording(gold,file,timber),/another performance/);
    await assert.rejects(verifyRecording(wood,file,metal),/another performance/);
  }
  const second=3*(gold.notes[1][0]+100);
  assert.equal(gold.at(second).label,"E♭₄");
  assert.equal(gold.at(second).stops.find(x=>x.string===3).ratio,2**(-11/12));
  assert.ok(gold.modes>0 && wood.modes>0 && gold.modes!==wood.modes);
  for (const key of ["links","normalLinks","velocities","positions"]) {
    for (const [i,v] of gold[key].entries()) {
      assert.ok(peak(v)>0 && v.some((x,j)=>Math.abs(x-wood[key][i][j])>.00001),key);
    }
  }
  const alloy=Buffer.from(read("gold","cello-bridge.bin"));
  const maple=readFileSync(new URL("../src/cello-bridge.bin",import.meta.url));
  assert.equal(alloy.toString("ascii",0,4),"BRGA");
  assert.equal(maple.toString("ascii",0,4),"BRG2");
  assert.equal(alloy.length,maple.length);
  const split=4+5180*8*4;
  for(const data of [alloy,maple]){
    assert.equal(data.toString("ascii",split,split+4),"DSP1");
    assert.equal(data.length,split+4+2868*2*8*4);
    const nodes=new Float32Array(data.buffer,data.byteOffset+split+4,2868*2*8);
    assert.ok(nodes.every(Number.isFinite));
    let fixed=0;
    for(let i=0;i<nodes.length;i+=16)if(nodes.subarray(i,i+16).every(x=>x===0))fixed++;
    assert.equal(fixed,8);
  }
  assert.notDeepEqual(alloy.subarray(split+4),maple.subarray(split+4));
  assert.notDeepEqual(alloy.subarray(4),maple.subarray(4));
  const data=read("gold","cello-air-prelude.bin");
  assert.equal((await readAir(data,other,gold.count/gold.rate)).rays.length,7);
  await assert.rejects(readAir(data,raw,wood.count/wood.rate),/another performance/);
});

test("G3. The shell map follows the direct paths with independent aperture and wideband probes", async () => {
  const take=readFileSync(join(performanceDir,"cello-prelude.bin"));
  const file=readFileSync(join(performanceDir,"cello-air-prelude.bin"));
  const data=file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength);
  const music=decodePrelude(take.buffer.slice(take.byteOffset,take.byteOffset+take.byteLength));
  const air=await readAir(data,take,music.count/music.rate);
  const meta=JSON.parse(take.subarray(8,8+take.readUInt32LE(4)));
  // Three microphones on one arc about the instrument, player and seats
  // inside the hall. The stage view draws these same coordinates.
  const {size,source,platform,panelling,microphones}=meta.room;
  assert.ok(source.every((x,i)=>x>0 && x<size[i]) && panelling>=0 && panelling<size[2]);
  assert.ok(source[0]>platform[0] && source[0]<platform[1] && source[1]>platform[2] && source[1]<platform[3]);
  const reach=microphones.map(([x,y])=>Math.hypot(x,y));
  assert.equal(microphones.length,3);
  assert.ok(reach.every(r=>Math.abs(r-reach[0])<1e-9));
  assert.ok(Math.abs(microphones[0][0]+microphones[2][0])<1e-9 && microphones[1][0]===0);
  const metal=readFileSync(join(performanceDir,"gold","cello-prelude.bin"));
  assert.deepEqual(JSON.parse(metal.subarray(8,8+metal.readUInt32LE(4))).room,meta.room);
  assert.ok(air.positions.every((mic,i)=>mic.some((p,j)=>j%2===0 && Math.abs(p-air.rays[2*i+1][j/2])>.03)));
  const grid=pressureGrid(air,[1],[-Math.PI/4,0,Math.PI/4]);
  assert.equal(air.rays.length,7);
  let distinct=false,open=false;
  for (let i=0;i<air.count;i+=1262) {
    const direct=[...grid(i,false,false)], holes=grid(i,false,true);
    for (let j=0;j<3;j++) {
      assert.ok(Math.abs(direct[j]-air.rays[2*j+1][i/2])<1e-6);
      assert.ok(Number.isFinite(air.positions[j][i]));
      if (Math.abs(holes[j])>1e-4) open=true;
      if (Math.abs(direct[j]-air.positions[j][i])>.001) distinct=true;
    }
  }
  assert.ok(open && distinct);
  // The second 4 s page overlaps the first. At its boundary the signed
  // field, 1 ms history and centred spectrum must match the unpaged take.
  const first=48000-13200, count=48000+2*13200;
  const base=8+file.readUInt32LE(4);
  const header=Buffer.from(JSON.stringify({...JSON.parse(file.subarray(8,base)),first,count}));
  const page=Buffer.concat([file.subarray(0,8),header,file.subarray(base+7*first,base+7*(first+count))]);
  page.writeUInt32LE(header.length,4);
  const slice=page.buffer.slice(page.byteOffset,page.byteOffset+page.byteLength);
  await assert.rejects(readAir(slice,take,count/12000,0),/Inconsistent/);
  const section=await readAir(slice,take,count/12000,first);
  const local=pressureGrid(air,[1],[-Math.PI/4,0,Math.PI/4]);
  assert.equal(local.rebind({...section,speed:section.speed+1}),false);
  assert.equal(local.rebind(section),true);
  for(const i of [48000,48001,95999]){
    for(const rms of [false,true])for(const isolated of [false,true])
      assert.deepEqual(local(i-first,rms,isolated),grid(i,rms,isolated));
    for(const offset of [-12000,0,12000])
      assert.deepEqual(spectrum(section,i-first+offset,1),spectrum(air,i+offset,1));
  }
  await assert.rejects(readAir(data.slice(0,-1),take,music.count/music.rate),/Inconsistent/);
});

test("G3. Mirrored listeners recover the delayed compact pressure and share the same take", async () => {
  const file = readFileSync(new URL("../src/cello-rocking.bin", import.meta.url));
  const delta = file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength);
  const [left,centre,right] = await listeningPositions(bytes,take,delta);
  assert.ok(centre.subarray(0,140).every(x => x === 0));
  assert.deepEqual(centre.subarray(140),take.pressure.subarray(0,-140));
  assert.ok(peak(left) < take.scalePa && peak(right) < take.scalePa);
  assert.ok(right.some((p,i) => Math.abs(p-centre[i]) > .01));
  assert.ok(centre.every((p,i) => Math.abs(p-(left[i]+right[i])/2) < 1e-7));
  new Uint8Array(delta)[0] ^= 1;
  await assert.rejects(listeningPositions(bytes,take,delta), /different renders/);
});

test("G5. Playback belongs to the current D3 card and projected shell", () => {
  const tools = new URL("../tools/", import.meta.url);
  const stroke = execFileSync("python3", ["-B", "-c",
    "import cello_stroke as c; print(c.stroke(), end='')"], { cwd: tools });
  const shell = new URL("../../../data/instruments/geometry/cello-castelbarco-1697-shell/", import.meta.url);
  const sha = createHash("sha256").update(stroke);
  for (const file of ["shell-assembly-h12.5-outline-r24-bem.tsv", "cello-quartet.assembly"])
    sha.update(readFileSync(new URL(file, shell)));
  assert.equal(sha.digest("hex"), take.inputSha256);
  assert.equal(take.count, 77600);
  assert.equal(take.position(53599), take.bowM.at(-1));
  assert.equal(take.position(77599), take.bowM.at(-1));
  assert.throws(() => decodeStroke(new ArrayBuffer(16)), /Invalid cello/);
});

test("G3. Only D is bowed, all four strings respond and the body rings after release", () => {
  const rms = data => Math.sqrt(data.reduce((sum, x) => sum + x*x, 0) / data.length);
  for (const trace of [take.pcm, take.pressure, take.traction, take.slip, ...take.links]) {
    assert.equal(trace.length, take.count);
    assert.ok(trace.every(Number.isFinite));
    assert.ok(rms(trace.subarray(9600, 48000)) > 0);
  }
  assert.ok(peak(take.pcm) < 1);
  for (const link of take.links.slice(1)) assert.ok(link.some((x,i) => x !== take.links[0][i]));
  const states = new Set();
  for (let i=0; i<take.count; i++) states.add(take.contact(i));
  assert.deepEqual(states, new Set(["Sliding", "Sticking", "Mixed", "Released"]));
  assert.equal(take.contact(take.count-1), "Released");
  assert.ok(take.load.subarray(55000).every(x => x === 0));
  assert.ok(take.traction.subarray(55000).every(x => x === 0));
  assert.ok(rms(take.pressure.subarray(55000, 59800)) > rms(take.pressure.subarray(-4800)));
});

test("G2. The pressure period agrees with the open string wave speed", () => {
  // Compare the observed repeat length to the flexible-string approximation
  // from Mansour's D tension, linear density and speaking length.
  const idealHz = Math.sqrt(135.9 / .00331) / (2 * .69);
  const y = take.pressure.subarray(14400, 38400);
  let error = Infinity, period = 0;
  for (let lag=250; lag<=400; lag++) {
    let sum = 0;
    for (let i=0; i<y.length-400; i++) sum += (y[i]-y[i+lag])**2;
    if (sum < error) { error = sum; period = lag; }
  }
  assert.ok(Math.abs(take.rate / period / idealHz - 1) < .01);
});
