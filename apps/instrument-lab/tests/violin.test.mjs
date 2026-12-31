import assert from "node:assert/strict";
import test from "node:test";
import {Vector3} from "three";
import {flex} from "../src/violinBridge.ts";
import {stoppedPath} from "../src/violinHands.ts";
import {barEnd,checkRecording,Cycle,Probes,PageWindow,detailPage,unpackContact,releases,volumeFlow,pairAngle,transferTime} from "../src/violinReplay.ts";

test("G3. A stereo clock belongs only to the Concert front pair",()=>{
  const h=new DataView(new ArrayBuffer(26)), m={rate:96000,samples:89977632,front:"ortf"};
  h.setUint32(0,0x664c6143);
  const mono=96000n<<44n|15n<<36n|BigInt(m.samples);
  h.setBigUint64(18,mono);
  checkRecording(h,m,1);
  assert.throws(()=>checkRecording(h,m,0),/channel/);
  h.setBigUint64(18,mono|1n<<41n);
  checkRecording(h,m,0);
  checkRecording(h,{...m,front:"pair"},0);
  assert.throws(()=>checkRecording(h,m,2),/channel/);
  assert.throws(()=>checkRecording(h,{...m,front:undefined},0),/channel/);
  assert.throws(()=>checkRecording(h,{...m,samples:m.samples-1},0),/clock/);
});

test("G3. Switch readings at a bar, inside a study and after the final lift",()=>{
  const a={bars:[0,2500,6000],cycles:[[2,288000]],rate:96000};
  const b={bars:[0,3000,7800],cycles:[[2,384000]],rate:96000,concert:true};
  assert.equal(transferTime(a,b,2.5),3);
  assert.equal(transferTime(a,b,4.25),5.4);
  assert.equal(transferTime(b,a,8.1),6.3);
  for(const n of [0,1,1700,3839]){
    const t=(288000+n)/96000;
    assert.equal(transferTime(a,{...a},t,0),t);
    const target=transferTime(a,b,t,0);
    assert.equal(target,(384000+n)/96000);
    assert.equal(transferTime(b,a,target,0),t);
  }
});

test("G3. A shared stop bends both sloping wires, never a free neighbour or a lifted span",()=>{
  const nut=new Vector3(1,0,0),bridge=new Vector3(0,1,.125);
  const finger=(t,travel,mask)=>({probe:{mask,travel,depth:.002},contact:new Vector3(.8,t,.001)});
  const digits=[finger(.5,.004,6),finger(.25,.001,4),finger(.5,.003,2),finger(.75,.003,4)];
  const hand={along:new Vector3(0,1,0),up:new Vector3(0,0,1),left:{digits}};
  const path=i=>stoppedPath(nut,bridge,i,hand);
  const open=[nut,bridge],mid=new Vector3(.5,.5,.0625-.004);
  assert.deepEqual(path(0),open);
  assert.deepEqual(path(1),[nut,mid,bridge]);
  assert.deepEqual(path(2),[nut,mid,new Vector3(.25,.75,.09375-.003),bridge]);
  assert.deepEqual(path(3),open);
  for(const f of digits)f.probe.travel=0;
  assert.deepEqual(path(2),open);
});

test("G1. Both wires in a double stop touch the same hair plane, even with different gauges",()=>{
  for(const [dx,dz,r,s] of [[.01075,-.00356,.0003405,.000132],[.01123,.00277,.0002496,.0001649]]){
    const angle=pairAngle(dx,dz,r,s);
    assert.ok(Math.abs(dz*Math.cos(angle)-dx*Math.sin(angle)+s-r)<1e-15);
  }
});
import {rose} from "../src/violinRadiation.ts";

test("G0. Adjacent pages share the crossing pose and only the final page includes decay",()=>{
  const m={bars:[0,2105,5371,8500],modes:3,samples:13500*96};
  const first=detailPage(m,0,new ArrayBuffer(538*222));
  const n=1350-537,bytes=new ArrayBuffer(n*222);
  new Float32Array(bytes,0,1)[0]=.125;
  const raw=new Uint8Array(bytes);
  raw[n*120]=255;raw[n*123]=254;raw[n*219]=240;
  const last=detailPage(m,1,bytes);
  assert.equal(first.frames.length/30-1,last.first);
  assert.deepEqual([last.frames[0],last.q[0],last.slip[0],last.levels[0]],[.125,-1,-2,240]);
  assert.equal(last.first+last.frames.length/30,1350);
  assert.throws(()=>detailPage(m,1,bytes.slice(1)),/page/);
});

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

test("G1. A cycle separates calibrated notch and seat lines without DC or cursor dependence",()=>{
  const raw=new Float32Array(3840*44+4608*48);
  for(let i=0;i<3840;i++){
    const angle=2*Math.PI*i/3840;
    raw[i*44+2]=1+.23*Math.sin(12*angle+.3);
    raw[i*44+12]=.035*Math.cos(59*angle)+.01*Math.sin(200*angle);
  }
  const cycle=new Cycle({cycles:[[91,29449920]],modes:0},0,raw);
  const force=cycle.spectrum(2),mic=cycle.spectrum(12);
  assert.equal(force,cycle.spectrum(2));
  assert.equal(force.indexOf(Math.max(...force)),11);
  assert.ok(Math.abs(force[11]-.23)<1e-7&&Math.abs(force[12]-.115)<1e-7);
  assert.ok(force[0]<1e-7&&force[58]<1e-7);
  assert.ok(Math.abs(mic[58]-.035)<1e-8&&Math.abs(mic[199]-.01)<1e-8);
  assert.ok(cycle.spectrum(14).every(v=>v===0));
});

test("G0. Adjacent bridge elements share one grid edge but keep independent colours",()=>{
  const points=[[0,0],[1,0],[1,1],[0,1]].map(([x,z])=>new Vector3(x,0,z));
  const {mesh}=flex(points,[0,1,2,0,2,3]);
  const grid=mesh.children.find(child=>child.isLineSegments);
  assert.equal(mesh.geometry.getAttribute("color").count,6);
  assert.equal(grid.geometry.index.count,10);
  assert.equal(grid.geometry.getAttribute("position"),mesh.geometry.getAttribute("position"));
  assert.ok(mesh.material.polygonOffset);
  assert.equal(grid.material.depthWrite,false);
});

test("G1. An affine displacement has the same principal strain at any display gain",()=>{
  const points=[new Vector3(1,0,0),new Vector3(3,0,1),new Vector3(2,0,4)];
  const bridge=flex(points,[0,1,2]);
  const field={meta:{modes:1,nodes:3,qscale:[1e-6]},q:new Int8Array([127,-127])};
  for(const [ux,uz,shear,expected] of [[3,0,0,3],[0,-5,0,-5],[3,-3,4,5],[0,0,4,4],[0,0,0,0],[2,2,0,2]]){
    // Shell components are (x,-z,y). Include a rigid translation and spin.
    field.bridge=points.flatMap(({x,z})=>[2+ux*x+(shear-2)*z,5-uz*z-(shear+2)*x,1]);
    for(const gain of [0,100]){
      const {value:strain,other}=bridge.update(field,0,gain,true);
      assert.ok(Math.abs(Math.abs(strain)-Math.abs(expected))<1e-10);
      assert.ok(Math.abs(strain+other-ux-uz)<1e-10);
      assert.ok(Math.abs(strain*other-ux*uz+shear*shear)<1e-10);
      let count=0;
      bridge.directions((_,{x,z},v,focus)=>{
        assert.ok(focus&&Math.abs(Math.hypot(x,z)-1)<1e-10);
        assert.ok(Math.abs(ux*x+shear*z-v*x)<1e-10);
        assert.ok(Math.abs(shear*x+uz*z-v*z)<1e-10);
        count++;
      });
      assert.equal(count,ux===uz&&!shear?0:2);
      if(!shear)assert.ok(Math.abs(bridge.update(field,1,gain,false).value+expected)<1e-10);
    }
  }
});

test("G1. A pinned bridge patch follows fixed material lines through a reversal",()=>{
  const points=[new Vector3(1,0,0),new Vector3(3,0,1),new Vector3(2,0,4)];
  const bridge=flex(points,[0,2,1]);
  const meta={modes:2,nodes:3,cycles:[[1,9000]]};
  const field={meta,bridge:[...points.flatMap(({x,z})=>[3*x+z,5*z+x,0]),
                            ...points.flatMap(({x,z})=>[x,2*z,0])]};
  const raw=new Float32Array(3840*46+4608*48);
  raw.set([1e-6,-1e-6],44);raw.set([-2e-6,1e-6],3839*46+44);
  const cycle=new Cycle(meta,0,raw);
  bridge.update(field,0,1,false,cycle.pose(9000,new Float32Array(30)).q);
  bridge.pinPeak();
  const pin=bridge.update(field,0,100,true,cycle.pose(12839,new Float32Array(30)).q);
  assert.ok(pin.locked);
  for(const [vertical,first,last] of [[false,2,-5],[true,-3,8]]){
    const {values,low,high}=bridge.history(field,cycle,pin.id,vertical);
    assert.ok(Math.abs(values[0]-first)<1e-6&&Math.abs(values[3839]-last)<1e-6);
    assert.deepEqual([low,high],vertical?[0,3839]:[3839,0]);
  }
});

test("G0. Grip gives way on the same ribbon, never across a lift or a change of string",()=>{
  const [lift,grip,near,far,other]=[0,37,38,41,54].map(unpackContact);
  assert.deepEqual(near,{owner:1,near:2,far:1});
  assert.ok(releases(grip,near)&&releases(grip,far));
  assert.ok(!releases(lift,near)&&!releases(near,grip)&&!releases(grip,other));
});

test("G0. Crossing search distinguishes a lift, a reattack and a new string",()=>{
  const probes=new Probes({pages:[]});
  const raw=new Float32Array(3840*44+4608*48);
  [37,0,37,38,0,53].forEach((tag,i)=>raw[44*i+15]=tag);
  probes.cycle=new Cycle({cycles:[[1,0]],modes:0},0,raw);
  assert.deepEqual(probes.nextCrossing(0),{from:1,to:2,at:5});
  assert.equal(probes.nextCrossing(5),undefined);
  assert.equal(probes.nextRelease(0),3);
});

test("G3. A rapid scrub skips obsolete downloads and keeps just the final neighbourhood",async()=>{
  const reads=[],shown=[];
  const pages=new PageWindow(129,async i=>{reads.push(i);return i},k=>shown.push(k),assert.fail);
  for(let i=0;i<129;i++)pages.focus(i);
  assert.deepEqual(reads,[0,1]);
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(reads,[0,1,128,127]);
  assert.deepEqual(shown,[128,127]);
  assert.equal(pages.get(1),undefined);
  assert.equal(pages.focus(128),128);
  pages.focus(39);pages.dispose();
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(shown,[128,127]);
  assert.equal(pages.get(128),undefined);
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
  // A new material can have a different modal count on the same rays.
  plot.update({meta:{...meta,modes:1},levels:[255],directivity:[0,0,0,4]},0,-1);
  assert.deepEqual(plot.reading(),{sum:1,high:4,focus:3});
});
