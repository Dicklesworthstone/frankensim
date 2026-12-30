// Exercise all six real exports, including the split hosted trace.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync, gzipSync } from 'node:zlib';
import { Raycaster, Vector3 } from 'three';
import { fluteModel, placement } from '../src/fluteModel.ts';
import { buttonGrip } from '../src/anatomy/buttonGrip.js';
import { addPart, partFrames, traceFile, unpackHands, unpackPart } from '../src/fluteTrace.ts';
import { lipPlate, plateMode, platePair } from '../src/fluteSection.ts';
import { compatible, exposureAt, loadTrace, splitWave, studySlot, verify, unpack, pageSize, count } from '../src/fluteTrace.ts';

test('G1. The 3D clamped cover preserves the mean and effective mass from fs-duct',()=>{
  assert.equal(plateMode(1),0);
  assert.equal(plateMode(0),3);
  const n=4096;
  let mean=0,square=0;
  for(let j=0;j<n;j++){
    const r=(j+.5)/n,shape=plateMode(r);
    mean+=shape*2*r/n;
    square+=shape*shape*2*r/n;
  }
  assert.ok(Math.abs(mean-1)<1e-7);
  assert.ok(Math.abs(square-9/5)<1e-7);
});

test('G0. The scribed circles belong to the moving cover, without extra faces',()=>{
  const pair=platePair(),radius=.007;
  for(const silver of [0,1e-9,-1e-9]){
    pair.paint({radius,silver,gold:-silver});
    pair.group.updateMatrixWorld(true);
    for(const side of [-1,1])for(const r of [.25,.5,.75]){
      const x=radius*(1.23*side+r*Math.cos(.67)),z=radius*r*Math.sin(.67);
      const ray=new Raycaster(new Vector3(x,.01,z),new Vector3(0,-1,0));
      assert.equal(ray.intersectObject(pair.group,true).length,1);
    }
  }
});

test('G1. A travelling pulse, its reflection and a rigid end',()=>{
  assert.deepEqual(splitWave(50,.125,400),[50,0]);
  assert.deepEqual(splitWave(-50,.125,400),[0,-50]);
  assert.deepEqual(splitWave(100,0,400),[50,50]);
});

test('G0. Step by one capture, including at floating-point boundaries',()=>{
  for(let i=0;i<176;i++){
    assert.equal(studySlot(i/10),i);
    assert.equal(studySlot(i/10,-1),Math.max(0,i-1));
    assert.equal(studySlot(i/10,1),Math.min(175,i+1));
    assert.equal(studySlot(i/10+.09999),i);
  }
  for(let i=0;i<26086;i++)assert.equal(exposureAt(i/120),i);
});

const folder=process.env.FLUTE_PERFORMANCE_DIR;
async function exportFor(gas){
  const dir=join(folder,gas);
  const read=name=>readFileSync(join(dir,name));
  const bytes=name=>new Uint8Array(read(name)).buffer;
  const binding=JSON.parse(read('take.json')),facts=bytes('facts.json');
  await verify(facts,binding.facts,'facts');
  const data=traceFile(facts),{parts}=loadTrace(data,gas,binding);
  assert.equal(parts.count,binding.parts.length);
  for(const [i,sha] of binding.parts.entries()){
    const packed=bytes('fields-'+i+'.bin');
    await verify(packed,sha,'fields '+i);
    await addPart(new Response(packed),data,parts.ranges(i));
  }
  return {binding,data,audio:bytes('air.flac'),bytes};
}
test('G0. Five seconds of fields can be read before the rest of the performance has arrived',{skip:!folder},async()=>{
  for(const id of ['warm','study']){
    const {binding,data,bytes}=await exportFor(id),full=loadTrace(data,id,binding);
    const {frames,hz}=full.meta,{count:parts}=full.parts;
    assert.deepEqual(full.peaks(),binding.peaks);
    for(let i=0;i<parts;i++)full.admit(i);
    assert.ok(full.breath.every(Number.isFinite));
    for(const part of [0,1,parts-1]){
      const some=traceFile(bytes('facts.json')),trace=loadTrace(some,id,binding);
      await addPart(new Response(bytes('fields-'+part+'.bin')),some,trace.parts.ranges(part));
      trace.admit(part);
      const first=part*partFrames,last=part===parts-1?frames:first+partFrames;
      for(const i of [first,first+1,first+hz,last-hz,last-2,last-1]){
        assert.deepEqual(trace.frame(i/hz),full.frame(i/hz));
        assert.deepEqual(trace.shell(i),full.shell(i));
        assert.deepEqual(trace.timeline(i),full.timeline(i));
        assert.deepEqual(trace.rays(i),full.rays(i));
        assert.equal(trace.velocity(i,5),full.velocity(i,5));
      }
      trace.breath.forEach((v,k)=>assert.ok(Math.floor(k/5)<first||Math.floor(k/5)>=last?Number.isNaN(v):v===full.breath[k]));
    }
    const swapped=traceFile(bytes('facts.json')),packed=()=>new Response(bytes('fields-0.bin'));
    await assert.rejects(addPart(packed(),swapped,full.parts.ranges(parts-1)),/Oversize|Incomplete/);
    await assert.rejects(verify(bytes('fields-1.bin'),binding.parts[0],'fields'),/Wrong performance/);
  }
});
test('G0. Parts of odd and even length unpack in the original order, and a wrong length fails',async()=>{
  const packed=bytes=>new Response(gzipSync(Buffer.from(bytes)));
  for(const [planes,expected] of [[[1,3,5,2,4],[1,2,3,4,5]],[[1,3,2,4],[1,2,3,4]]]){
    const out=new Uint8Array(expected.length);
    await unpackPart(packed(planes),out);
    assert.deepEqual([...out],expected);
    await assert.rejects(unpackPart(packed(planes),new Uint8Array(expected.length-1)),/Oversize/);
    await assert.rejects(unpackPart(packed(planes),new Uint8Array(expected.length+1)),/Incomplete/);
  }
});
test('G0/G3. Finger travel agrees with the played cups through the recital and after seeks',{skip:!folder},async()=>{
  const take=await exportFor('warm'),{meta,frame}=loadTrace(take.data,'warm',take.binding);
  assert.ok(take.binding.hand,'build the recital from the current player');
  const path=join(folder,'assets','hands-'+take.binding.hand.slice(0,16)+'.bin');
  const bytes=new Uint8Array(readFileSync(path)).buffer;
  await verify(bytes,take.binding.hand,path);
  const pose=await unpackHands(bytes,meta.samples);
  assert.equal(pose.intakes.length,29);
  assert.ok(pose.closures.length>300);
  for(const ms of pose.closures){
    const s=pose(ms*48);
    assert.ok(s[50]>0&&s[54]>0);
    assert.equal(s[62],0);
    assert.equal(s[51],0);
    assert.equal(s[57],0);
    const release=pose.releases.get(ms);
    assert.ok(release>ms&&release<=ms+90);
    for(let t=ms;t<release;t++)assert.equal(pose(t*48)[57],0);
    const open=pose(release*48);
    assert.ok(!open[54]&&open[51]>0&&open[57]>0&&open[62]>0);
  }
  for(const ms of pose.intakes){
    const s=pose(ms*48);
    assert.ok(s[50]<0&&s[55]>0&&s[56]>0&&s[62]>0&&s[63]>0);
    assert.equal(s[57],0);
    assert.ok(pose((ms+25)*48)[58]>pose((ms-25)*48)[58]);
  }
  const model=fluteModel(meta),fit=buttonGrip(placement);
  const initial=pose(0),rest=fit(model.contacts(initial));
  let free=0,pressed=0;
  for(let i=meta.frames-1;i>=0;i--){
    const f=frame(i/120),state=pose(i*400);
    assert.ok(Math.abs(state[58]-state[60]-state[61])<1.6e-6);
    assert.ok(state[52]>0&&state[66]>0&&state[67]>0);
    for(const [axis,k] of [[0,2],[1,3],[2,5],[3,6],[5,9],[6,10],[7,11],[8,12]]){
      const stroke=state[5*axis+1],open=f.keys[k];
      // 1 µm stroke coding, 16-bit cover coding, 3 mm full throw.
      assert.ok(Math.abs(stroke/.003-(k===12?open:1-open))<.00019);
    }
    if(i%120===0){
      model.update(f,0);
      const {poses}=fit(model.contacts(state));
      poses.forEach((p,j)=>{
        assert.deepEqual(p.joints[0],rest.poses[j].joints[0]);
        assert.ok(p.error<.001);
        if(p.indent>0&&p.pressure>0)pressed++;
        if(!p.pressure&&p.d&&p.indent===0)free++;
      });
    }
  }
  assert.ok(pressed&&free);
  assert.deepEqual(pose(0),initial);
});

test('G0. Jet has one surface at the plate rim, cut wall and converging air traces',{skip:!folder},async()=>{
  const {data,binding}=await exportFor('warm');
  const {meta,frame}=loadTrace(data,'warm',binding);
  const model=fluteModel(meta),f=frame(1.36);
  const top=meta.bore[0]+meta.metal.gauge+.0048123;
  function hits(origin,direction,far){
    const ray=new Raycaster(new Vector3(...origin),new Vector3(...direction).normalize(),0,far);
    const visible=[];
    model.body.traverseVisible(o=>{if(o.isMesh)visible.push(o);});
    return ray.intersectObjects(visible,false).length;
  }
  // Halfway through the 0.64 mm plate, look outwards from the opening.
  model.update({...f,speed:0},2,false);
  model.body.updateMatrixWorld(true);
  for(const a of [.37,1.7,2.5,3.34,4.41,5.79]){
    const x=5.9244*Math.cos(a),z=4.937*Math.sin(a);
    assert.equal(hits([0,top-.000037*z*z-.00032,0],[x,0,z],.001*Math.hypot(x,z)+.0001),1);
  }
  // Trace through the three chased lines, stopping before the underside.
  const plate=lipPlate(meta.bore[0]*1000,meta.metal.gauge*1000);
  for(const radius of [.084,.884,.934]){
    const {x,y,z}=plate(.343,radius);
    assert.equal(hits([x*.001,(y+.1)*.001,z*.001],[0,-1,0],.00025),1);
  }
  model.update({...f,speed:0},2,true);
  model.body.updateMatrixWorld(true);
  for(const z of [-.00512,.00512]){
    const y=Math.sqrt((meta.bore[0]+meta.metal.gauge/2)**2-z*z);
    assert.equal(hits([.001,y,z],[-1,0,0],.00101),1);
  }
  assert.equal(hits([.001,top-.0002,0],[-1,0,0],.00101),0);
  // Stop just behind the centreline, in front of the translucent jet.
  model.update({...f,eta:[-.00007,.00007]},2,true);
  model.body.updateMatrixWorld(true);
  const slope=33*Math.PI/180,distance=.93*f.reach;
  const y=top-.000037*4.937**2+distance*Math.sin(slope)-f.offset*Math.cos(slope);
  const z=-.004937+distance*Math.cos(slope)+f.offset*Math.sin(slope);
  assert.equal(hits([.001,y,z],[-1,0,0],.00096),1);
  assert.ok(model.flight(f,1,f.offset).distanceTo(model.edge)<1e-10);
  assert.ok(Math.abs(model.flight(f).distanceTo(model.flight(f,1))-1000*f.reach)<1e-10);
});

test('G5. An Allemande exposure belongs to one performance and room',{skip:!folder},async()=>{
  const warm=await exportFor('warm'),cold=await exportFor('cold');
  const a=loadTrace(warm.data,'warm',warm.binding);
  const b=loadTrace(cold.data,'cold',cold.binding);
  for(const t of [a,b])for(let i=0;i<t.parts.count;i++)t.admit(i);
  compatible(a.meta,b.meta);
  assert.equal(a.meta.jetLaw,'shear');
  assert.equal(a.meta.articulation.length,a.meta.notes.length);
  assert.equal(a.meta.articulation.slice(2,5),'--d');
  assert.throws(()=>compatible(a.meta,{...b.meta,articulation:undefined}),/Unpaired/);
  for(let i=0;i<a.meta.notes.length;i++){
    if(a.meta.articulation[i]!=='-')continue;
    const [ms]=a.meta.notes[i];
    assert.equal(ms,a.meta.notes[i-1][1]);
    assert.ok(a.frame(ms/1000).pressure>0);
  }
  assert.throws(()=>compatible(a.meta,{...b.meta,jetLaw:'footprint'}),/Unpaired/);
  assert.throws(()=>compatible(a.meta,{...b.meta,length:b.meta.length+.001}),/Unpaired/);
  assert.throws(()=>compatible(a.meta,{...a.meta,study:true,gas:b.meta.gas}),/Unpaired/);
  const missing=warm.binding.pages.slice(0,-1);
  assert.throws(()=>loadTrace(warm.data,'warm',{...warm.binding,pages:missing}),/Mismatched/);
  for(const t of [warm,cold]){
    await verify(t.data,t.binding.data,'probes');
    await verify(t.audio,t.binding.audio,'audio');
    for(const m of t.binding.mics.slice(1))await verify(t.bytes(m.name),m.audio,m.name);
  }
  assert.deepEqual(a.meta.notes,b.meta.notes);
  assert.equal(a.meta.controls,b.meta.controls);
  assert.equal(a.meta.room,b.meta.room);
  assert.equal(a.meta.samples,b.meta.samples);
  assert.throws(()=>compatible(a.meta,{...b.meta,intake:'other'}),/Unpaired/);
  const d=a.meta.notes.find(n=>n[3]===12);
  const breath=a.frame(d[1]/1000+.14);
  assert.equal(breath.pressure,0);
  assert.ok(breath.intake>1);
  assert.equal(breath.intake,b.frame(d[1]/1000+.14).intake);
  assert.equal(a.frame(0).pressure,0);
  assert.equal(a.frame(1000).index,a.meta.frames-1);
  for(const [start,end] of a.meta.notes){
    const s=(start+end)/2000;
    const left=a.frame(s),right=b.frame(s);
    assert.equal(left.index,Math.floor((start+end)*120/2000));
    assert.equal(left.pressure,right.pressure);
    assert.deepEqual(left.keys,right.keys);
    assert.ok(left.speed>right.speed);
    assert.ok(Math.max(...left.rms)>0);
  }
  const [on,off]=a.meta.notes[0];
  assert.notDeepEqual(a.frame((on+off)/2000).wave,b.frame((on+off)/2000).wave);
  assert.throws(()=>loadTrace(cold.data,'warm',warm.binding),/Mismatched/);
  assert.throws(()=>loadTrace(warm.data.slice(0,-2),'warm',warm.binding),/Mismatched/);
  await assert.rejects(verify(cold.audio,warm.binding.audio,'audio'),/Wrong performance/);
  new Uint8Array(warm.data)[warm.data.byteLength-1]^=1;
  await assert.rejects(verify(warm.data,warm.binding.data,'probes'),/Wrong performance/);
});

test('G3. Live probes follow the audio clock through page boundaries, seeks and loops',{skip:!folder},async()=>{
  for(const id of ['warm','study']){
    const {data,binding}=await exportFor(id);
    const take=loadTrace(data,id,binding);
    const {frames,hz,playback}=take.meta;
    const tolerance=playback.slice(0,5).reduce((a,b)=>a+b,0)*.51;
    function snapshot(i){
      const {index}=take.frame(i/hz);
      const {start,power,waves}=take.timeline(index);
      const row=index-start;
      assert.ok(row>=0&&row<hz);
      const [duct,jet,inertia,radiation,separation]=power.map(p=>p[row]);
      assert.ok(Math.abs(duct+jet-inertia-radiation-separation)<=tolerance);
      const rms=waves.map(p=>p.slice(33*row,33*(row+1)));
      assert.ok(rms.every(p=>p.length===33&&p.every(x=>x>=0)));
      return {jet,rms,v:take.velocity(index,5),rays:take.rays(index).map(a=>a.slice())};
    }
    const a=snapshot(300);
    assert.ok(a.jet>0&&a.rms.every(p=>p.some(x=>x>0))&&Math.abs(a.v)>0);
    assert.deepEqual(a.rays,snapshot(303).rays);
    const b=snapshot(304);
    for(const key of ['jet','rms','v','rays'])assert.notDeepEqual(a[key],b[key]);
    for(const i of [359,360,frames-1,0])snapshot(i);
    assert.deepEqual(snapshot(300),a);
  }
});

test('G3. Change the stock at fixed geometry, gas and gestures',{skip:!folder},async()=>{
  for(const [left,right] of [['warm','gold'],['cold','ice'],['study','sweep']]){
    const ag=await exportFor(left),au=await exportFor(right);
    const a=loadTrace(ag.data,left,ag.binding),b=loadTrace(au.data,right,au.binding);
    compatible(a.meta,b.meta);
    for(const t of [ag,au]){
      await verify(t.data,t.binding.data,'trace');
      for(const m of t.binding.mics)await verify(t.bytes(m.name),m.audio,m.name);
    }
    for(const k of ['gas','bore','length','holes','notes','windows','controls','samples','fullScale'])
      assert.deepEqual(a.meta[k],b.meta[k]);
    for(const k of ['sheet','motion','pcm','audio','data'])assert.notEqual(ag.binding[k],au.binding[k]);
    const s=a.meta.metal,g=b.meta.metal;
    assert.equal(s.gauge,g.gauge);
    assert.ok(Math.abs(g.blankKg/s.blankKg-13600/10492)<1e-8);
    assert.ok(g.ringHz<s.ringHz);
    for(const trace of [a,b]){
      const time=trace.peak(3);
      assert.ok(time>0);
      assert.equal(trace.peak(15),null); // open foot throughout Bach and study
      const i=trace.frame(time).index;
      assert.equal(time,i/trace.meta.hz);
      const shell=trace.shell(i);
      assert.equal(shell.length,49);
      assert.ok(Math.abs(shell[33+3])>0);
      assert.notDeepEqual(a.shell(i),b.shell(i));
      assert.ok(Math.abs(shell[36])>=Math.abs(trace.shell(i-1)[36]));
    }
    assert.throws(()=>loadTrace(au.data,left,au.binding),/Mismatched/);
    assert.throws(()=>loadTrace(au.data,right,{...au.binding,card:ag.binding.card}),/Mismatched/);
    assert.throws(()=>loadTrace(au.data,right,{...au.binding,motion:ag.binding.motion}),/Mismatched/);
    assert.deepEqual(a.meta.mics[3].angles,a.meta.mics[0].angles);
    assert.notEqual(a.meta.mics[3].pcm,a.meta.mics[0].pcm);
    await assert.rejects(verify(au.audio,ag.binding.audio,'mic'),/Wrong performance/);
    await assert.rejects(verify(au.bytes(au.binding.pages[0].name),ag.binding.pages[0].sha,'lens'),/Wrong performance/);
  }
});

test('G3. The same gesture can sustain two modes. Match each capture to its own page',{skip:!folder},async()=>{
  for(const gas of ['study','warm','cold','sweep','gold','ice']){
    const t=await exportFor(gas),{frame,meta}=loadTrace(t.data,gas,t.binding);
    const read=async i=>{
      const page=meta.pages[Math.floor(i/pageSize)],encoded=t.bytes(page.name);
      await verify(encoded,page.sha,page.name);
      const raw=new Uint8Array(gunzipSync(encoded)).buffer;
      assert.throws(()=>unpack(raw.slice(8),page,0,0),/Truncated/);
      return unpack(raw,page,i%pageSize,meta.windows[i]);
    };
    if(meta.study){
      const notes=[];
      for(const i of [26,102]){
        const lens=await read(i);
        assert.equal(lens.edge.length,4608);
        for(let s=0;s<count;s++)assert.equal(lens.edge[4*s+3],lens.at(45,s));
        assert.ok(lens.crossings.length>=12);
        for(const t of lens.crossings){
          const diff=j=>lens.edge[j]-lens.control(4,j>>2);
          assert.ok(diff(t)*diff(t-1)<0);
          assert.equal(lens.inspect(frame(i/10),t>>2,meta,t%4).jet[12],lens.edge[t]);
        }
        const f=lens.inspect(frame(i/10),288,meta);
        notes.push(f);
        assert.equal(f.pressure,700);
        assert.equal(f.jet.length,13);
        assert.equal(f.velocity.length,33);
        assert.ok(Math.max(...f.velocity.map(Math.abs))>.01);
        assert.ok(f.velocity.every((v,j)=>v===lens.at(71+j,288)));
        const q=lens.channels[51];
        assert.ok(Math.min(...q)<0&&Math.max(...q)>0);
        assert.ok(lens.channels[50].every(x=>x>=0));
      }
      const [a,b]=notes;
      for(const key of ['keys','height','span','reach','offset'])assert.deepEqual(a[key],b[key]);
      assert.ok(a.rms[31]>4*b.rms[31]);
      assert.ok(Math.abs(meta.pitch[102]-2*meta.pitch[26])<8);
      for(let j=0;j<15;j++){
        assert.ok(Math.abs(meta.pitch[95+j]-2*meta.pitch[19+j])<8);
      }
      assert.ok(Math.abs(meta.pitch[130]-meta.pitch[26])<8);
      assert.ok(Math.abs(frame(13).reach-a.reach-.00025)<1e-6);
    }else{
      for(const j of [0,63,64,meta.notes.length-1]){
        const [start,end]=meta.notes[j];
        const attack=await read(2*j),core=await read(2*j+1);
        assert.equal(attack.startMs,start);
        assert.equal(core.startMs+12,Math.floor((start+end)/2));
        assert.equal(core.at(45,287),core.inspect(frame(core.startMs/1000),287,meta).jet[12]);
      }
    }
  }
});
