// Supply both real exports. No fixtures stand in for the solved fields.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { loadTrace, verify, unpack } from '../src/fluteTrace.ts';

const folder=process.env.FLUTE_PERFORMANCE_DIR;
function exportFor(gas){
  const dir=join(folder,gas);
  const read=name=>readFileSync(join(dir,name));
  const bytes=name=>new Uint8Array(read(name)).buffer;
  return {binding:JSON.parse(read('take.json')),data:bytes('air.bin'),audio:bytes('air.flac'),bytes};
}
test('G5. An Allemande exposure belongs to one performance and room',{skip:!folder},async()=>{
  const warm=exportFor('warm'),cold=exportFor('cold');
  const a=loadTrace(warm.data,'warm',warm.binding);
  const b=loadTrace(cold.data,'cold',cold.binding);
  for(const t of [warm,cold]){
    await verify(t.data,t.binding.data,'probes');
    await verify(t.audio,t.binding.audio,'audio');
    for(const m of t.binding.mics.slice(1))await verify(t.bytes(m.name),m.audio,m.name);
  }
  assert.deepEqual(a.meta.notes,b.meta.notes);
  assert.equal(a.meta.controls,b.meta.controls);
  assert.equal(a.meta.room,b.meta.room);
  assert.equal(a.meta.samples,b.meta.samples);
  assert.equal(a.frame(0).pressure,0);
  assert.equal(a.frame(1000).index,a.meta.frames-1);
  for(const [start,end] of a.meta.notes){
    const s=(start+end)/2000;
    const left=a.frame(s),right=b.frame(s);
    assert.equal(left.index,Math.floor(s*120));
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

test('G3. The same gesture can sustain two modes. Match each capture to its own page',{skip:!folder},async()=>{
  for(const gas of ['study','warm','cold']){
    const t=exportFor(gas),{frame,meta}=loadTrace(t.data,gas,t.binding);
    const read=async i=>{
      const page=meta.pages[Math.floor(i/128)],encoded=t.bytes(page.name);
      await verify(encoded,page.sha,page.name);
      const raw=new Uint8Array(gunzipSync(encoded)).buffer;
      assert.throws(()=>unpack(raw.slice(8),page,0,0),/Truncated/);
      return unpack(raw,page,i%128,meta.windows[i]);
    };
    if(meta.study){
      const notes=[];
      for(const i of [26,102]){
        const lens=await read(i);
        const f=lens.inspect(frame(i/10),288,meta);
        notes.push(f);
        assert.equal(f.pressure,700);
        assert.equal(f.jet.length,13);
        const q=lens.channels[51];
        assert.ok(Math.min(...q)<0&&Math.max(...q)>0);
        assert.ok(lens.channels[50].every(x=>x>=0));
      }
      const [a,b]=notes;
      for(const key of ['keys','height','span','reach','offset'])assert.deepEqual(a[key],b[key]);
      assert.ok(a.rms[31]>4*b.rms[31]);
      assert.ok(Math.abs(meta.pitch[102]-2*meta.pitch[26])<8);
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
