// Supply both real exports. No fixtures stand in for the solved fields.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { loadTrace, verify } from '../src/fluteTrace.ts';

const folder=process.env.FLUTE_PERFORMANCE_DIR;
function exportFor(gas){
  const dir=join(folder,gas);
  const read=name=>readFileSync(join(dir,name));
  const bytes=name=>new Uint8Array(read(name)).buffer;
  return {binding:JSON.parse(read('take.json')),data:bytes('air.bin'),audio:bytes('air.flac')};
}
test('G5. An Allemande exposure belongs to one performance and room',{skip:!folder},async()=>{
  const warm=exportFor('warm'),cold=exportFor('cold');
  const a=loadTrace(warm.data,'warm',warm.binding);
  const b=loadTrace(cold.data,'cold',cold.binding);
  for(const t of [warm,cold]){
    await verify(t.data,t.binding.data,'probes');
    await verify(t.audio,t.binding.audio,'audio');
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
  assert.notDeepEqual(a.frame(1).wave,b.frame(1).wave);
  assert.throws(()=>loadTrace(cold.data,'warm',warm.binding),/Mismatched/);
  assert.throws(()=>loadTrace(warm.data.slice(0,-2),'warm',warm.binding),/Mismatched/);
  await assert.rejects(verify(cold.audio,warm.binding.audio,'audio'),/Wrong performance/);
  new Uint8Array(warm.data)[warm.data.byteLength-1]^=1;
  await assert.rejects(verify(warm.data,warm.binding.data,'probes'),/Wrong performance/);
});
