import {test} from 'node:test';
import assert from 'node:assert/strict';
import {spectrum, envelopeIndices, nearest, nearestPair, format, axisTicks} from '../visuals.mjs';
import {parseCSV, toCSV, validateSnapshot} from '../protocol.mjs';
test('Hann FFT preserves physical amplitude and frequency; silence stays zero', () => {
  const count = 1024, rate = 16000, amplitude = 0.003, bin = 32;
  const samples = Array.from({length:count}, (_, i) => amplitude * Math.sin(2*Math.PI*bin*i/count));
  const result = spectrum(samples, rate);
  const peak = result.y.indexOf(Math.max(...result.y));
  assert.equal(result.x[peak], 500);
  assert.ok(Math.abs(result.y[peak] - amplitude) < 1e-8);
  assert.equal(Math.max(...spectrum(samples.map(()=>0),rate).y),0);
  assert.equal(spectrum([1,2,3],rate),null);
});
test('FFT uses actual record length for coherent gain, including non-power-of-two records', () => {
  const result = spectrum(Array(800).fill(0.025),16000);
  assert.equal(result.x.length,513);
  assert.ok(Math.abs(result.y[0]-.025)<1e-14);
  assert.equal(result.x.at(-1),8000);
});
test('pixel envelope retains narrow positive and negative extrema in temporal order', () => {
  const x = Array.from({length:1000},(_,i)=>i), y = x.map(()=>0); y[7]=10; y[9]=-11; y[996]=20;
  const indices = envelopeIndices(x,y,0,999,20);
  assert.ok(indices.includes(7)); assert.ok(indices.includes(9)); assert.ok(indices.includes(996));
  assert.ok(indices.every((v,i)=>i===0||v>indices[i-1]));
  assert.ok(indices.length<=42);
  assert.ok(envelopeIndices(x,y,100,200,20).every(i=>i>=100&&i<=200));
});
test('cursor selection clamps safely to actual sample indices', () => {
  const x=[0,.001,.007,.01];
  assert.equal(nearest(x,-1),0); assert.equal(nearest(x,1),3); assert.equal(nearest(x,.005),2);
  assert.equal(nearest(x,.001),1); assert.equal(format(undefined),'—');
});
test('five axis ticks remain distinct for small excursions about a nonzero baseline', () => {
  for (const [first,last] of [[300.0054,299.9995], [299.93,300.76], [6.7e-5,6.701e-5], [101327,101325]]) {
    const labels = axisTicks(first,last);
    assert.equal(new Set(labels).size,5);
    labels.forEach((s,i) => assert.ok(Math.abs(Number(s)-(first+i*(last-first)/4))<Math.abs(last-first)/20));
  }
});
test('plot picking distinguishes both passes through a loop and stays on the current run and time window', () => {
  const line = {x:[0,.1,.3,.5,.7], pair:[3,2,1,2,3], y:[0,1,2,-1,0]};
  const lines = [line, {...line, y:[0,1,2,-1.1,0], dashed:true}];
  const pick = (a,b,t,range=[0,.7]) => nearestPair(lines, range, t, (x,y) => (x-a)**2+(y-b)**2);
  assert.equal(pick(2,1,.4),.1);
  assert.equal(pick(2,-1,.1),.5);
  assert.equal(pick(3,0,.5),.7);
  assert.equal(pick(3,0,.1),0);
  assert.equal(pick(2,-1,.1,[.1,.3]),.1);
  assert.equal(pick(2,0,.1,[.2,.25]),null);
  assert.equal(nearestPair(lines.slice(1),[0,.7],0,()=>0),null);
});
test('CSV exports disambiguate duplicate display labels without dropping or rounding samples', () => {
  const s=parseCSV('time_s,a_pa,b_pa\n0,1e-8,-2\n1,3,-4');
  s.traces.series.forEach(c=>c.label='identical');
  const result=parseCSV(toCSV(validateSnapshot(s)));
  assert.deepEqual(result.traces.series.map(c=>c.values),[[1e-8,3],[-2,-4]]);
  assert.deepEqual(result.traces.series.map(c=>c.unit),['Pa','Pa']);
  s.traces.series[0].label='x'.repeat(100);
  assert.deepEqual(parseCSV(toCSV(s)).traces.series[0].values,[1e-8,3]);
});
