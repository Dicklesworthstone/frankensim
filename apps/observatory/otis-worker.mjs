// Only the tracked Otis assembly and its two gallery edits enter this view.
// Add observers to the copy in memory. All dynamics stay in AssemblyRuntime.
import {galleryEntry} from './assembly-gallery.mjs';
import {loadRuntime, transientPlan} from './assembly-runtime.mjs';

async function run(source) {
  const {dt, steps, stride, hz} = transientPlan(source);
  if (stride !== 1) throw new Error('Replay requires one sample per step.');
  const pawl = source.includes('(part "pawl"');
  const plates = pawl ? ['plate0', 'plate1', 'plate2', 'plate3'] : [];
  const loads = ['rope', ...plates].map(id => '\n  (probe "' + id + '_N" :kind field-quantity :interface "' +
    id + '" :quantity "reaction" :dims (1 1 -2 0 0 0) :sample-rate ' + hz + 'Hz)');
  const text = source.trimEnd().slice(0, -1) + loads.join('') + '\n)';
  const rt = await loadRuntime(galleryEntry('elevator'), text);
  try {
    const {probes} = JSON.parse(rt.probes());
    const channels = {fall:'m', platform_down:'m/s', rope_N:'N'};
    if (pawl) channels.turn = '1';
    for (const id of plates) channels[id + '_N'] = 'N';
    const frames = {time: new Float64Array(steps + 1)};
    const readers = Object.entries(channels).map(([name, unit]) => {
      const p = probes.find(p => p.name === name && p.unit === unit && p.len === 1);
      if (!p) throw new Error('Missing probe ' + name + ' in ' + unit);
      frames[name] = new Float64Array(steps + 1);
      return [p.offset, frames[name]];
    });
    const snap = new Float64Array(rt.snapshot_len());
    for (let i = 0; i <= steps; i++) {
      if (i) rt.step(dt);
      rt.read_probes(snap);
      frames.time[i] = rt.time_s();
      for (const [slot, values] of readers) values[i] = snap[slot];
      if (i % 512 === 0) postMessage({progress:i / steps});
    }
    postMessage({frames}, Object.values(frames).map(v => v.buffer));
  } finally { rt.free(); }
}

self.onmessage = ({data}) => run(data).catch(e => postMessage({error: e.message || String(e)}));
