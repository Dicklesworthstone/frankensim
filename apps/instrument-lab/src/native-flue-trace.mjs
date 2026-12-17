// Wind aperture flows, reed blade positions and material string connection
// forces use the solver clock before audio observation.
import {hannBands} from './native-wave.mjs';

export const FLUE_LIMIT = 32 * 1024 * 1024;
export const FLUE_RESULT = 'frankensim-native-flue-v1';
export const REED_RESULT = 'frankensim-native-reed-v1';
export const BRIDGE_RESULT = 'frankensim-native-bridge-force-v1';
const work = 'inlet_m3_s inlet_pa cut_m3_s volume_pa jet_pa noise_pa contraction_pa inertia_pa load_pa mouth_storage_change_j radiation_j numerical_j bore_inlet_work_j bore_storage_change_j interior_loss_j terminal_loss_j coupled_terminal_work_j driven_work_j';
const fields = ['eta_m', 'offset_m', ...work.split(' ')];

export function flueTracePlan(source, decimate) {
  if (!source.startsWith('frankensim-flue-performance-v1\n') || decimate)
    throw new Error('Use a flue v1 performance without additional decimation to record mouth work.');
  const clock = /^clock[ \t]+(\d+)[ \t]+48000[ \t]*$/m.exec(source);
  const rate = Number(clock?.[1]), samples = Number(/^output[ \t]+(\d+)[ \t]/m.exec(source)?.[1]);
  if (!Number.isSafeInteger(rate) || rate <= 0 || rate % 48000 || !Number.isSafeInteger(samples) || samples < 1)
    throw new Error('The flue trace needs a mechanical clock, 48000 Hz output and a sample count.');
  const rows = samples * (rate / 48000);
  const apertures = 1 + (source.match(/^(?:outlet|mouth_radiation)[ \t]/gm)?.length ?? 0);
  if (rows * (apertures + fields.length) * 8 >= FLUE_LIMIT)
    throw new Error('The flue trace exceeds 32 MiB. Shorten the output window or render without capture.');
  return {kind:'flue', rate, rows, samples};
}

// The reed tap has no header. Never infer its rate from the observed WAV.
export function reedTracePlan(source, decimate) {
  const clock = /^frankensim-reed-performance-v1\r?\naudio[ \t]+(\d+)[ \t]+(\d+)[ \t]/.exec(source);
  const rate = Number(clock?.[1]), rows = Number(clock?.[2]), ratio = rate / 48000;
  if (!Number.isInteger(ratio) || ratio < 1 || ratio > 4 || !Number.isSafeInteger(rows)
      || rows < 1 || rows % ratio || Boolean(decimate) !== (ratio > 1))
    throw new Error('Reed capture needs a reed v1 card and complete 48 kHz output frames. Select decimation only above 48 kHz.');
  // Two signed f64 values in Rust scientific notation plus space and LF.
  if (rows * 50 > FLUE_LIMIT) throw new Error('The reed trace could exceed 32 MiB. Shorten the performance or disable capture.');
  return {kind:'reed', rate, rows, samples:rows / ratio};
}

// material_strings --bridge-force reports accepted steps, numbered from one.
// The TSV has neither a sample rate nor a mapping from connections to strings.
export function bridgeTracePlan(source, decimate) {
  const audio = /^frankensim-material-strings-v[123]\r?\n[ \t]*audio[ \t]+(\d+)[ \t]+(\d+)[ \t]/.exec(source);
  const rate = Number(audio?.[1]), rows = Number(audio?.[2]);
  const outputRate = decimate ? 48000 : rate, ratio = rate / outputRate;
  if (!Number.isSafeInteger(rate) || rate < 1 || rate > 384000 || !Number.isSafeInteger(rows)
      || rows < 1 || rows > rate * 600 || !Number.isInteger(ratio) || (decimate && ratio <= 1) || rows % ratio)
    throw new Error('Force capture needs a material-string audio clock and complete output frames.');
  if (rows * 8 > FLUE_LIMIT) throw new Error('Shorten the performance to record forces within 32 MiB.');
  return {kind:'bridge', rate, rows, outputRate, samples:rows / ratio};
}

export function readBridgeTrace(bytes, {rate, rows}) {
  const end = bytes.indexOf(10);
  if (end < 0 || end > 16384 || bytes.length > FLUE_LIMIT)
    throw new Error('Expected a connection force TSV up to 32 MiB.');
  const text = new TextDecoder('utf-8', {fatal:true, ignoreBOM:true}).decode(bytes);
  const [sample,...names] = text.slice(0,end).split('\t');
  if (sample !== 'sample' || !names.length || names.some((n,i) => n !== `connection_${i}_n`))
    throw new Error('Expected numbered connection forces in native network order.');
  const stride = names.length * 8;
  if (rows * stride > FLUE_LIMIT) throw new Error('The decoded force samples exceed 32 MiB.');
  const data = new DataView(new ArrayBuffer(rows * stride));
  const column = /\t(-?\d(?:\.\d+)?e-?\d+)/y;
  let pos = end + 1;
  for (let i = 0; i < rows; i++) {
    const id = String(i + 1);
    if (!text.startsWith(id,pos)) throw new Error('Expected force sample ' + id + '.');
    column.lastIndex = pos + id.length;
    for (let j = 0; j < names.length; j++) {
      const force = Number(column.exec(text)?.[1]);
      if (!Number.isFinite(force)) throw new Error(`Invalid connection ${j} force at sample ${id}.`);
      data.setFloat64(i * stride + j * 8, force, true);
    }
    pos = column.lastIndex;
    if (text[pos++] !== '\n') throw new Error('Unexpected column or missing line end at force sample ' + id + '.');
  }
  if (pos !== text.length) throw new Error('Extra data after the declared force samples.');
  const channels = names.map((_,i) => ({name:'Connection ' + i, unit:'N', scale:1}));
  return {kind:'bridge', bytes, rate, rows, data, stride, channels, header:`bridge ${rate} ${rows} ${names.length}`};
}

export function readReedTrace(bytes, plan) {
  const {rate, rows} = plan;
  if (!bytes.length || bytes.length > FLUE_LIMIT || rows * 50 > FLUE_LIMIT)
    throw new Error('Expected a nonempty reed trace up to 32 MiB.');
  const text = new TextDecoder('utf-8', {fatal:true, ignoreBOM:true}).decode(bytes);
  const pair = /(-?\d(?:\.\d+)?e-?\d+) (-?\d(?:\.\d+)?e-?\d+)\n/y;
  const data = new DataView(new ArrayBuffer(rows * 16));
  for (let i = 0; i < rows; i++) {
    const match = pair.exec(text);
    const opening = Number(match?.[1]), velocity = Number(match?.[2]);
    if (!Number.isFinite(opening) || !Number.isFinite(velocity))
      throw new Error('Expected opening and velocity at reed frame ' + i + '.');
    data.setFloat64(i * 16, opening, true);
    data.setFloat64(i * 16 + 8, velocity, true);
  }
  if (pair.lastIndex !== text.length) throw new Error('Extra data after the declared reed frames.');
  return {kind:'reed', bytes, rate, rows, data, stride:16, header:`reed ${rate} ${rows}`,
    channels:[{name:'Blade opening', unit:'mm', scale:1000}, {name:'Blade velocity', unit:'m/s', scale:1}]};
}

export function readFlueTrace(bytes, plan) {
  if (!bytes.length || bytes.length > FLUE_LIMIT) throw new Error('Choose a nonempty .flows file up to 32 MiB.');
  const prefix = new TextDecoder().decode(bytes.subarray(0, 16384));
  const end = prefix.indexOf('\ndata\n');
  if (end < 0 || /[^\x20-\x7e\n]/.test(prefix.slice(0,end))) throw new Error('Missing native flue trace header.');
  const header = prefix.slice(0,end), offset = end + 6;
  const lines = header.split('\n');
  if (lines[0] !== 'frankensim-aperture-flows-v3')
    throw new Error('Capture a v3 trace using --aperture-flows FILE --mouth-work.');
  const rate = Number(/^mechanics_rate_hz (\d+)$/.exec(lines[1])?.[1]);
  const rows = Number(/^window_frames (\d+)$/.exec(lines[3])?.[1]);
  if (lines[2] !== 'output_rate_hz 48000' || !Number.isSafeInteger(rate) || rate <= 0 || rate % 48000
      || !Number.isSafeInteger(rows) || rows <= 0 || rows % (rate / 48000)
      || (plan && (plan.rows !== rows || plan.rate !== rate)))
    throw new Error('Flue trace clock or window disagrees with the 48 kHz performance.');
  const channels = [];
  let i = 4;
  while (lines[i]?.startsWith('aperture ')) {
    const m = /^aperture (outlet|mouth) node (\d+) center_m (\S+) (\S+)$/.exec(lines[i++]);
    if (!m || !Number.isFinite(Number(m[3])) || !Number.isFinite(Number(m[4]))) throw new Error('Invalid aperture.');
    channels.push({name:m[1] + ' ' + m[2] + ' outward', unit:'mL/s', scale:1e6});
  }
  if (!channels.length || lines.length !== i + 6
      || lines[i] !== 'values outward_volume_flow_m3_s f64le aperture_order_per_mechanical_frame'
      || lines[i+1] !== 'labium values eta_m offset_m f64le after_apertures_per_mechanical_frame'
      || !lines[i+2].startsWith('labium cut_half_width_m ') || !lines[i+3].startsWith('labium forced_jet_half_width_m ')
      || lines[i+4] !== 'work f64le after_labium_per_mechanical_frame inlet_positive_into_bore'
      || lines[i+5] !== 'work values ' + work) throw new Error('Unexpected flue channel order or units.');
  for (const key of fields) {
    const [unit, scale] = key.endsWith('_m3_s') ? ['mL/s',1e6] : key.endsWith('_m') ? ['mm',1000]
      : key.endsWith('_pa') ? ['Pa',1] : ['µJ',1e6];
    const name = key === 'eta_m' ? 'jet displacement' : key === 'offset_m' ? 'jet offset'
      : key.replace(/_(m3_s|pa|j)$/, '').replaceAll('_',' ') + (unit === 'Pa' ? ' pressure' : unit === 'mL/s' ? ' flow' : '');
    channels.push({name, unit, scale});
  }
  const stride = channels.length * 8;
  if (offset + rows * stride !== bytes.length) throw new Error('Flue trace length does not match its declared frames.');
  const data = new DataView(bytes.buffer, bytes.byteOffset + offset, rows * stride);
  for (let j = 0; j < data.byteLength; j += 8) {
    if (!Number.isFinite(data.getFloat64(j,true))) throw new Error('Nonfinite native flue sample.');
  }
  return {kind:'flue', bytes, header, rate, rows, channels, data, stride, inlet:channels.length - fields.length + 3};
}

// Windows use zero-based mechanical frame indices [start, end). Reduce only the plot.
export function windWindow(a, b, channel, start, end, plot = true) {
  if (b && a.header !== b.header) throw new Error('Match clocks, frame count, connections, apertures and labium settings before overlaying runs.');
  const col = a.channels[channel];
  if (!col || !Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end > a.rows || end <= start)
    throw new Error('Choose an increasing window within the trace.');
  const value = (trace,i) => trace.data.getFloat64(i * trace.stride + channel * 8, true);
  const width = plot ? Math.ceil((end-start) / 1000) : end-start;
  const series = (b ? [a,b] : [a]).map(trace => {
    const x = [], y = [];
    let squares = 0, sum = 0, minimum = Infinity, maximum = -Infinity, zero = 0, negative = 0;
    for (let lo = start; lo < end; lo += width) {
      const hi = Math.min(lo+width,end);
      let min = lo, max = lo;
      for (let i = lo; i < hi; i++) {
        const v = value(trace,i);
        if (v < value(trace,min)) min = i;
        if (v > value(trace,max)) max = i;
        squares += v*v;
        sum += v;
        if (v === 0) zero++;
        if (v < 0) negative++;
      }
      minimum = Math.min(minimum, value(trace,min));
      maximum = Math.max(maximum, value(trace,max));
      if (!plot) continue;
      for (const i of [...new Set([lo,min,max,hi-1])].sort((p,q) => p-q)) {
        x.push((i + (trace.kind === 'flue' ? 0 : 1)) * 1000 / trace.rate);
        y.push(value(trace,i) * col.scale);
      }
    }
    return {x,y,rms:Math.sqrt(squares / (end-start)) * col.scale, sum:sum * col.scale,
      minimum:minimum * col.scale, maximum:maximum * col.scale, zero, negative};
  });
  let firstDifference = null;
  if (b) {
    for (let i = 0; i < a.rows; i++) {
      if (!Object.is(value(a,i),value(b,i))) { firstDifference = i; break; }
    }
  }
  return {series, firstDifference};
}

// The 150 ms receiver measurement starts on a native WAV boundary. Round
// there first, then include every solver step for those exact output frames.
function sourceWindow(trace, receipt, seconds) {
  const rate = receipt.sampleRateHz, ratio = trace.rate / rate;
  if ((trace.kind === 'bridge' ? receipt.renderer !== 'strings' : receipt.renderer !== 'wind' || rate !== 48000)
      || !Number.isInteger(ratio) || ratio < 1 || trace.rows !== receipt.samples * ratio)
    throw new Error('Source trace clock or duration disagrees with the WAV.');
  const first = Math.round(seconds * rate) * ratio, count = rate * 3 / 20, frames = count * ratio;
  if (!Number.isInteger(count)) throw new Error('This sample rate cannot represent a 150 ms window.');
  if (!Number.isFinite(seconds) || seconds < 0 || first + frames > trace.rows)
    throw new Error('Choose a start with at least 150 ms left in both renders.');
  return {first, frames};
}

// Resolve the inlet from each header. Aperture counts can differ between runs.
export function sourceChannels(trace) {
  if (trace.kind === 'flue') return [trace.inlet, trace.inlet - 1];
  if (trace.kind === 'reed') return [1];
  return trace.channels.map((_, i) => i);
}

// A standalone trace has a mechanical clock but no receiver calibration.
export function traceBands(trace, index, first, upperHz = Math.min(12000, trace.rate / 2)) {
  const frames = trace.rate * 3 / 20;
  if (!Number.isInteger(first) || first < 0 || !Number.isInteger(frames) || first + frames > trace.rows)
    throw new Error('Choose a complete 150 ms window on the solver clock.');
  const channel = trace.channels[index];
  if (!channel || channel.unit === 'µJ') throw new Error('Choose a sampled signal rather than per-step work.');
  const bands = hannBands(frames, trace.rate, upperHz,
    i => trace.data.getFloat64((first + i) * trace.stride + index * 8, true) * channel.scale);
  return {upperHz, ...bands};
}

export function compareSourceAt(a, left, b, right, seconds, selection = 0, matchReceiver = false) {
  if (a.kind !== b.kind || left.sampleRateHz !== right.sampleRateHz)
    throw new Error('Match the source type and WAV clock for both renders.');
  if (a.kind === 'bridge' && a.channels.length !== b.channels.length)
    throw new Error('A and B have different numbers of connections. Inspect their force traces separately.');
  let upperHz = Math.min(12000, a.rate / 2, b.rate / 2);
  if (matchReceiver) {
    if (!left.receiverBandHz || !right.receiverBandHz) throw new Error('Both renders need a declared receiver band.');
    upperHz = Math.min(upperHz, left.sampleRateHz / 2, left.receiverBandHz, right.receiverBandHz);
  }
  const measure = (trace, receipt) => {
    const {first} = sourceWindow(trace, receipt, seconds);
    const index = sourceChannels(trace)[selection];
    if (!Number.isInteger(index)) throw new Error('Choose an available source channel.');
    const {rms, high, highShare} = traceBands(trace, index, first, upperHz);
    return {rms, high, highShare};
  };
  return {upperHz, a:measure(a, left), b:measure(b, right)};
}

export function sourceReadings(trace, receipt, seconds) {
  const {first, frames} = sourceWindow(trace, receipt, seconds);
  const read = index => windWindow(trace, undefined, index, first, first + frames, false).series[0];
  if (trace.kind === 'bridge')
    return Object.fromEntries(trace.channels.map((c,i) => [c.name + ' (N RMS)', read(i).rms]));
  if (trace.kind === 'reed') {
    const gap = read(0);
    return {
      'Minimum opening (mm)':gap.minimum, 'Maximum opening (mm)':gap.maximum,
      'Steps at zero':gap.zero, 'Steps below zero':gap.negative,
      'Blade speed (m/s RMS)':read(1).rms,
    };
  }
  const workIndex = trace.channels.length - fields.length + fields.indexOf('bore_inlet_work_j');
  return {
    'Inlet pressure (Pa RMS)':read(trace.inlet).rms,
    'Inlet flow (mL/s RMS)':read(trace.inlet - 1).rms,
    'Net work into bore (µJ)':read(workIndex).sum,
  };
}
