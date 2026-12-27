// The Rust runtime owns parsing, lowering, integration and probe evaluation.
// Its step API takes seconds from the caller. Only schedule the gallery's
// fixed SI steps here. Microphones can emit at a separate, slower rate.
import {MAX_POINTS, SCHEMA} from './protocol.mjs';

export async function loadRuntime(entry, source) {
  let runtime;
  try {
    runtime = await import('./runtime/fs_runtime_wasm.js');
    await runtime.default();
  } catch (error) {
    throw new Error('Build the WASM bundle as described in apps/observatory/README.md. ' + error.message);
  }
  const packs = await Promise.all([...entry.materials, ...entry.interfaces].map(async (_, i) => {
    const res = await fetch('/runtime/pack/' + entry.id + '/' + i);
    if (!res.ok) throw new Error('Missing pinned card pack ' + (i + 1) + ' for ' + entry.id + '.');
    return new Uint8Array(await res.arrayBuffer());
  }));
  const lens = Uint32Array.from(packs, p => p.length);
  const bytes = new Uint8Array(lens.reduce((a, b) => a + b, 0));
  let offset = 0;
  for (const pack of packs) { bytes.set(pack, offset); offset += pack.length; }
  return runtime.WasmRuntime.load(new TextEncoder().encode(source), bytes, lens, undefined);
}

function whole(x) {
  const n = Math.round(x);
  if (!Number.isSafeInteger(n) || n < 1 || Math.abs(x - n) > 16 * Number.EPSILON * n)
    throw new Error('The horizon and sample interval must each span a whole number of steps.');
  return n;
}

// Match fs-qty's prefix scaling for the two units the browser clock needs.
// Rust still parses the original source and admits the entire assembly.
const prefixes = {'':1, p:1e-12, n:1e-9, u:1e-6, µ:1e-6, m:1e-3, c:1e-2, d:1e-1,
  k:1e3, M:1e6, G:1e9, T:1e12};
function clockValue(token, unit) {
  const parts = token?.match(/^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Zµ]?)(s|Hz)$/);
  if (!parts || parts[3] !== unit) return NaN;
  return Number(parts[1]) * prefixes[parts[2]];
}

function fixedSchedule(source) {
  // Keep the offsets of the actual tokens even across comments and quoted names.
  const tokens = source.replace(/"(?:\\.|[^"\\])*"|;[^\r\n]*/g, s => ' '.repeat(s.length));
  const plans = [...tokens.matchAll(/\(\s*time-plan\s+([^()]*)\)/gd)];
  const fields = plans.length === 1 ? [...plans[0][1].matchAll(/\S+/g)] : [];
  const plan = new Map();
  let dtStart;
  for (let i = 0; i < fields.length; i += 2) {
    const key = fields[i][0];
    if (![':horizon', ':dt', ':sample-rate', ':scheme'].includes(key) || plan.has(key) || !fields[i + 1])
      throw new Error('Use one fixed time plan without repeated or adaptive fields.');
    plan.set(key, fields[i + 1][0]);
    if (key === ':dt') dtStart = plans[0].indices[1][0] + fields[i + 1].index;
  }
  if (!plan.has(':dt') || !plan.has(':horizon') || !plan.has(':sample-rate'))
    throw new Error('Provide one fixed time plan with horizon, dt and sample rate.');
  const horizon = clockValue(plan.get(':horizon'), 's'), dt = clockValue(plan.get(':dt'), 's');
  const hz = clockValue(plan.get(':sample-rate'), 'Hz');
  if (![horizon, dt, hz].every(x => x > 0 && Number.isFinite(x)))
    throw new Error('Use positive, finite seconds and hertz. SI prefixes such as ms and kHz are supported.');
  const steps = whole(horizon / dt), stride = whole(1 / (dt * hz));
  if (steps % stride || steps > 50000 || steps / stride + 1 > MAX_POINTS)
    throw new Error('End on a sample boundary and use at most 50,000 steps and 32,768 samples.');
  // Controller rates belong to the kernel. Inspect only probe declarations.
  const probes = tokens.match(/\(\s*probe\s+(?:[^()]|\([^()]*\))*\)/g) ?? [];
  if (!probes.length || probes.length > 12 || probes.length !== tokens.match(/\(\s*probe\s+/g)?.length)
    throw new Error('Browser traces require 1–12 gallery probe declarations.');
  const clock = {dt, steps, stride, hz};
  for (const probe of probes) {
    const rate = clockValue(probe.match(/:sample-rate\s+([^\s)]+)/)?.[1], 'Hz');
    if (/:kind\s+microphone(?=\s|\))/.test(probe)) {
      const block = whole(1 / (dt * rate));
      if (block > 16 || (clock.micStride && block !== clock.micStride))
        throw new Error('Use a common microphone clock of 1–16 steps per frame.');
      if (steps % block || steps / block < 2 || steps / block > MAX_POINTS)
        throw new Error('End on a microphone frame boundary and record 2–32,768 pressure frames.');
      clock.micStride = block;
    } else if (rate !== hz) {
      throw new Error('Browser traces require all probes except microphones to use the time plan sample rate.');
    }
  }
  return {clock, dtStart, dtEnd:dtStart + plan.get(':dt').length};
}

export function transientPlan(source) {
  return fixedSchedule(source).clock;
}

// Operate only on a completed local solve. Step reactions and microphones
// describe an interval whose width would change under refinement.
export function refinedSources({assembly, traces}) {
  if (traces.time_s[0] !== 0)
    throw new Error('Step checks need instantaneous probes with a sample at time zero.');
  const {source} = assembly;
  const {clock, dtStart, dtEnd} = fixedSchedule(source);
  if (clock.steps * 4 > 50000)
    throw new Error('Shorten the time plan to at most 12,500 steps before checking step size.');
  return [2, 4].map(divisor => {
    const dt = clock.dt / divisor;
    const edited = source.slice(0, dtStart) + dt + 's' + source.slice(dtEnd);
    const next = transientPlan(edited);
    if (next.steps !== clock.steps * divisor || next.stride !== clock.stride * divisor || next.hz !== clock.hz)
      throw new Error('Cannot preserve this sampling schedule while halving the step.');
    return {dt, source:edited};
  });
}

export function recordTransient(rt, {dt, steps, stride, micStride}, entry, source, title, progress) {
  const {probes} = JSON.parse(rt.probes());
  if (!probes.length || probes.length > 12 || probes.some(p => p.len !== 1))
    throw new Error('Browser traces require 1–12 scalar probes.');
  const snap = new Float64Array(rt.snapshot_len());
  const mics = probes.filter(p => p.kind === 'microphone');
  const fields = probes.filter(p => p.kind !== 'microphone');
  if (!!micStride !== !!mics.length) throw new Error('Microphone declarations and runtime probes disagree.');
  for (const mic of mics) {
    // Early bindings expose only the descriptors. Current ones also expose
    // the exact decimator used by render_f32.
    if (!rt.microphone_clock) continue;
    const clock = JSON.parse(rt.microphone_clock(mic.index) ?? 'null');
    if (clock?.substeps !== micStride || !(Math.abs(clock.dtS - dt) <= 1e-9 * dt))
      throw new Error('The receiver clock for ' + mic.name + ' disagrees with the assembly.');
  }
  // Read each completed interval once. Between emissions a microphone
  // holds its previous pressure, which is not a new observation.
  const groups = [];
  function group(channels, every, name) {
    const series = channels.map(p => ({label:p.name, values:[],
      unit:p.quantity === 'angle' && p.unit === '1' ? 'rad' : p.unit,
      ...(p.unit === 'Pa' && p.kind !== 'microphone' && {fieldPressure:true})}));
    groups.push({name, every, channels, traces:{time_s:[], series},
      endpointsOnly:channels.some(p => p.kind === 'microphone' || p.quantity === 'reaction')});
  }
  if (mics.length) group(mics, micStride, 'Microphones');
  if (fields.length) group(fields, stride, 'Fields');
  let nextProgress = 0;
  for (let i = 0; i <= steps; i++) {
    if (i) rt.step(dt);
    if (performance.now() >= nextProgress) {
      progress(i / steps);
      nextProgress = performance.now() + 200;
    }
    let sampled = false;
    for (const {every, endpointsOnly, channels, traces} of groups) {
      if (i % every || (!i && endpointsOnly)) continue;
      if (!sampled) {rt.read_probes(snap); sampled = true;}
      traces.time_s.push(rt.time_s());
      for (let j = 0; j < channels.length; j++) traces.series[j].values.push(snap[channels[j].offset]);
    }
  }
  const ledger_json = rt.ledger();
  const ledger = JSON.parse(ledger_json);
  // A requested interval can contain several accepted kernel steps.
  if (rt.is_halted() || ledger.steps !== Number(rt.steps()) || !Number.isFinite(ledger.totals.energy_residual_j))
    throw new Error('Runtime did not return a complete window ledger.');
  const solver = {precision:rt.precision(), rungs:JSON.parse(rt.chosenRungs())};
  const [primary, companion] = groups.map(({name, every, traces}) => ({
    schema:SCHEMA, title:groups.length > 1 ? `${title} · ${name}` : title, traces,
    assembly:{id:entry.id, source, solver, steps:ledger.steps, residual_j:ledger.totals.energy_residual_j, ledger_json},
    source:{model:'fs-runtime-wasm · ' + entry.id, material:'Gallery packs for ' + entry.file,
      notes:['Fixed step ' + dt + ' s. Sampled every ' + every + ' step(s) at runtime timestamps.',
        'The window energy residual measures accounting closure. It gives no accuracy bound or requirement verdict.',
        ...entry.materials, ...entry.interfaces]}}));
  return companion ? {...primary, companion} : primary;
}
