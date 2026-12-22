// One worker per take. Both paths use the same SI packet, two registers,
// event boundaries and scale. No AudioContext or playback in this worker.
export function liveBank(module, geometry, ports) {
  const b = new WebAssembly.Instance(module).exports;
  const g = b.pluck_geometry(),
    p = b.pluck_ports();
  new Float64Array(b.memory.buffer, g, geometry.length).set(geometry);
  new Float32Array(b.memory.buffer, p, ports.length).set(ports);
  if (!b.pluck_prepare(ports.length)) throw Error("Incompatible bridge packet.");
  const out = new Float32Array(b.memory.buffer, b.pluck_output(), 592);
  return {
    key: b.pluck_key,
    render(left, right) {
      b.pluck_render(left.length);
      left.set(out.subarray(0, left.length));
      right.set(out.subarray(128, 128 + right.length));
    },
    wireEnergy: () => out.subarray(368, 480).reduce((s, e) => s + e, 0),
  };
}

// IEEE float WAV preserves every sample, including peaks above full scale.
function stereo(frames) {
  const file = new ArrayBuffer(56 + 8 * frames),
    h = new DataView(file);
  const tag = (i, s) => new Uint8Array(file, i, 4).set(new TextEncoder().encode(s));
  const word = (i, n) => h.setUint32(i, n, true);
  tag(0, "RIFF");
  word(4, file.byteLength - 8);
  tag(8, "WAVE");
  tag(12, "fmt ");
  word(16, 16);
  h.setUint16(20, 3, true);
  h.setUint16(22, 2, true);
  word(24, 48000);
  word(28, 48000 * 8);
  h.setUint16(32, 8, true);
  h.setUint16(34, 32, true);
  tag(36, "fact");
  word(40, 4);
  word(44, frames);
  tag(48, "data");
  word(52, frames * 8);
  return new Float32Array(file, 56);
}

export function renderScore(bank, events, frames, progress) {
  const samples = stereo(frames);
  const left = new Float32Array(128),
    right = new Float32Array(128);
  let next = 0,
    strikes = 0,
    report = 0,
    peak = 0;
  for (let i = 0; i < frames;) {
    while (events[next]?.frame === i) {
      const { key, velocity } = events[next++];
      if (velocity > 0) strikes++;
      bank.key(key, velocity, 3);
    }
    // Split the same 128-frame quantum at each stroke, including releases.
    const end = Math.min(frames, i + 128 - (i % 128), events[next]?.frame ?? frames);
    const n = end - i;
    if (!(n > 0)) throw Error("Invalid score order.");
    bank.render(n === 128 ? left : left.subarray(0, n), n === 128 ? right : right.subarray(0, n));
    for (let j = 0; j < n; j++, i++) {
      samples[2 * i] = left[j];
      samples[2 * i + 1] = right[j];
      peak = Math.max(peak, Math.abs(left[j]), Math.abs(right[j]));
    }
    if (i >= report) {
      progress?.({ frame: i, strikes });
      report = i + 24000;
    }
  }
  if (!Number.isFinite(peak) || (bank.steps && bank.steps() !== BigInt(frames)))
    throw Error("Incomplete or nonfinite performance.");
  return { file: samples.buffer, strikes, peak, energy: bank.energies_j?.() };
}

if (typeof WorkerGlobalScope !== "undefined")
  self.onmessage = async ({ data }) => {
    let bank;
    try {
      const { geometry, ports, events, frames, live } = data;
      if (live) {
        const response = await fetch(live);
        if (!response.ok) throw Error("Live engine unavailable.");
        bank = liveBank(await WebAssembly.compile(await response.arrayBuffer()), geometry, ports);
      } else {
        const api = await import("./fs_runtime_wasm.js");
        await api.default();
        bank = api.WasmPluckedBank.load(geometry, ports, 208n);
      }
      const result = renderScore(bank, events, frames, (value) => self.postMessage(value));
      self.postMessage(result, [result.file]);
    } catch (e) {
      self.postMessage({ error: String(e) });
    } finally {
      bank?.free?.();
    }
  };
