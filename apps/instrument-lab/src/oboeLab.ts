// DBR2. All offsets refer to one second of a single solve, in floats.
// There are two coincident display frames in every microscope aperture.
export const rate = 48000,
  width = 132,
  traceCount = 240,
  quarter = 253 * width;
const aperture = 1 + 6 * 48;
// Each decoded page contains the selected seat only. For a mono
// receiver the second channel is unused. Probe offsets stay constant.
const channels = 2;
export const stride = channels * rate + 4 * quarter + 3000 + 4 * aperture;
export function capture(page: Float32Array, second: number, tick: number, slow: number, mic: number) {
  const offset = second * stride,
    t = Math.floor(tick / 15),
    index = tick % 15;
  const base = offset + channels * rate + t * quarter;
  const row = slow >= 0 ? 6 + slow : index <= 6 ? index : index === 7 ? 206 : index + 238;
  const power = offset + channels * rate + 4 * quarter;
  const spec = power + 3000 + t * aperture;
  const at = offset + t * 12000 + 4800;
  return {
    page,
    second,
    fieldIndex: (4 * second + t) * 253 + row,
    mic,
    p: page.subarray(base + row * width, base + (row + 1) * width),
    window: page.subarray(base + 6 * width, base + 246 * width),
    power: page.subarray(power + 750 * t, power + 750 * (t + 1)),
    q: page.subarray(spec, spec + aperture),
    sound: page.subarray(at, at + 960),
    slow,
    stereo: mic === 4,
    time: slow >= 0 ? t * 0.25 + 0.1 + slow / 12000 : tick / 60,
  };
}
type Frame = ReturnType<typeof capture>;

// One column per 20 ms of the verified page, including its final short page.
// Use the continuous millisecond power ledger and the 48 kHz microphone,
// not the four isolated microscope windows. Breath is the nearest available
// 60 Hz probe to the centre of each interval.
function toneHistory(page: Float32Array) {
  const count = (page.length / stride) * 50;
  const breath = new Float64Array(count);
  const power = new Float64Array(count);
  const pressure = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const second = Math.floor(i / 50), index = i % 50;
    const tick = Math.min(59, Math.round((index + 0.5) * 60 / 50));
    breath[i] = capture(page, second, tick, -1, 0).p[118]! / 1000;
    const work = second * stride + channels * rate + 4 * quarter + index * 60;
    let sum = 0;
    for (let j = 0; j < 20; j++) sum += page[work + 3 * j + 1]!;
    power[i] = sum * 1000 / 20;
    const first = second * stride + 960 * index;
    let square = 0;
    for (let j = 0; j < 960; j++) square += page[first + j]! ** 2;
    pressure[i] = 1000 * Math.sqrt(square / 960);
  }
  return { page, count, breath, power, pressure };
}
const gold = "#ffc374",
  teal = "#72e3ce",
  rose = "#ff9296",
  blue = "#9fbeff",
  pale = "#ecf0e9",
  muted = "#a7b9bc";
export const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
export function drawing(c: HTMLCanvasElement) {
  const scale = Math.min(2, devicePixelRatio);
  const w = c.clientWidth,
    h = c.clientHeight;
  if (c.width !== Math.round(w * scale) || c.height !== Math.round(h * scale)) {
    c.width = Math.round(w * scale);
    c.height = Math.round(h * scale);
  }
  const ctx = c.getContext("2d")!;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
type Pen = CanvasRenderingContext2D;
function text(
  c: Pen,
  x: number,
  y: number,
  label: string,
  color = muted,
  size = 11,
  align: CanvasTextAlign = "left",
  serif = false,
) {
  c.textAlign = align;
  c.fillStyle = color;
  c.font = serif ? "480 " + size + "px Fraunces, Georgia, serif" : size + "px 'JetBrains Mono', monospace";
  c.fillText(label, x, y);
}
function rule(c: Pen, x: number, y: number, x1: number, y1: number, color = "#324347") {
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(x1, y1);
  c.strokeStyle = color;
  c.lineWidth = 1;
  c.stroke();
}
function dot(c: Pen, x: number, y: number, r: number, color: string) {
  c.fillStyle = color;
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fill();
}
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const signed = (v: number, digits = 1) =>
  Math.abs(v) < 0.5 * 10 ** -digits ? "0" : (v < 0 ? "−" : "+") + Math.abs(v).toFixed(digits);

export function trialPlot(traces: (number | null)[][], selected: number, t: number) {
  const { ctx: c, w, h } = drawing(el("chart"));
  const x = (s: number) => (s * w) / 4,
    y = (hz: number) => h - 25 - ((hz - 320) * (h - 45)) / 550;
  c.fillStyle = "#ffc37312";
  c.fillRect(x(1.1), 0, x(1), h - 17);
  for (const f of [392, 784]) {
    rule(c, 0, y(f), w, y(f));
    text(c, 0, y(f) - 7, (f === 392 ? "G4" : "G5") + " · " + f, pale, 10);
  }
  for (const [s, label] of [
    [1.1, "Lift"],
    [2.1, "Seat"],
  ] as const) {
    rule(c, x(s), 0, x(s), h - 17, "#916d3d");
    text(c, x(s) + 4, 13, label, gold);
  }
  for (let i = 0; i < 4; i++) text(c, x(i) + 4, h - 2, i + " s");
  for (const k of [1, 0]) {
    const color = k === 0 ? gold : teal;
    c.globalAlpha = k === selected ? 1 : 0.6;
    c.beginPath();
    let start = true;
    traces[k]!.forEach((f, i) => {
      if (f === null || f < 320 || f > 880) {
        start = true;
        return;
      }
      if (start) c.moveTo(x(i / 50), y(f));
      else c.lineTo(x(i / 50), y(f));
      start = false;
    });
    c.strokeStyle = color;
    c.lineWidth = k === selected ? 2.5 : 1.5;
    if (k !== selected) c.setLineDash([4, 5]);
    c.stroke();
    c.setLineDash([]);
    c.globalAlpha = 1;
  }
  rule(c, x(t), 0, x(t), h - 17, pale);
  const f = traces[selected]![Math.round(t * 50)];
  if (f) dot(c, x(t), y(f), 4, pale);
}

// Pressure spectrum of the very same microphone samples sent to Web Audio.
// Hann coherent gain corrected, Pa peak. The FFT only reads, never writes audio.
function spectrum(samples: Float32Array) {
  const n = 2048,
    r = new Float64Array(n),
    z = new Float64Array(n);
  let j = 0;
  for (let i = 0; i < samples.length; i++) {
    r[j] = (samples[i]! * (1 - Math.cos((2 * Math.PI * i) / samples.length))) / samples.length;
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j |= bit;
  }
  for (let l = 2; l <= n; l *= 2) {
    for (let k = 0; k < l / 2; k++) {
      const a = Math.cos((2 * Math.PI * k) / l),
        b = -Math.sin((2 * Math.PI * k) / l);
      for (let i = k; i < n; i += l) {
        const m = i + l / 2,
          u = r[m]! * a - z[m]! * b,
          v = r[m]! * b + z[m]! * a;
        r[m] = r[i]! - u;
        z[m] = z[i]! - v;
        r[i] = r[i]! + u;
        z[i] = z[i]! + v;
      }
    }
  }
  return r.slice(0, Math.ceil(n / 6)).map((re, i) => Math.hypot(re, z[i]!));
}

// Each column is an independent spectrum computed directly from the current
// microphone. Do not bridge a page boundary with silence or the neighbouring
// probe data. At either edge place the whole window just inside the music.
export function mapTime(x: number, w: number) {
  return clamp((x - 37) / (w - 45));
}
export function mapTop(height: number) {
  return Math.round(height * 0.52) + 18;
}
function spectrogram() {
  const chart = document.createElement("canvas");
  const ctx = chart.getContext("2d")!;
  const size = 960,
    hop = 480;
  let source: Float32Array | undefined;
  let channel = -1;
  return (c: Pen, w: number, h: number, frame: Frame, start: number) => {
    const { page, second, mic } = frame;
    const seconds = page.length / stride;
    const plot = mapTop(h),
      height = h - plot - 23;
    const x = (s: number) => 37 + ((w - 45) * s) / seconds;
    const y = (f: number) => plot + height * (1 - f / 8000);
    if (source !== page || channel !== mic) {
      source = page;
      channel = mic;
      const audio = new Float32Array(rate * seconds);
      for (let i = 0; i < seconds; i++) {
        const offset = i * stride;
        audio.set(page.subarray(offset, offset + rate), i * rate);
      }
      const columns = (chart.width = audio.length / hop);
      const rows = (chart.height = Math.ceil((8000 * 2048) / rate));
      const raster = ctx.createImageData(columns, rows);
      for (let i = 0; i < columns; i++) {
        const from = Math.min(audio.length - size, Math.max(0, i * hop + hop / 2 - size / 2));
        const bins = spectrum(audio.subarray(from, from + size));
        for (let j = 0; j < rows; j++) {
          const k = ((rows - 1 - j) * columns + i) * 4;
          // -72 dB to +6 dB re 1 Pa. Keep the scale fixed across takes.
          const a = clamp((20 * Math.log10(Math.max(1e-6, bins[j] ?? 0)) + 72) / 78);
          const light = clamp(2 * a - 1),
            shade = clamp(2 * a);
          raster.data[k] = 8 + 26 * shade + 221 * light;
          raster.data[k + 1] = 19 + 111 * shade + 94 * light;
          raster.data[k + 2] = 33 + 110 * shade - 7 * light;
          raster.data[k + 3] = 255;
        }
      }
      ctx.putImageData(raster, 0, 0);
    }
    text(c, 0, plot - 9, "Harmonics", pale, 17, "left", true);
    text(c, w, plot - 9, "10 ms steps · select a time", muted, 10, "right");
    c.drawImage(chart, x(0), plot, w - 45, height);
    for (let k = 0; k <= 8; k += 2) {
      const line = y(k * 1000);
      text(c, 28, line + (k === 8 ? 9 : 0), k ? k + "k" : "Hz", muted, 10, "right");
      rule(c, x(0), line, x(seconds), line, "#bfdde21f");
    }
    for (let t = 0; t <= seconds; t++) {
      text(c, x(t), h - 6, start + t + " s", muted, 10, !t ? "left" : t === seconds ? "right" : "center");
      rule(c, x(t), plot, x(t), y(0), "#bfdde233");
    }
    // Gold follows playback. White brackets are the 20 ms of the upper plot.
    const captureStart = second + Math.floor(frame.time * 4) / 4 + 0.1;
    rule(c, x(second + frame.time), plot, x(second + frame.time), y(0), gold);
    c.fillStyle = pale;
    c.fillRect(x(captureStart) - 1, plot, Math.max(3, x(0.02) - x(0) + 2), 5);
  };
}

export function createBench(holes: number[][], length: number, pick: (k: number) => void) {
  const ports = Array.from({ length: 24 }, (_, i) => {
    const b = document.createElement("button"),
      bar = document.createElement("i");
    const name = i === 23 ? "Bell" : "Hole " + (i + 1);
    b.setAttribute("aria-label", name);
    b.title = name + (i === 23 ? "" : " · " + (holes[i]![0]! * 1000).toFixed(1) + " mm from tip");
    b.append(bar, i === 23 ? "B" : String(i + 1));
    b.onclick = () => pick(i);
    el("ports").append(b);
    return { b, bar };
  });
  const radial = radiation([...holes.map((v) => v[0]!), length]);
  let pointerX = 0.69,
    pointerY = 0.3;
  const waves = waveMap(holes, length);
  const history = spectrogram();
  let tone: ReturnType<typeof toneHistory> | undefined;
  function toneAt(page: Float32Array, seconds: number) {
    if (tone?.page !== page) tone = toneHistory(page);
    // A 20 ms bin can start between two 60 Hz pictures. Keep the
    // selected bin on the audio clock even when the picture lags.
    const cursor = Math.min(tone.count - 1, Math.floor(seconds * 50 + 1e-8));
    return { ...tone, cursor };
  }
  const rms = new Float64Array(24);
  let previous: Float32Array | undefined,
    spec = new Float64Array(0),
    contact = 0;
  function render(
    frame: Frame,
    mode: string,
    view: string,
    pin: number,
    harmonic: number,
    isolate: boolean,
    tap: number,
    pageStart: number,
    cursorTime: number,
  ) {
    const { window: data, p, q, sound, power, slow } = frame;
    const sample = (i: number, j: number) => data[i * width + j]!;
    const refresh = previous?.buffer !== sound.buffer || previous.byteOffset !== sound.byteOffset;
    if (refresh) {
      previous = sound;
      contact = 0;
      rms.fill(0);
      for (let i = 0; i < 240; i++) {
        contact += 1 - sample(i, 116);
        for (let k = 0; k < 24; k++) rms[k] = rms[k]! + sample(i, k === 23 ? 4 : 28 + k) ** 2;
      }
      const peak = Math.max(...rms);
      rms.forEach((n, i) => {
        rms[i] = Math.sqrt(n / 240) * 1e6;
        ports[i]!.bar.style.height = 1 + 17 * Math.sqrt(n / Math.max(peak, 240e-16)) + "px";
      });
      spec = spectrum(sound);
    }
    const auto = rms.indexOf(Math.max(...rms));
    const k = pin >= 0 ? pin : view === "octave" ? 2 : rms[auto]! > 0.01 ? auto : 7;
    for (const [i, { b }] of ports.entries()) {
      const active = i === k;
      if (active !== (b.getAttribute("aria-pressed") === "true"))
        b.setAttribute("aria-pressed", String(active));
    }
    const name = k === 23 ? "Bell" : "Hole " + (k + 1);
    const flow = p[k === 23 ? 4 : 28 + k]! * 1e6;
    el("portLabel").textContent =
      (pin < 0 && view !== "octave" ? "Auto · " : "") +
      name +
      (k === 23 ? "" : " · " + Math.round(p[k + 5]! * 100) + "% lift");
    el("portFlow").textContent = signed(flow, 0) + " mL/s";
    const overlay = (title: string, value: string) => {
      el("cue").textContent = title;
      el("gauge").textContent = value;
    };
    if (view === "field") {
      const f = q[0]! * harmonic;
      overlay(isolate ? name : "24 outlets", f ? Math.round(f) + " Hz" : "No steady period");
      radial(q, harmonic, isolate ? k : -1, slow, pointerX, pointerY);
    } else if (view === "reed")
      overlay("Open width · " + Math.round(100 * p[116]!) + "%", (p[115]! * 5600).toFixed(3) + " mm²");
    else if (view === "bore") {
      const mm = Math.round(station(tap) * length * 1000);
      el("station").setAttribute("aria-valuetext", mm + " mm from the tip");
      overlay("Tap · " + mm + " mm", signed(p[51 + tap]! / 1000, 2) + " kPa");
    }
    else if (view === "instrument" && pin < 0) overlay("Breath pressure", (p[118]! / 1000).toFixed(2) + " kPa");
    else if (k === 23) overlay("Bell · RMS flow", rms[k]!.toFixed(1) + " mL/s");
    else
      overlay(
        name + " · bore × chimney",
        (holes[k]![1]! * 1000).toFixed(2) + " × " + (holes[k]![2]! * 1000).toFixed(1) + " mm",
      );
    if (view === "reed") slit(p);
    if (view === "waves") waves(frame, tap);
    const { ctx: c, w, h } = drawing(el("plot"));
    if (!w || !h) return k;
    const third = h / 3;
    function trace(
      lane: number,
      label: string,
      unit: string,
      color: string,
      count: number,
      cursor: number,
      read: (i: number) => number,
      precision = 1,
      shade = false,
    ) {
      const top = third * lane,
        centre = top + third * 0.57,
        height = (third - 42) * 0.5;
      let max = 0;
      for (let i = 0; i < count; i++) max = Math.max(max, Math.abs(read(i)));
      const ceil = Math.max(10 ** -precision, max);
      const y = (i: number) => centre - (read(i) * height) / ceil;
      const x = (i: number) => (i * w) / (count - 1);
      text(c, 0, top + 21, label, pale, w < 350 ? 17 : 20, "left", true);
      text(
        c,
        w,
        top + 20,
        (cursor < 0 ? "±" + max.toFixed(precision) : signed(read(cursor), precision)) + " " + unit,
        color,
        w < 350 ? 11 : 13,
        "right",
      );
      for (let i = 0; i < 9; i++) rule(c, (w * i) / 8, top + 29, (w * i) / 8, top + third - 8, "#273538");
      rule(c, 0, centre, w, centre);
      if (shade)
        for (let i = 0; i < 240; i++) {
          c.fillStyle = "rgba(255,124,124," + 0.42 * (1 - sample(i, 116)) + ")";
          c.fillRect(x(i), top + 29, w / 239, third - 37);
        }
      c.beginPath();
      for (let i = 0; i < count; i++) c.lineTo(x(i), y(i));
      c.lineWidth = 1.5;
      c.strokeStyle = color;
      c.stroke();
      c.lineTo(w, centre);
      c.lineTo(0, centre);
      c.closePath();
      c.fillStyle = color + "12";
      c.fill();
      if (cursor >= 0) {
        rule(c, x(cursor), top + 29, x(cursor), top + third - 8, pale);
        dot(c, x(cursor), y(cursor), 3, pale);
      }
    }
    const meter = (head: string, detail: string) => {
      el("scope").textContent = head;
      el("reading").textContent = detail;
    };
    if (mode === "wave") {
      const local = ["vents", "keys", "octave", "field"].includes(view);
      trace(0, "Centre gap", "µm", gold, 240, slow, (i) => sample(i, 2) * 1e6, 0, true);
      if (local)
        trace(1, name + " flow", "mL/s", teal, 240, slow, (i) => sample(i, k === 23 ? 4 : 28 + k) * 1e6, 0);
      else if (view === "waves" || view === "bore")
        trace(
          1,
          "At " + Math.round(station(tap) * length * 1000) + " mm",
          "kPa",
          teal,
          240,
          slow,
          (i) => sample(i, 51 + tap) / 1e3,
          2,
        );
      else trace(1, "Inlet pressure", "kPa", teal, 240, slow, (i) => sample(i, 1) / 1e3, 2);
      trace(2, frame.stereo ? "Left microphone" : "Microphone", "Pa", blue, 960, slow * 4, (i) => sound[i]!, 3);
      meter(
        "20 ms · " + (slow < 0 ? "peak scales" : "at cursor"),
        (local
          ? name + " carries " + rms[k]!.toFixed(1) + " mL/s RMS. "
          : "Mean width in contact " + ((100 * contact) / 240).toFixed(1) + "%. ") +
          "Rose marks contact. Sound takes time to reach the mic. Select a trace to freeze it.",
      );
    } else if (mode === "force") {
      trace(0, "Air on reed", "mN", gold, 240, slow, (i) => sample(i, 120) * 1e3);
      trace(1, "Elastic return", "mN", teal, 240, slow, (i) => sample(i, 121) * 1e3);
      trace(2, "Blade contact", "mN", rose, 240, slow, (i) => sample(i, 123) * 1e3);
      const total = p[120]! + p[121]! + p[122]! + p[123]! + p[124]!;
      meter(
        "20 ms · opening is positive",
        "Damping " +
          signed(p[122]! * 1e3) +
          " mN · Tongue " +
          signed(p[124]! * 1e3) +
          " mN · Net " +
          signed(total * 1e3) +
          " mN. The gap is " +
          (p[119]! < 0 ? "narrowing" : "opening") +
          " at " +
          Math.abs(p[119]!).toFixed(2) +
          " m/s.",
      );
    } else if (mode === "loop") {
      cycle(c, w, h, frame);
      meter(
        "20 ms · pressure feedback",
        "Gold drives the blades. Teal gives energy back. On the blue curve, can you find where a larger pressure drop chokes off the flow?",
      );
    } else if (mode === "tone") {
      const { count, breath, power, pressure, cursor } = toneAt(frame.page, cursorTime - pageStart);
      trace(0, "Breath", "kPa", gold, count, cursor, (i) => breath[i]!, 2);
      trace(1, "Into the bore", "mW", teal, count, cursor, (i) => power[i]!, 2);
      trace(2, frame.stereo ? "Left mic RMS" : "Mic RMS", "mPa", blue, count, cursor, (i) => pressure[i]!, 2);
      meter(
        pageStart + "–" + (pageStart + count / 50) + " s · 20 ms",
        "At " + (pageStart + (cursor + 0.5) / 50).toFixed(3) + " s · " +
          (frame.stereo ? "Left mic " : "Mic ") + pressure[cursor]!.toFixed(2) +
          " mPa RMS over 20 ms. Tap a peak or a dip. Did the breath change too?",
      );
    } else if (mode === "work") {
      const cursor = Math.min(249, Math.floor((frame.time % 0.25) * 1000 + 0.00001));
      const net = [0, 0, 0];
      ["Air → reed", "Into the bore", "Damping loss"].forEach((label, j) => {
        trace(j, label, "mW", [gold, teal, rose][j]!, 250, cursor, (i) => power[i * 3 + j]! * 1000, 2);
        for (let i = 0; i < 250; i++) net[j] = net[j]! + power[3 * i + j]!;
      });
      meter(
        "250 ms · 1 ms means",
        "Work in this quarter second · " +
          net.map((v, i) => ["reed ", "bore ", "loss "][i] + signed(v, 2)).join(" · ") +
          " mJ. Negative power means energy returns.",
      );
    } else {
      const bottom = mapTop(h) - 46;
      const y = (pa: number) => bottom - clamp((20 * Math.log10(Math.max(pa, 1e-6)) + 72) / 90) * (bottom - 48);
      const x = (f: number) => 37 + (f / 8000) * (w - 45);
      const peak = spec.indexOf(Math.max(...spec));
      text(c, 0, 21, frame.stereo ? "Left microphone" : "Microphone", pale, 20, "left", true);
      text(c, w, 20, spec[peak]!.toFixed(3) + " Pa", blue, 13, "right");
      for (let db = -72; db <= 18; db += 18) {
        rule(c, 34, y(10 ** (db / 20)), w, y(10 ** (db / 20)));
        text(c, 28, y(10 ** (db / 20)) + 4, String(db), muted, 10, "right");
      }
      for (let i = 0; i < 8; i++) {
        text(c, x(i * 1000), bottom + 13, i ? i + "k" : "0 Hz");
        rule(c, x(i * 1000), 45, x(i * 1000), bottom, "#283537");
      }
      for (let i = 1; q[0]! > 0 && i <= 6; i++) {
        const a = x(q[0]! * i);
        if (a > w - 8) break;
        rule(c, a, 48, a, bottom, i === harmonic ? gold : "#5c746a");
        text(c, a, 43, String(i), gold, 10, "center");
      }
      c.beginPath();
      spec.forEach((v, i) => c.lineTo(x((i * rate) / 2048), y(v)));
      c.strokeStyle = blue;
      c.lineWidth = 1.7;
      c.stroke();
      c.lineTo(w, bottom);
      c.lineTo(37, bottom);
      c.fillStyle = blue + "21";
      c.fill();
      history(c, w, h, frame, pageStart);
      meter(
        "20 ms · dB re 1 Pa",
        "Strongest bin " +
          Math.round((peak * rate) / 2048) +
          " Hz · Inlet frequency " +
          (q[0]! ? q[0]!.toFixed(1) + " Hz" : "unclear") +
          ". Select a harmonic to see where it radiates.",
      );
    }
    return k;
  }
  function locate(x: number, y: number) {
    pointerX = clamp(x);
    pointerY = clamp(y);
  }
  function nudge(key: string) {
    locate(
      pointerX + (key === "ArrowLeft" ? -0.01 : key === "ArrowRight" ? 0.01 : 0),
      pointerY + (key === "ArrowUp" ? -0.01 : key === "ArrowDown" ? 0.01 : 0),
    );
  }
  return { render, locate, nudge, toneAt };
}

// Project the 24 monopoles onto the instrument axis. For e^(iωt),
// p = ρ iω Q exp(-ikr) / (4πr). Cache the complex field so advancing a
// vibration needs only a phase rotation, with no new propagation solves.
function radiation(x: number[]) {
  const layer = document.createElement("canvas"),
    m = 320;
  layer.width = m;
  const pen = layer.getContext("2d")!;
  let re = new Float32Array(),
    im = new Float32Array(),
    mask = new Uint8Array();
  let prev: Float32Array | undefined,
    choice = -1,
    harmonic = 0,
    height = 0;
  const length = x[23]!;
  let previousPhase = NaN,
    previousSpan = 0;
  return (q: Float32Array, h: number, pin: number, slow: number, px: number, py: number) => {
    const { ctx: c, w, h: screen } = drawing(el("field"));
    if (!w || !screen) return;
    const n = Math.min(460, Math.round((m * screen) / w));
    const amplitude = el("amplitude").getAttribute("aria-pressed") === "true";
    const span = Math.max(1.22, (1.34 * w) / screen);
    const f = q[0]! * h,
      omega = 2 * Math.PI * f;
    const scale = m / span;
    const k = omega / 343,
      weight = (omega * 1.204) / (4 * Math.PI);
    const source = (j: number) => {
      const a = 1 + (h - 1) * 48 + 2 * j;
      return [-weight * q[a + 1]!, weight * q[a]!] as const;
    };
    if (
      previousSpan !== span ||
      height !== n ||
      harmonic !== h ||
      pin !== choice ||
      prev?.buffer !== q.buffer ||
      prev.byteOffset !== q.byteOffset
    ) {
      previousSpan = span;
      previousPhase = NaN;
      height = n;
      harmonic = h;
      choice = pin;
      prev = q;
      layer.height = n;
      re = new Float32Array(n * m);
      im = new Float32Array(n * m);
      mask = new Uint8Array(n * m);
      for (let j = 0; j < 24; j++) {
        if (pin >= 0 && j !== pin) continue;
        const [u, v] = source(j);
        if (u === 0 && v === 0) continue;
        const centre = m / 2 + (x[j]! - length / 2) * scale;
        for (let iy = 0; iy < n; iy++) {
          const dy = (((iy + 0.5) / n - 0.5) * span * screen) / w;
          for (let ix = 0; ix < m; ix++) {
            const dx = (ix + 0.5 - centre) / scale;
            const r = Math.sqrt(dx * dx + dy * dy),
              i = iy * m + ix;
            if (r < 0.045) {
              mask[i] = 1;
              continue;
            }
            const cos = Math.cos(k * r) / r,
              sin = Math.sin(k * r) / r;
            re[i] = re[i]! + cos * u + sin * v;
            im[i] = im[i]! + cos * v - sin * u;
          }
        }
      }
    }
    const phase = amplitude ? -1 : omega * (slow < 0 ? 0.01 : slow / 12000);
    if (phase !== previousPhase) {
      previousPhase = phase;
      const raster = pen.createImageData(m, n);
      const co = Math.cos(phase),
        si = Math.sin(phase);
      for (let i = 0; i < m * n; i++) {
        const p = mask[i] ? 0 : amplitude ? Math.hypot(re[i]!, im[i]!) : re[i]! * co - im[i]! * si;
        const v = clamp(Math.asinh(Math.abs(p) / 0.003) / 6.4);
        raster.data[4 * i] = 9 + v * (p > 0 ? 246 : 68);
        raster.data[4 * i + 1] = 21 + v * (p > 0 ? 168 : 207);
        raster.data[4 * i + 2] = 36 + v * (p > 0 ? 63 : 208);
        raster.data[4 * i + 3] = 255;
      }
      pen.putImageData(raster, 0, 0);
    }
    c.drawImage(layer, 0, 0, w, screen);
    const X = (z: number) => w * (0.5 + (z - length / 2) / span),
      y = screen / 2;
    c.strokeStyle = "#fbfafa2b";
    c.lineWidth = 1;
    for (let i = 1; i <= 4; i++) {
      c.beginPath();
      c.arc(w / 2, y, (w * i * 0.2) / span, 0, 2 * Math.PI);
      c.stroke();
    }
    const d = (w * 0.022) / span;
    c.fillStyle = "#0d141f";
    c.beginPath();
    c.moveTo(X(0), y - 2);
    c.lineTo(X(0.6), y - d * 0.51);
    c.lineTo(X(length), y - d);
    c.lineTo(X(length), y + d);
    c.lineTo(X(0.6), y + d * 0.51);
    c.lineTo(X(0), y + 2);
    c.closePath();
    c.fill();
    c.strokeStyle = "#c8d4da";
    c.stroke();
    x.forEach((z, i) => {
      const a = 1 + (h - 1) * 48 + 2 * i;
      dot(
        c,
        X(z),
        y,
        i === pin ? 5 : 1.6 + Math.min(3, Math.hypot(q[a]!, q[a + 1]!) * 20000),
        pin < 0 || pin === i ? gold : muted,
      );
    });
    text(c, X(0), y + 26, "reed", pale, 11, "center");
    text(c, X(length), y + 26, "bell", pale, 11, "center");
    text(c, w - 13, w > 510 ? 27 : 77, "rings · 20 cm", pale, 11, "right");
    if (w > 510) text(c, w - 13, 43, (amplitude ? "0–" : "±") + "0.90 Pa · asinh", pale, 10, "right");
    if (!f) text(c, w / 2, y - 42, "No clear period in this capture", pale, 12, "center");
    // Evaluate the picked point analytically. A dark trough of instantaneous
    // pressure need not be a cancellation in the harmonic's complex sum.
    const axial = length / 2 + (px - 0.5) * span,
      radial = ((py - 0.5) * span * screen) / w;
    let real = 0,
      imag = 0,
      aligned = 0,
      near = false;
    for (let j = 0; j < 24; j++) {
      if (pin >= 0 && pin !== j) continue;
      const [u, v] = source(j);
      if (!u && !v) continue;
      const r = Math.hypot(axial - x[j]!, radial);
      if (r < 0.045) {
        near = true;
        break;
      }
      real += (Math.cos(k * r) * u + Math.sin(k * r) * v) / r;
      imag += (Math.cos(k * r) * v - Math.sin(k * r) * u) / r;
      aligned += Math.hypot(u, v) / r;
    }
    const resultant = Math.hypot(real, imag);
    const cm = Math.round(100 * Math.hypot(axial - length, radial));
    el("probeRange").textContent = cm + " cm from bell";
    el("probePeak").textContent = near
      ? "Near outlet"
      : !f
        ? "No period"
        : (resultant * 1000).toFixed(2) + " mPa peak";
    el("cancel").textContent = near
      ? "Outside model"
      : aligned < 1e-9
        ? "No signal"
        : pin >= 0
          ? "One outlet"
          : (100 * clamp(1 - resultant / aligned)).toFixed(1) + "% cancellation";
    for (const stroke of ["#081423", pale]) {
      c.beginPath();
      c.arc(px * w, py * screen, 9, 0, Math.PI * 2);
      c.lineWidth = stroke === pale ? 1.5 : 4;
      c.strokeStyle = stroke;
      c.stroke();
    }
    dot(c, px * w, py * screen, 2.5, pale);
  };
}

type Projection = { x: number; y: number; visible: boolean };
export function endpoints(tip: Projection, bell: Projection) {
  const { ctx: c } = drawing(el("leaders"));
  for (const [at, tag, color, sign] of [
    [tip, el("atReed"), gold, 1],
    [bell, el("atBell"), teal, -1],
  ] as const) {
    tag.hidden = !at.visible;
    if (!at.visible) continue;
    const left = tag.offsetLeft,
      top = tag.offsetTop;
    const end = sign > 0 ? top : top + tag.offsetHeight;
    const near = at.x >= left - 10 && at.x <= left + tag.offsetWidth + 10;
    if (near && (end - at.y) * sign < 28) {
      tag.hidden = true;
      continue;
    }
    const x = left + tag.offsetWidth * (sign > 0 ? 0.25 : 0.75);
    c.lineWidth = 1;
    c.strokeStyle = color;
    c.beginPath();
    c.arc(at.x, at.y, 8, 0, Math.PI * 2);
    c.stroke();
    dot(c, at.x, at.y, 2.5, color);
    c.beginPath();
    c.moveTo(at.x, at.y + 8 * sign);
    const reach = Math.abs(end - at.y);
    const bend = sign * Math.min(reach * 0.6, Math.abs(x - at.x));
    c.lineTo(at.x, end - sign * 12 - bend);
    c.lineTo(x, end - sign * 12);
    c.lineTo(x, end);
    c.stroke();
  }
}

export function endpointReadings(frame: Frame) {
  const { p, window: data } = frame;
  el("wind").textContent = (p[118]! / 1000).toFixed(2) + " kPa breath";
  el("airGap").textContent = Math.round(p[2]! * 1e6) + " µm gap";
  el("bellFlux").textContent = signed(p[4]! * 1e6, 0) + " mL/s";
  const { ctx: c, w, h } = drawing(el("bellPulse"));
  c.strokeStyle = teal;
  c.beginPath();
  for (let j = 0; j < 240; j++) {
    const v = data[j * width + 4]!;
    c.lineTo((w * j) / 239, h * (0.5 - 0.48 * Math.tanh(v / 0.00008)));
  }
  c.stroke();
}

export function leader(point: Projection | undefined, port: number) {
  const { ctx: c, w, h } = drawing(el("leaders"));
  if (!point?.visible || port < 0 || port === 23) return;
  const { x, y } = point;
  const dir = x < w * 0.5 ? 1 : -1;
  const high = y < h * 0.39 ? 1 : -1,
    dy = high * Math.min(68, h * 0.14);
  const end = x + dir * Math.min(110, w * 0.23);
  c.strokeStyle = teal;
  c.lineWidth = 1.4;
  c.beginPath();
  c.arc(x, y, 9, 0, 2 * Math.PI);
  c.stroke();
  dot(c, x, y, 3, teal);
  rule(c, x + 7 * dir, y + 7 * high, x + Math.abs(dy) * dir, y + dy, teal);
  rule(c, x + Math.abs(dy) * dir, y + dy, end, y + dy, teal);
  c.fillStyle = "#071625f0";
  c.fillRect(end - 22, y + dy - 12, 44, 24);
  text(c, end, y + dy + 4, "#" + (port + 1), teal, 12, "center");
}

// The drawn slit is the effective flow section. The same clearance
// distribution determines the wetted width and area in the reed solver.
function slit(p: Float32Array) {
  const { ctx: c, w, h } = drawing(el("slitView")),
    left = 13,
    y = h * 0.53;
  const x = (u: number) => left + ((u + 1) * (w - 2 * left)) / 2;
  const gap = (u: number) => Math.max(0, p[2]! + u * p[117]!) * 1e6;
  const scale = (h - 48) / 520,
    seam = 1 - 2 * p[116]!;
  text(c, 12, 17, "5.6 mm slit", pale, 11);
  text(c, w - 11, 17, "height enlarged", muted, 10, "right");
  rule(c, x(-1), y, x(1), y, muted);
  for (const direction of [-1, 1]) {
    c.beginPath();
    for (const u of [-1, seam, 1]) c.lineTo(x(u), y + direction * gap(u) * scale * 0.5);
    c.lineTo(x(1), y + direction * (h / 2 - 26));
    c.lineTo(x(-1), y + direction * (h / 2 - 26));
    c.closePath();
    c.fillStyle = "#b9844d";
    c.fill();
    c.strokeStyle = gold;
    c.lineWidth = 1.35;
    c.stroke();
  }
  if (seam > -1) {
    rule(c, x(-1), y, x(seam), y, rose);
    dot(c, x(seam), y, 3, rose);
  }
  text(c, 12, h - 9, Math.round(gap(-1)) + " µm", gold, 11);
  text(c, w - 12, h - 9, Math.round(gap(1)) + " µm", gold, 11, "right");
  text(c, w / 2, h - 9, Math.round((1 - p[116]!) * 100) + "% shut", seam > -1 ? rose : muted, 10, "center");
}

const station = (j: number) => Math.round((j * 304) / 63) / 304;
export function tapAt(x: number, y: number) {
  const c = el("waves"),
    u = clamp((x - 46) / (c.clientWidth - 68));
  let tap = 0;
  for (let i = 1; i < 64; i++) if (Math.abs(station(i) - u) < Math.abs(station(tap) - u)) tap = i;
  return { tap, frame: Math.round(clamp((y - 63) / (c.clientHeight * 0.69 - 63)) * 239) };
}
function waveMap(holes: number[][], length: number) {
  const field = document.createElement("canvas");
  field.width = 64;
  field.height = 240;
  const pen = field.getContext("2d")!;
  const colors = pen.createImageData(64, 240),
    rms = new Float64Array(64);
  let prev: Float32Array | undefined;
  return ({ window: a, slow, p }: Frame, tap: number) => {
    const { ctx: c, w, h } = drawing(el("waves"));
    const x = (u: number) => 46 + (w - 68) * u,
      y = (i: number) => 63 + ((h * 0.69 - 63) * i) / 239;
    if (prev?.buffer !== a.buffer || prev.byteOffset !== a.byteOffset) {
      prev = a;
      rms.fill(0);
      for (let i = 0; i < 240; i++)
        for (let j = 0; j < 64; j++) {
          const v = a[i * width + 51 + j]!,
            k = (i * 64 + j) * 4;
          const level = clamp(Math.asinh(Math.abs(v) / 140) / Math.asinh(30000 / 140));
          colors.data[k] = 9 + level * (v > 0 ? 246 : 67);
          colors.data[k + 1] = 20 + level * (v > 0 ? 158 : 210);
          colors.data[k + 2] = 31 + level * (v > 0 ? 56 : 186);
          colors.data[k + 3] = 255;
          rms[j] = rms[j]! + (v * v) / 240;
        }
      for (let i = 0; i < 64; i++) rms[i] = Math.sqrt(rms[i]!);
      pen.putImageData(colors, 0, 0);
    }
    c.fillStyle = "#0c1922";
    c.fillRect(0, 0, w, h);
    text(c, 14, 20, w > 480 ? "PRESSURE ALONG THE BORE" : "BORE PRESSURE", pale, 11);
    text(c, w - 14, 20, "±30 kPa · asinh", muted, 10, "right");
    c.drawImage(field, x(0), y(0), w - 68, y(239) - y(0));
    for (let i = 0; i < 5; i++) {
      const at = y(i * 60);
      text(c, 36, at + 4, i === 0 ? "0 ms" : String(i * 5), muted, 10, "right");
      rule(c, 46, at, w - 22, at, "#edefdf35");
    }
    for (let mm = 0; mm <= 600; mm += w > 450 ? 100 : 200) {
      const dx = x(mm / (length * 1000));
      text(c, dx, 42, mm ? String(mm) : "0 mm", muted, 10, "center");
      rule(c, dx, y(0), dx, y(239), "#edefdf35");
    }
    holes.forEach(([z], k) => {
      const pos = x(z! / length),
        lift = p[5 + k]!;
      dot(c, pos, 54, 1.5 + 2 * lift, lift > 0.02 ? gold : "#506070");
    });
    const px = x(station(tap)),
      base = h - 47,
      peak = Math.max(...rms, 1);
    rule(c, px, y(0), px, base, pale);
    if (slow >= 0) {
      rule(c, x(0), y(slow), x(1), y(slow), pale);
      dot(c, px, y(slow), 3.8, pale);
    }
    const shape = (i: number) => base - (rms[i]! / peak) * (base - y(239) - 13);
    c.beginPath();
    rms.forEach((_, i) => c.lineTo(x(station(i)), shape(i)));
    c.strokeStyle = teal;
    c.lineWidth = 1.65;
    c.stroke();
    c.lineTo(x(1), base);
    c.lineTo(x(0), base);
    c.closePath();
    c.fillStyle = "#73e4cd21";
    c.fill();
    rule(c, x(0), base, x(1), base);
    dot(c, px, shape(tap), 3, teal);
    text(
      c,
      15,
      h - 20,
      Math.round(station(tap) * length * 1000) + " mm · " + (rms[tap]! / 1000).toFixed(2) + " kPa RMS",
      teal,
      11,
    );
    text(c, w - 15, h - 20, (p[51 + tap]! / 1000).toFixed(2) + " kPa", pale, 11, "right");
  };
}

// Reconstitute command start times from their integer frame counts.
// Retain short tongue strokes and key changes between 60 Hz samples.
export function gestures(source: ArrayBuffer, seconds: number) {
  // Eight columns in four byte planes. Only the respiratory command
  // is signed. Negative pascals request air through the lip corners.
  if (!source.byteLength || source.byteLength % 32) throw Error("Damaged gesture table");
  const bytes = new Uint8Array(source);
  const rows = bytes.length / 32, plane = rows * 8;
  const read = (i: number) =>
    bytes[i]! + bytes[plane + i]! * 256 + bytes[2 * plane + i]! * 65536 + bytes[3 * plane + i]! * 16777216;
  const table = new Float64Array(plane);
  let at = 0;
  for (let i = 0; i < rows; i++) {
    const offset = 8 * i;
    const frames = read(i);
    if (!frames) throw Error("Invalid gesture clock");
    table[offset] = at / rate;
    table[offset + 1] = read(2 * rows + i) | 0;
    table[offset + 2] = (read(3 * rows + i) / 1e9) * 1e6;
    table[offset + 3] = read(5 * rows + i) / 1e5;
    table[offset + 4] = read(4 * rows + i) / 1e5;
    table[offset + 5] = read(rows + i);
    table[offset + 6] = read(6 * rows + i) - 1;
    table[offset + 7] = read(7 * rows + i) / 1e5;
    at += frames;
  }
  if (at !== seconds * rate) throw Error("Invalid gesture clock");
  return table;
}
export function performanceChart() {
  let left = 0,
    span = 4;
  const target = el<HTMLCanvasElement>("player");
  const timeAt = (x: number) => left + span * clamp((x - 14) / (target.clientWidth - 28));
  function render(
    table: Float64Array | undefined,
    p: Float32Array,
    time: number,
    probeTime: number,
    duration: number,
    zoom: number,
  ) {
    const { ctx: c, w, h } = drawing(target);
    span = zoom;
    left = Math.max(0, Math.min(duration - span, time - span * 0.36));
    c.fillStyle = "#0e191f";
    c.fillRect(0, 0, w, h);
    if (!table) {
      text(c, 14, h / 2, "Loading gestures…");
      return;
    }
    const x = (t: number) => 14 + ((w - 28) * (t - left)) / span;
    const lower = (t: number) => {
      let lo = 0,
        hi = table.length / 8;
      while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (table[mid * 8]! <= t) lo = mid;
        else hi = mid;
      }
      return lo * 8;
    };
    const from = lower(left),
      now = lower(time),
      to = lower(left + span);
    // A key command can fall between measured frames. Draw the dots
    // at their sample time, even when paused exactly on a note boundary.
    // The span controls occupy the upper right of the canvas.
    const at = time.toFixed(5) + " s";
    const title = w < 320 ? at : w < 580 ? "GESTURES · " + at
      : "PLAYER INPUTS · " + at + "   /   WHITE DOTS SHOW THE RESPONSE";
    text(c, 14, 26, title, pale, 11);
    const first = 42,
      dy = (h - first - 30) / 5;
    const lanes = [
      ["Breath", 12, 1000, "kPa", gold, p[118]! / 1000],
      ["Unloaded gap", 650, 1, "µm", teal, p[128]! * 1e6],
      ["Lip support", 2.5, 1, "", blue, p[129]!],
      ["Tongue", 0.75, 1, "N", rose, undefined],
    ] as const;
    const cursor = x(time);
    const pixels = c.getTransform().a;
    for (let j = 0; j < 4; j++) {
      const [label, max, scale, units, color, marker] = lanes[j]!;
      const top = first + j * dy,
        base = top + dy - 5;
      const min = j === 0 ? -1.5 : 0;
      const y = (v: number) => base - ((v - min) / (max - min)) * (dy - 29);
      const value = table[now + j + 1]! / scale;
      const readout =
        j === 2 && value > 1
          ? "firm + " + (value - 1).toFixed(2) + " mm"
          : value.toFixed(j === 1 ? 0 : 2) + " " + units;
      text(c, 14, top + 15, j === 0 && value < 0 ? "Inhale" : label, pale, w < 440 ? 15 : 18, "left", true);
      text(c, w - 14, top + 15, readout, color, 12, "right");
      for (let k = 0; k <= 8; k++) {
        const a = x(left + (k * span) / 8);
        rule(c, a, top + 21, a, base, "#20353d");
      }
      rule(c, 14, y(0), w - 14, y(0));
      c.beginPath();
      // The fermata can put dozens of commands in one physical pixel.
      // Keep the first, both extrema in time order and the final held
      // value. The cursor still reads the exact command above.
      const level = (i: number) => table[i + j + 1]!;
      const point = (i: number) => c.lineTo(x(Math.max(left, table[i]!)), y(level(i) / scale));
      for (let i = from; i <= to;) {
        const edge = (Math.floor(x(Math.max(left, table[i]!)) * pixels) + 1) / pixels;
        let last = i, lo = i, hi = i;
        while (last < to && x(table[last + 8]!) < edge) {
          last += 8;
          if (level(last) < level(lo)) lo = last;
          if (level(last) > level(hi)) hi = last;
        }
        point(i);
        if (lo > hi) [lo, hi] = [hi, lo];
        if (lo > i && lo < last) point(lo);
        if (hi > i && hi < last) point(hi);
        if (last !== i) point(last);
        i = last + 8;
        c.lineTo(x(Math.min(left + span, table[i] ?? duration)), y(level(last) / scale));
      }
      c.strokeStyle = color;
      c.lineWidth = 1.5;
      c.stroke();
      c.lineTo(w - 14, y(0));
      c.lineTo(14, y(0));
      c.closePath();
      c.fillStyle = color + "1e";
      c.fill();
      rule(c, cursor, top + 19, cursor, base, pale);
      if (marker !== undefined) dot(c, x(probeTime), y(marker), 3.2, pale);
    }
    const top = first + 4 * dy;
    text(c, 14, top + 13, "Fingers", pale, w < 440 ? 15 : 18, "left", true);
    text(c, w - 14, top + 13, "1 → 23 · open strokes", muted, 10, "right");
    // Draw commanded stroke rectangles, not a simulated pad position.
    const lane = (dy - 23) / 23;
    for (let i = from; i <= to;) {
      let next = i + 8;
      while (
        next <= to &&
        table[next + 5] === table[i + 5] &&
        table[next + 6] === table[i + 6] &&
        table[next + 7] === table[i + 7]
      )
        next += 8;
      const a = x(Math.max(left, table[i]!)),
        b = x(Math.min(left + span, table[next] ?? duration));
      for (let j = 0; j < 23; j++) {
        const lift = j === table[i + 6] ? table[i + 7]! : (table[i + 5]! >> j) & 1;
        if (!lift) continue;
        c.fillStyle = lift === 1 ? (j < 3 ? gold : "#5e999c") : rose;
        c.fillRect(a, top + 19 + lane * j, Math.max(0.6, b - a - 0.7), Math.max(0.8, lane * 0.8));
      }
      i = next;
    }
    rule(c, cursor, top + 19, cursor, h - 33, pale);
    const n = w < 460 ? 2 : 4;
    for (let i = 0; i <= n; i++) {
      const t = left + (span * i) / n;
      text(c, x(t), h - 11, t.toFixed(2) + " s", muted, 10, i === 0 ? "left" : i === n ? "right" : "center");
    }
  }
  return { render, timeAt };
}

function cycle(c: Pen, w: number, h: number, { window: a, slow }: Frame) {
  const point = (i: number, j: number) => a[i * width + j]!;
  // Show the entire captured path behind the recent trajectory. Taking
  // products for direction only avoids estimating work from sparse samples.
  for (let lane = 0; lane < 2; lane++) {
    const top = (h * lane) / 2,
      base = top + h / 2 - 24;
    const u = lane === 0 ? 2 : 130,
      v = lane === 0 ? 120 : 3;
    const us = lane === 0 ? 1e6 : 1e-3,
      vs = lane === 0 ? 1e3 : 1e6;
    const range = (j: number, scale: number) => {
      let low = 0,
        high = 0;
      for (let i = 0; i < 240; i++) {
        const val = point(i, j) * scale;
        low = Math.min(low, val);
        high = Math.max(high, val);
      }
      return [low, Math.max(high, low + 1e-5)] as const;
    };
    const [xmin, xmax] = range(u, us),
      [ymin, ymax] = range(v, vs);
    const X = (x: number) => 45 + ((w - 56) * (x - xmin)) / (xmax - xmin);
    const Y = (y: number) => base - ((base - top - 36) * (y - ymin)) / (ymax - ymin);
    text(c, 0, top + 20, lane === 0 ? "Air on reed" : "Jet flow", pale, 18, "left", true);
    text(
      c,
      w,
      top + 19,
      (slow < 0 ? "" : signed(point(slow, v) * vs) + " ") + (lane === 0 ? "mN" : "mL/s"),
      lane === 0 ? gold : blue,
      12,
      "right",
    );
    rule(c, 45, Y(0), w - 11, Y(0));
    rule(c, X(0), top + 36, X(0), base);
    text(c, 37, top + 40, ymax.toFixed(0), muted, 10, "right");
    text(c, 37, base, ymin.toFixed(0), muted, 10, "right");
    text(c, 44, base + 16, xmin.toFixed(1), muted, 10);
    text(c, w - 9, base + 16, xmax.toFixed(1), muted, 10, "right");
    text(c, w / 2 + 18, base + 16, lane === 0 ? "gap · µm" : "drop · kPa", muted, 10, "center");
    const x = (i: number) => X(point(i, u) * us),
      y = (i: number) => Y(point(i, v) * vs);
    for (let i = 1; i < 240; i++) {
      const color = lane === 0 ? (point(i, 120) * point(i, 119) >= 0 ? gold : teal) : blue;
      c.globalAlpha = slow < 0 ? 0.5 : i <= slow && i > slow - 30 ? 1 : 0.13;
      rule(c, x(i - 1), y(i - 1), x(i), y(i), color);
    }
    c.globalAlpha = 1;
    if (slow >= 0) {
      dot(c, x(slow), y(slow), 6, "#0f1719");
      dot(c, x(slow), y(slow), 3.8, pale);
    }
  }
}
