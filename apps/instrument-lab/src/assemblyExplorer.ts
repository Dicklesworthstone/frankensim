import "./assemblyExplorer.css";
import oscillatorUrl from "../../../examples/assemblies/forced_oscillator.fsim?url";
import wireUrl from "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk?url";
import thermalUrl from "../../../examples/assemblies/two_body_conduction.fsim?url";
import aluminumUrl from "../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk?url";
import contactUrl from "../../../examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk?url";
import diaphragmUrl from "../../../examples/assemblies/diaphragm_pressure_step.fsim?url";
import pickupsUrl from "../../../examples/assemblies/diaphragm_pickups.fsim?url";
import gasSpringUrl from "../../../examples/assemblies/diaphragm_gas_spring.fsim?url";
import couplingUrl from "../../../examples/assemblies/pneumatic_coupling.fsim?url";
import strikeUrl from "../../../examples/assemblies/drum_strike.fsim?url";
import hickoryUrl from "../../../crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk?url";
import nitrogenUrl from "../../../examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk?url";
import filmUrl from "../../../crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk?url";
import { LIVE_BASE_URL } from "./live/liveAudio";
import { mountAssemblyInputs, type AssemblyInputControls } from "./live/assemblyInputs.mjs";
import type { MicrophoneClock, RuntimeInputDescriptor, RuntimeRefusalInfo, SnapshotDescriptor, WindowLedgerSnapshot } from "./live/assemblyRuntime.mjs";

const examples = new Map<string, { assets: string[]; dtS: number; hint?: string; fullScalePa?: number }>([
  ["oscillator", { assets: [oscillatorUrl, wireUrl], dtS: 0.001 }],
  ["thermal", { assets: [thermalUrl, aluminumUrl, contactUrl], dtS: 0.05 }],
  ["diaphragm", {
    assets: [diaphragmUrl, filmUrl], dtS: 1 / 192_000,
    hint: "The default thrust spreads 1 Pa over a PET film of radius 10 cm. Run to see the pressure reach the microphones at 0.75 m and 1.5 m. Reset, reverse the sign of the thrust and compare the readings.",
  }],
  ["pickups", {
    assets: [pickupsUrl, filmUrl], dtS: 1 / 192_000,
    hint: "Two cardioids sit 75 cm above the same film. The left channel faces the film and the right faces away. Pause and compare their sum with pressure and their difference with figure_eight at the same time.",
  }],
  ["gas-spring", {
    assets: [gasSpringUrl, filmUrl, nitrogenUrl], dtS: 1 / 192_000,
    hint: "The same film now seals a nitrogen chamber at 90 kPa. Leave ambient at its balancing force. Run to see how the gas changes the spacing of the peaks, then reset and reverse thrust to compress the gas.",
  }],
  ["coupling", {
    assets: [couplingUrl, filmUrl, nitrogenUrl], dtS: 1 / 192_000,
    hint: "A drives B through nitrogen alone. Reset before each run and leave both ambient loads unchanged. Set drive_b to 0.03 N to keep the gas pressure steady or −0.03 N to hear a higher pitch. Listen to side_a alone to avoid cancellation on a mono speaker.",
  }],
  ["strike", {
    assets: [strikeUrl, filmUrl, hickoryUrl, nitrogenUrl], dtS: 1 / 48_000, fullScalePa: 500,
    hint: "A hickory tip hits one of two films coupled by sealed nitrogen. Leave the balancing forces unchanged. Run briefly, pause and listen to the struck face (mb) and the other face (mr) separately. Reset to catch the attack again.",
  }],
]);

interface State {
  timeS: number;
  steps: string;
  halted: boolean;
  probes: Float64Array;
  trace?: number[][];
  ledger: WindowLedgerSnapshot;
}
interface Ready {
  inputs: RuntimeInputDescriptor[];
  descriptor: SnapshotDescriptor;
  clocks: (MicrophoneClock | undefined)[];
  precision: string;
  chosenRungs: Array<{ part: string; rung: string }>;
  state: State;
}
interface Reply {
  id: number;
  ok: boolean;
  result?: unknown;
  error?: RuntimeRefusalInfo;
  state?: State;
}

class ExplorerClient {
  private readonly worker = new Worker(LIVE_BASE_URL + "/assembly/explorer-worker.js", { type: "module" });
  private readonly pending = new Map<number, { resolve(value: unknown): void; reject(error: Error): void }>();
  private serial = 0;
  private closed = false;

  constructor(onState: (state: State) => void, onFailure: (message: string) => void) {
    this.worker.onmessage = (event: MessageEvent<Reply>) => {
      const reply = event.data;
      const request = this.pending.get(reply.id);
      if (!request) return;
      this.pending.delete(reply.id);
      if (reply.ok) request.resolve(reply.result);
      else {
        if (reply.state) onState(reply.state);
        request.reject(new Error(reply.error ? reply.error.code + ": " + reply.error.message : "The runtime refused this operation."));
      }
    };
    const fail = (message: string) => {
      this.dispose(message);
      onFailure(message);
    };
    this.worker.onerror = event => fail(event.message
      ? "The assembly worker stopped. " + event.message
      : "The assembly worker could not run. Check the runtime WebAssembly assets and reload this page.");
    this.worker.onmessageerror = () => fail("The assembly worker returned an unreadable message.");
  }

  request<T>(type: string, payload: Record<string, unknown> = {}): Promise<T> {
    if (this.closed) return Promise.reject(new Error("This assembly session is closed."));
    const id = ++this.serial;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: (value) => resolve(value as T), reject });
      try { this.worker.postMessage({ id, type, ...payload }); }
      catch (error) { this.pending.delete(id); reject(error); }
    });
  }

  dispose(reason = "Assembly session closed."): void {
    if (this.closed) return;
    this.closed = true;
    this.worker.terminate();
    for (const request of this.pending.values()) request.reject(new Error(reason));
    this.pending.clear();
  }
}

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error("Missing assembly explorer element: " + id);
  return found as T;
}
const example = element<HTMLSelectElement>("example");
const precision = element<HTMLSelectElement>("precision");
const dt = element<HTMLInputElement>("dt");
const status = element<HTMLParagraphElement>("status");
const inputHost = element<HTMLDivElement>("inputs");
const probeBody = element<HTMLTableSectionElement>("probes");
const stepButton = element<HTMLButtonElement>("step");
const runButton = element<HTMLButtonElement>("run");
const pauseButton = element<HTMLButtonElement>("pause");
const resetButton = element<HTMLButtonElement>("reset");
let client: ExplorerClient | null = null;
let controls: AssemblyInputControls | null = null;
let ready: Ready | null = null;
let running = false;
let busy = false;
let generation = 0;
let runGeneration = 0;
let halted = false;
let probeRows: Array<{ offset: number; len: number; value: HTMLTableCellElement }> = [];

function say(message: string, error = false): void {
  status.textContent = message;
  status.dataset.error = String(error);
}
function buttons(): void {
  stepButton.disabled = !ready || busy || running || halted;
  runButton.disabled = !ready || busy || running || halted;
  pauseButton.disabled = !running;
  resetButton.disabled = !ready || busy || running;
  dt.disabled = !ready || busy || running || !!clock;
  listen.disabled = !ready || busy || running || !frames;
  cursor.disabled = running || busy || historyRows.length < 2;
}
function number(value: number | undefined): string {
  return value !== undefined && Number.isFinite(value) ? Number(value.toPrecision(8)).toString() : "—";
}

const graph = element("history");
const plot = element<HTMLCanvasElement>("trace-plot");
const cursor = element<HTMLInputElement>("cursor");
const series = element<HTMLSelectElement>("series");
const legend = [element("trace-first"), element("trace-second")];
const historyRows: number[][] = [];
let channels: SnapshotDescriptor["probes"] = [];
let tracked: SnapshotDescriptor["probes"] = [];
const listen = element<HTMLButtonElement>("listen");
const monitor = element<HTMLSelectElement>("monitor");
const playback = element<HTMLParagraphElement>("playback");
let clock: MicrophoneClock | undefined;
let recording: { column: number; samples: Float64Array }[] = [];
let phase = 0, frames = 0;
let speaker: AudioContext | undefined;

function stopListening(): void {
  if (speaker) void speaker.close();
  speaker = undefined;
}

// Each trace row is one accepted mechanics interval. The initial state,
// input changes and internal solver steps never advance the decimator.
function record(rows: number[][]): void {
  if (!clock) return;
  playback.textContent = "";
  const { substeps, sampleRateHz } = clock;
  for (const row of rows) {
    if (++phase !== substeps) continue;
    phase = 0;
    for (const { column, samples } of recording) {
      samples[frames % sampleRateHz] = row[column]!;
    }
    frames++;
  }
  const duration = (Math.min(frames, sampleRateHz) / sampleRateHz).toFixed(4);
  const stride = substeps === 1 ? "1 step" : substeps + " steps";
  element("recording").textContent = monitor.selectedOptions[0]!.text +
    " · " + sampleRateHz + " Hz · " + stride + " per sample · " + duration + " s recorded. Pause to play up to the last second.";
}

monitor.addEventListener("change", () => {
  stopListening();
  record([]);
});

listen.addEventListener("click", () => {
  if (!clock || !frames || running || busy) return;
  stopListening();
  const scale = element<HTMLInputElement>("scale-pa").valueAsNumber;
  try {
    if (!(scale > 0 && Number.isFinite(scale))) throw new Error("Enter a positive full scale in pascals.");
    const rate = clock.sampleRateHz, length = Math.min(frames, rate);
    const index = monitor.selectedIndex - 1;
    const tracks = index < 0 ? recording.slice(0, 2) : [recording[index]!];
    const buffer = new AudioBuffer({ length, sampleRate: rate, numberOfChannels: tracks.length });
    let peak = 0;
    tracks.forEach(({ samples }, channel) => {
      const out = buffer.getChannelData(channel);
      for (let i = 0; i < length; i++) {
        const pa = samples[(frames - length + i) % rate]!;
        peak = Math.max(peak, Math.abs(pa));
        out[i] = pa / scale;
      }
    });
    if (!Number.isFinite(peak)) throw new Error("The microphone pressure is not finite.");
    if (peak > scale) throw new Error("Peak pressure is " + number(peak) + " Pa. Raise full scale to avoid clipping.");
    const context = speaker = new AudioContext({ sampleRate: rate });
    if (context.sampleRate !== rate) throw new Error("This browser cannot play the microphone rate directly.");
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.onended = () => { if (speaker === context) stopListening(); };
    source.start();
    playback.dataset.error = "false";
    playback.textContent = length + " pressure frames · peak " + number(peak) + " Pa.";
  } catch (error) {
    stopListening();
    playback.dataset.error = "true";
    playback.textContent = error instanceof Error ? error.message : String(error);
  }
});

function startTrace(probes: SnapshotDescriptor["probes"], state?: State): void {
  stopListening();
  clock = ready?.clocks.find(c => c !== undefined);
  // Compare microphones on a common clock, or scalar components in like units.
  const compatible = probes.filter(p => {
    if (!clock) return p.len > 0 && p.unit === probes[0]?.unit;
    const other = ready?.clocks[p.index];
    return other?.substeps === clock.substeps && other.sampleRateHz === clock.sampleRateHz;
  });
  channels = compatible.slice(0, 2);
  // Keep the audio pair first. Other quantities get their own scale, even
  // when they have the same units (e.g. absolute chamber pressure).
  tracked = channels.slice();
  series.replaceChildren(new Option(channels.map(p => p.name).join(" / "), "0"));
  for (const probe of probes) {
    if (tracked.length === 8) break;
    if (!probe.len || channels.includes(probe)) continue;
    series.add(new Option(probe.name + (probe.len > 1 ? "[0]" : "") + " · " + probe.unit, String(tracked.length)));
    tracked.push(probe);
  }
  element("series-label").hidden = tracked.length === channels.length;
  frames = phase = 0;
  monitor.replaceChildren(new Option(channels.map(p => p.name).join(" / "), "pair"));
  recording = [];
  if (clock) {
    for (const [i, probe] of tracked.entries()) {
      if (!compatible.includes(probe)) continue;
      recording.push({ column: i + 1, samples: new Float64Array(clock.sampleRateHz) });
      monitor.add(new Option(probe.name, String(i)));
    }
  }
  element("monitor-label").hidden = recording.length < 2;
  element("listening").hidden = !clock;
  if (clock) dt.value = String(clock.dtS);
  record([]);
  graph.hidden = !channels.length;
  historyRows.length = 0;
  legend.forEach(label => { label.textContent = ""; });
  if (channels.length && state) {
    appendTrace([[state.timeS, ...tracked.map(p => state.probes[p.offset]!)]]);
  }
}

function appendTrace(rows: number[][]): void {
  historyRows.push(...rows);
  if (historyRows.length > 8192) historyRows.splice(0, historyRows.length - 8192);
  cursor.max = String(historyRows.length - 1);
  cursor.value = cursor.max;
  drawTrace();
}

function drawTrace(): void {
  const ctx = plot.getContext("2d");
  const width = plot.clientWidth, height = plot.clientHeight;
  if (!historyRows.length || !ctx || !width) return;
  const row = historyRows[cursor.valueAsNumber]!;
  const first = Number(series.value);
  const visible = first ? [tracked[first]!] : channels;
  const start = historyRows[0]![0]!, end = historyRows.at(-1)![0]!;
  const time = (t: number) => end < 1 ? number(t * 1e3) + " ms" : number(t) + " s";
  element("trace-time").textContent = time(row[0]!);
  if (visible.length < 2) legend[1]!.textContent = "";
  visible.forEach((probe, i) => {
    const name = probe.name + (probe.len > 1 ? "[0]" : "");
    legend[i]!.textContent = name + " " + number(row[first + i + 1]) + " " + probe.unit;
  });
  cursor.setAttribute("aria-valuetext", [time(row[0]!), ...legend.map(label => label.textContent)].join(" "));
  const scale = Math.min(window.devicePixelRatio, 2);
  if (plot.width !== Math.round(width * scale) || plot.height !== Math.round(height * scale)) {
    plot.width = Math.round(width * scale);
    plot.height = Math.round(height * scale);
  }
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  let low = Infinity, high = -Infinity;
  for (const values of historyRows) {
    for (let i = first + 1; i <= first + visible.length; ++i) {
      low = Math.min(low, values[i]!);
      high = Math.max(high, values[i]!);
    }
  }
  const left = Math.min(88, width / 3);
  const x = (t: number) => left + (t - start) / (end - start || 1) * (width - left - 5);
  const y = (v: number) => 12 + (high === low ? 0.5 : (high - v) / (high - low)) * (height - 44);
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#adbcc6";
  ctx.strokeStyle = "#34434c";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const v of new Set([high, low, ...(low < 0 && high > 0 ? [0] : [])])) {
    ctx.beginPath();
    ctx.moveTo(left, y(v)); ctx.lineTo(width, y(v)); ctx.stroke();
    if (v === low || v === high || (y(v) > 26 && y(v) < height - 46)) {
      const fine = high !== low && high.toPrecision(4) === low.toPrecision(4);
      ctx.fillText(fine ? number(v) : String(Number(v.toPrecision(4))), left - 8, y(v) + 4, left - 8);
    }
  }
  if (end !== start) ctx.fillText(time(end), width, height - 8, (width - left) / 2);
  ctx.textAlign = "left";
  ctx.fillText(time(start), left, height - 8, (width - left) / 2);
  ctx.strokeStyle = "#81939d";
  ctx.beginPath();
  ctx.moveTo(x(row[0]!), 6); ctx.lineTo(x(row[0]!), height - 26); ctx.stroke();
  visible.forEach((_, i) => {
    ctx.strokeStyle = ctx.fillStyle = getComputedStyle(legend[i]!).color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (const point of historyRows) ctx.lineTo(x(point[0]!), y(point[first + i + 1]!));
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x(row[0]!), y(row[first + i + 1]!), 3.5, 0, 2 * Math.PI);
    ctx.fill();
  });
}
cursor.addEventListener("input", drawTrace);
series.addEventListener("change", drawTrace);
window.addEventListener("resize", drawTrace);

function display(state: State): void {
  if (state.trace?.length) {
    record(state.trace);
    appendTrace(state.trace);
  }
  halted = state.halted;
  if (halted) running = false;
  element("time").textContent = number(state.timeS) + " s";
  element("steps").textContent = state.steps;
  element("residual").textContent = number(state.ledger.totals.energy_residual_j) + " J";
  element("dissipated").textContent = number(state.ledger.totals.dissipated_j) + " J";
  element("entropy").textContent = number(state.ledger.totals.entropy_generated_j_per_k) + " J/K";
  for (const row of probeRows) {
    row.value.textContent = Array.from(state.probes.slice(row.offset, row.offset + row.len), number).join(", ");
  }
  buttons();
}
function rows(descriptor: SnapshotDescriptor): void {
  probeBody.replaceChildren();
  probeRows = descriptor.probes.map((probe) => {
    const tr = document.createElement("tr");
    const cells = [probe.name, probe.target, "—", probe.unit].map((text) => {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
      return td;
    });
    probeBody.append(tr);
    return { offset: probe.offset, len: probe.len, value: cells[2]! };
  });
  if (!probeRows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 4;
    td.textContent = "This assembly declares no probes.";
    tr.append(td);
    probeBody.append(tr);
  }
}
async function fetchBytes(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Could not load assembly asset (" + response.status + ").");
  return new Uint8Array(await response.arrayBuffer());
}

example.addEventListener("change", () => { element("files").hidden = example.value !== "custom"; });
element("load").addEventListener("click", () => void load());

async function load(): Promise<void> {
  const currentGeneration = ++generation;
  runGeneration += 1;
  running = false;
  busy = true;
  ready = null;
  halted = false;
  controls?.dispose();
  controls = null;
  client?.dispose();
  client = null;
  inputHost.replaceChildren();
  inputHost.inert = true;
  probeBody.replaceChildren();
  probeRows = [];
  startTrace([]);
  element("assembly-name").textContent = "Loading assembly…";
  const hint = element("example-hint");
  hint.hidden = true;
  for (const id of ["time", "steps", "residual", "dissipated", "entropy"]) element(id).textContent = "—";
  buttons();
  say("Loading the assembly and its material packs…");
  const selected = example.value;
  const preset = examples.get(selected);
  const selectedPrecision = precision.value;
  try {
    let assembly: Uint8Array;
    let packs: Uint8Array[];
    if (selected === "custom") {
      const file = element<HTMLInputElement>("assembly-file").files?.[0];
      if (!file) throw new Error("Choose a .fsim assembly file.");
      const files = Array.from(element<HTMLInputElement>("pack-files").files ?? []);
      assembly = new Uint8Array(await file.arrayBuffer());
      packs = await Promise.all(files.map(async (pack) => new Uint8Array(await pack.arrayBuffer())));
    } else {
      if (!preset) throw new Error("Choose an assembly.");
      const loaded = await Promise.all(preset.assets.map(fetchBytes));
      assembly = loaded[0]!;
      packs = loaded.slice(1);
    }
    if (currentGeneration !== generation) return;
    dt.value = String(preset?.dtS ?? 0.001);
    const next = new ExplorerClient(
      (state) => { if (currentGeneration === generation) display(state); },
      (message) => {
        if (currentGeneration !== generation) return;
        running = false;
        ready = null;
        inputHost.inert = true;
        say(message, true);
        buttons();
      },
    );
    client = next;
    const loaded = await next.request<Ready>("init", { assembly, packs, options: { precision: selectedPrecision } });
    if (currentGeneration !== generation) return;
    ready = loaded;
    element<HTMLInputElement>("scale-pa").value = String(preset?.fullScalePa ?? 1);
    rows(loaded.descriptor);
    startTrace(loaded.descriptor.probes, loaded.state);
    element("assembly-name").textContent = loaded.descriptor.assembly + " · " + loaded.precision;
    hint.textContent = preset?.hint ?? "";
    hint.hidden = !preset?.hint;
    controls = mountAssemblyInputs(inputHost, {
      ready: loaded,
      async setInput(name, value) {
        const state = await next.request<State>("setInput", { name, value });
        if (currentGeneration === generation) display(state);
      },
    });
    inputHost.inert = false;
    display(loaded.state);
    say("Ready. Change an input, step once, or run the assembly.");
  } catch (error) {
    if (currentGeneration === generation) {
      client?.dispose();
      client = null;
      element("assembly-name").textContent = "Assembly not loaded";
      say(error instanceof Error ? error.message : String(error), true);
    }
  } finally {
    if (currentGeneration === generation) { busy = false; buttons(); }
  }
}

async function advance(count: number): Promise<void> {
  const current = client;
  const currentGeneration = generation;
  if (!current || !ready || busy) return;
  stopListening();
  const dtS = Number(dt.value);
  if (!(Number.isFinite(dtS) && dtS > 0) || !dt.value.trim()) {
    running = false;
    say("Step duration must be a finite, positive number of seconds.", true);
    buttons();
    return;
  }
  busy = true;
  buttons();
  try {
    const state = await current.request<State>("step", {
      dtS, count, traceOffsets: tracked.map(p => p.offset),
    });
    if (currentGeneration === generation) {
      display(state);
      say(running ? "Running. Inputs take effect at the next step." : "Paused at the accepted state.");
    }
  } catch (error) {
    if (currentGeneration === generation) {
      running = false;
      say(error instanceof Error ? error.message : String(error), true);
    }
  } finally {
    if (currentGeneration === generation) { busy = false; buttons(); }
  }
}
stepButton.addEventListener("click", () => void advance(1));
runButton.addEventListener("click", () => {
  if (!ready || busy || running || halted) return;
  running = true;
  const currentRun = ++runGeneration;
  buttons();
  const current = client;
  void (async () => {
    while (running && current === client && currentRun === runGeneration) {
      await advance(clock ? 128 : 8);
      if (running && current === client && currentRun === runGeneration) {
        await new Promise((resolve) => setTimeout(resolve, 16));
      }
    }
  })();
});
pauseButton.addEventListener("click", () => {
  running = false;
  runGeneration += 1;
  say(busy ? "Pausing after the current batch…" : "Paused.");
  buttons();
});
resetButton.addEventListener("click", () => void (async () => {
  const current = client;
  const currentGeneration = generation;
  if (!current || busy || running) return;
  busy = true;
  inputHost.inert = true;
  buttons();
  try {
    const state = await current.request<State>("reset");
    if (currentGeneration === generation) {
      controls?.resetToDefaults();
      startTrace(ready!.descriptor.probes, state);
      display(state);
      say("Reset to the initial state and input defaults.");
    }
  } catch (error) {
    if (currentGeneration === generation) say(error instanceof Error ? error.message : String(error), true);
  } finally {
    if (currentGeneration === generation) { busy = false; inputHost.inert = false; buttons(); }
  }
})());
window.addEventListener("pagehide", () => {
  stopListening();
  generation += 1;
  runGeneration += 1;
  running = false;
  busy = false;
  ready = null;
  controls?.dispose();
  controls = null;
  client?.dispose();
  client = null;
  inputHost.inert = true;
  element("assembly-name").textContent = "Session closed";
  say("Session closed. Load an assembly to start again.");
  buttons();
});
