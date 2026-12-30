import "./oboeLive.css";
import source from "./oboeLive.worklet.js?raw";
import wasm from "./oboeLive.wasm?url";
import type { createOboeStage, PickupGeometry } from "./oboeStage";
import { fingerPorts, thumbRest } from "./oboeContacts";
import { contactForce } from "./windContacts";
import { createLiveAudioContext } from "./live/liveAudio";
import { midiPermission } from "./live/midiInput";
import { listenToMidi } from "./live/midiPorts";
import { monophonicMidi, type Held } from "./live/monophonicMidi";
import { oboeGesture, tongueRate } from "./oboeMidi";
// @ts-expect-error Shared post-solve autocorrelation in the Partita packer.
import { frequency } from "../tools/oboe-pitch.mjs";

const el = (id: string) => document.getElementById(id)!;
const input = (id: string) => el(id) as HTMLInputElement;
const canvas = el("oboe") as HTMLCanvasElement;
const trace = el("trace") as HTMLCanvasElement;
const mic = el("mic") as HTMLSelectElement;
let listening: PickupGeometry | undefined;
const keyboard = el("keys"),
  status = el("status"),
  demo = el("demo") as HTMLButtonElement;
const audioCode = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
const worker = new Worker(audioCode, { type: "module" });
const bridge = new MessageChannel();
const url = new URL(wasm, location.href).href;
const breath = input("breath"),
  vibrato = input("vibrato"),
  room = input("room");
let context: AudioContext | undefined,
  dry: GainNode | undefined,
  wet: GainNode | undefined,
  monitor: GainNode | undefined;
let stage: Awaited<ReturnType<typeof createOboeStage>> | undefined;
let view = "instrument",
  probe: Float32Array,
  idle: Float32Array,
  playing = false,
  failed = false,
  gaps = 0;
let frame = 0,
  last = 0,
  pitchTime = 0;
let signal = new Float32Array(1024);
let recovery: { rows: Float32Array; end: number; pose: Float32Array } | undefined;

function clearSignal() {
  playing = false;
  recovery = undefined;
  signal.fill(0);
  probe = idle;
  el("hz").textContent = "— Hz";
  repaint();
}
function fail(why?: unknown) {
  if (failed) return;
  failed = true;
  worker.terminate();
  void context?.close();
  stop();
  subscription?.dispose();
  subscription = undefined;
  el("ports").textContent = "MIDI off · Audio unavailable";
  el("enable").hidden = true;
  for (const button of [...buttons, demo, midi, el("tongue") as HTMLButtonElement]) button.disabled = true;
  midi.setAttribute("aria-pressed", "false");
  el("retry").hidden = false;
  clearSignal();
  status.textContent = "Audio unavailable · " + (!window.isSecureContext ? "Use HTTPS or localhost"
    : typeof why === "string" ? why : "The oboe did not load. Check the connection");
  status.className = "warn";
}
el("retry").onclick = () => location.reload();
const route = new URL(location.href);
function showRenderer(name: string) {
  el("renderer").textContent = name.includes("WebGPU") ? "WebGPU · Studio" : name;
}
canvas.parentElement!.addEventListener("oboe-renderer", (e) => {
  showRenderer((e as CustomEvent<string>).detail);
});
const ready = new Promise<{
  impulse: Float32Array; module: WebAssembly.Module | null; prime: number; ring?: SharedArrayBuffer;
}>((resolve, reject) => {
  worker.onerror = () => {
    reject();
    fail();
  };
  worker.onmessage = ({ data }) => {
    if (failed) return;
    if (data.error) {
      reject();
      fail();
      return;
    }
    probe = idle = data.idle;
    listening = data.geometry.listening;
    repaint();
    resolve(data);
    const direct = !!data.module;
    route.searchParams.set("audio", direct ? "buffered" : "direct");
    const change = el("latency") as HTMLAnchorElement;
    change.href = route.href;
    change.textContent = direct ? "Switch to buffered audio" : "Try direct audio";
    el("engine").textContent = (direct ? "Direct" : "Buffered") + " · 48 kHz";
    el("engine").dataset.transport = direct ? "direct" : data.ring ? "shared" : "port";
    el("timing").textContent =
      data.ms.toFixed(2) + " ms per 128 frames in the startup test. Audio budget 2.67 ms. "
      + (direct ? "Direct audio follows the keyboard on the audio thread."
        : "Buffered audio can queue up to " + data.lookahead + " ms of playing. Direct audio responds faster.");
    status.textContent = context ? "Starting audio…" : "Ready · Press a key";
    void Promise.all([import("./oboeStage"), import("./anatomy/valve")])
      .then(([{ createOboeStage }, { oralValve }]) => createOboeStage(canvas, data.geometry, oralValve, idle))
      .then((result) => {
        stage = result;
        showRenderer(result.backend);
        draw();
      })
      .catch((error) => {
        showRenderer("3D unavailable");
        el("caption").textContent = "Audio and measurements remain available.";
        console.warn("Oboe view", error);
      });
  };
  worker.postMessage({ url, link: bridge.port1, mode: route.searchParams.get("audio") }, [bridge.port1]);
});
void ready.catch(fail);

const inside = el("inside"), replay = el("replay") as HTMLButtonElement;
const lips = el("lips");
const position = input("position");
const digits = ["L index", "L middle", "L ring", "R index", "R middle", "R ring",
  "L little", "R little", "L thumb"];
const oral = 119 + digits.length * 5, sensors = oral + 22;
const digit = el("digit") as HTMLSelectElement;
digits.forEach((name, i) => digit.add(new Option(name, String(i))));
digit.add(new Option("R thumb", "9"));
digit.onchange = () => { plotMotion(); draw(); };
const recent: Float32Array[] = [];
let motion: Float32Array[] = [], selected = 0, peak = 0, following = 0, captured = 0;
let stroke: Float32Array[] = [], ringing = 0, strokeFinger = 0;
type Snapshot = { rows: Float32Array[]; finger: number; start?: number };
let slow: Snapshot | undefined;
let replayFrame = 0;
const recording = () => view === "mouth" ? stroke : motion;
const lastFinger = () => view === "mouth" ? strokeFinger : captured;
function movingFinger(rows: Float32Array[]) {
  // A fast key may have finished moving before this capture began.
  // Follow the largest measured excursion *within* the displayed span.
  let best = selected, largest = 0.00005;
  for (let i = 0; i < digits.length; i++) {
    const travel = rows.map(row => row[120 + 5 * i]!);
    const span = Math.max(...travel) - Math.min(...travel);
    if (span > largest) { best = i; largest = span; }
  }
  return best;
}

// A common x coordinate for both sensors. Use fixed physical scales
// across gestures, leaving even a small touch at its measured height.
let plotted: Float32Array[] | undefined, plottedFinger = -1;
function plotMotion() {
  const rows = slow?.rows ?? recording();
  const finger = digit.value === "-1" ? slow?.finger ?? lastFinger() : Number(digit.value);
  const j = 120 + 5 * finger;
  const support = finger === 9;
  const travel = (row: Float32Array) => support ? thumbRest(row, 119).depth : row[j]!;
  const x = (i: number) => 200 * i / Math.max(1, rows.length - 1);
  if (plotted !== rows || plottedFinger !== finger) {
    plotted = rows;
    plottedFinger = finger;
    const curve = (value: (row: Float32Array) => number, bottom: number, scale: number) =>
      rows.map((row, i) => (i ? "L" : "M") + x(i) + " " + (bottom - scale * value(row))).join("");
    el("tongueCurve").setAttribute("d", curve(row => row[oral]!, 17, 15));
    el("keyCurve").setAttribute("d", curve(travel, 35, 15 / (support ? 0.006 : 0.004)));
    el("fingerLabel").textContent = (support ? "R pad" : digits[finger]) + " · mm";
  }
  const i = position.valueAsNumber, row = rows[i];
  el("timeMarker").setAttribute("transform", "translate(" + x(i) + ")");
  if (row) position.setAttribute("aria-valuetext",
    (i * 128 / 48).toFixed(1) + " ms, tongue " + contactForce(row[oral]!) +
    ", " + (support ? "R thumb estimated compression " : digits[finger] + " travel ") +
    (1000 * travel(row)).toFixed(2) + " mm");
  else position.removeAttribute("aria-valuetext");
}
function timeline() {
  if (slow) return;
  const rows = recording();
  replay.disabled = position.disabled = rows.length === 0;
  position.max = String(Math.max(0,rows.length-1));
  position.value = position.max;
  if (view === "mouth" || view === "hands") plotMotion();
}

function remember(row: Float32Array) {
  const last = recent.at(-1) ?? idle;
  recent.push(row);
  if (recent.length > 48) recent.shift();
  // Keep the approach and the spring return. Detect real slider travel
  // in metres, so a repeated tongue stroke leaves the last change intact.
  for (let i = 0; i < digits.length; i++) {
    const j = 120 + 5 * i;
    const moved = Math.abs(row[j]! - last[j]!);
    if (moved < 0.00005) continue;
    if (!following) peak = 0;
    if (moved > peak) {
      peak = moved;
      selected = i;
    }
    following = 18;
  }
  if (following && !--following) {
    motion = recent.slice();
    captured = movingFinger(motion);
    timeline();
  }
  // Keep the release *into* air. The contact at the end of a note
  // lifts after the breath dies, and must not replace its attack.
  if (row[oral]! > 0) ringing = 0;
  else if (last[oral]! > 0 && row[118]! > 0 && row[118]! >= last[118]! * .85) ringing = 12;
  if (ringing && !--ringing) {
    stroke = recent.slice(-30);
    strokeFinger = movingFinger(stroke);
    timeline();
  }
}
function livePose() {
  cancelAnimationFrame(replayFrame);
  slow = undefined;
  replay.setAttribute("aria-pressed", "false");
  replay.textContent = "Replay";
  timeline();
}
// The audio thread sleeps between notes. Follow its last respiratory
// projection on the audio clock until a new packet supersedes it.
// Keep this out of the contact history used for slowing down an attack.
function restingPose() {
  if (!recovery || !context) return probe;
  const { rows, end, pose } = recovery;
  const step = Math.floor((context.currentTime * 48000 - end) / 960);
  const offset = Math.min(rows.length, step * 7) - 7;
  if (offset < 0) {
    if (context.state === "running") repaint();
    return probe;
  }
  pose.set(rows.subarray(offset, offset + 5), oral + 10);
  pose[oral + 16] = rows[offset + 5]!;
  pose[oral + 17] = rows[offset + 6]!;
  // The projection advances only the chest. Do not present the last
  // cheek position and expiratory load as measurements of the inhale.
  pose.fill(0, oral + 18);
  // Allow redistribution between the two lungs after the lips close.
  if (offset + 7 < rows.length && context.state === "running"
    && (step < 10 || rows[offset - 7 * 9 + 6]! > 0)) repaint();
  return pose;
}
function draw() {
  if (!probe) return;
  if (view === "sound" && listening) {
    const tap = Number(mic.value);
    const [along, above] = listening.seats[tap]!;
    const ms = (d: number) => (1000*d/listening!.soundSpeed).toFixed(2);
    let far = 0, near = Infinity;
    for (const [x, y, z] of listening.outlets) {
      const distance = Math.hypot(.648 + along! - x!, y!, above! - z!);
      far = Math.max(far, distance);
      near = Math.min(near, distance);
    }
    const message = "Bell " + ms(Math.hypot(along!, above!)) + " ms · Holes " + ms(near) + "–" + ms(far)
      + " ms\nFlow now · Amber out / blue in";
    if (el("caption").textContent !== message) el("caption").textContent = message;
    return stage?.draw(view, probe, "soaked", { tap });
  }
  if (view === "whole") {
    const row = restingPose(), intake = row[oral+16] ?? 0;
    let load = 0;
    for (let j = 121; j < oral; j += 5) load += row[j]!;
    el("contact").textContent = (intake > 1e-8 ? "Inhale " + (1000*intake).toFixed(2) + " L/s"
      : "Lungs " + Math.round(1e6 * (row[oral+10]! + row[oral+11]!)) + " mL")
      + "\nLips " + (row[oral+4]! + row[oral+5]!).toFixed(2) + " · Keys " + load.toFixed(2) + " N";
    return stage?.draw(view, row, "soaked", { inside: inside.getAttribute("aria-pressed") === "true" });
  }
  if (view === "chest") {
    const row = restingPose();
    const ml = (i: number) => Math.round(row[i]! * 1e6);
    const intake = row[oral+16] ?? 0;
    const cage = inside.getAttribute("aria-pressed") === "true";
    el("contact").textContent = cage && row[118]! > 0 && !intake
      ? "Muscles " + (row[oral+13]! / 1000).toFixed(2) + " · Recoil " + (row[oral+20]! / 1000).toFixed(2)
        + " kPa\nFlow " + ml(oral+19) + " mL/s · Δp " + Math.round(row[oral+21]!) + " Pa"
      : "Left " + ml(oral+10) + " · Right " + ml(oral+11) + " mL"
      + "\nDiaphragm " + (1000*row[oral+12]!).toFixed(1) + " mm · "
      + (intake > 1e-8 ? "In " + (1000*intake).toFixed(2) + " L/s" : "Limit " + (row[oral+14]!/1000).toFixed(1) + " kPa");
    return stage?.draw(view, row, "soaked", { inside: cage });
  }
  if (view !== "hands" && view !== "mouth") return stage?.draw(view, probe, "soaked");
  let row = probe, finger = selected;
  if (slow) {
    const index = slow.start === undefined ? position.valueAsNumber
      : Math.floor((performance.now() - slow.start) / (18 * 128 / 48));
    if (index < slow.rows.length) {
      row = slow.rows[index]!;
      finger = slow.finger;
      position.value = String(index);
      plotMotion();
    } else livePose();
  }
  const reading = !slow ? "Live" : slow.start !== undefined ? "1/18 speed"
    : (position.valueAsNumber*128/48).toFixed(1)+" ms";
  const pinned = view === "hands" ? Number(digit.value) : -1;
  if (pinned >= 0) finger = pinned;
  const j = 119 + finger * 5;
  const tip = row[oral]! > 0 ? contactForce(row[oral]!) : (1000*row[oral+1]!).toFixed(2)+" mm";
  const outside=view === "mouth" && lips.getAttribute("aria-pressed") === "true";
  if (outside && !slow) row = restingPose();
  const rest = pinned === 9 ? thumbRest(row, 119) : undefined;
  el("contact").textContent = outside
    ? (row[oral+17] ?? 0) > 0 ? "Inhale · " + (1000*row[oral+16]!).toFixed(2) + " L/s\nCorners open "
      + (1000*row[oral+17]!).toFixed(1) + " mm"
      : "Lips · " + reading + "\n" + (1000*row[oral+6]!).toFixed(2) + " / " + (1000*row[oral+7]!).toFixed(2)
        + " mm · Cheek " + (1000*row[oral+18]!).toFixed(2) + " mm"
    : view === "mouth"
    ? "Tip " + tip + " · " + reading + "\nLips " + row[oral+4]!.toFixed(2) + " / " + row[oral+5]!.toFixed(2) + " N"
    : rest ? "Rest · " + reading + "\n≈" + contactForce(rest.force) + " · " + (1000*rest.depth).toFixed(2) + " mm"
    : (pinned < 0 ? digits[finger] : "Hole " + (fingerPorts[finger]! + 1)) + " · " + reading
      + "\n" + contactForce(row[j+2]!) + " · " + (1000 * row[j + 1]!).toFixed(2) + " mm";
  stage?.draw(outside ? "lips" : view, row, "soaked", {
    inside: inside.getAttribute("aria-pressed") === "true",
    port: fingerPorts[pinned] ?? -1, rest: !!rest,
  });
}
lips.onclick = () => {
  const outside = lips.getAttribute("aria-pressed") !== "true";
  lips.setAttribute("aria-pressed", String(outside));
  inside.title = outside ? "Look along the lip seal" : "Look at the contact between tongue and reed";
  draw();
};
inside.onclick = () => {
  inside.setAttribute("aria-pressed", String(inside.getAttribute("aria-pressed") !== "true"));
  draw();
};
function inspect(automatic: boolean) {
  cancelAnimationFrame(replayFrame);
  slow = { rows: slow?.rows ?? recording(), finger: slow?.finger ?? lastFinger(),
    start: automatic ? performance.now() : undefined };
  replay.setAttribute("aria-pressed", "true");
  replay.textContent = "Live";
}
position.oninput = () => {
  inspect(false);
  draw();
};
replay.onclick = () => {
  if (slow) {
    livePose();
    draw();
    return;
  }
  inspect(true);
  function advance() {
    draw();
    if (slow?.start !== undefined) replayFrame = requestAnimationFrame(advance);
  }
  advance();
};
const captions: Record<string, string> = {
  instrument: "Drag to turn · Scroll to zoom",
  keys: "Watch the cups rise off the seats",
  hands: "See the fingertips load the springs",
  reed: "The air jet draws the blades together",
  bore: "Bore pressure · Amber positive / blue negative",
  vents: "Outlet flow · Amber out / blue in",
};
for (const button of document.querySelectorAll<HTMLButtonElement>("[data-view]")) {
  button.onclick = () => {
    if (view === "sound" && button.id === "paths") {
      document.querySelector<HTMLButtonElement>('[data-view="instrument"]')!.click();
      return;
    }
    document.querySelector('[data-view][aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
    view = button.dataset.view!;
    const moving = view === "hands" || view === "mouth", body = moving || view === "chest" || view === "whole";
    // A tongue stroke and a change of fingering need not be the same
    // event. Carry the exact capture across both cameras while inspecting.
    if (!moving || !slow) livePose();
    el("grip").hidden = !body;
    digit.hidden = view !== "hands";
    lips.hidden = view !== "mouth";
    lips.setAttribute("aria-pressed","false");
    replay.hidden = el("timingStrip").hidden = !moving;
    inside.hidden = !body;
    inside.textContent = view === "hands" ? "Anatomy" : view === "whole" ? "Inside" : view === "chest" ? "Rib cage" : "Zoom";
    inside.title = view === "hands" ? "See bones and tendons" : view === "whole" ? "See the mouth, the lungs, the muscles and the bones" : view === "chest"
      ? "Show the front of the rib cage" : "Look at the contact between tongue and reed";
    inside.setAttribute("aria-pressed","false");
    replay.title = "See the last " + (view === "hands" ? "change of fingering" : "tongue stroke") + " at 1/18 speed";
    el("caption").hidden = !el("grip").hidden;
    button.setAttribute("aria-pressed", "true");
    el("caption").textContent = captions[view] ?? "";
    draw();
  };
}
el("reset").onclick = () => stage?.reset();
mic.onchange = () => {
  gesture({ mic: Number(mic.value) });
  repaint();
};

function paint(time: number) {
  frame = 0;
  if ((playing || recovery) && time - last < 30) {
    frame = requestAnimationFrame(paint);
    return;
  }
  last = time;
  const c = trace.getContext("2d")!,
    d = Math.min(devicePixelRatio, 2);
  const w = Math.round(trace.clientWidth * d),
    h = Math.round(trace.clientHeight * d);
  if (trace.width !== w || trace.height !== h) {
    trace.width = w;
    trace.height = h;
  }
  c.clearRect(0, 0, w, h);
  c.lineWidth = d * 1.4;
  c.strokeStyle = "#79ead0";
  const fullScale = mic.value === "3" ? 3 : mic.value === "0" ? 1 : 2;
  const range = "21 ms · ±" + fullScale + " Pa";
  if (el("scale").textContent !== range) el("scale").textContent = range;
  c.beginPath();
  for (let i = 0; i < signal.length; i++)
    c.lineTo((i * w) / (signal.length - 1), h * (0.5 - 10 * signal[i]! / fullScale));
  c.stroke();
  if (!probe) return;
  if (time - pitchTime > 80 || !playing) {
    const f = playing && signal.some((v) => Math.abs(v) > 0.001) && frequency(signal);
    el("hz").textContent = (f ? f.toFixed(1) : "—") + " Hz";
    pitchTime = time;
  }
  el("pa").textContent = (probe[118]! / 1000).toFixed(2) + " kPa";
  el("gap").textContent = Math.round(probe[115]! * 1e6) + " μm";
  draw();
}
function repaint() {
  if (!frame) frame = requestAnimationFrame(paint);
}
new ResizeObserver(repaint).observe(trace);
function mix() {
  const value = room.valueAsNumber / 100;
  el("mix").textContent = room.value + "%";
  if (context && wet && dry) {
    wet.gain.setTargetAtTime(value, context.currentTime, 0.012);
    dry.gain.setTargetAtTime(1 - value, context.currentTime, 0.012);
  }
}
let midiTime: number | undefined;
let pendingGestures: Int32Array | undefined;
function gesture(data: object) {
  if (!failed && connected) {
    const stamp = Math.round((midiTime ?? performance.now()) * 48);
    // Wake the producer even while the audio bank is full. It yields
    // to the event queue until every posted stroke has arrived.
    if (pendingGestures) {
      Atomics.add(pendingGestures, 1, 1);
      Atomics.notify(pendingGestures, 0, 1);
    }
    connected.postMessage({ ...data, stamp });
  }
}
let connected: Worker | MessagePort | undefined;
const attack = input("attack"), lift = input("release"), bend = input("bend"), lip = input("lip");
const repeats = input("repeats"), repeatRate = el("repeatRate");
let breathStrip: number | undefined;
function showRate(hz: number) {
  const text = hz ? hz.toFixed(1) + "/s" : "Off";
  if (repeatRate.textContent !== text) repeatRate.textContent = text;
}
const strokes = {
  natural: "Overlap keys to slur. The tongue helps with register changes.",
  slur: "Overlap to keep the tongue clear, even on a leap. Release to let the breath taper.",
  portato: "Keep the air moving. Brush the reed between notes, even when the keys overlap.",
  detached: "Start and stop with the tongue. Tap quickly for short, separated notes.",
};
let articulation: keyof typeof strokes = "natural";
const strokeButtons = document.querySelectorAll<HTMLButtonElement>("[data-stroke]");
function setStroke(value: keyof typeof strokes) {
  articulation = value;
  for (const button of strokeButtons)
    button.setAttribute("aria-pressed", String(button.dataset.stroke === value));
  el("stroke").textContent = strokes[value];
  gesture({ articulation });
}
for (const button of strokeButtons)
  button.onclick = () => setStroke(button.dataset.stroke as keyof typeof strokes);
const controls = () => ({
  breath: breath.valueAsNumber / 100,
  vibrato: vibrato.valueAsNumber / 100,
  attack: attack.valueAsNumber / 127,
  repeats: repeats.valueAsNumber / 127,
  breathStrip,
  bend: bend.valueAsNumber,
  lip: lip.valueAsNumber / 100,
});
function expression() {
  el("pressure").textContent = breath.value + "%";
  el("depth").textContent = vibrato.value + "%";
  el("strike").textContent = attack.value;
  el("lift").textContent = lift.value;
  el("slide").textContent = bend.value + " st";
  el("colour").textContent = lip.value + "%";
  const hz = tongueRate(repeats.valueAsNumber / 127);
  repeats.setAttribute("aria-valuetext", hz ? hz.toFixed(1) + " strokes per second" : "Off");
  showRate(hz);
  if (connected) update();
}
room.oninput = mix;
const level = input("level");
level.oninput = () => {
  if (monitor && context) monitor.gain.setTargetAtTime(level.valueAsNumber, context.currentTime, 0.012);
};
const playerControls = [breath, vibrato, attack, lift, bend, lip, repeats];
for (const slider of playerControls) slider.oninput = expression;
el("neutral").onclick = () => {
  for (const slider of playerControls) slider.value = slider.defaultValue;
  setStroke("natural");
  expression();
};
mix();
expression();
// A call, a locked phone or a refused start leaves the clock standing. The
// instrument stays loaded and goes on from the next touch.
function follow() {
  if (!connected || failed) return;
  const paused = context?.state !== "running";
  if (paused) {
    stop();
    clearSignal();
  }
  el("enable").hidden = !paused;
  status.textContent = paused ? "Audio paused · Play a key to go on" : "Live · 48 kHz";
  status.className = paused ? "" : "live";
}
let clean = 0;
async function connect(ctx: AudioContext) {
  const [{ impulse: ir, module, prime, ring }] = await Promise.all([
    ready,
    ctx.audioWorklet.addModule(audioCode),
    ctx.resume().catch(() => {}),
  ]);
  if (failed) return;
  if (ctx.sampleRate !== 48000) {
    fail("This device does not play at 48 kHz");
    return;
  }
  const node = new AudioWorkletNode(ctx, "live-oboe", {
    numberOfInputs: 0,
    outputChannelCount: [1],
    processorOptions: { module, prime, ring },
  });
  node.onprocessorerror = () => fail("The sound engine stopped");
  if (module || ring) {
    if (ring) pendingGestures = new Int32Array(ring, 0, 2);
    else worker.terminate();
    bridge.port2.close();
  } else node.port.postMessage(bridge.port2, [bridge.port2]);
  node.port.onmessage = ({ data }) => {
    if (failed || ctx.state !== "running") return;
    if (data === "underrun") {
      status.textContent = "Audio buffer ran dry × " + ++gaps;
      status.className = "warn";
      clearTimeout(clean);
      clean = window.setTimeout(() => {
        gaps = 0;
        follow();
      }, 6000);
      return;
    }
    signal = data.trace.subarray(0, 1024);
    for (let i = 0; i < data.rows; i++) {
      const start = 1024 + i * sensors;
      probe = data.trace.subarray(start, start + sensors);
      remember(probe);
    }
    playing = data.active;
    recovery = undefined;
    if (!playing) {
      if (data.recovery?.length) {
        const pose = new Float32Array(sensors);
        pose.set(probe);
        recovery = { rows: data.recovery, end: data.end, pose };
      }
      recent.length = 0;
      following = ringing = 0;
    }
    if (audition && data.demo >= 0 && demoKey !== data.demo) {
      demo.textContent = "■ End phrase";
      demoKey = data.demo;
      highlight(demoKey);
    } else if (audition && data.demo < 0 && demoKey !== null) {
      cancelDemo();
      highlight(null);
    }
    repaint();
  };
  const stereo = ctx.createBuffer(2, ir.length / 2, 48000);
  for (let i = 0; i < 2; i++)
    stereo.getChannelData(i).set(ir.subarray(i * stereo.length, (i + 1) * stereo.length));
  const space = ctx.createConvolver();
  space.normalize = false;
  space.buffer = stereo;
  dry = ctx.createGain();
  wet = ctx.createGain();
  wet.gain.value = room.valueAsNumber / 100;
  dry.gain.value = 1 - wet.gain.value;
  monitor = ctx.createGain();
  monitor.gain.value = level.valueAsNumber;
  node.connect(dry).connect(monitor);
  node.connect(space).connect(wet).connect(monitor);
  monitor.connect(ctx.destination);
  connected = module ? node.port : worker;
  device.textContent = "";
  follow();
  // A download or a permission dialog can outlast several taps. Start
  // from the keys still held, without replaying earlier movements.
  active = undefined;
  gesture({ mic: Number(mic.value) });
  gesture({ articulation });
  update();
  if (audition) gesture({ demo: true });
}
function start() {
  if (failed) return false;
  if (context) {
    if (context.state !== "running") void context.resume().catch(follow);
    return true;
  }
  try {
    context = createLiveAudioContext();
    status.textContent = "Starting audio…";
    context.onstatechange = follow;
    void connect(context).catch(fail);
    return true;
  } catch {
    fail();
    return false;
  }
}

const names = "C C♯ D D♯ E F F♯ G G♯ A A♯ B".split(" ");
const letters = "ZSXDCVGBHNJMQ2W3ER5T6Y7UI";
const buttons: HTMLButtonElement[] = [];
const mapping = new Map<string, number>();
const held = new Map<string, Held>();
let active: ReturnType<typeof oboeGesture> | undefined;
let previousOwner = "";
let resetting = false;
const drags = new Set<number>();
let activation = 0;
let white = 0;
for (const [i, letter] of [...letters].entries()) {
  const name = names[i % 12]! + (4 + Math.floor(i / 12));
  const black = name.includes("♯");
  const b = document.createElement("button");
  b.dataset.key = String(i);
  b.className = black ? "black" : "white";
  b.style.setProperty("--i", String(white));
  if (!black) white++;
  b.setAttribute("aria-label", name + " · " + letter);
  b.setAttribute("aria-pressed", "false");
  b.innerHTML = "<kbd>" + letter + "</kbd><small>" + name + "</small>";
  b.onclick = (e) => {
    if (e.detail !== 0 || ("pointerType" in e && e.pointerType)) return;
    // Each keyboard or assistive activation owns its own release timer.
    const id = "click" + ++activation;
    press(id, i);
    setTimeout(() => release(id), 350);
  };
  mapping.set((/\d/.test(letter) ? "Digit" : "Key") + letter, i);
  buttons.push(b);
  keyboard.append(b);
}
const current = () => Array.from(held.values()).at(-1);
function highlight(key: number | null) {
  for (const [i, b] of buttons.entries()) {
    b.classList.toggle("down", heldHas(i));
    b.setAttribute("aria-pressed", String(i === key));
  }
  el("note").textContent = key === null ? "—" : buttons[key]!.querySelector("small")!.textContent;
}
function heldHas(i: number) {
  for (const finger of held.values()) if (!finger.read && finger.note === i + 60) return true;
  return false;
}
let audition = false,
  demoKey: number | null = null;
function cancelDemo() {
  audition = false;
  demoKey = null;
  demo.textContent = "▶ Hear a phrase";
}
function press(id: string, key: number) {
  if (held.get(id)?.note === key + 60 || !start()) return;
  held.delete(id);
  held.set(id, { note: key + 60 });
  update(false, undefined, undefined, undefined, true);
}
function release(id: string) {
  if (held.delete(id)) update();
}
function stop() {
  cancelDemo();
  held.clear();
  // Pointer capture survives Escape and can outlive focus. Require a
  // new press before a drag can play again, even after leaving the keys.
  drags.clear();
  resetting = true;
  // Every note ends. A controller's wheels, pedals and zones are still
  // where they were, and it will not send them again.
  attach.clear();
  resetting = false;
  previousOwner = "";
  active = undefined;
  showRate(tongueRate(controls().repeats));
  el("device").textContent = "";
  highlight(null);
  gesture({ key: null, stop: true });
}
function tongue() {
  if (current()) update(true);
}
const midi = el("midi") as HTMLButtonElement;
const ports = el("ports"), device = el("device"), enable = el("enable");
let subscription: ReturnType<typeof listenToMidi> | undefined;
let requested = false;
let shownCount = 0;

// Both keyboards and the pointers share the same ordered set of fingers.
// Moving a control on a held note must not start another breath.
function update(tongue = false, releaseVelocity?: number, cancel?: string, _time?: number, pressed = false) {
  if (resetting || failed) return;
  const owner = Array.from(held.keys()).at(-1);
  const finger = owner === undefined ? undefined : held.get(owner);
  const cut = cancel !== undefined && previousOwner.startsWith(cancel);
  if (owner === undefined || !finger) {
    showRate(tongueRate(controls().repeats));
    if (active || cut) {
      const speed = releaseVelocity ?? lift.valueAsNumber / 127;
      gesture({ key: null, release: Math.round(22 - 10 * speed), stop: cut });
      active = undefined;
      highlight(null);
      device.textContent = "";
    } else if (!cancel) {
      const { key: _, ...rest } = oboeGesture(0, controls());
      gesture(rest);
    }
    return;
  }
  if (audition) cancelDemo();
  const midi = finger.read?.();
  const next = oboeGesture(finger.note - 60, controls(), midi);
  showRate(next.tongueHz);
  const { key, ...shape } = next;
  // An overlapping unison is another attack, including on a different
  // channel or pointer. Releasing it to an older unison is continuous.
  tongue ||= pressed && active?.key === key;
  if (!active || key !== active.key || tongue) gesture({ ...next, tongue, legato: midi?.legato });
  else if (active.breath !== next.breath || active.vibrato !== next.vibrato || active.tongueHz !== next.tongueHz ||
           active.travel !== next.travel || active.lip !== next.lip || active.strike !== next.strike) gesture(shape);
  if (shownCount !== held.size || owner !== previousOwner || key !== active?.key || cancel) highlight(key);
  shownCount = held.size;
  previousOwner = owner;
  active = next;
  const info = finger.device ? finger.device + " · Breath " + Math.round(100 * next.breath) + "%" : "";
  if (device.textContent !== info) device.textContent = info;
}
const attach = monophonicMidi(held, {
  available() {
    if (failed || document.hidden) return false;
    if (connected && context?.state === "running") return true;
    enable.hidden = false;
    device.textContent = context ? "Waiting for sound · Play again when live" : "Enable sound, then play a note";
    return false;
  },
  supports: (note) => note >= 60 && note <= 84,
  omniAccessories: true,
  lastBreath(value) {
    // A breath box can accompany a typed or touched fingering with
    // no note messages. For MIDI keys the shared MPE layer owns CC2.
    breathStrip = value;
    const finger = current();
    if (finger && !finger.read) update();
  },
  outside(name, note) {
    device.textContent = name + " · Note " + note + " is outside C4–C6";
  },
  changed: update,
});

function midiButton(on: boolean) {
  midi.setAttribute("aria-pressed", String(on));
  midi.textContent = on ? "Disconnect MIDI" : "Connect MIDI";
}
function connectMidi() {
  if (failed || subscription || midi.hidden) return;
  requested = true;
  midiButton(true);
  let refused = false;
  const input = listenToMidi((id, name) => {
    const player = attach(id, name);
    return {
      reset: player.reset,
      accept(message, time) {
        // Several messages can arrive on the same turn of the UI thread.
        // Keep the interval between their original Web MIDI timestamps.
        midiTime = time;
        try {
          player.accept(message, time);
        } finally {
          midiTime = undefined;
        }
      },
    };
  }, (text, denied) => {
    ports.textContent = text;
    if (denied) {
      refused = true;
      midiButton(false);
      subscription?.dispose();
      subscription = undefined;
      if (!context) enable.hidden = true;
    }
  });
  if (refused) input.dispose();
  else subscription = input;
}
midi.onclick = () => {
  if (subscription) {
    subscription.dispose();
    subscription = undefined;
    midiButton(false);
    ports.textContent = "MIDI disconnected";
    device.textContent = "";
    enable.hidden = true;
  } else {
    connectMidi();
    start();
  }
};
enable.onclick = () => {
  if (start()) {
    enable.hidden = true;
    device.textContent = "";
  }
};
if (typeof navigator.requestMIDIAccess !== "function") {
  requested = true;
  midi.hidden = true;
  ports.textContent = "MIDI unavailable here · Use the keys or touch";
} else {
  void midiPermission().then((state) => {
    if (!requested && state === "granted") {
      connectMidi();
      if (subscription && !context) enable.hidden = false;
    }
  });
}

el("tongue").onclick = tongue;
el("stop").onclick = stop;
window.addEventListener("blur", stop);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
window.addEventListener("keydown", (e) => {
  // While Command is down a Mac never reports that another key came up.
  if (e.key === "Meta") for (const id of [...held.keys()]) if (mapping.has(id)) release(id);
  if (e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.code === "Escape") {
    stop();
    return;
  }
  // A focused piano key has a real down/up lifetime. Prevent its
  // synthetic click from starting a second 350 ms assistive tap.
  const focusKey = (e.target as HTMLElement)?.dataset?.key;
  if (focusKey !== undefined && ["Enter", "NumpadEnter", "Space"].includes(e.code)) {
    e.preventDefault();
    if (!e.repeat) press(e.code, Number(focusKey));
    return;
  }
  if (e.code === "Space" && current()) {
    e.preventDefault();
    if (!e.repeat) tongue();
    return;
  }
  const k = mapping.get(e.code);
  if (k === undefined) return;
  e.preventDefault();
  if (!e.repeat) press(e.code, k);
});
window.addEventListener("keyup", (e) => release(e.code));
function hit(e: PointerEvent) {
  const b = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>("[data-key]");
  const id = "p" + e.pointerId;
  if (b) press(id, Number(b.dataset.key));
  else release(id);
}
keyboard.onpointerdown = (e) => {
  if (failed || e.button !== 0) return;
  e.preventDefault();
  keyboard.setPointerCapture(e.pointerId);
  drags.add(e.pointerId);
  hit(e);
};
keyboard.onpointermove = (e) => {
  if (drags.has(e.pointerId) && keyboard.hasPointerCapture(e.pointerId)) hit(e);
};
function endDrag(e: PointerEvent) {
  drags.delete(e.pointerId);
  release("p" + e.pointerId);
}
keyboard.onlostpointercapture = keyboard.onpointercancel = endDrag;
keyboard.onpointerup = (e) => {
  // Some touch browsers grant transient audio activation on lift.
  if (context && context.state !== "running" && !failed) void context.resume().catch(follow);
  endDrag(e);
};
keyboard.oncontextmenu = (e) => e.preventDefault();

// A short A minor phrase. The same contacts can be taken over mid-note.
demo.onclick = () => {
  if (audition) {
    stop();
    return;
  }
  stop();
  if (!start()) return;
  audition = true;
  demo.textContent = "■ Preparing phrase…";
  update();
  gesture({ demo: true });
};
