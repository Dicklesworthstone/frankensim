import "./oboeLive.css";
import source from "./oboeLive.worklet.js?raw";
import wasm from "./oboeLive.wasm?url";
import { createOboeStage } from "./oboeStage";
// @ts-expect-error Shared post-solve autocorrelation in the Partita packer.
import { frequency } from "../tools/oboe-pitch.mjs";

const el = (id: string) => document.getElementById(id)!;
const input = (id: string) => el(id) as HTMLInputElement;
const canvas = el("oboe") as HTMLCanvasElement;
const trace = el("trace") as HTMLCanvasElement;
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
  playing = false,
  failed = false,
  gaps = 0;
let frame = 0,
  last = 0,
  pitchTime = 0;
let signal = new Float32Array(1024);

function fail() {
  if (failed) return;
  failed = true;
  worker.terminate();
  void context?.close();
  pending.length = 0;
  stop();
  demo.disabled = true;
  playing = false;
  repaint();
  status.textContent = "Audio unavailable · Reload in a current browser over HTTPS or localhost";
  status.className = "warn";
}
const route = new URL(location.href);
const ready = new Promise<{ impulse: Float32Array; module: WebAssembly.Module | null }>((resolve, reject) => {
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
    probe = data.idle;
    repaint();
    resolve(data);
    const direct = !!data.module;
    route.searchParams.set("audio", direct ? "buffered" : "direct");
    const change = el("latency") as HTMLAnchorElement;
    change.href = route.href;
    change.textContent = direct ? "Switch to buffered audio" : "Try direct audio";
    el("engine").textContent = (direct ? "Direct" : "Buffered") + " · 48 kHz";
    el("timing").textContent =
      data.ms.toFixed(2) + " ms per 128 frames in the startup test. Audio budget 2.67 ms.";
    status.textContent = context ? "Starting audio…" : "Ready · Press a key";
    void createOboeStage(canvas, data.geometry)
      .then((result) => {
        stage = result;
        el("renderer").textContent = result.backend;
        draw();
      })
      .catch(() => {
        el("caption").textContent = "3D unavailable · The audio runs independently";
      });
  };
  worker.postMessage({ url, link: bridge.port1, mode: route.searchParams.get("audio") }, [bridge.port1]);
});
void ready.catch(fail);

function draw() {
  if (probe) stage?.draw(view, probe, "soaked");
}
const captions: Record<string, string> = {
  instrument: "Drag to turn · Scroll to zoom",
  keys: "Pad lift follows the fingers over 10 ms",
  reed: "The air jet draws the blades together",
  bore: "Bore pressure · Amber positive / blue negative",
  vents: "Outlet flow · Amber out / blue in",
};
for (const button of document.querySelectorAll<HTMLButtonElement>("[data-view]")) {
  button.onclick = () => {
    document.querySelector('[data-view][aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
    view = button.dataset.view!;
    button.setAttribute("aria-pressed", "true");
    el("caption").textContent = captions[view]!;
    draw();
  };
}
el("reset").onclick = () => stage?.reset();

function paint(time: number) {
  frame = 0;
  if (playing && time - last < 30) {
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
  c.beginPath();
  for (let i = 0; i < signal.length; i++)
    c.lineTo((i * w) / (signal.length - 1), h * (0.5 - 10 * signal[i]!));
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
function gesture(data: object) {
  if (failed) return;
  if (connected) connected.postMessage(data);
  else pending.push(data);
}
let connected: Worker | MessagePort | undefined;
const pending: object[] = [];
function expression() {
  el("pressure").textContent = breath.value + "%";
  el("depth").textContent = vibrato.value + "%";
  if (context) gesture({ breath: breath.valueAsNumber / 100, vibrato: vibrato.valueAsNumber / 100 });
}
room.oninput = mix;
const level = input("level");
level.oninput = () => {
  if (monitor && context) monitor.gain.setTargetAtTime(level.valueAsNumber, context.currentTime, 0.012);
};
breath.oninput = vibrato.oninput = expression;
mix();
expression();
async function connect(ctx: AudioContext) {
  const [{ impulse: ir, module }] = await Promise.all([
    ready,
    ctx.audioWorklet.addModule(audioCode),
    ctx.resume(),
  ]);
  if (failed) return;
  if (ctx.sampleRate !== 48000) throw Error("Unsupported rate");
  const node = new AudioWorkletNode(ctx, "live-oboe", {
    numberOfInputs: 0,
    outputChannelCount: [1],
    processorOptions: { module },
  });
  node.onprocessorerror = fail;
  if (module) {
    worker.terminate();
    bridge.port2.close();
  } else node.port.postMessage(bridge.port2, [bridge.port2]);
  node.port.onmessage = ({ data }) => {
    if (failed) return;
    if (data === "underrun") {
      status.textContent = "Audio buffer ran dry × " + ++gaps;
      status.className = "warn";
      return;
    }
    signal = data.trace.subarray(0, 1024);
    probe = data.trace.subarray(1024);
    playing = data.active;
    if (audition && data.demo >= 0 && demoKey !== data.demo) {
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
  status.textContent = "Live · 48 kHz";
  status.className = "live";
  for (const event of pending) connected.postMessage(event);
  pending.length = 0;
}
function start() {
  if (failed) return false;
  if (context) {
    if (context.state !== "running") void context.resume().catch(fail);
    return true;
  }
  try {
    context = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
    status.textContent = "Starting audio…";
    void connect(context).catch(fail);
    expression();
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
const held = new Map<string, number>();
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
const current = () => Array.from(held.values()).at(-1) ?? null;
function highlight(key: number | null) {
  for (const [i, b] of buttons.entries()) {
    b.classList.toggle("down", heldHas(i));
    b.setAttribute("aria-pressed", String(i === key));
  }
  el("note").textContent = key === null ? "—" : buttons[key]!.querySelector("small")!.textContent;
}
function show(key: number | null, tongue = false, stop = false) {
  highlight(key);
  if (context) gesture({ key, tongue, stop });
}
function heldHas(i: number) {
  for (const k of held.values()) if (k === i) return true;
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
  if (held.get(id) === key || !start()) return;
  if (audition) cancelDemo();
  held.delete(id);
  held.set(id, key);
  show(key);
}
function release(id: string) {
  const before = current();
  if (!held.delete(id)) return;
  const after = current();
  if (before !== after) show(after);
  else highlight(after);
}
function stop() {
  cancelDemo();
  held.clear();
  // Pointer capture survives Escape and can outlive focus. Require a
  // new press before a drag can play again, even after leaving the keys.
  drags.clear();
  if (!connected) {
    pending.length = 0;
    expression();
  }
  show(null, false, true);
}
function tongue() {
  const k = current();
  if (k !== null) show(k, true);
}
el("tongue").onclick = tongue;
el("stop").onclick = stop;
window.addEventListener("blur", stop);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
window.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.code === "Escape") {
    stop();
    return;
  }
  if (e.code === "Space" && current() !== null) {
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
  if (context?.state === "suspended") void context.resume().catch(fail);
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
  demo.textContent = "■ End phrase";
  gesture({ demo: true });
};
