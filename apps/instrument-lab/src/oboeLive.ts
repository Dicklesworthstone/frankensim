import "./oboeLive.css";
import source from "./oboeLive.worklet.js?raw";
import wasm from "./oboeLive.wasm?url";
import { createOboeStage } from "./oboeStage";
import { midiPermission } from "./live/midiInput";
import { listenToMidi } from "./live/midiPorts";
import { monophonicMidi, type Held } from "./live/monophonicMidi";
import { oboeGesture } from "./oboeMidi";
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
  idle: Float32Array,
  playing = false,
  failed = false,
  gaps = 0;
let frame = 0,
  last = 0,
  pitchTime = 0;
let signal = new Float32Array(1024);

function clearSignal() {
  playing = false;
  signal.fill(0);
  probe = idle;
  el("hz").textContent = "— Hz";
  repaint();
}
function fail() {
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
  status.textContent = "Audio unavailable · Use HTTPS or localhost";
  status.className = "warn";
}
el("retry").onclick = () => location.reload();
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
    probe = idle = data.idle;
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
let midiTime: number | undefined;
function gesture(data: object) {
  if (!failed && connected) {
    const stamp = Math.round((midiTime ?? performance.now()) * 48);
    connected.postMessage({ ...data, stamp });
  }
}
let connected: Worker | MessagePort | undefined;
const attack = input("attack"), lift = input("release"), bend = input("bend"), lip = input("lip");
const controls = () => ({
  breath: breath.valueAsNumber / 100,
  vibrato: vibrato.valueAsNumber / 100,
  attack: attack.valueAsNumber / 127,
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
  if (connected) update();
}
room.oninput = mix;
const level = input("level");
level.oninput = () => {
  if (monitor && context) monitor.gain.setTargetAtTime(level.valueAsNumber, context.currentTime, 0.012);
};
const playerControls = [breath, vibrato, attack, lift, bend, lip];
for (const slider of playerControls) slider.oninput = expression;
el("neutral").onclick = () => {
  for (const slider of playerControls) slider.value = slider.defaultValue;
  expression();
};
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
    if (failed || ctx.state !== "running") return;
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
  el("enable").hidden = true;
  device.textContent = "";
  // A download or a permission dialog can outlast several taps. Start
  // from the keys still held, without replaying earlier movements.
  active = undefined;
  update();
  if (audition) gesture({ demo: true });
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
    context.onstatechange = () => {
      if (!connected || failed) return;
      const paused = context?.state !== "running";
      if (paused) {
        stop();
        clearSignal();
      }
      el("enable").hidden = !paused;
      status.textContent = paused ? "Audio paused" : "Live · 48 kHz";
    };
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
  update();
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
  subscription?.reset();
  resetting = false;
  previousOwner = "";
  active = undefined;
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
function update(tongue = false, releaseVelocity?: number, cancel?: string) {
  if (resetting || failed) return;
  const owner = Array.from(held.keys()).at(-1);
  const finger = owner === undefined ? undefined : held.get(owner);
  const cut = cancel !== undefined && previousOwner.startsWith(cancel);
  if (owner === undefined || !finger) {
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
  const next = oboeGesture(finger.note - 60, controls(), finger.read?.());
  const { key, ...shape } = next;
  if (!active || key !== active.key || tongue) gesture({ ...next, tongue });
  else if (active.breath !== next.breath || active.vibrato !== next.vibrato ||
           active.travel !== next.travel || active.lip !== next.lip || active.attack !== next.attack) gesture(shape);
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
    enable.hidden = !connected || context?.state === "running";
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
  update();
  gesture({ demo: true });
};
