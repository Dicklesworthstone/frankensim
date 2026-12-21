import wasm from "./harpsichordArm.wasm?url&no-inline";
import originalTable from "./harpsichordLive.bin?url&no-inline";
import tallTable from "./harpsichordTall.bin?url&no-inline";
import planedTable from "./harpsichordPlaned.bin?url&no-inline";
import coupledTable from "./harpsichordCoupled.bin?url&no-inline";
import processor from "./harpsichordLive.worklet.js?raw";
import { armSection, bones, liveGrip, manualKeys, type ContactGrip } from "./anatomy/manual.js";
import { midiPermission } from "./live/midiInput";
import { listenToMidi } from "./live/midiPorts";
import { MidiGestures } from "./live/midiGestures";
import { note } from "./harpsichordAtlas";
import type { Take } from "./harpsichord";
import type { Playing } from "./harpsichordHands";

const get = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const button = (id: string) => get<HTMLButtonElement>(id);
const codes = "A W S E D F T G Y H U J K O L P ;".split(" ");
const letters = codes.map((c) => (c === ";" ? "Semicolon" : "Key" + c));
const lower = ["KeyC", "KeyV", "KeyB", "KeyN", "KeyM", "Comma", "Period"];
const naturals = [0, 2, 4, 5, 7, 9, 11];
// A physical Enter or Space press can outlast its note and the whole
// manual. Don't let repeats activate a different control after Escape,
// focus changes or a return to the score. A fresh press after a missed
// key-up (for example, outside the window) always belongs to its new target.
const activationKeys = new Set<string>();
window.addEventListener("keydown", (e) => {
  if (!e.repeat) activationKeys.delete(e.code);
  else if (activationKeys.has(e.code)) {
    e.preventDefault();
    e.stopPropagation();
  }
}, true);
window.addEventListener("keyup", (e) => {
  if (activationKeys.delete(e.code)) e.preventDefault();
}, true);
const offsets: Record<string, [number, number]> = {
  "spruce-sitka": [0, 95980],
  "cedar-western-red": [95980, 95980],
  "gold-14k-px0314": [191960, 95848],
};
function construction(data: ArrayBuffer, take: Take) {
  if (!take.arm) {
    const [start, count] = offsets[take.wood]!;
    return { ports: new Float32Array(data, 4 * start, count), stop: 0 };
  }
  // The number of modes below the cutoff changes with the material.
  // Each construction has a two-word header with both section lengths.
  const sizes = new Uint32Array(data);
  let start = 0;
  for (const [wood, [, expected]] of Object.entries(offsets)) {
    const count = sizes[start++], stop = sizes[start++];
    if (count !== expected || !stop || stop % 118 || stop > 127 * 118 ||
        start + count + stop > sizes.length) break;
    if (wood === take.wood) return { ports: new Float32Array(data, 4 * start, count + stop), stop };
    start += count + stop;
  }
  throw Error("Missing bridge or stop modes for this construction.");
}
async function bytes(url: string, signal: AbortSignal) {
  const r = await fetch(url, { signal });
  if (!r.ok) throw Error("Missing instrument construction");
  return r.arrayBuffer();
}
// The bridge changes both the bending modes and the moment arm of each
// wire. Older catalogs use the original board, including in live play.
function boardTable({card, arm}: Take) {
  if (card.section_m) {
    if (card.section_m[0] === 0.0035 && card.section_m[1] === 0.0025 &&
      card.bridge_height_m === 0.01825 && card.bridge_width_m === 0.01125) return arm ? coupledTable : planedTable;
    throw Error("No live modes for this board thickness.");
  }
  if (card.bridge_height_m === 0.012 && card.bridge_width_m === 0.011) return originalTable;
  if (card.bridge_height_m === 0.01825 && card.bridge_width_m === 0.01125) return tallTable;
  throw Error("No live board for this bridge.");
}
let resources: ReturnType<typeof registerProcessor> | undefined;
async function load(context: AudioContext, table: string, signal: AbortSignal) {
  if (resources) return resources;
  if (!context.audioWorklet) throw Error("Live play needs AudioWorklet over HTTPS or localhost.");
  const [module, data] = await Promise.all([
    bytes(wasm, signal).then((src) => WebAssembly.compile(src)),
    bytes(table, signal),
  ]);
  // Compilation can finish after the player has returned to the score.
  signal.throwIfAborted();
  if (Object.values(offsets).some(([base, count]) => 4 * (base + count) > data.byteLength))
    throw Error("Incomplete instrument construction.");
  // Downloads belong to this visit. Registration belongs to the audio
  // context and must be shared even if the keyboard reopens mid-registration.
  return resources ??= registerProcessor(context, module, data, table).catch((e) => {
    resources = undefined;
    throw e;
  });
}
async function registerProcessor(context: AudioContext, module: WebAssembly.Module, data: ArrayBuffer, table: string) {
  const url = URL.createObjectURL(new Blob([processor], { type: "text/javascript" }));
  try {
    await context.audioWorklet.addModule(url);
    return { module, data, table };
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function manual(context: AudioContext, take: Take, paint: () => void) {
  const panel = get("manual"),
    keys = get("manualKeys"),
    bass = get("bassKeys"),
    strike = get<HTMLSelectElement>("strike"),
    releaseSpeed = get<HTMLSelectElement>("releaseSpeed"),
    stiffness = get<HTMLSelectElement>("liveStiffness"),
    weightSlider = get<HTMLInputElement>("liveWeight"),
    status = get("liveStatus");
  const field = new Uint8Array(2 * take.wires.length + take.wires.length / take.card.ranks);
  const contact = new Float32Array(56 * 12 + (take.arm ? 4 : 0));
  const centre = 500 * 61 * take.card.pitch_m;
  const tops = manualKeys(36, 56, 42.5, 2 * centre - 85, 9.82);
  const palms = [[centre - 150, -18, 52], [centre + 95, -18, 52]];
  const grips = new Map<number, ContactGrip>();
  const travel: Playing["travel"] = [];
  let relaxUntil = 0;
  const forces = new Map<string, number>();
  let sounding = false;
  let failed = false;
  const holders = new Map<string, number>();
  const pointers = new Set<number>();
  const tapReleases = new Map<number, number>();
  const visibleKeys = new Map<number, HTMLButtonElement>();
  const bassStart = () => Math.max(2, octave - 1) * 12 + 12;
  const abort = new AbortController(),
    options = { signal: abort.signal };
  let node: AudioWorkletNode | undefined;
  let octave = 4,
    ranks = 3;
  type Stroke = {
    frame: number; key: number; velocity: number; ranks: number;
    pressure: number; lift: number; pose?: number[];
  };
  // A late or suspended worklet would play every overdue event in the
  // same sample. Preserve only attacks still held, with their touch and ranks.
  const pending = new Map<number, Stroke>();
  // MIDI timestamps are on the performance clock. Preserve their spacing
  // within a quantum. Allow two quanta for delivery, rebasing after a
  // suspended or drifting clock. Never reorder merged inputs.
  let anchor = -Infinity, lastFrame = 0;
  function frame(stamp = 0) {
    const rendered = Math.round(context.currentTime * context.sampleRate);
    if (!Number.isFinite(stamp) || stamp <= 0) return lastFrame = Math.max(lastFrame, rendered);
    const now = performance.now(), scale = context.sampleRate / 1000;
    const origin = rendered - now * scale;
    if (Math.abs(origin - anchor) > 128) anchor = origin;
    const target = Math.round(anchor + Math.min(now, stamp) * scale) + 256;
    lastFrame = Math.max(lastFrame, rendered, target);
    return lastFrame;
  }
  function pressure(key: number) {
    let value = 0;
    for (const [id, note] of holders) if (note === key) {
      // A local controller must never load another device's hand.
      const local = id.startsWith("m") ? 0 : Number(weightSlider.value) / 100;
      value = Math.max(value, local, forces.get(id) ?? 0);
    }
    return value;
  }
  weightSlider.addEventListener("input", () => {
    const local = new Set<number>();
    for (const [id, key] of holders) if (!id.startsWith("m")) local.add(key);
    for (const key of local) weigh(key);
  }, options);
  function weigh(key: number, stamp?: number) {
    if (!take.levers) return;
    const p = pressure(key), waiting = pending.get(key);
    if (waiting) waiting.pressure = p;
    else node?.port.postMessage({ frame: frame(stamp), key, after: true, pressure: p });
  }
  function send(key: number, velocity = 0, lift = .55, stamp?: number, tone = 1.6) {
    const event: Stroke = { frame: frame(stamp), key, velocity, ranks, lift, pressure: pressure(key) };
    if (velocity > 0 && take.levers) {
      const down = new Set(holders.values());
      const held = [...grips.values()].filter(q => q.key !== key && down.has(q.key) && !q.isolated);
      const grip = liveGrip(tops[key - 36]!, centre, held, palms);
      const { side, palm, land, pose, id } = grip;
      if (!grip.isolated) {
        const i = side < 0 ? 0 : 1;
        palms[i] = palm;
        // Leave room for a leap across the middle of the manual.
        // A resting hand can yield, a loaded one stays anchored.
        const other = palms[1 - i]!;
        if (!held.some(q => q.side !== side) && (palm[0]! - other[0]!) * side < 132)
          palms[1 - i] = [palm[0]! - 150 * side, -18, 52];
        for (const q of held) if (q.side === side) q.palm = palm;
      }
      grips.set(key, grip);
      const arm = .257 - .001 * land[1]! - take.levers[key - 36]![0];
      event.pose = [id, arm, ...pose.slice(0, 4), tone, pose[4]!];
      if (take.arm) event.pose.push(...(grip.isolated ? [0, 0] : armSection(palm, side, centre)));
    }
    if (velocity > 0 && (!node || context.state !== "running")) {
      pending.set(key, event);
      return;
    }
    // Releases must still reach any wires held before the clock stopped.
    if (!velocity && pending.delete(key)) {
      grips.delete(key);
      return;
    }
    node?.port.postMessage(event);
  }
  function flushAttacks() {
    if (!node || context.state !== "running") return;
    for (const event of pending.values()) node.port.postMessage(event);
    pending.clear();
  }
  // Browsers can wait for the first gesture with a suspended clock at zero.
  const interrupted = () => context.state !== "running" && context.currentTime > 0;
  function clockChanged() {
    if (!node) return;
    const meter = get("liveEnergy");
    if (interrupted()) {
      status.textContent = "Audio paused. Play a key to resume.";
      meter.textContent = "—";
      sounding = false;
      field.fill(0);
      contact.fill(0);
      reportTouch();
      paint();
    } else {
      flushAttacks();
      status.textContent = context.state === "running" ? "Live · 48 kHz" : "Play a key to start audio.";
      if (meter.textContent === "—") meter.textContent = "0 µJ";
    }
    highlight();
  }
  function unlock() {
    if (context.state !== "running")
      void context.resume().catch(() => {
        if (!failed && !abort.signal.aborted) status.textContent = "Audio paused. Tap a key to resume.";
      });
  }
  function highlight() {
    const notes = new Set(holders.values());
    for (const [key, b] of visibleKeys) {
      const pressed = String(notes.has(key));
      if (b.getAttribute("aria-pressed") !== pressed) b.setAttribute("aria-pressed", pressed);
    }
    const idle = failed
      ? "Audio unavailable"
      : !node
        ? "Preparing strings…"
        : interrupted() ? "Audio paused" : "Ready to play";
    get("liveNotes").textContent = [...notes].sort((a, b) => a - b).map(note).join("  ") || idle;
  }
  function reportTouch() {
    const label = get("liveTouch");
    label.hidden = !take.levers;
    if (label.hidden) return;
    let total = 0, deepest = 0;
    for (let j = 0; j < 56 * 12; j += 12) {
      total += contact[j + 7]!;
      deepest = Math.max(deepest, contact[j + 6]!);
    }
    const detached = [...grips.values()].some(q => q.isolated && contact[(q.key - 36) * 12 + 11]);
    label.textContent = (detached ? "Independent fingers" : "Finger load") +
      " · " + total.toFixed(2) + " N · " + (deepest * 1000).toFixed(2) + " mm";
    if (take.arm && !detached) {
      const wrist = (side: number) => (-1000 * contact[56 * 12 + 2 * side]!).toFixed(2);
      label.textContent += " · Wrist rise L " + wrist(0) + " R " + wrist(1) + " mm";
    }
  }
  function stopAll() {
    // Capture can outlive Escape or a window blur. Require a fresh press
    // before movement can start another glissando.
    pointers.clear();
    for (const timer of tapReleases.values()) window.clearTimeout(timer);
    tapReleases.clear();
    holders.clear();
    forces.clear();
    pending.clear();
    if (node) send(0);
    highlight();
  }
  function hold(id: string, key?: number, velocity = Number(strike.value), force = 0,
    lift = Number(releaseSpeed.value), stamp?: number, tone?: number) {
    if (failed || abort.signal.aborted) return;
    const old = holders.get(id);
    if (old === key && (!key || !id.startsWith("m"))) {
      if (key && forces.get(id) !== force) {
        forces.set(id, force);
        weigh(key, stamp);
      }
      return;
    }
    holders.delete(id);
    forces.delete(id);
    const down = new Set(holders.values());
    if (old && old !== key) {
      if (!down.has(old)) send(old, 0, lift, stamp);
      else weigh(old, stamp);
    }
    if (key && key >= 36 && key <= 91) {
      unlock();
      holders.set(id, key);
      forces.set(id, force);
      if (!down.has(key)) send(key, velocity, lift, stamp, tone ?? Number(stiffness.value));
      else weigh(key, stamp);
    }
    highlight();
  }
  function layout(delta: number) {
    // Physical key-up belongs to the original note, even across an octave change.
    // Pointer capture lives on the row, so replacing its buttons is safe.
    visibleKeys.clear();
    octave = Math.max(2, Math.min(6, octave + delta));
    button("octDown").disabled = octave === 2;
    button("octUp").disabled = octave === 6;
    const start = (octave + 1) * 12;
    get("octave").textContent = "C" + octave;
    keys.replaceChildren();
    bass.replaceChildren();
    function addKey(row: HTMLElement, key: number, code: string) {
      const b = document.createElement("button");
      b.dataset.key = String(key);
      b.setAttribute("aria-label", note(key));
      const hint = document.createElement("kbd");
      hint.textContent = code;
      b.append(note(key), hint);
      // Assistive activation can arrive without a keydown or pointer.
      b.onclick = (e) => {
        if (e.detail !== 0 || failed || abort.signal.aborted) return;
        const id = "click" + key;
        // A second accessible activation is a new stroke. Cancel the old
        // release even when the octave controls have rebuilt the button.
        if (tapReleases.has(key)) {
          window.clearTimeout(tapReleases.get(key));
          hold(id);
        }
        hold(id, key);
        const timer = window.setTimeout(() => {
          tapReleases.delete(key);
          if (!abort.signal.aborted) hold(id);
        }, 380);
        tapReleases.set(key, timer);
      };
      row.append(b);
      visibleKeys.set(key, b);
      return b;
    }
    // At the bottom stop the main row already plays the lowest C.
    bass.hidden = get("bassHint").hidden = octave === 2;
    if (!bass.hidden)
      naturals.forEach((semitones, i) => addKey(bass, bassStart() + semitones, "CVBNM,."[i]!));
    let whites = 0;
    for (let i = 0; i < 20 && start + i <= 91; i++) {
      const key = start + i,
        b = addKey(keys, key, codes[i] ?? "");
      const sharp = [1, 3, 6, 8, 10].includes(i % 12);
      b.className = sharp ? "sharp" : "natural";
      b.style.setProperty("--pos", String(whites));
      if (!sharp) whites++;
    }
    keys.style.setProperty("--count", String(whites));
    highlight();
  }

  const pointer = (e: PointerEvent) => {
    const key = document
      .elementFromPoint(e.clientX, e.clientY)
      ?.closest<HTMLElement>("#manual button[data-key]");
    hold(
      "p" + e.pointerId,
      key ? Number(key.dataset.key) : undefined,
      e.pointerType === "pen" && e.pressure ? e.pressure : undefined,
      e.pointerType === "pen" ? e.pressure : 0,
    );
  };
  const release = (e: PointerEvent) => {
    pointers.delete(e.pointerId);
    hold("p" + e.pointerId);
  };
  for (const row of [keys, bass]) {
    row.addEventListener(
      "pointerdown",
      (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        row.setPointerCapture(e.pointerId);
        pointers.add(e.pointerId);
        pointer(e);
      },
      options,
    );
    row.addEventListener(
      "pointermove",
      (e) => {
        if (pointers.has(e.pointerId) && row.hasPointerCapture(e.pointerId)) pointer(e);
      },
      options,
    );
    row.addEventListener("pointerup", release, options);
    row.addEventListener("pointercancel", release, options);
    row.addEventListener("lostpointercapture", release, options);
    row.addEventListener("contextmenu", (e) => e.preventDefault(), options);
  }
  window.addEventListener(
    "keydown",
    (e) => {
      if (failed || e.altKey || e.metaKey || e.ctrlKey || e.isComposing || get<HTMLDialogElement>("notes").open)
        return;
      const i = letters.indexOf(e.code);
      const low = lower.indexOf(e.code);
      if (e.code === "Enter" || e.code === "NumpadEnter" || e.code === "Space") {
        if (!(e.target instanceof HTMLButtonElement) || !e.target.matches("#manual button[data-key]")) return;
        // Treat a held key like a letter shortcut. Native button clicks
        // repeat on Enter and wait until key-up on Space.
        if (!e.repeat) {
          activationKeys.add(e.code);
          hold(e.code, Number(e.target.dataset.key));
        }
      } else if (e.code === "Escape") stopAll();
      else if (e.code === "KeyZ" || e.code === "KeyX") {
        if (!e.repeat) layout(e.code === "KeyZ" ? -1 : 1);
      } else if (low >= 0 && !bass.hidden) {
        if (!e.repeat) hold(e.code, bassStart() + naturals[low]!);
      } else if (i >= 0) {
        if (!e.repeat) hold(e.code, (octave + 1) * 12 + i);
      } else return;
      e.preventDefault();
    },
    options,
  );
  window.addEventListener("keyup", (e) => hold(e.code), options);
  window.addEventListener("blur", stopAll, options);
  window.addEventListener("pagehide", stopAll, options);
  document.addEventListener(
    "visibilitychange",
    () => {
      if (document.hidden) stopAll();
    },
    options,
  );
  button("octDown").onclick = () => layout(-1);
  button("octUp").onclick = () => layout(1);
  button("damp").onclick = stopAll;
  const register = (n: number) => {
    ranks = n;
    for (const b of panel.querySelectorAll<HTMLButtonElement>("[data-ranks]"))
      b.setAttribute("aria-pressed", String(+b.dataset.ranks! === ranks));
  };
  for (const b of panel.querySelectorAll<HTMLButtonElement>("[data-ranks]"))
    b.onclick = () => register(+b.dataset.ranks!);
  register(3);
  layout(0);

  const device = get<HTMLSelectElement>("midiDevice");
  const midiState = get("midiState");
  const toggle = button("liveMidi");
  let midi: ReturnType<typeof listenToMidi> | undefined;
  let selected = "", requested = false;
  let activity: { id: string; detail: string } | undefined;
  function reportInput(fallback: string) {
    // Opening another port is asynchronous. It can finish just after a
    // stroke. Keep the playing device visible, renumbering any namesakes.
    const input = activity && [...device.options].find(o => o.value === activity?.id && !o.disabled);
    if (input && activity) midiState.textContent = input.text + " · " + activity.detail;
    else {
      activity = undefined;
      midiState.textContent = fallback;
    }
  }
  // IDs are opaque and can themselves contain slashes. One physical key
  // can be held by several ports, channels, typing keys and pointers.
  const owner = (id: string) => "m" + JSON.stringify(id) + "/";
  // A keyboard and a legato foot switch can occupy different ports.
  // Only the pedal is shared. Notes and pressure retain their owner.
  const switches = new Map<string, MidiGestures>();
  function attach(id: string) {
    const expression = new Map<number, number>();
    const tone = new Map<number, number>();
    const weight = new Map<number, number>(), local = new Map<string, number>();
    const linked = new Set<string>();
    const prefix = owner(id);
    const load = (channel: number, name: string): number => {
      const manager = gestures.manager(channel);
      const zone = manager === channel ? 0 : weight.get(manager) ?? 0;
      return Math.min(1, (local.get(name) ?? weight.get(channel) ?? 0) + zone);
    };
    const gestures = new MidiGestures((g, stamp) => {
      // Track expression while another input is soloed. Otherwise moving
      // a pedal back to full travel during a solo leaves a stale soft touch.
      if (g.kind === "control" && g.control === "expression") expression.set(g.channel, g.value);
      if (g.kind === "timbre") {
        // CC 74 changes tendon preload and stiffness together. Latch on
        // entry so sliding a held finger never rebuilds a loaded joint.
        const delta = Math.round(127 * g.value) - 64;
        tone.set(g.channel, 1.6 + .6 * delta / (delta < 0 ? 64 : 63));
      }
      if (g.kind === "pressure" && g.note === null) weight.set(g.channel, g.value);
      // A solo change lifts this input's keys before physical note-off.
      // That later note-off must still clear its per-note pressure.
      if (selected && selected !== id && g.kind !== "release") return;
      const source = owner(id) + g.channel + "/";
      const show = (detail: string) => {
        activity = { id, detail: `Ch ${g.channel + 1} · ${detail}` };
        reportInput("Opening input…");
      };
      if (g.kind === "release") {
        const name = source + g.note;
        const lift = linked.delete(name) ? .35 * g.velocity : g.velocity;
        local.delete(name);
        hold(name, undefined, 0, 0, lift, stamp);
      } else if (g.kind === "press") {
        if (g.note < 36 || g.note > 91) return show("Outside C2–G6");
        if (failed || !node) return show(failed ? "Audio unavailable" : "Preparing strings…");
        if (context.state !== "running") return show("Tap a key to start audio");
        // Uncalibrated. CC 11 scales the next finger stroke, with a floor
        // of one velocity step. Zero in the worklet means lift the key.
        const manager = gestures.manager(g.channel);
        const scale = (expression.get(g.channel) ?? 1) *
          (manager === g.channel ? 1 : expression.get(manager) ?? 1);
        const touch = Math.max(1 / 127, g.velocity * scale);
        const name = source + g.note;
        if (gestures.legato(g.channel) || (!selected &&
          [...switches.values()].some(input => input.legato(g.channel)))) linked.add(name);
        else linked.delete(name);
        hold(name, g.note, touch, load(g.channel, name), undefined, stamp,
          tone.get(g.channel) ?? tone.get(manager) ?? 1.6);
        show(note(g.note) + " · touch " + Math.round(127 * touch));
      } else if (g.kind === "pressure" && take.levers) {
        // A member's starting pressure can arrive before its note.
        // The manager loads only fingers on this port and in its zone.
        if (g.note !== null) {
          if (!holders.has(source + g.note)) return;
          local.set(source + g.note, g.value);
        }
        for (const [name, key] of holders) {
          if (!name.startsWith(prefix)) continue;
          const channel = Number(name.slice(prefix.length).split("/", 1)[0]);
          if (g.note !== null ? name !== source + g.note :
            channel !== g.channel && gestures.manager(channel) !== g.channel) continue;
          if (g.note === null && g.channel === channel) local.delete(name);
          forces.set(name, load(channel, name));
          weigh(key, stamp);
        }
        show("Finger pressure " + Math.round(g.value * 100) + "%");
      } else if (g.kind === "control" && g.control === "expression") {
        show("Expression " + Math.round(100 * g.value) + "%");
      } else if (g.kind === "timbre" && take.levers) {
        show("Next stroke · finger stiffness ×" + tone.get(g.channel)!.toFixed(2));
      } else if (g.kind === "control" && g.control === "modulation") {
        // The wheel works the same three stops as the manual buttons.
        register(g.value < 1 / 3 ? 1 : g.value < 2 / 3 ? 3 : 2);
        show(ranks === 3 ? "Both" : ranks === 1 ? "Back 8′" : "Front 8′");
      }
    });
    return {
      accept(message: Parameters<MidiGestures["accept"]>[0], time: number) {
        // MidiGestures scopes member pressure to the most recent note.
        // Keep the channel's latest value for its next initial contact.
        if (message.kind === "channelpressure") weight.set(message.channel, message.value / 127);
        if (message.kind === "cc" && message.controller === 121) {
          expression.delete(message.channel);
          tone.delete(message.channel);
          for (const name of local.keys())
            if (name.startsWith(prefix + message.channel + "/")) local.delete(name);
        }
        gestures.accept(message, time);
        if (message.kind === "cc" && message.controller === 68) switches.set(id, gestures);
      },
      reset() {
        gestures.reset();
        switches.delete(id);
        expression.clear();
        tone.clear();
        local.clear();
        weight.clear();
        linked.clear();
      },
    };
  }
  function disconnectMidi(message: string) {
    midi?.dispose();
    switches.clear();
    midi = undefined;
    toggle.setAttribute("aria-pressed", "false");
    get("midiChoice").hidden = true;
    device.replaceChildren();
    reportInput(message);
  }
  function connectMidi() {
    if (abort.signal.aborted || midi) return;
    toggle.setAttribute("aria-pressed", "true");
    midi = listenToMidi(attach, (message, denied, inputs = []) => {
      if (denied) return disconnectMidi(message);
      device.replaceChildren(new Option("All inputs", ""), ...inputs.map(({ id, name }, i) => {
        const duplicate = inputs.some(input => input.name === name && input.id !== id);
        return new Option(duplicate ? `${i + 1} · ${name}` : name, id);
      }));
      // A soloed port stays selected while unplugged. Another keyboard
      // with the same name must not suddenly take its place.
      const absent = selected && !inputs.some(input => input.id === selected);
      if (absent) {
        const waiting = new Option("Disconnected", selected);
        waiting.disabled = true;
        device.add(waiting);
      }
      device.value = selected;
      get("midiChoice").hidden = !inputs.length && !selected;
      reportInput(absent ? "Waiting for the selected input" :
        inputs.length ? "Connected · " + message : message);
    });
  }
  device.addEventListener("change", () => {
    selected = device.value;
    for (const key of holders.keys())
      if (selected && key.startsWith("m") && !key.startsWith(owner(selected))) hold(key);
    if (selected && activity?.id !== selected) activity = undefined;
    reportInput("Connected · " + (device.selectedOptions[0]?.text ?? "All inputs"));
  }, options);
  toggle.hidden = typeof navigator.requestMIDIAccess !== "function";
  disconnectMidi(toggle.hidden ? "Web MIDI unavailable here. Play with keys, mouse or touch." : "");
  toggle.onclick = () => {
    requested = true;
    unlock();
    if (midi) disconnectMidi("MIDI disconnected");
    else connectMidi();
  };
  // A late permission query must not undo a deliberate disconnect.
  async function connectIfAllowed() {
    const permission = await midiPermission();
    if (!requested && permission === "granted") connectMidi();
  }
  if (!toggle.hidden) void connectIfAllowed();
  reportTouch();
  get("liveEnergy").textContent = "0 µJ";
  get("liveWood").textContent =
    (take.wood.startsWith("gold")
      ? "14K gold"
      : take.wood.startsWith("cedar")
        ? "Red cedar"
        : "Sitka spruce") + (take.card.stagger_m ? " · Lower front" : " · Level quills");
  panel.hidden = false;
  function disconnect() {
    if (!node) return;
    node.onprocessorerror = null;
    node.port.onmessage = null;
    node.port.postMessage(null);
    node.disconnect();
    node = undefined;
  }
  const fail = (error: unknown) => {
    if (failed || abort.signal.aborted) return;
    failed = true;
    disconnect();
    stopAll();
    sounding = false;
    field.fill(0);
    grips.clear();
    travel.length = 0;
    contact.fill(0);
    reportTouch();
    get("liveEnergy").textContent = "0 µJ";
    paint();
    panel.inert = true;
    const retry = document.createElement("button");
    retry.textContent = "Retry audio";
    retry.onclick = () => {
      if (!failed || abort.signal.aborted) return;
      unlock();
      void prepare();
    };
    status.replaceChildren(error instanceof Error ? error.message + " " : "Audio interrupted. ", retry);
    console.error(error);
  };
  async function prepare() {
    failed = false;
    panel.inert = false;
    highlight();
    status.textContent = "Preparing strings… Hold a key to play when ready.";
    try {
      const requested = boardTable(take);
      const { module, data, table } = await load(context, requested, abort.signal);
      if (abort.signal.aborted) return;
      if (table !== requested) throw Error("Mixed bridge constructions in the catalog.");
      const { ports, stop } = construction(data, take);
      const card = take.card;
      const geometry = new Float64Array(
        take.wires.flatMap((w) => {
          const { mu, ei } = w;
          return [
            w.length,
            mu,
            ei,
            w.tension,
            w.pluck,
            w.diameter,
            w.overlap,
            w.lift,
            w.clearance,
            card.leaf_length_m,
            card.leaf_width_m,
            w.thickness,
            card.leaf_e,
          ];
        }),
      );
      if (!geometry.every(Number.isFinite)) throw Error("This construction is missing live wire data.");
      const hand = take.levers && new Float64Array([
        ...bones.flat(), card.stop_allowance_m!,
        ...take.levers.flatMap(row => [...row, card.follower_kg ?? .004]),
      ]);
      if (!!card.section_m !== !!hand || (hand && (hand.length !== 386 || !hand.every(Number.isFinite))))
        throw Error("Incomplete hand and lever data.");
      node = new AudioWorkletNode(context, "frankensim-plucked-manual", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        processorOptions: { module, geometry, ports, stop, hand, arm: take.arm },
      });
      node.onprocessorerror = (e) => fail(new Error(e.message || "The audio processor stopped."));
      node.port.onmessage = ({ data }) => {
        if (abort.signal.aborted) return;
        if (data.error) {
          fail(new Error(data.error));
          return;
        }
        if (data === "ready") {
          context.addEventListener("statechange", clockChanged, options);
          clockChanged();
          return;
        }
        if (context.state !== "running") return;
        // The last visible energy byte can round down long before the wire
        // retires. Wake the stage on silence so it can finish refinement.
        const settled = sounding && data.energy === 0;
        sounding = data.energy > 0;
        const change = data.contact && contact.some((n, i) => n !== data.contact[i]);
        const changed = change || settled || field.some((n, i) => n !== data.field[i]);
        field.set(data.field);
        if (change) {
          contact.set(data.contact);
          const down = new Set(holders.values());
          for (const [key, grip] of grips) {
            const start = (key - 36) * 12;
            if (!down.has(key) && !contact[start + 11]) grips.delete(key);
            // The extension finishes at the key surface. As in the
            // score, let the unloaded digit return to its resting curl.
            if (!grip.isolated && contact[start + 11] === grip.id + 1 && contact[start + 2]! > 0) {
              travel[grip.id] = { before: { at: context.currentTime, tip: grip.land, palm: grip.palm } };
              relaxUntil = context.currentTime + .15;
            }
          }
          reportTouch();
        }
        get("liveEnergy").textContent = Math.round(data.energy * 1e6) + " µJ";
        if (changed) paint();
      };
      node.connect(context.destination);
      flushAttacks();
    } catch (error) {
      fail(error);
    }
  }
  void prepare();
  return {
    field,
    hands: take.levers ? {
      contact, grips, palms, travel,
      get time() { return context.currentTime; },
      get returning() { return context.state === "running" && context.currentTime < relaxUntil; },
    } : undefined,
    get sounding() {
      return sounding;
    },
    exit() {
      abort.abort();
      disconnect();
      stopAll();
      midi?.dispose();
      keys.replaceChildren();
      bass.replaceChildren();
      visibleKeys.clear();
      panel.hidden = true;
    },
  };
}
