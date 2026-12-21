import wasm from "./harpsichordLive.wasm?url&no-inline";
import originalTable from "./harpsichordLive.bin?url&no-inline";
import tallTable from "./harpsichordTall.bin?url&no-inline";
import processor from "./harpsichordLive.worklet.js?raw";
import { LiveMidiInput } from "./live/midiInput";
import { note } from "./harpsichordAtlas";
import type { Take } from "./harpsichord";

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
async function bytes(url: string, signal: AbortSignal) {
  const r = await fetch(url, { signal });
  if (!r.ok) throw Error("Missing instrument construction");
  return r.arrayBuffer();
}
// The bridge changes both the bending modes and the moment arm of each
// wire. Older catalogs use the original board, including in live play.
function boardTable(card: Take["card"]) {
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
    status = get("liveStatus");
  const field = new Uint8Array(2 * take.wires.length + take.wires.length / take.card.ranks);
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
  let connected = false;
  type Stroke = { frame: number; key: number; velocity: number; ranks: number };
  // A late or suspended worklet would play every overdue event in the
  // same sample. Preserve only attacks still held, with their touch and ranks.
  const pending = new Map<number, Stroke>();
  function send(key: number, velocity = 0) {
    const event = { frame: Math.round(context.currentTime * context.sampleRate), key, velocity, ranks };
    if (velocity > 0 && (!node || context.state !== "running")) {
      pending.set(key, event);
      return;
    }
    // Releases must still reach any wires held before the clock stopped.
    if (!velocity && pending.delete(key)) return;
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
  function stopAll() {
    // Capture can outlive Escape or a window blur. Require a fresh press
    // before movement can start another glissando.
    pointers.clear();
    for (const timer of tapReleases.values()) window.clearTimeout(timer);
    tapReleases.clear();
    holders.clear();
    pending.clear();
    if (node) send(0);
    highlight();
  }
  function hold(id: string, key?: number, velocity = Number(strike.value)) {
    if (failed || abort.signal.aborted) return;
    const old = holders.get(id);
    if (old === key) return;
    holders.delete(id);
    const down = new Set(holders.values());
    if (old && !down.has(old)) send(old);
    if (key && key >= 36 && key <= 91) {
      unlock();
      holders.set(id, key);
      if (!down.has(key)) send(key, velocity);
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

  // A controller can release its channel or disappear while another
  // channel, a finger or a typing key still holds the same note.
  function releaseMidi(channel?: number) {
    const prefix = channel === undefined ? "m" : "m" + channel + "/";
    for (const id of holders.keys()) if (id.startsWith(prefix)) hold(id);
  }
  const device = get<HTMLSelectElement>("midiDevice");
  const midi = new LiveMidiInput({
    onMessage(m) {
      if (m.kind === "cc") {
        if (m.controller === 120 || m.controller === 123) releaseMidi(m.channel);
      } else {
        const id = "m" + m.channel + "/" + m.key;
        hold(id, m.kind === "noteon" ? m.key : undefined, m.velocity / 127);
      }
    },
    onState(s) {
      connected = s.status !== "disconnected" && s.status !== "error";
      button("liveMidi").setAttribute("aria-pressed", String(connected));
      // Never suggest that another controller took over on unplug. The
      // subscription waits for this ID until the player chooses a new one.
      device.replaceChildren(...s.inputs.map(({ id, name }, i) => {
        const duplicate = s.inputs.some((input) => input.name === name && input.id !== id);
        return new Option(duplicate ? `${i + 1} · ${name}` : name, id);
      }));
      if (s.selectedId !== null && !s.inputs.some((input) => input.id === s.selectedId)) {
        const absent = new Option("Disconnected", s.selectedId);
        absent.disabled = true;
        device.add(absent);
      }
      device.value = s.selectedId ?? "";
      get("midiChoice").hidden = !s.inputs.length;
      device.title = device.selectedOptions[0]?.text ?? "";
      get("midiState").textContent =
        s.status === "disconnected" ? "" : s.status === "connected" ? "Connected" : s.message;
    },
    onReset: releaseMidi,
  });
  device.addEventListener("change", () => midi.select(device.value), options);
  button("liveMidi").hidden = !navigator.requestMIDIAccess;
  button("liveMidi").onclick = () => {
    unlock();
    if (connected) midi.disconnect();
    else void midi.connect();
  };
  // A browser that already allows MIDI needs no click: the keyboard plays the manual now.
  void midi.connectIfAllowed();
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
      const requested = boardTable(take.card);
      const { module, data, table } = await load(context, requested, abort.signal);
      if (abort.signal.aborted) return;
      if (table !== requested) throw Error("Mixed bridge constructions in the catalog.");
      const [start, count] = offsets[take.wood]!;
      const ports = new Float32Array(data, 4 * start, count);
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
      node = new AudioWorkletNode(context, "frankensim-plucked-manual", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        processorOptions: { module, geometry, ports },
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
        const changed = settled || field.some((n, i) => n !== data.field[i]);
        field.set(data.field);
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
    get sounding() {
      return sounding;
    },
    exit() {
      abort.abort();
      disconnect();
      stopAll();
      midi.dispose();
      keys.replaceChildren();
      bass.replaceChildren();
      visibleKeys.clear();
      panel.hidden = true;
    },
  };
}
