import wasm from "./harpsichordLive.wasm?url&no-inline";
import table from "./harpsichordLive.bin?url&no-inline";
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
const offsets: Record<string, [number, number]> = {
  "spruce-sitka": [0, 95980],
  "cedar-western-red": [95980, 95980],
  "gold-14k-px0314": [191960, 95848],
};
async function bytes(url: string) {
  const r = await fetch(url);
  if (!r.ok) throw Error("Missing instrument construction");
  return r.arrayBuffer();
}
async function load(context: AudioContext) {
  if (!context.audioWorklet) throw Error("Live play needs AudioWorklet over HTTPS or localhost.");
  const [module, data] = await Promise.all([
    bytes(wasm).then((src) => WebAssembly.compile(src)),
    bytes(table),
  ]);
  // A failed download can be retried. Register the processor only once,
  // after all constructions are present.
  if (Object.values(offsets).some(([base, count]) => 4 * (base + count) > data.byteLength))
    throw Error("Incomplete instrument construction.");
  const url = URL.createObjectURL(new Blob([processor], { type: "text/javascript" }));
  try {
    await context.audioWorklet.addModule(url);
    return { module, data };
  } finally {
    URL.revokeObjectURL(url);
  }
}
let resources: ReturnType<typeof load> | undefined;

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
  // A late worklet would play every overdue event in the same sample.
  // Start from the keys still down, preserving each stroke's touch and ranks.
  const pending = new Map<number, Stroke>();
  function send(key: number, velocity = 0) {
    const event = { frame: Math.round(context.currentTime * context.sampleRate), key, velocity, ranks };
    if (node) node.port.postMessage(event);
    else if (velocity > 0) pending.set(key, event);
    else pending.delete(key);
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
    get("liveNotes").textContent =
      [...notes]
        .sort((a, b) => a - b)
        .map(note)
        .join("  ") || (failed ? "Audio unavailable" : node ? "Ready to play" : "Preparing strings…");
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
        if (!e.repeat) hold(e.code, Number(e.target.dataset.key));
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

  const midi = new LiveMidiInput({
    onMessage(m) {
      if (m.kind === "cc") {
        if (m.controller === 120 || m.controller === 123) stopAll();
      } else {
        const id = "m" + m.channel + "/" + m.key;
        hold(id, m.kind === "noteon" ? m.key : undefined, m.velocity / 127);
      }
    },
    onState(s) {
      connected = s.status !== "disconnected" && s.status !== "error";
      button("liveMidi").setAttribute("aria-pressed", String(connected));
      get("midiState").textContent = s.status === "disconnected" ? "" : s.message;
    },
    onReset: stopAll,
  });
  button("liveMidi").hidden = !navigator.requestMIDIAccess;
  button("liveMidi").onclick = () => {
    unlock();
    if (connected) midi.disconnect();
    else void midi.connect();
  };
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
    resources ??= load(context).catch((e) => {
      resources = undefined;
      throw e;
    });
    try {
      const { module, data } = await resources;
      if (abort.signal.aborted) return;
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
          status.textContent = "Live · 48 kHz";
          highlight();
          return;
        }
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
      for (const event of pending.values()) node.port.postMessage(event);
      pending.clear();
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
