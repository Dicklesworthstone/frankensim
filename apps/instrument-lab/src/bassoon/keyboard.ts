import { listenToMidi } from "../live/midiPorts";
import { monophonicMidi, type Held } from "../live/monophonicMidi";
import { clamp, noteName } from "./data";
import type { Gesture } from "./controls";

const labels = "ZSXDCFVBHNJM" + "Q2W3E4RT6Y7UI9O";
const $ = (id: string) => document.getElementById(id)!;
const slider = (id: string) => $(id) as HTMLInputElement;

export function keyboard(send: (g: Gesture) => void, warn: (s: string) => void) {
  const panel = $("keyboard"), reconnect = $("reconnect");
  const wind = slider("effort"), jaw = slider("jaw"), vibrato = slider("vibrato");
  const held = new Map<string, Held>(), fingers = new Set<number>();
  const keys = new Map<number, HTMLButtonElement>(), codes = new Map<string, number>();
  let ports: ReturnType<typeof listenToMidi> | undefined;
  let enabled = false, sequence = 0, breath: number | undefined;
  const top = () => Array.from(held.values()).at(-1);
  let current: Held | undefined;
  let lit = new Set<number>();

  function change(strike = false, release?: number, cancel = false, time = performance.now()) {
    const key = top();
    const down = new Set(Array.from(held.values(), h => h.note));
    if (key !== current || down.size !== lit.size || [...down].some(n => !lit.has(n))) {
      current = key;
      lit = down;
      for (const [n, button] of keys) {
        button.setAttribute("aria-pressed", String(down.has(n)));
        button.classList.toggle("sounding", key?.note === n);
      }
      $("sounding").textContent = key ? noteName(key.note) : "—";
    }
    const e = key?.read?.();
    if (enabled) send({ time, release, strike, cancel,
      key: key && e && { ...e, note: key.note, effort: wind.valueAsNumber / 100,
        jaw: jaw.valueAsNumber / 100, vibrato: vibrato.valueAsNumber / 100 } });
  }
  const midi = monophonicMidi(held, {
    available: () => enabled && !document.hidden,
    supports: n => keys.has(n),
    outside: (_, n) => warn(noteName(n) + " is outside this fingering chart (F2 to G4)."),
    changed: (retrigger, release, cancel, time, pressed) => change(pressed || retrigger, release, !!cancel, time),
    omniAccessories: true, cancelZone: true,
    lastBreath(value) { breath = value; if (top()?.device === "local") change(); },
  });
  function connect() {
    ports?.dispose();
    ports = listenToMidi(midi, (message, denied, available) => {
      $("ports").title = message;
      const supported = typeof navigator.requestMIDIAccess === "function";
      $("ports").textContent = denied ? supported ? "Access denied" : "Unavailable"
        : available?.length === 0 && message.startsWith("Plug") ? "Listening on all channels" : message;
      reconnect.hidden = !denied || !supported;
    });
  }
  reconnect.onclick = connect;
  function stop() {
    fingers.clear();
    midi.clear();
    change(false, 1, true);
  }
  $("panic").onclick = stop;
  function press(id: string, note: number, time: number, velocity = 0.62) {
    if (!enabled || !keys.has(note)) return;
    held.delete(id);
    held.set(id, { note, device: "local", read: () => ({
      velocity, pressure: 0, bend: 0, timbre: 0, breath, soft: 0, modulation: 0, expression: 1,
    }) });
    change(true, undefined, false, time);
  }
  function lift(id: string, time: number) {
    if (!held.delete(id)) return;
    change(false, 0.5, false, time);
  }

  // Split the two rows at E3/F3 on phones, where there is no intervening
  // black key. Letters always stay with their original notes.
  for (const [row, start, text] of [[0, 41, labels.slice(0, 12)], [1, 53, labels.slice(12)]] as const) {
    const bank = document.createElement("div");
    bank.className = "bank";
    let white = 0;
    for (const [i, char] of [...text].entries()) {
      const note = start + i, black = [1, 3, 6, 8, 10].includes(note % 12);
      const name = noteName(note), key = document.createElement("button");
      key.className = black ? "black" : "white";
      key.dataset.key = String(note);
      key.style.setProperty("--at", String(white));
      if (!black) white++;
      key.title = name + " · " + char;
      key.setAttribute("aria-label", name + ", " + char);
      key.setAttribute("aria-pressed", "false");
      key.textContent = char;
      const pitch = document.createElement("small");
      pitch.textContent = name;
      key.append(pitch);
      key.onclick = e => {
        if (e.detail || !enabled) return;
        const id = "activate/" + ++sequence;
        press(id, note, e.timeStamp);
        window.setTimeout(() => lift(id, performance.now()), 250);
      };
      bank.append(key);
      keys.set(note, key);
      codes.set((/\d/.test(char) ? "Digit" : "Key") + char, note);
    }
    bank.style.setProperty("--count", String(white));
    bank.setAttribute("aria-label", row ? "From F3" : "From F2");
    panel.append(bank);
  }

  const hit = (el: EventTarget | null) => el instanceof Element
    ? Number(el.closest<HTMLButtonElement>("button[data-key]")?.dataset.key) : NaN;
  panel.onpointerdown = e => {
    const n = hit(e.target);
    if (!enabled || e.button !== 0 || !keys.has(n)) return;
    e.preventDefault();
    panel.setPointerCapture(e.pointerId);
    fingers.add(e.pointerId);
    press("finger/" + e.pointerId, n, e.timeStamp, e.pointerType === "pen" ? clamp(e.pressure, 0.2, 1) : 0.62);
  };
  panel.onpointermove = e => {
    if (!fingers.has(e.pointerId)) return;
    const id = "finger/" + e.pointerId;
    const note = hit(document.elementFromPoint(e.clientX, e.clientY));
    if (!keys.has(note)) lift(id, e.timeStamp);
    else if (held.get(id)?.note !== note) press(id, note, e.timeStamp);
  };
  panel.onpointerup = panel.onpointercancel = panel.onlostpointercapture = e => {
    if (fingers.delete(e.pointerId)) lift("finger/" + e.pointerId, e.timeStamp);
  };
  panel.oncontextmenu = e => e.preventDefault();
  document.addEventListener("keydown", e => {
    if (!enabled || e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return;
    if (e.key === "Escape") { e.preventDefault(); stop(); return; }
    if (e.target instanceof Element && e.target.closest("select,textarea,input:not([type=range]),[contenteditable]")) return;
    const note = e.key === " " || e.key === "Enter" ? hit(e.target) : codes.get(e.code);
    if (note === undefined || !keys.has(note)) return;
    e.preventDefault();
    if (!e.repeat) press("key/" + e.code, note, e.timeStamp, e.shiftKey ? 0.96 : 0.62);
  });
  document.addEventListener("keyup", e => lift("key/" + e.code, e.timeStamp));
  window.addEventListener("blur", stop);
  window.addEventListener("pagehide", stop);
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });

  const knobs = [wind, jaw, vibrato];
  function adjust() {
    for (const k of knobs) {
      const suffix = k === jaw && k.valueAsNumber > 0 ? "+" : "";
      k.parentElement!.querySelector("output")!.textContent = suffix + k.value + "%";
    }
    if (top()) change();
  }
  for (const input of knobs) input.oninput = adjust;
  $("neutral").onclick = () => { for (const k of knobs) k.value = k.defaultValue; adjust(); };
  adjust();
  return {
    enable() { enabled = true; if (!ports) connect(); },
    resume() { if (top()) change(true); },
    disable() { enabled = false; stop(); ports?.dispose(); ports = undefined; breath = undefined; },
  };
}
