// One ordered set of physical keys. Releasing a touch, a MIDI channel
// or a computer key leaves keys from every other source alone.
import { midiPermission } from "../live/midiInput.ts";
import { listenToMidi } from "../live/midiPorts.ts";
import { monophonicMidi, type Held } from "../live/monophonicMidi.ts";
import { button, key, node, pressed, text } from "./draw.ts";
import { HIGH, LOW, nameOf, pitches, regular, type Command } from "./improvise.ts";

const codes = [
  "Z", "X", "D", "C", "F", "V", "G", "B", "N", "J", "M", "K", "Comma", "Period", "L", "Slash", "Semicolon",
  "Q", "2", "W", "E", "4", "R", "5", "T", "Y", "7", "U", "8", "I", "9", "O", "P",
].map(c => c.length !== 1 ? c : (/\d/.test(c) ? "Digit" : "Key") + c);
const signs: Record<string, string> = { Comma: ",", Period: ".", Slash: "/", Semicolon: ";" };
const cap = (code: string) => signs[code] ?? code.replace(/^Key|^Digit/, "");
type Strike = Held & { partial?: number };
type Actions = {
  available(): boolean; ready(): boolean; start(): void;
  send(c: Command, stamp?: number): void; say(s: string): void; silence(): void;
};

export function keys(actions: Actions) {
  const held = new Map<string, Strike>(), pointers = new Set<number>();
  const down = new Set<string>();
  const panel = node("keyboard"), midi = button("midi");
  const status = (s: string) => text("ports", s);
  let current: Strike | undefined, enabled = false;
  let hand = regular;
  function show() {
    const picked = new Set(Array.from(held.values(), a => a.note));
    for (const [i, button] of buttons.entries()) {
      pressed(button, picked.has(LOW + i));
      button.classList.toggle("topNote", current?.note === LOW + i);
    }
    pressed(button("keep"), held.has("keep"));
  }
  function changed(repeat = false, release = .5, _cancel?: string, stamp?: number) {
    const latest = [...held.values()].at(-1), previous = current;
    current = latest;
    if (current !== previous || repeat) show();
    if (!enabled || !actions.ready()) return;
    if (!current) {
      if (previous) actions.send({ lift: release }, stamp);
      return;
    }
    const touch = current.read?.() ?? hand;
    if (current !== previous || repeat) {
      actions.send({ press: { note: current.note, partial: current.partial, touch },
        joined: !!previous && previous.note !== current.note && !repeat }, stamp);
      actions.say((current.device ? current.device + " · " : "") + nameOf(current.note));
    } else if (current.read) actions.send({ change: touch }, stamp);
  }

  const attach = monophonicMidi(held, {
    available() {
      if (enabled && actions.ready()) return true;
      if (enabled) actions.say("Enable audio before playing MIDI.");
      return false;
    },
    supports: note => note >= LOW && note <= HIGH,
    outside: (device, note) => actions.say(device + " · " + nameOf(note) + " is outside E2–C5"),
    lastBreath(breath) {
      // A wind controller can play the air while a visitor uses touch,
      // typing or Hold note for the slide. MIDI keys have their own zone.
      hand = breath === undefined ? regular : { ...regular, breath };
      if (enabled && current && !current.read && actions.ready()) actions.send({ change: hand });
    },
    omniAccessories: true, cancelZone: true, changed,
  });
  let ports: ReturnType<typeof listenToMidi> | undefined, manual = false;
  function connect() {
    if (ports || !enabled) return;
    midi.textContent = "Disconnect MIDI";
    ports = listenToMidi(attach, (s, denied) => {
      status(s);
      if (denied) { ports?.dispose(); ports = undefined; midi.textContent = "Retry MIDI"; }
    });
  }
  const midiHere = typeof navigator.requestMIDIAccess === "function";
  midi.hidden = !midiHere;
  midi.onclick = () => {
    manual = !!ports;
    if (ports) {
      ports.dispose(); ports = undefined; status("MIDI disconnected.");
      midi.textContent = "Connect MIDI";
    } else connect();
  };

  function press(id: string, note: number, stamp?: number, partial?: number) {
    if (!enabled || !actions.available()) return;
    if (!actions.ready()) actions.start();
    if (!actions.available()) return;
    held.delete(id);
    held.set(id, { note, partial });
    changed(false, .5, undefined, stamp);
  }
  function lift(id: string, stamp?: number) {
    if (held.delete(id)) changed(false, .5, undefined, stamp);
  }
  let tap = 0;
  // A screen reader or switch can activate a key without a down event.
  function play(note: number, partial?: number, duration = 365) {
    const id = "tap" + ++tap;
    press(id, note, undefined, partial);
    window.setTimeout(() => lift(id), duration);
  }

  let whites = 0;
  const buttons = pitches.map((note, i) => {
    const name = nameOf(note), code = codes[i]!, black = name.length > 2;
    const b = key("", () => {}, panel);
    b.className = black ? "black" : "white";
    b.style.setProperty("--place", String(whites));
    b.style.setProperty("--row", note >= 60 ? "1" : "0");
    b.style.setProperty("--short", String(whites - (note >= 60 ? 12 : 0)));
    b.style.setProperty("--keys", note >= 60 ? "8" : "12");
    if (!black) whites++;
    b.setAttribute("aria-label", name);
    b.title = name + " · " + cap(code);
    b.dataset.midi = String(note);
    // Pointer events and keyboard activation are handled below. The latter
    // cancels the default click, so a remaining detail-zero click is
    // independent, even when another key is still down.
    b.onclick = e => { if (!e.detail) play(note); };
    const letter = document.createElement("span");
    letter.textContent = cap(code);
    const pitch = document.createElement("b");
    pitch.textContent = name;
    b.append(pitch, letter);
    return b;
  });
  panel.style.setProperty("--white", String(whites));
  type Keys = { getLayoutMap(): Promise<{ get(code: string): string | undefined }> };
  const keyboard = (navigator as Navigator & { keyboard?: Keys }).keyboard;
  if (keyboard?.getLayoutMap) void keyboard.getLayoutMap().then(map => {
    for (const [i, b] of buttons.entries()) {
      const mark = map.get(codes[i]!);
      if (mark) {
        b.lastElementChild!.textContent = mark.toUpperCase();
        b.title = nameOf(i + LOW) + " · " + mark;
      }
    }
  }).catch(() => {});

  const pointer = (id: number) => "p/" + id;
  function finger(e: PointerEvent) {
    const target = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>("[data-midi]");
    const id = pointer(e.pointerId);
    if (!target || !panel.contains(target)) lift(id, e.timeStamp);
    else if (held.get(id)?.note !== Number(target.dataset.midi)) press(id, Number(target.dataset.midi), e.timeStamp);
  }
  panel.onpointerdown = e => {
    if (e.button !== 0 || !enabled) return;
    e.preventDefault();
    panel.setPointerCapture(e.pointerId);
    pointers.add(e.pointerId); finger(e);
  };
  panel.onpointermove = e => { if (pointers.has(e.pointerId)) finger(e); };
  const release = (e: PointerEvent) => {
    if (pointers.delete(e.pointerId)) lift(pointer(e.pointerId), e.timeStamp);
  };
  panel.onpointerup = panel.onpointercancel = panel.onlostpointercapture = release;
  const activation = (e: KeyboardEvent) => ["Space", "Enter", "NumpadEnter"].includes(e.code);
  window.addEventListener("keydown", e => {
    if (!enabled || e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
    if (e.key === "Escape") { panic(); return; }
    // A repeat can target a camera button that has since gained focus.
    if (down.has(e.code)) { e.preventDefault(); return; }
    const target = e.target as HTMLElement;
    const i = codes.indexOf(e.code);
    const note = activation(e) && target?.dataset?.midi ? +target.dataset.midi
      : i >= 0 && !target.matches?.("textarea,select,[contenteditable],input:not([type=range])") ? i + LOW : undefined;
    if (note == null) return;
    e.preventDefault();
    if (e.repeat) return;
    down.add(e.code); press("k/" + e.code, note, e.timeStamp);
  });
  window.addEventListener("keyup", e => {
    if (!down.delete(e.code)) return;
    e.preventDefault();
    lift("k/" + e.code, e.timeStamp);
  });

  button("keep").onclick = () => {
    if (held.has("keep")) lift("keep");
    else press("keep", current?.note ?? 58, undefined, current?.partial);
  };
  function panic() {
    pointers.clear(); down.clear(); attach.clear();
    current = undefined; show();
    if (enabled) actions.silence();
  }
  button("quiet").onclick = panic;
  window.addEventListener("blur", () => { if (enabled) panic(); });
  document.addEventListener("visibilitychange", () => { if (enabled && document.hidden) panic(); });
  return {
    play, panic,
    enable() {
      enabled = true; show();
      if (!midiHere) status("Web MIDI unavailable here. Play with touch or keys.");
      else if (!ports && !manual) void midiPermission().then(p => { if (p === "granted" && !manual) connect(); });
    },
    // Startup discards every release and all but the last key still down.
    ready() { current = undefined; changed(); },
    disable() {
      enabled = false; panic(); ports?.dispose(); ports = undefined;
      midi.textContent = "Connect MIDI"; status("");
    },
  };
}
