import "./studio.css";
import { barAt, clamp, clock, duration, Fields, geometry, noteAt, noteName, rate, timeAt, timeName, versions,
  type Body, type Frame, type Room } from "./data";
import { Player } from "./player";
import { follow } from "./part";
import { playable } from "./playable";
import { diagrams, readings, score, scoreTime, waveform } from "./plots";
import { stage, diagram, cycle, shots, views, type View } from "./stage";
import { arrivals, bellDistance } from "./air";
import { sampleAt, traceCycle, type Range, type Selection } from "./cycle";

const $ = <E extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as E;
const button = (id: string) => $<HTMLButtonElement>(id);
const select = (id: string) => $<HTMLSelectElement>(id);
const press = (e: HTMLElement, state: boolean) => e.setAttribute("aria-pressed", String(state));
const all = (selector: string) => Array.from(document.querySelectorAll<HTMLButtonElement>(selector));
const canvas = $<HTMLCanvasElement>("scene"), drawing = $<HTMLCanvasElement>("diagram");
const wave = $<HTMLCanvasElement>("waveform"), roll = $<HTMLCanvasElement>("staff");
const slider = $<HTMLInputElement>("seek");
const music = $<HTMLCanvasElement>("music");
const part = follow(music, seek);
const words: Record<View, string> = {
  Instrument: "Follow the silver crook into the wing. The air doubles back inside the boot.",
  Player: "Ten fingertips act through soft tissue and springs. Try the hand cameras or open the chest.",
  Reed: "A pressure difference drives the paired blades. The tip view uses 48,000 samples per second.",
  Bore: "Warm regions are compressed, cool regions rarefied. The two curves mark the outer wall.",
  Flow: "Warm flows toward the bell, cool toward the mouth. The balls grow with the pad openings.",
  Power: "A negative value means energy is returning. Damping removes energy from the blade motion.",
  Spectrum: "Pressure at the right ear. The brightest band can be a harmonic above the played note.",
  Hall: "The green line runs from the bell to the selected microphone pair. Change seats to hear the reflections.",
};
const set = (e: HTMLElement, s: string) => { if (e.textContent !== s) e.textContent = s; };
let timer = 0;
function warn(message: string) {
  const output = $("status");
  output.hidden = false;
  output.textContent = message;
  clearTimeout(timer);
  timer = window.setTimeout(() => { output.hidden = true; }, 4200);
}
let redraw = 0;
let view: View = "Instrument", preset = 0, inside = false, overlay = true;
let hole = 2, inspected: number | undefined;
const picker = select("hole"), opening = $("opening");
geometry.names.forEach((name, i) => picker.add(new Option(String(i + 1).padStart(2, "0") + " · " + name)));
function aim(i: number) {
  hole = i;
  choose(view, preset);
}
picker.onchange = () => aim(picker.selectedIndex);
button("upstream").onclick = () => aim(hole - 1);
button("downstream").onclick = () => aim(hole + 1);
button("inspect-vent").onclick = () => {
  hole = 2;
  showCamera("Instrument", shots.Instrument.indexOf("Holes"));
};
const fields = new Fields(request, retrying => warn(retrying
  ? "A measurement is still loading. Retrying…"
  : "Couldn’t load a measurement. Tap the view to retry."));
const sound = new Player(request, warn);
const live = playable(request, warn);
const picture = stage(canvas, $("renderer"), warn);
const diagramView = diagrams(drawing, sound);
let traces = readings(view, $("scope"), showCamera);
let lastBar = -1, lastMotion: string | undefined, lastVersion: string | undefined;
let spectrumPage = "";
function pressureHistory(t: number) {
  const page = sound.selection.version + sound.selection.room + Math.floor(t / sound.take.page);
  if (page === spectrumPage) return;
  spectrumPage = page;
  sound.spectrum(t).then(request).catch(() => {
    if (spectrumPage !== page) return;
    warn("Couldn’t read pressure here. Tap Spectrum to retry.");
  });
}
let scrub: number | undefined;
let lens: Selection | undefined, drag: Range | undefined;
function request() { if (!redraw) redraw = requestAnimationFrame(paint); }
function position() { return scrub ?? sound.time; }
function recital() {
  const s = position(), take = sound.take, rollOn = sound.running ? sound.speed : 0;
  const trace = cycle(view, preset);
  const event = view === "Reed" && s < 1 && (trace || rollOn <= 0.125 || select("step").value === "tick");
  const body = fields.row(take, "body", s, true, rollOn);
  const tip = view === "Reed" ? fields.row(take, "tip", s, true, rollOn) : undefined;
  const onset = event ? fields.row(take, "onset", s, true, rollOn) : undefined;
  const note = clock.notes[noteAt(s)]!, bar = barAt(s);
  const key = (s * 1000 < note[1] && s * 1000 >= note[0]) || s < 0.22 ? note[2] : null;
  const state: Frame = { time: s, fields, take, body, tip, onset, key, bar, ...sound.selection,
    running: sound.running, speed: sound.speed };
  if (lastBar !== bar) {
    select("bars").selectedIndex = bar;
    button("prev").disabled = bar === 0; button("next").disabled = bar + 1 >= clock.bars.length;
    lastBar = bar;
  }
  set($("note"), key === null ? "—" : noteName(key));
  set($("now"), timeName(s));
  if (scrub === undefined) slider.value = String(s);
  slider.setAttribute("aria-valuetext", timeName(s) + ", bar " + clock.bars[bar]![0]);
  const loading = !body || (event && !onset) || (view === "Reed" && !tip);
  set($("point"), loading ? "Loading…" : s.toFixed(event ? 6 : view === "Reed" ? 5 : 3) + " s");
  const mode = sound.waiting ? "Loading" : sound.running ? "Pause" : "Play";
  if (lastMotion !== mode) {
    const play = button("play");
    play.querySelector("use")!.setAttribute("href", sound.playing ? "#i-pause" : "#i-play");
    set(play.querySelector("span")!, mode);
    lastMotion = mode;
  }
  $("repeat").hidden = !sound.loop;
  press(button("loop"), !!sound.loop);
  if (sound.loop) set($("repeat").querySelector("output")!, sound.loop.map(t => t.toFixed(3)).join(" – ") + " s");
  waveform(wave, state, sound.loop); score(roll, state);
  part(bar, s);
  if (view === "Spectrum" && scrub === undefined) pressureHistory(s);
  if (sound.running || sound.waiting) request();
  return state;
}

function paint() {
  redraw = 0;
  const state = live.stream?.snapshot() ?? recital();
  const trace = cycle(view, preset);
  if (state.live) set($("point"), state.running ? state.time.toFixed(3) + " s" : "Live");
  const positionKey = state.version + state.room + (state.live ? state.live.stereo ? "stereo" : "direct" : "");
  if (lastVersion !== positionKey) {
    if (state.live) {
      set($("listenerMode"), state.live.stereo ? "Concert hall" : "Direct sound");
      set($("listenerSeat"), "Stalls · 2.2 m · " + (state.live.stereo ? "Stereo" : "Mono"));
    }
    for (const node of all("[data-body]")) press(node, node.dataset.body === state.version);
    for (const node of all("[data-room]")) press(node, node.dataset.room === state.room);
    set($("distance"), bellDistance(state.room).toFixed(1) + " m");
    const experiment = $("experiment"), gold = state.version === "gold";
    experiment.hidden = state.version === "maple";
    button("inspect-vent").hidden = state.version !== "vent";
    set(experiment.querySelector("b")!, gold ? "14K gold" : "A vent held open");
    set(experiment.querySelector("span")!, gold && state.live
      ? "Gold keys and a heavier gold reed. The live air column has rigid walls on both instruments."
      : gold
      ? "Gold replaces wood and key stock. Spaced gold skins in each blade preserve bending stiffness and double the moving mass."
      : "A 2.1 mm opening on the wing stays open. Listen for a pitch change on the low notes.");
    lastVersion = positionKey;
  }
  traces(state);
  if (inspected !== undefined) {
    const lift = state.body?.[66 + inspected];
    set(opening.querySelector("strong")!, lift === undefined ? "—" : (100 * lift).toFixed(0) + "%");
    opening.querySelector("i")!.style.transform = "scaleX(" + (lift ?? 0) + ")";
  }
  if (view === "Hall" && preset === 2) {
    const table = $<HTMLTableElement>("arrivals");
    if (table.dataset.pair !== positionKey) {
      table.dataset.pair = positionKey;
      const mono = !!state.live && !state.live.stereo;
      table.replaceChildren();
      const header = table.insertRow();
      for (const label of mono ? ["Path", "ms"] : ["Path", "L / ms", "R / ms"]) {
        const cell = document.createElement("th");
        cell.textContent = label;
        header.append(cell);
      }
      for (const { name, paths, color } of arrivals(state.room, mono)) {
        const row = table.insertRow(), label = row.insertCell();
        label.textContent = name;
        label.style.color = "#" + color.toString(16);
        for (const { ms } of paths) row.insertCell().textContent = ms.toFixed(1);
      }
      set($("caption"), mono ? "Direct flight time from bell to centre microphone. Live mono omits the reflections." :
        "Follow the bell to each microphone, directly and by three single reflections. Times run from emission to arrival.");
    }
  }
  if (trace) {
    lens = traceCycle(drawing, state, Number(select("window").value), drag);
    set(button("slow"), sound.speed === 1 / 1024 ? "▶ 1×" : "▶ 1/1024×");
    button("slow").title = sound.speed === 1 / 1024 ? "Resume normal speed" : "Play in slow motion";
    button("narrow").disabled = lens?.min === undefined;
    button("wide").disabled = lens?.max === undefined;
  } else if (diagram(view)) diagramView(view, state);
  else picture.update(state);
}

function showCamera(next: View, shot?: number) {
  choose(next, shot);
  if (window.matchMedia("(max-width: 1039px)").matches)
    $("views").closest(".visual")?.scrollIntoView({ block: "nearest" });
}
function choose(next: View, shot?: number) {
  fields.retry();
  // Keep the same chimney under inspection when crossing between
  // the mechanical and acoustic views. Explicit presets always win.
  shot ??= inspected === undefined ? 0 : Math.max(0, shots[next].findIndex(n => n === "Holes"));
  const port = shots[next][shot] === "Holes" ? hole : undefined;
  if (view !== next || inspected !== port) traces = readings(next, $("scope"), showCamera, port);
  inspected = port;
  view = next;
  preset = shot;
  for (const tab of all("[data-view-tab]")) press(tab, tab.dataset.viewTab === view);
  const chart = diagram(view, preset), trace = cycle(view, preset);
  canvas.hidden = chart;
  drawing.hidden = !chart;
  lens = drag = undefined;
  $("cycle-tools").hidden = !trace;
  $("frame").dataset.cycle = String(trace);
  drawing.setAttribute("aria-label", trace ? "Reed motion, air flow and pressure. Drag to inspect a sample." : words[view]);
  $("frame").dataset.chart = String(chart);
  const cameras = shots[view].map((name, i) => {
    const b = document.createElement("button");
    b.textContent = name;
    press(b, i === shot);
    b.onclick = () => choose(next, i);
    return b;
  });
  $("angles").replaceChildren(...cameras);
  $("vents").hidden = port === undefined;
  $("frame").dataset.hole = String(port !== undefined);
  $("section").hidden = view !== "Player" || preset > 2;
  const paths = view === "Hall" && preset === 2;
  $("arrivals").hidden = !paths;
  if (paths) delete $("arrivals").dataset.pair;
  $("frame").dataset.paths = String(paths);
  set($("caption"), trace
    ? "Drag to inspect the tip. The red line shows signed gap under compression. Amber shows the remaining opening."
    : words[view]);
  set($("shortcut"), live.stream ? "Hold a key · Shift for more wind · Esc releases all" : trace ? "± steps · First attack for forces" :
    chart ? "Space to play · , and . to step" : "Drag to orbit · Scroll to zoom · Space to play");
  if (live.stream) {
    if (trace) set($("caption"), "Live cycle at 48 kHz. The red trace marks compression and amber follows the opening.");
    if (view === "Spectrum") set($("caption"), "Pressure in the stalls. Each column ends on the audio clock.");
    if (view === "Bore") set($("caption"), "Compression and rarefaction in a rigid bore. Return to the recital to see wall motion.");
    if (view === "Hall") set($("caption"), "The stalls hear all 24 vents and the bell. Stereo adds reflections from the stage, walls and ceiling.");
  }
  $("scale").hidden = view !== "Bore" && view !== "Flow";
  if (!$("scale").hidden) $("scale").innerHTML = view === "Bore"
    ? "−5.2 &nbsp; kPa &nbsp; +5.2<i></i>" : "−650 &nbsp; mL/s &nbsp; +650<i></i>";
  if (port !== undefined) {
    const h = geometry.holes[port]!;
    picker.selectedIndex = port;
    button("upstream").disabled = port === 0;
    button("downstream").disabled = port === geometry.holes.length - 1;
    set(opening.querySelector("span")!, (h[6] ? "Pad" : "Finger") + " lift");
    const name = geometry.names[port]!;
    const detail = view === "Instrument" ? (h[6] ? "Watch the clearance under the pad." : "The finger seals this opening in Player.")
      : view === "Bore" ? "The dot shows pressure inside the chimney." : "A warm dot means air leaves the hole.";
    const diameter = Number((2000 * h[5]).toFixed(2));
    set($("caption"), name + " · Ø " + diameter + " mm · " + (1000 * h[8]).toFixed(1) + " mm chimney. " + detail);
  }
  picture.choose(view, preset, inside, hole);
  spectrumPage = "";
  request();
}
for (const name of views) {
  const tab = document.createElement("button");
  tab.textContent = tab.dataset.viewTab = name;
  tab.onclick = () => choose(name);
  $("views").append(tab);
}
button("section").onclick = () => {
  inside = !inside;
  press(button("section"), inside);
  button("section").textContent = inside ? "Show skin" : "Show anatomy";
  choose(view, preset);
};
button("expand").onclick = () => {
  const enlarged = $("desk").classList.toggle("enlarged");
  press(button("expand"), enlarged);
  const text = enlarged ? "Restore the view" : "Enlarge the view";
  button("expand").title = text; button("expand").setAttribute("aria-label", text);
  $("desk").scrollIntoView({ block: "nearest" });
  request();
};
button("overlay").onclick = () => {
  overlay = !overlay;
  press(button("overlay"), overlay);
  $("readings").hidden = !overlay;
  opening.hidden = !overlay;
};
button("macro").onclick = () => choose("Reed");
button("flow").onclick = () => choose("Flow", 3);
button("plus").onclick = () => picture.zoom(1.4);
button("minus").onclick = () => picture.zoom(1 / 1.4);
button("home").onclick = picture.reset;
function mode(active: boolean) {
  sound.pause();
  scrub = undefined;
  if (active) void live.open(sound.selection.version);
  else live.close();
  const control = button("live");
  press(control, active);
  control.querySelector("b")!.textContent = active ? "Back to Mozart" : "Play live";
  $("liveKeys").hidden = $("listenLive").hidden = !active;
  $("steps").hidden = active;
  document.body.classList.toggle("playing-live", active);
  choose(view, preset);
}
button("live").onclick = () => mode(!live.stream);
function toggle() { if (sound.playing) sound.pause(); else void sound.play(); }
button("play").onclick = toggle;
select("speed").onchange = () => sound.tempo(Number(select("speed").value));
function seek(t: number) {
  const at = clamp(t, 0, duration);
  fields.retry();
  sound.seek(at);
  spectrumPage = "";
  request();
}
slider.oninput = () => { scrub = slider.valueAsNumber; request(); };
slider.onchange = () => { scrub = undefined; seek(slider.valueAsNumber); };
slider.onpointercancel = () => { scrub = undefined; request(); };
slider.onpointermove = e => {
  const f = clamp(e.offsetX / slider.clientWidth);
  const output = $("hover");
  output.hidden = false;
  output.style.left = clamp(f * 100, 13, 87) + "%";
  output.textContent = timeName(f * duration) + " · " + clock.bars[barAt(f * duration)]![0];
};
slider.onpointerleave = () => { $("hover").hidden = true; };
roll.onclick = e => seek(scoreTime(e.offsetX, roll.clientWidth, position()));
button("part").onclick = () => {
  music.hidden = !music.hidden;
  button("part").setAttribute("aria-expanded", String(!music.hidden));
  button("part").title = (music.hidden ? "Show" : "Hide") + " the bassoon part";
  request();
};
for (const [key] of clock.bars) {
  const option = new Option("Bar " + key, key);
  if (key.endsWith("b")) option.title = "Repeat";
  select("bars").add(option);
}
select("bars").onchange = () => seek(timeAt(select("bars").selectedIndex));
button("prev").onclick = () => seek(timeAt(barAt(position()) - 1));
button("next").onclick = () => seek(timeAt(barAt(position()) + 1));
function barLoop() {
  const i = barAt(position());
  sound.repeat([timeAt(i), timeAt(i + 1)]);
}
button("loop").onclick = () => { if (sound.loop) sound.repeat(); else barLoop(); };
button("onebar").onclick = barLoop;
button("a").onclick = () => {
  const start = position();
  if (sound.loop && start < sound.loop[1] - 0.05) sound.repeat([start, sound.loop[1]]);
};
button("b").onclick = () => {
  const end = position();
  if (sound.loop && end > sound.loop[0] + 0.05) sound.repeat([sound.loop[0], end]);
};
function step(direction: number) {
  const t = position();
  sound.pause();
  const mode = select("step").value;
  if (mode === "tick" && (t > 1 || (t === 1 && direction > 0))) {
    warn("Substeps cover the first second. Use First attack to return.");
    return;
  }
  const dt = mode === "tick" ? 1 / (6 * rate) : mode === "frame" ? 1 / rate : Number(mode);
  if ((mode === "tick" || mode === "frame") && view !== "Reed") choose("Reed");
  seek((Math.round(t / dt) + direction) * dt);
}
button("earlier").onclick = () => step(-1);
button("later").onclick = () => step(1);
button("event").onclick = () => {
  sound.pause();
  sound.repeat();
  select("step").value = "tick";
  if (!cycle(view, preset)) choose("Reed");
  seek(0.22);
};
function inspect(t?: number) {
  if (t === undefined) return;
  sound.pause();
  select("step").value = t < 1 ? "tick" : "frame";
  seek(t);
}
button("narrow").onclick = () => inspect(lens?.min);
button("wide").onclick = () => inspect(lens?.max);
select("window").onchange = request;
button("slow").onclick = () => {
  const speed = select("speed"), fast = sound.speed !== 1 / 1024;
  speed.value = fast ? ".0009765625" : "1";
  if (fast && (position() < 0.19 || position() >= duration)) seek(0.22);
  sound.tempo(Number(speed.value));
  if (!sound.playing) void sound.play();
};
drawing.onpointerdown = e => {
  if (live.stream || !cycle(view, preset) || !e.isPrimary || e.button !== 0 || !lens) return;
  const x = e.clientX - drawing.getBoundingClientRect().left;
  if (x < lens.range.left || x > lens.range.left + lens.range.width) return;
  drawing.setPointerCapture(e.pointerId);
  drag = lens.range;
  inspect(sampleAt(x, drag));
};
drawing.onpointermove = e => {
  if (drag && drawing.hasPointerCapture(e.pointerId)) {
    inspect(sampleAt(e.clientX - drawing.getBoundingClientRect().left, drag));
  }
};
drawing.onlostpointercapture = () => { drag = undefined; request(); };
for (const node of all("[data-body]")) node.onclick = () => {
  if (live.stream) {
    const choice = node.dataset.body as Body;
    if (choice !== live.stream.body) void live.open(choice);
    return;
  }
  $("status").hidden = true;
  void sound.select({ ...sound.requested, version: node.dataset.body as Body });
};
for (const node of all("[data-room]")) node.onclick = () => {
  $("status").hidden = true;
  void sound.select({ ...sound.requested, room: node.dataset.room as Room });
};

const moments: [number, string, string, View, number][] = [
  [0, "A reed starts to sing", "The B♭ begins as two blades pull together. Pause to inspect a single opening.", "Reed", 0],
  [12.61, "The octave drop", "Watch the right hand catch the low D as the player eases the breath.", "Player", 2],
  [49.8, "The trill", "The pads move between two fingerings before the phrase drops to low F.", "Flow", 0],
  [229.1, "One breath, two Gs", "Watch the chest refill before the leap to the sustained upper G.", "Player", 3],
];
for (const [t, name, copy, v, k] of moments) {
  const b = document.createElement("button");
  b.innerHTML = "<small>▶ " + timeName(t) + "</small><strong>" + name + "</strong><span>" + copy + "</span>";
  b.onclick = () => {
    if (live.stream) mode(false);
    sound.pause(); sound.repeat(); choose(v, k); seek(t); void sound.play();
    $("desk").scrollIntoView({ block: "start" });
  };
  $("moments").append(b);
}
// Freeze the shared moment on opening the panel, even if the transport
// crosses a bar or a repeat while the listener is copying the address.
const passage = $<HTMLDialogElement>("passage"), address = $<HTMLInputElement>("address");
const save = $<HTMLAnchorElement>("save"), prepare = button("prepare"), copy = button("copy");
address.onclick = () => address.select();
copy.onclick = async () => {
  address.select();
  try {
    await navigator.clipboard.writeText(address.value);
    set(copy, "Copied");
  } catch {
    address.focus(); address.select(); set(copy, "Select & copy");
  }
};
button("share").onclick = () => {
  const t = position(), selected = sound.selection, { version, room } = selected;
  const loop = sound.loop, shot = shots[view][preset];
  const url = new URL(location.pathname, location.origin), q = url.searchParams;
  q.set("t", String(t));
  q.set("view", view);
  if (shot) q.set("shot", shot);
  if (inspected !== undefined) q.set("hole", String(inspected + 1));
  if (inside && view === "Player") q.set("anatomy", "1");
  if (!overlay) q.set("overlay", "0");
  if (!music.hidden) q.set("score", "1");
  if (version !== "maple") q.set("body", version);
  if (room !== "seat") q.set("room", room);
  if (loop) { q.set("in", String(loop[0])); q.set("out", String(loop[1])); }
  for (const id of ["step", "speed", "window"]) {
    const choice = select(id);
    if (!choice.options[choice.selectedIndex]?.defaultSelected) q.set(id, choice.value);
  }
  address.value = url.href;
  const name = { maple: "Maple", gold: "14K gold", vent: "Open vent" }[version];
  const seat = { seat: "Stalls", near: "Close", loft: "Gallery" }[room];
  set($("moment"), ["Bar " + clock.bars[barAt(t)]![0], timeName(t), name, seat, view, shot].filter(Boolean).join(" · "));
  const seconds = loop ? loop[1] - loop[0] : duration;
  const caption = loop ? "Loop " + loop.map(x => x.toFixed(3)).join(" – ") + " s" : "Full Allegro";
  set($("capture"), caption + " · Stereo at 48 kHz · Original speed");
  set(copy, "Copy link");
  save.hidden = true;
  prepare.disabled = prepare.hidden = false;
  const cancel = new AbortController(), status = $("progress");
  const size = 4 * rate * seconds / 1e6;
  set(status, size.toFixed(size < 1 ? 2 : 1) + " MB");
  passage.onclose = () => {
    cancel.abort();
    const file = save.href;
    save.removeAttribute("href");
    // Give a just-started download time to acquire the blob.
    if (file) window.setTimeout(() => URL.revokeObjectURL(file), 1000);
  };
  prepare.onclick = async () => {
    prepare.disabled = true;
    const progress = (fraction: number) => set(status, Math.round(100 * fraction) + "%");
    progress(0);
    try {
      const audio = await sound.wav(selected, loop ?? [0, duration], cancel.signal, progress);
      if (cancel.signal.aborted) return;
      save.href = URL.createObjectURL(audio);
      save.download = ["K292-I", version, room, ...(loop ?? [])].join("-") + ".wav";
      prepare.hidden = true;
      save.hidden = false;
      save.focus();
    } catch {
      if (cancel.signal.aborted) return;
      set(status, "Couldn’t load the audio. Try again.");
      prepare.disabled = false;
    }
  };
  passage.showModal();
};
function openMoment(q: URLSearchParams) {
  const v = views.find(x => x === q.get("view")) ?? "Instrument";
  const shot = Math.max(0, shots[v].findIndex(x => x === q.get("shot")));
  const port = Number(q.get("hole")) - 1;
  if (Number.isInteger(port) && port >= 0 && port < geometry.holes.length) hole = port;
  for (const id of ["step", "speed", "window"]) {
    const option = Array.from(select(id).options).find(x => x.value === q.get(id));
    if (option) option.selected = true;
  }
  sound.speed = Number(select("speed").value);
  const body = q.get("body"), room = q.get("room");
  sound.selection = { version: body === "gold" || body === "vent" ? body : "maple",
    room: room === "near" || room === "loft" ? room : "seat" };
  const t = Number(q.get("t")), a = Number(q.get("in")), b = Number(q.get("out"));
  if (t >= 0 && t <= duration) sound.seek(t);
  if (q.has("in") && a >= 0 && b <= duration && b - a >= 0.05) sound.repeat([a, b]);
  choose(v, shot);
  if (q.get("score") === "1") button("part").click();
  if (q.get("overlay") === "0") button("overlay").click();
  if (v === "Player" && q.get("anatomy") === "1" && !button("section").hidden) button("section").click();
}
window.addEventListener("keydown", e => {
  if (live.stream || passage.open) return;
  if (e.metaKey || e.ctrlKey || e.altKey || (e.target as Element)?.closest("input,select,textarea")) return;
  if (e.key === "Escape" && $("desk").classList.contains("enlarged")) button("expand").click();
  if (e.code === "Space" && !(e.target as Element)?.closest("button,a")) {
    e.preventDefault(); if (!e.repeat) toggle();
  }
  if (e.key === "," || e.key === ".") step(e.key === "." ? 1 : -1);
});
window.addEventListener("pagehide", e => {
  if (live.stream) mode(false);
  sound.pause();
  if (!e.persisted) { sound.dispose(); picture.dispose(); }
});
document.addEventListener("visibilitychange", () => { if (document.hidden) sound.pause(); else request(); });
window.addEventListener("resize", request);
document.fonts.ready.then(request);
openMoment(new URLSearchParams(location.search));
button("play").disabled = false;
void sound.prepare(sound.time).catch(() => warn("Press Play to load the recording."));
window.setTimeout(picture.preparePlayer, 2100);
