import "./studio.css";
import {
  CAPTURE,
  NOTES,
  RATE,
  STRIDE,
  WhistleEngine,
  type GestureEvent,
  type PlayerConfig,
  type SpectrumReadout,
} from "./engine";
import { WhistleProbes, get } from "./probes";
import { WhistleStage } from "./stage";

const button = (id: string) => get<HTMLButtonElement>(id);
const slider = (id: string) => get<HTMLInputElement>(id);
const optionBoxes = Array.from(document.querySelectorAll<HTMLInputElement>("#options input"));
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

function readConfig(): PlayerConfig {
  let flags = 0;
  for (const box of optionBoxes) {
    const bit = Number(box.dataset.flag);
    const invert = box.dataset.invert === "1";
    // Default checkboxes mean "physics ON"; invert=1 means checkbox checked sets the flag bit (e.g. room reverb).
    if (invert ? box.checked : !box.checked) flags |= bit;
  }
  return {
    flags,
    pressure: slider("pressure").valueAsNumber,
    useManualPressure: get<HTMLInputElement>("manual-pressure").checked,
    labiumOffset: slider("labium-offset").valueAsNumber / 1000,
    breathGain: slider("breathiness").valueAsNumber,
    vibrato: slider("vibrato").valueAsNumber / 100,
  };
}

function updateLabels(): void {
  const manual = get<HTMLInputElement>("manual-pressure").checked;
  get("pressure-val").textContent = manual
    ? `${slider("pressure").valueAsNumber} Pa (manual)`
    : `${slider("pressure").valueAsNumber} Pa (auto)`;
  get("offset-val").textContent = `${slider("labium-offset").valueAsNumber.toFixed(2)} mm`;
  get("breath-val").textContent = `${slider("breathiness").valueAsNumber.toFixed(2)}×`;
  get("vib-val").textContent = `${slider("vibrato").valueAsNumber}%`;
}

function setPressedGroup(id: string, attr: string, value: string): void {
  for (const b of get(id).querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b.dataset[attr] === value));
  }
}

/** Format 6-hole tin whistle fingering diagram from top hole (hole 6) to bottom hole (hole 1). */
function fingeringDots(mask: number): string {
  let out = "";
  for (let bit = 5; bit >= 0; bit--) {
    out += (mask & (1 << bit)) === 0 ? "●" : "○";
  }
  return out;
}

/**
 * Authored traditional Irish D-major jig/reel study driven strictly by
 * 6-hole finger masks, slurs, Irish cuts, and blowing pressure trajectories.
 * Zero pitch targets — every note and octave jump emerges from the solver.
 */
function irishStudy(): GestureEvent[] {
  // Indices in NOTES: 0=D5, 1=E5, 2=F#5, 3=G5, 4=A5, 5=B5, 6=C6, 7=C#6, 8=D6, 10=E6, 11=F#6
  const beat = Math.round(0.175 * RATE);
  const seq: [number, number, boolean, number][] = [
    // Opening phrase rising through first octave with an Irish cut on A5
    [0, 1.5, false, 1.0],
    [1, 0.75, true, 1.0],
    [2, 0.75, true, 1.02],
    [4, 1.5, false, 1.0],
    [5, 0.22, true, 1.04], // Quick Irish finger cut!
    [4, 1.28, true, 1.0],
    [3, 1.0, false, 1.0],
    [2, 1.0, true, 1.0],
    [1, 1.0, true, 0.98],
    [0, 2.0, true, 0.98],
    // Second phrase leaping cleanly into the overblown second octave (D6, E6, F#6)
    [2, 1.0, false, 1.0],
    [4, 1.0, true, 1.02],
    [8, 1.5, false, 1.0],  // D6 (vented hole 6)
    [10, 0.75, true, 1.02], // E6 (overblown!)
    [11, 0.75, true, 1.0],  // F#6 (overblown!)
    [10, 1.0, true, 1.0],
    [8, 1.5, false, 1.0],
    [5, 0.75, true, 1.0],
    [4, 0.75, true, 1.0],
    [3, 1.0, false, 1.0],
    [2, 1.0, true, 1.0],
    [1, 1.0, true, 1.0],
    [0, 3.0, true, 0.98],
  ];
  const events: GestureEvent[] = [];
  let frame = 0;
  for (const [index, beats, slur, scale] of seq) {
    events.push({ index, frame, slur, scale });
    frame += Math.round(beats * beat);
  }
  events.push({ index: -1, frame });
  return events;
}

const keysEl = get("keys");
const infoDialog = get<HTMLDialogElement>("notes");
button("about").onclick = () => infoDialog.showModal();
updateLabels();

async function boot(): Promise<void> {
  const engine = await WhistleEngine.load();
  let { geometry, csgSlice } = engine.configure(readConfig());
  const probes = new WhistleProbes(csgSlice);
  const stage = new WhistleStage(get<HTMLCanvasElement>("scene"), get<HTMLCanvasElement>("labels"), geometry);

  let intro = engine.demo(0); // Live D5 silent physics preview
  let capture = intro.capture;
  let previewSpec: SpectrumReadout = intro.spectrum;
  let preview = true;
  let current = 0;
  let register: 1 | 2 = 1;
  let gate = false;
  let latch = false;
  let sequence = false;
  let speed: "live" | "slow" | "freeze" = "live";
  let start = performance.now();
  let lastDraw = 0;
  let lastRead = 0;
  let heldCode = "";
  let activePointer: number | undefined;

  get("loading").hidden = true;
  for (const id of ["hold", "study", "reset", "orn-cut", "orn-tap", "orn-roll"]) {
    button(id).disabled = false;
  }

  function refreshSelection(): void {
    const note = NOTES[current]!;
    get("selected-note").textContent =
      `${note.name} · ${fingeringDots(note.mask)}${note.note ? ` · ${note.note}` : ""}`;
    for (const k of keysEl.querySelectorAll("button")) {
      const idx = Number(k.dataset.note);
      const isCur = idx === current;
      k.classList.toggle("selected", isCur);
      k.classList.toggle("down", isCur && gate);
      k.setAttribute("aria-pressed", String(isCur && gate));
    }
    button("hold").setAttribute("aria-pressed", String(latch));
    button("hold").textContent = latch ? "Release" : "Hold note";
    button("study").classList.toggle("playing", sequence);
    button("study").querySelector("span")!.textContent = sequence ? "Stop Irish air" : "Play Irish air";
  }

  function buildKeyboard(): void {
    const list = NOTES.map((n, i) => ({ n, i })).filter(({ n }) => n.register === register);
    keysEl.style.setProperty("--count", String(list.length));
    keysEl.replaceChildren();
    setPressedGroup("register", "reg", String(register));
    for (const { n, i } of list) {
      const k = document.createElement("button");
      k.dataset.note = String(i);
      if (n.name === "C6" || n.name === "D6c") k.classList.add("cross");
      k.title = `${n.name} (${n.nominalHz.toFixed(0)} Hz ref) · ${n.pressurePa} Pa · Key ${n.shortcut.toUpperCase()}`;
      k.innerHTML = `<span class="note-name">${n.name}</span><span class="dots">${fingeringDots(n.mask)}</span><kbd>${n.shortcut.toUpperCase()}</kbd>`;
      k.onclick = (e) => {
        if (e.detail === 0) {
          if (latch && gate && i === current) stop();
          else {
            latch = true;
            playNote(i);
          }
        }
      };
      keysEl.append(k);
    }
    refreshSelection();
  }

  function setInspect(mode: "live" | "slow" | "freeze"): void {
    if (speed === "live" && mode !== "live" && !preview) {
      capture = engine.history.capture(engine.frame());
    }
    if (mode === "freeze") {
      slider("scrub").value = String(
        speed === "live" && !preview ? CAPTURE - 1 : frameIndex(performance.now()),
      );
    }
    speed = mode;
    slider("scrub").hidden = mode !== "freeze";
    setPressedGroup("speeds", "speed", mode);
    start = performance.now();
  }

  function frameIndex(now: number): number {
    if (speed === "freeze") return slider("scrub").valueAsNumber;
    if (reduced.matches && preview && speed === "live") return 0;
    return Math.floor((((now - start) / 1000) * RATE) / (STRIDE * 120)) % CAPTURE;
  }

  function renderLoop(now: number): void {
    requestAnimationFrame(renderLoop);
    if (now - lastDraw < 1000 / 60 - 1 || document.hidden) return;
    lastDraw = now;
    const frame = engine.frame();
    const isLive = !preview && speed === "live";
    const snapshot = isLive
      ? engine.history.at(frame)
      : capture[Math.max(0, Math.min(CAPTURE - 1, frameIndex(now)))]!;

    const spec = preview ? previewSpec : engine.history.analyzeAudio();
    stage.render(snapshot);
    probes.paint(snapshot, geometry, csgSlice, spec);

    if (now - lastRead < 90) return;
    lastRead = now;
    const refHz = NOTES[current]!.nominalHz;
    if (spec.pitchHz > 0) {
      const cents = 1200 * Math.log2(spec.pitchHz / refHz);
      const sign = cents >= 0 ? "+" : "";
      get("pitch").textContent = `${spec.pitchHz.toFixed(1)} Hz (${sign}${cents.toFixed(0)}¢)`;
    } else {
      get("pitch").textContent = "— Hz";
    }

    const modeEl = get("mode");
    modeEl.textContent =
      speed === "freeze"
        ? "Frozen frame"
        : speed === "slow"
          ? "Replay · 1/120 speed"
          : preview
            ? "Silent physics preview · 1/120"
            : gate
              ? "Live · 48 kHz / 192 kHz solve"
              : "At rest";
    modeEl.dataset.active = String(gate);
    button("save").disabled = engine.history.count === 0;
  }

  function stop(): void {
    engine.stop();
    gate = false;
    latch = false;
    sequence = false;
    heldCode = "";
    activePointer = undefined;
    refreshSelection();
  }

  function release(): void {
    if (!latch && !sequence) engine.release();
  }

  function playNote(i: number): void {
    const slur = gate && !sequence;
    current = i;
    const note = NOTES[i]!;
    if (!get<HTMLInputElement>("manual-pressure").checked) {
      slider("pressure").value = String(note.pressurePa);
      updateLabels();
    }
    gate = true;
    sequence = false;
    preview = false;
    if (speed !== "live") setInspect("live");
    refreshSelection();
    engine.start([{ index: i, frame: 0, slur }]).catch(engine.failed);
  }

  engine.failed = (err) => {
    stop();
    get("tip").textContent = err instanceof Error ? err.message : "Could not start audio.";
  };

  engine.played = (idx) => {
    if (idx < 0) {
      stop();
      return;
    }
    current = idx;
    const n = NOTES[idx]!;
    if (n.register !== register) {
      register = n.register;
      buildKeyboard();
    } else {
      refreshSelection();
    }
  };

  const hitNote = (target: EventTarget | null) => {
    const b = target instanceof Element ? target.closest<HTMLButtonElement>("button[data-note]") : null;
    return b ? Number(b.dataset.note) : -1;
  };

  keysEl.onpointerdown = (e) => {
    const i = hitNote(e.target);
    if (i < 0 || activePointer !== undefined || e.button !== 0) return;
    e.preventDefault();
    keysEl.setPointerCapture(e.pointerId);
    activePointer = e.pointerId;
    playNote(i);
  };
  keysEl.onpointermove = (e) => {
    if (e.pointerId !== activePointer) return;
    const i = hitNote(document.elementFromPoint(e.clientX, e.clientY));
    if (i >= 0 && i !== current) playNote(i);
  };
  keysEl.onlostpointercapture = (e) => {
    if (e.pointerId === activePointer) {
      activePointer = undefined;
      release();
    }
  };

  window.addEventListener("keydown", (e) => {
    if (infoDialog.open || e.ctrlKey || e.altKey || e.metaKey) return;
    if (e.key === "Escape") {
      stop();
      return;
    }
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    const key = e.key.toLowerCase();
    if (key === "c" && gate) { engine.ornament("cut", current); return; }
    if (key === "t" && gate) { engine.ornament("tap", current); return; }
    if (key === "r" && gate) { engine.ornament("roll", current); return; }
    if (key === "1" || key === "2") {
      register = key === "1" ? 1 : 2;
      buildKeyboard();
      return;
    }
    if (key === " ") {
      if (e.target instanceof HTMLButtonElement) return;
      e.preventDefault();
      if (!e.repeat) {
        heldCode = e.code;
        playNote(current);
      }
      return;
    }
    const found = NOTES.findIndex((n) => n.register === register && n.shortcut === key);
    if (found < 0) return;
    e.preventDefault();
    if (e.repeat) return;
    heldCode = e.code;
    playNote(found);
  });

  window.addEventListener("keyup", (e) => {
    if (heldCode === e.code) {
      heldCode = "";
      release();
    }
  });
  window.addEventListener("blur", stop);

  button("hold").onclick = () => {
    if (latch) stop();
    else {
      latch = true;
      playNote(current);
    }
  };

  button("study").onclick = () => {
    if (sequence) {
      stop();
      return;
    }
    stop();
    get<HTMLInputElement>("manual-pressure").checked = false;
    updateLabels();
    engine.player(readConfig());
    preview = false;
    gate = true;
    sequence = true;
    setInspect("live");
    register = 1;
    current = 0;
    buildKeyboard();
    engine.start(irishStudy()).catch(engine.failed);
  };

  button("orn-cut").onclick = () => { if (gate) engine.ornament("cut", current); };
  button("orn-tap").onclick = () => { if (gate) engine.ornament("tap", current); };
  button("orn-roll").onclick = () => { if (gate) engine.ornament("roll", current); };

  for (const b of get("register").querySelectorAll("button")) {
    b.onclick = () => {
      const reg = (Number(b.dataset.reg) === 2 ? 2 : 1) as 1 | 2;
      if (reg === register) return;
      register = reg;
      const firstInReg = NOTES.findIndex((n) => n.register === reg);
      if (firstInReg >= 0) current = firstInReg;
      buildKeyboard();
      if (latch) playNote(current);
      else if (preview) reconfigure();
    };
  }

  function reconfigure(): void {
    const cfg = readConfig();
    const res = engine.configure(cfg);
    geometry = res.geometry;
    csgSlice = res.csgSlice;
    probes.setCsgSlice(csgSlice);
    stage.replace(geometry);
    if (preview) {
      intro = engine.demo(current);
      capture = intro.capture;
      previewSpec = intro.spectrum;
    }
  }

  slider("pressure").oninput = () => {
    get<HTMLInputElement>("manual-pressure").checked = true;
    updateLabels();
    engine.player(readConfig());
  };
  get<HTMLInputElement>("manual-pressure").onchange = () => {
    updateLabels();
    engine.player(readConfig());
    if (preview) reconfigure();
  };
  for (const id of ["labium-offset", "breathiness", "vibrato"]) {
    slider(id).oninput = () => {
      updateLabels();
      engine.player(readConfig());
    };
    slider(id).onchange = () => {
      if (id === "labium-offset" || preview) reconfigure();
    };
  }
  for (const box of optionBoxes) box.onchange = reconfigure;

  for (const b of get("views").querySelectorAll("button")) {
    b.onclick = () => {
      const v = b.dataset.view as "body" | "section" | "labium";
      setPressedGroup("views", "view", v);
      stage.setView(v);
    };
  }
  for (const b of get("speeds").querySelectorAll("button")) {
    b.onclick = () => setInspect(b.dataset.speed as "live" | "slow" | "freeze");
  }
  button("in").onclick = () => stage.magnify(1.25);
  button("out").onclick = () => stage.magnify(0.8);
  button("home").onclick = () => stage.home();

  button("reset").onclick = () => {
    stop();
    preview = true;
    register = 1;
    current = 0;
    get<HTMLInputElement>("manual-pressure").checked = false;
    for (const id of ["pressure", "labium-offset", "breathiness", "vibrato"]) {
      slider(id).value = slider(id).defaultValue;
    }
    for (const box of optionBoxes) box.checked = box.defaultChecked;
    updateLabels();
    reconfigure();
    engine.reset();
    setInspect("live");
    stage.setView("body");
    setPressedGroup("views", "view", "body");
    buildKeyboard();
  };

  button("save").onclick = () => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(engine.history.wav());
    link.download = "FrankenSim-Clare-D-Tin-Whistle.wav";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  buildKeyboard();
  requestAnimationFrame(renderLoop);
}

boot().catch((err) => {
  get("loading").textContent = err instanceof Error ? err.message : "Failed to initialize engine.";
});
