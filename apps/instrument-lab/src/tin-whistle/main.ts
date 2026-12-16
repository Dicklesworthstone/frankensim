import "./studio.css";
import {
  AeroacousticEngine,
  CAPTURE,
  DEVICE_CATALOG,
  RATE,
  STRIDE,
  type DeviceGeometry,
  type GestureEvent,
  type PlayerConfig,
  type SpectrumReadout,
} from "./engine";
import { DeviceProbes, get } from "./probes";
import { DeviceStage } from "./stage";

const button = (id: string) => get<HTMLButtonElement>(id);
const slider = (id: string) => get<HTMLInputElement>(id);
const selectEl = (id: string) => get<HTMLSelectElement>(id);
const optionBoxes = Array.from(document.querySelectorAll<HTMLInputElement>("#options input"));
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

let activeFsim = DEVICE_CATALOG[0]!.fsim;

function readConfig(): PlayerConfig {
  let flags = 0;
  for (const box of optionBoxes) {
    const bit = Number(box.dataset.flag);
    const invert = box.dataset.invert === "1";
    if (invert ? box.checked : !box.checked) flags |= bit;
  }
  return {
    fsim: activeFsim,
    flags,
    pressure: slider("pressure").valueAsNumber,
    useManualPressure: get<HTMLInputElement>("manual-pressure").checked,
    edgeOffset: slider("labium-offset").valueAsNumber / 1000,
    turbGain: slider("breathiness").valueAsNumber,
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

/** Format port sealing diagram for any port count (top-most port to bottom-most port). */
function portDots(mask: number, portCount: number): string {
  if (portCount <= 0) return "open bore";
  let out = "";
  for (let bit = portCount - 1; bit >= 0; bit--) {
    out += (mask & (1 << bit)) === 0 ? "●" : "○";
  }
  return out;
}

/**
 * Authored traditional study for a loaded `.fsim` device:
 * - On Clare D (15 presets), plays the traditional D-major Irish air with finger cuts & 2nd-octave leap.
 * - On any other `.fsim` device (Low G whistle, C5 Organ Pipe, or user-edited `.fsim`), sweeps all
 *   declared `(preset ...)` clauses cleanly through registers!
 */
function buildDeviceStudy(geom: DeviceGeometry, catalogId: string): GestureEvent[] {
  const beat = Math.round(0.175 * RATE);
  const events: GestureEvent[] = [];
  let frame = 0;

  if (catalogId === "clare-d" && geom.presets.length >= 12) {
    const seq: [number, number, boolean, number][] = [
      [0, 1.5, false, 1.0],
      [1, 0.75, true, 1.0],
      [2, 0.75, true, 1.02],
      [4, 1.5, false, 1.0],
      [5, 0.22, true, 1.04],
      [4, 1.28, true, 1.0],
      [3, 1.0, false, 1.0],
      [2, 1.0, true, 1.0],
      [1, 1.0, true, 0.98],
      [0, 2.0, true, 0.98],
      [2, 1.0, false, 1.0],
      [4, 1.0, true, 1.02],
      [8, 1.5, false, 1.0],
      [10, 0.75, true, 1.02],
      [11, 0.75, true, 1.0],
      [10, 1.0, true, 1.0],
      [8, 1.5, false, 1.0],
      [5, 0.75, true, 1.0],
      [4, 0.75, true, 1.0],
      [3, 1.0, false, 1.0],
      [2, 1.0, true, 1.0],
      [1, 1.0, true, 1.0],
      [0, 3.0, true, 0.98],
    ];
    for (const [index, beats, slur, scale] of seq) {
      events.push({ index, frame, slur, scale });
      frame += Math.round(beats * beat);
    }
  } else {
    // Generic demo sweep across every declared `(preset ...)` in the loaded `.fsim`!
    const holdBeats = geom.presets.length <= 3 ? 5.5 : 2.2;
    for (let i = 0; i < geom.presets.length; i++) {
      events.push({ index: i, frame, slur: i > 0, scale: 1.0 });
      frame += Math.round(holdBeats * beat);
    }
  }
  events.push({ index: -1, frame });
  return events;
}

const keysEl = get("keys");
const infoDialog = get<HTMLDialogElement>("notes");
const fsimDialog = get<HTMLDialogElement>("fsim-editor");
const fsimTextarea = get<HTMLTextAreaElement>("fsim-source");
const fsimError = get("fsim-error");
const deviceSelect = selectEl("device-select");

button("about").onclick = () => infoDialog.showModal();
updateLabels();

// Populate the declarative `.fsim` catalog selector
deviceSelect.replaceChildren();
for (const entry of DEVICE_CATALOG) {
  const opt = document.createElement("option");
  opt.value = entry.id;
  opt.textContent = entry.label;
  deviceSelect.append(opt);
}

async function boot(): Promise<void> {
  const engine = await AeroacousticEngine.load();
  let activeCatalogId = DEVICE_CATALOG[0]!.id;
  let { geometry, csgSlice } = engine.configure(readConfig(), true);
  const probes = new DeviceProbes(csgSlice);
  const stage = new DeviceStage(
    get<HTMLCanvasElement>("scene"),
    get<HTMLCanvasElement>("labels"),
    geometry,
  );

  let intro = engine.demo(0);
  let capture = intro.capture;
  let previewSpec: SpectrumReadout = intro.spectrum;
  let preview = true;
  let current = 0;
  let register = geometry.presets[0]?.register ?? 1;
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
  for (const id of ["hold", "study", "reset", "edit-fsim"]) {
    button(id).disabled = false;
  }

  function updateDeviceChrome(): void {
    const lenMm = (geometry.length * 1000).toFixed(1);
    const idMm = (2 * geometry.boreRadius * 1000).toFixed(1);
    const wallMm = (geometry.wallThickness * 1000).toFixed(2);
    const deg = Math.round((geometry.wedgeAngleRad * 180) / Math.PI);
    get("title").textContent = geometry.name;
    get("device-subtitle").textContent =
      `Loaded from .fsim · ${lenMm} mm duct (${idMm} mm ID, ${wallMm} mm wall) · ${geometry.ports.length} side ports · ${deg}° flue edge`;
    get("bore-heading").textContent = `Standing pressure wave along ${lenMm} mm bore`;
    get("bore-end-label").textContent = `Open end (${lenMm} mm)`;

    const hasPorts = geometry.ports.length > 0;
    for (const id of ["orn-cut", "orn-tap", "orn-roll"]) {
      button(id).disabled = !hasPorts;
      button(id).hidden = !hasPorts;
    }

    const studyLabel =
      activeCatalogId === "clare-d" ? "Play Irish air" : `Play ${geometry.presets.length}-preset demo`;
    button("study").querySelector("span")!.textContent = sequence ? "Stop demo" : studyLabel;
  }

  function refreshSelection(): void {
    const preset = geometry.presets[current] ?? geometry.presets[0];
    if (preset) {
      get("selected-note").textContent =
        `${preset.name} · ${portDots(preset.mask, geometry.ports.length)}${preset.note ? ` · ${preset.note}` : ""}`;
    } else {
      get("selected-note").textContent = "—";
    }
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
    const studyLabel =
      activeCatalogId === "clare-d" ? "Play Irish air" : `Play ${geometry.presets.length}-preset demo`;
    button("study").querySelector("span")!.textContent = sequence ? "Stop demo" : studyLabel;
  }

  function buildRegisterButtons(): void {
    const regHost = get("register");
    const regs = Array.from(new Set(geometry.presets.map((p) => p.register))).sort((a, b) => a - b);
    if (regs.length === 0) regs.push(1);
    if (!regs.includes(register)) register = regs[0]!;
    regHost.replaceChildren();
    for (const r of regs) {
      const inReg = geometry.presets.filter((p) => p.register === r);
      const first = inReg[0]?.name ?? "";
      const last = inReg[inReg.length - 1]?.name ?? "";
      const rangeStr = first && last && first !== last ? ` (${first}–${last})` : first ? ` (${first})` : "";
      const b = document.createElement("button");
      b.dataset.reg = String(r);
      b.setAttribute("aria-pressed", String(r === register));
      b.textContent = r === 1 ? `Mode 1${rangeStr}` : `Mode ${r}${rangeStr} · Overblown`;
      b.onclick = () => {
        if (r === register) return;
        register = r;
        const firstIdx = geometry.presets.findIndex((p) => p.register === r);
        if (firstIdx >= 0) current = firstIdx;
        buildKeyboard();
        if (latch) playNote(current);
        else if (preview) reconfigure(false);
      };
      regHost.append(b);
    }
  }

  function buildKeyboard(): void {
    const list = geometry.presets
      .map((n, i) => ({ n, i }))
      .filter(({ n }) => n.register === register);
    keysEl.style.setProperty("--count", String(Math.max(1, list.length)));
    keysEl.replaceChildren();
    setPressedGroup("register", "reg", String(register));
    for (const { n, i } of list) {
      const k = document.createElement("button");
      k.dataset.note = String(i);
      if (n.note && /cross|overblown|vent/i.test(n.note)) k.classList.add("cross");
      const refStr = n.nominalHz > 0 ? `${n.nominalHz.toFixed(0)} Hz ref · ` : "";
      k.title = `${n.name} (${refStr}${n.pressurePa} Pa) · Key ${n.shortcut.toUpperCase()}`;
      k.innerHTML = `<span class="note-name">${n.name}</span><span class="dots">${portDots(n.mask, geometry.ports.length)}</span><kbd>${n.shortcut.toUpperCase()}</kbd>`;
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
    const preset = geometry.presets[current] ?? geometry.presets[0];
    const refHz = preset?.nominalHz ?? 0;
    if (spec.pitchHz > 0) {
      if (refHz > 0) {
        const cents = 1200 * Math.log2(spec.pitchHz / refHz);
        const sign = cents >= 0 ? "+" : "";
        get("pitch").textContent = `${spec.pitchHz.toFixed(1)} Hz (${sign}${cents.toFixed(0)}¢)`;
      } else {
        get("pitch").textContent = `${spec.pitchHz.toFixed(1)} Hz`;
      }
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
    current = Math.max(0, Math.min(geometry.presets.length - 1, i));
    const preset = geometry.presets[current];
    if (preset && !get<HTMLInputElement>("manual-pressure").checked) {
      slider("pressure").value = String(preset.pressurePa);
      updateLabels();
    }
    gate = true;
    sequence = false;
    preview = false;
    if (speed !== "live") setInspect("live");
    refreshSelection();
    engine.start([{ index: current, frame: 0, slur }]).catch(engine.failed);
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
    const p = geometry.presets[idx];
    if (p && p.register !== register) {
      register = p.register;
      buildKeyboard();
    } else {
      refreshSelection();
    }
  };

  function loadNewFsim(source: string, catalogId: string): void {
    const prevFsim = activeFsim;
    activeFsim = source;
    try {
      stop();
      // Load via generic WASM parser first so we validate syntax & geometry before committing UI state
      const cfg = readConfig();
      const res = engine.configure(cfg, true);
      activeCatalogId = catalogId;
      geometry = res.geometry;
      csgSlice = res.csgSlice;

      // Sync sliders to the newly loaded `.fsim` device's declared defaults
      get<HTMLInputElement>("manual-pressure").checked = false;
      slider("labium-offset").value = (geometry.edgeOffset * 1000).toFixed(3);
      if (geometry.presets[0]) {
        slider("pressure").value = String(geometry.presets[0].pressurePa);
      }
      updateLabels();
      engine.player(readConfig());

      current = 0;
      register = geometry.presets[0]?.register ?? 1;
      preview = true;
      probes.setCsgSlice(csgSlice);
      stage.replace(geometry, true);
      updateDeviceChrome();
      buildRegisterButtons();
      buildKeyboard();

      intro = engine.demo(0);
      capture = intro.capture;
      previewSpec = intro.spectrum;
      get("tip").textContent =
        `Compiled "${geometry.name}" from .fsim in generic aeroacoustic.wasm (${geometry.layout.boreNodes} duct nodes, ${geometry.ports.length} side ports).`;
    } catch (err) {
      activeFsim = prevFsim;
      throw err;
    }
  }

  function reconfigure(forceReload = false): void {
    const cfg = readConfig();
    const res = engine.configure(cfg, forceReload);
    geometry = res.geometry;
    csgSlice = res.csgSlice;
    probes.setCsgSlice(csgSlice);
    stage.replace(geometry, false);
    if (preview) {
      intro = engine.demo(current);
      capture = intro.capture;
      previewSpec = intro.spectrum;
    }
  }

  deviceSelect.onchange = () => {
    const entry = DEVICE_CATALOG.find((e) => e.id === deviceSelect.value);
    if (!entry) return;
    try {
      loadNewFsim(entry.fsim, entry.id);
    } catch (err) {
      get("tip").textContent = err instanceof Error ? err.message : "Failed to load .fsim device.";
    }
  };

  button("edit-fsim").onclick = () => {
    fsimTextarea.value = activeFsim;
    fsimError.textContent = "";
    fsimDialog.showModal();
  };

  button("apply-fsim").onclick = () => {
    fsimError.textContent = "";
    try {
      loadNewFsim(fsimTextarea.value, "custom");
      fsimDialog.close();
    } catch (err) {
      fsimError.textContent = err instanceof Error ? err.message : String(err);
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
    if (infoDialog.open || fsimDialog.open || e.ctrlKey || e.altKey || e.metaKey) return;
    if (e.key === "Escape") {
      stop();
      return;
    }
    if (
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLSelectElement ||
      e.target instanceof HTMLTextAreaElement
    ) {
      return;
    }
    const key = e.key.toLowerCase();
    if (key === "c" && gate && geometry.ports.length > 0) { engine.ornament("cut", current); return; }
    if (key === "t" && gate && geometry.ports.length > 0) { engine.ornament("tap", current); return; }
    if (key === "r" && gate && geometry.ports.length > 0) { engine.ornament("roll", current); return; }
    if (key === "1" || key === "2") {
      const targetReg = Number(key);
      const firstInReg = geometry.presets.findIndex((p) => p.register === targetReg);
      if (firstInReg >= 0) {
        register = targetReg;
        current = firstInReg;
        buildKeyboard();
      }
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
    const found = geometry.presets.findIndex((n) => n.register === register && n.shortcut === key);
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
    register = geometry.presets[0]?.register ?? 1;
    current = 0;
    buildKeyboard();
    engine.start(buildDeviceStudy(geometry, activeCatalogId)).catch(engine.failed);
  };

  button("orn-cut").onclick = () => { if (gate) engine.ornament("cut", current); };
  button("orn-tap").onclick = () => { if (gate) engine.ornament("tap", current); };
  button("orn-roll").onclick = () => { if (gate) engine.ornament("roll", current); };

  slider("pressure").oninput = () => {
    get<HTMLInputElement>("manual-pressure").checked = true;
    updateLabels();
    engine.player(readConfig());
  };
  get<HTMLInputElement>("manual-pressure").onchange = () => {
    updateLabels();
    engine.player(readConfig());
    if (preview) reconfigure(false);
  };
  for (const id of ["labium-offset", "breathiness", "vibrato"]) {
    slider(id).oninput = () => {
      updateLabels();
      const cfg = readConfig();
      if (id === "labium-offset") geometry.edgeOffset = cfg.edgeOffset;
      engine.player(cfg);
    };
    slider(id).onchange = () => {
      if (preview) {
        const cfg = readConfig();
        if (id === "labium-offset") geometry.edgeOffset = cfg.edgeOffset;
        intro = engine.demo(current);
        capture = intro.capture;
        previewSpec = intro.spectrum;
      }
    };
  }
  for (const box of optionBoxes) box.onchange = () => reconfigure(true);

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
    deviceSelect.value = DEVICE_CATALOG[0]!.id;
    for (const id of ["pressure", "labium-offset", "breathiness", "vibrato"]) {
      slider(id).value = slider(id).defaultValue;
    }
    for (const box of optionBoxes) box.checked = box.defaultChecked;
    updateLabels();
    loadNewFsim(DEVICE_CATALOG[0]!.fsim, DEVICE_CATALOG[0]!.id);
    engine.reset();
    setInspect("live");
    stage.setView("body");
    setPressedGroup("views", "view", "body");
  };

  button("save").onclick = () => {
    const slug = geometry.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(engine.history.wav());
    link.download = `FrankenSim-${slug || "aeroacoustic-device"}.wav`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  updateDeviceChrome();
  buildRegisterButtons();
  buildKeyboard();
  requestAnimationFrame(renderLoop);
}

boot().catch((err) => {
  get("loading").textContent = err instanceof Error ? err.message : "Failed to initialize engine.";
});
