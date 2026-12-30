// A playable drum kit drawn like a real one. Every piece is the fs-vkplate solver running in its
// own Worker; touching a head or a cymbal strikes it at that point, and the piece is painted with
// its own computed velocity field, so the wave you see spreading is the one you hear.

import { claimPlayback, registerPlayer } from "../audio";
import { el } from "../util";
import { createLiveAudioContext, LIVE_BASE_URL, LIVE_SAMPLE_RATE } from "./liveAudio";
import { createLiveMix, KitLane, type GasSourceOptions, type KitBurst, type KitField, type KitMaterialOptions, type KitReady, type LiveMix } from "./mix";
import { HIHAT_CLOSED_FORCE_N, HIHAT_TRANSITION_SECONDS } from "./hiHat";
import { LiveMidiInput, type MidiInputState } from "./midiInput";
import { LiveKitMidi, type LiveKitPieceId as PieceId } from "./kitMidi";
import { KIT_MONITOR } from "./kitMonitor";
import { detailChoice, KIT_GRIDS } from "./detail";

/** Slow-motion factor for the replay of each stroke's first milliseconds. */
const SLOW = 60;
const KIT_AHEAD_FRAMES = 1024;

interface PieceDef {
  id: PieceId;
  name: string;
  key: string;
  /** Default stick or beater speed, m/s. */
  speed: number;
  kind: "drum" | "kick" | "cymbal" | "hat";
  /** Finish of a drum shell, or bronze tone of a cymbal. */
  finish?: string;
  /**
   * How much of one stroke the Worker times for the speed it reports (default 112 ms). The snare's wires
   * touch the head from ~85 ms after a stroke, and its steps then cost ~1.6x as much: over 450 ms the
   * timing reads within ~5 % of its speed with a stroke every 0.56 s.
   */
  benchMs?: number;
}

/** A piece timed below this many times real time only just keeps up with its strokes. */
const KEEPS_UP = 1.3;

const SNARE: PieceDef = { id: "snare", name: "Snare", key: "S", speed: 4.5, kind: "drum", finish: "#c9cdd3", benchMs: 450 };
const PIECES: PieceDef[] = [
  { id: "kick", name: "Kick", key: "B", speed: 3.0, kind: "kick", finish: "#5c1d1a" },
  SNARE,
  { id: "tom-12", name: "Rack tom", key: "T", speed: 3.5, kind: "drum", finish: "#5c1d1a" },
  { id: "tom-14", name: "Floor tom", key: "F", speed: 3.5, kind: "drum", finish: "#5c1d1a" },
  { id: "hihat", name: "Hi-hat", key: "H", speed: 2.5, kind: "hat" },
  { id: "crash", name: "Crash", key: "C", speed: 6.0, kind: "cymbal" },
  { id: "ride", name: "Ride", key: "R", speed: 2.5, kind: "cymbal" },
];
// One visible snare, two independent pressure histories and monitor faders.
const VOICES: PieceDef[] = [...PIECES, { ...SNARE, id: "snare-off", name: "Snare, wires off" }];
const voiceName = (p: PieceDef): string =>
  p.id === "snare" ? "snare with wires on" : p.id === "snare-off" ? "snare with wires off" : p.name.toLowerCase();

/** Where each piece sits, in a 1000-wide design space: centre, radii (perspective ellipse), draw order. */
interface Spot { cx: number; cy: number; rx: number; ry: number; z: number }
const WIDE: Record<string, Spot> = {
  kick: { cx: 500, cy: 470, rx: 165, ry: 165, z: 0 },
  "tom-12": { cx: 430, cy: 268, rx: 92, ry: 54, z: 1 },
  "tom-14": { cx: 712, cy: 432, rx: 122, ry: 70, z: 2 },
  snare: { cx: 300, cy: 440, rx: 112, ry: 64, z: 3 },
  hat: { cx: 132, cy: 312, rx: 122, ry: 38, z: 4 },
  crash: { cx: 245, cy: 128, rx: 158, ry: 50, z: 5 },
  ride: { cx: 772, cy: 190, rx: 176, ry: 56, z: 6 },
};
const TALL: Record<string, Spot> = {
  kick: { cx: 500, cy: 900, rx: 210, ry: 210, z: 0 },
  "tom-12": { cx: 500, cy: 470, rx: 150, ry: 88, z: 1 },
  "tom-14": { cx: 760, cy: 700, rx: 190, ry: 110, z: 2 },
  snare: { cx: 245, cy: 700, rx: 185, ry: 106, z: 3 },
  hat: { cx: 210, cy: 410, rx: 190, ry: 62, z: 4 },
  crash: { cx: 280, cy: 170, rx: 250, ry: 80, z: 5 },
  ride: { cx: 735, cy: 290, rx: 245, ry: 80, z: 6 },
};

interface Live {
  def: PieceDef;
  lane: KitLane | null;
  ready: KitReady | null;
  /** grid cell of every surface node, and the image the field is painted into */
  cells: Int32Array | null;
  m: number;
  img: ImageData | null;
  off: HTMLCanvasElement | null;
  field: KitField | null;
  vref: number;
  kinetic: number;
  kpeak: number;
  force: number;
  lastStrike: { x: number; y: number; at: number } | null;
  /** a stroke's first milliseconds, replayed SLOW times slower from `at` */
  replay: { b: KitBurst; at: number; n: number } | null;
  /** why the piece's engine stopped after it was ready (it has left the mix), or null */
  failure: string | null;
}

export function mountLiveKit(root: HTMLElement): void {
  const canvas = el("canvas", { class: "kit-canvas", "aria-label": "A drum kit: press a head or a cymbal to strike it there" });
  const start = el("button", { class: "btn primary kit-start", type: "button" }, "▶ Start the kit");
  const stopButton = el("button", { class: "btn sm", type: "button", disabled: "" }, "Stop kit");
  const replay = el("button", { class: "btn sm kit-replay", type: "button", disabled: "" }, "Replay last hit");
  const pending = el("p", { class: "small", role: "status", hidden: "" });
  const setup = el("p", { class: "small muted", role: "status" }, "Seven pieces. Try the snare with the wires on, then off.");
  const overlay = el("div", { class: "kit-overlay" }, start, setup);
  let presetOnly = false;
  const slowLabel = el("div", { class: "kit-slow", hidden: "" }, `first ${(32 * 0.25).toFixed(0)} ms after the stroke, ${SLOW}× slower`);
  const stage = el("div", { class: "kit-stage" }, canvas, overlay, slowLabel);
  const hud = el("div", { class: "kit-hud", role: "status" });
  type Snare = "snare" | "snare-off";
  let selectedSnare: Snare = "snare", shownSnare: Snare = "snare";
  const voiceFor = (id: PieceId): PieceId => id === "snare" ? selectedSnare : id;
  const snareMode = el("div", { class: "seg", role: "group", "aria-label": "Snare wires for the next strike" });
  for (const [id, label] of [["snare", "Wires on"], ["snare-off", "Wires off"]] as const) {
    const button = el("button", { type: "button", "aria-pressed": String(id === selectedSnare) }, label);
    button.addEventListener("click", () => {
      selectedSnare = id;
      for (const b of snareMode.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b === button));
    });
    snareMode.append(button);
  }
  const hatMode = el("div", { class: "seg", role: "group", "aria-label": "Hi-hat pedal" });
  let hatForceN = HIHAT_CLOSED_FORCE_N;
  const hatForce = el("input", { type: "range", min: "0", max: String(HIHAT_CLOSED_FORCE_N), step: "1",
    value: String(hatForceN), "aria-label": "Hi-hat pedal force in newtons" }) as HTMLInputElement;
  const hatForceLabel = el("output", { class: "num small" }, `${hatForceN} N`);
  hatForce.addEventListener("input", () => setHatForce(Number(hatForce.value)));
  for (const [force, label] of [[HIHAT_CLOSED_FORCE_N, "P · Pedal down"], [0, "O · Pedal up"]] as const) {
    const b = el("button", { type: "button", "aria-pressed": String(force === hatForceN), "data-force": String(force) }, label);
    b.addEventListener("click", () => setHatForce(force));
    hatMode.append(b);
  }
  const dyn = el("input", { type: "range", min: "0.4", max: "1.6", step: "0.05", value: "1", "aria-label": "Stroke strength" }) as HTMLInputElement;
  const dynLabel = el("span", { class: "num small" }, "mf");
  dyn.addEventListener("input", () => { dynLabel.textContent = dynName(Number(dyn.value)); });
  const buttons = el("div", { class: "kit-keys" });
  const output = el("select", { "aria-label": "Kit playback scale" },
    el("option", { value: "monitor" }, "Listening mix"),
    el("option", { value: "headroom" }, "Listening mix · −3 dB"),
    el("option", { value: "pressure" }, "Common pressure · 200 Pa"));
  const detail = detailChoice("Detail of the drum kit", () => {
    // the pieces are built again on the other grids; a stopped kit takes them at its next start
    if (!running && !start.disabled) return;
    stop();
    void begin(presetOnly);
  });
  const controls = el("div", { class: "kit-controls" }, detail.element, stopButton, replay, pending,
    el("label", {}, el("span", { class: "small muted" }, "Playback "), output),
    el("label", { class: "kit-dyn" }, el("span", { class: "small muted" }, "Stroke"), dyn, dynLabel),
    snareMode,
    hatMode, el("label", { class: "kit-dyn" }, el("span", { class: "small muted" }, "Pedal force"), hatForce, hatForceLabel));
  const midiSupported = typeof navigator.requestMIDIAccess === "function";
  const midiButton = el("button", { type: "button", class: "btn sm", disabled: "" }, "Connect MIDI");
  const midiDevice = el("select", { disabled: "", "aria-label": "Drum MIDI input" },
    el("option", { value: "" }, "No MIDI input connected"));
  const midiChannel = el("select", { "aria-label": "Drum MIDI channel" }, el("option", { value: "all" }, "All channels"));
  for (let channel = 0; channel < 16; channel++) {
    midiChannel.append(el("option", { value: String(channel) }, `Channel ${channel + 1}${channel === 9 ? " · drums" : ""}`));
  }
  midiChannel.value = "9";
  const midiStatus = el("p", { class: "small muted", role: "status" }, midiSupported
    ? "Start the kit, then connect a MIDI drum controller."
    : "This browser does not expose Web MIDI. The on-screen controls remain available.");
  const midiPanel = el("details", { class: "kit-atmosphere" }, el("summary", {}, "MIDI drum controller"),
    el("div", { class: "kit-atmosphere-grid" },
      el("label", {}, el("span", {}, "Input"), midiDevice),
      el("label", {}, el("span", {}, "Channel"), midiChannel)), midiButton, midiStatus,
    el("p", { class: "small muted" }, "Snare pads follow the wire buttons. Timbale notes 65 and 66 always strike the wires-off snare."),
    el("p", { class: "small muted", "data-pedal": "" }, "Pad velocity sets the physical stick speed. CC4 controls the hi-hat pedal: 0 releases it, 127 presses it to 80 N. Once CC4 arrives, closed/open note numbers preserve that pedal position. Without CC4, notes 42 and 46 request closed/open targets; note 44 only presses the pedal. Live input starts the 120 ms motion when the message arrives, without the preparation possible for a known score."));
  const numberInput = (value: number, min: number, max: number): HTMLInputElement =>
    el("input", { type: "number", value: String(value), min: String(min), max: String(max), step: "any", required: "" });
  const temperature = numberInput(20, 0, 50);
  const pressure = numberInput(101.325, 10, 200);
  const humidity = numberInput(0, 0, 100);
  const medium = el("select", {}, el("option", { value: "air" }, "Air"),
    el("option", { value: "mixture" }, "Custom gas mixture"),
    el("option", { value: "sources" }, "Import gas material sources"));
  const basis = el("select", {}, el("option", { value: "mole" }, "Mole percentages"),
    el("option", { value: "mass" }, "Mass percentages"));
  const components = ([
    ["N2", "Nitrogen", 70], ["O2", "Oxygen", 20], ["Ar", "Argon", 0],
    ["CO2", "Carbon dioxide", 10], ["H2O", "Water vapor", 0],
  ] as const).map(([symbol, name, value]) => ({ symbol, name, input: numberInput(value, 0, 100) }));
  const labelled = (name: string, input: HTMLElement): HTMLElement => el("label", {}, el("span", {}, name), input);
  const mixtureFields = el("div", { class: "kit-atmosphere-grid", hidden: "" },
    labelled("Composition basis", basis), ...components.map(c => labelled(`${c.name} · %`, c.input)));
  const sourceRecord = el("textarea", { rows: "3", placeholder: "thermochemical 300 100000 mole 1 species-id 1" });
  const sourceWater = el("input", { type: "text", placeholder: "Canonical water species ID, or none" });
  const sourcePhase = el("select", {}, el("option", { value: "" }, "Choose phase assumption"),
    el("option", { value: "frozen" }, "Frozen gas composition"),
    el("option", { value: "liquid-water" }, "Require unsaturated water vapor"));
  const gasRows: { species: HTMLInputElement; nasa9: HTMLInputElement; transport: HTMLInputElement }[] = [];
  const gasRowsElement = el("div", {});
  const addGas = el("button", { type: "button", class: "btn sm" }, "Add another gas source");
  const addGasRow = (): void => {
    if (gasRows.length >= 128) return;
    const row = { species: el("input", { type: "file" }), nasa9: el("input", { type: "file" }),
      transport: el("input", { type: "file" }) };
    gasRows.push(row);
    gasRowsElement.append(el("fieldset", {}, el("legend", {}, `Gas source ${gasRows.length}`),
      el("div", { class: "kit-atmosphere-grid" }, labelled("Species identity and molar mass", row.species),
        labelled("NASA-9 thermodynamic model", row.nasa9), labelled("Transport material card", row.transport))));
    addGas.disabled = gasRows.length >= 128;
  };
  addGas.addEventListener("click", addGasRow);
  addGasRow();
  const sourceFields = el("div", { hidden: "" },
    labelled("Temperature (K), pressure (Pa) and composition record", sourceRecord),
    el("div", { class: "kit-atmosphere-grid" }, labelled("Water identity", sourceWater), labelled("Phase assumption", sourcePhase)),
    gasRowsElement, addGas,
    el("p", { class: "small muted" }, "Pair each species with its thermodynamic model and transport card. The record selects species by their exact source IDs. Data determines the admitted temperature and pressure range. Sources change the cavity, air loading and microphone together; composition stays fixed during playback."));
  const atmosphereStatus = el("p", { class: "small muted", role: "status" },
    "One atmosphere supplies every piece's cavity, air loading and microphone. Applying changes restarts the kit from rest.");
  const applyAtmosphere = el("button", { class: "btn sm", type: "submit" }, "Apply atmosphere");
  const atmosphereForm = el("form", {},
    el("div", { class: "kit-atmosphere-grid" }, labelled("Gas", medium), labelled("Temperature · °C", temperature),
      labelled("Pressure · kPa", pressure), labelled("Relative humidity in air · %", humidity)),
    mixtureFields, sourceFields, el("p", { class: "small muted" }, "Mixture percentages must total 100. Water vapor is a mixture component; relative humidity applies to air."),
    applyAtmosphere, atmosphereStatus);
  const atmosphere = el("details", { class: "kit-atmosphere" }, el("summary", {}, "Atmosphere"), atmosphereForm);
  const updateMedium = (): void => {
    const isMixture = medium.value === "mixture";
    const isSources = medium.value === "sources";
    humidity.disabled = medium.value !== "air";
    temperature.disabled = isSources;
    pressure.disabled = isSources;
    mixtureFields.hidden = !isMixture;
    sourceFields.hidden = !isSources;
    basis.disabled = !isMixture;
    for (const component of components) component.input.disabled = !isMixture;
  };
  medium.addEventListener("change", updateMedium);
  updateMedium();

  function readAtmosphere(): { record: string; label: string; load?: () => Promise<GasSourceOptions> } {
    if (!atmosphereForm.reportValidity()) throw new Error("Enter temperature, pressure and composition within the shown ranges.");
    if (medium.value === "sources") {
      const record = sourceRecord.value.trim();
      const water = sourceWater.value.trim(), phase = sourcePhase.value;
      if (!/^thermochemical\s/.test(record) || new TextEncoder().encode(record).length > 8192
          || !water || (phase !== "frozen" && phase !== "liquid-water")
          || (phase === "liquid-water" && water === "none")) {
        throw new Error("Declare a thermochemical record, water ID (or none), and a compatible phase assumption.");
      }
      const selected = gasRows.map(row => [row.species.files?.[0], row.nasa9.files?.[0], row.transport.files?.[0]])
        .filter(row => row.some(Boolean));
      let total = 0;
      if (!selected.length) throw new Error("Select at least one complete gas source triple.");
      const files = selected.map(row => row.map(file => {
        if (!file || !file.size || file.size > 16 * 1024 * 1024) {
          throw new Error("Each gas needs species, thermodynamic and transport files of 1 byte to 16 MiB.");
        }
        total += file.size;
        if (total > 64 * 1024 * 1024) throw new Error("Gas source files exceed 64 MiB in total.");
        return file;
      }));
      return { record, label: `Imported atmosphere · ${files.length} gas source${files.length === 1 ? "" : "s"}`,
        load: async () => ({ phase, waterSpecies: water === "none" ? null : water,
          components: await Promise.all(files.map(async row => {
            const bytes = await Promise.all(row.map(async file => new Uint8Array(await file.arrayBuffer())));
            return { speciesPack: bytes[0]!, nasa9Pack: bytes[1]!, transportPack: bytes[2]! };
          })) }) };
    }
    const t = temperature.valueAsNumber + 273.15, p = pressure.valueAsNumber * 1000;
    if (!Number.isFinite(t) || !Number.isFinite(p)) throw new Error("Temperature and pressure must be finite.");
    if (medium.value === "air") {
      const rh = humidity.valueAsNumber / 100;
      if (!Number.isFinite(rh)) throw new Error("Relative humidity must be finite.");
      return { record: `${t} ${p} ${rh}`, label: `Air · ${temperature.value} °C · ${pressure.value} kPa · ${humidity.value}% RH` };
    }
    const selected = components.filter(c => c.input.valueAsNumber > 0);
    const total = components.reduce((sum, c) => sum + c.input.valueAsNumber, 0);
    if (!Number.isFinite(total) || Math.abs(total - 100) > 1e-6) throw new Error("Gas mixture percentages must total 100.");
    const fields = selected.flatMap(c => [c.symbol, String(c.input.valueAsNumber / 100)]);
    return { record: `mixture ${t} ${p} ${basis.value} ${selected.length} ${fields.join(" ")}`,
      label: `${selected.map(c => `${c.name} ${c.input.value}%`).join(" · ")} (${basis.value}) · ${temperature.value} °C · ${pressure.value} kPa` };
  }
  const materialMode = el("select", {}, el("option", { value: "preset" }, "Standard kit materials"),
    el("option", { value: "import" }, "Import material cards"));
  const surfaceFile = el("input", { type: "file", required: "" });
  const secondaryFile = el("input", { type: "file" });
  const strikerFile = el("input", { type: "file", required: "" });
  const solidTemperature = numberInput(293.15, 0.01, 10000);
  const temperatureAxis = el("input", { type: "text", value: "T", required: "" });
  const primaryEnvironment = el("input", { type: "text", maxlength: "4096", placeholder: "axis=value axis=value" });
  const secondaryEnvironment = el("input", { type: "text", maxlength: "4096", placeholder: "axis=value axis=value" });
  const strikerEnvironment = el("input", { type: "text", maxlength: "4096", placeholder: "axis=value axis=value" });
  const strikerVolume = numberInput(9.054, 1e-6, 1e6);
  const tipRadius = numberInput(6, 1e-6, 1000);
  const impactLoss = numberInput(0.05, 0, 1000);
  const lossMode = el("select", {}, el("option", { value: "preset" }, "Preset decay times (drum heads refuse)"),
    el("option", { value: "material" }, "Surface material viscosity"),
    el("option", { value: "film-curve" }, "Sourced head-film loss curve"),
    el("option", { value: "stated-unknown" }, "Head film loss: stated unknown, entered as 0"));
  const lossFrequencyAxis = el("input", { type: "text", value: "f", required: "" });
  const lossFrequency = numberInput(1000, 1e-9, 1e9);
  const primaryLossAngle = numberInput(0, -180, 180);
  const secondaryLossAngle = numberInput(0, -180, 180);
  const lossFields = el("fieldset", { disabled: "", hidden: "" },
    el("div", { class: "kit-atmosphere-grid" },
      labelled("Frequency coordinate in cards", lossFrequencyAxis), labelled("Source query frequency · Hz", lossFrequency),
      labelled("Primary viscosity orientation · °", primaryLossAngle), labelled("Secondary viscosity orientation · °", secondaryLossAngle)),
    el("p", { class: "small muted" }, "Both surface cards must supply the six plane_stress_viscosity tensor coefficients in Pa·s. The Kelvin–Voigt law replaces preset structural decay. Its source frequency band must cover zero through half the internal simulation sample rate; insufficient source coverage is refused. The orientations rotate each material's viscosity axes within the surface."));
  const filmFrequencyAxis = el("input", { type: "text", value: "f", required: "" });
  const filmFields = el("fieldset", { disabled: "", hidden: "" },
    el("div", { class: "kit-atmosphere-grid" }, labelled("Frequency coordinate in head cards", filmFrequencyAxis)),
    el("p", { class: "small muted" }, "Each head card must supply a loss_tangent_tensile curve over its own frequency band at its declared solid conditions. The drum model uses that curve across the band; no single query frequency is selected. Edge loss remains a stated unknown entered as 0. This selection applies to drum heads; cymbals and the hi-hat retain their existing native loss."));
  lossMode.addEventListener("change", () => {
    lossFields.hidden = lossFields.disabled = lossMode.value !== "material";
    filmFields.hidden = filmFields.disabled = lossMode.value !== "film-curve";
  });
  const materialFields = el("fieldset", { disabled: "", hidden: "" },
    el("div", { class: "kit-atmosphere-grid" },
      labelled("Primary surface card", surfaceFile), labelled("Secondary surface card · optional", secondaryFile),
      labelled("Striker card", strikerFile), labelled("Solid temperature · K", solidTemperature),
      labelled("Temperature coordinate in cards", temperatureAxis), labelled("Effective striker volume · cm³", strikerVolume),
      labelled("Primary held conditions · optional", primaryEnvironment),
      labelled("Secondary held conditions · optional", secondaryEnvironment),
      labelled("Striker held conditions · optional", strikerEnvironment),
      labelled("Spherical tip radius · mm", tipRadius), labelled("Impact loss · s/m", impactLoss),
      labelled("Structural decay", lossMode)), lossFields, filmFields,
    el("p", { class: "small muted" }, "Import FrankenSim material-card pack files. Cards must supply density, Young's modulus and Poisson ratio at the declared solid temperature, with a typed absolute-temperature coordinate in kelvin when that coordinate is constrained. Primary applies to batter heads and upper cymbals; secondary applies to resonant heads and lower hi-hats, and defaults to primary."),
    el("p", { class: "small muted" }, "Held conditions use the exact axis names and SI values in each card: for example, pressure=101325 moisture=0.08 only when those names and quantity meanings are declared by that card. Enter at most eight axis=value pairs per material. Each material keeps its own conditions, even when both surfaces use the same card. These conditions affect mass, stiffness, contact and selected loss together; gas pressure, humidity and composition remain independently declared above. A moisture fraction is not automatically relative humidity."),
    el("p", { class: "small muted" }, "The imported striker replaces every preset beater, including the kick. Its material and effective volume set its mass; both contact materials and tip radius set elastic contact stiffness. Structural decay uses the selection above. Supports, muffling, wire contacts and hi-hat rim friction retain their separate assumptions."),
    el("p", { class: "small muted" }, "Drum heads built from imported cards never fall back to the preset decay times, which were fitted to recordings. Select a sourced surface viscosity, a sourced head-film curve, or declare head film loss a stated unknown. The unknown declaration enters film and edge loss as 0 and omits the measured high-mode excess loss, so decay times above the first two modes are upper bounds. A head-film curve applies only to drum heads; cymbals and the hi-hat retain their existing native loss."));
  const materialStatus = el("p", { class: "small muted", role: "status" },
    "Material changes rebuild the kit from rest. Geometry and tuning remain the declared presets.");
  const materialForm = el("form", {}, labelled("Solid materials", materialMode), materialFields,
    el("button", { class: "btn sm", type: "submit" }, "Apply materials"), materialStatus);
  const materialsPanel = el("details", { class: "kit-atmosphere" }, el("summary", {}, "Solid and striker materials"), materialForm);
  materialMode.addEventListener("change", () => {
    materialFields.hidden = materialFields.disabled = materialMode.value !== "import";
  });

  // Read File objects and physical inputs synchronously. Bytes can load later
  // without a control edited during startup changing only some of the pieces.
  function captureMaterials(): { label: string; load: () => Promise<KitMaterialOptions | undefined> } {
    if (materialMode.value === "preset") return { label: "Standard kit materials", load: async () => undefined };
    if (!materialForm.reportValidity()) throw new Error("Select primary and striker cards and complete their physical inputs.");
    const primary = surfaceFile.files?.[0], secondary = secondaryFile.files?.[0], striker = strikerFile.files?.[0];
    if (!primary || !striker) throw new Error("Both a primary surface card and a striker card are required.");
    if (primary.size + (secondary?.size ?? 0) + striker.size > 16 * 1024 * 1024) {
      throw new Error("The material-card files must total at most 16 MiB.");
    }
    for (const file of [primary, secondary, striker]) {
      if (file && file.size === 0) throw new Error("Each material-card file must contain data.");
    }
    const state = { temperatureAxis: temperatureAxis.value.trim(), temperatureK: solidTemperature.valueAsNumber,
      strikerVolumeM3: strikerVolume.valueAsNumber * 1e-6, strikerTipRadiusM: tipRadius.valueAsNumber * 1e-3,
      impactLossSM: impactLoss.valueAsNumber };
    const conditions = { primary: primaryEnvironment.value.trim(), secondary: secondaryEnvironment.value.trim(),
      striker: strikerEnvironment.value.trim() };
    const heldEnvironment = Object.values(conditions).some(value => value.length > 0) ? conditions : undefined;
    if (!state.temperatureAxis || !Object.values(state).every(value => typeof value === "string" || Number.isFinite(value))) {
      throw new Error("Material state and striker geometry must be finite, with a named temperature coordinate.");
    }
    const bendingLoss: KitMaterialOptions["bendingLoss"] = lossMode.value === "material" ? {
      model: "kelvin-voigt-plane-stress", frequencyAxis: lossFrequencyAxis.value.trim(), frequencyHz: lossFrequency.valueAsNumber,
      primaryAngleRad: primaryLossAngle.valueAsNumber * Math.PI / 180,
      secondaryAngleRad: secondaryLossAngle.valueAsNumber * Math.PI / 180,
    } : undefined;
    if (bendingLoss && (!bendingLoss.frequencyAxis || bendingLoss.frequencyHz <= 0
      || ![bendingLoss.frequencyHz, bendingLoss.primaryAngleRad, bendingLoss.secondaryAngleRad].every(Number.isFinite))) {
      throw new Error("Material loss needs a named frequency coordinate, positive finite frequency and finite orientations.");
    }
    const filmLoss: KitMaterialOptions["filmLoss"] = lossMode.value === "film-curve"
      ? { model: "generalized-maxwell", frequencyAxis: filmFrequencyAxis.value.trim() }
      : lossMode.value === "stated-unknown" ? "stated-unknown" : undefined;
    if (typeof filmLoss === "object" && !filmLoss.frequencyAxis) {
      throw new Error("The head-film curve needs the frequency coordinate named in the head cards.");
    }
    const lossLabel = bendingLoss ? "sourced bending loss" : typeof filmLoss === "object"
      ? "sourced head-film loss curve" : filmLoss === "stated-unknown" ? "head film loss stated unknown (0)" : "preset decay";
    return { label: `${primary.name}${secondary ? ` / ${secondary.name}` : ""} · striker ${striker.name} · ${state.temperatureK} K · ${lossLabel}`,
      load: async () => {
        const [surfacePack, secondaryPack, strikerPack] = await Promise.all([
          primary.arrayBuffer(), secondary?.arrayBuffer(), striker.arrayBuffer(),
        ]);
        return { ...state, ...(heldEnvironment ? { heldEnvironment } : {}),
          ...(bendingLoss ? { bendingLoss } : {}), ...(filmLoss ? { filmLoss } : {}), surfacePack: new Uint8Array(surfacePack),
          ...(secondaryPack ? { secondaryPack: new Uint8Array(secondaryPack) } : {}), strikerPack: new Uint8Array(strikerPack) };
      } };
  }
  const evidence = el("details", { class: "evidence" }, el("summary", {}, "What is computed"),
    el("p", { class: "small" }, "Replay lets you hear up to half a second of the last piece you struck, including any ringing left in it. It plays the computed samples at their original speed, even when the live mix has gaps. A new stroke brings back the live mix."),
    el("p", { class: "small" }, "Choose Wires on or Wires off, then press S or tap the snare. Each setting has its own simulated drum and can keep ringing while you play the other. The surface shows the last one struck. The buttons do not move wires on a vibrating drum."),
    el("p", { class: "small" }, "Each piece runs a finite-difference simulation. It includes tensioned Mylar heads and the air between them, von Kármán shells for the bronze cymbals, Hertz stick contacts, a felt beater, snare wires and dry friction between the hi-hat rims. The live grids lose detail above a few kHz. Full and Light try the same grids on every device. Light uses fewer points, so it needs less computing time. A piece that goes quiet rests until you play it again."),
    el("p", { class: "small", "data-pedal": "" }, "Press H or touch the hi-hat to strike it. O releases the pedal; P presses it. The force slider moves the same pull rod between 0 and 80 N over 120 ms, preserving both cymbals' motion. Closing a ringing hat brings its rims into contact; pedal-only actions add no stick strike. The starting force is settled before playback."),
    el("p", { class: "small muted" }, "The colours show computed transverse surface velocity (warm up, cool down) about 20 ms ahead of the sound. Energy is the kinetic energy of the piece. Force is the peak stick force of the last stroke."),
    el("p", { class: "small muted" }, "Choose playback before starting. Listening mix uses a fixed fader per channel and the available grid calibrations to keep quiet parts audible. Overlapping hits can exceed full scale. The −3 dB option gives the whole mix more headroom. Common pressure maps 200 Pa to full scale on every channel and grid. All three play the same simulated microphone pressures."));
  root.replaceChildren(el("div", { class: "panel kit-live" }, stage, el("div", { class: "kit-bar" }, controls, buttons), midiPanel, atmosphere, materialsPanel, hud, evidence));
  root.style.minHeight = "0";

  // Inspect only the JS interface at the same versioned URL as the
  // workers. No WebAssembly, file imports or worker startup for this check.
  async function hasOnlyPresets(): Promise<boolean> {
    const binding = new URL(`${LIVE_BASE_URL}/kit/engine.js`, document.baseURI);
    const { KitPiece } = await import(/* @vite-ignore */ binding.href);
    return typeof KitPiece.withGas !== "function" && typeof KitPiece.prototype.prepareHiHatPedal !== "function";
  }

  // The original engine has a closed pair, with no pedal or selectable air.
  // Keep the decision with the player. No refused physical input is retried
  // with a different constructor, even if the controls look like the defaults.
  function offerPresets(pressed: boolean): void {
    presetOnly = true;
    stop();
    setup.textContent = "This engine has a closed hi-hat and built-in air and materials. Custom settings won’t apply.";
    hatMode.replaceWith(el("span", { class: "small muted" }, "Fixed kit · closed hi-hat · built-in air and materials"));
    hatForce.parentElement!.style.display = "none";
    atmosphere.hidden = materialsPanel.hidden = true;
    midiPanel.querySelector("[data-pedal]")!.textContent = "Note 42 strikes the closed hi-hat. This kit ignores open and foot notes (46 and 44) and pedal messages (CC4).";
    evidence.querySelector("[data-pedal]")!.textContent = "Press H or touch the hi-hat to strike the closed pair. This engine has no moving pedal.";
    if (pressed) start.focus({ preventScroll: true });
  }

  const g = canvas.getContext("2d")!;
  const lives = new Map<PieceId, Live>();
  for (const def of VOICES) lives.set(def.id, { def, lane: null, ready: null, cells: null, m: 0, img: null, off: null, field: null, vref: 1e-3, kinetic: 0, kpeak: 0, force: 0, lastStrike: null, replay: null, failure: null });
  for (const def of PIECES) {
    const b = el("button", { type: "button", class: "kit-key" }, el("kbd", {}, def.key), def.name);
    b.addEventListener("click", () => hitCentre(def.id));
    buttons.append(b);
  }

  let ctx: AudioContext | null = null;
  let mix: LiveMix | null = null;
  let outputTrim: GainNode | null = null;
  let liveGate: GainNode | null = null;
  let takeId = 0, takePiece: PieceId | null = null;
  let take: AudioBuffer | null = null, playing: AudioBufferSourceNode | null = null;
  function clearTake(): void {
    playing?.stop();
    playing = null;
    take = null;
    takePiece = null;
    if (liveGate) liveGate.gain.value = 1;
    replay.disabled = true;
    replay.textContent = "Replay last hit";
  }
  replay.addEventListener("click", () => {
    if (!ctx || !liveGate || !take || playing) return;
    const source = ctx.createBufferSource();
    source.buffer = take;
    source.connect(outputTrim ?? ctx.destination);
    source.onended = () => {
      source.disconnect();
      if (source !== playing) return;
      playing = null;
      if (liveGate) liveGate.gain.value = 1;
      replay.disabled = false;
    };
    playing = source;
    replay.disabled = true;
    liveGate.gain.value = 0;
    source.start();
  });
  let running = false;
  let W = 0, H = 0, S = 1, layout = WIDE, ox = 0, oy = 0;
  let paintStatic = true;
  const base = document.createElement("canvas");
  let raf = 0;
  let visible = true; // the canvas is on screen (an IntersectionObserver below keeps this)

  const midiKit = new LiveKitMidi({
    strike: (pad, u, v, factor, frame) => {
      if (!running) return;
      const piece = voiceFor(pad);
      const live = lives.get(piece);
      if (!live?.ready || !live.lane) return;
      hitAt(piece, u * live.ready.radius, v * live.ready.radius, live.def.speed * factor, frame);
    },
    pedal: (forceN, transitionSeconds, frame) => setHatForce(forceN, frame, transitionSeconds),
    unsupported: (note) => { midiStatus.textContent = `MIDI note ${note} has no matching piece in this seven-piece kit.`; },
  });
  let midiState: MidiInputState["status"] = "disconnected";
  function paintMidi(state: MidiInputState): void {
    midiState = state.status;
    const active = state.status === "connected" || state.status === "waiting";
    midiButton.textContent = state.status === "connecting" ? "Cancel MIDI" : active ? "Disconnect MIDI" : "Connect MIDI";
    midiButton.disabled = !midiSupported || !running;
    midiDevice.replaceChildren(...state.inputs.map(input => el("option", { value: input.id }, input.name)));
    if (state.selectedId && !state.inputs.some(input => input.id === state.selectedId)) {
      midiDevice.append(el("option", { value: state.selectedId }, "Selected input disconnected"));
    } else if (state.inputs.length === 0) midiDevice.append(el("option", { value: "" }, "No MIDI input connected"));
    midiDevice.value = state.selectedId ?? "";
    midiDevice.disabled = !active || state.inputs.length === 0;
    midiStatus.textContent = !midiSupported ? "This browser does not expose Web MIDI. The on-screen controls remain available."
      : !running && state.status === "disconnected" ? "Start the kit, then connect a MIDI drum controller." : state.message;
  }
  const midiInput = new LiveMidiInput({
    onMessage: (message) => {
      if (!root.isConnected) { midiInput.disconnect(); return; }
      if (!running || !ctx || ctx.state !== "running") return;
      if (presetOnly && ((message.kind === "noteon" && (message.key === 44 || message.key === 46))
        || (message.kind === "cc" && message.controller === 4))) return;
      // Every action from this message uses one frame, beyond the normal render
      // horizon by two audio quanta. A pedal and its strike cannot acquire
      // different implicit "now" frames in separate worker messages.
      const frame = Math.ceil(ctx.currentTime * ctx.sampleRate) + KIT_AHEAD_FRAMES + 256;
      midiKit.receive(message, frame);
    },
    onReset: () => midiKit.reset(),
    onState: paintMidi,
  });
  midiButton.addEventListener("click", () => {
    if (!running) return;
    if (midiState === "connected" || midiState === "waiting" || midiState === "connecting") midiInput.disconnect();
    else void midiInput.connect();
  });
  midiDevice.addEventListener("change", () => midiInput.select(midiDevice.value));
  midiChannel.addEventListener("change", () => midiKit.setChannel(midiChannel.value === "all" ? null : Number(midiChannel.value)));

  const spotOf = (id: PieceId): Spot => layout[id.startsWith("hihat") ? "hat" : id]!;
  const px = (s: Spot): { cx: number; cy: number; rx: number; ry: number } => ({ cx: ox + s.cx * S, cy: oy + s.cy * S, rx: s.rx * S, ry: s.ry * S });

  function resize(): void {
    const r = canvas.getBoundingClientRect();
    const d = Math.min(2, window.devicePixelRatio || 1);
    W = Math.max(2, Math.round(r.width * d));
    H = Math.max(2, Math.round(r.height * d));
    canvas.width = W; canvas.height = H;
    base.width = W; base.height = H;
    layout = r.width / r.height < 0.95 ? TALL : WIDE;
    const dh = layout === TALL ? 1150 : 660;
    S = Math.min(W / 1000, H / dh);
    ox = (W - 1000 * S) / 2;
    oy = (H - dh * S) / 2;
    paintStatic = true;
    // draw() schedules its own next frame: the one already pending is cancelled, or every resize
    // while the kit runs would start one more loop drawing the whole kit each frame
    cancelAnimationFrame(raf);
    draw();
  }
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);

  // ------------------------------------------------------------- drawing the kit
  function drawStatic(): void {
    const b = base.getContext("2d")!;
    b.clearRect(0, 0, W, H);
    // floor and a warm spot from above
    const floor = b.createRadialGradient(W / 2, H * 0.62, 10, W / 2, H * 0.62, Math.max(W, H) * 0.75);
    floor.addColorStop(0, "#2a211b");
    floor.addColorStop(0.45, "#16120f");
    floor.addColorStop(1, "#08090c");
    b.fillStyle = floor;
    b.fillRect(0, 0, W, H);
    const rug = px({ cx: 500, cy: layout === TALL ? 760 : 470, rx: 470, ry: layout === TALL ? 400 : 200, z: 0 });
    b.fillStyle = "rgba(122, 40, 32, 0.22)";
    ellipse(b, rug.cx, rug.cy, rug.rx, rug.ry);
    b.fill();
    const order = [...PIECES].sort((a, c) => spotOf(a.id).z - spotOf(c.id).z);
    // stands first, behind everything
    for (const p of order) if (p.kind === "cymbal" || p.kind === "hat") stand(b, px(spotOf(p.id)), p.kind === "hat");
    for (const p of order) {
      const s = px(spotOf(p.id));
      if (p.kind === "kick") kick(b, s, p.finish!);
      else if (p.kind === "drum") drum(b, s, p.finish!, p.id === "snare");
      else cymbal(b, s, p.kind === "hat");
    }
    paintStatic = false;
  }

  function draw(): void {
    if (paintStatic) drawStatic();
    g.clearRect(0, 0, W, H);
    g.drawImage(base, 0, 0);
    const now = performance.now();
    let flash = false;
    let slowTag = false;
    for (const p of PIECES) {
      const L = lives.get(p.id === "snare" ? shownSnare : p.id)!;
      const s = px(spotOf(p.id));
      let fade = L.kpeak > 0 ? Math.max(0, Math.min(1, (Math.log10(Math.max(L.kinetic, 1e-30) / L.kpeak) + 4.5) / 4.5)) : 0;
      let src: Float32Array | null = L.field ? L.field.v : null;
      let fresh = false;
      if (L.replay && L.off) {
        const r = L.replay, nodes = r.b.v.length / r.b.count;
        const k = Math.floor((now - r.at) / (r.b.stepMs * SLOW));
        if (k < r.b.count) {
          src = r.b.v.subarray(k * nodes, (k + 1) * nodes);
          fade = 1;
          fresh = true;
          slowTag = true;
        } else L.replay = null;
      }
      if (src && L.off && fade > 0.003) {
        paintField(L, src, fade, fresh);
        g.save();
        ellipse(g, s.cx, s.cy, s.rx * 0.985, s.ry * 0.985);
        g.clip();
        // light coated heads take the field as paint; bronze and the dark kick head let it glow
        g.globalCompositeOperation = p.kind === "drum" ? "source-over" : "screen";
        g.imageSmoothingEnabled = true;
        const R = L.ready!.radius, h = L.ready!.h;
        const cw = (s.rx / R) * h, ch = (s.ry / R) * h;
        if ("filter" in g) g.filter = `blur(${(0.45 * Math.min(cw, ch)).toFixed(1)}px)`;
        g.drawImage(L.off, s.cx - (L.m / 2) * cw, s.cy - (L.m / 2) * ch, L.m * cw, L.m * ch);
        g.restore();
      }
      // an energy halo: brightness follows the piece's kinetic energy on a log scale
      if (fade > 0.01) {
        g.save();
        g.globalCompositeOperation = "screen";
        g.strokeStyle = p.kind === "cymbal" || p.kind === "hat" ? `rgba(255, 196, 92, ${0.55 * fade})` : `rgba(99, 210, 192, ${0.55 * fade})`;
        g.lineWidth = Math.max(1.5, 3 * S) * (0.5 + fade);
        ellipse(g, s.cx, s.cy, s.rx * 1.02 + 6 * S * fade, s.ry * 1.02 + 6 * S * fade);
        g.stroke();
        g.restore();
      }
      // where the stick landed (fades in 250 ms)
      if (L.lastStrike && now - L.lastStrike.at < 250) {
        const a = 1 - (now - L.lastStrike.at) / 250;
        const R = L.ready ? L.ready.radius : 0.2;
        const x = s.cx + (L.lastStrike.x / R) * s.rx, y = s.cy + (L.lastStrike.y / R) * s.ry;
        g.fillStyle = `rgba(255,255,255,${0.7 * a})`;
        ellipse(g, x, y, 5 * S * (1 + 1.5 * (1 - a)), 3 * S * (1 + 1.5 * (1 - a)));
        g.fill();
        flash = true;
      }
    }
    slowLabel.hidden = !slowTag;
    // New fields wake the canvas themselves. Only the hit flash and slow
    // replay move between solver messages.
    if ((flash || slowTag) && visible) raf = requestAnimationFrame(draw);
    else raf = 0;
  }
  const kickDraw = (): void => { if (!raf && visible) raf = requestAnimationFrame(draw); };
  // a running kit scrolled out of view is not drawn every frame; it draws again as it comes back
  new IntersectionObserver((entries) => {
    visible = entries.some((e) => e.isIntersecting);
    if (visible) kickDraw();
  }).observe(canvas);

  function paintField(L: Live, v: Float32Array, fade: number, fresh: boolean): void {
    const img = L.img!, cells = L.cells!;
    const paint = L.def.kind === "drum";
    let vmax = 0;
    for (let k = 0; k < v.length; k++) vmax = Math.max(vmax, Math.abs(v[k]!));
    // the colour scale follows the motion down as it decays, so the shape stays visible; in the
    // slow-motion replay each frame is scaled on its own so the front shows as it spreads
    L.vref = fresh ? Math.max(vmax, 1e-9) : Math.max(vmax, L.vref * 0.92, 1e-7);
    const d = img.data;
    d.fill(0);
    for (let k = 0; k < v.length; k++) {
      const u = v[k]! / L.vref;
      const a = Math.min(1, Math.abs(u) * 1.6) * fade;
      const o = cells[k]! * 4;
      if (paint) {
        // ember up, deep verdigris down, opaque enough to read on a white head
        if (u >= 0) { d[o] = 232; d[o + 1] = 96 - 40 * Math.min(1, u); d[o + 2] = 44; }
        else { d[o] = 24; d[o + 1] = 128; d[o + 2] = 120; }
        d[o + 3] = 235 * a;
      } else {
        if (u >= 0) { d[o] = 255; d[o + 1] = 120 + 120 * Math.min(1, u); d[o + 2] = 40 + 160 * Math.max(0, u - 0.6); }
        else { d[o] = 60; d[o + 1] = 200 + 40 * Math.min(1, -u); d[o + 2] = 210 + 45 * Math.min(1, -u); }
        d[o + 3] = 255 * a;
      }
    }
    L.off!.getContext("2d")!.putImageData(img, 0, 0);
  }

  // ------------------------------------------------------------- playing
  function setHatForce(forceN: number, frame?: number, transitionSeconds = HIHAT_TRANSITION_SECONDS): void {
    if (presetOnly) return;
    if (!Number.isFinite(forceN) || forceN < 0 || forceN > HIHAT_CLOSED_FORCE_N) return;
    const changed = forceN !== hatForceN;
    hatForceN = forceN;
    hatForce.value = String(forceN);
    hatForceLabel.textContent = `${Number(forceN.toFixed(1))} N`;
    for (const button of hatMode.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.force) === forceN));
    }
    if (running && changed) {
      const hat = lives.get("hihat");
      if (hat?.ready) hat.lane?.pedal(forceN, transitionSeconds, frame);
      if (hat) hat.replay = null;
      kickDraw();
    }
  }
  function hitAt(id: PieceId, x: number, y: number, speed: number, frame?: number): void {
    const L = lives.get(id)!;
    if (!L.lane || !L.ready || L.failure) return;
    clearTake();
    takePiece = id;
    replay.textContent = "Capturing " + voiceName(L.def) + "…";
    L.lane.strike(x, y, speed, frame, ++takeId);
    if (id === "snare" || id === "snare-off") shownSnare = id;
    L.force = 0;
    L.lastStrike = { x, y, at: performance.now() };
    kickDraw();
  }
  function hitCentre(surface: PieceId): void {
    if (!running) { void begin(); return; }
    const id = voiceFor(surface);
    const L = lives.get(id)!;
    const R = L.ready?.radius ?? 0.2;
    const at = id === "kick" ? [0, 0.02] : id.startsWith("hihat") || id === "crash" ? [0.85 * R, 0] : id === "ride" ? [0.6 * R, 0] : [0.35 * R, 0.1 * R];
    hitAt(id, at[0]!, at[1]!, L.def.speed * Number(dyn.value));
  }
  function pick(cx: number, cy: number): { id: PieceId; x: number; y: number } | null {
    const order = [...PIECES].sort((a, b) => spotOf(b.id).z - spotOf(a.id).z);
    for (const p of order) {
      const s = px(spotOf(p.id));
      const u = (cx - s.cx) / s.rx, v = (cy - s.cy) / s.ry;
      if (u * u + v * v <= 1.04) {
        const id = voiceFor(p.id);
        const R = lives.get(id)!.ready?.radius ?? 0.2;
        return { id, x: u * R, y: v * R };
      }
    }
    return null;
  }
  canvas.addEventListener("pointerdown", (e) => {
    if (!running) return;
    const r = canvas.getBoundingClientRect();
    const d = W / r.width;
    const hit = pick((e.clientX - r.left) * d, (e.clientY - r.top) * d);
    if (!hit) return;
    e.preventDefault();
    // a pen or a pressure-sensing screen sets the stroke; otherwise the Stroke slider does
    const pressure = e.pointerType === "pen" || (e.pressure > 0 && e.pressure !== 0.5) ? 0.5 + e.pressure : 1;
    const def = lives.get(hit.id)!.def;
    hitAt(hit.id, hit.x, hit.y, def.speed * Number(dyn.value) * pressure);
  });
  window.addEventListener("keydown", (e) => {
    if (!running || e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).closest("input, textarea, select")) return;
    const key = e.key.toUpperCase();
    const def = PIECES.find((p) => p.key === key);
    if ((!def && key !== "O" && key !== "P") || !root.isConnected) return;
    const r = root.getBoundingClientRect();
    if (r.bottom < 0 || r.top > innerHeight) return;
    e.preventDefault();
    if (key === "O" || key === "P") setHatForce(key === "O" ? 0 : HIHAT_CLOSED_FORCE_N);
    else if (def) hitCentre(def.id);
  });

  // every start is a session; stop() ends it, and a start still building finds out at its next await
  let session = 0;
  const stop = (): void => {
    session++;
    running = false;
    midiInput.disconnect();
    midiButton.disabled = true;
    for (const L of lives.values()) { L.lane?.dispose(); L.lane = null; L.ready = null; L.field = null; L.kinetic = 0; L.replay = null; L.lastStrike = null; L.failure = null; }
    mix?.dispose();
    mix = null;
    clearTake();
    liveGate?.disconnect();
    liveGate = null;
    outputTrim?.disconnect();
    outputTrim = null;
    // nothing plays: the audio device rests until the next start resumes it
    if (ctx && ctx.state !== "closed") void ctx.suspend();
    overlay.hidden = false;
    start.textContent = presetOnly ? "▶ Play the fixed kit" : "▶ Start the kit";
    start.disabled = false;
    stopButton.disabled = true;
    pending.hidden = true;
    output.disabled = false;
    hud.textContent = "";
    readout.hidden = true;
    kickDraw();
    atmosphereStatus.textContent = materialStatus.textContent = "Press Start the kit to apply.";
  };
  stopButton.addEventListener("click", stop);
  // another player starting stops the kit, also while it is still being built
  const onClaimed = (): void => { if (running || start.disabled) stop(); };
  registerPlayer(onClaimed);
  window.addEventListener("pagehide", stop);

  async function begin(acceptPresets = false): Promise<void> {
    if (running || start.disabled) return;
    if (presetOnly && !acceptPresets) { start.focus(); return; }
    let environment: ReturnType<typeof readAtmosphere> | undefined;
    let selectedMaterials: ReturnType<typeof captureMaterials> | undefined;
    try {
      if (!presetOnly) { environment = readAtmosphere(); selectedMaterials = captureMaterials(); }
    }
    catch (e) { hud.textContent = (e as Error).message; return; }
    // Every lane receives this same immutable record even if controls are edited while startup awaits.
    claimPlayback(onClaimed);
    const my = ++session;
    const initialHatForceN = hatForceN;
    const grids = KIT_GRIDS[detail.value];
    const monitor = output.value !== "pressure";
    const headroom = output.value === "headroom";
    output.disabled = true;
    start.disabled = true;
    stopButton.disabled = false;
    hud.textContent = "";
    start.textContent = "Building the kit…";
    if (environment) atmosphereStatus.textContent = `Building in ${environment.label}…`;
    if (selectedMaterials) materialStatus.textContent = `Building with ${selectedMaterials.label}…`;
    try {
      ctx ??= createLiveAudioContext();
      await ctx.resume();
      if (my !== session) return;
      if (!presetOnly) {
        const fixed = await hasOnlyPresets();
        if (my !== session) return;
        if (fixed) {
          offerPresets(true);
          return;
        }
      }
      const materials = await selectedMaterials?.load();
      const gasSources = await environment?.load?.();
      if (my !== session) return;
      const trim = headroom ? ctx.createGain() : null;
      const gate = ctx.createGain();
      const m = await createLiveMix(ctx, gate);
      if (my !== session) { m.dispose(); return; }
      gate.connect(trim ?? ctx.destination);
      liveGate = gate;
      if (trim) {
        trim.gain.value = 10 ** (-3 / 20);
        trim.connect(ctx.destination);
        outputTrim = trim;
      }
      mix = m;
      const play = (): void => {
        if (running) return;
        running = true;
        overlay.hidden = true;
        kickDraw();
        energyLoop(my);
      };
      let built = 0;
      await Promise.all(VOICES.map(async (def) => {
        const L = lives.get(def.id)!;
        const piece = presetOnly && def.id === "hihat" ? "hihat-closed" : def.id;
        const lane = new KitLane(m, piece, { gasRecord: environment?.record, gasSources, materials,
          gain: monitor ? KIT_MONITOR[def.id] : undefined,
          ...(piece === "hihat" ? { hihatPedal: { initialForceN: initialHatForceN } } : {}),
          aheadFrames: KIT_AHEAD_FRAMES, benchMs: def.benchMs, scales: [...grids[piece]], fieldHz: 45 });
        L.lane = lane;
        lane.onField = (f) => {
          L.field = f;
          L.kinetic = f.kinetic;
          L.kpeak = Math.max(L.kpeak * 0.999, f.kinetic);
          L.force = Math.max(L.force, f.force);
          kickDraw();
        };
        lane.onStats = (s) => { if (s.asleep) { L.kinetic = 0; L.kpeak = 0; kickDraw(); } };
        lane.onTake = (id, samples) => {
          if (my !== session || id !== takeId || takePiece !== def.id || !ctx) return;
          take = ctx.createBuffer(1, samples.length, LIVE_SAMPLE_RATE);
          take.getChannelData(0).set(samples);
          replay.textContent = `Replay ${voiceName(def)} · ${Math.round(1000 * take.duration)} ms`;
          replay.disabled = false;
        };
        lane.onBurst = (b) => { L.replay = { b, at: performance.now(), n: b.count }; L.kpeak = Math.max(L.kpeak, 1e-30); kickDraw(); };
        // an engine that fails once ready has left the mix (mix.ts LaneWorker): its surface goes dark (no
        // more fields arrive to fade it) and the readout says so, also if the others are still building
        lane.onFailure = (e) => {
          if (my !== session) return;
          if (takePiece === def.id) clearTake();
          L.failure = e.message;
          L.field = null; L.kinetic = 0; L.kpeak = 0; L.replay = null;
          if (running) paintHud();
          kickDraw();
        };
        const r = await lane.ready;
        if (my !== session) { lane.dispose(); return; }
        if (presetOnly && r.info.piece !== piece) throw new Error(`The engine did not prepare the requested ${piece} preset.`);
        if (r.gasRecord !== environment?.record) throw new Error("The kit engine did not retain the requested atmosphere. Reload after rebuilding the live kit.");
        if (piece === "hihat" && r.hihatPedal?.initialForceN !== initialHatForceN) {
          throw new Error("The kit engine did not prepare the shared hi-hat pedal. Rebuild the live kit before playing it.");
        }
        if (gasSources && !(r.info.gas?.sourceSpecies && r.info.gas.sourceSpecies > 0)) {
          throw new Error("The kit engine did not retain the imported gas sources. Rebuild the live kit before applying them.");
        }
        if (materials && !r.info.materials) throw new Error("The kit engine did not retain the imported materials. Rebuild the live kit before applying them.");
        if (materials?.bendingLoss && r.info.materials?.bendingLoss?.model !== materials.bendingLoss.model) {
          throw new Error("The kit engine did not retain the selected material bending loss. Rebuild the live kit before applying it.");
        }
        if (materials?.filmLoss === "stated-unknown" && !r.info.materials?.filmLossStatedUnknown) {
          throw new Error("The kit engine did not retain the stated-unknown film-loss declaration. Rebuild the live kit before applying it.");
        }
        if (typeof materials?.filmLoss === "object") {
          const curve = r.info.materials?.filmLossCurve;
          if (curve?.property !== "loss_tangent_tensile" || curve.temperatureK !== materials.temperatureK) {
            throw new Error("The kit engine did not retain the sourced head-film loss curve at the requested temperature. Rebuild the live kit before applying it.");
          }
        }
        L.ready = r;
        // map every surface node to a cell of a square image the size of the grid
        const m2 = 2 * Math.ceil(r.radius / r.h) + 3;
        L.m = m2;
        L.cells = new Int32Array(r.xy.length / 2);
        for (let k = 0; k < L.cells.length; k++) {
          const i = Math.round(r.xy[2 * k]! / r.h) + (m2 - 1) / 2, j = Math.round(r.xy[2 * k + 1]! / r.h) + (m2 - 1) / 2;
          L.cells[k] = j * m2 + i;
        }
        L.off = document.createElement("canvas");
        L.off.width = L.off.height = m2;
        L.img = new ImageData(m2, m2);
        built += 1;
        start.textContent = `Building the kit… ${built}/${VOICES.length}`;
        // A settled wire or pedal can take tens of seconds. Each admitted
        // voice already has its own clock. Never queue a hit for a later start.
        // Imported packs still need admission on every piece before playback.
        if (!materials && !gasSources) {
          play();
          const waiting = VOICES.filter(p => !lives.get(p.id)!.ready);
          pending.hidden = !waiting.length;
          pending.textContent = waiting.length ? "Play now. Still preparing " + waiting.map(voiceName).join(", ") + "." : "";
          if (piece === "hihat" && hatForceN !== initialHatForceN) lane.pedal(hatForceN, HIHAT_TRANSITION_SECONDS);
        }
      }));
      if (my !== session) return;
      if (!presetOnly && !running && hatForceN !== initialHatForceN) lives.get("hihat")?.lane?.pedal(hatForceN, HIHAT_TRANSITION_SECONDS);
      play();
      midiButton.disabled = !midiSupported;
      if (midiSupported) midiStatus.textContent = "Kit ready. Connect a MIDI drum controller to play its pads.";
      // A browser that already allows MIDI needs no second click: the pads play now.
      if (midiSupported) void midiInput.connectIfAllowed();
      if (!environment || !selectedMaterials) { paintHud(); return; }
      const gas = lives.get("kick")?.ready?.info.gas;
      atmosphereStatus.textContent = `${environment.label}. ${gas
        ? `Density ${gas.densityKgM3.toFixed(3)} kg/m³ · sound speed ${gas.soundSpeedMps.toFixed(1)} m/s. ` : ""}All seven pieces use this atmosphere.`;
      const solid = lives.get("kick")?.ready?.info.materials;
      const curve = solid?.filmLossCurve;
      const filmReceipt = curve
        ? ` Drum heads use ${curve.property} at ${curve.temperatureK} K. Source bands: batter ${curve.bandHz[0][0]}–${curve.bandHz[0][1]} Hz · resonant ${curve.bandHz[1][0]}–${curve.bandHz[1][1]} Hz. ${curve.edgeLoss}. Cymbals and the hi-hat retain their existing native loss.`
        : solid?.filmLossStatedUnknown ? ` Drum heads: ${solid.filmLossStatedUnknown}.` : "";
      materialStatus.textContent = solid
        ? `${selectedMaterials.label}. Surface density ${solid.primary.densityKgM3.toFixed(1)} kg/m³ · Young's modulus ${(solid.primary.youngPa / 1e9).toPrecision(4)} GPa · striker mass ${(solid.strikerMassKg * 1000).toPrecision(4)} g. All seven pieces use these material cards.${filmReceipt}`
        : `Standard kit materials are active. ${lives.get("kick")?.ready?.info.headLoss ?? ""}`.trimEnd();
      paintHud();
    } catch (e) {
      if (my !== session) return; // stopped while building: its lanes were disposed on purpose
      stop();
      hud.textContent = `Could not start: ${(e as Error).message}`;
      atmosphereStatus.textContent = `Atmosphere was not applied: ${(e as Error).message}`;
      materialStatus.textContent = `Materials were not applied: ${(e as Error).message}`;
    }
  }
  start.addEventListener("click", () => void begin(presetOnly));
  // Say what this engine offers before the first press. A press that comes
  // sooner, or a file that does not load, is dealt with in begin().
  void hasOnlyPresets().then(fixed => { if (fixed && !presetOnly && !running && !start.disabled) offerPresets(false); }, () => {});
  atmosphereForm.addEventListener("submit", e => {
    e.preventDefault();
    try {
      const selected = readAtmosphere();
      captureMaterials();
      const active = running || start.disabled;
      if (active) stop();
      atmosphereStatus.textContent = `${selected.label}. ${active ? "Restarting from rest…" : "Press Start the kit to apply."}`;
      if (active) void begin();
    } catch (error) { atmosphereStatus.textContent = (error as Error).message; }
  });
  materialForm.addEventListener("submit", e => {
    e.preventDefault();
    try {
      const selected = captureMaterials();
      readAtmosphere();
      const active = running || start.disabled;
      if (active) stop();
      materialStatus.textContent = `${selected.label}. ${active ? "Restarting from rest…" : "Press Start the kit to apply."}`;
      if (active) void begin();
    } catch (error) { materialStatus.textContent = (error as Error).message; }
  });

  function paintHud(): void {
    const timed = (from: number, to: number): string[] => VOICES.filter((p) => {
      const speed = lives.get(p.id)!.ready?.realtime ?? Infinity;
      return speed >= from && speed < to;
    }).map(voiceName);
    const list = (names: string[]): string => names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
    const late = timed(0, 1), tight = timed(1, KEEPS_UP);
    const words = [
      late.length > 0 && `This device computes the ${list(late)} slower than real time. Use Replay to hear a strike without gaps.${detail.value === "full" ? " Try Light to reduce the work." : ""}`,
      tight.length > 0 && `This device only just keeps up with the ${list(tight)}.`,
    ].filter(Boolean).join(" ");
    const notice = words ? [el("span", { class: "kit-hud-item", "data-slow": "" }, words)] : [];
    hud.replaceChildren(...notice, ...VOICES.map((p) => {
      const L = lives.get(p.id)!, r = L.ready;
      if (!r) return el("span", { class: "kit-hud-item" }, p.name, " is preparing");
      return el("span", { class: "kit-hud-item" }, el("b", {}, p.id === "snare" ? "Snare, wires on" : p.name),
        L.failure ? ` stopped: ${L.failure}` : ` ${r.info.surfaceNodes} nodes · grid ${r.scale}×${r.realtime === undefined ? "" : ` · runs at ${r.realtime.toFixed(1)}× real-time speed`}`
          + (r.refused ?? []).map((x) => ` · ${x.scale}× refused: ${x.message}`).join(""));
    }));
  }

  // a compact live readout of the piece played last
  const readout = el("div", { class: "kit-readout", "aria-live": "off", hidden: "" });
  stage.append(readout);
  function energyLoop(my: number): void {
    if (!running || my !== session) return; // one loop per start, even after a quick stop and restart
    let best: Live | null = null;
    for (const L of lives.values()) if (L.lastStrike && (!best || L.lastStrike.at > best.lastStrike!.at)) best = L;
    if (best && best.kinetic > 0) {
      readout.hidden = false;
      readout.replaceChildren(el("b", {}, best.def.name),
        el("span", {}, `energy ${fmtJ(best.kinetic)}`),
        el("span", {}, `stick force ${best.force > 0 ? best.force.toFixed(0) + " N" : "—"}`));
    } else readout.hidden = true;
    setTimeout(() => energyLoop(my), 120);
  }

  resize();
}

function dynName(v: number): string {
  return v < 0.55 ? "pp" : v < 0.75 ? "p" : v < 0.95 ? "mp" : v < 1.15 ? "mf" : v < 1.35 ? "f" : "ff";
}
function fmtJ(j: number): string {
  return j >= 1 ? `${j.toFixed(2)} J` : j >= 1e-3 ? `${(j * 1e3).toFixed(1)} mJ` : j >= 1e-6 ? `${(j * 1e6).toFixed(1)} µJ` : `${(j * 1e9).toPrecision(2)} nJ`;
}

// ---------------------------------------------------------------- painters
type Box = { cx: number; cy: number; rx: number; ry: number };
function ellipse(g: CanvasRenderingContext2D, cx: number, cy: number, rx: number, ry: number): void {
  g.beginPath();
  g.ellipse(cx, cy, Math.max(0.5, rx), Math.max(0.5, ry), 0, 0, Math.PI * 2);
}

function shell(g: CanvasRenderingContext2D, s: Box, depth: number, finish: string, chromeShell: boolean): void {
  // the shell's side: a cylinder seen from above and in front
  const grad = g.createLinearGradient(s.cx - s.rx, 0, s.cx + s.rx, 0);
  if (chromeShell) {
    grad.addColorStop(0, "#5b6068"); grad.addColorStop(0.18, "#e9edf2"); grad.addColorStop(0.35, "#8c929b");
    grad.addColorStop(0.62, "#f4f6f8"); grad.addColorStop(0.85, "#6d737c"); grad.addColorStop(1, "#3b3f45");
  } else {
    grad.addColorStop(0, shade(finish, -0.55)); grad.addColorStop(0.22, shade(finish, 0.25)); grad.addColorStop(0.5, finish);
    grad.addColorStop(0.7, shade(finish, 0.35)); grad.addColorStop(1, shade(finish, -0.6));
  }
  g.fillStyle = grad;
  g.beginPath();
  g.ellipse(s.cx, s.cy, s.rx, s.ry, 0, 0, Math.PI);
  g.lineTo(s.cx - s.rx, s.cy + depth);
  g.ellipse(s.cx, s.cy + depth, s.rx, s.ry, 0, Math.PI, 0, true);
  g.closePath();
  g.fill();
  // lugs
  for (let k = 0; k < 8; k++) {
    const t = Math.PI * (0.06 + (0.88 * k) / 7);
    const x = s.cx + Math.cos(t) * s.rx * 0.98, y = s.cy + Math.sin(t) * s.ry + depth * 0.32;
    const w = Math.max(2, s.rx * 0.045 * Math.abs(Math.sin(t)) + 1.5), hgt = depth * 0.36;
    const lg = g.createLinearGradient(x - w, 0, x + w, 0);
    lg.addColorStop(0, "#4a4f57"); lg.addColorStop(0.5, "#f1f4f7"); lg.addColorStop(1, "#5b6068");
    g.fillStyle = lg;
    g.beginPath();
    g.roundRect(x - w / 2, y, w, hgt, w / 2);
    g.fill();
  }
  // bottom hoop
  g.strokeStyle = "rgba(220, 225, 232, 0.65)";
  g.lineWidth = Math.max(1, s.ry * 0.05);
  g.beginPath();
  g.ellipse(s.cx, s.cy + depth, s.rx, s.ry, 0, 0.05, Math.PI - 0.05);
  g.stroke();
}

function head(g: CanvasRenderingContext2D, s: Box): void {
  // coated white head with a soft spot of light and a darker edge where it meets the hoop
  const hg = g.createRadialGradient(s.cx - s.rx * 0.25, s.cy - s.ry * 0.35, 1, s.cx, s.cy, Math.max(s.rx, s.ry));
  hg.addColorStop(0, "#fbf8f1"); hg.addColorStop(0.6, "#e9e3d6"); hg.addColorStop(1, "#bdb5a6");
  g.fillStyle = hg;
  ellipse(g, s.cx, s.cy, s.rx, s.ry);
  g.fill();
  // chrome hoop
  const ring = g.createLinearGradient(s.cx - s.rx, s.cy - s.ry, s.cx + s.rx, s.cy + s.ry);
  ring.addColorStop(0, "#f5f7fa"); ring.addColorStop(0.3, "#7c828b"); ring.addColorStop(0.55, "#ffffff"); ring.addColorStop(0.8, "#60666e"); ring.addColorStop(1, "#d9dde3");
  g.strokeStyle = ring;
  g.lineWidth = Math.max(2, s.rx * 0.055);
  ellipse(g, s.cx, s.cy, s.rx, s.ry);
  g.stroke();
}

function drum(g: CanvasRenderingContext2D, s: Box, finish: string, snare: boolean): void {
  const depth = s.ry * (snare ? 0.75 : 1.25);
  g.fillStyle = "rgba(0,0,0,0.45)";
  ellipse(g, s.cx + s.rx * 0.05, s.cy + depth + s.ry * 0.25, s.rx * 1.02, s.ry * 0.7);
  g.fill();
  shell(g, s, depth, finish, snare);
  head(g, s);
}

function kick(g: CanvasRenderingContext2D, s: Box, finish: string): void {
  // seen from the front: the resonant head with a port-less logo, hoops and spurs
  g.fillStyle = "rgba(0,0,0,0.5)";
  ellipse(g, s.cx, s.cy + s.ry * 0.96, s.rx * 1.05, s.ry * 0.12);
  g.fill();
  const rim = g.createRadialGradient(s.cx, s.cy, s.rx * 0.9, s.cx, s.cy, s.rx * 1.08);
  rim.addColorStop(0, shade(finish, -0.2)); rim.addColorStop(0.5, finish); rim.addColorStop(1, shade(finish, -0.7));
  g.fillStyle = rim;
  ellipse(g, s.cx, s.cy, s.rx * 1.07, s.ry * 1.07);
  g.fill();
  const hg = g.createRadialGradient(s.cx - s.rx * 0.3, s.cy - s.ry * 0.35, 2, s.cx, s.cy, s.rx);
  hg.addColorStop(0, "#2a2a30"); hg.addColorStop(1, "#111116");
  g.fillStyle = hg;
  ellipse(g, s.cx, s.cy, s.rx, s.ry);
  g.fill();
  g.font = `600 ${Math.round(s.rx * 0.16)}px Fraunces Variable, Georgia, serif`;
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillStyle = "rgba(241, 234, 219, 0.82)";
  g.fillText("FrankenSim", s.cx, s.cy + s.ry * 0.1);
  g.font = `500 ${Math.round(s.rx * 0.07)}px JetBrains Mono, monospace`;
  g.fillStyle = "rgba(217, 169, 79, 0.85)";
  g.fillText("18 × 18", s.cx, s.cy + s.ry * 0.32);
  const ring = g.createLinearGradient(s.cx - s.rx, s.cy - s.ry, s.cx + s.rx, s.cy + s.ry);
  ring.addColorStop(0, "#f5f7fa"); ring.addColorStop(0.4, "#6f757e"); ring.addColorStop(0.6, "#ffffff"); ring.addColorStop(1, "#555b63");
  g.strokeStyle = ring;
  g.lineWidth = Math.max(2, s.rx * 0.035);
  ellipse(g, s.cx, s.cy, s.rx * 1.075, s.ry * 1.075);
  g.stroke();
  // spurs
  g.strokeStyle = "#c9cdd3";
  g.lineWidth = Math.max(2, s.rx * 0.025);
  for (const sg of [-1, 1]) {
    g.beginPath();
    g.moveTo(s.cx + sg * s.rx * 0.8, s.cy + s.ry * 0.6);
    g.lineTo(s.cx + sg * s.rx * 1.25, s.cy + s.ry * 1.0);
    g.stroke();
  }
}

function stand(g: CanvasRenderingContext2D, s: Box, hat: boolean): void {
  g.strokeStyle = "#8d939b";
  g.lineWidth = Math.max(2, s.rx * 0.03);
  const foot = s.cy + s.ry + s.rx * (hat ? 1.35 : 1.15);
  g.beginPath();
  g.moveTo(s.cx, s.cy);
  g.lineTo(s.cx, foot);
  g.stroke();
  g.lineWidth = Math.max(1.5, s.rx * 0.02);
  g.beginPath();
  for (const sg of [-1, 0, 1]) { g.moveTo(s.cx, foot - s.rx * 0.18); g.lineTo(s.cx + sg * s.rx * 0.38, foot + (sg === 0 ? s.rx * 0.05 : 0)); }
  g.stroke();
}

function cymbal(g: CanvasRenderingContext2D, s: Box, hat: boolean): void {
  g.fillStyle = "rgba(0,0,0,0.35)";
  ellipse(g, s.cx + s.rx * 0.04, s.cy + s.ry * 0.5, s.rx, s.ry);
  g.fill();
  if (hat) {
    // the bottom shell's edge peeking out under the top one
    g.fillStyle = "#6e5326";
    ellipse(g, s.cx, s.cy + s.ry * 0.16, s.rx * 0.995, s.ry);
    g.fill();
  }
  const br = g.createLinearGradient(s.cx - s.rx, s.cy - s.ry, s.cx + s.rx, s.cy + s.ry);
  br.addColorStop(0, "#8a6a2e"); br.addColorStop(0.28, "#e8c27a"); br.addColorStop(0.45, "#b58a3e");
  br.addColorStop(0.62, "#f3d796"); br.addColorStop(0.8, "#9c7533"); br.addColorStop(1, "#5e4520");
  g.fillStyle = br;
  ellipse(g, s.cx, s.cy, s.rx, s.ry);
  g.fill();
  // lathing: fine concentric grooves
  g.lineWidth = 1;
  for (let k = 1; k < 26; k++) {
    const f = k / 26;
    g.strokeStyle = k % 2 ? "rgba(70, 45, 12, 0.18)" : "rgba(255, 238, 190, 0.14)";
    ellipse(g, s.cx, s.cy, s.rx * f, s.ry * f);
    g.stroke();
  }
  // bell
  const bell = g.createRadialGradient(s.cx - s.rx * 0.05, s.cy - s.ry * 0.25, 1, s.cx, s.cy, s.rx * 0.2);
  bell.addColorStop(0, "#fff0c4"); bell.addColorStop(0.6, "#c99a48"); bell.addColorStop(1, "#7d5c26");
  g.fillStyle = bell;
  ellipse(g, s.cx, s.cy - s.ry * 0.08, s.rx * 0.2, s.ry * 0.32);
  g.fill();
  g.fillStyle = "#3a3d42";
  ellipse(g, s.cx, s.cy - s.ry * 0.14, s.rx * 0.03, s.ry * 0.07);
  g.fill();
}

function shade(hex: string, k: number): string {
  const n = parseInt(hex.slice(1), 16);
  const f = (c: number): number => Math.round(k >= 0 ? c + (255 - c) * k : c * (1 + k));
  return `rgb(${f(n >> 16)}, ${f((n >> 8) & 255)}, ${f(n & 255)})`;
}
