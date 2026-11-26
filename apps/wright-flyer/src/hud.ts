// First Flight's interface: the readouts, the two flight controls and the cards.
// Every number arrives as an engine snapshot (`FlightSnapshot`) or as a fact read
// off snapshots (`RunFacts`); the HUD formats them and computes no physics.

import type { CameraMode } from "./flyerScene.ts";
import { type CardInfo, type RunFacts } from "./kernel/engineClient.ts";
import { type FlightSnapshot, type ScenarioKey, SCENARIO_INFO } from "./kernel/protocol.ts";
import { type KeyState, type PilotCommand, keysFrom, sampleGamepad, stepCommand } from "./input.ts";

const MPS_TO_MPH = 2.2369362920544;
const M_TO_FT = 3.28083989501312;
const RAD_TO_DEG = 180 / Math.PI;
/** The engine's 23 teeth drive the propeller's 8: engine rpm = propeller speed x 23/8. */
const ENGINE_PER_PROP = 23 / 8;
/** The pilot's lever at full travel moves the canard this far about its trim setting [rad]. A control mapping, not physics. */
export const CANARD_OFFSET_FULL_RAD = 0.2;
/** Above this sink rate at touchdown the arrival is called hard: a free fall from 20 cm [m/s]. A wording threshold, not a law. */
export const HARD_ARRIVAL_SINK_MPS = 2;
/** The hip cradle at full travel warps the wing this far [rad]: the dossier's 8.5 deg. */
export const WARP_FULL_RAD = 0.148;
/** A released pad springs back at this rate [1/s], the same as `input.ts`'s recenter spring. */
const PAD_SPRING_PER_S = 3;
const PAD_REST = 0.005;

export const mph = (mps: number): number => mps * MPS_TO_MPH;
export const feet = (m: number): number => m * M_TO_FT;
export const engineRpm = (propOmega: number): number => (propOmega * 60 * ENGINE_PER_PROP) / (2 * Math.PI);
export const degrees = (rad: number): number => rad * RAD_TO_DEG;

function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | boolean> = {},
  ...children: (Node | string | null | undefined)[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === true) {
      el.setAttribute(key, "");
    } else if (value !== false && value !== "") {
      el.setAttribute(key, value);
    }
  }
  for (const child of children) {
    if (child !== null && child !== undefined) {
      el.append(child);
    }
  }
  return el;
}

/** The pilot's two controls, each in `[-1, 1]`. */
export interface ControlState {
  /** +1 is the lever pulled fully back: canard up, nose up. */
  canard: number;
  /** +1 is the cradle fully right: right wing down. */
  warp: number;
  /** True while a released pad is still springing back on that axis. */
  canardSpringing: boolean;
  warpSpringing: boolean;
}

export const NEUTRAL_CONTROLS: ControlState = { canard: 0, warp: 0, canardSpringing: false, warpSpringing: false };

/** What the devices are saying this frame. */
export interface DeviceInputs {
  /** Pad position in `[-1, 1]` while that pad is touched, else null. */
  canardPad: number | null;
  warpPad: number | null;
  /** Keyboard, as `keysFrom` reads it. */
  keys: KeyState;
  /** A deflected gamepad stick, else null. */
  gamepad: PilotCommand | null;
}

const clampUnit = (v: number): number => Math.max(-1, Math.min(1, v));

/**
 * Mix the devices into the controls for one frame. A touched pad owns its axis.
 * A released pad springs back to neutral unless that axis's key is held, in
 * which case the key takes over from wherever the pad left it. With nothing
 * touched, keys slew the axis and it stays where they left it: the 1903 controls
 * did not centre themselves. Space recentres both.
 */
export function stepControls(prev: ControlState, d: DeviceInputs, dtS: number): ControlState {
  if (d.gamepad !== null) {
    return {
      canard: clampUnit(d.gamepad.canard),
      warp: clampUnit(d.gamepad.warp),
      canardSpringing: true,
      warpSpringing: true,
    };
  }
  const keyed = stepCommand({ canard: prev.canard, warp: prev.warp, mode: "keyboard-rate" }, d.keys, dtS);
  const axis = (
    value: number,
    pad: number | null,
    springing: boolean,
    keyedValue: number,
    keyHeld: boolean,
  ): [number, boolean] => {
    if (pad !== null) {
      return [clampUnit(pad), true];
    }
    if (springing && !keyHeld && !d.keys.recenter) {
      const next = value * Math.exp(-PAD_SPRING_PER_S * dtS);
      return Math.abs(next) < PAD_REST ? [0, false] : [next, true];
    }
    return [d.keys.recenter && Math.abs(keyedValue) < PAD_REST ? 0 : keyedValue, false];
  };
  const [canard, canardSpringing] = axis(
    prev.canard,
    d.canardPad,
    prev.canardSpringing,
    keyed.canard,
    d.keys.canardUp !== d.keys.canardDown,
  );
  const [warp, warpSpringing] = axis(
    prev.warp,
    d.warpPad,
    prev.warpSpringing,
    keyed.warp,
    d.keys.warpLeft !== d.keys.warpRight,
  );
  return { canard, warp, canardSpringing, warpSpringing };
}

/** The controls as the engine takes them: canard offset about trim [rad], warp command [rad]. */
export function engineInput(c: ControlState): { canardOffsetRad: number; warpRad: number } {
  return { canardOffsetRad: c.canard * CANARD_OFFSET_FULL_RAD, warpRad: c.warp * WARP_FULL_RAD };
}

const OUTCOME_LABEL: Record<FlightSnapshot["outcome"], string> = {
  "on-rail": "On the launch rail",
  airborne: "Airborne",
  "on-skids": "On the sand",
  stopped: "At rest on the sand",
};

export const outcomeLabel = (outcome: FlightSnapshot["outcome"]): string => OUTCOME_LABEL[outcome];

/** The engine's speed relative to real time, said only when it is behind. */
export function rateLabel(rate: number): string {
  return rate < 0.97 ? `engine ×${rate.toFixed(2)}, slower than real time on this device` : "";
}

/** How a finished run reads: engine facts only, with the record of 17 December 1903 for context. */
export function describeRun(
  facts: RunFacts,
  card: CardInfo,
  scenario: ScenarioKey,
): { title: string; tone: "ok" | "info" | "warn"; lines: string[] } {
  const last = facts.last;
  const end = facts.ended;
  if (last === null) {
    return { title: "Nothing to report", tone: "info", lines: ["The engine accepted no step."] };
  }
  if (end !== null && "refusal" in end) {
    return {
      title: "The engine stopped",
      tone: "warn",
      lines: [
        `At ${end.timeS.toFixed(1)} s, ${feet(last.posNed[0]).toFixed(0)} ft out and ${feet(-last.posNed[2]).toFixed(0)} ft up at ${mph(last.airspeed).toFixed(0)} mph, the coupled step stopped closing:`,
        end.refusal.replace(/^after \d+ steps: /, ""),
        "The model left the range where its step converges. Fly again and keep the nose nearer the airflow.",
      ],
    };
  }
  if (end !== null && "outOfSite" in end) {
    return {
      title: "Flew on",
      tone: "ok",
      lines: [
        `${feet(facts.farthestM).toFixed(0)} ft from the rail head and ${feet(facts.peakAltitudeM).toFixed(0)} ft at the highest, still flying at ${mph(last.airspeed).toFixed(0)} mph when it left the ground this page covers.`,
        `Energy ledger residual after ${last.steps} steps: ${last.ledgerResidual.toExponential(1)} J.`,
      ],
    };
  }
  const shortfallN = Math.max(0, last.weight - facts.peakLiftOnRailN);
  const context =
    scenario === "kittyHawkDec17"
      ? "The four flights of 17 December 1903 covered 120, 175, 200 and 852 ft; the anemometers that morning read between 20 and 27 mph."
      : "";
  if (!facts.sustainedFlight) {
    const touchdown = facts.touchdown;
    return {
      title: "No launch",
      tone: "warn",
      lines: [
        `The Flyer ran the full ${feet(card.railLengthM).toFixed(0)} ft of rail and left its end at ${mph(facts.railExitAirspeedMps).toFixed(0)} mph through the air, ${shortfallN.toFixed(0)} N short of its ${last.weight.toFixed(0)} N weight.`,
        facts.peakLiftAirborneN > 0
          ? `Once off the rail, its nose dropping, its lift reached at most ${facts.peakLiftAirborneN.toFixed(0)} N.`
          : "",
        touchdown === null
          ? "It has not reached the sand."
          : `Its skids came down ${feet(Math.max(0, touchdown.xM - card.railLengthM)).toFixed(0)} ft past the rail, sinking at ${touchdown.sinkRateMps.toFixed(1)} m/s, and slid ${feet(last.slidingDistance).toFixed(0)} ft to rest.`,
        "This model has no ground effect and a steady wind; both add to the lift the real aircraft had 2.4 m over the sand. Change the wind or the launch under Conditions to see what it takes.",
        context,
      ].filter((line) => line !== ""),
    };
  }
  const airS = (facts.touchdown?.timeS ?? last.timeS) - (facts.railExitTimeS ?? 0);
  const landed = end !== null && "outcome" in end && end.outcome === "stopped";
  const sink = facts.touchdown?.sinkRateMps ?? 0;
  // The model has no structural failure, so a hard arrival is reported for what
  // the engine measured and no more.
  const hard = facts.touchdown !== null && sink > HARD_ARRIVAL_SINK_MPS;
  return {
    title: !landed ? "Flying" : hard ? "Down on the sand" : "Back on the sand",
    tone: !landed ? "info" : hard ? "warn" : "ok",
    lines: [
      `${feet(facts.farthestM).toFixed(0)} ft from the rail head and ${feet(facts.peakAltitudeM).toFixed(0)} ft at the highest.`,
      facts.railExitAirspeedMps > 0
        ? `Off the rail at ${mph(facts.railExitAirspeedMps).toFixed(0)} mph through the air with ${facts.peakLiftOnRailN.toFixed(0)} N of lift against ${last.weight.toFixed(0)} N of weight.`
        : "",
      facts.touchdown === null
        ? "Still in the air."
        : `Touched the sand ${airS.toFixed(1)} s after leaving the rail, sinking at ${sink.toFixed(1)} m/s.`,
      hard
        ? "That is a hard arrival. The 1903 skids had no shock travel beyond the wing's give, and this model does not check the structure."
        : "",
      `Energy ledger residual after ${last.steps} steps: ${last.ledgerResidual.toExponential(1)} J.`,
      context,
    ].filter((line) => line !== ""),
  };
}

/** The five top readouts as text, straight from one snapshot. */
export function valueTexts(s: FlightSnapshot): { airspeed: string; height: string; distance: string; time: string; engine: string } {
  return {
    airspeed: mph(s.airspeed).toFixed(0),
    height: feet(-s.posNed[2]).toFixed(0),
    distance: feet(s.posNed[0]).toFixed(0),
    time: s.timeS.toFixed(1),
    engine: engineRpm(s.omegaProp).toFixed(0),
  };
}

export interface HudHandlers {
  onInput(canardOffsetRad: number, warpRad: number): void;
  onFly(): void;
  onAssist(on: boolean): void;
  onCamera(mode: CameraMode): void;
  onPause(on: boolean): void;
  onRestart(): void;
  onConditions(change: { scenario: ScenarioKey; headwindMps: number }): void;
  onToggleSound(): boolean;
}

const CONTROL_KEYS = new Set([
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "KeyW",
  "KeyA",
  "KeyS",
  "KeyD",
  "Space",
]);
const CAMERA_KEYS: Record<string, CameraMode> = { Digit1: "chase", Digit2: "pilot", Digit3: "ground" };
const LAUNCH_LABEL: Record<ScenarioKey, [string, string]> = {
  kittyHawkDec17: ["60 ft rail, 1903", "the sourced launch"],
  huffman1904Catapult: ["Derrick catapult, 1904", "24 m rail"],
  airborneTrim: ["Already flying", "15 m up at the trim speed"],
};

const ABOUT_HTML = `
<p><b>Solved every step</b> by FrankenSim's engine in your browser: a six-degree-of-freedom rigid body (fs-mbd) sealed with the wing, canard and propeller loads (a vortex lattice over fs-wing, blade-element propellers over fs-airscrew and the engine drive) and the launch-rail and sand contact into one coupled system (fs-system). The Lab shows its probes and its energy ledger.</p>
<p><b>Declared in the card, not computed:</b> air density, the inertia tensor, rail and sand stiffness and friction, the steady wind, the Oswald efficiency behind induced drag.</p>
<p><b>Fixed formulas, not the lattice:</b> side force, roll from wing warp and its damping, and every yaw term; and the whole load set below about 2.4 m/s or past 30 degrees of angle of attack.</p>
<p><b>Not modelled:</b> ground effect, added mass, gusts, and structural impact: an arrival on the canard or a wingtip is not caught.</p>
<p><b>The assist</b> is a pitch damper whose gains were tuned by hand for this model. It is not a historical pilot.</p>`;

export interface Hud {
  /** Mix the devices for one frame, send a changed command to the engine, and draw the controls. */
  frame(dtS: number, appliedCanardRad: number | null, trimCanardRad: number): void;
  setCard(card: CardInfo, scenario: ScenarioKey): void;
  /** Show the launch's headwind in the Conditions panel [m/s]. */
  setWind(headwindMps: number): void;
  update(snapshot: FlightSnapshot, stepMs: number): void;
  showWelcome(): void;
  showRun(scenario: ScenarioKey): void;
  showResult(facts: RunFacts, scenario: ScenarioKey): void;
  showFatal(message: string): void;
  setAssist(on: boolean): void;
  setCamera(mode: CameraMode): void;
  setPaused(on: boolean): void;
  resetControls(): void;
}

export function createHud(root: HTMLElement, handlers: HudHandlers): Hud {
  let card: CardInfo | null = null;
  let scenario: ScenarioKey = "kittyHawkDec17";
  let trimCanardRad = 0;
  let controls: ControlState = NEUTRAL_CONTROLS;
  let canardPad: number | null = null;
  let warpPad: number | null = null;
  let paused = false;
  let lastSent = { canard: NaN, warp: NaN };
  let lastOutcome = "";
  let lastRateText = "";
  const heldKeys = new Set<string>();
  const lastText = new Map<HTMLElement, string>();

  const put = (el: HTMLElement, text: string): void => {
    if (lastText.get(el) !== text) {
      lastText.set(el, text);
      el.textContent = text;
    }
  };

  // ---- top bar ----
  const brandPlace = h("span", {}, SCENARIO_INFO[scenario].title);
  const brand = h("div", { class: "chip brand" }, h("b", {}, "FIRST FLIGHT"), brandPlace);
  const readout = (label: string, unit: string): { dd: HTMLElement; el: HTMLElement } => {
    const dd = h("dd", {}, "—", h("small", {}, unit));
    return { dd, el: h("div", { class: "readout" }, h("dt", {}, label), dd) };
  };
  const airspeed = readout("Airspeed", "mph");
  const height = readout("Height", "ft");
  const distance = readout("Distance", "ft");
  const time = readout("Time", "s");
  const engine = readout("Engine", "rpm");
  const readouts = h(
    "dl",
    { class: "chip readouts" },
    airspeed.el,
    height.el,
    distance.el,
    time.el,
    engine.el,
  );
  const statusText = h("span", {}, "Ready");
  const rateText = h("span", { class: "rate" }, "");
  const status = h(
    "div",
    { class: "chip status", "data-outcome": "on-rail" },
    h("span", { class: "dot" }),
    statusText,
    rateText,
  );

  const cameraButtons = new Map<CameraMode, HTMLButtonElement>();
  const cameraLabel: Record<CameraMode, string> = { arrival: "Chase", chase: "Chase", pilot: "Pilot", ground: "Ground" };
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Camera" });
  for (const mode of ["chase", "pilot", "ground"] as CameraMode[]) {
    const button = h("button", { type: "button", "aria-pressed": String(mode === "chase") }, cameraLabel[mode]);
    button.addEventListener("click", () => {
      handlers.onCamera(mode);
    });
    cameraButtons.set(mode, button);
    seg.append(button);
  }
  const assistButton = h(
    "button",
    { type: "button", "aria-pressed": "true", title: "Pitch damper: holds the nose for you. Tuned by hand for this model, not a historical pilot." },
    "Assist on",
  );
  assistButton.addEventListener("click", () => {
    handlers.onAssist(assistButton.getAttribute("aria-pressed") !== "true");
  });
  const soundButton = h("button", { type: "button" }, "Sound");
  soundButton.addEventListener("click", () => {
    soundButton.textContent = handlers.onToggleSound() ? "Sound" : "Muted";
  });
  const pauseButton = h("button", { type: "button" }, "Pause");
  pauseButton.addEventListener("click", () => {
    handlers.onPause(!paused);
  });
  const restartButton = h("button", { type: "button", title: "R" }, "Restart");
  restartButton.addEventListener("click", () => {
    handlers.onRestart();
  });
  const actions = h("div", { class: "chip actions" }, seg, assistButton, pauseButton, restartButton, soundButton);
  const bar = h("header", { class: "bar" }, brand, readouts, status, actions);
  root.append(bar);
  // The bar's height depends on how its text wraps, so panels and cards are
  // placed below it from a measurement rather than a guessed constant.
  const publishBarHeight = (): void => {
    root.style.setProperty("--bar-h", `${bar.offsetHeight}px`);
  };
  publishBarHeight();
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(publishBarHeight).observe(bar);
  }

  // ---- side panels ----
  const panels: HTMLElement[] = [];
  const toggleButtons: HTMLButtonElement[] = [];
  const closePanels = (): void => {
    for (const p of panels) {
      p.hidden = true;
    }
    for (const b of toggleButtons) {
      b.setAttribute("aria-expanded", "false");
    }
  };
  const panelButton = (label: string, panel: HTMLElement): HTMLButtonElement => {
    const button = h("button", { type: "button", "aria-expanded": "false" }, label);
    button.addEventListener("click", () => {
      const show = panel.hidden;
      closePanels();
      panel.hidden = !show;
      button.setAttribute("aria-expanded", String(show));
    });
    toggleButtons.push(button);
    return button;
  };

  const labFields = new Map<string, HTMLElement>();
  const labList = h("dl", { class: "facts" });
  for (const [key, label] of [
    ["lift", "Wing and canard lift"],
    ["drag", "Drag"],
    ["thrust", "Propeller thrust"],
    ["propTorque", "Propeller load torque"],
    ["alpha", "Angle of attack"],
    ["beta", "Sideslip"],
    ["canard", "Canard deflection"],
    ["warp", "Wing warp"],
    ["railNormal", "Launch-rail force"],
    ["skidNormal", "Sand force on the skids"],
    ["skidFriction", "Sand friction"],
    ["slide", "Skid slide"],
    ["newton", "Newton iterations, shortenings"],
    ["ledger", "Energy ledger residual"],
    ["entropy", "Entropy generated"],
    ["airframe", "Airframe energy"],
  ] as const) {
    const dd = h("dd", {}, "—");
    labFields.set(key, dd);
    labList.append(h("dt", {}, label), dd);
  }
  const lab = h(
    "aside",
    { class: "panel", hidden: true, "aria-label": "Engine probes" },
    h("h3", {}, "Lab · engine probes"),
    h("p", {}, "Every line is a probe of the coupled system (fs-system) at its last accepted step."),
    labList,
  );
  panels.push(lab);

  const windInput = h("input", {
    type: "range",
    min: "0",
    max: "35",
    step: "0.5",
    value: "27",
    "aria-label": "Headwind in miles per hour",
  }) as HTMLInputElement;
  const windValue = h("span", {}, "27 mph");
  windInput.addEventListener("input", () => {
    windValue.textContent = `${windInput.value} mph`;
  });
  const launchRadios = new Map<ScenarioKey, HTMLInputElement>();
  const launchSet = h("fieldset", { class: "fieldset" }, h("legend", {}, "Launch"));
  for (const key of Object.keys(LAUNCH_LABEL) as ScenarioKey[]) {
    const input = h("input", { type: "radio", name: "launch", value: key }) as HTMLInputElement;
    launchRadios.set(key, input);
    launchSet.append(
      h("label", { class: "radio" }, input, h("span", {}, LAUNCH_LABEL[key][0], " ", h("small", {}, LAUNCH_LABEL[key][1]))),
    );
  }
  const applyButton = h("button", { type: "button", class: "primary" }, "Apply and fly");
  applyButton.addEventListener("click", () => {
    const chosen = [...launchRadios.entries()].find(([, input]) => input.checked)?.[0] ?? "kittyHawkDec17";
    const headwindMps = Number(windInput.value) / MPS_TO_MPH;
    closePanels();
    handlers.onConditions({ scenario: chosen, headwindMps });
  });
  const conditionsPanel = h(
    "aside",
    { class: "panel", hidden: true, "aria-label": "Conditions" },
    h("h3", {}, "Conditions"),
    h("p", {}, "The wind blows straight down the launch rail."),
    h("label", {}, "Headwind: ", windValue),
    windInput,
    launchSet,
    h("p", {}, "Applying builds a new aircraft and starts it at once."),
    applyButton,
  );
  panels.push(conditionsPanel);
  const about = h("aside", { class: "panel", hidden: true, "aria-label": "About this model" }, h("h3", {}, "About this model"));
  about.innerHTML = ABOUT_HTML;
  panels.push(about);
  root.append(lab, conditionsPanel, about);
  actions.append(panelButton("Lab", lab), panelButton("Conditions", conditionsPanel), panelButton("About", about));

  // ---- cards ----
  const welcomeFly = h("button", { type: "button", class: "primary" }, "Fly the 1903 Flyer");
  welcomeFly.addEventListener("click", () => {
    handlers.onFly();
  });
  const welcomeSub = h("p", { class: "sub" }, "");
  const welcome = h(
    "section",
    { class: "card", "aria-label": "Welcome" },
    // The body scrolls on a short screen; the button row under it always shows.
    h(
      "div",
      { class: "card-body" },
      h("h1", {}, "FIRST FLIGHT"),
      welcomeSub,
      h(
        "p",
        {},
        "You are Wilbur Wright, prone on the lower wing. The engine is at full power, the machine is unstable in pitch, and it is yours to hold. Every response is solved live by FrankenSim's engine: a six-degree-of-freedom rigid body on a vortex-lattice wing and blade-element propellers, with the launch rail and the sand.",
      ),
      h(
        "p",
        {},
        "What to expect: on the model's own numbers the 17 December launch, as recorded, ends at the rail's end short of flying. Fly it as recorded and read why, then change the wind or take the 1904 catapult under Conditions.",
      ),
      h(
        "p",
        { class: "keys" },
        h("kbd", {}, "W"),
        h("kbd", {}, "S"),
        " or ",
        h("kbd", {}, "↑"),
        h("kbd", {}, "↓"),
        " canard: pull to raise the nose · ",
        h("kbd", {}, "A"),
        h("kbd", {}, "D"),
        " or ",
        h("kbd", {}, "←"),
        h("kbd", {}, "→"),
        " wing warp: bank and turn",
      ),
      h("p", { class: "keys" }, "On a touch screen: drag the right pad down to pull, the left pad sideways to warp."),
      h("p", { class: "keys" }, "Pull a little at a time: hauled back, the Flyer climbs steeply, stalls and tumbles. The assist is on: a pitch damper helps hold the nose (turn it off under Assist)."),
    ),
    h("div", { class: "row" }, welcomeFly),
  );
  welcome.hidden = true;
  root.append(welcome);

  const resultTitle = h("h2", {}, "");
  const resultLines = h("div", {});
  const resultAgain = h("button", { type: "button", class: "primary" }, "Fly again");
  resultAgain.addEventListener("click", () => {
    handlers.onRestart();
  });
  const resultConditions = h("button", { type: "button" }, "Change conditions");
  resultConditions.addEventListener("click", () => {
    result.hidden = true;
    conditionsPanel.hidden = false;
  });
  const result = h(
    "section",
    { class: "card", "aria-label": "Flight over" },
    h("div", { class: "card-body" }, resultTitle, resultLines),
    h("div", { class: "row" }, resultAgain, resultConditions),
  );
  result.hidden = true;
  root.append(result);

  const fatalText = h("span", {});
  const fatal = h("div", { class: "fatal", role: "alert", hidden: true }, h("b", {}, "The engine could not start. "), fatalText);
  root.append(fatal);

  // ---- controls ----
  const hint = h("div", { class: "hint", hidden: true }, "Pull the right pad a little to lift the nose. Touch a control any time.");
  root.append(hint);
  let hintTimer = 0;
  const hideHint = (): void => {
    if (!hint.hidden) {
      hint.hidden = true;
      window.clearTimeout(hintTimer);
    }
  };
  const toolsRestart = h("button", { type: "button", title: "R" }, "Restart");
  toolsRestart.addEventListener("click", () => {
    handlers.onRestart();
  });
  const tools = h("div", { class: "center-tools", hidden: true }, toolsRestart);
  root.append(tools);

  const makePad = (
    cls: "pad-warp" | "pad-elevator",
    label: string,
    hintLines: string,
    onMove: (v: number | null) => void,
  ): { pad: HTMLElement; knob: HTMLElement; applied: HTMLElement } => {
    const knob = h("div", { class: "knob" });
    const applied = h("div", { class: "applied" });
    const track = h("div", { class: "track" }, applied, knob);
    const pad = h(
      "div",
      { class: `pad ${cls}`, role: "slider", tabindex: "0", "aria-label": label, "aria-valuemin": "-1", "aria-valuemax": "1", "aria-valuenow": "0" },
      track,
      h("div", { class: "pad-name" }, label),
      h("div", { class: "pad-hint" }, hintLines),
    );
    const valueAt = (e: PointerEvent): number => {
      const r = track.getBoundingClientRect();
      const across = cls === "pad-warp" ? (e.clientX - r.left) / r.width : (e.clientY - r.top) / r.height;
      return clampUnit(across * 2 - 1);
    };
    const active = new Set<number>();
    pad.addEventListener("pointerdown", (e: PointerEvent) => {
      e.preventDefault();
      pad.setPointerCapture(e.pointerId);
      active.add(e.pointerId);
      hideHint();
      onMove(valueAt(e));
    });
    pad.addEventListener("pointermove", (e: PointerEvent) => {
      if (active.has(e.pointerId)) {
        onMove(valueAt(e));
      }
    });
    const end = (e: PointerEvent): void => {
      if (active.delete(e.pointerId)) {
        onMove(null);
      }
    };
    pad.addEventListener("pointerup", end);
    pad.addEventListener("pointercancel", end);
    pad.addEventListener("lostpointercapture", end);
    return { pad, knob, applied };
  };
  const elevator = makePad("pad-elevator", "Canard", "drag down = pull = nose up", (v) => {
    canardPad = v;
  });
  const warp = makePad("pad-warp", "Wing warp", "drag right = right wing down", (v) => {
    warpPad = v;
  });
  const pads = h("div", { class: "pads", hidden: true }, warp.pad, elevator.pad);
  root.append(pads);

  window.addEventListener("keydown", (e: KeyboardEvent) => {
    if (CONTROL_KEYS.has(e.code)) {
      heldKeys.add(e.code);
      if (!welcome.hidden) {
        return;
      }
      hideHint();
      if (e.code.startsWith("Arrow") || e.code === "Space") {
        e.preventDefault();
      }
    }
    if (e.repeat) {
      return;
    }
    if (e.code === "KeyR" && welcome.hidden) {
      handlers.onRestart();
    } else if (e.code === "KeyP" && welcome.hidden) {
      handlers.onPause(!paused);
    } else if (e.code === "KeyM") {
      soundButton.textContent = handlers.onToggleSound() ? "Sound" : "Muted";
    } else if (e.code === "Escape") {
      closePanels();
    } else if (e.code in CAMERA_KEYS && welcome.hidden) {
      handlers.onCamera(CAMERA_KEYS[e.code] as CameraMode);
    }
  });
  window.addEventListener("keyup", (e: KeyboardEvent) => {
    heldKeys.delete(e.code);
  });
  window.addEventListener("blur", () => {
    heldKeys.clear();
    canardPad = null;
    warpPad = null;
  });

  /** Place a knob and the engine's applied marker along a pad's track. */
  const drawKnob = (pad: { knob: HTMLElement; applied: HTMLElement }, v: number, appliedV: number): void => {
    const track = pad.knob.parentElement as HTMLElement;
    const horizontal = track.parentElement === warp.pad;
    const size = horizontal ? track.clientWidth : track.clientHeight;
    const knobSize = horizontal ? pad.knob.offsetWidth : pad.knob.offsetHeight;
    const markSize = horizontal ? pad.applied.offsetWidth : pad.applied.offsetHeight;
    const place = (el: HTMLElement, value: number, own: number): void => {
      const span = Math.max(0, size - own - 4);
      const at = ((clampUnit(value) + 1) / 2) * span + 2;
      el.style.left = horizontal ? `${at}px` : "50%";
      el.style.top = horizontal ? "50%" : `${at}px`;
      el.style.margin = `${-own / 2}px 0 0 ${-own / 2}px`;
    };
    place(pad.knob, v, knobSize);
    place(pad.applied, appliedV, markSize);
  };

  return {
    frame(dtS, appliedCanard, trim) {
      trimCanardRad = trim;
      let gamepad: PilotCommand | null = null;
      if (typeof navigator.getGamepads === "function") {
        for (const pad of navigator.getGamepads()) {
          const sampled = sampleGamepad(pad);
          if (sampled !== null) {
            gamepad = sampled;
            break;
          }
        }
      }
      controls = stepControls(controls, { canardPad, warpPad, keys: keysFrom(heldKeys), gamepad }, dtS);
      if (!welcome.hidden) {
        return;
      }
      if (controls.canard !== lastSent.canard || controls.warp !== lastSent.warp) {
        lastSent = { canard: controls.canard, warp: controls.warp };
        const input = engineInput(controls);
        handlers.onInput(input.canardOffsetRad, input.warpRad);
      }
      // The brass marker is the deflection the engine applied (trim and damper included).
      const appliedNorm = appliedCanard === null ? 0 : (appliedCanard - trimCanardRad) / CANARD_OFFSET_FULL_RAD;
      drawKnob(elevator, controls.canard, appliedNorm);
      drawKnob(warp, controls.warp, controls.warp);
      elevator.pad.setAttribute("aria-valuenow", controls.canard.toFixed(3));
      warp.pad.setAttribute("aria-valuenow", controls.warp.toFixed(3));
    },
    setCard(info, key) {
      card = info;
      scenario = key;
      put(brandPlace, SCENARIO_INFO[key].title);
    },
    setWind(headwindMps) {
      const mphText = (headwindMps * MPS_TO_MPH).toFixed(1).replace(/\.0$/, "");
      windInput.value = mphText;
      windValue.textContent = `${mphText} mph`;
    },
    update(s, stepMs) {
      const v = valueTexts(s);
      put(airspeed.dd, v.airspeed);
      put(height.dd, v.height);
      put(distance.dd, v.distance);
      put(time.dd, v.time);
      put(engine.dd, v.engine);
      if (lastOutcome !== s.outcome) {
        lastOutcome = s.outcome;
        status.dataset.outcome = s.outcome;
        put(statusText, outcomeLabel(s.outcome));
      }
      const rate = stepMs > 0 ? s.dtAccepted / (stepMs / 1000) : 1;
      if (rateLabel(rate) !== lastRateText) {
        lastRateText = rateLabel(rate);
        put(rateText, lastRateText);
      }
      const f = (key: string, text: string): void => {
        const dd = labFields.get(key);
        if (dd !== undefined) {
          put(dd, text);
        }
      };
      f("lift", `${s.lift.toFixed(0)} N`);
      f("drag", `${s.drag.toFixed(0)} N`);
      f("thrust", `${s.thrust.toFixed(0)} N`);
      f("propTorque", `${s.propTorque.toFixed(1)} N·m`);
      f("alpha", `${degrees(s.alpha).toFixed(1)}°`);
      f("beta", `${degrees(s.beta).toFixed(1)}°`);
      f("canard", `${degrees(s.canardApplied).toFixed(1)}°${s.assistActive ? " (damper on)" : ""}`);
      f("warp", `${degrees(s.warpCommanded).toFixed(1)}°`);
      f("railNormal", `${s.railNormal.toFixed(0)} N`);
      f("skidNormal", `${s.skidNormal.toFixed(0)} N`);
      f("skidFriction", `${s.skidFriction.toFixed(0)} N`);
      f("slide", `${s.slidingDistance.toFixed(2)} m`);
      f("newton", `${s.newtonIterations}, ${s.shortenings}`);
      f("ledger", `${s.ledgerResidual.toExponential(1)} J`);
      f("entropy", `${s.entropy.toFixed(3)} J/K`);
      f("airframe", `${s.airframeEnergy.toFixed(0)} J`);
    },
    showWelcome() {
      put(welcomeSub, `${SCENARIO_INFO[scenario].title} · ${SCENARIO_INFO[scenario].blurb}`);
      // The Conditions panel opens on the launch it would rebuild.
      for (const [key, input] of launchRadios) {
        input.checked = key === scenario;
      }
      welcome.hidden = false;
      pads.hidden = true;
      tools.hidden = true;
      hideHint();
      result.hidden = true;
    },
    showRun(key) {
      scenario = key;
      put(brandPlace, SCENARIO_INFO[key].title);
      welcome.hidden = true;
      result.hidden = true;
      pads.hidden = false;
      tools.hidden = false;
      hint.hidden = false;
      lastSent = { canard: NaN, warp: NaN };
      lastOutcome = "";
      window.clearTimeout(hintTimer);
      hintTimer = window.setTimeout(hideHint, 9000);
    },
    showResult(facts, key) {
      if (card === null) {
        return;
      }
      const described = describeRun(facts, card, key);
      put(resultTitle, described.title);
      resultTitle.style.color = described.tone === "warn" ? "var(--danger)" : described.tone === "ok" ? "var(--ok)" : "";
      resultLines.replaceChildren(...described.lines.map((line) => h("p", {}, line)));
      result.hidden = false;
      pads.hidden = true;
      tools.hidden = true;
      hideHint();
    },
    showFatal(message) {
      fatalText.textContent = message;
      fatal.hidden = false;
      welcome.hidden = true;
      pads.hidden = true;
    },
    setAssist(on) {
      assistButton.setAttribute("aria-pressed", String(on));
      assistButton.textContent = on ? "Assist on" : "Assist off";
    },
    setCamera(mode) {
      for (const [key, button] of cameraButtons) {
        button.setAttribute("aria-pressed", String(key === mode));
      }
    },
    setPaused(on) {
      paused = on;
      pauseButton.textContent = on ? "Resume" : "Pause";
    },
    resetControls() {
      controls = NEUTRAL_CONTROLS;
      canardPad = null;
      warpPad = null;
      lastSent = { canard: NaN, warp: NaN };
    },
  };
}
