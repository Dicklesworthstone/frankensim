// First Flight's interface: the readouts, the two flight controls and the cards.
// Every number arrives as an engine snapshot (`FlightSnapshot`) or as a fact read
// off snapshots (`RunFacts`); the HUD formats them and computes no physics.
import type { Design } from "./design.ts";
import type { DesignControls } from "./designPanel.ts";
import type { CameraMode } from "./flyerScene.ts";
import type { FlightRecord } from "./flightRecord.ts";
import { type CardInfo, type LinkageProbes, type RunFacts } from "./kernel/engineClient.ts";
import {
  CANARD_OFFSET_FULL_RAD,
  CONTROL_STEPS,
  type FlightSnapshot,
  type Launch,
  type PilotInput,
  type ScenarioKey,
  type SlipstreamMode,
  parseGustSeed,
  SCENARIO_INFO,
  STEP_S,
} from "./kernel/protocol.ts";
import { type KeyState, type PilotCommand, keysFrom, sampleGamepad, stepCommand } from "./input.ts";
import { NOT_MODELLED_NOTE, ORIGIN_ROWS } from "./menu.ts";
import december17 from "./missions/december17.json" with { type: "json" };
import { RECORDED, visitorLaunch } from "./missions/december17.ts";
import comparisons from "./missions/comparisons.json" with { type: "json" };
import { byPart, type Comparison, difference, inShort, kindNote } from "./missions/comparisons.ts";
import { porpoised, type PorpoiseReport } from "./porpoise.ts";

const MPS_TO_MPH = 2.2369362920544;
const M_TO_FT = 3.28083989501312;
const RAD_TO_DEG = 180 / Math.PI;
/** The engine's 23 teeth drive the propeller's 8: engine rpm = propeller speed x 23/8. */
const ENGINE_PER_PROP = 23 / 8;
/** Above this sink rate at touchdown the arrival is called hard: a free fall from 20 cm [m/s]. A wording threshold, not a law. */
export const HARD_ARRIVAL_SINK_MPS = 2;
/** A released pad springs back at this rate [1/s], the same as `input.ts`'s recenter spring. */
const PAD_SPRING_PER_S = 3;
const PAD_REST = 0.005;

export const mph = (mps: number): number => mps * MPS_TO_MPH;
export const feet = (m: number): number => m * M_TO_FT;
export const engineRpm = (propOmega: number): number => (propOmega * 60 * ENGINE_PER_PROP) / (2 * Math.PI);
export const degrees = (rad: number): number => rad * RAD_TO_DEG;

export function h<K extends keyof HTMLElementTagNameMap>(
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

/** Line icons, drawn in the button's text colour. Decorative: every button also has a name. */
const ICONS = {
  chase: '<path d="M2.75 7.5h10.5a1.5 1.5 0 0 1 1.5 1.5v6a1.5 1.5 0 0 1-1.5 1.5H2.75z"/><path d="M14.75 10.75 21 7.5v9l-6.25-3.25"/>',
  pilot: '<path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6z"/><circle cx="12" cy="12" r="2.75"/>',
  ground: '<circle cx="12" cy="6" r="2.5"/><path d="M12 8.5v6M12 14.5 8.5 21M12 14.5l3.5 6.5M6.5 11h11"/>',
  assist: '<path d="M3.5 16.5h17"/><path d="M12 16.5V6"/><path d="m8.5 9.5 3.5-3.5 3.5 3.5"/>',
  pause: '<path d="M8.5 5.5v13M15.5 5.5v13" stroke-width="2.6"/>',
  play: '<path d="M8 5.5 18 12 8 18.5z"/>',
  restart: '<path d="M20 12a8 8 0 1 1-2.4-5.7"/><path d="M20 4v5h-5"/>',
  menu: '<circle cx="5.5" cy="12" r="1.2" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.2" fill="currentColor" stroke="none"/><circle cx="18.5" cy="12" r="1.2" fill="currentColor" stroke="none"/>',
  sound: '<path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z"/><path d="M15.5 9a4.2 4.2 0 0 1 0 6M18 6.5a7.8 7.8 0 0 1 0 11"/>',
  muted: '<path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z"/><path d="m16 9.5 5 5M21 9.5l-5 5"/>',
  lab: '<path d="M2.5 12h4l2.5-6 4 12 2.5-6h6"/>',
  air: '<path d="M3 8.5h10.5a2.6 2.6 0 1 0-2.5-3.3M3 12.5h15.5a2.6 2.6 0 1 1-2.5 3.3M3 16.5h7.5a2.3 2.3 0 1 1-2.2 2.9"/>',
  conditions: '<path d="M4 7h7M17 7h3M4 12h3M13 12h7M4 17h11M19 17h1"/><circle cx="14" cy="7" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="16" cy="17" r="2"/>',
  about: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5"/><path d="M12 7.6v.2" stroke-width="2.6"/>',
} as const;
type IconName = keyof typeof ICONS;

const icon = (name: IconName): string =>
  `<svg class="icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;

/** Give a toolbar button its icon and label. The label is also its name, so it survives being hidden on a phone. */
function setTool(button: HTMLButtonElement, name: IconName, label: string): void {
  button.innerHTML = `${icon(name)}<span class="btn-label">${label}</span>`;
  button.setAttribute("aria-label", label);
}

export function toolButton(name: IconName, label: string, attrs: Record<string, string | boolean> = {}): HTMLButtonElement {
  const button = h("button", { type: "button", ...attrs });
  setTool(button, name, label);
  return button;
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

/** The controls as the page sends them to the engine: whole steps of their travel. */
export function engineInput(c: ControlState): PilotInput {
  return { canard: Math.round(c.canard * CONTROL_STEPS), warp: Math.round(c.warp * CONTROL_STEPS) };
}

const OUTCOME_LABEL: Record<FlightSnapshot["outcome"], string> = {
  "on-rail": "On the launch rail",
  airborne: "Airborne",
  "on-skids": "On the sand",
  stopped: "At rest on the sand",
};

export const outcomeLabel = (outcome: FlightSnapshot["outcome"]): string => OUTCOME_LABEL[outcome];

/** The engine's speed relative to real time, said only when it is behind, with the reason: this device, or steps that
 * the engine had to take shorter than it was asked to. */
export function rateLabel(rate: number, shortSteps = false): string {
  const [before, value, after] = rateParts(rate, shortSteps);
  return before + value + after;
}

function rateParts(rate: number, shortSteps: boolean): [string, string, string] {
  return rate < 0.97
    ? [
        "Running at ",
        `${rate.toFixed(2)}× real time`,
        shortSteps ? ": the engine needs shorter steps here" : " on this device",
      ]
    : ["", "", ""];
}

/** The evidence level of every number on the page, as `demo.yaml` declares it. */
export const ESTIMATED_NOTE = "Estimated: a computed flight, not a measurement of the brothers' aircraft.";

/** What the assist does and how strong it is, on the engine's own gains. */
export function assistText(assist: CardInfo["assist"]): string {
  const strength =
    assist === null
      ? ""
      : ` For each degree the nose is off it adds ${assist.perRad.toFixed(1)}° of elevator, and for each degree a second it turns ${assist.perRadS.toFixed(2)}°, up to ${degrees(assist.mostRad).toFixed(0)}° on top of yours.`;
  return `The assist is a pitch damper, tuned by hand for this model: once off the launch rail it moves the elevator against the nose.${strength} It is not a historical pilot.`;
}

/** Said while the aircraft flies past the angle of attack where the engine's own wing sections begin to stall; empty inside it, off the air, and for an engine that does not report the angle. */
export function rangeWarning(s: FlightSnapshot, card: CardInfo | null): string {
  const limit = card?.stallStartRad ?? null;
  return limit !== null && s.outcome === "airborne" && Math.abs(s.alpha) > limit
    ? `Past ${degrees(limit).toFixed(0)}° of attack: a rough estimate`
    : "";
}

/** How a finished run reads: engine facts only, with the record of 17 December 1903 for context. */
export interface RunDescription {
  title: string;
  tone: "ok" | "info" | "warn";
  lines: string[];
  /** The numbers a reader scans first, each as a label and its value with its unit. */
  stats: [string, string][];
}

/** What opens the plot of the nose and the elevator: after a flight that swung there and back, and after one that did not. */
export const WHY_LABEL = "Why it porpoised";
export const PITCH_LABEL = "How the nose moved";

export function describeRun(facts: RunFacts, card: CardInfo, scenario: ScenarioKey): RunDescription {
  const last = facts.last;
  const end = facts.ended;
  if (last === null) {
    return { title: "Nothing to report", tone: "info", lines: ["The engine accepted no step."], stats: [] };
  }
  const ft = (m: number): string => `${feet(m).toFixed(0)} ft`;
  // From leaving the rail to touching the sand, or to now. For a launch that starts in the air, from the start;
  // for an aircraft still on the rail it was launched from, nothing yet.
  const airS =
    last.onRail && facts.railExitTimeS === null ? 0 : (facts.touchdown?.timeS ?? last.timeS) - (facts.railExitTimeS ?? 0);
  const stats: [string, string][] = [
    ["Distance", ft(facts.farthestM)],
    ["Highest", ft(facts.peakAltitudeM)],
    ["Air time", `${airS.toFixed(1)} s`],
    ["Top airspeed", `${mph(facts.peakAirspeedMps).toFixed(0)} mph`],
  ];
  const onRail = facts.railExitTimeS !== null;
  const range =
    card.stallStartRad !== null && facts.peakAlphaAirborneRad > card.stallStartRad
      ? [
          `The wing met the air at up to ${degrees(facts.peakAlphaAirborneRad).toFixed(0)}°. Past ${degrees(card.stallStartRad).toFixed(0)}° its flow begins to separate in this model, and the numbers are a rougher estimate.`,
        ]
      : [];
  const context =
    scenario === "kittyHawkDec17"
      ? "The four flights of 17 December 1903 covered 120, 175, 200 and 852 ft; the anemometers that morning read between 20 and 27 mph."
      : "";
  if (end !== null && "refusal" in end) {
    return {
      title: "The engine stopped",
      tone: "warn",
      stats,
      lines: [
        `At ${end.timeS.toFixed(1)} s, ${last.posNed[0] < -0.2 ? `${ft(-last.posNed[0])} back from the rail head` : `${ft(last.posNed[0])} out`} and ${ft(-last.posNed[2])} up at ${mph(last.airspeed).toFixed(0)} mph, the coupled step stopped closing:`,
        end.refusal.replace(/^after \d+ steps: /, ""),
        "The model left the range where its step converges. Fly again, or change the wind under Conditions.",
        ...range,
      ],
    };
  }
  if (end !== null && "blownBack" in end) {
    return {
      title: "Blown back",
      tone: "warn",
      stats,
      lines: [
        `${end.timeS.toFixed(1)} s after the start the wind had pushed it ${ft(-last.posNed[0])} back from where it started. The wind pushed harder than the propellers pulled.`,
        "Open the throttle, or choose less wind, under Conditions.",
        `Energy ledger residual after ${last.steps} steps: ${last.ledgerResidual.toExponential(1)} J.`,
      ],
    };
  }
  if (end !== null && "outOfSite" in end) {
    return {
      title: "Flew on",
      tone: "ok",
      stats,
      lines: [
        `${ft(facts.farthestM)} from the rail head and ${ft(facts.peakAltitudeM)} at the highest, still flying at ${mph(last.airspeed).toFixed(0)} mph when it left the ground this page covers.`,
        ...range,
        `Energy ledger residual after ${last.steps} steps: ${last.ledgerResidual.toExponential(1)} J.`,
      ],
    };
  }
  if (end !== null && "struck" in end) {
    return {
      title: "Into the sand",
      tone: "warn",
      stats,
      lines: [
        `${ft(facts.farthestM)} from the rail head and ${ft(facts.peakAltitudeM)} at the highest.`,
        `At ${end.timeS.toFixed(1)} s, at ${mph(last.airspeed).toFixed(0)} mph, its ${end.struck} went into the sand. The engine pushes back on the skids and on no other part, so the run ends here.`,
        ...range,
        context,
      ].filter((line) => line !== ""),
    };
  }
  const shortfallN = Math.max(0, last.weight - facts.peakLiftOnRailN);
  if (!facts.sustainedFlight) {
    const touchdown = facts.touchdown;
    return {
      title: "No launch",
      tone: "warn",
      stats,
      lines: [
        onRail
          ? `The Flyer ran the full ${ft(card.railLengthM)} of rail and left its end at ${mph(facts.railExitAirspeedMps).toFixed(0)} mph through the air, ${shortfallN.toFixed(0)} N short of its ${last.weight.toFixed(0)} N weight.`
          : `Its lift never carried its ${last.weight.toFixed(0)} N weight, and it came back down.`,
        facts.peakLiftAirborneN > 0
          ? onRail
            ? `Once off the rail, its nose dropping, its lift reached at most ${facts.peakLiftAirborneN.toFixed(0)} N.`
            : `In the air, its lift reached at most ${facts.peakLiftAirborneN.toFixed(0)} N.`
          : "",
        touchdown === null
          ? "It has not reached the sand."
          : onRail
            ? `Its skids came down ${touchdown.xM - card.railLengthM < 0.3 ? "right at the end of" : `${ft(touchdown.xM - card.railLengthM)} past`} the rail, sinking at ${touchdown.sinkRateMps.toFixed(1)} m/s, and slid ${ft(last.slidingDistance)} to rest.`
            : `Its skids came down ${ft(touchdown.xM)} out, sinking at ${touchdown.sinkRateMps.toFixed(1)} m/s, and slid ${ft(last.slidingDistance)} to rest.`,
        facts.strike ?? "",
        ...range,
        scenario === "kittyHawkDec17"
          ? "On the rail its nose points lower than in level flight: pull the canard about a third of the way. In less than about 15 mph of wind the rail is too short even so; the wind is set under Conditions."
          : "Change the mean headwind or try a repeatable gust sequence under Conditions to compare launches.",
        context,
      ].filter((line) => line !== ""),
    };
  }
  const landed = end !== null && "outcome" in end && end.outcome === "stopped";
  const sink = facts.touchdown?.sinkRateMps ?? 0;
  // The model has no structural failure, so a hard arrival is reported for what
  // the engine measured and no more.
  const hard = facts.touchdown !== null && sink > HARD_ARRIVAL_SINK_MPS;
  return {
    title: !landed ? "Flying" : hard ? "Down on the sand" : "Back on the sand",
    tone: !landed ? "info" : hard ? "warn" : "ok",
    stats,
    lines: [
      `${ft(facts.farthestM)} from the rail head and ${ft(facts.peakAltitudeM)} at the highest.`,
      landed ? `The flight ended ${end.timeS.toFixed(1)} s in, at rest on the sand.` : "",
      facts.railExitAirspeedMps > 0
        ? `Off the rail at ${mph(facts.railExitAirspeedMps).toFixed(0)} mph through the air with ${facts.peakLiftOnRailN.toFixed(0)} N of lift against ${last.weight.toFixed(0)} N of weight.`
        : "",
      facts.touchdown === null
        ? "Still in the air."
        : `Touched the sand ${airS.toFixed(1)} s ${onRail ? "after leaving the rail" : "after the start"}, sinking at ${sink.toFixed(1)} m/s.`,
      hard
        ? "That is a hard arrival. The skids had no shock travel beyond the wing's give, and this model does not check the structure."
        : "",
      facts.strike ?? "",
      ...range,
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
  onInput(input: PilotInput): void;
  onFly(): void;
  onAssist(on: boolean): void;
  onCamera(mode: CameraMode): void;
  onPause(on: boolean): void;
  onRestart(): void;
  /** Play the last flight back; show why it porpoised; fly its inputs again with the assist off. */
  onWatch(): void;
  onWhy(): void;
  onWithoutAssist(): void;
  /** Copy a link that repeats the last flight; false when the browser would not. */
  onCopyLink(): Promise<boolean>;
  onConditions(change: Omit<Launch, "assist">): void;
  onThrottle?(value: number): void;
  onLeverReleased?(released: boolean): void;
  onEngineCutout?(cut: boolean): void;
  onHeroWings?(enabled: boolean): void;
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
/** Elements whose arrow keys and Space belong to them: a slider steps, a radio chooses, a button presses. */
const FORM_CONTROL = "button, input, select, textarea, a[href]";
const LAUNCH_LABEL: Record<ScenarioKey, [string, string]> = {
  kittyHawkDec17: ["60 ft rail, 1903", "the sourced launch"],
  huffman1904Catapult: ["Derrick catapult, 1904", "30 m rail, a near-calm wind"],
  airborneTrim: ["Already flying", "15 m up at the trim speed"],
};
/** What to tell a first-time pilot to expect from each launch, on the model's own numbers. */
const EXPECT: Record<ScenarioKey, string> = {
  kittyHawkDec17:
    "The Flyer starts on the 60 ft launch rail and needs nearly all of it. Raise the nose a little as it gathers speed and it lifts off sooner; pull too far and its tail hits the sand.",
  huffman1904Catapult:
    "The catapult hands the Flyer about 33 mph at the end of a 30 m rail, in the near-calm air the Wrights had at Huffman Prairie. Left alone it flies for about half a minute with the assist, and for less than a second without.",
  airborneTrim: "You start already flying, at the speed the design trims to. Keeping it there is the exercise.",
};

function escapeHtml(s: string): string {
  return s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

/** One recorded flight beside what the engine makes of days like it. */
export function recordedBesideSimulated(id: number): string {
  const flight = december17.flights.practised.find((f) => f.id === id)!;
  const ft = (m: number): string => Math.round(feet(m)).toLocaleString("en-US");
  const [low, middle, high] = flight.distanceM as [number, number, number];
  return `${ft(flight.recordedDistanceM)} ft in ${flight.recordedDurationS} s that day. Simulated: ${ft(middle)} ft in the middle, eight in ten between ${ft(low)} and ${ft(high)} ft.`;
}

/** What a reader has to know about the simulated distances. */
export const SIMULATED_NOTE = ((): string => {
  const { practised, registered } = december17.flights;
  const shorter = practised.reduce((sum, f) => sum + Math.round(f.shorter * december17.days), 0);
  const longest = Math.max(...registered.map((f) => f.longestS));
  return (
    `Simulated: ${december17.days} flights each, without the assist, stopped after ${december17.limitS} s. Wind, gusts, engine power and pilot vary within what the records allow. ` +
    `${shorter} of the ${practised.length * december17.days} are shorter than the real one: against that wind the simulated aircraft gets forward more slowly than the Flyer did. ` +
    `These pilots have practised on this model. With textbook reactions none stayed up longer than ${longest.toFixed(0)} s.`
  );
})();

const ORIGIN_TABLE_HTML = `<details><summary><b>Subsystem origin table</b></summary><table><thead><tr><th>Part</th><th>Origin</th><th>Detail</th></tr></thead><tbody>${ORIGIN_ROWS.map(
  (r) =>
    `<tr><td>${escapeHtml(r.part)}</td><td>${escapeHtml(r.origin)}</td><td>${escapeHtml(r.detail)}</td></tr>`,
).join("")}</tbody></table><p>${escapeHtml(NOT_MODELLED_NOTE)}</p></details>`;

/** What the engine makes of quantities that others published, with the sources underneath. */
export const COMPARISONS_HTML = ((): string => {
  const rows = comparisons.rows as Comparison[];
  const sources = [...new Set(rows.map((r) => r.source))];
  const cell = (r: Comparison): string => {
    const notes = [kindNote(r), r.remark].filter((t) => t !== "").join(" ");
    return `${escapeHtml(r.quantity)}<sup>${sources.indexOf(r.source) + 1}</sup>${notes === "" ? "" : `<small>${escapeHtml(notes)}</small>`}`;
  };
  const value = (v: number | null, unit: string): string => (v === null ? "none" : escapeHtml(`${inShort(v)}${unit === "" ? "" : ` ${unit}`}`));
  const line = (r: Comparison): string =>
    `<tr><td>${cell(r)}</td><td>${value(r.reference, r.unit)}</td><td>${value(r.ours, r.unit)}</td><td>${difference(r)}</td></tr>`;
  const body = byPart(rows)
    .map(([part, of]) => `<tr><th colspan="4" scope="rowgroup">${escapeHtml(part)}</th></tr>${of.map(line).join("")}`)
    .join("");
  return (
    `<details class="comparisons"><summary><b>The engine beside published measurements</b></summary><table><thead><tr><th>Quantity</th><th>Published</th><th>Engine</th><th>Difference</th></tr></thead>` +
    `<tbody>${body}</tbody></table><ol>${sources.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ol></details>`
  );
})();

export const ABOUT_HTML = `
<p><b>How to fly.</b> <kbd>S</kbd> or <kbd>↓</kbd> pull the canard and raise the nose; <kbd>W</kbd> or <kbd>↑</kbd> push. <kbd>A</kbd> <kbd>D</kbd> or <kbd>←</kbd> <kbd>→</kbd> warp the wing, which banks and turns. The controls stay where you leave them; <kbd>Space</kbd> brings both back to the middle. The pads can be dragged with a finger or a mouse. <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> switch the camera, <kbd>P</kbd> pauses, <kbd>R</kbd> restarts, <kbd>M</kbd> mutes.</p>
<p><b>Solved every step</b> by FrankenSim's engine in your browser: a six-degree-of-freedom rigid body (fs-mbd), lifting surfaces with aeroelastic warp, linked twin-rudder and 3-D Kutta–Joukowski induced drag &amp; adverse yaw (fs-wing), two dynamic-inflow propellers (fs-airscrew) whose slipstream blows over the wings and is slowed by them, thermodynamic moist-air density and viscosity (fs-material), plus launch-rail/sand contact and airframe parasite drag composed into one coupled system (fs-system). The Lab shows its probes and its energy ledger.</p>
<p><b>Declared in the card, not computed:</b> ambient temperature, barometric pressure and humidity, the inertia tensor, rail and sand stiffness and friction, the mean wind, and the propeller-shaft inertia.</p>
<p><b>Every number here is Estimated:</b> it comes from this model of the brothers' aircraft, not from a measurement of one. What the model makes of quantities that were measured is in the table below.</p>
${COMPARISONS_HTML}
<p><b>Where the numbers are rougher.</b> Past the stall the wing is a separated flat plate, and a propeller that meets the air from behind, on a machine blown backwards or tumbling, works by the average of measured rotors in descent: both flows are unsteady, and only their mean is here. Where a step does not close at its full length the engine takes shorter ones, and the page says that the flight runs slowly. If no step closed, the page would say that the engine stopped and draw nothing past that point.</p>
<p><b>Near the sand</b> the vortex lattice includes dynamic world-frame ground effect when enabled by the engine card (increasing lift and reducing induced drag). Conditions can add repeatable gusts using an estimated coastal wind model (fs-atmo). The Lab shows the applied wind in all three directions, and the flag, sand, grass, smoke and sea are drawn from it.</p>
<p><b>Model limits.</b> The thinning of the air with height and the wing's downwash at the propellers are omitted, and nothing on the aircraft ever breaks. Two more things are left out unless Conditions switches them on: the air that moves with the wings (added mass), and the sand's push on wing tips, canard and propellers. Without that push the sand holds up the skids and nothing else, and the run ends when another part reaches it.</p>
<p class="about-assist">${assistText(null)}</p>
${ORIGIN_TABLE_HTML}`;

export interface Hud {
  /** Mix the devices for one frame, send a changed command to the engine, and draw the controls. */
  frame(dtS: number, appliedCanardRad: number | null, trimCanardRad: number): void;
  setCard(card: CardInfo, scenario: ScenarioKey): void;
  /** Show the launch's headwind and physics switches in the Conditions panel. */
  setWind(
    headwindMps: number,
    gustSeed: bigint | null,
    opts?: Pick<
      Launch,
      "slipstream" | "throttle" | "mechanicalCanard" | "boundaryLayerWind" | "airframeStrikes" | "realisticEngine" | "addedMass"
    >,
  ): void;
  /** Show the launch's aircraft in the Conditions panel. */
  setDesign(design: Design): void;
  /** Reflect whether the Smithsonian 3-D wing scan skin is enabled. */
  setHeroWings?(enabled: boolean): void;
  /** The engine would not build this aircraft: open the Conditions panel at it, with the reason. */
  showUnflyable(design: Design, reason: string): void;
  update(snapshot: FlightSnapshot, stepMs: number, linkage?: LinkageProbes): void;
  /** The invitation. `shared` says what the address held: a flight to repeat, or one that could not be read. */
  showWelcome(scenario: ScenarioKey, shared: "flight" | "unreadable" | null): void;
  /** A flight begins, flown by the pilot or, `recorded`, by the inputs of an earlier one. */
  showRun(scenario: ScenarioKey, recorded: boolean): void;
  /** The flight is over. `report` is what its nose and elevator did, null for one too short to read; `note` says how a repeat compares. */
  showResult(record: FlightRecord, report: PorpoiseReport | null, note: string | null): void;
  /** Leave the result for the replay, whose controls the pads then show. */
  showReplay(): void;
  /** Bring the last result back. */
  returnToResult(): void;
  /** The input a recorded flight or a replay stands at. */
  setRecordedInput(input: PilotInput): void;
  /**
   * A panel of the page's own, closed like the others. The result's button opens it, or with `tool` a button of
   * its own in the toolbar, which says when it opens.
   */
  addPanel(panel: HTMLElement, tool?: { icon: IconName; label: string; onOpen(): void }): { open(): void };
  showFatal(message: string): void;
  /** `stabilizer`: what the assist is on this aircraft. */
  setAssist(on: boolean, stabilizer: boolean): void;
  setCamera(mode: CameraMode): void;
  setPaused(on: boolean): void;
  resetControls(): void;
}

interface PadParts {
  pad: HTMLElement;
  track: HTMLElement;
  knob: HTMLElement;
  applied: HTMLElement;
  horizontal: boolean;
}

export function createHud(root: HTMLElement, handlers: HudHandlers, aircraft: DesignControls): Hud {
  let card: CardInfo | null = null;
  let scenario: ScenarioKey = "kittyHawkDec17";
  let trimCanardRad = 0;
  let controls: ControlState = NEUTRAL_CONTROLS;
  let canardPad: number | null = null;
  let warpPad: number | null = null;
  let paused = false;
  /** Welcome card, a flight in progress, or after one: the flight keys act only in a flight. */
  let phase: "welcome" | "run" | "over" | "replay" = "welcome";
  /** The controls of a recorded flight, shown in place of the pilot's; null while the pilot flies. */
  let recordedInput: PilotInput | null = null;
  let welcomed = false;
  let lastSent = { canard: NaN, warp: NaN };
  let lastOutcome = "";
  let lastRateText = "";
  /** The engine's rate against real time, smoothed over about a fifth of a second. */
  let rateEma = Number.NaN;
  /** How much of the asked step the engine takes, smoothed the same way. */
  let shareEma = 1;
  const heldKeys = new Set<string>();
  const lastText = new Map<HTMLElement, string>();
  /** Where each knob and marker was last placed, so an unchanged control writes no style. */
  const lastPlace = new Map<HTMLElement, string>();
  /** A touch screen drives the pads with fingers; a mouse or a trackpad mostly drives the keys. */
  const coarse = typeof window.matchMedia === "function" && window.matchMedia("(pointer: coarse)").matches;
  root.dataset.pointer = coarse ? "coarse" : "fine";
  const PAD_HINT = coarse
    ? { "pad-warp": "drag right = right wing down", "pad-elevator": "drag down = pull = nose up" }
    : { "pad-warp": "drag, or A and D", "pad-elevator": "drag, or S pull and W push" };
  const HINT = coarse
    ? "Drag the right pad down to lift the nose. Touch a control at any time."
    : "Hold S or ↓ to lift the nose. The lever stays where you leave it; Space brings it back.";

  const put = (el: HTMLElement, text: string): void => {
    if (lastText.get(el) !== text) {
      lastText.set(el, text);
      el.textContent = text;
    }
  };

  // ---- top bar ----
  const brandPlace = h("span", {}, SCENARIO_INFO[scenario].title);
  const brand = h("div", { class: "chip brand" }, h("b", {}, "FIRST FLIGHT"), brandPlace);
  const readout = (label: string, unit: string): { num: HTMLElement; el: HTMLElement } => {
    // The number has an element of its own: updating it must not erase the unit beside it.
    const num = h("span", { class: "num" }, "—");
    return { num, el: h("div", { class: "readout" }, h("dt", {}, label), h("dd", {}, num, h("small", {}, unit))) };
  };
  const airspeed = readout("Airspeed", "mph");
  const height = readout("Height", "ft");
  const distance = readout("Distance", "ft");
  const time = readout("Time", "s");
  const engine = readout("Engine", "rpm");
  const readouts = h(
    "dl",
    { class: "chip readouts", title: ESTIMATED_NOTE },
    airspeed.el,
    height.el,
    distance.el,
    time.el,
    engine.el,
  );
  const statusText = h("span", {}, "Ready");
  const rateText = h("span", { class: "rate" }, "");
  const rangeText = h("span", { class: "range" }, "");
  // Announced as it changes: the outcome is the one line a pilot who cannot see the scene needs.
  const status = h(
    "div",
    { class: "chip status", role: "status", "data-outcome": "on-rail" },
    h("span", { class: "dot" }),
    statusText,
    rangeText,
    rateText,
  );

  const cameraLabel: Record<CameraMode, string> = { arrival: "Chase", chase: "Chase", pilot: "Pilot", ground: "Ground" };
  const CAMERA_ICON: Record<CameraMode, IconName> = { arrival: "chase", chase: "chase", pilot: "pilot", ground: "ground" };
  const CAMERA_TITLE: Record<CameraMode, string> = {
    arrival: "Chase",
    chase: "Chase: behind the Flyer (1)",
    pilot: "Pilot: from the wing (2)",
    ground: "Ground: from the sand (3)",
  };
  const cameraButtons = new Map<CameraMode, HTMLButtonElement>();
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Camera" });
  for (const mode of ["chase", "pilot", "ground"] as CameraMode[]) {
    const button = toolButton(CAMERA_ICON[mode], cameraLabel[mode], {
      "aria-pressed": String(mode === "chase"),
      title: CAMERA_TITLE[mode],
    });
    button.addEventListener("click", () => {
      handlers.onCamera(mode);
    });
    cameraButtons.set(mode, button);
    seg.append(button);
  }
  const assistButton = toolButton("assist", "Assist on", {
    "aria-pressed": "true",
    title: "Pitch damper: holds the nose for you once you are off the launch rail. Tuned by hand for this model, not a historical pilot.",
  });
  // Its label stays on phones: an icon alone would not say what it does.
  assistButton.classList.add("keep-label");
  assistButton.addEventListener("click", () => {
    handlers.onAssist(assistButton.getAttribute("aria-pressed") !== "true");
  });
  const soundButton = toolButton("sound", "Sound on", { "aria-pressed": "true", title: "Engine and wind sound (M)" });
  const setSound = (on: boolean): void => {
    soundButton.setAttribute("aria-pressed", String(on));
    setTool(soundButton, on ? "sound" : "muted", on ? "Sound on" : "Muted");
  };
  soundButton.addEventListener("click", () => {
    setSound(handlers.onToggleSound());
  });
  const pauseButton = toolButton("pause", "Pause", { title: "Pause the flight (P)" });
  pauseButton.addEventListener("click", () => {
    if (phase === "run") {
      handlers.onPause(!paused);
    }
  });
  const restartButton = toolButton("restart", "Restart", { title: "Start the same launch again (R)" });
  restartButton.addEventListener("click", () => {
    handlers.onRestart();
  });
  // Phones fold the four least-used buttons into a menu, so the bar stays two rows.
  const menuButton = toolButton("menu", "Menu", { "aria-expanded": "false", "aria-haspopup": "true" });
  menuButton.classList.add("menu");
  menuButton.addEventListener("click", () => {
    menuButton.setAttribute("aria-expanded", String(menuButton.getAttribute("aria-expanded") !== "true"));
  });
  const more = h("span", { class: "more" });
  more.append(soundButton);
  const actions = h("div", { class: "chip actions" }, seg, assistButton, pauseButton, restartButton, menuButton, more);
  document.addEventListener("pointerdown", (e: PointerEvent) => {
    if (menuButton.getAttribute("aria-expanded") === "true" && e.target instanceof Node && !actions.contains(e.target)) {
      menuButton.setAttribute("aria-expanded", "false");
    }
  });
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

  // ---- cards, built first because panels open over them ----
  const welcomeFly = h("button", { type: "button", class: "primary" }, "Take the controls");
  welcomeFly.addEventListener("click", () => {
    handlers.onFly();
  });
  const welcomeConditions = h("button", { type: "button" }, "Conditions");
  const welcomeSub = h("p", { class: "sub" }, "");
  const welcomeShared = h("p", { class: "shared", hidden: true }, "");
  const kbd = (key: string): HTMLElement => h("kbd", {}, key);
  const welcome = h(
    "section",
    { class: "card", "aria-label": "Welcome" },
    // The body scrolls on a short screen; the button row under it always shows.
    h(
      "div",
      { class: "card-body" },
      h("h1", {}, "First Flight"),
      welcomeSub,
      welcomeShared,
      h(
        "p",
        {},
        "You are Wilbur Wright, prone on the lower wing. The engine is at full power, the machine is unstable in pitch, and it is yours to hold.",
      ),
      h(
        "p",
        { class: "keys only-fine" },
        kbd("S"),
        kbd("↓"),
        " pull: nose up · ",
        kbd("W"),
        kbd("↑"),
        " push · ",
        kbd("A"),
        kbd("D"),
        " wing warp: bank and turn · ",
        kbd("Space"),
        " recentre",
      ),
      h("p", { class: "keys only-coarse" }, "Drag the right pad down to lift the nose, the left pad sideways to bank."),
      h("p", { class: "expect" }, EXPECT[scenario]),
    ),
    h("div", { class: "row" }, welcomeFly, welcomeConditions),
  );
  welcome.hidden = true;
  root.append(welcome);

  const resultTitle = h("h2", {}, "");
  const resultStats = h("dl", { class: "stats" });
  const resultLines = h("div", {});
  const resultAgain = h("button", { type: "button", class: "primary" }, "Fly again");
  resultAgain.addEventListener("click", () => {
    handlers.onRestart();
  });
  const resultConditions = h("button", { type: "button" }, "Change conditions");
  const resultWatch = h("button", { type: "button" }, "Watch it again");
  resultWatch.addEventListener("click", () => {
    handlers.onWatch();
  });
  const resultWhy = h("button", { type: "button" }, WHY_LABEL);
  resultWhy.addEventListener("click", () => {
    handlers.onWhy();
  });
  const LINK_LABEL = "Copy a link to this flight";
  const resultLink = h("button", { type: "button" }, LINK_LABEL);
  resultLink.addEventListener("click", () => {
    void handlers.onCopyLink().then((copied) => {
      resultLink.textContent = copied ? "Link copied" : "Copy it from the address bar";
    });
  });
  const resultWithout = h("button", { type: "button" }, "Fly the same inputs without it");
  resultWithout.addEventListener("click", () => {
    handlers.onWithoutAssist();
  });
  const assistShareText = h("span", {}, "");
  const resultAssist = h("p", { class: "assist-share", hidden: true }, assistShareText, " ", resultWithout);
  const resultNote = h("p", { class: "shared", hidden: true }, "");
  const result = h(
    "section",
    { class: "card", "aria-label": "Flight over" },
    h("div", { class: "card-body" }, resultTitle, resultNote, resultStats, h("p", { class: "sub" }, ESTIMATED_NOTE), resultAssist, resultLines),
    h("div", { class: "row" }, resultAgain, resultWatch, resultWhy, resultLink, resultConditions),
  );
  result.hidden = true;
  root.append(result);

  const fatalText = h("span", {});
  const fatal = h("div", { class: "fatal", role: "alert", hidden: true }, h("b", {}, "The engine stopped. "), fatalText);
  root.append(fatal);

  // ---- side panels ----
  // One panel is open at a time. While one is open the card it would cover is
  // hidden, and it returns, with the focus, when the panel closes.
  const panels: HTMLElement[] = [];
  const toggleButtons: HTMLButtonElement[] = [];
  const toggles = new Map<HTMLElement, HTMLButtonElement>();
  let covered: HTMLElement | null = null;
  let panelOpener: HTMLElement | null = null;
  const hidePanels = (): boolean => {
    let any = false;
    for (const p of panels) {
      any = any || !p.hidden;
      p.hidden = true;
    }
    for (const b of toggleButtons) {
      b.setAttribute("aria-expanded", "false");
    }
    menuButton.setAttribute("aria-expanded", "false");
    return any;
  };
  const onScreen = (el: HTMLElement | null): el is HTMLElement =>
    el !== null && el.isConnected && el.getClientRects().length > 0;
  const closePanels = (): void => {
    const wasOpen = hidePanels();
    const back = covered;
    const opener = panelOpener;
    covered = null;
    panelOpener = null;
    if (back !== null) {
      back.hidden = false;
    }
    if (wasOpen) {
      // Back to what opened the panel; on a phone that button may be folded away, then to its menu.
      if (onScreen(opener)) {
        opener.focus({ preventScroll: true });
      } else if (onScreen(menuButton)) {
        menuButton.focus({ preventScroll: true });
      }
    }
  };
  const openPanel = (panel: HTMLElement, opener: HTMLElement): void => {
    hidePanels();
    if (covered === null) {
      covered = !welcome.hidden ? welcome : !result.hidden ? result : null;
    }
    if (covered !== null) {
      covered.hidden = true;
    }
    panelOpener = opener;
    // Nothing floats over the panel: the first-flight hint steps aside.
    hideHint();
    panel.hidden = false;
    toggles.get(panel)?.setAttribute("aria-expanded", "true");
    if (panel === conditionsPanel) aircraft.opened();
  };
  /** A start or a restart opens clean: no panel, and no card waiting to come back. */
  const dismissPanels = (): void => {
    hidePanels();
    covered = null;
    panelOpener = null;
  };
  const panelButton = (name: IconName, label: string, panel: HTMLElement): HTMLButtonElement => {
    const button = toolButton(name, label, { "aria-expanded": "false" });
    button.addEventListener("click", () => {
      if (panel.hidden) {
        openPanel(panel, button);
      } else {
        closePanels();
      }
    });
    toggleButtons.push(button);
    toggles.set(panel, button);
    more.append(button);
    return button;
  };

  const labFields = new Map<string, HTMLElement>();
  const labList = h("dl", { class: "facts" });
  for (const [key, label] of [
    ["wind", "Wind · north, east, down"],
    ["ground", "Lattice ground effect"],
    ["lift", "Wing and canard lift"],
    ["drag", "Drag"],
    ["thrust", "Propeller thrust"],
    ["propTorque", "Propeller load torque"],
    ["alpha", "Angle of attack"],
    ["beta", "Sideslip"],
    ["canard", "Canard deflection"],
    ["canardHinge", "Canard hinge moment"],
    ["canardForce", "Pilot lever force"],
    ["warp", "Wing warp"],
    ["railNormal", "Launch-rail force"],
    ["skidNormal", "Sand force on the skids"],
    ["skidFriction", "Sand friction"],
    ["slide", "Skid slide"],
    ["impact", "Airframe / propeller impact"],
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
    h("p", {}, `Every line is a probe of the coupled system (fs-system) at its last accepted step. ${ESTIMATED_NOTE}`),
    labList,
  );
  panels.push(lab);

  const windInput = h("input", {
    type: "range",
    min: "0",
    max: "35",
    step: "0.5",
    value: "21",
    "aria-label": "Headwind in miles per hour",
  }) as HTMLInputElement;
  const windValue = h("span", {}, "21 mph");
  windInput.addEventListener("input", () => {
    windValue.textContent = `${windInput.value} mph`;
  });
  const gustInput = h("input", {
    type: "text", inputmode: "numeric", maxlength: "20", placeholder: "Steady wind",
  });
  gustInput.addEventListener("input", () => gustInput.setCustomValidity(""));

  const throttleInput = h("input", {
    type: "range",
    min: "0",
    max: "100",
    step: "5",
    value: "100",
    "aria-label": "Engine throttle percent",
  }) as HTMLInputElement;
  const throttleValue = h("span", {}, "100%");
  throttleInput.addEventListener("input", () => {
    throttleValue.textContent = `${throttleInput.value}%`;
    handlers.onThrottle?.(Number(throttleInput.value) / 100);
  });

  const washSelect = h(
    "select",
    { "aria-label": "Air from the propellers" },
    h("option", { value: "reciprocal" }, "Acts on the wings, and the wings on the propellers"),
    h("option", { value: "prescribed" }, "Acts on the wings only"),
    h("option", { value: "disabled" }, "Left out"),
  ) as HTMLSelectElement;

  const mechCanardCheck = h("input", { type: "checkbox" }) as HTMLInputElement;
  const blWindCheck = h("input", { type: "checkbox" }) as HTMLInputElement;
  const strikesCheck = h("input", { type: "checkbox" }) as HTMLInputElement;
  const realisticEngineCheck = h("input", { type: "checkbox" }) as HTMLInputElement;
  const addedMassCheck = h("input", { type: "checkbox" }) as HTMLInputElement;
  const heroWingsCheck = h("input", { type: "checkbox" }) as HTMLInputElement;
  heroWingsCheck.checked = true;
  heroWingsCheck.addEventListener("change", () => {
    handlers.onHeroWings?.(heroWingsCheck.checked);
  });
  const releaseLeverBtn = h("button", { type: "button", hidden: true }, "Let go of the canard lever");
  const cutEngineBtn = h("button", { type: "button", hidden: true }, "Stop the engine in flight");
  let engineCutState = false;
  const syncEngineCutBtn = (): void => {
    cutEngineBtn.setAttribute("aria-pressed", String(engineCutState));
    cutEngineBtn.textContent = engineCutState ? "Start the engine again" : "Stop the engine in flight";
  };
  cutEngineBtn.addEventListener("click", () => {
    engineCutState = !engineCutState;
    syncEngineCutBtn();
    handlers.onEngineCutout?.(engineCutState);
  });
  let leverReleasedState = false;
  const syncReleaseBtn = (): void => {
    releaseLeverBtn.setAttribute("aria-pressed", String(leverReleasedState));
    releaseLeverBtn.textContent = leverReleasedState ? "Take the canard lever again" : "Let go of the canard lever";
  };
  releaseLeverBtn.addEventListener("click", () => {
    leverReleasedState = !leverReleasedState;
    syncReleaseBtn();
    handlers.onLeverReleased?.(leverReleasedState);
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
    const seedText = gustInput.value.trim();
    const gustSeed = parseGustSeed(seedText);
    if (seedText !== "" && gustSeed === null) {
      gustInput.setCustomValidity("Enter a whole number from 0 to 18446744073709551615, or leave it empty.");
      gustInput.reportValidity();
      return;
    }
    if (aircraft.refusal() !== null) {
      // The reason stands below the sliders.
      aircraft.element.scrollIntoView({ block: "end" });
      return;
    }
    const chosen = [...launchRadios.entries()].find(([, input]) => input.checked)?.[0] ?? "kittyHawkDec17";
    const headwindMps = Number(windInput.value) / MPS_TO_MPH;
    const slipstream = washSelect.value as SlipstreamMode;
    const throttle = Number(throttleInput.value) / 100;
    const nextConditions: Omit<Launch, "assist"> = {
      scenario: chosen,
      headwindMps,
      gustSeed,
      design: aircraft.design(),
    };
    if (slipstream !== "reciprocal") nextConditions.slipstream = slipstream;
    if (throttle !== 1) nextConditions.throttle = throttle;
    if (mechCanardCheck.checked) nextConditions.mechanicalCanard = true;
    if (blWindCheck.checked) nextConditions.boundaryLayerWind = true;
    if (strikesCheck.checked) nextConditions.airframeStrikes = true;
    if (realisticEngineCheck.checked) nextConditions.realisticEngine = true;
    if (addedMassCheck.checked) nextConditions.addedMass = true;
    leverReleasedState = false;
    syncReleaseBtn();
    releaseLeverBtn.hidden = !mechCanardCheck.checked;
    engineCutState = false;
    syncEngineCutBtn();
    cutEngineBtn.hidden = !realisticEngineCheck.checked;
    dismissPanels();
    handlers.onConditions(nextConditions);
  });
  const theFour = h("details", { class: "the-four" }, h("summary", {}, "The four flights of 17 December 1903"));
  for (const flight of RECORDED) {
    const button = h("button", { type: "button" }, `Fly in the wind of flight ${flight.id}`);
    button.addEventListener("click", () => {
      dismissPanels();
      handlers.onConditions(visitorLaunch(flight));
    });
    theFour.append(h("p", {}, h("b", {}, `${flight.pilot}, ${flight.left}. `), recordedBesideSimulated(flight.id)), button);
  }
  theFour.append(h("p", {}, SIMULATED_NOTE));
  const conditionsPanel = h(
    "aside",
    { class: "panel", hidden: true, "aria-label": "Conditions" },
    h("h3", {}, "Conditions"),
    theFour,
    h("label", {}, "Mean headwind: ", windValue),
    windInput,
    h("label", {}, "Engine throttle: ", throttleValue),
    throttleInput,
    h("label", {}, "Air from the propellers", washSelect),
    h("label", { class: "radio" }, blWindCheck, h("span", {}, "Less wind near the sand, with turbulence")),
    h("label", { class: "radio" }, mechCanardCheck, h("span", {}, "The canard on its real hinge, moved by a cable that stretches and rubs")),
    releaseLeverBtn,
    h("label", { class: "radio" }, strikesCheck, h("span", {}, "The sand pushes back on wing tips, canard and propellers")),
    h("label", { class: "radio" }, realisticEngineCheck, h("span", {}, "The 1903 engine's own torque, and what the chains lose")),
    cutEngineBtn,
    h("label", { class: "radio" }, addedMassCheck, h("span", {}, "The air that has to move with the aircraft adds to its inertia")),
    h("label", { class: "radio" }, heroWingsCheck, h("span", {}, "Wings drawn from the Smithsonian's scan of the 1903 Flyer (the picture only)")),
    h("label", {}, "Gusts, by number (optional)", gustInput),
    h("p", {}, "A number such as 19031217 brings the same gusts every time, from an estimate of the wind at Kitty Hawk. Leave it empty for steady wind."),
    launchSet,
    aircraft.element,
    h("p", {}, "Applying builds a new aircraft and starts it at once."),
    applyButton,
  );
  panels.push(conditionsPanel);
  welcomeConditions.addEventListener("click", () => {
    openPanel(conditionsPanel, welcomeConditions);
  });
  resultConditions.addEventListener("click", () => {
    openPanel(conditionsPanel, resultConditions);
  });
  const about = h("aside", { class: "panel", hidden: true, "aria-label": "About this model" }, h("h3", {}, "About this model"));
  about.innerHTML = ABOUT_HTML;
  panels.push(about);
  root.append(lab, conditionsPanel, about);
  panelButton("lab", "Lab", lab);
  panelButton("conditions", "Conditions", conditionsPanel);
  panelButton("about", "About", about);

  // ---- controls ----
  const hint = h("div", { class: "hint", hidden: true }, HINT);
  root.append(hint);
  let hintTimer = 0;
  const showHint = (): void => {
    window.clearTimeout(hintTimer);
    hint.classList.remove("leaving");
    hint.hidden = false;
    hintTimer = window.setTimeout(hideHint, 9000);
  };
  const hideHint = (): void => {
    window.clearTimeout(hintTimer);
    if (hint.hidden || hint.classList.contains("leaving")) {
      return;
    }
    hint.classList.add("leaving");
    hintTimer = window.setTimeout(() => {
      hint.hidden = true;
      hint.classList.remove("leaving");
    }, 550);
  };
  // A restart under the thumb on a touch screen, where the bar is out of reach.
  const toolsRestart = toolButton("restart", "Restart", { title: "Start the same launch again (R)" });
  toolsRestart.addEventListener("click", () => {
    handlers.onRestart();
  });
  const tools = h("div", { class: "center-tools", hidden: true }, toolsRestart);
  root.append(tools);

  const makePad = (cls: "pad-warp" | "pad-elevator", label: string, onMove: (v: number | null) => void): PadParts => {
    const knob = h("div", { class: "knob" });
    const applied = h("div", { class: "applied" });
    const track = h("div", { class: "track" }, applied, knob);
    const pad = h(
      "div",
      { class: `pad ${cls}`, role: "slider", tabindex: "0", "aria-label": label, "aria-valuemin": "-1", "aria-valuemax": "1", "aria-valuenow": "0" },
      track,
      h("div", { class: "pad-name" }, label),
      h("div", { class: "pad-hint" }, PAD_HINT[cls]),
    );
    const valueAt = (e: PointerEvent): number => {
      const r = track.getBoundingClientRect();
      const across = cls === "pad-warp" ? (e.clientX - r.left) / r.width : (e.clientY - r.top) / r.height;
      return clampUnit(across * 2 - 1);
    };
    const active = new Set<number>();
    // The track takes the presses, not the whole pad: a press on the label must not read as full travel.
    track.addEventListener("pointerdown", (e: PointerEvent) => {
      e.preventDefault();
      track.setPointerCapture(e.pointerId);
      active.add(e.pointerId);
      hideHint();
      onMove(valueAt(e));
    });
    track.addEventListener("pointermove", (e: PointerEvent) => {
      if (active.has(e.pointerId)) {
        onMove(valueAt(e));
      }
    });
    const end = (e: PointerEvent): void => {
      // The pad is released when its last finger leaves it.
      if (active.delete(e.pointerId) && active.size === 0) {
        onMove(null);
      }
    };
    track.addEventListener("pointerup", end);
    track.addEventListener("pointercancel", end);
    track.addEventListener("lostpointercapture", end);
    return { pad, track, knob, applied, horizontal: cls === "pad-warp" };
  };
  const elevator = makePad("pad-elevator", "Canard", (v) => {
    canardPad = v;
  });
  const warp = makePad("pad-warp", "Wing warp", (v) => {
    warpPad = v;
  });
  const pads = h("div", { class: "pads", hidden: true }, warp.pad, elevator.pad);
  root.append(pads);

  window.addEventListener("keydown", (e: KeyboardEvent) => {
    // Browser and system shortcuts are theirs: reload, print, the tab keys.
    if (e.metaKey || e.ctrlKey || e.altKey) {
      return;
    }
    if (e.target === gustInput && e.code !== "Escape") return;
    const onControl = e.target instanceof Element && e.target.closest(FORM_CONTROL) !== null;
    if (CONTROL_KEYS.has(e.code)) {
      // Arrows and Space belong to a focused slider, radio or button; the aircraft does not take them.
      if (onControl && (e.code.startsWith("Arrow") || e.code === "Space")) {
        return;
      }
      heldKeys.add(e.code);
      if (phase === "welcome") {
        return;
      }
      hideHint();
      if (e.code.startsWith("Arrow") || e.code === "Space") {
        e.preventDefault();
      }
      return;
    }
    if (e.repeat) {
      return;
    }
    if (e.code === "KeyR" && phase !== "welcome") {
      handlers.onRestart();
    } else if (e.code === "KeyP" && phase === "run") {
      handlers.onPause(!paused);
    } else if (e.code === "KeyM") {
      setSound(handlers.onToggleSound());
    } else if (e.code === "Escape") {
      // One Escape closes one thing: with a panel open, a replay under it goes on.
      if (panels.some((p) => !p.hidden)) e.stopImmediatePropagation();
      closePanels();
    } else if (e.code in CAMERA_KEYS && phase !== "welcome") {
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
  const place = (p: PadParts, size: number, own: number, el: HTMLElement, value: number): void => {
    const span = Math.max(0, size - own - 4);
    const at = ((clampUnit(value) + 1) / 2) * span + 2;
    const along = `${at}px`;
    const [left, top]: [string, string] = p.horizontal ? [along, "50%"] : ["50%", along];
    const key = `${left}|${top}`;
    if (lastPlace.get(el) === key) {
      return;
    }
    lastPlace.set(el, key);
    el.style.left = left;
    el.style.top = top;
    el.style.margin = `${-own / 2}px 0 0 ${-own / 2}px`;
  };
  const drawKnobs = (canard: number, warpValue: number, appliedNorm: number): void => {
    // Both pads are measured before either is written, so no frame pays for a second layout.
    const e = { size: elevator.horizontal ? elevator.track.clientWidth : elevator.track.clientHeight, knob: elevator.knob.offsetWidth, mark: elevator.applied.offsetWidth };
    const w = { size: warp.horizontal ? warp.track.clientWidth : warp.track.clientHeight, knob: warp.knob.offsetWidth, mark: warp.applied.offsetWidth };
    // The brass marker is the deflection the engine applied (trim and damper included).
    place(elevator, e.size, e.knob, elevator.knob, canard);
    place(elevator, e.size, e.mark, elevator.applied, appliedNorm);
    place(warp, w.size, w.knob, warp.knob, warpValue);
    place(warp, w.size, w.mark, warp.applied, warpValue);
  };
  const setSliderValue = (p: PadParts, v: number): void => {
    const text = v.toFixed(3);
    if (p.pad.getAttribute("aria-valuenow") !== text) {
      p.pad.setAttribute("aria-valuenow", text);
    }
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
      if (phase === "welcome") {
        return;
      }
      if (recordedInput !== null) {
        const offset = appliedCanard === null ? 0 : (appliedCanard - trimCanardRad) / CANARD_OFFSET_FULL_RAD;
        drawKnobs(recordedInput.canard / CONTROL_STEPS, recordedInput.warp / CONTROL_STEPS, offset);
        return;
      }
      if (controls.canard !== lastSent.canard || controls.warp !== lastSent.warp) {
        lastSent = { canard: controls.canard, warp: controls.warp };
        handlers.onInput(engineInput(controls));
      }
      const appliedNorm = appliedCanard === null ? 0 : (appliedCanard - trimCanardRad) / CANARD_OFFSET_FULL_RAD;
      drawKnobs(controls.canard, controls.warp, appliedNorm);
      setSliderValue(elevator, controls.canard);
      setSliderValue(warp, controls.warp);
    },
    setDesign(design) {
      aircraft.set(design);
    },
    setHeroWings(enabled) {
      heroWingsCheck.checked = enabled;
    },
    showUnflyable(design, reason) {
      aircraft.set(design);
      aircraft.refused(design, reason);
      openPanel(conditionsPanel, toggles.get(conditionsPanel) ?? conditionsPanel);
      aircraft.element.scrollIntoView({ block: "end" });
    },
    setCard(info, key) {
      card = info;
      assistButton.title = assistText(info.assist);
      const aboutAssist = about.querySelector(".about-assist");
      if (aboutAssist !== null) {
        aboutAssist.textContent = assistText(info.assist);
      }
      scenario = key;
      put(brandPlace, SCENARIO_INFO[key].title);
    },
    setWind(headwindMps, gustSeed, opts) {
      gustInput.value = gustSeed?.toString() ?? "";
      const mphText = (headwindMps * MPS_TO_MPH).toFixed(1).replace(/\.0$/, "");
      windInput.value = mphText;
      // The slider steps by half a mile an hour and rounds what it is given, as a link's wind may not be: the
      // label says where the slider stands, which is also what Apply and fly will build.
      const shown = windInput.value;
      windValue.textContent = `${shown} mph`;
      if (opts !== undefined) {
        const pct = Math.round((opts.throttle ?? 1) * 100);
        throttleInput.value = String(pct);
        throttleValue.textContent = `${pct}%`;
        washSelect.value = opts.slipstream ?? "reciprocal";
        mechCanardCheck.checked = Boolean(opts.mechanicalCanard);
        blWindCheck.checked = Boolean(opts.boundaryLayerWind);
        strikesCheck.checked = Boolean(opts.airframeStrikes);
        realisticEngineCheck.checked = Boolean(opts.realisticEngine);
        addedMassCheck.checked = Boolean(opts.addedMass);
        leverReleasedState = false;
        syncReleaseBtn();
        releaseLeverBtn.hidden = !mechCanardCheck.checked;
        engineCutState = false;
        syncEngineCutBtn();
        cutEngineBtn.hidden = !realisticEngineCheck.checked;
      }
    },
    update(s, stepMs, linkage) {
      const v = valueTexts(s);
      put(airspeed.num, v.airspeed);
      put(height.num, v.height);
      put(distance.num, v.distance);
      put(time.num, v.time);
      put(engine.num, v.engine);
      if (lastOutcome !== s.outcome) {
        lastOutcome = s.outcome;
        status.dataset.outcome = s.outcome;
        put(statusText, outcomeLabel(s.outcome));
      }
      put(rangeText, phase === "over" ? "" : rangeWarning(s, card));
      // A frame that lands after the flight is over says nothing about how fast the engine ran.
      if (phase !== "over") {
        // The step the engine accepted against the time it took. Smoothed and read
        // to a twentieth, so one shortened step does not flash a slower device.
        const rate = stepMs > 0 ? s.dtAccepted / (stepMs / 1000) : 1;
        rateEma = Number.isNaN(rateEma) ? rate : 0.85 * rateEma + 0.15 * rate;
        shareEma = 0.85 * shareEma + 0.15 * (s.dtAccepted / STEP_S);
        const shownRate = Math.round(rateEma * 20) / 20;
        const shortSteps = shareEma < 0.9;
        if (rateLabel(shownRate, shortSteps) !== lastRateText) {
          lastRateText = rateLabel(shownRate, shortSteps);
          const [before, value, after] = rateParts(shownRate, shortSteps);
          // The long wording is trimmed to "0.80× real time" where the bar is a phone's width.
          rateText.replaceChildren(
            ...(lastRateText === ""
              ? []
              : [
                  h("span", { class: "rate-long" }, before),
                  value,
                  h("span", { class: "rate-long" }, after),
                ]),
          );
        }
      }
      const f = (key: string, text: string): void => {
        const dd = labFields.get(key);
        if (dd !== undefined) {
          put(dd, text);
        }
      };
      f("lift", `${s.lift.toFixed(0)} N`);
      f("wind", `${s.windNed.map((v) => v.toFixed(2)).join(", ")} m/s`);
      f("ground", card?.groundEffect == null ? "Unreported" : card.groundEffect ? "On" : "Off");
      f("drag", `${s.drag.toFixed(0)} N`);
      f("thrust", `${s.thrust.toFixed(0)} N`);
      f("propTorque", `${s.propTorque.toFixed(1)} N·m`);
      f("alpha", `${degrees(s.alpha).toFixed(1)}°`);
      f("beta", `${degrees(s.beta).toFixed(1)}°`);
      f("canard", `${degrees(s.canardApplied).toFixed(1)}°${s.assistActive ? " (damper correcting)" : ""}`);
      f("canardHinge", linkage?.canardHingeNm !== undefined ? `${linkage.canardHingeNm.toFixed(1)} N·m` : "—");
      f(
        "canardForce",
        linkage?.canardPilotN !== undefined
          ? linkage.leverReleased
            ? "0.0 N (lever released)"
            : `${linkage.canardPilotN.toFixed(1)} N`
          : "—",
      );
      f("warp", `${degrees(s.warpCommanded).toFixed(1)}°`);
      f("railNormal", `${s.railNormal.toFixed(0)} N`);
      f("skidNormal", `${s.skidNormal.toFixed(0)} N`);
      f("skidFriction", `${s.skidFriction.toFixed(0)} N`);
      f("slide", `${s.slidingDistance.toFixed(2)} m`);
      f("impact", linkage?.impactSummary ?? "—");
      f("newton", `${s.newtonIterations}, ${s.shortenings}`);
      f("ledger", `${s.ledgerResidual.toExponential(1)} J`);
      f("entropy", `${s.entropy.toFixed(3)} J/K`);
      f("airframe", `${s.airframeEnergy.toFixed(0)} J`);
    },
    showWelcome(key, shared) {
      phase = "welcome";
      scenario = key;
      put(brandPlace, SCENARIO_INFO[key].title);
      welcomeShared.hidden = shared === null;
      welcomeShared.textContent =
        shared === "flight"
          ? "This link holds a flight someone flew. The engine will fly its recorded inputs again, in the same wind."
          : "This link's flight could not be read, so this is a fresh launch.";
      welcomeFly.textContent = shared === "flight" ? "Watch the flight" : "Take the controls";
      put(welcomeSub, `${SCENARIO_INFO[scenario].title} · ${SCENARIO_INFO[scenario].blurb}`);
      put(welcome.querySelector(".expect") as HTMLElement, EXPECT[scenario]);
      // The Conditions panel opens on the launch it would rebuild.
      for (const [key, input] of launchRadios) {
        input.checked = key === scenario;
      }
      dismissPanels();
      welcome.hidden = false;
      result.hidden = true;
      fatal.hidden = true;
      pads.hidden = true;
      tools.hidden = true;
      hideHint();
      if (!welcomed) {
        // The first flight is one key away for a pilot who does not use a mouse.
        welcomed = true;
        welcomeFly.focus({ preventScroll: true });
      }
    },
    showRun(key, recorded) {
      phase = "run";
      recordedInput = recorded ? { canard: 0, warp: 0 } : null;
      pads.inert = recorded;
      hint.textContent = recorded ? "Flying the recorded inputs. The controls show what they were." : HINT;
      scenario = key;
      put(brandPlace, SCENARIO_INFO[key].title);
      dismissPanels();
      welcome.hidden = true;
      result.hidden = true;
      fatal.hidden = true;
      pads.hidden = false;
      tools.hidden = !coarse;
      showHint();
      lastSent = { canard: NaN, warp: NaN };
      lastOutcome = "";
      rateEma = Number.NaN;
      shareEma = 1;
    },
    showResult(record, report, note) {
      // The flight's result is what the pilot reads now: no panel stays over it.
      dismissPanels();
      const described = describeRun(record.facts, record.card, record.launch.scenario);
      resultNote.hidden = note === null;
      put(resultNote, note ?? "");
      resultLink.textContent = LINK_LABEL;
      resultWhy.textContent = porpoised(report) ? WHY_LABEL : PITCH_LABEL;
      const assistShare = report?.assistShare ?? 0;
      resultAssist.hidden = !(assistShare > 0);
      put(assistShareText, `The assist made ${Math.round(100 * assistShare)}% of the elevator's movement.`);
      put(resultTitle, described.title);
      resultTitle.style.color = described.tone === "warn" ? "var(--danger)" : described.tone === "ok" ? "var(--ok)" : "";
      resultStats.replaceChildren(
        ...described.stats.map(([label, value]) =>
          h("div", {}, h("dt", {}, label), h("dd", {}, value, h("small", { title: ESTIMATED_NOTE }, "estimated"))),
        ),
      );
      resultLines.replaceChildren(...described.lines.map((line) => h("p", {}, line)));
      result.hidden = false;
      if (record.facts.ended !== null && "struck" in record.facts.ended) {
        // The engine still calls this flying: it knows the skids only.
        put(statusText, "In the sand");
      }
      phase = "over";
      pads.hidden = true;
      tools.hidden = true;
      hideHint();
      // The engine is paused with the flight: nothing is running at any rate.
      lastRateText = "";
      put(rateText, "");
      put(rangeText, "");
      resultAgain.focus({ preventScroll: true });
    },
    showFatal(message) {
      // The engine's last words are what the pilot reads now: no panel stays over them.
      dismissPanels();
      fatalText.textContent = `${message} Reload the page to try again.`;
      fatal.hidden = false;
      phase = "over";
      welcome.hidden = true;
      result.hidden = true;
      pads.hidden = true;
      tools.hidden = true;
      hideHint();
    },
    showReplay() {
      dismissPanels();
      result.hidden = true;
      phase = "replay";
      recordedInput = { canard: 0, warp: 0 };
      pads.inert = true;
      pads.hidden = false;
      // The replay's first frame sets the state line again.
      lastOutcome = "";
    },
    returnToResult() {
      dismissPanels();
      phase = "over";
      pads.hidden = true;
      result.hidden = false;
      put(rangeText, "");
      resultWatch.focus({ preventScroll: true });
    },
    setRecordedInput(input) {
      recordedInput = input;
    },
    addPanel(panel, tool) {
      panels.push(panel);
      root.append(panel);
      if (tool !== undefined) {
        const button = panelButton(tool.icon, tool.label, panel);
        button.addEventListener("click", () => {
          if (!panel.hidden) tool.onOpen();
        });
        more.insertBefore(button, soundButton.nextSibling);
      }
      return {
        open(): void {
          openPanel(panel, resultWhy);
        },
      };
    },
    setAssist(on, stabilizer) {
      assistButton.setAttribute("aria-pressed", String(on));
      setTool(assistButton, "assist", `${stabilizer ? "Stabilizer" : "Assist"} ${on ? "on" : "off"}`);
    },
    setCamera(mode) {
      for (const [key, button] of cameraButtons) {
        button.setAttribute("aria-pressed", String(key === mode));
      }
    },
    setPaused(on) {
      paused = on;
      setTool(pauseButton, on ? "play" : "pause", on ? "Resume" : "Pause");
    },
    resetControls() {
      controls = NEUTRAL_CONTROLS;
      canardPad = null;
      warpPad = null;
      lastSent = { canard: NaN, warp: NaN };
    },
  };
}
