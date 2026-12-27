// Landing-menu model (UI overhaul, root guzez). PURE: a menu selection
// maps to exactly the URL query the app already honors — the menu adds
// no third configuration path, it just types the params for the player.
// Repro: node --test test/menu.test.ts

import { flightByIndex, flightSeed } from "./missions/flights.ts";
import {
  dec17Scenario,
  huffmanScenario,
  MODE_FIXED,
  MODE_HISTORICAL,
  MODE_HUMAN,
  type ScenarioInit,
} from "./sim/protocol.ts";

export interface MenuSelection {
  readonly mode: "human" | "historical" | "fixed";
  readonly site: "kdh" | "huffman";
  readonly assist: boolean;
  /** Mission preset: the 1-based Dec-17 flight number, or undefined
   * for the default ensemble. Missions are Kill Devil Hills facts —
   * a Huffman selection silently drops it (like assist), because the
   * URL must never claim a scenario the engine would not run. */
  readonly flight?: number;
}

export const DEFAULT_SELECTION: MenuSelection = { mode: "human", site: "kdh", assist: false };

/** True when the assist toggle can actually engage for a selection:
 * the menu offers it as a human-pilot aid, and the Huffman scenario
 * factory pins assist OFF (protocol.ts huffmanScenario), so a Huffman
 * URL must never claim it. */
export function assistAvailable(sel: Pick<MenuSelection, "mode" | "site">): boolean {
  return sel.mode === "human" && sel.site === "kdh";
}

/** The query string for a selection. Fixed mode omits `mode` (the
 * app default); Kill Devil Hills omits `site`; `assist` appears only
 * where it can engage (see assistAvailable); `flight` appears only
 * for a valid mission id at KDH — the URL never claims a scenario the
 * engine would silently drop. */
export function menuQuery(sel: MenuSelection): string {
  const parts = ["sim=1"];
  if (sel.mode !== "fixed") {
    parts.push(`mode=${sel.mode}`);
  }
  if (sel.site === "huffman") {
    parts.push("site=huffman");
  }
  if (sel.assist && assistAvailable(sel)) {
    parts.push("assist=1");
  }
  if (sel.site === "kdh" && flightByIndex(sel.flight ?? 0) !== null) {
    parts.push(`flight=${sel.flight}`);
  }
  return `?${parts.join("&")}`;
}

export interface QueryParamsLike {
  get(name: string): string | null;
}

/**
 * The one query-to-engine-scenario route used by both free selection
 * and challenge presets. Unsupported combinations fail closed to the
 * existing baseline: assist and Dec-17 missions cannot leak to Huffman,
 * and assist cannot leak outside human mode.
 */
export function scenarioFromQuery(params: QueryParamsLike): ScenarioInit {
  const modeWord = params.get("mode");
  const mode =
    modeWord === "historical" ? MODE_HISTORICAL : modeWord === "human" ? MODE_HUMAN : MODE_FIXED;
  const huffman = params.get("site") === "huffman";
  const mission = Number(params.get("flight"));
  const seed =
    !huffman && Number.isInteger(mission) && flightByIndex(mission) !== null
      ? flightSeed(mission)
      : 1903n;
  const member = mode === MODE_HISTORICAL ? 3 : 0;
  if (huffman) {
    return huffmanScenario(seed, mode, member);
  }
  const assist = mode === MODE_HUMAN && params.get("assist") === "1";
  return dec17Scenario(seed, mode, member, assist);
}

/** Mission selector chips (labels from missions/flights.ts data). */
export const FLIGHT_CHIPS: readonly { readonly id: number; readonly label: string }[] = [
  { id: 1, label: "F1 · Orville" },
  { id: 2, label: "F2 · Wilbur" },
  { id: 3, label: "F3 · Orville" },
  { id: 4, label: "F4 · Wilbur" },
];

/** Mode cards shown on the landing menu. */
export const MODE_CARDS: readonly {
  mode: MenuSelection["mode"];
  title: string;
  blurb: string;
}[] = [
  {
    mode: "human",
    title: "TAKE THE CONTROLS",
    blurb: "Fly it yourself. The 1903 Flyer is unstable in pitch — expect to work.",
  },
  {
    mode: "historical",
    title: "1903 PILOT MODEL",
    blurb:
      "Ride along with historical-pilot member 3. Its gains were registered before the current model; on December 17's rail this run ends without lift.",
  },
  {
    mode: "fixed",
    title: "FIXED CONTROLS",
    blurb:
      "Fixed controls on the December 17 scenario. On the current model the run reaches the end of the rail without lift.",
  },
];

/** Key bindings card (mirrors input.ts, the ONLY binding authority). */
export const KEY_LINES: readonly string[] = [
  "S / ↓  pull canard (nose UP)   W / ↑  push (nose DOWN)",
  "A / ←  warp left     D / →  warp right",
  "Space  recenter    V  camera toggle    1-6  camera presets",
  "M  sound on/off      H  controls card   T  telemetry",
  "R  replay with ghost N  fresh relaunch  P  photo mode  I  export PNG",
  "Drag the view = hip cradle   Gamepad left stick = warp/pull",
  "J  guided journey (watch → assist → authentic → why it porpoises)",
];

/** Honest origin summary for every subsystem on the page (matches apps/wright-flyer/README.md). */
export const ORIGIN_ROWS: readonly {
  readonly part: string;
  readonly origin: "core solve" | "in-app model" | "scripted" | "display only";
  readonly detail: string;
  /** How the name of the row's control on the page begins, where it has one. */
  readonly control?: string;
}[] = [
  {
    part: "6-DOF flight body, lifting surfaces, ground effect & twin rotors",
    origin: "core solve",
    detail:
      "fs-mbd RigidBody, fs-wing LiftingSurfaceComponent (WorldGroundPlane vortex images, 3-D Kutta–Joukowski adverse yaw), 2x fs-airscrew RotorComponent (dynamic inflow) on one shaft speed, fs-material moist air, composed on fs-system",
    control: "Lab",
  },
  {
    part: "Wind: mean headwind and seeded gusts",
    origin: "core solve",
    detail:
      "A declared mean headwind; with a seed, an fs-atmo Ornstein–Uhlenbeck gust sequence whose strength and time scales are an estimate",
    control: "Conditions",
  },
  {
    part: "The air around the Flyer: forces, streamlines, smoke, vortex lines, wind arrows and the probe",
    origin: "core solve",
    detail:
      "fs-flyer-wasm FlyerAirView adds up the wind, the fs-wing lattice's own vortices with their images in the sand, and the fs-airscrew propeller streams, from the circulation the flight solved at that step; the wake goes straight back, as the solve assumes",
    control: "Air",
  },
  {
    part: "Launch monorail truck, ash-skid sand contact & parasite drag",
    origin: "in-app model",
    detail:
      "FlyerRailSkidContactComponent & AirframeParasiteDrag in crates/fs-flyer-wasm (unilateral contact, regularized Coulomb friction, catapult weight potential, OpenLoopDesign drag ledger) routed into fs-system",
  },
  {
    part: "Optional pitch damper assist",
    origin: "scripted",
    detail: "Fixed-gain PD canard damper on the signal port, switched by the Assist button",
    control: "Assist",
  },
  {
    part: "Player controls",
    origin: "in-app model",
    detail:
      "Keys, pads or a gamepad: full travel moves the canard ±11.5° about its trim (the engine stops it at ±30°) and warps the wing ±8.5°",
    control: "Canard",
  },
  {
    part: "Flag, sand, grass, smoke, far birds and sea",
    origin: "display only",
    detail:
      "Drawn from the engine's wind at the aircraft, gusts included; how far the flag stands out and the smoke bends is an illustration, not a solve",
  },
  {
    part: "The Wrights, the camp, the near birds and the clouds",
    origin: "scripted",
    detail: "Animated for the scene; they touch nothing in the engine",
  },
  {
    part: "Flight audio",
    origin: "display only",
    detail: "Synthesised tones and noise driven by propeller speed, airspeed, angle of attack and gusts (not acoustics)",
    control: "Sound",
  },
];

export const NOT_MODELLED_NOTE =
  "Not modelled: air-density lapse with altitude, the wing's downwash at the propellers, damage to the aircraft. Only when switched on under Conditions: added mass, and the sand's push on wing tips, canard and propellers. Rough estimates only: a stalled wing, and a propeller that meets the air from behind.";
