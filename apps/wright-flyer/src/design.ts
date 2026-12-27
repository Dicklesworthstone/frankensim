// The aircraft a visitor may fly: one of the brothers' two machines, and the five values of it that may be changed, with
// their sliders and how they are written in an address.
// The engine has the last word on each (`FlyerDesign::ranges` in crates/fs-flyer-wasm): the sliders stay inside its
// limits, and a design inside them that cannot fly level is refused there, with the reason.

/** The machine of 17 December 1903, or that of October 1905. */
export type Year = 1903 | 1905;

/** An aircraft, in the engine's units and order. */
export interface Design {
  /** The machine it is made from. */
  year: Year;
  /** Centre of gravity ahead of that machine's own place [m]; negative is behind it. */
  cgForwardM: number;
  /** Area of the elevator's two planes together [m²]. */
  elevatorAreaM2: number;
  /** How far the wing tips hang below the middle [m]; negative is above it. */
  wingDroopM: number;
  /** Engine power at its rated speed [W]. */
  enginePowerW: number;
  /** The most the warping control twists the wing tips, either way [rad]. */
  warpStopRad: number;
  /** A modern stabilizer, which neither machine had: the assist also holds the wings level, and the hip cradle asks for a bank. */
  stabilizer: boolean;
}

/** The aircraft of 17 December 1903, to the last bit as the engine has it (`Flyer::Of1903.design()`). */
export const DESIGN_1903: Design = {
  year: 1903,
  cgForwardM: 0,
  elevatorAreaM2: 2 * 3.66 * 0.61,
  wingDroopM: 0.254,
  enginePowerW: 8948,
  warpStopRad: 0.148,
  stabilizer: false,
};

/** The aircraft of October 1905 as the engine has it (`Flyer::Of1905.design()`). */
export const DESIGN_1905: Design = {
  year: 1905,
  cgForwardM: 0,
  elevatorAreaM2: 2 * 4.755 * 0.811,
  wingDroopM: 0,
  enginePowerW: 21 * 745.7,
  warpStopRad: 0.148,
  stabilizer: false,
};

/** The machine as the brothers built it that year. */
export const asBuilt = (year: Year): Design => (year === 1903 ? DESIGN_1903 : DESIGN_1905);

/** The six numbers the engine is built from: the year and the five values. The stabilizer is no part of the airframe. */
export const designValues = (d: Design): Float64Array =>
  Float64Array.of(d.year, d.cgForwardM, d.elevatorAreaM2, d.wingDroopM, d.enginePowerW, d.warpStopRad);

/** Everything a link keeps of a design: the engine's six numbers, and 1 for a stabilizer or 0 without. */
export const designNumbers = (d: Design): number[] => [...designValues(d), Number(d.stabilizer)];

export const sameDesign = (a: Design, b: Design): boolean =>
  a.year === b.year && a.stabilizer === b.stabilizer && DESIGN_SLIDERS.every(({ key }) => a[key] === b[key]);

/** The size of the elevator over that the machine was built with: its planes grow in span and chord alike, about their quarter chord, as the engine's do. */
export const elevatorScale = (d: Design): number => Math.sqrt(d.elevatorAreaM2 / asBuilt(d.year).elevatorAreaM2);

/** Two aircraft that look alike: the page draws the machine, the wings' droop and the elevator's size. */
export const looksAlike = (a: Design, b: Design): boolean =>
  a.year === b.year && a.wingDroopM === b.wingDroopM && a.elevatorAreaM2 === b.elevatorAreaM2;

/** A centre of gravity in words: centimetres ahead of the machine's own place, or behind it. */
export const balanceText = (cm: number): string =>
  cm === 0 ? "where the brothers had it" : `${Math.abs(cm)} cm ${cm > 0 ? "forward" : "back"}`;

/** One slider. Its positions are round numbers in a unit people use; the position `built` stands for the exact value that machine had. */
export interface DesignSlider {
  key: Exclude<keyof Design, "year" | "stabilizer">;
  /** Its name in the address. */
  param: string;
  label: string;
  /** The unit of its positions, for a screen reader. */
  unit: string;
  built: Readonly<Record<Year, number>>;
  low: number;
  high: number;
  step: number;
  /** A position in the engine's unit. */
  toSi(position: number): number;
  say(position: number): string;
  /** What moving it does. */
  why: string;
}

/** The centre of gravity has a slider of its own beside the explanation of a flight. */
export const BALANCE: DesignSlider = {
  key: "cgForwardM",
  param: "cg",
  label: "Centre of gravity",
  unit: "centimetres forward",
  built: { 1903: 0, 1905: 0 },
  // From 14 cm on, the elevator of 1903 stalls before it can hold the nose up.
  low: -20,
  high: 12,
  step: 1,
  toSi: (cm) => cm / 100,
  say: balanceText,
  why: "Farther forward, the nose runs away more slowly, and the elevator has to carry more.",
};

/** In the order of the engine's values. */
export const DESIGN_SLIDERS: readonly DesignSlider[] = [
  BALANCE,
  {
    key: "elevatorAreaM2",
    param: "elevator",
    label: "Elevator area",
    unit: "square metres",
    built: { 1903: 4.5, 1905: 7.5 },
    low: 2.5,
    high: 8,
    step: 0.5,
    toSi: (m2) => m2,
    say: (m2) => `${m2} m²`,
    why: "A larger elevator turns the nose faster. Standing ahead of the wings, it also makes the aircraft less steady.",
  },
  {
    key: "wingDroopM",
    param: "droop",
    label: "Wing tips",
    unit: "centimetres below the middle",
    built: { 1903: 25, 1905: 0 },
    low: -50,
    high: 50,
    step: 5,
    toSi: (cm) => cm / 100,
    say: (cm) => (cm === 0 ? "level with the middle" : `${Math.abs(cm)} cm ${cm > 0 ? "below" : "above"} the middle`),
    why: "Hanging tips roll the aircraft towards a wind from the side, raised tips away from it.",
  },
  {
    key: "enginePowerW",
    param: "power",
    label: "Engine",
    unit: "horsepower",
    built: { 1903: 12, 1905: 21 },
    low: 9,
    high: 24,
    step: 1,
    toSi: (hp) => hp * 745.7,
    say: (hp) => `${hp} hp`,
    why: "More power flies faster and climbs. The weight of a larger engine is not counted.",
  },
  {
    key: "warpStopRad",
    param: "warp",
    label: "Wing warping",
    unit: "degrees at most",
    built: { 1903: 8.5, 1905: 8.5 },
    low: 0,
    high: 14.5,
    step: 0.5,
    toSi: (deg) => (deg * Math.PI) / 180,
    say: (deg) => (deg === 0 ? "none" : `up to ${deg}° at the tips`),
    why: "More twist rolls the aircraft faster, and turns the rudder farther with it.",
  },
];

/** The value a slider's position stands for on that machine. */
export const atPosition = (slider: DesignSlider, position: number, year: Year): number =>
  position === slider.built[year] ? asBuilt(year)[slider.key] : slider.toSi(position);

/** Every position of a slider, from the lowest. */
function positions({ low, high, step }: DesignSlider): number[] {
  return Array.from({ length: Math.round((high - low) / step) + 1 }, (_, k) => low + k * step);
}

/** The slider's position nearest to a value on that machine. */
export function positionOf(slider: DesignSlider, value: number, year: Year): number {
  const off = (position: number): number => Math.abs(atPosition(slider, position, year) - value);
  return positions(slider).reduce((best, p) => (off(p) < off(best) ? p : best));
}

/** The design with these numbers (`designNumbers`), or null for one the panel cannot make. */
export function designFrom([year, ...values]: readonly number[]): Design | null {
  const fitted = values.pop();
  if ((year !== 1903 && year !== 1905) || values.length !== DESIGN_SLIDERS.length || (fitted !== 0 && fitted !== 1)) return null;
  const design = { ...asBuilt(year), stabilizer: fitted === 1 };
  for (const [k, slider] of DESIGN_SLIDERS.entries()) {
    const value = values[k]!;
    if (atPosition(slider, positionOf(slider, value, year), year) !== value) return null;
    design[slider.key] = value;
  }
  return design;
}

/** The design an address asks for: that of 1903 unless it names 1905. A value it leaves out, or one no slider has, is the machine's own. */
export function designFromParams(params: URLSearchParams): Design {
  const design = { ...asBuilt(params.get("aircraft") === "1905" ? 1905 : 1903), stabilizer: params.get("stabilizer") === "1" };
  for (const slider of DESIGN_SLIDERS) {
    const text = params.get(slider.param);
    if (text === null || text.trim() === "") continue;
    const asked = Number(text);
    if (positions(slider).includes(asked)) design[slider.key] = atPosition(slider, asked, design.year);
  }
  return design;
}

/** Write a design into an address: the machine unless it is that of 1903, and what was changed about it. */
export function designIntoParams(design: Design, params: URLSearchParams): void {
  if (design.year === 1903) params.delete("aircraft");
  else params.set("aircraft", String(design.year));
  if (design.stabilizer) params.set("stabilizer", "1");
  else params.delete("stabilizer");
  for (const slider of DESIGN_SLIDERS) {
    if (design[slider.key] === asBuilt(design.year)[slider.key]) params.delete(slider.param);
    else params.set(slider.param, String(positionOf(slider, design[slider.key], design.year)));
  }
}

/** How an aircraft moves in pitch from its level flight, hands off: `flyer_pitch_stability` of the engine. */
export interface PitchStability {
  levelSpeedMps: number;
  /** How far the neutral point lies behind the centre of gravity, over the wing chord; negative is ahead of it. */
  staticMargin: number;
  /** How fast its fastest-growing motion grows [1/s]; negative dies away. */
  growthPerS: number;
  /** How fast that motion swings [rad/s]; 0 when it only runs away. */
  swingRadS: number;
}

export function readStability(json: string): PitchStability {
  const raw = JSON.parse(json) as Record<string, unknown>;
  const number = (name: string): number => {
    const value = raw[name];
    if (typeof value !== "number") throw new Error(`the engine's answer has no ${name}`);
    return value;
  };
  return {
    levelSpeedMps: number("level_speed_mps"),
    staticMargin: number("static_margin"),
    growthPerS: number("growth_per_s"),
    swingRadS: number("swing_rad_s"),
  };
}

/** Seconds in which a motion doubles; null when it dies away. */
export const doublingS = (s: PitchStability): number | null => (s.growthPerS > 0 ? Math.LN2 / s.growthPerS : null);

/** What a design's stability means to the person who will hold the lever, beside the aircraft of 1903. */
export function stabilityText(s: PitchStability, of1903: PitchStability | null): string {
  const doubling = doublingS(s);
  const motion =
    doubling === null
      ? "Hands off, it comes back to level flight by itself."
      : s.swingRadS > 0.05
        ? `Hands off, the nose swings, and the swings double every ${doubling.toFixed(2)} s.`
        : `Hands off, the nose runs away: any error doubles every ${doubling.toFixed(2)} s.`;
  const percent = Math.abs(100 * s.staticMargin).toFixed(0);
  const margin =
    s.staticMargin < 0
      ? ` It would balance itself only with its weight ${percent}% of the wing's chord farther forward.`
      : ` Its weight lies ${percent}% of the wing's chord ahead of the point where it would stop righting itself.`;
  const before = of1903 === null ? null : doublingS(of1903);
  const beside = before === null || of1903 === s ? "" : ` The machine of 1903: ${before.toFixed(2)} s.`;
  return `${motion}${beside}${margin}`;
}
