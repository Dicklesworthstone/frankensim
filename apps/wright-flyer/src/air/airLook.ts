// How the air is drawn: the colours, the lengths and the ranges, used by the scene and by the
// panel's legends alike, so that a legend always says what is drawn.

import { ARROW, type Seen } from "./airProtocol.ts";

/** The forces with a colour of their own, in the palette's fixed order. The struts' drag is drawn as drag. */
export const FORCE_LOOK = [
  { key: "lift", label: "Lift of a strip", color: "#338ced", arrows: [ARROW.lift] },
  { key: "drag", label: "Drag of a strip, and of the struts and pilot", color: "#e76624", arrows: [ARROW.drag, ARROW.struts] },
  { key: "thrust", label: "Thrust of a propeller", color: "#00a888", arrows: [ARROW.thrust] },
  { key: "weight", label: "Weight", color: "#d28e05", arrows: [ARROW.weight] },
  { key: "ground", label: "Rail and sand", color: "#e24d8b", arrows: [ARROW.ground] },
  { key: "net", label: "All of them together", color: "#0aac23", arrows: [ARROW.net] },
  { key: "moment", label: "Turning moment about the centre of gravity", color: "#9887ef", arrows: [ARROW.moment] },
] as const satisfies readonly { key: string; label: string; color: string; arrows: readonly number[] }[];

const COLOR_OF_ARROW = new Map<number, string>(FORCE_LOOK.flatMap((look) => look.arrows.map((arrow) => [arrow, look.color] as [number, string])));

export function forceColor(arrow: number): string {
  return COLOR_OF_ARROW.get(arrow) ?? "#efefef";
}

/** Newtons to a metre of arrow: the parts of the aircraft are drawn ten times longer than what acts on all of it. */
export const PART_N_PER_M = 100;
export const WHOLE_N_PER_M = 1000;

export function newtonsPerMetre(arrow: number): number {
  return arrow === ARROW.weight || arrow === ARROW.ground || arrow === ARROW.net ? WHOLE_N_PER_M : PART_N_PER_M;
}

/** Newton metres to a quarter turn of the moment's arc. */
export const MOMENT_PER_QUARTER = 250;

/** The arc of a moment [rad]: a quarter turn for each `MOMENT_PER_QUARTER`, up to seven eighths of a circle. */
export function momentArc(newtonMetres: number): number {
  return Math.min(1.75 * Math.PI, (Math.abs(newtonMetres) / MOMENT_PER_QUARTER) * (Math.PI / 2));
}

/** Metres a second to a metre of wind arrow. What the aircraft adds is small beside the wind and is drawn longer. */
export function windPerMetre(seen: Seen): number {
  return seen === "added" ? 2 : 10;
}

/** Slow to fast: one hue, light to dark. */
export const SPEED_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0f4a96"] as const;
/** Circulation one way and the other, about a neutral middle. */
export const SPIN_RAMP = ["#ec4647", "#f39a96", "#efefef", "#92beed", "#257de0"] as const;

/** The place of `value` on a ramp from `low` to `high`, `[0, 1]`. */
export function share(value: number, [low, high]: readonly [number, number]): number {
  return high > low ? Math.min(1, Math.max(0, (value - low) / (high - low))) : 0.5;
}

/** The speeds the colours run over, in whole metres a second: about the undisturbed speed, so that the bend round a wing shows. */
export function speedRange(seen: Seen, airspeedMps: number, windMps: number): [number, number] {
  if (seen === "added") return [0, 4];
  if (seen === "ground") return [0, Math.ceil(windMps + 4)];
  return [Math.floor(0.75 * airspeedMps), Math.max(2, Math.ceil(1.25 * airspeedMps))];
}

/** The next of 1, 2, 5, 10, 20... at or above a positive value. */
export function roundUp(value: number): number {
  if (!(value > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 5, 10].map((m) => m * power).find((x) => x >= value * (1 - 1e-9))!;
}

/** The strongest circulation among vortex lines of eight words each, rounded up [m^2/s]. */
export function spinRange(vortices: Float64Array): number {
  let most = 0;
  for (let i = 7; i < vortices.length; i += 8) most = Math.max(most, Math.abs(vortices[i]!));
  return roundUp(most);
}

/** For each colour, the size of the sum of its arrows, seven words each [N; N m for the moment]. */
export function forceTotals(forces: Float64Array): Map<string, number> {
  const totals = new Map<string, number>();
  for (const { key, arrows } of FORCE_LOOK) {
    const sum = [0, 0, 0];
    for (let i = 0; i < forces.length; i += 7) {
      if ((arrows as readonly number[]).includes(forces[i]!)) {
        for (let k = 0; k < 3; k += 1) sum[k]! += forces[i + 4 + k]!;
      }
    }
    totals.set(key, Math.hypot(...sum));
  }
  return totals;
}

export const gradient = (ramp: readonly string[]): string => `linear-gradient(to right, ${ramp.join(", ")})`;
