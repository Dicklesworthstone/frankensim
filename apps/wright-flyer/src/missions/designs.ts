// Which aircraft stays up best? Every design meets the same winds, gusts and pilots, so that a difference between two
// of them is the design's, and a search moves the page's own sliders to the design whose worst flight lasts longest
// (bead frankensim-rc-1109-root-3gc12.29.52).
//
// The search sees one set of days and the result is flown on another, which it never saw. The pilots are those who
// practised on the machine of 1903 (`PRACTISED_PILOTS`). What a change would weigh is not counted: a larger engine or
// elevator is free here, and the page says so.
//
// Repro: node scripts/designs.mjs

import { atPosition, type Design, DESIGN_SLIDERS, positionOf, sameDesign } from "../design.ts";
import { type Day, drawDay, quantile, RECORDED, type SimulatedFlight } from "./december17.ts";

/** Each flight is followed this long [s]: the longest one of 17 December 1903 took 59. */
export const FOLLOWED_S = 60;
/** Days the search sees, and days it does not: samples of `drawDay` that nothing else uses. */
export const SEARCHED = { sample: 4, days: 8 } as const;
export const FRESH = { sample: 5, days: 32 } as const;

/** Day `k` of a set, in the winds of the four recorded flights by turns. */
export const windOf = (set: { sample: number }, k: number): Day =>
  drawDay(RECORDED[k % RECORDED.length]!, Math.floor(k / RECORDED.length), set.sample);

/** What a design's flights came to. */
export interface Score {
  worstS: number;
  meanS: number;
  middleS: number;
  middleM: number;
  /** How many were still in the air at the end of the time they were followed. */
  stillFlying: number;
  flights: number;
}

/** The score of a design the engine will not fly. */
const GROUNDED: Score = { worstS: -1, meanS: -1, middleS: 0, middleM: 0, stillFlying: 0, flights: 0 };

export function scoreOf(flights: readonly Pick<SimulatedFlight, "durationS" | "distanceM" | "end">[]): Score {
  if (flights.length === 0) return GROUNDED;
  const times = flights.map((f) => f.durationS);
  return {
    worstS: Math.min(...times),
    meanS: times.reduce((a, b) => a + b, 0) / times.length,
    middleS: quantile(times, 0.5),
    middleM: quantile(flights.map((f) => f.distanceM), 0.5),
    stillFlying: flights.filter((f) => f.end === "still flying").length,
    flights: flights.length,
  };
}

/** The longer worst flight wins; between equal ones, the longer mean. */
export const beats = (a: Score, b: Score): boolean => a.worstS > b.worstS || (a.worstS === b.worstS && a.meanS > b.meanS);

export interface Tried {
  design: Design;
  score: Score;
}

/**
 * Search the sliders from `start` for the design that beats the others. Each round tries every slider a stride up and
 * down and goes to the best of them; where none is better the strides halve, down to one position. `evaluate` scores a
 * list of designs, in its order. No design is asked for twice, and after `most` designs the search stops where it is.
 */
export async function searchDesign(
  start: Design,
  evaluate: (designs: Design[]) => Promise<Score[]>,
  most = 120,
): Promise<{ best: Tried; tried: Tried[]; finished: boolean }> {
  const tried: Tried[] = [];
  const score = async (designs: Design[]): Promise<Tried[]> => {
    const fresh = designs.filter((d, i) => !tried.some((t) => sameDesign(t.design, d)) && designs.findIndex((e) => sameDesign(e, d)) === i);
    const scores = await evaluate(fresh);
    tried.push(...fresh.map((design, i) => ({ design, score: scores[i]! })));
    return designs.map((d) => tried.find((t) => sameDesign(t.design, d))!);
  };
  let [best] = (await score([start])) as [Tried];
  let strides = DESIGN_SLIDERS.map((s) => Math.max(1, Math.round((s.high - s.low) / s.step / 4)));
  for (;;) {
    const around = DESIGN_SLIDERS.flatMap((slider, k) =>
      [1, -1].flatMap((way) => {
        const { year } = best.design;
        const position = positionOf(slider, best.design[slider.key], year) + way * strides[k]! * slider.step;
        const kept = Math.min(slider.high, Math.max(slider.low, position));
        return [{ ...best.design, [slider.key]: atPosition(slider, kept, year) }];
      }),
    ).filter((d) => !sameDesign(d, best.design));
    const unseen = around.filter((d) => !tried.some((t) => sameDesign(t.design, d))).length;
    if (tried.length + unseen > most) return { best, tried, finished: false };
    const leader = (await score(around)).reduce((a, b) => (beats(b.score, a.score) ? b : a), best);
    if (leader !== best) {
      best = leader;
    } else if (strides.every((s) => s === 1)) {
      return { best, tried, finished: true };
    } else {
      strides = strides.map((s) => Math.max(1, Math.floor(s / 2)));
    }
  }
}
