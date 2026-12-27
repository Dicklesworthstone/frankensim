// Why a flight porpoised, read off its own record: how the elevator followed the nose, how the
// swings grew, and when the elevator fed them. Every number is measured on the engine's snapshots;
// none is a parameter of the flight.

import type { FlightRecord } from "./flightRecord.ts";
import { CONTROL_STEPS, type FlightSnapshot } from "./kernel/protocol.ts";

/** One moment in the air. Angles in radians, nose up and canard up positive. */
export interface PorpoisePoint {
  timeS: number;
  /** The nose above level. It goes on past the vertical when the machine goes over (`noseAngles`). */
  pitchRad: number;
  /** The elevator the pilot asked for, and the one the engine flew with: the assist's correction is the difference. */
  askedRad: number;
  actualRad: number;
  /** The elevator, about its average over the swing, pushed the nose the way it was already turning: it fed the swing. */
  feeding: boolean;
  /** The elevator stood at its stop, or the pilot's lever at the end of its travel. */
  limit: "elevator" | "lever" | null;
}

export interface PorpoiseReport {
  points: PorpoisePoint[];
  /** The turning points of the pitch: where one swing ends and the next begins. */
  turns: { timeS: number; pitchRad: number }[];
  /** How long after the nose the elevator followed it [s]; negative when it moved first, null when it did not follow or the nose never swung there and back. */
  delayS: number | null;
  /** The time in which the swings double [s]; negative when they halve in that time, null with fewer than three swings. */
  doublingS: number | null;
  /** When the nose first went past the vertical [s]; null when it did not. The swings are read up to there. */
  overS: number | null;
  /** Share of the time in the air, up to `overS`, in which the elevator fed the swing. */
  feedingShare: number;
  /** Share of the elevator's movement about its trim setting that the assist made; 0 with the assist off. */
  assistShare: number;
}

/** A turn of the nose smaller than this is not a swing [rad]: half a degree. */
const LEAST_SWING_RAD = Math.PI / 360;
/** Turning points of one swing there and back. With fewer the nose only rose or fell, and any elevator lines up with that at some delay. */
const SWUNG = 3;
/** An elevator that moves less than this about its mean follows nothing [rad, root mean square]: a tenth of a degree. */
const LEAST_ELEVATOR_RAD = Math.PI / 1800;
/** Below this correlation the elevator did not follow the nose. */
const LEAST_CORRELATION = 0.5;

const mean = (xs: readonly number[]): number => xs.reduce((sum, x) => sum + x, 0) / Math.max(1, xs.length);

/** Each value less the average of the `2 reach + 1` around it; near an end, of as many as lie on both sides. */
const aboutMidline = (xs: readonly number[], reach: number): number[] =>
  xs.map((x, i) => {
    const side = Math.min(reach, i, xs.length - 1 - i);
    return x - mean(xs.slice(i - side, i + side + 1));
  });

/** A roll this far from level counts as one, and not as the nose going over the top [rad]: 60 degrees of pitch. */
const OVER_THE_TOP_RAD = Math.PI / 3;

/**
 * The nose above level, step by step [rad]. The engine's pitch stops at the vertical and comes back while its roll
 * turns half way round; read like that, a machine that goes over backwards seems to swing.
 */
export function noseAngles(snapshots: readonly FlightSnapshot[]): number[] {
  const angles: number[] = [];
  let over = false;
  let upright: boolean | null = null;
  for (const { eulerRad } of snapshots) {
    const [roll, pitch] = eulerRad;
    const now = Math.cos(roll) >= 0;
    if (upright !== null && now !== upright && Math.abs(pitch) > OVER_THE_TOP_RAD) over = !over;
    upright = now;
    const angle = over ? Math.PI - pitch : pitch;
    const before = angles.at(-1) ?? angle;
    angles.push(angle + 2 * Math.PI * Math.round((before - angle) / (2 * Math.PI)));
  }
  return angles;
}

/** How long one swing lasts, there or back [s]. */
const swingTime = (turns: readonly { timeS: number }[]): number => (turns.at(-1)!.timeS - turns[0]!.timeS) / (turns.length - 1);

/** The turning points of a series: the extremes that the pitch leaves again by `LEAST_SWING_RAD`. */
function turningPoints(points: readonly PorpoisePoint[]): { timeS: number; pitchRad: number }[] {
  const turns: { timeS: number; pitchRad: number }[] = [];
  let high = points[0]!;
  let low = points[0]!;
  let rising: boolean | null = null;
  for (const p of points) {
    if (p.pitchRad > high.pitchRad) high = p;
    if (p.pitchRad < low.pitchRad) low = p;
    if (rising !== false && high.pitchRad - p.pitchRad >= LEAST_SWING_RAD) {
      turns.push({ timeS: high.timeS, pitchRad: high.pitchRad });
      rising = false;
      low = p;
    } else if (rising !== true && p.pitchRad - low.pitchRad >= LEAST_SWING_RAD) {
      turns.push({ timeS: low.timeS, pitchRad: low.pitchRad });
      rising = true;
      high = p;
    }
  }
  return turns;
}

/** The time in which the swings double, from a straight line through the logarithms of their sizes. */
function doublingTime(turns: readonly { timeS: number; pitchRad: number }[]): number | null {
  const swings = turns.slice(1).map((turn, i) => ({
    timeS: (turn.timeS + turns[i]!.timeS) / 2,
    size: Math.log(Math.abs(turn.pitchRad - turns[i]!.pitchRad)),
  }));
  if (swings.length < 3) return null;
  const t = mean(swings.map((s) => s.timeS));
  const y = mean(swings.map((s) => s.size));
  const growth =
    swings.reduce((sum, s) => sum + (s.timeS - t) * (s.size - y), 0) / swings.reduce((sum, s) => sum + (s.timeS - t) ** 2, 0);
  return growth === 0 ? null : Math.LN2 / growth;
}

/**
 * How long after the nose the elevator moved against it: the shift that best lines the elevator up with the pitch
 * turned upside down, within half a swing either way.
 */
function followingDelay(points: readonly PorpoisePoint[], turns: readonly { timeS: number }[], stepS: number): number | null {
  if (turns.length < SWUNG) return null;
  const elevator = points.map((p) => p.actualRad);
  const middle = mean(elevator);
  if (Math.sqrt(mean(elevator.map((d) => (d - middle) ** 2))) < LEAST_ELEVATOR_RAD) return null;
  const reach = Math.min(Math.round(swingTime(turns) / stepS), Math.floor(points.length / 2));
  const match = (lag: number): number => {
    const from = Math.max(0, lag);
    const to = Math.min(points.length, points.length + lag);
    const d = elevator.slice(from, to);
    const up = points.slice(from - lag, to - lag).map((p) => -p.pitchRad);
    const [dm, um] = [mean(d), mean(up)];
    const dot = (a: number[], am: number, b: number[], bm: number): number => a.reduce((sum, x, i) => sum + (x - am) * (b[i]! - bm), 0);
    const size = Math.sqrt(dot(d, dm, d, dm) * dot(up, um, up, um));
    return size > 0 ? dot(d, dm, up, um) / size : 0;
  };
  let best = 0;
  let bestMatch = -1;
  for (let lag = -reach; lag <= reach; lag += 1) {
    const m = match(lag);
    if (m > bestMatch) [best, bestMatch] = [lag, m];
  }
  if (bestMatch < LEAST_CORRELATION) return null;
  // The top of the parabola through the best shift and its neighbours: finer than one step.
  const [left, right] = [match(best - 1), match(best + 1)];
  const curve = left - 2 * bestMatch + right;
  const part = Math.abs(best) < reach && curve < 0 ? (left - right) / (2 * curve) : 0;
  return (best + part) * stepS;
}

/** Read a flight. Null when it was in the air for less than a second. */
export function readPorpoise(record: FlightRecord): PorpoiseReport | null {
  const { snapshots, inputs, trimCanardRad, card, stepS } = record;
  const from = snapshots.findIndex((s) => s.outcome === "airborne");
  if (from < 0) return null;
  const landed = snapshots.findIndex((s, i) => i > from && s.skidInContact);
  const flown = snapshots.slice(from, landed < 0 ? undefined : landed);
  if (flown.length * stepS < 1) return null;
  const nose = noseAngles(flown);
  const points = flown.map((s, i): PorpoisePoint => {
    const lever = inputs[from + i - 1]?.canard ?? 0;
    return {
      timeS: s.timeS,
      pitchRad: nose[i]!,
      askedRad: s.canardCommanded,
      actualRad: s.canardApplied,
      feeding: false,
      limit:
        Math.abs(s.canardApplied) >= card.canardStopRad - 1e-9 ? "elevator" : Math.abs(lever) >= CONTROL_STEPS ? "lever" : null,
    };
  });
  const over = points.findIndex((p) => Math.abs(p.pitchRad) > Math.PI / 2);
  const swinging = over < 0 ? points : points.slice(0, over);
  const turns = turningPoints(swinging);
  if (turns.length >= SWUNG) {
    // A full swing there and back averages the elevator and the turning to their midlines.
    const reach = Math.max(1, Math.round(swingTime(turns) / stepS));
    const elevator = aboutMidline(swinging.map((p) => p.actualRad), reach);
    const turning = aboutMidline(flown.slice(0, swinging.length).map((s) => s.omegaBody[1]), reach);
    swinging.forEach((p, i) => {
      p.feeding = elevator[i]! * turning[i]! > 0;
    });
  }
  const byAssist = points.reduce((sum, p) => sum + Math.abs(p.actualRad - p.askedRad), 0);
  const byPilot = points.reduce((sum, p) => sum + Math.abs(p.askedRad - trimCanardRad), 0);
  return {
    points,
    turns,
    // Whole swings only: on its way past the vertical the nose does not turn back for the elevator to answer.
    delayS: followingDelay(over < 0 ? swinging : swinging.filter((p) => p.timeS <= (turns.at(-1)?.timeS ?? 0)), turns, stepS),
    doublingS: doublingTime(turns),
    overS: over < 0 ? null : points[over]!.timeS,
    feedingShare: swinging.filter((p) => p.feeding).length / Math.max(1, swinging.length),
    assistShare: byAssist > 0 ? byAssist / (byAssist + byPilot) : 0,
  };
}

/** Whether the nose swung there and back at least once. */
export const porpoised = (r: PorpoiseReport | null): boolean => r !== null && r.turns.length >= SWUNG;

/** What the plot shows, in one sentence. */
export function porpoiseSentence(r: PorpoiseReport): string {
  const seconds = (s: number): string => `${Math.abs(s).toFixed(1)} s`;
  if (!porpoised(r)) {
    return r.overS !== null
      ? "The nose went past the vertical, and before that it never swung there and back, so there is no porpoising to explain."
      : "The nose never swung there and back on this flight, so there is no porpoising to explain.";
  }
  const swings =
    r.doublingS === null
      ? "there were too few swings to say whether they grew"
      : r.doublingS > 0
        ? `the swings doubled every ${seconds(r.doublingS)}`
        : `the swings halved every ${seconds(r.doublingS)}`;
  if (r.delayS === null) {
    return `The elevator did not answer the nose, and ${swings}.`;
  }
  const followed =
    r.delayS > 0.05
      ? `The elevator answered the nose ${r.delayS.toFixed(2)} s late`
      : r.delayS < -0.05
        ? `The elevator moved ${Math.abs(r.delayS).toFixed(2)} s ahead of the nose`
        : "The elevator answered the nose at once";
  return `${followed}, for ${Math.round(100 * r.feedingShare)}% of the time it pushed the way the nose was already turning, and ${swings}.${r.overS === null ? "" : " Then the nose went past the vertical."}`;
}
