// A finished flight, kept whole: what it was launched with, the input at every step and every
// snapshot the engine returned. From it the page plays the flight back and makes a link that
// flies it again. Nothing here computes a flight.

import { designFrom, designNumbers } from "./design.ts";
import { blendView, type FlightView, viewFromSnapshot } from "./flightView.ts";
import type { CardInfo, RunFacts } from "./kernel/engineClient.ts";
import {
  CONTROL_STEPS,
  type FlightSnapshot,
  type Launch,
  launchFromParams,
  parseGustSeed,
  SCENARIO,
  type ScenarioKey,
  type StepInput,
} from "./kernel/protocol.ts";

export interface FlightRecord {
  launch: Launch;
  /** The engine build that flew it (`engineVersion`). */
  engine: string;
  stepS: number;
  card: CardInfo;
  trimCanardRad: number;
  /** The state before the first step, then one after each accepted step. */
  snapshots: FlightSnapshot[];
  /** What each of those states says about the air, for `FlyerAirView` (`air/airProtocol.ts`): one record a snapshot. */
  air: Float64Array[];
  /** The input of each step. A flight the engine refused has one more than its accepted steps: the refused one's. */
  inputs: StepInput[];
  facts: RunFacts;
  /** The receipt of every snapshot (`SnapshotDigest`). */
  digest: string;
}

/** Everything a link carries: enough to fly the flight again, and to tell whether it came out the same. */
export type SharedFlight = Pick<FlightRecord, "launch" | "engine" | "inputs" | "digest">;

/** The most steps a link may ask for: half an hour, longer than a flight stays over the ground the page covers. */
const MAX_STEPS = 54_000;
const FORMAT = "1";

const zigzag = (n: number): number => (n < 0 ? -2 * n - 1 : 2 * n);
const unzigzag = (n: number): number => (n % 2 === 1 ? -(n + 1) / 2 : n / 2);

function pushVarint(out: number[], value: number): void {
  let v = value;
  while (v >= 128) {
    out.push((v % 128) + 128);
    v = Math.floor(v / 128);
  }
  out.push(v);
}

/** Inputs as runs of equal steps: how long the run is and whether the assist changed, then the change of each control. */
function packInputs(inputs: readonly StepInput[]): string {
  const out: number[] = [];
  let before: StepInput = { canard: 0, warp: 0, assist: false };
  for (let i = 0; i < inputs.length; ) {
    const now = inputs[i]!;
    let end = i + 1;
    while (end < inputs.length && same(inputs[end]!, now)) end += 1;
    pushVarint(out, 2 * (end - i) + (now.assist === before.assist ? 0 : 1));
    pushVarint(out, zigzag(now.canard - before.canard));
    pushVarint(out, zigzag(now.warp - before.warp));
    before = now;
    i = end;
  }
  return btoa(out.map((byte) => String.fromCharCode(byte)).join("")).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");
}

const same = (a: StepInput, b: StepInput): boolean => a.canard === b.canard && a.warp === b.warp && a.assist === b.assist;

/** The inverse of `packInputs`; null for text it did not write. */
function unpackInputs(text: string): StepInput[] | null {
  if (!/^[\w-]+$/.test(text) || text.length % 4 === 1) return null;
  const bytes = Array.from(atob(text.replaceAll("-", "+").replaceAll("_", "/")), (c) => c.charCodeAt(0));
  let at = 0;
  const varint = (): number => {
    let value = 0;
    for (let scale = 1; scale < 2 ** 35; scale *= 128) {
      const byte = bytes[at];
      if (byte === undefined) return Number.NaN;
      at += 1;
      value += (byte % 128) * scale;
      if (byte < 128) return value;
    }
    return Number.NaN;
  };
  const inputs: StepInput[] = [];
  let now: StepInput = { canard: 0, warp: 0, assist: false };
  while (at < bytes.length) {
    const head = varint();
    const steps = Math.floor(head / 2);
    now = {
      canard: now.canard + unzigzag(varint()),
      warp: now.warp + unzigzag(varint()),
      assist: head % 2 === 1 ? !now.assist : now.assist,
    };
    const inRange = Math.abs(now.canard) <= CONTROL_STEPS && Math.abs(now.warp) <= CONTROL_STEPS;
    if (!inRange || !(steps >= 1) || inputs.length + steps > MAX_STEPS) return null;
    for (let i = 0; i < steps; i += 1) inputs.push(now);
  }
  return inputs.length === 0 ? null : inputs;
}

/**
 * A flight as one word of an address: format, engine build, launch, wind [m/s], gust seed, the aircraft's numbers
 * with `_` between them, receipt and inputs, with `~` between them all. The numbers are JavaScript's shortest exact decimals.
 */
export function encodeFlight(f: SharedFlight): string {
  const { scenario, headwindMps, gustSeed, design } = f.launch;
  return [FORMAT, f.engine, SCENARIO[scenario], headwindMps, gustSeed ?? "", designNumbers(design).join("_"), f.digest, packInputs(f.inputs)].join("~");
}

/** The flight in a link, or null for one this page cannot read or would not launch. */
export function decodeFlight(text: string): SharedFlight | null {
  const parts = text.split("~");
  if (parts.length !== 8 || parts[0] !== FORMAT) return null;
  const [, engine, launchNumber, wind, gust, aircraft, digest, packed] = parts as [string, string, string, string, string, string, string, string];
  const scenario = (Object.keys(SCENARIO) as ScenarioKey[]).find((key) => String(SCENARIO[key]) === launchNumber);
  const headwindMps = wind === "" ? Number.NaN : Number(wind);
  const design = designFrom(aircraft.split("_").map((text) => (text === "" ? Number.NaN : Number(text))));
  const gustSeed = parseGustSeed(gust);
  const inputs = unpackInputs(packed);
  const fits =
    /^[0-9a-f]{8}$/.test(engine) &&
    /^[0-9a-f]{16}$/.test(digest) &&
    headwindMps >= 0 &&
    headwindMps <= MAX_WIND_MPS &&
    (gust === "" || gustSeed !== null);
  if (scenario === undefined || inputs === null || design === null || !fits) return null;
  return { launch: { scenario, headwindMps, assist: inputs[0]!.assist, gustSeed, design }, engine, inputs, digest };
}

/** The page's strongest wind, as its own address reader gives it [m/s]. */
const MAX_WIND_MPS = launchFromParams(new URLSearchParams("wind=35")).headwindMps;

/** The snapshots either side of a moment, and how far between them it lies, `[0, 1]`. */
export function around(snapshots: readonly FlightSnapshot[], timeS: number): { before: number; part: number } {
  let low = 0;
  let high = snapshots.length - 1;
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if (snapshots[mid]!.timeS <= timeS) low = mid;
    else high = mid;
  }
  if (high <= low) return { before: 0, part: 0 };
  const from = snapshots[low]!.timeS;
  const to = snapshots[high]!.timeS;
  return { before: low, part: to > from ? Math.min(1, Math.max(0, (timeS - from) / (to - from))) : 0 };
}

/** Plays a record back: a clock over its snapshots that runs at a chosen rate, stops and jumps. */
export class FlightReplay {
  readonly record: FlightRecord;
  readonly startS: number;
  readonly endS: number;
  timeS: number;
  /** Seconds of flight per second of watching. */
  rate = 1;
  playing = true;

  constructor(record: FlightRecord) {
    this.record = record;
    this.startS = record.snapshots[0]!.timeS;
    this.endS = record.snapshots.at(-1)!.timeS;
    this.timeS = this.startS;
  }

  /** Let `dtS` of watching pass. */
  advance(dtS: number): void {
    if (this.playing) this.seek(this.timeS + dtS * this.rate);
    if (this.timeS >= this.endS) this.playing = false;
  }

  seek(timeS: number): void {
    this.timeS = Math.min(this.endS, Math.max(this.startS, timeS));
  }

  /** Play, from the start again when it stands at the end; or stop. */
  toggle(): void {
    if (!this.playing && this.timeS >= this.endS) this.timeS = this.startS;
    this.playing = !this.playing;
  }

  /** Which snapshot is the last at or before the clock. */
  index(): number {
    const { before, part } = around(this.record.snapshots, this.timeS);
    return part === 1 ? before + 1 : before;
  }

  /** That snapshot, and the input that led to it. */
  now(): { snapshot: FlightSnapshot; input: StepInput } {
    const at = this.index();
    return { snapshot: this.record.snapshots[at]!, input: this.record.inputs[Math.max(0, at - 1)]! };
  }

  /** What the scene draws at the clock: a recorded state, or the blend of the two either side. */
  view(launch: readonly [number, number, number]): FlightView {
    const { snapshots } = this.record;
    const { design } = this.record.launch;
    const { before, part } = around(snapshots, this.timeS);
    const a = viewFromSnapshot(snapshots[before]!, launch, design);
    const b = part === 0 ? a : viewFromSnapshot(snapshots[before + 1]!, launch, design);
    const view = part === 0 ? a : part === 1 ? b : { ...blendView(a, b, part), timeS: this.timeS };
    // The propellers turn at the rate the flight is shown.
    return { ...view, omegaPropRadS: this.playing ? view.omegaPropRadS * this.rate : 0 };
  }
}
