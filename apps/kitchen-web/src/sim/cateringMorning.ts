/**
 * A catering commissary's morning: every meal leaves on one van at 10:30, and lunch is served at the client at 11:30.
 *
 * The kitchen is a six-burner range, two 10-pan combi ovens, a worktable with room for three cooks, and two to four
 * cooks. The menu is three dishes, each a chain of stages on those stations: prep at the table, a pot or a pan on the
 * range, a program in an oven, and packing at the table into pans for the van. A stage at the table takes a whole
 * cook for its minutes; a pot or a pan on the range takes half a cook while it cooks (one cook minds two); an oven
 * takes a whole cook to load and to unload, and nobody while its program runs.
 *
 * The plan is a list schedule, stepped from event to event:
 *   - a stage starts once the stage before it is done, its station has room and a cook has the hands for it;
 *   - an oven runs one program at a time: a load is one dish, every batch of it ready for that stage, up to 10 pans;
 *     whoever is free unloads it when the program ends;
 *   - each dish's cooking starts as early as leaves it at its best at lunch (its holding time, counted back from
 *     11:30), but no more than 90 minutes before it would have to start to be packed just in time for 10:30; a dish
 *     packed late is started earlier, by as much as it was late, as far as its holding time allows. That is the plan,
 *     on time or not. When it is late, the same again with no holding limit says what making the van would cost:
 *     how many portions would be past their best;
 *   - free hands take the ready stage with the least time to spare before 10:30, at the station they are already
 *     at when they can.
 *
 * "Cooked the day before" moves the prep that keeps a day, and the whole cooking of the dishes that keep, to the
 * quiet day before: those dishes are only reheated in an oven this morning.
 *
 * A combi can trip and be out for a while (an Outage). `carryOn` is that morning when the kitchen keeps to the plan
 * made without it: every dish started when the plan had it, the cooks taking the work as it comes.
 *
 * `planMorning` runs one morning; `morningLimit` finds the most meals a plan gets onto the van at 10:30 with every
 * portion still at its best at lunch. Everything is deterministic.
 */

/** Minutes from 6:00: the van leaves at 10:30, lunch is served at 11:30, and the model gives up at 16:00. */
export const DOOR = 270;
export const SERVE = 330;
export const HORIZON = 600;
export const BURNERS = 6;
export const OVENS = 2;
/** Burners on one six-burner range. */
export const RANGE_BURNERS = 6;
export const OVEN_PANS = 10;
export const TABLE_SPOTS = 3;
/** Cooks who can work the 36-inch range at once, shoulder to shoulder: one at its left half, one at its right. */
export const RANGE_PLACES = 2;
/** The kitchen's hot line: its 10-pan combis and its six-burner ranges (each with room for two cooks). */
export interface Kit {
  ovens: number;
  ranges: number;
}
/** The kitchen as built: two combis and one range. */
export const KIT: Kit = { ovens: OVENS, ranges: BURNERS / RANGE_BURNERS };
/** The most minutes before just in time a dish's cooking is started, however well it holds. */
export const EARLY = 90;

export type Station = "table" | "range" | "oven";
export type Vessel = "pot" | "skillet";

export interface Stage {
  /** What the cooks are doing, for the chart. */
  verb: string;
  at: Station;
  /** Table: hands-on minutes per portion. Range: minutes a batch cooks. Oven: minutes the program runs. */
  min: number;
  /** Range: what the batch cooks in, and the share of a cook's hands it needs the whole time (0.5: one minds two). */
  vessel?: Vessel;
  hands?: number;
  /** Oven: hands-on minutes per pan, to load it, and again to unload it. */
  perPan?: number;
  /** Table prep that keeps a day in the walk-in, so it can be done the day before. */
  keeps?: boolean;
}

export interface MorningDish {
  key: string;
  name: string;
  /** Portions in a batch: a pot or a skillet on the range, or the batch the prep makes up for an oven. */
  batch: number;
  /** Portions in a 4-inch full hotel pan, packed for the van. */
  pan: number;
  /** Minutes it stays at its best once cooked, held hot in an insulated carrier. */
  holdMin: number;
  stages: readonly Stage[];
  /** A dish that keeps: its stages this morning when it was cooked the day before and chilled. */
  reheat?: readonly Stage[];
  /** The hotel pan's food (smallwares food index) and the 3D look's key. */
  food: number;
}

const pack = (min: number, verb = "Pack"): Stage => ({ verb, at: "table", min });

export const DISHES = {
  piccata: {
    key: "piccata",
    name: "Chicken piccata",
    batch: 8,
    pan: 24,
    holdMin: 90,
    stages: [{ verb: "Pound and dredge", at: "table", min: 0.15, keeps: true }, { verb: "Sear", at: "range", min: 8, vessel: "skillet", hands: 0.5 }, pack(0.04, "Shingle and sauce")],
    food: 0,
  },
  thighs: {
    key: "thighs",
    name: "Roast chicken thighs",
    batch: 80,
    pan: 20,
    holdMin: 150,
    stages: [{ verb: "Trim and season", at: "table", min: 0.06, keeps: true }, { verb: "Roast", at: "oven", min: 35, perPan: 0.4 }, pack(0.01, "Lid and label")],
    food: 0,
  },
  risotto: {
    key: "risotto",
    name: "Mushroom risotto",
    batch: 30,
    pan: 30,
    holdMin: 75,
    stages: [{ verb: "Dice and slice", at: "table", min: 0.05, keeps: true }, { verb: "Stir", at: "range", min: 25, vessel: "pot", hands: 1 }, pack(0.02, "Pan up")],
    food: 1,
  },
  mac: {
    key: "mac",
    name: "Baked mac and cheese",
    batch: 60,
    pan: 30,
    holdMin: 180,
    stages: [
      { verb: "Grate the cheese", at: "table", min: 0.04, keeps: true },
      { verb: "Cheese sauce", at: "range", min: 20, vessel: "pot", hands: 0.5 },
      { verb: "Fold and pan", at: "table", min: 0.04 },
      { verb: "Bake", at: "oven", min: 25, perPan: 0.3 },
      pack(0.01, "Lid and label"),
    ],
    reheat: [{ verb: "Reheat", at: "oven", min: 30, perPan: 0.3 }, pack(0.01, "Lid and label")],
    food: 1,
  },
  tacos: {
    key: "tacos",
    name: "Carne asada tacos",
    batch: 20,
    pan: 20,
    holdMin: 80,
    stages: [
      { verb: "Slice, make salsa", at: "table", min: 0.12, keeps: true },
      { verb: "Sear the steak", at: "range", min: 8, vessel: "skillet", hands: 0.5 },
      { verb: "Warm tortillas", at: "range", min: 6, vessel: "skillet", hands: 1 },
      pack(0.08, "Build and wrap"),
    ],
    food: 0,
  },
  braise: {
    key: "braise",
    name: "Short rib braise",
    batch: 100,
    pan: 20,
    holdMin: 240,
    stages: [{ verb: "Trim and season", at: "table", min: 0.06, keeps: true }, { verb: "Braise", at: "oven", min: 150, perPan: 0.5 }, pack(0.03, "Portion and sauce")],
    reheat: [{ verb: "Reheat", at: "oven", min: 30, perPan: 0.3 }, pack(0.03, "Portion and sauce")],
    food: 0,
  },
} as const satisfies Record<string, MorningDish>;

/** What every meal gets whatever the menu: a salad and bread, cut and boxed at the table, kept cold. */
export const SIDES: MorningDish = {
  key: "sides",
  name: "Salad and bread",
  batch: 50,
  pan: 25,
  holdMin: Infinity,
  stages: [{ verb: "Wash and cut", at: "table", min: 0.1, keeps: true }, pack(0.12, "Box the sides")],
  food: 2,
};

/** The menu's three places, the share of the meals each takes, the dish as written and the one that does its job. */
export const SLOTS: readonly { share: number; written: MorningDish; swap: MorningDish }[] = [
  { share: 0.4, written: DISHES.piccata, swap: DISHES.thighs },
  { share: 0.35, written: DISHES.risotto, swap: DISHES.mac },
  { share: 0.25, written: DISHES.tacos, swap: DISHES.braise },
];
/** Menus by number: bit k swaps place k. */
export const MENUS = 1 << SLOTS.length;
/** The morning's dishes: the menu's three, then the sides (place 3). */
export const menuDishes = (menu: number): MorningDish[] => [...SLOTS.map((s, k) => (menu & (1 << k) ? s.swap : s.written)), SIDES];

/** A combi out of use, minutes from 6:00: it trips at t0 and is back at t1. A program running in it stops, and runs
 *  its remaining minutes once the combi is back; nothing goes into it while it is out, and it can still be unloaded. */
export interface Outage {
  oven: number;
  t0: number;
  t1: number;
}

/** Cooks on shift (one only where a figure follows a single cook: `soonest`). */
export type Crew = 1 | 2 | 3 | 4;
export interface MorningSettings {
  meals: number;
  cooks: Crew;
  menu: number;
  /** Prep that keeps, and the dishes that keep, done the day before. */
  ahead: boolean;
  /** When this kitchen's van leaves, minutes from 6:00 (DOOR, 10:30, unless it has farther to drive). */
  door?: number;
  /** This kitchen's portions of each place (the sides last), when another kitchen cooks the rest; else each place's
   *  share of the meals (portionsFor). */
  portions?: readonly number[];
  /** The equipment, when not as built (KIT). */
  kit?: Kit;
  /** Combis out of use this morning. */
  out?: readonly Outage[];
  /** The dishes, in place of the menu's (no sides unless listed), each with its entry in `portions`. */
  dishes?: readonly MorningDish[];
}

/** The dishes cooked for these settings: the menu's three and the sides, unless the settings list their own. */
export const dishesOf = (s: MorningSettings): readonly MorningDish[] => s.dishes ?? menuDishes(s.menu);

/** When the van leaves for these settings. */
export const doorOf = (s: MorningSettings): number => s.door ?? DOOR;
/** The equipment for these settings. */
export const kitOf = (s: MorningSettings): Kit => s.kit ?? KIT;

/** One stretch of a cook's work. */
export interface Job {
  cook: number;
  /** The batch's number in the morning. */
  batch: number;
  at: Station;
  /** The burner, the oven or the table place it is at; on the range, the half of it the cook stands at (with a second
   *  range, 2 and 3 are its halves; burners 6 to 11 are its own). */
  spot: number;
  side?: number;
  /** The menu place (0..2) whose dish it is. */
  slot: number;
  verb: string;
  kind: "prep" | "range" | "load" | "unload" | "pack";
  t0: number;
  t1: number;
  hands: number;
}
/** A pot or a pan on a burner. */
export interface Burn {
  burner: number;
  batch: number;
  slot: number;
  vessel: Vessel;
  t0: number;
  t1: number;
}
/** An oven's load: loading from t0 to t1, its program to t2, waiting shut for free hands to tu, unloading to t3. */
export interface Load {
  oven: number;
  batches: number[];
  slot: number;
  verb: string;
  pans: number;
  t0: number;
  t1: number;
  t2: number;
  tu: number;
  t3: number;
}
/** A stretch in which cooks stood free while work was ready for a station with no room left: no burner or place at
 * a range, no oven free, no table place. `at`: the station of the most pressing work waiting. */
export interface Wait {
  t0: number;
  t1: number;
  cooks: number[];
  at: Station;
}
export interface BatchOut {
  slot: number;
  /** The earliest its cooking could start, minutes from 6:00: the plan's hold on it (in a morning carried on from a
   * plan, when the plan started it). */
  release: number;
  /** When its cooking started, or -1 if it never did. */
  started: number;
  portions: number;
  pans: number;
  /** When its cooking finished, and when it was packed. `pans`: the hotel pans its packing fills (a pan part filled
   * by one batch and topped up by the next counts at the batch that starts it). */
  cooked: number;
  packed: number;
}

export interface Morning {
  settings: MorningSettings;
  /** Per place, how much earlier than its holding time allows its cooking may start. */
  shift: number[];
  jobs: Job[];
  burns: Burn[];
  loads: Load[];
  waits: Wait[];
  batches: BatchOut[];
  /** The van leaves when the last pan is packed, at its time (10:30) at the soonest; `late` is how far past it. */
  depart: number;
  late: number;
  /** Everything packed: false only when the horizon ran out first. */
  finished: boolean;
  /** Portions held longer than they stay at their best, by lunch: per menu place, and in all. */
  pastBest: number;
  pastBestBySlot: number[];
  /** When each place's last pan was packed. */
  lastPacked: number[];
  /** Cooked earlier to make the van at 10:30: the portions past their best by lunch, or null if no start makes it. */
  onTimePastBest: number | null;
  pans: number;
  /** Crew-minutes of hands-on work this morning, and moved to the day before. */
  handsMin: number;
  aheadMin: number;
  /** The station that was fullest over the last 90 minutes of work: range burners, oven time, hands, table places. */
  bottleneck: Station | "hands";
  use: Record<Station | "hands", number>;
}

/* ---------------------------------------------------------------------------------------------------------------- */

interface Batch {
  id: number;
  slot: number;
  i: number;
  portions: number;
  pans: number;
  stages: readonly Stage[];
  stageMins: number[];
  tails: number[];
  hotAt: Uint8Array;
  lastCook: number;
  next: number;
  busy: boolean;
  ready: number;
  /** The earliest the first stage off the table may start (its holding time counted back from lunch). */
  release: number;
  /** When that stage did start, or -1. */
  started: number;
  firstCook: number;
  cooked: number;
  packed: number;
}

const EPS = 1e-6;
/** Releases kept from another plan (carryOn): each batch's cooking starts no earlier than that plan had it. */
type Keep = readonly number[];
const stageMin = (s: Stage, b: { portions: number; pans: number }) =>
  s.at === "table" ? s.min * b.portions : s.at === "range" ? s.min : s.min + 2 * b.pans * (s.perPan ?? 0);
/** A stage's hands-on crew-minutes for a batch. */
const handsOf = (s: Stage, b: { portions: number; pans: number }) =>
  s.at === "table" ? s.min * b.portions : s.at === "range" ? s.min * (s.hands ?? 1) : 2 * b.pans * (s.perPan ?? 0);

/** Exact ready-queue priority comparator: hot desc, remaining tail desc, slot asc, batch index asc. */
function batchBefore(a: Batch, b: Batch): boolean {
  const ha = a.hotAt[a.next]!;
  const hb = b.hotAt[b.next]!;
  if (ha !== hb) return ha > hb;
  const ta = a.tails[a.next]!;
  const tb = b.tails[b.next]!;
  if (ta !== tb) return ta > tb;
  if (a.slot !== b.slot) return a.slot < b.slot;
  return a.i < b.i;
}

/** Flat binary min-heap of (batch, stageIdx) entries ordered by `batchBefore`, with lazy stale skipping. */
class ReadyHeap {
  private bs: Batch[] = [];
  private ns: number[] = [];

  push(b: Batch, stage: number): void {
    const bs = this.bs;
    const ns = this.ns;
    let i = bs.length;
    bs.push(b);
    ns.push(stage);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!batchBefore(b, bs[p]!)) break;
      bs[i] = bs[p]!;
      ns[i] = ns[p]!;
      i = p;
    }
    bs[i] = b;
    ns[i] = stage;
  }

  private popRaw(): Batch {
    const bs = this.bs;
    const ns = this.ns;
    const top = bs[0]!;
    const lastB = bs.pop()!;
    const lastN = ns.pop()!;
    const len = bs.length;
    if (len > 0) {
      let i = 0;
      for (;;) {
        const l = (i << 1) + 1;
        if (l >= len) break;
        let c = l;
        const r = l + 1;
        if (r < len && batchBefore(bs[r]!, bs[l]!)) c = r;
        if (!batchBefore(bs[c]!, lastB)) break;
        bs[i] = bs[c]!;
        ns[i] = ns[c]!;
        i = c;
      }
      bs[i] = lastB;
      ns[i] = lastN;
    }
    return top;
  }

  peekValid(): Batch | null {
    const bs = this.bs;
    const ns = this.ns;
    while (bs.length > 0) {
      const b = bs[0]!;
      if (!b.busy && b.next === ns[0]!) return b;
      this.popRaw();
    }
    return null;
  }

  popValid(): Batch | null {
    const b = this.peekValid();
    if (!b) return null;
    this.popRaw();
    return b;
  }
}

/** Flat binary min-heap of held batches ordered by `release` ascending. */
class HeldHeap {
  private bs: Batch[] = [];

  get length(): number {
    return this.bs.length;
  }

  peek(): Batch | undefined {
    return this.bs[0];
  }

  push(b: Batch): void {
    const bs = this.bs;
    let i = bs.length;
    bs.push(b);
    const rel = b.release;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (rel >= bs[p]!.release) break;
      bs[i] = bs[p]!;
      i = p;
    }
    bs[i] = b;
  }

  pop(): Batch {
    const bs = this.bs;
    const top = bs[0]!;
    const last = bs.pop()!;
    const len = bs.length;
    if (len > 0) {
      const rel = last.release;
      let i = 0;
      for (;;) {
        const l = (i << 1) + 1;
        if (l >= len) break;
        let c = l;
        const r = l + 1;
        if (r < len && bs[r]!.release < bs[l]!.release) c = r;
        if (rel <= bs[c]!.release) break;
        bs[i] = bs[c]!;
        i = c;
      }
      bs[i] = last;
    }
    return top;
  }
}

/** The batches a dish is cooked in for these portions: as few as its batch size allows, the portions shared evenly. */
function batchesFor(d: MorningDish, slot: number, portions: number, ahead: boolean): Batch[] {
  if (portions <= 0) return [];
  const stages = ahead && d.reheat ? d.reheat : ahead ? d.stages.filter((s) => !s.keeps) : d.stages;
  const sLen = stages.length;
  let firstCook = -1;
  let lastCook = -1;
  const hotAt = new Uint8Array(sLen);
  for (let j = 0; j < sLen; j++) {
    if (stages[j]!.at !== "table") {
      if (firstCook < 0) firstCook = j;
      lastCook = j;
    }
    if (j > 0 && stages[j - 1]!.at !== "table") hotAt[j] = 1;
  }
  const n = Math.ceil(portions / d.batch - EPS);
  const out: Batch[] = [];
  let left = portions;
  for (let i = 0; i < n; i++) {
    const p = Math.round(left / (n - i));
    left -= p;
    const pans = Math.ceil(p / d.pan - EPS);
    const dim = { portions: p, pans };
    const stageMins = new Array<number>(sLen);
    for (let j = 0; j < sLen; j++) stageMins[j] = stageMin(stages[j]!, dim);
    // Match exact forward-sum order of `tail(b)` for bit-exact tie comparisons.
    const tails = new Array<number>(sLen);
    for (let j = 0; j < sLen; j++) {
      let m = 0;
      for (let k = j; k < sLen; k++) m += stageMins[k]!;
      tails[j] = m;
    }
    out.push({ id: 0, slot, i, portions: p, pans, stages, stageMins, tails, hotAt, lastCook, next: 0, busy: false, ready: 0, release: 0, started: -1, firstCook, cooked: -1, packed: -1 });
  }
  return out;
}

/** What each place's dish takes of the meals (shares rounded so they sum to the meals), then the sides: every meal. */
export function portionsFor(meals: number): number[] {
  const out = SLOTS.map((s) => Math.floor(meals * s.share));
  let left = meals - out.reduce((a, b) => a + b, 0);
  for (let k = 0; left > 0; k = (k + 1) % out.length, left--) out[k]!++;
  return [...out, meals];
}

function schedule(s: MorningSettings, shift: readonly number[], fresh: boolean, keep?: Keep): Morning {
  const dishes = dishesOf(s);
  const kit = kitOf(s);
  /** Each combi's times out, in order. */
  const hasOut = (s.out?.length ?? 0) > 0;
  const downs = Array.from({ length: kit.ovens }, (_, o) => (hasOut ? (s.out ?? []).filter((u) => u.oven === o && u.t1 > u.t0).sort((a, b) => a.t0 - b.t0) : []));
  const door = doorOf(s);
  const portions = s.portions ?? portionsFor(s.meals);
  const batchesBySlot: Batch[][] = dishes.map((d, k) => batchesFor(d, k, portions[k]!, s.ahead));
  const batches: Batch[] = [];
  for (let k = 0; k < batchesBySlot.length; k++) {
    const slotBatches = batchesBySlot[k]!;
    for (let j = 0; j < slotBatches.length; j++) {
      const b = slotBatches[j]!;
      b.id = batches.length;
      batches.push(b);
    }
  }
  // The work moved to the day before: the prep that keeps, or all but the packing of a dish that keeps.
  let aheadMin = 0;
  if (s.ahead)
    dishes.forEach((d, k) => {
      const moved = d.reheat ? d.stages.slice(0, -1) : d.stages.filter((st) => st.keeps);
      for (const b of batchesFor(d, k, portions[k]!, false)) for (const st of moved) aheadMin += handsOf(st, b);
    });
  // Each batch's cooking starts as early as lets it be cooked (out of its pot, its oven program done) just as its
  // holding time runs back from lunch, but no more than EARLY before just in time for the van (its stages from the
  // first off the table to the end); its shift moves that earlier, only as far as its holding time allows if `fresh`.
  for (let bi = 0; bi < batches.length; bi++) {
    const b = batches[bi]!;
    if (b.firstCook < 0) continue;
    const d = dishes[b.slot]!;
    const last = b.lastCook;
    const tailMin = b.tails[b.firstCook]!;
    let chain = 0;
    for (let j = b.firstCook; j <= last; j++) {
      const st = b.stages[j]!;
      chain += st.at === "oven" ? st.min + b.pans * (st.perPan ?? 0) : b.stageMins[j]!;
    }
    const floor = SERVE - d.holdMin - chain;
    const soon = door - tailMin - EARLY;
    const sh = shift[b.slot] ?? 0;
    b.release = keep?.[b.id] ?? Math.max(0, fresh ? Math.max(floor, soon - sh) : Math.max(floor, soon) - sh);
  }
  const nBurners = kit.ranges * RANGE_BURNERS;

  const spare = new Array<number>(s.cooks).fill(1);
  /** Whether combi o is out at time t; and when a program put in it at `a` for `min` minutes ends, its minutes run only
   *  while the combi is not out. */
  const downAt = (o: number, tNow: number) => {
    const ds = downs[o]!;
    for (let i = 0; i < ds.length; i++) {
      const d = ds[i]!;
      if (tNow >= d.t0 - EPS && tNow < d.t1 - EPS) return true;
    }
    return false;
  };
  const progEnd = (o: number, a: number, min: number) => {
    const ds = downs[o]!;
    if (ds.length === 0) return a + min;
    let at = a;
    let left = min;
    for (let i = 0; i < ds.length; i++) {
      const d = ds[i]!;
      if (d.t1 <= at) continue;
      if (at + left <= d.t0) break;
      left -= Math.max(0, d.t0 - at);
      at = d.t1;
    }
    return at + left;
  };
  /** Where each cook last worked: the station, and on the range the burner column (0..2). */
  const whereAt: (Station | null)[] = new Array(s.cooks).fill(null);
  const whereCol = new Int32Array(s.cooks);
  const whereSpot = new Int32Array(s.cooks);
  for (let c = 0; c < s.cooks; c++) {
    whereCol[c] = c % 3;
    whereSpot[c] = c % TABLE_SPOTS;
  }
  const burner: (Batch | null)[] = new Array(nBurners).fill(null);
  const rangeFreeCount = new Int32Array(kit.ranges).fill(RANGE_BURNERS);
  /** The cook at each half of each range (-1: free), and the pans each cook has on it. */
  const place = new Int32Array(kit.ranges * RANGE_PLACES).fill(-1);
  const cookPlace = new Int32Array(s.cooks).fill(-1);
  const onRange = new Int32Array(s.cooks);
  const table: boolean[] = new Array(TABLE_SPOTS).fill(false);
  let freeTableCount = TABLE_SPOTS;
  type Oven = { phase: "idle" | "load" | "run" | "wait" | "unload"; load: Load | null; batches: Batch[]; stage: Stage | null; until: number };
  const ovens: Oven[] = Array.from({ length: kit.ovens }, () => ({ phase: "idle", load: null, batches: [], stage: null, until: 0 }));
  type Run = { end: number; done: () => void };
  // Descending by `end`; ties keep older entry closer to the tail so `pop()` matches stable sort + shift().
  const running: Run[] = [];
  const pushRun = (r: Run) => {
    let i = running.length;
    running.push(r);
    while (i > 0 && running[i - 1]!.end <= r.end) {
      running[i] = running[i - 1]!;
      i--;
    }
    running[i] = r;
  };
  const jobs: Job[] = [];
  const burns: Burn[] = [];
  const loads: Load[] = [];
  const waits: Wait[] = [];
  let handsMin = 0;

  const tableQ = new ReadyHeap();
  const ovenQ = new ReadyHeap();
  const rangeFullQ = new ReadyHeap();
  const rangePartQ = new ReadyHeap();
  const heldQ = new HeldHeap();
  let remaining = batches.length;
  let t = 0;

  const enqueueReady = (b: Batch) => {
    const st = b.stages[b.next]!;
    if (st.at === "table") tableQ.push(b, b.next);
    else if (st.at === "oven") ovenQ.push(b, b.next);
    else if ((st.hands ?? 1) >= 1 - EPS) rangeFullQ.push(b, b.next);
    else rangePartQ.push(b, b.next);
  };

  for (let i = 0; i < batches.length; i++) {
    const b = batches[i]!;
    if (b.next >= b.stages.length) {
      remaining--;
    } else if (b.next === b.firstCook && b.release > EPS) {
      heldQ.push(b);
    } else {
      enqueueReady(b);
    }
  }

  const pickCookTable = (): number => {
    let best = -1;
    let bestScore = Infinity;
    for (let c = 0; c < s.cooks; c++) {
      if (spare[c]! < 1 - EPS) continue;
      const score = (whereAt[c] === "table" ? 0 : 10) + c * 0.01;
      if (score < bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best;
  };
  const pickCookOven = (o: number): number => {
    let best = -1;
    let bestScore = Infinity;
    for (let c = 0; c < s.cooks; c++) {
      if (spare[c]! < 1 - EPS) continue;
      const atOven = whereAt[c] === "oven";
      const score = (atOven ? 0 : 10) + (atOven && whereSpot[c] === o ? -1 : 0) + c * 0.01;
      if (score < bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best;
  };
  const findFreeRangePlace = (): number => {
    for (let p = 0; p < place.length; p++) if (place[p] === -1 && rangeFreeCount[(p / RANGE_PLACES) | 0]! > 0) return p;
    return -1;
  };
  const pickCookRange = (hands: number, free: number): number => {
    let best = -1;
    let bestScore = Infinity;
    for (let c = 0; c < s.cooks; c++) {
      if (spare[c]! < hands - EPS) continue;
      const p = cookPlace[c]!;
      const pref = p >= 0 ? (rangeFreeCount[(p / RANGE_PLACES) | 0]! > 0 ? -5 : Infinity) : free < 0 ? Infinity : 0;
      const score = (whereAt[c] === "range" ? 0 : 10) + pref + c * 0.01;
      if (score < bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best;
  };
  const maxRangeSpare = (): number => {
    const free = findFreeRangePlace();
    let best = 0;
    for (let c = 0; c < s.cooks; c++) {
      const sp = spare[c]!;
      if (sp <= best) continue;
      const p = cookPlace[c]!;
      const ok = p >= 0 ? rangeFreeCount[(p / RANGE_PLACES) | 0]! > 0 : free >= 0;
      if (ok) best = sp;
    }
    return best;
  };

  const advance = (b: Batch, endT: number) => {
    if (b.next === b.lastCook) b.cooked = endT;
    b.next++;
    b.busy = false;
    b.ready = endT;
    if (b.next >= b.stages.length) {
      b.packed = endT;
      remaining--;
    } else if (b.next === b.firstCook && b.release > t + EPS) {
      heldQ.push(b);
    } else {
      enqueueReady(b);
    }
  };

  const tryStart = (b: Batch, tNow: number): boolean => {
    const st = b.stages[b.next]!;
    const d = b.stageMins[b.next]!;
    if (st.at === "table") {
      if (freeTableCount === 0) return false;
      const c = pickCookTable();
      if (c < 0) return false;
      let spot = -1;
      for (let k = 0; k < TABLE_SPOTS; k++) if (!table[k]) { spot = k; break; }
      // The place this cook last had, when it is free.
      const mine = !table[whereSpot[c]!] ? whereSpot[c]! : spot;
      table[mine] = true;
      freeTableCount--;
      spare[c] = 0;
      whereAt[c] = "table";
      whereSpot[c] = mine;
      b.busy = true;
      const kind = b.next === b.stages.length - 1 ? "pack" : "prep";
      const endT = tNow + d;
      jobs.push({ cook: c, batch: b.id, at: "table", spot: mine, slot: b.slot, verb: st.verb, kind, t0: tNow, t1: endT, hands: 1 });
      handsMin += d;
      pushRun({
        end: endT,
        done: () => {
          table[mine] = false;
          freeTableCount++;
          spare[c] = 1;
          advance(b, endT);
        },
      });
      return true;
    }
    if (st.at === "range") {
      const hands = st.hands ?? 1;
      // Only two cooks fit at a range: one there already, minding a pan, takes the second beside it on the same range;
      // a new one comes only to a free half of a range with a burner free.
      const free = findFreeRangePlace();
      const c = pickCookRange(hands, free);
      if (c < 0) return false;
      let side = cookPlace[c]!;
      if (side < 0) {
        place[free] = c;
        cookPlace[c] = free;
        side = free;
      }
      const rIdx = (side / RANGE_PLACES) | 0;
      const r0 = rIdx * RANGE_BURNERS;
      const half = side % RANGE_PLACES;
      const front = (st.vessel ?? "pot") === "skillet" || hands >= 1;
      let bi = -1;
      let bd = Infinity;
      for (let k = r0; k < r0 + RANGE_BURNERS; k++) {
        if (burner[k]) continue;
        // On the cook's half (the middle column between them); what is worked all the time (a skillet, a pot stirred
        // throughout) to the front row, in reach, and a pot only minded to the back.
        const col = (k - r0) % 3;
        const back = k - r0 >= 3;
        const dist = (half === 0 ? col : 2 - col) + (front ? (back ? 0.6 : 0) : back ? 0 : 0.3);
        if (dist < bd) {
          bd = dist;
          bi = k;
        }
      }
      burner[bi] = b;
      rangeFreeCount[rIdx]!--;
      spare[c]! -= hands;
      onRange[c]!++;
      whereAt[c] = "range";
      whereCol[c] = side;
      b.busy = true;
      if (b.next === b.firstCook) b.started = tNow;
      const endT = tNow + d;
      jobs.push({ cook: c, batch: b.id, at: "range", spot: bi, side, slot: b.slot, verb: st.verb, kind: "range", t0: tNow, t1: endT, hands });
      burns.push({ burner: bi, batch: b.id, slot: b.slot, vessel: st.vessel ?? "pot", t0: tNow, t1: endT });
      handsMin += d * hands;
      pushRun({
        end: endT,
        done: () => {
          burner[bi] = null;
          rangeFreeCount[rIdx]!++;
          spare[c]! += hands;
          if (--onRange[c]! === 0) {
            place[cookPlace[c]!] = -1;
            cookPlace[c] = -1;
          }
          advance(b, endT);
        },
      });
      return true;
    }
    // An oven: the first idle one; the load is every batch of this dish ready for this stage, up to its pans.
    let o = -1;
    for (let k = 0; k < kit.ovens; k++) {
      if (ovens[k]!.phase === "idle" && !downAt(k, tNow)) {
        o = k;
        break;
      }
    }
    if (o < 0) return false;
    const c = pickCookOven(o);
    if (c < 0) return false;
    const group: Batch[] = [b];
    const groupIds: number[] = [b.id];
    let pans = b.pans;
    const slotBatches = batchesBySlot[b.slot]!;
    for (let xi = 0; xi < slotBatches.length; xi++) {
      const x = slotBatches[xi]!;
      if (x === b || x.busy || x.next !== b.next || x.ready > tNow + EPS || x.next >= x.stages.length) continue;
      if (x.next === x.firstCook && x.release > tNow + EPS) continue;
      if (pans + x.pans > OVEN_PANS) continue;
      group.push(x);
      groupIds.push(x.id);
      pans += x.pans;
    }
    const per = st.perPan ?? 0;
    const tl = pans * per;
    const ov = ovens[o]!;
    const t1 = tNow + tl;
    const t2 = progEnd(o, t1, st.min);
    const load: Load = { oven: o, batches: groupIds, slot: b.slot, verb: st.verb, pans, t0: tNow, t1, t2, tu: t2, t3: t2 };
    loads.push(load);
    ov.phase = "load";
    ov.load = load;
    ov.batches = group;
    ov.stage = st;
    for (let gi = 0; gi < group.length; gi++) {
      const x = group[gi]!;
      x.busy = true;
      if (x.next === x.firstCook) x.started = tNow;
    }
    spare[c] = 0;
    whereAt[c] = "oven";
    whereSpot[c] = o;
    jobs.push({ cook: c, batch: b.id, at: "oven", spot: o, slot: b.slot, verb: `Load: ${st.verb.toLowerCase()}`, kind: "load", t0: tNow, t1, hands: 1 });
    handsMin += tl;
    pushRun({
      end: t1,
      done: () => {
        spare[c] = 1;
        ov.phase = "run";
        pushRun({
          end: load.t2,
          done: () => {
            ov.phase = "wait";
            for (let gi = 0; gi < group.length; gi++) {
              const x = group[gi]!;
              if (x.next === x.lastCook) x.cooked = load.t2;
            }
          },
        });
      },
    });
    return true;
  };

  const tryUnload = (o: number, tNow: number): boolean => {
    const ov = ovens[o]!;
    const c = pickCookOven(o);
    if (c < 0) return false;
    const load = ov.load!;
    const tl = load.pans * (ov.stage!.perPan ?? 0);
    const endT = tNow + tl;
    load.tu = tNow;
    ov.phase = "unload";
    spare[c] = 0;
    whereAt[c] = "oven";
    whereSpot[c] = o;
    jobs.push({ cook: c, batch: load.batches[0]!, at: "oven", spot: o, slot: load.slot, verb: "Unload", kind: "unload", t0: tNow, t1: endT, hands: 1 });
    handsMin += tl;
    pushRun({
      end: endT,
      done: () => {
        spare[c] = 1;
        load.t3 = endT;
        const group = ov.batches;
        ov.phase = "idle";
        ov.load = null;
        ov.batches = [];
        for (let gi = 0; gi < group.length; gi++) {
          const x = group[gi]!;
          const cooked = x.cooked;
          advance(x, endT);
          if (cooked >= 0) x.cooked = cooked;
        }
      },
    });
    return true;
  };

  const deferredPart: Batch[] = [];
  let finished = false;
  for (let guard = 0; guard < 200000; guard++) {
    // Finish what ends now, in the order it ends.
    while (running.length > 0 && running[running.length - 1]!.end <= t + EPS) running.pop()!.done();
    // Move newly released batches into their station ready queues.
    while (heldQ.length > 0 && heldQ.peek()!.release <= t + EPS) enqueueReady(heldQ.pop());
    // Start what can: ovens waiting to be unloaded first, then the ready stages, least time to spare first.
    for (let o = 0; o < kit.ovens; o++) if (ovens[o]!.phase === "wait") tryUnload(o, t);
    for (;;) {
      let maxSp = 0;
      for (let c = 0; c < s.cooks; c++) if (spare[c]! > maxSp) maxSp = spare[c]!;
      if (maxSp < EPS) break;
      const hasFullCook = maxSp >= 1 - EPS;
      const canTable = hasFullCook && freeTableCount > 0;
      let canOven = false;
      if (hasFullCook) {
        for (let k = 0; k < kit.ovens; k++) if (ovens[k]!.phase === "idle" && !downAt(k, t)) { canOven = true; break; }
      }
      const rSp = maxRangeSpare();
      const canRangeFull = rSp >= 1 - EPS;
      const canRangePart = rSp > EPS;

      let best: Batch | null = null;
      let src = 0;
      if (canTable) {
        const b = tableQ.peekValid();
        if (b) { best = b; src = 1; }
      }
      if (canOven) {
        const b = ovenQ.peekValid();
        if (b && (!best || batchBefore(b, best))) { best = b; src = 2; }
      }
      if (canRangeFull) {
        const b = rangeFullQ.peekValid();
        if (b && (!best || batchBefore(b, best))) { best = b; src = 3; }
      }
      if (canRangePart) {
        const b = rangePartQ.peekValid();
        if (b && (!best || batchBefore(b, best))) { best = b; src = 4; }
      }
      if (!best) break;
      if (src === 1) tableQ.popValid();
      else if (src === 2) ovenQ.popValid();
      else if (src === 3) rangeFullQ.popValid();
      else rangePartQ.popValid();

      if (!tryStart(best, t)) {
        // Only possible for non-standard partial range hands > rSp.
        deferredPart.push(best);
      }
    }
    if (deferredPart.length > 0) {
      for (let i = 0; i < deferredPart.length; i++) {
        const b = deferredPart[i]!;
        rangePartQ.push(b, b.next);
      }
      deferredPart.length = 0;
    }
    if (remaining === 0) {
      finished = true;
      break;
    }
    // The next moment anything can change: a stage ending, or a release coming due.
    let next = running.length > 0 ? running[running.length - 1]!.end : Infinity;
    if (heldQ.length > 0) {
      const hr = heldQ.peek()!.release;
      if (hr < next) next = hr;
    }
    // A combi that is out comes back.
    if (hasOut) {
      for (let o = 0; o < downs.length; o++) {
        const ds = downs[o]!;
        for (let i = 0; i < ds.length; i++) {
          const d = ds[i]!;
          if (d.t1 > t + EPS && d.t1 < next) next = d.t1;
        }
      }
    }
    if (!Number.isFinite(next) || next > HORIZON) break;
    // Cooks with their hands free while work is ready: none of it could start, so it waits for room at its station.
    if (next > t + EPS) {
      let idleCount = 0;
      for (let c = 0; c < s.cooks; c++) if (spare[c]! > 1 - EPS) idleCount++;
      if (idleCount > 0) {
        let stuck: Batch | null = tableQ.peekValid();
        let cand = ovenQ.peekValid();
        if (cand && (!stuck || batchBefore(cand, stuck))) stuck = cand;
        cand = rangeFullQ.peekValid();
        if (cand && (!stuck || batchBefore(cand, stuck))) stuck = cand;
        cand = rangePartQ.peekValid();
        if (cand && (!stuck || batchBefore(cand, stuck))) stuck = cand;
        if (stuck) {
          const idle: number[] = [];
          for (let c = 0; c < s.cooks; c++) if (spare[c]! > 1 - EPS) idle.push(c);
          const at = stuck.stages[stuck.next]!.at;
          const w = waits[waits.length - 1];
          let sameCooks = w !== undefined && Math.abs(w.t1 - t) < EPS && w.at === at && w.cooks.length === idle.length;
          if (sameCooks) {
            for (let i = 0; i < idle.length; i++) if (w!.cooks[i] !== idle[i]) { sameCooks = false; break; }
          }
          if (sameCooks) w!.t1 = next;
          else waits.push({ t0: t, t1: next, cooks: idle, at });
        }
      }
    }
    t = Math.max(t, next);
  }

  let last = 0;
  for (let i = 0; i < batches.length; i++) if (batches[i]!.packed > last) last = batches[i]!.packed;
  // The hotel pans each batch fills when packed: a dish's portions go into whole pans in the order they are packed,
  // so three skillets of cutlets fill one pan between them.
  const packPans = new Array<number>(batches.length).fill(0);
  for (let k = 0; k < dishes.length; k++) {
    const d = dishes[k]!;
    let cum = 0;
    const mine = batchesBySlot[k]!.slice().sort((a, b) => (a.packed < 0 ? Infinity : a.packed) - (b.packed < 0 ? Infinity : b.packed) || a.i - b.i);
    for (let i = 0; i < mine.length; i++) {
      const b = mine[i]!;
      const before = Math.ceil(cum / d.pan - EPS);
      cum += b.portions;
      packPans[b.id] = Math.ceil(cum / d.pan - EPS) - before;
    }
  }
  const depart = finished ? Math.max(door, last) : HORIZON;
  const late = depart - door;
  const lunch = SERVE + late;
  const pastBestBySlot = dishes.map(() => 0);
  const lastPacked = dishes.map(() => 0);
  for (const b of batches) lastPacked[b.slot] = Math.max(lastPacked[b.slot]!, b.packed < 0 ? HORIZON : b.packed);
  for (const b of batches) if (b.cooked >= 0 && lunch - b.cooked > dishes[b.slot]!.holdMin + EPS) pastBestBySlot[b.slot]! += b.portions;

  // How full each station was over the last 90 minutes of work.
  const w1 = Math.max(60, last);
  const w0 = w1 - 90;
  const over = (a: number, b: number) => Math.max(0, Math.min(b, w1) - Math.max(a, w0));
  let burnerMin = 0;
  for (const x of burns) burnerMin += over(x.t0, x.t1);
  let ovenMin = 0;
  for (const x of loads) ovenMin += over(x.t0, x.t3);
  let handMin = 0;
  let tableMin = 0;
  for (const j of jobs) {
    handMin += over(j.t0, j.t1) * j.hands;
    if (j.at === "table") tableMin += over(j.t0, j.t1);
  }
  const use = { range: burnerMin / (nBurners * 90), oven: ovenMin / (kit.ovens * 90), hands: handMin / (s.cooks * 90), table: tableMin / (TABLE_SPOTS * 90) };
  const bottleneck = (Object.keys(use) as (keyof typeof use)[]).reduce((a, b) => (use[b] > use[a] + EPS ? b : a), "range" as keyof typeof use);

  return {
    settings: s,
    shift: [...shift],
    jobs,
    burns,
    loads,
    waits,
    batches: batches.map((b, i) => ({ slot: b.slot, release: b.release, started: b.started, portions: b.portions, pans: packPans[i]!, cooked: b.cooked, packed: b.packed })),
    depart,
    late,
    finished,
    pastBest: pastBestBySlot.reduce((a, b) => a + b, 0),
    pastBestBySlot,
    lastPacked,
    onTimePastBest: late <= 0.5 ? pastBestBySlot.reduce((a, b) => a + b, 0) : null,
    pans: packPans.reduce((a, b) => a + b, 0),
    handsMin,
    aheadMin,
    bottleneck,
    use,
  };
}

/** Run the morning, moving each dish that is packed late earlier by its lateness, until the van is made or nothing moves. */
function settle(s: MorningSettings, fresh: boolean, from: readonly number[] | null = null): Morning {
  let shift = from ? [...from] : new Array<number>(SLOTS.length + 1).fill(0);
  let cur = schedule(s, shift, fresh);
  let best = cur;
  for (let k = 0; k < 12 && cur.late > 0.5; k++) {
    const next = shift.map((x, d) => Math.min(SERVE, x + Math.max(0, cur.lastPacked[d]! - doorOf(s))));
    if (next.every((x, d) => Math.abs(x - shift[d]!) < 0.5)) break;
    shift = next;
    cur = schedule(s, shift, fresh);
    if (cur.late < best.late - 0.5 || (Math.abs(cur.late - best.late) <= 0.5 && cur.pastBest < best.pastBest)) best = cur;
  }
  return best;
}

/**
 * The morning for these settings: each dish cooked just in time for the van, moved earlier where that is late, but
 * never so early that it is past its best at lunch. When that misses the van, the same without the limit says what
 * making the van would cost; when that misses it too, every dish started earlier by the same added time, the least
 * that makes the van (halved down to five minutes), if starting everything at 6:00 makes it at all. A plan that makes
 * the van that way with nothing past its best is the plan.
 */
export function planMorning(s: MorningSettings): Morning {
  const plan = settle(s, true);
  if (plan.late <= 0.5) return plan;
  let rush = settle(s, false, plan.shift);
  if (rush.late > 0.5) {
    const earlier = (add: number) => schedule(s, plan.shift.map((x) => Math.min(SERVE, x + add)), false);
    rush = earlier(SERVE);
    let lo = 0;
    let hi = SERVE;
    while (rush.late <= 0.5 && hi - lo > 5) {
      const mid = Math.round((lo + hi) / 2);
      const m = earlier(mid);
      if (m.late > 0.5) lo = mid;
      else {
        hi = mid;
        if (m.pastBest <= rush.pastBest) rush = m;
      }
    }
  }
  if (rush.late > 0.5) return { ...plan, onTimePastBest: null };
  if (rush.pastBest === 0) return rush;
  return { ...plan, onTimePastBest: rush.pastBest };
}

/** The morning with the combis out (s.out) when the kitchen keeps to `plan`, made without knowing: every dish's cooking
 *  starts no earlier than the plan had it, and the cooks take the work as it comes, as they would have. `s` is the
 *  plan's settings with the outages added. */
export function carryOn(s: MorningSettings, plan: Morning): Morning {
  return schedule(s, plan.shift, true, plan.batches.map((b) => Math.max(b.release, b.started)));
}

/**
 * The work done as soon as it can be: every dish's cooking started the moment a cook and its station can take it,
 * with no holding time to wait for and no van to make, so the plan's end is how long the work takes. The same cooks,
 * stations and rules as a morning (`planMorning`).
 */
export function soonest(s: MorningSettings): Morning {
  const portions = s.portions ?? portionsFor(s.meals);
  const n = dishesOf(s).reduce((a, d, k) => a + batchesFor(d, k, portions[k] ?? 0, s.ahead).length, 0);
  return schedule(s, [], true, new Array<number>(n).fill(0));
}

/** Whether a morning makes the van with everything still at its best at lunch. */
export const madeIt = (m: Morning) => m.finished && m.late <= 0.5 && m.pastBest === 0;

/** The most meals, in tens, that these settings get onto the van at 10:30 with every portion at its best at lunch. */
export function morningLimit(s: Omit<MorningSettings, "meals">, lo = 10, hi = 2400): number {
  if (!madeIt(planMorning({ ...s, meals: lo }))) return 0;
  // Bisection on tens of meals: lo makes it, hi does not.
  let a = lo / 10;
  let b = hi / 10;
  if (madeIt(planMorning({ ...s, meals: hi }))) return hi;
  while (b - a > 1) {
    const m = Math.floor((a + b) / 2);
    if (madeIt(planMorning({ ...s, meals: m * 10 }))) a = m;
    else b = m;
  }
  return a * 10;
}

/** Clock time for minutes from 6:00. */
export const clockOf = (m: number): string => {
  const t = Math.max(0, Math.round(m));
  const h = 6 + Math.floor(t / 60);
  return `${h > 12 ? h - 12 : h}:${String(t % 60).padStart(2, "0")}`;
};
