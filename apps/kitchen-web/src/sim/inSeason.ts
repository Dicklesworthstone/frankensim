/**
 * Which fruit goes in the lunch's fruit cup, month by month (chapter 04, after the trays' costing): strawberries or
 * navel oranges, chosen from their prices alone. A fruit is in season when there is plenty of it, and then it is cheap
 * for itself: below what the same fruit cost over the year before. Strawberries are cheapest for themselves from late
 * spring into the autumn, oranges through the winter, so a kitchen that puts in the cup whichever is cheaper against
 * its own past year finds each fruit's season without a calendar, a little earlier or later as each year runs.
 *
 * Prices: the U.S. Bureau of Labor Statistics' average retail prices, U.S. city average, monthly, not seasonally
 * adjusted: strawberries, dry pint (12 oz), APU0000711415; navel oranges, per lb, APU0000711311. January 2019 to
 * October 2026; a month BLS has no price for is the straight line between its neighbours.
 *
 * A cup is the Dietary Guidelines' cup equivalent of the fruit, cut: its weight and how much of the fruit as bought is
 * left to eat are USDA Economic Research Service's (Fruit and Vegetable Prices): strawberries 0.3197 lb a cup, 94% left
 * once hulled; oranges 0.4079 lb a cup, 68% left once peeled. A cup's cost is the price a pound over that share, times
 * the cup's weight, as ERS reckons a cup equivalent's price.
 */
import { LATEST, MONTHS, monthName } from "./trayCost";

export type Fruit = "straw" | "orange";
export const FRUITS: readonly Fruit[] = ["straw", "orange"];

/** Each fruit's BLS series, its name, how it is sold, and ERS's cup equivalent and yield. */
export const FRUIT: Readonly<Record<Fruit, { id: string; name: string; plural: string; unitLb: number; unit: string; cupLb: number; yield: number }>> = {
  straw: { id: "APU0000711415", name: "Strawberries, dry pint", plural: "strawberries", unitLb: 0.75, unit: "pint (12 oz)", cupLb: 0.3197, yield: 0.94 },
  orange: { id: "APU0000711311", name: "Oranges, Navel", plural: "oranges", unitLb: 1, unit: "lb", cupLb: 0.4079, yield: 0.68 },
};

/** Dollars per unit as sold (a 12 oz pint, a pound), by month from January 2019; null where BLS has no price. */
const RAW: Readonly<Record<Fruit, readonly (number | null)[]>> = {
  straw: [
    3.279, 2.872, 2.475, 2.504, 1.972, 2.066, 2.111, 2.01, 2.153, 2.402, 2.604, 3.096,
    2.884, 2.558, 2.367, null, 2.174, 2.02, 2.02, 2.214, 2.234, 2.745, 2.934, 3.29,
    3.044, 2.893, 2.7, 2.803, 2.648, 2.318, 2.256, 2.434, 2.454, 2.687, 3.079, null,
    3.106, 3.045, 2.711, 2.777, 2.438, 2.317, 2.208, 2.558, 2.782, 3.108, 3.631, 3.856,
    3.467, 3.169, 2.649, 2.894, 2.668, 2.499, 2.421, 2.609, 2.628, 2.617, 2.965, 3.574,
    3.658, 3.049, 2.648, 2.52, 2.259, 2.059, 2.166, 2.344, 2.648, 2.629, 3.169, 3.505,
    3.295, 2.905, 2.361, 2.475, 2.397, 2.223, 2.221, 2.408, 2.573, null, null, 3.606,
    3.075, 2.929, 2.582, 2.488, 2.595, 2.516, 2.404, 2.578, 2.84, 2.806,
  ],
  orange: [
    1.344, 1.298, 1.346, 1.28, 1.331, 1.296, 1.411, 1.442, 1.426, 1.47, 1.429, 1.327,
    1.244, 1.218, 1.174, null, 1.209, 1.296, null, null, null, null, null, 1.329,
    1.303, 1.321, 1.266, 1.32, 1.317, 1.354, null, null, null, 1.49, 1.44, 1.448,
    1.427, 1.445, 1.48, 1.505, 1.546, 1.6, null, 1.703, 1.73, 1.73, 1.641, 1.485,
    1.514, 1.549, 1.509, 1.53, 1.512, 1.535, 1.591, 1.623, 1.637, 1.693, 1.664, 1.601,
    1.55, 1.532, 1.516, 1.475, 1.545, 1.582, 1.627, 1.728, 1.733, 1.805, 1.729, 1.564,
    1.531, 1.536, 1.484, 1.485, 1.564, 1.633, null, 1.795, 1.803, null, null, 1.57,
    1.536, 1.508, 1.483, 1.504, 1.542, 1.54, null, 1.709, 1.723, null,
  ],
};

/** Each series with its gaps filled along the straight line between the months either side (the last month, if
 *  missing, holds the one before). */
const FILLED: Readonly<Record<Fruit, Float64Array>> = (() => {
  const out = {} as Record<Fruit, Float64Array>;
  for (const f of FRUITS) {
    const r = RAW[f];
    const a = new Float64Array(MONTHS);
    for (let i = 0; i < MONTHS; i++) {
      const v = r[i];
      if (v != null) {
        a[i] = v;
        continue;
      }
      let lo = i - 1;
      while (lo >= 0 && r[lo] == null) lo--;
      let hi = i + 1;
      while (hi < MONTHS && r[hi] == null) hi++;
      const vl = r[lo]!;
      a[i] = hi < MONTHS ? vl + ((r[hi]! - vl) * (i - lo)) / (hi - lo) : vl;
    }
    out[f] = a;
  }
  return out;
})();

const at = (i: number) => Math.max(0, Math.min(LATEST, Math.round(i)));
/** Dollars per unit as sold that month. */
export const priceAt = (f: Fruit, i: number): number => FILLED[f][at(i)]!;
/** Whether BLS has a price for it that month (or the month shown is the line between its neighbours). */
export const reported = (f: Fruit, i: number): boolean => RAW[f][at(i)] != null;
/** Dollars a pound as bought. */
export const perLb = (f: Fruit, i: number): number => priceAt(f, i) / FRUIT[f].unitLb;
/** Dollars a cup of the fruit, cut. */
export const cupCost = (f: Fruit, i: number): number => (perLb(f, i) * FRUIT[f].cupLb) / FRUIT[f].yield;

/** The first month the figure shows: a year after the first prices, so every month has a year before it. */
export const FIRST_NOW = 12;
/** What the fruit usually costs, as the kitchen knows it in month i: its average over the twelve months before. */
export const usual = (f: Fruit, i: number): number => {
  const k = at(i);
  let s = 0;
  for (let j = k - 12; j < k; j++) s += FILLED[f][Math.max(0, j)]!;
  return s / 12;
};
/** This month's price against the usual: below 1, cheap for itself. */
export const against = (f: Fruit, i: number): number => priceAt(f, i) / usual(f, i);

/** The cup changes fruit only when the other is cheaper for itself by this much (a menu, and an order, change). */
export const MARGIN = 0.05;

/**
 * The fruit in the cup each month from FIRST_NOW to LATEST (index: month): in the first, whichever is cheaper for
 * itself; after, the same as the month before unless the other is cheaper for itself by MARGIN or more.
 */
export const SEASON: readonly Fruit[] = (() => {
  const out: Fruit[] = new Array(MONTHS).fill("straw");
  let cur: Fruit | null = null;
  for (let i = FIRST_NOW; i < MONTHS; i++) {
    const s = against("straw", i);
    const o = against("orange", i);
    if (cur === null) cur = s <= o ? "straw" : "orange";
    else if (cur === "straw" && o < s - MARGIN) cur = "orange";
    else if (cur === "orange" && s < o - MARGIN) cur = "straw";
    out[i] = cur;
  }
  return out;
})();
export const fruitIn = (i: number): Fruit => SEASON[Math.max(FIRST_NOW, at(i))]!;

/** The plans compared: strawberries every month (the menu as written), the season's fruit, oranges every month. */
export type Plan = "straw" | "season" | "orange";
export const planFruit = (p: Plan, i: number): Fruit => (p === "season" ? fruitIn(i) : p);
export const planCup = (p: Plan, i: number): number => cupCost(planFruit(p, i), i);

/** The kitchen's cups: one with each of 700 weekday lunches, 260 weekdays a year. */
export const CUPS_A_DAY = 700;
export const DAYS_A_YEAR = 260;
export const CUPS_A_MONTH = (CUPS_A_DAY * DAYS_A_YEAR) / 12;

/** The first month with a whole year of the cup behind it (December 2020): the first the figure shows. */
export const FIRST_FULL = FIRST_NOW + 11;

/** The twelve months to month i (inclusive): each plan's cost of the cups, and the months each fruit is in season. */
export function yearTo(i: number): { cost: Record<Plan, number>; months: Record<Fruit, number>; from: number; to: number } {
  const to = Math.max(FIRST_FULL, at(i));
  const from = to - 11;
  const cost: Record<Plan, number> = { straw: 0, season: 0, orange: 0 };
  const months: Record<Fruit, number> = { straw: 0, orange: 0 };
  for (let j = from; j <= to; j++) {
    for (const p of ["straw", "season", "orange"] as const) cost[p] += planCup(p, j) * CUPS_A_MONTH;
    months[fruitIn(j)]++;
  }
  return { cost, months, from, to };
}

/** The months the cup's fruit changes, from FIRST_NOW: each with the fruit it changes to. */
export const CHANGES: readonly { i: number; to: Fruit }[] = (() => {
  const out: { i: number; to: Fruit }[] = [];
  for (let i = FIRST_NOW + 1; i < MONTHS; i++) if (SEASON[i] !== SEASON[i - 1]) out.push({ i, to: SEASON[i]! });
  return out;
})();

export { LATEST, MONTHS, monthName };
