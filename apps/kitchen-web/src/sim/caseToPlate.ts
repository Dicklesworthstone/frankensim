/**
 * What a case of meat comes to on the plate (chapter 04, after the walk-in week). A 40 lb case of boneless beef short
 * ribs is trimmed, braised and weighed at each step, by USDA's own measurements of that cut; then the week's order
 * for Thursday's short rib lunches, and its invoice, are checked against the lunches that went out.
 *
 * Sources:
 * - Trim: USDA National Nutrient Database for Standard Reference, Release 28, NDB 23128, "Beef, chuck, short ribs,
 *   boneless, separable lean and fat, trimmed to 0" fat, all grades, raw": refuse 7%, connective tissue.
 * - Braise: USDA Table of Cooking Yields for Meat and Poultry, Release 2 (2014), NDB 23125, the same cut braised:
 *   cooking yield 66.07% (30 samples, SD 11.76 points, 44.9 to 97.3%), the hot cooked weight over the raw; moisture
 *   change -31.27% and fat change -4.18%, each of the raw weight.
 * - The order: sim/walkInWeek.ts, Thursday's short rib braise (12 oz bought a lunch, 40 lb cases).
 */
import { ITEM, MENU, THIS_WEEK } from "./walkInWeek";

/** A case of boneless short ribs, as bought (lb). */
export const CASE_LB = ITEM.ribs.caseLb;
/** The share of the raw weight trimmed off as connective tissue before it is cooked. */
export const TRIM = 0.07;
/** The braise's cooking yield, cooked over raw, as USDA measured it: mean, standard deviation, least and most. */
export const BRAISE = { mean: 0.6607, sd: 0.1176, min: 0.449, max: 0.973, n: 30 } as const;
/** Of what the braise loses, the share that is water (the rest is fat): USDA's -31.27% moisture and -4.18% fat. */
export const WATER_SHARE = 31.27 / (31.27 + 4.18);
/** Bought for each lunch of the short rib braise, as the week plans it (lb). */
export const BOUGHT_PER_LUNCH = ITEM.ribs.lbPer;
/** Thursday, the short rib braise's day in the week, and its final count. */
export const DAY_INDEX = MENU.find((m) => m.item === "ribs")!.day;
export const LUNCHES = THIS_WEEK[DAY_INDEX]!;
/** What the week's truck brought for it, as set on arrival (3 trucks, fresh, 10% over the plan): 10 cases. */
export const CASES_BOUGHT = 10;

/** On the plate for each lunch as planned (oz cooked): what the 12 oz bought comes to, trimmed and braised. */
export const planOz = (yieldFrac: number = BRAISE.mean): number => BOUGHT_PER_LUNCH * 16 * (1 - TRIM) * yieldFrac;

/** One case's weight at each step (lb), and the lunches it makes at a portion. */
export interface CaseChain {
  /** As bought. */
  raw: number;
  /** Trimmed off. */
  trim: number;
  /** Into the braise. */
  trimmed: number;
  /** Gone in the braise: water (to the steam and the juice in the pan) and fat (rendered into the juice). */
  water: number;
  fat: number;
  /** Out of the braise, the meat alone. */
  cooked: number;
  /** Whole lunches at the portion, and what is over (oz cooked). */
  lunches: number;
  overOz: number;
}

export function caseChain(yieldFrac: number, portionOz: number, rawLb: number = CASE_LB): CaseChain {
  const y = Math.min(1, Math.max(0, yieldFrac));
  const trim = rawLb * TRIM;
  const trimmed = rawLb - trim;
  const cooked = trimmed * y;
  const lost = trimmed - cooked;
  const oz = cooked * 16;
  const lunches = portionOz > 0 ? Math.floor(oz / portionOz + 1e-9) : 0;
  return { raw: rawLb, trim, trimmed, water: lost * WATER_SHARE, fat: lost * (1 - WATER_SHARE), cooked, lunches, overOz: oz - lunches * portionOz };
}

/** Bought (lb, as raw) for a number of lunches at a portion and a yield, and the cases that takes. */
export function boughtFor(lunches: number, yieldFrac: number, portionOz: number): { lb: number; cases: number } {
  const lb = (lunches * portionOz) / 16 / ((1 - TRIM) * Math.max(1e-6, yieldFrac));
  return { lb, cases: Math.ceil(lb / CASE_LB - 1e-9) };
}

/** The invoice against the lunches: what the cases bought are used for at a portion and a yield, what is left of
 *  them raw (or, if negative, how much more the lunches need), and what each plate gets if nothing is left. */
export interface InvoiceCheck {
  bought: number;
  used: number;
  left: number;
  /** Each plate's portion (oz cooked) if every pound bought went into these lunches. */
  allInOz: number;
}

export function invoiceCheck(casesBought: number, lunches: number, yieldFrac: number, portionOz: number): InvoiceCheck {
  const bought = casesBought * CASE_LB;
  const used = boughtFor(lunches, yieldFrac, portionOz).lb;
  const allInOz = lunches > 0 ? (bought * (1 - TRIM) * yieldFrac * 16) / lunches : 0;
  return { bought, used, left: bought - used, allInOz };
}
