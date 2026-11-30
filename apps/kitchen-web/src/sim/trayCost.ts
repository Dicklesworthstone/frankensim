/**
 * What each catered tray costs to make, month by month, at the price the menu sells it for (chapter 04, after the case
 * to plate): the menu-engineering matrix of each tray's popularity and what it keeps, with the prices moving under it.
 *
 * A family-style lunch for 20 is four full pans on a buffet: a beef braise, braised chicken legs, mac and cheese and
 * rice, 20 portions each, at the caterer's menu prices. What a tray keeps is its price less what its ingredients cost
 * (its contribution margin, as menu engineering counts it: Kasavana and Smith, 1982), now and six months, a year or
 * two years before. The beef tray can be value-engineered: the same braise from round roast instead of chuck, or a
 * pork braise in its place, sold at the beef's price.
 *
 * Prices: the U.S. Bureau of Labor Statistics' average retail prices, U.S. city average, monthly, not seasonally
 * adjusted (series IDs below), January 2019 to October 2026. BLS has no October 2025 prices for any of them, nor April
 * 2020 for pork and rice; a month missing is the straight line between its neighbours. Only the ingredients BLS
 * prices are counted: the pantry (onions, garlic, stock, oil, spices) is left out of every tray alike.
 *
 * The menu prices, and how many of the guests take some of each tray (the caterer's own count from the lunches it
 * has served), are this kitchen's.
 */

export type Ing = "chuck" | "round" | "pork" | "legs" | "pasta" | "cheddar" | "milk" | "butter" | "rice";

/** Each ingredient's BLS series: its ID, its name, and the unit its price is per. */
export const INGREDIENTS: Readonly<Record<Ing, { id: string; name: string; unit: "lb" | "gal" }>> = {
  chuck: { id: "APU0000703213", name: "Chuck roast, USDA Choice, boneless", unit: "lb" },
  round: { id: "APU0000703311", name: "Round roast, USDA Choice, boneless", unit: "lb" },
  pork: { id: "APU0000FD4101", name: "All other pork (excluding canned ham and luncheon slices)", unit: "lb" },
  legs: { id: "APU0000706212", name: "Chicken legs, bone-in", unit: "lb" },
  pasta: { id: "APU0000701322", name: "Spaghetti and macaroni", unit: "lb" },
  cheddar: { id: "APU0000710212", name: "Cheddar cheese, natural", unit: "lb" },
  milk: { id: "APU0000709112", name: "Milk, fresh, whole, fortified", unit: "gal" },
  butter: { id: "APU0000FS1101", name: "Butter, stick", unit: "lb" },
  rice: { id: "APU0000701312", name: "Rice, white, long grain, uncooked", unit: "lb" },
};

/** The first month (January 2019), and the months there are. */
export const FIRST_YEAR = 2019;
/** Dollars per unit, by month from January 2019; null where BLS has no price. */
const RAW: Readonly<Record<Ing, readonly (number | null)[]>> = {
  chuck: [5.139, 5.145, 5.467, 5.246, 5.476, 5.517, 5.479, 5.279, 5.294, 5.131, 5.404, 5.646, 5.398, 5.368, 5.382, 5.786, 7.049, 7.165, 6.476, 5.972, 5.849, 5.749, 5.96, 6.008, 5.811, 5.991, 6.088, 5.949, 6.381, 6.635, 6.7, 6.8, 7.457, 7.397, 7.272, 6.922, 6.83, 6.83, 6.989, 7.012, 7.031, 6.705, 6.911, 6.975, 6.98, 6.73, 6.782, 6.857, 6.862, 6.819, 6.727, 6.76, 7.042, 7.011, 7.299, 7.298, 7.177, 7.305, 7.612, 7.378, 7.255, 7.513, 7.362, 7.516, 7.531, 7.649, 7.781, 7.692, 7.596, 7.301, 7.578, 7.769, 7.694, 8.104, 8.097, 7.98, 7.875, 8.197, 8.439, 8.845, 9.232, null, 9.343, 8.951, 8.709, 8.957, 8.833, 9.495, 9.607, 9.55, 9.631, 9.448, 9.186, 9.083],
  round: [5.011, 4.968, 5.16, 5.26, 5.374, 5.401, 5.458, 5.305, 5.222, 4.988, 5.211, 5.069, 5.062, 5.26, 5.175, 5.528, 6.906, 6.546, 5.884, 5.668, 5.76, 5.614, 5.522, 5.302, 5.475, 5.582, 5.625, 5.771, 5.822, 6.209, 6.1, 6.004, 6.276, 6.33, 6.426, 6.234, 6.158, 6.318, 6.295, 6.249, 6.305, 6.27, 6.121, 6.162, 6.249, 6.084, 6.049, 6.217, 6.222, 6.237, 6.221, 6.164, 6.393, 6.367, 6.625, 6.656, 6.613, 6.795, 6.846, 6.885, 6.737, 6.71, 6.974, 6.858, 6.987, 6.879, 7.121, 7.161, 7.244, 7.008, 7.141, 7.486, 7.27, 7.49, 7.557, 7.616, 7.57, 7.762, 7.909, 8.13, 8.506, null, 8.943, 8.853, 8.546, 8.587, 8.477, 8.983, 8.615, 8.962, 9.155, 8.959, 8.795, 8.367],
  pork: [2.615, 2.558, 2.582, 2.562, 2.651, 2.718, 2.722, 2.687, 2.687, 2.716, 2.74, 2.761, 2.722, 2.775, 2.762, null, 3.085, 3.152, 3.099, 3.045, 2.891, 2.989, 2.974, 2.991, 3.02, 3.001, 2.997, 3.176, 3.217, 3.381, 3.564, 3.474, 3.497, 3.565, 3.665, 3.494, 3.451, 3.479, 3.519, 3.578, 3.609, 3.683, 3.645, 3.633, 3.714, 3.642, 3.692, 3.64, 3.608, 3.588, 3.525, 3.582, 3.598, 3.458, 3.556, 3.63, 3.627, 3.743, 3.711, 3.64, 3.606, 3.564, 3.679, 3.712, 3.764, 3.645, 3.621, 3.693, 3.719, 3.703, 3.765, 3.656, 3.704, 3.632, 3.73, 3.675, 3.66, 3.616, 3.627, 3.695, 3.825, null, 3.779, 3.625, 3.767, 3.522, 3.628, 3.669, 3.755, 3.771, 3.671, 3.737, 3.679, 3.65],
  legs: [1.381, 1.417, 1.392, 1.435, 1.442, 1.415, 1.412, 1.414, 1.425, 1.429, 1.488, 1.505, 1.451, 1.479, 1.538, 1.598, 1.581, 1.602, 1.579, 1.568, 1.557, 1.551, 1.55, 1.543, 1.6, 1.553, 1.569, 1.579, 1.593, 1.611, 1.615, 1.706, 1.723, 1.709, 1.733, 1.729, 1.731, 1.797, 1.834, 1.886, 1.861, 1.882, 1.835, 1.993, 1.975, 2.013, 2.024, 1.945, 1.869, 1.843, 1.858, 1.935, 1.919, 1.998, 2.025, 2.031, 1.899, 1.917, 1.851, 1.856, 1.825, 1.752, 1.821, 1.815, 1.833, 1.771, 1.786, 1.835, 1.873, 1.83, 1.77, 1.781, 1.791, 1.792, 1.805, 1.789, 1.785, 1.815, 1.799, 1.797, 1.796, null, 1.795, 1.725, 1.735, 1.707, 1.739, 1.712, 1.786, 1.688, 1.723, 1.67, 1.739, 1.747],
  pasta: [1.217, 1.206, 1.237, 1.223, 1.197, 1.192, 1.198, 1.215, 1.184, 1.178, 1.231, 1.189, 1.225, 1.235, 1.238, 1.265, 1.26, 1.28, 1.295, 1.303, 1.256, 1.22, 1.262, 1.313, 1.314, 1.324, 1.341, 1.251, 1.336, 1.073, 1.094, 1.089, 1.077, 1.067, 1.093, 1.092, 1.116, 1.148, 1.182, 1.217, 1.291, 1.316, 1.349, 1.368, 1.357, 1.349, 1.428, 1.434, 1.475, 1.486, 1.465, 1.461, 1.458, 1.466, 1.42, 1.404, 1.41, 1.4, 1.369, 1.377, 1.425, 1.432, 1.42, 1.422, 1.377, 1.435, 1.432, 1.421, 1.431, 1.445, 1.367, 1.38, 1.366, 1.381, 1.379, 1.361, 1.322, 1.318, 1.306, 1.294, 1.205, null, 1.3, 1.311, 1.325, 1.323, 1.308, 1.343, 1.374, 1.367, 1.381, 1.374, 1.375, 1.384],
  cheddar: [5.372, 5.247, 5.193, 5.29, 5.327, 5.254, 5.349, 5.367, 5.406, 5.277, 5.309, 5.302, 5.204, 5.381, 5.329, 5.453, 5.558, 5.619, 5.517, 5.572, 5.611, 5.583, 5.589, 5.54, 5.656, 5.6, 5.682, 5.441, 5.421, 5.386, 5.392, 5.336, 5.387, 5.396, 5.326, 5.257, 5.315, 5.447, 5.486, 5.656, 5.645, 5.777, 5.855, 5.995, 6.084, 5.96, 5.933, 5.995, 5.946, 5.85, 5.922, 5.94, 5.841, 5.681, 5.911, 5.897, 5.846, 5.846, 5.65, 5.545, 5.724, 5.726, 5.689, 5.51, 5.551, 5.537, 5.599, 5.763, 5.731, 5.844, 5.676, 5.621, 5.698, 5.536, 5.737, 5.743, 5.908, 5.999, 6.041, 6.123, 6.049, null, 5.636, 5.789, 5.982, 5.987, 5.97, 6.029, 5.685, 5.96, 5.741, 5.983, 6.133, 6.127],
  milk: [2.913, 2.9, 2.944, 2.98, 2.963, 3.054, 3.031, 3.045, 3.102, 3.119, 3.189, 3.188, 3.253, 3.196, 3.248, 3.267, 3.21, 3.198, 3.255, 3.406, 3.448, 3.38, 3.425, 3.535, 3.468, 3.368, 3.348, 3.447, 3.497, 3.557, 3.627, 3.56, 3.585, 3.663, 3.671, 3.743, 3.787, 3.875, 3.917, 4.012, 4.204, 4.153, 4.156, 4.194, 4.181, 4.184, 4.218, 4.211, 4.204, 4.163, 4.098, 4.042, 4.042, 3.985, 3.971, 3.927, 3.965, 3.927, 3.997, 4.008, 3.958, 3.94, 3.893, 3.868, 3.864, 3.956, 3.983, 4.044, 4.021, 4.041, 4.138, 4.101, 4.025, 4.026, 4.05, 4.074, 4.022, 4.029, 4.162, 4.171, 4.129, null, 3.997, 4.047, 4.1, 4.026, 4.067, 4.136, 4.217, 4.317, 4.313, 4.229, 4.106, 4.101],
  butter: [4.055, 4.154, 4.261, 4.019, 4.111, 3.921, 3.977, 4.036, 3.954, 3.979, 3.713, 3.624, 3.864, 3.762, 3.857, 3.725, 3.535, 3.491, 3.572, 3.623, 3.57, 3.586, 3.325, 3.533, 3.644, 3.661, 3.643, 3.521, 3.561, 3.585, 3.599, 3.634, 3.568, 3.652, 3.477, 3.474, 3.672, 3.774, 4.076, 4.15, 4.285, 4.386, 4.552, 4.699, 4.718, 4.847, 4.639, 4.811, 4.882, 4.869, 4.663, 4.452, 4.549, 4.452, 4.465, 4.411, 4.407, 4.55, 4.52, 4.505, 4.659, 4.634, 4.484, 4.629, 4.589, 4.696, 4.897, 4.796, 5.004, 4.937, 4.794, 4.728, 4.912, 4.869, 4.816, 4.78, 4.952, 4.872, 4.797, 4.828, 4.787, null, 4.31, 4.408, 4.383, 4.314, 4.258, 4.216, 3.929, 3.816, 3.922, 4.021, 3.959, 3.977],
  rice: [0.73, 0.762, 0.757, 0.767, 0.761, 0.801, 0.798, 0.793, 0.797, 0.773, 0.721, 0.714, 0.716, 0.734, 0.733, null, 0.748, 0.749, 0.772, 0.769, 0.777, 0.766, 0.791, 0.789, 0.794, 0.779, 0.772, 0.785, 0.801, 0.778, 0.782, 0.784, 0.798, 0.788, 0.844, 0.82, 0.832, 0.83, 0.871, 0.9, 0.909, 0.924, 0.929, 0.925, 0.939, 0.963, 0.963, 0.971, 0.97, 0.959, 0.982, 0.98, 0.997, 1.003, 1.006, 0.997, 0.981, 0.96, 0.992, 0.99, 1, 1.001, 1.014, 1.025, 1.002, 1.018, 1.039, 1.085, 1.078, 1.056, 1.061, 1.032, 1.008, 1.03, 1.038, 1.031, 1.067, 1.061, 1.068, 1.059, 1.06, null, 1.065, 1.076, 1.059, 1.074, 1.06, 1.076, 1.071, 1.089, 1.1, 1.111, 1.118, 1.101],
};
export const MONTHS = RAW.chuck.length;
/** The latest month there are prices for: now. */
export const LATEST = MONTHS - 1;

const MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
/** "October 2026", "Oct 2026". */
export const monthName = (i: number): string => `${MONTH_NAMES[i % 12]} ${FIRST_YEAR + Math.floor(i / 12)}`;
export const monthShort = (i: number): string => `${MONTH_NAMES[i % 12]!.slice(0, 3)} ${FIRST_YEAR + Math.floor(i / 12)}`;

/** Each series with its gaps filled along the straight line between the months either side. */
const FILLED: Readonly<Record<Ing, Float64Array>> = (() => {
  const out = {} as Record<Ing, Float64Array>;
  for (const k of Object.keys(RAW) as Ing[]) {
    const r = RAW[k];
    const v = new Float64Array(r.length);
    for (let i = 0; i < r.length; i++) {
      const x = r[i];
      if (x != null) {
        v[i] = x;
        continue;
      }
      let a = i - 1;
      while (a >= 0 && r[a] == null) a--;
      let b = i + 1;
      while (b < r.length && r[b] == null) b++;
      if (a < 0 || b >= r.length) throw new Error(`${k}: no price either side of month ${i}`);
      v[i] = r[a]! + ((r[b]! - r[a]!) * (i - a)) / (b - a);
    }
    out[k] = v;
  }
  return out;
})();

/** An ingredient's price in month i (dollars per its unit). */
export const priceAt = (ing: Ing, i: number): number => FILLED[ing][Math.max(0, Math.min(LATEST, Math.round(i)))]!;
/** Whether BLS has a price for it that month (or the month shown is the line between its neighbours). */
export const reported = (ing: Ing, i: number): boolean => RAW[ing][Math.max(0, Math.min(LATEST, Math.round(i)))] != null;
/** Whether BLS has every ingredient's price that month. */
export const monthReported = (i: number): boolean => (Object.keys(RAW) as Ing[]).every((k) => reported(k, i));

export type TrayKey = "chuck" | "round" | "pork" | "legs" | "mac" | "rice";
export interface Tray {
  key: TrayKey;
  name: string;
  /** What goes into one full pan of it: ingredient and quantity (in the ingredient's unit). */
  uses: readonly (readonly [Ing, number])[];
  /** Of every 100 guests at a lunch it is on, how many take some: the caterer's count. */
  takes: number;
}

/** The menu's price for a full pan in each of the buffet's places (a swap in the beef's place sells at the beef's). */
export const MENU_PRICE: readonly number[] = [240, 150, 110, 60];

/** Portions in a full pan, and the trays a lunch for that many gets: one pan of each. */
export const PORTIONS = 20;

export const TRAYS: Readonly<Record<TrayKey, Tray>> = {
  chuck: { key: "chuck", name: "Braised beef", uses: [["chuck", 10]], takes: 70 },
  round: { key: "round", name: "Braised round roast", uses: [["round", 10]], takes: 60 },
  pork: { key: "pork", name: "Braised pork", uses: [["pork", 10]], takes: 45 },
  legs: { key: "legs", name: "Braised chicken legs", uses: [["legs", 12]], takes: 55 },
  mac: { key: "mac", name: "Mac and cheese", uses: [["pasta", 3], ["cheddar", 2.5], ["milk", 0.5], ["butter", 0.5]], takes: 75 },
  rice: { key: "rice", name: "Rice", uses: [["rice", 3], ["butter", 0.25]], takes: 60 },
};

/** What fills the beef tray's place: the braise as written, or one value-engineered in its place. */
export type BeefKey = "chuck" | "round" | "pork";
export const BEEF_KEYS: readonly BeefKey[] = ["chuck", "round", "pork"];
/** The buffet's four places, left to right: the beef tray's place, then the chicken and the two sides. */
export const SLOTS = 4;
export const slotKeys = (beef: BeefKey): readonly TrayKey[] => [beef, "legs", "mac", "rice"];
/** The tray as the menu was written for each place. */
export const WRITTEN: readonly TrayKey[] = slotKeys("chuck");

/** What a tray's ingredients cost in month i (dollars a full pan). */
export function costOf(key: TrayKey, i: number): number {
  let c = 0;
  for (const [ing, q] of TRAYS[key].uses) c += q * priceAt(ing, i);
  return c;
}

/** One place on the buffet: its tray, its menu price, and what it costs and keeps now and before. */
export interface Row {
  key: TrayKey;
  name: string;
  price: number;
  /** What this tray costs now, and what it cost in the month compared with. */
  cost: number;
  costThen: number;
  /** Price less cost: this tray now, and the tray as written for the place in the month compared with. */
  kept: number;
  keptThen: number;
  /** Guests of 100 who take some, and of the 20 at this lunch: those who take some and the portions left. */
  takes: number;
  taken: number;
  left: number;
}

/** The buffet's four places at month `now`, compared with month `then`, the beef tray's place filled by `beef`. */
export function menuRows(beef: BeefKey, then: number, now: number = LATEST): Row[] {
  return slotKeys(beef).map((key, s) => {
    const t = TRAYS[key];
    const price = MENU_PRICE[s]!;
    const cost = costOf(key, now);
    const taken = Math.round((t.takes * PORTIONS) / 100);
    return { key, name: t.name, price, cost, costThen: costOf(key, then), kept: price - cost, keptThen: price - costOf(WRITTEN[s]!, then), takes: t.takes, taken, left: PORTIONS - taken };
  });
}

/** The lunch as a whole: what the client pays for the four trays, what they cost now, and what is kept. */
export function lunchTotals(rows: readonly Row[]): { price: number; cost: number; kept: number; keptThen: number; left: number } {
  let price = 0;
  let cost = 0;
  let keptThen = 0;
  let left = 0;
  for (const r of rows) {
    price += r.price;
    cost += r.cost;
    keptThen += r.keptThen;
    left += r.left;
  }
  return { price, cost, kept: price - cost, keptThen, left };
}

/** How far back the figure compares: six months, a year, two years (months). */
export const COMPARE_AGO: readonly number[] = [6, 12, 24];
/** The first month the figure shows as now: two years after the first prices. */
export const FIRST_NOW = 24;

/** A seeded uniform generator (mulberry32). */
function uniform(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Who takes what at the lunch: for each of the 20 guests in the order they come down the line, the places (0..3)
 * they take some from. Each place is taken by exactly its row's `taken` guests, chosen at random on a fixed seed, and
 * every guest takes something.
 */
export function guestPlates(rows: readonly Row[], seed = 29): number[][] {
  const r = uniform(seed);
  const by: boolean[][] = Array.from({ length: PORTIONS }, () => rows.map(() => false));
  rows.forEach((row, s) => {
    const order = Array.from({ length: PORTIONS }, (_, g) => g);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      [order[i], order[j]] = [order[j]!, order[i]!];
    }
    for (let k = 0; k < Math.min(PORTIONS, row.taken); k++) by[order[k]!]![s] = true;
  });
  // A guest with an empty plate takes over one helping from the guest with the most, so the counts stay.
  for (let g = 0; g < PORTIONS; g++) {
    if (by[g]!.some(Boolean)) continue;
    let best = -1;
    let most = 1;
    for (let h = 0; h < PORTIONS; h++) {
      const n = by[h]!.filter(Boolean).length;
      if (n > most) [best, most] = [h, n];
    }
    if (best < 0) break;
    const s = by[best]!.indexOf(true);
    by[best]![s] = false;
    by[g]![s] = true;
  }
  return by.map((b) => b.flatMap((x, s) => (x ? [s] : [])));
}
