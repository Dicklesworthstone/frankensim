import { describe, expect, test } from "bun:test";
import { CHANGES, CUPS_A_MONTH, FIRST_FULL, FIRST_NOW, FRUIT, FRUITS, LATEST, MARGIN, MONTHS, SEASON, against, cupCost, fruitIn, monthName, planCup, priceAt, reported, usual, yearTo } from "./inSeason";

describe("the prices", () => {
  test("run monthly from January 2019 to October 2026, as BLS published them", () => {
    expect(MONTHS).toBe(94);
    expect(monthName(LATEST)).toBe("October 2026");
    expect(priceAt("straw", 0)).toBe(3.279);
    expect(priceAt("straw", LATEST)).toBe(2.806);
    expect(priceAt("orange", 0)).toBe(1.344);
    expect(priceAt("orange", LATEST - 1)).toBe(1.723);
  });

  test("fill a missing month along the line between its neighbours, and a missing last month with the one before", () => {
    for (const f of FRUITS)
      for (let i = 1; i < MONTHS - 1; i++) {
        expect(priceAt(f, i)).toBeGreaterThan(0);
        if (reported(f, i)) continue;
        let lo = i - 1;
        while (!reported(f, lo)) lo--;
        let hi = i + 1;
        while (hi < MONTHS && !reported(f, hi)) hi++;
        const want = hi < MONTHS ? priceAt(f, lo) + ((priceAt(f, hi) - priceAt(f, lo)) * (i - lo)) / (hi - lo) : priceAt(f, lo);
        expect(priceAt(f, i)).toBeCloseTo(want, 12);
      }
    // October 2026's orange price is not out: it holds September's.
    expect(reported("orange", LATEST)).toBe(false);
    expect(priceAt("orange", LATEST)).toBe(priceAt("orange", LATEST - 1));
  });
});

describe("a cup", () => {
  test("costs the price a pound over the share left to eat, times the cup's weight (ERS's reckoning)", () => {
    // ERS's own row for fresh strawberries: $3.0787 a pound, 0.94, 0.3197 lb, $1.0470 a cup; oranges $1.4397, 0.68, 0.4079 lb, $0.8635.
    const ers = (lb: number, f: keyof typeof FRUIT) => (lb * FRUIT[f].cupLb) / FRUIT[f].yield;
    // (ERS works from the unrounded weights and yields, so its cup prices agree to a tenth of a cent.)
    expect(ers(3.078734363, "straw")).toBeCloseTo(1.046999868, 3);
    expect(ers(1.439704016, "orange")).toBeCloseTo(0.863515806, 3);
    // A pint is 12 oz: a pound of strawberries costs a third more than the pint.
    expect(cupCost("straw", 0)).toBeCloseTo(((3.279 / 0.75) * 0.3197) / 0.94, 12);
    expect(cupCost("orange", 0)).toBeCloseTo((1.344 * 0.4079) / 0.68, 12);
  });
});

describe("the season", () => {
  test("is read from the year before only: changing a later month's price cannot change an earlier choice", () => {
    // usual() averages the twelve months before; against() is this month over that.
    for (let i = FIRST_NOW; i < MONTHS; i++) {
      let s = 0;
      for (let j = i - 12; j < i; j++) s += priceAt("straw", j);
      expect(usual("straw", i)).toBeCloseTo(s / 12, 12);
      expect(against("straw", i)).toBeCloseTo(priceAt("straw", i) / (s / 12), 12);
    }
  });

  test("changes fruit only when the other is cheaper for itself by the margin", () => {
    for (let i = FIRST_NOW + 1; i < MONTHS; i++) {
      const was = SEASON[i - 1]!;
      const other = was === "straw" ? "orange" : "straw";
      const switched = SEASON[i] !== was;
      expect(switched).toBe(against(other, i) < against(was, i) - MARGIN);
    }
  });

  test("puts strawberries in the cup through the summer and oranges through the winter, every year", () => {
    for (let y = 2020; y <= 2026; y++) {
      const m = (mo: number) => (y - 2019) * 12 + mo - 1;
      expect(fruitIn(m(7))).toBe("straw");
      expect(fruitIn(m(8))).toBe("straw");
      expect(fruitIn(m(1))).toBe("orange");
      expect(fruitIn(m(2))).toBe("orange");
    }
    // Two changes a year at most: the seasons are runs of months, not flickers.
    for (let y = 2020; y <= 2026; y++) expect(CHANGES.filter((c) => Math.floor(c.i / 12) + 2019 === y).length).toBeLessThanOrEqual(2);
  });

  test("costs less than strawberries all year, a little more than oranges all year, over every twelve months", () => {
    // The first whole year of the cup ends in December 2020: the figure's first month.
    expect(monthName(FIRST_FULL)).toBe("December 2020");
    expect(yearTo(FIRST_FULL).from).toBe(FIRST_NOW);
    for (let i = FIRST_FULL; i < MONTHS; i++) {
      const y = yearTo(i);
      expect(y.cost.season).toBeLessThan(y.cost.straw);
      expect(y.cost.season).toBeGreaterThanOrEqual(y.cost.orange);
      expect(y.months.straw + y.months.orange).toBe(12);
      expect(y.months.straw).toBeGreaterThanOrEqual(4);
    }
    // A month's cost is its cups at that month's price.
    expect(yearTo(LATEST).cost.season).toBeCloseTo(Array.from({ length: 12 }, (_, k) => planCup("season", LATEST - 11 + k) * CUPS_A_MONTH).reduce((a, b) => a + b, 0), 6);
  });
});
