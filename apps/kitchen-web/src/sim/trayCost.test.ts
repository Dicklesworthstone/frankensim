import { describe, expect, test } from "bun:test";
import { BEEF_KEYS, COMPARE_AGO, FIRST_NOW, INGREDIENTS, LATEST, MENU_PRICE, MONTHS, PORTIONS, TRAYS, WRITTEN, costOf, guestPlates, lunchTotals, menuRows, monthName, monthReported, priceAt, reported, slotKeys, type Ing } from "./trayCost";

const INGS = Object.keys(INGREDIENTS) as Ing[];

describe("the prices", () => {
  test("run monthly from January 2019 to October 2026, as BLS published them", () => {
    expect(MONTHS).toBe(94);
    expect(monthName(0)).toBe("January 2019");
    expect(monthName(LATEST)).toBe("October 2026");
    // Spot checks against the series.
    expect(priceAt("chuck", 0)).toBe(5.139);
    expect(priceAt("chuck", LATEST)).toBe(9.083);
    expect(priceAt("legs", LATEST)).toBe(1.747);
    expect(priceAt("cheddar", LATEST)).toBe(6.127);
    expect(priceAt("rice", 0)).toBe(0.73);
  });

  test("are missing only for October 2025 (all) and April 2020 (pork, rice), filled along the line between", () => {
    const oct25 = (2025 - 2019) * 12 + 9;
    const apr20 = (2020 - 2019) * 12 + 3;
    for (const k of INGS)
      for (let i = 0; i < MONTHS; i++) {
        const gap = i === oct25 || (i === apr20 && (k === "pork" || k === "rice"));
        expect(reported(k, i)).toBe(!gap);
        if (gap) expect(priceAt(k, i)).toBeCloseTo((priceAt(k, i - 1) + priceAt(k, i + 1)) / 2, 12);
        expect(priceAt(k, i)).toBeGreaterThan(0);
      }
    expect(monthReported(oct25)).toBe(false);
    expect(monthReported(LATEST)).toBe(true);
  });
});

describe("the trays", () => {
  test("cost what their ingredients do", () => {
    for (const key of Object.keys(TRAYS) as (keyof typeof TRAYS)[])
      for (const i of [0, 40, LATEST]) expect(costOf(key, i)).toBeCloseTo(TRAYS[key].uses.reduce((a, [ing, q]) => a + q * priceAt(ing, i), 0), 12);
    expect(costOf("chuck", LATEST)).toBeCloseTo(90.83, 9);
  });

  test("keep their place's price less their cost; a swap sells at the beef's price and is compared with the beef", () => {
    for (const beef of BEEF_KEYS)
      for (const ago of COMPARE_AGO)
        for (const now of [FIRST_NOW, 60, LATEST]) {
          const rows = menuRows(beef, now - ago, now);
          expect(rows.map((r) => r.key)).toEqual([...slotKeys(beef)]);
          rows.forEach((r, s) => {
            expect(r.price).toBe(MENU_PRICE[s]!);
            expect(r.cost).toBeCloseTo(costOf(r.key, now), 12);
            expect(r.costThen).toBeCloseTo(costOf(r.key, now - ago), 12);
            expect(r.kept).toBeCloseTo(r.price - r.cost, 12);
            expect(r.keptThen).toBeCloseTo(r.price - costOf(WRITTEN[s]!, now - ago), 12);
            expect(r.taken + r.left).toBe(PORTIONS);
            expect(r.taken).toBe(Math.round((TRAYS[r.key].takes * PORTIONS) / 100));
          });
          const t = lunchTotals(rows);
          expect(t.price).toBe(560);
          expect(t.kept).toBeCloseTo(t.price - t.cost, 9);
        }
  });

  test("the beef tray, two years on: it costs a quarter more and keeps a tenth less; pork keeps more and fewer take it", () => {
    const [chuck] = menuRows("chuck", LATEST - 24);
    expect(chuck!.cost / chuck!.costThen).toBeCloseTo(1.244, 2);
    expect(chuck!.kept / chuck!.keptThen).toBeCloseTo(0.893, 2);
    const [round] = menuRows("round", LATEST - 24);
    const [pork] = menuRows("pork", LATEST - 24);
    expect(round!.kept).toBeGreaterThan(chuck!.kept);
    expect(pork!.kept).toBeGreaterThan(round!.kept);
    expect(pork!.taken).toBeLessThan(round!.taken);
    expect(round!.taken).toBeLessThan(chuck!.taken);
  });
});

describe("who takes what", () => {
  test("each place is taken by exactly its count, every guest takes something, the same every time", () => {
    for (const beef of BEEF_KEYS) {
      const rows = menuRows(beef, LATEST - 12);
      const plates = guestPlates(rows);
      expect(plates.length).toBe(PORTIONS);
      for (const p of plates) {
        expect(p.length).toBeGreaterThan(0);
        expect([...p].sort()).toEqual(p);
        expect(new Set(p).size).toBe(p.length);
      }
      rows.forEach((r, s) => expect(plates.filter((p) => p.includes(s)).length).toBe(r.taken));
      expect(guestPlates(rows)).toEqual(plates);
    }
  });
});
