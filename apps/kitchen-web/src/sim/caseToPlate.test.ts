import { describe, expect, test } from "bun:test";
import { BOUGHT_PER_LUNCH, BRAISE, CASES_BOUGHT, CASE_LB, LUNCHES, TRIM, boughtFor, caseChain, invoiceCheck, planOz } from "./caseToPlate";
import { runWeeks, thisWeekCounts } from "./walkInWeek";

describe("what a case comes to", () => {
  test("every pound of the case is somewhere: trimmed, water, fat or meat", () => {
    for (const y of [BRAISE.min, 0.55, BRAISE.mean, 0.8, BRAISE.max])
      for (const oz of [5, 7.4, 9]) {
        const c = caseChain(y, oz);
        expect(c.trim + c.water + c.fat + c.cooked).toBeCloseTo(CASE_LB, 9);
        expect(c.trim).toBeCloseTo(CASE_LB * TRIM, 9);
        expect(c.cooked).toBeCloseTo(CASE_LB * (1 - TRIM) * y, 9);
        // The lunches are whole, and what is over is less than one more.
        expect(c.lunches * oz + c.overOz).toBeCloseTo(c.cooked * 16, 6);
        expect(c.overOz).toBeGreaterThanOrEqual(-1e-9);
        expect(c.overOz).toBeLessThan(oz);
      }
  });

  test("the braise loses mostly water, as USDA measured (31.27 to 4.18)", () => {
    const c = caseChain(BRAISE.mean, 7);
    expect(c.water / c.fat).toBeCloseTo(31.27 / 4.18, 6);
  });

  test("the week's 12 oz a lunch is 7.4 oz on the plate at USDA's average yield", () => {
    expect(BOUGHT_PER_LUNCH).toBe(0.75);
    expect(planOz()).toBeCloseTo(0.75 * 16 * 0.93 * 0.6607, 9);
    expect(Math.round(planOz() * 10) / 10).toBe(7.4);
    // And bought back from the plate, it is the 12 oz again.
    expect(boughtFor(LUNCHES, BRAISE.mean, planOz()).lb).toBeCloseTo(LUNCHES * 0.75, 9);
  });

  test("the invoice: the walk-in week's 10 cases for Thursday, and what it throws out", () => {
    const w = runWeeks({ trucks: 3, frozen: false, cushion: 0.1 }, thisWeekCounts());
    const brought = w.events
      .filter((e) => e.kind === "truck")
      .flatMap((e) => e.lots)
      .filter((l) => l.item === "ribs")
      .reduce((a, l) => a + l.lb, 0);
    expect(brought).toBe(CASES_BOUGHT * CASE_LB);
    const prep = w.events.find((e) => e.kind === "prep" && e.item === "ribs")!;
    expect(prep.lunches).toBe(LUNCHES);
    const inv = invoiceCheck(CASES_BOUGHT, LUNCHES, BRAISE.mean, planOz());
    // What is left of the cases raw is what the week throws out at the end of its last day.
    expect(inv.left).toBeCloseTo(w.thrownBy.ribs, 6);
    // All of it into Thursday's lunches would be 9.1 oz a plate.
    expect(inv.allInOz).toBeCloseTo((400 * 0.93 * 0.6607 * 16) / LUNCHES, 9);
    expect(Math.round(inv.allInOz * 10) / 10).toBe(9.1);
  });

  test("more yield makes more lunches of a case; a bigger portion fewer; and needs fewer cases", () => {
    let last = -1;
    for (let y = BRAISE.min; y <= BRAISE.max; y += 0.01) {
      const n = caseChain(y, 7.4).lunches;
      expect(n).toBeGreaterThanOrEqual(last);
      last = n;
    }
    last = Infinity;
    for (let oz = 4; oz <= 10; oz += 0.1) {
      const n = caseChain(BRAISE.mean, oz).lunches;
      expect(n).toBeLessThanOrEqual(last);
      last = n;
      expect(boughtFor(LUNCHES, BRAISE.mean, oz).cases).toBeGreaterThanOrEqual(boughtFor(LUNCHES, BRAISE.mean, 4).cases);
    }
    expect(boughtFor(LUNCHES, BRAISE.max, 7.4).cases).toBeLessThanOrEqual(boughtFor(LUNCHES, BRAISE.min, 7.4).cases);
  });
});
