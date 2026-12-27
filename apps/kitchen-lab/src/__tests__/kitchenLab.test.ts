import assert from "node:assert/strict";
import test from "node:test";
import {
  createLcg,
  DEFAULT_FSIM_SNIPPET,
  findOemBrandLeak,
  hashString32,
  KitchenWorkerClient,
  type LabSnapshot,
  LabTickScheduler,
  resolveLabOrigin,
  resolveLiveWorkerUrl,
} from "../sim/LabBridge.ts";

test("LabTickScheduler enforces fixed dt, maxCatchup=3, and tab-switch re-anchor", () => {
  const sched = new LabTickScheduler(1 / 60, 3);
  const dts: number[] = [];

  // First frame anchors clock -> 0 steps
  assert.equal(sched.advanceHostFrame(1000, (dt) => dts.push(dt)), 0);

  // Normal ~16.7 ms frame -> 1 step
  assert.equal(sched.advanceHostFrame(1017, (dt) => dts.push(dt)), 1);
  assert.equal(dts.length, 1);
  assert.ok(Math.abs(dts[0]! - 1 / 60) < 1e-12);

  // Large 120 ms frame (< 250 ms threshold) caps cleanly at maxCatchup = 3
  assert.equal(sched.advanceHostFrame(1137, (dt) => dts.push(dt)), 3);

  // Tab switch jump (> 250 ms) resets accumulator and emits 0 steps
  assert.equal(sched.advanceHostFrame(5000, (dt) => dts.push(dt)), 0);

  // Negative/non-finite timestamps are ignored safely
  assert.equal(sched.advanceHostFrame(4500, (dt) => dts.push(dt)), 0);
  assert.equal(sched.advanceHostFrame(Number.NaN, (dt) => dts.push(dt)), 0);
});

test("createLcg produces bit-identical deterministic sequences across instances", () => {
  const a = createLcg(0x741083);
  const b = createLcg(0x741083);
  for (let i = 0; i < 64; i += 1) {
    const ua = a.nextU32();
    const ub = b.nextU32();
    assert.equal(ua, ub);
    const fa = a.nextUnit();
    const fb = b.nextUnit();
    assert.equal(fa, fb);
    assert.ok(fa >= 0 && fa < 1);
  }
});

test("resolveLabOrigin truthfully gates Core Solve [WASM] on live step_frame() export", () => {
  // Null or stub object without step_frame() MUST NOT claim WASM
  const absent = resolveLabOrigin(null, "wasm");
  assert.equal(absent.badge, "JS Conservation Mirror");
  assert.equal(absent.wasmVerified, false);

  const fakeObj = resolveLabOrigin({}, "wasm");
  assert.equal(fakeObj.badge, "JS Conservation Mirror");
  assert.equal(fakeObj.wasmVerified, false);

  // Real callable step_frame() export unlocks Core Solve [WASM]
  const verified = resolveLabOrigin({ step_frame: (dt: number) => dt }, "wasm");
  assert.equal(verified.badge, "Core Solve [WASM]");
  assert.equal(verified.wasmVerified, true);

  // Surrogate mode reports reduced rung + measured bound + OOD/cliff escalation
  const inBox = resolveLabOrigin(null, "surrogate", 1.48, false);
  assert.equal(inBox.badge, "Certified Surrogate [Reduced Rung]");
  assert.equal(inBox.outOfDomain, false);
  assert.equal(inBox.surrogateMaxBoundMin, 1.48);

  const ood = resolveLabOrigin(null, "surrogate", null, true);
  assert.equal(ood.badge, "Certified Surrogate [Reduced Rung]");
  assert.equal(ood.outOfDomain, true);
  assert.match(ood.detail, /Out-of-domain/i);

  // Native loopback mode
  const nativeOrigin = resolveLabOrigin(null, "native");
  assert.equal(nativeOrigin.badge, "Native Loopback");
});

test("findOemBrandLeak allows brand names (Law V-L16 lifted by the owner, 2026-11-28)", async () => {
  assert.equal(findOemBrandLeak(DEFAULT_FSIM_SNIPPET), null);
  assert.equal(
    findOemBrandLeak("(conduction :adiabatic-remainder true) (assign :allow-overlap true)"),
    null,
  );
  assert.equal(
    findOemBrandLeak("PreOperationalDesignScreen/NoRegulatoryCertification Generic Insulated Carrier 4in GN 1/1"),
    null,
  );

  assert.equal(hashString32("cambro"), 0x99df17c5);
  assert.equal(findOemBrandLeak(`carrier = "Cambro pan box"`), null);
});

test("resolveLiveWorkerUrl resolves safely outside Vite build", () => {
  assert.equal(resolveLiveWorkerUrl(), "./live/kitchen-worker.mjs");
});

test("a slow engine is never asked for more than two answers at once, so a click is not held up", () => {
  const asked: { type: string }[] = [];
  let answer = (_lab: string): void => {};
  const page = globalThis as unknown as { Worker?: unknown };
  page.Worker = class {
    addEventListener(kind: string, listener: (ev: { data: unknown }) => void): void {
      if (kind === "message") answer = (activeLab) => listener({ data: { activeLab } });
    }
    postMessage(message: { type: string }): void {
      asked.push(message);
    }
  };
  const seen: string[] = [];
  const client = new KitchenWorkerClient((snap: LabSnapshot) => seen.push(snap.activeLab));

  // Ten seconds of a 60 Hz clock while the engine is still on its first answer.
  for (let i = 0; i < 600; i += 1) client.step(0.35);
  client.selectLab("prep");
  assert.deepEqual(asked.map((m) => m.type), ["init", "step", "select_lab"]);

  // Once everything is answered, every step goes out again.
  for (const lab of ["stove", "stove", "prep"]) answer(lab);
  for (let i = 0; i < 5; i += 1) {
    client.step(0.35);
    answer("prep");
  }
  assert.equal(asked.length, 8);
  assert.equal(seen.at(-1), "prep");
  delete page.Worker;
});
