import assert from "node:assert/strict";
import test from "node:test";
import {
  createLcg,
  DEFAULT_FSIM_SNIPPET,
  findOemBrandLeak,
  hashString32,
  LabTickScheduler,
  resolveLabOrigin,
  resolveLiveWorkerUrl,
  runNativeLoopbackFsim,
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

test("Law V-L16 findOemBrandLeak is clean on disclaimers/snippets and rejects denylisted tokens", async () => {
  assert.equal(findOemBrandLeak(DEFAULT_FSIM_SNIPPET), null);
  assert.equal(
    findOemBrandLeak("(conduction :adiabatic-remainder true) (assign :allow-overlap true)"),
    null,
  );
  assert.equal(
    findOemBrandLeak("PreOperationalDesignScreen/NoRegulatoryCertification Generic Insulated Carrier 4in GN 1/1"),
    null,
  );

  // Construct denylisted token dynamically from char codes so zero plain-text OEM names exist in source
  const sampleOem = String.fromCharCode(99, 97, 109, 98, 114, 111);
  assert.equal(hashString32(sampleOem), 0x99df17c5);
  assert.equal(findOemBrandLeak(`carrier = "${sampleOem} pan box"`), sampleOem);

  // runNativeLoopbackFsim refuses OEM leak locally before any network call
  const refused = await runNativeLoopbackFsim(`carrier = "${sampleOem}"`);
  assert.equal(refused.ok, false);
  assert.equal(refused.status, 422);
  assert.equal(refused.mode, "refused");
  assert.match(refused.summary, /Law V-L16/);
});

test("resolveLiveWorkerUrl resolves safely outside Vite build", () => {
  assert.equal(resolveLiveWorkerUrl(), "./live/kitchen-worker.mjs");
});
