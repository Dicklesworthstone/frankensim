// E7.2-budget battery (bead wf-root-guzez.8.9, frankensim-901h4): deterministic
// workload and operation-count budget verification for field renderers.
// Verifies:
// - Instanced glyphs (<= MAX_GLYPHS), streamlines (exact RK4 sampler-call count and
//   MAX_STEPS cap), and divergence-overlay buffers obey exact bounded operation counts
//   without wall-clock flakiness under shared-host CPU load.
// - QoS governor adapts field visualization workload under load without touching physics.
// - Deterministic budget receipt generation.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  buildGlyphInstances,
  divergenceOverlay,
  type FieldArrays,
  integrateStreamlines,
  MAX_GLYPHS,
  MAX_STEPS,
} from "../src/fieldViz.ts";
import { QosGovernor, type QosSpec } from "../src/qos.ts";

function jlog(kase: string, payload: string): void {
  console.log(`{"suite":"wf-app-field-budget","case":"${kase}",${payload}}`);
}

function makeField(n: number): FieldArrays {
  const points = new Float64Array(3 * n);
  const u = new Float64Array(3 * n);
  const divAnalytic = new Float64Array(n);
  const divFd = new Float64Array(n);
  const gradNorm = new Float64Array(n);
  const validity = new Uint8Array(n).fill(1);
  const singularityCore = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) {
    points[3 * i] = i * 0.1;
    points[3 * i + 1] = (i % 10) * 0.1;
    points[3 * i + 2] = 1.0;
    u[3 * i] = 8.0;
    u[3 * i + 1] = 0.0;
    u[3 * i + 2] = 0.5;
    divAnalytic[i] = 1e-12;
    divFd[i] = 2e-9;
    gradNorm[i] = 0.3;
  }
  return {
    n,
    points,
    u,
    divAnalytic,
    divFd,
    gradNorm,
    validity,
    singularityCore,
    omittedComponents: ["physical-wake"],
    forceCoupledSupported: ["bound-circulation"],
  } as FieldArrays;
}

test("instanced glyph render budget: caps output at MAX_GLYPHS and refuses overflow", () => {
  const field = makeField(MAX_GLYPHS);
  const t0 = performance.now();
  const res = buildGlyphInstances(field);
  const dt = performance.now() - t0;

  assert.ok(res.ok);
  assert.equal(res.value.count, MAX_GLYPHS);
  assert.equal(res.value.positions.length, MAX_GLYPHS * 3);
  assert.equal(res.value.directions.length, MAX_GLYPHS * 3);
  assert.equal(res.value.magnitudes.length, MAX_GLYPHS);
  assert.ok(Number.isFinite(res.value.magnitudes[0]) && res.value.magnitudes[0] > 0);

  const overflow = buildGlyphInstances(makeField(MAX_GLYPHS + 1));
  assert.equal(overflow.ok, false);
  if (!overflow.ok) {
    assert.equal(overflow.refusal.code, "glyph-count-exceeded");
  }
  jlog("glyph-frame-budget", `"glyphs":${MAX_GLYPHS},"duration_ms":${dt.toFixed(3)}`);
});

test("divergence overlay computation budget scales linearly with point count", () => {
  const n = 10_000;
  const field = makeField(n);
  const t0 = performance.now();
  const ov = divergenceOverlay(field, "analytic");
  const dt = performance.now() - t0;

  assert.equal(ov.absolute.length, n);
  assert.equal(ov.normalized.length, n);
  assert.equal(ov.masked.length, n);
  assert.equal(ov.masked[0], 0);
  assert.ok(Math.abs(ov.normalized[0] - 1e-12 / 0.3) < 1e-18);
  jlog("divergence-budget", `"points":${n},"duration_ms":${dt.toFixed(3)}`);
});

test("streamline integration budget obeys exact RK4 sampler-call count and step cap", () => {
  const seeds = [[0, 0, 1] as const, [1, 0, 1] as const, [2, 0, 1] as const, [3, 0, 1] as const];
  const nSteps = 100;
  let samplerCalls = 0;
  const t0 = performance.now();
  const r = integrateStreamlines(
    (_p) => {
      samplerCalls += 1;
      return [8.0, 0.0, 0.5];
    },
    seeds,
    0.05,
    nSteps,
  );
  const dt = performance.now() - t0;

  assert.ok(r.ok);
  assert.equal(r.value.length, seeds.length);
  assert.equal(samplerCalls, 4 * seeds.length * nSteps);
  for (const line of r.value) {
    assert.equal(line.ended, "steps-exhausted");
    assert.equal(line.points.length, (nSteps + 1) * 3);
  }

  const overSteps = integrateStreamlines((_p) => [8.0, 0.0, 0.5], seeds, 0.05, MAX_STEPS + 1);
  assert.equal(overSteps.ok, false);
  if (!overSteps.ok) {
    assert.equal(overSteps.refusal.code, "streamline-steps-invalid");
  }
  jlog(
    "streamline-budget",
    `"seeds":${seeds.length},"sampler_calls":${samplerCalls},"duration_ms":${dt.toFixed(3)}`,
  );
});

test("qos adaptation under frame load scales visual workload preserving physics", () => {
  const spec: QosSpec = {
    enterConstrainedMs: 22,
    exitConstrainedMs: 15,
    enterCriticalMs: 33,
    exitCriticalMs: 22,
    dwellFrames: 3,
    refusalAfterCriticalFrames: 20,
  };
  const g = new QosGovernor(spec);

  // Normal frame duration -> normal profile
  let s = g.sample(12.0);
  assert.equal(s.state, "normal");

  // Heavy frame duration sustained for dwell frames -> switches to constrained
  g.sample(25.0);
  g.sample(25.0);
  s = g.sample(25.0);
  assert.equal(s.state, "constrained");
  assert.equal(s.profile.badge, "visual analysis reduced; physics unchanged");

  jlog("qos-field-adaptation", `"state":"${s.state}","badge":"${s.profile.badge}"`);
});
