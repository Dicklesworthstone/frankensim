import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "../../..");
const pkgDir = process.env.FS_RUNTIME_WASM_PKG
  ? path.resolve(process.env.FS_RUNTIME_WASM_PKG)
  : path.resolve(here, "../pkg");
const require = createRequire(import.meta.url);
const { WasmRuntime } = require(path.join(pkgDir, "fs_runtime_wasm.js"));

const f64Bits = (arr, idx) => new BigUint64Array(arr.buffer, arr.byteOffset, arr.length)[idx];
const f32Bits = (arr, idx) => new Uint32Array(arr.buffer, arr.byteOffset, arr.length)[idx];

test("checkpoint restores staged inputs, render history and refusal state", () => {
  const fsim = fs.readFileSync(path.join(repoRoot, "examples/assemblies/forced_oscillator.fsim"));
  const steel = fs.readFileSync(
    path.join(repoRoot, "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"),
  );
  const lengths = new Uint32Array([steel.length]);
  const rt = WasmRuntime.load(fsim, steel, lengths, undefined);
  const other = WasmRuntime.load(fsim, steel, lengths, undefined);
  let saved;
  try {
    rt.step(0.001);
    rt.set_input_by_name("load", -5);
    saved = rt.checkpoint();
    assert.equal(saved.time_s(), rt.time_s());
    assert.equal(saved.steps(), rt.steps());
    assert.equal(saved.is_halted(), false);
    const expected = new Float32Array(32);
    assert.equal(rt.render_f32(0, 0.001, 1, expected), expected.length);
    const ledger = rt.ledger();
    assert.throws(() => rt.step(-1));
    rt.restore(saved);
    assert.equal(rt.is_halted(), false);
    assert.equal(rt.take_refusal(), undefined);
    const actual = new Float32Array(32);
    assert.equal(rt.render_f32(0, 0.001, 1, actual), actual.length);
    assert.deepEqual([...actual], [...expected]);
    assert.equal(rt.ledger(), ledger);
    assert.throws(
      () => other.restore(saved),
      (err) => JSON.parse(String(err)).code === "checkpoint-restore-refused",
    );
    assert.equal(other.time_s(), 0);
  } finally {
    saved?.free();
    rt.free();
    other.free();
  }
});

test("forced_oscillator.fsim wasm matches native Rust bit-for-bit", () => {
  const fsim = fs.readFileSync(path.join(repoRoot, "examples/assemblies/forced_oscillator.fsim"));
  const steel = fs.readFileSync(
    path.join(repoRoot, "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"),
  );
  const rt = WasmRuntime.load(fsim, steel, new Uint32Array([steel.length]), undefined);
  try {
    const inputs = JSON.parse(rt.inputs());
    assert.equal(inputs.length, 1);
    assert.equal(inputs[0].name, "load");
    assert.equal(inputs[0].unit, "N");
    assert.equal(inputs[0].default_value, 10);

    // Dynamic offset lookup from generated SnapshotDescriptor (zero hard-coded offsets).
    const desc = JSON.parse(rt.probes());
    assert.equal(desc.schema, "frankensim.runtime.snapshot_descriptor.v1");
    const pos = desc.probes.find((p) => p.name === "mass_pos");
    const vel = desc.probes.find((p) => p.name === "mass_vel");
    assert.ok(pos && vel && pos.offset !== vel.offset);

    for (let k = 0; k < 50; k++) {
      assert.equal(rt.step(1e-3), BigInt(k + 1));
    }
    const snap50 = new Float64Array(rt.snapshot_len());
    assert.equal(rt.read_probes(snap50), rt.snapshot_len());
    assert.equal(f64Bits(snap50, pos.offset), 0x3f78d8c356036c4cn);
    assert.equal(f64Bits(snap50, vel.offset), 0x3fcde0a297440182n);

    // Mid-run live load reversal + bit-for-bit parity + closed kernel ledger.
    rt.set_input_by_name("load", -5.0);
    for (let k = 0; k < 25; k++) {
      rt.step(1e-3);
    }
    const snap75 = new Float64Array(rt.snapshot_len());
    rt.read_probes(snap75);
    assert.equal(f64Bits(snap75, pos.offset), 0x3f85f471fa9d6702n);
    assert.equal(f64Bits(snap75, vel.offset), 0x3fc1a15bdf0f7a34n);

    // AudioWorklet render_f32 bit-for-bit parity.
    const block = new Float32Array(8);
    assert.equal(rt.render_f32(pos.index, 1e-3, 1, block), 8);
    assert.equal(f32Bits(block, 7), 0x3c3f9dbb);

    const ledger = JSON.parse(rt.ledger());
    assert.equal(ledger.schema, "frankensim.window_ledger.v1");
    assert.ok(Math.abs(ledger.totals.energy_residual_j) < 1e-12);

    // Refusal halts cleanly with exact silence and once-delivered refusal JSON.
    const bad = new Float32Array([1, 2, 3, 4]);
    assert.equal(rt.render_f32(pos.index, -1e-3, 1, bad), 0);
    assert.deepEqual([...bad], [0, 0, 0, 0]);
    assert.equal(rt.is_halted(), true);
    const ref1 = JSON.parse(rt.take_refusal());
    assert.equal(ref1.code, "invalid-dt");
    assert.equal(rt.take_refusal(), undefined);
  } finally {
    rt.free();
  }
});

test("bad pack framing refuses with canonical JSON", () => {
  const fsim = fs.readFileSync(path.join(repoRoot, "examples/assemblies/forced_oscillator.fsim"));
  const steel = fs.readFileSync(
    path.join(repoRoot, "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"),
  );
  assert.throws(
    () => WasmRuntime.load(fsim, steel, new Uint32Array([steel.length - 1]), undefined),
    (err) => JSON.parse(String(err)).code === "invalid-pack-framing",
  );
  assert.throws(
    () => WasmRuntime.load(fsim, new Uint8Array(0), new Uint32Array(129), undefined),
    (err) => JSON.parse(String(err)).code === "invalid-pack-framing",
  );
});

test("drum_strike.fsim wasm matches native Rust (f32 bit-for-bit, f64 <= 1e-10 Pa)", () => {
  const rd = (rel) => fs.readFileSync(path.join(repoRoot, rel));
  const fsim = rd("examples/assemblies/drum_strike.fsim");
  const p1 = rd("crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
  const p2 = rd("crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");
  const p3 = rd("examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk");
  const packs = Buffer.concat([p1, p2, p3]);
  const lens = new Uint32Array([p1.length, p2.length, p3.length]);
  const dt = 1.0 / 48000.0;
  const rt = WasmRuntime.load(fsim, packs, lens, undefined);
  const rt2 = WasmRuntime.load(fsim, packs, lens, undefined);
  try {
    const inputs = JSON.parse(rt.inputs());
    assert.deepEqual(inputs.map((i) => i.name), ["amb1", "amb2"]);
    assert.ok(inputs.every((i) => i.unit === "N"));
    const desc = JSON.parse(rt.probes());
    const mb = desc.probes.find((p) => p.name === "mb");
    const mr = desc.probes.find((p) => p.name === "mr");
    assert.ok(mb && mr && mb.offset !== mr.offset);
    for (const p of [mb, mr]) {
      assert.equal(p.kind, "microphone");
      assert.equal(p.unit, "Pa");
    }

    const snap = new Float64Array(rt.snapshot_len());
    const mbS = [];
    const mrS = [];
    let bits239 = null;
    for (let k = 0; k < 240; k++) {
      assert.equal(rt.step(dt), BigInt(k + 1));
      assert.equal(rt.read_probes(snap), rt.snapshot_len());
      mbS.push(snap[mb.offset]);
      mrS.push(snap[mr.offset]);
      if (k === 238) bits239 = [f64Bits(snap, mb.offset), f64Bits(snap, mr.offset)];
    }
    assert.ok(mbS.slice(0, 48).every((v) => v === 0));
    assert.ok(mrS.slice(0, 48).every((v) => v === 0));
    const first = (xs) => {
      const pk = xs.reduce((a, v) => Math.max(a, Math.abs(v)), 0);
      return xs.find((v) => Math.abs(v) > 1e-3 * pk);
    };
    assert.ok(first(mbS) < 0 && first(mrS) > 0);
    // Cross-ISA parity vs native Rust (f64 <= 1e-10 Pa, f32 bit-for-bit below).
    assert.ok(Math.abs(mbS[238] - -18.529363842422068) <= 1e-10);
    assert.ok(Math.abs(mrS[238] - -12.80474246230435) <= 1e-10);
    const ledger = JSON.parse(rt.ledger());
    assert.ok(Math.abs(ledger.totals.energy_residual_j) < 1e-10);

    // Same-ISA bit-for-bit f64 determinism on independent WASM runtime instance.
    const rtDet = WasmRuntime.load(fsim, packs, lens, undefined);
    try {
      const snapDet = new Float64Array(rtDet.snapshot_len());
      for (let k = 0; k < 239; k++) {
        rtDet.step(dt);
        rtDet.read_probes(snapDet);
      }
      assert.equal(f64Bits(snapDet, mb.offset), bits239[0]);
      assert.equal(f64Bits(snapDet, mr.offset), bits239[1]);
    } finally {
      rtDet.free();
    }

    for (let k = 0; k < 100; k++) rt2.step(dt);
    const block = new Float32Array(16);
    assert.equal(rt2.render_f32(mb.index, dt, 1, block), 16);
    assert.equal(f32Bits(block, 15), 0x41de6933);
  } finally {
    rt.free();
    rt2.free();
  }
});

test("elevator.fsim wasm arrests falling platform from pawl-rack contact and free-falls when leaf spring is edited out (.13.1)", () => {
  const rd = (rel) => fs.readFileSync(path.join(repoRoot, rel));
  const fsimText = fs.readFileSync(path.join(repoRoot, "examples/assemblies/elevator.fsim"), "utf8");
  const noLeafText = fsimText.replace(" :stiffness 0.05N*m/rad :rest 0rad", "");
  assert.notEqual(noLeafText, fsimText, "expected leaf-spring clause in elevator.fsim");

  const p1 = rd("examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk");
  const p2 = rd("examples/assemblies/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk");
  const p3 = rd("examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk");
  const packs = Buffer.concat([p1, p2, p3]);
  const lens = new Uint32Array([p1.length, p2.length, p3.length]);
  const enc = new TextEncoder();
  const dt = 1.0 / 1048576.0; // 2^-20 s, exact binary floating point
  const totalSteps = 23552; // 0.0224609375 s horizon

  const rt = WasmRuntime.load(enc.encode(fsimText), packs, lens, undefined);
  const rtNoLeaf = WasmRuntime.load(enc.encode(noLeafText), packs, lens, undefined);
  let ckpt;
  try {
    // Dynamic SnapshotDescriptor discovery (zero hard-coded snapshot offsets).
    const desc = JSON.parse(rt.probes());
    assert.equal(desc.schema, "frankensim.runtime.snapshot_descriptor.v1");
    assert.equal(desc.assembly, "elevator");
    const fall = desc.probes.find((p) => p.name === "fall");
    const turn = desc.probes.find((p) => p.name === "turn");
    assert.ok(fall && turn && fall.offset !== turn.offset);
    assert.equal(fall.unit, "m");
    assert.equal(turn.unit, "1");

    const snap = new Float64Array(rt.snapshot_len());
    let heldMaxM = 0;
    let maxFallM = 0;
    let maxFallStep = 0;
    let minTurnRad = Infinity;
    let maxTurnRad = -Infinity;
    let arrestedFallM = 0;
    let ckptTargetFallBits = 0n;
    let ckptTargetTurnBits = 0n;

    for (let k = 1; k <= totalSteps; k++) {
      rt.step(dt);
      if (k === 20000) {
        ckpt = rt.checkpoint();
      }
      if (k <= 32 || (k >= 21000 && k <= 22000) || k % 64 === 0 || k === 20500 || k === totalSteps) {
        assert.equal(rt.read_probes(snap), rt.snapshot_len());
        const f = snap[fall.offset];
        const a = snap[turn.offset];
        if (k <= 32) heldMaxM = Math.max(heldMaxM, Math.abs(f));
        if (f > maxFallM) {
          maxFallM = f;
          maxFallStep = k;
        }
        if (a < minTurnRad) minTurnRad = a;
        if (a > maxTurnRad) maxTurnRad = a;
        if (k === 20500) {
          ckptTargetFallBits = f64Bits(snap, fall.offset);
          ckptTargetTurnBits = f64Bits(snap, turn.offset);
        }
        if (k === totalSteps) arrestedFallM = f;
      }
    }

    // 1. Held stationary before the rope cut at step 32 (30.5 us).
    assert.ok(heldMaxM < 1e-9, `platform moved before rope cut: ${heldMaxM} m`);
    // 2. Pawl swings out and steel-on-steel Hertz contact arrests fall near 1.8405 mm (<= 1.9 mm).
    assert.ok(
      maxTurnRad - minTurnRad > 0.05,
      `pawl must swing dynamically after cut (span ${maxTurnRad - minTurnRad} rad)`,
    );
    assert.ok(
      maxFallM > 0.0017 && maxFallM <= 0.0019,
      `expected emergent arrest near 1.84 mm <= 1.9 mm, got ${maxFallM * 1e3} mm`,
    );
    assert.equal(
      maxFallStep,
      21403,
      `wasm peak arrest step ${maxFallStep} drifted from native step 21403`,
    );
    assert.ok(
      Math.abs(maxFallM - 0.001840496) < 1e-6,
      `wasm arrest ${maxFallM * 1e3} mm drifted from native 1.840496 mm`,
    );
    assert.ok(
      arrestedFallM <= 0.0019,
      `platform must remain arrested at horizon, got ${arrestedFallM * 1e3} mm`,
    );
    const ledger = JSON.parse(rt.ledger());
    assert.equal(ledger.schema, "frankensim.window_ledger.v1");
    assert.ok(
      Math.abs(ledger.totals.energy_residual_j) < 1e-11,
      `elevator ledger residual too large: ${ledger.totals.energy_residual_j} J`,
    );

    // 3. Bit-for-bit checkpoint rewind determinism across pawl-rack Hertz impact steps.
    rt.restore(ckpt);
    for (let k = 20001; k <= 20500; k++) rt.step(dt);
    rt.read_probes(snap);
    assert.equal(f64Bits(snap, fall.offset), ckptTargetFallBits);
    assert.equal(f64Bits(snap, turn.offset), ckptTargetTurnBits);

    // 4. Counterfactual assembly edit (Do 3): removing the leaf spring prevents arrest -> free fall.
    const descNoLeaf = JSON.parse(rtNoLeaf.probes());
    const fallNoLeaf = descNoLeaf.probes.find((p) => p.name === "fall");
    const snapNoLeaf = new Float64Array(rtNoLeaf.snapshot_len());
    for (let k = 1; k <= totalSteps; k++) rtNoLeaf.step(dt);
    rtNoLeaf.read_probes(snapNoLeaf);
    const freeFallM = snapNoLeaf[fallNoLeaf.offset];
    assert.ok(
      freeFallM > 0.0022,
      `without leaf spring platform must fall freely past 2.2 mm, got ${freeFallM * 1e3} mm`,
    );
    const noLeafLedger = JSON.parse(rtNoLeaf.ledger());
    assert.ok(Math.abs(noLeafLedger.totals.energy_residual_j) < 1e-11);
  } finally {
    ckpt?.free();
    rt.free();
    rtNoLeaf.free();
  }
});
