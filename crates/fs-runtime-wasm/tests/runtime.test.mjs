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

test("G1: gravity drives 3D networks and projects onto a declared piston guide", () => {
  const dir = path.join(repoRoot, "examples/assemblies");
  const read = name => fs.readFileSync(path.join(dir, name + ".fsim"), "utf8");
  const steel = "steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk";
  const aluminum = "aluminum-pure-nbs-c447-sensible-heat.fsmcdpk";
  const sample = (source, files, dt) => {
    const packs = files.map(file => fs.readFileSync(path.join(dir, "packs", file)));
    const rt = WasmRuntime.load(Buffer.from(source), Buffer.concat(packs),
      Uint32Array.from(packs, p => p.length), undefined);
    try {
      const snap = new Float64Array(rt.snapshot_len());
      rt.step(dt);
      rt.read_probes(snap);
      return Object.fromEntries(JSON.parse(rt.probes()).probes.map(p => [p.name, snap[p.offset]]));
    } finally { rt.free(); }
  };

  // The opposing torques and the rubber's x drive leave vertical free fall unchanged.
  for (const [name, files, bodies, dt, g] of [
    ["shear_film_pair", [aluminum, "dowfrost-pg50-40-60c.fsmcdpk"], ["lower", "upper"], 0.01, 1.62],
    ["rubber_mount_creep_298k", [steel, aluminum, "rouleau-2015-self-adhesive-rubber-shear.fsintpk"],
      ["fixed_clamp", "moving_clamp"], 0.25, 0],
  ]) {
    const probes = bodies.map(b => `(probe "${b}_v" :kind field-quantity :target "${b}"
      :quantity "velocity-z" :dims (1 0 -1 0 0 0) :sample-rate ${1/dt}Hz)`).join("\n");
    const source = read(name).trimEnd().slice(0, -1) + probes + ")";
    const result = sample(source.replace("earth-lab-air", `earth-lab-air :gravity (0m/s^2 0m/s^2 ${g}m/s^2)`), files, dt);
    for (const b of bodies) assert.ok(Math.abs(result[b + "_v"] - g * dt) < 1e-12, b);
  }

  // Initially balanced pressure, so the initial acceleration is just g dot n.
  const piston = (gravity, axis) => {
    const guide = axis ? `(joint "guide" :kind prismatic :parent root :child "piston" :axis (${axis}))` : "";
    const source = read("gas_piston").replace("(environment ", `(environment :gravity (${gravity}) `)
      .replace('(interface "face"', guide + ' (interface "face"');
    const dt = 1e-6;
    return sample(source, [steel, "nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk"], dt).piston_vel / dt;
  };
  const tilted = "3m/s^2 -4m/s^2 0m/s^2";
  assert.equal(piston(tilted), 0);
  assert.ok(Math.abs(piston(tilted, "3 -4 0") - 5) < 1e-6);
  assert.ok(Math.abs(piston(tilted, "-3 4 0") + 5) < 1e-6);
  assert.throws(() => piston("0m/s^2 1m/s 0m/s^2"), /gravity.*dimension/);
  assert.throws(() => piston("0m/s^2 0m/s^2"), /gravity.*3 elements/);
});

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

  const loads = ["rope", "plate0", "plate1", "plate2", "plate3"];
  const probes = loads.map(name =>
    `(probe "${name}_N" :kind field-quantity :interface "${name}" :quantity "reaction" :dims (1 1 -2 0 0 0) :sample-rate 1048576Hz)`
  ).join("\n");
  const load = (text, extra = probes) => WasmRuntime.load(
    enc.encode(text.trimEnd().slice(0, -1) + extra + ")"), packs, lens, undefined);
  for (const [bad, why] of [
    [':interface "missing"', /unknown interface/],
    [':interface "shoes"', /hertz-contact or rope/],
    [':interface "rope" :target "fitting"', /excludes :target/],
    [':interface "rope" :quantity "reaction" :dims (1 0 0 0 0 0)', /force dimensions/],
  ]) {
    const extra = bad.includes("dims")
      ? probes.replace(':interface "rope" :quantity "reaction" :dims (1 1 -2 0 0 0)', bad)
      : probes.replace(':interface "rope"', bad);
    assert.throws(() => load(fsimText, extra), why);
  }
  const rt = load(fsimText);
  const rtNoLeaf = load(noLeafText);
  let ckpt, impact, forceBits;
  try {
    // Dynamic SnapshotDescriptor discovery (zero hard-coded snapshot offsets).
    const desc = JSON.parse(rt.probes());
    assert.equal(desc.schema, "frankensim.runtime.snapshot_descriptor.v1");
    assert.equal(desc.assembly, "elevator");
    const fall = desc.probes.find((p) => p.name === "fall");
    const turn = desc.probes.find((p) => p.name === "turn");
    const platform = desc.probes.find((p) => p.name === "platform_down");
    const fitting = desc.probes.find((p) => p.name === "fitting_down");
    const [rope, ...plates] = loads.map(name => {
      const p = desc.probes.find(p => p.name === name + "_N");
      assert.equal(p.target, name);
      assert.equal(p.unit, "N");
      return p.offset;
    });
    const peaks = plates.map(() => 0);
    assert.equal(platform.unit, "m/s");
    assert.equal(fitting.unit, "m/s");
    assert.ok(fall && turn && fall.offset !== turn.offset);
    assert.equal(fall.unit, "m");
    assert.equal(turn.unit, "1");

    const snap = new Float64Array(rt.snapshot_len());
    let heldMaxM = 0;
    let heldSpeed = 0;
    let previousSpeed = 0;
    let peakDeceleration = 0;
    let reversalStep = 0;
    let maxFallM = 0;
    let maxFallStep = 0;
    let minTurnRad = Infinity;
    let maxTurnRad = -Infinity;
    let arrestedFallM = 0;
    let ckptTargetFallBits = 0n;
    let ckptTargetTurnBits = 0n;
    let ckptTargetSpeedBits = 0n;

    rt.read_probes(snap);
    assert.equal(snap[rope], 0); // No accepted step yet.
    for (let k = 1; k <= totalSteps; k++) {
      rt.step(dt);
      assert.equal(rt.read_probes(snap), rt.snapshot_len());
      if (k === 1) assert.ok(snap[rope] > 0);
      const v = snap[platform.offset];
      if (previousSpeed > 0 && v > 0) {
        peakDeceleration = Math.max(peakDeceleration, (previousSpeed - v) / dt);
      }
      previousSpeed = v;
      plates.forEach((slot, j) => { peaks[j] = Math.max(peaks[j], snap[slot]); });
      if (!impact && snap[plates[1]] > 0) {
        impact = rt.checkpoint();
        forceBits = f64Bits(snap, plates[1]);
      }
      if (k === 20000) {
        ckpt = rt.checkpoint();
      }
      if (k <= 32 || (k >= 21000 && k <= 22000) || k % 64 === 0 || k === 20500 || k === totalSteps) {
        const f = snap[fall.offset];
        const a = snap[turn.offset];
        // G2: both prismatic axes point down. The fitting is released while
        // the pawl reverses the platform at maximum displacement.
        if (k <= 32) heldSpeed = Math.max(heldSpeed, Math.abs(v), Math.abs(snap[fitting.offset]));
        if (k >= 21000 && v < 0 && !reversalStep) reversalStep = k;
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
          ckptTargetSpeedBits = f64Bits(snap, platform.offset);
        }
        if (k === totalSteps) arrestedFallM = f;
      }
    }

    // 1. Held stationary before the rope cut at step 32 (30.5 us).
    assert.ok(heldMaxM < 1e-9, `platform moved before rope cut: ${heldMaxM} m`);
    assert.ok(heldSpeed < 1e-12, `motion before cut: ${heldSpeed} m/s`);
    assert.ok(Math.abs(reversalStep - maxFallStep) <= 1, "reversal must bracket peak fall");
    assert.ok(snap[platform.offset] < 0 && snap[fitting.offset] > 0, "only platform rebounds");
    assert.equal(snap[rope], 0, "released rope goes slack");
    // G2: the hand calculation in fs-system/tests/otis predicts the second
    // plate and a 2076.096 N vertex. Here we read sampled step forces.
    assert.deepEqual([peaks[0], peaks[2], peaks[3]], [0, 0, 0]);
    const handPeakN = 2076.096;
    assert.ok(Math.abs(peaks[1] - handPeakN) < 0.25, `plate1 peak ${peaks[1]} N`);
    // During descent with slack rope the rack and kinetic friction both act
    // upward. Compare velocity differences to the independent force balance.
    const massKg = 7805.73312827728 * 0.1 * 0.05 * 0.05;
    const expectedDeceleration = (handPeakN + 0.195 * 5) / massKg - 9.80665;
    assert.ok(Math.abs(peakDeceleration - expectedDeceleration) < 0.25 / massKg,
      `peak deceleration ${peakDeceleration} m/s²`);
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
    assert.equal(f64Bits(snap, platform.offset), ckptTargetSpeedBits);
    rt.restore(impact);
    rt.read_probes(snap);
    assert.equal(f64Bits(snap, plates[1]), forceBits);

    // 4. Counterfactual assembly edit (Do 3): removing the leaf spring prevents arrest -> free fall.
    const descNoLeaf = JSON.parse(rtNoLeaf.probes());
    const fallNoLeaf = descNoLeaf.probes.find((p) => p.name === "fall");
    const snapNoLeaf = new Float64Array(rtNoLeaf.snapshot_len());
    const freePlates = descNoLeaf.probes.filter(p => p.name.startsWith("plate") && p.unit === "N");
    assert.equal(freePlates.length, 4);
    for (let k = 1; k <= totalSteps; k++) {
      rtNoLeaf.step(dt);
      rtNoLeaf.read_probes(snapNoLeaf);
      for (const p of freePlates) assert.equal(snapNoLeaf[p.offset], 0);
    }
    const freeFallM = snapNoLeaf[fallNoLeaf.offset];
    const freeSpeed = descNoLeaf.probes.find((p) => p.name === "platform_down");
    assert.ok(snapNoLeaf[freeSpeed.offset] > 0, "without the spring the platform keeps falling");
    assert.ok(
      freeFallM > 0.0022,
      `without leaf spring platform must fall freely past 2.2 mm, got ${freeFallM * 1e3} mm`,
    );
    const noLeafLedger = JSON.parse(rtNoLeaf.ledger());
    assert.ok(Math.abs(noLeafLedger.totals.energy_residual_j) < 1e-11);
  } finally {
    impact?.free();
    ckpt?.free();
    rt.free();
    rtNoLeaf.free();
  }
});
