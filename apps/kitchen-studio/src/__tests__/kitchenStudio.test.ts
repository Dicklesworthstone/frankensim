import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { before, describe, it } from "node:test";
import * as THREE from "three";
import {
  ANTHROPOMETRIC_COHORTS,
  EQUIPMENT_CATALOG,
  KITCHEN_ARCHETYPES,
  findOemBrandLeak,
  getBlueprint,
  isValidGenericArchetypeId,
} from "../sim/KitchenSpecs.ts";
import { ParamBus } from "../sim/ParamBus.ts";
import {
  KitchenPhysicsEngine,
  buildManifestForExemplar,
  computeGosneyOlamaInfiltrationW,
  computeHeskestadEntrainmentKgS,
  computeHoodCaptureEfficiency,
  computeMaillardProgress,
} from "../sim/PhysicsModel.ts";
import {
  blenderZUpToWebglYUp,
  decodeReplayBinaryV2,
  encodeReplayBinaryV2,
  interpolateReplayFrames,
  parseAndValidateScene3dManifest,
  quatFromAxisAngle,
  resolveOriginCapability,
  slerpQuat,
  webglYUpToBlenderZUp,
  type SimReplayArchiveV2,
} from "../sim/ReplaySchema.ts";
import { RUSH_TICKS, TickScheduler, createLcg } from "../sim/TickScheduler.ts";
import {
  CLIMATE_PRESETS,
  computeComparisonDiff,
  getClimateSpec,
} from "../controls/ComparisonEngine.ts";
import { buildCanonicalWhatIfFsim, validatedProjectHash } from "../controls/NativeLoopbackClient.ts";
import { evaluateWalkInSurrogatePack } from "../controls/SurrogatePackEvaluator.ts";
import { buildWalkInSurrogateFromWasm } from "../sim/StudioWasmBridge.ts";
import { EXEMPLAR_ASSET_DIR_MAP, loadCanonicalExemplarAsset } from "../../loaders/kitchenAssetLoader.mjs";
import { CameraController } from "../three/CameraController.ts";
import { applySceneTemperatures, fixtureIdAt } from "../three/EquipmentBinder.ts";
import { buildKitchenScene } from "../three/KitchenSceneLoader.ts";
import { createKitchenMaterialPalette } from "../three/ProceduralMaterials.ts";
import { StaffAnimator } from "../three/StaffAnimator.ts";
import {
  THERMAL_MAX_C,
  THERMAL_MIN_C,
  relativeLuminance,
  thermalColorFromCelsius,
} from "../three/ProceduralMaterials.ts";

describe("TickScheduler & Seeded LCG Determinism", () => {
  it("keeps the exact 180 s endpoint and begins the next loop on tick one", () => {
    const scheduler = new TickScheduler({ cycleTicks: RUSH_TICKS });
    scheduler.seek(0.019);
    assert.equal(scheduler.simTimeSec, 1 / 60);
    scheduler.seek(180 - 1 / 60);
    const visited: number[][] = [];
    scheduler.advanceFixedDelta(2 / 60, (_, time, tick) => visited.push([time, tick]));
    assert.deepEqual(visited, [[180, 10800], [1 / 60, 1]]);
    scheduler.seek(999);
    assert.equal(scheduler.tickIndex, 10800);
  });

  it("G3 keeps the requested playback rate across refresh rates and loop boundaries", () => {
    for (const hz of [30, 60, 120, 144]) {
      for (const speed of [0.25, 1, 4, 16]) {
        const scheduler = new TickScheduler({ cycleTicks: RUSH_TICKS });
        scheduler.setSpeed(speed);
        for (let frame = 0; frame <= hz; frame++) {
          scheduler.advanceHostFrame(frame * 1000 / hz);
        }
        assert.equal(scheduler.tickIndex, speed * 60, `${speed}× at ${hz} Hz`);
      }
    }
    const scheduler = new TickScheduler({ cycleTicks: RUSH_TICKS });
    scheduler.seek(179.9);
    scheduler.setSpeed(16);
    scheduler.advanceHostFrame(0);
    assert.equal(scheduler.advanceHostFrame(1000 / 60).tickIndex, 10);
    assert.equal(scheduler.advanceHostFrame(120).stepsExecuted, 48);
    assert.equal(scheduler.advanceHostFrame(500).stepsExecuted, 0);
    assert.equal(scheduler.advanceFixedDelta(1 / 60).stepsExecuted, 1);
  });

  it("produces bit-identical seeded LCG streams for identical seeds", () => {
    const a = createLcg(0x51a7f3);
    const b = createLcg(0x51a7f3);
    for (let i = 0; i < 64; i += 1) {
      assert.equal(a.nextU32(), b.nextU32());
    }
  });

  it("caps fixed-dt substeps at maxCatchup = 3 and re-anchors on tab-switch gap", () => {
    const sched = new TickScheduler({ fixedDtSec: 1 / 60, maxCatchup: 3, reanchorGapSec: 0.25 });
    let steps = 0;

    // First host frame establishes baseline anchor
    const r0 = sched.advanceHostFrame(1000, () => {
      steps += 1;
    });
    assert.equal(r0.reanchored, true);
    assert.equal(r0.stepsExecuted, 0);

    // 100 ms delta (~6 fixed frames) must cap at maxCatchup = 3
    const r1 = sched.advanceHostFrame(1100, () => {
      steps += 1;
    });
    assert.equal(r1.reanchored, false);
    assert.equal(r1.stepsExecuted, 3);
    assert.equal(steps, 3);

    // Tab switch jump of 2.5 s (> 0.25 s) must re-anchor cleanly with 0 catchup ticks
    const r2 = sched.advanceHostFrame(3600, () => {
      steps += 1;
    });
    assert.equal(r2.reanchored, true);
    assert.equal(r2.stepsExecuted, 0);
    assert.equal(steps, 3);

    // Pause prevents advancing and re-anchors on resume
    sched.setPaused(true);
    const r3 = sched.advanceHostFrame(3650, () => {
      steps += 1;
    });
    assert.equal(r3.stepsExecuted, 0);
    sched.setPaused(false);
    const r4 = sched.advanceHostFrame(3700, () => {
      steps += 1;
    });
    assert.equal(r4.reanchored, true);
    assert.equal(r4.stepsExecuted, 0);

    // Playback speed honors the full 0.25x..16x HUD/ParamBus range
    sched.setSpeed(16);
    assert.equal(sched.speed, 16);
    sched.setSpeed(99);
    assert.equal(sched.speed, 16);
    sched.setSpeed(0.25);
    assert.equal(sched.speed, 0.25);
  });
});

describe("ParamBus Canonical Aliases & Bounds", () => {
  it("resolves aliases, clamps out-of-range values, and notifies subscribers once per change", () => {
    const bus = new ParamBus();
    const events: [string, number][] = [];
    const unsub = bus.subscribe((k, v) => events.push([k, v]));

    assert.equal(bus.resolveKey("exhaust_cfm"), "hood_cfm");
    assert.equal(bus.resolveKey("t_ambient_c"), "ambient_temp_c");
    assert.equal(bus.resolveKey("firing_rate"), "burner_firing_pct");

    // Set via alias & verify upper clamping
    const clamped = bus.set("exhaust_cfm", 99999);
    assert.equal(clamped, 14000);
    assert.equal(bus.get("hood_cfm"), 14000);
    assert.equal(events.length, 1);

    // Redundant identical write produces no duplicate notification
    bus.set("hood_cfm", 14000);
    assert.equal(events.length, 1);

    // Non-finite values recover safely to default
    const safeVal = bus.set("ambient_temp_c", Number.NaN);
    assert.equal(safeVal, 25.0);

    unsub();
  });
});

describe("ReplaySchema, Quaternion SLERP & Scene3D Contract", () => {
  it("performs shortest-arc unit quaternion SLERP even with antipodal sign flip", () => {
    const qa = quatFromAxisAngle([0, 0, 1], 0.2);
    const qb = quatFromAxisAngle([0, 0, 1], 0.8);
    // Negate qb (same 3D orientation, negative dot product)
    const qbNeg = [-qb[0], -qb[1], -qb[2], -qb[3]] as const;
    const mid = slerpQuat(qa, qbNeg, 0.5);
    const expected = quatFromAxisAngle([0, 0, 1], 0.5);

    const norm = Math.hypot(mid[0], mid[1], mid[2], mid[3]);
    assert.ok(Math.abs(norm - 1) < 1e-12, `SLERP output must be unit length, got ${norm}`);
    const dot = Math.abs(
      mid[0] * expected[0] + mid[1] * expected[1] + mid[2] * expected[2] + mid[3] * expected[3],
    );
    assert.ok(dot > 0.999999, `Antipodal SLERP must take shortest arc (dot=${dot})`);
  });

  it("round-trips Blender Z-up <-> WebGL Y-up coordinates losslessly", () => {
    const orig = [3.45, 7.12, 1.88] as const;
    const gl = blenderZUpToWebglYUp(orig);
    assert.deepEqual(gl, [3.45, 1.88, -7.12]);
    const back = webglYUpToBlenderZUp(gl);
    assert.deepEqual(back, orig);
  });

  it("validates all 5 canonical kitchen archetypes for SI room bounds, triangle budgets, and Law V-L16", async () => {
    assert.equal(KITCHEN_ARCHETYPES.length, 5);
    for (const arch of KITCHEN_ARCHETYPES) {
      assert.ok(isValidGenericArchetypeId(arch.archetype_id));
      const manifest = buildManifestForExemplar(arch.slug);
      const raw = JSON.stringify(manifest);
      const parsed = parseAndValidateScene3dManifest(raw);

      assert.equal(parsed.archetype_id, arch.archetype_id);
      assert.ok(parsed.triangle_count <= parsed.max_triangle_budget);
      assert.ok(parsed.max_triangle_budget <= 150000);
      assert.equal(findOemBrandLeak(raw), null);

      // Verify every fixture fits inside room shell
      for (const fx of parsed.fixtures) {
        assert.ok(fx.world_aabb_m.min_m[0] >= -1e-4, `${arch.slug}:${fx.fixture_id} minX`);
        assert.ok(fx.world_aabb_m.min_m[1] >= -1e-4, `${arch.slug}:${fx.fixture_id} minY`);
        assert.ok(fx.world_aabb_m.min_m[2] >= -1e-4, `${arch.slug}:${fx.fixture_id} minZ`);
        assert.ok(fx.world_aabb_m.max_m[0] <= parsed.room_shell.width_m + 1e-4, `${arch.slug}:${fx.fixture_id} maxX`);
        assert.ok(fx.world_aabb_m.max_m[1] <= parsed.room_shell.depth_m + 1e-4, `${arch.slug}:${fx.fixture_id} maxY`);
        assert.ok(fx.world_aabb_m.max_m[2] <= parsed.room_shell.ceiling_height_m + 1e-4, `${arch.slug}:${fx.fixture_id} maxZ`);
      }

      // Read the actual scene shipped beside the GLB, independent of the model.
      const key = EXEMPLAR_ASSET_DIR_MAP[arch.slug];
      const dir = new URL(`../../../../assets/kitchens/exemplars/${key}/`, import.meta.url);
      const drawn = parseAndValidateScene3dManifest(await readFile(new URL(`${key}.scene3d.v1.json`, dir), "utf8"));
      assert.deepEqual(manifest, drawn);
      const bp = getBlueprint(arch.slug);
      assert.deepEqual(bp.fixtures.map(f => f.fixture_id), drawn.fixtures.map(f => f.fixture_id));
      const assembly = JSON.parse(await readFile(new URL(`${key}.fsim.json`, dir), "utf8"));
      for (const f of bp.fixtures) {
        const equipment = assembly.fixtures.find((a: { fixture_id: string }) => a.fixture_id === f.fixture_id);
        assert.equal(EQUIPMENT_CATALOG[f.archetype_id]!.rated_power_w, equipment.rated_power_w);
        assert.deepEqual(f.world_aabb_m, drawn.fixtures.find(d => d.fixture_id === f.fixture_id)!.world_aabb_m);
      }
      const floorFixtures = drawn.fixtures.filter(({ world_aabb_m: box }) =>
        box.min_m[2] < 1.2 && box.max_m[2] > 0.3);
      for (const person of bp.cooks) {
        const radius = ANTHROPOMETRIC_COHORTS[person.cohort].torso_capsule_radius_m;
        for (const [x, y] of person.waypoints_m) {
          const room = drawn.room_shell;
          assert.ok(Math.min(x, y, room.width_m - x, room.depth_m - y) > radius);
          for (const { fixture_id, world_aabb_m: box } of floorFixtures) {
            const dx = Math.max(0, box.min_m[0] - x, x - box.max_m[0]);
            const dy = Math.max(0, box.min_m[1] - y, y - box.max_m[1]);
            assert.ok(Math.hypot(dx, dy) > radius, `${arch.slug}: ${person.cook_id} in ${fixture_id}`);
          }
        }
      }
      // Keep the floor layout check, including rotated equipment.
      for (let i = 0; i < floorFixtures.length; i += 1) {
        const a = floorFixtures[i]!;
        const aa = a.world_aabb_m;
        for (const b of floorFixtures.slice(i + 1)) {
          const bb = b.world_aabb_m;
          const overlapX = aa.min_m[0] < bb.max_m[0] - 1e-3 && bb.min_m[0] < aa.max_m[0] - 1e-3;
          const overlapY = aa.min_m[1] < bb.max_m[1] - 1e-3 && bb.min_m[1] < aa.max_m[1] - 1e-3;
          const overlapZ = aa.min_m[2] < bb.max_m[2] - 1e-3 && bb.min_m[2] < aa.max_m[2] - 1e-3;
          assert.equal(
            overlapX && overlapY && overlapZ,
            false,
            `${arch.slug}: static overlap between ${a.fixture_id} and ${b.fixture_id}`,
          );
        }
      }
    }
  });

  it("round-trips fldt.catering.sim_replay.v2 binary frames and interpolates consistently", () => {
    const bus = new ParamBus();
    const engine = new KitchenPhysicsEngine("fast-casual-v1", null, "surrogate");
    const f0 = engine.evaluateAt(0, 0, bus.snapshot());
    const f1 = engine.evaluateAt(1.0, 60, bus.snapshot());

    const archive: SimReplayArchiveV2 = {
      schema_id: "fldt.catering.sim_replay.v2",
      exemplar_slug: "fast-casual-v1",
      duration_sec: 1.0,
      frames: [f0, f1],
    };

    const bytes = encodeReplayBinaryV2(archive);
    const decoded = decodeReplayBinaryV2(bytes);
    assert.equal(decoded.frames.length, 2);
    assert.equal(decoded.exemplar_slug, "fast-casual-v1");
    assert.equal(decoded.frames[1]!.tick_index, 60);

    const mid = interpolateReplayFrames(decoded.frames[0]!, decoded.frames[1]!, 0.5);
    assert.ok(Math.abs(mid.sim_time_sec - 0.5) < 1e-9);
    assert.equal(mid.equipment.length, f0.equipment.length);
    assert.equal(mid.cooks.length, f0.cooks.length);
  });

  it("allows brand and model names (Law V-L16 lifted by the owner, 2026-11-28)", () => {
    assert.equal(findOemBrandLeak("Fixture Hobart mixer, True reach-in"), null);
    assert.ok(isValidGenericArchetypeId("NSF-MIXER-HOBART-60QT"));
  });
});

describe("Thermal IR Colormap Calibration & Origin Badge Honesty", () => {
  it("calibrates 20°C -> 350°C Inferno ramp with strictly monotonic luminance", () => {
    const cold = thermalColorFromCelsius(THERMAL_MIN_C);
    const hot = thermalColorFromCelsius(THERMAL_MAX_C);
    assert.ok(cold.b > cold.r, "20°C endpoint must be cool deep indigo");
    assert.ok(hot.r > 0.95 && hot.g > 0.95, "350°C endpoint must be bright pale yellow");

    let prevLum = -1;
    for (let temp = THERMAL_MIN_C; temp <= THERMAL_MAX_C; temp += 10) {
      const rgb = thermalColorFromCelsius(temp);
      const lum = relativeLuminance(rgb);
      assert.ok(lum > prevLum, `Luminance must increase monotonically at ${temp}°C (${lum} <= ${prevLum})`);
      prevLum = lum;
    }

    // Out-of-bounds clamping stays finite and within [0, 1]
    const subzero = thermalColorFromCelsius(-18);
    const extreme = thermalColorFromCelsius(600);
    assert.deepEqual(subzero, cold);
    assert.deepEqual(extreme, hot);
  });

  it("never claims Core Solve [WASM] unless a live callable step() export is probed", () => {
    const noMod = resolveOriginCapability(null, "wasm");
    assert.equal(noMod.badge, "Page Model [Not Validated]");
    assert.equal(noMod.wasmExportVerified, false);

    const emptyMod = resolveOriginCapability({}, "wasm");
    assert.equal(emptyMod.badge, "Page Model [Not Validated]");
    assert.equal(emptyMod.wasmExportVerified, false);

    const liveWasm = resolveOriginCapability({ step: () => 0 }, "wasm");
    assert.equal(liveWasm.badge, "Core Solve [WASM]");
    assert.equal(liveWasm.wasmExportVerified, true);

    const nativeReplay = resolveOriginCapability(null, "native_replay");
    assert.equal(nativeReplay.badge, "Core Solve [Native Replay]");

    const kinematic = resolveOriginCapability(null, "kinematic");
    assert.equal(kinematic.badge, "Kinematic Replay");
  });
});

describe("Coupled Commercial Kitchen Physics Equations", () => {
  it("responds physically to hood CFM, walk-in door duty, and burner firing changes", () => {
    const bus = new ParamBus();
    const engine = new KitchenPhysicsEngine("fast-casual-v1", null, "surrogate");

    // 1. Hood capture responds sharply to exhaust CFM reduction (Heskestad plume spillage)
    bus.set("hood_cfm", 5200);
    const highFlow = engine.evaluateAt(24, 1440, bus.snapshot());
    bus.set("hood_cfm", 900);
    const lowFlow = engine.evaluateAt(24, 1440, bus.snapshot());
    assert.ok(
      highFlow.plume.capture_efficiency > lowFlow.plume.capture_efficiency + 0.2,
      `Expected capture efficiency drop: high=${highFlow.plume.capture_efficiency} low=${lowFlow.plume.capture_efficiency}`,
    );
    assert.ok(
      lowFlow.plume.upper_zone_wbgt_c > highFlow.plume.upper_zone_wbgt_c + 1.0,
      "Under-exhausted hood must elevate upper-zone WBGT heat stress",
    );

    // 2. Walk-in infiltration responds strictly to Gosney-Olama door open duty
    bus.set("hood_cfm", 4800);
    bus.set("walkin_door_duty_pct", 0);
    const closedDoor = engine.evaluateAt(24, 1440, bus.snapshot());
    bus.set("walkin_door_duty_pct", 35);
    const openDoor = engine.evaluateAt(24, 1440, bus.snapshot());
    assert.ok(openDoor.plume.walkin_infiltration_w > closedDoor.plume.walkin_infiltration_w + 500);
    assert.ok(openDoor.plume.walkin_air_temp_c > closedDoor.plume.walkin_air_temp_c + 0.5);

    // 3. Analytical leaf formulas sanity checks
    assert.ok(computeHeskestadEntrainmentKgS(40, 1.1) > computeHeskestadEntrainmentKgS(10, 1.1));
    assert.ok(computeHoodCaptureEfficiency(4800, 1.2) > computeHoodCaptureEfficiency(1200, 1.2));
    assert.ok(computeGosneyOlamaInfiltrationW(28, 3, 0.5) > 1000);
    assert.ok(computeMaillardProgress(210, 120) > computeMaillardProgress(130, 120));
    assert.equal(computeMaillardProgress(85, 300), 0);
  });

  it("measures the gap behind the saucier against the drawn pass table", () => {
    const bus = new ParamBus();
    bus.set("crew_headcount", 1);
    const first = new KitchenPhysicsEngine("michelin-brigade-v1", null, "surrogate")
      .evaluateAt(0, 0, bus.snapshot());
    // Table edge at 2.438 + 0.762 m, cook centre at 3.58 m, torso radius 0.205 m.
    assert.deepEqual(first.clearance.bottleneck_pair, ["chef-saucier", "pass-table-1"]);
    assert.equal(first.clearance.min_clearance_mm, 175);
  });

  it("maintains positive aisle clearance (min_clearance_mm > 0) across all 5 exemplars over full 180s rush", () => {
    const bus = new ParamBus();
    for (const arch of KITCHEN_ARCHETYPES) {
      const engine = new KitchenPhysicsEngine(arch.slug, null, "surrogate");
      bus.set("hood_cfm", arch.design_exhaust_cfm);
      for (let t = 0; t <= 180; t += 2) {
        const snap = engine.evaluateAt(t, t * 60, bus.snapshot());
        assert.ok(
          snap.clearance.min_clearance_mm > 0,
          `${arch.slug} @ t=${t}s had collision (${snap.clearance.min_clearance_mm} mm between ${snap.clearance.bottleneck_pair.join(" & ")})`,
        );
      }
    }
  });
});

describe("KM10.9 What-If Customizer, Integer Surrogate & Split-Screen Diff Engine", () => {
  it("Fuel Swap (Gas <-> Induction) cuts convective hood load & RTU cooling kW", () => {
    const bus = new ParamBus();
    const engine = new KitchenPhysicsEngine("michelin-brigade-v1", null, "surrogate");
    bus.set("hood_cfm", 5200);
    bus.set("burner_firing_pct", 85);

    bus.set("fuel_mode", 0); // Gas
    const gasSnap = engine.evaluateAt(30, 1800, bus.snapshot());
    bus.set("fuel_mode", 1); // Induction
    const indSnap = engine.evaluateAt(30, 1800, bus.snapshot());

    assert.equal(gasSnap.plume.fuel_mode, "gas");
    assert.equal(indSnap.plume.fuel_mode, "induction");
    assert.ok(
      indSnap.plume.convective_heat_kw < gasSnap.plume.convective_heat_kw * 0.72,
      `Expected induction convective heat (${indSnap.plume.convective_heat_kw}) << gas (${gasSnap.plume.convective_heat_kw})`,
    );
    assert.ok(
      (indSnap.plume.rtu_cooling_kw ?? 0) < (gasSnap.plume.rtu_cooling_kw ?? 0),
      "Induction must lower RTU cooling kW vs open gas",
    );
  });

  it("Climate & Altitude presets model Denver 5,280 ft boiling/density and Phoenix 115 F derating", () => {
    assert.equal(CLIMATE_PRESETS.length, 3);
    const sea = getClimateSpec(0);
    const denver = getClimateSpec(1);
    const phoenix = getClimateSpec(2);

    assert.equal(sea.boilingPointC, 100.0);
    assert.equal(denver.pressureKpa, 83.5);
    assert.equal(denver.boilingPointC, 94.6);
    assert.ok(denver.airDensityKgM3 < sea.airDensityKgM3 * 0.85);
    assert.ok(phoenix.iceHarvestDerate < 0.7);
    assert.ok(phoenix.r744Cop < 2.0);

    const bus = new ParamBus();
    const engine = new KitchenPhysicsEngine("catering-commissary-v1", null, "surrogate");
    bus.set("climate_preset", 1);
    const denSnap = engine.evaluateAt(20, 1200, bus.snapshot());
    assert.equal(denSnap.plume.boiling_point_c, 94.6);

    bus.set("climate_preset", 2);
    bus.set("ambient_temp_c", 46.1);
    const phxSnap = engine.evaluateAt(20, 1200, bus.snapshot());
    assert.equal(phxSnap.plume.r744_cop, 1.72);
    assert.ok(phxSnap.plume.upper_zone_wbgt_c > denSnap.plume.upper_zone_wbgt_c + 10.0);
  });

  it("keeps one load's real inputs and distinguishes observed, missing and legacy timing", () => {
    const bus = new ParamBus();
    const w = new Float64Array(60);
    w.set([1, 390, 92, 171, 9800, 10, 6, 1, 1, 13], 36);
    w.set([20, 1600, 9, 12000], 56);
    const read = () => buildWalkInSurrogateFromWasm(w, bus.snapshot());
    const load = read();
    assert.equal(load.stage2_70_to_41_min, 171);
    assert.equal(load.fda_box_air_pass, true);
    assert.deepEqual(load.wave, {
      hot_pans_count: 13, pan_depth_tenths_in: 20, prechill_temp_decidegf: 1600,
      door_open_min_per_hr: 9, evap_capacity_btu_hr: 12000,
    });
    w[39] = -2;
    const partial = read();
    assert.equal(partial.decision, "partial");
    assert.equal(partial.stage2_70_to_41_min, null);
    assert.equal(partial.fda_box_air_pass, null);
    assert.equal(partial.stage1_135_to_70_min, 92);
    assert.equal(partial.peak_box_air_decidegf, 390);
    assert.match(partial.escalate_reason!, /unfinished/);
    assert.equal(buildWalkInSurrogateFromWasm(w.slice(0, 56), bus.snapshot()).wave, null);
    w[36] = 0;
    assert.equal(read().peak_box_air_decidegf, null);
  });

  it("illustrates a smaller walk-in load without inventing pre-cooling, timing or widths", () => {
    const dump25 = evaluateWalkInSurrogatePack({
      hot_pans_count: 25,
      pan_depth_tenths_in: 40,
      prechill_temp_decidegf: 1600,
      door_open_min_per_hr: 10,
      evap_capacity_btu_hr: 12000,
      staggered_t1_t0: false,
    });
    assert.equal(dump25.decision, "illustration");
    assert.equal(dump25.in_validity_domain, true);
    assert.equal(dump25.stage2_70_to_41_min, null);
    assert.equal(dump25.fda_box_air_pass, null);

    const t1t0 = evaluateWalkInSurrogatePack({
      hot_pans_count: 25,
      pan_depth_tenths_in: 20,
      prechill_temp_decidegf: 1600,
      door_open_min_per_hr: 10,
      evap_capacity_btu_hr: 12000,
      staggered_t1_t0: true,
    });
    assert.equal(t1t0.decision, "illustration");
    assert.equal(t1t0.in_validity_domain, true);
    assert.deepEqual(t1t0.wave, { ...dump25.wave, hot_pans_count: 13, pan_depth_tenths_in: 20 });
    assert.ok(t1t0.peak_box_air_decidegf! < dump25.peak_box_air_decidegf!);
    assert.equal(t1t0.half_width_box_air_decidegf, null);
    assert.equal(t1t0.fda_box_air_pass, null);
    assert.equal(t1t0.fda_stage1_pass, null);

    // No estimate beyond the 30 pans of the table (35 hot pans)
    const ood = evaluateWalkInSurrogatePack({
      hot_pans_count: 35,
      pan_depth_tenths_in: 40,
      prechill_temp_decidegf: 1600,
      door_open_min_per_hr: 10,
      evap_capacity_btu_hr: 12000,
      staggered_t1_t0: false,
    });
    assert.equal(ood.decision, "escalate");
    assert.equal(ood.in_validity_domain, false);
    assert.ok(ood.escalate_reason !== null);
  });

  it("accepts only structural validation of the submitted cookline project", async () => {
    const bus = new ParamBus();
    const source = buildCanonicalWhatIfFsim("mall-qsr-v1", bus.snapshot());
    // CLI wire example only. No native run is implied by this parser test.
    const receipt = {
      schema: "frankensim.cli.result.v1", command: "validate", status: "ok",
      authority: "structural-project-admission", finding_count: 0, project_hash: "ab".repeat(32),
    };
    const packet = (result: typeof receipt) => JSON.stringify({
      status: "ok", exit_code: 0, source_sha256: createHash("sha256").update(source).digest("hex"),
      receipt_stdout: JSON.stringify(result),
    });
    assert.equal(await validatedProjectHash(source, packet(receipt)), receipt.project_hash);
    bus.set("fuel_mode", 1);
    const changed = buildCanonicalWhatIfFsim("mall-qsr-v1", bus.snapshot());
    assert.equal(await validatedProjectHash(changed, packet(receipt)), null);
    assert.equal(await validatedProjectHash(source, packet({ ...receipt, finding_count: 1 })), null);
    assert.equal(await validatedProjectHash(source, packet({ ...receipt, command: "run" })), null);
    assert.equal(await validatedProjectHash(source, "<html>Studio</html>"), null);
  });

  it("G0 withholds the walk-in verdict and delta when a comparison leaves the model range", () => {
    const bus = new ParamBus();
    const compare = () => computeComparisonDiff("fast-casual-v1", "gas_vs_induction", bus.snapshot(), 45, 2700);
    bus.set("walkin_hot_pans", 31);
    const refused = compare();
    for (const side of [refused.baseline, refused.candidate]) {
      assert.equal(side.peakWalkinF, null);
      assert.equal(side.walkinPass41F, null);
      assert.equal(side.surrogate.decision, "escalate");
      assert.ok(side.surrogate.escalate_reason);
      assert.ok(!("peak_box_air_decidegf" in side.surrogate));
    }
    assert.equal(refused.deltaPeakWalkinF, null);
    assert.ok(refused.deltaRtuCoolingKw < 0);
    bus.set("walkin_hot_pans", 30);
    assert.equal(compare().deltaPeakWalkinF, 0);
  });

  it("Split-screen comparison computes quantitative deltas and generates Law V-L16 clean canonical .fsim", () => {
    const bus = new ParamBus();
    const walkinDiff = computeComparisonDiff("catering-commissary-v1", "walkin_btu_wall", bus.snapshot(), 45, 2700);
    assert.equal(walkinDiff.baseline.walkinPass41F, null);
    assert.equal(walkinDiff.candidate.walkinPass41F, null);
    assert.equal(walkinDiff.baseline.params.walkin_door_duty_pct, walkinDiff.candidate.params.walkin_door_duty_pct);
    assert.ok(walkinDiff.deltaPeakWalkinF !== null && walkinDiff.deltaPeakWalkinF < -4.0);

    const fuelDiff = computeComparisonDiff("michelin-brigade-v1", "gas_vs_induction", bus.snapshot(), 45, 2700);
    assert.ok(fuelDiff.deltaRtuCoolingKw < -1.0);
    assert.ok(fuelDiff.deltaUpperWbgtC < -0.5);

    const fsim = buildCanonicalWhatIfFsim("fast-casual-v1", bus.snapshot());
    assert.equal(findOemBrandLeak(fsim), null);
    assert.ok(fsim.includes("PreOperationalDesignScreen/NoRegulatoryCertification"));
  });
});

describe("The Blender kitchens as they are drawn", () => {
  before(() => {
    // The page asks its server for these files; here they come from the repository.
    globalThis.fetch = async (url) =>
      new Response(await readFile(new URL(String(url).replace("./kitchen-assets", "../../../../assets/kitchens"), import.meta.url)));
  });

  const isShell = (o: THREE.Object3D): boolean =>
    [o.name, o.parent?.name ?? ""].some((name) => /^arch_(walls|ceiling)/.test(name));

  for (const { slug } of KITCHEN_ARCHETYPES) {
    it(`${slug}: the overview camera sees into the room, and a cook still has walls and a ceiling`, async () => {
      const asset = await loadCanonicalExemplarAsset(slug);
      assert.ok(asset);
      const kitchen = buildKitchenScene(slug, createKitchenMaterialPalette());
      const frame = new KitchenPhysicsEngine(slug, null, "surrogate").evaluateAt(20, 1200, new ParamBus().snapshot());
      applySceneTemperatures(asset.thermalMeshes, frame);
      const tintedFixtures = new Set<string>();
      const tint = new THREE.Color();
      for (const mesh of asset.thermalMeshes) {
        const batch = mesh instanceof THREE.InstancedMesh ? mesh : null;
        for (let i = 0; i < (batch?.count ?? 1); i++) {
          const id = fixtureIdAt(mesh, batch ? i : undefined);
          if (!id) continue;
          tintedFixtures.add(id);
          const eq = frame.equipment.find(e => e.fixture_id === id);
          assert.ok(eq, id);
          const c = thermalColorFromCelsius(eq.surface_temp_c);
          if (batch?.instanceColor) batch.getColorAt(i, tint);
          else tint.copy((mesh.material as THREE.MeshStandardMaterial).color);
          assert.ok(Math.hypot(tint.r - c.r, tint.g - c.g, tint.b - c.b) < 1e-6, id);
        }
      }
      assert.deepEqual(tintedFixtures, new Set(kitchen.fixtures.keys()));
      for (const cold of asset.coldApplianceMeshes ?? []) {
        assert.equal(EQUIPMENT_CATALOG[cold.archetypeId]!.category, "cold_storage", cold.fixtureId);
      }
      // The procedural fallback uses a different local front. Its collision
      // boxes still occupy exactly the drawn footprints after the yaw transform.
      for (const rig of kitchen.fixtures.values()) {
        const [w, d, h] = rig.extents_m;
        rig.rootGroup.updateMatrix();
        const bounds = new THREE.Box3(new THREE.Vector3(0, 0, -d), new THREE.Vector3(w, h, 0))
          .applyMatrix4(rig.rootGroup.matrix);
        const { min_m: lo, max_m: hi } = rig.placement.world_aabb_m;
        assert.ok(bounds.min.distanceTo(new THREE.Vector3(lo[0], lo[2], -hi[1])) < 1e-4, rig.fixture_id);
        assert.ok(bounds.max.distanceTo(new THREE.Vector3(hi[0], hi[2], -lo[1])) < 1e-4, rig.fixture_id);
      }
      kitchen.rootGroup.add(asset.sceneGroup);
      kitchen.rootGroup.updateMatrixWorld(true);
      const camera = new THREE.PerspectiveCamera();
      const element = { addEventListener() {}, removeEventListener() {}, style: {} } as unknown as HTMLElement;
      const page = globalThis as unknown as { window?: unknown };
      page.window ??= { addEventListener() {}, removeEventListener() {}, matchMedia: () => ({ matches: true, addEventListener() {} }) };
      new CameraController(camera, element).bindKitchen(kitchen, true);

      const { width_m: w, depth_m: d, ceiling_height_m: h } = kitchen.blueprint.spec;
      const inside = new THREE.Box3().setFromPoints([kitchen.zUpToWorld([0, 0, 0]), kitchen.zUpToWorld([w, d, h])]).expandByScalar(-0.1);
      // A partition in the middle of the room may hide things, and so may the rim on top of the walls, the room's outline.
      const isRim = (hit: THREE.Intersection): boolean => hit.face!.normal.y > 0.5 && hit.point.y < h + 0.05;
      const shellHit = (from: THREE.Vector3, to: THREE.Vector3): THREE.Intersection | undefined => {
        const ray = new THREE.Raycaster(from, to.clone().sub(from).normalize(), 0, from.distanceTo(to));
        const hits = ray.intersectObject(asset.sceneGroup, true);
        return hits.find((hit) => isShell(hit.object) && !inside.containsPoint(hit.point) && !isRim(hit));
      };
      const eye = kitchen.zUpToWorld([w * 0.5, d * 0.5, 1.5]);
      let seen = 0;
      for (const fx of [0.2, 0.5, 0.8]) for (const fy of [0.2, 0.5, 0.8]) {
        if (!shellHit(camera.position, kitchen.zUpToWorld([w * fx, d * fy, 0.9]))) seen += 1;
      }
      assert.equal(seen, 9, `places in the room in sight from ${camera.position.toArray()}`);
      for (const [x, y, z] of [[0.5, 0.5, h + 1], [-1, d * 0.45, 1.5], [w + 1, d * 0.55, 1.5], [w * 0.05, -1, 2.6], [w * 0.05, d + 1, 2.6]] as const) {
        assert.ok(shellHit(eye, kitchen.zUpToWorld([x, y, z])), `the room is open towards ${[x, y, z]}`);
      }
    });
  }

  it("every cook stands on their feet, looks ahead and has both hands in front of them", async () => {
    const kitchen = buildKitchenScene("michelin-brigade-v1", createKitchenMaterialPalette());
    const staff = new StaffAnimator(kitchen, createKitchenMaterialPalette());
    assert.ok((await staff.mountCanonicalStaffRigs()) >= 3);
    for (const second of [0, 3.7, 11.3]) {
      const engine = new KitchenPhysicsEngine("michelin-brigade-v1", null, "surrogate");
      staff.applySnapshot(engine.evaluateAt(second, Math.round(second * 60), new ParamBus().snapshot()));
      kitchen.rootGroup.updateMatrixWorld(true);
      for (const id of staff.getCookIds()) {
        const rig = staff.getRig(id)!;
        const at = (bone: string): THREE.Vector3 =>
          rig.rootGroup.worldToLocal(rig.skinnedRig!.bones.get(bone)!.getWorldPosition(new THREE.Vector3()));
        for (const [side, sign] of [["L", 1], ["R", -1]] as const) {
          assert.ok(at(`foot_${side}`).y < 0.2, `${id}: ${side} foot at ${at(`foot_${side}`).y} m`);
          assert.ok(at(`toe_${side}`).z > at(`foot_${side}`).z, `${id}: ${side} toes point backwards`);
          const hand = at(`hand_${side}`);
          assert.ok(hand.z > 0.1 && hand.y < at(`upper_arm_${side}`).y && hand.y > 0.6, `${id}: ${side} hand at ${hand.toArray()}`);
          assert.ok(hand.x * sign > 0.1, `${id}: ${side} hand on the wrong side`);
        }
        const { position, target } = staff.getHeadPovPose(id)!;
        const ahead = rig.rootGroup.worldToLocal(target.clone()).sub(rig.rootGroup.worldToLocal(position.clone()));
        assert.ok(at("gaze_target").z > at("head").z && ahead.z > 0, `${id} looks back through the own head`);
      }
    }
  });
});
