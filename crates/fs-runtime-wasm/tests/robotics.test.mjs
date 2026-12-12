import test from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const pkgDir = process.env.FS_RUNTIME_WASM_PKG
  ? path.resolve(process.env.FS_RUNTIME_WASM_PKG)
  : path.resolve(here, "../pkg");
const expectFeatures = process.env.FS_RUNTIME_WASM_EXPECT_FEATURES || null;
const require = createRequire(import.meta.url);
const wasmPath = path.join(pkgDir, "fs_runtime_wasm_bg.wasm");
const wasmBytes = fs.readFileSync(wasmPath);
assert.equal(
  wasmBytes.subarray(0, 4).toString("latin1"),
  "\0asm",
  `expected real compiled wasm32 binary at ${wasmPath}`,
);
const wasmSha256 = crypto.createHash("sha256").update(wasmBytes).digest("hex");
const mod = require(path.join(pkgDir, "fs_runtime_wasm.js"));
const { WasmRuntime, WasmRoboticsScene, WasmFlexRoboticsScene } = mod;

const f64Bits = (arr) => {
  const f64 = arr instanceof Float64Array ? arr : Float64Array.from(arr);
  return Array.from(new BigUint64Array(f64.buffer, f64.byteOffset, f64.length));
};

const scalarF64Bits = (v) => {
  const buf = new ArrayBuffer(8);
  new Float64Array(buf)[0] = v;
  return new BigUint64Array(buf)[0];
};

function parseRefusal(fn) {
  let caught = null;
  try {
    fn();
  } catch (err) {
    caught = err;
  }
  assert.notEqual(caught, null, "expected canonical RuntimeRefusal throw");
  const parsed = JSON.parse(String(caught));
  assert.equal(typeof parsed.code, "string", `refusal missing code: ${caught}`);
  assert.equal(typeof parsed.stage, "string", `refusal missing stage: ${caught}`);
  return parsed;
}

function makeTracker() {
  return {
    totalChecks: 0,
    exactBitMatches: 0,
    firstNonZeroUlp: null,
    maxAbsErr: 0,
    worst: null,
  };
}

function compareVector({ step, channels, expected, actual, tracker }) {
  assert.equal(actual.length, expected.length, `step ${step}: length mismatch`);
  assert.equal(actual.length, channels.length, `step ${step}: channel spec length mismatch`);
  for (let i = 0; i < channels.length; i++) {
    const ch = channels[i];
    const exp = expected[i];
    const act = actual[i];
    assert.ok(Number.isFinite(act), `step ${step} channel ${ch.name} (${ch.unit}) non-finite: ${act}`);
    const err = Math.abs(act - exp);
    tracker.totalChecks += 1;
    if (scalarF64Bits(act) === scalarF64Bits(exp)) {
      tracker.exactBitMatches += 1;
    } else if (tracker.firstNonZeroUlp === null) {
      tracker.firstNonZeroUlp = { step, channel: ch.name, unit: ch.unit, absErr: err };
    }
    if (tracker.worst === null || err > tracker.maxAbsErr) {
      tracker.maxAbsErr = err;
      tracker.worst = { step, channel: ch.name, unit: ch.unit, tol: ch.tol, absErr: err };
    }
    assert.ok(
      err <= ch.tol,
      `first differing step=${step} channel=${ch.name} units=${ch.unit} tolerance=${ch.tol} native=${exp} wasm=${act} abs_err=${err}`,
    );
  }
}

test("feature-gate export surface stays explicit across default, robotics, and robotics-flex packages", () => {
  assert.equal(typeof WasmRuntime, "function", "WasmRuntime must always be exported");
  if (expectFeatures === "default") {
    assert.equal(WasmRoboticsScene, undefined, "default package must not export WasmRoboticsScene");
    assert.equal(WasmFlexRoboticsScene, undefined, "default package must not export WasmFlexRoboticsScene");
  } else if (expectFeatures === "robotics") {
    assert.equal(typeof WasmRoboticsScene, "function", "robotics package must export WasmRoboticsScene");
    assert.equal(WasmFlexRoboticsScene, undefined, "robotics package must not export WasmFlexRoboticsScene");
  } else if (expectFeatures === "robotics-flex") {
    assert.equal(typeof WasmRoboticsScene, "function", "robotics-flex package must export WasmRoboticsScene");
    assert.equal(typeof WasmFlexRoboticsScene, "function", "robotics-flex package must export WasmFlexRoboticsScene");
  }
  const detected = WasmFlexRoboticsScene
    ? "robotics-flex"
    : WasmRoboticsScene
      ? "robotics"
      : "default";
  console.log(`[wasm-surface] features=${detected} wasm_sha256=${wasmSha256} bytes=${wasmBytes.length}`);
});

test(
  "rigid mechanism (rigid_optimus_arm.xml) built wasm32 matches native Rust poses & sensors, 0-ULP replay, and branch",
  { skip: !WasmRoboticsScene ? "WasmRoboticsScene not enabled in this feature build" : false },
  () => {
    const modelXml = fs.readFileSync(path.join(here, "fixtures/rigid_optimus_arm.xml"), "utf8");
    const ref = JSON.parse(
      fs.readFileSync(path.join(here, "fixtures/rigid_optimus_arm_native_ref.json"), "utf8"),
    );
    assert.equal(ref.schema, "frankensim.robotics.wasm_parity_ref.v1");

    const scene = WasmRoboticsScene.fromMjcf(modelXml);
    let cp20 = null;
    try {
      assert.equal(scene.nq(), 2);
      assert.equal(scene.nv(), 2);
      assert.equal(scene.nu(), 1);
      assert.equal(scene.nlinks(), 2);
      assert.equal(scene.nmocap(), 1);
      assert.equal(scene.sensorDim(), 16);
      assert.equal(scene.drivetrainCount(), 2);
      assert.equal(scene.defaultDtS(), ref.dt_s);

      scene.setDrivetrainPdCommand(0, -0.35, 0.0, 220.0, 22.0, 0.0, true);
      scene.setDrivetrainPdCommand(1, 0.25, 0.0, 120.0, 10.0, 0.0, false);

      const poseTracker = makeTracker();
      const sensorTracker = makeTracker();
      let step20PoseBits = null;
      let step20SensorBits = null;

      for (let step = 1; step <= ref.total_steps; step++) {
        const ctrl = step <= ref.checkpoint_step ? new Float64Array([1.5]) : new Float64Array([-1.25]);
        assert.equal(scene.stepCtrl(ref.dt_s, ctrl), BigInt(step));
        const poses = scene.linkPosesFlat();
        const sensors = scene.evaluateSensors();
        const expected = ref.steps[step - 1];
        assert.equal(expected.step, step);

        compareVector({
          step,
          channels: ref.pose_channels,
          expected: expected.link_poses,
          actual: poses,
          tracker: poseTracker,
        });
        compareVector({
          step,
          channels: ref.sensor_channels,
          expected: expected.sensors,
          actual: sensors,
          tracker: sensorTracker,
        });

        if (step === ref.checkpoint_step) {
          cp20 = scene.checkpoint();
          assert.equal(cp20.steps(), BigInt(ref.checkpoint_step));
          assert.equal(cp20.timeS(), scene.timeS());
          step20PoseBits = f64Bits(poses);
          step20SensorBits = f64Bits(sensors);
          scene.setDrivetrainTorqueFeedbackPdCommand(0, -0.45, 0.0, 240.0, 20.0, 0.0, 1.5, 0.005);
          scene.setDrivetrainTorqueCommand(1, -2.5);
        }
      }

      const endPoseBits = f64Bits(scene.linkPosesFlat());
      const endSensorBits = f64Bits(scene.evaluateSensors());
      const endQposBits = f64Bits(scene.qpos());
      const endQvelBits = f64Bits(scene.qvel());
      const dt0Json = scene.drivetrainTelemetryJson(0);
      const dt1Json = scene.drivetrainTelemetryJson(1);
      const busJson = scene.sharedDcBusTelemetryJson();
      const dt0 = JSON.parse(dt0Json);
      const dt1 = JSON.parse(dt1Json);
      const bus = JSON.parse(busJson);
      assert.ok(Math.abs(dt0.outputTorqueNm - ref.final_drivetrains[0].outputTorqueNm) <= 1e-8);
      assert.ok(Math.abs(dt0.dualEncoderTorqueNm - ref.final_drivetrains[0].dualEncoderTorqueNm) <= 1e-8);
      assert.ok(Math.abs(dt0.windingTempK - ref.final_drivetrains[0].windingTempK) <= 1e-8);
      assert.ok(Math.abs(dt1.outputTorqueNm - ref.final_drivetrains[1].outputTorqueNm) <= 1e-8);
      assert.ok(Math.abs(bus.busVoltageV - ref.final_dc_bus.busVoltageV) <= 1e-8);
      assert.ok(Math.abs(bus.socFraction - ref.final_dc_bus.socFraction) <= 1e-10);

      // Same-instance restore + deterministic 0-ULP replay from checkpoint step 20.
      scene.restore(cp20);
      assert.equal(scene.steps(), BigInt(ref.checkpoint_step));
      assert.equal(scene.timeS(), cp20.timeS());
      assert.deepEqual(f64Bits(scene.linkPosesFlat()), step20PoseBits);
      assert.deepEqual(f64Bits(scene.evaluateSensors()), step20SensorBits);

      scene.setDrivetrainTorqueFeedbackPdCommand(0, -0.45, 0.0, 240.0, 20.0, 0.0, 1.5, 0.005);
      scene.setDrivetrainTorqueCommand(1, -2.5);
      for (let step = ref.checkpoint_step + 1; step <= ref.total_steps; step++) {
        scene.stepCtrl(ref.dt_s, new Float64Array([-1.25]));
      }
      assert.deepEqual(f64Bits(scene.linkPosesFlat()), endPoseBits, "rigid replay poses must match to 0 ULPs");
      assert.deepEqual(f64Bits(scene.evaluateSensors()), endSensorBits, "rigid replay sensors must match to 0 ULPs");
      assert.deepEqual(f64Bits(scene.qpos()), endQposBits, "rigid replay qpos must match to 0 ULPs");
      assert.deepEqual(f64Bits(scene.qvel()), endQvelBits, "rigid replay qvel must match to 0 ULPs");
      assert.equal(scene.drivetrainTelemetryJson(0), dt0Json);
      assert.equal(scene.drivetrainTelemetryJson(1), dt1Json);
      assert.equal(scene.sharedDcBusTelemetryJson(), busJson);

      // Same-instance restore + branch-on-resume (BrakeHold on shoulder, +4 Nm elbow, ctrl=+3).
      scene.restore(cp20);
      scene.setDrivetrainBrakeHold(0);
      scene.setDrivetrainTorqueCommand(1, 4.0);
      for (let step = ref.checkpoint_step + 1; step <= ref.total_steps; step++) {
        scene.stepCtrl(ref.dt_s, new Float64Array([3.0]));
      }
      const branchPoses = scene.linkPosesFlat();
      const branchSensors = scene.evaluateSensors();
      const primaryEndSensors = ref.steps[ref.total_steps - 1].sensors;
      const shoulderDiff = Math.abs(branchSensors[0] - primaryEndSensors[0]);
      const elbowDiff = Math.abs(branchSensors[1] - primaryEndSensors[1]);
      assert.ok(
        shoulderDiff > 1e-3 && elbowDiff > 5e-3,
        `rigid branch angles must diverge from primary: d_shoulder=${shoulderDiff} rad, d_elbow=${elbowDiff} rad`,
      );
      compareVector({
        step: ref.total_steps,
        channels: ref.pose_channels,
        expected: ref.branch_final.link_poses,
        actual: branchPoses,
        tracker: makeTracker(),
      });
      compareVector({
        step: ref.total_steps,
        channels: ref.sensor_channels,
        expected: ref.branch_final.sensors,
        actual: branchSensors,
        tracker: makeTracker(),
      });

      // Timeline scrub + branch trims old future cleanly.
      const hlenBefore = scene.historyLen();
      assert.equal(scene.scrubHistoryTo(5), true);
      assert.equal(scene.historyCursor(), 5);
      scene.stepCtrl(ref.dt_s, new Float64Array([-2.0]));
      assert.ok(scene.historyLen() < hlenBefore, "stepping from scrubbed past must branch history");

      console.log(
        `[rigid-parity] model=${ref.case} dt=${ref.dt_s}s steps=${ref.total_steps} ckpt=${ref.checkpoint_step} ` +
          `wasm_sha256=${wasmSha256} first_diff=none ` +
          `pose_max_err=${poseTracker.maxAbsErr.toExponential(3)}(${poseTracker.worst.channel}[${poseTracker.worst.unit}]<=tol ${poseTracker.worst.tol}) ` +
          `pose_exact_bits=${poseTracker.exactBitMatches}/${poseTracker.totalChecks} ` +
          `sensor_max_err=${sensorTracker.maxAbsErr.toExponential(3)}(${sensorTracker.worst.channel}[${sensorTracker.worst.unit}]<=tol ${sensorTracker.worst.tol}) ` +
          `sensor_exact_bits=${sensorTracker.exactBitMatches}/${sensorTracker.totalChecks}`,
      );
    } finally {
      cp20?.free();
      scene.free();
    }
  },
);

test(
  "opt-in flex mechanism (flex_optimus_sponge.xml) built wasm32 matches native Rust rigid+FEM poses & sensors, 0-ULP replay, and branch",
  { skip: !WasmFlexRoboticsScene ? "WasmFlexRoboticsScene not enabled in this feature build" : false },
  () => {
    const modelXml = fs.readFileSync(path.join(here, "fixtures/flex_optimus_sponge.xml"), "utf8");
    const ref = JSON.parse(
      fs.readFileSync(path.join(here, "fixtures/flex_optimus_sponge_native_ref.json"), "utf8"),
    );
    assert.equal(ref.schema, "frankensim.robotics.wasm_parity_ref.v1");

    const flexPosChannels = Array.from({ length: 24 }, (_, i) => ({
      name: `sponge.node${Math.floor(i / 3)}.${["x", "y", "z"][i % 3]}`,
      unit: ref.flex_position_unit,
      tol: ref.flex_position_tol,
    }));

    const scene = WasmFlexRoboticsScene.fromMjcf(modelXml);
    let cp15 = null;
    try {
      assert.equal(scene.nq(), 1);
      assert.equal(scene.nu(), 1);
      assert.equal(scene.nlinks(), 1);
      assert.equal(scene.nflex(), 1);
      assert.equal(scene.sensorDim(), 6);
      assert.equal(scene.drivetrainCount(), 1);
      assert.equal(scene.defaultDtS(), ref.dt_s);

      scene.setDrivetrainPdCommand(0, 0.28, 0.0, 240.0, 20.0, 0.0, true);

      const poseTracker = makeTracker();
      const sensorTracker = makeTracker();
      const flexComTracker = makeTracker();
      const flexPtsTracker = makeTracker();
      let step15PoseBits = null;
      let step15FlexBits = null;
      let step15SensorBits = null;

      for (let step = 1; step <= ref.total_steps; step++) {
        const ctrl = step <= ref.checkpoint_step ? new Float64Array([0.5]) : new Float64Array([-0.4]);
        assert.equal(scene.stepCtrl(ref.dt_s, ctrl), BigInt(step));
        const poses = scene.linkPosesFlat();
        const sensors = scene.evaluateSensors();
        const com = scene.flexCenterOfMass(0);
        const pts = scene.flexPositionsFlat(0);
        const expected = ref.steps[step - 1];
        assert.equal(expected.step, step);

        compareVector({ step, channels: ref.pose_channels, expected: expected.link_poses, actual: poses, tracker: poseTracker });
        compareVector({ step, channels: ref.sensor_channels, expected: expected.sensors, actual: sensors, tracker: sensorTracker });
        compareVector({ step, channels: ref.flex_com_channels, expected: expected.flex_com, actual: com, tracker: flexComTracker });
        compareVector({ step, channels: flexPosChannels, expected: expected.flex_positions, actual: pts, tracker: flexPtsTracker });

        if (step === ref.checkpoint_step) {
          cp15 = scene.checkpoint();
          assert.equal(cp15.steps(), BigInt(ref.checkpoint_step));
          assert.equal(cp15.timeS(), scene.timeS());
          step15PoseBits = f64Bits(poses);
          step15FlexBits = f64Bits(pts);
          step15SensorBits = f64Bits(sensors);
          scene.setDrivetrainTorqueFeedbackPdCommand(0, 0.34, 0.0, 260.0, 22.0, 0.0, 1.2, 0.005);
        }
      }

      const endPoseBits = f64Bits(scene.linkPosesFlat());
      const endFlexBits = f64Bits(scene.flexPositionsFlat(0));
      const endSensorBits = f64Bits(scene.evaluateSensors());
      const dt0Json = scene.drivetrainTelemetryJson(0);
      const busJson = scene.sharedDcBusTelemetryJson();
      const dt0 = JSON.parse(dt0Json);
      const bus = JSON.parse(busJson);
      assert.ok(Math.abs(dt0.outputTorqueNm - ref.final_drivetrains[0].outputTorqueNm) <= 1e-8);
      assert.ok(Math.abs(dt0.windingTempK - ref.final_drivetrains[0].windingTempK) <= 1e-8);
      assert.ok(Math.abs(bus.busVoltageV - ref.final_dc_bus.busVoltageV) <= 1e-8);
      assert.ok(Math.abs(bus.socFraction - ref.final_dc_bus.socFraction) <= 1e-10);

      // Same-instance restore + deterministic 0-ULP replay across rigid + 3D FEM + sensors.
      scene.restore(cp15);
      assert.equal(scene.steps(), BigInt(ref.checkpoint_step));
      assert.equal(scene.timeS(), cp15.timeS());
      assert.deepEqual(f64Bits(scene.linkPosesFlat()), step15PoseBits);
      assert.deepEqual(f64Bits(scene.flexPositionsFlat(0)), step15FlexBits);
      assert.deepEqual(f64Bits(scene.evaluateSensors()), step15SensorBits);

      scene.setDrivetrainTorqueFeedbackPdCommand(0, 0.34, 0.0, 260.0, 22.0, 0.0, 1.2, 0.005);
      for (let step = ref.checkpoint_step + 1; step <= ref.total_steps; step++) {
        scene.stepCtrl(ref.dt_s, new Float64Array([-0.4]));
      }
      assert.deepEqual(f64Bits(scene.linkPosesFlat()), endPoseBits, "flex replay poses must match to 0 ULPs");
      assert.deepEqual(f64Bits(scene.flexPositionsFlat(0)), endFlexBits, "flex replay nodes must match to 0 ULPs");
      assert.deepEqual(f64Bits(scene.evaluateSensors()), endSensorBits, "flex replay sensors must match to 0 ULPs");
      assert.equal(scene.drivetrainTelemetryJson(0), dt0Json);
      assert.equal(scene.sharedDcBusTelemetryJson(), busJson);

      // Same-instance restore + branch-on-resume (retract arm upward).
      scene.restore(cp15);
      scene.setDrivetrainPdCommand(0, -0.25, 0.0, 200.0, 18.0, 0.0, true);
      for (let step = ref.checkpoint_step + 1; step <= ref.total_steps; step++) {
        scene.stepCtrl(ref.dt_s, new Float64Array([-2.0]));
      }
      const branchPoses = scene.linkPosesFlat();
      const branchSensors = scene.evaluateSensors();
      const branchCom = scene.flexCenterOfMass(0);
      const branchPts = scene.flexPositionsFlat(0);
      assert.ok(
        Math.abs(branchSensors[0] - ref.steps[ref.total_steps - 1].sensors[0]) > 5e-3,
        "flex branch arm angle must diverge from primary squeeze trajectory",
      );
      compareVector({ step: ref.total_steps, channels: ref.pose_channels, expected: ref.branch_final.link_poses, actual: branchPoses, tracker: makeTracker() });
      compareVector({ step: ref.total_steps, channels: ref.sensor_channels, expected: ref.branch_final.sensors, actual: branchSensors, tracker: makeTracker() });
      compareVector({ step: ref.total_steps, channels: ref.flex_com_channels, expected: ref.branch_final.flex_com, actual: branchCom, tracker: makeTracker() });
      compareVector({ step: ref.total_steps, channels: flexPosChannels, expected: ref.branch_final.flex_positions, actual: branchPts, tracker: makeTracker() });

      // Timeline scrub + branch trims old future cleanly.
      const hlenBefore = scene.historyLen();
      assert.equal(scene.scrubHistoryTo(4), true);
      assert.equal(scene.historyCursor(), 4);
      scene.stepCtrl(ref.dt_s, new Float64Array([1.0]));
      assert.ok(scene.historyLen() < hlenBefore, "stepping from scrubbed flex past must branch history");

      console.log(
        `[flex-parity] model=${ref.case} dt=${ref.dt_s}s steps=${ref.total_steps} ckpt=${ref.checkpoint_step} ` +
          `wasm_sha256=${wasmSha256} first_diff=none ` +
          `pose_max_err=${poseTracker.maxAbsErr.toExponential(3)}(${poseTracker.worst.channel}[${poseTracker.worst.unit}]<=tol ${poseTracker.worst.tol}) ` +
          `sensor_max_err=${sensorTracker.maxAbsErr.toExponential(3)}(${sensorTracker.worst.channel}[${sensorTracker.worst.unit}]<=tol ${sensorTracker.worst.tol}) ` +
          `flex_pts_max_err=${flexPtsTracker.maxAbsErr.toExponential(3)}(${flexPtsTracker.worst.channel}[${flexPtsTracker.worst.unit}]<=tol ${flexPtsTracker.worst.tol}) ` +
          `flex_pts_exact_bits=${flexPtsTracker.exactBitMatches}/${flexPtsTracker.totalChecks}`,
      );
    } finally {
      cp15?.free();
      scene.free();
    }
  },
);

test(
  "malformed imports, invalid controls, and foreign checkpoints fail closed with canonical refusal codes",
  { skip: !WasmRoboticsScene ? "WasmRoboticsScene not enabled in this feature build" : false },
  () => {
    const rigidXml = fs.readFileSync(path.join(here, "fixtures/rigid_optimus_arm.xml"), "utf8");
    const badZip = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0xff, 0x00]);
    const codes = [];

    const rMjcf = parseRefusal(() => WasmRoboticsScene.fromMjcf("<mujoco><worldbody><body"));
    assert.equal(rMjcf.code, "mjcf-load-failed");
    codes.push(rMjcf.code);

    const rUrdf = parseRefusal(() => WasmRoboticsScene.fromUrdf("<robot><link"));
    assert.equal(rUrdf.code, "urdf-load-failed");
    codes.push(rUrdf.code);

    const rMjz = parseRefusal(() => WasmRoboticsScene.fromMjz(badZip, "corrupt"));
    assert.equal(rMjz.code, "mjz-load-failed");
    codes.push(rMjz.code);

    const s1 = WasmRoboticsScene.fromMjcf(rigidXml);
    const s2 = WasmRoboticsScene.fromMjcf(rigidXml);
    let cp1 = null;
    try {
      const rStepDt = parseRefusal(() => s1.stepCtrl(-0.002, new Float64Array([0.0])));
      assert.equal(rStepDt.code, "step-failed");
      codes.push(rStepDt.code);

      const rPose = parseRefusal(() => s1.setMocapPose("target_mocap", 0, 0, 0, 0, 0, 0, 0));
      assert.equal(rPose.code, "invalid-pose");
      codes.push(rPose.code);

      const rPreset = parseRefusal(() => s1.attachDrivetrainPreset("shoulder_pitch", "does_not_exist"));
      assert.equal(rPreset.code, "drivetrain-attach-failed");
      codes.push(rPreset.code);

      const rGain = parseRefusal(() =>
        s1.setDrivetrainTorqueFeedbackPdCommand(0, 0, 0, 100, 10, 0, -1.0, 0.0),
      );
      assert.equal(rGain.code, "invalid-drivetrain-command");
      codes.push(rGain.code);

      s1.stepCtrl(0.002, new Float64Array([1.5]));
      cp1 = s1.checkpoint();
      const s2QBefore = f64Bits(s2.qpos());
      const rForeign = parseRefusal(() => s2.restore(cp1));
      assert.equal(rForeign.code, "checkpoint-restore-refused");
      assert.equal(s2.steps(), 0n);
      assert.equal(s2.timeS(), 0.0);
      assert.deepEqual(f64Bits(s2.qpos()), s2QBefore);
      codes.push(rForeign.code);
    } finally {
      cp1?.free();
      s1.free();
      s2.free();
    }

    if (WasmFlexRoboticsScene) {
      const flexXml = fs.readFileSync(path.join(here, "fixtures/flex_optimus_sponge.xml"), "utf8");
      const rfMjcf = parseRefusal(() => WasmFlexRoboticsScene.fromMjcf("<mujoco><worldbody><flexcomp"));
      assert.equal(rfMjcf.code, "mjcf-flex-load-failed");
      codes.push(rfMjcf.code);

      const rfMjz = parseRefusal(() => WasmFlexRoboticsScene.fromMjz(badZip, "corrupt"));
      assert.equal(rfMjz.code, "mjz-flex-load-failed");
      codes.push(rfMjz.code);

      const f1 = WasmFlexRoboticsScene.fromMjcf(flexXml);
      const f2 = WasmFlexRoboticsScene.fromMjcf(flexXml);
      let fcp1 = null;
      try {
        const rfStep = parseRefusal(() => f1.stepCtrl(-0.002, new Float64Array([0.0])));
        assert.equal(rfStep.code, "flex-step-failed");
        codes.push(rfStep.code);

        const rfPose = parseRefusal(() => f1.setMocapPose("guide_mocap", 0, 0, 0, 0, 0, 0, 0));
        assert.equal(rfPose.code, "invalid-pose");

        f1.stepCtrl(0.002, new Float64Array([0.5]));
        fcp1 = f1.checkpoint();
        const f2QBefore = f64Bits(f2.qpos());
        const rfForeign = parseRefusal(() => f2.restore(fcp1));
        assert.equal(rfForeign.code, "checkpoint-restore-refused");
        assert.equal(f2.steps(), 0n);
        assert.equal(f2.timeS(), 0.0);
        assert.deepEqual(f64Bits(f2.qpos()), f2QBefore);
      } finally {
        fcp1?.free();
        f1.free();
        f2.free();
      }
    }

    console.log(`[refusals] wasm_sha256=${wasmSha256} verified_codes=${codes.join(",")}`);
  },
);
