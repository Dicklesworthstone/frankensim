// The aircraft the page draws is the one the engine flies: its wings, elevator, propellers and skids lie where the
// engine has its vortices, thrust and ground force, and its controls turn the way the engine's do. The scene builds
// the same airframe; here it is built without a picture.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { ARROW } from "../src/air/airProtocol.ts";
import { applyPose } from "../src/airframe/applyPose.ts";
import { MACHINES, skidsOnTruckM } from "../src/airframe/machines.ts";
import { buildWrightFlyerAirframe, type FlyerAirframe } from "../src/airframe/parametricAirframe.ts";
import { computePose } from "../src/airframe/pose.ts";
import { type Design, DESIGN_1903, DESIGN_1905, designValues } from "../src/design.ts";
import { modelOrigin, outlineOf, parkedModel, viewFromSnapshot } from "../src/flightView.ts";
import { decodeSnapshot, type FlightSnapshot, SCENARIO, SNAPSHOT_F64S, STEP_S } from "../src/kernel/protocol.ts";
import { browserEngine, skipBrowser } from "./flyerTestEngine.ts";

const DESIGNS: readonly Design[] = [
  DESIGN_1903,
  { ...DESIGN_1903, cgForwardM: 0.1, elevatorAreaM2: 6.5, wingDroopM: 0.5 },
  DESIGN_1905,
  { ...DESIGN_1905, cgForwardM: -0.1, elevatorAreaM2: 5, wingDroopM: 0.2 },
];
const named = (d: Design): string => `${d.year}, weight ${d.cgForwardM} m forward, tips ${d.wingDroopM.toFixed(2)} m down`;

/** Every drawn point of a part, in the axes of `airframe.group`'s parent. */
function points(part: THREE.Object3D): THREE.Vector3[] {
  const all: THREE.Vector3[] = [];
  part.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (let i = 0; i < mesh.geometry.getAttribute("position").count; i += 1) {
      // With its morph targets: the warped wing, not the flat one.
      all.push(mesh.getVertexPosition(i, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld));
    }
  });
  return all;
}

/** The skid runners: the only tubes that hang on the airframe itself. */
const runners = ({ group }: FlyerAirframe): THREE.Mesh[] =>
  group.children.filter((c): c is THREE.Mesh => (c as THREE.Mesh).isMesh && (c as THREE.Mesh).geometry.type === "TubeGeometry");

const nearest = (all: readonly THREE.Vector3[], p: THREE.Vector3): number => Math.sqrt(all.reduce((best, q) => Math.min(best, q.distanceToSquared(p)), Infinity));

/** The triangles of a drawn part, warped and placed like its points. */
function faces(part: THREE.Object3D): THREE.Triangle[] {
  const all: THREE.Triangle[] = [];
  part.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!mesh.isMesh) return;
    const index = mesh.geometry.getIndex();
    const corner = (i: number): THREE.Vector3 => mesh.getVertexPosition(index ? index.getX(i) : i, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld);
    const count = index ? index.count : mesh.geometry.getAttribute("position").count;
    for (let i = 0; i + 2 < count; i += 3) all.push(new THREE.Triangle(corner(i), corner(i + 1), corner(i + 2)));
  });
  return all;
}

/** How far a point is from the nearest place on a drawn surface. A flat panel has corners only at its ends. */
function offSurface(all: readonly THREE.Triangle[], p: THREE.Vector3): number {
  const at = new THREE.Vector3();
  return Math.sqrt(all.reduce((best, face) => Math.min(best, face.closestPointToPoint(p, at).distanceToSquared(p)), Infinity));
}

function standing(design: Design, place: { position: readonly [number, number, number]; orientation: readonly [number, number, number, number] }): FlyerAirframe {
  const airframe = buildWrightFlyerAirframe(design);
  airframe.group.position.set(...place.position);
  airframe.group.quaternion.set(...place.orientation);
  airframe.group.updateMatrixWorld(true);
  return airframe;
}

test("the outline that touches the sand is the drawn aircraft's", () => {
  for (const design of DESIGNS) {
    const airframe = buildWrightFlyerAirframe(design);
    airframe.group.updateMatrixWorld(true);
    const drawn = points(airframe.group);
    const [forward, , down] = modelOrigin(design);
    for (const [part, corners] of Object.entries(outlineOf(design))) {
      for (const [f, r, d] of corners) {
        // Body axes, forward, right and down, are the model's z, -x and -y.
        const missM = nearest(drawn, new THREE.Vector3(-r, down - d, f - forward));
        assert.ok(missM < 0.12, `${named(design)}: the ${part} ends ${missM.toFixed(3)} m from what is drawn`);
      }
    }
  }
});

test("on its truck the drawn aircraft stands level, about 8 inches above the sand", () => {
  for (const design of DESIGNS) {
    const machine = MACHINES[design.year];
    const airframe = standing(design, parkedModel([0, 0, 0], design));
    const pair = runners(airframe);
    assert.equal(pair.length, 2);
    for (const runner of pair) {
      const sole = Math.min(...points(runner).map((p) => p.y));
      assert.ok(Math.abs(sole - skidsOnTruckM(machine)) < 0.01, `${named(design)}: a runner ${sole.toFixed(3)} m up, on a truck that holds it at ${skidsOnTruckM(machine).toFixed(3)} m`);
    }
  }
});

test("the drawn aircraft lies where the engine flies it", { skip: skipBrowser }, async () => {
  const engine = await browserEngine();
  for (const design of DESIGNS) {
    const machine = MACHINES[design.year];
    const sim = engine.FlyerDynamicAircraft.with_design(SCENARIO.kittyHawkDec17, 10, designValues(design));
    const words = new Float64Array(SNAPSHOT_F64S);
    sim.snapshot_into(words);
    const record = new Float64Array(sim.air_len);
    sim.air_into(record);
    sim.free();

    // The first frame does not move the aircraft that was parked there.
    const view = viewFromSnapshot(decodeSnapshot(words), [0, 0, 0], design);
    const waiting = parkedModel([0, 0, 0], design);
    for (const k of [0, 1, 2]) assert.ok(Math.abs(view.position[k]! - waiting.position[k]!) < 1e-3, `${named(design)}: ${view.position} against ${waiting.position}`);
    for (const k of [0, 1, 2, 3]) assert.ok(Math.abs(view.orientation[k]! - waiting.orientation[k]!) < 1e-6, `${view.orientation} against ${waiting.orientation}`);

    const airframe = standing(design, view);
    const scene = (n: number, e: number, d: number): THREE.Vector3 => new THREE.Vector3(n, -d, e);
    const air = new engine.FlyerAirView(SCENARIO.kittyHawkDec17, designValues(design));
    air.show(record);

    // Every vortex bound to a surface lies in a drawn one, and they reach its tips.
    const surfaces = [airframe.upperWing, airframe.lowerWing, airframe.canardGroup, airframe.rudderGroup];
    const drawn = surfaces.map(faces);
    const lines = air.vortex_lines(1);
    let farthest = 0;
    let bound = 0;
    for (let i = 0; i < lines.length; i += 8) {
      if (lines[i] !== 0) continue;
      bound += 1;
      const [a, b] = [scene(lines[i + 1]!, lines[i + 2]!, lines[i + 3]!), scene(lines[i + 4]!, lines[i + 5]!, lines[i + 6]!)];
      for (const end of [a, b]) {
        const missM = Math.min(...drawn.map((d) => offSurface(d, end)));
        assert.ok(missM < 0.15, `${named(design)}: a vortex at ${end.toArray().map((x) => x.toFixed(2))} is ${missM.toFixed(3)} m from every drawn surface`);
        farthest = Math.max(farthest, Math.abs(end.z));
      }
    }
    assert.ok(bound > 20, `${bound} vortices`);
    assert.ok(Math.abs(farthest - machine.spanM / 2) < 0.1, `${named(design)}: the vortices end ${farthest.toFixed(2)} m out, the drawn wing ${(machine.spanM / 2).toFixed(2)} m`);

    const forces = air.forces();
    const hubs = [airframe.leftPropBlades, airframe.rightPropBlades].map((p) => p.getWorldPosition(new THREE.Vector3()));
    let thrusts = 0;
    for (let i = 0; i < forces.length; i += 7) {
      const place = scene(forces[i + 1]!, forces[i + 2]!, forces[i + 3]!);
      if (forces[i] === ARROW.thrust) {
        thrusts += 1;
        const missM = nearest(hubs, place);
        assert.ok(missM < 0.02, `${named(design)}: thrust acts ${missM.toFixed(3)} m from the drawn hub`);
      } else if (forces[i] === ARROW.ground) {
        const soleM = Math.min(...runners(airframe).flatMap(points).map((p) => p.y));
        assert.ok(Math.abs(place.y - soleM) < 0.01, `${named(design)}: the sand pushes ${place.y.toFixed(3)} m up, the drawn soles are ${soleM.toFixed(3)} m up`);
      }
    }
    assert.equal(thrusts, 2);
    air.free();
  }
});

test("the drawn controls turn the way the engine's do", { skip: skipBrowser }, async () => {
  const engine = await browserEngine();
  for (const design of [DESIGN_1903, DESIGN_1905]) {
    const flown = (canardRad: number, warpRad: number): FlightSnapshot => {
      const sim = engine.FlyerDynamicAircraft.with_design(SCENARIO.airborneTrim, 0, designValues(design));
      for (let i = 0; i < Math.round(0.4 / STEP_S); i += 1) {
        sim.set_controls(canardRad, warpRad, 1, 0, 0, 0);
        sim.advance(STEP_S, 1);
      }
      const words = new Float64Array(SNAPSHOT_F64S);
      sim.snapshot_into(words);
      sim.free();
      return decodeSnapshot(words);
    };
    const [still, pulled, warped] = [flown(0, 0), flown(0.05, 0), flown(0, 0.1)];
    assert.ok(pulled.eulerRad[1] > still.eulerRad[1], "a positive elevator raises the nose");
    assert.ok(warped.eulerRad[0] > still.eulerRad[0], "a positive warp lowers the right wing");

    const airframe = buildWrightFlyerAirframe(design);
    const DEG = 180 / Math.PI;
    const pose = (canardRad: number, warpRad: number): void => {
      applyPose(airframe, computePose({ canardDeg: canardRad * DEG, warpDeg: warpRad * DEG, rudderDeg: 0, coupled: true, propAngleRad: 0 }));
      airframe.group.updateMatrixWorld(true);
    };
    /** How much higher the front of a drawn part is than its back, over its depth. */
    const slope = (all: THREE.Vector3[]): number => {
      const front = all.reduce((a, b) => (b.z > a.z ? b : a));
      const back = all.reduce((a, b) => (b.z < a.z ? b : a));
      return (front.y - back.y) / (front.z - back.z);
    };
    const tip = (side: number): THREE.Vector3[] => points(airframe.lowerWing).filter((p) => side * p.x > 0.97 * (MACHINES[design.year].spanM / 2));
    pose(0, 0);
    const level = { left: slope(tip(1)), right: slope(tip(-1)) };
    // The elevator has two planes, one over the other: follow the points of their front and back edges as they turn.
    const elevator = points(airframe.canardGroup);
    const [backZ, frontZ] = [Math.min(...elevator.map((p) => p.z)), Math.max(...elevator.map((p) => p.z))];
    const height = (all: THREE.Vector3[], edgeZ: number): number => {
      const edge = all.filter((_, i) => Math.abs(elevator[i]!.z - edgeZ) < 0.005);
      return edge.reduce((sum, p) => sum + p.y, 0) / edge.length;
    };
    const raised = (all: THREE.Vector3[]): number => height(all, frontZ) - height(all, backZ);
    pose(0.2, 0.1);
    const turned = (raised(points(airframe.canardGroup)) - raised(elevator)) / (frontZ - backZ);
    assert.ok(Math.abs(turned - Math.sin(0.2)) < 0.01, `${design.year}: the elevator's front edge rises by ${turned.toFixed(3)} of its depth`);
    // The pilot's left is +x: that wing gets more lift, and the right one goes down.
    const [left, right] = [slope(tip(1)) - level.left, slope(tip(-1)) - level.right];
    assert.ok(Math.abs(left - 0.1) < 0.01 && Math.abs(right + 0.1) < 0.01, `${design.year}: the tips twist by ${left} and ${right}`);
  }
});

test("the aircraft is drawn in few pieces, so a phone keeps up", () => {
  for (const design of [DESIGN_1903, DESIGN_1905]) {
    let pieces = 0;
    buildWrightFlyerAirframe(design).group.traverse((part) => {
      if ((part as THREE.Mesh).isMesh) pieces += 1;
    });
    // One per material in each part that moves by itself. Drawn bar by bar there are about 350.
    assert.ok(pieces <= 40, `${named(design)}: ${pieces} pieces`);
  }
});
