/**
 * Two cameras (chapter 07, sixth figure): the morning's kitchen watched by cameras on stands, and how much of the
 * cooks' hands at work they see. Footage is what the twin learns a kitchen from, how long each step takes and what
 * goes into each pan; a hand no camera sees is a step it cannot time. Every 15 s of the morning the twin casts rays
 * from each lens to three points on each hand at work, against the cooks' bodies (capsules round their bones) and
 * the kitchen's solid pieces (boxes: the combis round their cavities, a door as it stands, the range, the table, the
 * carriers as they stack up, a pot on a burner), as sim/cameraCover.ts does the geometry.
 *
 * On the stage, a ring round each hand at work counts the cameras that see it, and a line runs from each camera to
 * each hand in its frame: in the camera's colour when clear, red and cut short where something stands in the way.
 * Under it, the two cameras' pictures, and the whole morning: every hand's stretches at work, seen by both cameras,
 * by one or by neither, and by station.
 */
import * as THREE from "three";
import { BOX, CAP, HAND_PTS, PART, STATIONS, TAG_N, blockAt, coverOf, fixError, handSeen, inFrame, type Cam, type Cover, type Fixed, type Moment, type Share } from "../sim/cameraCover";
import { DOOR, SLOTS, clockOf, planMorning, type MorningSettings } from "../sim/cateringMorning";
import { bindCanvasResize, clipFitter, createScrollSafeOrbit, createStudioRenderer, observeInView, shaderGate } from "./kit";
import { CARRIER, CARRIER_COLS, CARRIER_HIGH, CARRIER_X0, END_HOLD_S, GRATE_Y, HPAN, LINE_Z, MORNING_PIECES, MorningKitchen, OVEN, OVEN_X0, PER_CARRIER, POT, RANGE, ROLL_MIN, SEC_PER_MIN, TABLE, TABLE_Z, burnerAt, ovenX0, rangeX0, tableX, type CookSpec } from "./morningKitchen";
import type { Piece } from "./models/all";
import { combiCavity } from "./models/ovens";
import { studioEnvironment, studioLights } from "./models/stage";
import { CCTV_FOV, SPREAD, cameraOnStand } from "./tripLab";
import { backdrop, tilePlane } from "./weekLab";

/** The kitchen's pieces, for main.ts to build ahead. */
export const CAMERAS_PIECES: readonly Piece[] = MORNING_PIECES;

/** The morning's three cooks, as in the figures above, and what tells them apart on the stage. */
const COOKS: CookSpec[] = [
  { cohort: "p50", seed: 41, apron: 0x26344d },
  { cohort: "p95", seed: 57, apron: 0x3b3d43 },
  { cohort: "p05", seed: 63, apron: 0x45563f },
];
const APRON = ["navy", "grey", "green"] as const;
/** A morning on the written menu: 400 meals, three cooks, the braise and the sauté on the range for hours, with the
 * cooks' backs to the front of the kitchen, and the chopping and packing at the table facing it. */
const SETTINGS: MorningSettings = { meals: 400, cooks: 3, menu: 0, ahead: false };
const HANDS = COOKS.length * 2;

/** Loop seconds between the moments the twin looks at: 15 s of the morning. */
const DT = 0.05;
const MOMENT_MIN = DT / SEC_PER_MIN;

/** The cameras: 4K, 3,840 pixels across a 16:9 picture CCTV_FOV high, like the trip figure's. */
const PX = 3840;
const ASPECT = 16 / 9;
const TAN_H = Math.tan(THREE.MathUtils.degToRad(CCTV_FOV / 2)) * ASPECT;
/** How wide the view is, degrees. */
const HFOV = THREE.MathUtils.radToDeg(2 * Math.atan(TAN_H));
/** A pixel at the middle of the picture, radians. */
const SIGMA = TAN_H / (PX / 2);
/** Seconds between frames on the screens (each screen draws at half that rate). */
const SCREEN_S = 1 / 16;
/** How far a combi's door swings open (its hook's full swing), radians. */
const DOOR_OPEN = 2.356;
/** Playback skips stretches of the morning with no hands at work longer than this, minutes, keeping this much either
 * side of the work; a cut fades out and back in over these seconds. */
const CUT_GAP_MIN = 8;
const CUT_PAD_MIN = 1.5;
const CUT_OUT_S = 0.35;
const CUT_IN_S = 0.45;
/** How far in front of a hand's point the drawn surface may be and the point still count as seen, metres: the
 * hand's own flesh and cuff round the bones the points are on. */
const CHECK_TOL = 0.06;

const CAM_COLOR = ["#38bdf8", "#e879f9"] as const;
const SEEN_COLOR = { both: "#4ade80", one: "#fbbf24", none: "#ef4444" } as const;
const STATION_NAME = ["at the combis", "at the range", "at the table"] as const;

const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
/** A camera's place: its stand's foot, and what it looks at. */
interface Spot {
  key: string;
  name: string;
  stand: THREE.Vector3;
  look: THREE.Vector3;
}
/** The first camera: where the trip figure's stands, out past the front left corner of the table. */
const FIRST: Spot = { key: "front-left", name: "at the front left", stand: V(-3.3, 0, 2.55), look: V(-0.4, 0.45, -0.2) };
/**
 * Where the second can stand, each clear of where the cooks walk and wait and of the carriers' way out of the door:
 * a metre along from the first; the front right corner, past the carriers; the left end of the aisle, looking along
 * it past the combis; and the floor where the line ends, past the range, looking along the burners.
 */
const SPOTS: readonly Spot[] = [
  { key: "beside", name: "beside the first", stand: V(-2.3, 0, 2.6), look: V(-0.4, 0.45, -0.2) },
  { key: "front-right", name: "at the front right", stand: V(1.8, 0, 2.55), look: V(-1.1, 0.45, -0.2) },
  { key: "left-end", name: "at the left end of the aisle", stand: V(-3.55, 0, 0.05), look: V(-0.5, 0.75, 0.1) },
  { key: "line-end", name: "at the end of the line", stand: V(1.6, 0, -1.2), look: V(-0.3, 0.95, -0.4) },
];
const HEIGHT = { min: 1.8, max: 3, def: 2.6 };

/** The bones the cooks' solids are drawn round, in this order. */
const BONES = [
  "pelvis", "spine_02", "neck", "head", "upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R", "hand_L", "hand_R",
  "middle_01_L", "middle_01_R", "middle_02_L", "middle_02_R", "middle_03_L", "middle_03_R",
  "thigh_L", "thigh_R", "shin_L", "shin_R", "foot_L", "foot_R",
] as const;
/** Capsules to a cook, and the most moving boxes at a moment: two doors, three carrier stacks, three hotel pans' four
 * walls, six pots. */
const CAPS_PER_COOK = 13;
const MAX_DYN = 2 + 3 + 12 + 6;
/**
 * The solids' sizes, fitted to the cooks' meshes (the jacket, apron, cap and skin over their bones): radii in metres
 * for a cook 1.715 m tall, scaled with height; the torso's from the cook's chest depth. The torso's and the head's
 * axes stand forward of the spine and the neck, where the chest and the face are.
 */
const FIT = { torsoW: 0.02, torsoTop: 0.1, torsoDrop: 0.6, torsoF: 0.3, torsoR: 0.55, headF: 0.035, headUp: 0.1, headR: 0.095, upper: 0.052, fore: 0.042, hand: 0.035, thigh: 0.1, shin: 0.07 };
/** A hotel pan's walls, metres thick. */
const PAN_WALL = 0.012;

/** A box's floats into `b` at slot i: axis-aligned, from its extents. */
function aabbInto(b: Float32Array, i: number, x0: number, x1: number, y0: number, y1: number, z0: number, z1: number): void {
  const k = i * BOX;
  b[k] = (x0 + x1) / 2;
  b[k + 1] = (y0 + y1) / 2;
  b[k + 2] = (z0 + z1) / 2;
  b.set([1, 0, 0, 0, 1, 0, 0, 0, 1], k + 3);
  b[k + 12] = (x1 - x0) / 2;
  b[k + 13] = (y1 - y0) / 2;
  b[k + 14] = (z1 - z0) / 2;
}

/** A box's floats for a local box carried by matrix m (rotation and translation, any scale). */
function obbOf(box: THREE.Box3, m: THREE.Matrix4): Float32Array {
  const out = new Float32Array(BOX);
  const c = box.getCenter(new THREE.Vector3()).applyMatrix4(m);
  const h = box.getSize(new THREE.Vector3()).multiplyScalar(0.5);
  const e = m.elements;
  out[0] = c.x;
  out[1] = c.y;
  out[2] = c.z;
  for (let a = 0; a < 3; a++) {
    const x = e[a * 4]!;
    const y = e[a * 4 + 1]!;
    const z = e[a * 4 + 2]!;
    const l = Math.hypot(x, y, z) || 1;
    out[3 + a * 3] = x / l;
    out[4 + a * 3] = y / l;
    out[5 + a * 3] = z / l;
    out[12 + a] = h.getComponent(a) * l;
  }
  return out;
}

/** "1 h 05" or "40 min" or "45 s". */
const span = (min: number) => {
  if (min < 1) return `${Math.round(min * 60)} s`;
  const r = Math.round(min);
  return r >= 60 ? `${Math.floor(r / 60)} h${r % 60 ? ` ${String(r % 60).padStart(2, "0")}` : ""}` : `${r} min`;
};
/** "1 min 45", for the longest gap. */
const gapText = (min: number) => {
  const s = Math.round(min * 60);
  if (s < 60) return `${s} s`;
  return `${Math.floor(s / 60)} min${s % 60 ? ` ${String(s % 60).padStart(2, "0")}` : ""}`;
};
const pctOf = (n: number, of: number) => (of > 0 ? Math.round((100 * n) / of) : 0);

export function mountCamerasLab(root: HTMLElement): void {
  const mountT0 = performance.now();
  const stageEl = root.querySelector<HTMLElement>("[data-cv-stage]");
  const canvas = root.querySelector<HTMLCanvasElement>("[data-cv-canvas]");
  const camCanvas = [0, 1].map((i) => root.querySelector<HTMLCanvasElement>(`[data-cv-cam="${i}"]`));
  const monsEl = root.querySelector<HTMLElement>(".cv-mons");
  const chartEl = root.querySelector<HTMLElement>(".cv-chart-wrap");
  if (!stageEl || !canvas || !camCanvas[0] || !camCanvas[1] || !monsEl) return;
  const maybeRenderer = createStudioRenderer(canvas, false);
  if (!maybeRenderer) return;
  const renderer = maybeRenderer;
  renderer.toneMappingExposure = 1.0;
  const rScreen = camCanvas.map((c) => createStudioRenderer(c!, false));
  if (!rScreen[0] || !rScreen[1]) return;
  const screens = rScreen as THREE.WebGLRenderer[];
  // A camera's picture, not a photograph: one pixel to a pixel of the page.
  for (const r of screens) {
    r.setPixelRatio(1);
    r.toneMappingExposure = 1.0;
  }
  const phone = window.matchMedia("(max-width: 720px)").matches;

  /* The scene: the morning's kitchen, lit as in the figures above. */
  const env = studioEnvironment(renderer);
  const scene = new THREE.Scene();
  scene.background = backdrop();
  scene.fog = new THREE.Fog(0x151510, 8, 16);
  scene.environment = env;
  scene.environmentIntensity = 0.6;
  const lights = studioLights(scene, new THREE.Vector3(-0.4, 0.9, 0.1), 5.2, phone ? 1024 : 2048);
  lights.key.position.set(-1.4, 6.4, 4.6);
  lights.key.intensity = 1.9;
  lights.key.shadow.normalBias = 0.02;
  lights.rim.position.set(3.4, 3.2, -3.0);
  lights.rim.intensity = 0.75;
  lights.hemi.intensity = 0.5;
  const floor = tilePlane(16, 10);
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(0.2, 0, 0.6);
  scene.add(floor);
  const kitchen = new MorningKitchen(COOKS);
  kitchen.rollOut = true;
  scene.add(kitchen.group);

  /* The morning, planned once. */
  const plan = planMorning(SETTINGS);
  let lastWork = 0;
  for (const j of plan.jobs) lastWork = Math.max(lastWork, j.t1);
  const endMin = Math.max(DOOR + 6, lastWork + 6, plan.finished ? plan.depart + ROLL_MIN + 2 : 0);
  const loopS = kitchen.plan(plan, plan.settings.cooks, endMin, endMin * SEC_PER_MIN + END_HOLD_S);
  /** The moments the twin looks at: the morning, every DT loop seconds. */
  const N = Math.floor((endMin * SEC_PER_MIN) / DT);
  /** The clock: loop seconds, and minutes of the morning. */
  let loopT = 0;
  let tMin = 0;
  /** When each hot pan goes into a carrier, as the kitchen stacks them. */
  const hotPans: number[] = [];
  for (const b of plan.batches) if (b.slot < SLOTS.length) for (let p = 0; p < b.pans; p++) hotPans.push(b.packed);
  hotPans.sort((a, b) => a - b);

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The solids.                                                                                                 */
  /* ---------------------------------------------------------------------------------------------------------- */

  kitchen.group.updateMatrixWorld(true);
  /** The pieces that never move, as boxes in the kitchen's frame (the line's fronts at LINE_Z, the table's at TABLE_Z). */
  const fixed: Fixed = (() => {
    const list: number[][] = [];
    const add = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number) => {
      const b = new Float32Array(BOX);
      aabbInto(b, 0, x0, x1, y0, y1, z0, z1);
      list.push([...b]);
    };
    // Each combi as the shell round its cavity: open at the front where the door is, so a hand reaching in can be
    // seen through the doorway when the door stands open.
    const cav = combiCavity(OVEN.id, OVEN);
    for (let o = 0; o < OVEN_X0.length; o++) {
      const x = ovenX0(o);
      const zb = LINE_Z - OVEN.d;
      if (!cav) {
        add(x, x + OVEN.w, 0, OVEN.h, zb, LINE_Z);
        continue;
      }
      const c = cav.box;
      add(x, x + c.x0, 0, OVEN.h, zb, LINE_Z);
      add(x + c.x1, x + OVEN.w, 0, OVEN.h, zb, LINE_Z);
      add(x + c.x0, x + c.x1, 0, c.y0, zb, LINE_Z);
      add(x + c.x0, x + c.x1, c.y1, OVEN.h, zb, LINE_Z);
      add(x + c.x0, x + c.x1, c.y0, c.y1, zb, LINE_Z + c.z0);
    }
    // The range: its body to the grates, the flue riser behind them, and the high shelf on top.
    const rx = rangeX0(0);
    const rb = LINE_Z - RANGE.d;
    add(rx, rx + RANGE.w, 0, GRATE_Y, rb, LINE_Z);
    add(rx, rx + RANGE.w, GRATE_Y, RANGE.h - 0.038, rb, rb + 0.1);
    add(rx, rx + RANGE.w, RANGE.h - 0.038, RANGE.h, rb, rb + 0.27);
    // The table: its top down to its edge's 40 mm turn-down, the marine lip 24 mm proud of it all round, 30 mm wide;
    // the undershelf, and six legs.
    const tx = TABLE.x0;
    const tz = TABLE_Z;
    const tw = tx + TABLE.w;
    const td = tz + TABLE.d;
    const Y = TABLE.h;
    add(tx, tw, Y - 0.04, Y, tz, td);
    add(tx, tw, Y, Y + 0.024, tz, tz + 0.03);
    add(tx, tw, Y, Y + 0.024, td - 0.03, td);
    add(tx, tx + 0.03, Y, Y + 0.024, tz + 0.03, td - 0.03);
    add(tw - 0.03, tw, Y, Y + 0.024, tz + 0.03, td - 0.03);
    add(tx + 0.024, tw - 0.024, 0.222, 0.254, tz + 0.028, td - 0.028);
    for (const lx of [tx + 0.055, tx + TABLE.w / 2, tw - 0.055]) for (const lz of [tz + 0.06, td - 0.06]) add(lx - 0.021, lx + 0.021, 0, Y - 0.04, lz - 0.021, lz + 0.021);
    return { boxes: new Float32Array(list.flat()), n: list.length };
  })();

  /** Each combi's door as a box, shut and standing open, from the door's own pieces. */
  const doors = (() => {
    const joints: THREE.Object3D[] = [];
    kitchen.group.traverse((o) => {
      if (o.name === "cavity_door") joints.push(o);
    });
    const xOf = (o: THREE.Object3D) => o.getWorldPosition(new THREE.Vector3()).x;
    joints.sort((a, b) => xOf(a) - xOf(b));
    return joints.map((j) => {
      const inv = j.matrixWorld.clone().invert();
      const box = new THREE.Box3();
      const bb = new THREE.Box3();
      const rel = new THREE.Matrix4();
      j.traverse((o) => {
        const mesh = o as THREE.Mesh;
        if (!mesh.isMesh || !mesh.geometry) return;
        if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
        rel.multiplyMatrices(inv, mesh.matrixWorld);
        box.union(bb.copy(mesh.geometry.boundingBox!).applyMatrix4(rel));
      });
      const rest = (j.userData.rest as THREE.Quaternion | undefined) ?? new THREE.Quaternion();
      const at = (phi: number) =>
        new THREE.Matrix4().multiplyMatrices(j.parent!.matrixWorld, new THREE.Matrix4().compose(j.position, rest.clone().multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), phi)), j.scale));
      return { shut: obbOf(box, at(0)), open: obbOf(box, at(-DOOR_OPEN)) };
    });
  })();

  const boneObjs = kitchen.cooks.map((k) => BONES.map((n) => k.st.bone(n)));
  const rootBones = kitchen.cooks.map((k) => k.st.bone("root"));
  const P = BONES.map(() => new THREE.Vector3());
  const va = new THREE.Vector3();
  const vb = new THREE.Vector3();
  const lat = new THREE.Vector3();
  const fwd = new THREE.Vector3();
  const up = new THREE.Vector3();
  const newMoment = (): Moment => ({
    caps: new Float32Array(COOKS.length * CAPS_PER_COOK * CAP),
    nCap: 0,
    boxes: new Float32Array(MAX_DYN * BOX),
    nBox: 0,
    hands: new Float32Array(HANDS * HAND_PTS * 3),
    at: new Int8Array(HANDS).fill(-1),
  });
  /** The station a cook stands at, from where they stand: across the aisle at the table, else the combis or the range. */
  const stationAt = (x: number, z: number) => (z > (LINE_Z + TABLE_Z) / 2 ? 2 : x < rangeX0(0) - 0.05 ? 0 : 1);

  /** Moment m from the cooks as they stand now, at minute t of the morning; `working[i]`: cook i is at work, at the
   * station they stand at. */
  function capture(m: Moment, t: number, working: readonly boolean[]): void {
    m.nCap = 0;
    m.nBox = 0;
    const cap = (a: THREE.Vector3, b: THREE.Vector3, r: number, tag: number) => {
      const k = m.nCap++ * CAP;
      const c = m.caps;
      c[k] = a.x;
      c[k + 1] = a.y;
      c[k + 2] = a.z;
      c[k + 3] = b.x;
      c[k + 4] = b.y;
      c[k + 5] = b.z;
      c[k + 6] = r;
      c[k + 7] = tag;
    };
    const point = (k: number, j: number, p: THREE.Vector3) => {
      const q = (k * HAND_PTS + j) * 3;
      m.hands[q] = p.x;
      m.hands[q + 1] = p.y;
      m.hands[q + 2] = p.z;
    };
    kitchen.cooks.forEach((rig, i) => {
      if (!rig.st.group.visible) {
        m.at[2 * i] = m.at[2 * i + 1] = -1;
        return;
      }
      rootBones[i]!.updateWorldMatrix(true, true);
      const bones = boneObjs[i]!;
      for (let b = 0; b < BONES.length; b++) P[b]!.setFromMatrixPosition(bones[b]!.matrixWorld);
      const [pelvis, , neck, head, uaL, uaR, faL, faR, hL, hR, k1L, k1R, k2L, k2R, k3L, k3R, thL, thR, shL, shR, ftL, ftR] = P as [THREE.Vector3, ...THREE.Vector3[]] & THREE.Vector3[];
      const tag = i * TAG_N;
      const d = rig.st.dims;
      const s = d.standing_height_m / 1.715;
      // The rig's bones all bind unrotated, the body facing +z with its left at +x: a bone's z column is its forward.
      fwd.setFromMatrixColumn(bones[1]!.matrixWorld, 2).normalize();
      lat.setFromMatrixColumn(bones[0]!.matrixWorld, 0).normalize();
      // The torso in two halves, hips to shoulders, as wide as the shoulders and as deep as the chest.
      // The halves side by side, near enough that together they are as wide as the chest; each one's top end below
      // the shoulder, so its round top is the shoulder's.
      const tF = FIT.torsoF * d.chest_depth_m;
      const tR = FIT.torsoR * d.chest_depth_m;
      up.subVectors(neck!, pelvis).normalize();
      cap(va.copy(pelvis).addScaledVector(lat, FIT.torsoW * s).addScaledVector(fwd, tF), vb.lerpVectors(neck!, uaL!, FIT.torsoTop).addScaledVector(fwd, tF).addScaledVector(up, -FIT.torsoDrop * tR), tR, tag + PART.torsoL);
      cap(va.copy(pelvis).addScaledVector(lat, -FIT.torsoW * s).addScaledVector(fwd, tF), vb.lerpVectors(neck!, uaR!, FIT.torsoTop).addScaledVector(fwd, tF).addScaledVector(up, -FIT.torsoDrop * tR), tR, tag + PART.torsoR);
      // The neck and head, with the cap on it, forward to the face.
      fwd.setFromMatrixColumn(bones[3]!.matrixWorld, 2).normalize();
      up.subVectors(head!, neck!).normalize();
      cap(va.copy(neck!).addScaledVector(fwd, FIT.headF * s), vb.copy(head!).addScaledVector(up, FIT.headUp * s).addScaledVector(fwd, FIT.headF * s), FIT.headR * s, tag + PART.head);
      cap(uaL!, faL!, FIT.upper * s, tag + PART.upperL);
      cap(uaR!, faR!, FIT.upper * s, tag + PART.upperR);
      cap(faL!, hL!, FIT.fore * s, tag + PART.foreL);
      cap(faR!, hR!, FIT.fore * s, tag + PART.foreR);
      // Each hand from the wrist to the middle finger's middle joint, wherever the fingers curl.
      cap(hL!, k2L!, FIT.hand * s, tag + PART.handL);
      cap(hR!, k2R!, FIT.hand * s, tag + PART.handR);
      cap(thL!, shL!, FIT.thigh * s, tag + PART.thighL);
      cap(thR!, shR!, FIT.thigh * s, tag + PART.thighR);
      cap(shL!, ftL!, FIT.shin * s, tag + PART.shinL);
      cap(shR!, ftR!, FIT.shin * s, tag + PART.shinR);
      // The hands: the wrist, the middle of the palm (halfway to the knuckles) and the middle finger's last joint.
      point(2 * i, 0, hL!);
      point(2 * i, 1, va.lerpVectors(hL!, k1L!, 0.5));
      point(2 * i, 2, k3L!);
      point(2 * i + 1, 0, hR!);
      point(2 * i + 1, 1, va.lerpVectors(hR!, k1R!, 0.5));
      point(2 * i + 1, 2, k3R!);
      const st = working[i] ? stationAt(pelvis.x, pelvis.z) : -1;
      m.at[2 * i] = m.at[2 * i + 1] = st;
    });
    // The combis' doors: open while a cook loads or unloads (kitchen.show swings them over a quarter second).
    for (let o = 0; o < doors.length; o++) {
      const l = plan.loads.find((x) => x.oven === o && x.t0 <= t && x.t3 > t);
      const open = !!l && (t < l.t1 || t >= l.tu);
      m.boxes.set(open ? doors[o]!.open : doors[o]!.shut, m.nBox++ * BOX);
    }
    // The carriers as they stack up: full ones, and the one being loaded. (After the van leaves they roll out of the
    // door, and nobody is at work.)
    let packed = 0;
    while (packed < hotPans.length && hotPans[packed]! <= t) packed++;
    const full = Math.min(CARRIER_COLS * CARRIER_HIGH, Math.floor(packed / PER_CARRIER));
    const filled = full + (full < CARRIER_COLS * CARRIER_HIGH && packed - full * PER_CARRIER > 0 ? 1 : 0);
    for (let c = 0; c < CARRIER_COLS; c++) {
      const n = Math.max(0, Math.min(CARRIER_HIGH, filled - c * CARRIER_HIGH));
      if (!n) continue;
      const x0 = CARRIER_X0 + c * (CARRIER.w + 0.03);
      aabbInto(m.boxes, m.nBox++, x0, x0 + CARRIER.w, 0, n * (CARRIER.h + 0.002), TABLE_Z, TABLE_Z + CARRIER.d);
    }
    // A hotel pan at a table place while a cook plates at it (as the stage shows it): its four walls.
    for (let i = 0; i < plating.length; i++) {
      const spot = plating[i]!;
      if (spot < 0 || plating.indexOf(spot) < i || m.nBox + 4 > MAX_DYN) continue;
      const x = tableX(spot);
      const x0 = x - HPAN.w / 2;
      const x1 = x + HPAN.w / 2;
      const z0 = TABLE_Z + 0.1;
      const z1 = z0 + HPAN.d;
      const y0 = TABLE.h;
      const y1 = TABLE.h + HPAN.h;
      aabbInto(m.boxes, m.nBox++, x0, x1, y0, y1, z0, z0 + PAN_WALL);
      aabbInto(m.boxes, m.nBox++, x0, x1, y0, y1, z1 - PAN_WALL, z1);
      aabbInto(m.boxes, m.nBox++, x0, x0 + PAN_WALL, y0, y1, z0, z1);
      aabbInto(m.boxes, m.nBox++, x1 - PAN_WALL, x1, y0, y1, z0, z1);
    }
    // A stockpot on a burner, round taken as square.
    for (const u of plan.burns) {
      if (u.vessel !== "pot" || u.t0 > t || u.t1 <= t || m.nBox >= MAX_DYN) continue;
      const b = burnerAt(u.burner);
      aabbInto(m.boxes, m.nBox++, b.x - POT.w / 2, b.x + POT.w / 2, GRATE_Y, GRATE_Y + POT.h, b.z - POT.w / 2, b.z + POT.w / 2);
    }
  }

  /** Which cooks are at work at loop time `at`, as the stage shows them: stirring, sautéing, chopping or packing,
   * not walking or standing by. The cooks are posed there as a side effect. */
  /** The table place each cook plates at, as of the last workingAt (-1 for none): a pan stands there (MorningKitchen). */
  const plating: number[] = [];
  const workingAt = (at: number) =>
    kitchen.cooks.map((k, i) => {
      const r = k.st.group.visible && k.routine ? k.routine.apply(at) : null;
      plating[i] = r && r.activity === "work" && r.work === "plate" ? kitchen.platedSpot(i, at) : -1;
      return !!r && r.activity === "work";
    });

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The cameras.                                                                                                */
  /* ---------------------------------------------------------------------------------------------------------- */

  /** What only the stage shows: the views' edges, the rings, the sight lines. */
  const marks = new THREE.Group();
  scene.add(marks);
  interface Rig {
    spot: Spot;
    group: THREE.Group;
    led: THREE.MeshBasicMaterial;
    legA: number[];
    /** The height its head was built at (the slider can move on before the rig is rebuilt). */
    h: number;
    /** Its view, a 16:9 picture: what the twin reckons with. */
    view: THREE.PerspectiveCamera;
    cam: Cam;
    edges: THREE.LineSegments;
  }
  const dispose = (o: THREE.Object3D) =>
    o.traverse((x) => {
      const m = x as THREE.Mesh;
      m.geometry?.dispose();
      for (const mat of Array.isArray(m.material) ? m.material : m.material ? [m.material] : []) mat.dispose();
    });
  function buildRig(spot: Spot, h: number, color: string): Rig {
    const r = cameraOnStand(spot.stand, h, spot.look);
    scene.add(r.group);
    const view = new THREE.PerspectiveCamera(CCTV_FOV, ASPECT, 0.05, 30);
    view.position.copy(r.lens);
    view.lookAt(spot.look);
    view.updateMatrixWorld(true);
    view.updateProjectionMatrix();
    const vp = new THREE.Matrix4().multiplyMatrices(view.projectionMatrix, view.matrixWorldInverse);
    // Its view's edges, from the lens, fading out over 2.4 m.
    const pos: number[] = [];
    const col: number[] = [];
    const c = new THREE.Color(color);
    for (const [sx, sy] of [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ] as const) {
      const p = new THREE.Vector3(sx, sy, 0.5).unproject(view).sub(view.position).normalize().multiplyScalar(2.4).add(view.position);
      pos.push(view.position.x, view.position.y, view.position.z, p.x, p.y, p.z);
      col.push(c.r, c.g, c.b, 0.6, c.r, c.g, c.b, 0);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(col, 4));
    const edges = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, toneMapped: false }));
    marks.add(edges);
    return { spot, group: r.group, led: r.led, legA: r.legA, h, view, cam: { at: [r.lens.x, r.lens.y, r.lens.z], vp: new Float64Array(vp.elements) }, edges };
  }
  function dropRig(r: Rig | null): void {
    if (!r) return;
    scene.remove(r.group);
    marks.remove(r.edges);
    dispose(r.group);
    dispose(r.edges);
  }

  const q = <T extends Element = HTMLElement>(s: string) => root.querySelector<T>(s);
  const spotBtns = Array.from(root.querySelectorAll<HTMLButtonElement>("[data-cv-spot]"));
  const heightIn = q<HTMLInputElement>("[data-cv-height]");
  const heightVal = q("[data-cv-height-val]");
  /** The second camera's place (null: none), and how high both stand. */
  let second: Spot | null = SPOTS.find((s) => s.key === (spotBtns.find((b) => b.getAttribute("aria-pressed") === "true")?.dataset.cvSpot ?? "")) ?? null;
  let height = Number(heightIn?.value ?? HEIGHT.def);
  const rigs: [Rig, Rig | null] = [buildRig(FIRST, height, CAM_COLOR[0]), second ? buildRig(second, height, CAM_COLOR[1]) : null];

  /** The screens' cameras: the rigs' views, at whatever shape the screens are. */
  const screenCams = [0, 1].map(() => new THREE.PerspectiveCamera(CCTV_FOV, ASPECT, 0.05, 30));
  const syncScreens = () =>
    screenCams.forEach((sc, i) => {
      const r = rigs[i];
      if (!r) return;
      sc.position.copy(r.view.position);
      sc.quaternion.copy(r.view.quaternion);
      sc.updateMatrixWorld(true);
    });
  syncScreens();

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The survey: every moment's solids, once; then what any camera sees of them.                                 */
  /* ---------------------------------------------------------------------------------------------------------- */

  const moments: Moment[] = [];
  /** Stands' least room to the cooks over the morning (metres past their legs' reach), by spot. */
  const standRoom = new Map<string, number>();
  const allSpots = [FIRST, ...SPOTS];
  function surveyStep(budgetMs: number): void {
    const t0 = performance.now();
    while (moments.length < N && performance.now() - t0 < budgetMs) {
      const i = moments.length;
      const at = (i + 0.5) * DT;
      const m = newMoment();
      capture(m, at / SEC_PER_MIN, workingAt(at));
      moments.push(m);
      // How near the cooks come to each stand: their solids against the stand's column, out to its legs.
      for (const s of allSpots) {
        let room = standRoom.get(s.key) ?? Infinity;
        for (let c = 0; c < m.nCap; c++) {
          const k = c * CAP;
          // The nearest point of the capsule's axis to the stand's column, in plan.
          const ax = m.caps[k]!;
          const az = m.caps[k + 2]!;
          const dx = m.caps[k + 3]! - ax;
          const dz = m.caps[k + 5]! - az;
          const l2 = dx * dx + dz * dz;
          const u = l2 > 0 ? Math.max(0, Math.min(1, ((s.stand.x - ax) * dx + (s.stand.z - az) * dz) / l2)) : 0;
          room = Math.min(room, Math.hypot(ax + dx * u - s.stand.x, az + dz * u - s.stand.z) - m.caps[k + 6]! - SPREAD);
        }
        standRoom.set(s.key, room);
      }
    }
    if (moments.length === N && !surveyed) {
      surveyed = true;
      findWindows();
      refresh();
    }
  }
  let surveyed = false;

  /** What camera `r` sees of each moment's hands at work, by its place and height. */
  const seenCache = new Map<string, Uint8Array>();
  function seenBy(r: Rig): Uint8Array {
    const key = `${r.spot.key}@${r.h.toFixed(2)}`;
    let s = seenCache.get(key);
    if (!s) {
      s = new Uint8Array(N);
      for (let i = 0; i < N; i++) {
        const m = moments[i]!;
        let bits = 0;
        for (let k = 0; k < HANDS; k++) if (m.at[k]! >= 0 && handSeen(r.cam, m, fixed, k)) bits |= 1 << k;
        s[i] = bits;
      }
      seenCache.set(key, s);
    }
    return s;
  }
  const palmOf = (m: Moment, k: number) => {
    const p = (k * HAND_PTS + 1) * 3;
    return [m.hands[p]!, m.hands[p + 1]!, m.hands[p + 2]!];
  };
  /** The morning with the first camera alone, and with both. */
  let one: Cover | null = null;
  let two: Cover | null = null;
  let seenA: Uint8Array | null = null;
  let seenB: Uint8Array | null = null;
  function reckon(): void {
    if (!surveyed) {
      one = two = null;
      seenA = seenB = null;
      return;
    }
    const [a, b] = rigs;
    seenA = seenBy(a);
    seenB = b ? seenBy(b) : null;
    one = coverOf(moments, HANDS, seenA, null, () => Infinity);
    two = b && seenB ? coverOf(moments, HANDS, seenA, seenB, (i, k) => fixError(a.cam.at, b.cam.at, palmOf(moments[i]!, k), SIGMA)) : null;
  }

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The stage's marks: rings round the hands at work, sight lines, where they are cut.                          */
  /* ---------------------------------------------------------------------------------------------------------- */

  const ringTex = (() => {
    const c = document.createElement("canvas");
    c.width = c.height = 128;
    const g = c.getContext("2d")!;
    g.strokeStyle = "#fff";
    g.lineWidth = 11;
    g.shadowColor = "rgba(0,0,0,0.85)";
    g.shadowBlur = 8;
    g.beginPath();
    g.arc(64, 64, 44, 0, Math.PI * 2);
    g.stroke();
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  })();
  // The rings and dots keep their size on screen however near the view comes (a share of its height).
  const markMat = (color: string) => new THREE.SpriteMaterial({ map: ringTex, color, depthTest: false, depthWrite: false, toneMapped: false, transparent: true, sizeAttenuation: false });
  const ringMat = { both: markMat(SEEN_COLOR.both), one: markMat(SEEN_COLOR.one), none: markMat(SEEN_COLOR.none) };
  const rings = Array.from({ length: HANDS }, () => {
    const s = new THREE.Sprite(ringMat.none);
    s.scale.setScalar(0.024);
    s.renderOrder = 6;
    s.visible = false;
    marks.add(s);
    return s;
  });
  const cutMat = markMat(SEEN_COLOR.none);
  const cuts = Array.from({ length: HANDS * 2 }, () => {
    const s = new THREE.Sprite(cutMat);
    s.scale.setScalar(0.009);
    s.renderOrder = 6;
    s.visible = false;
    marks.add(s);
    return s;
  });
  const LINE_V = HANDS * 2 * 2;
  const lineGeo = new THREE.BufferGeometry();
  const linePos = new Float32Array(LINE_V * 3);
  const lineCol = new Float32Array(LINE_V * 4);
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3).setUsage(THREE.DynamicDrawUsage));
  lineGeo.setAttribute("color", new THREE.BufferAttribute(lineCol, 4).setUsage(THREE.DynamicDrawUsage));
  const lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, toneMapped: false }));
  lines.frustumCulled = false;
  lines.renderOrder = 5;
  marks.add(lines);
  const camRGB = CAM_COLOR.map((c) => new THREE.Color(c));
  const cutRGB = new THREE.Color(SEEN_COLOR.none);

  const live = newMoment();
  /** Each hand's state now: -1 not at work; else bit 0 the first camera sees it, bit 1 the second. */
  const liveSeen = new Int8Array(HANDS).fill(-1);
  /** Each camera, each hand now: 0 out of frame or not at work, 1 seen, 2 in frame and hidden. */
  const liveIn = [new Int8Array(HANDS), new Int8Array(HANDS)];
  const pv = new THREE.Vector3();
  function showLive(at: number, t: number): void {
    capture(live, t, workingAt(at));
    let nLine = 0;
    let nCut = 0;
    for (let k = 0; k < HANDS; k++) {
      liveSeen[k] = live.at[k]! < 0 ? -1 : 0;
      liveIn[0]![k] = liveIn[1]![k] = 0;
    }
    rigs.forEach((r, ci) => {
      if (!r) return;
      for (let k = 0; k < HANDS; k++) {
        if (live.at[k]! < 0) continue;
        const palm = palmOf(live, k);
        // In frame at all: any of its points.
        let inView = false;
        for (let j = 0; j < HAND_PTS; j++) {
          const p = (k * HAND_PTS + j) * 3;
          if (inFrame(r.cam.vp, live.hands[p]!, live.hands[p + 1]!, live.hands[p + 2]!)) inView = true;
        }
        if (!inView) continue;
        const seen = handSeen(r.cam, live, fixed, k);
        if (seen) liveSeen[k]! |= 1 << ci;
        liveIn[ci]![k] = seen ? 1 : 2;
        const o = r.cam.at;
        const v = nLine * 2;
        linePos.set([o[0], o[1], o[2]], v * 3);
        if (seen) {
          linePos.set(palm, (v + 1) * 3);
          const c = camRGB[ci]!;
          lineCol.set([c.r, c.g, c.b, 0.75, c.r, c.g, c.b, 0.75], v * 4);
        } else {
          // Cut short where the first solid stands across the line to the palm (or to the wrist or the fingertips,
          // whichever of them is in frame and blocked).
          let s = -1;
          let tgt = palm;
          for (const j of [1, 0, 2]) {
            const p = (k * HAND_PTS + j) * 3;
            const x = live.hands[p]!;
            const y = live.hands[p + 1]!;
            const z = live.hands[p + 2]!;
            if (!inFrame(r.cam.vp, x, y, z)) continue;
            const cook = k >> 1;
            const right = (k & 1) === 1;
            s = blockAt(o as unknown as number[], x, y, z, live, fixed, cook * TAG_N + (right ? PART.handR : PART.handL), cook * TAG_N + (right ? PART.foreR : PART.foreL), true);
            if (s >= 0) {
              tgt = [x, y, z];
              break;
            }
          }
          // Nothing in the way: unseen only for being out of the picture, so no line is cut.
          if (s < 0) continue;
          pv.set(o[0] + (tgt[0]! - o[0]) * s, o[1] + (tgt[1]! - o[1]) * s, o[2] + (tgt[2]! - o[2]) * s);
          linePos.set([pv.x, pv.y, pv.z], (v + 1) * 3);
          lineCol.set([cutRGB.r, cutRGB.g, cutRGB.b, 0.85, cutRGB.r, cutRGB.g, cutRGB.b, 0.85], v * 4);
          const cut = cuts[nCut++]!;
          cut.position.copy(pv);
          cut.visible = true;
        }
        nLine++;
      }
    });
    lineGeo.setDrawRange(0, nLine * 2);
    (lineGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (lineGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    for (let c = nCut; c < cuts.length; c++) cuts[c]!.visible = false;
    for (let k = 0; k < HANDS; k++) {
      const s = liveSeen[k]!;
      const ring = rings[k]!;
      ring.visible = s >= 0;
      if (s < 0) continue;
      const n = (s & 1) + ((s >> 1) & 1);
      ring.material = n === 2 ? ringMat.both : n === 1 ? ringMat.one : ringMat.none;
      const p = palmOf(live, k);
      ring.position.set(p[0]!, p[1]!, p[2]!);
    }
  }

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The stage's view.                                                                                           */
  /* ---------------------------------------------------------------------------------------------------------- */

  const camera = new THREE.PerspectiveCamera(32, 16 / 9, 0.05, 60);
  const TARGET = new THREE.Vector3();
  const VIEW = new THREE.Vector3();
  const keep: THREE.Vector3[] = [];
  const LEFT = OVEN_X0[0];
  const RIGHT = Math.max(rangeX0(0) + RANGE.w, CARRIER_X0 + CARRIER_COLS * (CARRIER.w + 0.03));
  const aim = () => {
    keep.length = 0;
    const wide = stageEl.clientWidth >= 1.3 * stageEl.clientHeight;
    for (const x of [LEFT, RIGHT]) keep.push(new THREE.Vector3(x, OVEN.h + 0.04, LINE_Z - OVEN.d), new THREE.Vector3(x, 0.2, TABLE_Z + TABLE.d));
    keep.push(new THREE.Vector3(RIGHT, 3 * CARRIER.h, TABLE_Z));
    // Each camera's head, and its stand's feet.
    let x0: number = LEFT;
    let x1: number = RIGHT;
    for (const r of rigs) {
      if (!r) continue;
      const s = r.spot.stand;
      keep.push(new THREE.Vector3(s.x, height + 0.12, s.z));
      for (const a of r.legA) keep.push(new THREE.Vector3(s.x + Math.cos(a) * SPREAD, 0, s.z + Math.sin(a) * SPREAD));
      x0 = Math.min(x0, s.x);
      x1 = Math.max(x1, s.x);
    }
    TARGET.set((x0 + x1) / 2, 0.75, 0.5);
    VIEW.set(0.06, wide ? 1.15 : 1.35, 1).normalize();
  };
  const controls = createScrollSafeOrbit(camera, canvas, [0, 0.75, 0], { minDistance: 1.2, maxDistance: 16, maxPolarAngle: Math.PI * 0.47 });
  let userMoved = false;
  controls.addEventListener("start", () => {
    userMoved = true;
  });
  const ndc = new THREE.Vector3();
  const hudEl = stageEl.querySelector<HTMLElement>(".cv-hud");
  const legendEl = stageEl.querySelector<HTMLElement>(".cv-legend");
  /** The HUD's lowest edge so far at this size: a HUD that wraps for a moment and back must not refit the view. */
  let hudMax = 0;
  let fitW = 0;
  let fitH = 0;
  const frame = () => {
    if (userMoved) return;
    aim();
    const w = Math.max(1, stageEl.clientWidth);
    const h = Math.max(1, stageEl.clientHeight);
    if (w !== fitW || h !== fitH) hudMax = 0;
    fitW = w;
    fitH = h;
    hudMax = Math.max(hudMax, hudEl ? hudEl.offsetTop + hudEl.offsetHeight : 0);
    camera.aspect = Math.max(0.2, w / h);
    camera.clearViewOffset();
    camera.updateProjectionMatrix();
    // The kitchen and the cameras fit between the HUD and the legend: fitted to that band's height and the stage's
    // width, then shifted into the band and across to the middle.
    const top = Math.min(0.86, 1 - (2 * (hudMax + 6)) / h);
    const bot = -Math.min(0.92, 1 - (2 * ((legendEl ? h - legendEl.offsetTop : 0) + 4)) / h);
    let dist = 2.5;
    let lo = 0;
    let hi = 0;
    let left = 0;
    let right = 0;
    for (; dist < 22; dist += 0.06) {
      camera.position.copy(TARGET).addScaledVector(VIEW, dist);
      camera.lookAt(TARGET);
      camera.updateMatrixWorld(true);
      lo = left = Infinity;
      hi = right = -Infinity;
      for (const p of keep) {
        ndc.copy(p).project(camera);
        lo = Math.min(lo, ndc.y);
        hi = Math.max(hi, ndc.y);
        left = Math.min(left, ndc.x);
        right = Math.max(right, ndc.x);
      }
      if (right - left < 1.9 && hi - lo < top - bot) break;
    }
    const shiftY = (top + bot) / 2 - (hi + lo) / 2;
    const shiftX = (left + right) / 2;
    if (Math.abs(shiftY) > 0.005 || Math.abs(shiftX) > 0.005) {
      camera.setViewOffset(w, h, (shiftX * w) / 2, (shiftY * h) / 2, w, h);
      camera.updateProjectionMatrix();
    }
    const fog = scene.fog as THREE.Fog;
    fog.near = dist * 1.1;
    fog.far = dist * 2.6;
    controls.target.copy(TARGET);
    controls.update();
  };
  const gate = shaderGate(renderer, camera);
  const screenGates = screens.map((r, i) => shaderGate(r, screenCams[i]!));
  bindCanvasResize(stageEl, renderer, camera, gate);
  const screenEl = camCanvas.map((c) => c!.parentElement!);
  screens.forEach((r, i) => bindCanvasResize(screenEl[i]!, r, screenCams[i]!, screenGates[i]));
  frame();
  new ResizeObserver(() => {
    const w = stageEl.clientWidth;
    const h = stageEl.clientHeight;
    if (w === fitW && h === fitH && (hudEl ? hudEl.offsetTop + hudEl.offsetHeight : 0) <= hudMax) return;
    frame();
  }).observe(stageEl);
  if (hudEl)
    new ResizeObserver(() => {
      if (hudEl.offsetTop + hudEl.offsetHeight > hudMax) frame();
    }).observe(hudEl);

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The page.                                                                                                   */
  /* ---------------------------------------------------------------------------------------------------------- */

  const statusEl = q("[data-cv-status]");
  const stripEl = q("[data-cv-strip]");
  const barsEl = q("[data-cv-bars]");
  const noteEl = q("[data-cv-note]");
  const hudClock = q("[data-cv-hud-clock]");
  const hudSeen = q("[data-cv-hud-seen]");
  const hudNote = q("[data-cv-hud-note]");
  const tsEl = [0, 1].map((i) => q(`[data-cv-ts="${i}"]`));
  const capEl = [0, 1].map((i) => q(`[data-cv-cap="${i}"]`));
  const marksEl = [0, 1].map((i) => q<SVGSVGElement>(`[data-cv-marks="${i}"]`));
  const offEl = q("[data-cv-off]");
  const tile = (k: string) => ({ v: q(`[data-cv-${k}]`), d: q(`[data-cv-${k}-d]`), s: q(`[data-cv-${k}-s]`) });
  const tiles = { seen: tile("seen"), both: tile("both"), gap: tile("gap"), fix: tile("fix") };
  const tilesEl = q(".cv-lab .wk-tiles");
  const setTile = (t: (typeof tiles)[keyof typeof tiles], v: string, s: string, d: string | null = null, good = true) => {
    if (t.v) t.v.textContent = v;
    if (t.s) t.s.textContent = s;
    if (t.d) {
      t.d.hidden = d === null;
      t.d.textContent = d ?? "";
      if (d !== null) t.d.dataset.good = String(good);
    }
  };

  function renderControls(): void {
    for (const b of spotBtns) b.setAttribute("aria-pressed", String((b.dataset.cvSpot ?? "") === (second?.key ?? "none")));
    if (heightIn) heightIn.value = String(height);
    if (heightVal) heightVal.textContent = `${height.toFixed(1)} m`;
    if (capEl[0]) capEl[0].textContent = `Camera 1, ${FIRST.name.replace(/^at the /, "")}`;
    if (capEl[1]) capEl[1].textContent = second ? `Camera 2, ${second.name.replace(/^at the /, "")}` : "Camera 2: none";
    monsEl!.toggleAttribute("data-one", !second);
    if (offEl) offEl.hidden = !!second;
  }

  /** Each hand's state at moment i: 0 not at work, 1 seen by neither, 2 by one, 3 by both. */
  const stateAt = (i: number, k: number) => {
    if (!seenA || moments[i]!.at[k]! < 0) return 0;
    const bit = 1 << k;
    const n = (seenA[i]! & bit ? 1 : 0) + (seenB && seenB[i]! & bit ? 1 : 0);
    return n === 0 ? 1 : n === 1 ? 2 : 3;
  };
  /** The strip: a lane to a hand, the left above the right, under each cook's name; a playhead at the clock. */
  let stripX = { L: 0, R: 0 };
  function renderStrip(): void {
    if (!stripEl) return;
    const W = Math.max(260, Math.round(stripEl.clientWidth));
    const narrow = W < 520;
    const L = narrow ? 46 : 92;
    const R = W - 6;
    stripX = { L, R };
    const lane = narrow ? 6 : 7;
    const cookGap = narrow ? 9 : 12;
    const T = 4;
    const block = 2 * lane + 2;
    const H = T + COOKS.length * block + (COOKS.length - 1) * cookGap + 20;
    const xOf = (min: number) => L + (min / endMin) * (R - L);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" class="rs-svg cv-svg${surveyed ? "" : " stale"}">`;
    for (let c = 0; c < COOKS.length; c++) {
      const y0 = T + c * (block + cookGap);
      svg += `<text class="nm" x="${L - 8}" y="${y0 + block / 2 + 3.5}">${narrow ? APRON[c] : `In ${APRON[c]}`}</text>`;
      for (let side = 0; side < 2; side++) {
        const k = 2 * c + side;
        const y = y0 + side * (lane + 2);
        svg += `<rect class="track" x="${L}" y="${y}" width="${R - L}" height="${lane}" />`;
        if (!surveyed) continue;
        let i = 0;
        while (i < N) {
          const s = stateAt(i, k);
          let j = i + 1;
          while (j < N && stateAt(j, k) === s) j++;
          if (s > 0) {
            const a = xOf(i * MOMENT_MIN);
            const b = xOf(j * MOMENT_MIN);
            const what = s === 3 ? "seen by both cameras" : s === 2 ? "seen by one camera" : "seen by neither camera";
            svg += `<rect class="s${s}" x="${a.toFixed(1)}" y="${y}" width="${Math.max(0.8, b - a).toFixed(1)}" height="${lane}"><title>The ${side ? "right" : "left"} hand of the cook in ${APRON[c]}, ${clockOf(i * MOMENT_MIN)} to ${clockOf(j * MOMENT_MIN)}: ${what}</title></rect>`;
          }
          i = j;
        }
      }
    }
    const axisY = H - 5;
    for (let m = 0; m <= endMin; m += 60) svg += `<text class="xa" x="${xOf(m).toFixed(1)}" y="${axisY}">${clockOf(m)}</text>`;
    if (plan.finished && plan.depart < endMin) svg += `<line class="van" x1="${xOf(plan.depart).toFixed(1)}" x2="${xOf(plan.depart).toFixed(1)}" y1="${T - 2}" y2="${H - 16}" />`;
    svg += `<line class="ph" data-cv-ph x1="0" x2="0" y1="${T - 3}" y2="${H - 15}" />`;
    if (!surveyed) svg += `<text class="planning" x="${((L + R) / 2).toFixed(1)}" y="${((H - 16) / 2 + 4).toFixed(1)}">Watching the morning from each camera…</text>`;
    svg += `</svg>`;
    stripEl.innerHTML = svg;
    movePlayhead(tMin);
  }
  function movePlayhead(t: number): void {
    const ph = stripEl?.querySelector<SVGLineElement>("[data-cv-ph]");
    if (!ph) return;
    const x = stripX.L + (Math.min(t, endMin) / endMin) * (stripX.R - stripX.L);
    ph.setAttribute("x1", x.toFixed(1));
    ph.setAttribute("x2", x.toFixed(1));
  }

  /** By station: how long the hands are at work there, and the shares seen by both, one and neither. */
  function renderBars(): void {
    if (!barsEl) return;
    const c = two ?? one;
    if (!c) {
      barsEl.innerHTML = "";
      return;
    }
    let html = "";
    for (let s = 0; s < STATIONS; s++) {
      const sh = c.at[s]!;
      if (!sh.hand) continue;
      const both = two ? sh.both : 0;
      const oneOnly = sh.either - both;
      const none = sh.hand - sh.either;
      const w = (n: number) => ((100 * n) / sh.hand).toFixed(2);
      // Hand time to cook time: two hands to a cook.
      const work = (sh.hand / 2) * MOMENT_MIN;
      html += `<div class="cv-bar"><span class="nm">${STATION_NAME[s]!.replace(/^./, (x) => x.toUpperCase())}<small>${span(work)} at work</small></span><span class="tr" title="${pctOf(sh.either, sh.hand)}% in view${two ? `, ${pctOf(both, sh.hand)}% seen by both` : ""}">${both ? `<i class="s3" style="width:${w(both)}%"></i>` : ""}${oneOnly ? `<i class="s2" style="width:${w(oneOnly)}%"></i>` : ""}${none ? `<i class="s1" style="width:${w(none)}%"></i>` : ""}</span><b>${pctOf(sh.either, sh.hand)}%</b></div>`;
    }
    barsEl.innerHTML = html;
  }

  const handName = (k: number) => `the ${k & 1 ? "right" : "left"} hand of the cook in ${APRON[k >> 1]}`;
  function renderTiles(): void {
    tilesEl?.toggleAttribute("data-stale", !surveyed);
    if (!one) {
      for (const t of Object.values(tiles)) setTile(t, "…", "");
      return;
    }
    const c = two ?? one;
    const p = pctOf(c.all.either, c.all.hand);
    const p1 = pctOf(one.all.either, one.all.hand);
    setTile(tiles.seen, `${p}%`, two ? "of the hands' time at work, by either camera" : "of the hands' time at work", two ? `${p - p1 >= 0 ? "+" : ""}${p - p1} pts` : null, p >= p1);
    if (two) setTile(tiles.both, `${pctOf(two.all.both, two.all.hand)}%`, "of it, where two pictures fix each hand in space");
    else setTile(tiles.both, "–", "a second camera needed");
    const g = c.longest;
    if (g.n > 0) setTile(tiles.gap, gapText(g.n * MOMENT_MIN), `${handName(g.hand)}, ${STATION_NAME[g.at]}, from ${clockOf(g.from * MOMENT_MIN)}`);
    else setTile(tiles.gap, "None", "every hand at work is seen all morning");
    if (two && Number.isFinite(two.err)) setTile(tiles.fix, `±${(two.err * 1000).toFixed(1)} mm`, "the middle of the morning's, a pixel out in each picture");
    else setTile(tiles.fix, "–", two ? "no hand seen by both" : "one picture has no depth");
  }

  function renderNote(): void {
    if (!noteEl) return;
    noteEl.textContent = surveyed
      ? `Each lane is a hand, the left above the right, every 15 s from 6:00; a gap is a cook walking, or standing with nothing to do. Red is work the twin cannot learn from the footage. The dashed line is the van leaving. Tap a lane to watch that moment.`
      : "Watching the morning from each camera…";
  }

  function renderStatus(): void {
    if (!statusEl) return;
    if (!one) {
      statusEl.textContent = `Watching the morning from each camera… ${Math.round((100 * moments.length) / N)}%`;
      statusEl.dataset.state = "warn";
      return;
    }
    const pc = (s: Share) => pctOf(s.either, s.hand);
    const stations = [0, 1, 2].filter((s) => one!.at[s]!.hand > 0);
    const worst = stations.reduce((a, b) => (pc(one!.at[b]!) < pc(one!.at[a]!) ? b : a), stations[0]!);
    const best = stations.reduce((a, b) => (pc(one!.at[b]!) > pc(one!.at[a]!) ? b : a), stations[0]!);
    let text: string;
    const c = two ?? one;
    if (!two) {
      text = `From the front left, the camera sees the hands ${pc(one.all)}% of their time at work: ${pc(one.at[best]!)}% ${STATION_NAME[best]}, but ${pc(one.at[worst]!)}% ${STATION_NAME[worst]}${worst !== 2 ? ", where the cooks work with their backs to it" : ""}. One picture also has no depth: it cannot tell how far off a hand is. Stand a second camera to see what this one cannot.`;
    } else {
      const sp = second!;
      const mm = Number.isFinite(two.err) ? `${(two.err * 1000).toFixed(1)} mm` : "";
      text = `With a second camera ${sp.name}, the hands are in view ${pc(two.all)}% of their time at work, against ${pc(one.all)}% with one; ${STATION_NAME[worst]}, from ${pc(one.at[worst]!)}% to ${pc(two.at[worst]!)}%.`;
      if (two.all.both > 0) text += ` Both cameras see a hand ${pctOf(two.all.both, two.all.hand)}% of the time, and there their two pictures fix it in space to within ${mm}.`;
      if (sp.key === "beside") text += ` From beside the first it sees the kitchen from almost the same angle: what hides a hand from one hides it from both, and the two sight lines cross so narrowly that a pixel's error slides the hand along them.`;
    }
    statusEl.textContent = text;
    const p = pc(c.all);
    statusEl.dataset.state = p >= 90 ? "ok" : p >= 65 ? "warn" : "danger";
  }

  function refresh(): void {
    reckon();
    renderControls();
    renderTiles();
    renderStrip();
    renderBars();
    renderNote();
    renderStatus();
  }

  /** Put the cameras where the controls say: rebuild the stands, recount what they see. */
  function placeCameras(): void {
    dropRig(rigs[0]);
    dropRig(rigs[1]);
    rigs[0] = buildRig(FIRST, height, CAM_COLOR[0]);
    rigs[1] = second ? buildRig(second, height, CAM_COLOR[1]) : null;
    syncScreens();
    frame();
    void gate.refresh(scene);
    refresh();
  }
  for (const b of spotBtns)
    b.addEventListener("click", () => {
      second = SPOTS.find((s) => s.key === b.dataset.cvSpot) ?? null;
      placeCameras();
    });
  let heightTimer = 0;
  heightIn?.addEventListener("input", () => {
    height = Math.max(HEIGHT.min, Math.min(HEIGHT.max, Number(heightIn.value)));
    renderControls();
    window.clearTimeout(heightTimer);
    heightTimer = window.setTimeout(placeCameras, 60);
  });
  if (stripEl) {
    let lastW = stripEl.clientWidth;
    new ResizeObserver(() => {
      if (Math.abs(stripEl.clientWidth - lastW) < 4) return;
      lastW = stripEl.clientWidth;
      renderStrip();
    }).observe(stripEl);
  }

  /* The readouts on the stage and the screens. */
  let lastHud = "";
  const cctvTime = (i: number, t: number) => {
    const m = Math.max(0, Math.floor(t));
    return `CAM ${i + 1} · ${String(6 + Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
  };
  function showHud(t: number): void {
    let atWork = 0;
    let seen = 0;
    let both = 0;
    const hidden = new Set<number>();
    for (let k = 0; k < HANDS; k++) {
      const s = liveSeen[k]!;
      if (s < 0) continue;
      atWork++;
      if (s) seen++;
      else hidden.add(live.at[k]!);
      if (s === 3) both++;
    }
    // Each phrase kept whole, so a narrow HUD breaks the line only between them.
    const seenText = !atWork ? "No hands at work" : [`${atWork} hands at work`, `${seen} in view`, ...(rigs[1] ? [`${both} by both`] : [])].map((t) => t.replace(/ /g, "\u00a0")).join(" · ");
    const note = hidden.size ? `Out of sight ${[...hidden].map((s) => STATION_NAME[s]).join(" and ")}` : "";
    const sig = `${Math.floor(t)}|${seenText}|${note}`;
    if (sig === lastHud) return;
    lastHud = sig;
    if (hudClock) hudClock.textContent = clockOf(t);
    if (hudSeen) hudSeen.textContent = seenText;
    if (hudNote) {
      hudNote.textContent = note;
      hudNote.hidden = !note;
    }
    tsEl.forEach((el, i) => {
      if (el) el.textContent = cctvTime(i, t);
    });
  }
  /** On each screen, a ring where a hand at work is in its picture: solid where the camera sees it, dashed where not. */
  function showScreenMarks(i: number): void {
    const svg = marksEl[i];
    if (!svg) return;
    const r = rigs[i];
    let html = "";
    if (r) {
      const sc = screenCams[i]!;
      for (let k = 0; k < HANDS; k++) {
        const st = liveIn[i]![k]!;
        if (!st) continue;
        const p = palmOf(live, k);
        ndc.set(p[0]!, p[1]!, p[2]!).project(sc);
        if (Math.abs(ndc.x) > 1 || Math.abs(ndc.y) > 1) continue;
        html += `<circle class="${st === 1 ? "seen" : "hid"}" cx="${((ndc.x + 1) * 80).toFixed(1)}" cy="${((1 - ndc.y) * 45).toFixed(1)}" r="3.4" />`;
      }
    }
    if (svg.innerHTML !== html) svg.innerHTML = html;
  }

  refresh();
  for (const k of kitchen.cooks) void k.st.ready.then(() => void gate.refresh(scene).then(() => void screenGates.forEach((g) => void g.refresh(scene))));

  let inView = false;
  observeInView(stageEl, (v) => {
    inView = v;
  });
  let monsInView = false;
  observeInView(monsEl, (v) => {
    monsInView = v;
  });
  let chartInView = false;
  if (chartEl)
    observeInView(chartEl, (v) => {
      chartInView = v;
    });
  let frozen: number | null = null;

  /* Playback: the stretches of the morning with hands at work, and a cut across the hours between, as a camera that
   * records on motion keeps only those. */
  /** The stretches to play, loop seconds: runs of moments with a hand at work, gaps under CUT_GAP_MIN joined and
   * CUT_PAD_MIN either side; the whole loop until the survey is done. */
  let windows: [number, number][] = [[0, loopS]];
  let win = 0;
  function findWindows(): void {
    const gap = Math.round(CUT_GAP_MIN / MOMENT_MIN);
    const pad = Math.round(CUT_PAD_MIN / MOMENT_MIN);
    const runs: [number, number][] = [];
    for (let i = 0; i < N; i++) {
      if (!moments[i]!.at.some((s) => s >= 0)) continue;
      const r = runs[runs.length - 1];
      if (r && i - r[1] <= gap) r[1] = i + 1;
      else runs.push([i, i + 1]);
    }
    windows = runs.length ? runs.map(([a, b]) => [Math.max(0, a - pad) * DT, Math.min(N, b + pad) * DT]) : [[0, loopS]];
    // The van leaving, and the carriers rolled out to it, are played too: from the last stretch on, if near it.
    if (plan.finished && runs.length) {
      const v0 = Math.max(0, plan.depart - CUT_PAD_MIN) * SEC_PER_MIN;
      const v1 = Math.min(loopS, (plan.depart + ROLL_MIN + CUT_PAD_MIN) * SEC_PER_MIN);
      const lastW = windows[windows.length - 1]!;
      if (v0 - lastW[1] <= CUT_GAP_MIN * SEC_PER_MIN) lastW[1] = Math.max(lastW[1], v1);
      else if (v0 > lastW[1]) windows.push([v0, v1]);
    }
    syncWin();
  }
  /** The stretch the playhead is in; if it is between stretches, a cut to the start of the next (or the first). */
  function syncWin(): void {
    const w = windows.findIndex((x) => x[1] > loopT);
    win = Math.max(0, w);
    if (w < 0 || loopT < windows[w]![0]) cutTo(windows[win]![0], win, false);
  }
  /** A cut under way: to loop time `to` in window `win`, `u` seconds in, dark at CUT_OUT_S, clear at CUT_OUT_S + CUT_IN_S. */
  let cut: { to: number; win: number; u: number; jumped: boolean } | null = null;
  const cutEls = [stageEl, ...screenEl].map((host) => {
    const el = document.createElement("div");
    el.className = "cv-cut";
    el.setAttribute("aria-hidden", "true");
    host.querySelector("canvas")!.after(el);
    return el;
  });
  const cutText = (() => {
    const el = document.createElement("p");
    el.className = "cv-cut-text";
    cutEls[0]!.append(el);
    return el;
  })();
  /** Cut to loop time `to` (in window `w`); `skipped` when it jumps the hours with no hands at work, which the caption
   * then counts (a jump back is to the top of the morning); a jump asked for shows only the clock. */
  function cutTo(to: number, w: number, skipped = true): void {
    const skip = (to - loopT) / SEC_PER_MIN;
    cut = { to, win: w, u: 0, jumped: false };
    const note = !skipped ? "" : to < loopT ? "From the top of the morning" : skip >= 1 ? `${span(skip)} with no hands at work, skipped` : "";
    cutText.innerHTML = `<b>${clockOf(to / SEC_PER_MIN)}</b>${note ? `<span>${note}</span>` : ""}`;
  }
  /** Play on `dt` seconds: within a stretch, else a cut to the next (from the last, to the first). */
  function advance(dt: number): void {
    if (cut) {
      cut.u += dt;
      if (!cut.jumped && cut.u >= CUT_OUT_S) {
        cut.jumped = true;
        loopT = cut.to;
        win = cut.win;
        tMin = Math.min(endMin, loopT / SEC_PER_MIN);
        kitchen.pose(loopT);
        kitchen.show(tMin, 10);
        movePlayhead(tMin);
      }
      const k = cut.u < CUT_OUT_S ? cut.u / CUT_OUT_S : 1 - (cut.u - CUT_OUT_S) / CUT_IN_S;
      for (const el of cutEls) el.style.opacity = String(Math.max(0, Math.min(1, k)));
      if (cut.u >= CUT_OUT_S + CUT_IN_S) {
        cut = null;
        for (const el of cutEls) el.style.opacity = "0";
      }
      if (!cut || !cut.jumped) return;
    }
    const w = windows[win]!;
    if (windows.length === 1 && w[0] <= 0 && w[1] >= loopS) {
      loopT = (loopT + dt) % loopS;
      return;
    }
    if (loopT + dt < w[1]) loopT += dt;
    else if (!cut) {
      const next = (win + 1) % windows.length;
      cutTo(windows[next]![0], next);
    }
  }
  /** Watch from loop time `at`: in the stretch it falls in, else from the start of the next one. */
  function watchFrom(at: number): void {
    const w = windows.findIndex((x) => x[1] > at);
    if (w < 0) cutTo(windows[0]![0], 0, false);
    else cutTo(Math.max(at, windows[w]![0]), w, false);
  }
  if (stripEl)
    stripEl.addEventListener("click", (e) => {
      const svg = stripEl.querySelector("svg");
      if (!surveyed || !svg || frozen !== null) return;
      const r = svg.getBoundingClientRect();
      const x = ((e.clientX - r.left) / Math.max(1, r.width)) * Number(svg.getAttribute("width") ?? r.width);
      const u = Math.max(0, Math.min(1, (x - stripX.L) / (stripX.R - stripX.L)));
      watchFrom(Math.min(u * endMin, endMin - MOMENT_MIN) * SEC_PER_MIN);
    });

  let last = performance.now();
  let screenT = 0;
  let screenNext = 0;
  let lastStatusPct = -1;
  const fitClip = clipFitter(camera, scene, 0.05);
  const fitScreens = screenCams.map((sc) => clipFitter(sc, scene, 0.05));
  function animate(now: number): void {
    requestAnimationFrame(animate);
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
    last = now;
    if ((!inView && !monsInView && !chartInView) || document.hidden || !gate.ready()) return;
    // The survey first, a few milliseconds a frame: it poses the cooks, and the frame poses them again below.
    if (!surveyed) {
      surveyStep(phone ? 5 : 8);
      const pct = Math.round((100 * moments.length) / N);
      if (pct !== lastStatusPct && !surveyed) {
        lastStatusPct = pct;
        renderStatus();
      }
    }
    if (frozen === null) advance(dt);
    else loopT = frozen * SEC_PER_MIN;
    tMin = Math.min(endMin, loopT / SEC_PER_MIN);
    kitchen.pose(loopT);
    const a = kitchen.show(tMin, dt);
    showLive(loopT, tMin);
    showHud(tMin);
    if (a.minute) movePlayhead(tMin);
    if (inView) {
      controls.update();
      fitClip();
      renderer.render(scene, camera);
    }
    // The screens, one then the other, a few times a second; neither shows what only the stage marks.
    screenT += dt;
    if (monsInView && (screenT >= SCREEN_S || frozen !== null)) {
      screenT = 0;
      for (let i = 0; i < 2; i++) {
        if (frozen === null && i !== screenNext) continue;
        if (!rigs[i] || !screenGates[i]!.ready()) continue;
        const fog = scene.fog as THREE.Fog;
        const near = fog.near;
        const far = fog.far;
        fog.near = 8;
        fog.far = 16;
        marks.visible = false;
        fitScreens[i]!();
        screens[i]!.render(scene, screenCams[i]!);
        marks.visible = true;
        fog.near = near;
        fog.far = far;
        showScreenMarks(i);
      }
      screenNext = (screenNext + 1) % 2;
    }
    // The cameras' red lamps: on while they record, blinking on their own clock, once a second.
    const on = Math.floor(performance.now() / 500) % 2 === 0 ? 0xff2b2b : 0x3a0a0a;
    for (const r of rigs) r?.led.color.setHex(on);
  }
  requestAnimationFrame(animate);
  void gate.refresh(scene).then(() => void screenGates.forEach((g) => void g.refresh(scene)));

  /* ---------------------------------------------------------------------------------------------------------- */
  /* Checking by script: the stands' room, the solids against the pictures the GPU draws.                        */
  /* ---------------------------------------------------------------------------------------------------------- */

  /**
   * How often the solids agree with the scene as drawn: at every `every`-th moment, the scene posed there and drawn
   * from each camera as distances, and each hand at work called seen or not from that picture (two of its three
   * points no further than the surface the picture shows there, at most CHECK_TOL behind it, under the hand's own flesh and
   * cuff) against the solids' call.
   */
  function check(every = 20, tol = CHECK_TOL) {
    const W = 480;
    const H = 270;
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.FloatType, depthBuffer: true });
    const mat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      vertexShader: `#include <common>
#include <batching_pars_vertex>
#include <skinning_pars_vertex>
varying float vDist;
void main() {
#include <batching_vertex>
#include <skinbase_vertex>
#include <begin_vertex>
#include <skinning_vertex>
#include <project_vertex>
  vDist = -mvPosition.z;
}`,
      fragmentShader: `varying float vDist;
void main() { gl_FragColor = vec4(vDist, 0.0, 0.0, 1.0); }`,
    });
    // What a camera sees through, not a solid: sprites, lines, points, see-through and glowing meshes. Hidden at
    // every moment, since the scene shown there can light more (a pot's steam once it boils); each restored after.
    const was = new Map<THREE.Object3D, boolean>();
    const seeThrough = (o: THREE.Object3D) => {
      const x = o as THREE.Mesh & { isSprite?: boolean; isLine?: boolean; isPoints?: boolean };
      if (x.isSprite || x.isLine || x.isPoints) return true;
      if (!x.isMesh) return false;
      const ms = Array.isArray(x.material) ? x.material : [x.material];
      return ms.some((m) => (m.transparent && m.opacity < 0.99) || m.blending === THREE.AdditiveBlending);
    };
    const hideSeeThrough = () =>
      scene.traverse((o) => {
        if (!o.visible || !seeThrough(o)) return;
        if (!was.has(o)) was.set(o, true);
        o.visible = false;
      });
    const bg = scene.background;
    const fog = scene.fog;
    scene.background = null;
    scene.fog = null;
    const clear = renderer.getClearColor(new THREE.Color());
    const clearA = renderer.getClearAlpha();
    marks.visible = false;
    const buf = new Float32Array(W * H * 4);
    const m = newMoment();
    const vs = new THREE.Vector3();
    let n = 0;
    let agree = 0;
    let proxyOnly = 0;
    let gpuOnly = 0;
    for (let i = 0; i < N; i += every) {
      const at = (i + 0.5) * DT;
      const t = at / SEC_PER_MIN;
      kitchen.pose(at);
      kitchen.show(t, 10);
      hideSeeThrough();
      capture(m, t, workingAt(at));
      for (const r of rigs) {
        if (!r) continue;
        renderer.setRenderTarget(target);
        renderer.setClearColor(new THREE.Color(1e4, 0, 0), 1);
        renderer.clear();
        scene.overrideMaterial = mat;
        renderer.render(scene, r.view);
        scene.overrideMaterial = null;
        renderer.readRenderTargetPixels(target, 0, 0, W, H, buf);
        renderer.setRenderTarget(null);
        for (let k = 0; k < HANDS; k++) {
          if (m.at[k]! < 0) continue;
          const proxy = handSeen(r.cam, m, fixed, k);
          let pts = 0;
          for (let j = 0; j < HAND_PTS; j++) {
            const p = (k * HAND_PTS + j) * 3;
            vs.set(m.hands[p]!, m.hands[p + 1]!, m.hands[p + 2]!);
            if (!inFrame(r.cam.vp, vs.x, vs.y, vs.z)) continue;
            const d = -vs.clone().applyMatrix4(r.view.matrixWorldInverse).z;
            ndc.copy(vs).project(r.view);
            const px = Math.min(W - 1, Math.max(0, Math.floor(((ndc.x + 1) / 2) * W)));
            const py = Math.min(H - 1, Math.max(0, Math.floor(((ndc.y + 1) / 2) * H)));
            if (d - buf[(py * W + px) * 4]! <= tol) pts++;
          }
          const gpu = pts >= 2;
          n++;
          if (gpu === proxy) agree++;
          else if (proxy) proxyOnly++;
          else gpuOnly++;
        }
      }
    }
    renderer.setClearColor(clear, clearA);
    scene.background = bg;
    scene.fog = fog;
    for (const [o, v] of was) o.visible = v;
    marks.visible = true;
    target.dispose();
    mat.dispose();
    kitchen.pose(loopT);
    kitchen.show(tMin, 10);
    return { n, agree: n ? agree / n : 1, proxyOnly, gpuOnly };
  }

  Object.assign(stageEl, {
    cameras: {
      info: () => ({
        mountMs: Math.round(mountMs),
        surveyed,
        moments: moments.length,
        of: N,
        second: second?.key ?? null,
        height,
        hfov: +HFOV.toFixed(1),
        sigma: SIGMA,
        one: one ? { seen: pctOf(one.all.either, one.all.hand), at: one.at.map((s) => pctOf(s.either, s.hand)), hand: one.all.hand, gap: +(one.longest.n * MOMENT_MIN).toFixed(2) } : null,
        two: two ? { seen: pctOf(two.all.either, two.all.hand), both: pctOf(two.all.both, two.all.hand), at: two.at.map((s) => pctOf(s.either, s.hand)), gap: +(two.longest.n * MOMENT_MIN).toFixed(2), errMm: +(two.err * 1000).toFixed(2) } : null,
        tiles: Object.fromEntries(Object.entries(tiles).map(([k, t]) => [k, t.v?.textContent ?? ""])),
        status: statusEl?.textContent ?? "",
        standRoom: Object.fromEntries(standRoom),
        rings: rings.filter((r) => r.visible).length,
        cooks: kitchen.cooks.filter((k) => k.st.group.visible).length,
        loopS: +loopS.toFixed(2),
        t: +tMin.toFixed(1),
        depart: plan.finished ? clockOf(plan.depart) : null,
      }),
      /** Every spot's share of hands in view, alone and with the first, at the height now (the survey done). */
      spots: () => {
        if (!surveyed) return null;
        const a = seenBy(rigs[0]);
        return SPOTS.map((s) => {
          const r = buildRig(s, height, CAM_COLOR[1]);
          const b = seenBy(r);
          const c = coverOf(moments, HANDS, a, b, (i, k) => fixError(rigs[0].cam.at, r.cam.at, palmOf(moments[i]!, k), SIGMA));
          dropRig(r);
          return { key: s.key, seen: pctOf(c.all.either, c.all.hand), both: pctOf(c.all.both, c.all.hand), at: c.at.map((x) => pctOf(x.either, x.hand)), errMm: +(c.err * 1000).toFixed(2), gapMin: +(c.longest.n * MOMENT_MIN).toFixed(2) };
        });
      },
      hold(min: number | null) {
        frozen = min;
        // A cut under way is dropped (held, it would stay dark), and on release the playback takes up from there.
        cut = null;
        for (const el of cutEls) el.style.opacity = "0";
        if (min !== null) loopT = min * SEC_PER_MIN;
        else syncWin();
      },
      view(eye: [number, number, number], at: [number, number, number]) {
        userMoved = true;
        camera.position.set(...eye);
        controls.target.set(...at);
        camera.clearViewOffset();
        camera.updateProjectionMatrix();
        controls.update();
      },
      set(s: { second?: string | null; height?: number }) {
        if (s.second !== undefined) second = SPOTS.find((x) => x.key === s.second) ?? null;
        if (s.height !== undefined) height = Math.max(HEIGHT.min, Math.min(HEIGHT.max, s.height));
        placeCameras();
      },
      probe: () => ({
        live: Array.from(liveSeen),
        inFrame: liveIn.map((a) => Array.from(a)),
        lens: rigs.map((r) => (r ? r.cam.at : null)),
      }),
      check,
    },
  });
  const mountMs = performance.now() - mountT0;
}
