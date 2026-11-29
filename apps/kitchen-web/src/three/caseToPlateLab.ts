/**
 * What a case comes to (chapter 04, after the walk-in week): one 40 lb case of boneless beef short ribs, followed from
 * the case to the plate by its weight. A cook trims each piece at the board and drops it into a pan on the scale, so
 * the reading climbs as the case empties; tips each panful into a tilt skillet; braises it covered; and lifts it out
 * with tongs into a clean pan a second cook holds, which goes back on the scale. The numbers are sim/caseToPlate.ts:
 * USDA's trim for the cut and its braising yield, 66% on average but anywhere from 45% to 97% sample to sample.
 *
 * The room, looking in from the front: the prep table across the middle with the cook behind it, a second table at the
 * cook's left with the scale on it, and the tilt skillet behind the cook, its front to them across the aisle.
 */
import * as THREE from "three";
import { BRAISE, CASES_BOUGHT, CASE_LB, LUNCHES, TRIM, boughtFor, caseChain, invoiceCheck, planOz } from "../sim/caseToPlate";
import { DAY, ITEM, MENU } from "../sim/walkInWeek";
import { makeTool } from "./heroKitchen";
import { bindCanvasResize, clipFitter, createScrollSafeOrbit, createStudioRenderer, observeInView, shaderGate } from "./kit";
import { buildFixture, type Model, type Piece } from "./models/all";
import { HOTEL_PAN, Routine, copyPose, makeStaff, newPose, panSeconds, type BodyPose, type RoutineStep, type Staff, type WorkOpts } from "./models/people";
import { studioEnvironment, studioLights } from "./models/stage";
import { kraftCanvas, texOf } from "./walkInLab";
import { backdrop, tilePlane } from "./weekLab";

type XZ = readonly [number, number];
type V3 = THREE.Vector3;
const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);

/* ------------------------------------------------------------------------------------------------------------ */
/* Where everything stands (world: y up, the camera out at +z).                                                   */
/* ------------------------------------------------------------------------------------------------------------ */
const TABLE = { id: "NSF-PREPTABLE-72", w: 1.829, d: 0.762, h: 1.016 } as const;
const SIDE = { id: "NSF-PREPTABLE-48", w: 1.219, d: 0.762, h: 0.914 } as const;
const BOARD = { id: "NSF-CUTTING-BOARD-HDPE-24X18", w: 0.61, d: 0.457, h: 0.019 } as const;
const SCALE = { id: "NSF-PORTION-SCALE-DIGI", w: 0.33, d: 0.356, h: 0.114 } as const;
const SKILLET = { id: "NSF-TILT-SKILLET-40GAL", w: 1.219, d: 0.991, h: 1.067 } as const;
const PAN4 = { id: "NSF-HOTEL-PAN-FULL-4IN", w: 0.53, d: 0.325, h: 0.1 } as const;
const PAN6 = { id: "NSF-HOTEL-PAN-FULL-6IN", w: 0.53, d: 0.325, h: 0.15 } as const;
const TONGS = { id: "NSF-TONGS-12IN", w: 0.055, d: 0.305, h: 0.038 } as const;
const STEAK_ID = "ARCH-FOOD-STEAK-RIBEYE";
/** A boneless short rib as it comes in the case, about 2.9 lb: long, a hand wide, a few fingers thick. */
const RIB = { w: 0.2, d: 0.088, h: 0.06 } as const;
const TOP = 0.914;
/** The main table: its right end (seen from the front) at x = 0.65, the cook's side at z = -0.381. */
const TABLE_X1 = 0.65;
const TABLE_Z0 = -TABLE.d / 2;
/** The side table, its long side along z at the cook's left, its front (the cook's side) at x = 0.40. */
const SIDE_X0 = 0.4;
const SIDE_Z0 = -1.62;
/** The board in front of the cook; the case at its left, the top cut off. */
const BOARD_X0 = -0.42;
const BOARD_Z1 = 0.106;
const BOARD_Y = TOP + BOARD.h;
const CASE = { x: 0.43, z: -0.19, L: 0.44, D: 0.36, H: 0.19, wall: 0.005 } as const;
/** The scale on the side table, its readout to the front; the pan seat at its middle. */
const SCALE_AT = V(0.62, TOP, -0.69);
const SCALE_TOP = TOP + SCALE.h;
/** The skillet behind the cook, its front to them across the aisle. */
const SK = { x: -1.15, z: -1.55 } as const;
const BED_Y = 0.68;
const RIM_Y = 0.905;
/** Where the cook stands: at the board, at the side table, at the skillet's front; the helper at the skillet. */
const AT_BOARD: XZ = [0, -0.6];
const AT_SCALE: XZ = [0.12, -0.69];
const AT_SPARE: XZ = [0.12, -1.3];
const AT_SKILLET: XZ = [-0.55, -1.22];
/** Further along the skillet's front, for the pieces at the far end of the row. */
const AT_SKILLET_L: XZ = [-0.75, -1.22];
const AT_HOLD: XZ = [0.0, -1.0];
const B_FROM: XZ = [-2.4, -0.69];
const AT_CLEAN: XZ = [-0.85, -0.69];
/** The clean 6 in pan waiting on the main table; the spare place for the raw pan on the side table. */
const CLEAN_AT = V(-0.85, TOP, -0.215);
const SPARE_AT = V(0.62, TOP, -1.3);
const TONGS_AT = V(0.55, TOP + 0.0275, -0.95);
/** The pieces: 14 to the case (each 40/14 lb raw), 7 to a panful. */
const N = 14;
const PER_PAN = 7;
const RAW_LB = CASE_LB / N;
const TRIMMED_LB = RAW_LB * (1 - TRIM);
/** Seconds: a piece from the case to the board, its trim, from the board to the pan. */
const MOVE_S = 1.3;
const CHOP_S = 1.9;
const DROP_S = 1.2;
const TIP_S = 3.4;
const LID_S = 2.3;
const BRAISE_S = 5.5;
const TONG_S = 1.7;
const WALK = 0.95;

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const headingOf = (from: XZ, to: XZ) => Math.atan2(to[0] - from[0], to[1] - from[1]);

let detailNow: 1 | 2 | null = null;
const roomDetail = (): 1 | 2 => (detailNow ??= Math.min(window.innerWidth, window.innerHeight) < 600 ? 1 : 2);
export function caseToPlatePieces(): readonly Piece[] {
  const d = roomDetail();
  return [
    [TABLE.id, TABLE, d],
    [SIDE.id, SIDE, d],
    [SKILLET.id, SKILLET, d],
    [SCALE.id, SCALE, d],
    [BOARD.id, BOARD, d],
    [PAN4.id, PAN4, d],
    [PAN6.id, PAN6, d],
    [STEAK_ID, RIB, d],
    [TONGS.id, TONGS, 1],
  ];
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The case, its top cut off: four printed walls and a floor of corrugated board.                                 */
/* ------------------------------------------------------------------------------------------------------------ */
function openCase(): THREE.Group {
  const g = new THREE.Group();
  const { L, D, H, wall } = CASE;
  const [sc, sg] = kraftCanvas(512, Math.round((512 * H) / L), 211);
  sg.fillStyle = "rgba(48,30,18,0.88)";
  sg.textBaseline = "middle";
  const name = ITEM.ribs.name.toUpperCase();
  sg.font = `700 ${Math.round(sc.height * 0.2)}px system-ui, sans-serif`;
  sg.fillText(name, 26, sc.height * 0.3);
  sg.font = `600 ${Math.round(sc.height * 0.12)}px system-ui, sans-serif`;
  sg.fillText(`BONELESS · ${CASE_LB} LB NET WT · RAW`, 26, sc.height * 0.55);
  sg.fillText("KEEP REFRIGERATED 28–40 °F", 26, sc.height * 0.76);
  const side = new THREE.MeshStandardMaterial({ map: texOf(sc), roughness: 0.92, metalness: 0 });
  const [ec] = kraftCanvas(256, Math.round((256 * H) / D), 212);
  const end = new THREE.MeshStandardMaterial({ map: texOf(ec), roughness: 0.92, metalness: 0 });
  const [ic] = kraftCanvas(256, 256, 213);
  const inner = new THREE.MeshStandardMaterial({ map: texOf(ic), roughness: 0.95, metalness: 0, color: 0xd9c2a5 });
  // Each wall a thin box, its outer face printed, its inner face and cut edge plain board.
  const wallMats = (outer: THREE.Material) => [inner, inner, inner, inner, outer, inner];
  const add = (geo: THREE.BufferGeometry, mats: THREE.Material[] | THREE.Material, x: number, y: number, z: number, ry = 0) => {
    const m = new THREE.Mesh(geo, mats);
    m.position.set(x, y, z);
    m.rotation.y = ry;
    m.castShadow = true;
    m.receiveShadow = true;
    g.add(m);
  };
  add(new THREE.BoxGeometry(L, wall, D), inner, 0, wall / 2, 0);
  const long = new THREE.BoxGeometry(L, H, wall);
  add(long, wallMats(side), 0, H / 2, D / 2 - wall / 2);
  add(long, wallMats(side), 0, H / 2, -D / 2 + wall / 2, Math.PI);
  const short = new THREE.BoxGeometry(D - 2 * wall, H, wall);
  add(short, wallMats(end), L / 2 - wall / 2, H / 2, 0, Math.PI / 2);
  add(short, wallMats(end), -L / 2 + wall / 2, H / 2, 0, -Math.PI / 2);
  // The film the meat is packed in, folded back over the rim.
  const film = new THREE.MeshPhysicalMaterial({ color: 0xf3efe8, roughness: 0.25, metalness: 0, transparent: true, opacity: 0.32, side: THREE.DoubleSide, depthWrite: false });
  for (const s of [1, -1]) {
    const f = new THREE.Mesh(new THREE.PlaneGeometry(L - 0.02, 0.07), film);
    f.position.set(0, H - 0.03, s * (D / 2 - wall - 0.004));
    f.rotation.y = s > 0 ? Math.PI : 0;
    g.add(f);
  }
  return g;
}

/** A scrap of the trim: silverskin and hard fat, flat and ragged. */
function scrapGeometry(seed: number): THREE.BufferGeometry {
  const g = new THREE.IcosahedronGeometry(1, 2);
  const p = g.attributes.position as THREE.BufferAttribute;
  let s = seed * 7919 + 13;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const k = [r(), r(), r()];
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    const y = p.getY(i);
    const z = p.getZ(i);
    const n = 1 + 0.25 * Math.sin(5 * x + 9 * k[0]!) * Math.cos(4 * z + 7 * k[1]!) + 0.12 * Math.sin(11 * y + k[2]!);
    p.setXYZ(i, x * 0.032 * n, Math.max(-0.2, y) * 0.0065 * n + 0.0013, z * 0.016 * n);
  }
  g.computeVertexNormals();
  return g;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Arms by hand: a grip held at a world frame, and the trunk leaning to reach it.                                 */
/* ------------------------------------------------------------------------------------------------------------ */
function dirToBody(v: V3, yaw: number, out = V()): V3 {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return out.set(c * v.x - s * v.z, v.y, s * v.x + c * v.z);
}
/**
 * Arm i (0 left, 1 right) to a grip at a world frame, at weight w: a tool's (handle axis `axis`, its top `b`) or a
 * bar's (its axis toward the thumb, the palm's facing `b`). Where the routine already has that arm in the same kind
 * of grip (the knife hand chopping, both hands on a carried pan), it blends from that grip to this one; otherwise
 * from the arm at rest.
 */
export function hold(st: Staff, p: BodyPose, i: 0 | 1, w: number, kind: "tool" | "bar", at: V3, axis: V3, b: V3, radius: number, close: number, rest: V3 | null): void {
  if (w <= 1e-3) return;
  const A = p.arms[i];
  const yaw = st.placement.yaw;
  const pos = st.toBody(at, V());
  if (A.ik <= 0.01 && rest) {
    // From (or back to) the hand where it hangs: the grip slides there as the weight goes, the arm still reaching for
    // it, and lets go only when it is nearly there (a fading reach to a far target can swing the elbow round).
    pos.lerpVectors(st.toBody(rest, V()), pos, w);
    w = smooth(0, 0.3, w);
  }
  const a = dirToBody(axis, yaw).normalize();
  const bb = dirToBody(b, yaw).normalize();
  if (A.ik > 0.01 && A.grip === kind && w < 1) {
    A.pos.lerp(pos, w);
    A.a.lerp(a, w).normalize();
    A.b.lerp(bb, w).normalize();
    A.ik = lerp(A.ik, 1, w);
    A.close = lerp(A.close, close, w);
    A.radius = lerp(A.radius, radius, w);
    if (w < 0.5) return;
  } else {
    A.ik = w;
    A.pos.copy(pos);
    A.a.copy(a);
    A.b.copy(bb);
    A.close = close;
    A.radius = radius;
  }
  A.grip = kind;
  A.roll = kind === "bar" ? 0.5 : 0;
  A.spinMax = 0;
  A.shape = kind;
  if (kind === "bar") A.pole.set(i === 0 ? 0.55 : -0.55, -0.8, -0.25).normalize();
  else A.pole.set(i === 0 ? 0.6 : -0.6, -0.75, -0.25).normalize();
}
/** Lean the trunk toward a far reach: forward (and to the side) by as much as the hand is beyond an easy reach. */
export function leanFor(st: Staff, p: BodyPose, i: 0 | 1, at: V3, w: number): void {
  const b = st.toBody(at, V());
  const sx = i === 0 ? 0.19 : -0.19;
  const s = st.B.s;
  const dx = b.x - sx * s;
  const dz = b.z - 0.04 * s;
  const dy = b.y - 1.42 * s;
  const d = Math.hypot(dx, dy, dz);
  const over = Math.max(0, d - 0.5 * s);
  const fwd = clamp(over * 1.3, 0, 0.42) * clamp(dz / Math.max(0.05, Math.hypot(dx, dz)), 0, 1);
  p.flex += w * fwd;
  p.side += w * clamp(-dx * over * 1.2, -0.18, 0.18);
  // Turning the trunk toward a reach well off to the side (twist to the left positive; the body's left is +x).
  const az = Math.atan2(b.x, b.z);
  p.twist += w * clamp(Math.sign(az) * Math.max(0, Math.abs(az) - 0.55) * 0.6, -0.45, 0.45);
  p.pelvis.z -= w * 0.05 * fwd;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The film.                                                                                                       */
/* ------------------------------------------------------------------------------------------------------------ */
/** A piece's pose: its bottom middle and its long side's heading (the turn of the piece about y). */
interface PPose {
  p: V3;
  yaw: number;
}
type Act =
  /** A piece in arm `side`'s fist from one place to another. */
  | { kind: "move"; side: 0 | 1; t0: number; t1: number; piece: number; from: PPose; to: PPose; knifeReady: boolean }
  /** The knife held ready over the board, its tip just off it. */
  | { kind: "ready"; t0: number; t1: number }
  /** The left hand holding a piece steady on the board while the knife trims its other end. */
  | { kind: "guide"; t0: number; t1: number }
  | { kind: "knifeDown"; t0: number; t1: number }
  | { kind: "knifeUp"; t0: number; t1: number }
  | { kind: "tongsUp"; t0: number; t1: number }
  /** The panful tipped into the skillet over its far edge, the pieces sliding out to their places on the bed. */
  | { kind: "tip"; t0: number; t1: number; batch: number }
  | { kind: "lid"; t0: number; t1: number; from: number; to: number }
  /** A piece in the tongs from the skillet to the held pan. */
  | { kind: "tong"; t0: number; t1: number; piece: number };

/** A stretch of the film: from routine second r0 to r1 played at `speed` routine seconds a film second. */
interface Lapse {
  r0: number;
  r1: number;
  speed: number;
}

export function mountCaseToPlateLab(root: HTMLElement): void {
  const mountT0 = performance.now();
  const stageEl = root.querySelector<HTMLElement>("[data-cp-stage]");
  const canvas = root.querySelector<HTMLCanvasElement>("[data-cp-canvas]");
  if (!stageEl || !canvas) return;
  const maybeRenderer = createStudioRenderer(canvas, false);
  if (!maybeRenderer) return;
  const renderer = maybeRenderer;
  renderer.toneMappingExposure = 1.0;
  const phone = window.matchMedia("(max-width: 720px)").matches;
  const detail = roomDetail();

  const scene = new THREE.Scene();
  scene.background = backdrop();
  scene.fog = new THREE.Fog(0x151510, 9, 18);
  scene.environment = studioEnvironment(renderer);
  scene.environmentIntensity = 0.6;
  const lights = studioLights(scene, new THREE.Vector3(0, 0.9, -0.7), 3.4, phone ? 1024 : 2048);
  lights.key.position.set(-1.8, 6.4, 4.2);
  lights.key.intensity = 1.5;
  lights.key.shadow.normalBias = 0.02;
  lights.rim.position.set(3.0, 3.6, -3.6);
  lights.rim.intensity = 0.55;
  lights.hemi.intensity = 0.5;
  {
    const floor = tilePlane(12, 8);
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(0, 0, -0.6);
    scene.add(floor);
  }
  const place = (m: Model, x: number, z: number, ry = 0, y = 0) => {
    m.group.position.set(x, y, z);
    m.group.rotation.y = ry;
    scene.add(m.group);
    return m;
  };
  // The main table turned to the cook behind it; the side table's front to the cook's left; the skillet's front to the aisle.
  place(buildFixture(TABLE.id, TABLE, detail), TABLE_X1, TABLE_Z0, Math.PI);
  place(buildFixture(SIDE.id, SIDE, detail), SIDE_X0, SIDE_Z0, -Math.PI / 2);
  const skillet = place(buildFixture(SKILLET.id, SKILLET, detail), SK.x, SK.z);
  const board = place(buildFixture(BOARD.id, BOARD, detail), BOARD_X0, BOARD_Z1, 0, TOP);
  void board;
  const scale = place(buildFixture(SCALE.id, SCALE, detail), SCALE_AT.x - SCALE.w / 2, SCALE_AT.z + SCALE.d / 2, 0, TOP);
  // Set to pounds, as the kitchen's invoices and recipes are.
  scale.hooks.set?.("unit", 1);
  const caseG = openCase();
  caseG.position.set(CASE.x, TOP, CASE.z);
  scene.add(caseG);

  // The pans: built in their fixture frame, held by a frame at the rim's middle (as the item socket carries them).
  const panAt = (spec: typeof PAN4 | typeof PAN6) => {
    const m = buildFixture(spec.id, spec, detail);
    m.hooks.set?.("fill", 0);
    const holder = new THREE.Group();
    const tip = new THREE.Group();
    holder.add(tip);
    m.group.position.set(-spec.w / 2, -spec.h, spec.d / 2);
    tip.add(m.group);
    return { m, holder, tip, spec };
  };
  const rawPan = panAt(PAN4);
  const cleanPan = panAt(PAN6);
  /** A pan resting on the scale's platter (its rim h over it, on its middle), wherever its holder is parented. */
  const platterP = V();
  const onPlatter = (holder: THREE.Object3D, h: number) => {
    holder.getWorldPosition(platterP);
    return Math.abs(platterP.y - (SCALE_TOP + h)) < 0.004 && Math.hypot(platterP.x - SCALE_AT.x, platterP.z - SCALE_AT.z) < 0.03;
  };
  /** A pan at rest: its rim's middle over a base at (x, y, z), its long side along x (turn 0) or z (turn pi/2). */
  const rest = (pan: typeof rawPan, base: V3, turn: number) => {
    if (pan.holder.parent !== scene) scene.add(pan.holder);
    pan.holder.position.set(base.x, base.y + pan.spec.h, base.z);
    pan.holder.rotation.set(0, turn, 0);
  };

  // The tools: the knife in the cook's hand at the start, the tongs on the side table.
  const knife = makeTool("knife");
  const tongsM = buildFixture(TONGS.id, TONGS, 1);
  const tongs = new THREE.Group();
  // Their hinge end in the fist (the lock ring at the heel of the hand), the cups 0.235 m on along the grip axis (+z).
  tongsM.group.rotation.y = Math.PI;
  tongsM.group.position.set(0.0275, -0.019, -0.04);
  tongs.add(tongsM.group);
  const TONG_TIP = 0.235;
  // The skillet's lid: its handle in the lid's frame, from where it is with the lid shut.
  const lidJ = skillet.joints.get("lid_hinge") ?? null;
  skillet.hooks.set?.("lid", 0);
  scene.updateMatrixWorld(true);
  const handleLocal = V(0.6095, 0.944, -0.08).applyMatrix4(skillet.group.matrixWorld);
  if (lidJ) handleLocal.applyMatrix4(lidJ.matrixWorld.clone().invert());
  const LID_OPEN = 0.6;
  const handleAt = (out: V3) => {
    if (!lidJ) return out.set(SK.x + 0.6095, 0.944, SK.z - 0.08);
    lidJ.updateWorldMatrix(true, false);
    return out.copy(handleLocal).applyMatrix4(lidJ.matrixWorld);
  };
  // The juice the braise gives up: a sheet on the bed, inside its walls.
  const juice = (() => {
    const w = 1.02 - 0.09 - 0.02;
    const d = 0.76 - 0.14 - 0.02;
    const r = 0.035;
    const sh = new THREE.Shape();
    sh.moveTo(-w / 2 + r, -d / 2);
    sh.lineTo(w / 2 - r, -d / 2);
    sh.quadraticCurveTo(w / 2, -d / 2, w / 2, -d / 2 + r);
    sh.lineTo(w / 2, d / 2 - r);
    sh.quadraticCurveTo(w / 2, d / 2, w / 2 - r, d / 2);
    sh.lineTo(-w / 2 + r, d / 2);
    sh.quadraticCurveTo(-w / 2, d / 2, -w / 2, d / 2 - r);
    sh.lineTo(-w / 2, -d / 2 + r);
    sh.quadraticCurveTo(-w / 2, -d / 2, -w / 2 + r, -d / 2);
    const g = new THREE.ShapeGeometry(sh, 6);
    g.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(g, new THREE.MeshPhysicalMaterial({ color: 0x5b2a12, roughness: 0.12, metalness: 0, clearcoat: 0.6, clearcoatRoughness: 0.15, transparent: true, opacity: 0.9 }));
    m.position.set(SK.x + (0.09 + 1.02) / 2, BED_Y, SK.z - (0.14 + 0.76) / 2);
    m.receiveShadow = true;
    m.visible = false;
    scene.add(m);
    return { m, area: w * d };
  })();

  // The pieces: one built, the rest its copies (they braise together, so one set of materials browns them all).
  const steak = buildFixture(STEAK_ID, RIB, detail);
  const pieces = Array.from({ length: N }, (_, i) => {
    const holder = new THREE.Group();
    const body = new THREE.Group();
    const g = i === 0 ? steak.group : steak.group.clone();
    g.position.set(-RIB.w / 2, 0, RIB.d / 2);
    body.add(g);
    holder.add(body);
    scene.add(holder);
    return { holder, body };
  });
  const scraps = Array.from({ length: N }, (_, i) => {
    const m = new THREE.Mesh(scrapGeometry(i + 1), new THREE.MeshStandardMaterial({ color: i % 3 ? 0xeedfd2 : 0xe3c9bd, roughness: 0.55, metalness: 0 }));
    m.castShadow = true;
    m.receiveShadow = true;
    m.visible = false;
    scene.add(m);
    return m;
  });

  /* ---------------------------------------------------------------------------------------------------------- */
  /* Places for the pieces.                                                                                      */
  /* ---------------------------------------------------------------------------------------------------------- */
  // In the case and on the board: long side along x, the steak's own +x to the cook's right (-x), the way a left
  // fist's thumb points across a piece it lifts. Stacked a raw piece's thickness apart.
  const ACROSS = Math.PI;
  const LAYER = RIB.h / 1.105 + 0.002;
  /** A piece's length and thickness as the braise shrinks it (s 0 raw, up to 0.3): shorter, and thicker. */
  const ribLen = (s: number) => RIB.w * (1 - 0.45 * s);
  const ribThick = (s: number) => (RIB.h / 1.105) * (1 + 0.35 * s);
  const CASE_SLOTS: [number, number, number][] = [];
  for (let l = 2; l >= 0; l--) for (const c of [0, 1]) for (const r of [0, 1, 2]) CASE_SLOTS.push([c, r, l]);
  // The case holds 14 of its 18 places, taken from the top: piece 0 is the top layer's.
  const inCase = (k: number): PPose => {
    const [c, r, l] = CASE_SLOTS[CASE_SLOTS.length - N + k] ?? [0, 0, 0];
    return { p: V(CASE.x + (c - 0.5) * (RIB.w + 0.008), TOP + CASE.wall + l * LAYER, CASE.z + (r - 1) * (RIB.d + 0.012)), yaw: ACROSS + (((k * 37) % 7) - 3) * 0.012 };
  };
  const ON_BOARD: PPose = { p: V(-0.09, BOARD_Y, -0.2), yaw: ACROSS };
  /** In the raw pan, in its own frame (rim middle, long side along x): across it, four below and three on top. */
  const panLocal = (k: number): PPose => {
    const j = k % PER_PAN;
    const top = j >= 4;
    const s = top ? j - 4 + 0.5 : j;
    return { p: V((s - 1.5) * 0.105, -PAN4.h + 0.003 + (top ? LAYER : 0), ((j * 7) % 3 - 1) * 0.008), yaw: Math.PI / 2 + (((j * 5) % 3) - 1) * 0.03 };
  };
  /** The same place in the world, the pan at rest on the scale (its long side along z). */
  const inPan = (k: number): PPose => {
    const l = panLocal(k);
    return { p: V(SCALE_AT.x + l.p.z, SCALE_TOP + PAN4.h + l.p.y, SCALE_AT.z - l.p.x), yaw: l.yaw + Math.PI / 2 };
  };
  /** On the skillet's bed along its front, the first panful side by side, the second on top of it; each piece's place
   *  by where it slides off the pan's lip (so none cross on the way down). */
  const BED_SLOT = [6, 4, 2, 0, 5, 3, 1];
  const bedX = (slot: number, layer: number) => AT_SKILLET[0] - 0.27 + slot * 0.09 + layer * 0.045;
  const inBed = (k: number, shrinkF = 0): PPose => {
    const layer = Math.floor(k / PER_PAN);
    const slot = BED_SLOT[k % PER_PAN]!;
    return { p: V(bedX(slot, layer), BED_Y + layer * LAYER * (1 + 0.35 * shrinkF), SK.z - 0.34 - (slot % 2) * 0.02), yaw: Math.PI / 2 + (((k * 3) % 5) - 2) * 0.02 };
  };
  /** The order the tongs take them: the top layer's right four (from the near place), its left three and the bottom's
   *  (a step along), the bottom's right four (back). */
  const OUT_ORDER: { k: number; left: boolean }[] = [];
  {
    const at = (layer: number, slot: number) => layer * PER_PAN + BED_SLOT.indexOf(slot);
    for (const s of [6, 5, 4, 3]) OUT_ORDER.push({ k: at(1, s), left: false });
    for (const s of [2, 1, 0]) OUT_ORDER.push({ k: at(1, s), left: true });
    for (const s of [2, 1, 0]) OUT_ORDER.push({ k: at(0, s), left: true });
    for (const s of [6, 5, 4, 3]) OUT_ORDER.push({ k: at(0, s), left: false });
  }
  const outIndex = new Map(OUT_ORDER.map((o, n) => [o.k, n]));
  /** In the held pan (its own frame, long side along x, the cook at its +x end): each piece along it, as the tongs
   *  set it down pointing away from the cook; three side by side at the cook's end, three beyond, then a layer up,
   *  each resting on the one under it as thick as the braise has left them (s). */
  const heldLocal = (n: number, s: number): PPose => {
    const i = n % 6;
    return { p: V(i < 3 ? 0.095 : -0.095, -PAN6.h + 0.003 + Math.floor(n / 6) * (ribThick(s) + 0.002), ((i % 3) - 1) * 0.083), yaw: Math.PI };
  };

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The cooks and their routines.                                                                               */
  /* ---------------------------------------------------------------------------------------------------------- */
  const cookA = makeStaff("p50", phone ? 1 : 2, { seed: 41, apron: 0x31404a, sleeves: "rolled" });
  const cookB = makeStaff("p05", phone ? 1 : 2, { seed: 58, apron: 0x5a3b33, sleeves: "cuffed" });
  scene.add(cookA.group, cookB.group);

  const stepsA: RoutineStep[] = [];
  const pushA = (s: RoutineStep) => stepsA.push(s) - 1;
  const marksA: { at: number; act?: Act; lapse?: number; key?: string }[] = [];
  const mark = (i: number, o: Omit<(typeof marksA)[number], "at">) => marksA.push({ at: i, ...o });
  const panOpts = (at: V3, base: number): WorkOpts => ({ at, surfaceY: base, halfWidth: HOTEL_PAN.gripHalf });
  const carry: WorkOpts = { halfWidth: HOTEL_PAN.gripHalf };
  let yawA = 0;
  let hereA: XZ = AT_BOARD;
  const faceA = (y: number, carrying: boolean) => {
    if (Math.abs(Math.atan2(Math.sin(y - yawA), Math.cos(y - yawA))) > 0.02) pushA({ kind: "turn", yaw: y, upper: carrying ? "carry" : "free", opts: carrying ? carry : undefined });
    yawA = y;
  };
  const walkA = (to: XZ, carrying: boolean, end?: number) => {
    if (Math.hypot(to[0] - hereA[0], to[1] - hereA[1]) < 0.4) pushA({ kind: "shuffle", to, upper: carrying ? "carry" : "free", opts: carrying ? carry : undefined });
    else {
      const h = headingOf(hereA, to);
      faceA(h, carrying);
      pushA({ kind: "walk", path: [to], speed: carrying ? WALK * 0.85 : WALK, upper: carrying ? "carry" : "free", opts: carrying ? carry : undefined });
      yawA = h;
    }
    hereA = to;
    if (end !== undefined) faceA(end, carrying);
  };
  /** A stand of `dur` seconds that the acts given fill. */
  const actStep = (dur: number, ...xs: Act[]) => {
    const i = pushA({ kind: "stand", duration: dur });
    for (const a of xs) mark(i, { act: a });
    return i;
  };
  const A0 = { t0: 0, t1: 0 };
  const batch = (b: number) => {
    for (let j = 0; j < PER_PAN; j++) {
      const k = b * PER_PAN + j;
      const iM = actStep(MOVE_S, { kind: "move", side: 0, ...A0, piece: k, from: inCase(k), to: ON_BOARD, knifeReady: true }, { kind: "ready", ...A0 });
      if (j === 0) mark(iM, { lapse: 1, key: `trim${b}` });
      if (j === 2) mark(iM, { lapse: 3.2 });
      // The knife at the piece's right-hand end (as the cook sees it), the left hand holding its other end.
      const iC = pushA({ kind: "work", work: "chop", duration: CHOP_S, opts: { at: ON_BOARD.p.clone().add(V(-0.065, 0, 0)), surfaceY: BOARD_Y } });
      mark(iC, { key: `chop${k}`, act: { kind: "guide", ...A0 } });
      actStep(DROP_S, { kind: "move", side: 0, ...A0, piece: k, from: ON_BOARD, to: inPan(k), knifeReady: true }, { kind: "ready", ...A0 });
    }
    mark(actStep(1.0, { kind: "knifeDown", ...A0 }), { lapse: 1.5, key: `trip${b}` });
    walkA(AT_SCALE, false, Math.PI / 2);
    const pk = panOpts(V(SCALE_AT.x, SCALE_TOP + PAN4.h, SCALE_AT.z), SCALE_TOP);
    mark(pushA({ kind: "work", work: "pick", duration: panSeconds("pick", pk), opts: pk }), { key: `pick${b}` });
    walkA(AT_SKILLET, true, Math.PI);
    mark(pushA({ kind: "work", work: "carry", duration: TIP_S, opts: carry }), { act: { kind: "tip", ...A0, batch: b }, key: `tip${b}` });
    if (b === 0) {
      walkA(AT_SCALE, true, Math.PI / 2);
      const pl = panOpts(V(SCALE_AT.x, SCALE_TOP + PAN4.h, SCALE_AT.z), SCALE_TOP);
      mark(pushA({ kind: "work", work: "place", duration: panSeconds("place", pl), opts: pl }), { key: "back0" });
      walkA(AT_BOARD, false, 0);
      actStep(1.0, { kind: "knifeUp", ...A0 });
    } else {
      walkA(AT_SPARE, true, Math.PI / 2);
      const pl = panOpts(V(SPARE_AT.x, TOP + PAN4.h, SPARE_AT.z), TOP);
      mark(pushA({ kind: "work", work: "place", duration: panSeconds("place", pl), opts: pl }), { key: "spare" });
      mark(actStep(1.1, { kind: "tongsUp", ...A0 }), { key: "tongsUp" });
    }
  };
  batch(0);
  batch(1);
  walkA(AT_SKILLET, false, Math.PI);
  mark(actStep(LID_S, { kind: "lid", ...A0, from: LID_OPEN, to: 0 }), { key: "lidShut", lapse: 1 });
  mark(pushA({ kind: "stand", duration: BRAISE_S }), { key: "braise" });
  mark(actStep(LID_S, { kind: "lid", ...A0, from: 0, to: LID_OPEN }), { key: "lidOpen" });
  let atLeft = false;
  OUT_ORDER.forEach(({ k, left }, n) => {
    if (left !== atLeft) {
      walkA(left ? AT_SKILLET_L : AT_SKILLET, false);
      atLeft = left;
    }
    const iG = actStep(TONG_S, { kind: "tong", ...A0, piece: k });
    if (n === 0) mark(iG, { key: "out" });
    if (n === 2) mark(iG, { lapse: 3 });
  });
  mark(pushA({ kind: "stand", duration: 0.6 }), { key: "outDone", lapse: 1.3 });
  pushA({ kind: "stand", duration: 12 });
  const routineA = new Routine(cookA, { x: AT_BOARD[0], z: AT_BOARD[1], yaw: 0 }, stepsA, false);
  const T = routineA.stepTimes;
  const markOf = new Map(marksA.filter((x) => x.key).map((x) => [x.key!, x]));
  const keyT = (k: string) => {
    const m = markOf.get(k);
    if (!m) throw new Error(`case-to-plate: no moment "${k}"`);
    return T[m.at]!;
  };
  const keyEnd = (k: string) => T[markOf.get(k)!.at + 1]!;
  const acts: Act[] = [];
  for (const m of marksA) {
    if (!m.act) continue;
    m.act.t0 = T[m.at]!;
    m.act.t1 = T[m.at + 1]!;
    acts.push(m.act);
  }
  const lapses: Lapse[] = [];
  {
    const ls = marksA.filter((m) => m.lapse !== undefined).sort((a, b) => a.at - b.at);
    let r = 0;
    let sp = 1;
    for (const m of ls) {
      const t = T[m.at]!;
      if (t > r) lapses.push({ r0: r, r1: t, speed: sp });
      r = Math.max(r, t);
      sp = m.lapse!;
    }
    lapses.push({ r0: r, r1: routineA.duration, speed: sp });
  }

  // The helper: in from the left for the clean pan as the braise is opened, holding it for the tongs, onto the scale.
  const tOut = keyT("out");
  const tOutEnd = keyT("outDone");
  const B_PICK = 3;
  const buildB = (wait: number, hold: number) => {
    const s: RoutineStep[] = [{ kind: "stand", duration: wait }, { kind: "walk", path: [AT_CLEAN], speed: WALK }, { kind: "turn", yaw: 0 }];
    const pk = panOpts(V(CLEAN_AT.x, TOP + PAN6.h, CLEAN_AT.z), TOP);
    s.push({ kind: "work", work: "pick", duration: panSeconds("pick", pk), opts: pk });
    // Along behind the cook at the skillet, the pan clear of the table's edge and of their back, turned short of the side table.
    const via: XZ = [-0.2, AT_CLEAN[1]];
    s.push({ kind: "turn", yaw: Math.PI / 2, upper: "carry", opts: carry });
    s.push({ kind: "walk", path: [via], speed: WALK * 0.85, upper: "carry", opts: carry });
    s.push({ kind: "turn", yaw: Math.PI, upper: "carry", opts: carry });
    s.push({ kind: "shuffle", to: AT_HOLD, upper: "carry", opts: carry });
    const iHold = s.push({ kind: "work", work: "carry", duration: hold, opts: carry }) - 1;
    s.push({ kind: "shuffle", to: [-0.1, AT_SCALE[1]], upper: "carry", opts: carry });
    s.push({ kind: "turn", yaw: Math.PI / 2, upper: "carry", opts: carry });
    s.push({ kind: "shuffle", to: AT_SCALE, upper: "carry", opts: carry });
    const pl = panOpts(V(SCALE_AT.x, SCALE_TOP + PAN6.h, SCALE_AT.z), SCALE_TOP);
    const iPlace = s.push({ kind: "work", work: "place", duration: panSeconds("place", pl), opts: pl }) - 1;
    s.push({ kind: "stand", duration: 30 });
    return { routine: new Routine(cookB, { x: B_FROM[0], z: B_FROM[1], yaw: Math.PI / 2 }, s, false), iHold, iPlace };
  };
  let rb = buildB(0, 1);
  const waitB = Math.max(0, tOut - 0.8 - rb.routine.stepTimes[rb.iHold]!);
  rb = buildB(waitB, Math.max(1, tOutEnd + 0.3 - (rb.routine.stepTimes[rb.iHold]! + waitB)));
  const routineB = rb.routine;
  const TB = routineB.stepTimes;
  const tWalkB = TB[1]!;
  const tPickB = TB[B_PICK]!;
  const tHoldB = TB[rb.iHold]!;
  const tPlaceB = TB[rb.iPlace]!;
  const tPlacedB = TB[rb.iPlace + 1]!;
  const tEnd = tPlacedB + 3.5;

  /** Routine seconds at film second f; film seconds at routine second r; the film's length. */
  const filmLen = lapses.reduce((a, l) => a + Math.max(0, Math.min(l.r1, tEnd) - l.r0) / l.speed, 0);
  const routineAt = (f: number): number => {
    let left = f;
    for (const l of lapses) {
      const r1 = Math.min(l.r1, tEnd);
      if (r1 <= l.r0) break;
      const d = (r1 - l.r0) / l.speed;
      if (left <= d) return l.r0 + left * l.speed;
      left -= d;
    }
    return tEnd;
  };
  const filmAtR = (r: number): number => {
    let f = 0;
    for (const l of lapses) {
      const r1 = Math.min(l.r1, tEnd);
      if (r <= r1) return f + Math.max(0, r - l.r0) / l.speed;
      f += Math.max(0, r1 - l.r0) / l.speed;
    }
    return f;
  };

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The numbers.                                                                                                */
  /* ---------------------------------------------------------------------------------------------------------- */
  let yieldF: number = BRAISE.mean;
  /** The portion slider's tenth of an ounce, as the portion: the plan's own figure when it is on it. */
  const portionOf = (v: number) => (Math.abs(v - planOz()) < 0.05 ? planOz() : clamp(v, 5, 10));
  let portion = planOz();
  /** How far the pieces contract across and thicken for a yield: none if all were kept, the model's most at USDA's least. */
  const shrinkOf = (y: number) => clamp((0.3 * (1 - y)) / (1 - BRAISE.min), 0, 0.3);

  /* ---------------------------------------------------------------------------------------------------------- */
  /* Showing a moment.                                                                                           */
  /* ---------------------------------------------------------------------------------------------------------- */
  const UP = V(0, 1, 0);
  const tmpM = new THREE.Matrix4();
  const tmpV = V();
  const tmpQ = new THREE.Quaternion();
  const tmpS = V(1, 1, 1);
  const setLocal = (o: THREE.Object3D, parent: THREE.Object3D, pp: PPose) => {
    if (o.parent !== parent) parent.add(o);
    o.position.copy(pp.p);
    o.rotation.set(0, pp.yaw, 0);
  };
  const setWorld = (k: number, pp: PPose) => setLocal(pieces[k]!.holder, scene, pp);
  /** A piece in a fist (grip frame: its long side along +z, its middle at the grip). */
  const inFist = (k: number, hand: THREE.Object3D) => {
    const h = pieces[k]!.holder;
    if (h.parent !== hand) hand.add(h);
    h.position.set(0, -RIB.h / 2 / 1.105, 0);
    h.rotation.set(0, -Math.PI / 2, 0);
  };
  /** The tongs: pitched down along a level heading, steeply to reach over the skillet's front wall, flatter as they
   *  swing a piece across to the held pan (and turn to point along it); a piece in them held by its near end, level. */
  const TONG_PITCH_IN = 0.95;
  const TONG_PITCH_OUT = 0.55;
  const tongSwing = (u: number) => smooth(0.4, 0.68, u);
  const tongPitch = (u: number) => lerp(TONG_PITCH_IN, TONG_PITCH_OUT, tongSwing(u));
  const hL = V();
  const upL = V();
  const inTongsM = new THREE.Matrix4();
  const inTongs = (k: number, s: number, pitch: number) => {
    const h = pieces[k]!.holder;
    if (h.parent !== tongs) tongs.add(h);
    hL.set(0, Math.sin(pitch), Math.cos(pitch));
    upL.set(0, Math.cos(pitch), -Math.sin(pitch));
    h.position.set(0, 0, TONG_TIP).addScaledVector(hL, ribLen(s) / 2 - 0.03).addScaledVector(upL, -ribThick(s) / 2);
    h.quaternion.setFromRotationMatrix(inTongsM.makeBasis(hL, upL, V(-1, 0, 0)));
  };
  const tongFrame = (heading: V3, pitch: number, axis: V3, up: V3) => {
    axis.copy(heading).setY(0).normalize().multiplyScalar(Math.cos(pitch)).add(V(0, -Math.sin(pitch), 0)).normalize();
    up.copy(UP).addScaledVector(axis, -axis.y).normalize();
  };
  /** The held pan's long side, level, pointing away from the cook at the skillet: the way a piece lies in it. */
  const panAway = (out = V()) => out.set(-1, 0, 0).transformDirection(cleanPan.holder.matrixWorld).setY(0).normalize();
  /** Where the tongs' tip is (and which way they point, how steeply) u of the way through taking piece k out. */
  const tongAt = (k: number, u: number, s: number) => {
    const bed = inBed(k, s);
    const hIn = axisOf(bed.yaw);
    const hOut = panAway();
    const L2 = ribLen(s) / 2 - 0.03;
    const from = V().copy(bed.p).add(V(0, ribThick(s) / 2, 0)).addScaledVector(hIn, -L2);
    const slot = heldLocal(outIndex.get(k)!, s);
    const to = slot.p.clone().add(V(0, ribThick(s) / 2 + 0.012, 0)).applyMatrix4(cleanPan.holder.matrixWorld).addScaledVector(hOut, -L2);
    const kk = smooth(0.36, 0.72, u);
    const tip = V().lerpVectors(from, to, kk);
    tip.y += Math.sin(Math.PI * kk) * 0.14 + (u < 0.36 ? 0.06 * (1 - smooth(0.1, 0.32, u)) : 0) + (u > 0.72 ? 0.07 * smooth(0.74, 1, u) : 0);
    // The heading turns the short way round from along the piece in the bed to along the pan.
    const a0 = Math.atan2(hIn.x, hIn.z);
    const da = Math.atan2(Math.sin(Math.atan2(hOut.x, hOut.z) - a0), Math.cos(Math.atan2(hOut.x, hOut.z) - a0));
    const ang = a0 + da * tongSwing(u);
    return { tip, heading: V(Math.sin(ang), 0, Math.cos(ang)), pitch: tongPitch(u) };
  };
  /** A piece's long side as a world direction, from its turn. */
  const axisOf = (yaw: number, out = V()) => out.set(Math.cos(yaw), 0, -Math.sin(yaw));
  const gripOf = (pp: PPose, out = V()) => out.copy(pp.p).add(V(0, RIB.h / 2 / 1.105, 0));
  /** The knife held ready over the board, and lying on it (on its side, spine to the cook's left). */
  const ortho = (axis: V3, up: V3) => up.addScaledVector(axis, -up.dot(axis)).normalize();
  const KNIFE_READY = { at: V(-0.16, BOARD_Y + 0.1, -0.29), axis: V(0.08, -Math.sin(0.25), 1).normalize(), up: V(0, 1, 0) };
  ortho(KNIFE_READY.axis, KNIFE_READY.up);
  const KNIFE_REST = { at: V(-0.33, BOARD_Y + 0.0105, -0.24), axis: V(0, 0, 1), up: V(1, 0, 0) };
  const TONGS_REST = { at: TONGS_AT.clone(), axis: V(1, 0, 0), up: V(0, 0, 1) };
  const frameM = (f: { at: V3; axis: V3; up: V3 }) => new THREE.Matrix4().makeBasis(f.up.clone().cross(f.axis), f.up, f.axis).setPosition(f.at);
  const knifeRestM = frameM(KNIFE_REST);
  const tongsRestM = frameM(TONGS_REST);
  const lay = (o: THREE.Object3D, m: THREE.Matrix4) => {
    if (o.parent !== scene) scene.add(o);
    m.decompose(o.position, o.quaternion, o.scale);
  };
  const toHand = (o: THREE.Object3D, hand: THREE.Object3D) => {
    if (o.parent !== hand) hand.add(o);
    o.position.set(0, 0, 0);
    o.quaternion.identity();
    o.scale.set(1, 1, 1);
  };
  /** The tipping pan's frame in the item frame at act fraction u: out over the rim, the near side lifted about the
   *  far edge till it pours, held, back level, back in. */
  const tipAt = (u: number, pos: V3, quat: THREE.Quaternion) => {
    const out = smooth(0, 0.2, u) * (1 - smooth(0.82, 1, u));
    const th = 1.85 * smooth(0.16, 0.5, u) * (1 - smooth(0.66, 0.86, u));
    // About the far bottom edge, as a pan rolls over a rim: that edge stays where the reach out put it.
    const edge = V(0, -PAN4.h, PAN4.d / 2);
    quat.setFromAxisAngle(V(1, 0, 0), th);
    pos.set(0, -0.02 * out, 0.2 * out).add(edge.clone().sub(edge.clone().applyQuaternion(quat)));
    return out;
  };
  const tipGo = (j: number) => 0.3 + 0.03 * (j >= 4 ? j - 4 : j + 3);
  const TIP_FALL = 0.1;

  // The state each frame: the cooks posed by their routines, then hands, props and pieces by the acts.
  let shown = { r: -1, phase: "", reading: 0 };
  let poseBuf: BodyPose | null = null;
  const actOf = <K extends Act["kind"]>(kind: K, pred: (a: Extract<Act, { kind: K }>) => boolean = () => true) => acts.find((a): a is Extract<Act, { kind: K }> => a.kind === kind && pred(a as Extract<Act, { kind: K }>));
  const movesOf = acts.filter((a): a is Extract<Act, { kind: "move" }> => a.kind === "move");
  const tipOf = [0, 1].map((b) => actOf("tip", (a) => a.batch === b)!);
  const tongOf = new Map(acts.filter((a): a is Extract<Act, { kind: "tong" }> => a.kind === "tong").map((a) => [a.piece, a]));
  const knifeDowns = acts.filter((a) => a.kind === "knifeDown");
  const knifeUp = actOf("knifeUp")!;
  const tongsUp = actOf("tongsUp")!;
  const half = (a: { t0: number; t1: number }, f = 0.5) => a.t0 + f * (a.t1 - a.t0);
  /** Each piece's two hand moves. */
  const moveOf = Array.from({ length: N }, (_, k) => movesOf.filter((a) => a.piece === k));
  /** The tongs close on a piece over this part of taking it out, and open over this (fractions of the step). */
  const GRAB = [0.3, 0.37] as const;
  const LET_GO = [0.72, 0.78] as const;
  const easeA = new THREE.Matrix4();
  const easeB = new THREE.Matrix4();
  const easeP = V();
  const easeP2 = V();
  const easeQ = new THREE.Quaternion();
  const easeQ2 = new THREE.Quaternion();
  const easeS = V();
  const braiseOn = half(actOf("lid", (a) => a.to === 0)!, 0.8);
  const braiseEnd = keyEnd("braise");
  const pick0 = keyT("pick0");
  const back0End = keyEnd("back0");
  const pick1 = keyT("pick1");
  const spareEnd = keyEnd("spare");

  /** What each arm is asked for this frame: a grip at a world frame, at a weight. */
  interface Want {
    w: number;
    at: V3;
    axis: V3;
    up: V3;
    radius: number;
    close: number;
    bar: boolean;
  }
  const wants: [Want[], Want[]] = [[], []];
  const restHand: [V3, V3] = [V(), V()];
  const want = (i: 0 | 1, w: number, at: V3, axis: V3, up: V3, radius: number, close = 1, bar = false) => {
    if (w > 1e-3) wants[i].push({ w, at: at.clone(), axis: axis.clone(), up: up.clone(), radius, close, bar });
  };
  function show(r: number): void {
    const y = yieldF;
    const sh = shrinkOf(y);
    routineA.apply(Math.min(r, routineA.duration));
    // Where the hands are as the routine has them, before any reach below.
    cookA.group.updateMatrixWorld(true);
    cookA.hand("L").getWorldPosition(restHand[0]);
    cookA.hand("R").getWorldPosition(restHand[1]);
    cookB.group.visible = r >= tWalkB - 0.05;
    routineB.apply(Math.min(r, routineB.duration));
    let q: BodyPose | null = null;
    const pose = () => (q ??= copyPose((poseBuf ??= newPose()), cookA.current));
    const hR = cookA.hand("R");
    const hLft = cookA.hand("L");
    // The pans: the raw one on the scale, in A's hands from a pick to the next place, on the spare place at the end;
    // the clean one on the main table, in B's hands from the pick to the place, then on the scale.
    const rawHeld = (r >= pick0 && r < back0End) || (r >= pick1 && r < spareEnd);
    if (rawHeld) setLocal(rawPan.holder, cookA.item, { p: V(), yaw: 0 });
    else if (r >= spareEnd) rest(rawPan, V(SPARE_AT.x, TOP, SPARE_AT.z), Math.PI / 2);
    else rest(rawPan, V(SCALE_AT.x, SCALE_TOP, SCALE_AT.z), Math.PI / 2);
    rawPan.tip.position.set(0, 0, 0);
    rawPan.tip.quaternion.identity();
    if (r >= tPickB && r < tPlacedB) setLocal(cleanPan.holder, cookB.item, { p: V(), yaw: 0 });
    else if (r >= tPlacedB) rest(cleanPan, V(SCALE_AT.x, SCALE_TOP, SCALE_AT.z), Math.PI / 2);
    else rest(cleanPan, CLEAN_AT, 0);
    // The braise: browning, the pieces contracting across and thickening, the juice they give up.
    const cookedK = smooth(braiseOn, braiseEnd, r);
    // The inside comes up to the braise's heat in its first hour, so the cut sides go from raw red to grey-brown early.
    steak.hooks.set?.("core", 3 + 89 * (Math.round(smooth(0, 0.35, cookedK) * 8) / 8));
    steak.hooks.set?.("browning", 0.06 + 0.74 * (Math.round(cookedK * 30) / 30));
    const s = sh * cookedK;
    for (const p of pieces) p.body.scale.set(1 - 0.45 * s, 1 + 0.35 * s, 1 - 0.45 * s);
    const ch = caseChain(y, portion);
    const litres = ((ch.water + ch.fat) * 0.85 * 0.4536) / 0.98;
    juice.m.visible = cookedK > 0.02;
    juice.m.position.y = BED_Y + Math.max(0.0008, (litres / 1000 / juice.area) * cookedK);
    // Where each piece is, by the acts' times; the acts under way below move the ones in hand or falling.
    cleanPan.holder.updateWorldMatrix(true, false);
    let inPanNow = 0;
    const easeIn: { k: number; f: number; other: () => void }[] = [];
    for (let k = 0; k < N; k++) {
      const [m0, m1] = moveOf[k]!;
      const tip = tipOf[Math.floor(k / PER_PAN)]!;
      const tg = tongOf.get(k)!;
      if (!m0 || !m1) continue;
      if (r < half(m0, 0.32)) setWorld(k, inCase(k));
      else if (r < half(m0, 0.82)) inFist(k, hLft);
      else if (r < half(m1, 0.32)) setWorld(k, ON_BOARD);
      else if (r < half(m1, 0.82)) inFist(k, hLft);
      else if (r < tip.t0) {
        setLocal(pieces[k]!.holder, rawPan.tip, panLocal(k));
        inPanNow++;
      } else if (r < half(tg, GRAB[0])) setWorld(k, inBed(k, s));
      else if (r < half(tg, LET_GO[1])) {
        // In the tongs; easing into them as they close, and out of them into its place as they open (below, once the
        // hand is where it ends up this frame).
        const u = (r - tg.t0) / (tg.t1 - tg.t0);
        inTongs(k, s, tongPitch(u));
        if (u < GRAB[1]) easeIn.push({ k, f: smooth(GRAB[0], GRAB[1], u), other: () => setWorld(k, inBed(k, s)) });
        else if (u >= LET_GO[0]) easeIn.push({ k, f: 1 - smooth(LET_GO[0], LET_GO[1], u), other: () => setLocal(pieces[k]!.holder, cleanPan.holder, heldLocal(outIndex.get(k)!, s)) });
      } else setLocal(pieces[k]!.holder, cleanPan.holder, heldLocal(outIndex.get(k)!, s));
      // Its trim, left at the board's far side as the chop ends.
      const sc = scraps[k]!;
      sc.visible = r >= keyT(`chop${k}`) + CHOP_S * 0.85;
      if (sc.visible) {
        sc.position.set(-0.15 + ((k * 0.37) % 0.13), BOARD_Y + 0.0012 + Math.floor(k / 5) * 0.004, 0.015 + ((k * 0.53) % 0.07));
        sc.rotation.y = k * 1.7;
      }
    }
    // The tools: the knife in hand but for its two rests on the board; the tongs on the side table till picked up.
    const knifeIn = !((r >= half(knifeDowns[0]!) && r < half(knifeUp)) || r >= half(knifeDowns[1]!));
    if (knifeIn) toHand(knife, hR);
    else lay(knife, knifeRestM);
    const tongsIn = r >= half(tongsUp, 0.48);
    if (tongsIn) toHand(tongs, hR);
    else lay(tongs, tongsRestM);
    let tongsOpen = 0.2;
    let tongAim: { aim: number; q: THREE.Quaternion } | null = null;
    // The lid: open (as far as it is propped) till shut, shut through the braise, open after.
    let lid = r < keyT("lidShut") ? LID_OPEN : r < keyT("lidOpen") ? 0 : LID_OPEN;
    wants[0].length = 0;
    wants[1].length = 0;
    for (const a of acts) {
      const pad = a.kind === "tip" ? 0 : 0.6;
      if (r < a.t0 - pad || r > a.t1 + pad) continue;
      const u = (r - a.t0) / (a.t1 - a.t0);
      if (a.kind === "move") {
        // Reach, close on it, lift and carry it over, lower, let go, back.
        const fromG = gripOf(a.from);
        const toG = gripOf(a.to);
        const w = smooth(-0.3, 0.22, u) * (1 - smooth(0.82, 1.3, u));
        const c = smooth(0.24, 0.32, u) * (1 - smooth(0.8, 0.86, u));
        const k = smooth(0.32, 0.78, u);
        const at = V().lerpVectors(fromG, toG, k);
        at.y += Math.sin(Math.PI * k) * 0.1 + (u < 0.32 ? 0.04 * (1 - smooth(0.12, 0.3, u)) : 0) + (u > 0.82 ? 0.05 * smooth(0.84, 1, u) : 0);
        const P = pose();
        want(a.side, w, at, axisOf(lerp(a.from.yaw, a.to.yaw, k)), UP, 0.028, 0.15 + 0.85 * c);
        leanFor(cookA, P, a.side, at, w);
        P.gaze.lerp(cookA.toBody(at, V()), 0.6 * w);
      } else if (a.kind === "guide") {
        const w = smooth(-0.3, 0.05, u) * (1 - smooth(0.95, 1.3, u));
        const at = gripOf(ON_BOARD).add(V(0.055, -0.004, 0));
        want(0, w, at, axisOf(ON_BOARD.yaw), UP, 0.03, 0.55);
        pose().gaze.lerp(cookA.toBody(ON_BOARD.p, V()), 0.5 * w);
      } else if (a.kind === "ready") {
        const w = smooth(-0.4, 0.1, u) * (1 - smooth(0.9, 1.4, u));
        want(1, w, KNIFE_READY.at, KNIFE_READY.axis, KNIFE_READY.up, 0.012);
      } else if (a.kind === "knifeDown" || a.kind === "knifeUp") {
        // Laid on the board on its side, the wrist turning it over; let go (or taken) halfway.
        const down = a.kind === "knifeDown";
        const w = smooth(-0.3, 0.3, u) * (1 - (down ? smooth(0.62, 1.05, u) : smooth(0.88, 1.35, u)));
        const turn = down ? smooth(0.1, 0.48, u) : 1 - smooth(0.52, 0.85, u);
        const at = V().lerpVectors(KNIFE_READY.at, KNIFE_REST.at, down ? smooth(0, 0.5, u) : 1 - smooth(0.5, 0.95, u));
        const up = V().lerpVectors(KNIFE_READY.up, KNIFE_REST.up, turn).normalize();
        const axis = V().lerpVectors(KNIFE_READY.axis, KNIFE_REST.axis, turn).normalize();
        want(1, w, at, axis, up, 0.012);
      } else if (a.kind === "tongsUp") {
        const w = smooth(-0.1, 0.42, u) * (1 - smooth(0.7, 1.05, u));
        const at = V().lerpVectors(TONGS_REST.at, TONGS_REST.at.clone().add(V(-0.14, 0.22, 0)), smooth(0.5, 0.9, u));
        const up = V().lerpVectors(TONGS_REST.up, UP, smooth(0.5, 0.85, u)).normalize();
        const P = pose();
        want(1, w, at, TONGS_REST.axis, up, 0.01);
        leanFor(cookA, P, 1, at, w);
      } else if (a.kind === "tip") {
        const t = rawPan.tip;
        const out = tipAt(u, t.position, t.quaternion);
        cookA.item.updateWorldMatrix(true, false);
        t.updateWorldMatrix(true, false);
        // The carry's own grips on the pan's ends, turned with it: the pan as it is now, from as it was untipped.
        const P = pose();
        const moved = new THREE.Matrix4().multiplyMatrices(t.matrixWorld, tmpM.copy(cookA.item.matrixWorld).invert());
        const yaw = cookA.placement.yaw;
        for (const A of P.arms) {
          if (A.ik <= 0) continue;
          cookA.toBody(cookA.toWorld(A.pos, tmpV).applyMatrix4(moved), A.pos);
          dirToBody(dirToBody(A.a, -yaw, tmpV).transformDirection(moved), yaw, A.a);
          dirToBody(dirToBody(A.b, -yaw, tmpV).transformDirection(moved), yaw, A.b);
        }
        // Leaning in to reach the pan out over the rim.
        leanFor(cookA, P, 1, V(0, -PAN4.h / 2, 0).applyMatrix4(t.matrixWorld), out);
        P.gaze.lerp(cookA.toBody(V(AT_SKILLET[0], BED_Y, SK.z - 0.34), V()), 0.7 * out);
        // The pieces slide off the far lip as it steepens, and drop to the bed.
        const itemM = cookA.item.matrixWorld;
        for (let j = 0; j < PER_PAN; j++) {
          const k = a.batch * PER_PAN + j;
          const ph = pieces[k]!.holder;
          const go = tipGo(j);
          if (u < go) {
            setLocal(ph, t, panLocal(k));
            continue;
          }
          // Its pose as it left the pan, and its place on the bed.
          const p0 = V();
          const q0 = new THREE.Quaternion();
          tipAt(go, p0, q0);
          const loc = panLocal(k);
          tmpM.compose(p0, q0, tmpS).premultiply(itemM).multiply(new THREE.Matrix4().compose(loc.p, tmpQ.setFromAxisAngle(UP, loc.yaw), tmpS));
          const from = V().setFromMatrixPosition(tmpM);
          const fromQ = new THREE.Quaternion().setFromRotationMatrix(tmpM);
          const bed = inBed(k, s);
          const f = smooth(go, go + TIP_FALL, u);
          if (ph.parent !== scene) scene.add(ph);
          ph.position.lerpVectors(from, bed.p, f);
          ph.position.y += Math.sin(Math.PI * f) * 0.025;
          ph.quaternion.slerpQuaternions(fromQ, tmpQ.setFromAxisAngle(UP, bed.yaw), f);
        }
      } else if (a.kind === "lid") {
        lid = lerp(a.from, a.to, smooth(0.25, 0.8, u));
        skillet.hooks.set?.("lid", lid);
        // The left hand on the handle a little to the cook's left of its middle (the right has the tongs by now).
        const h = handleAt(V());
        h.x -= 0.08;
        const w = smooth(-0.25, 0.3, u) * (1 - smooth(0.8, 1.2, u));
        const P = pose();
        want(0, w, h, V(1, 0, 0), V(0, -1, 0.3).normalize(), 0.011, 0.9, true);
        leanFor(cookA, P, 0, h, w);
        P.gaze.lerp(cookA.toBody(h, V()), 0.6 * w);
      } else if (a.kind === "tong") {
        // Reach in, close on its near end, lift it over the front wall, across to the held pan, open, back.
        const g = tongAt(a.piece, u, s);
        const axis = V();
        const up = V();
        tongFrame(g.heading, g.pitch, axis, up);
        const grip = g.tip.clone().addScaledVector(axis, -TONG_TIP);
        const w = smooth(-0.3, 0.25, u) * (1 - smooth(0.8, 1.3, u));
        const P = pose();
        want(1, w, grip, axis, up, 0.009);
        leanFor(cookA, P, 1, grip, w);
        P.gaze.lerp(cookA.toBody(g.tip, V()), 0.7 * w);
        // While a piece is in them, the tongs lie along its path from the fist (the wrist turns them only so far).
        const aim = smooth(0.2, GRAB[0], u) * (1 - smooth(LET_GO[1], 0.88, u));
        if (aim > 0 && (!tongAim || aim > tongAim.aim)) tongAim = { aim, q: new THREE.Quaternion().setFromRotationMatrix(tmpM.makeBasis(up.clone().cross(axis), up, axis)) };
        tongsOpen = u < 0.3 ? 0.25 + 0.75 * smooth(0.05, 0.25, u) : u < 0.36 ? 1 - 0.85 * smooth(0.3, 0.36, u) : u < 0.72 ? 0.15 : 0.15 + 0.85 * smooth(0.72, 0.77, u) * (1 - smooth(0.9, 1, u));
      }
    }
    // Each arm to where the acts under way want it, blended by their weights where one hands over to the next.
    for (const i of [0, 1] as const) {
      const ws = wants[i];
      if (!ws.length) continue;
      const sum = ws.reduce((t, x) => t + x.w, 0);
      const at = V();
      const axis = V();
      const up = V();
      let radius = 0;
      let close = 0;
      for (const x of ws) {
        const f = x.w / sum;
        at.addScaledVector(x.at, f);
        axis.addScaledVector(x.axis, f);
        up.addScaledVector(x.up, f);
        radius += x.radius * f;
        close += x.close * f;
      }
      const lead = ws.reduce((t, x) => (x.w > t.w ? x : t));
      axis.normalize();
      hold(cookA, pose(), i, Math.min(1, sum), lead.bar ? "bar" : "tool", at, axis, lead.bar ? up.normalize() : ortho(axis, up), radius, close, restHand[i]);
    }
    tongsM.hooks.open?.(tongsIn ? tongsOpen : 0.15);
    skillet.hooks.set?.("lid", lid);
    skillet.hooks.set?.("heat", r >= braiseOn - 0.5 && r < braiseEnd ? 1 : 0);
    const qf = q as BodyPose | null;
    if (qf) {
      cookA.clock(r + 1e-4);
      cookA.pose(qf);
    }
    if (tongAim) {
      tongs.updateWorldMatrix(true, false);
      tongs.matrixWorld.decompose(easeP, easeQ, easeS);
      scene.add(tongs);
      tongs.position.copy(easeP);
      tongs.quaternion.slerpQuaternions(easeQ, tongAim.q, tongAim.aim);
    }
    for (const e of easeIn) {
      const h = pieces[e.k]!.holder;
      h.updateWorldMatrix(true, false);
      easeA.copy(h.matrixWorld);
      e.other();
      h.updateWorldMatrix(true, false);
      easeB.copy(h.matrixWorld);
      easeA.decompose(easeP, easeQ, easeS);
      easeB.decompose(easeP2, easeQ2, easeS);
      if (h.parent !== scene) scene.add(h);
      h.position.lerpVectors(easeP2, easeP, e.f);
      h.quaternion.slerpQuaternions(easeQ2, easeQ, e.f);
    }
    // The reading: the raw pan's pieces while it is on the scale; the cooked meat once its pan is set on it.
    // (A pan reads from when it rests on the platter, its weight tared, till it is lifted off it.)
    let reading = 0;
    if (onPlatter(rawPan.holder, PAN4.h)) reading = inPanNow * TRIMMED_LB;
    else if (onPlatter(cleanPan.holder, PAN6.h)) reading = TRIMMED_LB * y * N;
    scale.hooks.set?.("weight", reading);
    shown = { r, phase: phaseAt(r), reading };
  }
  /* ---------------------------------------------------------------------------------------------------------- */
  /* The HUD, the tags, the chart, the tiles.                                                                    */
  /* ---------------------------------------------------------------------------------------------------------- */
  const q = <T extends Element = HTMLElement>(s: string) => root.querySelector<T>(s);
  const hudClock = q("[data-cp-hud-clock]");
  const hudDoing = q("[data-cp-hud-doing]");
  const tagScale = q("[data-cp-tag='scale']");
  const tagCase = q("[data-cp-tag='case']");
  const tagSkillet = q("[data-cp-tag='skillet']");
  const statusEl = q("[data-cp-status]");
  const yieldIn = q<HTMLInputElement>("[data-cp-yield]");
  const yieldOut = q("[data-cp-yield-val]");
  const portionIn = q<HTMLInputElement>("[data-cp-portion]");
  const portionOut = q("[data-cp-portion-val]");
  const chartEl = q("[data-cp-chart]");
  const playBtn = q<HTMLButtonElement>("[data-cp-play]");
  const goBtns = Array.from(root.querySelectorAll<HTMLButtonElement>("[data-cp-go]"));
  const DAY_I = MENU.find((x) => x.item === "ribs")!.day;
  /** The step a moment is in, for the go-to buttons. */
  const goNow = (r: number) => (r < keyT("tip0") ? "trim0" : r < keyT("lidShut") ? "tip0" : r < keyT("out") ? "lidShut" : "out");
  const lb1 = (v: number) => `${v.toFixed(1)} lb`;
  const oz1 = (v: number) => `${v.toFixed(1)} oz`;
  const pctOf = (v: number) => `${Math.round(v * 100)}%`;
  /** The clock: 6:00 am at the first piece; the braise three hours; the rest as it plays. */
  const clockAt = (r: number): string => {
    const b0 = keyT("braise");
    const b1 = b0 + BRAISE_S;
    const min = r < b0 ? 360 + r * 0.42 : r < b1 ? 360 + b0 * 0.42 + ((r - b0) / BRAISE_S) * 180 : 360 + b0 * 0.42 + 180 + (r - b1) * 0.42;
    const m = Math.floor(min);
    const hh = Math.floor(m / 60);
    const mm = m % 60;
    return `${DAY[DAY_I]}, ${hh % 12 || 12}:${String(mm).padStart(2, "0")} ${hh < 12 ? "am" : "pm"}`;
  };
  function phaseAt(r: number): string {
    const ch = caseChain(yieldF, portion);
    if (r < keyT("pick0")) return `Trimming the case, each piece weighed into the pan as it goes`;
    if (r < keyT("back0")) return `The first half of the case, ${lb1(PER_PAN * TRIMMED_LB)} trimmed, into the skillet`;
    if (r < keyT("pick1")) return `Trimming the second half of the case`;
    if (r < keyT("spare")) return `All ${lb1(ch.trimmed)} into the skillet; ${lb1(ch.trim)} of the ${CASE_LB} lb bought trimmed off`;
    if (r < keyT("braise")) return `Covering ${lb1(ch.trimmed)} of short rib to braise`;
    if (r < keyT("lidOpen")) return `Braising three hours: the meat gives up water and fat to the pan`;
    if (r < tPlacedB) return `Out into a clean pan, the meat alone, to weigh`;
    return `Out: ${lb1(ch.cooked)} of braised short rib from the ${CASE_LB} lb case, ${ch.lunches} lunches of ${oz1(portion)}`;
  }
  // The tags over the scale, the case and the skillet, each on a stem down to what it labels, kept inside the stage.
  const tagAt = V();
  const tagSize = new Map<HTMLElement, { w: number; h: number }>();
  const STEM = 20;
  const placeTag = (el: HTMLElement | null, at: V3, text: string | null) => {
    if (!el) return;
    let on = text !== null;
    if (on) {
      tagAt.copy(at).project(camera);
      on = tagAt.z < 1 && Math.abs(tagAt.x) < 0.97 && Math.abs(tagAt.y) < 0.97;
    }
    if (el.hidden === on) el.hidden = !on;
    if (!on || text === null) return;
    if (el.dataset.last !== text || !tagSize.has(el)) {
      el.dataset.last = text;
      const b = el.querySelector("b");
      if (b) b.textContent = text;
      el.style.setProperty("--stem", `${STEM}px`);
      tagSize.set(el, { w: el.offsetWidth, h: el.offsetHeight });
    }
    const W = stageEl.clientWidth;
    const H = stageEl.clientHeight;
    const sz = tagSize.get(el)!;
    const px = ((tagAt.x + 1) / 2) * W;
    const py = ((1 - tagAt.y) / 2) * H;
    const x = Math.min(W - sz.w / 2 - 4, Math.max(sz.w / 2 + 4, px));
    const tf = `translate(${x.toFixed(1)}px, ${(py - STEM).toFixed(1)}px)`;
    if (el.dataset.tf !== tf) {
      el.dataset.tf = tf;
      el.style.transform = tf;
    }
    const sx = `${Math.round(px - x)}px`;
    if (el.dataset.sx !== sx) {
      el.dataset.sx = sx;
      el.style.setProperty("--sx", sx);
    }
  };
  const scaleTagAt = V(SCALE_AT.x, SCALE_TOP + 0.2, SCALE_AT.z);
  const caseTagAt = V(CASE.x, TOP + CASE.H + 0.02, CASE.z);
  const skilletTagAt = V(SK.x + 0.3, RIM_Y + 0.12, SK.z - 0.62);
  function showHud(r: number): void {
    const c = clockAt(r);
    if (hudClock && hudClock.textContent !== c) hudClock.textContent = c;
    const d = shown.phase;
    if (hudDoing && hudDoing.textContent !== d) hudDoing.textContent = d;
    const ch = caseChain(yieldF, portion);
    placeTag(tagScale, scaleTagAt, lb1(shown.reading));
    const left = N - moveOf.filter((m) => r >= half(m[0]!, 0.32)).length;
    placeTag(tagCase, caseTagAt, left > 0 ? `${lb1(left * RAW_LB)} raw` : null);
    // In the skillet: each panful as it lands, braising, then what is left in it as the tongs empty it.
    const landed = [0, 1].filter((i) => r >= half(tipOf[i]!, tipGo(3) + TIP_FALL)).length;
    const taken = OUT_ORDER.filter((o) => r >= half(tongOf.get(o.k)!, 0.36)).length;
    const cookedK = smooth(braiseOn, braiseEnd, r);
    const skText =
      !landed || taken >= N
        ? null
        : r < braiseOn
          ? `${lb1((landed * ch.trimmed) / 2)} raw`
          : r < keyT("lidOpen")
            ? `${lb1(ch.trimmed - (ch.trimmed - ch.cooked) * cookedK)}, braising`
            : `${lb1((ch.cooked * (N - taken)) / N)} cooked`;
    placeTag(tagSkillet, skilletTagAt, skText);
    const now = goNow(r);
    for (const bt of goBtns) {
      const on = String(bt.dataset.cpGo === now);
      if (bt.getAttribute("aria-pressed") !== on) bt.setAttribute("aria-pressed", on);
    }
  }

  function renderNumbers(): void {
    const y = yieldF;
    const ch = caseChain(y, portion);
    const need = boughtFor(LUNCHES, y, portion);
    const inv = invoiceCheck(CASES_BOUGHT, LUNCHES, y, portion);
    const asPlanned = Math.abs(portion - planOz()) < 0.05;
    const set = (k: string, v: string) => {
      const el = q(`[data-cp-${k}]`);
      if (el && el.textContent !== v) el.textContent = v;
    };
    set("out", lb1(ch.cooked));
    set("out-s", `of the ${CASE_LB} lb bought: ${lb1(ch.trim)} trimmed off, ${lb1(ch.water + ch.fat)} given up in the braise`);
    set("lunches", String(ch.lunches));
    set("lunches-s", `of ${oz1(portion)} each, ${oz1(ch.overOz)} over`);
    set("cases", `${need.cases} cases`);
    set("cases-s", `${(need.lb / CASE_LB).toFixed(1)} cases' worth for ${DAY[DAY_I]}'s ${LUNCHES} lunches, ordered whole`);
    set("invoice", inv.left >= 0 ? `${Math.round(inv.left)} lb left` : `${Math.round(-inv.left)} lb short`);
    set("invoice-s", inv.left >= 0 ? `of the ${CASES_BOUGHT} cases bought, raw; with none left, plates got ${oz1(inv.allInOz)}` : `the ${CASES_BOUGHT} cases bought come up short at ${oz1(portion)} a plate`);
    if (yieldOut) yieldOut.textContent = `${pctOf(y)}${Math.abs(y - BRAISE.mean) < 0.005 ? " (USDA's average)" : ""}`;
    if (portionOut) portionOut.textContent = `${oz1(portion)}${asPlanned ? " (the plan)" : ""}`;
    if (statusEl) {
      const two = `${Math.round(BRAISE.mean * 100 - BRAISE.sd * 100)}% and ${Math.round(BRAISE.mean * 100 + BRAISE.sd * 100)}%`;
      statusEl.textContent =
        `At ${pctOf(y)} kept, a ${CASE_LB} lb case comes to ${lb1(ch.cooked)} on the plate: ${ch.lunches} lunches of ${oz1(portion)}. ` +
        `${DAY[DAY_I]}'s ${LUNCHES} lunches take ${(need.lb / CASE_LB).toFixed(1)} cases' worth, so ${need.cases} whole cases. ` +
        `The week's truck brought ${CASES_BOUGHT}: ` +
        (inv.left >= 0 ? `if every plate got ${oz1(portion)}, ${Math.round(inv.left)} lb should still be in the walk-in that night; if none is, the plates went out at ${oz1(inv.allInOz)} each, or the meat went somewhere else. ` : `at ${oz1(portion)} a plate they come up ${Math.round(-inv.left)} lb short. `) +
        `USDA's samples of this cut kept between ${Math.round(BRAISE.min * 100)}% and ${Math.round(BRAISE.max * 100)}%, two in three between ${two}: weighing each batch in and out gives a kitchen its own number.`;
      statusEl.dataset.state = inv.left >= 0 ? "ok" : "warn";
    }
    drawChart(ch);
  }
  /** The chart drawn at the width it is shown at (so its type stays the page's size on a phone), and redrawn as that changes. */
  let chartW = 0;
  function drawChart(ch: ReturnType<typeof caseChain>): void {
    if (!chartEl) return;
    const W = Math.round(clamp(chartEl.clientWidth || 640, 300, 760));
    chartW = W;
    const H = 104;
    const L = 2;
    const R = W - 2;
    const sx = (lb: number) => L + ((R - L) * lb) / CASE_LB;
    const parts: [string, number, string][] = [
      ["On the plate", ch.cooked, "#f87171"],
      ["Water", ch.water, "#7dd3fc"],
      ["Fat", ch.fat, "#fcd34d"],
      ["Trimmed off", ch.trim, "#a8a29e"],
    ];
    let x = 0;
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">`;
    for (const [name, v, c] of parts) {
      const x0 = sx(x);
      const x1 = sx(x + v);
      svg += `<rect x="${x0.toFixed(1)}" y="2" width="${Math.max(0, x1 - x0 - 1).toFixed(1)}" height="30" rx="3" fill="${c}"/>`;
      const label = `${name} ${v.toFixed(1)}`;
      if (x1 - x0 > label.length * 7 + 10) svg += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="21" text-anchor="middle" class="cp-in">${label}</text>`;
      else if (x1 - x0 > 34) svg += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="21" text-anchor="middle" class="cp-in">${v.toFixed(1)}</text>`;
      x += v;
    }
    // USDA's spread: where the plate's share falls at the least, two in three, and the most its samples kept.
    const y0 = 62;
    const at = (f: number) => sx(CASE_LB * (1 - TRIM) * f);
    svg += `<text x="${L}" y="${y0 - 10}" class="cp-ax">On the plate at what USDA's samples kept</text>`;
    svg += `<rect x="${at(BRAISE.min).toFixed(1)}" y="${y0}" width="${(at(BRAISE.max) - at(BRAISE.min)).toFixed(1)}" height="10" rx="5" fill="rgba(248,113,113,0.18)"/>`;
    svg += `<rect x="${at(BRAISE.mean - BRAISE.sd).toFixed(1)}" y="${y0}" width="${(at(BRAISE.mean + BRAISE.sd) - at(BRAISE.mean - BRAISE.sd)).toFixed(1)}" height="10" rx="5" fill="rgba(248,113,113,0.38)"/>`;
    for (const f of [BRAISE.min, BRAISE.mean, BRAISE.max]) {
      svg += `<line x1="${at(f).toFixed(1)}" x2="${at(f).toFixed(1)}" y1="${y0 - 2}" y2="${y0 + 12}" stroke="#fda4af" stroke-width="1.5"/>`;
      svg += `<text x="${at(f).toFixed(1)}" y="${y0 + 28}" text-anchor="middle" class="cp-ax">${Math.round(f * 100)}%</text>`;
    }
    svg += `<circle cx="${at(yieldF).toFixed(1)}" cy="${y0 + 5}" r="6" fill="#f87171" stroke="#fff" stroke-width="1.5"/>`;
    svg += `</svg>`;
    chartEl.innerHTML = svg;
  }
  if (chartEl)
    new ResizeObserver(() => {
      if (Math.abs(Math.round(clamp(chartEl.clientWidth || 640, 300, 760)) - chartW) > 2) drawChart(caseChain(yieldF, portion));
    }).observe(chartEl);

  /* ---------------------------------------------------------------------------------------------------------- */
  /* The camera: from the front, raised, the cook, the case, the scale and the skillet in view; while the meat      */
  /* braises under the lid it comes round to the skillet's right, where the tongs, the held pan and the scale are   */
  /* all in sight (from the front the two cooks' backs would hide them).                                            */
  /* ---------------------------------------------------------------------------------------------------------- */
  const camera = new THREE.PerspectiveCamera(30, 16 / 9, 0.05, 60);
  /** A framing: looking at `target` from along `view`, pulled back till the points kept are in, then centred. */
  interface Shot {
    target: V3;
    view: V3;
    keep: V3[];
    dist: number;
    sx: number;
    sy: number;
  }
  const FRONT: Shot = { target: V(-0.05, 0.95, -0.85), view: V(), keep: [], dist: 2, sx: 0, sy: 0 };
  const SKILLET_SIDE: Shot = {
    target: V(-0.3, 1.0, -1.35),
    view: V(0.83, 0.54, 0.14).normalize(),
    // The pieces' row on the bed, the cook at either place along it, the helper's head, and the scale with its tag.
    keep: [V(-0.86, RIM_Y, -2.05), V(-0.86, BED_Y, -1.72), V(AT_SKILLET_L[0], 1.85, AT_SKILLET[1]), V(AT_HOLD[0], 1.8, AT_HOLD[1]), V(SCALE_AT.x, SCALE_TOP + 0.24, SCALE_AT.z), V(SCALE_AT.x + 0.17, TOP, SCALE_AT.z + 0.18)],
    dist: 2,
    sx: 0,
    sy: 0,
  };
  const controls = createScrollSafeOrbit(camera, canvas, [FRONT.target.x, FRONT.target.y, FRONT.target.z], { minDistance: 1.2, maxDistance: 12, maxPolarAngle: Math.PI * 0.47 });
  let userMoved = false;
  controls.addEventListener("start", () => {
    userMoved = true;
  });
  const hudEl = stageEl.querySelector<HTMLElement>(".cp-hud");
  const ndc = V();
  let stageW = 1;
  let stageH = 1;
  const fit = (sh: Shot, top: number, bot: number) => {
    let lo = 0;
    let hi = 0;
    let left = 0;
    let right = 0;
    for (sh.dist = 2; sh.dist < 20; sh.dist += 0.04) {
      camera.position.copy(sh.target).addScaledVector(sh.view, sh.dist);
      camera.lookAt(sh.target);
      camera.updateMatrixWorld(true);
      lo = left = Infinity;
      hi = right = -Infinity;
      for (const k of sh.keep) {
        ndc.copy(k).project(camera);
        lo = Math.min(lo, ndc.y);
        hi = Math.max(hi, ndc.y);
        left = Math.min(left, ndc.x);
        right = Math.max(right, ndc.x);
      }
      if (right - left < 1.9 && hi - lo < top - bot) break;
    }
    sh.sy = (top + bot) / 2 - (hi + lo) / 2;
    sh.sx = (left + right) / 2;
  };
  /** Both framings for the stage as it is now. */
  const frame = () => {
    stageW = Math.max(1, stageEl.clientWidth);
    stageH = Math.max(1, stageEl.clientHeight);
    const wide = stageW >= 1.3 * stageH;
    FRONT.view.set(-0.62, wide ? 0.88 : 1.0, 0.8).normalize();
    FRONT.keep.length = 0;
    FRONT.keep.push(V(SK.x, RIM_Y + 0.55, SK.z - 0.99), V(SK.x + SKILLET.w, BED_Y, SK.z - 0.99), V(TABLE_X1 - TABLE.w, TOP, -TABLE_Z0), V(TABLE_X1, TOP, -TABLE_Z0));
    FRONT.keep.push(V(SIDE_X0 + SIDE.d, TOP, SIDE_Z0), V(AT_BOARD[0], 1.85, AT_BOARD[1]), V(AT_CLEAN[0] - 0.3, 0, AT_CLEAN[1]));
    camera.aspect = Math.max(0.2, stageW / stageH);
    camera.clearViewOffset();
    camera.updateProjectionMatrix();
    const top = Math.min(0.9, 1 - (2 * ((hudEl ? hudEl.offsetTop + hudEl.offsetHeight : 0) + 10)) / stageH);
    fit(FRONT, top, -0.94);
    fit(SKILLET_SIDE, top, -0.94);
  };
  /** The camera k of the way round from the front to the skillet's side: turning about the target, not across. */
  const camDir = V();
  const camAt = V();
  const azOf = (v: V3) => Math.atan2(v.x, v.z);
  const placeCamera = (k: number) => {
    const a0 = azOf(FRONT.view);
    const a1 = azOf(SKILLET_SIDE.view);
    const a = a0 + Math.atan2(Math.sin(a1 - a0), Math.cos(a1 - a0)) * k;
    const e = lerp(Math.asin(FRONT.view.y), Math.asin(SKILLET_SIDE.view.y), k);
    camDir.set(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e));
    camAt.lerpVectors(FRONT.target, SKILLET_SIDE.target, k);
    const dist = lerp(FRONT.dist, SKILLET_SIDE.dist, k);
    camera.position.copy(camAt).addScaledVector(camDir, dist);
    camera.lookAt(camAt);
    const sx = lerp(FRONT.sx, SKILLET_SIDE.sx, k);
    const sy = lerp(FRONT.sy, SKILLET_SIDE.sy, k);
    if (Math.abs(sx) > 0.005 || Math.abs(sy) > 0.005) camera.setViewOffset(stageW, stageH, (sx * stageW) / 2, (sy * stageH) / 2, stageW, stageH);
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
    // Its matrices now, for the tags placed before the next render.
    camera.updateMatrixWorld();
    const fog = scene.fog as THREE.Fog;
    fog.near = dist * 1.8;
    fog.far = dist * 4;
    controls.target.copy(camAt);
  };
  /** How far round the camera is at routine second r: over the braise, eased, and there to the end of the film. */
  const camK = (r: number) => smooth(keyT("braise") + 0.3, keyT("lidOpen") - 0.1, r);
  const gate = shaderGate(renderer, camera);
  bindCanvasResize(stageEl, renderer, camera, gate);
  // Reframed as the stage changes size, till the visitor takes the camera (fitting moves it; the aspect is kept by
  // bindCanvasResize either way).
  new ResizeObserver(() => {
    if (userMoved) return;
    frame();
    placeCamera(camK(Math.max(0, shown.r)));
  }).observe(stageEl);
  frame();
  placeCamera(0);

  /* ---------------------------------------------------------------------------------------------------------- */
  /* Controls and the loop.                                                                                      */
  /* ---------------------------------------------------------------------------------------------------------- */
  let ft = 0;
  let playing = true;
  let held = false;
  /** The yield slider's whole percent, as the yield: USDA's 66.07% at 66. */
  const yieldOfSlider = (v: number) => (v === Math.round(BRAISE.mean * 100) ? BRAISE.mean : clamp(v / 100, BRAISE.min, BRAISE.max));
  yieldIn?.addEventListener("input", () => {
    yieldF = yieldOfSlider(Number(yieldIn.value));
    renderNumbers();
  });
  portionIn?.addEventListener("input", () => {
    portion = portionOf(Number(portionIn.value));
    renderNumbers();
  });
  const renderPlay = () => {
    if (playBtn) playBtn.textContent = playing ? "Pause" : "Play";
  };
  playBtn?.addEventListener("click", () => {
    playing = !playing;
    renderPlay();
  });
  for (const bt of goBtns)
    bt.addEventListener("click", () => {
      ft = filmAtR(keyT(bt.dataset.cpGo ?? "trim0"));
    });
  if (yieldIn) yieldIn.value = String(Math.round(yieldF * 100));
  if (portionIn) portionIn.value = portion.toFixed(1);
  renderNumbers();
  renderPlay();

  let inView = false;
  observeInView(stageEl, (v) => {
    inView = v;
  });
  void Promise.all([cookA.ready, cookB.ready]).then(() => void gate.refresh(scene));
  let last = performance.now();
  const fitClip = clipFitter(camera, scene, 0.05);
  function animate(now: number): void {
    requestAnimationFrame(animate);
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
    last = now;
    if (!inView || document.hidden || !gate.ready()) return;
    if (playing && !held) {
      ft += dt;
      if (ft >= filmLen) ft = 0;
    }
    const r = routineAt(ft);
    show(r);
    if (!userMoved) placeCamera(camK(r));
    controls.update();
    fitClip();
    renderer.render(scene, camera);
    showHud(r);
  }
  requestAnimationFrame(animate);
  void gate.refresh(scene);

  // A hook for checking the page by script.
  Object.assign(stageEl, {
    caseplate: {
      info: () => ({
        mountMs: Math.round(mountMs),
        running: inView && !document.hidden && gate.ready(),
        playing,
        ft: +ft.toFixed(2),
        length: +filmLen.toFixed(1),
        r: +shown.r.toFixed(2),
        phase: shown.phase,
        reading: +shown.reading.toFixed(2),
        yield: yieldF,
        portion,
        keys: Object.fromEntries(marksA.filter((m) => m.key).map((m) => [m.key!, +T[m.at]!.toFixed(2)])),
        b: { pick: +tPickB.toFixed(2), hold: +tHoldB.toFixed(2), place: +tPlaceB.toFixed(2), placed: +tPlacedB.toFixed(2) },
        hands: [cookA.hand("L"), cookA.hand("R"), cookB.hand("L"), cookB.hand("R")].map((h) => h.getWorldPosition(V()).toArray().map((v) => +v.toFixed(3))),
        pieces: pieces.map((pc) => pc.holder.getWorldPosition(V()).toArray().map((v) => +v.toFixed(3))),
        cooks: [cookA, cookB].map((c) => ({ x: +c.placement.x.toFixed(2), z: +c.placement.z.toFixed(2), yaw: +c.placement.yaw.toFixed(2), visible: c.group.visible })),
        cam: { front: +FRONT.dist.toFixed(2), side: +SKILLET_SIDE.dist.toFixed(2), k: +camK(Math.max(0, shown.r)).toFixed(2), at: camera.position.toArray().map((v) => +v.toFixed(2)) },
        hud: hudEl?.textContent ?? "",
        status: statusEl?.textContent ?? "",
      }),
      /** Set the yield (0..1) and the portion (oz). */
      set(o: { yield?: number; portion?: number }) {
        if (o.yield !== undefined) {
          yieldF = clamp(o.yield, BRAISE.min, BRAISE.max);
          if (yieldIn) yieldIn.value = String(Math.round(yieldF * 100));
        }
        if (o.portion !== undefined) {
          portion = portionOf(o.portion);
          if (portionIn) portionIn.value = portion.toFixed(1);
        }
        renderNumbers();
      },
      /** Show the film at routine second r (or at a named moment), held there. */
      seek(r: number | string) {
        const rr = typeof r === "string" ? keyT(r) : r;
        ft = filmAtR(rr);
        // The moment itself at once, drawn or not (off screen, or before the next frame).
        const now = routineAt(ft);
        show(now);
        if (!userMoved) {
          placeCamera(camK(now));
          controls.update();
        }
        showHud(now);
      },
      hold(on: boolean) {
        held = on;
      },
      view(eye: [number, number, number] | null, at?: [number, number, number]) {
        userMoved = !!eye;
        if (eye && at) {
          camera.clearViewOffset();
          camera.position.set(...eye);
          controls.target.set(...at);
          controls.update();
        } else {
          frame();
          placeCamera(camK(Math.max(0, shown.r)));
          controls.update();
        }
      },
    },
  });
  const mountMs = performance.now() - mountT0;
}
