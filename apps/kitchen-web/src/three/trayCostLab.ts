/**
 * What a tray keeps (chapter 04, after the case to plate): a family-style lunch for 20 on a buffet, and what each of
 * its four trays costs to make at the month's prices against the price the menu sells it for. The guests come down
 * the line one by one, take a plate from the stack and serve themselves from the trays they want, so the trays they
 * like go down fast and more of the others goes back: the popularity half of the menu-engineering matrix, watched. The
 * money half is sim/trayCost.ts: each tray's ingredients at the U.S. average retail prices BLS publishes.
 *
 * The room, looking across the buffet from behind it: two six-foot tables end to end in black linen, four chafing
 * dishes on wire racks (the beef, the chicken, the mac and cheese and the rice), the plates stacked at the end the
 * guests come in at, the guests on the far side facing the camera.
 */
import * as THREE from "three";
import { BEEF_KEYS, COMPARE_AGO, FIRST_NOW, LATEST, PORTIONS, SLOTS, TRAYS, WRITTEN, guestPlates, lunchTotals, menuRows, monthName, monthReported, monthShort, priceAt, type BeefKey, type Ing, type Row } from "../sim/trayCost";
import { hold, leanFor } from "./caseToPlateLab";
import { bindCanvasResize, clipFitter, createScrollSafeOrbit, createStudioRenderer, observeInView, shaderGate } from "./kit";
import { T as TILE, goodsMaterial, hotelPan as tilePan } from "./models/cold";
import { buildFixture, type Model, type Piece } from "./models/all";
import { Routine, copyPose, makeStaff, newPose, type BodyPose, type Cohort, type RoutineStep, type Staff } from "./models/people";
import { Shop } from "./models/shop";
import { studioEnvironment, studioLights } from "./models/stage";
import { backdrop, tilePlane } from "./weekLab";

type V3 = THREE.Vector3;
type XZ = readonly [number, number];
const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

/* ------------------------------------------------------------------------------------------------------------ */
/* Where everything stands (world: y up; the guests at +z face -z, the camera behind the buffet at -z).          */
/* ------------------------------------------------------------------------------------------------------------ */
/** Two six-foot banquet tables end to end: top height, length, depth. */
const TABLE = { h: 0.74, l: 3.66, d: 0.762 } as const;
/** The guests' edge of the tables, and where a guest stands (their floor point) at the line. */
const EDGE_Z = TABLE.d / 2;
const GUEST_Z = EDGE_Z + 0.31;
/** The chafers' centre line, and each place's centre along the tables: the guests come in at +x and go to -x. */
const CZ = 0.05;
const SLOT_X = [0.84, 0.2, -0.44, -1.08] as const;
/** The stack of plates, near the guests' edge at the end they come in at. */
const STACK = { x: 1.48, z: EDGE_Z - 0.17 } as const;
const STACK_N = PORTIONS + 4;
const PLATE_PITCH = 0.0105;
/** A wire chafer rack: the top of its frame (the water pan hangs from it by its flange). */
const RACK_TOP = TABLE.h + 0.215;
/** The food pans: full size, 2.5 in deep, nested in 4 in water pans, their flanges on the water pans'. */
const PAN = { id: "NSF-HOTEL-PAN-FULL-2IN", w: 0.53, d: 0.325, h: 0.065 } as const;
const WATER = { w: 0.537, d: 0.332, h: 0.1 } as const;
const PAN_RIM = RACK_TOP + 0.0016;
const PAN_BASE = PAN_RIM - PAN.h;
/** A full pan's food surface (fill), and how far each portion taken lowers it. */
const FULL = 0.86;
const PER_PORTION = 0.039;
const fillAfter = (taken: number) => FULL - PER_PORTION * taken;

/** The serving spoon: its bowl's opening at the origin, hanging DEPTH below it; the handle up a crank from the neck. */
const BOWL = { w: 0.07, l: 0.1, depth: 0.019 } as const;
const CRANK = 0.24;
const NECK = V(0, 0.004, BOWL.l / 2 - 0.004);
const HANDLE_DIR = V(0, Math.sin(CRANK), Math.cos(CRANK));
const HANDLE_LEN = 0.24;
/** The spoons lie with their handles turned this far toward +x (the guests' right) from straight at them. */
const SPOON_YAW = 0.32;
/** Where the fist holds the handle, from the neck along it. */
const GRIP_S = 0.16;
const SPOON_GRIP = NECK.clone().addScaledVector(HANDLE_DIR, GRIP_S);

/** The plate: a 10.5 in china plate, its base at the origin, its rim's edge at RIM_R and RIM_Y. */
const PLATE_R = 0.133;
const RIM_R = 0.131;
const RIM_Y = 0.019;
const WELL_Y = 0.0095;

/** A guest's plate carried on the left hand, in their body frame (x their left, z ahead): its base's centre; the
 *  palm flat under its back left part, facing up, the fingers along its underside toward the middle. Off the stack
 *  the hand takes the top plate by its back left edge, palm to the plate's middle, fingers down past the rim and
 *  the thumb over it, and rolls under the plate as it comes up. */
const PLATE_B = V(0.1, 1.0, 0.33);
const RIM_DIR_B = V(0.45, 0, -0.89).normalize();
// The thumb rises palmwards from the hand by about 2 cm, so the palm rides that far under the plate.
const PALM_CARRY_B = PLATE_B.clone().addScaledVector(RIM_DIR_B, 0.092).setY(PLATE_B.y - 0.02);
const PALM_PICK_B = PLATE_B.clone().addScaledVector(RIM_DIR_B, RIM_R + 0.022).setY(PLATE_B.y + RIM_Y + 0.004);
const FINGERS_B = RIM_DIR_B.clone().negate();
/** The slots on a plate for the four places (plate frame, x the guest's left), clear of one another. */
const ON_PLATE: readonly XZ[] = [
  [-0.045, -0.04],
  [0.045, -0.045],
  [-0.047, 0.047],
  [0.046, 0.044],
];

/** Arm i's palm flat at a world point `at`, facing body-space `facing`, its fingers along body-space `fingers`
 *  (weight w: from the hand where it hangs, as hold() reaches). */
function palmAt(st: Staff, p: BodyPose, i: 0 | 1, w: number, at: V3, fingers: V3, facing: V3, rest: V3 | null): void {
  if (w <= 1e-3) return;
  const A = p.arms[i]!;
  const pos = st.toBody(at, V());
  if (A.ik <= 0.01 && rest) {
    pos.lerpVectors(st.toBody(rest, V()), pos, w);
    w = smooth(0, 0.3, w);
  }
  A.ik = w;
  A.grip = "palm";
  A.pos.copy(pos);
  A.a.copy(fingers).normalize();
  A.b.copy(facing).normalize();
  A.roll = 0;
  A.spinMax = 0;
  A.shape = "flat";
  A.close = 1;
  A.pole.set(i === 0 ? 0.55 : -0.55, -0.8, -0.25).normalize();
}

/** The portions as drawn are scaled up this much on the plate (about 8 cm across on a 27 cm plate, apart from one
 *  another), and down to this in the spoon's 7 cm bowl. */
const PORTION_SCALE = 1.15;
const IN_BOWL_SCALE = 0.82;
/** Seconds: taking a plate, serving from a tray, a look at one passed, the pause on the finished lunch. */
const PICK_S = 1.8;
const SERVE_S = 3.6;
const GLANCE_S = 0.45;
const END_HOLD_S = 2.5;

/** The guests drawn: ten people, each coming down the line twice in the lunch (a person's two turns never meet). */
const POOL: readonly { cohort: Cohort; jacket: string; hair: string; seed: number }[] = [
  { cohort: "p50", jacket: "#2f3b52", hair: "#1a1411", seed: 3 },
  { cohort: "p05", jacket: "#7a5c43", hair: "#5d4029", seed: 7 },
  { cohort: "p95", jacket: "#3d4a3a", hair: "#3a3633", seed: 11 },
  { cohort: "p05", jacket: "#6e5a7e", hair: "#2b1c13", seed: 19 },
  { cohort: "p50", jacket: "#2b2d31", hair: "#8a6440", seed: 23 },
  { cohort: "p95", jacket: "#6b2d2d", hair: "#1a1411", seed: 29 },
  { cohort: "p05", jacket: "#2e5560", hair: "#6b4a2a", seed: 31 },
  { cohort: "p50", jacket: "#8a4a2f", hair: "#3f2a1c", seed: 37 },
  { cohort: "p95", jacket: "#4a5a78", hair: "#2e2520", seed: 41 },
  { cohort: "p50", jacket: "#8d8f94", hair: "#4a3424", seed: 43 },
];

let detailNow: 1 | 2 | null = null;
const roomDetail = (): 1 | 2 => (detailNow ??= Math.min(window.innerWidth, window.innerHeight) < 600 ? 1 : 2);
/** What mountTrayLab builds, for main.ts to build ahead. */
export function trayPieces(): readonly Piece[] {
  return [[PAN.id, PAN, roomDetail()]];
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The things on the tables, drawn here: the linen, the chafer racks and their fuel, the spoon, the plates.        */
/* ------------------------------------------------------------------------------------------------------------ */
/** Black banquet linen over the two tables to the floor: the top, its rounded edges and corners, and the skirts
 *  hanging in shallow folds that die out toward the top and at the corners. */
function linen(): THREE.Group {
  const g = new THREE.Group();
  const cloth = new THREE.MeshPhysicalMaterial({ color: 0x1f2024, roughness: 0.92, metalness: 0, sheen: 0.7, sheenRoughness: 0.6, sheenColor: new THREE.Color(0x5a5c63), side: THREE.FrontSide });
  const r = 0.012;
  const L = TABLE.l + 0.02;
  const D = TABLE.d + 0.02;
  const H = TABLE.h + 0.002;
  const add = (geo: THREE.BufferGeometry) => {
    const m = new THREE.Mesh(geo, cloth);
    m.castShadow = true;
    m.receiveShadow = true;
    g.add(m);
  };
  const top = new THREE.PlaneGeometry(L - 2 * r, D - 2 * r);
  top.rotateX(-Math.PI / 2);
  top.translate(0, H, 0);
  add(top);
  // A skirt along one side: its plane facing out along (nx, nz), its length along the side, folds along it.
  const skirt = (len: number, nx: number, nz: number, off: number, seed: number) => {
    const nu = Math.max(8, Math.round(len / 0.02));
    const geo = new THREE.PlaneGeometry(len, H - r, nu, 12);
    const p = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const u = p.getX(i);
      const v = p.getY(i);
      const yUp = v + (H - r) / 2;
      const drop = clamp((H - r - 0.06 - yUp) / (H - r - 0.06), 0, 1);
      const ends = smooth(0, 0.09, len / 2 - Math.abs(u));
      const fold = 0.006 * Math.sin((u + seed) * 21) + 0.004 * Math.sin((u + 2 * seed) * 47 + 1.3);
      p.setZ(i, fold * drop * ends);
    }
    geo.computeVertexNormals();
    geo.translate(0, (H - r) / 2, 0);
    geo.rotateY(Math.atan2(nx, nz));
    geo.translate(nx * off, 0, nz * off);
    add(geo);
  };
  skirt(L - 2 * r, 0, 1, D / 2, 0.3);
  skirt(L - 2 * r, 0, -1, D / 2, 1.7);
  skirt(D - 2 * r, 1, 0, L / 2, 2.9);
  skirt(D - 2 * r, -1, 0, L / 2, 4.1);
  // The edges: quarter cylinders along the top's edges and down the corners, an eighth of a sphere at each corner.
  for (const [sx, sz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as const) {
    const cx = sx * (L / 2 - r);
    const cz = sz * (D / 2 - r);
    const a0 = Math.atan2(sx, sz) - Math.PI / 4;
    const corner = new THREE.CylinderGeometry(r, r, H - r, 6, 1, true, a0, Math.PI / 2);
    corner.translate(cx, (H - r) / 2, cz);
    add(corner);
    // A sphere's phi runs from -x toward +z, a quarter turn behind a cylinder's theta (from +z toward +x).
    const ball = new THREE.SphereGeometry(r, 6, 4, a0 + Math.PI / 2, Math.PI / 2, 0, Math.PI / 2);
    ball.translate(cx, H - r, cz);
    add(ball);
  }
  for (const sz of [1, -1]) {
    const e = new THREE.CylinderGeometry(r, r, L - 2 * r, 6, 1, true, sz > 0 ? 0 : Math.PI, Math.PI / 2);
    // Along x, the quarter facing up and out (+y, sz z).
    e.rotateZ(Math.PI / 2);
    if (sz < 0) e.rotateX(Math.PI / 2);
    e.translate(0, H - r, sz * (D / 2 - r));
    add(e);
  }
  for (const sx of [1, -1]) {
    // Along z, the quarter facing up and out (+y, sx x): turned onto z, theta's direction (sin, cos) lies at (x, -y).
    const e = new THREE.CylinderGeometry(r, r, D - 2 * r, 6, 1, true, sx > 0 ? Math.PI / 2 : Math.PI, Math.PI / 2);
    e.rotateX(Math.PI / 2);
    e.translate(sx * (L / 2 - r), H - r, 0);
    add(e);
  }
  return g;
}

/** A path of straight rods with rounded bends at its inner points (closed: round the last corner back to the first). */
function rodGeometry(pts: readonly V3[], radius: number, bend: number, closed = false): THREE.BufferGeometry {
  const path = new THREE.CurvePath<THREE.Vector3>();
  const n = pts.length;
  const at = (i: number) => pts[(i + n) % n]!;
  const cut = (a: V3, b: V3, d: number) => a.clone().add(b.clone().sub(a).setLength(Math.min(d, a.distanceTo(b) / 2)));
  const first = closed ? cut(at(0), at(1), bend) : at(0).clone();
  let from = first;
  const last = closed ? n : n - 1;
  for (let i = 1; i <= last; i++) {
    const c = at(i);
    const inner = closed || i < n - 1;
    if (inner) {
      const a = cut(c, at(i - 1), bend);
      const b = cut(c, at(i + 1), bend);
      path.add(new THREE.LineCurve3(from, a));
      path.add(new THREE.QuadraticBezierCurve3(a, c.clone(), b));
      from = b;
    } else path.add(new THREE.LineCurve3(from, c.clone()));
  }
  if (closed) path.add(new THREE.LineCurve3(from, first));
  const segs = Math.max(8, Math.round(path.getLength() / 0.01));
  return new THREE.TubeGeometry(path, segs, radius, 8, closed);
}

/** A folding wire chafer rack for a full-size water pan, with two cans of chafing fuel lit under it. */
function chaferRack(): { group: THREE.Group; flames: THREE.Mesh[] } {
  const g = new THREE.Group();
  const chrome = new THREE.MeshStandardMaterial({ color: 0xd9dce0, metalness: 1, roughness: 0.18 });
  const rod = 0.0032;
  const yTop = RACK_TOP - TABLE.h - rod;
  const tw = WATER.w + 0.012;
  const td = WATER.d + 0.012;
  const bw = tw + 0.06;
  const bd = td + 0.04;
  const mesh = (geo: THREE.BufferGeometry, mat: THREE.Material = chrome) => {
    const m = new THREE.Mesh(geo, mat);
    m.castShadow = true;
    m.receiveShadow = true;
    g.add(m);
    return m;
  };
  const rect = (w: number, d: number, y: number) => [V(-w / 2, y, -d / 2), V(w / 2, y, -d / 2), V(w / 2, y, d / 2), V(-w / 2, y, d / 2)];
  mesh(rodGeometry(rect(tw, td, yTop), rod, 0.03, true));
  // Each end a U of rod: down from the top frame's corners, out to the feet and across along the table.
  for (const sx of [-1, 1]) {
    const foot = rod;
    mesh(rodGeometry([V((sx * tw) / 2, yTop, -td / 2), V((sx * bw) / 2, foot, -bd / 2), V((sx * bw) / 2, foot, bd / 2), V((sx * tw) / 2, yTop, td / 2)], rod, 0.025));
  }
  // The fuel holders: a ring for each can on a bar across between the feet.
  const can = new THREE.MeshStandardMaterial({ color: 0x1f4fa8, metalness: 0.55, roughness: 0.35 });
  const lid = new THREE.MeshStandardMaterial({ color: 0xc9ccd0, metalness: 1, roughness: 0.3 });
  const flames: THREE.Mesh[] = [];
  const flameMat = new THREE.MeshBasicMaterial({ color: 0xffa24a, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false });
  for (const sx of [-1, 1]) {
    const x = sx * 0.13;
    mesh(rodGeometry([V(x, rod, -bd / 2), V(x, rod, bd / 2)], rod * 0.85, 0.01));
    const ring = new THREE.TorusGeometry(0.037, rod * 0.85, 6, 28);
    ring.rotateX(Math.PI / 2);
    ring.translate(x, 0.03, 0);
    mesh(ring);
    mesh(new THREE.CylinderGeometry(0.033, 0.033, 0.062, 24).translate(x, 0.031 + 0.0005, 0), can);
    mesh(new THREE.CylinderGeometry(0.031, 0.0335, 0.004, 24).translate(x, 0.0635, 0), lid);
    mesh(new THREE.CylinderGeometry(0.004, 0.004, 0.008, 10).translate(x, 0.069, 0), new THREE.MeshStandardMaterial({ color: 0x3a3530, roughness: 0.9 }));
    const f = new THREE.Mesh(new THREE.ConeGeometry(0.009, 0.045, 12, 1, true).translate(0, 0.0225, 0), flameMat);
    f.position.set(x, 0.073, 0);
    f.renderOrder = 2;
    g.add(f);
    flames.push(f);
  }
  return { group: g, flames };
}

/** A solid stainless serving spoon: an oval bowl, its opening at the origin, a neck and a handle cranked up to +z. */
function servingSpoon(): THREE.Group {
  const g = new THREE.Group();
  const steel = new THREE.MeshStandardMaterial({ color: 0xe1e4e8, metalness: 1, roughness: 0.12, side: THREE.DoubleSide });
  // The bowl: the lower half of an ellipsoid, opening up.
  const bowl = new THREE.SphereGeometry(1, 28, 10, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2);
  bowl.scale(BOWL.w / 2, BOWL.depth, BOWL.l / 2);
  const rim = new THREE.TorusGeometry(1, 0.0014, 6, 48);
  rim.rotateX(Math.PI / 2);
  rim.scale(BOWL.w / 2, 1, BOWL.l / 2);
  // The handle: a flat bar widening toward its end, its section an oval 2.6 mm thick.
  const sh = new THREE.Shape();
  const w0 = 0.0065;
  const w1 = 0.0115;
  sh.moveTo(-w0, 0);
  sh.lineTo(w0, 0);
  sh.quadraticCurveTo(w1, HANDLE_LEN * 0.7, w1 * 0.95, HANDLE_LEN - 0.012);
  sh.quadraticCurveTo(w1 * 0.9, HANDLE_LEN, 0, HANDLE_LEN);
  sh.quadraticCurveTo(-w1 * 0.9, HANDLE_LEN, -w1 * 0.95, HANDLE_LEN - 0.012);
  sh.quadraticCurveTo(-w1, HANDLE_LEN * 0.7, -w0, 0);
  const handle = new THREE.ExtrudeGeometry(sh, { depth: 0.0026, bevelEnabled: true, bevelThickness: 0.0006, bevelSize: 0.0006, bevelSegments: 1, curveSegments: 10 });
  handle.translate(0, 0, -0.0013);
  // Laid along +z (the shape's length is its y), then cranked up from the neck.
  handle.rotateX(Math.PI / 2);
  handle.rotateX(-CRANK);
  handle.translate(NECK.x, NECK.y, NECK.z);
  const solid = new THREE.MeshStandardMaterial({ color: 0xe1e4e8, metalness: 1, roughness: 0.12 });
  for (const [geo, mat] of [[bowl, steel], [rim, solid], [handle, solid]] as const) {
    const m = new THREE.Mesh(geo, mat);
    m.castShadow = true;
    m.receiveShadow = true;
    g.add(m);
  }
  return g;
}

/** A 10.5 in white china plate: foot ring, well and rim, closed so its edge has thickness. */
function plateGeometry(): THREE.BufferGeometry {
  const prof = [
    [0, WELL_Y],
    [0.082, WELL_Y],
    [0.098, 0.0125],
    [0.122, 0.0175],
    [RIM_R, RIM_Y],
    [PLATE_R, RIM_Y - 0.002],
    [RIM_R - 0.001, RIM_Y - 0.004],
    [0.118, 0.0128],
    [0.092, 0.0068],
    [0.078, 0.0044],
    [0.074, 0],
    [0.068, 0],
    [0.064, 0.0036],
    [0, 0.0036],
  ].map(([x, y]) => new THREE.Vector2(x!, y!));
  // The lathe runs the profile outward along the top and back along the underside: reversed, its faces look out.
  const g = new THREE.LatheGeometry(prof.reverse(), 64);
  g.computeVertexNormals();
  return g;
}

/** A tent card for the buffet: a folded card, the dish's name printed on both faces. */
function tentCard(name: string): THREE.Group {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 256;
  const x = c.getContext("2d")!;
  x.fillStyle = "#f6f3ec";
  x.fillRect(0, 0, 512, 256);
  x.strokeStyle = "#c9c2b4";
  x.lineWidth = 6;
  x.strokeRect(14, 14, 484, 228);
  x.fillStyle = "#2a2622";
  x.textAlign = "center";
  x.textBaseline = "middle";
  let size = 64;
  do {
    x.font = `600 ${size}px Georgia, 'Times New Roman', serif`;
    size -= 2;
  } while (x.measureText(name).width > 450 && size > 24);
  x.fillText(name, 256, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  const mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85, metalness: 0 });
  const back = new THREE.MeshStandardMaterial({ color: 0xf6f3ec, roughness: 0.85 });
  const g = new THREE.Group();
  const W = 0.13;
  const Hh = 0.07;
  const lean = 0.32;
  for (const s of [1, -1]) {
    const face = new THREE.Mesh(new THREE.BoxGeometry(W, Hh, 0.0006), [back, back, back, back, mat, back]);
    face.geometry.translate(0, Hh / 2, 0);
    // Each face's foot out by its lean, its top in, so the two meet in the fold along the top.
    face.position.set(0, 0, s * Math.sin(lean) * Hh);
    face.rotation.set(-s * lean, s > 0 ? 0 : Math.PI, 0);
    face.castShadow = true;
    face.receiveShadow = true;
    g.add(face);
  }
  return g;
}

/** A least-squares planar map from a mesh's (x, z) to its texture coordinates, to texture a portion as its pan's food. */
function planarUv(mesh: THREE.Mesh): (x: number, z: number) => [number, number] {
  const p = mesh.geometry.attributes.position as THREE.BufferAttribute;
  const uv = mesh.geometry.attributes.uv as THREE.BufferAttribute | undefined;
  if (!uv) return () => [0.5, 0.5];
  // Normal equations for u = a x + b z + c (and v alike).
  const M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const ru = [0, 0, 0];
  const rv = [0, 0, 0];
  for (let i = 0; i < p.count; i++) {
    const f = [p.getX(i), p.getZ(i), 1];
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) M[a * 3 + b]! += f[a]! * f[b]!;
      ru[a]! += f[a]! * uv.getX(i);
      rv[a]! += f[a]! * uv.getY(i);
    }
  }
  const m = new THREE.Matrix3().fromArray(M).transpose().invert();
  const su = V(...(ru as [number, number, number])).applyMatrix3(m);
  const sv = V(...(rv as [number, number, number])).applyMatrix3(m);
  mesh.geometry.computeBoundingBox();
  const bb = mesh.geometry.boundingBox!;
  const ox = (bb.min.x + bb.max.x) / 2;
  const oz = (bb.min.z + bb.max.z) / 2;
  return (x, z) => [su.x * (x + ox) + su.y * (z + oz) + su.z, sv.x * (x + ox) + sv.y * (z + oz) + sv.z];
}

/** A heaped portion: an oval mound (base at y 0), lumpy, textured as its pan's food by `uvOf`. */
function mound(rx: number, rz: number, h: number, seed: number, uvOf: ((x: number, z: number) => [number, number]) | null): THREE.BufferGeometry {
  const g = new THREE.SphereGeometry(1, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2);
  const p = g.attributes.position as THREE.BufferAttribute;
  const uv = g.attributes.uv as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    const y = p.getY(i);
    const z = p.getZ(i);
    const n = 1 + 0.09 * Math.sin(7 * x + seed) * Math.cos(6 * z + 2 * seed) + 0.05 * Math.sin(13 * y + 3 * seed);
    const X = x * rx * n;
    const Z = z * rz * n;
    // Flattened toward the rim of the heap, as food slumps.
    const Y = Math.max(0, y) ** 1.25 * h * n;
    p.setXYZ(i, X, Y, Z);
    if (uvOf) {
      const [u, v] = uvOf(X, Z);
      uv.setXY(i, u, v);
    }
  }
  g.computeVertexNormals();
  return g;
}

/** A braised piece: a rounded, uneven lump (base at y 0). */
function chunk(sx: number, sy: number, sz: number, seed: number, density: number): THREE.BufferGeometry {
  const g = new THREE.SphereGeometry(1, 14, 10);
  const p = g.attributes.position as THREE.BufferAttribute;
  const uv = g.attributes.uv as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    const y = p.getY(i);
    const z = p.getZ(i);
    // Squarer than a sphere, and lumpy.
    const sq = (v: number) => Math.sign(v) * Math.abs(v) ** 0.7;
    const n = 1 + 0.12 * Math.sin(5 * x + seed) * Math.cos(4 * z + 2 * seed) + 0.06 * Math.sin(9 * y + seed);
    const X = sq(x) * sx * 0.5 * n;
    const Y = (sq(y) * 0.5 + 0.5) * sy * n;
    const Z = sq(z) * sz * 0.5 * n;
    p.setXYZ(i, X, Y, Z);
    uv.setXY(i, (X + Z * 0.6) * density + seed * 0.13, (Y + Z * 0.4) * density + seed * 0.07);
  }
  g.computeVertexNormals();
  return g;
}

/** A golden roast skin for the chicken: mottled browns, a little gloss of the braise on it. */
function chickenMaterial(): THREE.MeshPhysicalMaterial {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const x = c.getContext("2d")!;
  x.fillStyle = "#b9783a";
  x.fillRect(0, 0, 128, 128);
  let s = 7;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 260; i++) {
    const t = r();
    x.fillStyle = t < 0.5 ? `rgba(122,66,26,${0.25 + 0.3 * r()})` : `rgba(222,168,96,${0.2 + 0.3 * r()})`;
    x.beginPath();
    x.ellipse(r() * 128, r() * 128, 2 + 7 * r(), 2 + 5 * r(), r() * Math.PI, 0, Math.PI * 2);
    x.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return new THREE.MeshPhysicalMaterial({ map: tex, roughness: 0.42, metalness: 0, clearcoat: 0.45, clearcoatRoughness: 0.3 });
}

/** Close-cropped hair: fine short strands over a darker root, in a person's hair colour. */
const cropCanvas = (() => {
  let c: HTMLCanvasElement | null = null;
  return () => {
    if (c) return c;
    c = document.createElement("canvas");
    c.width = c.height = 256;
    const x = c.getContext("2d")!;
    x.fillStyle = "#6a6a6a";
    x.fillRect(0, 0, 256, 256);
    let s = 11;
    const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
    x.lineCap = "round";
    for (let i = 0; i < 5200; i++) {
      const g = Math.round(90 + 150 * r());
      x.strokeStyle = `rgba(${g},${g},${g},${0.35 + 0.4 * r()})`;
      x.lineWidth = 0.6 + 0.9 * r();
      const px = r() * 256;
      const py = r() * 256;
      const a = Math.PI / 2 + (r() - 0.5) * 0.7;
      const l = 2 + 4 * r();
      x.beginPath();
      x.moveTo(px, py);
      x.lineTo(px + Math.cos(a) * l, py + Math.sin(a) * l);
      x.stroke();
    }
    return c;
  };
})();
/** A sauce that shows its colour seen from the buffet's far side (the fixture's, glossy under a mirror clearcoat, spreads
 *  the studio's lights over the whole pan from there). */
function calmSauce(m: THREE.MeshPhysicalMaterial): void {
  m.envMapIntensity = 0.5;
  m.roughness = 0.45;
  m.specularIntensity = 0.5;
  m.clearcoat = 0.25;
  m.clearcoatRoughness = 0.25;
}
function cropMaterial(hair: string): THREE.MeshStandardMaterial {
  const tex = new THREE.CanvasTexture(cropCanvas());
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  tex.colorSpace = THREE.SRGBColorSpace;
  return new THREE.MeshStandardMaterial({ color: new THREE.Color(hair).multiplyScalar(1.3), map: tex, roughness: 0.78, metalness: 0 });
}

/**
 * A guest, not a cook: the jacket in the guest's colour (its buttons a shade darker), no apron, and the skull cap
 * worn as a short crop of their hair (the body's own hair is cut to sit under a cap, so without one the scalp shows).
 * Each guest's materials are their own copies: the body's are shared with every cook of that build on the page.
 */
function dress(st: Staff, p: (typeof POOL)[number]): void {
  const part = (role: string) => st.group.getObjectByName(`${st.group.name}-${role}`) as THREE.Mesh | undefined;
  const apron = part("apron");
  if (apron) apron.visible = false;
  const tint = (role: string, c: THREE.Color) => {
    const m = part(role);
    if (!m || Array.isArray(m.material)) return;
    const mat = (m.material as THREE.MeshStandardMaterial).clone();
    mat.color.copy(c);
    m.material = mat;
  };
  const jacket = new THREE.Color(p.jacket);
  tint("whites", jacket);
  // Chef whites shine like cotton twill, white; a guest's jacket keeps a faint sheen of its own colour, so a dark one
  // stays dark.
  const coat = part("whites")?.material;
  if (coat instanceof THREE.MeshPhysicalMaterial) {
    coat.sheen = 0.3;
    coat.sheenRoughness = 0.8;
    coat.sheenColor.copy(jacket).multiplyScalar(2.5);
  }
  tint("buttons", jacket.clone().multiplyScalar(0.55));
  const cap = part("cap");
  if (cap) cap.material = cropMaterial(p.hair);
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The lunch, planned: each guest's routine and the times of their plate and their serves.                         */
/* ------------------------------------------------------------------------------------------------------------ */
interface Serve {
  slot: number;
  t0: number;
}
interface GuestPlan {
  g: number;
  pool: number;
  routine: Routine;
  /** Film second the routine starts (off stage), and ends (off stage again). */
  t0: number;
  t1: number;
  /** Film seconds: the plate taken (the start of the pick), each serve's start. */
  pick: number;
  serves: Serve[];
  slots: number[];
}

/** When each phase of a serve begins, as a share of the serve. */
const SV = { dig: 0.14, scoop: 0.3, lift: 0.3, carry: 0.44, tip: 0.6, slide: 0.62, back: 0.72, over: 0.83, rest: 0.89 } as const;

export function mountTrayLab(root: HTMLElement): void {
  const mountT0 = performance.now();
  const stageEl = root.querySelector<HTMLElement>("[data-tc-stage]");
  const canvas = root.querySelector<HTMLCanvasElement>("[data-tc-canvas]");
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
  const lights = studioLights(scene, new THREE.Vector3(0, 0.95, 0.2), 3.6, phone ? 1024 : 2048);
  lights.key.position.set(1.6, 6.2, -3.4);
  lights.key.intensity = 1.5;
  lights.key.shadow.normalBias = 0.02;
  lights.rim.position.set(-3.0, 3.6, 3.8);
  lights.rim.intensity = 0.6;
  lights.hemi.intensity = 0.5;
  {
    const floor = tilePlane(12, 8);
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(0, 0, 0.6);
    scene.add(floor);
  }
  scene.add(linen());

  // The chafers: rack, water pan, food pan; a spoon in each.
  const flames: THREE.Mesh[] = [];
  const waterPan = (() => {
    const s = new Shop(detail, "water-pan");
    tilePan(s, WATER.w, WATER.d, WATER.h, -1, 0, false, 5);
    return s.build().group;
  })();
  for (let s = 0; s < SLOTS; s++) {
    const r = chaferRack();
    r.group.position.set(SLOT_X[s]!, TABLE.h, CZ);
    scene.add(r.group);
    flames.push(...r.flames);
    const w = s === 0 ? waterPan : waterPan.clone();
    w.position.set(SLOT_X[s]!, RACK_TOP - WATER.h, CZ);
    scene.add(w);
  }

  /** A smallware pan of braise or rice at a place: its model, its food joint, and the chunk and sauce materials. */
  const smallPan = (s: number, food: 0 | 1) => {
    const m = buildFixture(PAN.id, PAN, detail);
    m.hooks.set?.("food", food);
    m.hooks.set?.("fill", FULL);
    m.group.position.set(SLOT_X[s]! - PAN.w / 2, PAN_BASE, CZ + PAN.d / 2);
    scene.add(m.group);
    return m;
  };
  const beefPan = smallPan(0, 0);
  const chickenPan = smallPan(1, 0);
  const ricePan = smallPan(3, 1);
  /** The food meshes of a smallware pan: those on its food's joint (each food rides its own, "food_0" the braise's,
   *  "food_1" the rice's). */
  const foodMeshes = (m: Model, food: 0 | 1 = 0) => {
    const out: THREE.Mesh[] = [];
    m.joints.get(`food_${food}`)?.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) out.push(o as THREE.Mesh);
    });
    return out;
  };
  // The braise's meshes: the sauce (the flat surface), the pieces (the most triangles).
  const braiseParts = (m: Model) => {
    const ms = foodMeshes(m);
    for (const x of ms) x.geometry.computeBoundingBox();
    const sauce = ms.find((x) => x.geometry.boundingBox!.max.y - x.geometry.boundingBox!.min.y < 0.006) ?? ms[0]!;
    const pieces = ms.reduce((a, b) => ((b.geometry.index?.count ?? 0) > (a.geometry.index?.count ?? 0) ? b : a), ms[0]!);
    return { sauce, pieces, all: ms };
  };
  const beefParts = braiseParts(beefPan);
  const chickenParts = braiseParts(chickenPan);
  // Turned half round on its joint (at the pan's middle), so its pieces do not lie where the beef's do.
  const chickenBed = chickenPan.joints.get("food_0");
  if (chickenBed) chickenBed.rotation.y = Math.PI;
  const chickenMat = chickenMaterial();
  chickenParts.pieces.material = chickenMat;
  // The chicken's braise is a lighter, golden jus.
  const jus = (chickenParts.sauce.material as THREE.MeshPhysicalMaterial).clone();
  jus.color.setRGB(1.0, 0.82, 0.6);
  calmSauce(jus);
  chickenParts.sauce.material = jus;
  // Pork: the beef's braise in a paler, ruddier sauce, its pieces lighter.
  const beefPieceMat = beefParts.pieces.material as THREE.MeshPhysicalMaterial;
  // Braised pork is tan, not the beef's dark red-brown: the meat's relief and sheen, its own colour.
  const porkPieceMat = beefPieceMat.clone();
  porkPieceMat.map = null;
  porkPieceMat.color.set("#8f5a36");
  // The sauces are this figure's own: the fixture's mirror a bright studio from above (a pan seen close reads as
  // empty steel), so here they reflect less and show their colour.
  const beefSauceMat = (beefParts.sauce.material as THREE.MeshPhysicalMaterial).clone();
  calmSauce(beefSauceMat);
  beefParts.sauce.material = beefSauceMat;
  const porkSauceMat = beefSauceMat.clone();
  porkSauceMat.color.setRGB(1.3, 1.1, 0.92);
  const riceSurface = foodMeshes(ricePan, 1).reduce((a, b) => ((b.geometry.index?.count ?? 0) > (a.geometry.index?.count ?? 0) ? b : a));

  // The mac and cheese: a pan drawn with the goods' mac, its surface lowered (and narrowed with the pan's draft) as
  // it is taken.
  const macPan = (() => {
    const s = new Shop(detail, "mac-pan");
    tilePan(s, PAN.w, PAN.d, PAN.h, TILE.mac, FULL, false, 21);
    const b = s.build();
    b.group.position.set(SLOT_X[2]!, PAN_BASE, CZ);
    scene.add(b.group);
    let surface: THREE.Mesh | null = null;
    b.group.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh && m.material === goodsMaterial() && !surface) surface = m;
    });
    return { group: b.group, surface: surface as THREE.Mesh | null };
  })();
  const macRest = macPan.surface ? { y: macPan.surface.position.y } : { y: 0 };
  /** cold.ts's food level for a fill (the surface's height over the pan's base), and its draft-narrowed size. */
  const macLevel = (fill: number) => 0.0008 + (PAN.h - 0.004 - 0.0008) * fill;
  const setMac = (fill: number) => {
    const sf = macPan.surface;
    if (!sf) return;
    const tap = PAN.h * 0.07;
    const k0 = macLevel(FULL) / PAN.h;
    const k = macLevel(fill) / PAN.h;
    const size = (w: number, kk: number) => w - 2 * tap * (1 - kk) - 2 * 0.0008 - 0.0015;
    sf.scale.set(size(PAN.w, k) / size(PAN.w, k0), 1, size(PAN.d, k) / size(PAN.d, k0));
    sf.position.y = macRest.y + macLevel(fill) - macLevel(FULL);
  };

  /** The food's surface (world height) in place s's pan at a fill: the smallware pans' beds rise to 8 mm under the
   *  rim, the mac's to 4 mm. */
  const surfaceY = (s: number, fill: number) => PAN_BASE + (s === 2 ? macLevel(fill) : 0.0008 + (PAN.h - 0.0088) * fill);

  // The spoons, one resting in each pan.
  const spoons = Array.from({ length: SLOTS }, () => {
    const sp = servingSpoon();
    scene.add(sp);
    return sp;
  });

  // The plates: the stack (one instanced mesh), and each guest's own once taken.
  const china = new THREE.MeshPhysicalMaterial({ color: 0xf5f3ee, roughness: 0.18, metalness: 0, clearcoat: 0.7, clearcoatRoughness: 0.08 });
  const plateGeo = plateGeometry();
  const stack = new THREE.InstancedMesh(plateGeo, china, STACK_N);
  stack.castShadow = true;
  stack.receiveShadow = true;
  {
    const m = new THREE.Matrix4();
    for (let i = 0; i < STACK_N; i++) {
      m.makeTranslation(STACK.x, TABLE.h + 0.002 + i * PLATE_PITCH, STACK.z);
      stack.setMatrixAt(i, m);
    }
  }
  scene.add(stack);
  const stackTop = (n: number) => V(STACK.x, TABLE.h + 0.002 + (n - 1) * PLATE_PITCH, STACK.z);

  // The tent cards, in front of each place on the guests' side.
  const cards: THREE.Group[] = [];
  const setCard = (s: number, name: string) => {
    const old = cards[s];
    if (old) {
      scene.remove(old);
      old.traverse((o) => {
        const m = o as THREE.Mesh;
        if (!m.isMesh) return;
        m.geometry.dispose();
        for (const x of [m.material].flat()) {
          (x as THREE.MeshStandardMaterial).map?.dispose();
          x.dispose();
        }
      });
    }
    const c = tentCard(name);
    c.position.set(SLOT_X[s]! + 0.17, TABLE.h + 0.002, EDGE_Z - 0.07);
    scene.add(c);
    cards[s] = c;
  };

  // The portions: built per guest and place as the lunch is planned.
  const portionMats = {
    sauce: beefSauceMat,
    beef: beefPieceMat,
    porkSauce: porkSauceMat,
    pork: porkPieceMat,
    jus,
    chicken: chickenMat,
    rice: riceSurface.material as THREE.Material,
    mac: (macPan.surface?.material as THREE.Material | undefined) ?? new THREE.MeshStandardMaterial({ color: 0xe9b23f, roughness: 0.6 }),
  };
  const sauceUv = planarUv(beefParts.sauce);
  const riceUv = planarUv(riceSurface);
  const macUv = macPan.surface ? planarUv(macPan.surface) : null;
  /** A portion for place s: a group with its base at its middle, on the plate's well. */
  const portion = (s: number, beef: BeefKey, seed: number): THREE.Group => {
    const g = new THREE.Group();
    const add = (geo: THREE.BufferGeometry, mat: THREE.Material, x = 0, y = 0, z = 0, ry = 0) => {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(x, y, z);
      m.rotation.y = ry;
      m.castShadow = true;
      m.receiveShadow = true;
      g.add(m);
    };
    if (s === 0 || s === 1) {
      const pool = s === 0 ? (beef === "pork" ? portionMats.porkSauce : portionMats.sauce) : portionMats.jus;
      add(mound(0.036, 0.031, 0.004, seed, sauceUv), pool);
      const mat = s === 0 ? (beef === "pork" ? portionMats.pork : portionMats.beef) : portionMats.chicken;
      if (s === 0) {
        add(chunk(0.034, 0.024, 0.028, seed + 1, 9), mat, -0.012, 0.002, -0.006, seed);
        add(chunk(0.03, 0.022, 0.026, seed + 2, 9), mat, 0.014, 0.002, 0.008, seed * 2);
      } else add(chunk(0.052, 0.03, 0.036, seed + 3, 6), mat, 0, 0.002, 0, seed);
    } else if (s === 2) add(mound(0.034, 0.03, 0.024, seed, macUv), portionMats.mac);
    else add(mound(0.034, 0.03, 0.026, seed, riceUv), portionMats.rice);
    return g;
  };

  /* -------------------------------------------------------------------------------------------------------- */
  /* The guests.                                                                                               */
  /* -------------------------------------------------------------------------------------------------------- */
  const pool = POOL.map((p) => {
    const st = makeStaff(p.cohort, detail, { seed: p.seed, cap: "skull", trousers: "black", shoes: "shoe", sleeves: "cuffed" });
    st.group.visible = false;
    scene.add(st.group);
    return st;
  });
  // The lunch waits for its guests: each is dressed once its body is in, and none is shown (nor the film run) before.
  let guestsIn = false;
  const dressing = Promise.all(pool.map((st, i) => st.ready.then(() => dress(st, POOL[i]!)))).then(() => {
    guestsIn = true;
  });

  // Settings.
  let beef: BeefKey = "chuck";
  let now = LATEST;
  let ago = 24;
  /**
   * Whole dollars, as a caterer costs a menu: each tray's cost rounded, and what it keeps its price less that, so a
   * tag's cost and keep add up to its price and the four trays' to the lunch's.
   */
  const whole = (rs: readonly Row[]): Row[] =>
    rs.map((r) => ({ ...r, cost: Math.round(r.cost), costThen: Math.round(r.costThen), kept: r.price - Math.round(r.cost), keptThen: r.price - Math.round(r.price - r.keptThen) }));
  let rows: Row[] = whole(menuRows(beef, now - ago, now));

  /** Each guest's plate (with its portions), built per plan. */
  let plates: { group: THREE.Group; portions: (THREE.Group | null)[] }[] = [];
  let plans: GuestPlan[] = [];
  let filmLen = 60;
  /** Per place, the film seconds its portions are scooped, in order. */
  let scoops: number[][] = [];
  /** Per guest, the film second they take their plate off the stack. */
  let pickAt: number[] = [];

  const ENTER: XZ = [5.4, 1.6];
  /** The first point of the way out, past the last tray. */
  const OFF: XZ = [SLOT_X[3]! - 0.75, GUEST_Z + 0.12];
  const EXIT: XZ = [-5.4, 1.6];
  /** Plan the lunch for the guests' plates: their routines, each held back where it would walk into the one ahead. */
  function planLunch(): void {
    const who = guestPlates(rows);
    const out: GuestPlan[] = [];
    for (let g = 0; g < PORTIONS; g++) {
      const pi = g % POOL.length;
      const st = pool[pi]!;
      const take = who[g]!;
      const waits = [0, 0, 0, 0, 0];
      const prev = out[g - 1];
      const prevPool = out[g - POOL.length];
      const build = () => {
        const steps: RoutineStep[] = [
          { kind: "walk", path: [[2.7, 1.15], [STACK.x, GUEST_Z]], speed: 1.05 },
          { kind: "turn", yaw: Math.PI },
          { kind: "stand", duration: PICK_S },
        ];
        for (let s = 0; s < SLOTS; s++) {
          steps.push({ kind: "stand", duration: waits[s]! });
          steps.push({ kind: "shuffle", to: [SLOT_X[s]!, GUEST_Z] });
          steps.push({ kind: "stand", duration: take.includes(s) ? SERVE_S : GLANCE_S });
        }
        steps.push({ kind: "stand", duration: waits[4]! });
        // Off the line: turn to the way out on the spot (its own step, so the guest behind knows when they go), walk.
        steps.push({ kind: "turn", yaw: Math.atan2(OFF[0] - SLOT_X[3]!, OFF[1] - GUEST_Z) });
        steps.push({ kind: "walk", path: [OFF, [-2.9, 1.2], EXIT], speed: 1.05 });
        return new Routine(st, { x: ENTER[0], z: ENTER[1], yaw: Math.atan2(2.7 - ENTER[0], 1.15 - ENTER[1]) }, steps, false);
      };
      // Step indices: 1 the turn at the stack, 2 the pick; for place s, 3 + 3s its wait, 4 + 3s the shuffle to it,
      // 5 + 3s the stand there; 15 the wait before leaving, 16 the turn to go, 17 the walk off.
      const shuffleI = (s: number) => 4 + 3 * s;
      const turnOffI = 16;
      const walkOffI = 17;
      let r = build();
      let t0 = 0;
      if (prev) {
        // On the stack's spot (the walk's end: they turn there to face the table) only once the guest ahead has
        // nearly reached the first tray; the pool's person free again.
        t0 = Math.max(prev.t0 + prev.routine.stepTimes[shuffleI(0) + 1]! - 0.1 - r.stepTimes[1]!, prev.t0 + 1.2);
        if (prevPool) t0 = Math.max(t0, prevPool.t1 + 0.5);
        for (let s = 0; s <= SLOTS; s++) {
          // Along the line to place s once the guest ahead has started away from it (from the last place, once they
          // are walking off it), and off the line once they are well on their way out.
          // Moving up behind someone along the line, a guest with the longer stride would close on them: they set off
          // late enough to arrive after them too.
          const P = prev.routine.stepTimes;
          const mineDur = s < SLOTS ? r.stepTimes[shuffleI(s) + 1]! - r.stepTimes[shuffleI(s)]! : 0;
          const theirs =
            prev.t0 +
            (s + 1 < SLOTS
              ? Math.max(P[shuffleI(s + 1)]! + 0.15, P[shuffleI(s + 1) + 1]! + 0.3 - mineDur)
              : s < SLOTS
                ? P[walkOffI]! + 0.35
                : P[walkOffI]! + 1.6);
          const mine = t0 + r.stepTimes[s < SLOTS ? shuffleI(s) : turnOffI]!;
          if (mine < theirs) {
            waits[s]! += theirs - mine;
            r = build();
          }
        }
      }
      const serves: Serve[] = take.map((s) => ({ slot: s, t0: t0 + r.stepTimes[5 + 3 * s]! }));
      out.push({ g, pool: pi, routine: r, t0, t1: t0 + r.duration, pick: t0 + r.stepTimes[2]!, serves, slots: take });
    }
    plans = out;
    filmLen = Math.max(...out.map((p) => p.t1)) + END_HOLD_S;
    scoops = Array.from({ length: SLOTS }, (_, s) =>
      out
        .flatMap((p) => p.serves.filter((v) => v.slot === s).map((v) => v.t0 + SV.scoop * SERVE_S))
        .sort((a, b) => a - b),
    );
    pickAt = out.map((p) => p.pick + 0.33 * PICK_S);
    // The plates and their portions.
    // The old plates and their helpings go (the helpings ride in the scene, not on the plate: they start in a spoon).
    for (const pl of plates) {
      for (const o of [pl.group, ...pl.portions]) {
        if (!o) continue;
        scene.remove(o);
        o.traverse((x) => {
          const m = x as THREE.Mesh;
          if (m.isMesh && m.geometry !== plateGeo) m.geometry.dispose();
        });
      }
    }
    plates = out.map((p) => {
      const group = new THREE.Group();
      const dish = new THREE.Mesh(plateGeo, china);
      dish.castShadow = true;
      dish.receiveShadow = true;
      group.add(dish);
      group.visible = false;
      scene.add(group);
      const portions = Array.from({ length: SLOTS }, (_, s) => {
        if (!p.slots.includes(s)) return null;
        const q = portion(s, beef, 1 + p.g * 4 + s);
        q.visible = false;
        scene.add(q);
        return q;
      });
      return { group, portions };
    });
  }

  /* -------------------------------------------------------------------------------------------------------- */
  /* The spoon's poses through a serve, and the plate's in a hand.                                             */
  /* -------------------------------------------------------------------------------------------------------- */
  interface SPose {
    p: V3;
    q: THREE.Quaternion;
  }
  const qOf = (pitch: number, yaw: number, roll = 0) => new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch, yaw, roll, "YXZ"));
  /** The spoon at rest in place s's pan at a fill: its bowl down in the food, its handle on the pan's near rim. */
  const restPoseOf = (s: number, fill: number): SPose => {
    const bottom = Math.max(surfaceY(s, fill) + 0.006, PAN_BASE + 0.003 + BOWL.depth);
    const p = V(SLOT_X[s]! + 0.1, bottom, CZ - 0.01);
    const rimZ = CZ + PAN.d / 2 + 0.003;
    const rimY = PAN_RIM + 0.0045;
    // The pitch (bowl tipped forward, negative raising the handle) that lays the handle's underside on the rim.
    const at = (ph: number) => {
      const q = qOf(ph, SPOON_YAW);
      const n = NECK.clone().applyQuaternion(q).add(p);
      const d = HANDLE_DIR.clone().applyQuaternion(q);
      return n.y + d.y * ((rimZ - n.z) / d.z);
    };
    let lo = -0.6;
    let hi = 0.6;
    for (let i = 0; i < 30; i++) {
      const mid = (lo + hi) / 2;
      // A more negative pitch lifts the handle.
      if (at(mid) > rimY) lo = mid;
      else hi = mid;
    }
    return { p, q: qOf((lo + hi) / 2, SPOON_YAW) };
  };
  const restCache = new Map<string, SPose>();
  /** The spoon at rest for a place and a fill (worked out once: a bisection each time is a lot of garbage per frame). */
  const restPose = (s: number, fill: number): SPose => {
    const key = `${s}:${fill.toFixed(4)}`;
    let r = restCache.get(key);
    if (!r) restCache.set(key, (r = restPoseOf(s, fill)));
    return r;
  };
  const digPose = (s: number, fill: number): SPose => {
    const r = restPose(s, fill);
    // Tipped forward the bowl reaches about 2.7 cm under its opening: kept that far off the pan's floor.
    const y = Math.max(surfaceY(s, fill) - 0.004 + BOWL.depth, PAN_BASE + 0.002 + 0.027);
    return { p: V(SLOT_X[s]! + 0.08, y, CZ - 0.055), q: qOf(new THREE.Euler().setFromQuaternion(r.q, "YXZ").x - 0.28, SPOON_YAW) };
  };
  const liftPose = (s: number): SPose => ({ p: V(SLOT_X[s]! + 0.06, PAN_RIM + 0.09, CZ + 0.02), q: qOf(0, SPOON_YAW) });
  /** Over a slot of the plate held at body placement (x, z, yaw): the bowl level, its handle toward the right hand. */
  const platePose = (st: Staff, slot: number, plate: THREE.Object3D): SPose => {
    const [sx, sz] = ON_PLATE[slot]!;
    const p = V(sx, WELL_Y + 0.072, sz).applyMatrix4(plate.matrixWorld);
    // The handle from the bowl out to the body's right and a little back: in body space (-0.9, -0.44), turned by the
    // body's yaw (the hand then sits out by the right hip, not cramped against the belly).
    const yaw = st.placement.yaw + Math.atan2(-0.9, -0.44);
    return { p, q: qOf(0, yaw) };
  };
  const tipped = (a: SPose): SPose => ({ p: a.p.clone().add(V(0, 0.005, 0)), q: a.q.clone().multiply(new THREE.Quaternion().setFromAxisAngle(V(0, 0, 1), -1.0)) });
  const blendPose = (a: SPose, b: SPose, k: number, out: SPose) => {
    out.p.lerpVectors(a.p, b.p, k);
    out.q.slerpQuaternions(a.q, b.q, k);
    return out;
  };

  /* -------------------------------------------------------------------------------------------------------- */
  /* Showing the lunch at film second t.                                                                        */
  /* -------------------------------------------------------------------------------------------------------- */
  const shown = { t: -1, taken: [0, 0, 0, 0], active: 0, doing: "" };
  let poseBuf: BodyPose | null = null;
  const tmpQ = new THREE.Quaternion();
  const tmpM = new THREE.Matrix4();
  const restHand: [V3, V3] = [V(), V()];
  const sp: SPose = { p: V(), q: new THREE.Quaternion() };
  const gripB = V();
  const handFingers = V();
  const handFacing = V();
  const UP = V(0, 1, 0);
  const platePos = V();
  /** The plates on the stack when guest g comes to it. */
  const stackLeft = (g: number) => STACK_N - pickAt.filter((x) => x < pickAt[g]!).length;
  const takenAt = (s: number, t: number) => {
    let n = 0;
    for (const x of scoops[s] ?? []) if (x <= t) n++;
    return n;
  };
  /** Pose a spoon (its group) by its bowl's pose. */
  const putSpoon = (s: number, a: SPose) => {
    spoons[s]!.position.copy(a.p);
    spoons[s]!.quaternion.copy(a.q);
  };
  const gripOf = (a: SPose, out: V3) => out.copy(SPOON_GRIP).applyQuaternion(a.q).add(a.p);
  const axisOf = (a: SPose, out: V3) => out.copy(HANDLE_DIR).applyQuaternion(a.q).negate();
  const upOf = (a: SPose, out: V3) => out.set(0, 1, 0).applyQuaternion(a.q);
  const ortho = (axis: V3, up: V3) => up.addScaledVector(axis, -up.dot(axis)).normalize();

  function show(t: number): void {
    // The trays: their food down by the portions scooped so far.
    const taken = [0, 1, 2, 3].map((s) => takenAt(s, t));
    beefPan.hooks.set?.("fill", fillAfter(taken[0]!));
    chickenPan.hooks.set?.("fill", fillAfter(taken[1]!));
    setMac(fillAfter(taken[2]!));
    ricePan.hooks.set?.("fill", fillAfter(taken[3]!));
    // The stack: a plate fewer for each taken.
    const off = pickAt.filter((x) => x <= t).length;
    stack.count = Math.max(0, STACK_N - off);
    // The spoons at rest; a serve below takes one up.
    const inHand = [false, false, false, false];
    let active = 0;
    let doing = "";
    for (const pl of plates) {
      pl.group.visible = false;
      for (const q of pl.portions) if (q) q.visible = false;
    }
    for (const st of pool) st.group.visible = false;
    for (const plan of plans) {
      const local = t - plan.t0;
      if (!guestsIn || local < 0 || local > plan.routine.duration) continue;
      active++;
      const st = pool[plan.pool]!;
      st.group.visible = true;
      plan.routine.apply(local);
      st.group.updateMatrixWorld(true);
      st.hand("L").getWorldPosition(restHand[0]);
      st.hand("R").getWorldPosition(restHand[1]);
      const q = copyPose((poseBuf ??= newPose()), st.current);
      const plate = plates[plan.g]!;
      // The plate: taken off the stack in the left hand by its rim, the hand sliding under it as it comes up, held
      // there to the end. The plate is placed from the grip the arm is aimed at (the IK holds it there).
      const pk = (t - plan.pick) / PICK_S;
      let plateOn = false;
      if (pk >= 0) {
        plateOn = true;
        const top = stackTop(stackLeft(plan.g));
        const m = smooth(0.33, 0.78, pk);
        gripB.lerpVectors(PALM_PICK_B, PALM_CARRY_B, m);
        // The plate's middle, in the world: on the stack, then up off it in a low arc to where the hand carries it.
        const held = st.toWorld(PLATE_B.clone());
        platePos.lerpVectors(top, held, m);
        platePos.y += 0.035 * Math.sin(Math.PI * m);
        const at = platePos.clone().add(st.toWorld(gripB.clone()).sub(st.toWorld(PLATE_B.clone())));
        // The hand's turn from taking the rim (fingers down, palm in) to carrying (fingers in, palm up).
        handFingers.set(0, -1, 0).lerp(FINGERS_B, m).normalize();
        handFacing.copy(FINGERS_B).lerp(UP, m).normalize();
        palmAt(st, q, 0, smooth(0, 0.33, pk), at, handFingers, handFacing, restHand[0]);
        // Bending to the stack for it (it is lower with every plate taken), upright again as it comes up.
        // (Over weighted: the last plates are 63 cm under the shoulder and a third of a metre ahead.)
        if (pk < 1) leanFor(st, q, 0, at, 1.6 * smooth(0, 0.33, pk) * (1 - smooth(0.4, 0.9, pk)));
        if (pk < 0.33) q.gaze.copy(st.toBody(top));
        if (pk < 1) doing = `Guest ${plan.g + 1} of ${PORTIONS} takes a plate`;
        const pg = plate.group;
        pg.visible = true;
        pg.position.copy(platePos);
        pg.rotation.set(0, st.placement.yaw, 0);
        pg.updateMatrixWorld(true);
      }
      // The serves: the spoon from its rest in the pan, through the food, over to the plate and back.
      let reach: { at: V3; w: number; slot: number } | null = null;
      for (const v of plan.serves) {
        const k = (t - v.t0) / SERVE_S;
        if (k < 0 || k > 1) continue;
        const s = v.slot;
        inHand[s] = true;
        const before = takenAt(s, v.t0 + SV.scoop * SERVE_S - 1e-6);
        const r0 = restPose(s, fillAfter(before));
        const r1 = restPose(s, fillAfter(before + 1));
        const dig = digPose(s, fillAfter(before));
        const lift = liftPose(s);
        const over = platePose(st, s, plate.group);
        const tip = tipped(over);
        let a: SPose;
        if (k < SV.dig) a = r0;
        else if (k < SV.lift) a = blendPose(r0, dig, smooth(SV.dig, SV.lift, k), sp);
        else if (k < SV.carry) a = blendPose(dig, lift, smooth(SV.lift, SV.carry, k), sp);
        else if (k < SV.tip) a = blendPose(lift, over, smooth(SV.carry, SV.tip, k), sp);
        else if (k < SV.back) a = blendPose(over, tip, smooth(SV.tip, SV.back, k), sp);
        else if (k < SV.over) a = blendPose(tip, lift, smooth(SV.back, SV.over, k), sp);
        else if (k < SV.rest) a = blendPose(lift, r1, smooth(SV.over, SV.rest, k), sp);
        else a = r1;
        const w = k < SV.dig ? smooth(0, SV.dig, k) : k > SV.rest ? 1 - smooth(SV.rest, 1, k) : 1;
        putSpoon(s, a);
        const g = gripOf(a, V());
        hold(st, q, 1, w, "tool", g, axisOf(a, V()), ortho(axisOf(a, V()), upOf(a, V())), 0.0085, 1, restHand[1]);
        reach = { at: g, w, slot: s };
        q.gaze.copy(st.toBody(k < SV.carry || k > SV.over ? V(SLOT_X[s]!, PAN_RIM, CZ) : over.p));
        doing = `Guest ${plan.g + 1} of ${PORTIONS} takes ${s === 0 ? "some " : ""}${TRAYS[rows[s]!.key].name.toLowerCase()}`;
      }
      if (reach) leanFor(st, q, 1, reach.at, reach.w);
      st.clock(local + 1e-4);
      st.pose(q);
      // The spoon goes where the fist has it (the arm can fall a centimetre or two short of a far or twisted aim),
      // turned as planned; resting in the pan until the hand has hold of it.
      if (reach) {
        st.group.updateMatrixWorld(true);
        const k = smooth(0.85, 1, reach.w);
        if (k > 0) spoons[reach.slot]!.position.add(st.hand("R").getWorldPosition(V()).sub(reach.at).multiplyScalar(k));
      }
      // The portions: on the plate, or on their way to it in the spoon's bowl.
      if (plateOn) {
        const pg = plate.group;
        for (const v of plan.serves) {
          const por = plate.portions[v.slot];
          if (!por) continue;
          const k = (t - v.t0) / SERVE_S;
          if (k < SV.scoop) continue;
          por.visible = true;
          const [sx, sz] = ON_PLATE[v.slot]!;
          const onPlate = V(sx, WELL_Y - 0.0005, sz).applyMatrix4(pg.matrixWorld);
          if (k >= SV.back) {
            por.position.copy(onPlate);
            por.quaternion.setFromEuler(pg.rotation);
            por.scale.setScalar(PORTION_SCALE);
            continue;
          }
          // In the bowl: on its floor, turned with it.
          const s = v.slot;
          const sg = spoons[s]!;
          sg.updateMatrixWorld(true);
          const inBowl = V(0, -BOWL.depth + 0.004, 0).applyMatrix4(sg.matrixWorld);
          const f = smooth(SV.slide, SV.back, k);
          por.position.lerpVectors(inBowl, onPlate, f);
          tmpQ.setFromRotationMatrix(tmpM.extractRotation(sg.matrixWorld));
          por.quaternion.slerpQuaternions(tmpQ, new THREE.Quaternion().setFromEuler(pg.rotation), f);
          por.scale.setScalar(IN_BOWL_SCALE + (PORTION_SCALE - IN_BOWL_SCALE) * f);
        }
      }
    }
    for (let s = 0; s < SLOTS; s++) if (!inHand[s]) putSpoon(s, restPose(s, fillAfter(taken[s]!)));
    shown.t = t;
    shown.taken = taken;
    shown.active = active;
    shown.doing = doing;
  }

  /* -------------------------------------------------------------------------------------------------------- */
  /* The numbers: tags over the trays, the HUD, tiles, the matrix and the prices.                               */
  /* -------------------------------------------------------------------------------------------------------- */
  const hudEl = stageEl.querySelector<HTMLElement>(".tc-hud");
  const hudClock = stageEl.querySelector<HTMLElement>("[data-tc-hud-clock]");
  const hudDoing = stageEl.querySelector<HTMLElement>("[data-tc-hud-doing]");
  const tagEls = [0, 1, 2, 3].map((s) => stageEl.querySelector<HTMLElement>(`[data-tc-tag="${s}"]`));
  // Under each tag a dot for each of the tray's 20 portions, hollow once it is served.
  const dots = tagEls.map((el) => {
    const row = el?.querySelector<HTMLElement>(".tc-dots");
    if (!row) return [];
    row.textContent = "";
    return Array.from({ length: PORTIONS }, () => row.appendChild(document.createElement("u")));
  });
  const dotsShown = [-1, -1, -1, -1];
  /** Each tag's anchor (the table's edge under its tray, stage pixels) and size (0: to be measured). */
  const tagAt = [0, 1, 2, 3].map(() => ({ x: 0, y: 0, w: 0, h: 0, vis: false }));
  const statusEl = root.querySelector<HTMLElement>("[data-tc-status]");
  const matrixEl = root.querySelector<HTMLElement>("[data-tc-matrix]");
  const pricesEl = root.querySelector<HTMLElement>("[data-tc-prices]");
  const nowIn = root.querySelector<HTMLInputElement>("[data-tc-now]");
  const nowOut = root.querySelector<HTMLElement>("[data-tc-now-val]");
  const agoBtns = [...root.querySelectorAll<HTMLButtonElement>("[data-tc-ago]")];
  const beefBtns = [...root.querySelectorAll<HTMLButtonElement>("[data-tc-beef]")];
  const playBtn = root.querySelector<HTMLButtonElement>("[data-tc-play]");
  const timeIn = root.querySelector<HTMLInputElement>("[data-tc-time]");
  const timeOut = root.querySelector<HTMLElement>("[data-tc-time-val]");
  const set = (k: string, v: string) => {
    const el = root.querySelector<HTMLElement>(`[data-tc-${k}]`);
    if (el && el.textContent !== v) el.textContent = v;
  };
  const usd = (x: number) => `$${Math.round(x)}`;
  /** The beef tray's three makings, by their meat. */
  const CUT: Record<BeefKey, string> = { chuck: "chuck", round: "round roast", pork: "pork" };
  /** The places' short names, for a narrow stage's tags. */
  const SHORT = ["Beef", "Chicken", "Mac", "Rice"] as const;
  const pct = (x: number) => `${x >= 0 ? "up" : "down"} ${Math.abs(Math.round(x * 100))}%`;
  const agoName = (m: number) => (m === 12 ? "a year" : m === 24 ? "two years" : `${m} months`);

  function renderNumbers(): void {
    const raw = menuRows(beef, now - ago, now);
    rows = whole(raw);
    const tot = lunchTotals(rows);
    const b = rows[0]!;
    const then = now - ago;
    set("cost", usd(b.cost));
    set("cost-s", `a tray of ${b.name.toLowerCase()} in ${monthShort(now)}; ${usd(b.costThen)} ${agoName(ago)} before, ${pct(raw[0]!.cost / raw[0]!.costThen - 1)}`);
    set("kept", usd(b.kept));
    set("kept-s", `of its ${usd(b.price)}; the beef as written kept ${usd(b.keptThen)} ${agoName(ago)} before`);
    set("lunch", `${usd(tot.kept)} of ${usd(tot.price)}`);
    set("lunch-s", `kept on the lunch for 20 after the ingredients; ${usd(tot.keptThen)} ${agoName(ago)} before`);
    set("left", `${tot.left} portions`);
    set("left-s", rows.map((r) => `${r.name.split(",")[0]!.replace("Braised ", "").toLowerCase()} ${r.left}`).join(", ") + ` of ${PORTIONS} each`);
    if (nowOut) nowOut.textContent = monthName(now) + (monthReported(now) ? "" : " (between September and November)");
    nowIn?.setAttribute("aria-valuetext", monthName(now));
    for (const bt of agoBtns) {
      const on = String(ago) === bt.dataset.tcAgo;
      if (bt.getAttribute("aria-pressed") !== String(on)) bt.setAttribute("aria-pressed", String(on));
    }
    for (const bt of beefBtns) {
      const on = beef === bt.dataset.tcBeef;
      if (bt.getAttribute("aria-pressed") !== String(on)) bt.setAttribute("aria-pressed", String(on));
    }
    if (statusEl) {
      const flag = b.kept < 0.5 * b.keptThen;
      const alts = BEEF_KEYS.filter((k) => k !== beef).map((k) => whole(menuRows(k, then, now))[0]!);
      // The other three trays: how what each keeps moved, where it moved by a twentieth or more.
      const othersMoved = () => {
        const names = ["", "chicken", "mac and cheese", "rice"];
        const moved = rows.slice(1).flatMap((r, i) => (Math.abs(r.kept / r.keptThen - 1) >= 0.05 ? [`the ${names[i + 1]} keeps ${usd(r.kept)} (it kept ${usd(r.keptThen)})`] : []));
        const still = rows.slice(1).flatMap((r, i) => (Math.abs(r.kept / r.keptThen - 1) < 0.05 ? [`the ${names[i + 1]}`] : []));
        const list = (a: string[]) => (a.length < 2 ? a.join("") : `${a.slice(0, -1).join(", ")} and ${a[a.length - 1]}`);
        if (!moved.length) return `The chicken, the mac and the rice hardly moved.`;
        const head = `Of the others, ${list(moved)}`;
        return still.length ? `${head}; ${list(still)} hardly moved.` : `${head}.`;
      };
      statusEl.textContent =
        `In ${monthName(now)} the ${b.name.toLowerCase()} costs ${usd(b.cost)} a tray to make and keeps ${usd(b.kept)} of its ${usd(b.price)}; ` +
        `${agoName(ago)} before, the beef as written kept ${usd(b.keptThen)}. ` +
        othersMoved() +
        ` ${CUT[alts[0]!.key as BeefKey][0]!.toUpperCase()}${CUT[alts[0]!.key as BeefKey].slice(1)} would keep ${usd(alts[0]!.kept)}, ${CUT[alts[1]!.key as BeefKey]} ${usd(alts[1]!.kept)}; ` +
        `of 100 guests, ${TRAYS.chuck.takes} take the chuck, ${TRAYS.round.takes} the round roast and ${TRAYS.pork.takes} the pork.` +
        (flag ? " The beef tray now keeps less than half what it did." : "");
      statusEl.dataset.state = b.kept < b.keptThen * 0.9 ? "warn" : "ok";
    }
    for (let s = 0; s < SLOTS; s++) if (!cards[s] || cards[s]!.userData.name !== rows[s]!.name) {
      setCard(s, rows[s]!.name);
      cards[s]!.userData.name = rows[s]!.name;
    }
    drawMatrix();
    drawPrices();
  }

  let matrixW = 0;
  function drawMatrix(): void {
    if (!matrixEl) return;
    const W = Math.round(clamp(matrixEl.clientWidth || 640, 300, 760));
    matrixW = W;
    const H = Math.round(W < 480 ? 300 : 280);
    const L = 44;
    const R = W - 12;
    const Tp = 14;
    const B = H - 34;
    const x0 = 35;
    const x1 = 85;
    const y1 = 240;
    const sx = (v: number) => L + ((R - L) * (v - x0)) / (x1 - x0);
    const sy = (v: number) => B - ((B - Tp) * v) / y1;
    const mx = rows.reduce((a, r) => a + r.takes, 0) / rows.length;
    const my = rows.reduce((a, r) => a + r.kept, 0) / rows.length;
    const COL = ["#f87171", "#fbbf24", "#facc15", "#e7e5e4"];
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">`;
    svg += `<line x1="${sx(mx).toFixed(1)}" x2="${sx(mx).toFixed(1)}" y1="${Tp}" y2="${B}" class="tc-q"/>`;
    svg += `<line x1="${L}" x2="${R}" y1="${sy(my).toFixed(1)}" y2="${sy(my).toFixed(1)}" class="tc-q"/>`;
    const narrow = W < 520;
    const Q = narrow ? ["Many, keep a lot", "Few, keep a lot", "Many, keep little", "Few, keep little"] : ["Popular, keeps a lot", "Less popular, keeps a lot", "Popular, keeps little", "Less popular, keeps little"];
    svg += `<text x="${R - 4}" y="${Tp + 12}" text-anchor="end" class="tc-ql">${Q[0]}</text>`;
    svg += `<text x="${L + 4}" y="${Tp + 12}" class="tc-ql">${Q[1]}</text>`;
    svg += `<text x="${R - 4}" y="${B - 6}" text-anchor="end" class="tc-ql">${Q[2]}</text>`;
    svg += `<text x="${L + 4}" y="${B - 6}" class="tc-ql">${Q[3]}</text>`;
    for (const v of [0, 50, 100, 150, 200]) svg += `<text x="${L - 6}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" class="tc-ax">$${v}</text>`;
    for (const v of [40, 50, 60, 70, 80]) svg += `<text x="${sx(v).toFixed(1)}" y="${B + 16}" text-anchor="middle" class="tc-ax">${v}</text>`;
    svg += `<text x="${((L + R) / 2).toFixed(1)}" y="${H - 2}" text-anchor="middle" class="tc-ax">Of 100 guests, how many take some</text>`;
    // Labels go where they clear every mark and every label already placed: right of their point, else left, above,
    // below, or a corner (11 px mono: ~6.7 px a letter). The corner labels, the points and the arrows are placed
    // first, then the four trays' labels, then the swaps'; the labels are drawn last, over the marks.
    const taken: [number, number, number, number][] = [];
    const clash = (b: [number, number, number, number]) =>
      b[0] < L - 4 || b[2] > W - 2 || b[1] < 0 || b[3] > B + 2 || taken.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]);
    const mark = (x: number, y: number, r: number) => taken.push([x - r, y - r, x + r, y + r]);
    taken.push([R - 4 - Q[0]!.length * 6.4, Tp, R, Tp + 15], [L, Tp, L + 4 + Q[1]!.length * 6.4, Tp + 15]);
    taken.push([R - 4 - Q[2]!.length * 6.4, B - 18, R, B - 2], [L, B - 18, L + 4 + Q[3]!.length * 6.4, B - 2]);
    let labels = "";
    const label = (x: number, y: number, text: string, cls: string) => {
      const w = text.length * 6.7;
      const at: { tx: number; ty: number; a: string; b: [number, number, number, number] }[] = [
        { tx: x + 10, ty: y + 4, a: "start", b: [x + 9, y - 6, x + 11 + w, y + 6] },
        { tx: x - 10, ty: y + 4, a: "end", b: [x - 11 - w, y - 6, x - 9, y + 6] },
        { tx: x, ty: y - 12, a: "middle", b: [x - w / 2 - 1, y - 22, x + w / 2 + 1, y - 9] },
        { tx: x, ty: y + 21, a: "middle", b: [x - w / 2 - 1, y + 10, x + w / 2 + 1, y + 23] },
        // Corners: under or over the point, the text ending or starting just past it.
        { tx: x + 6, ty: y + 21, a: "end", b: [x + 5 - w, y + 10, x + 7, y + 23] },
        { tx: x - 6, ty: y + 21, a: "start", b: [x - 7, y + 10, x - 5 + w, y + 23] },
        { tx: x + 6, ty: y - 12, a: "end", b: [x + 5 - w, y - 22, x + 7, y - 9] },
        { tx: x - 6, ty: y - 12, a: "start", b: [x - 7, y - 22, x - 5 + w, y - 9] },
      ];
      const c = at.find((c) => !clash(c.b)) ?? at[0]!;
      taken.push(c.b);
      labels += `<text x="${c.tx.toFixed(1)}" y="${c.ty.toFixed(1)}" text-anchor="${c.a}" class="${cls}">${text}</text>`;
    };
    // The other beef trays, hollow, where they would be now.
    const alts = BEEF_KEYS.filter((k) => k !== beef).map((k) => ({ k, r: whole(menuRows(k, now - ago, now))[0]! }));
    for (const { r } of alts) {
      svg += `<circle cx="${sx(r.takes).toFixed(1)}" cy="${sy(r.kept).toFixed(1)}" r="6" fill="none" stroke="#f87171" stroke-width="1.5" stroke-dasharray="3 2"/>`;
      mark(sx(r.takes), sy(r.kept), 7);
    }
    rows.forEach((r, s) => {
      const x = sx(r.takes);
      // Then: the tray as written (for a swap, the chuck, with its own following) at the earlier month's prices.
      const xa = sx(TRAYS[WRITTEN[s]!].takes);
      const ya = sy(r.keptThen);
      const yb = sy(r.kept);
      const len = Math.hypot(x - xa, yb - ya);
      if (len > 9) {
        const k = (len - 7) / len;
        svg += `<line x1="${xa.toFixed(1)}" y1="${ya.toFixed(1)}" x2="${(xa + (x - xa) * k).toFixed(1)}" y2="${(ya + (yb - ya) * k).toFixed(1)}" stroke="${COL[s]}" stroke-width="2" marker-end="url(#tc-arrow-${s})"/>`;
      }
      svg += `<defs><marker id="tc-arrow-${s}" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="${COL[s]}"/></marker></defs>`;
      svg += `<circle cx="${xa.toFixed(1)}" cy="${ya.toFixed(1)}" r="3" fill="${COL[s]}" opacity="0.5"/>`;
      svg += `<circle cx="${x.toFixed(1)}" cy="${yb.toFixed(1)}" r="6.5" fill="${COL[s]}" stroke="#111" stroke-width="1.5"/>`;
      mark(xa, ya, 4);
      mark(x, yb, 8);
      // The arrow too, so no label is struck through by it.
      for (let d = 6; d < len - 6; d += 6) mark(xa + ((x - xa) * d) / len, ya + ((yb - ya) * d) / len, 2.5);
    });
    for (const r of rows) {
      const name = r.name.replace("Braised ", "");
      label(sx(r.takes), sy(r.kept), `${name[0]!.toUpperCase() + name.slice(1)} ${usd(r.kept)}`, "tc-dl");
    }
    for (const { k, r } of alts) label(sx(r.takes), sy(r.kept), k === "round" ? "Round roast" : k === "pork" ? "Pork" : "Chuck", "tc-dl tc-alt");
    svg += labels;
    svg += `</svg>`;
    matrixEl.innerHTML = svg;
  }

  let pricesW = 0;
  const LINES: readonly [Ing, string, string][] = [
    ["chuck", "Chuck roast", "#f87171"],
    ["round", "Round roast", "#fb923c"],
    ["cheddar", "Cheddar", "#facc15"],
    ["pork", "Pork", "#f9a8d4"],
    ["legs", "Chicken legs", "#fbbf24"],
    ["rice", "Rice", "#e7e5e4"],
  ];
  function drawPrices(): void {
    if (!pricesEl) return;
    const W = Math.round(clamp(pricesEl.clientWidth || 640, 300, 760));
    pricesW = W;
    const H = 200;
    const L = 34;
    const R = W - 8;
    const Tp = 10;
    const B = H - 26;
    const yMax = 10;
    const sx = (i: number) => L + ((R - L) * i) / LATEST;
    const sy = (v: number) => B - ((B - Tp) * v) / yMax;
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">`;
    for (const v of [0, 2, 4, 6, 8, 10]) {
      svg += `<line x1="${L}" x2="${R}" y1="${sy(v).toFixed(1)}" y2="${sy(v).toFixed(1)}" class="tc-grid"/>`;
      svg += `<text x="${L - 5}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" class="tc-ax">$${v}</text>`;
    }
    for (let y = 0; y < 8; y++) svg += `<text x="${sx(y * 12).toFixed(1)}" y="${B + 16}" text-anchor="${y === 0 ? "start" : "middle"}" class="tc-ax">${W < 480 && y % 2 ? "" : 2019 + y}</text>`;
    // The span compared: from then to now.
    const then = now - ago;
    svg += `<rect x="${sx(then).toFixed(1)}" y="${Tp}" width="${(sx(now) - sx(then)).toFixed(1)}" height="${B - Tp}" class="tc-span"/>`;
    for (const [ing, , c] of LINES) {
      let d = "";
      for (let i = 0; i <= LATEST; i++) d += `${i ? "L" : "M"}${sx(i).toFixed(1)},${sy(priceAt(ing, i)).toFixed(1)}`;
      svg += `<path d="${d}" fill="none" stroke="${c}" stroke-width="${ing === "chuck" ? 2.4 : 1.6}"/>`;
      svg += `<circle cx="${sx(now).toFixed(1)}" cy="${sy(priceAt(ing, now)).toFixed(1)}" r="3" fill="${c}"/>`;
    }
    svg += `</svg>`;
    pricesEl.innerHTML = svg;
  }
  for (const el of [matrixEl, pricesEl])
    if (el)
      new ResizeObserver(() => {
        const W = Math.round(clamp(el.clientWidth || 640, 300, 760));
        if (Math.abs(W - (el === matrixEl ? matrixW : pricesW)) > 2) (el === matrixEl ? drawMatrix : drawPrices)();
      }).observe(el);

  const tagP = V();
  /** The lunch's clock: its 35 minutes over the film, the hold at its end on 12:35. */
  const clockOf = (t: number) => `12:${String(Math.min(35, Math.floor((t / Math.max(1, filmLen - END_HOLD_S)) * 35))).padStart(2, "0")}`;
  let timeDragging = false;
  function showHud(t: number): void {
    const clock = `${clockOf(t)}, lunch for ${PORTIONS}`;
    if (hudClock && hudClock.textContent !== clock) hudClock.textContent = clock;
    if (timeOut && timeOut.textContent !== clockOf(t)) timeOut.textContent = clockOf(t);
    if (timeIn && !timeDragging) {
      const v = String(Math.round((t / filmLen) * 1000));
      if (timeIn.value !== v) {
        timeIn.value = v;
        timeIn.setAttribute("aria-valuetext", clockOf(t));
        timeIn.style.setProperty("--p", `${(Number(v) / 10).toFixed(1)}%`);
      }
    }
    const doing =
      shown.doing ||
      (t > filmLen - END_HOLD_S - 0.5 ? "Lunch is over: what is left goes back" : plans[0] && t < plans[0].pick ? "Lunch is out, and the first guest comes in" : "The line moves on");
    if (hudDoing && hudDoing.textContent !== doing) hudDoing.textContent = doing;
    // Each tray's tag hangs on the linen below it, from the table's front edge (on a narrow stage a short one: the
    // tiles carry the money). Their text first; then, left to right, each drops below any neighbour it would overlap,
    // on a longer stem.
    const compact = stageW < 560;
    for (let s = 0; s < SLOTS; s++) {
      const el = tagEls[s];
      if (!el) continue;
      tagP.set(SLOT_X[s]!, TABLE.h - 0.015, -EDGE_Z - 0.012).project(camera);
      const vis = tagP.z < 1 && Math.abs(tagP.x) < 1.05 && Math.abs(tagP.y) < 1.05;
      el.hidden = !vis;
      tagAt[s]!.vis = vis;
      if (!vis) continue;
      tagAt[s]!.x = ((tagP.x + 1) / 2) * stageW;
      tagAt[s]!.y = ((1 - tagP.y) / 2) * stageH;
      if (el.hasAttribute("data-compact") !== compact) {
        el.toggleAttribute("data-compact", compact);
        tagAt[s]!.w = 0;
      }
      const r = rows[s]!;
      const name = compact ? SHORT[s]! : r.name;
      const line = `costs ${usd(r.cost)}, keeps ${usd(r.kept)}`;
      const served = compact ? `${shown.taken[s]} of ${PORTIONS}` : `${shown.taken[s]} of ${PORTIONS} served`;
      const i = el.querySelector("i");
      const b = el.querySelector("b");
      const em = el.querySelector("em");
      if (i && i.textContent !== name) {
        i.textContent = name;
        tagAt[s]!.w = 0;
      }
      if (b && b.textContent !== line) {
        b.textContent = line;
        tagAt[s]!.w = 0;
      }
      if (em && em.textContent !== served) em.textContent = served;
      if (dotsShown[s] !== shown.taken[s]) {
        dotsShown[s] = shown.taken[s]!;
        dots[s]!.forEach((d, j) => d.toggleAttribute("data-off", j >= PORTIONS - dotsShown[s]!));
      }
    }
    // Sizes, read only when a tag's text or form changed (one layout then, none on other frames).
    for (let s = 0; s < SLOTS; s++) {
      const el = tagEls[s];
      if (!el || !tagAt[s]!.vis || tagAt[s]!.w) continue;
      tagAt[s]!.w = el.offsetWidth;
      tagAt[s]!.h = el.offsetHeight;
    }
    const placed: { l: number; r: number; b: number }[] = [];
    const order = [0, 1, 2, 3].filter((s) => tagAt[s]!.vis).sort((a, b) => tagAt[a]!.x - tagAt[b]!.x);
    for (const s of order) {
      const a = tagAt[s]!;
      const l = a.x - a.w / 2;
      const rr = a.x + a.w / 2;
      let top = a.y + 6;
      for (const p of placed) if (l < p.r + 4 && rr > p.l - 4) top = Math.max(top, p.b + 4);
      placed.push({ l, r: rr, b: top + a.h });
      const el = tagEls[s]!;
      el.style.left = `${a.x.toFixed(1)}px`;
      el.style.top = `${a.y.toFixed(1)}px`;
      el.style.setProperty("--stem", `${(top - a.y).toFixed(1)}px`);
    }
  }

  /* -------------------------------------------------------------------------------------------------------- */
  /* The camera: from behind the buffet, raised, the four trays in front and the guests across them.             */
  /* -------------------------------------------------------------------------------------------------------- */
  const camera = new THREE.PerspectiveCamera(30, 16 / 9, 0.05, 60);
  const TARGET = V(0.15, 1.0, 0.25);
  const view = V();
  const keep: V3[] = [];
  const ndc = V();
  let stageW = 1;
  let stageH = 1;
  let dist = 4;
  let offY = 0;
  let offX = 0;
  const controls = createScrollSafeOrbit(camera, canvas, [TARGET.x, TARGET.y, TARGET.z], { minDistance: 1.2, maxDistance: 12, maxPolarAngle: Math.PI * 0.47 });
  let userMoved = false;
  controls.addEventListener("start", () => {
    userMoved = true;
  });
  const frame = () => {
    stageW = Math.max(1, stageEl.clientWidth);
    stageH = Math.max(1, stageEl.clientHeight);
    const wide = stageW >= 1.3 * stageH;
    view.set(wide ? -0.16 : -0.42, wide ? 0.5 : 0.62, -1).normalize();
    keep.length = 0;
    // The trays' row end to end, the stack, the guests' heads at the line and the plate in a hand past the last tray.
    keep.push(V(SLOT_X[0]! + 0.3, PAN_RIM, CZ - 0.2), V(SLOT_X[3]! - 0.3, PAN_RIM, CZ - 0.2), V(STACK.x + 0.15, TABLE.h, STACK.z), V(STACK.x, 1.85, GUEST_Z), V(SLOT_X[3]!, 1.85, GUEST_Z), V(SLOT_X[3]! - 0.3, 1.0, GUEST_Z));
    if (wide) keep.push(V(-TABLE.l / 2, TABLE.h, EDGE_Z), V(TABLE.l / 2, TABLE.h, EDGE_Z));
    // The tags hanging on the linen below the trays (lower on a narrow stage, where every other one drops).
    const tagLow = TABLE.h - (stageW < 560 ? 0.42 : 0.2);
    keep.push(V(SLOT_X[0]!, tagLow, -EDGE_Z), V(SLOT_X[3]!, tagLow, -EDGE_Z));
    camera.aspect = Math.max(0.2, stageW / stageH);
    camera.clearViewOffset();
    camera.updateProjectionMatrix();
    const top = Math.min(0.88, 1 - (2 * ((hudEl ? hudEl.offsetTop + hudEl.offsetHeight : 0) + 14)) / stageH);
    let lo = 0;
    let hi = 0;
    let left = 0;
    let right = 0;
    for (dist = 2; dist < 20; dist += 0.04) {
      camera.position.copy(TARGET).addScaledVector(view, dist);
      camera.lookAt(TARGET);
      camera.updateMatrixWorld(true);
      lo = left = Infinity;
      hi = right = -Infinity;
      for (const k of keep) {
        ndc.copy(k).project(camera);
        lo = Math.min(lo, ndc.y);
        hi = Math.max(hi, ndc.y);
        left = Math.min(left, ndc.x);
        right = Math.max(right, ndc.x);
      }
      if (right - left < 1.9 && hi - lo < top + 0.94) break;
    }
    offY = (top - 0.94) / 2 - (hi + lo) / 2;
    offX = (left + right) / 2;
  };
  const placeCamera = () => {
    camera.position.copy(TARGET).addScaledVector(view, dist);
    camera.lookAt(TARGET);
    if (Math.abs(offX) > 0.005 || Math.abs(offY) > 0.005) camera.setViewOffset(stageW, stageH, (offX * stageW) / 2, (offY * stageH) / 2, stageW, stageH);
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    const fog = scene.fog as THREE.Fog;
    fog.near = dist * 1.8;
    fog.far = dist * 4;
    controls.target.copy(TARGET);
  };
  const gate = shaderGate(renderer, camera);
  bindCanvasResize(stageEl, renderer, camera, gate);
  new ResizeObserver(() => {
    if (userMoved) {
      stageW = Math.max(1, stageEl.clientWidth);
      stageH = Math.max(1, stageEl.clientHeight);
      return;
    }
    frame();
    placeCamera();
  }).observe(stageEl);
  frame();
  placeCamera();

  /* -------------------------------------------------------------------------------------------------------- */
  /* Controls and the loop.                                                                                    */
  /* -------------------------------------------------------------------------------------------------------- */
  let ft = 0;
  let playing = true;
  let held = false;
  const replan = () => {
    planLunch();
    ft = Math.min(ft, filmLen - 0.01);
  };
  if (nowIn) {
    nowIn.min = String(FIRST_NOW);
    nowIn.max = String(LATEST);
    nowIn.value = String(now);
    nowIn.addEventListener("input", () => {
      now = clamp(Math.round(Number(nowIn.value)), FIRST_NOW, LATEST);
      renderNumbers();
    });
  }
  for (const bt of agoBtns)
    bt.addEventListener("click", () => {
      const m = Number(bt.dataset.tcAgo);
      if (COMPARE_AGO.includes(m)) ago = m;
      renderNumbers();
    });
  for (const bt of beefBtns)
    bt.addEventListener("click", () => {
      const k = bt.dataset.tcBeef as BeefKey;
      if (!BEEF_KEYS.includes(k) || k === beef) return;
      beef = k;
      renderNumbers();
      setBeefLook();
      replan();
    });
  const canvasLabel = canvas?.getAttribute("aria-label") ?? "";
  const setBeefLook = () => {
    if (canvas && canvasLabel) canvas.setAttribute("aria-label", canvasLabel.replace("braised beef", beef === "chuck" ? "braised beef" : `braised ${CUT[beef]}`));
    const pork = beef === "pork";
    beefParts.pieces.material = pork ? porkPieceMat : beefPieceMat;
    beefParts.sauce.material = pork ? porkSauceMat : beefSauceMat;
  };
  const renderPlay = () => {
    if (playBtn) playBtn.textContent = playing ? "Pause" : "Play";
  };
  if (timeIn) {
    // Dragging the lunch's clock: the film follows, playing on from there when let go (if it was playing).
    timeIn.addEventListener("pointerdown", () => {
      timeDragging = true;
    });
    const release = () => {
      timeDragging = false;
    };
    timeIn.addEventListener("pointerup", release);
    timeIn.addEventListener("pointercancel", release);
    timeIn.addEventListener("change", release);
    timeIn.addEventListener("input", () => {
      ft = clamp((Number(timeIn.value) / 1000) * filmLen, 0, filmLen - 0.01);
      timeIn.setAttribute("aria-valuetext", clockOf(ft));
      // Taken to the end, the lunch stays there (playing on would start it over).
      if (ft >= filmLen - END_HOLD_S && playing) {
        playing = false;
        renderPlay();
      }
      show(ft);
      showHud(ft);
    });
  }
  root.querySelector<HTMLButtonElement>("[data-tc-restart]")?.addEventListener("click", () => {
    ft = 0;
    playing = true;
    renderPlay();
  });
  playBtn?.addEventListener("click", () => {
    playing = !playing;
    renderPlay();
  });
  renderNumbers();
  renderPlay();
  planLunch();

  let inView = false;
  observeInView(stageEl, (v) => {
    inView = v;
  });
  void dressing.then(() => void gate.refresh(scene));
  let last = performance.now();
  const fitClip = clipFitter(camera, scene, 0.05);
  function animate(nowMs: number): void {
    requestAnimationFrame(animate);
    const dt = Math.max(0, Math.min(0.05, (nowMs - last) / 1000));
    last = nowMs;
    if (!inView || document.hidden || !gate.ready()) return;
    if (playing && !held && !timeDragging && guestsIn) {
      ft += dt;
      if (ft >= filmLen) ft = 0;
    }
    for (const [i, f] of flames.entries()) f.scale.set(1, 0.85 + 0.15 * Math.sin(nowMs / 90 + i * 1.7) * Math.sin(nowMs / 37 + i), 1);
    show(ft);
    if (!userMoved) placeCamera();
    controls.update();
    fitClip();
    renderer.render(scene, camera);
    showHud(ft);
  }
  requestAnimationFrame(animate);
  void gate.refresh(scene);

  Object.assign(stageEl, {
    traycost: {
      info: () => ({
        mountMs: Math.round(mountMs),
        // The film runs once the view draws and its guests are in.
        running: inView && !document.hidden && gate.ready() && guestsIn,
        playing,
        ft: +ft.toFixed(2),
        length: +filmLen.toFixed(1),
        taken: [...shown.taken],
        active: shown.active,
        beef,
        now,
        ago,
        rows: rows.map((r) => ({ key: r.key, price: r.price, cost: +r.cost.toFixed(2), kept: +r.kept.toFixed(2), keptThen: +r.keptThen.toFixed(2), taken: r.taken })),
        plans: plans.map((p) => ({ t0: +p.t0.toFixed(2), t1: +p.t1.toFixed(2), pick: +p.pick.toFixed(2), slots: p.slots, serves: p.serves.map((v) => +v.t0.toFixed(2)) })),
        stack: stack.count,
        hud: hudEl?.textContent ?? "",
        status: statusEl?.textContent ?? "",
        cam: { dist: +dist.toFixed(2), at: camera.position.toArray().map((v) => +v.toFixed(2)) },
      }),
      /** Poses for checking motion: each visible guest's hands, their plate, the spoons, the portions shown. */
      probe: () => ({
        guests: plans
          .filter((p) => pool[p.pool]!.group.visible && shown.t >= p.t0 && shown.t <= p.t1)
          .map((p) => {
            const st = pool[p.pool]!;
            return {
              g: p.g,
              at: [+st.placement.x.toFixed(3), +st.placement.z.toFixed(3)],
              hands: [st.hand("L"), st.hand("R")].map((h) => h.getWorldPosition(V()).toArray().map((v) => +v.toFixed(4))),
              gripErr: [+st.gripError("L").toFixed(4), +st.gripError("R").toFixed(4)],
              plate: plates[p.g]!.group.visible ? plates[p.g]!.group.position.toArray().map((v) => +v.toFixed(4)) : null,
              portions: plates[p.g]!.portions.map((q) => (q && q.visible ? q.position.toArray().map((v) => +v.toFixed(4)) : null)),
            };
          }),
        spoons: spoons.map((s) => s.position.toArray().map((v) => +v.toFixed(4))),
      }),
      set(o: { beef?: BeefKey; now?: number; ago?: number }) {
        if (o.now !== undefined) {
          now = clamp(Math.round(o.now), FIRST_NOW, LATEST);
          if (nowIn) nowIn.value = String(now);
        }
        if (o.ago !== undefined && COMPARE_AGO.includes(o.ago)) ago = o.ago;
        const changed = o.beef !== undefined && BEEF_KEYS.includes(o.beef) && o.beef !== beef;
        if (changed) beef = o.beef!;
        renderNumbers();
        if (changed) {
          setBeefLook();
          replan();
        }
      },
      seek(t: number) {
        ft = clamp(t, 0, filmLen - 0.01);
        show(ft);
        if (!userMoved) {
          placeCamera();
          controls.update();
        }
        showHud(ft);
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
          placeCamera();
          controls.update();
        }
      },
    },
  });
  const mountMs = performance.now() - mountT0;
}
