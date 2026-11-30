/**
 * Let the prices say which fruit is in season (chapter 04, after the trays' costing): one cup of the lunch's fruit cup
 * made at the board from the month's fruit. Strawberries are hulled and halved, eight large berries to the cup; a
 * navel orange is cut in half across and each half in quarters, one orange to the cup. Which fruit it is comes from
 * sim/inSeason.ts: each fruit's U.S. average price against its own past year, the one lower against its usual taking
 * the cup (by 5 points, to change it).
 *
 * The room, looking in from the front: the prep table across the middle with the cook behind it, the board in front
 * of them, the month's case at their left and a tray of filled cups in front of it.
 */
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { CUPS_A_DAY, DAYS_A_YEAR, FIRST_FULL, FIRST_NOW, FRUIT, LATEST, MARGIN, against, cupCost, fruitIn, monthName, planCup, priceAt, reported, yearTo, type Fruit } from "../sim/inSeason";
import { hold, leanFor } from "./caseToPlateLab";
import { makeTool } from "./heroKitchen";
import { bindCanvasResize, clipFitter, createScrollSafeOrbit, createStudioRenderer, observeInView, shaderGate } from "./kit";
import { buildFixture, type Piece } from "./models/all";
import { palette } from "./models/materials";
import { vessel } from "./models/ovens";
import { Routine, TOOLS, copyPose, makeStaff, newPose, type BodyPose, type Staff } from "./models/people";
import { Shop } from "./models/shop";
import { studioEnvironment, studioLights } from "./models/stage";
import { kraftCanvas, texOf } from "./walkInLab";
import { backdrop, tilePlane } from "./weekLab";

type V3 = THREE.Vector3;
type Q4 = THREE.Quaternion;
const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const UP = V(0, 1, 0);
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** A minimum-jerk step (quintic): how a reaching hand speeds up and slows down, at rest at both ends. */
const mj = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * t * (10 + t * (6 * t - 15));
};

/* ------------------------------------------------------------------------------------------------------------ */
/* Where everything stands (world: y up, the camera out at +z; the cook faces +z, their left at +x).              */
/* ------------------------------------------------------------------------------------------------------------ */
const TABLE = { id: "NSF-PREPTABLE-72", w: 1.829, d: 0.762, h: 1.016 } as const;
const BOARD = { id: "NSF-CUTTING-BOARD-HDPE-24X18", w: 0.61, d: 0.457, h: 0.019 } as const;
const TOP = 0.914;
/** The table's left end (the cook's left) at x = 0.83, the cook's side at z = -0.381. */
const TABLE_X1 = 0.83;
const TABLE_Z0 = -TABLE.d / 2;
/** The board in front of the cook. */
const BOARD_X0 = -0.36;
const BOARD_Z1 = 0.097;
const BOARD_Y = TOP + BOARD.h;
const AT: readonly [number, number] = [0.02, -0.585];
/** The case of the month's fruit at the cook's left, its middle; the tray of cups in front of the flat. The carton
 *  stands further out, near the table's end: it is as tall as a forearm is long, and the arm setting a cup on the tray
 *  passes where it would stand. */
const FLAT_AT = V(0.53, TOP, -0.2);
const CARTON_AT = V(0.68, TOP, -0.2);
const FLAT = { L: 0.45, D: 0.34, H: 0.07, wall: 0.004 } as const;
const BASKET = { top: 0.104, bot: 0.086, h: 0.066 } as const;
const CARTON = { L: 0.44, D: 0.25, H: 0.295, wall: 0.005 } as const;
const TRAY = { x: 0.548, z: 0.2, w: 0.457, d: 0.33 } as const;
const TRAY_RIM = TOP + 0.025;
const TRAY_FLOOR = TOP + 0.0006;
/** A 16 oz clear cup: its bottom and rim radii and height. */
const CUP = { rb: 0.0345, rt: 0.0475, h: 0.083 } as const;
/** The empty cup on the board's back left corner; its place on the tray, the back right one (nearest the cook). */
const CUP_HOME = V(0.17, BOARD_Y, -0.28);
const TRAY_SLOT = (c: number, r: number) => V(TRAY.x - TRAY.w / 2 + (TRAY.w * (c + 0.5)) / 4, TRAY_FLOOR, TRAY.z - TRAY.d / 2 + (TRAY.d * (r + 0.5)) / 3);
const CUP_DEST = TRAY_SLOT(0, 0);
/** The knife points away from the cook and a little to their left, as a right-handed cook holds it (the chop's own
 *  heading); "left" is square to it, along the board. */
const KD = V(0.12, 0, 1).normalize();
const LEFT = V().crossVectors(V(0, 1, 0), KD).normalize();
/** Where the cook cuts: on the board 0.45 m in front of them and 0.22 m to their right, so that the knife hand holds
 *  the knife's handle in front of the right hip, where the wrist can keep the blade upright through every cut. */
const WORK = V(AT[0] - 0.222, BOARD_Y, AT[1] + 0.45);
/** A point on the board l to the left of the work point and f along the knife from it. */
const onBoard = (l: number, f: number, y = BOARD_Y) => WORK.clone().addScaledVector(LEFT, l).addScaledVector(KD, f).setY(y);

/* ------------------------------------------------------------------------------------------------------------ */
/* A strawberry: 40 mm from tip to shoulders, 33 mm across, about 19 g (eight to the cup's 0.34 lb as bought).    */
/* ------------------------------------------------------------------------------------------------------------ */
const BL = 0.04;
const BR = 0.0165;
/** The hull cut: across at 92% of the length, taking the calyx and the white shoulder, about 6% of the berry. */
const YH = 0.92 * BL;
const berryR = (y: number) => {
  const t = clamp(y / BL, 0, 1);
  return t <= 0.7 ? BR * Math.pow(Math.sin((Math.PI / 2) * (t / 0.7)), 0.8) : BR * Math.sqrt(1 - ((t - 0.7) / 0.3) ** 2 * 0.72);
};
/** The dimple the calyx sits in, from the shoulder's top in to the stem. */
const DISH: readonly (readonly [number, number])[] = [
  [0.0062, BL - 0.0008],
  [0.0034, BL - 0.0014],
  [0.0013, BL - 0.0017],
  [0, BL - 0.0016],
];
type Prof = [number, number, number][];
/** The profile from the tip up and over into the dimple, [r, y, v] (v the share of its length, for the skin). */
const BERRY_PROF: Prof = (() => {
  const pts: [number, number][] = [];
  const N = 26;
  for (let i = 0; i <= N; i++) {
    const y = Math.pow(i / N, 1.35) * BL;
    pts.push([berryR(y), y]);
  }
  // The hull's height as a point of its own, so the pieces' profiles meet the cut exactly.
  const k = pts.findIndex((p) => p[1] > YH);
  pts.splice(k, 0, [berryR(YH), YH]);
  for (const d of DISH) pts.push([d[0], d[1]]);
  const len = [0];
  for (let i = 1; i < pts.length; i++) len.push(len[i - 1]! + Math.hypot(pts[i]![0] - pts[i - 1]![0], pts[i]![1] - pts[i - 1]![1]));
  const L = len[len.length - 1]!;
  return pts.map((p, i) => [p[0], p[1], len[i]! / L] as [number, number, number]);
})();
const HULL_J = BERRY_PROF.findIndex((p) => p[1] === YH);
const RH = berryR(YH);

/** A surface of revolution about y over `prof`, phi from phi0 to phi1 (x = r sin phi, z = r cos phi), faces out. */
function lathe(prof: Prof, phi0: number, phi1: number, segs: number): THREE.BufferGeometry {
  const P = prof.length;
  const pos: number[] = [];
  const nor: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  const n2 = prof.map((_, j) => {
    const a = prof[Math.max(0, j - 1)]!;
    const b = prof[Math.min(P - 1, j + 1)]!;
    const dr = b[0] - a[0];
    const dy = b[1] - a[1];
    const l = Math.hypot(dr, dy) || 1;
    return [dy / l, -dr / l] as const;
  });
  for (let i = 0; i <= segs; i++) {
    const phi = phi0 + ((phi1 - phi0) * i) / segs;
    const s = Math.sin(phi);
    const c = Math.cos(phi);
    for (let j = 0; j < P; j++) {
      const [r, y, v] = prof[j]!;
      pos.push(r * s, y, r * c);
      nor.push(n2[j]![0] * s, n2[j]![1], n2[j]![0] * c);
      uv.push(phi / (2 * Math.PI), v);
    }
  }
  for (let i = 0; i < segs; i++)
    for (let j = 0; j < P - 1; j++) {
      const a = i * P + j;
      const b = a + P;
      idx.push(a, b, a + 1, b + 1, a + 1, b);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}
/** A flat convex face: a fan from `centre` over the `rim` (in order), facing `normal`, its uv from `uvOf`. */
function fan(centre: V3, rim: readonly V3[], normal: V3, uvOf: (p: V3) => readonly [number, number]): THREE.BufferGeometry {
  const pts = [centre, ...rim];
  const pos: number[] = [];
  const nor: number[] = [];
  const uv: number[] = [];
  for (const p of pts) {
    pos.push(p.x, p.y, p.z);
    nor.push(normal.x, normal.y, normal.z);
    const t = uvOf(p);
    uv.push(t[0], t[1]);
  }
  // Wound to face the normal (judged on the largest of its triangles).
  let best = 0;
  let sgn = 1;
  for (let k = 1; k < rim.length; k++) {
    const c = rim[k - 1]!.clone().sub(centre).cross(rim[k]!.clone().sub(centre));
    if (c.length() > best) {
      best = c.length();
      sgn = Math.sign(c.dot(normal)) || 1;
    }
  }
  const idx: number[] = [];
  for (let k = 1; k < rim.length; k++) {
    if (sgn > 0) idx.push(0, k, k + 1);
    else idx.push(0, k + 1, k);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}

/** The calyx: ten sepals lying over the shoulders from the stem, their tips curling up, and the stem's stub. */
function calyxGeometry(): THREE.BufferGeometry {
  // The shoulder's height at radius rho (the dimple inside the shoulder's top, the shoulder outside it).
  const r1 = berryR(BL);
  const shoulderY = (rho: number) => {
    if (rho <= r1) {
      const d = [[r1, BL] as const, ...DISH].reverse();
      for (let i = 1; i < d.length; i++) if (rho <= d[i]![0]) return lerp(d[i - 1]![1], d[i]![1], (rho - d[i - 1]![0]) / (d[i]![0] - d[i - 1]![0]));
      return BL;
    }
    let lo = 0.7 * BL;
    let hi = BL;
    for (let k = 0; k < 30; k++) {
      const m = (lo + hi) / 2;
      if (berryR(m) > rho) lo = m;
      else hi = m;
    }
    return (lo + hi) / 2;
  };
  const parts: THREE.BufferGeometry[] = [];
  const M = 8;
  for (let s = 0; s < 10; s++) {
    const phi = (s / 10) * 2 * Math.PI + 0.17 * Math.sin(3.1 * s);
    const tipR = 0.0142 * (1 + 0.09 * Math.sin(5.3 * s + 1));
    const rad = V(Math.sin(phi), 0, Math.cos(phi));
    const tan = V(Math.cos(phi), 0, -Math.sin(phi));
    const pos: number[] = [];
    for (let k = 0; k <= M; k++) {
      const f = k / M;
      const rho = 0.0013 + (tipR - 0.0013) * f;
      const y = shoulderY(rho);
      // The surface's outward normal in the (r, y) plane, from its slope.
      const dy = (shoulderY(rho + 0.0004) - shoulderY(Math.max(0, rho - 0.0004))) / 0.0008;
      const nl = Math.hypot(1, dy);
      const nr = -dy / nl;
      const ny = 1 / nl;
      const off = 0.0006 + 0.0016 * f ** 3;
      const c = rad.clone().multiplyScalar(rho + nr * off).add(V(0, y + ny * off, 0));
      const n3 = rad.clone().multiplyScalar(nr).add(V(0, ny, 0)).normalize();
      const w = 0.0062 * Math.pow(Math.sin(Math.PI * Math.min(1, f)), 0.6) * (1 - 0.25 * f) + 0.0016 * (1 - f);
      const l = c.clone().addScaledVector(tan, -w / 2);
      const m = c.clone().addScaledVector(n3, 0.00035);
      const r = c.clone().addScaledVector(tan, w / 2);
      pos.push(l.x, l.y, l.z, m.x, m.y, m.z, r.x, r.y, r.z);
    }
    const idx: number[] = [];
    for (let k = 0; k < M; k++) {
      const a = k * 3;
      const b = a + 3;
      idx.push(a, b, a + 1, a + 1, b, b + 1, a + 1, b + 1, a + 2, a + 2, b + 1, b + 2);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(new Float32Array((pos.length / 3) * 2), 2));
    g.setIndex(idx);
    g.computeVertexNormals();
    parts.push(g);
  }
  const stem = new THREE.CylinderGeometry(0.0009, 0.0012, 0.0055, 7, 1);
  stem.translate(0, 0.00275, 0);
  stem.rotateZ(0.32);
  stem.rotateY(0.6);
  stem.translate(0, BL - 0.0019, 0);
  parts.push(stem);
  return mergeGeometries(parts)!;
}

/** The berry's skin: red, deeper at the tip, its seeds in pits in rows round it; and the bump map of the pits. */
function berrySkin(): { map: THREE.CanvasTexture; bump: THREE.CanvasTexture } {
  const W = 512;
  const H = 256;
  const mk = () => {
    const c = document.createElement("canvas");
    c.width = W;
    c.height = H;
    return [c, c.getContext("2d")!] as const;
  };
  const [cc, cg] = mk();
  const [bc, bg] = mk();
  const row = (v: number) => (1 - v) * H;
  const grad = cg.createLinearGradient(0, row(0), 0, row(1));
  grad.addColorStop(0, "#9e0d18");
  grad.addColorStop(0.35, "#bf1520");
  grad.addColorStop(0.75, "#cc2221");
  grad.addColorStop(0.9, "#d43a2c");
  grad.addColorStop(1, "#c9452f");
  cg.fillStyle = grad;
  cg.fillRect(0, 0, W, H);
  bg.fillStyle = "#808080";
  bg.fillRect(0, 0, W, H);
  // Its length, tip to stem, to place the rows a seed's spacing apart.
  let arc = 0;
  for (let i = 1; i < BERRY_PROF.length; i++) arc += Math.hypot(BERRY_PROF[i]![0] - BERRY_PROF[i - 1]![0], BERRY_PROF[i]![1] - BERRY_PROF[i - 1]![1]);
  const yOfV = (v: number) => {
    for (let i = 1; i < BERRY_PROF.length; i++) if (BERRY_PROF[i]![2] >= v) return lerp(BERRY_PROF[i - 1]![1], BERRY_PROF[i]![1], (v - BERRY_PROF[i - 1]![2]) / (BERRY_PROF[i]![2] - BERRY_PROF[i - 1]![2]));
    return BL;
  };
  const vTop = BERRY_PROF[BERRY_PROF.findIndex((p) => p[1] >= 0.97 * BL)]![2];
  let s = 977;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const dv = 0.0042 / arc;
  for (let v = 0.05, k = 0; v < vTop; v += dv, k++) {
    const r = berryR(yOfV(v));
    const n = Math.max(4, Math.round((2 * Math.PI * r) / 0.0042));
    const rx = ((0.0011 / (2 * Math.PI * r)) * W) / 2;
    const ry = ((0.0015 / arc) * H) / 2;
    for (let i = 0; i < n; i++) {
      const u = (i + (k % 2) * 0.5 + (rnd() - 0.5) * 0.3) / n;
      const vv = v + (rnd() - 0.5) * 0.3 * dv;
      for (const du of [-1, 0, 1]) {
        const x = (u + du) * W;
        const y = row(vv);
        if (x < -rx * 3 || x > W + rx * 3) continue;
        cg.fillStyle = "rgba(110,8,16,0.55)";
        cg.beginPath();
        cg.ellipse(x, y, rx * 1.9, ry * 1.6, 0, 0, Math.PI * 2);
        cg.fill();
        cg.fillStyle = rnd() < 0.5 ? "#dcae47" : "#c99a3a";
        cg.beginPath();
        cg.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
        cg.fill();
        bg.fillStyle = "#4a4a4a";
        bg.beginPath();
        bg.ellipse(x, y, rx * 2, ry * 1.7, 0, 0, Math.PI * 2);
        bg.fill();
        bg.fillStyle = "#b8b8b8";
        bg.beginPath();
        bg.ellipse(x, y, rx * 0.95, ry * 0.95, 0, 0, Math.PI * 2);
        bg.fill();
      }
    }
  }
  const map = texOf(cc);
  map.wrapS = THREE.RepeatWrapping;
  const bump = new THREE.CanvasTexture(bc);
  bump.wrapS = THREE.RepeatWrapping;
  return { map, bump };
}
/** Inside a strawberry, cut across (`across`) or along its length: the deep red rim, the paler flesh, the white
 *  core with its threads out to the seeds. Along, its outline is the berry's own (u across it, v tip to the cut). */
function berryInside(across: boolean): THREE.CanvasTexture {
  const S = 256;
  const c = document.createElement("canvas");
  c.width = S;
  c.height = S;
  const g = c.getContext("2d")!;
  g.fillStyle = "#a8101b";
  g.fillRect(0, 0, S, S);
  if (across) {
    const m = S / 2;
    const fl = g.createRadialGradient(m, m, S * 0.12, m, m, S * 0.44);
    fl.addColorStop(0, "#f6c4bd");
    fl.addColorStop(0.45, "#ee8a82");
    fl.addColorStop(1, "#d8343a");
    g.fillStyle = fl;
    g.beginPath();
    g.arc(m, m, S * 0.43, 0, Math.PI * 2);
    g.fill();
    g.strokeStyle = "rgba(255,236,230,0.55)";
    g.lineWidth = 2;
    for (let k = 0; k < 16; k++) {
      const a = (k / 16) * Math.PI * 2 + 0.1 * Math.sin(k * 2.3);
      g.beginPath();
      g.moveTo(m + Math.cos(a) * S * 0.14, m + Math.sin(a) * S * 0.14);
      g.lineTo(m + Math.cos(a) * S * 0.46, m + Math.sin(a) * S * 0.46);
      g.stroke();
    }
    const core = g.createRadialGradient(m, m, 0, m, m, S * 0.17);
    core.addColorStop(0, "#fff3ee");
    core.addColorStop(0.7, "#fbe0d8");
    core.addColorStop(1, "rgba(246,196,189,0)");
    g.fillStyle = core;
    g.beginPath();
    g.arc(m, m, S * 0.17, 0, Math.PI * 2);
    g.fill();
    return texOf(c);
  }
  // Along: x = (z / BR + 1) / 2 of the width, y from the cut (top) to the tip (bottom).
  const X = (z: number) => ((z / BR + 1) / 2) * S;
  const Y = (y: number) => (1 - y / YH) * S;
  const outline = (k: number) => {
    g.beginPath();
    for (let i = 0; i <= 40; i++) {
      const y = (i / 40) * YH;
      const x = X(berryR(y) * k);
      if (i) g.lineTo(x, Y(y));
      else g.moveTo(x, Y(y));
    }
    for (let i = 40; i >= 0; i--) {
      const y = (i / 40) * YH;
      g.lineTo(X(-berryR(y) * k), Y(y));
    }
    g.closePath();
  };
  const fl = g.createLinearGradient(0, Y(0), 0, Y(YH));
  fl.addColorStop(0, "#d83a3c");
  fl.addColorStop(0.5, "#ec7c76");
  fl.addColorStop(1, "#f3a49b");
  g.fillStyle = fl;
  outline(0.84);
  g.fill();
  g.strokeStyle = "rgba(255,236,230,0.5)";
  g.lineWidth = 2;
  for (let k = 0; k < 9; k++) {
    const y0 = YH * (0.25 + 0.08 * k);
    for (const sd of [-1, 1]) {
      g.beginPath();
      g.moveTo(X(sd * berryR(y0) * 0.18), Y(y0));
      g.quadraticCurveTo(X(sd * berryR(y0) * 0.6), Y(y0 + 0.002), X(sd * berryR(y0 - 0.004) * 0.92), Y(y0 - 0.004));
      g.stroke();
    }
  }
  // The core: white, widest under the hull, thinning toward the tip.
  g.fillStyle = "#fde8e0";
  g.beginPath();
  for (let i = 0; i <= 30; i++) {
    const y = YH * (0.14 + (0.86 * i) / 30);
    const w = berryR(y) * 0.3 * Math.pow((y - 0.14 * YH) / (0.86 * YH), 0.45);
    if (i) g.lineTo(X(w), Y(y));
    else g.moveTo(X(w), Y(y));
  }
  for (let i = 30; i >= 0; i--) {
    const y = YH * (0.14 + (0.86 * i) / 30);
    const w = berryR(y) * 0.3 * Math.pow((y - 0.14 * YH) / (0.86 * YH), 0.45);
    g.lineTo(X(-w), Y(y));
  }
  g.closePath();
  g.fill();
  return texOf(c);
}

/* ------------------------------------------------------------------------------------------------------------ */
/* A navel orange: 84 mm across, about 0.6 lb, its axis local y with the navel at +y; built as eight octants so it */
/* can be cut in half across (y = 0) and each half in quarters (x = 0, then z = 0).                               */
/* ------------------------------------------------------------------------------------------------------------ */
const OR = 0.042;
type Oct = readonly [number, number, number];
const OCTS: readonly Oct[] = [-1, 1].flatMap((sx) => [-1, 1].flatMap((sy) => [-1, 1].map((sz) => [sx, sy, sz] as Oct)));
function spherePatch(R: number, ph0: number, ph1: number, th0: number, th1: number, nph: number, nth: number): THREE.BufferGeometry {
  const pos: number[] = [];
  const nor: number[] = [];
  const uv: number[] = [];
  for (let iy = 0; iy <= nth; iy++) {
    const th = th0 + ((th1 - th0) * iy) / nth;
    for (let ix = 0; ix <= nph; ix++) {
      const ph = ph0 + ((ph1 - ph0) * ix) / nph;
      const x = -Math.cos(ph) * Math.sin(th);
      const y = Math.cos(th);
      const z = Math.sin(ph) * Math.sin(th);
      pos.push(R * x, R * y, R * z);
      nor.push(x, y, z);
      uv.push(ph / (2 * Math.PI), 1 - th / Math.PI);
    }
  }
  const idx: number[] = [];
  const at = (iy: number, ix: number) => iy * (nph + 1) + ix;
  for (let iy = 0; iy < nth; iy++)
    for (let ix = 0; ix < nph; ix++) {
      const a = at(iy, ix + 1);
      const b = at(iy, ix);
      const c = at(iy + 1, ix);
      const d = at(iy + 1, ix + 1);
      if (iy > 0 || th0 > 0) idx.push(a, b, d);
      if (iy < nth - 1 || th1 < Math.PI) idx.push(b, c, d);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}
/** An octant: its peel, its quarter of the cut across (group 1) and its two quarters of the cuts along (2, 3). */
function octantGeometry(o: Oct, fine: boolean): THREE.BufferGeometry {
  const [sx, sy, sz] = o;
  const H = Math.PI / 2;
  const ph0 = sx > 0 ? (sz > 0 ? H : Math.PI) : sz > 0 ? 0 : 3 * H;
  const th0 = sy > 0 ? 0 : H;
  const n = fine ? 10 : 6;
  const peel = spherePatch(OR, ph0, ph0 + H, th0, th0 + H, n, n);
  const arc = (f: (a: number) => V3) => Array.from({ length: n + 1 }, (_, k) => f((k / n) * H));
  const O = V();
  const eq = fan(O, arc((a) => V(sx * OR * Math.cos(a), 0, sz * OR * Math.sin(a))), V(0, -sy, 0), (p) => [(p.x / OR + 1) / 2, (p.z / OR + 1) / 2]);
  const mx = fan(O, arc((a) => V(0, sy * OR * Math.cos(a), sz * OR * Math.sin(a))), V(-sx, 0, 0), (p) => [(p.z / OR + 1) / 2, (p.y / OR + 1) / 2]);
  const mz = fan(O, arc((a) => V(sx * OR * Math.cos(a), sy * OR * Math.sin(a), 0)), V(0, 0, -sz), (p) => [(p.x / OR + 1) / 2, (p.y / OR + 1) / 2]);
  return mergeGeometries([peel, eq, mx, mz], true)!;
}
/** The peel: orange, pitted with oil glands, the navel at the top (+y) and the stem's scar at the bottom. */
function orangePeel(): { map: THREE.CanvasTexture; bump: THREE.CanvasTexture } {
  const W = 512;
  const H = 256;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const g = c.getContext("2d")!;
  const b = document.createElement("canvas");
  b.width = W;
  b.height = H;
  const bg = b.getContext("2d")!;
  g.fillStyle = "#ee8417";
  g.fillRect(0, 0, W, H);
  bg.fillStyle = "#808080";
  bg.fillRect(0, 0, W, H);
  let s = 4243;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  // Broad blush, then the glands (stretched across near the poles, as the map is).
  for (let k = 0; k < 60; k++) {
    g.fillStyle = `rgba(${rnd() < 0.5 ? "255,160,40" : "214,104,12"},0.08)`;
    g.beginPath();
    g.ellipse(rnd() * W, rnd() * H, 20 + rnd() * 50, 10 + rnd() * 25, 0, 0, Math.PI * 2);
    g.fill();
  }
  for (let k = 0; k < 9000; k++) {
    const x = rnd() * W;
    const y = rnd() * H;
    const stretch = 1 / Math.max(0.15, Math.sin((y / H) * Math.PI));
    const r = 0.7 + rnd() * 0.9;
    const d = rnd();
    bg.fillStyle = d < 0.5 ? "#5a5a5a" : "#a8a8a8";
    bg.beginPath();
    bg.ellipse(x, y, r * Math.min(4, stretch), r, 0, 0, Math.PI * 2);
    bg.fill();
    g.fillStyle = d < 0.5 ? "rgba(196,92,8,0.35)" : "rgba(255,176,70,0.3)";
    g.beginPath();
    g.ellipse(x, y, r * Math.min(4, stretch) * 0.8, r * 0.8, 0, 0, Math.PI * 2);
    g.fill();
  }
  // The navel: a puckered, darker button at the top rows; the stem scar a small olive one at the bottom.
  const nv = g.createLinearGradient(0, 0, 0, 12);
  nv.addColorStop(0, "#8a4a10");
  nv.addColorStop(0.5, "#c06a14");
  nv.addColorStop(1, "rgba(238,132,23,0)");
  g.fillStyle = nv;
  g.fillRect(0, 0, W, 12);
  for (let x = 0; x < W; x += 9) {
    bg.fillStyle = "#3a3a3a";
    bg.fillRect(x, 2, 3, 6);
  }
  const st = g.createLinearGradient(0, H, 0, H - 6);
  st.addColorStop(0, "#6b6a2a");
  st.addColorStop(1, "rgba(238,132,23,0)");
  g.fillStyle = st;
  g.fillRect(0, H - 6, W, 6);
  const map = texOf(c);
  map.wrapS = THREE.RepeatWrapping;
  const bump = new THREE.CanvasTexture(b);
  bump.wrapS = THREE.RepeatWrapping;
  return { map, bump };
}
/** Inside an orange, cut across (its eleven segments round a white core, `across`) or along its axis (the juice
 *  sacs out from the core's line, the navel's knot at the top): the peel and pith round the rim either way. */
function orangeInside(across: boolean): THREE.CanvasTexture {
  const S = 256;
  const m = S / 2;
  const c = document.createElement("canvas");
  c.width = S;
  c.height = S;
  const g = c.getContext("2d")!;
  g.fillStyle = "#ee8417";
  g.fillRect(0, 0, S, S);
  g.fillStyle = "#fbefd6";
  g.beginPath();
  g.arc(m, m, m * 0.95, 0, Math.PI * 2);
  g.fill();
  const flesh = m * 0.86;
  let s = across ? 311 : 733;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  if (across) {
    const N = 11;
    for (let k = 0; k < N; k++) {
      const a0 = (k / N) * Math.PI * 2 + 0.03;
      const a1 = ((k + 1) / N) * Math.PI * 2 - 0.03;
      const gr = g.createRadialGradient(m, m, m * 0.1, m, m, flesh);
      gr.addColorStop(0, "#f7b347");
      gr.addColorStop(1, "#f08f1e");
      g.fillStyle = gr;
      g.beginPath();
      g.moveTo(m + Math.cos(a0) * m * 0.1, m + Math.sin(a0) * m * 0.1);
      g.arc(m, m, flesh, a0, a1);
      g.lineTo(m + Math.cos(a1) * m * 0.1, m + Math.sin(a1) * m * 0.1);
      g.closePath();
      g.fill();
      // The juice sacs: short light strokes out along the segment.
      g.strokeStyle = "rgba(255,214,140,0.5)";
      g.lineWidth = 1.2;
      for (let j = 0; j < 26; j++) {
        const a = lerp(a0 + 0.05, a1 - 0.05, rnd());
        const r0 = lerp(m * 0.16, flesh * 0.9, rnd());
        g.beginPath();
        g.moveTo(m + Math.cos(a) * r0, m + Math.sin(a) * r0);
        g.lineTo(m + Math.cos(a) * (r0 + 6), m + Math.sin(a) * (r0 + 6));
        g.stroke();
      }
    }
    g.fillStyle = "#fbefd6";
    g.beginPath();
    g.arc(m, m, m * 0.1, 0, Math.PI * 2);
    g.fill();
    return texOf(c);
  }
  // Along: flesh within the pith, sacs running out from the core's line, two segment walls, the navel's knot.
  g.fillStyle = "#f29a26";
  g.beginPath();
  g.arc(m, m, flesh, 0, Math.PI * 2);
  g.fill();
  g.strokeStyle = "rgba(255,214,140,0.5)";
  g.lineWidth = 1.2;
  for (let j = 0; j < 420; j++) {
    const y = m + (rnd() * 2 - 1) * flesh * 0.95;
    const half = Math.sqrt(Math.max(0, flesh * flesh - (y - m) ** 2));
    const sd = rnd() < 0.5 ? -1 : 1;
    const x0 = m + sd * lerp(m * 0.06, half * 0.9, rnd());
    g.beginPath();
    g.moveTo(x0, y);
    g.lineTo(x0 + sd * 6, y - (y - m) * 0.05);
    g.stroke();
  }
  g.strokeStyle = "rgba(253,240,214,0.85)";
  g.lineWidth = 2;
  for (const sd of [-1, 1]) {
    g.beginPath();
    g.moveTo(m, m - flesh);
    g.quadraticCurveTo(m + sd * flesh * 0.9, m, m, m + flesh);
    g.stroke();
  }
  g.fillStyle = "#fbefd6";
  g.fillRect(m - m * 0.05, m - flesh, m * 0.1, 2 * flesh);
  g.fillStyle = "#f4b04a";
  g.beginPath();
  g.ellipse(m, m - flesh * 0.82, m * 0.16, m * 0.1, 0, 0, Math.PI * 2);
  g.fill();
  return texOf(c);
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Resting and packing.                                                                                           */
/* ------------------------------------------------------------------------------------------------------------ */
/** A pose: a position and a turn. */
interface Pose {
  p: V3;
  q: Q4;
}
const pose = (p: V3, q: Q4 = new THREE.Quaternion()): Pose => ({ p, q });
const lerpPose = (a: Pose, b: Pose, t: number, out: Pose): Pose => {
  out.p.lerpVectors(a.p, b.p, t);
  out.q.slerpQuaternions(a.q, b.q, t);
  return out;
};
/** b in a's frame (a ∘ b). */
const compose = (a: Pose, b: Pose, out: Pose = pose(V(), new THREE.Quaternion())): Pose => {
  const p = b.p.clone().applyQuaternion(a.q).add(a.p);
  out.q.multiplyQuaternions(a.q, b.q);
  out.p.copy(p);
  return out;
};
const poseM = (m: THREE.Matrix4, out: Pose = pose(V(), new THREE.Quaternion())): Pose => {
  m.decompose(out.p, out.q, tmpScale);
  return out;
};
const tmpScale = V();
const matOf = (a: Pose, out = new THREE.Matrix4()) => out.compose(a.p, a.q, V(1, 1, 1));
const basisQ = (x: V3, y: V3, z: V3) => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));

/** The points a geometry is checked by: about `n` of its vertices, spread through its list. */
function samplesOf(g: THREE.BufferGeometry, n: number): V3[] {
  const p = g.attributes.position as THREE.BufferAttribute;
  const step = Math.max(1, Math.floor(p.count / n));
  const out: V3[] = [];
  for (let i = 0; i < p.count; i += step) out.push(V(p.getX(i), p.getY(i), p.getZ(i)));
  return out;
}
/** How high a piece's frame sits for its lowest point to touch y = 0, turned by q. */
function restLift(pts: readonly V3[], q: Q4): number {
  let lo = Infinity;
  const t = V();
  for (const p of pts) lo = Math.min(lo, t.copy(p).applyQuaternion(q).y);
  return -lo;
}
/** A piece along heading h with its far end raised by angle b, local x level; and how high its frame sits on a surface. */
function tiltTurn(pts: readonly V3[], h: V3, b: number): { q: Q4; lift: number } {
  const y = h.clone().multiplyScalar(Math.cos(b)).addScaledVector(UP, Math.sin(b)).normalize();
  const x = y.clone().cross(UP).normalize();
  const q = basisQ(x, y, x.clone().cross(y));
  return { q, lift: restLift(pts, q) };
}
/** A piece lying on its side on a surface, along heading h (its local y from the tip end to the other), tipped
 *  about its width till it rests lowest; local x level (so a cut along its length is upright). */
function lyingTurn(pts: readonly V3[], h: V3): { q: Q4; lift: number } {
  let best = { q: new THREE.Quaternion(), lift: Infinity };
  for (let b = -0.5; b <= 0.7; b += 0.005) {
    const { q, lift } = tiltTurn(pts, h, b);
    // The centre of mass's height over the surface: the piece settles where it is lowest.
    const com = V(0, 0.6 * BL, 0).applyQuaternion(q).y;
    if (lift + com < best.lift) best = { q, lift: lift + com };
  }
  return { q: best.q, lift: best.lift - V(0, 0.6 * BL, 0).applyQuaternion(best.q).y };
}

interface Shape {
  pts: readonly V3[];
  inside: (p: V3) => boolean;
  /** The middle of its points, and how far the furthest is from it. */
  mid: V3;
  rad: number;
}
const shapeOf = (pts: readonly V3[], inside: (p: V3) => boolean): Shape => {
  const mid = pts.reduce((a, p) => a.add(p), V()).multiplyScalar(1 / pts.length);
  return { pts, inside, mid, rad: Math.max(...pts.map((p) => p.distanceTo(mid))) };
};
/** Drop pieces one at a time into a container, each where it comes to rest lowest of some tries (a random turn, its
 *  middle over a random spot within `reach` of the axis), let down till it touches, then nudged sideways while that
 *  lets it settle further: none inside another or out of the container. `fits(p, rest)` is the container: on the way
 *  down, its walls and the open column over them; at rest (`rest`), no higher than the heap it allows. Poses in the
 *  container's frame. */
let packMisses = 0;
function pack(shapes: readonly Shape[], fits: (p: V3, rest: boolean) => boolean, reach: number, seed: number, tries = 24): Pose[] {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const placed: { pose: Pose; inv: Q4; shape: Shape; c: V3; r2: number }[] = [];
  const w = V();
  const l = V();
  const clear = (sh: Shape, q: Q4, at: V3) => {
    for (const p of sh.pts) {
      w.copy(p).applyQuaternion(q).add(at);
      if (!fits(w, false)) return false;
      for (const o of placed) {
        if (w.distanceToSquared(o.c) > o.r2) continue;
        l.copy(w).sub(o.pose.p).applyQuaternion(o.inv);
        if (o.shape.inside(l)) return false;
      }
    }
    return true;
  };
  const tryAt = V();
  const down = (sh: Shape, q: Q4, at: V3) => {
    while (at.y > -0.05 && clear(sh, q, tryAt.copy(at).setY(at.y - 0.004))) at.y -= 0.004;
    while (clear(sh, q, tryAt.copy(at).setY(at.y - 0.0005))) at.y -= 0.0005;
  };
  const NUDGE = Array.from({ length: 8 }, (_, k) => V(Math.cos((k * Math.PI) / 4) * 0.003, 0, Math.sin((k * Math.PI) / 4) * 0.003));
  for (const sh of shapes) {
    let best: { pose: Pose; h: number } | null = null;
    // More tries for a piece that finds no room in the first ones (the last into a full container).
    for (let k = 0; k < tries || (!best && k < tries * 4); k++) {
      const u1 = rnd();
      const u2 = rnd() * 2 * Math.PI;
      const u3 = rnd() * 2 * Math.PI;
      const q = new THREE.Quaternion(Math.sqrt(1 - u1) * Math.sin(u2), Math.sqrt(1 - u1) * Math.cos(u2), Math.sqrt(u1) * Math.sin(u3), Math.sqrt(u1) * Math.cos(u3));
      const a = rnd() * 2 * Math.PI;
      const rr = Math.sqrt(rnd()) * reach;
      const m = sh.mid.clone().applyQuaternion(q);
      const at = V(Math.cos(a) * rr - m.x, 0.24 - m.y, Math.sin(a) * rr - m.z);
      if (!clear(sh, q, at)) continue;
      down(sh, q, at);
      // Settling: a few millimetres to whichever side lets it go lower, while any does.
      for (let round = 0; round < 8; round++) {
        let moved = false;
        for (const n of NUDGE) {
          const to = at.clone().add(n);
          if (!clear(sh, q, to)) continue;
          const y0 = to.y;
          down(sh, q, to);
          if (to.y < y0 - 0.0015) {
            at.copy(to);
            moved = true;
            break;
          }
        }
        if (!moved) break;
      }
      if (!sh.pts.every((p) => fits(w.copy(p).applyQuaternion(q).add(at), true))) continue;
      const h = at.y + m.y;
      if (!best || h < best.h) best = { pose: pose(at, q), h };
    }
    // None found (never, with these seeds: info().packMisses counts it): parked over the rest, to be seen.
    if (!best) packMisses++;
    const pz = best?.pose ?? pose(V(0, 0.2 + placed.length * 0.01, 0));
    placed.push({ pose: pz, inv: pz.q.clone().invert(), shape: sh, c: sh.mid.clone().applyQuaternion(pz.q).add(pz.p), r2: sh.rad * sh.rad });
  }
  return placed.map((o) => o.pose);
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The props.                                                                                                     */
/* ------------------------------------------------------------------------------------------------------------ */
/** An open corrugated case: four printed walls on a floor, the print on its long sides. */
function kraftBox(L: number, D: number, H: number, wall: number, lines: readonly string[], seed: number): THREE.Group {
  const g = new THREE.Group();
  const [sc, sg] = kraftCanvas(512, Math.max(64, Math.round((512 * H) / L)), seed);
  sg.fillStyle = "rgba(48,30,18,0.88)";
  sg.textBaseline = "middle";
  lines.forEach((t, i) => {
    // As large as the panel's height allows, but never wider than the panel.
    let px = Math.round(sc.height * (i ? 0.13 : 0.24));
    const font = (n: number) => `${i ? 600 : 700} ${n}px system-ui, sans-serif`;
    sg.font = font(px);
    const w = sg.measureText(t).width;
    if (w > sc.width - 48) {
      px = Math.floor((px * (sc.width - 48)) / w);
      sg.font = font(px);
    }
    sg.fillText(t, 24, sc.height * (i ? 0.55 + 0.2 * (i - 1) : 0.28));
  });
  const side = new THREE.MeshStandardMaterial({ map: texOf(sc), roughness: 0.92, metalness: 0 });
  const [ec] = kraftCanvas(256, Math.max(32, Math.round((256 * H) / D)), seed + 1);
  const end = new THREE.MeshStandardMaterial({ map: texOf(ec), roughness: 0.92, metalness: 0 });
  const [ic] = kraftCanvas(256, 256, seed + 2);
  const inner = new THREE.MeshStandardMaterial({ map: texOf(ic), roughness: 0.95, metalness: 0, color: 0xd9c2a5 });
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
  return g;
}
/** The cup: clear plastic, its wall and floor a hair thick, a rolled bead at the rim. */
function cupGeometry(): THREE.BufferGeometry {
  const { rb, rt, h } = CUP;
  const prof: Prof = [
    [0, 0, 0],
    [rb - 0.003, 0, 0],
    [rb - 0.0004, 0.0012, 0],
    [rb, 0.004, 0],
    [rt, h - 0.002, 0],
    [rt + 0.0009, h - 0.0006, 0],
    [rt + 0.0006, h + 0.0005, 0],
    [rt - 0.0006, h + 0.0002, 0],
    [rt - 0.0005, h - 0.002, 0],
    [rb - 0.0004, 0.004, 0],
    [rb - 0.003, 0.0016, 0],
    [0, 0.0014, 0],
  ];
  return lathe(prof, 0, 2 * Math.PI, 40);
}
/** The inside of the cup at height y (its frame's origin at the bottom's middle). */
const cupInner = (y: number) => CUP.rb - 0.0004 + ((CUP.rt - CUP.rb) * clamp(y, 0, CUP.h)) / CUP.h;

let detailNow: 1 | 2 | null = null;
const roomDetail = (): 1 | 2 => (detailNow ??= Math.min(window.innerWidth, window.innerHeight) < 600 ? 1 : 2);
export function inSeasonPieces(): readonly Piece[] {
  const d = roomDetail();
  return [
    [TABLE.id, TABLE, d],
    [BOARD.id, BOARD, d],
  ];
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Hands.                                                                                                         */
/* ------------------------------------------------------------------------------------------------------------ */
function dirToBody(v: V3, yaw: number, out = V()): V3 {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return out.set(c * v.x - s * v.z, v.y, s * v.x + c * v.z);
}
/** The guiding claw (as the chop's): the fingertips on `contact` with the blade's flat just to their right, the
 *  knuckles above them, the palm up and to the left. Its palm's place, fingers and facing, world. */
/** How far this claw closes its fingers (the rig's full claw folds them back under the knuckles, which would then
 *  stand out past the fingertips into the blade). */
const CLAW_C = 0.5;
/** The chop's frame pitched down about the blade's line, so the half-closed fingers stand on their tips with the
 *  knuckles over them, as a cook's do against the blade's flat. */
const CLAW_RQ = new THREE.Quaternion().setFromAxisAngle(KD, -0.45);
const CLAW_DA0 = V().addScaledVector(LEFT, -0.62).addScaledVector(KD, 0.45).addScaledVector(UP, -0.5).normalize();
const CLAW_DA = CLAW_DA0.clone().applyQuaternion(CLAW_RQ);
const CLAW_FACING = V().addScaledVector(LEFT, 0.25).addScaledVector(UP, -1).addScaledVector(KD, -0.1).normalize().applyQuaternion(CLAW_RQ);
/** The palm from the claw's point, the index fingertip (the finger by the blade), measured on the posed hand. The
 *  rest of the hand from that fingertip: the knuckles no more than 4 mm to its right, the middle fingertip 1 cm lower
 *  and to its left, the thumb's 4 cm to its left. */
const CLAW_OFF = V().addScaledVector(LEFT, 0.0761).addScaledVector(UP, 0.0467).addScaledVector(KD, 0.0037);
const frameQ = (da: V3, facing: V3): Q4 => {
  const a = da.clone().normalize();
  const b = facing.clone().addScaledVector(a, -facing.dot(a)).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(a, b, V().crossVectors(a, b)));
};
/** Carried high over the board (the orange out of its carton, the halves into the cup), the claw's palm turns out
 *  toward the cook's left: a chop-framed hand carried high across the chest asks the forearm for more twist than it
 *  has and flips. TAKE_TURN takes the chop's frame to that one. */
const TAKE_TURN = frameQ(CLAW_DA0, V().addScaledVector(LEFT, 0.6).addScaledVector(UP, -1).addScaledVector(KD, -0.1)).multiply(frameQ(CLAW_DA, CLAW_FACING).invert());
const clawTurn = (contact: V3, out: Q4): Q4 => out.identity().slerp(TAKE_TURN, smooth(0.15, 0.28, contact.y - BOARD_Y));
const clawPalm = (contact: V3, turn: Q4, out = V()) => out.copy(CLAW_OFF).applyQuaternion(turn).add(contact);
/** The grasps' frame as a turn of the chop's: from above, palm down, the fingers level the way the claw's point. */
const TOP_DA = V().addScaledVector(LEFT, -0.62).addScaledVector(KD, 0.45).normalize();
const TOP_GRIP_Q = frameQ(TOP_DA, V(0, -1, 0)).multiply(frameQ(CLAW_DA, CLAW_FACING).invert());
/** The whole orange from above, the palm on its crown (a little back of it, so the fingers reach over). */
const ORANGE_GRIP: GraspOf = { q: TOP_GRIP_Q, off: V(0, OR + 0.004, 0).addScaledVector(TOP_DA, -0.012), centre: (f, o) => o.copy(f.p), sdf: (p) => p.length() - OR };
/** A half lying face up (dome down), from above, the palm on the near part of its face (the far half lies well
 *  over to the cook's right) and the fingers over it to the far edge. */
const HALF_GRIP: GraspOf = { q: TOP_GRIP_Q, off: V(0, 0.004, 0).addScaledVector(TOP_DA, -0.06), centre: (f, o) => o.copy(f.p), sdf: (p) => Math.max(p.length() - OR, p.y) };
/** The cup from above, the palm just over the near side of the fruit heaped on it and the fingers over it and down
 *  round its rim; they point more forward than for the fruit, the way the arm reaches out to the tray at the table's
 *  front (pointed across, the wrist runs out of range out there). */
const CUP_HEAP = 0.02;
const CUP_DA = KD.clone();
const CUP_GRIP: GraspOf = {
  q: frameQ(CUP_DA, V(0, -1, 0)).multiply(frameQ(CLAW_DA, CLAW_FACING).invert()),
  off: V(0, CUP.h + CUP_HEAP + 0.006, 0).addScaledVector(CUP_DA, -0.03),
  centre: (f, o) => o.copy(f.p),
  sdf: (p) => Math.max(Math.hypot(p.x, p.z) - (CUP.rb + ((CUP.rt - CUP.rb) * clamp(p.y / CUP.h, 0, 1))), -p.y, p.y - CUP.h - CUP_HEAP),
};
/** The left hand's palm in the claw at a world point (weight w, from where it hangs as hold() reaches). */
function clawAt(st: Staff, p: BodyPose, w: number, palm: V3, turn: Q4, rest: V3, shape: "claw" | "grasp" = "claw", close = 1): void {
  if (w <= 1e-3) return;
  const A = p.arms[0]!;
  const yaw = st.placement.yaw;
  const pos = st.toBody(palm, V());
  if (A.ik <= 0.01) {
    pos.lerpVectors(st.toBody(rest, V()), pos, w);
    w = smooth(0, 0.3, w);
  }
  A.ik = w;
  A.grip = "palm";
  A.pos.copy(pos);
  dirToBody(V().copy(CLAW_DA).applyQuaternion(turn), yaw, A.a);
  dirToBody(V().copy(CLAW_FACING).applyQuaternion(turn), yaw, A.b);
  A.roll = 0;
  A.spinMax = 0;
  A.shape = shape;
  A.close = close;
  A.pole.set(0.85, -0.45, -0.3).normalize();
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The knife: a cut is a push down and forward through the fruit, the tip a little low, ending with the straight   */
/* of the edge flat on the board under the fruit's middle.                                                         */
/* ------------------------------------------------------------------------------------------------------------ */
const KN = TOOLS.knife;
const edgeY = (z: number) => (z <= KN.bellyZ ? KN.edgeY : KN.edgeY + KN.bellyR - Math.sqrt(Math.max(0, KN.bellyR ** 2 - (z - KN.bellyZ) ** 2)));
/** The edge's lowest point below the grip, along the blade's up, at pitch p (tip down). */
const edgeLow = (p: number) => {
  let m = Infinity;
  for (let z = KN.heelZ; z <= KN.tipZ; z += 0.002) m = Math.min(m, -z * Math.sin(p) + edgeY(z) * Math.cos(p));
  return m;
};
/** The knife over the fruit: its point a little up (the heel goes in first), level by the bottom of the cut. */
const PITCH0 = -0.1;
const EDGE_MID = (KN.heelZ + KN.bellyZ) / 2;
const LOW0 = edgeLow(PITCH0);
/** A cut: through `P` (the cut's middle, on the board), the blade's plane along d with up U, the fruit `top` high. */
interface Cut {
  P: V3;
  d: V3;
  U: V3;
  top: number;
}
/** The grip, the handle's axis and the blade's up, s of the way down a cut (0 over the fruit, 1 through it). */
function knifeAt(c: Cut, s: number, at: V3, axis: V3, up: V3): void {
  const p = PITCH0 * (1 - s);
  axis.copy(c.d).multiplyScalar(Math.cos(p)).addScaledVector(c.U, -Math.sin(p));
  up.copy(c.U).multiplyScalar(Math.cos(p)).addScaledVector(c.d, Math.sin(p));
  const end = c.P.clone().addScaledVector(c.d, -EDGE_MID).addScaledVector(c.U, -KN.edgeY + 0.0006);
  const rise = c.top + 0.012 - LOW0 - (-KN.edgeY + 0.0006);
  at.copy(end).addScaledVector(c.U, rise * (1 - s)).addScaledVector(c.d, -0.015 * (1 - s));
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The film's acts.                                                                                                */
/* ------------------------------------------------------------------------------------------------------------ */
interface Span {
  t0: number;
  t1: number;
}
/** The left hand: the claw's fingertips on a point that may move over the act. */
interface LAct extends Span {
  ask: (u: number, out: HandAsk) => HandAsk;
}
/** What an act asks of the left hand: the palm's point and its frame (as a turn of the chop's); the claw, or a grasp
 *  closing on a held thing (its centre, and its surface as a distance from that centre); and how closed. */
interface HandAsk {
  palm: V3;
  q: Q4;
  grasp: boolean;
  close: number;
  centre: V3;
  sdf: ((p: V3) => number) | null;
}
const newAsk = (): HandAsk => ({ palm: V(), q: new THREE.Quaternion(), grasp: false, close: 1, centre: V(), sdf: null });
/** The claw, its fingertips on a point. */
function clawAsk(contact: V3, o: HandAsk): HandAsk {
  clawTurn(contact, o.q);
  clawPalm(contact, o.q, o.palm);
  o.grasp = false;
  o.close = CLAW_C;
  o.sdf = null;
  return o;
}
/** A grasp: how the hand takes a thing, from the thing's frame. */
interface GraspOf {
  /** The hand's frame, as a turn of the chop's. */
  q: Q4;
  /** The palm from the thing's centre (world). */
  off: V3;
  centre: (f: Pose, o: V3) => V3;
  sdf: (p: V3) => number;
}
function graspAsk(g: GraspOf, f: Pose, close: number, o: HandAsk): HandAsk {
  g.centre(f, o.centre);
  o.palm.copy(o.centre).add(g.off);
  o.q.copy(g.q);
  o.grasp = true;
  o.close = close;
  o.sdf = g.sdf;
  return o;
}
/** From one ask to another at s (0..1, even in time): the palm over the way between, the frame turning, and from a
 *  claw to a grasp (or back) the hand opening, changing and closing again. */
function askBetween(a: HandAsk, b: HandAsk, hump: number, s: number, o: HandAsk): HandAsk {
  arc(a.palm, b.palm, hump, s, o.palm);
  o.q.slerpQuaternions(a.q, b.q, mj(0.1, 0.9, s));
  if (a.grasp === b.grasp) {
    o.grasp = a.grasp;
    o.close = lerp(a.close, b.close, mj(0, 1, s));
  } else if (s < 0.5) {
    o.grasp = a.grasp;
    o.close = a.close * (1 - mj(0, 0.45, s));
  } else {
    o.grasp = b.grasp;
    o.close = b.close * mj(0.55, 1, s);
  }
  const g = !o.grasp ? null : b.grasp && (s >= 0.5 || !a.grasp) ? b : a;
  if (g) o.centre.copy(g.centre);
  o.sdf = g ? g.sdf : null;
  return o;
}
/** The knife: a cut (`cut`), or held ready over the next one. */
interface KAct extends Span {
  cut: Cut;
  /** A cut proper (down, through, back up), or held at its start. */
  cuts: boolean;
  /** Held off this way (waiting, clear of the hand setting the fruit for it). */
  aside?: V3;
}
/** A carry: something taken in the left hand at `grab`, let go at `rel` (routine seconds). */
interface Carry {
  grab: number;
  rel: number;
  /** Its frame where it is taken from, at the grab. */
  from: Pose;
}
/** A carry's fractions: the reach to the thing till GRAB[0], taken by GRAB[1]; carried till LET_GO[0], let go by
 *  LET_GO[1]; the hand off it after. */
const GRAB = [0.3, 0.34] as const;
const LET_GO = [0.88, 0.92] as const;
/** Where a carried thing's frame goes, k of the way (k even in time): up clear of what is round it, across, down,
 *  each part a minimum-jerk step, the lift mostly done before it moves off (at `across`; later, for a thing that
 *  must come up out of a box first) and the move mostly done before it lowers. */
function carryPath(a: Pose, b: Pose, clearY: number, k: number, out: Pose, lower = 0.62, across = 0.1): Pose {
  const kx = mj(across, 0.9, k);
  out.p.set(lerp(a.p.x, b.p.x, kx), 0, lerp(a.p.z, b.p.z, kx));
  out.p.y = k < lower ? lerp(a.p.y, clearY, mj(0, 0.38, k)) : lerp(clearY, b.p.y, mj(lower, 1, k));
  out.q.slerpQuaternions(a.q, b.q, mj(0.15, 0.85, k));
  return out;
}
/** A hand's way from a to b at s (0..1, even in time): across in a minimum-jerk step, up over whatever lies between
 *  (by `hump`, less for a short way), and down onto b nearly straight once it is over it. */
function arc(a: V3, b: V3, hump: number, s: number, o: V3): V3 {
  o.lerpVectors(a, b, mj(0.05, 0.9, s));
  const top = Math.max(a.y, b.y) + Math.min(hump, 0.3 * Math.hypot(b.x - a.x, b.z - a.z));
  // The time up and the time down shared as the heights are (a reach up into a case is mostly rising).
  const up = top - a.y;
  const down = top - b.y;
  const m = 0.9 * clamp(up / Math.max(1e-6, up + down), 0.2, 0.8);
  o.y = s < m + 0.05 ? lerp(a.y, top, mj(0, m, s)) : lerp(top, b.y, mj(m + 0.1, 1, s));
  return o;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The lab.                                                                                                        */
/* ------------------------------------------------------------------------------------------------------------ */
export function mountInSeasonLab(root: HTMLElement): void {
  const mountT0 = performance.now();
  const stageEl = root.querySelector<HTMLElement>("[data-is-stage]");
  const canvas = root.querySelector<HTMLCanvasElement>("[data-is-canvas]");
  if (!stageEl || !canvas) return;
  const maybeRenderer = createStudioRenderer(canvas, false);
  if (!maybeRenderer) return;
  const renderer = maybeRenderer;
  renderer.toneMappingExposure = 1.0;
  const phone = window.matchMedia("(max-width: 720px)").matches;
  const detail = roomDetail();
  const fine = detail === 2;

  const scene = new THREE.Scene();
  scene.background = backdrop();
  scene.fog = new THREE.Fog(0x151510, 9, 18);
  scene.environment = studioEnvironment(renderer);
  scene.environmentIntensity = 0.6;
  const lights = studioLights(scene, new THREE.Vector3(0.2, 0.95, -0.2), 2.6, phone ? 1024 : 2048);
  lights.key.position.set(-1.6, 6.2, 4.0);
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
  const table = buildFixture(TABLE.id, TABLE, detail);
  table.group.position.set(TABLE_X1, 0, TABLE_Z0);
  table.group.rotation.y = Math.PI;
  scene.add(table.group);
  const board = buildFixture(BOARD.id, BOARD, detail);
  board.group.position.set(BOARD_X0, TOP, BOARD_Z1);
  scene.add(board.group);
  const knife = makeTool("knife");

  /* -------------------------------------------------------------------------------------------------------- */
  /* The fruit's geometry and materials.                                                                       */
  /* -------------------------------------------------------------------------------------------------------- */
  const segs = fine ? 28 : 16;
  const skin = berrySkin();
  const skinMat = new THREE.MeshPhysicalMaterial({ map: skin.map, bumpMap: skin.bump, bumpScale: 1.2, roughness: 0.32, metalness: 0, clearcoat: 0.55, clearcoatRoughness: 0.28 });
  const acrossMat = new THREE.MeshPhysicalMaterial({ map: berryInside(true), roughness: 0.4, metalness: 0, clearcoat: 0.5, clearcoatRoughness: 0.2 });
  const alongMat = new THREE.MeshPhysicalMaterial({ map: berryInside(false), roughness: 0.4, metalness: 0, clearcoat: 0.5, clearcoatRoughness: 0.2 });
  const calyxMat = new THREE.MeshStandardMaterial({ color: 0x4f7d2c, roughness: 0.6, metalness: 0, side: THREE.DoubleSide });
  const capProf = BERRY_PROF.slice(HULL_J);
  const bodyProf = BERRY_PROF.slice(0, HULL_J + 1);
  const ringAt = (n: number, f: (a: number) => V3) => Array.from({ length: n + 1 }, (_, k) => f(k / n));
  const wholeGeo = lathe(BERRY_PROF, 0, 2 * Math.PI, segs);
  const calyxGeo = calyxGeometry();
  // The cap: its piece of skin over the shoulder, and the cut across facing the tip.
  const capGeo = mergeGeometries(
    [lathe(capProf, 0, 2 * Math.PI, segs), fan(V(0, YH, 0), ringAt(segs, (f) => V(RH * Math.sin(2 * Math.PI * f), YH, RH * Math.cos(2 * Math.PI * f))), V(0, -1, 0), (p) => [(p.x / RH + 1) / 2, (p.z / RH + 1) / 2])],
    true,
  )!;
  /** A half of the hulled berry, x >= 0 (side 1) or x <= 0 (side -1): its skin, the cut along it, the hull's half. */
  const halfGeo = (side: 1 | -1) => {
    const phi0 = side > 0 ? 0 : Math.PI;
    const sk = lathe(bodyProf, phi0, phi0 + Math.PI, Math.round(segs / 2));
    const rimL = bodyProf.map((p) => V(0, p[1], -p[0]));
    const rimR = bodyProf.map((p) => V(0, p[1], p[0])).reverse();
    const along = fan(V(0, YH * 0.55, 0), [...rimL, ...rimR, rimL[0]!], V(-side, 0, 0), (p) => [(p.z / BR + 1) / 2, p.y / YH]);
    const top = fan(V(0, YH, 0), ringAt(Math.round(segs / 2), (f) => V(RH * Math.sin(phi0 + Math.PI * f), YH, RH * Math.cos(phi0 + Math.PI * f))), V(0, 1, 0), (p) => [(p.x / RH + 1) / 2, (p.z / RH + 1) / 2]);
    return mergeGeometries([sk, along, top], true)!;
  };
  const halfGeos = [halfGeo(1), halfGeo(-1)] as const;
  const halfMats = [skinMat, alongMat, acrossMat];
  const capMats = [skinMat, acrossMat];

  const peel = orangePeel();
  const peelMat = new THREE.MeshPhysicalMaterial({ map: peel.map, bumpMap: peel.bump, bumpScale: 0.8, roughness: 0.5, metalness: 0, clearcoat: 0.25, clearcoatRoughness: 0.45 });
  const oAcrossMat = new THREE.MeshPhysicalMaterial({ map: orangeInside(true), roughness: 0.35, metalness: 0, clearcoat: 0.6, clearcoatRoughness: 0.2 });
  const oAlongMat = new THREE.MeshPhysicalMaterial({ map: orangeInside(false), roughness: 0.35, metalness: 0, clearcoat: 0.6, clearcoatRoughness: 0.2 });
  const octGeos = OCTS.map((o) => octantGeometry(o, fine));
  const octMats = [peelMat, oAcrossMat, oAlongMat, oAlongMat];
  const wholeOrangeGeo = spherePatch(OR, 0, 2 * Math.PI, 0, Math.PI, fine ? 40 : 24, fine ? 20 : 12);

  /* -------------------------------------------------------------------------------------------------------- */
  /* Resting poses and the packings (in a basket, a cup).                                                      */
  /* -------------------------------------------------------------------------------------------------------- */
  const wholePts = [...samplesOf(wholeGeo, 60)];
  const bodyPts = samplesOf(lathe(bodyProf, 0, 2 * Math.PI, 12), 60);
  const insideBerry = (p: V3, y1: number) => p.y >= 0 && p.y <= y1 && p.x * p.x + p.z * p.z <= (berryR(p.y) * 0.88) ** 2;
  const halfShape = (side: 1 | -1): Shape => shapeOf(samplesOf(halfGeos[side > 0 ? 0 : 1], 48), (p) => side * p.x >= 0 && insideBerry(p, YH));
  const octShape = (o: Oct): Shape => shapeOf(samplesOf(octGeos[OCTS.indexOf(o)]!, 48), (p) => o[0] * p.x >= 0 && o[1] * p.y >= 0 && o[2] * p.z >= 0 && p.lengthSq() <= (OR * 0.9) ** 2);
  /** Inside the cup, or in a low dome over its rim (the fruit heaped a little, as a full cup is). */
  const MOUND = 0.03;
  const inCup = (p: V3, rest: boolean) => {
    if (p.y < 0.0018) return false;
    const r = p.y <= CUP.h ? cupInner(p.y) - 0.0009 : (CUP.rt - 0.0015) * (rest ? Math.sqrt(Math.max(0, 1 - ((p.y - CUP.h) / MOUND) ** 2)) : 1);
    return p.x * p.x + p.z * p.z <= r * r;
  };
  /** Eight berries' halves into a cup, berry by berry; an orange's eight quarters-of-halves, the +x half's first. */
  const berrySlots = pack(
    Array.from({ length: 16 }, (_, i) => halfShape(i % 2 ? -1 : 1)),
    inCup,
    CUP.rt - 0.012,
    2027,
  );
  const ORANGE_ORDER: Oct[] = [...OCTS.filter((o) => o[1] > 0), ...OCTS.filter((o) => o[1] < 0)];
  const orangeSlots = pack(ORANGE_ORDER.map(octShape), inCup, CUP.rt - 0.016, 4049);
  // A pint basket's berries: sixteen whole, the top eight the ones the cook takes.
  const inBasket = (p: V3, rest: boolean) => {
    if (p.y < 0.0025) return false;
    const hw = BASKET.bot / 2 - 0.0032 + ((BASKET.top - BASKET.bot) / 2) * (Math.min(p.y, BASKET.h) / BASKET.h);
    // Heaped over the rim, as a pint is sold: a low dome.
    const k = p.y <= BASKET.h || !rest ? 1 : Math.sqrt(Math.max(0, 1 - ((p.y - BASKET.h) / 0.04) ** 2));
    return Math.abs(p.x) <= hw * k && Math.abs(p.z) <= hw * k;
  };
  const wholeShape = shapeOf(samplesOf(wholeGeo, 48), (p) => insideBerry(p, BL));
  /** A 12 oz pint holds about eighteen large berries; the fourteen that show in its heap are made, and the cook takes
   *  the top eight of the first basket, the highest first. */
  const PER_PINT = 14;
  const basketSlots = pack(Array.from({ length: PER_PINT }, () => wholeShape), inBasket, BASKET.bot / 2 - 0.012, 6151, 20);
  const TAKEN = [...basketSlots.keys()].sort((a, b) => wholeShape.mid.clone().applyQuaternion(basketSlots[b]!.q).y + basketSlots[b]!.p.y - (wholeShape.mid.clone().applyQuaternion(basketSlots[a]!.q).y + basketSlots[a]!.p.y)).slice(0, 8);
  const takenSlot = (k: number) => TAKEN[k]!;

  /* -------------------------------------------------------------------------------------------------------- */
  /* The cases.                                                                                                */
  /* -------------------------------------------------------------------------------------------------------- */
  const flat = kraftBox(FLAT.L, FLAT.D, FLAT.H, FLAT.wall, ["STRAWBERRIES", "12 DRY PINTS · 12 OZ EACH", "KEEP COOL · HANDLE WITH CARE"], 301);
  flat.position.copy(FLAT_AT);
  scene.add(flat);
  const basketGroup = (() => {
    const s = new Shop(detail, "pint-basket");
    const t = (BASKET.top - BASKET.bot) / 2;
    const prof: [number, number][] = [
      [t, 0],
      [0.0006, BASKET.h - 0.002],
      [0, BASKET.h],
      [0.0016, BASKET.h + 0.0008],
      [0.0024, BASKET.h - 0.001],
      [t + 0.0022, 0.0022],
    ];
    const pulp = new THREE.MeshStandardMaterial({ color: 0x5c7a45, roughness: 0.96, metalness: 0 });
    const g = vessel(s, BASKET.top, BASKET.top, 0.008, prof);
    s.add(pulp, g);
    return s.build().group;
  })();
  /** The flat's twelve baskets: 4 along, 3 deep; the one at the back right (nearest the board) the cook's. */
  const basketAt = (i: number, j: number) => V(FLAT_AT.x - (FLAT.L - 2 * FLAT.wall) / 2 + ((FLAT.L - 2 * FLAT.wall) * (i + 0.5)) / 4, TOP + FLAT.wall, FLAT_AT.z - (FLAT.D - 2 * FLAT.wall) / 2 + ((FLAT.D - 2 * FLAT.wall) * (j + 0.5)) / 3);
  const baskets: { at: V3; turn: number }[] = [];
  for (let j = 0; j < 3; j++) for (let i = 0; i < 4; i++) baskets.push({ at: basketAt(i, j), turn: ((i * 3 + j * 2) % 4) * (Math.PI / 2) });
  const MY_BASKET = 0;
  for (const [n, b] of baskets.entries()) {
    const g = n === 0 ? basketGroup : basketGroup.clone();
    g.position.copy(b.at);
    scene.add(g);
  }
  /** A berry's pose in a basket: its slot turned with the basket. */
  const inBasketPose = (b: number, k: number): Pose => {
    const turn = new THREE.Quaternion().setFromAxisAngle(UP, baskets[b]!.turn);
    return compose(pose(baskets[b]!.at.clone(), turn), basketSlots[k]!);
  };
  const capInst = new THREE.InstancedMesh(calyxGeo, calyxMat, 12 * PER_PINT);
  const wholeInst = new THREE.InstancedMesh(wholeGeo, skinMat, 12 * PER_PINT);
  {
    let n = 0;
    const m = new THREE.Matrix4();
    for (let b = 0; b < 12; b++)
      for (let k = 0; k < PER_PINT; k++) {
        if (b === MY_BASKET && TAKEN.includes(k)) continue;
        matOf(inBasketPose(b, k), m);
        wholeInst.setMatrixAt(n, m);
        capInst.setMatrixAt(n, m);
        n++;
      }
    wholeInst.count = n;
    capInst.count = n;
    for (const im of [wholeInst, capInst]) {
      im.castShadow = true;
      im.receiveShadow = true;
      im.instanceMatrix.needsUpdate = true;
      im.computeBoundingSphere();
      scene.add(im);
    }
  }

  const carton = kraftBox(CARTON.L, CARTON.D, CARTON.H, CARTON.wall, ["NAVEL ORANGES", "40 LB NET · 64 COUNT", "KEEP COOL 38–48 °F"], 331);
  carton.position.copy(CARTON_AT);
  scene.add(carton);
  /** The carton's top two layers, close packed: the top's five, four, five; the one below in its hollows (two rows of
   *  them clear of the front wall). The top layer's first (at the back right, nearest the board) is the cook's. */
  const cartonSpots: V3[] = [];
  {
    const x0 = CARTON_AT.x - CARTON.L / 2 + CARTON.wall + OR + 0.002;
    const z0 = CARTON_AT.z - CARTON.D / 2 + CARTON.wall + OR + 0.002;
    const dz = 2 * OR * Math.sin(Math.PI / 3);
    const yTop = TOP + CARTON.wall + OR + 3 * 2 * OR * Math.sqrt(2 / 3);
    for (const [layer, y] of [[0, yTop], [1, yTop - 2 * OR * Math.sqrt(2 / 3)]] as const)
      for (let r = 0; r < (layer ? 2 : 3); r++) {
        const odd = (r + layer) % 2 === 1;
        const n = odd ? 4 : 5;
        for (let c = 0; c < n; c++) cartonSpots.push(V(x0 + (odd ? OR : 0) + c * 2 * OR, y, z0 + r * dz + (layer ? dz / 3 : 0)));
      }
  }
  const orangeInst = new THREE.InstancedMesh(wholeOrangeGeo, peelMat, cartonSpots.length);
  {
    const m = new THREE.Matrix4();
    let s = 99;
    const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
    let n = 0;
    for (const [k, sp] of cartonSpots.entries()) {
      if (k === 0) continue;
      const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rnd() * 6.28, rnd() * 6.28, rnd() * 6.28));
      const sc = 0.97 + rnd() * 0.05;
      m.compose(sp, q, V(sc, sc, sc));
      orangeInst.setMatrixAt(n++, m);
    }
    orangeInst.count = n;
    orangeInst.castShadow = true;
    orangeInst.receiveShadow = true;
    orangeInst.computeBoundingSphere();
    scene.add(orangeInst);
  }
  /** What the cup, the left arm and the fruit coming out must keep clear of round each case (for the probe): its four
   *  walls; the pints' heaped berries but the cook's own; the oranges left in the carton. */
  const wallsOf = (b: { L: number; D: number; H: number; wall: number }, at: V3) => {
    const [x0, x1, z0, z1, y0, y1, w] = [at.x - b.L / 2, at.x + b.L / 2, at.z - b.D / 2, at.z + b.D / 2, TOP, TOP + b.H, b.wall];
    return [
      [x0, z0, x0 + w, z1],
      [x1 - w, z0, x1, z1],
      [x0, z0, x1, z0 + w],
      [x0, z1 - w, x1, z1],
    ].map(([a, c, d, e]) => new THREE.Box3(V(a, y0, c), V(d, y1, e)));
  };
  const CASE_SOLIDS = {
    straw: {
      boxes: wallsOf(FLAT, FLAT_AT).concat(baskets.filter((_, n) => n !== MY_BASKET).map((b) => new THREE.Box3(V(b.at.x - BASKET.top / 2, b.at.y, b.at.z - BASKET.top / 2), V(b.at.x + BASKET.top / 2, b.at.y + BASKET.h + 0.03, b.at.z + BASKET.top / 2)))),
      balls: [] as V3[],
    },
    orange: { boxes: wallsOf(CARTON, CARTON_AT), balls: cartonSpots.slice(1) },
  };

  /* -------------------------------------------------------------------------------------------------------- */
  /* The tray and the cups.                                                                                    */
  /* -------------------------------------------------------------------------------------------------------- */
  {
    const s = new Shop(detail, "half-sheet");
    const prof: (readonly [number, number])[] = s.fine(2)
      ? [[0.006, -0.025], [0.003, -0.0235], [0.0012, -0.005], [-0.0012, -0.0038], [-0.0026, -0.0018], [-0.0016, 0.0004], [0.0012, 0.0004], [0.0026, -0.002], [0.0036, -0.0236], [0.0066, -0.0246]]
      : [[0.006, -0.025], [0.0012, -0.005], [-0.0026, -0.0018], [0.0012, 0.0004], [0.0036, -0.0236], [0.0066, -0.0246]];
    s.add(palette().alu, vessel(s, TRAY.w, TRAY.d, 0.012, prof));
    const g = s.build().group;
    g.position.set(TRAY.x, TRAY_RIM, TRAY.z);
    scene.add(g);
  }
  const cupGeo = cupGeometry();
  const cupMat = new THREE.MeshPhysicalMaterial({ color: 0xffffff, transparent: true, opacity: 0.2, roughness: 0.05, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.04, depthWrite: false });
  const makeCup = () => {
    const g = new THREE.Group();
    const m = new THREE.Mesh(cupGeo, cupMat);
    m.renderOrder = 2;
    g.add(m);
    return g;
  };
  const trayCups: Pose[] = [];
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 4; c++) {
      if (c === 0 && r === 0) continue;
      trayCups.push(pose(TRAY_SLOT(c, r), new THREE.Quaternion().setFromAxisAngle(UP, (c * 1.7 + r * 2.9) % 6.28)));
    }
  for (const tc of trayCups) {
    const g = makeCup();
    g.position.copy(tc.p);
    g.quaternion.copy(tc.q);
    scene.add(g);
  }
  // Their fruit: each piece's slot turned with its cup.
  const halfInst = halfGeos.map((g) => new THREE.InstancedMesh(g, halfMats, trayCups.length * 8));
  const octInst = octGeos.map((g) => new THREE.InstancedMesh(g, octMats, trayCups.length));
  {
    const m = new THREE.Matrix4();
    for (const [c, tc] of trayCups.entries()) {
      for (let i = 0; i < 16; i++) halfInst[i % 2]!.setMatrixAt(c * 8 + (i >> 1), matOf(compose(tc, berrySlots[i]!), m));
      for (const [i, o] of ORANGE_ORDER.entries()) octInst[OCTS.indexOf(o)]!.setMatrixAt(c, matOf(compose(tc, orangeSlots[i]!), m));
    }
    for (const im of [...halfInst, ...octInst]) {
      im.castShadow = true;
      im.receiveShadow = true;
      im.instanceMatrix.needsUpdate = true;
      im.computeBoundingSphere();
      scene.add(im);
    }
  }
  const cup = makeCup();
  scene.add(cup);

  /* -------------------------------------------------------------------------------------------------------- */
  /* The working fruit: eight berries (cap, two halves each), one orange (eight octants).                      */
  /* -------------------------------------------------------------------------------------------------------- */
  const shadowed = (m: THREE.Mesh) => {
    m.castShadow = true;
    m.receiveShadow = true;
    return m;
  };
  const berries = Array.from({ length: 8 }, () => {
    const cap = new THREE.Group();
    cap.add(shadowed(new THREE.Mesh(capGeo, capMats)), shadowed(new THREE.Mesh(calyxGeo, calyxMat)));
    const halves = [shadowed(new THREE.Mesh(halfGeos[0], halfMats)), shadowed(new THREE.Mesh(halfGeos[1], halfMats))] as const;
    scene.add(cap, ...halves);
    return { cap, halves };
  });
  const octs = octGeos.map((g) => {
    const m = shadowed(new THREE.Mesh(g, octMats));
    scene.add(m);
    return m;
  });

  /* -------------------------------------------------------------------------------------------------------- */
  /* Where the pieces rest on the board.                                                                       */
  /* -------------------------------------------------------------------------------------------------------- */
  const capPts = samplesOf(capGeo, 40).concat(samplesOf(calyxGeo, 40));
  /** Berry k is hulled lying across the knife, its stem to the cook's right, and halved lying along it, a little to the
   *  left; each 30 mm further along the knife than the one before (a cap's cut face is 26 mm across, its leaves a
   *  little more), so their caps lie in a row clear of each other, the last still in the left hand's reach. */
  const BERRY_F = (k: number) => -0.1 + 0.03 * k;
  const hullRest = lyingTurn(wholePts, LEFT.clone().negate());
  /** For the hull the claw's fingertips pinch the berry and lift its tip till it lies nearly level (a berry rests tip
   *  down by about 30 degrees), so the knife cuts square across it with the blade almost upright. */
  const hullHold = tiltTurn(wholePts, LEFT.clone().negate(), (8 * Math.PI) / 180);
  const halveRest = lyingTurn(bodyPts, KD);
  /** A lying berry's frame with its middle (0.55 of the way up its axis) over a point on the board. */
  const lying = (rest: { q: Q4; lift: number }, at: V3): Pose => {
    const mid = V(0, 0.55 * BL, 0).applyQuaternion(rest.q);
    return pose(V(at.x - mid.x, BOARD_Y + rest.lift, at.z - mid.z), rest.q.clone());
  };
  const HULL_REST = Array.from({ length: 8 }, (_, k) => lying(hullRest, onBoard(0.022, BERRY_F(k))));
  const HULL_HELD = Array.from({ length: 8 }, (_, k) => lying(hullHold, onBoard(0.022, BERRY_F(k))));
  const HALVE_AT = Array.from({ length: 8 }, (_, k) => lying(halveRest, onBoard(0.06, BERRY_F(k))));
  const hullPose = (k: number) => HULL_REST[k]!;
  const hullHeld = (k: number) => HULL_HELD[k]!;
  const halvePose = (k: number) => HALVE_AT[k]!;
  /** The hull's cut: the plane across the held berry's axis at YH, through it to the board. */
  const hullCut = (k: number): Cut => {
    const f = hullHeld(k);
    const axis = V(0, 1, 0).applyQuaternion(f.q);
    const Ph = V(0, YH, 0).applyQuaternion(f.q).add(f.p);
    const U = KD.clone().cross(axis).normalize();
    if (U.y < 0) U.negate();
    const P = Ph.clone().addScaledVector(U, -(Ph.y - BOARD_Y) / U.y);
    return { P, d: KD.clone(), U, top: BR * 2 + 0.002 };
  };
  const halveCut = (k: number): Cut => {
    const f = halvePose(k);
    const mid = V(0, 0.5 * YH, 0).applyQuaternion(f.q).add(f.p);
    return { P: V(mid.x, BOARD_Y, mid.z), d: KD.clone(), U: UP.clone(), top: BR * 2 + 0.002 };
  };
  /** The cap at rest, fallen outward from the cut onto its calyx, the cut face up (each turned a little its own way). */
  const capRestOf = (k: number): Pose => {
    // Its axis from the cut to the stem points down and out to the right; x along the knife, z = x × y.
    const x = KD.clone();
    const y = V().addScaledVector(LEFT, -0.3).addScaledVector(UP, -0.95).normalize();
    const q = new THREE.Quaternion().setFromAxisAngle(UP, 0.35 * Math.sin(2.7 * k + 1)).multiply(basisQ(x, y, x.clone().cross(y)));
    const c = hullCut(k);
    const lift = restLift(capPts, q);
    const ctr = V(0, YH + 0.002, 0).applyQuaternion(q);
    const spot = c.P.clone().addScaledVector(LEFT, -0.021);
    return pose(V(spot.x - ctr.x, BOARD_Y + lift, spot.z - ctr.z), q);
  };
  const CAP_REST = Array.from({ length: 8 }, (_, k) => capRestOf(k));
  const capRest = (k: number) => CAP_REST[k]!;

  // The orange: on the board for the first cut, its navel to the cook's left (local y along LEFT, z along the knife).
  const ORANGE_Q = basisQ(UP.clone().negate(), LEFT, KD);
  const O_AT = onBoard(0, 0.02);
  const orangeOnBoard = pose(O_AT.clone().setY(BOARD_Y + OR), ORANGE_Q.clone());
  const orangeInCarton = pose(cartonSpots[0]!.clone(), ORANGE_Q.clone());
  const ROLL = (OR * Math.PI) / 2;
  /** Each half fallen open, cut face up: the + half (navel's) rolled out to the left, the - half to the right. */
  const halfOpen = (side: 1 | -1, f: number): Pose => {
    const q = new THREE.Quaternion().setFromAxisAngle(KD, -side * (Math.PI / 2) * f).multiply(ORANGE_Q);
    return pose(O_AT.clone().addScaledVector(LEFT, side * ROLL * f).setY(BOARD_Y + OR), q);
  };
  /** Each half's quarter turn between its two cuts, anticlockwise seen from above, in two steps: the claw turns it an
   *  eighth with the hand (TURN_STEP), lifts, turns back and sets down (TURN_BACK), and turns it again. At `r`. */
  const TURN_STEP = 0.45;
  const TURN_BACK = 0.35;
  const halfAngle = (turn: Span, r: number) => {
    const u = r - turn.t0;
    return (Math.PI / 4) * (smooth(0.15, 0.85, u / TURN_STEP) + smooth(0.15, 0.85, (u - TURN_STEP - TURN_BACK) / TURN_STEP));
  };
  const halfCut = (side: 1 | -1): Cut => ({ P: O_AT.clone().addScaledVector(LEFT, side * ROLL), d: KD.clone(), U: UP.clone(), top: OR + 0.003 });

  /* -------------------------------------------------------------------------------------------------------- */
  /* The cook.                                                                                                 */
  /* -------------------------------------------------------------------------------------------------------- */
  const cook = makeStaff("p50", phone ? 1 : 2, { seed: 63, apron: 0x3d4a33, sleeves: "rolled" });
  // What the left hand takes is light: no leaning back against its weight.
  cook.itemKg = 0;
  scene.add(cook.group);
  let cookReady = false;
  void cook.ready.then(() => {
    cookReady = true;
    cacheHands();
    void gate.refresh(scene);
  });

  /* -------------------------------------------------------------------------------------------------------- */
  /* The plan: the acts for the month's fruit, and the times its pieces move by.                               */
  /* -------------------------------------------------------------------------------------------------------- */
  type BerryT = { fetch: Span; hull: Span; turn: Span; halve: Span; gather: Span };
  type HalfT = { cutA: Span; turn: Span; cutB: Span; gather: Span };
  interface Film {
    fruit: Fruit;
    L: LAct[];
    K: KAct[];
    lapses: { r0: number; r1: number; speed: number }[];
    carries: Carry[];
    end: number;
    berries: BerryT[];
    orange: { fetch: Span; cut1: Span; halves: [HalfT, HalfT] } | null;
    keys: Record<string, number>;
  }
  // The claw's index fingertip over the board, the little finger (the lowest) just on it.
  const restContact = onBoard(0.3, -0.05, BOARD_Y + 0.0205);
  const KNIFE_ASIDE = V().addScaledVector(LEFT, -0.09).addScaledVector(UP, 0.03);
  // The knife waits off to the right of the work and well up, clear of the far orange half the claw goes in for.
  const KNIFE_REST: Cut = { P: onBoard(-0.13, -0.07), d: KD.clone(), U: UP.clone(), top: 0.1 };
  /** A berry (or its two halves, together) from above, the hand as the claw's before it is pitched down onto its
   *  fingertips (a pitched hand winds the wrist round as it travels), drawn back along the fingers so that their ends
   *  close round it. */
  const BERRY_GRIP: GraspOf = { q: CLAW_RQ.clone().invert(), off: V().addScaledVector(LEFT, 0.0227).addScaledVector(UP, 0.0524).addScaledVector(KD, 0.0066).addScaledVector(CLAW_DA0, -0.025), centre: (f, o) => o.copy(wholeShape.mid).applyQuaternion(f.q).add(f.p), sdf: (p) => p.length() - 0.0175 };
  const capTop = (f: Pose, out: V3, along = 0.55, side = 0) => out.set(side, along * BL, 0).applyQuaternion(f.q).add(f.p).add(V(0, BR * 0.95, 0));
  /** The berry's skin (to `y1` up its axis) over the world point (x, z), a millimetre above it, as a fingertip
   *  rests on it. */
  const skinAt = (f: Pose, at: V3, y1: number): V3 => {
    const inv = f.q.clone().invert();
    const p = V();
    for (let y = f.p.y + 2 * BR; y > f.p.y - 2 * BR; y -= 0.0004) {
      p.set(at.x, y, at.z).sub(f.p).applyQuaternion(inv);
      if (p.y >= 0 && p.y <= y1 && p.x * p.x + p.z * p.z <= berryR(p.y) ** 2) return at.setY(y + 0.001);
    }
    return at;
  };

  function buildPlan(fruit: Fruit): Film {
    const L: LAct[] = [];
    const K: KAct[] = [];
    const carries: Carry[] = [];
    const lapseAt: { t: number; speed: number }[] = [];
    const keys: Record<string, number> = {};
    let t = 0;
    const tmpL = V();
    /** A claw act: the fingertips' point through it. */
    const lact = (t0: number, t1: number, contact: (u: number, o: V3) => V3) => L.push({ t0, t1, ask: (u, o) => clawAsk(contact(u, tmpL), o) });
    const kcut = (t0: number, t1: number, cut: Cut) => K.push({ t0, t1, cut, cuts: true });
    // Ready to start: the hand on the board, the knife over its rest.
    lact(-1, 0.6, (_, o) => o.copy(restContact));
    t = 0.6;
    const berriesT: BerryT[] = [];
    let orangeT: Film["orange"] = null;
    /** What the hand is asked for as the next act begins: the last act's ask at its end. */
    const lastAsk = () => L[L.length - 1]!.ask(1, newAsk());
    /** A carry: the hand's reach from where it is to the thing, then the thing carried from `from` to `to` over
     *  `clearY`, held in the claw with its fingertips at `top`, or in a grasp (`grip`); off it by `lift` after the
     *  let-go, or (`lift` 0) left on it as the claw at `top` for what comes next. */
    const carry = (dur: number, from: () => Pose, to: () => Pose, clearY: number, top: (f: Pose, o: V3) => V3, lift = 0.035, lower = 0.62, grip: GraspOf | null = null, across = 0.1): Span => {
      const t0 = t;
      const t1 = t + dur;
      const a = from();
      const b = to();
      const path = pose(V(), new THREE.Quaternion());
      const start = lastAsk();
      const onIt = grip ? graspAsk(grip, a, 1, newAsk()) : clawAsk(top(a, V()), newAsk());
      const open = grip ? graspAsk(grip, b, 0, newAsk()) : null;
      const regrip = clawAsk(top(b, V()), newAsk());
      const at = V();
      L.push({
        t0,
        t1,
        ask: (u, o) => {
          if (u < GRAB[0]) return askBetween(start, onIt, 0.045, u / GRAB[0], o);
          carryPath(a, b, clearY, clamp((u - GRAB[1]) / (LET_GO[0] - GRAB[1]), 0, 1), path, lower, across);
          if (!grip) clawAsk(top(path, at), o);
          else graspAsk(grip, path, 1 - mj(LET_GO[0], LET_GO[1], u), o);
          o.palm.y += lift * mj(LET_GO[1], 1, u);
          return o;
        },
      });
      carries.push({ grab: t0 + GRAB[0] * dur, rel: t0 + LET_GO[1] * dur, from: a });
      t = t1;
      // Let go and, to stay on it, turned and closed into the claw where it was set down.
      if (grip && lift === 0) {
        L.push({ t0: t1, t1: t1 + 0.45, ask: (u, o) => askBetween(open!, regrip, 0.01, u, o) });
        t = t1 + 0.45;
      }
      return { t0, t1 };
    };
    /** The hand from where it is to the claw at `to`, over what lies between. */
    const move = (dur: number, to: V3, hump = 0.045): void => {
      const t0 = t;
      const a = lastAsk();
      const b = clawAsk(to, newAsk());
      L.push({ t0, t1: t0 + dur, ask: (u, o) => askBetween(a, b, hump, u, o) });
      t = t0 + dur;
    };
    const still = (dur: number, f: () => Pose, top: (f: Pose, o: V3) => V3, cut?: Cut): Span => {
      const t0 = t;
      const t1 = t + dur;
      const fp = f();
      lact(t0, t1, (_, o) => top(fp, o));
      if (cut) kcut(t0, t1, cut);
      t = t1;
      return { t0, t1 };
    };
    if (fruit === "straw") {
      for (let k = 0; k < 8; k++) {
        if (k === 0) keys.first = t;
        if (k === 1) lapseAt.push({ t, speed: 1.6 });
        if (k === 2) lapseAt.push({ t, speed: 3 });
        if (k === 7) lapseAt.push({ t, speed: 1.6 });
        const fetch = carry(1.7, () => inBasketPose(MY_BASKET, takenSlot(k)), () => hullPose(k), BOARD_Y + 0.145, (f, o) => capTop(f, o), 0, 0.62, BERRY_GRIP);
        const hull = still(0.95, () => hullHeld(k), (f, o) => skinAt(f, capTop(f, o, 0.3, 0).addScaledVector(LEFT, 0.004), BL), hullCut(k));
        // Turned a quarter under the fingertips and slid left of where its cap fell.
        const t0 = t;
        const turn: Span = { t0, t1: t0 + 0.7 };
        const a = hullHeld(k);
        const b = halvePose(k);
        const mid = pose(V(), new THREE.Quaternion());
        lact(turn.t0, turn.t1, (u, o) => {
          const f = lerpPose(a, b, smooth(0.15, 0.85, u), mid);
          return skinAt(f, capTop(f, o, 0.5), YH);
        });
        t = turn.t1;
        // The fingertips on the berry's left flank, the knuckles clear of the blade's flat.
        const halve = still(0.95, () => halvePose(k), (f, o) => skinAt(f, o.copy(V(0, 0.45 * BL, 0).applyQuaternion(f.q).add(f.p)).addScaledVector(LEFT, 0.0135), YH), halveCut(k));
        const gather = carry(1.3, () => halvePose(k), () => pose(CUP_HOME.clone().add(V(0, CUP.h + 0.05, 0)), halvePose(k).q.clone()), CUP_HOME.y + CUP.h + 0.07, (f, o) => capTop(f, o, 0.45), 0.035, 0.62, BERRY_GRIP);
        berriesT.push({ fetch, hull, turn, halve, gather });
      }
    } else {
      keys.first = t;
      // Lowered as soon as it is off the carton, which it leaves at the board's end.
      const fetch = carry(2.7, () => orangeInCarton, () => orangeOnBoard, TOP + CARTON.H + OR + 0.035, (f, o) => o.copy(f.p).add(V(0, OR - 0.002, 0)), 0, 0.42, ORANGE_GRIP, 0.3);
      const cut1 = still(1.1, () => orangeOnBoard, (f, o) => o.copy(f.p).addScaledVector(LEFT, 0.016).addScaledVector(UP, Math.sqrt(OR * OR - 0.016 ** 2) + 0.001), { P: O_AT.clone(), d: KD.clone(), U: UP.clone(), top: 2 * OR + 0.002 });
      // The hand off the + half as it rolls open, over it, onto its face for the next cut.
      const faceAt = (side: 1 | -1, o: V3) => o.copy(O_AT).addScaledVector(LEFT, side * ROLL + 0.016).setY(BOARD_Y + OR + 0.001);
      lact(t, t + 0.6, (u, o) => faceAt(1, o).add(V(0, 0.03 * Math.sin(Math.PI * u), 0)));
      t += 0.6;
      const half = (side: 1 | -1): HalfT => {
        const cutA = still(0.95, () => halfOpen(side, 1), (_, o) => faceAt(side, o), halfCut(side));
        // A quarter turn under the claw in two eighths, the hand turning with the half each time, its fingertips going
        // round with the face they lie on; between and after, lifted a little, turned back and set on the face again.
        const t0 = t;
        const turn: Span = { t0, t1: t0 + 2 * (TURN_STEP + TURN_BACK) };
        const centre = halfOpen(side, 1).p.clone();
        const c0 = faceAt(side, V());
        const yawQ = new THREE.Quaternion();
        const yawed = (th: number, o: HandAsk): HandAsk => {
          const c = c0.clone().sub(centre).applyAxisAngle(UP, th).add(centre);
          clawAsk(c, o);
          o.q.premultiply(yawQ.setFromAxisAngle(UP, th));
          clawPalm(c, o.q, o.palm);
          return o;
        };
        const turnedHand = yawed(Math.PI / 4, newAsk());
        const backOn = clawAsk(c0, newAsk());
        for (let i = 0; i < 2; i++) {
          const s0 = t0 + i * (TURN_STEP + TURN_BACK);
          L.push({ t0: s0, t1: s0 + TURN_STEP, ask: (u, o) => yawed((Math.PI / 4) * smooth(0.15, 0.85, u), o) });
          L.push({ t0: s0 + TURN_STEP, t1: s0 + TURN_STEP + TURN_BACK, ask: (u, o) => askBetween(turnedHand, backOn, 0.012, u, o) });
        }
        t = turn.t1;
        const cutB = still(0.95, () => halfOpen(side, 1), (_, o) => faceAt(side, o), halfCut(side));
        const turned = () => {
          const h = halfOpen(side, 1);
          h.q.premultiply(new THREE.Quaternion().setFromAxisAngle(UP, Math.PI / 2));
          return h;
        };
        const gather = carry(1.4, turned, () => pose(CUP_HOME.clone().add(V(0, CUP.h + 0.055, 0)), turned().q.clone()), CUP_HOME.y + CUP.h + 0.075, (f, o) => o.copy(f.p).addScaledVector(LEFT, 0.012).addScaledVector(UP, 0.004), 0.035, 0.62, HALF_GRIP);
        return { cutA, turn, cutB, gather };
      };
      const plus = half(1);
      // Across to the other half (the hand from the cup to its face).
      move(0.75, faceAt(-1, V()));
      lapseAt.push({ t, speed: 1.3 });
      const minus = half(-1);
      orangeT = { fetch, cut1, halves: [plus, minus] };
    }
    lapseAt.push({ t, speed: 1 });
    keys.cup = t;
    const cupCarry = carry(2.0, () => pose(CUP_HOME.clone()), () => pose(CUP_DEST.clone()), TOP + 0.12, (f, o) => o.copy(f.p).add(V(-0.03, CUP.h + 0.001, -0.02)), 0.035, 0.62, CUP_GRIP);
    keys.tray = cupCarry.t1;
    // Back to where it waits on the board.
    move(0.9, restContact);
    lact(t, t + 60, (_, o) => o.copy(restContact));
    const end = keys.tray + 3;
    // The knife: ready by each cut till it starts, held off to the right and up a little, clear of the hand setting
    // the fruit for it, coming in over its start as the cut begins; back over its rest after the last.
    K.sort((a, b) => a.t0 - b.t0);
    const ready: KAct[] = [];
    let prev = -1;
    for (const k of K) {
      ready.push({ t0: prev, t1: k.t0, cut: k.cut, cuts: false, aside: KNIFE_ASIDE });
      prev = k.t1;
    }
    ready.push({ t0: prev, t1: end + 60, cut: KNIFE_REST, cuts: false });
    K.push(...ready);
    K.sort((a, b) => a.t0 - b.t0);
    const lapses: Film["lapses"] = [];
    let r = 0;
    let sp = 1;
    for (const m of lapseAt) {
      if (m.t > r) lapses.push({ r0: r, r1: m.t, speed: sp });
      r = Math.max(r, m.t);
      sp = m.speed;
    }
    lapses.push({ r0: r, r1: end, speed: sp });
    return { fruit, L, K, lapses, carries, end, berries: berriesT, orange: orangeT, keys };
  }

  /* -------------------------------------------------------------------------------------------------------- */
  /* Showing a moment.                                                                                         */
  /* -------------------------------------------------------------------------------------------------------- */
  let plan = buildPlan(fruitIn(LATEST));
  const routineFor = (p: Film) => new Routine(cook, { x: AT[0], z: AT[1], yaw: 0 }, [{ kind: "stand", duration: p.end + 60 }], false);
  let routine = routineFor(plan);
  const filmLen = () => plan.lapses.reduce((a, l) => a + (l.r1 - l.r0) / l.speed, 0);
  const routineAt = (f: number): number => {
    let left = f;
    for (const l of plan.lapses) {
      const d = (l.r1 - l.r0) / l.speed;
      if (left <= d) return l.r0 + left * l.speed;
      left -= d;
    }
    return plan.end;
  };
  const filmAtR = (r: number): number => {
    let f = 0;
    for (const l of plan.lapses) {
      if (r <= l.r1) return f + Math.max(0, r - l.r0) / l.speed;
      f += (l.r1 - l.r0) / l.speed;
    }
    return f;
  };

  let poseBuf: BodyPose | null = null;
  /** The knife hand's handle axis and blade-up as last asked for (for the probe). */
  const asked = { axis: V(), up: V() };
  const restHand: [V3, V3] = [V(), V()];
  const sumC = V();
  /** What the hand holds, and the board's top under it (in the held thing's frame, which is the body's moved to its
   *  centre): fingers that miss the thing close onto the board instead of through it. */
  let heldSdf: ((p: V3) => number) | null = null;
  let boardBelow = 0;
  const heldOrBoard = (p: V3) => Math.min(heldSdf ? heldSdf(p) : Infinity, p.y - boardBelow);
  /** The left hand's fingers as lines through their joints to their ends (a distal phalanx on along the last bone's
   *  own line), each with its thickness at the base. */
  const FINGER_R = { thumb: [0.0112, 0.028], index: [0.0093, 0.0213], middle: [0.0096, 0.022], ring: [0.009, 0.0217], pinky: [0.0079, 0.0198] } as const;
  const fingerLines = () => {
    const bones = (cook as unknown as { bones: Map<string, THREE.Object3D> }).bones;
    return (Object.keys(FINGER_R) as (keyof typeof FINGER_R)[]).map((n) => {
      const bs = ["_01_L", "_02_L", "_03_L"].map((k) => bones.get(n + k)!);
      const pts = bs.map((b) => b.getWorldPosition(V()));
      const axis = pts[2]!.clone().sub(pts[1]!).applyQuaternion(bs[1]!.getWorldQuaternion(new THREE.Quaternion()).invert()).normalize();
      pts.push(pts[2]!.clone().addScaledVector(axis.applyQuaternion(bs[2]!.getWorldQuaternion(new THREE.Quaternion())), FINGER_R[n][1]));
      return { name: n, r: FINGER_R[n][0], pts };
    });
  };
  const clawQ = new THREE.Quaternion();
  const askT = newAsk();
  const lead = newAsk();
  const kAt = V();
  const kAx = V();
  const kUp = V();
  const sAt = V();
  const sAx = V();
  const sUp = V();
  const pad = 0.16;
  const weight = (a: Span, r: number) => smooth(a.t0 - pad, a.t0 + pad, r) * (1 - smooth(a.t1 - pad, a.t1 + pad, r));
  const uOf = (a: Span, r: number) => clamp((r - a.t0) / (a.t1 - a.t0), 0, 1);
  /** The knife's s in a cut at fraction u: down through by 0.7, held, back up over the fruit by the end. */
  const cutS = (u: number) => smooth(0.15, 0.7, u) * (1 - smooth(0.8, 1, u));
  const LOOK = onBoard(0.03, 0.02);
  const gazeAt = V();
  /** Pose the cook for routine second r: the routine's stand, the knife and the claw by the acts. */
  function poseCook(r: number): void {
    routine.apply(Math.min(r, routine.duration));
    cook.group.updateMatrixWorld(true);
    cook.hand("L").getWorldPosition(restHand[0]);
    cook.hand("R").getWorldPosition(restHand[1]);
    const P = copyPose((poseBuf ??= newPose()), cook.current);
    // The left hand: the acts' asks, blended over their edges (the shape and the held thing the leading act's).
    sumC.set(0, 0, 0);
    let wl = 0;
    let wTop = 0;
    let close = 0;
    let reachW = 0;
    for (const a of plan.L) {
      if (r < a.t0 - pad || r > a.t1 + pad) continue;
      const w = weight(a, r);
      if (w <= 1e-4) continue;
      a.ask(uOf(a, r), askT);
      sumC.addScaledVector(askT.palm, w);
      if (wl === 0) clawQ.copy(askT.q);
      else clawQ.slerp(askT.q, w / (wl + w));
      close += askT.close * w;
      wl += w;
      if (w > wTop) {
        wTop = w;
        lead.grasp = askT.grasp;
        lead.centre.copy(askT.centre);
        lead.sdf = askT.sdf;
      }
    }
    P.itemOn = false;
    if (wl > 1e-4) {
      const palm = sumC.multiplyScalar(1 / wl);
      clawAt(cook, P, Math.min(1, wl), palm, clawQ, restHand[0], lead.grasp ? "grasp" : "claw", close / wl);
      if (lead.grasp && lead.sdf) {
        P.itemOn = true;
        cook.toBody(lead.centre, P.itemPos);
        P.itemQuat.identity();
        heldSdf = lead.sdf;
        boardBelow = BOARD_Y - lead.centre.y;
        cook.itemSdf = heldOrBoard;
      }
      leanFor(cook, P, 0, palm, 1);
      reachW = 1;
    }
    // The knife.
    sAt.set(0, 0, 0);
    sAx.set(0, 0, 0);
    sUp.set(0, 0, 0);
    let wk = 0;
    for (const a of plan.K) {
      if (r < a.t0 - pad || r > a.t1 + pad) continue;
      const w = weight(a, r);
      if (w <= 1e-4) continue;
      knifeAt(a.cut, a.cuts ? cutS(uOf(a, r)) : 0, kAt, kAx, kUp);
      if (a.aside) kAt.add(a.aside);
      sAt.addScaledVector(kAt, w);
      sAx.addScaledVector(kAx, w);
      sUp.addScaledVector(kUp, w);
      wk += w;
    }
    if (wk > 1e-4) {
      sAt.multiplyScalar(1 / wk);
      sAx.normalize();
      sUp.addScaledVector(sAx, -sUp.dot(sAx)).normalize();
      asked.axis.copy(sAx);
      asked.up.copy(sUp);
      hold(cook, P, 1, Math.min(1, wk), "tool", sAt, sAx, sUp, 0.012, 1, restHand[1]);
    }
    // The eyes on the board, or on the left hand when it is off at the case or the tray.
    if (wl > 1e-4) gazeAt.lerpVectors(LOOK, sumC, smooth(0.25, 0.45, Math.hypot(sumC.x - LOOK.x, sumC.z - LOOK.z)));
    else gazeAt.copy(LOOK);
    P.gaze.lerp(cook.toBody(gazeAt, V()), 0.7 * reachW);
    cook.clock(r + 1e-4);
    cook.pose(P);
    cook.group.updateMatrixWorld(true);
  }
  /** The left hand's frame at each carry's grab and let-go (posed there once the cook is in). */
  const handCache = new Map<number, THREE.Matrix4>();
  const handAt = (r: number): THREE.Matrix4 | null => {
    const key = Math.round(r * 1000);
    return handCache.get(key) ?? null;
  };
  function cacheHands(): void {
    handCache.clear();
    if (!cookReady) return;
    for (const c of plan.carries)
      for (const r of [c.grab, c.rel]) {
        poseCook(r);
        handCache.set(Math.round(r * 1000), cook.hand("L").matrixWorld.clone());
      }
  }
  const tmpP = pose(V(), new THREE.Quaternion());
  const tmpP2 = pose(V(), new THREE.Quaternion());
  const tmpM = new THREE.Matrix4();
  const tmpM2 = new THREE.Matrix4();
  /** Where a carry has its thing at routine second r (the cook posed at r): `before` till the grab, settling into
   *  the hand over it; in the hand; then, over the let-go, settling onto `after` and kept there, or (`after` null:
   *  it drops from the hand) kept in the hand till the let-go. */
  function carried(c: Carry, before: Pose, after: Pose | null, r: number, out: Pose): Pose {
    const g = handAt(c.grab);
    if (!g || r <= c.grab) return lerpPose(before, before, 0, out);
    if (r >= c.rel && after) return lerpPose(after, after, 0, out);
    // Its frame in the hand, as taken.
    const off = tmpM.copy(g).invert().multiply(matOf(c.from, tmpM2));
    const inHand = poseM(tmpM2.multiplyMatrices(cook.hand("L").matrixWorld, off), tmpP2);
    const dur = (c.rel - c.grab) / (LET_GO[1] - GRAB[0]);
    if (r < (c.grab + c.rel) / 2 || !after) return lerpPose(before, inHand, smooth(c.grab, c.grab + (GRAB[1] - GRAB[0]) * dur, r), out);
    return lerpPose(inHand, after, smooth(c.rel - (LET_GO[1] - LET_GO[0]) * dur, c.rel, r), out);
  }
  /** A carry's thing as it was let go: the hand's frame then, with the thing's frame in it as taken. */
  function letGo(c: Carry, out: Pose): Pose | null {
    const g = handAt(c.grab);
    const l = handAt(c.rel);
    if (!g || !l) return null;
    const off = tmpM.copy(g).invert().multiply(matOf(c.from, tmpM2));
    return poseM(tmpM2.multiplyMatrices(l, off), out);
  }
  /** A piece let go over the cup, falling into its slot: from as let go (`from`) to `slot` (world). */
  const fallTo = (from: Pose, slot: Pose, r: number, t0: number, out: Pose): Pose => {
    const dy = Math.max(0.01, from.p.y - slot.p.y);
    const dur = clamp(Math.sqrt((2 * dy) / 9.8), 0.08, 0.25);
    const f = clamp((r - t0) / dur, 0, 1);
    out.p.set(lerp(from.p.x, slot.p.x, f), lerp(from.p.y, slot.p.y, f * f), lerp(from.p.z, slot.p.z, f));
    out.q.slerpQuaternions(from.q, slot.q, f);
    return out;
  };
  const setObj = (o: THREE.Object3D, p: Pose) => {
    o.position.copy(p.p);
    o.quaternion.copy(p.q);
  };
  const cupPose = pose(V(), new THREE.Quaternion());
  const CUP_AT_HOME = pose(CUP_HOME.clone());
  const CUP_AT_DEST = pose(CUP_DEST.clone());
  const P1 = pose(V(), new THREE.Quaternion());
  const P2 = pose(V(), new THREE.Quaternion());
  const P3 = pose(V(), new THREE.Quaternion());
  const P4 = pose(V(), new THREE.Quaternion());
  const P5 = pose(V(), new THREE.Quaternion());
  /** The pint baskets (found once the scene is built), shown in strawberry months. */
  let pints: THREE.Object3D[] | null = null;
  const splitOff = (s: number, side: number, out: Pose) => {
    out.p.set(side * 0.0008 * s, 0, 0);
    out.q.identity();
    return out;
  };
  let shown = { r: -1, phase: "", inCup: 0, fetching: -1 };
  const tmpQ = new THREE.Quaternion();

  function show(r: number): void {
    const p = plan;
    poseCook(r);
    // The knife always in the right hand.
    if (knife.parent !== cook.hand("R")) cook.hand("R").add(knife);
    knife.position.set(0, 0, 0);
    knife.quaternion.identity();
    const straw = p.fruit === "straw";
    // The cases and the trays' fruit by the month's fruit.
    flat.visible = straw;
    wholeInst.visible = capInst.visible = straw;
    for (const im of halfInst) im.visible = straw;
    for (const im of octInst) im.visible = !straw;
    carton.visible = orangeInst.visible = !straw;
    for (const b of berries) b.cap.visible = b.halves[0].visible = b.halves[1].visible = straw;
    for (const o of octs) o.visible = !straw;
    if (!pints) {
      pints = [];
      scene.traverse((o) => {
        if (o.name === "pint-basket") pints!.push(o);
      });
    }
    for (const o of pints) o.visible = straw;
    // The cup: on the board till the carry, on the tray after.
    carried(p.carries[p.carries.length - 1]!, CUP_AT_HOME, CUP_AT_DEST, r, cupPose);
    setObj(cup, cupPose);
    let inCup = 0;
    // The berry (or the orange, 0) on its way from the case to the board, for the probe.
    let fetching = -1;
    if (straw) {
      for (let k = 0; k < 8; k++) {
        const b = berries[k]!;
        const T = p.berries[k]!;
        const cF = p.carries[k * 2]!;
        const cG = p.carries[k * 2 + 1]!;
        // The berry's frame.
        const hp = hullPose(k);
        const hh = hullHeld(k);
        const vp = halvePose(k);
        let frame: Pose;
        if (r < T.fetch.t1) {
          frame = carried(cF, inBasketPose(MY_BASKET, takenSlot(k)), hp, r, P1);
          if (r >= T.fetch.t0) fetching = k;
        } else if (r < T.turn.t0) {
          // Set down resting tip down; the claw lifts the tip level before the knife comes down.
          frame = lerpPose(hp, hh, smooth(0.0, 0.13, uOf(T.hull, r)), P1);
        } else if (r < T.turn.t1) {
          frame = lerpPose(hh, vp, smooth(0.15, 0.85, uOf(T.turn, r)), P1);
          frame.p.y += 0.004 * Math.sin(Math.PI * smooth(0.15, 0.85, uOf(T.turn, r)));
        } else frame = carried(cG, vp, null, r, P1);
        // The cap: with the berry till the hull is through, then over onto its calyx.
        const hullThrough = T.hull.t0 + 0.7 * (T.hull.t1 - T.hull.t0);
        if (r < hullThrough) setObj(b.cap, frame);
        else {
          const f = smooth(0, 1, (r - hullThrough) / 0.32);
          lerpPose(hh, capRest(k), f, P2);
          P2.p.y += 0.006 * Math.sin(Math.PI * f);
          setObj(b.cap, P2);
        }
        // The halves: together till halved, a hair apart after; let go over the cup, they fall to their slots.
        const halved = T.halve.t0 + 0.7 * (T.halve.t1 - T.halve.t0);
        const sep = r >= halved ? smooth(halved, halved + 0.1, r) : 0;
        for (const side of [0, 1] as const) {
          const h = b.halves[side];
          const local = splitOff(sep, side ? -1 : 1, P3);
          if (r < cG.rel) setObj(h, compose(frame, local, P2));
          else {
            const slot = compose(cupPose, berrySlots[k * 2 + side]!, P2);
            const lg = letGo(cG, tmpP);
            if (!lg) setObj(h, slot);
            else {
              setObj(h, fallTo(compose(lg, local, P4), slot, r, cG.rel, P5));
            }
            if (r >= cG.rel + 0.1) inCup++;
          }
        }
      }
      inCup /= 2;
    } else if (p.orange) {
      const O = p.orange;
      const cF = p.carries[0]!;
      const whole = carried(cF, orangeInCarton, orangeOnBoard, r, P1);
      if (r >= O.fetch.t0 && r < O.fetch.t1) fetching = 0;
      const through1 = O.cut1.t0 + 0.7 * (O.cut1.t1 - O.cut1.t0);
      for (const [i, o] of OCTS.entries()) {
        const side = o[1] > 0 ? 1 : -1;
        const H = O.halves[side > 0 ? 0 : 1];
        const cG = p.carries[side > 0 ? 1 : 2]!;
        let frame: Pose;
        if (r < through1) frame = whole;
        else {
          // The - half falls open as the cut goes through; the + half when the fingers let it go.
          const t0 = side > 0 ? O.cut1.t1 - 0.05 : through1;
          const f = smooth(0, 1, (r - t0) / 0.5);
          frame = halfOpen(side, f);
          if (r >= H.turn.t0) frame.q.premultiply(tmpQ.setFromAxisAngle(UP, halfAngle(H.turn, r)));
          if (r > cG.grab) frame = carried(cG, frame, null, r, P1);
        }
        // Each cut parts its pieces a hair: the quarters along local x, then along local z.
        const throughA = H.cutA.t0 + 0.7 * (H.cutA.t1 - H.cutA.t0);
        const throughB = H.cutB.t0 + 0.7 * (H.cutB.t1 - H.cutB.t0);
        const ga = r >= throughA ? smooth(throughA, throughA + 0.1, r) : 0;
        const gb = r >= throughB ? smooth(throughB, throughB + 0.1, r) : 0;
        P3.p.set(o[0] * 0.0008 * ga, 0, o[2] * 0.0008 * gb);
        P3.q.identity();
        const m = octs[i]!;
        if (r < cG.rel) setObj(m, compose(frame, P3, P2));
        else {
          const slot = compose(cupPose, orangeSlots[ORANGE_ORDER.indexOf(o)]!, P2);
          const lg = letGo(cG, tmpP);
          if (!lg) setObj(m, slot);
          else setObj(m, fallTo(compose(lg, P3, P4), slot, r, cG.rel, P5));
          if (r >= cG.rel + 0.1) inCup += 1 / 8;
        }
      }
    }
    shown = { r, phase: phaseAt(r), inCup, fetching };
  }

  /* -------------------------------------------------------------------------------------------------------- */
  /* Numbers, words, tags.                                                                                     */
  /* -------------------------------------------------------------------------------------------------------- */
  let now = LATEST;
  let vs: Fruit = "straw";
  const money = (v: number) => `$${v.toFixed(2)}`;
  const dollars = (v: number) => `$${Math.round(v).toLocaleString("en-US")}`;
  const NAME: Record<Fruit, string> = { straw: "Strawberries", orange: "Navel oranges" };
  const UNIT: Record<Fruit, string> = { straw: "a pint", orange: "a pound" };
  const usualWords = (f: Fruit, i: number) => {
    const pc = (against(f, i) - 1) * 100;
    const their = "their usual";
    if (Math.abs(pc) < 0.5) return `about ${their}`;
    return `${Math.abs(pc).toFixed(0)}% ${pc < 0 ? "under" : "over"} ${their}`;
  };
  /** What the HUD says the cook is doing. */
  const ORD = ["1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th"] as const;
  const PHASE = {
    berry: (n: number) => `Eight large strawberries to a cup: hulling and halving the ${ORD[n - 1]}`,
    berryCup: `A cup: 8 strawberries, ${(FRUIT.straw.cupLb / FRUIT.straw.yield).toFixed(2)} lb as bought, hulled and halved`,
    halves: "One large navel orange to a cup: in half across",
    quarters: "Each half in quarters, into the cup",
    orangeCup: `A cup: one navel orange, ${(FRUIT.orange.cupLb / FRUIT.orange.yield).toFixed(2)} lb as bought, a third of it peel`,
    tray: "The cup onto the tray, with the day's others",
  };
  function phaseAt(r: number): string {
    const p = plan;
    if (r >= p.keys.tray!) return PHASE.tray;
    if (p.fruit === "straw") {
      if (r >= p.keys.cup!) return PHASE.berryCup;
      const k = p.berries.findIndex((b) => r < b.gather.t1);
      return PHASE.berry(k < 0 ? 8 : k + 1);
    }
    if (r >= p.keys.cup!) return PHASE.orangeCup;
    return r < p.orange!.cut1.t1 ? PHASE.halves : PHASE.quarters;
  }
  const q = <T extends Element = HTMLElement>(s: string) => root.querySelector<T>(s);
  const hudClock = q("[data-is-hud-month]");
  const hudDoing = q("[data-is-hud-doing]");
  const tagCase = q("[data-is-tag='case']");
  const tagCup = q("[data-is-tag='cup']");
  const statusEl = q("[data-is-status]");
  const nowIn = q<HTMLInputElement>("[data-is-now]");
  const nowOut = q("[data-is-now-val]");
  const vsBtns = Array.from(root.querySelectorAll<HTMLButtonElement>("[data-is-vs]"));
  const playBtn = q<HTMLButtonElement>("[data-is-play]");
  const ratioEl = q("[data-is-ratio]");
  const cupsEl = q("[data-is-cups]");
  const set = (k: string, v: string) => {
    const el = q(`[data-is-${k}]`);
    if (el && el.textContent !== v) el.textContent = v;
  };
  const monthsRun = (from: number, to: number, f: Fruit) => {
    const runs: [number, number][] = [];
    for (let i = from; i <= to; i++) {
      if (fruitIn(i) !== f) continue;
      const last = runs[runs.length - 1];
      if (last && last[1] === i - 1) last[1] = i;
      else runs.push([i, i]);
    }
    const nm = (i: number) => monthName(i).split(" ")[0]!;
    const yr = (i: number) => monthName(i).split(" ")[1]!;
    return runs.map(([a, b]) => (a === b ? monthName(a) : yr(a) === yr(b) ? `${nm(a)} to ${monthName(b)}` : `${monthName(a)} to ${monthName(b)}`)).join(" and ");
  };
  function renderNumbers(): void {
    const f = fruitIn(now);
    const other: Fruit = f === "straw" ? "orange" : "straw";
    const y = yearTo(now);
    const cups = (CUPS_A_DAY * DAYS_A_YEAR).toLocaleString("en-US");
    set("fruit", f === "straw" ? "Strawberries" : "Navel oranges");
    set("fruit-s", `${usualWords(f, now)}; ${NAME[other].toLowerCase()} ${usualWords(other, now).replace("their", "theirs").replace("usual", "").trim()}`);
    set("cup", money(cupCost(f, now)));
    set("cup-s", f === "straw" ? `8 large berries, ${(FRUIT.straw.cupLb / FRUIT.straw.yield).toFixed(2)} lb as bought; a cup of oranges ${money(cupCost("orange", now))}` : `1 large navel, ${(FRUIT.orange.cupLb / FRUIT.orange.yield).toFixed(2)} lb as bought; a cup of strawberries ${money(cupCost("straw", now))}`);
    set("year", dollars(y.cost.season));
    const diff = y.cost[vs] - y.cost.season;
    set("year-s", vs === "straw" ? `${cups} cups in the year to ${monthName(now)}: ${dollars(diff)} less than strawberries all year` : `${cups} cups in the year to ${monthName(now)}: ${dollars(-diff)} more than oranges all year`);
    set("months", `${y.months.straw} of 12`);
    set("months-s", y.months.straw ? `strawberries ${monthsRun(y.from, y.to, "straw")}; oranges the rest` : "oranges all year");
    if (nowOut) nowOut.textContent = monthName(now);
    if (nowIn) nowIn.setAttribute("aria-valuetext", `${monthName(now)}: ${NAME[f].toLowerCase()}`);
    for (const b of vsBtns) b.setAttribute("aria-pressed", String(b.dataset.isVs === vs));
    if (statusEl) {
      const prev = now > FIRST_NOW ? fruitIn(now - 1) : null;
      const aF = against(f, now);
      const aO = against(other, now);
      const lead = `In ${monthName(now)} strawberries cost ${money(priceAt("straw", now))} a pint, ${usualWords("straw", now).replace("their usual", "the past year's average")}, and navel oranges ${money(priceAt("orange", now))} a pound, ${usualWords("orange", now).replace("their usual", "theirs")}`;
      const why =
        prev === null
          ? `, so the cup starts with ${NAME[f].toLowerCase()}, the cheaper for itself`
          : prev !== f
            ? `: ${NAME[f].toLowerCase()} are now ${Math.round((aO - aF) * 100)} points cheaper for themselves than ${NAME[other].toLowerCase()}, so the cup changes to ${NAME[f].toLowerCase()}`
            : aO < aF
              ? `: ${NAME[other].toLowerCase()} are a little cheaper for themselves, but by under ${Math.round(MARGIN * 100)} points, so the cup stays ${NAME[f].toLowerCase()}`
              : `, so the cup stays ${NAME[f].toLowerCase()}`;
      const cost = ` A cup costs ${money(cupCost(f, now))}, against ${money(cupCost(other, now))} of ${NAME[other].toLowerCase()}.`;
      const yr = ` Over the year to ${monthName(now)} the cup was strawberries for ${y.months.straw} months and oranges for ${y.months.orange}; its ${cups} cups cost ${dollars(y.cost.season)}, ${vs === "straw" ? `${dollars(diff)} less than strawberries all year` : `${dollars(-diff)} more than oranges all year`}.`;
      statusEl.textContent = lead + why + "." + cost + yr;
      statusEl.dataset.state = "ok";
    }
    drawRatio();
    drawCups();
  }
  /** The two charts at the width they are shown at, redrawn as that changes. */
  let ratioW = 0;
  let cupsW = 0;
  const COL: Record<Fruit, string> = { straw: "#f87171", orange: "#fb923c" };
  const xAxis = (W: number, sx: (i: number) => number, B: number) => {
    let s = "";
    for (let y = 2020; y <= 2026; y++) {
      const i = (y - 2019) * 12;
      s += `<text x="${sx(i).toFixed(1)}" y="${B + 16}" text-anchor="${y === 2020 ? "start" : "middle"}" class="tc-ax">${W < 480 && y % 2 ? "" : y}</text>`;
    }
    return s;
  };
  /** A series' line, solid where BLS priced both ends, dashed across months it did not. */
  const line = (f: Fruit, sx: (i: number) => number, sy: (v: number) => number, val: (i: number) => number, wdt: number) => {
    let solid = "";
    let dash = "";
    for (let i = FIRST_NOW; i < LATEST; i++) {
      const seg = `M${sx(i).toFixed(1)},${sy(val(i)).toFixed(1)}L${sx(i + 1).toFixed(1)},${sy(val(i + 1)).toFixed(1)}`;
      if (reported(f, i) && reported(f, i + 1)) solid += seg;
      else dash += seg;
    }
    return `<path d="${solid}" fill="none" stroke="${COL[f]}" stroke-width="${wdt}"/><path d="${dash}" fill="none" stroke="${COL[f]}" stroke-width="${wdt}" stroke-dasharray="3 3" opacity="0.8"/>`;
  };
  function drawRatio(): void {
    if (!ratioEl) return;
    const W = Math.round(clamp(ratioEl.clientWidth || 640, 300, 760));
    ratioW = W;
    const H = 220;
    const L = 46;
    const R = W - 8;
    const Tp = 10;
    const B = H - 40;
    const lo = 0.7;
    const hi = 1.4;
    const sx = (i: number) => L + ((R - L) * (i - FIRST_NOW)) / (LATEST - FIRST_NOW);
    const sy = (v: number) => B - ((B - Tp) * (v - lo)) / (hi - lo);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">`;
    // The season under the lines: which fruit the cup had each month.
    for (let i = FIRST_NOW; i <= LATEST; i++) {
      const x0 = i === FIRST_NOW ? sx(i) : (sx(i - 1) + sx(i)) / 2;
      const x1 = i === LATEST ? sx(i) : (sx(i) + sx(i + 1)) / 2;
      svg += `<rect x="${x0.toFixed(1)}" y="${B + 22}" width="${(x1 - x0 + 0.4).toFixed(1)}" height="8" fill="${COL[fruitIn(i)]}" opacity="0.85"/>`;
    }
    for (const v of [0.8, 1, 1.2, 1.4]) {
      svg += `<line x1="${L}" x2="${R}" y1="${sy(v).toFixed(1)}" y2="${sy(v).toFixed(1)}" class="${v === 1 ? "tc-q" : "tc-grid"}"/>`;
      svg += `<text x="${L - 5}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" class="tc-ax">${v === 1 ? "usual" : `${v > 1 ? "+" : "−"}${Math.round(Math.abs(v - 1) * 100)}%`}</text>`;
    }
    svg += xAxis(W, sx, B);
    for (const f of ["orange", "straw"] as const) svg += line(f, sx, sy, (i) => against(f, i), 2);
    svg += `<line x1="${sx(now).toFixed(1)}" x2="${sx(now).toFixed(1)}" y1="${Tp}" y2="${B + 30}" stroke="rgba(255,255,255,0.55)" stroke-width="1"/>`;
    for (const f of ["orange", "straw"] as const) svg += `<circle cx="${sx(now).toFixed(1)}" cy="${sy(against(f, now)).toFixed(1)}" r="4" fill="${COL[f]}" stroke="#0b0b0c" stroke-width="1.5"/>`;
    svg += `</svg>`;
    ratioEl.innerHTML = svg;
  }
  function drawCups(): void {
    if (!cupsEl) return;
    const W = Math.round(clamp(cupsEl.clientWidth || 640, 300, 760));
    cupsW = W;
    const H = 200;
    const L = 40;
    const R = W - 8;
    const Tp = 10;
    const B = H - 26;
    const lo = 0.6;
    const hi = 1.8;
    const sx = (i: number) => L + ((R - L) * (i - FIRST_NOW)) / (LATEST - FIRST_NOW);
    const sy = (v: number) => B - ((B - Tp) * (v - lo)) / (hi - lo);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">`;
    for (const v of [0.6, 0.9, 1.2, 1.5, 1.8]) {
      svg += `<line x1="${L}" x2="${R}" y1="${sy(v).toFixed(1)}" y2="${sy(v).toFixed(1)}" class="tc-grid"/>`;
      svg += `<text x="${L - 5}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" class="tc-ax">$${v.toFixed(2)}</text>`;
    }
    svg += xAxis(W, sx, B);
    for (const f of ["orange", "straw"] as const) svg += line(f, sx, sy, (i) => cupCost(f, i), 1.4);
    // The season's cup: whichever fruit it had, as a broad pale line over the two.
    let d = "";
    for (let i = FIRST_NOW; i <= LATEST; i++) d += `${i === FIRST_NOW ? "M" : "L"}${sx(i).toFixed(1)},${sy(planCup("season", i)).toFixed(1)}`;
    svg += `<path d="${d}" fill="none" stroke="rgba(255,255,255,0.9)" stroke-width="2.6" stroke-linejoin="round"/>`;
    svg += `<line x1="${sx(now).toFixed(1)}" x2="${sx(now).toFixed(1)}" y1="${Tp}" y2="${B}" stroke="rgba(255,255,255,0.55)" stroke-width="1"/>`;
    svg += `<circle cx="${sx(now).toFixed(1)}" cy="${sy(planCup("season", now)).toFixed(1)}" r="4.5" fill="#fff" stroke="#0b0b0c" stroke-width="1.5"/>`;
    svg += `</svg>`;
    cupsEl.innerHTML = svg;
  }
  for (const el of [ratioEl, cupsEl])
    if (el)
      new ResizeObserver(() => {
        const W = Math.round(clamp(el.clientWidth || 640, 300, 760));
        if (Math.abs(W - (el === ratioEl ? ratioW : cupsW)) > 2) (el === ratioEl ? drawRatio : drawCups)();
      }).observe(el);

  // The tags over the case and the cup, each on a stem down to what it labels, kept inside the stage and clear of
  // each other.
  const tagAt = V();
  const tagSize = new Map<HTMLElement, { w: number; h: number }>();
  const STEM = 18;
  /** Where a tag goes this frame: its anchor (px, py), its middle x, its stem, its size; null when hidden. */
  type TagLay = { px: number; py: number; x: number; stem: number; w: number; h: number };
  const tagLay = new Map<HTMLElement, TagLay | null>();
  const layTag = (el: HTMLElement | null, at: V3, parts: [string, string, string] | null) => {
    if (!el) return;
    let on = parts !== null;
    if (on) {
      tagAt.copy(at).project(camera);
      on = tagAt.z < 1 && Math.abs(tagAt.x) < 0.97 && Math.abs(tagAt.y) < 0.97;
    }
    if (el.hidden === on) el.hidden = !on;
    tagLay.set(el, null);
    if (!on || parts === null) return;
    const key = parts.join("|");
    if (el.dataset.last !== key || !tagSize.has(el)) {
      el.dataset.last = key;
      const [i, b, em] = [el.querySelector("i"), el.querySelector("b"), el.querySelector("em")];
      if (i) i.textContent = parts[0];
      if (b) b.textContent = parts[1];
      if (em) em.textContent = parts[2];
      tagSize.set(el, { w: el.offsetWidth, h: el.offsetHeight });
    }
    const W = stageEl.clientWidth;
    const H = stageEl.clientHeight;
    const sz = tagSize.get(el)!;
    const px = ((tagAt.x + 1) / 2) * W;
    const py = ((1 - tagAt.y) / 2) * H;
    tagLay.set(el, { px, py, x: clamp(px, sz.w / 2 + 4, W - sz.w / 2 - 4), stem: STEM, w: sz.w, h: sz.h });
  };
  /** Two tags that would overlap: slid apart sideways if that is the shorter way and each stem still meets its box,
   *  or else the one labelling the farther thing raised on a longer stem over the other. */
  const separateTags = (ea: HTMLElement | null, eb: HTMLElement | null) => {
    const a = ea && tagLay.get(ea);
    const b = eb && tagLay.get(eb);
    if (!a || !b) return;
    const GAP = 4;
    const ox = Math.min(a.x + a.w / 2, b.x + b.w / 2) - Math.max(a.x - a.w / 2, b.x - b.w / 2) + GAP;
    const oy = Math.min(a.py - a.stem, b.py - b.stem) - Math.max(a.py - a.stem - a.h, b.py - b.stem - b.h) + GAP;
    if (ox <= 0 || oy <= 0) return;
    const W = stageEl.clientWidth;
    const [l, r] = a.x <= b.x ? [a, b] : [b, a];
    const lx = clamp(l.x - ox / 2, l.w / 2 + 4, W - l.w / 2 - 4);
    const rx = clamp(r.x + ox - (l.x - lx), r.w / 2 + 4, W - r.w / 2 - 4);
    const attached = (t: TagLay, x: number) => Math.abs(t.px - x) < t.w / 2 - 6;
    if (ox < oy && rx - lx >= (l.w + r.w) / 2 + GAP - 0.5 && attached(l, lx) && attached(r, rx)) {
      l.x = lx;
      r.x = rx;
    } else (a.py <= b.py ? a : b).stem += oy;
  };
  const showTag = (el: HTMLElement | null) => {
    const t = el && tagLay.get(el);
    if (!el || !t) return;
    const tf = `translate(${t.x.toFixed(1)}px, ${(t.py - t.stem).toFixed(1)}px)`;
    if (el.dataset.tf !== tf) {
      el.dataset.tf = tf;
      el.style.transform = tf;
    }
    const sx = `${Math.round(t.px - t.x)}px`;
    if (el.dataset.sx !== sx) {
      el.dataset.sx = sx;
      el.style.setProperty("--sx", sx);
    }
    const stem = `${Math.round(t.stem)}px`;
    if (el.dataset.stem !== stem) {
      el.dataset.stem = stem;
      el.style.setProperty("--stem", stem);
    }
  };
  // Over the case's far end, clear of the cup's tag on a narrow stage.
  const caseTagAt = () => (plan.fruit === "straw" ? V(FLAT_AT.x + 0.11, TOP + FLAT.H + 0.05, FLAT_AT.z) : V(CARTON_AT.x + 0.11, TOP + CARTON.H + 0.04, CARTON_AT.z));
  const cupTagAt = V();
  function showHud(): void {
    const f = plan.fruit;
    const m = `${monthName(now)}: ${f === "straw" ? "strawberries" : "navel oranges"}`;
    if (hudClock && hudClock.textContent !== m) hudClock.textContent = m;
    if (hudDoing && hudDoing.textContent !== shown.phase) hudDoing.textContent = shown.phase;
    if (tagCase && tagCase.dataset.fruit !== f) {
      tagCase.dataset.fruit = f;
      tagCase.style.setProperty("--c", COL[f]);
    }
    layTag(tagCase, caseTagAt(), [NAME[f], `${money(priceAt(f, now))} ${UNIT[f]}`, usualWords(f, now)]);
    cupTagAt.copy(cup.position);
    cupTagAt.y += CUP.h + 0.03;
    const c = cupCost(f, now);
    const done = shown.inCup >= (f === "straw" ? 8 : 1) - 1e-6;
    const sofar = f === "straw" ? (c * shown.inCup) / 8 : c * shown.inCup;
    layTag(tagCup, cupTagAt, ["The cup", money(sofar), done ? "a cup of fruit" : f === "straw" ? `${Math.round(shown.inCup)} of 8 berries` : `${Math.round(shown.inCup * 2)} of 2 halves`]);
    separateTags(tagCase, tagCup);
    showTag(tagCase);
    showTag(tagCup);
  }

  /* -------------------------------------------------------------------------------------------------------- */
  /* The camera: from the front, raised a little to the left, the cook, the board, the case and the tray in.     */
  /* -------------------------------------------------------------------------------------------------------- */
  const camera = new THREE.PerspectiveCamera(30, 16 / 9, 0.05, 60);
  const TARGET = V(0.2, 1.05, -0.2);
  const view = V();
  let dist = 2;
  let offX = 0;
  let offY = 0;
  const controls = createScrollSafeOrbit(camera, canvas, [TARGET.x, TARGET.y, TARGET.z], { minDistance: 0.6, maxDistance: 8, maxPolarAngle: Math.PI * 0.47 });
  let userMoved = false;
  controls.addEventListener("start", () => {
    userMoved = true;
  });
  const hudEl = stageEl.querySelector<HTMLElement>(".is-hud");
  /** The HUD's bottom (px from the stage's top) with the widest month and the longest words it shows. */
  const hudRoom = (): number => {
    if (!hudEl || !hudClock || !hudDoing) return 0;
    const was = [hudClock.textContent, hudDoing.textContent];
    let most = 0;
    for (const d of [PHASE.berry(8), PHASE.berryCup, PHASE.halves, PHASE.quarters, PHASE.orangeCup, PHASE.tray]) {
      hudClock.textContent = "September 2025: navel oranges";
      hudDoing.textContent = d;
      most = Math.max(most, hudEl.offsetTop + hudEl.offsetHeight);
    }
    hudClock.textContent = was[0];
    hudDoing.textContent = was[1];
    return most;
  };
  const ndc = V();
  let stageW = 1;
  let stageH = 1;
  const frame = () => {
    stageW = Math.max(1, stageEl.clientWidth);
    stageH = Math.max(1, stageEl.clientHeight);
    const wide = stageW >= 1.3 * stageH;
    view.set(0.3, wide ? 0.5 : 0.62, 1).normalize();
    const keep = [V(AT[0], 1.82, AT[1]), V(BOARD_X0, TOP, BOARD_Z1 + 0.02), V(TRAY.x + TRAY.w / 2, TOP, TRAY.z + TRAY.d / 2), V(CARTON_AT.x + CARTON.L / 2, TOP + CARTON.H + 0.1, CARTON_AT.z - CARTON.D / 2), V(BOARD_X0 - 0.05, TOP, -0.38)];
    camera.aspect = Math.max(0.2, stageW / stageH);
    camera.clearViewOffset();
    camera.updateProjectionMatrix();
    const top = Math.min(0.9, 1 - (2 * (hudRoom() + 10)) / stageH);
    const bot = -0.94;
    let lo = 0;
    let hi = 0;
    let left = 0;
    let right = 0;
    for (dist = 1; dist < 12; dist += 0.02) {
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
      if (right - left < 1.88 && hi - lo < top - bot) break;
    }
    offY = (top + bot) / 2 - (hi + lo) / 2;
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
    const f = fruitIn(now);
    if (f === plan.fruit) return;
    plan = buildPlan(f);
    routine = routineFor(plan);
    cacheHands();
    ft = 0;
    void gate.refresh(scene);
  };
  if (nowIn) {
    nowIn.min = String(FIRST_FULL);
    nowIn.max = String(LATEST);
    nowIn.value = String(now);
    nowIn.addEventListener("input", () => {
      now = clamp(Math.round(Number(nowIn.value)), FIRST_FULL, LATEST);
      renderNumbers();
      replan();
    });
  }
  for (const b of vsBtns)
    b.addEventListener("click", () => {
      const v = b.dataset.isVs;
      if (v === "straw" || v === "orange") vs = v;
      renderNumbers();
    });
  const renderPlay = () => {
    if (playBtn) playBtn.textContent = playing ? "Pause" : "Play";
  };
  playBtn?.addEventListener("click", () => {
    playing = !playing;
    renderPlay();
  });
  q<HTMLButtonElement>("[data-is-restart]")?.addEventListener("click", () => {
    ft = 0;
    playing = true;
    renderPlay();
  });
  renderNumbers();
  renderPlay();

  let inView = false;
  observeInView(stageEl, (v) => {
    inView = v;
  });
  let last = performance.now();
  const fitClip = clipFitter(camera, scene, 0.05);
  /** The loop's cut: playing, the film dips through black over its last and first LOOP_FADE seconds, so the cup and
   *  the fruit are not seen to jump back to the start. */
  const LOOP_FADE = 0.4;
  const fadeEl = q("[data-is-fade]");
  let fadeShown = -1;
  function animate(nowMs: number): void {
    requestAnimationFrame(animate);
    const dt = Math.max(0, Math.min(0.05, (nowMs - last) / 1000));
    last = nowMs;
    if (!inView || document.hidden || !gate.ready() || !cookReady) return;
    if (playing && !held) {
      ft += dt;
      if (ft >= filmLen()) ft = 0;
    }
    const r = routineAt(ft);
    show(r);
    const fade = playing && !held ? clamp(1 - Math.min(ft, filmLen() - ft) / LOOP_FADE, 0, 1) : 0;
    if (fadeEl && Math.abs(fade - fadeShown) > 1e-3) {
      fadeShown = fade;
      fadeEl.style.opacity = fade.toFixed(3);
    }
    if (!userMoved) placeCamera();
    controls.update();
    fitClip();
    renderer.render(scene, camera);
    showHud();
  }
  requestAnimationFrame(animate);
  void gate.refresh(scene);

  // A hook for checking the page by script.
  Object.assign(stageEl, {
    inseason: {
      info: () => ({
        mountMs: Math.round(mountMs),
        running: inView && !document.hidden && gate.ready() && cookReady,
        playing,
        ft: +ft.toFixed(2),
        length: +filmLen().toFixed(1),
        r: +shown.r.toFixed(2),
        fruit: plan.fruit,
        now,
        vs,
        phase: shown.phase,
        inCup: shown.inCup,
        packMisses,
        keys: plan.keys,
        hud: hudEl?.textContent ?? "",
        status: statusEl?.textContent ?? "",
        cam: { dist: +dist.toFixed(2), at: camera.position.toArray().map((v) => +v.toFixed(2)) },
      }),
      /** Poses for checking motion: the hands, the knife's tip, the cup, each working piece. */
      probe: () => {
        const r3 = (v: V3) => v.toArray().map((x) => +x.toFixed(4));
        knife.updateWorldMatrix(true, false);
        const tip = V(0, KN.tipY, KN.tipZ).applyMatrix4(knife.matrixWorld);
        const pieces = plan.fruit === "straw" ? berries.flatMap((b) => [b.cap, ...b.halves]) : octs;
        return {
          hands: [cook.hand("L"), cook.hand("R")].map((h) => r3(h.getWorldPosition(V()))),
          handQ: [cook.hand("L"), cook.hand("R")].map((h) => h.getWorldQuaternion(new THREE.Quaternion()).toArray().map((x) => +x.toFixed(5))),
          gripErr: [+cook.gripError("L").toFixed(4), +cook.gripError("R").toFixed(4)],
          tip: r3(tip),
          cup: r3(cup.position),
          pieces: pieces.map((o) => r3(o.getWorldPosition(V()))),
          /** The left hand's fingers against the blade and the board: how far the hand would have to move left for
           *  every finger (its thickness round its bones' line) to clear the blade's plane where it is over the
           *  blade's run, and the least room under any finger above the board. */
          fingers: (() => {
            const inv = knife.matrixWorld.clone().invert();
            const side = Math.sign(LEFT.clone().transformDirection(inv).x);
            let need = -1;
            let room = Infinity;
            const p = V();
            for (const f of fingerLines()) {
              for (let i = 0; i + 1 < f.pts.length; i++)
                for (let s = 0; s <= 4; s++) {
                  p.lerpVectors(f.pts[i]!, f.pts[i + 1]!, s / 4);
                  // Thinner towards the tip.
                  const r = f.r * (1 - (0.2 * (i + s / 4)) / (f.pts.length - 1));
                  room = Math.min(room, p.y - BOARD_Y - r);
                  p.applyMatrix4(inv);
                  if (p.z < KN.heelZ - 0.01 || p.z > KN.tipZ + 0.01) continue;
                  if (p.y < edgeY(clamp(p.z, KN.heelZ, KN.tipZ)) - 0.01 || p.y > KN.spineY + 0.01) continue;
                  need = Math.max(need, r + 0.001 - side * p.x);
                }
            }
            return { blade: +need.toFixed(4), board: +room.toFixed(4) };
          })(),
          /** Room round the case: the least gap from its solids to the cup, the left arm (shoulder to wrist) and the
           *  orange coming out; and from the berry coming out to the cup with its fruit. */
          cases: (() => {
            const S = CASE_SOLIDS[plan.fruit];
            const room = { cup: Infinity, arm: Infinity, orange: Infinity };
            const q = V();
            const test = (pt: V3, r: number, name: keyof typeof room) => {
              let d = Infinity;
              for (const b of S.boxes) {
                // Signed: under 0 inside, by how far it is to the nearest face.
                const gx = Math.max(b.min.x - pt.x, pt.x - b.max.x);
                const gy = Math.max(b.min.y - pt.y, pt.y - b.max.y);
                const gz = Math.max(b.min.z - pt.z, pt.z - b.max.z);
                d = Math.min(d, Math.hypot(Math.max(gx, 0), Math.max(gy, 0), Math.max(gz, 0)) + Math.min(Math.max(gx, gy, gz), 0));
              }
              for (const c of S.balls) d = Math.min(d, pt.distanceTo(c) - OR);
              room[name] = Math.min(room[name], d - r);
            };
            cup.updateWorldMatrix(true, false);
            for (const [y, rr] of [[0.002, CUP.rb], [CUP.h / 2, (CUP.rb + CUP.rt) / 2], [CUP.h, CUP.rt]] as const)
              for (let a = 0; a < 12; a++) test(q.set(rr * Math.cos((a * Math.PI) / 6), y, rr * Math.sin((a * Math.PI) / 6)).applyMatrix4(cup.matrixWorld), 0, "cup");
            const bones = (cook as unknown as { bones: Map<string, THREE.Object3D> }).bones;
            const arm = ["upper_arm_L", "forearm_L", "hand_L"].map((n) => bones.get(n)!.getWorldPosition(V()));
            for (let i = 0; i < 2; i++) for (let k = 0; k <= 6; k++) test(q.lerpVectors(arm[i]!, arm[i + 1]!, k / 6), i ? 0.036 - 0.008 * (k / 6) : 0.045, "arm");
            if (plan.fruit === "orange" && shown.fetching === 0) test(octs[0]!.getWorldPosition(q), OR, "orange");
            let berry = Infinity;
            if (plan.fruit === "straw" && shown.fetching >= 0) {
              const b = berries[shown.fetching]!.cap;
              b.updateWorldMatrix(true, false);
              const inv = cup.matrixWorld.clone().invert();
              for (const w of wholePts) berry = Math.min(berry, CUP_GRIP.sdf(q.copy(w).applyMatrix4(b.matrixWorld).applyMatrix4(inv)));
            }
            const n4 = (x: number) => (Number.isFinite(x) ? +x.toFixed(4) : 9);
            return { cup: n4(room.cup), arm: n4(room.arm), orange: n4(room.orange), berry: n4(berry) };
          })(),
          /** How far the knife hand's handle axis and blade-up are from what was asked, degrees. */
          oriErr: (() => {
            const e = cook.hand("R").matrixWorld.elements;
            const deg = (a: V3, b: V3) => +((Math.acos(clamp(a.dot(b), -1, 1)) * 180) / Math.PI).toFixed(1);
            return [deg(V(e[8], e[9], e[10]).normalize(), asked.axis), deg(V(e[4], e[5], e[6]).normalize(), asked.up)];
          })(),
        };
      },
      set(o: { now?: number; vs?: "straw" | "orange" }) {
        if (o.now !== undefined) {
          now = clamp(Math.round(o.now), FIRST_FULL, LATEST);
          if (nowIn) nowIn.value = String(now);
        }
        if (o.vs) vs = o.vs;
        renderNumbers();
        replan();
      },
      /** Show the film at routine second r (or a named moment: first, cup, tray), held there. */
      seek(r: number | string) {
        const rr = typeof r === "string" ? (plan.keys[r] ?? 0) : r;
        ft = filmAtR(rr);
        const at = routineAt(ft);
        show(at);
        if (!userMoved) {
          placeCamera();
          controls.update();
        }
        showHud();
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
