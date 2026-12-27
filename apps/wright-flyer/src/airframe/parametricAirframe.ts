// Imported from the owner's classic-patents.com project (2026-08-18) as the
// E2.2 articulated-airframe base: a parametric build of either machine of
// machines.ts, canard/rudder groups articulated. Physics NEVER reads this
// mesh (role boundary, flyer-model-provenance-v1).
// The model's axes: nose +z along the wing chord, up +y, the pilot's left +x,
// from half-way between the wings at mid-chord. 1 unit = 1 metre.
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { type Design, elevatorScale } from "../design.ts";
import { MACHINES, onChord, type Place } from "./machines.ts";

/** The section's camber and thickness over its chord, as the page draws both machines: 1 in 20, and 0.089 m. */
const CAMBER_RATIO = 0.05;
const THICKNESS_RATIO = 0.045;
/** Between the ribs [m]. */
const RIB_SPACING_M = 0.381;

export interface FlyerAirframe {
  group: THREE.Group;
  upperWing: THREE.Group;
  lowerWing: THREE.Group;
  canardGroup: THREE.Group;
  rudderGroup: THREE.Group;
  cradleGroup: THREE.Group;
  leftPropBlades: THREE.Group;
  rightPropBlades: THREE.Group;
  /** Warp the wings: twist them by `warpRad` at the tips, the pilot's left one to more lift for a positive angle, and less towards the middle, as the engine does. */
  setWarp(warpRad: number): void;
  /** Hang a part on that is already placed in the airframe's axes; it warps with the wings from then on. */
  addWarped(part: THREE.Object3D): void;
  /** Tilt the elevator lever for a canard deflection the engine applied [rad]: the post turns on its foot, where the pilot's hand holds it (`leverGrip`). */
  setLeverTilt(canardRad: number): void;
}

/**
 * Stable texture variation. Museum rendering must not depend on ambient
 * randomness: the same airframe source should produce the same material
 * pattern when a visitor replays the same control sequence.
 */
function deterministicUnit(index: number, channel: number): number {
  const sample = Math.sin((index + 1) * 12.9898 + (channel + 1) * 78.233) * 43758.5453;
  return sample - Math.floor(sample);
}

/**
 * Procedural Quarter-Sawn White Spruce Grain Texture
 */
function spruceTexture(): THREE.CanvasTexture {
  if (typeof document === "undefined") {
    return new THREE.Texture() as unknown as THREE.CanvasTexture;
  }
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext("2d");
  if (!ctx) return new THREE.CanvasTexture(canvas);

  // Warm honey-spruce base
  ctx.fillStyle = "#c89f68";
  ctx.fillRect(0, 0, 512, 512);

  // Fine longitudinal growth rings
  for (let i = 0; i < 96; i++) {
    const x = i * 5.3 + (deterministicUnit(i, 0) - 0.5) * 2;
    const alpha = 0.08 + (i % 6 === 0 ? 0.12 : 0.04);
    ctx.strokeStyle = `rgba(88, 48, 16, ${alpha})`;
    ctx.lineWidth = 1 + (i % 4) * 0.4;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.bezierCurveTo(x + 12, 140, x - 10, 360, x + 8, 512);
    ctx.stroke();
  }

  // Subtle wood pores and medullary rays
  for (let j = 0; j < 300; j++) {
    const px = deterministicUnit(j, 1) * 512;
    const py = deterministicUnit(j, 2) * 512;
    ctx.fillStyle = "rgba(60, 30, 10, 0.15)";
    ctx.fillRect(px, py, 1.5, 6 + deterministicUnit(j, 3) * 12);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Procedural Pride of the West Unbleached Muslin Linen Texture
 */
function muslinTexture(): THREE.CanvasTexture {
  if (typeof document === "undefined") {
    return new THREE.Texture() as unknown as THREE.CanvasTexture;
  }
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  if (!ctx) return new THREE.CanvasTexture(canvas);

  // Historical raw unbleached cotton-linen tone
  ctx.fillStyle = "#f3ebd7";
  ctx.fillRect(0, 0, 256, 256);

  // Micro-weave grid: warp and weft threads
  ctx.strokeStyle = "rgba(145, 120, 80, 0.16)";
  ctx.lineWidth = 0.65;
  for (let i = 0; i < 256; i += 3) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, 256);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(256, i);
    ctx.stroke();
  }

  // Irregular slub yarns in unbleached fabric
  for (let s = 0; s < 40; s++) {
    ctx.strokeStyle = "rgba(110, 85, 50, 0.22)";
    ctx.lineWidth = 1.2;
    const pos = deterministicUnit(s, 4) * 256;
    ctx.beginPath();
    if (deterministicUnit(s, 5) > 0.5) {
      ctx.moveTo(pos, deterministicUnit(s, 6) * 100);
      ctx.lineTo(pos, pos + 20 + deterministicUnit(s, 7) * 40);
    } else {
      ctx.moveTo(deterministicUnit(s, 8) * 100, pos);
      ctx.lineTo(pos + 20 + deterministicUnit(s, 9) * 40, pos);
    }
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(12, 4);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Laminated Dark Walnut / Hard Ash Texture (for Propeller Blades & Skids)
 */
function walnutTexture(): THREE.CanvasTexture {
  if (typeof document === "undefined") {
    return new THREE.Texture() as unknown as THREE.CanvasTexture;
  }
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  if (!ctx) return new THREE.CanvasTexture(canvas);

  ctx.fillStyle = "#5c3317";
  ctx.fillRect(0, 0, 256, 256);

  for (let i = 0; i < 32; i++) {
    const x = i * 8;
    ctx.strokeStyle = `rgba(32, 14, 4, ${0.15 + (i % 3) * 0.1})`;
    ctx.lineWidth = 2 + (i % 2) * 1.5;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.bezierCurveTo(x + 18, 90, x - 14, 180, x + 10, 256);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Wright 1903 thin parabolic camber airfoil calculation
 * s: 0.0 (leading edge) to 1.0 (trailing edge)
 */
function wrightAirfoilPoint(
  s: number,
  chord: number,
  camberRatio: number,
  halfThick: number,
  upper: boolean,
) {
  const z = chord * 0.5 - s * chord; // +z is leading edge, -z is trailing edge
  // Parabolic camber distribution: max camber at 0.38 chord
  const camber = 4 * camberRatio * s * (1 - s) * chord;
  // Authentic teardrop nose with razor thin trailing edge
  const thick = halfThick * Math.sqrt(Math.max(s, 0.008)) * (1 - s * 0.94) * 2.1;
  return {
    y: camber + (upper ? thick : -thick),
    z,
  };
}

/** Height of a wing's middle surface in the airframe's axes [m], `asideM` to the pilot's left and `aheadM` of mid-chord. */
export function wingMidM(design: Design, upper: boolean, asideM: number, aheadM: number): number {
  const { spanM, chordM, gapM } = MACHINES[design.year];
  const s = Math.min(1, Math.max(0, 0.5 - aheadM / chordM));
  return (upper ? gapM / 2 : -gapM / 2) + 4 * CAMBER_RATIO * s * (1 - s) * chordM - (design.wingDroopM * Math.abs(asideM)) / (spanM / 2);
}

/**
 * Lofts a realistic 3D fabric wing panel with subtle rib-ridge scalloping
 */
function loftWrightWingPanel(opts: {
  x0: number;
  x1: number;
  chord: number;
  camberRatio: number;
  thicknessRatio: number;
  anhedralRad: number;
  worldX0?: number;
  stations?: number;
  airfoilPts?: number;
  ribSpacing?: number;
}): THREE.BufferGeometry {
  const stations = opts.stations ?? 36;
  const n = opts.airfoilPts ?? 24;
  const halfT = opts.thicknessRatio * opts.chord * 0.5;
  const ribPitch = opts.ribSpacing ?? 0.381;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= stations; i++) {
    const t = i / stations;
    const x = opts.x0 + (opts.x1 - opts.x0) * t;
    const worldX = (opts.worldX0 ?? 0) + x;
    const droop = -Math.tan(opts.anhedralRad) * Math.abs(worldX);

    // Subtle transverse fabric sag between ribs (0.38m pitch)
    const ribPhase = (worldX % ribPitch) / ribPitch;
    const ribBulge = Math.sin(ribPhase * Math.PI) * 0.0038;

    // Upper airfoil contour (LE to TE)
    for (let k = 0; k <= n; k++) {
      const s = k / n;
      const u = wrightAirfoilPoint(s, opts.chord, opts.camberRatio, halfT, true);
      const sag = s > 0.05 && s < 0.95 ? -ribBulge : 0;
      positions.push(x, u.y + droop + sag, u.z);
      uvs.push(t, s * 0.5);
    }
    // Lower airfoil contour (TE to LE)
    for (let k = n; k >= 0; k--) {
      const s = k / n;
      const l = wrightAirfoilPoint(s, opts.chord, opts.camberRatio, halfT, false);
      const sag = s > 0.05 && s < 0.95 ? ribBulge * 0.6 : 0;
      positions.push(x, l.y + droop + sag, l.z);
      uvs.push(t, 1 - s * 0.5);
    }
  }

  const ringVerts = (n + 1) * 2;
  const flipWinding = opts.x1 < opts.x0;

  for (let i = 0; i < stations; i++) {
    const a = i * ringVerts;
    const b = (i + 1) * ringVerts;
    for (let k = 0; k < ringVerts - 1; k++) {
      if (flipWinding) {
        indices.push(a + k, a + k + 1, b + k);
        indices.push(b + k, a + k + 1, b + k + 1);
      } else {
        indices.push(a + k, b + k, a + k + 1);
        indices.push(b + k, b + k + 1, a + k + 1);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Creates an authentic spruce interplane strut with streamlined cross section
 * and brass socket hardware at both ends.
 */
function createStreamlineStrut(
  length: number,
  spruceMat: THREE.Material,
  brassMat: THREE.Material,
): THREE.Group {
  const g = new THREE.Group();

  // Aerodynamic teardrop strut body
  const bodyGeo = new THREE.CylinderGeometry(0.024, 0.024, length - 0.06, 12);
  bodyGeo.scale(0.65, 1.0, 1.45); // 1.25" x 2.5" streamlined aspect ratio
  const body = new THREE.Mesh(bodyGeo, spruceMat);
  body.castShadow = true;
  g.add(body);

  // Top and bottom brass mounting sockets
  for (const y of [(length - 0.04) / 2, -(length - 0.04) / 2]) {
    const socket = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.04, 10), brassMat);
    socket.position.y = y;
    g.add(socket);

    // Socket retaining bolt pin
    const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.005, 0.06, 6), brassMat);
    pin.rotation.z = Math.PI / 2;
    pin.position.y = y;
    g.add(pin);
  }

  return g;
}

/**
 * Creates high-strength hard steel bracing wire with authentic brass turnbuckle
 */
function addRiggingWire(
  parent: THREE.Group,
  p1: [number, number, number],
  p2: [number, number, number],
  steelMat: THREE.Material,
  brassMat: THREE.Material,
) {
  const v1 = new THREE.Vector3(...p1);
  const v2 = new THREE.Vector3(...p2);
  const dist = v1.distanceTo(v2);
  if (dist < 0.01) return;

  const mid = new THREE.Vector3().addVectors(v1, v2).multiplyScalar(0.5);
  const dir = new THREE.Vector3().subVectors(v2, v1).normalize();

  // Steel wire
  const wireGeo = new THREE.CylinderGeometry(0.0045, 0.0045, dist, 6);
  const wire = new THREE.Mesh(wireGeo, steelMat);
  wire.position.copy(mid);
  wire.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  parent.add(wire);

  // Miniature brass turnbuckle near lower anchor
  const turnbucklePos = new THREE.Vector3().lerpVectors(v1, v2, 0.18);
  const tbGeo = new THREE.CylinderGeometry(0.011, 0.011, 0.065, 8);
  const turnbuckle = new THREE.Mesh(tbGeo, brassMat);
  turnbuckle.position.copy(turnbucklePos);
  turnbuckle.quaternion.copy(wire.quaternion);
  parent.add(turnbuckle);
}

/**
 * Creates a Wright laminated spruce propeller, its driven sprocket `sprocketAheadM` ahead of the hub on the shaft
 */
function createWrightPropeller(
  diameter: number,
  sprocketAheadM: number,
  woodMat: THREE.Material,
  ironMat: THREE.Material,
  brassMat: THREE.Material,
): THREE.Group {
  const propGroup = new THREE.Group();
  const radius = diameter / 2;

  // Center hub flange & bolt circle
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 0.12, 16), ironMat);
  hub.rotation.x = Math.PI / 2;
  propGroup.add(hub);

  // 6 Hub clamping bolts
  for (let b = 0; b < 6; b++) {
    const angle = (b * Math.PI) / 3;
    const bolt = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.14, 6), brassMat);
    bolt.rotation.x = Math.PI / 2;
    bolt.position.set(Math.cos(angle) * 0.052, Math.sin(angle) * 0.052, 0);
    propGroup.add(bolt);
  }

  // Driven roller sprocket on shaft
  const sprocket = new THREE.Mesh(new THREE.CylinderGeometry(0.105, 0.105, 0.024, 20), ironMat);
  sprocket.rotation.x = Math.PI / 2;
  sprocket.position.z = sprocketAheadM;
  propGroup.add(sprocket);

  // 2 Laminated spruce scimitar blades
  for (let bladeIdx = 0; bladeIdx < 2; bladeIdx++) {
    const bladeAngle = bladeIdx * Math.PI;
    const stations = 18;
    const ringPts = 10;
    const positions: number[] = [];
    const indices: number[] = [];

    for (let i = 0; i <= stations; i++) {
      const r = 0.08 + (i / stations) * (radius - 0.08);
      const rn = (r - 0.08) / (radius - 0.08);

      // Authentic Wright pitch distribution (twist from 30° at root to 14° at 75% to 8° at tip)
      const twist = (1 - rn * 0.8) * 0.58 + 0.14;
      const chord = 0.22 * Math.sin(Math.PI * Math.max(0.08, rn)) * (1.1 - rn * 0.35);
      const thick = 0.022 * (1 - rn * 0.75);
      const sweep = rn * rn * 0.095; // Wright scimitar trailing edge sweep

      for (let k = 0; k <= ringPts; k++) {
        const theta = (k / ringPts) * Math.PI * 2;
        const localX = Math.cos(theta) * (chord * 0.5);
        const localZ = Math.sin(theta) * thick;

        // Apply pitch twist rotation
        const rotX = localX * Math.cos(twist) - localZ * Math.sin(twist);
        const rotZ = localX * Math.sin(twist) + localZ * Math.cos(twist) + sweep;

        positions.push(rotX, r, rotZ);
      }
    }

    for (let i = 0; i < stations; i++) {
      for (let k = 0; k < ringPts; k++) {
        const a = i * (ringPts + 1) + k;
        const b = a + ringPts + 1;
        indices.push(a, b, a + 1);
        indices.push(b, b + 1, a + 1);
      }
    }

    const bladeGeo = new THREE.BufferGeometry();
    bladeGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    bladeGeo.setIndex(indices);
    bladeGeo.computeVertexNormals();

    const bladeMesh = new THREE.Mesh(bladeGeo, woodMat);
    bladeMesh.rotation.z = bladeAngle;
    bladeMesh.castShadow = true;
    propGroup.add(bladeMesh);
  }

  return propGroup;
}

/**
 * Where the hip cradle rests across the wing [m], in the airframe's frame: +x is the pilot's left, so the
 * pilot lies left of the centreline, the engine to his right and the lever in his left hand, as on the 1903
 * machine. The first build of this model had the other way round: it took -x for the pilot's left.
 */
export const CRADLE_REST_X_M = 0.35;

/** The engine's middle: to the pilot's right, and above the lower wing [m]. */
const ENGINE_X_M = -0.48;
const ENGINE_ABOVE_WING_M = 0.24;

/**
 * The elevator lever: a post rising from the cradle at the pilot's left hand (+x is his left), where the 1903
 * machine had it. It leans out from the cradle and tilts fore and aft with the canard. The post and the pilot's
 * hand are both placed from these numbers, so they cannot drift apart.
 */
export const ELEVATOR_LEVER = {
  /** The post's foot, in the cradle's frame [m]: +z towards the nose, +x to the pilot's left. */
  foot: [0.28, 0, 0.26] as const,
  lengthM: 0.52,
  radiusM: 0.014,
  /** Lean from the vertical, outwards [rad]: about +z, negative tips the top towards +x. */
  leanRad: -0.22,
  /** Tilt from the vertical fore and aft [rad] with the canard at its trim, and per radian of canard: pulling the lever back raises the nose. */
  restTiltRad: -0.22,
  tiltPerCanardRad: 0.9,
  /** Where up the post the pilot holds it [m]. */
  gripM: 0.36,
} as const;

/** The lever's tilt [rad] for a canard deflection [rad]. */
export const leverTilt = (canardRad: number): number =>
  ELEVATOR_LEVER.restTiltRad - canardRad * ELEVATOR_LEVER.tiltPerCanardRad;

const _leverFoot = new THREE.Vector3();

/**
 * A point `alongM` up the lever from its foot, in the cradle's frame, for a canard deflection [rad]. The axis is
 * where the post's own XYZ Euler angles (tilt about x, lean about z) take the vertical.
 */
function leverPoint(canardRad: number, alongM: number, out: THREE.Vector3): THREE.Vector3 {
  const tiltRad = leverTilt(canardRad);
  const lean = ELEVATOR_LEVER.leanRad;
  out.set(-Math.sin(lean), Math.cos(lean) * Math.cos(tiltRad), Math.cos(lean) * Math.sin(tiltRad)).multiplyScalar(alongM);
  const [x, y, z] = ELEVATOR_LEVER.foot;
  return out.add(_leverFoot.set(x, y, z));
}

/** Where the pilot's hand holds the lever, in the cradle's frame, for a canard deflection [rad]. */
export function leverGrip(canardRad: number, out: THREE.Vector3): THREE.Vector3 {
  return leverPoint(canardRad, ELEVATOR_LEVER.gripM, out);
}

/**
 * Join what hangs on `root`, per material and shadow, into single meshes: every mesh costs a draw call per frame, and
 * another one for its shadow. `apart` are the children that move, or that someone looks for by themselves.
 */
function joinParts(root: THREE.Object3D, apart: readonly THREE.Object3D[] = []): void {
  root.updateWorldMatrix(true, true);
  const toRoot = root.matrixWorld.clone().invert();
  const alike = new Map<string, { like: THREE.Mesh; geometries: THREE.BufferGeometry[] }>();
  const rigid = root.children.filter((child) => !apart.includes(child));
  for (const part of rigid) {
    part.traverse((object) => {
      const mesh = object as THREE.Mesh<THREE.BufferGeometry, THREE.Material>;
      if (!mesh.isMesh) return;
      const key = `${mesh.material.uuid} ${mesh.castShadow} ${mesh.receiveShadow}`;
      if (!alike.has(key)) alike.set(key, { like: mesh, geometries: [] });
      alike.get(key)!.geometries.push(mesh.geometry.clone().applyMatrix4(toRoot.clone().multiply(mesh.matrixWorld)));
    });
  }
  root.remove(...rigid);
  for (const { like, geometries } of alike.values()) {
    const joined = new THREE.Mesh(mergeGeometries(geometries), like.material);
    joined.castShadow = like.castShadow;
    joined.receiveShadow = like.receiveShadow;
    root.add(joined);
  }
}

/**
 * Let everything in `parts` follow the warping, and return its control. The wings twist about their front spar, which
 * was trussed and stayed straight: a point goes down behind it by the angle there, which grows evenly from none in
 * the middle to the whole warp at the tips.
 */
function warpable(airframe: THREE.Object3D, parts: readonly THREE.Object3D[], halfSpanM: number, zFront: number): (warpRad: number) => void {
  airframe.updateMatrixWorld(true);
  const meshes: THREE.Mesh[] = [];
  // Materials of their own: a shared one would change its shader program between parts that warp and parts that do not.
  const own = new Map<THREE.Material, THREE.Material>();
  const at = new THREE.Vector3();
  const back = new THREE.Matrix3();
  for (const part of parts) {
    part.traverse((object) => {
      const mesh = object as THREE.Mesh<THREE.BufferGeometry, THREE.Material>;
      if (!mesh.isMesh) return;
      const position = mesh.geometry.getAttribute("position");
      const shift = new Float32Array(3 * position.count);
      back.setFromMatrix4(mesh.matrixWorld).invert();
      for (let i = 0; i < position.count; i += 1) {
        at.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld);
        at.set(0, ((at.z - zFront) * at.x) / halfSpanM, 0).applyMatrix3(back).toArray(shift, 3 * i);
      }
      mesh.geometry.morphAttributes["position"] = [new THREE.BufferAttribute(shift, 3)];
      mesh.geometry.morphTargetsRelative = true;
      mesh.updateMorphTargets();
      const shared = mesh.material;
      if (!own.has(shared)) own.set(shared, shared.clone());
      mesh.material = own.get(shared)!;
      meshes.push(mesh);
    });
  }
  return (warpRad) => {
    for (const mesh of meshes) mesh.morphTargetInfluences![0] = warpRad;
  };
}

/**
 * Builds the airframe of `design`: its machine, with the wing droop and the elevator size asked for
 */
export function buildWrightFlyerAirframe(design: Design): FlyerAirframe {
  const m = MACHINES[design.year];
  const { spanM, chordM, gapM } = m;

  const spruceMap = spruceTexture();
  const muslinMap = muslinTexture();
  const walnutMap = walnutTexture();

  // Materials with authentic 1903 archival rendering properties
  // (No light through the cloth: three.js then draws the whole scene twice, and Safari's engine drew the cloth black on a phone.)
  const muslinMat = new THREE.MeshStandardMaterial({
    map: muslinMap,
    color: 0xf3ead5,
    roughness: 0.84,
    metalness: 0.0,
    transparent: true,
    opacity: 0.96,
    side: THREE.DoubleSide,
  });

  const spruceMat = new THREE.MeshStandardMaterial({
    map: spruceMap,
    color: 0xd2a76e,
    roughness: 0.44,
    metalness: 0.02,
  });

  const ashMat = new THREE.MeshStandardMaterial({
    map: walnutMap,
    color: 0x8a582b,
    roughness: 0.55,
    metalness: 0.03,
  });

  const walnutMat = new THREE.MeshStandardMaterial({
    map: walnutMap,
    color: 0x5a3118,
    roughness: 0.38,
    metalness: 0.06,
  });

  const steelMat = new THREE.MeshStandardMaterial({
    color: 0x94a3b8,
    metalness: 0.95,
    roughness: 0.18,
  });
  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xd4af37,
    metalness: 0.88,
    roughness: 0.28,
  });

  const alumMat = new THREE.MeshStandardMaterial({
    color: 0xa1a1aa,
    metalness: 0.86,
    roughness: 0.35,
  });

  const ironMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    metalness: 0.78,
    roughness: 0.48,
  });

  const copperMat = new THREE.MeshStandardMaterial({
    color: 0xc25e1a,
    metalness: 0.85,
    roughness: 0.25,
  });

  const group = new THREE.Group();
  const anhedralRad = Math.atan(design.wingDroopM / (spanM / 2));
  /** How high a place `x` along the span lies over the middle of its wing. */
  const hang = (x: number): number => -Math.tan(anhedralRad) * Math.abs(x);
  const yUpper = gapM / 2;
  const yLower = -gapM / 2;
  // The front spar is the leading edge.
  const zFront = chordM / 2 - 0.02;
  const zRear = chordM * (0.5 - m.rearSparAt);
  const centerHalf = spanM * 0.22;
  const tipInboard = centerHalf;
  /** A place on the side view, `asideM` to the pilot's left. */
  const at = (place: Place, asideM: number): THREE.Vector3 => {
    const [forwardM, belowM] = onChord(m, place);
    return new THREE.Vector3(asideM, yLower - belowM, chordM / 2 + forwardM);
  };
  /** A round bar between two places. */
  const addBar = (from: THREE.Vector3, to: THREE.Vector3, radiusM: number, mat: THREE.Material): void => {
    const along = to.clone().sub(from);
    const bar = new THREE.Mesh(new THREE.CylinderGeometry(radiusM, radiusM, along.length(), 8), mat);
    bar.position.copy(from).add(to).multiplyScalar(0.5);
    bar.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), along.normalize());
    bar.castShadow = true;
    group.add(bar);
  };

  // --- 1. UPPER & LOWER BIPLANE WINGS ---
  const makeWingAssembly = (yPos: number) => {
    const wingGroup = new THREE.Group();
    wingGroup.position.y = yPos;

    // Center Fixed Section (Spanning between engine/pilot cradle)
    const centerGeo = loftWrightWingPanel({
      x0: -centerHalf,
      x1: centerHalf,
      chord: chordM,
      camberRatio: CAMBER_RATIO,
      thicknessRatio: THICKNESS_RATIO,
      anhedralRad: anhedralRad,
      stations: 24,
      airfoilPts: 20,
    });
    const centerMesh = new THREE.Mesh(centerGeo, muslinMat);
    centerMesh.castShadow = true;
    centerMesh.receiveShadow = true;
    wingGroup.add(centerMesh);

    // Add Internal Spars & Cambered Rib Trusses
    const addRibsAndSpars = (parent: THREE.Group, x0: number, x1: number, worldX0: number) => {
      const spanLen = Math.abs(x1 - x0);
      const ribCount = Math.max(4, Math.round(spanLen / RIB_SPACING_M));

      for (let i = 0; i <= ribCount; i++) {
        const localX = x0 + (i / ribCount) * (x1 - x0);
        const droop = hang(worldX0 + localX);

        // Cambered Rib Truss Capstrip
        const ribCurvePts: THREE.Vector3[] = [];
        for (let r = 0; r <= 16; r++) {
          const s = r / 16;
          const pt = wrightAirfoilPoint(s, chordM, CAMBER_RATIO, 0.015, true);
          ribCurvePts.push(new THREE.Vector3(localX, pt.y + droop, pt.z));
        }
        const ribCurve = new THREE.CatmullRomCurve3(ribCurvePts);
        const ribGeo = new THREE.TubeGeometry(ribCurve, 14, 0.009, 6, false);
        const ribMesh = new THREE.Mesh(ribGeo, spruceMat);
        ribMesh.castShadow = true;
        parent.add(ribMesh);
      }

      // Front Spar (Spruce Beam: 1.25" x 1.75")
      const sparMidX = (x0 + x1) / 2;
      // Both spars hang with the wing around them.
      const rise = hang(worldX0 + x1) - hang(worldX0 + x0);
      const sparTurn = Math.PI / 2 + Math.atan2(rise, x1 - x0);
      const sparY = hang(worldX0 + sparMidX);
      const frontSpar = new THREE.Mesh(
        new THREE.CylinderGeometry(0.022, 0.022, spanLen, 8),
        spruceMat,
      );
      frontSpar.rotation.z = sparTurn;
      frontSpar.position.set(sparMidX, sparY + 0.016, zFront);
      parent.add(frontSpar);

      // Rear Spar (Spruce Beam: 1" x 1.5")
      const rearSpar = new THREE.Mesh(
        new THREE.CylinderGeometry(0.019, 0.019, spanLen, 8),
        spruceMat,
      );
      rearSpar.rotation.z = sparTurn;
      rearSpar.position.set(sparMidX, sparY + 0.012, zRear);
      parent.add(rearSpar);
    };

    addRibsAndSpars(wingGroup, 0, -centerHalf, 0);
    addRibsAndSpars(wingGroup, 0, centerHalf, 0);

    // Outer panels
    const addFlexibleTip = (sign: -1 | 1) => {
      const tipGroup = new THREE.Group();
      tipGroup.position.x = sign * tipInboard;
      const tipSpan = sign * (spanM / 2 - tipInboard);

      const tipGeo = loftWrightWingPanel({
        x0: 0,
        x1: tipSpan,
        chord: chordM,
        camberRatio: CAMBER_RATIO,
        thicknessRatio: THICKNESS_RATIO,
        anhedralRad: anhedralRad,
        worldX0: sign * tipInboard,
        stations: 20,
        airfoilPts: 20,
      });
      const tipMesh = new THREE.Mesh(tipGeo, muslinMat);
      tipMesh.castShadow = true;
      tipMesh.receiveShadow = true;
      tipGroup.add(tipMesh);

      addRibsAndSpars(tipGroup, 0, tipSpan, sign * tipInboard);

      // Bent Wooden Wingtip Bow
      // It ends the panel, so its outermost point is the stated half span.
      const bowPts = Array.from({ length: 13 }, (_, i) => {
        const a = -Math.PI / 2 + (Math.PI * i) / 12;
        return new THREE.Vector3(sign * 0.12 * (Math.cos(a) - 1), 0, chordM * 0.46 * Math.sin(a));
      });
      const bow = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(bowPts), 24, 0.018, 8, false), ashMat);
      bow.position.set(tipSpan, hang(spanM / 2), 0);
      tipGroup.add(bow);

      wingGroup.add(tipGroup);
    };

    addFlexibleTip(-1);
    addFlexibleTip(1);
    return wingGroup;
  };

  const upperWing = makeWingAssembly(yUpper);
  const lowerWing = makeWingAssembly(yLower);
  group.add(upperWing, lowerWing);

  // --- 2. INTERPLANE STRUTS & TRUSS BRACING RIGGING ---
  const strutBayFractions = [-0.48, -0.3, -0.12, 0.12, 0.3, 0.48];
  const strutXs = strutBayFractions.map((f) => f * spanM);
  const truss = new THREE.Group();
  group.add(truss);

  for (const x of strutXs) {
    for (const z of [zFront, zRear]) {
      const strut = createStreamlineStrut(gapM, spruceMat, brassMat);
      strut.position.set(x, hang(x), z);
      truss.add(strut);
    }
  }

  // Cross-bracing piano wire network with turnbuckles
  for (let i = 0; i < strutXs.length - 1; i++) {
    const xA = strutXs[i]!;
    const xB = strutXs[i + 1]!;
    const [upperA, upperB, lowerA, lowerB] = [yUpper + hang(xA), yUpper + hang(xB), yLower + hang(xA), yLower + hang(xB)];

    // Front bay X-wires, but not across the centre bay: the pilot's head lies there, just behind the
    // front spar, and the front of that bay is his window.
    if (!(xA < 0 && xB > 0)) {
      addRiggingWire(truss, [xA, upperA, zFront], [xB, lowerB, zFront], steelMat, brassMat);
      addRiggingWire(truss, [xA, lowerA, zFront], [xB, upperB, zFront], steelMat, brassMat);
    }

    // Rear bay X-wires
    addRiggingWire(truss, [xA, upperA, zRear], [xB, lowerB, zRear], steelMat, brassMat);
    addRiggingWire(truss, [xA, lowerA, zRear], [xB, upperB, zRear], steelMat, brassMat);

    // Fore-and-aft bay cross-wires
    addRiggingWire(truss, [xA, upperA, zFront], [xA, lowerA, zRear], steelMat, brassMat);
    addRiggingWire(truss, [xA, lowerA, zFront], [xA, upperA, zRear], steelMat, brassMat);
  }

  // --- 3. RUNNERS, POSTS AND BOOMS, where the side view has them ---
  const runners: THREE.Mesh[] = [];
  for (const side of [-1, 1]) {
    const line = new THREE.CatmullRomCurve3(m.runner.map((place) => at(place, side * m.skidAsideM)), false, "centripetal");
    const runner = new THREE.Mesh(new THREE.TubeGeometry(line, 64, 0.02, 8, false), ashMat);
    runner.castShadow = true;
    runners.push(runner);
    group.add(runner);
    for (const [from, to, fromAsideM, toAsideM] of m.timbers) {
      const inTheMiddle = fromAsideM === 0 && toAsideM === 0;
      if (side > 0 || !inTheMiddle) addBar(at(from, side * fromAsideM), at(to, side * toAsideM), 0.018, spruceMat);
    }
  }

  // --- 4. FORWARD BIPLANE CANARD ELEVATOR (PITCH CONTROL) ---
  // It turns about its quarter chord, which stays where it is whatever its size.
  const { elevator } = m;
  const canardGroup = new THREE.Group();
  canardGroup.position.copy(at(elevator.at, 0));
  const canardSize = elevatorScale(design);
  const canardSpan = elevator.spanM * canardSize;
  const canardChord = elevator.chordM * canardSize;
  for (const up of [-0.5, 0.5]) {
    const geo = loftWrightWingPanel({
      x0: -canardSpan / 2,
      x1: canardSpan / 2,
      chord: canardChord,
      camberRatio: 0.045,
      thicknessRatio: 0.05,
      anhedralRad: 0,
      stations: 16,
      airfoilPts: 16,
    });
    const plane = new THREE.Mesh(geo, muslinMat);
    plane.position.set(0, up * elevator.gapM, -canardChord / 4);
    plane.castShadow = true;
    canardGroup.add(plane);
  }
  for (const x of [-canardSpan * 0.4, 0, canardSpan * 0.4]) {
    const s = createStreamlineStrut(elevator.gapM, spruceMat, brassMat);
    s.position.set(x, 0, 0);
    canardGroup.add(s);
  }
  group.add(canardGroup);

  // --- 5. AFT TWIN VERTICAL RUDDERS (YAW CONTROL & CLAIM 1 COUPLING) ---
  const { rudder } = m;
  const rudderGroup = new THREE.Group();
  rudderGroup.position.copy(at(rudder.at, 0));
  // Upright when the skids are level.
  rudderGroup.rotation.x = m.chordToSkidsRad;
  for (const side of [-0.5, 0.5]) {
    const fin = new THREE.Group();
    fin.position.x = side * rudder.spacingM;
    const fabric = new THREE.Mesh(new THREE.PlaneGeometry(rudder.chordM, rudder.heightM), muslinMat);
    fabric.rotation.y = Math.PI / 2;
    fabric.castShadow = true;
    fin.add(fabric);
    const frame = (height: number, chord: number, y: number, z: number): void => {
      const stick = new THREE.Mesh(new THREE.BoxGeometry(0.024, height, chord), spruceMat);
      stick.position.set(0, y, z);
      fin.add(stick);
    };
    for (const z of [-0.5, 0, 0.5]) frame(rudder.heightM, 0.024, 0, z * rudder.chordM);
    for (const y of [-0.5, -0.17, 0.17, 0.5]) frame(0.024, rudder.chordM, y * rudder.heightM, 0);
    rudderGroup.add(fin);
  }
  group.add(rudderGroup);

  // --- 6. CHARLIE TAYLOR 12-HP 4-CYLINDER INLINE ENGINE ---
  const engine = new THREE.Group();
  // Right of the centreline (-x), the pilot to its left. Everything in this group is placed as it was
  // on the machine, cylinders outboard.
  engine.position.set(ENGINE_X_M, yLower + ENGINE_ABOVE_WING_M, 0.06);

  // Cast 8%-copper aluminum alloy crankcase
  const crankcase = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.26, 0.94), alumMat);
  crankcase.castShadow = true;
  engine.add(crankcase);

  // 4 Cast-iron horizontal cylinder barrels
  for (let i = 0; i < 4; i++) {
    const cylZ = -0.34 + i * 0.23;
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.076, 0.076, 0.32, 16), ironMat);
    cyl.rotation.z = Math.PI / 2;
    cyl.position.set(-0.26, 0.02, cylZ);
    cyl.castShadow = true;
    engine.add(cyl);

    // Valve rocker arms and overhead springs
    const valve = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.09, 8), brassMat);
    valve.position.set(-0.4, 0.09, cylZ);
    engine.add(valve);

    // Spark igniter trip rods
    const igniter = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.08, 6), steelMat);
    igniter.position.set(-0.26, 0.12, cylZ);
    engine.add(igniter);
  }

  // Heavy 28-lb cast iron flywheel
  const flywheel = new THREE.Mesh(new THREE.CylinderGeometry(0.21, 0.21, 0.05, 28), ironMat);
  flywheel.rotation.x = Math.PI / 2;
  flywheel.position.set(0.18, 0, -0.42);
  flywheel.castShadow = true;
  engine.add(flywheel);

  // Vertical 66-tube copper radiator mounted on front strut
  const radiatorHeight = gapM * 0.62;
  const radiatorLocalY = yUpper - (yLower + 0.24) - radiatorHeight * 0.2;
  for (let i = 0; i < 10; i++) {
    const tube = new THREE.Mesh(
      new THREE.CylinderGeometry(0.009, 0.009, radiatorHeight, 6),
      copperMat,
    );
    tube.position.set(0.12, radiatorLocalY, zFront - 0.02 + (i - 4.5) * 0.024);
    engine.add(tube);
  }

  // Brass gravity fuel tank mounted high on upper center strut
  const fuelTank = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 0.38, 14), brassMat);
  fuelTank.rotation.z = Math.PI / 2;
  fuelTank.position.set(-0.05, yUpper - (yLower + 0.24) - 0.15, 0.06);
  engine.add(fuelTank);

  // Copper fuel line running down to carburetor
  const fuelLine = new THREE.Mesh(new THREE.CylinderGeometry(0.004, 0.004, 0.85, 6), copperMat);
  fuelLine.position.set(-0.05, yUpper - (yLower + 0.24) - 0.6, 0.06);
  engine.add(fuelLine);

  group.add(engine);

  // --- 7. PRONE PILOT HIP CRADLE & ORVILLE WRIGHT FIGURE ---
  const cradleGroup = new THREE.Group();
  cradleGroup.position.set(CRADLE_REST_X_M, yLower + 0.08, 0.06);

  // Ash guide rails on lower wing surface
  const railL = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 1.05, 8), ashMat);
  railL.rotation.x = Math.PI / 2;
  railL.position.set(-0.26, 0.01, 0);
  cradleGroup.add(railL);

  const railR = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 1.05, 8), ashMat);
  railR.rotation.x = Math.PI / 2;
  railR.position.set(0.26, 0.01, 0);
  cradleGroup.add(railR);

  // Sliding wooden hip cradle
  const cradleBox = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.09, 0.35), ashMat);
  cradleBox.position.set(0, 0.06, 0.05);
  cradleGroup.add(cradleBox);

  // Warping cable attachment eyes on cradle flanks
  for (const xEye of [-0.25, 0.25]) {
    const eye = new THREE.Mesh(new THREE.TorusGeometry(0.022, 0.006, 6, 8), brassMat);
    eye.position.set(xEye, 0.09, 0.05);
    cradleGroup.add(eye);
  }

  // The elevator lever at the pilot's left hand. The pilot is the kitchen people's Wilbur (people.ts,
  // `PronePilot`), whom the scene mounts on the cradle: no figure is built here.
  const elevatorLever = new THREE.Mesh(
    new THREE.CylinderGeometry(ELEVATOR_LEVER.radiusM, ELEVATOR_LEVER.radiusM, ELEVATOR_LEVER.lengthM, 8),
    ashMat,
  );
  cradleGroup.add(elevatorLever);
  const leverMid = new THREE.Vector3();
  const setLeverTilt = (canardRad: number): void => {
    // The post turns on its foot: its centre rides half-way up its own axis.
    elevatorLever.rotation.set(leverTilt(canardRad), 0, ELEVATOR_LEVER.leanRad);
    elevatorLever.position.copy(leverPoint(canardRad, ELEVATOR_LEVER.lengthM / 2, leverMid));
  };
  setLeverTilt(0);

  group.add(cradleGroup);

  // --- 8. ANEMOMETER & FLIGHT INSTRUMENTS ---
  const instCluster = new THREE.Group();
  instCluster.position.set(0.12, yLower + 0.58, zFront);

  const instMount = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.15, 0.035), ashMat);
  instCluster.add(instMount);

  // Richard anemometer cups wheel
  const anemometerHub = new THREE.Mesh(
    new THREE.CylinderGeometry(0.016, 0.016, 0.045, 8),
    brassMat,
  );
  anemometerHub.rotation.x = Math.PI / 2;
  anemometerHub.position.set(0, 0.045, 0.035);
  instCluster.add(anemometerHub);

  for (let c = 0; c < 4; c++) {
    const cupArm = new THREE.Mesh(new THREE.CylinderGeometry(0.0035, 0.0035, 0.07, 6), steelMat);
    cupArm.rotation.z = (c * Math.PI) / 2;
    cupArm.position.set(0, 0.045, 0.05);
    instCluster.add(cupArm);
  }

  // Stopwatch dial
  const stopwatch = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.016, 14), brassMat);
  stopwatch.rotation.x = Math.PI / 2;
  stopwatch.position.set(0, -0.04, 0.025);
  instCluster.add(stopwatch);

  group.add(instCluster);

  // --- 9. TWIN COUNTER-ROTATING PUSHER PROPELLERS, THEIR SHAFTS AND CHAINS ---
  const { propeller } = m;
  // The chains run across the machine in this plane, behind the engine.
  const zChain = -0.44;
  const engineY = yLower + ENGINE_ABOVE_WING_M;
  const makePropAssembly = (side: -1 | 1): THREE.Group => {
    const hub = at(propeller.at, side * propeller.asideM);
    const prop = createWrightPropeller(propeller.diameterM, zChain - hub.z, walnutMat, ironMat, brassMat);
    prop.position.copy(hub);
    group.add(prop);
    addBar(hub, hub.clone().setZ(0.05), 0.016, steelMat);
    // Four steel tubes hold the shaft's rear bearing from the rear spars.
    const bearing = hub.clone().setZ(hub.z + 0.14);
    for (const x of [hub.x - 0.5, hub.x + 0.5]) {
      for (const wing of [yUpper, yLower]) addBar(bearing, new THREE.Vector3(x, wing + hang(x), zRear), 0.011, steelMat);
    }
    // A tube guides each run of the chain. The left chain crosses, so that the two propellers turn against each other.
    const across = new THREE.Vector3(engineY - hub.y, hub.x - ENGINE_X_M, 0).normalize();
    for (const run of [-1, 1]) {
      const crossed = side > 0 ? -run : run;
      addBar(
        new THREE.Vector3(ENGINE_X_M, engineY, zChain).addScaledVector(across, run * 0.05),
        new THREE.Vector3(hub.x, hub.y, zChain).addScaledVector(across, crossed * 0.1),
        0.011,
        steelMat,
      );
    }
    return prop;
  };

  const leftPropBlades = makePropAssembly(-1);
  const rightPropBlades = makePropAssembly(1);

  // --- 10. CLAIM 1 WING-WARPING TO RUDDER CROSS-CABLES ---
  for (const side of [-1, 1]) {
    const x = side * strutXs[strutXs.length - 1]!;
    const { y, z } = rudderGroup.position;
    addRiggingWire(truss, [x, yLower + hang(x), zRear], [(side * rudder.spacingM) / 2, y, z], steelMat, brassMat);
  }

  for (const part of [upperWing, lowerWing, truss, canardGroup, rudderGroup, leftPropBlades, rightPropBlades]) joinParts(part);
  joinParts(cradleGroup, [elevatorLever]);
  joinParts(group, [upperWing, lowerWing, truss, canardGroup, rudderGroup, cradleGroup, leftPropBlades, rightPropBlades, ...runners]);

  const warps = [warpable(group, [upperWing, lowerWing, truss], spanM / 2, zFront)];
  let warpedRad = 0;
  const setWarp = (warpRad: number): void => {
    warpedRad = warpRad;
    for (const warp of warps) warp(warpRad);
  };
  const addWarped = (part: THREE.Object3D): void => {
    // Before it hangs on the airframe, whose place in the world has changed since it was built.
    const warp = warpable(part, [part], spanM / 2, zFront);
    warp(warpedRad);
    warps.push(warp);
    group.add(part);
  };

  return {
    group,
    upperWing,
    lowerWing,
    canardGroup,
    rudderGroup,
    cradleGroup,
    leftPropBlades,
    rightPropBlades,
    setWarp,
    addWarped,
    setLeverTilt,
  };
}
