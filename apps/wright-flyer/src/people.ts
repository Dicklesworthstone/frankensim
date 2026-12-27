// The people of the First Flight page are the kitchen lab's people
// (apps/kitchen-web/src/three/models/people.ts): a skinned body with a motion layer, drawn
// procedurally until the cohort's detailed body has loaded. This module dresses them for
// 1903 and poses them for this scene. Every figure is display only: none takes part in the
// flight. Their bodies load from `staff/`, which vite.config.ts serves and ships from the
// kitchen's copy of the files.
import * as THREE from "three";
import {
  type ArmPose,
  blendPose,
  type BodyPose,
  type Cohort,
  fitHips,
  makeStaff,
  newPose,
  standPose,
  type Staff,
} from "../../kitchen-web/src/three/models/people.ts";
import { ELEVATOR_LEVER, leverGrip } from "./airframe/parametricAirframe.ts";
import { footAt, strideFor, type Stride, type StrideBody } from "./gait.ts";

/** A 1903 man: his body, his clothes and his hat. */
export interface Gentleman {
  readonly cohort: Cohort;
  /** The cloth of his jacket, his hair and his skin, as CSS colours. */
  readonly jacket: string;
  readonly hair: string;
  readonly skin: string;
  readonly hat: "flat" | "derby" | "boater";
  /** A shirt worn without a jacket or a tie. */
  readonly shirtsleeves?: boolean;
}

/**
 * The men of the camp. Wilbur piloted the first flight, 5 ft 10 in; Orville, 5 ft 8 in, ran
 * along the right wing. John T. Daniels had the camera; Adam Etheridge and Will Dough were
 * the other two of the five men there that morning.
 */
export const WILBUR: Gentleman = { cohort: "p95", jacket: "#2a2a30", hair: "#2b1c13", skin: "#e8b896", hat: "flat" };
export const ORVILLE: Gentleman = { cohort: "p50", jacket: "#26241f", hair: "#1a1411", skin: "#f0c6a0", hat: "flat" };
export const DANIELS: Gentleman = { cohort: "p50", jacket: "#d8d2c0", hair: "#3f2a1c", skin: "#d29a72", hat: "boater", shirtsleeves: true };
export const ETHERIDGE: Gentleman = { cohort: "p50", jacket: "#2f3138", hair: "#5d4029", skin: "#e8b896", hat: "derby" };
export const DOUGH: Gentleman = { cohort: "p95", jacket: "#3a3228", hair: "#8a6440", skin: "#f0c6a0", hat: "derby" };

const TAU = 2 * Math.PI;
const Z_AXIS = new THREE.Vector3(0, 0, 1);
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _v4 = new THREE.Vector3();
const _v5 = new THREE.Vector3();
const _euler = new THREE.Euler();
const _v6 = new THREE.Vector3();
const _q1 = new THREE.Quaternion();

/** The fastest the gait goes [m/s]. Anything the scene reports above this is a jump, not a step. */
const MAX_RUN_MPS = 6;
/** Below this speed [m/s] he is standing. */
const STAND_MPS = 0.05;
/** Striding fades in between a crawl and this speed [m/s], so a man never snaps between standing and walking. */
const WALK_FULL_MPS = 0.3;

const woolCache = new Map<string, THREE.MeshStandardMaterial>();
/**
 * Suit cloth: wool, hardly shining, drawn from both sides where a hat's peak or a band shows its underside.
 * `shade` darkens it for a cap or a band of the same cloth.
 */
function wool(colour: string, shade = 1): THREE.MeshStandardMaterial {
  const key = `${colour}:${shade}`;
  let material = woolCache.get(key);
  if (!material) {
    material = new THREE.MeshStandardMaterial({ color: new THREE.Color(colour).multiplyScalar(shade), roughness: 0.93, side: THREE.DoubleSide });
    woolCache.set(key, material);
  }
  return material;
}
const COLLAR = new THREE.MeshStandardMaterial({ color: 0xf3f1ea, roughness: 0.86, side: THREE.DoubleSide });
const STRAW = new THREE.MeshStandardMaterial({ color: 0xd9c89a, roughness: 0.82 });
const LEATHER = new THREE.MeshStandardMaterial({ color: 0x1c1712, roughness: 0.6 });
const BRASS = new THREE.MeshStandardMaterial({ color: 0xbf9b40, roughness: 0.35, metalness: 0.8 });

/** One of the kitchen people in a 1903 man's plain clothes. */
function man(g: Gentleman, seed: number): Staff {
  return makeStaff(g.cohort, 1, {
    plain: { jacket: g.jacket },
    skin: g.skin,
    hair: g.hair,
    trousers: "black",
    shoes: "shoe",
    seed,
  });
}

/** What was hung on each body's bones: his hat, his collar, his glasses. Freed with the body; the cloth they share outlives them. */
const hung = new WeakMap<Staff, THREE.Object3D[]>();

/** Free what was hung on a body. Called with the body itself. */
function unhang(staff: Staff): void {
  for (const part of hung.get(staff) ?? []) {
    part.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
      }
    });
  }
  hung.delete(staff);
}

/** A group fixed to a bone at a point of the body: an offset from the bone's joint, since every bone's bind rotation is the identity. */
function onBone(staff: Staff, bone: string, x: number, y: number, z: number): THREE.Group {
  const joint = staff.B.J[bone];
  if (!joint) {
    throw new RangeError(`the kitchen people's rig has no ${bone} bone`);
  }
  const group = new THREE.Group();
  group.position.set(x - joint.x, y - joint.y, z - joint.z);
  staff.bone(bone).add(group);
  let parts = hung.get(staff);
  if (parts === undefined) {
    parts = [];
    hung.set(staff, parts);
  }
  parts.push(group);
  return group;
}

function cast(mesh: THREE.Mesh): THREE.Mesh {
  mesh.castShadow = true;
  return mesh;
}

/**
 * His hat, on his head: a flat cap, a derby or a boater. Its brim sits just above the brows; sizes follow the
 * body's scale. The head bone is at the top of the neck, and the face looks along +z.
 */
function hat(staff: Staff, g: Gentleman): void {
  const s = staff.B.s;
  const at = onBone(staff, "head", 0, staff.B.eyeY + 0.046 * s, staff.B.J["head"]!.z + 0.075 * s);
  if (g.hat === "flat") {
    const cloth = wool(g.jacket, 0.75);
    const crown = cast(new THREE.Mesh(new THREE.SphereGeometry(0.098 * s, 22, 12), cloth));
    crown.scale.set(1.04, 0.68, 1.14);
    crown.position.set(0, 0.012 * s, 0.004 * s);
    // The peak: a half-disc of the same cloth, standing out over the brow.
    const peak = cast(new THREE.Mesh(new THREE.CircleGeometry(0.064 * s, 18, 0, Math.PI), cloth));
    peak.geometry.rotateX(Math.PI / 2);
    peak.position.set(0, -0.012 * s, 0.082 * s);
    peak.rotation.x = 0.14;
    at.add(crown, peak);
  } else if (g.hat === "derby") {
    const cloth = wool("#15151a");
    const crown = cast(new THREE.Mesh(new THREE.SphereGeometry(0.09 * s, 22, 14), cloth));
    crown.scale.set(0.98, 0.85, 1.04);
    crown.position.y = 0.026 * s;
    const brim = cast(new THREE.Mesh(new THREE.CylinderGeometry(0.122 * s, 0.114 * s, 0.01 * s, 28), cloth));
    const curl = cast(new THREE.Mesh(new THREE.TorusGeometry(0.12 * s, 0.011 * s, 8, 28), cloth));
    curl.rotation.x = Math.PI / 2;
    at.add(crown, brim, curl);
  } else {
    const crown = cast(new THREE.Mesh(new THREE.CylinderGeometry(0.093 * s, 0.096 * s, 0.098 * s, 26), STRAW));
    crown.position.y = 0.053 * s;
    const brim = cast(new THREE.Mesh(new THREE.CylinderGeometry(0.142 * s, 0.142 * s, 0.008 * s, 30), STRAW));
    const band = cast(new THREE.Mesh(new THREE.CylinderGeometry(0.0965 * s, 0.0975 * s, 0.02 * s, 26), wool("#1d1d22")));
    band.position.y = 0.016 * s;
    at.add(crown, brim, band);
  }
}

/**
 * The neck's dress: the jacket's collar lined to its foot in the jacket's own cloth (the kitchen jacket's collar is
 * open there, and skin would show through), a stiff shirt collar standing inside it, and a dark tie's knot at the
 * throat unless he is in his shirtsleeves. The neck's joint is at the back of its base and the neck rises forward
 * from it, so all of it is set on the neck itself and leans with it.
 */
function collar(staff: Staff, g: Gentleman): void {
  const s = staff.B.s;
  const neck = staff.B.J["neck"]!;
  const at = onBone(staff, "neck", 0, staff.B.neckBaseY + 0.034 * s, neck.z + 0.072 * s);
  at.rotation.x = 0.45;
  at.add(cast(new THREE.Mesh(new THREE.CylinderGeometry(0.054 * s, 0.068 * s, 0.056 * s, 22, 1, true), wool(g.jacket))));
  const shirt = cast(new THREE.Mesh(new THREE.CylinderGeometry(0.044 * s, 0.04 * s, 0.066 * s, 22, 1, true), COLLAR));
  shirt.position.y = 0.03 * s;
  at.add(shirt);
  if (!g.shirtsleeves) {
    const knot = cast(new THREE.Mesh(new THREE.ConeGeometry(0.013 * s, 0.04 * s, 4), wool("#1d1d22")));
    knot.rotation.x = Math.PI;
    knot.rotation.y = Math.PI / 4;
    knot.position.set(0, 0.04 * s, 0.044 * s);
    at.add(knot);
  }
}

/** Brass field glasses before his eyes, hidden until he raises them. */
function fieldGlasses(staff: Staff): THREE.Group {
  const s = staff.B.s;
  const at = onBone(staff, "head", 0, staff.B.eyeY + 0.004 * s, staff.B.J["head"]!.z + 0.095 * s);
  for (const dx of [-0.034, 0.034]) {
    const barrel = cast(new THREE.Mesh(new THREE.CylinderGeometry(0.017 * s, 0.021 * s, 0.115 * s, 12), LEATHER));
    barrel.rotation.x = Math.PI / 2;
    barrel.position.set(dx * s, 0, 0.082 * s);
    const rim = cast(new THREE.Mesh(new THREE.CylinderGeometry(0.022 * s, 0.022 * s, 0.012 * s, 12), BRASS));
    rim.rotation.x = Math.PI / 2;
    rim.position.set(dx * s, 0, 0.139 * s);
    at.add(barrel, rim);
  }
  const bridge = cast(new THREE.Mesh(new THREE.BoxGeometry(0.05 * s, 0.008 * s, 0.02 * s), BRASS));
  bridge.position.z = 0.11 * s;
  at.add(bridge);
  at.visible = false;
  return at;
}

function dress(staff: Staff, g: Gentleman): void {
  hat(staff, g);
  collar(staff, g);
}

/** An arm reaching for a point of the body's space: where the hand goes, which way the fingers point, which way the palm faces, where the elbow points. */
function reach(
  arm: ArmPose,
  pos: THREE.Vector3,
  fingers: THREE.Vector3,
  facing: THREE.Vector3,
  pole: THREE.Vector3,
  grip: "palm" | "bar" = "palm",
): void {
  arm.ik = 1;
  arm.grip = grip;
  arm.roll = 0;
  arm.spinMax = 0;
  arm.pos.copy(pos);
  arm.a.copy(fingers).normalize();
  arm.b.copy(facing).normalize();
  arm.pole.copy(pole).normalize();
  arm.shape = grip === "bar" ? "bar" : "flat";
  arm.close = 1;
  arm.radius = 0.02;
}

/* ----------------------------------------------------------------------------------------------- */
/* The man on the ground                                                                            */
/* ----------------------------------------------------------------------------------------------- */

/** What the scene tells the man on the ground each frame: metres and radians. */
export interface GroundDrive {
  readonly t: number;
  /** Seconds since the last call; 0 on the first. */
  readonly dtS: number;
  /** Facing about y: 0 faces +x, positive turns towards -z. */
  readonly headingRad: number;
  /** Stride phase from the scene; 0 leaves the stride to its own clock. */
  readonly gaitRad: number;
  /** Strides a second while he moves. */
  readonly cadenceHz: number;
  /** Metres the scene moved him since the last call. */
  readonly travelledM: number;
  /** His left hand's target in his own frame (forward, up, right); null lets the arm swing. */
  readonly aim: readonly [number, number, number] | null;
  /** Field glasses raised to his eyes. */
  readonly glassesUp: boolean;
  /** Where he looks: the offset of a point from him in the scene's own axes (x, y, z), which the drive turns into his; null for ahead and a little up. */
  readonly gaze: readonly [number, number, number] | null;
}

/**
 * A man who stands, runs and watches. The scene says where he is and how far he has moved;
 * his feet are placed by `gait.ts` and his legs and reaching arm are solved by the kitchen
 * people's two-bone IK. His `holder` is put on the ground by the scene.
 */
export class GroundMan {
  readonly holder = new THREE.Group();
  /** Resolves once his detailed body stands in for the simple one, or could not be loaded. */
  readonly ready: Promise<void>;
  private readonly st: Staff;
  private readonly p = newPose();
  private readonly body: StrideBody;
  private readonly glasses: THREE.Group;
  private speedMps = 0;
  private freePhase = 0;
  /** The stride's pose while it is being blended into standing, or the reverse. */
  private readonly q = newPose();

  constructor(g: Gentleman, seed: number) {
    this.st = man(g, seed);
    this.ready = this.st.ready;
    this.st.place(0, 0, 0);
    this.holder.add(this.st.group);
    dress(this.st, g);
    this.glasses = fieldGlasses(this.st);
    const B = this.st.B;
    this.body = {
      scale: B.s,
      legM: B.thigh + B.shin,
      hipYM: B.hipY,
      ankleYM: B.ankY,
      ballFwdM: B.mtpFwd,
      // The heel's back edge: the heel bone and a shoe sole's thickness behind it, as the kitchen rig measures it.
      heelEdgeM: B.heelBack + 0.013 * B.s,
    };
  }

  drive(d: GroundDrive): void {
    const st = this.st;
    const B = st.B;
    const p = this.p;
    // The people face +z; turning by a quarter keeps 0 facing +x, as the scene counts headings.
    this.holder.rotation.y = d.headingRad + Math.PI / 2;
    const dt = d.dtS > 0 && d.dtS < 0.25 ? d.dtS : 0;
    const seen = dt > 0 ? Math.min(d.travelledM / dt, MAX_RUN_MPS) : 0;
    this.speedMps += (seen - this.speedMps) * (dt > 0 ? 0.3 : 0);
    st.clock(d.t);
    const stride = strideFor(this.speedMps, d.cadenceHz, this.body);
    // Striding fades in with the speed, so he never snaps between standing and walking; a crawl is standing.
    const walk = this.speedMps < STAND_MPS ? 0 : Math.min(1, this.speedMps / WALK_FULL_MPS);
    if (walk <= 0) {
      standPose(st, d.t, p);
    } else {
      // The scene's phase while it drives the stride; the stride's own cadence once it lets go.
      this.freePhase = d.gaitRad !== 0 ? d.gaitRad : this.freePhase + TAU * d.cadenceHz * dt;
      this.stride(this.freePhase, stride, walk < 1 ? this.q : p);
      if (walk < 1) {
        standPose(st, d.t, p);
        blendPose(p, p, this.q, walk);
      }
    }
    if (d.glassesUp) {
      for (let i = 0; i < 2; i++) {
        const sd = i === 0 ? 1 : -1;
        reach(
          p.arms[i]!,
          _v1.set(sd * 0.046 * B.s, B.eyeY - 0.012 * B.s, 0.125 * B.s),
          _v2.set(0, 0.2, 1),
          _v3.set(-sd, 0, 0.3),
          _v4.set(sd * 0.9, -0.9, 0.5),
          "bar",
        );
      }
    } else if (d.aim !== null) {
      reach(
        p.arms[0],
        _v1.set(-d.aim[2], d.aim[1], d.aim[0]),
        _v2.set(-0.15, 0.2, 1),
        _v3.set(0, -1, 0.2),
        _v4.set(0.8, -1, -0.4),
      );
    }
    this.glasses.visible = d.glassesUp;
    if (d.gaze !== null) {
      // The holder's frame to the body's, as the kitchen people's own `toBody` does it.
      const c = Math.cos(this.holder.rotation.y);
      const s = Math.sin(this.holder.rotation.y);
      p.gaze.set(c * d.gaze[0] - s * d.gaze[2], d.gaze[1], s * d.gaze[0] + c * d.gaze[2]);
    }
    st.pose(p);
  }

  private stride(phase: number, stride: Stride, p: BodyPose): void {
    const B = this.st.B;
    for (let i = 0; i < 2; i++) {
      const sd = i === 0 ? 1 : -1;
      const f = footAt(phase, stride, i === 0 ? 0 : Math.PI);
      const foot = p.feet[i]!;
      foot.pos.set(sd * B.walkHalf, B.ankY + f.y, f.z);
      _euler.set(f.rx, sd * 0.1, 0, "YXZ");
      foot.quat.setFromEuler(_euler);
      foot.toe = f.toe;
    }
    const run = stride.run;
    p.pelvis.set(0, stride.hipHeightM - stride.bobM * Math.cos(2 * phase), 0.004 * B.s);
    p.tilt = 0.04 + 0.1 * run;
    p.roll = 0.02 * Math.sin(phase);
    p.yaw = 0.07 * Math.sin(phase) * (0.4 + 0.6 * run);
    p.flex = 0.02 + 0.17 * run;
    p.side = 0.012 * Math.sin(phase);
    p.twist = 0.1 * Math.sin(phase) * (0.4 + 0.6 * run);
    p.clav = [0.02, 0.02, 0.02, 0.02];
    p.itemOn = false;
    // Arms against the legs: the left arm is forward when the right leg is.
    const swingAmp = 0.12 + 0.5 * run;
    for (let i = 0; i < 2; i++) {
      const forward = (i === 0 ? -1 : 1) * Math.cos(phase);
      const arm = p.arms[i]!;
      arm.flex = 0.08 + 0.1 * run + swingAmp * forward;
      arm.abd = 0.1;
      arm.elbow = 0.3 + run * (0.7 + 0.45 * Math.max(0, forward));
      arm.twist = 0;
      arm.roll = 0;
      arm.spinMax = 0;
      // The arm swings now: whatever it last reached for is gone.
      arm.ik = 0;
      arm.shape = "relax";
      arm.close = 0.7;
    }
    p.gaze.set(0, B.eyeY + 0.25, 3);
    // The stride's rise and its offsets are not in the stride's own hip height: the hips give where a leg would lock.
    fitHips(this.st, p);
  }

  dispose(): void {
    unhang(this.st);
    this.st.dispose();
  }
}

/* ----------------------------------------------------------------------------------------------- */
/* The pilot                                                                                        */
/* ----------------------------------------------------------------------------------------------- */

/** How far the trunk rises from the wing, propped on the elbows, as the Wrights lay: hips in the cradle, chest up to see over the canard [rad]. */
const TRUNK_RISE_RAD = 0.42;

/**
 * The pilot prone on the lower wing. His `group` goes in the cradle's frame: +z towards the
 * nose, +x to his left, the wing's top at y = 0. The lever's deflection and the warp's shift
 * are what the engine applied, so the player sees himself fly.
 */
export class PronePilot {
  readonly group = new THREE.Group();
  /** Resolves once his detailed body stands in for the simple one, or could not be loaded. */
  readonly ready: Promise<void>;
  private readonly st: Staff;
  private readonly p = newPose();
  /**
   * Where the hips sit on the cradle, in the cradle's frame: a hand's width left of its centre, so the pilot
   * lies left of the machine's centreline with the engine beyond his right shoulder.
   */
  private readonly hips = new THREE.Vector3(0.08, 0.17, 0.05);
  private readonly offset = new THREE.Vector3();
  private readonly cos: number;
  private readonly sin: number;
  private leverRad = 0;
  private warpRad = 0;

  constructor(g: Gentleman) {
    this.st = man(g, 7);
    this.ready = this.st.ready;
    const tilt = Math.PI / 2 - TRUNK_RISE_RAD;
    this.cos = Math.cos(tilt);
    this.sin = Math.sin(tilt);
    // The kitchen people's origin is the floor they stand on: move it so the hips land on the cradle.
    this.offset.copy(this.hips).sub(_v1.set(0, this.st.B.hipY * this.cos, this.st.B.hipY * this.sin));
    this.st.group.position.copy(this.offset);
    this.st.group.rotation.x = tilt;
    this.group.add(this.st.group);
    dress(this.st, g);
    this.apply();
  }

  /** A point of the cradle's frame, in the body's space. */
  private toBody(x: number, y: number, z: number, out: THREE.Vector3): THREE.Vector3 {
    const dy = y - this.offset.y;
    const dz = z - this.offset.z;
    return out.set(x - this.offset.x, dy * this.cos + dz * this.sin, -dy * this.sin + dz * this.cos);
  }

  /** A direction of the cradle's frame, in the body's space. */
  private dirToBody(x: number, y: number, z: number, out: THREE.Vector3): THREE.Vector3 {
    return out.set(x, y * this.cos + z * this.sin, -y * this.sin + z * this.cos).normalize();
  }

  /**
   * What the engine applied: the canard deflection [rad] tilts the lever and carries the left hand; the warp's
   * shift of the hips in the cradle [rad of warp] moves the hips. The body is posed once per call.
   */
  setControls(leverRad: number, warpRad: number): void {
    this.leverRad = leverRad;
    this.warpRad = warpRad;
    this.apply();
  }

  private apply(): void {
    const B = this.st.B;
    const s = B.s;
    const p = this.p;
    const shift = Math.max(-0.06, Math.min(0.06, this.warpRad * 0.4));
    p.pelvis.set(-shift, B.hipY, 0);
    p.tilt = 0;
    p.roll = shift * 2;
    p.yaw = 0;
    // The chest lifted off the wing as far as the spine straightens.
    p.flex = -0.12;
    p.side = 0;
    p.twist = 0;
    p.clav = [0.04, 0.05, 0.04, 0.05];
    p.itemOn = false;
    // Legs out along the wing behind him, toes dropped.
    const leg = (B.thigh + B.shin) * 0.97;
    for (let i = 0; i < 2; i++) {
      const foot = p.feet[i]!;
      this.toBody((i === 0 ? 1 : -1) * 0.095 * s, 0.075 * s, this.hips.z - leg, foot.pos);
      foot.quat.setFromUnitVectors(Z_AXIS, this.dirToBody(0, -0.3, -0.954, _v1));
      foot.toe = 0;
    }
    // The left hand round the elevator lever, the post at his left side: the airframe's own numbers say where it is.
    const grip = leverGrip(this.leverRad, _v5);
    this.toBody(grip.x, grip.y, grip.z, _v2);
    reach(
      p.arms[0],
      _v2,
      // The post's own axis, then the thumb side forward and the elbow dropped out and back.
      this.dirToBody(grip.x - ELEVATOR_LEVER.foot[0], grip.y - ELEVATOR_LEVER.foot[1], grip.z - ELEVATOR_LEVER.foot[2], _v1),
      this.dirToBody(0, 0.25, 1, _v3),
      this.dirToBody(1, -0.7, -0.2, _v4),
      "bar",
    );
    // The right hand flat on the wing ahead of that shoulder, as the Wrights lay.
    this.toBody(-0.215 * s, 0.06 * s, this.hips.z + 0.44 * s, _v2);
    reach(
      p.arms[1],
      _v2,
      this.dirToBody(0, 0.05, 1, _v1),
      this.dirToBody(0, -1, 0.05, _v3),
      this.dirToBody(-0.35, -0.85, 0.25, _v4),
    );
    // Eyes forward over the canard.
    this.toBody(0, 2.4, this.hips.z + 3, p.gaze);
    this.st.pose(p);
  }

  /**
   * Where his eyes are, in the world: the camera that looks through them sits here. The rig's head
   * joint is 0.068 m below the eyes and 0.026 m behind them; the eyes are a little forward of that.
   */
  eye(out: THREE.Vector3): THREE.Vector3 {
    const head = this.st.bone("head");
    const s = this.st.B.s;
    return out.set(0, 0.068 * s, 0.05 * s).applyQuaternion(head.getWorldQuaternion(_q1)).add(head.getWorldPosition(_v6));
  }

  dispose(): void {
    unhang(this.st);
    this.st.dispose();
  }
}

/* ----------------------------------------------------------------------------------------------- */
/* The men who stay put                                                                             */
/* ----------------------------------------------------------------------------------------------- */

/** A man standing at ease, his hands where he holds something in front of him. The scene places his `holder`. */
export class Stander {
  readonly holder = new THREE.Group();
  /** Resolves once his detailed body stands in for the simple one, or could not be loaded. */
  readonly ready: Promise<void>;
  private readonly st: Staff;
  private readonly p = newPose();
  private readonly idleS: number;
  private readonly holds: readonly (readonly [number, number, number] | null)[] | null;
  private readonly looksAt: readonly [number, number, number] | null;

  /**
   * @param holds where each hand rests (right then left: forward, up, side in his frame), or null for empty hands.
   * @param looksAt where he looks, in his frame; null for ahead.
   */
  constructor(g: Gentleman, seed: number, holds: readonly (readonly [number, number, number] | null)[] | null, looksAt: readonly [number, number, number] | null = null) {
    this.holds = holds;
    this.looksAt = looksAt;
    this.st = man(g, seed);
    this.ready = this.st.ready;
    this.st.place(0, 0, 0);
    this.holder.add(this.st.group);
    dress(this.st, g);
    this.idleS = seed * 1.37;
  }

  update(t: number): void {
    const B = this.st.B;
    const p = this.p;
    this.st.clock(t);
    standPose(this.st, t + this.idleS, p);
    if (this.holds !== null) {
      for (let i = 0; i < 2; i++) {
        const at = this.holds[i];
        if (at === null || at === undefined) {
          continue;
        }
        reach(
          p.arms[i === 0 ? 1 : 0],
          _v1.set(-at[2] * B.s, at[1] * B.s, at[0] * B.s),
          _v2.set(0, -0.25, 0.97),
          _v3.set(0, -1, 0.1),
          _v4.set((i === 0 ? -1 : 1) * 0.9, -1, 0.2),
        );
      }
    }
    if (this.looksAt !== null) {
      p.gaze.set(-this.looksAt[2], this.looksAt[1], this.looksAt[0]);
    }
    this.st.pose(p);
  }

  dispose(): void {
    unhang(this.st);
    this.st.dispose();
  }
}

/** John T. Daniels behind his Korona view camera: both hands on the camera's back, eyes down on the ground glass. */
export const DANIELS_HANDS: readonly (readonly [number, number, number] | null)[] = [
  [0.23, 1.45, 0.14],
  [0.23, 1.45, -0.14],
];

export type { Cohort };
