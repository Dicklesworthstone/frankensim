// Illustration of the shared adult player. Positions are millimetres in
// the instrument frame. The load is borne by the solved right arm at the
// hand brace through three compliant contacts. The palm and each pad
// can move separately. Elbow swivel and the left grip are illustration.
import * as T from "three";
import adult from "../../../../data/anatomy/human/arm.json" with { type: "json" };
import human from "../../../../data/anatomy/human/hand.json" with { type: "json" };
import { armPose } from "../anatomy/arm.js";
import { curled, mirrored, opposing, pads, palmShaft, reaching, suitSleeve } from "../anatomy/graspingArm.ts";
import { handEnvelope, type Ray } from "../anatomy/handEnvelope.ts";
import { makeHandView } from "../anatomy/hand.js";
import { seatedPlayer } from "../anatomy/seated.ts";
import { portraitInput, type Seat } from "../anatomy/playerTorso.ts";
import portraitURL from "../anatomy/portrait.worker.ts?worker&url";
import { stand } from "../anatomy/standingPlayer.ts";
import { Surface } from "../celloHands.ts";
import { v, X, Y, Z, type V } from "./turning.ts";
import { BODY, type Horn, type Snapshot } from "./take.ts";
import { contactY, thumbRest, type Design } from "./model.ts";
import { GRASP } from "./solver.ts";

type Arm = ReturnType<typeof armPose>;
const metres = (p: V) => p.clone().multiplyScalar(.001);
const { cos, sqrt } = Math;

const contacts = [BODY.thumb, BODY.index, BODY.middle];
function hold(parent: T.Group, left: boolean, radius: number, h: Design, bellBrace: number) {
  const palm = new T.Group();
  parent.add(palm);
  const bind = handEnvelope(palm, left, pads);
  const rod = mirrored({ shaft: palmShaft(radius, .98), rays: [] }).shaft!;
  const turn = left ? new T.Quaternion().setFromUnitVectors(rod.along, Y)
    .premultiply(new T.Quaternion().setFromAxisAngle(Y, Math.PI - .53))
    : new T.Quaternion().setFromEuler(new T.Euler(-.036, .128, .125 - Math.PI / 2, "YXZ"));
  const local = turn.clone().invert();
  // The right wrist and knuckles give the three projections on the
  // grip card when the pads just meet the rod at −32, −21 and −42 mm.
  const base = left ? v(h.fixed + 13, -7).sub(rod.at.clone().applyQuaternion(turn)) : v(h.grip - 55, -61, 85);
  const wrist = base.clone(), span = v(left ? -1 : 1).applyQuaternion(turn);
  const sleeve = new Surface(parent, .83, false, true, 0xffffff, 4300);
  palm.quaternion.copy(turn);
  const press = X.clone().applyQuaternion(local);
  let brace = left ? h.fixed : h.grip;
  const into = (p: V) => p.sub(base).applyQuaternion(local);
  function support() {
    // The common grasp solver works in a right hand. Reflect the
    // supports first, then reflect the hand it gives back.
    const mirror = (p: V) => v(-p.x, p.y, p.z);
    const point = (x: number, y: number, z: number) => mirror(into(v(x, y, z)));
    const axis = (x: number, y: number, z: number) => mirror(v(x, y, z).normalize().applyQuaternion(local));
    // Index along the mouthpipe. The thumb braces the far stay. The
    // other three fingers curl together around the fixed crossbar.
    const rays = [
      opposing(point(bellBrace + thumbRest.radius - 1, h.y, h.z / 2 - 12), axis(-1, 0, 0)),
      reaching(1, point(h.fixed - 58, -5, -14), axis(0, 5, 14)),
    ];
    for (const [digit, y] of [[2, -23], [3, -44], [4, -64]] as const) {
      const arm = radius + pads[digit]!;
      rays.push(reaching(digit, point(h.fixed - .8 * arm, y, .6 * arm), axis(.8, 0, -.6), "under"));
    }
    return mirrored({ rays }).rays;
  }
  const rays: Ray[] = left ? support() : [];
  if (!left) {
    rays[3] = curled(3, 1.16, 1.54, .09);
    rays[4] = curled(4, 1.06, 1.32, .16);
  }
  function pinch(b: Float32Array) {
    brace = h.grip + 1000 * (b[BODY.actual]! - b[BODY.palm]!);
    const depth = (i: number) => b[i + 1]!;
    rays[0] = opposing(into(v(brace - radius + depth(BODY.thumb), contactY[0])), press);
    for (const i of [1, 2]) {
      const x = brace + radius + pads[i]! - depth(contacts[i]!);
      rays[i] = reaching(i, into(v(x, contactY[i]!)), press.clone().negate(), "under");
    }
  }
  // Project the softened skin onto the outside of the brace and
  // tubes. The solved compression has already moved the pad centres.
  const yz = Y.clone().applyQuaternion(local), normal = Z.clone().applyQuaternion(local);
  function contact(p: Float32Array) {
    for (let k = 0; k < p.length; k += 3) {
      const a = p[k]!, b = p[k + 1]!, c = p[k + 2]!;
      const z = a * normal.x + b * normal.y + c * normal.z + base.z;
      // The fixed thumb rest runs across the two rails. Its normal
      // lies in the XY plane, perpendicular to the flange axis.
      if (left && Math.abs(z - h.z / 2) <= thumbRest.width / 2) {
        const x = a * press.x + b * press.y + c * press.z + base.x - bellBrace;
        const y = a * yz.x + b * yz.y + c * yz.z + base.y - h.y;
        const distance = Math.hypot(x, y);
        if (distance > 0 && distance < thumbRest.radius) {
          const f = thumbRest.radius / distance - 1;
          p[k] = a + f * (x * press.x + y * yz.x);
          p[k + 1] = b + f * (x * press.y + y * yz.y);
          p[k + 2] = c + f * (x * press.z + y * yz.z);
        }
      }
      if (Math.abs(z) >= 9) continue;
      const x = a * press.x + b * press.y + c * press.z + base.x - brace;
      const y = a * yz.x + b * yz.y + c * yz.z + base.y;
      const dy = y < h.y / 2 ? y - h.y : y;
      const side = x * x + z * z < radius * radius;
      const d = side ? x : dy, r = side ? radius : 9;
      const q = d * d + z * z;
      if (q >= r * r || q === 0) continue;
      const f = r / sqrt(q) - 1, axis = side ? press : yz;
      p[k] = a + f * (d * axis.x + z * normal.x);
      p[k + 1] = b + f * (d * axis.y + z * normal.y);
      p[k + 2] = c + f * (d * axis.z + z * normal.z);
    }
  }
  function dress({ elbow, shoulder }: Arm) {
    palm.position.copy(wrist);
    bind(v(), elbow.clone().sub(wrist).applyQuaternion(local), rays, contact);
    sleeve.begin(); suitSleeve(sleeve, wrist, elbow, shoulder, span); sleeve.finish();
  }
  const at = (p: V) => p.clone().applyQuaternion(turn).add(wrist);
  const bones = human.digits.map((f, i) => {
    const bone = f.link_mm.map(q => q / 1000);
    bone[15] = f.nail_mm.thickness / 1000; bone[17] = f.pad_mm / 1000;
    bone[18] = i ? human.callus_m.left_finger : human.callus_m.left_thumb;
    bone[19] = human.callus_m.right;
    return bone;
  });
  function joints(b: Float32Array) {
    return rays.map(({ joints, across, normal }, d) => {
      const k = left ? undefined : contacts[d];
      const read = (j: number) => k === undefined ? 0 : b[k + j]!;
      return {
        id: (left ? 0 : 5) + d, d, left, bone: bones[d]!, joints: joints.map(q => at(q).toArray()),
        along: across.clone().applyQuaternion(turn).toArray(), bend: normal.clone().negate().applyQuaternion(turn).toArray(),
        opposed: false, shortNail: true, localContact: true, active: read(0) > 0,
        pressure: read(0), indent: Math.max(0, read(1)), nailBend: 0, deep: read(2), shallow: read(3), ligament: 0,
      };
    });
  }
  return { base, wrist, dress, joints, pinch };
}

async function prepareHead(seat: Seat) {
  let worker: Worker | undefined;
  let deadline: number | undefined;
  try {
    const url = new URL(portraitURL, document.baseURI);
    worker = new Worker(url, { type: "module" });
    const job = worker;
    seat.portrait = await new Promise<NonNullable<Seat["portrait"]>>((resolve, reject) => {
      deadline = window.setTimeout(() => reject(Error("Portrait worker timed out")), 10000);
      job.onmessage = e => resolve(e.data);
      job.onerror = e => { e.preventDefault(); reject(Error(e.message)); };
      job.onmessageerror = () => reject(Error("Could not read the head mesh"));
      job.postMessage(portraitInput(seat));
    });
  } catch (error) {
    // A browser can block module workers. Use the same mesh builder here.
    console.warn("Drawing portrait on the page", error);
  } finally {
    window.clearTimeout(deadline);
    worker?.terminate();
  }
}

export async function recitalist(h: Design, horn: Horn, top: V) {
  const q = stand({ mouth: v(), away: X, top, droop: .13, bow: .11 });
  const { front, up, right, look, crown, from, shoulders } = q;
  const leg = (s: number) => front.clone().multiplyScalar(.052).addScaledVector(up, -.409).addScaledVector(right, .022 * s);
  const shank = () => front.clone().multiplyScalar(-.052).addScaledVector(up, -.439);
  const seat: Parameters<typeof seatedPlayer>[1] = {
    left: metres(shoulders[0]), right: metres(shoulders[1]), up, look, crown: crown.clone().multiplyScalar(.98),
    jaw: metres(v().addScaledVector(look, -26.5).addScaledVector(crown, -38.5).addScaledVector(right, -21)),
    knees: [leg(-1), leg(1)], shins: [shank(), shank()],
    bearing: { point: metres(from(0, 0, 2000)), normal: front }, hem: -690, throat: 0, collar: { lean: 0, drop: 22 },
    hairline: true, closeUp: true, worn: true,
  };
  await prepareHead(seat);
  return () => figure(h, horn, q, seat);
}

function figure(h: Design, horn: Horn, q: ReturnType<typeof stand>, seat: Parameters<typeof seatedPlayer>[1]) {
  const { up, right, from, shoulders } = q;
  const root = new T.Group(), suit = new T.Group(), dressed = new T.Group(), inside = new T.Group();
  root.add(suit, dressed, inside);
  suit.scale.setScalar(1000);
  const jacket = seatedPlayer(suit, seat);
  // The face is shaped against the rim. No cheek geometry can set a
  // boundary condition. See mouth.ts for the solved edges inside it.
  const face = suit.getObjectByName("Portrait") as T.Mesh;
  const points = face.geometry.getAttribute("position");
  const a = v();
  for (let i = 0; i < points.count; i++) {
    a.fromBufferAttribute(points, i).multiplyScalar(1000);
    const r = Math.hypot(a.y, a.z);
    if (r > 23 || a.x < -13) continue;
    const edge = T.MathUtils.smoothstep(r, 18.15, 23);
    const lip = .5 - .68 * T.MathUtils.smoothstep(r, 10, 12.5);
    points.setX(i, .001 * T.MathUtils.lerp(Math.min(a.x, lip), a.x, edge));
  }
  points.needsUpdate = true; face.geometry.computeVertexNormals();
  const stay = h.rim - horn.wrap.bracesFromRim[0]! * 1000;
  const support = hold(dressed, true, 4.1, h, stay);
  const slide = hold(dressed, false, horn.wrap.braceRadius * 1000, h, stay);
  const left = armPose(support.wrist, shoulders[0], from(-25, -335, -380));
  support.dress(left);
  const upper = adult.stature_mm * adult.upper_arm_fraction, fore = adult.stature_mm * adult.forearm_fraction;
  const resting = shoulders[1];
  function playing(b: Float32Array) {
    const extension = b[BODY.palm]! * 1000;
    slide.pinch(b);
    const w = slide.wrist.copy(slide.base).addScaledVector(X, extension);
    const s = resting.clone().addScaledVector(X, extension * (1 - horn.grip.projection));
    // Match the included angle of the planar load model. Scale each
    // link to the stature of the common portrait and allow the shoulder
    // girdle to come forward. Choose a low, outward swivel for the elbow.
    const reach = sqrt(upper ** 2 + fore ** 2 + 2 * upper * fore * cos(b[BODY.elbow]!));
    s.sub(w).setLength(Math.min(upper + fore - .1, Math.max(upper - fore + .1, reach))).add(w);
    return armPose(w, s, s.clone().addScaledVector(up, -300).addScaledVector(right, 30));
  }
  const shoulder = (p: Arm) => ({ shoulder: metres(p.shoulder), elbow: metres(p.elbow) });
  let skeleton: ReturnType<typeof makeHandView> | undefined, lastLayer = "";
  const last = new Float32Array(GRASP);
  let lastSlide = 0;
  return { root, pose(b: Snapshot["body"], layer: "suit" | "tendons" | "bone") {
    const motion = b.subarray(BODY.palm);
    if (layer === lastLayer && Math.abs(lastSlide - b[BODY.actual]!) < .00004 &&
      motion.every((x, i) => Math.abs(x - last[i]!) < (i ? .025 : .00004))) return;
    lastLayer = layer; lastSlide = b[BODY.actual]!; last.set(motion);
    const moving = playing(b), whole = layer === "suit";
    suit.visible = dressed.visible = whole; inside.visible = !whole;
    if (whole) {
      slide.dress(moving);
      jacket({ left: shoulder(left), right: shoulder(moving) });
    } else {
      skeleton ??= makeHandView(inside);
      skeleton({ poses: [...support.joints(b), ...slide.joints(b)],
        arms: [left, moving].map(arm => ({ ...arm, closeUp: true })) }, true, layer === "bone");
      for (const o of inside.children) o.frustumCulled = false;
    }
  } };
}
