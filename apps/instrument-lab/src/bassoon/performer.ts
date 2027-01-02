import * as T from "three";
import { drawButtons, type ButtonContact, type HandPlacement } from "../anatomy/buttonGrip.js";
import { handEnvelope } from "../anatomy/handEnvelope";
import { stand, standingPlayer, type Stance } from "../anatomy/standingPlayer";
import { chair } from "../celloSeat";
import { oxford } from "../steinwayOxford";
import adult from "../../../../data/anatomy/human/arm.json" with { type: "json" };
import { V, station, PI, sqrt, abs, finish, show, rod } from "./craft";
import { normal } from "./reed";
import { digitPorts, touch } from "./bassoon";
import { geometry, type Row, type V3 } from "./data";

// Button frame x follows the descending joint, y crosses the hand,
// z faces the audience. The cast shares the same wrists, shoulders,
// bases of the fingers and upper arm lengths in every camera.
const local = (p: T.Vector3): V3 => [-p.y, p.x, p.z];
const hands: [T.Vector3, T.Vector3] = [V(132, 548, -32), V(-90, 227, -34)];
const stance: Stance = {
  mouth: station(4.5).center, away: station(5).center.sub(station(0).center).normalize(),
  top: normal, droop: -0.35, bow: 0.039,
};

// The boot is 460 mm above the stage in the solver's room. Keep the
// lips and wrists fixed, choose a seated posture and solve the thigh
// angle that lands each heel on the stage, with room for the return bow.
function sit(furniture: T.Group): Stance {
  const axis = V(0, 0, 1), vertical = V(0, 1).applyAxisAngle(axis, -PI / 15);
  const { front, right, up, shoulders } = stand(stance);
  const forward = front.clone().projectOnPlane(vertical).normalize();
  const left = vertical.clone().cross(forward);
  const tall = adult.stature_mm, thigh = 0.232 * tall, calf = 0.247 * tall;
  const hips = shoulders[0].clone().lerp(shoulders[1], 0.5)
    .addScaledVector(up, -0.3 * tall);
  const height = hips.dot(vertical) + 460;
  const base = new T.Group();
  base.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(left, vertical, forward));
  base.scale.setScalar(1000);
  base.position.copy(hips).addScaledVector(vertical, -height);
  furniture.add(base);
  // Plain leather stays on the same GPU path as the already-drawn instrument.
  chair(base, 0, (height - 99) / 1000, 0.15, finish(0x1d181b, 0.53));

  const bronze = finish(0xc98644, 0.34, 0.72);
  const leg = (side: number) => {
    const hip = hips.clone().addScaledVector(right, -side * 75);
    const shin = vertical.clone().negate().addScaledVector(forward, 0.1 + 0.05 * side)
      .addScaledVector(left, 0.09 * side).normalize();
    const rise = (72 - 460 - hip.dot(vertical) - calf * shin.dot(vertical)) / thigh;
    const knee = forward.clone().addScaledVector(left, side * 0.40).normalize()
      .multiplyScalar(sqrt(1 - rise * rise)).addScaledVector(vertical, rise);
    const ankle = hip.addScaledVector(knee, thigh).addScaledVector(shin, calf).sub(hips);
    const shoe = new T.Group();
    oxford(shoe, { bronze }, -side);
    shoe.rotation.y = PI + side * 0.2;
    shoe.position.set(ankle.dot(left) / 1000, -new T.Box3().setFromObject(shoe).min.y,
      ankle.dot(forward) / 1000).add(V(0, 0, 0.006).applyQuaternion(shoe.quaternion));
    base.add(shoe);
    return { knee, shin };
  };
  const a = leg(1), b = leg(-1);
  // A static leather seat strap clips through the eye under the boot.
  const eye = V(0, -47, 0), tip = V(13, -45, -12);
  show(furniture, rod(1.84, eye.clone().add(V(0, 0, 6)), eye, V(1, -47, -7), tip), bronze);
  const end = hips.clone().addScaledVector(vertical, -96);
  const edge = end.clone().addScaledVector(forward, 150);
  const belt = new T.CatmullRomCurve3([tip, tip.clone().lerp(edge, 0.72), edge, end]);
  const leather = finish(0x32201b, 0.55);
  const ribbon = new T.PlaneGeometry(1, 1, 1, 20), p = ribbon.getAttribute("position");
  for (let i = 0; i <= 20; i++) {
    const w = Math.min(13, 3 + 2 * i), at = belt.getPoint(i / 20);
    for (const s of [0, 1]) {
      const v = at.clone().addScaledVector(left, s ? w : -w);
      p.setXYZ(2 * i + s, v.x, v.y, v.z);
    }
  }
  leather.side = T.DoubleSide;
  ribbon.computeVertexNormals();
  show(furniture, ribbon, leather);
  return { ...stance, seated: { knees: [a.knee, b.knee], shins: [a.shin, b.shin] } };
}

export function actor(group: T.Group) {
  const furniture = new T.Group();
  group.add(furniture);
  const player = standingPlayer(group, sit(furniture), hands, [V(0, -1), V(0, -1)],
    (x, z) => abs(z) < 7.2 ? (1.1 + Math.max(-4.5, x) * 0.14) * sqrt(1 - (z / 7.2) ** 2) : 0,
    { tip: station(0).center, under: normal.clone().negate(), half: 0.53 });
  function arm(i: number) {
    const { wrist, shoulder, elbow } = player.arms[i]!;
    return { wrist: local(wrist), shoulder: local(shoulder), elbow: local(elbow) };
  }
  const grip: HandPlacement[] = [
    { ...arm(0), origins: [[-24,-10,12],[-31,-39,57],[-9,-35,60],[13,-37,57],[34,-45,57]],
      twists: [-2.5,-0.1,-0.04,0.1,0.21] },
    // The two open drillings on the boot are 65 mm apart. Arch
    // the palm around the hand rest and roll the first two digits
    // outwards to share the reach beyond the proximal knuckles.
    { ...arm(1), origins: [[-21,20,10],[-36,39,68],[-12,37,70],[10,42,66],[33,51,61]],
      twists: [2.5,-0.35,0.11,0.128,0.145] },
  ];
  const skin = new T.Group();
  skin.rotation.z = -PI / 2;
  group.add(skin);
  const paint = drawButtons(skin, grip, handEnvelope);
  // The figure wears the fitted jacket down to its cuffs.
  // Suppress the isolated grip's second, faded forearm cloth. Its
  // hand-made mip chain would also switch WebGPU upload owners.
  for (const layer of skin.children) {
    if (layer instanceof T.Mesh && layer.material.transparent) layer.visible = false;
  }
  const order = [8, 0, 1, 2, 6, 9, 3, 4, 5, 7];
  return (row: Row, section: boolean) => {
    furniture.visible = !section;
    const contacts = order.map((i): ButtonContact => {
      const key = digitPorts[i]!, j = 5 * i;
      const target = touch(key, row);
      const advance = row[j]!, stroke = row[j + 1]!;
      const bare = !geometry.holes[key]![6];
      return { at: local(target), advance, stroke, force: row[j + 2]!, tension: row[j + 3]!,
        resistance: row[j + 4]!, tilt: bare ? -geometry.holes[key]![4] : 0 };
    });
    paint(contacts, section);
    player.pose([row[60]! * 1e6, row[61]! * 1e6, row[62]! * 1e3], section,
      [row[51]! * 1e3, row[53]!, row[229]! * 1e3]);
  };
}
