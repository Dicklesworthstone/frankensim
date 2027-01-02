import * as T from "three";
import { drawButtons, type ButtonContact, type HandPlacement } from "../anatomy/buttonGrip.js";
import { handEnvelope } from "../anatomy/handEnvelope";
import { standingPlayer, type Stance } from "../anatomy/standingPlayer";
import { V, station, PI, sqrt, abs } from "./craft";
import { normal } from "./reed";
import { digitPorts, touch } from "./bassoon";
import { geometry, type Row, type V3 } from "./data";

// Button frame x follows the descending joint, y crosses the hand,
// z faces the audience. The cast shares the same wrists, shoulders,
// bases of the fingers and upper arm lengths in every camera.
const local = (p: T.Vector3): V3 => [-p.y, p.x, p.z];
const hands: [T.Vector3, T.Vector3] = [V(132, 548, -32), V(-62, 235, -42)];
const stance: Stance = {
  mouth: station(4.5).center, away: station(5).center.sub(station(0).center).normalize(),
  top: normal, droop: -0.35, bow: 0.039,
};

export function actor(group: T.Group) {
  const player = standingPlayer(group, stance, hands, [V(0, -1), V(0, -1)],
    (x, z) => abs(z) < 7.2 ? (1.1 + Math.max(-4.5, x) * 0.14) * sqrt(1 - (z / 7.2) ** 2) : 0,
    { tip: station(0).center, under: normal.clone().negate(), half: 0.53 });
  function arm(i: number) {
    const { wrist, shoulder, elbow } = player.arms[i]!;
    return { wrist: local(wrist), shoulder: local(shoulder), elbow: local(elbow) };
  }
  const grip: HandPlacement[] = [
    { ...arm(0), origins: [[-24,-10,12],[-31,-39,57],[-9,-35,60],[13,-37,57],[34,-45,57]],
      twists: [-2.5,-0.1,-0.04,0.1,0.21] },
    { ...arm(1), origins: [[-22,18,12],[-34,38,62],[-12,33,65],[10,36,62],[33,38,58]],
      twists: [2.5,-0.12,-0.12,-0.02,0.09] },
  ];
  const skin = new T.Group();
  skin.rotation.z = -PI / 2;
  group.add(skin);
  const paint = drawButtons(skin, grip, handEnvelope);
  // The standing figure wears the fitted jacket down to its cuffs.
  // Suppress the isolated grip's second, faded forearm cloth. Its
  // hand-made mip chain would also switch WebGPU upload owners.
  for (const layer of skin.children) {
    if (layer instanceof T.Mesh && layer.material.transparent) layer.visible = false;
  }
  const order = [8, 0, 1, 2, 6, 9, 3, 4, 5, 7];
  return (row: Row, section: boolean) => {
    const contacts = order.map((i, d): ButtonContact => {
      const key = digitPorts[i]!, j = 5 * i;
      const target = touch(key);
      const advance = row[j]!, stroke = row[j + 1]!;
      const bare = !geometry.holes[key]![6], thumb = !(d % 5);
      if (!bare) target.z += (thumb ? -1 : 1) * (3.25 - 1000 * stroke);
      return { at: local(target), advance, stroke, force: row[j + 2]!, tension: row[j + 3]!,
        resistance: row[j + 4]!, tilt: bare ? -geometry.holes[key]![4] : 0 };
    });
    paint(contacts, section);
    player.pose([row[60]! * 1e6, row[61]! * 1e6, row[62]! * 1e3], section,
      [row[51]! * 1e3, row[53]!, row[229]! * 1e3]);
  };
}
